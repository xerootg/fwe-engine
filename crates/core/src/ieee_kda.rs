//! `IeeeLane32` (`ieee-lane32@v1`) Kimi Delta Attention (KDA) reference implementation.
//!
//! Reproduces the GLM-5.3-Flash KDA architecture (`crate::kda`: causal `k = 4` depthwise
//! convolution + SiLU on `q`, `k`, `v`; lower-bound sigmoid forget gate per channel; sigmoid
//! `beta` per head; per-head L2 normalization of `q` and `k` with `KDA_L2_EPS`; value-channel
//! major `[heads][head_dim][head_dim]` recurrent delta rule; and per-head RMSNorm + sigmoid
//! output gate) using strictly `IeeeLane32` primitives (`ieee_add`, `ieee_sub`, `ieee_mul`,
//! `ieee_fma`, `ieee_rcp_f32`, `ieee_exp_f32`, `ieee_rsqrt_f32`, and `butterfly_reduce_add_32`).
//!
//! Every reduction across `head_dim` (`1..=IEEE_KDA_MAX_HEAD_DIM`) accumulates lanes
//! `i = lane, lane + 32, ... < head_dim` with `+0.0_f32` padding for inactive lanes and reduces
//! through the 32-lane xor butterfly tree, matching `crates/backend-gpu-kernels/kernels/glm_kda.cu`
//! bit-for-bit across NVIDIA CUDA (`NVRTC`), AMD HIP (`hipRTC`), and host CPU.

use core::fmt;

use crate::ieee_lane32::{
    IEEE_LANE32_LANES, butterfly_reduce_add_32, ieee_add, ieee_exp_f32, ieee_fma, ieee_mul,
    ieee_rcp_f32, ieee_rsqrt_f32, ieee_sub,
};
use crate::kda::{GateForm, KDA_CONV_KERNEL, KDA_L2_EPS, KdaError, KdaProjection, KdaSpec};
use crate::reference_order::ReferenceOrder;

/// Declared reference order implemented by this module.
pub const IEEE_KDA_REFERENCE_ORDER: ReferenceOrder = ReferenceOrder::IeeeLane32;

/// Number of historical taps retained per channel (`KDA_CONV_KERNEL - 1 = 3`, oldest first).
pub const IEEE_KDA_CONV_HISTORY: usize = KDA_CONV_KERNEL - 1;

/// Maximum per-head key/value dimension supported by the register-resident 32-lane GPU kernel
/// (`glm_kda.cu`: up to `8` 32-lane chunks = `256` channels per head).
pub const IEEE_KDA_MAX_HEAD_DIM: usize = 256;

/// Why an `IeeeLane32` KDA operation failed validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IeeeKdaError {
    /// Spec geometry or hyperparameters are outside supported bounds.
    InvalidSpec(&'static str),
    /// A slice length does not match the expected geometry.
    Length {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    /// A batch or prefill invocation requested zero columns / tokens.
    EmptyBatch,
    /// A state slot index exceeds the arena's slot count.
    SlotOutOfRange { slot: usize, num_slots: usize },
    /// Two columns in one batched decode step targeted the same sequence slot.
    DuplicateSlot { slot: usize },
    /// Arena or buffer size calculation overflowed `usize` / `isize`.
    CapacityOverflow,
}

impl fmt::Display for IeeeKdaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpec(why) => write!(f, "invalid IeeeLane32 KDA spec: {why}"),
            Self::Length {
                name,
                expected,
                actual,
            } => write!(f, "{name}: expected {expected} values, got {actual}"),
            Self::EmptyBatch => f.write_str("IeeeLane32 KDA batch/prefill length must be positive"),
            Self::SlotOutOfRange { slot, num_slots } => {
                write!(
                    f,
                    "KDA slot index {slot} out of range for {num_slots} slots"
                )
            }
            Self::DuplicateSlot { slot } => {
                write!(f, "duplicate KDA slot index {slot} in batched decode")
            }
            Self::CapacityOverflow => f.write_str("IeeeLane32 KDA arena size overflow"),
        }
    }
}

impl std::error::Error for IeeeKdaError {}

impl From<KdaError> for IeeeKdaError {
    fn from(err: KdaError) -> Self {
        match err {
            KdaError::InvalidSpec(why) => Self::InvalidSpec(why),
            KdaError::Length {
                name,
                expected,
                actual,
            } => Self::Length {
                name,
                expected,
                actual,
            },
            KdaError::Quant(_) | KdaError::Op(_) => {
                Self::InvalidSpec("underlying KDA operation rejected input")
            }
        }
    }
}

fn check_len(name: &'static str, slice: &[f32], expected: usize) -> Result<(), IeeeKdaError> {
    if slice.len() == expected {
        Ok(())
    } else {
        Err(IeeeKdaError::Length {
            name,
            expected,
            actual: slice.len(),
        })
    }
}

/// Validated `IeeeLane32` KDA layer shape and hyperparameters.
///
/// Accepts any `head_dim` in `1..=IEEE_KDA_MAX_HEAD_DIM` (`128` in production GLM-5.3-Flash and
/// `fwe-glm5-fixture`, plus smaller widths such as `8`, `16`, `32`, `64`, or `256` for tests),
/// padding inactive lanes `lane >= head_dim` with `+0.0_f32` in the 32-lane xor butterfly tree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IeeeKdaSpec {
    heads: usize,
    head_dim: usize,
    gate: GateForm,
    rms_eps: f32,
}

impl IeeeKdaSpec {
    /// Constructs a validated `IeeeLane32` KDA specification.
    pub fn new(
        heads: usize,
        head_dim: usize,
        gate: GateForm,
        rms_eps: f32,
    ) -> Result<Self, IeeeKdaError> {
        if heads == 0 {
            return Err(IeeeKdaError::InvalidSpec("no heads"));
        }
        if head_dim == 0 || head_dim > IEEE_KDA_MAX_HEAD_DIM {
            return Err(IeeeKdaError::InvalidSpec(
                "head width must be in 1..=IEEE_KDA_MAX_HEAD_DIM",
            ));
        }
        let GateForm::LowerBoundSigmoid { bound } = gate;
        if !(bound.is_finite() && bound < 0.0) {
            return Err(IeeeKdaError::InvalidSpec(
                "gate bound is not finite and negative",
            ));
        }
        if !(rms_eps.is_finite() && rms_eps > 0.0) {
            return Err(IeeeKdaError::InvalidSpec(
                "RMS epsilon is not finite and positive",
            ));
        }
        let fits = heads
            .checked_mul(head_dim)
            .and_then(|inner| inner.checked_mul(head_dim.max(3 * IEEE_KDA_CONV_HISTORY)))
            .and_then(|n| n.checked_mul(core::mem::size_of::<f32>()))
            .is_some_and(|bytes| isize::try_from(bytes).is_ok());
        if !fits {
            return Err(IeeeKdaError::CapacityOverflow);
        }
        Ok(Self {
            heads,
            head_dim,
            gate,
            rms_eps,
        })
    }

    #[must_use]
    pub const fn heads(&self) -> usize {
        self.heads
    }

    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    #[must_use]
    pub const fn inner(&self) -> usize {
        self.heads * self.head_dim
    }

    #[must_use]
    pub const fn gate_form(&self) -> GateForm {
        self.gate
    }

    #[must_use]
    pub const fn gate_bound(&self) -> f32 {
        let GateForm::LowerBoundSigmoid { bound } = self.gate;
        bound
    }

    #[must_use]
    pub const fn rms_eps(&self) -> f32 {
        self.rms_eps
    }

    /// Flat `f32` count of one slot's convolution history across Q, K, and V (`3 * inner * 3`).
    #[must_use]
    pub const fn conv_slot_len(&self) -> usize {
        3 * self.inner() * IEEE_KDA_CONV_HISTORY
    }

    /// Flat `f32` count of one slot's recurrent state `S` (`heads * head_dim * head_dim`).
    #[must_use]
    pub const fn state_slot_len(&self) -> usize {
        self.heads * self.head_dim * self.head_dim
    }
}

impl TryFrom<KdaSpec> for IeeeKdaSpec {
    type Error = IeeeKdaError;

    fn try_from(spec: KdaSpec) -> Result<Self, Self::Error> {
        Self::new(
            spec.heads(),
            spec.head_dim(),
            spec.gate_form(),
            spec.rms_eps(),
        )
    }
}

/// Immutable layer parameters consumed by the KDA state/recurrence kernel.
#[derive(Debug, Clone, Copy)]
pub struct IeeeKdaLayerParams<'a> {
    /// `ssm_conv1d_q.weight`: `[inner][KDA_CONV_KERNEL]`, oldest tap first.
    pub q_conv_w: &'a [f32],
    /// `ssm_conv1d_k.weight`: `[inner][KDA_CONV_KERNEL]`, oldest tap first.
    pub k_conv_w: &'a [f32],
    /// `ssm_conv1d_v.weight`: `[inner][KDA_CONV_KERNEL]`, oldest tap first.
    pub v_conv_w: &'a [f32],
    /// `ssm_dt.bias`: `[inner]`.
    pub dt_bias: &'a [f32],
    /// `ssm_a = -exp(A_log)`: `[heads]`.
    pub ssm_a: &'a [f32],
    /// `ssm_norm.weight`: `[head_dim]`.
    pub norm_w: &'a [f32],
}

impl IeeeKdaLayerParams<'_> {
    /// Validates every parameter slice length against `spec`.
    pub fn validate(&self, spec: &IeeeKdaSpec) -> Result<(), IeeeKdaError> {
        let conv_len = spec.inner() * KDA_CONV_KERNEL;
        check_len("q_conv_w", self.q_conv_w, conv_len)?;
        check_len("k_conv_w", self.k_conv_w, conv_len)?;
        check_len("v_conv_w", self.v_conv_w, conv_len)?;
        check_len("dt_bias", self.dt_bias, spec.inner())?;
        check_len("ssm_a", self.ssm_a, spec.heads())?;
        check_len("norm_w", self.norm_w, spec.head_dim())?;
        Ok(())
    }
}

/// Projected token inputs fed into one KDA layer (`count` columns or `count` contiguous tokens).
///
/// Every tensor is stored in row-major `[count][width]` layout.
#[derive(Debug, Clone, Copy)]
pub struct IeeeKdaProjectedInputs<'a> {
    /// `[count][inner]` (`attn_q * x`).
    pub q_proj: &'a [f32],
    /// `[count][inner]` (`attn_k * x`).
    pub k_proj: &'a [f32],
    /// `[count][inner]` (`attn_v * x`).
    pub v_proj: &'a [f32],
    /// `[count][inner]` (`ssm_f_b * (ssm_f_a * x)`).
    pub f_proj: &'a [f32],
    /// `[count][heads]` (`ssm_beta * x`, pre-sigmoid).
    pub beta_proj: &'a [f32],
    /// `[count][inner]` (`ssm_g_b * (ssm_g_a * x)`, pre-sigmoid output gate `z`).
    pub out_gate_proj: &'a [f32],
}

impl IeeeKdaProjectedInputs<'_> {
    /// Validates every input slice length for `count` columns/tokens against `spec`.
    pub fn validate(&self, spec: &IeeeKdaSpec, count: usize) -> Result<(), IeeeKdaError> {
        let inner_total = spec
            .inner()
            .checked_mul(count)
            .ok_or(IeeeKdaError::CapacityOverflow)?;
        let heads_total = spec
            .heads()
            .checked_mul(count)
            .ok_or(IeeeKdaError::CapacityOverflow)?;
        check_len("q_proj", self.q_proj, inner_total)?;
        check_len("k_proj", self.k_proj, inner_total)?;
        check_len("v_proj", self.v_proj, inner_total)?;
        check_len("f_proj", self.f_proj, inner_total)?;
        check_len("beta_proj", self.beta_proj, heads_total)?;
        check_len("out_gate_proj", self.out_gate_proj, inner_total)?;
        Ok(())
    }
}

/// `IeeeLane32` logistic sigmoid `rcp(1.0 + exp(-x))`.
#[inline]
#[must_use]
pub fn ieee_sigmoid_f32(x: f32) -> f32 {
    ieee_rcp_f32(ieee_add(1.0_f32, ieee_exp_f32(-x)))
}

/// `IeeeLane32` SiLU `x * sigmoid(x)`.
#[inline]
#[must_use]
pub fn ieee_silu_f32(x: f32) -> f32 {
    ieee_mul(x, ieee_sigmoid_f32(x))
}

/// 32-lane xor butterfly dot product over slices of equal length `d`:
/// lane `l in 0..32` accumulates `fma(a[i], b[i], acc)` over `i = l, l + 32, ... < d`, with
/// inactive lanes (`l >= d`) contributing `+0.0_f32`.
pub fn lane32_dot_f32(a: &[f32], b: &[f32]) -> Result<f32, IeeeKdaError> {
    if a.len() != b.len() {
        return Err(IeeeKdaError::Length {
            name: "lane32_dot b",
            expected: a.len(),
            actual: b.len(),
        });
    }
    let mut lanes = [0.0_f32; IEEE_LANE32_LANES];
    for (lane, acc) in lanes.iter_mut().enumerate() {
        let mut s = 0.0_f32;
        let mut i = lane;
        while i < a.len() {
            s = ieee_fma(a[i], b[i], s);
            i += IEEE_LANE32_LANES;
        }
        *acc = s;
    }
    Ok(butterfly_reduce_add_32(lanes))
}

/// 32-lane xor butterfly sum of squares over `x`:
/// lane `l in 0..32` accumulates `fma(x[i], x[i], acc)` over `i = l, l + 32, ... < x.len()`,
/// with inactive lanes contributing `+0.0_f32`.
#[must_use]
pub fn lane32_sum_sq_f32(x: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; IEEE_LANE32_LANES];
    for (lane, acc) in lanes.iter_mut().enumerate() {
        let mut s = 0.0_f32;
        let mut i = lane;
        while i < x.len() {
            s = ieee_fma(x[i], x[i], s);
            i += IEEE_LANE32_LANES;
        }
        *acc = s;
    }
    butterfly_reduce_add_32(lanes)
}

/// Single-channel causal `k = 4` depthwise convolution + SiLU under `IeeeLane32`.
///
/// Sums oldest tap to newest (`win[0]*w[0] + win[1]*w[1] + win[2]*w[2] + x*w[3]`) using unfused
/// [`ieee_mul`] and [`ieee_add`], shifts `x` into `window`, and returns [`ieee_silu_f32`].
#[inline]
pub fn conv_silu_channel_ieee(
    window: &mut [f32; IEEE_KDA_CONV_HISTORY],
    x: f32,
    weight: &[f32; KDA_CONV_KERNEL],
) -> f32 {
    let mut acc = 0.0_f32;
    acc = ieee_add(acc, ieee_mul(window[0], weight[0]));
    acc = ieee_add(acc, ieee_mul(window[1], weight[1]));
    acc = ieee_add(acc, ieee_mul(window[2], weight[2]));
    acc = ieee_add(acc, ieee_mul(x, weight[3]));
    window[0] = window[1];
    window[1] = window[2];
    window[2] = x;
    ieee_silu_f32(acc)
}

/// `IeeeLane32` per-channel forget gate `g = bound * sigmoid(-((f + dt_bias) * ssm_a))`.
pub fn gate_ieee(
    spec: &IeeeKdaSpec,
    f: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    out: &mut [f32],
) -> Result<(), IeeeKdaError> {
    check_len("f", f, spec.inner())?;
    check_len("dt_bias", dt_bias, spec.inner())?;
    check_len("ssm_a", ssm_a, spec.heads())?;
    check_len("gate out", out, spec.inner())?;
    let bound = spec.gate_bound();
    let d = spec.head_dim();
    for (h, &a) in ssm_a.iter().enumerate() {
        let base = h * d;
        for i in 0..d {
            let c = base + i;
            let t = ieee_mul(ieee_add(f[c], dt_bias[c]), a);
            out[c] = ieee_mul(ieee_sigmoid_f32(-t), bound);
        }
    }
    Ok(())
}

/// `IeeeLane32` per-head L2 normalization `x * rsqrt(sum_sq_lane32(x) + KDA_L2_EPS)`.
pub fn l2_norm_ieee(spec: &IeeeKdaSpec, x: &[f32], out: &mut [f32]) -> Result<(), IeeeKdaError> {
    check_len("l2 input", x, spec.inner())?;
    check_len("l2 out", out, spec.inner())?;
    let d = spec.head_dim();
    for (xh, oh) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        let sum_sq = lane32_sum_sq_f32(xh);
        let inv_norm = ieee_rsqrt_f32(ieee_add(sum_sq, KDA_L2_EPS));
        for (dst, &v) in oh.iter_mut().zip(xh) {
            *dst = ieee_mul(v, inv_norm);
        }
    }
    Ok(())
}

/// `IeeeLane32` per-head output RMSNorm times `weight` (`[head_dim]`).
pub fn output_norm_ieee(
    spec: &IeeeKdaSpec,
    o: &[f32],
    weight: &[f32],
    out: &mut [f32],
) -> Result<(), IeeeKdaError> {
    check_len("o", o, spec.inner())?;
    check_len("norm weight", weight, spec.head_dim())?;
    check_len("normed out", out, spec.inner())?;
    let d = spec.head_dim();
    let inv_d = ieee_rcp_f32(d as f32);
    for (oh, dh) in o.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        let sum_sq = lane32_sum_sq_f32(oh);
        let mean = ieee_mul(sum_sq, inv_d);
        let inv_rms = ieee_rsqrt_f32(ieee_add(mean, spec.rms_eps()));
        for ((dst, &ov), &wv) in dh.iter_mut().zip(oh).zip(weight) {
            *dst = ieee_mul(ieee_mul(ov, inv_rms), wv);
        }
    }
    Ok(())
}

/// `IeeeLane32` output gate in place: `normed *= sigmoid(gate)`.
pub fn output_gate_ieee(
    spec: &IeeeKdaSpec,
    normed: &mut [f32],
    gate: &[f32],
) -> Result<(), IeeeKdaError> {
    check_len("normed", normed, spec.inner())?;
    check_len("output gate", gate, spec.inner())?;
    for (dst, &g) in normed.iter_mut().zip(gate) {
        *dst = ieee_mul(*dst, ieee_sigmoid_f32(g));
    }
    Ok(())
}

/// Single-head, single-token `IeeeLane32` KDA step matching `glm_kda_head_token_step` in
/// `crates/backend-gpu-kernels/kernels/glm_kda.cu` bit-for-bit.
#[allow(clippy::too_many_arguments)]
fn head_token_step(
    spec: &IeeeKdaSpec,
    head: usize,
    conv_slot: &mut [f32],
    state_head: &mut [f32],
    params: &IeeeKdaLayerParams<'_>,
    q_proj_tok: &[f32],
    k_proj_tok: &[f32],
    v_proj_tok: &[f32],
    f_proj_tok: &[f32],
    beta_proj_tok: &[f32],
    out_gate_tok: &[f32],
    gated_out_tok: &mut [f32],
) {
    let d = spec.head_dim();
    let inner = spec.inner();
    let conv_proj_stride = inner * IEEE_KDA_CONV_HISTORY;
    let bound = spec.gate_bound();
    let ssm_a_h = params.ssm_a[head];
    let head_base = head * d;

    let mut q_buf = [0.0_f32; IEEE_KDA_MAX_HEAD_DIM];
    let mut k_buf = [0.0_f32; IEEE_KDA_MAX_HEAD_DIM];
    let mut v_buf = [0.0_f32; IEEE_KDA_MAX_HEAD_DIM];
    let mut decay = [0.0_f32; IEEE_KDA_MAX_HEAD_DIM];
    let mut o_buf = [0.0_f32; IEEE_KDA_MAX_HEAD_DIM];

    let (conv_q_all, rest) = conv_slot.split_at_mut(conv_proj_stride);
    let (conv_k_all, conv_v_all) = rest.split_at_mut(conv_proj_stride);

    // 1. Causal depthwise conv + SiLU for Q, K, V, and per-channel decay gate.
    for i in 0..d {
        let c = head_base + i;
        let w_off = c * KDA_CONV_KERNEL;
        let h_off = c * IEEE_KDA_CONV_HISTORY;

        let mut qw = [
            conv_q_all[h_off],
            conv_q_all[h_off + 1],
            conv_q_all[h_off + 2],
        ];
        let wt_q = [
            params.q_conv_w[w_off],
            params.q_conv_w[w_off + 1],
            params.q_conv_w[w_off + 2],
            params.q_conv_w[w_off + 3],
        ];
        q_buf[i] = conv_silu_channel_ieee(&mut qw, q_proj_tok[c], &wt_q);
        conv_q_all[h_off..h_off + IEEE_KDA_CONV_HISTORY].copy_from_slice(&qw);

        let mut kw = [
            conv_k_all[h_off],
            conv_k_all[h_off + 1],
            conv_k_all[h_off + 2],
        ];
        let wt_k = [
            params.k_conv_w[w_off],
            params.k_conv_w[w_off + 1],
            params.k_conv_w[w_off + 2],
            params.k_conv_w[w_off + 3],
        ];
        k_buf[i] = conv_silu_channel_ieee(&mut kw, k_proj_tok[c], &wt_k);
        conv_k_all[h_off..h_off + IEEE_KDA_CONV_HISTORY].copy_from_slice(&kw);

        let mut vw = [
            conv_v_all[h_off],
            conv_v_all[h_off + 1],
            conv_v_all[h_off + 2],
        ];
        let wt_v = [
            params.v_conv_w[w_off],
            params.v_conv_w[w_off + 1],
            params.v_conv_w[w_off + 2],
            params.v_conv_w[w_off + 3],
        ];
        v_buf[i] = conv_silu_channel_ieee(&mut vw, v_proj_tok[c], &wt_v);
        conv_v_all[h_off..h_off + IEEE_KDA_CONV_HISTORY].copy_from_slice(&vw);

        let t = ieee_mul(ieee_add(f_proj_tok[c], params.dt_bias[c]), ssm_a_h);
        let g_c = ieee_mul(ieee_sigmoid_f32(-t), bound);
        decay[i] = ieee_exp_f32(g_c);
    }

    // 2. Per-head L2 normalization of Q and K.
    let q_sum_sq = lane32_sum_sq_f32(&q_buf[..d]);
    let k_sum_sq = lane32_sum_sq_f32(&k_buf[..d]);
    let q_inv = ieee_rsqrt_f32(ieee_add(q_sum_sq, KDA_L2_EPS));
    let k_inv = ieee_rsqrt_f32(ieee_add(k_sum_sq, KDA_L2_EPS));
    for i in 0..d {
        q_buf[i] = ieee_mul(q_buf[i], q_inv);
        k_buf[i] = ieee_mul(k_buf[i], k_inv);
    }

    // 3. Per-head beta sigmoid and query scale.
    let beta_h = ieee_sigmoid_f32(beta_proj_tok[head]);
    let q_scale = ieee_rsqrt_f32(d as f32);

    // 4. Value-channel major recurrent delta rule: S[j][0..d].
    for j in 0..d {
        let s_row = &mut state_head[j * d..(j + 1) * d];
        for i in 0..d {
            s_row[i] = ieee_mul(s_row[i], decay[i]);
        }
        let mut dot_k_lanes = [0.0_f32; IEEE_LANE32_LANES];
        for (lane, acc) in dot_k_lanes.iter_mut().enumerate() {
            let mut s = 0.0_f32;
            let mut i = lane;
            while i < d {
                s = ieee_fma(s_row[i], k_buf[i], s);
                i += IEEE_LANE32_LANES;
            }
            *acc = s;
        }
        let dot_k = butterfly_reduce_add_32(dot_k_lanes);
        let delta_j = ieee_mul(ieee_sub(v_buf[j], dot_k), beta_h);

        for i in 0..d {
            s_row[i] = ieee_fma(k_buf[i], delta_j, s_row[i]);
        }
        let mut dot_q_lanes = [0.0_f32; IEEE_LANE32_LANES];
        for (lane, acc) in dot_q_lanes.iter_mut().enumerate() {
            let mut s = 0.0_f32;
            let mut i = lane;
            while i < d {
                s = ieee_fma(s_row[i], q_buf[i], s);
                i += IEEE_LANE32_LANES;
            }
            *acc = s;
        }
        let dot_q = butterfly_reduce_add_32(dot_q_lanes);
        o_buf[j] = ieee_mul(dot_q, q_scale);
    }

    // 5. Per-head output RMSNorm + sigmoid output gate.
    let o_sum_sq = lane32_sum_sq_f32(&o_buf[..d]);
    let inv_d = ieee_rcp_f32(d as f32);
    let mean = ieee_mul(o_sum_sq, inv_d);
    let inv_rms = ieee_rsqrt_f32(ieee_add(mean, spec.rms_eps()));
    for (j, (&ov, &wv)) in o_buf[..d].iter().zip(params.norm_w.iter()).enumerate() {
        let c = head_base + j;
        let normed = ieee_mul(ieee_mul(ov, inv_rms), wv);
        let sig_z = ieee_sigmoid_f32(out_gate_tok[c]);
        gated_out_tok[c] = ieee_mul(normed, sig_z);
    }
}

/// Multi-slot contiguous KDA state arena matching the GPU arena layout of `glm_kda.cu`:
/// - `conv_arena`: `[num_slots][3 (Q, K, V)][inner][3]` (oldest tap first)
/// - `state_arena`: `[num_slots][heads][head_dim (j)][head_dim (i)]` (value-channel major)
#[derive(Debug, Clone)]
pub struct IeeeKdaArena {
    spec: IeeeKdaSpec,
    num_slots: usize,
    conv_arena: Box<[f32]>,
    state_arena: Box<[f32]>,
}

impl IeeeKdaArena {
    /// Allocates a zeroed multi-slot KDA arena on the heap.
    pub fn new_boxed(spec: IeeeKdaSpec, num_slots: usize) -> Result<Box<Self>, IeeeKdaError> {
        if num_slots == 0 {
            return Err(IeeeKdaError::InvalidSpec("num_slots must be positive"));
        }
        let conv_total = spec
            .conv_slot_len()
            .checked_mul(num_slots)
            .filter(|&n| {
                n.checked_mul(core::mem::size_of::<f32>())
                    .is_some_and(|b| isize::try_from(b).is_ok())
            })
            .ok_or(IeeeKdaError::CapacityOverflow)?;
        let state_total = spec
            .state_slot_len()
            .checked_mul(num_slots)
            .filter(|&n| {
                n.checked_mul(core::mem::size_of::<f32>())
                    .is_some_and(|b| isize::try_from(b).is_ok())
            })
            .ok_or(IeeeKdaError::CapacityOverflow)?;
        Ok(Box::new(Self {
            spec,
            num_slots,
            conv_arena: vec![0.0_f32; conv_total].into_boxed_slice(),
            state_arena: vec![0.0_f32; state_total].into_boxed_slice(),
        }))
    }

    #[must_use]
    pub const fn spec(&self) -> &IeeeKdaSpec {
        &self.spec
    }

    #[must_use]
    pub const fn num_slots(&self) -> usize {
        self.num_slots
    }

    /// Flat backing slice of all slots' convolution windows (`[num_slots][3][inner][3]`).
    #[must_use]
    pub fn conv_arena(&self) -> &[f32] {
        &self.conv_arena
    }

    /// Flat backing slice of all slots' recurrent states (`[num_slots][heads][d][d]`).
    #[must_use]
    pub fn state_arena(&self) -> &[f32] {
        &self.state_arena
    }

    fn check_slot(&self, slot: usize) -> Result<(), IeeeKdaError> {
        if slot < self.num_slots {
            Ok(())
        } else {
            Err(IeeeKdaError::SlotOutOfRange {
                slot,
                num_slots: self.num_slots,
            })
        }
    }

    /// Convolution windows of `slot` (`[3][inner][3]`).
    pub fn slot_conv(&self, slot: usize) -> Result<&[f32], IeeeKdaError> {
        self.check_slot(slot)?;
        let stride = self.spec.conv_slot_len();
        Ok(&self.conv_arena[slot * stride..(slot + 1) * stride])
    }

    /// Recurrent state `S` of `slot` (`[heads][head_dim][head_dim]`).
    pub fn slot_state(&self, slot: usize) -> Result<&[f32], IeeeKdaError> {
        self.check_slot(slot)?;
        let stride = self.spec.state_slot_len();
        Ok(&self.state_arena[slot * stride..(slot + 1) * stride])
    }

    /// Zeroes `slot`'s convolution windows and recurrent state `S`.
    pub fn reset_slot(&mut self, slot: usize) -> Result<(), IeeeKdaError> {
        self.check_slot(slot)?;
        let c_stride = self.spec.conv_slot_len();
        let s_stride = self.spec.state_slot_len();
        self.conv_arena[slot * c_stride..(slot + 1) * c_stride].fill(0.0);
        self.state_arena[slot * s_stride..(slot + 1) * s_stride].fill(0.0);
        Ok(())
    }

    /// Copies `slot`'s convolution windows and recurrent state `S` into caller-supplied buffers.
    pub fn write_slot_snapshot(
        &self,
        slot: usize,
        conv_dst: &mut [f32],
        state_dst: &mut [f32],
    ) -> Result<(), IeeeKdaError> {
        let conv_src = self.slot_conv(slot)?;
        let state_src = self.slot_state(slot)?;
        check_len("kda snapshot conv", conv_dst, conv_src.len())?;
        check_len("kda snapshot state", state_dst, state_src.len())?;
        conv_dst.copy_from_slice(conv_src);
        state_dst.copy_from_slice(state_src);
        Ok(())
    }

    /// Restores `slot`'s convolution windows and recurrent state `S` from snapshot buffers.
    pub fn restore_slot_snapshot(
        &mut self,
        slot: usize,
        conv_src: &[f32],
        state_src: &[f32],
    ) -> Result<(), IeeeKdaError> {
        self.check_slot(slot)?;
        let c_stride = self.spec.conv_slot_len();
        let s_stride = self.spec.state_slot_len();
        check_len("kda snapshot conv", conv_src, c_stride)?;
        check_len("kda snapshot state", state_src, s_stride)?;
        self.conv_arena[slot * c_stride..(slot + 1) * c_stride].copy_from_slice(conv_src);
        self.state_arena[slot * s_stride..(slot + 1) * s_stride].copy_from_slice(state_src);
        Ok(())
    }

    /// Batched multi-sequence single-token decode (`ColumnPlan`): advances each distinct slot in
    /// `slot_ids` by one token independently, writing `[k_cols][inner]` into `gated_out`.
    ///
    /// Every argument is validated before mutating any state slot; column `c` produces identical
    /// bits whether executed solo (`k_cols == 1`) or in any multi-column batch order.
    pub fn step_projected_batch(
        &mut self,
        slot_ids: &[u32],
        params: &IeeeKdaLayerParams<'_>,
        inputs: &IeeeKdaProjectedInputs<'_>,
        gated_out: &mut [f32],
    ) -> Result<(), IeeeKdaError> {
        let k_cols = slot_ids.len();
        if k_cols == 0 {
            return Err(IeeeKdaError::EmptyBatch);
        }
        for (idx, &raw_slot) in slot_ids.iter().enumerate() {
            let slot = raw_slot as usize;
            self.check_slot(slot)?;
            for &prev in &slot_ids[..idx] {
                if prev == raw_slot {
                    return Err(IeeeKdaError::DuplicateSlot { slot });
                }
            }
        }
        params.validate(&self.spec)?;
        inputs.validate(&self.spec, k_cols)?;
        let inner = self.spec.inner();
        let out_expected = inner
            .checked_mul(k_cols)
            .ok_or(IeeeKdaError::CapacityOverflow)?;
        check_len("gated_out", gated_out, out_expected)?;

        let heads = self.spec.heads();
        let d = self.spec.head_dim();
        let head_state_len = d * d;
        let c_stride = self.spec.conv_slot_len();
        let s_stride = self.spec.state_slot_len();

        for (col, &raw_slot) in slot_ids.iter().enumerate() {
            let slot = raw_slot as usize;
            let conv_slot = &mut self.conv_arena[slot * c_stride..(slot + 1) * c_stride];
            let state_slot = &mut self.state_arena[slot * s_stride..(slot + 1) * s_stride];
            let in_off = col * inner;
            let b_off = col * heads;
            let out_tok = &mut gated_out[in_off..in_off + inner];
            for head in 0..heads {
                let state_head =
                    &mut state_slot[head * head_state_len..(head + 1) * head_state_len];
                head_token_step(
                    &self.spec,
                    head,
                    conv_slot,
                    state_head,
                    params,
                    &inputs.q_proj[in_off..in_off + inner],
                    &inputs.k_proj[in_off..in_off + inner],
                    &inputs.v_proj[in_off..in_off + inner],
                    &inputs.f_proj[in_off..in_off + inner],
                    &inputs.beta_proj[b_off..b_off + heads],
                    &inputs.out_gate_proj[in_off..in_off + inner],
                    out_tok,
                );
            }
        }
        Ok(())
    }

    /// Multi-token sequence prefill on one slot (`slot_id`), advancing its convolution windows and
    /// recurrent state `S` sequentially across `t = 0..n_tokens`.
    ///
    /// Produces bit-identical `conv_arena`, `state_arena`, and `gated_out` to `n_tokens` sequential
    /// single-token calls of [`Self::step_projected_batch`] on `slot_id`.
    pub fn prefill_projected_slot(
        &mut self,
        slot_id: u32,
        params: &IeeeKdaLayerParams<'_>,
        inputs: &IeeeKdaProjectedInputs<'_>,
        n_tokens: usize,
        gated_out: &mut [f32],
    ) -> Result<(), IeeeKdaError> {
        if n_tokens == 0 {
            return Err(IeeeKdaError::EmptyBatch);
        }
        let slot = slot_id as usize;
        self.check_slot(slot)?;
        params.validate(&self.spec)?;
        inputs.validate(&self.spec, n_tokens)?;
        let inner = self.spec.inner();
        let out_expected = inner
            .checked_mul(n_tokens)
            .ok_or(IeeeKdaError::CapacityOverflow)?;
        check_len("gated_out", gated_out, out_expected)?;

        let heads = self.spec.heads();
        let d = self.spec.head_dim();
        let head_state_len = d * d;
        let c_stride = self.spec.conv_slot_len();
        let s_stride = self.spec.state_slot_len();
        let conv_slot = &mut self.conv_arena[slot * c_stride..(slot + 1) * c_stride];
        let state_slot = &mut self.state_arena[slot * s_stride..(slot + 1) * s_stride];

        for tok in 0..n_tokens {
            let in_off = tok * inner;
            let b_off = tok * heads;
            let out_tok = &mut gated_out[in_off..in_off + inner];
            for head in 0..heads {
                let state_head =
                    &mut state_slot[head * head_state_len..(head + 1) * head_state_len];
                head_token_step(
                    &self.spec,
                    head,
                    conv_slot,
                    state_head,
                    params,
                    &inputs.q_proj[in_off..in_off + inner],
                    &inputs.k_proj[in_off..in_off + inner],
                    &inputs.v_proj[in_off..in_off + inner],
                    &inputs.f_proj[in_off..in_off + inner],
                    &inputs.beta_proj[b_off..b_off + heads],
                    &inputs.out_gate_proj[in_off..in_off + inner],
                    out_tok,
                );
            }
        }
        Ok(())
    }
}

/// Single-sequence `IeeeLane32` KDA state (one-slot wrapper over [`IeeeKdaArena`]).
#[derive(Debug, Clone)]
pub struct IeeeKdaState {
    arena: Box<IeeeKdaArena>,
}

impl IeeeKdaState {
    /// Allocates a zeroed single-sequence KDA state on the heap.
    pub fn new_boxed(spec: IeeeKdaSpec) -> Result<Box<Self>, IeeeKdaError> {
        Ok(Box::new(Self {
            arena: IeeeKdaArena::new_boxed(spec, 1)?,
        }))
    }

    #[must_use]
    pub fn spec(&self) -> &IeeeKdaSpec {
        self.arena.spec()
    }

    /// Zeroes all convolution windows and recurrent state `S`.
    pub fn reset(&mut self) {
        let _ = self.arena.reset_slot(0);
    }

    /// Flat `[3][inner][3]` convolution windows (Q, K, V; oldest tap first).
    #[must_use]
    pub fn conv_windows(&self) -> &[f32] {
        self.arena.conv_arena()
    }

    /// Convolution window of one projection `p` (`[inner][3]`, oldest tap first).
    #[must_use]
    pub fn conv_window(&self, p: KdaProjection) -> &[f32] {
        let per_proj = self.spec().inner() * IEEE_KDA_CONV_HISTORY;
        let idx = match p {
            KdaProjection::Q => 0,
            KdaProjection::K => 1,
            KdaProjection::V => 2,
        };
        &self.arena.conv_arena()[idx * per_proj..(idx + 1) * per_proj]
    }

    /// Recurrent state `S` (`[heads][head_dim][head_dim]`, value-channel major).
    #[must_use]
    pub fn recurrent_state(&self) -> &[f32] {
        self.arena.state_arena()
    }

    /// Copies convolution windows and recurrent state `S` into caller-supplied snapshot buffers.
    pub fn write_snapshot(
        &self,
        conv_dst: &mut [f32],
        state_dst: &mut [f32],
    ) -> Result<(), IeeeKdaError> {
        self.arena.write_slot_snapshot(0, conv_dst, state_dst)
    }

    /// Restores convolution windows and recurrent state `S` from snapshot buffers.
    pub fn restore_snapshot(
        &mut self,
        conv_src: &[f32],
        state_src: &[f32],
    ) -> Result<(), IeeeKdaError> {
        self.arena.restore_slot_snapshot(0, conv_src, state_src)
    }

    /// Advances the sequence by one projected token, writing `[inner]` into `gated_out`.
    pub fn step_projected(
        &mut self,
        params: &IeeeKdaLayerParams<'_>,
        inputs: &IeeeKdaProjectedInputs<'_>,
        gated_out: &mut [f32],
    ) -> Result<(), IeeeKdaError> {
        self.arena
            .step_projected_batch(&[0], params, inputs, gated_out)
    }

    /// Advances the sequence by `n_tokens` contiguous projected tokens, writing `[n_tokens][inner]`
    /// into `gated_out`.
    pub fn prefill_projected(
        &mut self,
        params: &IeeeKdaLayerParams<'_>,
        inputs: &IeeeKdaProjectedInputs<'_>,
        n_tokens: usize,
        gated_out: &mut [f32],
    ) -> Result<(), IeeeKdaError> {
        self.arena
            .prefill_projected_slot(0, params, inputs, n_tokens, gated_out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kda::{KdaSpec, KdaState};
    use crate::splitmix64::SplitMix64;

    fn det_vec(rng: &mut SplitMix64, len: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|_| {
                let bits = (rng.next_u64() >> 40) as u32;
                let unit = (bits as f32) * (1.0_f32 / 16_777_216.0_f32) - 0.5_f32;
                unit * scale
            })
            .collect()
    }

    struct SynthLayer {
        q_conv_w: Vec<f32>,
        k_conv_w: Vec<f32>,
        v_conv_w: Vec<f32>,
        dt_bias: Vec<f32>,
        ssm_a: Vec<f32>,
        norm_w: Vec<f32>,
    }

    impl SynthLayer {
        fn new(spec: &IeeeKdaSpec, rng: &mut SplitMix64) -> Self {
            let inner = spec.inner();
            let conv_len = inner * KDA_CONV_KERNEL;
            Self {
                q_conv_w: det_vec(rng, conv_len, 1.2),
                k_conv_w: det_vec(rng, conv_len, 1.2),
                v_conv_w: det_vec(rng, conv_len, 1.2),
                dt_bias: det_vec(rng, inner, 0.8),
                ssm_a: (0..spec.heads())
                    .map(|_| -0.25_f32 - ((rng.next_u64() & 0xff) as f32) * 0.004_f32)
                    .collect(),
                norm_w: (0..spec.head_dim())
                    .map(|_| 0.75_f32 + ((rng.next_u64() & 0xff) as f32) * 0.002_f32)
                    .collect(),
            }
        }

        fn params(&self) -> IeeeKdaLayerParams<'_> {
            IeeeKdaLayerParams {
                q_conv_w: &self.q_conv_w,
                k_conv_w: &self.k_conv_w,
                v_conv_w: &self.v_conv_w,
                dt_bias: &self.dt_bias,
                ssm_a: &self.ssm_a,
                norm_w: &self.norm_w,
            }
        }
    }

    struct SynthInputs {
        q_proj: Vec<f32>,
        k_proj: Vec<f32>,
        v_proj: Vec<f32>,
        f_proj: Vec<f32>,
        beta_proj: Vec<f32>,
        out_gate_proj: Vec<f32>,
    }

    impl SynthInputs {
        fn new(spec: &IeeeKdaSpec, count: usize, rng: &mut SplitMix64) -> Self {
            let inner_total = spec.inner() * count;
            let heads_total = spec.heads() * count;
            Self {
                q_proj: det_vec(rng, inner_total, 2.0),
                k_proj: det_vec(rng, inner_total, 2.0),
                v_proj: det_vec(rng, inner_total, 2.0),
                f_proj: det_vec(rng, inner_total, 3.0),
                beta_proj: det_vec(rng, heads_total, 2.0),
                out_gate_proj: det_vec(rng, inner_total, 2.5),
            }
        }

        fn view(&self) -> IeeeKdaProjectedInputs<'_> {
            IeeeKdaProjectedInputs {
                q_proj: &self.q_proj,
                k_proj: &self.k_proj,
                v_proj: &self.v_proj,
                f_proj: &self.f_proj,
                beta_proj: &self.beta_proj,
                out_gate_proj: &self.out_gate_proj,
            }
        }

        fn slice_row(&self, spec: &IeeeKdaSpec, row: usize) -> IeeeKdaProjectedInputs<'_> {
            let inner = spec.inner();
            let heads = spec.heads();
            let i0 = row * inner;
            let b0 = row * heads;
            IeeeKdaProjectedInputs {
                q_proj: &self.q_proj[i0..i0 + inner],
                k_proj: &self.k_proj[i0..i0 + inner],
                v_proj: &self.v_proj[i0..i0 + inner],
                f_proj: &self.f_proj[i0..i0 + inner],
                beta_proj: &self.beta_proj[b0..b0 + heads],
                out_gate_proj: &self.out_gate_proj[i0..i0 + inner],
            }
        }
    }

    #[test]
    fn spec_validates_bounds_and_converts_from_kda_spec() -> Result<(), IeeeKdaError> {
        let gate = GateForm::LowerBoundSigmoid { bound: -5.0 };
        assert!(matches!(
            IeeeKdaSpec::new(0, 128, gate, 1e-5),
            Err(IeeeKdaError::InvalidSpec(_))
        ));
        assert!(matches!(
            IeeeKdaSpec::new(2, 0, gate, 1e-5),
            Err(IeeeKdaError::InvalidSpec(_))
        ));
        assert!(matches!(
            IeeeKdaSpec::new(2, IEEE_KDA_MAX_HEAD_DIM + 1, gate, 1e-5),
            Err(IeeeKdaError::InvalidSpec(_))
        ));
        assert!(matches!(
            IeeeKdaSpec::new(2, 16, GateForm::LowerBoundSigmoid { bound: 0.0 }, 1e-5),
            Err(IeeeKdaError::InvalidSpec(_))
        ));
        assert!(matches!(
            IeeeKdaSpec::new(2, 16, gate, 0.0),
            Err(IeeeKdaError::InvalidSpec(_))
        ));

        let kda_spec = KdaSpec::new(2, 128, gate, 1e-5)?;
        let ieee_spec = IeeeKdaSpec::try_from(kda_spec)?;
        assert_eq!(ieee_spec.heads(), 2);
        assert_eq!(ieee_spec.head_dim(), 128);
        assert_eq!(ieee_spec.inner(), 256);
        assert_eq!(ieee_spec.conv_slot_len(), 3 * 256 * 3);
        assert_eq!(ieee_spec.state_slot_len(), 2 * 128 * 128);
        Ok(())
    }

    #[test]
    fn prefill_equals_sequential_decode_and_snapshot_restore_is_bit_exact()
    -> Result<(), IeeeKdaError> {
        for &(heads, head_dim) in &[(2usize, 8usize), (2, 16), (2, 32), (2, 128)] {
            let spec = IeeeKdaSpec::new(
                heads,
                head_dim,
                GateForm::LowerBoundSigmoid { bound: -5.0 },
                1e-5,
            )?;
            let mut rng = SplitMix64::new(0x1337_0000_u64 + (head_dim as u64));
            let layer = SynthLayer::new(&spec, &mut rng);
            let n_tokens = 6;
            let inputs = SynthInputs::new(&spec, n_tokens, &mut rng);

            let mut prefill_state = IeeeKdaState::new_boxed(spec)?;
            let mut prefill_out = vec![0.0_f32; n_tokens * spec.inner()];
            prefill_state.prefill_projected(
                &layer.params(),
                &inputs.view(),
                n_tokens,
                &mut prefill_out,
            )?;

            let mut decode_state = IeeeKdaState::new_boxed(spec)?;
            let mut decode_out = vec![0.0_f32; n_tokens * spec.inner()];
            let mut snap_conv = vec![0.0_f32; spec.conv_slot_len()];
            let mut snap_rec = vec![0.0_f32; spec.state_slot_len()];
            for t in 0..n_tokens {
                let row = inputs.slice_row(&spec, t);
                let out_slice = &mut decode_out[t * spec.inner()..(t + 1) * spec.inner()];
                decode_state.step_projected(&layer.params(), &row, out_slice)?;
                if t == 2 {
                    decode_state.write_snapshot(&mut snap_conv, &mut snap_rec)?;
                }
            }

            assert_eq!(
                prefill_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                decode_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "prefill vs decode output mismatch for head_dim={head_dim}"
            );
            assert_eq!(
                prefill_state
                    .conv_windows()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                decode_state
                    .conv_windows()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
            );
            assert_eq!(
                prefill_state
                    .recurrent_state()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                decode_state
                    .recurrent_state()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
            );

            // Restore checkpoint at token 2 and replay tokens 3..6: bit-identical final state.
            let mut restored = IeeeKdaState::new_boxed(spec)?;
            restored.restore_snapshot(&snap_conv, &snap_rec)?;
            let mut tail_out = vec![0.0_f32; spec.inner()];
            for t in 3..n_tokens {
                let row = inputs.slice_row(&spec, t);
                restored.step_projected(&layer.params(), &row, &mut tail_out)?;
                assert_eq!(
                    tail_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    decode_out[t * spec.inner()..(t + 1) * spec.inner()]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
            }
            assert_eq!(
                restored
                    .recurrent_state()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                prefill_state
                    .recurrent_state()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
        }
        Ok(())
    }

    #[test]
    fn column_plan_batched_decode_is_bit_invariant_and_rejects_duplicate_slots()
    -> Result<(), IeeeKdaError> {
        let spec = IeeeKdaSpec::new(2, 128, GateForm::LowerBoundSigmoid { bound: -5.0 }, 1e-5)?;
        let mut rng = SplitMix64::new(0x55aa_1234);
        let layer = SynthLayer::new(&spec, &mut rng);
        let slot_ids = [2u32, 0, 3, 1];

        let mut arena = IeeeKdaArena::new_boxed(spec, 4)?;
        let mut solos: Vec<Box<IeeeKdaState>> = (0..4)
            .map(|_| IeeeKdaState::new_boxed(spec))
            .collect::<Result<_, _>>()?;

        // Reject duplicate slot before touching state.
        let one_step = SynthInputs::new(&spec, 2, &mut rng);
        let mut bad_out = vec![0.0_f32; 2 * spec.inner()];
        assert_eq!(
            arena.step_projected_batch(&[1, 1], &layer.params(), &one_step.view(), &mut bad_out),
            Err(IeeeKdaError::DuplicateSlot { slot: 1 })
        );
        assert!(arena.state_arena().iter().all(|&v| v == 0.0));

        for _step in 0..4 {
            let batch_inputs = SynthInputs::new(&spec, 4, &mut rng);
            let mut batch_out = vec![0.0_f32; 4 * spec.inner()];
            arena.step_projected_batch(
                &slot_ids,
                &layer.params(),
                &batch_inputs.view(),
                &mut batch_out,
            )?;

            for (col, &slot_u32) in slot_ids.iter().enumerate() {
                let slot = slot_u32 as usize;
                let row = batch_inputs.slice_row(&spec, col);
                let mut solo_out = vec![0.0_f32; spec.inner()];
                solos[slot].step_projected(&layer.params(), &row, &mut solo_out)?;

                assert_eq!(
                    batch_out[col * spec.inner()..(col + 1) * spec.inner()]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    solo_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                assert_eq!(
                    arena
                        .slot_conv(slot)?
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    solos[slot]
                        .conv_windows()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
                assert_eq!(
                    arena
                        .slot_state(slot)?
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    solos[slot]
                        .recurrent_state()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn ieee_kda_closely_tracks_cpu_kda_reference() -> Result<(), Box<dyn std::error::Error>> {
        let kda_spec = KdaSpec::new(2, 128, GateForm::LowerBoundSigmoid { bound: -5.0 }, 1e-5)?;
        let ieee_spec = IeeeKdaSpec::try_from(kda_spec)?;
        let mut rng = SplitMix64::new(0xface_b00c);
        let layer = SynthLayer::new(&ieee_spec, &mut rng);
        let inputs = SynthInputs::new(&ieee_spec, 5, &mut rng);

        let mut ieee_state = IeeeKdaState::new_boxed(ieee_spec)?;
        let mut cpu_state = KdaState::new_boxed(kda_spec);
        let inner = ieee_spec.inner();

        for t in 0..5 {
            let row = inputs.slice_row(&ieee_spec, t);
            let mut ieee_out = vec![0.0_f32; inner];
            ieee_state.step_projected(&layer.params(), &row, &mut ieee_out)?;

            let mut cq = vec![0.0_f32; inner];
            let mut ck = vec![0.0_f32; inner];
            let mut cv = vec![0.0_f32; inner];
            cpu_state.conv_silu(KdaProjection::Q, row.q_proj, &layer.q_conv_w, &mut cq)?;
            cpu_state.conv_silu(KdaProjection::K, row.k_proj, &layer.k_conv_w, &mut ck)?;
            cpu_state.conv_silu(KdaProjection::V, row.v_proj, &layer.v_conv_w, &mut cv)?;
            let mut q = vec![0.0_f32; inner];
            let mut k = vec![0.0_f32; inner];
            kda_spec.l2_norm(&cq, &mut q)?;
            kda_spec.l2_norm(&ck, &mut k)?;
            let mut g = vec![0.0_f32; inner];
            kda_spec.gate(row.f_proj, &layer.dt_bias, &layer.ssm_a, &mut g)?;
            let beta: Vec<f32> = row
                .beta_proj
                .iter()
                .copied()
                .map(crate::ggml_ops::sigmoid)
                .collect();
            let mut o = vec![0.0_f32; inner];
            cpu_state.delta_rule(&q, &k, &cv, &g, &beta, &mut o)?;
            let mut cpu_out = vec![0.0_f32; inner];
            kda_spec.output_norm(&o, &layer.norm_w, &mut cpu_out)?;
            kda_spec.output_gate(&mut cpu_out, row.out_gate_proj)?;

            let max_diff = ieee_out
                .iter()
                .zip(cpu_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "step {t}: IeeeLane32 KDA diverged from CPU KDA by {max_diff}"
            );
        }
        Ok(())
    }
}
