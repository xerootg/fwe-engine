//! Kimi delta attention (KDA): the token mixer of GLM-5.3-Flash's linear layers, in the llama.cpp
//! fork's CPU rounding (`docs/spec/glm-5.3-flash/SPEC.md` §6).
//!
//! One token of one sequence through one layer ([`KdaState::forward`]):
//!
//! 1. the q, k and v projections of the normed input, each through its own causal depthwise conv
//!    over the last [`KDA_CONV_KERNEL`] rows of that projection, then SiLU;
//! 2. a forget gate per channel, `g = bound * sigmoid(-a_h * (f_b(f_a x) + dt_bias))` with
//!    `a_h = -exp(A_log_h)` per head ([`KdaSpec::gate`]), and `beta = sigmoid(b x)` per head;
//! 3. q and k L2-normalised per head ([`KdaSpec::l2_norm`]);
//! 4. the delta rule per head with a decay `exp(g)` per key channel ([`KdaState::delta_rule`]);
//! 5. a per-head RMSNorm times its weight ([`KdaSpec::output_norm`]), gated by
//!    `sigmoid(g_b(g_a x))` ([`KdaSpec::output_gate`]), then the output projection.
//!
//! Every op rounds as the fork's CPU build does: the element-wise ops, dots and reductions are
//! [`crate::ggml_ops`] and [`crate::ggml_dot`] (the NEON contract), each ggml graph op rounds on
//! its own, and the few places where GCC fused a multiply into an add are named below. Qwen's
//! gated delta net ([`crate::gdn`]) is the same recurrence with one decay per head, in Qwen's
//! rounding contract; the two share no code because they share no rounding.

use core::fmt;

use crate::ggml_dot::DotMatrix;
use crate::ggml_ops::{OpError, rms_norm, sigmoid, silu, vec_dot_f32, vec_mad_f32};
use crate::quant::QuantError;

/// Taps of the short causal conv (4 in every KDA checkpoint). The fork's `ssm_conv` sums the four
/// products, each rounded, from the oldest tap on; at another width GCC's code for it would fuse
/// some of them, so the width is fixed here.
pub const KDA_CONV_KERNEL: usize = 4;

/// Epsilon of the q and k L2 norm (the fork's `l2_eps`, FLA's value).
pub const KDA_L2_EPS: f32 = 1e-6;

/// How the forget gate maps its pre-activation to a log-decay.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GateForm {
    /// `g = bound * sigmoid(-t)` for the pre-activation `t = (f + dt_bias) * ssm_a`, so `g` lies
    /// in `[bound, 0]`. Equals the model's `bound * sigmoid(exp(A_log) * (f + dt_bias))`. (The
    /// fork's softplus form for checkpoints without a bound is used by no GLM checkpoint.)
    LowerBoundSigmoid { bound: f32 },
}

/// One of the three convolved projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KdaProjection {
    Q,
    K,
    V,
}

impl KdaProjection {
    const fn index(self) -> usize {
        match self {
            Self::Q => 0,
            Self::K => 1,
            Self::V => 2,
        }
    }
}

/// Why a KDA step could not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KdaError {
    /// The spec is not one the ops can run: no heads, or a head width that is not a positive
    /// multiple of ggml's f32 dot step.
    InvalidSpec(&'static str),
    /// A slice has the wrong length.
    Length {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    /// A weight matrix's size does not fit its shape.
    Quant(QuantError),
    /// A ggml op refused its input.
    Op(OpError),
}

impl From<QuantError> for KdaError {
    fn from(e: QuantError) -> Self {
        Self::Quant(e)
    }
}

impl From<OpError> for KdaError {
    fn from(e: OpError) -> Self {
        Self::Op(e)
    }
}

impl fmt::Display for KdaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpec(why) => write!(f, "invalid KDA spec: {why}"),
            Self::Length {
                name,
                expected,
                actual,
            } => write!(f, "{name}: expected {expected} values, got {actual}"),
            Self::Quant(e) => write!(f, "KDA weight: {e}"),
            Self::Op(e) => write!(f, "KDA op: {e}"),
        }
    }
}

impl std::error::Error for KdaError {}

fn check_len(name: &'static str, slice: &[f32], expected: usize) -> Result<(), KdaError> {
    if slice.len() == expected {
        Ok(())
    } else {
        Err(KdaError::Length {
            name,
            expected,
            actual: slice.len(),
        })
    }
}

/// Shape and constants of a KDA layer: `heads` heads of `head_dim` key and value channels (q, k
/// and v have the same heads), the forget gate's form and the output RMSNorm's epsilon. The
/// low-rank gate projections (`f_a`, `g_a`) have `head_dim` rows, as the model defines them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KdaSpec {
    heads: usize,
    head_dim: usize,
    gate: GateForm,
    rms_eps: f32,
}

impl KdaSpec {
    /// Checks that the ops can run at this shape: at least one head, a head width that is a
    /// positive multiple of [`crate::ggml_ops::F32_DOT_STEP`], a finite negative gate bound (so
    /// every decay lies in `(0, 1]`) and a finite positive RMS epsilon.
    pub fn new(
        heads: usize,
        head_dim: usize,
        gate: GateForm,
        rms_eps: f32,
    ) -> Result<Self, KdaError> {
        if heads == 0 {
            return Err(KdaError::InvalidSpec("no heads"));
        }
        if head_dim == 0 || !head_dim.is_multiple_of(crate::ggml_ops::F32_DOT_STEP) {
            return Err(KdaError::InvalidSpec(
                "head width is not a positive multiple of the f32 dot step",
            ));
        }
        let GateForm::LowerBoundSigmoid { bound } = gate;
        if !(bound.is_finite() && bound < 0.0) {
            return Err(KdaError::InvalidSpec(
                "gate bound is not finite and negative",
            ));
        }
        if !(rms_eps.is_finite() && rms_eps > 0.0) {
            return Err(KdaError::InvalidSpec(
                "RMS epsilon is not finite and positive",
            ));
        }
        let fits = heads
            .checked_mul(head_dim)
            .and_then(|inner| inner.checked_mul(head_dim.max(KDA_CONV_KERNEL)))
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .is_some_and(|bytes| isize::try_from(bytes).is_ok());
        if !fits {
            return Err(KdaError::InvalidSpec("state size overflows"));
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
    pub const fn gate_form(&self) -> GateForm {
        self.gate
    }

    #[must_use]
    pub const fn rms_eps(&self) -> f32 {
        self.rms_eps
    }

    /// Channels of q, k, v, the gate and the output before `o_proj`: `heads * head_dim`.
    #[must_use]
    pub const fn inner(&self) -> usize {
        self.heads * self.head_dim
    }

    /// The forget gate of one token from `f = f_b(f_a x)` (`[inner]`), `dt_bias` (`[inner]`) and
    /// `ssm_a = -exp(A_log)` (`[heads]`): `t = (f + dt_bias) * ssm_a`, then the gate form. Each
    /// step is its own ggml op (`add`, `mul`, `scale`, `sigmoid`, `scale`) and rounds on its own.
    pub fn gate(
        &self,
        f: &[f32],
        dt_bias: &[f32],
        ssm_a: &[f32],
        out: &mut [f32],
    ) -> Result<(), KdaError> {
        check_len("f", f, self.inner())?;
        check_len("dt_bias", dt_bias, self.inner())?;
        check_len("ssm_a", ssm_a, self.heads)?;
        check_len("gate out", out, self.inner())?;
        let GateForm::LowerBoundSigmoid { bound } = self.gate;
        for (((o, &fv), &dt), &a) in out.iter_mut().zip(f).zip(dt_bias).zip(
            ssm_a
                .iter()
                .flat_map(|a| core::iter::repeat_n(a, self.head_dim)),
        ) {
            let t = (fv + dt) * a;
            *o = sigmoid(-t) * bound;
        }
        Ok(())
    }

    /// The fork's L2 norm of each head of `x` (`[inner]`): `ggml_rms_norm` with `eps / head_dim`,
    /// then `ggml_scale` by `1 / sqrtf(head_dim)`, which is `x / sqrt(sum x^2 + eps)` in another
    /// rounding.
    pub fn l2_norm(&self, x: &[f32], out: &mut [f32]) -> Result<(), KdaError> {
        check_len("l2 input", x, self.inner())?;
        check_len("l2 out", out, self.inner())?;
        let n = self.head_dim as f32;
        let scale = 1.0 / n.sqrt();
        for (xh, oh) in x
            .chunks_exact(self.head_dim)
            .zip(out.chunks_exact_mut(self.head_dim))
        {
            rms_norm(xh, KDA_L2_EPS / n, oh)?;
            for v in oh.iter_mut() {
                *v *= scale;
            }
        }
        Ok(())
    }

    /// The output norm of one token: per head, `ggml_rms_norm(o)` times `weight` (`[head_dim]`),
    /// two ops, two roundings.
    pub fn output_norm(&self, o: &[f32], weight: &[f32], out: &mut [f32]) -> Result<(), KdaError> {
        check_len("o", o, self.inner())?;
        check_len("norm weight", weight, self.head_dim)?;
        check_len("normed out", out, self.inner())?;
        for (oh, dh) in o
            .chunks_exact(self.head_dim)
            .zip(out.chunks_exact_mut(self.head_dim))
        {
            rms_norm(oh, self.rms_eps, dh)?;
            for (d, &w) in dh.iter_mut().zip(weight) {
                *d *= w;
            }
        }
        Ok(())
    }

    /// The output gate in place: `normed *= sigmoid(gate)`, `gate = g_b(g_a x)` (`[inner]`).
    pub fn output_gate(&self, normed: &mut [f32], gate: &[f32]) -> Result<(), KdaError> {
        check_len("normed", normed, self.inner())?;
        check_len("output gate", gate, self.inner())?;
        for (d, &g) in normed.iter_mut().zip(gate) {
            *d *= sigmoid(g);
        }
        Ok(())
    }
}

/// The weights of one KDA layer, as the GGUF stores them.
#[derive(Debug, Clone, Copy)]
pub struct KdaWeights<'a> {
    /// `attn_q`, `attn_k`, `attn_v`: `[inner]` rows of `hidden`.
    pub q: DotMatrix<'a>,
    pub k: DotMatrix<'a>,
    pub v: DotMatrix<'a>,
    /// `ssm_conv1d_{q,k,v}`: `[inner][KDA_CONV_KERNEL]`, oldest tap first.
    pub q_conv: &'a [f32],
    pub k_conv: &'a [f32],
    pub v_conv: &'a [f32],
    /// `ssm_f_a` (`head_dim` rows of `hidden`) and `ssm_f_b` (`inner` rows of `head_dim`).
    pub f_a: DotMatrix<'a>,
    pub f_b: DotMatrix<'a>,
    /// `ssm_dt.bias`: `[inner]`.
    pub dt_bias: &'a [f32],
    /// `ssm_a = -exp(A_log)`: `[heads]`.
    pub ssm_a: &'a [f32],
    /// `ssm_beta`: `heads` rows of `hidden`.
    pub beta: DotMatrix<'a>,
    /// `ssm_g_a` (`head_dim` rows of `hidden`) and `ssm_g_b` (`inner` rows of `head_dim`).
    pub g_a: DotMatrix<'a>,
    pub g_b: DotMatrix<'a>,
    /// `ssm_norm`: `[head_dim]`.
    pub norm: &'a [f32],
    /// `attn_output`: `hidden` rows of `inner`.
    pub out: DotMatrix<'a>,
}

impl KdaWeights<'_> {
    fn conv(&self, p: KdaProjection) -> &[f32] {
        match p {
            KdaProjection::Q => self.q_conv,
            KdaProjection::K => self.k_conv,
            KdaProjection::V => self.v_conv,
        }
    }
}

/// Working rows of [`KdaState::forward`], allocated once with the state (the projections still
/// allocate their quantized activation rows).
#[derive(Debug, Clone)]
struct Scratch {
    proj: [Vec<f32>; 3],
    conv: [Vec<f32>; 3],
    q: Vec<f32>,
    k: Vec<f32>,
    low: Vec<f32>,
    f: Vec<f32>,
    g: Vec<f32>,
    beta: Vec<f32>,
    out_gate: Vec<f32>,
    o: Vec<f32>,
    gated: Vec<f32>,
    decay: Vec<f32>,
    delta: Vec<f32>,
}

/// One sequence's state in one KDA layer: the conv windows and the recurrent state `S`.
#[derive(Debug, Clone)]
pub struct KdaState {
    spec: KdaSpec,
    /// Per projection (q, k, v), per channel, the last `KDA_CONV_KERNEL - 1` projected values,
    /// oldest first: the fork's conv state layout.
    conv: [Vec<f32>; 3],
    /// `S` per head, stored transposed as the fork stores it: row `j` (value channel) holds
    /// `S[i][j]` for every key channel `i`, so `[heads][head_dim (j)][head_dim (i)]`.
    state: Vec<f32>,
    scratch: Scratch,
}

impl KdaState {
    /// A zero state (no tokens seen), on the heap.
    #[must_use]
    pub fn new_boxed(spec: KdaSpec) -> Box<Self> {
        let inner = spec.inner();
        let row = || vec![0.0_f32; inner];
        let d = spec.head_dim;
        Box::new(Self {
            spec,
            conv: core::array::from_fn(|_| vec![0.0; inner * (KDA_CONV_KERNEL - 1)]),
            state: vec![0.0; inner * d],
            scratch: Scratch {
                proj: core::array::from_fn(|_| row()),
                conv: core::array::from_fn(|_| row()),
                q: row(),
                k: row(),
                low: vec![0.0; d],
                f: row(),
                g: row(),
                beta: vec![0.0; spec.heads],
                out_gate: row(),
                o: row(),
                gated: row(),
                decay: vec![0.0; d],
                delta: vec![0.0; d],
            },
        })
    }

    #[must_use]
    pub const fn spec(&self) -> &KdaSpec {
        &self.spec
    }

    /// Zeroes the conv windows and `S` for a new sequence.
    pub fn reset(&mut self) {
        for w in &mut self.conv {
            w.fill(0.0);
        }
        self.state.fill(0.0);
    }

    /// `S` in the fork's layout (see the field doc): `[heads][head_dim][head_dim]`, value channel
    /// major.
    #[must_use]
    pub fn recurrent_state(&self) -> &[f32] {
        &self.state
    }

    /// The conv window of projection `p`: `[inner][KDA_CONV_KERNEL - 1]`, oldest first.
    #[must_use]
    pub fn conv_window(&self, p: KdaProjection) -> &[f32] {
        &self.conv[p.index()]
    }

    /// Flat `f32` element count across all three (`q, k, v`) convolution windows.
    #[must_use]
    pub fn total_conv_len(&self) -> usize {
        self.conv[0].len() * 3
    }

    /// Heap bytes owned by this state (convolution windows, recurrent `S`, and internal scratch).
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        let sc = &self.scratch;
        let f32_elems = self.conv.iter().map(Vec::len).sum::<usize>()
            + self.state.len()
            + sc.proj.iter().map(Vec::len).sum::<usize>()
            + sc.conv.iter().map(Vec::len).sum::<usize>()
            + sc.q.len()
            + sc.k.len()
            + sc.low.len()
            + sc.f.len()
            + sc.g.len()
            + sc.beta.len()
            + sc.out_gate.len()
            + sc.o.len()
            + sc.gated.len()
            + sc.decay.len()
            + sc.delta.len();
        f32_elems.saturating_mul(core::mem::size_of::<f32>())
    }

    /// Copies all three convolution windows (`q, k, v`) into `conv_dst` and recurrent `S` into
    /// `state_dst` with zero heap allocations.
    pub fn write_snapshot(
        &self,
        conv_dst: &mut [f32],
        state_dst: &mut [f32],
    ) -> Result<(), KdaError> {
        let per_proj = self.conv[0].len();
        check_len("kda snapshot conv", conv_dst, per_proj * 3)?;
        check_len("kda snapshot state", state_dst, self.state.len())?;
        for (i, w) in self.conv.iter().enumerate() {
            conv_dst[i * per_proj..(i + 1) * per_proj].copy_from_slice(w);
        }
        state_dst.copy_from_slice(&self.state);
        Ok(())
    }

    /// Restores all three convolution windows (`q, k, v`) from `conv_src` and recurrent `S` from
    /// `state_src` with zero heap allocations.
    pub fn restore_snapshot(
        &mut self,
        conv_src: &[f32],
        state_src: &[f32],
    ) -> Result<(), KdaError> {
        let per_proj = self.conv[0].len();
        check_len("kda snapshot conv", conv_src, per_proj * 3)?;
        check_len("kda snapshot state", state_src, self.state.len())?;
        for (i, w) in self.conv.iter_mut().enumerate() {
            w.copy_from_slice(&conv_src[i * per_proj..(i + 1) * per_proj]);
        }
        self.state.copy_from_slice(state_src);
        Ok(())
    }

    /// One token of projection `p`'s short conv, then SiLU: channel `c` of `out` is
    /// `silu(Σ_t window_t * weight[c][t])` over the window followed by `x[c]`, each product rounded
    /// and summed from the oldest tap (`ggml_ssm_conv`, which GCC vectorised without fusing); then
    /// `x` enters the window.
    pub fn conv_silu(
        &mut self,
        p: KdaProjection,
        x: &[f32],
        weight: &[f32],
        out: &mut [f32],
    ) -> Result<(), KdaError> {
        let inner = self.spec.inner();
        check_len("conv input", x, inner)?;
        check_len("conv weight", weight, inner * KDA_CONV_KERNEL)?;
        check_len("conv out", out, inner)?;
        conv_silu(&mut self.conv[p.index()], x, weight, out);
        Ok(())
    }

    /// One token of the delta rule in every head, from the normalised `q` and `k`, `v`, the
    /// forget gate `g` (all `[inner]`) and `beta` (`[heads]`); writes the attention output `o`
    /// (`[inner]`). Per head, as the fork's `gated_delta_net` runs it on the CPU:
    /// `S[i][:] *= expf(g[i])`; `delta[j] = (v[j] - dot(S[:][j], k)) * beta`;
    /// `S[:][j] += k * delta[j]` (fused); `o[j] = dot(S[:][j], q) * head_dim^-0.5`.
    pub fn delta_rule(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        g: &[f32],
        beta: &[f32],
        o: &mut [f32],
    ) -> Result<(), KdaError> {
        let inner = self.spec.inner();
        check_len("q", q, inner)?;
        check_len("k", k, inner)?;
        check_len("v", v, inner)?;
        check_len("g", g, inner)?;
        check_len("beta", beta, self.spec.heads)?;
        check_len("o", o, inner)?;
        let Scratch { decay, delta, .. } = &mut self.scratch;
        delta_rule(
            &self.spec,
            &mut self.state,
            decay,
            delta,
            [q, k, v, g],
            beta,
            o,
        )
    }

    /// Zero-allocation variant of [`Self::forward`] using caller-supplied activation quantization
    /// scratch `xq_scratch` and customizable `mat_vec_fn` dispatch.
    pub fn forward_with_ops<M, E, F>(
        &mut self,
        w: &KdaWeights<'_>,
        x: &[f32],
        xq_scratch: &mut [u8],
        out: &mut [f32],
        mut mat_vec_fn: F,
    ) -> Result<(), E>
    where
        E: From<KdaError> + From<M>,
        F: FnMut(DotMatrix<'_>, &[f32], &mut [u8], &mut [f32]) -> Result<(), M>,
    {
        let Self {
            spec,
            conv,
            state,
            scratch: sc,
        } = self;
        let inner = spec.inner();
        let projections = [KdaProjection::Q, KdaProjection::K, KdaProjection::V];
        for p in projections {
            check_len("conv weight", w.conv(p), inner * KDA_CONV_KERNEL)?;
        }
        check_len("norm weight", w.norm, spec.head_dim)?;
        w.out
            .check_shape(out.len(), inner)
            .map_err(KdaError::from)?;
        for (mat, cols) in [
            (w.q, x.len()),
            (w.k, x.len()),
            (w.v, x.len()),
            (w.f_a, x.len()),
            (w.f_b, spec.head_dim),
            (w.beta, x.len()),
            (w.g_a, x.len()),
            (w.g_b, spec.head_dim),
            (w.out, inner),
        ] {
            let req = mat
                .weight()
                .activation_format()
                .row_bytes(cols)
                .map_err(KdaError::from)?;
            if xq_scratch.len() < req {
                return Err(KdaError::from(QuantError::InvalidBlockLength {
                    expected: req,
                    actual: xq_scratch.len(),
                })
                .into());
            }
        }
        for p in projections {
            let m = match p {
                KdaProjection::Q => w.q,
                KdaProjection::K => w.k,
                KdaProjection::V => w.v,
            };
            mat_vec_fn(m, x, xq_scratch, &mut sc.proj[p.index()])?;
        }
        mat_vec_fn(w.f_a, x, xq_scratch, &mut sc.low)?;
        mat_vec_fn(w.f_b, &sc.low, xq_scratch, &mut sc.f)?;
        spec.gate(&sc.f, w.dt_bias, w.ssm_a, &mut sc.g)?;
        mat_vec_fn(w.beta, x, xq_scratch, &mut sc.beta)?;
        for b in &mut sc.beta {
            *b = sigmoid(*b);
        }
        mat_vec_fn(w.g_a, x, xq_scratch, &mut sc.low)?;
        mat_vec_fn(w.g_b, &sc.low, xq_scratch, &mut sc.out_gate)?;

        for p in projections {
            let i = p.index();
            conv_silu(&mut conv[i], &sc.proj[i], w.conv(p), &mut sc.conv[i]);
        }
        spec.l2_norm(&sc.conv[0], &mut sc.q)?;
        spec.l2_norm(&sc.conv[1], &mut sc.k)?;
        delta_rule(
            spec,
            state,
            &mut sc.decay,
            &mut sc.delta,
            [&sc.q, &sc.k, &sc.conv[2], &sc.g],
            &sc.beta,
            &mut sc.o,
        )?;
        spec.output_norm(&sc.o, w.norm, &mut sc.gated)?;
        spec.output_gate(&mut sc.gated, &sc.out_gate)?;
        mat_vec_fn(w.out, &sc.gated, xq_scratch, out)?;
        Ok(())
    }

    /// One token through the whole layer: `x` is the layer's normed input (`[hidden]`), `out` the
    /// mixer output (`[hidden]`). Every projection runs, and every slice and weight size is
    /// checked, before the conv windows or `S` change, so a size error leaves the state as it was.
    /// Non-finite values flow through the ops as they do in the fork, except into the output
    /// projection: quantizing a non-finite row fails with [`QuantError::NonFiniteInput`], and by
    /// then the state has taken the token.
    pub fn forward(
        &mut self,
        w: &KdaWeights<'_>,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), KdaError> {
        let max_cols = x.len().max(self.spec.inner()).max(self.spec.head_dim);
        let scratch_len = crate::ggml_dot::max_activation_scratch_bytes(max_cols).unwrap_or(0);
        let mut xq_scratch = vec![0_u8; scratch_len];
        self.forward_with_ops(w, x, &mut xq_scratch, out, |m, xin, xq, dst| {
            m.mat_vec_with_scratch(xin, xq, dst)
        })
    }
}

/// [`KdaState::delta_rule`] with lengths checked; `qkvg` is q, k, v and g.
fn delta_rule(
    spec: &KdaSpec,
    state: &mut [f32],
    decay: &mut [f32],
    delta: &mut [f32],
    qkvg: [&[f32]; 4],
    beta: &[f32],
    o: &mut [f32],
) -> Result<(), KdaError> {
    let d = spec.head_dim;
    let scale = 1.0 / (d as f32).sqrt();
    let [q, k, v, g] = qkvg;
    for (h, s) in state.chunks_exact_mut(d * d).enumerate() {
        let head = h * d..(h + 1) * d;
        let (qh, kh) = (&q[head.clone()], &k[head.clone()]);
        for (e, &gv) in decay.iter_mut().zip(&g[head.clone()]) {
            *e = gv.exp();
        }
        for row in s.chunks_exact_mut(d) {
            for (x, &e) in row.iter_mut().zip(decay.iter()) {
                *x *= e;
            }
        }
        for ((dj, row), &vj) in delta
            .iter_mut()
            .zip(s.chunks_exact(d))
            .zip(&v[head.clone()])
        {
            *dj = (vj - vec_dot_f32(row, kh)?) * beta[h];
        }
        for (row, &dj) in s.chunks_exact_mut(d).zip(delta.iter()) {
            vec_mad_f32(row, kh, dj)?;
        }
        for (oj, row) in o[head].iter_mut().zip(s.chunks_exact(d)) {
            *oj = vec_dot_f32(row, qh)? * scale;
        }
    }
    Ok(())
}

/// [`KdaState::conv_silu`] on one projection's window, lengths already checked.
fn conv_silu(window: &mut [f32], x: &[f32], weight: &[f32], out: &mut [f32]) {
    const HISTORY: usize = KDA_CONV_KERNEL - 1;
    let windows = window.as_chunks_mut::<HISTORY>().0.iter_mut().zip(x);
    let taps = weight.as_chunks::<KDA_CONV_KERNEL>().0;
    for ((o, (win, &xc)), w) in out.iter_mut().zip(windows).zip(taps) {
        let mut acc = 0.0_f32;
        for (&s, &c) in win.iter().chain(core::iter::once(&xc)).zip(w) {
            acc += s * c;
        }
        *o = acc;
        win.copy_within(1.., 0);
        win[HISTORY - 1] = xc;
    }
    silu(out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_dot::DotWeight;

    fn spec() -> Result<KdaSpec, KdaError> {
        KdaSpec::new(2, 16, GateForm::LowerBoundSigmoid { bound: -5.0 }, 1e-5)
    }

    #[test]
    fn spec_needs_heads_and_whole_dot_steps() {
        let gate = GateForm::LowerBoundSigmoid { bound: -5.0 };
        assert!(matches!(
            KdaSpec::new(0, 16, gate, 1e-5),
            Err(KdaError::InvalidSpec(_))
        ));
        assert!(matches!(
            KdaSpec::new(2, 8, gate, 1e-5),
            Err(KdaError::InvalidSpec(_))
        ));
        assert!(matches!(
            KdaSpec::new(usize::MAX, 16, gate, 1e-5),
            Err(KdaError::InvalidSpec(_))
        ));
        for bound in [0.0, 1.0, f32::NAN, f32::NEG_INFINITY] {
            let gate = GateForm::LowerBoundSigmoid { bound };
            assert!(matches!(
                KdaSpec::new(2, 16, gate, 1e-5),
                Err(KdaError::InvalidSpec(_))
            ));
        }
        for eps in [0.0, -1e-5, f32::NAN] {
            assert!(matches!(
                KdaSpec::new(2, 16, gate, eps),
                Err(KdaError::InvalidSpec(_))
            ));
        }
    }

    #[test]
    fn conv_slides_the_window_and_sums_from_the_oldest_tap() -> Result<(), KdaError> {
        let spec = spec()?;
        let inner = spec.inner();
        let mut state = KdaState::new_boxed(spec);
        // Weights 1, 2, 3, 4 per channel; inputs 1, 2, 3, 4 on the four tokens.
        let weight: Vec<f32> = (0..inner).flat_map(|_| [1.0, 2.0, 3.0, 4.0]).collect();
        let mut out = vec![0.0; inner];
        for t in 1..=4 {
            state.conv_silu(KdaProjection::K, &vec![t as f32; inner], &weight, &mut out)?;
        }
        assert_eq!(&state.conv_window(KdaProjection::K)[..3], &[2.0, 3.0, 4.0]);
        assert!(
            state
                .conv_window(KdaProjection::Q)
                .iter()
                .all(|&v| v == 0.0)
        );
        // 1*1 + 2*2 + 3*3 + 4*4 = 30, through SiLU.
        let mut want = [30.0_f32; 4];
        crate::ggml_ops::silu(&mut want);
        assert_eq!(out[0], want[0]);
        Ok(())
    }

    #[test]
    fn forward_errors_leave_the_state_unchanged() -> Result<(), KdaError> {
        let spec = spec()?;
        let inner = spec.inner();
        let mut state = KdaState::new_boxed(spec);
        let weight = vec![0.5; inner * KDA_CONV_KERNEL];
        let mut out = vec![0.0; inner];
        state.conv_silu(KdaProjection::V, &vec![1.0; inner], &weight, &mut out)?;
        let before = state.clone();

        let empty = DotMatrix::new(DotWeight::Q8_0, &[]);
        let norm = vec![1.0; spec.head_dim()];
        let short = vec![0.5; inner];
        let w = KdaWeights {
            q: empty,
            k: empty,
            v: empty,
            q_conv: &weight,
            k_conv: &weight,
            v_conv: &short,
            f_a: empty,
            f_b: empty,
            dt_bias: &short,
            ssm_a: &norm,
            beta: empty,
            g_a: empty,
            g_b: empty,
            norm: &norm,
            out: empty,
        };
        let mut y = vec![0.0; 32];
        let err = state.forward(&w, &[0.0; 32], &mut y);
        assert!(matches!(
            err,
            Err(KdaError::Length {
                name: "conv weight",
                ..
            })
        ));
        let w = KdaWeights {
            v_conv: &weight,
            ..w
        };
        assert!(matches!(
            state.forward(&w, &[0.0; 32], &mut y),
            Err(KdaError::Quant(_))
        ));
        assert_eq!(state.recurrent_state(), before.recurrent_state());
        assert_eq!(
            state.conv_window(KdaProjection::V),
            before.conv_window(KdaProjection::V)
        );
        Ok(())
    }

    #[test]
    fn a_late_projection_error_leaves_the_state_unchanged() -> Result<(), KdaError> {
        // Head width 32 and hidden 32, so every Q8_0 matrix has whole blocks; all weights are
        // zero blocks except `g_b`, which is empty and fails after seven projections have run.
        let spec = KdaSpec::new(2, 32, GateForm::LowerBoundSigmoid { bound: -5.0 }, 1e-5)?;
        let (inner, d, hidden) = (spec.inner(), spec.head_dim(), 32);
        let mut state = KdaState::new_boxed(spec);
        let conv = vec![0.5; inner * KDA_CONV_KERNEL];
        let mut out = vec![0.0; inner];
        state.conv_silu(KdaProjection::Q, &vec![1.0; inner], &conv, &mut out)?;
        let ones = vec![1.0; inner];
        let mut o = vec![0.0; inner];
        state.delta_rule(&ones, &ones, &ones, &vec![0.0; inner], &[1.0, 1.0], &mut o)?;
        assert!(state.recurrent_state().iter().any(|&x| x != 0.0));
        let before = state.clone();

        let blocks = |rows: usize, cols: usize| vec![0_u8; rows * cols / 32 * 34];
        let (wide, low, beta) = (blocks(inner, hidden), blocks(d, hidden), blocks(2, hidden));
        let (up, down) = (blocks(inner, d), blocks(hidden, inner));
        let m = |data| DotMatrix::new(DotWeight::Q8_0, data);
        let (dt, ssm_a, norm) = (vec![0.0; inner], vec![-1.0; 2], vec![1.0; d]);
        let w = KdaWeights {
            q: m(&wide),
            k: m(&wide),
            v: m(&wide),
            q_conv: &conv,
            k_conv: &conv,
            v_conv: &conv,
            f_a: m(&low),
            f_b: m(&up),
            dt_bias: &dt,
            ssm_a: &ssm_a,
            beta: m(&beta),
            g_a: m(&low),
            g_b: m(&[]),
            norm: &norm,
            out: m(&down),
        };
        let mut y = vec![0.0; hidden];
        assert!(matches!(
            state.forward(&w, &vec![1.0; hidden], &mut y),
            Err(KdaError::Quant(_))
        ));
        assert_eq!(state.recurrent_state(), before.recurrent_state());
        assert_eq!(
            state.conv_window(KdaProjection::Q),
            before.conv_window(KdaProjection::Q)
        );
        let w = KdaWeights { g_b: m(&up), ..w };
        // Undersized `xq_scratch` (sized for `hidden = 32` instead of `inner = 64`) must fail
        // before mutating `conv` or `S`.
        let mut short_xq = vec![0_u8; 34];
        assert!(matches!(
            state.forward_with_ops(
                &w,
                &vec![1.0; hidden],
                &mut short_xq,
                &mut y,
                |mat, xin, xq, dst| { mat.mat_vec_with_scratch(xin, xq, dst) }
            ),
            Err(KdaError::Quant(QuantError::InvalidBlockLength { .. }))
        ));
        assert_eq!(state.recurrent_state(), before.recurrent_state());
        assert_eq!(
            state.conv_window(KdaProjection::Q),
            before.conv_window(KdaProjection::Q)
        );
        // With every weight in place the token goes through: the windows shift and S decays.
        state.forward(&w, &vec![1.0; hidden], &mut y)?;
        assert_ne!(
            state.conv_window(KdaProjection::Q),
            before.conv_window(KdaProjection::Q)
        );
        assert_ne!(state.recurrent_state(), before.recurrent_state());
        Ok(())
    }

    #[test]
    fn delta_rule_stores_a_value_under_its_key() -> Result<(), KdaError> {
        let spec = spec()?;
        let (inner, d) = (spec.inner(), spec.head_dim());
        let mut state = KdaState::new_boxed(spec);
        // Unit key e_0 in head 0, beta 1, no decay (g = 0): S[0][:] becomes v, and reading with
        // q = e_0 returns v * d^-0.5.
        let mut k = vec![0.0; inner];
        k[0] = 1.0;
        let v: Vec<f32> = (0..inner).map(|i| i as f32).collect();
        let mut o = vec![0.0; inner];
        state.delta_rule(&k, &k, &v, &vec![0.0; inner], &[1.0, 1.0], &mut o)?;
        let scale = 1.0 / (d as f32).sqrt();
        for j in 0..d {
            assert_eq!(o[j], v[j] * scale);
            assert_eq!(state.recurrent_state()[j * d], v[j]);
        }
        assert!(o[d..].iter().all(|&x| x == 0.0));
        Ok(())
    }
}
