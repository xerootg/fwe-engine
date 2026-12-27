//! Gated DeltaNet (linear attention) state and recurrent decode step matching Qwen3.8 (`qwen3_5_text`).
//!
//! Matches `Qwen3_5GatedDeltaNet` and `torch_recurrent_gated_delta_rule` in
//! `docs/spec/qwen3.8-27b/modeling_qwen3_5.py` with heap-boxed state, atomic error safety
//! (no half-mutated state on failure), and zero hot-path allocations.

use core::fmt;

use crate::config::LinearAttentionSpec;
use crate::ops::{
    GdnOutputGateAct, MathError, l2_norm, rms_norm_gated_with_act, sigmoid, silu, softplus_f64,
};

/// Fixed epsilon used by Q/K L2 normalization inside `torch_recurrent_gated_delta_rule`.
pub const QK_L2_NORM_EPS: f32 = 1e-6;

/// Storage convention for the per-head decay parameter in Gated DeltaNet layers.
///
/// Raw checkpoints store `A_log` (`g = -exp(A_log) * softplus(a + dt_bias)`), while GGUF
/// (`ssm_a`) pre-computes `-exp(A_log)` (`g = ssm_a * softplus(a + dt_bias)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GdnDecayConvention {
    /// Raw checkpoint `A_log` parameter (`g = -exp(param) * softplus(a + dt_bias)`).
    LogA,
    /// Pre-negated exponential `ssm_a = -exp(A_log)` (`g = param * softplus(a + dt_bias)`).
    NegExpA,
}

/// Mapping from value head index `vh` (`0..num_value_heads`) to key/query head index `kh` (`0..num_key_heads`).
///
/// HuggingFace PyTorch checkpoints group contiguous value heads (`repeat_interleave`, `kh = vh / group`),
/// whereas GGUF checkpoints reorder value heads so `kh = vh % num_key_heads` (`ggml_repeat_4d`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GdnHeadMapping {
    /// Contiguous grouped mapping (`kh = vh / (num_value_heads / num_key_heads)`), PyTorch convention.
    Grouped,
    /// Cyclic tiled mapping (`kh = vh % num_key_heads`), GGUF convention.
    Cyclic,
}

impl GdnHeadMapping {
    /// Resolves key/query head index for value head `vh`.
    #[inline]
    #[must_use]
    pub const fn key_head(self, vh: usize, num_key_heads: usize, group_size: usize) -> usize {
        match self {
            Self::Grouped => vh / group_size,
            Self::Cyclic => vh % num_key_heads,
        }
    }
}

/// Heap-allocated per-layer recurrent and short-convolution state for one Gated DeltaNet layer.
#[derive(Debug, Clone)]
pub struct GdnLayerState {
    spec: LinearAttentionSpec,
    conv_dim: usize,
    /// Depthwise causal conv sliding window: `[conv_dim * conv_kernel_dim]` in `[channel, tap]` order.
    conv_window: Vec<f32>,
    /// Float32 recurrent associative memory: `[num_v_heads * key_head_dim * value_head_dim]`.
    recurrent_state: Vec<f32>,
    /// Pre-allocated per-head scratch for normalized q, k, and readout (zero hot-path allocs).
    q_norm_scratch: Vec<f32>,
    k_norm_scratch: Vec<f32>,
    head_out_scratch: Vec<f32>,
    /// Pre-allocated per-head discretization scratch (`(decay, beta)` per value head).
    discretized_scratch: Vec<(f32, f32)>,
}

impl GdnLayerState {
    /// Allocates zero-initialized GDN state on the heap for one linear-attention layer.
    pub fn new_boxed(spec: LinearAttentionSpec) -> Result<Box<Self>, GdnError> {
        let key_dim = spec
            .num_key_heads()
            .checked_mul(spec.key_head_dim())
            .ok_or(GdnError::CapacityOverflow)?;
        let value_dim = spec
            .num_value_heads()
            .checked_mul(spec.value_head_dim())
            .ok_or(GdnError::CapacityOverflow)?;
        let conv_dim = key_dim
            .checked_mul(2)
            .and_then(|v| v.checked_add(value_dim))
            .ok_or(GdnError::CapacityOverflow)?;
        let conv_elems = conv_dim
            .checked_mul(spec.conv_kernel_dim())
            .ok_or(GdnError::CapacityOverflow)?;
        let state_elems = spec
            .num_value_heads()
            .checked_mul(spec.key_head_dim())
            .and_then(|v| v.checked_mul(spec.value_head_dim()))
            .ok_or(GdnError::CapacityOverflow)?;
        Ok(Box::new(Self {
            spec,
            conv_dim,
            conv_window: vec![0.0_f32; conv_elems],
            recurrent_state: vec![0.0_f32; state_elems],
            q_norm_scratch: vec![0.0_f32; spec.key_head_dim()],
            k_norm_scratch: vec![0.0_f32; spec.key_head_dim()],
            head_out_scratch: vec![0.0_f32; spec.value_head_dim()],
            discretized_scratch: vec![(0.0_f32, 0.0_f32); spec.num_value_heads()],
        }))
    }

    /// Resets convolution and recurrent state to zero for a fresh sequence.
    pub fn reset(&mut self) {
        self.conv_window.fill(0.0);
        self.recurrent_state.fill(0.0);
    }

    #[must_use]
    pub const fn spec(&self) -> LinearAttentionSpec {
        self.spec
    }

    #[must_use]
    pub const fn conv_dim(&self) -> usize {
        self.conv_dim
    }

    #[must_use]
    pub fn recurrent_state(&self) -> &[f32] {
        &self.recurrent_state
    }

    #[must_use]
    pub fn conv_window(&self) -> &[f32] {
        &self.conv_window
    }

    /// Borrows the convolution sliding window and recurrent associative state together so a
    /// validated host backend (`fwe-backend-cpu`) can advance multiple columns in place without
    /// reallocating or breaking slice-length invariants.
    pub fn state_slices_mut(&mut self) -> (&mut [f32], &mut [f32]) {
        (&mut self.conv_window, &mut self.recurrent_state)
    }

    /// Total heap bytes backing this layer's convolution window, recurrent state, and scratch slices.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        core::mem::size_of_val(self.conv_window.as_slice())
            .saturating_add(core::mem::size_of_val(self.recurrent_state.as_slice()))
            .saturating_add(core::mem::size_of_val(self.q_norm_scratch.as_slice()))
            .saturating_add(core::mem::size_of_val(self.k_norm_scratch.as_slice()))
            .saturating_add(core::mem::size_of_val(self.head_out_scratch.as_slice()))
            .saturating_add(core::mem::size_of_val(self.discretized_scratch.as_slice()))
    }

    /// Restores convolution and recurrent state from previously captured slices atomically.
    pub fn restore_state(
        &mut self,
        conv_window: &[f32],
        recurrent_state: &[f32],
    ) -> Result<(), GdnError> {
        if conv_window.len() != self.conv_window.len() {
            return Err(GdnError::SliceLengthMismatch {
                name: "conv_window",
                expected: self.conv_window.len(),
                actual: conv_window.len(),
            });
        }
        if recurrent_state.len() != self.recurrent_state.len() {
            return Err(GdnError::SliceLengthMismatch {
                name: "recurrent_state",
                expected: self.recurrent_state.len(),
                actual: recurrent_state.len(),
            });
        }
        if !all_finite(conv_window) || !all_finite(recurrent_state) {
            return Err(GdnError::Math(MathError::NonFiniteValue));
        }
        self.conv_window.copy_from_slice(conv_window);
        self.recurrent_state.copy_from_slice(recurrent_state);
        Ok(())
    }

    /// Advances the depthwise causal Conv1d window by one token and applies SiLU into `mixed_out`.
    ///
    /// Validates all inputs and weights before mutating `conv_window` so errors leave state intact.
    /// `conv_weight` has layout `[conv_dim * conv_kernel_dim]` (`[channel, tap]` oldest-to-newest).
    pub fn causal_conv1d_step_silu(
        &mut self,
        mixed_qkv_in: &[f32],
        conv_weight: &[f32],
        mixed_out: &mut [f32],
    ) -> Result<(), GdnError> {
        let k = self.spec.conv_kernel_dim();
        if mixed_qkv_in.len() != self.conv_dim {
            return Err(GdnError::SliceLengthMismatch {
                name: "mixed_qkv_in",
                expected: self.conv_dim,
                actual: mixed_qkv_in.len(),
            });
        }
        if mixed_out.len() != self.conv_dim {
            return Err(GdnError::SliceLengthMismatch {
                name: "mixed_out",
                expected: self.conv_dim,
                actual: mixed_out.len(),
            });
        }
        if conv_weight.len() != self.conv_dim * k {
            return Err(GdnError::SliceLengthMismatch {
                name: "conv_weight",
                expected: self.conv_dim * k,
                actual: conv_weight.len(),
            });
        }
        if !all_finite(mixed_qkv_in) || !all_finite(conv_weight) {
            return Err(GdnError::Math(MathError::NonFiniteValue));
        }

        // Compute all channel outputs before shifting `conv_window` so overflow errors
        // leave `conv_window` completely untouched.
        for ch in 0..self.conv_dim {
            let base = ch * k;
            let win = &self.conv_window[base..base + k];
            let w = &conv_weight[base..base + k];
            let mut acc = 0.0_f32;
            for tap in 0..(k - 1) {
                acc = w[tap].mul_add(win[tap + 1], acc);
            }
            acc = w[k - 1].mul_add(mixed_qkv_in[ch], acc);
            let y = silu(acc);
            if !acc.is_finite() || !y.is_finite() {
                return Err(GdnError::Math(MathError::NonFiniteValue));
            }
            mixed_out[ch] = y;
        }

        for (win, &x) in self
            .conv_window
            .chunks_exact_mut(k)
            .zip(mixed_qkv_in.iter())
        {
            win.copy_within(1..k, 0);
            win[k - 1] = x;
        }
        Ok(())
    }

    /// Executes one recurrent Gated DeltaNet token update and SiLU-gated RMSNorm into `output`.
    ///
    /// Validates all slices, epsilon, and finiteness before mutating `recurrent_state` so any
    /// error leaves state untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn recurrent_step(
        &mut self,
        mixed_qkv_conv: &[f32],
        z: &[f32],
        a: &[f32],
        b: &[f32],
        a_param: &[f32],
        dt_bias: &[f32],
        decay_convention: GdnDecayConvention,
        head_mapping: GdnHeadMapping,
        norm_weight: &[f32],
        rms_norm_eps: f32,
        output: &mut [f32],
    ) -> Result<(), GdnError> {
        self.recurrent_step_with_gate_act(
            mixed_qkv_conv,
            z,
            a,
            b,
            a_param,
            dt_bias,
            decay_convention,
            head_mapping,
            GdnOutputGateAct::Silu,
            norm_weight,
            rms_norm_eps,
            output,
        )
    }

    /// Executes one recurrent Gated DeltaNet token update with explicit output gate activation
    /// (`GdnOutputGateAct::Silu` for Qwen3.8, `GdnOutputGateAct::Sigmoid` for Qwen4).
    ///
    /// Validates all slices, epsilon, and finiteness before mutating `recurrent_state` so any
    /// error leaves state untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn recurrent_step_with_gate_act(
        &mut self,
        mixed_qkv_conv: &[f32],
        z: &[f32],
        a: &[f32],
        b: &[f32],
        a_param: &[f32],
        dt_bias: &[f32],
        decay_convention: GdnDecayConvention,
        head_mapping: GdnHeadMapping,
        gate_act: GdnOutputGateAct,
        norm_weight: &[f32],
        rms_norm_eps: f32,
        output: &mut [f32],
    ) -> Result<(), GdnError> {
        let nk = self.spec.num_key_heads();
        let dk = self.spec.key_head_dim();
        let nv = self.spec.num_value_heads();
        let dv = self.spec.value_head_dim();
        let key_dim = nk * dk;
        let value_dim = nv * dv;
        let group = nv / nk;

        if mixed_qkv_conv.len() != self.conv_dim {
            return Err(GdnError::SliceLengthMismatch {
                name: "mixed_qkv_conv",
                expected: self.conv_dim,
                actual: mixed_qkv_conv.len(),
            });
        }
        if z.len() != value_dim {
            return Err(GdnError::SliceLengthMismatch {
                name: "z",
                expected: value_dim,
                actual: z.len(),
            });
        }
        if output.len() != value_dim {
            return Err(GdnError::SliceLengthMismatch {
                name: "output",
                expected: value_dim,
                actual: output.len(),
            });
        }
        if a.len() != nv {
            return Err(GdnError::SliceLengthMismatch {
                name: "a",
                expected: nv,
                actual: a.len(),
            });
        }
        if b.len() != nv {
            return Err(GdnError::SliceLengthMismatch {
                name: "b",
                expected: nv,
                actual: b.len(),
            });
        }
        if a_param.len() != nv {
            return Err(GdnError::SliceLengthMismatch {
                name: "a_param",
                expected: nv,
                actual: a_param.len(),
            });
        }
        if dt_bias.len() != nv {
            return Err(GdnError::SliceLengthMismatch {
                name: "dt_bias",
                expected: nv,
                actual: dt_bias.len(),
            });
        }
        if norm_weight.len() != dv {
            return Err(GdnError::SliceLengthMismatch {
                name: "norm_weight",
                expected: dv,
                actual: norm_weight.len(),
            });
        }
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
            return Err(GdnError::Math(MathError::InvalidEps));
        }
        if !all_finite(mixed_qkv_conv) || !all_finite(z) || !all_finite(norm_weight) {
            return Err(GdnError::Math(MathError::NonFiniteValue));
        }

        // Pre-compute and validate all per-head discretizations before mutating state.
        for vh in 0..nv {
            self.discretized_scratch[vh] =
                discretize_head(a[vh], b[vh], a_param[vh], dt_bias[vh], decay_convention)?;
        }

        let q_all = &mixed_qkv_conv[0..key_dim];
        let k_all = &mixed_qkv_conv[key_dim..key_dim * 2];
        let v_all = &mixed_qkv_conv[key_dim * 2..self.conv_dim];

        let q_scale = 1.0_f32 / (dk as f32).sqrt();

        for vh in 0..nv {
            let kh = head_mapping.key_head(vh, nk, group);
            let q_raw = &q_all[kh * dk..(kh + 1) * dk];
            let k_raw = &k_all[kh * dk..(kh + 1) * dk];
            let v_vec = &v_all[vh * dv..(vh + 1) * dv];

            l2_norm(q_raw, QK_L2_NORM_EPS, &mut self.q_norm_scratch)?;
            for qv in &mut self.q_norm_scratch {
                *qv *= q_scale;
            }
            l2_norm(k_raw, QK_L2_NORM_EPS, &mut self.k_norm_scratch)?;

            let (decay, beta) = self.discretized_scratch[vh];

            let state_base = vh * dk * dv;
            let state = &mut self.recurrent_state[state_base..state_base + dk * dv];

            for s in state.iter_mut() {
                *s *= decay;
            }

            for j in 0..dv {
                let v_j = v_vec[j];
                let mut kv_mem = 0.0_f32;
                for i in 0..dk {
                    kv_mem = state[i * dv + j].mul_add(self.k_norm_scratch[i], kv_mem);
                }
                let delta_j = (v_j - kv_mem) * beta;

                let mut out_j = 0.0_f32;
                for i in 0..dk {
                    let updated = self.k_norm_scratch[i].mul_add(delta_j, state[i * dv + j]);
                    state[i * dv + j] = updated;
                    out_j = updated.mul_add(self.q_norm_scratch[i], out_j);
                }
                self.head_out_scratch[j] = out_j;
            }

            let z_head = &z[vh * dv..(vh + 1) * dv];
            let dst_head = &mut output[vh * dv..(vh + 1) * dv];
            rms_norm_gated_with_act(
                &self.head_out_scratch,
                norm_weight,
                z_head,
                gate_act,
                rms_norm_eps,
                dst_head,
            )?;
        }

        Ok(())
    }
}

/// Optional post-column snapshot destination slices for [`GdnColumnsJob`].
#[derive(Debug)]
pub struct GdnSnapshotOut<'a> {
    /// Column index `col < k` whose post-step state must be copied out.
    pub col: usize,
    /// Destination slice of length `conv_dim * conv_kernel_dim`.
    pub conv_window: &'a mut [f32],
    /// Destination slice of length `num_value_heads * key_head_dim * value_head_dim`.
    pub recurrent_state: &'a mut [f32],
}

/// Runner-owned inputs, scratch, and outputs for advancing one Gated DeltaNet layer across `k`
/// columns on the host before binding the provider's layer weight slices (`conv_weight`,
/// `a_param`, `dt_bias`, `norm_weight`).
#[derive(Debug)]
pub struct GdnHostStep<'a> {
    pub state: &'a mut GdnLayerState,
    pub k: usize,
    pub mixed_qkv_in: &'a [f32],
    pub z: &'a [f32],
    pub a: &'a [f32],
    pub b: &'a [f32],
    pub decay_convention: GdnDecayConvention,
    pub head_mapping: GdnHeadMapping,
    pub gate_act: GdnOutputGateAct,
    pub rms_norm_eps: f32,
    pub snapshot: Option<GdnSnapshotOut<'a>>,
    pub mixed_conv_scratch: &'a mut [f32],
    pub output: &'a mut [f32],
}

impl<'a> GdnHostStep<'a> {
    /// Binds layer parameter slices to form a complete [`GdnColumnsJob`].
    #[must_use]
    pub fn into_job(
        self,
        conv_weight: &'a [f32],
        a_param: &'a [f32],
        dt_bias: &'a [f32],
        norm_weight: &'a [f32],
    ) -> GdnColumnsJob<'a> {
        GdnColumnsJob {
            state: self.state,
            k: self.k,
            mixed_qkv_in: self.mixed_qkv_in,
            z: self.z,
            a: self.a,
            b: self.b,
            conv_weight,
            a_param,
            dt_bias,
            norm_weight,
            decay_convention: self.decay_convention,
            head_mapping: self.head_mapping,
            gate_act: self.gate_act,
            rms_norm_eps: self.rms_norm_eps,
            snapshot: self.snapshot,
            mixed_conv_scratch: self.mixed_conv_scratch,
            output: self.output,
        }
    }
}

/// Borrowed inputs, scratch, and outputs for advancing one Gated DeltaNet layer across `k`
/// consecutive token columns on the host.
#[derive(Debug)]
pub struct GdnColumnsJob<'a> {
    pub state: &'a mut GdnLayerState,
    pub k: usize,
    pub mixed_qkv_in: &'a [f32],
    pub z: &'a [f32],
    pub a: &'a [f32],
    pub b: &'a [f32],
    pub conv_weight: &'a [f32],
    pub a_param: &'a [f32],
    pub dt_bias: &'a [f32],
    pub norm_weight: &'a [f32],
    pub decay_convention: GdnDecayConvention,
    pub head_mapping: GdnHeadMapping,
    pub gate_act: GdnOutputGateAct,
    pub rms_norm_eps: f32,
    pub snapshot: Option<GdnSnapshotOut<'a>>,
    /// Scratch buffer of length at least `k * state.conv_dim()` (or `state.conv_dim()` for
    /// single-column sequential execution).
    pub mixed_conv_scratch: &'a mut [f32],
    pub output: &'a mut [f32],
}

impl GdnColumnsJob<'_> {
    /// Executes the canonical sequential per-column `causal_conv1d_step_silu` +
    /// `recurrent_step_with_gate_act` reference loop.
    pub fn execute_reference(&mut self) -> Result<(), GdnError> {
        let spec = self.state.spec();
        let conv_dim = self.state.conv_dim();
        let conv_k = spec.conv_kernel_dim();
        let nv = spec.num_value_heads();
        let dk = spec.key_head_dim();
        let dv = spec.value_head_dim();
        let val_dim = nv * dv;
        let k = self.k;

        if k == 0 || self.mixed_qkv_in.len() != k.saturating_mul(conv_dim) {
            return Err(GdnError::SliceLengthMismatch {
                name: "mixed_qkv_in",
                expected: k.max(1).saturating_mul(conv_dim),
                actual: self.mixed_qkv_in.len(),
            });
        }
        if self.z.len() != k.saturating_mul(val_dim) {
            return Err(GdnError::SliceLengthMismatch {
                name: "z",
                expected: k.saturating_mul(val_dim),
                actual: self.z.len(),
            });
        }
        if self.output.len() != k.saturating_mul(val_dim) {
            return Err(GdnError::SliceLengthMismatch {
                name: "output",
                expected: k.saturating_mul(val_dim),
                actual: self.output.len(),
            });
        }
        if self.a.len() != k.saturating_mul(nv) {
            return Err(GdnError::SliceLengthMismatch {
                name: "a",
                expected: k.saturating_mul(nv),
                actual: self.a.len(),
            });
        }
        if self.b.len() != k.saturating_mul(nv) {
            return Err(GdnError::SliceLengthMismatch {
                name: "b",
                expected: k.saturating_mul(nv),
                actual: self.b.len(),
            });
        }
        if self.mixed_conv_scratch.len() < conv_dim {
            return Err(GdnError::SliceLengthMismatch {
                name: "mixed_conv_scratch",
                expected: conv_dim,
                actual: self.mixed_conv_scratch.len(),
            });
        }
        if self.conv_weight.len() != conv_dim * conv_k {
            return Err(GdnError::SliceLengthMismatch {
                name: "conv_weight",
                expected: conv_dim * conv_k,
                actual: self.conv_weight.len(),
            });
        }
        if self.a_param.len() != nv {
            return Err(GdnError::SliceLengthMismatch {
                name: "a_param",
                expected: nv,
                actual: self.a_param.len(),
            });
        }
        if self.dt_bias.len() != nv {
            return Err(GdnError::SliceLengthMismatch {
                name: "dt_bias",
                expected: nv,
                actual: self.dt_bias.len(),
            });
        }
        if self.norm_weight.len() != dv {
            return Err(GdnError::SliceLengthMismatch {
                name: "norm_weight",
                expected: dv,
                actual: self.norm_weight.len(),
            });
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(GdnError::Math(MathError::InvalidEps));
        }
        if let Some(ref snap) = self.snapshot {
            if snap.col >= k {
                return Err(GdnError::SliceLengthMismatch {
                    name: "snapshot.col",
                    expected: k,
                    actual: snap.col,
                });
            }
            if snap.conv_window.len() != conv_dim * conv_k {
                return Err(GdnError::SliceLengthMismatch {
                    name: "snapshot.conv_window",
                    expected: conv_dim * conv_k,
                    actual: snap.conv_window.len(),
                });
            }
            if snap.recurrent_state.len() != nv * dk * dv {
                return Err(GdnError::SliceLengthMismatch {
                    name: "snapshot.recurrent_state",
                    expected: nv * dk * dv,
                    actual: snap.recurrent_state.len(),
                });
            }
        }
        if !all_finite(self.mixed_qkv_in)
            || !all_finite(self.conv_weight)
            || !all_finite(self.z)
            || !all_finite(self.norm_weight)
        {
            return Err(GdnError::Math(MathError::NonFiniteValue));
        }
        for col in 0..k {
            let a_c = &self.a[col * nv..(col + 1) * nv];
            let b_c = &self.b[col * nv..(col + 1) * nv];
            for vh in 0..nv {
                discretize_head(
                    a_c[vh],
                    b_c[vh],
                    self.a_param[vh],
                    self.dt_bias[vh],
                    self.decay_convention,
                )?;
            }
        }

        let conv_buf = &mut self.mixed_conv_scratch[..conv_dim];
        for col in 0..k {
            let qkv_c = &self.mixed_qkv_in[col * conv_dim..(col + 1) * conv_dim];
            let z_c = &self.z[col * val_dim..(col + 1) * val_dim];
            let a_c = &self.a[col * nv..(col + 1) * nv];
            let b_c = &self.b[col * nv..(col + 1) * nv];
            let out_c = &mut self.output[col * val_dim..(col + 1) * val_dim];

            self.state
                .causal_conv1d_step_silu(qkv_c, self.conv_weight, conv_buf)?;
            self.state.recurrent_step_with_gate_act(
                conv_buf,
                z_c,
                a_c,
                b_c,
                self.a_param,
                self.dt_bias,
                self.decay_convention,
                self.head_mapping,
                self.gate_act,
                self.norm_weight,
                self.rms_norm_eps,
                out_c,
            )?;
            if let Some(ref mut snap) = self.snapshot
                && col == snap.col
            {
                snap.conv_window.copy_from_slice(self.state.conv_window());
                snap.recurrent_state
                    .copy_from_slice(self.state.recurrent_state());
            }
        }
        Ok(())
    }
}

#[inline]
fn all_finite(slice: &[f32]) -> bool {
    slice.iter().all(|v| v.is_finite())
}

/// Computes `(decay, beta)` for one Gated DeltaNet value head in `f64` precision.
pub fn discretize_head(
    a: f32,
    b: f32,
    a_param: f32,
    dt_bias: f32,
    convention: GdnDecayConvention,
) -> Result<(f32, f32), GdnError> {
    if !a.is_finite() || !b.is_finite() || !a_param.is_finite() || !dt_bias.is_finite() {
        return Err(GdnError::Math(MathError::NonFiniteValue));
    }
    if matches!(convention, GdnDecayConvention::NegExpA) && a_param > 0.0 {
        return Err(GdnError::InvalidDecayParameter);
    }
    let sp = softplus_f64(f64::from(a) + f64::from(dt_bias));
    let g = if sp == 0.0 {
        0.0_f64
    } else {
        match convention {
            GdnDecayConvention::LogA => -f64::from(a_param).exp() * sp,
            GdnDecayConvention::NegExpA => f64::from(a_param) * sp,
        }
    };
    let decay = g.exp() as f32;
    let beta = sigmoid(b);
    if !decay.is_finite() || !beta.is_finite() {
        return Err(GdnError::Math(MathError::NonFiniteValue));
    }
    Ok((decay, beta))
}

/// Gated DeltaNet validation and execution errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GdnError {
    CapacityOverflow,
    InvalidDecayParameter,
    SliceLengthMismatch {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    Math(MathError),
}

impl From<MathError> for GdnError {
    fn from(value: MathError) -> Self {
        Self::Math(value)
    }
}

impl fmt::Display for GdnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CapacityOverflow => write!(f, "GDN state buffer size overflow"),
            Self::InvalidDecayParameter => {
                write!(f, "GDN NegExpA decay parameter must be <= 0.0")
            }
            Self::SliceLengthMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "GDN slice `{name}` length mismatch: expected {expected}, got {actual}"
            ),
            Self::Math(err) => write!(f, "GDN math error: {err}"),
        }
    }
}

impl std::error::Error for GdnError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_conv1d_shifts_window_and_applies_silu() -> Result<(), Box<dyn std::error::Error>> {
        let spec = LinearAttentionSpec::new(4, 1, 2, 1, 2)?;
        let mut state = GdnLayerState::new_boxed(spec)?;
        let mut w = vec![0.0_f32; state.conv_dim() * 4];
        for ch in 0..state.conv_dim() {
            w[ch * 4 + 2] = 1.0;
        }
        let step1 = vec![2.0_f32; state.conv_dim()];
        let step2 = vec![0.0_f32; state.conv_dim()];
        let mut out = vec![0.0_f32; state.conv_dim()];

        state.causal_conv1d_step_silu(&step1, &w, &mut out)?;
        assert_eq!(out[0], 0.0);

        state.causal_conv1d_step_silu(&step2, &w, &mut out)?;
        assert!((out[0] - silu(2.0)).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn recurrent_step_stores_and_retrieves_orthogonal_key_value()
    -> Result<(), Box<dyn std::error::Error>> {
        let spec = LinearAttentionSpec::new(4, 1, 2, 2, 2)?;
        let mut state = GdnLayerState::new_boxed(spec)?;

        let mixed = [
            1.0_f32, 0.0, // q (k_head 0)
            1.0, 0.0, // k (k_head 0)
            3.0, 1.0, // v (v_head 0)
            1.0, 5.0, // v (v_head 1)
        ];
        let a = [-30.0_f32, -30.0];
        let b = [20.0_f32, 20.0];
        let a_log = [0.0_f32, 0.0];
        let dt_bias = [0.0_f32, 0.0];
        let z = [10.0_f32; 4];
        let norm_w = [1.0_f32; 2];
        let mut out = [0.0_f32; 4];

        state.recurrent_step(
            &mixed,
            &z,
            &a,
            &b,
            &a_log,
            &dt_bias,
            GdnDecayConvention::LogA,
            GdnHeadMapping::Grouped,
            &norm_w,
            1e-6,
            &mut out,
        )?;

        let s = state.recurrent_state();
        assert!((s[0] - 3.0).abs() < 1e-3);
        assert!((s[1] - 1.0).abs() < 1e-3);
        assert!(s[2].abs() < 1e-6);
        assert!(s[3].abs() < 1e-6);
        assert!(out[0] > out[1]);
        assert!(out[3] > out[2]);
        Ok(())
    }

    #[test]
    fn errors_leave_conv_and_recurrent_state_untouched() -> Result<(), Box<dyn std::error::Error>> {
        let spec = LinearAttentionSpec::new(4, 1, 2, 2, 2)?;
        let mut state = GdnLayerState::new_boxed(spec)?;
        let conv_before = state.conv_window().to_vec();
        let rec_before = state.recurrent_state().to_vec();

        // NaN in last channel of conv input must not mutate earlier channels.
        let mut bad_in = vec![1.0_f32; state.conv_dim()];
        bad_in[state.conv_dim() - 1] = f32::NAN;
        let w = vec![1.0_f32; state.conv_dim() * 4];
        let mut out_conv = vec![0.0_f32; state.conv_dim()];
        assert_eq!(
            state.causal_conv1d_step_silu(&bad_in, &w, &mut out_conv),
            Err(GdnError::Math(MathError::NonFiniteValue))
        );
        assert_eq!(state.conv_window(), conv_before.as_slice());

        // NaN in z of head 1 must not mutate head 0 recurrent state.
        let mixed = [1.0_f32, 0.0, 1.0, 0.0, 3.0, 1.0, 1.0, 5.0];
        let a = [-1.0_f32, -1.0];
        let b = [1.0_f32, 1.0];
        let a_log = [0.0_f32, 0.0];
        let dt_bias = [0.0_f32, 0.0];
        let bad_z = [1.0_f32, 1.0, 1.0, f32::NAN];
        let norm_w = [1.0_f32; 2];
        let mut out_rec = [0.0_f32; 4];
        assert_eq!(
            state.recurrent_step(
                &mixed,
                &bad_z,
                &a,
                &b,
                &a_log,
                &dt_bias,
                GdnDecayConvention::LogA,
                GdnHeadMapping::Grouped,
                &norm_w,
                1e-6,
                &mut out_rec
            ),
            Err(GdnError::Math(MathError::NonFiniteValue))
        );
        assert_eq!(state.recurrent_state(), rec_before.as_slice());
        Ok(())
    }

    #[test]
    fn discretize_head_handles_extreme_a_log_and_negative_a() -> Result<(), GdnError> {
        let (decay, beta) = discretize_head(-120.0, 0.0, 90.0, 0.0, GdnDecayConvention::LogA)?;
        assert!(decay.is_finite() && (0.0..=1.0).contains(&decay));
        assert!((beta - 0.5).abs() < 1e-6);

        let (d_log, _) = discretize_head(0.5, 0.0, 1.0, 0.2, GdnDecayConvention::LogA)?;
        let (d_neg, _) =
            discretize_head(0.5, 0.0, -1.0_f32.exp(), 0.2, GdnDecayConvention::NegExpA)?;
        assert!((d_log - d_neg).abs() < 1e-6);

        // Positive a_param is invalid for NegExpA both when softplus > 0 and when softplus == 0.
        assert_eq!(
            discretize_head(0.5, 0.0, 0.5, 0.0, GdnDecayConvention::NegExpA),
            Err(GdnError::InvalidDecayParameter)
        );
        assert_eq!(
            discretize_head(-1000.0, 0.0, 0.5, 0.0, GdnDecayConvention::NegExpA),
            Err(GdnError::InvalidDecayParameter)
        );
        Ok(())
    }

    #[test]
    fn head_mapping_distinguishes_grouped_and_cyclic_layouts() {
        // 2 key heads, 6 value heads -> group size 3
        let grouped: Vec<usize> = (0..6)
            .map(|vh| GdnHeadMapping::Grouped.key_head(vh, 2, 3))
            .collect();
        let cyclic: Vec<usize> = (0..6)
            .map(|vh| GdnHeadMapping::Cyclic.key_head(vh, 2, 3))
            .collect();
        assert_eq!(grouped, vec![0, 0, 0, 1, 1, 1]);
        assert_eq!(cyclic, vec![0, 1, 0, 1, 0, 1]);
    }
}
