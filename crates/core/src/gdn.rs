//! Gated DeltaNet (linear attention) state and recurrent decode step matching Qwen3.8 (`qwen3_5_text`).
//!
//! Matches `Qwen3_5GatedDeltaNet` and `torch_recurrent_gated_delta_rule` in
//! `docs/spec/qwen3.8-27b/modeling_qwen3_5.py` with heap-boxed state and zero hot-path allocations.

use core::fmt;

use crate::config::LinearAttentionSpec;
use crate::ops::{MathError, l2_norm, rms_norm_gated, sigmoid, silu, softplus};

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
}

impl GdnLayerState {
    /// Allocates zero-initialized GDN state on the heap for one linear-attention layer.
    #[must_use]
    pub fn new_boxed(spec: LinearAttentionSpec) -> Box<Self> {
        let key_dim = spec.num_key_heads() * spec.key_head_dim();
        let value_dim = spec.num_value_heads() * spec.value_head_dim();
        let conv_dim = key_dim * 2 + value_dim;
        let state_elems = spec.num_value_heads() * spec.key_head_dim() * spec.value_head_dim();
        Box::new(Self {
            spec,
            conv_dim,
            conv_window: vec![0.0_f32; conv_dim * spec.conv_kernel_dim()],
            recurrent_state: vec![0.0_f32; state_elems],
            q_norm_scratch: vec![0.0_f32; spec.key_head_dim()],
            k_norm_scratch: vec![0.0_f32; spec.key_head_dim()],
            head_out_scratch: vec![0.0_f32; spec.value_head_dim()],
        })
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

    /// Advances the depthwise causal Conv1d window by one token and applies SiLU into `mixed_out`.
    ///
    /// `conv_weight` has layout `[conv_dim * conv_kernel_dim]` (`[channel, tap]` oldest-to-newest).
    pub fn causal_conv1d_step_silu(
        &mut self,
        mixed_qkv_in: &[f32],
        conv_weight: &[f32],
        mixed_out: &mut [f32],
    ) -> Result<(), GdnError> {
        let k = self.spec.conv_kernel_dim();
        if mixed_qkv_in.len() != self.conv_dim || mixed_out.len() != self.conv_dim {
            return Err(GdnError::SliceLengthMismatch {
                name: "mixed_qkv",
                expected: self.conv_dim,
                actual: mixed_qkv_in.len().min(mixed_out.len()),
            });
        }
        if conv_weight.len() != self.conv_dim * k {
            return Err(GdnError::SliceLengthMismatch {
                name: "conv_weight",
                expected: self.conv_dim * k,
                actual: conv_weight.len(),
            });
        }

        for ch in 0..self.conv_dim {
            let x_new = mixed_qkv_in[ch];
            if !x_new.is_finite() {
                return Err(GdnError::Math(MathError::NonFiniteValue));
            }
            let base = ch * k;
            let win = &mut self.conv_window[base..base + k];
            win.copy_within(1..k, 0);
            win[k - 1] = x_new;

            let w = &conv_weight[base..base + k];
            let mut acc = 0.0_f32;
            for (&wv, &xv) in w.iter().zip(win.iter()) {
                if !wv.is_finite() {
                    return Err(GdnError::Math(MathError::NonFiniteValue));
                }
                acc = wv.mul_add(xv, acc);
            }
            mixed_out[ch] = silu(acc);
        }
        Ok(())
    }

    /// Executes one recurrent Gated DeltaNet token update and SiLU-gated RMSNorm into `output`.
    ///
    /// - `mixed_qkv_conv`: `[key_dim | key_dim | value_dim]` post-conv1d+SiLU vector
    /// - `z`: `[value_dim]` output-gate projection
    /// - `a`, `b`, `a_log`, `dt_bias`: `[num_v_heads]` discretization inputs and parameters
    /// - `norm_weight`: `[value_head_dim]` weight for `Qwen3_5RMSNormGated`
    /// - `output`: `[value_dim]` pre-`out_proj` vector
    #[allow(clippy::too_many_arguments)]
    pub fn recurrent_step(
        &mut self,
        mixed_qkv_conv: &[f32],
        z: &[f32],
        a: &[f32],
        b: &[f32],
        a_log: &[f32],
        dt_bias: &[f32],
        norm_weight: &[f32],
        eps: f32,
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
        if z.len() != value_dim || output.len() != value_dim {
            return Err(GdnError::SliceLengthMismatch {
                name: "z_or_output",
                expected: value_dim,
                actual: z.len().min(output.len()),
            });
        }
        if a.len() != nv || b.len() != nv || a_log.len() != nv || dt_bias.len() != nv {
            return Err(GdnError::SliceLengthMismatch {
                name: "discretization_params",
                expected: nv,
                actual: a.len().min(b.len()).min(a_log.len()).min(dt_bias.len()),
            });
        }
        if norm_weight.len() != dv {
            return Err(GdnError::SliceLengthMismatch {
                name: "norm_weight",
                expected: dv,
                actual: norm_weight.len(),
            });
        }

        let q_all = &mixed_qkv_conv[0..key_dim];
        let k_all = &mixed_qkv_conv[key_dim..key_dim * 2];
        let v_all = &mixed_qkv_conv[key_dim * 2..self.conv_dim];

        let q_scale = 1.0_f32 / (dk as f32).sqrt();

        for vh in 0..nv {
            let kh = vh / group;
            let q_raw = &q_all[kh * dk..(kh + 1) * dk];
            let k_raw = &k_all[kh * dk..(kh + 1) * dk];
            let v_vec = &v_all[vh * dv..(vh + 1) * dv];

            l2_norm(q_raw, eps, &mut self.q_norm_scratch)?;
            for qv in &mut self.q_norm_scratch {
                *qv *= q_scale;
            }
            l2_norm(k_raw, eps, &mut self.k_norm_scratch)?;

            let (decay, beta) = discretize_head(a[vh], b[vh], a_log[vh], dt_bias[vh])?;

            let state_base = vh * dk * dv;
            let state = &mut self.recurrent_state[state_base..state_base + dk * dv];

            // 1. Decay state: S = S * exp(g)
            for s in state.iter_mut() {
                *s *= decay;
            }

            // 2. Readout kv_mem = S^T k, compute delta = (v - kv_mem) * beta,
            //    rank-1 update S += k outer delta, then readout out = S^T q.
            for j in 0..dv {
                let v_j = v_vec[j];
                if !v_j.is_finite() {
                    return Err(GdnError::Math(MathError::NonFiniteValue));
                }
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

            // 3. Per-head gated RMSNorm: rms_norm(out, norm_weight, eps) * silu(z_h)
            let z_head = &z[vh * dv..(vh + 1) * dv];
            let dst_head = &mut output[vh * dv..(vh + 1) * dv];
            rms_norm_gated(&self.head_out_scratch, norm_weight, z_head, eps, dst_head)?;
        }

        Ok(())
    }
}

/// Computes `(decay, beta)` for one Gated DeltaNet value head:
/// `g = -exp(a_log) * softplus(a + dt_bias)`, `decay = exp(g)`, `beta = sigmoid(b)`.
pub fn discretize_head(a: f32, b: f32, a_log: f32, dt_bias: f32) -> Result<(f32, f32), GdnError> {
    if !a.is_finite() || !b.is_finite() || !a_log.is_finite() || !dt_bias.is_finite() {
        return Err(GdnError::Math(MathError::NonFiniteValue));
    }
    let g = -a_log.exp() * softplus(a + dt_bias);
    let decay = g.exp();
    let beta = sigmoid(b);
    if !decay.is_finite() || !beta.is_finite() {
        return Err(GdnError::Math(MathError::NonFiniteValue));
    }
    Ok((decay, beta))
}

/// Gated DeltaNet validation and execution errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GdnError {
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
        // Minimal 1-head spec: conv_dim = 1*2*2 + 1*2 = 6, kernel = 4
        let spec = LinearAttentionSpec::new(4, 1, 2, 1, 2)?;
        let mut state = GdnLayerState::new_boxed(spec);
        // Impulse filter selecting tap 2 (one step delayed)
        let mut w = vec![0.0_f32; state.conv_dim() * 4];
        for ch in 0..state.conv_dim() {
            w[ch * 4 + 2] = 1.0;
        }
        let step1 = vec![2.0_f32; state.conv_dim()];
        let step2 = vec![0.0_f32; state.conv_dim()];
        let mut out = vec![0.0_f32; state.conv_dim()];

        state.causal_conv1d_step_silu(&step1, &w, &mut out)?;
        // First step puts 2.0 at tap 3, tap 2 is still 0.0 -> silu(0) = 0
        assert_eq!(out[0], 0.0);

        state.causal_conv1d_step_silu(&step2, &w, &mut out)?;
        // Second step shifts 2.0 into tap 2 -> silu(2.0)
        assert!((out[0] - silu(2.0)).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn recurrent_step_stores_and_retrieves_orthogonal_key_value()
    -> Result<(), Box<dyn std::error::Error>> {
        // 1 key head (dim 2), 2 value heads (dim 2) -> group repeat = 2
        let spec = LinearAttentionSpec::new(4, 1, 2, 2, 2)?;
        let mut state = GdnLayerState::new_boxed(spec);

        // Store key = [1, 0], query = [1, 0], values = [3, 1] and [1, 5]
        let mixed = [
            1.0_f32, 0.0, // q (k_head 0)
            1.0, 0.0, // k (k_head 0)
            3.0, 1.0, // v (v_head 0)
            1.0, 5.0, // v (v_head 1)
        ];
        // beta -> ~1.0 (b = 20), decay -> ~1.0 (a = -30, dt_bias = 0, a_log = 0)
        let a = [-30.0_f32, -30.0];
        let b = [20.0_f32, 20.0];
        let a_log = [0.0_f32, 0.0];
        let dt_bias = [0.0_f32, 0.0];
        let z = [10.0_f32; 4];
        let norm_w = [1.0_f32; 2];
        let mut out = [0.0_f32; 4];

        state.recurrent_step(
            &mixed, &z, &a, &b, &a_log, &dt_bias, &norm_w, 1e-6, &mut out,
        )?;

        // State for head 0 row 0 should now hold ~[3, 1], row 1 ~[0, 0].
        let s = state.recurrent_state();
        assert!((s[0] - 3.0).abs() < 1e-3);
        assert!((s[1] - 1.0).abs() < 1e-3);
        assert!(s[2].abs() < 1e-6);
        assert!(s[3].abs() < 1e-6);
        // Output must reflect positive ratio out[0] > out[1] for head 0, out[3] > out[2] for head 1.
        assert!(out[0] > out[1]);
        assert!(out[3] > out[2]);
        Ok(())
    }
}
