//! Grouped-query full attention with Q/K per-head RMSNorm, partial RoPE, and sigmoid output gate.
//!
//! Matches `Qwen3_5Attention` in `docs/spec/qwen3.8-27b/modeling_qwen3_5.py` with zero heap
//! allocations on the decode step.

use core::fmt;

use crate::config::AttentionSpec;
use crate::ops::{MathError, rms_norm, sigmoid};
use crate::rope::{MropePosition, RopeError, RopeTable};

/// Borrowed immutable view of one full-attention layer's KV cache for `seq_len` past+present tokens.
///
/// Layout per token `t` (`0..seq_len`) and KV head `kv_h` (`0..num_kv_heads`):
/// `slice[(t * num_kv_heads + kv_h) * head_dim .. + head_dim]`.
#[derive(Debug, Clone, Copy)]
pub struct KvCacheView<'a> {
    pub keys: &'a [f32],
    pub values: &'a [f32],
    pub seq_len: usize,
}

/// Prepares `Q` (with interleaved `[q, gate]` split), per-head `q_norm`/`k_norm`, and partial RoPE
/// for one token into caller-owned buffers (zero heap allocation).
#[allow(clippy::too_many_arguments)]
pub fn prepare_qkv_step(
    spec: AttentionSpec,
    rope: &RopeTable,
    position: MropePosition,
    q_proj_interleaved: &[f32],
    k_proj: &[f32],
    q_norm_weight: &[f32],
    k_norm_weight: &[f32],
    eps: f32,
    q_out: &mut [f32],
    gate_out: &mut [f32],
    k_out: &mut [f32],
) -> Result<(), AttentionError> {
    let q_heads = spec.num_attention_heads();
    let kv_heads = spec.num_key_value_heads();
    let head_dim = spec.head_dim();

    let expected_q_proj = if spec.output_gate() {
        q_heads * head_dim * 2
    } else {
        q_heads * head_dim
    };
    if q_proj_interleaved.len() != expected_q_proj {
        return Err(AttentionError::SliceLengthMismatch {
            name: "q_proj_interleaved",
            expected: expected_q_proj,
            actual: q_proj_interleaved.len(),
        });
    }
    if k_proj.len() != kv_heads * head_dim {
        return Err(AttentionError::SliceLengthMismatch {
            name: "k_proj",
            expected: kv_heads * head_dim,
            actual: k_proj.len(),
        });
    }
    if q_out.len() != q_heads * head_dim {
        return Err(AttentionError::SliceLengthMismatch {
            name: "q_out",
            expected: q_heads * head_dim,
            actual: q_out.len(),
        });
    }
    if spec.output_gate() && gate_out.len() != q_heads * head_dim {
        return Err(AttentionError::SliceLengthMismatch {
            name: "gate_out",
            expected: q_heads * head_dim,
            actual: gate_out.len(),
        });
    }
    if k_out.len() != kv_heads * head_dim {
        return Err(AttentionError::SliceLengthMismatch {
            name: "k_out",
            expected: kv_heads * head_dim,
            actual: k_out.len(),
        });
    }

    for h in 0..q_heads {
        let dst_q = &mut q_out[h * head_dim..(h + 1) * head_dim];
        if spec.output_gate() {
            let src_base = h * head_dim * 2;
            let raw_q = &q_proj_interleaved[src_base..src_base + head_dim];
            let raw_gate = &q_proj_interleaved[src_base + head_dim..src_base + head_dim * 2];
            rms_norm(raw_q, q_norm_weight, eps, dst_q)?;
            gate_out[h * head_dim..(h + 1) * head_dim].copy_from_slice(raw_gate);
        } else {
            let src_base = h * head_dim;
            let raw_q = &q_proj_interleaved[src_base..src_base + head_dim];
            rms_norm(raw_q, q_norm_weight, eps, dst_q)?;
        }
        rope.apply_head_in_place(dst_q, position)?;
    }

    for kv_h in 0..kv_heads {
        let src_k = &k_proj[kv_h * head_dim..(kv_h + 1) * head_dim];
        let dst_k = &mut k_out[kv_h * head_dim..(kv_h + 1) * head_dim];
        rms_norm(src_k, k_norm_weight, eps, dst_k)?;
        rope.apply_head_in_place(dst_k, position)?;
    }

    Ok(())
}

/// Evaluates single-token grouped-query causal attention against `kv_cache`, applying the
/// optional `sigmoid(gate)` output gate into `output` (`num_attention_heads * head_dim`).
///
/// Uses caller-supplied `scores_scratch` (length >= `kv_cache.seq_len`) for zero heap allocation.
pub fn gqa_decode_step(
    spec: AttentionSpec,
    query: &[f32],
    gate: Option<&[f32]>,
    kv_cache: KvCacheView<'_>,
    scores_scratch: &mut [f32],
    output: &mut [f32],
) -> Result<(), AttentionError> {
    let q_heads = spec.num_attention_heads();
    let kv_heads = spec.num_key_value_heads();
    let head_dim = spec.head_dim();
    let group_size = spec.query_heads_per_kv();
    let seq_len = kv_cache.seq_len;

    if seq_len == 0 {
        return Err(AttentionError::EmptyKvCache);
    }
    if query.len() != q_heads * head_dim {
        return Err(AttentionError::SliceLengthMismatch {
            name: "query",
            expected: q_heads * head_dim,
            actual: query.len(),
        });
    }
    if output.len() != q_heads * head_dim {
        return Err(AttentionError::SliceLengthMismatch {
            name: "output",
            expected: q_heads * head_dim,
            actual: output.len(),
        });
    }
    let expected_kv = seq_len * kv_heads * head_dim;
    if kv_cache.keys.len() < expected_kv || kv_cache.values.len() < expected_kv {
        return Err(AttentionError::SliceLengthMismatch {
            name: "kv_cache",
            expected: expected_kv,
            actual: kv_cache.keys.len().min(kv_cache.values.len()),
        });
    }
    if scores_scratch.len() < seq_len {
        return Err(AttentionError::SliceLengthMismatch {
            name: "scores_scratch",
            expected: seq_len,
            actual: scores_scratch.len(),
        });
    }
    if spec.output_gate() {
        match gate {
            Some(g) if g.len() == q_heads * head_dim => {}
            Some(g) => {
                return Err(AttentionError::SliceLengthMismatch {
                    name: "gate",
                    expected: q_heads * head_dim,
                    actual: g.len(),
                });
            }
            None => return Err(AttentionError::MissingOutputGate),
        }
    }

    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let scores = &mut scores_scratch[..seq_len];

    for qh in 0..q_heads {
        let kv_h = qh / group_size;
        let q_vec = &query[qh * head_dim..(qh + 1) * head_dim];

        let mut max_score = f32::NEG_INFINITY;
        for (t, score_slot) in scores.iter_mut().enumerate() {
            let k_base = (t * kv_heads + kv_h) * head_dim;
            let k_vec = &kv_cache.keys[k_base..k_base + head_dim];
            let mut dot = 0.0_f32;
            for (&qv, &kv) in q_vec.iter().zip(k_vec.iter()) {
                dot = qv.mul_add(kv, dot);
            }
            let s = dot * scale;
            if !s.is_finite() {
                return Err(AttentionError::Math(MathError::NonFiniteValue));
            }
            if s > max_score {
                max_score = s;
            }
            *score_slot = s;
        }

        let mut sum_exp = 0.0_f32;
        for s in scores.iter_mut() {
            let w = (*s - max_score).exp();
            *s = w;
            sum_exp += w;
        }
        let inv_sum = 1.0_f32 / sum_exp;

        let out_head = &mut output[qh * head_dim..(qh + 1) * head_dim];
        out_head.fill(0.0_f32);
        for (t, &w_raw) in scores.iter().enumerate() {
            let prob = w_raw * inv_sum;
            let v_base = (t * kv_heads + kv_h) * head_dim;
            let v_vec = &kv_cache.values[v_base..v_base + head_dim];
            for (dst, &vv) in out_head.iter_mut().zip(v_vec.iter()) {
                *dst = prob.mul_add(vv, *dst);
            }
        }
    }

    if let Some(g) = gate
        && spec.output_gate()
    {
        for (dst, &gv) in output.iter_mut().zip(g.iter()) {
            if !gv.is_finite() {
                return Err(AttentionError::Math(MathError::NonFiniteValue));
            }
            *dst *= sigmoid(gv);
        }
    }

    Ok(())
}

/// Attention validation and execution errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttentionError {
    EmptyKvCache,
    MissingOutputGate,
    SliceLengthMismatch {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    Math(MathError),
    Rope(RopeError),
}

impl From<MathError> for AttentionError {
    fn from(value: MathError) -> Self {
        Self::Math(value)
    }
}

impl From<RopeError> for AttentionError {
    fn from(value: RopeError) -> Self {
        Self::Rope(value)
    }
}

impl fmt::Display for AttentionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyKvCache => write!(f, "KV cache sequence length must be > 0"),
            Self::MissingOutputGate => write!(f, "attention spec requires an output gate"),
            Self::SliceLengthMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "slice `{name}` length mismatch: expected {expected}, got {actual}"
            ),
            Self::Math(err) => write!(f, "math error: {err}"),
            Self::Rope(err) => write!(f, "rope error: {err}"),
        }
    }
}

impl std::error::Error for AttentionError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RopeSpec;

    #[test]
    fn gqa_interleaved_gate_and_grouped_heads_match_analytic_result()
    -> Result<(), Box<dyn std::error::Error>> {
        // 2 query heads sharing 1 KV head, head_dim = 4, output_gate = true
        let spec = AttentionSpec::new(2, 1, 4, true)?;
        let rope_spec = RopeSpec::new(10_000.0, 2, 4, false, [1, 0, 0])?;
        let rope = RopeTable::from_spec(rope_spec);

        // Interleaved [q0 (4), g0 (4), q1 (4), g1 (4)]
        let q_proj = [
            1.0_f32, 0.0, 0.0, 0.0, // q0
            0.0, 0.0, 0.0, 0.0, // g0 -> sigmoid(0) = 0.5
            0.0, 1.0, 0.0, 0.0, // q1
            100.0, 100.0, 100.0, 100.0, // g1 -> sigmoid(100) = 1.0
        ];
        let k_proj = [1.0_f32, 0.0, 0.0, 0.0];
        let norm_w = [1.0_f32; 4];

        let mut q_out = [0.0_f32; 8];
        let mut gate_out = [0.0_f32; 8];
        let mut k_out = [0.0_f32; 4];
        prepare_qkv_step(
            spec,
            &rope,
            MropePosition::text(0),
            &q_proj,
            &k_proj,
            &norm_w,
            &norm_w,
            1e-6,
            &mut q_out,
            &mut gate_out,
            &mut k_out,
        )?;

        // Single-token KV cache -> softmax weight is 1.0, output == value * sigmoid(gate)
        let values = [2.0_f32, 4.0, 6.0, 8.0];
        let cache = KvCacheView {
            keys: &k_out,
            values: &values,
            seq_len: 1,
        };
        let mut scores = [0.0_f32; 4];
        let mut out = [0.0_f32; 8];
        gqa_decode_step(spec, &q_out, Some(&gate_out), cache, &mut scores, &mut out)?;

        // Head 0 gated by 0.5 -> [1, 2, 3, 4]; Head 1 gated by 1.0 -> [2, 4, 6, 8]
        for (got, expected) in out[0..4].iter().zip([1.0_f32, 2.0, 3.0, 4.0].iter()) {
            assert!((got - expected).abs() < 1e-5);
        }
        for (got, expected) in out[4..8].iter().zip([2.0_f32, 4.0, 6.0, 8.0].iter()) {
            assert!((got - expected).abs() < 1e-5);
        }
        Ok(())
    }
}
