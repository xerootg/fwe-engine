//! Grouped-query full attention with Q/K per-head RMSNorm, partial RoPE, and sigmoid output gate.
//!
//! Matches `Qwen3_5Attention` in `docs/spec/qwen3.8-27b/modeling_qwen3_5.py` with validated views
//! and zero heap allocations on the decode step.

use core::fmt;

use crate::config::AttentionSpec;
use crate::ops::{MathError, RmsNormConvention, rms_norm_with_convention, sigmoid};
use crate::quant::{Q8_0_BLOCK_BYTES, QK8_0, dot_q8_0_f32, f16_to_f32, mad_q8_0_f32};
use crate::rope::{MropePosition, RopeError, RopeTable};

/// Storage precision for full-attention KV caches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvPrecision {
    /// Full IEEE-754 float32 (exact reference baseline).
    F32,
    /// IEEE-754 binary16 (2x memory reduction vs F32).
    F16,
    /// Block-quantized 8-bit (`Q8_0`, 34 bytes per 32 elements, ~3.76x memory reduction vs F32).
    Q8_0,
}

impl KvPrecision {
    /// Byte length required for one head vector of `head_dim` elements.
    pub fn head_bytes(self, head_dim: usize) -> Result<usize, AttentionError> {
        match self {
            Self::F32 => head_dim
                .checked_mul(4)
                .ok_or(AttentionError::CapacityOverflow),
            Self::F16 => head_dim
                .checked_mul(2)
                .ok_or(AttentionError::CapacityOverflow),
            Self::Q8_0 => {
                if head_dim == 0 || !head_dim.is_multiple_of(QK8_0) {
                    return Err(AttentionError::UnalignedQuantizedHeadDim {
                        head_dim,
                        block_elems: QK8_0,
                    });
                }
                (head_dim / QK8_0)
                    .checked_mul(Q8_0_BLOCK_BYTES)
                    .ok_or(AttentionError::CapacityOverflow)
            }
        }
    }
}

/// Read-only view of the validated raw backing slices inside a `KvCacheView`.
#[derive(Debug, Clone, Copy)]
pub enum KvRawStorage<'a> {
    F32 { keys: &'a [f32], values: &'a [f32] },
    F16 { keys: &'a [u16], values: &'a [u16] },
    Q8_0 { keys: &'a [u8], values: &'a [u8] },
}

#[derive(Debug, Clone, Copy)]
enum KvStorage<'a> {
    F32 { keys: &'a [f32], values: &'a [f32] },
    F16 { keys: &'a [u16], values: &'a [u16] },
    Q8_0 { keys: &'a [u8], values: &'a [u8] },
}

/// Validated immutable view of one full-attention layer's KV cache for `seq_len` tokens.
///
/// Supports `F32`, `F16`, and `Q8_0` backing slices with zero-allocation decode access.
#[derive(Debug, Clone, Copy)]
pub struct KvCacheView<'a> {
    spec: AttentionSpec,
    storage: KvStorage<'a>,
    seq_len: usize,
}

impl<'a> KvCacheView<'a> {
    /// Constructs a validated `F32` KV cache view, guarding against zero length and overflow.
    pub fn new(
        spec: AttentionSpec,
        keys: &'a [f32],
        values: &'a [f32],
        seq_len: usize,
    ) -> Result<Self, AttentionError> {
        if seq_len == 0 {
            return Err(AttentionError::EmptyKvCache);
        }
        let expected_kv = seq_len
            .checked_mul(spec.num_key_value_heads())
            .and_then(|v| v.checked_mul(spec.head_dim()))
            .ok_or(AttentionError::CapacityOverflow)?;
        if keys.len() < expected_kv {
            return Err(AttentionError::SliceLengthMismatch {
                name: "kv_cache.keys",
                expected: expected_kv,
                actual: keys.len(),
            });
        }
        if values.len() < expected_kv {
            return Err(AttentionError::SliceLengthMismatch {
                name: "kv_cache.values",
                expected: expected_kv,
                actual: values.len(),
            });
        }
        Ok(Self {
            spec,
            storage: KvStorage::F32 { keys, values },
            seq_len,
        })
    }

    /// Constructs a validated `F16` KV cache view.
    pub fn new_f16(
        spec: AttentionSpec,
        keys: &'a [u16],
        values: &'a [u16],
        seq_len: usize,
    ) -> Result<Self, AttentionError> {
        if seq_len == 0 {
            return Err(AttentionError::EmptyKvCache);
        }
        let expected_kv = seq_len
            .checked_mul(spec.num_key_value_heads())
            .and_then(|v| v.checked_mul(spec.head_dim()))
            .ok_or(AttentionError::CapacityOverflow)?;
        if keys.len() < expected_kv {
            return Err(AttentionError::SliceLengthMismatch {
                name: "kv_cache.keys_f16",
                expected: expected_kv,
                actual: keys.len(),
            });
        }
        if values.len() < expected_kv {
            return Err(AttentionError::SliceLengthMismatch {
                name: "kv_cache.values_f16",
                expected: expected_kv,
                actual: values.len(),
            });
        }
        Ok(Self {
            spec,
            storage: KvStorage::F16 { keys, values },
            seq_len,
        })
    }

    /// Constructs a validated `Q8_0` KV cache view (`head_dim` must be a multiple of 32).
    pub fn new_q8_0(
        spec: AttentionSpec,
        keys: &'a [u8],
        values: &'a [u8],
        seq_len: usize,
    ) -> Result<Self, AttentionError> {
        if seq_len == 0 {
            return Err(AttentionError::EmptyKvCache);
        }
        let head_bytes = KvPrecision::Q8_0.head_bytes(spec.head_dim())?;
        let expected_bytes = seq_len
            .checked_mul(spec.num_key_value_heads())
            .and_then(|v| v.checked_mul(head_bytes))
            .ok_or(AttentionError::CapacityOverflow)?;
        if keys.len() < expected_bytes {
            return Err(AttentionError::SliceLengthMismatch {
                name: "kv_cache.keys_q8_0",
                expected: expected_bytes,
                actual: keys.len(),
            });
        }
        if values.len() < expected_bytes {
            return Err(AttentionError::SliceLengthMismatch {
                name: "kv_cache.values_q8_0",
                expected: expected_bytes,
                actual: values.len(),
            });
        }
        Ok(Self {
            spec,
            storage: KvStorage::Q8_0 { keys, values },
            seq_len,
        })
    }

    #[must_use]
    pub const fn spec(&self) -> AttentionSpec {
        self.spec
    }

    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[must_use]
    pub const fn raw_storage(&self) -> KvRawStorage<'a> {
        match self.storage {
            KvStorage::F32 { keys, values } => KvRawStorage::F32 { keys, values },
            KvStorage::F16 { keys, values } => KvRawStorage::F16 { keys, values },
            KvStorage::Q8_0 { keys, values } => KvRawStorage::Q8_0 { keys, values },
        }
    }

    #[must_use]
    pub const fn precision(&self) -> KvPrecision {
        match self.storage {
            KvStorage::F32 { .. } => KvPrecision::F32,
            KvStorage::F16 { .. } => KvPrecision::F16,
            KvStorage::Q8_0 { .. } => KvPrecision::Q8_0,
        }
    }
}

/// Prepares `Q` (with interleaved `[q, gate]` split when `spec.output_gate()`), per-head
/// `q_norm`/`k_norm`, and partial RoPE for one token into caller-owned buffers (zero heap allocs).
#[allow(clippy::too_many_arguments)]
pub fn prepare_qkv_step(
    spec: AttentionSpec,
    rope: &RopeTable,
    position: MropePosition,
    q_proj_interleaved: &[f32],
    k_proj: &[f32],
    q_norm_weight: &[f32],
    k_norm_weight: &[f32],
    norm_convention: RmsNormConvention,
    eps: f32,
    q_out: &mut [f32],
    mut gate_out: Option<&mut [f32]>,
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
    if k_out.len() != kv_heads * head_dim {
        return Err(AttentionError::SliceLengthMismatch {
            name: "k_out",
            expected: kv_heads * head_dim,
            actual: k_out.len(),
        });
    }

    match (spec.output_gate(), gate_out.as_deref()) {
        (true, Some(g)) if g.len() == q_heads * head_dim => {}
        (true, Some(g)) => {
            return Err(AttentionError::SliceLengthMismatch {
                name: "gate_out",
                expected: q_heads * head_dim,
                actual: g.len(),
            });
        }
        (true, None) => return Err(AttentionError::MissingOutputGate),
        (false, Some(_)) => return Err(AttentionError::UnexpectedOutputGate),
        (false, None) => {}
    }

    for h in 0..q_heads {
        let dst_q = &mut q_out[h * head_dim..(h + 1) * head_dim];
        if spec.output_gate() {
            let src_base = h * head_dim * 2;
            let raw_q = &q_proj_interleaved[src_base..src_base + head_dim];
            let raw_gate = &q_proj_interleaved[src_base + head_dim..src_base + head_dim * 2];
            for &gv in raw_gate {
                if !gv.is_finite() {
                    return Err(AttentionError::Math(MathError::NonFiniteValue));
                }
            }
            rms_norm_with_convention(raw_q, q_norm_weight, norm_convention, eps, dst_q)?;
            if let Some(g_buf) = gate_out.as_deref_mut() {
                g_buf[h * head_dim..(h + 1) * head_dim].copy_from_slice(raw_gate);
            }
        } else {
            let src_base = h * head_dim;
            let raw_q = &q_proj_interleaved[src_base..src_base + head_dim];
            rms_norm_with_convention(raw_q, q_norm_weight, norm_convention, eps, dst_q)?;
        }
        rope.apply_head_in_place(dst_q, position)?;
    }

    prepare_k_step(
        spec,
        rope,
        position,
        k_proj,
        k_norm_weight,
        norm_convention,
        eps,
        k_out,
    )
}

/// Applies per-head `k_norm` and partial RoPE to one token's projected keys (used both by
/// `prepare_qkv_step` and KV-only MTP synchronization).
#[allow(clippy::too_many_arguments)]
pub fn prepare_k_step(
    spec: AttentionSpec,
    rope: &RopeTable,
    position: MropePosition,
    k_proj: &[f32],
    k_norm_weight: &[f32],
    norm_convention: RmsNormConvention,
    eps: f32,
    k_out: &mut [f32],
) -> Result<(), AttentionError> {
    let kv_heads = spec.num_key_value_heads();
    let head_dim = spec.head_dim();
    let expected = kv_heads * head_dim;
    if k_proj.len() != expected {
        return Err(AttentionError::SliceLengthMismatch {
            name: "k_proj",
            expected,
            actual: k_proj.len(),
        });
    }
    if k_out.len() != expected {
        return Err(AttentionError::SliceLengthMismatch {
            name: "k_out",
            expected,
            actual: k_out.len(),
        });
    }
    for kv_h in 0..kv_heads {
        let src_k = &k_proj[kv_h * head_dim..(kv_h + 1) * head_dim];
        let dst_k = &mut k_out[kv_h * head_dim..(kv_h + 1) * head_dim];
        rms_norm_with_convention(src_k, k_norm_weight, norm_convention, eps, dst_k)?;
        rope.apply_head_in_place(dst_k, position)?;
    }
    Ok(())
}

/// Evaluates single-token grouped-query causal attention against `kv_cache`, applying the
/// `sigmoid(gate)` output gate when configured by `spec`.
///
/// Uses caller-supplied `scores_scratch` (length >= `kv_cache.seq_len()`) for zero heap allocation.
pub fn gqa_decode_step(
    spec: AttentionSpec,
    query: &[f32],
    gate: Option<&[f32]>,
    kv_cache: KvCacheView<'_>,
    scores_scratch: &mut [f32],
    output: &mut [f32],
) -> Result<(), AttentionError> {
    gqa_decode_positions(
        spec,
        query,
        gate,
        kv_cache,
        KvPositionSet::Dense(kv_cache.seq_len),
        scores_scratch,
        output,
    )
}

/// Computes sparse grouped-query attention over a strictly increasing set of `selected_positions`
/// in `0..kv_cache.seq_len()` (used by Qwen4 QSA layers), with optional sigmoid output gating.
#[allow(clippy::too_many_arguments)]
pub fn sparse_gqa_decode_step(
    spec: AttentionSpec,
    query: &[f32],
    gate: Option<&[f32]>,
    kv_cache: KvCacheView<'_>,
    selected_positions: &[usize],
    scores_scratch: &mut [f32],
    output: &mut [f32],
) -> Result<(), AttentionError> {
    let positions = KvPositionSet::Sparse(selected_positions);
    positions.validate(kv_cache.seq_len)?;
    gqa_decode_positions(
        spec,
        query,
        gate,
        kv_cache,
        positions,
        scores_scratch,
        output,
    )
}

/// One query column of a K-column attention step against a shared KV cache: the token's
/// normalized query, its output gate (present exactly when the layer is gated), the normalized key
/// and value to append for it, and the positions it attends. `selected_positions` is strictly
/// increasing and bounded by the token's own position; `None` attends the whole causal prefix up
/// to and including the token itself.
///
/// Columns in a step are consecutive tokens: column `c` is appended at `seq_len + c`, and every
/// column's positions refer to the cache after all columns of the step have been appended.
#[derive(Debug, Clone, Copy)]
pub struct AttentionColumn<'a> {
    pub q_normed: &'a [f32],
    pub gate: Option<&'a [f32]>,
    pub k_normed: &'a [f32],
    pub v: &'a [f32],
    pub selected_positions: Option<&'a [u32]>,
}

impl AttentionColumn<'static> {
    /// A column with no data, for filling fixed-size column arrays before they are populated.
    pub const EMPTY: Self = Self {
        q_normed: &[],
        gate: None,
        k_normed: &[],
        v: &[],
        selected_positions: None,
    };
}

/// Ordered set of visible KV positions attended by one query column against a `KvCacheView`.
#[derive(Debug, Clone, Copy)]
pub enum KvPositionSet<'a> {
    /// Dense causal prefix `0..prefix_len`.
    Dense(usize),
    /// Strictly increasing sparse positions in `0..kv_cache.seq_len()`.
    Sparse(&'a [usize]),
}

impl KvPositionSet<'_> {
    /// Number of visible KV positions in this set.
    #[inline]
    #[must_use]
    pub const fn len(self) -> usize {
        match self {
            Self::Dense(n) => n,
            Self::Sparse(slice) => slice.len(),
        }
    }

    /// Returns `true` when zero KV positions are selected.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Resolves the KV cache token position for `idx in 0..self.len()`.
    #[inline]
    #[must_use]
    pub const fn position_at(self, idx: usize) -> usize {
        match self {
            Self::Dense(_) => idx,
            Self::Sparse(slice) => slice[idx],
        }
    }

    /// Validates non-emptiness, bounds against `seq_len`, and strict monotonicity.
    pub fn validate(self, seq_len: usize) -> Result<(), AttentionError> {
        match self {
            Self::Dense(prefix_len) => {
                if prefix_len == 0 {
                    return Err(AttentionError::EmptyKvCache);
                }
                if prefix_len > seq_len {
                    return Err(AttentionError::InvalidSelectedPosition {
                        pos: prefix_len - 1,
                        seq_len,
                    });
                }
                Ok(())
            }
            Self::Sparse(selected_positions) => {
                if selected_positions.is_empty() {
                    return Err(AttentionError::EmptyKvCache);
                }
                let mut prev_pos: Option<usize> = None;
                for &pos in selected_positions {
                    if pos >= seq_len {
                        return Err(AttentionError::InvalidSelectedPosition { pos, seq_len });
                    }
                    if let Some(prev) = prev_pos
                        && pos <= prev
                    {
                        return Err(AttentionError::UnsortedOrDuplicatePositions);
                    }
                    prev_pos = Some(pos);
                }
                Ok(())
            }
        }
    }
}

/// Immutable inputs for one query column of a host dense-or-sparse GQA batch against a shared
/// `KvCacheView`.
#[derive(Debug, Clone, Copy)]
pub struct SparseGqaColumn<'a> {
    pub query: &'a [f32],
    pub gate: Option<&'a [f32]>,
    pub positions: KvPositionSet<'a>,
}

impl SparseGqaColumn<'static> {
    /// Empty placeholder column for initializing fixed-size stack arrays.
    pub const EMPTY: Self = Self {
        query: &[],
        gate: None,
        positions: KvPositionSet::Dense(0),
    };
}

/// Executes the canonical sequential `fwe-core` GQA step across `columns`, writing column `c` into
/// `output[c * q_dim..(c + 1) * q_dim]` using `scores_scratch`.
pub fn execute_sparse_gqa_columns_reference(
    spec: AttentionSpec,
    kv_cache: KvCacheView<'_>,
    columns: &[SparseGqaColumn<'_>],
    scores_scratch: &mut [f32],
    output: &mut [f32],
) -> Result<(), AttentionError> {
    let q_dim = spec
        .num_attention_heads()
        .checked_mul(spec.head_dim())
        .ok_or(AttentionError::CapacityOverflow)?;
    let expected_out = columns
        .len()
        .checked_mul(q_dim)
        .ok_or(AttentionError::CapacityOverflow)?;
    if output.len() != expected_out {
        return Err(AttentionError::SliceLengthMismatch {
            name: "output",
            expected: expected_out,
            actual: output.len(),
        });
    }
    for (c, col) in columns.iter().enumerate() {
        col.positions.validate(kv_cache.seq_len)?;
        gqa_decode_positions(
            spec,
            col.query,
            col.gate,
            kv_cache,
            col.positions,
            scores_scratch,
            &mut output[c * q_dim..(c + 1) * q_dim],
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gqa_decode_positions(
    spec: AttentionSpec,
    query: &[f32],
    gate: Option<&[f32]>,
    kv_cache: KvCacheView<'_>,
    positions: KvPositionSet<'_>,
    scores_scratch: &mut [f32],
    output: &mut [f32],
) -> Result<(), AttentionError> {
    if kv_cache.spec() != spec {
        return Err(AttentionError::SpecMismatch);
    }
    let q_heads = spec.num_attention_heads();
    let kv_heads = spec.num_key_value_heads();
    let head_dim = spec.head_dim();
    let group_size = spec.query_heads_per_kv();
    let n_pos = positions.len();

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
    if scores_scratch.len() < n_pos {
        return Err(AttentionError::SliceLengthMismatch {
            name: "scores_scratch",
            expected: n_pos,
            actual: scores_scratch.len(),
        });
    }
    match (spec.output_gate(), gate) {
        (true, Some(g)) if g.len() == q_heads * head_dim => {}
        (true, Some(g)) => {
            return Err(AttentionError::SliceLengthMismatch {
                name: "gate",
                expected: q_heads * head_dim,
                actual: g.len(),
            });
        }
        (true, None) => return Err(AttentionError::MissingOutputGate),
        (false, Some(_)) => return Err(AttentionError::UnexpectedOutputGate),
        (false, None) => {}
    }

    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let scores = &mut scores_scratch[..n_pos];
    let q8_head_bytes = match kv_cache.storage {
        KvStorage::Q8_0 { .. } => KvPrecision::Q8_0.head_bytes(head_dim)?,
        _ => 0,
    };

    for qh in 0..q_heads {
        let kv_h = qh / group_size;
        let q_vec = &query[qh * head_dim..(qh + 1) * head_dim];

        let mut max_score = f32::NEG_INFINITY;
        for (i, score_slot) in scores.iter_mut().enumerate() {
            let t = positions.position_at(i);
            let dot = match kv_cache.storage {
                KvStorage::F32 { keys, .. } => {
                    let k_base = (t * kv_heads + kv_h) * head_dim;
                    let k_vec = &keys[k_base..k_base + head_dim];
                    let mut acc = 0.0_f32;
                    for (&qv, &kv) in q_vec.iter().zip(k_vec.iter()) {
                        acc = qv.mul_add(kv, acc);
                    }
                    acc
                }
                KvStorage::F16 { keys, .. } => {
                    let k_base = (t * kv_heads + kv_h) * head_dim;
                    let k_vec = &keys[k_base..k_base + head_dim];
                    let mut acc = 0.0_f32;
                    for (&qv, &kv_bits) in q_vec.iter().zip(k_vec.iter()) {
                        acc = qv.mul_add(f16_to_f32(kv_bits), acc);
                    }
                    acc
                }
                KvStorage::Q8_0 { keys, .. } => {
                    let k_base = (t * kv_heads + kv_h) * q8_head_bytes;
                    let k_bytes = &keys[k_base..k_base + q8_head_bytes];
                    dot_q8_0_f32(q_vec, k_bytes)
                        .map_err(|_| AttentionError::Math(MathError::NonFiniteValue))?
                }
            };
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
        for (i, &w_raw) in scores.iter().enumerate() {
            let t = positions.position_at(i);
            let prob = w_raw * inv_sum;
            match kv_cache.storage {
                KvStorage::F32 { values, .. } => {
                    let v_base = (t * kv_heads + kv_h) * head_dim;
                    let v_vec = &values[v_base..v_base + head_dim];
                    for (dst, &vv) in out_head.iter_mut().zip(v_vec.iter()) {
                        if !vv.is_finite() {
                            return Err(AttentionError::Math(MathError::NonFiniteValue));
                        }
                        let updated = prob.mul_add(vv, *dst);
                        if !updated.is_finite() {
                            return Err(AttentionError::Math(MathError::NonFiniteValue));
                        }
                        *dst = updated;
                    }
                }
                KvStorage::F16 { values, .. } => {
                    let v_base = (t * kv_heads + kv_h) * head_dim;
                    let v_vec = &values[v_base..v_base + head_dim];
                    for (dst, &vv_bits) in out_head.iter_mut().zip(v_vec.iter()) {
                        let vv = f16_to_f32(vv_bits);
                        if !vv.is_finite() {
                            return Err(AttentionError::Math(MathError::NonFiniteValue));
                        }
                        let updated = prob.mul_add(vv, *dst);
                        if !updated.is_finite() {
                            return Err(AttentionError::Math(MathError::NonFiniteValue));
                        }
                        *dst = updated;
                    }
                }
                KvStorage::Q8_0 { values, .. } => {
                    let v_base = (t * kv_heads + kv_h) * q8_head_bytes;
                    let v_bytes = &values[v_base..v_base + q8_head_bytes];
                    mad_q8_0_f32(prob, v_bytes, out_head)
                        .map_err(|_| AttentionError::Math(MathError::NonFiniteValue))?;
                }
            }
        }
    }

    if let Some(g) = gate {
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
    CapacityOverflow,
    SpecMismatch,
    MissingOutputGate,
    UnexpectedOutputGate,
    InvalidSelectedPosition {
        pos: usize,
        seq_len: usize,
    },
    UnsortedOrDuplicatePositions,
    UnalignedQuantizedHeadDim {
        head_dim: usize,
        block_elems: usize,
    },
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
            Self::CapacityOverflow => write!(f, "KV cache size calculation overflowed"),
            Self::SpecMismatch => write!(f, "KV cache AttentionSpec does not match decode spec"),
            Self::MissingOutputGate => write!(f, "attention spec requires an output gate"),
            Self::UnexpectedOutputGate => {
                write!(
                    f,
                    "output gate provided for attention spec with output_gate=false"
                )
            }
            Self::InvalidSelectedPosition { pos, seq_len } => write!(
                f,
                "selected KV position {pos} out of bounds for sequence length {seq_len}"
            ),
            Self::UnsortedOrDuplicatePositions => {
                write!(
                    f,
                    "selected KV positions must be strictly increasing without duplicates"
                )
            }
            Self::UnalignedQuantizedHeadDim {
                head_dim,
                block_elems,
            } => write!(
                f,
                "quantized KV head_dim {head_dim} must be a non-zero multiple of {block_elems}"
            ),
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
        let spec = AttentionSpec::new(2, 1, 4, true)?;
        let rope_spec = RopeSpec::new(10_000.0, 2, 4, false, [1, 0, 0])?;
        let rope = RopeTable::from_spec(rope_spec);

        let q_proj = [
            1.0_f32, 0.0, 0.0, 0.0, // q0
            0.0, 0.0, 0.0, 0.0, // g0 -> sigmoid(0) = 0.5
            0.0, 1.0, 0.0, 0.0, // q1
            100.0, 100.0, 100.0, 100.0, // g1 -> sigmoid(100) = 1.0
        ];
        let k_proj = [1.0_f32, 0.0, 0.0, 0.0];
        // Zero-centered Qwen3.5 norm weights (all zeros -> effective scale 1.0)
        let norm_w = [0.0_f32; 4];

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
            RmsNormConvention::ZeroCentered,
            1e-6,
            &mut q_out,
            Some(&mut gate_out),
            &mut k_out,
        )?;

        let values = [2.0_f32, 4.0, 6.0, 8.0];
        let cache = KvCacheView::new(spec, &k_out, &values, 1)?;
        let mut scores = [0.0_f32; 4];
        let mut out = [0.0_f32; 8];
        gqa_decode_step(spec, &q_out, Some(&gate_out), cache, &mut scores, &mut out)?;

        for (got, expected) in out[0..4].iter().zip([1.0_f32, 2.0, 3.0, 4.0].iter()) {
            assert!((got - expected).abs() < 1e-5);
        }
        for (got, expected) in out[4..8].iter().zip([2.0_f32, 4.0, 6.0, 8.0].iter()) {
            assert!((got - expected).abs() < 1e-5);
        }
        Ok(())
    }

    #[test]
    fn kv_cache_rejects_overflow_and_nan_values() -> Result<(), Box<dyn std::error::Error>> {
        let spec = AttentionSpec::new(2, 1, 4, false)?;
        let keys = [1.0_f32; 4];
        let bad_values = [1.0_f32, f32::NAN, 0.0, 0.0];
        assert_eq!(
            KvCacheView::new(spec, &keys, &bad_values, usize::MAX).err(),
            Some(AttentionError::CapacityOverflow)
        );
        let cache = KvCacheView::new(spec, &keys, &bad_values, 1)?;
        let query = [1.0_f32; 8];
        let mut scores = [0.0_f32; 1];
        let mut out = [0.0_f32; 8];
        assert_eq!(
            gqa_decode_step(spec, &query, None, cache, &mut scores, &mut out),
            Err(AttentionError::Math(MathError::NonFiniteValue))
        );
        // Rejects unexpected gate when spec.output_gate() == false
        assert_eq!(
            gqa_decode_step(spec, &query, Some(&query), cache, &mut scores, &mut out),
            Err(AttentionError::UnexpectedOutputGate)
        );
        Ok(())
    }

    #[test]
    fn f16_and_q8_0_kv_views_match_f32_attention_closely() -> Result<(), Box<dyn std::error::Error>>
    {
        use crate::quant::{f32_to_f16, quantize_q8_0_block};

        let spec = AttentionSpec::new(2, 1, 32, false)?;
        let mut keys_f32 = [0.0_f32; 64];
        let mut vals_f32 = [0.0_f32; 64];
        let mut query = [0.0_f32; 64];
        for i in 0..64 {
            keys_f32[i] = ((i as f32) * 0.13).sin();
            vals_f32[i] = ((i as f32) * 0.17).cos();
            query[i] = ((i as f32) * 0.11).sin();
        }

        let keys_f16: Vec<u16> = keys_f32.iter().copied().map(f32_to_f16).collect();
        let vals_f16: Vec<u16> = vals_f32.iter().copied().map(f32_to_f16).collect();

        let mut keys_q8 = vec![0u8; 2 * Q8_0_BLOCK_BYTES];
        let mut vals_q8 = vec![0u8; 2 * Q8_0_BLOCK_BYTES];
        for t in 0..2 {
            quantize_q8_0_block(
                &keys_f32[t * 32..(t + 1) * 32],
                &mut keys_q8[t * Q8_0_BLOCK_BYTES..(t + 1) * Q8_0_BLOCK_BYTES],
            )?;
            quantize_q8_0_block(
                &vals_f32[t * 32..(t + 1) * 32],
                &mut vals_q8[t * Q8_0_BLOCK_BYTES..(t + 1) * Q8_0_BLOCK_BYTES],
            )?;
        }

        let mut scores = [0.0_f32; 2];
        let mut out_f32 = [0.0_f32; 64];
        let mut out_f16 = [0.0_f32; 64];
        let mut out_q8 = [0.0_f32; 64];

        gqa_decode_step(
            spec,
            &query,
            None,
            KvCacheView::new(spec, &keys_f32, &vals_f32, 2)?,
            &mut scores,
            &mut out_f32,
        )?;
        gqa_decode_step(
            spec,
            &query,
            None,
            KvCacheView::new_f16(spec, &keys_f16, &vals_f16, 2)?,
            &mut scores,
            &mut out_f16,
        )?;
        gqa_decode_step(
            spec,
            &query,
            None,
            KvCacheView::new_q8_0(spec, &keys_q8, &vals_q8, 2)?,
            &mut scores,
            &mut out_q8,
        )?;

        for i in 0..64 {
            assert!(
                (out_f32[i] - out_f16[i]).abs() < 2e-3,
                "f16 mismatch at {i}: {} vs {}",
                out_f32[i],
                out_f16[i]
            );
            assert!(
                (out_f32[i] - out_q8[i]).abs() < 2e-2,
                "q8_0 mismatch at {i}: {} vs {}",
                out_f32[i],
                out_q8[i]
            );
        }
        Ok(())
    }

    #[test]
    fn sparse_gqa_matches_non_contiguous_subset_and_rejects_bad_positions()
    -> Result<(), Box<dyn std::error::Error>> {
        let spec = AttentionSpec::new(4, 2, 8, true)?;
        let stride = 2 * 8;
        let full_seq = 8usize;
        let mut full_k = vec![0.0_f32; full_seq * stride];
        let mut full_v = vec![0.0_f32; full_seq * stride];
        for (i, slot) in full_k.iter_mut().enumerate() {
            *slot = (((i * 7 + 3) % 19) as f32 - 9.0) * 0.15;
        }
        for (i, slot) in full_v.iter_mut().enumerate() {
            *slot = (((i * 11 + 5) % 17) as f32 - 8.0) * 0.2;
        }
        let query: Vec<f32> = (0..4 * 8)
            .map(|i| (((i * 5 + 1) % 13) as f32 - 6.0) * 0.12)
            .collect();
        let gate: Vec<f32> = (0..4 * 8).map(|i| (i as f32 - 16.0) * 0.08).collect();

        // Non-contiguous selected positions: must match dense GQA over a packed 3-token KV cache.
        let sel = [1usize, 5, 7];
        let mut sub_k = Vec::with_capacity(sel.len() * stride);
        let mut sub_v = Vec::with_capacity(sel.len() * stride);
        for &pos in &sel {
            sub_k.extend_from_slice(&full_k[pos * stride..(pos + 1) * stride]);
            sub_v.extend_from_slice(&full_v[pos * stride..(pos + 1) * stride]);
        }

        let full_kv = KvCacheView::new(spec, &full_k, &full_v, full_seq)?;
        let sub_kv = KvCacheView::new(spec, &sub_k, &sub_v, sel.len())?;
        let mut sparse_out = [0.0_f32; 32];
        let mut dense_sub_out = [0.0_f32; 32];
        let mut full_dense_out = [0.0_f32; 32];
        let mut scores = [0.0_f32; 8];

        sparse_gqa_decode_step(
            spec,
            &query,
            Some(&gate),
            full_kv,
            &sel,
            &mut scores,
            &mut sparse_out,
        )?;
        gqa_decode_step(
            spec,
            &query,
            Some(&gate),
            sub_kv,
            &mut scores,
            &mut dense_sub_out,
        )?;
        gqa_decode_step(
            spec,
            &query,
            Some(&gate),
            full_kv,
            &mut scores,
            &mut full_dense_out,
        )?;

        for (a, b) in sparse_out.iter().zip(dense_sub_out.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert!(
            sparse_out
                .iter()
                .zip(full_dense_out.iter())
                .any(|(a, b)| (a - b).abs() > 1e-3),
            "sparse subset output should differ from full dense KV"
        );

        // Reject empty, unsorted, duplicate, and out-of-bounds selections.
        assert_eq!(
            sparse_gqa_decode_step(
                spec,
                &query,
                Some(&gate),
                full_kv,
                &[],
                &mut scores,
                &mut sparse_out
            ),
            Err(AttentionError::EmptyKvCache)
        );
        assert_eq!(
            sparse_gqa_decode_step(
                spec,
                &query,
                Some(&gate),
                full_kv,
                &[3, 1],
                &mut scores,
                &mut sparse_out
            ),
            Err(AttentionError::UnsortedOrDuplicatePositions)
        );
        assert_eq!(
            sparse_gqa_decode_step(
                spec,
                &query,
                Some(&gate),
                full_kv,
                &[2, 2],
                &mut scores,
                &mut sparse_out
            ),
            Err(AttentionError::UnsortedOrDuplicatePositions)
        );
        assert_eq!(
            sparse_gqa_decode_step(
                spec,
                &query,
                Some(&gate),
                full_kv,
                &[0, 8],
                &mut scores,
                &mut sparse_out
            ),
            Err(AttentionError::InvalidSelectedPosition { pos: 8, seq_len: 8 })
        );
        Ok(())
    }
}
