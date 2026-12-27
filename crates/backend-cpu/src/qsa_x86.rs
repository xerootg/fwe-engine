//! Zero-allocation multi-threaded AVX2 + FMA Qwen4 QSA indexer block scoring and head-parallel
//! dense/sparse GQA execution, bit-identical (`to_bits()`) to `fwe-core`.
//!
//! `fwe-core` executes `score_qsa_indexer_blocks_reference` and `sparse_gqa_decode_step` without
//! the `fma` target feature (calling libm `fmaf` inside every inner dot/MAD loop) and runs all 16
//! query heads sequentially on one thread per column. This module keeps the exact per-block and
//! per-position reduction orders under `#[target_feature(enable = "avx2,fma")]` so every
//! `mul_add` lowers to inline `vfmadd` instructions, groups 4 independent positions/blocks to
//! saturate the FMA pipeline, vectorizes the `V` value-accumulation loop across `head_dim`, and
//! spreads `(column, query_head)` and `(column, block_tile)` tasks across all `RowWorkerPool`
//! worker threads with zero heap allocations.

#[cfg(target_arch = "x86_64")]
use core::sync::atomic::{AtomicBool, Ordering};

use fwe_core::attention::{
    AttentionError, KvCacheView, SparseGqaColumn, execute_sparse_gqa_columns_reference,
};
#[cfg(target_arch = "x86_64")]
use fwe_core::attention::{KvPositionSet, KvPrecision, KvRawStorage};
use fwe_core::config::AttentionSpec;
#[cfg(target_arch = "x86_64")]
use fwe_core::ops::{MathError, sigmoid};
#[cfg(target_arch = "x86_64")]
use fwe_core::quant::{Q8_0_BLOCK_BYTES, QK8_0, f16_to_f32};
use fwe_core::qwen4::{
    QsaIndexerColumn, QsaIndexerSpec, Qwen4Error, execute_qsa_indexer_scores_reference,
};
#[cfg(target_arch = "x86_64")]
use fwe_core::tensor::MAX_BATCH_COLUMNS;

use crate::pool::RowWorkerPool;
#[cfg(target_arch = "x86_64")]
use crate::simd_x86::has_avx2_fma;

/// Number of pooled blocks scored per worker task in `execute_qsa_indexer_scores`.
#[cfg(target_arch = "x86_64")]
const INDEXER_BLOCK_TILE: usize = 32;

#[cfg(target_arch = "x86_64")]
struct MutF32Ptr(*mut f32);

// SAFETY: Every worker task indexes disjoint `(col, block_tile)` or `(col, query_head)` slices
// validated before dispatch; no two threads ever alias overlapping elements.
#[cfg(target_arch = "x86_64")]
unsafe impl Sync for MutF32Ptr {}

/// Scores `columns` against `pooled_k` in parallel across `RowWorkerPool` using AVX2 + FMA with
/// zero heap allocations, matching `execute_qsa_indexer_scores_reference` bit for bit.
pub(crate) fn execute_qsa_indexer_scores(
    pool: &mut RowWorkerPool,
    use_avx2: bool,
    spec: QsaIndexerSpec,
    pooled_k: &[f32],
    columns: &[QsaIndexerColumn<'_>],
    scores_stride: usize,
    scores_out: &mut [f32],
) -> Result<(), Qwen4Error> {
    if columns.is_empty() {
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && has_avx2_fma() && columns.len() <= MAX_BATCH_COLUMNS {
        return execute_qsa_indexer_scores_x86(
            pool,
            spec,
            pooled_k,
            columns,
            scores_stride,
            scores_out,
        );
    }

    let _ = (pool, use_avx2);
    execute_qsa_indexer_scores_reference(spec, pooled_k, columns, scores_stride, scores_out)
}

#[cfg(target_arch = "x86_64")]
fn execute_qsa_indexer_scores_x86(
    pool: &mut RowWorkerPool,
    spec: QsaIndexerSpec,
    pooled_k: &[f32],
    columns: &[QsaIndexerColumn<'_>],
    scores_stride: usize,
    scores_out: &mut [f32],
) -> Result<(), Qwen4Error> {
    let head_dim = spec.head_dim();
    let n_heads = spec.num_heads();
    let expected_q = n_heads
        .checked_mul(head_dim)
        .ok_or(Qwen4Error::CapacityOverflow)?;

    let req_out = (columns.len() - 1)
        .checked_mul(scores_stride)
        .and_then(|v| v.checked_add(columns[columns.len() - 1].g_vis))
        .ok_or(Qwen4Error::CapacityOverflow)?;
    if scores_out.len() < req_out {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "block_scores_scratch",
            expected: req_out,
            actual: scores_out.len(),
        });
    }

    let mut tile_prefix = [0usize; MAX_BATCH_COLUMNS + 1];
    for (c, col) in columns.iter().enumerate() {
        if col.q_idx.len() != expected_q {
            return Err(Qwen4Error::SliceLengthMismatch {
                name: "q_idx",
                expected: expected_q,
                actual: col.q_idx.len(),
            });
        }
        // SAFETY: runtime CPUID confirmed AVX2 + FMA.
        if !unsafe { all_finite_avx2(col.q_idx) } {
            return Err(Qwen4Error::Math(MathError::NonFiniteValue));
        }
        if col.g_vis > scores_stride {
            return Err(Qwen4Error::SliceLengthMismatch {
                name: "scores_stride",
                expected: col.g_vis,
                actual: scores_stride,
            });
        }
        let req_k = col
            .g_vis
            .checked_mul(head_dim)
            .ok_or(Qwen4Error::CapacityOverflow)?;
        if pooled_k.len() < req_k {
            return Err(Qwen4Error::SliceLengthMismatch {
                name: "pooled_k",
                expected: req_k,
                actual: pooled_k.len(),
            });
        }
        let tiles = col.g_vis.div_ceil(INDEXER_BLOCK_TILE);
        tile_prefix[c + 1] = tile_prefix[c]
            .checked_add(tiles)
            .ok_or(Qwen4Error::CapacityOverflow)?;
    }

    let total_tiles = tile_prefix[columns.len()];
    if total_tiles == 0 {
        return Ok(());
    }

    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let scores_ptr = MutF32Ptr(scores_out.as_mut_ptr());
    let non_finite = AtomicBool::new(false);
    let prefix_slice = &tile_prefix[..=columns.len()];

    let run_tile = |global_tile: usize| {
        let col_idx = prefix_slice[1..].partition_point(|&end| end <= global_tile);
        let col = &columns[col_idx];
        let local_tile = global_tile - prefix_slice[col_idx];
        let g_start = local_tile * INDEXER_BLOCK_TILE;
        let g_end = (g_start + INDEXER_BLOCK_TILE).min(col.g_vis);
        let scores_ptr = &scores_ptr;
        // SAFETY: `col_idx * scores_stride + g_start .. + (g_end - g_start)` lies inside
        // `scores_out` (`g_end <= col.g_vis <= scores_stride`) and is pairwise disjoint across
        // `global_tile`. Runtime CPUID confirmed AVX2 + FMA.
        let dst = unsafe {
            core::slice::from_raw_parts_mut(
                scores_ptr.0.add(col_idx * scores_stride + g_start),
                g_end - g_start,
            )
        };
        let ok = unsafe {
            score_indexer_tile_avx2(
                pooled_k, col.q_idx, n_heads, head_dim, scale, g_start, g_end, dst,
            )
        };
        if !ok {
            non_finite.store(true, Ordering::Relaxed);
        }
    };
    pool.execute_indexed(total_tiles, &run_tile)
        .map_err(|_| Qwen4Error::CapacityOverflow)?;
    if non_finite.load(Ordering::Relaxed) {
        return Err(Qwen4Error::Math(MathError::NonFiniteValue));
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_indexer_tile_avx2(
    pooled_k: &[f32],
    q_idx: &[f32],
    n_heads: usize,
    head_dim: usize,
    scale: f32,
    g_start: usize,
    g_end: usize,
    dst: &mut [f32],
) -> bool {
    let mut all_ok = true;
    let mut off = 0usize;
    let total = g_end - g_start;

    while off + 4 <= total {
        let g0 = g_start + off;
        let k0 = &pooled_k[g0 * head_dim..(g0 + 1) * head_dim];
        let k1 = &pooled_k[(g0 + 1) * head_dim..(g0 + 2) * head_dim];
        let k2 = &pooled_k[(g0 + 2) * head_dim..(g0 + 3) * head_dim];
        let k3 = &pooled_k[(g0 + 3) * head_dim..(g0 + 4) * head_dim];

        let mut sums = [0.0_f32; 4];
        for h in 0..n_heads {
            let q_vec = &q_idx[h * head_dim..(h + 1) * head_dim];
            let mut d0 = 0.0_f32;
            let mut d1 = 0.0_f32;
            let mut d2 = 0.0_f32;
            let mut d3 = 0.0_f32;
            for i in 0..head_dim {
                let qv = q_vec[i];
                d0 = qv.mul_add(k0[i], d0);
                d1 = qv.mul_add(k1[i], d1);
                d2 = qv.mul_add(k2[i], d2);
                d3 = qv.mul_add(k3[i], d3);
            }
            for (d, s_acc) in [d0, d1, d2, d3].into_iter().zip(sums.iter_mut()) {
                if !d.is_finite() {
                    all_ok = false;
                }
                if d > 0.0 {
                    *s_acc += d;
                }
            }
        }
        for (lane, &sum) in sums.iter().enumerate() {
            let s = sum * scale;
            if !s.is_finite() {
                all_ok = false;
            }
            dst[off + lane] = s;
        }
        off += 4;
    }

    while off < total {
        let g = g_start + off;
        let k_vec = &pooled_k[g * head_dim..(g + 1) * head_dim];
        let mut sum = 0.0_f32;
        for h in 0..n_heads {
            let q_vec = &q_idx[h * head_dim..(h + 1) * head_dim];
            let mut dot = 0.0_f32;
            for (&qv, &kv) in q_vec.iter().zip(k_vec.iter()) {
                dot = qv.mul_add(kv, dot);
            }
            if !dot.is_finite() {
                all_ok = false;
            }
            if dot > 0.0 {
                sum += dot;
            }
        }
        let s = sum * scale;
        if !s.is_finite() {
            all_ok = false;
        }
        dst[off] = s;
        off += 1;
    }

    all_ok
}

/// Executes `columns` against `kv_cache` in parallel across all `(column, query_head)` pairs using
/// AVX2 + FMA with zero heap allocations, matching `execute_sparse_gqa_columns_reference` bit for
/// bit (`to_bits()`).
///
/// `scores_scratch` holds per-head score scratch of stride `head_scores_stride` (requiring
/// `columns.len() * spec.num_attention_heads() * head_scores_stride` elements with
/// `col.positions.len() <= head_scores_stride` for the parallel path).
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_sparse_gqa_columns(
    pool: &mut RowWorkerPool,
    use_avx2: bool,
    spec: AttentionSpec,
    kv_cache: KvCacheView<'_>,
    columns: &[SparseGqaColumn<'_>],
    head_scores_stride: usize,
    scores_scratch: &mut [f32],
    output: &mut [f32],
) -> Result<(), AttentionError> {
    if columns.is_empty() {
        if !output.is_empty() {
            return Err(AttentionError::SliceLengthMismatch {
                name: "output",
                expected: 0,
                actual: output.len(),
            });
        }
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && has_avx2_fma() {
        let q_heads = spec.num_attention_heads();
        let scratch_ok = columns
            .len()
            .checked_mul(q_heads)
            .and_then(|t| t.checked_mul(head_scores_stride))
            .is_some_and(|req| scores_scratch.len() >= req)
            && columns
                .iter()
                .all(|c| c.positions.len() <= head_scores_stride);
        if scratch_ok {
            return execute_sparse_gqa_columns_x86(
                pool,
                spec,
                kv_cache,
                columns,
                head_scores_stride,
                scores_scratch,
                output,
            );
        }
    }

    let _ = (pool, use_avx2, head_scores_stride);
    execute_sparse_gqa_columns_reference(spec, kv_cache, columns, scores_scratch, output)
}

#[cfg(target_arch = "x86_64")]
fn execute_sparse_gqa_columns_x86(
    pool: &mut RowWorkerPool,
    spec: AttentionSpec,
    kv_cache: KvCacheView<'_>,
    columns: &[SparseGqaColumn<'_>],
    head_scores_stride: usize,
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
    let q_dim = q_heads
        .checked_mul(head_dim)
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
    let q8_head_bytes = match kv_cache.precision() {
        KvPrecision::Q8_0 => KvPrecision::Q8_0.head_bytes(head_dim)?,
        KvPrecision::F32 | KvPrecision::F16 => 0,
    };

    for col in columns {
        col.positions.validate(kv_cache.seq_len())?;
        if col.query.len() != q_dim {
            return Err(AttentionError::SliceLengthMismatch {
                name: "query",
                expected: q_dim,
                actual: col.query.len(),
            });
        }
        match (spec.output_gate(), col.gate) {
            (true, Some(g)) if g.len() == q_dim => {
                // SAFETY: runtime CPUID confirmed AVX2 + FMA.
                if !unsafe { all_finite_avx2(g) } {
                    return Err(AttentionError::Math(MathError::NonFiniteValue));
                }
            }
            (true, Some(g)) => {
                return Err(AttentionError::SliceLengthMismatch {
                    name: "gate",
                    expected: q_dim,
                    actual: g.len(),
                });
            }
            (true, None) => return Err(AttentionError::MissingOutputGate),
            (false, Some(_)) => return Err(AttentionError::UnexpectedOutputGate),
            (false, None) => {}
        }
    }

    let total_tasks = columns
        .len()
        .checked_mul(q_heads)
        .ok_or(AttentionError::CapacityOverflow)?;
    let req_scores = total_tasks
        .checked_mul(head_scores_stride)
        .ok_or(AttentionError::CapacityOverflow)?;
    if scores_scratch.len() < req_scores {
        return Err(AttentionError::SliceLengthMismatch {
            name: "scores_scratch",
            expected: req_scores,
            actual: scores_scratch.len(),
        });
    }

    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let raw_storage = kv_cache.raw_storage();
    let scores_ptr = MutF32Ptr(scores_scratch.as_mut_ptr());
    let output_ptr = MutF32Ptr(output.as_mut_ptr());
    let non_finite = AtomicBool::new(false);

    let run_head = |task_id: usize| {
        let col_idx = task_id / q_heads;
        let qh = task_id % q_heads;
        let col = &columns[col_idx];
        let n_pos = col.positions.len();
        let kv_h = qh / group_size;
        let q_vec = &col.query[qh * head_dim..(qh + 1) * head_dim];
        let gate_head = col.gate.map(|g| &g[qh * head_dim..(qh + 1) * head_dim]);
        let scores_ptr = &scores_ptr;
        let output_ptr = &output_ptr;

        // SAFETY: each `task_id` (`col_idx * q_heads + qh`) owns disjoint
        // `[task_id * head_scores_stride .. + n_pos]` inside `scores_scratch` (`n_pos <= head_scores_stride`)
        // and `[task_id * head_dim .. + head_dim]` inside `output` (`col_idx * q_dim + qh * head_dim`).
        // Runtime CPUID confirmed AVX2 + FMA.
        let (scores_head, out_head) = unsafe {
            (
                core::slice::from_raw_parts_mut(
                    scores_ptr.0.add(task_id * head_scores_stride),
                    n_pos,
                ),
                core::slice::from_raw_parts_mut(output_ptr.0.add(task_id * head_dim), head_dim),
            )
        };
        let ok = unsafe {
            eval_sparse_gqa_head_avx2(
                raw_storage,
                kv_heads,
                kv_h,
                head_dim,
                q8_head_bytes,
                scale,
                q_vec,
                gate_head,
                col.positions,
                scores_head,
                out_head,
            )
        };
        if !ok {
            non_finite.store(true, Ordering::Relaxed);
        }
    };
    pool.execute_indexed(total_tasks, &run_head)
        .map_err(|_| AttentionError::CapacityOverflow)?;
    if non_finite.load(Ordering::Relaxed) {
        return Err(AttentionError::Math(MathError::NonFiniteValue));
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn all_finite_avx2(slice: &[f32]) -> bool {
    slice.iter().all(|v| v.is_finite())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_sparse_gqa_head_avx2(
    storage: KvRawStorage<'_>,
    kv_heads: usize,
    kv_h: usize,
    head_dim: usize,
    q8_head_bytes: usize,
    scale: f32,
    q_vec: &[f32],
    gate_head: Option<&[f32]>,
    positions: KvPositionSet<'_>,
    scores: &mut [f32],
    out_head: &mut [f32],
) -> bool {
    let n_pos = positions.len();
    let mut max_score = f32::NEG_INFINITY;

    match storage {
        KvRawStorage::Q8_0 { keys, .. } => {
            let nb = head_dim / QK8_0;
            let mut idx = 0usize;
            while idx + 4 <= n_pos {
                let t0 = positions.position_at(idx);
                let t1 = positions.position_at(idx + 1);
                let t2 = positions.position_at(idx + 2);
                let t3 = positions.position_at(idx + 3);
                let kb0 = &keys[(t0 * kv_heads + kv_h) * q8_head_bytes..][..q8_head_bytes];
                let kb1 = &keys[(t1 * kv_heads + kv_h) * q8_head_bytes..][..q8_head_bytes];
                let kb2 = &keys[(t2 * kv_heads + kv_h) * q8_head_bytes..][..q8_head_bytes];
                let kb3 = &keys[(t3 * kv_heads + kv_h) * q8_head_bytes..][..q8_head_bytes];

                let mut sums = [0.0_f32; 4];
                for b in 0..nb {
                    let b0 = &kb0[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                    let b1 = &kb1[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                    let b2 = &kb2[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                    let b3 = &kb3[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];

                    let d0 = f16_to_f32(u16::from_le_bytes([b0[0], b0[1]]));
                    let d1 = f16_to_f32(u16::from_le_bytes([b1[0], b1[1]]));
                    let d2 = f16_to_f32(u16::from_le_bytes([b2[0], b2[1]]));
                    let d3 = f16_to_f32(u16::from_le_bytes([b3[0], b3[1]]));
                    if !d0.is_finite() || !d1.is_finite() || !d2.is_finite() || !d3.is_finite() {
                        return false;
                    }

                    let q_slice = &q_vec[b * QK8_0..(b + 1) * QK8_0];
                    let mut a0 = 0.0_f32;
                    let mut a1 = 0.0_f32;
                    let mut a2 = 0.0_f32;
                    let mut a3 = 0.0_f32;
                    for r in 0..QK8_0 {
                        let qv = q_slice[r];
                        a0 = qv.mul_add(f32::from(b0[2 + r] as i8), a0);
                        a1 = qv.mul_add(f32::from(b1[2 + r] as i8), a1);
                        a2 = qv.mul_add(f32::from(b2[2 + r] as i8), a2);
                        a3 = qv.mul_add(f32::from(b3[2 + r] as i8), a3);
                    }
                    sums[0] = d0.mul_add(a0, sums[0]);
                    sums[1] = d1.mul_add(a1, sums[1]);
                    sums[2] = d2.mul_add(a2, sums[2]);
                    sums[3] = d3.mul_add(a3, sums[3]);
                    if !sums[0].is_finite()
                        || !sums[1].is_finite()
                        || !sums[2].is_finite()
                        || !sums[3].is_finite()
                    {
                        return false;
                    }
                }
                for (lane, &sum) in sums.iter().enumerate() {
                    let s = sum * scale;
                    if !s.is_finite() {
                        return false;
                    }
                    if s > max_score {
                        max_score = s;
                    }
                    scores[idx + lane] = s;
                }
                idx += 4;
            }
            while idx < n_pos {
                let t = positions.position_at(idx);
                let kb = &keys[(t * kv_heads + kv_h) * q8_head_bytes..][..q8_head_bytes];
                let mut sum = 0.0_f32;
                for b in 0..nb {
                    let blk = &kb[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    if !d.is_finite() {
                        return false;
                    }
                    let q_slice = &q_vec[b * QK8_0..(b + 1) * QK8_0];
                    let mut blk_acc = 0.0_f32;
                    for (&qv, &kq) in q_slice.iter().zip(&blk[2..Q8_0_BLOCK_BYTES]) {
                        blk_acc = qv.mul_add(f32::from(kq as i8), blk_acc);
                    }
                    sum = d.mul_add(blk_acc, sum);
                    if !sum.is_finite() {
                        return false;
                    }
                }
                let s = sum * scale;
                if !s.is_finite() {
                    return false;
                }
                if s > max_score {
                    max_score = s;
                }
                scores[idx] = s;
                idx += 1;
            }
        }
        KvRawStorage::F32 { keys, .. } => {
            let mut idx = 0usize;
            while idx + 4 <= n_pos {
                let k0 =
                    &keys[(positions.position_at(idx) * kv_heads + kv_h) * head_dim..][..head_dim];
                let k1 = &keys[(positions.position_at(idx + 1) * kv_heads + kv_h) * head_dim..]
                    [..head_dim];
                let k2 = &keys[(positions.position_at(idx + 2) * kv_heads + kv_h) * head_dim..]
                    [..head_dim];
                let k3 = &keys[(positions.position_at(idx + 3) * kv_heads + kv_h) * head_dim..]
                    [..head_dim];
                let mut a0 = 0.0_f32;
                let mut a1 = 0.0_f32;
                let mut a2 = 0.0_f32;
                let mut a3 = 0.0_f32;
                for d in 0..head_dim {
                    let qv = q_vec[d];
                    a0 = qv.mul_add(k0[d], a0);
                    a1 = qv.mul_add(k1[d], a1);
                    a2 = qv.mul_add(k2[d], a2);
                    a3 = qv.mul_add(k3[d], a3);
                }
                for (lane, dot) in [a0, a1, a2, a3].into_iter().enumerate() {
                    let s = dot * scale;
                    if !s.is_finite() {
                        return false;
                    }
                    if s > max_score {
                        max_score = s;
                    }
                    scores[idx + lane] = s;
                }
                idx += 4;
            }
            while idx < n_pos {
                let kv =
                    &keys[(positions.position_at(idx) * kv_heads + kv_h) * head_dim..][..head_dim];
                let mut acc = 0.0_f32;
                for (&qv, &k_elem) in q_vec.iter().zip(kv.iter()) {
                    acc = qv.mul_add(k_elem, acc);
                }
                let s = acc * scale;
                if !s.is_finite() {
                    return false;
                }
                if s > max_score {
                    max_score = s;
                }
                scores[idx] = s;
                idx += 1;
            }
        }
        KvRawStorage::F16 { keys, .. } => {
            for (idx, score_slot) in scores.iter_mut().enumerate() {
                let kv =
                    &keys[(positions.position_at(idx) * kv_heads + kv_h) * head_dim..][..head_dim];
                let mut acc = 0.0_f32;
                for (&qv, &kv_bits) in q_vec.iter().zip(kv.iter()) {
                    acc = qv.mul_add(f16_to_f32(kv_bits), acc);
                }
                let s = acc * scale;
                if !s.is_finite() {
                    return false;
                }
                if s > max_score {
                    max_score = s;
                }
                *score_slot = s;
            }
        }
    }

    let mut sum_exp = 0.0_f32;
    for s in scores.iter_mut() {
        let w = (*s - max_score).exp();
        *s = w;
        sum_exp += w;
    }
    let inv_sum = 1.0_f32 / sum_exp;

    out_head.fill(0.0_f32);
    match storage {
        KvRawStorage::Q8_0 { values, .. } => {
            let nb = head_dim / QK8_0;
            for (i, &w_raw) in scores.iter().enumerate() {
                let t = positions.position_at(i);
                let prob = w_raw * inv_sum;
                let v_bytes = &values[(t * kv_heads + kv_h) * q8_head_bytes..][..q8_head_bytes];
                for b in 0..nb {
                    let blk = &v_bytes[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let sc = prob * d;
                    if !sc.is_finite() {
                        return false;
                    }
                    let out_slice = &mut out_head[b * QK8_0..(b + 1) * QK8_0];
                    for (out, &vb) in out_slice.iter_mut().zip(&blk[2..Q8_0_BLOCK_BYTES]) {
                        *out = sc.mul_add(f32::from(vb as i8), *out);
                    }
                }
            }
        }
        KvRawStorage::F32 { values, .. } => {
            for (i, &w_raw) in scores.iter().enumerate() {
                let t = positions.position_at(i);
                let prob = w_raw * inv_sum;
                let v_vec = &values[(t * kv_heads + kv_h) * head_dim..][..head_dim];
                for (dst, &vv) in out_head.iter_mut().zip(v_vec.iter()) {
                    *dst = prob.mul_add(vv, *dst);
                }
            }
        }
        KvRawStorage::F16 { values, .. } => {
            for (i, &w_raw) in scores.iter().enumerate() {
                let t = positions.position_at(i);
                let prob = w_raw * inv_sum;
                let v_vec = &values[(t * kv_heads + kv_h) * head_dim..][..head_dim];
                for (dst, &vv_bits) in out_head.iter_mut().zip(v_vec.iter()) {
                    let vv = f16_to_f32(vv_bits);
                    *dst = prob.mul_add(vv, *dst);
                }
            }
        }
    }

    if !out_head.iter().all(|v| v.is_finite()) {
        return false;
    }

    if let Some(g) = gate_head {
        for (dst, &gv) in out_head.iter_mut().zip(g.iter()) {
            *dst *= sigmoid(gv);
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use crate::CpuBackend;
    use fwe_core::attention::{
        AttentionError, KvCacheView, KvPositionSet, KvPrecision, SparseGqaColumn,
        execute_sparse_gqa_columns_reference,
    };
    use fwe_core::config::AttentionSpec;
    use fwe_core::ops::MathError;
    use fwe_core::quant::{Q8_0_BLOCK_BYTES, QK8_0, f32_to_f16, quantize_q8_0_block};
    use fwe_core::qwen4::{QsaIndexerColumn, QsaIndexerSpec, execute_qsa_indexer_scores_reference};
    use fwe_core::splitmix64::SplitMix64;

    fn next_f32(rng: &mut SplitMix64, scale: f32) -> f32 {
        (((rng.next_u64() >> 32) as u32 & 0xffff) as f32 / 32768.0 - 1.0) * scale
    }

    #[test]
    fn avx2_qsa_indexer_scores_match_core_reference_bit_for_bit()
    -> Result<(), Box<dyn std::error::Error>> {
        let spec = QsaIndexerSpec::new(16, 1, 64, 4, 256)?;
        let q_dim = spec.num_heads() * spec.head_dim();
        let max_g = 173usize;
        let stride = 180usize;
        let mut rng = SplitMix64::new(0x51a0_2026_1227_0001);
        let pooled_k: Vec<f32> = (0..max_g * spec.head_dim())
            .map(|_| next_f32(&mut rng, 0.8))
            .collect();

        let g_counts = [1usize, 3, 4, 7, 32, 65, 173];
        let queries: Vec<Vec<f32>> = g_counts
            .iter()
            .map(|_| (0..q_dim).map(|_| next_f32(&mut rng, 0.9)).collect())
            .collect();
        let columns: Vec<QsaIndexerColumn<'_>> = queries
            .iter()
            .zip(&g_counts)
            .map(|(q, &g)| QsaIndexerColumn { q_idx: q, g_vis: g })
            .collect();

        let mut ref_scores = vec![0.0_f32; columns.len() * stride];
        execute_qsa_indexer_scores_reference(spec, &pooled_k, &columns, stride, &mut ref_scores)?;

        for threads in [1usize, 4, 16] {
            let mut backend = CpuBackend::host_ddr5_profile_with_threads(64, threads)?;
            let mut got_scores = vec![0.0_f32; columns.len() * stride];
            backend.execute_qsa_indexer_scores(
                spec,
                &pooled_k,
                &columns,
                stride,
                &mut got_scores,
            )?;
            for (c, &g_vis) in g_counts.iter().enumerate() {
                for g in 0..g_vis {
                    let idx = c * stride + g;
                    assert_eq!(
                        got_scores[idx].to_bits(),
                        ref_scores[idx].to_bits(),
                        "indexer score col={c} block={g} threads={threads}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn avx2_sparse_and_dense_gqa_columns_match_core_reference_bit_for_bit()
    -> Result<(), Box<dyn std::error::Error>> {
        for gated in [true, false] {
            let spec = AttentionSpec::new(16, 2, 64, gated)?;
            let seq_len = 139usize;
            let q_heads = spec.num_attention_heads();
            let q_dim = q_heads * spec.head_dim();
            let kv_dim = spec.num_key_value_heads() * spec.head_dim();

            let mut rng = SplitMix64::new(0x9a51_2026 ^ u64::from(gated));
            let k_f32: Vec<f32> = (0..seq_len * kv_dim)
                .map(|_| next_f32(&mut rng, 0.7))
                .collect();
            let v_f32: Vec<f32> = (0..seq_len * kv_dim)
                .map(|_| next_f32(&mut rng, 0.7))
                .collect();
            let k_f16: Vec<u16> = k_f32.iter().copied().map(f32_to_f16).collect();
            let v_f16: Vec<u16> = v_f32.iter().copied().map(f32_to_f16).collect();

            let head_bytes = KvPrecision::Q8_0.head_bytes(spec.head_dim())?;
            let blocks_per_head = spec.head_dim() / QK8_0;
            let mut k_q8 = vec![0u8; seq_len * spec.num_key_value_heads() * head_bytes];
            let mut v_q8 = vec![0u8; seq_len * spec.num_key_value_heads() * head_bytes];
            for h in 0..seq_len * spec.num_key_value_heads() {
                for b in 0..blocks_per_head {
                    let src_off = h * spec.head_dim() + b * QK8_0;
                    let dst_off = h * head_bytes + b * Q8_0_BLOCK_BYTES;
                    quantize_q8_0_block(
                        &k_f32[src_off..src_off + QK8_0],
                        &mut k_q8[dst_off..dst_off + Q8_0_BLOCK_BYTES],
                    )?;
                    quantize_q8_0_block(
                        &v_f32[src_off..src_off + QK8_0],
                        &mut v_q8[dst_off..dst_off + Q8_0_BLOCK_BYTES],
                    )?;
                }
            }

            let sparse_a: Vec<usize> = (0..53).map(|i| i * 2 + 1).collect();
            let sparse_b: Vec<usize> = vec![0, 3, 17, 64, 138];
            let queries: Vec<Vec<f32>> = (0..4)
                .map(|_| (0..q_dim).map(|_| next_f32(&mut rng, 0.9)).collect())
                .collect();
            let gates: Vec<Vec<f32>> = (0..4)
                .map(|_| (0..q_dim).map(|_| next_f32(&mut rng, 1.5)).collect())
                .collect();

            let views = [
                KvCacheView::new(spec, &k_f32, &v_f32, seq_len)?,
                KvCacheView::new_f16(spec, &k_f16, &v_f16, seq_len)?,
                KvCacheView::new_q8_0(spec, &k_q8, &v_q8, seq_len)?,
            ];

            for view in views {
                let columns = [
                    SparseGqaColumn {
                        query: &queries[0],
                        gate: gated.then_some(gates[0].as_slice()),
                        positions: KvPositionSet::Dense(1),
                    },
                    SparseGqaColumn {
                        query: &queries[1],
                        gate: gated.then_some(gates[1].as_slice()),
                        positions: KvPositionSet::Dense(seq_len),
                    },
                    SparseGqaColumn {
                        query: &queries[2],
                        gate: gated.then_some(gates[2].as_slice()),
                        positions: KvPositionSet::Sparse(&sparse_a),
                    },
                    SparseGqaColumn {
                        query: &queries[3],
                        gate: gated.then_some(gates[3].as_slice()),
                        positions: KvPositionSet::Sparse(&sparse_b),
                    },
                ];

                let mut ref_out = vec![0.0_f32; 4 * q_dim];
                let mut ref_scratch = vec![0.0_f32; seq_len];
                execute_sparse_gqa_columns_reference(
                    spec,
                    view,
                    &columns,
                    &mut ref_scratch,
                    &mut ref_out,
                )?;

                for threads in [1usize, 4, 16] {
                    let mut backend = CpuBackend::host_ddr5_profile_with_threads(64, threads)?;
                    let mut got_out = vec![0.0_f32; 4 * q_dim];
                    let mut got_scratch = vec![0.0_f32; 4 * q_heads * seq_len];
                    backend.execute_sparse_gqa_columns(
                        spec,
                        view,
                        &columns,
                        seq_len,
                        &mut got_scratch,
                        &mut got_out,
                    )?;
                    for (i, (&got, &want)) in got_out.iter().zip(&ref_out).enumerate() {
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "prec={:?} gated={gated} elem={i} threads={threads}",
                            view.precision()
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn avx2_sparse_gqa_rejects_non_finite_values_even_under_zero_gate()
    -> Result<(), Box<dyn std::error::Error>> {
        let spec = AttentionSpec::new(2, 1, 32, true)?;
        let keys = vec![0.1_f32; 64];
        let mut bad_vals = vec![0.2_f32; 64];
        bad_vals[63] = f32::INFINITY;
        let view = KvCacheView::new(spec, &keys, &bad_vals, 2)?;

        let q = vec![0.3_f32; 64];
        let zero_gate = vec![-1000.0_f32; 64];
        let mut scores = vec![0.0_f32; 2 * 2];
        let mut out = vec![0.0_f32; 64];
        let mut backend = CpuBackend::host_ddr5_profile_with_threads(64, 2)?;
        let columns = [SparseGqaColumn {
            query: &q,
            gate: Some(&zero_gate),
            positions: KvPositionSet::Dense(2),
        }];
        assert_eq!(
            backend.execute_sparse_gqa_columns(spec, view, &columns, 2, &mut scores, &mut out),
            Err(AttentionError::Math(MathError::NonFiniteValue))
        );
        Ok(())
    }
}
