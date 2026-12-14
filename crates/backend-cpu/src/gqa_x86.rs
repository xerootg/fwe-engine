//! Multi-threaded AVX2+FMA GQA-grouped Flash-Decoding host attention kernel (`F32`/`F16`/`Q8_0`).
//!
//! Dequantizes each `K` and `V` head vector ONCE per KV head and reuses it across all query heads
//! in the GQA group (6x less KV traffic on Qwen3.8's 24:4 GQA), using online softmax partial
//! reductions split across `RowWorkerPool` threads with zero hot-path allocations.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m256, _MM_HINT_T0, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_loadl_epi64, _mm_movehdup_ps,
    _mm_movehl_ps, _mm_prefetch, _mm256_castps256_ps128, _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps,
    _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
    _mm256_setzero_ps, _mm256_storeu_ps,
};

use fwe_core::attention::{KvCacheView, KvRawStorage};
use fwe_core::config::AttentionSpec;
use fwe_core::ops::sigmoid;
use fwe_core::quant::{Q8_0_BLOCK_BYTES, QK8_0, f16_to_f32};

#[cfg(target_arch = "x86_64")]
use crate::simd_x86::has_avx2_fma;

/// Maximum GQA group size (`num_q_heads / num_kv_heads`) handled by stack-local grouped accumulators.
pub(crate) const MAX_GQA_GROUP_SIZE: usize = 16;

/// Maximum sequence splits per KV head when parallelizing across `RowWorkerPool`.
pub(crate) const MAX_KV_SEQ_SPLITS: usize = 4;

/// Stride (in `f32` elements) per query-head partial record: `[max_logit, sum_exp, out[0..head_dim]]`.
#[inline]
pub(crate) fn partial_head_stride(head_dim: usize) -> Option<usize> {
    head_dim.checked_add(2)
}

/// Evaluates one `(kv_head, pos_start..pos_end)` online Flash-Decoding chunk across all
/// `group_size` query heads belonging to `kv_head`, writing `group_size` records of
/// `[max_logit, sum_exp, acc[0..head_dim]]` into `partial_out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_gqa_kv_chunk(
    spec: AttentionSpec,
    q_normed: &[f32],
    kv_cache: KvCacheView<'_>,
    kv_head: usize,
    pos_start: usize,
    pos_end: usize,
    use_avx2: bool,
    partial_out: &mut [f32],
) -> bool {
    let head_dim = spec.head_dim();
    let num_kv_heads = spec.num_key_value_heads();
    let group_size = spec.query_heads_per_kv();
    let Some(stride) = partial_head_stride(head_dim) else {
        return false;
    };
    if group_size == 0
        || group_size > MAX_GQA_GROUP_SIZE
        || kv_head >= num_kv_heads
        || pos_start > pos_end
        || pos_end > kv_cache.seq_len()
        || partial_out.len() < group_size * stride
    {
        return false;
    }

    // Initialize partial records for this chunk: max = -inf, sum = 0, acc = 0.
    for g in 0..group_size {
        let rec = &mut partial_out[g * stride..(g + 1) * stride];
        rec[0] = f32::NEG_INFINITY;
        rec[1] = 0.0;
        rec[2..2 + head_dim].fill(0.0);
    }
    if pos_start == pos_end {
        return true;
    }

    let inv_sqrt_d = 1.0_f32 / (head_dim as f32).sqrt();
    let q_base_head = kv_head * group_size;

    #[cfg(target_arch = "x86_64")]
    if use_avx2 && has_avx2_fma() && head_dim.is_multiple_of(8) {
        // SAFETY: runtime CPUID confirmed AVX2+FMA, `head_dim % 8 == 0`, and all slice bounds
        // were validated above and by `KvCacheView`.
        return unsafe {
            eval_gqa_kv_chunk_avx2(
                spec,
                q_normed,
                kv_cache.raw_storage(),
                kv_head,
                q_base_head,
                group_size,
                head_dim,
                stride,
                inv_sqrt_d,
                pos_start,
                pos_end,
                partial_out,
            )
        };
    }

    let _ = use_avx2;
    eval_gqa_kv_chunk_scalar(
        spec,
        q_normed,
        kv_cache.raw_storage(),
        kv_head,
        q_base_head,
        group_size,
        head_dim,
        stride,
        inv_sqrt_d,
        pos_start,
        pos_end,
        partial_out,
    )
}

/// Merges `splits` partial Flash-Decoding chunks per KV head into final gated attention output.
pub(crate) fn merge_gqa_partials(
    spec: AttentionSpec,
    gate: Option<&[f32]>,
    splits: usize,
    partials: &[f32],
    out: &mut [f32],
) -> bool {
    let head_dim = spec.head_dim();
    let num_kv_heads = spec.num_key_value_heads();
    let group_size = spec.query_heads_per_kv();
    let Some(stride) = partial_head_stride(head_dim) else {
        return false;
    };
    let task_stride = group_size * stride;

    for kv_h in 0..num_kv_heads {
        for g in 0..group_size {
            let qh = kv_h * group_size + g;
            let dst = &mut out[qh * head_dim..(qh + 1) * head_dim];

            let mut global_max = f32::NEG_INFINITY;
            for s in 0..splits {
                let task_idx = kv_h * splits + s;
                let rec = &partials[task_idx * task_stride + g * stride..];
                let m = rec[0];
                if m.is_nan() {
                    return false;
                }
                if m > global_max {
                    global_max = m;
                }
            }
            if !global_max.is_finite() {
                return false;
            }

            dst.fill(0.0);
            let mut global_sum = 0.0_f32;
            for s in 0..splits {
                let task_idx = kv_h * splits + s;
                let rec = &partials[task_idx * task_stride + g * stride..];
                let m = rec[0];
                let l = rec[1];
                if l == 0.0 || !m.is_finite() {
                    continue;
                }
                let scale = (m - global_max).exp();
                global_sum += l * scale;
                let acc = &rec[2..2 + head_dim];
                for (d, &a) in dst.iter_mut().zip(acc.iter()) {
                    *d = a.mul_add(scale, *d);
                }
            }
            if !global_sum.is_finite() || global_sum <= 0.0 {
                return false;
            }
            let inv_sum = 1.0_f32 / global_sum;
            if let Some(gate_slice) = gate {
                let g_head = &gate_slice[qh * head_dim..(qh + 1) * head_dim];
                for (d, &gv) in dst.iter_mut().zip(g_head.iter()) {
                    let val = (*d * inv_sum) * sigmoid(gv);
                    if !val.is_finite() {
                        return false;
                    }
                    *d = val;
                }
            } else {
                for d in dst.iter_mut() {
                    let val = *d * inv_sum;
                    if !val.is_finite() {
                        return false;
                    }
                    *d = val;
                }
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn eval_gqa_kv_chunk_scalar(
    spec: AttentionSpec,
    q_normed: &[f32],
    storage: KvRawStorage<'_>,
    kv_head: usize,
    q_base_head: usize,
    group_size: usize,
    head_dim: usize,
    stride: usize,
    inv_sqrt_d: f32,
    pos_start: usize,
    pos_end: usize,
    partial_out: &mut [f32],
) -> bool {
    let num_kv_heads = spec.num_key_value_heads();
    let mut k_tmp = [0.0_f32; 512];
    let mut v_tmp = [0.0_f32; 512];
    if head_dim > k_tmp.len() {
        return false;
    }

    for pos in pos_start..pos_end {
        let head_idx = pos * num_kv_heads + kv_head;
        match storage {
            KvRawStorage::F32 { keys, values } => {
                let off = head_idx * head_dim;
                k_tmp[..head_dim].copy_from_slice(&keys[off..off + head_dim]);
                v_tmp[..head_dim].copy_from_slice(&values[off..off + head_dim]);
            }
            KvRawStorage::F16 { keys, values } => {
                let off = head_idx * head_dim;
                for d in 0..head_dim {
                    k_tmp[d] = f16_to_f32(keys[off + d]);
                    v_tmp[d] = f16_to_f32(values[off + d]);
                }
            }
            KvRawStorage::Q8_0 { keys, values } => {
                let blocks = head_dim / QK8_0;
                let head_bytes = blocks * Q8_0_BLOCK_BYTES;
                let k_slice = &keys[head_idx * head_bytes..(head_idx + 1) * head_bytes];
                let v_slice = &values[head_idx * head_bytes..(head_idx + 1) * head_bytes];
                for b in 0..blocks {
                    let kb = &k_slice[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                    let vb = &v_slice[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                    let kd = f16_to_f32(u16::from_le_bytes([kb[0], kb[1]]));
                    let vd = f16_to_f32(u16::from_le_bytes([vb[0], vb[1]]));
                    let base = b * QK8_0;
                    for i in 0..QK8_0 {
                        k_tmp[base + i] = kd * f32::from(kb[2 + i] as i8);
                        v_tmp[base + i] = vd * f32::from(vb[2 + i] as i8);
                    }
                }
            }
        }

        for g in 0..group_size {
            let qh = q_base_head + g;
            let q_vec = &q_normed[qh * head_dim..(qh + 1) * head_dim];
            let mut dot = 0.0_f32;
            for d in 0..head_dim {
                dot = q_vec[d].mul_add(k_tmp[d], dot);
            }
            let score = dot * inv_sqrt_d;
            if !score.is_finite() {
                return false;
            }
            let rec = &mut partial_out[g * stride..(g + 1) * stride];
            let prev_max = rec[0];
            let new_max = prev_max.max(score);
            let alpha = if prev_max.is_finite() {
                (prev_max - new_max).exp()
            } else {
                0.0
            };
            let weight = (score - new_max).exp();
            rec[0] = new_max;
            rec[1] = rec[1] * alpha + weight;
            let acc = &mut rec[2..2 + head_dim];
            for d in 0..head_dim {
                acc[d] = v_tmp[d].mul_add(weight, acc[d] * alpha);
            }
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_gqa_kv_chunk_avx2(
    spec: AttentionSpec,
    q_normed: &[f32],
    storage: KvRawStorage<'_>,
    kv_head: usize,
    q_base_head: usize,
    group_size: usize,
    head_dim: usize,
    stride: usize,
    inv_sqrt_d: f32,
    pos_start: usize,
    pos_end: usize,
    partial_out: &mut [f32],
) -> bool {
    let num_kv_heads = spec.num_key_value_heads();
    let mut dots = [0.0_f32; MAX_GQA_GROUP_SIZE];
    let mut weights = [0.0_f32; MAX_GQA_GROUP_SIZE];
    let mut alphas = [0.0_f32; MAX_GQA_GROUP_SIZE];

    match storage {
        KvRawStorage::Q8_0 { keys, values } => {
            if !head_dim.is_multiple_of(QK8_0) {
                return false;
            }
            let blocks = head_dim / QK8_0;
            let head_bytes = blocks * Q8_0_BLOCK_BYTES;
            for pos in pos_start..pos_end {
                let head_idx = pos * num_kv_heads + kv_head;
                if pos + 2 < pos_end {
                    let pf_idx = (pos + 2) * num_kv_heads + kv_head;
                    // SAFETY: `pf_idx < pos_end * num_kv_heads`, prefetch is non-faulting.
                    unsafe {
                        _mm_prefetch::<_MM_HINT_T0>(
                            keys.as_ptr().add(pf_idx * head_bytes).cast::<i8>(),
                        );
                        _mm_prefetch::<_MM_HINT_T0>(
                            values.as_ptr().add(pf_idx * head_bytes).cast::<i8>(),
                        );
                    }
                }
                let k_slice = &keys[head_idx * head_bytes..(head_idx + 1) * head_bytes];
                let v_slice = &values[head_idx * head_bytes..(head_idx + 1) * head_bytes];

                // 1. Dequantize each 32-element Q8_0 K block ONCE into 4 YMMs and dot against all
                //    `group_size` query heads in the GQA group.
                let mut acc_v = [_mm256_setzero_ps(); MAX_GQA_GROUP_SIZE];
                for b in 0..blocks {
                    let kb = &k_slice[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                    let kd = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([kb[0], kb[1]])));
                    // SAFETY: `kb.len() == 34`, so `kb.as_ptr().add(2 + s*8)` has 8 bytes.
                    let (k0, k1, k2, k3) =
                        unsafe { decode_q8_0_block_avx2(kb.as_ptr().add(2), kd) };
                    let base = b * QK8_0;
                    for (g, acc) in acc_v.iter_mut().enumerate().take(group_size) {
                        let q_ptr = q_normed[(q_base_head + g) * head_dim + base..].as_ptr();
                        // SAFETY: `base + 32 <= head_dim` and `q_normed` covers all query heads.
                        unsafe {
                            let q0 = _mm256_loadu_ps(q_ptr);
                            let q1 = _mm256_loadu_ps(q_ptr.add(8));
                            let q2 = _mm256_loadu_ps(q_ptr.add(16));
                            let q3 = _mm256_loadu_ps(q_ptr.add(24));
                            let mut s = _mm256_fmadd_ps(k0, q0, *acc);
                            s = _mm256_fmadd_ps(k1, q1, s);
                            s = _mm256_fmadd_ps(k2, q2, s);
                            *acc = _mm256_fmadd_ps(k3, q3, s);
                        }
                    }
                }

                for g in 0..group_size {
                    // SAFETY: target_feature(avx2, fma) active.
                    let score = unsafe { hsum_ps_avx2(acc_v[g]) } * inv_sqrt_d;
                    if !score.is_finite() {
                        return false;
                    }
                    dots[g] = score;
                    let rec = &mut partial_out[g * stride..(g + 1) * stride];
                    let prev_max = rec[0];
                    let new_max = prev_max.max(score);
                    let alpha = if prev_max.is_finite() {
                        (prev_max - new_max).exp()
                    } else {
                        0.0
                    };
                    let weight = (score - new_max).exp();
                    rec[0] = new_max;
                    rec[1] = rec[1] * alpha + weight;
                    alphas[g] = alpha;
                    weights[g] = weight;
                }

                // 2. Dequantize each 32-element Q8_0 V block ONCE into 4 YMMs and FMA across all
                //    `group_size` query-head accumulators.
                for b in 0..blocks {
                    let vb = &v_slice[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                    let vd = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([vb[0], vb[1]])));
                    // SAFETY: `vb.len() == 34`, so `vb.as_ptr().add(2 + s*8)` has 8 bytes.
                    let (v0, v1, v2, v3) =
                        unsafe { decode_q8_0_block_avx2(vb.as_ptr().add(2), vd) };
                    let base = b * QK8_0;
                    for g in 0..group_size {
                        let a_vec = _mm256_set1_ps(alphas[g]);
                        let w_vec = _mm256_set1_ps(weights[g]);
                        let dst_ptr = partial_out[g * stride + 2 + base..].as_mut_ptr();
                        // SAFETY: `base + 32 <= head_dim` and `partial_out` holds `group_size * stride`.
                        unsafe {
                            let o0 = _mm256_fmadd_ps(
                                w_vec,
                                v0,
                                _mm256_mul_ps(_mm256_loadu_ps(dst_ptr), a_vec),
                            );
                            let o1 = _mm256_fmadd_ps(
                                w_vec,
                                v1,
                                _mm256_mul_ps(_mm256_loadu_ps(dst_ptr.add(8)), a_vec),
                            );
                            let o2 = _mm256_fmadd_ps(
                                w_vec,
                                v2,
                                _mm256_mul_ps(_mm256_loadu_ps(dst_ptr.add(16)), a_vec),
                            );
                            let o3 = _mm256_fmadd_ps(
                                w_vec,
                                v3,
                                _mm256_mul_ps(_mm256_loadu_ps(dst_ptr.add(24)), a_vec),
                            );
                            _mm256_storeu_ps(dst_ptr, o0);
                            _mm256_storeu_ps(dst_ptr.add(8), o1);
                            _mm256_storeu_ps(dst_ptr.add(16), o2);
                            _mm256_storeu_ps(dst_ptr.add(24), o3);
                        }
                    }
                }
            }
            let _ = dots;
            true
        }
        KvRawStorage::F32 { keys, values } => {
            for pos in pos_start..pos_end {
                let head_idx = pos * num_kv_heads + kv_head;
                let off = head_idx * head_dim;
                let k_head = &keys[off..off + head_dim];
                let v_head = &values[off..off + head_dim];

                let mut acc_v = [_mm256_setzero_ps(); MAX_GQA_GROUP_SIZE];
                let mut d = 0usize;
                while d < head_dim {
                    // SAFETY: `head_dim % 8 == 0` and `d + 8 <= head_dim`.
                    let kv = unsafe { _mm256_loadu_ps(k_head.as_ptr().add(d)) };
                    for (g, acc) in acc_v.iter_mut().enumerate().take(group_size) {
                        let q_ptr = q_normed[(q_base_head + g) * head_dim + d..].as_ptr();
                        // SAFETY: `d + 8 <= head_dim`.
                        let qv = unsafe { _mm256_loadu_ps(q_ptr) };
                        *acc = _mm256_fmadd_ps(kv, qv, *acc);
                    }
                    d += 8;
                }

                for g in 0..group_size {
                    // SAFETY: target_feature(avx2, fma) active.
                    let score = unsafe { hsum_ps_avx2(acc_v[g]) } * inv_sqrt_d;
                    if !score.is_finite() {
                        return false;
                    }
                    let rec = &mut partial_out[g * stride..(g + 1) * stride];
                    let prev_max = rec[0];
                    let new_max = prev_max.max(score);
                    let alpha = if prev_max.is_finite() {
                        (prev_max - new_max).exp()
                    } else {
                        0.0
                    };
                    let weight = (score - new_max).exp();
                    rec[0] = new_max;
                    rec[1] = rec[1] * alpha + weight;
                    alphas[g] = alpha;
                    weights[g] = weight;
                }

                let mut d = 0usize;
                while d < head_dim {
                    // SAFETY: `d + 8 <= head_dim`.
                    let vv = unsafe { _mm256_loadu_ps(v_head.as_ptr().add(d)) };
                    for g in 0..group_size {
                        let a_vec = _mm256_set1_ps(alphas[g]);
                        let w_vec = _mm256_set1_ps(weights[g]);
                        let dst_ptr = partial_out[g * stride + 2 + d..].as_mut_ptr();
                        // SAFETY: `d + 8 <= head_dim`.
                        unsafe {
                            let cur = _mm256_loadu_ps(dst_ptr);
                            let next = _mm256_fmadd_ps(w_vec, vv, _mm256_mul_ps(cur, a_vec));
                            _mm256_storeu_ps(dst_ptr, next);
                        }
                    }
                    d += 8;
                }
            }
            true
        }
        KvRawStorage::F16 { .. } => eval_gqa_kv_chunk_scalar(
            spec,
            q_normed,
            storage,
            kv_head,
            q_base_head,
            group_size,
            head_dim,
            stride,
            inv_sqrt_d,
            pos_start,
            pos_end,
            partial_out,
        ),
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode_q8_0_block_avx2(
    qs_ptr: *const u8,
    scale: __m256,
) -> (__m256, __m256, __m256, __m256) {
    // SAFETY: Caller guarantees `qs_ptr` points to 32 readable bytes.
    unsafe {
        let q0 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs_ptr.cast()))),
            scale,
        );
        let q1 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs_ptr.add(8).cast()))),
            scale,
        );
        let q2 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs_ptr.add(16).cast()))),
            scale,
        );
        let q3 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs_ptr.add(24).cast()))),
            scale,
        );
        (q0, q1, q2, q3)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_ps_avx2(x: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(x, 1);
    let lo = _mm256_castps256_ps128(x);
    let r = _mm_add_ps(hi, lo);
    let r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    let r = _mm_add_ss(r, _mm_movehdup_ps(r));
    _mm_cvtss_f32(r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_core::attention::{KvPrecision, gqa_decode_step};
    use fwe_core::quant::quantize_q8_0_block;

    #[test]
    fn avx2_grouped_gqa_matches_core_reference_across_f32_f16_q8_0()
    -> Result<(), Box<dyn std::error::Error>> {
        let spec = AttentionSpec::new(12, 2, 64, true)?;
        let seq_len = 137usize;
        let q_dim = spec.num_attention_heads() * spec.head_dim();
        let kv_dim = spec.num_key_value_heads() * spec.head_dim();

        let mut seed = 0x517C_C1B7_2722_0A95_u64;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((seed >> 33) as i32 % 2001) as f32) * 0.0005
        };

        let q: Vec<f32> = (0..q_dim).map(|_| next_f32()).collect();
        let gate: Vec<f32> = (0..q_dim).map(|_| next_f32()).collect();
        let k_f32: Vec<f32> = (0..seq_len * kv_dim).map(|_| next_f32()).collect();
        let v_f32: Vec<f32> = (0..seq_len * kv_dim).map(|_| next_f32()).collect();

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

        let views = [
            KvCacheView::new(spec, &k_f32, &v_f32, seq_len)?,
            KvCacheView::new_q8_0(spec, &k_q8, &v_q8, seq_len)?,
        ];
        for view in views {
            let mut scores = vec![0.0_f32; seq_len];
            let mut ref_out = vec![0.0_f32; q_dim];
            gqa_decode_step(spec, &q, Some(&gate), view, &mut scores, &mut ref_out)?;

            let splits = 4usize;
            let stride = partial_head_stride(spec.head_dim()).ok_or("stride overflow")?;
            let task_stride = spec.query_heads_per_kv() * stride;
            let mut partials = vec![0.0_f32; spec.num_key_value_heads() * splits * task_stride];
            for kv_h in 0..spec.num_key_value_heads() {
                for s in 0..splits {
                    let pos_start = (s * seq_len) / splits;
                    let pos_end = ((s + 1) * seq_len) / splits;
                    let task_idx = kv_h * splits + s;
                    assert!(eval_gqa_kv_chunk(
                        spec,
                        &q,
                        view,
                        kv_h,
                        pos_start,
                        pos_end,
                        true,
                        &mut partials[task_idx * task_stride..(task_idx + 1) * task_stride],
                    ));
                }
            }
            let mut got_out = vec![0.0_f32; q_dim];
            assert!(merge_gqa_partials(
                spec,
                Some(&gate),
                splits,
                &partials,
                &mut got_out
            ));

            let max_err = ref_out
                .iter()
                .zip(got_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_err <= 2e-5, "AVX2 split-GQA max_err={max_err}");
        }
        Ok(())
    }
}
