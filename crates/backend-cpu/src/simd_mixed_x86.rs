//! AVX2 + FMA decode-once K-column (`1..=MAX_BATCH_COLUMNS`) kernels for mixed GGML weight formats.
//!
//! Provides dedicated register-level AVX2+FMA kernels for the hot non-FFN formats
//! (`F32`, `Q8_0`, `IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`) plus an 8-wide AVX2+FMA tiled dot
//! accumulator for all remaining GGML block formats (`Q2_K`, `Q3_K`, `IQ3_XXS`, `IQ3_S`,
//! `IQ4_XS`). Every column `c` maintains an independent `__m256` accumulator (tiled in
//! 8-column micro-panels for `K > 8`) so `K=1..=32` yields bit-identical outputs per column.
//! `F16` and `BF16` rows keep the reference's sequential reduction order and go through
//! `crate::scalar_fma_x86` instead.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, __m256, _mm_add_ps, _mm_add_ss, _mm_and_si128, _mm_andnot_si128, _mm_cmpeq_epi8,
    _mm_cvtss_f32, _mm_loadl_epi64, _mm_loadu_si128, _mm_movehdup_ps, _mm_movehl_ps, _mm_or_si128,
    _mm_set1_epi8, _mm_setzero_si128, _mm_shuffle_epi8, _mm_slli_epi16, _mm_srli_epi16,
    _mm_srli_si128, _mm_sub_epi8, _mm256_castps256_ps128, _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps,
    _mm256_cvtepu8_epi32, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps,
    _mm256_set1_ps, _mm256_setzero_ps,
};

use fwe_core::ggml_quant::{QuantType, dot_row_k_columns};
#[cfg(target_arch = "x86_64")]
use fwe_core::ggml_quant::{dequantize_block, get_scale_min_k4};
use fwe_core::quant::QuantError;
#[cfg(target_arch = "x86_64")]
use fwe_core::quant::{KVALUES_IQ4NL, Q8_0_BLOCK_BYTES, QK_K, QK8_0, f16_to_f32};
use fwe_core::tensor::MAX_BATCH_COLUMNS;
#[cfg(target_arch = "x86_64")]
use fwe_core::tensor::MAX_DECODE_COLUMNS;

use crate::scalar_fma_x86::{HalfType, dot_half_rows_k_columns};
#[cfg(target_arch = "x86_64")]
use crate::simd_x86::has_avx2_fma;

#[cfg(target_arch = "x86_64")]
const _: () = assert!(MAX_DECODE_COLUMNS == 8);

/// Computes `K` (`1..=MAX_BATCH_COLUMNS`) column dot products against one GGML-encoded weight row,
/// using AVX2 + FMA decode-once kernels (tiled in `MAX_DECODE_COLUMNS` micro-panels while the
/// weight row remains hot in L1d cache) when available and enabled.
#[allow(clippy::too_many_arguments)]
pub fn dot_mixed_row_k_columns(
    qtype: QuantType,
    row_bytes: &[u8],
    in_dim: usize,
    k: usize,
    use_avx2: bool,
    activations: &[f32],
    out_cols: &mut [f32],
) -> Result<(), QuantError> {
    if k == 0 || k > MAX_BATCH_COLUMNS || out_cols.len() < k {
        return Err(QuantError::InvalidActivationLength {
            expected: k.clamp(1, MAX_BATCH_COLUMNS),
            actual: out_cols.len(),
        });
    }
    let expected_bytes = qtype.row_bytes(in_dim)?;
    if row_bytes.len() != expected_bytes {
        return Err(QuantError::InvalidBlockLength {
            expected: expected_bytes,
            actual: row_bytes.len(),
        });
    }
    let expected_acts = k
        .checked_mul(in_dim)
        .ok_or(QuantError::InvalidActivationLength {
            expected: usize::MAX,
            actual: activations.len(),
        })?;
    if activations.len() < expected_acts {
        return Err(QuantError::InvalidActivationLength {
            expected: expected_acts,
            actual: activations.len(),
        });
    }

    if let Some(half) = HalfType::from_quant(qtype) {
        return dot_half_rows_k_columns(
            half,
            row_bytes,
            in_dim,
            1,
            k,
            use_avx2,
            activations,
            out_cols,
            1,
        );
    }

    #[cfg(target_arch = "x86_64")]
    if use_avx2 && has_avx2_fma() {
        let mut act_ptrs = [core::ptr::null::<f32>(); MAX_DECODE_COLUMNS];
        let mut c0 = 0usize;
        while c0 < k {
            let tile_k = (k - c0).min(MAX_DECODE_COLUMNS);
            for (c, slot) in act_ptrs.iter_mut().enumerate().take(tile_k) {
                // SAFETY: `activations.len() >= k * in_dim` was verified above, so column
                // `c0 + c` admits `in_dim` readable floats.
                *slot = unsafe { activations.as_ptr().add((c0 + c) * in_dim) };
            }
            // SAFETY: runtime CPUID confirmed AVX2+FMA, and `row_bytes`, `act_ptrs`,
            // `out_cols`, `in_dim`, and `1 <= tile_k <= 8` were all validated above.
            unsafe {
                dot_mixed_row_avx2_dispatch(
                    qtype,
                    row_bytes,
                    in_dim,
                    tile_k,
                    &act_ptrs,
                    &mut out_cols[c0..c0 + tile_k],
                )?;
            }
            c0 += tile_k;
        }
        return Ok(());
    }

    let _ = use_avx2;
    dot_row_k_columns(qtype, row_bytes, in_dim, k, activations, out_cols)
}

/// Column-indirected variant of [`dot_mixed_row_k_columns`] for the expert-grouped MoE workers,
/// whose activation columns are scattered token columns addressed by a CSR expert group:
/// logical column `cs` reads the `in_dim` floats starting at `col_map[cs] * in_dim` and writes
/// `out_cols[cs]`.
///
/// Per-column accumulation order is identical to the `k = 1` path of
/// [`dot_mixed_row_k_columns`], so every column's dot product is bit-identical to evaluating
/// that column alone.
///
/// `col_map.len()` defines the column count `k` (`1..=MAX_BATCH_COLUMNS`).
pub fn dot_mixed_row_k_columns_mapped(
    qtype: QuantType,
    row_bytes: &[u8],
    in_dim: usize,
    col_map: &[u32],
    use_avx2: bool,
    activations: &[f32],
    out_cols: &mut [f32],
) -> Result<(), QuantError> {
    let k = col_map.len();
    if k == 0 || k > MAX_BATCH_COLUMNS || out_cols.len() < k {
        return Err(QuantError::InvalidActivationLength {
            expected: k.clamp(1, MAX_BATCH_COLUMNS),
            actual: out_cols.len(),
        });
    }
    let expected_bytes = qtype.row_bytes(in_dim)?;
    if row_bytes.len() != expected_bytes {
        return Err(QuantError::InvalidBlockLength {
            expected: expected_bytes,
            actual: row_bytes.len(),
        });
    }
    if col_map.iter().any(|&c| {
        (c as usize + 1)
            .checked_mul(in_dim)
            .is_none_or(|e| e > activations.len())
    }) {
        return Err(QuantError::InvalidActivationLength {
            expected: activations.len(),
            actual: col_map
                .iter()
                .copied()
                .max()
                .map_or(0, |c| (c as usize + 1) * in_dim),
        });
    }

    if let Some(half) = HalfType::from_quant(qtype) {
        // Sequential-order kernel: evaluate each mapped column alone, which reproduces the
        // multi-column accumulation order of `dot_half_rows_k_columns` per column.
        for (cs, &c) in col_map.iter().enumerate() {
            let off = c as usize * in_dim;
            dot_half_rows_k_columns(
                half,
                row_bytes,
                in_dim,
                1,
                1,
                use_avx2,
                &activations[off..off + in_dim],
                &mut out_cols[cs..cs + 1],
                1,
            )?;
        }
        return Ok(());
    }

    #[cfg(target_arch = "x86_64")]
    if use_avx2 && has_avx2_fma() {
        let mut act_ptrs = [core::ptr::null::<f32>(); MAX_DECODE_COLUMNS];
        let mut c0 = 0usize;
        while c0 < k {
            let tile_k = (k - c0).min(MAX_DECODE_COLUMNS);
            for (c, slot) in act_ptrs.iter_mut().enumerate().take(tile_k) {
                // SAFETY: `(col_map[c0 + c] + 1) * in_dim <= activations.len()` was verified
                // above, so the mapped column admits `in_dim` readable floats.
                *slot = unsafe { activations.as_ptr().add(col_map[c0 + c] as usize * in_dim) };
            }
            // SAFETY: runtime CPUID confirmed AVX2+FMA, and `row_bytes`, `act_ptrs`,
            // `out_cols`, `in_dim`, and `1 <= tile_k <= 8` were all validated above.
            unsafe {
                dot_mixed_row_avx2_dispatch(
                    qtype,
                    row_bytes,
                    in_dim,
                    tile_k,
                    &act_ptrs,
                    &mut out_cols[c0..c0 + tile_k],
                )?;
            }
            c0 += tile_k;
        }
        return Ok(());
    }

    let _ = use_avx2;
    for (cs, &c) in col_map.iter().enumerate() {
        let off = c as usize * in_dim;
        dot_row_k_columns(
            qtype,
            row_bytes,
            in_dim,
            1,
            &activations[off..off + in_dim],
            &mut out_cols[cs..cs + 1],
        )?;
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_mixed_row_avx2_dispatch(
    qtype: QuantType,
    row_bytes: &[u8],
    in_dim: usize,
    k: usize,
    act_ptrs: &[*const f32; MAX_DECODE_COLUMNS],
    out_cols: &mut [f32],
) -> Result<(), QuantError> {
    // SAFETY: Caller validated AVX2+FMA and all slice lengths for `1 <= k <= 8`.
    unsafe {
        match k {
            1 => dot_mixed_row_avx2_const::<1>(qtype, row_bytes, in_dim, act_ptrs, out_cols),
            2 => dot_mixed_row_avx2_const::<2>(qtype, row_bytes, in_dim, act_ptrs, out_cols),
            3 => dot_mixed_row_avx2_const::<3>(qtype, row_bytes, in_dim, act_ptrs, out_cols),
            4 => dot_mixed_row_avx2_const::<4>(qtype, row_bytes, in_dim, act_ptrs, out_cols),
            5 => dot_mixed_row_avx2_const::<5>(qtype, row_bytes, in_dim, act_ptrs, out_cols),
            6 => dot_mixed_row_avx2_const::<6>(qtype, row_bytes, in_dim, act_ptrs, out_cols),
            7 => dot_mixed_row_avx2_const::<7>(qtype, row_bytes, in_dim, act_ptrs, out_cols),
            8 => dot_mixed_row_avx2_const::<8>(qtype, row_bytes, in_dim, act_ptrs, out_cols),
            _ => Err(QuantError::InvalidActivationLength {
                expected: MAX_DECODE_COLUMNS,
                actual: k,
            }),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let hi64 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, hi64))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn fmadd_8_across_k<const K: usize>(
    w_vec: __m256,
    act_ptrs: &[*const f32],
    offset: usize,
    acc: &mut [__m256; K],
) {
    for c in 0..K {
        // SAFETY: Caller verified every column `c` in `act_ptrs` has at least `offset + 8` floats.
        let a_vec = unsafe { _mm256_loadu_ps(act_ptrs[c].add(offset)) };
        acc[c] = _mm256_fmadd_ps(w_vec, a_vec, acc[c]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_mixed_row_avx2_const<const K: usize>(
    qtype: QuantType,
    row_bytes: &[u8],
    in_dim: usize,
    act_ptrs: &[*const f32; MAX_DECODE_COLUMNS],
    out_cols: &mut [f32],
) -> Result<(), QuantError> {
    let mut acc = [_mm256_setzero_ps(); K];
    let mut scalar_tail = [0.0_f32; K];

    match qtype {
        QuantType::F32 => {
            let w_ptr = row_bytes.as_ptr();
            let vec_len = in_dim & !7;
            let mut idx = 0usize;
            while idx < vec_len {
                // SAFETY: `row_bytes.len() == in_dim * 4`, so `idx * 4 + 32 <= row_bytes.len()`;
                // `_mm256_loadu_ps` permits arbitrary byte alignment.
                let w_vec = unsafe { _mm256_loadu_ps(w_ptr.add(idx * 4).cast::<f32>()) };
                // SAFETY: `idx + 8 <= in_dim` for all columns in `act_ptrs`.
                unsafe {
                    fmadd_8_across_k(w_vec, act_ptrs, idx, &mut acc);
                }
                idx += 8;
            }
            while idx < in_dim {
                let b = idx * 4;
                let w = f32::from_le_bytes([
                    row_bytes[b],
                    row_bytes[b + 1],
                    row_bytes[b + 2],
                    row_bytes[b + 3],
                ]);
                for c in 0..K {
                    // SAFETY: `idx < in_dim` is within column `c`'s slice.
                    let a = unsafe { *act_ptrs[c].add(idx) };
                    scalar_tail[c] = w.mul_add(a, scalar_tail[c]);
                }
                idx += 1;
            }
        }
        QuantType::Q8_0 => {
            const BB: usize = Q8_0_BLOCK_BYTES;
            let n_blocks = in_dim / QK8_0;
            for b in 0..n_blocks {
                let blk = &row_bytes[b * BB..(b + 1) * BB];
                let d_vec = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                let qs_ptr = blk[2..BB].as_ptr();
                let base = b * QK8_0;
                for g in 0..4 {
                    // SAFETY: `g * 8 + 8 <= 32`, within `blk[2..BB]`.
                    let q8 = unsafe { _mm_loadl_epi64(qs_ptr.add(g * 8).cast::<__m128i>()) };
                    let q_f32 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
                    let w_vec = _mm256_mul_ps(q_f32, d_vec);
                    // SAFETY: `base + g * 8 + 8 <= in_dim`.
                    unsafe {
                        fmadd_8_across_k(w_vec, act_ptrs, base + g * 8, &mut acc);
                    }
                }
            }
        }
        QuantType::Iq4Nl => {
            const BB: usize = QuantType::Iq4Nl.block_bytes();
            // SAFETY: `KVALUES_IQ4NL` is `[i8; 16]` (16 bytes), valid for unaligned 128-bit load.
            let lut = unsafe { _mm_loadu_si128(KVALUES_IQ4NL.as_ptr().cast::<__m128i>()) };
            let m4b = _mm_set1_epi8(0x0f);
            let n_blocks = in_dim / QK8_0;
            for b in 0..n_blocks {
                let blk = &row_bytes[b * BB..(b + 1) * BB];
                let d_vec = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                // SAFETY: `blk[2..BB]` has exactly 16 bytes.
                let packed = unsafe { _mm_loadu_si128(blk[2..BB].as_ptr().cast::<__m128i>()) };
                let lo_idx = _mm_and_si128(packed, m4b);
                let hi_idx = _mm_and_si128(_mm_srli_epi16::<4>(packed), m4b);
                let lo_vals = _mm_shuffle_epi8(lut, lo_idx);
                let hi_vals = _mm_shuffle_epi8(lut, hi_idx);
                let base = b * QK8_0;

                let w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_vals)), d_vec);
                let w1 = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo_vals))),
                    d_vec,
                );
                let w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_vals)), d_vec);
                let w3 = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi_vals))),
                    d_vec,
                );
                // SAFETY: `base + 32 <= in_dim`.
                unsafe {
                    fmadd_8_across_k(w0, act_ptrs, base, &mut acc);
                    fmadd_8_across_k(w1, act_ptrs, base + 8, &mut acc);
                    fmadd_8_across_k(w2, act_ptrs, base + 16, &mut acc);
                    fmadd_8_across_k(w3, act_ptrs, base + 24, &mut acc);
                }
            }
        }
        QuantType::Q4K => {
            const BB: usize = QuantType::Q4K.block_bytes();
            let m4b = _mm_set1_epi8(0x0f);
            let n_blocks = in_dim / QK_K;
            for b in 0..n_blocks {
                let blk = &row_bytes[b * BB..(b + 1) * BB];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qs = &blk[16..BB];

                let mut is = 0usize;
                let mut base = b * QK_K;
                for chunk in 0..4 {
                    let q_ptr = qs[chunk * 32..(chunk + 1) * 32].as_ptr();
                    let (sc1, m1_q) = get_scale_min_k4(is, scales);
                    let d1_vec = _mm256_set1_ps(d * f32::from(sc1));
                    let neg_m1 = _mm256_set1_ps(-(dmin * f32::from(m1_q)));
                    let (sc2, m2_q) = get_scale_min_k4(is + 1, scales);
                    let d2_vec = _mm256_set1_ps(d * f32::from(sc2));
                    let neg_m2 = _mm256_set1_ps(-(dmin * f32::from(m2_q)));

                    for g in 0..4 {
                        // SAFETY: `g * 8 + 8 <= 32`, within the 32-byte `q` chunk.
                        let qb = unsafe { _mm_loadl_epi64(q_ptr.add(g * 8).cast::<__m128i>()) };
                        let lo = _mm_and_si128(qb, m4b);
                        let hi = _mm_and_si128(_mm_srli_epi16::<4>(qb), m4b);
                        let w_lo = _mm256_fmadd_ps(
                            d1_vec,
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)),
                            neg_m1,
                        );
                        let w_hi = _mm256_fmadd_ps(
                            d2_vec,
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)),
                            neg_m2,
                        );
                        // SAFETY: `base + 64 <= in_dim`.
                        unsafe {
                            fmadd_8_across_k(w_lo, act_ptrs, base + g * 8, &mut acc);
                            fmadd_8_across_k(w_hi, act_ptrs, base + 32 + g * 8, &mut acc);
                        }
                    }
                    is += 2;
                    base += 64;
                }
            }
        }
        QuantType::Q5K => {
            const BB: usize = QuantType::Q5K.block_bytes();
            let m4b = _mm_set1_epi8(0x0f);
            let zero = _mm_setzero_si128();
            let bit16 = _mm_set1_epi8(16);
            let n_blocks = in_dim / QK_K;
            for b in 0..n_blocks {
                let blk = &row_bytes[b * BB..(b + 1) * BB];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qh_ptr = blk[16..48].as_ptr();
                let qs = &blk[48..BB];

                let mut is = 0usize;
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                let mut base = b * QK_K;
                for chunk in 0..4 {
                    let ql_ptr = qs[chunk * 32..(chunk + 1) * 32].as_ptr();
                    let (sc1, m1_q) = get_scale_min_k4(is, scales);
                    let d1_vec = _mm256_set1_ps(d * f32::from(sc1));
                    let neg_m1 = _mm256_set1_ps(-(dmin * f32::from(m1_q)));
                    let (sc2, m2_q) = get_scale_min_k4(is + 1, scales);
                    let d2_vec = _mm256_set1_ps(d * f32::from(sc2));
                    let neg_m2 = _mm256_set1_ps(-(dmin * f32::from(m2_q)));
                    let mask_u1 = _mm_set1_epi8(u1 as i8);
                    let mask_u2 = _mm_set1_epi8(u2 as i8);

                    for g in 0..4 {
                        // SAFETY: `g * 8 + 8 <= 32`, within both `ql` and `qh`.
                        let ql8 = unsafe { _mm_loadl_epi64(ql_ptr.add(g * 8).cast::<__m128i>()) };
                        let qh8 = unsafe { _mm_loadl_epi64(qh_ptr.add(g * 8).cast::<__m128i>()) };

                        let lo4 = _mm_and_si128(ql8, m4b);
                        let hi4 = _mm_and_si128(_mm_srli_epi16::<4>(ql8), m4b);

                        let h1_zero = _mm_cmpeq_epi8(_mm_and_si128(qh8, mask_u1), zero);
                        let h2_zero = _mm_cmpeq_epi8(_mm_and_si128(qh8, mask_u2), zero);
                        let lo5 = _mm_or_si128(lo4, _mm_andnot_si128(h1_zero, bit16));
                        let hi5 = _mm_or_si128(hi4, _mm_andnot_si128(h2_zero, bit16));

                        let w_lo = _mm256_fmadd_ps(
                            d1_vec,
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo5)),
                            neg_m1,
                        );
                        let w_hi = _mm256_fmadd_ps(
                            d2_vec,
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi5)),
                            neg_m2,
                        );
                        // SAFETY: `base + 64 <= in_dim`.
                        unsafe {
                            fmadd_8_across_k(w_lo, act_ptrs, base + g * 8, &mut acc);
                            fmadd_8_across_k(w_hi, act_ptrs, base + 32 + g * 8, &mut acc);
                        }
                    }
                    is += 2;
                    u1 = u1.wrapping_shl(2);
                    u2 = u2.wrapping_shl(2);
                    base += 64;
                }
            }
        }
        QuantType::Q6K => {
            const BB: usize = QuantType::Q6K.block_bytes();
            let m4b = _mm_set1_epi8(0x0f);
            let m2b = _mm_set1_epi8(0x03);
            let bias32 = _mm_set1_epi8(32);
            let n_blocks = in_dim / QK_K;
            for b in 0..n_blocks {
                let blk = &row_bytes[b * BB..(b + 1) * BB];
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));

                for half in 0..2 {
                    let ql = &ql_all[half * 64..(half + 1) * 64];
                    let qh = &qh_all[half * 32..(half + 1) * 32];
                    let sc = &sc_all[half * 8..(half + 1) * 8];
                    let half_base = b * QK_K + half * 128;

                    for g in 0..4 {
                        let l = g * 8;
                        let is = l / 16;
                        let s0 = _mm256_set1_ps(d * f32::from(sc[is] as i8));
                        let s2 = _mm256_set1_ps(d * f32::from(sc[is + 2] as i8));
                        let s4 = _mm256_set1_ps(d * f32::from(sc[is + 4] as i8));
                        let s6 = _mm256_set1_ps(d * f32::from(sc[is + 6] as i8));

                        // SAFETY: `l + 8 <= 32`, so `ql[l..l+8]`, `ql[l+32..l+40]`, `qh[l..l+8]` are in bounds.
                        let ql_lo =
                            unsafe { _mm_loadl_epi64(ql.as_ptr().add(l).cast::<__m128i>()) };
                        let ql_hi =
                            unsafe { _mm_loadl_epi64(ql.as_ptr().add(l + 32).cast::<__m128i>()) };
                        let qh8 = unsafe { _mm_loadl_epi64(qh.as_ptr().add(l).cast::<__m128i>()) };

                        let h1 = _mm_slli_epi16::<4>(_mm_and_si128(qh8, m2b));
                        let h2 = _mm_slli_epi16::<4>(_mm_and_si128(_mm_srli_epi16::<2>(qh8), m2b));
                        let h3 = _mm_slli_epi16::<4>(_mm_and_si128(_mm_srli_epi16::<4>(qh8), m2b));
                        let h4 = _mm_slli_epi16::<4>(_mm_and_si128(_mm_srli_epi16::<6>(qh8), m2b));

                        let q1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql_lo, m4b), h1), bias32);
                        let q2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql_hi, m4b), h2), bias32);
                        let q3 = _mm_sub_epi8(
                            _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(ql_lo), m4b), h3),
                            bias32,
                        );
                        let q4 = _mm_sub_epi8(
                            _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(ql_hi), m4b), h4),
                            bias32,
                        );

                        let w1 = _mm256_mul_ps(s0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)));
                        let w2 = _mm256_mul_ps(s2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2)));
                        let w3 = _mm256_mul_ps(s4, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3)));
                        let w4 = _mm256_mul_ps(s6, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q4)));

                        // SAFETY: `half_base + 96 + l + 8 <= in_dim`.
                        unsafe {
                            fmadd_8_across_k(w1, act_ptrs, half_base + l, &mut acc);
                            fmadd_8_across_k(w2, act_ptrs, half_base + 32 + l, &mut acc);
                            fmadd_8_across_k(w3, act_ptrs, half_base + 64 + l, &mut acc);
                            fmadd_8_across_k(w4, act_ptrs, half_base + 96 + l, &mut acc);
                        }
                    }
                }
            }
        }
        QuantType::F16 | QuantType::Bf16 => {
            // Sequential-order kernel; both public entries route half types to
            // `dot_half_rows_k_columns` before dispatching here, so this arm only keeps the
            // kernel total. Every column pointer admits `in_dim` readable floats (verified by
            // the caller), so the per-column `k = 1` calls reproduce the reference order.
            for c in 0..K {
                // SAFETY: caller validation guarantees `in_dim` readable floats at `act_ptrs[c]`.
                let acts = unsafe { core::slice::from_raw_parts(act_ptrs[c], in_dim) };
                dot_row_k_columns(qtype, row_bytes, in_dim, 1, acts, &mut out_cols[c..c + 1])?;
            }
            return Ok(());
        }
        QuantType::Q2K
        | QuantType::Q3K
        | QuantType::Iq2Xs
        | QuantType::Iq3Xxs
        | QuantType::Iq3S
        | QuantType::Iq4Xs => {
            let be = qtype.block_elements();
            let bb = qtype.block_bytes();
            let mut tile = [0.0_f32; QK_K];
            for (b_idx, blk) in row_bytes.chunks_exact(bb).enumerate() {
                dequantize_block(qtype, blk, &mut tile[..be])?;
                let base = b_idx * be;
                let mut i = 0usize;
                while i + 8 <= be {
                    // SAFETY: `i + 8 <= be <= QK_K`, within `tile`.
                    let w_vec = unsafe { _mm256_loadu_ps(tile.as_ptr().add(i)) };
                    // SAFETY: `base + i + 8 <= in_dim`.
                    unsafe {
                        fmadd_8_across_k(w_vec, act_ptrs, base + i, &mut acc);
                    }
                    i += 8;
                }
            }
        }
    }

    let mut results = [0.0_f32; K];
    for c in 0..K {
        // SAFETY: AVX2 is enabled for this function.
        let v = unsafe { hsum256_ps(acc[c]) } + scalar_tail[c];
        if !v.is_finite() {
            return Err(QuantError::NonFiniteInput);
        }
        results[c] = v;
    }
    out_cols[..K].copy_from_slice(&results);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_core::ggml_quant::dequantize_row;
    use fwe_core::tensor::MAX_DECODE_COLUMNS;

    const ALL_QUANTS: [QuantType; 14] = [
        QuantType::F32,
        QuantType::F16,
        QuantType::Bf16,
        QuantType::Q8_0,
        QuantType::Q2K,
        QuantType::Q3K,
        QuantType::Q4K,
        QuantType::Q5K,
        QuantType::Q6K,
        QuantType::Iq2Xs,
        QuantType::Iq3Xxs,
        QuantType::Iq4Nl,
        QuantType::Iq3S,
        QuantType::Iq4Xs,
    ];

    fn make_test_row(
        qtype: QuantType,
        in_dim: usize,
        scale_f16: u16,
    ) -> Result<Vec<u8>, QuantError> {
        let row_bytes = qtype.row_bytes(in_dim)?;
        let mut raw = vec![0u8; row_bytes];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37).wrapping_add(13)) & 0xff) as u8;
        }
        match qtype {
            QuantType::F32 => {
                for (i, chunk) in raw.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    *chunk = ((((i as f32) * 0.07).sin()) * 0.4).to_le_bytes();
                }
            }
            QuantType::F16 => {
                for (i, chunk) in raw.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let s = if i % 3 == 0 { scale_f16 } else { 0x3800 };
                    *chunk = s.to_le_bytes();
                }
            }
            QuantType::Bf16 => {
                for (i, chunk) in raw.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let bits: u16 = if i % 2 == 0 { 0x3f00 } else { 0xbe80 };
                    *chunk = bits.to_le_bytes();
                }
            }
            QuantType::Q8_0
            | QuantType::Iq4Nl
            | QuantType::Iq2Xs
            | QuantType::Iq3Xxs
            | QuantType::Iq3S
            | QuantType::Iq4Xs => {
                for blk in raw.chunks_exact_mut(qtype.block_bytes()) {
                    blk[0..2].copy_from_slice(&scale_f16.to_le_bytes());
                }
            }
            QuantType::Q2K => {
                for blk in raw.chunks_exact_mut(qtype.block_bytes()) {
                    blk[80..82].copy_from_slice(&scale_f16.to_le_bytes());
                    blk[82..84].copy_from_slice(&0x2800u16.to_le_bytes());
                }
            }
            QuantType::Q3K => {
                for blk in raw.chunks_exact_mut(qtype.block_bytes()) {
                    blk[108..110].copy_from_slice(&scale_f16.to_le_bytes());
                }
            }
            QuantType::Q4K | QuantType::Q5K => {
                for blk in raw.chunks_exact_mut(qtype.block_bytes()) {
                    blk[0..2].copy_from_slice(&scale_f16.to_le_bytes());
                    blk[2..4].copy_from_slice(&0x2c00u16.to_le_bytes());
                }
            }
            QuantType::Q6K => {
                for blk in raw.chunks_exact_mut(qtype.block_bytes()) {
                    blk[208..210].copy_from_slice(&scale_f16.to_le_bytes());
                }
            }
        }
        Ok(raw)
    }

    #[test]
    fn avx2_mixed_kernels_match_reference_and_are_k_invariant()
    -> Result<(), Box<dyn std::error::Error>> {
        let in_dim = 512usize;
        let mut acts = vec![0.0_f32; MAX_DECODE_COLUMNS * in_dim];
        for c in 0..MAX_DECODE_COLUMNS {
            for i in 0..in_dim {
                acts[c * in_dim + i] = (((i as f32) * 0.03 + (c as f32) * 0.7).cos()) * 0.6;
            }
        }

        // Test normal positive, negative, subnormal, and zero f16 scales.
        for scale_f16 in [0x3800u16, 0xbc00, 0x0040, 0x0000] {
            for qtype in ALL_QUANTS {
                let raw = make_test_row(qtype, in_dim, scale_f16)?;
                let mut dense = vec![0.0_f32; in_dim];
                dequantize_row(qtype, &raw, &mut dense)?;

                // Reference K=1 per column for bit-exact K-invariance check.
                let mut k1_bits = [0u32; MAX_DECODE_COLUMNS];
                for c in 0..MAX_DECODE_COLUMNS {
                    let mut out1 = [0.0_f32; 1];
                    dot_mixed_row_k_columns(
                        qtype,
                        &raw,
                        in_dim,
                        1,
                        true,
                        &acts[c * in_dim..(c + 1) * in_dim],
                        &mut out1,
                    )?;
                    k1_bits[c] = out1[0].to_bits();
                }

                for k in [1usize, 2, 3, MAX_DECODE_COLUMNS] {
                    let mut got = [0.0_f32; MAX_DECODE_COLUMNS];
                    let mut expected = [0.0_f32; MAX_DECODE_COLUMNS];
                    dot_mixed_row_k_columns(
                        qtype,
                        &raw,
                        in_dim,
                        k,
                        true,
                        &acts[..k * in_dim],
                        &mut got,
                    )?;
                    dot_row_k_columns(qtype, &raw, in_dim, k, &acts[..k * in_dim], &mut expected)?;

                    for c in 0..k {
                        // K-column invariance: col c at batch K must match K=1 bit-for-bit.
                        assert_eq!(
                            got[c].to_bits(),
                            k1_bits[c],
                            "{qtype:?} scale=0x{scale_f16:04x} K={k} col={c} broke K-invariance"
                        );
                        let l1: f32 = dense
                            .iter()
                            .zip(&acts[c * in_dim..(c + 1) * in_dim])
                            .map(|(&w, &a)| (w * a).abs())
                            .sum();
                        let norm_err = (got[c] - expected[c]).abs() / l1.max(1.0);
                        assert!(
                            norm_err < 1e-5,
                            "{qtype:?} scale=0x{scale_f16:04x} K={k} col={c}: got={} expected={} norm_err={norm_err:.3e}",
                            got[c],
                            expected[c]
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn f32_avx2_handles_non_multiple_of_8_tail() -> Result<(), Box<dyn std::error::Error>> {
        let in_dim = 19usize;
        let raw = make_test_row(QuantType::F32, in_dim, 0x3800)?;
        let acts: Vec<f32> = (0..3 * in_dim).map(|i| (i as f32) * 0.05 - 1.2).collect();
        let mut got = [0.0_f32; 3];
        let mut expected = [0.0_f32; 3];
        dot_mixed_row_k_columns(QuantType::F32, &raw, in_dim, 3, true, &acts, &mut got)?;
        dot_row_k_columns(QuantType::F32, &raw, in_dim, 3, &acts, &mut expected)?;
        for c in 0..3 {
            assert!((got[c] - expected[c]).abs() < 1e-5);
        }
        Ok(())
    }

    /// Mapped mixed columns are bit-identical to the standalone `k = 1` evaluation of the
    /// activation column each map entry names (the expert-grouped MoE contract).
    #[test]
    fn mapped_mixed_columns_match_k1_reference_bit_for_bit()
    -> Result<(), Box<dyn std::error::Error>> {
        let in_dim = 256usize;
        let n_acts = 12usize;
        let acts: Vec<f32> = (0..n_acts * in_dim)
            .map(|i| ((i as f32) * 0.03 + (i / in_dim) as f32 * 0.7).cos() * 0.6)
            .collect();

        // Two representative kernel families: a dedicated AVX2 format and the dequantize
        // fallback, plus the half-type sequential route.
        for qtype in [
            QuantType::Q8_0,
            QuantType::Q4K,
            QuantType::Iq4Nl,
            QuantType::F16,
            QuantType::Bf16,
        ] {
            let raw = make_test_row(qtype, in_dim, 0x3800)?;
            // Identity and reversed maps, tiled and untiled column counts.
            for k in [1usize, 3, 8, 9, MAX_BATCH_COLUMNS] {
                if k > n_acts {
                    continue;
                }
                for map_kind in 0..2 {
                    let col_map: Vec<u32> = if map_kind == 0 {
                        (0..k as u32).collect()
                    } else {
                        (0..k as u32).map(|c| (n_acts as u32 - 1) - c).collect()
                    };
                    let mut got = vec![0.0_f32; k];
                    for use_avx2 in [false, true] {
                        dot_mixed_row_k_columns_mapped(
                            qtype, &raw, in_dim, &col_map, use_avx2, &acts, &mut got,
                        )?;
                        for (cs, &src) in col_map.iter().enumerate() {
                            let mut single = [0.0_f32; 1];
                            dot_mixed_row_k_columns(
                                qtype,
                                &raw,
                                in_dim,
                                1,
                                use_avx2,
                                &acts[src as usize * in_dim..(src as usize + 1) * in_dim],
                                &mut single,
                            )?;
                            assert_eq!(
                                got[cs].to_bits(),
                                single[0].to_bits(),
                                "{qtype:?} mapped mismatch (avx2={use_avx2}) at k={k}, map_kind={map_kind}, col={cs}"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
