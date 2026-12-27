//! Bit-exact x86_64 AVX2 + FMA decode-once K-column IQ4_XS x Q8_K kernels.
//!
//! Decodes each 136-byte `Iq4XsBlock` once into YMM registers and multiplies it across
//! all `K` (`1..=MAX_BATCH_COLUMNS`, tiled in 8-column micro-panels for `K > 8`) activation
//! columns before advancing, reproducing `fwe_core::quant::vec_dot_iq4_xs_q8_k` bit-for-bit.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, __m256, __m256i, _MM_HINT_T0, _mm_add_ps, _mm_add_ss, _mm_and_si128, _mm_cvtss_f32,
    _mm_loadu_si128, _mm_movehdup_ps, _mm_movehl_ps, _mm_prefetch, _mm_set1_epi8, _mm_shuffle_epi8,
    _mm_srli_epi16, _mm256_add_epi32, _mm256_castps256_ps128, _mm256_cvtepi32_ps,
    _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_si256, _mm256_madd_epi16,
    _mm256_maddubs_epi16, _mm256_set_m128i, _mm256_set1_epi16, _mm256_set1_ps, _mm256_setzero_ps,
    _mm256_setzero_si256, _mm256_sign_epi8,
};

use fwe_core::quant::{Iq4XsBlock, Q8KBlock, vec_dot_iq4_xs_q8_k};
#[cfg(target_arch = "x86_64")]
use fwe_core::quant::{KVALUES_IQ4NL, SUB_BLOCKS_PER_SUPER};
use fwe_core::tensor::MAX_BATCH_COLUMNS;
#[cfg(target_arch = "x86_64")]
use fwe_core::tensor::MAX_DECODE_COLUMNS;

#[cfg(target_arch = "x86_64")]
const _: () = {
    assert!(MAX_DECODE_COLUMNS == 8 && MAX_BATCH_COLUMNS == 32);
    assert!(core::mem::size_of::<Iq4XsBlock>() >= 128);
};

/// Returns true if the running CPU supports the AVX2 + FMA decode-once kernel.
#[must_use]
pub fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Raw `*mut f32` wrapper shared across `RowWorkerPool` closures whose callers partition indices
/// into pairwise-disjoint sub-slices before dispatch.
#[cfg(target_arch = "x86_64")]
pub(crate) struct DisjointMutF32Ptr(pub(crate) *mut f32);

// SAFETY: Callers verify that every worker task touches strictly disjoint, in-bounds element
// ranges and joins all workers before accessing the backing slice again.
#[cfg(target_arch = "x86_64")]
unsafe impl Sync for DisjointMutF32Ptr {}

/// Checks that every element in `slice` is finite under AVX2 + FMA codegen.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) fn all_finite_avx2(slice: &[f32]) -> bool {
    slice.iter().all(|v| v.is_finite())
}

/// Evaluates rows `[row_start..row_end)` of an IQ4_XS matrix (`total_rows`, `sb_per_row`) against
/// `k` (`1..=MAX_BATCH_COLUMNS`) Q8_K activation columns, writing column-major outputs into
/// `output[col * total_rows + row]`.
///
/// Uses AVX2 + FMA decode-once kernels on capable x86_64 hosts and falls back to the
/// bit-identical portable `fwe-core` kernel otherwise.
#[allow(clippy::too_many_arguments)]
pub fn eval_rows_k_col(
    weight_blocks: &[Iq4XsBlock],
    activation_blocks: &[Q8KBlock],
    sb_per_row: usize,
    row_start: usize,
    row_end: usize,
    total_rows: usize,
    k: usize,
    use_avx2: bool,
    output: &mut [f32],
) {
    if row_start >= row_end
        || row_end > total_rows
        || sb_per_row == 0
        || k == 0
        || k > MAX_BATCH_COLUMNS
    {
        return;
    }
    let Some(req_weights) = row_end.checked_mul(sb_per_row) else {
        return;
    };
    let Some(req_acts) = k.checked_mul(sb_per_row) else {
        return;
    };
    let Some(req_out) = k.checked_mul(total_rows) else {
        return;
    };
    if weight_blocks.len() < req_weights
        || activation_blocks.len() < req_acts
        || output.len() < req_out
    {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if use_avx2 && has_avx2_fma() {
        // SAFETY: runtime feature detection confirmed both AVX2 and FMA are enabled,
        // and all slice lengths and row/column bounds were explicitly verified above.
        unsafe {
            eval_rows_avx2_dispatch(
                weight_blocks,
                activation_blocks,
                None,
                sb_per_row,
                row_start,
                row_end,
                total_rows,
                k,
                output,
            );
        }
        return;
    }

    let _ = use_avx2;
    eval_rows_scalar(
        weight_blocks,
        activation_blocks,
        None,
        sb_per_row,
        row_start,
        row_end,
        total_rows,
        k,
        output,
    );
}

/// Column-indirected variant of [`eval_rows_k_col`] for the expert-grouped MoE workers, whose
/// activation columns are scattered token columns addressed by a CSR expert group: logical
/// column `cs` reads the Q8_K activation blocks starting at `col_map[cs]` (`col_map[cs] *
/// sb_per_row`, an absolute index into `activation_blocks`) and writes
/// `output[cs * total_rows + row]`.
///
/// Per-column accumulation order is identical to the `k = 1` path of [`eval_rows_k_col`], so
/// every column's dot product is bit-identical to evaluating that column alone.
#[allow(clippy::too_many_arguments)]
pub fn eval_rows_k_col_mapped(
    weight_blocks: &[Iq4XsBlock],
    activation_blocks: &[Q8KBlock],
    col_map: &[u32],
    sb_per_row: usize,
    row_start: usize,
    row_end: usize,
    total_rows: usize,
    k: usize,
    use_avx2: bool,
    output: &mut [f32],
) {
    if row_start >= row_end
        || row_end > total_rows
        || sb_per_row == 0
        || k == 0
        || k > MAX_BATCH_COLUMNS
        || col_map.len() != k
        || col_map.iter().any(|&c| {
            (c as usize + 1)
                .checked_mul(sb_per_row)
                .is_none_or(|e| e > activation_blocks.len())
        })
    {
        return;
    }
    let Some(req_weights) = row_end.checked_mul(sb_per_row) else {
        return;
    };
    let Some(req_out) = k.checked_mul(total_rows) else {
        return;
    };
    if weight_blocks.len() < req_weights || output.len() < req_out {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if use_avx2 && has_avx2_fma() {
        // SAFETY: runtime feature detection confirmed both AVX2 and FMA are enabled, and all
        // slice lengths, row bounds, and mapped column bounds were verified above.
        unsafe {
            eval_rows_avx2_dispatch(
                weight_blocks,
                activation_blocks,
                Some(col_map),
                sb_per_row,
                row_start,
                row_end,
                total_rows,
                k,
                output,
            );
        }
        return;
    }

    let _ = use_avx2;
    eval_rows_scalar(
        weight_blocks,
        activation_blocks,
        Some(col_map),
        sb_per_row,
        row_start,
        row_end,
        total_rows,
        k,
        output,
    );
}

#[allow(clippy::too_many_arguments)]
fn eval_rows_scalar(
    weight_blocks: &[Iq4XsBlock],
    activation_blocks: &[Q8KBlock],
    col_map: Option<&[u32]>,
    sb_per_row: usize,
    row_start: usize,
    row_end: usize,
    total_rows: usize,
    k: usize,
    output: &mut [f32],
) {
    for local_row in row_start..row_end {
        let w_row = &weight_blocks[local_row * sb_per_row..(local_row + 1) * sb_per_row];
        for col in 0..k {
            let acol = match col_map {
                Some(m) => m[col] as usize,
                None => col,
            };
            let a_col = &activation_blocks[acol * sb_per_row..(acol + 1) * sb_per_row];
            if let Ok(dot) = vec_dot_iq4_xs_q8_k(w_row, a_col) {
                output[col * total_rows + local_row] = dot;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_rows_avx2_dispatch(
    weight_blocks: &[Iq4XsBlock],
    activation_blocks: &[Q8KBlock],
    col_map: Option<&[u32]>,
    sb_per_row: usize,
    row_start: usize,
    row_end: usize,
    total_rows: usize,
    k: usize,
    output: &mut [f32],
) {
    // SAFETY: `eval_rows_k_col`/`eval_rows_k_col_mapped` validated AVX2+FMA and all slice
    // lengths and bounds (`1 <= k <= MAX_BATCH_COLUMNS`).
    unsafe {
        match k {
            1 => eval_rows_avx2_const::<1>(
                weight_blocks,
                activation_blocks,
                col_map,
                sb_per_row,
                row_start,
                row_end,
                total_rows,
                output,
            ),
            2 => eval_rows_avx2_const::<2>(
                weight_blocks,
                activation_blocks,
                col_map,
                sb_per_row,
                row_start,
                row_end,
                total_rows,
                output,
            ),
            3 => eval_rows_avx2_const::<3>(
                weight_blocks,
                activation_blocks,
                col_map,
                sb_per_row,
                row_start,
                row_end,
                total_rows,
                output,
            ),
            4 => eval_rows_avx2_const::<4>(
                weight_blocks,
                activation_blocks,
                col_map,
                sb_per_row,
                row_start,
                row_end,
                total_rows,
                output,
            ),
            5 => eval_rows_avx2_const::<5>(
                weight_blocks,
                activation_blocks,
                col_map,
                sb_per_row,
                row_start,
                row_end,
                total_rows,
                output,
            ),
            6 => eval_rows_avx2_const::<6>(
                weight_blocks,
                activation_blocks,
                col_map,
                sb_per_row,
                row_start,
                row_end,
                total_rows,
                output,
            ),
            7 => eval_rows_avx2_const::<7>(
                weight_blocks,
                activation_blocks,
                col_map,
                sb_per_row,
                row_start,
                row_end,
                total_rows,
                output,
            ),
            8 => eval_rows_avx2_const::<8>(
                weight_blocks,
                activation_blocks,
                col_map,
                sb_per_row,
                row_start,
                row_end,
                total_rows,
                output,
            ),
            9..=MAX_BATCH_COLUMNS => eval_rows_avx2_batched(
                weight_blocks,
                activation_blocks,
                col_map,
                sb_per_row,
                row_start,
                row_end,
                total_rows,
                k,
                output,
            ),
            _ => eval_rows_scalar(
                weight_blocks,
                activation_blocks,
                col_map,
                sb_per_row,
                row_start,
                row_end,
                total_rows,
                k,
                output,
            ),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_rows_avx2_const<const K: usize>(
    weight_blocks: &[Iq4XsBlock],
    activation_blocks: &[Q8KBlock],
    col_map: Option<&[u32]>,
    sb_per_row: usize,
    row_start: usize,
    row_end: usize,
    total_rows: usize,
    output: &mut [f32],
) {
    // SAFETY: `KVALUES_IQ4NL` is `[i8; 16]` (16 bytes), valid for an unaligned 128-bit load.
    let values128 = unsafe { _mm_loadu_si128(KVALUES_IQ4NL.as_ptr().cast::<__m128i>()) };
    let m4b = _mm_set1_epi8(0x0f);

    for local_row in row_start..row_end {
        let w_row = &weight_blocks[local_row * sb_per_row..(local_row + 1) * sb_per_row];
        if local_row + 1 < row_end {
            // SAFETY: `local_row + 1 < row_end <= total_rows`, and prefetch is a non-faulting hint.
            unsafe {
                let next_ptr = weight_blocks
                    .as_ptr()
                    .add((local_row + 1) * sb_per_row)
                    .cast::<i8>();
                _mm_prefetch::<_MM_HINT_T0>(next_ptr);
                _mm_prefetch::<_MM_HINT_T0>(next_ptr.add(64));
            }
        }
        let mut accum = [_mm256_setzero_ps(); K];
        // Resolved once per row: the activation block index each logical column reads.
        let acols: [usize; K] = match col_map {
            Some(m) => core::array::from_fn(|col| m[col] as usize),
            None => core::array::from_fn(|col| col),
        };

        for (ibl, w_blk) in w_row.iter().enumerate() {
            if ibl + 2 < sb_per_row {
                // SAFETY: `ibl + 2 < sb_per_row == w_row.len()`, prefetch is non-faulting.
                unsafe {
                    let pf_ptr = w_row.as_ptr().add(ibl + 2).cast::<i8>();
                    _mm_prefetch::<_MM_HINT_T0>(pf_ptr);
                    _mm_prefetch::<_MM_HINT_T0>(pf_ptr.add(64));
                }
            }
            let qs = w_blk.qs();
            let scales_l = w_blk.scales_l();
            let mut sh = w_blk.scales_h();
            let d_w = w_blk.d();

            let mut sumi = [_mm256_setzero_si256(); K];

            for ib in 0..SUB_BLOCKS_PER_SUPER {
                // Decode 32 IQ4_XS weights ONCE from 16 packed bytes into a 256-bit YMM vector.
                // SAFETY: `ib * 16 + 16 <= 128 == qs.len()`.
                let q4bits = unsafe { _mm_loadu_si128(qs.as_ptr().add(ib * 16).cast::<__m128i>()) };
                let lo_idx = _mm_and_si128(q4bits, m4b);
                let hi_idx = _mm_and_si128(_mm_srli_epi16(q4bits, 4), m4b);
                let lo_val = _mm_shuffle_epi8(values128, lo_idx);
                let hi_val = _mm_shuffle_epi8(values128, hi_idx);
                let q4b = _mm256_set_m128i(hi_val, lo_val);

                // Extract 6-bit signed sub-block scale `ls - 32` once for all K columns.
                let low = if ib & 1 == 0 {
                    scales_l[ib >> 1] & 0x0f
                } else {
                    scales_l[ib >> 1] >> 4
                };
                let high = (sh & 0x03) as u8;
                sh >>= 2;
                let ls = i16::from(low | (high << 4)) - 32;
                let ls_vec = _mm256_set1_epi16(ls);

                // Sign-magnitude split on `q4b` is invariant across columns; precompute |q4b|.
                let ax = _mm256_sign_epi8(q4b, q4b);

                for col in 0..K {
                    let acol = acols[col];
                    let a_blk = &activation_blocks[acol * sb_per_row + ibl];
                    // SAFETY: `ib * 32 + 32 <= 256 == a_blk.qs().len()`.
                    let q8b = unsafe {
                        _mm256_loadu_si256(a_blk.qs().as_ptr().add(ib * 32).cast::<__m256i>())
                    };
                    let sy = _mm256_sign_epi8(q8b, q4b);
                    let p16 = _mm256_maddubs_epi16(ax, sy);
                    let p32 = _mm256_madd_epi16(p16, ls_vec);
                    sumi[col] = _mm256_add_epi32(sumi[col], p32);
                }
            }

            for col in 0..K {
                let acol = acols[col];
                let d4d8 = _mm256_set1_ps(d_w * activation_blocks[acol * sb_per_row + ibl].d());
                accum[col] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi[col]), accum[col]);
            }
        }

        for (col, &acc) in accum.iter().enumerate() {
            // SAFETY: target_feature(avx2, fma) is active on this function.
            let val = unsafe { hsum_float_8_avx2(acc) };
            output[col * total_rows + local_row] = val;
        }
    }
}

/// Row-outer register-tiled AVX2+FMA kernel for large prefill batches (`9..=MAX_BATCH_COLUMNS`):
/// keeps each weight row (2.7–9.2 KiB) hot in L1d cache across `c0 = 0..k step 8` register-only
/// 8-column micro-panels (zero YMM spills, L2-resident activation working set, bit-identical to K=1).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_rows_avx2_batched(
    weight_blocks: &[Iq4XsBlock],
    activation_blocks: &[Q8KBlock],
    col_map: Option<&[u32]>,
    sb_per_row: usize,
    row_start: usize,
    row_end: usize,
    total_rows: usize,
    k: usize,
    output: &mut [f32],
) {
    for local_row in row_start..row_end {
        let mut c0 = 0usize;
        while c0 < k {
            let tile_k = (k - c0).min(MAX_DECODE_COLUMNS);
            // Mapped columns address `activation_blocks` absolutely, so the mapped tile keeps
            // the full slice and slices the map instead; the contiguous tile slices blocks.
            let (act_tile, map_tile): (&[Q8KBlock], Option<&[u32]>) = match col_map {
                Some(m) => (activation_blocks, Some(&m[c0..c0 + tile_k])),
                None => (
                    &activation_blocks[c0 * sb_per_row..(c0 + tile_k) * sb_per_row],
                    None,
                ),
            };
            let out_tile = &mut output[c0 * total_rows..(c0 + tile_k) * total_rows];
            // SAFETY: `1 <= tile_k <= 8`, slices cover `local_row..local_row + 1` and `tile_k` cols.
            unsafe {
                match tile_k {
                    1 => eval_rows_avx2_const::<1>(
                        weight_blocks,
                        act_tile,
                        map_tile,
                        sb_per_row,
                        local_row,
                        local_row + 1,
                        total_rows,
                        out_tile,
                    ),
                    2 => eval_rows_avx2_const::<2>(
                        weight_blocks,
                        act_tile,
                        map_tile,
                        sb_per_row,
                        local_row,
                        local_row + 1,
                        total_rows,
                        out_tile,
                    ),
                    3 => eval_rows_avx2_const::<3>(
                        weight_blocks,
                        act_tile,
                        map_tile,
                        sb_per_row,
                        local_row,
                        local_row + 1,
                        total_rows,
                        out_tile,
                    ),
                    4 => eval_rows_avx2_const::<4>(
                        weight_blocks,
                        act_tile,
                        map_tile,
                        sb_per_row,
                        local_row,
                        local_row + 1,
                        total_rows,
                        out_tile,
                    ),
                    5 => eval_rows_avx2_const::<5>(
                        weight_blocks,
                        act_tile,
                        map_tile,
                        sb_per_row,
                        local_row,
                        local_row + 1,
                        total_rows,
                        out_tile,
                    ),
                    6 => eval_rows_avx2_const::<6>(
                        weight_blocks,
                        act_tile,
                        map_tile,
                        sb_per_row,
                        local_row,
                        local_row + 1,
                        total_rows,
                        out_tile,
                    ),
                    7 => eval_rows_avx2_const::<7>(
                        weight_blocks,
                        act_tile,
                        map_tile,
                        sb_per_row,
                        local_row,
                        local_row + 1,
                        total_rows,
                        out_tile,
                    ),
                    8 => eval_rows_avx2_const::<8>(
                        weight_blocks,
                        act_tile,
                        map_tile,
                        sb_per_row,
                        local_row,
                        local_row + 1,
                        total_rows,
                        out_tile,
                    ),
                    _ => {}
                }
            }
            c0 += tile_k;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_float_8_avx2(x: __m256) -> f32 {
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
    use fwe_core::quant::QK_K;
    use fwe_core::splitmix64::SplitMix64;

    #[test]
    fn avx2_decode_once_matches_portable_reference_bit_for_bit_across_k_1_to_8()
    -> Result<(), Box<dyn std::error::Error>> {
        let rows = 17usize;
        let sb_per_row = 6usize;

        let mut weights = Vec::with_capacity(rows * sb_per_row);
        let mut rng = SplitMix64::new(0x9e37_79b9_7f4a_7c15);

        // Include +0.0, -0.0 (0x8000), smallest subnormal (0x0001), and negative/positive scales.
        let f16_pool: [u16; 8] = [
            0x3c00, 0xbc00, 0x3800, 0x8000, 0x2c00, 0x0001, 0x0000, 0x4200,
        ];
        for idx in 0..(rows * sb_per_row) {
            if idx == 0 {
                // Saturation-boundary block: all index 0 (-127) and scale -32 (ls=0).
                weights.push(Iq4XsBlock::from_parts(
                    0x3c00,
                    0x0000,
                    [0x00; 4],
                    [0x00; 128],
                ));
                continue;
            }
            if idx == 1 {
                // Maximum positive scale (+31, ls=63) with index 15 (+113).
                weights.push(Iq4XsBlock::from_parts(
                    0x3c00,
                    0xffff,
                    [0xff; 4],
                    [0xff; 128],
                ));
                continue;
            }
            let d_f16 = f16_pool[rng.below(8) as usize];
            let scales_h = (rng.next_u64() >> 48) as u16;
            let s_raw = rng.next_u64();
            let scales_l = [
                (s_raw & 0xff) as u8,
                ((s_raw >> 8) & 0xff) as u8,
                ((s_raw >> 16) & 0xff) as u8,
                ((s_raw >> 24) & 0xff) as u8,
            ];
            let mut qs = [0u8; 128];
            let (chunks, _) = qs.as_chunks_mut::<8>();
            for chunk in chunks {
                *chunk = rng.next_u64().to_le_bytes();
            }
            weights.push(Iq4XsBlock::from_parts(d_f16, scales_h, scales_l, qs));
        }

        let mut activations = Vec::with_capacity(MAX_BATCH_COLUMNS * sb_per_row);
        for idx in 0..(MAX_BATCH_COLUMNS * sb_per_row) {
            if idx == 0 {
                activations.push(Q8KBlock::from_parts(1.0, [-127i8; QK_K])?);
                continue;
            }
            if idx == 1 {
                activations.push(Q8KBlock::from_parts(1.0, [127i8; QK_K])?);
                continue;
            }
            let mut raw = [0.0_f32; QK_K];
            for v in &mut raw {
                let bits = (rng.next_u64() >> 48) as i32 - 32768;
                *v = (bits as f32) * 0.0005;
            }
            activations.push(Q8KBlock::quantize(&raw)?);
        }

        let test_ks = [1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 24, MAX_BATCH_COLUMNS];
        for k in test_ks {
            let act_slice = &activations[..k * sb_per_row];
            let mut ref_out = vec![0.0_f32; k * rows];
            let mut simd_out = vec![0.0_f32; k * rows];

            // Exercise non-zero `row_start` as well as full-range dispatch.
            for (r_start, r_end) in [(0, rows), (5, 13)] {
                ref_out.fill(0.0);
                simd_out.fill(0.0);
                eval_rows_k_col(
                    &weights,
                    act_slice,
                    sb_per_row,
                    r_start,
                    r_end,
                    rows,
                    k,
                    false,
                    &mut ref_out,
                );
                eval_rows_k_col(
                    &weights,
                    act_slice,
                    sb_per_row,
                    r_start,
                    r_end,
                    rows,
                    k,
                    true,
                    &mut simd_out,
                );

                for (idx, (&a, &b)) in ref_out.iter().zip(simd_out.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "bit mismatch at k={k}, rows={r_start}..{r_end}, idx={idx}: ref={a} (0x{:08x}) vs simd={b} (0x{:08x})",
                        a.to_bits(),
                        b.to_bits()
                    );
                }
            }
        }
        Ok(())
    }

    /// Builds a pseudo-random IQ4_XS weight matrix and Q8_K activation columns (the same
    /// edge-value pools as the decode-once test above) for the mapped-column tests.
    fn mapped_test_inputs(
        rows: usize,
        sb_per_row: usize,
    ) -> Result<(Vec<Iq4XsBlock>, Vec<Q8KBlock>), Box<dyn std::error::Error>> {
        let mut weights = Vec::with_capacity(rows * sb_per_row);
        let mut rng = SplitMix64::new(0x0ddb_a115_f00d_5eed);
        for idx in 0..(rows * sb_per_row) {
            if idx == 0 {
                weights.push(Iq4XsBlock::from_parts(
                    0x3c00,
                    0x0000,
                    [0x00; 4],
                    [0x00; 128],
                ));
                continue;
            }
            if idx == 1 {
                weights.push(Iq4XsBlock::from_parts(
                    0x3c00,
                    0xffff,
                    [0xff; 4],
                    [0xff; 128],
                ));
                continue;
            }
            let d_f16 = [0x3c00u16, 0xbc00, 0x2c00, 0x4200][rng.below(4) as usize];
            let scales_h = (rng.next_u64() >> 48) as u16;
            let s_raw = rng.next_u64();
            let scales_l = [
                (s_raw & 0xff) as u8,
                ((s_raw >> 8) & 0xff) as u8,
                ((s_raw >> 16) & 0xff) as u8,
                ((s_raw >> 24) & 0xff) as u8,
            ];
            let mut qs = [0u8; 128];
            let (chunks, _) = qs.as_chunks_mut::<8>();
            for chunk in chunks {
                *chunk = rng.next_u64().to_le_bytes();
            }
            weights.push(Iq4XsBlock::from_parts(d_f16, scales_h, scales_l, qs));
        }
        let mut activations = Vec::with_capacity(MAX_BATCH_COLUMNS * sb_per_row);
        for idx in 0..(MAX_BATCH_COLUMNS * sb_per_row) {
            if idx == 0 {
                activations.push(Q8KBlock::from_parts(1.0, [-127i8; QK_K])?);
                continue;
            }
            if idx == 1 {
                activations.push(Q8KBlock::from_parts(1.0, [127i8; QK_K])?);
                continue;
            }
            let mut raw = [0.0_f32; QK_K];
            for v in &mut raw {
                let bits = (rng.next_u64() >> 48) as i32 - 32768;
                *v = (bits as f32) * 0.0005;
            }
            activations.push(Q8KBlock::quantize(&raw)?);
        }
        Ok((weights, activations))
    }

    /// Mapped columns are bit-identical to the contiguous kernel under an identity map and to
    /// per-column `k = 1` evaluation under a permuted map (the expert-grouped MoE contract).
    #[test]
    fn mapped_columns_match_contiguous_and_k1_reference_bit_for_bit()
    -> Result<(), Box<dyn std::error::Error>> {
        let rows = 11usize;
        let sb_per_row = 5usize;
        let (weights, activations) = mapped_test_inputs(rows, sb_per_row)?;

        for k in [1usize, 2, 3, 5, 8, 9, 17, MAX_BATCH_COLUMNS] {
            // Identity map: every mapped column must equal the contiguous kernel's column.
            let identity: Vec<u32> = (0..k as u32).collect();
            let mut ref_out = vec![0.0_f32; k * rows];
            let mut mapped_out = vec![0.0_f32; k * rows];
            for use_avx2 in [false, true] {
                eval_rows_k_col(
                    &weights,
                    &activations[..k * sb_per_row],
                    sb_per_row,
                    0,
                    rows,
                    rows,
                    k,
                    use_avx2,
                    &mut ref_out,
                );
                eval_rows_k_col_mapped(
                    &weights,
                    &activations,
                    &identity,
                    sb_per_row,
                    0,
                    rows,
                    rows,
                    k,
                    use_avx2,
                    &mut mapped_out,
                );
                for (idx, (&a, &b)) in ref_out.iter().zip(mapped_out.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "identity-map mismatch (avx2={use_avx2}) at k={k}, idx={idx}"
                    );
                }
            }

            // Permuted map: mapped column `cs` must equal the standalone `k = 1` evaluation of
            // activation column `map[cs]`. `(c * 7 + 3) % k` is a permutation for every `k`
            // tested here (7 is coprime to 8, 9, 17 and 32, and the small cases enumerate to
            // distinct residues).
            let perm: Vec<u32> = (0..k as u32).map(|c| (c * 7 + 3) % k as u32).collect();
            for use_avx2 in [false, true] {
                let mut mapped_out = vec![0.0_f32; k * rows];
                eval_rows_k_col_mapped(
                    &weights,
                    &activations,
                    &perm,
                    sb_per_row,
                    0,
                    rows,
                    rows,
                    k,
                    use_avx2,
                    &mut mapped_out,
                );
                for (cs, &src) in perm.iter().enumerate() {
                    let mut single = vec![0.0_f32; rows];
                    eval_rows_k_col(
                        &weights,
                        &activations[src as usize * sb_per_row..(src as usize + 1) * sb_per_row],
                        sb_per_row,
                        0,
                        rows,
                        rows,
                        1,
                        use_avx2,
                        &mut single,
                    );
                    for row in 0..rows {
                        assert_eq!(
                            single[row].to_bits(),
                            mapped_out[cs * rows + row].to_bits(),
                            "permuted-map mismatch (avx2={use_avx2}) at k={k}, col={cs}, row={row}"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
