//! Scalar-order AVX2 + FMA builds of `fwe-core` reference loops whose reduction order is fixed.
//!
//! `fwe-core` is compiled without the `fma` target feature, so every `f32::mul_add` there is a
//! call into libm `fmaf`. The functions here are the same loops compiled with
//! `#[target_feature(enable = "avx2,fma")]`, so each `mul_add` becomes one `vfmadd` instruction
//! and independent element chains vectorize. `fmaf` is correctly rounded and the per-element
//! summation order is unchanged, so every result is bit-identical to its `fwe-core` reference;
//! the tests assert exact equality.

use fwe_core::ggml_quant::{QuantType, dot_row_k_columns};
#[cfg(target_arch = "x86_64")]
use fwe_core::ops::MathError;
use fwe_core::quant::QuantError;
#[cfg(target_arch = "x86_64")]
use fwe_core::quant::{bf16_to_f32, f16_to_f32};
#[cfg(target_arch = "x86_64")]
use fwe_core::qwen4::hc_combine_check;
use fwe_core::qwen4::{Qwen4Error, hc_combine_in_place as hc_combine_in_place_reference};
use fwe_core::tensor::MAX_BATCH_COLUMNS;
#[cfg(target_arch = "x86_64")]
use fwe_core::tensor::MAX_DECODE_COLUMNS;

#[cfg(target_arch = "x86_64")]
use crate::simd_x86::has_avx2_fma;

/// Half-precision weight encodings whose K-column dot product keeps the sequential
/// `fwe_core::ggml_quant::dot_row_k_columns` reduction order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HalfType {
    F16,
    Bf16,
}

impl HalfType {
    /// Returns the half-precision kind of `qtype`, or `None` for every block-quantized format.
    #[must_use]
    pub const fn from_quant(qtype: QuantType) -> Option<Self> {
        match qtype {
            QuantType::F16 => Some(Self::F16),
            QuantType::Bf16 => Some(Self::Bf16),
            QuantType::F32
            | QuantType::Q8_0
            | QuantType::Q2K
            | QuantType::Q3K
            | QuantType::Q4K
            | QuantType::Q5K
            | QuantType::Q6K
            | QuantType::Iq2Xs
            | QuantType::Iq3Xxs
            | QuantType::Iq4Nl
            | QuantType::Iq3S
            | QuantType::Iq4Xs => None,
        }
    }

    #[must_use]
    pub const fn quant(self) -> QuantType {
        match self {
            Self::F16 => QuantType::F16,
            Self::Bf16 => QuantType::Bf16,
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn to_f32(self, le: [u8; 2]) -> f32 {
        let bits = u16::from_le_bytes(le);
        match self {
            Self::F16 => f16_to_f32(bits),
            Self::Bf16 => bf16_to_f32(bits),
        }
    }
}

/// Rows evaluated together so their independent FMA chains overlap in the pipeline.
#[cfg(target_arch = "x86_64")]
const ROW_GROUP: usize = 4;

/// Computes `k` (`1..=MAX_BATCH_COLUMNS`) column dot products for `n_rows` consecutive
/// half-precision rows, writing `out[col * out_stride + row]`.
///
/// Output bits equal `fwe_core::ggml_quant::dot_row_k_columns` on each row. With AVX2 + FMA
/// available and `use_avx2` set, rows are evaluated in groups of four with one `vfmadd` per
/// weight; otherwise the reference kernel runs row by row.
#[allow(clippy::too_many_arguments)]
pub fn dot_half_rows_k_columns(
    half: HalfType,
    rows: &[u8],
    in_dim: usize,
    n_rows: usize,
    k: usize,
    use_avx2: bool,
    activations: &[f32],
    out: &mut [f32],
    out_stride: usize,
) -> Result<(), QuantError> {
    let qtype = half.quant();
    let row_bytes = qtype.row_bytes(in_dim)?;
    let expected_rows_len =
        n_rows
            .checked_mul(row_bytes)
            .ok_or(QuantError::InvalidBlockLength {
                expected: usize::MAX,
                actual: rows.len(),
            })?;
    if n_rows == 0 || rows.len() != expected_rows_len {
        return Err(QuantError::InvalidBlockLength {
            expected: expected_rows_len,
            actual: rows.len(),
        });
    }
    if k == 0 || k > MAX_BATCH_COLUMNS {
        return Err(QuantError::InvalidActivationLength {
            expected: k.clamp(1, MAX_BATCH_COLUMNS),
            actual: k,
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
    let expected_out = (k - 1)
        .checked_mul(out_stride)
        .and_then(|v| v.checked_add(n_rows))
        .ok_or(QuantError::InvalidActivationLength {
            expected: usize::MAX,
            actual: out.len(),
        })?;
    if out_stride < n_rows || out.len() < expected_out {
        return Err(QuantError::InvalidActivationLength {
            expected: expected_out,
            actual: out.len(),
        });
    }

    #[cfg(target_arch = "x86_64")]
    if use_avx2 && has_avx2_fma() {
        let mut r0 = 0usize;
        while r0 < n_rows {
            let group = (n_rows - r0).min(ROW_GROUP);
            let group_rows = &rows[r0 * row_bytes..(r0 + group) * row_bytes];
            let mut c0 = 0usize;
            while c0 < k {
                let tile_k = (k - c0).min(MAX_DECODE_COLUMNS);
                let acts = &activations[c0 * in_dim..(c0 + tile_k) * in_dim];
                let mut tile = [0.0_f32; ROW_GROUP * MAX_DECODE_COLUMNS];
                // SAFETY: runtime CPUID confirmed AVX2 + FMA; the callee uses only safe
                // slice operations.
                let finite = unsafe {
                    dot_half_group_dispatch(
                        half, group_rows, in_dim, group, tile_k, acts, &mut tile,
                    )
                };
                if !finite {
                    return Err(QuantError::NonFiniteInput);
                }
                for c in 0..tile_k {
                    let dst = (c0 + c) * out_stride + r0;
                    out[dst..dst + group].copy_from_slice(&tile[c * group..(c + 1) * group]);
                }
                c0 += tile_k;
            }
            r0 += group;
        }
        return Ok(());
    }

    let _ = use_avx2;
    let mut cols = [0.0_f32; MAX_BATCH_COLUMNS];
    for (r, row) in rows.chunks_exact(row_bytes).enumerate() {
        dot_row_k_columns(qtype, row, in_dim, k, activations, &mut cols)?;
        for (c, &v) in cols[..k].iter().enumerate() {
            out[c * out_stride + r] = v;
        }
    }
    Ok(())
}

/// Dispatches `1..=ROW_GROUP` rows and `1..=MAX_DECODE_COLUMNS` columns to the monomorphized
/// kernel, writing `tile[c * n_rows + r]` and returning whether every sum is finite.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn dot_half_group_dispatch(
    half: HalfType,
    rows: &[u8],
    in_dim: usize,
    n_rows: usize,
    k: usize,
    activations: &[f32],
    tile: &mut [f32; ROW_GROUP * MAX_DECODE_COLUMNS],
) -> bool {
    match n_rows {
        1 => dot_half_group_k::<1>(half, rows, in_dim, k, activations, tile),
        2 => dot_half_group_k::<2>(half, rows, in_dim, k, activations, tile),
        3 => dot_half_group_k::<3>(half, rows, in_dim, k, activations, tile),
        _ => dot_half_group_k::<4>(half, rows, in_dim, k, activations, tile),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn dot_half_group_k<const R: usize>(
    half: HalfType,
    rows: &[u8],
    in_dim: usize,
    k: usize,
    activations: &[f32],
    tile: &mut [f32; ROW_GROUP * MAX_DECODE_COLUMNS],
) -> bool {
    match k {
        1 => dot_half_group::<R, 1>(half, rows, in_dim, activations, tile),
        2 => dot_half_group::<R, 2>(half, rows, in_dim, activations, tile),
        3 => dot_half_group::<R, 3>(half, rows, in_dim, activations, tile),
        4 => dot_half_group::<R, 4>(half, rows, in_dim, activations, tile),
        5 => dot_half_group::<R, 5>(half, rows, in_dim, activations, tile),
        6 => dot_half_group::<R, 6>(half, rows, in_dim, activations, tile),
        7 => dot_half_group::<R, 7>(half, rows, in_dim, activations, tile),
        _ => dot_half_group::<R, 8>(half, rows, in_dim, activations, tile),
    }
}

/// `R` rows times `K` columns with `R * K` independent accumulators, each advancing through
/// `idx` in the same order as the reference kernel's single accumulator.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn dot_half_group<const R: usize, const K: usize>(
    half: HalfType,
    rows: &[u8],
    in_dim: usize,
    activations: &[f32],
    tile: &mut [f32; ROW_GROUP * MAX_DECODE_COLUMNS],
) -> bool {
    let row_bytes = in_dim * 2;
    let mut row_words: [&[[u8; 2]]; R] = [&[]; R];
    for (r, slot) in row_words.iter_mut().enumerate() {
        *slot = &rows[r * row_bytes..(r + 1) * row_bytes].as_chunks::<2>().0[..in_dim];
    }
    let mut cols: [&[f32]; K] = [&[]; K];
    for (c, slot) in cols.iter_mut().enumerate() {
        *slot = &activations[c * in_dim..(c + 1) * in_dim];
    }

    let mut acc = [[0.0_f32; K]; R];
    for idx in 0..in_dim {
        for (row, acc_row) in row_words.iter().zip(acc.iter_mut()) {
            let w = half.to_f32(row[idx]);
            for (col, slot) in cols.iter().zip(acc_row.iter_mut()) {
                *slot = w.mul_add(col[idx], *slot);
            }
        }
    }

    let mut finite = true;
    for (c, col_tile) in tile.as_chunks_mut::<R>().0.iter_mut().take(K).enumerate() {
        for (slot, acc_row) in col_tile.iter_mut().zip(&acc) {
            let v = acc_row[c];
            finite &= v.is_finite();
            *slot = v;
        }
    }
    finite
}

/// Adds `alpha[s] * sublayer_out` into every Hyper-Connection stream, bit-identical to
/// `fwe_core::qwen4::hc_combine_in_place`, using one `vfmadd` per element on AVX2 + FMA hosts.
pub fn hc_combine_in_place(
    streams: &mut [f32],
    alpha: &[f32],
    sublayer_out: &[f32],
    use_avx2: bool,
) -> Result<(), Qwen4Error> {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && has_avx2_fma() {
        // SAFETY: runtime CPUID confirmed AVX2 + FMA; the callee uses only safe slice operations.
        return unsafe { hc_combine_in_place_fma(streams, alpha, sublayer_out) };
    }
    let _ = use_avx2;
    hc_combine_in_place_reference(streams, alpha, sublayer_out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn hc_combine_in_place_fma(
    streams: &mut [f32],
    alpha: &[f32],
    sublayer_out: &[f32],
) -> Result<(), Qwen4Error> {
    let h = hc_combine_check(streams, alpha, sublayer_out)?;
    // Validate no overflow before mutating streams.
    for (stream, &a) in streams.chunks_exact(h).zip(alpha) {
        if !stream
            .iter()
            .zip(sublayer_out)
            .all(|(&cur, &x)| a.mul_add(x, cur).is_finite())
        {
            return Err(Qwen4Error::Math(MathError::NonFiniteValue));
        }
    }
    for (stream, &a) in streams.chunks_exact_mut(h).zip(alpha) {
        for (cur, &x) in stream.iter_mut().zip(sublayer_out) {
            *cur = a.mul_add(x, *cur);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_core::splitmix64::SplitMix64;

    /// Deterministic SplitMix64 stream of finite floats in roughly `[-scale, scale]`.
    struct Rng(SplitMix64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(SplitMix64::new(seed))
        }

        fn next_u32(&mut self) -> u32 {
            (self.0.next_u64() >> 32) as u32
        }

        fn next_f32(&mut self, scale: f32) -> f32 {
            ((self.next_u32() & 0xffff) as f32 / 32768.0 - 1.0) * scale
        }
    }

    fn half_rows(rng: &mut Rng, half: HalfType, n_rows: usize, in_dim: usize) -> Vec<u8> {
        let mut raw = Vec::with_capacity(n_rows * in_dim * 2);
        for _ in 0..n_rows * in_dim {
            let bits = match half {
                // Random finite BF16: keep the exponent in a sane range.
                HalfType::Bf16 => {
                    let f = rng.next_f32(2.0);
                    (f.to_bits() >> 16) as u16
                }
                // Random finite F16 (exponent 1..=29 avoids Inf/NaN).
                HalfType::F16 => {
                    let r = rng.next_u32();
                    let exp = ((r >> 10) % 29 + 1) as u16;
                    ((r as u16) & 0x83ff) | (exp << 10)
                }
            };
            raw.extend_from_slice(&bits.to_le_bytes());
        }
        raw
    }

    #[test]
    fn half_rows_match_reference_bit_for_bit() -> Result<(), QuantError> {
        let in_dim = 1_003usize;
        let mut rng = Rng::new(0x2545_f491);
        for half in [HalfType::Bf16, HalfType::F16] {
            for n_rows in [1usize, 2, 3, 4, 5, 9] {
                let rows = half_rows(&mut rng, half, n_rows, in_dim);
                for k in [1usize, 2, 3, 8, 9, MAX_BATCH_COLUMNS] {
                    let acts: Vec<f32> = (0..k * in_dim).map(|_| rng.next_f32(1.5)).collect();
                    let out_stride = n_rows + 3;
                    let mut got = vec![f32::NAN; k * out_stride];
                    dot_half_rows_k_columns(
                        half, &rows, in_dim, n_rows, k, true, &acts, &mut got, out_stride,
                    )?;
                    let mut expected = [0.0_f32; MAX_BATCH_COLUMNS];
                    for r in 0..n_rows {
                        dot_row_k_columns(
                            half.quant(),
                            &rows[r * in_dim * 2..(r + 1) * in_dim * 2],
                            in_dim,
                            k,
                            &acts,
                            &mut expected,
                        )?;
                        for c in 0..k {
                            assert_eq!(
                                got[c * out_stride + r].to_bits(),
                                expected[c].to_bits(),
                                "{half:?} rows={n_rows} k={k} row={r} col={c}"
                            );
                        }
                    }
                    // Padding beyond `n_rows` in each column is untouched.
                    for c in 0..k {
                        for pad in n_rows..out_stride {
                            assert!(got[c * out_stride + pad].is_nan());
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn half_rows_reject_non_finite_and_bad_shapes() {
        let in_dim = 16usize;
        let mut rng = Rng::new(7);
        let rows = half_rows(&mut rng, HalfType::Bf16, 4, in_dim);
        let mut acts = vec![0.5_f32; in_dim];
        let mut out = vec![0.0_f32; 4];
        acts[3] = f32::INFINITY;
        assert!(matches!(
            dot_half_rows_k_columns(
                HalfType::Bf16,
                &rows,
                in_dim,
                4,
                1,
                true,
                &acts,
                &mut out,
                4
            ),
            Err(QuantError::NonFiniteInput)
        ));
        acts[3] = 0.5;
        assert!(
            dot_half_rows_k_columns(
                HalfType::Bf16,
                &rows,
                in_dim,
                4,
                1,
                true,
                &acts,
                &mut out,
                3
            )
            .is_err()
        );
        assert!(
            dot_half_rows_k_columns(
                HalfType::Bf16,
                &rows,
                in_dim,
                3,
                1,
                true,
                &acts,
                &mut out,
                4
            )
            .is_err()
        );
        assert!(
            dot_half_rows_k_columns(
                HalfType::Bf16,
                &rows,
                in_dim,
                4,
                2,
                true,
                &acts,
                &mut out,
                4
            )
            .is_err()
        );
    }

    #[test]
    fn hc_combine_matches_reference_bit_for_bit() -> Result<(), Qwen4Error> {
        let h = 2_048usize;
        let hc = 4usize;
        let mut rng = Rng::new(0x9e37_79b9);
        for _ in 0..4 {
            let alpha: Vec<f32> = (0..hc).map(|_| rng.next_f32(2.0).abs()).collect();
            let sub: Vec<f32> = (0..h).map(|_| rng.next_f32(3.0)).collect();
            let base: Vec<f32> = (0..hc * h).map(|_| rng.next_f32(4.0)).collect();
            let mut expected = base.clone();
            hc_combine_in_place_reference(&mut expected, &alpha, &sub)?;
            let mut got = base;
            hc_combine_in_place(&mut got, &alpha, &sub, true)?;
            for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
                assert_eq!(g.to_bits(), e.to_bits(), "element {i}");
            }
        }
        Ok(())
    }

    #[test]
    fn hc_combine_rejects_what_the_reference_rejects() {
        let alpha = [1.0_f32, 1.0];
        let sub = [1.0_f32, 2.0, 3.0];
        let mut streams = vec![0.0_f32; 6];
        let mut too_short = vec![0.0_f32; 5];
        assert!(hc_combine_in_place(&mut too_short, &alpha, &sub, true).is_err());
        assert!(hc_combine_in_place(&mut streams, &alpha[..1], &sub, true).is_err());
        streams[4] = f32::MAX;
        let big_alpha = [f32::MAX, 1.0];
        assert!(hc_combine_in_place(&mut streams, &big_alpha, &sub, true).is_err());
        // Nothing was written by the failed call.
        assert_eq!(streams[0].to_bits(), 0.0_f32.to_bits());
    }
}
