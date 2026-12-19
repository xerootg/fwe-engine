//! ggml CPU element-wise and reduction ops as the llama.cpp fork's CPU build computes them: the
//! reference for models checked against that build (GLM-5.3-Flash). Each function names the ggml
//! op it reproduces; where GCC fused a multiply into an add (ggml builds with contraction on) the
//! code uses `mul_add`, everywhere else each operation rounds on its own.
//!
//! `expf` is the C library's, as in ggml; Rust's `f32::exp` calls the same function on a
//! glibc target, so on the parity box the two are one function. Where ggml's aarch64 build runs
//! an op through NEON intrinsics instead ([`silu`], [`vec_dot_f32`], [`vec_mad_f32`]), the code
//! follows the intrinsics lane by lane; `vfmaq_f32` and `vfmsq_f32` are single roundings, so they
//! are `mul_add` too.

use crate::quant::f16_to_f32;

/// Why an op could not run on the slices it was given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpError {
    /// The input row is empty.
    Empty,
    /// The output is not as long as the input.
    Length { expected: usize, actual: usize },
    /// The row length is not a multiple of the op's vector step.
    Step { step: usize, actual: usize },
}

impl core::fmt::Display for OpError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Empty => write!(f, "empty input row"),
            Self::Length { expected, actual } => {
                write!(f, "expected {expected} output values, got {actual}")
            }
            Self::Step { step, actual } => {
                write!(f, "row of {actual} values is not a multiple of {step}")
            }
        }
    }
}

impl std::error::Error for OpError {}

fn check_lengths(x: &[f32], out_len: usize) -> Result<(), OpError> {
    if x.is_empty() {
        return Err(OpError::Empty);
    }
    if out_len != x.len() {
        return Err(OpError::Length {
            expected: x.len(),
            actual: out_len,
        });
    }
    Ok(())
}

/// `ggml_rms_norm` (no weight): the squares are rounded to `f32` and summed in `f64` in order,
/// the mean is rounded to `f32`, and every element is multiplied by `1 / sqrtf(mean + eps)`.
pub fn rms_norm(x: &[f32], eps: f32, out: &mut [f32]) -> Result<(), OpError> {
    check_lengths(x, out.len())?;
    let sum: f64 = x.iter().map(|&v| f64::from(v * v)).sum();
    let mean = (sum / x.len() as f64) as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    for (o, &v) in out.iter_mut().zip(x) {
        *o = v * scale;
    }
    Ok(())
}

/// `ggml_norm` (no weight, no bias) on a NEON build: the mean is the `f64` sum of the row in
/// order, rounded to `f32`, divided by the length in `f32`; the variance (`ggml_vec_cvar_f32`)
/// sums the squared deviations in `f64`, each whole group of four from the row's start added as
/// `(d0 + d1) + (d2 + d3)` (`vaddvq_f32`) before widening and the last `len % 4` one by one, and
/// is rounded to `f32` after the division; every deviation is then multiplied by
/// `1 / sqrtf(variance + eps)`.
pub fn norm(x: &[f32], eps: f32, out: &mut [f32]) -> Result<(), OpError> {
    check_lengths(x, out.len())?;
    // From +0 as ggml starts (Iterator::sum starts from -0).
    let sum = x.iter().fold(0.0_f64, |s, &v| s + f64::from(v)) as f32;
    let mean = sum / x.len() as f32;
    for (o, &v) in out.iter_mut().zip(x) {
        *o = v - mean;
    }
    let vector = x.len() - x.len() % 4;
    let mut squares = 0.0_f64;
    for d in out[..vector].as_chunks::<4>().0 {
        squares += f64::from((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3]));
    }
    for &d in &out[vector..] {
        squares += f64::from(d * d);
    }
    let variance = (squares / x.len() as f64) as f32;
    let scale = 1.0 / (variance + eps).sqrt();
    for o in out.iter_mut() {
        *o *= scale;
    }
    Ok(())
}

/// `ggml_sigmoid`: `1 / (1 + expf(-x))`.
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Values `ggml_vec_dot_f32` takes per NEON loop step: four accumulators of four lanes.
pub const F32_DOT_STEP: usize = 16;

/// `ggml_vec_dot_f32` (NEON, no SVE) of two rows whose length is a multiple of [`F32_DOT_STEP`].
///
/// Accumulator `a` (0 to 3) takes lanes `16 i + 4 a + l` with one fused multiply-add each; the
/// accumulators are added as `(a0 + a2) + (a1 + a3)` lane by lane, then the four lanes as
/// `(l0 + l1) + (l2 + l3)` (`vaddvq_f32`). ggml's tail loop for other lengths rounds differently
/// and is not needed by any caller, so such rows are refused.
pub fn vec_dot_f32(x: &[f32], y: &[f32]) -> Result<f32, OpError> {
    if x.is_empty() {
        return Err(OpError::Empty);
    }
    if y.len() != x.len() {
        return Err(OpError::Length {
            expected: x.len(),
            actual: y.len(),
        });
    }
    if !x.len().is_multiple_of(F32_DOT_STEP) {
        return Err(OpError::Step {
            step: F32_DOT_STEP,
            actual: x.len(),
        });
    }
    let mut acc = [[0.0_f32; 4]; 4];
    let steps = x
        .as_chunks::<F32_DOT_STEP>()
        .0
        .iter()
        .zip(y.as_chunks::<F32_DOT_STEP>().0);
    for (xs, ys) in steps {
        let lanes = xs.as_chunks::<4>().0.iter().zip(ys.as_chunks::<4>().0);
        for (a, (xa, ya)) in acc.iter_mut().zip(lanes) {
            for ((s, &xv), &yv) in a.iter_mut().zip(xa).zip(ya) {
                *s = xv.mul_add(yv, *s);
            }
        }
    }
    let lanes: [f32; 4] =
        core::array::from_fn(|l| (acc[0][l] + acc[2][l]) + (acc[1][l] + acc[3][l]));
    Ok((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
}

/// Values `ggml_vec_dot_f16_f32` widens and dots per step on a NEON build.
pub const F16_DOT_CHUNK: usize = 64;

/// `ggml_vec_dot_f16_f32` (NEON build without AVX): `x` (F16 bits) is widened to `f32` in chunks
/// of [`F16_DOT_CHUNK`], each chunk is a [`vec_dot_f32`] with the matching part of `y`, and the
/// chunk results are summed in `f64` in order and rounded to `f32` once. The fork's last, shorter
/// chunk would go through `ggml_vec_dot_f32`'s tail loop, so rows that are not whole chunks are
/// refused.
pub fn vec_dot_f16_f32(x: &[u16], y: &[f32]) -> Result<f32, OpError> {
    if x.is_empty() {
        return Err(OpError::Empty);
    }
    if y.len() != x.len() {
        return Err(OpError::Length {
            expected: x.len(),
            actual: y.len(),
        });
    }
    if !x.len().is_multiple_of(F16_DOT_CHUNK) {
        return Err(OpError::Step {
            step: F16_DOT_CHUNK,
            actual: x.len(),
        });
    }
    let mut sum = 0.0_f64;
    let mut wide = [0.0_f32; F16_DOT_CHUNK];
    for (xs, ys) in x
        .as_chunks::<F16_DOT_CHUNK>()
        .0
        .iter()
        .zip(y.as_chunks::<F16_DOT_CHUNK>().0)
    {
        for (w, &h) in wide.iter_mut().zip(xs) {
            *w = f16_to_f32(h);
        }
        sum += f64::from(vec_dot_f32(&wide, ys)?);
    }
    Ok(sum as f32)
}

/// `ggml_vec_soft_max_f32` on a NEON build: `y[i] = exp(x[i] - max)` and the sum of the `y`, in
/// `f64`. Each whole group of four from the row's start takes ggml's polynomial `ggml_v_expf` and
/// adds its four values as `(y0 + y1) + (y2 + y3)` (`vaddvq_f32`) before widening; the last
/// `len % 4` values use the C library's `expf` and are widened one by one.
pub fn soft_max_f32(x: &[f32], max: f32, y: &mut [f32]) -> Result<f64, OpError> {
    check_lengths(x, y.len())?;
    let vector = x.len() - x.len() % 4;
    let mut sum = 0.0_f64;
    for (xs, ys) in x[..vector]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(y[..vector].as_chunks_mut::<4>().0)
    {
        for (o, &v) in ys.iter_mut().zip(xs) {
            *o = neon_expf(v - max);
        }
        sum += f64::from((ys[0] + ys[1]) + (ys[2] + ys[3]));
    }
    for (o, &v) in y[vector..].iter_mut().zip(&x[vector..]) {
        *o = (v - max).exp();
        sum += f64::from(*o);
    }
    Ok(sum)
}

/// `ggml_vec_mad_f32`: `y[i] += x[i] * v`, one fused multiply-add per element (the NEON loop and
/// the scalar tail both fuse).
pub fn vec_mad_f32(y: &mut [f32], x: &[f32], v: f32) -> Result<(), OpError> {
    check_lengths(x, y.len())?;
    for (yv, &xv) in y.iter_mut().zip(x) {
        *yv = xv.mul_add(v, *yv);
    }
    Ok(())
}

/// `ggml_silu` over one row, in place (`ggml_vec_silu_f32`): `x / (1 + exp(-x))`. Each whole
/// group of four from the row's start goes through the NEON path, whose `exp` is ggml's
/// polynomial `ggml_v_expf`; the last `len % 4` values use the C library's `expf`.
pub fn silu(row: &mut [f32]) {
    let vector = row.len() - row.len() % 4;
    for (i, v) in row.iter_mut().enumerate() {
        let x = *v;
        *v = if i < vector {
            x / (1.0 + neon_expf(0.0 - x))
        } else {
            x / (1.0 + (-x).exp())
        };
    }
}

/// `ggml_swiglu_clamp` (`GGML_GLU_OP_SWIGLU_CLAMP`, the fork's CPU op): per element,
/// `g = min(gate, limit)`, `u = clamp(up, -limit, limit)`, `out = g / (1 + expf(-g)) * u`, each
/// operation rounded on its own (the op is a scalar loop around the C library's `expf`; nothing is
/// fused). `min` and `clamp` are `std::min` and `std::clamp`: a value equal to a bound is kept.
pub fn swiglu_clamp(gate: &[f32], up: &[f32], limit: f32, out: &mut [f32]) -> Result<(), OpError> {
    check_lengths(gate, up.len())?;
    check_lengths(gate, out.len())?;
    for ((o, &g), &u) in out.iter_mut().zip(gate).zip(up) {
        let g = if limit < g { limit } else { g };
        let u = if u < -limit {
            -limit
        } else if limit < u {
            limit
        } else {
            u
        };
        *o = g / (1.0 + (-g).exp()) * u;
    }
    Ok(())
}

/// One lane of ggml's NEON `ggml_v_expf` (`ggml/src/ggml-cpu/vec.h`): range reduction by
/// `n = round(x / ln 2)`, a degree-5 polynomial in the remainder, and a scale by `2^n` built in the
/// exponent bits, with a second scaling for `|n| > 126` that overflows to infinity and underflows to
/// zero as the vector code does. The constants are ggml's hex literals.
fn neon_expf(x: f32) -> f32 {
    let shift = f32::from_bits(0x4b40_0000); // 0x1.8p23
    let log2e = f32::from_bits(0x3fb8_aa3b); // 0x1.715476p+0
    let ln2_hi = f32::from_bits(0x3f31_7200); // 0x1.62e4p-1
    let ln2_lo = f32::from_bits(0x35bf_be8e); // 0x1.7f7d1cp-20
    let c1 = f32::from_bits(0x3f7f_fff6); // 0x1.ffffecp-1
    let c2 = f32::from_bits(0x3eff_fedb); // 0x1.fffdb6p-2
    let c3 = f32::from_bits(0x3e2a_af33); // 0x1.555e66p-3
    let c4 = f32::from_bits(0x3d2b_9f17); // 0x1.573e2ep-5
    let c5 = f32::from_bits(0x3c07_2010); // 0x1.0e4020p-7

    let z = x.mul_add(log2e, shift);
    let n = z - shift;
    let b = (-n).mul_add(ln2_lo, (-n).mul_add(ln2_hi, x));
    let e = z.to_bits() << 23;
    let k = f32::from_bits(e.wrapping_add(1.0_f32.to_bits()));
    let u = b * b;
    let p = c5.mul_add(b, c4).mul_add(u, c3.mul_add(b, c2));
    let j = p.mul_add(u, c1 * b);
    let scaled_twice = n.abs() > 126.0;
    if !scaled_twice {
        return j.mul_add(k, k);
    }
    let d: u32 = if n <= 0.0 { 0x8200_0000 } else { 0 };
    let s1 = f32::from_bits(d.wrapping_add(0x7f00_0000));
    let s2 = f32::from_bits(e.wrapping_sub(d));
    if n.abs() > 192.0 {
        s1 * s1
    } else {
        s2.mul_add(j, s2) * s1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_centres_and_scales_by_the_variance() -> Result<(), OpError> {
        let x = [1.0, 2.0, 3.0, 4.0, 10.0];
        let mut y = [0.0; 5];
        norm(&x, 1e-6, &mut y)?;
        // Mean 4, variance (9 + 4 + 1 + 0 + 36) / 5 = 10.
        let scale = 1.0 / (10.0_f32 + 1e-6).sqrt();
        assert_eq!(y, [-3.0, -2.0, -1.0, 0.0, 6.0].map(|d: f32| d * scale));
        // Deviations whose squares round differently summed in lane pairs than in order, plus a
        // tail of two; the expected bits follow ggml's C code step by step.
        let x = [
            0x3966_4b1a,
            0x3a6d_8dc6,
            0xc458_c809,
            0xbf2c_38b8,
            0xc027_7747,
            0xc038_e812,
        ]
        .map(f32::from_bits);
        let mut y = [0.0; 6];
        norm(&x, 1e-6, &mut y)?;
        assert_eq!(
            y.map(f32::to_bits),
            [
                0x3ee6_eeb7,
                0x3ee6_eefe,
                0xc00f_1b82,
                0x3ee5_dd60,
                0x3ee2_c7d0,
                0x3ee2_5921
            ]
        );
        // An all -0 row: ggml's sum starts from +0, so the mean is +0 and every deviation -0.
        let mut z = [0.0_f32; 4];
        norm(&[-0.0; 4], 1e-6, &mut z)?;
        assert_eq!(z.map(f32::to_bits), [0x8000_0000; 4]);
        assert_eq!(norm(&[], 1e-6, &mut []), Err(OpError::Empty));
        assert!(matches!(
            norm(&x, 1e-6, &mut y[..4]),
            Err(OpError::Length { .. })
        ));
        Ok(())
    }

    #[test]
    fn vec_dot_f16_f32_takes_whole_chunks_and_sums_them_in_f64() {
        let one = crate::quant::f32_to_f16(1.0);
        let x = [one; 2 * F16_DOT_CHUNK];
        let y = [0.5_f32; 2 * F16_DOT_CHUNK];
        assert_eq!(vec_dot_f16_f32(&x, &y), Ok(64.0));
        assert_eq!(
            vec_dot_f16_f32(&x[..F16_DOT_CHUNK - 16], &y[..F16_DOT_CHUNK - 16]),
            Err(OpError::Step {
                step: F16_DOT_CHUNK,
                actual: F16_DOT_CHUNK - 16
            })
        );
        assert!(matches!(
            vec_dot_f16_f32(&x, &y[1..]),
            Err(OpError::Length { .. })
        ));
        // Chunk sums 2^24, 1 and 1: an f32 running sum would round 2^24 + 1 to 2^24 twice; the
        // f64 sum is exact and rounds once.
        let x = [one; 3 * F16_DOT_CHUNK];
        let mut y = [0.0_f32; 3 * F16_DOT_CHUNK];
        y[0] = 16_777_216.0;
        y[F16_DOT_CHUNK] = 1.0;
        y[2 * F16_DOT_CHUNK] = 1.0;
        assert_eq!(vec_dot_f16_f32(&x, &y), Ok(16_777_218.0));
    }

    #[test]
    fn soft_max_f32_sums_groups_of_four_then_the_tail() {
        let x = [0.0_f32; 6];
        let mut y = [0.0_f32; 6];
        assert_eq!(soft_max_f32(&x, 0.0, &mut y), Ok(6.0));
        assert!(y.iter().all(|&v| v == 1.0));
        let x = [f32::NEG_INFINITY; 4];
        let mut y = [1.0_f32; 4];
        assert_eq!(soft_max_f32(&x, 0.0, &mut y), Ok(0.0));
        assert!(y.iter().all(|&v| v.to_bits() == 0));
    }

    #[test]
    fn vec_dot_f32_takes_whole_steps_only() {
        let x = [1.0_f32; 16];
        assert_eq!(vec_dot_f32(&x, &x), Ok(16.0));
        assert_eq!(
            vec_dot_f32(&x[..8], &x[..8]),
            Err(OpError::Step {
                step: 16,
                actual: 8
            })
        );
        assert_eq!(
            vec_dot_f32(&x, &x[..15]),
            Err(OpError::Length {
                expected: 16,
                actual: 15
            })
        );
        assert_eq!(vec_dot_f32(&[], &[]), Err(OpError::Empty));
    }

    #[test]
    fn vec_dot_f32_adds_accumulators_then_lanes_pairwise() {
        let big = 16_777_216.0_f32; // 2^24: adding 1 or -0.5 to ±2^24 rounds away the small part
        let ones = [1.0_f32; 16];
        // Lane 0 of accumulators 0 to 3 (values 0, 4, 8, 12): (a0 + a2) + (a1 + a3) = 0 + 1.5;
        // pairing a0 with a1 would give 2^24 + (-2^24) = 0.
        let mut x = [0.0_f32; 16];
        (x[0], x[4], x[8], x[12]) = (big, 1.0, -big, 0.5);
        assert_eq!(vec_dot_f32(&x, &ones), Ok(1.5));
        // Lanes 0 to 3 of accumulator 0: (l0 + l1) + (l2 + l3) = 2^24 + (-2^24) = 0; adding the
        // lanes in order would give 0.5.
        let mut x = [0.0_f32; 16];
        x[..4].copy_from_slice(&[big, 1.0, -big, 0.5]);
        assert_eq!(vec_dot_f32(&x, &ones), Ok(0.0));
    }

    #[test]
    fn silu_uses_the_vector_exp_for_whole_groups_of_four() {
        // At -4 ggml's polynomial and libm's expf differ in the last bit (0x3c960aad versus
        // 0x3c960aae), so SiLU(-4) differs between the vector lanes and the tail.
        assert_eq!(neon_expf(-4.0).to_bits(), 0x3c96_0aad);
        assert_eq!((-4.0_f32).exp().to_bits(), 0x3c96_0aae);
        let mut y = [-4.0_f32, 0.0, 0.0, 0.0, -4.0];
        silu(&mut y);
        assert_eq!(y[0].to_bits(), 0xbd93_57d2);
        assert_eq!(y[4].to_bits(), 0xbd93_57d1);
        assert_eq!(y[1], 0.0);
    }

    #[test]
    fn neon_expf_saturates_like_the_vector_code() {
        assert_eq!(neon_expf(0.0), 1.0);
        assert_eq!(neon_expf(100.0), f32::INFINITY);
        assert_eq!(neon_expf(-110.0), 0.0);
    }

    #[test]
    fn neon_expf_matches_ggml_v_expf_bits() {
        // ggml_v_expf from the fork's vec.h, built for aarch64 with GCC: input, output bits.
        // 6.237537 rounds differently if the range reduction is not fused; -90 and 88.5 take
        // the second scaling (|n| > 126) on each side.
        for (x, want) in [
            (0xc2b4_0000_u32, 0x0008_ec28_u32),
            (0x42b1_0000, 0x7f4c_dcc3),
            (0x40c7_99e7, 0x43ff_cc66),
            (0xc080_0000, 0x3c96_0aad),
        ] {
            assert_eq!(neon_expf(f32::from_bits(x)).to_bits(), want, "{x:#x}");
        }
    }
}
