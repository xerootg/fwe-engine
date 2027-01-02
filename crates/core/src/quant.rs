//! Authoritative IQ4_XS and Q8_K quantization layouts and bit-exact dot reduction.
//!
//! The 8-lane reduction order here matches both the x86 AVX2 kernel and the FPGA
//! hardware pipeline bit-for-bit, so all backends validate against one shared contract.
//! It is the Qwen3.8 contract; models checked against the llama.cpp fork's CPU build use
//! [`crate::ggml_dot`] instead.

use core::fmt;

use crate::ggml_quant::QuantType;

/// Weights per Q8_0 quantization block.
pub const QK8_0: usize = 32;

/// Encoded byte size of one Q8_0 block (2-byte f16 scale + 32 signed bytes).
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Weights per quantization super-block.
pub const QK_K: usize = 256;

/// Sub-blocks of 32 weights per super-block.
pub const SUB_BLOCKS_PER_SUPER: usize = 8;

/// Encoded byte size of one IQ4_XS super-block (256 weights).
pub const IQ4_XS_BLOCK_BYTES: usize = 136;

/// Non-linear 4-bit lookup table for IQ4_XS weights.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Validated IQ4_XS super-block (256 weights, 136 bytes).
///
/// `#[repr(C)]` matches the canonical 136-byte GGML little-endian wire layout (`d_f16` at `0..2`,
/// `scales_h` at `2..4`, `scales_l` at `4..8`, `qs` at `8..136`, alignment `2`), allowing
/// zero-copy aligned record views on little-endian hosts.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Iq4XsBlock {
    d_f16: u16,
    scales_h: u16,
    scales_l: [u8; 4],
    qs: [u8; 128],
}

const _: () = assert!(core::mem::size_of::<Iq4XsBlock>() == IQ4_XS_BLOCK_BYTES);
const _: () = assert!(core::mem::align_of::<Iq4XsBlock>() <= 2);

impl Iq4XsBlock {
    /// Constructs a super-block from its exact wire components.
    #[must_use]
    pub const fn from_parts(d_f16: u16, scales_h: u16, scales_l: [u8; 4], qs: [u8; 128]) -> Self {
        Self {
            d_f16,
            scales_h,
            scales_l,
            qs,
        }
    }

    /// Parses one IQ4_XS super-block from a 136-byte little-endian slice.
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self, QuantError> {
        let array = <&[u8; IQ4_XS_BLOCK_BYTES]>::try_from(bytes).map_err(|_| {
            QuantError::InvalidBlockLength {
                expected: IQ4_XS_BLOCK_BYTES,
                actual: bytes.len(),
            }
        })?;
        Ok(Self::from_array(array))
    }

    /// Parses one canonical 136-byte little-endian super-block.
    #[must_use]
    pub fn from_array(bytes: &[u8; IQ4_XS_BLOCK_BYTES]) -> Self {
        let mut qs = [0u8; 128];
        qs.copy_from_slice(&bytes[8..136]);
        Self {
            d_f16: u16::from_le_bytes([bytes[0], bytes[1]]),
            scales_h: u16::from_le_bytes([bytes[2], bytes[3]]),
            scales_l: [bytes[4], bytes[5], bytes[6], bytes[7]],
            qs,
        }
    }

    /// Serializes this super-block into its canonical 136-byte little-endian layout.
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; IQ4_XS_BLOCK_BYTES] {
        let mut out = [0u8; IQ4_XS_BLOCK_BYTES];
        out[0..2].copy_from_slice(&self.d_f16.to_le_bytes());
        out[2..4].copy_from_slice(&self.scales_h.to_le_bytes());
        out[4..8].copy_from_slice(&self.scales_l);
        out[8..136].copy_from_slice(&self.qs);
        out
    }

    /// Decodes the signed 6-bit sub-block scale (`-32..=31`) for sub-block `ib` (`0..8`).
    #[must_use]
    pub const fn sub_block_scale(self, ib: usize) -> i32 {
        let low = if ib.is_multiple_of(2) {
            self.scales_l[ib / 2] & 0x0f
        } else {
            self.scales_l[ib / 2] >> 4
        };
        let high = ((self.scales_h >> (2 * ib)) & 0x03) as u8;
        let ls = (low | (high << 4)) as i32;
        ls - 32
    }

    /// Decodes the signed `i8` k-value at sub-block `ib` (`0..8`), offset `pos` (`0..32`).
    #[must_use]
    pub const fn weight_q4(self, ib: usize, pos: usize) -> i8 {
        let byte = self.qs[16 * ib + (pos & 15)];
        let idx = if pos < 16 { byte & 0x0f } else { byte >> 4 };
        KVALUES_IQ4NL[idx as usize]
    }

    /// Super-block scale decoded to IEEE-754 `f32`.
    #[must_use]
    pub fn d(self) -> f32 {
        f16_to_f32(self.d_f16)
    }

    /// Raw IEEE-754 binary16 super-block scale bits.
    #[must_use]
    pub const fn d_f16(self) -> u16 {
        self.d_f16
    }

    /// High 2 bits of all eight 6-bit sub-block scales.
    #[must_use]
    pub const fn scales_h(self) -> u16 {
        self.scales_h
    }

    /// Low 4 bits of all eight 6-bit sub-block scales (two per byte).
    #[must_use]
    pub const fn scales_l(&self) -> &[u8; 4] {
        &self.scales_l
    }

    /// Packed 4-bit `KVALUES_IQ4NL` lookup indices (256 weights in 128 bytes).
    #[must_use]
    pub const fn qs(&self) -> &[u8; 128] {
        &self.qs
    }

    /// Dequantizes all 256 weights in this super-block into `dst` (length must be `QK_K`).
    pub fn dequantize_into(self, dst: &mut [f32]) -> Result<(), QuantError> {
        if dst.len() != QK_K {
            return Err(QuantError::InvalidActivationLength {
                expected: QK_K,
                actual: dst.len(),
            });
        }
        let d = self.d();
        for ib in 0..SUB_BLOCKS_PER_SUPER {
            let dl = d * (self.sub_block_scale(ib) as f32);
            let base = ib * 32;
            for pos in 0..32 {
                dst[base + pos] = dl * f32::from(self.weight_q4(ib, pos));
            }
        }
        Ok(())
    }
}

/// Quantized 8-bit activation super-block (256 elements).
///
/// Every quantized element stays in `-127..=127` (never `-128`) to match the exact
/// signed byte-multiply contract used by SIMD and FPGA dot units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Q8KBlock {
    d: f32,
    qs: [i8; QK_K],
}

impl Q8KBlock {
    /// Returns a valid all-zero activation super-block (`d = 0.0`, all `qs = 0`).
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            d: 0.0,
            qs: [0i8; QK_K],
        }
    }

    /// Quantizes 256 `f32` activations into one `Q8KBlock` using round-half-to-even.
    pub fn quantize(input: &[f32]) -> Result<Self, QuantError> {
        if input.len() != QK_K {
            return Err(QuantError::InvalidActivationLength {
                expected: QK_K,
                actual: input.len(),
            });
        }
        let mut max_val = 0.0_f32;
        let mut amax = 0.0_f32;
        for &x in input {
            if !x.is_finite() {
                return Err(QuantError::NonFiniteInput);
            }
            let ax = x.abs();
            if ax > amax {
                amax = ax;
                max_val = x;
            }
        }
        if amax == 0.0 {
            return Ok(Self {
                d: 0.0,
                qs: [0i8; QK_K],
            });
        }
        let iscale = -127.0_f32 / max_val;
        let mut qs = [0i8; QK_K];
        for (dst, &x) in qs.iter_mut().zip(input.iter()) {
            let v = round_ties_to_even_i32(iscale * x).clamp(-127, 127);
            *dst = v as i8;
        }
        Ok(Self {
            d: 1.0_f32 / iscale,
            qs,
        })
    }

    /// Constructs a `Q8KBlock` from explicit scale and quantized values, rejecting `-128`.
    pub fn from_parts(d: f32, qs: [i8; QK_K]) -> Result<Self, QuantError> {
        if !d.is_finite() {
            return Err(QuantError::NonFiniteInput);
        }
        if qs.contains(&i8::MIN) {
            return Err(QuantError::ForbiddenMinActivation);
        }
        Ok(Self { d, qs })
    }

    #[must_use]
    pub const fn d(self) -> f32 {
        self.d
    }

    #[must_use]
    pub const fn qs(&self) -> &[i8; QK_K] {
        &self.qs
    }
}

/// Computes the exact 8-lane IQ4_XS x Q8_K row dot product.
///
/// The lane partition, integer sub-block scaling, fused multiply-add accumulation,
/// and final 8-lane horizontal tree sum reproduce the x86 AVX2 and FPGA reduction
/// order bit-for-bit.
pub fn vec_dot_iq4_xs_q8_k(
    weights: &[Iq4XsBlock],
    activations: &[Q8KBlock],
) -> Result<f32, QuantError> {
    if weights.len() != activations.len() || weights.is_empty() {
        return Err(QuantError::BlockCountMismatch {
            weights: weights.len(),
            activations: activations.len(),
        });
    }

    let mut accum = [0.0_f32; 8];
    for (w_blk, a_blk) in weights.iter().zip(activations.iter()) {
        let mut sumi1 = [0_i32; 8];
        let mut sumi2 = [0_i32; 8];
        for pair in 0..4 {
            let ib1 = pair * 2;
            let ib2 = ib1 + 1;
            let ls1 = w_blk.sub_block_scale(ib1);
            let ls2 = w_blk.sub_block_scale(ib2);
            for lane in 0..8 {
                let base1 = ib1 * 32 + lane * 4;
                let mut p1 = 0_i32;
                for k in 0..4 {
                    let w = i32::from(w_blk.weight_q4(ib1, lane * 4 + k));
                    let a = i32::from(a_blk.qs[base1 + k]);
                    p1 += w * a;
                }
                sumi1[lane] = sumi1[lane].wrapping_add(p1.wrapping_mul(ls1));

                let base2 = ib2 * 32 + lane * 4;
                let mut p2 = 0_i32;
                for k in 0..4 {
                    let w = i32::from(w_blk.weight_q4(ib2, lane * 4 + k));
                    let a = i32::from(a_blk.qs[base2 + k]);
                    p2 += w * a;
                }
                sumi2[lane] = sumi2[lane].wrapping_add(p2.wrapping_mul(ls2));
            }
        }
        let d4d8 = w_blk.d() * a_blk.d;
        for lane in 0..8 {
            let total = sumi1[lane].wrapping_add(sumi2[lane]);
            accum[lane] = d4d8.mul_add(total as f32, accum[lane]);
        }
    }

    Ok(hsum_float_8(accum))
}

/// Exact horizontal tree sum matching AVX2 `hsum_float_8`.
#[must_use]
pub fn hsum_float_8(x: [f32; 8]) -> f32 {
    let r0 = x[4] + x[0];
    let r1 = x[5] + x[1];
    let r2 = x[6] + x[2];
    let r3 = x[7] + x[3];
    let s0 = r0 + r2;
    let s1 = r1 + r3;
    s0 + s1
}

/// Exact IEEE-754 binary16 to binary32 conversion (including subnormals, infinities, NaNs).
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);

    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            let exp32 = (e + 127) as u32;
            sign | (exp32 << 23) | (m << 13)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign | (0xff << 23)
        } else {
            sign | (0xff << 23) | (frac << 13) | 0x0040_0000
        }
    } else {
        let exp32 = exp + (127 - 15);
        sign | (exp32 << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

/// Exact IEEE-754 binary32 to binary16 conversion using round-to-nearest-even.
#[must_use]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 0xff {
        if frac == 0 {
            return sign | 0x7c00;
        }
        let nan_payload = ((frac >> 13) as u16).max(1);
        return sign | 0x7e00 | nan_payload;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        // Subnormal f16 (including unbiased == -25 where (2^-25, 2^-24) rounds up to 0x0001).
        let mant = frac | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half = 1u32 << (shift - 1);
        let rem = mant & ((1u32 << shift) - 1);
        let mut rounded = mant >> shift;
        if rem > half || (rem == half && (rounded & 1) != 0) {
            rounded += 1;
        }
        return sign | (rounded as u16);
    }

    let exp16 = (unbiased + 15) as u32;
    let rem = frac & 0x1fff;
    let mut rounded = frac >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (rounded & 1) != 0) {
        rounded += 1;
        if rounded == 0x0400 {
            let next_exp = exp16 + 1;
            if next_exp >= 31 {
                return sign | 0x7c00;
            }
            return sign | ((next_exp as u16) << 10);
        }
    }
    sign | ((exp16 as u16) << 10) | (rounded as u16)
}

/// Exact bfloat16 to IEEE-754 binary32 conversion.
#[must_use]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// IEEE-754 binary32 to bfloat16 conversion using round-to-nearest-even; infinities stay
/// infinite and NaNs keep their sign and quiet bit.
#[must_use]
pub const fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = (bits >> 16) as u16 & 0x8000;
    let rest = bits & 0x7fff_ffff;
    if rest > 0x7f80_0000 {
        // NaN: keep the sign and the top of the payload, and force the quiet bit.
        return sign | 0x7fc0 | ((rest >> 16) as u16 & 0x007f);
    }
    // Round to nearest even: add the rounding bias plus the kept mantissa's low bit.
    let rounded = bits + 0x7fff + ((bits >> 16) & 1);
    (rounded >> 16) as u16
}

/// Quantizes `QK8_0` (32) finite floats into one `Q8_0` block (34 bytes: `f16` scale + 32 `i8`).
pub fn quantize_q8_0_block(src: &[f32], dst: &mut [u8]) -> Result<(), QuantError> {
    if src.len() != QK8_0 {
        return Err(QuantError::InvalidActivationLength {
            expected: QK8_0,
            actual: src.len(),
        });
    }
    if dst.len() != Q8_0_BLOCK_BYTES {
        return Err(QuantError::InvalidBlockLength {
            expected: Q8_0_BLOCK_BYTES,
            actual: dst.len(),
        });
    }
    let mut amax = 0.0_f32;
    for &x in src {
        if !x.is_finite() {
            return Err(QuantError::NonFiniteInput);
        }
        let ax = x.abs();
        if ax > amax {
            amax = ax;
        }
    }
    if amax == 0.0 {
        dst.fill(0);
        return Ok(());
    }
    let d = amax / 127.0_f32;
    let d_f16 = f32_to_f16(d);
    let d_eff = f16_to_f32(d_f16);
    if !d_eff.is_finite() {
        return Err(QuantError::NonFiniteInput);
    }
    if d_eff == 0.0 {
        dst.fill(0);
        return Ok(());
    }
    dst[0..2].copy_from_slice(&d_f16.to_le_bytes());
    let inv_d = 1.0_f32 / d_eff;
    for (q_dst, &x) in dst[2..Q8_0_BLOCK_BYTES].iter_mut().zip(src.iter()) {
        let q = round_ties_to_even_i32(x * inv_d).clamp(-127, 127) as i8;
        *q_dst = q as u8;
    }
    Ok(())
}

/// Dequantizes one `Q8_0` block (34 bytes) into `QK8_0` (32) floats.
pub fn dequantize_q8_0_block(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    if src.len() != Q8_0_BLOCK_BYTES {
        return Err(QuantError::InvalidBlockLength {
            expected: Q8_0_BLOCK_BYTES,
            actual: src.len(),
        });
    }
    if dst.len() != QK8_0 {
        return Err(QuantError::InvalidActivationLength {
            expected: QK8_0,
            actual: dst.len(),
        });
    }
    let d = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
    for (out, &qb) in dst.iter_mut().zip(&src[2..Q8_0_BLOCK_BYTES]) {
        *out = f32::from(qb as i8) * d;
    }
    Ok(())
}

/// Computes `dot(q, dequant(q8_0_blocks))` without heap allocation.
pub fn dot_q8_0_f32(query: &[f32], q8_0_bytes: &[u8]) -> Result<f32, QuantError> {
    if !query.len().is_multiple_of(QK8_0) {
        return Err(QuantError::InvalidActivationLength {
            expected: QK8_0,
            actual: query.len(),
        });
    }
    let nb = query.len() / QK8_0;
    let expected_bytes = nb * Q8_0_BLOCK_BYTES;
    if q8_0_bytes.len() != expected_bytes {
        return Err(QuantError::InvalidBlockLength {
            expected: expected_bytes,
            actual: q8_0_bytes.len(),
        });
    }
    let mut sum = 0.0_f32;
    for b in 0..nb {
        let blk = &q8_0_bytes[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        if !d.is_finite() {
            return Err(QuantError::NonFiniteInput);
        }
        let q_slice = &query[b * QK8_0..(b + 1) * QK8_0];
        let mut blk_acc = 0.0_f32;
        for (&qv, &kb) in q_slice.iter().zip(&blk[2..Q8_0_BLOCK_BYTES]) {
            blk_acc = qv.mul_add(f32::from(kb as i8), blk_acc);
        }
        sum = d.mul_add(blk_acc, sum);
        if !sum.is_finite() {
            return Err(QuantError::NonFiniteInput);
        }
    }
    Ok(sum)
}

/// Accumulates `dst[i] += weight * dequant(q8_0_bytes)[i]` without heap allocation.
pub fn mad_q8_0_f32(weight: f32, q8_0_bytes: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    if !dst.len().is_multiple_of(QK8_0) {
        return Err(QuantError::InvalidActivationLength {
            expected: QK8_0,
            actual: dst.len(),
        });
    }
    let nb = dst.len() / QK8_0;
    let expected_bytes = nb * Q8_0_BLOCK_BYTES;
    if q8_0_bytes.len() != expected_bytes {
        return Err(QuantError::InvalidBlockLength {
            expected: expected_bytes,
            actual: q8_0_bytes.len(),
        });
    }
    for b in 0..nb {
        let blk = &q8_0_bytes[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scale = weight * d;
        if !scale.is_finite() {
            return Err(QuantError::NonFiniteInput);
        }
        let out_slice = &mut dst[b * QK8_0..(b + 1) * QK8_0];
        for (out, &vb) in out_slice.iter_mut().zip(&blk[2..Q8_0_BLOCK_BYTES]) {
            let updated = scale.mul_add(f32::from(vb as i8), *out);
            if !updated.is_finite() {
                return Err(QuantError::NonFiniteInput);
            }
            *out = updated;
        }
    }
    Ok(())
}

#[inline]
fn round_ties_to_even_i32(x: f32) -> i32 {
    x.round_ties_even() as i32
}

/// Quantization and dot-product validation errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantError {
    InvalidBlockLength { expected: usize, actual: usize },
    InvalidActivationLength { expected: usize, actual: usize },
    BlockCountMismatch { weights: usize, activations: usize },
    NonFiniteInput,
    ForbiddenMinActivation,
    NoReferenceDot(QuantType),
}

impl fmt::Display for QuantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBlockLength { expected, actual } => {
                write!(f, "expected {expected} block bytes, got {actual}")
            }
            Self::InvalidActivationLength { expected, actual } => {
                write!(f, "expected {expected} activation values, got {actual}")
            }
            Self::BlockCountMismatch {
                weights,
                activations,
            } => write!(
                f,
                "super-block mismatch: weights={weights}, activations={activations}"
            ),
            Self::NonFiniteInput => write!(f, "non-finite float input"),
            Self::ForbiddenMinActivation => {
                write!(f, "Q8_K activation cannot contain -128")
            }
            Self::NoReferenceDot(qtype) => {
                write!(f, "{qtype:?} has no ggml reference dot product")
            }
        }
    }
}

impl std::error::Error for QuantError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_conversion_rounds_and_round_trips() {
        assert_eq!(f32_to_bf16(0.0), 0x0000);
        assert_eq!(f32_to_bf16(-0.0), 0x8000);
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(f32_to_bf16(-1.0), 0xbf80);
        assert_eq!(f32_to_bf16(f32::INFINITY), 0x7f80);
        assert_eq!(f32_to_bf16(f32::NEG_INFINITY), 0xff80);
        assert_eq!(f32_to_bf16(f32::NAN) & 0x7fc0, 0x7fc0);
        // Round to nearest even: the kept mantissa's low bit breaks exact ties, and values
        // between two bf16 midpoints round by proximity alone.
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_0001)), 0x3f80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f7f_ffff)), 0x3f80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f7f_7fff)), 0x3f7f);
        // Every finite or infinite bf16 value round-trips exactly through f32.
        for bits in [0u16, 1, 0x0080, 0x3f80, 0xbf80, 0x7f80, 0xff80, 0x7f7f] {
            assert_eq!(f32_to_bf16(bf16_to_f32(bits)), bits);
        }
    }

    #[test]
    fn bf16_ties_round_to_even_and_nan_keeps_sign_and_payload() {
        // Exact midpoints of the 0x3f80 / 0x3f81 bf16 pair: the even neighbor stays, the odd
        // one rounds up, and the neighbors on either side of the midpoint go their ways.
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_7fff)), 0x3f80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_8001)), 0x3f81);
        // Negative NaN: the sign bit survives alongside the forced quiet bit.
        assert_eq!(f32_to_bf16(f32::from_bits(0xffc0_0001)), 0xffc0);
        assert_eq!(f32_to_bf16(f32::from_bits(0xff80_0001)), 0xffc0);
        // A signaling NaN keeps the top of its payload above the quiet bit.
        assert_eq!(f32_to_bf16(f32::from_bits(0x7f8a_0000)), 0x7fca);
        assert_eq!(f32_to_bf16(f32::from_bits(0x7fff_ffff)) & 0x8000, 0);
    }

    #[test]
    fn f16_conversion_handles_normal_zero_and_subnormal() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        // Smallest positive subnormal: 2^-24
        assert_eq!(f16_to_f32(0x0001), 2.0_f32.powi(-24));

        // Round-trip f32 -> f16 -> f32 for exact f16 values and edge cases.
        for &bits in &[
            0x0000u16, 0x8000, 0x3c00, 0xbc00, 0x3800, 0x0001, 0x7bff, 0x7c00,
        ] {
            let v = f16_to_f32(bits);
            assert_eq!(f32_to_f16(v), bits, "failed roundtrip for 0x{bits:04x}");
        }
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xbf80), -1.0);

        // Subnormal halfway boundary: 2^-25 ties to even (0x0000); strictly above rounds to 0x0001.
        assert_eq!(f32_to_f16(2.0_f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16(2.0_f32.powi(-25) * 1.0001), 0x0001);
        assert_eq!(f32_to_f16(-2.0_f32.powi(-25) * 1.0001), 0x8001);
    }

    #[test]
    fn q8_0_rejects_f16_scale_overflow_without_mutating_dst() {
        let huge = [1.0e8_f32; QK8_0];
        let sentinel = [0x5au8; Q8_0_BLOCK_BYTES];
        let mut dst = sentinel;
        assert_eq!(
            quantize_q8_0_block(&huge, &mut dst),
            Err(QuantError::NonFiniteInput)
        );
        assert_eq!(dst, sentinel);
    }

    #[test]
    fn q8_0_roundtrip_and_dot_match_reference() -> Result<(), QuantError> {
        let mut src = [0.0_f32; QK8_0];
        let mut q = [0.0_f32; QK8_0];
        for i in 0..QK8_0 {
            src[i] = ((i as f32) - 16.0) * 0.125;
            q[i] = ((i as f32) * 0.07).sin();
        }
        let mut blk = [0u8; Q8_0_BLOCK_BYTES];
        quantize_q8_0_block(&src, &mut blk)?;
        let mut dec = [0.0_f32; QK8_0];
        dequantize_q8_0_block(&blk, &mut dec)?;
        for (&a, &b) in src.iter().zip(dec.iter()) {
            assert!((a - b).abs() < 0.02, "q8_0 error too high: {a} vs {b}");
        }
        let exact_dot: f32 = q.iter().zip(dec.iter()).map(|(a, b)| a * b).sum();
        let fast_dot = dot_q8_0_f32(&q, &blk)?;
        assert!((exact_dot - fast_dot).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn iq4_xs_roundtrip_and_deterministic_dot() -> Result<(), QuantError> {
        let mut qs = [0u8; 128];
        for (i, b) in qs.iter_mut().enumerate() {
            *b = (((i * 7) & 0x0f) as u8) | ((((i * 11 + 3) & 0x0f) as u8) << 4);
        }
        // d = 1.0 (0x3c00), scales = +1 across all 8 sub-blocks (ls = 33 = 0b10_0001)
        let block = Iq4XsBlock::from_parts(0x3c00, 0xaaaa, [0x11, 0x11, 0x11, 0x11], qs);
        let decoded = Iq4XsBlock::from_le_bytes(&block.to_le_bytes())?;
        assert_eq!(decoded, block);
        for ib in 0..SUB_BLOCKS_PER_SUPER {
            assert_eq!(decoded.sub_block_scale(ib), 1);
        }

        let mut act = [0.0_f32; QK_K];
        for (i, v) in act.iter_mut().enumerate() {
            *v = ((i as f32) - 128.0) * 0.01;
        }
        let q8 = Q8KBlock::quantize(&act)?;
        let dot_a = vec_dot_iq4_xs_q8_k(&[block], &[q8])?;
        let dot_b = vec_dot_iq4_xs_q8_k(&[decoded], &[q8])?;
        assert_eq!(dot_a.to_bits(), dot_b.to_bits());
        assert!(dot_a.is_finite());
        Ok(())
    }

    #[test]
    fn rejects_i8_min_in_q8_k() {
        let mut qs = [0i8; QK_K];
        qs[5] = i8::MIN;
        assert_eq!(
            Q8KBlock::from_parts(1.0, qs),
            Err(QuantError::ForbiddenMinActivation)
        );
    }
}
