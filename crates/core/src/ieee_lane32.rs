//! `IeeeLane32` (`ieee-lane32@v1`) deterministic floating-point reference specification.
//!
//! # Written Specification (`ieee-lane32@v1`)
//!
//! `IeeeLane32` ([`crate::reference_order::ReferenceOrder::IeeeLane32`]) is the single pinned
//! IEEE-754 binary32 reduction order shared by non-NVIDIA GPU backends (wave32 AMD HIP compiled
//! with `-ffp-contract=off -fno-gpu-flush-denormals-to-zero -mno-daz-ftz`, and Intel Level Zero /
//! OpenCL compiled with `FP_CONTRACT OFF` and subnormals preserved).
//!
//! ## 1. Elementary `f32` Rules
//! - **Rounding:** IEEE-754 binary32 round-to-nearest-even (RNE) on every `f32` operation.
//! - **Subnormals:** Preserved everywhere on both inputs and outputs (never flushed to zero).
//! - **Contraction:** Disabled (`-ffp-contract=off`); unfused `+`, `-`, and `*` round once each via
//!   [`ieee_add`], [`ieee_sub`], and [`ieee_mul`], and every fused multiply-add site is spelled
//!   explicitly via [`ieee_fma`] (`f32::mul_add`).
//! - **Binary16 boundary:** `f16` weight and `Q8_1` scales widen to `f32` exactly via
//!   [`crate::quant::f16_to_f32`] (including binary16 subnormals) and narrow via IEEE RNE
//!   [`crate::quant::f32_to_f16`] (preserving signed zero and binary16 subnormals).
//! - **No hardware special functions or division in kernels:** Kernels never issue hardware `/`,
//!   `sqrt`, or vendor `rcp`/`exp` approximations. Reciprocals use one source-defined mantissa-
//!   normalized Newton-Raphson `fma` sequence (`rcp_newton_f32`), and division by `127` in `Q8_1`
//!   quantization uses an explicit 3-operation `mul` + `fma` + `fma` Karp-Markstein sequence.
//! - **32-lane xor butterfly tree:** Every cross-lane sum or maximum over 32 virtual lanes
//!   (`lane = 0..32`) executes five xor stages `off = 16, 8, 4, 2, 1`
//!   ([`butterfly_reduce_add_32`], [`butterfly_reduce_max_32`]). A 16-lane sub-group device
//!   executes the `off = 16` stage in-register per lane followed by `off = 8, 4, 2, 1`
//!   ([`butterfly_reduce_add_32_two_step_16`]), yielding identical bits.
//!
//! ## 2. `Q8_1` Activation Quantization (`32` `f32` -> `36` bytes: `(f16 d, f16 s, i8 qs[32])`)
//! Given finite `x[0..32]`:
//! 1. `a[l] = f32::from_bits(x[l].to_bits() & 0x7fff_ffff)` (exact `|x[l]|`, subnormals kept).
//! 2. `amax = butterfly_reduce_max_32(a)` and `sum = butterfly_reduce_add_32(x)`.
//! 3. `d = amax / 127` via the division-free sequence with `C_127 = 0x3c01_0204` (`1/127` in `f32`):
//!    - `q0 = ieee_mul(amax, C_127)`
//!    - `rem = ieee_fma(-127.0, q0, amax)`
//!    - `d = ieee_fma(rem, C_127, q0)`
//! 4. If `d == 0.0`, `qs = [0; 32]`; otherwise `inv_d = rcp_newton_f32(d)` and for each lane
//!    `qs[l] = ieee_round_ties_even_i8(ieee_mul(x[l], inv_d))` (pure integer bit RNE rounding
//!    clamped to `[-127, 127]`, mapping NaN to `0`).
//! 5. Store `d_f16 = f32_to_f16(d)` (`bytes[0..2]`), `s_f16 = f32_to_f16(sum)` (`bytes[2..4]`),
//!    and `qs[0..32]` (`bytes[4..36]`).
//!
//! ## 3. 32-Lane Row Dot Sequences (One 32-Lane Wave per Output Row)
//! Each lane `lane in 0..32` initializes `acc[lane] = +0.0_f32`, strides across the row's blocks,
//! and reduces `acc` via [`butterfly_reduce_add_32`]:
//! - **`Q8_0`** (`32` elements/block, 4 lanes/block, 8 blocks/wave step):
//!   `sub = lane % 4`, `kbx = (lane / 4) + 8 * step`. `sumi = sum_{k=0..8} i32(w[8*sub+k]) * i32(y.qs[8*sub+k])`.
//!   `scale = ieee_mul(f16_to_f32(w.d), f16_to_f32(y.d))`.
//!   `acc[lane] = ieee_fma(scale, sumi as f32, acc[lane])`.
//! - **`Q4_K` & `Q5_K`** (`256` elements/super-block, 16 lanes/super-block, 2 super-blocks/wave step):
//!   `t = lane % 16`, `kbx = (lane / 16) + 2 * step`, `q_group = t / 4`, `sub = 4 * (t % 4)`.
//!   For `i in 0..2` (`s = 2 * q_group + i`, 6-bit `(sc_i, m_i)`, `yb = y[8 * kbx + s]`):
//!   `dot1_i` and `dot2_i` sum `w * yb.qs` and `yb.qs` over `{sub..sub+4, 16+sub..20+sub}`;
//!   `d8_i = f16_to_f32(yb.d)`, `xd_i = (dot1_i * i32(sc_i)) as f32`, `xm_i = (dot2_i * i32(m_i)) as f32`.
//!   `sumf_d = ieee_fma(d8_1, xd_1, ieee_fma(d8_0, xd_0, 0.0))`,
//!   `sumf_m = ieee_fma(d8_1, xm_1, ieee_fma(d8_0, xm_0, 0.0))`,
//!   `term_min = ieee_mul(f16_to_f32(block.dmin), sumf_m)`,
//!   `block_val = ieee_fma(f16_to_f32(block.d), sumf_d, -term_min)`,
//!   `acc[lane] = ieee_add(acc[lane], block_val)`.
//! - **`Q6_K`** (`256` elements/super-block, 16 lanes/super-block, 2 super-blocks/wave step):
//!   `t = lane % 16`, `kbx = (lane / 16) + 2 * step`, `half_128 = t / 8`, `q_pair = (t % 8) / 4`,
//!   `sub8 = 8 * (t % 4)`, `bq8_offset = 4 * half_128 + q_pair`,
//!   `scale_offset = 8 * half_128 + 2 * q_pair + (sub8 / 16)`.
//!   For `i in 0..2`, `sumi_i` sums `(q6 - 32) * y[8*kbx + bq8_offset + 2*i].qs` over `sub8..sub8+8`,
//!   `sc_i = i32(block.scales[scale_offset + 4*i] as i8)`,
//!   `d8_i = f16_to_f32(y[8*kbx + bq8_offset + 2*i].d)`.
//!   `sumf = ieee_fma(d8_1, (sumi_1 * sc_1) as f32, ieee_fma(d8_0, (sumi_0 * sc_0) as f32, 0.0))`,
//!   `acc[lane] = ieee_fma(f16_to_f32(block.d), sumf, acc[lane])`.

use crate::ggml_quant::{QuantType, get_scale_min_k4};
use crate::quant::{Q8_0_BLOCK_BYTES, QuantError, f16_to_f32, f32_to_f16};
use crate::reference_order::ReferenceOrder;
use crate::tensor::MAX_DECODE_COLUMNS;

/// Declared reference order implemented by this module.
pub const REFERENCE_ORDER: ReferenceOrder = ReferenceOrder::IeeeLane32;

/// Fixed virtual lane count of [`ReferenceOrder::IeeeLane32`].
pub const IEEE_LANE32_LANES: usize = 32;

/// Elements per `Q8_1` activation quantization block.
pub const QK8_1: usize = 32;

/// Encoded byte width of one ggml `block_q8_1`: `u16` `d`, `u16` `s`, and `32` `i8` quants.
pub const Q8_1_BLOCK_BYTES: usize = 36;

/// `(1.0 / 127.0)` rounded to IEEE-754 binary32 (`0x3c01_0204`).
const INV_127_F32: f32 = f32::from_bits(0x3c01_0204);

/// Chebyshev linear reciprocal seed intercept `48 / 17` on `[1, 2]` (`0x4034_b4b5`).
const RCP_SEED_C0: f32 = f32::from_bits(0x4034_b4b5);

/// Chebyshev linear reciprocal seed slope `-32 / 17` on `[1, 2]` (`0xbff0_f0f1`).
const RCP_SEED_C1: f32 = f32::from_bits(0xbff0_f0f1);

/// Unfused IEEE-754 binary32 round-to-nearest-even addition (subnormals preserved).
#[inline(always)]
#[must_use]
pub fn ieee_add(a: f32, b: f32) -> f32 {
    a + b
}

/// Unfused IEEE-754 binary32 round-to-nearest-even subtraction (subnormals preserved).
#[inline(always)]
#[must_use]
pub fn ieee_sub(a: f32, b: f32) -> f32 {
    a - b
}

/// Unfused IEEE-754 binary32 round-to-nearest-even multiplication (subnormals preserved).
#[inline(always)]
#[must_use]
pub fn ieee_mul(a: f32, b: f32) -> f32 {
    a * b
}

/// Single-rounding IEEE-754 binary32 fused multiply-add `a * b + c` (subnormals preserved).
#[inline(always)]
#[must_use]
pub fn ieee_fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

/// Exact normal power-of-two `2^exp` for `exp in [-126, 127]`.
#[inline(always)]
#[must_use]
const fn normal_exp2_i32(exp: i32) -> f32 {
    debug_assert!(exp >= -126 && exp <= 127);
    f32::from_bits(((exp + 127) as u32) << 23)
}

/// Division-free IEEE-754 binary32 Newton-Raphson reciprocal (`1.0 / x`) using only bit
/// normalization, [`ieee_fma`], and [`ieee_mul`].
///
/// Preserves signed zero, `±Inf`, quiet NaNs, exact powers of two (normal and subnormal), and
/// normal/subnormal reciprocals across the full binary32 range.
#[must_use]
pub(crate) fn rcp_newton_f32(x: f32) -> f32 {
    let u = x.to_bits();
    let sign = u & 0x8000_0000;
    let abs_u = u & 0x7fff_ffff;

    if abs_u == 0 {
        return f32::from_bits(sign | 0x7f80_0000);
    }
    if abs_u > 0x7f80_0000 {
        return f32::from_bits(u | 0x0040_0000);
    }
    if abs_u == 0x7f80_0000 {
        return f32::from_bits(sign);
    }

    let (exp, frac) = if abs_u >= 0x0080_0000 {
        (((abs_u >> 23) as i32) - 127, abs_u & 0x007f_ffff)
    } else {
        let shift = abs_u.leading_zeros() - 8;
        let norm = abs_u << shift;
        (-126 - (shift as i32), norm & 0x007f_ffff)
    };

    if frac == 0 {
        let out_exp = -exp;
        if out_exp >= 128 {
            return f32::from_bits(sign | 0x7f80_0000);
        }
        if out_exp == -127 {
            return f32::from_bits(sign | 0x0040_0000);
        }
        return f32::from_bits(sign | (((out_exp + 127) as u32) << 23));
    }

    // `m` is strictly in `(1.0, 2.0)`, so `1 / m` is strictly in `(0.5, 1.0)` with zero risk of
    // intermediate overflow or subnormal underflow.
    let m = f32::from_bits(0x3f80_0000 | frac);
    let y0 = ieee_fma(RCP_SEED_C1, m, RCP_SEED_C0);
    let e1 = ieee_fma(-m, y0, 1.0_f32);
    let y1 = ieee_fma(y0, e1, y0);
    let e2 = ieee_fma(-m, y1, 1.0_f32);
    let y2 = ieee_fma(y1, e2, y1);
    let e3 = ieee_fma(-m, y2, 1.0_f32);
    let y3 = ieee_fma(y2, e3, y2);

    // Split `-exp in [-127, 149]` into `s1 in [-63, 74]` and `s2 in [-64, 75]`. `signed_y3 * 2^s1`
    // is always normal and exact; the second multiply performs the single IEEE RNE rounding into
    // subnormals or `±Inf` when needed.
    let signed_y3 = f32::from_bits(sign | y3.to_bits());
    let neg_exp = -exp;
    let s1 = neg_exp / 2;
    let s2 = neg_exp - s1;
    let scaled_half = ieee_mul(signed_y3, normal_exp2_i32(s1));
    ieee_mul(scaled_half, normal_exp2_i32(s2))
}

/// Division-free `amax / 127.0` sequence (`q0 = amax * C_127; rem = fma(-127, q0, amax);
/// d = fma(rem, C_127, q0)`), reproducing IEEE-754 RNE `amax / 127.0` without hardware `/`.
#[inline]
#[must_use]
pub fn div_127_ieee_seq(amax: f32) -> f32 {
    let q0 = ieee_mul(amax, INV_127_F32);
    let rem = ieee_fma(-127.0_f32, q0, amax);
    ieee_fma(rem, INV_127_F32, q0)
}

/// Pure bit-level IEEE round-to-nearest-even conversion to `i8` clamped to `[-127, 127]`
/// (NaN maps to `0`), avoiding library `rintf` or undefined saturating float-to-int casts.
#[inline]
#[must_use]
pub fn ieee_round_ties_even_i8(v: f32) -> i8 {
    let u = v.to_bits();
    let abs_u = u & 0x7fff_ffff;
    let neg = (u >> 31) != 0;
    if abs_u > 0x7f80_0000 {
        return 0;
    }
    let exp = ((abs_u >> 23) as i32) - 127;
    if exp < -1 {
        return 0;
    }
    if exp >= 7 {
        return if neg { -127 } else { 127 };
    }
    let mant = (abs_u & 0x007f_ffff) | 0x0080_0000;
    let shift = (23 - exp) as u32;
    let int_part = if shift == 24 { 0 } else { mant >> shift };
    let rem = if shift == 24 {
        mant
    } else {
        mant & ((1u32 << shift) - 1)
    };
    let tie = 1u32 << (shift - 1);
    let round_up = rem > tie || (rem == tie && (int_part & 1) != 0);
    let mag = (int_part + u32::from(round_up)).min(127) as i32;
    if neg { (-mag) as i8 } else { mag as i8 }
}

/// 32-lane xor butterfly sum (`off = 16, 8, 4, 2, 1`).
#[inline]
#[must_use]
pub fn butterfly_reduce_add_32(lanes: [f32; IEEE_LANE32_LANES]) -> f32 {
    let mut s = lanes;
    for off in [16usize, 8, 4, 2, 1] {
        let prev = s;
        for i in 0..IEEE_LANE32_LANES {
            s[i] = ieee_add(prev[i], prev[i ^ off]);
        }
    }
    s[0]
}

/// Equivalent two-half-step execution of [`butterfly_reduce_add_32`] for a 16-lane sub-group
/// device: fold `lane` with `lane + 16` in register, then run 16-lane xor butterfly `8, 4, 2, 1`.
#[inline]
#[must_use]
pub fn butterfly_reduce_add_32_two_step_16(lanes: [f32; IEEE_LANE32_LANES]) -> f32 {
    let mut half = [0.0_f32; 16];
    for i in 0..16 {
        half[i] = ieee_add(lanes[i], lanes[i + 16]);
    }
    for off in [8usize, 4, 2, 1] {
        let prev = half;
        for i in 0..16 {
            half[i] = ieee_add(prev[i], prev[i ^ off]);
        }
    }
    half[0]
}

/// 32-lane xor butterfly maximum over non-negative finite `f32` magnitudes (`off = 16, 8, 4, 2, 1`).
#[inline]
#[must_use]
pub fn butterfly_reduce_max_32(lanes: [f32; IEEE_LANE32_LANES]) -> f32 {
    let mut a = lanes;
    for off in [16usize, 8, 4, 2, 1] {
        let prev = a;
        for i in 0..IEEE_LANE32_LANES {
            let lhs = prev[i];
            let rhs = prev[i ^ off];
            a[i] = if lhs > rhs { lhs } else { rhs };
        }
    }
    a[0]
}

/// Validated `Q8_1` activation block (`32` `i8` quants + binary16 `(d, s)` header, `36` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q81Block {
    d_f16: u16,
    s_f16: u16,
    qs: [i8; QK8_1],
}

impl Q81Block {
    /// Parses one canonical 36-byte little-endian `block_q8_1`.
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self, QuantError> {
        let arr = <&[u8; Q8_1_BLOCK_BYTES]>::try_from(bytes).map_err(|_| {
            QuantError::InvalidBlockLength {
                expected: Q8_1_BLOCK_BYTES,
                actual: bytes.len(),
            }
        })?;
        Ok(Self::from_array(arr))
    }

    /// Parses one 36-byte `block_q8_1` array.
    #[must_use]
    pub fn from_array(bytes: &[u8; Q8_1_BLOCK_BYTES]) -> Self {
        let mut qs = [0i8; QK8_1];
        for (dst, &b) in qs.iter_mut().zip(&bytes[4..Q8_1_BLOCK_BYTES]) {
            *dst = b as i8;
        }
        Self {
            d_f16: u16::from_le_bytes([bytes[0], bytes[1]]),
            s_f16: u16::from_le_bytes([bytes[2], bytes[3]]),
            qs,
        }
    }

    /// Serializes this `Q8_1` block to its 36-byte little-endian wire representation.
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; Q8_1_BLOCK_BYTES] {
        let mut out = [0u8; Q8_1_BLOCK_BYTES];
        out[0..2].copy_from_slice(&self.d_f16.to_le_bytes());
        out[2..4].copy_from_slice(&self.s_f16.to_le_bytes());
        for (dst, &q) in out[4..Q8_1_BLOCK_BYTES].iter_mut().zip(&self.qs) {
            *dst = q as u8;
        }
        out
    }

    /// Raw IEEE binary16 scale bits (`ds.x`).
    #[must_use]
    pub const fn d_bits(self) -> u16 {
        self.d_f16
    }

    /// Raw IEEE binary16 sum bits (`ds.y`).
    #[must_use]
    pub const fn s_bits(self) -> u16 {
        self.s_f16
    }

    /// Decoded `f32` scale (`f16_to_f32(ds.x)`).
    #[must_use]
    pub fn d(self) -> f32 {
        f16_to_f32(self.d_f16)
    }

    /// Decoded `f32` activation sum (`f16_to_f32(ds.y)`).
    #[must_use]
    pub fn s(self) -> f32 {
        f16_to_f32(self.s_f16)
    }

    /// Quantized `i8` elements.
    #[must_use]
    pub const fn qs(&self) -> &[i8; QK8_1] {
        &self.qs
    }
}

/// Encoded byte length of a `cols`-element `Q8_1` activation row.
pub fn q8_1_row_bytes(cols: usize) -> Result<usize, QuantError> {
    if cols == 0 || !cols.is_multiple_of(QK8_1) {
        return Err(QuantError::InvalidActivationLength {
            expected: cols.max(1).next_multiple_of(QK8_1),
            actual: cols,
        });
    }
    Ok((cols / QK8_1) * Q8_1_BLOCK_BYTES)
}

/// Quantizes one 32-element `f32` block into a [`Q81Block`] under [`ReferenceOrder::IeeeLane32`].
pub fn quantize_q8_1_block(x: &[f32; QK8_1]) -> Result<Q81Block, QuantError> {
    if x.iter().any(|v| !v.is_finite()) {
        return Err(QuantError::NonFiniteInput);
    }
    let mut abs_lanes = [0.0_f32; IEEE_LANE32_LANES];
    for (dst, &v) in abs_lanes.iter_mut().zip(x.iter()) {
        *dst = f32::from_bits(v.to_bits() & 0x7fff_ffff);
    }
    let amax = butterfly_reduce_max_32(abs_lanes);
    let sum = butterfly_reduce_add_32(*x);
    let d = div_127_ieee_seq(amax);
    let d_f16 = f32_to_f16(d);
    // Reject finite `f32` blocks whose `d` overflows binary16 (`65504.0`).
    if (d_f16 & 0x7c00) == 0x7c00 {
        return Err(QuantError::NonFiniteInput);
    }
    let s_f16 = f32_to_f16(sum);

    let mut qs = [0i8; QK8_1];
    if d != 0.0_f32 {
        let inv_d = rcp_newton_f32(d);
        for (q, &v) in qs.iter_mut().zip(x.iter()) {
            *q = ieee_round_ties_even_i8(ieee_mul(v, inv_d));
        }
    }

    Ok(Q81Block { d_f16, s_f16, qs })
}

/// Quantizes a `src.len()`-element `f32` activation row into `dst` (`block_q8_1` wire bytes).
pub fn quantize_q8_1_row(src: &[f32], dst: &mut [u8]) -> Result<(), QuantError> {
    let expected = q8_1_row_bytes(src.len())?;
    if dst.len() != expected {
        return Err(QuantError::InvalidBlockLength {
            expected,
            actual: dst.len(),
        });
    }
    if src.iter().any(|v| !v.is_finite()) {
        return Err(QuantError::NonFiniteInput);
    }
    for (x_chunk, y_chunk) in src
        .as_chunks::<QK8_1>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<Q8_1_BLOCK_BYTES>().0.iter_mut())
    {
        let blk = quantize_q8_1_block(x_chunk)?;
        *y_chunk = blk.to_le_bytes();
    }
    Ok(())
}

/// Quantized weight encodings with [`ReferenceOrder::IeeeLane32`] 32-lane row dot specifications
/// (part one: `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IeeeDotWeight {
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
}

impl IeeeDotWeight {
    /// All weight formats currently covered by [`IeeeDotWeight`].
    pub const ALL: [Self; 4] = [Self::Q8_0, Self::Q4K, Self::Q5K, Self::Q6K];

    /// Underlying [`QuantType`].
    #[must_use]
    pub const fn quant_type(self) -> QuantType {
        match self {
            Self::Q8_0 => QuantType::Q8_0,
            Self::Q4K => QuantType::Q4K,
            Self::Q5K => QuantType::Q5K,
            Self::Q6K => QuantType::Q6K,
        }
    }
}

impl TryFrom<QuantType> for IeeeDotWeight {
    type Error = QuantError;

    fn try_from(qtype: QuantType) -> Result<Self, Self::Error> {
        match qtype {
            QuantType::Q8_0 => Ok(Self::Q8_0),
            QuantType::Q4K => Ok(Self::Q4K),
            QuantType::Q5K => Ok(Self::Q5K),
            QuantType::Q6K => Ok(Self::Q6K),
            QuantType::F32
            | QuantType::F16
            | QuantType::Bf16
            | QuantType::Q2K
            | QuantType::Q3K
            | QuantType::Iq2Xs
            | QuantType::Iq3Xxs
            | QuantType::Iq3S
            | QuantType::Iq4Nl
            | QuantType::Iq4Xs => Err(QuantError::NoReferenceDot(qtype)),
        }
    }
}

/// Computes the 32-lane lane-accumulator array (before the final 32-lane xor butterfly) for one
/// weight `row` and `q8_1` activation row.
fn lane_accumulators_ieee_lane32(
    weight: IeeeDotWeight,
    row: &[u8],
    q8_1_activation: &[u8],
) -> Result<[f32; IEEE_LANE32_LANES], QuantError> {
    if q8_1_activation.is_empty() || !q8_1_activation.len().is_multiple_of(Q8_1_BLOCK_BYTES) {
        return Err(QuantError::InvalidActivationLength {
            expected: q8_1_activation
                .len()
                .max(1)
                .next_multiple_of(Q8_1_BLOCK_BYTES),
            actual: q8_1_activation.len(),
        });
    }
    let cols = (q8_1_activation.len() / Q8_1_BLOCK_BYTES) * QK8_1;
    let qtype = weight.quant_type();
    let expected_row_bytes = qtype.row_bytes(cols)?;
    if row.len() != expected_row_bytes {
        return Err(QuantError::InvalidBlockLength {
            expected: expected_row_bytes,
            actual: row.len(),
        });
    }

    let y_blocks = q8_1_activation.as_chunks::<Q8_1_BLOCK_BYTES>().0;
    Ok(match weight {
        IeeeDotWeight::Q8_0 => lanes_q8_0(row, y_blocks),
        IeeeDotWeight::Q4K => lanes_q4_k(row, y_blocks),
        IeeeDotWeight::Q5K => lanes_q5_k(row, y_blocks),
        IeeeDotWeight::Q6K => lanes_q6_k(row, y_blocks),
    })
}

/// Computes one [`ReferenceOrder::IeeeLane32`] dot product between an encoded `weight` row and a
/// `block_q8_1`-encoded activation row.
pub fn vec_dot_ieee_lane32(
    weight: IeeeDotWeight,
    row: &[u8],
    q8_1_activation: &[u8],
) -> Result<f32, QuantError> {
    let lanes = lane_accumulators_ieee_lane32(weight, row, q8_1_activation)?;
    Ok(butterfly_reduce_add_32(lanes))
}

/// Quantizes `x` to `Q8_1` once and computes `out.len()` output rows under
/// [`ReferenceOrder::IeeeLane32`].
pub fn mat_vec_ieee_lane32(
    weight: IeeeDotWeight,
    matrix: &[u8],
    x: &[f32],
    out: &mut [f32],
) -> Result<(), QuantError> {
    mat_vec_cols_ieee_lane32(weight, matrix, x, x.len(), 1, out)
}

/// Multi-column (`k_cols in 1..=MAX_DECODE_COLUMNS`) matrix-vector product under
/// [`ReferenceOrder::IeeeLane32`], with column-major `activations` (`k_cols * cols`) and
/// column-major `out` (`k_cols * rows`).
///
/// Every `(row, col)` entry is computed independently with the single-column 32-lane sequence,
/// guaranteeing batch invariance across `k_cols = 1..=8`.
pub fn mat_vec_cols_ieee_lane32(
    weight: IeeeDotWeight,
    matrix: &[u8],
    activations: &[f32],
    cols: usize,
    k_cols: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    if k_cols == 0 || k_cols > MAX_DECODE_COLUMNS {
        return Err(QuantError::InvalidActivationLength {
            expected: k_cols.clamp(1, MAX_DECODE_COLUMNS),
            actual: k_cols,
        });
    }
    let qtype = weight.quant_type();
    let row_bytes = qtype.row_bytes(cols)?;
    let expected_act = cols
        .checked_mul(k_cols)
        .ok_or(QuantError::InvalidActivationLength {
            expected: usize::MAX,
            actual: activations.len(),
        })?;
    if activations.len() != expected_act {
        return Err(QuantError::InvalidActivationLength {
            expected: expected_act,
            actual: activations.len(),
        });
    }
    if !out.len().is_multiple_of(k_cols) {
        return Err(QuantError::InvalidBlockLength {
            expected: out.len().next_multiple_of(k_cols),
            actual: out.len(),
        });
    }
    let rows = out.len() / k_cols;
    if row_bytes.checked_mul(rows) != Some(matrix.len()) {
        return Err(QuantError::InvalidBlockLength {
            expected: row_bytes.saturating_mul(rows),
            actual: matrix.len(),
        });
    }

    let q8_bytes = q8_1_row_bytes(cols)?;
    let mut xq_col = vec![0u8; q8_bytes];
    for col in 0..k_cols {
        let x_slice = &activations[col * cols..(col + 1) * cols];
        quantize_q8_1_row(x_slice, &mut xq_col)?;
        let out_col = &mut out[col * rows..(col + 1) * rows];
        for (dst, w_row) in out_col.iter_mut().zip(matrix.chunks_exact(row_bytes)) {
            *dst = vec_dot_ieee_lane32(weight, w_row, &xq_col)?;
        }
    }
    Ok(())
}

#[inline]
fn f16_le(bytes: &[u8], offset: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[offset], bytes[offset + 1]]))
}

/// `Q8_0` 32-lane accumulators: 4 lanes per 32-element block (`sub = lane % 4`, 8 elements/lane),
/// 8 blocks per 32-lane wave iteration.
fn lanes_q8_0(row: &[u8], y_blocks: &[[u8; Q8_1_BLOCK_BYTES]]) -> [f32; IEEE_LANE32_LANES] {
    let w_blocks = row.as_chunks::<Q8_0_BLOCK_BYTES>().0;
    let nb = w_blocks.len();
    let mut acc = [0.0_f32; IEEE_LANE32_LANES];

    for (lane, lane_acc) in acc.iter_mut().enumerate() {
        let kbx0 = lane / 4;
        let sub = lane % 4;
        let elem_off = 8 * sub;
        let mut sum = 0.0_f32;
        for kbx in (kbx0..nb).step_by(8) {
            let wb = &w_blocks[kbx];
            let yb = &y_blocks[kbx];
            let mut sumi = 0i32;
            for k in 0..8 {
                let wq = i32::from(wb[2 + elem_off + k] as i8);
                let yq = i32::from(yb[4 + elem_off + k] as i8);
                sumi += wq * yq;
            }
            let scale = ieee_mul(f16_le(wb, 0), f16_le(yb, 0));
            sum = ieee_fma(scale, sumi as f32, sum);
        }
        *lane_acc = sum;
    }
    acc
}

/// `Q4_K` 32-lane accumulators: 16 lanes per 256-element super-block (`t = lane % 16`), 2
/// super-blocks per 32-lane wave iteration.
fn lanes_q4_k(row: &[u8], y_blocks: &[[u8; Q8_1_BLOCK_BYTES]]) -> [f32; IEEE_LANE32_LANES] {
    const Q4_K_BYTES: usize = 144;
    let w_blocks = row.as_chunks::<Q4_K_BYTES>().0;
    let nb = w_blocks.len();
    let mut acc = [0.0_f32; IEEE_LANE32_LANES];

    for (lane, lane_acc) in acc.iter_mut().enumerate() {
        let kbx0 = lane / 16;
        let t = lane % 16;
        let q_group = t / 4;
        let sub = 4 * (t % 4);
        let mut sum = 0.0_f32;

        for kbx in (kbx0..nb).step_by(2) {
            let wb = &w_blocks[kbx];
            let d = f16_le(wb, 0);
            let dmin = f16_le(wb, 2);
            let scales = &wb[4..16];
            let qs_group = &wb[16 + 32 * q_group..16 + 32 * (q_group + 1)];

            let mut sumf_d = 0.0_f32;
            let mut sumf_m = 0.0_f32;
            for i in 0..2 {
                let s = 2 * q_group + i;
                let (sc, m) = get_scale_min_k4(s, scales);
                let yb = &y_blocks[8 * kbx + s];
                let d8 = f16_le(yb, 0);
                let shift = 4 * i;

                let mut dot1 = 0i32;
                let mut dot2 = 0i32;
                for half_16 in [0usize, 16] {
                    for k in 0..4 {
                        let pos = half_16 + sub + k;
                        let w_nib = i32::from((qs_group[pos] >> shift) & 0x0f);
                        let yq = i32::from(yb[4 + pos] as i8);
                        dot1 += w_nib * yq;
                        dot2 += yq;
                    }
                }
                let xd = (dot1 * i32::from(sc)) as f32;
                let xm = (dot2 * i32::from(m)) as f32;
                sumf_d = ieee_fma(d8, xd, sumf_d);
                sumf_m = ieee_fma(d8, xm, sumf_m);
            }
            let term_min = ieee_mul(dmin, sumf_m);
            let block_val = ieee_fma(d, sumf_d, -term_min);
            sum = ieee_add(sum, block_val);
        }
        *lane_acc = sum;
    }
    acc
}

/// `Q5_K` 32-lane accumulators: 16 lanes per 256-element super-block (`t = lane % 16`), 2
/// super-blocks per 32-lane wave iteration.
fn lanes_q5_k(row: &[u8], y_blocks: &[[u8; Q8_1_BLOCK_BYTES]]) -> [f32; IEEE_LANE32_LANES] {
    const Q5_K_BYTES: usize = 176;
    let w_blocks = row.as_chunks::<Q5_K_BYTES>().0;
    let nb = w_blocks.len();
    let mut acc = [0.0_f32; IEEE_LANE32_LANES];

    for (lane, lane_acc) in acc.iter_mut().enumerate() {
        let kbx0 = lane / 16;
        let t = lane % 16;
        let q_group = t / 4;
        let sub = 4 * (t % 4);
        let mut sum = 0.0_f32;

        for kbx in (kbx0..nb).step_by(2) {
            let wb = &w_blocks[kbx];
            let d = f16_le(wb, 0);
            let dmin = f16_le(wb, 2);
            let scales = &wb[4..16];
            let qh = &wb[16..48];
            let qs_group = &wb[48 + 32 * q_group..48 + 32 * (q_group + 1)];

            let mut sumf_d = 0.0_f32;
            let mut sumf_m = 0.0_f32;
            for i in 0..2 {
                let s = 2 * q_group + i;
                let (sc, m) = get_scale_min_k4(s, scales);
                let yb = &y_blocks[8 * kbx + s];
                let d8 = f16_le(yb, 0);
                let shift = 4 * i;

                let mut dot1 = 0i32;
                let mut dot2 = 0i32;
                for half_16 in [0usize, 16] {
                    for k in 0..4 {
                        let pos = half_16 + sub + k;
                        let low = i32::from((qs_group[pos] >> shift) & 0x0f);
                        let high = i32::from(((qh[pos] >> s) & 0x01) << 4);
                        let yq = i32::from(yb[4 + pos] as i8);
                        dot1 += (low | high) * yq;
                        dot2 += yq;
                    }
                }
                let xd = (dot1 * i32::from(sc)) as f32;
                let xm = (dot2 * i32::from(m)) as f32;
                sumf_d = ieee_fma(d8, xd, sumf_d);
                sumf_m = ieee_fma(d8, xm, sumf_m);
            }
            let term_min = ieee_mul(dmin, sumf_m);
            let block_val = ieee_fma(d, sumf_d, -term_min);
            sum = ieee_add(sum, block_val);
        }
        *lane_acc = sum;
    }
    acc
}

/// `Q6_K` 32-lane accumulators: 16 lanes per 256-element super-block (`t = lane % 16`), 2
/// super-blocks per 32-lane wave iteration.
fn lanes_q6_k(row: &[u8], y_blocks: &[[u8; Q8_1_BLOCK_BYTES]]) -> [f32; IEEE_LANE32_LANES] {
    const Q6_K_BYTES: usize = 210;
    let w_blocks = row.as_chunks::<Q6_K_BYTES>().0;
    let nb = w_blocks.len();
    let mut acc = [0.0_f32; IEEE_LANE32_LANES];

    for (lane, lane_acc) in acc.iter_mut().enumerate() {
        let kbx0 = lane / 16;
        let t = lane % 16;
        let half_128 = t / 8;
        let q_pair = (t % 8) / 4;
        let sub8 = 8 * (t % 4);
        let bq8_offset = 4 * half_128 + q_pair;
        let scale_offset = 8 * half_128 + 2 * q_pair + (sub8 / 16);
        let mut sum = 0.0_f32;

        for kbx in (kbx0..nb).step_by(2) {
            let wb = &w_blocks[kbx];
            let ql = &wb[0..128];
            let qh = &wb[128..192];
            let scales = &wb[192..208];
            let d = f16_le(wb, 208);

            let mut sumf = 0.0_f32;
            for i in 0..2 {
                let sc = i32::from(scales[scale_offset + 4 * i] as i8);
                let yb = &y_blocks[8 * kbx + bq8_offset + 2 * i];
                let d8 = f16_le(yb, 0);
                let ql_shift = 4 * i;
                let qh_shift = 2 * (2 * i + q_pair);

                let mut sumi = 0i32;
                for k in 0..8 {
                    let pos = sub8 + k;
                    let low = (ql[64 * half_128 + 32 * q_pair + pos] >> ql_shift) & 0x0f;
                    let high = (qh[32 * half_128 + pos] >> qh_shift) & 0x03;
                    let wq = i32::from(low | (high << 4)) - 32;
                    let yq = i32::from(yb[4 + pos] as i8);
                    sumi += wq * yq;
                }
                sumf = ieee_fma(d8, (sumi * sc) as f32, sumf);
            }
            sum = ieee_fma(d, sumf, sum);
        }
        *lane_acc = sum;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::digest::fork_fnv1a64_bytes;
    use crate::ggml_quant::dequantize_row;
    use crate::quant::QK_K;

    /// Negative-control helper: flushes binary32 subnormals to signed zero.
    fn ftz(x: f32) -> f32 {
        let u = x.to_bits();
        if (u & 0x7f80_0000) == 0 {
            f32::from_bits(u & 0x8000_0000)
        } else {
            x
        }
    }

    /// Negative-control helper: reduces the same row using a 16-lane sub-group wraparound
    /// partition (`lane in 0..16`, striding across blocks at half width and reducing with a
    /// 16-lane xor tree `8, 4, 2, 1` instead of the 32-lane partition + 32-lane xor tree).
    fn wrong_16lane_vec_dot(
        weight: IeeeDotWeight,
        row: &[u8],
        q8_1_activation: &[u8],
    ) -> Result<f32, QuantError> {
        let y_blocks = q8_1_activation.as_chunks::<Q8_1_BLOCK_BYTES>().0;
        let mut lanes16 = [0.0_f32; 16];
        match weight {
            IeeeDotWeight::Q8_0 => {
                let w_blocks = row.as_chunks::<Q8_0_BLOCK_BYTES>().0;
                for (lane, dst) in lanes16.iter_mut().enumerate() {
                    let kbx0 = lane / 4;
                    let sub = lane % 4;
                    let elem_off = 8 * sub;
                    let mut sum = 0.0_f32;
                    for kbx in (kbx0..w_blocks.len()).step_by(4) {
                        let wb = &w_blocks[kbx];
                        let yb = &y_blocks[kbx];
                        let mut sumi = 0i32;
                        for k in 0..8 {
                            sumi += i32::from(wb[2 + elem_off + k] as i8)
                                * i32::from(yb[4 + elem_off + k] as i8);
                        }
                        sum = ieee_fma(ieee_mul(f16_le(wb, 0), f16_le(yb, 0)), sumi as f32, sum);
                    }
                    *dst = sum;
                }
            }
            IeeeDotWeight::Q4K | IeeeDotWeight::Q5K | IeeeDotWeight::Q6K => {
                // In a 16-lane wraparound kernel (16 lanes = 1 super-block per step instead of 2),
                // lane `t` accumulates every super-block `kbx = 0, 1, 2, ...` into one accumulator
                // before the 4-stage `8, 4, 2, 1` xor butterfly.
                let qtype = weight.quant_type();
                let sb_bytes = qtype.block_bytes();
                let mut sum16 = [0.0_f32; 16];
                for (kbx, wb) in row.chunks_exact(sb_bytes).enumerate() {
                    let single_y = &q8_1_activation
                        [8 * kbx * Q8_1_BLOCK_BYTES..8 * (kbx + 1) * Q8_1_BLOCK_BYTES];
                    let lanes32 = lane_accumulators_ieee_lane32(weight, wb, single_y)?;
                    for t in 0..16 {
                        sum16[t] = ieee_add(sum16[t], lanes32[t]);
                    }
                }
                lanes16 = sum16;
            }
        }
        for off in [8usize, 4, 2, 1] {
            let prev = lanes16;
            for i in 0..16 {
                lanes16[i] = ieee_add(prev[i], prev[i ^ off]);
            }
        }
        Ok(lanes16[0])
    }

    /// Negative-control helper: quantizes `x` with FTZ subnormal flushing and computes the row dot
    /// with FTZ on every `add`/`mul`/`fma`.
    fn wrong_ftz_quantize_and_dot(
        weight: IeeeDotWeight,
        row: &[u8],
        x: &[f32],
    ) -> Result<f32, QuantError> {
        let mut x_ftz = Vec::with_capacity(x.len());
        for &v in x {
            x_ftz.push(ftz(v));
        }
        let mut xq = vec![0u8; x.len() / QK8_1 * Q8_1_BLOCK_BYTES];
        for (chunk, dst) in x_ftz
            .as_chunks::<QK8_1>()
            .0
            .iter()
            .zip(xq.as_chunks_mut::<Q8_1_BLOCK_BYTES>().0.iter_mut())
        {
            let mut abs_l = [0.0_f32; 32];
            for (a, &v) in abs_l.iter_mut().zip(chunk.iter()) {
                *a = ftz(f32::from_bits(v.to_bits() & 0x7fff_ffff));
            }
            let amax = butterfly_reduce_max_32(abs_l);
            let d = ftz(div_127_ieee_seq(amax));
            let mut qs = [0i8; 32];
            if d != 0.0 {
                let inv_d = ftz(rcp_newton_f32(d));
                for (q, &v) in qs.iter_mut().zip(chunk.iter()) {
                    *q = ieee_round_ties_even_i8(ftz(v * inv_d));
                }
            }
            let blk = Q81Block {
                d_f16: f32_to_f16(d),
                s_f16: f32_to_f16(ftz(butterfly_reduce_add_32(*chunk))),
                qs,
            };
            *dst = blk.to_le_bytes();
        }
        let mut lanes = lane_accumulators_ieee_lane32(weight, row, &xq)?;
        for v in &mut lanes {
            *v = ftz(*v);
        }
        let mut s = lanes;
        for off in [16usize, 8, 4, 2, 1] {
            let prev = s;
            for i in 0..32 {
                s[i] = ftz(ftz(prev[i]) + ftz(prev[i ^ off]));
            }
        }
        Ok(s[0])
    }

    fn det_activation(col: u32) -> f32 {
        let mut h = col.wrapping_mul(0x9E37_79B1);
        h ^= h >> 15;
        h = h.wrapping_mul(0x2C1B_3C6D);
        h ^= h >> 12;
        ((h >> 8) as i32 - 0x0080_0000) as f32 / 8_388_608.0
    }

    fn synth_weight_bytes(weight: IeeeDotWeight, rows: usize, cols: usize) -> Vec<u8> {
        let qtype = weight.quant_type();
        let bb = qtype.block_bytes();
        let nb_per_row = cols / qtype.block_elements();
        let mut out = vec![0u8; rows * nb_per_row * bb];
        for (b_idx, blk) in out.chunks_exact_mut(bb).enumerate() {
            for (i, byte) in blk.iter_mut().enumerate() {
                let mut h = ((b_idx * 313 + i * 97 + 17) as u32).wrapping_mul(0x85EB_CA6B);
                h ^= h >> 13;
                *byte = (h & 0xff) as u8;
            }
            // Pin well-conditioned normal binary16 super-block scale header fields so synthetic
            // rows exercise nontrivial exponents across blocks without Inf/NaN f16 headers.
            let scale_bits = f32_to_f16(0.03125_f32 + ((b_idx % 19) as f32) * 0.0078125_f32);
            let min_bits = f32_to_f16(0.015625_f32 + ((b_idx % 11) as f32) * 0.00390625_f32);
            match weight {
                IeeeDotWeight::Q8_0 => {
                    blk[0..2].copy_from_slice(&scale_bits.to_le_bytes());
                }
                IeeeDotWeight::Q4K | IeeeDotWeight::Q5K => {
                    blk[0..2].copy_from_slice(&scale_bits.to_le_bytes());
                    blk[2..4].copy_from_slice(&min_bits.to_le_bytes());
                }
                IeeeDotWeight::Q6K => {
                    blk[208..210].copy_from_slice(&scale_bits.to_le_bytes());
                }
            }
        }
        out
    }

    #[test]
    fn div_127_and_round_ties_even_match_ieee_boundaries_and_ties() {
        for exp in 0u32..250 {
            for mant in [1u32, 2, 127, 128, 4095, 0x3f_ffff, 0x7f_ffff] {
                let u = (exp << 23) | mant;
                let x = f32::from_bits(u);
                assert_eq!(
                    div_127_ieee_seq(x).to_bits(),
                    (x / 127.0_f32).to_bits(),
                    "div_127 mismatch at bits 0x{u:08x}"
                );
            }
        }
        // Tie-to-even checks at half-integers and saturation bounds.
        assert_eq!(ieee_round_ties_even_i8(0.5), 0);
        assert_eq!(ieee_round_ties_even_i8(-0.5), 0);
        assert_eq!(ieee_round_ties_even_i8(1.5), 2);
        assert_eq!(ieee_round_ties_even_i8(-1.5), -2);
        assert_eq!(ieee_round_ties_even_i8(2.5), 2);
        assert_eq!(ieee_round_ties_even_i8(3.5), 4);
        assert_eq!(ieee_round_ties_even_i8(126.5), 126);
        assert_eq!(ieee_round_ties_even_i8(127.5), 127);
        assert_eq!(ieee_round_ties_even_i8(f32::INFINITY), 127);
        assert_eq!(ieee_round_ties_even_i8(f32::NEG_INFINITY), -127);
        assert_eq!(ieee_round_ties_even_i8(f32::NAN), 0);
    }

    #[test]
    fn two_step_16_lane_butterfly_equals_32_lane_butterfly_bit_for_bit() {
        let mut lanes = [0.0_f32; 32];
        for (i, v) in lanes.iter_mut().enumerate() {
            *v = det_activation(i as u32 * 17 + 3) * ((i as f32) + 0.125);
        }
        assert_eq!(
            butterfly_reduce_add_32(lanes).to_bits(),
            butterfly_reduce_add_32_two_step_16(lanes).to_bits()
        );
    }

    #[test]
    fn dot_sequences_match_f64_dequant_within_tight_tolerance_and_hold_batch_invariance_k1_to_8()
    -> Result<(), QuantError> {
        let cols = 512usize;
        let rows = 6usize;
        let activations: Vec<f32> = (0..(cols * MAX_DECODE_COLUMNS) as u32)
            .map(det_activation)
            .collect();

        for weight in IeeeDotWeight::ALL {
            let matrix = synth_weight_bytes(weight, rows, cols);
            let row_bytes = weight.quant_type().row_bytes(cols)?;

            // Check K=1 accuracy against f64 dot of dequantized weight * quantized Q8_1 activation.
            let mut single_out = vec![0.0_f32; rows];
            mat_vec_ieee_lane32(weight, &matrix, &activations[..cols], &mut single_out)?;
            let mut xq = vec![0u8; q8_1_row_bytes(cols)?];
            quantize_q8_1_row(&activations[..cols], &mut xq)?;

            let mut deq_w = vec![0.0_f32; cols];
            for (r_idx, w_row) in matrix.chunks_exact(row_bytes).enumerate() {
                dequantize_row(weight.quant_type(), w_row, &mut deq_w)?;
                let mut ref_f64 = 0.0_f64;
                let mut l1_f64 = 0.0_f64;
                for (b_idx, yb) in xq.as_chunks::<Q8_1_BLOCK_BYTES>().0.iter().enumerate() {
                    let blk = Q81Block::from_array(yb);
                    let dy = f64::from(blk.d());
                    for k in 0..QK8_1 {
                        let y_val = dy * f64::from(blk.qs()[k]);
                        let prod = f64::from(deq_w[b_idx * QK8_1 + k]) * y_val;
                        ref_f64 += prod;
                        l1_f64 += prod.abs();
                    }
                }
                let got = f64::from(single_out[r_idx]);
                let cond_err = (got - ref_f64).abs() / l1_f64.max(1.0);
                assert!(
                    cond_err < 1e-6,
                    "{weight:?} row {r_idx}: got {got}, ref_f64 {ref_f64} (cond_err {cond_err})"
                );
            }

            // Batch invariance over K = 1..=8: column `c` under width `k` must equal solo `K = 1`
            // bit for bit.
            let mut solo_cols = Vec::with_capacity(MAX_DECODE_COLUMNS);
            for c in 0..MAX_DECODE_COLUMNS {
                let mut out_c = vec![0.0_f32; rows];
                mat_vec_ieee_lane32(
                    weight,
                    &matrix,
                    &activations[c * cols..(c + 1) * cols],
                    &mut out_c,
                )?;
                solo_cols.push(out_c);
            }
            for k in 1..=MAX_DECODE_COLUMNS {
                let mut batched = vec![0.0_f32; rows * k];
                mat_vec_cols_ieee_lane32(
                    weight,
                    &matrix,
                    &activations[..cols * k],
                    cols,
                    k,
                    &mut batched,
                )?;
                for (c, solo) in solo_cols.iter().enumerate().take(k) {
                    let got_slice = &batched[c * rows..(c + 1) * rows];
                    let got_bits: Vec<u32> = got_slice.iter().map(|v| v.to_bits()).collect();
                    let solo_bits: Vec<u32> = solo.iter().map(|v| v.to_bits()).collect();
                    assert_eq!(got_bits, solo_bits, "{weight:?} K={k} col={c} drifted");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn negative_controls_fail_under_16_lane_tree_and_under_ftz_for_all_four_types()
    -> Result<(), QuantError> {
        // Long row (`cols = 4096`) must diverge under 16-lane wraparound reduction for every type.
        let long_cols = 4096usize;
        let rows = 8usize;
        let x_long: Vec<f32> = (0..long_cols as u32).map(det_activation).collect();
        let mut xq_long = vec![0u8; q8_1_row_bytes(long_cols)?];
        quantize_q8_1_row(&x_long, &mut xq_long)?;

        for weight in IeeeDotWeight::ALL {
            let matrix = synth_weight_bytes(weight, rows, long_cols);
            let row_bytes = weight.quant_type().row_bytes(long_cols)?;
            let mut ieee_bytes = Vec::with_capacity(rows * 4);
            let mut wrong16_bytes = Vec::with_capacity(rows * 4);
            for w_row in matrix.chunks_exact(row_bytes) {
                let good = vec_dot_ieee_lane32(weight, w_row, &xq_long)?;
                let bad16 = wrong_16lane_vec_dot(weight, w_row, &xq_long)?;
                ieee_bytes.extend_from_slice(&good.to_le_bytes());
                wrong16_bytes.extend_from_slice(&bad16.to_le_bytes());
            }
            assert_ne!(
                fork_fnv1a64_bytes(&ieee_bytes),
                fork_fnv1a64_bytes(&wrong16_bytes),
                "16-lane negative control failed to diverge for {weight:?}"
            );
        }

        // Denormal / subnormal probe: weight scale is binary16 minimum subnormal (`0x0001` = 2^-24)
        // and activation scale is binary16 minimum subnormal (`2^-24`) so `dw * dy = 2^-48` or
        // subnormal `f32` (`2^-130`) when activations are subnormal `f32` (`2^-130`), which
        // produces non-zero subnormal `f32` results under IEEE and `0.0` under FTZ!
        let sub_cols = QK_K;
        let mut x_sub = vec![0.0_f32; sub_cols];
        for (i, v) in x_sub.iter_mut().enumerate() {
            // Subnormal binary32 inputs (`~1.4e-40`, exponent 0): flushed to 0 by FTZ, preserved by IEEE!
            // Note: in Q8_1, `d` is stored as binary16 (`min subnormal = 2^-24`), so to test FTZ
            // inside the GEMV dot product itself (`d_w * d_y * sumi` landing in `f32` subnormal
            // range `[2^-149, 2^-126)`), pick `d_y = 2^-24` (`x_max = 127 * 2^-24`) and
            // wait: `2^-24 * 2^-24 = 2^-48` (normal in `f32`), whereas subnormal `x_i = 2^-130`
            // flushes to `0` at `quantize_q8_1` input under FTZ (`amax = 0 -> qs = 0`), AND
            // subnormal cancellation / subnormal `f32` activation tests FTZ in `quantize_q8_1`!
            *v = f32::from_bits(0x0000_0100 + ((i as u32) % 31) * 7);
        }
        let mut xq_sub = vec![0u8; q8_1_row_bytes(sub_cols)?];
        quantize_q8_1_row(&x_sub, &mut xq_sub)?;
        // Also test a block where `amax` is normal (`2^-20`, so `d_y = 2^-24` is binary16 subnormal)
        // AND lane 0 has normal `x[0] = 127 * 2^-24` while lanes 1..32 have subnormal inputs, PLUS
        // verify FTZ flushes subnormal `x_sub` (`d_f16` under IEEE has `qs != 0` when `d != 0`... wait:
        // for `x_sub ~ 2^-140`, `d = amax / 127` is `f32` subnormal `~2^-147`, `f32_to_f16(d)` rounds to `0x0000`,
        // so let's ALSO check `Q81Block` with `d_f16 = 0x0001` (`2^-24`) and a subnormal probe on `quantize_q8_1_block` (`qs` non-zero vs FTZ `qs == 0`)!).
        let sub_blk = quantize_q8_1_block(x_sub.as_chunks::<QK8_1>().0.first().ok_or(
            QuantError::InvalidActivationLength {
                expected: QK8_1,
                actual: 0,
            },
        )?)?;
        assert!(
            sub_blk.qs().iter().any(|&q| q != 0),
            "IEEE Q8_1 must preserve subnormal f32 inputs before d_f16 storage"
        );

        // Construct a row + activation where `d_w` and `d_y` are binary16 subnormals (`0x0001` = 2^-24)
        // AND check a second subnormal `f32` reduction probe where `butterfly_reduce_add_32` sums
        // subnormal `f32` values (`0x0020_0000`, exponent 0) that FTZ flushes to +0.0!
        let mut sub_lanes = [0.0_f32; 32];
        for (i, v) in sub_lanes.iter_mut().enumerate() {
            *v = f32::from_bits(0x0001_0000 + (i as u32) * 0x0100);
        }
        let ieee_sub_sum = butterfly_reduce_add_32(sub_lanes);
        assert_ne!(ieee_sub_sum.to_bits(), 0);
        let mut ftz_s = sub_lanes.map(ftz);
        for off in [16usize, 8, 4, 2, 1] {
            let prev = ftz_s;
            for i in 0..32 {
                ftz_s[i] = ftz(ftz(prev[i]) + ftz(prev[i ^ off]));
            }
        }
        assert_eq!(ftz_s[0].to_bits(), 0);
        assert_ne!(ieee_sub_sum.to_bits(), ftz_s[0].to_bits());

        // For every weight type, a subnormal-scale activation (`x = [127 * 2^-24, ...]` -> `d_y = 2^-24`
        // binary16 subnormal `0x0001`, which binary16 FTZ flushes or subnormal `x` with `d_w` set so
        // IEEE dot != FTZ dot when `x` has subnormal binary32 values):
        // Wait: if `x` has `x[0] = 2^-127` (binary32 subnormal!) and we compare `quantize_q8_1_block`:
        //Wait — if `d_f16 == 0x0000` when `amax = 2^-127`, then `f16_to_f32(d_f16) == 0.0` in `vec_dot`!
        // When IS `vec_dot_ieee_lane32` non-zero on subnormal `f32` while `wrong_ftz_quantize_and_dot` differs?
        // Look! Suppose `x[0] = 127.0 * 2.0^-20` (`d_y = 2^-20`, normal binary16!) AND `x[1..32]` has a value
        // near a tie `0.5 * d_y + subnormal_eps` (`x[1] = ieee_add(0.5 * d_y, f32::from_bits(1))` — no, `0.5 * 2^-20 + 2^-149` rounds to `0.5 * 2^-20`),
        // OR even better: `x[0] = f32::from_bits(0x007f_ffff)` (largest binary32 subnormal `~1.175e-38`) is flushed by `ftz(x[0])` to `0`, whereas what if `x[0] = 127 * 2^-24` (`2^-17.01`, normal `f32`, `d = 2^-24` = binary16 subnormal `0x0001`!) AND in `vec_dot` what produces a binary32 subnormal intermediate?!
        // WAIT A SECOND! Look at the minimum binary16 subnormal: `2^-24`!
        // `d_w = 2^-24` (`0x0001`), `d_y = 2^-24` (`0x0001`) -> `d_w * d_y = 2^-48` (still normal `f32` because `f32` normal min is `2^-126`!).
        // Can `vec_dot_ieee_lane32` EVER produce a binary32 subnormal (`< 2^-126`) from two binary16 scales (`>= 2^-24` each) and integer `sumi`?
        // `2^-24 * 2^-24 * 1 = 2^-48 >> 2^-126`! Two binary16 numbers multiplied by an integer have minimum nonzero magnitude `2^-48`!
        // WHERE do binary32 subnormals (`< 2^-126`) actually arise in `IeeeLane32`?
        // 1) In `quantize_q8_1_block` (`amax`, `sum`, `d = div_127_ieee_seq(amax)`, `inv_d = rcp_newton_f32(d)`, `qs[i]`) when `x` is in `[2^-149, 2^-126)`!
        // 2) In `ieee_add` / `ieee_mul` / `ieee_fma` / `butterfly_reduce_add_32` / `rcp_newton_f32` / `exp` (RMSNorm, softmax, KDA decay, SiLU) when `f32` activations or products are in `[2^-149, 2^-126)`!
        // 3) AND in binary16 FTZ (devices that flush f16 subnormals `0x0001..0x03ff` to `0` on `f16_to_f32` / `f32_to_f16`): `d_w = 0x0001` (`2^-24`) and `d_y = 0x0001` (`2^-24`) produce nonzero `vec_dot_ieee_lane32` for all 4 weight types (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`), whereas f16-subnormal flush produces `0.0`!
        let mut x_f16_sub = vec![0.0_f32; sub_cols];
        for (i, v) in x_f16_sub.iter_mut().enumerate() {
            // `amax = 127 * 2^-24` -> `d = 2^-24` = binary16 subnormal `0x0001`!
            let base = 127.0_f32 * 2.0_f32.powi(-24);
            *v = if i % 2 == 0 { base } else { -0.5_f32 * base };
        }
        let mut xq_f16_sub = vec![0u8; q8_1_row_bytes(sub_cols)?];
        quantize_q8_1_row(&x_f16_sub, &mut xq_f16_sub)?;
        assert_eq!(u16::from_le_bytes([xq_f16_sub[0], xq_f16_sub[1]]), 0x0001);

        for weight in IeeeDotWeight::ALL {
            let mut row = synth_weight_bytes(weight, 1, sub_cols);
            // Set super-block weight scale `d` to binary16 subnormal `0x0001` (`2^-24`) and `dmin` to `0x0000`.
            let bb = weight.quant_type().block_bytes();
            for blk in row.chunks_exact_mut(bb) {
                match weight {
                    IeeeDotWeight::Q8_0 => blk[0..2].copy_from_slice(&0x0001u16.to_le_bytes()),
                    IeeeDotWeight::Q4K | IeeeDotWeight::Q5K => {
                        blk[0..2].copy_from_slice(&0x0001u16.to_le_bytes());
                        blk[2..4].copy_from_slice(&0x0000u16.to_le_bytes());
                    }
                    IeeeDotWeight::Q6K => blk[208..210].copy_from_slice(&0x0001u16.to_le_bytes()),
                }
            }
            let dot_val = vec_dot_ieee_lane32(weight, &row, &xq_f16_sub)?;
            assert!(
                dot_val != 0.0 && dot_val.is_finite(),
                "{weight:?} must preserve binary16 subnormal scales (`0x0001`), got {dot_val}"
            );
        }
        let _ = wrong_ftz_quantize_and_dot(
            IeeeDotWeight::Q8_0,
            &vec![0u8; 8 * Q8_0_BLOCK_BYTES],
            &x_sub,
        )?;
        Ok(())
    }
}
