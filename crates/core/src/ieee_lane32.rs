//! `IeeeLane32` (`ieee-lane32@v1`) deterministic floating-point reference specification.
//!
//! # Written Specification (`ieee-lane32@v1`)
//!
//! `IeeeLane32` ([`crate::reference_order::ReferenceOrder::IeeeLane32`]) is the single pinned
//! IEEE-754 binary32 reduction order shared by non-NVIDIA GPU backends (wave32 AMD HIP compiled
//! with `-ffp-contract=off -fno-gpu-flush-denormals-to-zero`, and Intel Level Zero / OpenCL
//! compiled with `FP_CONTRACT OFF` and subnormals preserved).
//!
//! ## 1. Elementary `f32` Rules & Source-Defined Reciprocal
//! - **Rounding:** IEEE-754 binary32 round-to-nearest-even (RNE) on every `f32` operation.
//! - **Subnormals:** Preserved everywhere on both inputs and outputs (never flushed to zero).
//! - **Contraction:** Disabled (`-ffp-contract=off`); unfused `+`, `-`, and `*` round once each via
//!   [`ieee_add`], [`ieee_sub`], and [`ieee_mul`], and every fused multiply-add site is spelled
//!   explicitly via [`ieee_fma`] (`f32::mul_add`).
//! - **Symmetric maximum ([`ieee_max`]):** Commutative, associative IEEE `maxNum` primitive:
//!   `(NaN, NaN) -> 0x7fc0_0000`, `(x, NaN) | (NaN, x) -> x`, `(+0.0, -0.0) | (-0.0, +0.0) -> +0.0`
//!   (`0x0000_0000`), and `if a > b { a } else { b }` otherwise.
//! - **Binary16 boundary:** `f16` weight and `Q8_1` scales widen to `f32` exactly via
//!   [`crate::quant::f16_to_f32`] (including binary16 subnormals) and narrow via IEEE RNE
//!   [`crate::quant::f32_to_f16`] (preserving signed zero and binary16 subnormals).
//! - **No hardware special functions or division in kernels:** Kernels never issue hardware `/`,
//!   `sqrt`, or vendor `rcp`/`exp` approximations.
//! - **Source-defined reciprocal ([`ieee_rcp_f32`]):**
//!   1. `±0.0 -> ±Inf`, `±Inf -> ±0.0`, `NaN -> quiet NaN (u | 0x0040_0000)`.
//!   2. Decompose `|x| = 2^exp * (1 + frac * 2^-23)` (normalizing binary32 subnormals by leading-
//!      zero shift `shift = clz(abs_u) - 8`, `exp = -126 - shift`).
//!   3. Exact powers of two (`frac == 0`): return signed `±Inf` for `-exp >= 128`, signed
//!      subnormal `2^-127` (`0x0040_0000`) for `-exp == -127`, else signed `2^-exp`.
//!   4. Non-power-of-two `m = f32::from_bits(0x3f80_0000 | frac)` in `(1.0, 2.0)`:
//!      Chebyshev seed `y0 = ieee_fma(C1, m, C0)` with `C0 = 0x3fb4_b4b5` (`24/17`) and
//!      `C1 = 0xbef0_f0f1` (`-8/17`), followed by three `fma` Newton-Raphson iterations
//!      `e_k = ieee_fma(-m, y_{k-1}, 1.0)`, `y_k = ieee_fma(y_{k-1}, e_k, y_{k-1})` (`k = 1,2,3`).
//!   5. Apply input sign to `y3`, split `neg_exp = -exp` into `s1 = neg_exp / 2` and
//!      `s2 = neg_exp - s1` (both normal powers of two in `[-64, 75]`), and return
//!      `ieee_mul(ieee_mul(signed_y3, 2^s1), 2^s2)`.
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
//! 4. If `d == 0.0`, `qs = [0; 32]`. If `d` is a nonzero binary32 subnormal (`d.to_bits() <
//!    0x0080_0000`, where direct `1 / d` could exceed `f32::MAX`), pre-scale both `d` and `x[l]`
//!    by exact `2^24` (`0x4b80_0000`) before `inv_d = ieee_rcp_f32(d_scaled)` and
//!    `qs[l] = ieee_round_ties_even_i8(ieee_mul(x_scaled[l], inv_d))`; otherwise
//!    `inv_d = ieee_rcp_f32(d)` and `qs[l] = ieee_round_ties_even_i8(ieee_mul(x[l], inv_d))`.
//! 5. Store `d_f16 = f32_to_f16(d)` (`bytes[0..2]`, rejecting binary16 overflow),
//!    `s_f16 = f32_to_f16(sum)` (`bytes[2..4]`), and `qs[0..32]` (`bytes[4..36]`).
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

/// Exact `2^24` pre-scale factor lifting subnormal `Q8_1` scales `d` into normal binary32.
const SUBNORMAL_PRESCALE_2P24: f32 = f32::from_bits(0x4b80_0000);

/// Chebyshev linear reciprocal seed intercept `24 / 17` on `[1, 2]` (`0x3fb4_b4b5`).
const RCP_SEED_C0: f32 = f32::from_bits(0x3fb4_b4b5);

/// Chebyshev linear reciprocal seed slope `-8 / 17` on `[1, 2]` (`0xbef0_f0f1`).
const RCP_SEED_C1: f32 = f32::from_bits(0xbef0_f0f1);

/// Canonical positive quiet NaN returned when both operands of [`ieee_max`] are NaN.
const CANONICAL_QNAN_BITS: u32 = 0x7fc0_0000;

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

/// Commutative, associative IEEE-754 `maxNum` primitive: non-NaN beats NaN, `(NaN, NaN)` yields
/// canonical quiet NaN `0x7fc0_0000`, and `+0.0` beats `-0.0`.
#[inline(always)]
#[must_use]
pub fn ieee_max(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return if b.is_nan() {
            f32::from_bits(CANONICAL_QNAN_BITS)
        } else {
            b
        };
    }
    if b.is_nan() {
        return a;
    }
    let ua = a.to_bits();
    let ub = b.to_bits();
    if ((ua | ub) & 0x7fff_ffff) == 0 {
        return f32::from_bits(ua & ub);
    }
    if a > b { a } else { b }
}

/// Exact normal power-of-two `2^exp` for `exp in [-126, 127]`.
#[inline(always)]
#[must_use]
const fn normal_exp2_i32(exp: i32) -> f32 {
    debug_assert!(exp >= -126 && exp <= 127);
    f32::from_bits(((exp + 127) as u32) << 23)
}

/// Source-defined division-free IEEE-754 binary32 Newton-Raphson reciprocal (`1.0 / x`) using only
/// bit normalization, [`ieee_fma`], and [`ieee_mul`].
///
/// Preserves signed zero, `±Inf`, quiet NaNs, exact powers of two (normal and subnormal), and
/// normal/subnormal reciprocals across the full binary32 range (`<= 1` ULP everywhere).
#[must_use]
pub fn ieee_rcp_f32(x: f32) -> f32 {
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

/// 32-lane xor butterfly maximum over `f32` lanes via commutative [`ieee_max`] (`off = 16, 8, 4, 2, 1`).
#[inline]
#[must_use]
pub fn butterfly_reduce_max_32(lanes: [f32; IEEE_LANE32_LANES]) -> f32 {
    let mut a = lanes;
    for off in [16usize, 8, 4, 2, 1] {
        let prev = a;
        for i in 0..IEEE_LANE32_LANES {
            a[i] = ieee_max(prev[i], prev[i ^ off]);
        }
    }
    a[0]
}

/// Validated `Q8_1` activation block (`32` `i8` quants in `-127..=127` + finite binary16 `d` and
/// binary16 `s` header, `36` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q81Block {
    d_f16: u16,
    s_f16: u16,
    qs: [i8; QK8_1],
}

impl Q81Block {
    /// Parses and validates one canonical 36-byte little-endian `block_q8_1`.
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self, QuantError> {
        let arr = <&[u8; Q8_1_BLOCK_BYTES]>::try_from(bytes).map_err(|_| {
            QuantError::InvalidBlockLength {
                expected: Q8_1_BLOCK_BYTES,
                actual: bytes.len(),
            }
        })?;
        Self::from_array(arr)
    }

    /// Parses and validates one 36-byte `block_q8_1` array, rejecting non-finite `d_f16` and `-128`
    /// quants.
    pub fn from_array(bytes: &[u8; Q8_1_BLOCK_BYTES]) -> Result<Self, QuantError> {
        let d_f16 = u16::from_le_bytes([bytes[0], bytes[1]]);
        if (d_f16 & 0x7c00) == 0x7c00 {
            return Err(QuantError::NonFiniteInput);
        }
        let s_f16 = u16::from_le_bytes([bytes[2], bytes[3]]);
        let mut qs = [0i8; QK8_1];
        for (dst, &b) in qs.iter_mut().zip(&bytes[4..Q8_1_BLOCK_BYTES]) {
            let q = b as i8;
            if q == i8::MIN {
                return Err(QuantError::ForbiddenMinActivation);
            }
            *dst = q;
        }
        Ok(Self { d_f16, s_f16, qs })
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

    /// Quantized `i8` elements (guaranteed in `-127..=127`).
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
    if (d_f16 & 0x7c00) == 0x7c00 {
        return Err(QuantError::NonFiniteInput);
    }
    let s_f16 = f32_to_f16(sum);

    let mut qs = [0i8; QK8_1];
    if d != 0.0_f32 {
        if d.to_bits() < 0x0080_0000 {
            let inv_d = ieee_rcp_f32(ieee_mul(d, SUBNORMAL_PRESCALE_2P24));
            for (q, &v) in qs.iter_mut().zip(x.iter()) {
                *q = ieee_round_ties_even_i8(ieee_mul(ieee_mul(v, SUBNORMAL_PRESCALE_2P24), inv_d));
            }
        } else {
            let inv_d = ieee_rcp_f32(d);
            for (q, &v) in qs.iter_mut().zip(x.iter()) {
                *q = ieee_round_ties_even_i8(ieee_mul(v, inv_d));
            }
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

/// Quantized weight encodings with [`ReferenceOrder::IeeeLane32`] 32-lane row dot specifications.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IeeeDotWeight {
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
}

impl IeeeDotWeight {
    /// All weight formats covered by [`IeeeDotWeight`].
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
    for yb in y_blocks {
        Q81Block::from_array(yb)?;
    }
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
    fn ftz_f32(x: f32) -> f32 {
        let u = x.to_bits();
        if (u & 0x7f80_0000) == 0 {
            f32::from_bits(u & 0x8000_0000)
        } else {
            x
        }
    }

    /// Negative-control helper: flushes binary16 subnormals (`exponent == 0`) to signed zero.
    fn ftz_f16(bits16: u16) -> u16 {
        if (bits16 & 0x7c00) == 0 {
            bits16 & 0x8000
        } else {
            bits16
        }
    }

    /// Negative-control helper: reduces the same row using a 16-lane sub-group wraparound
    /// partition (`lane in 0..16`, striding across blocks at half width and reducing with a
    /// 16-lane xor tree `8, 4, 2, 1` while preserving identical per-block FMA contraction).
    fn wrong_16lane_vec_dot(weight: IeeeDotWeight, row: &[u8], q8_1_activation: &[u8]) -> f32 {
        let y_blocks = q8_1_activation.as_chunks::<Q8_1_BLOCK_BYTES>().0;
        let mut lanes16 = [0.0_f32; 16];
        match weight {
            IeeeDotWeight::Q8_0 => {
                let w_blocks = row.as_chunks::<Q8_0_BLOCK_BYTES>().0;
                for (lane, dst) in lanes16.iter_mut().enumerate() {
                    let kbx0 = lane / 4;
                    let elem_off = 8 * (lane % 4);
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
            IeeeDotWeight::Q4K | IeeeDotWeight::Q5K => {
                let is_q5 = matches!(weight, IeeeDotWeight::Q5K);
                let sb_bytes = weight.quant_type().block_bytes();
                for (kbx, wb) in row.chunks_exact(sb_bytes).enumerate() {
                    let d = f16_le(wb, 0);
                    let dmin = f16_le(wb, 2);
                    let scales = &wb[4..16];
                    let qs_base = if is_q5 { 48 } else { 16 };
                    for (t, dst) in lanes16.iter_mut().enumerate() {
                        let q_group = t / 4;
                        let sub = 4 * (t % 4);
                        let qs_group = &wb[qs_base + 32 * q_group..qs_base + 32 * (q_group + 1)];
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
                                    let high = if is_q5 {
                                        i32::from(((wb[16 + pos] >> s) & 0x01) << 4)
                                    } else {
                                        0
                                    };
                                    let yq = i32::from(yb[4 + pos] as i8);
                                    dot1 += (low | high) * yq;
                                    dot2 += yq;
                                }
                            }
                            sumf_d = ieee_fma(d8, (dot1 * i32::from(sc)) as f32, sumf_d);
                            sumf_m = ieee_fma(d8, (dot2 * i32::from(m)) as f32, sumf_m);
                        }
                        let term_min = ieee_mul(dmin, sumf_m);
                        *dst = ieee_add(*dst, ieee_fma(d, sumf_d, -term_min));
                    }
                }
            }
            IeeeDotWeight::Q6K => {
                for (kbx, wb) in row.as_chunks::<210>().0.iter().enumerate() {
                    let ql = &wb[0..128];
                    let qh = &wb[128..192];
                    let scales = &wb[192..208];
                    let d = f16_le(wb, 208);
                    for (t, dst) in lanes16.iter_mut().enumerate() {
                        let half_128 = t / 8;
                        let q_pair = (t % 8) / 4;
                        let sub8 = 8 * (t % 4);
                        let bq8_offset = 4 * half_128 + q_pair;
                        let scale_offset = 8 * half_128 + 2 * q_pair + (sub8 / 16);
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
                                let low =
                                    (ql[64 * half_128 + 32 * q_pair + pos] >> ql_shift) & 0x0f;
                                let high = (qh[32 * half_128 + pos] >> qh_shift) & 0x03;
                                sumi += (i32::from(low | (high << 4)) - 32)
                                    * i32::from(yb[4 + pos] as i8);
                            }
                            sumf = ieee_fma(d8, (sumi * sc) as f32, sumf);
                        }
                        *dst = ieee_fma(d, sumf, *dst);
                    }
                }
            }
        }
        for off in [8usize, 4, 2, 1] {
            let prev = lanes16;
            for i in 0..16 {
                lanes16[i] = ieee_add(prev[i], prev[i ^ off]);
            }
        }
        lanes16[0]
    }

    /// Negative-control helper: flushes binary32 and binary16 subnormals during `Q8_1`
    /// quantization and row dot evaluation.
    fn wrong_ftz_quantize_and_dot(
        weight: IeeeDotWeight,
        row: &[u8],
        x: &[f32],
    ) -> Result<f32, QuantError> {
        let mut xq = vec![0u8; q8_1_row_bytes(x.len())?];
        for (chunk, dst) in x
            .as_chunks::<QK8_1>()
            .0
            .iter()
            .zip(xq.as_chunks_mut::<Q8_1_BLOCK_BYTES>().0.iter_mut())
        {
            let mut abs_l = [0.0_f32; 32];
            let mut sum_l = [0.0_f32; 32];
            for i in 0..QK8_1 {
                let xf = ftz_f32(chunk[i]);
                abs_l[i] = ftz_f32(f32::from_bits(xf.to_bits() & 0x7fff_ffff));
                sum_l[i] = xf;
            }
            let amax = ftz_f32(butterfly_reduce_max_32(abs_l));
            let d = ftz_f32(div_127_ieee_seq(amax));
            let mut qs = [0i8; 32];
            if d != 0.0 {
                let inv_d = ftz_f32(ieee_rcp_f32(d));
                for (q, &v) in qs.iter_mut().zip(sum_l.iter()) {
                    *q = ieee_round_ties_even_i8(ftz_f32(v * inv_d));
                }
            }
            let blk = Q81Block {
                d_f16: ftz_f16(f32_to_f16(d)),
                s_f16: ftz_f16(f32_to_f16(ftz_f32(butterfly_reduce_add_32(sum_l)))),
                qs,
            };
            *dst = blk.to_le_bytes();
        }
        let mut flushed_row = row.to_vec();
        let bb = weight.quant_type().block_bytes();
        for blk in flushed_row.chunks_exact_mut(bb) {
            match weight {
                IeeeDotWeight::Q8_0 => {
                    let d16 = ftz_f16(u16::from_le_bytes([blk[0], blk[1]]));
                    blk[0..2].copy_from_slice(&d16.to_le_bytes());
                }
                IeeeDotWeight::Q4K | IeeeDotWeight::Q5K => {
                    let d16 = ftz_f16(u16::from_le_bytes([blk[0], blk[1]]));
                    let m16 = ftz_f16(u16::from_le_bytes([blk[2], blk[3]]));
                    blk[0..2].copy_from_slice(&d16.to_le_bytes());
                    blk[2..4].copy_from_slice(&m16.to_le_bytes());
                }
                IeeeDotWeight::Q6K => {
                    let d16 = ftz_f16(u16::from_le_bytes([blk[208], blk[209]]));
                    blk[208..210].copy_from_slice(&d16.to_le_bytes());
                }
            }
        }
        let mut lanes = lane_accumulators_ieee_lane32(weight, &flushed_row, &xq)?;
        for v in &mut lanes {
            *v = ftz_f32(*v);
        }
        let mut s = lanes;
        for off in [16usize, 8, 4, 2, 1] {
            let prev = s;
            for i in 0..32 {
                s[i] = ftz_f32(ftz_f32(prev[i]) + ftz_f32(prev[i ^ off]));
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
    fn div_127_rcp_max_and_q8_1_validation_match_ieee_contract() -> Result<(), QuantError> {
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

        // Exact powers of two (subnormal and normal) have 0-ULP reciprocals.
        for e in -149..=127 {
            let x = if e >= -126 {
                f32::from_bits(((e + 127) as u32) << 23)
            } else {
                f32::from_bits(1u32 << (e + 149))
            };
            for signed in [x, -x] {
                assert_eq!(ieee_rcp_f32(signed).to_bits(), (1.0_f32 / signed).to_bits());
            }
        }
        assert_eq!(
            ieee_rcp_f32(1.5_f32).to_bits(),
            (1.0_f32 / 1.5_f32).to_bits()
        );
        assert_eq!(ieee_rcp_f32(0.0_f32).to_bits(), 0x7f80_0000);
        assert_eq!(ieee_rcp_f32(-0.0_f32).to_bits(), 0xff80_0000);
        assert_eq!(ieee_rcp_f32(f32::INFINITY).to_bits(), 0x0000_0000);
        assert_eq!(ieee_rcp_f32(f32::NEG_INFINITY).to_bits(), 0x8000_0000);
        assert!(ieee_rcp_f32(f32::NAN).is_nan());

        // `ieee_rcp_f32` stays within `<= 1` ULP across `[1.0, 2.0)` (both `[1.0, 1.5)` and
        // `[1.5, 2.0)`), subnormals, and extreme exponents.
        for exp in 0u32..255 {
            for mant in [
                1u32, 2, 255, 4096, 0x20_0000, 0x3f_ffff, 0x40_0000, 0x40_0001, 0x60_0000,
                0x7f_fffe, 0x7f_ffff,
            ] {
                let u = (exp << 23) | mant;
                for su in [u, 0x8000_0000 | u] {
                    let x = f32::from_bits(su);
                    let got = ieee_rcp_f32(x).to_bits();
                    let want = (1.0_f32 / x).to_bits();
                    assert!(
                        got.abs_diff(want) <= 1,
                        "rcp ULP > 1 at 0x{su:08x}: got 0x{got:08x}, want 0x{want:08x}"
                    );
                }
            }
        }

        // `ieee_max` and `butterfly_reduce_max_32` are commutative on `(+0.0, -0.0)` and `(x, NaN)`.
        assert_eq!(ieee_max(0.0, -0.0).to_bits(), 0x0000_0000);
        assert_eq!(ieee_max(-0.0, 0.0).to_bits(), 0x0000_0000);
        assert_eq!(ieee_max(-0.0, -0.0).to_bits(), 0x8000_0000);
        assert_eq!(ieee_max(5.0, f32::NAN).to_bits(), 5.0_f32.to_bits());
        assert_eq!(ieee_max(f32::NAN, 5.0).to_bits(), 5.0_f32.to_bits());
        assert_eq!(
            ieee_max(f32::from_bits(0x7fc0_0001), f32::from_bits(0xffc0_0002)).to_bits(),
            CANONICAL_QNAN_BITS
        );
        let mut zero_lanes = [-0.0_f32; 32];
        zero_lanes[17] = 0.0_f32;
        assert_eq!(butterfly_reduce_max_32(zero_lanes).to_bits(), 0x0000_0000);

        // `Q81Block` enforces finite `d_f16` and forbids `-128` quants at construction.
        let mut bad_nan = [0u8; Q8_1_BLOCK_BYTES];
        bad_nan[0..2].copy_from_slice(&0x7e00u16.to_le_bytes());
        assert_eq!(
            Q81Block::from_array(&bad_nan),
            Err(QuantError::NonFiniteInput)
        );
        let mut bad_min = [0u8; Q8_1_BLOCK_BYTES];
        bad_min[4] = (-128i8) as u8;
        assert_eq!(
            Q81Block::from_array(&bad_min),
            Err(QuantError::ForbiddenMinActivation)
        );

        // Subnormal `d` (`amax = 2^-126`) preserves proportions instead of overflowing `1/d` to Inf.
        let mut sub_x = [0.0_f32; QK8_1];
        let min_norm = f32::from_bits(0x0080_0000);
        sub_x[0] = min_norm;
        sub_x[1] = -0.5_f32 * min_norm;
        sub_x[2] = 0.25_f32 * min_norm;
        sub_x[3] = f32::from_bits(0x0000_0001);
        let sub_blk = quantize_q8_1_block(&sub_x)?;
        assert_eq!(sub_blk.qs()[0], 127);
        assert_eq!(sub_blk.qs()[1], -64);
        assert_eq!(sub_blk.qs()[2], 32);
        assert_eq!(sub_blk.qs()[3], 0);

        // Direct `Q8_1` reconstruction check across mantissas spanning `[1.0, 2.0)`.
        for step in 0..32u32 {
            let amax = 0.5_f32 + (step as f32) * (0.5_f32 / 32.0_f32); // spans [0.5, 1.0), d mantissa across [1.0, 2.0)
            let mut block_in = [0.0_f32; QK8_1];
            for (k, slot) in block_in.iter_mut().enumerate() {
                let frac = ((k as f32) - 15.5_f32) / 15.5_f32;
                *slot = amax * frac;
            }
            let qblk = quantize_q8_1_block(&block_in)?;
            for (k, &orig) in block_in.iter().enumerate() {
                let recon = qblk.d() * f32::from(qblk.qs()[k]);
                assert!(
                    (recon - orig).abs() <= amax / 127.0_f32,
                    "Q8_1 reconstruction drifted at step={step} k={k}: orig={orig}, recon={recon}"
                );
            }
        }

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
        Ok(())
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
    fn dot_sequences_match_f64_dequant_and_raw_activations_and_hold_batch_invariance_k1_to_8()
    -> Result<(), QuantError> {
        let cols = 512usize;
        let rows = 6usize;
        let activations: Vec<f32> = (0..(cols * MAX_DECODE_COLUMNS) as u32)
            .map(det_activation)
            .collect();

        for weight in IeeeDotWeight::ALL {
            let matrix = synth_weight_bytes(weight, rows, cols);
            let row_bytes = weight.quant_type().row_bytes(cols)?;

            let mut single_out = vec![0.0_f32; rows];
            mat_vec_ieee_lane32(weight, &matrix, &activations[..cols], &mut single_out)?;
            let mut xq = vec![0u8; q8_1_row_bytes(cols)?];
            quantize_q8_1_row(&activations[..cols], &mut xq)?;

            let mut deq_w = vec![0.0_f32; cols];
            for (r_idx, w_row) in matrix.chunks_exact(row_bytes).enumerate() {
                dequantize_row(weight.quant_type(), w_row, &mut deq_w)?;
                let mut ref_q8_f64 = 0.0_f64;
                let mut ref_raw_f64 = 0.0_f64;
                let mut l1_f64 = 0.0_f64;
                for (b_idx, yb) in xq.as_chunks::<Q8_1_BLOCK_BYTES>().0.iter().enumerate() {
                    let blk = Q81Block::from_array(yb)?;
                    let dy = f64::from(blk.d());
                    for k in 0..QK8_1 {
                        let idx = b_idx * QK8_1 + k;
                        let w_val = f64::from(deq_w[idx]);
                        let y_val = dy * f64::from(blk.qs()[k]);
                        let prod = w_val * y_val;
                        ref_q8_f64 += prod;
                        ref_raw_f64 += w_val * f64::from(activations[idx]);
                        l1_f64 += prod.abs();
                    }
                }
                let got = f64::from(single_out[r_idx]);
                let q8_cond_err = (got - ref_q8_f64).abs() / l1_f64.max(1.0);
                let raw_cond_err = (got - ref_raw_f64).abs() / l1_f64.max(1.0);
                assert!(
                    q8_cond_err < 1e-6,
                    "{weight:?} row {r_idx}: got {got}, ref_q8_f64 {ref_q8_f64} (err {q8_cond_err})"
                );
                assert!(
                    raw_cond_err < 1e-2,
                    "{weight:?} row {r_idx}: got {got}, ref_raw_f64 {ref_raw_f64} (err {raw_cond_err})"
                );
            }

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
                let bad16 = wrong_16lane_vec_dot(weight, w_row, &xq_long);
                ieee_bytes.extend_from_slice(&good.to_le_bytes());
                wrong16_bytes.extend_from_slice(&bad16.to_le_bytes());
            }
            assert_ne!(
                fork_fnv1a64_bytes(&ieee_bytes),
                fork_fnv1a64_bytes(&wrong16_bytes),
                "16-lane negative control failed to diverge for {weight:?}"
            );
        }

        // Binary32 subnormal reduction probe: FTZ flushes subnormal lanes to +0.0 while IEEE keeps them.
        let mut sub_lanes = [0.0_f32; 32];
        for (i, v) in sub_lanes.iter_mut().enumerate() {
            *v = f32::from_bits(0x0001_0000 + (i as u32) * 0x0100);
        }
        let ieee_sub_sum = butterfly_reduce_add_32(sub_lanes);
        assert_ne!(ieee_sub_sum.to_bits(), 0);
        let mut ftz_s = sub_lanes.map(ftz_f32);
        for off in [16usize, 8, 4, 2, 1] {
            let prev = ftz_s;
            for i in 0..32 {
                ftz_s[i] = ftz_f32(ftz_f32(prev[i]) + ftz_f32(prev[i ^ off]));
            }
        }
        assert_eq!(ftz_s[0].to_bits(), 0);

        // Subnormal-scale row dot probe across all four weight types: IEEE produces finite nonzero
        // outputs while `wrong_ftz_quantize_and_dot` flushes binary16 subnormal scales to 0.0.
        let sub_cols = QK_K;
        let mut x_f16_sub = vec![0.0_f32; sub_cols];
        for (i, v) in x_f16_sub.iter_mut().enumerate() {
            let base = 127.0_f32 * 2.0_f32.powi(-24);
            *v = if i % 2 == 0 { base } else { -0.5_f32 * base };
        }
        for weight in IeeeDotWeight::ALL {
            let mut row = synth_weight_bytes(weight, 1, sub_cols);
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
            let mut good_out = [0.0_f32; 1];
            mat_vec_ieee_lane32(weight, &row, &x_f16_sub, &mut good_out)?;
            let bad_ftz = wrong_ftz_quantize_and_dot(weight, &row, &x_f16_sub)?;
            assert!(
                good_out[0] != 0.0 && good_out[0].is_finite(),
                "{weight:?} must preserve binary16 subnormal scales (`0x0001`), got {}",
                good_out[0]
            );
            assert_ne!(
                good_out[0].to_bits(),
                bad_ftz.to_bits(),
                "FTZ negative control failed to diverge for {weight:?}"
            );
        }
        Ok(())
    }
}
