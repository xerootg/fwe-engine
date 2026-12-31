//! `IeeeLane32` (`ieee-lane32@v1`) deterministic floating-point reference specification.
//!
//! # Written Specification (`ieee-lane32@v1`)
//!
//! `IeeeLane32` ([`crate::reference_order::ReferenceOrder::IeeeLane32`]) is the single pinned
//! IEEE-754 binary32 reduction order shared by non-NVIDIA GPU backends (wave32 AMD HIP compiled
//! with `-ffp-contract=off -fno-gpu-flush-denormals-to-zero`, and Intel Level Zero / OpenCL
//! compiled with `FP_CONTRACT OFF` and subnormals preserved).
//!
//! ## 1. Elementary `f32` Rules & Source-Defined Transcendentals
//! - **Rounding:** IEEE-754 binary32 round-to-nearest-even (RNE) on every `f32` operation.
//! - **Subnormals:** Preserved everywhere on both inputs and outputs (never flushed to zero).
//! - **Contraction:** Disabled (`-ffp-contract=off`); unfused `+`, `-`, and `*` round once each via
//!   [`ieee_add`], [`ieee_sub`], and [`ieee_mul`], and every fused multiply-add site is spelled
//!   explicitly via [`ieee_fma`] (`f32::mul_add`).
//! - **Symmetric maximum ([`ieee_max`], `fwe_ieee_max_f32`):** Commutative, associative IEEE
//!   `maxNum` primitive: `(NaN, NaN) -> 0x7fc0_0000`, `(x, NaN) | (NaN, x) -> x`,
//!   `(+0.0, -0.0) | (-0.0, +0.0) -> +0.0` (`0x0000_0000`), and `if a > b { a } else { b }`
//!   otherwise.
//! - **Binary16 boundary:** `f16` weight and `Q8_1` scales widen to `f32` exactly via
//!   [`crate::quant::f16_to_f32`] (including binary16 subnormals) and narrow via IEEE RNE
//!   [`crate::quant::f32_to_f16`] (preserving signed zero and binary16 subnormals).
//! - **No hardware special functions or division in kernels:** Kernels never issue hardware `/`,
//!   `sqrt`, or vendor `rcp`/`exp` approximations (`MUFU`, `v_rcp_f32`, `v_exp_f32`, `ocml`).
//! - **Source-defined reciprocal ([`ieee_rcp_f32`], `fwe_ieee_rcp_f32`):**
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
//! - **Source-defined exponential ([`ieee_exp_f32`], `fwe_ieee_exp_f32`):**
//!   1. `NaN -> quiet NaN (u | 0x0040_0000)`, `x >= 0x42b1_7218` (`88.72283935546875`) `-> +Inf`,
//!      `x <= 0xc2cf_f1b5` (`-103.97208404541016`) `-> +0.0`.
//!   2. Cody-Waite range reduction with `INV_LN2 = 0x3fb8_aa3b`, `MAGIC = 0x4b40_0000`
//!      (`12_582_912.0`), `LN2_HI = 0x3f31_7200`, `LN2_LO = 0x35bf_be8e`:
//!      `kf = ieee_sub(ieee_fma(x, INV_LN2, MAGIC), MAGIC)`, `k = kf as i32`,
//!      `r = ieee_fma(-kf, LN2_LO, ieee_fma(-kf, LN2_HI, x))`.
//!   3. Degree-7 Horner `fma` polynomial on `r in [-ln(2)/2, ln(2)/2]` with coefficients
//!      `C7 = 0x3950_0d01`, `C6 = 0x3ab6_0b61`, `C5 = 0x3c08_8889`, `C4 = 0x3d2a_aaab`,
//!      `C3 = 0x3e2a_aaab`, `C2 = 0x3f00_0000`, `C1 = 1.0`, `C0 = 1.0`.
//!   4. Split `k in [-150, 128]` into `s1 = k / 2` and `s2 = k - s1` (both normal powers of two in
//!      `[-75, 64]`), returning `ieee_mul(ieee_mul(poly, 2^s1), 2^s2)`.
//! - **Source-defined reciprocal square root ([`ieee_rsqrt_f32`], `fwe_ieee_rsqrt_f32`):**
//!   1. `±0.0 -> ±Inf`, `NaN -> quiet NaN (u | 0x0040_0000)`, negative (including `-Inf`)
//!      `-> 0x7fc0_0000`, `+Inf -> +0.0`.
//!   2. Normalize `|x| = 2^exp * (1 + frac * 2^-23)`, split `odd = exp & 1`, `k = (exp - odd) / 2`,
//!      and `scale = 2^-k` (always normal, `-k in [-63, 75]`). Exact even powers of two
//!      (`odd == 0 && frac == 0`) return `scale` directly.
//!   3. Form `m = 2^odd * (1 + frac * 2^-23) in [1, 4)`, linear seed `y0 = ieee_fma(c1, m, c0)`
//!      (`even: (0x3fa4_1a42, 0xbe94_f209)`, `odd: (0x3f68_3f68, 0xbdce_739d)`), three Newton-
//!      Raphson iterations `yy = ieee_mul(y, y); err = ieee_fma(-m, yy, 1.0);
//!      half_y = ieee_mul(0.5, y); y_next = ieee_fma(half_y, err, y)`, and return
//!      `ieee_mul(y3, scale)`.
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
//!    `q0 = ieee_mul(amax, C_127)`, `rem = ieee_fma(-127.0, q0, amax)`,
//!    `d = ieee_fma(rem, C_127, q0)`.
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
//!   `sub = lane % 4`, `kbx = (lane / 4) + 8 * step`. `sumi = sum_{k=0..8} w[8*sub+k] * y.qs[8*sub+k]`,
//!   `scale = ieee_mul(f16_to_f32(w.d), f16_to_f32(y.d))`,
//!   `acc[lane] = ieee_fma(scale, sumi as f32, acc[lane])`.
//! - **`Q2_K`** (`256` elements/super-block, 8 lanes/super-block, 4 super-blocks/wave step):
//!   `t = lane % 8`, `kbx = (lane / 8) + 4 * step`, `half_128 = t / 4`, `sub8 = 8 * (t % 4)`,
//!   `sub16 = (t % 4) / 2`. Across `j in 0..4` (`yb = y[8*kbx + 4*half_128 + j]`,
//!   `sc_byte = block.scales[8*half_128 + 2*j + sub16]`): accumulate `sumf_d` and `sumf_m` via
//!   `ieee_fma(f16_to_f32(yb.d), (sumi_d * (sc_byte & 0x0f)) as f32, sumf_d)` and
//!   `ieee_fma(f16_to_f32(yb.d), (sumi_m * (sc_byte >> 4)) as f32, sumf_m)`, then
//!   `term_min = ieee_mul(f16_to_f32(block.dmin), sumf_m)`,
//!   `acc[lane] = ieee_add(acc[lane], ieee_fma(f16_to_f32(block.d), sumf_d, -term_min))`.
//! - **`Q3_K`** (`256` elements/super-block, 8 lanes/super-block, 4 super-blocks/wave step):
//!   `t = lane % 8`, `kbx = (lane / 8) + 4 * step`, `half_128 = t / 4`, `sub8 = 8 * (t % 4)`,
//!   `sub16 = (t % 4) / 2`. Unpack 16 6-bit scales (`sc - 32`). Across `j in 0..4`
//!   (`yb = y[8*kbx + 4*half_128 + j]`, high-mask bit `4*half_128 + j` in `block.hmask[sub8+k]`):
//!   `sumf = ieee_fma(f16_to_f32(yb.d), (sumi * sc) as f32, sumf)`, then
//!   `acc[lane] = ieee_fma(f16_to_f32(block.d), sumf, acc[lane])`.
//! - **`Q4_K` & `Q5_K`** (`256` elements/super-block, 16 lanes/super-block, 2 super-blocks/wave step):
//!   `t = lane % 16`, `kbx = (lane / 16) + 2 * step`, `q_group = t / 4`, `sub = 4 * (t % 4)`.
//!   For `i in 0..2` (`s = 2 * q_group + i`, 6-bit `(sc_i, m_i)`, `yb = y[8 * kbx + s]`):
//!   `sumf_d` and `sumf_m` fold via `ieee_fma`, `term_min = ieee_mul(f16_to_f32(block.dmin), sumf_m)`,
//!   `acc[lane] = ieee_add(acc[lane], ieee_fma(f16_to_f32(block.d), sumf_d, -term_min))`.
//! - **`Q6_K`** (`256` elements/super-block, 16 lanes/super-block, 2 super-blocks/wave step):
//!   `t = lane % 16`, `kbx = (lane / 16) + 2 * step`, `half_128 = t / 8`, `q_pair = (t % 8) / 4`,
//!   `sub8 = 8 * (t % 4)`, `bq8_offset = 4 * half_128 + q_pair`,
//!   `scale_offset = 8 * half_128 + 2 * q_pair + (sub8 / 16)`. Across `i in 0..2`:
//!   `sumf = ieee_fma(f16_to_f32(yb.d), (sumi * sc) as f32, sumf)`,
//!   `acc[lane] = ieee_fma(f16_to_f32(block.d), sumf, acc[lane])`.
//! - **`IQ2_XS`** (`256` elements/super-block, 8 lanes/super-block, 4 super-blocks/wave step):
//!   `t = lane % 8`, `kbx = (lane / 8) + 4 * step`, `yb = y[8*kbx + t]`, `sc_byte = block.scales[t]`.
//!   Decode 4 `u16` lattice/sign codes via [`crate::ggml_quant::IQ2XS_GRID`] and even-parity 8th
//!   sign bit into 16-element integer sums `sumi0` and `sumi1`, form exact integer
//!   `isum = (2 * (sc_byte & 0x0f) + 1) * sumi0 + (2 * (sc_byte >> 4) + 1) * sumi1`,
//!   `scale = ieee_mul(ieee_mul(f16_to_f32(block.d), f16_to_f32(yb.d)), 0.125)`,
//!   `acc[lane] = ieee_fma(scale, isum as f32, acc[lane])`.
//! - **`IQ3_XXS`** (`256` elements/super-block, 8 lanes/super-block, 4 super-blocks/wave step):
//!   `t = lane % 8`, `kbx = (lane / 8) + 4 * step`, `yb = y[8*kbx + t]`, `aux32` packed signs/scale.
//!   Decode 8 [`crate::ggml_quant::IQ3XXS_GRID`] codewords into 32-element integer sum `sumi`, form
//!   exact integer `isum = (2 * (aux32 >> 28) + 1) * sumi`,
//!   `scale = ieee_mul(ieee_mul(f16_to_f32(block.d), f16_to_f32(yb.d)), 0.25)`,
//!   `acc[lane] = ieee_fma(scale, isum as f32, acc[lane])`.
//! - **`IQ4_XS`** (`256` elements/super-block, 8 lanes/super-block, 4 super-blocks/wave step):
//!   `t = lane % 8`, `kbx = (lane / 8) + 4 * step`, `yb = y[8*kbx + t]`. Decode 32 non-linear
//!   [`crate::quant::KVALUES_IQ4NL`] weights via [`crate::quant::Iq4XsBlock`] into `sumi`,
//!   `isum = block.sub_block_scale(t) * sumi`,
//!   `scale = ieee_mul(block.d(), f16_to_f32(yb.d))`,
//!   `acc[lane] = ieee_fma(scale, isum as f32, acc[lane])`.

use crate::ggml_quant::{IQ2XS_GRID, IQ3XXS_GRID, QuantType, get_scale_min_k4, iq_signs_parity};
use crate::quant::{
    IQ4_XS_BLOCK_BYTES, Iq4XsBlock, Q8_0_BLOCK_BYTES, QuantError, f16_to_f32, f32_to_f16,
};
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

/// Linear reciprocal-square-root seed coefficients on `[1, 2)` (`odd == 0`) and `[2, 4)` (`odd == 1`).
const RSQRT_SEED_EVEN_C0: f32 = f32::from_bits(0x3fa4_1a42);
const RSQRT_SEED_EVEN_C1: f32 = f32::from_bits(0xbe94_f209);
const RSQRT_SEED_ODD_C0: f32 = f32::from_bits(0x3f68_3f68);
const RSQRT_SEED_ODD_C1: f32 = f32::from_bits(0xbdce_739d);

/// Canonical positive quiet NaN returned when both operands of [`ieee_max`] are NaN.
const CANONICAL_QNAN_BITS: u32 = 0x7fc0_0000;

/// First `f32` input (`88.72283935546875`) whose IEEE binary32 exponential overflows to `+Inf`.
const EXP_OVERFLOW_THRESHOLD: f32 = f32::from_bits(0x42b1_7218);

/// First `f32` input (`-103.97208404541016`) whose IEEE binary32 exponential underflows to `+0.0`.
const EXP_UNDERFLOW_THRESHOLD: f32 = f32::from_bits(0xc2cf_f1b5);

/// `1 / ln(2)` rounded to IEEE-754 binary32 (`0x3fb8_aa3b`).
const EXP_INV_LN2: f32 = f32::from_bits(0x3fb8_aa3b);

/// Round-to-nearest-integer shifter `1.5 * 2^23` (`12_582_912.0`, `0x4b40_0000`).
const EXP_RINT_MAGIC: f32 = f32::from_bits(0x4b40_0000);

/// High Cody-Waite `ln(2)` constant (`0x3f31_7200`, low 8 mantissa bits zero so `kf * LN2_HI` is
/// exact for every `|k| <= 256`).
const EXP_LN2_HI: f32 = f32::from_bits(0x3f31_7200);

/// Low Cody-Waite `ln(2)` constant (`ln(2) - EXP_LN2_HI`, `0x35bf_be8e`).
const EXP_LN2_LO: f32 = f32::from_bits(0x35bf_be8e);

/// Degree-7 Horner polynomial coefficients for `exp(r)` on `[-ln(2)/2, ln(2)/2]`.
const EXP_POLY_C7: f32 = f32::from_bits(0x3950_0d01);
const EXP_POLY_C6: f32 = f32::from_bits(0x3ab6_0b61);
const EXP_POLY_C5: f32 = f32::from_bits(0x3c08_8889);
const EXP_POLY_C4: f32 = f32::from_bits(0x3d2a_aaab);
const EXP_POLY_C3: f32 = f32::from_bits(0x3e2a_aaab);
const EXP_POLY_C2: f32 = f32::from_bits(0x3f00_0000);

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

/// Commutative, associative IEEE-754 `maxNum` primitive matching `fwe_ieee_max_f32` in the device
/// kernel preludes bit-for-bit: non-NaN beats NaN, `(NaN, NaN)` yields canonical quiet NaN
/// `0x7fc0_0000`, and `+0.0` beats `-0.0`.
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

/// Source-defined division-free IEEE-754 binary32 Newton-Raphson reciprocal (`1.0 / x`) matching
/// `fwe_ieee_rcp_f32` in the device kernel preludes bit-for-bit.
///
/// Uses only bit normalization, [`ieee_fma`], and [`ieee_mul`]; preserves signed zero, `±Inf`,
/// quiet NaNs, exact powers of two (normal and subnormal), and normal/subnormal reciprocals across
/// the entire binary32 domain (`<= 1` ULP everywhere).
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

    let m = f32::from_bits(0x3f80_0000 | frac);
    let y0 = ieee_fma(RCP_SEED_C1, m, RCP_SEED_C0);
    let e1 = ieee_fma(-m, y0, 1.0_f32);
    let y1 = ieee_fma(y0, e1, y0);
    let e2 = ieee_fma(-m, y1, 1.0_f32);
    let y2 = ieee_fma(y1, e2, y1);
    let e3 = ieee_fma(-m, y2, 1.0_f32);
    let y3 = ieee_fma(y2, e3, y2);

    let signed_y3 = f32::from_bits(sign | y3.to_bits());
    let neg_exp = -exp;
    let s1 = neg_exp / 2;
    let s2 = neg_exp - s1;
    let scaled_half = ieee_mul(signed_y3, normal_exp2_i32(s1));
    ieee_mul(scaled_half, normal_exp2_i32(s2))
}

/// Source-defined Cody-Waite degree-7 Horner `fma` exponential (`e^x`) matching `fwe_ieee_exp_f32`
/// in the device kernel preludes bit-for-bit (`<= 1` ULP across the entire binary32 domain,
/// including subnormal outputs).
#[must_use]
pub fn ieee_exp_f32(x: f32) -> f32 {
    let u = x.to_bits();
    let abs_u = u & 0x7fff_ffff;
    if abs_u > 0x7f80_0000 {
        return f32::from_bits(u | 0x0040_0000);
    }
    if x >= EXP_OVERFLOW_THRESHOLD {
        return f32::INFINITY;
    }
    if x <= EXP_UNDERFLOW_THRESHOLD {
        return 0.0_f32;
    }

    let kf = ieee_sub(ieee_fma(x, EXP_INV_LN2, EXP_RINT_MAGIC), EXP_RINT_MAGIC);
    let k = kf as i32;
    let r_hi = ieee_fma(-kf, EXP_LN2_HI, x);
    let r = ieee_fma(-kf, EXP_LN2_LO, r_hi);

    let mut p = EXP_POLY_C7;
    p = ieee_fma(p, r, EXP_POLY_C6);
    p = ieee_fma(p, r, EXP_POLY_C5);
    p = ieee_fma(p, r, EXP_POLY_C4);
    p = ieee_fma(p, r, EXP_POLY_C3);
    p = ieee_fma(p, r, EXP_POLY_C2);
    p = ieee_fma(p, r, 1.0_f32);
    let poly = ieee_fma(p, r, 1.0_f32);

    let s1 = k / 2;
    let s2 = k - s1;
    let scaled_half = ieee_mul(poly, normal_exp2_i32(s1));
    ieee_mul(scaled_half, normal_exp2_i32(s2))
}

/// Source-defined division-free IEEE-754 binary32 reciprocal square root (`1 / sqrt(x)`) matching
/// `fwe_ieee_rsqrt_f32` in the device kernel preludes bit-for-bit (`<= 1` ULP across the entire
/// positive binary32 domain, including subnormal inputs and exact even powers of two).
#[must_use]
pub fn ieee_rsqrt_f32(x: f32) -> f32 {
    let u = x.to_bits();
    let sign = u & 0x8000_0000;
    let abs_u = u & 0x7fff_ffff;

    if abs_u == 0 {
        return f32::from_bits(sign | 0x7f80_0000);
    }
    if abs_u > 0x7f80_0000 {
        return f32::from_bits(u | 0x0040_0000);
    }
    if sign != 0 {
        return f32::from_bits(CANONICAL_QNAN_BITS);
    }
    if abs_u == 0x7f80_0000 {
        return 0.0_f32;
    }

    let (exp, frac) = if abs_u >= 0x0080_0000 {
        (((abs_u >> 23) as i32) - 127, abs_u & 0x007f_ffff)
    } else {
        let shift = abs_u.leading_zeros() - 8;
        let norm = abs_u << shift;
        (-126 - (shift as i32), norm & 0x007f_ffff)
    };

    let odd = exp & 1;
    let k = (exp - odd) / 2;
    let scale = normal_exp2_i32(-k);
    if odd == 0 && frac == 0 {
        return scale;
    }

    let m = f32::from_bits((((127 + odd) as u32) << 23) | frac);
    let (c0, c1) = if odd == 0 {
        (RSQRT_SEED_EVEN_C0, RSQRT_SEED_EVEN_C1)
    } else {
        (RSQRT_SEED_ODD_C0, RSQRT_SEED_ODD_C1)
    };
    let y0 = ieee_fma(c1, m, c0);
    let y1 = {
        let yy = ieee_mul(y0, y0);
        let err = ieee_fma(-m, yy, 1.0_f32);
        let half_y = ieee_mul(0.5_f32, y0);
        ieee_fma(half_y, err, y0)
    };
    let y2 = {
        let yy = ieee_mul(y1, y1);
        let err = ieee_fma(-m, yy, 1.0_f32);
        let half_y = ieee_mul(0.5_f32, y1);
        ieee_fma(half_y, err, y1)
    };
    let y3 = {
        let yy = ieee_mul(y2, y2);
        let err = ieee_fma(-m, yy, 1.0_f32);
        let half_y = ieee_mul(0.5_f32, y2);
        ieee_fma(half_y, err, y2)
    };
    ieee_mul(y3, scale)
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
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq2Xs,
    Iq3Xxs,
    Iq4Xs,
}

impl IeeeDotWeight {
    /// All quantized weight formats covered by [`IeeeDotWeight`].
    pub const ALL: [Self; 9] = [
        Self::Q8_0,
        Self::Q2K,
        Self::Q3K,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
        Self::Iq2Xs,
        Self::Iq3Xxs,
        Self::Iq4Xs,
    ];

    /// Underlying [`QuantType`].
    #[must_use]
    pub const fn quant_type(self) -> QuantType {
        match self {
            Self::Q8_0 => QuantType::Q8_0,
            Self::Q2K => QuantType::Q2K,
            Self::Q3K => QuantType::Q3K,
            Self::Q4K => QuantType::Q4K,
            Self::Q5K => QuantType::Q5K,
            Self::Q6K => QuantType::Q6K,
            Self::Iq2Xs => QuantType::Iq2Xs,
            Self::Iq3Xxs => QuantType::Iq3Xxs,
            Self::Iq4Xs => QuantType::Iq4Xs,
        }
    }
}

impl TryFrom<QuantType> for IeeeDotWeight {
    type Error = QuantError;

    fn try_from(qtype: QuantType) -> Result<Self, Self::Error> {
        match qtype {
            QuantType::Q8_0 => Ok(Self::Q8_0),
            QuantType::Q2K => Ok(Self::Q2K),
            QuantType::Q3K => Ok(Self::Q3K),
            QuantType::Q4K => Ok(Self::Q4K),
            QuantType::Q5K => Ok(Self::Q5K),
            QuantType::Q6K => Ok(Self::Q6K),
            QuantType::Iq2Xs => Ok(Self::Iq2Xs),
            QuantType::Iq3Xxs => Ok(Self::Iq3Xxs),
            QuantType::Iq4Xs => Ok(Self::Iq4Xs),
            QuantType::F32
            | QuantType::F16
            | QuantType::Bf16
            | QuantType::Iq3S
            | QuantType::Iq4Nl => Err(QuantError::NoReferenceDot(qtype)),
        }
    }
}

/// Computes `WAVE_LANES`-wide lane accumulators before horizontal xor butterfly reduction.
/// Production code instantiates only `WAVE_LANES = 32` ([`IEEE_LANE32_LANES`]).
fn lane_accumulators_for_wave<const WAVE_LANES: usize>(
    weight: IeeeDotWeight,
    row: &[u8],
    q8_1_activation: &[u8],
) -> Result<[f32; WAVE_LANES], QuantError> {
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
        IeeeDotWeight::Q8_0 => lanes_q8_0::<WAVE_LANES>(row, y_blocks),
        IeeeDotWeight::Q2K => lanes_q2_k::<WAVE_LANES>(row, y_blocks),
        IeeeDotWeight::Q3K => lanes_q3_k::<WAVE_LANES>(row, y_blocks),
        IeeeDotWeight::Q4K => lanes_q4_k::<WAVE_LANES>(row, y_blocks),
        IeeeDotWeight::Q5K => lanes_q5_k::<WAVE_LANES>(row, y_blocks),
        IeeeDotWeight::Q6K => lanes_q6_k::<WAVE_LANES>(row, y_blocks),
        IeeeDotWeight::Iq2Xs => lanes_iq2_xs::<WAVE_LANES>(row, y_blocks),
        IeeeDotWeight::Iq3Xxs => lanes_iq3_xxs::<WAVE_LANES>(row, y_blocks),
        IeeeDotWeight::Iq4Xs => lanes_iq4_xs::<WAVE_LANES>(row, y_blocks),
    })
}

/// Computes one [`ReferenceOrder::IeeeLane32`] dot product between an encoded `weight` row and a
/// `block_q8_1`-encoded activation row.
pub fn vec_dot_ieee_lane32(
    weight: IeeeDotWeight,
    row: &[u8],
    q8_1_activation: &[u8],
) -> Result<f32, QuantError> {
    let lanes = lane_accumulators_for_wave::<IEEE_LANE32_LANES>(weight, row, q8_1_activation)?;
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

/// `Q8_0` lane accumulators: 4 lanes per 32-element block (`sub = lane % 4`, 8 elements/lane).
fn lanes_q8_0<const WAVE_LANES: usize>(
    row: &[u8],
    y_blocks: &[[u8; Q8_1_BLOCK_BYTES]],
) -> [f32; WAVE_LANES] {
    let w_blocks = row.as_chunks::<Q8_0_BLOCK_BYTES>().0;
    let nb = w_blocks.len();
    let step = WAVE_LANES / 4;
    let mut acc = [0.0_f32; WAVE_LANES];

    for (lane, lane_acc) in acc.iter_mut().enumerate() {
        let kbx0 = lane / 4;
        let sub = lane % 4;
        let elem_off = 8 * sub;
        let mut sum = 0.0_f32;
        for kbx in (kbx0..nb).step_by(step) {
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

/// `Q2_K` lane accumulators: 8 lanes per 256-element super-block (`t = lane % 8`).
fn lanes_q2_k<const WAVE_LANES: usize>(
    row: &[u8],
    y_blocks: &[[u8; Q8_1_BLOCK_BYTES]],
) -> [f32; WAVE_LANES] {
    const Q2_K_BYTES: usize = 84;
    let w_blocks = row.as_chunks::<Q2_K_BYTES>().0;
    let nb = w_blocks.len();
    let step = WAVE_LANES / 8;
    let mut acc = [0.0_f32; WAVE_LANES];

    for (lane, lane_acc) in acc.iter_mut().enumerate() {
        let kbx0 = lane / 8;
        let t = lane % 8;
        let half_128 = t / 4;
        let sub8 = 8 * (t % 4);
        let sub16 = (t % 4) / 2;
        let mut sum = 0.0_f32;

        for kbx in (kbx0..nb).step_by(step) {
            let wb = &w_blocks[kbx];
            let scales = &wb[0..16];
            let qs_half = &wb[16 + 32 * half_128..16 + 32 * (half_128 + 1)];
            let d = f16_le(wb, 80);
            let dmin = f16_le(wb, 82);

            let mut sumf_d = 0.0_f32;
            let mut sumf_m = 0.0_f32;
            for j in 0..4 {
                let yb = &y_blocks[8 * kbx + 4 * half_128 + j];
                let d8 = f16_le(yb, 0);
                let sc_byte = scales[8 * half_128 + 2 * j + sub16];
                let sc = i32::from(sc_byte & 0x0f);
                let m = i32::from(sc_byte >> 4);
                let shift = 2 * j;

                let mut sumi_d = 0i32;
                let mut sumi_m = 0i32;
                for k in 0..8 {
                    let wq = i32::from((qs_half[sub8 + k] >> shift) & 0x03);
                    let yq = i32::from(yb[4 + sub8 + k] as i8);
                    sumi_d += wq * yq;
                    sumi_m += yq;
                }
                sumf_d = ieee_fma(d8, (sumi_d * sc) as f32, sumf_d);
                sumf_m = ieee_fma(d8, (sumi_m * m) as f32, sumf_m);
            }
            let term_min = ieee_mul(dmin, sumf_m);
            let block_val = ieee_fma(d, sumf_d, -term_min);
            sum = ieee_add(sum, block_val);
        }
        *lane_acc = sum;
    }
    acc
}

/// Unpacks the 12-byte `Q3_K` packed scale field into 16 6-bit unsigned scale bytes (`0..64`).
#[inline]
fn unpack_q3_k_scales(sc_raw: &[u8]) -> [u8; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let a0 = u32::from_le_bytes([sc_raw[0], sc_raw[1], sc_raw[2], sc_raw[3]]);
    let a1 = u32::from_le_bytes([sc_raw[4], sc_raw[5], sc_raw[6], sc_raw[7]]);
    let tmp = u32::from_le_bytes([sc_raw[8], sc_raw[9], sc_raw[10], sc_raw[11]]);

    let u0 = (a0 & KMASK2) | ((tmp & KMASK1) << 4);
    let u1 = (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let u2 = ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    let u3 = ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);

    let mut scales = [0u8; 16];
    scales[0..4].copy_from_slice(&u0.to_le_bytes());
    scales[4..8].copy_from_slice(&u1.to_le_bytes());
    scales[8..12].copy_from_slice(&u2.to_le_bytes());
    scales[12..16].copy_from_slice(&u3.to_le_bytes());
    scales
}

/// `Q3_K` lane accumulators: 8 lanes per 256-element super-block (`t = lane % 8`).
fn lanes_q3_k<const WAVE_LANES: usize>(
    row: &[u8],
    y_blocks: &[[u8; Q8_1_BLOCK_BYTES]],
) -> [f32; WAVE_LANES] {
    const Q3_K_BYTES: usize = 110;
    let w_blocks = row.as_chunks::<Q3_K_BYTES>().0;
    let nb = w_blocks.len();
    let step = WAVE_LANES / 8;
    let mut acc = [0.0_f32; WAVE_LANES];

    for (lane, lane_acc) in acc.iter_mut().enumerate() {
        let kbx0 = lane / 8;
        let t = lane % 8;
        let half_128 = t / 4;
        let sub8 = 8 * (t % 4);
        let sub16 = (t % 4) / 2;
        let mut sum = 0.0_f32;

        for kbx in (kbx0..nb).step_by(step) {
            let wb = &w_blocks[kbx];
            let hm = &wb[0..32];
            let qs_half = &wb[32 + 32 * half_128..32 + 32 * (half_128 + 1)];
            let scales = unpack_q3_k_scales(&wb[96..108]);
            let d = f16_le(wb, 108);

            let mut sumf = 0.0_f32;
            for j in 0..4 {
                let yb = &y_blocks[8 * kbx + 4 * half_128 + j];
                let d8 = f16_le(yb, 0);
                let sc = i32::from(scales[8 * half_128 + 2 * j + sub16]) - 32;
                let shift = 2 * j;
                let hbit = 4 * half_128 + j;

                let mut sumi = 0i32;
                for k in 0..8 {
                    let low = i32::from((qs_half[sub8 + k] >> shift) & 0x03);
                    let hsub = if ((hm[sub8 + k] >> hbit) & 0x01) != 0 {
                        0
                    } else {
                        4
                    };
                    let yq = i32::from(yb[4 + sub8 + k] as i8);
                    sumi += (low - hsub) * yq;
                }
                sumf = ieee_fma(d8, (sumi * sc) as f32, sumf);
            }
            sum = ieee_fma(d, sumf, sum);
        }
        *lane_acc = sum;
    }
    acc
}

/// `Q4_K` lane accumulators: 16 lanes per 256-element super-block (`t = lane % 16`).
fn lanes_q4_k<const WAVE_LANES: usize>(
    row: &[u8],
    y_blocks: &[[u8; Q8_1_BLOCK_BYTES]],
) -> [f32; WAVE_LANES] {
    const Q4_K_BYTES: usize = 144;
    let w_blocks = row.as_chunks::<Q4_K_BYTES>().0;
    let nb = w_blocks.len();
    let step = WAVE_LANES / 16;
    let mut acc = [0.0_f32; WAVE_LANES];

    for (lane, lane_acc) in acc.iter_mut().enumerate() {
        let kbx0 = lane / 16;
        let t = lane % 16;
        let q_group = t / 4;
        let sub = 4 * (t % 4);
        let mut sum = 0.0_f32;

        for kbx in (kbx0..nb).step_by(step) {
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

/// `Q5_K` lane accumulators: 16 lanes per 256-element super-block (`t = lane % 16`).
fn lanes_q5_k<const WAVE_LANES: usize>(
    row: &[u8],
    y_blocks: &[[u8; Q8_1_BLOCK_BYTES]],
) -> [f32; WAVE_LANES] {
    const Q5_K_BYTES: usize = 176;
    let w_blocks = row.as_chunks::<Q5_K_BYTES>().0;
    let nb = w_blocks.len();
    let step = WAVE_LANES / 16;
    let mut acc = [0.0_f32; WAVE_LANES];

    for (lane, lane_acc) in acc.iter_mut().enumerate() {
        let kbx0 = lane / 16;
        let t = lane % 16;
        let q_group = t / 4;
        let sub = 4 * (t % 4);
        let mut sum = 0.0_f32;

        for kbx in (kbx0..nb).step_by(step) {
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

/// `Q6_K` lane accumulators: 16 lanes per 256-element super-block (`t = lane % 16`).
fn lanes_q6_k<const WAVE_LANES: usize>(
    row: &[u8],
    y_blocks: &[[u8; Q8_1_BLOCK_BYTES]],
) -> [f32; WAVE_LANES] {
    const Q6_K_BYTES: usize = 210;
    let w_blocks = row.as_chunks::<Q6_K_BYTES>().0;
    let nb = w_blocks.len();
    let step = WAVE_LANES / 16;
    let mut acc = [0.0_f32; WAVE_LANES];

    for (lane, lane_acc) in acc.iter_mut().enumerate() {
        let kbx0 = lane / 16;
        let t = lane % 16;
        let half_128 = t / 8;
        let q_pair = (t % 8) / 4;
        let sub8 = 8 * (t % 4);
        let bq8_offset = 4 * half_128 + q_pair;
        let scale_offset = 8 * half_128 + 2 * q_pair + (sub8 / 16);
        let mut sum = 0.0_f32;

        for kbx in (kbx0..nb).step_by(step) {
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

/// `IQ2_XS` lane accumulators: 8 lanes per 256-element super-block (`t = lane % 8`).
fn lanes_iq2_xs<const WAVE_LANES: usize>(
    row: &[u8],
    y_blocks: &[[u8; Q8_1_BLOCK_BYTES]],
) -> [f32; WAVE_LANES] {
    const IQ2_XS_BYTES: usize = 74;
    let w_blocks = row.as_chunks::<IQ2_XS_BYTES>().0;
    let nb = w_blocks.len();
    let step = WAVE_LANES / 8;
    let mut acc = [0.0_f32; WAVE_LANES];

    for (lane, lane_acc) in acc.iter_mut().enumerate() {
        let kbx0 = lane / 8;
        let t = lane % 8;
        let mut sum = 0.0_f32;

        for kbx in (kbx0..nb).step_by(step) {
            let wb = &w_blocks[kbx];
            let d = f16_le(wb, 0);
            let codes = &wb[2 + 8 * t..2 + 8 * (t + 1)];
            let sc_byte = wb[66 + t];
            let yb = &y_blocks[8 * kbx + t];
            let d8 = f16_le(yb, 0);

            let mut sumi0 = 0i32;
            let mut sumi1 = 0i32;
            for l in 0..4 {
                let code = u16::from_le_bytes([codes[2 * l], codes[2 * l + 1]]);
                let grid = IQ2XS_GRID[usize::from(code & 511)].to_le_bytes();
                let signs = iq_signs_parity((code >> 9) as u8);
                let mut group_sum = 0i32;
                for j in 0..8 {
                    let g = i32::from(grid[j]);
                    let wq = if (signs & (1u8 << j)) != 0 { -g } else { g };
                    let yq = i32::from(yb[4 + 8 * l + j] as i8);
                    group_sum += wq * yq;
                }
                if l < 2 {
                    sumi0 += group_sum;
                } else {
                    sumi1 += group_sum;
                }
            }

            let ls0 = 2 * i32::from(sc_byte & 0x0f) + 1;
            let ls1 = 2 * i32::from(sc_byte >> 4) + 1;
            let isum = ls0 * sumi0 + ls1 * sumi1;
            let scale = ieee_mul(ieee_mul(d, d8), 0.125_f32);
            sum = ieee_fma(scale, isum as f32, sum);
        }
        *lane_acc = sum;
    }
    acc
}

/// `IQ3_XXS` lane accumulators: 8 lanes per 256-element super-block (`t = lane % 8`).
fn lanes_iq3_xxs<const WAVE_LANES: usize>(
    row: &[u8],
    y_blocks: &[[u8; Q8_1_BLOCK_BYTES]],
) -> [f32; WAVE_LANES] {
    const IQ3_XXS_BYTES: usize = 98;
    let w_blocks = row.as_chunks::<IQ3_XXS_BYTES>().0;
    let nb = w_blocks.len();
    let step = WAVE_LANES / 8;
    let mut acc = [0.0_f32; WAVE_LANES];

    for (lane, lane_acc) in acc.iter_mut().enumerate() {
        let kbx0 = lane / 8;
        let t = lane % 8;
        let mut sum = 0.0_f32;

        for kbx in (kbx0..nb).step_by(step) {
            let wb = &w_blocks[kbx];
            let d = f16_le(wb, 0);
            let qs = &wb[2 + 8 * t..2 + 8 * (t + 1)];
            let ss_off = 66 + 4 * t;
            let aux32 =
                u32::from_le_bytes([wb[ss_off], wb[ss_off + 1], wb[ss_off + 2], wb[ss_off + 3]]);
            let yb = &y_blocks[8 * kbx + t];
            let d8 = f16_le(yb, 0);

            let mut sumi = 0i32;
            for l in 0..4 {
                let signs = iq_signs_parity(((aux32 >> (7 * l)) & 127) as u8);
                let grid1 = IQ3XXS_GRID[usize::from(qs[2 * l])].to_le_bytes();
                let grid2 = IQ3XXS_GRID[usize::from(qs[2 * l + 1])].to_le_bytes();
                for j in 0..4 {
                    let g1 = i32::from(grid1[j]);
                    let w1 = if (signs & (1u8 << j)) != 0 { -g1 } else { g1 };
                    let g2 = i32::from(grid2[j]);
                    let w2 = if (signs & (1u8 << (j + 4))) != 0 {
                        -g2
                    } else {
                        g2
                    };
                    let y1 = i32::from(yb[4 + 8 * l + j] as i8);
                    let y2 = i32::from(yb[4 + 8 * l + 4 + j] as i8);
                    sumi += w1 * y1 + w2 * y2;
                }
            }

            let ls = 2 * ((aux32 >> 28) as i32) + 1;
            let isum = ls * sumi;
            let scale = ieee_mul(ieee_mul(d, d8), 0.25_f32);
            sum = ieee_fma(scale, isum as f32, sum);
        }
        *lane_acc = sum;
    }
    acc
}

/// `IQ4_XS` lane accumulators: 8 lanes per 256-element super-block (`t = lane % 8`).
fn lanes_iq4_xs<const WAVE_LANES: usize>(
    row: &[u8],
    y_blocks: &[[u8; Q8_1_BLOCK_BYTES]],
) -> [f32; WAVE_LANES] {
    let w_blocks = row.as_chunks::<IQ4_XS_BLOCK_BYTES>().0;
    let nb = w_blocks.len();
    let step = WAVE_LANES / 8;
    let mut acc = [0.0_f32; WAVE_LANES];

    for (lane, lane_acc) in acc.iter_mut().enumerate() {
        let kbx0 = lane / 8;
        let t = lane % 8;
        let mut sum = 0.0_f32;

        for kbx in (kbx0..nb).step_by(step) {
            let block = Iq4XsBlock::from_array(&w_blocks[kbx]);
            let yb = &y_blocks[8 * kbx + t];
            let d8 = f16_le(yb, 0);

            let mut sumi = 0i32;
            for pos in 0..32 {
                let wq = i32::from(block.weight_q4(t, pos));
                let yq = i32::from(yb[4 + pos] as i8);
                sumi += wq * yq;
            }
            let isum = block.sub_block_scale(t) * sumi;
            let scale = ieee_mul(block.d(), d8);
            sum = ieee_fma(scale, isum as f32, sum);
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

    fn ftz_f32(x: f32) -> f32 {
        let u = x.to_bits();
        if (u & 0x7f80_0000) == 0 {
            f32::from_bits(u & 0x8000_0000)
        } else {
            x
        }
    }

    fn ftz_f16(bits16: u16) -> u16 {
        if (bits16 & 0x7c00) == 0 {
            bits16 & 0x8000
        } else {
            bits16
        }
    }

    /// Negative-control helper: evaluates the exact same per-block FMA sequence on a 16-lane
    /// sub-group (`WAVE_LANES = 16`, 4-stage `8, 4, 2, 1` xor tree) instead of 32 lanes.
    fn wrong_16lane_vec_dot(
        weight: IeeeDotWeight,
        row: &[u8],
        q8_1_activation: &[u8],
    ) -> Result<f32, QuantError> {
        let mut lanes16 = lane_accumulators_for_wave::<16>(weight, row, q8_1_activation)?;
        for off in [8usize, 4, 2, 1] {
            let prev = lanes16;
            for i in 0..16 {
                lanes16[i] = ieee_add(prev[i], prev[i ^ off]);
            }
        }
        Ok(lanes16[0])
    }

    fn write_block_scale_headers(
        weight: IeeeDotWeight,
        blk: &mut [u8],
        scale_bits: u16,
        min_bits: u16,
    ) {
        match weight {
            IeeeDotWeight::Q8_0
            | IeeeDotWeight::Iq2Xs
            | IeeeDotWeight::Iq3Xxs
            | IeeeDotWeight::Iq4Xs => {
                blk[0..2].copy_from_slice(&scale_bits.to_le_bytes());
            }
            IeeeDotWeight::Q2K => {
                blk[80..82].copy_from_slice(&scale_bits.to_le_bytes());
                blk[82..84].copy_from_slice(&min_bits.to_le_bytes());
            }
            IeeeDotWeight::Q3K => {
                blk[108..110].copy_from_slice(&scale_bits.to_le_bytes());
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

    fn flush_weight_subnormal_headers(weight: IeeeDotWeight, row: &mut [u8]) {
        let bb = weight.quant_type().block_bytes();
        for blk in row.chunks_exact_mut(bb) {
            match weight {
                IeeeDotWeight::Q8_0
                | IeeeDotWeight::Iq2Xs
                | IeeeDotWeight::Iq3Xxs
                | IeeeDotWeight::Iq4Xs => {
                    let d16 = ftz_f16(u16::from_le_bytes([blk[0], blk[1]]));
                    blk[0..2].copy_from_slice(&d16.to_le_bytes());
                }
                IeeeDotWeight::Q2K => {
                    let d16 = ftz_f16(u16::from_le_bytes([blk[80], blk[81]]));
                    let m16 = ftz_f16(u16::from_le_bytes([blk[82], blk[83]]));
                    blk[80..82].copy_from_slice(&d16.to_le_bytes());
                    blk[82..84].copy_from_slice(&m16.to_le_bytes());
                }
                IeeeDotWeight::Q3K => {
                    let d16 = ftz_f16(u16::from_le_bytes([blk[108], blk[109]]));
                    blk[108..110].copy_from_slice(&d16.to_le_bytes());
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
    }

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
        flush_weight_subnormal_headers(weight, &mut flushed_row);
        let mut lanes = lane_accumulators_for_wave::<IEEE_LANE32_LANES>(weight, &flushed_row, &xq)?;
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
            write_block_scale_headers(weight, blk, scale_bits, min_bits);
        }
        out
    }

    #[test]
    fn div_127_rcp_exp_max_and_q8_1_validation_match_ieee_contract() -> Result<(), QuantError> {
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

        // Exact `ieee_exp_f32` identity, overflow, and underflow boundaries.
        assert_eq!(ieee_exp_f32(0.0_f32).to_bits(), 1.0_f32.to_bits());
        assert_eq!(ieee_exp_f32(-0.0_f32).to_bits(), 1.0_f32.to_bits());
        assert_eq!(ieee_exp_f32(f32::INFINITY).to_bits(), 0x7f80_0000);
        assert_eq!(ieee_exp_f32(f32::NEG_INFINITY).to_bits(), 0x0000_0000);
        assert!(ieee_exp_f32(f32::NAN).is_nan());
        assert_eq!(
            ieee_exp_f32(f32::from_bits(0x42b1_7217)).to_bits(),
            0x7f7f_ff84
        );
        assert_eq!(
            ieee_exp_f32(f32::from_bits(0x42b1_7218)).to_bits(),
            0x7f80_0000
        );
        assert_eq!(
            ieee_exp_f32(f32::from_bits(0xc2cf_f1b4)).to_bits(),
            0x0000_0001
        );
        assert_eq!(
            ieee_exp_f32(f32::from_bits(0xc2cf_f1b5)).to_bits(),
            0x0000_0000
        );

        let ln2 = core::f64::consts::LN_2;
        for k in -150..=128 {
            for center in [(k as f64) * ln2, ((k as f64) + 0.5) * ln2] {
                let base_bits = (center as f32).to_bits();
                for delta in -2i32..=2 {
                    let bits = base_bits.wrapping_add_signed(delta);
                    let x = f32::from_bits(bits);
                    if !x.is_finite() {
                        continue;
                    }
                    let got = ieee_exp_f32(x).to_bits();
                    let want = ((f64::from(x)).exp() as f32).to_bits();
                    assert!(
                        got.abs_diff(want) <= 1,
                        "exp ULP > 1 at k={k} bits=0x{bits:08x}: got 0x{got:08x}, want 0x{want:08x}"
                    );
                }
            }
        }

        // Exact `ieee_rsqrt_f32` special values, exact even powers of two, and <= 1 ULP accuracy.
        assert_eq!(ieee_rsqrt_f32(0.0_f32).to_bits(), 0x7f80_0000);
        assert_eq!(ieee_rsqrt_f32(-0.0_f32).to_bits(), 0xff80_0000);
        assert_eq!(ieee_rsqrt_f32(f32::INFINITY).to_bits(), 0x0000_0000);
        assert_eq!(
            ieee_rsqrt_f32(f32::NEG_INFINITY).to_bits(),
            CANONICAL_QNAN_BITS
        );
        assert_eq!(ieee_rsqrt_f32(-1.0_f32).to_bits(), CANONICAL_QNAN_BITS);
        assert_eq!(
            ieee_rsqrt_f32(f32::from_bits(0x8000_0001)).to_bits(),
            CANONICAL_QNAN_BITS
        );
        assert_eq!(
            ieee_rsqrt_f32(f32::from_bits(0x7f80_0001)).to_bits(),
            0x7fc0_0001
        );
        assert_eq!(
            ieee_rsqrt_f32(f32::from_bits(0xffc0_1234)).to_bits(),
            0xffc0_1234
        );
        for e in (-148..=126).step_by(2) {
            let x = if e >= -126 {
                f32::from_bits(((e + 127) as u32) << 23)
            } else {
                f32::from_bits(1u32 << (e + 149))
            };
            let want = f32::from_bits(((-(e / 2) + 127) as u32) << 23);
            assert_eq!(
                ieee_rsqrt_f32(x).to_bits(),
                want.to_bits(),
                "rsqrt exact even power mismatch at 2^{e}"
            );
        }
        for exp in 0u32..255 {
            for mant in [
                0u32, 1, 2, 127, 4096, 0x20_0000, 0x3f_ffff, 0x40_0000, 0x40_0001, 0x60_0000,
                0x7f_fffe, 0x7f_ffff,
            ] {
                let u = (exp << 23) | mant;
                if u == 0 {
                    continue;
                }
                let x = f32::from_bits(u);
                let got = ieee_rsqrt_f32(x).to_bits();
                let want = ((1.0_f64 / f64::from(x).sqrt()) as f32).to_bits();
                assert!(
                    got.abs_diff(want) <= 1,
                    "rsqrt ULP > 1 at 0x{u:08x}: got 0x{got:08x}, want 0x{want:08x}"
                );
            }
        }

        // Commutative `ieee_max` and `butterfly_reduce_max_32`.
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

        // `Q81Block` invariants.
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

        for step in 0..32u32 {
            let amax = 0.5_f32 + (step as f32) * (0.5_f32 / 32.0_f32);
            let mut block_in = [0.0_f32; QK8_1];
            for (k, slot) in block_in.iter_mut().enumerate() {
                let frac = ((k as f32) - 15.5_f32) / 15.5_f32;
                *slot = amax * frac;
            }
            let qblk = quantize_q8_1_block(&block_in)?;
            for (k, &orig) in block_in.iter().enumerate() {
                let recon = qblk.d() * f32::from(qblk.qs()[k]);
                assert!((recon - orig).abs() <= amax / 127.0_f32);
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
    fn negative_controls_fail_under_16_lane_tree_and_under_ftz_for_all_nine_types()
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
                write_block_scale_headers(weight, blk, 0x0001, 0x0000);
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
