//! ggml's CPU `vec_dot` in its aarch64 NEON order: the reference dot product for models whose
//! parity target is the llama.cpp fork's CPU build (GLM-5.3-Flash).
//!
//! ggml multiplies a quantized weight row by an activation in two steps. The activation is first
//! quantized to the weight type's `vec_dot_type` (Q8_0 for Q8_0 weights, Q8_K for the K and IQ
//! types); then each block contributes an exact integer sum of byte products, and the block scales
//! are folded in `f32`. Dequantized weights and quantized activation bytes come out the same on
//! every ISA. The `f32` folding does not: the x86 kernels and the Arm kernels keep different
//! partial sums and fuse different multiplies, so their results differ in the last bits for every
//! K and IQ type and for most Q8_0 rows.
//!
//! This module is the **NEON order**: `ggml/src/ggml-cpu/arch/arm/quants.c` built for
//! `armv8.2-a+dotprod+fp16` (no SVE, no i8mm) by GCC with ggml's `-std=gnu11`, which contracts
//! a multiply feeding an add into one fused instruction. Every `mul_add` below stands for such a
//! fused instruction in that build; every plain `*` then `+` is a separate rounding there too.
//! The integer parts are order-free and written in the plainest form. The activation quantizers
//! are ggml's `quantize_row_q8_0` (NEON) and `quantize_row_q8_K_ref`, byte for byte, except that an
//! all-zero Q8_K block gets zero sums of 16 where ggml leaves them as they were (its scale is 0, so
//! no dot sees them).
//!
//! The Qwen3.8 path has its own contract in [`crate::quant`] (`Q8KBlock`, the 8-lane IQ4_XS dot
//! shared with the x86 and FPGA kernels); the two serve different models and are not interchangeable.

use crate::ggml_quant::{IQ2XS_GRID, IQ3XXS_GRID, QuantType, get_scale_min_k4, iq_signs_parity};
use crate::quant::{
    IQ4_XS_BLOCK_BYTES, Iq4XsBlock, Q8_0_BLOCK_BYTES, QK_K, QK8_0, QuantError, f16_to_f32,
    f32_to_f16,
};

/// Encoded byte size of one ggml `block_q8_K`: `f32` scale, 256 `i8`, 16 `i16` sums of 16.
pub const Q8_K_BLOCK_BYTES: usize = 4 + QK_K + 2 * (QK_K / 16);

/// The quantized activation format a weight type is dotted against (ggml's `vec_dot_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActivationFormat {
    /// 32 elements: `f16` scale and 32 `i8`.
    Q8_0,
    /// 256 elements: `f32` scale, 256 `i8` and the 16 sums of each 16 of them.
    Q8K,
}

impl ActivationFormat {
    /// Elements per activation block.
    #[must_use]
    pub const fn block_elements(self) -> usize {
        match self {
            Self::Q8_0 => QK8_0,
            Self::Q8K => QK_K,
        }
    }

    /// Encoded bytes per activation block.
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q8_0 => Q8_0_BLOCK_BYTES,
            Self::Q8K => Q8_K_BLOCK_BYTES,
        }
    }

    /// Encoded bytes of a `cols`-element activation row, checking block alignment.
    pub fn row_bytes(self, cols: usize) -> Result<usize, QuantError> {
        if !cols.is_multiple_of(self.block_elements()) {
            return Err(QuantError::InvalidActivationLength {
                expected: cols.next_multiple_of(self.block_elements()),
                actual: cols,
            });
        }
        Ok(cols / self.block_elements() * self.block_bytes())
    }
}

/// A weight type with a ported ggml NEON `vec_dot`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DotWeight {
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

impl DotWeight {
    /// The weight encoding.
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

    /// The activation format ggml quantizes the other operand to.
    #[must_use]
    pub const fn activation_format(self) -> ActivationFormat {
        match self {
            Self::Q8_0 => ActivationFormat::Q8_0,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Iq2Xs
            | Self::Iq3Xxs
            | Self::Iq4Xs => ActivationFormat::Q8K,
        }
    }
}

impl TryFrom<QuantType> for DotWeight {
    type Error = QuantError;

    fn try_from(qtype: QuantType) -> Result<Self, QuantError> {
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
            | QuantType::Iq4Nl
            | QuantType::Iq3S => Err(QuantError::NoReferenceDot(qtype)),
        }
    }
}

/// Quantizes a row of `src.len()` finite activations into `format`'s ggml wire encoding.
pub fn quantize_activation_row(
    format: ActivationFormat,
    src: &[f32],
    dst: &mut [u8],
) -> Result<(), QuantError> {
    let expected = format.row_bytes(src.len())?;
    if dst.len() != expected {
        return Err(QuantError::InvalidBlockLength {
            expected,
            actual: dst.len(),
        });
    }
    if src.iter().any(|x| !x.is_finite()) {
        return Err(QuantError::NonFiniteInput);
    }
    let blocks = src
        .chunks_exact(format.block_elements())
        .zip(dst.chunks_exact_mut(format.block_bytes()));
    match format {
        ActivationFormat::Q8_0 => blocks.for_each(|(x, y)| quantize_q8_0(x, y)),
        ActivationFormat::Q8K => blocks.for_each(|(x, y)| quantize_q8_k(x, y)),
    }
    Ok(())
}

/// `quantize_row_q8_0`, NEON: `d = amax / 127` rounded to `f16` for storage, but the elements are
/// scaled by `1 / d` of the unrounded `d` and rounded half to even.
fn quantize_q8_0(x: &[f32], y: &mut [u8]) {
    let amax = x.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    let d = amax / 127.0;
    let id = if d == 0.0 { 0.0 } else { 1.0 / d };
    y[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
    for (q, &v) in y[2..].iter_mut().zip(x) {
        // `fcvtns` saturates to i32 (NaN to 0) and the byte store keeps the low eight bits; that
        // only matters when `1 / d` overflows for a block of tiny values.
        *q = ((v * id).round_ties_even() as i32 as i8).to_le_bytes()[0];
    }
}

/// `quantize_row_q8_K_ref`: scale by `-127 / max` where `max` is the signed element of largest
/// magnitude (first one on ties), round with the `1.5 * 2^23` trick (GCC fuses the scaling multiply
/// into that add, so the exact product is rounded once), cap at 127, keep the 16 sums of 16.
fn quantize_q8_k(x: &[f32], y: &mut [u8]) {
    let mut amax = 0.0_f32;
    let mut max = 0.0_f32;
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    if amax == 0.0 {
        y.fill(0);
        return;
    }
    let iscale = -127.0 / max;
    let (head, bsums) = y.split_at_mut(4 + QK_K);
    for (q, &v) in head[4..].iter_mut().zip(x) {
        let magic = v.mul_add(iscale, 12_582_912.0_f32).to_bits();
        let n = ((magic & 0x007f_ffff) as i32 - 0x0040_0000).min(127);
        *q = (n as i8).to_le_bytes()[0];
    }
    for (sum, group) in bsums
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(head[4..].as_chunks::<16>().0)
    {
        let s: i16 = group.iter().map(|&b| i16::from(b as i8)).sum();
        *sum = s.to_le_bytes();
    }
    head[0..4].copy_from_slice(&(1.0 / iscale).to_le_bytes());
}

/// `ggml_vec_dot_<weight>_<vec_dot_type>` in the NEON order for one row.
///
/// `activation` is a row encoded by [`quantize_activation_row`] for `weight.activation_format()`;
/// its length fixes the element count, which `row` must encode exactly.
pub fn vec_dot(weight: DotWeight, row: &[u8], activation: &[u8]) -> Result<f32, QuantError> {
    let format = weight.activation_format();
    if !activation.len().is_multiple_of(format.block_bytes()) {
        return Err(QuantError::InvalidActivationLength {
            expected: activation.len().next_multiple_of(format.block_bytes()),
            actual: activation.len(),
        });
    }
    let cols = activation.len() / format.block_bytes() * format.block_elements();
    let expected = weight.quant_type().row_bytes(cols)?;
    if row.len() != expected {
        return Err(QuantError::InvalidBlockLength {
            expected,
            actual: row.len(),
        });
    }
    let bb = weight.quant_type().block_bytes();
    let fold = |block: fn(&[u8], &Q8K, f32) -> f32| {
        row.chunks_exact(bb)
            .zip(activation.as_chunks::<Q8_K_BLOCK_BYTES>().0)
            .fold(0.0_f32, |sum, (x, y)| block(x, &Q8K::parse(y), sum))
    };
    Ok(match weight {
        DotWeight::Q8_0 => dot_q8_0(row, activation),
        DotWeight::Q2K => fold(q2_k),
        DotWeight::Q3K => fold(q3_k),
        DotWeight::Q4K => fold(q4_k),
        DotWeight::Q5K => fold(q5_k),
        DotWeight::Q6K => fold(q6_k),
        DotWeight::Iq2Xs => 0.125 * fold(iq2_xs),
        DotWeight::Iq3Xxs => 0.5 * fold(iq3_xxs),
        DotWeight::Iq4Xs => fold(iq4_xs),
    })
}

/// Upper-bound scratch bytes needed to quantize any activation row up to `max_cols` elements into
/// either [`ActivationFormat::Q8_0`] or [`ActivationFormat::Q8K`].
#[must_use]
pub const fn max_activation_scratch_bytes(max_cols: usize) -> Option<usize> {
    let Some(padded) = max_cols.checked_next_multiple_of(QK_K) else {
        return None;
    };
    (padded / QK_K).checked_mul(Q8_K_BLOCK_BYTES)
}

/// Zero-allocation variant of [`mat_vec`] using caller-supplied `xq_scratch` (`>=` the target
/// [`ActivationFormat::row_bytes`] for `x.len()`).
pub fn mat_vec_with_scratch(
    weight: DotWeight,
    matrix: &[u8],
    x: &[f32],
    xq_scratch: &mut [u8],
    out: &mut [f32],
) -> Result<(), QuantError> {
    check_matrix(weight, matrix, out.len(), x.len())?;
    let row_bytes = weight.quant_type().row_bytes(x.len())?;
    let format = weight.activation_format();
    let req = format.row_bytes(x.len())?;
    let scratch_len = xq_scratch.len();
    let xq = xq_scratch
        .get_mut(..req)
        .ok_or(QuantError::InvalidActivationLength {
            expected: req,
            actual: scratch_len,
        })?;
    quantize_activation_row(format, x, xq)?;
    for (o, row) in out.iter_mut().zip(matrix.chunks_exact(row_bytes)) {
        *o = vec_dot(weight, row, xq)?;
    }
    Ok(())
}

/// ggml's CPU `mul_mat` of an `out.len()`-row quantized `matrix` with one activation column `x`:
/// `x` is quantized once to the weight's activation format, then each row is a [`vec_dot`].
pub fn mat_vec(
    weight: DotWeight,
    matrix: &[u8],
    x: &[f32],
    out: &mut [f32],
) -> Result<(), QuantError> {
    let mut xq = vec![0_u8; weight.activation_format().row_bytes(x.len())?];
    mat_vec_with_scratch(weight, matrix, x, &mut xq, out)
}

fn check_matrix(
    weight: DotWeight,
    matrix: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(), QuantError> {
    let row_bytes = weight.quant_type().row_bytes(cols)?;
    if row_bytes.checked_mul(rows) != Some(matrix.len()) {
        return Err(QuantError::InvalidBlockLength {
            expected: row_bytes.saturating_mul(rows),
            actual: matrix.len(),
        });
    }
    Ok(())
}

/// A quantized weight matrix as ggml stores it: rows of `weight` blocks, one after another.
#[derive(Debug, Clone, Copy)]
pub struct DotMatrix<'a> {
    weight: DotWeight,
    data: &'a [u8],
}

impl<'a> DotMatrix<'a> {
    /// The matrix whose rows are `data`; [`Self::mat_vec`] checks the size against its shape.
    #[must_use]
    pub const fn new(weight: DotWeight, data: &'a [u8]) -> Self {
        Self { weight, data }
    }

    #[must_use]
    pub const fn weight(&self) -> DotWeight {
        self.weight
    }

    #[must_use]
    pub const fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Checks that the matrix holds exactly `rows` rows of `cols` values.
    pub fn check_shape(&self, rows: usize, cols: usize) -> Result<(), QuantError> {
        check_matrix(self.weight, self.data, rows, cols)
    }

    /// Rows `first..first + rows` of this matrix of `cols`-value rows, as a matrix of their own
    /// (one head of a per-head weight stack).
    pub fn rows(&self, first: usize, rows: usize, cols: usize) -> Result<Self, QuantError> {
        let row_bytes = self.weight.quant_type().row_bytes(cols)?;
        let start = first.checked_mul(row_bytes);
        let end = first
            .checked_add(rows)
            .and_then(|last| last.checked_mul(row_bytes));
        match (start, end) {
            (Some(start), Some(end)) if end <= self.data.len() => Ok(Self {
                weight: self.weight,
                data: &self.data[start..end],
            }),
            // The bytes the matrix would need to hold the requested rows.
            _ => Err(QuantError::InvalidBlockLength {
                expected: first.saturating_add(rows).saturating_mul(row_bytes),
                actual: self.data.len(),
            }),
        }
    }

    /// [`mat_vec`] of this matrix.
    pub fn mat_vec(&self, x: &[f32], out: &mut [f32]) -> Result<(), QuantError> {
        mat_vec(self.weight, self.data, x, out)
    }

    /// Zero-allocation [`mat_vec_with_scratch`] of this matrix.
    pub fn mat_vec_with_scratch(
        &self,
        x: &[f32],
        xq_scratch: &mut [u8],
        out: &mut [f32],
    ) -> Result<(), QuantError> {
        mat_vec_with_scratch(self.weight, self.data, x, xq_scratch, out)
    }
}

/// One Q8_K activation block, decoded.
struct Q8K {
    d: f32,
    qs: [i32; QK_K],
    bsums: [i32; QK_K / 16],
}

impl Q8K {
    fn parse(y: &[u8]) -> Self {
        let mut qs = [0_i32; QK_K];
        for (q, &b) in qs.iter_mut().zip(&y[4..4 + QK_K]) {
            *q = i32::from(b as i8);
        }
        let mut bsums = [0_i32; QK_K / 16];
        for (s, b) in bsums.iter_mut().zip(y[4 + QK_K..].as_chunks::<2>().0) {
            *s = i32::from(i16::from_le_bytes(*b));
        }
        Self {
            d: f32::from_le_bytes([y[0], y[1], y[2], y[3]]),
            qs,
            bsums,
        }
    }

    /// Exact integer dot of `weights` with the activation elements starting at `start`.
    fn dot(&self, start: usize, weights: impl IntoIterator<Item = i32>) -> i32 {
        weights
            .into_iter()
            .zip(&self.qs[start..])
            .map(|(w, &a)| w * a)
            .sum()
    }
}

fn f16_at(x: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([x[at], x[at + 1]]))
}

/// `ggml_vec_dot_q8_0_q8_0`, NEON: blocks in pairs, each pair's lanes `l` (`0..4`) hold the exact
/// sums of elements `4l..4l+4` and `16+4l..16+4l+4`; each lane is converted, scaled by
/// `d_x * d_y` and added (not fused) into one of two 4-lane accumulators, even blocks into the
/// first, odd into the second. Each accumulator is reduced pairwise, `(l0 + l1) + (l2 + l3)`; an
/// odd last block is then fused in as a whole-block integer sum.
fn dot_q8_0(x: &[u8], y: &[u8]) -> f32 {
    let mut acc = [[0.0_f32; 4]; 2];
    let blocks = x.len() / Q8_0_BLOCK_BYTES;
    let pairs = blocks / 2 * 2;
    let block = |i: usize| {
        (
            &x[i * Q8_0_BLOCK_BYTES..(i + 1) * Q8_0_BLOCK_BYTES],
            &y[i * Q8_0_BLOCK_BYTES..(i + 1) * Q8_0_BLOCK_BYTES],
        )
    };
    let product = |a: &[u8], b: &[u8], range: std::ops::Range<usize>| -> i32 {
        range
            .map(|k| i32::from(a[2 + k] as i8) * i32::from(b[2 + k] as i8))
            .sum()
    };
    for i in 0..pairs {
        let (xb, yb) = block(i);
        let scale = f16_at(xb, 0) * f16_at(yb, 0);
        for (l, lane) in acc[i % 2].iter_mut().enumerate() {
            let isum = product(xb, yb, 4 * l..4 * l + 4) + product(xb, yb, 16 + 4 * l..20 + 4 * l);
            *lane += isum as f32 * scale;
        }
    }
    let reduce = |v: [f32; 4]| (v[0] + v[1]) + (v[2] + v[3]);
    let mut sum = reduce(acc[0]) + reduce(acc[1]);
    for i in pairs..blocks {
        let (xb, yb) = block(i);
        let scale = f16_at(xb, 0) * f16_at(yb, 0);
        sum = (product(xb, yb, 0..QK8_0) as f32).mul_add(scale, sum);
    }
    sum
}

/// Q2_K (84 bytes: 16 scale/min nibble pairs, 64 bytes of 2-bit weights, `f16` d and dmin).
/// Sixteen sub-blocks of 16; the weight of element `128n + 32j + l` is bits `2j..2j+2` of byte
/// `32n + l`. `sum += -(d_y dmin) * Σ min_s bsum_s` then `sum += d_y d * isum`, both fused.
fn q2_k(x: &[u8], y: &Q8K, sum: f32) -> f32 {
    let (sc, qs) = (&x[0..16], &x[16..80]);
    let d = y.d * f16_at(x, 80);
    let dmin = -(y.d * f16_at(x, 82));
    let mins: i32 = (0..16).map(|s| i32::from(sc[s] >> 4) * y.bsums[s]).sum();
    let isum: i32 = (0..16)
        .map(|s| {
            let (n, j, h) = (s / 8, s % 8 / 2, s % 2);
            let bytes = &qs[32 * n + 16 * h..32 * n + 16 * h + 16];
            i32::from(sc[s] & 0x0f)
                * y.dot(16 * s, bytes.iter().map(|&b| i32::from((b >> (2 * j)) & 3)))
        })
        .sum();
    let sum = (mins as f32).mul_add(dmin, sum);
    (isum as f32).mul_add(d, sum)
}

/// Q3_K (110 bytes: 32 high-bit mask bytes, 64 bytes of 2-bit weights, 12 bytes of 6-bit scales,
/// `f16` d). Element `128n + 32j + l` is bits `2j..2j+2` of byte `32n + l`, minus 4 unless bit
/// `4n + j` of mask byte `l` is set; sixteen sub-blocks of 16 with scales offset by 32.
/// `sum += d_y d * isum`, fused.
fn q3_k(x: &[u8], y: &Q8K, sum: f32) -> f32 {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let (hmask, qs) = (&x[0..32], &x[32..96]);
    let word =
        |i: usize| u32::from_le_bytes([x[96 + 4 * i], x[97 + 4 * i], x[98 + 4 * i], x[99 + 4 * i]]);
    let (a0, a1, tmp) = (word(0), word(1), word(2));
    let aux = [
        (a0 & KMASK2) | ((tmp & KMASK1) << 4),
        (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
        ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
        ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
    ];
    let isum: i32 = (0..16)
        .map(|s| {
            let scale = i32::from(aux[s / 4].to_le_bytes()[s % 4] as i8) - 32;
            let (n, j, half) = (s / 8, s % 8 / 2, s % 2);
            let weights = (16 * half..16 * half + 16).map(|l| {
                let q = i32::from((qs[32 * n + l] >> (2 * j)) & 3);
                if hmask[l] & (1 << (4 * n + j)) == 0 {
                    q - 4
                } else {
                    q
                }
            });
            scale * y.dot(16 * s, weights)
        })
        .sum();
    (isum as f32).mul_add(y.d * f16_at(x, 108), sum)
}

/// Q4_K (144 bytes: `f16` d and dmin, 12 bytes of 6-bit scales and mins, 128 bytes of nibbles).
/// Eight sub-blocks of 32; element `64j + 32h + l` is nibble `h` of byte `32j + l`.
/// `sum -= d_y dmin * Σ min_s (bsum_2s + bsum_2s+1)` then `sum += d_y d * isum`, both fused.
fn q4_k(x: &[u8], y: &Q8K, sum: f32) -> f32 {
    let (scales, qs) = (&x[4..16], &x[16..144]);
    let d = y.d * f16_at(x, 0);
    let dmin = y.d * f16_at(x, 2);
    let mut mins = 0;
    let mut isum = 0;
    for s in 0..8 {
        let (sc, m) = get_scale_min_k4(s, scales);
        mins += i32::from(m) * (y.bsums[2 * s] + y.bsums[2 * s + 1]);
        let bytes = &qs[32 * (s / 2)..32 * (s / 2) + 32];
        let shift = 4 * (s % 2);
        isum += i32::from(sc)
            * y.dot(
                32 * s,
                bytes.iter().map(|&b| i32::from((b >> shift) & 0x0f)),
            );
    }
    let sum = (-(mins as f32)).mul_add(dmin, sum);
    (isum as f32).mul_add(d, sum)
}

/// Q5_K (176 bytes: `f16` d and dmin, 12 bytes of scales and mins, 32 high-bit bytes, 128 bytes
/// of nibbles). As Q4_K, plus 16 when bit `s` of high byte `l` is set.
/// `sum += (d_y d * isum - d_y dmin * mins)`, the first product fused into the subtraction.
fn q5_k(x: &[u8], y: &Q8K, sum: f32) -> f32 {
    let (scales, qh, qs) = (&x[4..16], &x[16..48], &x[48..176]);
    let d = y.d * f16_at(x, 0);
    let dmin = y.d * f16_at(x, 2);
    let mut mins = 0;
    let mut isum = 0;
    for s in 0..8 {
        let (sc, m) = get_scale_min_k4(s, scales);
        mins += i32::from(m) * (y.bsums[2 * s] + y.bsums[2 * s + 1]);
        let base = 32 * (s / 2);
        let shift = 4 * (s % 2);
        let weights = (0..32).map(|l| {
            let low = i32::from((qs[base + l] >> shift) & 0x0f);
            if qh[l] & (1 << s) == 0 { low } else { low + 16 }
        });
        isum += i32::from(sc) * y.dot(32 * s, weights);
    }
    sum + (isum as f32).mul_add(d, -(dmin * mins as f32))
}

/// Q6_K (210 bytes: 128 bytes of low nibbles, 64 bytes of high 2-bit pairs, 16 `i8` scales,
/// `f16` d). In each half `n`, quarter `k` and lane `l` (`0..32`): the low nibble comes from byte
/// `64n + 32(k % 2) + l` (high nibble when `k >= 2`), the top two bits from bits `2k..2k+2` of
/// byte `128 + 32n + l`; weights are offset by 32; sixteen sub-blocks of 16 with scale `s`.
/// `sum += (d * d_y) * isum`, fused.
fn q6_k(x: &[u8], y: &Q8K, sum: f32) -> f32 {
    let (ql, qh, sc) = (&x[0..128], &x[128..192], &x[192..208]);
    let isum: i32 = (0..16)
        .map(|s| {
            let (n, k, half) = (s / 8, s % 8 / 2, s % 2);
            let weights = (16 * half..16 * half + 16).map(|l| {
                let lowb = ql[64 * n + 32 * (k % 2) + l];
                let low = if k < 2 { lowb & 0x0f } else { lowb >> 4 };
                let high = (qh[32 * n + l] >> (2 * k)) & 3;
                i32::from(low | (high << 4)) - 32
            });
            i32::from(sc[s] as i8) * y.dot(16 * s, weights)
        })
        .sum();
    (isum as f32).mul_add(f16_at(x, 208) * y.d, sum)
}

/// IQ2_XS (74 bytes, see `ggml_quant`): sixteen groups of 16 with integer scale `2 * nibble + 1`.
/// `sum += (d * d_y) * isum`, fused; the caller scales the row total by 1/8.
fn iq2_xs(x: &[u8], y: &Q8K, sum: f32) -> f32 {
    let scales = &x[66..74];
    let isum: i32 = x[2..66]
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .map(|(g, pair)| {
            let nibble = (scales[g / 2] >> (4 * (g % 2))) & 0x0f;
            let weights = pair.as_chunks::<2>().0.iter().flat_map(|code| {
                let code = u16::from_le_bytes(*code);
                let grid = IQ2XS_GRID[usize::from(code & 511)].to_le_bytes();
                let signs = iq_signs_parity((code >> 9) as u8);
                (0..8).map(move |j| {
                    let v = i32::from(grid[j]);
                    if signs & (1 << j) == 0 { v } else { -v }
                })
            });
            (2 * i32::from(nibble) + 1) * y.dot(16 * g, weights)
        })
        .sum();
    (isum as f32).mul_add(f16_at(x, 0) * y.d, sum)
}

/// IQ3_XXS (98 bytes: `f16` d, 64 grid indices, 8 words of signs and a 4-bit scale). Sub-blocks
/// of 32 go in pairs: `f1 += isum_even * (0.5 + s_even)` and `f2 += isum_odd * (0.5 + s_odd)`, each
/// fused; then `sum += (f1 + f2) * (d * d_y)`, fused. The caller halves the row total.
fn iq3_xxs(x: &[u8], y: &Q8K, sum: f32) -> f32 {
    let (qs, words) = (&x[2..66], &x[66..98]);
    let mut f = [0.0_f32; 2];
    for ib in 0..8 {
        let aux = u32::from_le_bytes([
            words[4 * ib],
            words[4 * ib + 1],
            words[4 * ib + 2],
            words[4 * ib + 3],
        ]);
        let weights = (0..4).flat_map(|l| {
            let signs = iq_signs_parity(((aux >> (7 * l)) & 127) as u8);
            let lo = IQ3XXS_GRID[usize::from(qs[8 * ib + 2 * l])].to_le_bytes();
            let hi = IQ3XXS_GRID[usize::from(qs[8 * ib + 2 * l + 1])].to_le_bytes();
            (0..8).map(move |j| {
                let v = i32::from(if j < 4 { lo[j] } else { hi[j - 4] });
                if signs & (1 << j) == 0 { v } else { -v }
            })
        });
        let isum = y.dot(32 * ib, weights);
        f[ib % 2] = (isum as f32).mul_add(0.5 + (aux >> 28) as f32, f[ib % 2]);
    }
    (f[0] + f[1]).mul_add(f16_at(x, 0) * y.d, sum)
}

/// IQ4_XS (136 bytes, [`Iq4XsBlock`]): eight sub-blocks of 32 with signed 6-bit scales.
/// `sum += (d * d_y) * isum`, fused.
fn iq4_xs(x: &[u8], y: &Q8K, sum: f32) -> f32 {
    let mut bytes = [0_u8; IQ4_XS_BLOCK_BYTES];
    bytes.copy_from_slice(x);
    let block = Iq4XsBlock::from_array(&bytes);
    let isum: i32 = (0..8)
        .map(|ib| {
            let weights = (0..32).map(|pos| i32::from(block.weight_q4(ib, pos)));
            block.sub_block_scale(ib) * y.dot(32 * ib, weights)
        })
        .sum();
    (isum as f32).mul_add(block.d() * y.d, sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn types_without_a_ported_dot_are_refused() {
        for qtype in [
            QuantType::F32,
            QuantType::F16,
            QuantType::Bf16,
            QuantType::Iq4Nl,
            QuantType::Iq3S,
        ] {
            assert_eq!(
                DotWeight::try_from(qtype),
                Err(QuantError::NoReferenceDot(qtype))
            );
        }
    }

    #[test]
    fn lengths_are_checked_against_the_activation() -> Result<(), QuantError> {
        let x = vec![0.25_f32; 2 * QK_K];
        let mut xq = vec![0_u8; ActivationFormat::Q8K.row_bytes(x.len())?];
        quantize_activation_row(ActivationFormat::Q8K, &x, &mut xq)?;
        let row = vec![0_u8; QuantType::Q4K.row_bytes(QK_K)?];
        assert!(vec_dot(DotWeight::Q4K, &row, &xq).is_err());
        assert!(vec_dot(DotWeight::Q4K, &row, &xq[..xq.len() - 1]).is_err());
        assert!(ActivationFormat::Q8_0.row_bytes(QK8_0 + 1).is_err());
        let mut short = vec![0_u8; 10];
        assert!(quantize_activation_row(ActivationFormat::Q8K, &x, &mut short).is_err());
        assert_eq!(
            quantize_activation_row(
                ActivationFormat::Q8K,
                &[f32::NAN; QK_K],
                &mut xq[..Q8_K_BLOCK_BYTES]
            ),
            Err(QuantError::NonFiniteInput)
        );
        Ok(())
    }

    #[test]
    fn q8_0_with_an_overflowing_inverse_scale_stores_the_low_byte_of_the_saturated_i32()
    -> Result<(), QuantError> {
        // d = 1e-38 / 127 is subnormal, 1 / d is +inf: fcvtns gives i32::MAX, i32::MIN and 0 (NaN).
        let mut x = [0.0_f32; QK8_0];
        x[0] = 1e-38;
        x[1] = -1e-38;
        let mut y = [0_u8; Q8_0_BLOCK_BYTES];
        quantize_activation_row(ActivationFormat::Q8_0, &x, &mut y)?;
        assert_eq!(&y[2..5], &[0xff, 0x00, 0x00]);
        Ok(())
    }

    #[test]
    fn mat_vec_checks_the_matrix_against_rows_and_width() -> Result<(), QuantError> {
        let x = vec![0.5_f32; QK8_0];
        let row = QuantType::Q8_0.row_bytes(QK8_0)?;
        let mut out = [0.0_f32; 2];
        assert_eq!(
            mat_vec(DotWeight::Q8_0, &vec![0_u8; row], &x, &mut out),
            Err(QuantError::InvalidBlockLength {
                expected: 2 * row,
                actual: row
            })
        );
        mat_vec(DotWeight::Q8_0, &vec![0_u8; 2 * row], &x, &mut out)?;
        assert_eq!(out, [0.0, 0.0]);
        Ok(())
    }

    #[test]
    fn q8_k_keeps_the_sums_of_sixteen_and_the_signed_max_maps_to_minus_127()
    -> Result<(), QuantError> {
        let x: Vec<f32> = (0..QK_K).map(|i| (i as f32 - 100.0) / 64.0).collect();
        let mut y = [0_u8; Q8_K_BLOCK_BYTES];
        quantize_activation_row(ActivationFormat::Q8K, &x, &mut y)?;
        let q8 = Q8K::parse(&y);
        // The largest magnitude is the last element (155 / 64), so it maps to -127.
        assert_eq!(q8.qs[QK_K - 1], -127);
        for (s, &sum) in q8.bsums.iter().enumerate() {
            assert_eq!(sum, q8.qs[16 * s..16 * s + 16].iter().sum::<i32>());
        }
        let zero = [0.0_f32; QK_K];
        quantize_activation_row(ActivationFormat::Q8K, &zero, &mut y)?;
        assert!(y.iter().all(|&b| b == 0));
        Ok(())
    }
}
