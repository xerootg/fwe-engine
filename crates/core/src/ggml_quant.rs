//! Pure-Rust, zero-allocation GGML row dequantizers and block-streaming K-column dot products.
//!
//! Covers every quantization type appearing in the Qwen3.8 and GLM-5.3-Flash GGUF checkpoints
//! (`F32`, `F16`, `BF16`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XS`, `IQ3_XXS`,
//! `IQ4_NL`, `IQ3_S`, `IQ4_XS`).
//! All block layouts match GGML little-endian wire encoding bit-for-bit with zero `unsafe` code.

use crate::quant::{
    IQ4_XS_BLOCK_BYTES, Iq4XsBlock, KVALUES_IQ4NL, Q8_0_BLOCK_BYTES, QK_K, QK8_0, QuantError,
    bf16_to_f32, dequantize_q8_0_block, f16_to_f32,
};
use crate::tensor::MAX_BATCH_COLUMNS;

/// Supported GGML quantization formats for mixed-precision model weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantType {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq2Xs,
    Iq3Xxs,
    Iq4Nl,
    Iq3S,
    Iq4Xs,
}

impl QuantType {
    /// Complete ordered list of GGML quantization formats supported by `fwe-core`.
    pub const ALL: [Self; 14] = [
        Self::F32,
        Self::F16,
        Self::Bf16,
        Self::Q8_0,
        Self::Q2K,
        Self::Q3K,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
        Self::Iq2Xs,
        Self::Iq3Xxs,
        Self::Iq4Nl,
        Self::Iq3S,
        Self::Iq4Xs,
    ];

    /// Number of scalar elements encoded per quantization block.
    #[must_use]
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q8_0 | Self::Iq4Nl => QK8_0,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Iq2Xs
            | Self::Iq3Xxs
            | Self::Iq3S
            | Self::Iq4Xs => QK_K,
        }
    }

    /// Encoded byte length of a single quantization block.
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q8_0 => Q8_0_BLOCK_BYTES,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Iq2Xs => 74,
            Self::Iq3Xxs => 98,
            Self::Iq4Nl => 18,
            Self::Iq3S => 110,
            Self::Iq4Xs => IQ4_XS_BLOCK_BYTES,
        }
    }

    /// Exact byte length of one row containing `cols` elements, checking alignment and overflow.
    pub fn row_bytes(self, cols: usize) -> Result<usize, QuantError> {
        let be = self.block_elements();
        if cols == 0 || !cols.is_multiple_of(be) {
            return Err(QuantError::InvalidActivationLength {
                expected: be,
                actual: cols,
            });
        }
        (cols / be)
            .checked_mul(self.block_bytes())
            .ok_or(QuantError::InvalidBlockLength {
                expected: usize::MAX,
                actual: cols,
            })
    }
}

/// Dequantizes an entire GGML-encoded row into `dst` (zero heap allocation).
pub fn dequantize_row(qtype: QuantType, src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    let expected_bytes = qtype.row_bytes(dst.len())?;
    if src.len() != expected_bytes {
        return Err(QuantError::InvalidBlockLength {
            expected: expected_bytes,
            actual: src.len(),
        });
    }
    match qtype {
        QuantType::F32 => {
            for (out, &chunk) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                *out = f32::from_le_bytes(chunk);
            }
            Ok(())
        }
        QuantType::F16 => {
            for (out, &chunk) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *out = f16_to_f32(u16::from_le_bytes(chunk));
            }
            Ok(())
        }
        QuantType::Bf16 => {
            for (out, &chunk) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *out = bf16_to_f32(u16::from_le_bytes(chunk));
            }
            Ok(())
        }
        _ => {
            let be = qtype.block_elements();
            let bb = qtype.block_bytes();
            for (blk_src, blk_dst) in src.chunks_exact(bb).zip(dst.chunks_exact_mut(be)) {
                dequantize_block(qtype, blk_src, blk_dst)?;
            }
            Ok(())
        }
    }
}

/// Computes `K` (`1..=MAX_BATCH_COLUMNS`) column dot products against one encoded weight row,
/// decoding each quantization super-block once into a 1 KiB stack tile (zero heap allocation).
pub fn dot_row_k_columns(
    qtype: QuantType,
    row_bytes: &[u8],
    in_dim: usize,
    k: usize,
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

    let mut acc = [0.0_f32; MAX_BATCH_COLUMNS];
    match qtype {
        QuantType::F32 => {
            for (idx, &chunk) in row_bytes.as_chunks::<4>().0.iter().enumerate() {
                let w = f32::from_le_bytes(chunk);
                for (c, slot) in acc[..k].iter_mut().enumerate() {
                    *slot = w.mul_add(activations[c * in_dim + idx], *slot);
                }
            }
        }
        QuantType::F16 => {
            for (idx, &chunk) in row_bytes.as_chunks::<2>().0.iter().enumerate() {
                let w = f16_to_f32(u16::from_le_bytes(chunk));
                for (c, slot) in acc[..k].iter_mut().enumerate() {
                    *slot = w.mul_add(activations[c * in_dim + idx], *slot);
                }
            }
        }
        QuantType::Bf16 => {
            for (idx, &chunk) in row_bytes.as_chunks::<2>().0.iter().enumerate() {
                let w = bf16_to_f32(u16::from_le_bytes(chunk));
                for (c, slot) in acc[..k].iter_mut().enumerate() {
                    *slot = w.mul_add(activations[c * in_dim + idx], *slot);
                }
            }
        }
        _ => {
            let be = qtype.block_elements();
            let bb = qtype.block_bytes();
            let mut tile = [0.0_f32; QK_K];
            for (b_idx, blk) in row_bytes.chunks_exact(bb).enumerate() {
                let dst = &mut tile[..be];
                dequantize_block(qtype, blk, dst)?;
                let base = b_idx * be;
                for (c, slot) in acc[..k].iter_mut().enumerate() {
                    let act = &activations[c * in_dim + base..c * in_dim + base + be];
                    let mut local = *slot;
                    for (&w, &a) in dst.iter().zip(act.iter()) {
                        local = w.mul_add(a, local);
                    }
                    *slot = local;
                }
            }
        }
    }

    for &v in &acc[..k] {
        if !v.is_finite() {
            return Err(QuantError::NonFiniteInput);
        }
    }
    out_cols[..k].copy_from_slice(&acc[..k]);
    Ok(())
}

/// Dequantizes a single quantized block (`32` or `256` weights) into `dst`.
pub fn dequantize_block(qtype: QuantType, src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    let bb = qtype.block_bytes();
    let be = qtype.block_elements();
    if src.len() != bb {
        return Err(QuantError::InvalidBlockLength {
            expected: bb,
            actual: src.len(),
        });
    }
    if dst.len() != be {
        return Err(QuantError::InvalidActivationLength {
            expected: be,
            actual: dst.len(),
        });
    }
    match qtype {
        QuantType::F32 => {
            dst[0] = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
            Ok(())
        }
        QuantType::F16 => {
            dst[0] = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
            Ok(())
        }
        QuantType::Bf16 => {
            dst[0] = bf16_to_f32(u16::from_le_bytes([src[0], src[1]]));
            Ok(())
        }
        QuantType::Q8_0 => dequantize_q8_0_block(src, dst),
        QuantType::Q2K => {
            dequantize_q2_k_block(src, dst);
            Ok(())
        }
        QuantType::Q3K => {
            dequantize_q3_k_block(src, dst);
            Ok(())
        }
        QuantType::Q4K => {
            dequantize_q4_k_block(src, dst);
            Ok(())
        }
        QuantType::Q5K => {
            dequantize_q5_k_block(src, dst);
            Ok(())
        }
        QuantType::Q6K => {
            dequantize_q6_k_block(src, dst);
            Ok(())
        }
        QuantType::Iq2Xs => {
            dequantize_iq2_xs_block(src, dst);
            Ok(())
        }
        QuantType::Iq3Xxs => {
            dequantize_iq3_xxs_block(src, dst);
            Ok(())
        }
        QuantType::Iq4Nl => {
            dequantize_iq4_nl_block(src, dst);
            Ok(())
        }
        QuantType::Iq3S => {
            dequantize_iq3_s_block(src, dst);
            Ok(())
        }
        QuantType::Iq4Xs => dequantize_iq4_xs_block(src, dst),
    }
}

/// Extracts the 6-bit `(scale, min)` pair for sub-block `j` (`0..8`) from a 12-byte Q4_K / Q5_K scale table.
#[inline]
#[must_use]
pub const fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

fn dequantize_q2_k_block(src: &[u8], dst: &mut [f32]) {
    let scales = &src[0..16];
    let qs = &src[16..80];
    let d = f16_to_f32(u16::from_le_bytes([src[80], src[81]]));
    let dmin = f16_to_f32(u16::from_le_bytes([src[82], src[83]]));

    let mut is = 0usize;
    let mut out = 0usize;
    for chunk in 0..2 {
        let q = &qs[chunk * 32..(chunk + 1) * 32];
        for j in 0..4 {
            let shift = j * 2;
            let sc0 = scales[is];
            is += 1;
            let dl0 = d * f32::from(sc0 & 0x0f);
            let ml0 = dmin * f32::from(sc0 >> 4);
            for &qb in &q[0..16] {
                dst[out] = dl0 * f32::from((qb >> shift) & 3) - ml0;
                out += 1;
            }
            let sc1 = scales[is];
            is += 1;
            let dl1 = d * f32::from(sc1 & 0x0f);
            let ml1 = dmin * f32::from(sc1 >> 4);
            for &qb in &q[16..32] {
                dst[out] = dl1 * f32::from((qb >> shift) & 3) - ml1;
                out += 1;
            }
        }
    }
}

fn dequantize_q3_k_block(src: &[u8], dst: &mut [f32]) {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;

    let hm = &src[0..32];
    let qs = &src[32..96];
    let sc_raw = &src[96..108];
    let d_all = f16_to_f32(u16::from_le_bytes([src[108], src[109]]));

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

    let mut is = 0usize;
    let mut out = 0usize;
    let mut m: u8 = 1;
    for chunk in 0..2 {
        let q = &qs[chunk * 32..(chunk + 1) * 32];
        for j in 0..4 {
            let shift = j * 2;
            let dl0 = d_all * (i32::from(scales[is] as i8) - 32) as f32;
            is += 1;
            for l in 0..16 {
                let qv = (((q[l] >> shift) & 3) as i8) - if (hm[l] & m) != 0 { 0 } else { 4 };
                dst[out] = dl0 * f32::from(qv);
                out += 1;
            }
            let dl1 = d_all * (i32::from(scales[is] as i8) - 32) as f32;
            is += 1;
            for l in 0..16 {
                let qv =
                    (((q[l + 16] >> shift) & 3) as i8) - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                dst[out] = dl1 * f32::from(qv);
                out += 1;
            }
            m = m.wrapping_shl(1);
        }
    }
}

fn dequantize_q4_k_block(src: &[u8], dst: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([src[2], src[3]]));
    let scales = &src[4..16];
    let qs = &src[16..144];

    let mut is = 0usize;
    let mut out = 0usize;
    for chunk in 0..4 {
        let q = &qs[chunk * 32..(chunk + 1) * 32];
        let (sc1, m1_q) = get_scale_min_k4(is, scales);
        let d1 = d * f32::from(sc1);
        let m1 = dmin * f32::from(m1_q);
        let (sc2, m2_q) = get_scale_min_k4(is + 1, scales);
        let d2 = d * f32::from(sc2);
        let m2 = dmin * f32::from(m2_q);
        for &qb in q {
            dst[out] = d1 * f32::from(qb & 0x0f) - m1;
            out += 1;
        }
        for &qb in q {
            dst[out] = d2 * f32::from(qb >> 4) - m2;
            out += 1;
        }
        is += 2;
    }
}

fn dequantize_q5_k_block(src: &[u8], dst: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([src[2], src[3]]));
    let scales = &src[4..16];
    let qh = &src[16..48];
    let qs = &src[48..176];

    let mut is = 0usize;
    let mut out = 0usize;
    let mut u1: u8 = 1;
    let mut u2: u8 = 2;
    for chunk in 0..4 {
        let ql = &qs[chunk * 32..(chunk + 1) * 32];
        let (sc1, m1_q) = get_scale_min_k4(is, scales);
        let d1 = d * f32::from(sc1);
        let m1 = dmin * f32::from(m1_q);
        let (sc2, m2_q) = get_scale_min_k4(is + 1, scales);
        let d2 = d * f32::from(sc2);
        let m2 = dmin * f32::from(m2_q);
        for l in 0..32 {
            let qv = (ql[l] & 0x0f) + if (qh[l] & u1) != 0 { 16 } else { 0 };
            dst[out] = d1 * f32::from(qv) - m1;
            out += 1;
        }
        for l in 0..32 {
            let qv = (ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
            dst[out] = d2 * f32::from(qv) - m2;
            out += 1;
        }
        is += 2;
        u1 = u1.wrapping_shl(2);
        u2 = u2.wrapping_shl(2);
    }
}

fn dequantize_q6_k_block(src: &[u8], dst: &mut [f32]) {
    let ql_all = &src[0..128];
    let qh_all = &src[128..192];
    let sc_all = &src[192..208];
    let d = f16_to_f32(u16::from_le_bytes([src[208], src[209]]));

    for half in 0..2 {
        let y = &mut dst[half * 128..(half + 1) * 128];
        let ql = &ql_all[half * 64..(half + 1) * 64];
        let qh = &qh_all[half * 32..(half + 1) * 32];
        let sc = &sc_all[half * 8..(half + 1) * 8];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i8 - 32;
            let q2 = ((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
            y[l] = d * f32::from(sc[is] as i8) * f32::from(q1);
            y[l + 32] = d * f32::from(sc[is + 2] as i8) * f32::from(q2);
            y[l + 64] = d * f32::from(sc[is + 4] as i8) * f32::from(q3);
            y[l + 96] = d * f32::from(sc[is + 6] as i8) * f32::from(q4);
        }
    }
}

/// GGML's `ksigns_iq2xs`: seven stored sign bits plus an eighth that makes the count even.
#[inline]
pub(crate) const fn iq_signs_parity(idx7: u8) -> u8 {
    let v = idx7 & 0x7f;
    v | (((v.count_ones() & 1) as u8) << 7)
}

/// `IQ2_XS` block (74 bytes): `f16` scale, 32 little-endian `u16` codes (9-bit lattice index plus
/// 7 sign bits), and 8 bytes of two 4-bit sub-scales per 32 weights (ggml `dequantize_row_iq2_xs`).
fn dequantize_iq2_xs_block(src: &[u8], dst: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
    let scales = &src[66..74];
    for (ib32, (codes, out)) in src[2..66]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<32>().0)
        .enumerate()
    {
        let db = [
            d * (0.5_f32 + f32::from(scales[ib32] & 0x0f)) * 0.25_f32,
            d * (0.5_f32 + f32::from(scales[ib32] >> 4)) * 0.25_f32,
        ];
        for (l, (code, group)) in codes
            .as_chunks::<2>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<8>().0)
            .enumerate()
        {
            let code = u16::from_le_bytes(*code);
            let grid = IQ2XS_GRID[usize::from(code & 511)].to_le_bytes();
            let signs = iq_signs_parity((code >> 9) as u8);
            for (j, slot) in group.iter_mut().enumerate() {
                let v = db[l / 2] * f32::from(grid[j]);
                *slot = if signs & (1 << j) != 0 { -v } else { v };
            }
        }
    }
}

fn dequantize_iq3_xxs_block(src: &[u8], dst: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
    let qs_all = &src[2..66];
    let scales_and_signs = &src[66..98];

    let mut out = 0usize;
    for ib32 in 0..8 {
        let qs = &qs_all[ib32 * 8..(ib32 + 1) * 8];
        let ss = &scales_and_signs[ib32 * 4..(ib32 + 1) * 4];
        let aux32 = u32::from_le_bytes([ss[0], ss[1], ss[2], ss[3]]);
        let db = d * (0.5_f32 + (aux32 >> 28) as f32) * 0.5_f32;
        for l in 0..4 {
            let signs = iq_signs_parity(((aux32 >> (7 * l)) & 127) as u8);
            let grid1 = IQ3XXS_GRID[qs[2 * l] as usize].to_le_bytes();
            let grid2 = IQ3XXS_GRID[qs[2 * l + 1] as usize].to_le_bytes();
            for j in 0..4 {
                let s1 = if (signs & (1u8 << j)) != 0 {
                    -1.0_f32
                } else {
                    1.0_f32
                };
                let s2 = if (signs & (1u8 << (j + 4))) != 0 {
                    -1.0_f32
                } else {
                    1.0_f32
                };
                dst[out + j] = db * f32::from(grid1[j]) * s1;
                dst[out + j + 4] = db * f32::from(grid2[j]) * s2;
            }
            out += 8;
        }
    }
}

fn dequantize_iq4_nl_block(src: &[u8], dst: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
    let qs = &src[2..18];
    for j in 0..16 {
        dst[j] = d * f32::from(KVALUES_IQ4NL[(qs[j] & 0x0f) as usize]);
        dst[j + 16] = d * f32::from(KVALUES_IQ4NL[(qs[j] >> 4) as usize]);
    }
}

fn dequantize_iq3_s_block(src: &[u8], dst: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
    let qs_all = &src[2..66];
    let qh_all = &src[66..74];
    let signs_all = &src[74..106];
    let scales = &src[106..110];

    let mut out = 0usize;
    for pair in 0..4 {
        let sc = scales[pair];
        let db1 = d * (1 + 2 * i32::from(sc & 0x0f)) as f32;
        let db2 = d * (1 + 2 * i32::from(sc >> 4)) as f32;

        let qs1 = &qs_all[pair * 16..pair * 16 + 8];
        let qh1 = qh_all[pair * 2];
        let sg1 = &signs_all[pair * 8..pair * 8 + 4];
        for l in 0..4 {
            let idx1 = usize::from(qs1[2 * l]) | ((usize::from(qh1) << (8 - 2 * l)) & 256);
            let idx2 = usize::from(qs1[2 * l + 1]) | ((usize::from(qh1) << (7 - 2 * l)) & 256);
            let grid1 = IQ3S_GRID[idx1].to_le_bytes();
            let grid2 = IQ3S_GRID[idx2].to_le_bytes();
            let s_byte = sg1[l];
            for j in 0..4 {
                let s1 = if (s_byte & (1u8 << j)) != 0 {
                    -1.0_f32
                } else {
                    1.0_f32
                };
                let s2 = if (s_byte & (1u8 << (j + 4))) != 0 {
                    -1.0_f32
                } else {
                    1.0_f32
                };
                dst[out + j] = db1 * f32::from(grid1[j]) * s1;
                dst[out + j + 4] = db1 * f32::from(grid2[j]) * s2;
            }
            out += 8;
        }

        let qs2 = &qs_all[pair * 16 + 8..pair * 16 + 16];
        let qh2 = qh_all[pair * 2 + 1];
        let sg2 = &signs_all[pair * 8 + 4..pair * 8 + 8];
        for l in 0..4 {
            let idx1 = usize::from(qs2[2 * l]) | ((usize::from(qh2) << (8 - 2 * l)) & 256);
            let idx2 = usize::from(qs2[2 * l + 1]) | ((usize::from(qh2) << (7 - 2 * l)) & 256);
            let grid1 = IQ3S_GRID[idx1].to_le_bytes();
            let grid2 = IQ3S_GRID[idx2].to_le_bytes();
            let s_byte = sg2[l];
            for j in 0..4 {
                let s1 = if (s_byte & (1u8 << j)) != 0 {
                    -1.0_f32
                } else {
                    1.0_f32
                };
                let s2 = if (s_byte & (1u8 << (j + 4))) != 0 {
                    -1.0_f32
                } else {
                    1.0_f32
                };
                dst[out + j] = db2 * f32::from(grid1[j]) * s1;
                dst[out + j + 4] = db2 * f32::from(grid2[j]) * s2;
            }
            out += 8;
        }
    }
}

fn dequantize_iq4_xs_block(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    Iq4XsBlock::from_le_bytes(src)?.dequantize_into(dst)
}

/// Writes a quantized row's per-block scale (and minimum) header fields at the type's wire
/// offsets. Fixture and verification helpers use it to place deterministic `f16` scales into
/// synthetic rows; unquantized types (`F32`/`F16`/`Bf16`) carry no per-block header, and short
/// slices smaller than `qtype.block_bytes()` are left untouched.
pub fn write_block_scale_headers(qtype: QuantType, blk: &mut [u8], scale_bits: u16, min_bits: u16) {
    if blk.len() < qtype.block_bytes() {
        return;
    }
    match qtype {
        QuantType::F32 | QuantType::F16 | QuantType::Bf16 => {}
        QuantType::Q8_0
        | QuantType::Iq2Xs
        | QuantType::Iq4Nl
        | QuantType::Iq3S
        | QuantType::Iq4Xs
        | QuantType::Iq3Xxs => {
            blk[0..2].copy_from_slice(&scale_bits.to_le_bytes());
        }
        QuantType::Q2K => {
            blk[80..82].copy_from_slice(&scale_bits.to_le_bytes());
            blk[82..84].copy_from_slice(&min_bits.to_le_bytes());
        }
        QuantType::Q3K => {
            blk[108..110].copy_from_slice(&scale_bits.to_le_bytes());
        }
        QuantType::Q4K | QuantType::Q5K => {
            blk[0..2].copy_from_slice(&scale_bits.to_le_bytes());
            blk[2..4].copy_from_slice(&min_bits.to_le_bytes());
        }
        QuantType::Q6K => {
            blk[208..210].copy_from_slice(&scale_bits.to_le_bytes());
        }
    }
}

/// IQ2_XS lattice: 512 codewords of eight magnitudes in `{8, 25, 43}`, one byte each.
pub const IQ2XS_GRID: [u64; 512] = [
    0x0808080808080808,
    0x080808080808082b,
    0x0808080808081919,
    0x0808080808082b08,
    0x0808080808082b2b,
    0x0808080808190819,
    0x0808080808191908,
    0x080808080819192b,
    0x0808080808192b19,
    0x08080808082b0808,
    0x08080808082b082b,
    0x08080808082b1919,
    0x08080808082b2b08,
    0x0808080819080819,
    0x0808080819081908,
    0x080808081908192b,
    0x0808080819082b19,
    0x0808080819190808,
    0x080808081919082b,
    0x0808080819191919,
    0x0808080819192b08,
    0x08080808192b0819,
    0x08080808192b1908,
    0x080808082b080808,
    0x080808082b08082b,
    0x080808082b081919,
    0x080808082b082b08,
    0x080808082b190819,
    0x080808082b191908,
    0x080808082b192b19,
    0x080808082b2b0808,
    0x0808081908080819,
    0x0808081908081908,
    0x080808190808192b,
    0x0808081908082b19,
    0x0808081908190808,
    0x080808190819082b,
    0x0808081908191919,
    0x0808081908192b08,
    0x0808081908192b2b,
    0x08080819082b0819,
    0x08080819082b1908,
    0x0808081919080808,
    0x080808191908082b,
    0x0808081919081919,
    0x0808081919082b08,
    0x0808081919190819,
    0x0808081919191908,
    0x08080819192b0808,
    0x08080819192b2b08,
    0x080808192b080819,
    0x080808192b081908,
    0x080808192b190808,
    0x0808082b08080808,
    0x0808082b0808082b,
    0x0808082b08081919,
    0x0808082b08082b08,
    0x0808082b08190819,
    0x0808082b08191908,
    0x0808082b082b0808,
    0x0808082b19080819,
    0x0808082b19081908,
    0x0808082b19190808,
    0x0808082b19191919,
    0x0808082b2b080808,
    0x0808082b2b082b2b,
    0x0808190808080819,
    0x0808190808081908,
    0x080819080808192b,
    0x0808190808082b19,
    0x0808190808190808,
    0x080819080819082b,
    0x0808190808191919,
    0x0808190808192b08,
    0x08081908082b0819,
    0x08081908082b1908,
    0x0808190819080808,
    0x080819081908082b,
    0x0808190819081919,
    0x0808190819082b08,
    0x0808190819190819,
    0x0808190819191908,
    0x080819081919192b,
    0x08081908192b0808,
    0x080819082b080819,
    0x080819082b081908,
    0x080819082b190808,
    0x0808191908080808,
    0x080819190808082b,
    0x0808191908081919,
    0x0808191908082b08,
    0x0808191908190819,
    0x0808191908191908,
    0x08081919082b0808,
    0x0808191919080819,
    0x0808191919081908,
    0x0808191919190808,
    0x08081919192b0819,
    0x080819192b080808,
    0x0808192b08080819,
    0x0808192b08081908,
    0x0808192b08190808,
    0x0808192b082b192b,
    0x0808192b19080808,
    0x0808192b1908082b,
    0x0808192b2b081908,
    0x08082b0808080808,
    0x08082b080808082b,
    0x08082b0808081919,
    0x08082b0808082b08,
    0x08082b0808082b2b,
    0x08082b0808190819,
    0x08082b0808191908,
    0x08082b08082b0808,
    0x08082b08082b1919,
    0x08082b0819080819,
    0x08082b0819081908,
    0x08082b0819190808,
    0x08082b0819192b08,
    0x08082b082b080808,
    0x08082b082b2b0808,
    0x08082b082b2b2b2b,
    0x08082b1908080819,
    0x08082b1908081908,
    0x08082b1908190808,
    0x08082b1919080808,
    0x08082b192b080819,
    0x08082b192b082b19,
    0x08082b2b08080808,
    0x08082b2b082b0808,
    0x08082b2b082b2b08,
    0x08082b2b2b19192b,
    0x08082b2b2b2b0808,
    0x0819080808080819,
    0x0819080808081908,
    0x081908080808192b,
    0x0819080808082b19,
    0x0819080808190808,
    0x081908080819082b,
    0x0819080808191919,
    0x0819080808192b08,
    0x08190808082b0819,
    0x08190808082b1908,
    0x0819080819080808,
    0x081908081908082b,
    0x0819080819081919,
    0x0819080819082b08,
    0x0819080819190819,
    0x0819080819191908,
    0x08190808192b0808,
    0x08190808192b2b2b,
    0x081908082b080819,
    0x081908082b081908,
    0x081908082b190808,
    0x0819081908080808,
    0x081908190808082b,
    0x0819081908081919,
    0x0819081908082b08,
    0x0819081908190819,
    0x0819081908191908,
    0x08190819082b0808,
    0x0819081919080819,
    0x0819081919081908,
    0x0819081919190808,
    0x081908192b080808,
    0x081908192b191908,
    0x081908192b19192b,
    0x0819082b08080819,
    0x0819082b08081908,
    0x0819082b0808192b,
    0x0819082b08190808,
    0x0819082b19080808,
    0x0819082b192b0808,
    0x0819190808080808,
    0x081919080808082b,
    0x0819190808081919,
    0x0819190808082b08,
    0x0819190808190819,
    0x0819190808191908,
    0x08191908082b0808,
    0x0819190819080819,
    0x0819190819081908,
    0x0819190819082b19,
    0x0819190819190808,
    0x08191908192b1908,
    0x081919082b080808,
    0x0819191908080819,
    0x0819191908081908,
    0x0819191908190808,
    0x0819191919080808,
    0x0819192b08080808,
    0x0819192b08191908,
    0x0819192b19082b19,
    0x08192b0808080819,
    0x08192b0808081908,
    0x08192b0808190808,
    0x08192b080819082b,
    0x08192b0819080808,
    0x08192b0819191908,
    0x08192b082b08192b,
    0x08192b1908080808,
    0x08192b1908081919,
    0x08192b19192b192b,
    0x08192b2b19190819,
    0x08192b2b2b2b2b19,
    0x082b080808080808,
    0x082b08080808082b,
    0x082b080808081919,
    0x082b080808082b08,
    0x082b080808082b2b,
    0x082b080808190819,
    0x082b080808191908,
    0x082b0808082b0808,
    0x082b080819080819,
    0x082b080819081908,
    0x082b080819190808,
    0x082b08082b080808,
    0x082b08082b2b0808,
    0x082b081908080819,
    0x082b081908081908,
    0x082b081908190808,
    0x082b081919080808,
    0x082b081919082b08,
    0x082b0819192b1919,
    0x082b082b08080808,
    0x082b082b082b082b,
    0x082b082b2b080808,
    0x082b082b2b2b2b08,
    0x082b190808080819,
    0x082b190808081908,
    0x082b190808190808,
    0x082b1908082b2b19,
    0x082b190819080808,
    0x082b191908080808,
    0x082b191919080819,
    0x082b19191919082b,
    0x082b19192b192b19,
    0x082b192b08080819,
    0x082b192b08192b2b,
    0x082b192b2b2b192b,
    0x082b2b0808080808,
    0x082b2b0808082b08,
    0x082b2b0808082b2b,
    0x082b2b08082b0808,
    0x082b2b0819191919,
    0x082b2b082b082b08,
    0x082b2b082b2b082b,
    0x082b2b19192b2b08,
    0x082b2b192b190808,
    0x082b2b2b08082b08,
    0x082b2b2b082b0808,
    0x082b2b2b2b08082b,
    0x082b2b2b2b082b08,
    0x082b2b2b2b082b2b,
    0x1908080808080819,
    0x1908080808081908,
    0x190808080808192b,
    0x1908080808082b19,
    0x1908080808190808,
    0x190808080819082b,
    0x1908080808191919,
    0x1908080808192b08,
    0x19080808082b0819,
    0x19080808082b1908,
    0x1908080819080808,
    0x190808081908082b,
    0x1908080819081919,
    0x1908080819082b08,
    0x1908080819082b2b,
    0x1908080819190819,
    0x1908080819191908,
    0x19080808192b0808,
    0x19080808192b1919,
    0x190808082b080819,
    0x190808082b081908,
    0x190808082b190808,
    0x1908081908080808,
    0x190808190808082b,
    0x1908081908081919,
    0x1908081908082b08,
    0x1908081908190819,
    0x1908081908191908,
    0x19080819082b0808,
    0x1908081919080819,
    0x1908081919081908,
    0x1908081919190808,
    0x190808192b080808,
    0x190808192b081919,
    0x190808192b2b082b,
    0x1908082b08080819,
    0x1908082b08081908,
    0x1908082b08190808,
    0x1908082b0819082b,
    0x1908082b082b2b19,
    0x1908082b19080808,
    0x1908190808080808,
    0x190819080808082b,
    0x1908190808081919,
    0x1908190808082b08,
    0x1908190808190819,
    0x1908190808191908,
    0x1908190808192b19,
    0x19081908082b0808,
    0x1908190819080819,
    0x1908190819081908,
    0x1908190819190808,
    0x190819082b080808,
    0x190819082b191908,
    0x1908191908080819,
    0x1908191908081908,
    0x1908191908190808,
    0x19081919082b1908,
    0x1908191919080808,
    0x190819192b192b2b,
    0x1908192b08080808,
    0x1908192b08082b2b,
    0x1908192b19081908,
    0x1908192b19190808,
    0x19082b0808080819,
    0x19082b0808081908,
    0x19082b0808190808,
    0x19082b0819080808,
    0x19082b0819081919,
    0x19082b0819191908,
    0x19082b08192b082b,
    0x19082b1908080808,
    0x19082b1908190819,
    0x19082b1919081908,
    0x19082b1919190808,
    0x19082b19192b2b19,
    0x19082b2b08081908,
    0x1919080808080808,
    0x191908080808082b,
    0x1919080808081919,
    0x1919080808082b08,
    0x1919080808190819,
    0x1919080808191908,
    0x19190808082b0808,
    0x19190808082b2b08,
    0x1919080819080819,
    0x1919080819081908,
    0x1919080819190808,
    0x191908082b080808,
    0x1919081908080819,
    0x1919081908081908,
    0x1919081908190808,
    0x1919081908191919,
    0x1919081919080808,
    0x191908191908082b,
    0x1919082b08080808,
    0x1919082b19081908,
    0x1919082b2b2b2b2b,
    0x1919190808080819,
    0x1919190808081908,
    0x1919190808190808,
    0x19191908082b0819,
    0x1919190819080808,
    0x19191908192b0808,
    0x191919082b080819,
    0x191919082b2b0819,
    0x1919191908080808,
    0x1919191908082b08,
    0x191919192b080808,
    0x191919192b082b08,
    0x1919192b082b0819,
    0x1919192b192b2b08,
    0x1919192b2b2b0819,
    0x19192b0808080808,
    0x19192b0808191908,
    0x19192b0819080819,
    0x19192b0819190808,
    0x19192b082b192b19,
    0x19192b1908192b2b,
    0x19192b1919080808,
    0x19192b191908082b,
    0x19192b2b2b081919,
    0x192b080808080819,
    0x192b080808081908,
    0x192b080808190808,
    0x192b080819080808,
    0x192b080819191908,
    0x192b0808192b082b,
    0x192b08082b08192b,
    0x192b08082b2b2b19,
    0x192b081908080808,
    0x192b082b082b1908,
    0x192b082b19082b2b,
    0x192b082b2b19082b,
    0x192b190808080808,
    0x192b19080819192b,
    0x192b191908190808,
    0x192b191919080808,
    0x192b191919081919,
    0x192b19192b2b1908,
    0x192b2b0808080819,
    0x192b2b08192b2b2b,
    0x192b2b19082b1919,
    0x192b2b2b0808192b,
    0x192b2b2b19191908,
    0x192b2b2b192b082b,
    0x2b08080808080808,
    0x2b0808080808082b,
    0x2b08080808081919,
    0x2b08080808082b08,
    0x2b08080808190819,
    0x2b08080808191908,
    0x2b080808082b0808,
    0x2b080808082b2b2b,
    0x2b08080819080819,
    0x2b08080819081908,
    0x2b08080819190808,
    0x2b0808082b080808,
    0x2b0808082b08082b,
    0x2b0808082b2b2b08,
    0x2b0808082b2b2b2b,
    0x2b08081908080819,
    0x2b08081908081908,
    0x2b0808190808192b,
    0x2b08081908190808,
    0x2b08081919080808,
    0x2b08081919190819,
    0x2b08081919192b19,
    0x2b08082b08080808,
    0x2b08082b082b0808,
    0x2b08082b2b080808,
    0x2b08082b2b08082b,
    0x2b08082b2b2b0808,
    0x2b08082b2b2b2b08,
    0x2b08190808080819,
    0x2b08190808081908,
    0x2b08190808190808,
    0x2b0819080819082b,
    0x2b08190808191919,
    0x2b08190819080808,
    0x2b081908192b0808,
    0x2b0819082b082b19,
    0x2b08191908080808,
    0x2b08191919081908,
    0x2b0819192b2b1919,
    0x2b08192b08192b08,
    0x2b08192b192b2b2b,
    0x2b082b0808080808,
    0x2b082b0808082b08,
    0x2b082b08082b1919,
    0x2b082b0819192b2b,
    0x2b082b082b080808,
    0x2b082b082b08082b,
    0x2b082b082b2b2b08,
    0x2b082b190808192b,
    0x2b082b2b082b082b,
    0x2b082b2b2b080808,
    0x2b082b2b2b082b08,
    0x2b082b2b2b19192b,
    0x2b082b2b2b2b2b08,
    0x2b19080808080819,
    0x2b19080808081908,
    0x2b19080808190808,
    0x2b19080819080808,
    0x2b1908081919192b,
    0x2b1908082b081908,
    0x2b19081908080808,
    0x2b190819082b082b,
    0x2b190819192b1908,
    0x2b19082b1919192b,
    0x2b19082b2b082b19,
    0x2b19190808080808,
    0x2b19190808081919,
    0x2b19190819081908,
    0x2b19190819190808,
    0x2b19190819192b08,
    0x2b191919082b2b19,
    0x2b1919192b190808,
    0x2b1919192b19082b,
    0x2b19192b19080819,
    0x2b192b0819190819,
    0x2b192b082b2b192b,
    0x2b192b1919082b19,
    0x2b192b2b08191919,
    0x2b192b2b192b0808,
    0x2b2b080808080808,
    0x2b2b08080808082b,
    0x2b2b080808082b08,
    0x2b2b080808082b2b,
    0x2b2b0808082b0808,
    0x2b2b0808082b2b2b,
    0x2b2b08082b2b0808,
    0x2b2b081919190819,
    0x2b2b081919192b19,
    0x2b2b08192b2b192b,
    0x2b2b082b08080808,
    0x2b2b082b0808082b,
    0x2b2b082b08082b08,
    0x2b2b082b082b2b2b,
    0x2b2b082b2b080808,
    0x2b2b082b2b2b0808,
    0x2b2b190819080808,
    0x2b2b19082b191919,
    0x2b2b192b192b1919,
    0x2b2b192b2b192b08,
    0x2b2b2b0808082b2b,
    0x2b2b2b08082b0808,
    0x2b2b2b08082b082b,
    0x2b2b2b08082b2b08,
    0x2b2b2b082b2b0808,
    0x2b2b2b082b2b2b08,
    0x2b2b2b1908081908,
    0x2b2b2b192b081908,
    0x2b2b2b192b08192b,
    0x2b2b2b2b082b2b08,
    0x2b2b2b2b082b2b2b,
    0x2b2b2b2b2b190819,
    0x2b2b2b2b2b2b2b2b,
];

/// Authoritative 256-entry GGML `IQ3_XXS` magnitude codebook (4 packed u8 magnitudes per u32).
pub const IQ3XXS_GRID: [u32; 256] = [
    0x0404_0404,
    0x0404_0414,
    0x0404_0424,
    0x0404_0c0c,
    0x0404_0c1c,
    0x0404_0c3e,
    0x0404_1404,
    0x0404_1414,
    0x0404_1c0c,
    0x0404_2414,
    0x0404_3e1c,
    0x0404_3e2c,
    0x040c_040c,
    0x040c_041c,
    0x040c_0c04,
    0x040c_0c14,
    0x040c_140c,
    0x040c_142c,
    0x040c_1c04,
    0x040c_1c14,
    0x040c_240c,
    0x040c_2c24,
    0x040c_3e04,
    0x0414_0404,
    0x0414_0414,
    0x0414_0424,
    0x0414_0c0c,
    0x0414_1404,
    0x0414_1414,
    0x0414_1c0c,
    0x0414_1c1c,
    0x0414_1c3e,
    0x0414_2c0c,
    0x0414_2c3e,
    0x0414_3e2c,
    0x041c_040c,
    0x041c_043e,
    0x041c_0c04,
    0x041c_0c14,
    0x041c_142c,
    0x041c_3e04,
    0x0424_0c1c,
    0x0424_1c3e,
    0x0424_2424,
    0x0424_2c3e,
    0x0424_3e1c,
    0x0424_3e2c,
    0x042c_040c,
    0x042c_043e,
    0x042c_1c14,
    0x042c_2c14,
    0x0434_1c2c,
    0x0434_3424,
    0x043e_0c04,
    0x043e_0c24,
    0x043e_0c34,
    0x043e_241c,
    0x043e_340c,
    0x0c04_040c,
    0x0c04_041c,
    0x0c04_0c04,
    0x0c04_0c14,
    0x0c04_140c,
    0x0c04_141c,
    0x0c04_1c04,
    0x0c04_1c14,
    0x0c04_1c24,
    0x0c04_243e,
    0x0c04_2c04,
    0x0c0c_0404,
    0x0c0c_0414,
    0x0c0c_0c0c,
    0x0c0c_1404,
    0x0c0c_1414,
    0x0c14_040c,
    0x0c14_041c,
    0x0c14_0c04,
    0x0c14_0c14,
    0x0c14_140c,
    0x0c14_1c04,
    0x0c14_3e14,
    0x0c1c_0404,
    0x0c1c_0414,
    0x0c1c_1404,
    0x0c1c_1c0c,
    0x0c1c_2434,
    0x0c1c_3434,
    0x0c24_040c,
    0x0c24_042c,
    0x0c24_2c04,
    0x0c2c_1404,
    0x0c2c_1424,
    0x0c2c_2434,
    0x0c2c_3e0c,
    0x0c34_042c,
    0x0c3e_1414,
    0x0c3e_2404,
    0x1404_0404,
    0x1404_0414,
    0x1404_0c0c,
    0x1404_0c1c,
    0x1404_1404,
    0x1404_1414,
    0x1404_1434,
    0x1404_1c0c,
    0x1404_2414,
    0x140c_040c,
    0x140c_041c,
    0x140c_042c,
    0x140c_0c04,
    0x140c_0c14,
    0x140c_140c,
    0x140c_1c04,
    0x140c_341c,
    0x140c_343e,
    0x140c_3e04,
    0x1414_0404,
    0x1414_0414,
    0x1414_0c0c,
    0x1414_0c3e,
    0x1414_1404,
    0x1414_1414,
    0x1414_1c3e,
    0x1414_2404,
    0x1414_2c2c,
    0x141c_040c,
    0x141c_0c04,
    0x141c_0c24,
    0x141c_3e04,
    0x141c_3e24,
    0x1424_1c2c,
    0x1424_2c1c,
    0x142c_041c,
    0x142c_143e,
    0x142c_240c,
    0x142c_3e24,
    0x143e_040c,
    0x143e_041c,
    0x143e_0c34,
    0x143e_242c,
    0x1c04_040c,
    0x1c04_0c04,
    0x1c04_0c14,
    0x1c04_140c,
    0x1c04_141c,
    0x1c04_2c04,
    0x1c04_342c,
    0x1c04_3e14,
    0x1c0c_0404,
    0x1c0c_0414,
    0x1c0c_1404,
    0x1c0c_1c0c,
    0x1c0c_2424,
    0x1c0c_2434,
    0x1c14_040c,
    0x1c14_041c,
    0x1c14_0c04,
    0x1c14_142c,
    0x1c14_2c14,
    0x1c14_3e14,
    0x1c1c_0c0c,
    0x1c1c_1c1c,
    0x1c24_1c04,
    0x1c24_243e,
    0x1c24_3e14,
    0x1c2c_0404,
    0x1c2c_0434,
    0x1c2c_1414,
    0x1c2c_2c2c,
    0x1c34_0c24,
    0x1c34_1c34,
    0x1c34_341c,
    0x1c3e_1c1c,
    0x1c3e_3404,
    0x2404_0424,
    0x2404_0c3e,
    0x2404_1c2c,
    0x2404_1c3e,
    0x2404_2c1c,
    0x2404_2c3e,
    0x240c_3e24,
    0x2414_1404,
    0x2414_1c3e,
    0x2414_2404,
    0x2414_3404,
    0x2414_3434,
    0x241c_043e,
    0x241c_242c,
    0x2424_0424,
    0x2424_2c0c,
    0x2424_3424,
    0x242c_142c,
    0x242c_241c,
    0x242c_3e04,
    0x243e_042c,
    0x243e_0c04,
    0x243e_0c14,
    0x243e_1c04,
    0x2c04_0c14,
    0x2c04_240c,
    0x2c04_3e04,
    0x2c0c_0404,
    0x2c0c_0434,
    0x2c0c_1434,
    0x2c0c_2c2c,
    0x2c14_0c24,
    0x2c14_1c14,
    0x2c14_3e14,
    0x2c1c_0414,
    0x2c1c_2c1c,
    0x2c24_0c04,
    0x2c24_141c,
    0x2c24_143e,
    0x2c24_3e14,
    0x2c2c_0414,
    0x2c2c_1c0c,
    0x2c34_2c04,
    0x2c3e_1424,
    0x2c3e_2414,
    0x3404_1424,
    0x3404_2424,
    0x3404_2434,
    0x3404_3424,
    0x340c_140c,
    0x340c_340c,
    0x3414_0c3e,
    0x3414_3424,
    0x341c_1c04,
    0x341c_1c34,
    0x3424_2424,
    0x342c_042c,
    0x342c_2c14,
    0x3434_1c1c,
    0x343e_041c,
    0x343e_140c,
    0x3e04_041c,
    0x3e04_042c,
    0x3e04_043e,
    0x3e04_0c04,
    0x3e04_1c14,
    0x3e04_2c14,
    0x3e0c_1434,
    0x3e0c_2404,
    0x3e14_0c14,
    0x3e14_242c,
    0x3e14_2c14,
    0x3e1c_0404,
    0x3e1c_0c2c,
    0x3e1c_1c1c,
    0x3e1c_3404,
    0x3e24_140c,
    0x3e24_240c,
    0x3e2c_0404,
    0x3e2c_0414,
    0x3e2c_1424,
    0x3e34_1c04,
];

/// Authoritative 512-entry GGML `IQ3_S` magnitude codebook (4 packed u8 magnitudes per u32).
pub const IQ3S_GRID: [u32; 512] = [
    0x0101_0101,
    0x0101_0103,
    0x0101_0105,
    0x0101_010b,
    0x0101_010f,
    0x0101_0301,
    0x0101_0303,
    0x0101_0305,
    0x0101_0309,
    0x0101_030d,
    0x0101_0501,
    0x0101_0503,
    0x0101_050b,
    0x0101_0707,
    0x0101_0901,
    0x0101_0905,
    0x0101_090b,
    0x0101_090f,
    0x0101_0b03,
    0x0101_0b07,
    0x0101_0d01,
    0x0101_0d05,
    0x0101_0f03,
    0x0101_0f09,
    0x0101_0f0f,
    0x0103_0101,
    0x0103_0103,
    0x0103_0105,
    0x0103_0109,
    0x0103_0301,
    0x0103_0303,
    0x0103_030b,
    0x0103_0501,
    0x0103_0507,
    0x0103_050f,
    0x0103_0703,
    0x0103_070b,
    0x0103_0909,
    0x0103_0d03,
    0x0103_0d0b,
    0x0103_0f05,
    0x0105_0101,
    0x0105_0103,
    0x0105_010b,
    0x0105_010f,
    0x0105_0301,
    0x0105_0307,
    0x0105_030d,
    0x0105_0503,
    0x0105_050b,
    0x0105_0701,
    0x0105_0709,
    0x0105_0905,
    0x0105_090b,
    0x0105_090f,
    0x0105_0b03,
    0x0105_0b07,
    0x0105_0f01,
    0x0105_0f07,
    0x0107_0107,
    0x0107_0303,
    0x0107_030b,
    0x0107_0501,
    0x0107_0505,
    0x0107_0703,
    0x0107_0707,
    0x0107_070d,
    0x0107_0909,
    0x0107_0b01,
    0x0107_0b05,
    0x0107_0d0f,
    0x0107_0f03,
    0x0107_0f0b,
    0x0109_0101,
    0x0109_0307,
    0x0109_030f,
    0x0109_0503,
    0x0109_0509,
    0x0109_0705,
    0x0109_0901,
    0x0109_0907,
    0x0109_0b03,
    0x0109_0f01,
    0x010b_0105,
    0x010b_0109,
    0x010b_0501,
    0x010b_0505,
    0x010b_050d,
    0x010b_0707,
    0x010b_0903,
    0x010b_090b,
    0x010b_090f,
    0x010b_0d0d,
    0x010b_0f07,
    0x010d_010d,
    0x010d_0303,
    0x010d_0307,
    0x010d_0703,
    0x010d_0b05,
    0x010d_0f03,
    0x010f_0101,
    0x010f_0105,
    0x010f_0109,
    0x010f_0501,
    0x010f_0505,
    0x010f_050d,
    0x010f_0707,
    0x010f_0b01,
    0x010f_0b09,
    0x0301_0101,
    0x0301_0103,
    0x0301_0105,
    0x0301_0109,
    0x0301_0301,
    0x0301_0303,
    0x0301_0307,
    0x0301_030b,
    0x0301_030f,
    0x0301_0501,
    0x0301_0505,
    0x0301_0703,
    0x0301_0709,
    0x0301_070d,
    0x0301_0b09,
    0x0301_0b0d,
    0x0301_0d03,
    0x0301_0f05,
    0x0303_0101,
    0x0303_0103,
    0x0303_0107,
    0x0303_010d,
    0x0303_0301,
    0x0303_0309,
    0x0303_0503,
    0x0303_0701,
    0x0303_0707,
    0x0303_0903,
    0x0303_0b01,
    0x0303_0b05,
    0x0303_0f01,
    0x0303_0f0d,
    0x0305_0101,
    0x0305_0305,
    0x0305_030b,
    0x0305_030f,
    0x0305_0501,
    0x0305_0509,
    0x0305_0705,
    0x0305_0901,
    0x0305_0907,
    0x0305_0b0b,
    0x0305_0d01,
    0x0305_0f05,
    0x0307_0103,
    0x0307_0109,
    0x0307_010f,
    0x0307_0301,
    0x0307_0307,
    0x0307_0503,
    0x0307_050f,
    0x0307_0701,
    0x0307_0709,
    0x0307_0903,
    0x0307_0d05,
    0x0307_0f01,
    0x0309_0107,
    0x0309_010b,
    0x0309_0305,
    0x0309_0309,
    0x0309_0703,
    0x0309_0707,
    0x0309_0905,
    0x0309_090d,
    0x0309_0b01,
    0x0309_0b09,
    0x030b_0103,
    0x030b_0301,
    0x030b_0307,
    0x030b_0503,
    0x030b_0701,
    0x030b_0705,
    0x030b_0b03,
    0x030d_0501,
    0x030d_0509,
    0x030d_050f,
    0x030d_0909,
    0x030d_090d,
    0x030f_0103,
    0x030f_0107,
    0x030f_0301,
    0x030f_0305,
    0x030f_0503,
    0x030f_070b,
    0x030f_0903,
    0x030f_0d05,
    0x030f_0f01,
    0x0501_0101,
    0x0501_0103,
    0x0501_0107,
    0x0501_010b,
    0x0501_010f,
    0x0501_0301,
    0x0501_0305,
    0x0501_0309,
    0x0501_030d,
    0x0501_0503,
    0x0501_0507,
    0x0501_050f,
    0x0501_0701,
    0x0501_0705,
    0x0501_0903,
    0x0501_0907,
    0x0501_090b,
    0x0501_0b01,
    0x0501_0b05,
    0x0501_0d0f,
    0x0501_0f01,
    0x0501_0f07,
    0x0501_0f0b,
    0x0503_0101,
    0x0503_0105,
    0x0503_0301,
    0x0503_0307,
    0x0503_030f,
    0x0503_0505,
    0x0503_050b,
    0x0503_0703,
    0x0503_0709,
    0x0503_0905,
    0x0503_0b03,
    0x0505_0103,
    0x0505_0109,
    0x0505_010f,
    0x0505_0503,
    0x0505_0507,
    0x0505_0701,
    0x0505_070f,
    0x0505_0903,
    0x0505_0b07,
    0x0505_0b0f,
    0x0505_0f03,
    0x0505_0f09,
    0x0507_0101,
    0x0507_0105,
    0x0507_010b,
    0x0507_0303,
    0x0507_0505,
    0x0507_0509,
    0x0507_0703,
    0x0507_0707,
    0x0507_0905,
    0x0507_0b01,
    0x0507_0d0d,
    0x0509_0103,
    0x0509_010f,
    0x0509_0501,
    0x0509_0507,
    0x0509_0705,
    0x0509_070b,
    0x0509_0903,
    0x0509_0f05,
    0x0509_0f0b,
    0x050b_0109,
    0x050b_0303,
    0x050b_0505,
    0x050b_070f,
    0x050b_0901,
    0x050b_0b07,
    0x050b_0f01,
    0x050d_0101,
    0x050d_0105,
    0x050d_010f,
    0x050d_0503,
    0x050d_0b0b,
    0x050d_0d03,
    0x050f_010b,
    0x050f_0303,
    0x050f_050d,
    0x050f_0701,
    0x050f_0907,
    0x050f_0b01,
    0x0701_0105,
    0x0701_0303,
    0x0701_0307,
    0x0701_030b,
    0x0701_030f,
    0x0701_0505,
    0x0701_0703,
    0x0701_0707,
    0x0701_070b,
    0x0701_0905,
    0x0701_0909,
    0x0701_090f,
    0x0701_0b03,
    0x0701_0d07,
    0x0701_0f03,
    0x0703_0103,
    0x0703_0107,
    0x0703_010b,
    0x0703_0309,
    0x0703_0503,
    0x0703_0507,
    0x0703_0901,
    0x0703_0d01,
    0x0703_0f05,
    0x0703_0f0d,
    0x0705_0101,
    0x0705_0305,
    0x0705_0501,
    0x0705_0705,
    0x0705_0709,
    0x0705_0b01,
    0x0707_0103,
    0x0707_0301,
    0x0707_0309,
    0x0707_0503,
    0x0707_0507,
    0x0707_050f,
    0x0707_0701,
    0x0707_0903,
    0x0707_0907,
    0x0707_090f,
    0x0707_0b0b,
    0x0707_0f07,
    0x0709_0107,
    0x0709_0303,
    0x0709_030d,
    0x0709_0505,
    0x0709_0703,
    0x0709_0b05,
    0x0709_0d01,
    0x0709_0d09,
    0x070b_0103,
    0x070b_0301,
    0x070b_0305,
    0x070b_050b,
    0x070b_0705,
    0x070b_0909,
    0x070b_0b0d,
    0x070b_0f07,
    0x070d_030d,
    0x070d_0903,
    0x070f_0103,
    0x070f_0107,
    0x070f_0501,
    0x070f_0505,
    0x070f_070b,
    0x0901_0101,
    0x0901_0109,
    0x0901_0305,
    0x0901_0501,
    0x0901_0509,
    0x0901_050f,
    0x0901_0705,
    0x0901_0903,
    0x0901_0b01,
    0x0901_0f01,
    0x0903_0105,
    0x0903_010f,
    0x0903_0303,
    0x0903_0307,
    0x0903_0505,
    0x0903_0701,
    0x0903_070b,
    0x0903_0907,
    0x0903_0b03,
    0x0903_0b0b,
    0x0905_0103,
    0x0905_0107,
    0x0905_0301,
    0x0905_030b,
    0x0905_0503,
    0x0905_0707,
    0x0905_0901,
    0x0905_0b0f,
    0x0905_0d05,
    0x0905_0f01,
    0x0907_0109,
    0x0907_0303,
    0x0907_0307,
    0x0907_0501,
    0x0907_0505,
    0x0907_0703,
    0x0907_070b,
    0x0909_0101,
    0x0909_0105,
    0x0909_0509,
    0x0909_070f,
    0x0909_0901,
    0x0909_0f03,
    0x090b_010b,
    0x090b_010f,
    0x090b_0503,
    0x090b_0d05,
    0x090d_0307,
    0x090d_0709,
    0x090d_0d01,
    0x090f_0301,
    0x090f_030b,
    0x090f_0701,
    0x090f_0907,
    0x090f_0b03,
    0x0b01_0105,
    0x0b01_0301,
    0x0b01_0309,
    0x0b01_0505,
    0x0b01_0901,
    0x0b01_0909,
    0x0b01_090f,
    0x0b01_0b05,
    0x0b01_0d0d,
    0x0b01_0f09,
    0x0b03_0103,
    0x0b03_0107,
    0x0b03_010b,
    0x0b03_0305,
    0x0b03_0503,
    0x0b03_0705,
    0x0b03_0f05,
    0x0b05_0101,
    0x0b05_0303,
    0x0b05_0507,
    0x0b05_0701,
    0x0b05_070d,
    0x0b05_0b07,
    0x0b07_0105,
    0x0b07_010f,
    0x0b07_0301,
    0x0b07_050f,
    0x0b07_0909,
    0x0b07_0b03,
    0x0b07_0d0b,
    0x0b07_0f07,
    0x0b09_0103,
    0x0b09_0109,
    0x0b09_0501,
    0x0b09_0705,
    0x0b09_090d,
    0x0b0b_0305,
    0x0b0b_050d,
    0x0b0b_0b03,
    0x0b0b_0b07,
    0x0b0d_0905,
    0x0b0f_0105,
    0x0b0f_0109,
    0x0b0f_0505,
    0x0d01_0303,
    0x0d01_0307,
    0x0d01_030b,
    0x0d01_0703,
    0x0d01_0707,
    0x0d01_0d01,
    0x0d03_0101,
    0x0d03_0501,
    0x0d03_050f,
    0x0d03_0d09,
    0x0d05_0305,
    0x0d05_0709,
    0x0d05_0905,
    0x0d05_0b0b,
    0x0d05_0d05,
    0x0d05_0f01,
    0x0d07_0101,
    0x0d07_0309,
    0x0d07_0503,
    0x0d07_0901,
    0x0d09_050b,
    0x0d09_0907,
    0x0d09_0d05,
    0x0d0b_0101,
    0x0d0b_0107,
    0x0d0b_0709,
    0x0d0b_0d01,
    0x0d0d_010b,
    0x0d0d_0901,
    0x0d0f_0303,
    0x0d0f_0307,
    0x0f01_0101,
    0x0f01_0109,
    0x0f01_010f,
    0x0f01_0501,
    0x0f01_0505,
    0x0f01_070d,
    0x0f01_0901,
    0x0f01_0b09,
    0x0f01_0d05,
    0x0f03_0105,
    0x0f03_0303,
    0x0f03_0509,
    0x0f03_0907,
    0x0f03_090b,
    0x0f05_0103,
    0x0f05_0109,
    0x0f05_0301,
    0x0f05_030d,
    0x0f05_0503,
    0x0f05_0701,
    0x0f05_0b03,
    0x0f07_0105,
    0x0f07_0705,
    0x0f07_070b,
    0x0f07_0b07,
    0x0f09_0103,
    0x0f09_010b,
    0x0f09_0307,
    0x0f09_0501,
    0x0f09_0b01,
    0x0f0b_0505,
    0x0f0b_0905,
    0x0f0d_0105,
    0x0f0d_0703,
    0x0f0f_0101,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_quant_types_dequantize_and_stream_dot_identically() -> Result<(), QuantError> {
        let all = [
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
        let cols = 256usize;
        let k = 3usize;
        let mut acts = vec![0.0_f32; k * cols];
        for c in 0..k {
            for i in 0..cols {
                acts[c * cols + i] = (((i + c * 17) as f32) - 128.0) * 0.01;
            }
        }

        for qtype in all {
            let nbytes = qtype.row_bytes(cols)?;
            let mut raw = vec![0u8; nbytes];
            for (idx, b) in raw.iter_mut().enumerate() {
                *b = ((idx * 37 + 11) & 0xff) as u8;
            }
            // Pin scale fields to finite small f16 (0x3800 = 0.5) so synthetic blocks never hold NaN/Inf.
            match qtype {
                QuantType::F32 => {
                    for (i, chunk) in raw.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        *chunk = (((i as f32) - 100.0) * 0.05).to_le_bytes();
                    }
                }
                QuantType::F16 => {
                    for chunk in raw.as_chunks_mut::<2>().0 {
                        *chunk = 0x3800u16.to_le_bytes();
                    }
                }
                QuantType::Bf16 => {
                    for chunk in raw.as_chunks_mut::<2>().0 {
                        *chunk = 0x3f00u16.to_le_bytes();
                    }
                }
                QuantType::Q8_0 | QuantType::Iq4Nl => {
                    for blk in raw.chunks_exact_mut(qtype.block_bytes()) {
                        blk[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
                    }
                }
                QuantType::Q2K => {
                    raw[80..82].copy_from_slice(&0x3800u16.to_le_bytes());
                    raw[82..84].copy_from_slice(&0x3400u16.to_le_bytes());
                }
                QuantType::Q3K => raw[108..110].copy_from_slice(&0x3800u16.to_le_bytes()),
                QuantType::Q4K | QuantType::Q5K => {
                    raw[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
                    raw[2..4].copy_from_slice(&0x3400u16.to_le_bytes());
                }
                QuantType::Q6K => raw[208..210].copy_from_slice(&0x3800u16.to_le_bytes()),
                QuantType::Iq2Xs | QuantType::Iq3Xxs | QuantType::Iq3S | QuantType::Iq4Xs => {
                    raw[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
                }
            }

            let mut dense = vec![0.0_f32; cols];
            dequantize_row(qtype, &raw, &mut dense)?;
            assert!(
                dense.iter().all(|v| v.is_finite()),
                "non-finite in {qtype:?}"
            );

            let mut dots = [0.0_f32; 3];
            dot_row_k_columns(qtype, &raw, cols, k, &acts, &mut dots)?;
            for c in 0..k {
                let mut ref_dot = 0.0_f32;
                for (&w, &a) in dense.iter().zip(&acts[c * cols..(c + 1) * cols]) {
                    ref_dot = w.mul_add(a, ref_dot);
                }
                assert!(
                    (dots[c] - ref_dot).abs() < 1e-4,
                    "dot mismatch for {qtype:?} col {c}: {} vs {ref_dot}",
                    dots[c]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn iq_signs_parity_matches_ggml_table() {
        assert_eq!(iq_signs_parity(0), 0);
        assert_eq!(iq_signs_parity(1), 129);
        assert_eq!(iq_signs_parity(2), 130);
        assert_eq!(iq_signs_parity(3), 3);
        assert_eq!(iq_signs_parity(4), 132);
        assert_eq!(iq_signs_parity(127), 255);
        for v in 0..128u8 {
            assert_eq!(iq_signs_parity(v).count_ones() % 2, 0);
        }
    }

    #[test]
    fn write_block_scale_headers_ignores_short_slices() {
        for qtype in [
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
            QuantType::Iq3S,
            QuantType::Iq4Nl,
            QuantType::Iq4Xs,
        ] {
            let short_len = qtype.block_bytes().saturating_sub(1);
            let mut buf = vec![0xa5_u8; short_len];
            write_block_scale_headers(qtype, &mut buf, 0x3c00, 0x3800);
            assert!(buf.iter().all(|&b| b == 0xa5));
        }
    }
}
