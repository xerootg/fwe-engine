//! `IeeeInt8Tile` (`ieee-int8-tile@v1`) integer matrix-core prefill specification and
//! batch-invariant `IeeeLane32` MoE one-warp GEMV reference.
//!
//! # Written Specification (`ieee-int8-tile@v1`)
//!
//! [`ReferenceOrder::IeeeInt8Tile`] is the universal hardware `INT8 x INT8 -> INT32` matrix-core
//! prefill companion to [`ReferenceOrder::IeeeLane32`]. Every quantized weight format in
//! [`IeeeDotWeight`] unpacks losslessly to signed 8-bit integers (`i8`, `[-128, 127]`) per
//! 32-element (or 16-element) sub-block, executes exact two's-complement `int32` inner products
//! on the target's native `INT8` matrix engine (`mma.sync.aligned.m16n8k32` on NVIDIA Ampere+,
//! `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` / `_gfx12` on AMD RDNA 3/3.5/4, `DPAS` on Intel
//! XMX, or SIMD/scalar byte-dots on CPU), and folds sub-blocks strictly left-to-right (`0..nb`,
//! `s = 0..8`) in IEEE-754 binary32 round-to-nearest-even with subnormals preserved and implicit
//! contraction disabled:
//!
//! - **`Q8_0`** (`k = 32` full tile, `32` elements/block):
//!   `w_i8[0..32] = wb[2..34] as i8`, `dot32 = sum_{i=0..32} w_i8[i] * y.qs[i]`,
//!   `scale = ieee_mul(f16_to_f32(w.d), f16_to_f32(y.d))`,
//!   `acc = ieee_fma(scale, dot32 as f32, acc)`.
//! - **`Q4_K`** (`k = 32` full tile, `256` elements/super-block, `s = 0..8`):
//!   `w_i8[pos] in [0, 15]`, `dot32 = sum w_i8 * y.qs`, `sum_y = sum_{pos=0..32} y.qs[pos]`,
//!   `sumf_d = ieee_fma(d8, (dot32 * sc) as f32, sumf_d)`,
//!   `sumf_m = ieee_fma(d8, (sum_y * m) as f32, sumf_m)`, then
//!   `term_min = ieee_mul(dmin, sumf_m)`, `acc = ieee_add(acc, ieee_fma(d, sumf_d, -term_min))`.
//! - **`Q5_K`** (`k = 32` full tile, `256` elements/super-block, `s = 0..8`):
//!   `w_i8[pos] = low | high in [0, 31]`, same `(sumf_d, sumf_m, d, dmin)` fold as `Q4_K`.
//! - **`Q2_K`** (`k = 32` full tile, `256` elements/super-block, `s = 0..8`):
//!   Because `wq in [0, 3]` and `sc in [0, 15]`, pre-scaled `w_i8[pos] = (wq * sc_half) in [0, 45]`
//!   fits losslessly in signed `i8`! One `k = 32` tile yields exact
//!   `dot32_scaled = sc0 * dot_lo16 + sc1 * dot_hi16`; `sum_m = m0 * sum_y_lo16 + m1 * sum_y_hi16`;
//!   `sumf_d = ieee_fma(d8, dot32_scaled as f32, sumf_d)`,
//!   `sumf_m = ieee_fma(d8, sum_m as f32, sumf_m)`, then
//!   `term_min = ieee_mul(dmin, sumf_m)`, `acc = ieee_add(acc, ieee_fma(d, sumf_d, -term_min))`.
//! - **`Q3_K`** (`2 x k = 16` sub-tiles, `256` elements/super-block, `s = 0..8`):
//!   `w_i8[pos] in [-4, 3]`, `isum = dot_lo16 * sc0 + dot_hi16 * sc1` (`sc in [-32, 31]`),
//!   `sumf = ieee_fma(d8, isum as f32, sumf)`, then `acc = ieee_fma(d, sumf, acc)`.
//! - **`Q6_K`** (`2 x k = 16` sub-tiles, `256` elements/super-block, `s = 0..8`):
//!   `w_i8[pos] in [-32, 31]`, `isum = dot_lo16 * sc0 + dot_hi16 * sc1` (`sc in [-128, 127]`),
//!   `sumf = ieee_fma(d8, isum as f32, sumf)`, then `acc = ieee_fma(d, sumf, acc)`.
//! - **`IQ2_XS`** (`2 x k = 16` sub-tiles, `256` elements/super-block, `s = 0..8`):
//!   `w_i8[pos] in [-43, 43]`, `ls0 = 2*(sc_byte & 0x0f) + 1`, `ls1 = 2*(sc_byte >> 4) + 1`,
//!   `isum = ls0 * dot_lo16 + ls1 * dot_hi16`,
//!   `scale = ieee_mul(ieee_mul(d, d8), 0.125)`, `acc = ieee_fma(scale, isum as f32, acc)`.
//! - **`IQ3_XXS`** (`k = 32` full tile, `256` elements/super-block, `s = 0..8`):
//!   `w_i8[pos] in [-62, 62]`, `ls = 2*(aux32 >> 28) + 1`, `isum = ls * dot32`,
//!   `scale = ieee_mul(ieee_mul(d, d8), 0.25)`, `acc = ieee_fma(scale, isum as f32, acc)`.
//! - **`IQ4_XS`** (`k = 32` full tile, `256` elements/super-block, `s = 0..8`):
//!   `w_i8[pos] in [-127, 113]`, `isum = sub_scale * dot32`,
//!   `scale = ieee_mul(d, d8)`, `acc = ieee_fma(scale, isum as f32, acc)`.
//!
//! # Batch-Invariant MoE One-Warp GEMV (`IeeeLane32`)
//!
//! [`moe_gemv_q8_1_ieee_lane32`] and [`moe_gemv_ieee_lane32`] evaluate routed experts for
//! `n_cols * top_k` `(column, slot)` pairs under [`ReferenceOrder::IeeeLane32`]. A single
//! validated [`MoeWeightLayout`] serves both contiguous 3D expert arenas
//! (`[in_dim, out_dim, n_experts]`) and [`ExpertBank`] slot-mapped registered host regions
//! (`slot_map[col * top_k + slot] -> bank_slot_idx`), guaranteeing bit-for-bit batch invariance
//! across `n_cols`, `top_k`, and bank slot placement.

use core::fmt;

use crate::expert_bank::{BankError, ExpertBank};
use crate::ggml_quant::{IQ2XS_GRID, IQ3XXS_GRID, get_scale_min_k4, iq_signs_parity};
use crate::ieee_lane32::{
    IeeeDotWeight, Q8_1_BLOCK_BYTES, Q81Block, QK8_1, ieee_add, ieee_fma, ieee_mul, q8_1_row_bytes,
    quantize_q8_1_row, unpack_q3_k_scales, vec_dot_ieee_lane32,
};
use crate::quant::{IQ4_XS_BLOCK_BYTES, Iq4XsBlock, Q8_0_BLOCK_BYTES, QuantError, f16_to_f32};
use crate::reference_order::ReferenceOrder;

/// Declared reference order implemented by the prefill matrix-core kernels in this module.
pub const REFERENCE_ORDER: ReferenceOrder = ReferenceOrder::IeeeInt8Tile;

#[inline]
fn f16_le(bytes: &[u8], offset: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[offset], bytes[offset + 1]]))
}

#[inline]
fn dot_i8_16(w: &[i8], y_bytes: &[u8]) -> i32 {
    let mut sum = 0i32;
    for i in 0..16 {
        sum += i32::from(w[i]) * i32::from(y_bytes[i] as i8);
    }
    sum
}

#[inline]
fn dot_i8_32(w: &[i8; 32], y_bytes: &[u8]) -> i32 {
    let mut sum = 0i32;
    for i in 0..32 {
        sum += i32::from(w[i]) * i32::from(y_bytes[i] as i8);
    }
    sum
}

#[inline]
fn sum_y_16(y_bytes: &[u8]) -> i32 {
    let mut sum = 0i32;
    for &b in &y_bytes[..16] {
        sum += i32::from(b as i8);
    }
    sum
}

fn dot_q8_0(row: &[u8], y_blocks: &[[u8; Q8_1_BLOCK_BYTES]]) -> f32 {
    let w_blocks = row.as_chunks::<Q8_0_BLOCK_BYTES>().0;
    let mut acc = 0.0_f32;
    for (wb, yb) in w_blocks.iter().zip(y_blocks.iter()) {
        let mut w_i8 = [0i8; 32];
        for i in 0..32 {
            w_i8[i] = wb[2 + i] as i8;
        }
        let dot = dot_i8_32(&w_i8, &yb[4..36]);
        let scale = ieee_mul(f16_le(wb, 0), f16_le(yb, 0));
        acc = ieee_fma(scale, dot as f32, acc);
    }
    acc
}

fn dot_q4_k(row: &[u8], y_blocks: &[[u8; Q8_1_BLOCK_BYTES]]) -> f32 {
    const Q4_K_BYTES: usize = 144;
    let w_blocks = row.as_chunks::<Q4_K_BYTES>().0;
    let mut acc = 0.0_f32;
    for (kbx, wb) in w_blocks.iter().enumerate() {
        let d = f16_le(wb, 0);
        let dmin = f16_le(wb, 2);
        let scales = &wb[4..16];
        let mut sumf_d = 0.0_f32;
        let mut sumf_m = 0.0_f32;
        for s in 0..8 {
            let (sc, m) = get_scale_min_k4(s, scales);
            let q_group = s / 2;
            let shift = 4 * (s % 2);
            let qs_group = &wb[16 + 32 * q_group..16 + 32 * (q_group + 1)];
            let mut w_i8 = [0i8; 32];
            for pos in 0..32 {
                w_i8[pos] = ((qs_group[pos] >> shift) & 0x0f) as i8;
            }
            let yb = &y_blocks[8 * kbx + s];
            let d8 = f16_le(yb, 0);
            let dot = dot_i8_32(&w_i8, &yb[4..36]);
            let sum_y = sum_y_16(&yb[4..20]) + sum_y_16(&yb[20..36]);
            sumf_d = ieee_fma(d8, (dot * i32::from(sc)) as f32, sumf_d);
            sumf_m = ieee_fma(d8, (sum_y * i32::from(m)) as f32, sumf_m);
        }
        let term_min = ieee_mul(dmin, sumf_m);
        let block_val = ieee_fma(d, sumf_d, -term_min);
        acc = ieee_add(acc, block_val);
    }
    acc
}

fn dot_q5_k(row: &[u8], y_blocks: &[[u8; Q8_1_BLOCK_BYTES]]) -> f32 {
    const Q5_K_BYTES: usize = 176;
    let w_blocks = row.as_chunks::<Q5_K_BYTES>().0;
    let mut acc = 0.0_f32;
    for (kbx, wb) in w_blocks.iter().enumerate() {
        let d = f16_le(wb, 0);
        let dmin = f16_le(wb, 2);
        let scales = &wb[4..16];
        let qh = &wb[16..48];
        let mut sumf_d = 0.0_f32;
        let mut sumf_m = 0.0_f32;
        for s in 0..8 {
            let (sc, m) = get_scale_min_k4(s, scales);
            let q_group = s / 2;
            let shift = 4 * (s % 2);
            let qs_group = &wb[48 + 32 * q_group..48 + 32 * (q_group + 1)];
            let mut w_i8 = [0i8; 32];
            for pos in 0..32 {
                let low = (qs_group[pos] >> shift) & 0x0f;
                let high = ((qh[pos] >> s) & 0x01) << 4;
                w_i8[pos] = (low | high) as i8;
            }
            let yb = &y_blocks[8 * kbx + s];
            let d8 = f16_le(yb, 0);
            let dot = dot_i8_32(&w_i8, &yb[4..36]);
            let sum_y = sum_y_16(&yb[4..20]) + sum_y_16(&yb[20..36]);
            sumf_d = ieee_fma(d8, (dot * i32::from(sc)) as f32, sumf_d);
            sumf_m = ieee_fma(d8, (sum_y * i32::from(m)) as f32, sumf_m);
        }
        let term_min = ieee_mul(dmin, sumf_m);
        let block_val = ieee_fma(d, sumf_d, -term_min);
        acc = ieee_add(acc, block_val);
    }
    acc
}

fn dot_q2_k(row: &[u8], y_blocks: &[[u8; Q8_1_BLOCK_BYTES]]) -> f32 {
    const Q2_K_BYTES: usize = 84;
    let w_blocks = row.as_chunks::<Q2_K_BYTES>().0;
    let mut acc = 0.0_f32;
    for (kbx, wb) in w_blocks.iter().enumerate() {
        let scales = &wb[0..16];
        let d = f16_le(wb, 80);
        let dmin = f16_le(wb, 82);
        let mut sumf_d = 0.0_f32;
        let mut sumf_m = 0.0_f32;
        for s in 0..8 {
            let half_128 = s / 4;
            let j = s % 4;
            let shift = 2 * j;
            let qs_half = &wb[16 + 32 * half_128..16 + 32 * (half_128 + 1)];
            let sc_byte0 = scales[2 * s];
            let sc_byte1 = scales[2 * s + 1];
            let sc0 = sc_byte0 & 0x0f;
            let m0 = i32::from(sc_byte0 >> 4);
            let sc1 = sc_byte1 & 0x0f;
            let m1 = i32::from(sc_byte1 >> 4);
            let mut w_i8 = [0i8; 32];
            for pos in 0..16 {
                let wq = (qs_half[pos] >> shift) & 0x03;
                w_i8[pos] = (wq * sc0) as i8;
            }
            for pos in 16..32 {
                let wq = (qs_half[pos] >> shift) & 0x03;
                w_i8[pos] = (wq * sc1) as i8;
            }
            let yb = &y_blocks[8 * kbx + s];
            let d8 = f16_le(yb, 0);
            let dot_scaled = dot_i8_32(&w_i8, &yb[4..36]);
            let sum_m = m0 * sum_y_16(&yb[4..20]) + m1 * sum_y_16(&yb[20..36]);
            sumf_d = ieee_fma(d8, dot_scaled as f32, sumf_d);
            sumf_m = ieee_fma(d8, sum_m as f32, sumf_m);
        }
        let term_min = ieee_mul(dmin, sumf_m);
        let block_val = ieee_fma(d, sumf_d, -term_min);
        acc = ieee_add(acc, block_val);
    }
    acc
}

fn dot_q3_k(row: &[u8], y_blocks: &[[u8; Q8_1_BLOCK_BYTES]]) -> f32 {
    const Q3_K_BYTES: usize = 110;
    let w_blocks = row.as_chunks::<Q3_K_BYTES>().0;
    let mut acc = 0.0_f32;
    for (kbx, wb) in w_blocks.iter().enumerate() {
        let hm = &wb[0..32];
        let scales = unpack_q3_k_scales(&wb[96..108]);
        let d = f16_le(wb, 108);
        let mut sumf = 0.0_f32;
        for s in 0..8 {
            let half_128 = s / 4;
            let j = s % 4;
            let shift = 2 * j;
            let qs_half = &wb[32 + 32 * half_128..32 + 32 * (half_128 + 1)];
            let mut w_i8 = [0i8; 32];
            for pos in 0..32 {
                let low = ((qs_half[pos] >> shift) & 0x03) as i8;
                let hsub = if ((hm[pos] >> s) & 0x01) != 0 { 0 } else { 4 };
                w_i8[pos] = low - hsub;
            }
            let yb = &y_blocks[8 * kbx + s];
            let d8 = f16_le(yb, 0);
            let dot_lo = dot_i8_16(&w_i8[0..16], &yb[4..20]);
            let dot_hi = dot_i8_16(&w_i8[16..32], &yb[20..36]);
            let sc0 = i32::from(scales[2 * s]) - 32;
            let sc1 = i32::from(scales[2 * s + 1]) - 32;
            let isum = dot_lo * sc0 + dot_hi * sc1;
            sumf = ieee_fma(d8, isum as f32, sumf);
        }
        acc = ieee_fma(d, sumf, acc);
    }
    acc
}

fn dot_q6_k(row: &[u8], y_blocks: &[[u8; Q8_1_BLOCK_BYTES]]) -> f32 {
    const Q6_K_BYTES: usize = 210;
    let w_blocks = row.as_chunks::<Q6_K_BYTES>().0;
    let mut acc = 0.0_f32;
    for (kbx, wb) in w_blocks.iter().enumerate() {
        let ql = &wb[0..128];
        let qh = &wb[128..192];
        let scales = &wb[192..208];
        let d = f16_le(wb, 208);
        let mut sumf = 0.0_f32;
        for s in 0..8 {
            let half_128 = s / 4;
            let i = (s % 4) / 2;
            let q_pair = s % 2;
            let ql_shift = 4 * i;
            let qh_shift = 2 * (s % 4);
            let mut w_i8 = [0i8; 32];
            for pos in 0..32 {
                let low = (ql[64 * half_128 + 32 * q_pair + pos] >> ql_shift) & 0x0f;
                let high = (qh[32 * half_128 + pos] >> qh_shift) & 0x03;
                w_i8[pos] = ((low | (high << 4)) as i8).wrapping_sub(32);
            }
            let yb = &y_blocks[8 * kbx + s];
            let d8 = f16_le(yb, 0);
            let dot_lo = dot_i8_16(&w_i8[0..16], &yb[4..20]);
            let dot_hi = dot_i8_16(&w_i8[16..32], &yb[20..36]);
            let sc0 = i32::from(scales[2 * s] as i8);
            let sc1 = i32::from(scales[2 * s + 1] as i8);
            let isum = dot_lo * sc0 + dot_hi * sc1;
            sumf = ieee_fma(d8, isum as f32, sumf);
        }
        acc = ieee_fma(d, sumf, acc);
    }
    acc
}

fn dot_iq2_xs(row: &[u8], y_blocks: &[[u8; Q8_1_BLOCK_BYTES]]) -> f32 {
    const IQ2_XS_BYTES: usize = 74;
    let w_blocks = row.as_chunks::<IQ2_XS_BYTES>().0;
    let mut acc = 0.0_f32;
    for (kbx, wb) in w_blocks.iter().enumerate() {
        let d = f16_le(wb, 0);
        for s in 0..8 {
            let codes = &wb[2 + 8 * s..2 + 8 * (s + 1)];
            let sc_byte = wb[66 + s];
            let mut w_i8 = [0i8; 32];
            for l in 0..4 {
                let code = u16::from_le_bytes([codes[2 * l], codes[2 * l + 1]]);
                let grid = IQ2XS_GRID[usize::from(code & 511)].to_le_bytes();
                let signs = iq_signs_parity((code >> 9) as u8);
                for j in 0..8 {
                    let g = grid[j] as i8;
                    w_i8[8 * l + j] = if (signs & (1u8 << j)) != 0 { -g } else { g };
                }
            }
            let yb = &y_blocks[8 * kbx + s];
            let d8 = f16_le(yb, 0);
            let dot_lo = dot_i8_16(&w_i8[0..16], &yb[4..20]);
            let dot_hi = dot_i8_16(&w_i8[16..32], &yb[20..36]);
            let ls0 = 2 * i32::from(sc_byte & 0x0f) + 1;
            let ls1 = 2 * i32::from(sc_byte >> 4) + 1;
            let isum = ls0 * dot_lo + ls1 * dot_hi;
            let scale = ieee_mul(ieee_mul(d, d8), 0.125_f32);
            acc = ieee_fma(scale, isum as f32, acc);
        }
    }
    acc
}

fn dot_iq3_xxs(row: &[u8], y_blocks: &[[u8; Q8_1_BLOCK_BYTES]]) -> f32 {
    const IQ3_XXS_BYTES: usize = 98;
    let w_blocks = row.as_chunks::<IQ3_XXS_BYTES>().0;
    let mut acc = 0.0_f32;
    for (kbx, wb) in w_blocks.iter().enumerate() {
        let d = f16_le(wb, 0);
        for s in 0..8 {
            let qs = &wb[2 + 8 * s..2 + 8 * (s + 1)];
            let ss_off = 66 + 4 * s;
            let aux32 =
                u32::from_le_bytes([wb[ss_off], wb[ss_off + 1], wb[ss_off + 2], wb[ss_off + 3]]);
            let mut w_i8 = [0i8; 32];
            for l in 0..4 {
                let signs = iq_signs_parity(((aux32 >> (7 * l)) & 127) as u8);
                let grid1 = IQ3XXS_GRID[usize::from(qs[2 * l])].to_le_bytes();
                let grid2 = IQ3XXS_GRID[usize::from(qs[2 * l + 1])].to_le_bytes();
                for j in 0..4 {
                    let g1 = grid1[j] as i8;
                    let g2 = grid2[j] as i8;
                    w_i8[8 * l + j] = if (signs & (1u8 << j)) != 0 { -g1 } else { g1 };
                    w_i8[8 * l + 4 + j] = if (signs & (1u8 << (j + 4))) != 0 {
                        -g2
                    } else {
                        g2
                    };
                }
            }
            let yb = &y_blocks[8 * kbx + s];
            let d8 = f16_le(yb, 0);
            let dot = dot_i8_32(&w_i8, &yb[4..36]);
            let ls = 2 * ((aux32 >> 28) as i32) + 1;
            let isum = ls * dot;
            let scale = ieee_mul(ieee_mul(d, d8), 0.25_f32);
            acc = ieee_fma(scale, isum as f32, acc);
        }
    }
    acc
}

fn dot_iq4_xs(row: &[u8], y_blocks: &[[u8; Q8_1_BLOCK_BYTES]]) -> f32 {
    let w_blocks = row.as_chunks::<IQ4_XS_BLOCK_BYTES>().0;
    let mut acc = 0.0_f32;
    for (kbx, raw) in w_blocks.iter().enumerate() {
        let block = Iq4XsBlock::from_array(raw);
        let d = block.d();
        for s in 0..8 {
            let mut w_i8 = [0i8; 32];
            for (pos, dst) in w_i8.iter_mut().enumerate() {
                *dst = block.weight_q4(s, pos);
            }
            let yb = &y_blocks[8 * kbx + s];
            let d8 = f16_le(yb, 0);
            let dot = dot_i8_32(&w_i8, &yb[4..36]);
            let isum = block.sub_block_scale(s) * dot;
            let scale = ieee_mul(d, d8);
            acc = ieee_fma(scale, isum as f32, acc);
        }
    }
    acc
}

fn dot_ieee_int8_tile_validated(
    weight: IeeeDotWeight,
    row: &[u8],
    y_blocks: &[[u8; Q8_1_BLOCK_BYTES]],
) -> f32 {
    match weight {
        IeeeDotWeight::Q8_0 => dot_q8_0(row, y_blocks),
        IeeeDotWeight::Q2K => dot_q2_k(row, y_blocks),
        IeeeDotWeight::Q3K => dot_q3_k(row, y_blocks),
        IeeeDotWeight::Q4K => dot_q4_k(row, y_blocks),
        IeeeDotWeight::Q5K => dot_q5_k(row, y_blocks),
        IeeeDotWeight::Q6K => dot_q6_k(row, y_blocks),
        IeeeDotWeight::Iq2Xs => dot_iq2_xs(row, y_blocks),
        IeeeDotWeight::Iq3Xxs => dot_iq3_xxs(row, y_blocks),
        IeeeDotWeight::Iq4Xs => dot_iq4_xs(row, y_blocks),
    }
}

/// Computes one [`ReferenceOrder::IeeeInt8Tile`] dot product between an encoded `weight` row and
/// a `block_q8_1`-encoded activation row.
pub fn vec_dot_ieee_int8_tile(
    weight: IeeeDotWeight,
    row: &[u8],
    q8_1_activation: &[u8],
) -> Result<f32, QuantError> {
    if q8_1_activation.is_empty() || !q8_1_activation.len().is_multiple_of(Q8_1_BLOCK_BYTES) {
        return Err(QuantError::InvalidActivationLength {
            expected: q8_1_activation
                .len()
                .max(1)
                .next_multiple_of(Q8_1_BLOCK_BYTES),
            actual: q8_1_activation.len(),
        });
    }
    let in_dim = (q8_1_activation.len() / Q8_1_BLOCK_BYTES) * QK8_1;
    let expected_row_bytes = weight.quant_type().row_bytes(in_dim)?;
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
    Ok(dot_ieee_int8_tile_validated(weight, row, y_blocks))
}

/// Prefill GEMM under [`ReferenceOrder::IeeeInt8Tile`] (`ieee-int8-tile@v1`) from pre-quantized
/// `Q8_1` activation columns (`n_cols * q8_1_row_bytes(in_dim)` bytes) and quantized weight
/// `matrix` (`out_dim * row_bytes` bytes) into column-major `out` (`[col * out_dim + row]`).
///
/// Handles arbitrary `out_dim >= 1` and `n_cols >= 1` with zero dependence on tile dimensions.
pub fn mat_mul_q8_1_ieee_int8_tile(
    weight: IeeeDotWeight,
    matrix: &[u8],
    q8_1_activations: &[u8],
    in_dim: usize,
    out_dim: usize,
    n_cols: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    if out_dim == 0 || n_cols == 0 {
        return Err(QuantError::InvalidActivationLength {
            expected: 1,
            actual: 0,
        });
    }
    let row_bytes = weight.quant_type().row_bytes(in_dim)?;
    let y_row_bytes = q8_1_row_bytes(in_dim)?;
    let expected_matrix = row_bytes
        .checked_mul(out_dim)
        .ok_or(QuantError::InvalidBlockLength {
            expected: usize::MAX,
            actual: matrix.len(),
        })?;
    if matrix.len() != expected_matrix {
        return Err(QuantError::InvalidBlockLength {
            expected: expected_matrix,
            actual: matrix.len(),
        });
    }
    let expected_y =
        y_row_bytes
            .checked_mul(n_cols)
            .ok_or(QuantError::InvalidActivationLength {
                expected: usize::MAX,
                actual: q8_1_activations.len(),
            })?;
    if q8_1_activations.len() != expected_y {
        return Err(QuantError::InvalidActivationLength {
            expected: expected_y,
            actual: q8_1_activations.len(),
        });
    }
    let expected_out = out_dim
        .checked_mul(n_cols)
        .ok_or(QuantError::InvalidBlockLength {
            expected: usize::MAX,
            actual: out.len(),
        })?;
    if out.len() != expected_out {
        return Err(QuantError::InvalidBlockLength {
            expected: expected_out,
            actual: out.len(),
        });
    }

    for col in 0..n_cols {
        let y_slice = &q8_1_activations[col * y_row_bytes..(col + 1) * y_row_bytes];
        let y_blocks = y_slice.as_chunks::<Q8_1_BLOCK_BYTES>().0;
        for yb in y_blocks {
            Q81Block::from_array(yb)?;
        }
        let out_col = &mut out[col * out_dim..(col + 1) * out_dim];
        for (dst, w_row) in out_col.iter_mut().zip(matrix.chunks_exact(row_bytes)) {
            *dst = dot_ieee_int8_tile_validated(weight, w_row, y_blocks);
        }
    }
    Ok(())
}

/// Quantizes `n_cols` `f32` activation columns (`[col * in_dim ..]`) via
/// [`quantize_q8_1_row`] and computes `[col * out_dim + row]` under
/// [`ReferenceOrder::IeeeInt8Tile`].
pub fn mat_mul_ieee_int8_tile(
    weight: IeeeDotWeight,
    matrix: &[u8],
    activations: &[f32],
    in_dim: usize,
    out_dim: usize,
    n_cols: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    if out_dim == 0 || n_cols == 0 {
        return Err(QuantError::InvalidActivationLength {
            expected: 1,
            actual: 0,
        });
    }
    let expected_acts = in_dim
        .checked_mul(n_cols)
        .ok_or(QuantError::InvalidActivationLength {
            expected: usize::MAX,
            actual: activations.len(),
        })?;
    if activations.len() != expected_acts {
        return Err(QuantError::InvalidActivationLength {
            expected: expected_acts,
            actual: activations.len(),
        });
    }
    let y_row_bytes = q8_1_row_bytes(in_dim)?;
    let total_y = y_row_bytes
        .checked_mul(n_cols)
        .ok_or(QuantError::InvalidActivationLength {
            expected: usize::MAX,
            actual: activations.len(),
        })?;
    let mut y_q8_1 = vec![0u8; total_y];
    for col in 0..n_cols {
        quantize_q8_1_row(
            &activations[col * in_dim..(col + 1) * in_dim],
            &mut y_q8_1[col * y_row_bytes..(col + 1) * y_row_bytes],
        )?;
    }
    mat_mul_q8_1_ieee_int8_tile(weight, matrix, &y_q8_1, in_dim, out_dim, n_cols, out)
}

/// Validated byte layout of an MoE expert weight region, serving both contiguous 3D expert arenas
/// (`[in_dim, out_dim, n_experts]`) and [`ExpertBank`] slot-mapped host regions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeWeightLayout {
    weight: IeeeDotWeight,
    in_dim: usize,
    out_dim: usize,
    row_bytes: usize,
    matrix_bytes: usize,
    slot_stride_bytes: usize,
    tensor_offset_bytes: usize,
    n_slots: usize,
}

impl MoeWeightLayout {
    /// Constructs a layout for a contiguous 3D expert tensor `[in_dim, out_dim, n_experts]`.
    pub fn contiguous_arena(
        weight: IeeeDotWeight,
        in_dim: usize,
        out_dim: usize,
        n_experts: usize,
    ) -> Result<Self, QuantError> {
        let row_bytes = weight.quant_type().row_bytes(in_dim)?;
        let matrix_bytes =
            row_bytes
                .checked_mul(out_dim)
                .ok_or(QuantError::InvalidBlockLength {
                    expected: usize::MAX,
                    actual: out_dim,
                })?;
        Self::bank_slots(weight, in_dim, out_dim, matrix_bytes, 0, n_experts)
    }

    /// Constructs a layout for an [`ExpertBank`] slot-mapped region where each slot spans
    /// `slot_stride_bytes` and this projection matrix begins at `tensor_offset_bytes` within each
    /// slot record.
    pub fn bank_slots(
        weight: IeeeDotWeight,
        in_dim: usize,
        out_dim: usize,
        slot_stride_bytes: usize,
        tensor_offset_bytes: usize,
        n_slots: usize,
    ) -> Result<Self, QuantError> {
        if out_dim == 0 || n_slots == 0 {
            return Err(QuantError::InvalidActivationLength {
                expected: 1,
                actual: 0,
            });
        }
        let row_bytes = weight.quant_type().row_bytes(in_dim)?;
        let matrix_bytes =
            row_bytes
                .checked_mul(out_dim)
                .ok_or(QuantError::InvalidBlockLength {
                    expected: usize::MAX,
                    actual: out_dim,
                })?;
        let end_in_slot = tensor_offset_bytes.checked_add(matrix_bytes).ok_or(
            QuantError::InvalidBlockLength {
                expected: usize::MAX,
                actual: tensor_offset_bytes,
            },
        )?;
        if end_in_slot > slot_stride_bytes {
            return Err(QuantError::InvalidBlockLength {
                expected: end_in_slot,
                actual: slot_stride_bytes,
            });
        }
        slot_stride_bytes
            .checked_mul(n_slots)
            .ok_or(QuantError::InvalidBlockLength {
                expected: usize::MAX,
                actual: n_slots,
            })?;
        Ok(Self {
            weight,
            in_dim,
            out_dim,
            row_bytes,
            matrix_bytes,
            slot_stride_bytes,
            tensor_offset_bytes,
            n_slots,
        })
    }

    #[must_use]
    pub const fn weight(self) -> IeeeDotWeight {
        self.weight
    }

    #[must_use]
    pub const fn in_dim(self) -> usize {
        self.in_dim
    }

    #[must_use]
    pub const fn out_dim(self) -> usize {
        self.out_dim
    }

    #[must_use]
    pub const fn row_bytes(self) -> usize {
        self.row_bytes
    }

    #[must_use]
    pub const fn matrix_bytes(self) -> usize {
        self.matrix_bytes
    }

    #[must_use]
    pub const fn slot_stride_bytes(self) -> usize {
        self.slot_stride_bytes
    }

    #[must_use]
    pub const fn tensor_offset_bytes(self) -> usize {
        self.tensor_offset_bytes
    }

    #[must_use]
    pub const fn n_slots(self) -> usize {
        self.n_slots
    }

    /// Minimum total byte length required in the weight backing slice to index `0..n_slots`.
    #[must_use]
    pub const fn required_bytes(self) -> usize {
        self.slot_stride_bytes * self.n_slots
    }
}

/// How input activation rows map onto routed `(col, slot)` pairs in MoE GEMV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeActivationMode {
    /// All `top_k` routed slots for token `col` read the same input activation row `col`
    /// (`gate` / `up` projections).
    SharedPerColumn,
    /// Each routed `(col, slot)` pair reads its own activation row `col * top_k + slot`
    /// (`down` projection after per-expert SwiGLU).
    PerRoutedSlot,
}

impl MoeActivationMode {
    /// Integer ABI flag passed to `fwe_glm_moe_gemv_*` device kernels (`0` = shared per column,
    /// `1` = per routed slot).
    #[must_use]
    pub const fn device_flag(self) -> u32 {
        match self {
            Self::SharedPerColumn => 0,
            Self::PerRoutedSlot => 1,
        }
    }
}

/// Error returned when resolving routed expert IDs into resident [`ExpertBank`] slot indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MoeSlotMapError {
    /// Underlying [`ExpertBank`] validation error (unknown layer or expert ID out of range).
    Bank(BankError),
    /// Output slot-map slice length did not match `routed_experts.len()`.
    LengthMismatch { expected: usize, actual: usize },
    /// A routed expert has not landed in any bank slot yet.
    ExpertNotResident { layer: u32, expert: u32 },
}

impl From<BankError> for MoeSlotMapError {
    fn from(err: BankError) -> Self {
        Self::Bank(err)
    }
}

impl fmt::Display for MoeSlotMapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bank(e) => write!(f, "{e}"),
            Self::LengthMismatch { expected, actual } => {
                write!(
                    f,
                    "MoE slot map length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::ExpertNotResident { layer, expert } => {
                write!(
                    f,
                    "MoE layer {layer} expert {expert} is not resident in the expert bank"
                )
            }
        }
    }
}

impl core::error::Error for MoeSlotMapError {}

/// Resolves `[n_cols * top_k]` routed expert IDs for `layer` into their landed [`ExpertBank`]
/// slot indices so `fwe_glm_moe_gemv_*` and [`moe_gemv_q8_1_ieee_lane32`] can index the
/// registered host bank region directly.
pub fn resolve_moe_bank_slots(
    bank: &ExpertBank,
    layer: u32,
    routed_experts: &[u32],
    out_slot_indices: &mut [u32],
) -> Result<(), MoeSlotMapError> {
    if out_slot_indices.len() != routed_experts.len() {
        return Err(MoeSlotMapError::LengthMismatch {
            expected: routed_experts.len(),
            actual: out_slot_indices.len(),
        });
    }
    for (dst, &expert) in out_slot_indices.iter_mut().zip(routed_experts.iter()) {
        let Some(slot) = bank.resident_slot(layer, expert)? else {
            return Err(MoeSlotMapError::ExpertNotResident { layer, expert });
        };
        *dst = slot;
    }
    Ok(())
}

/// Batch-invariant one-warp MoE GEMV under [`ReferenceOrder::IeeeLane32`] over pre-quantized
/// `Q8_1` activations.
///
/// For each routed pair `pair = col * top_k + slot` (`0..n_cols * top_k`):
/// - Looks up `slot_idx = slot_indices[pair]` (expert ID in a contiguous 3D arena, or bank slot
///   index in an [`ExpertBank`] region).
/// - Reads rows from `weights[slot_idx * slot_stride_bytes + tensor_offset_bytes ..]`.
/// - Uses activation row `col` ([`MoeActivationMode::SharedPerColumn`]) or `pair`
///   ([`MoeActivationMode::PerRoutedSlot`]).
/// - Computes each output element via [`vec_dot_ieee_lane32`] into
///   `out[pair * out_dim + row]`.
#[allow(clippy::too_many_arguments)]
pub fn moe_gemv_q8_1_ieee_lane32(
    layout: MoeWeightLayout,
    weights: &[u8],
    slot_indices: &[u32],
    q8_1_activations: &[u8],
    n_cols: usize,
    top_k: usize,
    act_mode: MoeActivationMode,
    out: &mut [f32],
) -> Result<(), QuantError> {
    if n_cols == 0 || top_k == 0 {
        return Err(QuantError::InvalidActivationLength {
            expected: 1,
            actual: 0,
        });
    }
    let n_pairs = n_cols
        .checked_mul(top_k)
        .ok_or(QuantError::InvalidActivationLength {
            expected: usize::MAX,
            actual: n_cols,
        })?;
    if slot_indices.len() != n_pairs {
        return Err(QuantError::InvalidActivationLength {
            expected: n_pairs,
            actual: slot_indices.len(),
        });
    }
    if weights.len() < layout.required_bytes() {
        return Err(QuantError::InvalidBlockLength {
            expected: layout.required_bytes(),
            actual: weights.len(),
        });
    }
    let act_rows = match act_mode {
        MoeActivationMode::SharedPerColumn => n_cols,
        MoeActivationMode::PerRoutedSlot => n_pairs,
    };
    let y_row_bytes = q8_1_row_bytes(layout.in_dim)?;
    let expected_y =
        y_row_bytes
            .checked_mul(act_rows)
            .ok_or(QuantError::InvalidActivationLength {
                expected: usize::MAX,
                actual: q8_1_activations.len(),
            })?;
    if q8_1_activations.len() != expected_y {
        return Err(QuantError::InvalidActivationLength {
            expected: expected_y,
            actual: q8_1_activations.len(),
        });
    }
    let expected_out =
        n_pairs
            .checked_mul(layout.out_dim)
            .ok_or(QuantError::InvalidBlockLength {
                expected: usize::MAX,
                actual: out.len(),
            })?;
    if out.len() != expected_out {
        return Err(QuantError::InvalidBlockLength {
            expected: expected_out,
            actual: out.len(),
        });
    }

    for (pair, &slot_idx_u32) in slot_indices.iter().enumerate() {
        let slot_idx =
            usize::try_from(slot_idx_u32).map_err(|_| QuantError::InvalidBlockLength {
                expected: layout.n_slots,
                actual: usize::MAX,
            })?;
        if slot_idx >= layout.n_slots {
            return Err(QuantError::InvalidBlockLength {
                expected: layout.n_slots,
                actual: slot_idx + 1,
            });
        }
        let mat_start = slot_idx * layout.slot_stride_bytes + layout.tensor_offset_bytes;
        let mat_bytes = &weights[mat_start..mat_start + layout.matrix_bytes];
        let act_idx = match act_mode {
            MoeActivationMode::SharedPerColumn => pair / top_k,
            MoeActivationMode::PerRoutedSlot => pair,
        };
        let y_row = &q8_1_activations[act_idx * y_row_bytes..(act_idx + 1) * y_row_bytes];
        let out_pair = &mut out[pair * layout.out_dim..(pair + 1) * layout.out_dim];
        for (dst, w_row) in out_pair
            .iter_mut()
            .zip(mat_bytes.chunks_exact(layout.row_bytes))
        {
            *dst = vec_dot_ieee_lane32(layout.weight, w_row, y_row)?;
        }
    }
    Ok(())
}

/// Quantizes `activations` to `Q8_1` via [`quantize_q8_1_row`] and executes
/// [`moe_gemv_q8_1_ieee_lane32`].
#[allow(clippy::too_many_arguments)]
pub fn moe_gemv_ieee_lane32(
    layout: MoeWeightLayout,
    weights: &[u8],
    slot_indices: &[u32],
    activations: &[f32],
    n_cols: usize,
    top_k: usize,
    act_mode: MoeActivationMode,
    out: &mut [f32],
) -> Result<(), QuantError> {
    if n_cols == 0 || top_k == 0 {
        return Err(QuantError::InvalidActivationLength {
            expected: 1,
            actual: 0,
        });
    }
    let n_pairs = n_cols
        .checked_mul(top_k)
        .ok_or(QuantError::InvalidActivationLength {
            expected: usize::MAX,
            actual: n_cols,
        })?;
    let act_rows = match act_mode {
        MoeActivationMode::SharedPerColumn => n_cols,
        MoeActivationMode::PerRoutedSlot => n_pairs,
    };
    let expected_acts =
        layout
            .in_dim
            .checked_mul(act_rows)
            .ok_or(QuantError::InvalidActivationLength {
                expected: usize::MAX,
                actual: activations.len(),
            })?;
    if activations.len() != expected_acts {
        return Err(QuantError::InvalidActivationLength {
            expected: expected_acts,
            actual: activations.len(),
        });
    }
    let y_row_bytes = q8_1_row_bytes(layout.in_dim)?;
    let total_y_bytes =
        y_row_bytes
            .checked_mul(act_rows)
            .ok_or(QuantError::InvalidActivationLength {
                expected: usize::MAX,
                actual: activations.len(),
            })?;
    let mut y_q8_1 = vec![0u8; total_y_bytes];
    for r in 0..act_rows {
        quantize_q8_1_row(
            &activations[r * layout.in_dim..(r + 1) * layout.in_dim],
            &mut y_q8_1[r * y_row_bytes..(r + 1) * y_row_bytes],
        )?;
    }
    moe_gemv_q8_1_ieee_lane32(
        layout,
        weights,
        slot_indices,
        &y_q8_1,
        n_cols,
        top_k,
        act_mode,
        out,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expert_bank::{
        BankGeometry, BankGroupLayout, EvictionPolicy, ExpertBank, Routing, RoutingKind, Selection,
    };
    use crate::ggml_quant::dequantize_row;
    use crate::quant::f32_to_f16;
    use crate::splitmix64::SplitMix64;

    fn pick_scale_f16(rng: &mut SplitMix64, idx: usize) -> u16 {
        let r = (rng.next_u64() >> 32) as u32;
        let sign = if (r & 1) != 0 { 0x8000u16 } else { 0u16 };
        if idx.is_multiple_of(13) {
            let frac = 1u16 + (((r >> 1) % 1023) as u16);
            return sign | frac;
        }
        let exp = 9u16 + (((r >> 1) % 6) as u16);
        let frac = ((r >> 8) & 0x03ff) as u16;
        sign | (exp << 10) | frac
    }

    fn make_synthetic_weights(
        weight: IeeeDotWeight,
        out_dim: usize,
        in_dim: usize,
        seed: u64,
    ) -> Result<Vec<u8>, QuantError> {
        let qtype = weight.quant_type();
        let row_bytes = qtype.row_bytes(in_dim)?;
        let bb = qtype.block_bytes();
        let mut buf = vec![0u8; row_bytes * out_dim];
        let mut rng = SplitMix64::new(seed);
        for (blk_idx, blk) in buf.chunks_exact_mut(bb).enumerate() {
            for b in blk.iter_mut() {
                *b = (rng.next_u64() & 0xff) as u8;
            }
            let d = pick_scale_f16(&mut rng, blk_idx);
            let dmin = pick_scale_f16(&mut rng, blk_idx + 5);
            match weight {
                IeeeDotWeight::Q8_0
                | IeeeDotWeight::Iq2Xs
                | IeeeDotWeight::Iq3Xxs
                | IeeeDotWeight::Iq4Xs => {
                    blk[0..2].copy_from_slice(&d.to_le_bytes());
                }
                IeeeDotWeight::Q2K => {
                    blk[80..82].copy_from_slice(&(d & 0x7fff).to_le_bytes());
                    blk[82..84].copy_from_slice(&(dmin & 0x7fff).to_le_bytes());
                }
                IeeeDotWeight::Q3K => {
                    blk[108..110].copy_from_slice(&d.to_le_bytes());
                }
                IeeeDotWeight::Q4K | IeeeDotWeight::Q5K => {
                    blk[0..2].copy_from_slice(&(d & 0x7fff).to_le_bytes());
                    blk[2..4].copy_from_slice(&(dmin & 0x7fff).to_le_bytes());
                }
                IeeeDotWeight::Q6K => {
                    blk[208..210].copy_from_slice(&d.to_le_bytes());
                }
            }
        }
        Ok(buf)
    }

    fn make_synthetic_acts(n_cols: usize, in_dim: usize, seed: u64) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        let mut acts = vec![0.0_f32; n_cols * in_dim];
        for (i, slot) in acts.iter_mut().enumerate() {
            let v = ((rng.next_u64() & 0xffff) as i32 - 32768) as f32 * (1.0 / 16384.0);
            *slot = if i.is_multiple_of(97) { v * 8.0 } else { v };
        }
        acts
    }

    #[test]
    fn ieee_int8_tile_matches_f64_dequant_within_quantization_tolerance_all_9_formats()
    -> Result<(), QuantError> {
        let in_dim = 512;
        let out_dim = 19;
        let n_cols = 9;
        let acts = make_synthetic_acts(n_cols, in_dim, 0x1122_3344_5566_7788);
        let y_row_bytes = q8_1_row_bytes(in_dim)?;
        let mut y_q8_1 = vec![0u8; n_cols * y_row_bytes];
        for c in 0..n_cols {
            quantize_q8_1_row(
                &acts[c * in_dim..(c + 1) * in_dim],
                &mut y_q8_1[c * y_row_bytes..(c + 1) * y_row_bytes],
            )?;
        }

        for (wi, &weight) in IeeeDotWeight::ALL.iter().enumerate() {
            let w_bytes = make_synthetic_weights(weight, out_dim, in_dim, 0xCAFE_0000 + wi as u64)?;
            let mut got = vec![0.0_f32; n_cols * out_dim];
            mat_mul_q8_1_ieee_int8_tile(
                weight, &w_bytes, &y_q8_1, in_dim, out_dim, n_cols, &mut got,
            )?;

            // Compare each element against f64 dot of dequantized weight row against exact Q8_1
            // dequantized activation (`d8 * qs[i]`). They must agree to within f32 rounding!
            let row_bytes = weight.quant_type().row_bytes(in_dim)?;
            let mut w_f32 = vec![0.0_f32; in_dim];
            for col in 0..n_cols {
                let yb_slice = &y_q8_1[col * y_row_bytes..(col + 1) * y_row_bytes];
                let mut x_dq = vec![0.0_f64; in_dim];
                for (b, chunk) in yb_slice
                    .as_chunks::<Q8_1_BLOCK_BYTES>()
                    .0
                    .iter()
                    .enumerate()
                {
                    let blk = Q81Block::from_array(chunk)?;
                    let d8 = f64::from(blk.d());
                    for i in 0..QK8_1 {
                        x_dq[b * QK8_1 + i] = d8 * f64::from(blk.qs()[i]);
                    }
                }
                for row in 0..out_dim {
                    dequantize_row(
                        weight.quant_type(),
                        &w_bytes[row * row_bytes..(row + 1) * row_bytes],
                        &mut w_f32,
                    )?;
                    let mut ref_f64 = 0.0_f64;
                    let mut norm_f64 = 0.0_f64;
                    for i in 0..in_dim {
                        let prod = f64::from(w_f32[i]) * x_dq[i];
                        ref_f64 += prod;
                        norm_f64 += prod.abs();
                    }
                    let g = got[col * out_dim + row];
                    assert!(g.is_finite(), "{weight:?} produced non-finite output");
                    let err = (f64::from(g) - ref_f64).abs();
                    let tol = 1e-4_f64 * norm_f64.max(1.0);
                    assert!(
                        err <= tol,
                        "{weight:?} col={col} row={row}: got={g} ref_f64={ref_f64} err={err} tol={tol}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn ieee_int8_tile_is_column_count_invariant() -> Result<(), QuantError> {
        let in_dim = 256;
        let out_dim = 17;
        let acts = make_synthetic_acts(5, in_dim, 0xDEAD_BEEF_1234_5678);
        for (wi, &weight) in IeeeDotWeight::ALL.iter().enumerate() {
            let w_bytes = make_synthetic_weights(weight, out_dim, in_dim, 0x5555_0000 + wi as u64)?;
            let mut out_batch = vec![0.0_f32; 5 * out_dim];
            mat_mul_ieee_int8_tile(weight, &w_bytes, &acts, in_dim, out_dim, 5, &mut out_batch)?;

            for col in 0..5 {
                let mut out_single = vec![0.0_f32; out_dim];
                mat_mul_ieee_int8_tile(
                    weight,
                    &w_bytes,
                    &acts[col * in_dim..(col + 1) * in_dim],
                    in_dim,
                    out_dim,
                    1,
                    &mut out_single,
                )?;
                for row in 0..out_dim {
                    assert_eq!(
                        out_batch[col * out_dim + row].to_bits(),
                        out_single[row].to_bits(),
                        "{weight:?} column invariance failed at col={col} row={row}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn moe_gemv_is_batch_and_bank_slot_invariant() -> Result<(), Box<dyn core::error::Error>> {
        let in_dim = 256;
        let out_dim = 19;
        let n_experts = 6;
        let top_k = 2;
        let n_cols = 3;

        for (wi, &weight) in IeeeDotWeight::ALL.iter().enumerate() {
            let arena_layout =
                MoeWeightLayout::contiguous_arena(weight, in_dim, out_dim, n_experts)?;
            let arena_bytes = make_synthetic_weights(
                weight,
                out_dim * n_experts,
                in_dim,
                0x9999_0000 + wi as u64,
            )?;
            let acts = make_synthetic_acts(n_cols, in_dim, 0xAAAA_BBBB + wi as u64);
            let routed_experts: [u32; 6] = [4, 1, 2, 4, 0, 5];

            let mut out_arena = vec![0.0_f32; n_cols * top_k * out_dim];
            moe_gemv_ieee_lane32(
                arena_layout,
                &arena_bytes,
                &routed_experts,
                &acts,
                n_cols,
                top_k,
                MoeActivationMode::SharedPerColumn,
                &mut out_arena,
            )?;

            // Build a padded ExpertBank region (slot_stride = matrix_bytes rounded up to 4096,
            // with non-zero tensor_offset_bytes = 512 to model an `up` or `down` slice inside a
            // packed expert record) and land the routed experts into permuted bank slots.
            let tensor_offset = 512usize;
            let payload_bytes = (tensor_offset + arena_layout.matrix_bytes()) as u64;
            let record_bytes = payload_bytes.next_multiple_of(4096);
            let routing = Routing::new(1, n_experts as u32, top_k as u32)?;
            let geom = BankGeometry::plan(
                record_bytes * 16,
                4096,
                routing,
                vec![BankGroupLayout::new(vec![0], payload_bytes, record_bytes)?],
            )?;
            let group = &geom.groups()[0];
            assert!(group.n_slots() >= n_experts as u32);
            let mut bank = ExpertBank::new(&geom, EvictionPolicy::Lru { second_chance: 0 });
            let Selection::Planned(plan) = bank.select(0, RoutingKind::Applied, &routed_experts)?
            else {
                return Err("expected cached bank plan".into());
            };
            let fills: Vec<_> = plan.fills.to_vec();

            let bank_layout = MoeWeightLayout::bank_slots(
                weight,
                in_dim,
                out_dim,
                group.slot_stride() as usize,
                tensor_offset,
                group.n_slots() as usize,
            )?;
            let mut bank_region = vec![0x5Au8; bank_layout.required_bytes()];
            for fill in &fills {
                let src_off = (fill.expert as usize) * arena_layout.matrix_bytes();
                let dst_off =
                    (fill.slot as usize) * bank_layout.slot_stride_bytes() + tensor_offset;
                bank_region[dst_off..dst_off + arena_layout.matrix_bytes()]
                    .copy_from_slice(&arena_bytes[src_off..src_off + arena_layout.matrix_bytes()]);
                bank.land(0, fill)?;
            }

            let mut slot_indices = [0u32; 6];
            resolve_moe_bank_slots(&bank, 0, &routed_experts, &mut slot_indices)?;

            let mut out_bank = vec![0.0_f32; n_cols * top_k * out_dim];
            moe_gemv_ieee_lane32(
                bank_layout,
                &bank_region,
                &slot_indices,
                &acts,
                n_cols,
                top_k,
                MoeActivationMode::SharedPerColumn,
                &mut out_bank,
            )?;
            for (i, (&a, &b)) in out_arena.iter().zip(out_bank.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{weight:?} bank-slot output diverged from contiguous arena at {i}"
                );
            }

            // Verify single-column single-slot batch invariance against the batched run.
            for col in 0..n_cols {
                for s in 0..top_k {
                    let pair = col * top_k + s;
                    let mut single_out = vec![0.0_f32; out_dim];
                    moe_gemv_ieee_lane32(
                        bank_layout,
                        &bank_region,
                        &[slot_indices[pair]],
                        &acts[col * in_dim..(col + 1) * in_dim],
                        1,
                        1,
                        MoeActivationMode::SharedPerColumn,
                        &mut single_out,
                    )?;
                    for row in 0..out_dim {
                        assert_eq!(
                            out_bank[pair * out_dim + row].to_bits(),
                            single_out[row].to_bits(),
                            "{weight:?} batch invariance violated at pair={pair} row={row}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn ieee_int8_tile_preserves_subnormal_f16_scales() -> Result<(), QuantError> {
        // Subnormal f16 scale `0x0001` (`2^-24`) times `Q8_1` scale `1.0` and `dot = 32` yields
        // exact `2^-19` (`0x3600_0000`) — would vanish if flushed to zero.
        let mut w_row = [0u8; Q8_0_BLOCK_BYTES];
        w_row[0..2].copy_from_slice(&0x0001u16.to_le_bytes());
        for b in &mut w_row[2..34] {
            *b = 1u8;
        }
        let mut y_blk = [0u8; Q8_1_BLOCK_BYTES];
        y_blk[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        for b in &mut y_blk[4..36] {
            *b = 1u8;
        }
        let got = vec_dot_ieee_int8_tile(IeeeDotWeight::Q8_0, &w_row, &y_blk)?;
        assert_eq!(got.to_bits(), (32.0_f32 * f16_to_f32(0x0001)).to_bits());
        assert_ne!(got, 0.0);
        Ok(())
    }
}
