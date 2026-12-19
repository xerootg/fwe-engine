//! Gate fixtures for `fwe_core::ieee_lane32` (`ReferenceOrder::IeeeLane32`, `ieee-lane32@v1`).
//!
//! Verifies:
//! 1. Order declaration (`ieee-lane32@v1` in fixture header) and cross-order comparison refusal.
//! 2. Shared dequantized rows and shared ggml activation bytes equal `data/ggml_dots.txt` bit-for-bit
//!    for every quantized tensor (`Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XS`, `IQ3_XXS`,
//!    `IQ4_XS` — all 774 tensors) of `tiny_glm5_gguf()`, and dumped `ffn_norm` activations read
//!    through [`common::Dumps`] execute deterministically under `IeeeLane32`.
//! 3. Committed `ieee-lane32@v1` digests for `Q8_1` activation bytes (normal, half-integer + `f16`
//!    `ds.x`/`ds.y` ties across `[1.0, 2.0)`, and binary32/binary16 subnormal probes), row dots
//!    across `K = 1..=8`, one `4096`-column long row per type, tie row dots, subnormal row dots,
//!    all 774 tensors in `tiny_glm5_gguf()`, and source-defined `ieee_rcp_f32` / `ieee_exp_f32`
//!    power-of-two, table/range-reduction boundary, and subnormal probe streams.
//! 4. Failing negative controls per type (16-lane wraparound tree with identical per-block FMA
//!    contraction, round-half-away tie rounding, and FTZ subnormal flush) plus failing negative
//!    controls on `ieee_rcp_f32` and `ieee_exp_f32`.

mod common;

use std::collections::BTreeMap;
use std::error::Error;

use common::{Dumps, bits};
use fwe_core::digest::fork_fnv1a64_bytes;
use fwe_core::ggml_dot::{ActivationFormat, DotWeight, quantize_activation_row};
use fwe_core::ggml_quant::{IQ2XS_GRID, IQ3XXS_GRID, QuantType, dequantize_row, get_scale_min_k4};
use fwe_core::ieee_lane32::{
    IEEE_LANE32_LANES, IeeeDotWeight, Q8_1_BLOCK_BYTES, Q81Block, QK8_1, REFERENCE_ORDER,
    butterfly_reduce_add_32, butterfly_reduce_max_32, div_127_ieee_seq, ieee_add, ieee_exp_f32,
    ieee_fma, ieee_mul, ieee_rcp_f32, ieee_round_ties_even_i8, ieee_sub, mat_vec_cols_ieee_lane32,
    mat_vec_ieee_lane32, q8_1_row_bytes, quantize_q8_1_block, quantize_q8_1_row,
    vec_dot_ieee_lane32,
};
use fwe_core::quant::{IQ4_XS_BLOCK_BYTES, Iq4XsBlock, Q8_0_BLOCK_BYTES, f16_to_f32, f32_to_f16};
use fwe_core::reference_order::{
    CUDA_MMVQ_FOURWARP_ORDER_ID, GGML_CPU_NEON_ORDER_ID, OrderMismatchError, ReferenceOrder,
};
use fwe_core::tensor::MAX_DECODE_COLUMNS;
use fwe_formats::gguf::{GgmlType, GgufFile};
use fwe_glm5_fixture::{fnv1a64, tiny_glm5_gguf};

type TestResult = Result<(), Box<dyn Error>>;

const GGML_DOT_GOLDS: &str = include_str!("../data/ggml_dots.txt");
const IEEE_LANE32_FIXTURE: &str = include_str!("../../core/fixtures/ieee_lane32_v1.txt");

const MATRIX_ROWS: usize = 8;
const MATRIX_COLS: usize = 2048;
const LONG_ROW_COLS: usize = 4096;

/// `quantdump.cpp`'s deterministic column activation in `[-1, 1)`.
fn shared_activation(c: u32) -> f32 {
    let mut h = c.wrapping_mul(0x9E37_79B1);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    ((h >> 8) as i32 - 0x0080_0000) as f32 / 8_388_608.0
}

/// `quantdump.cpp`'s shared tie activation for `ggml_dots.txt`.
fn shared_ggml_tie_activation(c: u32) -> f32 {
    let max = 0.3_f32;
    let s = -127.0_f32 / max;
    if c.is_multiple_of(256) {
        max
    } else if c % 256 == 255 {
        -max
    } else {
        ((c % 200) as f32 - 99.5) / s
    }
}

/// Even-parity 8th sign bit matching `ggml`'s `ksigns_iq2xs`.
const fn iq_signs_even_parity(idx7: u8) -> u8 {
    let v = idx7 & 0x7f;
    v | (((v.count_ones() & 1) as u8) << 7)
}

/// `Q8_1` tie activation exercising exact half-integer `qs` ties (`b_idx % 3 == 0`) and exact
/// binary16 halfway ties (`bits & 0x1fff == 0x1000`, even and odd `f16` ULPs) on both `ds.x`
/// (`[1.0, 1.5)` and `[1.5, 2.0)`) and `ds.y`.
fn ieee_q8_1_tie_activation(cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; cols];
    for (b_idx, chunk) in out.as_chunks_mut::<QK8_1>().0.iter_mut().enumerate() {
        let group = b_idx / 3;
        match b_idx % 3 {
            0 => {
                let d = 2.0_f32.powi(-8 + (group % 5) as i32);
                let amax = 127.0_f32 * d;
                chunk[0] = amax;
                for (l, dst) in chunk.iter_mut().enumerate().skip(1) {
                    let k = ((l * 7 + group * 3) % 127) as f32 + 0.5_f32;
                    let signed_k = if (l + group).is_multiple_of(2) { k } else { -k };
                    *dst = signed_k * d;
                }
            }
            rem => {
                let parity = group & 1;
                let base_m = ((group * 29) & 0x1fe) | parity;
                let m10_d = if rem == 1 { base_m } else { 0x200 | base_m };
                let d_tie = f32::from_bits((120u32 << 23) | ((m10_d as u32) << 13) | 0x1000);
                let amax = 127.0_f32 * d_tie;

                chunk[0] = amax;
                chunk[16] = -amax;
                for l in 1..15 {
                    let q = (((l * 9 + b_idx * 5) % 125) + 1) as f32;
                    let v = q * d_tie;
                    chunk[l] = v;
                    chunk[l + 16] = -v;
                }
                let m10_s = (((b_idx * 37) & 0x3fe) | ((group + 1) & 1)) as u32;
                let sign_s = if b_idx.is_multiple_of(2) {
                    0u32
                } else {
                    0x8000_0000
                };
                chunk[15] = f32::from_bits(sign_s | (124u32 << 23) | (m10_s << 13) | 0x1000);
                chunk[31] = 0.0_f32;
            }
        }
    }
    out
}

/// Subnormal probe activations:
/// 1. `sub_finite_rcp`: `d = 2^-127` binary32 subnormal with finite `1/d = 2^127` and non-saturated `qs`.
/// 2. `sub_prescaled`: `amax = 2^-126` (`d = 2^-126 / 127` deep binary32 subnormal exercising the
///    `2^24` pre-scale) with non-saturated proportional `qs`.
/// 3. `f16_sub_row`: `cols`-wide binary16 subnormal-scale activation (`d_f16 = 0x0001`).
fn ieee_subnormal_probe_activations(cols: usize) -> ([f32; QK8_1], [f32; QK8_1], Vec<f32>) {
    let mut sub_finite_rcp = [0.0_f32; QK8_1];
    let d_sub = f32::from_bits(0x0040_0000);
    sub_finite_rcp[0] = 127.0_f32 * d_sub;
    for (i, dst) in sub_finite_rcp.iter_mut().enumerate().skip(1) {
        let mag = (((i * 11) % 63) + 1) as f32 * 0.5_f32 * d_sub;
        *dst = if i.is_multiple_of(2) { mag } else { -mag };
    }

    let mut sub_prescaled = [0.0_f32; QK8_1];
    let min_norm = f32::from_bits(0x0080_0000);
    sub_prescaled[0] = min_norm;
    for (i, dst) in sub_prescaled.iter_mut().enumerate().skip(1) {
        let step = ((i * 7) % 120 + 1) as u32;
        let sub_val = (step as f32 / 127.0_f32) * min_norm;
        *dst = if i.is_multiple_of(2) {
            sub_val
        } else {
            -sub_val
        };
    }

    let mut f16_sub_row = vec![0.0_f32; cols];
    let base = 127.0_f32 * 2.0_f32.powi(-24);
    for (i, dst) in f16_sub_row.iter_mut().enumerate() {
        let frac = ((i % 31) as f32 - 15.0_f32) / 16.0_f32;
        *dst = if i.is_multiple_of(QK8_1) {
            base
        } else {
            frac * base
        };
    }
    (sub_finite_rcp, sub_prescaled, f16_sub_row)
}

fn write_weight_scale_headers(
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

fn deterministic_matrix(
    weight: IeeeDotWeight,
    rows: usize,
    cols: usize,
    subnormal_scale: bool,
) -> Vec<u8> {
    let qtype = weight.quant_type();
    let bb = qtype.block_bytes();
    let nb = cols / qtype.block_elements();
    let mut out = vec![0u8; rows * nb * bb];
    for (b_idx, blk) in out.chunks_exact_mut(bb).enumerate() {
        for (i, byte) in blk.iter_mut().enumerate() {
            let mut h = ((b_idx * 313 + i * 97 + 17) as u32).wrapping_mul(0x85EB_CA6B);
            h ^= h >> 13;
            *byte = (h & 0xff) as u8;
        }
        let scale_bits = if subnormal_scale {
            0x0001u16 + ((b_idx % 7) as u16)
        } else {
            let octave = (1u32 << (b_idx % 9)) as f32;
            f32_to_f16(0.00390625_f32 * octave * (1.0_f32 + ((b_idx % 5) as f32) * 0.125_f32))
        };
        let min_bits = if subnormal_scale {
            0x0001u16
        } else {
            f32_to_f16(0.015625_f32 + ((b_idx % 11) as f32) * 0.00390625_f32)
        };
        write_weight_scale_headers(weight, blk, scale_bits, min_bits);
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FixtureRow {
    ggml_type: String,
    q8_1_act_fnv: String,
    q8_1_tie_fnv: String,
    q8_1_subnormal_fnv: String,
    dots_k1_to_8_fnv: String,
    long_row_bits: String,
    tie_dots_fnv: String,
    subnormal_dots_fnv: String,
    tiny_gguf_dots_fnv: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FnProbeRow {
    name: String,
    pow2_fnv: String,
    boundary_fnv: String,
    subnormal_fnv: String,
}

struct ParsedFixture {
    order_id: String,
    rows: BTreeMap<String, FixtureRow>,
    fn_probes: BTreeMap<String, FnProbeRow>,
}

fn parse_ieee_fixture(raw: &str) -> Result<ParsedFixture, Box<dyn Error>> {
    let mut header_order_id = None;
    let mut rows = BTreeMap::new();
    let mut fn_probes = BTreeMap::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("# order_id:") {
            if header_order_id.replace(rest.trim().to_owned()).is_some() {
                return Err("duplicate `# order_id:` header in ieee_lane32 fixture".into());
            }
            continue;
        }
        if trimmed.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = trimmed.split_whitespace().collect();
        if fields.first().copied() == Some("fn_probe") {
            let [_, name, pow2_fnv, boundary_fnv, subnormal_fnv] = fields[..] else {
                return Err(format!("malformed fn_probe fixture row: {trimmed}").into());
            };
            let prev = fn_probes.insert(
                name.to_owned(),
                FnProbeRow {
                    name: name.to_owned(),
                    pow2_fnv: pow2_fnv.to_owned(),
                    boundary_fnv: boundary_fnv.to_owned(),
                    subnormal_fnv: subnormal_fnv.to_owned(),
                },
            );
            if prev.is_some() {
                return Err(format!("duplicate fn_probe `{name}` in ieee_lane32 fixture").into());
            }
            continue;
        }
        let [
            ggml_type,
            q8_1_act_fnv,
            q8_1_tie_fnv,
            q8_1_subnormal_fnv,
            dots_k1_to_8_fnv,
            long_row_bits,
            tie_dots_fnv,
            subnormal_dots_fnv,
            tiny_gguf_dots_fnv,
        ] = fields[..]
        else {
            return Err(format!("malformed ieee_lane32 fixture row: {trimmed}").into());
        };
        let prev = rows.insert(
            ggml_type.to_owned(),
            FixtureRow {
                ggml_type: ggml_type.to_owned(),
                q8_1_act_fnv: q8_1_act_fnv.to_owned(),
                q8_1_tie_fnv: q8_1_tie_fnv.to_owned(),
                q8_1_subnormal_fnv: q8_1_subnormal_fnv.to_owned(),
                dots_k1_to_8_fnv: dots_k1_to_8_fnv.to_owned(),
                long_row_bits: long_row_bits.to_owned(),
                tie_dots_fnv: tie_dots_fnv.to_owned(),
                subnormal_dots_fnv: subnormal_dots_fnv.to_owned(),
                tiny_gguf_dots_fnv: tiny_gguf_dots_fnv.to_owned(),
            },
        );
        if prev.is_some() {
            return Err(format!("duplicate `{ggml_type}` row in ieee_lane32 fixture").into());
        }
    }
    let order_id = header_order_id.ok_or("missing `# order_id:` header in ieee_lane32 fixture")?;
    Ok(ParsedFixture {
        order_id,
        rows,
        fn_probes,
    })
}

fn deterministic_long_cancellation_row(weight: IeeeDotWeight, cols: usize) -> Vec<u8> {
    let mut row = deterministic_matrix(weight, 1, cols, false);
    let qtype = weight.quant_type();
    let bb = qtype.block_bytes();
    let nb = cols / qtype.block_elements();
    let pos_big = f32_to_f16(256.0_f32);
    let neg_big = f32_to_f16(-256.0_f32);
    let small_base = 0.0078125_f32;

    let first_blk = row[0..bb].to_vec();
    row[(nb - 1) * bb..nb * bb].copy_from_slice(&first_blk);

    for (b_idx, blk) in row.chunks_exact_mut(bb).enumerate() {
        let (d_bits, min_bits) = if b_idx == 0 {
            (pos_big, 0u16)
        } else if b_idx + 1 == nb {
            (neg_big, 0u16)
        } else {
            (
                f32_to_f16(small_base * (1.0_f32 + ((b_idx % 7) as f32) * 0.25_f32)),
                f32_to_f16(0.00390625_f32),
            )
        };
        write_weight_scale_headers(weight, blk, d_bits, min_bits);
    }
    row
}

fn ggml_type_label(weight: IeeeDotWeight) -> &'static str {
    match weight {
        IeeeDotWeight::Q8_0 => "q8_0",
        IeeeDotWeight::Q2K => "q2_K",
        IeeeDotWeight::Q3K => "q3_K",
        IeeeDotWeight::Q4K => "q4_K",
        IeeeDotWeight::Q5K => "q5_K",
        IeeeDotWeight::Q6K => "q6_K",
        IeeeDotWeight::Iq2Xs => "iq2_xs",
        IeeeDotWeight::Iq3Xxs => "iq3_xxs",
        IeeeDotWeight::Iq4Xs => "iq4_xs",
    }
}

fn unpack_q3_k_scales_test(sc_raw: &[u8]) -> [u8; 16] {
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

/// Negative control 1: evaluates the same row under a 16-lane wraparound reduction tree (`8, 4, 2, 1`),
/// preserving identical per-block FMA contraction across all nine quantized weight formats so the
/// reduction tree is the sole variable.
fn negative_control_16lane_dot(weight: IeeeDotWeight, row: &[u8], q8_1: &[u8]) -> f32 {
    let y_blocks = q8_1.as_chunks::<Q8_1_BLOCK_BYTES>().0;
    let mut lanes16 = [0.0_f32; 16];
    let f16_le = |b: &[u8], off: usize| f16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]));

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
        IeeeDotWeight::Q2K => {
            let w_blocks = row.as_chunks::<84>().0;
            for (lane, dst) in lanes16.iter_mut().enumerate() {
                let kbx0 = lane / 8;
                let t = lane % 8;
                let half_128 = t / 4;
                let sub8 = 8 * (t % 4);
                let sub16 = (t % 4) / 2;
                let mut sum = 0.0_f32;
                for kbx in (kbx0..w_blocks.len()).step_by(2) {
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
                        let shift = 2 * j;
                        let mut sumi_d = 0i32;
                        let mut sumi_m = 0i32;
                        for k in 0..8 {
                            let wq = i32::from((qs_half[sub8 + k] >> shift) & 0x03);
                            let yq = i32::from(yb[4 + sub8 + k] as i8);
                            sumi_d += wq * yq;
                            sumi_m += yq;
                        }
                        sumf_d = ieee_fma(d8, (sumi_d * i32::from(sc_byte & 0x0f)) as f32, sumf_d);
                        sumf_m = ieee_fma(d8, (sumi_m * i32::from(sc_byte >> 4)) as f32, sumf_m);
                    }
                    let term_min = ieee_mul(dmin, sumf_m);
                    sum = ieee_add(sum, ieee_fma(d, sumf_d, -term_min));
                }
                *dst = sum;
            }
        }
        IeeeDotWeight::Q3K => {
            let w_blocks = row.as_chunks::<110>().0;
            for (lane, dst) in lanes16.iter_mut().enumerate() {
                let kbx0 = lane / 8;
                let t = lane % 8;
                let half_128 = t / 4;
                let sub8 = 8 * (t % 4);
                let sub16 = (t % 4) / 2;
                let mut sum = 0.0_f32;
                for kbx in (kbx0..w_blocks.len()).step_by(2) {
                    let wb = &w_blocks[kbx];
                    let hm = &wb[0..32];
                    let qs_half = &wb[32 + 32 * half_128..32 + 32 * (half_128 + 1)];
                    let scales = unpack_q3_k_scales_test(&wb[96..108]);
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
                            sumi += (low - hsub) * i32::from(yb[4 + sub8 + k] as i8);
                        }
                        sumf = ieee_fma(d8, (sumi * sc) as f32, sumf);
                    }
                    sum = ieee_fma(d, sumf, sum);
                }
                *dst = sum;
            }
        }
        IeeeDotWeight::Q4K | IeeeDotWeight::Q5K => {
            let is_q5 = matches!(weight, IeeeDotWeight::Q5K);
            let sb_bytes = weight.quant_type().block_bytes();
            let qs_base = if is_q5 { 48 } else { 16 };
            for (kbx, wb) in row.chunks_exact(sb_bytes).enumerate() {
                let d = f16_le(wb, 0);
                let dmin = f16_le(wb, 2);
                let scales = &wb[4..16];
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
                            let low = (ql[64 * half_128 + 32 * q_pair + pos] >> ql_shift) & 0x0f;
                            let high = (qh[32 * half_128 + pos] >> qh_shift) & 0x03;
                            sumi +=
                                (i32::from(low | (high << 4)) - 32) * i32::from(yb[4 + pos] as i8);
                        }
                        sumf = ieee_fma(d8, (sumi * sc) as f32, sumf);
                    }
                    *dst = ieee_fma(d, sumf, *dst);
                }
            }
        }
        IeeeDotWeight::Iq2Xs => {
            let w_blocks = row.as_chunks::<74>().0;
            for (lane, dst) in lanes16.iter_mut().enumerate() {
                let kbx0 = lane / 8;
                let t = lane % 8;
                let mut sum = 0.0_f32;
                for kbx in (kbx0..w_blocks.len()).step_by(2) {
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
                        let signs = iq_signs_even_parity((code >> 9) as u8);
                        let mut gsum = 0i32;
                        for j in 0..8 {
                            let g = i32::from(grid[j]);
                            let wq = if (signs & (1u8 << j)) != 0 { -g } else { g };
                            gsum += wq * i32::from(yb[4 + 8 * l + j] as i8);
                        }
                        if l < 2 {
                            sumi0 += gsum;
                        } else {
                            sumi1 += gsum;
                        }
                    }
                    let isum = (2 * i32::from(sc_byte & 0x0f) + 1) * sumi0
                        + (2 * i32::from(sc_byte >> 4) + 1) * sumi1;
                    let scale = ieee_mul(ieee_mul(d, d8), 0.125_f32);
                    sum = ieee_fma(scale, isum as f32, sum);
                }
                *dst = sum;
            }
        }
        IeeeDotWeight::Iq3Xxs => {
            let w_blocks = row.as_chunks::<98>().0;
            for (lane, dst) in lanes16.iter_mut().enumerate() {
                let kbx0 = lane / 8;
                let t = lane % 8;
                let mut sum = 0.0_f32;
                for kbx in (kbx0..w_blocks.len()).step_by(2) {
                    let wb = &w_blocks[kbx];
                    let d = f16_le(wb, 0);
                    let qs = &wb[2 + 8 * t..2 + 8 * (t + 1)];
                    let ss_off = 66 + 4 * t;
                    let aux32 = u32::from_le_bytes([
                        wb[ss_off],
                        wb[ss_off + 1],
                        wb[ss_off + 2],
                        wb[ss_off + 3],
                    ]);
                    let yb = &y_blocks[8 * kbx + t];
                    let d8 = f16_le(yb, 0);
                    let mut sumi = 0i32;
                    for l in 0..4 {
                        let signs = iq_signs_even_parity(((aux32 >> (7 * l)) & 127) as u8);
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
                            sumi += w1 * i32::from(yb[4 + 8 * l + j] as i8)
                                + w2 * i32::from(yb[4 + 8 * l + 4 + j] as i8);
                        }
                    }
                    let isum = (2 * ((aux32 >> 28) as i32) + 1) * sumi;
                    let scale = ieee_mul(ieee_mul(d, d8), 0.25_f32);
                    sum = ieee_fma(scale, isum as f32, sum);
                }
                *dst = sum;
            }
        }
        IeeeDotWeight::Iq4Xs => {
            let w_blocks = row.as_chunks::<IQ4_XS_BLOCK_BYTES>().0;
            for (lane, dst) in lanes16.iter_mut().enumerate() {
                let kbx0 = lane / 8;
                let t = lane % 8;
                let mut sum = 0.0_f32;
                for kbx in (kbx0..w_blocks.len()).step_by(2) {
                    let block = Iq4XsBlock::from_array(&w_blocks[kbx]);
                    let yb = &y_blocks[8 * kbx + t];
                    let d8 = f16_le(yb, 0);
                    let mut sumi = 0i32;
                    for pos in 0..32 {
                        sumi += i32::from(block.weight_q4(t, pos)) * i32::from(yb[4 + pos] as i8);
                    }
                    let isum = block.sub_block_scale(t) * sumi;
                    let scale = ieee_mul(block.d(), d8);
                    sum = ieee_fma(scale, isum as f32, sum);
                }
                *dst = sum;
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

/// Negative control 2: quantizes tie activations with round-half-away-from-zero (`roundf`) on both
/// `qs` and binary16 `(d, s)` instead of IEEE round-ties-to-even.
fn negative_control_round_half_away_q8_1(src: &[f32]) -> Vec<u8> {
    let f32_to_f16_ties_away = |x: f32| -> u16 {
        let u = x.to_bits();
        let sign = ((u >> 16) & 0x8000) as u16;
        let abs_u = u & 0x7fff_ffff;
        if abs_u == 0 {
            return sign;
        }
        let exp32 = ((abs_u >> 23) as i32) - 127;
        let exp16 = exp32 + 15;
        if exp16 <= 0 {
            return f32_to_f16(x);
        }
        if exp16 >= 31 {
            return sign | 0x7c00;
        }
        let mant = abs_u & 0x007f_ffff;
        let rem = mant & 0x1fff;
        let round_up = u32::from(rem >= 0x1000);
        let mut h = ((exp16 as u32) << 10) | (mant >> 13);
        h += round_up;
        sign | (h as u16)
    };
    let mut out = vec![0u8; (src.len() / QK8_1) * Q8_1_BLOCK_BYTES];
    for (chunk, dst) in src
        .as_chunks::<QK8_1>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<Q8_1_BLOCK_BYTES>().0.iter_mut())
    {
        let abs_l = chunk.map(|v| f32::from_bits(v.to_bits() & 0x7fff_ffff));
        let amax = butterfly_reduce_max_32(abs_l);
        let sum = butterfly_reduce_add_32(*chunk);
        let d = div_127_ieee_seq(amax);
        dst[0..2].copy_from_slice(&f32_to_f16_ties_away(d).to_le_bytes());
        dst[2..4].copy_from_slice(&f32_to_f16_ties_away(sum).to_le_bytes());
        if d != 0.0 {
            let inv_d = ieee_rcp_f32(d);
            for (i, &v) in chunk.iter().enumerate() {
                let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
                dst[4 + i] = q as u8;
            }
        }
    }
    out
}

/// Negative control 3: flushes binary32 and binary16 subnormals to signed zero (`FTZ`).
fn negative_control_ftz_subnormal_digests(
    weight: IeeeDotWeight,
    sub_finite_rcp: &[f32; QK8_1],
    sub_prescaled: &[f32; QK8_1],
    f16_sub_row: &[f32],
    sub_matrix: &[u8],
) -> Result<(u64, u64), Box<dyn Error>> {
    let ftz_f32 = |v: f32| -> f32 {
        let u = v.to_bits();
        if (u & 0x7f80_0000) == 0 {
            f32::from_bits(u & 0x8000_0000)
        } else {
            v
        }
    };
    let ftz_f16 = |bits16: u16| -> u16 {
        if (bits16 & 0x7c00) == 0 {
            bits16 & 0x8000
        } else {
            bits16
        }
    };
    let ftz_quantize_block = |blk_in: &[f32; QK8_1]| -> [u8; Q8_1_BLOCK_BYTES] {
        let mut abs_l = [0.0_f32; IEEE_LANE32_LANES];
        let mut sum_l = [0.0_f32; IEEE_LANE32_LANES];
        for i in 0..QK8_1 {
            let x_flushed = ftz_f32(blk_in[i]);
            abs_l[i] = ftz_f32(f32::from_bits(x_flushed.to_bits() & 0x7fff_ffff));
            sum_l[i] = x_flushed;
        }
        let amax = ftz_f32(butterfly_reduce_max_32(abs_l));
        let d = ftz_f32(div_127_ieee_seq(amax));
        let mut ftz_blk_bytes = [0u8; Q8_1_BLOCK_BYTES];
        ftz_blk_bytes[0..2].copy_from_slice(&ftz_f16(f32_to_f16(d)).to_le_bytes());
        ftz_blk_bytes[2..4].copy_from_slice(
            &ftz_f16(f32_to_f16(ftz_f32(butterfly_reduce_add_32(sum_l)))).to_le_bytes(),
        );
        if d != 0.0 {
            let inv_d = ftz_f32(ieee_rcp_f32(d));
            for i in 0..QK8_1 {
                let q = ieee_round_ties_even_i8(ftz_f32(ftz_f32(blk_in[i]) * inv_d));
                ftz_blk_bytes[4 + i] = q as u8;
            }
        }
        ftz_blk_bytes
    };

    let ftz_blk_a = ftz_quantize_block(sub_finite_rcp);
    let ftz_blk_b = ftz_quantize_block(sub_prescaled);

    let mut xq_sub = vec![0u8; q8_1_row_bytes(f16_sub_row.len())?];
    quantize_q8_1_row(f16_sub_row, &mut xq_sub)?;
    for blk in xq_sub.as_chunks_mut::<Q8_1_BLOCK_BYTES>().0 {
        let d16 = ftz_f16(u16::from_le_bytes([blk[0], blk[1]]));
        let s16 = ftz_f16(u16::from_le_bytes([blk[2], blk[3]]));
        blk[0..2].copy_from_slice(&d16.to_le_bytes());
        blk[2..4].copy_from_slice(&s16.to_le_bytes());
    }

    let mut ftz_q8_buf = Vec::with_capacity(2 * Q8_1_BLOCK_BYTES + xq_sub.len());
    ftz_q8_buf.extend_from_slice(&ftz_blk_a);
    ftz_q8_buf.extend_from_slice(&ftz_blk_b);
    ftz_q8_buf.extend_from_slice(&xq_sub);
    let wrong_q8_fnv = fork_fnv1a64_bytes(&ftz_q8_buf);

    let mut flushed_matrix = sub_matrix.to_vec();
    let bb = weight.quant_type().block_bytes();
    for blk in flushed_matrix.chunks_exact_mut(bb) {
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
    let row_bytes = weight.quant_type().row_bytes(f16_sub_row.len())?;
    let mut ftz_dot_bytes = Vec::with_capacity(MATRIX_ROWS * 4);
    for w_row in flushed_matrix.chunks_exact(row_bytes) {
        let val = ftz_f32(vec_dot_ieee_lane32(weight, w_row, &xq_sub)?);
        ftz_dot_bytes.extend_from_slice(&val.to_le_bytes());
    }
    let wrong_dots_fnv = fork_fnv1a64_bytes(&ftz_dot_bytes);
    Ok((wrong_q8_fnv, wrong_dots_fnv))
}

fn verify_special_function_probes(
    committed: &BTreeMap<String, FnProbeRow>,
    mismatches: &mut Vec<String>,
) {
    let ftz_f32 = |v: f32| -> f32 {
        let u = v.to_bits();
        if (u & 0x7f80_0000) == 0 {
            f32::from_bits(u & 0x8000_0000)
        } else {
            v
        }
    };

    // Power-of-two inputs (normal and subnormal, signed) + ±1 ULP neighbors.
    let mut pow2_inputs = Vec::new();
    for e in -149..=127 {
        let base = if e >= -126 {
            ((e + 127) as u32) << 23
        } else {
            1u32 << (e + 149)
        };
        for delta in [-1i32, 0, 1] {
            let u = base.wrapping_add_signed(delta);
            pow2_inputs.push(f32::from_bits(u));
            pow2_inputs.push(f32::from_bits(0x8000_0000 | u));
        }
    }

    // Reciprocal table / mantissa boundaries across [1.0, 2.0), overflow bounds, and specials.
    let mut rcp_boundary_inputs = vec![
        0.0_f32,
        -0.0_f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_0000),
        f32::from_bits(0x0040_0000),
        f32::from_bits(0x0040_0001),
        f32::from_bits(0x7f7f_ffff),
        f32::from_bits(0xff7f_ffff),
    ];
    for exp_biased in [1u32, 64, 126, 127, 128, 190, 253, 254] {
        for step in 0..=64u32 {
            let frac = if step == 64 {
                0x007f_ffff
            } else {
                step * (0x0080_0000 / 64)
            };
            for delta in [-1i32, 0, 1] {
                let f = (frac.wrapping_add_signed(delta)) & 0x007f_ffff;
                let u = (exp_biased << 23) | f;
                rcp_boundary_inputs.push(f32::from_bits(u));
                rcp_boundary_inputs.push(f32::from_bits(0x8000_0000 | u));
            }
        }
    }

    // Reciprocal subnormal input & subnormal output probes.
    let mut rcp_subnormal_inputs = Vec::new();
    for step in 1..=128u32 {
        let sub_in = step * 0x0000_8000;
        rcp_subnormal_inputs.push(f32::from_bits(sub_in));
        rcp_subnormal_inputs.push(f32::from_bits(0x8000_0000 | sub_in));
        let large_in = (253u32 << 23) | ((step * 0x0000_fff0) & 0x007f_ffff);
        rcp_subnormal_inputs.push(f32::from_bits(large_in));
        rcp_subnormal_inputs.push(f32::from_bits(0x8000_0000 | large_in));
        let huge_in = (254u32 << 23) | ((step * 0x0000_fff0) & 0x007f_ffff);
        rcp_subnormal_inputs.push(f32::from_bits(huge_in));
        rcp_subnormal_inputs.push(f32::from_bits(0x8000_0000 | huge_in));
    }

    // Exponential Cody-Waite range-reduction / table-switching boundaries `k * ln(2)` and
    // `(k + 0.5) * ln(2)`, plus exact overflow and underflow boundaries.
    let mut exp_boundary_inputs = vec![
        0.0_f32,
        -0.0_f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_0000),
        f32::from_bits(0x42b1_7216),
        f32::from_bits(0x42b1_7217),
        f32::from_bits(0x42b1_7218),
        f32::from_bits(0x42b1_7219),
        f32::from_bits(0xc2cf_f1b3),
        f32::from_bits(0xc2cf_f1b4),
        f32::from_bits(0xc2cf_f1b5),
        f32::from_bits(0xc2cf_f1b6),
    ];
    let ln2 = core::f64::consts::LN_2;
    for k in -150..=129 {
        for center in [(k as f64) * ln2, ((k as f64) + 0.5) * ln2] {
            let base = (center as f32).to_bits();
            for delta in -2i32..=2 {
                exp_boundary_inputs.push(f32::from_bits(base.wrapping_add_signed(delta)));
            }
        }
    }

    // Exponential subnormal-output range `[-103.97208, -87.33655]`.
    let mut exp_subnormal_inputs = Vec::new();
    for step in 0..256u32 {
        let x = -87.34_f32 - (step as f32) * ((103.972_f32 - 87.34_f32) / 255.0_f32);
        exp_subnormal_inputs.push(x);
    }

    let hash_fn = |inputs: &[f32], f: fn(f32) -> f32| -> u64 {
        let mut buf = Vec::with_capacity(inputs.len() * 4);
        for &x in inputs {
            buf.extend_from_slice(&f(x).to_bits().to_le_bytes());
        }
        fork_fnv1a64_bytes(&buf)
    };

    let got_rcp = FnProbeRow {
        name: "rcp".to_owned(),
        pow2_fnv: format!("{:016x}", hash_fn(&pow2_inputs, ieee_rcp_f32)),
        boundary_fnv: format!("{:016x}", hash_fn(&rcp_boundary_inputs, ieee_rcp_f32)),
        subnormal_fnv: format!("{:016x}", hash_fn(&rcp_subnormal_inputs, ieee_rcp_f32)),
    };
    let got_exp = FnProbeRow {
        name: "exp".to_owned(),
        pow2_fnv: format!("{:016x}", hash_fn(&pow2_inputs, ieee_exp_f32)),
        boundary_fnv: format!("{:016x}", hash_fn(&exp_boundary_inputs, ieee_exp_f32)),
        subnormal_fnv: format!("{:016x}", hash_fn(&exp_subnormal_inputs, ieee_exp_f32)),
    };

    // Negative controls on `ieee_rcp_f32`: 2-step Newton (dropping iteration 3) and FTZ.
    let wrong_rcp_2step = |x: f32| -> f32 {
        let u = x.to_bits();
        let sign = u & 0x8000_0000;
        let abs_u = u & 0x7fff_ffff;
        if abs_u == 0 || abs_u >= 0x7f80_0000 || (abs_u & 0x007f_ffff) == 0 {
            return ieee_rcp_f32(x);
        }
        let (exp, frac) = if abs_u >= 0x0080_0000 {
            (((abs_u >> 23) as i32) - 127, abs_u & 0x007f_ffff)
        } else {
            let shift = abs_u.leading_zeros() - 8;
            (-126 - (shift as i32), (abs_u << shift) & 0x007f_ffff)
        };
        let m = f32::from_bits(0x3f80_0000 | frac);
        let y0 = ieee_fma(f32::from_bits(0xbef0_f0f1), m, f32::from_bits(0x3fb4_b4b5));
        let y1 = ieee_fma(y0, ieee_fma(-m, y0, 1.0_f32), y0);
        let y2 = ieee_fma(y1, ieee_fma(-m, y1, 1.0_f32), y1);
        let sy = f32::from_bits(sign | y2.to_bits());
        let neg_exp = -exp;
        let s1 = neg_exp / 2;
        let s2 = neg_exp - s1;
        ieee_mul(
            ieee_mul(sy, f32::from_bits(((s1 + 127) as u32) << 23)),
            f32::from_bits(((s2 + 127) as u32) << 23),
        )
    };
    let mut wrong_rcp_2step_buf = Vec::with_capacity(rcp_boundary_inputs.len() * 4);
    for &x in &rcp_boundary_inputs {
        wrong_rcp_2step_buf.extend_from_slice(&wrong_rcp_2step(x).to_bits().to_le_bytes());
    }
    assert_ne!(
        format!("{:016x}", fork_fnv1a64_bytes(&wrong_rcp_2step_buf)),
        got_rcp.boundary_fnv,
        "2-step Newton negative control must diverge from 3-step ieee_rcp_f32"
    );

    let mut wrong_rcp_ftz_buf = Vec::with_capacity(rcp_subnormal_inputs.len() * 4);
    for &x in &rcp_subnormal_inputs {
        let y = ftz_f32(ieee_rcp_f32(ftz_f32(x)));
        wrong_rcp_ftz_buf.extend_from_slice(&y.to_bits().to_le_bytes());
    }
    assert_ne!(
        format!("{:016x}", fork_fnv1a64_bytes(&wrong_rcp_ftz_buf)),
        got_rcp.subnormal_fnv,
        "FTZ negative control must diverge from subnormal ieee_rcp_f32"
    );

    // Negative controls on `ieee_exp_f32`: single-word ln(2) reduction (omitting LN2_LO) and FTZ.
    let wrong_exp_no_ln2_lo = |x: f32| -> f32 {
        let u = x.to_bits();
        if (u & 0x7fff_ffff) > 0x7f80_0000
            || x >= f32::from_bits(0x42b1_7218)
            || x <= f32::from_bits(0xc2cf_f1b5)
        {
            return ieee_exp_f32(x);
        }
        let magic = f32::from_bits(0x4b40_0000);
        let kf = ieee_sub(ieee_fma(x, f32::from_bits(0x3fb8_aa3b), magic), magic);
        let k = kf as i32;
        let r = ieee_fma(-kf, f32::from_bits(0x3f31_7218), x); // single-word ln(2), no LN2_LO
        let mut p = f32::from_bits(0x3950_0d01);
        p = ieee_fma(p, r, f32::from_bits(0x3ab6_0b61));
        p = ieee_fma(p, r, f32::from_bits(0x3c08_8889));
        p = ieee_fma(p, r, f32::from_bits(0x3d2a_aaab));
        p = ieee_fma(p, r, f32::from_bits(0x3e2a_aaab));
        p = ieee_fma(p, r, f32::from_bits(0x3f00_0000));
        p = ieee_fma(p, r, 1.0_f32);
        let poly = ieee_fma(p, r, 1.0_f32);
        let s1 = k / 2;
        let s2 = k - s1;
        ieee_mul(
            ieee_mul(poly, f32::from_bits(((s1 + 127) as u32) << 23)),
            f32::from_bits(((s2 + 127) as u32) << 23),
        )
    };
    let mut wrong_exp_red_buf = Vec::with_capacity(exp_boundary_inputs.len() * 4);
    for &x in &exp_boundary_inputs {
        wrong_exp_red_buf.extend_from_slice(&wrong_exp_no_ln2_lo(x).to_bits().to_le_bytes());
    }
    assert_ne!(
        format!("{:016x}", fork_fnv1a64_bytes(&wrong_exp_red_buf)),
        got_exp.boundary_fnv,
        "single-word ln(2) negative control must diverge from Cody-Waite ieee_exp_f32"
    );

    let mut wrong_exp_ftz_buf = Vec::with_capacity(exp_subnormal_inputs.len() * 4);
    for &x in &exp_subnormal_inputs {
        let y = ftz_f32(ieee_exp_f32(ftz_f32(x)));
        wrong_exp_ftz_buf.extend_from_slice(&y.to_bits().to_le_bytes());
    }
    assert_ne!(
        format!("{:016x}", fork_fnv1a64_bytes(&wrong_exp_ftz_buf)),
        got_exp.subnormal_fnv,
        "FTZ negative control must diverge from subnormal ieee_exp_f32"
    );

    for got in [got_rcp, got_exp] {
        match committed.get(&got.name) {
            Some(want) if want == &got => {}
            other => {
                mismatches.push(format!(
                    "fn_probe {}: committed={other:?}\ncomputed_line: fn_probe {} {} {} {}",
                    got.name, got.name, got.pow2_fnv, got.boundary_fnv, got.subnormal_fnv
                ));
            }
        }
    }
}

#[test]
fn ieee_lane32_shared_dequant_golds_row_dots_special_functions_and_negative_controls() -> TestResult
{
    assert_eq!(REFERENCE_ORDER, ReferenceOrder::IeeeLane32);
    let parsed = parse_ieee_fixture(IEEE_LANE32_FIXTURE)?;
    REFERENCE_ORDER.require_same_order(&parsed.order_id)?;
    assert!(matches!(
        REFERENCE_ORDER.require_same_order(GGML_CPU_NEON_ORDER_ID),
        Err(OrderMismatchError::CrossOrderComparisonRefused { .. })
    ));
    assert!(matches!(
        REFERENCE_ORDER.require_same_order(CUDA_MMVQ_FOURWARP_ORDER_ID),
        Err(OrderMismatchError::CrossOrderComparisonRefused { .. })
    ));

    let ffn_dumps = Dumps::open("ffn/layers")?;
    let (dumped_ffn_norm, ffn_dims) = ffn_dumps.get::<f32>(0, "ffn_norm-0", 0)?;
    let dumped_hidden = ffn_dims[0];
    assert!(!bits(&dumped_ffn_norm[..dumped_hidden]).is_empty());

    let dir = tempfile::tempdir()?;
    let gguf_path = dir.path().join("tiny.gguf");
    std::fs::write(&gguf_path, tiny_glm5_gguf()?)?;
    let mut gguf = GgufFile::open(&gguf_path)?;

    let mut tiny_dot_streams: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut covered_tensors = 0usize;

    for line in GGML_DOT_GOLDS.lines().filter(|l| !l.starts_with('#')) {
        let fields: Vec<&str> = line.split(' ').collect();
        let [
            name,
            ggml_type,
            rows_s,
            cols_s,
            want_dequant,
            _want_neon_dot,
            vec_dot_type,
            want_act,
            _want_flat_dot,
            want_ties,
        ] = fields[..]
        else {
            return Err(format!("malformed ggml_dots.txt line: {line}").into());
        };
        let ieee_weight = match ggml_type {
            "q8_0" => IeeeDotWeight::Q8_0,
            "q2_K" => IeeeDotWeight::Q2K,
            "q3_K" => IeeeDotWeight::Q3K,
            "q4_K" => IeeeDotWeight::Q4K,
            "q5_K" => IeeeDotWeight::Q5K,
            "q6_K" => IeeeDotWeight::Q6K,
            "iq2_xs" => IeeeDotWeight::Iq2Xs,
            "iq3_xxs" => IeeeDotWeight::Iq3Xxs,
            "iq4_xs" => IeeeDotWeight::Iq4Xs,
            other => {
                return Err(
                    format!("unhandled quantized tensor type `{other}` in ggml_dots.txt").into(),
                );
            }
        };
        covered_tensors += 1;

        let rows: usize = rows_s.parse()?;
        let cols: usize = cols_s.parse()?;
        let info = gguf
            .tensor(name)
            .ok_or("missing tensor in tiny_glm5_gguf")?;
        assert!(
            !matches!(
                info.ggml_type(),
                GgmlType::F32 | GgmlType::F16 | GgmlType::I32
            ),
            "{name} expected quantized"
        );
        let qtype: QuantType = ieee_weight.quant_type();
        assert_eq!(info.ggml_type().to_core_quant_type()?, qtype);

        let dot_weight = DotWeight::try_from(qtype)?;
        let expected_act_fmt = match vec_dot_type {
            "q8_0" => ActivationFormat::Q8_0,
            "q8_K" => ActivationFormat::Q8K,
            other => return Err(format!("unexpected vec_dot_type {other}").into()),
        };
        assert_eq!(dot_weight.activation_format(), expected_act_fmt);

        let tensor_bytes = gguf.read_tensor_bytes(name, 1 << 26)?;
        let row_bytes = qtype.row_bytes(cols)?;
        assert_eq!(tensor_bytes.len(), row_bytes * rows);

        let x: Vec<f32> = (0..cols as u32).map(shared_activation).collect();
        let mut shared_xq = vec![0u8; expected_act_fmt.row_bytes(cols)?];
        quantize_activation_row(expected_act_fmt, &x, &mut shared_xq)?;
        assert_eq!(
            format!("{:016x}", fnv1a64(&shared_xq)),
            want_act,
            "shared activation digest drifted on {name}"
        );

        let tx: Vec<f32> = (0..cols as u32).map(shared_ggml_tie_activation).collect();
        let mut shared_tq = vec![0u8; expected_act_fmt.row_bytes(cols)?];
        quantize_activation_row(expected_act_fmt, &tx, &mut shared_tq)?;
        assert_eq!(
            format!("{:016x}", fnv1a64(&shared_tq)),
            want_ties,
            "shared tie activation digest drifted on {name}"
        );

        let mut dequant_bytes = Vec::with_capacity(rows * cols * 4);
        let mut row_f32 = vec![0.0_f32; cols];
        for r in tensor_bytes.chunks_exact(row_bytes) {
            dequantize_row(qtype, r, &mut row_f32)?;
            for &v in &row_f32 {
                dequant_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        assert_eq!(
            format!("{:016x}", fnv1a64(&dequant_bytes)),
            want_dequant,
            "shared dequant digest drifted on {name}"
        );

        let stream = tiny_dot_streams.entry(ggml_type.to_owned()).or_default();
        let act_slice: &[f32] = if cols == dumped_hidden {
            &dumped_ffn_norm[..cols]
        } else {
            &x
        };
        let mut ieee_out = vec![0.0_f32; rows];
        mat_vec_ieee_lane32(ieee_weight, &tensor_bytes, act_slice, &mut ieee_out)?;
        for &v in &ieee_out {
            stream.extend_from_slice(&v.to_le_bytes());
        }
    }
    assert_eq!(
        covered_tensors, 774,
        "expected all 774 quantized tensors in tiny_glm5_gguf ggml_dots.txt"
    );

    let multi_col_act: Vec<f32> = (0..(MATRIX_COLS * MAX_DECODE_COLUMNS) as u32)
        .map(shared_activation)
        .collect();
    let mut q8_1_col0 = vec![0u8; q8_1_row_bytes(MATRIX_COLS)?];
    quantize_q8_1_row(&multi_col_act[..MATRIX_COLS], &mut q8_1_col0)?;

    let tie_act = ieee_q8_1_tie_activation(MATRIX_COLS);
    let mut half_int_qs_ties = 0usize;
    let mut ds_x_ties_lo = 0usize;
    let mut ds_x_ties_hi = 0usize;
    let mut ds_y_ties_even = 0usize;
    let mut ds_y_ties_odd = 0usize;
    for chunk in tie_act.as_chunks::<QK8_1>().0 {
        let abs_l = chunk.map(|v| f32::from_bits(v.to_bits() & 0x7fff_ffff));
        let amax = butterfly_reduce_max_32(abs_l);
        let sum = butterfly_reduce_add_32(*chunk);
        let d = div_127_ieee_seq(amax);
        let inv_d = ieee_rcp_f32(d);
        for &v in chunk {
            let scaled = (ieee_mul(v, inv_d)).abs();
            if scaled > 0.0 && scaled < 127.0 && (scaled - scaled.floor() - 0.5_f32).abs() == 0.0 {
                half_int_qs_ties += 1;
            }
        }
        if (d.to_bits() & 0x1fff) == 0x1000 {
            if (d.to_bits() & 0x0040_0000) == 0 {
                ds_x_ties_lo += 1;
            } else {
                ds_x_ties_hi += 1;
            }
        }
        if (sum.to_bits() & 0x1fff) == 0x1000 {
            if ((sum.to_bits() >> 13) & 1) == 0 {
                ds_y_ties_even += 1;
            } else {
                ds_y_ties_odd += 1;
            }
        }
    }
    assert!(half_int_qs_ties >= 256);
    assert!(ds_x_ties_lo >= 16);
    assert!(ds_x_ties_hi >= 16);
    assert!(ds_y_ties_even >= 16);
    assert!(ds_y_ties_odd >= 16);

    let mut q8_1_tie = vec![0u8; q8_1_row_bytes(MATRIX_COLS)?];
    quantize_q8_1_row(&tie_act, &mut q8_1_tie)?;
    let wrong_tie_q8_1 = negative_control_round_half_away_q8_1(&tie_act);
    assert_ne!(
        fork_fnv1a64_bytes(&q8_1_tie),
        fork_fnv1a64_bytes(&wrong_tie_q8_1),
        "round-half-away negative control must diverge from IEEE ties-to-even Q8_1"
    );

    let (sub_finite_rcp, sub_prescaled, f16_sub_row) =
        ieee_subnormal_probe_activations(MATRIX_COLS);
    let sub_blk_a: Q81Block = quantize_q8_1_block(&sub_finite_rcp)?;
    let sub_blk_b: Q81Block = quantize_q8_1_block(&sub_prescaled)?;
    assert!(
        sub_blk_a.qs()[1..].iter().any(|&q| q != 0 && q.abs() < 127),
        "finite-rcp binary32 subnormal block must produce non-saturated nonzero Q8_1 quants"
    );
    assert!(
        sub_blk_b.qs()[1..].iter().any(|&q| q != 0 && q.abs() < 127),
        "prescaled binary32 subnormal block must produce non-saturated nonzero Q8_1 quants"
    );
    let mut q8_1_f16_sub = vec![0u8; q8_1_row_bytes(MATRIX_COLS)?];
    quantize_q8_1_row(&f16_sub_row, &mut q8_1_f16_sub)?;
    let mut subnormal_q8_stream = Vec::with_capacity(2 * Q8_1_BLOCK_BYTES + q8_1_f16_sub.len());
    subnormal_q8_stream.extend_from_slice(&sub_blk_a.to_le_bytes());
    subnormal_q8_stream.extend_from_slice(&sub_blk_b.to_le_bytes());
    subnormal_q8_stream.extend_from_slice(&q8_1_f16_sub);

    let long_act: Vec<f32> = (0..LONG_ROW_COLS as u32)
        .map(|c| shared_activation(c % 32))
        .collect();
    let mut q8_1_long = vec![0u8; q8_1_row_bytes(LONG_ROW_COLS)?];
    quantize_q8_1_row(&long_act, &mut q8_1_long)?;

    let mut computed_rows = Vec::new();
    let mut mismatches = Vec::new();

    for weight in IeeeDotWeight::ALL {
        let label = ggml_type_label(weight);
        let matrix = deterministic_matrix(weight, MATRIX_ROWS, MATRIX_COLS, false);
        let row_bytes = weight.quant_type().row_bytes(MATRIX_COLS)?;

        let mut solo_cols = Vec::with_capacity(MAX_DECODE_COLUMNS);
        for c in 0..MAX_DECODE_COLUMNS {
            let mut solo = vec![0.0_f32; MATRIX_ROWS];
            mat_vec_ieee_lane32(
                weight,
                &matrix,
                &multi_col_act[c * MATRIX_COLS..(c + 1) * MATRIX_COLS],
                &mut solo,
            )?;
            solo_cols.push(solo);
        }

        let mut k1_to_8_bytes = Vec::new();
        for k in 1..=MAX_DECODE_COLUMNS {
            let mut batched = vec![0.0_f32; MATRIX_ROWS * k];
            mat_vec_cols_ieee_lane32(
                weight,
                &matrix,
                &multi_col_act[..MATRIX_COLS * k],
                MATRIX_COLS,
                k,
                &mut batched,
            )?;
            for (c, solo) in solo_cols.iter().enumerate().take(k) {
                let got_col = &batched[c * MATRIX_ROWS..(c + 1) * MATRIX_ROWS];
                assert_eq!(
                    bits(got_col),
                    bits(solo),
                    "{label} batch invariance failed at K={k} col={c}"
                );
            }
            for &v in &batched {
                k1_to_8_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }

        let long_row = deterministic_long_cancellation_row(weight, LONG_ROW_COLS);
        let long_dot = vec_dot_ieee_lane32(weight, &long_row, &q8_1_long)?;

        let mut tie_dots = [0.0_f32; MATRIX_ROWS];
        let mut wrong_tie_dots = [0.0_f32; MATRIX_ROWS];
        for ((dst, wrong_dst), w_row) in tie_dots
            .iter_mut()
            .zip(wrong_tie_dots.iter_mut())
            .zip(matrix.chunks_exact(row_bytes))
        {
            *dst = vec_dot_ieee_lane32(weight, w_row, &q8_1_tie)?;
            *wrong_dst = vec_dot_ieee_lane32(weight, w_row, &wrong_tie_q8_1)?;
        }
        let tie_dot_bytes: Vec<u8> = tie_dots.iter().flat_map(|v| v.to_le_bytes()).collect();
        let wrong_tie_dot_bytes: Vec<u8> = wrong_tie_dots
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_ne!(
            fork_fnv1a64_bytes(&tie_dot_bytes),
            fork_fnv1a64_bytes(&wrong_tie_dot_bytes),
            "{label}: round-half-away tie negative control failed to diverge on row dots"
        );

        let sub_matrix = deterministic_matrix(weight, MATRIX_ROWS, MATRIX_COLS, true);
        let mut sub_dots = [0.0_f32; MATRIX_ROWS];
        for (dst, w_row) in sub_dots.iter_mut().zip(sub_matrix.chunks_exact(row_bytes)) {
            *dst = vec_dot_ieee_lane32(weight, w_row, &q8_1_f16_sub)?;
            assert!(
                *dst != 0.0 && dst.is_finite(),
                "{label} subnormal dot must be nonzero finite"
            );
        }
        let sub_dot_bytes: Vec<u8> = sub_dots.iter().flat_map(|v| v.to_le_bytes()).collect();

        let tiny_stream = tiny_dot_streams
            .get(label)
            .ok_or_else(|| format!("no tiny_glm5_gguf tensors found for {label}"))?;

        let got_row = FixtureRow {
            ggml_type: label.to_owned(),
            q8_1_act_fnv: format!("{:016x}", fork_fnv1a64_bytes(&q8_1_col0)),
            q8_1_tie_fnv: format!("{:016x}", fork_fnv1a64_bytes(&q8_1_tie)),
            q8_1_subnormal_fnv: format!("{:016x}", fork_fnv1a64_bytes(&subnormal_q8_stream)),
            dots_k1_to_8_fnv: format!("{:016x}", fork_fnv1a64_bytes(&k1_to_8_bytes)),
            long_row_bits: format!("{:08x}", long_dot.to_bits()),
            tie_dots_fnv: format!("{:016x}", fork_fnv1a64_bytes(&tie_dot_bytes)),
            subnormal_dots_fnv: format!("{:016x}", fork_fnv1a64_bytes(&sub_dot_bytes)),
            tiny_gguf_dots_fnv: format!("{:016x}", fork_fnv1a64_bytes(tiny_stream)),
        };

        let wrong16_long = negative_control_16lane_dot(weight, &long_row, &q8_1_long);
        assert_ne!(
            wrong16_long.to_bits(),
            long_dot.to_bits(),
            "{label}: 16-lane negative control failed to diverge on 4096-col long row"
        );
        let mut wrong16_k_bytes = Vec::new();
        let mut q8_cols = Vec::with_capacity(MAX_DECODE_COLUMNS);
        for c in 0..MAX_DECODE_COLUMNS {
            let mut xq_c = vec![0u8; q8_1_row_bytes(MATRIX_COLS)?];
            quantize_q8_1_row(
                &multi_col_act[c * MATRIX_COLS..(c + 1) * MATRIX_COLS],
                &mut xq_c,
            )?;
            q8_cols.push(xq_c);
        }
        for k in 1..=MAX_DECODE_COLUMNS {
            for xq_c in q8_cols.iter().take(k) {
                for w_row in matrix.chunks_exact(row_bytes) {
                    let bad = negative_control_16lane_dot(weight, w_row, xq_c);
                    wrong16_k_bytes.extend_from_slice(&bad.to_le_bytes());
                }
            }
        }
        assert_ne!(
            format!("{:016x}", fork_fnv1a64_bytes(&wrong16_k_bytes)),
            got_row.dots_k1_to_8_fnv,
            "{label}: 16-lane negative control failed to diverge on K=1..=8 matrix dots"
        );

        let (wrong_ftz_q8, wrong_ftz_dots) = negative_control_ftz_subnormal_digests(
            weight,
            &sub_finite_rcp,
            &sub_prescaled,
            &f16_sub_row,
            &sub_matrix,
        )?;
        assert_ne!(
            format!("{wrong_ftz_q8:016x}"),
            got_row.q8_1_subnormal_fnv,
            "{label}: FTZ negative control failed to diverge on subnormal Q8_1 quantization"
        );
        assert_ne!(
            format!("{wrong_ftz_dots:016x}"),
            got_row.subnormal_dots_fnv,
            "{label}: FTZ negative control failed to diverge on subnormal row dots"
        );

        match parsed.rows.get(label) {
            Some(want) if want == &got_row => {}
            other => {
                mismatches.push(format!(
                    "{label}: committed={other:?}\ncomputed_line: {} {} {} {} {} {} {} {} {}",
                    got_row.ggml_type,
                    got_row.q8_1_act_fnv,
                    got_row.q8_1_tie_fnv,
                    got_row.q8_1_subnormal_fnv,
                    got_row.dots_k1_to_8_fnv,
                    got_row.long_row_bits,
                    got_row.tie_dots_fnv,
                    got_row.subnormal_dots_fnv,
                    got_row.tiny_gguf_dots_fnv,
                ));
            }
        }
        computed_rows.push(got_row);
    }

    verify_special_function_probes(&parsed.fn_probes, &mut mismatches);

    assert!(
        mismatches.is_empty(),
        "ieee_lane32 fixture mismatches:\n{}",
        mismatches.join("\n")
    );
    assert_eq!(parsed.rows.len(), IeeeDotWeight::ALL.len());
    assert_eq!(parsed.fn_probes.len(), 2);
    assert_eq!(computed_rows.len(), IeeeDotWeight::ALL.len());
    Ok(())
}
