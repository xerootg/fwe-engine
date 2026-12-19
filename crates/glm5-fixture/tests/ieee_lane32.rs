//! Gate fixtures for `fwe_core::ieee_lane32` (`ReferenceOrder::IeeeLane32`, `ieee-lane32@v1`).
//!
//! Verifies:
//! 1. Order declaration (`ieee-lane32@v1` in fixture header) and cross-order comparison refusal.
//! 2. Shared dequantized rows and shared ggml activation bytes equal `data/ggml_dots.txt` bit-for-bit
//!    for every `Q8_0`, `Q4_K`, `Q5_K`, and `Q6_K` tensor of `tiny_glm5_gguf()`, and dumped `ffn_norm`
//!    activations read through [`common::Dumps`] execute deterministically under `IeeeLane32`.
//! 3. Committed `ieee-lane32@v1` digests for `Q8_1` activation bytes (normal, half-integer + `f16`
//!    `ds` ties, and subnormal probes), row dots across `K = 1..=8`, one `4096`-column long row per
//!    type, tie row dots, subnormal row dots, and all matching tensors in `tiny_glm5_gguf()`.
//! 4. Failing negative controls: the same row dots under a 16-lane wraparound tree and the same
//!    subnormal probes under flush-to-zero (FTZ) must fail for every covered weight type.

mod common;

use std::collections::BTreeMap;
use std::error::Error;

use common::{Dumps, bits};
use fwe_core::digest::fork_fnv1a64_bytes;
use fwe_core::ggml_dot::{ActivationFormat, DotWeight, quantize_activation_row};
use fwe_core::ggml_quant::{QuantType, dequantize_row, get_scale_min_k4};
use fwe_core::ieee_lane32::{
    IEEE_LANE32_LANES, IeeeDotWeight, Q8_1_BLOCK_BYTES, Q81Block, QK8_1, REFERENCE_ORDER,
    butterfly_reduce_add_32, butterfly_reduce_max_32, div_127_ieee_seq, ieee_add, ieee_fma,
    ieee_mul, ieee_round_ties_even_i8, mat_vec_cols_ieee_lane32, mat_vec_ieee_lane32,
    q8_1_row_bytes, quantize_q8_1_block, quantize_q8_1_row, vec_dot_ieee_lane32,
};
use fwe_core::quant::{Q8_0_BLOCK_BYTES, f16_to_f32, f32_to_f16};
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

/// `Q8_1` tie activation landing directly on `round_ties_even` half-integers (`±0.5, ±1.5, ±2.5,
/// ..., ±126.5`) and on binary16 halfway rounding boundaries for both `ds.x` (`d`) and `ds.y` (`s`).
fn ieee_q8_1_tie_activation(cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; cols];
    for (b_idx, chunk) in out.as_chunks_mut::<QK8_1>().0.iter_mut().enumerate() {
        // Choose `d` right on a binary16 tie boundary: `(1024 + 0.5) * 2^-18` (`0x3900_1000`
        // midpoint between f16 `0x2000` and `0x2001`), so `amax = 127 * d` exercises both `f32_to_f16`
        // RNE tie rounding on `ds.x` and exact half-integer `x_i / d = k + 0.5` RNE ties on `qs`.
        let d_tie = (1024.5_f32 + (b_idx as f32)) * 2.0_f32.powi(-18);
        let amax = 127.0_f32 * d_tie;
        chunk[0] = amax;
        chunk[1] = -amax + 0.5_f32 * d_tie;
        for (l, dst) in chunk.iter_mut().enumerate().skip(2) {
            let k = ((l * 7 + b_idx * 3) % 126) as f32 + 0.5_f32;
            let signed_k = if (l + b_idx).is_multiple_of(2) { k } else { -k };
            *dst = signed_k * d_tie;
        }
    }
    out
}

/// Binary32 subnormal activation block (`x[0] = 2^-126`, `x[1..32]` in `(0, 2^-126)`) where
/// `d = amax / 127` is a binary32 subnormal (`< 2^-126`) that FTZ flushes to zero, paired with a
/// `cols`-wide binary16 subnormal-scale activation (`d_f16 = 0x0001`, `2^-24`).
fn ieee_subnormal_probe_activations(cols: usize) -> ([f32; QK8_1], Vec<f32>) {
    let mut f32_sub_block = [0.0_f32; QK8_1];
    f32_sub_block[0] = f32::from_bits(0x0080_0000); // smallest positive normal f32: 2^-126
    for (i, dst) in f32_sub_block.iter_mut().enumerate().skip(1) {
        let sub_bits = 0x0004_0000u32 + (i as u32) * 0x0002_1000;
        *dst = if i.is_multiple_of(2) {
            f32::from_bits(sub_bits)
        } else {
            f32::from_bits(0x8000_0000 | sub_bits)
        };
    }

    let mut f16_sub_row = vec![0.0_f32; cols];
    let base = 127.0_f32 * 2.0_f32.powi(-24); // d = 2^-24 -> binary16 minimum subnormal 0x0001
    for (i, dst) in f16_sub_row.iter_mut().enumerate() {
        let frac = ((i % 31) as f32 - 15.0_f32) / 16.0_f32;
        *dst = if i.is_multiple_of(QK8_1) {
            base
        } else {
            frac * base
        };
    }
    (f32_sub_block, f16_sub_row)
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
            0x0001u16 + ((b_idx % 7) as u16) // binary16 subnormal scales (exponent 0, mantissa 1..=7)
        } else {
            // Span 9 binary octaves across blocks (`2^-8` .. `1.0`) to exercise multi-block carry
            // and cancellation on every single long row.
            let octave = (1u32 << (b_idx % 9)) as f32;
            f32_to_f16(0.00390625_f32 * octave * (1.0_f32 + ((b_idx % 5) as f32) * 0.125_f32))
        };
        let min_bits = if subnormal_scale {
            0x0001u16
        } else {
            f32_to_f16(0.015625_f32 + ((b_idx % 11) as f32) * 0.00390625_f32)
        };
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

fn parse_ieee_fixture(raw: &str) -> Result<(String, BTreeMap<String, FixtureRow>), Box<dyn Error>> {
    let mut header_order_id = None;
    let mut rows = BTreeMap::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("# order_id:") {
            header_order_id = Some(rest.trim().to_owned());
            continue;
        }
        if trimmed.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = trimmed.split_whitespace().collect();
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
        rows.insert(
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
    }
    let order_id = header_order_id.ok_or("missing `# order_id:` header in ieee_lane32 fixture")?;
    Ok((order_id, rows))
}

fn deterministic_long_cancellation_row(weight: IeeeDotWeight, cols: usize) -> Vec<u8> {
    let mut row = deterministic_matrix(weight, 1, cols, false);
    let qtype = weight.quant_type();
    let bb = qtype.block_bytes();
    let nb = cols / qtype.block_elements();
    let pos_big = f32_to_f16(256.0_f32);
    let neg_big = f32_to_f16(-256.0_f32);
    let small_base = 0.0078125_f32;

    // Copy block 0's payload into block `nb - 1` so `block_0` (`+256.0`) and `block_{nb-1}`
    // (`-256.0`) cancel identically when paired with periodic activations, exposing the exact
    // rounding of blocks `1..nb - 1` between 32-lane even/odd accumulation and 16-lane sequential
    // accumulation.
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
        match weight {
            IeeeDotWeight::Q8_0 => blk[0..2].copy_from_slice(&d_bits.to_le_bytes()),
            IeeeDotWeight::Q4K | IeeeDotWeight::Q5K => {
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                blk[2..4].copy_from_slice(&min_bits.to_le_bytes());
            }
            IeeeDotWeight::Q6K => blk[208..210].copy_from_slice(&d_bits.to_le_bytes()),
        }
    }
    row
}
fn ggml_type_label(weight: IeeeDotWeight) -> &'static str {
    match weight {
        IeeeDotWeight::Q8_0 => "q8_0",
        IeeeDotWeight::Q4K => "q4_K",
        IeeeDotWeight::Q5K => "q5_K",
        IeeeDotWeight::Q6K => "q6_K",
    }
}

/// Negative control 1: evaluates the same row under a 16-lane wraparound reduction tree (`8, 4, 2, 1`).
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
        IeeeDotWeight::Q4K | IeeeDotWeight::Q5K | IeeeDotWeight::Q6K => {
            let sb_bytes = weight.quant_type().block_bytes();
            for (kbx, wb) in row.chunks_exact(sb_bytes).enumerate() {
                for (t, dst) in lanes16.iter_mut().enumerate() {
                    let block_val = match weight {
                        IeeeDotWeight::Q4K | IeeeDotWeight::Q5K => {
                            let is_q5 = matches!(weight, IeeeDotWeight::Q5K);
                            let d = f16_le(wb, 0);
                            let dmin = f16_le(wb, 2);
                            let scales = &wb[4..16];
                            let q_group = t / 4;
                            let sub = 4 * (t % 4);
                            let qs_base = if is_q5 { 48 } else { 16 };
                            let qs_group =
                                &wb[qs_base + 32 * q_group..qs_base + 32 * (q_group + 1)];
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
                            ieee_fma(d, sumf_d, -term_min)
                        }
                        IeeeDotWeight::Q6K => {
                            let ql = &wb[0..128];
                            let qh = &wb[128..192];
                            let scales = &wb[192..208];
                            let d = f16_le(wb, 208);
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
                            ieee_mul(d, sumf)
                        }
                        IeeeDotWeight::Q8_0 => 0.0,
                    };
                    *dst = ieee_add(*dst, block_val);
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

/// Negative control 2: flushes binary32 and binary16 subnormals to signed zero (`FTZ`).
fn negative_control_ftz_subnormal_digests(
    weight: IeeeDotWeight,
    f32_sub_block: &[f32; QK8_1],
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

    // Quantize `f32_sub_block` with binary32 FTZ on inputs and intermediate `d`.
    let mut abs_l = [0.0_f32; IEEE_LANE32_LANES];
    let mut sum_l = [0.0_f32; IEEE_LANE32_LANES];
    for i in 0..QK8_1 {
        let x_flushed = ftz_f32(f32_sub_block[i]);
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
        let inv_d = ftz_f32(1.0_f32 / d);
        for i in 0..QK8_1 {
            let q = ieee_round_ties_even_i8(ftz_f32(ftz_f32(f32_sub_block[i]) * inv_d));
            ftz_blk_bytes[4 + i] = q as u8;
        }
    }

    // Quantize `f16_sub_row` and flush binary16 subnormal scales in both activation and weights.
    let mut xq_sub = vec![0u8; q8_1_row_bytes(f16_sub_row.len())?];
    quantize_q8_1_row(f16_sub_row, &mut xq_sub)?;
    for blk in xq_sub.as_chunks_mut::<Q8_1_BLOCK_BYTES>().0 {
        let d16 = ftz_f16(u16::from_le_bytes([blk[0], blk[1]]));
        let s16 = ftz_f16(u16::from_le_bytes([blk[2], blk[3]]));
        blk[0..2].copy_from_slice(&d16.to_le_bytes());
        blk[2..4].copy_from_slice(&s16.to_le_bytes());
    }

    let mut ftz_q8_buf = Vec::with_capacity(ftz_blk_bytes.len() + xq_sub.len());
    ftz_q8_buf.extend_from_slice(&ftz_blk_bytes);
    ftz_q8_buf.extend_from_slice(&xq_sub);
    let wrong_q8_fnv = fork_fnv1a64_bytes(&ftz_q8_buf);

    let mut flushed_matrix = sub_matrix.to_vec();
    let bb = weight.quant_type().block_bytes();
    for blk in flushed_matrix.chunks_exact_mut(bb) {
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
    let row_bytes = weight.quant_type().row_bytes(f16_sub_row.len())?;
    let mut ftz_dot_bytes = Vec::with_capacity(MATRIX_ROWS * 4);
    for w_row in flushed_matrix.chunks_exact(row_bytes) {
        let val = ftz_f32(vec_dot_ieee_lane32(weight, w_row, &xq_sub)?);
        ftz_dot_bytes.extend_from_slice(&val.to_le_bytes());
    }
    let wrong_dots_fnv = fork_fnv1a64_bytes(&ftz_dot_bytes);
    Ok((wrong_q8_fnv, wrong_dots_fnv))
}

#[test]
fn ieee_lane32_shared_dequant_golds_row_dots_and_negative_controls() -> TestResult {
    assert_eq!(REFERENCE_ORDER, ReferenceOrder::IeeeLane32);
    let (fixture_order_id, committed_rows) = parse_ieee_fixture(IEEE_LANE32_FIXTURE)?;
    REFERENCE_ORDER.require_same_order(&fixture_order_id)?;
    assert!(matches!(
        REFERENCE_ORDER.require_same_order(GGML_CPU_NEON_ORDER_ID),
        Err(OrderMismatchError::CrossOrderComparisonRefused { .. })
    ));
    assert!(matches!(
        REFERENCE_ORDER.require_same_order(CUDA_MMVQ_FOURWARP_ORDER_ID),
        Err(OrderMismatchError::CrossOrderComparisonRefused { .. })
    ));

    // Read dumped `ffn_norm` activation from `data/ffn/layers` through `common::Dumps` (read-only).
    let ffn_dumps = Dumps::open("ffn/layers")?;
    let (dumped_ffn_norm, ffn_dims) = ffn_dumps.get::<f32>(0, "ffn_norm-0", 0)?;
    let dumped_hidden = ffn_dims[0];
    assert!(!bits(&dumped_ffn_norm[..dumped_hidden]).is_empty());

    // Verify shared dequantized rows and shared ggml activation bytes equal `data/ggml_dots.txt`
    // bit-for-bit on `tiny_glm5_gguf()`, while accumulating `IeeeLane32` row dots on every covered
    // quantized tensor in `tiny_glm5_gguf()`.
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
        let Some(ieee_weight) = (match ggml_type {
            "q8_0" => Some(IeeeDotWeight::Q8_0),
            "q4_K" => Some(IeeeDotWeight::Q4K),
            "q5_K" => Some(IeeeDotWeight::Q5K),
            "q6_K" => Some(IeeeDotWeight::Q6K),
            _ => None,
        }) else {
            continue;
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

        // Shared activation bytes check against `ggml_dots.txt`.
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

        // Shared dequantized rows check against `ggml_dots.txt`.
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

        // `IeeeLane32` dot accumulation on `tiny_glm5_gguf()` tensor (using dumped `ffn_norm`
        // activation when `cols == dumped_hidden`, and `shared_activation` otherwise).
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
    assert!(
        covered_tensors > 0,
        "expected Q8_0/Q4_K/Q5_K/Q6_K tensors in tiny_glm5_gguf"
    );

    // Precompute shared `Q8_1` activation vectors across `K = 1..=8`, ties, long rows, and subnormals.
    let multi_col_act: Vec<f32> = (0..(MATRIX_COLS * MAX_DECODE_COLUMNS) as u32)
        .map(shared_activation)
        .collect();
    let mut q8_1_col0 = vec![0u8; q8_1_row_bytes(MATRIX_COLS)?];
    quantize_q8_1_row(&multi_col_act[..MATRIX_COLS], &mut q8_1_col0)?;

    let tie_act = ieee_q8_1_tie_activation(MATRIX_COLS);
    let mut q8_1_tie = vec![0u8; q8_1_row_bytes(MATRIX_COLS)?];
    quantize_q8_1_row(&tie_act, &mut q8_1_tie)?;

    let (f32_sub_block, f16_sub_row) = ieee_subnormal_probe_activations(MATRIX_COLS);
    let sub_blk: Q81Block = quantize_q8_1_block(&f32_sub_block)?;
    assert!(
        sub_blk.qs().iter().any(|&q| q != 0),
        "binary32 subnormal block must produce nonzero Q8_1 quants"
    );
    let mut q8_1_f16_sub = vec![0u8; q8_1_row_bytes(MATRIX_COLS)?];
    quantize_q8_1_row(&f16_sub_row, &mut q8_1_f16_sub)?;
    let mut subnormal_q8_stream = Vec::with_capacity(Q8_1_BLOCK_BYTES + q8_1_f16_sub.len());
    subnormal_q8_stream.extend_from_slice(&sub_blk.to_le_bytes());
    subnormal_q8_stream.extend_from_slice(&q8_1_f16_sub);

    // Periodic 32-element blocks ensure block 0 and block `nb - 1` see identical `Q8_1` activations
    // for both 32-wide (`Q8_0`) and 256-wide (`K` / `IQ`) blocks during cancellation tests.
    let long_act: Vec<f32> = (0..LONG_ROW_COLS as u32)
        .map(|c| shared_activation(c % 256))
        .collect();
    let mut q8_1_long = vec![0u8; q8_1_row_bytes(LONG_ROW_COLS)?];
    quantize_q8_1_row(&long_act, &mut q8_1_long)?;

    let mut computed_rows = Vec::new();
    let mut mismatches = Vec::new();

    for weight in IeeeDotWeight::ALL {
        let label = ggml_type_label(weight);
        let matrix = deterministic_matrix(weight, MATRIX_ROWS, MATRIX_COLS, false);
        let row_bytes = weight.quant_type().row_bytes(MATRIX_COLS)?;

        // Row dots across K = 1..=8 + batch-invariance verification (zero differing bits).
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

        // Long row (`cols = 4096`) exercising multi-block carry and cancellation.
        let long_row = deterministic_long_cancellation_row(weight, LONG_ROW_COLS);
        let long_dot = vec_dot_ieee_lane32(weight, &long_row, &q8_1_long)?;

        // Tie row dots.
        let mut tie_dots = [0.0_f32; MATRIX_ROWS];
        for (dst, w_row) in tie_dots.iter_mut().zip(matrix.chunks_exact(row_bytes)) {
            *dst = vec_dot_ieee_lane32(weight, w_row, &q8_1_tie)?;
        }
        let tie_dot_bytes: Vec<u8> = tie_dots.iter().flat_map(|v| v.to_le_bytes()).collect();

        // Subnormal-scale row dots.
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

        // Mandatory Negative Control 1: 16-lane wraparound tree must fail on both `K=1..=8` and `long_row`.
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

        // Mandatory Negative Control 2: FTZ subnormal flush must fail on both `q8_1_subnormal_fnv`
        // and `subnormal_dots_fnv`.
        let (wrong_ftz_q8, wrong_ftz_dots) = negative_control_ftz_subnormal_digests(
            weight,
            &f32_sub_block,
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

        match committed_rows.get(label) {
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

    assert!(
        mismatches.is_empty(),
        "ieee_lane32 fixture mismatches:\n{}",
        mismatches.join("\n")
    );
    assert_eq!(computed_rows.len(), IeeeDotWeight::ALL.len());
    Ok(())
}
