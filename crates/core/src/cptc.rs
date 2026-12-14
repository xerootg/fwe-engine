//! Custom 2-bit CPTC 8-state Ungerboeck Trellis-Coded Quantization (`WeightFormat::FpgaCptcTrellis`).
//!
//! Wire layout per row (`cols` must be a positive multiple of `QK_K = 256`):
//! - Bytes `0..4`: little-endian finite non-negative `f32` row scale.
//! - Bytes `4..4 + cols / 4`: 2-bit trellis transitions packed 4 per byte LSB-first
//!   (bits `[1:0]`, `[3:2]`, `[5:4]`, `[7:6]`).
//! - Trailing bytes up to the 32-byte AXI beat boundary: zero padding.
//!
//! At each weight index `i`, starting from `state = 0` (`0..8`), transition `u_i in 0..4` emits
//! `row_scale * CPTC_CODEBOOK[state][u_i]` and shifts `state = ((state << 1) | (u_i & 1)) & 7`.
//! This implements a Marcellin-Fischer 8-state TCQ (3 flip-flops + one 32-entry 5-input LUT in
//! FPGA fabric) while more than doubling effective DDR4 weight throughput vs 4.25-bit `IQ4_XS`.

use core::fmt;

use crate::tensor::{MAX_BATCH_COLUMNS, TensorError, WeightFormat};

/// Number of trellis states in the CPTC 8-state Ungerboeck TCQ FSM.
pub const CPTC_STATES: usize = 8;

/// Number of outgoing 2-bit transitions per trellis state.
pub const CPTC_TRANSITIONS: usize = 4;

/// Advances the 3-bit trellis shift-register state on 2-bit transition `u`.
#[inline]
#[must_use]
pub const fn cptc_next_state(state: usize, u: usize) -> usize {
    ((state << 1) | (u & 1)) & 0x07
}

/// Maximum absolute centroid magnitude in `CPTC_CODEBOOK`.
pub const CPTC_MAX_ABS_CENTROID: f32 = 2.1520;

/// Maximum finite `f32` row scale guaranteed not to overflow `scale * CPTC_CODEBOOK[s][u]`.
pub const CPTC_MAX_VALID_SCALE: f32 = f32::MAX / CPTC_MAX_ABS_CENTROID;

/// Marcellin-Fischer 8-state TCQ codebook over the 8-level unit-variance Gaussian Lloyd-Max
/// centroids `[-2.1520, -1.3440, -0.7560, -0.2451, +0.2451, +0.7560, +1.3440, +2.1520]`,
/// partitioned into Ungerboeck cosets `D0..D3` indexed by `[state][u]`.
pub const CPTC_CODEBOOK: [[f32; CPTC_TRANSITIONS]; CPTC_STATES] = [
    // Even states (0, 2, 4, 6) emit superset A0 = D0 u D2: {-2.1520, +0.2451} and {-0.7560, +1.3440}
    // Odd states  (1, 3, 5, 7) emit superset A1 = D1 u D3: {-1.3440, +0.7560} and {-0.2451, +2.1520}
    [-2.1520, -0.7560, 0.2451, 1.3440], // state 0 (A0, p=0)
    [-0.2451, -1.3440, 2.1520, 0.7560], // state 1 (A1, p=1)
    [-2.1520, -0.7560, 0.2451, 1.3440], // state 2 (A0, p=0)
    [-0.2451, -1.3440, 2.1520, 0.7560], // state 3 (A1, p=1)
    [-0.7560, -2.1520, 1.3440, 0.2451], // state 4 (A0, p=1)
    [-1.3440, -0.2451, 0.7560, 2.1520], // state 5 (A1, p=0)
    [-0.7560, -2.1520, 1.3440, 0.2451], // state 6 (A0, p=1)
    [-1.3440, -0.2451, 0.7560, 2.1520], // state 7 (A1, p=0)
];

/// Errors returned by CPTC trellis quantization, dequantization, and dot-product routines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CptcError {
    Tensor(TensorError),
    InvalidColumnCount { columns: usize, max: usize },
    EncodedLengthMismatch { expected: usize, actual: usize },
    OutputLengthMismatch { expected: usize, actual: usize },
    ActivationLengthMismatch { expected: usize, actual: usize },
    InvalidScale,
    NonZeroPadding,
    NonFiniteValue,
}

impl From<TensorError> for CptcError {
    fn from(value: TensorError) -> Self {
        Self::Tensor(value)
    }
}

impl fmt::Display for CptcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tensor(err) => write!(f, "CPTC tensor error: {err}"),
            Self::InvalidColumnCount { columns, max } => {
                write!(f, "CPTC column count {columns} outside 1..={max}")
            }
            Self::EncodedLengthMismatch { expected, actual } => write!(
                f,
                "CPTC encoded row byte length mismatch: expected {expected}, got {actual}"
            ),
            Self::OutputLengthMismatch { expected, actual } => write!(
                f,
                "CPTC output slice length mismatch: expected {expected}, got {actual}"
            ),
            Self::ActivationLengthMismatch { expected, actual } => write!(
                f,
                "CPTC activation slice length mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidScale => write!(f, "CPTC row scale must be finite and non-negative"),
            Self::NonZeroPadding => write!(f, "CPTC AXI-beat trailing padding must be zero"),
            Self::NonFiniteValue => write!(f, "CPTC encountered non-finite value"),
        }
    }
}

impl std::error::Error for CptcError {}

/// Exact encoded byte length of one CPTC trellis row with `cols` weights.
pub fn cptc_row_bytes(cols: usize) -> Result<usize, CptcError> {
    Ok(WeightFormat::FpgaCptcTrellis.row_bytes(cols)?)
}

/// Runs exact 8-state Viterbi DP in `f64` to find the minimum-MSE transition sequence
/// `u[0..weights.len()]` for `weights` scaled by `scale > 0.0`, returning `(transitions, optimal_scale)`.
///
/// Using `f64` for `inv_scale` and path costs guarantees finite arithmetic across the entire
/// positive `f32` range (including subnormals down to `1e-45`).
fn viterbi_encode_row(weights: &[f32], scale: f32) -> (Vec<u8>, f32) {
    let n = weights.len();
    let inv_scale = 1.0_f64 / f64::from(scale);
    // Packed backpointer per `(step, next_state)`: `(prev_state << 2) | u`.
    let mut backptr = vec![0u8; n * CPTC_STATES];

    // Step 0 starts strictly from state 0.
    let mut prev_cost = [f64::INFINITY; CPTC_STATES];
    let w0 = f64::from(weights[0]) * inv_scale;
    for (u, &code_val) in CPTC_CODEBOOK[0].iter().enumerate() {
        let ns = cptc_next_state(0, u);
        let diff = w0 - f64::from(code_val);
        let cand = diff * diff;
        if cand < prev_cost[ns] {
            prev_cost[ns] = cand;
            backptr[ns] = u as u8;
        }
    }

    for (i, &weight_i) in weights.iter().enumerate().skip(1) {
        let wi = f64::from(weight_i) * inv_scale;
        let mut next_cost = [f64::INFINITY; CPTC_STATES];
        let bp_off = i * CPTC_STATES;
        for (s, &pc) in prev_cost.iter().enumerate() {
            if !pc.is_finite() {
                continue;
            }
            for (u, &code_val) in CPTC_CODEBOOK[s].iter().enumerate() {
                let ns = cptc_next_state(s, u);
                let diff = wi - f64::from(code_val);
                let cand = pc + diff * diff;
                if cand < next_cost[ns] {
                    next_cost[ns] = cand;
                    backptr[bp_off + ns] = ((s as u8) << 2) | (u as u8);
                }
            }
        }
        prev_cost = next_cost;
    }

    // Backtrack from lowest-cost terminal state.
    let mut cur_state = 0usize;
    let mut min_final = prev_cost[0];
    for (s, &c) in prev_cost.iter().enumerate().skip(1) {
        if c < min_final {
            min_final = c;
            cur_state = s;
        }
    }
    let mut transitions = vec![0u8; n];
    for i in (0..n).rev() {
        let packed = backptr[i * CPTC_STATES + cur_state];
        transitions[i] = packed & 0x03;
        cur_state = usize::from(packed >> 2);
    }

    // Closed-form least-squares scale refinement: argmin_s sum((w_i - s * c_i)^2).
    let mut state = 0usize;
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&w, &u) in weights.iter().zip(transitions.iter()) {
        let u_idx = usize::from(u);
        let c = f64::from(CPTC_CODEBOOK[state][u_idx]);
        num += f64::from(w) * c;
        den += c * c;
        state = cptc_next_state(state, u_idx);
    }
    let refined = if den > 0.0 && num > 0.0 {
        let s = (num / den).min(f64::from(CPTC_MAX_VALID_SCALE)) as f32;
        if s.is_finite() && s > 0.0 && (s * CPTC_MAX_ABS_CENTROID).is_finite() {
            s
        } else {
            scale
        }
    } else {
        scale
    };
    (transitions, refined)
}

/// Quantizes one `f32` weight row into the 32-byte-AXI-aligned 2-bit CPTC trellis format.
///
/// Offline/cold-path encoder: runs two-pass 8-state Viterbi DP with closed-form scale refinement
/// and writes `[scale: f32 LE, packed 2-bit transitions..., zero AXI padding]` into `dst`.
pub fn quantize_cptc_row(weights: &[f32], dst: &mut [u8]) -> Result<f32, CptcError> {
    let cols = weights.len();
    let expected_bytes = cptc_row_bytes(cols)?;
    if dst.len() != expected_bytes {
        return Err(CptcError::EncodedLengthMismatch {
            expected: expected_bytes,
            actual: dst.len(),
        });
    }
    let mut sum_sq = 0.0_f64;
    for &w in weights {
        if !w.is_finite() {
            return Err(CptcError::NonFiniteValue);
        }
        let wd = f64::from(w);
        sum_sq += wd * wd;
    }
    if sum_sq == 0.0 {
        dst.fill(0);
        return Ok(0.0);
    }
    let rms_f64 = (sum_sq / (cols as f64)).sqrt();
    let init_scale = rms_f64.min(f64::from(CPTC_MAX_VALID_SCALE)) as f32;
    // Subnormal rows whose RMS underflows `f32` to `0.0` encode cleanly as an all-zero row.
    if init_scale == 0.0 {
        dst.fill(0);
        return Ok(0.0);
    }
    if !init_scale.is_finite()
        || init_scale < 0.0
        || !(init_scale * CPTC_MAX_ABS_CENTROID).is_finite()
    {
        return Err(CptcError::InvalidScale);
    }

    let (_, scale_pass1) = viterbi_encode_row(weights, init_scale);
    let (transitions, final_scale) = viterbi_encode_row(weights, scale_pass1);

    dst.fill(0);
    dst[..4].copy_from_slice(&final_scale.to_le_bytes());
    let payload_bytes = cols / 4;
    for b in 0..payload_bytes {
        let base = b * 4;
        let packed = (transitions[base] & 0x03)
            | ((transitions[base + 1] & 0x03) << 2)
            | ((transitions[base + 2] & 0x03) << 4)
            | ((transitions[base + 3] & 0x03) << 6);
        dst[4 + b] = packed;
    }
    Ok(final_scale)
}

/// Validates an encoded CPTC trellis row header, scale bounds, and zero AXI-beat padding.
pub fn validate_cptc_row(encoded: &[u8], cols: usize) -> Result<f32, CptcError> {
    let expected_bytes = cptc_row_bytes(cols)?;
    if encoded.len() != expected_bytes {
        return Err(CptcError::EncodedLengthMismatch {
            expected: expected_bytes,
            actual: encoded.len(),
        });
    }
    let scale = f32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]);
    if !scale.is_finite()
        || scale.is_sign_negative()
        || !(scale * CPTC_MAX_ABS_CENTROID).is_finite()
    {
        return Err(CptcError::InvalidScale);
    }
    let payload_end = 4 + cols / 4;
    if encoded[payload_end..].iter().any(|&b| b != 0) {
        return Err(CptcError::NonZeroPadding);
    }
    Ok(scale)
}

/// Decodes one CPTC trellis row (`encoded`) into `dst[0..cols]` with zero heap allocations.
pub fn dequantize_cptc_row(encoded: &[u8], cols: usize, dst: &mut [f32]) -> Result<(), CptcError> {
    let scale = validate_cptc_row(encoded, cols)?;
    if dst.len() != cols {
        return Err(CptcError::OutputLengthMismatch {
            expected: cols,
            actual: dst.len(),
        });
    }
    let payload = &encoded[4..4 + cols / 4];
    let mut state = 0usize;
    for (b, &byte) in payload.iter().enumerate() {
        let base = b * 4;
        let u0 = usize::from(byte & 0x03);
        dst[base] = scale * CPTC_CODEBOOK[state][u0];
        state = cptc_next_state(state, u0);

        let u1 = usize::from((byte >> 2) & 0x03);
        dst[base + 1] = scale * CPTC_CODEBOOK[state][u1];
        state = cptc_next_state(state, u1);

        let u2 = usize::from((byte >> 4) & 0x03);
        dst[base + 2] = scale * CPTC_CODEBOOK[state][u2];
        state = cptc_next_state(state, u2);

        let u3 = usize::from((byte >> 6) & 0x03);
        dst[base + 3] = scale * CPTC_CODEBOOK[state][u3];
        state = cptc_next_state(state, u3);
    }
    Ok(())
}

/// Evaluates the dot product of one CPTC trellis row against `k` (`1..=MAX_BATCH_COLUMNS`)
/// column-major `f32` activation vectors, decoding each trellis byte once with zero allocations.
pub fn dot_cptc_row_k_columns(
    encoded: &[u8],
    cols: usize,
    k: usize,
    activations: &[f32],
    out: &mut [f32],
) -> Result<(), CptcError> {
    if k == 0 || k > MAX_BATCH_COLUMNS {
        return Err(CptcError::InvalidColumnCount {
            columns: k,
            max: MAX_BATCH_COLUMNS,
        });
    }
    let scale = validate_cptc_row(encoded, cols)?;
    let expected_acts = k.checked_mul(cols).ok_or(CptcError::InvalidColumnCount {
        columns: k,
        max: MAX_BATCH_COLUMNS,
    })?;
    if activations.len() != expected_acts {
        return Err(CptcError::ActivationLengthMismatch {
            expected: expected_acts,
            actual: activations.len(),
        });
    }
    if out.len() != k {
        return Err(CptcError::OutputLengthMismatch {
            expected: k,
            actual: out.len(),
        });
    }

    let payload = &encoded[4..4 + cols / 4];
    // Pre-scale the 8x4 trellis codebook in `f32` to match `dequantize_cptc_row` bit-for-bit
    // (including subnormal rounding), then accumulate in `f64` for range safety.
    let mut scaled_codebook = [[0.0_f64; 4]; CPTC_STATES];
    for s in 0..CPTC_STATES {
        for u in 0..4 {
            scaled_codebook[s][u] = f64::from(CPTC_CODEBOOK[s][u] * scale);
        }
    }

    let mut acc = [0.0_f64; MAX_BATCH_COLUMNS];
    let mut state = 0usize;
    for (b, &byte) in payload.iter().enumerate() {
        let base = b * 4;
        let u0 = usize::from(byte & 0x03);
        let w0 = scaled_codebook[state][u0];
        state = cptc_next_state(state, u0);

        let u1 = usize::from((byte >> 2) & 0x03);
        let w1 = scaled_codebook[state][u1];
        state = cptc_next_state(state, u1);

        let u2 = usize::from((byte >> 4) & 0x03);
        let w2 = scaled_codebook[state][u2];
        state = cptc_next_state(state, u2);

        let u3 = usize::from((byte >> 6) & 0x03);
        let w3 = scaled_codebook[state][u3];
        state = cptc_next_state(state, u3);

        for (col, sum) in acc.iter_mut().enumerate().take(k) {
            let a = &activations[col * cols + base..col * cols + base + 4];
            let mut s = *sum;
            s = w0.mul_add(f64::from(a[0]), s);
            s = w1.mul_add(f64::from(a[1]), s);
            s = w2.mul_add(f64::from(a[2]), s);
            s = w3.mul_add(f64::from(a[3]), s);
            *sum = s;
        }
    }

    for (dst, &sum) in out.iter_mut().zip(acc.iter().take(k)) {
        let val = sum as f32;
        if !val.is_finite() {
            return Err(CptcError::NonFiniteValue);
        }
        *dst = val;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_gaussian(state: &mut u64) -> f32 {
        // Deterministic Box-Muller-free Irwin-Hall sum of 12 uniforms (unit variance Gaussian).
        let mut s = 0.0_f64;
        for _ in 0..12 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s += ((*state >> 11) as f64) / ((1u64 << 53) as f64);
        }
        (s - 6.0) as f32
    }

    #[test]
    fn cptc_viterbi_trellis_beats_flat_2bit_lloyd_max_and_matches_dot_across_k()
    -> Result<(), CptcError> {
        let cols = 1024usize;
        let row_bytes = cptc_row_bytes(cols)?;
        assert_eq!(row_bytes, ((cols / 4) + 4).next_multiple_of(32));

        let mut rng = 0x1234_5678_9abc_def0_u64;
        let weights: Vec<f32> = (0..cols).map(|_| next_gaussian(&mut rng) * 0.04).collect();
        let mut encoded = vec![0u8; row_bytes];
        let scale = quantize_cptc_row(&weights, &mut encoded)?;
        assert!(scale > 0.0 && scale.is_finite());

        let mut decoded = vec![0.0_f32; cols];
        dequantize_cptc_row(&encoded, cols, &mut decoded)?;

        // Measure SQNR vs optimal flat 2-bit Lloyd-Max Gaussian quantizer ({±0.4528, ±1.5104}).
        let sig_pow: f64 = weights.iter().map(|&w| f64::from(w) * f64::from(w)).sum();
        let trellis_err: f64 = weights
            .iter()
            .zip(decoded.iter())
            .map(|(&w, &d)| {
                let e = f64::from(w - d);
                e * e
            })
            .sum();
        let trellis_sqnr_db = 10.0 * (sig_pow / trellis_err).log10();

        let rms = (sig_pow / (cols as f64)).sqrt() as f32;
        let flat_levels = [-1.5104_f32, -0.4528, 0.4528, 1.5104];
        let flat_err: f64 = weights
            .iter()
            .map(|&w| {
                flat_levels
                    .iter()
                    .map(|&lv| {
                        let e = f64::from(w - lv * rms);
                        e * e
                    })
                    .fold(f64::INFINITY, f64::min)
            })
            .sum();
        let flat_sqnr_db = 10.0 * (sig_pow / flat_err).log10();
        assert!(
            trellis_sqnr_db > flat_sqnr_db + 0.75,
            "CPTC 8-state trellis ({trellis_sqnr_db:.2} dB) should beat flat 2-bit ({flat_sqnr_db:.2} dB) by >0.75 dB"
        );

        // Verify K-column dot product is bit-identical to K=1 and matches dequantized f32 dot.
        let k = 8usize;
        let acts: Vec<f32> = (0..k * cols).map(|_| next_gaussian(&mut rng)).collect();
        let mut out_k = vec![0.0_f32; k];
        dot_cptc_row_k_columns(&encoded, cols, k, &acts, &mut out_k)?;

        for col in 0..k {
            let a_col = &acts[col * cols..(col + 1) * cols];
            let mut out_1 = [0.0_f32; 1];
            dot_cptc_row_k_columns(&encoded, cols, 1, a_col, &mut out_1)?;
            assert_eq!(out_k[col].to_bits(), out_1[0].to_bits());

            let ref_dot: f32 = decoded.iter().zip(a_col.iter()).map(|(&w, &a)| w * a).sum();
            assert!((out_k[col] - ref_dot).abs() <= 1e-4);
        }
        Ok(())
    }

    #[test]
    fn cptc_rejects_bad_padding_invalid_scale_and_non_finite_inputs() -> Result<(), CptcError> {
        let cols = 256usize;
        let row_bytes = cptc_row_bytes(cols)?;
        let mut dst = vec![0u8; row_bytes];

        // Zero row encodes cleanly with scale = 0.0.
        let zeros = vec![0.0_f32; cols];
        assert_eq!(quantize_cptc_row(&zeros, &mut dst)?, 0.0);
        let mut dec = vec![1.0_f32; cols];
        dequantize_cptc_row(&dst, cols, &mut dec)?;
        assert!(dec.iter().all(|&v| v == 0.0));

        // Non-zero trailing AXI padding rejected.
        let mut bad_pad = dst.clone();
        *bad_pad.last_mut().ok_or(CptcError::NonZeroPadding)? = 1;
        assert_eq!(
            dequantize_cptc_row(&bad_pad, cols, &mut dec),
            Err(CptcError::NonZeroPadding)
        );

        // Negative, `-0.0`, overflowing, and NaN scales rejected.
        for bad_scale in [-1.0_f32, -0.0_f32, f32::MAX, f32::NAN, f32::INFINITY] {
            let mut bad = dst.clone();
            bad[..4].copy_from_slice(&bad_scale.to_le_bytes());
            assert_eq!(
                dequantize_cptc_row(&bad, cols, &mut dec),
                Err(CptcError::InvalidScale)
            );
        }

        // Tiny subnormal weights preserve sign and stay finite (no `1/scale` overflow).
        let subnormals = vec![1e-40_f32; cols];
        let sub_scale = quantize_cptc_row(&subnormals, &mut dst)?;
        assert!(sub_scale > 0.0 && sub_scale.is_finite());
        dequantize_cptc_row(&dst, cols, &mut dec)?;
        assert!(dec.iter().all(|&v| v.is_finite() && v > 0.0));

        // Subnormal row whose RMS underflows `f32` to `0.0` encodes cleanly as zero row.
        let mut underflow = vec![0.0_f32; cols];
        underflow[0] = f32::from_bits(1);
        assert_eq!(quantize_cptc_row(&underflow, &mut dst)?, 0.0);

        // Huge finite weights clamp scale so dequantized weights remain strictly finite.
        let huge = vec![f32::MAX; cols];
        let huge_scale = quantize_cptc_row(&huge, &mut dst)?;
        assert!(huge_scale <= CPTC_MAX_VALID_SCALE);
        dequantize_cptc_row(&dst, cols, &mut dec)?;
        assert!(dec.iter().all(|&v| v.is_finite() && v > 0.0));

        // Non-finite weight rejected during quantization.
        let mut bad_w = zeros;
        bad_w[7] = f32::NAN;
        assert_eq!(
            quantize_cptc_row(&bad_w, &mut dst),
            Err(CptcError::NonFiniteValue)
        );
        Ok(())
    }

    #[test]
    fn cptc_dot_product_is_range_safe_across_extreme_scale_activation_pairs()
    -> Result<(), CptcError> {
        let cols = 256usize;
        let row_bytes = cptc_row_bytes(cols)?;
        let mut encoded = vec![0u8; row_bytes];

        // Tiny scale + huge activations: intermediate unscaled f32 sum would overflow,
        // but the true decoded-weight dot product is finite (~-5.5091e9).
        encoded[..4].copy_from_slice(&1e-30_f32.to_le_bytes());
        let acts_huge = vec![1e37_f32; cols];
        let mut out = [0.0_f32; 1];
        dot_cptc_row_k_columns(&encoded, cols, 1, &acts_huge, &mut out)?;
        let mut dec = vec![0.0_f32; cols];
        dequantize_cptc_row(&encoded, cols, &mut dec)?;
        let ref_dot: f64 = dec
            .iter()
            .zip(acts_huge.iter())
            .map(|(&w, &a)| f64::from(w) * f64::from(a))
            .sum();
        assert!(out[0].is_finite());
        assert!(((f64::from(out[0]) - ref_dot) / ref_dot).abs() < 1e-5);

        // Huge scale + tiny activations: must not underflow intermediate sum to zero.
        encoded[..4].copy_from_slice(&1e30_f32.to_le_bytes());
        let acts_tiny = vec![1e-37_f32; cols];
        dot_cptc_row_k_columns(&encoded, cols, 1, &acts_tiny, &mut out)?;
        dequantize_cptc_row(&encoded, cols, &mut dec)?;
        let ref_dot2: f64 = dec
            .iter()
            .zip(acts_tiny.iter())
            .map(|(&w, &a)| f64::from(w) * f64::from(a))
            .sum();
        assert!(out[0].is_finite());
        assert!(((f64::from(out[0]) - ref_dot2) / ref_dot2).abs() < 1e-5);

        // Subnormal scale (`f32::from_bits(1)`): dot product must match `dequantize_cptc_row`'s
        // f32-rounded weights rather than diverging by factoring out the scale.
        encoded[..4].copy_from_slice(&f32::from_bits(1).to_le_bytes());
        dot_cptc_row_k_columns(&encoded, cols, 1, &acts_huge, &mut out)?;
        dequantize_cptc_row(&encoded, cols, &mut dec)?;
        let ref_sub: f64 = dec
            .iter()
            .zip(acts_huge.iter())
            .map(|(&w, &a)| f64::from(w) * f64::from(a))
            .sum();
        assert!(out[0].is_finite());
        assert_eq!(out[0].to_bits(), (ref_sub as f32).to_bits());
        Ok(())
    }
}
