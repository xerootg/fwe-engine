//! Deterministic reference elementwise, normalization, and MTP fusion math.

use core::fmt;

/// Computes standard RMS normalization (`x * inv_rms * weight`) into `output`.
pub fn rms_norm(
    input: &[f32],
    weight: &[f32],
    eps: f32,
    output: &mut [f32],
) -> Result<(), MathError> {
    rms_norm_with_offset(input, weight, 0.0, eps, output)
}

/// Computes Qwen3.5 zero-centered RMS normalization (`x * inv_rms * (1 + weight)`) into `output`.
pub fn rms_norm_zero_centered(
    input: &[f32],
    weight: &[f32],
    eps: f32,
    output: &mut [f32],
) -> Result<(), MathError> {
    rms_norm_with_offset(input, weight, 1.0, eps, output)
}

fn rms_norm_with_offset(
    input: &[f32],
    weight: &[f32],
    weight_offset: f32,
    eps: f32,
    output: &mut [f32],
) -> Result<(), MathError> {
    if input.is_empty() {
        return Err(MathError::EmptyInput);
    }
    if input.len() != weight.len() || input.len() != output.len() {
        return Err(MathError::LengthMismatch {
            expected: input.len(),
            actual: output.len().min(weight.len()),
        });
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(MathError::InvalidEps);
    }

    let mut mean_sq = 0.0_f64;
    for &x in input {
        if !x.is_finite() {
            return Err(MathError::NonFiniteValue);
        }
        let xd = f64::from(x);
        mean_sq += xd * xd;
    }
    mean_sq /= input.len() as f64;
    let inv_rms = 1.0_f32 / ((mean_sq as f32) + eps).sqrt();

    for ((&x, &w), dst) in input.iter().zip(weight.iter()).zip(output.iter_mut()) {
        if !w.is_finite() {
            return Err(MathError::NonFiniteValue);
        }
        *dst = x * inv_rms * (weight_offset + w);
    }
    Ok(())
}

/// Computes Qwen3.5 gated RMS normalization (`rms_norm(x, weight, eps) * silu(gate)`)
/// used at the output of each Gated DeltaNet value head.
pub fn rms_norm_gated(
    input: &[f32],
    weight: &[f32],
    gate: &[f32],
    eps: f32,
    output: &mut [f32],
) -> Result<(), MathError> {
    if gate.len() != input.len() {
        return Err(MathError::LengthMismatch {
            expected: input.len(),
            actual: gate.len(),
        });
    }
    rms_norm(input, weight, eps, output)?;
    for (dst, &g) in output.iter_mut().zip(gate.iter()) {
        if !g.is_finite() {
            return Err(MathError::NonFiniteValue);
        }
        *dst *= silu(g);
    }
    Ok(())
}

/// Computes L2 normalization (`x / sqrt(sum(x^2) + eps)`) into `output`.
pub fn l2_norm(input: &[f32], eps: f32, output: &mut [f32]) -> Result<(), MathError> {
    if input.is_empty() {
        return Err(MathError::EmptyInput);
    }
    if input.len() != output.len() {
        return Err(MathError::LengthMismatch {
            expected: input.len(),
            actual: output.len(),
        });
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(MathError::InvalidEps);
    }
    let mut sum_sq = 0.0_f64;
    for &x in input {
        if !x.is_finite() {
            return Err(MathError::NonFiniteValue);
        }
        let xd = f64::from(x);
        sum_sq += xd * xd;
    }
    let inv_norm = 1.0_f32 / ((sum_sq as f32) + eps).sqrt();
    for (&x, dst) in input.iter().zip(output.iter_mut()) {
        *dst = x * inv_norm;
    }
    Ok(())
}

/// Evaluates `SiLU(x) = x / (1 + exp(-x))`.
#[inline]
#[must_use]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Evaluates numerically stable `sigmoid(x) = 1 / (1 + exp(-x))`.
#[inline]
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0_f32 / (1.0_f32 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0_f32 + ex)
    }
}

/// Evaluates numerically stable `softplus(x) = ln(1 + exp(x))`.
#[inline]
#[must_use]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (x.exp()).ln_1p()
    }
}

/// Evaluates elementwise `SwiGLU(gate, up) = SiLU(gate) * up` into `output`.
pub fn swiglu(gate: &[f32], up: &[f32], output: &mut [f32]) -> Result<(), MathError> {
    if gate.is_empty() {
        return Err(MathError::EmptyInput);
    }
    if gate.len() != up.len() || gate.len() != output.len() {
        return Err(MathError::LengthMismatch {
            expected: gate.len(),
            actual: output.len().min(up.len()),
        });
    }
    for ((&g, &u), dst) in gate.iter().zip(up.iter()).zip(output.iter_mut()) {
        if !g.is_finite() || !u.is_finite() {
            return Err(MathError::NonFiniteValue);
        }
        *dst = silu(g) * u;
    }
    Ok(())
}

/// Fuses normalized token embedding `e` and trunk hidden state `h` into `[e_norm, h_norm]`
/// for the Qwen3.8 MTP block's `eh_proj` input (zero heap allocation).
pub fn mtp_fuse_inputs(
    token_embed: &[f32],
    hidden_state: &[f32],
    enorm_weight: &[f32],
    hnorm_weight: &[f32],
    eps: f32,
    fused_output: &mut [f32],
) -> Result<(), MathError> {
    let n = token_embed.len();
    if n == 0 {
        return Err(MathError::EmptyInput);
    }
    if hidden_state.len() != n || enorm_weight.len() != n || hnorm_weight.len() != n {
        return Err(MathError::LengthMismatch {
            expected: n,
            actual: hidden_state
                .len()
                .min(enorm_weight.len())
                .min(hnorm_weight.len()),
        });
    }
    if fused_output.len() != n * 2 {
        return Err(MathError::LengthMismatch {
            expected: n * 2,
            actual: fused_output.len(),
        });
    }
    let (e_dst, h_dst) = fused_output.split_at_mut(n);
    rms_norm(token_embed, enorm_weight, eps, e_dst)?;
    rms_norm(hidden_state, hnorm_weight, eps, h_dst)?;
    Ok(())
}

/// Reference math validation errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MathError {
    EmptyInput,
    LengthMismatch { expected: usize, actual: usize },
    InvalidEps,
    NonFiniteValue,
}

impl fmt::Display for MathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "input slice cannot be empty"),
            Self::LengthMismatch { expected, actual } => {
                write!(
                    f,
                    "slice length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::InvalidEps => write!(f, "epsilon must be finite and positive"),
            Self::NonFiniteValue => write!(f, "non-finite float encountered"),
        }
    }
}

impl std::error::Error for MathError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_unit_weights_normalizes_rms_to_one() -> Result<(), MathError> {
        let input = [3.0_f32, 4.0, 0.0, 0.0];
        let weight = [1.0_f32; 4];
        let mut out = [0.0_f32; 4];
        rms_norm(&input, &weight, 1e-6, &mut out)?;
        let mean_sq: f32 = out.iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!((mean_sq - 1.0).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn zero_centered_rms_norm_matches_shifted_standard_norm() -> Result<(), MathError> {
        let input = [1.0_f32, -2.0, 3.0, -4.0];
        let raw_w = [0.25_f32, -0.5, 0.0, 1.0];
        let shifted_w = [1.25_f32, 0.5, 1.0, 2.0];
        let mut a = [0.0_f32; 4];
        let mut b = [0.0_f32; 4];
        rms_norm_zero_centered(&input, &raw_w, 1e-6, &mut a)?;
        rms_norm(&input, &shifted_w, 1e-6, &mut b)?;
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        Ok(())
    }

    #[test]
    fn rms_norm_gated_applies_silu_gate() -> Result<(), MathError> {
        let input = [2.0_f32, 0.0, 0.0, 0.0];
        let weight = [1.0_f32; 4];
        let gate = [0.0_f32, 1.0, -1.0, 2.0];
        let mut out = [0.0_f32; 4];
        rms_norm_gated(&input, &weight, &gate, 1e-6, &mut out)?;
        // gate[0] == 0 -> silu(0) == 0
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 0.0);
        Ok(())
    }

    #[test]
    fn l2_norm_produces_unit_vector() -> Result<(), MathError> {
        let input = [3.0_f32, 4.0];
        let mut out = [0.0_f32; 2];
        l2_norm(&input, 1e-6, &mut out)?;
        let norm = (out[0] * out[0] + out[1] * out[1]).sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn mtp_fuse_concatenates_enorm_then_hnorm() -> Result<(), MathError> {
        let e = [1.0_f32, 0.0];
        let h = [0.0_f32, 2.0];
        let ew = [1.0_f32, 1.0];
        let hw = [1.0_f32, 1.0];
        let mut fused = [0.0_f32; 4];
        mtp_fuse_inputs(&e, &h, &ew, &hw, 1e-6, &mut fused)?;
        assert!(fused[0] > 1.0);
        assert_eq!(fused[1], 0.0);
        assert_eq!(fused[2], 0.0);
        assert!(fused[3] > 1.0);
        Ok(())
    }

    #[test]
    fn softplus_and_sigmoid_stay_finite_at_extremes() {
        assert!(sigmoid(100.0).is_finite());
        assert!(sigmoid(-100.0).is_finite());
        assert!((softplus(50.0) - 50.0).abs() < 1e-6);
        assert!(softplus(-50.0).is_finite());
    }

    #[test]
    fn swiglu_rejects_nan() {
        let mut out = [0.0_f32; 2];
        assert_eq!(
            swiglu(&[1.0, f32::NAN], &[1.0, 1.0], &mut out),
            Err(MathError::NonFiniteValue)
        );
    }
}
