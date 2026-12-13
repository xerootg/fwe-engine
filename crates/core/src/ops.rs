//! Deterministic reference elementwise and normalization math.

use core::fmt;

/// Computes RMS normalization into `output`, validating lengths and finite inputs.
pub fn rms_norm(
    input: &[f32],
    weight: &[f32],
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
        *dst = x * inv_rms * w;
    }
    Ok(())
}

/// Evaluates `SiLU(x) = x / (1 + exp(-x))`.
#[inline]
#[must_use]
pub fn silu(x: f32) -> f32 {
    x / (1.0_f32 + (-x).exp())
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
    fn swiglu_rejects_nan() {
        let mut out = [0.0_f32; 2];
        assert_eq!(
            swiglu(&[1.0, f32::NAN], &[1.0, 1.0], &mut out),
            Err(MathError::NonFiniteValue)
        );
    }
}
