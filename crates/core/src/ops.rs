//! Deterministic reference elementwise, normalization, and MTP fusion math.

use core::fmt;

/// Weight-offset convention for RMSNorm layers.
///
/// Raw Qwen3.5/3.8 checkpoints store zero-centered weights (`norm(x) * (1 + w)`), while
/// offline-packed hardware bundles and GGUF files pre-bake the `+1` offset into effective
/// weights (`norm(x) * w`). Requiring the convention explicitly prevents silent mismatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RmsNormConvention {
    /// Canonical effective weights (`x * inv_rms * w`).
    Effective,
    /// Raw checkpoint zero-centered weights (`x * inv_rms * (1.0 + w)`).
    ZeroCentered,
}

/// Computes standard RMS normalization (`x * inv_rms * weight`) into `output`.
pub fn rms_norm(
    input: &[f32],
    weight: &[f32],
    eps: f32,
    output: &mut [f32],
) -> Result<(), MathError> {
    rms_norm_with_convention(input, weight, RmsNormConvention::Effective, eps, output)
}

/// Computes Qwen3.5 zero-centered RMS normalization (`x * inv_rms * (1 + weight)`) into `output`.
pub fn rms_norm_zero_centered(
    input: &[f32],
    weight: &[f32],
    eps: f32,
    output: &mut [f32],
) -> Result<(), MathError> {
    rms_norm_with_convention(input, weight, RmsNormConvention::ZeroCentered, eps, output)
}

/// Computes RMS normalization using the caller-specified weight-offset convention.
pub fn rms_norm_with_convention(
    input: &[f32],
    weight: &[f32],
    convention: RmsNormConvention,
    eps: f32,
    output: &mut [f32],
) -> Result<(), MathError> {
    if input.is_empty() {
        return Err(MathError::EmptyInput);
    }
    if weight.len() != input.len() {
        return Err(MathError::LengthMismatch {
            expected: input.len(),
            actual: weight.len(),
        });
    }
    if output.len() != input.len() {
        return Err(MathError::LengthMismatch {
            expected: input.len(),
            actual: output.len(),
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
    // Compute sqrt in f64 before casting to f32 so large finite inputs (|x| > ~1.8e19)
    // do not overflow mean_sq to +inf and zero out inv_rms.
    let inv_rms = (1.0_f64 / (mean_sq + f64::from(eps)).sqrt()) as f32;
    let offset = match convention {
        RmsNormConvention::Effective => 0.0_f32,
        RmsNormConvention::ZeroCentered => 1.0_f32,
    };

    for ((&x, &w), dst) in input.iter().zip(weight.iter()).zip(output.iter_mut()) {
        if !w.is_finite() {
            return Err(MathError::NonFiniteValue);
        }
        let scale = offset + w;
        let scaled = (f64::from(x) * f64::from(inv_rms) * f64::from(scale)) as f32;
        if !scaled.is_finite() {
            return Err(MathError::NonFiniteValue);
        }
        *dst = scaled;
    }
    Ok(())
}

/// Activation applied to the output gate `z` inside Gated DeltaNet's gated RMSNorm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GdnOutputGateAct {
    /// Qwen3.5 / Qwen3.8 convention (`rms_norm(x) * silu(z)`).
    Silu,
    /// Qwen4 convention (`rms_norm(x) * sigmoid(z)`).
    Sigmoid,
}

/// Computes grouped RMS normalization over `groups` contiguous chunks of `input.len() / groups`
/// elements using the caller-specified weight-offset convention.
pub fn grouped_rms_norm_with_convention(
    input: &[f32],
    groups: usize,
    weight: &[f32],
    convention: RmsNormConvention,
    eps: f32,
    output: &mut [f32],
) -> Result<(), MathError> {
    if groups == 0 || input.is_empty() {
        return Err(MathError::EmptyInput);
    }
    if !input.len().is_multiple_of(groups) {
        return Err(MathError::LengthMismatch {
            expected: (input.len() / groups)
                .saturating_add(1)
                .saturating_mul(groups),
            actual: input.len(),
        });
    }
    if weight.len() != input.len() {
        return Err(MathError::LengthMismatch {
            expected: input.len(),
            actual: weight.len(),
        });
    }
    if output.len() != input.len() {
        return Err(MathError::LengthMismatch {
            expected: input.len(),
            actual: output.len(),
        });
    }
    let group_dim = input.len() / groups;
    for g in 0..groups {
        let base = g * group_dim;
        rms_norm_with_convention(
            &input[base..base + group_dim],
            &weight[base..base + group_dim],
            convention,
            eps,
            &mut output[base..base + group_dim],
        )?;
    }
    Ok(())
}

/// Computes grouped RMS normalization using effective weights (`norm(x) * w`) per group.
pub fn grouped_rms_norm(
    input: &[f32],
    groups: usize,
    weight: &[f32],
    eps: f32,
    output: &mut [f32],
) -> Result<(), MathError> {
    grouped_rms_norm_with_convention(
        input,
        groups,
        weight,
        RmsNormConvention::Effective,
        eps,
        output,
    )
}

/// Computes Qwen3.5 gated RMS normalization (`rms_norm(x, weight, eps) * silu(gate)`)
/// used at the output of each Gated DeltaNet value head (weights are 1-centered).
pub fn rms_norm_gated(
    input: &[f32],
    weight: &[f32],
    gate: &[f32],
    eps: f32,
    output: &mut [f32],
) -> Result<(), MathError> {
    rms_norm_gated_with_act(input, weight, gate, GdnOutputGateAct::Silu, eps, output)
}

/// Computes gated RMS normalization using the caller-specified gate activation (`Silu` or `Sigmoid`).
pub fn rms_norm_gated_with_act(
    input: &[f32],
    weight: &[f32],
    gate: &[f32],
    gate_act: GdnOutputGateAct,
    eps: f32,
    output: &mut [f32],
) -> Result<(), MathError> {
    if gate.len() != input.len() {
        return Err(MathError::LengthMismatch {
            expected: input.len(),
            actual: gate.len(),
        });
    }
    for &g in gate {
        if !g.is_finite() {
            return Err(MathError::NonFiniteValue);
        }
    }
    rms_norm(input, weight, eps, output)?;
    match gate_act {
        GdnOutputGateAct::Silu => {
            for (dst, &g) in output.iter_mut().zip(gate.iter()) {
                *dst *= silu(g);
            }
        }
        GdnOutputGateAct::Sigmoid => {
            for (dst, &g) in output.iter_mut().zip(gate.iter()) {
                *dst *= sigmoid(g);
            }
        }
    }
    Ok(())
}

/// Computes L2 normalization (`x / sqrt(sum(x^2) + eps)`) into `output`.
pub fn l2_norm(input: &[f32], eps: f32, output: &mut [f32]) -> Result<(), MathError> {
    if input.is_empty() {
        return Err(MathError::EmptyInput);
    }
    if output.len() != input.len() {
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
    let inv_norm = 1.0_f64 / (sum_sq + f64::from(eps)).sqrt();
    for (&x, dst) in input.iter().zip(output.iter_mut()) {
        *dst = (f64::from(x) * inv_norm) as f32;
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

/// Evaluates numerically stable `softplus(x) = ln(1 + exp(x))` in `f32`.
#[inline]
#[must_use]
pub fn softplus(x: f32) -> f32 {
    softplus_f64(f64::from(x)) as f32
}

/// Evaluates numerically stable `softplus(x) = ln(1 + exp(x))` in `f64`.
#[inline]
#[must_use]
pub fn softplus_f64(x: f64) -> f64 {
    if x > 40.0 {
        x
    } else if x < -40.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

/// Evaluates elementwise `SwiGLU(gate, up) = SiLU(gate) * up` into `output`.
pub fn swiglu(gate: &[f32], up: &[f32], output: &mut [f32]) -> Result<(), MathError> {
    if gate.is_empty() {
        return Err(MathError::EmptyInput);
    }
    if up.len() != gate.len() {
        return Err(MathError::LengthMismatch {
            expected: gate.len(),
            actual: up.len(),
        });
    }
    if output.len() != gate.len() {
        return Err(MathError::LengthMismatch {
            expected: gate.len(),
            actual: output.len(),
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
#[allow(clippy::too_many_arguments)]
pub fn mtp_fuse_inputs(
    token_embed: &[f32],
    hidden_state: &[f32],
    enorm_weight: &[f32],
    hnorm_weight: &[f32],
    norm_convention: RmsNormConvention,
    eps: f32,
    fused_output: &mut [f32],
) -> Result<(), MathError> {
    let n = token_embed.len();
    if n == 0 {
        return Err(MathError::EmptyInput);
    }
    if hidden_state.len() != n {
        return Err(MathError::LengthMismatch {
            expected: n,
            actual: hidden_state.len(),
        });
    }
    if enorm_weight.len() != n {
        return Err(MathError::LengthMismatch {
            expected: n,
            actual: enorm_weight.len(),
        });
    }
    if hnorm_weight.len() != n {
        return Err(MathError::LengthMismatch {
            expected: n,
            actual: hnorm_weight.len(),
        });
    }
    if fused_output.len() != n * 2 {
        return Err(MathError::LengthMismatch {
            expected: n * 2,
            actual: fused_output.len(),
        });
    }
    let (e_dst, h_dst) = fused_output.split_at_mut(n);
    rms_norm_with_convention(token_embed, enorm_weight, norm_convention, eps, e_dst)?;
    rms_norm_with_convention(hidden_state, hnorm_weight, norm_convention, eps, h_dst)?;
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
    fn rms_norm_and_l2_norm_survive_large_finite_inputs() -> Result<(), MathError> {
        let input = [3.0e20_f32, 4.0e20];
        let weight = [1.0_f32; 2];
        let mut out = [0.0_f32; 2];
        rms_norm(&input, &weight, 1e-6, &mut out)?;
        let mean_sq = (out[0] * out[0] + out[1] * out[1]) / 2.0;
        assert!((mean_sq - 1.0).abs() < 1e-5);

        l2_norm(&input, 1e-6, &mut out)?;
        assert!((out[0] - 0.6).abs() < 1e-5);
        assert!((out[1] - 0.8).abs() < 1e-5);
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
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 0.0);
        Ok(())
    }

    #[test]
    fn mtp_fuse_concatenates_enorm_then_hnorm_for_zero_centered_weights() -> Result<(), MathError> {
        let e = [1.0_f32, 0.0];
        let h = [0.0_f32, 2.0];
        let ew = [0.0_f32, 0.0];
        let hw = [0.0_f32, 0.0];
        let mut fused = [0.0_f32; 4];
        mtp_fuse_inputs(
            &e,
            &h,
            &ew,
            &hw,
            RmsNormConvention::ZeroCentered,
            1e-6,
            &mut fused,
        )?;
        assert!(fused[0] > 1.0);
        assert_eq!(fused[1], 0.0);
        assert_eq!(fused[2], 0.0);
        assert!(fused[3] > 1.0);
        Ok(())
    }

    #[test]
    fn length_mismatch_reports_offending_longer_slice() {
        let input = [1.0_f32; 4];
        let weight = [1.0_f32; 4];
        let mut out = [0.0_f32; 8];
        assert_eq!(
            rms_norm(&input, &weight, 1e-6, &mut out),
            Err(MathError::LengthMismatch {
                expected: 4,
                actual: 8
            })
        );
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
