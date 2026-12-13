//! Partial interleaved mRoPE (rotary position embeddings) matching Qwen3.8 (`qwen3_5_text`).

use core::fmt;

use crate::config::RopeSpec;

/// Three-axis position coordinates `[temporal, height, width]` for interleaved mRoPE.
///
/// For pure text decoding all three axes hold the same token position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MropePosition {
    axes: [u32; 3],
}

impl MropePosition {
    /// Text-only position where all three mRoPE axes equal `pos`.
    #[must_use]
    pub const fn text(pos: u32) -> Self {
        Self {
            axes: [pos, pos, pos],
        }
    }

    /// Explicit 3-axis `[t, h, w]` position for multimodal grids.
    #[must_use]
    pub const fn grid(t: u32, h: u32, w: u32) -> Self {
        Self { axes: [t, h, w] }
    }

    #[must_use]
    pub const fn axes(self) -> [u32; 3] {
        self.axes
    }
}

/// Precomputed inverse frequency table and axis mapping for one `RopeSpec`.
#[derive(Debug, Clone, PartialEq)]
pub struct RopeTable {
    rotary_dim: usize,
    inv_freq: Vec<f32>,
    axis_for_pair: Vec<u8>,
}

impl RopeTable {
    /// Builds the inverse-frequency and interleaved mRoPE axis map from a validated `RopeSpec`.
    #[must_use]
    pub fn from_spec(spec: RopeSpec) -> Self {
        let rotary_dim = spec.rotary_dim();
        let half = rotary_dim / 2;
        let theta = spec.theta();

        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            let exponent = (2 * i) as f64 / (rotary_dim as f64);
            inv_freq.push((1.0_f64 / theta.powf(exponent)) as f32);
        }

        // Matches `Qwen3_5TextRotaryEmbedding::recomposition_frequencies`:
        // start with axis 0 (T), overwrite indices 1, 4, 7, ... up to mrope_section[1]*3
        // with axis 1 (H), and indices 2, 5, 8, ... up to mrope_section[2]*3 with axis 2 (W).
        let mut axis_for_pair = vec![0_u8; half];
        if spec.interleaved() {
            let sections = spec.mrope_section();
            for (axis, offset) in [(1_u8, 1_usize), (2_u8, 2_usize)] {
                let limit = (sections[axis as usize] * 3).min(half);
                let mut idx = offset;
                while idx < limit {
                    axis_for_pair[idx] = axis;
                    idx += 3;
                }
            }
        }

        Self {
            rotary_dim,
            inv_freq,
            axis_for_pair,
        }
    }

    #[must_use]
    pub const fn rotary_dim(&self) -> usize {
        self.rotary_dim
    }

    #[must_use]
    pub fn inv_freq(&self) -> &[f32] {
        &self.inv_freq
    }

    /// Applies partial NeoX split-half rotary embeddings in-place to a single head vector.
    ///
    /// Elements `0..rotary_dim` are rotated in split halves (`i` paired with `i + rotary_dim/2`),
    /// while elements `rotary_dim..head.len()` pass through unchanged. Zero heap allocations.
    pub fn apply_head_in_place(
        &self,
        head: &mut [f32],
        position: MropePosition,
    ) -> Result<(), RopeError> {
        if head.len() < self.rotary_dim {
            return Err(RopeError::HeadTooShort {
                head_dim: head.len(),
                rotary_dim: self.rotary_dim,
            });
        }
        let half = self.rotary_dim / 2;
        let axes = position.axes();
        for i in 0..half {
            let x0 = head[i];
            let x1 = head[i + half];
            if !x0.is_finite() || !x1.is_finite() {
                return Err(RopeError::NonFiniteInput);
            }
            let pos = axes[usize::from(self.axis_for_pair[i])] as f32;
            let angle = pos * self.inv_freq[i];
            let (sin, cos) = angle.sin_cos();
            // Matches `(x * cos) + (rotate_half(x) * sin)` where rotate_half([x0, x1]) = [-x1, x0].
            head[i] = x0 * cos - x1 * sin;
            head[i + half] = x1 * cos + x0 * sin;
        }
        Ok(())
    }
}

/// Rotary embedding validation errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RopeError {
    HeadTooShort { head_dim: usize, rotary_dim: usize },
    NonFiniteInput,
}

impl fmt::Display for RopeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HeadTooShort {
                head_dim,
                rotary_dim,
            } => write!(
                f,
                "head_dim ({head_dim}) smaller than rotary_dim ({rotary_dim})"
            ),
            Self::NonFiniteInput => write!(f, "non-finite value in rotary head"),
        }
    }
}

impl std::error::Error for RopeError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;

    #[test]
    fn partial_rope_preserves_passthrough_tail_and_norm() -> Result<(), Box<dyn std::error::Error>>
    {
        let cfg = ModelConfig::qwen3_8_27b()?;
        let table = RopeTable::from_spec(cfg.rope());
        assert_eq!(table.rotary_dim(), 64);

        let mut head = vec![0.0_f32; cfg.attention().head_dim()];
        for (i, v) in head.iter_mut().enumerate() {
            *v = ((i as f32) + 1.0) * 0.05;
        }
        let orig_tail = head[64..].to_vec();
        let orig_rot_norm_sq: f32 = head[..64].iter().map(|v| v * v).sum();

        table.apply_head_in_place(&mut head, MropePosition::text(42))?;

        // Pass-through slice [64..256) must be bit-identical.
        assert_eq!(&head[64..], orig_tail.as_slice());

        // Rotation must preserve Euclidean norm of the rotary slice.
        let new_rot_norm_sq: f32 = head[..64].iter().map(|v| v * v).sum();
        assert!((orig_rot_norm_sq - new_rot_norm_sq).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn position_zero_is_identity() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = ModelConfig::qwen3_8_27b()?;
        let table = RopeTable::from_spec(cfg.rope());
        let orig: Vec<f32> = (0..256).map(|i| (i as f32) * 0.1 - 5.0).collect();
        let mut head = orig.clone();
        table.apply_head_in_place(&mut head, MropePosition::text(0))?;
        for (a, b) in orig.iter().zip(head.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        Ok(())
    }

    #[test]
    fn interleaved_mrope_uses_distinct_axes() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = ModelConfig::qwen3_8_27b()?;
        let table = RopeTable::from_spec(cfg.rope());
        let mut text_head = vec![1.0_f32; 256];
        let mut grid_head = vec![1.0_f32; 256];
        table.apply_head_in_place(&mut text_head, MropePosition::text(5))?;
        table.apply_head_in_place(&mut grid_head, MropePosition::grid(5, 10, 15))?;
        // Pair 0 uses axis 0 (T=5 in both), pair 1 uses axis 1 (H=5 vs H=10).
        assert_eq!(text_head[0].to_bits(), grid_head[0].to_bits());
        assert_ne!(text_head[1].to_bits(), grid_head[1].to_bits());
        Ok(())
    }
}
