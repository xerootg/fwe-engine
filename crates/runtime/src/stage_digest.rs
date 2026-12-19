//! Per-stage forward-pass FNV-1a digest contract for [`crate::runner::ModelRunner`]s.
//!
//! When enabled via [`StageDigest::set_stage_digests_enabled`], a runner records exact 64-bit
//! FNV-1a digests (with [`FORK_FNV_BASIS`]) over the IEEE-754 little-endian `f32` bytes of each
//! stage's output buffer into a pre-allocated table with zero hot-path heap allocations. When
//! disabled (the default), zero hashing work runs.

use core::fmt;

pub use fwe_core::digest::{
    FNV_PRIME_64, FORK_FNV_BASIS, fork_fnv1a64_bytes, fork_fnv1a64_f32, fork_fnv1a64_update_bytes,
    fork_fnv1a64_update_f32,
};

/// Named forward-pass checkpoint recorded by a [`StageDigest`] implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StageId {
    /// Post-embedding (or initialized multi-stream) hidden state at trunk entry.
    Embed,
    /// Trunk hidden state immediately after layer `layer`'s attention / linear-mixer residual.
    LayerAttn { layer: u16 },
    /// Trunk hidden state immediately after layer `layer`'s FFN / MoE residual.
    LayerFfn { layer: u16 },
    /// Post-output-norm (or collapsed output stream) hidden state entering the vocabulary head.
    FinalNorm,
    /// Projected trunk vocabulary logits.
    Logits,
    /// Projected Multi-Token Prediction draft-head vocabulary logits.
    MtpLogits,
}

impl fmt::Display for StageId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Embed => f.write_str("embed"),
            Self::LayerAttn { layer } => write!(f, "layer.{layer}.attn"),
            Self::LayerFfn { layer } => write!(f, "layer.{layer}.ffn"),
            Self::FinalNorm => f.write_str("final_norm"),
            Self::Logits => f.write_str("logits"),
            Self::MtpLogits => f.write_str("mtp.logits"),
        }
    }
}

/// Opt-in per-stage FNV-1a 64 digest inspection for model runners.
pub trait StageDigest {
    /// Enables or disables per-stage digest recording; disabling clears any previously recorded
    /// entries.
    fn set_stage_digests_enabled(&mut self, enabled: bool);

    /// Returns `true` when per-stage digest recording is enabled.
    fn stage_digests_enabled(&self) -> bool;

    /// Clears recorded stage digests without changing the enabled state.
    fn clear_stage_digests(&mut self);

    /// Digests `(StageId, u64)` recorded during the most recent committed pass while enabled, or
    /// `&[]` when disabled, cleared, reset, restored, swapped, or after a failed pass.
    fn stage_digests(&self) -> &[(StageId, u64)];
}
