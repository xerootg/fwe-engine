//! Heap-boxed hybrid KV + Gated DeltaNet state cache for Qwen3.8 inference.
//!
//! Only `LayerKind::FullAttention` layers (16 of 64 in Qwen3.8-27B) allocate token-indexed
//! KV buffers; `LayerKind::LinearAttention` layers (48 of 64) allocate fixed-size recurrent
//! and short-convolution state regardless of context length.

use core::fmt;

use fwe_core::attention::{AttentionError, KvCacheView};
use fwe_core::config::{AttentionSpec, LayerIndex, LayerKind, ModelConfig};
use fwe_core::gdn::{GdnError, GdnLayerState};

/// Pre-allocated KV cache buffer for one full-attention layer up to `max_seq_len`.
#[derive(Debug, Clone)]
pub struct LayerKvBuffer {
    spec: AttentionSpec,
    max_seq_len: usize,
    seq_len: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl LayerKvBuffer {
    /// Allocates a zeroed KV cache for `max_seq_len` tokens using checked arithmetic.
    pub fn new(spec: AttentionSpec, max_seq_len: usize) -> Result<Self, CacheError> {
        if max_seq_len == 0 {
            return Err(CacheError::ZeroMaxSeqLen);
        }
        let elems = max_seq_len
            .checked_mul(spec.num_key_value_heads())
            .and_then(|v| v.checked_mul(spec.head_dim()))
            .ok_or(CacheError::CapacityOverflow)?;
        Ok(Self {
            spec,
            max_seq_len,
            seq_len: 0,
            keys: vec![0.0_f32; elems],
            values: vec![0.0_f32; elems],
        })
    }

    #[must_use]
    pub const fn spec(&self) -> AttentionSpec {
        self.spec
    }

    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Resets the KV cursor to zero without reallocating.
    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    /// Rewinds the KV cursor to `new_seq_len <= self.seq_len` (e.g. after rejecting draft tokens).
    pub fn rollback_to(&mut self, new_seq_len: usize) -> Result<(), CacheError> {
        if new_seq_len > self.seq_len {
            return Err(CacheError::InvalidRollback {
                target: new_seq_len,
                current: self.seq_len,
            });
        }
        self.seq_len = new_seq_len;
        Ok(())
    }

    /// Appends one token's projected K and V vectors (`num_kv_heads * head_dim` each),
    /// rejecting non-finite inputs before mutating state.
    pub fn append_token(&mut self, key: &[f32], value: &[f32]) -> Result<usize, CacheError> {
        if self.seq_len >= self.max_seq_len {
            return Err(CacheError::SequenceFull {
                max_seq_len: self.max_seq_len,
            });
        }
        let token_stride = self.spec.num_key_value_heads() * self.spec.head_dim();
        if key.len() != token_stride {
            return Err(CacheError::TokenSliceMismatch {
                expected: token_stride,
                actual: key.len(),
            });
        }
        if value.len() != token_stride {
            return Err(CacheError::TokenSliceMismatch {
                expected: token_stride,
                actual: value.len(),
            });
        }
        if !key.iter().all(|v| v.is_finite()) || !value.iter().all(|v| v.is_finite()) {
            return Err(CacheError::NonFiniteValue);
        }
        let base = self.seq_len * token_stride;
        self.keys[base..base + token_stride].copy_from_slice(key);
        self.values[base..base + token_stride].copy_from_slice(value);
        self.seq_len += 1;
        Ok(self.seq_len)
    }

    /// Returns a validated `KvCacheView` covering all `seq_len` currently cached tokens.
    pub fn as_view(&self) -> Result<KvCacheView<'_>, CacheError> {
        let used = self.seq_len * self.spec.num_key_value_heads() * self.spec.head_dim();
        KvCacheView::new(
            self.spec,
            &self.keys[..used],
            &self.values[..used],
            self.seq_len,
        )
        .map_err(CacheError::Attention)
    }
}

/// Per-layer state slot matching `ModelConfig::layer_kinds()`.
#[derive(Debug, Clone)]
pub enum LayerStateSlot {
    FullAttention(LayerKvBuffer),
    LinearAttention(Box<GdnLayerState>),
}

/// Heap-boxed hybrid state stack across all trunk layers plus the optional MTP draft layer.
///
/// Mutable per-layer access is restricted to `fwe-runtime` so external callers cannot
/// desynchronize `trunk_position` from individual KV/GDN states.
#[derive(Debug)]
pub struct HybridLayerCache {
    max_seq_len: usize,
    trunk_position: usize,
    poisoned: bool,
    layers: Vec<LayerStateSlot>,
    mtp_kv: Option<LayerKvBuffer>,
}

impl HybridLayerCache {
    /// Pre-allocates all trunk and MTP layer states on the heap for `max_seq_len`.
    pub fn new_boxed(model: &ModelConfig, max_seq_len: usize) -> Result<Box<Self>, CacheError> {
        if max_seq_len == 0 {
            return Err(CacheError::ZeroMaxSeqLen);
        }
        if max_seq_len > model.max_position_embeddings() {
            return Err(CacheError::ExceedsModelContext {
                requested: max_seq_len,
                max_position_embeddings: model.max_position_embeddings(),
            });
        }
        let mtp_layers = model.mtp().num_hidden_layers();
        if mtp_layers > 1 {
            return Err(CacheError::UnsupportedMtpDepth { count: mtp_layers });
        }

        let mut layers = Vec::with_capacity(model.num_layers());
        for &kind in model.layer_kinds() {
            match kind {
                LayerKind::FullAttention => {
                    layers.push(LayerStateSlot::FullAttention(LayerKvBuffer::new(
                        model.attention(),
                        max_seq_len,
                    )?));
                }
                LayerKind::LinearAttention => {
                    layers.push(LayerStateSlot::LinearAttention(
                        GdnLayerState::new_boxed(model.linear_attention())
                            .map_err(CacheError::Gdn)?,
                    ));
                }
            }
        }
        let mtp_kv = if mtp_layers == 1 {
            Some(LayerKvBuffer::new(model.attention(), max_seq_len)?)
        } else {
            None
        };
        Ok(Box::new(Self {
            max_seq_len,
            trunk_position: 0,
            poisoned: false,
            layers,
            mtp_kv,
        }))
    }

    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Number of trunk tokens processed since creation or last `reset()`.
    #[must_use]
    pub const fn trunk_position(&self) -> usize {
        self.trunk_position
    }

    /// True if a prior mid-pass error left layer caches potentially inconsistent until `reset()`.
    #[must_use]
    pub const fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Read-only view of one trunk layer's state slot.
    #[must_use]
    pub fn layer(&self, index: LayerIndex) -> Option<&LayerStateSlot> {
        self.layers.get(index.get())
    }

    /// Current MTP draft KV sequence length, or `None` when MTP is disabled.
    #[must_use]
    pub fn mtp_seq_len(&self) -> Option<usize> {
        self.mtp_kv.as_ref().map(LayerKvBuffer::seq_len)
    }

    /// Rewinds the MTP KV cache to `new_seq_len` (e.g. after rejecting speculative drafts).
    pub fn rollback_mtp_to(&mut self, new_seq_len: usize) -> Result<(), CacheError> {
        let mtp = self.mtp_kv.as_mut().ok_or(CacheError::MtpNotConfigured)?;
        mtp.rollback_to(new_seq_len)
    }

    /// Resets all trunk KV buffers, GDN recurrent/conv states, MTP KV state, and clears poison.
    pub fn reset(&mut self) {
        self.trunk_position = 0;
        self.poisoned = false;
        for slot in &mut self.layers {
            match slot {
                LayerStateSlot::FullAttention(kv) => kv.reset(),
                LayerStateSlot::LinearAttention(gdn) => gdn.reset(),
            }
        }
        if let Some(mtp) = &mut self.mtp_kv {
            mtp.reset();
        }
    }

    pub(crate) fn check_healthy(&self) -> Result<(), CacheError> {
        if self.poisoned {
            Err(CacheError::Poisoned)
        } else {
            Ok(())
        }
    }

    pub(crate) fn mark_poisoned(&mut self) {
        self.poisoned = true;
    }

    pub(crate) fn advance_trunk_position(&mut self, count: usize) -> Result<(), CacheError> {
        let next = self
            .trunk_position
            .checked_add(count)
            .ok_or(CacheError::CapacityOverflow)?;
        if next > self.max_seq_len {
            return Err(CacheError::SequenceFull {
                max_seq_len: self.max_seq_len,
            });
        }
        self.trunk_position = next;
        Ok(())
    }

    pub(crate) fn layer_mut(&mut self, index: LayerIndex) -> Option<&mut LayerStateSlot> {
        self.layers.get_mut(index.get())
    }

    pub(crate) fn mtp_kv_mut(&mut self) -> Option<&mut LayerKvBuffer> {
        self.mtp_kv.as_mut()
    }
}

/// Errors returned by hybrid KV/GDN cache allocation and updates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheError {
    ZeroMaxSeqLen,
    CapacityOverflow,
    UnsupportedMtpDepth {
        count: usize,
    },
    MtpNotConfigured,
    Poisoned,
    NonFiniteValue,
    ExceedsModelContext {
        requested: usize,
        max_position_embeddings: usize,
    },
    SequenceFull {
        max_seq_len: usize,
    },
    InvalidRollback {
        target: usize,
        current: usize,
    },
    TokenSliceMismatch {
        expected: usize,
        actual: usize,
    },
    Attention(AttentionError),
    Gdn(GdnError),
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroMaxSeqLen => write!(f, "max_seq_len must be > 0"),
            Self::CapacityOverflow => write!(f, "cache size arithmetic overflow"),
            Self::UnsupportedMtpDepth { count } => {
                write!(f, "unsupported MTP layer count {count} (supported: 0 or 1)")
            }
            Self::MtpNotConfigured => write!(f, "MTP KV cache is not configured"),
            Self::Poisoned => {
                write!(
                    f,
                    "hybrid cache poisoned by a prior mid-pass error; call reset()"
                )
            }
            Self::NonFiniteValue => write!(f, "non-finite value rejected before KV append"),
            Self::ExceedsModelContext {
                requested,
                max_position_embeddings,
            } => write!(
                f,
                "max_seq_len ({requested}) exceeds model max_position_embeddings ({max_position_embeddings})"
            ),
            Self::SequenceFull { max_seq_len } => {
                write!(f, "KV cache is full (max_seq_len={max_seq_len})")
            }
            Self::InvalidRollback { target, current } => {
                write!(f, "cannot roll back KV cache from {current} to {target}")
            }
            Self::TokenSliceMismatch { expected, actual } => {
                write!(
                    f,
                    "KV token slice mismatch: expected {expected}, got {actual}"
                )
            }
            Self::Attention(err) => write!(f, "attention cache view error: {err}"),
            Self::Gdn(err) => write!(f, "GDN state error: {err}"),
        }
    }
}

impl std::error::Error for CacheError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_cache_allocates_qwen3_8_27b_safely_on_heap() -> Result<(), Box<dyn std::error::Error>>
    {
        let model = ModelConfig::qwen3_8_27b()?;
        let mut cache = HybridLayerCache::new_boxed(&model, 256)?;
        assert_eq!(cache.num_layers(), 64);
        assert_eq!(cache.trunk_position(), 0);
        assert_eq!(cache.mtp_seq_len(), Some(0));
        assert!(!cache.is_poisoned());
        cache.reset();
        Ok(())
    }

    #[test]
    fn kv_buffer_rejects_non_finite_without_advancing_seq_len()
    -> Result<(), Box<dyn std::error::Error>> {
        let spec = AttentionSpec::new(2, 1, 4, true)?;
        let mut kv = LayerKvBuffer::new(spec, 4)?;
        let good = [1.0_f32; 4];
        let bad = [1.0_f32, f32::NAN, 0.0, 0.0];
        assert_eq!(
            kv.append_token(&good, &bad),
            Err(CacheError::NonFiniteValue)
        );
        assert_eq!(kv.seq_len(), 0);
        Ok(())
    }
}
