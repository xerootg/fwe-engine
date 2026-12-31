//! Heap-boxed hybrid KV + Gated DeltaNet state cache for Qwen3.8 inference.
//!
//! Only `LayerKind::FullAttention` layers (16 of 64 in Qwen3.8-27B) allocate token-indexed
//! KV buffers; `LayerKind::LinearAttention` layers (48 of 64) allocate fixed-size recurrent
//! and short-convolution state regardless of context length.

use core::fmt;
use core::sync::atomic::{AtomicU64, Ordering};

use fwe_core::attention::{AttentionError, KvCacheView, KvPrecision};
use fwe_core::elastic::{ElasticAllocError, ElasticAllocator, ElasticSlice};

static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);
use fwe_core::config::{AttentionSpec, LayerIndex, LayerKind, ModelConfig};
use fwe_core::gdn::{GdnError, GdnLayerState};
use fwe_core::quant::{Q8_0_BLOCK_BYTES, QK8_0, f32_to_f16, quantize_q8_0_block};

use crate::state_io::{HashingReader, HashingWriter};

/// Maximum finite magnitude representable in IEEE-754 binary16.
const F16_MAX_FINITE: f32 = 65_504.0;
/// Maximum finite magnitude representable in a `Q8_0` block without f16 scale overflow.
const Q8_0_MAX_FINITE: f32 = F16_MAX_FINITE * 127.0;

#[derive(Debug)]
enum KvBacking {
    F32 {
        keys: Box<dyn ElasticSlice<f32>>,
        values: Box<dyn ElasticSlice<f32>>,
    },
    F16 {
        keys: Box<dyn ElasticSlice<u16>>,
        values: Box<dyn ElasticSlice<u16>>,
    },
    Q8_0 {
        keys: Box<dyn ElasticSlice<u8>>,
        values: Box<dyn ElasticSlice<u8>>,
    },
}

/// Pre-allocated KV cache buffer for one full-attention layer up to `max_seq_len`.
///
/// The backing storage is elastic: an allocator decides whether the whole `max_seq_len`
/// span is committed up front (the default eager allocator, matching the historical
/// behavior) or committed per token through [`Self::reserve_tokens`] as the sequence
/// grows. Newly committed tokens read as zero, and a shrink past them releases their
/// backing; the visible `[0..seq_len]` window never changes meaning.
#[derive(Debug)]
pub struct LayerKvBuffer {
    spec: AttentionSpec,
    precision: KvPrecision,
    max_seq_len: usize,
    seq_len: usize,
    backing: KvBacking,
}

impl LayerKvBuffer {
    /// Allocates a zeroed KV cache for `max_seq_len` tokens at `precision` using checked arithmetic.
    pub fn new(
        spec: AttentionSpec,
        max_seq_len: usize,
        precision: KvPrecision,
    ) -> Result<Self, CacheError> {
        Self::new_with_allocator(
            spec,
            max_seq_len,
            precision,
            &fwe_core::elastic::EagerHeapAllocator,
        )
    }

    /// Allocates the KV cache over `allocator`'s backing. The whole `max_seq_len` capacity
    /// is reserved; the allocator decides how much of it is committed now (the eager
    /// allocator commits everything, elastic allocators start empty and grow through
    /// [`Self::reserve_tokens`] and the auto-commit inside [`Self::append_token`]).
    pub fn new_with_allocator(
        spec: AttentionSpec,
        max_seq_len: usize,
        precision: KvPrecision,
        allocator: &dyn ElasticAllocator,
    ) -> Result<Self, CacheError> {
        if max_seq_len == 0 {
            return Err(CacheError::ZeroMaxSeqLen);
        }
        let kv_heads = spec.num_key_value_heads();
        let backing = match precision {
            KvPrecision::F32 => {
                let elems = max_seq_len
                    .checked_mul(kv_heads)
                    .and_then(|v| v.checked_mul(spec.head_dim()))
                    .ok_or(CacheError::CapacityOverflow)?;
                KvBacking::F32 {
                    keys: allocator.alloc_f32(elems, 0).map_err(CacheError::Elastic)?,
                    values: allocator.alloc_f32(elems, 0).map_err(CacheError::Elastic)?,
                }
            }
            KvPrecision::F16 => {
                let elems = max_seq_len
                    .checked_mul(kv_heads)
                    .and_then(|v| v.checked_mul(spec.head_dim()))
                    .ok_or(CacheError::CapacityOverflow)?;
                KvBacking::F16 {
                    keys: allocator.alloc_u16(elems, 0).map_err(CacheError::Elastic)?,
                    values: allocator.alloc_u16(elems, 0).map_err(CacheError::Elastic)?,
                }
            }
            KvPrecision::Q8_0 => {
                let head_bytes = precision
                    .head_bytes(spec.head_dim())
                    .map_err(CacheError::Attention)?;
                let total_bytes = max_seq_len
                    .checked_mul(kv_heads)
                    .and_then(|v| v.checked_mul(head_bytes))
                    .ok_or(CacheError::CapacityOverflow)?;
                KvBacking::Q8_0 {
                    keys: allocator
                        .alloc_u8(total_bytes, 0)
                        .map_err(CacheError::Elastic)?,
                    values: allocator
                        .alloc_u8(total_bytes, 0)
                        .map_err(CacheError::Elastic)?,
                }
            }
        };
        Ok(Self {
            spec,
            precision,
            max_seq_len,
            seq_len: 0,
            backing,
        })
    }

    #[must_use]
    pub const fn spec(&self) -> AttentionSpec {
        self.spec
    }

    #[must_use]
    pub const fn precision(&self) -> KvPrecision {
        self.precision
    }

    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Bytes physically backing both key and value buffers right now: the committed
    /// span, not the reserved capacity (identical for the eager allocator).
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        self.committed_bytes()
    }

    /// Bytes physically backing the committed key and value windows.
    #[must_use]
    pub fn committed_bytes(&self) -> usize {
        match &self.backing {
            KvBacking::F32 { keys, values } => keys
                .committed_bytes()
                .saturating_add(values.committed_bytes()),
            KvBacking::F16 { keys, values } => keys
                .committed_bytes()
                .saturating_add(values.committed_bytes()),
            KvBacking::Q8_0 { keys, values } => keys
                .committed_bytes()
                .saturating_add(values.committed_bytes()),
        }
    }

    /// Exact per-token byte cost of both key and value buffers at this buffer's precision.
    #[must_use]
    pub fn bytes_per_token(&self) -> usize {
        let token_stride = self.spec.num_key_value_heads() * self.spec.head_dim();
        let per_token = match self.precision {
            KvPrecision::F32 => token_stride * 4,
            KvPrecision::F16 => token_stride * 2,
            KvPrecision::Q8_0 => (token_stride / QK8_0) * Q8_0_BLOCK_BYTES,
        };
        per_token.saturating_mul(2)
    }

    /// Committed storage units per token for ONE buffer: elements for the `f32`/`f16`
    /// slices, bytes for the `Q8_0` byte slices.
    fn elems_per_token(&self) -> usize {
        let token_stride = self.spec.num_key_value_heads() * self.spec.head_dim();
        match self.precision {
            KvPrecision::F32 | KvPrecision::F16 => token_stride,
            KvPrecision::Q8_0 => (token_stride / QK8_0) * Q8_0_BLOCK_BYTES,
        }
    }

    /// Commits physical backing for at least `target_tokens` tokens of both buffers.
    /// Idempotent below the committed length; fails when `target_tokens > max_seq_len`.
    pub fn reserve_tokens(&mut self, target_tokens: usize) -> Result<(), CacheError> {
        if target_tokens > self.max_seq_len {
            return Err(CacheError::SequenceFull {
                max_seq_len: self.max_seq_len,
            });
        }
        let per_token = self.elems_per_token();
        let elems = target_tokens.saturating_mul(per_token);
        match &mut self.backing {
            KvBacking::F32 { keys, values } => {
                keys.commit_to(elems).map_err(CacheError::Elastic)?;
                values.commit_to(elems).map_err(CacheError::Elastic)?;
            }
            KvBacking::F16 { keys, values } => {
                keys.commit_to(elems).map_err(CacheError::Elastic)?;
                values.commit_to(elems).map_err(CacheError::Elastic)?;
            }
            KvBacking::Q8_0 { keys, values } => {
                keys.commit_to(elems).map_err(CacheError::Elastic)?;
                values.commit_to(elems).map_err(CacheError::Elastic)?;
            }
        }
        Ok(())
    }

    /// Releases backing for tokens past `keep_tokens`, never touching the active
    /// `[0..seq_len]` window: `keep_tokens` is clamped up to `seq_len` and down to
    /// `max_seq_len` before shrinking.
    pub fn shrink_tokens(&mut self, keep_tokens: usize) -> Result<(), CacheError> {
        let keep = keep_tokens.max(self.seq_len).min(self.max_seq_len);
        let per_token = self.elems_per_token();
        let elems = keep.saturating_mul(per_token);
        match &mut self.backing {
            KvBacking::F32 { keys, values } => {
                keys.shrink_to(elems).map_err(CacheError::Elastic)?;
                values.shrink_to(elems).map_err(CacheError::Elastic)?;
            }
            KvBacking::F16 { keys, values } => {
                keys.shrink_to(elems).map_err(CacheError::Elastic)?;
                values.shrink_to(elems).map_err(CacheError::Elastic)?;
            }
            KvBacking::Q8_0 { keys, values } => {
                keys.shrink_to(elems).map_err(CacheError::Elastic)?;
                values.shrink_to(elems).map_err(CacheError::Elastic)?;
            }
        }
        Ok(())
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
        // Auto-commit: the token's backing exists before any write touches it.
        self.reserve_tokens(self.seq_len + 1)?;
        match &mut self.backing {
            KvBacking::F32 { keys, values } => {
                let base = self.seq_len * token_stride;
                let keys = keys.as_mut_slice();
                let values = values.as_mut_slice();
                keys[base..base + token_stride].copy_from_slice(key);
                values[base..base + token_stride].copy_from_slice(value);
            }
            KvBacking::F16 { keys, values } => {
                let base = self.seq_len * token_stride;
                let keys = keys.as_mut_slice();
                let values = values.as_mut_slice();
                for (dst, &src) in keys[base..base + token_stride].iter_mut().zip(key.iter()) {
                    *dst = f32_to_f16(src.clamp(-F16_MAX_FINITE, F16_MAX_FINITE));
                }
                for (dst, &src) in values[base..base + token_stride]
                    .iter_mut()
                    .zip(value.iter())
                {
                    *dst = f32_to_f16(src.clamp(-F16_MAX_FINITE, F16_MAX_FINITE));
                }
            }
            KvBacking::Q8_0 { keys, values } => {
                let blocks_per_token = token_stride / QK8_0;
                let token_bytes = blocks_per_token * Q8_0_BLOCK_BYTES;
                let base = self.seq_len * token_bytes;
                let keys = keys.as_mut_slice();
                let values = values.as_mut_slice();
                let mut clamped_k = [0.0_f32; QK8_0];
                let mut clamped_v = [0.0_f32; QK8_0];
                for b in 0..blocks_per_token {
                    let src_range = b * QK8_0..(b + 1) * QK8_0;
                    let dst_range = base + b * Q8_0_BLOCK_BYTES..base + (b + 1) * Q8_0_BLOCK_BYTES;
                    for (dst, &v) in clamped_k.iter_mut().zip(&key[src_range.clone()]) {
                        *dst = v.clamp(-Q8_0_MAX_FINITE, Q8_0_MAX_FINITE);
                    }
                    for (dst, &v) in clamped_v.iter_mut().zip(&value[src_range]) {
                        *dst = v.clamp(-Q8_0_MAX_FINITE, Q8_0_MAX_FINITE);
                    }
                    quantize_q8_0_block(&clamped_k, &mut keys[dst_range.clone()])
                        .map_err(|_| CacheError::NonFiniteValue)?;
                    quantize_q8_0_block(&clamped_v, &mut values[dst_range])
                        .map_err(|_| CacheError::NonFiniteValue)?;
                }
            }
        }
        self.seq_len += 1;
        Ok(self.seq_len)
    }

    /// Exact byte count [`Self::write_active`] emits: the active `[0..seq_len]` window of both
    /// the key and the value buffer at this buffer's precision.
    #[must_use]
    pub fn active_bytes(&self) -> usize {
        let token_stride = self.spec.num_key_value_heads() * self.spec.head_dim();
        let per_token = match self.precision {
            KvPrecision::F32 => token_stride * 4,
            KvPrecision::F16 => token_stride * 2,
            KvPrecision::Q8_0 => (token_stride / QK8_0) * Q8_0_BLOCK_BYTES,
        };
        self.seq_len
            .checked_mul(per_token)
            .map_or(usize::MAX, |keys| keys.saturating_mul(2))
    }

    /// Streams the active `[0..seq_len]` key and value windows to `w` in little-endian
    /// encoding (`f32` values, `u16` f16 halves, or raw quantized blocks, keys then values).
    pub(crate) fn write_active(&self, w: &mut HashingWriter<'_>) -> std::io::Result<()> {
        let token_stride = self.spec.num_key_value_heads() * self.spec.head_dim();
        match &self.backing {
            KvBacking::F32 { keys, values } => {
                let used = self.seq_len * token_stride;
                w.f32_slice(&keys.as_slice()[..used])?;
                w.f32_slice(&values.as_slice()[..used])?;
            }
            KvBacking::F16 { keys, values } => {
                let used = self.seq_len * token_stride;
                w.u16_slice(&keys.as_slice()[..used])?;
                w.u16_slice(&values.as_slice()[..used])?;
            }
            KvBacking::Q8_0 { keys, values } => {
                let token_bytes = (token_stride / QK8_0) * Q8_0_BLOCK_BYTES;
                let used = self.seq_len * token_bytes;
                w.bytes(&keys.as_slice()[..used])?;
                w.bytes(&values.as_slice()[..used])?;
            }
        }
        Ok(())
    }

    /// Restores the active window to `seq_len` tokens from `r` (the encoding
    /// [`Self::write_active`] emits), validating `seq_len` and every value before committing:
    /// `f32` and f16 halves must be finite, and each 34-byte `Q8_0` block must carry a finite
    /// f16 scale (`(scale_bits & 0x7c00) != 0x7c00`).
    pub(crate) fn read_active(
        &mut self,
        r: &mut HashingReader<'_>,
        seq_len: usize,
    ) -> Result<(), CacheError> {
        if seq_len > self.max_seq_len {
            return Err(CacheError::SequenceFull {
                max_seq_len: self.max_seq_len,
            });
        }
        let token_stride = self.spec.num_key_value_heads() * self.spec.head_dim();
        let f16_finite = |h: u16| (h & 0x7c00) != 0x7c00;
        // Auto-commit: the restored window's backing exists before any byte lands in it.
        self.reserve_tokens(seq_len)?;
        match &mut self.backing {
            KvBacking::F32 { keys, values } => {
                let used = seq_len * token_stride;
                r.f32_slice_finite(&mut keys.as_mut_slice()[..used])?;
                r.f32_slice_finite(&mut values.as_mut_slice()[..used])?;
            }
            KvBacking::F16 { keys, values } => {
                let used = seq_len * token_stride;
                let keys = keys.as_mut_slice();
                r.u16_slice(&mut keys[..used])?;
                if !keys[..used].iter().all(|&h| f16_finite(h)) {
                    return Err(CacheError::NonFiniteValue);
                }
                let values = values.as_mut_slice();
                r.u16_slice(&mut values[..used])?;
                if !values[..used].iter().all(|&h| f16_finite(h)) {
                    return Err(CacheError::NonFiniteValue);
                }
            }
            KvBacking::Q8_0 { keys, values } => {
                let token_bytes = (token_stride / QK8_0) * Q8_0_BLOCK_BYTES;
                let used = seq_len * token_bytes;
                let keys = keys.as_mut_slice();
                r.read_into(&mut keys[..used])?;
                let values = values.as_mut_slice();
                r.read_into(&mut values[..used])?;
                for start in (0..used).step_by(Q8_0_BLOCK_BYTES) {
                    let scale_bits = u16::from_le_bytes([keys[start], keys[start + 1]]);
                    if !f16_finite(scale_bits) {
                        return Err(CacheError::NonFiniteValue);
                    }
                }
                for start in (0..used).step_by(Q8_0_BLOCK_BYTES) {
                    let scale_bits = u16::from_le_bytes([values[start], values[start + 1]]);
                    if !f16_finite(scale_bits) {
                        return Err(CacheError::NonFiniteValue);
                    }
                }
            }
        }
        self.seq_len = seq_len;
        Ok(())
    }

    /// Returns a validated `KvCacheView` covering all `seq_len` currently cached tokens.
    pub fn as_view(&self) -> Result<KvCacheView<'_>, CacheError> {
        let token_stride = self.spec.num_key_value_heads() * self.spec.head_dim();
        match &self.backing {
            KvBacking::F32 { keys, values } => {
                let used = self.seq_len * token_stride;
                KvCacheView::new(
                    self.spec,
                    &keys.as_slice()[..used],
                    &values.as_slice()[..used],
                    self.seq_len,
                )
            }
            KvBacking::F16 { keys, values } => {
                let used = self.seq_len * token_stride;
                KvCacheView::new_f16(
                    self.spec,
                    &keys.as_slice()[..used],
                    &values.as_slice()[..used],
                    self.seq_len,
                )
            }
            KvBacking::Q8_0 { keys, values } => {
                let token_bytes = (token_stride / QK8_0) * Q8_0_BLOCK_BYTES;
                let used = self.seq_len * token_bytes;
                KvCacheView::new_q8_0(
                    self.spec,
                    &keys.as_slice()[..used],
                    &values.as_slice()[..used],
                    self.seq_len,
                )
            }
        }
        .map_err(CacheError::Attention)
    }
}

/// Per-layer state slot matching `ModelConfig::layer_kinds()`.
#[derive(Debug)]
pub enum LayerStateSlot {
    FullAttention(LayerKvBuffer),
    LinearAttention(Box<GdnLayerState>),
}

/// Host-resident per-sequence layer cache stack managed inside a [`crate::seq_state::SeqState`].
///
/// Implementations own their snapshot provenance, generation/staleness, and geometry validation,
/// so [`Self::capture_trunk_snapshot`] and [`Self::restore_trunk`] carry no default bodies.
pub trait LayerCache {
    /// Pre-allocated rollback buffer paired with this cache type.
    type Snapshot;

    /// Error returned by rollback and snapshot operations.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Resets all trunk and MTP layer cursors and recurrent states to position zero without
    /// reallocating, clearing any poison flag and invalidating prior snapshots.
    fn reset(&mut self);

    /// Rewinds the MTP draft cache cursor to `new_seq_len`.
    fn rollback_mtp_to(&mut self, new_seq_len: usize) -> Result<(), Self::Error>;

    /// Current MTP draft cache sequence length, or `None` when MTP is not configured.
    fn mtp_seq_len(&self) -> Option<usize>;

    /// Pre-allocates a reusable [`Self::Snapshot`] bound to this cache instance so subsequent
    /// captures and restores perform zero heap allocations.
    fn allocate_trunk_snapshot(&self) -> Result<Box<Self::Snapshot>, Self::Error>;

    /// Captures the current host trunk and MTP state into a pre-allocated `snapshot` with
    /// zero heap allocations.
    fn capture_trunk_snapshot(&self, snapshot: &mut Self::Snapshot) -> Result<(), Self::Error>;

    /// Atomically restores host layer cursors and recurrent state from `snapshot`, advancing
    /// the cache generation so snapshots from discarded branches are rejected.
    fn restore_trunk(&mut self, snapshot: &Self::Snapshot) -> Result<(), Self::Error>;

    /// Total heap bytes backing all pre-allocated layer and MTP buffers in this cache.
    fn allocated_bytes(&self) -> usize;

    /// Exact per-token byte cost of one sequence across every KV-carrying layer (trunk
    /// full attention, indexer histories, and the MTP draft layer); recurrent/convolution
    /// layers hold fixed-size state and contribute nothing.
    fn kv_bytes_per_cell(&self) -> usize;

    /// Bytes physically backing the KV-carrying layers right now (fixed recurrent and
    /// convolution state is not counted).
    fn committed_kv_bytes(&self) -> usize;

    /// Commits physical backing for at least `target_cells` cells of every KV-carrying
    /// layer. Idempotent below the committed length.
    fn reserve_kv_cells(&mut self, target_cells: usize) -> Result<(), Self::Error>;

    /// Releases backing past `keep_cells` cells, never discarding the active resident
    /// tokens of any layer.
    fn shrink_kv_cells(&mut self, keep_cells: usize) -> Result<(), Self::Error>;
}

/// One linear-attention layer's saved `(conv_window, recurrent_state)` pair inside a sequence
/// checkpoint.
#[derive(Debug)]
pub(crate) struct SavedGdnLayer {
    pub(crate) conv_window: Box<[f32]>,
    pub(crate) recurrent_state: Box<[f32]>,
}

/// Run-length write epochs of one rewindable token sequence.
///
/// Tracks which write epoch last touched each position range, so a checkpoint taken at
/// position `N` stays valid while later speculative rollbacks rewrite only positions
/// `>= N`: an uninterrupted run of any length takes one `(end_pos, write_epoch)` tuple, a
/// rewind drops or clamps the runs covering the discarded tail and starts a fresh epoch
/// for the rewrites, and a full `reset()` invalidates every stamp ever taken.
#[derive(Debug, Clone)]
pub(crate) struct PrefixEpochRuns {
    /// `(end_pos, write_epoch)` runs with strictly increasing `end_pos`; a run covers the
    /// positions after the previous run's end through its own end.
    runs: Vec<(usize, u64)>,
    /// Write epoch stamped onto the next advance.
    cur_epoch: u64,
    /// The epoch after `cur_epoch`.
    next_epoch: u64,
    /// Bumped by every `reset()` so stamps taken before it never match again.
    reset_epoch: u64,
}

impl PrefixEpochRuns {
    pub(crate) const fn new() -> Self {
        Self {
            runs: Vec::new(),
            cur_epoch: 0,
            next_epoch: 1,
            reset_epoch: 0,
        }
    }

    /// Clears every run and invalidates all stamps taken before this call.
    pub(crate) fn reset(&mut self) {
        self.runs.clear();
        self.reset_epoch = self.reset_epoch.wrapping_add(1);
        self.cur_epoch = self.next_epoch;
        self.next_epoch = self.next_epoch.wrapping_add(1);
    }

    /// Records a pure advance of the sequence end to `new_len`.
    pub(crate) fn record_advance(&mut self, new_len: usize) {
        if self.runs.last().is_some_and(|&(end, _)| end >= new_len) {
            return;
        }
        match self.runs.last_mut() {
            Some(last) if last.1 == self.cur_epoch => last.0 = new_len,
            _ => self.runs.push((new_len, self.cur_epoch)),
        }
    }

    /// Records a rewind of the sequence end to `target_len`.
    pub(crate) fn record_rewind(&mut self, target_len: usize) {
        let current_end = self.runs.last().map_or(0, |&(end, _)| end);
        if target_len >= current_end {
            return;
        }
        // The run covering the rewind point keeps the positions before it (clamped to
        // `target_len`) unless it starts at or past the rewind point, in which case every
        // position it covered is discarded. `target_len < current_end` above guarantees a
        // covering run exists.
        let straddler = self.runs.partition_point(|&(end, _)| end <= target_len);
        let start = straddler.checked_sub(1).map_or(0, |i| self.runs[i].0);
        let keep = if start < target_len && target_len > 0 {
            self.runs[straddler].0 = target_len;
            straddler + 1
        } else {
            straddler
        };
        self.runs.truncate(keep);
        self.cur_epoch = self.next_epoch;
        self.next_epoch = self.next_epoch.wrapping_add(1);
    }

    /// The `(reset_epoch, write_epoch)` stamp of position `pos`, or `None` when no run
    /// covers it. Position zero is always stamped (an empty sequence needs no run).
    pub(crate) fn stamp_at(&self, pos: usize) -> Option<(u64, u64)> {
        if pos == 0 {
            return Some((self.reset_epoch, 0));
        }
        let idx = self.runs.partition_point(|&(end, _)| end < pos);
        self.runs
            .get(idx)
            .map(|&(_, epoch)| (self.reset_epoch, epoch))
    }

    /// Whether position `pos` still carries `stamp`.
    pub(crate) fn matches_stamp(&self, pos: usize, stamp: (u64, u64)) -> bool {
        self.stamp_at(pos) == Some(stamp)
    }
}

/// Heap-allocated trunk state snapshot for zero-allocation MTP speculative rollback.
///
/// Captures owning cache provenance, generation/pass binding, `trunk_position`, optional MTP KV
/// cursor, and every `LinearAttention` layer's `(conv_window, recurrent_state)` buffers;
/// `FullAttention` layers roll back in O(1) via their KV cursors.
#[derive(Debug)]
pub struct TrunkSnapshot {
    cache_id: u64,
    generation: u64,
    pass_seq: u64,
    trunk_position: usize,
    mtp_seq_len: Option<usize>,
    preserved_columns: usize,
    valid: bool,
    gdn_layers: Vec<(Vec<f32>, Vec<f32>)>,
}

impl TrunkSnapshot {
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.valid
    }

    #[must_use]
    pub const fn trunk_position(&self) -> usize {
        self.trunk_position
    }

    #[must_use]
    pub const fn mtp_seq_len(&self) -> Option<usize> {
        self.mtp_seq_len
    }

    #[must_use]
    pub(crate) const fn preserved_columns(&self) -> usize {
        self.preserved_columns
    }

    #[must_use]
    pub(crate) const fn pass_seq(&self) -> u64 {
        self.pass_seq
    }

    pub(crate) fn write_gdn_layer(
        &mut self,
        gdn_idx: usize,
        gdn: &GdnLayerState,
    ) -> Result<(), CacheError> {
        let Some((conv_dst, rec_dst)) = self.gdn_layers.get_mut(gdn_idx) else {
            return Err(CacheError::InvalidSnapshot);
        };
        if conv_dst.len() != gdn.conv_window().len() || rec_dst.len() != gdn.recurrent_state().len()
        {
            return Err(CacheError::InvalidSnapshot);
        }
        conv_dst.copy_from_slice(gdn.conv_window());
        rec_dst.copy_from_slice(gdn.recurrent_state());
        Ok(())
    }

    pub(crate) fn gdn_layer_slices_mut(
        &mut self,
        gdn_idx: usize,
    ) -> Result<(&mut [f32], &mut [f32]), CacheError> {
        let Some((conv_dst, rec_dst)) = self.gdn_layers.get_mut(gdn_idx) else {
            return Err(CacheError::InvalidSnapshot);
        };
        Ok((conv_dst.as_mut(), rec_dst.as_mut()))
    }

    pub(crate) fn finalize(
        &mut self,
        generation: u64,
        pass_seq: u64,
        trunk_position: usize,
        mtp_seq_len: Option<usize>,
        preserved_columns: usize,
    ) {
        self.generation = generation;
        self.pass_seq = pass_seq;
        self.trunk_position = trunk_position;
        self.mtp_seq_len = mtp_seq_len;
        self.preserved_columns = preserved_columns;
        self.valid = true;
    }

    pub(crate) fn invalidate(&mut self) {
        self.valid = false;
    }
}

/// Heap-boxed hybrid state stack across all trunk layers plus the optional MTP draft layer.
///
/// Mutable per-layer access is restricted to `fwe-runtime` so external callers cannot
/// desynchronize `trunk_position` from individual KV/GDN states.
#[derive(Debug)]
pub struct HybridLayerCache {
    cache_id: u64,
    generation: u64,
    pass_seq: u64,
    max_seq_len: usize,
    trunk_position: usize,
    poisoned: bool,
    layers: Vec<LayerStateSlot>,
    mtp_kv: Option<LayerKvBuffer>,
    /// Write epochs of the trunk sequence, stamping sequence checkpoints.
    trunk_epochs: PrefixEpochRuns,
    /// Write epochs of the MTP draft KV cursor.
    mtp_epochs: PrefixEpochRuns,
}

impl HybridLayerCache {
    /// Pre-allocates all trunk and MTP layer states on the heap for `max_seq_len` at `kv_precision`.
    pub fn new_boxed(
        model: &ModelConfig,
        max_seq_len: usize,
        kv_precision: KvPrecision,
    ) -> Result<Box<Self>, CacheError> {
        Self::new_boxed_with_allocator(
            model,
            max_seq_len,
            kv_precision,
            &fwe_core::elastic::EagerHeapAllocator,
        )
    }

    /// Pre-allocates the layer states over `allocator`'s backing: the eager allocator
    /// commits every layer's whole `max_seq_len` span up front, elastic allocators start
    /// empty and grow through [`LayerCache::reserve_kv_cells`].
    pub fn new_boxed_with_allocator(
        model: &ModelConfig,
        max_seq_len: usize,
        kv_precision: KvPrecision,
        allocator: &dyn ElasticAllocator,
    ) -> Result<Box<Self>, CacheError> {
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
                    layers.push(LayerStateSlot::FullAttention(
                        LayerKvBuffer::new_with_allocator(
                            model.attention(),
                            max_seq_len,
                            kv_precision,
                            allocator,
                        )?,
                    ));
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
            Some(LayerKvBuffer::new_with_allocator(
                model.attention(),
                max_seq_len,
                kv_precision,
                allocator,
            )?)
        } else {
            None
        };
        Ok(Box::new(Self {
            cache_id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            generation: 0,
            pass_seq: 0,
            max_seq_len,
            trunk_position: 0,
            poisoned: false,
            layers,
            mtp_kv,
            trunk_epochs: PrefixEpochRuns::new(),
            mtp_epochs: PrefixEpochRuns::new(),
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

    /// Bytes physically backing the KV-carrying layers right now (the fixed recurrent
    /// and convolution state is not counted).
    #[must_use]
    pub fn committed_kv_bytes(&self) -> usize {
        let mut total = self
            .mtp_kv
            .as_ref()
            .map_or(0, LayerKvBuffer::allocated_bytes);
        for slot in &self.layers {
            if let LayerStateSlot::FullAttention(kv) = slot {
                total = total.saturating_add(kv.allocated_bytes());
            }
        }
        total
    }

    /// Read-only view of one trunk layer's state slot.
    #[must_use]
    pub fn layer(&self, index: LayerIndex) -> Option<&LayerStateSlot> {
        self.layers.get(index.get())
    }

    #[must_use]
    pub(crate) const fn generation(&self) -> u64 {
        self.generation
    }

    #[must_use]
    pub(crate) const fn pass_seq(&self) -> u64 {
        self.pass_seq
    }

    #[must_use]
    pub(crate) const fn cache_id(&self) -> u64 {
        self.cache_id
    }

    /// The `(reset_epoch, write_epoch)` stamp of trunk position `pos`.
    pub(crate) fn trunk_stamp_at(&self, pos: usize) -> Option<(u64, u64)> {
        self.trunk_epochs.stamp_at(pos)
    }

    /// The `(reset_epoch, write_epoch)` stamp of MTP draft position `pos`.
    pub(crate) fn mtp_stamp_at(&self, pos: usize) -> Option<(u64, u64)> {
        self.mtp_epochs.stamp_at(pos)
    }

    /// Records an MTP draft KV append (the cursor's new length is read from the buffer).
    pub(crate) fn record_mtp_advance(&mut self) {
        if let Some(len) = self.mtp_kv.as_ref().map(LayerKvBuffer::seq_len) {
            self.mtp_epochs.record_advance(len);
        }
    }

    /// Validates and restores a sequence checkpoint: rewinds every full-attention KV cursor
    /// and the optional MTP draft cursor to the checkpoint's positions in place, and restores
    /// every linear-attention layer's `(conv_window, recurrent_state)` from `gdn_layers`.
    ///
    /// The checkpoint's `(position, stamp)` pairs must still match this cache's write epochs,
    /// the cache must be healthy, and every rewound cursor must currently sit at or past the
    /// checkpoint's position.
    pub(crate) fn restore_checkpoint_state(
        &mut self,
        n: usize,
        gdn_layers: &[SavedGdnLayer],
        mtp_seq_len: Option<usize>,
        trunk_stamp: (u64, u64),
        mtp_stamp: Option<(u64, u64)>,
    ) -> Result<(), CacheError> {
        self.check_healthy()?;
        if !self.trunk_epochs.matches_stamp(n, trunk_stamp) {
            return Err(CacheError::CheckpointStale);
        }
        match (mtp_seq_len, self.mtp_kv.as_ref()) {
            (Some(m), Some(mtp)) => {
                let Some(stamp) = mtp_stamp else {
                    return Err(CacheError::CheckpointStale);
                };
                if !self.mtp_epochs.matches_stamp(m, stamp) {
                    return Err(CacheError::CheckpointStale);
                }
                if m > mtp.seq_len() {
                    return Err(CacheError::InvalidRollback {
                        target: m,
                        current: mtp.seq_len(),
                    });
                }
            }
            (None, None) => {}
            _ => return Err(CacheError::InvalidSnapshot),
        }
        if n > self.trunk_position {
            return Err(CacheError::InvalidRollback {
                target: n,
                current: self.trunk_position,
            });
        }
        // Pre-validate every cursor and restored layer geometry before mutating any state.
        let mut gdn_idx = 0usize;
        for slot in &self.layers {
            match slot {
                LayerStateSlot::FullAttention(kv) => {
                    if n > kv.seq_len() {
                        return Err(CacheError::InvalidRollback {
                            target: n,
                            current: kv.seq_len(),
                        });
                    }
                }
                LayerStateSlot::LinearAttention(gdn) => {
                    let Some(saved) = gdn_layers.get(gdn_idx) else {
                        return Err(CacheError::InvalidSnapshot);
                    };
                    if saved.conv_window.len() != gdn.conv_window().len()
                        || saved.recurrent_state.len() != gdn.recurrent_state().len()
                    {
                        return Err(CacheError::InvalidSnapshot);
                    }
                    gdn_idx += 1;
                }
            }
        }
        if gdn_idx != gdn_layers.len() {
            return Err(CacheError::InvalidSnapshot);
        }
        self.poisoned = true;
        let mut gdn_idx = 0usize;
        for slot in &mut self.layers {
            match slot {
                LayerStateSlot::FullAttention(kv) => {
                    kv.rollback_to(n)?;
                }
                LayerStateSlot::LinearAttention(gdn) => {
                    let saved = &gdn_layers[gdn_idx];
                    gdn.restore_state(&saved.conv_window, &saved.recurrent_state)
                        .map_err(CacheError::Gdn)?;
                    gdn_idx += 1;
                }
            }
        }
        if let (Some(m), Some(mtp)) = (mtp_seq_len, self.mtp_kv.as_mut()) {
            mtp.rollback_to(m)?;
        }
        self.trunk_position = n;
        self.trunk_epochs.record_rewind(n);
        if let Some(m) = mtp_seq_len {
            self.mtp_epochs.record_rewind(m);
        }
        self.generation = self.generation.wrapping_add(1);
        self.pass_seq = self.pass_seq.wrapping_add(1);
        self.poisoned = false;
        Ok(())
    }

    /// Returns `true` if `snap` was allocated for this exact cache and matches GDN/MTP geometry.
    #[must_use]
    pub(crate) fn snapshot_matches_cache(&self, snap: &TrunkSnapshot) -> bool {
        if snap.cache_id != self.cache_id || snap.mtp_seq_len.is_some() != self.mtp_kv.is_some() {
            return false;
        }
        let mut gdn_idx = 0usize;
        for slot in &self.layers {
            if let LayerStateSlot::LinearAttention(gdn) = slot {
                let Some((conv, rec)) = snap.gdn_layers.get(gdn_idx) else {
                    return false;
                };
                if conv.len() != gdn.conv_window().len() || rec.len() != gdn.recurrent_state().len()
                {
                    return false;
                }
                gdn_idx += 1;
            }
        }
        gdn_idx == snap.gdn_layers.len()
    }

    /// Atomically rolls back host KV/GDN/MTP state while skipping layers whose authoritative state
    /// lives on an accelerator backend (e.g. CUDA GDDR6 KV/GDN layers rolled back by the weights
    /// provider).
    pub(crate) fn restore_trunk_with_offload_masks(
        &mut self,
        snap: &TrunkSnapshot,
        accel_kv_mask: &[bool],
        accel_gdn_mask: &[bool],
    ) -> Result<(), CacheError> {
        self.check_healthy()?;
        if !snap.valid || snap.generation != self.generation || !self.snapshot_matches_cache(snap) {
            return Err(CacheError::InvalidSnapshot);
        }
        if snap.trunk_position > self.trunk_position {
            return Err(CacheError::InvalidRollback {
                target: snap.trunk_position,
                current: self.trunk_position,
            });
        }
        match (snap.mtp_seq_len, self.mtp_kv.as_ref()) {
            (Some(target_mtp), Some(mtp)) => {
                if target_mtp > mtp.seq_len() {
                    return Err(CacheError::InvalidRollback {
                        target: target_mtp,
                        current: mtp.seq_len(),
                    });
                }
            }
            (None, None) => {}
            _ => return Err(CacheError::InvalidSnapshot),
        }
        // Pre-validate every host-resident full-attention cursor before mutating any state.
        // Private `TrunkSnapshot` slices are populated solely from validated finite GDN states;
        // `GdnLayerState::restore_state` checks finiteness once during copy without double-scanning.
        for (layer_i, slot) in self.layers.iter().enumerate() {
            if let LayerStateSlot::FullAttention(kv) = slot
                && !accel_kv_mask.get(layer_i).copied().unwrap_or(false)
                && snap.trunk_position > kv.seq_len()
            {
                return Err(CacheError::InvalidRollback {
                    target: snap.trunk_position,
                    current: kv.seq_len(),
                });
            }
        }
        let mut gdn_idx = 0usize;
        for (layer_i, slot) in self.layers.iter_mut().enumerate() {
            match slot {
                LayerStateSlot::FullAttention(kv) => {
                    if !accel_kv_mask.get(layer_i).copied().unwrap_or(false) {
                        kv.rollback_to(snap.trunk_position)?;
                    }
                }
                LayerStateSlot::LinearAttention(gdn) => {
                    if !accel_gdn_mask.get(layer_i).copied().unwrap_or(false) {
                        let (conv, rec) = &snap.gdn_layers[gdn_idx];
                        gdn.restore_state(conv, rec).map_err(CacheError::Gdn)?;
                    }
                    gdn_idx += 1;
                }
            }
        }
        if let (Some(target_mtp), Some(mtp)) = (snap.mtp_seq_len, self.mtp_kv.as_mut()) {
            let prev_mtp = mtp.seq_len();
            mtp.rollback_to(target_mtp)?;
            if target_mtp < prev_mtp {
                self.mtp_epochs.record_rewind(target_mtp);
            }
        }
        self.trunk_position = snap.trunk_position;
        self.trunk_epochs.record_rewind(snap.trunk_position);
        self.generation = self.generation.wrapping_add(1);
        self.pass_seq = self.pass_seq.wrapping_add(1);
        Ok(())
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
        self.trunk_epochs.record_advance(next);
        self.pass_seq = self.pass_seq.wrapping_add(1);
        Ok(())
    }

    pub(crate) fn layer_mut(&mut self, index: LayerIndex) -> Option<&mut LayerStateSlot> {
        self.layers.get_mut(index.get())
    }

    pub(crate) fn mtp_kv_mut(&mut self) -> Option<&mut LayerKvBuffer> {
        self.mtp_kv.as_mut()
    }

    /// Read-only view of the optional MTP draft KV buffer.
    pub(crate) fn mtp_kv_buffer(&self) -> Option<&LayerKvBuffer> {
        self.mtp_kv.as_ref()
    }

    /// Mutable view of the optional MTP draft KV buffer.
    pub(crate) fn mtp_kv_buffer_mut(&mut self) -> Option<&mut LayerKvBuffer> {
        self.mtp_kv.as_mut()
    }

    /// Commits a fully streamed-in sequence state: adopts `n` as the trunk position with
    /// fresh write epochs, resets and re-advances the MTP epochs, and clears the poison
    /// flag so the restored state is healthy.
    pub(crate) fn commit_restored_state(&mut self, n: usize, mtp_seq_len: Option<usize>) {
        self.trunk_position = n;
        self.trunk_epochs.reset();
        self.trunk_epochs.record_advance(n);
        self.mtp_epochs.reset();
        if let Some(m) = mtp_seq_len
            && m > 0
        {
            self.mtp_epochs.record_advance(m);
        }
        self.generation = self.generation.wrapping_add(1);
        self.pass_seq = self.pass_seq.wrapping_add(1);
        self.poisoned = false;
    }
}

impl LayerCache for HybridLayerCache {
    type Snapshot = TrunkSnapshot;
    type Error = CacheError;

    fn reset(&mut self) {
        self.trunk_position = 0;
        self.generation = self.generation.wrapping_add(1);
        self.pass_seq = self.pass_seq.wrapping_add(1);
        self.poisoned = false;
        self.trunk_epochs.reset();
        self.mtp_epochs.reset();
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

    fn rollback_mtp_to(&mut self, new_seq_len: usize) -> Result<(), Self::Error> {
        self.check_healthy()?;
        let mtp = self.mtp_kv.as_mut().ok_or(CacheError::MtpNotConfigured)?;
        let prev_len = mtp.seq_len();
        mtp.rollback_to(new_seq_len)?;
        if new_seq_len < prev_len {
            self.generation = self.generation.wrapping_add(1);
            self.mtp_epochs.record_rewind(new_seq_len);
        }
        Ok(())
    }

    fn mtp_seq_len(&self) -> Option<usize> {
        self.mtp_kv.as_ref().map(LayerKvBuffer::seq_len)
    }

    fn allocate_trunk_snapshot(&self) -> Result<Box<Self::Snapshot>, Self::Error> {
        let mut gdn_layers = Vec::new();
        for slot in &self.layers {
            if let LayerStateSlot::LinearAttention(gdn) = slot {
                gdn_layers.push((
                    vec![0.0_f32; gdn.conv_window().len()],
                    vec![0.0_f32; gdn.recurrent_state().len()],
                ));
            }
        }
        Ok(Box::new(TrunkSnapshot {
            cache_id: self.cache_id,
            generation: self.generation,
            pass_seq: 0,
            trunk_position: 0,
            mtp_seq_len: self.mtp_kv.as_ref().map(|_| 0),
            preserved_columns: 0,
            valid: false,
            gdn_layers,
        }))
    }

    fn capture_trunk_snapshot(&self, snapshot: &mut Self::Snapshot) -> Result<(), Self::Error> {
        self.check_healthy()?;
        if !self.snapshot_matches_cache(snapshot) {
            return Err(CacheError::InvalidSnapshot);
        }
        for slot in &self.layers {
            if let LayerStateSlot::FullAttention(kv) = slot
                && kv.seq_len() != self.trunk_position
            {
                return Err(CacheError::InvalidSnapshot);
            }
        }
        let mut gdn_idx = 0usize;
        for slot in &self.layers {
            if let LayerStateSlot::LinearAttention(gdn) = slot {
                snapshot.write_gdn_layer(gdn_idx, gdn)?;
                gdn_idx += 1;
            }
        }
        snapshot.finalize(
            self.generation,
            self.pass_seq,
            self.trunk_position,
            self.mtp_seq_len(),
            0,
        );
        Ok(())
    }

    fn restore_trunk(&mut self, snapshot: &Self::Snapshot) -> Result<(), Self::Error> {
        self.restore_trunk_with_offload_masks(snapshot, &[], &[])
    }

    fn allocated_bytes(&self) -> usize {
        let mut total = self
            .mtp_kv
            .as_ref()
            .map_or(0, LayerKvBuffer::allocated_bytes);
        for slot in &self.layers {
            let slot_bytes = match slot {
                LayerStateSlot::FullAttention(kv) => kv.allocated_bytes(),
                LayerStateSlot::LinearAttention(gdn) => gdn.allocated_bytes(),
            };
            total = total.saturating_add(slot_bytes);
        }
        total
    }

    fn committed_kv_bytes(&self) -> usize {
        Self::committed_kv_bytes(self)
    }

    fn kv_bytes_per_cell(&self) -> usize {
        let mut per_cell = self
            .mtp_kv
            .as_ref()
            .map_or(0, LayerKvBuffer::bytes_per_token);
        for slot in &self.layers {
            if let LayerStateSlot::FullAttention(kv) = slot {
                per_cell = per_cell.saturating_add(kv.bytes_per_token());
            }
        }
        per_cell
    }

    fn reserve_kv_cells(&mut self, target_cells: usize) -> Result<(), CacheError> {
        for slot in &mut self.layers {
            if let LayerStateSlot::FullAttention(kv) = slot {
                kv.reserve_tokens(target_cells)?;
            }
        }
        if let Some(mtp) = &mut self.mtp_kv {
            mtp.reserve_tokens(target_cells)?;
        }
        Ok(())
    }

    fn shrink_kv_cells(&mut self, keep_cells: usize) -> Result<(), CacheError> {
        // `LayerKvBuffer::shrink_tokens` clamps to each layer's active `seq_len`, so the
        // resident trunk and MTP windows are never discarded.
        for slot in &mut self.layers {
            if let LayerStateSlot::FullAttention(kv) = slot {
                kv.shrink_tokens(keep_cells)?;
            }
        }
        if let Some(mtp) = &mut self.mtp_kv {
            mtp.shrink_tokens(keep_cells)?;
        }
        Ok(())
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
    InvalidSnapshot,
    /// A sequence checkpoint's position no longer carries the write epoch it was captured
    /// with (the cache was reset, or the position was overwritten and rewound since).
    CheckpointStale,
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
    /// An elastic backing allocator refused an allocation, commit, or shrink.
    Elastic(ElasticAllocError),
    /// A streamed state read or write failed on the underlying byte transport.
    Stream(String),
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
            Self::InvalidSnapshot => {
                write!(
                    f,
                    "trunk snapshot is uninitialized or does not match cache geometry"
                )
            }
            Self::CheckpointStale => {
                write!(
                    f,
                    "sequence checkpoint no longer matches the cache's write epochs"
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
            Self::Elastic(err) => write!(f, "elastic KV backing error: {err}"),
            Self::Stream(err) => write!(f, "streamed state I/O error: {err}"),
        }
    }
}

impl std::error::Error for CacheError {}

impl From<std::io::Error> for CacheError {
    fn from(err: std::io::Error) -> Self {
        Self::Stream(err.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_cache_allocates_qwen3_8_27b_safely_on_heap() -> Result<(), Box<dyn std::error::Error>>
    {
        let model = ModelConfig::qwen3_8_27b()?;
        let mut cache = HybridLayerCache::new_boxed(&model, 256, KvPrecision::Q8_0)?;
        assert_eq!(cache.num_layers(), 64);
        assert_eq!(cache.trunk_position(), 0);
        assert_eq!(cache.mtp_seq_len(), Some(0));
        assert!(!cache.is_poisoned());
        cache.reset();
        Ok(())
    }

    #[test]
    fn prefix_epoch_runs_track_rewrites_per_range() -> Result<(), Box<dyn std::error::Error>> {
        let mut epochs = PrefixEpochRuns::new();
        assert_eq!(epochs.stamp_at(0), Some((0, 0)));
        assert_eq!(epochs.stamp_at(1), None);

        // An uninterrupted advance of any length takes one tuple.
        epochs.record_advance(3);
        epochs.record_advance(10);
        assert_eq!(epochs.stamp_at(1), Some((0, 0)));
        assert_eq!(epochs.stamp_at(10), Some((0, 0)));
        assert_eq!(epochs.stamp_at(11), None);

        // A rewind clamps the covering run and starts a fresh write epoch.
        epochs.record_rewind(4);
        assert_eq!(epochs.stamp_at(4), Some((0, 0)));
        assert_eq!(epochs.stamp_at(5), None);
        epochs.record_advance(6);
        epochs.record_advance(9);
        assert_eq!(epochs.stamp_at(6), Some((0, 1)));
        assert_eq!(epochs.stamp_at(9), Some((0, 1)));
        assert_eq!(epochs.stamp_at(4), Some((0, 0)));

        // A second rewind above a kept run leaves its stamp valid and invalidates the tail.
        epochs.record_rewind(5);
        assert_eq!(epochs.stamp_at(5), Some((0, 1)));
        assert_eq!(epochs.stamp_at(6), None);
        epochs.record_advance(8);
        assert_eq!(epochs.stamp_at(8), Some((0, 2)));

        // A rewind to zero drops every run; position zero keeps its stamp.
        epochs.record_rewind(0);
        assert_eq!(epochs.stamp_at(0), Some((0, 0)));
        assert_eq!(epochs.stamp_at(1), None);

        // A full reset invalidates every stamp ever taken.
        let before = epochs.stamp_at(5);
        epochs.record_advance(5);
        epochs.reset();
        assert_eq!(epochs.stamp_at(5), None, "reset clears every run");
        assert_eq!(epochs.stamp_at(0), Some((1, 0)));
        epochs.record_advance(5);
        let after = epochs.stamp_at(5).ok_or("stamp after reset")?;
        assert_ne!(
            Some(after),
            before,
            "the new write epoch differs from the reset one"
        );
        assert_eq!(after.0, 1, "reset_epoch bumped once");
        Ok(())
    }

    #[test]
    fn prefix_epoch_runs_drop_runs_past_the_rewind_point() {
        let mut epochs = PrefixEpochRuns::new();
        epochs.record_advance(5);
        epochs.record_rewind(3);
        epochs.record_advance(8); // new epoch covers 4..=8
        epochs.record_rewind(2);
        // The run covering the rewind point starts at 3 (>= 2): it drops whole, leaving
        // only the first run clamped to 2.
        assert_eq!(epochs.stamp_at(2), Some((0, 0)));
        assert_eq!(epochs.stamp_at(3), None);
        epochs.record_advance(4);
        assert_eq!(epochs.stamp_at(4), Some((0, 2)));
    }

    #[test]
    fn hybrid_cache_checkpoints_survive_speculative_rollback_above_them()
    -> Result<(), Box<dyn std::error::Error>> {
        use fwe_core::config::{LinearAttentionSpec, MtpSpec, RopeSpec};

        let attn = AttentionSpec::new(2, 1, 32, true)?;
        let lin = LinearAttentionSpec::new(2, 16, 4, 16, 4)?;
        let rope = RopeSpec::new(10_000.0, 8, 32, false, [2, 1, 1])?;
        let cfg = ModelConfig::new(
            128,
            128,
            256,
            128,
            1e-6,
            false,
            0,
            vec![LayerKind::FullAttention],
            attn,
            lin,
            rope,
            MtpSpec::new(0, false),
        )?;
        let l0 = cfg.layer_index(0)?;
        let mut cache = HybridLayerCache::new_boxed(&cfg, 16, KvPrecision::F32)?;

        let capture = |cache: &mut HybridLayerCache,
                       n: usize|
         -> Result<(u64, (u64, u64)), Box<dyn std::error::Error>> {
            while cache.trunk_position() < n {
                if let Some(LayerStateSlot::FullAttention(kv)) = cache.layer_mut(l0) {
                    kv.append_token(&[0.5_f32; 32], &[0.75_f32; 32])?;
                }
                cache.advance_trunk_position(1)?;
            }
            let stamp = cache.trunk_stamp_at(n).ok_or("missing trunk stamp")?;
            Ok((cache.cache_id(), stamp))
        };

        // Checkpoints at N1 < N2 < N3.
        let (id1, stamp1) = capture(&mut cache, 2)?;
        let (_, stamp2) = capture(&mut cache, 4)?;
        let (_, stamp3) = capture(&mut cache, 6)?;

        // A speculative rollback above N2 leaves N1 and N2 valid and invalidates N3.
        cache.restore_checkpoint_state(4, &[], None, stamp2, None)?;
        assert!(cache.trunk_epochs.matches_stamp(2, stamp1));
        assert!(cache.trunk_epochs.matches_stamp(4, stamp2));
        assert!(!cache.trunk_epochs.matches_stamp(6, stamp3));
        assert_eq!(
            cache.layer(l0).map(|s| match s {
                LayerStateSlot::FullAttention(kv) => kv.seq_len(),
                _ => 0,
            }),
            Some(4)
        );

        // Restoring N2's checkpoint and advancing keeps N1 valid and keeps N3 invalid.
        cache.restore_checkpoint_state(2, &[], None, stamp1, None)?;
        cache.advance_trunk_position(1)?;
        assert!(cache.trunk_epochs.matches_stamp(2, stamp1));
        assert!(!cache.trunk_epochs.matches_stamp(6, stamp3));

        // A poisoned cache refuses a checkpoint restore.
        cache.mark_poisoned();
        assert_eq!(
            cache.restore_checkpoint_state(1, &[], None, stamp1, None),
            Err(CacheError::Poisoned)
        );
        cache.reset();
        assert!(
            !cache.trunk_epochs.matches_stamp(2, stamp1),
            "a full reset invalidates every prior stamp"
        );

        // A foreign cache with a divergent write history rejects the checkpoint's stamp (its
        // identity differs too; the runner checks that before the cache sees the restore).
        let mut other = HybridLayerCache::new_boxed(&cfg, 16, KvPrecision::F32)?;
        capture(&mut other, 2)?;
        other.restore_checkpoint_state(
            1,
            &[],
            None,
            other.trunk_stamp_at(1).ok_or("missing other stamp")?,
            None,
        )?;
        if let Some(LayerStateSlot::FullAttention(kv)) = other.layer_mut(l0) {
            kv.append_token(&[-0.5_f32; 32], &[-0.75_f32; 32])?;
        }
        other.advance_trunk_position(1)?;
        let diverged = other.trunk_stamp_at(2).ok_or("missing diverged stamp")?;
        assert_ne!(other.cache_id(), id1);
        assert_ne!(diverged, stamp1);
        assert_eq!(
            other.restore_checkpoint_state(2, &[], None, stamp1, None),
            Err(CacheError::CheckpointStale)
        );
        assert_eq!(
            other.restore_checkpoint_state(2, &[], None, diverged, None),
            Ok(())
        );
        Ok(())
    }

    #[test]
    fn kv_buffer_rejects_non_finite_without_advancing_seq_len()
    -> Result<(), Box<dyn std::error::Error>> {
        let spec = AttentionSpec::new(2, 1, 32, true)?;
        for prec in [KvPrecision::F32, KvPrecision::F16, KvPrecision::Q8_0] {
            let mut kv = LayerKvBuffer::new(spec, 4, prec)?;
            let good = [1.0_f32; 32];
            let mut bad = [1.0_f32; 32];
            bad[3] = f32::NAN;
            assert_eq!(
                kv.append_token(&good, &bad),
                Err(CacheError::NonFiniteValue)
            );
            assert_eq!(kv.seq_len(), 0);
            kv.append_token(&good, &good)?;
            assert_eq!(kv.seq_len(), 1);
            assert_eq!(kv.as_view()?.precision(), prec);
        }
        let b_f32 = LayerKvBuffer::new(spec, 64, KvPrecision::F32)?.allocated_bytes();
        let b_f16 = LayerKvBuffer::new(spec, 64, KvPrecision::F16)?.allocated_bytes();
        let b_q8 = LayerKvBuffer::new(spec, 64, KvPrecision::Q8_0)?.allocated_bytes();
        assert_eq!(b_f16 * 2, b_f32);
        assert!(b_q8 < b_f16);

        // Large finite values exceeding Q8_0 f16 scale range clamp cleanly instead of poisoning with Inf/NaN.
        let mut kv_huge = LayerKvBuffer::new(spec, 2, KvPrecision::Q8_0)?;
        let huge = [1.0e8_f32; 32];
        kv_huge.append_token(&huge, &huge)?;
        let mut scores = [0.0_f32; 1];
        let mut out = [0.0_f32; 64];
        let q = [1.0e-6_f32; 64];
        let gate = [0.0_f32; 64];
        fwe_core::attention::gqa_decode_step(
            spec,
            &q,
            Some(&gate),
            kv_huge.as_view()?,
            &mut scores,
            &mut out,
        )?;
        assert!(out.iter().all(|v| v.is_finite()));
        Ok(())
    }

    fn check_generic_cache_footprint_and_reset<C: LayerCache>(
        cache: &mut C,
    ) -> Result<usize, C::Error> {
        let bytes = cache.allocated_bytes();
        let mut snap = cache.allocate_trunk_snapshot()?;
        cache.capture_trunk_snapshot(&mut snap)?;
        cache.restore_trunk(&snap)?;
        cache.reset();
        Ok(bytes)
    }

    #[test]
    fn hybrid_cache_implements_layer_cache_snapshot_rollback_and_footprint()
    -> Result<(), Box<dyn std::error::Error>> {
        use fwe_core::config::{LinearAttentionSpec, MtpSpec, RopeSpec};

        let attn = AttentionSpec::new(2, 1, 32, true)?;
        let lin = LinearAttentionSpec::new(2, 16, 4, 16, 4)?;
        let rope = RopeSpec::new(10_000.0, 8, 32, false, [2, 1, 1])?;
        let kinds = vec![LayerKind::LinearAttention, LayerKind::FullAttention];
        let cfg_mtp = ModelConfig::new(
            128,
            128,
            256,
            128,
            1e-6,
            false,
            0,
            kinds.clone(),
            attn,
            lin,
            rope,
            MtpSpec::new(1, false),
        )?;
        let cfg_no_mtp = ModelConfig::new(
            128,
            128,
            256,
            128,
            1e-6,
            false,
            0,
            kinds,
            attn,
            lin,
            rope,
            MtpSpec::new(0, false),
        )?;

        let mut cache_f16 = HybridLayerCache::new_boxed(&cfg_mtp, 16, KvPrecision::F16)?;
        let mut cache_f32 = HybridLayerCache::new_boxed(&cfg_mtp, 16, KvPrecision::F32)?;
        let mut cache_no_mtp = HybridLayerCache::new_boxed(&cfg_no_mtp, 16, KvPrecision::F32)?;

        let bytes_f16 = check_generic_cache_footprint_and_reset(&mut *cache_f16)?;
        let bytes_f32 = check_generic_cache_footprint_and_reset(&mut *cache_f32)?;
        let bytes_no_mtp = check_generic_cache_footprint_and_reset(&mut *cache_no_mtp)?;
        let expected_gdn = GdnLayerState::new_boxed(lin)?.allocated_bytes();
        assert_eq!(expected_gdn, 2736);
        assert_eq!(bytes_f16, 2736 + 2048 + 2048);
        assert_eq!(bytes_f32, 2736 + 4096 + 4096);
        assert_eq!(bytes_no_mtp, 2736 + 4096);
        assert_eq!(cache_no_mtp.mtp_seq_len(), None);

        // Freshly allocated snapshot on HybridLayerCache is invalid until captured.
        let uncaptured = cache_f32.allocate_trunk_snapshot()?;
        assert_eq!(
            cache_f32.restore_trunk(&uncaptured),
            Err(CacheError::InvalidSnapshot)
        );

        // Advance GDN, KV, and MTP state, capture boundary snapshot, diverge, then restore.
        let l0 = cfg_mtp.layer_index(0)?;
        let l1 = cfg_mtp.layer_index(1)?;
        let conv_dim = match cache_f32.layer(l0) {
            Some(LayerStateSlot::LinearAttention(g)) => g.conv_dim(),
            _ => return Err("missing linear layer".into()),
        };
        let conv_w = vec![0.5_f32; conv_dim * lin.conv_kernel_dim()];
        let mut conv_out = vec![0.0_f32; conv_dim];
        if let Some(LayerStateSlot::LinearAttention(g)) = cache_f32.layer_mut(l0) {
            g.causal_conv1d_step_silu(&vec![1.25_f32; conv_dim], &conv_w, &mut conv_out)?;
        }
        if let Some(LayerStateSlot::FullAttention(kv)) = cache_f32.layer_mut(l1) {
            kv.append_token(&[0.5_f32; 32], &[0.75_f32; 32])?;
        }
        cache_f32.advance_trunk_position(1)?;
        if let Some(mtp) = cache_f32.mtp_kv_mut() {
            mtp.append_token(&[0.25_f32; 32], &[0.5_f32; 32])?;
        }
        let saved_conv = match cache_f32.layer(l0) {
            Some(LayerStateSlot::LinearAttention(g)) => g.conv_window().to_vec(),
            _ => return Err("missing linear layer".into()),
        };

        let mut snap = cache_f32.allocate_trunk_snapshot()?;
        cache_f32.capture_trunk_snapshot(&mut snap)?;
        assert_eq!(snap.trunk_position(), 1);
        assert_eq!(snap.mtp_seq_len(), Some(1));

        // Foreign cache rejects both capture and restore.
        let mut other = HybridLayerCache::new_boxed(&cfg_mtp, 16, KvPrecision::F32)?;
        assert_eq!(
            other.capture_trunk_snapshot(&mut snap),
            Err(CacheError::InvalidSnapshot)
        );
        assert_eq!(other.restore_trunk(&snap), Err(CacheError::InvalidSnapshot));

        // Diverge trunk and MTP state, capture a branch snapshot, then roll back to `snap`.
        if let Some(LayerStateSlot::LinearAttention(g)) = cache_f32.layer_mut(l0) {
            g.causal_conv1d_step_silu(&vec![-2.0_f32; conv_dim], &conv_w, &mut conv_out)?;
        }
        if let Some(LayerStateSlot::FullAttention(kv)) = cache_f32.layer_mut(l1) {
            kv.append_token(&[-1.0_f32; 32], &[-1.5_f32; 32])?;
        }
        cache_f32.advance_trunk_position(1)?;
        if let Some(mtp) = cache_f32.mtp_kv_mut() {
            mtp.append_token(&[-0.5_f32; 32], &[-0.25_f32; 32])?;
        }
        let mut branch_snap = cache_f32.allocate_trunk_snapshot()?;
        cache_f32.capture_trunk_snapshot(&mut branch_snap)?;

        cache_f32.restore_trunk(&snap)?;
        assert_eq!(cache_f32.trunk_position(), 1);
        assert_eq!(cache_f32.mtp_seq_len(), Some(1));
        if let Some(LayerStateSlot::LinearAttention(g)) = cache_f32.layer(l0) {
            assert_eq!(g.conv_window(), saved_conv.as_slice());
        }
        if let Some(LayerStateSlot::FullAttention(kv)) = cache_f32.layer(l1) {
            assert_eq!(kv.seq_len(), 1);
        }

        // Snapshot from the discarded branch is now stale even if trunk advances past position 2.
        assert_eq!(
            cache_f32.restore_trunk(&branch_snap),
            Err(CacheError::InvalidSnapshot)
        );

        // Rewinding MTP via `rollback_mtp_to` bumps `generation`, invalidating `snap` before
        // `mtp_kv[0]` can be overwritten on a new draft branch.
        cache_f32.capture_trunk_snapshot(&mut snap)?;
        cache_f32.rollback_mtp_to(0)?;
        if let Some(mtp) = cache_f32.mtp_kv_mut() {
            mtp.append_token(&[9.0_f32; 32], &[9.0_f32; 32])?;
        }
        assert_eq!(
            cache_f32.restore_trunk(&snap),
            Err(CacheError::InvalidSnapshot)
        );

        // Poisoned cache refuses both capture and `rollback_mtp_to`.
        cache_f32.mark_poisoned();
        assert_eq!(
            cache_f32.capture_trunk_snapshot(&mut snap),
            Err(CacheError::Poisoned)
        );
        assert_eq!(cache_f32.rollback_mtp_to(0), Err(CacheError::Poisoned));
        cache_f32.reset();
        assert_eq!(cache_f32.trunk_position(), 0);
        assert_eq!(cache_f32.mtp_seq_len(), Some(0));
        Ok(())
    }

    #[test]
    fn layer_kv_buffer_read_active_rejects_non_finite_f16_and_q8_0_scales()
    -> Result<(), Box<dyn std::error::Error>> {
        let spec32 = AttentionSpec::new(2, 1, 32, false)?;
        let k_tok = [0.25_f32; 32];
        let v_tok = [-0.5_f32; 32];

        // 1. F16 KV: non-finite half in keys OR in values must return `NonFiniteValue`.
        let mut f16_buf = LayerKvBuffer::new(spec32, 4, KvPrecision::F16)?;
        f16_buf.append_token(&k_tok, &v_tok)?;
        let mut f16_stream = Vec::new();
        {
            let mut w = HashingWriter::new(&mut f16_stream);
            f16_buf.write_active(&mut w)?;
        }
        assert_eq!(f16_stream.len(), f16_buf.active_bytes());
        // Keys occupy bytes `0..64`, values occupy bytes `64..128`.
        for (offset, bad_half) in [(6usize, 0x7c00_u16), (64 + 10, 0xfe00_u16)] {
            let mut patched = f16_stream.clone();
            patched[offset..offset + 2].copy_from_slice(&bad_half.to_le_bytes());
            let mut cur = std::io::Cursor::new(&patched);
            let mut r = HashingReader::new(&mut cur);
            let mut dst = LayerKvBuffer::new(spec32, 4, KvPrecision::F16)?;
            assert_eq!(
                dst.read_active(&mut r, 1),
                Err(CacheError::NonFiniteValue),
                "F16 non-finite half at byte {offset} must fail"
            );
            assert_eq!(dst.seq_len(), 0);
        }

        // 2. Q8_0 KV: 34-byte block (`[scale_f16_le: 2, quants: 32]`), keys at `0..34`,
        //    values at `34..68`. Non-finite f16 scale in EITHER keys OR values must fail.
        let mut q8_buf = LayerKvBuffer::new(spec32, 4, KvPrecision::Q8_0)?;
        q8_buf.append_token(&k_tok, &v_tok)?;
        let mut q8_stream = Vec::new();
        {
            let mut w = HashingWriter::new(&mut q8_stream);
            q8_buf.write_active(&mut w)?;
        }
        assert_eq!(q8_stream.len(), q8_buf.active_bytes());
        for (scale_offset, bad_scale) in [(0usize, 0x7c00_u16), (Q8_0_BLOCK_BYTES, 0x7e00_u16)] {
            let mut patched = q8_stream.clone();
            patched[scale_offset..scale_offset + 2].copy_from_slice(&bad_scale.to_le_bytes());
            let mut cur = std::io::Cursor::new(&patched);
            let mut r = HashingReader::new(&mut cur);
            let mut dst = LayerKvBuffer::new(spec32, 4, KvPrecision::Q8_0)?;
            assert_eq!(
                dst.read_active(&mut r, 1),
                Err(CacheError::NonFiniteValue),
                "Q8_0 non-finite block scale at byte {scale_offset} must fail"
            );
            assert_eq!(dst.seq_len(), 0);
        }
        Ok(())
    }

    #[test]
    fn layer_kv_buffer_elastic_shrink_clamps_to_live_cursor()
    -> Result<(), Box<dyn std::error::Error>> {
        let spec32 = AttentionSpec::new(2, 1, 32, false)?;
        let k_tok = [0.25_f32; 32];
        let v_tok = [-0.5_f32; 32];
        for precision in [KvPrecision::F32, KvPrecision::F16, KvPrecision::Q8_0] {
            let mut buf = LayerKvBuffer::new_with_allocator(
                spec32,
                8,
                precision,
                &fwe_core::elastic::ElasticHeapAllocator,
            )?;
            assert_eq!(buf.allocated_bytes(), 0);
            buf.append_token(&k_tok, &v_tok)?;
            buf.append_token(&k_tok, &v_tok)?;
            let live_bytes = 2 * buf.bytes_per_token();
            assert_eq!(buf.allocated_bytes(), live_bytes);

            buf.reserve_tokens(8)?;
            assert_eq!(buf.allocated_bytes(), 8 * buf.bytes_per_token());

            // Shrinking below `seq_len` (`0 < 2`) must clamp to `seq_len` so active bytes
            // and subsequent writes never index past `committed_len`.
            buf.shrink_tokens(0)?;
            assert_eq!(
                buf.allocated_bytes(),
                live_bytes,
                "shrink_tokens(0) must clamp to live seq_len for {precision:?}"
            );
            let mut stream = Vec::new();
            {
                let mut w = HashingWriter::new(&mut stream);
                buf.write_active(&mut w)?;
            }
            assert_eq!(stream.len(), live_bytes);
            buf.append_token(&k_tok, &v_tok)?;
            assert_eq!(buf.seq_len(), 3);
        }
        Ok(())
    }
}
