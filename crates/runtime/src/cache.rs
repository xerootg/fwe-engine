//! Heap-boxed hybrid KV + Gated DeltaNet state cache for Qwen3.8 inference.
//!
//! Only `LayerKind::FullAttention` layers (16 of 64 in Qwen3.8-27B) allocate token-indexed
//! KV buffers; `LayerKind::LinearAttention` layers (48 of 64) allocate fixed-size recurrent
//! and short-convolution state regardless of context length.

use core::fmt;
use core::sync::atomic::{AtomicU64, Ordering};

use fwe_core::attention::{AttentionError, KvCacheView, KvPrecision};

static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);
use fwe_core::config::{AttentionSpec, LayerIndex, LayerKind, ModelConfig};
use fwe_core::gdn::{GdnError, GdnLayerState};
use fwe_core::quant::{Q8_0_BLOCK_BYTES, QK8_0, f32_to_f16, quantize_q8_0_block};

/// Maximum finite magnitude representable in IEEE-754 binary16.
const F16_MAX_FINITE: f32 = 65_504.0;
/// Maximum finite magnitude representable in a `Q8_0` block without f16 scale overflow.
const Q8_0_MAX_FINITE: f32 = F16_MAX_FINITE * 127.0;

#[derive(Debug, Clone)]
enum KvBacking {
    F32 { keys: Vec<f32>, values: Vec<f32> },
    F16 { keys: Vec<u16>, values: Vec<u16> },
    Q8_0 { keys: Vec<u8>, values: Vec<u8> },
}

/// Pre-allocated KV cache buffer for one full-attention layer up to `max_seq_len`.
#[derive(Debug, Clone)]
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
        if max_seq_len == 0 {
            return Err(CacheError::ZeroMaxSeqLen);
        }
        let backing = match precision {
            KvPrecision::F32 => {
                let elems = max_seq_len
                    .checked_mul(spec.num_key_value_heads())
                    .and_then(|v| v.checked_mul(spec.head_dim()))
                    .ok_or(CacheError::CapacityOverflow)?;
                KvBacking::F32 {
                    keys: vec![0.0_f32; elems],
                    values: vec![0.0_f32; elems],
                }
            }
            KvPrecision::F16 => {
                let elems = max_seq_len
                    .checked_mul(spec.num_key_value_heads())
                    .and_then(|v| v.checked_mul(spec.head_dim()))
                    .ok_or(CacheError::CapacityOverflow)?;
                KvBacking::F16 {
                    keys: vec![0u16; elems],
                    values: vec![0u16; elems],
                }
            }
            KvPrecision::Q8_0 => {
                let head_bytes = precision
                    .head_bytes(spec.head_dim())
                    .map_err(CacheError::Attention)?;
                let total_bytes = max_seq_len
                    .checked_mul(spec.num_key_value_heads())
                    .and_then(|v| v.checked_mul(head_bytes))
                    .ok_or(CacheError::CapacityOverflow)?;
                KvBacking::Q8_0 {
                    keys: vec![0u8; total_bytes],
                    values: vec![0u8; total_bytes],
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

    /// Total heap bytes backing both key and value buffers.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        match &self.backing {
            KvBacking::F32 { keys, values } => (keys.len() + values.len()) * 4,
            KvBacking::F16 { keys, values } => (keys.len() + values.len()) * 2,
            KvBacking::Q8_0 { keys, values } => keys.len() + values.len(),
        }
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
        match &mut self.backing {
            KvBacking::F32 { keys, values } => {
                let base = self.seq_len * token_stride;
                keys[base..base + token_stride].copy_from_slice(key);
                values[base..base + token_stride].copy_from_slice(value);
            }
            KvBacking::F16 { keys, values } => {
                let base = self.seq_len * token_stride;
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

    /// Returns a validated `KvCacheView` covering all `seq_len` currently cached tokens.
    pub fn as_view(&self) -> Result<KvCacheView<'_>, CacheError> {
        let token_stride = self.spec.num_key_value_heads() * self.spec.head_dim();
        match &self.backing {
            KvBacking::F32 { keys, values } => {
                let used = self.seq_len * token_stride;
                KvCacheView::new(self.spec, &keys[..used], &values[..used], self.seq_len)
            }
            KvBacking::F16 { keys, values } => {
                let used = self.seq_len * token_stride;
                KvCacheView::new_f16(self.spec, &keys[..used], &values[..used], self.seq_len)
            }
            KvBacking::Q8_0 { keys, values } => {
                let token_bytes = (token_stride / QK8_0) * Q8_0_BLOCK_BYTES;
                let used = self.seq_len * token_bytes;
                KvCacheView::new_q8_0(self.spec, &keys[..used], &values[..used], self.seq_len)
            }
        }
        .map_err(CacheError::Attention)
    }
}

/// Per-layer state slot matching `ModelConfig::layer_kinds()`.
#[derive(Debug, Clone)]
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
}

impl HybridLayerCache {
    /// Pre-allocates all trunk and MTP layer states on the heap for `max_seq_len` at `kv_precision`.
    pub fn new_boxed(
        model: &ModelConfig,
        max_seq_len: usize,
        kv_precision: KvPrecision,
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
                    layers.push(LayerStateSlot::FullAttention(LayerKvBuffer::new(
                        model.attention(),
                        max_seq_len,
                        kv_precision,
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
            Some(LayerKvBuffer::new(
                model.attention(),
                max_seq_len,
                kv_precision,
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

    #[must_use]
    pub(crate) const fn generation(&self) -> u64 {
        self.generation
    }

    #[must_use]
    pub(crate) const fn pass_seq(&self) -> u64 {
        self.pass_seq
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
            mtp.rollback_to(target_mtp)?;
        }
        self.trunk_position = snap.trunk_position;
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
        self.pass_seq = self.pass_seq.wrapping_add(1);
        Ok(())
    }

    pub(crate) fn layer_mut(&mut self, index: LayerIndex) -> Option<&mut LayerStateSlot> {
        self.layers.get_mut(index.get())
    }

    pub(crate) fn mtp_kv_mut(&mut self) -> Option<&mut LayerKvBuffer> {
        self.mtp_kv.as_mut()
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
            Self::InvalidSnapshot => {
                write!(
                    f,
                    "trunk snapshot is uninitialized or does not match cache geometry"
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
        let mut cache = HybridLayerCache::new_boxed(&model, 256, KvPrecision::Q8_0)?;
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
}
