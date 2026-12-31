//! Hybrid Qwen4 MoE (`qwen4_moe_text` / GGUF `qwen4exp`) K-column forward runner and cache.
//!
//! Orchestrates all Qwen4-35B-A3B blocks with zero hot-path heap allocations:
//! - Multi-stream GatedResidual Hyper-Connections (`hc_count = 4`, `hc_lowrank = 256`)
//! - Layer-1 Per-Layer N-gram Embedding (PLE / Engram) lookup, signed-sqrt gate, and dilated Conv1d
//! - 30 Gated DeltaNet linear-attention layers (`GdnOutputGateAct::Sigmoid`)
//! - 10 Qwen Sparse Attention (QSA) layers with block-compressed Indexer (`compress = 4`, `budget = 2048`)
//! - Sparse MoE FFN (`256` experts top-`8` + sigmoid-gated shared expert)
//! - Optional MTP layer (`blk.40`) operating on the pre-collapse HC-wide trunk residual (and chained MTP)
//! - Reusable zero-allocation `Qwen4TrunkSnapshot` rollback for speculative decode and prefix caching

use core::fmt;
use core::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use fwe_core::attention::{
    AttentionColumn, AttentionError, KvCacheView, KvPositionSet, KvPrecision, SparseGqaColumn,
    execute_sparse_gqa_columns_reference, prepare_k_step, prepare_qkv_step, sparse_gqa_decode_step,
};
use fwe_core::config::{AttentionSpec, LayerKind};
use fwe_core::gdn::{
    GdnDecayConvention, GdnError, GdnHeadMapping, GdnHostStep, GdnLayerState, GdnSnapshotOut,
};
use fwe_core::ops::{
    GdnOutputGateAct, MathError, RmsNormConvention, grouped_rms_norm_with_convention,
    rms_norm_with_convention,
};
use fwe_core::qwen4::{
    PleState, QsaIndexerCache, QsaIndexerColumn, QsaIndexerSpec, Qwen4Config, Qwen4Error,
    execute_qsa_indexer_scores_reference, hc_apply_gates_and_mean, hc_combine_in_place,
    hc_compute_inject_alpha, hc_init_streams, hc_scale_and_silu_in_place, moe_route_top_k,
    ple_build_ngram_window, ple_compute_row_indices, ple_gate_conv_and_inject,
};
use fwe_core::rope::{MropePosition, RopeError, RopeTable};
use fwe_core::tensor::{MAX_BATCH_COLUMNS, MAX_DECODE_COLUMNS};

use crate::cache::{CacheError, LayerCache, LayerKvBuffer, PrefixEpochRuns};
use crate::runner::{DraftHead, ModelRunner};
use crate::seq_state::{SeqFamily, SeqState};
use crate::stage_digest::{StageDigest, StageId, fork_fnv1a64_f32};
use crate::state_io::{self, HashingReader, HashingWriter, StateIoError};

static NEXT_QWEN4_CACHE_ID: AtomicU64 = AtomicU64::new(1);

/// Per-layer recurrent/KV/indexer slot for a `Qwen4Cache`.
#[derive(Debug)]
enum Qwen4LayerSlot {
    Linear(Box<GdnLayerState>),
    Full {
        kv: LayerKvBuffer,
        indexer: Box<QsaIndexerCache>,
    },
}

/// Heap-allocated hybrid cache for Qwen4-35B-A3B (`GDN` + `QSA KV` + `QSA Indexer` + `PLE` + `MTP`).
#[derive(Debug)]
pub struct Qwen4Cache {
    cache_id: u64,
    generation: u64,
    config: Qwen4Config,
    max_seq_len: usize,
    seq_len: usize,
    poisoned: bool,
    layers: Vec<Qwen4LayerSlot>,
    ple_state: Option<Box<PleState>>,
    mtp_kv: Option<LayerKvBuffer>,
    mtp_indexer: Option<Box<QsaIndexerCache>>,
    /// Write epochs of the trunk sequence, stamping sequence checkpoints.
    trunk_epochs: PrefixEpochRuns,
    /// Write epochs of the MTP draft KV/indexer cursor.
    mtp_epochs: PrefixEpochRuns,
}

#[derive(Debug, Clone)]
struct GdnSavedState {
    conv_window: Box<[f32]>,
    recurrent_state: Box<[f32]>,
}

/// Reusable snapshot of Qwen4 trunk + MTP state for atomic O(1) KV/Indexer rollback + exact
/// GDN/PLE restore with zero hot-path allocations.
#[derive(Debug, Clone)]
pub struct Qwen4TrunkSnapshot {
    cache_id: u64,
    generation: Option<u64>,
    seq_len: usize,
    mtp_seq_len: Option<usize>,
    last_trunk_col_pos: Option<usize>,
    last_trunk_hidden: Box<[f32]>,
    linear_states: Vec<GdnSavedState>,
    ple_state: Option<Box<PleState>>,
    accel_gdn_snap_seq: Option<u64>,
}

/// Per-stage nanosecond timing accumulators for `Qwen4Runner` (zero overhead when disabled).
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4ForwardProfile {
    pub ple_ns: u64,
    pub hc_ns: u64,
    pub gdn_ns: u64,
    pub gdn_step_ns: u64,
    pub qsa_ns: u64,
    pub moe_router_ns: u64,
    pub moe_routed_ns: u64,
    pub moe_shared_ns: u64,
    pub lm_head_ns: u64,
    pub mtp_ns: u64,
    pub trunk_calls: u64,
    pub trunk_tokens: u64,
}

impl Qwen4TrunkSnapshot {
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[must_use]
    pub const fn mtp_seq_len(&self) -> Option<usize> {
        self.mtp_seq_len
    }
}

impl Qwen4Cache {
    /// Allocates all Qwen4 layer caches on the heap for up to `max_seq_len` tokens.
    pub fn new_boxed(
        config: Qwen4Config,
        max_seq_len: usize,
        kv_precision: KvPrecision,
    ) -> Result<Box<Self>, Qwen4RunnerError> {
        Self::new_boxed_with_allocator(
            config,
            max_seq_len,
            kv_precision,
            &fwe_core::elastic::EagerHeapAllocator,
        )
    }

    /// Allocates the layer caches over `allocator`'s backing: the eager allocator commits
    /// every layer's whole `max_seq_len` span up front, elastic allocators start empty and
    /// grow through [`LayerCache::reserve_kv_cells`].
    pub fn new_boxed_with_allocator(
        config: Qwen4Config,
        max_seq_len: usize,
        kv_precision: KvPrecision,
        allocator: &dyn fwe_core::elastic::ElasticAllocator,
    ) -> Result<Box<Self>, Qwen4RunnerError> {
        if max_seq_len == 0 {
            return Err(Qwen4RunnerError::Cache(CacheError::ZeroMaxSeqLen));
        }
        if max_seq_len > config.max_position_embeddings() {
            return Err(Qwen4RunnerError::Cache(CacheError::ExceedsModelContext {
                requested: max_seq_len,
                max_position_embeddings: config.max_position_embeddings(),
            }));
        }
        if !config.attention().output_gate() {
            return Err(Qwen4RunnerError::Attention(
                AttentionError::MissingOutputGate,
            ));
        }
        if config.mtp().num_hidden_layers() > 1 {
            return Err(Qwen4RunnerError::Cache(CacheError::UnsupportedMtpDepth {
                count: config.mtp().num_hidden_layers(),
            }));
        }
        if config.mtp().num_hidden_layers() == 1 && config.mtp().dedicated_embeddings() {
            return Err(Qwen4RunnerError::MtpNotSupported);
        }

        let mut layers = Vec::with_capacity(config.num_layers());
        for &kind in config.layer_kinds() {
            match kind {
                LayerKind::LinearAttention => {
                    let gdn = GdnLayerState::new_boxed(config.linear_attention())?;
                    layers.push(Qwen4LayerSlot::Linear(gdn));
                }
                LayerKind::FullAttention => {
                    let kv = LayerKvBuffer::new_with_allocator(
                        config.attention(),
                        max_seq_len,
                        kv_precision,
                        allocator,
                    )?;
                    let indexer = QsaIndexerCache::new_boxed_with_allocator(
                        config.indexer(),
                        max_seq_len,
                        allocator,
                    )?;
                    layers.push(Qwen4LayerSlot::Full { kv, indexer });
                }
            }
        }

        let ple_state = match config.ple() {
            Some(ple_spec) => Some(PleState::new_boxed(ple_spec, config.hc_dim())?),
            None => None,
        };

        let (mtp_kv, mtp_indexer) = if config.mtp().num_hidden_layers() == 1 {
            (
                Some(LayerKvBuffer::new_with_allocator(
                    config.attention(),
                    max_seq_len,
                    kv_precision,
                    allocator,
                )?),
                Some(QsaIndexerCache::new_boxed_with_allocator(
                    config.indexer(),
                    max_seq_len,
                    allocator,
                )?),
            )
        } else {
            (None, None)
        };

        let cache_id = NEXT_QWEN4_CACHE_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(Self {
            cache_id,
            generation: 0,
            config,
            max_seq_len,
            seq_len: 0,
            poisoned: false,
            layers,
            ple_state,
            mtp_kv,
            mtp_indexer,
            trunk_epochs: PrefixEpochRuns::new(),
            mtp_epochs: PrefixEpochRuns::new(),
        }))
    }

    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    #[must_use]
    pub const fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    #[must_use]
    const fn cache_id(&self) -> u64 {
        self.cache_id
    }

    /// Bytes physically backing the KV-carrying layers right now (the fixed recurrent
    /// state is not counted).
    #[must_use]
    pub fn committed_kv_bytes(&self) -> usize {
        let mut total = self
            .mtp_kv
            .as_ref()
            .map_or(0, LayerKvBuffer::allocated_bytes)
            .saturating_add(
                self.mtp_indexer
                    .as_deref()
                    .map_or(0, QsaIndexerCache::committed_bytes),
            );
        for slot in &self.layers {
            if let Qwen4LayerSlot::Full { kv, indexer } = slot {
                total = total
                    .saturating_add(kv.allocated_bytes())
                    .saturating_add(indexer.committed_bytes());
            }
        }
        total
    }

    /// The `(reset_epoch, write_epoch)` stamp of trunk position `pos`.
    fn trunk_stamp_at(&self, pos: usize) -> Option<(u64, u64)> {
        self.trunk_epochs.stamp_at(pos)
    }

    /// The `(reset_epoch, write_epoch)` stamp of MTP draft position `pos`.
    fn mtp_stamp_at(&self, pos: usize) -> Option<(u64, u64)> {
        self.mtp_epochs.stamp_at(pos)
    }

    /// Commits a trunk advance to `new_seq_len`, stamping the checkpoint write epochs.
    fn commit_trunk_advance(&mut self, new_seq_len: usize) {
        self.seq_len = new_seq_len;
        self.trunk_epochs.record_advance(new_seq_len);
    }

    /// Commits a fully streamed-in sequence state: adopts `n` as the sequence length with
    /// fresh write epochs, resets and re-advances the MTP epochs, and clears the poison flag.
    fn commit_restored_state(&mut self, n: usize, mtp_seq_len: Option<usize>) {
        self.seq_len = n;
        self.trunk_epochs.reset();
        self.trunk_epochs.record_advance(n);
        self.mtp_epochs.reset();
        if let Some(m) = mtp_seq_len
            && m > 0
        {
            self.mtp_epochs.record_advance(m);
        }
        self.generation = self.generation.wrapping_add(1);
        self.poisoned = false;
    }

    /// Records an MTP draft KV/indexer append (the new cursor length is read from the
    /// indexer cache, which advances in lockstep with the draft KV).
    fn record_mtp_advance(&mut self) {
        if let Some(len) = self.mtp_indexer.as_deref().map(QsaIndexerCache::seq_len) {
            self.mtp_epochs.record_advance(len);
        }
    }

    /// Validates and restores a sequence checkpoint: rewinds every full-attention KV and
    /// indexer cursor (and the optional MTP draft pair) to `n` in place, and restores every
    /// linear-attention layer and the PLE state from the checkpoint's copies.
    fn restore_checkpoint_state(
        &mut self,
        n: usize,
        linear_states: &[GdnSavedState],
        ple_state: Option<&PleState>,
        mtp_seq_len: Option<usize>,
        trunk_stamp: (u64, u64),
        mtp_stamp: Option<(u64, u64)>,
    ) -> Result<(), Qwen4RunnerError> {
        if self.poisoned {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        if !self.trunk_epochs.matches_stamp(n, trunk_stamp) {
            return Err(Qwen4RunnerError::CheckpointStale);
        }
        match (mtp_seq_len, self.mtp_kv.as_ref(), self.mtp_indexer.as_ref()) {
            (Some(m), Some(_), Some(_)) => {
                let Some(stamp) = mtp_stamp else {
                    return Err(Qwen4RunnerError::CheckpointStale);
                };
                if !self.mtp_epochs.matches_stamp(m, stamp) {
                    return Err(Qwen4RunnerError::CheckpointStale);
                }
            }
            (None, None, None) => {}
            _ => return Err(Qwen4RunnerError::SnapshotCacheMismatch),
        }
        if n > self.seq_len {
            return Err(Qwen4RunnerError::InvalidRollback {
                target: n,
                current: self.seq_len,
            });
        }
        // Pre-validate every cursor and restored layer geometry before mutating any state.
        let mut lin_idx = 0usize;
        for slot in &self.layers {
            match slot {
                Qwen4LayerSlot::Linear(gdn) => {
                    let Some(saved) = linear_states.get(lin_idx) else {
                        return Err(Qwen4RunnerError::SnapshotCacheMismatch);
                    };
                    if saved.conv_window.len() != gdn.conv_window().len()
                        || saved.recurrent_state.len() != gdn.recurrent_state().len()
                    {
                        return Err(Qwen4RunnerError::SnapshotCacheMismatch);
                    }
                    lin_idx += 1;
                }
                Qwen4LayerSlot::Full { kv, indexer } => {
                    if n > kv.seq_len() || n > indexer.seq_len() {
                        return Err(Qwen4RunnerError::InvalidRollback {
                            target: n,
                            current: kv.seq_len().min(indexer.seq_len()),
                        });
                    }
                }
            }
        }
        if lin_idx != linear_states.len() {
            return Err(Qwen4RunnerError::SnapshotCacheMismatch);
        }
        if self.ple_state.is_some() != ple_state.is_some() {
            return Err(Qwen4RunnerError::SnapshotCacheMismatch);
        }
        if let (Some(target_mtp), Some(kv), Some(idx)) =
            (mtp_seq_len, self.mtp_kv.as_ref(), self.mtp_indexer.as_ref())
            && (target_mtp > kv.seq_len() || target_mtp > idx.seq_len())
        {
            return Err(Qwen4RunnerError::InvalidRollback {
                target: target_mtp,
                current: kv.seq_len().min(idx.seq_len()),
            });
        }

        // Poison during mutation; clear only after every layer commits cleanly.
        self.poisoned = true;
        let mut lin_idx = 0usize;
        for slot in &mut self.layers {
            match slot {
                Qwen4LayerSlot::Linear(gdn) => {
                    let saved = &linear_states[lin_idx];
                    gdn.restore_state(&saved.conv_window, &saved.recurrent_state)?;
                    lin_idx += 1;
                }
                Qwen4LayerSlot::Full { kv, indexer } => {
                    kv.rollback_to(n)?;
                    indexer.truncate_to(n)?;
                }
            }
        }
        if let (Some(dst), Some(src)) = (self.ple_state.as_mut(), ple_state) {
            dst.copy_from(src)?;
        }
        if let (Some(target_mtp), Some(kv), Some(idx)) =
            (mtp_seq_len, self.mtp_kv.as_mut(), self.mtp_indexer.as_mut())
        {
            let prev_mtp = idx.seq_len();
            kv.rollback_to(target_mtp)?;
            idx.truncate_to(target_mtp)?;
            if target_mtp < prev_mtp {
                self.mtp_epochs.record_rewind(target_mtp);
            }
        }
        self.seq_len = n;
        self.trunk_epochs.record_rewind(n);
        self.generation = self.generation.wrapping_add(1);
        self.poisoned = false;
        Ok(())
    }

    fn rollback_mtp_to_filtered(
        &mut self,
        new_seq_len: usize,
        accel_mtp_qsa: bool,
    ) -> Result<(), Qwen4RunnerError> {
        if self.poisoned {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        let (Some(kv), Some(idx)) = (self.mtp_kv.as_mut(), self.mtp_indexer.as_mut()) else {
            return Err(Qwen4RunnerError::MtpNotSupported);
        };
        if !accel_mtp_qsa && kv.seq_len() != idx.seq_len() {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        let prev_len = idx.seq_len();
        if new_seq_len > prev_len {
            return Err(Qwen4RunnerError::InvalidRollback {
                target: new_seq_len,
                current: prev_len,
            });
        }
        if !accel_mtp_qsa {
            kv.rollback_to(new_seq_len)?;
        }
        idx.truncate_to(new_seq_len)?;
        if new_seq_len < prev_len {
            self.generation = self.generation.wrapping_add(1);
            self.mtp_epochs.record_rewind(new_seq_len);
        }
        Ok(())
    }

    fn capture_trunk_snapshot_filtered(
        &self,
        snapshot: &mut Qwen4TrunkSnapshot,
        accel_gdn_layers: Option<&[bool]>,
        accel_qsa_layers: Option<&[bool]>,
        accel_mtp_qsa: bool,
    ) -> Result<(), Qwen4RunnerError> {
        if self.poisoned {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        if snapshot.cache_id != self.cache_id {
            return Err(Qwen4RunnerError::SnapshotCacheMismatch);
        }
        let mtp_seq = match (self.mtp_kv.as_ref(), self.mtp_indexer.as_ref()) {
            (Some(kv), Some(idx)) => {
                if !accel_mtp_qsa && kv.seq_len() != idx.seq_len() {
                    return Err(Qwen4RunnerError::CachePoisoned);
                }
                Some(idx.seq_len())
            }
            (None, None) => None,
            _ => return Err(Qwen4RunnerError::CachePoisoned),
        };
        if snapshot.mtp_seq_len.is_some() != mtp_seq.is_some()
            || snapshot.ple_state.is_some() != self.ple_state.is_some()
            || snapshot.last_trunk_hidden.len() != self.config.hc_dim()
        {
            return Err(Qwen4RunnerError::SnapshotCacheMismatch);
        }
        let mut lin_idx = 0usize;
        for (layer_idx, slot) in self.layers.iter().enumerate() {
            match slot {
                Qwen4LayerSlot::Linear(gdn) => {
                    let Some(dst) = snapshot.linear_states.get(lin_idx) else {
                        return Err(Qwen4RunnerError::SnapshotCacheMismatch);
                    };
                    if dst.conv_window.len() != gdn.conv_window().len()
                        || dst.recurrent_state.len() != gdn.recurrent_state().len()
                    {
                        return Err(Qwen4RunnerError::SnapshotCacheMismatch);
                    }
                    lin_idx += 1;
                }
                Qwen4LayerSlot::Full { kv, indexer } => {
                    let on_accel = accel_qsa_layers
                        .and_then(|flags| flags.get(layer_idx).copied())
                        .unwrap_or(false);
                    if (!on_accel && kv.seq_len() != self.seq_len)
                        || indexer.seq_len() != self.seq_len
                    {
                        return Err(Qwen4RunnerError::CachePoisoned);
                    }
                }
            }
        }
        if lin_idx != snapshot.linear_states.len() {
            return Err(Qwen4RunnerError::SnapshotCacheMismatch);
        }

        let mut lin_idx = 0usize;
        for (layer_idx, slot) in self.layers.iter().enumerate() {
            if let Qwen4LayerSlot::Linear(gdn) = slot {
                let on_accel = accel_gdn_layers
                    .and_then(|flags| flags.get(layer_idx).copied())
                    .unwrap_or(false);
                if !on_accel {
                    let dst = &mut snapshot.linear_states[lin_idx];
                    dst.conv_window.copy_from_slice(gdn.conv_window());
                    dst.recurrent_state.copy_from_slice(gdn.recurrent_state());
                }
                lin_idx += 1;
            }
        }
        if let (Some(dst), Some(src)) = (snapshot.ple_state.as_mut(), self.ple_state.as_ref()) {
            dst.copy_from(src)?;
        }
        snapshot.generation = Some(self.generation);
        snapshot.seq_len = self.seq_len;
        snapshot.mtp_seq_len = mtp_seq;
        snapshot.last_trunk_col_pos = None;
        snapshot.accel_gdn_snap_seq = None;
        Ok(())
    }

    fn restore_trunk_filtered(
        &mut self,
        snapshot: &Qwen4TrunkSnapshot,
        accel_gdn_layers: Option<&[bool]>,
        accel_qsa_layers: Option<&[bool]>,
        accel_mtp_qsa: bool,
    ) -> Result<(), Qwen4RunnerError> {
        if snapshot.cache_id != self.cache_id {
            return Err(Qwen4RunnerError::SnapshotCacheMismatch);
        }
        if snapshot.generation != Some(self.generation) {
            return Err(Qwen4RunnerError::StaleSnapshot);
        }
        if snapshot.seq_len > self.seq_len {
            return Err(Qwen4RunnerError::InvalidRollback {
                target: snapshot.seq_len,
                current: self.seq_len,
            });
        }
        // Pre-validate every layer and MTP cursor before mutating any state.
        let mut lin_idx = 0usize;
        for (layer_idx, slot) in self.layers.iter().enumerate() {
            match slot {
                Qwen4LayerSlot::Linear(gdn) => {
                    let Some(saved) = snapshot.linear_states.get(lin_idx) else {
                        return Err(Qwen4RunnerError::SnapshotCacheMismatch);
                    };
                    if saved.conv_window.len() != gdn.conv_window().len()
                        || saved.recurrent_state.len() != gdn.recurrent_state().len()
                    {
                        return Err(Qwen4RunnerError::SnapshotCacheMismatch);
                    }
                    lin_idx += 1;
                }
                Qwen4LayerSlot::Full { kv, indexer } => {
                    let on_accel = accel_qsa_layers
                        .and_then(|flags| flags.get(layer_idx).copied())
                        .unwrap_or(false);
                    if (!on_accel && snapshot.seq_len > kv.seq_len())
                        || snapshot.seq_len > indexer.seq_len()
                    {
                        return Err(Qwen4RunnerError::InvalidRollback {
                            target: snapshot.seq_len,
                            current: if on_accel {
                                indexer.seq_len()
                            } else {
                                kv.seq_len().min(indexer.seq_len())
                            },
                        });
                    }
                }
            }
        }
        if lin_idx != snapshot.linear_states.len() {
            return Err(Qwen4RunnerError::SnapshotCacheMismatch);
        }
        if self.ple_state.is_some() != snapshot.ple_state.is_some()
            || snapshot.last_trunk_hidden.len() != self.config.hc_dim()
        {
            return Err(Qwen4RunnerError::SnapshotCacheMismatch);
        }
        if let Some(col_pos) = snapshot.last_trunk_col_pos
            && col_pos >= snapshot.seq_len
        {
            return Err(Qwen4RunnerError::SnapshotCacheMismatch);
        }
        match (
            snapshot.mtp_seq_len,
            self.mtp_kv.as_ref(),
            self.mtp_indexer.as_ref(),
        ) {
            (Some(target_mtp), Some(kv), Some(idx)) => {
                if (!accel_mtp_qsa && target_mtp > kv.seq_len()) || target_mtp > idx.seq_len() {
                    return Err(Qwen4RunnerError::InvalidRollback {
                        target: target_mtp,
                        current: if accel_mtp_qsa {
                            idx.seq_len()
                        } else {
                            kv.seq_len().min(idx.seq_len())
                        },
                    });
                }
            }
            (None, None, None) => {}
            _ => return Err(Qwen4RunnerError::SnapshotCacheMismatch),
        }

        // Poison during mutation; clear only after every layer commits cleanly.
        self.poisoned = true;
        let mut lin_idx = 0usize;
        for (layer_idx, slot) in self.layers.iter_mut().enumerate() {
            match slot {
                Qwen4LayerSlot::Linear(gdn) => {
                    let on_accel = accel_gdn_layers
                        .and_then(|flags| flags.get(layer_idx).copied())
                        .unwrap_or(false);
                    if !on_accel {
                        let saved = &snapshot.linear_states[lin_idx];
                        gdn.restore_state(&saved.conv_window, &saved.recurrent_state)?;
                    }
                    lin_idx += 1;
                }
                Qwen4LayerSlot::Full { kv, indexer } => {
                    let on_accel = accel_qsa_layers
                        .and_then(|flags| flags.get(layer_idx).copied())
                        .unwrap_or(false);
                    if !on_accel {
                        kv.rollback_to(snapshot.seq_len)?;
                    }
                    indexer.truncate_to(snapshot.seq_len)?;
                }
            }
        }
        if let (Some(dst), Some(src)) = (self.ple_state.as_mut(), snapshot.ple_state.as_ref()) {
            dst.copy_from(src)?;
        }
        if let (Some(target_mtp), Some(kv), Some(idx)) = (
            snapshot.mtp_seq_len,
            self.mtp_kv.as_mut(),
            self.mtp_indexer.as_mut(),
        ) {
            let prev_mtp = idx.seq_len();
            if !accel_mtp_qsa {
                kv.rollback_to(target_mtp)?;
            }
            idx.truncate_to(target_mtp)?;
            if target_mtp < prev_mtp {
                self.mtp_epochs.record_rewind(target_mtp);
            }
        }
        self.seq_len = snapshot.seq_len;
        self.trunk_epochs.record_rewind(snapshot.seq_len);
        self.generation = self.generation.wrapping_add(1);
        self.poisoned = false;
        Ok(())
    }
}

impl LayerCache for Qwen4Cache {
    type Snapshot = Qwen4TrunkSnapshot;
    type Error = Qwen4RunnerError;

    fn reset(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.seq_len = 0;
        self.poisoned = false;
        self.trunk_epochs.reset();
        self.mtp_epochs.reset();
        for slot in &mut self.layers {
            match slot {
                Qwen4LayerSlot::Linear(gdn) => gdn.reset(),
                Qwen4LayerSlot::Full { kv, indexer } => {
                    kv.reset();
                    indexer.reset();
                }
            }
        }
        if let Some(ref mut ple) = self.ple_state {
            ple.reset();
        }
        if let Some(ref mut kv) = self.mtp_kv {
            kv.reset();
        }
        if let Some(ref mut idx) = self.mtp_indexer {
            idx.reset();
        }
    }

    fn rollback_mtp_to(&mut self, new_seq_len: usize) -> Result<(), Self::Error> {
        self.rollback_mtp_to_filtered(new_seq_len, false)
    }

    fn mtp_seq_len(&self) -> Option<usize> {
        self.mtp_indexer.as_deref().map(QsaIndexerCache::seq_len)
    }

    fn allocate_trunk_snapshot(&self) -> Result<Box<Self::Snapshot>, Self::Error> {
        let mut linear_states = Vec::with_capacity(self.config.linear_attention_layer_count());
        for slot in &self.layers {
            if let Qwen4LayerSlot::Linear(gdn) = slot {
                linear_states.push(GdnSavedState {
                    conv_window: vec![0.0_f32; gdn.conv_window().len()].into_boxed_slice(),
                    recurrent_state: vec![0.0_f32; gdn.recurrent_state().len()].into_boxed_slice(),
                });
            }
        }
        let ple_state = match self.config.ple() {
            Some(ple_spec) => Some(PleState::new_boxed(ple_spec, self.config.hc_dim())?),
            None => None,
        };
        Ok(Box::new(Qwen4TrunkSnapshot {
            cache_id: self.cache_id,
            generation: None,
            seq_len: 0,
            mtp_seq_len: self.mtp_kv.as_ref().map(|_| 0),
            last_trunk_col_pos: None,
            last_trunk_hidden: vec![0.0_f32; self.config.hc_dim()].into_boxed_slice(),
            linear_states,
            ple_state,
            accel_gdn_snap_seq: None,
        }))
    }

    fn capture_trunk_snapshot(&self, snapshot: &mut Self::Snapshot) -> Result<(), Self::Error> {
        self.capture_trunk_snapshot_filtered(snapshot, None, None, false)
    }

    fn restore_trunk(&mut self, snapshot: &Self::Snapshot) -> Result<(), Self::Error> {
        self.restore_trunk_filtered(snapshot, None, None, false)
    }

    fn allocated_bytes(&self) -> usize {
        let mut total = self
            .ple_state
            .as_deref()
            .map_or(0, PleState::allocated_bytes)
            .saturating_add(
                self.mtp_kv
                    .as_ref()
                    .map_or(0, LayerKvBuffer::allocated_bytes),
            )
            .saturating_add(
                self.mtp_indexer
                    .as_deref()
                    .map_or(0, QsaIndexerCache::allocated_bytes),
            );
        for slot in &self.layers {
            let slot_bytes = match slot {
                Qwen4LayerSlot::Linear(gdn) => gdn.allocated_bytes(),
                Qwen4LayerSlot::Full { kv, indexer } => kv
                    .allocated_bytes()
                    .saturating_add(indexer.allocated_bytes()),
            };
            total = total.saturating_add(slot_bytes);
        }
        total
    }

    fn committed_kv_bytes(&self) -> usize {
        Qwen4Cache::committed_kv_bytes(self)
    }

    fn kv_bytes_per_cell(&self) -> usize {
        let mut per_cell = 0_usize;
        for slot in &self.layers {
            if let Qwen4LayerSlot::Full { kv, .. } = slot {
                per_cell = per_cell
                    .saturating_add(kv.bytes_per_token())
                    .saturating_add(QsaIndexerCache::bytes_per_token(self.config.indexer()));
            }
        }
        if self.mtp_kv.is_some() {
            per_cell = per_cell
                .saturating_add(
                    self.mtp_kv
                        .as_ref()
                        .map_or(0, LayerKvBuffer::bytes_per_token),
                )
                .saturating_add(QsaIndexerCache::bytes_per_token(self.config.indexer()));
        }
        per_cell
    }

    fn reserve_kv_cells(&mut self, target_cells: usize) -> Result<(), Self::Error> {
        for slot in &mut self.layers {
            if let Qwen4LayerSlot::Full { kv, indexer } = slot {
                kv.reserve_tokens(target_cells)?;
                indexer.reserve_tokens(target_cells)?;
            }
        }
        if let Some(kv) = &mut self.mtp_kv {
            kv.reserve_tokens(target_cells)?;
        }
        if let Some(idx) = &mut self.mtp_indexer {
            idx.reserve_tokens(target_cells)?;
        }
        Ok(())
    }

    fn shrink_kv_cells(&mut self, keep_cells: usize) -> Result<(), Self::Error> {
        // Every `shrink_tokens` clamps to its owner's active length, so resident tokens
        // are never discarded.
        for slot in &mut self.layers {
            if let Qwen4LayerSlot::Full { kv, indexer } = slot {
                kv.shrink_tokens(keep_cells)?;
                indexer.shrink_tokens(keep_cells)?;
            }
        }
        if let Some(kv) = &mut self.mtp_kv {
            kv.shrink_tokens(keep_cells)?;
        }
        if let Some(idx) = &mut self.mtp_indexer {
            idx.shrink_tokens(keep_cells)?;
        }
        Ok(())
    }
}

/// Backend-agnostic weight and projection contract for Qwen4-35B-A3B (`qwen4exp`).
pub trait Qwen4WeightProvider {
    /// Weight-offset convention for all RMSNorm weights except `ssm_norm` (`Effective` for GGUF,
    /// `ZeroCentered` for raw HF safetensors).
    fn rms_norm_convention(&self) -> RmsNormConvention {
        RmsNormConvention::Effective
    }

    /// Decay storage convention for GDN `ssm_a` (`NegExpA` for GGUF, `LogA` for raw HF).
    fn gdn_decay_convention(&self) -> GdnDecayConvention {
        GdnDecayConvention::NegExpA
    }

    /// GDN value-to-key head mapping (`Cyclic` for GGUF, `Grouped` for raw HF).
    fn gdn_head_mapping(&self) -> GdnHeadMapping {
        GdnHeadMapping::Cyclic
    }

    fn embed_tokens(&mut self, token_ids: &[u32], out: &mut [f32]) -> Result<(), Qwen4RunnerError>;

    fn ple_lookup_concat(
        &mut self,
        row_indices: &[u64],
        out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError>;

    fn hc_attn_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError>;

    fn project_hc_attn_down_inject(
        &mut self,
        layer: usize,
        normed_streams: &[f32],
        k: usize,
        down_out: &mut [f32],
        inject_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError>;

    fn project_hc_attn_up(
        &mut self,
        layer: usize,
        low_rank: &[f32],
        k: usize,
        up_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError>;

    fn hc_ffn_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError>;

    fn project_hc_ffn_down_inject(
        &mut self,
        layer: usize,
        normed_streams: &[f32],
        k: usize,
        down_out: &mut [f32],
        inject_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError>;

    fn project_hc_ffn_up(
        &mut self,
        layer: usize,
        low_rank: &[f32],
        k: usize,
        up_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError>;

    fn output_hc_norm_weight(&self) -> Result<&[f32], Qwen4RunnerError>;

    fn project_output_hc_down(
        &mut self,
        normed_streams: &[f32],
        k: usize,
        down_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError>;

    fn project_output_hc_up(
        &mut self,
        low_rank: &[f32],
        k: usize,
        up_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError>;

    // --- PLE / Engram ---

    fn project_ple_kv(
        &mut self,
        layer: usize,
        ple_emb: &[f32],
        k: usize,
        key_out: &mut [f32],
        value_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError>;

    fn ple_norm_key_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError>;
    fn ple_norm_query_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError>;
    fn ple_norm_conv_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError>;
    fn ple_conv1d_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError>;

    // --- GDN linear attention ---

    fn project_linear_qkv_gate(
        &mut self,
        layer: usize,
        x: &[f32],
        k: usize,
        qkv_out: &mut [f32],
        z_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError>;

    fn project_linear_beta_alpha(
        &mut self,
        layer: usize,
        x: &[f32],
        k: usize,
        beta_out: &mut [f32],
        alpha_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError>;

    fn linear_conv1d_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError>;
    fn linear_a_param(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError>;
    fn linear_dt_bias(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError>;
    fn linear_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError>;

    fn project_linear_out(
        &mut self,
        layer: usize,
        y: &[f32],
        k: usize,
        out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError>;

    // --- QSA full sparse attention + Indexer ---

    #[allow(clippy::too_many_arguments)]
    fn project_qsa_qkv(
        &mut self,
        layer: usize,
        x: &[f32],
        k: usize,
        q_gate_out: &mut [f32],
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError>;

    fn qsa_q_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError>;
    fn qsa_k_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError>;

    fn project_indexer_qk(
        &mut self,
        layer: usize,
        x: &[f32],
        k: usize,
        idx_q_out: &mut [f32],
        idx_k_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError>;

    fn indexer_q_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError>;
    fn indexer_k_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError>;

    fn project_qsa_out(
        &mut self,
        layer: usize,
        attn_out: &[f32],
        k: usize,
        out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError>;

    // --- MoE FFN + Shared Expert ---

    fn project_moe_router(
        &mut self,
        layer: usize,
        x: &[f32],
        k: usize,
        router_logits_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError>;

    /// Evaluates active routed MoE experts for one column `x_col` (`h`) into `out_col` (`h`).
    ///
    /// Precondition: `expert_indices.len() == expert_weights.len() <= config.moe().experts_per_tok()`.
    fn execute_moe_routed_experts(
        &mut self,
        layer: usize,
        x_col: &[f32],
        expert_indices: &[usize],
        expert_weights: &[f32],
        out_col: &mut [f32],
    ) -> Result<(), Qwen4RunnerError>;

    /// Executes K-column batched routed MoE experts across `x` (`k * hidden_size`), writing
    /// `out` (`k * hidden_size`), where `expert_indices` and `expert_weights` hold `k * top_k`
    /// entries in `[col * top_k + j]` order.
    ///
    /// Default implementation loops column-by-column over `execute_moe_routed_experts`; backends
    /// may override to group overlapping experts across columns and read shared weights once.
    #[allow(clippy::too_many_arguments)]
    fn execute_moe_routed_experts_batch(
        &mut self,
        layer: usize,
        x: &[f32],
        k: usize,
        top_k: usize,
        expert_indices: &[usize],
        expert_weights: &[f32],
        out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let slots = k.checked_mul(top_k);
        if k == 0
            || !x.len().is_multiple_of(k)
            || out.len() != x.len()
            || slots.is_none_or(|n| expert_indices.len() < n || expert_weights.len() < n)
        {
            return Err(Qwen4RunnerError::Backend(
                "MoE batched routed expert slice mismatch".to_owned(),
            ));
        }
        let h = x.len() / k;
        for col in 0..k {
            self.execute_moe_routed_experts(
                layer,
                &x[col * h..(col + 1) * h],
                &expert_indices[col * top_k..(col + 1) * top_k],
                &expert_weights[col * top_k..(col + 1) * top_k],
                &mut out[col * h..(col + 1) * h],
            )?;
        }
        Ok(())
    }

    fn add_moe_shared_expert(
        &mut self,
        layer: usize,
        x: &[f32],
        k: usize,
        in_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError>;

    // --- Output LM head ---

    fn project_lm_head(
        &mut self,
        hidden: &[f32],
        k: usize,
        logits_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError>;

    // --- Optional MTP head (`layer = config.num_layers()`) ---

    fn mtp_enorm_weight(&self) -> Result<&[f32], Qwen4RunnerError> {
        Err(Qwen4RunnerError::MtpNotSupported)
    }

    fn mtp_hnorm_weight(&self) -> Result<&[f32], Qwen4RunnerError> {
        Err(Qwen4RunnerError::MtpNotSupported)
    }

    fn project_mtp_eh_proj(
        &mut self,
        eh_concat_streams: &[f32],
        streams_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let _ = (eh_concat_streams, streams_out);
        Err(Qwen4RunnerError::MtpNotSupported)
    }

    fn mtp_hc_head_norm_weight(&self) -> Result<&[f32], Qwen4RunnerError> {
        Err(Qwen4RunnerError::MtpNotSupported)
    }

    fn project_mtp_hc_head_down(
        &mut self,
        normed_streams: &[f32],
        down_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let _ = (normed_streams, down_out);
        Err(Qwen4RunnerError::MtpNotSupported)
    }

    fn project_mtp_hc_head_up(
        &mut self,
        low_rank: &[f32],
        up_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let _ = (low_rank, up_out);
        Err(Qwen4RunnerError::MtpNotSupported)
    }

    // --- Optional accelerator GDN hooks (GPU-resident state + fused linear mixer) ---

    /// Optional fused accelerator hook executing an entire K-column Qwen4 linear-attention (GDN)
    /// mixer (`qkv_gate` + `beta_alpha` + `Conv1d+SiLU` + `GDN recurrent` + `Sigmoid` gated
    /// RMSNorm + `ssm_out`) back-to-back on the accelerator.
    ///
    /// Returns `Ok(true)` if the entire mixer executed on the accelerator (writing `out`), or
    /// `Ok(false)` to fall back to individual projections plus `try_accel_gdn_step`/host GDN.
    #[allow(clippy::too_many_arguments)]
    fn try_accel_gdn_mixer(
        &mut self,
        _layer: usize,
        _k: usize,
        _x: &[f32],
        _decay_conv: GdnDecayConvention,
        _head_map: GdnHeadMapping,
        _eps: f32,
        _snap_col: Option<usize>,
        _out: &mut [f32],
    ) -> Result<bool, Qwen4RunnerError> {
        Ok(false)
    }

    /// Captures a device-side snapshot of a single accelerator-resident GDN layer (used by
    /// post-col-0 snapshot capture when falling back to `try_accel_gdn_step`).
    fn capture_accel_gdn_layer_snapshot(&mut self, _layer: usize) -> Result<(), Qwen4RunnerError> {
        Ok(())
    }

    /// Optional host-accelerated K-column GDN hook (e.g. multi-threaded AVX2+FMA tiled Conv1d +
    /// recurrent state update over `CpuBackend`). Returns `Ok(true)` when executed on the host
    /// backend, or `Ok(false)` to fall back to `try_accel_gdn_step` / sequential host GDN.
    fn try_host_gdn_columns(
        &mut self,
        _layer: usize,
        _step: GdnHostStep<'_>,
    ) -> Result<bool, Qwen4RunnerError> {
        Ok(false)
    }

    /// Optional accelerator hook executing one column of `Conv1d+SiLU` + `GDN recurrent` +
    /// `Sigmoid` gated RMSNorm on the accelerator when projections are not all GPU-resident.
    #[allow(clippy::too_many_arguments)]
    fn try_accel_gdn_step(
        &mut self,
        _layer: usize,
        _mixed_qkv_in: &[f32],
        _z: &[f32],
        _alpha: &[f32],
        _beta: &[f32],
        _decay_conv: GdnDecayConvention,
        _head_map: GdnHeadMapping,
        _eps: f32,
        _out: &mut [f32],
    ) -> Result<bool, Qwen4RunnerError> {
        Ok(false)
    }

    /// Captures device-side snapshots of all accelerator-resident GDN layers.
    fn capture_accel_gdn_snapshots(&mut self) -> Result<(), Qwen4RunnerError> {
        Ok(())
    }

    /// Restores all accelerator-resident GDN layers from their last captured device-side snapshot.
    fn restore_accel_gdn_snapshots(&mut self) -> Result<(), Qwen4RunnerError> {
        Ok(())
    }

    /// Resets all accelerator-resident GDN layer states for a fresh sequence.
    fn reset_accel_gdn_layers(&mut self) -> Result<(), Qwen4RunnerError> {
        Ok(())
    }

    /// Adds `alpha[s] * sublayer_out` into every Hyper-Connection stream of one column.
    ///
    /// Providers with an FMA build of the same loop override this; the result must stay
    /// bit-identical to `fwe_core::qwen4::hc_combine_in_place`.
    fn hc_combine(
        &self,
        streams: &mut [f32],
        alpha: &[f32],
        sublayer_out: &[f32],
    ) -> Result<(), Qwen4RunnerError> {
        hc_combine_in_place(streams, alpha, sublayer_out)?;
        Ok(())
    }

    // --- Optional accelerator QSA + Hyper-Connection fusion hooks ---

    /// Optional fused accelerator hook executing the per-column grouped RMS norm of the raw
    /// `streams`, Hyper-Connection `down_inject`, `SiLU(down/hc)`, `up`,
    /// `hc_apply_gates_and_mean`, and `hc_compute_inject_alpha` across the whole chunk.
    ///
    /// The norm must reproduce `fwe_core::ops::grouped_rms_norm_with_convention` bit for bit
    /// under `convention`. Writes `mixed_out` (`k * h`) and `alpha_out` (`k * hc`) directly.
    #[allow(clippy::too_many_arguments)]
    fn try_accel_hc_mix(
        &mut self,
        _layer: usize,
        _is_ffn: bool,
        _k: usize,
        _streams: &[f32],
        _eps: f32,
        _convention: RmsNormConvention,
        _mixed_out: &mut [f32],
        _alpha_out: &mut [f32],
    ) -> Result<bool, Qwen4RunnerError> {
        Ok(false)
    }

    /// Whether this provider keeps single-conversation layer state (GDN, QSA KV, or QSA indexer)
    /// on an accelerator, preventing multi-conversation [`ModelRunner::forward_decode_batch`].
    fn has_accel_state(&self) -> bool;

    /// Whether this provider keeps QSA KV or indexer state for `layer` (or the MTP head) on an
    /// accelerator. When `false`, the runner scores and attends every column of a K-column step on
    /// the host via `try_host_qsa_indexer_scores` and `try_host_sparse_gqa_columns`.
    fn qsa_on_accel(&self, layer: usize, is_mtp: bool) -> bool;

    /// Optional host-accelerated QSA indexer block-scoring hook (e.g. multi-threaded AVX2+FMA
    /// over `CpuBackend`, bit-identical to `execute_qsa_indexer_scores_reference`).
    fn try_host_qsa_indexer_scores(
        &mut self,
        _spec: QsaIndexerSpec,
        _pooled_k: &[f32],
        _columns: &[QsaIndexerColumn<'_>],
        _scores_stride: usize,
        _scores_out: &mut [f32],
    ) -> Result<bool, Qwen4RunnerError> {
        Ok(false)
    }

    /// Optional host-accelerated dense/sparse GQA batch hook (e.g. multi-threaded AVX2+FMA across
    /// all `(column, query_head)` pairs over `CpuBackend`, bit-identical to
    /// `execute_sparse_gqa_columns_reference`).
    fn try_host_sparse_gqa_columns(
        &mut self,
        _spec: AttentionSpec,
        _kv_cache: KvCacheView<'_>,
        _columns: &[SparseGqaColumn<'_>],
        _head_scores_stride: usize,
        _scores_scratch: &mut [f32],
        _output: &mut [f32],
    ) -> Result<bool, Qwen4RunnerError> {
        Ok(false)
    }

    /// Optional accelerator hook scoring `g_vis` QSA indexer pooled blocks against each of
    /// `n_cols` indexer queries (`q_idx` is `[n_cols][n_heads * head_dim]`) into `scores_out`
    /// (`[n_cols][g_vis]`).
    ///
    /// Scores may differ from host scoring in the last ulps (different FP summation order), so
    /// top-block *selection* can differ on near-ties; each sequence latches one backend, so a
    /// single run never mixes the two.
    #[allow(clippy::too_many_arguments)]
    fn try_accel_qsa_indexer_score(
        &mut self,
        _layer: usize,
        _is_mtp: bool,
        _pooled_k_all: &[f32],
        _g_vis: usize,
        _n_cols: usize,
        _q_idx: &[f32],
        _scores_out: &mut [f32],
    ) -> Result<bool, Qwen4RunnerError> {
        Ok(false)
    }

    /// Optional accelerator hook appending every column's `(k_normed, v)` into the
    /// accelerator-resident QSA KV cache and attending each column over its own positions (dense
    /// when `selected_positions` is `None`, sparse otherwise). `out` is `[columns][q_dim]`.
    fn try_accel_qsa_kv_columns(
        &mut self,
        _layer: usize,
        _is_mtp: bool,
        _columns: &[AttentionColumn<'_>],
        _out: &mut [f32],
    ) -> Result<bool, Qwen4RunnerError> {
        Ok(false)
    }

    /// Optional accelerator hook appending `(k_normed, v)` into the GPU-resident MTP QSA KV cache
    /// without running GQA decode (for fast MTP prompt synchronization).
    fn try_accel_qsa_kv_append_mtp(
        &mut self,
        _k_normed: &[f32],
        _v: &[f32],
    ) -> Result<bool, Qwen4RunnerError> {
        Ok(false)
    }

    /// Truncates accelerator-resident trunk QSA KV + Indexer cursors in O(1).
    fn truncate_accel_qsa_trunk(
        &mut self,
        _new_seq_len: usize,
        _new_pooled_blocks: usize,
    ) -> Result<(), Qwen4RunnerError> {
        Ok(())
    }

    /// Truncates the accelerator-resident MTP QSA KV + Indexer cursor in O(1).
    fn truncate_accel_qsa_mtp(
        &mut self,
        _new_seq_len: usize,
        _new_pooled_blocks: usize,
    ) -> Result<(), Qwen4RunnerError> {
        Ok(())
    }

    /// Resets all accelerator-resident QSA KV + Indexer layers for a fresh sequence.
    fn reset_accel_qsa_layers(&mut self) -> Result<(), Qwen4RunnerError> {
        Ok(())
    }
}

/// Checked scratch buffer dimensions validated once at `Qwen4Runner::new_boxed`.
#[derive(Debug, Clone, Copy)]
struct Qwen4ScratchDims {
    h: usize,
    hc: usize,
    hc_dim: usize,
    lr: usize,
    val_dim: usize,
    conv_dim: usize,
    nv: usize,
    q_dim: usize,
    q_gate_dim: usize,
    kv_dim: usize,
    idx_q_dim: usize,
    idx_k_dim: usize,
    n_exp: usize,
    top_k: usize,
    ple_win_len: usize,
    ple_prev_len: usize,
    ple_heads: usize,
    max_blocks: usize,
    max_sel: usize,
    qsa_head_scores: usize,
    mtp_eh_dim: usize,
}

impl Qwen4ScratchDims {
    fn from_config(config: &Qwen4Config, max_seq_len: usize) -> Result<Self, Qwen4RunnerError> {
        let ovf = || Qwen4RunnerError::Cache(CacheError::CapacityOverflow);
        let k = MAX_BATCH_COLUMNS;
        let h = config.hidden_size();
        let hc = config.hyper_connection().count();
        let hc_dim = h.checked_mul(hc).ok_or_else(ovf)?;
        let lr = config.hyper_connection().low_rank();

        let lin = config.linear_attention();
        let key_dim = lin
            .num_key_heads()
            .checked_mul(lin.key_head_dim())
            .ok_or_else(ovf)?;
        let val_dim = lin
            .num_value_heads()
            .checked_mul(lin.value_head_dim())
            .ok_or_else(ovf)?;
        let conv_dim = key_dim
            .checked_mul(2)
            .and_then(|v| v.checked_add(val_dim))
            .ok_or_else(ovf)?;
        let nv = lin.num_value_heads();

        let attn = config.attention();
        let q_dim = attn
            .num_attention_heads()
            .checked_mul(attn.head_dim())
            .ok_or_else(ovf)?;
        let q_gate_dim = q_dim.checked_mul(2).ok_or_else(ovf)?;
        let kv_dim = attn
            .num_key_value_heads()
            .checked_mul(attn.head_dim())
            .ok_or_else(ovf)?;

        let idx = config.indexer();
        let idx_q_dim = idx
            .num_heads()
            .checked_mul(idx.head_dim())
            .ok_or_else(ovf)?;
        let idx_k_dim = idx.head_dim();
        let max_blocks = (max_seq_len / idx.compress_ratio()).max(1);
        let max_sel = idx.max_selected_positions().min(max_seq_len).max(1);
        let qsa_head_scores = attn
            .num_attention_heads()
            .checked_mul(max_sel)
            .ok_or_else(ovf)?;

        let (ple_win_len, ple_heads) = match config.ple() {
            Some(p) => (p.ngram_size(), p.num_heads()),
            None => (1, 1),
        };
        let ple_prev_len = ple_win_len.saturating_sub(1);

        let n_exp = config.moe().num_experts();
        let top_k = config.moe().experts_per_tok();
        let mtp_eh_dim = hc
            .checked_mul(2)
            .and_then(|v| v.checked_mul(h))
            .ok_or_else(ovf)?;

        // Validate every batched (`k * dim`) buffer size up front so hot paths never overflow.
        for dim in [
            h,
            hc_dim,
            lr,
            hc,
            conv_dim,
            val_dim,
            nv,
            q_gate_dim,
            kv_dim,
            q_dim,
            idx_q_dim,
            idx_k_dim,
            max_blocks,
            qsa_head_scores,
            n_exp,
        ] {
            k.checked_mul(dim).ok_or_else(ovf)?;
        }
        MAX_DECODE_COLUMNS
            .checked_mul(config.vocab_size())
            .ok_or_else(ovf)?;

        Ok(Self {
            h,
            hc,
            hc_dim,
            lr,
            val_dim,
            conv_dim,
            nv,
            q_dim,
            q_gate_dim,
            kv_dim,
            idx_q_dim,
            idx_k_dim,
            n_exp,
            top_k,
            ple_win_len,
            ple_prev_len,
            ple_heads,
            max_blocks,
            max_sel,
            qsa_head_scores,
            mtp_eh_dim,
        })
    }
}

/// Per-column QSA working set for one K-column step: the column's normalized QSA query, gate, key,
/// and visible KV positions.
#[derive(Debug)]
struct QsaColumnScratch {
    prefix_len: usize,
    /// Whether the column attends its whole causal prefix (no block selection).
    dense: bool,
    /// Visible positions in `selected_positions` / `selected_u32` (`prefix_len` when dense).
    n_sel: usize,
    q_norm: Box<[f32]>,
    gate: Box<[f32]>,
    k_norm: Box<[f32]>,
    block_scores: Box<[f32]>,
    block_indices: Box<[usize]>,
    selected_positions: Box<[usize]>,
    selected_u32: Box<[u32]>,
    attn_scores: Box<[f32]>,
}

impl QsaColumnScratch {
    fn new(dims: &Qwen4ScratchDims) -> Self {
        Self {
            prefix_len: 0,
            dense: true,
            n_sel: 0,
            q_norm: vec![0.0; dims.q_dim].into_boxed_slice(),
            gate: vec![0.0; dims.q_dim].into_boxed_slice(),
            k_norm: vec![0.0; dims.kv_dim].into_boxed_slice(),
            block_scores: vec![0.0; dims.max_blocks].into_boxed_slice(),
            block_indices: vec![0usize; dims.max_blocks].into_boxed_slice(),
            selected_positions: vec![0usize; dims.max_sel].into_boxed_slice(),
            selected_u32: vec![0u32; dims.max_sel].into_boxed_slice(),
            attn_scores: vec![0.0; dims.max_sel].into_boxed_slice(),
        }
    }
}

/// Pre-allocated scratch buffers for zero-allocation `Qwen4Runner` execution up to `MAX_BATCH_COLUMNS`.
#[derive(Debug)]
struct Qwen4Scratch {
    embed: Box<[f32]>,
    streams: Box<[f32]>,
    normed_streams: Box<[f32]>,
    hc_down: Box<[f32]>,
    hc_up: Box<[f32]>,
    hc_inject: Box<[f32]>,
    hc_alpha: Box<[f32]>,
    mixed_x: Box<[f32]>,
    sublayer_out: Box<[f32]>,
    // PLE scratch
    ple_prev_tokens: Box<[u32]>,
    ple_window: Box<[u32]>,
    ple_rows: Box<[u64]>,
    ple_emb: Box<[f32]>,
    ple_key: Box<[f32]>,
    ple_val: Box<[f32]>,
    ple_key_norm: Box<[f32]>,
    ple_query_norm: Box<[f32]>,
    ple_v_scr: Box<[f32]>,
    ple_vn_scr: Box<[f32]>,
    ple_next_streams: Box<[f32]>,
    // GDN scratch
    gdn_qkv: Box<[f32]>,
    gdn_z: Box<[f32]>,
    gdn_beta: Box<[f32]>,
    gdn_alpha: Box<[f32]>,
    gdn_conv_out: Box<[f32]>,
    gdn_out: Box<[f32]>,
    // QSA + Indexer scratch
    qsa_q_gate: Box<[f32]>,
    qsa_k: Box<[f32]>,
    qsa_v: Box<[f32]>,
    qsa_k_norm: Box<[f32]>,
    qsa_scores_scratch: Box<[f32]>,
    qsa_attn_out: Box<[f32]>,
    idx_q: Box<[f32]>,
    idx_k: Box<[f32]>,
    idx_q_norm: Box<[f32]>,
    idx_block_scores: Box<[f32]>,
    qsa_columns: Box<[QsaColumnScratch]>,
    // MoE scratch
    router_logits: Box<[f32]>,
    expert_indices: Box<[usize]>,
    expert_weights: Box<[f32]>,
    // Final + MTP scratch
    final_hidden: Box<[f32]>,
    mtp_e_norm: Box<[f32]>,
    mtp_h_norm: Box<[f32]>,
    mtp_eh_concat: Box<[f32]>,
    logits: Box<[f32]>,
}

impl Qwen4Scratch {
    fn new_boxed(dims: Qwen4ScratchDims, vocab_size: usize) -> Box<Self> {
        let k = MAX_BATCH_COLUMNS;
        Box::new(Self {
            embed: vec![0.0; k * dims.h].into_boxed_slice(),
            streams: vec![0.0; k * dims.hc_dim].into_boxed_slice(),
            normed_streams: vec![0.0; k * dims.hc_dim].into_boxed_slice(),
            hc_down: vec![0.0; k * dims.lr].into_boxed_slice(),
            hc_up: vec![0.0; k * dims.hc_dim].into_boxed_slice(),
            hc_inject: vec![0.0; k * dims.hc].into_boxed_slice(),
            hc_alpha: vec![0.0; k * dims.hc].into_boxed_slice(),
            mixed_x: vec![0.0; k * dims.h].into_boxed_slice(),
            sublayer_out: vec![0.0; k * dims.h].into_boxed_slice(),
            ple_prev_tokens: vec![0u32; dims.ple_prev_len].into_boxed_slice(),
            ple_window: vec![0u32; dims.ple_win_len].into_boxed_slice(),
            ple_rows: vec![0u64; dims.ple_heads].into_boxed_slice(),
            ple_emb: vec![0.0; k * dims.h].into_boxed_slice(),
            ple_key: vec![0.0; k * dims.hc_dim].into_boxed_slice(),
            ple_val: vec![0.0; k * dims.h].into_boxed_slice(),
            ple_key_norm: vec![0.0; dims.hc_dim].into_boxed_slice(),
            ple_query_norm: vec![0.0; dims.hc_dim].into_boxed_slice(),
            ple_v_scr: vec![0.0; dims.hc_dim].into_boxed_slice(),
            ple_vn_scr: vec![0.0; dims.hc_dim].into_boxed_slice(),
            ple_next_streams: vec![0.0; dims.hc_dim].into_boxed_slice(),
            gdn_qkv: vec![0.0; k * dims.conv_dim].into_boxed_slice(),
            gdn_z: vec![0.0; k * dims.val_dim].into_boxed_slice(),
            gdn_beta: vec![0.0; k * dims.nv].into_boxed_slice(),
            gdn_alpha: vec![0.0; k * dims.nv].into_boxed_slice(),
            gdn_conv_out: vec![0.0; k * dims.conv_dim].into_boxed_slice(),
            gdn_out: vec![0.0; k * dims.val_dim].into_boxed_slice(),
            qsa_q_gate: vec![0.0; k * dims.q_gate_dim].into_boxed_slice(),
            qsa_k: vec![0.0; k * dims.kv_dim].into_boxed_slice(),
            qsa_v: vec![0.0; k * dims.kv_dim].into_boxed_slice(),
            qsa_k_norm: vec![0.0; dims.kv_dim].into_boxed_slice(),
            qsa_scores_scratch: vec![0.0; k * dims.qsa_head_scores].into_boxed_slice(),
            qsa_attn_out: vec![0.0; k * dims.q_dim].into_boxed_slice(),
            idx_q: vec![0.0; k * dims.idx_q_dim].into_boxed_slice(),
            idx_k: vec![0.0; k * dims.idx_k_dim].into_boxed_slice(),
            idx_q_norm: vec![0.0; k * dims.idx_q_dim].into_boxed_slice(),
            idx_block_scores: vec![0.0; k * dims.max_blocks].into_boxed_slice(),
            qsa_columns: (0..k).map(|_| QsaColumnScratch::new(&dims)).collect(),
            router_logits: vec![0.0; k * dims.n_exp].into_boxed_slice(),
            expert_indices: vec![0usize; k * dims.top_k].into_boxed_slice(),
            expert_weights: vec![0.0; k * dims.top_k].into_boxed_slice(),
            final_hidden: vec![0.0; MAX_DECODE_COLUMNS * dims.h].into_boxed_slice(),
            mtp_e_norm: vec![0.0; dims.h].into_boxed_slice(),
            mtp_h_norm: vec![0.0; dims.hc_dim].into_boxed_slice(),
            mtp_eh_concat: vec![0.0; dims.mtp_eh_dim].into_boxed_slice(),
            logits: vec![0.0; MAX_DECODE_COLUMNS * vocab_size].into_boxed_slice(),
        })
    }
}

#[derive(Clone, Copy)]
enum HcSublayer {
    Attention,
    Ffn,
}

#[derive(Clone, Copy)]
enum HcCollapseTarget {
    TrunkOutput,
    TrunkOutputScratch,
    MtpHead,
}

#[derive(Clone, Copy)]
enum MtpHiddenSource {
    TrunkCol(usize),
    LastMtpStreams,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Qwen4LogitMode {
    None,
    LastColumnOnly,
    AllColumns,
}

/// Complete heap-allocated Qwen4-35B-A3B forward runner (`K = 1..=32` columns).
#[derive(Debug)]
pub struct Qwen4Runner {
    config: Qwen4Config,
    dims: Qwen4ScratchDims,
    rope: RopeTable,
    max_seq_len: usize,
    kv_precision: KvPrecision,
    family: SeqFamily,
    allocator: std::sync::Arc<dyn fwe_core::elastic::ElasticAllocator>,
    /// The bound conversation: layer caches plus the hidden columns the next step reads.
    seq: Box<SeqState<Qwen4Cache>>,
    scratch: Box<Qwen4Scratch>,
    /// Number of valid column-major logit vectors `[0..projected_logit_cols]` currently resident
    /// in `scratch.logits` for the bound sequence (`> 0` only immediately after an all-columns
    /// verify or trunk projection before any swap, restore, reset, trunk pass, or MTP draft).
    projected_logit_cols: usize,
    accel_gdn_layers: Vec<bool>,
    accel_qsa_layers: Vec<bool>,
    accel_qsa_idx_layers: Vec<bool>,
    accel_mtp_qsa: bool,
    accel_mtp_qsa_idx: bool,
    accel_gdn_snap_counter: u64,
    accel_gdn_snap_seq: Option<u64>,
    profile_enabled: bool,
    profile: Qwen4ForwardProfile,
    stage_digests_enabled: bool,
    stage_digests: Vec<(StageId, u64)>,
}

impl Qwen4Runner {
    /// Allocates a heap-boxed `Qwen4Runner` with zero hot-path allocations.
    pub fn new_boxed(
        config: Qwen4Config,
        max_seq_len: usize,
        kv_precision: KvPrecision,
    ) -> Result<Box<Self>, Qwen4RunnerError> {
        Self::new_boxed_with_allocator(
            config,
            max_seq_len,
            kv_precision,
            std::sync::Arc::new(fwe_core::elastic::EagerHeapAllocator),
        )
    }

    /// Allocates the runner over `allocator`'s backing: the bound sequence and every
    /// sequence created for later conversations ([`ModelRunner::new_sequence`]) use it.
    pub fn new_boxed_with_allocator(
        config: Qwen4Config,
        max_seq_len: usize,
        kv_precision: KvPrecision,
        allocator: std::sync::Arc<dyn fwe_core::elastic::ElasticAllocator>,
    ) -> Result<Box<Self>, Qwen4RunnerError> {
        let dims = Qwen4ScratchDims::from_config(&config, max_seq_len)?;
        let rope = RopeTable::from_spec(config.rope());
        let num_layers = config.num_layers();
        let stage_cap = num_layers
            .checked_mul(2)
            .and_then(|n| n.checked_add(4))
            .ok_or(Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?;
        let family = SeqFamily::unique();
        let seq = Self::allocate_sequence_with_allocator(
            &config,
            dims,
            max_seq_len,
            kv_precision,
            family,
            &*allocator,
        )?;
        let scratch = Qwen4Scratch::new_boxed(dims, config.vocab_size());
        Ok(Box::new(Self {
            config,
            dims,
            rope,
            max_seq_len,
            kv_precision,
            family,
            allocator,
            seq,
            scratch,
            projected_logit_cols: 0,
            accel_gdn_layers: vec![false; num_layers],
            accel_qsa_layers: vec![false; num_layers],
            accel_qsa_idx_layers: vec![false; num_layers],
            accel_mtp_qsa: false,
            accel_mtp_qsa_idx: false,
            accel_gdn_snap_counter: 0,
            accel_gdn_snap_seq: None,
            profile_enabled: false,
            profile: Qwen4ForwardProfile::default(),
            stage_digests_enabled: false,
            stage_digests: Vec::with_capacity(stage_cap),
        }))
    }

    fn allocate_sequence_with_allocator(
        config: &Qwen4Config,
        dims: Qwen4ScratchDims,
        max_seq_len: usize,
        kv_precision: KvPrecision,
        family: SeqFamily,
        allocator: &dyn fwe_core::elastic::ElasticAllocator,
    ) -> Result<Box<SeqState<Qwen4Cache>>, Qwen4RunnerError> {
        let cache = Qwen4Cache::new_boxed_with_allocator(
            config.clone(),
            max_seq_len,
            kv_precision,
            allocator,
        )?;
        SeqState::new(family, cache, dims.hc_dim, MAX_BATCH_COLUMNS, dims.hc_dim)
            .ok_or(Qwen4RunnerError::Cache(CacheError::CapacityOverflow))
    }

    pub fn set_profile_enabled(&mut self, enabled: bool) {
        self.profile_enabled = enabled;
    }

    pub fn reset_profile(&mut self) {
        self.profile = Qwen4ForwardProfile::default();
    }

    #[must_use]
    pub const fn profile(&self) -> Qwen4ForwardProfile {
        self.profile
    }

    #[must_use]
    fn has_accel_gdn_layers(&self) -> bool {
        self.accel_gdn_layers.iter().any(|&v| v)
    }

    #[must_use]
    fn has_accel_qsa_layers(&self) -> bool {
        self.accel_qsa_layers.iter().any(|&v| v)
    }

    #[must_use]
    fn has_accel_qsa_idx_layers(&self) -> bool {
        self.accel_qsa_idx_layers.iter().any(|&v| v)
    }

    #[must_use]
    fn has_accel_state(&self) -> bool {
        self.has_accel_gdn_layers()
            || self.has_accel_qsa_layers()
            || self.has_accel_qsa_idx_layers()
            || self.accel_mtp_qsa
            || self.accel_mtp_qsa_idx
    }

    #[must_use]
    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    #[must_use]
    pub fn cache(&self) -> &Qwen4Cache {
        self.seq.cache()
    }

    fn reset_host_state(&mut self) {
        self.stage_digests.clear();
        self.seq.cache_mut().reset();
        self.projected_logit_cols = 0;
        self.accel_gdn_layers.fill(false);
        self.accel_qsa_layers.fill(false);
        self.accel_qsa_idx_layers.fill(false);
        self.accel_mtp_qsa = false;
        self.accel_mtp_qsa_idx = false;
        self.accel_gdn_snap_seq = None;
        self.seq.trunk_mut().clear();
        self.seq.draft_mut().clear();
    }

    /// Captures both host caches and device-resident GDN snapshots into `snapshot` with zero
    /// heap allocations.
    pub fn capture_trunk_snapshot_with_weights<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        snapshot: &mut Qwen4TrunkSnapshot,
    ) -> Result<(), Qwen4RunnerError> {
        self.seq.cache().capture_trunk_snapshot_filtered(
            snapshot,
            Some(&self.accel_gdn_layers),
            Some(&self.accel_qsa_layers),
            self.accel_mtp_qsa,
        )?;
        self.capture_trunk_hidden_into(snapshot);
        // Always capture device-side GDN snapshots (even at pos 0 before first layer runs)
        // so restoring this snapshot after GPU GDN execution stays bit-consistent.
        self.accel_gdn_snap_seq = None;
        weights.capture_accel_gdn_snapshots()?;
        self.accel_gdn_snap_counter = self.accel_gdn_snap_counter.wrapping_add(1);
        let seq = self.accel_gdn_snap_counter;
        self.accel_gdn_snap_seq = Some(seq);
        snapshot.accel_gdn_snap_seq = Some(seq);
        Ok(())
    }

    fn capture_trunk_hidden_into(&self, snapshot: &mut Qwen4TrunkSnapshot) {
        if self.seq.trunk().cols() > 0 {
            let hc_dim = self.dims.hc_dim;
            let last_col = self.seq.trunk().cols() - 1;
            snapshot.last_trunk_hidden.copy_from_slice(
                &self.seq.trunk().buffer()[last_col * hc_dim..(last_col + 1) * hc_dim],
            );
            snapshot.last_trunk_col_pos = self.seq.trunk().start_pos().checked_add(last_col);
        } else {
            snapshot.last_trunk_col_pos = None;
        }
    }

    fn restore_trunk_with_weights_inner<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        snapshot: &Qwen4TrunkSnapshot,
    ) -> Result<(), Qwen4RunnerError> {
        self.stage_digests.clear();
        if snapshot.cache_id != self.seq.cache().cache_id {
            return Err(Qwen4RunnerError::SnapshotCacheMismatch);
        }
        let gdn_active = self.has_accel_gdn_layers();
        let qsa_trunk_active = self.has_accel_qsa_layers() || self.has_accel_qsa_idx_layers();
        let mtp_qsa_active = self.accel_mtp_qsa;
        let mtp_qsa_any = self.accel_mtp_qsa || self.accel_mtp_qsa_idx;
        if gdn_active
            && (snapshot.accel_gdn_snap_seq.is_none()
                || snapshot.accel_gdn_snap_seq != self.accel_gdn_snap_seq)
        {
            return Err(Qwen4RunnerError::StaleSnapshot);
        }
        if let Err(err) = self.seq.cache_mut().restore_trunk_filtered(
            snapshot,
            Some(&self.accel_gdn_layers),
            Some(&self.accel_qsa_layers),
            mtp_qsa_active,
        ) {
            if self.seq.cache().is_poisoned() {
                self.projected_logit_cols = 0;
                self.seq.trunk_mut().clear();
                self.seq.draft_mut().clear();
            }
            return Err(err);
        }
        let compress = self.config.indexer().compress_ratio();
        let device_res = (|| -> Result<(), Qwen4RunnerError> {
            if gdn_active {
                weights.restore_accel_gdn_snapshots()?;
            }
            if qsa_trunk_active {
                weights.truncate_accel_qsa_trunk(snapshot.seq_len, snapshot.seq_len / compress)?;
            }
            if mtp_qsa_any && let Some(target_mtp) = snapshot.mtp_seq_len {
                weights.truncate_accel_qsa_mtp(target_mtp, target_mtp / compress)?;
            }
            Ok(())
        })();
        if let Err(err) = device_res {
            self.seq.cache_mut().poisoned = true;
            self.projected_logit_cols = 0;
            self.accel_gdn_snap_seq = None;
            self.seq.trunk_mut().clear();
            self.seq.draft_mut().clear();
            return Err(err);
        }
        self.projected_logit_cols = 0;
        self.accel_gdn_snap_seq = None;
        if snapshot.seq_len == 0 {
            self.accel_gdn_layers.fill(false);
            self.accel_qsa_layers.fill(false);
            self.accel_qsa_idx_layers.fill(false);
        }
        if snapshot.mtp_seq_len == Some(0) {
            self.accel_mtp_qsa = false;
            self.accel_mtp_qsa_idx = false;
        }
        self.restore_trunk_hidden_from(snapshot);
        Ok(())
    }

    fn restore_trunk_hidden_from(&mut self, snapshot: &Qwen4TrunkSnapshot) {
        if let Some(col_pos) = snapshot.last_trunk_col_pos {
            let hc_dim = self.dims.hc_dim;
            self.seq.trunk_mut().buffer_mut()[..hc_dim]
                .copy_from_slice(&snapshot.last_trunk_hidden);
            self.seq.trunk_mut().set_valid(col_pos, 1);
        } else {
            self.seq.trunk_mut().clear();
        }
        self.seq.draft_mut().clear();
    }

    fn rollback_mtp_with_weights_inner<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        new_seq_len: usize,
    ) -> Result<(), Qwen4RunnerError> {
        self.stage_digests.clear();
        let mtp_kv_accel = self.accel_mtp_qsa;
        let mtp_any_accel = self.accel_mtp_qsa || self.accel_mtp_qsa_idx;
        self.seq
            .cache_mut()
            .rollback_mtp_to_filtered(new_seq_len, mtp_kv_accel)?;
        if mtp_any_accel {
            let compress = self.config.indexer().compress_ratio();
            if let Err(err) = weights.truncate_accel_qsa_mtp(new_seq_len, new_seq_len / compress) {
                self.seq.cache_mut().poisoned = true;
                self.seq.draft_mut().clear();
                return Err(err);
            }
            if new_seq_len == 0 {
                self.accel_mtp_qsa = false;
                self.accel_mtp_qsa_idx = false;
            }
        }
        self.seq.draft_mut().clear();
        Ok(())
    }

    fn forward_prefill_chunk_inner<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        token_ids: &[u32],
        compute_last_logits: bool,
    ) -> Result<Option<&[f32]>, Qwen4RunnerError> {
        self.stage_digests.clear();
        let k = token_ids.len();
        if k == 0 || k > MAX_BATCH_COLUMNS {
            return Err(Qwen4RunnerError::InvalidBatchColumns {
                actual: k,
                max: MAX_BATCH_COLUMNS,
            });
        }
        if self.seq.cache().is_poisoned() {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        let start_pos = self.seq.cache().seq_len();
        let end_pos = start_pos
            .checked_add(k)
            .ok_or(Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?;
        if end_pos > self.seq.cache().max_seq_len() {
            return Err(Qwen4RunnerError::Cache(CacheError::SequenceFull {
                max_seq_len: self.seq.cache().max_seq_len(),
            }));
        }
        for &tid in token_ids {
            if (tid as usize) >= self.config.vocab_size() {
                return Err(Qwen4RunnerError::InvalidTokenId {
                    token_id: tid,
                    vocab_size: self.config.vocab_size(),
                });
            }
        }

        // Mark cache poisoned until the full forward step commits cleanly.
        self.projected_logit_cols = 0;
        self.seq.cache_mut().poisoned = true;
        self.seq.trunk_mut().clear();
        self.seq.draft_mut().clear();

        let logit_mode = if compute_last_logits {
            Qwen4LogitMode::LastColumnOnly
        } else {
            Qwen4LogitMode::None
        };
        let res = self.forward_columns_inner(weights, token_ids, start_pos, logit_mode, None);
        if res.is_ok() {
            self.seq.cache_mut().commit_trunk_advance(end_pos);
            self.seq.cache_mut().poisoned = false;
            self.seq.trunk_mut().set_valid(start_pos, k);
        } else {
            self.stage_digests.clear();
        }
        res?;
        if compute_last_logits {
            Ok(Some(&self.scratch.logits[..self.config.vocab_size()]))
        } else {
            Ok(None)
        }
    }

    /// Advances `token_ids.len()` (`1..=MAX_DECODE_COLUMNS`) distinct conversations by one decode
    /// token each in a single batched trunk and output-head pass.
    fn forward_decode_batch_inner<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        other_seqs: &mut [Box<SeqState<Qwen4Cache>>],
        token_ids: &[u32],
    ) -> Result<&[f32], Qwen4RunnerError> {
        self.stage_digests.clear();
        let k = token_ids.len();
        if k == 0 || k > MAX_DECODE_COLUMNS {
            return Err(Qwen4RunnerError::InvalidBatchColumns {
                actual: k,
                max: MAX_DECODE_COLUMNS,
            });
        }
        if other_seqs.len().checked_add(1) != Some(k) {
            return Err(Qwen4RunnerError::DecodeBatchSequenceMismatch {
                seqs: other_seqs.len().saturating_add(1),
                tokens: k,
            });
        }
        if k == 1 {
            let logits = self.forward_prefill_chunk_inner(weights, token_ids, true)?;
            return logits.ok_or(Qwen4RunnerError::CachePoisoned);
        }
        let num_layers = self.config.num_layers();
        let any_qsa_accel = (0..num_layers).any(|l| weights.qsa_on_accel(l, false))
            || weights.qsa_on_accel(0, true);
        if self.has_accel_state() || weights.has_accel_state() || any_qsa_accel {
            return Err(Qwen4RunnerError::SequenceNotSwappable(
                "accelerator-resident layers hold one conversation",
            ));
        }

        let mut start_positions = [0usize; MAX_DECODE_COLUMNS];
        let vocab = self.config.vocab_size();
        let needs_ple = self.config.ple().is_some();
        for (col, &tid) in token_ids.iter().enumerate() {
            let seq_ref: &SeqState<Qwen4Cache> = if col == 0 {
                &self.seq
            } else {
                &other_seqs[col - 1]
            };
            if seq_ref.family() != self.family {
                return Err(Qwen4RunnerError::SequenceNotSwappable(
                    "the state was allocated for a runner of another shape",
                ));
            }
            let cache = seq_ref.cache();
            if cache.is_poisoned() {
                return Err(Qwen4RunnerError::CachePoisoned);
            }
            let start_pos = cache.seq_len();
            let end_pos = start_pos
                .checked_add(1)
                .ok_or(Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?;
            if end_pos > cache.max_seq_len() {
                return Err(Qwen4RunnerError::Cache(CacheError::SequenceFull {
                    max_seq_len: cache.max_seq_len(),
                }));
            }
            let _ = u32::try_from(start_pos)
                .map_err(|_| Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?;
            if (tid as usize) >= vocab {
                return Err(Qwen4RunnerError::InvalidTokenId {
                    token_id: tid,
                    vocab_size: vocab,
                });
            }
            if needs_ple && cache.ple_state.is_none() {
                return Err(Qwen4RunnerError::MissingPleState);
            }
            start_positions[col] = start_pos;
        }

        // Poison every participating sequence until the entire pass commits cleanly.
        self.projected_logit_cols = 0;
        self.seq.cache_mut().poisoned = true;
        self.seq.trunk_mut().clear();
        self.seq.draft_mut().clear();
        for other in other_seqs.iter_mut() {
            other.cache_mut().poisoned = true;
            other.trunk_mut().clear();
            other.draft_mut().clear();
        }

        let res =
            self.run_decode_batch_columns(weights, other_seqs, token_ids, &start_positions[..k]);
        if let Err(err) = res {
            self.stage_digests.clear();
            return Err(err);
        }

        self.seq
            .cache_mut()
            .commit_trunk_advance(start_positions[0] + 1);
        self.seq.cache_mut().poisoned = false;
        self.seq.trunk_mut().set_valid(start_positions[0], 1);
        for (idx, other) in other_seqs.iter_mut().enumerate() {
            let start_pos = start_positions[idx + 1];
            other.cache_mut().commit_trunk_advance(start_pos + 1);
            other.cache_mut().poisoned = false;
            other.trunk_mut().set_valid(start_pos, 1);
        }
        Ok(&self.scratch.logits[..k * vocab])
    }

    fn run_decode_batch_columns<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        other_seqs: &mut [Box<SeqState<Qwen4Cache>>],
        token_ids: &[u32],
        start_positions: &[usize],
    ) -> Result<(), Qwen4RunnerError> {
        let k = token_ids.len();
        let h = self.dims.h;
        let hc = self.dims.hc;
        let hc_dim = self.dims.hc_dim;
        let vocab = self.config.vocab_size();

        weights.embed_tokens(token_ids, &mut self.scratch.embed[..k * h])?;
        for col in 0..k {
            hc_init_streams(
                &self.scratch.embed[col * h..(col + 1) * h],
                hc,
                &mut self.scratch.streams[col * hc_dim..(col + 1) * hc_dim],
            )?;
        }
        if self.stage_digests_enabled {
            self.stage_digests.push((
                StageId::Embed,
                fork_fnv1a64_f32(&self.scratch.streams[..k * hc_dim]),
            ));
        }

        let num_layers = self.config.num_layers();
        let prof = self.profile_enabled;
        if prof {
            self.profile.trunk_calls = self.profile.trunk_calls.saturating_add(1);
            self.profile.trunk_tokens = self.profile.trunk_tokens.saturating_add(k as u64);
        }

        for layer in 0..num_layers {
            if self.config.ple().is_some_and(|p| p.layer_index() == layer) {
                let t0 = prof.then(Instant::now);
                self.run_ple_injection_decode_batch(weights, other_seqs, token_ids, layer)?;
                if let Some(t) = t0 {
                    self.profile.ple_ns = self
                        .profile
                        .ple_ns
                        .saturating_add(t.elapsed().as_nanos() as u64);
                }
            }

            let t_hc1 = prof.then(Instant::now);
            self.run_hc_mix(weights, layer, HcSublayer::Attention, k)?;
            if let Some(t) = t_hc1 {
                self.profile.hc_ns = self
                    .profile
                    .hc_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            }
            match self.config.layer_kinds()[layer] {
                LayerKind::LinearAttention => {
                    let t0 = prof.then(Instant::now);
                    self.run_gdn_mixer_decode_batch(weights, other_seqs, layer, k)?;
                    if let Some(t) = t0 {
                        self.profile.gdn_ns = self
                            .profile
                            .gdn_ns
                            .saturating_add(t.elapsed().as_nanos() as u64);
                    }
                }
                LayerKind::FullAttention => {
                    let t0 = prof.then(Instant::now);
                    self.run_qsa_mixer_decode_batch(
                        weights,
                        other_seqs,
                        layer,
                        k,
                        start_positions,
                    )?;
                    if let Some(t) = t0 {
                        self.profile.qsa_ns = self
                            .profile
                            .qsa_ns
                            .saturating_add(t.elapsed().as_nanos() as u64);
                    }
                }
            }
            for col in 0..k {
                weights.hc_combine(
                    &mut self.scratch.streams[col * hc_dim..(col + 1) * hc_dim],
                    &self.scratch.hc_alpha[col * hc..(col + 1) * hc],
                    &self.scratch.sublayer_out[col * h..(col + 1) * h],
                )?;
            }
            let layer_u16 = u16::try_from(layer)
                .map_err(|_| Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?;
            if self.stage_digests_enabled {
                self.stage_digests.push((
                    StageId::LayerAttn { layer: layer_u16 },
                    fork_fnv1a64_f32(&self.scratch.streams[..k * hc_dim]),
                ));
            }

            let t_hc2 = prof.then(Instant::now);
            self.run_hc_mix(weights, layer, HcSublayer::Ffn, k)?;
            if let Some(t) = t_hc2 {
                self.profile.hc_ns = self
                    .profile
                    .hc_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            }
            self.run_moe_ffn(weights, layer, k, false)?;
            for col in 0..k {
                weights.hc_combine(
                    &mut self.scratch.streams[col * hc_dim..(col + 1) * hc_dim],
                    &self.scratch.hc_alpha[col * hc..(col + 1) * hc],
                    &self.scratch.sublayer_out[col * h..(col + 1) * h],
                )?;
            }
            if self.stage_digests_enabled {
                self.stage_digests.push((
                    StageId::LayerFfn { layer: layer_u16 },
                    fork_fnv1a64_f32(&self.scratch.streams[..k * hc_dim]),
                ));
            }
        }

        // Write each conversation's pre-collapse HC-wide streams into column 0 of its own SeqState
        // so subsequent MTP sync/drafting reads the conversation's exact hidden state.
        self.seq.trunk_mut().buffer_mut()[..hc_dim]
            .copy_from_slice(&self.scratch.streams[..hc_dim]);
        for (idx, other) in other_seqs.iter_mut().enumerate() {
            let col = idx + 1;
            other.trunk_mut().buffer_mut()[..hc_dim]
                .copy_from_slice(&self.scratch.streams[col * hc_dim..(col + 1) * hc_dim]);
        }

        let t_hc = prof.then(Instant::now);
        self.run_hc_collapse_columns(weights, 0, k, HcCollapseTarget::TrunkOutputScratch)?;
        if let Some(t) = t_hc {
            self.profile.hc_ns = self
                .profile
                .hc_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        }
        if self.stage_digests_enabled {
            self.stage_digests.push((
                StageId::FinalNorm,
                fork_fnv1a64_f32(&self.scratch.final_hidden[..k * h]),
            ));
        }
        let t_lm = prof.then(Instant::now);
        weights.project_lm_head(
            &self.scratch.final_hidden[..k * h],
            k,
            &mut self.scratch.logits[..k * vocab],
        )?;
        if let Some(t) = t_lm {
            self.profile.lm_head_ns = self
                .profile
                .lm_head_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        }
        if self.stage_digests_enabled {
            self.stage_digests.push((
                StageId::Logits,
                fork_fnv1a64_f32(&self.scratch.logits[..k * vocab]),
            ));
        }
        Ok(())
    }

    fn run_ple_injection_decode_batch<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        other_seqs: &mut [Box<SeqState<Qwen4Cache>>],
        token_ids: &[u32],
        layer: usize,
    ) -> Result<(), Qwen4RunnerError> {
        let ple_spec = self.config.ple().ok_or(Qwen4RunnerError::MissingPleState)?;
        let k = token_ids.len();
        let h = self.dims.h;
        let hc = self.dims.hc;
        let hc_dim = self.dims.hc_dim;
        let eps = self.config.rms_norm_eps();
        let norm_conv = weights.rms_norm_convention();

        for (col, &tid) in token_ids.iter().enumerate() {
            let prev_tokens = if col == 0 {
                self.seq
                    .cache()
                    .ple_state
                    .as_ref()
                    .ok_or(Qwen4RunnerError::MissingPleState)?
                    .prev_tokens()
            } else {
                other_seqs[col - 1]
                    .cache()
                    .ple_state
                    .as_ref()
                    .ok_or(Qwen4RunnerError::MissingPleState)?
                    .prev_tokens()
            };
            ple_build_ngram_window(
                tid,
                prev_tokens,
                ple_spec.eos_token_id(),
                &mut self.scratch.ple_window,
            )?;
            ple_compute_row_indices(
                ple_spec,
                &self.scratch.ple_window,
                &mut self.scratch.ple_rows,
            )?;
            weights.ple_lookup_concat(
                &self.scratch.ple_rows,
                &mut self.scratch.ple_emb[col * h..(col + 1) * h],
            )?;
        }

        weights.project_ple_kv(
            layer,
            &self.scratch.ple_emb[..k * h],
            k,
            &mut self.scratch.ple_key[..k * hc_dim],
            &mut self.scratch.ple_val[..k * h],
        )?;

        let norm_key_w = weights.ple_norm_key_weight(layer)?;
        let norm_query_w = weights.ple_norm_query_weight(layer)?;
        let norm_conv_w = weights.ple_norm_conv_weight(layer)?;
        let conv_w = weights.ple_conv1d_weight(layer)?;
        for (col, &tid) in token_ids.iter().enumerate() {
            let ple_state = if col == 0 {
                self.seq
                    .cache_mut()
                    .ple_state
                    .as_mut()
                    .ok_or(Qwen4RunnerError::MissingPleState)?
            } else {
                other_seqs[col - 1]
                    .cache_mut()
                    .ple_state
                    .as_mut()
                    .ok_or(Qwen4RunnerError::MissingPleState)?
            };
            let streams_col = &self.scratch.streams[col * hc_dim..(col + 1) * hc_dim];
            grouped_rms_norm_with_convention(
                &self.scratch.ple_key[col * hc_dim..(col + 1) * hc_dim],
                hc,
                norm_key_w,
                norm_conv,
                eps,
                &mut self.scratch.ple_key_norm,
            )?;
            grouped_rms_norm_with_convention(
                streams_col,
                hc,
                norm_query_w,
                norm_conv,
                eps,
                &mut self.scratch.ple_query_norm,
            )?;
            ple_gate_conv_and_inject(
                streams_col,
                &self.scratch.ple_key_norm,
                &self.scratch.ple_val[col * h..(col + 1) * h],
                &self.scratch.ple_query_norm,
                norm_conv_w,
                conv_w,
                hc,
                norm_conv,
                eps,
                ple_state,
                &mut self.scratch.ple_v_scr,
                &mut self.scratch.ple_vn_scr,
                &mut self.scratch.ple_next_streams,
            )?;
            self.scratch.streams[col * hc_dim..(col + 1) * hc_dim]
                .copy_from_slice(&self.scratch.ple_next_streams);
            ple_state.push_token(tid);
        }
        Ok(())
    }

    fn run_gdn_mixer_decode_batch<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        other_seqs: &mut [Box<SeqState<Qwen4Cache>>],
        layer: usize,
        k: usize,
    ) -> Result<(), Qwen4RunnerError> {
        let h = self.dims.h;
        let conv_dim = self.dims.conv_dim;
        let val_dim = self.dims.val_dim;
        let nv = self.dims.nv;
        let eps = self.config.rms_norm_eps();
        let decay_conv = weights.gdn_decay_convention();
        let head_map = weights.gdn_head_mapping();

        weights.project_linear_qkv_gate(
            layer,
            &self.scratch.mixed_x[..k * h],
            k,
            &mut self.scratch.gdn_qkv[..k * conv_dim],
            &mut self.scratch.gdn_z[..k * val_dim],
        )?;
        weights.project_linear_beta_alpha(
            layer,
            &self.scratch.mixed_x[..k * h],
            k,
            &mut self.scratch.gdn_beta[..k * nv],
            &mut self.scratch.gdn_alpha[..k * nv],
        )?;

        let t_step = self.profile_enabled.then(Instant::now);
        for col in 0..k {
            let qkv_c = &self.scratch.gdn_qkv[col * conv_dim..(col + 1) * conv_dim];
            let z_c = &self.scratch.gdn_z[col * val_dim..(col + 1) * val_dim];
            let alpha_c = &self.scratch.gdn_alpha[col * nv..(col + 1) * nv];
            let beta_c = &self.scratch.gdn_beta[col * nv..(col + 1) * nv];
            let out_c = &mut self.scratch.gdn_out[col * val_dim..(col + 1) * val_dim];
            let gdn = {
                let cache = if col == 0 {
                    self.seq.cache_mut()
                } else {
                    other_seqs[col - 1].cache_mut()
                };
                let Qwen4LayerSlot::Linear(ref mut gdn) = cache.layers[layer] else {
                    return Err(Qwen4RunnerError::LayerKindMismatch { layer });
                };
                gdn
            };
            let ran_tiled = weights.try_host_gdn_columns(
                layer,
                GdnHostStep {
                    state: gdn,
                    k: 1,
                    mixed_qkv_in: qkv_c,
                    z: z_c,
                    a: alpha_c,
                    b: beta_c,
                    decay_convention: decay_conv,
                    head_mapping: head_map,
                    gate_act: GdnOutputGateAct::Sigmoid,
                    rms_norm_eps: eps,
                    snapshot: None,
                    mixed_conv_scratch: &mut self.scratch.gdn_conv_out[..conv_dim],
                    output: out_c,
                },
            )?;
            if !ran_tiled {
                let conv_w = weights.linear_conv1d_weight(layer)?;
                let a_param = weights.linear_a_param(layer)?;
                let dt_bias = weights.linear_dt_bias(layer)?;
                let norm_w = weights.linear_norm_weight(layer)?;
                let conv_buf = &mut self.scratch.gdn_conv_out[..conv_dim];
                gdn.causal_conv1d_step_silu(qkv_c, conv_w, conv_buf)?;
                gdn.recurrent_step_with_gate_act(
                    conv_buf,
                    z_c,
                    alpha_c,
                    beta_c,
                    a_param,
                    dt_bias,
                    decay_conv,
                    head_map,
                    GdnOutputGateAct::Sigmoid,
                    norm_w,
                    eps,
                    out_c,
                )?;
            }
        }
        if let Some(t) = t_step {
            self.profile.gdn_step_ns = self
                .profile
                .gdn_step_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        }

        weights.project_linear_out(
            layer,
            &self.scratch.gdn_out[..k * val_dim],
            k,
            &mut self.scratch.sublayer_out[..k * h],
        )?;
        Ok(())
    }

    fn run_qsa_mixer_decode_batch<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        other_seqs: &mut [Box<SeqState<Qwen4Cache>>],
        layer: usize,
        k: usize,
        start_positions: &[usize],
    ) -> Result<(), Qwen4RunnerError> {
        let attn = self.config.attention();
        let h = self.dims.h;
        let q_dim = self.dims.q_dim;
        let q_gate_dim = self.dims.q_gate_dim;
        let kv_dim = self.dims.kv_dim;
        let idx_spec = self.config.indexer();
        let idx_heads = idx_spec.num_heads();
        let idx_hd = idx_spec.head_dim();
        let idx_q_dim = self.dims.idx_q_dim;
        let max_blocks = self.dims.max_blocks;
        let max_sel = self.dims.max_sel;
        let qsa_head_scores = self.dims.qsa_head_scores;
        let eps = self.config.rms_norm_eps();
        let norm_conv = weights.rms_norm_convention();

        weights.project_qsa_qkv(
            layer,
            &self.scratch.mixed_x[..k * h],
            k,
            &mut self.scratch.qsa_q_gate[..k * q_gate_dim],
            &mut self.scratch.qsa_k[..k * kv_dim],
            &mut self.scratch.qsa_v[..k * kv_dim],
        )?;
        weights.project_indexer_qk(
            layer,
            &self.scratch.mixed_x[..k * h],
            k,
            &mut self.scratch.idx_q[..k * idx_q_dim],
            &mut self.scratch.idx_k[..k * idx_hd],
        )?;

        for (col, &start_pos) in start_positions.iter().enumerate() {
            let pos = MropePosition::text(
                u32::try_from(start_pos)
                    .map_err(|_| Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?,
            );
            {
                let idx_q_norm_w = weights.indexer_q_norm_weight(layer)?;
                let raw_idx_q = &self.scratch.idx_q[col * idx_q_dim..(col + 1) * idx_q_dim];
                let idx_q_norm =
                    &mut self.scratch.idx_q_norm[col * idx_q_dim..(col + 1) * idx_q_dim];
                for ih in 0..idx_heads {
                    let dst = &mut idx_q_norm[ih * idx_hd..(ih + 1) * idx_hd];
                    rms_norm_with_convention(
                        &raw_idx_q[ih * idx_hd..(ih + 1) * idx_hd],
                        idx_q_norm_w,
                        norm_conv,
                        eps,
                        dst,
                    )?;
                    self.rope.apply_head_in_place(dst, pos)?;
                }
            }
            let column = &mut self.scratch.qsa_columns[col];
            {
                let q_norm_w = weights.qsa_q_norm_weight(layer)?;
                let k_norm_w = weights.qsa_k_norm_weight(layer)?;
                prepare_qkv_step(
                    attn,
                    &self.rope,
                    pos,
                    &self.scratch.qsa_q_gate[col * q_gate_dim..(col + 1) * q_gate_dim],
                    &self.scratch.qsa_k[col * kv_dim..(col + 1) * kv_dim],
                    q_norm_w,
                    k_norm_w,
                    norm_conv,
                    eps,
                    &mut column.q_norm,
                    Some(&mut column.gate),
                    &mut self.scratch.qsa_k_norm,
                )?;
            }
            let idx_k_norm_w = weights.indexer_k_norm_weight(layer)?;
            let cache = if col == 0 {
                self.seq.cache_mut()
            } else {
                other_seqs[col - 1].cache_mut()
            };
            let (prefix_len, dense) = {
                let indexer = Self::qsa_indexer_mut(cache, layer, false)?;
                indexer.append_raw_k_and_pool(
                    &self.scratch.idx_k[col * idx_hd..(col + 1) * idx_hd],
                    idx_k_norm_w,
                    norm_conv,
                    eps,
                    &self.rope,
                    pos,
                )?;
                let prefix_len = indexer.seq_len();
                let dense = indexer.attends_densely_at(prefix_len)?;
                (prefix_len, dense)
            };
            {
                let kv_buf = Self::qsa_kv_mut(cache, layer, false)?;
                kv_buf.append_token(
                    &self.scratch.qsa_k_norm,
                    &self.scratch.qsa_v[col * kv_dim..(col + 1) * kv_dim],
                )?;
            }
            column.prefix_len = prefix_len;
            column.dense = dense;
            column.n_sel = prefix_len;

            if !dense {
                let g_vis = Self::qsa_indexer(cache, layer, false)?.pooled_blocks_at(prefix_len)?;
                let sparse_col = [QsaIndexerColumn {
                    q_idx: &self.scratch.idx_q_norm[col * idx_q_dim..(col + 1) * idx_q_dim],
                    g_vis,
                }];
                let scores_slice = &mut self.scratch.idx_block_scores[..max_blocks];
                let ran_host_idx = {
                    let indexer = Self::qsa_indexer(cache, layer, false)?;
                    weights.try_host_qsa_indexer_scores(
                        idx_spec,
                        indexer.pooled_k_slice(),
                        &sparse_col,
                        max_blocks,
                        scores_slice,
                    )?
                };
                if !ran_host_idx {
                    let indexer = Self::qsa_indexer(cache, layer, false)?;
                    execute_qsa_indexer_scores_reference(
                        idx_spec,
                        indexer.pooled_k_slice(),
                        &sparse_col,
                        max_blocks,
                        scores_slice,
                    )?;
                }
                let indexer = Self::qsa_indexer(cache, layer, false)?;
                column.n_sel = indexer.select_visible_positions_from_scores_at(
                    prefix_len,
                    &scores_slice[..g_vis],
                    &mut column.block_indices,
                    &mut column.selected_positions,
                )?;
            }

            let gqa_col = [SparseGqaColumn {
                query: &column.q_norm,
                gate: Some(&column.gate),
                positions: if column.dense {
                    KvPositionSet::Dense(column.prefix_len)
                } else {
                    KvPositionSet::Sparse(&column.selected_positions[..column.n_sel])
                },
            }];
            let Qwen4LayerSlot::Full { ref kv, .. } = cache.layers[layer] else {
                return Err(Qwen4RunnerError::LayerKindMismatch { layer });
            };
            let kv_view = kv.as_view()?;
            let scores_scratch = &mut self.scratch.qsa_scores_scratch[..qsa_head_scores];
            let out_slice = &mut self.scratch.qsa_attn_out[col * q_dim..(col + 1) * q_dim];
            if !weights.try_host_sparse_gqa_columns(
                attn,
                kv_view,
                &gqa_col,
                max_sel,
                scores_scratch,
                out_slice,
            )? {
                execute_sparse_gqa_columns_reference(
                    attn,
                    kv_view,
                    &gqa_col,
                    scores_scratch,
                    out_slice,
                )?;
            }
        }

        weights.project_qsa_out(
            layer,
            &self.scratch.qsa_attn_out[..k * q_dim],
            k,
            &mut self.scratch.sublayer_out[..k * h],
        )?;
        Ok(())
    }

    /// Runs `k` (`2..=MAX_DECODE_COLUMNS`) tokens through the Qwen4 trunk while capturing a
    /// post-column-0 rollback snapshot (`seq_len = start_pos + 1`) directly into `snap_col0` in
    /// the same forward pass.
    fn forward_verify_batch_inner<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        token_ids: &[u32],
        snap_col0: &mut Qwen4TrunkSnapshot,
    ) -> Result<(), Qwen4RunnerError> {
        self.stage_digests.clear();
        let k = token_ids.len();
        if !(2..=MAX_DECODE_COLUMNS).contains(&k) {
            return Err(Qwen4RunnerError::InvalidBatchColumns {
                actual: k,
                max: MAX_DECODE_COLUMNS,
            });
        }
        if self.seq.cache().is_poisoned() {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        if snap_col0.cache_id != self.seq.cache().cache_id
            || snap_col0.ple_state.is_some() != self.seq.cache().ple_state.is_some()
            || snap_col0.last_trunk_hidden.len() != self.dims.hc_dim
            || snap_col0.mtp_seq_len.is_some() != self.seq.cache().mtp_indexer.is_some()
        {
            return Err(Qwen4RunnerError::SnapshotCacheMismatch);
        }
        let mut lin_idx = 0usize;
        for slot in &self.seq.cache().layers {
            if let Qwen4LayerSlot::Linear(gdn) = slot {
                let Some(dst) = snap_col0.linear_states.get(lin_idx) else {
                    return Err(Qwen4RunnerError::SnapshotCacheMismatch);
                };
                if dst.conv_window.len() != gdn.conv_window().len()
                    || dst.recurrent_state.len() != gdn.recurrent_state().len()
                {
                    return Err(Qwen4RunnerError::SnapshotCacheMismatch);
                }
                lin_idx += 1;
            }
        }
        if lin_idx != snap_col0.linear_states.len() {
            return Err(Qwen4RunnerError::SnapshotCacheMismatch);
        }

        let start_pos = self.seq.cache().seq_len();
        let end_pos = start_pos
            .checked_add(k)
            .ok_or(Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?;
        if end_pos > self.seq.cache().max_seq_len() {
            return Err(Qwen4RunnerError::Cache(CacheError::SequenceFull {
                max_seq_len: self.seq.cache().max_seq_len(),
            }));
        }
        for &tid in token_ids {
            if (tid as usize) >= self.config.vocab_size() {
                return Err(Qwen4RunnerError::InvalidTokenId {
                    token_id: tid,
                    vocab_size: self.config.vocab_size(),
                });
            }
        }

        // Invalidate snapshot and poison cache until every layer commits cleanly.
        self.projected_logit_cols = 0;
        snap_col0.generation = None;
        snap_col0.accel_gdn_snap_seq = None;
        self.accel_gdn_snap_seq = None;
        self.seq.cache_mut().poisoned = true;
        self.seq.trunk_mut().clear();
        self.seq.draft_mut().clear();

        let res = self.forward_columns_inner(
            weights,
            token_ids,
            start_pos,
            Qwen4LogitMode::AllColumns,
            Some(snap_col0),
        );
        if res.is_ok() {
            self.seq.cache_mut().commit_trunk_advance(end_pos);
            self.seq.cache_mut().poisoned = false;
            self.seq.trunk_mut().set_valid(start_pos, k);
            self.projected_logit_cols = k;

            let hc_dim = self.dims.hc_dim;
            snap_col0.seq_len = start_pos + 1;
            snap_col0.mtp_seq_len = self
                .seq
                .cache()
                .mtp_indexer
                .as_deref()
                .map(QsaIndexerCache::seq_len);
            snap_col0
                .last_trunk_hidden
                .copy_from_slice(&self.seq.trunk().buffer()[..hc_dim]);
            snap_col0.last_trunk_col_pos = Some(start_pos);
            snap_col0.generation = Some(self.seq.cache().generation);
            self.accel_gdn_snap_counter = self.accel_gdn_snap_counter.wrapping_add(1);
            let seq = self.accel_gdn_snap_counter;
            self.accel_gdn_snap_seq = Some(seq);
            snap_col0.accel_gdn_snap_seq = Some(seq);
        } else {
            self.stage_digests.clear();
        }
        res
    }

    fn project_trunk_col_logits_inner<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        trunk_col: usize,
    ) -> Result<&[f32], Qwen4RunnerError> {
        self.stage_digests.clear();
        if self.seq.cache().is_poisoned() {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        let avail = self.seq.trunk().cols();
        if trunk_col >= avail {
            return Err(Qwen4RunnerError::InvalidBatchColumns {
                actual: trunk_col.saturating_add(1),
                max: avail,
            });
        }
        let vocab = self.config.vocab_size();
        if trunk_col < self.projected_logit_cols {
            let h = self.dims.h;
            let out_range = trunk_col * vocab..(trunk_col + 1) * vocab;
            if self.stage_digests_enabled {
                self.stage_digests.push((
                    StageId::FinalNorm,
                    fork_fnv1a64_f32(
                        &self.scratch.final_hidden[trunk_col * h..(trunk_col + 1) * h],
                    ),
                ));
                self.stage_digests.push((
                    StageId::Logits,
                    fork_fnv1a64_f32(&self.scratch.logits[out_range.clone()]),
                ));
            }
            return Ok(&self.scratch.logits[out_range]);
        }
        self.project_trunk_columns_logits(weights, trunk_col, 1)
    }

    /// Projects column-major logits (`col_count * vocab_size`) for contiguous saved trunk columns
    /// `col_start..col_start + col_count` (`1..=MAX_DECODE_COLUMNS`) in a single batched
    /// `output_hc_*` collapse and `K = col_count` `lm_head` projection without mutating any cache.
    pub fn project_trunk_columns_logits<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        col_start: usize,
        col_count: usize,
    ) -> Result<&[f32], Qwen4RunnerError> {
        self.stage_digests.clear();
        if self.seq.cache().is_poisoned() {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        if col_count == 0 || col_count > MAX_DECODE_COLUMNS {
            return Err(Qwen4RunnerError::InvalidBatchColumns {
                actual: col_count,
                max: MAX_DECODE_COLUMNS,
            });
        }
        let avail = self.seq.trunk().cols();
        if col_start
            .checked_add(col_count)
            .is_none_or(|end| end > avail)
        {
            return Err(Qwen4RunnerError::InvalidBatchColumns {
                actual: col_start.saturating_add(col_count),
                max: avail,
            });
        }
        self.projected_logit_cols = 0;
        let h = self.dims.h;
        let vocab = self.config.vocab_size();
        let t0 = self.profile_enabled.then(Instant::now);
        self.run_hc_collapse_columns(weights, col_start, col_count, HcCollapseTarget::TrunkOutput)?;
        if let Some(t) = t0 {
            self.profile.hc_ns = self
                .profile
                .hc_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        }
        let t1 = self.profile_enabled.then(Instant::now);
        weights.project_lm_head(
            &self.scratch.final_hidden[..col_count * h],
            col_count,
            &mut self.scratch.logits[..col_count * vocab],
        )?;
        if let Some(t) = t1 {
            self.profile.lm_head_ns = self
                .profile
                .lm_head_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        }
        if self.stage_digests_enabled {
            self.stage_digests.push((
                StageId::FinalNorm,
                fork_fnv1a64_f32(&self.scratch.final_hidden[..col_count * h]),
            ));
            self.stage_digests.push((
                StageId::Logits,
                fork_fnv1a64_f32(&self.scratch.logits[..col_count * vocab]),
            ));
        }
        if col_start == 0 {
            self.projected_logit_cols = col_count;
        }
        Ok(&self.scratch.logits[..col_count * vocab])
    }

    fn forward_columns_inner<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        token_ids: &[u32],
        start_pos: usize,
        logit_mode: Qwen4LogitMode,
        mut snap_col0: Option<&mut Qwen4TrunkSnapshot>,
    ) -> Result<(), Qwen4RunnerError> {
        let k = token_ids.len();
        let h = self.dims.h;
        let hc = self.dims.hc;
        let hc_dim = self.dims.hc_dim;

        // 1. Token embeddings -> replicate across `hc` Hyper-Connection streams.
        weights.embed_tokens(token_ids, &mut self.scratch.embed[..k * h])?;
        for col in 0..k {
            hc_init_streams(
                &self.scratch.embed[col * h..(col + 1) * h],
                hc,
                &mut self.scratch.streams[col * hc_dim..(col + 1) * hc_dim],
            )?;
        }
        if self.stage_digests_enabled {
            self.stage_digests.push((
                StageId::Embed,
                fork_fnv1a64_f32(&self.scratch.streams[..k * hc_dim]),
            ));
        }

        // 2. Trunk layers `0..num_layers`.
        let num_layers = self.config.num_layers();
        let prof = self.profile_enabled;
        if prof {
            self.profile.trunk_calls = self.profile.trunk_calls.saturating_add(1);
            self.profile.trunk_tokens = self.profile.trunk_tokens.saturating_add(k as u64);
        }
        let mut lin_idx = 0usize;
        for layer in 0..num_layers {
            if self.config.ple().is_some_and(|p| p.layer_index() == layer) {
                let t0 = prof.then(Instant::now);
                self.run_ple_injection(weights, token_ids, layer, snap_col0.as_deref_mut())?;
                if let Some(t) = t0 {
                    self.profile.ple_ns = self
                        .profile
                        .ple_ns
                        .saturating_add(t.elapsed().as_nanos() as u64);
                }
            }

            let t_hc1 = prof.then(Instant::now);
            self.run_hc_mix(weights, layer, HcSublayer::Attention, k)?;
            if let Some(t) = t_hc1 {
                self.profile.hc_ns = self
                    .profile
                    .hc_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            }
            match self.config.layer_kinds()[layer] {
                LayerKind::LinearAttention => {
                    let t0 = prof.then(Instant::now);
                    self.run_gdn_mixer(
                        weights,
                        layer,
                        lin_idx,
                        k,
                        start_pos,
                        snap_col0.as_deref_mut(),
                    )?;
                    lin_idx += 1;
                    if let Some(t) = t0 {
                        self.profile.gdn_ns = self
                            .profile
                            .gdn_ns
                            .saturating_add(t.elapsed().as_nanos() as u64);
                    }
                }
                LayerKind::FullAttention => {
                    let t0 = prof.then(Instant::now);
                    self.run_qsa_mixer(weights, layer, k, start_pos, false)?;
                    if let Some(t) = t0 {
                        self.profile.qsa_ns = self
                            .profile
                            .qsa_ns
                            .saturating_add(t.elapsed().as_nanos() as u64);
                    }
                }
            }
            for col in 0..k {
                weights.hc_combine(
                    &mut self.scratch.streams[col * hc_dim..(col + 1) * hc_dim],
                    &self.scratch.hc_alpha[col * hc..(col + 1) * hc],
                    &self.scratch.sublayer_out[col * h..(col + 1) * h],
                )?;
            }
            let layer_u16 = u16::try_from(layer)
                .map_err(|_| Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?;
            if self.stage_digests_enabled {
                self.stage_digests.push((
                    StageId::LayerAttn { layer: layer_u16 },
                    fork_fnv1a64_f32(&self.scratch.streams[..k * hc_dim]),
                ));
            }

            let t_hc2 = prof.then(Instant::now);
            self.run_hc_mix(weights, layer, HcSublayer::Ffn, k)?;
            if let Some(t) = t_hc2 {
                self.profile.hc_ns = self
                    .profile
                    .hc_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            }
            self.run_moe_ffn(weights, layer, k, false)?;
            for col in 0..k {
                weights.hc_combine(
                    &mut self.scratch.streams[col * hc_dim..(col + 1) * hc_dim],
                    &self.scratch.hc_alpha[col * hc..(col + 1) * hc],
                    &self.scratch.sublayer_out[col * h..(col + 1) * h],
                )?;
            }
            if self.stage_digests_enabled {
                self.stage_digests.push((
                    StageId::LayerFfn { layer: layer_u16 },
                    fork_fnv1a64_f32(&self.scratch.streams[..k * hc_dim]),
                ));
            }
        }

        // Preserve pre-collapse HC-wide streams for MTP drafting before final collapse.
        self.seq.trunk_mut().buffer_mut()[..k * hc_dim]
            .copy_from_slice(&self.scratch.streams[..k * hc_dim]);

        // 3. Final output Hyper-Connection collapse -> `lm_head`.
        let proj_range = match logit_mode {
            Qwen4LogitMode::None => None,
            Qwen4LogitMode::LastColumnOnly => Some((k - 1, 1)),
            Qwen4LogitMode::AllColumns => Some((0, k)),
        };
        if let Some((col_start, col_count)) = proj_range {
            let vocab = self.config.vocab_size();
            let t_hc = prof.then(Instant::now);
            self.run_hc_collapse_columns(
                weights,
                col_start,
                col_count,
                HcCollapseTarget::TrunkOutput,
            )?;
            if let Some(t) = t_hc {
                self.profile.hc_ns = self
                    .profile
                    .hc_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            }
            if self.stage_digests_enabled {
                self.stage_digests.push((
                    StageId::FinalNorm,
                    fork_fnv1a64_f32(&self.scratch.final_hidden[..col_count * h]),
                ));
            }
            let t_lm = prof.then(Instant::now);
            weights.project_lm_head(
                &self.scratch.final_hidden[..col_count * h],
                col_count,
                &mut self.scratch.logits[..col_count * vocab],
            )?;
            if let Some(t) = t_lm {
                self.profile.lm_head_ns = self
                    .profile
                    .lm_head_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            }
            if self.stage_digests_enabled {
                self.stage_digests.push((
                    StageId::Logits,
                    fork_fnv1a64_f32(&self.scratch.logits[..col_count * vocab]),
                ));
            }
        }
        Ok(())
    }

    fn run_hc_mix<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        layer: usize,
        sublayer: HcSublayer,
        k: usize,
    ) -> Result<(), Qwen4RunnerError> {
        let h = self.dims.h;
        let hc = self.dims.hc;
        let hc_dim = self.dims.hc_dim;
        let lr = self.dims.lr;
        let eps = self.config.rms_norm_eps();
        let norm_conv = weights.rms_norm_convention();

        let is_ffn = matches!(sublayer, HcSublayer::Ffn);
        if weights.try_accel_hc_mix(
            layer,
            is_ffn,
            k,
            &self.scratch.streams[..k * hc_dim],
            eps,
            norm_conv,
            &mut self.scratch.mixed_x[..k * h],
            &mut self.scratch.hc_alpha[..k * hc],
        )? {
            return Ok(());
        }
        {
            let norm_w = match sublayer {
                HcSublayer::Attention => weights.hc_attn_norm_weight(layer)?,
                HcSublayer::Ffn => weights.hc_ffn_norm_weight(layer)?,
            };
            for col in 0..k {
                grouped_rms_norm_with_convention(
                    &self.scratch.streams[col * hc_dim..(col + 1) * hc_dim],
                    hc,
                    norm_w,
                    norm_conv,
                    eps,
                    &mut self.scratch.normed_streams[col * hc_dim..(col + 1) * hc_dim],
                )?;
            }
        }
        match sublayer {
            HcSublayer::Attention => {
                weights.project_hc_attn_down_inject(
                    layer,
                    &self.scratch.normed_streams[..k * hc_dim],
                    k,
                    &mut self.scratch.hc_down[..k * lr],
                    &mut self.scratch.hc_inject[..k * hc],
                )?;
            }
            HcSublayer::Ffn => {
                weights.project_hc_ffn_down_inject(
                    layer,
                    &self.scratch.normed_streams[..k * hc_dim],
                    k,
                    &mut self.scratch.hc_down[..k * lr],
                    &mut self.scratch.hc_inject[..k * hc],
                )?;
            }
        }
        hc_scale_and_silu_in_place(&mut self.scratch.hc_down[..k * lr], hc)?;
        match sublayer {
            HcSublayer::Attention => {
                weights.project_hc_attn_up(
                    layer,
                    &self.scratch.hc_down[..k * lr],
                    k,
                    &mut self.scratch.hc_up[..k * hc_dim],
                )?;
            }
            HcSublayer::Ffn => {
                weights.project_hc_ffn_up(
                    layer,
                    &self.scratch.hc_down[..k * lr],
                    k,
                    &mut self.scratch.hc_up[..k * hc_dim],
                )?;
            }
        }
        for col in 0..k {
            hc_apply_gates_and_mean(
                &self.scratch.normed_streams[col * hc_dim..(col + 1) * hc_dim],
                &self.scratch.hc_up[col * hc_dim..(col + 1) * hc_dim],
                hc,
                &mut self.scratch.mixed_x[col * h..(col + 1) * h],
            )?;
            hc_compute_inject_alpha(
                &self.scratch.hc_inject[col * hc..(col + 1) * hc],
                hc,
                &mut self.scratch.hc_alpha[col * hc..(col + 1) * hc],
            )?;
        }
        Ok(())
    }

    fn run_hc_collapse_columns<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        col_start: usize,
        col_count: usize,
        target: HcCollapseTarget,
    ) -> Result<(), Qwen4RunnerError> {
        let h = self.dims.h;
        let hc = self.dims.hc;
        let hc_dim = self.dims.hc_dim;
        let lr = self.dims.lr;
        let eps = self.config.rms_norm_eps();
        let norm_conv = weights.rms_norm_convention();

        {
            let (norm_w, src_streams) = match target {
                HcCollapseTarget::TrunkOutput => (
                    weights.output_hc_norm_weight()?,
                    &self.seq.trunk().buffer()
                        [col_start * hc_dim..(col_start + col_count) * hc_dim],
                ),
                HcCollapseTarget::TrunkOutputScratch => (
                    weights.output_hc_norm_weight()?,
                    &self.scratch.streams[col_start * hc_dim..(col_start + col_count) * hc_dim],
                ),
                HcCollapseTarget::MtpHead => (
                    weights.mtp_hc_head_norm_weight()?,
                    &self.scratch.streams[col_start * hc_dim..(col_start + col_count) * hc_dim],
                ),
            };
            for c in 0..col_count {
                grouped_rms_norm_with_convention(
                    &src_streams[c * hc_dim..(c + 1) * hc_dim],
                    hc,
                    norm_w,
                    norm_conv,
                    eps,
                    &mut self.scratch.normed_streams[c * hc_dim..(c + 1) * hc_dim],
                )?;
            }
        }
        match target {
            HcCollapseTarget::TrunkOutput | HcCollapseTarget::TrunkOutputScratch => {
                weights.project_output_hc_down(
                    &self.scratch.normed_streams[..col_count * hc_dim],
                    col_count,
                    &mut self.scratch.hc_down[..col_count * lr],
                )?;
            }
            HcCollapseTarget::MtpHead => {
                debug_assert_eq!(col_count, 1);
                weights.project_mtp_hc_head_down(
                    &self.scratch.normed_streams[..hc_dim],
                    &mut self.scratch.hc_down[..lr],
                )?;
            }
        }
        hc_scale_and_silu_in_place(&mut self.scratch.hc_down[..col_count * lr], hc)?;
        match target {
            HcCollapseTarget::TrunkOutput | HcCollapseTarget::TrunkOutputScratch => {
                weights.project_output_hc_up(
                    &self.scratch.hc_down[..col_count * lr],
                    col_count,
                    &mut self.scratch.hc_up[..col_count * hc_dim],
                )?;
            }
            HcCollapseTarget::MtpHead => {
                debug_assert_eq!(col_count, 1);
                weights.project_mtp_hc_head_up(
                    &self.scratch.hc_down[..lr],
                    &mut self.scratch.hc_up[..hc_dim],
                )?;
            }
        }
        for c in 0..col_count {
            hc_apply_gates_and_mean(
                &self.scratch.normed_streams[c * hc_dim..(c + 1) * hc_dim],
                &self.scratch.hc_up[c * hc_dim..(c + 1) * hc_dim],
                hc,
                &mut self.scratch.final_hidden[c * h..(c + 1) * h],
            )?;
        }
        Ok(())
    }

    fn run_ple_injection<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        token_ids: &[u32],
        layer: usize,
        mut snap_col0: Option<&mut Qwen4TrunkSnapshot>,
    ) -> Result<(), Qwen4RunnerError> {
        let ple_spec = self.config.ple().ok_or(Qwen4RunnerError::MissingPleState)?;
        let k = token_ids.len();
        let h = self.dims.h;
        let hc = self.dims.hc;
        let hc_dim = self.dims.hc_dim;
        let eps = self.config.rms_norm_eps();
        let norm_conv = weights.rms_norm_convention();

        let ple_state = self
            .seq
            .cache_mut()
            .ple_state
            .as_mut()
            .ok_or(Qwen4RunnerError::MissingPleState)?;

        self.scratch
            .ple_prev_tokens
            .copy_from_slice(ple_state.prev_tokens());
        for (col, &tid) in token_ids.iter().enumerate() {
            ple_build_ngram_window(
                tid,
                &self.scratch.ple_prev_tokens,
                ple_spec.eos_token_id(),
                &mut self.scratch.ple_window,
            )?;
            ple_compute_row_indices(
                ple_spec,
                &self.scratch.ple_window,
                &mut self.scratch.ple_rows,
            )?;
            weights.ple_lookup_concat(
                &self.scratch.ple_rows,
                &mut self.scratch.ple_emb[col * h..(col + 1) * h],
            )?;
            let prev_len = self.scratch.ple_prev_tokens.len();
            if prev_len > 0 {
                self.scratch.ple_prev_tokens.copy_within(0..prev_len - 1, 1);
                self.scratch.ple_prev_tokens[0] = tid;
            }
        }

        weights.project_ple_kv(
            layer,
            &self.scratch.ple_emb[..k * h],
            k,
            &mut self.scratch.ple_key[..k * hc_dim],
            &mut self.scratch.ple_val[..k * h],
        )?;

        let norm_key_w = weights.ple_norm_key_weight(layer)?;
        let norm_query_w = weights.ple_norm_query_weight(layer)?;
        let norm_conv_w = weights.ple_norm_conv_weight(layer)?;
        let conv_w = weights.ple_conv1d_weight(layer)?;
        let ple_state = self
            .seq
            .cache_mut()
            .ple_state
            .as_mut()
            .ok_or(Qwen4RunnerError::MissingPleState)?;

        for (col, &tid) in token_ids.iter().enumerate() {
            let streams_col = &self.scratch.streams[col * hc_dim..(col + 1) * hc_dim];
            grouped_rms_norm_with_convention(
                &self.scratch.ple_key[col * hc_dim..(col + 1) * hc_dim],
                hc,
                norm_key_w,
                norm_conv,
                eps,
                &mut self.scratch.ple_key_norm,
            )?;
            grouped_rms_norm_with_convention(
                streams_col,
                hc,
                norm_query_w,
                norm_conv,
                eps,
                &mut self.scratch.ple_query_norm,
            )?;
            ple_gate_conv_and_inject(
                streams_col,
                &self.scratch.ple_key_norm,
                &self.scratch.ple_val[col * h..(col + 1) * h],
                &self.scratch.ple_query_norm,
                norm_conv_w,
                conv_w,
                hc,
                norm_conv,
                eps,
                ple_state,
                &mut self.scratch.ple_v_scr,
                &mut self.scratch.ple_vn_scr,
                &mut self.scratch.ple_next_streams,
            )?;
            self.scratch.streams[col * hc_dim..(col + 1) * hc_dim]
                .copy_from_slice(&self.scratch.ple_next_streams);
            ple_state.push_token(tid);
            if col == 0
                && let Some(snap) = snap_col0.as_deref_mut()
                && let Some(dst_ple) = snap.ple_state.as_mut()
            {
                dst_ple.copy_from(ple_state)?;
            }
        }
        Ok(())
    }

    fn run_gdn_mixer<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        layer: usize,
        lin_idx: usize,
        k: usize,
        start_pos: usize,
        mut snap_col0: Option<&mut Qwen4TrunkSnapshot>,
    ) -> Result<(), Qwen4RunnerError> {
        let h = self.dims.h;
        let conv_dim = self.dims.conv_dim;
        let val_dim = self.dims.val_dim;
        let nv = self.dims.nv;
        let eps = self.config.rms_norm_eps();
        let decay_conv = weights.gdn_decay_convention();
        let head_map = weights.gdn_head_mapping();
        let snap_col = snap_col0.is_some().then_some(0usize);

        match weights.try_accel_gdn_mixer(
            layer,
            k,
            &self.scratch.mixed_x[..k * h],
            decay_conv,
            head_map,
            eps,
            snap_col,
            &mut self.scratch.sublayer_out[..k * h],
        ) {
            Ok(true) => {
                if start_pos == 0 {
                    self.accel_gdn_layers[layer] = true;
                } else if !self.accel_gdn_layers[layer] {
                    return Err(Qwen4RunnerError::Backend(
                        "GDN layer switched from host to accelerator mid-sequence".to_owned(),
                    ));
                }
                return Ok(());
            }
            Ok(false) => {}
            Err(err) => {
                // Device state may have been mutated before the error surfaced (e.g. non-finite
                // output or multi-tile failure at start_pos == 0); mark the layer active so
                // rollback/reset must restore or zero VRAM rather than unpoisoning dirty state.
                self.accel_gdn_layers[layer] = true;
                return Err(err);
            }
        }

        weights.project_linear_qkv_gate(
            layer,
            &self.scratch.mixed_x[..k * h],
            k,
            &mut self.scratch.gdn_qkv[..k * conv_dim],
            &mut self.scratch.gdn_z[..k * val_dim],
        )?;
        weights.project_linear_beta_alpha(
            layer,
            &self.scratch.mixed_x[..k * h],
            k,
            &mut self.scratch.gdn_beta[..k * nv],
            &mut self.scratch.gdn_alpha[..k * nv],
        )?;

        let t_step = self.profile_enabled.then(Instant::now);
        let ran_tiled_host = if !self.accel_gdn_layers[layer] {
            let Qwen4LayerSlot::Linear(ref mut gdn) = self.seq.cache_mut().layers[layer] else {
                return Err(Qwen4RunnerError::LayerKindMismatch { layer });
            };
            let snap_out = snap_col0.as_deref_mut().map(|snap| {
                let dst = &mut snap.linear_states[lin_idx];
                GdnSnapshotOut {
                    col: 0,
                    conv_window: &mut dst.conv_window,
                    recurrent_state: &mut dst.recurrent_state,
                }
            });
            weights.try_host_gdn_columns(
                layer,
                GdnHostStep {
                    state: gdn,
                    k,
                    mixed_qkv_in: &self.scratch.gdn_qkv[..k * conv_dim],
                    z: &self.scratch.gdn_z[..k * val_dim],
                    a: &self.scratch.gdn_alpha[..k * nv],
                    b: &self.scratch.gdn_beta[..k * nv],
                    decay_convention: decay_conv,
                    head_mapping: head_map,
                    gate_act: GdnOutputGateAct::Sigmoid,
                    rms_norm_eps: eps,
                    snapshot: snap_out,
                    mixed_conv_scratch: &mut self.scratch.gdn_conv_out[..k * conv_dim],
                    output: &mut self.scratch.gdn_out[..k * val_dim],
                },
            )?
        } else {
            false
        };

        if !ran_tiled_host {
            for col in 0..k {
                let qkv_c = &self.scratch.gdn_qkv[col * conv_dim..(col + 1) * conv_dim];
                let z_c = &self.scratch.gdn_z[col * val_dim..(col + 1) * val_dim];
                let alpha_c = &self.scratch.gdn_alpha[col * nv..(col + 1) * nv];
                let beta_c = &self.scratch.gdn_beta[col * nv..(col + 1) * nv];
                let out_c = &mut self.scratch.gdn_out[col * val_dim..(col + 1) * val_dim];

                match weights.try_accel_gdn_step(
                    layer, qkv_c, z_c, alpha_c, beta_c, decay_conv, head_map, eps, out_c,
                ) {
                    Ok(true) => {
                        if start_pos + col == 0 {
                            self.accel_gdn_layers[layer] = true;
                        } else if !self.accel_gdn_layers[layer] {
                            return Err(Qwen4RunnerError::Backend(
                                "GDN layer switched from host to accelerator mid-sequence"
                                    .to_owned(),
                            ));
                        }
                        if col == 0 && snap_col0.is_some() {
                            weights.capture_accel_gdn_layer_snapshot(layer)?;
                        }
                    }
                    Ok(false) => {
                        if self.accel_gdn_layers[layer] {
                            return Err(Qwen4RunnerError::Backend(
                                "GDN layer fell back from accelerator to host mid-sequence"
                                    .to_owned(),
                            ));
                        }
                        let conv_w = weights.linear_conv1d_weight(layer)?;
                        let a_param = weights.linear_a_param(layer)?;
                        let dt_bias = weights.linear_dt_bias(layer)?;
                        let norm_w = weights.linear_norm_weight(layer)?;
                        let Qwen4LayerSlot::Linear(ref mut gdn) =
                            self.seq.cache_mut().layers[layer]
                        else {
                            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
                        };
                        let conv_buf = &mut self.scratch.gdn_conv_out[..conv_dim];
                        gdn.causal_conv1d_step_silu(qkv_c, conv_w, conv_buf)?;
                        gdn.recurrent_step_with_gate_act(
                            conv_buf,
                            z_c,
                            alpha_c,
                            beta_c,
                            a_param,
                            dt_bias,
                            decay_conv,
                            head_map,
                            GdnOutputGateAct::Sigmoid,
                            norm_w,
                            eps,
                            out_c,
                        )?;
                        if col == 0
                            && let Some(snap) = snap_col0.as_deref_mut()
                        {
                            let dst = &mut snap.linear_states[lin_idx];
                            dst.conv_window.copy_from_slice(gdn.conv_window());
                            dst.recurrent_state.copy_from_slice(gdn.recurrent_state());
                        }
                    }
                    Err(err) => {
                        self.accel_gdn_layers[layer] = true;
                        return Err(err);
                    }
                }
            }
        }
        if let Some(t) = t_step {
            self.profile.gdn_step_ns = self
                .profile
                .gdn_step_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        }

        weights.project_linear_out(
            layer,
            &self.scratch.gdn_out[..k * val_dim],
            k,
            &mut self.scratch.sublayer_out[..k * h],
        )?;
        Ok(())
    }

    fn run_qsa_mixer<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        layer: usize,
        k: usize,
        start_pos: usize,
        is_mtp: bool,
    ) -> Result<(), Qwen4RunnerError> {
        let h = self.dims.h;
        let q_dim = self.dims.q_dim;
        let q_gate_dim = self.dims.q_gate_dim;
        let kv_dim = self.dims.kv_dim;
        let idx_hd = self.config.indexer().head_dim();
        let idx_q_dim = self.dims.idx_q_dim;

        weights.project_qsa_qkv(
            layer,
            &self.scratch.mixed_x[..k * h],
            k,
            &mut self.scratch.qsa_q_gate[..k * q_gate_dim],
            &mut self.scratch.qsa_k[..k * kv_dim],
            &mut self.scratch.qsa_v[..k * kv_dim],
        )?;
        weights.project_indexer_qk(
            layer,
            &self.scratch.mixed_x[..k * h],
            k,
            &mut self.scratch.idx_q[..k * idx_q_dim],
            &mut self.scratch.idx_k[..k * idx_hd],
        )?;

        let (accel_kv_latched, accel_idx_latched) = if is_mtp {
            (self.accel_mtp_qsa, self.accel_mtp_qsa_idx)
        } else {
            (
                self.accel_qsa_layers[layer],
                self.accel_qsa_idx_layers[layer],
            )
        };
        if !accel_kv_latched && !accel_idx_latched && !weights.qsa_on_accel(layer, is_mtp) {
            self.run_qsa_host_columns(weights, layer, k, start_pos, is_mtp)?;
        } else {
            self.run_qsa_accel_columns(weights, layer, k, start_pos, is_mtp)?;
        }

        weights.project_qsa_out(
            layer,
            &self.scratch.qsa_attn_out[..k * q_dim],
            k,
            &mut self.scratch.sublayer_out[..k * h],
        )?;
        Ok(())
    }

    /// QSA for `k` columns with the layer's KV or indexer state on the accelerator (or latched to
    /// it): one accelerator call scores every column's indexer query, the host picks each column's
    /// blocks from the cache state that existed when that column was the newest token, and one
    /// accelerator call appends all `k` tokens and attends every column. When the accelerator
    /// declines, the columns run on the host one by one.
    fn run_qsa_accel_columns<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        layer: usize,
        k: usize,
        start_pos: usize,
        is_mtp: bool,
    ) -> Result<(), Qwen4RunnerError> {
        let attn = self.config.attention();
        let q_dim = self.dims.q_dim;
        let q_gate_dim = self.dims.q_gate_dim;
        let kv_dim = self.dims.kv_dim;
        let idx_spec = self.config.indexer();
        let idx_heads = idx_spec.num_heads();
        let idx_hd = idx_spec.head_dim();
        let idx_q_dim = self.dims.idx_q_dim;
        let eps = self.config.rms_norm_eps();
        let norm_conv = weights.rms_norm_convention();

        // 1. Host preparation per column, in position order: the only cache writes are the
        //    indexer key appends, so column `c` later reads exactly the first `prefix_len` entries.
        for col in 0..k {
            let pos = MropePosition::text(
                u32::try_from(start_pos + col)
                    .map_err(|_| Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?,
            );
            {
                let idx_q_norm_w = weights.indexer_q_norm_weight(layer)?;
                let raw_idx_q = &self.scratch.idx_q[col * idx_q_dim..(col + 1) * idx_q_dim];
                let idx_q_norm =
                    &mut self.scratch.idx_q_norm[col * idx_q_dim..(col + 1) * idx_q_dim];
                for ih in 0..idx_heads {
                    let dst = &mut idx_q_norm[ih * idx_hd..(ih + 1) * idx_hd];
                    rms_norm_with_convention(
                        &raw_idx_q[ih * idx_hd..(ih + 1) * idx_hd],
                        idx_q_norm_w,
                        norm_conv,
                        eps,
                        dst,
                    )?;
                    self.rope.apply_head_in_place(dst, pos)?;
                }
            }
            let column = &mut self.scratch.qsa_columns[col];
            {
                let q_norm_w = weights.qsa_q_norm_weight(layer)?;
                let k_norm_w = weights.qsa_k_norm_weight(layer)?;
                prepare_qkv_step(
                    attn,
                    &self.rope,
                    pos,
                    &self.scratch.qsa_q_gate[col * q_gate_dim..(col + 1) * q_gate_dim],
                    &self.scratch.qsa_k[col * kv_dim..(col + 1) * kv_dim],
                    q_norm_w,
                    k_norm_w,
                    norm_conv,
                    eps,
                    &mut column.q_norm,
                    Some(&mut column.gate),
                    &mut column.k_norm,
                )?;
            }
            let idx_k_norm_w = weights.indexer_k_norm_weight(layer)?;
            let indexer = Self::qsa_indexer_mut(self.seq.cache_mut(), layer, is_mtp)?;
            indexer.append_raw_k_and_pool(
                &self.scratch.idx_k[col * idx_hd..(col + 1) * idx_hd],
                idx_k_norm_w,
                norm_conv,
                eps,
                &self.rope,
                pos,
            )?;
            column.prefix_len = indexer.seq_len();
            column.dense = indexer.attends_densely_at(column.prefix_len)?;
            column.n_sel = column.prefix_len;
        }

        // 2. Visible positions. Columns within the group budget attend their whole prefix; the
        //    others score every pooled block (one accelerator call for all columns, or the host
        //    scorer per column) and take the top blocks plus the raw tail.
        let any_sparse = self.scratch.qsa_columns[..k].iter().any(|c| !c.dense);
        if any_sparse {
            let g_vis = Self::qsa_indexer(self.seq.cache(), layer, is_mtp)?.pooled_blocks();
            let scored_on_accel = {
                let indexer = Self::qsa_indexer(self.seq.cache(), layer, is_mtp)?;
                match weights.try_accel_qsa_indexer_score(
                    layer,
                    is_mtp,
                    indexer.pooled_k_slice(),
                    g_vis,
                    k,
                    &self.scratch.idx_q_norm[..k * idx_q_dim],
                    &mut self.scratch.idx_block_scores[..k * g_vis],
                ) {
                    Ok(scored) => {
                        if scored {
                            self.latch_accel_qsa_idx(layer, is_mtp);
                        }
                        scored
                    }
                    Err(err) => {
                        self.latch_accel_qsa_idx(layer, is_mtp);
                        return Err(err);
                    }
                }
            };
            let indexer = Self::qsa_indexer(self.seq.cache(), layer, is_mtp)?;
            for col in 0..k {
                let column = &mut self.scratch.qsa_columns[col];
                if column.dense {
                    continue;
                }
                let n_sel = if scored_on_accel {
                    indexer.select_visible_positions_from_scores_at(
                        column.prefix_len,
                        &self.scratch.idx_block_scores[col * g_vis..(col + 1) * g_vis],
                        &mut column.block_indices,
                        &mut column.selected_positions,
                    )?
                } else {
                    indexer.select_visible_positions_at(
                        column.prefix_len,
                        &self.scratch.idx_q_norm[col * idx_q_dim..(col + 1) * idx_q_dim],
                        &mut column.block_scores,
                        &mut column.block_indices,
                        &mut column.selected_positions,
                    )?
                };
                for (dst, &src) in column.selected_u32[..n_sel]
                    .iter_mut()
                    .zip(column.selected_positions[..n_sel].iter())
                {
                    *dst = u32::try_from(src)
                        .map_err(|_| Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?;
                }
                column.n_sel = n_sel;
            }
        }

        // 3. Append and attend every column in one accelerator call.
        let accel_flag = if is_mtp {
            self.accel_mtp_qsa
        } else {
            self.accel_qsa_layers[layer]
        };
        let mut columns = [AttentionColumn::EMPTY; MAX_BATCH_COLUMNS];
        for (col, (slot, column)) in columns
            .iter_mut()
            .zip(self.scratch.qsa_columns[..k].iter())
            .enumerate()
        {
            *slot = AttentionColumn {
                q_normed: &column.q_norm,
                gate: Some(&column.gate),
                k_normed: &column.k_norm,
                v: &self.scratch.qsa_v[col * kv_dim..(col + 1) * kv_dim],
                selected_positions: if column.dense {
                    None
                } else {
                    Some(&column.selected_u32[..column.n_sel])
                },
            };
        }
        match weights.try_accel_qsa_kv_columns(
            layer,
            is_mtp,
            &columns[..k],
            &mut self.scratch.qsa_attn_out[..k * q_dim],
        ) {
            Ok(true) => {
                if start_pos == 0 {
                    self.latch_accel_qsa_kv(layer, is_mtp);
                } else if !accel_flag {
                    // The accelerator advanced its KV cursor while the host cache did not, so the
                    // two cursors have diverged: latch the flag (device state is the one that
                    // moved) and poison the cache.
                    self.latch_accel_qsa_kv(layer, is_mtp);
                    self.seq.cache_mut().poisoned = true;
                    return Err(Qwen4RunnerError::Backend(
                        "QSA KV layer switched from host to accelerator mid-sequence".to_owned(),
                    ));
                }
            }
            Ok(false) => {
                if accel_flag {
                    self.seq.cache_mut().poisoned = true;
                    return Err(Qwen4RunnerError::Backend(
                        "QSA KV layer fell back from accelerator to host mid-sequence".to_owned(),
                    ));
                }
                let kv_buf = Self::qsa_kv_mut(self.seq.cache_mut(), layer, is_mtp)?;
                for col in 0..k {
                    let column = &mut self.scratch.qsa_columns[col];
                    kv_buf.append_token(
                        &column.k_norm,
                        &self.scratch.qsa_v[col * kv_dim..(col + 1) * kv_dim],
                    )?;
                    if column.dense {
                        for (i, slot) in column.selected_positions[..column.n_sel]
                            .iter_mut()
                            .enumerate()
                        {
                            *slot = i;
                        }
                    }
                    sparse_gqa_decode_step(
                        attn,
                        &column.q_norm,
                        Some(&column.gate),
                        kv_buf.as_view()?,
                        &column.selected_positions[..column.n_sel],
                        &mut column.attn_scores,
                        &mut self.scratch.qsa_attn_out[col * q_dim..(col + 1) * q_dim],
                    )?;
                }
            }
            Err(err) => {
                if is_mtp {
                    if start_pos > 0 && !accel_flag {
                        self.seq.cache_mut().poisoned = true;
                    }
                    self.accel_mtp_qsa = true;
                } else {
                    self.accel_qsa_layers[layer] = true;
                }
                return Err(err);
            }
        }
        Ok(())
    }

    fn latch_accel_qsa_idx(&mut self, layer: usize, is_mtp: bool) {
        if is_mtp {
            self.accel_mtp_qsa_idx = true;
        } else {
            self.accel_qsa_idx_layers[layer] = true;
        }
    }

    fn latch_accel_qsa_kv(&mut self, layer: usize, is_mtp: bool) {
        if is_mtp {
            self.accel_mtp_qsa = true;
        } else {
            self.accel_qsa_layers[layer] = true;
        }
    }

    /// The indexer cache a QSA step reads: the MTP head's or trunk `layer`'s.
    fn qsa_indexer(
        cache: &Qwen4Cache,
        layer: usize,
        is_mtp: bool,
    ) -> Result<&QsaIndexerCache, Qwen4RunnerError> {
        if is_mtp {
            return cache
                .mtp_indexer
                .as_deref()
                .ok_or(Qwen4RunnerError::MtpNotSupported);
        }
        match &cache.layers[layer] {
            Qwen4LayerSlot::Full { indexer, .. } => Ok(indexer),
            Qwen4LayerSlot::Linear(_) => Err(Qwen4RunnerError::LayerKindMismatch { layer }),
        }
    }

    fn qsa_indexer_mut(
        cache: &mut Qwen4Cache,
        layer: usize,
        is_mtp: bool,
    ) -> Result<&mut QsaIndexerCache, Qwen4RunnerError> {
        if is_mtp {
            return cache
                .mtp_indexer
                .as_deref_mut()
                .ok_or(Qwen4RunnerError::MtpNotSupported);
        }
        match &mut cache.layers[layer] {
            Qwen4LayerSlot::Full { indexer, .. } => Ok(indexer),
            Qwen4LayerSlot::Linear(_) => Err(Qwen4RunnerError::LayerKindMismatch { layer }),
        }
    }

    /// The host KV buffer a QSA step writes when the layer is not on the accelerator.
    fn qsa_kv_mut(
        cache: &mut Qwen4Cache,
        layer: usize,
        is_mtp: bool,
    ) -> Result<&mut LayerKvBuffer, Qwen4RunnerError> {
        if is_mtp {
            return cache
                .mtp_kv
                .as_mut()
                .ok_or(Qwen4RunnerError::MtpNotSupported);
        }
        match &mut cache.layers[layer] {
            Qwen4LayerSlot::Full { kv, .. } => Ok(kv),
            Qwen4LayerSlot::Linear(_) => Err(Qwen4RunnerError::LayerKindMismatch { layer }),
        }
    }

    /// Host QSA for `1..=MAX_BATCH_COLUMNS` columns (trunk or MTP head).
    ///
    /// First appends every column's indexer key and KV row in position order (the only cache
    /// writes). Pooled blocks and KV rows never change once written, so column `c` then sees
    /// exactly the cache it would have seen when it was the newest token by limiting itself to the
    /// first `start_seq + c + 1` entries. Block scoring and head-parallel dense/sparse GQA then fan
    /// out across `try_host_qsa_indexer_scores` and `try_host_sparse_gqa_columns`, bit-identical to
    /// the sequential reference path even at `k == 1` decode and MTP draft steps.
    fn run_qsa_host_columns<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        layer: usize,
        k: usize,
        start_pos: usize,
        is_mtp: bool,
    ) -> Result<(), Qwen4RunnerError> {
        let attn = self.config.attention();
        let q_dim = self.dims.q_dim;
        let q_gate_dim = self.dims.q_gate_dim;
        let kv_dim = self.dims.kv_dim;
        let idx_spec = self.config.indexer();
        let idx_heads = idx_spec.num_heads();
        let idx_hd = idx_spec.head_dim();
        let idx_q_dim = self.dims.idx_q_dim;
        let max_blocks = self.dims.max_blocks;
        let max_sel = self.dims.max_sel;
        let qsa_head_scores = self.dims.qsa_head_scores;
        let eps = self.config.rms_norm_eps();
        let norm_conv = weights.rms_norm_convention();

        for col in 0..k {
            let pos = MropePosition::text(
                u32::try_from(start_pos + col)
                    .map_err(|_| Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?,
            );
            {
                let idx_q_norm_w = weights.indexer_q_norm_weight(layer)?;
                let raw_idx_q = &self.scratch.idx_q[col * idx_q_dim..(col + 1) * idx_q_dim];
                let idx_q_norm =
                    &mut self.scratch.idx_q_norm[col * idx_q_dim..(col + 1) * idx_q_dim];
                for ih in 0..idx_heads {
                    let dst = &mut idx_q_norm[ih * idx_hd..(ih + 1) * idx_hd];
                    rms_norm_with_convention(
                        &raw_idx_q[ih * idx_hd..(ih + 1) * idx_hd],
                        idx_q_norm_w,
                        norm_conv,
                        eps,
                        dst,
                    )?;
                    self.rope.apply_head_in_place(dst, pos)?;
                }
            }
            let column = &mut self.scratch.qsa_columns[col];
            {
                let q_norm_w = weights.qsa_q_norm_weight(layer)?;
                let k_norm_w = weights.qsa_k_norm_weight(layer)?;
                prepare_qkv_step(
                    attn,
                    &self.rope,
                    pos,
                    &self.scratch.qsa_q_gate[col * q_gate_dim..(col + 1) * q_gate_dim],
                    &self.scratch.qsa_k[col * kv_dim..(col + 1) * kv_dim],
                    q_norm_w,
                    k_norm_w,
                    norm_conv,
                    eps,
                    &mut column.q_norm,
                    Some(&mut column.gate),
                    &mut self.scratch.qsa_k_norm,
                )?;
            }
            let idx_k_norm_w = weights.indexer_k_norm_weight(layer)?;
            let indexer = Self::qsa_indexer_mut(self.seq.cache_mut(), layer, is_mtp)?;
            indexer.append_raw_k_and_pool(
                &self.scratch.idx_k[col * idx_hd..(col + 1) * idx_hd],
                idx_k_norm_w,
                norm_conv,
                eps,
                &self.rope,
                pos,
            )?;
            let prefix_len = indexer.seq_len();
            let dense = indexer.attends_densely_at(prefix_len)?;
            let kv_buf = Self::qsa_kv_mut(self.seq.cache_mut(), layer, is_mtp)?;
            kv_buf.append_token(
                &self.scratch.qsa_k_norm,
                &self.scratch.qsa_v[col * kv_dim..(col + 1) * kv_dim],
            )?;
            column.prefix_len = prefix_len;
            column.dense = dense;
            column.n_sel = prefix_len;
        }

        let mut sparse_cols = [QsaIndexerColumn::EMPTY; MAX_BATCH_COLUMNS];
        let mut sparse_col_indices = [0usize; MAX_BATCH_COLUMNS];
        let mut n_sparse = 0usize;
        {
            let indexer = Self::qsa_indexer(self.seq.cache(), layer, is_mtp)?;
            for (col, column) in self.scratch.qsa_columns[..k].iter().enumerate() {
                if !column.dense {
                    sparse_cols[n_sparse] = QsaIndexerColumn {
                        q_idx: &self.scratch.idx_q_norm[col * idx_q_dim..(col + 1) * idx_q_dim],
                        g_vis: indexer.pooled_blocks_at(column.prefix_len)?,
                    };
                    sparse_col_indices[n_sparse] = col;
                    n_sparse += 1;
                }
            }
        }

        if n_sparse > 0 {
            let scores_slice = &mut self.scratch.idx_block_scores[..n_sparse * max_blocks];
            let ran_host_idx = {
                let indexer = Self::qsa_indexer(self.seq.cache(), layer, is_mtp)?;
                weights.try_host_qsa_indexer_scores(
                    idx_spec,
                    indexer.pooled_k_slice(),
                    &sparse_cols[..n_sparse],
                    max_blocks,
                    scores_slice,
                )?
            };
            let indexer = Self::qsa_indexer(self.seq.cache(), layer, is_mtp)?;
            if !ran_host_idx {
                execute_qsa_indexer_scores_reference(
                    idx_spec,
                    indexer.pooled_k_slice(),
                    &sparse_cols[..n_sparse],
                    max_blocks,
                    scores_slice,
                )?;
            }
            for (s_idx, &col) in sparse_col_indices[..n_sparse].iter().enumerate() {
                let g_vis = sparse_cols[s_idx].g_vis;
                let column = &mut self.scratch.qsa_columns[col];
                column.n_sel = indexer.select_visible_positions_from_scores_at(
                    column.prefix_len,
                    &scores_slice[s_idx * max_blocks..s_idx * max_blocks + g_vis],
                    &mut column.block_indices,
                    &mut column.selected_positions,
                )?;
            }
        }

        let mut gqa_cols = [SparseGqaColumn::EMPTY; MAX_BATCH_COLUMNS];
        for (slot, column) in gqa_cols
            .iter_mut()
            .zip(self.scratch.qsa_columns[..k].iter())
        {
            *slot = SparseGqaColumn {
                query: &column.q_norm,
                gate: Some(&column.gate),
                positions: if column.dense {
                    KvPositionSet::Dense(column.prefix_len)
                } else {
                    KvPositionSet::Sparse(&column.selected_positions[..column.n_sel])
                },
            };
        }

        let kv_view = if is_mtp {
            self.seq
                .cache()
                .mtp_kv
                .as_ref()
                .ok_or(Qwen4RunnerError::MtpNotSupported)?
                .as_view()?
        } else {
            let Qwen4LayerSlot::Full { ref kv, .. } = self.seq.cache().layers[layer] else {
                return Err(Qwen4RunnerError::LayerKindMismatch { layer });
            };
            kv.as_view()?
        };

        let scores_scratch = &mut self.scratch.qsa_scores_scratch[..k * qsa_head_scores];
        let out_slice = &mut self.scratch.qsa_attn_out[..k * q_dim];
        if !weights.try_host_sparse_gqa_columns(
            attn,
            kv_view,
            &gqa_cols[..k],
            max_sel,
            scores_scratch,
            out_slice,
        )? {
            execute_sparse_gqa_columns_reference(
                attn,
                kv_view,
                &gqa_cols[..k],
                scores_scratch,
                out_slice,
            )?;
        }
        Ok(())
    }

    fn run_moe_ffn<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        layer: usize,
        k: usize,
        is_mtp: bool,
    ) -> Result<(), Qwen4RunnerError> {
        let h = self.dims.h;
        let n_exp = self.dims.n_exp;
        let top_k = self.dims.top_k;

        let prof = self.profile_enabled && !is_mtp;
        let t_r = prof.then(Instant::now);
        weights.project_moe_router(
            layer,
            &self.scratch.mixed_x[..k * h],
            k,
            &mut self.scratch.router_logits[..k * n_exp],
        )?;
        if let Some(t) = t_r {
            self.profile.moe_router_ns = self
                .profile
                .moe_router_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        }

        let t_e = prof.then(Instant::now);
        for col in 0..k {
            moe_route_top_k(
                &self.scratch.router_logits[col * n_exp..(col + 1) * n_exp],
                top_k,
                &mut self.scratch.expert_indices[col * top_k..(col + 1) * top_k],
                &mut self.scratch.expert_weights[col * top_k..(col + 1) * top_k],
            )?;
        }
        if k == 1 {
            weights.execute_moe_routed_experts(
                layer,
                &self.scratch.mixed_x[..h],
                &self.scratch.expert_indices[..top_k],
                &self.scratch.expert_weights[..top_k],
                &mut self.scratch.sublayer_out[..h],
            )?;
        } else {
            weights.execute_moe_routed_experts_batch(
                layer,
                &self.scratch.mixed_x[..k * h],
                k,
                top_k,
                &self.scratch.expert_indices[..k * top_k],
                &self.scratch.expert_weights[..k * top_k],
                &mut self.scratch.sublayer_out[..k * h],
            )?;
        }
        if let Some(t) = t_e {
            self.profile.moe_routed_ns = self
                .profile
                .moe_routed_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        }

        let t_s = prof.then(Instant::now);
        weights.add_moe_shared_expert(
            layer,
            &self.scratch.mixed_x[..k * h],
            k,
            &mut self.scratch.sublayer_out[..k * h],
        )?;
        if let Some(t) = t_s {
            self.profile.moe_shared_ns = self
                .profile
                .moe_shared_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        }
        Ok(())
    }

    fn sync_mtp_kv_checked<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        trunk_col: usize,
        next_token_id: u32,
        pos: u32,
    ) -> Result<(), Qwen4RunnerError> {
        let mtp_pos = self.validate_mtp_preconditions(
            MtpHiddenSource::TrunkCol(trunk_col),
            next_token_id,
            pos,
        )?;
        self.seq.draft_mut().clear();
        let t_mtp = self.profile_enabled.then(Instant::now);
        let res = self.sync_mtp_kv_inner(weights, trunk_col, next_token_id, mtp_pos);
        if let Some(t) = t_mtp {
            self.profile.mtp_ns = self
                .profile
                .mtp_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        }
        if res.is_err() {
            self.rollback_mtp_best_effort(weights, mtp_pos);
        } else {
            self.seq.cache_mut().record_mtp_advance();
        }
        res
    }

    fn sync_mtp_kv_inner<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        trunk_col: usize,
        next_token_id: u32,
        mtp_pos: usize,
    ) -> Result<(), Qwen4RunnerError> {
        let h = self.dims.h;
        let kv_dim = self.dims.kv_dim;
        let q_gate_dim = self.dims.q_gate_dim;
        let idx_q_dim = self.dims.idx_q_dim;
        let idx_hd = self.dims.idx_k_dim;
        let eps = self.config.rms_norm_eps();
        let norm_conv = weights.rms_norm_convention();
        let mtp_layer = self.config.num_layers();

        self.prepare_mtp_input_streams(
            weights,
            MtpHiddenSource::TrunkCol(trunk_col),
            next_token_id,
        )?;
        self.run_hc_mix(weights, mtp_layer, HcSublayer::Attention, 1)?;

        weights.project_qsa_qkv(
            mtp_layer,
            &self.scratch.mixed_x[..h],
            1,
            &mut self.scratch.qsa_q_gate[..q_gate_dim],
            &mut self.scratch.qsa_k[..kv_dim],
            &mut self.scratch.qsa_v[..kv_dim],
        )?;
        weights.project_indexer_qk(
            mtp_layer,
            &self.scratch.mixed_x[..h],
            1,
            &mut self.scratch.idx_q[..idx_q_dim],
            &mut self.scratch.idx_k[..idx_hd],
        )?;

        let pos = MropePosition::text(
            u32::try_from(mtp_pos)
                .map_err(|_| Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?,
        );
        {
            let k_norm_w = weights.qsa_k_norm_weight(mtp_layer)?;
            prepare_k_step(
                self.config.attention(),
                &self.rope,
                pos,
                &self.scratch.qsa_k[..kv_dim],
                k_norm_w,
                norm_conv,
                eps,
                &mut self.scratch.qsa_k_norm,
            )?;
        }
        {
            let idx_k_norm_w = weights.indexer_k_norm_weight(mtp_layer)?;
            let idx = self
                .seq
                .cache_mut()
                .mtp_indexer
                .as_mut()
                .ok_or(Qwen4RunnerError::MtpNotSupported)?;
            idx.append_raw_k_and_pool(
                &self.scratch.idx_k[..idx_hd],
                idx_k_norm_w,
                norm_conv,
                eps,
                &self.rope,
                pos,
            )?;
        }
        match weights
            .try_accel_qsa_kv_append_mtp(&self.scratch.qsa_k_norm, &self.scratch.qsa_v[..kv_dim])
        {
            Ok(true) => {
                if mtp_pos == 0 {
                    self.accel_mtp_qsa = true;
                } else if !self.accel_mtp_qsa {
                    self.accel_mtp_qsa = true;
                    self.seq.cache_mut().poisoned = true;
                    return Err(Qwen4RunnerError::Backend(
                        "MTP QSA KV switched from host to accelerator mid-sequence".to_owned(),
                    ));
                }
            }
            Ok(false) => {
                if self.accel_mtp_qsa {
                    self.seq.cache_mut().poisoned = true;
                    return Err(Qwen4RunnerError::Backend(
                        "MTP QSA KV fell back from accelerator to host mid-sequence".to_owned(),
                    ));
                }
                let kv = self
                    .seq
                    .cache_mut()
                    .mtp_kv
                    .as_mut()
                    .ok_or(Qwen4RunnerError::MtpNotSupported)?;
                kv.append_token(&self.scratch.qsa_k_norm, &self.scratch.qsa_v[..kv_dim])?;
            }
            Err(err) => {
                if mtp_pos > 0 && !self.accel_mtp_qsa {
                    self.seq.cache_mut().poisoned = true;
                }
                self.accel_mtp_qsa = true;
                return Err(err);
            }
        }
        Ok(())
    }

    fn validate_mtp_preconditions(
        &self,
        source: MtpHiddenSource,
        token_id: u32,
        pos: u32,
    ) -> Result<usize, Qwen4RunnerError> {
        if self.config.mtp().num_hidden_layers() == 0 {
            return Err(Qwen4RunnerError::MtpNotSupported);
        }
        if self.seq.cache().is_poisoned() {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        if (token_id as usize) >= self.config.vocab_size() {
            return Err(Qwen4RunnerError::InvalidTokenId {
                token_id,
                vocab_size: self.config.vocab_size(),
            });
        }
        let idx_len = self
            .seq
            .cache()
            .mtp_indexer
            .as_ref()
            .ok_or(Qwen4RunnerError::MtpNotSupported)?
            .seq_len();
        if !self.accel_mtp_qsa {
            let kv_len = self
                .seq
                .cache()
                .mtp_kv
                .as_ref()
                .ok_or(Qwen4RunnerError::MtpNotSupported)?
                .seq_len();
            if kv_len != idx_len {
                return Err(Qwen4RunnerError::CachePoisoned);
            }
        }
        let kv_len = idx_len;
        if kv_len >= self.seq.cache().max_seq_len() {
            return Err(Qwen4RunnerError::Cache(CacheError::SequenceFull {
                max_seq_len: self.seq.cache().max_seq_len(),
            }));
        }
        match source {
            MtpHiddenSource::TrunkCol(trunk_col) => {
                if trunk_col >= self.seq.trunk().cols() {
                    return Err(Qwen4RunnerError::InvalidBatchColumns {
                        actual: trunk_col.saturating_add(1),
                        max: self.seq.trunk().cols(),
                    });
                }
                let abs_pos = self
                    .seq
                    .trunk()
                    .start_pos()
                    .checked_add(trunk_col)
                    .ok_or(Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?;
                if abs_pos != kv_len {
                    return Err(Qwen4RunnerError::MtpPositionMismatch {
                        expected: kv_len,
                        actual: abs_pos,
                    });
                }
            }
            MtpHiddenSource::LastMtpStreams => {
                let prev_pos = self
                    .seq
                    .draft()
                    .pos()
                    .ok_or(Qwen4RunnerError::MtpHiddenUnavailable)?;
                let next_pos = prev_pos
                    .checked_add(1)
                    .ok_or(Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?;
                if next_pos != kv_len {
                    return Err(Qwen4RunnerError::MtpPositionMismatch {
                        expected: kv_len,
                        actual: next_pos,
                    });
                }
            }
        }
        let caller_pos = usize::try_from(pos)
            .map_err(|_| Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?;
        if caller_pos != kv_len {
            return Err(Qwen4RunnerError::MtpPositionMismatch {
                expected: kv_len,
                actual: caller_pos,
            });
        }
        Ok(kv_len)
    }

    fn rollback_mtp_best_effort<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        mtp_pos: usize,
    ) {
        if !self.accel_mtp_qsa
            && let Some(ref mut kv) = self.seq.cache_mut().mtp_kv
            && kv.seq_len() > mtp_pos
        {
            let _ = kv.rollback_to(mtp_pos);
        }
        if let Some(ref mut idx) = self.seq.cache_mut().mtp_indexer
            && idx.seq_len() > mtp_pos
        {
            let _ = idx.truncate_to(mtp_pos);
        }
        if self.accel_mtp_qsa || self.accel_mtp_qsa_idx {
            let compress = self.config.indexer().compress_ratio();
            if weights
                .truncate_accel_qsa_mtp(mtp_pos, mtp_pos / compress)
                .is_err()
            {
                self.seq.cache_mut().poisoned = true;
            } else if mtp_pos == 0 && !self.seq.cache_mut().poisoned {
                self.accel_mtp_qsa = false;
                self.accel_mtp_qsa_idx = false;
            }
        }
    }

    fn prepare_mtp_input_streams<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        source: MtpHiddenSource,
        token_id: u32,
    ) -> Result<(), Qwen4RunnerError> {
        let h = self.dims.h;
        let hc = self.dims.hc;
        let hc_dim = self.dims.hc_dim;
        let eps = self.config.rms_norm_eps();
        let norm_conv = weights.rms_norm_convention();

        weights.embed_tokens(&[token_id], &mut self.scratch.embed[..h])?;
        {
            let enorm_w = weights.mtp_enorm_weight()?;
            let hnorm_w = weights.mtp_hnorm_weight()?;
            let src_streams = match source {
                MtpHiddenSource::TrunkCol(col) => {
                    &self.seq.trunk().buffer()[col * hc_dim..(col + 1) * hc_dim]
                }
                MtpHiddenSource::LastMtpStreams => &self.seq.draft().values()[..hc_dim],
            };
            rms_norm_with_convention(
                &self.scratch.embed[..h],
                enorm_w,
                norm_conv,
                eps,
                &mut self.scratch.mtp_e_norm,
            )?;
            rms_norm_with_convention(
                src_streams,
                hnorm_w,
                norm_conv,
                eps,
                &mut self.scratch.mtp_h_norm,
            )?;
        }
        for s in 0..hc {
            let dst = &mut self.scratch.mtp_eh_concat[s * 2 * h..(s + 1) * 2 * h];
            dst[..h].copy_from_slice(&self.scratch.mtp_e_norm);
            dst[h..].copy_from_slice(&self.scratch.mtp_h_norm[s * h..(s + 1) * h]);
        }
        weights.project_mtp_eh_proj(
            &self.scratch.mtp_eh_concat,
            &mut self.scratch.streams[..hc_dim],
        )?;
        Ok(())
    }

    fn forward_mtp_draft<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        source: MtpHiddenSource,
        draft_token_id: u32,
        pos: u32,
    ) -> Result<&[f32], Qwen4RunnerError> {
        self.stage_digests.clear();
        let mtp_pos = self.validate_mtp_preconditions(source, draft_token_id, pos)?;
        self.projected_logit_cols = 0;
        let t_mtp = self.profile_enabled.then(Instant::now);
        let res = self.forward_mtp_draft_inner(weights, source, draft_token_id, mtp_pos);
        if let Some(t) = t_mtp {
            self.profile.mtp_ns = self
                .profile
                .mtp_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        }
        if res.is_err() {
            self.rollback_mtp_best_effort(weights, mtp_pos);
            self.seq.draft_mut().clear();
        }
        res?;
        self.seq.cache_mut().record_mtp_advance();
        let vocab = self.config.vocab_size();
        if self.stage_digests_enabled {
            self.stage_digests.push((
                StageId::MtpLogits,
                fork_fnv1a64_f32(&self.scratch.logits[..vocab]),
            ));
        }
        Ok(&self.scratch.logits[..vocab])
    }

    fn forward_mtp_draft_inner<W: Qwen4WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        source: MtpHiddenSource,
        draft_token_id: u32,
        mtp_pos: usize,
    ) -> Result<(), Qwen4RunnerError> {
        let h = self.dims.h;
        let hc = self.dims.hc;
        let hc_dim = self.dims.hc_dim;
        let mtp_layer = self.config.num_layers();

        self.prepare_mtp_input_streams(weights, source, draft_token_id)?;

        self.run_hc_mix(weights, mtp_layer, HcSublayer::Attention, 1)?;
        self.run_qsa_mixer(weights, mtp_layer, 1, mtp_pos, true)?;
        weights.hc_combine(
            &mut self.scratch.streams[..hc_dim],
            &self.scratch.hc_alpha[..hc],
            &self.scratch.sublayer_out[..h],
        )?;

        self.run_hc_mix(weights, mtp_layer, HcSublayer::Ffn, 1)?;
        self.run_moe_ffn(weights, mtp_layer, 1, true)?;
        weights.hc_combine(
            &mut self.scratch.streams[..hc_dim],
            &self.scratch.hc_alpha[..hc],
            &self.scratch.sublayer_out[..h],
        )?;
        let draft = self.seq.draft_mut();
        draft
            .values_mut()
            .copy_from_slice(&self.scratch.streams[..hc_dim]);
        draft.set_valid(mtp_pos);

        self.run_hc_collapse_columns(weights, 0, 1, HcCollapseTarget::MtpHead)?;
        let vocab = self.config.vocab_size();
        weights.project_lm_head(
            &self.scratch.final_hidden[..h],
            1,
            &mut self.scratch.logits[..vocab],
        )?;
        Ok(())
    }
}

/// Immutable copied state arrays of a [`Qwen4Checkpoint`], shared behind an [`Arc`](std::sync::Arc)
/// so rebinding a checkpoint onto another slot's cache clones the `Arc` rather than copying the
/// recurrent or PLE buffers.
#[derive(Debug)]
struct Qwen4CheckpointData {
    seq_len: usize,
    mtp_seq_len: Option<usize>,
    linear_states: Vec<GdnSavedState>,
    ple_state: Option<Box<PleState>>,
    last_trunk_hidden: Option<Box<[f32]>>,
}

/// [`ModelRunner::Checkpoint`] of a `Qwen4Runner` conversation at one exact sequence length.
///
/// Full-attention KV, the QSA indexer caches, and the MTP draft pair stay in the slot's
/// [`Qwen4Cache`] and are rewound to the checkpoint's positions on restore; the linear-attention
/// layers' non-rewindable `(conv_window, recurrent_state)` pairs and the PLE state are copied,
/// together with the cache identity, write-epoch stamps, and the optional trunk hidden column
/// of position `N - 1`. The cache identity and write-epoch stamps stay outside the `Arc`
/// because every rebinding gives them fresh values.
#[derive(Clone, Debug)]
pub struct Qwen4Checkpoint {
    data: std::sync::Arc<Qwen4CheckpointData>,
    cache_id: u64,
    trunk_stamp: (u64, u64),
    mtp_stamp: Option<(u64, u64)>,
}

impl ModelRunner for Qwen4Runner {
    type Cache = Qwen4Cache;
    type Weights = dyn Qwen4WeightProvider;
    type Error = Qwen4RunnerError;

    fn new_sequence(&self) -> Result<Box<SeqState<Self::Cache>>, Self::Error> {
        Self::allocate_sequence_with_allocator(
            &self.config,
            self.dims,
            self.max_seq_len,
            self.kv_precision,
            self.family,
            &*self.allocator,
        )
    }

    fn kv_bytes_per_cell(&self) -> usize {
        self.seq.cache().kv_bytes_per_cell()
    }

    fn committed_kv_bytes(&self) -> usize {
        self.seq.cache().committed_kv_bytes()
    }

    fn reserve_kv_cells(&mut self, target_cells: usize) -> Result<(), Self::Error> {
        self.seq.cache_mut().reserve_kv_cells(target_cells)
    }

    fn shrink_kv_cells(&mut self, keep_cells: usize) -> Result<(), Self::Error> {
        self.seq.cache_mut().shrink_kv_cells(keep_cells)
    }

    fn swap_sequence(&mut self, seq: &mut Box<SeqState<Self::Cache>>) -> Result<(), Self::Error> {
        if self.has_accel_state() {
            return Err(Qwen4RunnerError::SequenceNotSwappable(
                "accelerator-resident layers hold one conversation",
            ));
        }
        if seq.family() != self.family {
            return Err(Qwen4RunnerError::SequenceNotSwappable(
                "the state was allocated for a runner of another shape",
            ));
        }
        std::mem::swap(&mut self.seq, seq);
        self.projected_logit_cols = 0;
        self.accel_gdn_snap_seq = None;
        self.stage_digests.clear();
        Ok(())
    }

    fn allocate_trunk_snapshot(&self) -> Result<Box<Qwen4TrunkSnapshot>, Self::Error> {
        self.seq.cache().allocate_trunk_snapshot()
    }

    fn reset(&mut self, weights: &mut Self::Weights) -> Result<(), Self::Error> {
        self.stage_digests.clear();
        if let Err(err) = weights
            .reset_accel_gdn_layers()
            .and_then(|()| weights.reset_accel_qsa_layers())
        {
            self.seq.cache_mut().poisoned = true;
            self.projected_logit_cols = 0;
            self.accel_gdn_snap_seq = None;
            self.seq.trunk_mut().clear();
            self.seq.draft_mut().clear();
            return Err(err);
        }
        self.reset_host_state();
        Ok(())
    }

    fn trunk_position(&self) -> usize {
        self.seq.cache().seq_len()
    }

    fn trunk_hidden_col(&self, col: usize) -> Option<&[f32]> {
        if self.seq.cache().is_poisoned() {
            None
        } else {
            self.seq.trunk().col(col)
        }
    }

    fn forward_columns(
        &mut self,
        weights: &mut Self::Weights,
        tokens: &[u32],
    ) -> Result<&[f32], Self::Error> {
        let logits = self.forward_prefill_chunk_inner(weights, tokens, true)?;
        logits.ok_or(Qwen4RunnerError::CachePoisoned)
    }

    fn forward_prefill_chunk(
        &mut self,
        weights: &mut Self::Weights,
        tokens: &[u32],
        compute_last_logits: bool,
    ) -> Result<Option<&[f32]>, Self::Error> {
        self.forward_prefill_chunk_inner(weights, tokens, compute_last_logits)
    }

    fn project_logits(
        &mut self,
        weights: &mut Self::Weights,
        trunk_col: usize,
    ) -> Result<&[f32], Self::Error> {
        self.project_trunk_col_logits_inner(weights, trunk_col)
    }

    fn forward_decode_batch(
        &mut self,
        weights: &mut Self::Weights,
        other_seqs: &mut [Box<SeqState<Self::Cache>>],
        tokens: &[u32],
    ) -> Result<&[f32], Self::Error> {
        self.forward_decode_batch_inner(weights, other_seqs, tokens)
    }

    fn forward_verify_batch(
        &mut self,
        weights: &mut Self::Weights,
        tokens: &[u32],
        snap_col0: &mut Qwen4TrunkSnapshot,
    ) -> Result<(), Self::Error> {
        self.forward_verify_batch_inner(weights, tokens, snap_col0)
    }

    fn restore_trunk(
        &mut self,
        weights: &mut Self::Weights,
        snapshot: &Qwen4TrunkSnapshot,
    ) -> Result<(), Self::Error> {
        self.restore_trunk_with_weights_inner(weights, snapshot)
    }

    type Checkpoint = Qwen4Checkpoint;

    fn supports_checkpoints(&self, weights: &Self::Weights) -> bool {
        if weights.has_accel_state() || self.has_accel_state() {
            return false;
        }
        !(0..self.config.num_layers()).any(|layer| {
            weights.qsa_on_accel(layer, false) || (layer == 0 && weights.qsa_on_accel(0, true))
        })
    }

    fn capture_checkpoint(
        &self,
        weights: &Self::Weights,
        last_trunk_col: Option<usize>,
    ) -> Result<Self::Checkpoint, Self::Error> {
        let cache = self.seq.cache();
        if cache.is_poisoned() {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        if !self.supports_checkpoints(weights) {
            return Err(Qwen4RunnerError::CheckpointUnsupported);
        }
        let n = cache.seq_len();
        if n == 0 {
            return Err(Qwen4RunnerError::CheckpointEmpty);
        }
        let trunk_stamp = cache
            .trunk_stamp_at(n)
            .ok_or(Qwen4RunnerError::SnapshotCacheMismatch)?;
        let mtp_seq_len = cache.mtp_seq_len();
        let mtp_stamp = match mtp_seq_len {
            Some(m) => {
                if m > n {
                    return Err(Qwen4RunnerError::SnapshotCacheMismatch);
                }
                Some(
                    cache
                        .mtp_stamp_at(m)
                        .ok_or(Qwen4RunnerError::SnapshotCacheMismatch)?,
                )
            }
            None => None,
        };
        let mut linear_states = Vec::with_capacity(self.config.linear_attention_layer_count());
        for slot in &cache.layers {
            if let Qwen4LayerSlot::Linear(gdn) = slot {
                linear_states.push(GdnSavedState {
                    conv_window: gdn.conv_window().to_vec().into_boxed_slice(),
                    recurrent_state: gdn.recurrent_state().to_vec().into_boxed_slice(),
                });
            }
        }
        let ple_state = cache.ple_state.as_deref().map(|p| Box::new(p.clone()));
        let mut last_trunk_hidden = None;
        if let Some(col) = last_trunk_col
            && self.seq.trunk().start_pos().checked_add(col) == Some(n - 1)
            && let Some(hidden) = self.seq.trunk().col(col)
        {
            last_trunk_hidden = Some(hidden.to_vec().into_boxed_slice());
        }
        Ok(Qwen4Checkpoint {
            data: std::sync::Arc::new(Qwen4CheckpointData {
                seq_len: n,
                mtp_seq_len,
                linear_states,
                ple_state,
                last_trunk_hidden,
            }),
            cache_id: cache.cache_id(),
            trunk_stamp,
            mtp_stamp,
        })
    }

    fn restore_checkpoint(
        &mut self,
        weights: &mut Self::Weights,
        checkpoint: &Self::Checkpoint,
    ) -> Result<(), Self::Error> {
        self.stage_digests.clear();
        if !self.supports_checkpoints(weights) {
            return Err(Qwen4RunnerError::CheckpointUnsupported);
        }
        if self.seq.cache().cache_id != checkpoint.cache_id {
            return Err(Qwen4RunnerError::SnapshotCacheMismatch);
        }
        let hc_dim = self.dims.hc_dim;
        if let Some(saved) = &checkpoint.data.last_trunk_hidden
            && saved.len() != hc_dim
        {
            return Err(Qwen4RunnerError::Cache(CacheError::InvalidSnapshot));
        }
        self.seq.cache_mut().restore_checkpoint_state(
            checkpoint.data.seq_len,
            &checkpoint.data.linear_states,
            checkpoint.data.ple_state.as_deref(),
            checkpoint.data.mtp_seq_len,
            checkpoint.trunk_stamp,
            checkpoint.mtp_stamp,
        )?;
        self.projected_logit_cols = 0;
        self.accel_gdn_snap_seq = None;
        self.seq.draft_mut().clear();
        if let Some(saved) = &checkpoint.data.last_trunk_hidden {
            self.seq.trunk_mut().buffer_mut()[..hc_dim].copy_from_slice(saved);
            self.seq
                .trunk_mut()
                .set_valid(checkpoint.data.seq_len - 1, 1);
        } else {
            self.seq.trunk_mut().clear();
        }
        Ok(())
    }

    fn checkpoint_position(checkpoint: &Self::Checkpoint) -> usize {
        checkpoint.data.seq_len
    }

    fn checkpoint_allocated_bytes(checkpoint: &Self::Checkpoint) -> usize {
        let mut bytes = checkpoint
            .data
            .last_trunk_hidden
            .as_ref()
            .map_or(0, |h| core::mem::size_of_val(&**h));
        for saved in &checkpoint.data.linear_states {
            bytes = bytes
                .saturating_add(core::mem::size_of_val(&*saved.conv_window))
                .saturating_add(core::mem::size_of_val(&*saved.recurrent_state));
        }
        if let Some(ple) = &checkpoint.data.ple_state {
            bytes = bytes.saturating_add(ple.allocated_bytes());
        }
        bytes
    }

    fn state_serialized_bytes(
        &self,
        weights: &Self::Weights,
        last_trunk_col: Option<usize>,
    ) -> Result<usize, Self::Error> {
        let mut sink = state_io::CountingSink::new();
        self.write_state(weights, last_trunk_col, &mut sink)?;
        Ok(sink.count())
    }

    fn write_state(
        &self,
        weights: &Self::Weights,
        last_trunk_col: Option<usize>,
        dst: &mut dyn std::io::Write,
    ) -> Result<usize, Self::Error> {
        if !self.supports_checkpoints(weights) {
            return Err(Qwen4RunnerError::CheckpointUnsupported);
        }
        let cache = self.seq.cache();
        if cache.is_poisoned() {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        if cache.seq_len() == 0 {
            return Err(Qwen4RunnerError::CheckpointEmpty);
        }
        let mut w = HashingWriter::new(dst);
        self.write_config_stream(&mut w, state_io::STATE_MAGIC)?;
        self.write_state_body(&mut w, last_trunk_col)?;
        w.finish_trailer()?;
        Ok(w.total_bytes())
    }

    fn read_state(
        &mut self,
        weights: &mut Self::Weights,
        src: &mut dyn std::io::Read,
    ) -> Result<usize, Self::Error> {
        if !self.supports_checkpoints(weights) {
            return Err(Qwen4RunnerError::CheckpointUnsupported);
        }
        let mut r = HashingReader::new(src);
        let mut mutated = false;
        if let Err(err) = self.read_state_body(&mut r, &mut mutated) {
            if mutated {
                // No half-written state may survive: reset the bound conversation clean.
                let _ = self.reset(weights);
            }
            return Err(err);
        }
        Ok(self.seq.cache().seq_len())
    }

    fn rebind_checkpoint(
        &self,
        weights: &Self::Weights,
        checkpoint: &Self::Checkpoint,
    ) -> Result<Self::Checkpoint, Self::Error> {
        if !self.supports_checkpoints(weights) {
            return Err(Qwen4RunnerError::CheckpointUnsupported);
        }
        self.validate_checkpoint_payload(&checkpoint.data)?;
        let cache = self.seq.cache();
        if cache.is_poisoned() {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        let n = checkpoint.data.seq_len;
        if n == 0 || n > cache.seq_len() {
            return Err(Qwen4RunnerError::StateFormat(
                "checkpoint position is outside the bound conversation",
            ));
        }
        if checkpoint.data.mtp_seq_len.is_some() != cache.mtp_seq_len().is_some() {
            return Err(Qwen4RunnerError::StateFormat(
                "checkpoint MTP presence does not match the bound conversation",
            ));
        }
        if let Some(m) = checkpoint.data.mtp_seq_len
            && m > cache.mtp_seq_len().unwrap_or_default()
        {
            return Err(Qwen4RunnerError::StateFormat(
                "checkpoint MTP position is outside the bound conversation",
            ));
        }
        let trunk_stamp = cache
            .trunk_stamp_at(n)
            .ok_or(Qwen4RunnerError::StateFormat(
                "the bound conversation has no write epoch at the checkpoint position",
            ))?;
        let mtp_stamp = match checkpoint.data.mtp_seq_len {
            Some(m) => Some(cache.mtp_stamp_at(m).ok_or(Qwen4RunnerError::StateFormat(
                "the bound conversation has no MTP write epoch at the checkpoint position",
            ))?),
            None => None,
        };
        Ok(Qwen4Checkpoint {
            data: std::sync::Arc::clone(&checkpoint.data),
            cache_id: cache.cache_id(),
            trunk_stamp,
            mtp_stamp,
        })
    }

    fn checkpoint_serialized_bytes(
        &self,
        weights: &Self::Weights,
        checkpoint: &Self::Checkpoint,
    ) -> Result<usize, Self::Error> {
        let mut sink = state_io::CountingSink::new();
        self.write_checkpoint(weights, checkpoint, &mut sink)?;
        Ok(sink.count())
    }

    fn write_checkpoint(
        &self,
        weights: &Self::Weights,
        checkpoint: &Self::Checkpoint,
        dst: &mut dyn std::io::Write,
    ) -> Result<usize, Self::Error> {
        if !self.supports_checkpoints(weights) {
            return Err(Qwen4RunnerError::CheckpointUnsupported);
        }
        let mut w = HashingWriter::new(dst);
        self.write_config_stream(&mut w, state_io::CHECKPOINT_MAGIC)?;
        let data = &checkpoint.data;
        state_io::write_len_u64(&mut w, data.seq_len)?;
        match data.mtp_seq_len {
            Some(m) => {
                w.byte(1)?;
                state_io::write_len_u64(&mut w, m)?;
            }
            None => w.byte(0)?,
        }
        match &data.last_trunk_hidden {
            Some(hidden) => {
                w.byte(1)?;
                state_io::write_len_u32(&mut w, hidden.len())?;
                w.f32_slice(hidden)?;
            }
            None => w.byte(0)?,
        }
        for saved in &data.linear_states {
            state_io::write_len_u32(&mut w, saved.conv_window.len())?;
            w.f32_slice(&saved.conv_window)?;
            state_io::write_len_u32(&mut w, saved.recurrent_state.len())?;
            w.f32_slice(&saved.recurrent_state)?;
        }
        if let Some(ple) = &data.ple_state {
            state_io::write_len_u32(&mut w, ple.prev_tokens().len())?;
            for &t in ple.prev_tokens() {
                w.u32(t)?;
            }
            state_io::write_len_u32(&mut w, ple.conv_history().len())?;
            w.f32_slice(ple.conv_history())?;
        }
        w.finish_trailer()?;
        Ok(w.total_bytes())
    }

    fn read_checkpoint(
        &self,
        weights: &Self::Weights,
        src: &mut dyn std::io::Read,
    ) -> Result<Self::Checkpoint, Self::Error> {
        if !self.supports_checkpoints(weights) {
            return Err(Qwen4RunnerError::CheckpointUnsupported);
        }
        let mut r = HashingReader::new(src);
        self.validate_config_stream(&mut r, state_io::CHECKPOINT_MAGIC)?;
        let n = state_io::read_len_u64(&mut r)?;
        let mtp_seq_len = match r.byte()? {
            0 => None,
            1 => Some(state_io::read_len_u64(&mut r)?),
            _ => {
                return Err(Qwen4RunnerError::StateFormat(
                    "checkpoint MTP flag must be 0 or 1",
                ));
            }
        };
        let last_trunk_hidden = match r.byte()? {
            0 => None,
            1 => {
                let len = state_io::read_len_u32(&mut r)?;
                if len != self.dims.hc_dim {
                    return Err(Qwen4RunnerError::StateFormat(
                        "checkpoint hidden width does not match this runner",
                    ));
                }
                let mut hidden = vec![0.0_f32; len].into_boxed_slice();
                r.f32_slice_finite(&mut hidden)?;
                Some(hidden)
            }
            _ => {
                return Err(Qwen4RunnerError::StateFormat(
                    "checkpoint hidden flag must be 0 or 1",
                ));
            }
        };
        let mut linear_states = Vec::new();
        for &kind in self.config.layer_kinds() {
            let LayerKind::LinearAttention = kind else {
                continue;
            };
            let conv_len = state_io::read_len_u32(&mut r)?;
            if conv_len != self.gdn_conv_window_len() {
                return Err(Qwen4RunnerError::StateFormat(
                    "checkpoint conv-window length does not match this runner",
                ));
            }
            let mut conv_window = vec![0.0_f32; conv_len].into_boxed_slice();
            r.f32_slice_finite(&mut conv_window)?;
            let rec_len = state_io::read_len_u32(&mut r)?;
            if rec_len != self.gdn_recurrent_state_len() {
                return Err(Qwen4RunnerError::StateFormat(
                    "checkpoint recurrent-state length does not match this runner",
                ));
            }
            let mut recurrent_state = vec![0.0_f32; rec_len].into_boxed_slice();
            r.f32_slice_finite(&mut recurrent_state)?;
            linear_states.push(GdnSavedState {
                conv_window,
                recurrent_state,
            });
        }
        if linear_states.len() != self.config.linear_attention_layer_count() {
            return Err(Qwen4RunnerError::StateFormat(
                "checkpoint linear-attention layer count does not match this runner",
            ));
        }
        let ple_state = match self.config.ple() {
            None => None,
            Some(ple_spec) => {
                let mut ple = PleState::new_boxed(ple_spec, self.config.hc_dim())?;
                let prev_len = state_io::read_len_u32(&mut r)?;
                if prev_len != ple.prev_tokens().len() {
                    return Err(Qwen4RunnerError::StateFormat(
                        "checkpoint PLE token window does not match this runner",
                    ));
                }
                let mut prev_tokens = vec![0_u32; prev_len].into_boxed_slice();
                for out in &mut *prev_tokens {
                    *out = r.u32()?;
                }
                let hist_len = state_io::read_len_u32(&mut r)?;
                if hist_len != ple.conv_history().len() {
                    return Err(Qwen4RunnerError::StateFormat(
                        "checkpoint PLE conv history does not match this runner",
                    ));
                }
                let mut conv_history = vec![0.0_f32; hist_len].into_boxed_slice();
                r.f32_slice_finite(&mut conv_history)?;
                ple.restore_raw(&prev_tokens, &conv_history)?;
                Some(ple)
            }
        };
        r.finish_trailer()?;
        let data = Qwen4CheckpointData {
            seq_len: n,
            mtp_seq_len,
            linear_states,
            ple_state,
            last_trunk_hidden,
        };
        self.validate_checkpoint_payload(&data)?;
        let cache = self.seq.cache();
        if cache.is_poisoned() {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        if n == 0 || n > cache.seq_len() {
            return Err(Qwen4RunnerError::StateFormat(
                "checkpoint position is outside the bound conversation",
            ));
        }
        if mtp_seq_len.is_some() != cache.mtp_seq_len().is_some() {
            return Err(Qwen4RunnerError::StateFormat(
                "checkpoint MTP presence does not match the bound conversation",
            ));
        }
        if let Some(m) = mtp_seq_len
            && m > cache.mtp_seq_len().unwrap_or_default()
        {
            return Err(Qwen4RunnerError::StateFormat(
                "checkpoint MTP position is outside the bound conversation",
            ));
        }
        let trunk_stamp = cache
            .trunk_stamp_at(n)
            .ok_or(Qwen4RunnerError::StateFormat(
                "the bound conversation has no write epoch at the checkpoint position",
            ))?;
        let mtp_stamp = match mtp_seq_len {
            Some(m) => Some(cache.mtp_stamp_at(m).ok_or(Qwen4RunnerError::StateFormat(
                "the bound conversation has no MTP write epoch at the checkpoint position",
            ))?),
            None => None,
        };
        Ok(Qwen4Checkpoint {
            data: std::sync::Arc::new(data),
            cache_id: cache.cache_id(),
            trunk_stamp,
            mtp_stamp,
        })
    }
}

impl Qwen4Runner {
    /// Writes the stream's opening magic, version, architecture tag, and this runner's
    /// configuration geometry (a reader validates every field against its own config).
    fn write_config_stream(
        &self,
        w: &mut HashingWriter<'_>,
        magic: [u8; 4],
    ) -> std::io::Result<()> {
        w.bytes(&magic[..])?;
        w.u32(state_io::FORMAT_VERSION)?;
        w.u32(state_io::ARCH_QWEN4)?;
        let config = &self.config;
        state_io::write_len_u32(w, config.num_layers())?;
        for &kind in config.layer_kinds() {
            w.byte(state_io::layer_kind_tag(kind))?;
        }
        let attn = config.attention();
        state_io::write_len_u32(w, attn.num_key_value_heads())?;
        state_io::write_len_u32(w, attn.head_dim())?;
        let idx = config.indexer();
        state_io::write_len_u32(w, idx.num_heads())?;
        state_io::write_len_u32(w, idx.kv_heads())?;
        state_io::write_len_u32(w, idx.head_dim())?;
        state_io::write_len_u32(w, idx.compress_ratio())?;
        state_io::write_len_u32(w, idx.budget())?;
        let lin = config.linear_attention();
        state_io::write_len_u32(w, lin.conv_kernel_dim())?;
        state_io::write_len_u32(w, lin.num_key_heads())?;
        state_io::write_len_u32(w, lin.key_head_dim())?;
        state_io::write_len_u32(w, lin.num_value_heads())?;
        state_io::write_len_u32(w, lin.value_head_dim())?;
        state_io::write_len_u32(w, config.hc_dim())?;
        state_io::write_len_u32(w, config.hidden_size())?;
        state_io::write_len_u32(w, config.vocab_size())?;
        match config.ple() {
            Some(ple) => {
                w.byte(1)?;
                state_io::write_len_u32(w, ple.ngram_size())?;
                state_io::write_len_u32(w, ple.conv_kernel())?;
                w.u32(ple.eos_token_id())?;
            }
            None => w.byte(0)?,
        }
        w.byte(state_io::precision_tag(self.kv_precision))?;
        w.byte(u8::from(config.mtp().num_hidden_layers() == 1))?;
        Ok(())
    }

    /// Validates the stream header (magic, version, architecture, and every configuration
    /// field) against this runner's own configuration before any payload byte is read.
    fn validate_config_stream(
        &self,
        r: &mut HashingReader<'_>,
        expected_magic: [u8; 4],
    ) -> Result<(), Qwen4RunnerError> {
        let mut magic = [0_u8; 4];
        r.read_into(&mut magic)?;
        if magic != expected_magic {
            return Err(Qwen4RunnerError::StateFormat(
                "stream magic does not match the expected stream kind",
            ));
        }
        let version = r.u32()?;
        if version != state_io::FORMAT_VERSION {
            return Err(Qwen4RunnerError::StateFormat(
                "stream format version does not match this build",
            ));
        }
        let arch = r.u32()?;
        if arch != state_io::ARCH_QWEN4 {
            return Err(Qwen4RunnerError::StateFormat(
                "stream architecture does not match this runner",
            ));
        }
        let config = &self.config;
        let expect_len = |r: &mut HashingReader<'_>,
                          expected: usize,
                          what: &'static str|
         -> Result<(), Qwen4RunnerError> {
            let got = state_io::read_len_u32(r)?;
            if got != expected {
                return Err(Qwen4RunnerError::StateFormat(what));
            }
            Ok(())
        };
        expect_len(
            r,
            config.num_layers(),
            "stream layer count does not match this runner",
        )?;
        for &kind in config.layer_kinds() {
            let tag = r.byte()?;
            if state_io::layer_kind_from_tag(tag) != Some(kind) {
                return Err(Qwen4RunnerError::StateFormat(
                    "stream layer schedule does not match this runner",
                ));
            }
        }
        let attn = config.attention();
        expect_len(
            r,
            attn.num_key_value_heads(),
            "stream KV-head count does not match this runner",
        )?;
        expect_len(
            r,
            attn.head_dim(),
            "stream head dimension does not match this runner",
        )?;
        let idx = config.indexer();
        expect_len(
            r,
            idx.num_heads(),
            "stream indexer head count does not match this runner",
        )?;
        expect_len(
            r,
            idx.kv_heads(),
            "stream indexer KV-head count does not match this runner",
        )?;
        expect_len(
            r,
            idx.head_dim(),
            "stream indexer head dimension does not match this runner",
        )?;
        expect_len(
            r,
            idx.compress_ratio(),
            "stream indexer compression ratio does not match this runner",
        )?;
        expect_len(
            r,
            idx.budget(),
            "stream indexer budget does not match this runner",
        )?;
        let lin = config.linear_attention();
        expect_len(
            r,
            lin.conv_kernel_dim(),
            "stream conv kernel does not match this runner",
        )?;
        expect_len(
            r,
            lin.num_key_heads(),
            "stream linear key-head count does not match this runner",
        )?;
        expect_len(
            r,
            lin.key_head_dim(),
            "stream linear key-head dimension does not match this runner",
        )?;
        expect_len(
            r,
            lin.num_value_heads(),
            "stream linear value-head count does not match this runner",
        )?;
        expect_len(
            r,
            lin.value_head_dim(),
            "stream linear value-head dimension does not match this runner",
        )?;
        expect_len(
            r,
            config.hc_dim(),
            "stream hyper-connection width does not match this runner",
        )?;
        expect_len(
            r,
            config.hidden_size(),
            "stream hidden size does not match this runner",
        )?;
        expect_len(
            r,
            config.vocab_size(),
            "stream vocabulary size does not match this runner",
        )?;
        match config.ple() {
            Some(ple) => {
                if r.byte()? != 1 {
                    return Err(Qwen4RunnerError::StateFormat(
                        "stream lacks the PLE layer this runner carries",
                    ));
                }
                expect_len(
                    r,
                    ple.ngram_size(),
                    "stream PLE n-gram size does not match this runner",
                )?;
                expect_len(
                    r,
                    ple.conv_kernel(),
                    "stream PLE conv kernel does not match this runner",
                )?;
                if r.u32()? != ple.eos_token_id() {
                    return Err(Qwen4RunnerError::StateFormat(
                        "stream PLE EOS token does not match this runner",
                    ));
                }
            }
            None => {
                if r.byte()? != 0 {
                    return Err(Qwen4RunnerError::StateFormat(
                        "stream carries a PLE layer this runner lacks",
                    ));
                }
            }
        }
        let precision = r.byte()?;
        if state_io::precision_from_tag(precision) != Some(self.kv_precision) {
            return Err(Qwen4RunnerError::StateFormat(
                "stream KV precision does not match this runner",
            ));
        }
        let mtp = r.byte()?;
        let mtp_expected = u8::from(config.mtp().num_hidden_layers() == 1);
        if mtp != mtp_expected {
            return Err(Qwen4RunnerError::StateFormat(
                "stream MTP presence does not match this runner",
            ));
        }
        Ok(())
    }

    /// Writes the bound conversation's full state payload after the header.
    fn write_state_body(
        &self,
        w: &mut HashingWriter<'_>,
        last_trunk_col: Option<usize>,
    ) -> Result<(), Qwen4RunnerError> {
        let cache = self.seq.cache();
        let n = cache.seq_len();
        state_io::write_len_u64(w, n)?;
        match cache.mtp_seq_len() {
            Some(m) => {
                w.byte(1)?;
                state_io::write_len_u64(w, m)?;
            }
            None => w.byte(0)?,
        }
        let last_trunk_hidden = last_trunk_col
            .and_then(|col| {
                if self.seq.trunk().start_pos().checked_add(col) == Some(n - 1) {
                    self.seq.trunk().col(col)
                } else {
                    None
                }
            })
            .map(<[f32]>::to_vec);
        match &last_trunk_hidden {
            Some(hidden) => {
                w.byte(1)?;
                state_io::write_len_u32(w, hidden.len())?;
                w.f32_slice(hidden)?;
            }
            None => w.byte(0)?,
        }
        for slot in &cache.layers {
            match slot {
                Qwen4LayerSlot::Linear(gdn) => {
                    state_io::write_len_u32(w, gdn.conv_window().len())?;
                    w.f32_slice(gdn.conv_window())?;
                    state_io::write_len_u32(w, gdn.recurrent_state().len())?;
                    w.f32_slice(gdn.recurrent_state())?;
                }
                Qwen4LayerSlot::Full { kv, indexer } => {
                    kv.write_active(w)?;
                    Self::write_indexer_state(w, indexer)?;
                }
            }
        }
        if let Some(ple) = &cache.ple_state {
            state_io::write_len_u32(w, ple.prev_tokens().len())?;
            for &t in ple.prev_tokens() {
                w.u32(t)?;
            }
            state_io::write_len_u32(w, ple.conv_history().len())?;
            w.f32_slice(ple.conv_history())?;
        }
        if let Some(mtp_kv) = &cache.mtp_kv {
            mtp_kv.write_active(w)?;
        }
        if let Some(mtp_indexer) = &cache.mtp_indexer {
            Self::write_indexer_state(w, mtp_indexer)?;
        }
        Ok(())
    }

    /// Streams one QSA indexer cache's active state (raw keys, pooled block keys, and every
    /// started block's first position).
    fn write_indexer_state(
        w: &mut HashingWriter<'_>,
        indexer: &QsaIndexerCache,
    ) -> std::io::Result<()> {
        state_io::write_len_u32(w, indexer.raw_k_active().len())?;
        w.f32_slice(indexer.raw_k_active())?;
        state_io::write_len_u32(w, indexer.pooled_k_slice().len())?;
        w.f32_slice(indexer.pooled_k_slice())?;
        let positions = indexer.block_first_pos_active();
        state_io::write_len_u32(w, positions.len())?;
        for pos in positions {
            w.mrope(*pos)?;
        }
        Ok(())
    }

    /// Restores one QSA indexer cache's active state, validating every length against the
    /// target cache and `n` before any buffer is touched.
    fn read_indexer_state(
        r: &mut HashingReader<'_>,
        indexer: &mut QsaIndexerCache,
        n: usize,
    ) -> Result<(), Qwen4RunnerError> {
        let head_dim = indexer.spec().head_dim();
        let ratio = indexer.spec().compress_ratio();
        let raw_len = state_io::read_len_u32(r)?;
        let expected_raw = n
            .checked_mul(head_dim)
            .ok_or(Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?;
        if raw_len != expected_raw {
            return Err(Qwen4RunnerError::StateFormat(
                "stream indexer key length does not match this runner",
            ));
        }
        let mut raw_k = vec![0.0_f32; raw_len].into_boxed_slice();
        r.f32_slice_finite(&mut raw_k)?;
        let pooled_len = state_io::read_len_u32(r)?;
        let expected_pooled = (n / ratio)
            .checked_mul(head_dim)
            .ok_or(Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?;
        if pooled_len != expected_pooled {
            return Err(Qwen4RunnerError::StateFormat(
                "stream indexer pooled-key length does not match this runner",
            ));
        }
        let mut pooled_k = vec![0.0_f32; pooled_len].into_boxed_slice();
        r.f32_slice_finite(&mut pooled_k)?;
        let pos_len = state_io::read_len_u32(r)?;
        let expected_pos = n.div_ceil(ratio);
        if pos_len != expected_pos {
            return Err(Qwen4RunnerError::StateFormat(
                "stream indexer block-position length does not match this runner",
            ));
        }
        let mut positions = Vec::with_capacity(pos_len);
        for _ in 0..pos_len {
            positions.push(r.mrope()?);
        }
        indexer
            .restore_raw(n, &raw_k, &pooled_k, &positions)
            .map_err(Qwen4RunnerError::Qwen4)?;
        Ok(())
    }

    /// Reads and commits a full state payload into the bound conversation. Header and bounds
    /// checks run before `*mutated` flips true, leaving the bound conversation untouched on
    /// rejection; once payload writes start (`*mutated = true`), the trailer is verified
    /// before committing and any failure resets the bound conversation cleanly.
    fn read_state_body(
        &mut self,
        r: &mut HashingReader<'_>,
        mutated: &mut bool,
    ) -> Result<(), Qwen4RunnerError> {
        self.validate_config_stream(r, state_io::STATE_MAGIC)?;
        let n = state_io::read_len_u64(r)?;
        let cache = self.seq.cache();
        if n == 0 || n > cache.max_seq_len() {
            return Err(Qwen4RunnerError::StateFormat(
                "stream sequence length is outside this runner's context window",
            ));
        }
        let mtp_seq_len = match r.byte()? {
            0 => None,
            1 => {
                let m = state_io::read_len_u64(r)?;
                if m > n {
                    return Err(Qwen4RunnerError::StateFormat(
                        "stream MTP position exceeds the sequence length",
                    ));
                }
                Some(m)
            }
            _ => {
                return Err(Qwen4RunnerError::StateFormat(
                    "stream MTP flag must be 0 or 1",
                ));
            }
        };
        if mtp_seq_len.is_some() != cache.mtp_seq_len().is_some() {
            return Err(Qwen4RunnerError::StateFormat(
                "stream MTP presence does not match this runner",
            ));
        }
        let hc_dim = self.dims.hc_dim;
        let last_trunk_hidden = match r.byte()? {
            0 => None,
            1 => {
                let len = state_io::read_len_u32(r)?;
                if len != hc_dim {
                    return Err(Qwen4RunnerError::StateFormat(
                        "stream hidden width does not match this runner",
                    ));
                }
                let mut values = vec![0.0_f32; len].into_boxed_slice();
                r.f32_slice_finite(&mut values)?;
                Some(values)
            }
            _ => {
                return Err(Qwen4RunnerError::StateFormat(
                    "stream hidden flag must be 0 or 1",
                ));
            }
        };
        // Payload begins: every following failure resets the bound conversation.
        *mutated = true;
        self.seq.cache_mut().poisoned = true;
        for slot in &mut self.seq.cache_mut().layers {
            match slot {
                Qwen4LayerSlot::Linear(gdn) => {
                    let conv_len = state_io::read_len_u32(r)?;
                    if conv_len != gdn.conv_window().len() {
                        return Err(Qwen4RunnerError::StateFormat(
                            "stream conv-window length does not match this runner",
                        ));
                    }
                    let mut conv_window = vec![0.0_f32; conv_len].into_boxed_slice();
                    r.f32_slice_finite(&mut conv_window)?;
                    let rec_len = state_io::read_len_u32(r)?;
                    if rec_len != gdn.recurrent_state().len() {
                        return Err(Qwen4RunnerError::StateFormat(
                            "stream recurrent-state length does not match this runner",
                        ));
                    }
                    let mut recurrent_state = vec![0.0_f32; rec_len].into_boxed_slice();
                    r.f32_slice_finite(&mut recurrent_state)?;
                    gdn.restore_state(&conv_window, &recurrent_state)?;
                }
                Qwen4LayerSlot::Full { kv, indexer } => {
                    kv.read_active(r, n)?;
                    Self::read_indexer_state(r, indexer, n)?;
                }
            }
        }
        if let Some(ple) = &mut self.seq.cache_mut().ple_state {
            let prev_len = state_io::read_len_u32(r)?;
            if prev_len != ple.prev_tokens().len() {
                return Err(Qwen4RunnerError::StateFormat(
                    "stream PLE token window does not match this runner",
                ));
            }
            let mut prev_tokens = vec![0_u32; prev_len].into_boxed_slice();
            for out in &mut *prev_tokens {
                *out = r.u32()?;
            }
            let hist_len = state_io::read_len_u32(r)?;
            if hist_len != ple.conv_history().len() {
                return Err(Qwen4RunnerError::StateFormat(
                    "stream PLE conv history does not match this runner",
                ));
            }
            let mut conv_history = vec![0.0_f32; hist_len].into_boxed_slice();
            r.f32_slice_finite(&mut conv_history)?;
            ple.restore_raw(&prev_tokens, &conv_history)
                .map_err(Qwen4RunnerError::Qwen4)?;
        }
        if let Some(mtp_kv) = &mut self.seq.cache_mut().mtp_kv {
            mtp_kv.read_active(r, mtp_seq_len.unwrap_or_default())?;
        }
        if let Some(mtp_indexer) = &mut self.seq.cache_mut().mtp_indexer {
            Self::read_indexer_state(r, mtp_indexer, mtp_seq_len.unwrap_or_default())?;
        }
        r.finish_trailer().map_err(std::io::Error::from)?;
        // Commit: fresh write epochs, restored hidden column, healthy cache.
        self.seq.cache_mut().commit_restored_state(n, mtp_seq_len);
        self.stage_digests.clear();
        self.projected_logit_cols = 0;
        self.accel_gdn_snap_seq = None;
        self.seq.draft_mut().clear();
        if let Some(saved) = last_trunk_hidden {
            self.seq.trunk_mut().buffer_mut()[..hc_dim].copy_from_slice(&saved);
            self.seq.trunk_mut().set_valid(n - 1, 1);
        } else {
            self.seq.trunk_mut().clear();
        }
        Ok(())
    }

    /// Validates a checkpoint payload's geometry against this runner's own configuration.
    fn validate_checkpoint_payload(
        &self,
        data: &Qwen4CheckpointData,
    ) -> Result<(), Qwen4RunnerError> {
        if data.seq_len == 0 {
            return Err(Qwen4RunnerError::StateFormat(
                "checkpoint position must be at least one token",
            ));
        }
        if data
            .last_trunk_hidden
            .as_ref()
            .is_some_and(|saved| saved.len() != self.dims.hc_dim)
        {
            return Err(Qwen4RunnerError::StateFormat(
                "checkpoint hidden width does not match this runner",
            ));
        }
        if data.linear_states.len() != self.config.linear_attention_layer_count() {
            return Err(Qwen4RunnerError::StateFormat(
                "checkpoint linear-attention layer count does not match this runner",
            ));
        }
        for saved in &data.linear_states {
            if saved.conv_window.len() != self.gdn_conv_window_len()
                || saved.recurrent_state.len() != self.gdn_recurrent_state_len()
            {
                return Err(Qwen4RunnerError::StateFormat(
                    "checkpoint linear-attention geometry does not match this runner",
                ));
            }
        }
        if data.ple_state.is_some() != self.config.ple().is_some() {
            return Err(Qwen4RunnerError::StateFormat(
                "checkpoint PLE presence does not match this runner",
            ));
        }
        Ok(())
    }

    /// The conv-window length of one linear-attention layer (a checkpoint reader's geometry
    /// cross-check before its buffers are allocated).
    fn gdn_conv_window_len(&self) -> usize {
        let lin = self.config.linear_attention();
        let conv_dim = lin.num_key_heads() * lin.key_head_dim() * 2
            + lin.num_value_heads() * lin.value_head_dim();
        conv_dim * lin.conv_kernel_dim()
    }

    /// The recurrent-state length of one linear-attention layer.
    fn gdn_recurrent_state_len(&self) -> usize {
        let lin = self.config.linear_attention();
        lin.num_value_heads() * lin.key_head_dim() * lin.value_head_dim()
    }
}

impl DraftHead for Qwen4Runner {
    fn mtp_position(&self) -> Option<usize> {
        self.seq.cache().mtp_seq_len()
    }

    fn forward_mtp_draft_from_trunk_col(
        &mut self,
        weights: &mut Self::Weights,
        draft_token: u32,
        trunk_col: usize,
        pos: u32,
    ) -> Result<&[f32], Self::Error> {
        self.forward_mtp_draft(
            weights,
            MtpHiddenSource::TrunkCol(trunk_col),
            draft_token,
            pos,
        )
    }

    fn forward_mtp_draft_from_mtp_hidden(
        &mut self,
        weights: &mut Self::Weights,
        draft_token: u32,
        pos: u32,
    ) -> Result<&[f32], Self::Error> {
        self.forward_mtp_draft(weights, MtpHiddenSource::LastMtpStreams, draft_token, pos)
    }

    fn sync_mtp_kv_from_trunk_col(
        &mut self,
        weights: &mut Self::Weights,
        next_token: u32,
        trunk_col: usize,
        pos: u32,
    ) -> Result<(), Self::Error> {
        self.stage_digests.clear();
        self.sync_mtp_kv_checked(weights, trunk_col, next_token, pos)
    }

    fn rollback_mtp_to(
        &mut self,
        weights: &mut Self::Weights,
        new_seq_len: usize,
    ) -> Result<(), Self::Error> {
        self.rollback_mtp_with_weights_inner(weights, new_seq_len)
    }
}

impl StageDigest for Qwen4Runner {
    fn set_stage_digests_enabled(&mut self, enabled: bool) {
        self.stage_digests_enabled = enabled;
        if !enabled {
            self.stage_digests.clear();
        }
    }

    fn stage_digests_enabled(&self) -> bool {
        self.stage_digests_enabled
    }

    fn clear_stage_digests(&mut self) {
        self.stage_digests.clear();
    }

    fn stage_digests(&self) -> &[(StageId, u64)] {
        if self.stage_digests_enabled {
            &self.stage_digests
        } else {
            &[]
        }
    }
}

/// Errors returned by `Qwen4Runner` and `Qwen4Cache`.
#[derive(Debug)]
pub enum Qwen4RunnerError {
    InvalidBatchColumns {
        actual: usize,
        max: usize,
    },
    DecodeBatchSequenceMismatch {
        seqs: usize,
        tokens: usize,
    },
    InvalidTokenId {
        token_id: u32,
        vocab_size: usize,
    },
    LayerKindMismatch {
        layer: usize,
    },
    MissingPleState,
    MtpNotSupported,
    MtpHiddenUnavailable,
    MtpPositionMismatch {
        expected: usize,
        actual: usize,
    },
    CachePoisoned,
    SnapshotCacheMismatch,
    StaleSnapshot,
    /// A sequence checkpoint's position no longer carries the write epoch it was captured
    /// with (the cache was reset, or the position was overwritten and rewound since).
    CheckpointStale,
    /// A sequence checkpoint cannot be captured: the runner or the weights hold
    /// single-conversation state on an accelerator.
    CheckpointUnsupported,
    /// A sequence checkpoint needs a captured sequence length of at least one token.
    CheckpointEmpty,
    /// A streamed sequence state or checkpoint failed a header, framing, or geometry check
    /// against this runner's configuration.
    StateFormat(&'static str),
    InvalidRollback {
        target: usize,
        current: usize,
    },
    Backend(String),
    Cache(CacheError),
    Qwen4(Qwen4Error),
    Gdn(GdnError),
    Attention(AttentionError),
    Math(MathError),
    Rope(RopeError),
    /// A conversation cannot be swapped in: the reason says why.
    SequenceNotSwappable(&'static str),
}

impl From<StateIoError> for Qwen4RunnerError {
    fn from(err: StateIoError) -> Self {
        Self::Cache(CacheError::Stream(err.to_string()))
    }
}

impl From<std::io::Error> for Qwen4RunnerError {
    fn from(err: std::io::Error) -> Self {
        Self::Cache(CacheError::Stream(err.to_string()))
    }
}

impl From<CacheError> for Qwen4RunnerError {
    fn from(value: CacheError) -> Self {
        Self::Cache(value)
    }
}

impl From<Qwen4Error> for Qwen4RunnerError {
    fn from(value: Qwen4Error) -> Self {
        Self::Qwen4(value)
    }
}

impl From<GdnError> for Qwen4RunnerError {
    fn from(value: GdnError) -> Self {
        Self::Gdn(value)
    }
}

impl From<AttentionError> for Qwen4RunnerError {
    fn from(value: AttentionError) -> Self {
        Self::Attention(value)
    }
}

impl From<MathError> for Qwen4RunnerError {
    fn from(value: MathError) -> Self {
        Self::Math(value)
    }
}

impl From<RopeError> for Qwen4RunnerError {
    fn from(value: RopeError) -> Self {
        Self::Rope(value)
    }
}

impl fmt::Display for Qwen4RunnerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBatchColumns { actual, max } => {
                write!(f, "invalid Qwen4 batch column count {actual} (max {max})")
            }
            Self::DecodeBatchSequenceMismatch { seqs, tokens } => write!(
                f,
                "Qwen4 decode batch sequence count {seqs} does not match token count {tokens}"
            ),
            Self::InvalidTokenId {
                token_id,
                vocab_size,
            } => write!(
                f,
                "token ID {token_id} out of range for Qwen4 vocab size {vocab_size}"
            ),
            Self::LayerKindMismatch { layer } => {
                write!(f, "Qwen4 cache slot mismatch at layer {layer}")
            }
            Self::MissingPleState => write!(f, "PLE state missing for configured PLE layer"),
            Self::MtpNotSupported => write!(f, "MTP draft layer is not configured or supported"),
            Self::MtpHiddenUnavailable => {
                write!(
                    f,
                    "no immediately preceding MTP draft hidden state is available"
                )
            }
            Self::MtpPositionMismatch { expected, actual } => write!(
                f,
                "MTP trunk/draft position mismatch: expected next MTP cursor {expected}, got {actual}"
            ),
            Self::CachePoisoned => write!(
                f,
                "Qwen4 cache is poisoned after a mid-step error; call reset() or restore_trunk()"
            ),
            Self::SnapshotCacheMismatch => {
                write!(f, "snapshot does not belong to this Qwen4Cache")
            }
            Self::StaleSnapshot => {
                write!(
                    f,
                    "snapshot was invalidated by a subsequent reset() or rollback"
                )
            }
            Self::CheckpointStale => {
                write!(
                    f,
                    "sequence checkpoint no longer matches the cache's write epochs"
                )
            }
            Self::CheckpointUnsupported => write!(
                f,
                "sequence checkpoints are unavailable while accelerator-resident state holds one conversation"
            ),
            Self::CheckpointEmpty => {
                write!(
                    f,
                    "a sequence checkpoint needs a sequence length of at least 1"
                )
            }
            Self::StateFormat(what) => {
                write!(f, "streamed sequence state rejected: {what}")
            }
            Self::InvalidRollback { target, current } => {
                write!(f, "cannot roll back Qwen4Cache from {current} to {target}")
            }
            Self::Backend(msg) => write!(f, "Qwen4 weight backend error: {msg}"),
            Self::SequenceNotSwappable(msg) => write!(f, "cannot swap conversation: {msg}"),
            Self::Cache(err) => write!(f, "cache error: {err}"),
            Self::Qwen4(err) => write!(f, "Qwen4 math error: {err}"),
            Self::Gdn(err) => write!(f, "GDN error: {err}"),
            Self::Attention(err) => write!(f, "attention error: {err}"),
            Self::Math(err) => write!(f, "math error: {err}"),
            Self::Rope(err) => write!(f, "RoPE error: {err}"),
        }
    }
}

impl std::error::Error for Qwen4RunnerError {}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_core::config::{AttentionSpec, LinearAttentionSpec, MtpSpec, RopeSpec};
    use fwe_core::ops::{sigmoid, silu};
    use fwe_core::qwen4::{HyperConnectionSpec, MoeSpec, PleSpec, QsaIndexerSpec};

    /// Deterministic synthetic Qwen4 weight provider for exactness, rollback, and sparse tests.
    pub(super) struct SyntheticQwen4Weights {
        cfg: Qwen4Config,
        unit_hc_norm: Vec<f32>,
        unit_q_norm: Vec<f32>,
        unit_idx_norm: Vec<f32>,
        unit_ssm_norm: Vec<f32>,
        unit_enorm: Vec<f32>,
        ple_conv_w: Vec<f32>,
        gdn_conv_w: Vec<f32>,
        gdn_a: Vec<f32>,
        gdn_dt: Vec<f32>,
        fail_on_lm_head: bool,
        reverse_qsa_columns: bool,
        lm_head_calls: usize,
        pub(super) accel_state: bool,
        pub(super) accel_qsa: bool,
    }

    impl SyntheticQwen4Weights {
        pub(super) fn new(cfg: Qwen4Config) -> Self {
            let hc_dim = cfg.hc_dim();
            let lin = cfg.linear_attention();
            let conv_dim = 2 * lin.num_key_heads() * lin.key_head_dim()
                + lin.num_value_heads() * lin.value_head_dim();
            let ple_k = cfg.ple().map_or(4, |p| p.conv_kernel());
            Self {
                unit_hc_norm: vec![1.0; hc_dim],
                unit_q_norm: vec![1.0; cfg.attention().head_dim()],
                unit_idx_norm: vec![1.0; cfg.indexer().head_dim()],
                unit_ssm_norm: vec![1.0; lin.value_head_dim()],
                unit_enorm: vec![1.0; cfg.hidden_size()],
                ple_conv_w: (0..hc_dim * ple_k)
                    .map(|i| (((i % 7) as f32) - 3.0) * 0.05)
                    .collect(),
                gdn_conv_w: (0..conv_dim * lin.conv_kernel_dim())
                    .map(|i| (((i % 5) as f32) - 2.0) * 0.06)
                    .collect(),
                gdn_a: vec![-0.4; lin.num_value_heads()],
                gdn_dt: vec![0.1; lin.num_value_heads()],
                cfg,
                fail_on_lm_head: false,
                reverse_qsa_columns: false,
                lm_head_calls: 0,
                accel_state: false,
                accel_qsa: false,
            }
        }

        fn det_mat_vec(seed: usize, in_col: &[f32], out_col: &mut [f32]) {
            let scale = 1.0_f32 / (in_col.len() as f32).sqrt();
            for (r, dst) in out_col.iter_mut().enumerate() {
                let mut acc = 0.0_f32;
                for (c, &x) in in_col.iter().enumerate() {
                    let hash = ((seed * 131 + r * 37 + c * 17) % 19) as f32 - 9.0;
                    acc = (hash * 0.04 * scale).mul_add(x, acc);
                }
                *dst = acc;
            }
        }
    }

    impl Qwen4WeightProvider for SyntheticQwen4Weights {
        fn has_accel_state(&self) -> bool {
            self.accel_state
        }

        fn qsa_on_accel(&self, _layer: usize, _is_mtp: bool) -> bool {
            self.accel_qsa
        }

        fn try_host_qsa_indexer_scores(
            &mut self,
            spec: QsaIndexerSpec,
            pooled_k: &[f32],
            columns: &[QsaIndexerColumn<'_>],
            scores_stride: usize,
            scores_out: &mut [f32],
        ) -> Result<bool, Qwen4RunnerError> {
            if !self.reverse_qsa_columns {
                return Ok(false);
            }
            for (c, col) in columns.iter().enumerate().rev() {
                let dst = &mut scores_out[c * scores_stride..c * scores_stride + col.g_vis];
                fwe_core::qwen4::score_qsa_indexer_blocks_reference(
                    spec, pooled_k, col.g_vis, col.q_idx, dst,
                )?;
            }
            Ok(true)
        }

        fn try_host_sparse_gqa_columns(
            &mut self,
            spec: AttentionSpec,
            kv_cache: KvCacheView<'_>,
            columns: &[SparseGqaColumn<'_>],
            _head_scores_stride: usize,
            scores_scratch: &mut [f32],
            output: &mut [f32],
        ) -> Result<bool, Qwen4RunnerError> {
            if !self.reverse_qsa_columns {
                return Ok(false);
            }
            let q_dim = spec.num_attention_heads() * spec.head_dim();
            for (c, col) in columns.iter().enumerate().rev() {
                execute_sparse_gqa_columns_reference(
                    spec,
                    kv_cache,
                    core::slice::from_ref(col),
                    scores_scratch,
                    &mut output[c * q_dim..(c + 1) * q_dim],
                )?;
            }
            Ok(true)
        }

        fn embed_tokens(
            &mut self,
            token_ids: &[u32],
            out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            let h = self.cfg.hidden_size();
            for (col, &tid) in token_ids.iter().enumerate() {
                for d in 0..h {
                    let v = (((tid as usize * 29 + d * 13) % 23) as f32 - 11.0) * 0.08;
                    out[col * h + d] = v;
                }
            }
            Ok(())
        }

        fn ple_lookup_concat(
            &mut self,
            row_indices: &[u64],
            out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            let hd = self
                .cfg
                .ple()
                .ok_or(Qwen4RunnerError::MissingPleState)?
                .head_dim();
            for (hi, &row) in row_indices.iter().enumerate() {
                for d in 0..hd {
                    let v = ((((row as usize).wrapping_mul(19) + d * 7) % 17) as f32 - 8.0) * 0.05;
                    out[hi * hd + d] = v;
                }
            }
            Ok(())
        }

        fn hc_attn_norm_weight(&self, _layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            Ok(&self.unit_hc_norm)
        }

        fn project_hc_attn_down_inject(
            &mut self,
            layer: usize,
            normed_streams: &[f32],
            k: usize,
            down_out: &mut [f32],
            inject_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            let hc_dim = self.cfg.hc_dim();
            let lr = self.cfg.hyper_connection().low_rank();
            let hc = self.cfg.hyper_connection().count();
            for col in 0..k {
                let x = &normed_streams[col * hc_dim..(col + 1) * hc_dim];
                Self::det_mat_vec(layer * 100 + 1, x, &mut down_out[col * lr..(col + 1) * lr]);
                Self::det_mat_vec(
                    layer * 100 + 2,
                    x,
                    &mut inject_out[col * hc..(col + 1) * hc],
                );
            }
            Ok(())
        }

        fn project_hc_attn_up(
            &mut self,
            layer: usize,
            low_rank: &[f32],
            k: usize,
            up_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            let lr = self.cfg.hyper_connection().low_rank();
            let hc_dim = self.cfg.hc_dim();
            for col in 0..k {
                Self::det_mat_vec(
                    layer * 100 + 3,
                    &low_rank[col * lr..(col + 1) * lr],
                    &mut up_out[col * hc_dim..(col + 1) * hc_dim],
                );
            }
            Ok(())
        }

        fn hc_ffn_norm_weight(&self, _layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            Ok(&self.unit_hc_norm)
        }

        fn project_hc_ffn_down_inject(
            &mut self,
            layer: usize,
            normed_streams: &[f32],
            k: usize,
            down_out: &mut [f32],
            inject_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            let hc_dim = self.cfg.hc_dim();
            let lr = self.cfg.hyper_connection().low_rank();
            let hc = self.cfg.hyper_connection().count();
            for col in 0..k {
                let x = &normed_streams[col * hc_dim..(col + 1) * hc_dim];
                Self::det_mat_vec(layer * 100 + 4, x, &mut down_out[col * lr..(col + 1) * lr]);
                Self::det_mat_vec(
                    layer * 100 + 5,
                    x,
                    &mut inject_out[col * hc..(col + 1) * hc],
                );
            }
            Ok(())
        }

        fn project_hc_ffn_up(
            &mut self,
            layer: usize,
            low_rank: &[f32],
            k: usize,
            up_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            let lr = self.cfg.hyper_connection().low_rank();
            let hc_dim = self.cfg.hc_dim();
            for col in 0..k {
                Self::det_mat_vec(
                    layer * 100 + 6,
                    &low_rank[col * lr..(col + 1) * lr],
                    &mut up_out[col * hc_dim..(col + 1) * hc_dim],
                );
            }
            Ok(())
        }

        fn output_hc_norm_weight(&self) -> Result<&[f32], Qwen4RunnerError> {
            Ok(&self.unit_hc_norm)
        }

        fn project_output_hc_down(
            &mut self,
            normed_streams: &[f32],
            k: usize,
            down_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            let hc_dim = self.cfg.hc_dim();
            let lr = self.cfg.hyper_connection().low_rank();
            for col in 0..k {
                Self::det_mat_vec(
                    9001,
                    &normed_streams[col * hc_dim..(col + 1) * hc_dim],
                    &mut down_out[col * lr..(col + 1) * lr],
                );
            }
            Ok(())
        }

        fn project_output_hc_up(
            &mut self,
            low_rank: &[f32],
            k: usize,
            up_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            let lr = self.cfg.hyper_connection().low_rank();
            let hc_dim = self.cfg.hc_dim();
            for col in 0..k {
                Self::det_mat_vec(
                    9002,
                    &low_rank[col * lr..(col + 1) * lr],
                    &mut up_out[col * hc_dim..(col + 1) * hc_dim],
                );
            }
            Ok(())
        }

        fn project_ple_kv(
            &mut self,
            layer: usize,
            ple_emb: &[f32],
            k: usize,
            key_out: &mut [f32],
            value_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            let h = self.cfg.hidden_size();
            let hc_dim = self.cfg.hc_dim();
            for col in 0..k {
                let x = &ple_emb[col * h..(col + 1) * h];
                Self::det_mat_vec(
                    layer * 100 + 10,
                    x,
                    &mut key_out[col * hc_dim..(col + 1) * hc_dim],
                );
                Self::det_mat_vec(layer * 100 + 11, x, &mut value_out[col * h..(col + 1) * h]);
            }
            Ok(())
        }

        fn ple_norm_key_weight(&self, _layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            Ok(&self.unit_hc_norm)
        }
        fn ple_norm_query_weight(&self, _layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            Ok(&self.unit_hc_norm)
        }
        fn ple_norm_conv_weight(&self, _layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            Ok(&self.unit_hc_norm)
        }
        fn ple_conv1d_weight(&self, _layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            Ok(&self.ple_conv_w)
        }

        fn project_linear_qkv_gate(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            qkv_out: &mut [f32],
            z_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            let h = self.cfg.hidden_size();
            let lin = self.cfg.linear_attention();
            let conv_dim = 2 * lin.num_key_heads() * lin.key_head_dim()
                + lin.num_value_heads() * lin.value_head_dim();
            let val_dim = lin.num_value_heads() * lin.value_head_dim();
            for col in 0..k {
                let xc = &x[col * h..(col + 1) * h];
                Self::det_mat_vec(
                    layer * 100 + 20,
                    xc,
                    &mut qkv_out[col * conv_dim..(col + 1) * conv_dim],
                );
                Self::det_mat_vec(
                    layer * 100 + 21,
                    xc,
                    &mut z_out[col * val_dim..(col + 1) * val_dim],
                );
            }
            Ok(())
        }

        fn project_linear_beta_alpha(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            beta_out: &mut [f32],
            alpha_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            let h = self.cfg.hidden_size();
            let nv = self.cfg.linear_attention().num_value_heads();
            for col in 0..k {
                let xc = &x[col * h..(col + 1) * h];
                Self::det_mat_vec(
                    layer * 100 + 22,
                    xc,
                    &mut beta_out[col * nv..(col + 1) * nv],
                );
                Self::det_mat_vec(
                    layer * 100 + 23,
                    xc,
                    &mut alpha_out[col * nv..(col + 1) * nv],
                );
            }
            Ok(())
        }

        fn linear_conv1d_weight(&self, _layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            Ok(&self.gdn_conv_w)
        }
        fn linear_a_param(&self, _layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            Ok(&self.gdn_a)
        }
        fn linear_dt_bias(&self, _layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            Ok(&self.gdn_dt)
        }
        fn linear_norm_weight(&self, _layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            Ok(&self.unit_ssm_norm)
        }

        fn project_linear_out(
            &mut self,
            layer: usize,
            y: &[f32],
            k: usize,
            out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            let h = self.cfg.hidden_size();
            let lin = self.cfg.linear_attention();
            let val_dim = lin.num_value_heads() * lin.value_head_dim();
            for col in 0..k {
                Self::det_mat_vec(
                    layer * 100 + 24,
                    &y[col * val_dim..(col + 1) * val_dim],
                    &mut out[col * h..(col + 1) * h],
                );
            }
            Ok(())
        }

        fn project_qsa_qkv(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            q_gate_out: &mut [f32],
            k_out: &mut [f32],
            v_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            let h = self.cfg.hidden_size();
            let attn = self.cfg.attention();
            let q_dim = attn.num_attention_heads() * attn.head_dim();
            let kv_dim = attn.num_key_value_heads() * attn.head_dim();
            for col in 0..k {
                let xc = &x[col * h..(col + 1) * h];
                Self::det_mat_vec(
                    layer * 100 + 30,
                    xc,
                    &mut q_gate_out[col * q_dim * 2..(col + 1) * q_dim * 2],
                );
                Self::det_mat_vec(
                    layer * 100 + 31,
                    xc,
                    &mut k_out[col * kv_dim..(col + 1) * kv_dim],
                );
                Self::det_mat_vec(
                    layer * 100 + 32,
                    xc,
                    &mut v_out[col * kv_dim..(col + 1) * kv_dim],
                );
            }
            Ok(())
        }

        fn qsa_q_norm_weight(&self, _layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            Ok(&self.unit_q_norm)
        }
        fn qsa_k_norm_weight(&self, _layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            Ok(&self.unit_q_norm)
        }

        fn project_indexer_qk(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            idx_q_out: &mut [f32],
            idx_k_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            let h = self.cfg.hidden_size();
            let idx = self.cfg.indexer();
            let qd = idx.num_heads() * idx.head_dim();
            let kd = idx.head_dim();
            for col in 0..k {
                let xc = &x[col * h..(col + 1) * h];
                Self::det_mat_vec(
                    layer * 100 + 33,
                    xc,
                    &mut idx_q_out[col * qd..(col + 1) * qd],
                );
                Self::det_mat_vec(
                    layer * 100 + 34,
                    xc,
                    &mut idx_k_out[col * kd..(col + 1) * kd],
                );
            }
            Ok(())
        }

        fn indexer_q_norm_weight(&self, _layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            Ok(&self.unit_idx_norm)
        }
        fn indexer_k_norm_weight(&self, _layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            Ok(&self.unit_idx_norm)
        }

        fn project_qsa_out(
            &mut self,
            layer: usize,
            attn_out: &[f32],
            k: usize,
            out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            let h = self.cfg.hidden_size();
            let q_dim =
                self.cfg.attention().num_attention_heads() * self.cfg.attention().head_dim();
            for col in 0..k {
                Self::det_mat_vec(
                    layer * 100 + 35,
                    &attn_out[col * q_dim..(col + 1) * q_dim],
                    &mut out[col * h..(col + 1) * h],
                );
            }
            Ok(())
        }

        fn project_moe_router(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            router_logits_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            let h = self.cfg.hidden_size();
            let n_exp = self.cfg.moe().num_experts();
            for col in 0..k {
                Self::det_mat_vec(
                    layer * 100 + 40,
                    &x[col * h..(col + 1) * h],
                    &mut router_logits_out[col * n_exp..(col + 1) * n_exp],
                );
            }
            Ok(())
        }

        /// Evaluates active routed MoE experts for one column `x_col` (`h`) into `out_col` (`h`).
        ///
        /// Precondition: `expert_indices.len() == expert_weights.len() <= config.moe().experts_per_tok()`.
        fn execute_moe_routed_experts(
            &mut self,
            layer: usize,
            x_col: &[f32],
            expert_indices: &[usize],
            expert_weights: &[f32],
            out_col: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            let ff = self.cfg.moe().expert_intermediate_size();
            let mut gate = vec![0.0_f32; ff];
            let mut up = vec![0.0_f32; ff];
            let mut down = vec![0.0_f32; out_col.len()];
            out_col.fill(0.0);
            for (&exp, &w) in expert_indices.iter().zip(expert_weights.iter()) {
                Self::det_mat_vec(layer * 1000 + exp * 3 + 1, x_col, &mut gate);
                Self::det_mat_vec(layer * 1000 + exp * 3 + 2, x_col, &mut up);
                for (g, &u) in gate.iter_mut().zip(up.iter()) {
                    *g = silu(*g) * u;
                }
                Self::det_mat_vec(layer * 1000 + exp * 3 + 3, &gate, &mut down);
                for (dst, &d) in out_col.iter_mut().zip(down.iter()) {
                    *dst += w * d;
                }
            }
            Ok(())
        }

        fn add_moe_shared_expert(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            in_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            let h = self.cfg.hidden_size();
            let ff = self.cfg.moe().shared_expert_intermediate_size();
            let mut g_scalar = [0.0_f32; 1];
            let mut gate = vec![0.0_f32; ff];
            let mut up = vec![0.0_f32; ff];
            let mut down = vec![0.0_f32; h];
            for col in 0..k {
                let xc = &x[col * h..(col + 1) * h];
                Self::det_mat_vec(layer * 100 + 50, xc, &mut g_scalar);
                let s = sigmoid(g_scalar[0]);
                Self::det_mat_vec(layer * 100 + 51, xc, &mut gate);
                Self::det_mat_vec(layer * 100 + 52, xc, &mut up);
                for (g, &u) in gate.iter_mut().zip(up.iter()) {
                    *g = silu(*g) * u;
                }
                Self::det_mat_vec(layer * 100 + 53, &gate, &mut down);
                for (dst, &d) in in_out[col * h..(col + 1) * h].iter_mut().zip(down.iter()) {
                    *dst += s * d;
                }
            }
            Ok(())
        }

        fn project_lm_head(
            &mut self,
            hidden: &[f32],
            k: usize,
            logits_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            if self.fail_on_lm_head {
                return Err(Qwen4RunnerError::Backend("injected failure".to_owned()));
            }
            self.lm_head_calls += 1;
            let h = self.cfg.hidden_size();
            let vocab = self.cfg.vocab_size();
            for col in 0..k {
                Self::det_mat_vec(
                    9999,
                    &hidden[col * h..(col + 1) * h],
                    &mut logits_out[col * vocab..(col + 1) * vocab],
                );
            }
            Ok(())
        }

        fn mtp_enorm_weight(&self) -> Result<&[f32], Qwen4RunnerError> {
            Ok(&self.unit_enorm)
        }
        fn mtp_hnorm_weight(&self) -> Result<&[f32], Qwen4RunnerError> {
            Ok(&self.unit_hc_norm)
        }
        fn project_mtp_eh_proj(
            &mut self,
            eh_concat_streams: &[f32],
            streams_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            let h = self.cfg.hidden_size();
            let hc = self.cfg.hyper_connection().count();
            for s in 0..hc {
                Self::det_mat_vec(
                    8001,
                    &eh_concat_streams[s * 2 * h..(s + 1) * 2 * h],
                    &mut streams_out[s * h..(s + 1) * h],
                );
            }
            Ok(())
        }
        fn mtp_hc_head_norm_weight(&self) -> Result<&[f32], Qwen4RunnerError> {
            Ok(&self.unit_hc_norm)
        }
        fn project_mtp_hc_head_down(
            &mut self,
            normed_streams: &[f32],
            down_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            Self::det_mat_vec(8002, normed_streams, down_out);
            Ok(())
        }
        fn project_mtp_hc_head_up(
            &mut self,
            low_rank: &[f32],
            up_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            Self::det_mat_vec(8003, low_rank, up_out);
            Ok(())
        }
    }

    pub(super) fn tiny_qwen4_config() -> Result<Qwen4Config, Qwen4Error> {
        let ple = PleSpec::new(
            1,
            4,
            16,
            64,
            3,
            2,
            4,
            4,
            2,
            3,
            vec![3, 5, 7],
            vec![0, 7, 16, 27],
            vec![7, 9, 11, 13],
        )?;
        Qwen4Config::new(
            16,
            64,
            64,
            1e-6,
            false,
            2,
            vec![
                LayerKind::LinearAttention,
                LayerKind::LinearAttention,
                LayerKind::LinearAttention,
                LayerKind::FullAttention,
            ],
            HyperConnectionSpec::new(4, 8)?,
            AttentionSpec::new(4, 2, 16, true)?,
            QsaIndexerSpec::new(2, 1, 16, 4, 8)?,
            LinearAttentionSpec::new(4, 2, 8, 4, 8)?,
            MoeSpec::new(8, 2, 16, 16)?,
            RopeSpec::new(10_000_000.0, 8, 16, true, [2, 1, 1])?,
            Some(ple),
            MtpSpec::new(1, false),
        )
    }

    #[test]
    fn elastic_backing_matches_eager_bit_for_bit_across_the_sequence_lifecycle()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_qwen4_config()?;
        let mut eager_w = SyntheticQwen4Weights::new(cfg.clone());
        let mut elastic_w = SyntheticQwen4Weights::new(cfg.clone());
        let mut eager = Qwen4Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
        let mut elastic = Qwen4Runner::new_boxed_with_allocator(
            cfg,
            64,
            KvPrecision::F32,
            std::sync::Arc::new(fwe_core::elastic::ElasticHeapAllocator),
        )?;
        assert_eq!(elastic.committed_kv_bytes(), 0);
        assert!(elastic.kv_bytes_per_cell() > 0);

        let tokens = [5_u32, 9, 2, 11, 14, 7, 3, 19, 21];
        let mut eager_logits = Vec::new();
        let mut elastic_logits = Vec::new();
        for (i, &tok) in tokens.iter().enumerate() {
            let e = eager.forward_columns(&mut eager_w, &[tok])?.to_vec();
            let l = elastic.forward_columns(&mut elastic_w, &[tok])?.to_vec();
            if i % 3 == 2 {
                eager_logits.extend_from_slice(&e);
                elastic_logits.extend_from_slice(&l);
            }
        }
        assert_eq!(eager_logits, elastic_logits);
        assert!(elastic.committed_kv_bytes() > 0);

        // Reserve past the sequence (`64` is a multiple of `compress_ratio == 4`, so exact
        // committed bytes on `ElasticHeapAllocator` must equal `64 * kv_bytes_per_cell()`,
        // including `mtp_kv` and `mtp_indexer`), then shrink with `keep_cells = 0` below
        // `tokens.len()` to verify the live-cursor clamp across trunk and MTP buffers.
        elastic.reserve_kv_cells(64)?;
        let reserved = elastic.committed_kv_bytes();
        assert_eq!(
            reserved,
            64 * elastic.kv_bytes_per_cell(),
            "committed_kv_bytes must include trunk and MTP KV + indexer buffers exactly"
        );
        elastic.shrink_kv_cells(0)?;
        assert!(elastic.committed_kv_bytes() > 0);
        assert!(elastic.committed_kv_bytes() < reserved);

        // Decode continues bit-identically after the reserve/shrink cycle.
        let mut eager_tail = Vec::new();
        let mut elastic_tail = Vec::new();
        for &tok in &[8_u32, 13, 4] {
            eager_tail.extend_from_slice(eager.forward_columns(&mut eager_w, &[tok])?);
            elastic_tail.extend_from_slice(elastic.forward_columns(&mut elastic_w, &[tok])?);
        }
        assert_eq!(eager_tail, elastic_tail);

        elastic.reset(&mut elastic_w)?;
        elastic.shrink_kv_cells(0)?;
        assert_eq!(elastic.committed_kv_bytes(), 0);
        Ok(())
    }

    #[test]
    fn full_qwen4_35b_a3b_runner_allocates_safely_on_heap_in_debug_mode()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = Qwen4Config::qwen4_35b_a3b()?;
        let runner = Qwen4Runner::new_boxed(cfg, 64, KvPrecision::Q8_0)?;
        assert_eq!(runner.cache().seq_len(), 0);
        assert_eq!(runner.cache().max_seq_len(), 64);
        Ok(())
    }

    #[test]
    fn default_moe_batch_rejects_short_expert_slices_instead_of_panicking()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_qwen4_config()?;
        let h = cfg.hidden_size();
        let mut weights = SyntheticQwen4Weights::new(cfg);
        let (k, top_k) = (2, 2);
        let x = vec![0.5_f32; k * h];
        let mut out = vec![0.0_f32; k * h];
        let short_indices = [0usize; 3];
        let weights_ok = [0.5_f32; 4];
        assert!(
            weights
                .execute_moe_routed_experts_batch(
                    0,
                    &x,
                    k,
                    top_k,
                    &short_indices,
                    &weights_ok,
                    &mut out
                )
                .is_err()
        );
        let indices_ok = [0usize; 4];
        let short_weights = [0.5_f32; 3];
        assert!(
            weights
                .execute_moe_routed_experts_batch(
                    0,
                    &x,
                    k,
                    top_k,
                    &indices_ok,
                    &short_weights,
                    &mut out
                )
                .is_err()
        );
        assert!(
            weights
                .execute_moe_routed_experts_batch(
                    0,
                    &x,
                    k,
                    top_k,
                    &indices_ok,
                    &weights_ok,
                    &mut out
                )
                .is_ok()
        );
        Ok(())
    }

    #[test]
    fn host_qsa_columns_match_sequential_in_any_column_order()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_qwen4_config()?;
        let mut weights = SyntheticQwen4Weights::new(cfg.clone());
        let mut r_seq = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let mut r_batch = Qwen4Runner::new_boxed(cfg, 32, KvPrecision::F32)?;

        // 21 tokens: the K=7 chunks cross the sparse budget mid-chunk, so columns of one chunk
        // see different pooled-block counts and switch from dense to sparse selection.
        let tokens = [
            5u32, 9, 2, 11, 14, 7, 3, 19, 21, 8, 13, 4, 6, 15, 1, 17, 10, 12, 16, 18, 20,
        ];
        let mut seq_logits = Vec::new();
        for (i, &tok) in tokens.iter().enumerate() {
            let logits = r_seq.forward_columns(&mut weights, &[tok])?;
            if i % 7 == 6 {
                seq_logits.extend_from_slice(logits);
            }
        }
        weights.reverse_qsa_columns = true;
        let mut batch_logits = Vec::new();
        for chunk in tokens.chunks(7) {
            batch_logits.extend_from_slice(r_batch.forward_columns(&mut weights, chunk)?);
        }
        assert_eq!(seq_logits.len(), batch_logits.len());
        for (i, (&a, &b)) in seq_logits.iter().zip(batch_logits.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "logit {i}: sequential={a} batched={b}"
            );
        }
        Ok(())
    }

    /// One conversation driven a step at a time: prompt tokens one by one, then greedy decode
    /// with an MTP draft from the trunk and a chained draft from the draft hidden state.
    struct Conversation {
        prompt: Vec<u32>,
        fed: usize,
        next: u32,
        decoded: usize,
        /// A draft from the trunk ran and its chained draft has not.
        chain_pending: bool,
        /// Bits of every trunk and draft logit the conversation produced, in order.
        bits: Vec<u32>,
    }

    impl Conversation {
        fn new(prompt: &[u32]) -> Self {
            Self {
                prompt: prompt.to_vec(),
                fed: 0,
                next: prompt[0],
                decoded: 0,
                chain_pending: false,
                bits: Vec::new(),
            }
        }

        const DECODE_STEPS: usize = 6;

        fn done(&self) -> bool {
            self.decoded == Self::DECODE_STEPS && !self.chain_pending
        }

        /// Runs one trunk token. In decode, also drafts from the trunk column; the chained draft
        /// waits for [`Self::chain_draft`] so another conversation can run in between.
        fn step(
            &mut self,
            runner: &mut Qwen4Runner,
            weights: &mut SyntheticQwen4Weights,
        ) -> Result<(), Box<dyn std::error::Error>> {
            let pos = u32::try_from(runner.trunk_position())?;
            let logits = runner.forward_columns(weights, &[self.next])?;
            self.bits.extend(logits.iter().map(|v| v.to_bits()));
            let greedy = crate::model::argmax_token(logits)?;
            self.fed += 1;
            if self.fed < self.prompt.len() {
                self.next = self.prompt[self.fed];
                runner.sync_mtp_kv_from_trunk_col(weights, self.next, 0, pos)?;
                return Ok(());
            }
            self.next = greedy;
            self.decoded += 1;
            let draft = runner.forward_mtp_draft_from_trunk_col(weights, self.next, 0, pos)?;
            self.bits.extend(draft.iter().map(|v| v.to_bits()));
            self.chain_pending = true;
            Ok(())
        }

        fn chain_draft(
            &mut self,
            runner: &mut Qwen4Runner,
            weights: &mut SyntheticQwen4Weights,
        ) -> Result<(), Box<dyn std::error::Error>> {
            if !self.chain_pending {
                return Ok(());
            }
            self.chain_pending = false;
            let verified = runner.mtp_position().ok_or("MTP disabled")?;
            let pos = u32::try_from(verified)?;
            let chained = runner.forward_mtp_draft_from_mtp_hidden(weights, 23, pos)?;
            self.bits.extend(chained.iter().map(|v| v.to_bits()));
            runner.rollback_mtp_to(weights, verified)?;
            Ok(())
        }
    }

    #[test]
    fn interleaved_conversations_match_their_solo_runs() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_qwen4_config()?;
        let mut weights = SyntheticQwen4Weights::new(cfg.clone());
        let prompts: [&[u32]; 2] = [&[5, 9, 2, 11, 14, 7, 3, 19, 21], &[8, 13, 4, 6]];

        let mut solo = Vec::new();
        for prompt in prompts {
            let mut runner = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
            let mut conv = Conversation::new(prompt);
            while !conv.done() {
                conv.step(&mut runner, &mut weights)?;
                conv.chain_draft(&mut runner, &mut weights)?;
            }
            solo.push(conv.bits);
        }

        // Conversation 0 starts bound; conversation 1 waits parked. Every half step swaps, so
        // each conversation's trunk columns and draft hidden state must survive the other's run.
        let mut runner = Qwen4Runner::new_boxed(cfg, 32, KvPrecision::F32)?;
        let mut parked = runner.new_sequence()?;
        let mut convs = [Conversation::new(prompts[0]), Conversation::new(prompts[1])];
        let mut bound = 0usize;
        while !convs.iter().all(Conversation::done) {
            for half in 0..2 {
                for (i, conv) in convs.iter_mut().enumerate() {
                    if conv.done() {
                        continue;
                    }
                    if bound != i {
                        runner.swap_sequence(&mut parked)?;
                        bound = i;
                    }
                    if half == 0 {
                        conv.step(&mut runner, &mut weights)?;
                    } else {
                        conv.chain_draft(&mut runner, &mut weights)?;
                    }
                }
            }
        }
        for (i, (conv, solo_bits)) in convs.iter().zip(solo.iter()).enumerate() {
            assert_eq!(conv.bits.len(), solo_bits.len(), "conversation {i} length");
            assert!(
                conv.bits == *solo_bits,
                "conversation {i}: interleaved logits differ from the solo run"
            );
        }
        Ok(())
    }

    #[test]
    fn swap_refuses_a_conversation_of_another_runner() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_qwen4_config()?;
        let mut a = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let b = Qwen4Runner::new_boxed(cfg, 32, KvPrecision::F32)?;
        let mut foreign = b.new_sequence()?;
        assert!(a.swap_sequence(&mut foreign).is_err());
        let mut own = a.new_sequence()?;
        a.swap_sequence(&mut own)?;
        Ok(())
    }

    #[test]
    fn qwen4_batched_k3_matches_sequential_k1_rollback_sparse_topk_and_mtp()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_qwen4_config()?;
        let mut weights = SyntheticQwen4Weights::new(cfg.clone());
        let mut r_seq = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let mut r_batch = Qwen4Runner::new_boxed(cfg, 32, KvPrecision::F32)?;

        // Feed 14 tokens sequentially (crossing QSA sparse budget = 8 -> 3 complete blocks > 2!)
        // and in K=3 + K=2 chunks, verifying bit-for-bit identical logits across PLE, GDN, QSA, MoE!
        let tokens = [5u32, 9, 2, 11, 14, 7, 3, 19, 21, 8, 13, 4, 6, 15];
        let mut seq_logits = Vec::new();
        for &tok in &tokens {
            seq_logits = r_seq.forward_columns(&mut weights, &[tok])?.to_vec();
        }
        let mut batch_logits = Vec::new();
        for (chunk_idx, chunk) in tokens.chunks(3).enumerate() {
            let chunk_start = chunk_idx * 3;
            batch_logits = r_batch.forward_columns(&mut weights, chunk)?.to_vec();
            // Keep MTP KV+Indexer strictly synchronized across chunked prefill for all
            // positions whose next prompt token is already known (`0..tokens.len() - 1`).
            for col in 0..chunk.len() {
                let abs_pos = chunk_start + col;
                if abs_pos + 1 < tokens.len() {
                    r_batch.sync_mtp_kv_from_trunk_col(
                        &mut weights,
                        tokens[abs_pos + 1],
                        col,
                        u32::try_from(abs_pos)?,
                    )?;
                }
            }
        }
        assert_eq!(r_seq.cache().seq_len(), tokens.len());
        assert_eq!(r_batch.cache().seq_len(), tokens.len());
        assert_eq!(r_batch.mtp_position(), Some(tokens.len() - 1));
        for (i, (&a, &b)) in seq_logits.iter().zip(batch_logits.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "Qwen4 K=3 vs K=1 logit mismatch at {i}: seq={a} batch={b}"
            );
        }

        // Unsynced / out-of-order MTP trunk_col must fail with MtpPositionMismatch without mutating cache.
        assert!(matches!(
            r_seq.forward_mtp_draft_from_trunk_col(&mut weights, 22, 0, 13),
            Err(Qwen4RunnerError::MtpPositionMismatch {
                expected: 0,
                actual: 13
            })
        ));
        assert_eq!(r_seq.mtp_position(), Some(0));
        // Out-of-order column on synced runner (abs_pos 12 when mtp_seq_len == 13) also rejected.
        assert!(matches!(
            r_batch.sync_mtp_kv_from_trunk_col(&mut weights, 22, 0, 12),
            Err(Qwen4RunnerError::MtpPositionMismatch {
                expected: 13,
                actual: 12
            })
        ));
        // Mismatched caller `pos` when `trunk_col` is aligned is also rejected.
        assert!(matches!(
            r_batch.sync_mtp_kv_from_trunk_col(&mut weights, 22, 1, 99),
            Err(Qwen4RunnerError::MtpPositionMismatch {
                expected: 13,
                actual: 99
            })
        ));
        assert_eq!(r_batch.mtp_position(), Some(13));

        // Pre-allocate reusable snapshot (uncaptured until `capture_trunk_snapshot_with_weights`),
        // then capture at trunk=14, mtp=13 (pre-draft).
        let mut snap = r_batch.allocate_trunk_snapshot()?;
        assert!(matches!(
            r_batch.restore_trunk(&mut weights, &snap),
            Err(Qwen4RunnerError::StaleSnapshot)
        ));
        r_batch.capture_trunk_snapshot_with_weights(&mut weights, &mut snap)?;
        assert_eq!(snap.seq_len(), tokens.len());
        assert_eq!(snap.mtp_seq_len(), Some(tokens.len() - 1));

        // Run chained 2-step MTP drafts (pos 13 from trunk col 1, pos 14 from MTP hidden).
        let mtp1 = r_batch
            .forward_mtp_draft_from_trunk_col(&mut weights, 22, 1, 13)?
            .to_vec();
        let mtp2 = r_batch
            .forward_mtp_draft_from_mtp_hidden(&mut weights, 23, 14)?
            .to_vec();
        assert!(mtp1.iter().all(|v| v.is_finite()));
        assert!(mtp2.iter().all(|v| v.is_finite()));
        assert_eq!(r_batch.mtp_position(), Some(tokens.len() + 1));

        // Verify rollback_mtp_to(13) discards both draft entries and invalidates abandoned
        // MTP-branch snapshots.
        let mut mtp_branch_snap = r_batch.allocate_trunk_snapshot()?;
        r_batch.capture_trunk_snapshot_with_weights(&mut weights, &mut mtp_branch_snap)?;
        r_batch.rollback_mtp_to(&mut weights, tokens.len() - 1)?;
        assert_eq!(r_batch.mtp_position(), Some(tokens.len() - 1));
        assert!(matches!(
            r_batch.forward_mtp_draft_from_mtp_hidden(&mut weights, 23, 13),
            Err(Qwen4RunnerError::MtpHiddenUnavailable)
        ));
        assert!(matches!(
            r_batch.restore_trunk(&mut weights, &mtp_branch_snap),
            Err(Qwen4RunnerError::StaleSnapshot)
        ));
        // Re-capture pre-draft snapshot on the new generation, overwrite the trunk columns
        // with speculative trunk tokens, then restore_trunk(&snap) and verify MTP resumes
        // immediately from the restored column 13 hidden state bit-identically!
        r_batch.capture_trunk_snapshot_with_weights(&mut weights, &mut snap)?;
        let _ = r_batch.forward_columns(&mut weights, &[22, 30])?;
        r_batch.restore_trunk(&mut weights, &snap)?;
        assert_eq!(r_batch.cache().seq_len(), tokens.len());
        assert_eq!(r_batch.mtp_position(), Some(tokens.len() - 1));
        let mtp1_replay = r_batch
            .forward_mtp_draft_from_trunk_col(&mut weights, 22, 0, 13)?
            .to_vec();
        let mtp2_replay = r_batch
            .forward_mtp_draft_from_mtp_hidden(&mut weights, 23, 14)?
            .to_vec();
        for (i, (&a, &b)) in mtp1.iter().zip(mtp1_replay.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "MTP1 rollback replay mismatch at {i}"
            );
        }
        for (i, (&a, &b)) in mtp2.iter().zip(mtp2_replay.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "MTP2 rollback replay mismatch at {i}"
            );
        }

        // Now capture an accepted-draft snapshot at trunk=14, mtp=14 (after pos 13 draft),
        // run chained speculative pos 14 + trunk verify batch [22, 30, 31], then restore!
        r_batch.rollback_mtp_to(&mut weights, tokens.len())?;
        r_batch.capture_trunk_snapshot_with_weights(&mut weights, &mut snap)?;
        assert_eq!(snap.mtp_seq_len(), Some(tokens.len()));
        let after_spec = r_batch
            .forward_columns(&mut weights, &[22, 30, 31])?
            .to_vec();
        let mut branch1_snap = r_batch.allocate_trunk_snapshot()?;
        r_batch.capture_trunk_snapshot_with_weights(&mut weights, &mut branch1_snap)?;
        assert_eq!(r_batch.cache().seq_len(), tokens.len() + 3);
        // Run an extra speculative MTP draft at pos 14 (from trunk col 0 of [22, 30, 31])
        // to prove restore_trunk also rolls back MTP KV+Indexer from 15 -> 14 and replays identically.
        let mtp_at_14 = r_batch
            .forward_mtp_draft_from_trunk_col(&mut weights, 30, 0, 14)?
            .to_vec();
        assert_eq!(r_batch.mtp_position(), Some(tokens.len() + 1));

        // Restore to `snap`: must roll back BOTH trunk (17 -> 14) and MTP (15 -> 14),
        // AND invalidate `branch1_snap` as StaleSnapshot so divergent branches never corrupt cache!
        r_batch.restore_trunk(&mut weights, &snap)?;
        assert_eq!(r_batch.cache().seq_len(), tokens.len());
        assert_eq!(r_batch.mtp_position(), Some(tokens.len()));

        let replayed = r_batch
            .forward_columns(&mut weights, &[22, 30, 31])?
            .to_vec();
        for (i, (&a, &b)) in after_spec.iter().zip(replayed.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "Qwen4 snapshot rollback replay mismatch at {i}: {a} vs {b}"
            );
        }
        // Replay MTP draft at pos 14 after restore_trunk: must be bit-identical (proves discarded
        // draft entry at pos 14 was NOT retained in MTP KV/Indexer!).
        let mtp_at_14_replay = r_batch
            .forward_mtp_draft_from_trunk_col(&mut weights, 30, 0, 14)?
            .to_vec();
        for (i, (&a, &b)) in mtp_at_14.iter().zip(mtp_at_14_replay.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "Qwen4 restore_trunk MTP draft replay mismatch at {i}: {a} vs {b}"
            );
        }
        // Divergent-branch snapshot must be rejected even though seq_len matches!
        assert!(matches!(
            r_batch.restore_trunk(&mut weights, &branch1_snap),
            Err(Qwen4RunnerError::StaleSnapshot)
        ));

        // Verify sync_mtp_kv_from_trunk_col writes bit-identical MTP KV+Indexer state to
        // forward_mtp_draft_from_trunk_col by comparing two runners starting from identical prefix.
        let mut r_sync_fast =
            Qwen4Runner::new_boxed(r_batch.config().clone(), 32, KvPrecision::F32)?;
        let mut r_sync_full =
            Qwen4Runner::new_boxed(r_batch.config().clone(), 32, KvPrecision::F32)?;
        r_sync_fast.forward_columns(&mut weights, &tokens[..4])?;
        r_sync_full.forward_columns(&mut weights, &tokens[..4])?;
        for col in 0..3 {
            let pos = u32::try_from(col)?;
            r_sync_fast.sync_mtp_kv_from_trunk_col(&mut weights, tokens[col + 1], col, pos)?;
            let _ = r_sync_full.forward_mtp_draft_from_trunk_col(
                &mut weights,
                tokens[col + 1],
                col,
                pos,
            )?;
        }
        let fast_logits = r_sync_fast
            .forward_mtp_draft_from_trunk_col(&mut weights, 22, 3, 3)?
            .to_vec();
        let full_logits = r_sync_full
            .forward_mtp_draft_from_trunk_col(&mut weights, 22, 3, 3)?
            .to_vec();
        for (i, (&a, &b)) in fast_logits.iter().zip(full_logits.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "sync_mtp_kv_from_trunk_col diverged from forward_mtp_draft_from_trunk_col at {i}"
            );
        }

        // Re-capture into the pre-allocated snapshot and verify mid-step error poisoning & recovery.
        r_batch.capture_trunk_snapshot_with_weights(&mut weights, &mut snap)?;
        weights.fail_on_lm_head = true;
        assert!(matches!(
            r_batch.forward_columns(&mut weights, &[40]),
            Err(Qwen4RunnerError::Backend(_))
        ));
        assert!(r_batch.cache().is_poisoned());
        // Pre-allocating a snapshot buffer while poisoned must leave it uncaptured/stale.
        let uncaptured_snap = r_batch.allocate_trunk_snapshot()?;
        assert!(matches!(
            r_batch.restore_trunk(&mut weights, &uncaptured_snap),
            Err(Qwen4RunnerError::StaleSnapshot)
        ));
        weights.fail_on_lm_head = false;
        assert!(matches!(
            r_batch.forward_columns(&mut weights, &[40]),
            Err(Qwen4RunnerError::CachePoisoned)
        ));
        r_batch.restore_trunk(&mut weights, &snap)?;
        assert!(!r_batch.cache().is_poisoned());
        let ok_after = r_batch.forward_columns(&mut weights, &[40])?;
        assert!(ok_after.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[derive(Clone, Copy, Debug)]
    enum MockAccelMode {
        Fused,
        Step,
    }

    struct MockAccelQwen4Weights {
        inner: SyntheticQwen4Weights,
        mode: MockAccelMode,
        enabled: bool,
        fail_gdn: bool,
        fail_restore: bool,
        fail_reset: bool,
        gdn_states: Vec<Option<Box<GdnLayerState>>>,
        gdn_snaps: Vec<Option<(Vec<f32>, Vec<f32>)>>,
    }

    impl MockAccelQwen4Weights {
        fn new(cfg: Qwen4Config, mode: MockAccelMode) -> Result<Self, Qwen4RunnerError> {
            let mut gdn_states = Vec::with_capacity(cfg.num_layers());
            let mut gdn_snaps = Vec::with_capacity(cfg.num_layers());
            for &kind in cfg.layer_kinds() {
                if kind == LayerKind::LinearAttention {
                    let s = GdnLayerState::new_boxed(cfg.linear_attention())?;
                    gdn_snaps.push(Some((
                        vec![0.0_f32; s.conv_window().len()],
                        vec![0.0_f32; s.recurrent_state().len()],
                    )));
                    gdn_states.push(Some(s));
                } else {
                    gdn_states.push(None);
                    gdn_snaps.push(None);
                }
            }
            Ok(Self {
                inner: SyntheticQwen4Weights::new(cfg),
                mode,
                enabled: true,
                fail_gdn: false,
                fail_restore: false,
                fail_reset: false,
                gdn_states,
                gdn_snaps,
            })
        }
    }

    impl Qwen4WeightProvider for MockAccelQwen4Weights {
        fn qsa_on_accel(&self, _layer: usize, _is_mtp: bool) -> bool {
            false
        }

        fn embed_tokens(
            &mut self,
            token_ids: &[u32],
            out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.embed_tokens(token_ids, out)
        }
        fn hc_attn_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.hc_attn_norm_weight(layer)
        }
        fn project_hc_attn_down_inject(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            d: &mut [f32],
            i: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_hc_attn_down_inject(layer, x, k, d, i)
        }
        fn project_hc_attn_up(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            u: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_hc_attn_up(layer, x, k, u)
        }
        fn hc_ffn_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.hc_ffn_norm_weight(layer)
        }
        fn project_hc_ffn_down_inject(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            d: &mut [f32],
            i: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_hc_ffn_down_inject(layer, x, k, d, i)
        }
        fn project_hc_ffn_up(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            u: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_hc_ffn_up(layer, x, k, u)
        }
        fn output_hc_norm_weight(&self) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.output_hc_norm_weight()
        }
        fn project_output_hc_down(
            &mut self,
            x: &[f32],
            k: usize,
            d: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_output_hc_down(x, k, d)
        }
        fn project_output_hc_up(
            &mut self,
            x: &[f32],
            k: usize,
            u: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_output_hc_up(x, k, u)
        }
        fn ple_lookup_concat(
            &mut self,
            row_indices: &[u64],
            out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.ple_lookup_concat(row_indices, out)
        }
        fn project_ple_kv(
            &mut self,
            layer: usize,
            e: &[f32],
            k: usize,
            ko: &mut [f32],
            vo: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_ple_kv(layer, e, k, ko, vo)
        }
        fn ple_norm_key_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.ple_norm_key_weight(layer)
        }
        fn ple_norm_query_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.ple_norm_query_weight(layer)
        }
        fn ple_norm_conv_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.ple_norm_conv_weight(layer)
        }
        fn ple_conv1d_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.ple_conv1d_weight(layer)
        }
        fn project_linear_qkv_gate(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            q: &mut [f32],
            z: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_linear_qkv_gate(layer, x, k, q, z)
        }
        fn project_linear_beta_alpha(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            b: &mut [f32],
            a: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_linear_beta_alpha(layer, x, k, b, a)
        }
        fn linear_conv1d_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.linear_conv1d_weight(layer)
        }
        fn linear_a_param(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.linear_a_param(layer)
        }
        fn linear_dt_bias(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.linear_dt_bias(layer)
        }
        fn linear_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.linear_norm_weight(layer)
        }
        fn project_linear_out(
            &mut self,
            layer: usize,
            y: &[f32],
            k: usize,
            out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_linear_out(layer, y, k, out)
        }
        fn project_qsa_qkv(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            qg: &mut [f32],
            ko: &mut [f32],
            vo: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_qsa_qkv(layer, x, k, qg, ko, vo)
        }
        fn qsa_q_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.qsa_q_norm_weight(layer)
        }
        fn qsa_k_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.qsa_k_norm_weight(layer)
        }
        fn project_indexer_qk(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            iq: &mut [f32],
            ik: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_indexer_qk(layer, x, k, iq, ik)
        }
        fn indexer_q_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.indexer_q_norm_weight(layer)
        }
        fn indexer_k_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.indexer_k_norm_weight(layer)
        }
        fn project_qsa_out(
            &mut self,
            layer: usize,
            a: &[f32],
            k: usize,
            o: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_qsa_out(layer, a, k, o)
        }
        fn project_moe_router(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            r: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_moe_router(layer, x, k, r)
        }
        fn execute_moe_routed_experts(
            &mut self,
            layer: usize,
            x: &[f32],
            idx: &[usize],
            w: &[f32],
            o: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.execute_moe_routed_experts(layer, x, idx, w, o)
        }
        fn add_moe_shared_expert(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            io: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.add_moe_shared_expert(layer, x, k, io)
        }
        fn project_lm_head(
            &mut self,
            h: &[f32],
            k: usize,
            l: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_lm_head(h, k, l)
        }

        fn has_accel_state(&self) -> bool {
            self.enabled
        }

        fn try_accel_gdn_mixer(
            &mut self,
            layer: usize,
            k: usize,
            x: &[f32],
            decay_conv: GdnDecayConvention,
            head_map: GdnHeadMapping,
            eps: f32,
            snap_col: Option<usize>,
            out: &mut [f32],
        ) -> Result<bool, Qwen4RunnerError> {
            if !self.enabled || !matches!(self.mode, MockAccelMode::Fused) {
                return Ok(false);
            }
            if self.fail_gdn {
                return Err(Qwen4RunnerError::Backend(
                    "injected fused GDN error".to_owned(),
                ));
            }
            let lin = self.inner.cfg.linear_attention();
            let conv_dim = 2 * lin.num_key_heads() * lin.key_head_dim()
                + lin.num_value_heads() * lin.value_head_dim();
            let val_dim = lin.num_value_heads() * lin.value_head_dim();
            let nv = lin.num_value_heads();
            let mut qkv = vec![0.0_f32; k * conv_dim];
            let mut z = vec![0.0_f32; k * val_dim];
            let mut beta = vec![0.0_f32; k * nv];
            let mut alpha = vec![0.0_f32; k * nv];
            self.inner
                .project_linear_qkv_gate(layer, x, k, &mut qkv, &mut z)?;
            self.inner
                .project_linear_beta_alpha(layer, x, k, &mut beta, &mut alpha)?;
            let mut conv_out = vec![0.0_f32; conv_dim];
            let mut gdn_out = vec![0.0_f32; k * val_dim];
            let gdn = self.gdn_states[layer]
                .as_mut()
                .ok_or(Qwen4RunnerError::LayerKindMismatch { layer })?;
            for c in 0..k {
                gdn.causal_conv1d_step_silu(
                    &qkv[c * conv_dim..(c + 1) * conv_dim],
                    &self.inner.gdn_conv_w,
                    &mut conv_out,
                )?;
                gdn.recurrent_step_with_gate_act(
                    &conv_out,
                    &z[c * val_dim..(c + 1) * val_dim],
                    &alpha[c * nv..(c + 1) * nv],
                    &beta[c * nv..(c + 1) * nv],
                    &self.inner.gdn_a,
                    &self.inner.gdn_dt,
                    decay_conv,
                    head_map,
                    GdnOutputGateAct::Sigmoid,
                    &self.inner.unit_ssm_norm,
                    eps,
                    &mut gdn_out[c * val_dim..(c + 1) * val_dim],
                )?;
                if snap_col == Some(c)
                    && let Some((sc, sr)) = self.gdn_snaps[layer].as_mut()
                {
                    sc.copy_from_slice(gdn.conv_window());
                    sr.copy_from_slice(gdn.recurrent_state());
                }
            }
            self.inner.project_linear_out(layer, &gdn_out, k, out)?;
            Ok(true)
        }

        fn capture_accel_gdn_layer_snapshot(
            &mut self,
            layer: usize,
        ) -> Result<(), Qwen4RunnerError> {
            if let (Some(gdn), Some((sc, sr))) = (
                self.gdn_states[layer].as_ref(),
                self.gdn_snaps[layer].as_mut(),
            ) {
                sc.copy_from_slice(gdn.conv_window());
                sr.copy_from_slice(gdn.recurrent_state());
            }
            Ok(())
        }

        fn try_accel_gdn_step(
            &mut self,
            layer: usize,
            mixed_qkv_in: &[f32],
            z: &[f32],
            alpha: &[f32],
            beta: &[f32],
            decay_conv: GdnDecayConvention,
            head_map: GdnHeadMapping,
            eps: f32,
            out: &mut [f32],
        ) -> Result<bool, Qwen4RunnerError> {
            if !self.enabled || !matches!(self.mode, MockAccelMode::Step) {
                return Ok(false);
            }
            if self.fail_gdn {
                return Err(Qwen4RunnerError::Backend(
                    "injected step GDN error".to_owned(),
                ));
            }
            let gdn = self.gdn_states[layer]
                .as_mut()
                .ok_or(Qwen4RunnerError::LayerKindMismatch { layer })?;
            let mut conv_out = vec![0.0_f32; mixed_qkv_in.len()];
            gdn.causal_conv1d_step_silu(mixed_qkv_in, &self.inner.gdn_conv_w, &mut conv_out)?;
            gdn.recurrent_step_with_gate_act(
                &conv_out,
                z,
                alpha,
                beta,
                &self.inner.gdn_a,
                &self.inner.gdn_dt,
                decay_conv,
                head_map,
                GdnOutputGateAct::Sigmoid,
                &self.inner.unit_ssm_norm,
                eps,
                out,
            )?;
            Ok(true)
        }

        fn capture_accel_gdn_snapshots(&mut self) -> Result<(), Qwen4RunnerError> {
            for (st, sn) in self.gdn_states.iter().zip(self.gdn_snaps.iter_mut()) {
                if let (Some(gdn), Some((sc, sr))) = (st.as_ref(), sn.as_mut()) {
                    sc.copy_from_slice(gdn.conv_window());
                    sr.copy_from_slice(gdn.recurrent_state());
                }
            }
            Ok(())
        }

        fn restore_accel_gdn_snapshots(&mut self) -> Result<(), Qwen4RunnerError> {
            if self.fail_restore {
                return Err(Qwen4RunnerError::Backend(
                    "injected restore_accel_gdn_snapshots error".to_owned(),
                ));
            }
            for (st, sn) in self.gdn_states.iter_mut().zip(self.gdn_snaps.iter()) {
                if let (Some(gdn), Some((sc, sr))) = (st.as_mut(), sn.as_ref()) {
                    gdn.restore_state(sc, sr)?;
                }
            }
            Ok(())
        }

        fn reset_accel_gdn_layers(&mut self) -> Result<(), Qwen4RunnerError> {
            if self.fail_reset {
                return Err(Qwen4RunnerError::Backend(
                    "injected reset_accel_gdn_layers error".to_owned(),
                ));
            }
            for gdn in self.gdn_states.iter_mut().flatten() {
                gdn.reset();
            }
            Ok(())
        }
    }

    #[test]
    fn qwen4_accel_gdn_hooks_match_host_and_guard_snapshots()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_qwen4_config()?;
        let prompt = [5u32, 11, 17, 23, 29, 31];
        for mode in [MockAccelMode::Fused, MockAccelMode::Step] {
            let mut host_w = SyntheticQwen4Weights::new(cfg.clone());
            let mut accel_w = MockAccelQwen4Weights::new(cfg.clone(), mode)?;
            let mut r_host = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
            let mut r_accel = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
            r_accel.set_profile_enabled(true);

            let host_l1 = r_host.forward_columns(&mut host_w, &prompt[..3])?.to_vec();
            let accel_l1 = r_accel
                .forward_columns(&mut accel_w, &prompt[..3])?
                .to_vec();
            for (i, (&a, &b)) in host_l1.iter().zip(accel_l1.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "initial accel mismatch at {i}");
            }
            assert!(r_accel.profile().trunk_calls == 1 && r_accel.profile().trunk_tokens == 3);

            let mut snap1 = r_accel.allocate_trunk_snapshot()?;
            let mut snap2 = r_accel.allocate_trunk_snapshot()?;

            // Cross-runner snapshot must return SnapshotCacheMismatch even while accel is active.
            let other_snap = r_host.allocate_trunk_snapshot()?;
            assert!(matches!(
                r_accel.restore_trunk(&mut accel_w, &other_snap),
                Err(Qwen4RunnerError::SnapshotCacheMismatch)
            ));

            // Capture snap1, advance speculative branch, restore snap1, diverge, verify parity.
            let mut host_snap = r_host.allocate_trunk_snapshot()?;
            r_host.capture_trunk_snapshot_with_weights(&mut host_w, &mut host_snap)?;
            r_accel.capture_trunk_snapshot_with_weights(&mut accel_w, &mut snap1)?;

            let _ = r_host.forward_columns(&mut host_w, &[40, 41])?;
            let _ = r_accel.forward_columns(&mut accel_w, &[40, 41])?;
            // Capturing snap2 overwrites single GPU D2D snapshot slot -> snap1 becomes stale.
            r_accel.capture_trunk_snapshot_with_weights(&mut accel_w, &mut snap2)?;
            assert!(matches!(
                r_accel.restore_trunk(&mut accel_w, &snap1),
                Err(Qwen4RunnerError::StaleSnapshot)
            ));

            // Re-run clean rollback check from snap2 vs host.
            r_host.capture_trunk_snapshot_with_weights(&mut host_w, &mut host_snap)?;
            let _ = r_host.forward_columns(&mut host_w, &[50, 51])?;
            let _ = r_accel.forward_columns(&mut accel_w, &[50, 51])?;
            r_host.restore_trunk(&mut host_w, &host_snap)?;
            r_accel.restore_trunk(&mut accel_w, &snap2)?;
            // Second restore of the same snapshot must be rejected (cleared accel_gdn_snap_seq).
            assert!(matches!(
                r_accel.restore_trunk(&mut accel_w, &snap2),
                Err(Qwen4RunnerError::StaleSnapshot)
            ));
            let host_l2 = r_host.forward_columns(&mut host_w, &prompt[3..])?.to_vec();
            let accel_l2 = r_accel
                .forward_columns(&mut accel_w, &prompt[3..])?
                .to_vec();
            for (i, (&a, &b)) in host_l2.iter().zip(accel_l2.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "post-rollback mismatch at {i}");
            }

            // Mid-sequence fallback from accel to host must be rejected.
            accel_w.enabled = false;
            assert!(r_accel.forward_columns(&mut accel_w, &[7]).is_err());

            // Reset clears both host & accel states and matches a fresh sequence.
            accel_w.enabled = true;
            r_host.reset(&mut host_w)?;
            r_accel.reset(&mut accel_w)?;
            let host_fresh = r_host.forward_columns(&mut host_w, &prompt[..3])?.to_vec();
            let accel_fresh = r_accel
                .forward_columns(&mut accel_w, &prompt[..3])?
                .to_vec();
            for (i, (&a, &b)) in host_fresh.iter().zip(accel_fresh.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "post-reset mismatch at {i}");
            }
        }
        Ok(())
    }

    #[test]
    fn qwen4_accel_gdn_failure_and_edge_guards() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_qwen4_config()?;
        for mode in [MockAccelMode::Fused, MockAccelMode::Step] {
            // 1. Rollback to seq_len == 0 clears accel_gdn_layers so host path can run afterwards.
            let mut accel_w = MockAccelQwen4Weights::new(cfg.clone(), mode)?;
            let mut r = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
            let mut snap0 = r.allocate_trunk_snapshot()?;
            r.capture_trunk_snapshot_with_weights(&mut accel_w, &mut snap0)?;
            let _ = r.forward_columns(&mut accel_w, &[5, 11])?;
            r.restore_trunk(&mut accel_w, &snap0)?;
            assert_eq!(r.cache().seq_len(), 0);
            accel_w.enabled = false;
            let _ = r.forward_columns(&mut accel_w, &[5])?;
            // Host -> accel mid-sequence switch must be rejected.
            accel_w.enabled = true;
            assert!(r.forward_columns(&mut accel_w, &[11]).is_err());

            let mut r_err = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
            let mut s0 = r_err.allocate_trunk_snapshot()?;
            r_err.capture_trunk_snapshot_with_weights(&mut accel_w, &mut s0)?;
            accel_w.fail_gdn = true;
            assert!(r_err.forward_columns(&mut accel_w, &[5]).is_err());
            // Restoring with weights still invokes restore_accel_gdn_snapshots and fails if dirty.
            accel_w.fail_restore = true;
            assert!(r_err.restore_trunk(&mut accel_w, &s0).is_err());
            assert!(r_err.cache().is_poisoned());
            accel_w.fail_restore = false;
            accel_w.fail_gdn = false;

            // 3. Failure in reset_accel_gdn_layers poisons the cache until a clean reset succeeds.
            accel_w.fail_reset = true;
            assert!(r_err.reset(&mut accel_w).is_err());
            assert!(r_err.cache().is_poisoned());
            assert!(matches!(
                r_err.forward_columns(&mut accel_w, &[5]),
                Err(Qwen4RunnerError::CachePoisoned)
            ));
            accel_w.fail_reset = false;
            r_err.reset(&mut accel_w)?;
            let _ = r_err.forward_columns(&mut accel_w, &[5])?;
        }

        // 4. MTP draft + sync time lands in mtp_ns and does not inflate trunk moe_*_ns.
        let mut w = SyntheticQwen4Weights::new(cfg.clone());
        let mut r = Qwen4Runner::new_boxed(cfg, 32, KvPrecision::F32)?;
        r.set_profile_enabled(true);
        let _ = r.forward_columns(&mut w, &[5, 11])?;
        let moe_before = (
            r.profile().moe_router_ns,
            r.profile().moe_routed_ns,
            r.profile().moe_shared_ns,
        );
        r.sync_mtp_kv_from_trunk_col(&mut w, 11, 0, 0)?;
        let _ = r.forward_mtp_draft_from_trunk_col(&mut w, 17, 1, 1)?;
        assert_eq!(
            (
                r.profile().moe_router_ns,
                r.profile().moe_routed_ns,
                r.profile().moe_shared_ns,
            ),
            moe_before,
            "MTP FFN must not leak into trunk moe_*_ns"
        );
        assert!(
            r.profile().mtp_ns > 0,
            "MTP sync + draft should accumulate into mtp_ns"
        );
        Ok(())
    }

    struct MockFullAccelQwen4Weights {
        inner: SyntheticQwen4Weights,
        kv_layers: Vec<Option<LayerKvBuffer>>,
        mtp_kv: LayerKvBuffer,
        idx_synced: Vec<usize>,
        mtp_idx_synced: usize,
        enabled: bool,
        fail_truncate: bool,
        hc_calls: usize,
        idx_score_calls: usize,
    }

    impl MockFullAccelQwen4Weights {
        fn new(cfg: Qwen4Config, max_seq: usize) -> Result<Self, Qwen4RunnerError> {
            let attn = cfg.attention();
            let mut kv_layers = Vec::with_capacity(cfg.num_layers());
            for &kind in cfg.layer_kinds() {
                if kind == LayerKind::FullAttention {
                    kv_layers.push(Some(LayerKvBuffer::new(attn, max_seq, KvPrecision::F32)?));
                } else {
                    kv_layers.push(None);
                }
            }
            let mtp_kv = LayerKvBuffer::new(attn, max_seq, KvPrecision::F32)?;
            let idx_synced = vec![0usize; cfg.num_layers()];
            Ok(Self {
                inner: SyntheticQwen4Weights::new(cfg),
                kv_layers,
                mtp_kv,
                idx_synced,
                mtp_idx_synced: 0,
                enabled: true,
                fail_truncate: false,
                hc_calls: 0,
                idx_score_calls: 0,
            })
        }
    }

    impl Qwen4WeightProvider for MockFullAccelQwen4Weights {
        fn has_accel_state(&self) -> bool {
            self.enabled
        }

        fn qsa_on_accel(&self, _layer: usize, _is_mtp: bool) -> bool {
            self.enabled
        }

        fn embed_tokens(
            &mut self,
            token_ids: &[u32],
            out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.embed_tokens(token_ids, out)
        }
        fn hc_attn_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.hc_attn_norm_weight(layer)
        }
        fn project_hc_attn_down_inject(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            d: &mut [f32],
            i: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_hc_attn_down_inject(layer, x, k, d, i)
        }
        fn project_hc_attn_up(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            u: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_hc_attn_up(layer, x, k, u)
        }
        fn hc_ffn_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.hc_ffn_norm_weight(layer)
        }
        fn project_hc_ffn_down_inject(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            d: &mut [f32],
            i: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_hc_ffn_down_inject(layer, x, k, d, i)
        }
        fn project_hc_ffn_up(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            u: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_hc_ffn_up(layer, x, k, u)
        }
        fn output_hc_norm_weight(&self) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.output_hc_norm_weight()
        }
        fn project_output_hc_down(
            &mut self,
            x: &[f32],
            k: usize,
            d: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_output_hc_down(x, k, d)
        }
        fn project_output_hc_up(
            &mut self,
            x: &[f32],
            k: usize,
            u: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_output_hc_up(x, k, u)
        }
        fn ple_lookup_concat(&mut self, r: &[u64], o: &mut [f32]) -> Result<(), Qwen4RunnerError> {
            self.inner.ple_lookup_concat(r, o)
        }
        fn project_ple_kv(
            &mut self,
            layer: usize,
            p: &[f32],
            k: usize,
            ko: &mut [f32],
            vo: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_ple_kv(layer, p, k, ko, vo)
        }
        fn ple_norm_key_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.ple_norm_key_weight(layer)
        }
        fn ple_norm_query_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.ple_norm_query_weight(layer)
        }
        fn ple_norm_conv_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.ple_norm_conv_weight(layer)
        }
        fn ple_conv1d_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.ple_conv1d_weight(layer)
        }
        fn project_linear_qkv_gate(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            q: &mut [f32],
            z: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_linear_qkv_gate(layer, x, k, q, z)
        }
        fn project_linear_beta_alpha(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            b: &mut [f32],
            a: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_linear_beta_alpha(layer, x, k, b, a)
        }
        fn linear_conv1d_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.linear_conv1d_weight(layer)
        }
        fn linear_a_param(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.linear_a_param(layer)
        }
        fn linear_dt_bias(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.linear_dt_bias(layer)
        }
        fn linear_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.linear_norm_weight(layer)
        }
        fn project_linear_out(
            &mut self,
            layer: usize,
            y: &[f32],
            k: usize,
            o: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_linear_out(layer, y, k, o)
        }
        fn project_qsa_qkv(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            qg: &mut [f32],
            ko: &mut [f32],
            vo: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_qsa_qkv(layer, x, k, qg, ko, vo)
        }
        fn qsa_q_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.qsa_q_norm_weight(layer)
        }
        fn qsa_k_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.qsa_k_norm_weight(layer)
        }
        fn project_indexer_qk(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            iq: &mut [f32],
            ik: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_indexer_qk(layer, x, k, iq, ik)
        }
        fn indexer_q_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.indexer_q_norm_weight(layer)
        }
        fn indexer_k_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.indexer_k_norm_weight(layer)
        }
        fn project_qsa_out(
            &mut self,
            layer: usize,
            a: &[f32],
            k: usize,
            o: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_qsa_out(layer, a, k, o)
        }
        fn project_moe_router(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            r: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_moe_router(layer, x, k, r)
        }
        fn execute_moe_routed_experts(
            &mut self,
            layer: usize,
            x: &[f32],
            idx: &[usize],
            w: &[f32],
            o: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.execute_moe_routed_experts(layer, x, idx, w, o)
        }
        fn add_moe_shared_expert(
            &mut self,
            layer: usize,
            x: &[f32],
            k: usize,
            io: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.add_moe_shared_expert(layer, x, k, io)
        }
        fn project_lm_head(
            &mut self,
            h: &[f32],
            k: usize,
            l: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_lm_head(h, k, l)
        }
        fn mtp_enorm_weight(&self) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.mtp_enorm_weight()
        }
        fn mtp_hnorm_weight(&self) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.mtp_hnorm_weight()
        }
        fn project_mtp_eh_proj(
            &mut self,
            eh: &[f32],
            out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_mtp_eh_proj(eh, out)
        }
        fn mtp_hc_head_norm_weight(&self) -> Result<&[f32], Qwen4RunnerError> {
            self.inner.mtp_hc_head_norm_weight()
        }
        fn project_mtp_hc_head_down(
            &mut self,
            x: &[f32],
            d: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_mtp_hc_head_down(x, d)
        }
        fn project_mtp_hc_head_up(
            &mut self,
            l: &[f32],
            u: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            self.inner.project_mtp_hc_head_up(l, u)
        }

        fn try_accel_hc_mix(
            &mut self,
            layer: usize,
            is_ffn: bool,
            k: usize,
            streams: &[f32],
            eps: f32,
            convention: RmsNormConvention,
            mixed_out: &mut [f32],
            alpha_out: &mut [f32],
        ) -> Result<bool, Qwen4RunnerError> {
            if !self.enabled {
                return Ok(false);
            }
            let h = self.inner.cfg.hidden_size();
            let hc = self.inner.cfg.hyper_connection().count();
            let hc_dim = self.inner.cfg.hc_dim();
            let lr = self.inner.cfg.hyper_connection().low_rank();
            let norm_w = if is_ffn {
                self.inner.hc_ffn_norm_weight(layer)?
            } else {
                self.inner.hc_attn_norm_weight(layer)?
            };
            let mut normed_streams = vec![0.0_f32; k * hc_dim];
            for col in 0..k {
                grouped_rms_norm_with_convention(
                    &streams[col * hc_dim..(col + 1) * hc_dim],
                    hc,
                    norm_w,
                    convention,
                    eps,
                    &mut normed_streams[col * hc_dim..(col + 1) * hc_dim],
                )?;
            }
            let mut down = vec![0.0_f32; k * lr];
            let mut up = vec![0.0_f32; k * hc_dim];
            let mut inject = vec![0.0_f32; k * hc];
            if is_ffn {
                self.inner.project_hc_ffn_down_inject(
                    layer,
                    &normed_streams,
                    k,
                    &mut down,
                    &mut inject,
                )?;
                hc_scale_and_silu_in_place(&mut down, hc)?;
                self.inner.project_hc_ffn_up(layer, &down, k, &mut up)?;
            } else {
                self.inner.project_hc_attn_down_inject(
                    layer,
                    &normed_streams,
                    k,
                    &mut down,
                    &mut inject,
                )?;
                hc_scale_and_silu_in_place(&mut down, hc)?;
                self.inner.project_hc_attn_up(layer, &down, k, &mut up)?;
            }
            for col in 0..k {
                hc_apply_gates_and_mean(
                    &normed_streams[col * hc_dim..(col + 1) * hc_dim],
                    &up[col * hc_dim..(col + 1) * hc_dim],
                    hc,
                    &mut mixed_out[col * h..(col + 1) * h],
                )?;
                hc_compute_inject_alpha(
                    &inject[col * hc..(col + 1) * hc],
                    hc,
                    &mut alpha_out[col * hc..(col + 1) * hc],
                )?;
            }
            self.hc_calls += 1;
            Ok(true)
        }

        fn try_accel_qsa_indexer_score(
            &mut self,
            layer: usize,
            is_mtp: bool,
            pooled_k_all: &[f32],
            g_vis: usize,
            n_cols: usize,
            q_idx: &[f32],
            scores_out: &mut [f32],
        ) -> Result<bool, Qwen4RunnerError> {
            if !self.enabled {
                return Ok(false);
            }
            let idx = self.inner.cfg.indexer();
            let hd = idx.head_dim();
            let nh = idx.num_heads();
            let scale = 1.0_f32 / (hd as f32).sqrt();
            for c in 0..n_cols {
                let q_col = &q_idx[c * nh * hd..(c + 1) * nh * hd];
                for (g, dst) in scores_out[c * g_vis..(c + 1) * g_vis]
                    .iter_mut()
                    .enumerate()
                {
                    let kv = &pooled_k_all[g * hd..(g + 1) * hd];
                    let mut sum = 0.0_f32;
                    for ih in 0..nh {
                        let qv = &q_col[ih * hd..(ih + 1) * hd];
                        let mut dot = 0.0_f32;
                        for (&a, &b) in qv.iter().zip(kv.iter()) {
                            dot = a.mul_add(b, dot);
                        }
                        if dot > 0.0 {
                            sum += dot;
                        }
                    }
                    *dst = sum * scale;
                }
            }
            if is_mtp {
                self.mtp_idx_synced = g_vis;
            } else {
                self.idx_synced[layer] = g_vis;
            }
            self.idx_score_calls += 1;
            Ok(true)
        }

        fn try_accel_qsa_kv_columns(
            &mut self,
            layer: usize,
            is_mtp: bool,
            columns: &[AttentionColumn<'_>],
            out: &mut [f32],
        ) -> Result<bool, Qwen4RunnerError> {
            if !self.enabled {
                return Ok(false);
            }
            let attn = self.inner.cfg.attention();
            let q_dim = attn.num_attention_heads() * attn.head_dim();
            let kv = if is_mtp {
                &mut self.mtp_kv
            } else {
                self.kv_layers[layer]
                    .as_mut()
                    .ok_or(Qwen4RunnerError::LayerKindMismatch { layer })?
            };
            let base = kv.seq_len();
            for col in columns {
                kv.append_token(col.k_normed, col.v)?;
            }
            for (c, col) in columns.iter().enumerate() {
                let sel_vec: Vec<usize> = match col.selected_positions {
                    Some(sel) => sel.iter().map(|&p| p as usize).collect(),
                    None => (0..=base + c).collect(),
                };
                let mut scores = vec![0.0_f32; sel_vec.len()];
                sparse_gqa_decode_step(
                    attn,
                    col.q_normed,
                    col.gate,
                    kv.as_view()?,
                    &sel_vec,
                    &mut scores,
                    &mut out[c * q_dim..(c + 1) * q_dim],
                )?;
            }
            Ok(true)
        }

        fn try_accel_qsa_kv_append_mtp(
            &mut self,
            k_normed: &[f32],
            v: &[f32],
        ) -> Result<bool, Qwen4RunnerError> {
            if !self.enabled {
                return Ok(false);
            }
            self.mtp_kv.append_token(k_normed, v)?;
            Ok(true)
        }

        fn truncate_accel_qsa_trunk(
            &mut self,
            new_seq_len: usize,
            new_pooled_blocks: usize,
        ) -> Result<(), Qwen4RunnerError> {
            if self.fail_truncate {
                return Err(Qwen4RunnerError::Backend(
                    "injected truncate_accel_qsa_trunk error".to_owned(),
                ));
            }
            for kv in self.kv_layers.iter_mut().flatten() {
                kv.rollback_to(new_seq_len)?;
            }
            for s in &mut self.idx_synced {
                *s = (*s).min(new_pooled_blocks);
            }
            Ok(())
        }

        fn truncate_accel_qsa_mtp(
            &mut self,
            new_seq_len: usize,
            new_pooled_blocks: usize,
        ) -> Result<(), Qwen4RunnerError> {
            if self.fail_truncate {
                return Err(Qwen4RunnerError::Backend(
                    "injected truncate_accel_qsa_mtp error".to_owned(),
                ));
            }
            self.mtp_kv.rollback_to(new_seq_len)?;
            self.mtp_idx_synced = self.mtp_idx_synced.min(new_pooled_blocks);
            Ok(())
        }

        fn reset_accel_qsa_layers(&mut self) -> Result<(), Qwen4RunnerError> {
            for kv in self.kv_layers.iter_mut().flatten() {
                kv.reset();
            }
            self.mtp_kv.reset();
            self.idx_synced.fill(0);
            self.mtp_idx_synced = 0;
            Ok(())
        }
    }

    #[test]
    fn qwen4_accel_qsa_and_hc_hooks_match_host_and_guard_rollbacks()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_qwen4_config()?;
        // tiny_qwen4_config has compress_ratio=2, group_budget=2 (sparse activates at seq > 4).
        let mut host_w = SyntheticQwen4Weights::new(cfg.clone());
        let mut accel_w = MockFullAccelQwen4Weights::new(cfg.clone(), 32)?;
        let mut r_host = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let mut r_accel = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;

        // Run 14 tokens (compress_ratio=4, group_budget=2 -> sparse activates at seq >= 12)
        // so both dense (0..12) and sparse (12..14) QSA paths + GPU indexer execute.
        let prompt = [3u32, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55];
        let h1 = r_host.forward_columns(&mut host_w, &prompt)?.to_vec();
        let a1 = r_accel.forward_columns(&mut accel_w, &prompt)?.to_vec();
        for (i, (&h, &a)) in h1.iter().zip(a1.iter()).enumerate() {
            assert_eq!(h.to_bits(), a.to_bits(), "sparse QSA+HC mismatch at {i}");
        }
        // Single-column steps across the same dense-to-sparse transition must equal the K=14 batch.
        {
            let mut step_w = MockFullAccelQwen4Weights::new(cfg.clone(), 32)?;
            let mut r_step = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
            let mut step_last = Vec::new();
            for &tok in &prompt {
                step_last = r_step.forward_columns(&mut step_w, &[tok])?.to_vec();
            }
            for (i, (&s, &a)) in step_last.iter().zip(a1.iter()).enumerate() {
                assert_eq!(
                    s.to_bits(),
                    a.to_bits(),
                    "K=1 vs K=14 accel QSA mismatch at {i}"
                );
            }
        }
        assert!(accel_w.hc_calls > 0 && accel_w.idx_score_calls > 0);
        let mut snap = r_accel.allocate_trunk_snapshot()?;

        // Sync MTP on both host & accel, draft 2 tokens, verify bit-exact parity, then rollback MTP.
        for j in 0..(prompt.len() - 1) {
            let pos = u32::try_from(j)?;
            r_host.sync_mtp_kv_from_trunk_col(&mut host_w, prompt[j + 1], j, pos)?;
            r_accel.sync_mtp_kv_from_trunk_col(&mut accel_w, prompt[j + 1], j, pos)?;
        }
        let last_col = prompt.len() - 1;
        let last_pos = u32::try_from(last_col)?;
        let hm1 = r_host
            .forward_mtp_draft_from_trunk_col(&mut host_w, 41, last_col, last_pos)?
            .to_vec();
        let am1 = r_accel
            .forward_mtp_draft_from_trunk_col(&mut accel_w, 41, last_col, last_pos)?
            .to_vec();
        for (i, (&h, &a)) in hm1.iter().zip(am1.iter()).enumerate() {
            assert_eq!(h.to_bits(), a.to_bits(), "MTP QSA mismatch at {i}");
        }
        // Allocating a fresh trunk snapshot while accel_mtp_qsa is active (mtp_seq_len > 0) must succeed
        // both through the runner and directly through `LayerCache`, while host-only capture on
        // `runner.cache()` must fail because QSA KV lives on the accelerator.
        let mut late_snap = r_accel.cache().allocate_trunk_snapshot()?;
        assert!(matches!(
            r_accel.cache().capture_trunk_snapshot(&mut late_snap),
            Err(Qwen4RunnerError::CachePoisoned)
        ));
        r_host.rollback_mtp_to(&mut host_w, last_col)?;
        r_accel.rollback_mtp_to(&mut accel_w, last_col)?;

        // Capture trunk snapshot, run speculative tokens, restore, and diverge.
        let mut host_snap = r_host.allocate_trunk_snapshot()?;
        r_host.capture_trunk_snapshot_with_weights(&mut host_w, &mut host_snap)?;
        r_accel.capture_trunk_snapshot_with_weights(&mut accel_w, &mut snap)?;
        let _ = r_host.forward_columns(&mut host_w, &[50, 51, 52])?;
        let _ = r_accel.forward_columns(&mut accel_w, &[50, 51, 52])?;
        r_host.restore_trunk(&mut host_w, &host_snap)?;
        r_accel.restore_trunk(&mut accel_w, &snap)?;
        let h2 = r_host.forward_columns(&mut host_w, &[60, 61])?.to_vec();
        let a2 = r_accel.forward_columns(&mut accel_w, &[60, 61])?.to_vec();
        for (i, (&h, &a)) in h2.iter().zip(a2.iter()).enumerate() {
            assert_eq!(
                h.to_bits(),
                a.to_bits(),
                "post-rollback QSA mismatch at {i}"
            );
        }

        // Truncate failure during restore must poison the cache until reset succeeds.
        r_accel.capture_trunk_snapshot_with_weights(&mut accel_w, &mut snap)?;
        let _ = r_accel.forward_columns(&mut accel_w, &[62])?;
        accel_w.fail_truncate = true;
        assert!(r_accel.restore_trunk(&mut accel_w, &snap).is_err());
        assert!(r_accel.cache().is_poisoned());
        accel_w.fail_truncate = false;
        r_accel.reset(&mut accel_w)?;
        let a_fresh = r_accel.forward_columns(&mut accel_w, &prompt)?.to_vec();
        for (i, (&h, &a)) in h1.iter().zip(a_fresh.iter()).enumerate() {
            assert_eq!(h.to_bits(), a.to_bits(), "post-reset QSA mismatch at {i}");
        }
        Ok(())
    }

    #[test]
    fn qwen4_col0_snapshot_rollback_matches_sequential_host_and_accel()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_qwen4_config()?;
        let prefix = [3u32, 7, 11, 15, 19, 23];
        let verify_batch = [27u32, 31, 35, 39];
        let diverge_after_0 = [43u32, 47];
        let diverge_after_2 = [51u32, 55];

        // 1. Host runner: verify col-0 snapshot matches sequential after col 0 (`accepted == 0` zero-replay)
        //    AND after replaying 2 accepted drafts (`0 < accepted < m`).
        {
            let mut w_ref = SyntheticQwen4Weights::new(cfg.clone());
            let mut w_col0 = SyntheticQwen4Weights::new(cfg.clone());
            let mut r_ref = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
            let mut r_col0 = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
            let mut snap = r_col0.allocate_trunk_snapshot()?;

            let _ = r_ref.forward_columns(&mut w_ref, &prefix)?;
            let _ = r_col0.forward_columns(&mut w_col0, &prefix)?;

            // Sequential reference for col 0 alone, then diverge_after_0.
            let _ = r_ref.forward_columns(&mut w_ref, &verify_batch[..1])?;
            let ref_h0 = r_ref
                .trunk_hidden_col(0)
                .ok_or(Qwen4RunnerError::CachePoisoned)?
                .to_vec();
            let ref_l0 = r_ref
                .forward_columns(&mut w_ref, &diverge_after_0)?
                .to_vec();

            // Verify-batch column bounds (`2..=MAX_DECODE_COLUMNS`).
            assert!(matches!(
                r_col0.forward_verify_batch(&mut w_col0, &[27], &mut snap),
                Err(Qwen4RunnerError::InvalidBatchColumns { actual: 1, .. })
            ));
            assert!(matches!(
                r_col0.forward_verify_batch(
                    &mut w_col0,
                    &[1u32; MAX_DECODE_COLUMNS + 1],
                    &mut snap,
                ),
                Err(Qwen4RunnerError::InvalidBatchColumns {
                    actual,
                    max: MAX_DECODE_COLUMNS,
                }) if actual == MAX_DECODE_COLUMNS + 1
            ));

            // Col-0 snapshot verify batch of K=4, capture col0 snapshot, restore to col-0 snapshot!
            r_col0.forward_verify_batch(&mut w_col0, &verify_batch, &mut snap)?;
            let got_h0 = r_col0
                .trunk_hidden_col(0)
                .ok_or(Qwen4RunnerError::CachePoisoned)?
                .to_vec();
            for (i, (&a, &b)) in ref_h0.iter().zip(got_h0.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "host col0_hidden mismatch at {i}");
            }
            assert_eq!(snap.seq_len(), prefix.len() + 1);
            r_col0.restore_trunk(&mut w_col0, &snap)?;
            assert_eq!(r_col0.cache().seq_len(), prefix.len() + 1);
            // Restore bumped the cache generation, so re-capture the col-0 state now —
            // a snapshot is single-shot once the cache moves past it.
            r_col0.capture_trunk_snapshot_with_weights(&mut w_col0, &mut snap)?;
            let got_l0 = r_col0
                .forward_columns(&mut w_col0, &diverge_after_0)?
                .to_vec();
            for (i, (&a, &b)) in ref_l0.iter().zip(got_l0.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "host accepted=0 post-restore mismatch at {i}"
                );
            }

            // Now test `0 < accepted < m`: restore to post-col-0 snapshot, replay drafts[..2], then diverge.
            let mut r_ref2 = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
            let _ = r_ref2.forward_columns(&mut w_ref, &prefix)?;
            let _ = r_ref2.forward_columns(&mut w_ref, &verify_batch[..3])?;
            let ref_l2 = r_ref2
                .forward_columns(&mut w_ref, &diverge_after_2)?
                .to_vec();

            r_col0.restore_trunk(&mut w_col0, &snap)?;
            let _ = r_col0.forward_columns(&mut w_col0, &verify_batch[1..3])?;
            let got_l2 = r_col0
                .forward_columns(&mut w_col0, &diverge_after_2)?
                .to_vec();
            for (i, (&a, &b)) in ref_l2.iter().zip(got_l2.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "host accepted=2 post-restore mismatch at {i}"
                );
            }
        }

        // 2. Accel GDN runner (both Fused and Step modes): col-0 snapshot captures post-col-0 GDN state
        //    and restores bit-for-bit cleanly.
        for mode in [MockAccelMode::Fused, MockAccelMode::Step] {
            let mut w_host = SyntheticQwen4Weights::new(cfg.clone());
            let mut w_accel = MockAccelQwen4Weights::new(cfg.clone(), mode)?;
            let mut r_host = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
            let mut r_accel = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
            let mut snap = r_accel.allocate_trunk_snapshot()?;

            let _ = r_host.forward_columns(&mut w_host, &prefix)?;
            let _ = r_accel.forward_columns(&mut w_accel, &prefix)?;

            let _ = r_host.forward_columns(&mut w_host, &verify_batch[..1])?;
            let ref_h0 = r_host
                .trunk_hidden_col(0)
                .ok_or(Qwen4RunnerError::CachePoisoned)?
                .to_vec();
            let ref_l0 = r_host
                .forward_columns(&mut w_host, &diverge_after_0)?
                .to_vec();

            r_accel.forward_verify_batch(&mut w_accel, &verify_batch, &mut snap)?;
            let got_h0 = r_accel
                .trunk_hidden_col(0)
                .ok_or(Qwen4RunnerError::CachePoisoned)?
                .to_vec();
            for (i, (&a, &b)) in ref_h0.iter().zip(got_h0.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "accel({mode:?}) col0_hidden mismatch at {i}"
                );
            }
            r_accel.restore_trunk(&mut w_accel, &snap)?;
            let got_l0 = r_accel
                .forward_columns(&mut w_accel, &diverge_after_0)?
                .to_vec();
            for (i, (&a, &b)) in ref_l0.iter().zip(got_l0.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "accel({mode:?}) accepted=0 post-restore mismatch at {i}"
                );
            }
        }

        // 3. Full accel QSA + Indexer + HC runner across sparse QSA boundary (prefix len 12 -> 13..16):
        {
            let long_prefix = [3u32, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47];
            let mut w_host = SyntheticQwen4Weights::new(cfg.clone());
            let mut w_full = MockFullAccelQwen4Weights::new(cfg.clone(), 32)?;
            let mut r_host = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
            let mut r_full = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
            let mut snap = r_full.allocate_trunk_snapshot()?;

            let _ = r_host.forward_columns(&mut w_host, &long_prefix)?;
            let _ = r_full.forward_columns(&mut w_full, &long_prefix)?;

            let _ = r_host.forward_columns(&mut w_host, &verify_batch[..1])?;
            let ref_l0 = r_host
                .forward_columns(&mut w_host, &diverge_after_0)?
                .to_vec();

            r_full.forward_verify_batch(&mut w_full, &verify_batch, &mut snap)?;
            r_full.restore_trunk(&mut w_full, &snap)?;
            let got_l0 = r_full
                .forward_columns(&mut w_full, &diverge_after_0)?
                .to_vec();
            for (i, (&a, &b)) in ref_l0.iter().zip(got_l0.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "full-accel sparse QSA col0 post-restore mismatch at {i}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn qwen4_cache_implements_layer_cache_contract() -> Result<(), Box<dyn std::error::Error>> {
        fn inspect_footprint<C: LayerCache>(cache: &C) -> (usize, Option<usize>) {
            (cache.allocated_bytes(), cache.mtp_seq_len())
        }

        let cfg_mtp = tiny_qwen4_config()?;
        let cfg_no_mtp = Qwen4Config::new(
            16,
            64,
            64,
            1e-6,
            false,
            2,
            cfg_mtp.layer_kinds().to_vec(),
            cfg_mtp.hyper_connection(),
            cfg_mtp.attention(),
            cfg_mtp.indexer(),
            cfg_mtp.linear_attention(),
            cfg_mtp.moe(),
            cfg_mtp.rope(),
            None,
            fwe_core::config::MtpSpec::new(0, false),
        )?;

        assert_eq!(
            GdnLayerState::new_boxed(cfg_mtp.linear_attention())?.allocated_bytes(),
            2176
        );
        let ple_spec = cfg_mtp.ple().ok_or("missing PLE spec")?;
        assert_eq!(
            PleState::new_boxed(ple_spec, cfg_mtp.hc_dim())?.allocated_bytes(),
            2312
        );
        assert_eq!(
            QsaIndexerCache::new_boxed(cfg_mtp.indexer(), 32)?.allocated_bytes(),
            2784
        );

        let cache_small = Qwen4Cache::new_boxed(cfg_mtp.clone(), 16, KvPrecision::F16)?;
        let cache_large = Qwen4Cache::new_boxed(cfg_mtp.clone(), 32, KvPrecision::F32)?;
        let mut cache_plain = Qwen4Cache::new_boxed(cfg_no_mtp, 32, KvPrecision::F32)?;

        assert_eq!(inspect_footprint(&*cache_small), (15_848, Some(0)));
        assert_eq!(inspect_footprint(&*cache_large), (30_792, Some(0)));
        assert_eq!(inspect_footprint(&*cache_plain), (17_504, None));
        assert!(matches!(
            cache_plain.rollback_mtp_to(0),
            Err(Qwen4RunnerError::MtpNotSupported)
        ));

        // Drive state transitions on a runner, then exercise `LayerCache` directly on its `SeqState` cache.
        let mut weights = SyntheticQwen4Weights::new(cfg_mtp.clone());
        let mut runner = Qwen4Runner::new_boxed(cfg_mtp.clone(), 32, KvPrecision::F32)?;
        assert_eq!(runner.mtp_position(), Some(0));

        // Freshly allocated snapshot is uncaptured even after advancing the cache; restoring it fails.
        let uncaptured = runner.cache().allocate_trunk_snapshot()?;
        let _ = runner.forward_columns(&mut weights, &[3, 7])?;
        runner.sync_mtp_kv_from_trunk_col(&mut weights, 7, 0, 0)?;
        let _ = runner.forward_mtp_draft_from_trunk_col(&mut weights, 11, 1, 1)?;
        assert_eq!(runner.cache().seq_len(), 2);
        assert_eq!(runner.cache().mtp_seq_len(), Some(2));
        assert!(matches!(
            runner.seq.cache_mut().restore_trunk(&uncaptured),
            Err(Qwen4RunnerError::StaleSnapshot)
        ));
        assert_eq!(runner.cache().seq_len(), 2);

        // Capture through `LayerCache`, record GDN + PLE state, diverge trunk + MTP, then restore.
        let mut snap = runner.cache().allocate_trunk_snapshot()?;
        runner.cache().capture_trunk_snapshot(&mut snap)?;
        let saved_gdn_rec = match &runner.cache().layers[0] {
            Qwen4LayerSlot::Linear(g) => g.recurrent_state().to_vec(),
            Qwen4LayerSlot::Full { .. } => return Err("expected linear layer 0".into()),
        };
        let saved_ple_hist = runner
            .cache()
            .ple_state
            .as_ref()
            .ok_or("missing PLE state")?
            .conv_history()
            .to_vec();

        // Foreign cache rejects both capture and restore.
        let mut foreign = Qwen4Cache::new_boxed(cfg_mtp, 32, KvPrecision::F32)?;
        assert!(matches!(
            foreign.capture_trunk_snapshot(&mut snap),
            Err(Qwen4RunnerError::SnapshotCacheMismatch)
        ));
        assert!(matches!(
            foreign.restore_trunk(&snap),
            Err(Qwen4RunnerError::SnapshotCacheMismatch)
        ));

        let _ = runner.forward_columns(&mut weights, &[15, 19])?;
        runner.sync_mtp_kv_from_trunk_col(&mut weights, 19, 0, 2)?;
        assert_eq!(runner.cache().seq_len(), 4);
        assert_eq!(runner.cache().mtp_seq_len(), Some(3));
        let mut discarded_snap = runner.cache().allocate_trunk_snapshot()?;
        runner.cache().capture_trunk_snapshot(&mut discarded_snap)?;

        runner.seq.cache_mut().restore_trunk(&snap)?;
        assert_eq!(runner.cache().seq_len(), 2);
        assert_eq!(runner.cache().mtp_seq_len(), Some(2));
        match &runner.cache().layers[0] {
            Qwen4LayerSlot::Linear(g) => assert_eq!(g.recurrent_state(), saved_gdn_rec.as_slice()),
            Qwen4LayerSlot::Full { .. } => return Err("expected linear layer 0".into()),
        }
        assert_eq!(
            runner
                .cache()
                .ple_state
                .as_ref()
                .ok_or("missing PLE state")?
                .conv_history(),
            saved_ple_hist.as_slice()
        );
        assert!(matches!(
            runner.seq.cache_mut().restore_trunk(&discarded_snap),
            Err(Qwen4RunnerError::StaleSnapshot)
        ));

        // Poisoned cache refuses capture; `LayerCache::reset` clears poison and rewinds cursors.
        runner.seq.cache_mut().poisoned = true;
        assert!(matches!(
            runner.cache().capture_trunk_snapshot(&mut snap),
            Err(Qwen4RunnerError::CachePoisoned)
        ));
        runner.seq.cache_mut().reset();
        assert!(!runner.cache().is_poisoned());
        assert_eq!(runner.cache().seq_len(), 0);
        assert_eq!(runner.cache().mtp_seq_len(), Some(0));
        Ok(())
    }

    #[test]
    fn qwen4_stage_digests_use_fork_basis_without_allocation_and_clear_on_transitions()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_qwen4_config()?;
        let num_layers = cfg.num_layers();
        let mut weights = SyntheticQwen4Weights::new(cfg.clone());
        let mut runner = Qwen4Runner::new_boxed(cfg, 32, KvPrecision::F32)?;
        let preallocated_cap = runner.stage_digests.capacity();
        assert!(!runner.stage_digests_enabled());

        let _ = runner.forward_columns(&mut weights, &[3])?;
        assert!(runner.stage_digests().is_empty());

        runner.reset(&mut weights)?;
        runner.set_stage_digests_enabled(true);
        let logits = runner.forward_columns(&mut weights, &[3])?.to_vec();
        let stages = runner.stage_digests().to_vec();
        assert_eq!(stages.len(), 2 * num_layers + 3);
        assert_eq!(stages[0].0, StageId::Embed);
        for l in 0..num_layers {
            assert_eq!(
                stages[1 + 2 * l].0,
                StageId::LayerAttn {
                    layer: u16::try_from(l)?
                }
            );
            assert_eq!(
                stages[2 + 2 * l].0,
                StageId::LayerFfn {
                    layer: u16::try_from(l)?
                }
            );
        }
        assert_eq!(stages[2 * num_layers + 1].0, StageId::FinalNorm);
        assert_eq!(
            stages[2 * num_layers + 2],
            (StageId::Logits, fork_fnv1a64_f32(&logits))
        );
        assert_eq!(runner.stage_digests.capacity(), preallocated_cap);

        // Sync MTP transition (token 5 from col 0 at pos 0) before advancing trunk to [5, 7].
        runner.sync_mtp_kv_from_trunk_col(&mut weights, 5, 0, 0)?;
        assert!(runner.stage_digests().is_empty());

        // Prefill without logits omits FinalNorm + Logits, then project_logits records both.
        assert!(
            runner
                .forward_prefill_chunk(&mut weights, &[5, 7], false)?
                .is_none()
        );
        assert_eq!(runner.stage_digests().len(), 2 * num_layers + 1);
        let col1_logits = runner.project_logits(&mut weights, 1)?.to_vec();
        let proj_stages = runner.stage_digests();
        assert_eq!(proj_stages.len(), 2);
        assert_eq!(proj_stages[0].0, StageId::FinalNorm);
        assert_eq!(
            proj_stages[1],
            (StageId::Logits, fork_fnv1a64_f32(&col1_logits))
        );

        // MTP sync + draft records `MtpLogits`; rollback, mid-pass failure, reset, swap, restore,
        // and disable all clear non-empty digests.
        runner.sync_mtp_kv_from_trunk_col(&mut weights, 7, 0, 1)?;
        let mtp_logits = runner
            .forward_mtp_draft_from_trunk_col(&mut weights, 9, 1, 2)?
            .to_vec();
        assert_eq!(
            runner.stage_digests(),
            &[(StageId::MtpLogits, fork_fnv1a64_f32(&mtp_logits))]
        );
        assert_eq!(runner.stage_digests.capacity(), preallocated_cap);
        runner.rollback_mtp_to(&mut weights, 0)?;
        assert!(runner.stage_digests().is_empty());

        weights.fail_on_lm_head = true;
        assert!(runner.forward_columns(&mut weights, &[11]).is_err());
        assert!(runner.stage_digests().is_empty());
        weights.fail_on_lm_head = false;
        runner.reset(&mut weights)?;

        let _ = runner.forward_columns(&mut weights, &[5])?;
        assert!(!runner.stage_digests().is_empty());
        runner.reset(&mut weights)?;
        assert!(runner.stage_digests().is_empty());

        let mut snap = runner.allocate_trunk_snapshot()?;
        runner.forward_verify_batch(&mut weights, &[9, 11], &mut snap)?;
        assert!(!runner.stage_digests().is_empty());
        runner.restore_trunk(&mut weights, &snap)?;
        assert!(runner.stage_digests().is_empty());

        let _ = runner.forward_columns(&mut weights, &[12])?;
        assert!(!runner.stage_digests().is_empty());
        let mut seq_b = runner.new_sequence()?;
        runner.swap_sequence(&mut seq_b)?;
        assert!(runner.stage_digests().is_empty());

        let _ = runner.forward_columns(&mut weights, &[4])?;
        assert!(!runner.stage_digests().is_empty());
        runner.set_stage_digests_enabled(false);
        assert!(runner.stage_digests().is_empty());
        Ok(())
    }

    #[test]
    fn batched_trunk_columns_logits_matches_per_column_in_single_lm_head_call()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_qwen4_config()?;
        let vocab = cfg.vocab_size();
        let mut weights = SyntheticQwen4Weights::new(cfg.clone());
        let mut runner = Qwen4Runner::new_boxed(cfg, 32, KvPrecision::F32)?;
        runner.set_stage_digests_enabled(true);
        let mut snap = runner.allocate_trunk_snapshot()?;

        let _ = runner.forward_columns(&mut weights, &[2, 5])?;
        runner.sync_mtp_kv_from_trunk_col(&mut weights, 5, 0, 0)?;
        runner.sync_mtp_kv_from_trunk_col(&mut weights, 7, 1, 1)?;
        let verify = [7u32, 11, 13, 19];
        weights.lm_head_calls = 0;
        runner.forward_verify_batch(&mut weights, &verify, &mut snap)?;
        assert_eq!(weights.lm_head_calls, 1);

        // `ModelRunner::project_logits` reads the cached K-column batch without re-running `lm_head`.
        let mut cached = Vec::with_capacity(verify.len() * vocab);
        let mut cached_digests = Vec::with_capacity(verify.len());
        for c in 0..verify.len() {
            cached.extend_from_slice(runner.project_logits(&mut weights, c)?);
            cached_digests.push(runner.stage_digests().to_vec());
        }
        assert_eq!(weights.lm_head_calls, 1);

        // Direct single-column projections match every column and its stage digests bit-for-bit.
        for (c, cached_dig) in cached_digests.iter().enumerate() {
            let single = runner.project_trunk_columns_logits(&mut weights, c, 1)?;
            assert_eq!(single.len(), vocab);
            for (i, (&got, &want)) in cached[c * vocab..(c + 1) * vocab]
                .iter()
                .zip(single.iter())
                .enumerate()
            {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "batched vs single trunk logits mismatch at col={c}, idx={i}"
                );
            }
            assert_eq!(runner.stage_digests(), cached_dig.as_slice());
        }
        assert_eq!(weights.lm_head_calls, 1 + verify.len());

        // Sub-range `[1..3)` projects columns 1 and 2 in one `lm_head` call and invalidates col-0 cache.
        weights.lm_head_calls = 0;
        let sub = runner
            .project_trunk_columns_logits(&mut weights, 1, 2)?
            .to_vec();
        assert_eq!(weights.lm_head_calls, 1);
        for (i, (&got, &want)) in sub.iter().zip(cached[vocab..3 * vocab].iter()).enumerate() {
            assert_eq!(got.to_bits(), want.to_bits(), "sub-range mismatch at {i}");
        }
        let c0_reproj = runner.project_logits(&mut weights, 0)?.to_vec();
        assert_eq!(weights.lm_head_calls, 2);
        for (i, (&got, &want)) in c0_reproj.iter().zip(cached[..vocab].iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "reprojected col 0 mismatch at {i}"
            );
        }

        // MTP draft, trunk restore, and sequence swap invalidate `projected_logit_cols` so `project_logits` never reads stale scratch.
        let _ = runner.project_trunk_columns_logits(&mut weights, 0, verify.len())?;
        let _ = runner.forward_mtp_draft_from_trunk_col(&mut weights, 11, 0, 2)?;
        weights.lm_head_calls = 0;
        let c0_after_mtp = runner.project_logits(&mut weights, 0)?.to_vec();
        assert_eq!(weights.lm_head_calls, 1);
        for (i, (&got, &want)) in c0_after_mtp.iter().zip(cached[..vocab].iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "post-MTP col 0 mismatch at {i}"
            );
        }

        let mut seq_b = runner.new_sequence()?;
        runner.swap_sequence(&mut seq_b)?;
        let expected_b1 = runner
            .forward_prefill_chunk(&mut weights, &[17, 23], true)?
            .ok_or(Qwen4RunnerError::CachePoisoned)?
            .to_vec();
        runner.swap_sequence(&mut seq_b)?;
        let _ = runner.project_trunk_columns_logits(&mut weights, 0, verify.len())?;
        runner.swap_sequence(&mut seq_b)?;
        weights.lm_head_calls = 0;
        let got_b1 = runner.project_logits(&mut weights, 1)?.to_vec();
        assert_eq!(weights.lm_head_calls, 1);
        for (i, (&got, &want)) in got_b1.iter().zip(expected_b1.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "post-swap col 1 mismatch at {i}"
            );
        }
        runner.swap_sequence(&mut seq_b)?;

        // Bounds and poison checks reject without invoking `project_lm_head`.
        weights.lm_head_calls = 0;
        assert!(matches!(
            runner.project_trunk_columns_logits(&mut weights, 0, 0),
            Err(Qwen4RunnerError::InvalidBatchColumns { .. })
        ));
        assert!(matches!(
            runner.project_trunk_columns_logits(&mut weights, 0, MAX_DECODE_COLUMNS + 1),
            Err(Qwen4RunnerError::InvalidBatchColumns { .. })
        ));
        assert!(matches!(
            runner.project_trunk_columns_logits(&mut weights, 2, 3),
            Err(Qwen4RunnerError::InvalidBatchColumns { .. })
        ));
        runner.seq.cache_mut().poisoned = true;
        assert!(matches!(
            runner.project_trunk_columns_logits(&mut weights, 0, 2),
            Err(Qwen4RunnerError::CachePoisoned)
        ));
        assert_eq!(weights.lm_head_calls, 0);
        Ok(())
    }

    #[test]
    fn qwen4_forward_decode_batch_matches_solo_at_mixed_depths_with_mtp_and_guards()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_qwen4_config()?;
        let vocab = cfg.vocab_size();
        let max_seq = 32usize;
        let prompts: &[&[u32]] = &[
            &[3, 11],
            &[5, 7, 13, 17, 19],
            &[2, 9, 14, 21, 23, 27, 29, 31, 4, 8, 12, 15],
            &[18],
        ];
        let step_tokens: &[[u32; 4]] = &[[6, 20, 10, 25], [16, 22, 24, 28], [26, 30, 7, 13]];

        // Solo reference runs with MTP sync + draft at every step.
        let mut solo_logits: Vec<Vec<Vec<f32>>> = vec![Vec::new(); 4];
        let mut solo_mtp_logits: Vec<Vec<f32>> = Vec::with_capacity(4);
        for (s, &prompt) in prompts.iter().enumerate() {
            let mut w = SyntheticQwen4Weights::new(cfg.clone());
            let mut r = Qwen4Runner::new_boxed(cfg.clone(), max_seq, KvPrecision::F32)?;
            let _ = r.forward_prefill_chunk(&mut w, prompt, true)?;
            for j in 0..prompt.len() - 1 {
                r.sync_mtp_kv_from_trunk_col(&mut w, prompt[j + 1], j, j as u32)?;
            }
            let mut last_col = prompt.len() - 1;
            let mut last_pos = (prompt.len() - 1) as u32;
            for step in step_tokens {
                let tok = step[s];
                r.sync_mtp_kv_from_trunk_col(&mut w, tok, last_col, last_pos)?;
                let logits = r.forward_columns(&mut w, &[tok])?.to_vec();
                solo_logits[s].push(logits);
                last_col = 0;
                last_pos += 1;
            }
            let draft = r
                .forward_mtp_draft_from_trunk_col(&mut w, 9, 0, last_pos)?
                .to_vec();
            solo_mtp_logits.push(draft);
        }

        // Batched run across 4 distinct sequences at mixed sequence lengths (including sparse QSA).
        let mut weights = SyntheticQwen4Weights::new(cfg.clone());
        let mut runner = Qwen4Runner::new_boxed(cfg.clone(), max_seq, KvPrecision::F32)?;
        let mut others: Vec<Box<SeqState<Qwen4Cache>>> = (0..3)
            .map(|_| runner.new_sequence())
            .collect::<Result<_, _>>()?;

        // Prefill seq 0 (bound) and seqs 1..=3 via swap.
        for (s, &prompt) in prompts.iter().enumerate() {
            if s > 0 {
                runner.swap_sequence(&mut others[s - 1])?;
            }
            let _ = runner.forward_prefill_chunk(&mut weights, prompt, true)?;
            for j in 0..prompt.len() - 1 {
                runner.sync_mtp_kv_from_trunk_col(&mut weights, prompt[j + 1], j, j as u32)?;
            }
            if s > 0 {
                runner.swap_sequence(&mut others[s - 1])?;
            }
        }

        let mut last_cols: [usize; 4] = [
            prompts[0].len() - 1,
            prompts[1].len() - 1,
            prompts[2].len() - 1,
            prompts[3].len() - 1,
        ];
        let mut last_positions: [u32; 4] = [
            (prompts[0].len() - 1) as u32,
            (prompts[1].len() - 1) as u32,
            (prompts[2].len() - 1) as u32,
            (prompts[3].len() - 1) as u32,
        ];

        for (round, step) in step_tokens.iter().enumerate() {
            for s in 0..4 {
                if s > 0 {
                    runner.swap_sequence(&mut others[s - 1])?;
                }
                runner.sync_mtp_kv_from_trunk_col(
                    &mut weights,
                    step[s],
                    last_cols[s],
                    last_positions[s],
                )?;
                if s > 0 {
                    runner.swap_sequence(&mut others[s - 1])?;
                }
            }
            weights.lm_head_calls = 0;
            let batch_out = runner
                .forward_decode_batch(&mut weights, &mut others, step)?
                .to_vec();
            assert_eq!(
                weights.lm_head_calls, 1,
                "one batched lm_head call per step"
            );
            assert_eq!(batch_out.len(), 4 * vocab);
            for s in 0..4 {
                let got = &batch_out[s * vocab..(s + 1) * vocab];
                let want = &solo_logits[s][round];
                for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "Qwen4 batched vs solo mismatch seq={s} round={round} idx={i}"
                    );
                }
                last_cols[s] = 0;
                last_positions[s] += 1;
            }
        }

        // Verify saved pre-collapse trunk column 0 on every sequence feeds MTP drafting bit-identically.
        for s in 0..4 {
            if s > 0 {
                runner.swap_sequence(&mut others[s - 1])?;
            }
            let got_mtp = runner
                .forward_mtp_draft_from_trunk_col(&mut weights, 9, 0, last_positions[s])?
                .to_vec();
            for (i, (&g, &w)) in got_mtp.iter().zip(solo_mtp_logits[s].iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "Qwen4 post-batch MTP mismatch seq={s} idx={i}"
                );
            }
            if s > 0 {
                runner.swap_sequence(&mut others[s - 1])?;
            }
        }

        // Also check K=1 delegation through `forward_decode_batch`.
        let k1_out = runner
            .forward_decode_batch(&mut weights, &mut [], &[5])?
            .to_vec();
        assert_eq!(k1_out.len(), vocab);

        // Upfront validation errors leave all sequences healthy and untouched.
        let pos0_before = runner.trunk_position();
        let pos1_before = others[0].cache().seq_len();
        assert!(matches!(
            runner.forward_decode_batch(&mut weights, &mut [], &[]),
            Err(Qwen4RunnerError::InvalidBatchColumns { .. })
        ));
        assert!(matches!(
            runner.forward_decode_batch(&mut weights, &mut others[..1], &[1, 2, 3]),
            Err(Qwen4RunnerError::DecodeBatchSequenceMismatch { seqs: 2, tokens: 3 })
        ));
        assert!(matches!(
            runner.forward_decode_batch(&mut weights, &mut others[..1], &[1, vocab as u32]),
            Err(Qwen4RunnerError::InvalidTokenId { .. })
        ));
        let other_runner = Qwen4Runner::new_boxed(cfg.clone(), max_seq, KvPrecision::F32)?;
        let mut foreign = [other_runner.new_sequence()?];
        assert!(matches!(
            runner.forward_decode_batch(&mut weights, &mut foreign, &[1, 2]),
            Err(Qwen4RunnerError::SequenceNotSwappable(_))
        ));
        assert_eq!(runner.trunk_position(), pos0_before);
        assert_eq!(others[0].cache().seq_len(), pos1_before);
        assert!(!runner.cache().is_poisoned());
        assert!(!others[0].cache().is_poisoned());

        // Single-conversation accelerator state rejects K > 1 without touching caches.
        let mut accel_w = MockAccelQwen4Weights::new(cfg, MockAccelMode::Fused)?;
        assert!(matches!(
            runner.forward_decode_batch(&mut accel_w, &mut others[..1], &[1, 2]),
            Err(Qwen4RunnerError::SequenceNotSwappable(_))
        ));
        assert!(!runner.cache().is_poisoned());
        assert!(!others[0].cache().is_poisoned());

        // Mid-pass failure poisons every participating sequence.
        weights.fail_on_lm_head = true;
        assert!(
            runner
                .forward_decode_batch(&mut weights, &mut others[..2], &[1, 2, 3])
                .is_err()
        );
        assert!(runner.cache().is_poisoned());
        assert!(others[0].cache().is_poisoned());
        assert!(others[1].cache().is_poisoned());
        assert!(!others[2].cache().is_poisoned());
        Ok(())
    }
}

#[cfg(test)]
mod checkpoint_tests {
    use super::tests::{SyntheticQwen4Weights, tiny_qwen4_config};
    use super::*;
    use crate::stage_digest::fork_fnv1a64_f32;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// One greedy prefill + decode pass over chunked prompt pieces, mirroring the serving
    /// engine's MTP KV sync points (inter-chunk transition and intra-chunk columns).
    fn run_prompt_and_decode(
        runner: &mut Qwen4Runner,
        weights: &mut SyntheticQwen4Weights,
        chunks: &[&[u32]],
        use_mtp: bool,
        decode_count: usize,
    ) -> Result<(Vec<u32>, Vec<u64>), Qwen4RunnerError> {
        let mut logits: Vec<f32> = Vec::new();
        let base = runner.trunk_position();
        let mut fed = 0usize;
        let mut last_col = 0usize;
        for (ci, chunk) in chunks.iter().enumerate() {
            let is_last = ci + 1 == chunks.len();
            let abs_start = base + fed;
            // The first chunk continues a resident state at `base`: its transition sync reads
            // the restored single hidden column; later chunks read the previous chunk's last.
            if abs_start > 0 && use_mtp {
                let h_col = if ci == 0 { 0 } else { chunks[ci - 1].len() - 1 };
                runner.sync_mtp_kv_from_trunk_col(
                    weights,
                    chunk[0],
                    h_col,
                    u32::try_from(abs_start - 1)
                        .map_err(|_| Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?,
                )?;
            }
            let out = runner
                .forward_prefill_chunk(weights, chunk, is_last)?
                .map(<[f32]>::to_vec);
            if use_mtp {
                for j in 0..chunk.len() - 1 {
                    runner.sync_mtp_kv_from_trunk_col(
                        weights,
                        chunk[j + 1],
                        j,
                        u32::try_from(abs_start + j)
                            .map_err(|_| Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?,
                    )?;
                }
            }
            if let Some(l) = out {
                logits = l;
            }
            last_col = chunk.len() - 1;
            fed += chunk.len();
        }
        let mut ids = Vec::with_capacity(decode_count);
        let mut digests = Vec::with_capacity(decode_count);
        let mut cur = argmax_token(&logits)?;
        for _ in 0..decode_count {
            digests.push(fork_fnv1a64_f32(&logits));
            ids.push(cur);
            if use_mtp {
                let pos = runner
                    .trunk_position()
                    .checked_sub(1)
                    .and_then(|p| u32::try_from(p).ok())
                    .ok_or(Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?;
                runner.sync_mtp_kv_from_trunk_col(weights, cur, last_col, pos)?;
            }
            logits = runner.forward_columns(weights, &[cur])?.to_vec();
            last_col = 0;
            cur = argmax_token(&logits)?;
        }
        Ok((ids, digests))
    }

    /// Deterministic greedy token selector (first-maximum tie-break).
    fn argmax_token(logits: &[f32]) -> Result<u32, Qwen4RunnerError> {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &val) in logits.iter().enumerate() {
            if !val.is_finite() {
                return Err(Qwen4RunnerError::Math(MathError::NonFiniteValue));
            }
            if val > best_val {
                best_val = val;
                best_idx = idx;
            }
        }
        u32::try_from(best_idx).map_err(|_| Qwen4RunnerError::Cache(CacheError::CapacityOverflow))
    }

    fn check_qwen4_checkpoint_restore_matches_cold_run(use_mtp: bool) -> TestResult {
        let cfg = tiny_qwen4_config()?;
        let prompt: Vec<u32> = [7u32, 3, 11, 19, 5, 2].to_vec();
        let suffix: Vec<u32> = [13u32, 8, 21].to_vec();
        let junk: Vec<u32> = [1u32, 9, 17].to_vec();

        let mut weights = SyntheticQwen4Weights::new(cfg.clone());
        let mut cold = Qwen4Runner::new_boxed(cfg.clone(), 48, KvPrecision::F32)?;
        let (want_ids, want_digests) =
            run_prompt_and_decode(&mut cold, &mut weights, &[&prompt, &suffix], use_mtp, 6)?;

        let mut weights2 = SyntheticQwen4Weights::new(cfg.clone());
        let mut ckpt_runner = Qwen4Runner::new_boxed(cfg.clone(), 48, KvPrecision::F32)?;
        let _ = ckpt_runner.forward_prefill_chunk(&mut weights2, &prompt, true)?;
        if use_mtp {
            for j in 0..prompt.len() - 1 {
                ckpt_runner.sync_mtp_kv_from_trunk_col(
                    &mut weights2,
                    prompt[j + 1],
                    j,
                    j as u32,
                )?;
            }
        }
        let n = ckpt_runner.trunk_position();
        assert_eq!(n, prompt.len());
        assert!(ckpt_runner.supports_checkpoints(&weights2));
        let checkpoint = ckpt_runner.capture_checkpoint(&weights2, Some(prompt.len() - 1))?;
        assert_eq!(Qwen4Runner::checkpoint_position(&checkpoint), n);
        assert!(Qwen4Runner::checkpoint_allocated_bytes(&checkpoint) > 0);

        let _ = ckpt_runner.forward_columns(&mut weights2, &junk)?;
        let mut snap = ckpt_runner.allocate_trunk_snapshot()?;
        let verify = [junk[0], junk[1]];
        ckpt_runner.forward_verify_batch(&mut weights2, &verify, &mut snap)?;
        ckpt_runner.restore_trunk(&mut weights2, &snap)?;

        ckpt_runner.restore_checkpoint(&mut weights2, &checkpoint)?;
        assert_eq!(ckpt_runner.trunk_position(), n);
        assert!(
            ckpt_runner.trunk_hidden_col(0).is_some(),
            "the restored hidden column continues the checkpoint's last position"
        );
        if use_mtp {
            assert_eq!(ckpt_runner.mtp_position(), Some(n - 1));
        }
        let (got_ids, got_digests) =
            run_prompt_and_decode(&mut ckpt_runner, &mut weights2, &[&suffix], use_mtp, 6)?;
        assert_eq!(got_ids, want_ids, "use_mtp={use_mtp}: restored tokens");
        assert_eq!(
            got_digests, want_digests,
            "use_mtp={use_mtp}: restored logit digests"
        );

        // `forward_mtp_draft_from_trunk_col` advances `mtp_kv` and `mtp_indexer`: capturing a
        // checkpoint after a draft step must find `mtp_stamp_at(m)` and restore cleanly.
        if use_mtp {
            let draft_pos = u32::try_from(ckpt_runner.trunk_position() - 1)?;
            let _ = ckpt_runner.forward_mtp_draft_from_trunk_col(
                &mut weights2,
                got_ids[5],
                0,
                draft_pos,
            )?;
            let post_draft_ckpt = ckpt_runner.capture_checkpoint(&weights2, Some(0))?;
            let expected_mtp = ckpt_runner.mtp_position();
            let _ = ckpt_runner.forward_columns(&mut weights2, &[junk[0]])?;
            ckpt_runner.restore_checkpoint(&mut weights2, &post_draft_ckpt)?;
            assert_eq!(ckpt_runner.mtp_position(), expected_mtp);
        }
        Ok(())
    }

    #[test]
    fn qwen4_checkpoint_restore_without_mtp_matches_cold_run() -> TestResult {
        check_qwen4_checkpoint_restore_matches_cold_run(false)
    }

    #[test]
    fn qwen4_checkpoint_restore_with_mtp_matches_cold_run() -> TestResult {
        check_qwen4_checkpoint_restore_matches_cold_run(true)
    }

    #[test]
    fn qwen4_checkpoint_rejects_empty_and_accelerated_state() -> TestResult {
        let cfg = tiny_qwen4_config()?;
        let mut weights = SyntheticQwen4Weights::new(cfg.clone());
        let mut runner = Qwen4Runner::new_boxed(cfg, 48, KvPrecision::F32)?;
        assert!(matches!(
            runner.capture_checkpoint(&weights, None),
            Err(Qwen4RunnerError::CheckpointEmpty)
        ));
        let _ = runner.forward_columns(&mut weights, &[3])?;
        let checkpoint = runner.capture_checkpoint(&weights, Some(0))?;
        assert!(
            checkpoint.data.last_trunk_hidden.is_some(),
            "hc_dim column at N - 1"
        );
        let _ = runner.forward_columns(&mut weights, &[4, 5])?;
        runner.restore_checkpoint(&mut weights, &checkpoint)?;
        assert_eq!(runner.trunk_position(), 1);

        // Accelerated state (either `has_accel_state` or `qsa_on_accel`) refuses both capture
        // and restore.
        weights.accel_state = true;
        assert!(!runner.supports_checkpoints(&weights));
        assert!(matches!(
            runner.capture_checkpoint(&weights, None),
            Err(Qwen4RunnerError::CheckpointUnsupported)
        ));
        assert!(matches!(
            runner.restore_checkpoint(&mut weights, &checkpoint),
            Err(Qwen4RunnerError::CheckpointUnsupported)
        ));
        weights.accel_state = false;
        weights.accel_qsa = true;
        assert!(!runner.supports_checkpoints(&weights));
        assert!(matches!(
            runner.capture_checkpoint(&weights, None),
            Err(Qwen4RunnerError::CheckpointUnsupported)
        ));
        weights.accel_qsa = false;

        // Restoring an earlier checkpoint and rewriting above it marks any higher checkpoint stale.
        let _ = runner.forward_columns(&mut weights, &[6, 7, 8])?; // seq_len = 4
        let ckpt4 = runner.capture_checkpoint(&weights, None)?;
        let _ = runner.forward_columns(&mut weights, &[9, 10])?; // seq_len = 6
        let ckpt6 = runner.capture_checkpoint(&weights, None)?;
        runner.restore_checkpoint(&mut weights, &ckpt4)?; // rewind 6 -> 4
        let _ = runner.forward_columns(&mut weights, &[11, 12])?; // rewrite 4 -> 6
        assert!(matches!(
            runner.restore_checkpoint(&mut weights, &ckpt6),
            Err(Qwen4RunnerError::CheckpointStale)
        ));

        // Rewinding below a checkpoint via `restore_trunk` and rewriting also marks it stale.
        let mut snap = runner.allocate_trunk_snapshot()?;
        runner.forward_verify_batch(&mut weights, &[13, 14, 15], &mut snap)?; // snap = 7, seq = 9
        let ckpt9 = runner.capture_checkpoint(&weights, None)?;
        runner.restore_trunk(&mut weights, &snap)?; // rewind 9 -> 7
        let _ = runner.forward_columns(&mut weights, &[16, 17])?; // rewrite 7 -> 9
        assert!(matches!(
            runner.restore_checkpoint(&mut weights, &ckpt9),
            Err(Qwen4RunnerError::CheckpointStale)
        ));

        // Rewinding MTP via `rollback_mtp_to` without moving trunk and re-advancing MTP marks a
        // checkpoint captured over those discarded MTP rows stale.
        runner.reset(&mut weights)?;
        let _ = runner.forward_prefill_chunk(&mut weights, &[1, 2, 3, 4], true)?;
        for j in 0..3usize {
            runner.sync_mtp_kv_from_trunk_col(&mut weights, (j + 2) as u32, j, j as u32)?;
        }
        let ckpt_mtp3 = runner.capture_checkpoint(&weights, Some(3))?;
        runner.rollback_mtp_to(&mut weights, 1)?;
        runner.sync_mtp_kv_from_trunk_col(&mut weights, 11, 1, 1)?;
        runner.sync_mtp_kv_from_trunk_col(&mut weights, 12, 2, 2)?;
        assert!(matches!(
            runner.restore_checkpoint(&mut weights, &ckpt_mtp3),
            Err(Qwen4RunnerError::CheckpointStale)
        ));
        Ok(())
    }
}

#[cfg(test)]
mod state_stream_tests {
    //! Streamed sequence-state serialization for the Qwen4 runner: PLE, the QSA indexer's
    //! open-block positions at every `N mod compress_ratio` phase, MTP, and the guards.

    use std::io::Cursor;

    use super::tests::{SyntheticQwen4Weights, tiny_qwen4_config};
    use super::*;
    use crate::runner::{DraftHead, ModelRunner};
    use crate::stage_digest::StageDigest;
    use crate::state_io::test_support::{find_u64, fnv1a64};

    type TestResult = Result<(), Box<dyn std::error::Error>>;
    type GreedyRun = Result<(Vec<u32>, Vec<(StageId, u64)>), Box<dyn std::error::Error>>;

    fn greedy_run(
        runner: &mut Qwen4Runner,
        weights: &mut SyntheticQwen4Weights,
        first_logits: &[f32],
        count: usize,
        vocab: usize,
    ) -> GreedyRun {
        runner.set_stage_digests_enabled(true);
        let mut tokens = Vec::with_capacity(count);
        let mut next = crate::model::argmax_token(first_logits)?.min((vocab - 1) as u32);
        for _ in 0..count {
            let logits = runner.forward_columns(weights, &[next])?.to_vec();
            tokens.push(next);
            next = crate::model::argmax_token(&logits)?.min((vocab - 1) as u32);
        }
        let digests = runner.stage_digests().to_vec();
        runner.set_stage_digests_enabled(false);
        Ok((tokens, digests))
    }

    fn qwen4_stream_config(precision: KvPrecision) -> Result<Qwen4Config, Qwen4Error> {
        if precision != KvPrecision::Q8_0 {
            return tiny_qwen4_config();
        }
        let ple = fwe_core::qwen4::PleSpec::new(
            1,
            4,
            16,
            64,
            3,
            2,
            4,
            4,
            2,
            3,
            vec![3, 5, 7],
            vec![0, 7, 16, 27],
            vec![7, 9, 11, 13],
        )?;
        Qwen4Config::new(
            16,
            64,
            64,
            1e-6,
            false,
            2,
            vec![
                LayerKind::LinearAttention,
                LayerKind::LinearAttention,
                LayerKind::LinearAttention,
                LayerKind::FullAttention,
            ],
            fwe_core::qwen4::HyperConnectionSpec::new(4, 8)?,
            AttentionSpec::new(4, 2, 32, true)?,
            QsaIndexerSpec::new(2, 1, 32, 4, 8)?,
            fwe_core::config::LinearAttentionSpec::new(4, 2, 8, 4, 8)?,
            fwe_core::qwen4::MoeSpec::new(8, 2, 16, 16)?,
            fwe_core::config::RopeSpec::new(10_000_000.0, 8, 32, true, [2, 1, 1])?,
            Some(ple),
            fwe_core::config::MtpSpec::new(1, false),
        )
    }

    /// Captures at `n` (covering every `N mod 4` indexer k-pool phase), restores into a
    /// fresh runner, and asserts byte identity plus greedy and MTP-draft parity.
    fn round_trip(n: usize, precision: KvPrecision) -> TestResult {
        let cfg = qwen4_stream_config(precision)?;
        let vocab = cfg.vocab_size();
        let prompt: Vec<u32> = (0..n as u32).map(|i| (i * 7 % 60) + 1).collect();
        let mut writer = Qwen4Runner::new_boxed(cfg.clone(), 64, precision)?;
        let mut w = SyntheticQwen4Weights::new(cfg.clone());
        let first_logits = writer.forward_columns(&mut w, &prompt)?.to_vec();
        // Sync the MTP draft KV across the prompt the way a prefill's chunk boundaries do,
        // so the captured state carries a non-empty draft cache.
        for j in 0..n - 1 {
            writer.sync_mtp_kv_from_trunk_col(&mut w, prompt[j + 1], j, j as u32)?;
        }
        let mut stream = Vec::new();
        writer.write_state(&w, Some(n - 1), &mut stream)?;

        let mut reader = Qwen4Runner::new_boxed(cfg.clone(), 64, precision)?;
        let mut r = SyntheticQwen4Weights::new(cfg.clone());
        assert_eq!(reader.read_state(&mut r, &mut Cursor::new(&stream))?, n);
        let mut rewritten = Vec::new();
        reader.write_state(&r, Some(0), &mut rewritten)?;
        assert_eq!(
            stream, rewritten,
            "the state re-serializes identically at n={n} ({precision:?})"
        );

        let mut cold = Qwen4Runner::new_boxed(cfg.clone(), 64, precision)?;
        let mut wc = SyntheticQwen4Weights::new(cfg.clone());
        let cold_logits = cold.forward_columns(&mut wc, &prompt)?.to_vec();
        for j in 0..n - 1 {
            cold.sync_mtp_kv_from_trunk_col(&mut wc, prompt[j + 1], j, j as u32)?;
        }
        // The MTP draft head continues from the restored trunk column identically: the
        // restored draft KV sits at `n - 1` and the restored hidden column names `n - 1`.
        let cold_draft =
            cold.forward_mtp_draft_from_trunk_col(&mut wc, prompt[n - 1], n - 1, (n - 1) as u32)?;
        let hot_draft =
            reader.forward_mtp_draft_from_trunk_col(&mut r, prompt[n - 1], 0, (n - 1) as u32)?;
        assert_eq!(cold_draft, hot_draft, "the MTP draft matches at n={n}");

        let (cold_tokens, cold_digests) = greedy_run(&mut cold, &mut wc, &cold_logits, 8, vocab)?;
        let (hot_tokens, hot_digests) = greedy_run(&mut reader, &mut r, &first_logits, 8, vocab)?;
        assert_eq!(
            hot_tokens, cold_tokens,
            "restored greedy decode matches at n={n}"
        );
        assert_eq!(
            hot_digests, cold_digests,
            "restored stage digests match at n={n}"
        );
        Ok(())
    }

    #[test]
    fn qwen4_state_round_trip_matches_at_every_k_pool_phase_and_precision() -> TestResult {
        // compress_ratio 4: n in 4..7 walks every phase of `N mod 4`, proving the open
        // block's first position survives the stream.
        for n in [4usize, 5, 6, 7] {
            round_trip(n, KvPrecision::F32)?;
            round_trip(n, KvPrecision::F16)?;
            round_trip(n, KvPrecision::Q8_0)?;
        }
        Ok(())
    }

    #[test]
    fn qwen4_state_round_trip_handles_uneven_max_seq_len_and_grows_across_context_caps()
    -> TestResult {
        // `compress_ratio == 4`, `max_seq_len == 18` (`18 % 4 == 2`): advancing trunk to 18
        // and MTP to 17 places BOTH the trunk QSA indexer (`18.div_ceil(4) == 5`) and the MTP
        // QSA indexer (`17.div_ceil(4) == 5`) inside the trailing partial block beyond
        // `18 / 4 == 4`. Serializing from the 18-token runner and restoring into both an
        // 18-token runner and a larger 32-token runner (that then completes block 4 at token
        // 20 and generates 8 tokens) must match an uninterrupted 32-token run bit-for-bit.
        let cfg = tiny_qwen4_config()?;
        let vocab = cfg.vocab_size();
        let prompt18: Vec<u32> = (0..18u32).map(|i| (i * 7 % 60) + 1).collect();
        let tail: [u32; 4] = [19, 23, 29, 31];

        let mut small_writer = Qwen4Runner::new_boxed(cfg.clone(), 18, KvPrecision::F32)?;
        let mut ws = SyntheticQwen4Weights::new(cfg.clone());
        let _ = small_writer.forward_columns(&mut ws, &prompt18)?;
        for j in 0..17usize {
            small_writer.sync_mtp_kv_from_trunk_col(&mut ws, prompt18[j + 1], j, j as u32)?;
        }
        let expected_bytes = small_writer.state_serialized_bytes(&ws, Some(17))?;
        let mut stream = Vec::with_capacity(expected_bytes);
        let written = small_writer.write_state(&ws, Some(17), &mut stream)?;
        assert_eq!(written, expected_bytes);

        let mut same_cap_reader = Qwen4Runner::new_boxed(cfg.clone(), 18, KvPrecision::F32)?;
        let mut wr_same = SyntheticQwen4Weights::new(cfg.clone());
        assert_eq!(
            same_cap_reader.read_state(&mut wr_same, &mut Cursor::new(&stream))?,
            18
        );
        let mut rewritten = Vec::new();
        same_cap_reader.write_state(&wr_same, Some(0), &mut rewritten)?;
        assert_eq!(rewritten, stream);

        let mut grown_reader = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let mut wr_grown = SyntheticQwen4Weights::new(cfg.clone());
        assert_eq!(
            grown_reader.read_state(&mut wr_grown, &mut Cursor::new(&stream))?,
            18
        );
        grown_reader.sync_mtp_kv_from_trunk_col(&mut wr_grown, tail[0], 0, 17)?;
        let grown_logits = grown_reader.forward_columns(&mut wr_grown, &tail)?.to_vec();
        for j in 0..tail.len() - 1 {
            grown_reader.sync_mtp_kv_from_trunk_col(
                &mut wr_grown,
                tail[j + 1],
                j,
                (18 + j) as u32,
            )?;
        }

        let mut full_prompt = prompt18.clone();
        full_prompt.extend_from_slice(&tail);
        let mut cold = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let mut wc = SyntheticQwen4Weights::new(cfg.clone());
        let cold_logits = cold.forward_columns(&mut wc, &full_prompt)?.to_vec();
        for j in 0..full_prompt.len() - 1 {
            cold.sync_mtp_kv_from_trunk_col(&mut wc, full_prompt[j + 1], j, j as u32)?;
        }
        assert_eq!(grown_logits, cold_logits);
        let grown_draft = grown_reader.forward_mtp_draft_from_trunk_col(
            &mut wr_grown,
            tail[tail.len() - 1],
            tail.len() - 1,
            21,
        )?;
        let cold_draft = cold.forward_mtp_draft_from_trunk_col(
            &mut wc,
            tail[tail.len() - 1],
            full_prompt.len() - 1,
            21,
        )?;
        assert_eq!(grown_draft, cold_draft);
        let (grown_tokens, grown_digests) =
            greedy_run(&mut grown_reader, &mut wr_grown, &grown_logits, 8, vocab)?;
        let (cold_tokens, cold_digests) = greedy_run(&mut cold, &mut wc, &cold_logits, 8, vocab)?;
        assert_eq!(grown_tokens, cold_tokens);
        assert_eq!(grown_digests, cold_digests);
        Ok(())
    }

    #[test]
    fn qwen4_state_guards_reject_corruption_and_reset_cleanly() -> TestResult {
        let cfg = tiny_qwen4_config()?;
        let mut writer = Qwen4Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
        let mut w = SyntheticQwen4Weights::new(cfg.clone());
        let prompt: Vec<u32> = (0..6u32).map(|i| (i * 7 % 60) + 1).collect();
        let _ = writer.forward_columns(&mut w, &prompt)?;
        let mut stream = Vec::new();
        writer.write_state(&w, None, &mut stream)?;

        let seal = |mut stream: Vec<u8>| {
            let payload_end = stream.len() - 20;
            let checksum = fnv1a64(&stream[..payload_end]);
            stream[payload_end + 12..payload_end + 20].copy_from_slice(&checksum.to_le_bytes());
            stream
        };

        // Header truncation leaves the pre-existing conversation untouched; mid-payload cuts
        // reset the half-written conversation clean.
        for (cut, expect_len) in [(10usize, 1usize), (stream.len() / 2, 0)] {
            let mut reader = Qwen4Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
            let mut r = SyntheticQwen4Weights::new(cfg.clone());
            let _ = reader.forward_columns(&mut r, &[9])?;
            assert!(
                reader
                    .read_state(&mut r, &mut Cursor::new(&stream[..cut]))
                    .is_err()
            );
            assert_eq!(
                reader.cache().seq_len(),
                expect_len,
                "cut at {cut} leaves expected length {expect_len}"
            );
            assert!(!reader.cache().is_poisoned());
        }
        let mut flipped = stream.clone();
        let mid = flipped.len() * 3 / 4;
        flipped[mid] ^= 0x02;
        let mut reader = Qwen4Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
        let mut r = SyntheticQwen4Weights::new(cfg.clone());
        let _ = reader.forward_columns(&mut r, &[9])?;
        assert!(
            reader
                .read_state(&mut r, &mut Cursor::new(&flipped))
                .is_err()
        );
        assert_eq!(reader.cache().seq_len(), 0);

        // A NaN in the PLE conv history with a resealed trailer is rejected.
        let mut nan_stream = stream.clone();
        // The PLE block sits after the layer states: patch near its tail instead of guessing
        // an offset — flip a late payload byte to NaN and recompute the seal.
        let nan_offset = nan_stream.len() - 20 - 8;
        nan_stream[nan_offset..nan_offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        let nan_stream = seal(nan_stream);
        let mut reader = Qwen4Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
        let mut r = SyntheticQwen4Weights::new(cfg.clone());
        let _ = reader.forward_columns(&mut r, &[9])?;
        assert!(
            reader
                .read_state(&mut r, &mut Cursor::new(&nan_stream))
                .is_err(),
            "a NaN payload value is rejected even with a valid checksum"
        );
        assert_eq!(reader.cache().seq_len(), 0);

        // Zero or oversized sequence lengths and wrong magics fail before mutating the bound conversation.
        let seq_len_offset = find_u64(&stream, prompt.len() as u64).ok_or("seq_len offset")?;
        for bad_len in [0_u64, 65_u64] {
            let mut bad = stream.clone();
            bad[seq_len_offset..seq_len_offset + 8].copy_from_slice(&bad_len.to_le_bytes());
            let bad = seal(bad);
            let mut reader = Qwen4Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
            let mut r = SyntheticQwen4Weights::new(cfg.clone());
            let _ = reader.forward_columns(&mut r, &[9, 10])?;
            assert!(reader.read_state(&mut r, &mut Cursor::new(&bad)).is_err());
            assert_eq!(reader.cache().seq_len(), 2);
        }

        // Wrong architecture tag and cross-kind magic (`FWEC` vs `FWES`) fail without touching state.
        let mut other_arch = stream.clone();
        other_arch[8] ^= 0xff;
        let mut reader = Qwen4Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
        let mut r = SyntheticQwen4Weights::new(cfg.clone());
        let _ = reader.forward_columns(&mut r, &[9])?;
        assert!(
            reader
                .read_state(&mut r, &mut Cursor::new(&other_arch))
                .is_err()
        );
        assert_eq!(reader.cache().seq_len(), 1);
        let ckpt = writer.capture_checkpoint(&w, Some(prompt.len() - 1))?;
        let mut ckpt_stream = Vec::new();
        writer.write_checkpoint(&w, &ckpt, &mut ckpt_stream)?;
        assert_eq!(&ckpt_stream[..4], &state_io::CHECKPOINT_MAGIC);
        assert!(
            reader
                .read_state(&mut r, &mut Cursor::new(&ckpt_stream))
                .is_err()
        );
        assert_eq!(reader.cache().seq_len(), 1);
        assert!(
            reader
                .read_checkpoint(&r, &mut Cursor::new(&stream))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn qwen4_checkpoints_stream_rebind_across_runners_and_reject_bad_positions() -> TestResult {
        let cfg = tiny_qwen4_config()?;
        let mut writer = Qwen4Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
        let mut w = SyntheticQwen4Weights::new(cfg.clone());
        let prompt: Vec<u32> = (0..6u32).map(|i| (i * 7 % 60) + 1).collect();
        let _ = writer.forward_columns(&mut w, &prompt)?;
        let checkpoint: Qwen4Checkpoint = writer.capture_checkpoint(&w, Some(prompt.len() - 1))?;
        assert!(checkpoint.data.last_trunk_hidden.is_some());
        let mut stream = Vec::new();
        writer.write_checkpoint(&w, &checkpoint, &mut stream)?;

        let mut reader = Qwen4Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
        let mut r = SyntheticQwen4Weights::new(cfg.clone());
        // Advance and reset `reader` before replaying `prompt` so `reader`'s write-epoch
        // stamps (`epoch >= 2`) differ numerically from `writer`'s (`epoch == 1`).
        let _ = reader.forward_columns(&mut r, &[1, 2])?;
        reader.reset(&mut r)?;
        let _ = reader.forward_columns(&mut r, &prompt)?;

        // `read_checkpoint` must enforce `finish_trailer()` (checksum and trailing bytes).
        let mut bad_crc = stream.clone();
        if let Some(last) = bad_crc.last_mut() {
            *last ^= 0x01;
        }
        assert!(
            reader
                .read_checkpoint(&r, &mut Cursor::new(&bad_crc))
                .is_err()
        );
        let mut trailing = stream.clone();
        trailing.push(0);
        assert!(
            reader
                .read_checkpoint(&r, &mut Cursor::new(&trailing))
                .is_err()
        );

        let restored = reader.read_checkpoint(&r, &mut Cursor::new(&stream))?;
        assert_eq!(Qwen4Runner::checkpoint_position(&restored), prompt.len());
        let _ = reader.forward_columns(&mut r, &[11, 13])?;
        reader.restore_checkpoint(&mut r, &restored)?;
        assert_eq!(reader.cache().seq_len(), prompt.len());

        // Foreign `cache_id` is rejected; `rebind_checkpoint` updates BOTH `cache_id` and
        // `trunk_stamp` to `reader`'s own epoch so `restore_checkpoint` succeeds.
        assert!(reader.restore_checkpoint(&mut r, &checkpoint).is_err());
        let rebound = reader.rebind_checkpoint(&r, &checkpoint)?;
        assert_eq!(Qwen4Runner::checkpoint_position(&rebound), prompt.len());
        let _ = reader.forward_columns(&mut r, &[17, 19])?;
        reader.restore_checkpoint(&mut r, &rebound)?;
        assert_eq!(reader.cache().seq_len(), prompt.len());

        let mut short = Qwen4Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
        let mut ws = SyntheticQwen4Weights::new(cfg.clone());
        let _ = short.forward_columns(&mut ws, &[3])?;
        assert!(short.rebind_checkpoint(&ws, &checkpoint).is_err());
        Ok(())
    }
}
