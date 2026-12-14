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

use fwe_core::attention::{
    AttentionError, KvPrecision, prepare_k_step, prepare_qkv_step, sparse_gqa_decode_step,
};
use fwe_core::config::LayerKind;
use fwe_core::gdn::{GdnDecayConvention, GdnError, GdnHeadMapping, GdnLayerState};
use fwe_core::ops::{
    GdnOutputGateAct, MathError, RmsNormConvention, grouped_rms_norm_with_convention,
    rms_norm_with_convention,
};
use fwe_core::qwen4::{
    PleState, QsaIndexerCache, Qwen4Config, Qwen4Error, hc_apply_gates_and_mean,
    hc_combine_in_place, hc_compute_inject_alpha, hc_init_streams, hc_scale_and_silu_in_place,
    moe_route_top_k, ple_build_ngram_window, ple_compute_row_indices, ple_gate_conv_and_inject,
};
use fwe_core::rope::{MropePosition, RopeError, RopeTable};
use fwe_core::tensor::MAX_BATCH_COLUMNS;

use crate::cache::{CacheError, LayerKvBuffer};

static NEXT_QWEN4_CACHE_ID: AtomicU64 = AtomicU64::new(1);

/// Per-layer recurrent/KV/indexer slot for a `Qwen4Cache`.
#[derive(Debug, Clone)]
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
                    let kv = LayerKvBuffer::new(config.attention(), max_seq_len, kv_precision)?;
                    let indexer = QsaIndexerCache::new_boxed(config.indexer(), max_seq_len)?;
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
                Some(LayerKvBuffer::new(
                    config.attention(),
                    max_seq_len,
                    kv_precision,
                )?),
                Some(QsaIndexerCache::new_boxed(config.indexer(), max_seq_len)?),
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
        }))
    }

    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[must_use]
    pub fn mtp_seq_len(&self) -> usize {
        self.mtp_kv.as_ref().map_or(0, LayerKvBuffer::seq_len)
    }

    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    #[must_use]
    pub const fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Resets all layer states, PLE state, and MTP caches without reallocating.
    pub fn reset(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.seq_len = 0;
        self.poisoned = false;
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

    /// Rolls back the MTP KV and Indexer caches to `new_seq_len`.
    pub fn rollback_mtp_to(&mut self, new_seq_len: usize) -> Result<(), Qwen4RunnerError> {
        if self.poisoned {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        let (Some(kv), Some(idx)) = (self.mtp_kv.as_mut(), self.mtp_indexer.as_mut()) else {
            return Err(Qwen4RunnerError::MtpNotSupported);
        };
        if kv.seq_len() != idx.seq_len() {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        if new_seq_len > kv.seq_len() {
            return Err(Qwen4RunnerError::InvalidRollback {
                target: new_seq_len,
                current: kv.seq_len(),
            });
        }
        let prev_len = kv.seq_len();
        kv.rollback_to(new_seq_len)?;
        idx.truncate_to(new_seq_len)?;
        if new_seq_len < prev_len {
            self.generation = self.generation.wrapping_add(1);
        }
        Ok(())
    }

    /// Pre-allocates a reusable `Qwen4TrunkSnapshot` buffer on the heap so subsequent
    /// `capture_trunk_snapshot` calls perform zero heap allocations.
    pub fn allocate_trunk_snapshot(&self) -> Result<Box<Qwen4TrunkSnapshot>, Qwen4RunnerError> {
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
        let mut snap = Box::new(Qwen4TrunkSnapshot {
            cache_id: self.cache_id,
            generation: None,
            seq_len: 0,
            mtp_seq_len: self.mtp_kv.as_ref().map(|_| 0),
            last_trunk_col_pos: None,
            last_trunk_hidden: vec![0.0_f32; self.config.hc_dim()].into_boxed_slice(),
            linear_states,
            ple_state,
        });
        if !self.poisoned {
            self.capture_trunk_snapshot(&mut snap)?;
        }
        Ok(snap)
    }

    /// Captures the current trunk + MTP cursor state into a pre-allocated `snapshot`
    /// with zero heap allocations.
    pub fn capture_trunk_snapshot(
        &self,
        snapshot: &mut Qwen4TrunkSnapshot,
    ) -> Result<(), Qwen4RunnerError> {
        if self.poisoned {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        if snapshot.cache_id != self.cache_id {
            return Err(Qwen4RunnerError::SnapshotCacheMismatch);
        }
        let mtp_seq = match (self.mtp_kv.as_ref(), self.mtp_indexer.as_ref()) {
            (Some(kv), Some(idx)) => {
                if kv.seq_len() != idx.seq_len() {
                    return Err(Qwen4RunnerError::CachePoisoned);
                }
                Some(kv.seq_len())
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
        for slot in &self.layers {
            if let Qwen4LayerSlot::Linear(gdn) = slot {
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
        }
        if lin_idx != snapshot.linear_states.len() {
            return Err(Qwen4RunnerError::SnapshotCacheMismatch);
        }

        let mut lin_idx = 0usize;
        for slot in &self.layers {
            if let Qwen4LayerSlot::Linear(gdn) = slot {
                let dst = &mut snapshot.linear_states[lin_idx];
                dst.conv_window.copy_from_slice(gdn.conv_window());
                dst.recurrent_state.copy_from_slice(gdn.recurrent_state());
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
        Ok(())
    }

    /// Convenience helper that allocates and captures a fresh `Qwen4TrunkSnapshot`.
    pub fn snapshot_trunk(&self) -> Result<Box<Qwen4TrunkSnapshot>, Qwen4RunnerError> {
        if self.poisoned {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        self.allocate_trunk_snapshot()
    }

    /// Atomically restores trunk + MTP state to `snapshot`, bumping `generation` so any
    /// snapshot from a discarded speculative branch is rejected as `StaleSnapshot`.
    pub fn restore_trunk(&mut self, snapshot: &Qwen4TrunkSnapshot) -> Result<(), Qwen4RunnerError> {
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
        for slot in &self.layers {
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
                    if snapshot.seq_len > kv.seq_len() || snapshot.seq_len > indexer.seq_len() {
                        return Err(Qwen4RunnerError::InvalidRollback {
                            target: snapshot.seq_len,
                            current: kv.seq_len().min(indexer.seq_len()),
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
                if target_mtp > kv.seq_len() || target_mtp > idx.seq_len() {
                    return Err(Qwen4RunnerError::InvalidRollback {
                        target: target_mtp,
                        current: kv.seq_len().min(idx.seq_len()),
                    });
                }
            }
            (None, None, None) => {}
            _ => return Err(Qwen4RunnerError::SnapshotCacheMismatch),
        }

        // Poison during mutation; clear only after every layer commits cleanly.
        self.poisoned = true;
        let mut lin_idx = 0usize;
        for slot in &mut self.layers {
            match slot {
                Qwen4LayerSlot::Linear(gdn) => {
                    let saved = &snapshot.linear_states[lin_idx];
                    gdn.restore_state(&saved.conv_window, &saved.recurrent_state)?;
                    lin_idx += 1;
                }
                Qwen4LayerSlot::Full { kv, indexer } => {
                    kv.rollback_to(snapshot.seq_len)?;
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
            kv.rollback_to(target_mtp)?;
            idx.truncate_to(target_mtp)?;
        }
        self.seq_len = snapshot.seq_len;
        self.generation = self.generation.wrapping_add(1);
        self.poisoned = false;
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
        down_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError>;

    fn project_output_hc_up(
        &mut self,
        low_rank: &[f32],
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
            h, hc_dim, lr, hc, conv_dim, val_dim, nv, q_gate_dim, kv_dim, q_dim, idx_q_dim,
            idx_k_dim, n_exp,
        ] {
            k.checked_mul(dim).ok_or_else(ovf)?;
        }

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
            mtp_eh_dim,
        })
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
    qsa_q_norm: Box<[f32]>,
    qsa_gate_col: Box<[f32]>,
    qsa_k_norm: Box<[f32]>,
    qsa_attn_out: Box<[f32]>,
    idx_q: Box<[f32]>,
    idx_k: Box<[f32]>,
    idx_q_norm: Box<[f32]>,
    idx_block_scores: Box<[f32]>,
    idx_block_indices: Box<[usize]>,
    selected_positions: Box<[usize]>,
    attn_scores: Box<[f32]>,
    // MoE scratch
    router_logits: Box<[f32]>,
    expert_indices: Box<[usize]>,
    expert_weights: Box<[f32]>,
    // Final + MTP scratch
    last_trunk_streams: Box<[f32]>,
    last_mtp_streams: Box<[f32]>,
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
            gdn_conv_out: vec![0.0; dims.conv_dim].into_boxed_slice(),
            gdn_out: vec![0.0; k * dims.val_dim].into_boxed_slice(),
            qsa_q_gate: vec![0.0; k * dims.q_gate_dim].into_boxed_slice(),
            qsa_k: vec![0.0; k * dims.kv_dim].into_boxed_slice(),
            qsa_v: vec![0.0; k * dims.kv_dim].into_boxed_slice(),
            qsa_q_norm: vec![0.0; dims.q_dim].into_boxed_slice(),
            qsa_gate_col: vec![0.0; dims.q_dim].into_boxed_slice(),
            qsa_k_norm: vec![0.0; dims.kv_dim].into_boxed_slice(),
            qsa_attn_out: vec![0.0; k * dims.q_dim].into_boxed_slice(),
            idx_q: vec![0.0; k * dims.idx_q_dim].into_boxed_slice(),
            idx_k: vec![0.0; k * dims.idx_k_dim].into_boxed_slice(),
            idx_q_norm: vec![0.0; dims.idx_q_dim].into_boxed_slice(),
            idx_block_scores: vec![0.0; dims.max_blocks].into_boxed_slice(),
            idx_block_indices: vec![0usize; dims.max_blocks].into_boxed_slice(),
            selected_positions: vec![0usize; dims.max_sel].into_boxed_slice(),
            attn_scores: vec![0.0; dims.max_sel].into_boxed_slice(),
            router_logits: vec![0.0; k * dims.n_exp].into_boxed_slice(),
            expert_indices: vec![0usize; dims.top_k].into_boxed_slice(),
            expert_weights: vec![0.0; dims.top_k].into_boxed_slice(),
            last_trunk_streams: vec![0.0; k * dims.hc_dim].into_boxed_slice(),
            last_mtp_streams: vec![0.0; dims.hc_dim].into_boxed_slice(),
            final_hidden: vec![0.0; dims.h].into_boxed_slice(),
            mtp_e_norm: vec![0.0; dims.h].into_boxed_slice(),
            mtp_h_norm: vec![0.0; dims.hc_dim].into_boxed_slice(),
            mtp_eh_concat: vec![0.0; dims.mtp_eh_dim].into_boxed_slice(),
            logits: vec![0.0; vocab_size].into_boxed_slice(),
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
    MtpHead,
}

#[derive(Clone, Copy)]
enum MtpHiddenSource {
    TrunkCol(usize),
    LastMtpStreams,
}

/// Complete heap-allocated Qwen4-35B-A3B forward runner (`K = 1..=32` columns).
#[derive(Debug)]
pub struct Qwen4Runner {
    config: Qwen4Config,
    dims: Qwen4ScratchDims,
    rope: RopeTable,
    cache: Box<Qwen4Cache>,
    scratch: Box<Qwen4Scratch>,
    last_trunk_start_pos: usize,
    last_trunk_k: usize,
    last_mtp_pos: Option<usize>,
}

impl Qwen4Runner {
    /// Allocates a heap-boxed `Qwen4Runner` with zero hot-path allocations.
    pub fn new_boxed(
        config: Qwen4Config,
        max_seq_len: usize,
        kv_precision: KvPrecision,
    ) -> Result<Box<Self>, Qwen4RunnerError> {
        let dims = Qwen4ScratchDims::from_config(&config, max_seq_len)?;
        let rope = RopeTable::from_spec(config.rope());
        let cache = Qwen4Cache::new_boxed(config.clone(), max_seq_len, kv_precision)?;
        let scratch = Qwen4Scratch::new_boxed(dims, config.vocab_size());
        Ok(Box::new(Self {
            config,
            dims,
            rope,
            cache,
            scratch,
            last_trunk_start_pos: 0,
            last_trunk_k: 0,
            last_mtp_pos: None,
        }))
    }

    #[must_use]
    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    #[must_use]
    pub fn cache(&self) -> &Qwen4Cache {
        &self.cache
    }

    #[must_use]
    pub fn mtp_seq_len(&self) -> usize {
        self.cache.mtp_seq_len()
    }

    /// Resets all recurrent, KV, Indexer, PLE, and MTP caches for a new sequence.
    pub fn reset(&mut self) {
        self.cache.reset();
        self.last_trunk_start_pos = 0;
        self.last_trunk_k = 0;
        self.last_mtp_pos = None;
    }

    /// Pre-allocates a reusable trunk snapshot buffer on the heap (capturing the current
    /// trunk + MTP + last-column HC-wide hidden state when the cache is not poisoned).
    pub fn allocate_trunk_snapshot(&self) -> Result<Box<Qwen4TrunkSnapshot>, Qwen4RunnerError> {
        let mut snap = self.cache.allocate_trunk_snapshot()?;
        if !self.cache.is_poisoned() {
            self.capture_trunk_hidden_into(&mut snap);
        }
        Ok(snap)
    }

    /// Captures the current trunk + MTP + last-column HC-wide hidden state into a
    /// pre-allocated snapshot with zero heap allocations.
    pub fn capture_trunk_snapshot(
        &self,
        snapshot: &mut Qwen4TrunkSnapshot,
    ) -> Result<(), Qwen4RunnerError> {
        self.cache.capture_trunk_snapshot(snapshot)?;
        self.capture_trunk_hidden_into(snapshot);
        Ok(())
    }

    /// Allocates and captures a fresh trunk snapshot (including the last trunk column's
    /// HC-wide hidden state so MTP drafting/sync can resume immediately after rollback).
    pub fn snapshot_trunk(&self) -> Result<Box<Qwen4TrunkSnapshot>, Qwen4RunnerError> {
        let mut snap = self.cache.snapshot_trunk()?;
        self.capture_trunk_hidden_into(&mut snap);
        Ok(snap)
    }

    fn capture_trunk_hidden_into(&self, snapshot: &mut Qwen4TrunkSnapshot) {
        if self.last_trunk_k > 0 {
            let hc_dim = self.dims.hc_dim;
            let last_col = self.last_trunk_k - 1;
            snapshot.last_trunk_hidden.copy_from_slice(
                &self.scratch.last_trunk_streams[last_col * hc_dim..(last_col + 1) * hc_dim],
            );
            snapshot.last_trunk_col_pos = self.last_trunk_start_pos.checked_add(last_col);
        } else {
            snapshot.last_trunk_col_pos = None;
        }
    }

    /// Restores trunk + MTP + last-column HC-wide hidden state to `snapshot` and invalidates
    /// discarded-branch snapshots.
    pub fn restore_trunk(&mut self, snapshot: &Qwen4TrunkSnapshot) -> Result<(), Qwen4RunnerError> {
        if let Err(err) = self.cache.restore_trunk(snapshot) {
            if self.cache.is_poisoned() {
                self.last_trunk_start_pos = 0;
                self.last_trunk_k = 0;
                self.last_mtp_pos = None;
            }
            return Err(err);
        }
        if let Some(col_pos) = snapshot.last_trunk_col_pos {
            let hc_dim = self.dims.hc_dim;
            self.scratch.last_trunk_streams[..hc_dim].copy_from_slice(&snapshot.last_trunk_hidden);
            self.last_trunk_start_pos = col_pos;
            self.last_trunk_k = 1;
        } else {
            self.last_trunk_start_pos = 0;
            self.last_trunk_k = 0;
        }
        self.last_mtp_pos = None;
        Ok(())
    }

    /// Rolls back only the MTP KV + Indexer caches to `new_seq_len`.
    pub fn rollback_mtp_to(&mut self, new_seq_len: usize) -> Result<(), Qwen4RunnerError> {
        self.cache.rollback_mtp_to(new_seq_len)?;
        self.last_mtp_pos = None;
        Ok(())
    }

    #[must_use]
    pub fn trunk_position(&self) -> usize {
        self.cache.seq_len()
    }

    #[must_use]
    pub fn has_last_trunk_col(&self, col: usize) -> bool {
        !self.cache.is_poisoned() && col < self.last_trunk_k
    }

    /// Runs `k` tokens (`1..=MAX_BATCH_COLUMNS`) through the Qwen4 trunk and returns logits
    /// for the final token column `k - 1`.
    pub fn forward_columns<W: Qwen4WeightProvider>(
        &mut self,
        weights: &mut W,
        token_ids: &[u32],
    ) -> Result<&[f32], Qwen4RunnerError> {
        let logits = self.forward_prefill_chunk(weights, token_ids, true)?;
        logits.ok_or(Qwen4RunnerError::CachePoisoned)
    }

    /// Runs `k` tokens (`1..=MAX_BATCH_COLUMNS`) through the Qwen4 trunk, optionally skipping
    /// the final `output_hc_*` collapse and `lm_head` projection on intermediate prefill chunks
    /// (or multi-column speculative verification batches where columns are projected lazily via
    /// `project_trunk_col_logits`).
    pub fn forward_prefill_chunk<W: Qwen4WeightProvider>(
        &mut self,
        weights: &mut W,
        token_ids: &[u32],
        compute_last_logits: bool,
    ) -> Result<Option<&[f32]>, Qwen4RunnerError> {
        let k = token_ids.len();
        if k == 0 || k > MAX_BATCH_COLUMNS {
            return Err(Qwen4RunnerError::InvalidBatchColumns {
                actual: k,
                max: MAX_BATCH_COLUMNS,
            });
        }
        if self.cache.is_poisoned() {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        let start_pos = self.cache.seq_len();
        let end_pos = start_pos
            .checked_add(k)
            .ok_or(Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?;
        if end_pos > self.cache.max_seq_len() {
            return Err(Qwen4RunnerError::Cache(CacheError::SequenceFull {
                max_seq_len: self.cache.max_seq_len(),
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
        self.cache.poisoned = true;
        self.last_trunk_start_pos = 0;
        self.last_trunk_k = 0;
        self.last_mtp_pos = None;

        let res = self.forward_columns_inner(weights, token_ids, start_pos, compute_last_logits);
        if res.is_ok() {
            self.cache.seq_len = end_pos;
            self.cache.poisoned = false;
            self.last_trunk_start_pos = start_pos;
            self.last_trunk_k = k;
        }
        res?;
        if compute_last_logits {
            Ok(Some(&self.scratch.logits))
        } else {
            Ok(None)
        }
    }

    /// Projects logits for a single saved trunk column `trunk_col` (`0..last_trunk_k`) using
    /// `last_trunk_streams`, `output_hc_*` collapse, and `lm_head` without mutating any cache.
    pub fn project_trunk_col_logits<W: Qwen4WeightProvider>(
        &mut self,
        weights: &mut W,
        trunk_col: usize,
    ) -> Result<&[f32], Qwen4RunnerError> {
        if self.cache.is_poisoned() {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        if trunk_col >= self.last_trunk_k {
            return Err(Qwen4RunnerError::InvalidBatchColumns {
                actual: trunk_col.saturating_add(1),
                max: self.last_trunk_k,
            });
        }
        self.run_hc_collapse(weights, trunk_col, HcCollapseTarget::TrunkOutput)?;
        weights.project_lm_head(&self.scratch.final_hidden, &mut self.scratch.logits)?;
        Ok(&self.scratch.logits)
    }

    fn forward_columns_inner<W: Qwen4WeightProvider>(
        &mut self,
        weights: &mut W,
        token_ids: &[u32],
        start_pos: usize,
        compute_last_logits: bool,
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

        // 2. Trunk layers `0..num_layers`.
        let num_layers = self.config.num_layers();
        for layer in 0..num_layers {
            if self.config.ple().is_some_and(|p| p.layer_index() == layer) {
                self.run_ple_injection(weights, token_ids, layer)?;
            }

            self.run_hc_mix(weights, layer, HcSublayer::Attention, k)?;
            match self.config.layer_kinds()[layer] {
                LayerKind::LinearAttention => self.run_gdn_mixer(weights, layer, k)?,
                LayerKind::FullAttention => {
                    self.run_qsa_mixer(weights, layer, k, start_pos, false)?;
                }
            }
            for col in 0..k {
                hc_combine_in_place(
                    &mut self.scratch.streams[col * hc_dim..(col + 1) * hc_dim],
                    &self.scratch.hc_alpha[col * hc..(col + 1) * hc],
                    &self.scratch.sublayer_out[col * h..(col + 1) * h],
                )?;
            }

            self.run_hc_mix(weights, layer, HcSublayer::Ffn, k)?;
            self.run_moe_ffn(weights, layer, k)?;
            for col in 0..k {
                hc_combine_in_place(
                    &mut self.scratch.streams[col * hc_dim..(col + 1) * hc_dim],
                    &self.scratch.hc_alpha[col * hc..(col + 1) * hc],
                    &self.scratch.sublayer_out[col * h..(col + 1) * h],
                )?;
            }
        }

        // Preserve pre-collapse HC-wide streams for MTP drafting before final collapse.
        self.scratch.last_trunk_streams[..k * hc_dim]
            .copy_from_slice(&self.scratch.streams[..k * hc_dim]);

        // 3. Final output Hyper-Connection collapse (last column `k - 1` only) -> `lm_head`.
        if compute_last_logits {
            self.run_hc_collapse(weights, k - 1, HcCollapseTarget::TrunkOutput)?;
            weights.project_lm_head(&self.scratch.final_hidden, &mut self.scratch.logits)?;
        }
        Ok(())
    }

    fn run_hc_mix<W: Qwen4WeightProvider>(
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

    fn run_hc_collapse<W: Qwen4WeightProvider>(
        &mut self,
        weights: &mut W,
        stream_col: usize,
        target: HcCollapseTarget,
    ) -> Result<(), Qwen4RunnerError> {
        let hc = self.dims.hc;
        let hc_dim = self.dims.hc_dim;
        let lr = self.dims.lr;
        let eps = self.config.rms_norm_eps();
        let norm_conv = weights.rms_norm_convention();

        {
            let (norm_w, src_streams) = match target {
                HcCollapseTarget::TrunkOutput => (
                    weights.output_hc_norm_weight()?,
                    &self.scratch.last_trunk_streams
                        [stream_col * hc_dim..(stream_col + 1) * hc_dim],
                ),
                HcCollapseTarget::MtpHead => (
                    weights.mtp_hc_head_norm_weight()?,
                    &self.scratch.streams[stream_col * hc_dim..(stream_col + 1) * hc_dim],
                ),
            };
            grouped_rms_norm_with_convention(
                src_streams,
                hc,
                norm_w,
                norm_conv,
                eps,
                &mut self.scratch.normed_streams[..hc_dim],
            )?;
        }
        match target {
            HcCollapseTarget::TrunkOutput => {
                weights.project_output_hc_down(
                    &self.scratch.normed_streams[..hc_dim],
                    &mut self.scratch.hc_down[..lr],
                )?;
            }
            HcCollapseTarget::MtpHead => {
                weights.project_mtp_hc_head_down(
                    &self.scratch.normed_streams[..hc_dim],
                    &mut self.scratch.hc_down[..lr],
                )?;
            }
        }
        hc_scale_and_silu_in_place(&mut self.scratch.hc_down[..lr], hc)?;
        match target {
            HcCollapseTarget::TrunkOutput => {
                weights.project_output_hc_up(
                    &self.scratch.hc_down[..lr],
                    &mut self.scratch.hc_up[..hc_dim],
                )?;
            }
            HcCollapseTarget::MtpHead => {
                weights.project_mtp_hc_head_up(
                    &self.scratch.hc_down[..lr],
                    &mut self.scratch.hc_up[..hc_dim],
                )?;
            }
        }
        hc_apply_gates_and_mean(
            &self.scratch.normed_streams[..hc_dim],
            &self.scratch.hc_up[..hc_dim],
            hc,
            &mut self.scratch.final_hidden,
        )?;
        Ok(())
    }

    fn run_ple_injection<W: Qwen4WeightProvider>(
        &mut self,
        weights: &mut W,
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

        let ple_state = self
            .cache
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
            .cache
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
        }
        Ok(())
    }

    fn run_gdn_mixer<W: Qwen4WeightProvider>(
        &mut self,
        weights: &mut W,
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

        let conv_w = weights.linear_conv1d_weight(layer)?;
        let a_param = weights.linear_a_param(layer)?;
        let dt_bias = weights.linear_dt_bias(layer)?;
        let norm_w = weights.linear_norm_weight(layer)?;

        let Qwen4LayerSlot::Linear(ref mut gdn) = self.cache.layers[layer] else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        for col in 0..k {
            gdn.causal_conv1d_step_silu(
                &self.scratch.gdn_qkv[col * conv_dim..(col + 1) * conv_dim],
                conv_w,
                &mut self.scratch.gdn_conv_out,
            )?;
            gdn.recurrent_step_with_gate_act(
                &self.scratch.gdn_conv_out,
                &self.scratch.gdn_z[col * val_dim..(col + 1) * val_dim],
                &self.scratch.gdn_alpha[col * nv..(col + 1) * nv],
                &self.scratch.gdn_beta[col * nv..(col + 1) * nv],
                a_param,
                dt_bias,
                decay_conv,
                head_map,
                GdnOutputGateAct::Sigmoid,
                norm_w,
                eps,
                &mut self.scratch.gdn_out[col * val_dim..(col + 1) * val_dim],
            )?;
        }

        weights.project_linear_out(
            layer,
            &self.scratch.gdn_out[..k * val_dim],
            k,
            &mut self.scratch.sublayer_out[..k * h],
        )?;
        Ok(())
    }

    fn run_qsa_mixer<W: Qwen4WeightProvider>(
        &mut self,
        weights: &mut W,
        layer: usize,
        k: usize,
        start_pos: usize,
        is_mtp: bool,
    ) -> Result<(), Qwen4RunnerError> {
        let h = self.dims.h;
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

        let q_norm_w = weights.qsa_q_norm_weight(layer)?;
        let k_norm_w = weights.qsa_k_norm_weight(layer)?;
        let idx_q_norm_w = weights.indexer_q_norm_weight(layer)?;
        let idx_k_norm_w = weights.indexer_k_norm_weight(layer)?;

        let (kv_buf, idx_cache) = if is_mtp {
            let kv = self
                .cache
                .mtp_kv
                .as_mut()
                .ok_or(Qwen4RunnerError::MtpNotSupported)?;
            let idx = self
                .cache
                .mtp_indexer
                .as_mut()
                .ok_or(Qwen4RunnerError::MtpNotSupported)?;
            (kv, idx)
        } else {
            let Qwen4LayerSlot::Full {
                ref mut kv,
                ref mut indexer,
            } = self.cache.layers[layer]
            else {
                return Err(Qwen4RunnerError::LayerKindMismatch { layer });
            };
            (kv, indexer)
        };

        for col in 0..k {
            let pos = MropePosition::text(
                u32::try_from(start_pos + col)
                    .map_err(|_| Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?,
            );

            let raw_idx_q = &self.scratch.idx_q[col * idx_q_dim..(col + 1) * idx_q_dim];
            for ih in 0..idx_heads {
                let dst = &mut self.scratch.idx_q_norm[ih * idx_hd..(ih + 1) * idx_hd];
                rms_norm_with_convention(
                    &raw_idx_q[ih * idx_hd..(ih + 1) * idx_hd],
                    idx_q_norm_w,
                    norm_conv,
                    eps,
                    dst,
                )?;
                self.rope.apply_head_in_place(dst, pos)?;
            }
            idx_cache.append_raw_k_and_pool(
                &self.scratch.idx_k[col * idx_hd..(col + 1) * idx_hd],
                idx_k_norm_w,
                norm_conv,
                eps,
                &self.rope,
                pos,
            )?;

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
                &mut self.scratch.qsa_q_norm,
                Some(&mut self.scratch.qsa_gate_col),
                &mut self.scratch.qsa_k_norm,
            )?;
            kv_buf.append_token(
                &self.scratch.qsa_k_norm,
                &self.scratch.qsa_v[col * kv_dim..(col + 1) * kv_dim],
            )?;

            let n_sel = idx_cache.select_visible_positions(
                &self.scratch.idx_q_norm,
                &mut self.scratch.idx_block_scores,
                &mut self.scratch.idx_block_indices,
                &mut self.scratch.selected_positions,
            )?;
            let kv_view = kv_buf.as_view()?;
            sparse_gqa_decode_step(
                attn,
                &self.scratch.qsa_q_norm,
                Some(&self.scratch.qsa_gate_col),
                kv_view,
                &self.scratch.selected_positions[..n_sel],
                &mut self.scratch.attn_scores,
                &mut self.scratch.qsa_attn_out[col * q_dim..(col + 1) * q_dim],
            )?;
        }

        weights.project_qsa_out(
            layer,
            &self.scratch.qsa_attn_out[..k * q_dim],
            k,
            &mut self.scratch.sublayer_out[..k * h],
        )?;
        Ok(())
    }

    fn run_moe_ffn<W: Qwen4WeightProvider>(
        &mut self,
        weights: &mut W,
        layer: usize,
        k: usize,
    ) -> Result<(), Qwen4RunnerError> {
        let h = self.dims.h;
        let n_exp = self.dims.n_exp;
        let top_k = self.dims.top_k;

        weights.project_moe_router(
            layer,
            &self.scratch.mixed_x[..k * h],
            k,
            &mut self.scratch.router_logits[..k * n_exp],
        )?;

        for col in 0..k {
            moe_route_top_k(
                &self.scratch.router_logits[col * n_exp..(col + 1) * n_exp],
                top_k,
                &mut self.scratch.expert_indices,
                &mut self.scratch.expert_weights,
            )?;
            weights.execute_moe_routed_experts(
                layer,
                &self.scratch.mixed_x[col * h..(col + 1) * h],
                &self.scratch.expert_indices,
                &self.scratch.expert_weights,
                &mut self.scratch.sublayer_out[col * h..(col + 1) * h],
            )?;
        }

        weights.add_moe_shared_expert(
            layer,
            &self.scratch.mixed_x[..k * h],
            k,
            &mut self.scratch.sublayer_out[..k * h],
        )?;
        Ok(())
    }

    /// Populates one token of MTP KV + Indexer cache from saved trunk column `trunk_col` and
    /// `next_token_id` without computing MoE/logits (for fast prompt sync).
    ///
    /// Requires the absolute trunk position (`last_trunk_start_pos + trunk_col`) to match the
    /// current `mtp_seq_len()` so MTP RoPE positions and KV history remain strictly aligned.
    pub fn sync_mtp_kv_from_trunk_col<W: Qwen4WeightProvider>(
        &mut self,
        weights: &mut W,
        trunk_col: usize,
        next_token_id: u32,
    ) -> Result<(), Qwen4RunnerError> {
        let mtp_pos =
            self.validate_mtp_preconditions(MtpHiddenSource::TrunkCol(trunk_col), next_token_id)?;
        self.last_mtp_pos = None;
        let res = self.sync_mtp_kv_inner(weights, trunk_col, next_token_id, mtp_pos);
        if res.is_err() {
            self.rollback_mtp_best_effort(mtp_pos);
        }
        res
    }

    fn sync_mtp_kv_inner<W: Qwen4WeightProvider>(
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

        let k_norm_w = weights.qsa_k_norm_weight(mtp_layer)?;
        let idx_k_norm_w = weights.indexer_k_norm_weight(mtp_layer)?;
        let pos = MropePosition::text(
            u32::try_from(mtp_pos)
                .map_err(|_| Qwen4RunnerError::Cache(CacheError::CapacityOverflow))?,
        );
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
        let kv = self
            .cache
            .mtp_kv
            .as_mut()
            .ok_or(Qwen4RunnerError::MtpNotSupported)?;
        let idx = self
            .cache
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
        kv.append_token(&self.scratch.qsa_k_norm, &self.scratch.qsa_v[..kv_dim])?;
        Ok(())
    }

    /// Runs the Qwen4 MTP draft layer (`blk.{num_layers}`) using the saved pre-collapse HC-wide
    /// trunk streams from column `trunk_col` (`0..last_trunk_k`) and `draft_token_id`.
    pub fn forward_mtp_draft_from_trunk_col<W: Qwen4WeightProvider>(
        &mut self,
        weights: &mut W,
        trunk_col: usize,
        draft_token_id: u32,
    ) -> Result<&[f32], Qwen4RunnerError> {
        self.forward_mtp_draft(
            weights,
            MtpHiddenSource::TrunkCol(trunk_col),
            draft_token_id,
        )
    }

    /// Runs a chained speculative MTP draft step using the previous MTP step's HC-wide residual
    /// streams and `draft_token_id`.
    pub fn forward_mtp_draft_from_mtp_hidden<W: Qwen4WeightProvider>(
        &mut self,
        weights: &mut W,
        draft_token_id: u32,
    ) -> Result<&[f32], Qwen4RunnerError> {
        self.forward_mtp_draft(weights, MtpHiddenSource::LastMtpStreams, draft_token_id)
    }

    fn validate_mtp_preconditions(
        &self,
        source: MtpHiddenSource,
        token_id: u32,
    ) -> Result<usize, Qwen4RunnerError> {
        if self.config.mtp().num_hidden_layers() == 0 {
            return Err(Qwen4RunnerError::MtpNotSupported);
        }
        if self.cache.is_poisoned() {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        if (token_id as usize) >= self.config.vocab_size() {
            return Err(Qwen4RunnerError::InvalidTokenId {
                token_id,
                vocab_size: self.config.vocab_size(),
            });
        }
        let kv_len = self
            .cache
            .mtp_kv
            .as_ref()
            .ok_or(Qwen4RunnerError::MtpNotSupported)?
            .seq_len();
        let idx_len = self
            .cache
            .mtp_indexer
            .as_ref()
            .ok_or(Qwen4RunnerError::MtpNotSupported)?
            .seq_len();
        if kv_len != idx_len {
            return Err(Qwen4RunnerError::CachePoisoned);
        }
        if kv_len >= self.cache.max_seq_len() {
            return Err(Qwen4RunnerError::Cache(CacheError::SequenceFull {
                max_seq_len: self.cache.max_seq_len(),
            }));
        }
        match source {
            MtpHiddenSource::TrunkCol(trunk_col) => {
                if trunk_col >= self.last_trunk_k {
                    return Err(Qwen4RunnerError::InvalidBatchColumns {
                        actual: trunk_col.saturating_add(1),
                        max: self.last_trunk_k,
                    });
                }
                let abs_pos = self
                    .last_trunk_start_pos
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
                    .last_mtp_pos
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
        Ok(kv_len)
    }

    fn rollback_mtp_best_effort(&mut self, mtp_pos: usize) {
        if let Some(ref mut kv) = self.cache.mtp_kv
            && kv.seq_len() > mtp_pos
        {
            let _ = kv.rollback_to(mtp_pos);
        }
        if let Some(ref mut idx) = self.cache.mtp_indexer
            && idx.seq_len() > mtp_pos
        {
            let _ = idx.truncate_to(mtp_pos);
        }
    }

    fn prepare_mtp_input_streams<W: Qwen4WeightProvider>(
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
                    &self.scratch.last_trunk_streams[col * hc_dim..(col + 1) * hc_dim]
                }
                MtpHiddenSource::LastMtpStreams => &self.scratch.last_mtp_streams[..hc_dim],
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

    fn forward_mtp_draft<W: Qwen4WeightProvider>(
        &mut self,
        weights: &mut W,
        source: MtpHiddenSource,
        draft_token_id: u32,
    ) -> Result<&[f32], Qwen4RunnerError> {
        let mtp_pos = self.validate_mtp_preconditions(source, draft_token_id)?;
        let res = self.forward_mtp_draft_inner(weights, source, draft_token_id, mtp_pos);
        if res.is_err() {
            self.rollback_mtp_best_effort(mtp_pos);
            self.last_mtp_pos = None;
        }
        res?;
        Ok(&self.scratch.logits)
    }

    fn forward_mtp_draft_inner<W: Qwen4WeightProvider>(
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
        hc_combine_in_place(
            &mut self.scratch.streams[..hc_dim],
            &self.scratch.hc_alpha[..hc],
            &self.scratch.sublayer_out[..h],
        )?;

        self.run_hc_mix(weights, mtp_layer, HcSublayer::Ffn, 1)?;
        self.run_moe_ffn(weights, mtp_layer, 1)?;
        hc_combine_in_place(
            &mut self.scratch.streams[..hc_dim],
            &self.scratch.hc_alpha[..hc],
            &self.scratch.sublayer_out[..h],
        )?;
        self.scratch
            .last_mtp_streams
            .copy_from_slice(&self.scratch.streams[..hc_dim]);
        self.last_mtp_pos = Some(mtp_pos);

        self.run_hc_collapse(weights, 0, HcCollapseTarget::MtpHead)?;
        weights.project_lm_head(&self.scratch.final_hidden, &mut self.scratch.logits)?;
        Ok(())
    }
}

/// Errors returned by `Qwen4Runner` and `Qwen4Cache`.
#[derive(Debug)]
pub enum Qwen4RunnerError {
    InvalidBatchColumns { actual: usize, max: usize },
    InvalidTokenId { token_id: u32, vocab_size: usize },
    LayerKindMismatch { layer: usize },
    MissingPleState,
    MtpNotSupported,
    MtpHiddenUnavailable,
    MtpPositionMismatch { expected: usize, actual: usize },
    CachePoisoned,
    SnapshotCacheMismatch,
    StaleSnapshot,
    InvalidRollback { target: usize, current: usize },
    Backend(String),
    Cache(CacheError),
    Qwen4(Qwen4Error),
    Gdn(GdnError),
    Attention(AttentionError),
    Math(MathError),
    Rope(RopeError),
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
            Self::InvalidRollback { target, current } => {
                write!(f, "cannot roll back Qwen4Cache from {current} to {target}")
            }
            Self::Backend(msg) => write!(f, "Qwen4 weight backend error: {msg}"),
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
    struct SyntheticQwen4Weights {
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
    }

    impl SyntheticQwen4Weights {
        fn new(cfg: Qwen4Config) -> Self {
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
            down_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            Self::det_mat_vec(9001, normed_streams, down_out);
            Ok(())
        }

        fn project_output_hc_up(
            &mut self,
            low_rank: &[f32],
            up_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            Self::det_mat_vec(9002, low_rank, up_out);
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
            logits_out: &mut [f32],
        ) -> Result<(), Qwen4RunnerError> {
            if self.fail_on_lm_head {
                return Err(Qwen4RunnerError::Backend("injected failure".to_owned()));
            }
            Self::det_mat_vec(9999, hidden, logits_out);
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

    fn tiny_qwen4_config() -> Result<Qwen4Config, Qwen4Error> {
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
    fn full_qwen4_35b_a3b_runner_allocates_safely_on_heap_in_debug_mode()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = Qwen4Config::qwen4_35b_a3b()?;
        let runner = Qwen4Runner::new_boxed(cfg, 64, KvPrecision::Q8_0)?;
        assert_eq!(runner.cache().seq_len(), 0);
        assert_eq!(runner.cache().max_seq_len(), 64);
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
                    r_batch.sync_mtp_kv_from_trunk_col(&mut weights, col, tokens[abs_pos + 1])?;
                }
            }
        }
        assert_eq!(r_seq.cache().seq_len(), tokens.len());
        assert_eq!(r_batch.cache().seq_len(), tokens.len());
        assert_eq!(r_batch.mtp_seq_len(), tokens.len() - 1);
        for (i, (&a, &b)) in seq_logits.iter().zip(batch_logits.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "Qwen4 K=3 vs K=1 logit mismatch at {i}: seq={a} batch={b}"
            );
        }

        // Unsynced / out-of-order MTP trunk_col must fail with MtpPositionMismatch without mutating cache.
        assert!(matches!(
            r_seq.forward_mtp_draft_from_trunk_col(&mut weights, 0, 22),
            Err(Qwen4RunnerError::MtpPositionMismatch {
                expected: 0,
                actual: 13
            })
        ));
        assert_eq!(r_seq.mtp_seq_len(), 0);
        // Out-of-order column on synced runner (abs_pos 12 when mtp_seq_len == 13) also rejected.
        assert!(matches!(
            r_batch.sync_mtp_kv_from_trunk_col(&mut weights, 0, 22),
            Err(Qwen4RunnerError::MtpPositionMismatch {
                expected: 13,
                actual: 12
            })
        ));
        assert_eq!(r_batch.mtp_seq_len(), 13);

        // Capture pre-allocated reusable snapshot at trunk=14, mtp=13 (pre-draft).
        let mut snap = r_batch.allocate_trunk_snapshot()?;
        assert_eq!(snap.seq_len(), tokens.len());
        assert_eq!(snap.mtp_seq_len(), Some(tokens.len() - 1));

        // Run chained 2-step MTP drafts (pos 13 from trunk col 1, pos 14 from MTP hidden).
        let mtp1 = r_batch
            .forward_mtp_draft_from_trunk_col(&mut weights, 1, 22)?
            .to_vec();
        let mtp2 = r_batch
            .forward_mtp_draft_from_mtp_hidden(&mut weights, 23)?
            .to_vec();
        assert!(mtp1.iter().all(|v| v.is_finite()));
        assert!(mtp2.iter().all(|v| v.is_finite()));
        assert_eq!(r_batch.mtp_seq_len(), tokens.len() + 1);

        // Verify rollback_mtp_to(13) discards both draft entries and invalidates abandoned
        // MTP-branch snapshots.
        let mtp_branch_snap = r_batch.snapshot_trunk()?;
        r_batch.rollback_mtp_to(tokens.len() - 1)?;
        assert_eq!(r_batch.mtp_seq_len(), tokens.len() - 1);
        assert!(matches!(
            r_batch.forward_mtp_draft_from_mtp_hidden(&mut weights, 23),
            Err(Qwen4RunnerError::MtpHiddenUnavailable)
        ));
        assert!(matches!(
            r_batch.restore_trunk(&mtp_branch_snap),
            Err(Qwen4RunnerError::StaleSnapshot)
        ));
        // Re-capture pre-draft snapshot on the new generation, overwrite last_trunk_streams
        // with speculative trunk tokens, then restore_trunk(&snap) and verify MTP resumes
        // immediately from the restored column 13 hidden state bit-identically!
        r_batch.capture_trunk_snapshot(&mut snap)?;
        let _ = r_batch.forward_columns(&mut weights, &[22, 30])?;
        r_batch.restore_trunk(&snap)?;
        assert_eq!(r_batch.cache().seq_len(), tokens.len());
        assert_eq!(r_batch.mtp_seq_len(), tokens.len() - 1);
        let mtp1_replay = r_batch
            .forward_mtp_draft_from_trunk_col(&mut weights, 0, 22)?
            .to_vec();
        let mtp2_replay = r_batch
            .forward_mtp_draft_from_mtp_hidden(&mut weights, 23)?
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
        r_batch.rollback_mtp_to(tokens.len())?;
        r_batch.capture_trunk_snapshot(&mut snap)?;
        assert_eq!(snap.mtp_seq_len(), Some(tokens.len()));
        let after_spec = r_batch
            .forward_columns(&mut weights, &[22, 30, 31])?
            .to_vec();
        let branch1_snap = r_batch.snapshot_trunk()?;
        assert_eq!(r_batch.cache().seq_len(), tokens.len() + 3);
        // Run an extra speculative MTP draft at pos 14 (from trunk col 0 of [22, 30, 31])
        // to prove restore_trunk also rolls back MTP KV+Indexer from 15 -> 14 and replays identically.
        let mtp_at_14 = r_batch
            .forward_mtp_draft_from_trunk_col(&mut weights, 0, 30)?
            .to_vec();
        assert_eq!(r_batch.mtp_seq_len(), tokens.len() + 1);

        // Restore to `snap`: must roll back BOTH trunk (17 -> 14) and MTP (15 -> 14),
        // AND invalidate `branch1_snap` as StaleSnapshot so divergent branches never corrupt cache!
        r_batch.restore_trunk(&snap)?;
        assert_eq!(r_batch.cache().seq_len(), tokens.len());
        assert_eq!(r_batch.mtp_seq_len(), tokens.len());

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
            .forward_mtp_draft_from_trunk_col(&mut weights, 0, 30)?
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
            r_batch.restore_trunk(&branch1_snap),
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
            r_sync_fast.sync_mtp_kv_from_trunk_col(&mut weights, col, tokens[col + 1])?;
            let _ =
                r_sync_full.forward_mtp_draft_from_trunk_col(&mut weights, col, tokens[col + 1])?;
        }
        let fast_logits = r_sync_fast
            .forward_mtp_draft_from_trunk_col(&mut weights, 3, 22)?
            .to_vec();
        let full_logits = r_sync_full
            .forward_mtp_draft_from_trunk_col(&mut weights, 3, 22)?
            .to_vec();
        for (i, (&a, &b)) in fast_logits.iter().zip(full_logits.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "sync_mtp_kv_from_trunk_col diverged from forward_mtp_draft_from_trunk_col at {i}"
            );
        }

        // Re-capture into the pre-allocated snapshot and verify mid-step error poisoning & recovery.
        r_batch.capture_trunk_snapshot(&mut snap)?;
        weights.fail_on_lm_head = true;
        assert!(matches!(
            r_batch.forward_columns(&mut weights, &[40]),
            Err(Qwen4RunnerError::Backend(_))
        ));
        assert!(r_batch.cache().is_poisoned());
        // Pre-allocating a snapshot buffer while poisoned must leave it uncaptured/stale.
        let uncaptured_snap = r_batch.allocate_trunk_snapshot()?;
        assert!(matches!(
            r_batch.restore_trunk(&uncaptured_snap),
            Err(Qwen4RunnerError::StaleSnapshot)
        ));
        weights.fail_on_lm_head = false;
        assert!(matches!(
            r_batch.forward_columns(&mut weights, &[40]),
            Err(Qwen4RunnerError::CachePoisoned)
        ));
        r_batch.restore_trunk(&snap)?;
        assert!(!r_batch.cache().is_poisoned());
        let ok_after = r_batch.forward_columns(&mut weights, &[40])?;
        assert!(ok_after.iter().all(|v| v.is_finite()));
        Ok(())
    }
}
