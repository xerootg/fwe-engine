//! Zero-allocation K-column Qwen3.8 hybrid transformer forward runner and MTP draft path.
//!
//! Decoupled from concrete weight storage (GGUF, packed bundles, CUDA, FPGA) through the
//! cohesive `Qwen35Weights` trait so CPU-only, CPU+FPGA split, and GPU role-split engines
//! execute the exact same forward topology and exactness checks.

use core::fmt;

use fwe_core::attention::{
    AttentionError, KvCacheView, KvPrecision, gqa_decode_step, prepare_k_step, prepare_qkv_step,
};
use fwe_core::config::{LayerIndex, LayerKind, ModelConfig};
use fwe_core::gdn::{GdnDecayConvention, GdnError, GdnHeadMapping, GdnHostStep, GdnSnapshotOut};
use fwe_core::ops::{
    GdnOutputGateAct, MathError, RmsNormConvention, mtp_fuse_inputs, rms_norm_with_convention,
    swiglu,
};
use fwe_core::rope::{MropePosition, RopeTable};
use fwe_core::tensor::{ColumnBatch, MAX_BATCH_COLUMNS, MAX_DECODE_COLUMNS};

use crate::cache::{
    CacheError, HybridLayerCache, LayerCache, LayerStateSlot, SavedGdnLayer, TrunkSnapshot,
};
use crate::runner::{DraftHead, ModelRunner};
use crate::seq_state::{SeqFamily, SeqState};
use crate::stage_digest::{StageDigest, StageId, fork_fnv1a64_f32};
use crate::state_io::{self, HashingReader, HashingWriter, StateIoError};

/// Exhaustive linear projection operation identifier for Qwen3.8 trunk and MTP layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProjectionOp {
    FullAttnQ(LayerIndex),
    FullAttnK(LayerIndex),
    FullAttnV(LayerIndex),
    FullAttnO(LayerIndex),
    LinearAttnQkv(LayerIndex),
    LinearAttnZ(LayerIndex),
    LinearAttnAlpha(LayerIndex),
    LinearAttnBeta(LayerIndex),
    LinearAttnOut(LayerIndex),
    FfnGate(LayerIndex),
    FfnUp(LayerIndex),
    FfnDown(LayerIndex),
    OutputHead,
    MtpEhProj,
    MtpAttnQ,
    MtpAttnK,
    MtpAttnV,
    MtpAttnO,
    MtpFfnGate,
    MtpFfnUp,
    MtpFfnDown,
    MtpOutputHead,
}

/// Weight and projection provider consumed by `Qwen35Runner`.
///
/// Implementations own device placement (CPU, CUDA, FPGA row splits) and packed weight
/// formats while exposing zero-allocation K-column projections (`input[col * in_dim..]`,
/// `output[col * out_dim..]`).
pub trait Qwen35Weights {
    /// Weight-offset convention for non-gated RMSNorm weights (`Effective` for GGUF/packed,
    /// `ZeroCentered` for raw checkpoints).
    fn norm_convention(&self) -> RmsNormConvention;

    /// Decay storage convention for GDN `a_param` (`NegExpA` for GGUF `ssm_a`, `LogA` for raw).
    fn gdn_decay_convention(&self) -> GdnDecayConvention;

    /// Head mapping from GDN value heads to key/query heads (`Cyclic` for GGUF, `Grouped` for raw).
    fn gdn_head_mapping(&self) -> GdnHeadMapping;

    /// Copies the embedding vector for `token_id` into `out` (`hidden_size`).
    fn embed_token(&mut self, token_id: u32, out: &mut [f32]) -> Result<(), ModelError>;

    /// Executes `output = W * input` across `columns` (`1..=MAX_BATCH_COLUMNS`) stored
    /// column-major (`[col * dim .. (col + 1) * dim]`).
    fn project_linear(
        &mut self,
        op: ProjectionOp,
        columns: ColumnBatch,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), ModelError>;

    fn attn_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError>;
    fn post_attn_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError>;
    fn q_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError>;
    fn k_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError>;
    fn gdn_conv_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError>;
    fn gdn_a_param(&self, layer: LayerIndex) -> Result<&[f32], ModelError>;
    fn gdn_dt_bias(&self, layer: LayerIndex) -> Result<&[f32], ModelError>;
    fn gdn_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError>;
    fn output_norm_weight(&self) -> Result<&[f32], ModelError>;

    fn mtp_enorm_weight(&self) -> Result<&[f32], ModelError>;
    fn mtp_hnorm_weight(&self) -> Result<&[f32], ModelError>;
    fn mtp_attn_norm_weight(&self) -> Result<&[f32], ModelError>;
    fn mtp_post_attn_norm_weight(&self) -> Result<&[f32], ModelError>;
    fn mtp_q_norm_weight(&self) -> Result<&[f32], ModelError>;
    fn mtp_k_norm_weight(&self) -> Result<&[f32], ModelError>;
    fn mtp_shared_head_norm_weight(&self) -> Result<&[f32], ModelError>;

    /// Optional custom FFN hook (e.g. sparse MoE + gated shared expert in `qwen3next` blocks)
    /// executing the entire post-attention FFN block (`ffn_in` -> `ffn_out`, `k * hidden_size`)
    /// in place of the dense SwiGLU `FfnGate`/`FfnUp`/`FfnDown` projections.
    fn try_custom_ffn(
        &mut self,
        _layer: LayerIndex,
        _columns: ColumnBatch,
        _normed_in: &[f32],
        _ffn_out: &mut [f32],
    ) -> Result<bool, ModelError> {
        Ok(false)
    }

    /// Optional custom FFN hook for the NextN MTP draft block when its FFN is a sparse MoE block.
    fn try_custom_mtp_ffn(
        &mut self,
        _columns: ColumnBatch,
        _normed_in: &[f32],
        _ffn_out: &mut [f32],
    ) -> Result<bool, ModelError> {
        Ok(false)
    }

    /// Optional fused accelerator hook executing an entire K-column linear-attention (GDN) mixer
    /// (`qkv`, `z`, `alpha`, `beta`, `Conv1d+SiLU`, `GDN recurrent + fused gated RMSNorm`,
    /// optional device-side snapshot at `snap_col`, and `ssm_out`) in one device-resident pipeline.
    ///
    /// Returns `Ok(true)` if the entire mixer executed on the accelerator (writing `mixer_out`),
    /// or `Ok(false)` to fall back to individual projections plus `try_accel_gdn_step`/host GDN.
    #[allow(clippy::too_many_arguments)]
    fn try_accel_linear_mixer(
        &mut self,
        _layer: LayerIndex,
        _columns: ColumnBatch,
        _normed_in: &[f32],
        _decay_convention: GdnDecayConvention,
        _head_mapping: GdnHeadMapping,
        _rms_norm_eps: f32,
        _snap_col: Option<usize>,
        _mixer_out: &mut [f32],
    ) -> Result<bool, ModelError> {
        Ok(false)
    }

    /// Optional host-accelerated GQA decode hook (e.g. multi-threaded AVX2+FMA Flash-Decoding
    /// over a host-resident `KvCacheView`). Returns `Ok(true)` if `out` was populated, or
    /// `Ok(false)` to fall back to the portable `fwe_core::attention::gqa_decode_step`.
    fn try_host_gqa_decode(
        &mut self,
        _spec: fwe_core::config::AttentionSpec,
        _q_normed: &[f32],
        _gate: Option<&[f32]>,
        _kv_view: KvCacheView<'_>,
        _out: &mut [f32],
    ) -> Result<bool, ModelError> {
        Ok(false)
    }

    /// Optional accelerator hook for a full-attention KV append + gated GQA step.
    ///
    /// Returns `Ok(true)` if the layer's authoritative KV cache and GQA compute ran on the
    /// accelerator (writing `out`), or `Ok(false)` to execute on the host `HybridLayerCache`.
    #[allow(clippy::too_many_arguments)]
    fn try_accel_gqa_step(
        &mut self,
        _layer: LayerIndex,
        _q_normed: &[f32],
        _gate: Option<&[f32]>,
        _k_normed: &[f32],
        _v: &[f32],
        _out: &mut [f32],
    ) -> Result<bool, ModelError> {
        Ok(false)
    }

    /// Optional host-accelerated K-column GDN hook (e.g. multi-threaded AVX2+FMA tiled Conv1d +
    /// recurrent state update over `CpuBackend`). Returns `Ok(true)` if `step` was executed on
    /// the host backend, or `Ok(false)` to fall back to `try_accel_gdn_step` / sequential host GDN.
    fn try_host_gdn_columns(
        &mut self,
        _layer: LayerIndex,
        _step: GdnHostStep<'_>,
    ) -> Result<bool, ModelError> {
        Ok(false)
    }

    /// Optional accelerator hook for causal Conv1d+SiLU, GDN recurrent step, and gated RMSNorm.
    ///
    /// Returns `Ok(true)` if the layer's authoritative GDN state ran on the accelerator
    /// (writing `out`), or `Ok(false)` to execute on the host `GdnLayerState`.
    #[allow(clippy::too_many_arguments)]
    fn try_accel_gdn_step(
        &mut self,
        _layer: LayerIndex,
        _mixed_qkv_in: &[f32],
        _z: &[f32],
        _a: &[f32],
        _b: &[f32],
        _decay_convention: GdnDecayConvention,
        _head_mapping: GdnHeadMapping,
        _rms_norm_eps: f32,
        _out: &mut [f32],
    ) -> Result<bool, ModelError> {
        Ok(false)
    }

    /// Optional fused full-attention `q`/`k`/`v` projection hook for accelerators (executes all
    /// three projections in a single H2D/D2H/stream-sync cycle).
    ///
    /// Returns `Ok(true)` if all three outputs were computed on the accelerator, or `Ok(false)`
    /// to fall back to three separate `project_linear` calls.
    #[allow(clippy::too_many_arguments)]
    fn try_accel_full_attn_qkv(
        &mut self,
        _layer: LayerIndex,
        _columns: ColumnBatch,
        _normed_in: &[f32],
        _q_out: &mut [f32],
        _k_out: &mut [f32],
        _v_out: &mut [f32],
    ) -> Result<bool, ModelError> {
        Ok(false)
    }

    /// Captures a device-side snapshot for one accelerator-resident GDN layer during a K-column pass.
    fn capture_accel_gdn_snapshot(&mut self, _layer: LayerIndex) -> Result<(), ModelError> {
        Ok(())
    }

    /// Restores all accelerator-resident KV cursors to `new_seq_len` and all accelerator-resident
    /// GDN layers from their last captured device-side snapshot.
    fn restore_accel_trunk_snapshot(&mut self, _new_seq_len: usize) -> Result<(), ModelError> {
        Ok(())
    }

    /// Resets all accelerator-resident KV and GDN layer states for a fresh sequence.
    fn reset_accel_state(&mut self) -> Result<(), ModelError> {
        Ok(())
    }

    /// Whether this provider holds single-conversation KV or GDN state on an accelerator,
    /// preventing multi-conversation [`ModelRunner::forward_decode_batch`].
    fn has_accel_state(&self) -> bool;
}

/// Validated pre-computed projection widths derived once with checked arithmetic.
#[derive(Debug, Clone, Copy)]
struct ScratchDims {
    hidden: usize,
    inter: usize,
    q_dim: usize,
    q_proj_dim: usize,
    kv_dim: usize,
    value_dim: usize,
    conv_dim: usize,
    num_v_heads: usize,
    vocab: usize,
}

impl ScratchDims {
    fn from_config(model: &ModelConfig) -> Result<Self, ModelError> {
        let attn = model.attention();
        let q_dim = attn
            .num_attention_heads()
            .checked_mul(attn.head_dim())
            .ok_or(ModelError::CapacityOverflow)?;
        let q_proj_dim = if attn.output_gate() {
            q_dim.checked_mul(2).ok_or(ModelError::CapacityOverflow)?
        } else {
            q_dim
        };
        let kv_dim = attn
            .num_key_value_heads()
            .checked_mul(attn.head_dim())
            .ok_or(ModelError::CapacityOverflow)?;

        let lin = model.linear_attention();
        let key_dim = lin
            .num_key_heads()
            .checked_mul(lin.key_head_dim())
            .ok_or(ModelError::CapacityOverflow)?;
        let value_dim = lin
            .num_value_heads()
            .checked_mul(lin.value_head_dim())
            .ok_or(ModelError::CapacityOverflow)?;
        let conv_dim = key_dim
            .checked_mul(2)
            .and_then(|v| v.checked_add(value_dim))
            .ok_or(ModelError::CapacityOverflow)?;

        Ok(Self {
            hidden: model.hidden_size(),
            inter: model.intermediate_size(),
            q_dim,
            q_proj_dim,
            kv_dim,
            value_dim,
            conv_dim,
            num_v_heads: lin.num_value_heads(),
            vocab: model.vocab_size(),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LogitMode {
    AllColumns,
    LastColumnOnly,
    None,
}

/// Pre-allocated heap-boxed activation scratch sized once for `MAX_BATCH_COLUMNS` and `max_seq_len`.
#[derive(Debug)]
struct ForwardScratch {
    dims: ScratchDims,
    hidden: Vec<f32>,
    normed: Vec<f32>,
    mixer_out: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    q_normed: Vec<f32>,
    q_gate: Vec<f32>,
    k_normed: Vec<f32>,
    attn_out: Vec<f32>,
    attn_scores: Vec<f32>,
    gdn_mixed_in: Vec<f32>,
    gdn_mixed_conv: Vec<f32>,
    gdn_z: Vec<f32>,
    gdn_a: Vec<f32>,
    gdn_b: Vec<f32>,
    gdn_out: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_act: Vec<f32>,
    ffn_down: Vec<f32>,
    mtp_fused: Vec<f32>,
    logits: Vec<f32>,
}

impl ForwardScratch {
    fn new_boxed(model: &ModelConfig, max_seq_len: usize) -> Result<Box<Self>, ModelError> {
        let dims = ScratchDims::from_config(model)?;
        let k_batch = MAX_BATCH_COLUMNS;
        let k_decode = MAX_DECODE_COLUMNS;
        let checked = |a: usize, b: usize| a.checked_mul(b).ok_or(ModelError::CapacityOverflow);

        Ok(Box::new(Self {
            dims,
            hidden: vec![0.0_f32; checked(k_batch, dims.hidden)?],
            normed: vec![0.0_f32; checked(k_batch, dims.hidden)?],
            mixer_out: vec![0.0_f32; checked(k_batch, dims.hidden)?],
            q_proj: vec![0.0_f32; checked(k_batch, dims.q_proj_dim)?],
            k_proj: vec![0.0_f32; checked(k_batch, dims.kv_dim)?],
            v_proj: vec![0.0_f32; checked(k_batch, dims.kv_dim)?],
            q_normed: vec![0.0_f32; dims.q_dim],
            q_gate: vec![0.0_f32; dims.q_dim],
            k_normed: vec![0.0_f32; dims.kv_dim],
            attn_out: vec![0.0_f32; checked(k_batch, dims.q_dim)?],
            attn_scores: vec![0.0_f32; max_seq_len],
            gdn_mixed_in: vec![0.0_f32; checked(k_batch, dims.conv_dim)?],
            gdn_mixed_conv: vec![0.0_f32; checked(k_batch, dims.conv_dim)?],
            gdn_z: vec![0.0_f32; checked(k_batch, dims.value_dim)?],
            gdn_a: vec![0.0_f32; checked(k_batch, dims.num_v_heads)?],
            gdn_b: vec![0.0_f32; checked(k_batch, dims.num_v_heads)?],
            gdn_out: vec![0.0_f32; checked(k_batch, dims.value_dim)?],
            ffn_gate: vec![0.0_f32; checked(k_batch, dims.inter)?],
            ffn_up: vec![0.0_f32; checked(k_batch, dims.inter)?],
            ffn_act: vec![0.0_f32; checked(k_batch, dims.inter)?],
            ffn_down: vec![0.0_f32; checked(k_batch, dims.hidden)?],
            mtp_fused: vec![0.0_f32; checked(2, dims.hidden)?],
            logits: vec![0.0_f32; checked(k_decode, dims.vocab)?],
        }))
    }
}

/// Stateful, zero-allocation Qwen3.8 hybrid transformer runner.
#[derive(Debug)]
pub struct Qwen35Runner {
    config: ModelConfig,
    rope: RopeTable,
    max_seq_len: usize,
    kv_precision: KvPrecision,
    family: SeqFamily,
    allocator: std::sync::Arc<dyn fwe_core::elastic::ElasticAllocator>,
    /// The bound conversation: layer caches plus the hidden columns the next step reads.
    seq: Box<SeqState<HybridLayerCache>>,
    scratch: Box<ForwardScratch>,
    /// Number of valid column-major logit vectors `[0..projected_logit_cols]` currently resident
    /// in `scratch.logits` for the bound sequence (`> 0` only immediately after an all-columns
    /// trunk pass before any swap, restore, reset, or MTP draft).
    projected_logit_cols: usize,
    accel_kv_layers: Vec<bool>,
    accel_gdn_layers: Vec<bool>,
    accel_gdn_snap_pass_seq: Option<u64>,
    stage_digests_enabled: bool,
    stage_digests: Vec<(StageId, u64)>,
}

impl Qwen35Runner {
    /// Allocates the runner, hybrid KV/GDN cache, and K-column scratch buffers on the heap.
    pub fn new_boxed(
        config: ModelConfig,
        max_seq_len: usize,
        kv_precision: KvPrecision,
    ) -> Result<Box<Self>, ModelError> {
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
        config: ModelConfig,
        max_seq_len: usize,
        kv_precision: KvPrecision,
        allocator: std::sync::Arc<dyn fwe_core::elastic::ElasticAllocator>,
    ) -> Result<Box<Self>, ModelError> {
        if config.mtp().num_hidden_layers() > 1 || config.mtp().dedicated_embeddings() {
            return Err(ModelError::UnsupportedMtpConfig);
        }
        let num_layers = config.num_layers();
        let stage_cap = num_layers
            .checked_mul(2)
            .and_then(|n| n.checked_add(4))
            .ok_or(ModelError::CapacityOverflow)?;
        let rope = RopeTable::from_spec(config.rope());
        let family = SeqFamily::unique();
        let seq = Self::allocate_sequence_with_allocator(
            &config,
            max_seq_len,
            kv_precision,
            family,
            &*allocator,
        )?;
        let scratch = ForwardScratch::new_boxed(&config, max_seq_len)?;
        Ok(Box::new(Self {
            config,
            rope,
            max_seq_len,
            kv_precision,
            family,
            allocator,
            seq,
            scratch,
            projected_logit_cols: 0,
            accel_kv_layers: vec![false; num_layers],
            accel_gdn_layers: vec![false; num_layers],
            accel_gdn_snap_pass_seq: None,
            stage_digests_enabled: false,
            stage_digests: Vec::with_capacity(stage_cap),
        }))
    }

    fn allocate_sequence_with_allocator(
        config: &ModelConfig,
        max_seq_len: usize,
        kv_precision: KvPrecision,
        family: SeqFamily,
        allocator: &dyn fwe_core::elastic::ElasticAllocator,
    ) -> Result<Box<SeqState<HybridLayerCache>>, ModelError> {
        let cache = HybridLayerCache::new_boxed_with_allocator(
            config,
            max_seq_len,
            kv_precision,
            allocator,
        )?;
        let hidden = config.hidden_size();
        SeqState::new(family, cache, hidden, MAX_BATCH_COLUMNS, hidden)
            .ok_or(ModelError::CapacityOverflow)
    }

    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Executes one K-column (`1..=MAX_DECODE_COLUMNS`) trunk forward pass and returns
    /// column-major logits for all `tokens.len()` columns (`tokens.len() * vocab_size`) with
    /// zero hot-path heap allocations.
    pub fn forward_all_column_logits<W: Qwen35Weights + ?Sized>(
        &mut self,
        weights: &mut W,
        tokens: &[u32],
    ) -> Result<&[f32], ModelError> {
        let k = tokens.len();
        let d_vocab = self.scratch.dims.vocab;
        self.forward_trunk_impl(
            weights,
            tokens,
            None,
            LogitMode::AllColumns,
            MAX_DECODE_COLUMNS,
        )?;
        Ok(&self.scratch.logits[..k * d_vocab])
    }

    fn forward_trunk_impl<W: Qwen35Weights + ?Sized>(
        &mut self,
        weights: &mut W,
        tokens: &[u32],
        mut snapshot: Option<(&mut TrunkSnapshot, usize)>,
        logit_mode: LogitMode,
        max_cols: usize,
    ) -> Result<(), ModelError> {
        self.stage_digests.clear();
        self.seq.cache().check_healthy()?;
        if tokens.is_empty() || tokens.len() > max_cols {
            return Err(ModelError::InvalidColumnCount {
                actual: tokens.len(),
                max: max_cols,
            });
        }
        let cols = ColumnBatch::new(tokens.len()).map_err(|_| ModelError::InvalidColumnCount {
            actual: tokens.len(),
            max: max_cols,
        })?;
        let k = cols.get();
        if let Some((snap, snap_col)) = snapshot.as_ref() {
            if *snap_col >= k {
                return Err(ModelError::InvalidTrunkColumn {
                    col: *snap_col,
                    available: k,
                });
            }
            if !self.seq.cache().snapshot_matches_cache(snap) {
                return Err(ModelError::Cache(CacheError::InvalidSnapshot));
            }
        }
        let start_pos = self.seq.cache().trunk_position();
        let end_pos = start_pos
            .checked_add(k)
            .ok_or(ModelError::CapacityOverflow)?;
        if end_pos > self.seq.cache().max_seq_len() {
            return Err(ModelError::Cache(CacheError::SequenceFull {
                max_seq_len: self.seq.cache().max_seq_len(),
            }));
        }
        // Validate every RoPE position fits in u32 before mutating any layer state.
        let _ = u32::try_from(end_pos - 1).map_err(|_| ModelError::CapacityOverflow)?;

        let d = self.scratch.dims;
        for &tok in tokens {
            if (tok as usize) >= d.vocab {
                return Err(ModelError::TokenOutOfRange {
                    token_id: tok,
                    vocab_size: d.vocab,
                });
            }
        }

        // 1. Embed all K tokens into scratch.hidden[0..k * d.hidden] before touching layer state
        //    or invalidating any caller snapshot.
        for (c, &tok) in tokens.iter().enumerate() {
            let dst = &mut self.scratch.hidden[c * d.hidden..(c + 1) * d.hidden];
            weights.embed_token(tok, dst)?;
        }
        if self.stage_digests_enabled {
            self.stage_digests.push((
                StageId::Embed,
                fork_fnv1a64_f32(&self.scratch.hidden[..k * d.hidden]),
            ));
        }

        self.projected_logit_cols = 0;
        self.seq.trunk_mut().clear();
        self.seq.draft_mut().clear();
        if let Some((snap, _)) = snapshot.as_mut() {
            snap.invalidate();
            self.accel_gdn_snap_pass_seq = None;
        }

        // 2. Execute trunk layers; any error during/after state mutation poisons the cache.
        let snap_ref = snapshot.as_mut().map(|(s, col)| (&mut **s, *col));
        if let Err(err) =
            self.run_trunk_layers_and_head(weights, cols, start_pos, snap_ref, logit_mode)
        {
            self.stage_digests.clear();
            self.seq.cache_mut().mark_poisoned();
            self.accel_gdn_snap_pass_seq = None;
            return Err(err);
        }

        self.seq.cache_mut().advance_trunk_position(k)?;
        self.seq.trunk_mut().set_valid(start_pos, k);
        self.projected_logit_cols = match logit_mode {
            LogitMode::AllColumns => k,
            LogitMode::LastColumnOnly | LogitMode::None => 0,
        };
        if let Some((snap, snap_col)) = snapshot {
            snap.finalize(
                self.seq.cache().generation(),
                self.seq.cache().pass_seq(),
                start_pos + snap_col + 1,
                self.seq.cache().mtp_seq_len(),
                snap_col + 1,
            );
            if self.accel_gdn_layers.iter().any(|&a| a) {
                self.accel_gdn_snap_pass_seq = Some(self.seq.cache().pass_seq());
            }
        }
        Ok(())
    }

    fn run_trunk_layers_and_head<W: Qwen35Weights + ?Sized>(
        &mut self,
        weights: &mut W,
        cols: ColumnBatch,
        start_pos: usize,
        mut snapshot: Option<(&mut TrunkSnapshot, usize)>,
        logit_mode: LogitMode,
    ) -> Result<(), ModelError> {
        let k = cols.get();
        let d = self.scratch.dims;
        let eps = self.config.rms_norm_eps();
        let norm_conv = weights.norm_convention();
        let gdn_conv = weights.gdn_decay_convention();
        let gdn_heads = weights.gdn_head_mapping();
        let attn_spec = self.config.attention();
        let mut gdn_layer_idx = 0usize;

        for raw_layer in 0..self.config.num_layers() {
            let layer_idx = self
                .config
                .layer_index(raw_layer)
                .map_err(|_| ModelError::InternalInvariant)?;
            let kind = self
                .config
                .layer_kind(layer_idx)
                .ok_or(ModelError::InternalInvariant)?;

            let attn_norm_w = weights.attn_norm_weight(layer_idx)?;
            for c in 0..k {
                let src = &self.scratch.hidden[c * d.hidden..(c + 1) * d.hidden];
                let dst = &mut self.scratch.normed[c * d.hidden..(c + 1) * d.hidden];
                rms_norm_with_convention(src, attn_norm_w, norm_conv, eps, dst)?;
            }

            let normed_in = &self.scratch.normed[..k * d.hidden];

            match kind {
                LayerKind::LinearAttention => {
                    let snap_col_opt = snapshot.as_ref().map(|(_, col)| *col);
                    let fused_on_accel = weights.try_accel_linear_mixer(
                        layer_idx,
                        cols,
                        normed_in,
                        gdn_conv,
                        gdn_heads,
                        eps,
                        snap_col_opt,
                        &mut self.scratch.mixer_out[..k * d.hidden],
                    )?;
                    if fused_on_accel {
                        if start_pos == 0 {
                            self.accel_gdn_layers[raw_layer] = true;
                        } else if !self.accel_gdn_layers[raw_layer] {
                            return Err(ModelError::InternalInvariant);
                        }
                        gdn_layer_idx += 1;
                    } else {
                        weights.project_linear(
                            ProjectionOp::LinearAttnQkv(layer_idx),
                            cols,
                            normed_in,
                            &mut self.scratch.gdn_mixed_in[..k * d.conv_dim],
                        )?;
                        weights.project_linear(
                            ProjectionOp::LinearAttnZ(layer_idx),
                            cols,
                            normed_in,
                            &mut self.scratch.gdn_z[..k * d.value_dim],
                        )?;
                        weights.project_linear(
                            ProjectionOp::LinearAttnAlpha(layer_idx),
                            cols,
                            normed_in,
                            &mut self.scratch.gdn_a[..k * d.num_v_heads],
                        )?;
                        weights.project_linear(
                            ProjectionOp::LinearAttnBeta(layer_idx),
                            cols,
                            normed_in,
                            &mut self.scratch.gdn_b[..k * d.num_v_heads],
                        )?;

                        let ran_tiled_host = if !self.accel_gdn_layers[raw_layer] {
                            let Some(LayerStateSlot::LinearAttention(gdn_state)) =
                                self.seq.cache_mut().layer_mut(layer_idx)
                            else {
                                return Err(ModelError::InternalInvariant);
                            };
                            let snap_out = match snapshot.as_mut() {
                                Some((snap, snap_col)) => {
                                    let (conv_dst, rec_dst) =
                                        snap.gdn_layer_slices_mut(gdn_layer_idx)?;
                                    Some(GdnSnapshotOut {
                                        col: *snap_col,
                                        conv_window: conv_dst,
                                        recurrent_state: rec_dst,
                                    })
                                }
                                None => None,
                            };
                            weights.try_host_gdn_columns(
                                layer_idx,
                                GdnHostStep {
                                    state: gdn_state,
                                    k,
                                    mixed_qkv_in: &self.scratch.gdn_mixed_in[..k * d.conv_dim],
                                    z: &self.scratch.gdn_z[..k * d.value_dim],
                                    a: &self.scratch.gdn_a[..k * d.num_v_heads],
                                    b: &self.scratch.gdn_b[..k * d.num_v_heads],
                                    decay_convention: gdn_conv,
                                    head_mapping: gdn_heads,
                                    gate_act: GdnOutputGateAct::Silu,
                                    rms_norm_eps: eps,
                                    snapshot: snap_out,
                                    mixed_conv_scratch: &mut self.scratch.gdn_mixed_conv
                                        [..k * d.conv_dim],
                                    output: &mut self.scratch.gdn_out[..k * d.value_dim],
                                },
                            )?
                        } else {
                            false
                        };

                        if !ran_tiled_host {
                            for c in 0..k {
                                let mixed_c = &self.scratch.gdn_mixed_in
                                    [c * d.conv_dim..(c + 1) * d.conv_dim];
                                let z_c =
                                    &self.scratch.gdn_z[c * d.value_dim..(c + 1) * d.value_dim];
                                let a_c =
                                    &self.scratch.gdn_a[c * d.num_v_heads..(c + 1) * d.num_v_heads];
                                let b_c =
                                    &self.scratch.gdn_b[c * d.num_v_heads..(c + 1) * d.num_v_heads];
                                let out_c = &mut self.scratch.gdn_out
                                    [c * d.value_dim..(c + 1) * d.value_dim];

                                let handled_on_accel = weights.try_accel_gdn_step(
                                    layer_idx, mixed_c, z_c, a_c, b_c, gdn_conv, gdn_heads, eps,
                                    out_c,
                                )?;
                                if handled_on_accel {
                                    if start_pos + c == 0 {
                                        self.accel_gdn_layers[raw_layer] = true;
                                    } else if !self.accel_gdn_layers[raw_layer] {
                                        return Err(ModelError::InternalInvariant);
                                    }
                                    if let Some((_, snap_col)) = snapshot.as_ref()
                                        && c == *snap_col
                                    {
                                        weights.capture_accel_gdn_snapshot(layer_idx)?;
                                    }
                                } else {
                                    if self.accel_gdn_layers[raw_layer] {
                                        return Err(ModelError::InternalInvariant);
                                    }
                                    let conv_w = weights.gdn_conv_weight(layer_idx)?;
                                    let a_param = weights.gdn_a_param(layer_idx)?;
                                    let dt_bias = weights.gdn_dt_bias(layer_idx)?;
                                    let gdn_norm_w = weights.gdn_norm_weight(layer_idx)?;
                                    let Some(LayerStateSlot::LinearAttention(gdn_state)) =
                                        self.seq.cache_mut().layer_mut(layer_idx)
                                    else {
                                        return Err(ModelError::InternalInvariant);
                                    };
                                    let conv_buf = &mut self.scratch.gdn_mixed_conv[..d.conv_dim];
                                    gdn_state.causal_conv1d_step_silu(mixed_c, conv_w, conv_buf)?;
                                    gdn_state.recurrent_step(
                                        conv_buf, z_c, a_c, b_c, a_param, dt_bias, gdn_conv,
                                        gdn_heads, gdn_norm_w, eps, out_c,
                                    )?;
                                    if let Some((snap, snap_col)) = snapshot.as_mut()
                                        && c == *snap_col
                                    {
                                        snap.write_gdn_layer(gdn_layer_idx, gdn_state)?;
                                    }
                                }
                            }
                        }
                        gdn_layer_idx += 1;

                        weights.project_linear(
                            ProjectionOp::LinearAttnOut(layer_idx),
                            cols,
                            &self.scratch.gdn_out[..k * d.value_dim],
                            &mut self.scratch.mixer_out[..k * d.hidden],
                        )?;
                    }
                }
                LayerKind::FullAttention => {
                    let fused_qkv = weights.try_accel_full_attn_qkv(
                        layer_idx,
                        cols,
                        normed_in,
                        &mut self.scratch.q_proj[..k * d.q_proj_dim],
                        &mut self.scratch.k_proj[..k * d.kv_dim],
                        &mut self.scratch.v_proj[..k * d.kv_dim],
                    )?;
                    if !fused_qkv {
                        weights.project_linear(
                            ProjectionOp::FullAttnQ(layer_idx),
                            cols,
                            normed_in,
                            &mut self.scratch.q_proj[..k * d.q_proj_dim],
                        )?;
                        weights.project_linear(
                            ProjectionOp::FullAttnK(layer_idx),
                            cols,
                            normed_in,
                            &mut self.scratch.k_proj[..k * d.kv_dim],
                        )?;
                        weights.project_linear(
                            ProjectionOp::FullAttnV(layer_idx),
                            cols,
                            normed_in,
                            &mut self.scratch.v_proj[..k * d.kv_dim],
                        )?;
                    }

                    for c in 0..k {
                        let pos_u32 = (start_pos + c) as u32;
                        let gate_opt = if attn_spec.output_gate() {
                            Some(self.scratch.q_gate.as_mut_slice())
                        } else {
                            None
                        };
                        {
                            let q_norm_w = weights.q_norm_weight(layer_idx)?;
                            let k_norm_w = weights.k_norm_weight(layer_idx)?;
                            prepare_qkv_step(
                                attn_spec,
                                &self.rope,
                                MropePosition::text(pos_u32),
                                &self.scratch.q_proj[c * d.q_proj_dim..(c + 1) * d.q_proj_dim],
                                &self.scratch.k_proj[c * d.kv_dim..(c + 1) * d.kv_dim],
                                q_norm_w,
                                k_norm_w,
                                norm_conv,
                                eps,
                                &mut self.scratch.q_normed,
                                gate_opt,
                                &mut self.scratch.k_normed,
                            )?;
                        }
                        let v_c = &self.scratch.v_proj[c * d.kv_dim..(c + 1) * d.kv_dim];
                        let gate_ref = if attn_spec.output_gate() {
                            Some(self.scratch.q_gate.as_slice())
                        } else {
                            None
                        };
                        let attn_out_c = &mut self.scratch.attn_out[c * d.q_dim..(c + 1) * d.q_dim];

                        let handled_on_accel = weights.try_accel_gqa_step(
                            layer_idx,
                            &self.scratch.q_normed,
                            gate_ref,
                            &self.scratch.k_normed,
                            v_c,
                            attn_out_c,
                        )?;
                        if handled_on_accel {
                            if start_pos + c == 0 {
                                self.accel_kv_layers[raw_layer] = true;
                            } else if !self.accel_kv_layers[raw_layer] {
                                return Err(ModelError::InternalInvariant);
                            }
                        } else {
                            if self.accel_kv_layers[raw_layer] {
                                return Err(ModelError::InternalInvariant);
                            }
                            let Some(LayerStateSlot::FullAttention(kv_buf)) =
                                self.seq.cache_mut().layer_mut(layer_idx)
                            else {
                                return Err(ModelError::InternalInvariant);
                            };
                            kv_buf.append_token(&self.scratch.k_normed, v_c)?;
                            let kv_view = kv_buf.as_view()?;
                            if !weights.try_host_gqa_decode(
                                attn_spec,
                                &self.scratch.q_normed,
                                gate_ref,
                                kv_view,
                                attn_out_c,
                            )? {
                                gqa_decode_step(
                                    attn_spec,
                                    &self.scratch.q_normed,
                                    gate_ref,
                                    kv_view,
                                    &mut self.scratch.attn_scores,
                                    attn_out_c,
                                )?;
                            }
                        }
                    }

                    weights.project_linear(
                        ProjectionOp::FullAttnO(layer_idx),
                        cols,
                        &self.scratch.attn_out[..k * d.q_dim],
                        &mut self.scratch.mixer_out[..k * d.hidden],
                    )?;
                }
            }

            add_in_place(
                &mut self.scratch.hidden[..k * d.hidden],
                &self.scratch.mixer_out[..k * d.hidden],
            )?;
            let layer_u16 = u16::try_from(raw_layer).map_err(|_| ModelError::CapacityOverflow)?;
            if self.stage_digests_enabled {
                self.stage_digests.push((
                    StageId::LayerAttn { layer: layer_u16 },
                    fork_fnv1a64_f32(&self.scratch.hidden[..k * d.hidden]),
                ));
            }

            let post_norm_w = weights.post_attn_norm_weight(layer_idx)?;
            for c in 0..k {
                let src = &self.scratch.hidden[c * d.hidden..(c + 1) * d.hidden];
                let dst = &mut self.scratch.normed[c * d.hidden..(c + 1) * d.hidden];
                rms_norm_with_convention(src, post_norm_w, norm_conv, eps, dst)?;
            }

            let ffn_in = &self.scratch.normed[..k * d.hidden];
            if !weights.try_custom_ffn(
                layer_idx,
                cols,
                ffn_in,
                &mut self.scratch.ffn_down[..k * d.hidden],
            )? {
                weights.project_linear(
                    ProjectionOp::FfnGate(layer_idx),
                    cols,
                    ffn_in,
                    &mut self.scratch.ffn_gate[..k * d.inter],
                )?;
                weights.project_linear(
                    ProjectionOp::FfnUp(layer_idx),
                    cols,
                    ffn_in,
                    &mut self.scratch.ffn_up[..k * d.inter],
                )?;
                swiglu(
                    &self.scratch.ffn_gate[..k * d.inter],
                    &self.scratch.ffn_up[..k * d.inter],
                    &mut self.scratch.ffn_act[..k * d.inter],
                )?;
                weights.project_linear(
                    ProjectionOp::FfnDown(layer_idx),
                    cols,
                    &self.scratch.ffn_act[..k * d.inter],
                    &mut self.scratch.ffn_down[..k * d.hidden],
                )?;
            }

            add_in_place(
                &mut self.scratch.hidden[..k * d.hidden],
                &self.scratch.ffn_down[..k * d.hidden],
            )?;
            if self.stage_digests_enabled {
                self.stage_digests.push((
                    StageId::LayerFfn { layer: layer_u16 },
                    fork_fnv1a64_f32(&self.scratch.hidden[..k * d.hidden]),
                ));
            }
        }

        // Write final output_norm into the sequence's trunk columns so MTP never clobbers it.
        let out_norm_w = weights.output_norm_weight()?;
        for c in 0..k {
            let src = &self.scratch.hidden[c * d.hidden..(c + 1) * d.hidden];
            let dst = &mut self.seq.trunk_mut().buffer_mut()[c * d.hidden..(c + 1) * d.hidden];
            rms_norm_with_convention(src, out_norm_w, norm_conv, eps, dst)?;
        }
        if self.stage_digests_enabled {
            self.stage_digests.push((
                StageId::FinalNorm,
                fork_fnv1a64_f32(&self.seq.trunk().buffer()[..k * d.hidden]),
            ));
        }
        match logit_mode {
            LogitMode::AllColumns => {
                weights.project_linear(
                    ProjectionOp::OutputHead,
                    cols,
                    &self.seq.trunk().buffer()[..k * d.hidden],
                    &mut self.scratch.logits[..k * d.vocab],
                )?;
                if self.stage_digests_enabled {
                    self.stage_digests.push((
                        StageId::Logits,
                        fork_fnv1a64_f32(&self.scratch.logits[..k * d.vocab]),
                    ));
                }
            }
            LogitMode::LastColumnOnly => {
                let one_col = ColumnBatch::new(1).map_err(|_| ModelError::InternalInvariant)?;
                let last_start = (k - 1) * d.hidden;
                weights.project_linear(
                    ProjectionOp::OutputHead,
                    one_col,
                    &self.seq.trunk().buffer()[last_start..last_start + d.hidden],
                    &mut self.scratch.logits[..d.vocab],
                )?;
                if self.stage_digests_enabled {
                    self.stage_digests.push((
                        StageId::Logits,
                        fork_fnv1a64_f32(&self.scratch.logits[..d.vocab]),
                    ));
                }
            }
            LogitMode::None => {}
        }
        Ok(())
    }

    /// Advances `tokens.len()` (`1..=MAX_DECODE_COLUMNS`) distinct conversations by one decode
    /// token each in a single batched trunk and output-head pass.
    fn forward_decode_batch_inner<W: Qwen35Weights + ?Sized>(
        &mut self,
        weights: &mut W,
        other_seqs: &mut [Box<SeqState<HybridLayerCache>>],
        tokens: &[u32],
    ) -> Result<&[f32], ModelError> {
        self.stage_digests.clear();
        let k = tokens.len();
        if k == 0 || k > MAX_DECODE_COLUMNS {
            return Err(ModelError::InvalidColumnCount {
                actual: k,
                max: MAX_DECODE_COLUMNS,
            });
        }
        if other_seqs.len().checked_add(1) != Some(k) {
            return Err(ModelError::DecodeBatchSequenceMismatch {
                seqs: other_seqs.len().saturating_add(1),
                tokens: k,
            });
        }
        if k == 1 {
            let d_vocab = self.scratch.dims.vocab;
            self.forward_trunk_impl(
                weights,
                tokens,
                None,
                LogitMode::LastColumnOnly,
                MAX_BATCH_COLUMNS,
            )?;
            return Ok(&self.scratch.logits[..d_vocab]);
        }
        if self.accel_kv_layers.iter().any(|&a| a)
            || self.accel_gdn_layers.iter().any(|&a| a)
            || weights.has_accel_state()
        {
            return Err(ModelError::SequenceNotSwappable(
                "accelerator-resident layers hold one conversation",
            ));
        }

        let cols = ColumnBatch::new(k).map_err(|_| ModelError::InvalidColumnCount {
            actual: k,
            max: MAX_DECODE_COLUMNS,
        })?;
        let d = self.scratch.dims;
        let mut start_positions = [0usize; MAX_DECODE_COLUMNS];
        let mut start_positions_u32 = [0u32; MAX_DECODE_COLUMNS];
        for (c, &tok) in tokens.iter().enumerate() {
            let seq_ref: &SeqState<HybridLayerCache> = if c == 0 {
                &self.seq
            } else {
                &other_seqs[c - 1]
            };
            if seq_ref.family() != self.family {
                return Err(ModelError::SequenceNotSwappable(
                    "the state was allocated for a runner of another shape",
                ));
            }
            seq_ref.cache().check_healthy()?;
            let start_pos = seq_ref.cache().trunk_position();
            let end_pos = start_pos
                .checked_add(1)
                .ok_or(ModelError::CapacityOverflow)?;
            if end_pos > seq_ref.cache().max_seq_len() {
                return Err(ModelError::Cache(CacheError::SequenceFull {
                    max_seq_len: seq_ref.cache().max_seq_len(),
                }));
            }
            let pos_u32 = u32::try_from(start_pos).map_err(|_| ModelError::CapacityOverflow)?;
            if (tok as usize) >= d.vocab {
                return Err(ModelError::TokenOutOfRange {
                    token_id: tok,
                    vocab_size: d.vocab,
                });
            }
            start_positions[c] = start_pos;
            start_positions_u32[c] = pos_u32;
        }

        for (c, &tok) in tokens.iter().enumerate() {
            let dst = &mut self.scratch.hidden[c * d.hidden..(c + 1) * d.hidden];
            weights.embed_token(tok, dst)?;
        }
        if self.stage_digests_enabled {
            self.stage_digests.push((
                StageId::Embed,
                fork_fnv1a64_f32(&self.scratch.hidden[..k * d.hidden]),
            ));
        }

        self.projected_logit_cols = 0;
        self.seq.trunk_mut().clear();
        self.seq.draft_mut().clear();
        for other in other_seqs.iter_mut() {
            other.trunk_mut().clear();
            other.draft_mut().clear();
        }

        if let Err(err) = self.run_decode_batch_layers_and_head(
            weights,
            other_seqs,
            cols,
            &start_positions_u32[..k],
        ) {
            self.stage_digests.clear();
            self.seq.cache_mut().mark_poisoned();
            for other in other_seqs.iter_mut() {
                other.cache_mut().mark_poisoned();
            }
            return Err(err);
        }

        if let Err(err) = self.seq.cache_mut().advance_trunk_position(1) {
            self.stage_digests.clear();
            self.seq.cache_mut().mark_poisoned();
            for other in other_seqs.iter_mut() {
                other.cache_mut().mark_poisoned();
            }
            return Err(err.into());
        }
        self.seq.trunk_mut().set_valid(start_positions[0], 1);
        for (idx, other) in other_seqs.iter_mut().enumerate() {
            if let Err(err) = other.cache_mut().advance_trunk_position(1) {
                self.stage_digests.clear();
                self.seq.cache_mut().mark_poisoned();
                for seq in other_seqs.iter_mut() {
                    seq.cache_mut().mark_poisoned();
                }
                return Err(err.into());
            }
            other.trunk_mut().set_valid(start_positions[idx + 1], 1);
        }
        Ok(&self.scratch.logits[..k * d.vocab])
    }

    fn run_decode_batch_layers_and_head<W: Qwen35Weights + ?Sized>(
        &mut self,
        weights: &mut W,
        other_seqs: &mut [Box<SeqState<HybridLayerCache>>],
        cols: ColumnBatch,
        start_positions_u32: &[u32],
    ) -> Result<(), ModelError> {
        let k = cols.get();
        let d = self.scratch.dims;
        let eps = self.config.rms_norm_eps();
        let norm_conv = weights.norm_convention();
        let gdn_conv = weights.gdn_decay_convention();
        let gdn_heads = weights.gdn_head_mapping();
        let attn_spec = self.config.attention();

        for raw_layer in 0..self.config.num_layers() {
            let layer_idx = self
                .config
                .layer_index(raw_layer)
                .map_err(|_| ModelError::InternalInvariant)?;
            let kind = self
                .config
                .layer_kind(layer_idx)
                .ok_or(ModelError::InternalInvariant)?;

            let attn_norm_w = weights.attn_norm_weight(layer_idx)?;
            for c in 0..k {
                let src = &self.scratch.hidden[c * d.hidden..(c + 1) * d.hidden];
                let dst = &mut self.scratch.normed[c * d.hidden..(c + 1) * d.hidden];
                rms_norm_with_convention(src, attn_norm_w, norm_conv, eps, dst)?;
            }
            let normed_in = &self.scratch.normed[..k * d.hidden];

            match kind {
                LayerKind::LinearAttention => {
                    weights.project_linear(
                        ProjectionOp::LinearAttnQkv(layer_idx),
                        cols,
                        normed_in,
                        &mut self.scratch.gdn_mixed_in[..k * d.conv_dim],
                    )?;
                    weights.project_linear(
                        ProjectionOp::LinearAttnZ(layer_idx),
                        cols,
                        normed_in,
                        &mut self.scratch.gdn_z[..k * d.value_dim],
                    )?;
                    weights.project_linear(
                        ProjectionOp::LinearAttnAlpha(layer_idx),
                        cols,
                        normed_in,
                        &mut self.scratch.gdn_a[..k * d.num_v_heads],
                    )?;
                    weights.project_linear(
                        ProjectionOp::LinearAttnBeta(layer_idx),
                        cols,
                        normed_in,
                        &mut self.scratch.gdn_b[..k * d.num_v_heads],
                    )?;

                    for c in 0..k {
                        let mixed_c =
                            &self.scratch.gdn_mixed_in[c * d.conv_dim..(c + 1) * d.conv_dim];
                        let z_c = &self.scratch.gdn_z[c * d.value_dim..(c + 1) * d.value_dim];
                        let a_c = &self.scratch.gdn_a[c * d.num_v_heads..(c + 1) * d.num_v_heads];
                        let b_c = &self.scratch.gdn_b[c * d.num_v_heads..(c + 1) * d.num_v_heads];
                        let out_c =
                            &mut self.scratch.gdn_out[c * d.value_dim..(c + 1) * d.value_dim];

                        let gdn_state = {
                            let cache = if c == 0 {
                                self.seq.cache_mut()
                            } else {
                                other_seqs[c - 1].cache_mut()
                            };
                            let Some(LayerStateSlot::LinearAttention(gdn_state)) =
                                cache.layer_mut(layer_idx)
                            else {
                                return Err(ModelError::InternalInvariant);
                            };
                            gdn_state
                        };
                        let ran_tiled = weights.try_host_gdn_columns(
                            layer_idx,
                            GdnHostStep {
                                state: gdn_state,
                                k: 1,
                                mixed_qkv_in: mixed_c,
                                z: z_c,
                                a: a_c,
                                b: b_c,
                                decay_convention: gdn_conv,
                                head_mapping: gdn_heads,
                                gate_act: GdnOutputGateAct::Silu,
                                rms_norm_eps: eps,
                                snapshot: None,
                                mixed_conv_scratch: &mut self.scratch.gdn_mixed_conv[..d.conv_dim],
                                output: out_c,
                            },
                        )?;
                        if !ran_tiled {
                            let conv_w = weights.gdn_conv_weight(layer_idx)?;
                            let a_param = weights.gdn_a_param(layer_idx)?;
                            let dt_bias = weights.gdn_dt_bias(layer_idx)?;
                            let gdn_norm_w = weights.gdn_norm_weight(layer_idx)?;
                            let conv_buf = &mut self.scratch.gdn_mixed_conv[..d.conv_dim];
                            gdn_state.causal_conv1d_step_silu(mixed_c, conv_w, conv_buf)?;
                            gdn_state.recurrent_step(
                                conv_buf, z_c, a_c, b_c, a_param, dt_bias, gdn_conv, gdn_heads,
                                gdn_norm_w, eps, out_c,
                            )?;
                        }
                    }

                    weights.project_linear(
                        ProjectionOp::LinearAttnOut(layer_idx),
                        cols,
                        &self.scratch.gdn_out[..k * d.value_dim],
                        &mut self.scratch.mixer_out[..k * d.hidden],
                    )?;
                }
                LayerKind::FullAttention => {
                    let fused_qkv = weights.try_accel_full_attn_qkv(
                        layer_idx,
                        cols,
                        normed_in,
                        &mut self.scratch.q_proj[..k * d.q_proj_dim],
                        &mut self.scratch.k_proj[..k * d.kv_dim],
                        &mut self.scratch.v_proj[..k * d.kv_dim],
                    )?;
                    if !fused_qkv {
                        weights.project_linear(
                            ProjectionOp::FullAttnQ(layer_idx),
                            cols,
                            normed_in,
                            &mut self.scratch.q_proj[..k * d.q_proj_dim],
                        )?;
                        weights.project_linear(
                            ProjectionOp::FullAttnK(layer_idx),
                            cols,
                            normed_in,
                            &mut self.scratch.k_proj[..k * d.kv_dim],
                        )?;
                        weights.project_linear(
                            ProjectionOp::FullAttnV(layer_idx),
                            cols,
                            normed_in,
                            &mut self.scratch.v_proj[..k * d.kv_dim],
                        )?;
                    }

                    for (c, &pos_u32) in start_positions_u32.iter().enumerate() {
                        let gate_opt = if attn_spec.output_gate() {
                            Some(self.scratch.q_gate.as_mut_slice())
                        } else {
                            None
                        };
                        {
                            let q_norm_w = weights.q_norm_weight(layer_idx)?;
                            let k_norm_w = weights.k_norm_weight(layer_idx)?;
                            prepare_qkv_step(
                                attn_spec,
                                &self.rope,
                                MropePosition::text(pos_u32),
                                &self.scratch.q_proj[c * d.q_proj_dim..(c + 1) * d.q_proj_dim],
                                &self.scratch.k_proj[c * d.kv_dim..(c + 1) * d.kv_dim],
                                q_norm_w,
                                k_norm_w,
                                norm_conv,
                                eps,
                                &mut self.scratch.q_normed,
                                gate_opt,
                                &mut self.scratch.k_normed,
                            )?;
                        }
                        let v_c = &self.scratch.v_proj[c * d.kv_dim..(c + 1) * d.kv_dim];
                        let gate_ref = if attn_spec.output_gate() {
                            Some(self.scratch.q_gate.as_slice())
                        } else {
                            None
                        };
                        let attn_out_c = &mut self.scratch.attn_out[c * d.q_dim..(c + 1) * d.q_dim];
                        let cache = if c == 0 {
                            self.seq.cache_mut()
                        } else {
                            other_seqs[c - 1].cache_mut()
                        };
                        let Some(LayerStateSlot::FullAttention(kv_buf)) =
                            cache.layer_mut(layer_idx)
                        else {
                            return Err(ModelError::InternalInvariant);
                        };
                        kv_buf.append_token(&self.scratch.k_normed, v_c)?;
                        let kv_view = kv_buf.as_view()?;
                        if !weights.try_host_gqa_decode(
                            attn_spec,
                            &self.scratch.q_normed,
                            gate_ref,
                            kv_view,
                            attn_out_c,
                        )? {
                            gqa_decode_step(
                                attn_spec,
                                &self.scratch.q_normed,
                                gate_ref,
                                kv_view,
                                &mut self.scratch.attn_scores,
                                attn_out_c,
                            )?;
                        }
                    }

                    weights.project_linear(
                        ProjectionOp::FullAttnO(layer_idx),
                        cols,
                        &self.scratch.attn_out[..k * d.q_dim],
                        &mut self.scratch.mixer_out[..k * d.hidden],
                    )?;
                }
            }

            add_in_place(
                &mut self.scratch.hidden[..k * d.hidden],
                &self.scratch.mixer_out[..k * d.hidden],
            )?;
            let layer_u16 = u16::try_from(raw_layer).map_err(|_| ModelError::CapacityOverflow)?;
            if self.stage_digests_enabled {
                self.stage_digests.push((
                    StageId::LayerAttn { layer: layer_u16 },
                    fork_fnv1a64_f32(&self.scratch.hidden[..k * d.hidden]),
                ));
            }

            let post_norm_w = weights.post_attn_norm_weight(layer_idx)?;
            for c in 0..k {
                let src = &self.scratch.hidden[c * d.hidden..(c + 1) * d.hidden];
                let dst = &mut self.scratch.normed[c * d.hidden..(c + 1) * d.hidden];
                rms_norm_with_convention(src, post_norm_w, norm_conv, eps, dst)?;
            }

            let ffn_in = &self.scratch.normed[..k * d.hidden];
            if !weights.try_custom_ffn(
                layer_idx,
                cols,
                ffn_in,
                &mut self.scratch.ffn_down[..k * d.hidden],
            )? {
                weights.project_linear(
                    ProjectionOp::FfnGate(layer_idx),
                    cols,
                    ffn_in,
                    &mut self.scratch.ffn_gate[..k * d.inter],
                )?;
                weights.project_linear(
                    ProjectionOp::FfnUp(layer_idx),
                    cols,
                    ffn_in,
                    &mut self.scratch.ffn_up[..k * d.inter],
                )?;
                swiglu(
                    &self.scratch.ffn_gate[..k * d.inter],
                    &self.scratch.ffn_up[..k * d.inter],
                    &mut self.scratch.ffn_act[..k * d.inter],
                )?;
                weights.project_linear(
                    ProjectionOp::FfnDown(layer_idx),
                    cols,
                    &self.scratch.ffn_act[..k * d.inter],
                    &mut self.scratch.ffn_down[..k * d.hidden],
                )?;
            }

            add_in_place(
                &mut self.scratch.hidden[..k * d.hidden],
                &self.scratch.ffn_down[..k * d.hidden],
            )?;
            if self.stage_digests_enabled {
                self.stage_digests.push((
                    StageId::LayerFfn { layer: layer_u16 },
                    fork_fnv1a64_f32(&self.scratch.hidden[..k * d.hidden]),
                ));
            }
        }

        let out_norm_w = weights.output_norm_weight()?;
        for c in 0..k {
            let src = &self.scratch.hidden[c * d.hidden..(c + 1) * d.hidden];
            let dst = &mut self.scratch.normed[c * d.hidden..(c + 1) * d.hidden];
            rms_norm_with_convention(src, out_norm_w, norm_conv, eps, dst)?;
            let seq_trunk = if c == 0 {
                self.seq.trunk_mut()
            } else {
                other_seqs[c - 1].trunk_mut()
            };
            seq_trunk.buffer_mut()[..d.hidden].copy_from_slice(dst);
        }
        if self.stage_digests_enabled {
            self.stage_digests.push((
                StageId::FinalNorm,
                fork_fnv1a64_f32(&self.scratch.normed[..k * d.hidden]),
            ));
        }
        weights.project_linear(
            ProjectionOp::OutputHead,
            cols,
            &self.scratch.normed[..k * d.hidden],
            &mut self.scratch.logits[..k * d.vocab],
        )?;
        if self.stage_digests_enabled {
            self.stage_digests.push((
                StageId::Logits,
                fork_fnv1a64_f32(&self.scratch.logits[..k * d.vocab]),
            ));
        }
        Ok(())
    }

    fn validate_mtp_preconditions(&self, draft_token: u32) -> Result<(), ModelError> {
        self.seq.cache().check_healthy()?;
        if self.config.mtp().num_hidden_layers() == 0 {
            return Err(ModelError::MtpNotConfigured);
        }
        let d = self.scratch.dims;
        if (draft_token as usize) >= d.vocab {
            return Err(ModelError::TokenOutOfRange {
                token_id: draft_token,
                vocab_size: d.vocab,
            });
        }
        let mtp_len = self
            .seq
            .cache()
            .mtp_seq_len()
            .ok_or(ModelError::MtpNotConfigured)?;
        if mtp_len >= self.seq.cache().max_seq_len() {
            return Err(ModelError::Cache(CacheError::SequenceFull {
                max_seq_len: self.seq.cache().max_seq_len(),
            }));
        }
        Ok(())
    }

    fn prepare_mtp_fused_from_trunk_slice<W: Qwen35Weights + ?Sized>(
        &mut self,
        weights: &mut W,
        draft_token: u32,
        trunk_start: usize,
        trunk_end: usize,
    ) -> Result<(), ModelError> {
        self.validate_mtp_preconditions(draft_token)?;
        let d = self.scratch.dims;
        let eps = self.config.rms_norm_eps();
        let norm_conv = weights.norm_convention();
        weights.embed_token(draft_token, &mut self.scratch.normed[..d.hidden])?;
        let enorm_w = weights.mtp_enorm_weight()?;
        let hnorm_w = weights.mtp_hnorm_weight()?;
        mtp_fuse_inputs(
            &self.scratch.normed[..d.hidden],
            &self.seq.trunk().buffer()[trunk_start..trunk_end],
            enorm_w,
            hnorm_w,
            norm_conv,
            eps,
            &mut self.scratch.mtp_fused,
        )?;
        Ok(())
    }

    fn run_mtp_body_atomic<W: Qwen35Weights + ?Sized>(
        &mut self,
        weights: &mut W,
        pos: u32,
    ) -> Result<(), ModelError> {
        let prev_mtp_len = self
            .seq
            .cache()
            .mtp_seq_len()
            .ok_or(ModelError::MtpNotConfigured)?;
        let draft_pos = usize::try_from(pos).map_err(|_| ModelError::InternalInvariant)?;
        self.projected_logit_cols = 0;
        let res = self.run_mtp_body_inner(weights, pos);
        if res.is_err() {
            let _ = self.seq.cache_mut().rollback_mtp_to(prev_mtp_len);
            self.seq.draft_mut().clear();
        } else {
            self.seq.cache_mut().record_mtp_advance();
            let d = self.scratch.dims;
            let draft = self.seq.draft_mut();
            draft
                .values_mut()
                .copy_from_slice(&self.scratch.normed[..d.hidden]);
            draft.set_valid(draft_pos);
            if self.stage_digests_enabled {
                self.stage_digests.push((
                    StageId::MtpLogits,
                    fork_fnv1a64_f32(&self.scratch.logits[..d.vocab]),
                ));
            }
        }
        res
    }

    fn run_mtp_body_inner<W: Qwen35Weights + ?Sized>(
        &mut self,
        weights: &mut W,
        pos: u32,
    ) -> Result<(), ModelError> {
        let one_col = ColumnBatch::new(1).map_err(|_| ModelError::InternalInvariant)?;
        let d = self.scratch.dims;
        let eps = self.config.rms_norm_eps();
        let norm_conv = weights.norm_convention();
        let attn_spec = self.config.attention();

        weights.project_linear(
            ProjectionOp::MtpEhProj,
            one_col,
            &self.scratch.mtp_fused,
            &mut self.scratch.hidden[..d.hidden],
        )?;

        let mtp_attn_norm_w = weights.mtp_attn_norm_weight()?;
        rms_norm_with_convention(
            &self.scratch.hidden[..d.hidden],
            mtp_attn_norm_w,
            norm_conv,
            eps,
            &mut self.scratch.normed[..d.hidden],
        )?;
        let normed_in = &self.scratch.normed[..d.hidden];
        weights.project_linear(
            ProjectionOp::MtpAttnQ,
            one_col,
            normed_in,
            &mut self.scratch.q_proj[..d.q_proj_dim],
        )?;
        weights.project_linear(
            ProjectionOp::MtpAttnK,
            one_col,
            normed_in,
            &mut self.scratch.k_proj[..d.kv_dim],
        )?;
        weights.project_linear(
            ProjectionOp::MtpAttnV,
            one_col,
            normed_in,
            &mut self.scratch.v_proj[..d.kv_dim],
        )?;

        let q_norm_w = weights.mtp_q_norm_weight()?;
        let k_norm_w = weights.mtp_k_norm_weight()?;
        let gate_opt = if attn_spec.output_gate() {
            Some(self.scratch.q_gate.as_mut_slice())
        } else {
            None
        };
        prepare_qkv_step(
            attn_spec,
            &self.rope,
            MropePosition::text(pos),
            &self.scratch.q_proj[..d.q_proj_dim],
            &self.scratch.k_proj[..d.kv_dim],
            q_norm_w,
            k_norm_w,
            norm_conv,
            eps,
            &mut self.scratch.q_normed,
            gate_opt,
            &mut self.scratch.k_normed,
        )?;

        let mtp_kv = self
            .seq
            .cache_mut()
            .mtp_kv_mut()
            .ok_or(ModelError::MtpNotConfigured)?;
        mtp_kv.append_token(&self.scratch.k_normed, &self.scratch.v_proj[..d.kv_dim])?;
        let kv_view = mtp_kv.as_view()?;
        let gate_ref = if attn_spec.output_gate() {
            Some(self.scratch.q_gate.as_slice())
        } else {
            None
        };
        if !weights.try_host_gqa_decode(
            attn_spec,
            &self.scratch.q_normed,
            gate_ref,
            kv_view,
            &mut self.scratch.attn_out[..d.q_dim],
        )? {
            gqa_decode_step(
                attn_spec,
                &self.scratch.q_normed,
                gate_ref,
                kv_view,
                &mut self.scratch.attn_scores,
                &mut self.scratch.attn_out[..d.q_dim],
            )?;
        }
        weights.project_linear(
            ProjectionOp::MtpAttnO,
            one_col,
            &self.scratch.attn_out[..d.q_dim],
            &mut self.scratch.mixer_out[..d.hidden],
        )?;
        add_in_place(
            &mut self.scratch.hidden[..d.hidden],
            &self.scratch.mixer_out[..d.hidden],
        )?;

        let mtp_post_norm_w = weights.mtp_post_attn_norm_weight()?;
        rms_norm_with_convention(
            &self.scratch.hidden[..d.hidden],
            mtp_post_norm_w,
            norm_conv,
            eps,
            &mut self.scratch.normed[..d.hidden],
        )?;
        let ffn_in = &self.scratch.normed[..d.hidden];
        if !weights.try_custom_mtp_ffn(one_col, ffn_in, &mut self.scratch.ffn_down[..d.hidden])? {
            weights.project_linear(
                ProjectionOp::MtpFfnGate,
                one_col,
                ffn_in,
                &mut self.scratch.ffn_gate[..d.inter],
            )?;
            weights.project_linear(
                ProjectionOp::MtpFfnUp,
                one_col,
                ffn_in,
                &mut self.scratch.ffn_up[..d.inter],
            )?;
            swiglu(
                &self.scratch.ffn_gate[..d.inter],
                &self.scratch.ffn_up[..d.inter],
                &mut self.scratch.ffn_act[..d.inter],
            )?;
            weights.project_linear(
                ProjectionOp::MtpFfnDown,
                one_col,
                &self.scratch.ffn_act[..d.inter],
                &mut self.scratch.ffn_down[..d.hidden],
            )?;
        }
        add_in_place(
            &mut self.scratch.hidden[..d.hidden],
            &self.scratch.ffn_down[..d.hidden],
        )?;

        let head_norm_w = weights.mtp_shared_head_norm_weight()?;
        rms_norm_with_convention(
            &self.scratch.hidden[..d.hidden],
            head_norm_w,
            norm_conv,
            eps,
            &mut self.scratch.normed[..d.hidden],
        )?;
        weights.project_linear(
            ProjectionOp::MtpOutputHead,
            one_col,
            &self.scratch.normed[..d.hidden],
            &mut self.scratch.logits[..d.vocab],
        )?;

        Ok(())
    }
}

/// [`ModelRunner::Checkpoint`] of a `Qwen35Runner` conversation at one exact trunk position.
///
/// Full-attention KV and the MTP draft KV stay in the slot's [`HybridLayerCache`] and are
/// rewound to the checkpoint's positions on restore; only the linear-attention layers'
/// non-rewindable `(conv_window, recurrent_state)` pairs are copied, together with the cache
/// identity, write-epoch stamps, and the optional trunk hidden column of position `N - 1`.
///
/// The copied arrays live behind an [`Arc`](std::sync::Arc) so rebinding a checkpoint onto a
/// fresh cache clones the `Arc` rather than copying the arrays; the cache identity and
/// write-epoch stamps stay outside the `Arc` because every rebinding gives them fresh values.
#[derive(Clone, Debug)]
pub struct Qwen35Checkpoint {
    data: std::sync::Arc<Qwen35CheckpointData>,
    cache_id: u64,
    trunk_stamp: (u64, u64),
    mtp_stamp: Option<(u64, u64)>,
}

#[derive(Debug)]
struct Qwen35CheckpointData {
    trunk_position: usize,
    mtp_seq_len: Option<usize>,
    gdn_layers: Vec<SavedGdnLayer>,
    last_trunk_hidden: Option<Box<[f32]>>,
}

impl ModelRunner for Qwen35Runner {
    type Cache = HybridLayerCache;
    type Weights = dyn Qwen35Weights;
    type Error = ModelError;

    fn new_sequence(&self) -> Result<Box<SeqState<Self::Cache>>, Self::Error> {
        Self::allocate_sequence_with_allocator(
            &self.config,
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
        self.seq
            .cache_mut()
            .reserve_kv_cells(target_cells)
            .map_err(ModelError::Cache)
    }

    fn shrink_kv_cells(&mut self, keep_cells: usize) -> Result<(), Self::Error> {
        self.seq
            .cache_mut()
            .shrink_kv_cells(keep_cells)
            .map_err(ModelError::Cache)
    }

    fn swap_sequence(&mut self, seq: &mut Box<SeqState<Self::Cache>>) -> Result<(), Self::Error> {
        if self.accel_kv_layers.iter().any(|&a| a) || self.accel_gdn_layers.iter().any(|&a| a) {
            return Err(ModelError::SequenceNotSwappable(
                "accelerator-resident layers hold one conversation",
            ));
        }
        if seq.family() != self.family {
            return Err(ModelError::SequenceNotSwappable(
                "the state was allocated for a runner of another shape",
            ));
        }
        std::mem::swap(&mut self.seq, seq);
        self.projected_logit_cols = 0;
        self.accel_gdn_snap_pass_seq = None;
        self.stage_digests.clear();
        Ok(())
    }

    fn allocate_trunk_snapshot(&self) -> Result<Box<TrunkSnapshot>, Self::Error> {
        Ok(self.seq.cache().allocate_trunk_snapshot()?)
    }

    fn reset(&mut self, weights: &mut Self::Weights) -> Result<(), Self::Error> {
        self.stage_digests.clear();
        if let Err(err) = weights.reset_accel_state() {
            self.seq.cache_mut().mark_poisoned();
            self.projected_logit_cols = 0;
            self.accel_gdn_snap_pass_seq = None;
            self.seq.trunk_mut().clear();
            self.seq.draft_mut().clear();
            return Err(err);
        }
        self.seq.cache_mut().reset();
        self.projected_logit_cols = 0;
        self.accel_kv_layers.fill(false);
        self.accel_gdn_layers.fill(false);
        self.accel_gdn_snap_pass_seq = None;
        self.seq.trunk_mut().clear();
        self.seq.draft_mut().clear();
        Ok(())
    }

    fn trunk_position(&self) -> usize {
        self.seq.cache().trunk_position()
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
        self.forward_prefill_chunk(weights, tokens, true)?
            .ok_or(ModelError::InternalInvariant)
    }

    fn forward_prefill_chunk(
        &mut self,
        weights: &mut Self::Weights,
        tokens: &[u32],
        compute_last_logits: bool,
    ) -> Result<Option<&[f32]>, Self::Error> {
        let mode = if compute_last_logits {
            LogitMode::LastColumnOnly
        } else {
            LogitMode::None
        };
        let d_vocab = self.scratch.dims.vocab;
        self.forward_trunk_impl(weights, tokens, None, mode, MAX_BATCH_COLUMNS)?;
        if compute_last_logits {
            Ok(Some(&self.scratch.logits[..d_vocab]))
        } else {
            Ok(None)
        }
    }

    fn project_logits(
        &mut self,
        weights: &mut Self::Weights,
        trunk_col: usize,
    ) -> Result<&[f32], Self::Error> {
        self.stage_digests.clear();
        self.seq.cache().check_healthy()?;
        let available = self.seq.trunk().cols();
        if trunk_col >= available {
            return Err(ModelError::InvalidTrunkColumn {
                col: trunk_col,
                available,
            });
        }
        let d = self.scratch.dims;
        let start = trunk_col * d.hidden;
        let out_range = if trunk_col < self.projected_logit_cols {
            trunk_col * d.vocab..(trunk_col + 1) * d.vocab
        } else {
            self.projected_logit_cols = 0;
            let one_col = ColumnBatch::new(1).map_err(|_| ModelError::InternalInvariant)?;
            weights.project_linear(
                ProjectionOp::OutputHead,
                one_col,
                &self.seq.trunk().buffer()[start..start + d.hidden],
                &mut self.scratch.logits[..d.vocab],
            )?;
            0..d.vocab
        };
        if self.stage_digests_enabled {
            self.stage_digests.push((
                StageId::FinalNorm,
                fork_fnv1a64_f32(&self.seq.trunk().buffer()[start..start + d.hidden]),
            ));
            self.stage_digests.push((
                StageId::Logits,
                fork_fnv1a64_f32(&self.scratch.logits[out_range.clone()]),
            ));
        }
        Ok(&self.scratch.logits[out_range])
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
        snap_col0: &mut TrunkSnapshot,
    ) -> Result<(), Self::Error> {
        self.stage_digests.clear();
        if !(2..=MAX_DECODE_COLUMNS).contains(&tokens.len()) {
            return Err(ModelError::InvalidColumnCount {
                actual: tokens.len(),
                max: MAX_DECODE_COLUMNS,
            });
        }
        self.forward_trunk_impl(
            weights,
            tokens,
            Some((snap_col0, 0)),
            LogitMode::AllColumns,
            MAX_DECODE_COLUMNS,
        )
    }

    fn restore_trunk(
        &mut self,
        weights: &mut Self::Weights,
        snap: &TrunkSnapshot,
    ) -> Result<(), Self::Error> {
        self.stage_digests.clear();
        let has_accel_kv = self.accel_kv_layers.iter().any(|&a| a);
        let has_accel_gdn = self.accel_gdn_layers.iter().any(|&a| a);
        if has_accel_gdn && self.accel_gdn_snap_pass_seq != Some(snap.pass_seq()) {
            return Err(ModelError::Cache(CacheError::InvalidSnapshot));
        }
        let same_pass = snap.pass_seq() == self.seq.cache().pass_seq();
        self.seq.cache_mut().restore_trunk_with_offload_masks(
            snap,
            &self.accel_kv_layers,
            &self.accel_gdn_layers,
        )?;
        self.projected_logit_cols = 0;
        self.accel_gdn_snap_pass_seq = None;
        self.seq.draft_mut().clear();
        if (has_accel_kv || has_accel_gdn)
            && let Err(err) = weights.restore_accel_trunk_snapshot(snap.trunk_position())
        {
            self.seq.cache_mut().mark_poisoned();
            self.seq.trunk_mut().clear();
            return Err(err);
        }
        if same_pass {
            self.seq.trunk_mut().truncate(snap.preserved_columns());
        } else {
            self.seq.trunk_mut().clear();
        }
        Ok(())
    }

    type Checkpoint = Qwen35Checkpoint;

    fn supports_checkpoints(&self, weights: &Self::Weights) -> bool {
        !weights.has_accel_state()
            && !self.accel_kv_layers.iter().any(|&a| a)
            && !self.accel_gdn_layers.iter().any(|&a| a)
    }

    fn capture_checkpoint(
        &self,
        weights: &Self::Weights,
        last_trunk_col: Option<usize>,
    ) -> Result<Self::Checkpoint, Self::Error> {
        let cache = self.seq.cache();
        cache.check_healthy()?;
        if !self.supports_checkpoints(weights) {
            return Err(ModelError::CheckpointUnsupported);
        }
        let n = cache.trunk_position();
        if n == 0 {
            return Err(ModelError::CheckpointEmpty);
        }
        let trunk_stamp = cache
            .trunk_stamp_at(n)
            .ok_or(ModelError::InternalInvariant)?;
        let mtp_seq_len = cache.mtp_seq_len();
        let mtp_stamp = match mtp_seq_len {
            Some(m) => {
                if m > n {
                    return Err(ModelError::InternalInvariant);
                }
                Some(cache.mtp_stamp_at(m).ok_or(ModelError::InternalInvariant)?)
            }
            None => None,
        };
        let mut gdn_layers = Vec::new();
        for i in 0..cache.num_layers() {
            let idx = self
                .config
                .layer_index(i)
                .map_err(|_| ModelError::InternalInvariant)?;
            if let Some(LayerStateSlot::LinearAttention(gdn)) = cache.layer(idx) {
                gdn_layers.push(SavedGdnLayer {
                    conv_window: gdn.conv_window().to_vec().into_boxed_slice(),
                    recurrent_state: gdn.recurrent_state().to_vec().into_boxed_slice(),
                });
            }
        }
        let mut last_trunk_hidden = None;
        if let Some(col) = last_trunk_col
            && self.seq.trunk().start_pos().checked_add(col) == Some(n - 1)
            && let Some(hidden) = self.seq.trunk().col(col)
        {
            last_trunk_hidden = Some(hidden.to_vec().into_boxed_slice());
        }
        Ok(Qwen35Checkpoint {
            data: std::sync::Arc::new(Qwen35CheckpointData {
                trunk_position: n,
                mtp_seq_len,
                gdn_layers,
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
            return Err(ModelError::CheckpointUnsupported);
        }
        if self.seq.cache().cache_id() != checkpoint.cache_id {
            return Err(ModelError::Cache(CacheError::InvalidSnapshot));
        }
        let hidden = self.scratch.dims.hidden;
        if let Some(saved) = &checkpoint.data.last_trunk_hidden
            && saved.len() != hidden
        {
            return Err(ModelError::DimensionMismatch {
                expected: hidden,
                actual: saved.len(),
            });
        }
        self.seq.cache_mut().restore_checkpoint_state(
            checkpoint.data.trunk_position,
            &checkpoint.data.gdn_layers,
            checkpoint.data.mtp_seq_len,
            checkpoint.trunk_stamp,
            checkpoint.mtp_stamp,
        )?;
        self.projected_logit_cols = 0;
        self.accel_gdn_snap_pass_seq = None;
        self.seq.draft_mut().clear();
        if let Some(saved) = &checkpoint.data.last_trunk_hidden {
            self.seq.trunk_mut().buffer_mut()[..hidden].copy_from_slice(saved);
            self.seq
                .trunk_mut()
                .set_valid(checkpoint.data.trunk_position - 1, 1);
        } else {
            self.seq.trunk_mut().clear();
        }
        Ok(())
    }

    fn checkpoint_position(checkpoint: &Self::Checkpoint) -> usize {
        checkpoint.data.trunk_position
    }

    fn checkpoint_allocated_bytes(checkpoint: &Self::Checkpoint) -> usize {
        let mut bytes = checkpoint
            .data
            .last_trunk_hidden
            .as_ref()
            .map_or(0, |h| core::mem::size_of_val(&**h));
        for saved in &checkpoint.data.gdn_layers {
            bytes = bytes
                .saturating_add(core::mem::size_of_val(&*saved.conv_window))
                .saturating_add(core::mem::size_of_val(&*saved.recurrent_state));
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
            return Err(ModelError::CheckpointUnsupported);
        }
        let cache = self.seq.cache();
        cache.check_healthy()?;
        if cache.trunk_position() == 0 {
            return Err(ModelError::CheckpointEmpty);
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
            return Err(ModelError::CheckpointUnsupported);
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
        let n = self.seq.cache().trunk_position();
        Ok(n)
    }

    fn rebind_checkpoint(
        &self,
        weights: &Self::Weights,
        checkpoint: &Self::Checkpoint,
    ) -> Result<Self::Checkpoint, Self::Error> {
        if !self.supports_checkpoints(weights) {
            return Err(ModelError::CheckpointUnsupported);
        }
        let cache = self.seq.cache();
        cache.check_healthy()?;
        let n = checkpoint.data.trunk_position;
        if n == 0 || n > cache.trunk_position() {
            return Err(ModelError::StateFormat(
                "checkpoint position is outside the bound conversation",
            ));
        }
        if checkpoint.data.mtp_seq_len.is_some() != cache.mtp_seq_len().is_some() {
            return Err(ModelError::StateFormat(
                "checkpoint MTP presence does not match the bound conversation",
            ));
        }
        if let Some(m) = checkpoint.data.mtp_seq_len
            && m > cache.mtp_seq_len().unwrap_or_default()
        {
            return Err(ModelError::StateFormat(
                "checkpoint MTP position is outside the bound conversation",
            ));
        }
        let mut gdn_idx = 0usize;
        for i in 0..cache.num_layers() {
            let idx = self
                .config
                .layer_index(i)
                .map_err(|_| ModelError::InternalInvariant)?;
            match cache.layer(idx) {
                Some(LayerStateSlot::LinearAttention(gdn)) => {
                    let saved =
                        checkpoint
                            .data
                            .gdn_layers
                            .get(gdn_idx)
                            .ok_or(ModelError::StateFormat(
                                "checkpoint layer list does not match the bound conversation",
                            ))?;
                    if saved.conv_window.len() != gdn.conv_window().len()
                        || saved.recurrent_state.len() != gdn.recurrent_state().len()
                    {
                        return Err(ModelError::StateFormat(
                            "checkpoint linear-attention geometry does not match the bound conversation",
                        ));
                    }
                    gdn_idx += 1;
                }
                Some(LayerStateSlot::FullAttention(_)) => {}
                None => {
                    return Err(ModelError::StateFormat(
                        "checkpoint layer list does not match the bound conversation",
                    ));
                }
            }
        }
        if gdn_idx != checkpoint.data.gdn_layers.len() {
            return Err(ModelError::StateFormat(
                "checkpoint layer list does not match the bound conversation",
            ));
        }
        if let Some(saved) = &checkpoint.data.last_trunk_hidden
            && saved.len() != self.scratch.dims.hidden
        {
            return Err(ModelError::StateFormat(
                "checkpoint hidden width does not match the bound conversation",
            ));
        }
        let trunk_stamp = cache.trunk_stamp_at(n).ok_or(ModelError::StateFormat(
            "the bound conversation has no write epoch at the checkpoint position",
        ))?;
        let mtp_stamp = match checkpoint.data.mtp_seq_len {
            Some(m) => Some(cache.mtp_stamp_at(m).ok_or(ModelError::StateFormat(
                "the bound conversation has no MTP write epoch at the checkpoint position",
            ))?),
            None => None,
        };
        Ok(Qwen35Checkpoint {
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
            return Err(ModelError::CheckpointUnsupported);
        }
        let mut w = HashingWriter::new(dst);
        self.write_config_stream(&mut w, state_io::CHECKPOINT_MAGIC)?;
        let data = &checkpoint.data;
        state_io::write_len_u64(&mut w, data.trunk_position)?;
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
        for saved in &data.gdn_layers {
            state_io::write_len_u32(&mut w, saved.conv_window.len())?;
            w.f32_slice(&saved.conv_window)?;
            state_io::write_len_u32(&mut w, saved.recurrent_state.len())?;
            w.f32_slice(&saved.recurrent_state)?;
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
            return Err(ModelError::CheckpointUnsupported);
        }
        let mut r = HashingReader::new(src);
        self.validate_config_stream(&mut r, state_io::CHECKPOINT_MAGIC)?;
        let n = state_io::read_len_u64(&mut r)?;
        let mtp_seq_len = match r.byte()? {
            0 => None,
            1 => Some(state_io::read_len_u64(&mut r)?),
            _ => {
                return Err(ModelError::StateFormat(
                    "checkpoint MTP flag must be 0 or 1",
                ));
            }
        };
        let last_trunk_hidden = match r.byte()? {
            0 => None,
            1 => {
                let len = state_io::read_len_u32(&mut r)?;
                if len != self.scratch.dims.hidden {
                    return Err(ModelError::StateFormat(
                        "checkpoint hidden width does not match this runner",
                    ));
                }
                let mut hidden = vec![0.0_f32; len].into_boxed_slice();
                r.f32_slice_finite(&mut hidden)?;
                Some(hidden)
            }
            _ => {
                return Err(ModelError::StateFormat(
                    "checkpoint hidden flag must be 0 or 1",
                ));
            }
        };
        let mut gdn_layers = Vec::new();
        for &kind in self.config.layer_kinds() {
            let LayerKind::LinearAttention = kind else {
                continue;
            };
            let conv_len = state_io::read_len_u32(&mut r)?;
            if conv_len != self.gdn_conv_window_len() {
                return Err(ModelError::StateFormat(
                    "checkpoint conv-window length does not match this runner",
                ));
            }
            let mut conv_window = vec![0.0_f32; conv_len].into_boxed_slice();
            r.f32_slice_finite(&mut conv_window)?;
            let rec_len = state_io::read_len_u32(&mut r)?;
            if rec_len != self.gdn_recurrent_state_len() {
                return Err(ModelError::StateFormat(
                    "checkpoint recurrent-state length does not match this runner",
                ));
            }
            let mut recurrent_state = vec![0.0_f32; rec_len].into_boxed_slice();
            r.f32_slice_finite(&mut recurrent_state)?;
            gdn_layers.push(SavedGdnLayer {
                conv_window,
                recurrent_state,
            });
        }
        let expected_gdn = self.config.linear_attention_layer_count();
        if gdn_layers.len() != expected_gdn {
            return Err(ModelError::StateFormat(
                "checkpoint linear-attention layer count does not match this runner",
            ));
        }
        r.finish_trailer()?;
        // Bind to the currently bound cache: identity and write-epoch stamps come from it.
        let cache = self.seq.cache();
        cache.check_healthy()?;
        if n == 0 || n > cache.trunk_position() {
            return Err(ModelError::StateFormat(
                "checkpoint position is outside the bound conversation",
            ));
        }
        if mtp_seq_len.is_some() != cache.mtp_seq_len().is_some() {
            return Err(ModelError::StateFormat(
                "checkpoint MTP presence does not match the bound conversation",
            ));
        }
        if let Some(m) = mtp_seq_len
            && m > cache.mtp_seq_len().unwrap_or_default()
        {
            return Err(ModelError::StateFormat(
                "checkpoint MTP position is outside the bound conversation",
            ));
        }
        let trunk_stamp = cache.trunk_stamp_at(n).ok_or(ModelError::StateFormat(
            "the bound conversation has no write epoch at the checkpoint position",
        ))?;
        let mtp_stamp = match mtp_seq_len {
            Some(m) => Some(cache.mtp_stamp_at(m).ok_or(ModelError::StateFormat(
                "the bound conversation has no MTP write epoch at the checkpoint position",
            ))?),
            None => None,
        };
        Ok(Qwen35Checkpoint {
            data: std::sync::Arc::new(Qwen35CheckpointData {
                trunk_position: n,
                mtp_seq_len,
                gdn_layers,
                last_trunk_hidden,
            }),
            cache_id: cache.cache_id(),
            trunk_stamp,
            mtp_stamp,
        })
    }
}

impl Qwen35Runner {
    /// Writes the stream's opening magic, version, architecture tag, and this runner's
    /// configuration geometry (a reader validates every field against its own config).
    fn write_config_stream(
        &self,
        w: &mut HashingWriter<'_>,
        magic: [u8; 4],
    ) -> std::io::Result<()> {
        w.bytes(&magic[..])?;
        w.u32(state_io::FORMAT_VERSION)?;
        w.u32(state_io::ARCH_QWEN35)?;
        let config = &self.config;
        state_io::write_len_u32(w, config.num_layers())?;
        for &kind in config.layer_kinds() {
            w.byte(state_io::layer_kind_tag(kind))?;
        }
        let attn = config.attention();
        state_io::write_len_u32(w, attn.num_key_value_heads())?;
        state_io::write_len_u32(w, attn.head_dim())?;
        let lin = config.linear_attention();
        state_io::write_len_u32(w, lin.conv_kernel_dim())?;
        state_io::write_len_u32(w, lin.num_key_heads())?;
        state_io::write_len_u32(w, lin.key_head_dim())?;
        state_io::write_len_u32(w, lin.num_value_heads())?;
        state_io::write_len_u32(w, lin.value_head_dim())?;
        state_io::write_len_u32(w, config.hidden_size())?;
        state_io::write_len_u32(w, config.vocab_size())?;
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
    ) -> Result<(), ModelError> {
        let mut magic = [0_u8; 4];
        r.read_into(&mut magic)?;
        if magic != expected_magic {
            return Err(ModelError::StateFormat(
                "stream magic does not match the expected stream kind",
            ));
        }
        let version = r.u32()?;
        if version != state_io::FORMAT_VERSION {
            return Err(ModelError::StateFormat(
                "stream format version does not match this build",
            ));
        }
        let arch = r.u32()?;
        if arch != state_io::ARCH_QWEN35 {
            return Err(ModelError::StateFormat(
                "stream architecture does not match this runner",
            ));
        }
        let config = &self.config;
        let expect_len = |r: &mut HashingReader<'_>,
                          expected: usize,
                          what: &'static str|
         -> Result<(), ModelError> {
            let got = state_io::read_len_u32(r)?;
            if got != expected {
                return Err(ModelError::StateFormat(what));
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
                return Err(ModelError::StateFormat(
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
            config.hidden_size(),
            "stream hidden size does not match this runner",
        )?;
        expect_len(
            r,
            config.vocab_size(),
            "stream vocabulary size does not match this runner",
        )?;
        let precision = r.byte()?;
        if state_io::precision_from_tag(precision) != Some(self.kv_precision) {
            return Err(ModelError::StateFormat(
                "stream KV precision does not match this runner",
            ));
        }
        let mtp = r.byte()?;
        let mtp_expected = u8::from(config.mtp().num_hidden_layers() == 1);
        if mtp != mtp_expected {
            return Err(ModelError::StateFormat(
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
    ) -> Result<(), ModelError> {
        let cache = self.seq.cache();
        let n = cache.trunk_position();
        state_io::write_len_u64(w, n)?;
        let mtp_seq_len = cache.mtp_seq_len();
        match mtp_seq_len {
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
        for i in 0..cache.num_layers() {
            let idx = self
                .config
                .layer_index(i)
                .map_err(|_| ModelError::InternalInvariant)?;
            match cache.layer(idx) {
                Some(LayerStateSlot::FullAttention(kv)) => {
                    kv.write_active(w)?;
                }
                Some(LayerStateSlot::LinearAttention(gdn)) => {
                    state_io::write_len_u32(w, gdn.conv_window().len())?;
                    w.f32_slice(gdn.conv_window())?;
                    state_io::write_len_u32(w, gdn.recurrent_state().len())?;
                    w.f32_slice(gdn.recurrent_state())?;
                }
                None => return Err(ModelError::InternalInvariant),
            }
        }
        if let Some(mtp) = cache.mtp_kv_buffer() {
            mtp.write_active(w)?;
        }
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
    ) -> Result<(), ModelError> {
        self.validate_config_stream(r, state_io::STATE_MAGIC)?;
        let n = state_io::read_len_u64(r)?;
        if n == 0 || n > self.seq.cache().max_seq_len() {
            return Err(ModelError::StateFormat(
                "stream sequence length is outside this runner's context window",
            ));
        }
        let mtp_seq_len = match r.byte()? {
            0 => None,
            1 => {
                let m = state_io::read_len_u64(r)?;
                if m > n {
                    return Err(ModelError::StateFormat(
                        "stream MTP position exceeds the sequence length",
                    ));
                }
                Some(m)
            }
            _ => return Err(ModelError::StateFormat("stream MTP flag must be 0 or 1")),
        };
        if mtp_seq_len.is_some() != self.seq.cache().mtp_seq_len().is_some() {
            return Err(ModelError::StateFormat(
                "stream MTP presence does not match this runner",
            ));
        }
        let hidden = self.scratch.dims.hidden;
        let last_trunk_hidden = match r.byte()? {
            0 => None,
            1 => {
                let len = state_io::read_len_u32(r)?;
                if len != hidden {
                    return Err(ModelError::StateFormat(
                        "stream hidden width does not match this runner",
                    ));
                }
                let mut values = vec![0.0_f32; len].into_boxed_slice();
                r.f32_slice_finite(&mut values)?;
                Some(values)
            }
            _ => return Err(ModelError::StateFormat("stream hidden flag must be 0 or 1")),
        };
        // Payload begins: every following failure resets the bound conversation.
        *mutated = true;
        self.seq.cache_mut().mark_poisoned();
        for i in 0..self.config.num_layers() {
            let idx = self
                .config
                .layer_index(i)
                .map_err(|_| ModelError::InternalInvariant)?;
            let slot = self
                .seq
                .cache_mut()
                .layer_mut(idx)
                .ok_or(ModelError::InternalInvariant)?;
            match slot {
                LayerStateSlot::FullAttention(kv) => {
                    kv.read_active(r, n)?;
                }
                LayerStateSlot::LinearAttention(gdn) => {
                    let conv_len = state_io::read_len_u32(r)?;
                    if conv_len != gdn.conv_window().len() {
                        return Err(ModelError::StateFormat(
                            "stream conv-window length does not match this runner",
                        ));
                    }
                    let mut conv_window = vec![0.0_f32; conv_len].into_boxed_slice();
                    r.f32_slice_finite(&mut conv_window)?;
                    let rec_len = state_io::read_len_u32(r)?;
                    if rec_len != gdn.recurrent_state().len() {
                        return Err(ModelError::StateFormat(
                            "stream recurrent-state length does not match this runner",
                        ));
                    }
                    let mut recurrent_state = vec![0.0_f32; rec_len].into_boxed_slice();
                    r.f32_slice_finite(&mut recurrent_state)?;
                    gdn.restore_state(&conv_window, &recurrent_state)
                        .map_err(ModelError::Gdn)?;
                }
            }
        }
        if self.seq.cache().mtp_seq_len().is_some() {
            let mtp = self
                .seq
                .cache_mut()
                .mtp_kv_buffer_mut()
                .ok_or(ModelError::MtpNotConfigured)?;
            mtp.read_active(r, mtp_seq_len.unwrap_or_default())?;
        }
        r.finish_trailer().map_err(std::io::Error::from)?;
        // Commit: fresh write epochs, restored hidden column, healthy cache.
        self.seq.cache_mut().commit_restored_state(n, mtp_seq_len);
        self.stage_digests.clear();
        self.projected_logit_cols = 0;
        self.accel_gdn_snap_pass_seq = None;
        self.seq.draft_mut().clear();
        if let Some(saved) = last_trunk_hidden {
            self.seq.trunk_mut().buffer_mut()[..hidden].copy_from_slice(&saved);
            self.seq.trunk_mut().set_valid(n - 1, 1);
        } else {
            self.seq.trunk_mut().clear();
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

impl DraftHead for Qwen35Runner {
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
        self.stage_digests.clear();
        if trunk_col >= self.seq.trunk().cols() {
            return Err(ModelError::InvalidTrunkColumn {
                col: trunk_col,
                available: self.seq.trunk().cols(),
            });
        }
        let d = self.scratch.dims;
        let start = trunk_col * d.hidden;
        let end = start + d.hidden;
        self.prepare_mtp_fused_from_trunk_slice(weights, draft_token, start, end)?;
        self.run_mtp_body_atomic(weights, pos)?;
        Ok(&self.scratch.logits[..d.vocab])
    }

    fn forward_mtp_draft_from_mtp_hidden(
        &mut self,
        weights: &mut Self::Weights,
        draft_token: u32,
        pos: u32,
    ) -> Result<&[f32], Self::Error> {
        self.stage_digests.clear();
        if self.seq.draft().pos().is_none() {
            return Err(ModelError::MtpHiddenUnavailable);
        }
        self.validate_mtp_preconditions(draft_token)?;
        let d = self.scratch.dims;
        let eps = self.config.rms_norm_eps();
        let norm_conv = weights.norm_convention();
        weights.embed_token(draft_token, &mut self.scratch.normed[..d.hidden])?;
        let enorm_w = weights.mtp_enorm_weight()?;
        let hnorm_w = weights.mtp_hnorm_weight()?;
        mtp_fuse_inputs(
            &self.scratch.normed[..d.hidden],
            self.seq.draft().values(),
            enorm_w,
            hnorm_w,
            norm_conv,
            eps,
            &mut self.scratch.mtp_fused,
        )?;
        self.run_mtp_body_atomic(weights, pos)?;
        Ok(&self.scratch.logits[..d.vocab])
    }

    fn sync_mtp_kv_from_trunk_col(
        &mut self,
        weights: &mut Self::Weights,
        next_token: u32,
        trunk_col: usize,
        pos: u32,
    ) -> Result<(), Self::Error> {
        self.stage_digests.clear();
        if trunk_col >= self.seq.trunk().cols() {
            return Err(ModelError::InvalidTrunkColumn {
                col: trunk_col,
                available: self.seq.trunk().cols(),
            });
        }
        let d = self.scratch.dims;
        let start = trunk_col * d.hidden;
        let end = start + d.hidden;

        self.prepare_mtp_fused_from_trunk_slice(weights, next_token, start, end)?;

        let one_col = ColumnBatch::new(1).map_err(|_| ModelError::InternalInvariant)?;
        let eps = self.config.rms_norm_eps();
        let norm_conv = weights.norm_convention();
        let attn_spec = self.config.attention();

        weights.project_linear(
            ProjectionOp::MtpEhProj,
            one_col,
            &self.scratch.mtp_fused,
            &mut self.scratch.hidden[..d.hidden],
        )?;
        let mtp_attn_norm_w = weights.mtp_attn_norm_weight()?;
        rms_norm_with_convention(
            &self.scratch.hidden[..d.hidden],
            mtp_attn_norm_w,
            norm_conv,
            eps,
            &mut self.scratch.normed[..d.hidden],
        )?;
        let normed_in = &self.scratch.normed[..d.hidden];
        weights.project_linear(
            ProjectionOp::MtpAttnK,
            one_col,
            normed_in,
            &mut self.scratch.k_proj[..d.kv_dim],
        )?;
        weights.project_linear(
            ProjectionOp::MtpAttnV,
            one_col,
            normed_in,
            &mut self.scratch.v_proj[..d.kv_dim],
        )?;
        let k_norm_w = weights.mtp_k_norm_weight()?;
        prepare_k_step(
            attn_spec,
            &self.rope,
            MropePosition::text(pos),
            &self.scratch.k_proj[..d.kv_dim],
            k_norm_w,
            norm_conv,
            eps,
            &mut self.scratch.k_normed,
        )?;
        let mtp_kv = self
            .seq
            .cache_mut()
            .mtp_kv_mut()
            .ok_or(ModelError::MtpNotConfigured)?;
        mtp_kv.append_token(&self.scratch.k_normed, &self.scratch.v_proj[..d.kv_dim])?;
        self.seq.cache_mut().record_mtp_advance();
        self.seq.draft_mut().clear();
        Ok(())
    }

    fn rollback_mtp_to(
        &mut self,
        _weights: &mut Self::Weights,
        new_seq_len: usize,
    ) -> Result<(), Self::Error> {
        self.stage_digests.clear();
        self.seq.cache_mut().rollback_mtp_to(new_seq_len)?;
        self.seq.draft_mut().clear();
        Ok(())
    }
}

impl StageDigest for Qwen35Runner {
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

/// Deterministic greedy token selector (first-maximum tie-break, rejects non-finite logits).
pub fn argmax_token(logits: &[f32]) -> Result<u32, ModelError> {
    if logits.is_empty() {
        return Err(ModelError::EmptyLogits);
    }
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if !val.is_finite() {
            return Err(ModelError::Math(MathError::NonFiniteValue));
        }
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    u32::try_from(best_idx).map_err(|_| ModelError::CapacityOverflow)
}

#[inline]
fn add_in_place(dst: &mut [f32], src: &[f32]) -> Result<(), ModelError> {
    if dst.len() != src.len() {
        return Err(ModelError::DimensionMismatch {
            expected: dst.len(),
            actual: src.len(),
        });
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        let sum = *d + s;
        if !sum.is_finite() {
            return Err(ModelError::Math(MathError::NonFiniteValue));
        }
        *d = sum;
    }
    Ok(())
}

/// Errors produced by `Qwen35Runner` and weight providers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelError {
    InvalidColumnCount {
        actual: usize,
        max: usize,
    },
    DecodeBatchSequenceMismatch {
        seqs: usize,
        tokens: usize,
    },
    InvalidTrunkColumn {
        col: usize,
        available: usize,
    },
    TokenOutOfRange {
        token_id: u32,
        vocab_size: usize,
    },
    DimensionMismatch {
        expected: usize,
        actual: usize,
    },
    EmptyLogits,
    MtpNotConfigured,
    MtpHiddenUnavailable,
    UnsupportedMtpConfig,
    /// A sequence checkpoint cannot be captured: the runner or the weights hold
    /// single-conversation state on an accelerator.
    CheckpointUnsupported,
    /// A sequence checkpoint needs a captured trunk position of at least one token.
    CheckpointEmpty,
    /// A streamed sequence state or checkpoint failed a header, framing, or geometry check
    /// against this runner's configuration.
    StateFormat(&'static str),
    CapacityOverflow,
    InternalInvariant,
    WeightProvider(&'static str),
    /// A conversation cannot be swapped in: the reason says why.
    SequenceNotSwappable(&'static str),
    Cache(CacheError),
    Attention(AttentionError),
    Gdn(GdnError),
    Math(MathError),
    /// Grammar-constrained sampling failed: masking found no viable token, or the chosen
    /// token left no live parse.
    Grammar(crate::grammar::GrammarError),
}

impl From<StateIoError> for ModelError {
    fn from(err: StateIoError) -> Self {
        Self::Cache(CacheError::Stream(err.to_string()))
    }
}

impl From<std::io::Error> for ModelError {
    fn from(err: std::io::Error) -> Self {
        Self::Cache(CacheError::Stream(err.to_string()))
    }
}

impl From<CacheError> for ModelError {
    fn from(value: CacheError) -> Self {
        Self::Cache(value)
    }
}

impl From<AttentionError> for ModelError {
    fn from(value: AttentionError) -> Self {
        Self::Attention(value)
    }
}

impl From<GdnError> for ModelError {
    fn from(value: GdnError) -> Self {
        Self::Gdn(value)
    }
}

impl From<MathError> for ModelError {
    fn from(value: MathError) -> Self {
        Self::Math(value)
    }
}

impl From<crate::grammar::GrammarError> for ModelError {
    fn from(value: crate::grammar::GrammarError) -> Self {
        Self::Grammar(value)
    }
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidColumnCount { actual, max } => {
                write!(
                    f,
                    "token batch length {actual} outside valid range 1..={max}"
                )
            }
            Self::DecodeBatchSequenceMismatch { seqs, tokens } => write!(
                f,
                "decode batch sequence count {seqs} does not match token count {tokens}"
            ),
            Self::InvalidTrunkColumn { col, available } => write!(
                f,
                "requested trunk column {col} out of range (last pass had {available} columns)"
            ),
            Self::TokenOutOfRange {
                token_id,
                vocab_size,
            } => write!(f, "token_id {token_id} out of vocab range ({vocab_size})"),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::EmptyLogits => write!(f, "logits slice cannot be empty"),
            Self::MtpNotConfigured => write!(f, "MTP draft layer is not configured on this model"),
            Self::MtpHiddenUnavailable => {
                write!(
                    f,
                    "no valid prior MTP hidden state available for chained drafting"
                )
            }
            Self::UnsupportedMtpConfig => write!(
                f,
                "unsupported MTP config (runner supports 0 or 1 layer with shared embeddings)"
            ),
            Self::CheckpointUnsupported => write!(
                f,
                "sequence checkpoints are unavailable while accelerator-resident state holds one conversation"
            ),
            Self::CheckpointEmpty => {
                write!(
                    f,
                    "a sequence checkpoint needs a trunk position of at least 1"
                )
            }
            Self::StateFormat(what) => {
                write!(f, "streamed sequence state rejected: {what}")
            }
            Self::CapacityOverflow => write!(f, "model buffer capacity overflow"),
            Self::InternalInvariant => write!(f, "internal runner state invariant violated"),
            Self::WeightProvider(msg) => write!(f, "weight provider error: {msg}"),
            Self::SequenceNotSwappable(msg) => write!(f, "cannot swap conversation: {msg}"),
            Self::Cache(err) => write!(f, "cache error: {err}"),
            Self::Attention(err) => write!(f, "attention error: {err}"),
            Self::Gdn(err) => write!(f, "GDN error: {err}"),
            Self::Math(err) => write!(f, "math error: {err}"),
            Self::Grammar(err) => write!(f, "grammar error: {err}"),
        }
    }
}

impl std::error::Error for ModelError {}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_core::config::{AttentionSpec, LinearAttentionSpec, MtpSpec, RopeSpec};

    pub(super) struct SyntheticWeights {
        unit_hidden: Vec<f32>,
        unit_head: Vec<f32>,
        unit_vhead: Vec<f32>,
        gdn_conv: Vec<f32>,
        gdn_a: Vec<f32>,
        gdn_dt: Vec<f32>,
        fail_on_op: Option<ProjectionOp>,
        pub(super) has_accel: bool,
    }

    impl SyntheticWeights {
        pub(super) fn new(cfg: &ModelConfig) -> Self {
            let lin = cfg.linear_attention();
            let conv_dim = lin.num_key_heads() * lin.key_head_dim() * 2
                + lin.num_value_heads() * lin.value_head_dim();
            let mut gdn_conv = vec![0.0_f32; conv_dim * lin.conv_kernel_dim()];
            for ch in 0..conv_dim {
                let k = lin.conv_kernel_dim();
                gdn_conv[ch * k + (k - 1)] = 0.7;
                if k >= 2 {
                    gdn_conv[ch * k + (k - 2)] = 0.2;
                }
            }
            Self {
                unit_hidden: vec![1.0_f32; cfg.hidden_size()],
                unit_head: vec![1.0_f32; cfg.attention().head_dim()],
                unit_vhead: vec![1.0_f32; lin.value_head_dim()],
                gdn_conv,
                gdn_a: vec![-0.5_f32; lin.num_value_heads()],
                gdn_dt: vec![0.1_f32; lin.num_value_heads()],
                fail_on_op: None,
                has_accel: false,
            }
        }

        fn deterministic_matmul(
            seed: u32,
            in_dim: usize,
            out_dim: usize,
            columns: ColumnBatch,
            input: &[f32],
            output: &mut [f32],
        ) {
            let k = columns.get();
            for c in 0..k {
                let x = &input[c * in_dim..(c + 1) * in_dim];
                let y = &mut output[c * out_dim..(c + 1) * out_dim];
                for (row, dst) in y.iter_mut().enumerate() {
                    let mut acc = 0.0_f32;
                    for (col, &xv) in x.iter().enumerate() {
                        let h = ((seed
                            .wrapping_mul(2654435761)
                            .wrapping_add((row as u32).wrapping_mul(40503))
                            .wrapping_add((col as u32).wrapping_mul(12289)))
                            >> 16)
                            & 0xff;
                        let w = ((h as f32) - 128.0) * 0.002;
                        acc = w.mul_add(xv, acc);
                    }
                    *dst = acc;
                }
            }
        }
    }

    impl Qwen35Weights for SyntheticWeights {
        fn has_accel_state(&self) -> bool {
            self.has_accel
        }
        fn norm_convention(&self) -> RmsNormConvention {
            RmsNormConvention::Effective
        }
        fn gdn_decay_convention(&self) -> GdnDecayConvention {
            GdnDecayConvention::NegExpA
        }
        fn gdn_head_mapping(&self) -> GdnHeadMapping {
            GdnHeadMapping::Cyclic
        }
        fn embed_token(&mut self, token_id: u32, out: &mut [f32]) -> Result<(), ModelError> {
            for (i, dst) in out.iter_mut().enumerate() {
                let phase = ((token_id as usize * 17 + i * 3) % 31) as f32;
                *dst = (phase - 15.0) * 0.05;
            }
            Ok(())
        }
        fn project_linear(
            &mut self,
            op: ProjectionOp,
            columns: ColumnBatch,
            input: &[f32],
            output: &mut [f32],
        ) -> Result<(), ModelError> {
            if self.fail_on_op == Some(op) {
                return Err(ModelError::WeightProvider("injected projection failure"));
            }
            let k = columns.get();
            let in_dim = input.len() / k;
            let out_dim = output.len() / k;
            let seed = match op {
                ProjectionOp::FullAttnQ(l) => 100 + l.get() as u32,
                ProjectionOp::FullAttnK(l) => 200 + l.get() as u32,
                ProjectionOp::FullAttnV(l) => 300 + l.get() as u32,
                ProjectionOp::FullAttnO(l) => 400 + l.get() as u32,
                ProjectionOp::LinearAttnQkv(l) => 500 + l.get() as u32,
                ProjectionOp::LinearAttnZ(l) => 600 + l.get() as u32,
                ProjectionOp::LinearAttnAlpha(l) => 700 + l.get() as u32,
                ProjectionOp::LinearAttnBeta(l) => 800 + l.get() as u32,
                ProjectionOp::LinearAttnOut(l) => 900 + l.get() as u32,
                ProjectionOp::FfnGate(l) => 1000 + l.get() as u32,
                ProjectionOp::FfnUp(l) => 1100 + l.get() as u32,
                ProjectionOp::FfnDown(l) => 1200 + l.get() as u32,
                ProjectionOp::OutputHead | ProjectionOp::MtpOutputHead => 1300,
                ProjectionOp::MtpEhProj => 1400,
                ProjectionOp::MtpAttnQ => 1401,
                ProjectionOp::MtpAttnK => 1402,
                ProjectionOp::MtpAttnV => 1403,
                ProjectionOp::MtpAttnO => 1404,
                ProjectionOp::MtpFfnGate => 1405,
                ProjectionOp::MtpFfnUp => 1406,
                ProjectionOp::MtpFfnDown => 1407,
            };
            Self::deterministic_matmul(seed, in_dim, out_dim, columns, input, output);
            Ok(())
        }
        fn attn_norm_weight(&self, _layer: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn post_attn_norm_weight(&self, _layer: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn q_norm_weight(&self, _layer: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.unit_head)
        }
        fn k_norm_weight(&self, _layer: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.unit_head)
        }
        fn gdn_conv_weight(&self, _layer: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.gdn_conv)
        }
        fn gdn_a_param(&self, _layer: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.gdn_a)
        }
        fn gdn_dt_bias(&self, _layer: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.gdn_dt)
        }
        fn gdn_norm_weight(&self, _layer: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.unit_vhead)
        }
        fn output_norm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn mtp_enorm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn mtp_hnorm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn mtp_attn_norm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn mtp_post_attn_norm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn mtp_q_norm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_head)
        }
        fn mtp_k_norm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_head)
        }
        fn mtp_shared_head_norm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
    }

    pub(super) fn tiny_hybrid_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
        let attention = AttentionSpec::new(4, 2, 16, true)?;
        let linear = LinearAttentionSpec::new(4, 2, 8, 4, 8)?;
        let rope = RopeSpec::new(10_000.0, 8, 16, true, [2, 1, 1])?;
        Ok(ModelConfig::new(
            32,
            64,
            24,
            128,
            1e-6,
            false,
            0,
            vec![
                LayerKind::LinearAttention,
                LayerKind::LinearAttention,
                LayerKind::LinearAttention,
                LayerKind::FullAttention,
            ],
            attention,
            linear,
            rope,
            MtpSpec::new(1, false),
        )?)
    }

    #[test]
    fn batched_k3_forward_is_bit_identical_to_sequential_k1_and_mtp_preserves_trunk_hidden()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_hybrid_config()?;
        let vocab = cfg.vocab_size();
        let mut weights = SyntheticWeights::new(&cfg);
        let tokens = [3u32, 7, 19];

        let mut seq_runner = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        assert!(seq_runner.trunk_hidden_col(0).is_none());

        let mut seq_logits = Vec::with_capacity(tokens.len() * vocab);
        for &tok in &tokens {
            let logits = seq_runner.forward_columns(&mut weights, &[tok])?;
            seq_logits.extend_from_slice(logits);
        }
        assert_eq!(seq_runner.trunk_position(), 3);
        assert!(seq_runner.trunk_hidden_col(0).is_some());
        assert!(seq_runner.trunk_hidden_col(1).is_none());

        let mut batch_runner = Qwen35Runner::new_boxed(cfg, 32, KvPrecision::F32)?;
        let batch_logits = batch_runner
            .forward_all_column_logits(&mut weights, &tokens)?
            .to_vec();
        assert_eq!(batch_runner.trunk_position(), 3);
        assert!(batch_runner.trunk_hidden_col(2).is_some());
        assert!(batch_runner.trunk_hidden_col(3).is_none());

        for (idx, (&a, &b)) in seq_logits.iter().zip(batch_logits.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "batch invariance mismatch at logit {idx}: seq={a} vs batch={b}"
            );
        }

        // Zero-copy MTP draft must not overwrite `trunk_hidden_col`.
        let saved_trunk_h = batch_runner
            .trunk_hidden_col(2)
            .ok_or("missing trunk col 2")?
            .to_vec();
        let next_tok = argmax_token(&batch_logits[2 * vocab..3 * vocab])?;
        let mtp_logits = batch_runner
            .forward_mtp_draft_from_trunk_col(&mut weights, next_tok, 2, 2)?
            .to_vec();
        let draft_tok = argmax_token(&mtp_logits)?;
        assert!((draft_tok as usize) < vocab);
        assert_eq!(batch_runner.mtp_position(), Some(1));
        assert_eq!(
            batch_runner.trunk_hidden_col(2),
            Some(saved_trunk_h.as_slice())
        );

        // MTP failure after KV append rolls back mtp_position cleanly.
        weights.fail_on_op = Some(ProjectionOp::MtpFfnDown);
        assert!(
            batch_runner
                .forward_mtp_draft_from_trunk_col(&mut weights, draft_tok, 2, 3)
                .is_err()
        );
        assert_eq!(batch_runner.mtp_position(), Some(1));

        // Trunk mid-pass failure poisons cache until reset().
        weights.fail_on_op = Some(ProjectionOp::OutputHead);
        assert!(batch_runner.forward_columns(&mut weights, &[1]).is_err());
        weights.fail_on_op = None;
        assert_eq!(
            batch_runner.forward_columns(&mut weights, &[1]),
            Err(ModelError::Cache(CacheError::Poisoned))
        );
        batch_runner.reset(&mut weights)?;
        assert!(batch_runner.trunk_hidden_col(0).is_none());
        assert!(batch_runner.forward_columns(&mut weights, &[1]).is_ok());
        Ok(())
    }

    #[test]
    fn full_qwen3_8_27b_runner_allocates_safely_in_debug_mode()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = ModelConfig::qwen3_8_27b()?;
        let runner = Qwen35Runner::new_boxed(cfg, 64, KvPrecision::Q8_0)?;
        assert_eq!(runner.trunk_position(), 0);
        Ok(())
    }

    #[test]
    fn trunk_snapshot_rollback_and_mtp_kv_sync_are_bit_exact()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_hybrid_config()?;
        let mut weights = SyntheticWeights::new(&cfg);
        let vocab = cfg.vocab_size();

        // Reference sequential K=1 path: [5, 11, 23].
        let mut ref_runner = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let _ = ref_runner.forward_columns(&mut weights, &[5])?;
        let _ = ref_runner.forward_columns(&mut weights, &[11])?;
        let ref_after_rollback = ref_runner.forward_columns(&mut weights, &[23])?.to_vec();

        // Speculative path: [5], then K=2 [11, 17 (wrong draft)] with snapshot after col 0,
        // rollback to post-11 state, then verify [23] matches K=1 bit-for-bit!
        let mut spec_runner = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let mut snap = spec_runner.allocate_trunk_snapshot()?;
        assert!(!snap.is_valid());
        let _ = spec_runner.forward_columns(&mut weights, &[5])?;
        spec_runner.forward_verify_batch(&mut weights, &[11, 17], &mut snap)?;
        assert!(snap.is_valid());
        assert_eq!(spec_runner.trunk_position(), 3);
        assert_eq!(snap.trunk_position(), 2);

        spec_runner.restore_trunk(&mut weights, &snap)?;
        assert_eq!(spec_runner.trunk_position(), 2);
        assert!(spec_runner.trunk_hidden_col(0).is_some());
        assert!(spec_runner.trunk_hidden_col(1).is_none());

        let spec_after_rollback = spec_runner.forward_columns(&mut weights, &[23])?.to_vec();
        assert_eq!(spec_runner.trunk_position(), 3);
        for (idx, (&a, &b)) in ref_after_rollback
            .iter()
            .zip(spec_after_rollback.iter())
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "rollback mismatch at logit {idx}: ref={a} vs spec={b}"
            );
        }

        // Verify sync_mtp_kv_from_trunk_col matches full forward_mtp_draft_from_trunk_col bit-for-bit.
        let mut mtp_full = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let mut mtp_fast = Qwen35Runner::new_boxed(cfg, 32, KvPrecision::F32)?;
        let _ = mtp_full.forward_columns(&mut weights, &[5, 11])?;
        let _ = mtp_fast.forward_columns(&mut weights, &[5, 11])?;

        let _ = mtp_full.forward_mtp_draft_from_trunk_col(&mut weights, 11, 0, 0)?;
        let full_logits = mtp_full
            .forward_mtp_draft_from_trunk_col(&mut weights, 23, 1, 1)?
            .to_vec();

        mtp_fast.sync_mtp_kv_from_trunk_col(&mut weights, 11, 0, 0)?;
        let fast_logits = mtp_fast
            .forward_mtp_draft_from_trunk_col(&mut weights, 23, 1, 1)?
            .to_vec();

        assert_eq!(full_logits.len(), vocab);
        for (idx, (&a, &b)) in full_logits.iter().zip(fast_logits.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "MTP KV sync mismatch at logit {idx}: full={a} vs fast={b}"
            );
        }
        Ok(())
    }

    #[test]
    fn trunk_snapshot_rejects_cross_cache_stale_reset_divergent_branch_and_preserves_on_precond_err()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_hybrid_config()?;
        let mut weights = SyntheticWeights::new(&cfg);

        let mut runner_a = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let mut runner_b = Qwen35Runner::new_boxed(cfg, 32, KvPrecision::F32)?;
        let mut snap_a = runner_a.allocate_trunk_snapshot()?;
        let mut snap_a2 = runner_a.allocate_trunk_snapshot()?;

        runner_a.forward_verify_batch(&mut weights, &[3, 7], &mut snap_a)?;
        let _ = runner_b.forward_columns(&mut weights, &[3, 7])?;

        // 0. Verify-batch column bounds (`2..=MAX_DECODE_COLUMNS`).
        assert!(matches!(
            runner_a.forward_verify_batch(&mut weights, &[5], &mut snap_a2),
            Err(ModelError::InvalidColumnCount { actual: 1, .. })
        ));
        assert!(matches!(
            runner_a.forward_verify_batch(
                &mut weights,
                &[1u32; MAX_DECODE_COLUMNS + 1],
                &mut snap_a2,
            ),
            Err(ModelError::InvalidColumnCount {
                actual,
                max: MAX_DECODE_COLUMNS,
            }) if actual == MAX_DECODE_COLUMNS + 1
        ));

        // 1. Cross-cache rejection (both on capture and on restore).
        assert_eq!(
            runner_b.restore_trunk(&mut weights, &snap_a),
            Err(ModelError::Cache(CacheError::InvalidSnapshot))
        );
        assert_eq!(
            runner_b.forward_verify_batch(&mut weights, &[5, 6], &mut snap_a),
            Err(ModelError::Cache(CacheError::InvalidSnapshot))
        );
        // Failed precondition on runner_b did not corrupt `snap_a`.
        assert!(snap_a.is_valid());

        // 2. Precondition error on owning runner (TokenOutOfRange) must preserve `snap_a`.
        let bad_tok = runner_a.config().vocab_size() as u32;
        assert!(
            runner_a
                .forward_verify_batch(&mut weights, &[bad_tok, 5], &mut snap_a)
                .is_err()
        );
        assert!(snap_a.is_valid());

        // 3. Intervening pass clears `trunk_hidden_col` upon restoring an earlier snapshot.
        runner_a.forward_verify_batch(&mut weights, &[9, 12], &mut snap_a2)?;
        assert!(snap_a2.is_valid());
        runner_a.restore_trunk(&mut weights, &snap_a)?;
        assert_eq!(runner_a.trunk_position(), 1);
        assert!(runner_a.trunk_hidden_col(0).is_none());

        // 4. Divergent branch: `snap_a2` from the discarded branch must be rejected even after advancing.
        let _ = runner_a.forward_columns(&mut weights, &[4, 8, 10])?;
        assert_eq!(
            runner_a.restore_trunk(&mut weights, &snap_a2),
            Err(ModelError::Cache(CacheError::InvalidSnapshot))
        );

        // 5. Post-reset stale snapshot must be rejected even after new sequence reaches same position.
        runner_a.forward_verify_batch(&mut weights, &[1, 2], &mut snap_a)?;
        runner_a.reset(&mut weights)?;
        let _ = runner_a.forward_columns(&mut weights, &[1, 2, 3, 4, 5, 6])?;
        assert_eq!(
            runner_a.restore_trunk(&mut weights, &snap_a),
            Err(ModelError::Cache(CacheError::InvalidSnapshot))
        );
        Ok(())
    }

    /// Runs one unit of a conversation: a trunk token (syncing MTP during the prompt, drafting
    /// from the trunk column during decode) when `chain` is false, the chained draft from the
    /// draft hidden state when `chain` is true. Returns whether the conversation finished.
    fn conversation_unit(
        runner: &mut Qwen35Runner,
        weights: &mut SyntheticWeights,
        prompt: &[u32],
        state: &mut (usize, u32, usize, Vec<u32>),
        chain: bool,
    ) -> Result<bool, Box<dyn std::error::Error>> {
        const DECODE_STEPS: usize = 5;
        let (fed, next, decoded, bits) = state;
        let vocab = runner.config().vocab_size();
        let pos = u32::try_from(runner.trunk_position())?;
        if chain {
            if *fed < prompt.len() {
                return Ok(false);
            }
            let verified = runner.mtp_position().ok_or("no MTP")?;
            let chained = runner.forward_mtp_draft_from_mtp_hidden(weights, 1, pos)?;
            bits.extend(chained.iter().map(|v| v.to_bits()));
            runner.rollback_mtp_to(weights, verified)?;
            return Ok(*decoded == DECODE_STEPS);
        }
        let logits = runner.forward_columns(weights, &[*next])?;
        bits.extend(logits[..vocab].iter().map(|v| v.to_bits()));
        let greedy = argmax_token(&logits[..vocab])?;
        *fed += 1;
        if *fed < prompt.len() {
            *next = prompt[*fed];
            runner.sync_mtp_kv_from_trunk_col(weights, *next, 0, pos)?;
            return Ok(false);
        }
        *next = greedy;
        *decoded += 1;
        let draft = runner.forward_mtp_draft_from_trunk_col(weights, *next, 0, pos)?;
        bits.extend(draft.iter().map(|v| v.to_bits()));
        Ok(false)
    }

    #[test]
    fn interleaved_conversations_match_their_solo_runs() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_hybrid_config()?;
        let mut weights = SyntheticWeights::new(&cfg);
        let prompts: [&[u32]; 2] = [&[2, 5, 9, 13, 17, 21, 1], &[6, 3, 7]];

        let mut solo = Vec::new();
        for prompt in prompts {
            let mut runner = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
            let mut state = (0usize, prompt[0], 0usize, Vec::new());
            loop {
                conversation_unit(&mut runner, &mut weights, prompt, &mut state, false)?;
                if conversation_unit(&mut runner, &mut weights, prompt, &mut state, true)? {
                    break;
                }
            }
            solo.push(state.3);
        }

        // Swap after every unit so the trunk columns and the draft hidden state of each
        // conversation must survive the other conversation's run.
        let mut runner = Qwen35Runner::new_boxed(cfg, 32, KvPrecision::F32)?;
        let mut parked = runner.new_sequence()?;
        let mut states = prompts.map(|p| (0usize, p[0], 0usize, Vec::new()));
        let mut finished = [false, false];
        let mut bound = 0usize;
        while !finished.iter().all(|&f| f) {
            for chain in [false, true] {
                for i in 0..2 {
                    if finished[i] {
                        continue;
                    }
                    if bound != i {
                        runner.swap_sequence(&mut parked)?;
                        bound = i;
                    }
                    finished[i] = conversation_unit(
                        &mut runner,
                        &mut weights,
                        prompts[i],
                        &mut states[i],
                        chain,
                    )?;
                }
            }
        }
        for (i, (state, solo_bits)) in states.iter().zip(solo.iter()).enumerate() {
            assert!(
                state.3 == *solo_bits,
                "conversation {i}: interleaved logits differ from the solo run"
            );
        }
        Ok(())
    }

    #[test]
    fn multi_step_mtp_speculative_decode_matches_k1_greedy_identically()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_hybrid_config()?;
        let vocab = cfg.vocab_size();
        let mut weights = SyntheticWeights::new(&cfg);
        let prompt = [2u32, 5, 9, 13, 17, 21, 1, 6, 3, 7];
        let max_tokens = 11usize;

        // Reference K=1 greedy decode.
        let mut ref_runner = Qwen35Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
        let mut next_tok = 0u32;
        for chunk in prompt.chunks(MAX_DECODE_COLUMNS) {
            let logits = ref_runner.forward_columns(&mut weights, chunk)?;
            next_tok = argmax_token(logits)?;
        }
        let mut ref_gen = Vec::with_capacity(max_tokens);
        for step in 0..max_tokens {
            ref_gen.push(next_tok);
            if step + 1 >= max_tokens {
                break;
            }
            let logits = ref_runner.forward_columns(&mut weights, &[next_tok])?;
            next_tok = argmax_token(logits)?;
        }

        // Speculative K=2 MTP decode (exercises chunked prefill sync, rejections, rollbacks, and rem==1).
        let mut mtp_runner = Qwen35Runner::new_boxed(cfg, 64, KvPrecision::F32)?;
        let mut snap = mtp_runner.allocate_trunk_snapshot()?;
        let mut chunk_start = 0usize;
        let mut last_chunk_len = 0usize;
        let mut first_tok = 0u32;
        for chunk in prompt.chunks(MAX_DECODE_COLUMNS) {
            let logits = mtp_runner.forward_columns(&mut weights, chunk)?;
            first_tok = argmax_token(logits)?;
            for c in 0..chunk.len() {
                if let Some(&next_p) = prompt.get(chunk_start + c + 1) {
                    mtp_runner.sync_mtp_kv_from_trunk_col(
                        &mut weights,
                        next_p,
                        c,
                        u32::try_from(chunk_start + c)?,
                    )?;
                }
            }
            last_chunk_len = chunk.len();
            chunk_start += chunk.len();
        }

        let mut mtp_gen = vec![first_tok];
        let mut cur_tok = first_tok;
        let mut cur_h_col = last_chunk_len - 1;
        let mut cur_h_pos = u32::try_from(mtp_runner.trunk_position() - 1)?;

        while mtp_gen.len() < max_tokens {
            let rem = max_tokens - mtp_gen.len();
            let trunk_pos = mtp_runner.trunk_position();
            if rem < 2 {
                let logits = mtp_runner.forward_columns(&mut weights, &[cur_tok])?;
                mtp_gen.push(argmax_token(&logits[..vocab])?);
                break;
            }
            let mtp_logits = mtp_runner.forward_mtp_draft_from_trunk_col(
                &mut weights,
                cur_tok,
                cur_h_col,
                cur_h_pos,
            )?;
            let d1 = argmax_token(mtp_logits)?;
            let pos_t0 = u32::try_from(trunk_pos)?;
            mtp_runner.forward_verify_batch(&mut weights, &[cur_tok, d1], &mut snap)?;
            let v1 = argmax_token(mtp_runner.project_logits(&mut weights, 0)?)?;
            let v2 = argmax_token(mtp_runner.project_logits(&mut weights, 1)?)?;
            if v1 == d1 {
                mtp_gen.push(d1);
                if mtp_gen.len() >= max_tokens {
                    break;
                }
                mtp_gen.push(v2);
                mtp_runner.sync_mtp_kv_from_trunk_col(&mut weights, d1, 0, pos_t0)?;
                cur_tok = v2;
                cur_h_col = 1;
                cur_h_pos = pos_t0 + 1;
            } else {
                mtp_runner.restore_trunk(&mut weights, &snap)?;
                mtp_gen.push(v1);
                cur_tok = v1;
                cur_h_col = 0;
                cur_h_pos = pos_t0;
            }
        }

        assert_eq!(mtp_gen, ref_gen);
        Ok(())
    }

    #[test]
    fn accelerator_state_hooks_match_host_and_rollback_identically()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::cache::LayerKvBuffer;
        use fwe_core::gdn::GdnLayerState;

        struct MockAccelWeights {
            inner: SyntheticWeights,
            cfg: ModelConfig,
            accel_kv: Vec<Option<LayerKvBuffer>>,
            accel_gdn: Vec<Option<Box<GdnLayerState>>>,
            accel_gdn_snap: Vec<Option<(Vec<f32>, Vec<f32>)>>,
            scores_scratch: Vec<f32>,
            conv_scratch: Vec<f32>,
            gqa_hits: usize,
            gdn_hits: usize,
            restores: usize,
        }

        impl MockAccelWeights {
            fn new(cfg: &ModelConfig, max_seq: usize) -> Result<Self, Box<dyn std::error::Error>> {
                let inner = SyntheticWeights::new(cfg);
                let mut accel_kv = Vec::with_capacity(cfg.num_layers());
                let mut accel_gdn = Vec::with_capacity(cfg.num_layers());
                let mut accel_gdn_snap = Vec::with_capacity(cfg.num_layers());
                let lin = cfg.linear_attention();
                let conv_dim = 2 * lin.num_key_heads() * lin.key_head_dim()
                    + lin.num_value_heads() * lin.value_head_dim();
                for &kind in cfg.layer_kinds() {
                    match kind {
                        LayerKind::FullAttention => {
                            accel_kv.push(Some(LayerKvBuffer::new(
                                cfg.attention(),
                                max_seq,
                                KvPrecision::F32,
                            )?));
                            accel_gdn.push(None);
                            accel_gdn_snap.push(None);
                        }
                        LayerKind::LinearAttention => {
                            let st = GdnLayerState::new_boxed(lin)?;
                            let snap = (
                                vec![0.0_f32; st.conv_window().len()],
                                vec![0.0_f32; st.recurrent_state().len()],
                            );
                            accel_kv.push(None);
                            accel_gdn.push(Some(st));
                            accel_gdn_snap.push(Some(snap));
                        }
                    }
                }
                Ok(Self {
                    inner,
                    cfg: cfg.clone(),
                    accel_kv,
                    accel_gdn,
                    accel_gdn_snap,
                    scores_scratch: vec![0.0_f32; max_seq],
                    conv_scratch: vec![0.0_f32; conv_dim],
                    gqa_hits: 0,
                    gdn_hits: 0,
                    restores: 0,
                })
            }
        }

        impl Qwen35Weights for MockAccelWeights {
            fn has_accel_state(&self) -> bool {
                true
            }
            fn norm_convention(&self) -> RmsNormConvention {
                self.inner.norm_convention()
            }
            fn gdn_decay_convention(&self) -> GdnDecayConvention {
                self.inner.gdn_decay_convention()
            }
            fn gdn_head_mapping(&self) -> GdnHeadMapping {
                self.inner.gdn_head_mapping()
            }
            fn embed_token(&mut self, token_id: u32, out: &mut [f32]) -> Result<(), ModelError> {
                self.inner.embed_token(token_id, out)
            }
            fn project_linear(
                &mut self,
                op: ProjectionOp,
                columns: ColumnBatch,
                input: &[f32],
                output: &mut [f32],
            ) -> Result<(), ModelError> {
                self.inner.project_linear(op, columns, input, output)
            }
            fn attn_norm_weight(&self, l: LayerIndex) -> Result<&[f32], ModelError> {
                self.inner.attn_norm_weight(l)
            }
            fn post_attn_norm_weight(&self, l: LayerIndex) -> Result<&[f32], ModelError> {
                self.inner.post_attn_norm_weight(l)
            }
            fn q_norm_weight(&self, l: LayerIndex) -> Result<&[f32], ModelError> {
                self.inner.q_norm_weight(l)
            }
            fn k_norm_weight(&self, l: LayerIndex) -> Result<&[f32], ModelError> {
                self.inner.k_norm_weight(l)
            }
            fn gdn_conv_weight(&self, l: LayerIndex) -> Result<&[f32], ModelError> {
                self.inner.gdn_conv_weight(l)
            }
            fn gdn_a_param(&self, l: LayerIndex) -> Result<&[f32], ModelError> {
                self.inner.gdn_a_param(l)
            }
            fn gdn_dt_bias(&self, l: LayerIndex) -> Result<&[f32], ModelError> {
                self.inner.gdn_dt_bias(l)
            }
            fn gdn_norm_weight(&self, l: LayerIndex) -> Result<&[f32], ModelError> {
                self.inner.gdn_norm_weight(l)
            }
            fn output_norm_weight(&self) -> Result<&[f32], ModelError> {
                self.inner.output_norm_weight()
            }
            fn mtp_enorm_weight(&self) -> Result<&[f32], ModelError> {
                self.inner.mtp_enorm_weight()
            }
            fn mtp_hnorm_weight(&self) -> Result<&[f32], ModelError> {
                self.inner.mtp_hnorm_weight()
            }
            fn mtp_attn_norm_weight(&self) -> Result<&[f32], ModelError> {
                self.inner.mtp_attn_norm_weight()
            }
            fn mtp_post_attn_norm_weight(&self) -> Result<&[f32], ModelError> {
                self.inner.mtp_post_attn_norm_weight()
            }
            fn mtp_q_norm_weight(&self) -> Result<&[f32], ModelError> {
                self.inner.mtp_q_norm_weight()
            }
            fn mtp_k_norm_weight(&self) -> Result<&[f32], ModelError> {
                self.inner.mtp_k_norm_weight()
            }
            fn mtp_shared_head_norm_weight(&self) -> Result<&[f32], ModelError> {
                self.inner.mtp_shared_head_norm_weight()
            }

            fn try_accel_gqa_step(
                &mut self,
                layer: LayerIndex,
                q_normed: &[f32],
                gate: Option<&[f32]>,
                k_normed: &[f32],
                v: &[f32],
                out: &mut [f32],
            ) -> Result<bool, ModelError> {
                let Some(kv) = self.accel_kv[layer.get()].as_mut() else {
                    return Ok(false);
                };
                kv.append_token(k_normed, v)?;
                let view = kv.as_view()?;
                gqa_decode_step(
                    self.cfg.attention(),
                    q_normed,
                    gate,
                    view,
                    &mut self.scores_scratch,
                    out,
                )?;
                self.gqa_hits += 1;
                Ok(true)
            }

            fn try_accel_gdn_step(
                &mut self,
                layer: LayerIndex,
                mixed_qkv_in: &[f32],
                z: &[f32],
                a: &[f32],
                b: &[f32],
                decay_convention: GdnDecayConvention,
                head_mapping: GdnHeadMapping,
                rms_norm_eps: f32,
                out: &mut [f32],
            ) -> Result<bool, ModelError> {
                let Some(gdn) = self.accel_gdn[layer.get()].as_mut() else {
                    return Ok(false);
                };
                let conv_w = self.inner.gdn_conv_weight(layer)?;
                let a_param = self.inner.gdn_a_param(layer)?;
                let dt_bias = self.inner.gdn_dt_bias(layer)?;
                let norm_w = self.inner.gdn_norm_weight(layer)?;
                gdn.causal_conv1d_step_silu(mixed_qkv_in, conv_w, &mut self.conv_scratch)?;
                gdn.recurrent_step(
                    &self.conv_scratch,
                    z,
                    a,
                    b,
                    a_param,
                    dt_bias,
                    decay_convention,
                    head_mapping,
                    norm_w,
                    rms_norm_eps,
                    out,
                )?;
                self.gdn_hits += 1;
                Ok(true)
            }

            fn capture_accel_gdn_snapshot(&mut self, layer: LayerIndex) -> Result<(), ModelError> {
                let i = layer.get();
                if let (Some(gdn), Some((sc, sr))) =
                    (self.accel_gdn[i].as_ref(), self.accel_gdn_snap[i].as_mut())
                {
                    sc.copy_from_slice(gdn.conv_window());
                    sr.copy_from_slice(gdn.recurrent_state());
                }
                Ok(())
            }

            fn restore_accel_trunk_snapshot(
                &mut self,
                new_seq_len: usize,
            ) -> Result<(), ModelError> {
                for kv in self.accel_kv.iter_mut().flatten() {
                    kv.rollback_to(new_seq_len)?;
                }
                for (gdn_opt, snap_opt) in self.accel_gdn.iter_mut().zip(self.accel_gdn_snap.iter())
                {
                    if let (Some(gdn), Some((sc, sr))) = (gdn_opt.as_mut(), snap_opt.as_ref()) {
                        gdn.restore_state(sc, sr)?;
                    }
                }
                self.restores += 1;
                Ok(())
            }

            fn reset_accel_state(&mut self) -> Result<(), ModelError> {
                for kv in self.accel_kv.iter_mut().flatten() {
                    kv.reset();
                }
                for gdn in self.accel_gdn.iter_mut().flatten() {
                    gdn.reset();
                }
                Ok(())
            }
        }

        let cfg = tiny_hybrid_config()?;
        let mut host_weights = SyntheticWeights::new(&cfg);
        let mut accel_weights = MockAccelWeights::new(&cfg, 32)?;

        let mut host_runner = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let mut accel_runner = Qwen35Runner::new_boxed(cfg, 32, KvPrecision::F32)?;

        let mut host_snap = host_runner.allocate_trunk_snapshot()?;
        let mut accel_snap = accel_runner.allocate_trunk_snapshot()?;

        // Prefill + speculative K=2 pass + rollback + continuation must match bit-for-bit.
        let _ = host_runner.forward_columns(&mut host_weights, &[2, 5, 9])?;
        let _ = accel_runner.forward_columns(&mut accel_weights, &[2, 5, 9])?;

        host_runner.forward_verify_batch(&mut host_weights, &[13, 17], &mut host_snap)?;
        accel_runner.forward_verify_batch(&mut accel_weights, &[13, 17], &mut accel_snap)?;

        // Overwriting the single device GDN snapshot slot with a second pass invalidates earlier snapshots.
        let mut accel_snap_stale = accel_runner.allocate_trunk_snapshot()?;
        accel_runner.forward_verify_batch(&mut accel_weights, &[3, 4], &mut accel_snap_stale)?;
        assert_eq!(
            accel_runner.restore_trunk(&mut accel_weights, &accel_snap),
            Err(ModelError::Cache(CacheError::InvalidSnapshot))
        );
        // Restore the latest device snapshot, then reset both runners and verify fresh rollback parity.
        accel_runner.restore_trunk(&mut accel_weights, &accel_snap_stale)?;
        host_runner.reset(&mut host_weights)?;
        accel_runner.reset(&mut accel_weights)?;

        let _ = host_runner.forward_columns(&mut host_weights, &[2, 5, 9])?;
        let _ = accel_runner.forward_columns(&mut accel_weights, &[2, 5, 9])?;
        host_runner.forward_verify_batch(&mut host_weights, &[13, 17], &mut host_snap)?;
        accel_runner.forward_verify_batch(&mut accel_weights, &[13, 17], &mut accel_snap)?;

        host_runner.restore_trunk(&mut host_weights, &host_snap)?;
        accel_runner.restore_trunk(&mut accel_weights, &accel_snap)?;
        assert_eq!(accel_weights.restores, 2);

        let host_after = host_runner
            .forward_all_column_logits(&mut host_weights, &[21, 1])?
            .to_vec();
        let accel_after = accel_runner
            .forward_all_column_logits(&mut accel_weights, &[21, 1])?
            .to_vec();
        assert_eq!(host_after.len(), accel_after.len());
        for (i, (&a, &b)) in host_after.iter().zip(accel_after.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "accel hook mismatch after rollback at {i}"
            );
        }
        assert!(accel_weights.gqa_hits > 0);
        assert!(accel_weights.gdn_hits > 0);

        // Reset + fresh sequence must also stay bit-identical.
        host_runner.reset(&mut host_weights)?;
        accel_runner.reset(&mut accel_weights)?;
        let host_fresh = host_runner
            .forward_all_column_logits(&mut host_weights, &[4, 8])?
            .to_vec();
        let accel_fresh = accel_runner
            .forward_all_column_logits(&mut accel_weights, &[4, 8])?
            .to_vec();
        for (i, (&a, &b)) in host_fresh.iter().zip(accel_fresh.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "accel mismatch after reset at {i}"
            );
        }
        Ok(())
    }

    #[test]
    fn fused_linear_mixer_and_chained_mtp_draft_match_host_identically()
    -> Result<(), Box<dyn std::error::Error>> {
        use fwe_core::gdn::GdnLayerState;

        struct FusedLinearWeights {
            inner: SyntheticWeights,
            cfg: ModelConfig,
            accel_gdn: Vec<Option<Box<GdnLayerState>>>,
            accel_gdn_snap: Vec<Option<(Vec<f32>, Vec<f32>)>>,
            fused_hits: usize,
        }

        impl FusedLinearWeights {
            fn new(cfg: &ModelConfig) -> Result<Self, Box<dyn std::error::Error>> {
                let lin = cfg.linear_attention();
                let mut accel_gdn = Vec::with_capacity(cfg.num_layers());
                let mut accel_gdn_snap = Vec::with_capacity(cfg.num_layers());
                for &kind in cfg.layer_kinds() {
                    if kind == LayerKind::LinearAttention {
                        let st = GdnLayerState::new_boxed(lin)?;
                        let snap = (
                            vec![0.0_f32; st.conv_window().len()],
                            vec![0.0_f32; st.recurrent_state().len()],
                        );
                        accel_gdn.push(Some(st));
                        accel_gdn_snap.push(Some(snap));
                    } else {
                        accel_gdn.push(None);
                        accel_gdn_snap.push(None);
                    }
                }
                Ok(Self {
                    inner: SyntheticWeights::new(cfg),
                    cfg: cfg.clone(),
                    accel_gdn,
                    accel_gdn_snap,
                    fused_hits: 0,
                })
            }
        }

        impl Qwen35Weights for FusedLinearWeights {
            fn has_accel_state(&self) -> bool {
                self.inner.has_accel_state()
            }
            fn norm_convention(&self) -> RmsNormConvention {
                self.inner.norm_convention()
            }
            fn gdn_decay_convention(&self) -> GdnDecayConvention {
                self.inner.gdn_decay_convention()
            }
            fn gdn_head_mapping(&self) -> GdnHeadMapping {
                self.inner.gdn_head_mapping()
            }
            fn embed_token(&mut self, token_id: u32, out: &mut [f32]) -> Result<(), ModelError> {
                self.inner.embed_token(token_id, out)
            }
            fn project_linear(
                &mut self,
                op: ProjectionOp,
                columns: ColumnBatch,
                input: &[f32],
                output: &mut [f32],
            ) -> Result<(), ModelError> {
                self.inner.project_linear(op, columns, input, output)
            }
            fn attn_norm_weight(&self, l: LayerIndex) -> Result<&[f32], ModelError> {
                self.inner.attn_norm_weight(l)
            }
            fn post_attn_norm_weight(&self, l: LayerIndex) -> Result<&[f32], ModelError> {
                self.inner.post_attn_norm_weight(l)
            }
            fn q_norm_weight(&self, l: LayerIndex) -> Result<&[f32], ModelError> {
                self.inner.q_norm_weight(l)
            }
            fn k_norm_weight(&self, l: LayerIndex) -> Result<&[f32], ModelError> {
                self.inner.k_norm_weight(l)
            }
            fn gdn_conv_weight(&self, l: LayerIndex) -> Result<&[f32], ModelError> {
                self.inner.gdn_conv_weight(l)
            }
            fn gdn_a_param(&self, l: LayerIndex) -> Result<&[f32], ModelError> {
                self.inner.gdn_a_param(l)
            }
            fn gdn_dt_bias(&self, l: LayerIndex) -> Result<&[f32], ModelError> {
                self.inner.gdn_dt_bias(l)
            }
            fn gdn_norm_weight(&self, l: LayerIndex) -> Result<&[f32], ModelError> {
                self.inner.gdn_norm_weight(l)
            }
            fn output_norm_weight(&self) -> Result<&[f32], ModelError> {
                self.inner.output_norm_weight()
            }
            fn mtp_enorm_weight(&self) -> Result<&[f32], ModelError> {
                self.inner.mtp_enorm_weight()
            }
            fn mtp_hnorm_weight(&self) -> Result<&[f32], ModelError> {
                self.inner.mtp_hnorm_weight()
            }
            fn mtp_attn_norm_weight(&self) -> Result<&[f32], ModelError> {
                self.inner.mtp_attn_norm_weight()
            }
            fn mtp_post_attn_norm_weight(&self) -> Result<&[f32], ModelError> {
                self.inner.mtp_post_attn_norm_weight()
            }
            fn mtp_q_norm_weight(&self) -> Result<&[f32], ModelError> {
                self.inner.mtp_q_norm_weight()
            }
            fn mtp_k_norm_weight(&self) -> Result<&[f32], ModelError> {
                self.inner.mtp_k_norm_weight()
            }
            fn mtp_shared_head_norm_weight(&self) -> Result<&[f32], ModelError> {
                self.inner.mtp_shared_head_norm_weight()
            }

            fn try_accel_linear_mixer(
                &mut self,
                layer: LayerIndex,
                columns: ColumnBatch,
                normed_in: &[f32],
                decay_convention: GdnDecayConvention,
                head_mapping: GdnHeadMapping,
                rms_norm_eps: f32,
                snap_col: Option<usize>,
                mixer_out: &mut [f32],
            ) -> Result<bool, ModelError> {
                let Some(gdn) = self.accel_gdn[layer.get()].as_mut() else {
                    return Ok(false);
                };
                let k = columns.get();
                let lin = self.cfg.linear_attention();
                let nv = lin.num_value_heads();
                let val_dim = nv * lin.value_head_dim();
                let conv_dim = 2 * lin.num_key_heads() * lin.key_head_dim() + val_dim;

                let mut qkv = vec![0.0_f32; k * conv_dim];
                let mut z = vec![0.0_f32; k * val_dim];
                let mut a = vec![0.0_f32; k * nv];
                let mut b = vec![0.0_f32; k * nv];
                let mut gdn_out = vec![0.0_f32; k * val_dim];
                let mut conv_out = vec![0.0_f32; conv_dim];

                self.inner.project_linear(
                    ProjectionOp::LinearAttnQkv(layer),
                    columns,
                    normed_in,
                    &mut qkv,
                )?;
                self.inner.project_linear(
                    ProjectionOp::LinearAttnZ(layer),
                    columns,
                    normed_in,
                    &mut z,
                )?;
                self.inner.project_linear(
                    ProjectionOp::LinearAttnAlpha(layer),
                    columns,
                    normed_in,
                    &mut a,
                )?;
                self.inner.project_linear(
                    ProjectionOp::LinearAttnBeta(layer),
                    columns,
                    normed_in,
                    &mut b,
                )?;
                let conv_w = self.inner.gdn_conv_weight(layer)?;
                let a_param = self.inner.gdn_a_param(layer)?;
                let dt_bias = self.inner.gdn_dt_bias(layer)?;
                let norm_w = self.inner.gdn_norm_weight(layer)?;
                for c in 0..k {
                    gdn.causal_conv1d_step_silu(
                        &qkv[c * conv_dim..(c + 1) * conv_dim],
                        conv_w,
                        &mut conv_out,
                    )?;
                    gdn.recurrent_step(
                        &conv_out,
                        &z[c * val_dim..(c + 1) * val_dim],
                        &a[c * nv..(c + 1) * nv],
                        &b[c * nv..(c + 1) * nv],
                        a_param,
                        dt_bias,
                        decay_convention,
                        head_mapping,
                        norm_w,
                        rms_norm_eps,
                        &mut gdn_out[c * val_dim..(c + 1) * val_dim],
                    )?;
                    if snap_col == Some(c)
                        && let Some((sc, sr)) = self.accel_gdn_snap[layer.get()].as_mut()
                    {
                        sc.copy_from_slice(gdn.conv_window());
                        sr.copy_from_slice(gdn.recurrent_state());
                    }
                }
                self.inner.project_linear(
                    ProjectionOp::LinearAttnOut(layer),
                    columns,
                    &gdn_out,
                    mixer_out,
                )?;
                self.fused_hits += 1;
                Ok(true)
            }

            fn restore_accel_trunk_snapshot(
                &mut self,
                _new_seq_len: usize,
            ) -> Result<(), ModelError> {
                for (gdn_opt, snap_opt) in self.accel_gdn.iter_mut().zip(self.accel_gdn_snap.iter())
                {
                    if let (Some(gdn), Some((sc, sr))) = (gdn_opt.as_mut(), snap_opt.as_ref()) {
                        gdn.restore_state(sc, sr)?;
                    }
                }
                Ok(())
            }

            fn reset_accel_state(&mut self) -> Result<(), ModelError> {
                for gdn in self.accel_gdn.iter_mut().flatten() {
                    gdn.reset();
                }
                Ok(())
            }
        }

        let cfg = tiny_hybrid_config()?;
        let mut host_weights = SyntheticWeights::new(&cfg);
        let mut fused_weights = FusedLinearWeights::new(&cfg)?;
        let mut host_runner = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let mut fused_runner = Qwen35Runner::new_boxed(cfg, 32, KvPrecision::F32)?;

        let mut host_snap = host_runner.allocate_trunk_snapshot()?;
        let mut fused_snap = fused_runner.allocate_trunk_snapshot()?;

        let _ = host_runner.forward_columns(&mut host_weights, &[2, 5, 9])?;
        let _ = fused_runner.forward_columns(&mut fused_weights, &[2, 5, 9])?;
        assert!(fused_weights.fused_hits > 0);

        host_runner.forward_verify_batch(&mut host_weights, &[13, 17, 21], &mut host_snap)?;
        fused_runner.forward_verify_batch(&mut fused_weights, &[13, 17, 21], &mut fused_snap)?;
        host_runner.restore_trunk(&mut host_weights, &host_snap)?;
        fused_runner.restore_trunk(&mut fused_weights, &fused_snap)?;

        let h_after = host_runner
            .forward_all_column_logits(&mut host_weights, &[4, 8])?
            .to_vec();
        let f_after = fused_runner
            .forward_all_column_logits(&mut fused_weights, &[4, 8])?
            .to_vec();
        for (i, (&a, &b)) in h_after.iter().zip(f_after.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "fused linear mixer mismatch at {i}"
            );
        }

        // Exercise 2-step chained MTP draft and verify rollback / sync / trunk pass / restore
        // all invalidate `mtp_last_valid`.
        assert!(matches!(
            fused_runner.forward_mtp_draft_from_mtp_hidden(&mut fused_weights, 1, 0),
            Err(ModelError::MtpHiddenUnavailable)
        ));
        let d1_logits =
            fused_runner.forward_mtp_draft_from_trunk_col(&mut fused_weights, 4, 0, 0)?;
        let d1 = argmax_token(d1_logits)?;
        let mtp_pos_after_d1 = fused_runner.mtp_position().unwrap_or(0);
        let d2_logits =
            fused_runner.forward_mtp_draft_from_mtp_hidden(&mut fused_weights, d1, 1)?;
        let _d2 = argmax_token(d2_logits)?;
        fused_runner.rollback_mtp_to(&mut fused_weights, mtp_pos_after_d1)?;
        assert!(matches!(
            fused_runner.forward_mtp_draft_from_mtp_hidden(&mut fused_weights, d1, 1),
            Err(ModelError::MtpHiddenUnavailable)
        ));
        // A fresh MTP draft makes `mtp_last_valid = true`, then a trunk pass must clear it.
        let _ = fused_runner.forward_mtp_draft_from_trunk_col(&mut fused_weights, 4, 0, 1)?;
        fused_runner.forward_verify_batch(&mut fused_weights, &[9, 10], &mut fused_snap)?;
        assert!(matches!(
            fused_runner.forward_mtp_draft_from_mtp_hidden(&mut fused_weights, 9, 2),
            Err(ModelError::MtpHiddenUnavailable)
        ));
        // `sync_mtp_kv_from_trunk_col` and `restore_trunk` must also clear it.
        let _ = fused_runner.forward_mtp_draft_from_trunk_col(&mut fused_weights, 9, 0, 2)?;
        fused_runner.sync_mtp_kv_from_trunk_col(&mut fused_weights, 10, 1, 3)?;
        assert!(matches!(
            fused_runner.forward_mtp_draft_from_mtp_hidden(&mut fused_weights, 10, 4),
            Err(ModelError::MtpHiddenUnavailable)
        ));
        let _ = fused_runner.forward_mtp_draft_from_trunk_col(&mut fused_weights, 9, 0, 4)?;
        fused_runner.restore_trunk(&mut fused_weights, &fused_snap)?;
        assert!(matches!(
            fused_runner.forward_mtp_draft_from_mtp_hidden(&mut fused_weights, 9, 5),
            Err(ModelError::MtpHiddenUnavailable)
        ));
        Ok(())
    }

    #[test]
    fn batched_k16_prefill_chunk_matches_sequential_k1_bit_for_bit()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_hybrid_config()?;
        let vocab_u32 = u32::try_from(cfg.vocab_size())?;
        let mut ref_weights = SyntheticWeights::new(&cfg);
        let mut batch_weights = SyntheticWeights::new(&cfg);
        let mut ref_runner = Qwen35Runner::new_boxed(cfg.clone(), 48, KvPrecision::F32)?;
        let mut batch_runner = Qwen35Runner::new_boxed(cfg, 48, KvPrecision::F32)?;

        let prompt: Vec<u32> = (0u32..20u32).map(|i| (i * 5 + 1) % vocab_u32).collect();
        let mut ref_last_logits = Vec::new();
        for &tok in &prompt {
            ref_last_logits = ref_runner
                .forward_columns(&mut ref_weights, &[tok])?
                .to_vec();
        }

        // Prefill first 16 tokens skipping output head, then remaining 4 tokens with last-col logits.
        assert!(
            batch_runner
                .forward_prefill_chunk(&mut batch_weights, &prompt[..16], false)?
                .is_none()
        );
        let batch_last_logits = batch_runner
            .forward_prefill_chunk(&mut batch_weights, &prompt[16..], true)?
            .ok_or(ModelError::InternalInvariant)?
            .to_vec();

        assert_eq!(ref_last_logits.len(), batch_last_logits.len());
        for (i, (&a, &b)) in ref_last_logits
            .iter()
            .zip(batch_last_logits.iter())
            .enumerate()
        {
            assert_eq!(a.to_bits(), b.to_bits(), "K=16 prefill mismatch at {i}");
        }
        Ok(())
    }

    #[test]
    fn qwen35_runner_project_logits_invalidates_scratch_across_swap_and_mtp_draft()
    -> Result<(), Box<dyn std::error::Error>> {
        fn verify_through_traits<R: ModelRunner + DraftHead>(
            runner: &mut R,
            weights: &mut R::Weights,
        ) -> Result<(Vec<f32>, Vec<f32>), R::Error> {
            let mut snap = runner.allocate_trunk_snapshot()?;
            runner.forward_verify_batch(weights, &[3, 7], &mut snap)?;
            let c0 = runner.project_logits(weights, 0)?.to_vec();
            let c1 = runner.project_logits(weights, 1)?.to_vec();
            let _ = runner.forward_mtp_draft_from_trunk_col(weights, 7, 0, 0)?;
            assert_eq!(runner.mtp_position(), Some(1));
            // MTP overwrote `scratch.logits[..vocab]`; `project_logits` must re-project column 0.
            let c0_after_mtp = runner.project_logits(weights, 0)?.to_vec();
            assert_eq!(c0.len(), c0_after_mtp.len());
            for (&a, &b) in c0.iter().zip(c0_after_mtp.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            // `restore_trunk` rewinds both trunk (2 -> 1) and MTP (1 -> 0); then test `rollback_mtp_to`.
            runner.restore_trunk(weights, &snap)?;
            assert_eq!(runner.mtp_position(), Some(0));
            let _ = runner.forward_mtp_draft_from_trunk_col(weights, 7, 0, 0)?;
            assert_eq!(runner.mtp_position(), Some(1));
            runner.rollback_mtp_to(weights, 0)?;
            assert_eq!(runner.mtp_position(), Some(0));
            Ok((c0, c1))
        }

        let cfg = tiny_hybrid_config()?;
        let mut weights = SyntheticWeights::new(&cfg);
        let mut runner = Qwen35Runner::new_boxed(cfg, 32, KvPrecision::F32)?;
        let (c0, _c1) = verify_through_traits(&mut *runner, &mut weights)?;
        assert_eq!(runner.trunk_position(), 1);

        // Allocate a second conversation, advance it with `[11, 13]` via prefill (no cached logits),
        // swap back to conversation 0, run `forward_verify_batch([7, 9])` (populates scratch.logits),
        // then swap to conversation 1 and verify `project_logits(1)` projects `[11, 13]` column 1!
        let mut seq_b = runner.new_sequence()?;
        runner.swap_sequence(&mut seq_b)?;
        let expected_b1 = runner
            .forward_prefill_chunk(&mut weights, &[11, 13], true)?
            .ok_or(ModelError::InternalInvariant)?
            .to_vec();
        runner.swap_sequence(&mut seq_b)?;
        let mut snap_a = runner.allocate_trunk_snapshot()?;
        runner.forward_verify_batch(&mut weights, &[7, 9], &mut snap_a)?;
        runner.swap_sequence(&mut seq_b)?;
        let got_b1 = runner.project_logits(&mut weights, 1)?.to_vec();
        for (&a, &b) in expected_b1.iter().zip(got_b1.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_ne!(got_b1, c0);
        Ok(())
    }

    #[test]
    fn qwen35_stage_digests_use_fork_basis_without_allocation_and_clear_on_transitions()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_hybrid_config()?;
        let num_layers = cfg.num_layers();
        let mut weights = SyntheticWeights::new(&cfg);
        let mut runner = Qwen35Runner::new_boxed(cfg, 32, KvPrecision::F32)?;
        let preallocated_cap = runner.stage_digests.capacity();
        assert!(!runner.stage_digests_enabled());

        // Disabled by default: forward pass records nothing.
        let _ = runner.forward_columns(&mut weights, &[3])?;
        assert!(runner.stage_digests().is_empty());

        runner.reset(&mut weights)?;
        runner.set_stage_digests_enabled(true);
        assert!(runner.stage_digests_enabled());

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

        // Prefill without logits omits `Logits`, then `project_logits` records `[FinalNorm, Logits]`.
        assert!(
            runner
                .forward_prefill_chunk(&mut weights, &[5, 7], false)?
                .is_none()
        );
        assert_eq!(runner.stage_digests().len(), 2 * num_layers + 2);
        let col1_logits = runner.project_logits(&mut weights, 1)?.to_vec();
        assert_eq!(
            runner.stage_digests(),
            &[
                (
                    StageId::FinalNorm,
                    fork_fnv1a64_f32(runner.trunk_hidden_col(1).ok_or("col 1")?)
                ),
                (StageId::Logits, fork_fnv1a64_f32(&col1_logits)),
            ]
        );

        // MTP draft records `MtpLogits`; rollback, mid-pass failure, reset, swap, restore, and
        // disable all clear non-empty digests.
        let mtp_logits = runner
            .forward_mtp_draft_from_trunk_col(&mut weights, 7, 1, 0)?
            .to_vec();
        assert_eq!(
            runner.stage_digests(),
            &[(StageId::MtpLogits, fork_fnv1a64_f32(&mtp_logits))]
        );
        assert_eq!(runner.stage_digests.capacity(), preallocated_cap);
        runner.rollback_mtp_to(&mut weights, 0)?;
        assert!(runner.stage_digests().is_empty());

        let _ = runner.forward_columns(&mut weights, &[8])?;
        assert!(!runner.stage_digests().is_empty());
        weights.fail_on_op = Some(ProjectionOp::OutputHead);
        assert!(runner.forward_columns(&mut weights, &[9]).is_err());
        assert!(runner.stage_digests().is_empty());
        weights.fail_on_op = None;
        runner.reset(&mut weights)?;

        let _ = runner.forward_columns(&mut weights, &[6])?;
        assert!(!runner.stage_digests().is_empty());
        runner.reset(&mut weights)?;
        assert!(runner.stage_digests().is_empty());

        let _ = runner.forward_columns(&mut weights, &[6])?;
        assert!(!runner.stage_digests().is_empty());
        let bad_tok = runner.config().vocab_size() as u32;
        assert!(runner.forward_columns(&mut weights, &[bad_tok]).is_err());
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
    fn qwen35_forward_decode_batch_matches_solo_at_mixed_depths_with_mtp_and_guards()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_hybrid_config()?;
        let vocab = cfg.vocab_size();
        let prompts: &[&[u32]] = &[&[2, 5], &[3, 7, 11, 13], &[1, 4, 8, 9, 12, 14, 15], &[6]];
        let step_tokens: &[[u32; 4]] = &[[10, 16, 17, 18], [19, 20, 21, 22]];

        let mut solo_logits: Vec<Vec<Vec<f32>>> = vec![Vec::new(); 4];
        let mut solo_mtp: Vec<Vec<f32>> = Vec::with_capacity(4);
        for (s, &prompt) in prompts.iter().enumerate() {
            let mut w = SyntheticWeights::new(&cfg);
            let mut r = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
            let _ = r.forward_prefill_chunk(&mut w, prompt, true)?;
            for j in 0..prompt.len() - 1 {
                r.sync_mtp_kv_from_trunk_col(&mut w, prompt[j + 1], j, j as u32)?;
            }
            let mut last_col = prompt.len() - 1;
            let mut last_pos = (prompt.len() - 1) as u32;
            for step in step_tokens {
                let tok = step[s];
                r.sync_mtp_kv_from_trunk_col(&mut w, tok, last_col, last_pos)?;
                solo_logits[s].push(r.forward_columns(&mut w, &[tok])?.to_vec());
                last_col = 0;
                last_pos += 1;
            }
            solo_mtp.push(
                r.forward_mtp_draft_from_trunk_col(&mut w, 5, 0, last_pos)?
                    .to_vec(),
            );
        }

        let mut weights = SyntheticWeights::new(&cfg);
        let mut runner = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let mut others: Vec<Box<SeqState<HybridLayerCache>>> = (0..3)
            .map(|_| runner.new_sequence())
            .collect::<Result<_, _>>()?;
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

        let mut last_cols = [
            prompts[0].len() - 1,
            prompts[1].len() - 1,
            prompts[2].len() - 1,
            prompts[3].len() - 1,
        ];
        let mut last_positions = [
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
            let out = runner
                .forward_decode_batch(&mut weights, &mut others, step)?
                .to_vec();
            assert_eq!(out.len(), 4 * vocab);
            for s in 0..4 {
                let got = &out[s * vocab..(s + 1) * vocab];
                for (i, (&g, &w)) in got.iter().zip(solo_logits[s][round].iter()).enumerate() {
                    assert_eq!(g.to_bits(), w.to_bits(), "seq={s} round={round} idx={i}");
                }
                last_cols[s] = 0;
                last_positions[s] += 1;
            }
        }

        for s in 0..4 {
            if s > 0 {
                runner.swap_sequence(&mut others[s - 1])?;
            }
            let got_mtp = runner
                .forward_mtp_draft_from_trunk_col(&mut weights, 5, 0, last_positions[s])?
                .to_vec();
            for (i, (&g, &w)) in got_mtp.iter().zip(solo_mtp[s].iter()).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "MTP seq={s} idx={i}");
            }
            if s > 0 {
                runner.swap_sequence(&mut others[s - 1])?;
            }
        }

        assert_eq!(
            runner
                .forward_decode_batch(&mut weights, &mut [], &[3])?
                .len(),
            vocab
        );
        assert!(matches!(
            runner.forward_decode_batch(&mut weights, &mut [], &[]),
            Err(ModelError::InvalidColumnCount { .. })
        ));
        assert!(matches!(
            runner.forward_decode_batch(&mut weights, &mut others[..1], &[1, 2, 3]),
            Err(ModelError::DecodeBatchSequenceMismatch { seqs: 2, tokens: 3 })
        ));
        let other_runner = Qwen35Runner::new_boxed(cfg, 32, KvPrecision::F32)?;
        let mut foreign = [other_runner.new_sequence()?];
        assert!(matches!(
            runner.forward_decode_batch(&mut weights, &mut foreign, &[1, 2]),
            Err(ModelError::SequenceNotSwappable(_))
        ));

        let pos0_before = runner.trunk_position();
        let pos1_before = others[0].cache().trunk_position();
        weights.has_accel = true;
        assert!(matches!(
            runner.forward_decode_batch(&mut weights, &mut others[..1], &[1, 2]),
            Err(ModelError::SequenceNotSwappable(_))
        ));
        weights.has_accel = false;
        assert_eq!(runner.trunk_position(), pos0_before);
        assert_eq!(others[0].cache().trunk_position(), pos1_before);
        assert!(!runner.seq.cache().is_poisoned());
        assert!(!others[0].cache().is_poisoned());

        weights.fail_on_op = Some(ProjectionOp::OutputHead);
        assert!(
            runner
                .forward_decode_batch(&mut weights, &mut others[..1], &[1, 2])
                .is_err()
        );
        assert!(runner.seq.cache().is_poisoned());
        assert!(others[0].cache().is_poisoned());
        assert!(!others[1].cache().is_poisoned());
        Ok(())
    }
}

#[cfg(test)]
mod checkpoint_tests {
    use super::tests::SyntheticWeights;
    use super::*;
    use crate::stage_digest::fork_fnv1a64_f32;
    use fwe_core::config::{AttentionSpec, LinearAttentionSpec, MtpSpec, RopeSpec};

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// One greedy prefill + decode pass over chunked prompt pieces, mirroring the serving
    /// engine's MTP KV sync points (inter-chunk transition and intra-chunk columns).
    fn run_prompt_and_decode(
        runner: &mut Qwen35Runner,
        weights: &mut SyntheticWeights,
        chunks: &[&[u32]],
        use_mtp: bool,
        decode_count: usize,
    ) -> Result<(Vec<u32>, Vec<u64>), ModelError> {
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
                    u32::try_from(abs_start - 1).map_err(|_| ModelError::CapacityOverflow)?,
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
                        u32::try_from(abs_start + j).map_err(|_| ModelError::CapacityOverflow)?,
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
                    .ok_or(ModelError::CapacityOverflow)?;
                runner.sync_mtp_kv_from_trunk_col(weights, cur, last_col, pos)?;
            }
            logits = runner.forward_columns(weights, &[cur])?.to_vec();
            last_col = 0;
            cur = argmax_token(&logits)?;
        }
        Ok((ids, digests))
    }

    fn hybrid_config(mtp_layers: usize) -> Result<ModelConfig, Box<dyn std::error::Error>> {
        let attention = AttentionSpec::new(4, 2, 16, true)?;
        let linear = LinearAttentionSpec::new(4, 2, 8, 4, 8)?;
        let rope = RopeSpec::new(10_000.0, 8, 16, true, [2, 1, 1])?;
        Ok(ModelConfig::new(
            32,
            64,
            24,
            128,
            1e-6,
            false,
            0,
            vec![
                LayerKind::LinearAttention,
                LayerKind::FullAttention,
                LayerKind::LinearAttention,
            ],
            attention,
            linear,
            rope,
            MtpSpec::new(mtp_layers, false),
        )?)
    }

    fn check_checkpoint_restore_matches_cold_run(use_mtp: bool) -> TestResult {
        let cfg = hybrid_config(usize::from(use_mtp))?;
        let prompt: Vec<u32> = [7u32, 3, 11, 19, 5, 2].to_vec();
        let suffix: Vec<u32> = [13u32, 8, 21].to_vec();
        let junk: Vec<u32> = [1u32, 20, 17].to_vec();

        // Uninterrupted cold run.
        let mut weights = SyntheticWeights::new(&cfg);
        let mut cold = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let (want_ids, want_digests) =
            run_prompt_and_decode(&mut cold, &mut weights, &[&prompt, &suffix], use_mtp, 6)?;

        // Checkpointed run: prefill the prompt, capture at N, diverge with junk tokens and a
        // rejected speculative batch, restore, then continue with the suffix and decode.
        let mut weights2 = SyntheticWeights::new(&cfg);
        let mut ckpt_runner = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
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
        assert_eq!(Qwen35Runner::checkpoint_position(&checkpoint), n);
        assert!(Qwen35Runner::checkpoint_allocated_bytes(&checkpoint) > 0);

        let _ = ckpt_runner.forward_columns(&mut weights2, &junk)?;
        let mut snap = ckpt_runner.allocate_trunk_snapshot()?;
        let verify = [junk[0], junk[1]];
        ckpt_runner.forward_verify_batch(&mut weights2, &verify, &mut snap)?;
        ckpt_runner.restore_trunk(&mut weights2, &snap)?;
        assert_eq!(
            ckpt_runner.trunk_position(),
            n + junk.len() + 1,
            "the rejected verify batch rolls back to its post-column-0 snapshot"
        );

        ckpt_runner.restore_checkpoint(&mut weights2, &checkpoint)?;
        assert_eq!(ckpt_runner.trunk_position(), n);
        assert!(
            ckpt_runner.trunk_hidden_col(0).is_some(),
            "the restored hidden column continues the checkpoint's last position"
        );
        if use_mtp {
            assert_eq!(ckpt_runner.mtp_position(), Some(n - 1));
        }
        // The restored hidden column lets the suffix's inter-chunk MTP sync continue from
        // the checkpoint's last position.
        let (got_ids, got_digests) =
            run_prompt_and_decode(&mut ckpt_runner, &mut weights2, &[&suffix], use_mtp, 6)?;
        assert_eq!(got_ids, want_ids, "use_mtp={use_mtp}: restored tokens");
        assert_eq!(
            got_digests, want_digests,
            "use_mtp={use_mtp}: restored logit digests"
        );

        // An MTP draft forward (`forward_mtp_draft_from_trunk_col`) appends to `mtp_kv` too:
        // capturing a checkpoint after that draft step must find a valid `mtp_stamp_at(m)` and
        // restore cleanly after further trunk progress.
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
    fn qwen35_checkpoint_restore_without_mtp_matches_cold_run() -> TestResult {
        check_checkpoint_restore_matches_cold_run(false)
    }

    #[test]
    fn qwen35_checkpoint_restore_with_mtp_matches_cold_run() -> TestResult {
        check_checkpoint_restore_matches_cold_run(true)
    }

    #[test]
    fn qwen35_checkpoint_rejects_empty_accelerated_and_foreign_state() -> TestResult {
        let cfg = hybrid_config(1)?;
        let mut weights = SyntheticWeights::new(&cfg);
        let mut runner = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        assert!(
            matches!(
                runner.capture_checkpoint(&weights, None),
                Err(ModelError::CheckpointEmpty)
            ),
            "position zero has nothing to checkpoint"
        );
        let _ = runner.forward_columns(&mut weights, &[3])?;
        weights.has_accel = true;
        assert!(matches!(
            runner.capture_checkpoint(&weights, None),
            Err(ModelError::CheckpointUnsupported)
        ));
        assert!(!runner.supports_checkpoints(&weights));
        weights.has_accel = false;
        let checkpoint = runner.capture_checkpoint(&weights, None)?;
        assert!(
            checkpoint.data.last_trunk_hidden.is_none(),
            "no column named"
        );
        let named = runner.capture_checkpoint(&weights, Some(0))?;
        assert!(named.data.last_trunk_hidden.is_some());
        let ignored = runner.capture_checkpoint(&weights, Some(5))?;
        assert!(
            ignored.data.last_trunk_hidden.is_none(),
            "a column not naming position N - 1 is ignored"
        );
        let other = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let mut other_runner = other;
        let _ = other_runner.forward_columns(&mut weights, &[3])?;
        assert!(matches!(
            other_runner.restore_checkpoint(&mut weights, &checkpoint),
            Err(ModelError::Cache(CacheError::InvalidSnapshot))
        ));

        // Rewinding trunk via `restore_trunk` below a checkpoint and rewriting those slots
        // invalidates the checkpoint (`CheckpointStale`).
        let mut snap = runner.allocate_trunk_snapshot()?;
        let _ = runner.forward_columns(&mut weights, &[4, 5])?; // trunk = 3
        runner.forward_verify_batch(&mut weights, &[6, 7, 8], &mut snap)?; // snap = 4, trunk = 6
        let ckpt_at_6 = runner.capture_checkpoint(&weights, None)?;
        runner.restore_trunk(&mut weights, &snap)?; // trunk rewound 6 -> 4
        let _ = runner.forward_columns(&mut weights, &[9, 10])?; // trunk rewritten 4 -> 6
        assert!(matches!(
            runner.restore_checkpoint(&mut weights, &ckpt_at_6),
            Err(ModelError::Cache(CacheError::CheckpointStale))
        ));

        // Rewinding MTP via `rollback_mtp_to` or `restore_trunk` without moving `trunk` and
        // re-advancing MTP invalidates a checkpoint captured over the discarded MTP rows.
        runner.reset(&mut weights)?;
        let _ = runner.forward_prefill_chunk(&mut weights, &[1, 2, 3, 4], true)?;
        for j in 0..3usize {
            runner.sync_mtp_kv_from_trunk_col(&mut weights, (j + 2) as u32, j, j as u32)?;
        }
        let ckpt_mtp3 = runner.capture_checkpoint(&weights, Some(3))?;
        runner.rollback_mtp_to(&mut weights, 1)?;
        runner.sync_mtp_kv_from_trunk_col(&mut weights, 11, 1, 1)?;
        runner.sync_mtp_kv_from_trunk_col(&mut weights, 12, 2, 2)?;
        assert_eq!(runner.trunk_position(), 4);
        assert_eq!(runner.mtp_position(), Some(3));
        assert!(matches!(
            runner.restore_checkpoint(&mut weights, &ckpt_mtp3),
            Err(ModelError::Cache(CacheError::CheckpointStale))
        ));

        // Same MTP-only invalidation when `restore_trunk` rewinds MTP from 3 back to 2 at
        // unchanged `trunk_position == 3`.
        runner.reset(&mut weights)?;
        let _ = runner.forward_prefill_chunk(&mut weights, &[1, 2, 3], true)?;
        runner.sync_mtp_kv_from_trunk_col(&mut weights, 2, 0, 0)?;
        runner.sync_mtp_kv_from_trunk_col(&mut weights, 3, 1, 1)?; // mtp = 2
        runner.seq.cache().capture_trunk_snapshot(&mut snap)?; // snap: trunk = 3, mtp = 2
        runner.sync_mtp_kv_from_trunk_col(&mut weights, 4, 2, 2)?; // mtp = 3 (generation unchanged)
        let ckpt_mtp4 = runner.capture_checkpoint(&weights, Some(2))?;
        runner.restore_trunk(&mut weights, &snap)?; // trunk stays 3, mtp rewinds 3 -> 2
        if let Some(mtp) = runner.seq.cache_mut().mtp_kv_mut() {
            mtp.append_token(&[0.25_f32; 32], &[0.5_f32; 32])?;
        }
        runner.seq.cache_mut().record_mtp_advance(); // mtp = 3 (new epoch, trunk still 3)
        assert!(matches!(
            runner.restore_checkpoint(&mut weights, &ckpt_mtp4),
            Err(ModelError::Cache(CacheError::CheckpointStale))
        ));
        Ok(())
    }
}

#[cfg(test)]
mod state_stream_tests {
    //! Streamed sequence-state and checkpoint serialization for the Qwen3.8 runner.

    use std::io::Cursor;

    use fwe_core::attention::KvPrecision;
    use fwe_core::config::{AttentionSpec, LinearAttentionSpec, ModelConfig, MtpSpec, RopeSpec};

    use super::tests::SyntheticWeights;
    use super::*;
    use crate::runner::ModelRunner;
    use crate::stage_digest::StageDigest;
    use crate::state_io::test_support::{find_u64, fnv1a64};

    type TestResult = Result<(), Box<dyn std::error::Error>>;
    type GreedyRun = Result<(Vec<u32>, Vec<(StageId, u64)>), Box<dyn std::error::Error>>;

    fn hybrid_config(mtp: usize) -> Result<ModelConfig, Box<dyn std::error::Error>> {
        hybrid_config_head(32, mtp)
    }

    fn hybrid_config_head(
        head_dim: usize,
        mtp: usize,
    ) -> Result<ModelConfig, Box<dyn std::error::Error>> {
        let attention = AttentionSpec::new(4, 2, head_dim, true)?;
        let linear = LinearAttentionSpec::new(4, 2, 8, 4, 8)?;
        let rope = RopeSpec::new(10_000.0, 8, head_dim, true, [2, 1, 1])?;
        Ok(ModelConfig::new(
            32,
            64,
            24,
            128,
            1e-6,
            false,
            0,
            vec![
                LayerKind::LinearAttention,
                LayerKind::LinearAttention,
                LayerKind::LinearAttention,
                LayerKind::FullAttention,
            ],
            attention,
            linear,
            rope,
            MtpSpec::new(mtp, false),
        )?)
    }

    fn greedy_run(
        runner: &mut Qwen35Runner,
        weights: &mut SyntheticWeights,
        first_logits: &[f32],
        count: usize,
        vocab: usize,
    ) -> GreedyRun {
        runner.set_stage_digests_enabled(true);
        let mut tokens = Vec::with_capacity(count);
        let mut next = argmax_token(first_logits)?.min((vocab - 1) as u32);
        for _ in 0..count {
            let logits = runner.forward_columns(weights, &[next])?.to_vec();
            tokens.push(next);
            next = argmax_token(&logits)?.min((vocab - 1) as u32);
        }
        let digests = runner.stage_digests().to_vec();
        runner.set_stage_digests_enabled(false);
        Ok((tokens, digests))
    }

    #[test]
    fn elastic_backing_matches_eager_bit_for_bit_across_the_sequence_lifecycle() -> TestResult {
        let cfg = hybrid_config(1)?;
        let vocab = cfg.vocab_size();
        let prompt = [3_u32, 7, 19, 5, 11];

        let mut eager = Qwen35Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut eager_w = SyntheticWeights::new(&cfg);
        let mut elastic = Qwen35Runner::new_boxed_with_allocator(
            cfg.clone(),
            64,
            KvPrecision::F16,
            std::sync::Arc::new(fwe_core::elastic::ElasticHeapAllocator),
        )?;
        let mut elastic_w = SyntheticWeights::new(&cfg);
        // An elastic runner starts with nothing committed and a positive per-cell cost.
        assert_eq!(elastic.committed_kv_bytes(), 0);
        assert!(elastic.kv_bytes_per_cell() > 0);

        // Prefill: bit-identical logits, and the committed span grows with the sequence.
        let eager_logits = eager.forward_columns(&mut eager_w, &prompt)?.to_vec();
        let elastic_logits = elastic.forward_columns(&mut elastic_w, &prompt)?.to_vec();
        assert_eq!(eager_logits, elastic_logits);
        assert!(elastic.committed_kv_bytes() > 0);

        // Reserve past the sequence and shrink back to the resident length cleanly.
        let before = elastic.committed_kv_bytes();
        elastic.reserve_kv_cells(64)?;
        assert!(elastic.committed_kv_bytes() >= before);
        elastic.shrink_kv_cells(prompt.len())?;

        // Greedy decode stays bit-identical after the reserve/shrink cycle.
        let (eager_tokens, _) = greedy_run(&mut eager, &mut eager_w, &eager_logits, 6, vocab)?;
        let (elastic_tokens, _) =
            greedy_run(&mut elastic, &mut elastic_w, &elastic_logits, 6, vocab)?;
        assert_eq!(eager_tokens, elastic_tokens);

        // Speculative verify + rollback matches bit-for-bit and lands both runners at the
        // same position.
        let mut eager_snap = eager.allocate_trunk_snapshot()?;
        eager.forward_verify_batch(
            &mut eager_w,
            &[eager_tokens[1], eager_tokens[0]],
            &mut eager_snap,
        )?;
        let mut elastic_snap = elastic.allocate_trunk_snapshot()?;
        elastic.forward_verify_batch(
            &mut elastic_w,
            &[elastic_tokens[1], elastic_tokens[0]],
            &mut elastic_snap,
        )?;
        eager.restore_trunk(&mut eager_w, &eager_snap)?;
        elastic.restore_trunk(&mut elastic_w, &elastic_snap)?;
        assert_eq!(
            eager.trunk_position(),
            elastic.trunk_position(),
            "verify+restore lands both runners at the same position"
        );
        assert_eq!(eager.trunk_hidden_col(0), elastic.trunk_hidden_col(0));

        // A reset plus a full shrink releases everything back to zero committed cells.
        eager.reset(&mut eager_w)?;
        elastic.reset(&mut elastic_w)?;
        elastic.shrink_kv_cells(0)?;
        assert_eq!(elastic.committed_kv_bytes(), 0);
        Ok(())
    }

    fn round_trip(mtp: usize, precision: KvPrecision) -> TestResult {
        let cfg = hybrid_config(mtp)?;
        let vocab = cfg.vocab_size();
        let mut writer = Qwen35Runner::new_boxed(cfg.clone(), 64, precision)?;
        let mut w = SyntheticWeights::new(&cfg);
        let prompt = [3_u32, 7, 19, 5, 11];
        let first_logits = writer.forward_columns(&mut w, &prompt)?.to_vec();
        let last_col = Some(prompt.len() - 1);
        let size = writer.state_serialized_bytes(&w, last_col)?;
        let mut stream = Vec::with_capacity(size);
        let written = writer.write_state(&w, last_col, &mut stream)?;
        assert_eq!(&stream[..4], &state_io::STATE_MAGIC);
        assert_eq!(size, written, "state_serialized_bytes matches write_state");

        let mut reader = Qwen35Runner::new_boxed(cfg.clone(), 64, precision)?;
        let mut r = SyntheticWeights::new(&cfg);
        let restored = reader.read_state(&mut r, &mut Cursor::new(&stream))?;
        assert_eq!(restored, prompt.len(), "every token restores");
        assert!(
            reader.trunk_hidden_col(0).is_some(),
            "last trunk hidden column restores at col 0"
        );

        let mut rewritten = Vec::new();
        reader.write_state(&r, Some(0), &mut rewritten)?;
        assert_eq!(
            stream, rewritten,
            "the restored state re-serializes identically"
        );

        let mut cold = Qwen35Runner::new_boxed(cfg.clone(), 64, precision)?;
        let mut wc = SyntheticWeights::new(&cfg);
        let cold_logits = cold.forward_columns(&mut wc, &prompt)?.to_vec();
        if mtp == 1 {
            // One MTP draft step directly from the restored trunk column matches the cold run's
            // last column (`prompt.len() - 1`) before any new trunk decode overwrites `trunk`.
            let pos = u32::try_from(prompt.len() - 1)?;
            let cold_draft = cold.forward_mtp_draft_from_trunk_col(
                &mut wc,
                prompt[prompt.len() - 1],
                prompt.len() - 1,
                pos,
            )?;
            let hot_draft = reader.forward_mtp_draft_from_trunk_col(
                &mut r,
                prompt[prompt.len() - 1],
                0,
                pos,
            )?;
            assert_eq!(
                cold_draft, hot_draft,
                "the MTP draft head matches immediately from the restored hidden column"
            );
        }
        let (cold_tokens, cold_digests) = greedy_run(&mut cold, &mut wc, &cold_logits, 16, vocab)?;
        let (hot_tokens, hot_digests) = greedy_run(&mut reader, &mut r, &first_logits, 16, vocab)?;
        assert_eq!(hot_tokens, cold_tokens, "restored greedy decode matches");
        assert_eq!(hot_digests, cold_digests, "restored stage digests match");
        Ok(())
    }

    #[test]
    fn qwen35_state_round_trip_is_bit_exact_at_every_precision() -> TestResult {
        for precision in [KvPrecision::F32, KvPrecision::F16] {
            round_trip(1, precision)?;
            round_trip(0, precision)?;
        }
        round_trip_q8_0(1)?;
        round_trip_q8_0(0)?;
        Ok(())
    }

    fn round_trip_q8_0(mtp: usize) -> TestResult {
        // `Q8_0` quantizes per 32-element block, so the head dimension must align.
        let cfg = hybrid_config_head(32, mtp)?;
        let vocab = cfg.vocab_size();
        let mut writer = Qwen35Runner::new_boxed(cfg.clone(), 64, KvPrecision::Q8_0)?;
        let mut w = SyntheticWeights::new(&cfg);
        let prompt = [3_u32, 7, 19, 5, 11];
        let first_logits = writer.forward_columns(&mut w, &prompt)?.to_vec();
        let mut stream = Vec::new();
        writer.write_state(&w, Some(prompt.len() - 1), &mut stream)?;
        let mut reader = Qwen35Runner::new_boxed(cfg.clone(), 64, KvPrecision::Q8_0)?;
        let mut r = SyntheticWeights::new(&cfg);
        assert_eq!(
            reader.read_state(&mut r, &mut Cursor::new(&stream))?,
            prompt.len()
        );
        let mut rewritten = Vec::new();
        reader.write_state(&r, Some(0), &mut rewritten)?;
        assert_eq!(
            stream, rewritten,
            "the Q8_0 state re-serializes identically"
        );
        let mut cold = Qwen35Runner::new_boxed(cfg.clone(), 64, KvPrecision::Q8_0)?;
        let mut wc = SyntheticWeights::new(&cfg);
        let cold_logits = cold.forward_columns(&mut wc, &prompt)?.to_vec();
        let (cold_tokens, _) = greedy_run(&mut cold, &mut wc, &cold_logits, 16, vocab)?;
        let (hot_tokens, _) = greedy_run(&mut reader, &mut r, &first_logits, 16, vocab)?;
        assert_eq!(
            hot_tokens, cold_tokens,
            "the Q8_0 restore decodes identically"
        );
        Ok(())
    }

    fn sealed_stream(mut stream: Vec<u8>) -> Vec<u8> {
        // Reseal a patched stream: recompute the checksum over the payload and rewrite the
        // trailer so only the targeted field differs.
        let payload_end = stream.len() - 20;
        let checksum = fnv1a64(&stream[..payload_end]);
        stream[payload_end + 12..payload_end + 20].copy_from_slice(&checksum.to_le_bytes());
        stream
    }

    #[test]
    fn qwen35_state_guards_reject_corruption_before_or_cleanly_after_mutation() -> TestResult {
        let cfg = hybrid_config(0)?;
        let mut writer = Qwen35Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
        let mut w = SyntheticWeights::new(&cfg);
        let prompt = [3_u32, 7, 19, 5, 11];
        let _ = writer.forward_columns(&mut w, &prompt)?;
        let mut stream = Vec::new();
        writer.write_state(&w, None, &mut stream)?;

        // Header truncation leaves pre-existing conversation untouched; mid-payload and
        // trailer cuts reset the half-written conversation clean.
        for (cut, expect_pos) in [
            (8usize, 1usize),
            (stream.len() / 2, 0),
            (stream.len() - 10, 0),
        ] {
            let mut reader = Qwen35Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
            let mut r = SyntheticWeights::new(&cfg);
            let _ = reader.forward_columns(&mut r, &[9])?;
            assert!(
                reader
                    .read_state(&mut r, &mut Cursor::new(&stream[..cut]))
                    .is_err(),
                "a stream cut at {cut} is rejected"
            );
            assert_eq!(
                reader.trunk_position(),
                expect_pos,
                "cut at {cut} leaves expected position {expect_pos}"
            );
            assert!(!reader.seq.cache().is_poisoned());
        }

        // Wrong magic, version, and architecture tag fail before mutating the bound state.
        for (offset, what) in [(0usize, "magic"), (4, "version"), (8, "arch")] {
            let mut patched = stream.clone();
            patched[offset] ^= 0xff;
            let mut reader = Qwen35Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
            let mut r = SyntheticWeights::new(&cfg);
            let _ = reader.forward_columns(&mut r, &[9])?;
            assert!(
                reader
                    .read_state(&mut r, &mut Cursor::new(&patched))
                    .is_err(),
                "a wrong {what} is rejected"
            );
            assert_eq!(
                reader.trunk_position(),
                1,
                "a bad {what} leaves the bound conversation untouched"
            );
        }

        // A checkpoint stream (`FWEC`) fed to `read_state`, and a state stream (`FWES`) fed
        // to `read_checkpoint`, are both rejected on their opening magics.
        let ckpt = writer.capture_checkpoint(&w, Some(prompt.len() - 1))?;
        let mut ckpt_stream = Vec::new();
        writer.write_checkpoint(&w, &ckpt, &mut ckpt_stream)?;
        assert_eq!(&ckpt_stream[..4], &state_io::CHECKPOINT_MAGIC);
        {
            let mut reader = Qwen35Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
            let mut r = SyntheticWeights::new(&cfg);
            let _ = reader.forward_columns(&mut r, &[9])?;
            assert!(
                reader
                    .read_state(&mut r, &mut Cursor::new(&ckpt_stream))
                    .is_err(),
                "checkpoint stream rejected by read_state"
            );
            assert_eq!(reader.trunk_position(), 1);
            assert!(
                reader
                    .read_checkpoint(&r, &mut Cursor::new(&stream))
                    .is_err(),
                "state stream rejected by read_checkpoint"
            );
            // Even when ONLY the 4-byte opening magic is swapped and the trailer is resealed,
            // `validate_config_stream` rejects both cross-kind streams before payload reads.
            let mut state_as_ckpt = stream.clone();
            state_as_ckpt[..4].copy_from_slice(&state_io::CHECKPOINT_MAGIC);
            let state_as_ckpt = sealed_stream(state_as_ckpt);
            assert!(
                reader
                    .read_state(&mut r, &mut Cursor::new(&state_as_ckpt))
                    .is_err()
            );
            assert_eq!(reader.trunk_position(), 1);
            let mut ckpt_as_state = ckpt_stream.clone();
            ckpt_as_state[..4].copy_from_slice(&state_io::STATE_MAGIC);
            let ckpt_as_state = sealed_stream(ckpt_as_state);
            assert!(
                reader
                    .read_checkpoint(&r, &mut Cursor::new(&ckpt_as_state))
                    .is_err()
            );
        }

        // A single flipped payload byte fails the trailer checksum.
        let mut flipped = stream.clone();
        let mid = flipped.len() / 2;
        flipped[mid] ^= 0x01;
        let mut reader = Qwen35Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
        let mut r = SyntheticWeights::new(&cfg);
        let _ = reader.forward_columns(&mut r, &[9])?;
        assert!(
            reader
                .read_state(&mut r, &mut Cursor::new(&flipped))
                .is_err()
        );
        assert_eq!(
            reader.trunk_position(),
            0,
            "a checksum failure leaves the conversation reset"
        );

        // A NaN f32 with a valid recomputed checksum is rejected by the finiteness gates.
        let mut nan_stream = stream.clone();
        let nan_offset = nan_stream.len() - 28 - 40;
        nan_stream[nan_offset..nan_offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        let nan_stream = sealed_stream(nan_stream);
        let mut reader = Qwen35Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
        let mut r = SyntheticWeights::new(&cfg);
        let _ = reader.forward_columns(&mut r, &[9])?;
        assert!(
            reader
                .read_state(&mut r, &mut Cursor::new(&nan_stream))
                .is_err(),
            "a NaN payload value is rejected even with a valid checksum"
        );
        assert_eq!(reader.trunk_position(), 0);

        // Zero or oversized sequence lengths, MTP-presence mismatches, and `m > n` are
        // rejected before any mutation.
        let seq_len_offset = find_u64(&stream, prompt.len() as u64).ok_or("seq_len offset")?;
        for bad_len in [0_u64, 65_u64] {
            let mut bad = stream.clone();
            bad[seq_len_offset..seq_len_offset + 8].copy_from_slice(&bad_len.to_le_bytes());
            let bad = sealed_stream(bad);
            let mut reader = Qwen35Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
            let mut r = SyntheticWeights::new(&cfg);
            let _ = reader.forward_columns(&mut r, &[9, 10])?;
            assert!(reader.read_state(&mut r, &mut Cursor::new(&bad)).is_err());
            assert_eq!(
                reader.trunk_position(),
                2,
                "bad seq_len {bad_len} leaves the bound conversation untouched"
            );
        }
        // Splicing `mtp_flag = 1, m = 1` into a non-MTP stream (keeping the header's `mtp = 0`)
        // must be rejected by the pre-mutation MTP-presence check without resetting state.
        {
            let mtp_flag_off = seq_len_offset + 8;
            let mut bad_mtp_presence = Vec::with_capacity(stream.len() + 8);
            bad_mtp_presence.extend_from_slice(&stream[..mtp_flag_off]);
            bad_mtp_presence.push(1);
            bad_mtp_presence.extend_from_slice(&1_u64.to_le_bytes());
            bad_mtp_presence.extend_from_slice(&stream[mtp_flag_off + 1..]);
            let bad_mtp_presence = sealed_stream(bad_mtp_presence);
            let mut reader = Qwen35Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
            let mut r = SyntheticWeights::new(&cfg);
            let _ = reader.forward_columns(&mut r, &[9, 10])?;
            assert!(
                reader
                    .read_state(&mut r, &mut Cursor::new(&bad_mtp_presence))
                    .is_err()
            );
            assert_eq!(
                reader.trunk_position(),
                2,
                "MTP-presence mismatch must fail before mutating the bound conversation"
            );
        }
        // On an MTP-configured runner, `m > n` in the state header fails before mutation.
        {
            let cfg_mtp = hybrid_config(1)?;
            let mut w_mtp = Qwen35Runner::new_boxed(cfg_mtp.clone(), 64, KvPrecision::F32)?;
            let mut wm = SyntheticWeights::new(&cfg_mtp);
            let _ = w_mtp.forward_columns(&mut wm, &prompt)?;
            w_mtp.sync_mtp_kv_from_trunk_col(&mut wm, prompt[1], 0, 0)?;
            let mut mtp_stream = Vec::new();
            w_mtp.write_state(&wm, None, &mut mtp_stream)?;
            let mtp_n_off = find_u64(&mtp_stream, prompt.len() as u64).ok_or("mtp n offset")?;
            assert_eq!(mtp_stream[mtp_n_off + 8], 1);
            let over_m = (prompt.len() as u64) + 1;
            mtp_stream[mtp_n_off + 9..mtp_n_off + 17].copy_from_slice(&over_m.to_le_bytes());
            let mtp_stream = sealed_stream(mtp_stream);
            let mut reader_mtp = Qwen35Runner::new_boxed(cfg_mtp.clone(), 64, KvPrecision::F32)?;
            let mut rm = SyntheticWeights::new(&cfg_mtp);
            let _ = reader_mtp.forward_columns(&mut rm, &[9, 10])?;
            assert!(
                reader_mtp
                    .read_state(&mut rm, &mut Cursor::new(&mtp_stream))
                    .is_err()
            );
            assert_eq!(
                reader_mtp.trunk_position(),
                2,
                "m > n must fail before mutating the bound conversation"
            );
        }

        // Trailing garbage after the trailer is rejected.
        let mut trailing = stream.clone();
        trailing.push(0);
        let mut reader = Qwen35Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
        let mut r = SyntheticWeights::new(&cfg);
        assert!(
            reader
                .read_state(&mut r, &mut Cursor::new(&trailing))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn qwen35_accel_state_refuses_stream_io_and_rebind() -> TestResult {
        let cfg = hybrid_config(0)?;
        let mut runner = Qwen35Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
        let mut weights = SyntheticWeights::new(&cfg);
        weights.has_accel = true;
        assert!(runner.state_serialized_bytes(&weights, None).is_err());
        let mut sink = Vec::new();
        assert!(runner.write_state(&weights, None, &mut sink).is_err());
        assert!(
            runner
                .read_state(&mut weights, &mut Cursor::new(vec![]))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn qwen35_checkpoints_stream_rebind_across_runners_and_reject_bad_positions() -> TestResult {
        let cfg = hybrid_config(0)?;
        let mut writer = Qwen35Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
        let mut w = SyntheticWeights::new(&cfg);
        let prompt = [3_u32, 7, 19, 5, 11];
        let _ = writer.forward_columns(&mut w, &prompt)?;
        let checkpoint: Qwen35Checkpoint = writer.capture_checkpoint(&w, Some(prompt.len() - 1))?;
        let size = writer.checkpoint_serialized_bytes(&w, &checkpoint)?;
        let mut stream = Vec::with_capacity(size);
        let written = writer.write_checkpoint(&w, &checkpoint, &mut stream)?;
        assert_eq!(size, written);

        // A fresh runner (a different cache identity) reads and restores the checkpoint.
        // The checkpoint binds to the reader's own write epochs, so the reader first runs
        // to at least the checkpointed position.
        let mut reader = Qwen35Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
        let mut r = SyntheticWeights::new(&cfg);
        // Advance and reset `reader` first so its write-epoch counter differs from `writer`'s.
        let _ = reader.forward_columns(&mut r, &[1, 2])?;
        reader.reset(&mut r)?;
        let _ = reader.forward_columns(&mut r, &prompt)?;

        // Trailer checksum corruption and trailing bytes on `FWEC` checkpoint streams fail.
        let mut bad_ckpt_crc = stream.clone();
        if let Some(last) = bad_ckpt_crc.last_mut() {
            *last ^= 0x01;
        }
        assert!(
            reader
                .read_checkpoint(&r, &mut Cursor::new(&bad_ckpt_crc))
                .is_err()
        );
        let mut trailing_ckpt = stream.clone();
        trailing_ckpt.push(0);
        assert!(
            reader
                .read_checkpoint(&r, &mut Cursor::new(&trailing_ckpt))
                .is_err()
        );

        let restored = reader.read_checkpoint(&r, &mut Cursor::new(&stream))?;
        assert_eq!(
            Qwen35Runner::checkpoint_position(&restored),
            prompt.len(),
            "the checkpoint rebinds onto the fresh cache"
        );
        let _ = reader.forward_columns(&mut r, &[13, 17])?;
        reader.restore_checkpoint(&mut r, &restored)?;
        assert_eq!(reader.trunk_position(), prompt.len());

        // An un-rebound checkpoint from `writer` is rejected (foreign `cache_id`); rebinding
        // in memory stamps `reader`'s `cache_id` and write epochs so `restore_checkpoint`
        // succeeds, while rejecting a position the target has not reached.
        assert!(reader.restore_checkpoint(&mut r, &checkpoint).is_err());
        let rebound = reader.rebind_checkpoint(&r, &checkpoint)?;
        assert_eq!(Qwen35Runner::checkpoint_position(&rebound), prompt.len());
        let _ = reader.forward_columns(&mut r, &[19, 23])?;
        reader.restore_checkpoint(&mut r, &rebound)?;
        assert_eq!(reader.trunk_position(), prompt.len());

        let mut short = Qwen35Runner::new_boxed(cfg.clone(), 64, KvPrecision::F32)?;
        let mut ws = SyntheticWeights::new(&cfg);
        let _ = short.forward_columns(&mut ws, &[3])?;
        assert!(short.rebind_checkpoint(&ws, &checkpoint).is_err());

        // After `read_state` on an MTP-configured runner (`m > 0`), `commit_restored_state`
        // records both trunk and MTP write epochs so `rebind_checkpoint` and
        // `restore_checkpoint` succeed on the restored runner.
        let cfg_mtp = hybrid_config(1)?;
        let mut w_mtp = Qwen35Runner::new_boxed(cfg_mtp.clone(), 64, KvPrecision::F32)?;
        let mut wm = SyntheticWeights::new(&cfg_mtp);
        let _ = w_mtp.forward_columns(&mut wm, &prompt)?;
        for j in 0..prompt.len() - 1 {
            w_mtp.sync_mtp_kv_from_trunk_col(&mut wm, prompt[j + 1], j, j as u32)?;
        }
        let ckpt_mtp = w_mtp.capture_checkpoint(&wm, Some(prompt.len() - 1))?;
        let _ = w_mtp.forward_columns(&mut wm, &[21])?;
        w_mtp.sync_mtp_kv_from_trunk_col(&mut wm, 21, 0, (prompt.len() - 1) as u32)?;
        let mut full_mtp_stream = Vec::new();
        w_mtp.write_state(&wm, Some(0), &mut full_mtp_stream)?;

        let mut r_mtp = Qwen35Runner::new_boxed(cfg_mtp.clone(), 64, KvPrecision::F32)?;
        let mut rm = SyntheticWeights::new(&cfg_mtp);
        assert_eq!(
            r_mtp.read_state(&mut rm, &mut Cursor::new(&full_mtp_stream))?,
            prompt.len() + 1
        );
        let rebound_mtp = r_mtp.rebind_checkpoint(&rm, &ckpt_mtp)?;
        r_mtp.restore_checkpoint(&mut rm, &rebound_mtp)?;
        assert_eq!(r_mtp.trunk_position(), prompt.len());
        assert_eq!(r_mtp.seq.cache().mtp_seq_len(), Some(prompt.len() - 1));
        Ok(())
    }
}
