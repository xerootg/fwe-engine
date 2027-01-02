//! Model-neutral inference engine over [`ModelRunner`] and [`DraftHead`].
//!
//! Wraps any `(LoadedModel, ModelRunner)` pair in [`Engine`] behind [`EngineHandle`] so
//! `fwe generate` and `fwe serve` execute prefill, decode, multi-conversation prefix caching,
//! capability queries (`--call-trace`, telemetry), and speculative verification without
//! per-architecture enum ladders or downcasts.

use std::fmt;
use std::marker::PhantomData;
use std::path::Path;
use std::sync::Arc;

use fwe_core::attention::KvPrecision;
use fwe_core::glm5::Glm5Config;
use fwe_core::tensor::MAX_DECODE_COLUMNS;
use fwe_formats::gguf::ShardedGgufFile;
use fwe_formats::model_bundle::{DEFAULT_BUNDLE_MANIFEST, ModelBundleReader};
use fwe_formats::tokenizer::BpeTokenizer;
use fwe_runtime::cache::LayerCache;
use fwe_runtime::glm5_ieee_ref::Glm5GpuPrefillPolicy;
use fwe_runtime::glm5_model::{Glm5Runner, Glm5WeightProvider, ImageEmbeddingCursor};
use fwe_runtime::model::{Qwen35Runner, Qwen35Weights, argmax_token};
use fwe_runtime::qwen4_model::{Qwen4Runner, Qwen4WeightProvider};
use fwe_runtime::runner::{ColumnPlan, DraftHead, ModelRunner};
use fwe_runtime::seq_state::SeqState;
use fwe_runtime::stage_digest::{StageDigest, StageId};

use crate::call_trace::CallTrace;
use crate::gguf_model::{CudaStateConfig, FpgaSplitConfig, GgufCpuModel};
use crate::glm5_expert_store::{
    CheckedExpertStore, ExpertSnapshotHandle, ExpertStoreOptions, ExpertStoreStats,
};
#[cfg(any(feature = "cuda", feature = "hip"))]
use crate::glm5_gpu_model::OpenedGpuBackend;
use crate::glm5_gpu_model::{GpuBackendChoice, open_glm5_gpu_backend};
use crate::glm5_model::{Glm5GgufModel, Glm5TensorRole};
use crate::qwen3next_model::Qwen3NextGgufModel;
use crate::qwen4_model::Qwen4GgufModel;

/// Per-column committed-logits observer callback used during speculative batch verification.
pub(crate) type CommittedLogitsObserver<'a> = &'a mut dyn FnMut(&[f32], u32);

/// What a model loader hands back: the tokenizer, the runtime engine, and where the
/// loader placed the compute.
pub(crate) type LoadedParts = (BpeTokenizer, Box<dyn EngineHandle>, ComputePlacement);

/// Where a loaded model's matrix-vector compute lives after its loader placed the
/// weights: every matrix on the host CPU, every matrix on the CUDA device, or split
/// across backends (CPU+GPU row splits, CPU/FPGA splits). The signals endpoint's
/// `model.order_id` derives from this, not from the pre-load flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ComputePlacement {
    SingleCpu,
    /// Legacy Qwen3.8/Qwen4 CUDA fast-math (`cuda-mmvq-fourwarp-fastmath@028082ef8`).
    SingleCuda,
    /// Vendor-neutral IEEE-754 GPU execution (`CUDA` or `HIP`) in `IeeeLane32`, with optional
    /// `IeeeInt8Tile` wide prefill.
    SingleGpuIeee {
        int8_tile_prefill: bool,
    },
    Split,
}

/// Loaded tokenizer, runtime [`EngineHandle`], and resolved cache [`KvPrecision`].
pub(crate) struct LoadedEngine {
    pub(crate) tokenizer: BpeTokenizer,
    pub(crate) engine: Box<dyn EngineHandle>,
    pub(crate) kv_precision: KvPrecision,
    pub(crate) compute_placement: ComputePlacement,
}

/// Model-side metadata, weight access, and optional capability hooks paired with a [`ModelRunner`].
pub(crate) trait LoadedModel<W: ?Sized> {
    fn arch_label(&self) -> &'static str;
    fn vocab_size(&self) -> usize;
    fn eos_token_id(&self) -> u32;
    fn has_mtp(&self) -> bool;
    fn weights_mut(&mut self) -> &mut W;
    /// Read-only weight access for capability queries that inspect but never advance state.
    fn weights(&self) -> &W;

    fn enable_call_trace(&mut self, capacity: usize) -> Result<(), String>;
    fn call_trace(&self) -> Option<&CallTrace>;

    fn set_model_profile_enabled(&mut self, enabled: bool);
    fn reset_model_profile(&mut self);

    /// Realized post-load device and tensor-split fingerprint (CUDA device target, allocated
    /// VRAM, offloaded KV/GDN/QSA layer counts, and FPGA DDR4/layer split) so on-disk prompt
    /// caches detect hardware swaps or VRAM-fallback splits even under identical CLI flags.
    fn realized_placement_fingerprint(&self) -> String;

    fn format_load_summary(&self, load_secs: f64, kv_precision: KvPrecision, extra: &str)
    -> String;
    fn format_accel_summary(&self) -> Option<String>;

    /// What the run did through the expert store's bank so far, or `None` when the routed
    /// experts are the checkpoint's own.
    fn expert_store_stats(&self) -> Option<ExpertStoreStats> {
        None
    }

    /// The expert bank's memory valve, or `None` when the bank runs none.
    fn expert_memory_valve(&self) -> Option<Arc<dyn ElasticMemoryValve>> {
        None
    }
}

/// Runner-side prefill and decode profiling hooks paired with a specific [`LoadedModel`].
pub(crate) trait RunnerTelemetry<M> {
    fn set_runner_profile_enabled(&mut self, enabled: bool);
    fn reset_runner_profile(&mut self);
    fn format_prefill_profile(
        &self,
        model: &M,
        prompt_tokens: usize,
        prefill_secs: f64,
    ) -> Option<String>;
    fn format_decode_profile(
        &self,
        model: &M,
        decode_steps: usize,
        decode_secs: f64,
    ) -> Option<String>;
}

/// Compile-time multimodal prefill capability implemented explicitly for every [`ModelRunner`]
/// so adding a new architecture forces an explicit vision-support decision rather than silently
/// inheriting a default.
pub(crate) trait VisionPrefillRunner: ModelRunner {
    fn glm5_text_config(&self) -> Option<&Glm5Config>;

    fn forward_prefill_chunk_with_images<'a>(
        &'a mut self,
        weights: &mut Self::Weights,
        chunk: &[u32],
        images: &mut ImageEmbeddingCursor<'_>,
        compute_last_logits: bool,
    ) -> Result<Option<&'a [f32]>, String>;
}

impl VisionPrefillRunner for Glm5Runner {
    fn glm5_text_config(&self) -> Option<&Glm5Config> {
        Some(self.config())
    }

    fn forward_prefill_chunk_with_images<'a>(
        &'a mut self,
        weights: &mut Self::Weights,
        chunk: &[u32],
        images: &mut ImageEmbeddingCursor<'_>,
        compute_last_logits: bool,
    ) -> Result<Option<&'a [f32]>, String> {
        Glm5Runner::forward_prefill_chunk_with_images(
            self,
            weights,
            chunk,
            images,
            compute_last_logits,
        )
        .map_err(|err| err.to_string())
    }
}

impl VisionPrefillRunner for Qwen35Runner {
    fn glm5_text_config(&self) -> Option<&Glm5Config> {
        None
    }

    fn forward_prefill_chunk_with_images<'a>(
        &'a mut self,
        _weights: &mut Self::Weights,
        _chunk: &[u32],
        _images: &mut ImageEmbeddingCursor<'_>,
        _compute_last_logits: bool,
    ) -> Result<Option<&'a [f32]>, String> {
        Err("model architecture does not support glm5v image embeddings".to_owned())
    }
}

impl VisionPrefillRunner for Qwen4Runner {
    fn glm5_text_config(&self) -> Option<&Glm5Config> {
        None
    }

    fn forward_prefill_chunk_with_images<'a>(
        &'a mut self,
        _weights: &mut Self::Weights,
        _chunk: &[u32],
        _images: &mut ImageEmbeddingCursor<'_>,
        _compute_last_logits: bool,
    ) -> Result<Option<&'a [f32]>, String> {
        Err("model architecture does not support glm5v image embeddings".to_owned())
    }
}

/// Compile-time draft-head policy so trunk-only runners (`NoDraftHead`) and MTP-capable runners
/// (`WithDraftHead`) share [`Engine`] without stub [`DraftHead`] implementations.
pub(crate) trait DraftPolicy<R: ModelRunner> {
    fn mtp_position(runner: &R, has_mtp: bool) -> Option<usize>;

    fn sync_mtp_kv(
        runner: &mut R,
        weights: &mut R::Weights,
        next_tok: u32,
        trunk_col: usize,
        pos: u32,
    ) -> Result<(), String>;

    fn forward_mtp_from_trunk<'a>(
        runner: &'a mut R,
        weights: &mut R::Weights,
        draft_tok: u32,
        trunk_col: usize,
        pos: u32,
    ) -> Result<&'a [f32], String>;

    fn forward_mtp_from_hidden<'a>(
        runner: &'a mut R,
        weights: &mut R::Weights,
        draft_tok: u32,
        pos: u32,
    ) -> Result<&'a [f32], String>;

    fn rollback_mtp_to(
        runner: &mut R,
        weights: &mut R::Weights,
        new_seq_len: usize,
    ) -> Result<(), String>;
}

/// Draft policy for architectures implementing [`DraftHead`].
#[derive(Debug)]
pub(crate) struct WithDraftHead;

/// Draft policy for trunk-only architectures (supports n-gram speculation while rejecting MTP
/// calls cleanly).
#[derive(Debug)]
pub(crate) struct NoDraftHead;

impl<R: DraftHead> DraftPolicy<R> for WithDraftHead {
    fn mtp_position(runner: &R, has_mtp: bool) -> Option<usize> {
        runner.mtp_position().filter(|_| has_mtp)
    }

    fn sync_mtp_kv(
        runner: &mut R,
        weights: &mut R::Weights,
        next_tok: u32,
        trunk_col: usize,
        pos: u32,
    ) -> Result<(), String> {
        runner
            .sync_mtp_kv_from_trunk_col(weights, next_tok, trunk_col, pos)
            .map_err(|err| err.to_string())
    }

    fn forward_mtp_from_trunk<'a>(
        runner: &'a mut R,
        weights: &mut R::Weights,
        draft_tok: u32,
        trunk_col: usize,
        pos: u32,
    ) -> Result<&'a [f32], String> {
        runner
            .forward_mtp_draft_from_trunk_col(weights, draft_tok, trunk_col, pos)
            .map_err(|err| err.to_string())
    }

    fn forward_mtp_from_hidden<'a>(
        runner: &'a mut R,
        weights: &mut R::Weights,
        draft_tok: u32,
        pos: u32,
    ) -> Result<&'a [f32], String> {
        runner
            .forward_mtp_draft_from_mtp_hidden(weights, draft_tok, pos)
            .map_err(|err| err.to_string())
    }

    fn rollback_mtp_to(
        runner: &mut R,
        weights: &mut R::Weights,
        new_seq_len: usize,
    ) -> Result<(), String> {
        runner
            .rollback_mtp_to(weights, new_seq_len)
            .map_err(|err| err.to_string())
    }
}

impl<R: ModelRunner> DraftPolicy<R> for NoDraftHead {
    fn mtp_position(_runner: &R, _has_mtp: bool) -> Option<usize> {
        None
    }

    fn sync_mtp_kv(
        _runner: &mut R,
        _weights: &mut R::Weights,
        _next_tok: u32,
        _trunk_col: usize,
        _pos: u32,
    ) -> Result<(), String> {
        Err("model architecture does not provide an MTP draft head".to_owned())
    }

    fn forward_mtp_from_trunk<'a>(
        _runner: &'a mut R,
        _weights: &mut R::Weights,
        _draft_tok: u32,
        _trunk_col: usize,
        _pos: u32,
    ) -> Result<&'a [f32], String> {
        Err("model architecture does not provide an MTP draft head".to_owned())
    }

    fn forward_mtp_from_hidden<'a>(
        _runner: &'a mut R,
        _weights: &mut R::Weights,
        _draft_tok: u32,
        _pos: u32,
    ) -> Result<&'a [f32], String> {
        Err("model architecture does not provide an MTP draft head".to_owned())
    }

    fn rollback_mtp_to(
        _runner: &mut R,
        _weights: &mut R::Weights,
        _new_seq_len: usize,
    ) -> Result<(), String> {
        Err("model architecture does not provide an MTP draft head".to_owned())
    }
}

/// Parked per-conversation host cache, paired speculative rollback snapshot, and armed
/// verification batch while another conversation is bound into [`Engine`].
struct ParkedSeq<C: LayerCache> {
    seq: Box<SeqState<C>>,
    snap: Option<Box<C::Snapshot>>,
    pending_verify: Option<([u32; MAX_DECODE_COLUMNS], usize)>,
}

/// Saved slot index and speculative rollback snapshot for a tail conversation temporarily
/// extracted into `Engine::batch_seqs` during [`Engine::forward_decode_batch`].
struct ParkedBatchMeta<C: LayerCache> {
    seq_id: usize,
    snap: Option<Box<C::Snapshot>>,
}

/// Generic model + runner + multi-conversation slot container implementing [`EngineHandle`].
pub(crate) struct Engine<R: ModelRunner, M, D = WithDraftHead> {
    model: M,
    runner: Box<R>,
    /// The expert store bank's snapshot handle, bound after the load: the run and the server
    /// save the bank's cache snapshot through it.
    expert_snapshot: Option<ExpertSnapshotHandle>,
    snap: Option<Box<<R::Cache as LayerCache>::Snapshot>>,
    pending_verify: Option<([u32; MAX_DECODE_COLUMNS], usize)>,
    parked: Vec<Option<ParkedSeq<R::Cache>>>,
    /// Pre-allocated pointer scratch for `forward_decode_batch` (`ParkedSeq` holds boxed
    /// `SeqState`, so moving the box avoids copying multi-megabyte sequence caches).
    #[allow(clippy::vec_box)]
    batch_seqs: Vec<Box<SeqState<R::Cache>>>,
    batch_meta: Vec<ParkedBatchMeta<R::Cache>>,
    bound: usize,
    _draft: PhantomData<fn() -> D>,
}

impl<R, M> Engine<R, M, WithDraftHead>
where
    R: DraftHead + StageDigest + RunnerTelemetry<M>,
    M: LoadedModel<R::Weights>,
{
    pub(crate) fn new(model: M, runner: Box<R>, use_speculative: bool) -> Result<Self, R::Error> {
        let snap = if use_speculative {
            Some(runner.allocate_trunk_snapshot()?)
        } else {
            None
        };
        Ok(Self {
            model,
            runner,
            snap,
            expert_snapshot: None,
            pending_verify: None,
            parked: vec![None],
            batch_seqs: Vec::with_capacity(MAX_DECODE_COLUMNS - 1),
            batch_meta: Vec::with_capacity(MAX_DECODE_COLUMNS - 1),
            bound: 0,
            _draft: PhantomData,
        })
    }
}

impl<R, M> Engine<R, M, NoDraftHead>
where
    R: ModelRunner + StageDigest + RunnerTelemetry<M>,
    M: LoadedModel<R::Weights>,
{
    pub(crate) fn without_draft_head(
        model: M,
        runner: Box<R>,
        use_speculative: bool,
    ) -> Result<Self, R::Error> {
        let snap = if use_speculative {
            Some(runner.allocate_trunk_snapshot()?)
        } else {
            None
        };
        Ok(Self {
            model,
            runner,
            snap,
            expert_snapshot: None,
            pending_verify: None,
            parked: vec![None],
            batch_seqs: Vec::with_capacity(MAX_DECODE_COLUMNS - 1),
            batch_meta: Vec::with_capacity(MAX_DECODE_COLUMNS - 1),
            bound: 0,
            _draft: PhantomData,
        })
    }
}

/// Opaque sequence checkpoint of one conversation, captured by [`EngineHandle::capture_checkpoint`]
/// at an exact token count.
///
/// The loaded architecture's own checkpoint rides inside as a type-erased `Arc`; a restore
/// downcasts it to the engine's checkpoint type and rejects one captured by a different
/// architecture.
#[derive(Clone, Debug)]
pub(crate) struct EngineCheckpoint {
    token_count: usize,
    allocated_bytes: usize,
    inner: std::sync::Arc<dyn std::any::Any + Send + Sync>,
}

impl EngineCheckpoint {
    /// Exact token count `N >= 1` the checkpoint captured.
    pub(crate) fn token_count(&self) -> usize {
        self.token_count
    }

    /// Heap bytes the checkpoint's copied state occupies.
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }
}

/// The expert bank's memory valve, exposed to the serving layer so an elastic KV growth
/// asks the bank to release before the host takes new bytes, and counts the bank's
/// releasable bytes in its admission decisions. A valve the bank does not run answers
/// nothing: the engine hands back `None`.
pub(crate) trait ElasticMemoryValve: Send + Sync {
    /// Host bytes the bank could still free, down to the valve's floor: an upper bound,
    /// since protected and busy slots are counted too. Zero once a release failed to give
    /// its pages back and the valve stopped.
    fn releasable_bytes(&self) -> u64;

    /// Bytes the valve keeps free besides a request: the reserve plus its hysteresis band.
    fn valve_reserve_bytes(&self) -> u64;

    /// Releases bank slots now so that `bytes` can be taken without going under the
    /// reserve. A no-op when the valve is broken or the host's memory cannot be read.
    fn make_room(&self, bytes: u64);
}

/// Object-safe runtime handle used by `fwe generate` and `fwe serve`.
pub(crate) trait EngineHandle {
    fn arch_label(&self) -> &'static str;
    fn vocab_size(&self) -> usize;
    fn eos_token_id(&self) -> u32;
    fn has_mtp(&self) -> bool;
    fn trunk_position(&self) -> usize;
    fn max_prefill_columns(&self) -> usize;
    fn selection_ties(&self) -> (u64, u64);
    fn mtp_position(&self) -> Option<usize>;
    fn has_last_hidden(&self, col: usize) -> bool;

    /// Resizes the engine's conversation table (`>= 1`), pre-allocating host [`SeqState`] and
    /// paired speculative snapshots for slots `1..capacity`.
    fn set_conversation_capacity(&mut self, capacity: usize) -> Result<(), String>;

    /// Swaps conversation `seq_id` (`0..capacity`) into the runner in O(1) pointer swaps.
    fn bind_conversation(&mut self, seq_id: usize) -> Result<(), String>;

    /// Swaps the resident sequence states of conversations `a` and `b` (`0..capacity`) in O(1)
    /// pointer swaps, rejecting runners whose layers hold non-swappable accelerator state.
    fn swap_conversations(&mut self, a: usize, b: usize) -> Result<(), String>;

    /// Exact per-token byte cost of one conversation across every KV-carrying layer.
    fn kv_bytes_per_cell(&self) -> usize;

    /// Bytes physically backing conversation `seq_id`'s KV-carrying layers right now.
    fn conversation_committed_kv_bytes(&self, seq_id: usize) -> Result<usize, String>;

    /// Commits physical backing for at least `target_cells` cells of conversation
    /// `seq_id`'s KV-carrying layers, without binding it.
    fn reserve_conversation_kv(&mut self, seq_id: usize, target_cells: usize)
    -> Result<(), String>;

    /// Releases backing past `keep_cells` cells of conversation `seq_id`, never
    /// discarding its active resident tokens, without binding it.
    fn shrink_conversation_kv(&mut self, seq_id: usize, keep_cells: usize) -> Result<(), String>;

    fn reset(&mut self) -> Result<(), String>;
    fn set_profile_enabled(&mut self, enabled: bool);
    fn reset_profile(&mut self);

    /// Enables or disables per-stage FNV-1a 64 digest collection on the bound runner.
    fn set_stage_digests_enabled(&mut self, enabled: bool);

    /// Per-stage `(StageId, u64)` digests recorded by the most recent committed pass while enabled.
    fn stage_digests(&self) -> &[(StageId, u64)];

    /// Enables opt-in per-call projection tracing when supported by the loaded model.
    fn enable_call_trace(&mut self, capacity: usize) -> Result<(), String>;

    /// Returns the recorded projection call trace when supported and enabled.
    fn call_trace(&self) -> Option<&CallTrace>;

    /// Realized post-load device and tensor-split fingerprint for on-disk prompt-cache keys.
    fn realized_placement_fingerprint(&self) -> String;

    fn format_load_summary(&self, load_secs: f64, kv_precision: KvPrecision, extra: &str)
    -> String;
    fn format_prefill_profile(&self, prompt_tokens: usize, prefill_secs: f64) -> Option<String>;
    fn format_accel_summary(&self) -> Option<String>;

    /// What the run did through the expert store's bank so far, or `None` when the routed
    /// experts are the checkpoint's own.
    fn expert_store_stats(&self) -> Option<ExpertStoreStats> {
        None
    }

    /// The expert bank's memory valve, or `None` when the bank runs none (`--expert-store`
    /// without `--expert-reserve-mib`).
    fn expert_memory_valve(&self) -> Option<Arc<dyn ElasticMemoryValve>> {
        None
    }

    /// Binds the loaded model's expert store bank snapshot handle, so the run and the server
    /// can save its cache snapshot. A no-op for an engine without a bank.
    fn bind_expert_snapshot(&mut self, handle: ExpertSnapshotHandle) {
        let _ = handle;
    }

    /// Writes the engine's expert store bank cache snapshot (`exit`, `shutdown`), or
    /// `Ok(None)` when the routed experts are the checkpoint's own or the bank keeps no
    /// snapshot.
    fn save_expert_store_snapshot(&self, why: &str) -> Result<Option<usize>, String>;

    fn format_decode_profile(&self, decode_steps: usize, decode_secs: f64) -> Option<String>;

    fn forward_prefill_chunk(
        &mut self,
        chunk: &[u32],
        compute_last_logits: bool,
    ) -> Result<Option<&[f32]>, String>;

    /// The loaded GLM-5.3-Flash text configuration when the engine runs `glm5-next`, or `None`
    /// for other architectures.
    fn glm5_text_config(&self) -> Option<&Glm5Config>;

    /// Prefills one prompt chunk while scattering projected image rows from `images` at every
    /// matching image placeholder token.
    fn forward_prefill_chunk_with_images(
        &mut self,
        chunk: &[u32],
        images: &mut ImageEmbeddingCursor<'_>,
        compute_last_logits: bool,
    ) -> Result<Option<&[f32]>, String>;

    fn forward_single_token(&mut self, tok: u32) -> Result<&[f32], String>;

    /// Advances every conversation in `plan` (`1..=MAX_DECODE_COLUMNS`) by one decode token in a
    /// single batched trunk and output-head pass, returning column-major `[plan.len() * vocab_size]`
    /// logits in `plan.entries()` order. Engine-level slot checks (slot index bounds, resident
    /// state presence, and uncommitted speculative verification) fail before changing the bound
    /// conversation; runner-level validation and execution bind `plan.head().seq_id()` while
    /// runner upfront validation errors leave every conversation's KV and recurrent state
    /// untouched.
    fn forward_decode_batch(&mut self, plan: &ColumnPlan) -> Result<&[f32], String>;

    fn sync_mtp_kv(&mut self, next_tok: u32, trunk_col: usize, pos_u32: u32) -> Result<(), String>;

    fn forward_mtp_from_trunk(
        &mut self,
        draft_tok: u32,
        trunk_col: usize,
        pos_u32: u32,
    ) -> Result<&[f32], String>;

    fn forward_mtp_from_hidden(&mut self, draft_tok: u32, pos_u32: u32) -> Result<&[f32], String>;

    fn rollback_mtp_to(&mut self, new_seq_len: usize) -> Result<(), String>;

    /// Runs a greedy speculative verification batch `verify_tokens = [cur_tok, drafts[0..m]]`,
    /// capturing the post-column-0 rollback snapshot and returning `(accepted, next_tok)`.
    ///
    /// Writes the logits emitted for the last committed token (`verify_tokens[accepted]`) into
    /// `last_logits_out` (when `Some`) for every `accepted` in `0..=m`, avoiding redundant output
    /// head projection on partial-acceptance replay.
    fn run_verify_batch(
        &mut self,
        verify_tokens: &[u32],
        last_logits_out: Option<&mut [f32]>,
    ) -> Result<(usize, u32), String>;

    /// Variant of [`Self::run_verify_batch`] invoking `on_committed_logits(col_logits, chosen_tok)`
    /// once per committed column `0..=accepted` in chronological order without extra head
    /// evaluations or logit buffer allocations.
    fn run_verify_batch_observing(
        &mut self,
        verify_tokens: &[u32],
        last_logits_out: Option<&mut [f32]>,
        on_committed_logits: Option<CommittedLogitsObserver<'_>>,
    ) -> Result<(usize, u32), String>;

    /// Commits a verified prefix (`accepted` in `0..=m`) after [`Self::run_verify_batch`],
    /// rolling back any rejected suffix, replaying `drafts[..accepted]` without recomputing logits
    /// when `0 < accepted < m`, syncing MTP KV when `use_mtp`, and returning `(new_h_col, new_h_pos)`.
    fn commit_verify_outcome(
        &mut self,
        verify_tokens: &[u32],
        accepted: usize,
        pos_t0: u32,
        use_mtp: bool,
        max_seq_len: usize,
    ) -> Result<(usize, u32), String>;

    /// Whether this engine can capture sequence checkpoints (host-resident or multi-slot
    /// device-resident sequence state, no single-conversation accelerator lock).
    fn supports_checkpoints(&self) -> bool;

    /// Whether this engine supports multi-slot concurrent conversations (`--parallel > 1`).
    fn supports_multi_slot(&self) -> bool {
        self.supports_checkpoints()
    }

    /// Captures a sequence checkpoint of the bound conversation at its current trunk
    /// position, refusing while an uncommitted draft verification is armed.
    fn capture_checkpoint(&self, last_trunk_col: Option<usize>)
    -> Result<EngineCheckpoint, String>;

    /// Restores a sequence checkpoint into the bound conversation, rewinding the in-place
    /// KV and draft cursors and the copied sequence state to the checkpoint's positions.
    fn restore_checkpoint(&mut self, checkpoint: &EngineCheckpoint) -> Result<(), String>;

    /// Exact byte count [`Self::write_state`] emits for the bound conversation's full
    /// sequence state (refusing an empty conversation).
    fn state_serialized_bytes(&self, last_trunk_col: Option<usize>) -> Result<usize, String>;

    /// Streams the bound conversation's full sequence state to `dst`, returning the byte count.
    fn write_state(
        &self,
        last_trunk_col: Option<usize>,
        dst: &mut dyn std::io::Write,
    ) -> Result<usize, String>;

    /// Restores a full sequence state from `src` into the bound conversation, returning the
    /// restored token count. A header or bounds failure leaves the bound conversation
    /// untouched; a payload or trailer failure after mutation started resets it clean.
    fn read_state(&mut self, src: &mut dyn std::io::Read) -> Result<usize, String>;

    /// Rebinds a checkpoint captured by this engine shape onto the currently bound cache:
    /// validates its geometry and positions, and returns a checkpoint carrying this cache's
    /// identity and current write-epoch stamps.
    fn rebind_checkpoint(&self, checkpoint: &EngineCheckpoint) -> Result<EngineCheckpoint, String>;

    /// Exact byte count [`Self::write_checkpoint`] emits for `checkpoint`.
    fn checkpoint_serialized_bytes(&self, checkpoint: &EngineCheckpoint) -> Result<usize, String>;

    /// Streams `checkpoint`'s copied state to `dst`, returning the byte count.
    fn write_checkpoint(
        &self,
        checkpoint: &EngineCheckpoint,
        dst: &mut dyn std::io::Write,
    ) -> Result<usize, String>;

    /// Reads a checkpoint from `src`, validating it against this engine's configuration and
    /// binding it to the currently bound cache.
    fn read_checkpoint(&self, src: &mut dyn std::io::Read) -> Result<EngineCheckpoint, String>;
}

impl<R, M, D> EngineHandle for Engine<R, M, D>
where
    R: VisionPrefillRunner + StageDigest + RunnerTelemetry<M>,
    M: LoadedModel<R::Weights>,
    D: DraftPolicy<R>,
{
    fn arch_label(&self) -> &'static str {
        self.model.arch_label()
    }

    fn vocab_size(&self) -> usize {
        self.model.vocab_size()
    }

    fn eos_token_id(&self) -> u32 {
        self.model.eos_token_id()
    }

    fn has_mtp(&self) -> bool {
        self.model.has_mtp()
    }

    fn trunk_position(&self) -> usize {
        self.runner.trunk_position()
    }

    fn max_prefill_columns(&self) -> usize {
        self.runner.max_prefill_columns()
    }

    fn selection_ties(&self) -> (u64, u64) {
        self.runner.selection_ties()
    }

    fn mtp_position(&self) -> Option<usize> {
        D::mtp_position(&self.runner, self.model.has_mtp())
    }

    fn has_last_hidden(&self, col: usize) -> bool {
        self.runner.trunk_hidden_col(col).is_some()
    }

    fn set_conversation_capacity(&mut self, capacity: usize) -> Result<(), String> {
        if capacity == 0 {
            return Err("an engine needs at least one conversation".to_owned());
        }
        if capacity < self.parked.len() {
            if self.bound >= capacity {
                self.bind_conversation(0)?;
            }
            self.parked.truncate(capacity);
            return Ok(());
        }
        let needed = capacity - self.parked.len();
        let mut extra = Vec::with_capacity(needed);
        for _ in 0..needed {
            let seq = self.runner.new_sequence().map_err(|err| err.to_string())?;
            let snap = if self.snap.is_some() {
                Some(
                    seq.cache()
                        .allocate_trunk_snapshot()
                        .map_err(|err| err.to_string())?,
                )
            } else {
                None
            };
            extra.push(Some(ParkedSeq {
                seq,
                snap,
                pending_verify: None,
            }));
        }
        self.parked.extend(extra);
        Ok(())
    }

    fn bind_conversation(&mut self, seq_id: usize) -> Result<(), String> {
        if seq_id >= self.parked.len() {
            return Err(format!(
                "conversation {seq_id} out of range for capacity {}",
                self.parked.len()
            ));
        }
        if seq_id == self.bound {
            return Ok(());
        }
        let mut state = self.parked[seq_id]
            .take()
            .ok_or_else(|| "conversation state missing".to_owned())?;
        if let Err(err) = self.runner.swap_sequence(&mut state.seq) {
            self.parked[seq_id] = Some(state);
            return Err(err.to_string());
        }
        std::mem::swap(&mut self.snap, &mut state.snap);
        std::mem::swap(&mut self.pending_verify, &mut state.pending_verify);
        self.parked[self.bound] = Some(state);
        self.bound = seq_id;
        Ok(())
    }

    fn swap_conversations(&mut self, a: usize, b: usize) -> Result<(), String> {
        let cap = self.parked.len();
        if a >= cap || b >= cap {
            return Err(format!(
                "conversation swap ({a}, {b}) out of range for capacity {cap}"
            ));
        }
        if a == b {
            return Ok(());
        }
        if self.bound == a {
            self.bind_conversation(b)?;
            let a_state = self.parked[a]
                .take()
                .ok_or_else(|| "conversation state missing".to_owned())?;
            self.parked[b] = Some(a_state);
            self.bound = a;
        } else {
            self.bind_conversation(a)?;
            let b_state = self.parked[b]
                .take()
                .ok_or_else(|| "conversation state missing".to_owned())?;
            self.parked[a] = Some(b_state);
            self.bound = b;
        }
        Ok(())
    }

    fn kv_bytes_per_cell(&self) -> usize {
        self.runner.kv_bytes_per_cell()
    }

    fn conversation_committed_kv_bytes(&self, seq_id: usize) -> Result<usize, String> {
        if seq_id == self.bound {
            return Ok(self.runner.committed_kv_bytes());
        }
        let Some(Some(parked)) = self.parked.get(seq_id) else {
            return Err(format!(
                "conversation {seq_id} out of range for capacity {}",
                self.parked.len()
            ));
        };
        Ok(parked.seq.committed_kv_bytes())
    }

    fn reserve_conversation_kv(
        &mut self,
        seq_id: usize,
        target_cells: usize,
    ) -> Result<(), String> {
        if seq_id == self.bound {
            return self
                .runner
                .reserve_kv_cells(target_cells)
                .map_err(|err| err.to_string());
        }
        let Some(Some(parked)) = self.parked.get_mut(seq_id) else {
            return Err(format!(
                "conversation {seq_id} out of range for capacity {}",
                self.parked.len()
            ));
        };
        parked
            .seq
            .reserve_kv_cells(target_cells)
            .map_err(|err| err.to_string())
    }

    fn shrink_conversation_kv(&mut self, seq_id: usize, keep_cells: usize) -> Result<(), String> {
        if seq_id == self.bound {
            return self
                .runner
                .shrink_kv_cells(keep_cells)
                .map_err(|err| err.to_string());
        }
        let Some(Some(parked)) = self.parked.get_mut(seq_id) else {
            return Err(format!(
                "conversation {seq_id} out of range for capacity {}",
                self.parked.len()
            ));
        };
        parked
            .seq
            .shrink_kv_cells(keep_cells)
            .map_err(|err| err.to_string())
    }

    fn reset(&mut self) -> Result<(), String> {
        self.pending_verify = None;
        self.runner
            .reset(self.model.weights_mut())
            .map_err(|err| err.to_string())
    }

    fn set_profile_enabled(&mut self, enabled: bool) {
        self.model.set_model_profile_enabled(enabled);
        self.runner.set_runner_profile_enabled(enabled);
    }

    fn reset_profile(&mut self) {
        self.model.reset_model_profile();
        self.runner.reset_runner_profile();
    }

    fn set_stage_digests_enabled(&mut self, enabled: bool) {
        self.runner.set_stage_digests_enabled(enabled);
    }

    fn stage_digests(&self) -> &[(StageId, u64)] {
        self.runner.stage_digests()
    }

    fn enable_call_trace(&mut self, capacity: usize) -> Result<(), String> {
        self.model.enable_call_trace(capacity)
    }

    fn call_trace(&self) -> Option<&CallTrace> {
        self.model.call_trace()
    }

    fn realized_placement_fingerprint(&self) -> String {
        self.model.realized_placement_fingerprint()
    }

    fn format_load_summary(
        &self,
        load_secs: f64,
        kv_precision: KvPrecision,
        extra: &str,
    ) -> String {
        self.model
            .format_load_summary(load_secs, kv_precision, extra)
    }

    fn format_prefill_profile(&self, prompt_tokens: usize, prefill_secs: f64) -> Option<String> {
        self.runner
            .format_prefill_profile(&self.model, prompt_tokens, prefill_secs)
    }

    fn format_accel_summary(&self) -> Option<String> {
        self.model.format_accel_summary()
    }

    fn expert_store_stats(&self) -> Option<ExpertStoreStats> {
        self.model.expert_store_stats()
    }

    fn expert_memory_valve(&self) -> Option<Arc<dyn ElasticMemoryValve>> {
        self.model.expert_memory_valve()
    }

    fn bind_expert_snapshot(&mut self, handle: ExpertSnapshotHandle) {
        self.expert_snapshot = Some(handle);
    }

    fn save_expert_store_snapshot(&self, why: &str) -> Result<Option<usize>, String> {
        match &self.expert_snapshot {
            Some(handle) => handle.save(why),
            None => Ok(None),
        }
    }

    fn format_decode_profile(&self, decode_steps: usize, decode_secs: f64) -> Option<String> {
        self.runner
            .format_decode_profile(&self.model, decode_steps, decode_secs)
    }

    fn forward_prefill_chunk(
        &mut self,
        chunk: &[u32],
        compute_last_logits: bool,
    ) -> Result<Option<&[f32]>, String> {
        self.pending_verify = None;
        self.runner
            .forward_prefill_chunk(self.model.weights_mut(), chunk, compute_last_logits)
            .map_err(|err| err.to_string())
    }

    fn glm5_text_config(&self) -> Option<&Glm5Config> {
        self.runner.glm5_text_config()
    }

    fn forward_prefill_chunk_with_images(
        &mut self,
        chunk: &[u32],
        images: &mut ImageEmbeddingCursor<'_>,
        compute_last_logits: bool,
    ) -> Result<Option<&[f32]>, String> {
        self.pending_verify = None;
        self.runner.forward_prefill_chunk_with_images(
            self.model.weights_mut(),
            chunk,
            images,
            compute_last_logits,
        )
    }

    fn forward_single_token(&mut self, tok: u32) -> Result<&[f32], String> {
        self.pending_verify = None;
        self.runner
            .forward_columns(self.model.weights_mut(), &[tok])
            .map_err(|err| err.to_string())
    }

    fn forward_decode_batch(&mut self, plan: &ColumnPlan) -> Result<&[f32], String> {
        struct RestoreBatchGuard<'a, C: LayerCache> {
            parked: &'a mut [Option<ParkedSeq<C>>],
            #[allow(clippy::vec_box)]
            batch_seqs: &'a mut Vec<Box<SeqState<C>>>,
            batch_meta: &'a mut Vec<ParkedBatchMeta<C>>,
        }

        impl<C: LayerCache> Drop for RestoreBatchGuard<'_, C> {
            fn drop(&mut self) {
                while let (Some(seq), Some(meta)) = (self.batch_seqs.pop(), self.batch_meta.pop()) {
                    self.parked[meta.seq_id] = Some(ParkedSeq {
                        seq,
                        snap: meta.snap,
                        pending_verify: None,
                    });
                }
            }
        }

        let cap = self.parked.len();
        for entry in plan.entries() {
            let sid = entry.seq_id();
            if sid >= cap {
                return Err(format!(
                    "conversation {sid} out of range for capacity {cap}"
                ));
            }
            let has_uncommitted_verify = if sid == self.bound {
                self.pending_verify.is_some()
            } else {
                let Some(parked) = self.parked[sid].as_ref() else {
                    return Err("conversation state missing".to_owned());
                };
                parked.pending_verify.is_some()
            };
            if has_uncommitted_verify {
                return Err(format!(
                    "conversation {sid} has uncommitted draft verification"
                ));
            }
        }
        self.bind_conversation(plan.head().seq_id())?;
        if plan.tail().is_empty() {
            return self
                .runner
                .forward_decode_batch(self.model.weights_mut(), &mut [], plan.tokens())
                .map_err(|err| err.to_string());
        }
        let guard = RestoreBatchGuard {
            parked: &mut self.parked,
            batch_seqs: &mut self.batch_seqs,
            batch_meta: &mut self.batch_meta,
        };
        for entry in plan.tail() {
            let Some(state) = guard.parked[entry.seq_id()].take() else {
                return Err("conversation state missing".to_owned());
            };
            guard.batch_seqs.push(state.seq);
            guard.batch_meta.push(ParkedBatchMeta {
                seq_id: entry.seq_id(),
                snap: state.snap,
            });
        }
        let res = self
            .runner
            .forward_decode_batch(self.model.weights_mut(), guard.batch_seqs, plan.tokens())
            .map_err(|err| err.to_string());
        drop(guard);
        res
    }

    fn sync_mtp_kv(&mut self, next_tok: u32, trunk_col: usize, pos_u32: u32) -> Result<(), String> {
        if !self.model.has_mtp() {
            return Err("model checkpoint does not provide MTP draft weights".to_owned());
        }
        self.pending_verify = None;
        D::sync_mtp_kv(
            &mut self.runner,
            self.model.weights_mut(),
            next_tok,
            trunk_col,
            pos_u32,
        )
    }

    fn forward_mtp_from_trunk(
        &mut self,
        draft_tok: u32,
        trunk_col: usize,
        pos_u32: u32,
    ) -> Result<&[f32], String> {
        if !self.model.has_mtp() {
            return Err("model checkpoint does not provide MTP draft weights".to_owned());
        }
        self.pending_verify = None;
        D::forward_mtp_from_trunk(
            &mut self.runner,
            self.model.weights_mut(),
            draft_tok,
            trunk_col,
            pos_u32,
        )
    }

    fn forward_mtp_from_hidden(&mut self, draft_tok: u32, pos_u32: u32) -> Result<&[f32], String> {
        if !self.model.has_mtp() {
            return Err("model checkpoint does not provide MTP draft weights".to_owned());
        }
        self.pending_verify = None;
        D::forward_mtp_from_hidden(
            &mut self.runner,
            self.model.weights_mut(),
            draft_tok,
            pos_u32,
        )
    }

    fn rollback_mtp_to(&mut self, new_seq_len: usize) -> Result<(), String> {
        if !self.model.has_mtp() {
            return Err("model checkpoint does not provide MTP draft weights".to_owned());
        }
        self.pending_verify = None;
        D::rollback_mtp_to(&mut self.runner, self.model.weights_mut(), new_seq_len)
    }

    fn run_verify_batch(
        &mut self,
        verify_tokens: &[u32],
        last_logits_out: Option<&mut [f32]>,
    ) -> Result<(usize, u32), String> {
        self.run_verify_batch_observing(verify_tokens, last_logits_out, None)
    }

    fn run_verify_batch_observing(
        &mut self,
        verify_tokens: &[u32],
        mut last_logits_out: Option<&mut [f32]>,
        mut on_committed_logits: Option<CommittedLogitsObserver<'_>>,
    ) -> Result<(usize, u32), String> {
        self.pending_verify = None;
        if !(2..=MAX_DECODE_COLUMNS).contains(&verify_tokens.len()) {
            return Err(format!(
                "verify batch length {} out of range 2..={MAX_DECODE_COLUMNS}",
                verify_tokens.len()
            ));
        }
        let vocab_size = self.model.vocab_size();
        if let Some(ref dst) = last_logits_out
            && dst.len() != vocab_size
        {
            return Err(format!(
                "last_logits_out length {} does not match vocab_size {vocab_size}",
                dst.len()
            ));
        }
        let m = verify_tokens.len() - 1;
        let drafts = &verify_tokens[1..];
        let snap_ref = self
            .snap
            .as_mut()
            .ok_or_else(|| "missing trunk snapshot for speculative verify".to_owned())?;
        self.runner
            .forward_verify_batch(self.model.weights_mut(), verify_tokens, snap_ref)
            .map_err(|err| err.to_string())?;

        let mut accepted = 0usize;
        let mut mismatch_tok = 0u32;
        for (j, &draft) in drafts.iter().enumerate() {
            let col_logits = self
                .runner
                .project_logits(self.model.weights_mut(), j)
                .map_err(|err| err.to_string())?;
            let v_next = argmax_token(col_logits).map_err(|err| err.to_string())?;
            if let Some(cb) = on_committed_logits.as_deref_mut() {
                cb(col_logits, v_next);
            }
            if v_next == draft {
                accepted += 1;
            } else {
                if let Some(dst) = last_logits_out.as_deref_mut() {
                    dst.copy_from_slice(col_logits);
                }
                mismatch_tok = v_next;
                break;
            }
        }
        let outcome = if accepted == m {
            let col_logits = self
                .runner
                .project_logits(self.model.weights_mut(), m)
                .map_err(|err| err.to_string())?;
            if let Some(dst) = last_logits_out {
                dst.copy_from_slice(col_logits);
            }
            let bonus = argmax_token(col_logits).map_err(|err| err.to_string())?;
            if let Some(cb) = on_committed_logits {
                cb(col_logits, bonus);
            }
            (m, bonus)
        } else {
            (accepted, mismatch_tok)
        };
        let mut armed = [0u32; MAX_DECODE_COLUMNS];
        armed[..verify_tokens.len()].copy_from_slice(verify_tokens);
        self.pending_verify = Some((armed, verify_tokens.len()));
        Ok(outcome)
    }

    fn commit_verify_outcome(
        &mut self,
        verify_tokens: &[u32],
        accepted: usize,
        pos_t0: u32,
        use_mtp: bool,
        max_seq_len: usize,
    ) -> Result<(usize, u32), String> {
        if !(2..=MAX_DECODE_COLUMNS).contains(&verify_tokens.len()) {
            return Err(format!(
                "verify batch length {} out of range 2..={MAX_DECODE_COLUMNS}",
                verify_tokens.len()
            ));
        }
        let m = verify_tokens.len() - 1;
        if accepted > m {
            return Err(format!(
                "accepted draft count {accepted} exceeds draft count {m}"
            ));
        }
        let has_mtp = self.model.has_mtp();
        if use_mtp && D::mtp_position(&self.runner, has_mtp).is_none() {
            return Err("MTP KV sync requested on an engine without an MTP draft head".to_owned());
        }
        if self.snap.is_none() {
            return Err("missing trunk snapshot for speculative verify commit".to_owned());
        }
        let Some((armed_buf, armed_len)) = self.pending_verify else {
            return Err(
                "commit_verify_outcome requires an immediately preceding run_verify_batch"
                    .to_owned(),
            );
        };
        if &armed_buf[..armed_len] != verify_tokens {
            return Err("commit_verify_outcome tokens do not match armed verify batch".to_owned());
        }
        self.pending_verify = None;
        let drafts = &verify_tokens[1..];
        if accepted == m {
            if use_mtp {
                for (j, &dtok) in drafts.iter().enumerate() {
                    let mtp_pos = D::mtp_position(&self.runner, has_mtp).ok_or_else(|| {
                        "MTP KV sync requested on an engine without an MTP draft head".to_owned()
                    })?;
                    if mtp_pos < max_seq_len {
                        let sync_pos = pos_t0
                            .checked_add(u32::try_from(j).map_err(|_| "pos overflow".to_owned())?)
                            .ok_or("MTP sync position overflow")?;
                        D::sync_mtp_kv(
                            &mut self.runner,
                            self.model.weights_mut(),
                            dtok,
                            j,
                            sync_pos,
                        )?;
                    }
                }
            }
            let new_pos = pos_t0
                .checked_add(u32::try_from(m).map_err(|_| "pos overflow".to_owned())?)
                .ok_or("trunk position overflow")?;
            Ok((m, new_pos))
        } else if accepted == 0 {
            let snap_ref = self
                .snap
                .as_ref()
                .ok_or_else(|| "missing trunk snapshot for speculative rollback".to_owned())?;
            self.runner
                .restore_trunk(self.model.weights_mut(), snap_ref)
                .map_err(|err| err.to_string())?;
            Ok((0, pos_t0))
        } else {
            let snap_ref = self
                .snap
                .as_ref()
                .ok_or_else(|| "missing trunk snapshot for speculative rollback".to_owned())?;
            self.runner
                .restore_trunk(self.model.weights_mut(), snap_ref)
                .map_err(|err| err.to_string())?;
            if use_mtp {
                let mtp_pos = D::mtp_position(&self.runner, has_mtp).ok_or_else(|| {
                    "MTP KV sync requested on an engine without an MTP draft head".to_owned()
                })?;
                if mtp_pos < max_seq_len {
                    D::sync_mtp_kv(
                        &mut self.runner,
                        self.model.weights_mut(),
                        drafts[0],
                        0,
                        pos_t0,
                    )?;
                }
            }
            let replay = &drafts[..accepted];
            let _ = self
                .runner
                .forward_prefill_chunk(self.model.weights_mut(), replay, false)
                .map_err(|err| err.to_string())?;
            if use_mtp {
                for (j, &dtok) in replay.iter().enumerate().skip(1) {
                    let mtp_pos = D::mtp_position(&self.runner, has_mtp).ok_or_else(|| {
                        "MTP KV sync requested on an engine without an MTP draft head".to_owned()
                    })?;
                    if mtp_pos < max_seq_len {
                        let sync_pos = pos_t0
                            .checked_add(u32::try_from(j).map_err(|_| "pos overflow".to_owned())?)
                            .ok_or("MTP sync position overflow")?;
                        D::sync_mtp_kv(
                            &mut self.runner,
                            self.model.weights_mut(),
                            dtok,
                            j - 1,
                            sync_pos,
                        )?;
                    }
                }
            }
            let new_pos = pos_t0
                .checked_add(u32::try_from(accepted).map_err(|_| "pos overflow".to_owned())?)
                .ok_or("trunk position overflow")?;
            Ok((accepted - 1, new_pos))
        }
    }

    fn supports_checkpoints(&self) -> bool {
        self.runner.supports_checkpoints(self.model.weights())
    }

    fn capture_checkpoint(
        &self,
        last_trunk_col: Option<usize>,
    ) -> Result<EngineCheckpoint, String> {
        if self.pending_verify.is_some() {
            return Err(
                "checkpoint capture requires a committed state (an uncommitted draft \
                 verification is armed)"
                    .to_owned(),
            );
        }
        let checkpoint = self
            .runner
            .capture_checkpoint(self.model.weights(), last_trunk_col)
            .map_err(|err| err.to_string())?;
        Ok(EngineCheckpoint {
            token_count: R::checkpoint_position(&checkpoint),
            allocated_bytes: R::checkpoint_allocated_bytes(&checkpoint),
            inner: std::sync::Arc::new(checkpoint),
        })
    }

    fn restore_checkpoint(&mut self, checkpoint: &EngineCheckpoint) -> Result<(), String> {
        let restored = checkpoint
            .inner
            .downcast_ref::<R::Checkpoint>()
            .ok_or_else(|| {
                "checkpoint does not belong to this engine's loaded architecture".to_owned()
            })?;
        if R::checkpoint_position(restored) != checkpoint.token_count() {
            return Err("checkpoint token count does not match inner payload".to_owned());
        }
        self.runner
            .restore_checkpoint(self.model.weights_mut(), restored)
            .map_err(|err| err.to_string())?;
        self.pending_verify = None;
        Ok(())
    }

    fn state_serialized_bytes(&self, last_trunk_col: Option<usize>) -> Result<usize, String> {
        if self.pending_verify.is_some() {
            return Err(
                "state serialization requires a committed state (an uncommitted draft \
                 verification is armed)"
                    .to_owned(),
            );
        }
        self.runner
            .state_serialized_bytes(self.model.weights(), last_trunk_col)
            .map_err(|err| err.to_string())
    }

    fn write_state(
        &self,
        last_trunk_col: Option<usize>,
        dst: &mut dyn std::io::Write,
    ) -> Result<usize, String> {
        if self.pending_verify.is_some() {
            return Err(
                "state serialization requires a committed state (an uncommitted draft \
                 verification is armed)"
                    .to_owned(),
            );
        }
        self.runner
            .write_state(self.model.weights(), last_trunk_col, dst)
            .map_err(|err| err.to_string())
    }

    fn read_state(&mut self, src: &mut dyn std::io::Read) -> Result<usize, String> {
        let res = self
            .runner
            .read_state(self.model.weights_mut(), src)
            .map_err(|err| err.to_string());
        if res.is_ok() || self.runner.trunk_position() == 0 {
            self.pending_verify = None;
        }
        res
    }

    fn rebind_checkpoint(&self, checkpoint: &EngineCheckpoint) -> Result<EngineCheckpoint, String> {
        let restored = checkpoint
            .inner
            .downcast_ref::<R::Checkpoint>()
            .ok_or_else(|| {
                "checkpoint does not belong to this engine's loaded architecture".to_owned()
            })?;
        if R::checkpoint_position(restored) != checkpoint.token_count() {
            return Err("checkpoint token count does not match inner payload".to_owned());
        }
        let rebound = self
            .runner
            .rebind_checkpoint(self.model.weights(), restored)
            .map_err(|err| err.to_string())?;
        Ok(EngineCheckpoint {
            token_count: R::checkpoint_position(&rebound),
            allocated_bytes: R::checkpoint_allocated_bytes(&rebound),
            inner: std::sync::Arc::new(rebound),
        })
    }

    fn checkpoint_serialized_bytes(&self, checkpoint: &EngineCheckpoint) -> Result<usize, String> {
        let restored = checkpoint
            .inner
            .downcast_ref::<R::Checkpoint>()
            .ok_or_else(|| {
                "checkpoint does not belong to this engine's loaded architecture".to_owned()
            })?;
        self.runner
            .checkpoint_serialized_bytes(self.model.weights(), restored)
            .map_err(|err| err.to_string())
    }

    fn write_checkpoint(
        &self,
        checkpoint: &EngineCheckpoint,
        dst: &mut dyn std::io::Write,
    ) -> Result<usize, String> {
        let restored = checkpoint
            .inner
            .downcast_ref::<R::Checkpoint>()
            .ok_or_else(|| {
                "checkpoint does not belong to this engine's loaded architecture".to_owned()
            })?;
        self.runner
            .write_checkpoint(self.model.weights(), restored, dst)
            .map_err(|err| err.to_string())
    }

    fn read_checkpoint(&self, src: &mut dyn std::io::Read) -> Result<EngineCheckpoint, String> {
        let restored = self
            .runner
            .read_checkpoint(self.model.weights(), src)
            .map_err(|err| err.to_string())?;
        Ok(EngineCheckpoint {
            token_count: R::checkpoint_position(&restored),
            allocated_bytes: R::checkpoint_allocated_bytes(&restored),
            inner: std::sync::Arc::new(restored),
        })
    }
}

impl LoadedModel<dyn Qwen35Weights> for GgufCpuModel {
    fn arch_label(&self) -> &'static str {
        "qwen35"
    }

    fn vocab_size(&self) -> usize {
        self.config().vocab_size()
    }

    fn eos_token_id(&self) -> u32 {
        self.config().eos_token_id()
    }

    fn has_mtp(&self) -> bool {
        GgufCpuModel::has_mtp(self)
    }

    fn weights_mut(&mut self) -> &mut (dyn Qwen35Weights + 'static) {
        self
    }

    fn weights(&self) -> &(dyn Qwen35Weights + 'static) {
        self
    }

    fn enable_call_trace(&mut self, capacity: usize) -> Result<(), String> {
        GgufCpuModel::enable_call_trace(self, capacity).map_err(|err| err.to_string())
    }

    fn call_trace(&self) -> Option<&CallTrace> {
        GgufCpuModel::call_trace(self)
    }

    fn set_model_profile_enabled(&mut self, enabled: bool) {
        self.set_profile_enabled(enabled);
    }

    fn reset_model_profile(&mut self) {
        self.reset_profile();
    }

    fn realized_placement_fingerprint(&self) -> String {
        format!(
            "avx2={},cuda_target={:?},cuda_vram={},cuda_kv={},cuda_gdn={},fpga_ddr4={},fpga_matrices={},fpga_tiles={:?}",
            self.avx2_enabled(),
            self.cuda_target(),
            self.cuda_vram_allocated_bytes(),
            self.cuda_kv_layers(),
            self.cuda_gdn_layers(),
            self.fpga_ddr4_used_bytes(),
            self.fpga_split_matrices(),
            self.fpga_prefill_tiles(),
        )
    }

    fn format_load_summary(
        &self,
        load_secs: f64,
        kv_precision: KvPrecision,
        extra: &str,
    ) -> String {
        format!(
            "Loaded {:.2} GiB weights in {:.2}s (arch=qwen35, threads={}, avx2={}, gpu_vram={:.1} MiB [kv={}, gdn={}], fpga_ddr4={:.1} MiB [{} matrices, cpu={:?}, poll={:?}, prefill_tiles={:?}], kv={:?}, {extra})",
            self.resident_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            load_secs,
            self.num_threads(),
            self.avx2_enabled(),
            self.cuda_vram_allocated_bytes() as f64 / (1024.0 * 1024.0),
            self.cuda_kv_layers(),
            self.cuda_gdn_layers(),
            self.fpga_ddr4_used_bytes() as f64 / (1024.0 * 1024.0),
            self.fpga_split_matrices(),
            self.fpga_pinned_cpu(),
            self.fpga_poll_mode(),
            self.fpga_prefill_tiles(),
            kv_precision,
        )
    }

    fn format_accel_summary(&self) -> Option<String> {
        crate::format_qwen35_fpga_summary(
            self.fpga_stats(),
            self.fpga_job_columns(),
            self.fpga_tiled_calls(),
            self.fpga_faults(),
        )
    }
}

impl RunnerTelemetry<GgufCpuModel> for Qwen35Runner {
    fn set_runner_profile_enabled(&mut self, _enabled: bool) {}

    fn reset_runner_profile(&mut self) {}

    fn format_prefill_profile(
        &self,
        model: &GgufCpuModel,
        prompt_tokens: usize,
        prefill_secs: f64,
    ) -> Option<String> {
        if prompt_tokens == 0 {
            return None;
        }
        let p = model.profile();
        let d = prompt_tokens as f64;
        let ms = |ns: u64| (ns as f64) / 1e6 / d;
        Some(format!(
            "Prefill profile (ms/token over {prompt_tokens} tokens, total {prefill_secs:.2} s = {:.2} ms/token): \
             cuda_fused_gdn={:.2} ({}) | cuda_fused_qkv={:.2} ({}) | cuda_mixer={:.2} ({}) | \
             cuda_lm_head={:.2} ({}) | cuda_kv_gqa={:.2} ({}) | cuda_gdn={:.2} ({}) | \
             fpga_split={:.2} (wait={:.2}, {}, tiled={}, faults={}) | cpu_iq4xs={:.2} ({}) | \
             cpu_mixed_avx2={:.2} ({}) | cpu_mixed_scalar={:.2} ({}) | cpu_cptc={:.2} ({})",
            prefill_secs * 1000.0 / d,
            ms(p.cuda_fused_gdn_ns),
            p.cuda_fused_gdn_calls,
            ms(p.cuda_fused_qkv_ns),
            p.cuda_fused_qkv_calls,
            ms(p.cuda_mixer_ns),
            p.cuda_mixer_calls,
            ms(p.cuda_lm_head_ns),
            p.cuda_lm_head_calls,
            ms(p.cuda_kv_gqa_ns),
            p.cuda_kv_gqa_calls,
            ms(p.cuda_gdn_ns),
            p.cuda_gdn_calls,
            ms(p.fpga_split_ns),
            ms(p.fpga_split_wait_ns),
            p.fpga_split_calls,
            model.fpga_tiled_calls(),
            model.fpga_faults(),
            ms(p.cpu_iq4xs_ns),
            p.cpu_iq4xs_calls,
            ms(p.cpu_mixed_ns),
            p.cpu_mixed_calls,
            ms(p.cpu_mixed_scalar_ns),
            p.cpu_mixed_scalar_calls,
            ms(p.cpu_cptc_ns),
            p.cpu_cptc_calls,
        ))
    }

    fn format_decode_profile(
        &self,
        model: &GgufCpuModel,
        decode_steps: usize,
        decode_secs: f64,
    ) -> Option<String> {
        if decode_steps == 0 {
            return None;
        }
        let p = model.profile();
        let d = decode_steps as f64;
        let ms = |ns: u64| (ns as f64) / 1e6 / d;
        let total_ms = (decode_secs * 1000.0) / d;
        let accounted = ms(p.cuda_lm_head_ns)
            + ms(p.cuda_mixer_ns)
            + ms(p.cuda_fused_gdn_ns)
            + ms(p.cuda_fused_qkv_ns)
            + ms(p.cuda_kv_gqa_ns)
            + ms(p.cuda_gdn_ns)
            + ms(p.cpu_iq4xs_ns)
            + ms(p.fpga_split_ns)
            + ms(p.cpu_mixed_ns)
            + ms(p.cpu_mixed_scalar_ns)
            + ms(p.cpu_cptc_ns);
        Some(format!(
            "Profile (ms/step over {decode_steps} steps, total={total_ms:.2} ms/step):\n  \
             cuda_fused_gdn={:.2} ({} calls) | cuda_fused_qkv={:.2} ({}) | cuda_mixer={:.2} ({}: qkv={:.2}, z={:.2}, ab={:.2}, ssm_out={:.2}, attn_q={:.2}, attn_kv={:.2}, attn_o={:.2}, gpu_ffn={:.2})\n  \
             cuda_lm_head={:.2} ({}) | cuda_kv_gqa={:.2} ({}) | cuda_gdn={:.2} ({})\n  \
             fpga_split={:.2} (wait={:.2}, {}) | cpu_iq4xs={:.2} ({}) | cpu_mixed_avx2={:.2} ({}) | cpu_mixed_scalar={:.2} ({}) | cpu_cptc={:.2} ({}) | other={:.2}",
            ms(p.cuda_fused_gdn_ns),
            p.cuda_fused_gdn_calls,
            ms(p.cuda_fused_qkv_ns),
            p.cuda_fused_qkv_calls,
            ms(p.cuda_mixer_ns),
            p.cuda_mixer_calls,
            ms(p.cuda_qkv_ns),
            ms(p.cuda_z_ns),
            ms(p.cuda_ab_ns),
            ms(p.cuda_ssm_out_ns),
            ms(p.cuda_attn_q_ns),
            ms(p.cuda_attn_kv_ns),
            ms(p.cuda_attn_o_ns),
            ms(p.cuda_ffn_ns),
            ms(p.cuda_lm_head_ns),
            p.cuda_lm_head_calls,
            ms(p.cuda_kv_gqa_ns),
            p.cuda_kv_gqa_calls,
            ms(p.cuda_gdn_ns),
            p.cuda_gdn_calls,
            ms(p.fpga_split_ns),
            ms(p.fpga_split_wait_ns),
            p.fpga_split_calls,
            ms(p.cpu_iq4xs_ns),
            p.cpu_iq4xs_calls,
            ms(p.cpu_mixed_ns),
            p.cpu_mixed_calls,
            ms(p.cpu_mixed_scalar_ns),
            p.cpu_mixed_scalar_calls,
            ms(p.cpu_cptc_ns),
            p.cpu_cptc_calls,
            (total_ms - accounted).max(0.0),
        ))
    }
}

impl LoadedModel<dyn Qwen4WeightProvider> for Qwen4GgufModel {
    fn arch_label(&self) -> &'static str {
        "qwen4exp"
    }

    fn vocab_size(&self) -> usize {
        self.config().vocab_size()
    }

    fn eos_token_id(&self) -> u32 {
        self.config().eos_token_id()
    }

    fn has_mtp(&self) -> bool {
        Qwen4GgufModel::has_mtp(self)
    }

    fn weights_mut(&mut self) -> &mut (dyn Qwen4WeightProvider + 'static) {
        self
    }

    fn weights(&self) -> &(dyn Qwen4WeightProvider + 'static) {
        self
    }

    fn enable_call_trace(&mut self, _capacity: usize) -> Result<(), String> {
        Err(format!(
            "`--call-trace` is not supported for `{}` models",
            self.arch_label()
        ))
    }

    fn call_trace(&self) -> Option<&CallTrace> {
        None
    }

    fn set_model_profile_enabled(&mut self, _enabled: bool) {}

    fn reset_model_profile(&mut self) {
        self.reset_moe_stats();
    }

    fn realized_placement_fingerprint(&self) -> String {
        let fpga = self.fpga_split().map_or_else(
            || "none".to_owned(),
            |f| {
                format!(
                    "{}:{}:{}:{}",
                    f.ddr4_used_bytes(),
                    f.placed_layers(),
                    f.rows(),
                    f.max_k(),
                )
            },
        );
        format!(
            "avx2={},cuda_target={:?},cuda_vram={},cuda_gdn={},cuda_qsa_kv={}+{},cuda_qsa_idx={},fpga={fpga}",
            self.avx2_enabled(),
            self.cuda_target(),
            self.cuda_vram_allocated_bytes(),
            self.cuda_gdn_layers(),
            self.cuda_qsa_kv_layers(),
            usize::from(self.cuda_mtp_qsa_active()),
            self.cuda_qsa_idx_layers(),
        )
    }

    fn format_load_summary(
        &self,
        load_secs: f64,
        kv_precision: KvPrecision,
        extra: &str,
    ) -> String {
        format!(
            "Loaded {:.2} GiB resident + {:.2} GiB lazy NVMe Engram in {:.2}s (arch=qwen4exp, threads={}, avx2={}, gpu_vram={:.1} MiB [gdn={}, qsa_kv={}+{}, qsa_idx={}], {}kv={:?}, {extra})",
            self.resident_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            self.lazy_engram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            load_secs,
            self.num_threads(),
            self.avx2_enabled(),
            self.cuda_vram_allocated_bytes() as f64 / (1024.0 * 1024.0),
            self.cuda_gdn_layers(),
            self.cuda_qsa_kv_layers(),
            usize::from(self.cuda_mtp_qsa_active()),
            self.cuda_qsa_idx_layers(),
            self.fpga_split().map_or_else(String::new, |f| format!(
                "fpga_ddr4={:.1} MiB [{}/{} layers, {} of {} gate+up rows per expert, max_k={}, cpu={:?}], ",
                f.ddr4_used_bytes() as f64 / (1024.0 * 1024.0),
                f.placed_layers(),
                self.config().num_layers(),
                f.rows(),
                self.config().moe().expert_intermediate_size(),
                f.max_k(),
                f.pinned_cpu(),
            )),
            kv_precision,
        )
    }

    fn format_accel_summary(&self) -> Option<String> {
        None
    }
}

impl RunnerTelemetry<Qwen4GgufModel> for Qwen4Runner {
    fn set_runner_profile_enabled(&mut self, enabled: bool) {
        self.set_profile_enabled(enabled);
    }

    fn reset_runner_profile(&mut self) {
        self.reset_profile();
    }

    fn format_prefill_profile(
        &self,
        _model: &Qwen4GgufModel,
        prompt_tokens: usize,
        prefill_secs: f64,
    ) -> Option<String> {
        if prompt_tokens == 0 {
            return None;
        }
        let p = self.profile();
        let d = prompt_tokens as f64;
        let ms = |ns: u64| (ns as f64) / 1e6 / d;
        Some(format!(
            "Prefill profile (ms/token over {prompt_tokens} tokens, total {prefill_secs:.2} s): \
             gdn={:.2} (step={:.2}) | moe_routed={:.2} | moe_shared={:.2} | moe_router={:.2} | \
             hc={:.2} | qsa={:.2} | ple={:.2} | mtp={:.2} | lm_head={:.2}",
            ms(p.gdn_ns),
            ms(p.gdn_step_ns),
            ms(p.moe_routed_ns),
            ms(p.moe_shared_ns),
            ms(p.moe_router_ns),
            ms(p.hc_ns),
            ms(p.qsa_ns),
            ms(p.ple_ns),
            ms(p.mtp_ns),
            ms(p.lm_head_ns),
        ))
    }

    fn format_decode_profile(
        &self,
        model: &Qwen4GgufModel,
        decode_steps: usize,
        decode_secs: f64,
    ) -> Option<String> {
        if decode_steps == 0 {
            return None;
        }
        let p = self.profile();
        let d = decode_steps as f64;
        let ms = |ns: u64| (ns as f64) / 1e6 / d;
        let total_ms = (decode_secs * 1000.0) / d;
        let accounted = ms(p.ple_ns)
            + ms(p.hc_ns)
            + ms(p.gdn_ns)
            + ms(p.qsa_ns)
            + ms(p.moe_router_ns)
            + ms(p.moe_routed_ns)
            + ms(p.moe_shared_ns)
            + ms(p.lm_head_ns)
            + ms(p.mtp_ns);
        Some(format!(
            "Profile (ms/step over {decode_steps} steps, {} trunk calls / {} tok, total={total_ms:.2} ms/step):\n  \
             gdn={:.2} (step={:.2}) | moe_routed={:.2} | moe_shared={:.2} | moe_router={:.2}\n  \
             hc={:.2} | qsa={:.2} | ple={:.2} | mtp={:.2} | lm_head={:.2} | other={:.2}\n  {}",
            p.trunk_calls,
            p.trunk_tokens,
            ms(p.gdn_ns),
            ms(p.gdn_step_ns),
            ms(p.moe_routed_ns),
            ms(p.moe_shared_ns),
            ms(p.moe_router_ns),
            ms(p.hc_ns),
            ms(p.qsa_ns),
            ms(p.ple_ns),
            ms(p.mtp_ns),
            ms(p.lm_head_ns),
            (total_ms - accounted).max(0.0),
            format_qwen4_moe_profile(model, decode_steps),
        ))
    }
}

/// One profile line for the routed experts: mean unique experts per grouped call and, with the
/// FPGA split, its calling-thread time per step (submit, wait, merge), batches and stream rate.
fn format_qwen4_moe_profile(model: &Qwen4GgufModel, steps: usize) -> String {
    let c = model.moe_counters();
    let d = steps.max(1) as f64;
    let mean_u = c.unique_experts as f64 / c.grouped_calls.max(1) as f64;
    let mut line = format!(
        "moe_grouped_calls={} (U={mean_u:.1} unique experts/call)",
        c.grouped_calls
    );
    if let Some(f) = model.fpga_moe_stats() {
        let weight_bytes =
            (f.xdma.beats_written as f64) * (fwe_backend_fpga::FPGA_AXI_BEAT_BYTES as f64);
        let engine_ns = f.xdma.engine_time_ns();
        line.push_str(&format!(
            " | fpga_moe={:.2} (wait={:.2}, batches={}, jobs={}, engine={:.2} GB/s)",
            f.total_ns as f64 / 1e6 / d,
            f.wait_ns as f64 / 1e6 / d,
            f.batches,
            f.jobs,
            if engine_ns > 0.0 {
                weight_bytes / engine_ns
            } else {
                0.0
            },
        ));
    }
    if model
        .fpga_split()
        .is_some_and(crate::qwen4_fpga::MoeFpgaSplit::faulted)
    {
        line.push_str(" | fpga_moe FAULTED, routed experts on the CPU");
    }
    line
}

/// Validated checkpoint options forwarded through [`ModelLoaderRegistry`] to [`ModelLoader::load`].
#[derive(Debug, Clone)]
pub(crate) struct ModelLoadArgs<'a> {
    pub(crate) threads: usize,
    pub(crate) max_seq_len: usize,
    pub(crate) kv_precision: KvPrecision,
    pub(crate) gpu_vram_bytes: u64,
    pub(crate) gpu_backend: Option<GpuBackendChoice>,
    pub(crate) glm_prefill_policy: Glm5GpuPrefillPolicy,
    pub(crate) initial_slots: usize,
    pub(crate) cuda_state: Option<CudaStateConfig>,
    pub(crate) fpga_cfg: Option<&'a FpgaSplitConfig>,
    pub(crate) use_speculative: bool,
    /// Opt-in streaming hint for mapped-checkpoint architectures: advise the OS, after each trunk
    /// layer's weights were last read in a pass, that its mapped pages are reclaimable.
    pub(crate) mmap_release_after_use: bool,
    /// The expert store the routed experts come from, checked against the checkpoint, for a
    /// loader that serves them ([`ModelLoader::supports_expert_store`]).
    pub(crate) expert_store: Option<&'a CheckedExpertStore>,
    /// Elastic KV backing allocator for every sequence cache (never `None` here:
    /// [`ModelLoaderRegistry::load_opened`] fills the eager heap allocator in).
    pub(crate) allocator: std::sync::Arc<dyn fwe_core::elastic::ElasticAllocator>,
}

/// How a model is loaded, the single argument bundle of [`ModelLoaderRegistry::load_path`],
/// [`ModelLoaderRegistry::load_opened`], and [`load_engine`] after the checkpoint itself.
/// Every field is written explicitly at each call site; there is no default load.
#[derive(Debug, Clone)]
pub(crate) struct EngineLoadOptions<'a> {
    pub(crate) threads: usize,
    pub(crate) max_seq_len: usize,
    /// `None` takes the architecture's [`ModelLoader::default_kv_precision`].
    pub(crate) kv_precision: Option<KvPrecision>,
    pub(crate) gpu_vram_bytes: u64,
    pub(crate) gpu_backend: Option<GpuBackendChoice>,
    pub(crate) glm_prefill_policy: Glm5GpuPrefillPolicy,
    pub(crate) initial_slots: usize,
    pub(crate) fpga_cfg: Option<&'a FpgaSplitConfig>,
    pub(crate) use_speculative: bool,
    pub(crate) accel_qsa: bool,
    /// Opt-in streaming hint for mapped-checkpoint architectures: advise the OS, after each trunk
    /// layer's weights were last read in a pass, that its mapped pages are reclaimable.
    pub(crate) mmap_release_after_use: bool,
    /// The expert store the routed experts come from, checked against the checkpoint before any
    /// loader runs, for a loader that serves them ([`ModelLoader::supports_expert_store`]).
    pub(crate) expert_store: Option<&'a ExpertStoreOptions>,
    /// Elastic KV backing allocator for every sequence cache (`None` = the eager heap
    /// allocator, which commits each cache's whole context span at load).
    pub(crate) allocator: Option<std::sync::Arc<dyn fwe_core::elastic::ElasticAllocator>>,
}

/// Opened checkpoint payload resolved once before dispatching to a registered [`ModelLoader`].
pub(crate) enum ModelCheckpoint {
    /// Hardware-native `.fwe` model bundle directory (`model_bundle.json`).
    Bundle(Box<ModelBundleReader>),
    /// Single-file or sharded `.gguf` checkpoint whose `general.architecture` was validated.
    Gguf(ShardedGgufFile),
}

impl ModelCheckpoint {
    pub(crate) fn open(model_path: &Path) -> Result<(String, Self), Box<dyn std::error::Error>> {
        let is_bundle = model_path.is_dir() || model_path.join(DEFAULT_BUNDLE_MANIFEST).is_file();
        if is_bundle {
            let reader = ModelBundleReader::open(model_path)?;
            return Ok(("qwen35".to_owned(), Self::Bundle(Box::new(reader))));
        }
        let sharded = ShardedGgufFile::open(model_path)?;
        let arch = sharded.architecture()?.to_owned();
        Ok((arch, Self::Gguf(sharded)))
    }
}

/// Errors produced by [`ModelLoaderRegistry`] registration and architecture lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ModelRegistryError {
    InvalidKey(&'static str),
    DuplicateKey(&'static str),
    UnknownArchitecture {
        found: String,
        known: Vec<&'static str>,
    },
}

impl fmt::Display for ModelRegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidKey(arch) => {
                write!(
                    f,
                    "model loader architecture key `{arch}` must be non-empty without whitespace"
                )
            }
            Self::DuplicateKey(arch) => {
                write!(
                    f,
                    "duplicate model loader registered for architecture `{arch}`"
                )
            }
            Self::UnknownArchitecture { found, known } => write!(
                f,
                "unsupported GGUF architecture `{found}` (known architectures: {})",
                known.join(", ")
            ),
        }
    }
}

impl std::error::Error for ModelRegistryError {}

/// Per-architecture checkpoint loader and metadata inspector registered in [`ModelLoaderRegistry`].
pub(crate) trait ModelLoader: fmt::Debug + Send + Sync {
    /// Canonical GGUF `general.architecture` identifier owned by this loader.
    fn architecture(&self) -> &'static str;

    /// Default KV / latent cache precision when `--kv` is omitted on the CLI.
    fn default_kv_precision(&self) -> KvPrecision {
        KvPrecision::Q8_0
    }

    /// Whether this architecture's weights implement the per-pass mapped-page release behind
    /// `--mmap-release-after-use`. The registry refuses the flag for a loader that does not.
    fn supports_mmap_release_after_use(&self) -> bool {
        false
    }

    /// Whether this architecture reads its routed experts from an expert store's bank
    /// (`--expert-store`). The registry refuses the flag for a loader that does not.
    fn supports_expert_store(&self) -> bool {
        false
    }

    /// Whether this architecture's expert-store bank restores and saves `K3SN` cache snapshots
    /// (`--expert-snapshot`). The registry refuses the flag for a loader that does not.
    fn supports_expert_snapshot(&self) -> bool {
        false
    }

    /// Whether this architecture's expert-store bank runs the host memory valve
    /// (`--expert-reserve-mib` / `--expert-valve-*`). The registry refuses the flags for a
    /// loader that does not.
    fn supports_expert_memory_valve(&self) -> bool {
        false
    }

    /// Loads the tokenizer and initialized [`EngineHandle`] from `checkpoint`, plus
    /// where the loader placed the compute ([`ComputePlacement`]).
    fn load(
        &self,
        checkpoint: ModelCheckpoint,
        args: &ModelLoadArgs<'_>,
    ) -> Result<LoadedParts, Box<dyn std::error::Error>>;

    /// Extracts and prints GGUF configuration summary for `fwe inspect-gguf`.
    fn inspect_gguf(
        &self,
        model_name: &str,
        gguf: &ShardedGgufFile,
    ) -> Result<(), Box<dyn std::error::Error>>;
}

/// Loader for Qwen3.8 (`general.architecture == "qwen35"`) single-file GGUFs and `.fwe` bundles.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Qwen35Loader;

impl ModelLoader for Qwen35Loader {
    fn architecture(&self) -> &'static str {
        "qwen35"
    }

    fn load(
        &self,
        checkpoint: ModelCheckpoint,
        args: &ModelLoadArgs<'_>,
    ) -> Result<LoadedParts, Box<dyn std::error::Error>> {
        match checkpoint {
            ModelCheckpoint::Bundle(reader) => {
                let tokenizer = reader.load_tokenizer()?;
                let model = GgufCpuModel::from_model_bundle(
                    &reader,
                    args.threads,
                    args.gpu_vram_bytes,
                    args.cuda_state,
                    args.fpga_cfg,
                )?;
                let compute_placement = model.compute_placement();
                let runner = Qwen35Runner::new_boxed_with_allocator(
                    model.config().clone(),
                    args.max_seq_len,
                    args.kv_precision,
                    std::sync::Arc::clone(&args.allocator),
                )?;
                let engine = Engine::new(model, runner, args.use_speculative)?;
                Ok((tokenizer, Box::new(engine), compute_placement))
            }
            ModelCheckpoint::Gguf(sharded) => {
                let mut gguf = sharded.into_single_shard().map_err(|multi| {
                    format!(
                        "sharded GGUF is not supported for architecture `qwen35` (got {} shards)",
                        multi.shard_count()
                    )
                })?;
                let tokenizer = BpeTokenizer::from_gguf(&mut gguf)?;
                let model = GgufCpuModel::from_gguf(
                    &mut gguf,
                    args.threads,
                    args.gpu_vram_bytes,
                    args.cuda_state,
                    args.fpga_cfg,
                )?;
                let compute_placement = model.compute_placement();
                let runner = Qwen35Runner::new_boxed_with_allocator(
                    model.config().clone(),
                    args.max_seq_len,
                    args.kv_precision,
                    std::sync::Arc::clone(&args.allocator),
                )?;
                let engine = Engine::new(model, runner, args.use_speculative)?;
                Ok((tokenizer, Box::new(engine), compute_placement))
            }
        }
    }

    fn inspect_gguf(
        &self,
        model_name: &str,
        gguf: &ShardedGgufFile,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let cfg = gguf.extract_qwen35_config()?;
        crate::print_model_config(model_name, &cfg);
        Ok(())
    }
}

/// Loader for Qwen4 (`general.architecture == "qwen4exp"`) single-file or sharded GGUFs.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Qwen4Loader;

impl ModelLoader for Qwen4Loader {
    fn architecture(&self) -> &'static str {
        "qwen4exp"
    }

    fn load(
        &self,
        checkpoint: ModelCheckpoint,
        args: &ModelLoadArgs<'_>,
    ) -> Result<LoadedParts, Box<dyn std::error::Error>> {
        match checkpoint {
            ModelCheckpoint::Gguf(mut sharded) => {
                let tokenizer = BpeTokenizer::from_sharded_gguf(&mut sharded)?;
                let model = Qwen4GgufModel::from_sharded_gguf_with_state(
                    sharded,
                    args.threads,
                    args.gpu_vram_bytes,
                    args.cuda_state,
                    args.fpga_cfg,
                )?;
                let compute_placement = model.compute_placement();
                let runner = Qwen4Runner::new_boxed_with_allocator(
                    model.config().clone(),
                    args.max_seq_len,
                    args.kv_precision,
                    std::sync::Arc::clone(&args.allocator),
                )?;
                let engine = Engine::new(model, runner, args.use_speculative)?;
                Ok((tokenizer, Box::new(engine), compute_placement))
            }
            ModelCheckpoint::Bundle(_) => {
                Err("model bundle loading is not supported for architecture `qwen4exp`".into())
            }
        }
    }

    fn inspect_gguf(
        &self,
        model_name: &str,
        gguf: &ShardedGgufFile,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let cfg = gguf.extract_qwen4_config()?;
        crate::print_qwen4_config(model_name, &cfg);
        Ok(())
    }
}

impl LoadedModel<dyn Glm5WeightProvider> for Glm5GgufModel {
    fn arch_label(&self) -> &'static str {
        "glm5-next"
    }

    fn vocab_size(&self) -> usize {
        self.config().vocab_size()
    }

    fn eos_token_id(&self) -> u32 {
        self.config().eos_token_id()
    }

    fn has_mtp(&self) -> bool {
        Glm5GgufModel::has_mtp(self)
    }

    fn weights_mut(&mut self) -> &mut (dyn Glm5WeightProvider + 'static) {
        self
    }

    fn weights(&self) -> &(dyn Glm5WeightProvider + 'static) {
        self
    }

    fn enable_call_trace(&mut self, _capacity: usize) -> Result<(), String> {
        Err(format!(
            "`--call-trace` is not supported for `{}` models",
            self.arch_label()
        ))
    }

    fn call_trace(&self) -> Option<&CallTrace> {
        None
    }

    fn set_model_profile_enabled(&mut self, enabled: bool) {
        self.set_profile_enabled(enabled);
    }

    fn reset_model_profile(&mut self) {
        self.reset_profile();
    }

    fn realized_placement_fingerprint(&self) -> String {
        "cpu".to_owned()
    }

    fn format_load_summary(
        &self,
        load_secs: f64,
        kv_precision: KvPrecision,
        extra: &str,
    ) -> String {
        let tensors = self.loaded_tensors();
        let mut f32_islands = 0usize;
        let mut quant_payload_bytes = 0u64;
        for t in tensors {
            if t.role() == Glm5TensorRole::F32Island
                && t.ggml_type() == fwe_formats::gguf::GgmlType::F32
                && !t.name().is_empty()
            {
                f32_islands += 1;
            } else {
                quant_payload_bytes = quant_payload_bytes.saturating_add(t.byte_len() as u64);
            }
        }
        let bank = self
            .bank_summary()
            .map_or_else(String::new, |bank| format!(", {bank}"));
        format!(
            "Loaded {:.2} GiB mapped ({} shard(s), {} tensors [{:.2} GiB quant + {} F32 islands = {:.1} MiB]) in {:.2}s (arch=glm5-next, threads={}, kv={:?}, {extra}{bank})",
            self.mapped_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            self.shard_count(),
            tensors.len(),
            quant_payload_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            f32_islands,
            self.f32_island_bytes() as f64 / (1024.0 * 1024.0),
            load_secs,
            self.num_threads(),
            kv_precision,
        )
    }

    fn format_accel_summary(&self) -> Option<String> {
        None
    }
    fn expert_store_stats(&self) -> Option<ExpertStoreStats> {
        self.bank_stats()
    }

    fn expert_memory_valve(&self) -> Option<Arc<dyn ElasticMemoryValve>> {
        let valve: Arc<dyn ElasticMemoryValve> = self.bank_valve()?;
        Some(valve)
    }
}

impl RunnerTelemetry<Glm5GgufModel> for Glm5Runner {
    fn set_runner_profile_enabled(&mut self, _enabled: bool) {}

    fn reset_runner_profile(&mut self) {}

    fn format_prefill_profile(
        &self,
        model: &Glm5GgufModel,
        prompt_tokens: usize,
        prefill_secs: f64,
    ) -> Option<String> {
        if prompt_tokens == 0 {
            return None;
        }
        let p = model.profile();
        let d = prompt_tokens as f64;
        let ms = |ns: u64| (ns as f64) / 1e6 / d;
        Some(format!(
            "Prefill profile (ms/token over {prompt_tokens} tokens, total {prefill_secs:.2} s = {:.2} ms/token): cpu_dot={:.2} ({}) | cpu_lm_head={:.2} ({})",
            prefill_secs * 1000.0 / d,
            ms(p.dot_ns),
            p.dot_calls,
            ms(p.lm_head_ns),
            p.lm_head_calls,
        ))
    }

    fn format_decode_profile(
        &self,
        model: &Glm5GgufModel,
        decode_steps: usize,
        decode_secs: f64,
    ) -> Option<String> {
        if decode_steps == 0 {
            return None;
        }
        let p = model.profile();
        let d = decode_steps as f64;
        let ms = |ns: u64| (ns as f64) / 1e6 / d;
        let total_ms = (decode_secs * 1000.0) / d;
        let accounted = ms(p.dot_ns) + ms(p.lm_head_ns);
        Some(format!(
            "Profile (ms/step over {decode_steps} steps, total={total_ms:.2} ms/step): cpu_dot={:.2} ({}) | cpu_lm_head={:.2} ({}) | other={:.2}",
            ms(p.dot_ns),
            p.dot_calls,
            ms(p.lm_head_ns),
            p.lm_head_calls,
            (total_ms - accounted).max(0.0),
        ))
    }
}

/// Loader for GLM-5.3-Flash (`general.architecture == "glm5-next"`) single-file or sharded GGUFs.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Glm5Loader;

impl ModelLoader for Glm5Loader {
    fn architecture(&self) -> &'static str {
        "glm5-next"
    }

    fn supports_expert_store(&self) -> bool {
        true
    }

    fn supports_expert_snapshot(&self) -> bool {
        true
    }

    fn supports_expert_memory_valve(&self) -> bool {
        true
    }

    fn default_kv_precision(&self) -> KvPrecision {
        KvPrecision::F16
    }

    fn supports_mmap_release_after_use(&self) -> bool {
        true
    }

    fn load(
        &self,
        checkpoint: ModelCheckpoint,
        args: &ModelLoadArgs<'_>,
    ) -> Result<LoadedParts, Box<dyn std::error::Error>> {
        if args.kv_precision != KvPrecision::F16 {
            return Err(
                fwe_runtime::glm5_model::Glm5RunnerError::UnsupportedKvPrecision {
                    got: args.kv_precision,
                }
                .into(),
            );
        }
        if args.max_seq_len == 0 {
            return Err(fwe_runtime::cache::CacheError::ZeroMaxSeqLen.into());
        }
        if args.fpga_cfg.is_some() {
            return Err(
                "FPGA split offload (`--fpga-dev`) is not supported for architecture `glm5-next`"
                    .into(),
            );
        }
        let effective_backend = match args.gpu_backend {
            Some(choice) => choice,
            None => {
                if args.gpu_vram_bytes > 0 {
                    GpuBackendChoice::Auto
                } else {
                    GpuBackendChoice::Cpu
                }
            }
        };
        match checkpoint {
            ModelCheckpoint::Gguf(mut sharded) => {
                let tokenizer = BpeTokenizer::from_sharded_gguf(&mut sharded)?;
                if effective_backend == GpuBackendChoice::Cpu {
                    let mut model = match args.expert_store {
                        None => Glm5GgufModel::from_sharded_gguf(sharded, args.threads)?,
                        Some(store) => Glm5GgufModel::from_sharded_gguf_with_expert_store(
                            sharded,
                            args.threads,
                            store,
                        )?,
                    };
                    if args.mmap_release_after_use {
                        model.enable_mmap_release_after_use();
                    }
                    let runner = Glm5Runner::new_boxed_with_allocator(
                        model.config().clone(),
                        args.max_seq_len,
                        args.kv_precision,
                        std::sync::Arc::clone(&args.allocator),
                    )?;
                    let engine = Engine::without_draft_head(model, runner, args.use_speculative)?;
                    return Ok((tokenizer, Box::new(engine), ComputePlacement::SingleCpu));
                }

                if effective_backend == GpuBackendChoice::Hip
                    && args
                        .expert_store
                        .is_some_and(|store| store.options().valve_config().is_some())
                {
                    return Err(
                        "`--expert-reserve-mib` is not supported with `--gpu-backend hip`: HIP host-bank registration pins physical pages in GTT, so `MADV_DONTNEED` cannot release them (pass `--expert-reserve-mib 0` or `FWE_EXPERT_STORE_VALVE=0`)"
                            .into(),
                    );
                }

                let host = match args.expert_store {
                    None => Glm5GgufModel::from_sharded_gguf(sharded, 1)?,
                    Some(store) => {
                        Glm5GgufModel::from_sharded_gguf_with_expert_store(sharded, 1, store)?
                    }
                };
                let cfg = host.config().clone();
                let policy = args.glm_prefill_policy;
                let initial_slots = args.initial_slots.max(1);
                let placement = ComputePlacement::SingleGpuIeee {
                    int8_tile_prefill: policy.uses_int8_tile_prefill(),
                };
                #[cfg(not(any(feature = "cuda", feature = "hip")))]
                let _ = (&cfg, placement);
                let opened = open_glm5_gpu_backend(
                    effective_backend,
                    &host,
                    args.gpu_vram_bytes,
                    args.max_seq_len,
                    initial_slots,
                )?;
                match opened {
                    #[cfg(feature = "cuda")]
                    OpenedGpuBackend::Cuda(dev) => {
                        let model = crate::glm5_gpu_model::Glm5GpuModel::from_host_model(
                            host,
                            *dev,
                            "cuda",
                            args.max_seq_len,
                            initial_slots,
                            args.gpu_vram_bytes,
                            None,
                            policy,
                        )?;
                        let runner =
                            Glm5Runner::new_gpu_boxed(cfg, args.max_seq_len, args.kv_precision)?;
                        let engine =
                            Engine::without_draft_head(model, runner, args.use_speculative)?;
                        Ok((tokenizer, Box::new(engine), placement))
                    }
                    #[cfg(feature = "hip")]
                    OpenedGpuBackend::Hip {
                        dev,
                        weight_arena_bytes,
                    } => {
                        let model = crate::glm5_gpu_model::Glm5GpuModel::from_host_model(
                            host,
                            *dev,
                            "hip",
                            args.max_seq_len,
                            initial_slots,
                            args.gpu_vram_bytes,
                            weight_arena_bytes,
                            policy,
                        )?;
                        let runner =
                            Glm5Runner::new_gpu_boxed(cfg, args.max_seq_len, args.kv_precision)?;
                        let engine =
                            Engine::without_draft_head(model, runner, args.use_speculative)?;
                        Ok((tokenizer, Box::new(engine), placement))
                    }
                }
            }
            ModelCheckpoint::Bundle(_) => {
                Err("model bundle loading is not supported for architecture `glm5-next`".into())
            }
        }
    }

    fn inspect_gguf(
        &self,
        model_name: &str,
        gguf: &ShardedGgufFile,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let cfg = gguf.extract_glm5_config()?;
        crate::print_glm5_config(model_name, &cfg);
        Ok(())
    }
}

/// Inspector for multimodal projector checkpoints (`general.architecture == "clip"`).
///
/// An mmproj file carries a vision encoder, not a text model, so it never loads as an engine;
/// `inspect-gguf` validates its `glm5v` metadata and tensor directory, and the serving side
/// pairs it with a text checkpoint.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Glm5vMmprojLoader;

impl ModelLoader for Glm5vMmprojLoader {
    fn architecture(&self) -> &'static str {
        "clip"
    }

    fn load(
        &self,
        _checkpoint: ModelCheckpoint,
        _args: &ModelLoadArgs<'_>,
    ) -> Result<LoadedParts, Box<dyn std::error::Error>> {
        Err(
            "an mmproj checkpoint carries a vision projector, not a standalone text model; pass \
             the text model GGUF to --model and the projector GGUF to --mmproj"
                .into(),
        )
    }

    fn inspect_gguf(
        &self,
        model_name: &str,
        gguf: &ShardedGgufFile,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let spec = gguf.extract_glm5v_mmproj_spec()?;
        crate::print_glm5v_mmproj(model_name, &spec);
        Ok(())
    }
}

/// Loader for Qwen3-Next (`general.architecture == "qwen3next"`) single-file or sharded GGUFs.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Qwen3NextLoader;

impl ModelLoader for Qwen3NextLoader {
    fn architecture(&self) -> &'static str {
        "qwen3next"
    }

    fn supports_expert_store(&self) -> bool {
        true
    }

    fn load(
        &self,
        checkpoint: ModelCheckpoint,
        args: &ModelLoadArgs<'_>,
    ) -> Result<LoadedParts, Box<dyn std::error::Error>> {
        if args.gpu_vram_bytes > 0 {
            return Err(
                "GPU VRAM offload (`--gpu-vram-mib`) is not wired for architecture `qwen3next`"
                    .into(),
            );
        }
        match checkpoint {
            ModelCheckpoint::Gguf(mut sharded) => {
                let tokenizer = BpeTokenizer::from_sharded_gguf(&mut sharded)?;
                let model = Qwen3NextGgufModel::load(
                    sharded,
                    args.threads,
                    args.expert_store,
                    args.fpga_cfg,
                )?;
                let placement = model.compute_placement();
                let runner = Qwen35Runner::new_boxed_with_allocator(
                    model.trunk_config().clone(),
                    args.max_seq_len,
                    args.kv_precision,
                    std::sync::Arc::clone(&args.allocator),
                )?;
                let engine = Engine::new(model, runner, args.use_speculative)?;
                Ok((tokenizer, Box::new(engine), placement))
            }
            ModelCheckpoint::Bundle(_) => {
                Err("model bundle loading is not supported for architecture `qwen3next`".into())
            }
        }
    }

    fn inspect_gguf(
        &self,
        model_name: &str,
        gguf: &ShardedGgufFile,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let cfg = gguf.extract_qwen3next_config()?;
        crate::print_qwen3next_config(model_name, &cfg);
        Ok(())
    }
}

/// Ordered registry of [`ModelLoader`] implementations keyed by `general.architecture`.
#[derive(Debug, Default)]
pub(crate) struct ModelLoaderRegistry {
    loaders: Vec<Box<dyn ModelLoader>>,
}

impl ModelLoaderRegistry {
    pub(crate) fn new() -> Self {
        Self {
            loaders: Vec::new(),
        }
    }

    pub(crate) fn builtin() -> Result<Self, ModelRegistryError> {
        let mut registry = Self::new();
        registry.register(Box::new(Qwen35Loader))?;
        registry.register(Box::new(Qwen4Loader))?;
        registry.register(Box::new(Glm5Loader))?;
        registry.register(Box::new(Qwen3NextLoader))?;
        registry.register(Box::new(Glm5vMmprojLoader))?;
        Ok(registry)
    }

    pub(crate) fn register(
        &mut self,
        loader: Box<dyn ModelLoader>,
    ) -> Result<(), ModelRegistryError> {
        let arch = loader.architecture();
        if arch.is_empty() || arch.chars().any(char::is_whitespace) {
            return Err(ModelRegistryError::InvalidKey(arch));
        }
        if self
            .loaders
            .iter()
            .any(|existing| existing.architecture() == arch)
        {
            return Err(ModelRegistryError::DuplicateKey(arch));
        }
        self.loaders.push(loader);
        Ok(())
    }

    pub(crate) fn resolve(&self, arch: &str) -> Result<&dyn ModelLoader, ModelRegistryError> {
        if let Some(loader) = self.loaders.iter().find(|l| l.architecture() == arch) {
            return Ok(loader.as_ref());
        }
        Err(ModelRegistryError::UnknownArchitecture {
            found: arch.to_owned(),
            known: self.loaders.iter().map(|l| l.architecture()).collect(),
        })
    }

    /// Resolves `arch` against this registry, refuses `mmap_release_after_use` unless the resolved
    /// loader implements it, fills in [`ModelLoader::default_kv_precision`] when `kv_precision` is
    /// `None`, and loads `checkpoint` into a [`LoadedEngine`].
    pub(crate) fn load_opened(
        &self,
        arch: &str,
        checkpoint: ModelCheckpoint,
        options: EngineLoadOptions<'_>,
    ) -> Result<LoadedEngine, Box<dyn std::error::Error>> {
        let EngineLoadOptions {
            threads,
            max_seq_len,
            kv_precision,
            gpu_vram_bytes,
            gpu_backend,
            glm_prefill_policy,
            initial_slots,
            fpga_cfg,
            use_speculative,
            accel_qsa,
            mmap_release_after_use,
            expert_store,
            allocator,
        } = options;
        let allocator =
            allocator.unwrap_or_else(|| std::sync::Arc::new(fwe_core::elastic::EagerHeapAllocator));
        let loader = self.resolve(arch)?;
        if gpu_backend == Some(GpuBackendChoice::Cpu) && gpu_vram_bytes > 0 {
            return Err("`--gpu-backend cpu` cannot be combined with `--gpu-vram-mib > 0`".into());
        }
        if gpu_backend == Some(GpuBackendChoice::Hip) && loader.architecture() != "glm5-next" {
            return Err(format!(
                "`--gpu-backend hip` is currently supported for architecture `glm5-next`, not `{}`",
                loader.architecture()
            )
            .into());
        }
        if matches!(
            gpu_backend,
            Some(GpuBackendChoice::Cuda | GpuBackendChoice::Auto)
        ) && gpu_vram_bytes == 0
            && loader.architecture() != "glm5-next"
        {
            return Err(format!(
                "`--gpu-backend` on architecture `{}` requires `--gpu-vram-mib <MiB>` to set the CUDA VRAM budget",
                loader.architecture()
            )
            .into());
        }
        if mmap_release_after_use && !loader.supports_mmap_release_after_use() {
            return Err(format!(
                "`--mmap-release-after-use` is not supported for architecture `{}`",
                loader.architecture()
            )
            .into());
        }
        // The store is proved against the checkpoint here, before any loader runs: its layout
        // is the GGUF's plan and a record of every MoE layer is the GGUF's bytes.
        let checked = match expert_store {
            Some(options) => {
                if !loader.supports_expert_store() {
                    return Err(format!(
                        "`--expert-store` is not supported for architecture `{}`",
                        loader.architecture()
                    )
                    .into());
                }
                if options.snapshot_path().is_some() && !loader.supports_expert_snapshot() {
                    return Err(format!(
                        "`--expert-snapshot` is not supported for architecture `{}`",
                        loader.architecture()
                    )
                    .into());
                }
                if options.valve_config().is_some() && !loader.supports_expert_memory_valve() {
                    return Err(format!(
                        "`--expert-reserve-mib` is not supported for architecture `{}`",
                        loader.architecture()
                    )
                    .into());
                }
                let ModelCheckpoint::Gguf(gguf) = &checkpoint else {
                    return Err(
                        "`--expert-store` takes a GGUF checkpoint, not a model bundle".into(),
                    );
                };
                Some(crate::glm5_expert_store::check(options, gguf)?)
            }
            None => None,
        };
        let resolved_kv = kv_precision.unwrap_or_else(|| loader.default_kv_precision());
        let cuda_state = (gpu_vram_bytes > 0).then_some(CudaStateConfig {
            max_seq_len,
            kv_precision: resolved_kv,
            enable_snapshots: use_speculative,
            accel_qsa,
        });
        let args = ModelLoadArgs {
            threads,
            max_seq_len,
            kv_precision: resolved_kv,
            gpu_vram_bytes,
            gpu_backend,
            glm_prefill_policy,
            initial_slots: initial_slots.max(1),
            cuda_state,
            fpga_cfg,
            use_speculative,
            mmap_release_after_use,
            expert_store: checked.as_ref(),
            allocator,
        };
        let (tokenizer, mut engine, compute_placement) = loader.load(checkpoint, &args)?;
        if let Some(checked) = &checked {
            engine.bind_expert_snapshot(checked.snapshot_handle().clone());
        }
        Ok(LoadedEngine {
            tokenizer,
            engine,
            kv_precision: resolved_kv,
            compute_placement,
        })
    }

    /// Opens `model_path` once, resolves its registered [`ModelLoader`], fills in the loader's
    /// [`ModelLoader::default_kv_precision`] when `kv_precision` is `None`, and returns the
    /// initialized [`LoadedEngine`].
    pub(crate) fn load_path(
        &self,
        model_path: &Path,
        options: EngineLoadOptions<'_>,
    ) -> Result<LoadedEngine, Box<dyn std::error::Error>> {
        let (arch, checkpoint) = ModelCheckpoint::open(model_path)?;
        self.load_opened(&arch, checkpoint, options)
    }

    pub(crate) fn inspect_gguf(
        &self,
        model_name: &str,
        gguf: &ShardedGgufFile,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let arch = gguf.architecture()?;
        let loader = self.resolve(arch)?;
        loader.inspect_gguf(model_name, gguf)
    }
}

/// Loads a [`LoadedEngine`] from a single/sharded `.gguf` or `.fwe` model bundle via
/// [`ModelLoaderRegistry::builtin`], using the architecture's
/// [`ModelLoader::default_kv_precision`] when `kv_precision` is `None`.
pub(crate) fn load_engine(
    model_path: &Path,
    options: EngineLoadOptions<'_>,
) -> Result<LoadedEngine, Box<dyn std::error::Error>> {
    ModelLoaderRegistry::builtin()?.load_path(model_path, options)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::Write as _;

    use fwe_formats::gguf::{GgufError, GgufFile};
    use fwe_formats::gguf_writer::{GgufKv, write_gguf};
    use fwe_formats::model_bundle::pack_qwen35_model_bundle;
    use fwe_runtime::cache::{HybridLayerCache, TrunkSnapshot};
    use fwe_runtime::model::{ModelError, Qwen35Checkpoint};

    use super::*;

    /// Adapter exposing [`GgufCpuModel`] as a trunk-only model (`has_mtp = false`) without
    /// `--call-trace`.
    struct TrunkOnlyModel(GgufCpuModel);

    impl LoadedModel<dyn Qwen35Weights> for TrunkOnlyModel {
        fn arch_label(&self) -> &'static str {
            "trunk-only"
        }

        fn vocab_size(&self) -> usize {
            self.0.config().vocab_size()
        }

        fn eos_token_id(&self) -> u32 {
            self.0.config().eos_token_id()
        }

        fn has_mtp(&self) -> bool {
            false
        }

        fn weights_mut(&mut self) -> &mut (dyn Qwen35Weights + 'static) {
            &mut self.0
        }

        fn weights(&self) -> &(dyn Qwen35Weights + 'static) {
            &self.0
        }

        fn enable_call_trace(&mut self, _capacity: usize) -> Result<(), String> {
            Err("call trace unsupported on trunk-only adapter".to_owned())
        }

        fn call_trace(&self) -> Option<&CallTrace> {
            None
        }

        fn set_model_profile_enabled(&mut self, _enabled: bool) {}
        fn reset_model_profile(&mut self) {}

        fn realized_placement_fingerprint(&self) -> String {
            self.0.realized_placement_fingerprint()
        }

        fn format_load_summary(
            &self,
            _load_secs: f64,
            _kv_precision: KvPrecision,
            extra: &str,
        ) -> String {
            format!("trunk-only ({extra})")
        }

        fn format_accel_summary(&self) -> Option<String> {
            None
        }
    }

    impl RunnerTelemetry<TrunkOnlyModel> for Qwen35Runner {
        fn set_runner_profile_enabled(&mut self, _enabled: bool) {}
        fn reset_runner_profile(&mut self) {}
        fn format_prefill_profile(
            &self,
            _m: &TrunkOnlyModel,
            _n: usize,
            _s: f64,
        ) -> Option<String> {
            None
        }
        fn format_decode_profile(&self, _m: &TrunkOnlyModel, _n: usize, _s: f64) -> Option<String> {
            None
        }
    }

    /// Adapter implementing [`ModelRunner`] (without [`DraftHead`]) by delegation.
    struct TrunkOnlyRunner(Box<Qwen35Runner>);

    impl RunnerTelemetry<TrunkOnlyModel> for TrunkOnlyRunner {
        fn set_runner_profile_enabled(&mut self, _enabled: bool) {}
        fn reset_runner_profile(&mut self) {}
        fn format_prefill_profile(
            &self,
            _m: &TrunkOnlyModel,
            _n: usize,
            _s: f64,
        ) -> Option<String> {
            None
        }
        fn format_decode_profile(&self, _m: &TrunkOnlyModel, _n: usize, _s: f64) -> Option<String> {
            None
        }
    }

    impl VisionPrefillRunner for TrunkOnlyRunner {
        fn glm5_text_config(&self) -> Option<&Glm5Config> {
            None
        }

        fn forward_prefill_chunk_with_images<'a>(
            &'a mut self,
            _weights: &mut Self::Weights,
            _chunk: &[u32],
            _images: &mut ImageEmbeddingCursor<'_>,
            _compute_last_logits: bool,
        ) -> Result<Option<&'a [f32]>, String> {
            Err("model architecture does not support glm5v image embeddings".to_owned())
        }
    }

    impl StageDigest for TrunkOnlyRunner {
        fn set_stage_digests_enabled(&mut self, enabled: bool) {
            self.0.set_stage_digests_enabled(enabled);
        }

        fn stage_digests_enabled(&self) -> bool {
            self.0.stage_digests_enabled()
        }

        fn clear_stage_digests(&mut self) {
            self.0.clear_stage_digests();
        }

        fn stage_digests(&self) -> &[(StageId, u64)] {
            self.0.stage_digests()
        }
    }

    impl ModelRunner for TrunkOnlyRunner {
        type Cache = HybridLayerCache;
        type Weights = dyn Qwen35Weights;
        type Error = ModelError;

        fn new_sequence(&self) -> Result<Box<SeqState<Self::Cache>>, Self::Error> {
            self.0.new_sequence()
        }

        fn swap_sequence(
            &mut self,
            seq: &mut Box<SeqState<Self::Cache>>,
        ) -> Result<(), Self::Error> {
            self.0.swap_sequence(seq)
        }
        fn kv_bytes_per_cell(&self) -> usize {
            self.0.kv_bytes_per_cell()
        }

        fn committed_kv_bytes(&self) -> usize {
            self.0.committed_kv_bytes()
        }

        fn reserve_kv_cells(&mut self, target_cells: usize) -> Result<(), Self::Error> {
            self.0.reserve_kv_cells(target_cells)
        }

        fn shrink_kv_cells(&mut self, keep_cells: usize) -> Result<(), Self::Error> {
            self.0.shrink_kv_cells(keep_cells)
        }

        fn allocate_trunk_snapshot(&self) -> Result<Box<TrunkSnapshot>, Self::Error> {
            self.0.allocate_trunk_snapshot()
        }

        fn reset(&mut self, weights: &mut Self::Weights) -> Result<(), Self::Error> {
            self.0.reset(weights)
        }

        fn trunk_position(&self) -> usize {
            self.0.trunk_position()
        }

        fn trunk_hidden_col(&self, col: usize) -> Option<&[f32]> {
            self.0.trunk_hidden_col(col)
        }

        fn forward_columns(
            &mut self,
            weights: &mut Self::Weights,
            tokens: &[u32],
        ) -> Result<&[f32], Self::Error> {
            self.0.forward_columns(weights, tokens)
        }

        fn forward_prefill_chunk(
            &mut self,
            weights: &mut Self::Weights,
            tokens: &[u32],
            compute_last_logits: bool,
        ) -> Result<Option<&[f32]>, Self::Error> {
            self.0
                .forward_prefill_chunk(weights, tokens, compute_last_logits)
        }

        fn project_logits(
            &mut self,
            weights: &mut Self::Weights,
            trunk_col: usize,
        ) -> Result<&[f32], Self::Error> {
            self.0.project_logits(weights, trunk_col)
        }

        fn forward_decode_batch(
            &mut self,
            weights: &mut Self::Weights,
            other_seqs: &mut [Box<SeqState<Self::Cache>>],
            tokens: &[u32],
        ) -> Result<&[f32], Self::Error> {
            self.0.forward_decode_batch(weights, other_seqs, tokens)
        }

        fn forward_verify_batch(
            &mut self,
            weights: &mut Self::Weights,
            tokens: &[u32],
            snap_col0: &mut TrunkSnapshot,
        ) -> Result<(), Self::Error> {
            self.0.forward_verify_batch(weights, tokens, snap_col0)
        }

        fn restore_trunk(
            &mut self,
            weights: &mut Self::Weights,
            snapshot: &TrunkSnapshot,
        ) -> Result<(), Self::Error> {
            self.0.restore_trunk(weights, snapshot)
        }

        type Checkpoint = Qwen35Checkpoint;

        fn supports_checkpoints(&self, weights: &Self::Weights) -> bool {
            self.0.supports_checkpoints(weights)
        }

        fn capture_checkpoint(
            &self,
            weights: &Self::Weights,
            last_trunk_col: Option<usize>,
        ) -> Result<Self::Checkpoint, Self::Error> {
            self.0.capture_checkpoint(weights, last_trunk_col)
        }

        fn restore_checkpoint(
            &mut self,
            weights: &mut Self::Weights,
            checkpoint: &Self::Checkpoint,
        ) -> Result<(), Self::Error> {
            self.0.restore_checkpoint(weights, checkpoint)
        }

        fn checkpoint_position(checkpoint: &Self::Checkpoint) -> usize {
            Qwen35Runner::checkpoint_position(checkpoint)
        }

        fn checkpoint_allocated_bytes(checkpoint: &Self::Checkpoint) -> usize {
            Qwen35Runner::checkpoint_allocated_bytes(checkpoint)
        }

        fn state_serialized_bytes(
            &self,
            weights: &Self::Weights,
            last_trunk_col: Option<usize>,
        ) -> Result<usize, Self::Error> {
            self.0.state_serialized_bytes(weights, last_trunk_col)
        }

        fn write_state(
            &self,
            weights: &Self::Weights,
            last_trunk_col: Option<usize>,
            dst: &mut dyn std::io::Write,
        ) -> Result<usize, Self::Error> {
            self.0.write_state(weights, last_trunk_col, dst)
        }

        fn read_state(
            &mut self,
            weights: &mut Self::Weights,
            src: &mut dyn std::io::Read,
        ) -> Result<usize, Self::Error> {
            self.0.read_state(weights, src)
        }

        fn rebind_checkpoint(
            &self,
            weights: &Self::Weights,
            checkpoint: &Self::Checkpoint,
        ) -> Result<Self::Checkpoint, Self::Error> {
            self.0.rebind_checkpoint(weights, checkpoint)
        }

        fn checkpoint_serialized_bytes(
            &self,
            weights: &Self::Weights,
            checkpoint: &Self::Checkpoint,
        ) -> Result<usize, Self::Error> {
            self.0.checkpoint_serialized_bytes(weights, checkpoint)
        }

        fn write_checkpoint(
            &self,
            weights: &Self::Weights,
            checkpoint: &Self::Checkpoint,
            dst: &mut dyn std::io::Write,
        ) -> Result<usize, Self::Error> {
            self.0.write_checkpoint(weights, checkpoint, dst)
        }

        fn read_checkpoint(
            &self,
            weights: &Self::Weights,
            src: &mut dyn std::io::Read,
        ) -> Result<Self::Checkpoint, Self::Error> {
            self.0.read_checkpoint(weights, src)
        }
    }

    #[test]
    fn trunk_only_runner_works_behind_engine_handle_without_draft_head()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let gguf_path = dir.path().join("tiny_qwen35.gguf");
        crate::gguf_model::tests::write_tiny_qwen35_gguf(&gguf_path)?;
        let mut gguf = GgufFile::open(&gguf_path)?;
        let model = GgufCpuModel::from_gguf(&mut gguf, 2, 0, None, None)?;
        let runner = Qwen35Runner::new_boxed(model.config().clone(), 32, KvPrecision::F32)?;
        let vocab = model.config().vocab_size();

        let mut handle: Box<dyn EngineHandle> = Box::new(Engine::without_draft_head(
            TrunkOnlyModel(model),
            Box::new(TrunkOnlyRunner(runner)),
            true,
        )?);
        assert_eq!(handle.arch_label(), "trunk-only");
        assert!(!handle.has_mtp());
        assert_eq!(handle.mtp_position(), None);
        assert!(handle.sync_mtp_kv(1, 0, 0).is_err());
        assert!(handle.forward_mtp_from_trunk(1, 0, 0).is_err());
        assert!(handle.forward_mtp_from_hidden(1, 0).is_err());
        assert!(handle.rollback_mtp_to(0).is_err());
        assert!(handle.enable_call_trace(16).is_err());

        // Speculative verify + partial rollback works purely through ModelRunner without DraftHead.
        handle.set_conversation_capacity(2)?;
        let first = argmax_token(
            handle
                .forward_prefill_chunk(&[2, 4], true)?
                .ok_or("missing logits")?,
        )?;
        let step1 = argmax_token(handle.forward_single_token(first)?)?;
        let step2 = argmax_token(handle.forward_single_token(step1)?)?;
        handle.reset()?;
        let _ = handle.forward_prefill_chunk(&[2, 4], true)?;
        let verify = [first, step1, (step2 + 1) % (vocab as u32)];
        assert!(handle.run_verify_batch(&[first], None).is_err());
        assert!(
            handle
                .run_verify_batch(&[1u32; MAX_DECODE_COLUMNS + 1], None)
                .is_err()
        );
        let mut saved = vec![0.0_f32; vocab];
        let (acc, next_tok) = handle.run_verify_batch(&verify, Some(&mut saved))?;
        assert_eq!(acc, 1);
        assert_eq!(next_tok, step2);
        assert_eq!(argmax_token(&saved)?, step2);
        // Requesting `use_mtp: true` on a trunk-only engine must fail loudly, not skip silently.
        assert!(
            handle
                .commit_verify_outcome(&verify, acc, 2, true, 32)
                .is_err()
        );
        let (col, pos) = handle.commit_verify_outcome(&verify, acc, 2, false, 32)?;
        assert_eq!((col, pos), (0, 3));
        assert_eq!(handle.trunk_position(), 4);

        // Conversation 1 is isolated from conversation 0.
        handle.bind_conversation(1)?;
        assert_eq!(handle.trunk_position(), 0);
        handle.bind_conversation(0)?;
        assert_eq!(handle.trunk_position(), 4);

        // `commit_verify_outcome` cannot replay or rewind without a fresh `run_verify_batch`,
        // nor after `forward_single_token` advances past a full-accept commit.
        assert!(
            handle
                .commit_verify_outcome(&verify, 0, 3, false, 32)
                .is_err()
        );
        let next_full = argmax_token(handle.forward_single_token(step2)?)?;
        let bonus_expected = argmax_token(handle.forward_single_token(next_full)?)?;
        handle.reset()?;
        let _ = handle.forward_prefill_chunk(&[2, 4, first, step1], true)?;
        let full_batch = [step2, next_full];
        let (acc_full, bonus) = handle.run_verify_batch(&full_batch, None)?;
        assert_eq!((acc_full, bonus), (1, bonus_expected));
        // Mismatched verify_tokens rejected without disarming the armed batch.
        assert!(
            handle
                .commit_verify_outcome(&[step2, (next_full + 1) % (vocab as u32)], 1, 4, false, 32)
                .is_err()
        );
        let _ = handle.commit_verify_outcome(&full_batch, 1, 4, false, 32)?;
        assert_eq!(handle.trunk_position(), 6);
        let _ = handle.forward_single_token(bonus)?;
        assert_eq!(handle.trunk_position(), 7);
        assert!(
            handle
                .commit_verify_outcome(&full_batch, 0, 4, false, 32)
                .is_err()
        );
        assert_eq!(handle.trunk_position(), 7);

        // `WithDraftHead` paired with a checkpoint where `has_mtp() == false` (despite runner
        // cache having MTP capacity) rejects all four MTP operations up front.
        let mut gguf2 = GgufFile::open(&gguf_path)?;
        let model2 = GgufCpuModel::from_gguf(&mut gguf2, 2, 0, None, None)?;
        let runner2 = Qwen35Runner::new_boxed(model2.config().clone(), 32, KvPrecision::F32)?;
        let mut no_mtp_weights: Box<dyn EngineHandle> =
            Box::new(Engine::new(TrunkOnlyModel(model2), runner2, false)?);
        assert!(!no_mtp_weights.has_mtp());
        assert_eq!(no_mtp_weights.mtp_position(), None);
        assert!(no_mtp_weights.sync_mtp_kv(1, 0, 0).is_err());
        assert!(no_mtp_weights.forward_mtp_from_trunk(1, 0, 0).is_err());
        assert!(no_mtp_weights.forward_mtp_from_hidden(1, 0).is_err());
        assert!(no_mtp_weights.rollback_mtp_to(0).is_err());
        assert!(
            no_mtp_weights
                .commit_verify_outcome(&[1, 2], 1, 0, false, 32)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn qwen35_and_qwen4_engines_verify_speculation_and_call_trace_capability()
    -> Result<(), Box<dyn std::error::Error>> {
        // 1. Qwen3.8 through `load_engine`: call-trace capability works and speculative verify
        // matches K=1 greedy token IDs across rejected, partial, and full batches.
        let dir = tempfile::tempdir()?;
        let q35_path = dir.path().join("tiny_qwen35.gguf");
        crate::gguf_model::tests::write_tiny_qwen35_gguf(&q35_path)?;

        let mut q35_plain = load_engine(
            &q35_path,
            EngineLoadOptions {
                threads: 2,
                max_seq_len: 48,
                kv_precision: Some(KvPrecision::F32),
                gpu_vram_bytes: 0,
                gpu_backend: None,
                glm_prefill_policy: Glm5GpuPrefillPolicy::default(),
                initial_slots: 1,
                fpga_cfg: None,
                use_speculative: false,
                accel_qsa: true,
                mmap_release_after_use: false,
                expert_store: None,
                allocator: None,
            },
        )?
        .engine;
        let mut q35_spec = load_engine(
            &q35_path,
            EngineLoadOptions {
                threads: 2,
                max_seq_len: 48,
                kv_precision: Some(KvPrecision::F32),
                gpu_vram_bytes: 0,
                gpu_backend: None,
                glm_prefill_policy: Glm5GpuPrefillPolicy::default(),
                initial_slots: 1,
                fpga_cfg: None,
                use_speculative: true,
                accel_qsa: true,
                mmap_release_after_use: false,
                expert_store: None,
                allocator: None,
            },
        )?
        .engine;
        assert_eq!(q35_plain.arch_label(), "qwen35");
        q35_plain.enable_call_trace(128)?;
        q35_plain.set_profile_enabled(true);

        let prompt = [3u32, 5, 7, 11];
        let first = argmax_token(
            q35_plain
                .forward_prefill_chunk(&prompt, true)?
                .ok_or("missing logits")?,
        )?;
        let mut expected = vec![first];
        let mut cur = first;
        for _ in 0..6 {
            cur = argmax_token(q35_plain.forward_single_token(cur)?)?;
            expected.push(cur);
        }
        let trace = q35_plain.call_trace().ok_or("expected qwen35 call trace")?;
        assert!(!trace.records().is_empty());

        let spec_first = argmax_token(
            q35_spec
                .forward_prefill_chunk(&prompt, true)?
                .ok_or("missing logits")?,
        )?;
        assert_eq!(spec_first, expected[0]);
        for c in 0..prompt.len() - 1 {
            q35_spec.sync_mtp_kv(prompt[c + 1], c, c as u32)?;
        }
        // Forced mismatch (accepted = 0), partial (accepted = 1), and full (accepted = 2):
        let _ = q35_spec.forward_mtp_from_trunk(
            expected[0],
            prompt.len() - 1,
            (prompt.len() - 1) as u32,
        )?;
        let v0 = [expected[0], (expected[1] + 1) % 256, 0];
        let mut logits_buf = vec![0.0_f32; q35_spec.vocab_size()];
        let (acc0, tok0) = q35_spec.run_verify_batch(&v0, Some(&mut logits_buf))?;
        assert_eq!((acc0, tok0), (0, expected[1]));
        assert_eq!(argmax_token(&logits_buf)?, expected[1]);
        let (col0, pos0) = q35_spec.commit_verify_outcome(&v0, 0, prompt.len() as u32, true, 48)?;

        let _ = q35_spec.forward_mtp_from_trunk(expected[1], col0, pos0)?;
        let v1 = [expected[1], expected[2], (expected[3] + 1) % 256];
        let (acc1, tok1) = q35_spec.run_verify_batch(&v1, Some(&mut logits_buf))?;
        assert_eq!((acc1, tok1), (1, expected[3]));
        assert_eq!(argmax_token(&logits_buf)?, expected[3]);
        let (col1, pos1) =
            q35_spec.commit_verify_outcome(&v1, 1, (prompt.len() + 1) as u32, true, 48)?;

        let _ = q35_spec.forward_mtp_from_trunk(expected[3], col1, pos1)?;
        let v2 = [expected[3], expected[4], expected[5]];
        let (acc2, tok2) = q35_spec.run_verify_batch(&v2, Some(&mut logits_buf))?;
        assert_eq!((acc2, tok2), (2, expected[6]));
        assert_eq!(argmax_token(&logits_buf)?, expected[6]);
        let _ = q35_spec.commit_verify_outcome(&v2, 2, (prompt.len() + 3) as u32, true, 48)?;
        assert_eq!(q35_spec.mtp_position(), Some(q35_spec.trunk_position() - 1));

        // 2. Verify `fwe generate` (`run_generate`) produces identical token IDs to sequential
        // K=1 runner execution on both Qwen3.8 and Qwen4 across plain, MTP, and n-gram decode,
        // and routes `--call-trace` strictly through the capability method.
        let q35_ref_ids = {
            let mut gguf = GgufFile::open(&q35_path)?;
            let tok = BpeTokenizer::from_gguf(&mut gguf)?;
            let mut model = GgufCpuModel::from_gguf(&mut gguf, 2, 0, None, None)?;
            let eos = tok.eos_token_id().unwrap_or(model.config().eos_token_id());
            let mut runner = Qwen35Runner::new_boxed(model.config().clone(), 48, KvPrecision::F32)?;
            let p_ids = tok.encode("Hi!", true);
            let mut logits = &[][..];
            for &t in &p_ids {
                logits = runner.forward_columns(&mut model, &[t])?;
            }
            let mut next = argmax_token(logits)?;
            let mut out = Vec::new();
            loop {
                out.push(next);
                if next == eos || out.len() >= 6 {
                    break;
                }
                next = argmax_token(runner.forward_columns(&mut model, &[next])?)?;
            }
            out
        };
        assert!(!q35_ref_ids.is_empty());

        let base_q35_args = |extra: &[&str]| -> Vec<String> {
            let mut v = vec![
                q35_path.display().to_string(),
                "--prompt".to_owned(),
                "Hi!".to_owned(),
                "--max-tokens".to_owned(),
                "6".to_owned(),
                "--threads".to_owned(),
                "2".to_owned(),
                "--max-seq-len".to_owned(),
                "48".to_owned(),
                "--kv".to_owned(),
                "f32".to_owned(),
            ];
            v.extend(extra.iter().map(|s| (*s).to_owned()));
            v
        };
        let trace_csv = dir.path().join("qwen35_calls.csv");
        let trace_str = trace_csv.display().to_string();
        let q35_gen_plain = crate::run_generate(&base_q35_args(&[]))?;
        let q35_gen_mtp = crate::run_generate(&base_q35_args(&[
            "--use-mtp",
            "--spec-draft-max",
            "2",
            "--call-trace",
            &trace_str,
        ]))?;
        let q35_gen_ngram = crate::run_generate(&base_q35_args(&[
            "--spec-ngram",
            "1",
            "--spec-draft-max",
            "2",
        ]))?;
        assert_eq!(q35_gen_plain.generated_ids, q35_ref_ids);
        assert_eq!(q35_gen_mtp.generated_ids, q35_ref_ids);
        assert_eq!(q35_gen_ngram.generated_ids, q35_ref_ids);
        assert!(trace_csv.is_file());

        let (_q4_dir, shard) = crate::qwen4_model::tests::make_synthetic_two_shard_qwen4(false)?;
        let mut q4_eng = load_engine(
            &shard,
            EngineLoadOptions {
                threads: 2,
                max_seq_len: 32,
                kv_precision: Some(KvPrecision::F32),
                gpu_vram_bytes: 0,
                gpu_backend: None,
                glm_prefill_policy: Glm5GpuPrefillPolicy::default(),
                initial_slots: 1,
                fpga_cfg: None,
                use_speculative: false,
                accel_qsa: true,
                mmap_release_after_use: false,
                expert_store: None,
                allocator: None,
            },
        )?
        .engine;
        assert_eq!(q4_eng.arch_label(), "qwen4exp");
        assert!(q4_eng.enable_call_trace(64).is_err());
        assert!(q4_eng.call_trace().is_none());

        let q4_ref_ids = {
            let mut sharded = ShardedGgufFile::open(&shard)?;
            let tok = BpeTokenizer::from_sharded_gguf(&mut sharded)?;
            let mut model = Qwen4GgufModel::from_sharded_gguf(sharded, 2, 0)?;
            let eos = tok.eos_token_id().unwrap_or(model.config().eos_token_id());
            let mut runner = Qwen4Runner::new_boxed(model.config().clone(), 48, KvPrecision::F32)?;
            let p_ids = tok.encode("Hi!", true);
            let mut logits = &[][..];
            for &t in &p_ids {
                logits = runner.forward_columns(&mut model, &[t])?;
            }
            let mut next = argmax_token(logits)?;
            let mut out = Vec::new();
            loop {
                out.push(next);
                if next == eos || out.len() >= 6 {
                    break;
                }
                next = argmax_token(runner.forward_columns(&mut model, &[next])?)?;
            }
            out
        };
        assert!(!q4_ref_ids.is_empty());

        let base_q4_args = |extra: &[&str]| -> Vec<String> {
            let mut v = vec![
                shard.display().to_string(),
                "--prompt".to_owned(),
                "Hi!".to_owned(),
                "--max-tokens".to_owned(),
                "6".to_owned(),
                "--threads".to_owned(),
                "2".to_owned(),
                "--max-seq-len".to_owned(),
                "48".to_owned(),
                "--kv".to_owned(),
                "f32".to_owned(),
            ];
            v.extend(extra.iter().map(|s| (*s).to_owned()));
            v
        };
        let q4_bad_trace = dir.path().join("qwen4_calls.csv").display().to_string();
        assert!(crate::run_generate(&base_q4_args(&["--call-trace", &q4_bad_trace])).is_err());
        let q4_gen_plain = crate::run_generate(&base_q4_args(&[]))?;
        let q4_gen_mtp = crate::run_generate(&base_q4_args(&[
            "--use-mtp",
            "--spec-draft-max",
            "2",
            "--profile",
        ]))?;
        let q4_gen_ngram = crate::run_generate(&base_q4_args(&[
            "--spec-ngram",
            "1",
            "--spec-draft-max",
            "2",
        ]))?;
        assert_eq!(q4_gen_plain.generated_ids, q4_ref_ids);
        assert_eq!(q4_gen_mtp.generated_ids, q4_ref_ids);
        assert_eq!(q4_gen_ngram.generated_ids, q4_ref_ids);
        Ok(())
    }

    #[test]
    fn mmap_release_after_use_flag_is_rejected_for_unmapped_architectures()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let q35_path = dir.path().join("tiny_qwen35.gguf");
        crate::gguf_model::tests::write_tiny_qwen35_gguf(&q35_path)?;
        let err = crate::run_generate(&[
            q35_path.display().to_string(),
            "--prompt-ids".to_owned(),
            "7".to_owned(),
            "--max-tokens".to_owned(),
            "2".to_owned(),
            "--max-seq-len".to_owned(),
            "128".to_owned(),
            "--mmap-release-after-use".to_owned(),
        ])
        .err()
        .ok_or("`--mmap-release-after-use` unexpectedly accepted for `qwen35`")?;
        assert_eq!(
            err.to_string(),
            "`--mmap-release-after-use` is not supported for architecture `qwen35`"
        );
        Ok(())
    }

    #[test]
    fn stage_digests_are_stable_across_runs_and_thread_counts_for_both_models()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let q35_path = dir.path().join("tiny_qwen35.gguf");
        crate::gguf_model::tests::write_tiny_qwen35_gguf(&q35_path)?;
        // Widen all Qwen4 projection dimensions to >= 32 (`4 * MIN_ROWS_PER_WORKER`) and
        // `context_length` to 128 so every linear/MoE/shared-expert projection fans out across
        // worker threads and multi-chunk prefill + decode crosses `seq_len >= 64`.
        let q4_dir = dir.path().join("qwen4");
        let shard = crate::qwen4_model::tests::make_synthetic_two_shard_qwen4_with_geometry(
            &q4_dir, false, 32, 32, 32, 128,
        )?;
        // 68-byte prompt spans three prefill chunks (`32 + 32 + 4`) and reaches `seq_len >= 68`,
        // crossing the `seq_len >= 64` split-GQA boundary on Qwen3.8 during both prefill and decode.
        let long_prompt = "Stage digest stability check across multiple prefill chunks & splits";
        assert_eq!(long_prompt.len(), 68);

        for (model_path, arch) in [
            (q35_path.as_path(), "qwen35"),
            (shard.as_path(), "qwen4exp"),
        ] {
            let run_with = |prompt: &str, threads: &str, extra: &[&str]| {
                let mut args = vec![
                    model_path.display().to_string(),
                    "--prompt".to_owned(),
                    prompt.to_owned(),
                    "--max-tokens".to_owned(),
                    "6".to_owned(),
                    "--threads".to_owned(),
                    threads.to_owned(),
                    "--max-seq-len".to_owned(),
                    "96".to_owned(),
                    "--kv".to_owned(),
                    "f32".to_owned(),
                    "--stage-digests".to_owned(),
                ];
                args.extend(extra.iter().map(|s| (*s).to_owned()));
                crate::run_generate(&args)
            };

            // Speculative flags are rejected cleanly when `--stage-digests` is active.
            assert!(run_with("Hello world!", "2", &["--use-mtp"]).is_err());
            assert!(run_with("Hello world!", "2", &["--spec-ngram", "1"]).is_err());

            let rep_t1_a = run_with(long_prompt, "1", &[])?;
            let rep_t1_b = run_with(long_prompt, "1", &[])?;
            let rep_t2 = run_with(long_prompt, "2", &[])?;
            let rep_t4 = run_with(long_prompt, "4", &[])?;
            let rep_t8 = run_with(long_prompt, "8", &[])?;
            let rep_other = run_with(
                "Alternate 68-byte prompt checking stage digest sensitivity on chunks",
                "1",
                &[],
            )?;

            assert!(!rep_t1_a.stage_digest_lines.is_empty());
            assert!(
                rep_t1_a
                    .stage_digest_lines
                    .iter()
                    .any(|l| l.contains(&format!("arch={arch} pass=prefill.0 stage=embed")))
            );
            assert!(
                !rep_t1_a
                    .stage_digest_lines
                    .iter()
                    .any(|l| l.contains(&format!("arch={arch} pass=prefill.0 stage=logits"))),
                "{arch}: non-final prefill chunk must not emit stage=logits"
            );
            assert!(
                rep_t1_a
                    .stage_digest_lines
                    .iter()
                    .any(|l| l.contains(&format!("arch={arch} pass=prefill.1 stage=embed")))
            );
            assert!(
                rep_t1_a
                    .stage_digest_lines
                    .iter()
                    .any(|l| l.contains(&format!("arch={arch} pass=prefill.2 stage=logits")))
            );
            assert!(
                rep_t1_a
                    .stage_digest_lines
                    .last()
                    .is_some_and(|l| l.contains(&format!("arch={arch} pass=chain stage=logits")))
            );
            assert!(rep_t1_a.logits_chain.is_some());
            assert_eq!(rep_t1_a, rep_t1_b, "{arch}: repeated 1-thread run");
            assert_eq!(rep_t1_a, rep_t2, "{arch}: 1-thread vs 2-thread run");
            assert_eq!(rep_t1_a, rep_t4, "{arch}: 1-thread vs 4-thread run");
            assert_eq!(rep_t1_a, rep_t8, "{arch}: 1-thread vs 8-thread run");
            assert_ne!(
                rep_t1_a.logits_chain, rep_other.logits_chain,
                "{arch}: distinct prompts must produce distinct digest chains"
            );
            assert_ne!(
                rep_t1_a.stage_digest_lines, rep_other.stage_digest_lines,
                "{arch}: distinct prompts must produce distinct stage lines"
            );
        }

        Ok(())
    }

    /// Loader whose `load` always fails with a fixed message, so a test can tell whether `load` ran.
    #[derive(Debug)]
    pub(crate) struct SyntheticLoader(pub(crate) &'static str);

    /// Like [`SyntheticLoader`], for an architecture that reads its routed experts from an
    /// expert store, so a test can tell whether the store's check came before `load`.
    #[derive(Debug)]
    pub(crate) struct StoreLoader(pub(crate) &'static str);

    impl ModelLoader for StoreLoader {
        fn architecture(&self) -> &'static str {
            self.0
        }

        fn supports_expert_store(&self) -> bool {
            true
        }

        fn load(
            &self,
            checkpoint: ModelCheckpoint,
            args: &ModelLoadArgs<'_>,
        ) -> Result<LoadedParts, Box<dyn std::error::Error>> {
            SyntheticLoader(self.0).load(checkpoint, args)
        }

        fn inspect_gguf(
            &self,
            model_name: &str,
            gguf: &ShardedGgufFile,
        ) -> Result<(), Box<dyn std::error::Error>> {
            SyntheticLoader(self.0).inspect_gguf(model_name, gguf)
        }
    }

    impl ModelLoader for SyntheticLoader {
        fn architecture(&self) -> &'static str {
            self.0
        }

        fn load(
            &self,
            _checkpoint: ModelCheckpoint,
            _args: &ModelLoadArgs<'_>,
        ) -> Result<LoadedParts, Box<dyn std::error::Error>> {
            Err("synthetic loader invoked".into())
        }

        fn inspect_gguf(
            &self,
            _model_name: &str,
            _gguf: &ShardedGgufFile,
        ) -> Result<(), Box<dyn std::error::Error>> {
            Ok(())
        }
    }

    #[test]
    fn an_expert_store_is_refused_for_an_architecture_without_it_and_for_a_bundle()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        // Never opened: both refusals come before the store is looked at.
        let options = crate::glm5_expert_store::ExpertStoreOptions::new(
            dir.path().join("unused.k3xs"),
            None,
            std::num::NonZeroU32::new(1),
            false,
        )?;
        let q35_path = dir.path().join("store_refused_q35.gguf");
        crate::gguf_model::tests::write_tiny_qwen35_gguf(&q35_path)?;
        let refused = |registry: &ModelLoaderRegistry,
                       path: &std::path::Path|
         -> Result<String, Box<dyn std::error::Error>> {
            Ok(
                match registry.load_path(
                    path,
                    EngineLoadOptions {
                        threads: 1,
                        max_seq_len: 16,
                        kv_precision: None,
                        gpu_vram_bytes: 0,
                        gpu_backend: None,
                        glm_prefill_policy: Glm5GpuPrefillPolicy::default(),
                        initial_slots: 1,
                        fpga_cfg: None,
                        use_speculative: false,
                        accel_qsa: true,
                        mmap_release_after_use: false,
                        expert_store: Some(&options),
                        allocator: None,
                    },
                ) {
                    Ok(_) => "loaded".to_owned(),
                    Err(err) => err.to_string(),
                },
            )
        };
        assert_eq!(
            refused(&ModelLoaderRegistry::builtin()?, &q35_path)?,
            "`--expert-store` is not supported for architecture `qwen35`"
        );
        // A bundle is refused for an architecture that serves stores too.
        let bundle_dir = dir.path().join("store_refused.fwe");
        {
            let mut src_gguf = GgufFile::open(&q35_path)?;
            let src_tok = BpeTokenizer::from_gguf(&mut src_gguf)?;
            pack_qwen35_model_bundle(
                &mut src_gguf,
                &src_tok,
                "tiny-qwen35".to_owned(),
                &bundle_dir,
                false,
                2,
            )?;
        }
        let mut serving = ModelLoaderRegistry::new();
        serving.register(Box::new(StoreLoader("qwen35")))?;
        assert_eq!(
            refused(&serving, &bundle_dir)?,
            "`--expert-store` takes a GGUF checkpoint, not a model bundle"
        );
        // An architecture that serves `--expert-store` without bank snapshots (`qwen3next`)
        // refuses `--expert-snapshot` before opening the store, rather than silently ignoring it.
        let qnext_path = dir.path().join("snapshot_refused_qnext.gguf");
        write_gguf(
            &mut std::fs::File::create(&qnext_path)?,
            &[GgufKv::Str("general.architecture", "qwen3next")],
            &[],
        )?;
        let with_snap = options
            .clone()
            .with_snapshot(Some(dir.path().join("bank.k3sn")), 300)?;
        let snap_refused = match ModelLoaderRegistry::builtin()?.load_path(
            &qnext_path,
            EngineLoadOptions {
                threads: 1,
                max_seq_len: 16,
                kv_precision: None,
                gpu_vram_bytes: 0,
                gpu_backend: None,
                glm_prefill_policy: Glm5GpuPrefillPolicy::default(),
                initial_slots: 1,
                fpga_cfg: None,
                use_speculative: false,
                accel_qsa: true,
                mmap_release_after_use: false,
                expert_store: Some(&with_snap),
                allocator: None,
            },
        ) {
            Ok(_) => "loaded".to_owned(),
            Err(err) => err.to_string(),
        };
        assert_eq!(
            snap_refused,
            "`--expert-snapshot` is not supported for architecture `qwen3next`"
        );
        let with_valve = options.clone().with_valve(
            Some(fwe_expert_store::valve::ValveConfig {
                reserve_bytes: 64 << 20,
                ..fwe_expert_store::valve::ValveConfig::default()
            }),
            None,
        );
        let valve_refused = match ModelLoaderRegistry::builtin()?.load_path(
            &qnext_path,
            EngineLoadOptions {
                threads: 1,
                max_seq_len: 16,
                kv_precision: None,
                gpu_vram_bytes: 0,
                gpu_backend: None,
                glm_prefill_policy: Glm5GpuPrefillPolicy::default(),
                initial_slots: 1,
                fpga_cfg: None,
                use_speculative: false,
                accel_qsa: true,
                mmap_release_after_use: false,
                expert_store: Some(&with_valve),
                allocator: None,
            },
        ) {
            Ok(_) => "loaded".to_owned(),
            Err(err) => err.to_string(),
        };
        assert_eq!(
            valve_refused,
            "`--expert-reserve-mib` is not supported for architecture `qwen3next`"
        );
        Ok(())
    }

    #[test]
    fn mmap_release_after_use_is_rejected_before_any_loader_without_the_hook_runs()
    -> Result<(), Box<dyn std::error::Error>> {
        // Each GGUF names its architecture and carries nothing else. A loader that got into `load`
        // would fail on the missing configuration, or on `load` itself for the synthetic loader,
        // so the flag's own error is what shows the rejection comes first.
        let dir = tempfile::tempdir()?;
        let mut registry = ModelLoaderRegistry::builtin()?;
        registry.register(Box::new(SyntheticLoader("custom_arch")))?;
        for arch in ["qwen35", "qwen4exp", "custom_arch"] {
            let path = dir.path().join(format!("{arch}.gguf"));
            write_gguf(
                &mut std::fs::File::create(&path)?,
                &[GgufKv::Str("general.architecture", arch)],
                &[],
            )?;
            let load =
                |mmap_release_after_use: bool| -> Result<String, Box<dyn std::error::Error>> {
                    match registry.load_path(
                        &path,
                        EngineLoadOptions {
                            threads: 1,
                            max_seq_len: 16,
                            kv_precision: None,
                            gpu_vram_bytes: 0,
                            gpu_backend: None,
                            glm_prefill_policy: Glm5GpuPrefillPolicy::default(),
                            initial_slots: 1,
                            fpga_cfg: None,
                            use_speculative: false,
                            accel_qsa: true,
                            mmap_release_after_use,
                            expert_store: None,
                            allocator: None,
                        },
                    ) {
                        Ok(_) => {
                            Err(format!("`{arch}` unexpectedly loaded a header-only GGUF").into())
                        }
                        Err(err) => Ok(err.to_string()),
                    }
                };
            let without_flag = load(false)?;
            assert!(
                !without_flag.contains("--mmap-release-after-use"),
                "{arch}: {without_flag}"
            );
            assert_eq!(
                load(true)?,
                format!("`--mmap-release-after-use` is not supported for architecture `{arch}`")
            );
        }
        Ok(())
    }

    #[test]
    fn model_loader_registry_autodetects_known_architectures_and_lists_them_on_unknown()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;

        // 1. Auto-detect `qwen35` single-file GGUF, packed `.fwe` bundle, and `qwen4exp` sharded GGUF.
        let q35_path = dir.path().join("auto_qwen35.gguf");
        crate::gguf_model::tests::write_tiny_qwen35_gguf(&q35_path)?;
        let q35_loaded = load_engine(
            &q35_path,
            EngineLoadOptions {
                threads: 2,
                max_seq_len: 32,
                kv_precision: None,
                gpu_vram_bytes: 0,
                gpu_backend: None,
                glm_prefill_policy: Glm5GpuPrefillPolicy::default(),
                initial_slots: 1,
                fpga_cfg: None,
                use_speculative: false,
                accel_qsa: true,
                mmap_release_after_use: false,
                expert_store: None,
                allocator: None,
            },
        )?;
        assert_eq!(q35_loaded.engine.arch_label(), "qwen35");
        assert_eq!(q35_loaded.kv_precision, KvPrecision::Q8_0);

        let bundle_dir = dir.path().join("auto_qwen35.fwe");
        {
            let mut src_gguf = GgufFile::open(&q35_path)?;
            let src_tok = BpeTokenizer::from_gguf(&mut src_gguf)?;
            pack_qwen35_model_bundle(
                &mut src_gguf,
                &src_tok,
                "tiny-qwen35".to_owned(),
                &bundle_dir,
                false,
                2,
            )?;
        }
        let bundle_eng = load_engine(
            &bundle_dir,
            EngineLoadOptions {
                threads: 2,
                max_seq_len: 32,
                kv_precision: Some(KvPrecision::F32),
                gpu_vram_bytes: 0,
                gpu_backend: None,
                glm_prefill_policy: Glm5GpuPrefillPolicy::default(),
                initial_slots: 1,
                fpga_cfg: None,
                use_speculative: false,
                accel_qsa: true,
                mmap_release_after_use: false,
                expert_store: None,
                allocator: None,
            },
        )?
        .engine;
        assert_eq!(bundle_eng.arch_label(), "qwen35");

        let q4_dir = dir.path().join("auto_qwen4");
        let q4_shard1 = crate::qwen4_model::tests::make_synthetic_two_shard_qwen4_with_geometry(
            &q4_dir, false, 16, 8, 16, 64,
        )?;
        assert_eq!(Qwen4Loader.default_kv_precision(), KvPrecision::Q8_0);
        let q4_loaded = load_engine(
            &q4_shard1,
            EngineLoadOptions {
                threads: 2,
                max_seq_len: 32,
                kv_precision: Some(KvPrecision::F32),
                gpu_vram_bytes: 0,
                gpu_backend: None,
                glm_prefill_policy: Glm5GpuPrefillPolicy::default(),
                initial_slots: 1,
                fpga_cfg: None,
                use_speculative: false,
                accel_qsa: true,
                mmap_release_after_use: false,
                expert_store: None,
                allocator: None,
            },
        )?;
        assert_eq!(q4_loaded.engine.arch_label(), "qwen4exp");
        assert_eq!(q4_loaded.kv_precision, KvPrecision::F32);

        let registry = ModelLoaderRegistry::builtin()?;
        let q35_sharded = ShardedGgufFile::open(&q35_path)?;
        registry.inspect_gguf("tiny-q35", &q35_sharded)?;
        let q4_sharded = ShardedGgufFile::open(&q4_shard1)?;
        registry.inspect_gguf("tiny-q4", &q4_sharded)?;

        let glm5_path = dir.path().join("auto_glm5.gguf");
        std::fs::write(&glm5_path, fwe_glm5_fixture::tiny_glm5_gguf()?)?;
        let glm5_loaded = load_engine(
            &glm5_path,
            EngineLoadOptions {
                threads: 2,
                max_seq_len: 32,
                kv_precision: None,
                gpu_vram_bytes: 0,
                gpu_backend: None,
                glm_prefill_policy: Glm5GpuPrefillPolicy::default(),
                initial_slots: 1,
                fpga_cfg: None,
                use_speculative: false,
                accel_qsa: true,
                mmap_release_after_use: false,
                expert_store: None,
                allocator: None,
            },
        )?;
        assert_eq!(glm5_loaded.engine.arch_label(), "glm5-next");
        assert_eq!(glm5_loaded.kv_precision, KvPrecision::F16);
        let glm5_sharded = ShardedGgufFile::open(&glm5_path)?;
        registry.inspect_gguf("tiny-glm5", &glm5_sharded)?;

        let q3n_path = dir.path().join("auto_qwen3next.gguf");
        crate::qwen3next_model::tests::write_tiny_qwen3next_gguf(&q3n_path)?;
        let q3n_loaded = load_engine(
            &q3n_path,
            EngineLoadOptions {
                threads: 2,
                max_seq_len: 32,
                kv_precision: None,
                gpu_vram_bytes: 0,
                gpu_backend: None,
                glm_prefill_policy: Glm5GpuPrefillPolicy::default(),
                initial_slots: 1,
                fpga_cfg: None,
                use_speculative: false,
                accel_qsa: true,
                mmap_release_after_use: false,
                expert_store: None,
                allocator: None,
            },
        )?;
        assert_eq!(q3n_loaded.engine.arch_label(), "qwen3next");
        assert_eq!(q3n_loaded.kv_precision, KvPrecision::Q8_0);
        let q3n_sharded = ShardedGgufFile::open(&q3n_path)?;
        registry.inspect_gguf("tiny-qwen3next", &q3n_sharded)?;

        // 2. Unknown `general.architecture` (including whitespace-padded names) produces one error
        // naming every registered architecture on both `load_engine` and `inspect_gguf`.
        for bad_arch in ["unregistered_model", " qwen35 "] {
            let unknown_path = dir.path().join(format!("unknown_{}.gguf", bad_arch.trim()));
            {
                let mut f = std::fs::File::create(&unknown_path)?;
                write_gguf(
                    &mut f,
                    &[GgufKv::Str("general.architecture", bad_arch)],
                    &[],
                )?;
            }
            let load_err = match load_engine(
                &unknown_path,
                EngineLoadOptions {
                    threads: 2,
                    max_seq_len: 32,
                    kv_precision: Some(KvPrecision::F32),
                    gpu_vram_bytes: 0,
                    gpu_backend: None,
                    glm_prefill_policy: Glm5GpuPrefillPolicy::default(),
                    initial_slots: 1,
                    fpga_cfg: None,
                    use_speculative: false,
                    accel_qsa: true,
                    mmap_release_after_use: false,
                    expert_store: None,
                    allocator: None,
                },
            ) {
                Ok(_) => return Err("unknown architecture unexpectedly loaded".into()),
                Err(err) => err.to_string(),
            };
            assert_eq!(
                load_err,
                format!(
                    "unsupported GGUF architecture `{bad_arch}` (known architectures: qwen35, qwen4exp, glm5-next, qwen3next, clip)"
                )
            );

            let unknown_sharded = ShardedGgufFile::open(&unknown_path)?;
            let inspect_err = match registry.inspect_gguf("unknown", &unknown_sharded) {
                Ok(()) => {
                    return Err("inspect_gguf unexpectedly accepted unknown architecture".into());
                }
                Err(err) => err.to_string(),
            };
            assert_eq!(inspect_err, load_err);
        }

        // 3. Missing, empty, or non-string `general.architecture` fails loudly with exact
        // `GgufError` metadata diagnostics before loader dispatch.
        let missing_arch_path = dir.path().join("missing_arch.gguf");
        {
            let mut f = std::fs::File::create(&missing_arch_path)?;
            write_gguf(&mut f, &[GgufKv::Str("general.name", "no-arch")], &[])?;
        }
        let missing_err = match load_engine(
            &missing_arch_path,
            EngineLoadOptions {
                threads: 2,
                max_seq_len: 32,
                kv_precision: Some(KvPrecision::F32),
                gpu_vram_bytes: 0,
                gpu_backend: None,
                glm_prefill_policy: Glm5GpuPrefillPolicy::default(),
                initial_slots: 1,
                fpga_cfg: None,
                use_speculative: false,
                accel_qsa: true,
                mmap_release_after_use: false,
                expert_store: None,
                allocator: None,
            },
        ) {
            Ok(_) => return Err("missing architecture unexpectedly loaded".into()),
            Err(err) => err,
        };
        assert!(matches!(
            missing_err.downcast_ref::<GgufError>(),
            Some(GgufError::MissingMetadata("general.architecture"))
        ));
        let missing_sharded = ShardedGgufFile::open(&missing_arch_path)?;
        let missing_inspect_err = match registry.inspect_gguf("missing", &missing_sharded) {
            Ok(()) => return Err("inspect_gguf accepted missing architecture".into()),
            Err(err) => err,
        };
        assert!(matches!(
            missing_inspect_err.downcast_ref::<GgufError>(),
            Some(GgufError::MissingMetadata("general.architecture"))
        ));

        for (file, kv) in [
            ("bad_type_arch.gguf", GgufKv::U32("general.architecture", 9)),
            ("empty_arch.gguf", GgufKv::Str("general.architecture", "")),
        ] {
            let bad_path = dir.path().join(file);
            {
                let mut f = std::fs::File::create(&bad_path)?;
                write_gguf(&mut f, &[kv], &[])?;
            }
            let bad_err = match load_engine(
                &bad_path,
                EngineLoadOptions {
                    threads: 2,
                    max_seq_len: 32,
                    kv_precision: Some(KvPrecision::F32),
                    gpu_vram_bytes: 0,
                    gpu_backend: None,
                    glm_prefill_policy: Glm5GpuPrefillPolicy::default(),
                    initial_slots: 1,
                    fpga_cfg: None,
                    use_speculative: false,
                    accel_qsa: true,
                    mmap_release_after_use: false,
                    expert_store: None,
                    allocator: None,
                },
            ) {
                Ok(_) => return Err("invalid architecture metadata unexpectedly loaded".into()),
                Err(err) => err,
            };
            assert!(matches!(
                bad_err.downcast_ref::<GgufError>(),
                Some(GgufError::InvalidMetadataValue("general.architecture"))
            ));
            let bad_sharded = ShardedGgufFile::open(&bad_path)?;
            let bad_inspect_err = match registry.inspect_gguf("bad", &bad_sharded) {
                Ok(()) => return Err("inspect_gguf accepted invalid architecture".into()),
                Err(err) => err,
            };
            assert!(matches!(
                bad_inspect_err.downcast_ref::<GgufError>(),
                Some(GgufError::InvalidMetadataValue("general.architecture"))
            ));
        }

        // 4. Multi-shard `into_single_shard` returns `Err(self)`, `Qwen35Loader` rejects
        // multi-shard GGUFs, and `Qwen4Loader` rejects `.fwe` model bundles.
        let two_shard = ShardedGgufFile::open(&q4_shard1)?;
        let multi = match two_shard.into_single_shard() {
            Ok(_) => return Err("2-shard checkpoint unexpectedly unwrapped as 1 shard".into()),
            Err(multi) => multi,
        };
        assert_eq!(multi.shard_count(), 2);

        let default_args = ModelLoadArgs {
            threads: 1,
            max_seq_len: 16,
            kv_precision: KvPrecision::F32,
            gpu_vram_bytes: 0,
            gpu_backend: None,
            glm_prefill_policy: Glm5GpuPrefillPolicy::default(),
            initial_slots: 1,
            cuda_state: None,
            fpga_cfg: None,
            use_speculative: false,
            mmap_release_after_use: false,
            expert_store: None,
            allocator: std::sync::Arc::new(fwe_core::elastic::EagerHeapAllocator),
        };
        let q35_multi_err = match Qwen35Loader.load(ModelCheckpoint::Gguf(multi), &default_args) {
            Ok(_) => return Err("Qwen35Loader unexpectedly accepted multi-shard GGUF".into()),
            Err(err) => err.to_string(),
        };
        assert!(q35_multi_err.contains("got 2 shards"), "{q35_multi_err}");

        let bundle_reader = ModelBundleReader::open(&bundle_dir)?;
        let q4_bundle_err = match Qwen4Loader.load(
            ModelCheckpoint::Bundle(Box::new(bundle_reader)),
            &default_args,
        ) {
            Ok(_) => return Err("Qwen4Loader unexpectedly accepted model bundle".into()),
            Err(err) => err.to_string(),
        };
        assert!(
            q4_bundle_err.contains("not supported for architecture `qwen4exp`"),
            "{q4_bundle_err}"
        );

        // 5. Registry enforces non-empty, whitespace-free, unique architecture keys and includes
        // newly registered loaders in unknown-architecture diagnostics and dispatch.
        let mut custom_reg = ModelLoaderRegistry::builtin()?;
        assert_eq!(
            custom_reg.register(Box::new(SyntheticLoader(""))),
            Err(ModelRegistryError::InvalidKey(""))
        );
        assert_eq!(
            custom_reg.register(Box::new(SyntheticLoader(" qwen35 "))),
            Err(ModelRegistryError::InvalidKey(" qwen35 "))
        );
        assert_eq!(
            custom_reg.register(Box::new(SyntheticLoader("qwen35"))),
            Err(ModelRegistryError::DuplicateKey("qwen35"))
        );
        custom_reg.register(Box::new(SyntheticLoader("custom_arch")))?;
        let nope_err = match custom_reg.resolve("nope") {
            Ok(_) => return Err("resolve unexpectedly accepted unknown architecture".into()),
            Err(err) => err.to_string(),
        };
        assert_eq!(
            nope_err,
            "unsupported GGUF architecture `nope` (known architectures: qwen35, qwen4exp, glm5-next, qwen3next, clip, custom_arch)"
        );

        let custom_path = dir.path().join("custom_arch.gguf");
        {
            let mut f = std::fs::File::create(&custom_path)?;
            write_gguf(
                &mut f,
                &[GgufKv::Str("general.architecture", "custom_arch")],
                &[],
            )?;
        }
        let dispatched_err = match custom_reg.load_path(
            &custom_path,
            EngineLoadOptions {
                threads: 1,
                max_seq_len: 16,
                kv_precision: None,
                gpu_vram_bytes: 0,
                gpu_backend: None,
                glm_prefill_policy: Glm5GpuPrefillPolicy::default(),
                initial_slots: 1,
                fpga_cfg: None,
                use_speculative: false,
                accel_qsa: true,
                mmap_release_after_use: false,
                expert_store: None,
                allocator: None,
            },
        ) {
            Ok(_) => return Err("synthetic loader unexpectedly returned Ok".into()),
            Err(err) => err.to_string(),
        };
        assert_eq!(dispatched_err, "synthetic loader invoked");
        Ok(())
    }

    #[test]
    fn mmproj_checkpoints_inspect_but_never_load() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let mmproj_path = dir.path().join("mmproj.gguf");
        std::fs::File::create(&mmproj_path)?
            .write_all(&fwe_glm5_fixture::mmproj::tiny_glm5v_mmproj_gguf()?)?;

        let registry = ModelLoaderRegistry::builtin()?;
        let sharded = ShardedGgufFile::open(&mmproj_path)?;
        assert_eq!(sharded.architecture()?, "clip");
        registry.inspect_gguf("tiny-glm5v-mmproj", &sharded)?;

        let load_err = match registry.load_path(
            &mmproj_path,
            EngineLoadOptions {
                threads: 1,
                max_seq_len: 16,
                kv_precision: None,
                gpu_vram_bytes: 0,
                gpu_backend: None,
                glm_prefill_policy: Glm5GpuPrefillPolicy::default(),
                initial_slots: 1,
                fpga_cfg: None,
                use_speculative: false,
                accel_qsa: true,
                mmap_release_after_use: false,
                expert_store: None,
                allocator: None,
            },
        ) {
            Ok(_) => return Err("mmproj checkpoint unexpectedly loaded as an engine".into()),
            Err(err) => err.to_string(),
        };
        assert_eq!(
            load_err,
            "an mmproj checkpoint carries a vision projector, not a standalone text model; pass \
             the text model GGUF to --model and the projector GGUF to --mmproj"
        );
        Ok(())
    }
}
