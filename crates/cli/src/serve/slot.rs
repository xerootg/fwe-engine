//! Inference conversations: prompt-prefix cache reuse, prefill, sampling and speculative decode,
//! advanced one step at a time so several conversations can share one engine.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use fwe_core::tensor::{MAX_BATCH_COLUMNS, MAX_DECODE_COLUMNS};
use fwe_formats::tokenizer::BpeTokenizer;
use fwe_runtime::glm5_model::ImageEmbeddingCursor;
use fwe_runtime::grammar::{Grammar, GrammarSampler, GrammarVocab};
use fwe_runtime::model::argmax_token;
use fwe_runtime::reasoning_budget::{ReasoningBudgetSampler, ReasoningBudgetState};
use fwe_runtime::runner::{ColumnEntry, ColumnPlan};
use fwe_runtime::sampling::{LogitBias, SamplingParams, TokenSampler};
use fwe_runtime::speculate::draft_ngram_from_history;
use serde::Serialize;

use super::checkpoint::{SeqCheckpointEntry, SeqCheckpointRing};
use super::elastic_kv::{self, ElasticKvState, GrowthCheck};
use super::metrics::MetricsState;
use super::prompt_cache::{
    PromptCache, PromptCacheEntry, PromptCacheLimit, TwoTierChoice, claim_best_two_tier,
    slot_prefix_score,
};
use super::prompt_cache_disk::{
    ClaimedEntry, DiskCheckpointBlob, DiskSpillPayload, PromptCacheDisk, StreamLease,
};
use super::sched::{ClassPriority, PromptChunk, SlotInfo, SlotRun};
#[cfg(test)]
use super::sched::{ClientClasses, PinRefusal, SlotChoice, TaskFit, select_whole_prefix};
use super::vision::{ImageSpan, PromptKey, prefix_matches_with_spans, spans_before};
use crate::chat::{StreamContentSplitter, ToolCallOut};
use crate::engine::{EngineCheckpoint, EngineHandle};
use crate::flush_utf8_to_string;
use serde_json::{Value, json};

/// Request timings. Times are wall clock from the request's first step: with several
/// conversations interleaved they include the other conversations' steps, so the rates are the
/// rates this request saw, not the engine's throughput.
#[derive(Debug, Clone, Serialize)]
pub(super) struct TimingsOut {
    pub(super) cache_n: usize,
    pub(super) prompt_n: usize,
    pub(super) prompt_ms: f64,
    pub(super) prompt_per_second: f64,
    pub(super) predicted_n: usize,
    pub(super) predicted_ms: f64,
    pub(super) predicted_per_second: f64,
}

/// One piece of a streamed answer, with the request's timings as of that piece.
pub(super) struct StreamDelta {
    pub(super) reasoning: String,
    pub(super) content: String,
    pub(super) timings: TimingsOut,
}

pub(super) struct GenerationOutcome {
    pub(super) generated_tokens: usize,
    pub(super) hit_stop_or_eos: bool,
    /// The request `stop` / `stop_sequences` string that terminated generation, if any.
    pub(super) matched_stop: Option<String>,
    pub(super) tool_calls: Vec<ToolCallOut>,
    pub(super) timings: TimingsOut,
}

/// What the HTTP layer hands an engine for one completion.
pub(super) struct GenerationRequest {
    pub(super) prompt_tokens: Vec<u32>,
    /// Expanded image placeholder spans in `prompt_tokens` (empty for text-only requests).
    pub(super) image_spans: Vec<ImageSpan>,
    /// Contiguous projected image rows, hidden width, and `<|image|>` token ID for multimodal
    /// prefill (`None` for text-only requests).
    pub(super) image_embeddings: Option<(Arc<[f32]>, usize, u32)>,
    pub(super) max_tokens: usize,
    /// The client's explicit token cap (`None` = the server default filled `max_tokens`);
    /// the elastic floor policy reserves the declared generation up front.
    pub(super) requested_max_tokens: Option<usize>,
    pub(super) sampling: SamplingParams,
    pub(super) splitter: StreamContentSplitter,
    /// The request's compiled GBNF grammar; `None` samples freely.
    pub(super) grammar: Option<Arc<Grammar>>,
    /// Byte patterns a lazy grammar triggers on; `Some` builds the grammar sampler
    /// lazy (unconstrained until a pattern is accepted), `None` builds it eager.
    pub(super) grammar_trigger: Option<Vec<Vec<u8>>>,
    /// Per-token logit adjustments applied before penalties and drawing.
    pub(super) logit_bias: Vec<LogitBias>,
    /// The request's reasoning budget, resolved by the routes layer into token
    /// sequences and an initial state.
    pub(super) reasoning_budget: Option<ReasoningBudgetPlan>,
}

/// A resolved reasoning budget: the token sequences around a reasoning block, the cap,
/// and the state the sampler starts in (the render knows whether the prompt already
/// opened a reasoning block).
#[derive(Debug, Clone)]
pub(super) struct ReasoningBudgetPlan {
    pub(super) start_tokens: Vec<u32>,
    pub(super) end_tokens: Vec<u32>,
    pub(super) forced_tokens: Vec<u32>,
    pub(super) budget: i32,
    pub(super) initial_state: ReasoningBudgetState,
}

/// Index of an admitted conversation, `0..capacity()`.
pub(super) type SeqId = usize;

/// Whether a conversation has more work after a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StepStatus {
    Running,
    Finished,
}

/// A conversation taken for a request: its index and the server-wide admission number now
/// published as its `epoch` (`§Slot pinning` of `docs/spec/scheduler-signals.md`).
pub(super) struct Admission {
    pub(super) seq: SeqId,
    pub(super) epoch: u64,
}

/// A validated pin (`§Slot pinning` of `docs/spec/scheduler-signals.md`): the
/// conversation and the epoch it must still be idle at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SlotPin {
    pub(super) seq: SeqId,
    pub(super) epoch: u64,
}

/// Why a pinned request was refused at admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SlotConflict {
    pub(super) seq: SeqId,
    pub(super) sent_epoch: u64,
    /// The conversation's epoch now.
    pub(super) epoch: u64,
    pub(super) busy: bool,
    /// Set (`(prompt_tokens, slot_n_ctx)`) when the slot is idle at `sent_epoch` and the
    /// prompt cannot fit inside that slot's context window.
    pub(super) too_small: Option<(usize, usize)>,
}

impl SlotConflict {
    /// Formats `(message, code, slot_object)` for `409 slot_conflict` responses on both
    /// OpenAI and Anthropic routes (`docs/spec/scheduler-signals.md`, `§Slot pinning`).
    pub(super) fn describe(&self) -> (String, &'static str, Value) {
        if self.epoch != self.sent_epoch {
            (
                format!(
                    "fwe_slot: slot {} is at epoch {}, not {}",
                    self.seq, self.epoch, self.sent_epoch
                ),
                "slot_epoch",
                json!({"id": self.seq, "epoch": self.epoch, "busy": self.busy}),
            )
        } else if self.busy {
            (
                format!("fwe_slot: slot {} is serving a request", self.seq),
                "slot_busy",
                json!({"id": self.seq, "epoch": self.epoch, "busy": true}),
            )
        } else if let Some((prompt_tokens, slot_n_ctx)) = self.too_small {
            (
                format!(
                    "fwe_slot: prompt token count {prompt_tokens} exceeds slot {} context window {slot_n_ctx}",
                    self.seq
                ),
                "slot_ctx",
                json!({"id": self.seq, "epoch": self.epoch, "busy": false, "n_ctx": slot_n_ctx}),
            )
        } else {
            (
                format!("fwe_slot: slot {} is serving a request", self.seq),
                "slot_busy",
                json!({"id": self.seq, "epoch": self.epoch, "busy": true}),
            )
        }
    }
}

/// Why [`SlotEngine::admit`] took no conversation.
#[derive(Debug)]
pub(super) enum AdmitError {
    /// Every fitting conversation serves a request.
    NoFreeConversation,
    /// The request's pin named a conversation that moved on, is busy, or is too small for
    /// the prompt; nothing was admitted.
    #[cfg(test)]
    Conflict(SlotConflict),
    /// The prompt exceeds the context window of the target conversation.
    PromptTooLarge {
        prompt_tokens: usize,
        slot_n_ctx: usize,
    },
    /// The elastic KV policy refused the admission's reservation (`503`).
    Unavailable(String),
}

impl std::fmt::Display for AdmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoFreeConversation => write!(f, "every conversation is busy"),
            #[cfg(test)]
            Self::Conflict(_) => {
                write!(
                    f,
                    "the pinned conversation moved on, is busy, or is too small"
                )
            }
            Self::PromptTooLarge {
                prompt_tokens,
                slot_n_ctx,
            } => write!(
                f,
                "prompt token count {prompt_tokens} outside valid range 1..{slot_n_ctx}"
            ),
            Self::Unavailable(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for AdmitError {}

/// Default headroom used when [`SlotEngine::admit`] places a direct unpinned request outside
/// [`super::run_slot_worker`].
#[cfg(test)]
const DIRECT_ADMIT_HEADROOM: usize = 4096;

/// Places and admits one request through [`select_whole_prefix`] + [`SlotEngine::admit_at`],
/// keeping direct unit-test admissions on the same scheduling rules as the server worker.
#[cfg(test)]
pub(super) fn admit_with_scheduler<E: SlotEngine + ?Sized>(
    engine: &mut E,
    request: GenerationRequest,
    pin: Option<SlotPin>,
) -> Result<Admission, AdmitError> {
    let classes = ClientClasses::default();
    let choice = {
        let infos = engine.slot_infos();
        select_whole_prefix(
            &infos,
            &TaskFit {
                pin,
                prompt_tokens: &request.prompt_tokens,
                prompt_spans: &request.image_spans,
                n_predict: Some(request.max_tokens),
            },
            DIRECT_ADMIT_HEADROOM,
            &classes,
            0,
        )
    };
    match choice {
        SlotChoice::Run(plan) => engine.admit_at(plan.id_slot, request, 0, 0),
        SlotChoice::Refused(PinRefusal::Conflict(conflict)) => Err(AdmitError::Conflict(conflict)),
        SlotChoice::Refused(PinRefusal::NoSuchSlot(_)) | SlotChoice::Wait => {
            Err(AdmitError::NoFreeConversation)
        }
    }
}

/// One decoding conversation included in a batched decode step.
pub(super) struct DecodeTask<'a> {
    pub(super) seq: SeqId,
    pub(super) cancel: &'a AtomicBool,
}

/// An engine that holds up to [`Self::capacity`] conversations and advances them either one
/// isolated prompt prefill chunk ([`Self::step_prefill`]) or one batched decode pass across
/// generating conversations ([`Self::step_decode_batch`]), never both in the same round.
///
/// The lifecycle of a request is `admit_at` (or `admit`), then `step_prefill` / `step_decode_batch`
/// (or `step` for single-conversation callers) until [`StepStatus::Finished`] or an error, then
/// `retire`. `on_delta` receives text already split by the request's [`StreamContentSplitter`].
/// `cancel` is set by the HTTP side or the worker once the client is gone, and the conversation
/// then finishes at its next token. The worker thread owns the engine, so an implementation may
/// hold thread-bound accelerator state.
pub(super) trait SlotEngine {
    /// How many conversations can be admitted at once.
    fn capacity(&self) -> usize;

    /// Maximum prompt tokens processed in one [`Self::step_prefill`] chunk.
    fn max_prefill_columns(&self) -> usize {
        MAX_BATCH_COLUMNS
    }

    /// Read-only scheduler snapshot of every conversation (`0..capacity()`).
    fn slot_infos(&self) -> Vec<SlotInfo<'_>>;

    /// Admits `request` into conversation `seq` (`0..capacity()`), which the caller verified
    /// idle and able to fit `request.prompt_tokens`.
    fn admit_at(
        &mut self,
        seq: SeqId,
        request: GenerationRequest,
        priority: ClassPriority,
        task_seq: u64,
    ) -> Result<Admission, AdmitError>;

    /// Moves the generating conversation in `src` into idle larger conversation `dst`,
    /// assigning `dst` a fresh admission epoch and resetting `src` to idle empty.
    fn move_conversation(&mut self, src: SeqId, dst: SeqId) -> Result<Admission, String>;

    /// Current resident token count of conversation `seq` (`0` when empty or out of range).
    fn resident_len(&self, seq: SeqId) -> usize;

    /// Takes `request` into a free conversation via [`select_whole_prefix`]. Fails when every
    /// fitting conversation is admitted, or when a pin names a conversation that moved on, is
    /// busy, or is too small (`§Slot pinning`).
    #[cfg(test)]
    fn admit(
        &mut self,
        request: GenerationRequest,
        pin: Option<SlotPin>,
    ) -> Result<Admission, AdmitError> {
        admit_with_scheduler(self, request, pin)
    }

    /// Advances conversation `seq` by one isolated prompt prefill chunk, returning `(status, chunk)`.
    fn step_prefill(
        &mut self,
        seq: SeqId,
        cancel: &AtomicBool,
        on_delta: &mut dyn FnMut(StreamDelta),
    ) -> Result<(StepStatus, PromptChunk), String>;

    /// Advances `tasks` (`1..=MAX_DECODE_COLUMNS` generating conversations) together in one
    /// decode step, emitting deltas tagged with each conversation's [`SeqId`] and returning one
    /// `(seq, result)` pair per entry in `tasks` in input order.
    fn step_decode_batch(
        &mut self,
        tasks: &[DecodeTask<'_>],
        on_delta: &mut dyn FnMut(SeqId, StreamDelta),
    ) -> Vec<(SeqId, Result<StepStatus, String>)>;

    /// Advances conversation `seq` by one single-conversation prefill or decode step.
    #[cfg(test)]
    fn step(
        &mut self,
        seq: SeqId,
        cancel: &AtomicBool,
        on_delta: &mut dyn FnMut(StreamDelta),
    ) -> Result<StepStatus, String> {
        match self.request_phase(seq) {
            Some(RequestPhase::Prefill) => {
                self.step_prefill(seq, cancel, on_delta).map(|(st, _)| st)
            }
            Some(RequestPhase::Decode) => self
                .step_decode_batch(&[DecodeTask { seq, cancel }], &mut |_, delta| {
                    on_delta(delta);
                })
                .into_iter()
                .next()
                .map_or_else(|| Err("empty decode batch outcome".to_owned()), |(_, r)| r),
            None => Err(format!("conversation {seq} has no request")),
        }
    }

    /// Frees conversation `seq` for the next request and returns how its request ended.
    ///
    /// Retiring a conversation that did not finish (a step failed) returns an error and drops
    /// its prompt-prefix cache.
    fn retire(&mut self, seq: SeqId) -> Result<GenerationOutcome, String>;

    /// Which phase the request in flight on conversation `seq` is in, `None` when the
    /// conversation serves no request.
    fn request_phase(&self, seq: SeqId) -> Option<RequestPhase>;

    /// The tokens resident in retired conversation `seq` that the engine would reuse whole
    /// for a next prompt that starts with them (`docs/spec/scheduler-signals.md`,
    /// `§Generated assistant turn`), or `None` when the conversation serves a request or
    /// would reset its state instead.
    fn reusable_prefix(&mut self, seq: SeqId) -> Option<&[u32]>;

    /// Takes the server metrics accumulated since the last call: per-trunk-forward decode
    /// counters and per-request prompt, prediction and speculative figures. The worker
    /// drains this every round into the shared state the `/metrics` endpoint renders.
    fn take_metrics(&mut self) -> MetricsState;

    /// Flushes every idle conversation and RAM prompt-cache entry to the disk tier,
    /// newest entries at the highest reserved sequences and never evicting an
    /// already-flushed newer entry under the disk caps, then drains the background
    /// writer. The worker calls this once as it exits on a graceful shutdown, before the
    /// engine is dropped and the directory lock released.
    fn shutdown_flush(&mut self);
}

/// The phase of a request in flight, as [`SlotEngine::request_phase`] reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RequestPhase {
    /// Reading the prompt.
    Prefill,
    /// Generating, including the request's final steps.
    Decode,
}

/// Decode settings fixed at server start.
#[derive(Debug, Clone, Copy)]
pub(super) struct SlotSettings {
    pub(super) max_seq_len: usize,
    pub(super) use_mtp: bool,
    pub(super) spec_ngram: usize,
    pub(super) spec_draft_max: Option<usize>,
    /// Per-conversation sequence-checkpoint ring capacity (`0` disables checkpoints).
    pub(super) ctx_checkpoints: usize,
    /// Minimum token spacing between a conversation's checkpoints (`0` = no minimum).
    pub(super) checkpoint_min_step: usize,
    /// Byte budget of the RAM prompt cache parking conversations between slots.
    pub(super) cache_ram: PromptCacheLimit,
}

/// The model-backed engine: one [`EngineHandle`] shared by `N` conversations, each with its
/// own resident state, exact prompt-prefix cache reuse, sampler, and lossless MTP / n-gram
/// speculative decoding.
///
/// One conversation is bound to the engine at a time; stepping another one swaps its state in
/// by pointer ([`EngineHandle::bind_conversation`]), so every conversation produces exactly the
/// tokens it would produce alone.
pub(super) struct ModelSlot {
    engine: Box<dyn EngineHandle>,
    settings: SlotSettings,
    tokenizer: Arc<BpeTokenizer>,
    stop_token_ids: Vec<u32>,
    /// The grammar's view of the vocabulary: raw byte pieces and end-of-generation flags
    /// for every token, built once at construction and shared by every request's sampler.
    grammar_vocab: Arc<GrammarVocab>,
    conversations: Vec<Conversation>,
    /// Monotonic admission counter for least-recently-used reuse.
    admissions: u64,
    /// Monotonic prompt-piece turn counter (`SlotInfo::prompt_turn`).
    prompt_turns: u64,
    /// Monotonic decode-round turn counter (`SlotInfo::decode_turn`).
    decode_turns: u64,
    /// Metrics accumulated since the worker last drained them.
    pending: MetricsState,
    /// RAM prompt cache parking conversations displaced from slots.
    prompt_cache: PromptCache<EngineCheckpoint>,
    /// The prompt cache's disk tier, spilling and restoring conversations through files
    /// (`None` until `--cache-disk` opens it).
    disk_cache: Option<PromptCacheDisk>,
    /// Elastic KV scheduling state (`None` when `--elastic-kv` is off: every slot's whole
    /// context is committed at load).
    elastic: Option<ElasticKvState>,
    /// Widths (`ColumnPlan::len()`) of batched trunk decode forwards executed by this slot.
    #[cfg(test)]
    decode_batch_widths: Vec<usize>,
}

/// One conversation: resident state that outlives a request (the prefix cache) plus the
/// request in flight.
struct Conversation {
    /// Context limit of this slot (`<= settings.max_seq_len`).
    n_ctx: usize,
    sampler: TokenSampler,
    /// Exact sequence of tokens resident in this conversation's state
    /// (`len == trunk_position()` while it is valid).
    committed_tokens: Vec<u32>,
    /// Image spans covered by `committed_tokens` (sorted ascending, non-overlapping).
    committed_image_spans: Vec<ImageSpan>,
    /// Trunk logits emitted for `committed_tokens.last()` (valid iff non-empty).
    last_logits: Vec<f32>,
    /// Column index and position of `committed_tokens.last()` in the last trunk batch.
    last_h_col: usize,
    last_h_pos: u32,
    /// Reusable speculative decode buffers (allocated once per conversation).
    drafts: [u32; MAX_DECODE_COLUMNS],
    verify_buf: [u32; MAX_DECODE_COLUMNS],
    last_admitted: u64,
    /// Client class of the active request (`0` when idle).
    task_priority: ClassPriority,
    /// Client class of the resident conversation held in `committed_tokens`.
    last_priority: ClassPriority,
    /// Arrival order of the active request (`0` when idle).
    task_seq: u64,
    /// Last prompt-piece turn index served for the active request (`0` before its first piece).
    prompt_turn: u64,
    /// Last decode-round turn index served for the active request (`0` before its first decode step).
    decode_turn: u64,
    /// Sequence checkpoints captured at prefill chunk boundaries of this conversation's
    /// engine state, for partial prompt-prefix reuse on a later turn.
    checkpoints: SeqCheckpointRing<EngineCheckpoint>,
    generation: Option<Box<Generation>>,
    /// Trunk forwards this conversation has run (prefill chunks, decode singles and
    /// verification batches) — the fwe counterpart of the fork's ubatch count.
    ubatches: u64,
    /// Speculative batches whose every draft was accepted.
    #[cfg(test)]
    full_accepts: usize,
}

/// One request in flight on a conversation.
struct Generation {
    prompt_tokens: Vec<u32>,
    image_spans: Vec<ImageSpan>,
    image_embeddings: Option<(Arc<[f32]>, usize, u32)>,
    max_tokens: usize,
    requested_max_tokens: Option<usize>,
    sampling: SamplingParams,
    splitter: StreamContentSplitter,
    phase: Phase,
    /// Prompt tokens reused from the prefix cache (decided by the first step).
    cache_n: usize,
    /// Prompt tokens after `cache_n` already prefilled.
    prefilled_n: usize,
    t_prefill: Option<Instant>,
    prompt_ms: f64,
    t_decode: Option<Instant>,
    history: Vec<u32>,
    generated_tokens: usize,
    hit_stop_or_eos: bool,
    client_cancelled: bool,
    pending_utf8: Vec<u8>,
    piece_buf: String,
    /// The request's grammar sampler, advanced by every sampled token; `None` samples
    /// freely.
    grammar: Option<GrammarSampler>,
    /// The request's reasoning budget, advanced by every sampled token; while forcing,
    /// the sampler may only draw the forced token.
    reasoning_budget: Option<ReasoningBudgetSampler>,
    /// Per-token logit biases applied before penalties and drawing.
    logit_bias: Vec<LogitBias>,
    /// The resident state ran ahead of `committed_tokens`; drop the prefix cache at the end.
    cache_dirty: bool,
    tool_calls: Vec<ToolCallOut>,
    /// Set when prefill completes; the step drains the prompt figures into the metrics
    /// once, at the same point in the request the fork flushes its queued prompt stats.
    prompt_stats_ready: bool,
    /// Speculative figures for this request, merged into the metrics on retirement.
    spec_draft_tokens: u64,
    spec_draft_accepted: u64,
    spec_verif_steps: u64,
    accepted_per_pos: Vec<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// The first step has not run: the prefix cache is not yet checked.
    Admitted,
    Prefill,
    /// Decoding; `tok` is the last emitted token, fed to the trunk next.
    Decode {
        tok: u32,
    },
    Finished,
    /// A step failed; the conversation only waits to be retired.
    Failed,
}

impl ModelSlot {
    /// Builds an engine of `capacity` uniform-context conversations (`>= 1`).
    #[cfg(test)]
    pub(super) fn new(
        engine: Box<dyn EngineHandle>,
        settings: SlotSettings,
        tokenizer: Arc<BpeTokenizer>,
        vocab_size: usize,
        stop_token_ids: Vec<u32>,
        capacity: usize,
    ) -> Result<Self, String> {
        Self::with_slot_contexts(
            engine,
            settings,
            tokenizer,
            vocab_size,
            stop_token_ids,
            &vec![settings.max_seq_len; capacity],
            None,
        )
    }

    /// Builds an engine whose conversations each enforce their own `slots_n_ctx[i]` ceiling
    /// (`16 <= slots_n_ctx[i] <= settings.max_seq_len`). Conversation 0 uses the state the
    /// engine was loaded with; the others are allocated here.
    pub(super) fn with_slot_contexts(
        mut engine: Box<dyn EngineHandle>,
        settings: SlotSettings,
        tokenizer: Arc<BpeTokenizer>,
        vocab_size: usize,
        stop_token_ids: Vec<u32>,
        slots_n_ctx: &[usize],
        elastic: Option<ElasticKvState>,
    ) -> Result<Self, String> {
        let capacity = slots_n_ctx.len();
        if capacity == 0 {
            return Err("an engine needs at least one conversation".to_owned());
        }
        for (idx, &slot_n_ctx) in slots_n_ctx.iter().enumerate() {
            if slot_n_ctx < 16 || slot_n_ctx > settings.max_seq_len {
                return Err(format!(
                    "slot {idx} context {slot_n_ctx} must be in 16..={}",
                    settings.max_seq_len
                ));
            }
        }
        engine.set_conversation_capacity(capacity)?;
        // The grammar's vocabulary view: every token's raw byte piece, with the stop
        // tokens as the end-of-generation set, so a completed grammar can only be closed
        // by a token the request would stop on.
        let pieces = super::grammar_vocab_pieces(&tokenizer, vocab_size)?;
        let eog_ids: Vec<u32> = stop_token_ids
            .iter()
            .copied()
            .filter(|id| (*id as usize) < vocab_size)
            .collect();
        let grammar_vocab = Arc::new(
            GrammarVocab::new(pieces, &eog_ids)
                .map_err(|err| format!("grammar vocabulary: {err}"))?,
        );
        let mut conversations = Vec::with_capacity(capacity);
        for &slot_n_ctx in slots_n_ctx {
            conversations.push(Conversation {
                n_ctx: slot_n_ctx,
                sampler: TokenSampler::new(vocab_size),
                committed_tokens: Vec::with_capacity(slot_n_ctx.min(4096)),
                committed_image_spans: Vec::new(),
                last_logits: vec![0.0_f32; vocab_size],
                last_h_col: 0,
                last_h_pos: 0,
                drafts: [0u32; MAX_DECODE_COLUMNS],
                verify_buf: [0u32; MAX_DECODE_COLUMNS],
                last_admitted: 0,
                task_priority: 0,
                last_priority: 0,
                task_seq: 0,
                prompt_turn: 0,
                decode_turn: 0,
                checkpoints: SeqCheckpointRing::new(settings.ctx_checkpoints),
                generation: None,
                ubatches: 0,
                #[cfg(test)]
                full_accepts: 0,
            });
        }
        Ok(Self {
            engine,
            settings,
            tokenizer,
            stop_token_ids,
            grammar_vocab,
            conversations,
            admissions: 0,
            prompt_turns: 0,
            decode_turns: 0,
            pending: MetricsState::default(),
            prompt_cache: PromptCache::new(settings.cache_ram),
            disk_cache: None,
            elastic,
            #[cfg(test)]
            decode_batch_widths: Vec::new(),
        })
    }

    /// Runs one elastic growth decision for slot `seq` through the shared policy,
    /// committing on the engine and recording the committed and active-reserved cells.
    /// `Ok(0)` when elastic KV is off.
    fn elastic_reserve(&mut self, seq: SeqId, need: usize) -> Result<usize, String> {
        let Some(state) = self.elastic.as_mut() else {
            return Ok(0);
        };
        let slot_n_ctx = self.conversations[seq].n_ctx;
        let n_ctxs: Vec<usize> = self.conversations.iter().map(|c| c.n_ctx).collect();
        let valve = self.engine.expert_memory_valve();
        let engine = &mut *self.engine;
        let check = GrowthCheck {
            policy: &state.policy,
            mem_probe: state.mem_probe.as_ref(),
            valve: valve.as_deref(),
            bytes_per_cell: state.bytes_per_cell,
            slot_n_ctx,
            cur_cells: state.committed_cells[seq],
            need,
            other_floor_deficit_bytes: state.other_floor_deficit_bytes(seq, &n_ctxs),
        };
        let plan = elastic_kv::check_and_commit(check, &mut |tgt| {
            engine.reserve_conversation_kv(seq, tgt)
        })?;
        state.committed_cells[seq] = plan.target_cells;
        state.active_reserved_cells[seq] =
            state.active_reserved_cells[seq].max(plan.need.min(slot_n_ctx));
        Ok(plan.target_cells)
    }

    /// Commits headroom for an outgrow move (`src -> dst`) directly onto `src`'s moving
    /// `SeqState` against `dst`'s larger context ceiling BEFORE parking `dst` or swapping
    /// conversations, so `swap_conversations(src, dst)` moves the freshly committed pages
    /// straight into `dst` and any refusal leaves both slots untouched.
    fn elastic_reserve_for_move(
        &mut self,
        src: SeqId,
        dst: SeqId,
        need: usize,
    ) -> Result<usize, String> {
        let Some(state) = self.elastic.as_mut() else {
            return Ok(0);
        };
        let dst_n_ctx = self.conversations[dst].n_ctx;
        let n_ctxs: Vec<usize> = self.conversations.iter().map(|c| c.n_ctx).collect();
        let valve = self.engine.expert_memory_valve();
        let engine = &mut *self.engine;
        let check = GrowthCheck {
            policy: &state.policy,
            mem_probe: state.mem_probe.as_ref(),
            valve: valve.as_deref(),
            bytes_per_cell: state.bytes_per_cell,
            slot_n_ctx: dst_n_ctx,
            cur_cells: state.committed_cells[src],
            need,
            other_floor_deficit_bytes: state.other_floor_deficit_for_move(src, dst, &n_ctxs),
        };
        let plan = elastic_kv::check_and_commit(check, &mut |tgt| {
            engine.reserve_conversation_kv(src, tgt)
        })?;
        state.committed_cells[src] = plan.target_cells;
        state.active_reserved_cells[src] =
            state.active_reserved_cells[src].max(plan.need.min(dst_n_ctx));
        Ok(plan.target_cells)
    }

    /// Retire-time shrink lifecycle: the active reservation clears, and when the
    /// conversation's committed cells exceed its resident need plus the hysteresis
    /// margin, the overcommit releases.
    fn elastic_retire_shrink(&mut self, seq: SeqId) {
        let Some(state) = self.elastic.as_mut() else {
            return;
        };
        state.active_reserved_cells[seq] = 0;
        let keep_need = self.conversations[seq].committed_tokens.len();
        let keep_tgt = elastic_kv::target_cells(
            keep_need,
            state.policy.margin,
            self.conversations[seq].n_ctx,
        );
        if state.committed_cells[seq] > keep_tgt.saturating_add(state.policy.shrink) {
            let engine = &mut *self.engine;
            if engine.shrink_conversation_kv(seq, keep_tgt).is_ok() {
                state.committed_cells[seq] = keep_tgt;
            }
        }
    }

    /// Yields slot `seq`'s memory after an elastic refusal in non-floor mode: resets the
    /// engine conversation, shrinks its committed cells to zero, and clears the
    /// conversation's resident tokens and checkpoints.
    fn elastic_yield_slot(&mut self, seq: SeqId) -> Result<(), String> {
        self.engine.bind_conversation(seq)?;
        self.engine.reset()?;
        self.engine.shrink_conversation_kv(seq, 0)?;
        // A refusal is rare enough to log: the operator sees the slot's remaining
        // committed KV footprint (resident speculative snapshots and scratch aside).
        if let Ok(committed) = self.engine.conversation_committed_kv_bytes(seq) {
            eprintln!("elastic: slot {seq} yielded with {committed} committed KV bytes");
        }
        if let Some(state) = &mut self.elastic {
            state.committed_cells[seq] = 0;
            state.active_reserved_cells[seq] = 0;
        }
        let conv = &mut self.conversations[seq];
        conv.committed_tokens.clear();
        conv.committed_image_spans.clear();
        conv.checkpoints.clear();
        conv.last_h_col = 0;
        conv.last_h_pos = 0;
        conv.last_priority = 0;
        Ok(())
    }

    /// Installs the prompt cache's disk tier (built by the caller from `--cache-disk*`).
    pub(super) fn set_disk_prompt_cache(&mut self, disk: PromptCacheDisk) {
        self.disk_cache = Some(disk);
    }

    /// Exact tokens resident in conversation `seq`'s state.
    #[cfg(test)]
    pub(super) fn committed_tokens(&self, seq: SeqId) -> Option<&[u32]> {
        self.conversations
            .get(seq)
            .map(|c| c.committed_tokens.as_slice())
    }

    /// Speculative batches whose every draft was accepted, over all conversations.
    #[cfg(test)]
    pub(super) fn full_accepts(&self) -> usize {
        self.conversations.iter().map(|c| c.full_accepts).sum()
    }

    /// Widths (`ColumnPlan::len()`) of batched trunk decode forwards executed so far.
    #[cfg(test)]
    pub(super) fn decode_batch_widths(&self) -> &[usize] {
        &self.decode_batch_widths
    }

    /// Committed KV bytes of conversation `seq` (test view over the engine handle).
    #[cfg(test)]
    pub(super) fn committed_kv_bytes_for_test(&self, seq: SeqId) -> Result<usize, String> {
        self.engine.conversation_committed_kv_bytes(seq)
    }

    /// Shrinks conversation `seq`'s committed KV to zero (test view of the elastic
    /// release path).
    #[cfg(test)]
    pub(super) fn shrink_conversation_kv_for_test(&mut self, seq: SeqId) -> Result<(), String> {
        if let Some(state) = &mut self.elastic {
            state.committed_cells[seq] = 0;
            state.active_reserved_cells[seq] = 0;
        }
        self.engine.shrink_conversation_kv(seq, 0)
    }

    /// Resets conversation `seq`'s bound engine state and prefills `junk` directly in tests
    /// (leaving the conversation's ring intact at a non-zero dirty trunk position) to exercise
    /// full cold-prefill reset and cleanup when a checkpoint restore encounters stale epochs.
    #[cfg(test)]
    pub(super) fn reset_and_dirty_bound_engine_for_test(
        &mut self,
        seq: SeqId,
        junk: &[u32],
    ) -> Result<(), String> {
        self.engine.bind_conversation(seq)?;
        self.engine.reset()?;
        if !junk.is_empty() {
            let _ = self.engine.forward_prefill_chunk(junk, false)?;
        }
        Ok(())
    }
}

impl SlotEngine for ModelSlot {
    fn capacity(&self) -> usize {
        self.conversations.len()
    }

    fn max_prefill_columns(&self) -> usize {
        self.engine.max_prefill_columns()
    }

    fn slot_infos(&self) -> Vec<SlotInfo<'_>> {
        self.conversations
            .iter()
            .enumerate()
            .map(|(id, conv)| {
                let (run, task_tokens) = match conv.generation.as_ref() {
                    None => (SlotRun::Idle, 0),
                    Some(g) => {
                        let run = match g.phase {
                            Phase::Admitted => SlotRun::PromptQueued,
                            Phase::Prefill => SlotRun::PromptRunning,
                            Phase::Decode { .. } | Phase::Finished | Phase::Failed => {
                                SlotRun::Generating
                            }
                        };
                        (run, g.prompt_tokens.len())
                    }
                };
                SlotInfo {
                    id,
                    run,
                    piece_pending: false,
                    t_last_used: conv.last_admitted,
                    prompt_tokens: &conv.committed_tokens,
                    image_spans: &conv.committed_image_spans,
                    latest_checkpoint_tokens: conv.checkpoints.newest_tokens(),
                    latest_checkpoint_image_spans: conv.checkpoints.newest_image_spans(),
                    checkpoint_lengths: conv.checkpoints.lengths(),
                    task_tokens,
                    task_priority: if run == SlotRun::Idle {
                        0
                    } else {
                        conv.task_priority
                    },
                    task_seq: if run == SlotRun::Idle {
                        0
                    } else {
                        conv.task_seq
                    },
                    prompt_turn: if run == SlotRun::Idle {
                        0
                    } else {
                        conv.prompt_turn
                    },
                    decode_turn: if run == SlotRun::Idle {
                        0
                    } else {
                        conv.decode_turn
                    },
                    last_priority: conv.last_priority,
                    epoch: conv.last_admitted,
                    n_ctx: conv.n_ctx,
                }
            })
            .collect()
    }

    fn admit_at(
        &mut self,
        seq: SeqId,
        request: GenerationRequest,
        priority: ClassPriority,
        task_seq: u64,
    ) -> Result<Admission, AdmitError> {
        let conv = self
            .conversations
            .get(seq)
            .ok_or(AdmitError::NoFreeConversation)?;
        if conv.generation.is_some() {
            return Err(AdmitError::NoFreeConversation);
        }
        if request.prompt_tokens.is_empty() || request.prompt_tokens.len() >= conv.n_ctx {
            return Err(AdmitError::PromptTooLarge {
                prompt_tokens: request.prompt_tokens.len(),
                slot_n_ctx: conv.n_ctx,
            });
        }
        // The elastic admission reservation runs BEFORE any admission state changes, so
        // a refusal leaves the slot's resident conversation, epochs, and published
        // signals completely untouched (floor mode) or cleanly yielded (non-floor mode).
        if let Some(policy) = self.elastic.as_ref().map(|state| state.policy) {
            let n_need = elastic_kv::admission_cells(
                request.prompt_tokens.len(),
                request.requested_max_tokens,
                &policy,
                conv.n_ctx,
            );
            let was_empty = conv.committed_tokens.is_empty();
            if let Err(msg) = self.elastic_reserve(seq, n_need) {
                if policy.floor_cells > 0 {
                    return Err(AdmitError::Unavailable(msg));
                }
                if let Err(clear_err) = self.elastic_yield_slot(seq) {
                    return Err(AdmitError::Unavailable(elastic_kv::refusal(format!(
                        "failed to clear slot {seq} after refusal: {clear_err}"
                    ))));
                }
                if !was_empty {
                    self.admissions += 1;
                    self.conversations[seq].last_admitted = self.admissions;
                }
                return Err(AdmitError::Unavailable(msg));
            }
        }
        self.admissions += 1;
        let conv = &mut self.conversations[seq];
        conv.last_admitted = self.admissions;
        conv.task_priority = priority;
        conv.last_priority = priority;
        conv.task_seq = task_seq;
        conv.prompt_turn = 0;
        conv.decode_turn = 0;
        let grammar = request
            .grammar
            .map(|grammar| match &request.grammar_trigger {
                Some(triggers) => GrammarSampler::new_lazy(
                    grammar,
                    Arc::clone(&self.grammar_vocab),
                    &[],
                    triggers,
                ),
                None => GrammarSampler::new(grammar, Arc::clone(&self.grammar_vocab)),
            });
        let reasoning_budget = request.reasoning_budget.map(|plan| {
            ReasoningBudgetSampler::new_with_state(
                Some(Arc::clone(&self.grammar_vocab)),
                plan.start_tokens,
                plan.end_tokens,
                plan.forced_tokens,
                plan.budget,
                plan.initial_state,
            )
        });
        conv.generation = Some(Box::new(Generation {
            history: Vec::with_capacity(request.prompt_tokens.len() + request.max_tokens.min(512)),
            prompt_tokens: request.prompt_tokens,
            image_spans: request.image_spans,
            image_embeddings: request.image_embeddings,
            max_tokens: request.max_tokens,
            requested_max_tokens: request.requested_max_tokens,
            sampling: request.sampling,
            splitter: request.splitter,
            grammar,
            reasoning_budget,
            logit_bias: request.logit_bias,
            phase: Phase::Admitted,
            cache_n: 0,
            prefilled_n: 0,
            t_prefill: None,
            prompt_ms: 0.0,
            t_decode: None,
            generated_tokens: 0,
            hit_stop_or_eos: false,
            client_cancelled: false,
            pending_utf8: Vec::new(),
            piece_buf: String::new(),
            cache_dirty: false,
            tool_calls: Vec::new(),
            prompt_stats_ready: false,
            spec_draft_tokens: 0,
            spec_draft_accepted: 0,
            spec_verif_steps: 0,
            accepted_per_pos: Vec::new(),
        }));
        Ok(Admission {
            seq,
            epoch: self.admissions,
        })
    }

    fn move_conversation(&mut self, src: SeqId, dst: SeqId) -> Result<Admission, String> {
        let len = self.conversations.len();
        if src >= len || dst >= len || src == dst {
            return Err(format!("invalid conversation move {src} -> {dst}"));
        }
        if self.conversations[src].generation.is_none() {
            return Err(format!("source conversation {src} has no request to move"));
        }
        if self.conversations[dst].generation.is_some() {
            return Err(format!("destination conversation {dst} is busy"));
        }
        if self.conversations[dst].n_ctx <= self.conversations[src].n_ctx {
            return Err(format!(
                "destination conversation {dst} ({}) is not larger than {src} ({})",
                self.conversations[dst].n_ctx, self.conversations[src].n_ctx
            ));
        }
        // Commit the moving conversation's headroom on `src`'s `SeqState` (against `dst`'s
        // larger `n_ctx`) BEFORE parking `dst` or swapping conversations, so a refusal
        // leaves both slots untouched and the committed pages travel into `dst` with the
        // pointer swap.
        if self.elastic.is_some() {
            let need = self.conversations[src]
                .committed_tokens
                .len()
                .saturating_add(1);
            self.elastic_reserve_for_move(src, dst, need)?;
        }
        self.park_conversation(dst)?;
        self.engine.swap_conversations(src, dst)?;
        if let Err(err) = self
            .engine
            .bind_conversation(src)
            .and_then(|()| self.engine.reset())
        {
            let _ = self.engine.swap_conversations(src, dst);
            return Err(err);
        }
        let src_n_ctx = self.conversations[src].n_ctx;
        let dst_n_ctx = self.conversations[dst].n_ctx;
        let src_epoch = self.conversations[src].last_admitted;
        self.conversations.swap(src, dst);
        if let Some(state) = &mut self.elastic {
            // The engine swapped the SeqState pointers, so the cell bookkeeping swaps
            // right alongside.
            state.committed_cells.swap(src, dst);
            state.active_reserved_cells.swap(src, dst);
        }
        self.conversations[src].n_ctx = src_n_ctx;
        self.conversations[dst].n_ctx = dst_n_ctx;
        self.conversations[src].last_admitted = src_epoch;

        if let Some(state) = &mut self.elastic {
            state.committed_cells[src] = 0;
            state.active_reserved_cells[src] = 0;
        }
        if let Err(err) = self.engine.shrink_conversation_kv(src, 0) {
            eprintln!("shrinking the vacated conversation skipped: {err}");
        }
        let vacated = &mut self.conversations[src];
        vacated.committed_tokens.clear();
        vacated.committed_image_spans.clear();
        // The engine state that lived here was reset for a fresh conversation; its
        // checkpoints describe the state that moved to `dst`.
        vacated.checkpoints.clear();
        vacated.last_h_col = 0;
        vacated.last_h_pos = 0;
        vacated.task_priority = 0;
        vacated.last_priority = 0;
        vacated.task_seq = 0;
        vacated.prompt_turn = 0;
        vacated.decode_turn = 0;

        self.admissions += 1;
        self.conversations[dst].last_admitted = self.admissions;
        Ok(Admission {
            seq: dst,
            epoch: self.admissions,
        })
    }

    fn resident_len(&self, seq: SeqId) -> usize {
        self.conversations
            .get(seq)
            .map_or(0, |c| c.committed_tokens.len())
    }

    fn step_prefill(
        &mut self,
        seq: SeqId,
        cancel: &AtomicBool,
        on_delta: &mut dyn FnMut(StreamDelta),
    ) -> Result<(StepStatus, PromptChunk), String> {
        let Some(phase) = self
            .conversations
            .get(seq)
            .and_then(|c| c.generation.as_ref())
            .map(|g| g.phase)
        else {
            return Err(format!("conversation {seq} has no request"));
        };
        if !matches!(phase, Phase::Admitted | Phase::Prefill) {
            return Err(format!("conversation {seq} is not in prefill"));
        }
        self.prompt_turns += 1;
        self.conversations[seq].prompt_turn = self.prompt_turns;

        let prev_ubatches = self.conversations[seq].ubatches;
        let prev_prefilled = self.conversations[seq]
            .generation
            .as_ref()
            .map_or(0, |generation| generation.prefilled_n);
        let step_started = Instant::now();
        let elastic_need = self.elastic.as_ref().and_then(|state| {
            let generation = self.conversations[seq].generation.as_ref()?;
            Some(elastic_kv::admission_cells(
                generation.prompt_tokens.len(),
                generation.requested_max_tokens,
                &state.policy,
                self.conversations[seq].n_ctx,
            ))
        });
        let res = (|| -> Result<_, String> {
            self.engine.bind_conversation(seq)?;
            // The elastic reservation for this prompt's cells (admission may have been
            // floor-capped) precedes any state restore or prefill advance.
            if let Some(need) = elastic_need
                && let Err(msg) = self.elastic_reserve(seq, need)
            {
                self.mark_conversation_failed(seq);
                return Err(msg);
            }
            let ctx = StepContext {
                settings: &self.settings,
                tokenizer: &self.tokenizer,
                stop_token_ids: &self.stop_token_ids,
                cancel,
            };
            if phase == Phase::Admitted {
                ctx.reuse_prefix(
                    &mut *self.engine,
                    &mut self.conversations[seq],
                    &mut self.prompt_cache,
                    self.disk_cache.as_ref(),
                )?;
            }
            ctx.prefill_chunk(&mut *self.engine, &mut self.conversations[seq], on_delta)
        })();
        self.collect_step_metrics(seq, prev_ubatches, prev_prefilled, step_started);
        match res {
            Ok(status) => {
                let chunk = match self.conversations[seq].generation.as_ref().map(|g| g.phase) {
                    Some(Phase::Prefill) => PromptChunk::Whole,
                    _ => PromptChunk::Last,
                };
                Ok((status, chunk))
            }
            Err(err) => {
                self.mark_conversation_failed(seq);
                Err(err)
            }
        }
    }

    fn step_decode_batch(
        &mut self,
        tasks: &[DecodeTask<'_>],
        on_delta: &mut dyn FnMut(SeqId, StreamDelta),
    ) -> Vec<(SeqId, Result<StepStatus, String>)> {
        if tasks.is_empty() {
            return Vec::new();
        }
        if tasks.len() > MAX_DECODE_COLUMNS {
            return tasks
                .iter()
                .map(|t| {
                    (
                        t.seq,
                        Err(format!(
                            "decode batch length {} exceeds maximum {MAX_DECODE_COLUMNS}",
                            tasks.len()
                        )),
                    )
                })
                .collect();
        }

        // Single-conversation decode runs lossless MTP / n-gram speculation whenever eligible.
        if tasks.len() == 1 {
            let task = &tasks[0];
            let can_speculate = self
                .conversations
                .get(task.seq)
                .and_then(|c| c.generation.as_ref())
                .is_some_and(|g| {
                    matches!(g.phase, Phase::Decode { .. })
                        && is_speculative_eligible(&self.settings, g)
                });
            if can_speculate {
                let res = self.step_single_speculative(task.seq, task.cancel, &mut |delta| {
                    on_delta(task.seq, delta);
                });
                return vec![(task.seq, res)];
            }
        }

        self.step_decode_columns(tasks, on_delta)
    }

    fn retire(&mut self, seq: SeqId) -> Result<GenerationOutcome, String> {
        let generation = {
            let conv = self
                .conversations
                .get_mut(seq)
                .ok_or_else(|| format!("no conversation {seq}"))?;
            conv.task_priority = 0;
            conv.task_seq = 0;
            conv.prompt_turn = 0;
            conv.decode_turn = 0;
            conv.generation
                .take()
                .ok_or_else(|| format!("conversation {seq} has no request"))?
        };
        // `metrics_on_prediction` runs from `slot.release`'s `callback_on_reset`
        // (server-context.cpp:885-895, :1797-1802) on every release, engine errors
        // included, whenever the request produced at least one token.
        if generation.generated_tokens > 0 {
            let predicted_us = (generation
                .t_decode
                .map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0)
                * 1000.0) as u64;
            self.pending.add_prediction(
                generation.generated_tokens as u64,
                predicted_us,
                generation.spec_draft_tokens,
                generation.spec_draft_accepted,
                generation.spec_verif_steps,
                &generation.accepted_per_pos,
            );
        }
        if generation.phase != Phase::Finished {
            if let Some(conv) = self.conversations.get_mut(seq) {
                conv.committed_tokens.clear();
                conv.committed_image_spans.clear();
                conv.checkpoints.clear();
                conv.last_priority = 0;
            }
            if self.elastic.is_some() {
                // Reset the abandoned `SeqState` before shrinking so `shrink_tokens` does
                // not clamp to an unfinished request's uncommitted `seq_len`.
                let _ = self
                    .engine
                    .bind_conversation(seq)
                    .and_then(|()| self.engine.reset());
            }
            self.elastic_retire_shrink(seq);
            return Err("request did not finish".to_owned());
        }
        self.elastic_retire_shrink(seq);
        Ok(generation.outcome())
    }

    fn request_phase(&self, seq: SeqId) -> Option<RequestPhase> {
        let generation = self.conversations.get(seq)?.generation.as_ref()?;
        Some(match generation.phase {
            Phase::Admitted | Phase::Prefill => RequestPhase::Prefill,
            Phase::Decode { .. } | Phase::Finished | Phase::Failed => RequestPhase::Decode,
        })
    }

    fn reusable_prefix(&mut self, seq: SeqId) -> Option<&[u32]> {
        let conv = self.conversations.get(seq)?;
        if conv.generation.is_some() {
            return None;
        }
        self.engine.bind_conversation(seq).ok()?;
        let conv = &self.conversations[seq];
        resident_state_is_reusable(&*self.engine, conv, self.settings.use_mtp)
            .then_some(conv.committed_tokens.as_slice())
    }

    fn take_metrics(&mut self) -> MetricsState {
        self.pending
            .set_expert_store(self.engine.expert_store_stats());
        std::mem::take(&mut self.pending)
    }

    fn shutdown_flush(&mut self) {
        if self.disk_cache.is_some() {
            // Park every idle non-empty conversation, oldest admission first, so the RAM
            // cache's order — and therefore the disk's sequence order — tracks conversation
            // age.
            let mut idle: Vec<(SeqId, u64)> = self
                .conversations
                .iter()
                .enumerate()
                .filter(|(_, conv)| conv.generation.is_none() && !conv.committed_tokens.is_empty())
                .map(|(id, conv)| (id, conv.last_admitted))
                .collect();
            idle.sort_by_key(|&(id, last_admitted)| (last_admitted, id));
            for (seq, _) in idle {
                let _ = self.park_conversation(seq);
            }
            if let Some(disk) = self.disk_cache.as_ref() {
                disk.drain();
                let count = self.prompt_cache.entry_count();
                if count > 0 {
                    let mut seqs = disk.reserve_seqs(count);
                    while let Some(entry) = self.prompt_cache.pop_newest() {
                        // Newest entries take the highest reserved sequences first, so the
                        // disk index stays oldest-first even near the allocation ceiling.
                        let Some(seq) = seqs.pop() else {
                            eprintln!("prompt cache disk: sequence space exhausted, entry dropped");
                            break;
                        };
                        let (tokens, image_spans, state_bytes, ring) = entry.into_parts();
                        let payload = match serialize_disk_payload(
                            &*self.engine,
                            &tokens,
                            &image_spans,
                            state_bytes,
                            &ring,
                        ) {
                            Ok(payload) => payload,
                            Err(err) => {
                                eprintln!("parking conversation state skipped: {err}");
                                continue;
                            }
                        };
                        let _written = disk.write_reserved_seq(&payload, seq);
                    }
                }
                disk.drain();
            }
        }
        // The bank's cache snapshot is written whether or not a disk prompt cache is on.
        if let Err(err) = self.engine.save_expert_store_snapshot("shutdown") {
            eprintln!("expert store: writing cache snapshot failed: {err}");
        }
    }
}

/// Restores a parked conversation's state and checkpoints into the slot, reusing the whole
/// entry when the prompt continues it (and the restored hidden column is present under MTP),
/// and the entry's best matching checkpoint otherwise. Any failure resets the slot for a
/// cold prefill.
/// A conversation a restore materialized: its committed tokens, its checkpoint ring, and
/// the engine position the state restore landed on.
struct RestoredConversation {
    tokens: Box<[u32]>,
    image_spans: Box<[ImageSpan]>,
    ring: SeqCheckpointRing<EngineCheckpoint>,
    restored_n: usize,
}

fn restore_parked_entry(
    engine: &mut dyn EngineHandle,
    conv: &mut Conversation,
    entry: PromptCacheEntry<EngineCheckpoint>,
    key: PromptKey<'_>,
    checkpoints_enabled: bool,
    ctx: &StepContext<'_>,
) -> Result<CacheRestoreOutcome, String> {
    let (entry_tokens, entry_spans, state_bytes, mut ring) = entry.into_parts();
    let restored = (|| -> Result<RestoredConversation, String> {
        let restored_n = engine.read_state(&mut std::io::Cursor::new(&state_bytes))?;
        if restored_n != entry_tokens.len() {
            return Err(format!(
                "parked state holds {restored_n} tokens, the entry recorded {}",
                entry_tokens.len()
            ));
        }
        ring.try_map_payloads(|payload| engine.rebind_checkpoint(payload))?;
        Ok(RestoredConversation {
            tokens: entry_tokens,
            image_spans: entry_spans,
            ring,
            restored_n,
        })
    })();
    let restored = match restored {
        Ok(restored) => restored,
        Err(err) => {
            eprintln!("parked conversation restore failed, falling back to cold prefill: {err}");
            engine.reset()?;
            conv.committed_tokens.clear();
            conv.committed_image_spans.clear();
            conv.checkpoints.clear();
            return Ok(CacheRestoreOutcome::BadEntry);
        }
    };
    apply_restored_conversation(
        engine,
        conv,
        restored,
        key.tokens,
        key.image_spans,
        checkpoints_enabled,
        ctx,
    )
    .map(CacheRestoreOutcome::Applied)
}

/// Result of attempting to restore a cached RAM or disk entry into a slot: either `Applied`
/// with the reused prefix count, or `BadEntry` after resetting the slot cleanly so the caller
/// can advance to the next matching candidate. Hard engine failures (such as a failed
/// `engine.reset()`) return `Err`.
enum CacheRestoreOutcome {
    Applied(usize),
    BadEntry,
}

/// Restores a claimed disk entry's state and checkpoints into the slot, streaming the state
/// from the open file into the engine with no full-state copy in RAM. The claimed file is
/// already unlinked, so any blob failure resets the slot and yields `BadEntry`.
fn restore_claimed_disk_entry(
    engine: &mut dyn EngineHandle,
    conv: &mut Conversation,
    claimed: &mut ClaimedEntry,
    key: PromptKey<'_>,
    checkpoints_enabled: bool,
    ctx: &StepContext<'_>,
) -> Result<CacheRestoreOutcome, String> {
    let entry_tokens: Box<[u32]> = claimed.tokens().to_vec().into_boxed_slice();
    let entry_spans: Box<[ImageSpan]> = claimed.image_spans().to_vec().into_boxed_slice();
    let ring_cap = if checkpoints_enabled {
        ctx.settings.ctx_checkpoints
    } else {
        0
    };
    let restored = (|| -> Result<RestoredConversation, String> {
        let restored_n =
            claimed.read_state(&mut |reader: &mut dyn std::io::Read| engine.read_state(reader))?;
        if restored_n != entry_tokens.len() {
            return Err(format!(
                "parked state holds {restored_n} tokens, the entry recorded {}",
                entry_tokens.len()
            ));
        }
        let mut ring = SeqCheckpointRing::new(ring_cap);
        let checkpoint_lengths: Vec<usize> = claimed.checkpoint_lengths().to_vec();
        for (idx, &k) in checkpoint_lengths.iter().enumerate() {
            let payload = claimed.read_checkpoint(idx, &mut |reader: &mut dyn std::io::Read| {
                engine.read_checkpoint(reader)
            })?;
            // Restored disk checkpoints predate the current admission (`last_admitted >= 1`),
            // so `task_id = 0` marks them as prior-turn checkpoints that a subsequent turn's
            // new captures can compact; serialized counts are already strictly ascending under
            // one shared `task_id`, so `min_step = 0` keeps every entry up to `ring_cap`.
            ring.insert(k, &entry_tokens[..k], &entry_spans, 0, 0, payload);
        }
        claimed.finish()?;
        Ok(RestoredConversation {
            tokens: entry_tokens,
            image_spans: entry_spans,
            ring,
            restored_n,
        })
    })();
    let restored = match restored {
        Ok(restored) => restored,
        Err(err) => {
            eprintln!("parked conversation restore failed, falling back to cold prefill: {err}");
            engine.reset()?;
            conv.committed_tokens.clear();
            conv.committed_image_spans.clear();
            conv.checkpoints.clear();
            return Ok(CacheRestoreOutcome::BadEntry);
        }
    };
    apply_restored_conversation(
        engine,
        conv,
        restored,
        key.tokens,
        key.image_spans,
        checkpoints_enabled,
        ctx,
    )
    .map(CacheRestoreOutcome::Applied)
}

/// Restores `first_choice` (from RAM or disk) and, whenever a candidate's bytes fail
/// validation (`BadEntry`, with the bad entry already removed and the slot reset), keeps
/// trying the next best matching RAM or disk candidate until one restores or none remain
/// (never claiming and discarding a healthy entry unused).
fn restore_two_tier_with_fallback(
    engine: &mut dyn EngineHandle,
    conv: &mut Conversation,
    first_choice: TwoTierChoice<EngineCheckpoint>,
    key: PromptKey<'_>,
    ctx: &StepContext<'_>,
    prompt_cache: &mut PromptCache<EngineCheckpoint>,
    disk: Option<&PromptCacheDisk>,
) -> Result<usize, String> {
    let checkpoints_enabled = ctx.settings.ctx_checkpoints > 0 && engine.supports_checkpoints();
    let max_checkpoints = if checkpoints_enabled {
        ctx.settings.ctx_checkpoints
    } else {
        0
    };
    let mut current = Some(first_choice);
    while let Some(choice) = current.take() {
        let outcome = match choice {
            TwoTierChoice::Ram(entry) => {
                restore_parked_entry(engine, conv, entry, key, checkpoints_enabled, ctx)?
            }
            TwoTierChoice::Disk(mut claimed) => restore_claimed_disk_entry(
                engine,
                conv,
                &mut claimed,
                key,
                checkpoints_enabled,
                ctx,
            )?,
        };
        match outcome {
            CacheRestoreOutcome::Applied(cache_n) => return Ok(cache_n),
            CacheRestoreOutcome::BadEntry => {
                current = claim_best_two_tier(
                    prompt_cache,
                    disk,
                    key,
                    conv.n_ctx,
                    max_checkpoints,
                    0,
                    -1.0,
                );
            }
        }
    }
    Ok(0)
}

/// Applies a restored conversation (its committed tokens, image spans, checkpoint ring, and the
/// engine state position the restore landed on) to the slot: reusing the whole entry when
/// the prompt continues it (and the restored hidden column is present under MTP), the
/// ring's best matching checkpoint otherwise, and a reset for a cold prefill when neither
/// matches.
fn apply_restored_conversation(
    engine: &mut dyn EngineHandle,
    conv: &mut Conversation,
    restored: RestoredConversation,
    prompt: &[u32],
    prompt_spans: &[ImageSpan],
    checkpoints_enabled: bool,
    ctx: &StepContext<'_>,
) -> Result<usize, String> {
    let RestoredConversation {
        tokens: entry_tokens,
        image_spans: entry_spans,
        ring,
        restored_n,
    } = restored;
    conv.committed_tokens.clear();
    conv.committed_tokens.extend_from_slice(&entry_tokens);
    conv.committed_image_spans.clear();
    conv.committed_image_spans.extend_from_slice(&entry_spans);
    conv.checkpoints = ring;
    conv.last_h_col = 0;
    conv.last_h_pos = u32::try_from(restored_n - 1).map_err(|_| "position overflow".to_owned())?;
    let n = conv.committed_tokens.len();
    if n < prompt.len()
        && prefix_matches_with_spans(
            &conv.committed_tokens,
            &conv.committed_image_spans,
            prompt,
            prompt_spans,
        )
        && (!ctx.settings.use_mtp || engine.has_last_hidden(0))
    {
        if checkpoints_enabled && conv.checkpoints.last_token_count() != Some(n) {
            match engine.capture_checkpoint(Some(conv.last_h_col)) {
                Ok(payload) => conv.checkpoints.insert(
                    n,
                    &conv.committed_tokens,
                    &conv.committed_image_spans,
                    conv.last_admitted,
                    ctx.settings.checkpoint_min_step,
                    payload,
                ),
                Err(err) => {
                    eprintln!("sequence checkpoint capture at {n} skipped: {err}");
                }
            }
        }
        return Ok(n);
    }
    if let Some(ckpt) = conv.checkpoints.best_for_prompt(prompt, prompt_spans) {
        let cache_n = ckpt.token_count();
        match engine.restore_checkpoint(ckpt.payload()) {
            Ok(()) => {
                let ckpt_tokens = ckpt.tokens().to_vec();
                let ckpt_spans = ckpt.image_spans().to_vec();
                conv.committed_tokens.clear();
                conv.committed_tokens.extend_from_slice(&ckpt_tokens);
                conv.committed_image_spans.clear();
                conv.committed_image_spans.extend_from_slice(&ckpt_spans);
                conv.last_h_col = 0;
                conv.last_h_pos =
                    u32::try_from(cache_n - 1).map_err(|_| "position overflow".to_owned())?;
                conv.checkpoints.truncate_to(cache_n);
                Ok(cache_n)
            }
            Err(err) => {
                eprintln!(
                    "parked checkpoint restore at {cache_n} failed, falling back to cold prefill: {err}"
                );
                engine.reset()?;
                conv.committed_tokens.clear();
                conv.committed_image_spans.clear();
                conv.checkpoints.clear();
                Ok(0)
            }
        }
    } else {
        engine.reset()?;
        conv.committed_tokens.clear();
        conv.committed_image_spans.clear();
        conv.checkpoints.clear();
        Ok(0)
    }
}

/// Validates that every checkpoint in `ring` captures a prefix of `tokens`, returning the
/// `(token_count, payload)` list in ring order.
fn validated_checkpoint_payloads<'a, T: Clone>(
    tokens: &[u32],
    ring: &'a SeqCheckpointRing<T>,
) -> Result<Vec<(usize, &'a T)>, String> {
    ring.iter_entries()
        .map(|(token_count, ckpt_tokens, payload)| {
            if token_count > tokens.len() || !tokens.starts_with(ckpt_tokens) {
                return Err(format!(
                    "checkpoint at {token_count} is not a prefix of the {}-token state",
                    tokens.len()
                ));
            }
            Ok((token_count, payload))
        })
        .collect()
}

/// Serializes a parked conversation into the disk tier's byte payload: its state stream
/// (already in memory) plus each checkpoint's compact stream through the engine.
fn serialize_disk_payload(
    engine: &dyn EngineHandle,
    tokens: &[u32],
    image_spans: &[ImageSpan],
    state_bytes: Box<[u8]>,
    ring: &SeqCheckpointRing<EngineCheckpoint>,
) -> Result<DiskSpillPayload, String> {
    let entries = validated_checkpoint_payloads(tokens, ring)?;
    let mut checkpoints = Vec::with_capacity(entries.len());
    for (token_count, payload) in entries {
        let mut bytes = Vec::new();
        engine.write_checkpoint(payload, &mut bytes)?;
        checkpoints.push(DiskCheckpointBlob {
            token_count,
            bytes: bytes.into_boxed_slice(),
        });
    }
    Ok(DiskSpillPayload {
        tokens: tokens.to_vec().into_boxed_slice(),
        image_spans: image_spans.to_vec().into_boxed_slice(),
        state_bytes,
        checkpoints: checkpoints.into_boxed_slice(),
    })
}

/// Parks a conversation into the two-tier cache: into the RAM cache when it fits there
/// (RAM evictions spill to the disk tier instead of dropping), else straight to the disk
/// tier — streamed direct from the live engine state when the state is large, serialized
/// into the writer queue otherwise.
fn park_into_caches(
    engine: &mut dyn EngineHandle,
    key: PromptKey<'_>,
    ring: &SeqCheckpointRing<EngineCheckpoint>,
    state_size: usize,
    last_h_col: usize,
    prompt_cache: &mut PromptCache<EngineCheckpoint>,
    disk: Option<&PromptCacheDisk>,
) {
    let entry_bytes = state_size
        .saturating_add(ring.allocated_bytes())
        .saturating_add(key.tokens.len().saturating_mul(4))
        .saturating_add(key.image_spans.len().saturating_mul(size_of::<ImageSpan>()));
    if prompt_cache.is_enabled() && prompt_cache.can_fit(entry_bytes) {
        if prompt_cache.has_prompt(key.tokens, key.image_spans) {
            return;
        }
        let mut buf = Vec::with_capacity(state_size);
        if let Err(err) = engine.write_state(Some(last_h_col), &mut buf) {
            eprintln!("parking conversation state skipped: {err}");
            return;
        }
        let entry = PromptCacheEntry::new(
            key.tokens,
            key.image_spans,
            buf.into_boxed_slice(),
            ring.clone(),
        );
        let saved = prompt_cache.save(entry, &mut |evicted| {
            spill_ram_entry(engine, evicted, disk);
        });
        if saved && let Some(tier) = disk {
            tier.erase_prefixes(key.tokens, key.image_spans);
        }
    } else if let Some(tier) = disk {
        if prompt_cache.has_prompt(key.tokens, key.image_spans)
            || tier.has_prompt(key.tokens, key.image_spans)
        {
            return;
        }
        let drain_before_alloc = !prompt_cache.is_enabled();
        if park_to_disk(
            engine,
            key,
            ring,
            state_size,
            last_h_col,
            tier,
            drain_before_alloc,
        ) {
            prompt_cache.erase_prefixes(key.tokens, key.image_spans);
        }
    }
}

/// Spills one entry evicted from the RAM cache to the disk tier, serializing its
/// checkpoints while the engine that can read them is at hand.
fn spill_ram_entry(
    engine: &mut dyn EngineHandle,
    evicted: PromptCacheEntry<EngineCheckpoint>,
    disk: Option<&PromptCacheDisk>,
) {
    let Some(tier) = disk else {
        return;
    };
    let (tokens, image_spans, state_bytes, ring) = evicted.into_parts();
    let payload = match serialize_disk_payload(engine, &tokens, &image_spans, state_bytes, &ring) {
        Ok(payload) => payload,
        Err(err) => {
            eprintln!("parking conversation state skipped: {err}");
            return;
        }
    };
    tier.spill(payload);
}

/// Parks straight to the disk tier: streaming the state direct from the engine when it is
/// large enough, serializing it into the writer queue otherwise (draining any in-flight
/// queued spill first when the RAM cache is disabled so at most one buffer is held in RAM
/// at a time). Returns `true` when the entry was published or queued.
fn park_to_disk(
    engine: &mut dyn EngineHandle,
    key: PromptKey<'_>,
    ring: &SeqCheckpointRing<EngineCheckpoint>,
    state_size: usize,
    last_h_col: usize,
    tier: &PromptCacheDisk,
    drain_before_alloc: bool,
) -> bool {
    let checkpoints: Vec<(usize, u64)> = match validated_checkpoint_payloads(key.tokens, ring)
        .and_then(|entries| {
            entries
                .into_iter()
                .map(|(token_count, payload)| {
                    engine
                        .checkpoint_serialized_bytes(payload)
                        .map(|size| (token_count, size as u64))
                })
                .collect::<Result<Vec<_>, String>>()
        }) {
        Ok(checkpoints) => checkpoints,
        Err(err) => {
            eprintln!("parking conversation state skipped: {err}");
            return false;
        }
    };
    if state_size as u64 >= tier.stream_min_bytes() {
        let lease =
            match tier.begin_stream(key.tokens, key.image_spans, state_size as u64, &checkpoints) {
                Ok(Some(lease)) => lease,
                Ok(None) => return false,
                Err(err) => {
                    eprintln!("parking conversation state skipped: {err}");
                    return false;
                }
            };
        stream_entry_into_lease(engine, ring, last_h_col, lease)
    } else {
        if drain_before_alloc {
            tier.drain();
        }
        let mut buf = Vec::with_capacity(state_size);
        if let Err(err) = engine.write_state(Some(last_h_col), &mut buf) {
            eprintln!("parking conversation state skipped: {err}");
            return false;
        }
        let payload = match serialize_disk_payload(
            engine,
            key.tokens,
            key.image_spans,
            buf.into_boxed_slice(),
            ring,
        ) {
            Ok(payload) => payload,
            Err(err) => {
                eprintln!("parking conversation state skipped: {err}");
                return false;
            }
        };
        tier.spill(payload);
        true
    }
}

/// Streams one conversation's live engine state and checkpoints into a disk write lease,
/// publishing it; any failure only logs, the staged file is removed and the entry dropped.
fn stream_entry_into_lease(
    engine: &mut dyn EngineHandle,
    ring: &SeqCheckpointRing<EngineCheckpoint>,
    last_h_col: usize,
    mut lease: StreamLease,
) -> bool {
    let streamed = (|| -> Result<(), String> {
        {
            let mut sink = lease.blob_sink();
            engine.write_state(Some(last_h_col), &mut sink)?;
        }
        lease.end_blob()?;
        for (_, _, payload) in ring.iter_entries() {
            {
                let mut sink = lease.blob_sink();
                engine.write_checkpoint(payload, &mut sink)?;
            }
            lease.end_blob()?;
        }
        Ok(())
    })();
    match streamed.and_then(|()| lease.finish()) {
        Ok(()) => true,
        Err(err) => {
            eprintln!("parking conversation state skipped: {err}");
            false
        }
    }
}

/// Whether the engine state bound for `conv` still matches its committed tokens, so a prompt
/// that starts with them can continue the state instead of resetting it: the one condition
/// [`StepContext::reuse_prefix`] and [`SlotEngine::reusable_prefix`] share.
fn resident_state_is_reusable(
    engine: &dyn EngineHandle,
    conv: &Conversation,
    use_mtp: bool,
) -> bool {
    let n = conv.committed_tokens.len();
    n > 0
        && n == engine.trunk_position()
        && (!use_mtp || engine.mtp_position() == Some(n - 1))
        && engine.has_last_hidden(conv.last_h_col)
}

impl ModelSlot {
    /// Parks conversation `seq`'s healthy resident conversation into the prompt cache's
    /// RAM tier (or its disk tier), capturing its turn-end checkpoint first so the parked
    /// entry restores exactly. A serialization failure only skips the parking: the
    /// caller's next step proceeds.
    fn park_conversation(&mut self, seq: SeqId) -> Result<(), String> {
        if !self.prompt_cache.is_enabled() && self.disk_cache.is_none() {
            return Ok(());
        }
        self.engine.bind_conversation(seq)?;
        let reusable = {
            let conv = &self.conversations[seq];
            resident_state_is_reusable(&*self.engine, conv, self.settings.use_mtp)
        };
        if !reusable || !self.engine.supports_checkpoints() {
            return Ok(());
        }
        let (n, last_h_col) = {
            let conv = &self.conversations[seq];
            (conv.committed_tokens.len(), conv.last_h_col)
        };
        let checkpoints_enabled = self.settings.ctx_checkpoints > 0;
        if checkpoints_enabled && self.conversations[seq].checkpoints.last_token_count() != Some(n)
        {
            match self.engine.capture_checkpoint(Some(last_h_col)) {
                Ok(payload) => {
                    let conv = &mut self.conversations[seq];
                    conv.checkpoints.insert(
                        n,
                        &conv.committed_tokens,
                        &conv.committed_image_spans,
                        conv.last_admitted,
                        self.settings.checkpoint_min_step,
                        payload,
                    );
                }
                Err(err) => {
                    eprintln!("sequence checkpoint capture at {n} skipped: {err}");
                }
            }
        }
        let size = match self.engine.state_serialized_bytes(Some(last_h_col)) {
            Ok(size) => size,
            Err(err) => {
                eprintln!("parking conversation state skipped: {err}");
                return Ok(());
            }
        };
        let ring = self.conversations[seq].checkpoints.clone();
        let tokens: Vec<u32> = self.conversations[seq].committed_tokens.clone();
        let image_spans: Vec<ImageSpan> = self.conversations[seq].committed_image_spans.clone();
        park_into_caches(
            &mut *self.engine,
            PromptKey::new(&tokens, &image_spans),
            &ring,
            size,
            last_h_col,
            &mut self.prompt_cache,
            self.disk_cache.as_ref(),
        );
        Ok(())
    }

    /// Invalidates a conversation's prefix cache and marks its active request failed so the next
    /// request cleanly resets runner and accelerator state.
    fn mark_conversation_failed(&mut self, seq: SeqId) {
        if let Some(conv) = self.conversations.get_mut(seq) {
            conv.committed_tokens.clear();
            conv.committed_image_spans.clear();
            conv.checkpoints.clear();
            conv.last_priority = 0;
            if let Some(generation) = conv.generation.as_mut() {
                generation.phase = Phase::Failed;
            }
        }
    }

    fn active_busy_and_max_seq(&self) -> (u64, u64) {
        let mut busy = 0u64;
        let mut seq_len_max = 0u64;
        for conv in &self.conversations {
            if let Some(generation) = conv.generation.as_ref() {
                busy += 1;
                seq_len_max = seq_len_max
                    .max((generation.prompt_tokens.len() + generation.generated_tokens) as u64);
            }
        }
        (busy, seq_len_max)
    }

    fn step_single_speculative(
        &mut self,
        seq: SeqId,
        cancel: &AtomicBool,
        on_delta: &mut dyn FnMut(StreamDelta),
    ) -> Result<StepStatus, String> {
        let Some(Phase::Decode { tok }) = self
            .conversations
            .get(seq)
            .and_then(|c| c.generation.as_ref())
            .map(|g| g.phase)
        else {
            return Err(format!("conversation {seq} is not in decode"));
        };
        self.decode_turns += 1;
        self.conversations[seq].decode_turn = self.decode_turns;
        let prev_ubatches = self.conversations[seq].ubatches;
        let prev_prefilled = self.conversations[seq]
            .generation
            .as_ref()
            .map_or(0, |generation| generation.prefilled_n);
        let step_started = Instant::now();
        let res = (|| -> Result<_, String> {
            self.engine.bind_conversation(seq)?;
            // The speculative step may advance up to `1 + draft_max` positions: commit
            // that headroom before drafting, refusing only this conversation.
            let spec_need = self.elastic.as_ref().map(|_| {
                let draft_max = self
                    .settings
                    .spec_draft_max
                    .unwrap_or(MAX_DECODE_COLUMNS - 1)
                    .min(MAX_DECODE_COLUMNS - 1);
                let trunk_pos = self.engine.trunk_position();
                (trunk_pos + 1 + draft_max).min(self.conversations[seq].n_ctx)
            });
            if let Some(need) = spec_need {
                let over_committed = self
                    .elastic
                    .as_ref()
                    .is_some_and(|state| need > state.committed_cells[seq]);
                if over_committed && let Err(msg) = self.elastic_reserve(seq, need) {
                    if let Err(clear_err) = self.elastic_yield_slot(seq) {
                        self.mark_conversation_failed(seq);
                        return Err(elastic_kv::refusal(format!(
                            "failed to clear slot {seq} after refusal: {clear_err}"
                        )));
                    }
                    self.mark_conversation_failed(seq);
                    return Err(msg);
                }
            }
            let ctx = StepContext {
                settings: &self.settings,
                tokenizer: &self.tokenizer,
                stop_token_ids: &self.stop_token_ids,
                cancel,
            };
            let next = ctx.decode_speculative(
                &mut *self.engine,
                &mut self.conversations[seq],
                tok,
                on_delta,
            )?;
            match next {
                Some(next_tok) => {
                    if let Some(generation) = self.conversations[seq].generation.as_mut() {
                        generation.phase = Phase::Decode { tok: next_tok };
                    }
                    Ok(StepStatus::Running)
                }
                None => ctx.finish(&mut self.conversations[seq], on_delta),
            }
        })();
        self.collect_step_metrics(seq, prev_ubatches, prev_prefilled, step_started);
        if res.is_err() {
            self.mark_conversation_failed(seq);
        }
        res
    }

    /// Executes one batched decode forward across `1..=MAX_DECODE_COLUMNS` conversations via
    /// [`ColumnPlan`] and [`EngineHandle::forward_decode_batch`].
    #[allow(clippy::too_many_lines)]
    fn step_decode_columns(
        &mut self,
        tasks: &[DecodeTask<'_>],
        on_delta: &mut dyn FnMut(SeqId, StreamDelta),
    ) -> Vec<(SeqId, Result<StepStatus, String>)> {
        let mut outcomes: Vec<(SeqId, Option<Result<StepStatus, String>>)> =
            tasks.iter().map(|t| (t.seq, None)).collect();
        let mut entries = [ColumnEntry::new(0, 0); MAX_DECODE_COLUMNS];
        let mut outcome_indices = [0usize; MAX_DECODE_COLUMNS];
        let mut start_positions = [0usize; MAX_DECODE_COLUMNS];
        let mut n_entries = 0usize;
        let use_mtp = self.settings.use_mtp;

        for (task_idx, task) in tasks.iter().enumerate() {
            let seq = task.seq;
            if tasks[..task_idx].iter().any(|prev| prev.seq == seq) {
                outcomes[task_idx].1 =
                    Some(Err(format!("duplicate conversation {seq} in decode batch")));
                continue;
            }
            let Some(phase) = self
                .conversations
                .get(seq)
                .and_then(|c| c.generation.as_ref())
                .map(|g| g.phase)
            else {
                outcomes[task_idx].1 = Some(Err(format!("conversation {seq} has no request")));
                continue;
            };
            let tok = match phase {
                Phase::Decode { tok } => tok,
                Phase::Finished => {
                    outcomes[task_idx].1 = Some(Ok(StepStatus::Finished));
                    continue;
                }
                Phase::Failed => {
                    outcomes[task_idx].1 =
                        Some(Err("the conversation failed and must be retired".to_owned()));
                    continue;
                }
                Phase::Admitted | Phase::Prefill => {
                    outcomes[task_idx].1 =
                        Some(Err(format!("conversation {seq} is still prefilling")));
                    continue;
                }
            };

            self.decode_turns += 1;
            self.conversations[seq].decode_turn = self.decode_turns;

            if task.cancel.load(Ordering::Acquire) {
                if let Some(generation) = self.conversations[seq].generation.as_mut() {
                    generation.client_cancelled = true;
                }
                let ctx = StepContext {
                    settings: &self.settings,
                    tokenizer: &self.tokenizer,
                    stop_token_ids: &self.stop_token_ids,
                    cancel: task.cancel,
                };
                let res = ctx.finish(&mut self.conversations[seq], &mut |delta| {
                    on_delta(seq, delta);
                });
                if res.is_err() {
                    self.mark_conversation_failed(seq);
                }
                outcomes[task_idx].1 = Some(res);
                continue;
            }

            if let Err(err) = self.engine.bind_conversation(seq) {
                self.mark_conversation_failed(seq);
                outcomes[task_idx].1 = Some(Err(err));
                continue;
            }
            let max_seq_len = self.conversations[seq].n_ctx;
            let commit_cap = max_seq_len.saturating_sub(1);
            let trunk_pos = self.engine.trunk_position();
            if trunk_pos >= commit_cap {
                let ctx = StepContext {
                    settings: &self.settings,
                    tokenizer: &self.tokenizer,
                    stop_token_ids: &self.stop_token_ids,
                    cancel: task.cancel,
                };
                let res = ctx.finish(&mut self.conversations[seq], &mut |delta| {
                    on_delta(seq, delta);
                });
                if res.is_err() {
                    self.mark_conversation_failed(seq);
                }
                outcomes[task_idx].1 = Some(res);
                continue;
            }

            if use_mtp && self.engine.mtp_position().unwrap_or(max_seq_len) < max_seq_len {
                let last_h_col = self.conversations[seq].last_h_col;
                let last_h_pos = self.conversations[seq].last_h_pos;
                if let Err(err) = self.engine.sync_mtp_kv(tok, last_h_col, last_h_pos) {
                    self.mark_conversation_failed(seq);
                    outcomes[task_idx].1 = Some(Err(err));
                    continue;
                }
            }

            // The elastic growth check for this step's next cell runs before the batch
            // advances: a refusal fails ONLY this conversation, and every other slot in
            // the same decode batch still runs its step.
            let over_committed = self
                .elastic
                .as_ref()
                .is_some_and(|state| trunk_pos + 1 > state.committed_cells[seq]);
            if over_committed {
                match self.elastic_reserve(seq, trunk_pos + 1) {
                    Ok(_) => {}
                    Err(msg) => {
                        if let Err(clear_err) = self.elastic_yield_slot(seq) {
                            self.mark_conversation_failed(seq);
                            outcomes[task_idx].1 = Some(Err(elastic_kv::refusal(format!(
                                "failed to clear slot {seq} after refusal: {clear_err}"
                            ))));
                            continue;
                        }
                        self.mark_conversation_failed(seq);
                        outcomes[task_idx].1 = Some(Err(msg));
                        continue;
                    }
                }
            }

            entries[n_entries] = ColumnEntry::new(seq, tok);
            outcome_indices[n_entries] = task_idx;
            start_positions[n_entries] = trunk_pos;
            n_entries += 1;
        }

        if n_entries == 0 {
            return outcomes
                .into_iter()
                .map(|(seq, res)| {
                    (
                        seq,
                        res.unwrap_or_else(|| Err("missing decode outcome".to_owned())),
                    )
                })
                .collect();
        }

        let plan = match ColumnPlan::new(&entries[..n_entries]) {
            Ok(plan) => plan,
            Err(err) => {
                let msg = err.to_string();
                for &idx in &outcome_indices[..n_entries] {
                    let seq = outcomes[idx].0;
                    self.mark_conversation_failed(seq);
                    outcomes[idx].1 = Some(Err(msg.clone()));
                }
                return outcomes
                    .into_iter()
                    .map(|(seq, res)| {
                        (
                            seq,
                            res.unwrap_or_else(|| Err("missing decode outcome".to_owned())),
                        )
                    })
                    .collect();
            }
        };

        let vocab_size = self.engine.vocab_size();
        #[cfg(test)]
        self.decode_batch_widths.push(plan.len());

        match self.engine.forward_decode_batch(&plan) {
            Ok(batch_logits) => {
                for (col, entry) in plan.entries().iter().enumerate() {
                    let src = &batch_logits[col * vocab_size..(col + 1) * vocab_size];
                    self.conversations[entry.seq_id()]
                        .last_logits
                        .copy_from_slice(src);
                }
            }
            Err(err) => {
                for &idx in &outcome_indices[..n_entries] {
                    let seq = outcomes[idx].0;
                    self.mark_conversation_failed(seq);
                    outcomes[idx].1 = Some(Err(err.clone()));
                }
                return outcomes
                    .into_iter()
                    .map(|(seq, res)| {
                        (
                            seq,
                            res.unwrap_or_else(|| Err("missing decode outcome".to_owned())),
                        )
                    })
                    .collect();
            }
        }

        for (col, entry) in plan.entries().iter().enumerate() {
            let seq = entry.seq_id();
            let next_tok = entry.token_id();
            let task_idx = outcome_indices[col];
            let trunk_pos = start_positions[col];
            let cancel = tasks[task_idx].cancel;
            let ctx = StepContext {
                settings: &self.settings,
                tokenizer: &self.tokenizer,
                stop_token_ids: &self.stop_token_ids,
                cancel,
            };
            let res = (|| -> Result<StepStatus, String> {
                let pos_u32 =
                    u32::try_from(trunk_pos).map_err(|_| "position overflow".to_owned())?;
                let conv = &mut self.conversations[seq];
                conv.ubatches += 1;
                conv.committed_tokens.push(next_tok);
                conv.last_h_col = 0;
                conv.last_h_pos = pos_u32;
                let generation = conv.generation.as_mut().ok_or("no request")?;
                let sampled = conv
                    .sampler
                    .sample_with_constraints(
                        &conv.last_logits,
                        &generation.history,
                        &generation.sampling,
                        &generation.logit_bias,
                        generation.reasoning_budget.as_mut(),
                        generation.grammar.as_mut(),
                    )
                    .map_err(|err| err.to_string())?;
                if ctx.emit(generation, sampled, &mut |delta| on_delta(seq, delta))? {
                    ctx.finish(conv, &mut |delta| on_delta(seq, delta))
                } else {
                    generation.phase = Phase::Decode { tok: sampled };
                    Ok(StepStatus::Running)
                }
            })();
            if res.is_err() {
                self.mark_conversation_failed(seq);
            }
            outcomes[task_idx].1 = Some(res);
        }

        let (busy, seq_len_max) = self.active_busy_and_max_seq();
        self.pending.record_ubatch(1, busy, seq_len_max);
        self.pending.request_prompt_flush(Instant::now());

        outcomes
            .into_iter()
            .map(|(seq, res)| {
                (
                    seq,
                    res.unwrap_or_else(|| Err("missing decode outcome".to_owned())),
                )
            })
            .collect()
    }

    /// Merges the accounting one step produced into the pending metrics:
    /// `metrics_post_decode` for the trunk forwards it ran (decode counters over all
    /// active conversations, as the fork counts every processing slot per ubatch), the
    /// step's prefilled tokens queued into the global prompt wall-time window
    /// (`metrics_queue_prompt`, backdated to the step's start), the cached count when
    /// prefill completed, and the flush that closes the window at this step's end when
    /// the step ran a trunk forward.
    fn collect_step_metrics(
        &mut self,
        seq: SeqId,
        prev_ubatches: u64,
        prev_prefilled: usize,
        step_started: Instant,
    ) {
        let ubatches = self.conversations[seq].ubatches;
        let delta = ubatches.saturating_sub(prev_ubatches);
        let (busy, seq_len_max) = self.active_busy_and_max_seq();
        if let Some(generation) = self.conversations[seq].generation.as_mut() {
            // The step's prefilled tokens join the wall-time window before the flush
            // below, so the window they open closes at this same step's end
            // (`metrics_queue_prompt`).
            let newly_prefilled = generation.prefilled_n.saturating_sub(prev_prefilled);
            if newly_prefilled > 0 {
                self.pending
                    .queue_prompt(newly_prefilled as u64, step_started);
            }
            if generation.prompt_stats_ready {
                generation.prompt_stats_ready = false;
                self.pending.record_prompt_cached(generation.cache_n as u64);
            }
        }
        if delta > 0 {
            self.pending.record_ubatch(delta, busy, seq_len_max);
            // The fork flushes the queued prompt wall time after every ubatch in which
            // any token asked for output (`has_output`, `metrics_flush_prompt`), and a
            // decoding request's sampled token asks in every one of its ubatches — so
            // another conversation's decode step must never land inside an open
            // prefill window, and the flush closes the window at the flush point
            // itself. fwe flushes at every step with a trunk forward whether or not a
            // token asked for output: an intermediate prefill chunk, where the fork's
            // ubatch has no output token and no flush, closes its own window per chunk
            // instead of one window spanning the whole prompt (the declared
            // flush-boundary delta); the queue above happens first, so the step's own
            // tokens are inside.
            self.pending.request_prompt_flush(Instant::now());
        }
    }
}

/// Whether `generation` can losslessly run single-conversation MTP / n-gram speculation.
fn is_speculative_eligible(settings: &SlotSettings, generation: &Generation) -> bool {
    let budget_horizon = generation
        .reasoning_budget
        .as_ref()
        .map_or(MAX_DECODE_COLUMNS, |rb| {
            rb.unconstrained_horizon(MAX_DECODE_COLUMNS)
        });
    (settings.use_mtp || settings.spec_ngram > 0)
        && generation.sampling.is_pure_greedy()
        && generation.logit_bias.is_empty()
        && generation
            .grammar
            .as_ref()
            .is_none_or(GrammarSampler::is_awaiting_trigger)
        && budget_horizon >= 2
}

/// Borrowed engine-wide inputs of one step.
struct StepContext<'a> {
    settings: &'a SlotSettings,
    tokenizer: &'a BpeTokenizer,
    stop_token_ids: &'a [u32],
    cancel: &'a AtomicBool,
}

impl StepContext<'_> {
    /// Reuses the conversation's resident state when its tokens are a strict prefix of the
    /// prompt (strictly checking trunk position, MTP position, and retained hidden column
    /// validity), upgrades to a better parked conversation from the RAM prompt cache or its
    /// disk tier when one beats what the slot holds, falls back to the conversation's newest
    /// checkpointed prefix otherwise, and resets when neither matches.
    ///
    /// The whole-resident reuse needs at least one prompt token left to evaluate (the fork's
    /// `[TAG_PROMPT_LOGITS]` rule), so a prompt equal to the resident tokens goes through the
    /// parked-entry and checkpoint lookups or a reset instead of reusing every token.
    ///
    /// The displaced resident conversation is parked (with a turn-end checkpoint) when the
    /// prompt does not continue it or a parked entry replaces it; taking the winning entry
    /// before parking frees its bytes first, so a one-entry cache can swap two conversations.
    /// A disk winner is claimed (out of the index and unlinked) before the parking, so its
    /// bytes stop counting and the writer can never evict the file being restored.
    fn reuse_prefix(
        &self,
        engine: &mut dyn EngineHandle,
        conv: &mut Conversation,
        prompt_cache: &mut PromptCache<EngineCheckpoint>,
        disk: Option<&PromptCacheDisk>,
    ) -> Result<(), String> {
        let reusable = resident_state_is_reusable(engine, conv, self.settings.use_mtp);
        if let Some(generation) = conv.generation.as_mut() {
            generation.t_prefill = Some(Instant::now());
        }
        let (prompt, prompt_spans): (Vec<u32>, Vec<ImageSpan>) = {
            let generation = conv.generation.as_ref().ok_or("no request")?;
            (
                generation.prompt_tokens.clone(),
                generation.image_spans.clone(),
            )
        };
        let prompt = &prompt;
        let prompt_spans = &prompt_spans;
        let checkpoints_enabled =
            self.settings.ctx_checkpoints > 0 && engine.supports_checkpoints();

        // What the resident state offers this prompt: its whole committed prefix, its best
        // matching checkpoint, or nothing (an empty or dirty slot offers less than nothing:
        // `-1.0` keeps the parked-entry tie-breaks deterministic).
        let (slot_reusable, slot_f_keep) = slot_prefix_score(
            reusable,
            &conv.committed_tokens,
            &conv.committed_image_spans,
            conv.checkpoints
                .best_for_prompt(prompt, prompt_spans)
                .map(SeqCheckpointEntry::token_count),
            prompt,
            prompt_spans,
        );

        let max_checkpoints = if checkpoints_enabled {
            self.settings.ctx_checkpoints
        } else {
            0
        };
        let prompt_key = PromptKey::new(prompt, prompt_spans);
        let choice = claim_best_two_tier(
            prompt_cache,
            disk,
            prompt_key,
            conv.n_ctx,
            max_checkpoints,
            slot_reusable,
            slot_f_keep,
        );
        let winner_matches_resident = choice.as_ref().is_some_and(|c| {
            prefix_matches_with_spans(
                &conv.committed_tokens,
                &conv.committed_image_spans,
                c.tokens(),
                c.image_spans(),
            )
        });

        if (prompt_cache.is_enabled() || disk.is_some())
            && engine.supports_checkpoints()
            && reusable
            && (slot_f_keep < 0.5 || choice.is_some())
            && !winner_matches_resident
        {
            let n = conv.committed_tokens.len();
            if checkpoints_enabled && conv.checkpoints.last_token_count() != Some(n) {
                match engine.capture_checkpoint(Some(conv.last_h_col)) {
                    Ok(payload) => conv.checkpoints.insert(
                        n,
                        &conv.committed_tokens,
                        &conv.committed_image_spans,
                        conv.last_admitted,
                        self.settings.checkpoint_min_step,
                        payload,
                    ),
                    Err(err) => {
                        eprintln!("sequence checkpoint capture at {n} skipped: {err}");
                    }
                }
            }
            match engine.state_serialized_bytes(Some(conv.last_h_col)) {
                Ok(size) => {
                    let ring = conv.checkpoints.clone();
                    let tokens: Vec<u32> = conv.committed_tokens.clone();
                    let image_spans: Vec<ImageSpan> = conv.committed_image_spans.clone();
                    park_into_caches(
                        engine,
                        PromptKey::new(&tokens, &image_spans),
                        &ring,
                        size,
                        conv.last_h_col,
                        prompt_cache,
                        disk,
                    );
                }
                Err(err) => {
                    eprintln!("parking conversation state skipped: {err}");
                }
            }
        }

        let cache_n = if let Some(choice) = choice {
            restore_two_tier_with_fallback(
                engine,
                conv,
                choice,
                prompt_key,
                self,
                prompt_cache,
                disk,
            )?
        } else if reusable
            && conv.committed_tokens.len() < prompt.len()
            && prefix_matches_with_spans(
                &conv.committed_tokens,
                &conv.committed_image_spans,
                prompt,
                prompt_spans,
            )
        {
            let n = conv.committed_tokens.len();
            conv.checkpoints.truncate_to(n);
            // Capture the exact end of the reused resident turn before the new turn's tokens
            // are appended, so a later divergent turn can restore here.
            if checkpoints_enabled && conv.checkpoints.last_token_count() != Some(n) {
                match engine.capture_checkpoint(Some(conv.last_h_col)) {
                    Ok(payload) => conv.checkpoints.insert(
                        n,
                        &conv.committed_tokens,
                        &conv.committed_image_spans,
                        conv.last_admitted,
                        self.settings.checkpoint_min_step,
                        payload,
                    ),
                    Err(err) => {
                        eprintln!("sequence checkpoint capture at {n} skipped: {err}");
                    }
                }
            }
            n
        } else if let Some(entry) = conv.checkpoints.best_for_prompt(prompt, prompt_spans) {
            let n = entry.token_count();
            match engine.restore_checkpoint(entry.payload()) {
                Ok(()) => {
                    let restored_tokens = entry.tokens().to_vec();
                    let restored_spans = entry.image_spans().to_vec();
                    conv.committed_tokens.clear();
                    conv.committed_tokens.extend_from_slice(&restored_tokens);
                    conv.committed_image_spans.clear();
                    conv.committed_image_spans
                        .extend_from_slice(&restored_spans);
                    conv.last_h_col = 0;
                    conv.last_h_pos =
                        u32::try_from(n - 1).map_err(|_| "position overflow".to_owned())?;
                    conv.checkpoints.truncate_to(n);
                    n
                }
                Err(err) => {
                    eprintln!(
                        "sequence checkpoint restore at {n} failed, falling back to cold prefill: {err}"
                    );
                    engine.reset()?;
                    conv.committed_tokens.clear();
                    conv.committed_image_spans.clear();
                    conv.checkpoints.clear();
                    0
                }
            }
        } else {
            engine.reset()?;
            conv.committed_tokens.clear();
            conv.committed_image_spans.clear();
            conv.checkpoints.clear();
            0
        };
        let generation = conv.generation.as_mut().ok_or("no request")?;
        if let Some((ref embeddings, hidden, image_token_id)) = generation.image_embeddings {
            let mut cursor = ImageEmbeddingCursor::new(embeddings, hidden, image_token_id)
                .map_err(|err| err.to_string())?;
            cursor
                .skip_cached_tokens(&generation.prompt_tokens[..cache_n])
                .map_err(|err| err.to_string())?;
        }
        generation.cache_n = cache_n;
        generation.phase = Phase::Prefill;
        Ok(())
    }

    /// Prefills the next chunk of the prompt; after the last chunk, samples and emits the first
    /// token.
    fn prefill_chunk(
        &self,
        engine: &mut dyn EngineHandle,
        conv: &mut Conversation,
        on_delta: &mut dyn FnMut(StreamDelta),
    ) -> Result<StepStatus, String> {
        let max_seq_len = conv.n_ctx;
        let use_mtp = self.settings.use_mtp;
        let generation = conv.generation.as_mut().ok_or("no request")?;
        if generation.prompt_tokens.len() >= max_seq_len {
            return Err(format!(
                "prompt token count {} exceeds slot context {max_seq_len}",
                generation.prompt_tokens.len()
            ));
        }
        let cache_n = generation.cache_n;
        let idx = generation.prefilled_n;
        let suffix_len = generation.prompt_tokens.len() - cache_n;
        if idx < suffix_len {
            if self.cancel.load(Ordering::Acquire) {
                return Err("request cancelled during prefill".to_owned());
            }
            let chunk_len = (suffix_len - idx).min(engine.max_prefill_columns().max(1));
            let chunk_start_pos = cache_n + idx;
            let chunk = &generation.prompt_tokens[chunk_start_pos..chunk_start_pos + chunk_len];
            let is_last_chunk = idx + chunk_len == suffix_len;

            // Sync the inter-chunk transition `(chunk[0], h_{chunk_start_pos - 1})` right before
            // the chunk runs so that every chunk boundary preserves
            // `mtp_position == trunk_position - 1`.
            if chunk_start_pos > 0
                && use_mtp
                && engine.mtp_position().unwrap_or(max_seq_len) < max_seq_len
            {
                engine.sync_mtp_kv(chunk[0], conv.last_h_col, conv.last_h_pos)?;
            }

            let maybe_logits = if let Some((ref embeddings, hidden, image_token_id)) =
                generation.image_embeddings
            {
                let mut cursor = ImageEmbeddingCursor::new(embeddings, hidden, image_token_id)
                    .map_err(|err| err.to_string())?;
                cursor
                    .skip_cached_tokens(&generation.prompt_tokens[..chunk_start_pos])
                    .map_err(|err| err.to_string())?;
                let logits =
                    engine.forward_prefill_chunk_with_images(chunk, &mut cursor, is_last_chunk)?;
                if is_last_chunk {
                    cursor.require_exhausted().map_err(|err| err.to_string())?;
                }
                logits
            } else {
                engine.forward_prefill_chunk(chunk, is_last_chunk)?
            };
            if is_last_chunk {
                generation.image_embeddings = None;
            }
            if let Some(last_logits) = maybe_logits {
                conv.last_logits.copy_from_slice(last_logits);
            }
            conv.ubatches += 1;
            let last_col = chunk_len - 1;
            conv.committed_tokens.extend_from_slice(chunk);
            conv.committed_image_spans =
                spans_before(&generation.image_spans, conv.committed_tokens.len()).into_vec();

            if use_mtp {
                for j in 0..last_col {
                    if engine.mtp_position().unwrap_or(max_seq_len) < max_seq_len {
                        let pos_u32 = u32::try_from(chunk_start_pos + j)
                            .map_err(|_| "prefill position overflow".to_owned())?;
                        engine.sync_mtp_kv(chunk[j + 1], j, pos_u32)?;
                    }
                }
            }
            conv.last_h_col = last_col;
            conv.last_h_pos = u32::try_from(chunk_start_pos + last_col)
                .map_err(|_| "prefill position overflow".to_owned())?;
            generation.prefilled_n += chunk_len;
            // Checkpoints ride the existing chunk boundaries (no extra ubatches): every
            // intermediate boundary that is far enough past the newest one, and always the
            // prompt's end right before decode begins.
            if self.settings.ctx_checkpoints > 0 && engine.supports_checkpoints() {
                let n = conv.committed_tokens.len();
                let capture = if is_last_chunk {
                    true
                } else {
                    conv.checkpoints
                        .should_capture_intermediate(n, self.settings.checkpoint_min_step)
                };
                if capture {
                    match engine.capture_checkpoint(Some(conv.last_h_col)) {
                        Ok(payload) => conv.checkpoints.insert(
                            n,
                            &conv.committed_tokens,
                            &conv.committed_image_spans,
                            conv.last_admitted,
                            self.settings.checkpoint_min_step,
                            payload,
                        ),
                        Err(err) => {
                            eprintln!("sequence checkpoint capture at {n} skipped: {err}");
                        }
                    }
                }
            }
            if !is_last_chunk {
                return Ok(StepStatus::Running);
            }
        }

        generation.prompt_ms = generation
            .t_prefill
            .map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
        generation.prompt_stats_ready = true;
        generation.t_decode = Some(Instant::now());
        conv.sampler.reseed(generation.sampling.seed);
        generation
            .history
            .extend_from_slice(&generation.prompt_tokens);
        let first_tok = conv
            .sampler
            .sample_with_constraints(
                &conv.last_logits,
                &generation.history,
                &generation.sampling,
                &generation.logit_bias,
                generation.reasoning_budget.as_mut(),
                generation.grammar.as_mut(),
            )
            .map_err(|err| err.to_string())?;
        if self.emit(generation, first_tok, on_delta)? {
            return self.finish(conv, on_delta);
        }
        generation.phase = Phase::Decode { tok: first_tok };
        Ok(StepStatus::Running)
    }

    /// One lossless speculative pass from `cur_tok`: draft with n-grams or the MTP head, verify
    /// the drafts in one trunk batch, and emit what was accepted. Returns the token to feed
    /// next, or `None` when the request is done.
    #[allow(clippy::too_many_lines)]
    fn decode_speculative(
        &self,
        engine: &mut dyn EngineHandle,
        conv: &mut Conversation,
        cur_tok: u32,
        on_delta: &mut dyn FnMut(StreamDelta),
    ) -> Result<Option<u32>, String> {
        let cfg = self.settings;
        let max_seq_len = conv.n_ctx;
        let commit_cap = max_seq_len.saturating_sub(1);
        let use_mtp = cfg.use_mtp;
        let spec_ngram = cfg.spec_ngram;
        let generation = conv.generation.as_mut().ok_or("no request")?;
        if self.cancel.load(Ordering::Acquire) {
            generation.client_cancelled = true;
            return Ok(None);
        }
        let trunk_pos = engine.trunk_position();
        if trunk_pos >= commit_cap {
            return Ok(None);
        }
        let rem = generation
            .max_tokens
            .saturating_sub(generation.generated_tokens);
        if rem == 0 {
            return Ok(None);
        }
        let mtp_pos = engine.mtp_position().unwrap_or(0);
        let commit_room = commit_cap - trunk_pos;
        let budget_horizon = generation
            .reasoning_budget
            .as_ref()
            .map_or(MAX_DECODE_COLUMNS, |rb| {
                rb.unconstrained_horizon(MAX_DECODE_COLUMNS)
            });
        if budget_horizon < 2 {
            return Err("decode_speculative requires an unconstrained horizon >= 2".to_owned());
        }
        let draft_budget_cap = budget_horizon - 1;
        let can_speculate = rem >= 2 && commit_room >= 2;

        let mut m = 0usize;
        if can_speculate && spec_ngram > 0 {
            let ng_cap = cfg
                .spec_draft_max
                .unwrap_or(MAX_DECODE_COLUMNS - 1)
                .min(rem - 1)
                .min(commit_room - 1)
                .min(draft_budget_cap)
                .min(MAX_DECODE_COLUMNS - 1);
            m = draft_ngram_from_history(
                &generation.history,
                spec_ngram,
                &mut conv.drafts[..ng_cap],
            );
            if m > 0 && use_mtp && mtp_pos < max_seq_len {
                engine.sync_mtp_kv(cur_tok, conv.last_h_col, conv.last_h_pos)?;
            }
        }

        if m == 0 && can_speculate && use_mtp && mtp_pos < max_seq_len {
            let mtp_cap = cfg
                .spec_draft_max
                .unwrap_or(1)
                .min(rem - 1)
                .min(commit_room - 1)
                .min(draft_budget_cap)
                .min(MAX_DECODE_COLUMNS - 1);
            let mtp_logits =
                engine.forward_mtp_from_trunk(cur_tok, conv.last_h_col, conv.last_h_pos)?;
            let mut prev_draft = argmax_token(mtp_logits).map_err(|err| err.to_string())?;
            conv.drafts[0] = prev_draft;
            m = 1;

            if mtp_cap >= 2 && !self.stop_token_ids.contains(&prev_draft) {
                let mtp_verified_pos = engine.mtp_position().unwrap_or(0);
                for (step, d_slot) in conv.drafts.iter_mut().enumerate().take(mtp_cap).skip(1) {
                    if engine.mtp_position().unwrap_or(max_seq_len) >= max_seq_len {
                        break;
                    }
                    let step_pos = conv
                        .last_h_pos
                        .checked_add(u32::try_from(step).map_err(|_| "step overflow".to_owned())?)
                        .ok_or("MTP draft position overflow")?;
                    let next_logits = engine.forward_mtp_from_hidden(prev_draft, step_pos)?;
                    let next_draft = argmax_token(next_logits).map_err(|err| err.to_string())?;
                    *d_slot = next_draft;
                    m += 1;
                    prev_draft = next_draft;
                    if self.stop_token_ids.contains(&prev_draft) {
                        break;
                    }
                }
                if m >= 2 {
                    engine.rollback_mtp_to(mtp_verified_pos)?;
                }
            }
        }

        if m > 0
            && let Some(grammar) = generation.grammar.as_ref()
            && let Some(trig_idx) =
                grammar.first_trigger_step(generation.reasoning_budget.as_ref(), &conv.drafts[..m])
        {
            // Never verify unconstrained drafts past the draft that fires the lazy
            // trigger: truncating at `trig_idx + 1` leaves the first post-trigger token
            // to be sampled from `conv.last_logits` under grammar masking.
            m = (trig_idx + 1).min(m);
        }

        if m == 0 {
            if use_mtp && mtp_pos < max_seq_len {
                engine.sync_mtp_kv(cur_tok, conv.last_h_col, conv.last_h_pos)?;
            }
            let logits = engine.forward_single_token(cur_tok)?;
            conv.ubatches += 1;
            conv.last_logits.copy_from_slice(logits);
            conv.committed_tokens.push(cur_tok);
            let v1 = conv
                .sampler
                .sample_with_constraints(
                    &conv.last_logits,
                    &generation.history,
                    &generation.sampling,
                    &generation.logit_bias,
                    generation.reasoning_budget.as_mut(),
                    generation.grammar.as_mut(),
                )
                .map_err(|err| err.to_string())?;
            conv.last_h_col = 0;
            conv.last_h_pos =
                u32::try_from(trunk_pos).map_err(|_| "position overflow".to_owned())?;
            if self.emit(generation, v1, on_delta)? {
                return Ok(None);
            }
            return Ok(Some(v1));
        }

        conv.verify_buf[0] = cur_tok;
        conv.verify_buf[1..=m].copy_from_slice(&conv.drafts[..m]);
        let pos_t0 = u32::try_from(trunk_pos).map_err(|_| "position overflow".to_owned())?;
        let (accepted, _raw_next_tok) =
            engine.run_verify_batch(&conv.verify_buf[..=m], Some(&mut conv.last_logits))?;
        conv.ubatches += 1;
        // Speculative accounting for this verification round (`server-context.cpp:5022`,
        // `:6153-6161`): the drafts proposed, how many the target accepted, one
        // verification step, and one accept per draft position below `accepted`.
        generation.spec_draft_tokens += m as u64;
        generation.spec_draft_accepted += accepted as u64;
        generation.spec_verif_steps += 1;
        let max_draft_positions = cfg.spec_draft_max.unwrap_or(MAX_DECODE_COLUMNS - 1);
        if generation.accepted_per_pos.len() < max_draft_positions {
            generation.accepted_per_pos.resize(max_draft_positions, 0);
        }
        for count in generation.accepted_per_pos.iter_mut().take(accepted) {
            *count += 1;
        }

        let advance_verified_draft =
            |generation: &mut Generation, dtok: u32| -> Result<(), String> {
                let apply_grammar = generation.grammar.is_some()
                    && !(generation
                        .grammar
                        .as_ref()
                        .is_some_and(GrammarSampler::is_lazy)
                        && generation
                            .reasoning_budget
                            .as_ref()
                            .is_some_and(ReasoningBudgetSampler::is_active));
                if let Some(rb) = generation.reasoning_budget.as_mut() {
                    rb.accept(dtok);
                }
                if apply_grammar && let Some(grammar) = generation.grammar.as_mut() {
                    grammar.accept(dtok).map_err(|err| err.to_string())?;
                }
                Ok(())
            };

        if accepted == m {
            #[cfg(test)]
            {
                conv.full_accepts += 1;
            }
            conv.committed_tokens
                .extend_from_slice(&conv.verify_buf[..=m]);
            let accepted_drafts = conv.drafts;
            for &dtok in accepted_drafts.iter().take(m) {
                advance_verified_draft(generation, dtok)?;
                if self.emit(generation, dtok, on_delta)? {
                    generation.cache_dirty = true;
                    return Ok(None);
                }
            }
            let (new_col, new_pos) = engine.commit_verify_outcome(
                &conv.verify_buf[..=m],
                m,
                pos_t0,
                use_mtp,
                max_seq_len,
            )?;
            conv.last_h_col = new_col;
            conv.last_h_pos = new_pos;
            let sampled_next = conv
                .sampler
                .sample_with_constraints(
                    &conv.last_logits,
                    &generation.history,
                    &generation.sampling,
                    &generation.logit_bias,
                    generation.reasoning_budget.as_mut(),
                    generation.grammar.as_mut(),
                )
                .map_err(|err| err.to_string())?;
            if self.emit(generation, sampled_next, on_delta)? {
                return Ok(None);
            }
            Ok(Some(sampled_next))
        } else if accepted == 0 {
            let (new_col, new_pos) = engine.commit_verify_outcome(
                &conv.verify_buf[..=m],
                0,
                pos_t0,
                use_mtp,
                max_seq_len,
            )?;
            conv.committed_tokens.push(cur_tok);
            conv.last_h_col = new_col;
            conv.last_h_pos = new_pos;
            let sampled_next = conv
                .sampler
                .sample_with_constraints(
                    &conv.last_logits,
                    &generation.history,
                    &generation.sampling,
                    &generation.logit_bias,
                    generation.reasoning_budget.as_mut(),
                    generation.grammar.as_mut(),
                )
                .map_err(|err| err.to_string())?;
            if self.emit(generation, sampled_next, on_delta)? {
                return Ok(None);
            }
            Ok(Some(sampled_next))
        } else {
            let accepted_drafts = conv.drafts;
            for &dtok in accepted_drafts.iter().take(accepted) {
                advance_verified_draft(generation, dtok)?;
                if self.emit(generation, dtok, on_delta)? {
                    generation.cache_dirty = true;
                    return Ok(None);
                }
            }
            let sampled_next = conv
                .sampler
                .sample_with_constraints(
                    &conv.last_logits,
                    &generation.history,
                    &generation.sampling,
                    &generation.logit_bias,
                    generation.reasoning_budget.as_mut(),
                    generation.grammar.as_mut(),
                )
                .map_err(|err| err.to_string())?;
            if self.emit(generation, sampled_next, on_delta)? {
                generation.cache_dirty = true;
                return Ok(None);
            }
            let (new_col, new_pos) = engine.commit_verify_outcome(
                &conv.verify_buf[..=m],
                accepted,
                pos_t0,
                use_mtp,
                max_seq_len,
            )?;
            conv.committed_tokens
                .extend_from_slice(&conv.verify_buf[..=accepted]);
            conv.last_h_col = new_col;
            conv.last_h_pos = new_pos;
            Ok(Some(sampled_next))
        }
    }

    /// Emits one sampled token as text. Returns `true` when the request is done (stop token,
    /// stop string, client gone, cancelled, or `max_tokens` reached).
    fn emit(
        &self,
        generation: &mut Generation,
        tok: u32,
        on_delta: &mut dyn FnMut(StreamDelta),
    ) -> Result<bool, String> {
        if self.cancel.load(Ordering::Acquire) {
            generation.client_cancelled = true;
            return Ok(true);
        }
        if self.stop_token_ids.contains(&tok) {
            generation.hit_stop_or_eos = true;
            return Ok(true);
        }
        generation.generated_tokens += 1;
        generation.history.push(tok);
        let raw = self
            .tokenizer
            .decode_token_bytes(tok, false)
            .map_err(|err| err.to_string())?;
        if !raw.is_empty() {
            generation.pending_utf8.extend_from_slice(&raw);
            generation.piece_buf.clear();
            flush_utf8_to_string(
                &mut generation.pending_utf8,
                &mut generation.piece_buf,
                false,
            );
            if !generation.piece_buf.is_empty() {
                let d = generation.splitter.push_text(generation.piece_buf.as_str());
                if !d.reasoning.is_empty() || !d.content.is_empty() {
                    on_delta(StreamDelta {
                        reasoning: d.reasoning,
                        content: d.content,
                        timings: generation.timings(),
                    });
                }
                if d.hit_stop {
                    generation.hit_stop_or_eos = true;
                    return Ok(true);
                }
            }
        }
        Ok(generation.generated_tokens >= generation.max_tokens)
    }

    /// Flushes trailing text, collects tool calls and marks the request finished.
    fn finish(
        &self,
        conv: &mut Conversation,
        on_delta: &mut dyn FnMut(StreamDelta),
    ) -> Result<StepStatus, String> {
        let generation = conv.generation.as_mut().ok_or("no request")?;
        // Flush any incomplete trailing UTF-8 sequence on normal completion or EOS (skipping
        // only when the client explicitly disconnected/cancelled).
        if !generation.client_cancelled && !generation.pending_utf8.is_empty() {
            generation.piece_buf.clear();
            flush_utf8_to_string(
                &mut generation.pending_utf8,
                &mut generation.piece_buf,
                true,
            );
            if !generation.piece_buf.is_empty() {
                let d = generation.splitter.push_text(generation.piece_buf.as_str());
                if !d.reasoning.is_empty() || !d.content.is_empty() {
                    on_delta(StreamDelta {
                        reasoning: d.reasoning,
                        content: d.content,
                        timings: generation.timings(),
                    });
                }
                if d.hit_stop {
                    generation.hit_stop_or_eos = true;
                }
            }
        }

        if !generation.client_cancelled {
            let (tail, calls) = generation.splitter.finish();
            if !tail.reasoning.is_empty() || !tail.content.is_empty() {
                on_delta(StreamDelta {
                    reasoning: tail.reasoning,
                    content: tail.content,
                    timings: generation.timings(),
                });
            }
            if tail.hit_stop {
                generation.hit_stop_or_eos = true;
            }
            generation.tool_calls = calls;
        }

        if generation.cache_dirty {
            conv.committed_tokens.clear();
            conv.last_priority = 0;
        }
        generation.phase = Phase::Finished;
        Ok(StepStatus::Finished)
    }
}

impl Generation {
    /// The request's timings so far: prompt figures once prefill is done, decode figures from
    /// the first decoded token to now.
    fn timings(&self) -> TimingsOut {
        let predicted_ms = self
            .t_decode
            .map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
        let prompt_per_second = if self.prompt_ms > 0.0 {
            (self.prefilled_n as f64) / (self.prompt_ms / 1000.0)
        } else {
            0.0
        };
        let predicted_per_second = if predicted_ms > 0.0 {
            (self.generated_tokens as f64) / (predicted_ms / 1000.0)
        } else {
            0.0
        };
        TimingsOut {
            cache_n: self.cache_n,
            prompt_n: self.prefilled_n,
            prompt_ms: self.prompt_ms,
            prompt_per_second,
            predicted_n: self.generated_tokens,
            predicted_ms,
            predicted_per_second,
        }
    }

    fn outcome(self) -> GenerationOutcome {
        let timings = self.timings();
        let matched_stop = self.splitter.matched_stop().map(ToOwned::to_owned);
        GenerationOutcome {
            generated_tokens: self.generated_tokens,
            hit_stop_or_eos: self.hit_stop_or_eos,
            matched_stop,
            tool_calls: self.tool_calls,
            timings,
        }
    }
}

#[cfg(test)]
impl ModelSlot {
    /// Corrupts one parked entry's serialized state, exercising the cold fallback a damaged
    /// RAM cache must take (`tests.rs` drives the full request through the slot).
    pub(super) fn corrupt_parked_state_for_test(&mut self, idx: usize) {
        self.prompt_cache.corrupt_state_bytes(idx);
    }

    /// Number of conversations currently parked in the RAM prompt cache.
    pub(super) fn parked_entry_count_for_test(&self) -> usize {
        self.prompt_cache.len()
    }

    /// Accounted heap bytes of parked entry `idx`.
    pub(super) fn parked_entry_bytes_for_test(&self, idx: usize) -> Option<usize> {
        self.prompt_cache.entry_bytes(idx)
    }

    /// Replaces parked entry `idx`'s serialized state bytes in tests.
    pub(super) fn replace_parked_state_for_test(&mut self, idx: usize, state_bytes: Box<[u8]>) {
        self.prompt_cache.replace_state_bytes(idx, state_bytes);
    }

    /// Waits until the disk tier's background writer has indexed every queued spill.
    #[cfg(test)]
    pub(super) fn drain_disk_prompt_cache_for_test(&mut self) {
        if let Some(tier) = self.disk_cache.as_ref() {
            tier.drain();
        }
    }

    /// The disk tier's indexed entry count (test view).
    #[cfg(test)]
    pub(super) fn disk_entry_count_for_test(&self) -> usize {
        self.disk_cache.as_ref().map_or(0, |tier| tier.len())
    }

    /// The disk tier's total indexed bytes (test view).
    #[cfg(test)]
    pub(super) fn disk_total_bytes_for_test(&self) -> u64 {
        self.disk_cache
            .as_ref()
            .map_or(0, |tier| tier.total_bytes())
    }

    /// The disk tier's next unreserved sequence number (test view).
    #[cfg(test)]
    pub(super) fn disk_seq_next_for_test(&self) -> u64 {
        self.disk_cache.as_ref().map_or(0, |tier| tier.seq_next())
    }

    /// Exact serialized state byte count for resident conversation `seq` (test view).
    #[cfg(test)]
    pub(super) fn resident_state_bytes_for_test(&mut self, seq: SeqId) -> Result<u64, String> {
        self.engine.bind_conversation(seq)?;
        let last_h_col = self
            .conversations
            .get(seq)
            .ok_or_else(|| format!("no conversation {seq}"))?
            .last_h_col;
        self.engine
            .state_serialized_bytes(Some(last_h_col))
            .map(|n| n as u64)
    }
}
