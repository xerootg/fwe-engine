//! A deterministic [`SlotEngine`] for exercising the HTTP layer without a model.
//!
//! It replays a fixed script of text pieces, one piece per generated token, through the
//! request's [`StreamContentSplitter`](crate::chat::StreamContentSplitter), so streaming, stop
//! strings and tool-call parsing behave exactly as they do behind a real model. Its metrics
//! report one ubatch per isolated [`SlotEngine::step_prefill`] or
//! [`SlotEngine::step_decode_batch`] round, so the worker's drain-and-merge
//! accounting is observable from `/metrics`, and its configured prefill steps queue the
//! request's processed prompt tokens into the global wall-time window the way the real
//! engine's prefill chunks do. It keeps each
//! conversation's resident tokens the way the model-backed engine does — the prompt, then every
//! generated token that was fed back, which is every emitted token but the last unless the
//! request ended on its stop token — and reuses them only whole, logging how many prompt
//! tokens each request reused.

use std::io::Write as _;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use fwe_formats::tokenizer::BpeTokenizer;
use fwe_runtime::grammar::Grammar;
use fwe_runtime::reasoning_budget::ReasoningBudgetState;
use fwe_runtime::sampling::SamplingParams;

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
use super::slot::{
    Admission, AdmitError, DecodeTask, GenerationOutcome, GenerationRequest, RequestPhase, SeqId,
    SlotEngine, StepStatus, StreamDelta, TimingsOut,
};
use super::vision::{ImageSpan, PromptKey, prefix_matches_with_spans, spans_before};
use crate::chat::ToolCallOut;

/// The tokenizer every fake-engine test serves with: byte-level, with the ChatML controls.
pub(super) fn test_tokenizer() -> Result<BpeTokenizer, Box<dyn std::error::Error>> {
    Ok(BpeTokenizer::byte_level(
        &["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
        Some("<|im_end|>"),
    )?)
}

/// One isolated engine round executed by [`FakeEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum FakeRound {
    Prefill(SeqId),
    Decode(Vec<SeqId>),
}

/// What a [`FakeEngine`] observed, shared with the test that owns it.
#[derive(Debug, Default)]
pub(super) struct FakeLog {
    prompts: Mutex<Vec<Vec<u32>>>,
    reused: Mutex<Vec<usize>>,
    /// Whether each admitted request carried a compiled grammar, in admission order.
    grammars: Mutex<Vec<bool>>,
    /// The compiled grammar attached to each admitted request, in admission order.
    compiled_grammars: Mutex<Vec<Option<Arc<Grammar>>>>,
    /// Whether each admitted request's grammar was built lazy, in admission order.
    grammar_triggers: Mutex<Vec<bool>>,
    /// Logit-bias entry count per admitted request, in admission order.
    logit_biases: Mutex<Vec<usize>>,
    /// Each admitted request's reasoning budget (`None` when absent), in admission order.
    budgets: Mutex<Vec<Option<i32>>>,
    /// Each admitted request's initial reasoning-budget state, in admission order.
    budget_states: Mutex<Vec<Option<ReasoningBudgetState>>>,
    /// Each admitted request's forced reasoning-budget tokens, in admission order.
    budget_forced_tokens: Mutex<Vec<Option<Vec<u32>>>>,
    /// Each admitted request's `max_tokens` limit, in admission order.
    max_tokens: Mutex<Vec<usize>>,
    /// Each admitted request's sampling parameters, in admission order.
    samplings: Mutex<Vec<SamplingParams>>,
    /// The conversation each admission took, in admission order.
    slots: Mutex<Vec<SeqId>>,
    /// Client priority recorded on each admission, in admission order.
    priorities: Mutex<Vec<ClassPriority>>,
    /// Outgrow slot moves `(src, dst)`, in move order.
    moves: Mutex<Vec<(SeqId, SeqId)>>,
    /// Isolated rounds (`Prefill(slot)` or `Decode(slots)`), in execution order.
    rounds: Mutex<Vec<FakeRound>>,
    residents: Mutex<Vec<Vec<u32>>>,
    emitted: AtomicUsize,
    stopped_by_client: AtomicBool,
    admitted: AtomicUsize,
    peak_admitted: AtomicUsize,
    drop_cache_on_finish: AtomicBool,
    panic_on_step: AtomicBool,
}

impl FakeLog {
    /// Prompt token ids of every request the engine ran, in order.
    pub(super) fn prompts(&self) -> Vec<Vec<u32>> {
        // A poisoned mutex still carries the recorded prompts; nothing here panics.
        self.prompts
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Whether each admitted request carried a compiled grammar, in admission order.
    pub(super) fn grammars(&self) -> Vec<bool> {
        self.grammars
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Whether each admitted request's grammar was built lazy, in admission order.
    pub(super) fn grammar_triggers(&self) -> Vec<bool> {
        self.grammar_triggers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Logit-bias entry count per admitted request, in admission order.
    pub(super) fn logit_biases(&self) -> Vec<usize> {
        self.logit_biases
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Each admitted request's reasoning budget (`None` when absent), in admission order.
    pub(super) fn budgets(&self) -> Vec<Option<i32>> {
        self.budgets
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// The compiled grammar attached to each admitted request, in admission order.
    pub(super) fn compiled_grammars(&self) -> Vec<Option<Arc<Grammar>>> {
        self.compiled_grammars
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Each admitted request's initial reasoning-budget state, in admission order.
    pub(super) fn budget_states(&self) -> Vec<Option<ReasoningBudgetState>> {
        self.budget_states
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Each admitted request's forced reasoning-budget tokens, in admission order.
    pub(super) fn budget_forced_tokens(&self) -> Vec<Option<Vec<u32>>> {
        self.budget_forced_tokens
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Each admitted request's `max_tokens` limit, in admission order.
    pub(super) fn max_tokens(&self) -> Vec<usize> {
        self.max_tokens
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Each admitted request's sampling parameters, in admission order.
    pub(super) fn samplings(&self) -> Vec<SamplingParams> {
        self.samplings
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Prompt tokens each request reused from its conversation's resident cache, in
    /// admission order.
    pub(super) fn reused(&self) -> Vec<usize> {
        self.reused
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// The conversation each admission took, in admission order.
    pub(super) fn slots(&self) -> Vec<SeqId> {
        self.slots
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Client priority recorded on each admission, in admission order.
    pub(super) fn priorities(&self) -> Vec<ClassPriority> {
        self.priorities
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Outgrow slot moves `(src, dst)`, in move order.
    pub(super) fn moves(&self) -> Vec<(SeqId, SeqId)> {
        self.moves
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Isolated engine rounds (`Prefill(slot)` or `Decode(slots)`), in execution order.
    pub(super) fn rounds(&self) -> Vec<FakeRound> {
        self.rounds
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// The resident sequence each finishing request left behind, in finish order.
    pub(super) fn residents(&self) -> Vec<Vec<u32>> {
        self.residents
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Script pieces handed to the splitter across all requests.
    pub(super) fn emitted(&self) -> usize {
        self.emitted.load(Ordering::Acquire)
    }

    /// Most requests the engine held admitted at once.
    pub(super) fn peak_admitted(&self) -> usize {
        self.peak_admitted.load(Ordering::Acquire)
    }

    /// Whether a request ended because the client went away or the job was cancelled.
    pub(super) fn stopped_by_client(&self) -> bool {
        self.stopped_by_client.load(Ordering::Acquire)
    }

    /// Makes every conversation drop its resident tokens when its request finishes, the
    /// way the real engine drops a cache the request marked dirty.
    pub(super) fn drop_cache_on_finish(&self, drop: bool) {
        self.drop_cache_on_finish.store(drop, Ordering::Relaxed);
    }

    /// Makes the next step panic, the way a worker thread dies on an engine bug.
    pub(super) fn panic_on_step(&self, panic: bool) {
        self.panic_on_step.store(panic, Ordering::Relaxed);
    }
}

pub(super) struct FakeEngine {
    script: Vec<&'static str>,
    step: Duration,
    tokenizer: BpeTokenizer,
    log: Arc<FakeLog>,
    conversations: Vec<FakeConversation>,
    /// Admission counter for least-recently-used tie-breaking, as the real engine does.
    admissions: u64,
    /// Prompt-piece turn counter (`SlotInfo::prompt_turn`).
    prompt_turns: u64,
    /// Decode-round turn counter (`SlotInfo::decode_turn`).
    decode_turns: u64,
    /// Wall-clock throughput every conversation reports; zero means no wall-clock
    /// figures at all.
    timings_per_second: f64,
    /// Prefill steps every admitted request runs before its first piece, each waiting
    /// `prefill_delay`; zero means the prompt processes at admission.
    prefill_steps: usize,
    /// Wall time one prefill step waits.
    prefill_delay: Duration,
    /// Optional delay inside `take_metrics` so tests can widen the window between event
    /// delivery and metric draining and catch flush-before-drain regressions deterministically.
    take_metrics_delay: Duration,
    /// Minimum token spacing between a conversation's sequence checkpoints.
    checkpoint_min_step: usize,
    /// RAM prompt cache parking conversations displaced from slots.
    prompt_cache: PromptCache<usize>,
    /// The prompt cache's disk tier (`None` until a test installs it).
    disk_cache: Option<PromptCacheDisk>,
    /// Metrics accumulated since the worker last drained, prompt window included.
    pending: MetricsState,
    /// Elastic KV scheduling state (`None` by default; a test installs it to drive the
    /// shared admission and growth policy).
    elastic: Option<ElasticKvState>,
    /// The expert bank's memory valve (`None` by default; a test installs one to drive the
    /// shared growth decisions the way a loaded GLM-5.3-Flash bank would).
    expert_valve: Option<Arc<dyn crate::engine::ElasticMemoryValve>>,
}

/// One conversation: its context limit, resident tokens, and the request in flight, if any.
struct FakeConversation {
    n_ctx: usize,
    committed: Vec<u32>,
    committed_spans: Vec<ImageSpan>,
    checkpoints: SeqCheckpointRing<usize>,
    last_admitted: u64,
    task_priority: ClassPriority,
    last_priority: ClassPriority,
    task_seq: u64,
    prompt_turn: u64,
    decode_turn: u64,
    request: Option<FakeRequest>,
}

impl FakeConversation {
    fn new(n_ctx: usize) -> Self {
        Self {
            n_ctx,
            committed: Vec::new(),
            committed_spans: Vec::new(),
            checkpoints: SeqCheckpointRing::new(0),
            last_admitted: 0,
            task_priority: 0,
            last_priority: 0,
            task_seq: 0,
            prompt_turn: 0,
            decode_turn: 0,
            request: None,
        }
    }
}

/// One admitted request: where it is in the script and how it is going.
struct FakeRequest {
    request: GenerationRequest,
    next_piece: usize,
    /// Tokens of the last emitted piece, fed back (committed) by the next step.
    unfed: Vec<u32>,
    hit_stop: bool,
    stopped: bool,
    finished: bool,
    tool_calls: Vec<ToolCallOut>,
    timings_per_second: f64,
    /// Prompt tokens reused from the conversation's resident cache at admission.
    reused: usize,
    /// Prefill steps left before the first piece replays.
    prefill_steps_left: usize,
    /// Prefill steps the request was admitted with, so each step can queue its share
    /// of the processed prompt tokens (`metrics_queue_prompt` per prompt ubatch).
    prefill_steps_total: usize,
}

impl FakeRequest {
    /// Script timings: one predicted token per replayed piece. Wall-clock figures
    /// appear only when the test configured them, so a test can drive the rate
    /// recorder (`§Rate semantics`) through the full worker.
    fn timings(&self) -> TimingsOut {
        let measured = self.timings_per_second > 0.0;
        TimingsOut {
            cache_n: self.reused,
            prompt_n: self.request.prompt_tokens.len(),
            prompt_ms: if measured { 1000.0 } else { 0.0 },
            prompt_per_second: self.timings_per_second,
            predicted_n: self.next_piece,
            predicted_ms: if measured { 1000.0 } else { 0.0 },
            predicted_per_second: self.timings_per_second,
        }
    }
}

impl FakeEngine {
    /// Replays `script` to up to `capacity` requests at once, waiting `step` after each piece.
    pub(super) fn new(
        script: Vec<&'static str>,
        step: Duration,
        capacity: usize,
    ) -> Result<(Self, Arc<FakeLog>), Box<dyn std::error::Error>> {
        Self::with_tokenizer(script, step, capacity, test_tokenizer()?)
    }

    /// Replays `script` across slots with individual context limits `slots_n_ctx`.
    pub(super) fn with_slot_contexts(
        script: Vec<&'static str>,
        step: Duration,
        slots_n_ctx: &[usize],
    ) -> Result<(Self, Arc<FakeLog>), Box<dyn std::error::Error>> {
        Self::with_tokenizer_and_slot_contexts(
            script,
            step,
            slots_n_ctx.to_vec(),
            test_tokenizer()?,
        )
    }

    /// Replays `script` using `tokenizer` so non-ChatML dialects exercise `FakeEngine`'s
    /// committed-token prefix tracking against their own vocabulary.
    pub(super) fn with_tokenizer(
        script: Vec<&'static str>,
        step: Duration,
        capacity: usize,
        tokenizer: BpeTokenizer,
    ) -> Result<(Self, Arc<FakeLog>), Box<dyn std::error::Error>> {
        Self::with_tokenizer_and_slot_contexts(
            script,
            step,
            vec![usize::MAX / 2; capacity],
            tokenizer,
        )
    }

    fn with_tokenizer_and_slot_contexts(
        script: Vec<&'static str>,
        step: Duration,
        slots_n_ctx: Vec<usize>,
        tokenizer: BpeTokenizer,
    ) -> Result<(Self, Arc<FakeLog>), Box<dyn std::error::Error>> {
        let log = Arc::new(FakeLog::default());
        Ok((
            Self {
                script,
                step,
                tokenizer,
                log: Arc::clone(&log),
                conversations: slots_n_ctx.into_iter().map(FakeConversation::new).collect(),
                admissions: 0,
                prompt_turns: 0,
                decode_turns: 0,
                timings_per_second: 0.0,
                prefill_steps: 0,
                prefill_delay: Duration::ZERO,
                take_metrics_delay: Duration::ZERO,
                checkpoint_min_step: 0,
                prompt_cache: PromptCache::new(PromptCacheLimit::Disabled),
                disk_cache: None,
                pending: MetricsState::default(),
                elastic: None,
                expert_valve: None,
            },
            log,
        ))
    }

    /// Installs the elastic KV scheduling state, mirroring `--elastic-kv` on the
    /// model-backed slot. The fake's cells are its resident tokens and one cell costs
    /// one byte.
    pub(super) fn set_elastic_kv(
        &mut self,
        policy: elastic_kv::ElasticKvPolicy,
        mem_probe: std::sync::Arc<dyn Fn() -> Option<u64> + Send + Sync>,
    ) {
        let capacity = self.conversations.len();
        self.elastic = Some(ElasticKvState::new(policy, mem_probe, 1, capacity));
    }

    /// Runs one elastic growth decision for slot `seq` through the shared policy; the
    /// fake's commit is the cell bookkeeping itself and never fails.
    fn elastic_reserve(&mut self, seq: SeqId, need: usize) -> Result<usize, String> {
        let Some(state) = self.elastic.as_mut() else {
            return Ok(0);
        };
        let slot_n_ctx = self.conversations[seq].n_ctx;
        let n_ctxs: Vec<usize> = self.conversations.iter().map(|c| c.n_ctx).collect();
        let committed = std::cell::Cell::new(state.committed_cells[seq]);
        let check = GrowthCheck {
            policy: &state.policy,
            mem_probe: state.mem_probe.as_ref(),
            valve: self.expert_valve.as_deref(),
            bytes_per_cell: state.bytes_per_cell,
            slot_n_ctx,
            cur_cells: state.committed_cells[seq],
            need,
            other_floor_deficit_bytes: state.other_floor_deficit_bytes(seq, &n_ctxs),
        };
        let plan = elastic_kv::check_and_commit(check, &mut |tgt| {
            committed.set(tgt);
            Ok(())
        })?;
        state.committed_cells[seq] = plan.target_cells;
        state.active_reserved_cells[seq] =
            state.active_reserved_cells[seq].max(plan.need.min(slot_n_ctx));
        Ok(plan.target_cells)
    }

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
        let check = GrowthCheck {
            policy: &state.policy,
            mem_probe: state.mem_probe.as_ref(),
            valve: self.expert_valve.as_deref(),
            bytes_per_cell: state.bytes_per_cell,
            slot_n_ctx: dst_n_ctx,
            cur_cells: state.committed_cells[src],
            need,
            other_floor_deficit_bytes: state.other_floor_deficit_for_move(src, dst, &n_ctxs),
        };
        let plan = elastic_kv::check_and_commit(check, &mut |_| Ok(()))?;
        state.committed_cells[src] = plan.target_cells;
        state.active_reserved_cells[src] =
            state.active_reserved_cells[src].max(plan.need.min(dst_n_ctx));
        Ok(plan.target_cells)
    }

    fn elastic_yield_slot(&mut self, seq: SeqId) {
        if let Some(state) = &mut self.elastic {
            state.committed_cells[seq] = 0;
            state.active_reserved_cells[seq] = 0;
        }
        if let Some(conv) = self.conversations.get_mut(seq) {
            conv.committed.clear();
            conv.committed_spans.clear();
            conv.checkpoints.clear();
            conv.last_priority = 0;
            if let Some(req) = conv.request.as_mut() {
                req.finished = false;
            }
        }
    }

    /// Sets the wall-clock throughput every conversation reports, so a test can drive
    /// the rate recorder (`§Rate semantics`) through the full worker.
    pub(super) fn set_timings(&mut self, tok_per_s: f64) {
        self.timings_per_second = tok_per_s;
    }

    /// Installs the expert bank's memory valve, mirroring the valve a loaded
    /// GLM-5.3-Flash with `--expert-reserve-mib` exposes to the growth decisions.
    pub(super) fn set_expert_memory_valve(
        &mut self,
        valve: Option<Arc<dyn crate::engine::ElasticMemoryValve>>,
    ) {
        self.expert_valve = valve;
    }

    /// Gives every admitted request `steps` prefill steps of `delay` before its first
    /// piece, so a test can overlap prefills and observe the prompt wall-time window
    /// (`§Prompt wall-time window`).
    pub(super) fn set_prefill(&mut self, steps: usize, delay: Duration) {
        self.prefill_steps = steps;
        self.prefill_delay = delay;
    }

    /// Sleeps `delay` inside `take_metrics` so a worker test can deterministically verify
    /// that round metrics merge into `shared.metrics` before events flush to client channels.
    pub(super) fn set_take_metrics_delay(&mut self, delay: Duration) {
        self.take_metrics_delay = delay;
    }

    /// Gives every conversation a sequence-checkpoint ring of `max_checkpoints` entries with
    /// `min_step` spacing, following the same capture, lookup, truncate, and move rules as
    /// the model-backed slot (`0` keeps checkpoints disabled, the default).
    pub(super) fn set_checkpoints(&mut self, max_checkpoints: usize, min_step: usize) {
        self.checkpoint_min_step = min_step;
        for conv in &mut self.conversations {
            conv.checkpoints = SeqCheckpointRing::new(max_checkpoints);
        }
    }

    /// Sets the RAM prompt cache budget, mirroring `--cache-ram` on the model-backed slot
    /// (`PromptCacheLimit::Disabled` keeps the cache off, the default).
    pub(super) fn set_prompt_cache(&mut self, limit: PromptCacheLimit) {
        self.prompt_cache = PromptCache::new(limit);
    }

    /// Installs the prompt cache's disk tier, mirroring `--cache-disk` on the model-backed
    /// slot.
    pub(super) fn set_disk_prompt_cache(&mut self, disk: PromptCacheDisk) {
        self.disk_cache = Some(disk);
    }
}

/// Encodes a fake conversation's resident tokens as little-endian `u32`s — the byte stream
/// the real engine's `write_state` stands in for.
fn encode_fake_state(tokens: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(tokens.len() * 4);
    for token in tokens {
        bytes.extend_from_slice(&token.to_le_bytes());
    }
    bytes
}

/// Decodes what [`encode_fake_state`] wrote; a malformed stream restores cold.
fn decode_fake_state(bytes: &[u8]) -> Option<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|quartet| Some(u32::from_le_bytes(*quartet)))
        .collect()
}

/// Restores a parked fake conversation, reusing the whole entry when the prompt continues it
/// and the entry's best checkpoint otherwise; a malformed stream yields `None`.
fn restore_parked_fake(
    conv: &mut FakeConversation,
    entry: PromptCacheEntry<usize>,
    prompt: &[u32],
    prompt_spans: &[ImageSpan],
    min_step: usize,
) -> Option<usize> {
    let (entry_tokens, entry_spans, state_bytes, ring) = entry.into_parts();
    let Some(decoded) = decode_fake_state(&state_bytes) else {
        conv.committed.clear();
        conv.committed_spans.clear();
        conv.checkpoints.clear();
        return None;
    };
    if decoded.len() != entry_tokens.len() {
        conv.committed.clear();
        conv.committed_spans.clear();
        conv.checkpoints.clear();
        return None;
    }
    Some(apply_restored_fake(
        conv,
        decoded,
        &entry_spans,
        ring,
        prompt,
        prompt_spans,
        min_step,
    ))
}

/// Restores a claimed disk entry of a fake conversation: the state blob is the fake's
/// little-endian token stream, each checkpoint blob is a one-byte marker.
fn restore_claimed_fake(
    conv: &mut FakeConversation,
    claimed: &mut ClaimedEntry,
    prompt: &[u32],
    prompt_spans: &[ImageSpan],
    min_step: usize,
) -> Option<usize> {
    let entry_tokens: Vec<u32> = claimed.tokens().to_vec();
    let entry_spans: Vec<ImageSpan> = claimed.image_spans().to_vec();
    let mut ring = SeqCheckpointRing::new(conv.checkpoints.max_checkpoints());
    let decoded = (|| -> Option<Vec<u32>> {
        let state_bytes = claimed.read_state(&mut collect_blob).ok()?;
        let decoded = decode_fake_state(&state_bytes)?;
        if decoded.len() != entry_tokens.len() {
            return None;
        }
        let lengths: Vec<usize> = claimed.checkpoint_lengths().to_vec();
        for (idx, &k) in lengths.iter().enumerate() {
            claimed.read_checkpoint(idx, &mut collect_blob).ok()?;
            ring.insert(k, &entry_tokens[..k], &entry_spans, 0, 0, 0);
        }
        claimed.finish().ok()?;
        Some(decoded)
    })();
    let Some(decoded) = decoded else {
        conv.committed.clear();
        conv.committed_spans.clear();
        conv.checkpoints.clear();
        return None;
    };
    Some(apply_restored_fake(
        conv,
        decoded,
        &entry_spans,
        ring,
        prompt,
        prompt_spans,
        min_step,
    ))
}

/// Restores `first_choice` and retries across any remaining RAM or disk entries on blob
/// failure, matching `restore_two_tier_with_fallback` in `slot.rs`.
fn restore_fake_two_tier_with_fallback(
    conv: &mut FakeConversation,
    first_choice: TwoTierChoice<usize>,
    key: PromptKey<'_>,
    min_step: usize,
    prompt_cache: &mut PromptCache<usize>,
    disk: Option<&PromptCacheDisk>,
) -> usize {
    let max_checkpoints = conv.checkpoints.max_checkpoints();
    let mut current = Some(first_choice);
    while let Some(choice) = current.take() {
        let outcome = match choice {
            TwoTierChoice::Ram(entry) => {
                restore_parked_fake(conv, entry, key.tokens, key.image_spans, min_step)
            }
            TwoTierChoice::Disk(mut claimed) => {
                restore_claimed_fake(conv, &mut claimed, key.tokens, key.image_spans, min_step)
            }
        };
        if let Some(cache_n) = outcome {
            return cache_n;
        }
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
    0
}

fn collect_blob(reader: &mut dyn std::io::Read) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    reader
        .read_to_end(&mut buf)
        .map_err(|err| format!("blob read failed: {err}"))?;
    Ok(buf)
}

/// Applies a restored fake conversation (its committed tokens and checkpoint ring) to a
/// conversation, reusing the whole entry when the prompt continues it and the ring's best
/// checkpoint otherwise.
fn apply_restored_fake(
    conv: &mut FakeConversation,
    entry_tokens: Vec<u32>,
    entry_spans: &[ImageSpan],
    ring: SeqCheckpointRing<usize>,
    prompt: &[u32],
    prompt_spans: &[ImageSpan],
    min_step: usize,
) -> usize {
    conv.committed.clear();
    conv.committed.extend_from_slice(&entry_tokens);
    conv.committed_spans.clear();
    conv.committed_spans.extend_from_slice(entry_spans);
    conv.checkpoints = ring;
    let n = conv.committed.len();
    if n < prompt.len()
        && prefix_matches_with_spans(&conv.committed, &conv.committed_spans, prompt, prompt_spans)
    {
        if conv.checkpoints.max_checkpoints() > 0 && conv.checkpoints.last_token_count() != Some(n)
        {
            let committed = conv.committed.clone();
            let spans = conv.committed_spans.clone();
            conv.checkpoints
                .insert(n, &committed, &spans, conv.last_admitted, min_step, 0);
        }
        return n;
    }
    if let Some(ckpt) = conv.checkpoints.best_for_prompt(prompt, prompt_spans) {
        let cache_n = ckpt.token_count();
        let restored = ckpt.tokens().to_vec();
        let restored_spans = ckpt.image_spans().to_vec();
        conv.committed.clear();
        conv.committed.extend_from_slice(&restored);
        conv.committed_spans.clear();
        conv.committed_spans.extend_from_slice(&restored_spans);
        conv.checkpoints.truncate_to(cache_n);
        cache_n
    } else {
        conv.committed.clear();
        conv.committed_spans.clear();
        conv.checkpoints.clear();
        0
    }
}

/// Serializes a fake conversation into the disk tier's byte payload: the little-endian
/// token stream plus a one-byte marker per checkpoint.
fn fake_disk_payload(
    tokens: &[u32],
    image_spans: &[ImageSpan],
    state: Vec<u8>,
    ring: &SeqCheckpointRing<usize>,
) -> DiskSpillPayload {
    DiskSpillPayload {
        tokens: tokens.to_vec().into_boxed_slice(),
        image_spans: image_spans.to_vec().into_boxed_slice(),
        state_bytes: state.into_boxed_slice(),
        checkpoints: ring
            .iter_entries()
            .map(|(token_count, _, _)| DiskCheckpointBlob {
                token_count,
                bytes: vec![0_u8].into_boxed_slice(),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    }
}

/// Parks a fake conversation into the two-tier cache, mirroring the slot's rule: the RAM
/// cache when it fits there (RAM evictions spill to disk), else the disk tier — streamed
/// through a lease when the state is large, queued for the writer otherwise.
fn park_fake_into_caches(
    conv: &FakeConversation,
    prompt_cache: &mut PromptCache<usize>,
    disk: Option<&PromptCacheDisk>,
) {
    let state = encode_fake_state(&conv.committed);
    let entry_bytes = state
        .len()
        .saturating_add(conv.checkpoints.allocated_bytes())
        .saturating_add(conv.committed.len().saturating_mul(4))
        .saturating_add(
            conv.committed_spans
                .len()
                .saturating_mul(size_of::<ImageSpan>()),
        );
    if prompt_cache.is_enabled() && prompt_cache.can_fit(entry_bytes) {
        if prompt_cache.has_prompt(&conv.committed, &conv.committed_spans) {
            return;
        }
        let entry = PromptCacheEntry::new(
            &conv.committed,
            &conv.committed_spans,
            state.into_boxed_slice(),
            conv.checkpoints.clone(),
        );
        let tokens: Vec<u32> = conv.committed.clone();
        let spans: Vec<ImageSpan> = conv.committed_spans.clone();
        let saved = prompt_cache.save(entry, &mut |evicted| {
            if let Some(tier) = disk {
                let (tokens, image_spans, state_bytes, ring) = evicted.into_parts();
                tier.spill(fake_disk_payload(
                    &tokens,
                    &image_spans,
                    state_bytes.into(),
                    &ring,
                ));
            }
        });
        if saved && let Some(tier) = disk {
            tier.erase_prefixes(&tokens, &spans);
        }
    } else if let Some(tier) = disk {
        if prompt_cache.has_prompt(&conv.committed, &conv.committed_spans)
            || tier.has_prompt(&conv.committed, &conv.committed_spans)
        {
            return;
        }
        let ring = conv.checkpoints.clone();
        let tokens: Vec<u32> = conv.committed.clone();
        let spans: Vec<ImageSpan> = conv.committed_spans.clone();
        let parked = if state.len() as u64 >= tier.stream_min_bytes() {
            let checkpoints: Vec<(usize, u64)> = ring
                .iter_entries()
                .map(|(token_count, _, _)| (token_count, 1_u64))
                .collect();
            let lease = match tier.begin_stream(&tokens, &spans, state.len() as u64, &checkpoints) {
                Ok(Some(lease)) => lease,
                Ok(None) | Err(_) => return,
            };
            match stream_fake_into_lease(lease, &state, &ring) {
                Ok(()) => true,
                Err(err) => {
                    eprintln!("parking conversation state skipped: {err}");
                    false
                }
            }
        } else {
            if !prompt_cache.is_enabled() {
                tier.drain();
            }
            tier.spill(fake_disk_payload(&tokens, &spans, state, &ring));
            true
        };
        if parked {
            prompt_cache.erase_prefixes(&tokens, &spans);
        }
    }
}

/// Streams a fake conversation's state and one-byte checkpoint markers through a lease.
fn stream_fake_into_lease(
    mut lease: StreamLease,
    state: &[u8],
    ring: &SeqCheckpointRing<usize>,
) -> Result<(), String> {
    {
        let mut sink = lease.blob_sink();
        sink.write_all(state).map_err(|err| err.to_string())?;
    }
    lease.end_blob()?;
    for _ in ring.iter_entries() {
        {
            let mut sink = lease.blob_sink();
            sink.write_all(&[0_u8]).map_err(|err| err.to_string())?;
        }
        lease.end_blob()?;
    }
    lease.finish()
}

impl SlotEngine for FakeEngine {
    fn capacity(&self) -> usize {
        self.conversations.len()
    }

    fn slot_infos(&self) -> Vec<SlotInfo<'_>> {
        self.conversations
            .iter()
            .enumerate()
            .map(|(id, conv)| {
                let (run, task_tokens) = match conv.request.as_ref() {
                    None => (SlotRun::Idle, 0),
                    Some(req) => {
                        let run = if req.prefill_steps_left > 0 {
                            if req.prefill_steps_left == req.prefill_steps_total {
                                SlotRun::PromptQueued
                            } else {
                                SlotRun::PromptRunning
                            }
                        } else {
                            SlotRun::Generating
                        };
                        (run, req.request.prompt_tokens.len())
                    }
                };
                SlotInfo {
                    id,
                    run,
                    piece_pending: false,
                    t_last_used: conv.last_admitted,
                    prompt_tokens: &conv.committed,
                    image_spans: &conv.committed_spans,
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
        if conv.request.is_some() {
            return Err(AdmitError::NoFreeConversation);
        }
        if request.prompt_tokens.is_empty() || request.prompt_tokens.len() >= conv.n_ctx {
            return Err(AdmitError::PromptTooLarge {
                prompt_tokens: request.prompt_tokens.len(),
                slot_n_ctx: conv.n_ctx,
            });
        }
        // The elastic admission reservation runs BEFORE the reuse decision or any other
        // admission state changes, the same rule the model-backed slot follows: a refusal
        // leaves the resident conversation and epochs untouched (floor mode) or yields
        // the slot cleanly (non-floor mode).
        if let Some(policy) = self.elastic.as_ref().map(|state| state.policy) {
            let n_need = elastic_kv::admission_cells(
                request.prompt_tokens.len(),
                request.requested_max_tokens,
                &policy,
                conv.n_ctx,
            );
            let was_empty = conv.committed.is_empty();
            if let Err(msg) = self.elastic_reserve(seq, n_need) {
                if policy.floor_cells == 0 {
                    // Yield the slot's memory: clear the resident conversation and its
                    // committed cell tracking.
                    self.elastic_yield_slot(seq);
                    if !was_empty {
                        self.admissions += 1;
                        self.conversations[seq].last_admitted = self.admissions;
                    }
                }
                return Err(AdmitError::Unavailable(msg));
            }
        }
        // The reuse decision runs on the conversation itself, matching `ModelSlot::reuse_prefix`
        // end to end: the resident state parks when a different prompt displaces it or a parked
        // entry replaces it, a better parked entry from the RAM cache or its disk tier upgrades
        // the slot (taken or claimed before parking, so a one-entry cache can swap two
        // conversations), and whole-resident reuse always leaves at least one prompt token to
        // evaluate.
        let reuse = {
            let prompt = request.prompt_tokens.clone();
            let prompt = &prompt;
            let prompt_spans = request.image_spans.clone();
            let prompt_spans = &prompt_spans;
            let min_step = self.checkpoint_min_step;
            let prompt_cache = &mut self.prompt_cache;
            let disk = self.disk_cache.as_ref();
            let conv = &mut self.conversations[seq];
            let reusable = !conv.committed.is_empty();
            let (slot_reusable, slot_f_keep) = slot_prefix_score(
                reusable,
                &conv.committed,
                &conv.committed_spans,
                conv.checkpoints
                    .best_for_prompt(prompt, prompt_spans)
                    .map(SeqCheckpointEntry::token_count),
                prompt,
                prompt_spans,
            );
            let max_checkpoints = conv.checkpoints.max_checkpoints();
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
                    &conv.committed,
                    &conv.committed_spans,
                    c.tokens(),
                    c.image_spans(),
                )
            });
            if (prompt_cache.is_enabled() || disk.is_some())
                && reusable
                && (slot_f_keep < 0.5 || choice.is_some())
                && !winner_matches_resident
            {
                let n = conv.committed.len();
                if conv.checkpoints.max_checkpoints() > 0
                    && conv.checkpoints.last_token_count() != Some(n)
                {
                    let committed = conv.committed.clone();
                    let spans = conv.committed_spans.clone();
                    conv.checkpoints
                        .insert(n, &committed, &spans, conv.last_admitted, min_step, 0);
                }
                park_fake_into_caches(conv, prompt_cache, disk);
            }
            if let Some(choice) = choice {
                restore_fake_two_tier_with_fallback(
                    conv,
                    choice,
                    prompt_key,
                    min_step,
                    prompt_cache,
                    disk,
                )
            } else if reusable
                && conv.committed.len() < prompt.len()
                && prefix_matches_with_spans(
                    &conv.committed,
                    &conv.committed_spans,
                    prompt,
                    prompt_spans,
                )
            {
                let n = conv.committed.len();
                conv.checkpoints.truncate_to(n);
                if conv.checkpoints.max_checkpoints() > 0
                    && conv.checkpoints.last_token_count() != Some(n)
                {
                    let committed = conv.committed.clone();
                    let spans = conv.committed_spans.clone();
                    conv.checkpoints
                        .insert(n, &committed, &spans, conv.last_admitted, min_step, 0);
                }
                n
            } else if let Some(entry) = conv.checkpoints.best_for_prompt(prompt, prompt_spans) {
                let n = entry.token_count();
                let restored = entry.tokens().to_vec();
                let restored_spans = entry.image_spans().to_vec();
                conv.committed.clear();
                conv.committed.extend_from_slice(&restored);
                conv.committed_spans.clear();
                conv.committed_spans.extend_from_slice(&restored_spans);
                conv.checkpoints.truncate_to(n);
                n
            } else {
                conv.committed.clear();
                conv.committed_spans.clear();
                conv.checkpoints.clear();
                0
            }
        };
        self.log
            .prompts
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(request.prompt_tokens.clone());
        self.log
            .reused
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(reuse);
        self.log
            .grammars
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(request.grammar.is_some());
        self.log
            .compiled_grammars
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(request.grammar.clone());
        self.log
            .grammar_triggers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(request.grammar_trigger.is_some());
        self.log
            .logit_biases
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(request.logit_bias.len());
        self.log
            .budgets
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(request.reasoning_budget.as_ref().map(|plan| plan.budget));
        self.log
            .budget_states
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(
                request
                    .reasoning_budget
                    .as_ref()
                    .map(|plan| plan.initial_state),
            );
        self.log
            .budget_forced_tokens
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(
                request
                    .reasoning_budget
                    .as_ref()
                    .map(|plan| plan.forced_tokens.clone()),
            );
        self.log
            .max_tokens
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(request.max_tokens);
        self.log
            .samplings
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(request.sampling);
        self.log
            .slots
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(seq);
        self.log
            .priorities
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(priority);
        let now = self.log.admitted.fetch_add(1, Ordering::AcqRel) + 1;
        self.log.peak_admitted.fetch_max(now, Ordering::AcqRel);
        self.admissions += 1;
        let conv = &mut self.conversations[seq];
        conv.last_admitted = self.admissions;
        conv.task_priority = priority;
        conv.last_priority = priority;
        conv.task_seq = task_seq;
        conv.prompt_turn = 0;
        conv.decode_turn = 0;
        // Prefill: keep the reused prefix (or reset). When explicit prefill steps are
        // configured, each `step_prefill` commits its share; otherwise commit at admission.
        conv.committed.truncate(reuse);
        conv.committed_spans = spans_before(&request.image_spans, reuse).into_vec();
        if self.prefill_steps == 0 {
            conv.committed
                .extend_from_slice(&request.prompt_tokens[reuse..]);
            conv.committed_spans = request.image_spans.clone();
            if conv.checkpoints.max_checkpoints() > 0 {
                conv.checkpoints.insert(
                    request.prompt_tokens.len(),
                    &request.prompt_tokens,
                    &request.image_spans,
                    conv.last_admitted,
                    self.checkpoint_min_step,
                    0,
                );
            }
        }
        conv.request = Some(FakeRequest {
            request,
            next_piece: 0,
            unfed: Vec::new(),
            hit_stop: false,
            stopped: false,
            finished: false,
            tool_calls: Vec::new(),
            timings_per_second: self.timings_per_second,
            reused: reuse,
            prefill_steps_left: self.prefill_steps,
            prefill_steps_total: self.prefill_steps,
        });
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
        if self.conversations[src].request.is_none() {
            return Err(format!("source conversation {src} has no request"));
        }
        if self.conversations[dst].request.is_some() {
            return Err(format!("destination conversation {dst} is busy"));
        }
        if self.conversations[dst].n_ctx <= self.conversations[src].n_ctx {
            return Err(format!(
                "destination conversation {dst} ({}) is not larger than {src} ({})",
                self.conversations[dst].n_ctx, self.conversations[src].n_ctx
            ));
        }
        // Commit the moving conversation's headroom on `src` against `dst`'s context
        // ceiling BEFORE parking `dst` or swapping conversations.
        if self.elastic.is_some() {
            let need = self.conversations[src].committed.len().saturating_add(1);
            self.elastic_reserve_for_move(src, dst, need)?;
        }
        if self.prompt_cache.is_enabled() || self.disk_cache.is_some() {
            let dst_conv = &mut self.conversations[dst];
            if !dst_conv.committed.is_empty() {
                let n = dst_conv.committed.len();
                if dst_conv.checkpoints.max_checkpoints() > 0
                    && dst_conv.checkpoints.last_token_count() != Some(n)
                {
                    let committed = dst_conv.committed.clone();
                    let spans = dst_conv.committed_spans.clone();
                    dst_conv.checkpoints.insert(
                        n,
                        &committed,
                        &spans,
                        dst_conv.last_admitted,
                        self.checkpoint_min_step,
                        0,
                    );
                }
                park_fake_into_caches(dst_conv, &mut self.prompt_cache, self.disk_cache.as_ref());
            }
        }
        let src_n_ctx = self.conversations[src].n_ctx;
        let dst_n_ctx = self.conversations[dst].n_ctx;
        let src_epoch = self.conversations[src].last_admitted;
        self.conversations.swap(src, dst);
        if let Some(state) = &mut self.elastic {
            // The conversation states swapped, so the cell bookkeeping swaps alongside.
            state.committed_cells.swap(src, dst);
            state.active_reserved_cells.swap(src, dst);
        }
        self.conversations[src].n_ctx = src_n_ctx;
        self.conversations[dst].n_ctx = dst_n_ctx;
        self.conversations[src].last_admitted = src_epoch;
        self.conversations[src].committed.clear();
        self.conversations[src].committed_spans.clear();
        self.conversations[src].checkpoints.clear();
        self.conversations[src].task_priority = 0;
        self.conversations[src].last_priority = 0;
        self.conversations[src].task_seq = 0;
        self.conversations[src].prompt_turn = 0;
        self.conversations[src].decode_turn = 0;
        if let Some(state) = &mut self.elastic {
            state.committed_cells[src] = 0;
            state.active_reserved_cells[src] = 0;
        }

        self.admissions += 1;
        self.conversations[dst].last_admitted = self.admissions;
        self.log
            .moves
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push((src, dst));
        Ok(Admission {
            seq: dst,
            epoch: self.admissions,
        })
    }

    fn resident_len(&self, seq: SeqId) -> usize {
        self.conversations.get(seq).map_or(0, |c| c.committed.len())
    }

    fn step_prefill(
        &mut self,
        seq: SeqId,
        cancel: &AtomicBool,
        _on_delta: &mut dyn FnMut(StreamDelta),
    ) -> Result<(StepStatus, PromptChunk), String> {
        assert!(
            !self.log.panic_on_step.load(Ordering::Acquire),
            "fake engine step panicked on request"
        );
        let busy = self
            .conversations
            .iter()
            .filter(|conv| conv.request.is_some())
            .count() as u64;
        let elastic_need = self.elastic.as_ref().and_then(|state| {
            let conv = self.conversations.get(seq)?;
            let req = conv.request.as_ref()?;
            Some(elastic_kv::admission_cells(
                req.request.prompt_tokens.len(),
                req.request.requested_max_tokens,
                &state.policy,
                conv.n_ctx,
            ))
        });
        let conv = self
            .conversations
            .get_mut(seq)
            .ok_or("no such conversation")?;
        let req = conv.request.as_mut().ok_or("no request")?;
        if req.prefill_steps_left == 0 {
            return Err("conversation is not in prefill".to_owned());
        }
        if cancel.load(Ordering::Acquire) {
            req.stopped = true;
            self.log.stopped_by_client.store(true, Ordering::Release);
            return Err("request cancelled during prefill".to_owned());
        }
        self.prompt_turns += 1;
        conv.prompt_turn = self.prompt_turns;
        self.log
            .rounds
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(FakeRound::Prefill(seq));
        self.pending.record_ubatch(1, busy.max(1), 0);

        // The elastic reservation for this prompt's cells precedes the prefill advance.
        if let Some(need) = elastic_need
            && let Err(msg) = self.elastic_reserve(seq, need)
        {
            let conv = self.conversations.get_mut(seq);
            if let Some(req) = conv.and_then(|c| c.request.as_mut()) {
                req.finished = true;
            }
            return Err(msg);
        }
        let conv = self
            .conversations
            .get_mut(seq)
            .ok_or("no such conversation")?;
        let req = conv.request.as_mut().ok_or("no request")?;
        let total = req.prefill_steps_total;
        let idx = total - req.prefill_steps_left;
        let processed = req.request.prompt_tokens.len() - req.reused;
        let share = processed / total + usize::from(idx < processed % total);
        if share > 0 {
            let cur_len = conv.committed.len();
            let end_len = (cur_len + share).min(req.request.prompt_tokens.len());
            conv.committed
                .extend_from_slice(&req.request.prompt_tokens[cur_len..end_len]);
            conv.committed_spans =
                spans_before(&req.request.image_spans, conv.committed.len()).into_vec();
            self.pending.queue_prompt(share as u64, Instant::now());
        }
        if idx == 0 && req.reused > 0 {
            self.pending.record_prompt_cached(req.reused as u64);
        }
        // Checkpoints ride the fake prefill's step boundaries the way the slot's ride its
        // prefill chunks: every intermediate boundary far enough past the newest, and always
        // the prompt's end.
        if conv.checkpoints.max_checkpoints() > 0 {
            let min_step = self.checkpoint_min_step;
            if req.prefill_steps_left > 1
                && conv
                    .checkpoints
                    .should_capture_intermediate(conv.committed.len(), min_step)
            {
                let committed = conv.committed.clone();
                let spans = conv.committed_spans.clone();
                conv.checkpoints.insert(
                    committed.len(),
                    &committed,
                    &spans,
                    conv.last_admitted,
                    min_step,
                    0,
                );
            }
            req.prefill_steps_left -= 1;
            if req.prefill_steps_left == 0 {
                conv.checkpoints.insert(
                    req.request.prompt_tokens.len(),
                    &req.request.prompt_tokens,
                    &req.request.image_spans,
                    conv.last_admitted,
                    min_step,
                    0,
                );
            }
        } else {
            req.prefill_steps_left -= 1;
        }
        let chunk = if req.prefill_steps_left == 0 {
            PromptChunk::Last
        } else {
            PromptChunk::Whole
        };
        std::thread::sleep(self.prefill_delay);
        self.pending.request_prompt_flush(Instant::now());
        Ok((StepStatus::Running, chunk))
    }

    fn step_decode_batch(
        &mut self,
        tasks: &[DecodeTask<'_>],
        on_delta: &mut dyn FnMut(SeqId, StreamDelta),
    ) -> Vec<(SeqId, Result<StepStatus, String>)> {
        assert!(
            !self.log.panic_on_step.load(Ordering::Acquire),
            "fake engine step panicked on request"
        );
        if tasks.is_empty() {
            return Vec::new();
        }
        let busy = self
            .conversations
            .iter()
            .filter(|conv| conv.request.is_some())
            .count() as u64;
        self.log
            .rounds
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(FakeRound::Decode(tasks.iter().map(|t| t.seq).collect()));
        self.pending.record_ubatch(1, busy.max(1), 0);

        let drop_cache = self.log.drop_cache_on_finish.load(Ordering::Acquire);
        let mut any_continuing = false;
        let mut out = Vec::with_capacity(tasks.len());

        for task in tasks {
            let seq = task.seq;
            // The elastic growth check for this step's next cell runs before the step
            // advances: a refusal fails ONLY this conversation.
            let elastic_need = self.elastic.as_ref().and_then(|state| {
                let conv = self.conversations.get(seq)?;
                let req = conv.request.as_ref()?;
                if req.prefill_steps_left > 0 {
                    return None;
                }
                let need = conv
                    .committed
                    .len()
                    .saturating_add(req.unfed.len().max(1))
                    .saturating_add(1)
                    .min(conv.n_ctx);
                (need > state.committed_cells[seq]).then_some(need)
            });
            if let Some(need) = elastic_need
                && let Err(msg) = self.elastic_reserve(seq, need)
            {
                self.elastic_yield_slot(seq);
                out.push((seq, Err(msg)));
                continue;
            }
            let res = (|| -> Result<StepStatus, String> {
                let conv = self
                    .conversations
                    .get_mut(seq)
                    .ok_or("no such conversation")?;
                let req = conv.request.as_mut().ok_or("no request")?;
                if req.prefill_steps_left > 0 {
                    return Err("conversation is still prefilling".to_owned());
                }
                self.decode_turns += 1;
                conv.decode_turn = self.decode_turns;
                if req.next_piece > 0
                    && conv.committed.len().saturating_add(req.unfed.len().max(1)) >= conv.n_ctx
                {
                    req.hit_stop = false;
                    let (tail, calls) = req.request.splitter.finish();
                    if !tail.reasoning.is_empty() || !tail.content.is_empty() {
                        on_delta(
                            seq,
                            StreamDelta {
                                reasoning: tail.reasoning,
                                content: tail.content,
                                timings: req.timings(),
                            },
                        );
                    }
                    req.hit_stop |= tail.hit_stop;
                    req.tool_calls = calls;
                    req.finished = true;
                    self.log
                        .residents
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .push(conv.committed.clone());
                    if drop_cache {
                        conv.committed.clear();
                        conv.committed_spans.clear();
                        conv.last_priority = 0;
                    }
                    return Ok(StepStatus::Finished);
                }

                let piece = self
                    .script
                    .get(req.next_piece)
                    .filter(|_| req.next_piece < req.request.max_tokens);
                let done = match piece {
                    None => {
                        conv.committed.append(&mut req.unfed);
                        req.hit_stop = req.next_piece < req.request.max_tokens;
                        true
                    }
                    Some(_) if task.cancel.load(Ordering::Acquire) => {
                        req.stopped = true;
                        true
                    }
                    Some(piece) => {
                        conv.committed.append(&mut req.unfed);
                        req.unfed = self.tokenizer.encode(piece, true);
                        req.next_piece += 1;
                        self.log.emitted.fetch_add(1, Ordering::AcqRel);
                        let delta = req.request.splitter.push_text(piece);
                        if !delta.reasoning.is_empty() || !delta.content.is_empty() {
                            on_delta(
                                seq,
                                StreamDelta {
                                    reasoning: delta.reasoning,
                                    content: delta.content,
                                    timings: req.timings(),
                                },
                            );
                        }
                        if delta.hit_stop || req.next_piece >= req.request.max_tokens {
                            req.hit_stop = delta.hit_stop;
                            true
                        } else {
                            any_continuing = true;
                            false
                        }
                    }
                };
                if !done {
                    return Ok(StepStatus::Running);
                }
                if req.stopped {
                    self.log.stopped_by_client.store(true, Ordering::Release);
                } else {
                    let (tail, calls) = req.request.splitter.finish();
                    if !tail.reasoning.is_empty() || !tail.content.is_empty() {
                        on_delta(
                            seq,
                            StreamDelta {
                                reasoning: tail.reasoning,
                                content: tail.content,
                                timings: req.timings(),
                            },
                        );
                    }
                    req.hit_stop |= tail.hit_stop;
                    req.tool_calls = calls;
                }
                req.finished = true;
                self.log
                    .residents
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .push(conv.committed.clone());
                if drop_cache {
                    conv.committed.clear();
                    conv.committed_spans.clear();
                    conv.last_priority = 0;
                }
                Ok(StepStatus::Finished)
            })();
            out.push((seq, res));
        }

        if any_continuing && !self.step.is_zero() {
            std::thread::sleep(self.step);
        }
        self.pending.request_prompt_flush(Instant::now());
        out
    }

    fn retire(&mut self, seq: SeqId) -> Result<GenerationOutcome, String> {
        let (mut req, slot_n_ctx) = {
            let conv = self
                .conversations
                .get_mut(seq)
                .ok_or("no such conversation")?;
            conv.task_priority = 0;
            conv.task_seq = 0;
            conv.prompt_turn = 0;
            conv.decode_turn = 0;
            (conv.request.take().ok_or("no request")?, conv.n_ctx)
        };
        self.log.admitted.fetch_sub(1, Ordering::AcqRel);
        if !req.finished {
            let conv = self
                .conversations
                .get_mut(seq)
                .ok_or("no such conversation")?;
            conv.committed.clear();
            conv.committed_spans.clear();
            conv.checkpoints.clear();
            conv.last_priority = 0;
            if let Some(state) = self.elastic.as_mut() {
                state.active_reserved_cells[seq] = 0;
                if state.committed_cells[seq] > state.policy.shrink {
                    state.committed_cells[seq] = 0;
                }
            }
            return Err("request did not finish".to_owned());
        }
        let keep_need = self.conversations.get(seq).map_or(0, |c| c.committed.len());
        if let Some(state) = self.elastic.as_mut() {
            state.active_reserved_cells[seq] = 0;
            let keep_tgt = elastic_kv::target_cells(keep_need, state.policy.margin, slot_n_ctx);
            if state.committed_cells[seq] > keep_tgt.saturating_add(state.policy.shrink) {
                state.committed_cells[seq] = keep_tgt;
            }
        }
        let timings = req.timings();
        let matched_stop = req.request.splitter.matched_stop().map(ToOwned::to_owned);
        Ok(GenerationOutcome {
            generated_tokens: req.next_piece,
            hit_stop_or_eos: req.hit_stop,
            matched_stop,
            tool_calls: std::mem::take(&mut req.tool_calls),
            timings,
        })
    }

    fn request_phase(&self, seq: SeqId) -> Option<RequestPhase> {
        // A request in its configured prefill steps is prefilling; otherwise the prompt
        // processed at admission and the request is decoding.
        self.conversations.get(seq)?.request.as_ref().map(|req| {
            if req.prefill_steps_left > 0 {
                RequestPhase::Prefill
            } else {
                RequestPhase::Decode
            }
        })
    }

    fn reusable_prefix(&mut self, seq: SeqId) -> Option<&[u32]> {
        let conv = self.conversations.get(seq)?;
        (conv.request.is_none() && !conv.committed.is_empty()).then_some(conv.committed.as_slice())
    }

    fn take_metrics(&mut self) -> MetricsState {
        if !self.take_metrics_delay.is_zero() {
            std::thread::sleep(self.take_metrics_delay);
        }
        std::mem::take(&mut self.pending)
    }

    fn shutdown_flush(&mut self) {
        if self.disk_cache.is_none() {
            return;
        }
        // Park every idle non-empty conversation, oldest admission first, capturing the
        // turn-end checkpoint first the way `ModelSlot::park_conversation` does.
        let mut idle: Vec<(SeqId, u64)> = self
            .conversations
            .iter()
            .enumerate()
            .filter(|(_, conv)| conv.request.is_none() && !conv.committed.is_empty())
            .map(|(id, conv)| (id, conv.last_admitted))
            .collect();
        idle.sort_by_key(|&(id, last_admitted)| (last_admitted, id));
        for (seq, _) in idle {
            let conv = &mut self.conversations[seq];
            if conv.checkpoints.max_checkpoints() > 0
                && conv.checkpoints.last_token_count() != Some(conv.committed.len())
            {
                let committed = conv.committed.clone();
                let spans = conv.committed_spans.clone();
                let last_admitted = conv.last_admitted;
                let min_step = self.checkpoint_min_step;
                let n = committed.len();
                conv.checkpoints
                    .insert(n, &committed, &spans, last_admitted, min_step, 0);
            }
            let conv = &self.conversations[seq];
            park_fake_into_caches(conv, &mut self.prompt_cache, self.disk_cache.as_ref());
        }
        let Some(disk) = self.disk_cache.as_ref() else {
            return;
        };
        disk.drain();
        let count = self.prompt_cache.entry_count();
        if count > 0 {
            let mut seqs = disk.reserve_seqs(count);
            while let Some(entry) = self.prompt_cache.pop_newest() {
                let Some(seq) = seqs.pop() else {
                    eprintln!("prompt cache disk: sequence space exhausted, entry dropped");
                    break;
                };
                let (tokens, image_spans, state_bytes, ring) = entry.into_parts();
                let payload = fake_disk_payload(&tokens, &image_spans, state_bytes.into(), &ring);
                let _written = disk.write_reserved_seq(&payload, seq);
            }
        }
        disk.drain();
    }
}
