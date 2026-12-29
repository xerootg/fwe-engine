//! A deterministic [`SlotEngine`] for exercising the HTTP layer without a model.
//!
//! It replays a fixed script of text pieces, one piece per generated token, through the
//! request's [`StreamContentSplitter`](crate::chat::StreamContentSplitter), so streaming, stop
//! strings and tool-call parsing behave exactly as they do behind a real model. Its metrics
//! report one decode step per [`SlotEngine::step`] call, so the worker's drain-and-merge
//! accounting is observable from `/metrics`, and its configured prefill steps queue the
//! request's processed prompt tokens into the global wall-time window the way the real
//! engine's prefill chunks do. It keeps each
//! conversation's resident tokens the way the model-backed engine does — the prompt, then every
//! generated token that was fed back, which is every emitted token but the last unless the
//! request ended on its stop token — and reuses them only whole, logging how many prompt
//! tokens each request reused.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use fwe_formats::tokenizer::BpeTokenizer;
use fwe_runtime::grammar::Grammar;
use fwe_runtime::reasoning_budget::ReasoningBudgetState;
use fwe_runtime::sampling::SamplingParams;

use super::metrics::MetricsState;

use super::slot::{
    Admission, AdmitError, GenerationOutcome, GenerationRequest, RequestPhase, SeqId, SlotConflict,
    SlotEngine, SlotPin, StepStatus, StreamDelta, TimingsOut,
};
use crate::chat::ToolCallOut;

/// The tokenizer every fake-engine test serves with: byte-level, with the ChatML controls.
pub(super) fn test_tokenizer() -> Result<BpeTokenizer, Box<dyn std::error::Error>> {
    Ok(BpeTokenizer::byte_level(
        &["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
        Some("<|im_end|>"),
    )?)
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
    /// Wall-clock throughput every conversation reports; zero means no wall-clock
    /// figures at all.
    timings_per_second: f64,
    /// Prefill steps every admitted request runs before its first piece, each waiting
    /// `prefill_delay`; zero means the prompt processes at admission.
    prefill_steps: usize,
    /// Wall time one prefill step waits.
    prefill_delay: Duration,
    /// Metrics accumulated since the worker last drained, prompt window included.
    pending: MetricsState,
    /// Decode steps since the worker last drained the metrics, one per `step` call.
    steps_since_drain: u64,
}

/// One conversation: its resident tokens and the request in flight, if any.
#[derive(Default)]
struct FakeConversation {
    committed: Vec<u32>,
    last_admitted: u64,
    request: Option<FakeRequest>,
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

    /// Replays `script` using `tokenizer` so non-ChatML dialects exercise `FakeEngine`'s
    /// committed-token prefix tracking against their own vocabulary.
    pub(super) fn with_tokenizer(
        script: Vec<&'static str>,
        step: Duration,
        capacity: usize,
        tokenizer: BpeTokenizer,
    ) -> Result<(Self, Arc<FakeLog>), Box<dyn std::error::Error>> {
        let log = Arc::new(FakeLog::default());
        Ok((
            Self {
                script,
                step,
                tokenizer,
                log: Arc::clone(&log),
                conversations: (0..capacity).map(|_| FakeConversation::default()).collect(),
                admissions: 0,
                timings_per_second: 0.0,
                prefill_steps: 0,
                prefill_delay: Duration::ZERO,
                pending: MetricsState::default(),
                steps_since_drain: 0,
            },
            log,
        ))
    }

    /// Sets the wall-clock throughput every conversation reports, so a test can drive
    /// the rate recorder (`§Rate semantics`) through the full worker.
    pub(super) fn set_timings(&mut self, tok_per_s: f64) {
        self.timings_per_second = tok_per_s;
    }

    /// Gives every admitted request `steps` prefill steps of `delay` before its first
    /// piece, so a test can overlap prefills and observe the prompt wall-time window
    /// (`§Prompt wall-time window`).
    pub(super) fn set_prefill(&mut self, steps: usize, delay: Duration) {
        self.prefill_steps = steps;
        self.prefill_delay = delay;
    }
}

impl SlotEngine for FakeEngine {
    fn capacity(&self) -> usize {
        self.conversations.len()
    }

    fn admit(
        &mut self,
        request: GenerationRequest,
        pin: Option<SlotPin>,
    ) -> Result<Admission, AdmitError> {
        let prompt = &request.prompt_tokens;
        let (seq, reuse) = match pin {
            Some(p) => {
                // The pinned conversation only: idle at the pinned epoch, or refused — the
                // real engine's pin rule.
                let conv = self
                    .conversations
                    .get(p.seq)
                    .ok_or(AdmitError::NoFreeConversation)?;
                if conv.last_admitted != p.epoch || conv.request.is_some() {
                    return Err(AdmitError::Conflict(SlotConflict {
                        seq: p.seq,
                        sent_epoch: p.epoch,
                        epoch: conv.last_admitted,
                        busy: conv.request.is_some(),
                    }));
                }
                let reuse = if !conv.committed.is_empty() && prompt.starts_with(&conv.committed) {
                    conv.committed.len()
                } else {
                    0
                };
                (p.seq, reuse)
            }
            None => {
                // The free conversation holding the longest whole resident prefix of the
                // prompt, then the one admitted longest ago — the real engine's choice.
                self.conversations
                    .iter()
                    .enumerate()
                    .filter(|(_, conv)| conv.request.is_none())
                    .map(|(i, conv)| {
                        let reuse =
                            if !conv.committed.is_empty() && prompt.starts_with(&conv.committed) {
                                conv.committed.len()
                            } else {
                                0
                            };
                        (i, reuse, conv.last_admitted)
                    })
                    .max_by_key(|&(i, reuse, last)| {
                        (reuse, std::cmp::Reverse(last), std::cmp::Reverse(i))
                    })
                    .map(|(i, reuse, _)| (i, reuse))
                    .ok_or(AdmitError::NoFreeConversation)?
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
        let now = self.log.admitted.fetch_add(1, Ordering::AcqRel) + 1;
        self.log.peak_admitted.fetch_max(now, Ordering::AcqRel);
        self.admissions += 1;
        let conv = &mut self.conversations[seq];
        conv.last_admitted = self.admissions;
        // Prefill: keep the reused prefix (or reset), then commit the rest of the prompt.
        conv.committed.truncate(reuse);
        conv.committed
            .extend_from_slice(&request.prompt_tokens[reuse..]);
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

    fn step(
        &mut self,
        seq: SeqId,
        cancel: &AtomicBool,
        on_delta: &mut dyn FnMut(StreamDelta),
    ) -> Result<StepStatus, String> {
        assert!(
            !self.log.panic_on_step.load(Ordering::Acquire),
            "fake engine step panicked on request"
        );
        let conv = self
            .conversations
            .get_mut(seq)
            .ok_or("no such conversation")?;
        let req = conv.request.as_mut().ok_or("no request")?;
        self.steps_since_drain += 1;
        if req.prefill_steps_left > 0 {
            // The prefill queues its share of the processed tokens into the global
            // wall-time window at each step's start (`metrics_queue_prompt`, backdated
            // to the step's start), records the reused prefix as cache once
            // (`add_prompt_cached`), and closes the window at the step's end the way
            // the fork's ubatch with output does.
            let total = req.prefill_steps_total;
            let idx = total - req.prefill_steps_left;
            let processed = req.request.prompt_tokens.len() - req.reused;
            let share = processed / total + usize::from(idx < processed % total);
            if share > 0 {
                self.pending.queue_prompt(share as u64, Instant::now());
            }
            if idx == 0 && req.reused > 0 {
                // The reused prefix is cache, not work (`add_prompt_cached`).
                self.pending.record_prompt_cached(req.reused as u64);
            }
            req.prefill_steps_left -= 1;
            std::thread::sleep(self.prefill_delay);
            self.pending.request_prompt_flush(Instant::now());
            return Ok(StepStatus::Running);
        }
        let piece = self
            .script
            .get(req.next_piece)
            .filter(|_| req.next_piece < req.request.max_tokens);
        let done = match piece {
            // The script ran out: the model samples its stop token after feeding the
            // last emitted piece.
            None => {
                conv.committed.append(&mut req.unfed);
                req.hit_stop = req.next_piece < req.request.max_tokens;
                true
            }
            // A cancelled request stops before feeding the last emitted piece.
            Some(_) if cancel.load(Ordering::Acquire) => {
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
                    on_delta(StreamDelta {
                        reasoning: delta.reasoning,
                        content: delta.content,
                        timings: req.timings(),
                    });
                }
                if delta.hit_stop || req.next_piece >= req.request.max_tokens {
                    // A stop string or `max_tokens` ends the request on this piece, which
                    // is never fed back.
                    req.hit_stop = delta.hit_stop;
                    true
                } else {
                    std::thread::sleep(self.step);
                    false
                }
            }
        };
        if !done {
            // A decode step ran a trunk forward, so it closes the window at its end
            // like any step with output: another request's prefill window must not
            // swallow this step's wall time.
            self.pending.request_prompt_flush(Instant::now());
            return Ok(StepStatus::Running);
        }
        if req.stopped {
            self.log.stopped_by_client.store(true, Ordering::Release);
        } else {
            let (tail, calls) = req.request.splitter.finish();
            if !tail.reasoning.is_empty() || !tail.content.is_empty() {
                on_delta(StreamDelta {
                    reasoning: tail.reasoning,
                    content: tail.content,
                    timings: req.timings(),
                });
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
        if self.log.drop_cache_on_finish.load(Ordering::Acquire) {
            conv.committed.clear();
        }
        // The finishing step ran the forward that sampled the last token, so it
        // closes the window like any step with output.
        self.pending.request_prompt_flush(Instant::now());
        Ok(StepStatus::Finished)
    }

    fn retire(&mut self, seq: SeqId) -> Result<GenerationOutcome, String> {
        let conv = self
            .conversations
            .get_mut(seq)
            .ok_or("no such conversation")?;
        let mut req = conv.request.take().ok_or("no request")?;
        self.log.admitted.fetch_sub(1, Ordering::AcqRel);
        if !req.finished {
            conv.committed.clear();
            return Err("request did not finish".to_owned());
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
        let mut metrics = std::mem::take(&mut self.pending);
        let steps = std::mem::take(&mut self.steps_since_drain);
        if steps > 0 {
            // Every conversation with a request was resident for each of those steps,
            // the way the slot counts all active conversations per ubatch.
            let busy = self
                .conversations
                .iter()
                .filter(|conv| conv.request.is_some())
                .count() as u64;
            metrics.record_ubatch(steps, busy.max(1), 0);
        }
        metrics
    }
}
