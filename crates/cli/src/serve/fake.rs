//! A deterministic [`SlotEngine`] for exercising the HTTP layer without a model.
//!
//! It replays a fixed script of text pieces, one piece per generated token, through the
//! request's [`StreamContentSplitter`](crate::chat::StreamContentSplitter), so streaming, stop
//! strings and tool-call parsing behave exactly as they do behind a real model.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::slot::{
    GenerationOutcome, GenerationRequest, SeqId, SlotConversationState, SlotEngine, StepStatus,
    StreamDelta, TimingsOut,
};
use crate::chat::ToolCallOut;

/// What a [`FakeEngine`] observed, shared with the test that owns it.
#[derive(Debug, Default)]
pub(super) struct FakeLog {
    prompts: Mutex<Vec<Vec<u32>>>,
    emitted: AtomicUsize,
    stopped_by_client: AtomicBool,
    admitted: AtomicUsize,
    peak_admitted: AtomicUsize,
    drop_cache_on_finish: AtomicBool,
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

    /// Makes every conversation drop its (pretend) KV when its request finishes, the
    /// way the real engine drops a cache the request marked dirty.
    pub(super) fn drop_cache_on_finish(&self, drop: bool) {
        self.drop_cache_on_finish.store(drop, Ordering::Relaxed);
    }
}

pub(super) struct FakeEngine {
    script: Vec<&'static str>,
    step: Duration,
    log: Arc<FakeLog>,
    conversations: Vec<Option<FakeConversation>>,
    /// Wall-clock throughput every conversation reports; zero means no wall-clock
    /// figures at all.
    timings_per_second: f64,
}

/// One admitted request: where it is in the script and how it is going.
struct FakeConversation {
    request: GenerationRequest,
    next_piece: usize,
    hit_stop: bool,
    stopped: bool,
    finished: bool,
    tool_calls: Vec<ToolCallOut>,
    timings_per_second: f64,
}

impl FakeConversation {
    /// Script timings: one predicted token per replayed piece. Wall-clock figures
    /// appear only when the test configured them, so a test can drive the rate
    /// recorder (`§Rate semantics`) through the full worker.
    fn timings(&self) -> TimingsOut {
        let measured = self.timings_per_second > 0.0;
        TimingsOut {
            cache_n: 0,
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
    ) -> (Self, Arc<FakeLog>) {
        let log = Arc::new(FakeLog::default());
        (
            Self {
                script,
                step,
                log: Arc::clone(&log),
                conversations: (0..capacity).map(|_| None).collect(),
                timings_per_second: 0.0,
            },
            log,
        )
    }

    /// Sets the wall-clock throughput every conversation reports, so a test can drive
    /// the rate recorder (`§Rate semantics`) through the full worker.
    pub(super) fn set_timings(&mut self, tok_per_s: f64) {
        self.timings_per_second = tok_per_s;
    }
}

impl SlotEngine for FakeEngine {
    fn capacity(&self) -> usize {
        self.conversations.len()
    }

    fn admit(&mut self, request: GenerationRequest) -> Result<SeqId, String> {
        // A retired conversation keeps its (pretend) KV resident, so its slot is free
        // for a new request exactly like the real engine's.
        let seq = self
            .conversations
            .iter()
            .position(|conv| conv.as_ref().is_none_or(|conv| conv.finished))
            .ok_or("every conversation is busy")?;
        self.log
            .prompts
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(request.prompt_tokens.clone());
        let now = self.log.admitted.fetch_add(1, Ordering::AcqRel) + 1;
        self.log.peak_admitted.fetch_max(now, Ordering::AcqRel);
        self.conversations[seq] = Some(FakeConversation {
            request,
            next_piece: 0,
            hit_stop: false,
            stopped: false,
            finished: false,
            tool_calls: Vec::new(),
            timings_per_second: self.timings_per_second,
        });
        Ok(seq)
    }

    fn step(
        &mut self,
        seq: SeqId,
        cancel: &AtomicBool,
        on_delta: &mut dyn FnMut(StreamDelta),
    ) -> Result<StepStatus, String> {
        let conv = self
            .conversations
            .get_mut(seq)
            .and_then(Option::as_mut)
            .ok_or("no such conversation")?;
        let piece = self
            .script
            .get(conv.next_piece)
            .filter(|_| conv.next_piece < conv.request.max_tokens);
        let done = match piece {
            None => true,
            Some(_) if cancel.load(Ordering::Acquire) => {
                conv.stopped = true;
                true
            }
            Some(piece) => {
                conv.next_piece += 1;
                self.log.emitted.fetch_add(1, Ordering::AcqRel);
                let delta = conv.request.splitter.push_text(piece);
                if !delta.reasoning.is_empty() || !delta.content.is_empty() {
                    on_delta(StreamDelta {
                        reasoning: delta.reasoning,
                        content: delta.content,
                        timings: conv.timings(),
                    });
                }
                if delta.hit_stop {
                    conv.hit_stop = true;
                    true
                } else {
                    std::thread::sleep(self.step);
                    false
                }
            }
        };
        if !done {
            return Ok(StepStatus::Running);
        }
        if conv.stopped {
            self.log.stopped_by_client.store(true, Ordering::Release);
        } else {
            let (tail, calls) = conv.request.splitter.finish();
            if !tail.reasoning.is_empty() || !tail.content.is_empty() {
                on_delta(StreamDelta {
                    reasoning: tail.reasoning,
                    content: tail.content,
                    timings: conv.timings(),
                });
            }
            conv.hit_stop |= tail.hit_stop;
            conv.tool_calls = calls;
        }
        conv.finished = true;
        Ok(StepStatus::Finished)
    }

    fn retire(&mut self, seq: SeqId) -> Result<GenerationOutcome, String> {
        // The conversation stays: its KV remains resident for prefix reuse, which the
        // signals endpoint reports after the request is gone (like the real engine).
        let conv = self
            .conversations
            .get_mut(seq)
            .and_then(Option::as_mut)
            .ok_or("no such conversation")?;
        self.log.admitted.fetch_sub(1, Ordering::AcqRel);
        if !conv.finished {
            return Err("request did not finish".to_owned());
        }
        let timings = conv.timings();
        Ok(GenerationOutcome {
            generated_tokens: conv.next_piece,
            hit_stop_or_eos: conv.hit_stop,
            tool_calls: std::mem::take(&mut conv.tool_calls),
            timings,
        })
    }

    fn conversation_state(&self, seq: SeqId) -> Option<SlotConversationState> {
        let conv = self.conversations.get(seq).and_then(Option::as_ref)?;
        // A finished conversation whose cache the test dropped reports no resident
        // tokens, like the real engine after a request marked the cache dirty.
        let resident = if conv.finished && self.log.drop_cache_on_finish.load(Ordering::Acquire) {
            0
        } else {
            conv.request.prompt_tokens.len()
        };
        Some(SlotConversationState {
            busy: !conv.finished,
            prefilling: false,
            resident_tokens: resident,
        })
    }
}
