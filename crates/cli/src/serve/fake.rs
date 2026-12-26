//! A deterministic [`SlotEngine`] for exercising the HTTP layer without a model.
//!
//! It replays a fixed script of text pieces, one piece per generated token, through the
//! request's [`StreamContentSplitter`](crate::chat::StreamContentSplitter), so streaming, stop
//! strings and tool-call parsing behave exactly as they do behind a real model.
//!
//! It also keeps each conversation's resident tokens the way the model-backed engine does:
//! the prompt plus every generated token that was fed back. A sampled token is fed on the
//! next step, so the last token of a request that stopped (cancel, stop string,
//! `max_tokens`) is never fed, while a script that runs out ends on an end-of-sequence
//! token and feeds everything before it. A later prompt that starts with a conversation's
//! resident tokens reuses them whole.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use fwe_formats::tokenizer::{BpeTokenizer, TokenizerError};

use super::slot::{
    GenerationOutcome, GenerationRequest, SeqId, SlotEngine, StepStatus, StreamDelta, TimingsOut,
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
    reused: Mutex<Vec<usize>>,
}

impl FakeLog {
    /// Prompt token ids of every request the engine ran, in order.
    pub(super) fn prompts(&self) -> Vec<Vec<u32>> {
        self.prompts.lock().map(|p| p.clone()).unwrap_or_default()
    }

    /// Resident tokens each admitted request reused, in admission order.
    pub(super) fn reused(&self) -> Vec<usize> {
        self.reused.lock().map(|r| r.clone()).unwrap_or_default()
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
}

/// The byte-level tokenizer the fake engine encodes its script with: every byte is a
/// token, and the Qwen3.8 ChatML control strings are single control tokens.
pub(super) fn test_tokenizer() -> Result<BpeTokenizer, TokenizerError> {
    BpeTokenizer::byte_level(
        &["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
        Some("<|im_end|>"),
    )
}

pub(super) struct FakeEngine {
    script: Vec<&'static str>,
    step: Duration,
    log: Arc<FakeLog>,
    tokenizer: BpeTokenizer,
    conversations: Vec<Option<FakeConversation>>,
    /// Per conversation, the tokens its last finished request left resident.
    resident: Vec<Vec<u32>>,
}

/// One admitted request: where it is in the script and how it is going.
struct FakeConversation {
    request: GenerationRequest,
    next_piece: usize,
    hit_stop: bool,
    stopped: bool,
    finished: bool,
    tool_calls: Vec<ToolCallOut>,
    reused: usize,
    /// The prompt plus every generated token fed back so far.
    committed: Vec<u32>,
    /// Tokens of the last replayed piece: sampled, fed only when another step runs.
    pending: Vec<u32>,
}

impl FakeConversation {
    /// Script timings: one predicted token per replayed piece, no wall-clock figures.
    fn timings(&self) -> TimingsOut {
        TimingsOut {
            cache_n: self.reused,
            prompt_n: self.request.prompt_tokens.len(),
            prompt_ms: 0.0,
            prompt_per_second: 0.0,
            predicted_n: self.next_piece,
            predicted_ms: 0.0,
            predicted_per_second: 0.0,
        }
    }
}

impl FakeEngine {
    /// Replays `script` to up to `capacity` requests at once, waiting `step` after each piece.
    pub(super) fn new(
        script: Vec<&'static str>,
        step: Duration,
        capacity: usize,
    ) -> Result<(Self, Arc<FakeLog>), TokenizerError> {
        let log = Arc::new(FakeLog::default());
        Ok((
            Self {
                script,
                step,
                log: Arc::clone(&log),
                tokenizer: test_tokenizer()?,
                conversations: (0..capacity).map(|_| None).collect(),
                resident: vec![Vec::new(); capacity],
            },
            log,
        ))
    }
}

impl SlotEngine for FakeEngine {
    fn capacity(&self) -> usize {
        self.conversations.len()
    }

    fn admit(&mut self, request: GenerationRequest) -> Result<SeqId, String> {
        // Prefer the free conversation holding the longest whole prefix of this prompt.
        let reuse_of = |resident: &Vec<u32>| {
            if !resident.is_empty() && request.prompt_tokens.starts_with(resident) {
                resident.len()
            } else {
                0
            }
        };
        let (seq, reused) = (0..self.conversations.len())
            .filter(|&i| self.conversations[i].is_none())
            .map(|i| (i, reuse_of(&self.resident[i])))
            .max_by_key(|&(i, reused)| (reused, std::cmp::Reverse(i)))
            .ok_or("every conversation is busy")?;
        self.resident[seq].clear();
        if let Ok(mut log) = self.log.reused.lock() {
            log.push(reused);
        }
        if let Ok(mut prompts) = self.log.prompts.lock() {
            prompts.push(request.prompt_tokens.clone());
        }
        let now = self.log.admitted.fetch_add(1, Ordering::AcqRel) + 1;
        self.log.peak_admitted.fetch_max(now, Ordering::AcqRel);
        let committed = request.prompt_tokens.clone();
        self.conversations[seq] = Some(FakeConversation {
            request,
            reused,
            committed,
            pending: Vec::new(),
            next_piece: 0,
            hit_stop: false,
            stopped: false,
            finished: false,
            tool_calls: Vec::new(),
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
            None => {
                // An exhausted script ends on an end-of-sequence token: the last piece was
                // fed to sample it.
                if conv.next_piece >= self.script.len() {
                    conv.committed.append(&mut conv.pending);
                }
                true
            }
            Some(_) if cancel.load(Ordering::Acquire) => {
                conv.stopped = true;
                true
            }
            Some(piece) => {
                conv.next_piece += 1;
                conv.committed.append(&mut conv.pending);
                conv.pending = self.tokenizer.encode(piece, true);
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
        let conv = self
            .conversations
            .get_mut(seq)
            .and_then(Option::take)
            .ok_or("no such conversation")?;
        self.log.admitted.fetch_sub(1, Ordering::AcqRel);
        if !conv.finished {
            return Err("request did not finish".to_owned());
        }
        self.resident[seq] = conv.committed.clone();
        let timings = conv.timings();
        Ok(GenerationOutcome {
            generated_tokens: conv.next_piece,
            hit_stop_or_eos: conv.hit_stop,
            tool_calls: conv.tool_calls,
            timings,
        })
    }
}
