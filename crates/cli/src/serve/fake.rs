//! A deterministic [`SlotEngine`] for exercising the HTTP layer without a model.
//!
//! It replays a fixed script of text pieces, one piece per generated token, through the
//! request's [`StreamContentSplitter`](crate::chat::StreamContentSplitter), so streaming, stop
//! strings and tool-call parsing behave exactly as they do behind a real model.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::slot::{GenerationOutcome, GenerationRequest, SlotEngine, TimingsOut};

/// What a [`FakeEngine`] observed, shared with the test that owns it.
#[derive(Debug, Default)]
pub(super) struct FakeLog {
    prompts: Mutex<Vec<Vec<u32>>>,
    emitted: AtomicUsize,
    stopped_by_client: AtomicBool,
}

impl FakeLog {
    /// Prompt token ids of every request the engine ran, in order.
    pub(super) fn prompts(&self) -> Vec<Vec<u32>> {
        self.prompts.lock().map(|p| p.clone()).unwrap_or_default()
    }

    /// Script pieces handed to the splitter across all requests.
    pub(super) fn emitted(&self) -> usize {
        self.emitted.load(Ordering::Acquire)
    }

    /// Whether a request ended because the client went away or the job was cancelled.
    pub(super) fn stopped_by_client(&self) -> bool {
        self.stopped_by_client.load(Ordering::Acquire)
    }
}

#[derive(Debug)]
pub(super) struct FakeEngine {
    script: Vec<&'static str>,
    step: Duration,
    log: Arc<FakeLog>,
}

impl FakeEngine {
    /// Replays `script`, waiting `step` after each piece.
    pub(super) fn new(script: Vec<&'static str>, step: Duration) -> (Self, Arc<FakeLog>) {
        let log = Arc::new(FakeLog::default());
        (
            Self {
                script,
                step,
                log: Arc::clone(&log),
            },
            log,
        )
    }
}

impl SlotEngine for FakeEngine {
    fn generate(
        &mut self,
        request: GenerationRequest,
        cancel: &AtomicBool,
        on_delta: &mut dyn FnMut(String, String) -> bool,
    ) -> Result<GenerationOutcome, String> {
        if let Ok(mut prompts) = self.log.prompts.lock() {
            prompts.push(request.prompt_tokens.clone());
        }
        let mut splitter = request.splitter;
        let mut generated = 0usize;
        let mut hit_stop = false;
        let mut stopped = false;
        for piece in self.script.iter().take(request.max_tokens) {
            if cancel.load(Ordering::Acquire) {
                stopped = true;
                break;
            }
            generated += 1;
            self.log.emitted.fetch_add(1, Ordering::AcqRel);
            let delta = splitter.push_text(piece);
            if (!delta.reasoning.is_empty() || !delta.content.is_empty())
                && !on_delta(delta.reasoning, delta.content)
            {
                stopped = true;
                break;
            }
            if delta.hit_stop {
                hit_stop = true;
                break;
            }
            std::thread::sleep(self.step);
        }
        let tool_calls = if stopped {
            self.log.stopped_by_client.store(true, Ordering::Release);
            Vec::new()
        } else {
            let (tail, calls) = splitter.finish();
            if !tail.reasoning.is_empty() || !tail.content.is_empty() {
                let _ = on_delta(tail.reasoning, tail.content);
            }
            hit_stop |= tail.hit_stop;
            calls
        };
        Ok(GenerationOutcome {
            generated_tokens: generated,
            hit_stop_or_eos: hit_stop,
            tool_calls,
            timings: TimingsOut {
                cache_n: 0,
                prompt_n: request.prompt_tokens.len(),
                prompt_ms: 0.0,
                prompt_per_second: 0.0,
                predicted_n: generated,
                predicted_ms: 0.0,
                predicted_per_second: 0.0,
            },
        })
    }
}
