//! The inference slot: prompt-prefix cache reuse, prefill, sampling and speculative decode.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use fwe_core::tensor::{MAX_BATCH_COLUMNS, MAX_DECODE_COLUMNS};
use fwe_formats::tokenizer::BpeTokenizer;
use fwe_runtime::model::argmax_token;
use fwe_runtime::sampling::{SamplingParams, TokenSampler};
use fwe_runtime::speculate::draft_ngram_from_history;
use serde::Serialize;

use crate::chat::{StreamContentSplitter, ToolCallOut};
use crate::engine::ActiveEngine;
use crate::flush_utf8_to_string;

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

pub(super) struct GenerationOutcome {
    pub(super) generated_tokens: usize,
    pub(super) hit_stop_or_eos: bool,
    pub(super) tool_calls: Vec<ToolCallOut>,
    pub(super) timings: TimingsOut,
}

/// What the HTTP layer hands a slot for one completion.
pub(super) struct GenerationRequest {
    pub(super) prompt_tokens: Vec<u32>,
    pub(super) max_tokens: usize,
    pub(super) sampling: SamplingParams,
    pub(super) splitter: StreamContentSplitter,
}

/// One inference slot: owns model state across requests and turns a tokenized prompt into
/// streamed text.
///
/// `on_delta(reasoning, content)` receives text already split by the request's
/// [`StreamContentSplitter`]; it returns `false` once the client is gone, and the slot then
/// stops. `cancel` may be set by the HTTP side at any time. The worker thread owns the slot, so
/// an implementation may hold thread-bound accelerator state.
pub(super) trait SlotEngine {
    fn generate(
        &mut self,
        request: GenerationRequest,
        cancel: &AtomicBool,
        on_delta: &mut dyn FnMut(String, String) -> bool,
    ) -> Result<GenerationOutcome, String>;
}

/// Decode settings fixed at server start.
#[derive(Debug, Clone, Copy)]
pub(super) struct SlotSettings {
    pub(super) max_seq_len: usize,
    pub(super) use_mtp: bool,
    pub(super) spec_ngram: usize,
    pub(super) spec_draft_max: Option<usize>,
}

/// The model-backed slot: one [`ActiveEngine`] with exact prompt-prefix cache reuse, sampling,
/// and lossless MTP / n-gram speculative decoding.
pub(super) struct ModelSlot {
    engine: ActiveEngine,
    settings: SlotSettings,
    tokenizer: Arc<BpeTokenizer>,
    sampler: TokenSampler,
    stop_token_ids: Vec<u32>,
    /// Exact sequence of tokens currently resident in `engine` (`len == engine.trunk_position()`).
    committed_tokens: Vec<u32>,
    /// Trunk logits emitted for `committed_tokens.last()` (valid iff `!committed_tokens.is_empty()`).
    last_logits: Vec<f32>,
    /// Column index and position of `committed_tokens.last()` in the last trunk batch.
    last_h_col: usize,
    last_h_pos: u32,
    /// Reusable speculative decode buffers (allocated once per slot).
    drafts: [u32; MAX_DECODE_COLUMNS],
    verify_buf: [u32; MAX_DECODE_COLUMNS],
}

impl ModelSlot {
    pub(super) fn new(
        engine: ActiveEngine,
        settings: SlotSettings,
        tokenizer: Arc<BpeTokenizer>,
        vocab_size: usize,
        stop_token_ids: Vec<u32>,
    ) -> Self {
        Self {
            engine,
            settings,
            tokenizer,
            sampler: TokenSampler::new(vocab_size),
            stop_token_ids,
            committed_tokens: Vec::with_capacity(settings.max_seq_len.min(4096)),
            last_logits: vec![0.0_f32; vocab_size],
            last_h_col: 0,
            last_h_pos: 0,
            drafts: [0u32; MAX_DECODE_COLUMNS],
            verify_buf: [0u32; MAX_DECODE_COLUMNS],
        }
    }
}

impl SlotEngine for ModelSlot {
    fn generate(
        &mut self,
        request: GenerationRequest,
        cancel: &AtomicBool,
        on_delta: &mut dyn FnMut(String, String) -> bool,
    ) -> Result<GenerationOutcome, String> {
        let settings = self.settings;
        let tokenizer = Arc::clone(&self.tokenizer);
        let res = generate_on_model(
            self,
            &settings,
            &tokenizer,
            &request.prompt_tokens,
            request.max_tokens,
            request.sampling,
            request.splitter,
            cancel,
            on_delta,
        );
        if res.is_err() {
            // Any mid-flight failure invalidates the prefix cache so the next request cleanly
            // resets runner and accelerator states.
            self.committed_tokens.clear();
        }
        res
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_on_model(
    slot: &mut ModelSlot,
    cfg: &SlotSettings,
    tokenizer: &BpeTokenizer,
    prompt_tokens: &[u32],
    max_tokens: usize,
    sampling: SamplingParams,
    mut splitter: StreamContentSplitter,
    cancel: &AtomicBool,
    on_delta: &mut dyn FnMut(String, String) -> bool,
) -> Result<GenerationOutcome, String> {
    let max_seq_len = cfg.max_seq_len;
    let use_mtp = cfg.use_mtp;
    let spec_ngram = cfg.spec_ngram;
    let use_speculative = (use_mtp || spec_ngram > 0) && sampling.is_pure_greedy();

    // 1. Prompt prefix KV+GDN+MTP cache reuse (strictly checks trunk position, MTP position,
    //    and retained hidden column validity before reusing state).
    let t_prefill = Instant::now();
    let cache_n = if !slot.committed_tokens.is_empty()
        && slot.committed_tokens.len() == slot.engine.trunk_position()
        && (!use_mtp || slot.engine.mtp_position() == Some(slot.committed_tokens.len() - 1))
        && slot.engine.has_last_hidden(slot.last_h_col)
        && prompt_tokens.len() >= slot.committed_tokens.len()
        && prompt_tokens[..slot.committed_tokens.len()] == slot.committed_tokens[..]
    {
        slot.committed_tokens.len()
    } else {
        slot.engine.reset()?;
        slot.committed_tokens.clear();
        0
    };

    let suffix = &prompt_tokens[cache_n..];
    let mut prefilled_n = 0usize;
    let mut idx = 0usize;
    while idx < suffix.len() {
        if cancel.load(Ordering::Acquire) {
            return Err("request cancelled during prefill".to_owned());
        }
        let chunk_len = (suffix.len() - idx).min(MAX_BATCH_COLUMNS);
        let chunk = &suffix[idx..idx + chunk_len];
        let chunk_start_pos = cache_n + idx;
        let is_last_chunk = idx + chunk_len == suffix.len();

        // Sync the inter-chunk transition `(chunk[0], h_{chunk_start_pos - 1})` right before the
        // chunk runs so that every chunk boundary preserves `mtp_position == trunk_position - 1`.
        if chunk_start_pos > 0
            && use_mtp
            && slot.engine.mtp_position().unwrap_or(max_seq_len) < max_seq_len
        {
            slot.engine
                .sync_mtp_kv(chunk[0], slot.last_h_col, slot.last_h_pos)?;
        }

        if let Some(last_logits) = slot.engine.forward_prefill_chunk(chunk, is_last_chunk)? {
            slot.last_logits.copy_from_slice(last_logits);
        }
        let last_col = chunk_len - 1;
        slot.committed_tokens.extend_from_slice(chunk);

        if use_mtp {
            for j in 0..last_col {
                if slot.engine.mtp_position().unwrap_or(max_seq_len) < max_seq_len {
                    let pos_u32 = u32::try_from(chunk_start_pos + j)
                        .map_err(|_| "prefill position overflow".to_owned())?;
                    slot.engine.sync_mtp_kv(chunk[j + 1], j, pos_u32)?;
                }
            }
        }
        slot.last_h_col = last_col;
        slot.last_h_pos = u32::try_from(chunk_start_pos + last_col)
            .map_err(|_| "prefill position overflow".to_owned())?;
        idx += chunk_len;
        prefilled_n += chunk_len;
    }
    let prompt_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    // 2. Decode loop (with synchronous `StreamContentSplitter` stop detection).
    let t_decode = Instant::now();
    slot.sampler.reseed(sampling.seed);
    let mut history: Vec<u32> = Vec::with_capacity(prompt_tokens.len() + max_tokens.min(512));
    history.extend_from_slice(prompt_tokens);

    let mut generated_tokens = 0usize;
    let mut hit_stop_or_eos = false;
    let mut client_cancelled = false;
    let mut pending_utf8: Vec<u8> = Vec::new();
    let mut piece_buf = String::new();
    let mut cache_dirty = false;

    let first_tok = slot
        .sampler
        .sample(&slot.last_logits, &history, &sampling)
        .map_err(|err| err.to_string())?;

    let mut emit_one = |tok: u32,
                        generated_tokens: &mut usize,
                        history: &mut Vec<u32>,
                        pending_utf8: &mut Vec<u8>,
                        piece_buf: &mut String,
                        splitter: &mut StreamContentSplitter,
                        hit_stop_or_eos: &mut bool,
                        client_cancelled: &mut bool|
     -> Result<bool, String> {
        if cancel.load(Ordering::Acquire) {
            *client_cancelled = true;
            return Ok(true);
        }
        if slot.stop_token_ids.contains(&tok) {
            *hit_stop_or_eos = true;
            return Ok(true);
        }
        *generated_tokens += 1;
        history.push(tok);
        let raw = tokenizer
            .decode_token_bytes(tok, false)
            .map_err(|err| err.to_string())?;
        if !raw.is_empty() {
            pending_utf8.extend_from_slice(&raw);
            piece_buf.clear();
            flush_utf8_to_string(pending_utf8, piece_buf, false);
            if !piece_buf.is_empty() {
                let d = splitter.push_text(piece_buf.as_str());
                if (!d.reasoning.is_empty() || !d.content.is_empty())
                    && !on_delta(d.reasoning, d.content)
                {
                    *client_cancelled = true;
                    return Ok(true);
                }
                if d.hit_stop {
                    *hit_stop_or_eos = true;
                    return Ok(true);
                }
            }
        }
        Ok(*generated_tokens >= max_tokens)
    };

    if !emit_one(
        first_tok,
        &mut generated_tokens,
        &mut history,
        &mut pending_utf8,
        &mut piece_buf,
        &mut splitter,
        &mut hit_stop_or_eos,
        &mut client_cancelled,
    )? {
        if use_speculative {
            let mut cur_tok = first_tok;
            let mut cur_h_col = slot.last_h_col;
            let mut cur_h_pos = slot.last_h_pos;

            loop {
                if cancel.load(Ordering::Acquire) {
                    client_cancelled = true;
                    break;
                }
                let trunk_pos = slot.engine.trunk_position();
                if trunk_pos >= max_seq_len {
                    break;
                }
                let rem = max_tokens.saturating_sub(generated_tokens);
                if rem == 0 {
                    break;
                }
                let mtp_pos = slot.engine.mtp_position().unwrap_or(0);
                let trunk_room = max_seq_len.saturating_sub(trunk_pos);
                let can_speculate = rem >= 2 && trunk_room >= 2;

                let mut m = 0usize;
                if can_speculate && spec_ngram > 0 {
                    let ng_cap = cfg
                        .spec_draft_max
                        .unwrap_or(MAX_DECODE_COLUMNS - 1)
                        .min(rem - 1)
                        .min(trunk_room - 1)
                        .min(MAX_DECODE_COLUMNS - 1);
                    m = draft_ngram_from_history(&history, spec_ngram, &mut slot.drafts[..ng_cap]);
                    if m > 0 && use_mtp && mtp_pos < max_seq_len {
                        slot.engine.sync_mtp_kv(cur_tok, cur_h_col, cur_h_pos)?;
                    }
                }

                if m == 0 && can_speculate && use_mtp && mtp_pos < max_seq_len {
                    let mtp_cap = cfg
                        .spec_draft_max
                        .unwrap_or(1)
                        .min(rem - 1)
                        .min(trunk_room - 1)
                        .min(MAX_DECODE_COLUMNS - 1);
                    let mtp_logits = slot
                        .engine
                        .forward_mtp_from_trunk(cur_tok, cur_h_col, cur_h_pos)?;
                    let mut prev_draft = argmax_token(mtp_logits).map_err(|err| err.to_string())?;
                    slot.drafts[0] = prev_draft;
                    m = 1;

                    if mtp_cap >= 2 && !slot.stop_token_ids.contains(&prev_draft) {
                        let mtp_verified_pos = slot.engine.mtp_position().unwrap_or(0);
                        for (step, d_slot) in
                            slot.drafts.iter_mut().enumerate().take(mtp_cap).skip(1)
                        {
                            if slot.engine.mtp_position().unwrap_or(max_seq_len) >= max_seq_len {
                                break;
                            }
                            let step_pos = cur_h_pos
                                .checked_add(
                                    u32::try_from(step).map_err(|_| "step overflow".to_owned())?,
                                )
                                .ok_or("MTP draft position overflow")?;
                            let next_logits =
                                slot.engine.forward_mtp_from_hidden(prev_draft, step_pos)?;
                            let next_draft =
                                argmax_token(next_logits).map_err(|err| err.to_string())?;
                            *d_slot = next_draft;
                            m += 1;
                            prev_draft = next_draft;
                            if slot.stop_token_ids.contains(&prev_draft) {
                                break;
                            }
                        }
                        if m >= 2 {
                            slot.engine.rollback_mtp_to(mtp_verified_pos)?;
                        }
                    }
                }

                if m == 0 {
                    if use_mtp && mtp_pos < max_seq_len {
                        slot.engine.sync_mtp_kv(cur_tok, cur_h_col, cur_h_pos)?;
                    }
                    let logits = slot.engine.forward_single_token(cur_tok)?;
                    slot.last_logits.copy_from_slice(logits);
                    slot.committed_tokens.push(cur_tok);
                    let v1 = argmax_token(&slot.last_logits).map_err(|err| err.to_string())?;
                    cur_h_col = 0;
                    cur_h_pos =
                        u32::try_from(trunk_pos).map_err(|_| "position overflow".to_owned())?;
                    slot.last_h_col = cur_h_col;
                    slot.last_h_pos = cur_h_pos;
                    if emit_one(
                        v1,
                        &mut generated_tokens,
                        &mut history,
                        &mut pending_utf8,
                        &mut piece_buf,
                        &mut splitter,
                        &mut hit_stop_or_eos,
                        &mut client_cancelled,
                    )? {
                        break;
                    }
                    cur_tok = v1;
                    continue;
                }

                slot.verify_buf[0] = cur_tok;
                slot.verify_buf[1..=m].copy_from_slice(&slot.drafts[..m]);
                let pos_t0 =
                    u32::try_from(trunk_pos).map_err(|_| "position overflow".to_owned())?;
                let (accepted, next_tok) = slot
                    .engine
                    .run_verify_batch(&slot.verify_buf[..=m], Some(&mut slot.last_logits))?;

                if accepted == m {
                    slot.committed_tokens
                        .extend_from_slice(&slot.verify_buf[..=m]);
                    let mut stop_mid_batch = false;
                    let accepted_drafts = slot.drafts;
                    for &dtok in accepted_drafts.iter().take(m) {
                        if emit_one(
                            dtok,
                            &mut generated_tokens,
                            &mut history,
                            &mut pending_utf8,
                            &mut piece_buf,
                            &mut splitter,
                            &mut hit_stop_or_eos,
                            &mut client_cancelled,
                        )? {
                            stop_mid_batch = true;
                            break;
                        }
                    }
                    if stop_mid_batch {
                        cache_dirty = true;
                        break;
                    }
                    let (new_col, new_pos) = slot.engine.commit_verify_outcome(
                        &slot.verify_buf[..=m],
                        m,
                        pos_t0,
                        use_mtp,
                        max_seq_len,
                        Some(&mut slot.last_logits),
                    )?;
                    cur_h_col = new_col;
                    cur_h_pos = new_pos;
                    slot.last_h_col = cur_h_col;
                    slot.last_h_pos = cur_h_pos;
                    if emit_one(
                        next_tok,
                        &mut generated_tokens,
                        &mut history,
                        &mut pending_utf8,
                        &mut piece_buf,
                        &mut splitter,
                        &mut hit_stop_or_eos,
                        &mut client_cancelled,
                    )? {
                        break;
                    }
                    cur_tok = next_tok;
                } else if accepted == 0 {
                    let (new_col, new_pos) = slot.engine.commit_verify_outcome(
                        &slot.verify_buf[..=m],
                        0,
                        pos_t0,
                        use_mtp,
                        max_seq_len,
                        Some(&mut slot.last_logits),
                    )?;
                    slot.committed_tokens.push(cur_tok);
                    cur_h_col = new_col;
                    cur_h_pos = new_pos;
                    slot.last_h_col = cur_h_col;
                    slot.last_h_pos = cur_h_pos;
                    if emit_one(
                        next_tok,
                        &mut generated_tokens,
                        &mut history,
                        &mut pending_utf8,
                        &mut piece_buf,
                        &mut splitter,
                        &mut hit_stop_or_eos,
                        &mut client_cancelled,
                    )? {
                        break;
                    }
                    cur_tok = next_tok;
                } else {
                    let mut stop_now = false;
                    let accepted_drafts = slot.drafts;
                    for &dtok in accepted_drafts.iter().take(accepted) {
                        if emit_one(
                            dtok,
                            &mut generated_tokens,
                            &mut history,
                            &mut pending_utf8,
                            &mut piece_buf,
                            &mut splitter,
                            &mut hit_stop_or_eos,
                            &mut client_cancelled,
                        )? {
                            stop_now = true;
                            break;
                        }
                    }
                    if stop_now
                        || emit_one(
                            next_tok,
                            &mut generated_tokens,
                            &mut history,
                            &mut pending_utf8,
                            &mut piece_buf,
                            &mut splitter,
                            &mut hit_stop_or_eos,
                            &mut client_cancelled,
                        )?
                    {
                        cache_dirty = true;
                        break;
                    }
                    let (new_col, new_pos) = slot.engine.commit_verify_outcome(
                        &slot.verify_buf[..=m],
                        accepted,
                        pos_t0,
                        use_mtp,
                        max_seq_len,
                        Some(&mut slot.last_logits),
                    )?;
                    slot.committed_tokens
                        .extend_from_slice(&slot.verify_buf[..=accepted]);
                    cur_tok = next_tok;
                    cur_h_col = new_col;
                    cur_h_pos = new_pos;
                    slot.last_h_col = cur_h_col;
                    slot.last_h_pos = cur_h_pos;
                }
            }
        } else {
            let mut next_tok = first_tok;
            loop {
                if cancel.load(Ordering::Acquire) {
                    client_cancelled = true;
                    break;
                }
                let trunk_pos = slot.engine.trunk_position();
                if trunk_pos >= max_seq_len {
                    break;
                }
                if use_mtp && slot.engine.mtp_position().unwrap_or(max_seq_len) < max_seq_len {
                    slot.engine
                        .sync_mtp_kv(next_tok, slot.last_h_col, slot.last_h_pos)?;
                }
                let logits = slot.engine.forward_single_token(next_tok)?;
                slot.last_logits.copy_from_slice(logits);
                slot.committed_tokens.push(next_tok);
                slot.last_h_col = 0;
                slot.last_h_pos =
                    u32::try_from(trunk_pos).map_err(|_| "position overflow".to_owned())?;
                next_tok = slot
                    .sampler
                    .sample(&slot.last_logits, &history, &sampling)
                    .map_err(|err| err.to_string())?;
                if emit_one(
                    next_tok,
                    &mut generated_tokens,
                    &mut history,
                    &mut pending_utf8,
                    &mut piece_buf,
                    &mut splitter,
                    &mut hit_stop_or_eos,
                    &mut client_cancelled,
                )? {
                    break;
                }
            }
        }
    }

    // Flush any incomplete trailing UTF-8 sequence on normal completion or EOS (skipping only
    // when the client explicitly disconnected/cancelled).
    if !client_cancelled && !pending_utf8.is_empty() {
        piece_buf.clear();
        flush_utf8_to_string(&mut pending_utf8, &mut piece_buf, true);
        if !piece_buf.is_empty() {
            let d = splitter.push_text(piece_buf.as_str());
            if (!d.reasoning.is_empty() || !d.content.is_empty())
                && !on_delta(d.reasoning, d.content)
            {
                client_cancelled = true;
            }
            if d.hit_stop {
                hit_stop_or_eos = true;
            }
        }
    }

    let tool_calls = if !client_cancelled {
        let (tail, calls) = splitter.finish();
        if !tail.reasoning.is_empty() || !tail.content.is_empty() {
            let _ = on_delta(tail.reasoning, tail.content);
        }
        if tail.hit_stop {
            hit_stop_or_eos = true;
        }
        calls
    } else {
        Vec::new()
    };

    if cache_dirty {
        slot.committed_tokens.clear();
    }

    let predicted_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
    let prompt_per_second = if prompt_ms > 0.0 {
        (prefilled_n as f64) / (prompt_ms / 1000.0)
    } else {
        0.0
    };
    let predicted_per_second = if predicted_ms > 0.0 {
        (generated_tokens as f64) / (predicted_ms / 1000.0)
    } else {
        0.0
    };

    Ok(GenerationOutcome {
        generated_tokens,
        hit_stop_or_eos,
        tool_calls,
        timings: TimingsOut {
            cache_n,
            prompt_n: prefilled_n,
            prompt_ms,
            prompt_per_second,
            predicted_n: generated_tokens,
            predicted_ms,
            predicted_per_second,
        },
    })
}
