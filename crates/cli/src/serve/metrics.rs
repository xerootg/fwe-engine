//! Prometheus `/metrics` accounting and rendering, ported from the fork's `server_metrics`
//! and `server_task_result_metrics::to_metrics`.
//!
//! ## Fork sites against this implementation
//!
//! Every fork site (file, line, condition, and when it is evaluated) and its Rust
//! counterpart. A row without a counterpart is a bug or a declared delta below.
//!
//! | Fork site | What it does | When it is evaluated | Rust counterpart |
//! |---|---|---|---|
//! | `server-common.h:582-584` `server_metrics::init`, called at `server-context.cpp:1921` | Records `t_start = ggml_time_us()` — CLOCK_MONOTONIC microseconds since boot (`ggml.c:578-585`), not epoch time | Once, when the server context is built | `MetricsState::init` before the listener binds (`mod.rs`). Declared delta: fwe records µs since the Unix epoch; the fork sends its monotonic-since-boot value under the same `Process-Start-Time-Unix` header name (`server-context.cpp:7007`) |
//! | `server-common.h:540-610` `server_metrics` + `bucket` | `bucket.add(n, steps, t_us)`; `n_per_second() = steps / time * 1e6` with `0.0` when `time == 0`; `add_prompt(n, t_us)` adds to `prompt` and `prompt_bucket` with `steps = n`; `add_prompt_cached`; `reset_bucket` clears only the two rate buckets | On each accounting call | `Bucket` / `MetricsState` in this file, same field-for-field math |
//! | `server-context.cpp:6302-6311` `metrics_queue_prompt`, called at `:4328` (prompt pieces), `:5535` (mtmd chunk), `:6349` (per prompt ubatch); the first queue backdates `t_prompt_start` to `t_decode_start` (`metrics_pre_decode` `:6294-6298`, before the batch submits) | Queues processed prompt tokens into one global wall-time window | At batch submit, before the decode is synchronized | `MetricsState::queue_prompt`, called from `ModelSlot::collect_step_metrics` after each step that prefilled tokens, backdated to the step's start (the fork backdates to the decode batch's start); the fake engine queues its prefill steps the same way. Declared delta: fwe queues per step (one conversation per step), the fork per batch (all slots' prompt tokens in one ubatch) |
//! | `server-context.cpp:6311-6318` `metrics_flush_prompt`, called at `:4329` (prompt pieces), `:6351-6354` (the ubatch has output — any token in the batch asked for output, which is every batch carrying a decoding request's sampled token or a prompt's last column), and `metrics_flush_idle` `:6369-6376` at `:4374` (all slots idle) | Adds the queued prompt tokens and the window's wall time to `prompt` + `prompt_bucket`, closing the window | After the context is synchronized | `MetricsState::request_prompt_flush`, called from `ModelSlot::collect_step_metrics` after the step's queue: it closes the open window right away at the step's end time (the `:6353` point), so a window never stays open across another step; `MetricsState::settle_prompt_window` is the `metrics_flush_idle` point, called by the worker after every drain merge when no conversation is prefilling. Declared delta: fwe flushes at every step with a trunk forward, so an intermediate prefill chunk — where the fork's ubatch has no output token and no flush — closes its own window per chunk instead of one window spanning the whole prompt |
//! | `server-context.cpp:5414` `metrics.add_prompt_cached(n_past)` | Counts tokens reused from the prefix cache | At prompt submission, `n_past` = the reused prefix | `Generation.cache_n`, recorded on its own when the prefill completes (`collect_step_metrics` when `prompt_stats_ready` flips true) — not with the prompt wall time, which is queued per step |
//! | `server-context.cpp:6319-6327` `metrics_post_decode`, called at `:5873` after every successful `llama_decode` ubatch (prompt and generation tokens share one batch): `n_decode++`; per slot, `is_processing()` adds to `n_busy_slots` and `slot.prompt.n_tokens()` feeds `n_tokens_max` | Per-ubatch decode accounting | After each ubatch succeeds | `ModelSlot::step_prefill` (via `collect_step_metrics`, `Conversation.ubatches` delta) and `ModelSlot::step_decode_batch` (one ubatch per batched trunk forward in `step_decode_columns`, or `Conversation.ubatches` delta on `K == 1` `step_single_speculative`): `n_decode += ubatches`, `n_busy_slots += ubatches * active conversations`, `n_tokens_max = max` over active conversations of `prompt_tokens.len() + generated_tokens`. Declared delta: the fork samples `slot.prompt.n_tokens()` (the resident sequence, `server-slot-sched.h:43-45`) over ALL slots including idle resident KV (`server-context.cpp:6322-6327`), and a slot's sampled token joins the resident sequence only when the next batch is built (`handle_last_sampled_token`, `server-context.cpp:812`, the push at `:863`) — so the fork's maximum for a completed request is `prompt + n_gen − 1`. fwe reads `prompt_tokens.len() + generated_tokens` over active conversations, which is exactly `prompt + n_gen` — always one higher than the fork for a completed request. Draft-side MTP forwards count nothing, matching the `n_decode_total` HELP text ("excluding speculative decoding") |
//! | `server-context.cpp:6378-6394` `metrics_on_prediction`, called at `:1800` from `callback_on_reset` (`:1797-1802`, "flush the generated token stats before reset()"), which `release()` runs (`:891`) — completion and engine errors alike, whenever `stats.n_gen > 0` | `predict` + `predict_bucket` add `(n_gen, n_gen_steps(), t_gen_us)`; draft stats and `n_accepted_per_pos` merge from the slot | Once per request, on its release — completion or error | `ModelSlot::retire` on every retirement whenever `generated_tokens > 0`, engine errors included (the count sits before the `phase != Finished` error return), from `Generation` counters |
//! | `server-common.h:470-527` slot stats: `n_gen_steps() = n_gen - 1` (the first token's logits come from the prompt batch); `t_gen_us() = max(1, t_gen_last - t_prompt_last)` | Predict rate uses decode steps, not tokens, so the "free" first token does not inflate it | Per request | `steps = generated_tokens - 1` (saturating); `t_us = predicted_ms * 1000` without the `max(1, …)` — a zero time still yields a zero rate through the `time == 0` guard (declared delta) |
//! | `server-context.cpp:5022` `n_draft_tokens += draft.size()` (per draft round, before the verify ubatch); `:6153` `n_draft_accepted += n_accepted`; `:6154` `n_draft_verif_steps += 1`; `:6158` `n_accepted_per_pos.resize(common_speculative_n_max(...))`; `:6161` `n_accepted_per_pos[i]++` for `i < n_accepted` | Speculative accounting per verification round | At each draft-and-verify round | `decode_speculative` after `run_verify_batch`: `n_draft_tokens += m`, `n_draft_accepted += accepted`, `n_draft_verif_steps += 1`, `n_accepted_per_pos[i]++` for `i < accepted`, resized to the configured maximum draft count |
//! | `server-task.cpp:1580-1676` `to_metrics()` | Renders `# HELP` / `# TYPE` / value lines for 10 counters then 5 gauges, then the labeled `spec_decode_num_accepted_tokens_per_pos_total` series when `n_accepted_per_pos` is non-empty | Per scrape | `MetricsState::render`, byte-identical names, descriptions and value formatting |
//! | `server-context.cpp:6997-7040` `get_metrics` handler | 501 `not_supported_error` when `!params.endpoint_metrics`; header `Process-Start-Time-Unix` = `t_start`; content type `text/plain; version=0.0.4`; `reset_bucket()` after rendering (the gauges are averages over the window between two scrapes) | Per scrape | `routes.rs` `handle_metrics` + `MetricsState::render_and_reset_bucket` under one lock |
//! | `server-context.cpp:3697-3709` `SERVER_TASK_TYPE_METRICS` task | `n_processing_slots` = slots with `is_processing()`; `n_tasks_deferred` = deferred queue size | Per scrape | `requests_processing` = count of busy slot flags at scrape; `requests_deferred` = waiting requests held in `queue_depth` |
//! | `server-context.cpp:7675-7715` `post_tokenize` | Body `{content, add_special=false, parse_special=true, with_pieces=false}`; no `content` → empty array; `tokenize_mixed` (`server-common.cpp:1090`): a string tokenizes with `add_special`; an array's first element of any type consumes `add_special`, later strings never get it, integers pass through as ids; `with_pieces` → `{"id", "piece"}` with the piece as a string when valid UTF-8, else an array of byte values | Per request | `routes.rs` `handle_tokenize`; `add_special` prepends the model's BOS token when it has one |
//! | `server-context.cpp:7716-7726` `post_detokenize` | Body `{tokens}` → `{"content": tokens_to_str(...)}`; no `tokens` → empty string; `tokens_to_str` (`server-common.cpp:1973-1980`) concatenates per-token pieces, special tokens rendered as text | Per request | `routes.rs` `handle_detokenize`, one `decode_token_bytes(id, false)` per id; ids outside the vocabulary contribute nothing |
//! | `server-context.cpp:7648-7659` `post_apply_template` | Body is an OpenAI chat request; `oaicompat_chat_params_parse` renders the template and `data.at("prompt")` is the rendered string with special tokens as text (`server-common.cpp:1766`) | Per request | `routes.rs` `handle_apply_template`: `dialect.render` + `RenderedChatPrompt::joined_text`. Declared delta: the fork renders through jinja plus its session handling (echo, media markers); fwe renders through its chat dialect |
//! | `server.cpp:215` `:244-246` route registrations | `GET /metrics`, `POST /tokenize`, `POST /detokenize`, `POST /apply-template`, behind the same API-key middleware as the other endpoints | Server setup | `routes.rs` `is_api_route` + match arms |
//!
//! Declared deltas beyond the rows above: fwe has no sleeping-queue cached-metrics path
//! (the fork's fast path when `queue_tasks.is_sleeping()`); a wrong-typed optional field
//! (for example `"add_special": "yes"` on `/tokenize`) falls back to its default and
//! answers 200 in the fork's loose JSON parsing, while fwe rejects the body with
//! `400 invalid_request_error`; the `bench.py`
//! query for `llamacpp:kv_cache_usage_ratio` comes back empty against the fork too, which
//! emits no such metric.
//!
//! When the model was loaded with `--expert-store`, ten `fwe_expert_store_*` series follow
//! the fork's: seven counters for what the bank did (lookups, hits, records and bytes read,
//! evictions, snapshot-restored records, snapshot saves) and three gauges for its shape
//! (slots, resident records, bytes), formatted as exact `u64` decimal integers so multi-GiB
//! byte totals never round to six digits. Without the store, none of them render, and the
//! output is byte-identical to a run without one.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::glm5_expert_store::ExpertStoreStats;

/// A count/steps/time triple (`server_metrics::bucket`).
#[derive(Debug, Default, Clone, PartialEq)]
struct Bucket {
    count: u64,
    /// Decode steps; for prompts this equals the token count, for predictions it excludes
    /// the first token (its logits came from the prompt batch).
    steps: u64,
    /// Microseconds.
    time: u64,
}

impl Bucket {
    fn add(&mut self, n: u64, n_steps: u64, t_us: u64) {
        self.count = self.count.saturating_add(n);
        self.steps = self.steps.saturating_add(n_steps);
        self.time = self.time.saturating_add(t_us);
    }

    fn n_per_second(&self) -> f64 {
        if self.time > 0 {
            self.steps as f64 / self.time as f64 * 1e6
        } else {
            0.0
        }
    }
}

/// One open wall-time window over processed prompt tokens (`t_prompt_start` +
/// `n_prompt_queued`, `server-context.cpp:1362-1364`): the first queue opens it at the
/// decode batch's start, later queues join it, and a flush adds the whole window to the
/// prompt accounting and closes it.
#[derive(Debug, Clone, PartialEq)]
struct PromptWindow {
    started: Instant,
    tokens: u64,
}

/// Cumulative and per-scrape-window server metrics, field-for-field the fork's
/// `server_metrics` (`server-common.h:540`).
#[derive(Debug, Default, Clone, PartialEq)]
pub(super) struct MetricsState {
    /// µs since epoch when the server started; rendered as `Process-Start-Time-Unix`.
    t_start: u64,
    prompt_bucket: Bucket,
    predict_bucket: Bucket,
    prompt: Bucket,
    predict: Bucket,
    n_prompt_cached: u64,
    n_tokens_max: u64,
    n_decode: u64,
    n_busy_slots: u64,
    n_draft_tokens: u64,
    n_draft_accepted: u64,
    n_draft_verif_steps: u64,
    n_accepted_per_pos: Vec<u64>,
    /// The open global prompt wall-time window (`t_prompt_start` + `n_prompt_queued`).
    prompt_window: Option<PromptWindow>,
    /// What the model's expert store bank did so far, or `None` without `--expert-store`.
    /// Replaced, never summed: the stats are the bank's own cumulative counts, and every
    /// drain hands over the freshest view of them.
    expert_store: Option<ExpertStoreStats>,
}

impl MetricsState {
    /// Records the server start time. Called once, before the listener binds.
    pub(super) fn init(&mut self) {
        self.t_start = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_micros() as u64);
    }

    /// The start time the `Process-Start-Time-Unix` header carries (µs since epoch).
    pub(super) fn process_start_unix_us(&self) -> u64 {
        self.t_start
    }

    /// Adds one successful step's trunk forwards to the decode accounting
    /// (`metrics_post_decode`): `delta` ubatches, `busy` processing conversations per
    /// ubatch, and the largest sequence length observed.
    pub(super) fn record_ubatch(&mut self, delta: u64, busy: u64, seq_len_max: u64) {
        self.n_decode += delta;
        self.n_busy_slots += delta.saturating_mul(busy);
        self.n_tokens_max = self.n_tokens_max.max(seq_len_max);
    }

    /// Queues processed prompt tokens into the global wall-time window
    /// (`metrics_queue_prompt`, `server-context.cpp:6302-6311`): the first queue opens
    /// the window at `started` (the fork backdates it to the decode batch's start), a
    /// zero count queues nothing, later queues join the open one.
    pub(super) fn queue_prompt(&mut self, tokens: u64, started: Instant) {
        if tokens == 0 {
            return;
        }
        match &mut self.prompt_window {
            Some(window) => {
                window.started = window.started.min(started);
                window.tokens += tokens;
            }
            None => self.prompt_window = Some(PromptWindow { started, tokens }),
        }
    }

    /// Closes the open window at `at` right now, the way the fork's flush point does
    /// (`metrics_flush_prompt` after the ubatch with output,
    /// `server-context.cpp:6351-6354`): the fork flushes whenever any token in the
    /// ubatch asked for output, which is every ubatch carrying a decoding request's
    /// sampled token, so the window never stays open across another step and a later
    /// step in the same drain has no open window to extend with its own wall time.
    pub(super) fn request_prompt_flush(&mut self, at: Instant) {
        if let Some(window) = self.prompt_window.take() {
            self.add_prompt_window(
                window.tokens,
                at.saturating_duration_since(window.started).as_micros() as u64,
            );
        }
    }

    /// Adds one request's reused-token count (`metrics.add_prompt_cached`,
    /// `server-context.cpp:5414`).
    pub(super) fn record_prompt_cached(&mut self, cached: u64) {
        self.n_prompt_cached += cached;
    }

    /// Replaces the expert store's accounting with the freshest view of it (`None` without
    /// `--expert-store`).
    pub(super) fn set_expert_store(&mut self, expert_store: Option<ExpertStoreStats>) {
        self.expert_store = expert_store;
    }

    /// Whether a prompt wall-time window is still open: a step with a trunk forward
    /// closes the window it queued at its own end, so an open window at a drain
    /// means a queue outlived its step.
    #[cfg(test)]
    pub(super) fn has_open_prompt_window(&self) -> bool {
        self.prompt_window.is_some()
    }

    /// Adds one closed window's tokens and wall time to the prompt accounting
    /// (`metrics.add_prompt`).
    fn add_prompt_window(&mut self, tokens: u64, t_us: u64) {
        self.prompt.add(tokens, tokens, t_us);
        self.prompt_bucket.add(tokens, tokens, t_us);
    }

    /// Closes a window still open when everything went idle (`metrics_flush_idle`,
    /// `server-context.cpp:6369-6376`): the queued tokens and the window's wall time
    /// join the prompt accounting, measured to now. A step with a trunk forward
    /// closes its window at its own end through [`MetricsState::request_prompt_flush`],
    /// so this only fires for a queue that never saw one. Called after every worker
    /// drain.
    pub(super) fn settle_prompt_window(&mut self, all_idle: bool) {
        if all_idle && let Some(window) = self.prompt_window.take() {
            self.add_prompt_window(
                window.tokens,
                Instant::now()
                    .saturating_duration_since(window.started)
                    .as_micros() as u64,
            );
        }
    }

    /// Adds one retired request's prediction and speculative figures
    /// (`metrics_on_prediction`): the fork counts them on every release that
    /// produced at least one token, engine errors included.
    pub(super) fn add_prediction(
        &mut self,
        n_gen: u64,
        t_us: u64,
        draft_tokens: u64,
        draft_accepted: u64,
        verif_steps: u64,
        accepted_per_pos: &[u64],
    ) {
        // The first generated token's logits come from the prompt batch, so the step
        // count excludes it.
        let steps = n_gen.saturating_sub(1);
        self.predict.add(n_gen, steps, t_us);
        self.predict_bucket.add(n_gen, steps, t_us);
        self.n_draft_tokens = self.n_draft_tokens.saturating_add(draft_tokens);
        self.n_draft_accepted = self.n_draft_accepted.saturating_add(draft_accepted);
        self.n_draft_verif_steps = self.n_draft_verif_steps.saturating_add(verif_steps);
        if self.n_accepted_per_pos.len() < accepted_per_pos.len() {
            self.n_accepted_per_pos.resize(accepted_per_pos.len(), 0);
        }
        for (dst, &src) in self.n_accepted_per_pos.iter_mut().zip(accepted_per_pos) {
            *dst = dst.saturating_add(src);
        }
    }

    /// Clears the two rate buckets; the gauges are then averages over the window between
    /// two scrapes (`reset_bucket`).
    fn reset_bucket(&mut self) {
        self.prompt_bucket = Bucket::default();
        self.predict_bucket = Bucket::default();
    }

    /// Merges a worker's accumulated delta into the shared state.
    pub(super) fn merge(&mut self, mut other: MetricsState) {
        self.prompt = add_buckets(&self.prompt, &other.prompt);
        self.predict = add_buckets(&self.predict, &other.predict);
        self.prompt_bucket = add_buckets(&self.prompt_bucket, &other.prompt_bucket);
        self.predict_bucket = add_buckets(&self.predict_bucket, &other.predict_bucket);
        self.n_prompt_cached += other.n_prompt_cached;
        self.n_tokens_max = self.n_tokens_max.max(other.n_tokens_max);
        self.n_decode += other.n_decode;
        self.n_busy_slots += other.n_busy_slots;
        self.n_draft_tokens += other.n_draft_tokens;
        self.n_draft_accepted += other.n_draft_accepted;
        self.n_draft_verif_steps += other.n_draft_verif_steps;
        if self.n_accepted_per_pos.len() < other.n_accepted_per_pos.len() {
            let extra = other.n_accepted_per_pos.len() - self.n_accepted_per_pos.len();
            self.n_accepted_per_pos
                .extend(std::iter::repeat_n(0, extra));
        }
        for (dst, &src) in self
            .n_accepted_per_pos
            .iter_mut()
            .zip(other.n_accepted_per_pos.iter())
        {
            *dst += src;
        }
        // A window still open in the delta joins the open one here, so its queued
        // tokens keep their earliest start; closed windows are already part of the
        // prompt buckets above.
        match (&mut self.prompt_window, other.prompt_window.take()) {
            (Some(window), Some(incoming)) => {
                window.started = window.started.min(incoming.started);
                window.tokens += incoming.tokens;
            }
            (None, Some(incoming)) => self.prompt_window = Some(incoming),
            (Some(_), None) | (None, None) => {}
        }
        // The bank's own counts are cumulative since it was opened: the freshest view wins.
        if other.expert_store.is_some() {
            self.expert_store = other.expert_store;
        }
    }

    /// Renders the Prometheus text exposition and then clears the rate buckets, so the
    /// gauges average over the window between two scrapes.
    pub(super) fn render_and_reset_bucket(&mut self, n_processing: u64, n_deferred: u64) -> String {
        let counters = [
            (
                "prompt_tokens_total",
                "Number of prompt tokens processed, excluding cached tokens",
                (self.prompt.count as f64).fmt_g6(),
            ),
            (
                "prompt_tokens_cached_total",
                "Number of prompt tokens reused from the cache",
                (self.n_prompt_cached as f64).fmt_g6(),
            ),
            (
                "prompt_seconds_total",
                "Total time spent processing prompts",
                (self.prompt.time as f64 / 1e6).fmt_g6(),
            ),
            (
                "tokens_predicted_total",
                "Number of generation tokens processed",
                (self.predict.count as f64).fmt_g6(),
            ),
            (
                "tokens_predicted_seconds_total",
                "Total time spent generating tokens",
                (self.predict.time as f64 / 1e6).fmt_g6(),
            ),
            (
                "n_decode_total",
                "Total number of llama_decode() calls, excluding speculative decoding and multimodal decoding",
                (self.n_decode as f64).fmt_g6(),
            ),
            (
                "n_tokens_max",
                "Largest observed sequence length (prompt + generation)",
                (self.n_tokens_max as f64).fmt_g6(),
            ),
            (
                "spec_decode_num_draft_tokens_total",
                "Speculative: Total draft tokens generated",
                (self.n_draft_tokens as f64).fmt_g6(),
            ),
            (
                "spec_decode_num_accepted_tokens_total",
                "Speculative: Total draft tokens accepted by the target model",
                (self.n_draft_accepted as f64).fmt_g6(),
            ),
            (
                "spec_decode_num_drafts_total",
                "Speculative: Total speculative decoding verification steps",
                (self.n_draft_verif_steps as f64).fmt_g6(),
            ),
        ];
        let gauges = [
            (
                "prompt_tokens_seconds",
                "Average prompt throughput in tokens/s",
                self.prompt_bucket.n_per_second().fmt_g6(),
            ),
            (
                "predicted_tokens_seconds",
                "Average generation throughput in tokens/s",
                self.predict_bucket.n_per_second().fmt_g6(),
            ),
            (
                "requests_processing",
                "Number of requests processing",
                (n_processing as f64).fmt_g6(),
            ),
            (
                "requests_deferred",
                "Number of requests deferred",
                (n_deferred as f64).fmt_g6(),
            ),
            (
                "n_busy_slots_per_decode",
                "Average number of busy slots per llama_decode() call",
                (self.n_busy_slots as f64 / (self.n_decode as f64).max(1.0)).fmt_g6(),
            ),
        ];

        let mut out = String::new();
        for (name, desc, value) in counters {
            out.push_str(&format!(
                "# HELP llamacpp:{name} {desc}\n# TYPE llamacpp:{name} counter\nllamacpp:{name} {value}\n"
            ));
        }
        for (name, desc, value) in gauges {
            out.push_str(&format!(
                "# HELP llamacpp:{name} {desc}\n# TYPE llamacpp:{name} gauge\nllamacpp:{name} {value}\n"
            ));
        }
        if !self.n_accepted_per_pos.is_empty() {
            out.push_str(
                "# HELP llamacpp:spec_decode_num_accepted_tokens_per_pos_total \
                 Accepted tokens per draft position\n\
                 # TYPE llamacpp:spec_decode_num_accepted_tokens_per_pos_total counter\n",
            );
            for (i, &n) in self.n_accepted_per_pos.iter().enumerate() {
                out.push_str(&format!(
                    "llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position=\"{i}\"}} {n}\n"
                ));
            }
        }
        if let Some(es) = &self.expert_store {
            let counters = [
                (
                    "fwe_expert_store_lookups_total",
                    "Expert store: distinct experts selected across all bank lookups",
                    es.lookups,
                ),
                (
                    "fwe_expert_store_hits_total",
                    "Expert store: selected experts whose records were resident in the bank",
                    es.hits,
                ),
                (
                    "fwe_expert_store_records_read_total",
                    "Expert store: records read into the bank",
                    es.records_read,
                ),
                (
                    "fwe_expert_store_bytes_read_total",
                    "Expert store: bytes read into the bank",
                    es.bytes_read,
                ),
                (
                    "fwe_expert_store_evictions_total",
                    "Expert store: records whose slots the bank gave to other experts",
                    es.evictions,
                ),
                (
                    "fwe_expert_store_snapshot_restored_records_total",
                    "Expert store: records restored from the cache snapshot at startup",
                    es.snapshot_restored_records,
                ),
                (
                    "fwe_expert_store_snapshot_saves_total",
                    "Expert store: cache snapshots written",
                    es.snapshot_saves,
                ),
                (
                    "fwe_expert_store_valve_releases_total",
                    "Expert store: memory valve batches of slots released",
                    es.valve_releases,
                ),
                (
                    "fwe_expert_store_valve_rearms_total",
                    "Expert store: memory valve batches of released slots re-armed",
                    es.valve_rearms,
                ),
            ];
            for (name, desc, value) in counters {
                out.push_str(&format!(
                    "# HELP {name} {desc}\n# TYPE {name} counter\n{name} {value}\n"
                ));
            }
            let gauges = [
                (
                    "fwe_expert_store_bank_slots",
                    "Expert store: bank slots in total",
                    es.slots.iter().map(|&slots| u64::from(slots)).sum::<u64>(),
                ),
                (
                    "fwe_expert_store_bank_resident_records",
                    "Expert store: bank slots currently holding a landed record",
                    es.resident_records,
                ),
                (
                    "fwe_expert_store_bank_bytes",
                    "Expert store: bytes of bank records",
                    es.bytes,
                ),
                (
                    "fwe_expert_store_bank_parked_slots",
                    "Expert store: bank slots the memory valve has released and not re-armed",
                    es.bank_parked_slots,
                ),
            ];
            for (name, desc, value) in gauges {
                out.push_str(&format!(
                    "# HELP {name} {desc}\n# TYPE {name} gauge\n{name} {value}\n"
                ));
            }
        }
        self.reset_bucket();
        out
    }
}

fn add_buckets(a: &Bucket, b: &Bucket) -> Bucket {
    Bucket {
        count: a.count.saturating_add(b.count),
        steps: a.steps.saturating_add(b.steps),
        time: a.time.saturating_add(b.time),
    }
}

/// Formats like C++ `std::stringstream << double` (default precision 6, `%g` semantics):
/// six significant digits, trailing zeros stripped, exponent notation outside
/// `[1e-4, 1e6)`. Metric values go through this so scrapes read the same bytes as the
/// fork's.
trait FmtG6 {
    fn fmt_g6(self) -> String;
}

impl FmtG6 for f64 {
    fn fmt_g6(self) -> String {
        if self == 0.0 {
            return if self.is_sign_negative() {
                "-0".to_owned()
            } else {
                "0".to_owned()
            };
        }
        let sign = if self < 0.0 { "-" } else { "" };
        let abs = self.abs();
        // Round to six significant digits and read the resulting decimal exponent. The
        // `{:.5e}` output is always `<mantissa>e<sign><digits>`, so the fallbacks below
        // only guard the invariant, never a real input.
        let sci = format!("{abs:.5e}");
        let Some((mantissa, exp_text)) = sci.split_once('e') else {
            return format!("{sign}{sci}");
        };
        let Ok(exp) = exp_text.parse::<i32>() else {
            return format!("{sign}{sci}");
        };
        if !(-4..6).contains(&exp) {
            // Exponent form: `e+06`, at least two exponent digits.
            let mantissa = strip_trailing_zeros(mantissa);
            format!(
                "{sign}{mantissa}e{}{:02}",
                if exp < 0 { "-" } else { "+" },
                exp.abs()
            )
        } else {
            // Fixed form: `6 - 1 - exp` fractional digits, then strip trailing zeros.
            let decimals = (5 - exp).max(0) as usize;
            let fixed = format!("{abs:.decimals$}");
            let fixed = strip_trailing_zeros(&fixed);
            format!("{sign}{fixed}")
        }
    }
}

/// Removes trailing zeros and a trailing decimal point (`1.230000` → `1.23`).
fn strip_trailing_zeros(s: &str) -> &str {
    if !s.contains('.') {
        return s;
    }
    s.trim_end_matches('0').trim_end_matches('.')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g6_formatting_matches_cpp_default_precision_six() {
        // (value, C++ `std::stringstream << value` output)
        let cases: &[(f64, &str)] = &[
            (0.0, "0"),
            (1.0, "1"),
            (12.0, "12"),
            (100.0, "100"),
            (0.5, "0.5"),
            (1234.5678, "1234.57"),
            (123456.0, "123456"),
            (1234567.0, "1.23457e+06"),
            (654321.0, "654321"),
            (6543210.0, "6.54321e+06"),
            (999999.5, "1e+06"),
            (1000000.0, "1e+06"),
            (0.0001, "0.0001"),
            (0.000123456, "0.000123456"),
            (0.0000123456, "1.23456e-05"),
            (0.00001, "1e-05"),
            (1e-7, "1e-07"),
            (2.5, "2.5"),
            (-3.5, "-3.5"),
        ];
        for (value, expected) in cases {
            assert_eq!(&value.fmt_g6(), expected, "value {value}");
        }
    }

    #[test]
    fn bucket_rate_is_steps_over_time_in_tokens_per_second() {
        let mut b = Bucket::default();
        assert_eq!(b.n_per_second(), 0.0);
        b.add(100, 100, 1_000_000);
        assert_eq!(b.n_per_second(), 100.0);
        b.add(50, 49, 1_000_000);
        assert_eq!(b.n_per_second(), 74.5);
    }

    #[test]
    fn render_matches_the_fork_names_types_and_help_lines_byte_for_byte() {
        let mut m = MetricsState::default();
        m.init();
        m.record_prompt_cached(4);
        m.add_prompt_window(10, 500_000);
        m.n_decode = 3;
        m.n_busy_slots = 5;
        m.n_tokens_max = 128;
        m.add_prediction(7, 600_000, 12, 8, 3, &[4, 3, 1]);
        let text = m.render_and_reset_bucket(2, 0);

        let expected = concat!(
            "# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed, excluding cached tokens\n",
            "# TYPE llamacpp:prompt_tokens_total counter\n",
            "llamacpp:prompt_tokens_total 10\n",
            "# HELP llamacpp:prompt_tokens_cached_total Number of prompt tokens reused from the cache\n",
            "# TYPE llamacpp:prompt_tokens_cached_total counter\n",
            "llamacpp:prompt_tokens_cached_total 4\n",
            "# HELP llamacpp:prompt_seconds_total Total time spent processing prompts\n",
            "# TYPE llamacpp:prompt_seconds_total counter\n",
            "llamacpp:prompt_seconds_total 0.5\n",
            "# HELP llamacpp:tokens_predicted_total Number of generation tokens processed\n",
            "# TYPE llamacpp:tokens_predicted_total counter\n",
            "llamacpp:tokens_predicted_total 7\n",
            "# HELP llamacpp:tokens_predicted_seconds_total Total time spent generating tokens\n",
            "# TYPE llamacpp:tokens_predicted_seconds_total counter\n",
            "llamacpp:tokens_predicted_seconds_total 0.6\n",
            "# HELP llamacpp:n_decode_total Total number of llama_decode() calls, excluding speculative decoding and multimodal decoding\n",
            "# TYPE llamacpp:n_decode_total counter\n",
            "llamacpp:n_decode_total 3\n",
            "# HELP llamacpp:n_tokens_max Largest observed sequence length (prompt + generation)\n",
            "# TYPE llamacpp:n_tokens_max counter\n",
            "llamacpp:n_tokens_max 128\n",
            "# HELP llamacpp:spec_decode_num_draft_tokens_total Speculative: Total draft tokens generated\n",
            "# TYPE llamacpp:spec_decode_num_draft_tokens_total counter\n",
            "llamacpp:spec_decode_num_draft_tokens_total 12\n",
            "# HELP llamacpp:spec_decode_num_accepted_tokens_total Speculative: Total draft tokens accepted by the target model\n",
            "# TYPE llamacpp:spec_decode_num_accepted_tokens_total counter\n",
            "llamacpp:spec_decode_num_accepted_tokens_total 8\n",
            "# HELP llamacpp:spec_decode_num_drafts_total Speculative: Total speculative decoding verification steps\n",
            "# TYPE llamacpp:spec_decode_num_drafts_total counter\n",
            "llamacpp:spec_decode_num_drafts_total 3\n",
            "# HELP llamacpp:prompt_tokens_seconds Average prompt throughput in tokens/s\n",
            "# TYPE llamacpp:prompt_tokens_seconds gauge\n",
            "llamacpp:prompt_tokens_seconds 20\n",
            "# HELP llamacpp:predicted_tokens_seconds Average generation throughput in tokens/s\n",
            "# TYPE llamacpp:predicted_tokens_seconds gauge\n",
            "llamacpp:predicted_tokens_seconds 10\n",
            "# HELP llamacpp:requests_processing Number of requests processing\n",
            "# TYPE llamacpp:requests_processing gauge\n",
            "llamacpp:requests_processing 2\n",
            "# HELP llamacpp:requests_deferred Number of requests deferred\n",
            "# TYPE llamacpp:requests_deferred gauge\n",
            "llamacpp:requests_deferred 0\n",
            "# HELP llamacpp:n_busy_slots_per_decode Average number of busy slots per llama_decode() call\n",
            "# TYPE llamacpp:n_busy_slots_per_decode gauge\n",
            "llamacpp:n_busy_slots_per_decode 1.66667\n",
            "# HELP llamacpp:spec_decode_num_accepted_tokens_per_pos_total Accepted tokens per draft position\n",
            "# TYPE llamacpp:spec_decode_num_accepted_tokens_per_pos_total counter\n",
            "llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"0\"} 4\n",
            "llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"1\"} 3\n",
            "llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"2\"} 1\n",
        );
        assert_eq!(text, expected);
    }

    #[test]
    fn render_omits_the_per_position_series_until_a_speculative_round_runs() {
        let mut m = MetricsState::default();
        let text = m.render_and_reset_bucket(0, 0);
        assert!(
            !text.contains("spec_decode_num_accepted_tokens_per_pos_total{"),
            "no labeled series before any draft round: {text}"
        );
        // With no decode yet the busy-slot gauge divides by max(1, n_decode), not by zero,
        // and the empty rate buckets render zeros, not NaN.
        assert!(
            text.contains("llamacpp:n_busy_slots_per_decode 0\n"),
            "zero decodes render a zero gauge, not NaN: {text}"
        );
        assert!(
            text.contains("llamacpp:prompt_tokens_seconds 0\n"),
            "an empty rate bucket renders zero, not NaN: {text}"
        );

        m.add_prediction(2, 1, 1, 1, 1, &[1]);
        let text = m.render_and_reset_bucket(0, 0);
        assert!(text.contains("position=\"0\"} 1\n"));
    }

    #[test]
    fn render_resets_the_rate_buckets_but_keeps_the_cumulative_counters() {
        let mut m = MetricsState::default();
        m.add_prompt_window(10, 500_000);
        m.add_prediction(7, 600_000, 0, 0, 0, &[]);
        let first = m.render_and_reset_bucket(0, 0);
        assert!(first.contains("llamacpp:prompt_tokens_seconds 20\n"));
        assert!(first.contains("llamacpp:prompt_tokens_total 10\n"));

        let second = m.render_and_reset_bucket(0, 0);
        assert!(second.contains("llamacpp:prompt_tokens_seconds 0\n"));
        assert!(second.contains("llamacpp:predicted_tokens_seconds 0\n"));
        assert!(second.contains("llamacpp:prompt_tokens_total 10\n"));
        assert!(second.contains("llamacpp:tokens_predicted_total 7\n"));
    }

    #[test]
    fn merge_adds_buckets_counters_and_widens_the_position_series() {
        let mut base = MetricsState::default();
        base.add_prompt_window(10, 1_000_000);
        base.n_decode = 5;
        base.n_busy_slots = 6;
        base.n_tokens_max = 100;
        base.add_prediction(4, 500_000, 3, 2, 1, &[1, 1]);

        let mut delta = MetricsState::default();
        delta.add_prompt_window(7, 500_000);
        delta.n_decode = 2;
        delta.n_busy_slots = 3;
        delta.n_tokens_max = 250;
        delta.add_prediction(3, 250_000, 2, 2, 1, &[1, 1, 1]);

        base.merge(delta);
        assert_eq!(base.prompt.count, 17);
        assert_eq!(base.prompt.time, 1_500_000);
        assert_eq!(base.n_decode, 7);
        assert_eq!(base.n_busy_slots, 9);
        assert_eq!(base.n_tokens_max, 250);
        assert_eq!(base.predict.count, 7);
        assert_eq!(base.n_draft_tokens, 5);
        assert_eq!(base.n_draft_accepted, 4);
        assert_eq!(base.n_draft_verif_steps, 2);
        assert_eq!(base.n_accepted_per_pos, vec![2, 2, 1]);
        // The predict bucket merges with the prompt one, so the throughput gauge
        // keeps working across drains: five steps over 750 ms renders 6.66667.
        let text = base.render_and_reset_bucket(0, 0);
        let rate = text
            .lines()
            .find_map(|line| line.strip_prefix("llamacpp:predicted_tokens_seconds "))
            .unwrap_or("missing");
        assert_eq!(
            rate, "6.66667",
            "the merged predict bucket drives the throughput gauge:\n{text}"
        );
    }

    #[test]
    fn prompt_window_closes_at_the_flush_and_at_idle_with_exact_times()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut m = MetricsState::default();
        let t0 = Instant::now();
        // A decoding step flushes before any prompt tokens are queued: nothing is
        // open, so nothing is added.
        m.request_prompt_flush(t0 + std::time::Duration::from_millis(10));
        assert_eq!(m.prompt.count, 0);
        assert!(m.prompt_window.is_none());

        // The prefilling conversation steps first: its queue opens the window and its
        // own flush closes it at the step's end, with the exact queued span.
        m.queue_prompt(3, t0);
        m.request_prompt_flush(t0 + std::time::Duration::from_millis(100));
        assert_eq!(m.prompt.count, 3);
        assert_eq!(
            m.prompt.time, 100_000,
            "the window spans the queuing step exactly"
        );
        assert!(m.prompt_window.is_none());

        // A decoding conversation steps after it in the same drain: no window is
        // open, so the decode step's wall time cannot join the closed one.
        m.request_prompt_flush(t0 + std::time::Duration::from_millis(150));
        assert_eq!(m.prompt.count, 3);
        assert_eq!(m.prompt.time, 100_000);

        // The other order — a decode step, then the prefill step — accounts only the
        // prefill's own span too.
        m.queue_prompt(4, t0 + std::time::Duration::from_millis(200));
        m.request_prompt_flush(t0 + std::time::Duration::from_millis(350));
        assert_eq!(m.prompt.count, 7);
        assert_eq!(
            m.prompt.time, 250_000,
            "each window spans its own step exactly"
        );

        // A queue that never sees a flush still settles when everything goes idle
        // (`metrics_flush_idle`), measured to the settle call.
        m.queue_prompt(5, Instant::now() - std::time::Duration::from_millis(2));
        m.settle_prompt_window(true);
        assert_eq!(m.prompt.count, 12);
        assert!(
            m.prompt.time > 250_000,
            "the idle settle adds the open window's elapsed time: {}",
            m.prompt.time
        );
        assert!(m.prompt_window.is_none());

        // Nothing is idle and no window is open: nothing to settle.
        m.settle_prompt_window(false);
        assert_eq!(m.prompt.count, 12);

        // A window outliving its step waits for idle: a busy drain must not close
        // it, and the idle settle then adds the elapsed span.
        m.queue_prompt(1, t0 + std::time::Duration::from_millis(400));
        m.settle_prompt_window(false);
        assert_eq!(
            m.prompt.count, 12,
            "a busy drain leaves the open window alone"
        );
        assert!(
            m.prompt_window.is_some(),
            "the open window survives a busy drain"
        );
        m.settle_prompt_window(true);
        assert_eq!(m.prompt.count, 13, "the idle settle closes it");
        assert!(m.prompt_window.is_none());

        // A zero-token queue opens no window, so a prefill step that processed
        // nothing adds no wall time.
        m.queue_prompt(0, t0);
        assert!(
            m.prompt_window.is_none(),
            "a zero-token queue opens no window"
        );
        Ok(())
    }

    fn expert_store_stats() -> ExpertStoreStats {
        ExpertStoreStats {
            layers: 42,
            slots: vec![233, 4, 10],
            bytes: 81_788_928_017,
            compared: 43,
            runs: 9,
            records_read: 120,
            evictions: 7,
            lookups: 1_000_003,
            hits: 240,
            bytes_read: 1_048_576,
            resident_records: 100,
            snapshot_restored_records: 88,
            snapshot_saves: 2,
            bank_parked_slots: 5,
            valve_releases: 3,
            valve_rearms: 1,
        }
    }

    #[test]
    fn without_an_expert_store_the_render_has_no_expert_series() {
        let mut m = MetricsState::default();
        m.init();
        m.add_prompt_window(10, 500_000);
        let text = m.render_and_reset_bucket(0, 0);
        assert!(
            !text.contains("fwe_expert_store"),
            "no expert series without the store: {text}"
        );
    }

    #[test]
    fn with_an_expert_store_the_render_appends_the_thirteen_expert_series()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut m = MetricsState::default();
        m.init();
        m.set_expert_store(Some(expert_store_stats()));
        let text = m.render_and_reset_bucket(0, 0);
        let expected = concat!(
            "# HELP fwe_expert_store_lookups_total Expert store: distinct experts selected across all bank lookups\n",
            "# TYPE fwe_expert_store_lookups_total counter\n",
            "fwe_expert_store_lookups_total 1000003\n",
            "# HELP fwe_expert_store_hits_total Expert store: selected experts whose records were resident in the bank\n",
            "# TYPE fwe_expert_store_hits_total counter\n",
            "fwe_expert_store_hits_total 240\n",
            "# HELP fwe_expert_store_records_read_total Expert store: records read into the bank\n",
            "# TYPE fwe_expert_store_records_read_total counter\n",
            "fwe_expert_store_records_read_total 120\n",
            "# HELP fwe_expert_store_bytes_read_total Expert store: bytes read into the bank\n",
            "# TYPE fwe_expert_store_bytes_read_total counter\n",
            "fwe_expert_store_bytes_read_total 1048576\n",
            "# HELP fwe_expert_store_evictions_total Expert store: records whose slots the bank gave to other experts\n",
            "# TYPE fwe_expert_store_evictions_total counter\n",
            "fwe_expert_store_evictions_total 7\n",
            "# HELP fwe_expert_store_snapshot_restored_records_total Expert store: records restored from the cache snapshot at startup\n",
            "# TYPE fwe_expert_store_snapshot_restored_records_total counter\n",
            "fwe_expert_store_snapshot_restored_records_total 88\n",
            "# HELP fwe_expert_store_snapshot_saves_total Expert store: cache snapshots written\n",
            "# TYPE fwe_expert_store_snapshot_saves_total counter\n",
            "fwe_expert_store_snapshot_saves_total 2\n",
            "# HELP fwe_expert_store_valve_releases_total Expert store: memory valve batches of slots released\n",
            "# TYPE fwe_expert_store_valve_releases_total counter\n",
            "fwe_expert_store_valve_releases_total 3\n",
            "# HELP fwe_expert_store_valve_rearms_total Expert store: memory valve batches of released slots re-armed\n",
            "# TYPE fwe_expert_store_valve_rearms_total counter\n",
            "fwe_expert_store_valve_rearms_total 1\n",
            "# HELP fwe_expert_store_bank_slots Expert store: bank slots in total\n",
            "# TYPE fwe_expert_store_bank_slots gauge\n",
            "fwe_expert_store_bank_slots 247\n",
            "# HELP fwe_expert_store_bank_resident_records Expert store: bank slots currently holding a landed record\n",
            "# TYPE fwe_expert_store_bank_resident_records gauge\n",
            "fwe_expert_store_bank_resident_records 100\n",
            "# HELP fwe_expert_store_bank_bytes Expert store: bytes of bank records\n",
            "# TYPE fwe_expert_store_bank_bytes gauge\n",
            "fwe_expert_store_bank_bytes 81788928017\n",
            "# HELP fwe_expert_store_bank_parked_slots Expert store: bank slots the memory valve has released and not re-armed\n",
            "# TYPE fwe_expert_store_bank_parked_slots gauge\n",
            "fwe_expert_store_bank_parked_slots 5\n",
        );
        assert!(
            text.contains(expected),
            "the thirteen expert series follow the fork's:\n{text}"
        );
        // The fork's series still render first.
        let fork_at = text
            .find("llamacpp:prompt_tokens_total")
            .ok_or("the fork's series are missing")?;
        let expert_at = text
            .find("fwe_expert_store_lookups_total")
            .ok_or("the expert series are missing")?;
        assert!(fork_at < expert_at, "the fork's series come first:\n{text}");
        Ok(())
    }

    #[test]
    fn merge_replaces_the_expert_store_with_the_freshest_view() {
        let mut base = MetricsState::default();
        base.set_expert_store(Some(expert_store_stats()));
        let mut delta = MetricsState::default();
        delta.set_expert_store(None);
        base.merge(delta);
        assert!(base.expert_store.is_some(), "an empty delta keeps the view");

        let mut newer = expert_store_stats();
        newer.lookups = 2_000;
        newer.snapshot_saves = 3;
        let mut delta = MetricsState::default();
        delta.set_expert_store(Some(newer));
        base.merge(delta);
        assert_eq!(base.expert_store.as_ref().map(|es| es.lookups), Some(2_000));
        assert_eq!(
            base.expert_store.as_ref().map(|es| es.snapshot_saves),
            Some(3)
        );
    }

    #[test]
    fn merge_joins_open_prompt_windows_and_keeps_the_earliest_start() {
        let t0 = Instant::now();
        let mut base = MetricsState::default();
        base.queue_prompt(10, t0 - std::time::Duration::from_millis(5));
        let mut delta = MetricsState::default();
        delta.queue_prompt(6, t0);
        base.merge(delta);
        assert_eq!(
            base.prompt_window.as_ref().map(|window| window.tokens),
            Some(16),
            "the merged window stays open"
        );
        assert_eq!(
            base.prompt_window.as_ref().map(|window| window.started),
            Some(t0 - std::time::Duration::from_millis(5)),
            "the earliest start wins"
        );

        // Closed windows are already part of the prompt buckets and sum across the
        // merge; no open window remains.
        let mut base = MetricsState::default();
        base.queue_prompt(3, t0);
        base.request_prompt_flush(t0 + std::time::Duration::from_millis(40));
        let mut delta = MetricsState::default();
        delta.queue_prompt(4, t0);
        delta.request_prompt_flush(t0 + std::time::Duration::from_millis(60));
        base.merge(delta);
        assert!(base.prompt_window.is_none(), "no open window remains");
        assert_eq!(base.prompt.count, 7);
        assert_eq!(base.prompt.time, 100_000, "closed windows sum exactly");
    }
}
