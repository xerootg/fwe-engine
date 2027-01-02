//! Pure-Rust OpenAI-compatible HTTP/1.1 inference server (`fwe serve`).
//!
//! Zero extra HTTP framework dependencies: uses bounded `std::net::TcpListener` I/O,
//! main-thread execution of `--parallel N` interleaved conversations (pinning CUDA context
//! ownership cleanly without `unsafe`),
//! concurrent non-blocking health/model/props/static routes, exact multi-turn prompt prefix
//! KV+GDN cache reuse, Qwen3.8 ChatML + `<think>` + tool calling, SSE streaming, and lossless
//! MTP + n-gram speculative decoding.

use std::cmp::Reverse;
use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{self, Read};
use std::net::TcpListener;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use fwe_core::attention::KvPrecision;
use fwe_core::tensor::MAX_DECODE_COLUMNS;
use fwe_formats::tokenizer::BpeTokenizer;
use fwe_runtime::grammar::GrammarVocab;
use fwe_runtime::sampling::SamplingParams;
use serde_json::json;

use crate::chat::{ChatDialect, select_chat_dialect};
use crate::engine::{
    ComputePlacement, EngineLoadOptions, LoadedEngine, ModelCheckpoint, ModelLoaderRegistry,
};
use crate::gguf_model::FpgaSplitConfig;

use metrics::MetricsState;

mod anthropic;
mod checkpoint;
mod elastic_kv;
#[cfg(test)]
mod fake;
mod http;
mod jcs;
mod metrics;
mod prompt_cache;
mod prompt_cache_disk;
mod routes;
mod sched;
mod signals;
mod slot;
#[cfg(test)]
mod tests;
mod vision;
#[cfg(test)]
mod vision_tests;

use http::{AuthPolicy, write_json_response};
use prompt_cache_disk::{DiskCacheConfig, DiskCacheSettings, PromptCacheDisk};
use routes::handle_connection;
use sched::{
    ClassPriority, ClientClasses, DecodeBatchPlan, PinChoice, PinRefusal, RoundPlan, SchedPolicy,
    ShareAccounts, ShareLimits, SlotInfo, StepRecord, StepWork, evaluate_pin, larger_free_slot,
    outgrows_slot, plan_round, reserve_defers, select_unpinned_whole_prefix,
};
use signals::{ChainRequest, PublishedSlot, RateTracker, SlotState};
use slot::{
    Admission, DecodeTask, GenerationOutcome, GenerationRequest, ModelSlot, RequestPhase, SeqId,
    SlotConflict, SlotEngine, SlotPin, SlotSettings, StepStatus, StreamDelta,
};

const MAX_CONCURRENT_CONNS: usize = 64;
const MAX_QUEUED_JOBS: usize = 16;
const MAX_AUTH_FILE_BYTES: usize = 1024 * 1024;
const DEFAULT_CTX_SLOT_HEADROOM: usize = 4096;
/// Sequence checkpoints kept per conversation by default (`--ctx-checkpoints` / `FWE_CTX_CHECKPOINTS`).
pub(super) const DEFAULT_CTX_CHECKPOINTS: usize = 32;
/// Default RAM prompt cache budget in MiB (`--cache-ram` / `FWE_CACHE_RAM`).
pub(super) const DEFAULT_CACHE_RAM_MIB: i64 = 8192;
/// Default minimum token spacing between a conversation's checkpoints
/// (`--checkpoint-min-step` / `FWE_CHECKPOINT_MIN_STEP`).
pub(super) const DEFAULT_CHECKPOINT_MIN_STEP: usize = 8192;
/// Default graceful-shutdown drain budget in milliseconds
/// (`--shutdown-timeout-ms` / `FWE_SHUTDOWN_TIMEOUT_MS`), sized to sit inside
/// Kubernetes' default 30 s `terminationGracePeriodSeconds` (under plain `docker stop`,
/// whose default timeout is 10 s, raise `-t` / `--timeout` or `stop_grace_period` above
/// the drain budget plus flush time or pass a smaller `--shutdown-timeout-ms`).
pub(super) const DEFAULT_SHUTDOWN_TIMEOUT_MS: u64 = 25_000;
/// Pause between idle shutdown polls while the worker waits for work.
const IDLE_SHUTDOWN_POLL: Duration = Duration::from_millis(10);
/// Maximum wait inside the non-blocking acceptor poll before re-checking `accept_stop`.
const ACCEPT_POLL_INTERVAL: Duration = Duration::from_millis(20);
const READ_TIMEOUT: Duration = Duration::from_secs(30);
const WRITE_TIMEOUT: Duration = Duration::from_secs(60);
const REJECT_WRITE_TIMEOUT: Duration = Duration::from_secs(2);

/// Server-side sampling and reasoning-budget defaults (`fwe serve` flags): every request
/// field left unset falls back to these, and `/props` reports the eight sampling fields
/// under `default_generation_settings`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DefaultSamplingConfig {
    pub(crate) temperature: f32,
    pub(crate) top_p: f32,
    pub(crate) top_k: usize,
    pub(crate) min_p: f32,
    pub(crate) repeat_penalty: f32,
    /// Trailing penalty window; `-1` resolves to the context size at request time,
    /// `0` disables the penalties, anything below `-1` is a startup error.
    pub(crate) repeat_last_n: i64,
    pub(crate) frequency_penalty: f32,
    pub(crate) presence_penalty: f32,
    /// Token cap inside a reasoning block (`-1` = unlimited, `0` = close immediately).
    pub(crate) reasoning_budget: i32,
    /// Text forced out with the reasoning close tag when the budget expires.
    pub(crate) reasoning_budget_message: String,
}

impl Default for DefaultSamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            reasoning_budget: -1,
            reasoning_budget_message: String::new(),
        }
    }
}

impl DefaultSamplingConfig {
    /// Validates the defaults before the model loads, so a bad flag fails at startup
    /// instead of on the first request.
    fn validate(&self) -> Result<(), String> {
        let sampling = SamplingParams {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            repeat_penalty: self.repeat_penalty,
            repeat_last_n: 64,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            seed: 0,
        };
        sampling.validate().map_err(|err| err.to_string())?;
        if self.repeat_last_n < -1 {
            return Err("--repeat-last-n must be >= -1".to_owned());
        }
        if self.reasoning_budget < -1 {
            return Err("--reasoning-budget must be >= -1".to_owned());
        }
        if self
            .reasoning_budget_message
            .contains(concat!("<", "think", ">"))
            || self
                .reasoning_budget_message
                .contains(concat!("</", "think", ">"))
        {
            return Err(
                "--reasoning-budget-message must not contain the reasoning delimiter tags"
                    .to_owned(),
            );
        }
        Ok(())
    }

    fn validate_for_dialect(&self, dialect: &dyn ChatDialect) -> Result<(), String> {
        let think_open = dialect.think_open_tag();
        let think_close = dialect.tool_call_grammar().think_close_tag();
        if self.reasoning_budget_message.contains(think_open)
            || self.reasoning_budget_message.contains(think_close)
        {
            return Err(
                "--reasoning-budget-message must not contain the reasoning delimiter tags"
                    .to_owned(),
            );
        }
        Ok(())
    }
}

/// The server's graceful-shutdown trigger: an explicit request (tests and worker
/// callers) and, when installed, the latched OS signal watch (`SIGINT` / `SIGTERM`).
/// Once serving begins, the first signal latches this watch for a graceful drain and
/// prompt-cache flush; a second signal force-exits immediately.
#[derive(Debug, Clone)]
pub(super) struct ShutdownSignal {
    requested: Arc<AtomicBool>,
    os_watch: Option<fwe_formats::signal_os::SignalWatch>,
}

impl ShutdownSignal {
    /// A trigger no OS signal can fire: unit tests use it so they never observe the
    /// process's global signal state.
    #[cfg(test)]
    pub(super) fn manual() -> Self {
        Self {
            requested: Arc::new(AtomicBool::new(false)),
            os_watch: None,
        }
    }

    /// A trigger fired by the latched `SIGINT` / `SIGTERM` watch (`cmd_serve`).
    pub(super) fn from_os_watch(watch: fwe_formats::signal_os::SignalWatch) -> Self {
        Self {
            requested: Arc::new(AtomicBool::new(false)),
            os_watch: Some(watch),
        }
    }

    /// Requests a graceful shutdown explicitly.
    #[cfg(test)]
    pub(super) fn request(&self) {
        self.requested.store(true, Ordering::Release);
    }

    /// Whether a shutdown was requested, explicitly or by an OS signal.
    pub(super) fn is_requested(&self) -> bool {
        self.requested.load(Ordering::Acquire)
            || self
                .os_watch
                .as_ref()
                .is_some_and(fwe_formats::signal_os::SignalWatch::is_triggered)
    }
}

/// Immutable server configuration shared across connection handler threads.
struct ServerConfig {
    model_alias: String,
    model_path_label: String,
    /// The weights-identity digest and arithmetic-order id the signals endpoint reports
    /// (`§Weights identity and arithmetic order` of `docs/spec/scheduler-signals.md`).
    model_weights: String,
    order_id: Option<String>,
    /// Decode settings; the slot gets its copy from here, the HTTP side reads the context size.
    slot: SlotSettings,
    /// Conversations decoded at once (`--parallel`).
    parallel: usize,
    /// Per-slot context windows (`slots_n_ctx.len() == parallel`, `max == slot.max_seq_len`).
    slots_n_ctx: Box<[usize]>,
    /// True iff `--ctx-per-slot` was explicitly configured (`GET /props` includes `slots_n_ctx`).
    ctx_per_slot_configured: bool,
    /// Expected output headroom (`--ctx-per-slot-headroom`) when a request omits `max_tokens`.
    ctx_slot_headroom: usize,
    /// Free slots kept for the top client class (`--slot-reserve` / `FWE_SLOT_RESERVE`).
    slot_reserve: usize,
    /// Multi-conversation round-scheduling policy (decode batch cap, prompt turns, share limits).
    sched: SchedPolicy,
    default_max_tokens: usize,
    /// Sampling defaults every request field left unset falls back to.
    default_sampling: DefaultSamplingConfig,
    /// Multi-key authentication and client-class priority policy (redacted in `Debug`).
    auth: AuthPolicy,
    /// Optional fleet salt for the prefix-chain digest (`§Prefix chain`): keyed BLAKE3
    /// when set, so one deployment's chain hashes are not comparable across fleets.
    signals_salt: Option<[u8; 32]>,
    /// 16 lower-case hex characters drawn at start; names this server process in the
    /// signals body and in `fwe_slot`.
    instance: String,
    static_dir: Option<PathBuf>,
    created_unix: u64,
    /// Whether `GET /metrics` serves the Prometheus endpoint (`--metrics`).
    endpoint_metrics: bool,
    /// Elastic KV policy (`--elastic-kv*`); `enabled == false` commits every slot's whole
    /// context at load.
    elastic: elastic_kv::ElasticKvPolicy,
    /// Drain budget for already-admitted requests on a graceful shutdown
    /// (`--shutdown-timeout-ms` / `FWE_SHUTDOWN_TIMEOUT_MS`; `0` cancels immediately).
    shutdown_timeout: Duration,
    /// The graceful-shutdown trigger (explicit request plus the OS signal watch).
    shutdown: ShutdownSignal,
}

impl std::fmt::Debug for ServerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServerConfig")
            .field("model_alias", &self.model_alias)
            .field("model_path_label", &self.model_path_label)
            .field("model_weights", &self.model_weights)
            .field("order_id", &self.order_id)
            .field("slot", &self.slot)
            .field("parallel", &self.parallel)
            .field("slots_n_ctx", &self.slots_n_ctx)
            .field("ctx_per_slot_configured", &self.ctx_per_slot_configured)
            .field("ctx_slot_headroom", &self.ctx_slot_headroom)
            .field("slot_reserve", &self.slot_reserve)
            .field("sched", &self.sched)
            .field("default_max_tokens", &self.default_max_tokens)
            .field("default_sampling", &self.default_sampling)
            .field("auth", &self.auth)
            .field(
                "signals_salt",
                &self.signals_salt.as_ref().map(|_| "<redacted>"),
            )
            .field("instance", &self.instance)
            .field("static_dir", &self.static_dir)
            .field("created_unix", &self.created_unix)
            .field("endpoint_metrics", &self.endpoint_metrics)
            .field("elastic", &self.elastic)
            .field("shutdown_timeout", &self.shutdown_timeout)
            .field("shutdown", &self.shutdown)
            .finish()
    }
}

enum StreamEvent {
    Delta(StreamDelta),
    /// The request's pin was refused at admission (`§Slot pinning`): the worker admitted
    /// nothing. Always sent before any delta, so the HTTP side can still answer 409.
    Refused(SlotConflict),
    /// The elastic KV policy refused the request's reservation (admission or mid-decode):
    /// the HTTP side answers `503 Service Unavailable` (or an in-stream error event).
    Unavailable(String),
    Finished(Result<GenerationOutcome, String>),
}

struct InferenceJob {
    request: GenerationRequest,
    /// Explicit token cap requested by the client (`None` when falling back to server default,
    /// so [`sched::n_ctx_need`] uses `ctx_slot_headroom`).
    requested_max_tokens: Option<usize>,
    /// Authenticated client-class priority (`0` when auth or classes are off).
    priority: ClassPriority,
    /// The request's prefix-chain context, `None` when the request cannot identify a
    /// resident cache (raw completions, renders that are not prefix-stable, ambiguous
    /// numbers).
    chain: Option<ChainRequest>,
    /// The request's validated pin (`§Slot pinning`), `None` when unpinned.
    pin: Option<SlotPin>,
    cancel: Arc<AtomicBool>,
    event_tx: mpsc::SyncSender<StreamEvent>,
    /// The job's place in `queue_depth`, released when the worker takes it for admission
    /// (or evaluates its pin).
    ticket: QueueTicket,
}

/// A queued job's count in `queue_depth` (`§Response` of `docs/spec/scheduler-signals.md`):
/// taking the ticket counts the job and dropping it uncounts it — when the worker takes the
/// job for admission (or evaluates its pin), or when a send fails and the job is dropped. An
/// unpinned job the worker holds while every conversation is busy keeps its ticket, so it
/// keeps counting. The job carries its own count, so the count rises before the job can be
/// sent and falls exactly once.
struct QueueTicket(Arc<AtomicUsize>);

impl QueueTicket {
    fn take(depth: &Arc<AtomicUsize>) -> Self {
        depth.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(depth))
    }
}

impl Drop for QueueTicket {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Marks the server draining when the slot worker exits, however it exits: every job
/// sender dropped, or a panic unwinding the worker thread (`§Lifecycle`).
struct DrainOnExit<'a>(&'a AtomicBool);

impl Drop for DrainOnExit<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

struct EnqueuedJob {
    events: mpsc::Receiver<StreamEvent>,
    cancel: Arc<AtomicBool>,
}

struct SharedState {
    cfg: ServerConfig,
    tokenizer: Arc<BpeTokenizer>,
    dialect: Arc<dyn ChatDialect>,
    /// Bounded multimodal image processor (`Some` when `--mmproj` was passed at startup).
    vision: Option<Arc<vision::VisionProcessor>>,
    /// The grammar's view of the tokenizer's vocabulary, built once at startup: request
    /// grammars compile against it (`<piece>` token elements resolve through it). The
    /// slot builds its own copy with the server's stop-token set as the end-of-generation
    /// set for runtime masking; this one only needs the piece-to-id index at parse time.
    grammar_vocab: Arc<GrammarVocab>,
    job_tx: Mutex<mpsc::SyncSender<InferenceJob>>,
    /// One published snapshot per conversation (`0..parallel`): the slot worker replaces
    /// it with one lock write per state change, the HTTP side reads it.
    slots: Box<[Mutex<PublishedSlot>]>,
    /// Measured throughput rates (`§Rate semantics`).
    rates: Mutex<RateTracker>,
    /// Requests admitted by the HTTP layer that wait for a free conversation slot, counted
    /// by the [`QueueTicket`] each queued job carries.
    queue_depth: Arc<AtomicUsize>,
    /// True once the slot worker is gone (every job sender dropped, or the worker thread
    /// exited): the server takes no new work and the signals endpoint reports `draining`.
    draining: AtomicBool,
    active_conns: AtomicUsize,
    request_counter: AtomicU64,
    /// Server metrics the slot worker feeds and `/metrics` renders.
    metrics: Mutex<MetricsState>,
    /// Flipped before the acceptor thread is joined, so the bounded non-blocking accept
    /// poll exits promptly without needing a self-connect wake probe.
    accept_stop: AtomicBool,
    /// The acceptor thread, taken and joined by [`SharedState::stop_http`].
    accept_thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// Pairs with `conns_cv` to wake [`SharedState::stop_http`] when the last open
    /// connection closes.
    conns_lock: Mutex<()>,
    conns_cv: Condvar,
}

impl SharedState {
    /// Marks the server draining: the HTTP layer refuses new work at once and the slot
    /// worker begins its graceful drain.
    #[cfg(test)]
    pub(super) fn request_shutdown(&self) {
        self.cfg.shutdown.request();
        self.draining.store(true, Ordering::Release);
    }

    /// Whether the server is draining: an explicit shutdown request, an OS shutdown
    /// signal, or the slot worker already gone. Latches `draining` so a fired request is
    /// observed exactly once from here on.
    pub(super) fn is_draining(&self) -> bool {
        if self.draining.load(Ordering::Acquire) {
            return true;
        }
        if self.cfg.shutdown.is_requested() {
            self.draining.store(true, Ordering::Release);
            return true;
        }
        false
    }

    /// Whether a graceful shutdown was explicitly requested (or signaled), as opposed to
    /// an unexpected worker-thread exit.
    pub(super) fn is_shutting_down(&self) -> bool {
        self.cfg.shutdown.is_requested()
    }

    /// Decrements `active_conns` and wakes [`Self::stop_http`] when the last open
    /// connection closes.
    fn decrement_active_conns(&self) {
        if self.active_conns.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _guard = self
                .conns_lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            self.conns_cv.notify_all();
        }
    }

    /// Stops the acceptor and waits up to `max_wait` for every open connection to
    /// finish: flips `accept_stop`, joins the non-blocking acceptor thread (which wakes
    /// from its bounded readiness poll within [`ACCEPT_POLL_INTERVAL`] regardless of
    /// interface reachability), then waits on the connection condvar until
    /// `active_conns` reaches zero or `max_wait` expires.
    pub(super) fn stop_http(&self, max_wait: Duration) {
        self.accept_stop.store(true, Ordering::Release);
        let handle = self
            .accept_thread
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
        let deadline = Instant::now() + max_wait;
        let mut conns = self
            .conns_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while self.active_conns.load(Ordering::Acquire) != 0 {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let (guard, _) = self
                .conns_cv
                .wait_timeout(conns, deadline - now)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            conns = guard;
        }
    }
}

struct ConnGuard<'a> {
    state: &'a SharedState,
}

impl Drop for ConnGuard<'_> {
    fn drop(&mut self) {
        self.state.decrement_active_conns();
    }
}

/// Reads a small configuration file (API keys or client classes) bounded by
/// [`MAX_AUTH_FILE_BYTES`] so a misplaced path cannot exhaust memory.
fn read_bounded_utf8_file(path: &Path, flag: &str) -> Result<String, String> {
    let file = File::open(path)
        .map_err(|err| format!("cannot open {flag} `{}`: {err}", path.display()))?;
    let mut bytes = Vec::new();
    file.take((MAX_AUTH_FILE_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|err| format!("cannot read {flag} `{}`: {err}", path.display()))?;
    if bytes.len() > MAX_AUTH_FILE_BYTES {
        return Err(format!(
            "{flag} `{}` exceeds {MAX_AUTH_FILE_BYTES}-byte limit",
            path.display()
        ));
    }
    String::from_utf8(bytes).map_err(|_| format!("{flag} `{}` is not valid UTF-8", path.display()))
}

/// Splits a comma-separated key list (`--api-key` or `--api-key-env`), trimming whitespace
/// around each entry and rejecting lists that yield zero non-empty keys. Prefer `--api-key-file`
/// or `--api-key-env` in multi-user environments so secrets do not appear in process arguments.
fn parse_comma_keys(raw: &str, source: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    for piece in raw.split(',') {
        let trimmed = piece.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.bytes().any(|b| matches!(b, b'\0' | b'\r' | b'\n')) {
            return Err(format!("{source} contains control characters"));
        }
        out.push(trimmed.to_owned());
    }
    if out.is_empty() {
        return Err(format!("{source} contains no non-empty API keys"));
    }
    Ok(out)
}

/// Loads one-key-per-line `--api-key-file` (`#` starts a comment line; blank lines are skipped).
/// Refuses an empty key file so authentication is never disabled silently.
fn load_api_key_file(path: &Path) -> Result<Vec<String>, String> {
    let text = read_bounded_utf8_file(path, "--api-key-file")?;
    let mut keys = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.bytes().any(|b| matches!(b, b'\0' | b'\r' | b'\n')) {
            return Err(format!(
                "--api-key-file `{}` contains control characters",
                path.display()
            ));
        }
        keys.push(trimmed.to_owned());
    }
    if keys.is_empty() {
        return Err(format!(
            "--api-key-file `{}` contains no API keys",
            path.display()
        ));
    }
    Ok(keys)
}

/// Resolves the server's [`AuthPolicy`] from `--api-key`, `--api-key-file`, `--api-key-env`
/// (or default `FWE_API_KEY` when no explicit key flag was given), and `--client-classes`
/// (or `FWE_CLIENT_CLASSES`).
fn resolve_auth_policy(
    raw_api_keys: &[String],
    api_key_files: &[PathBuf],
    api_key_env: Option<&str>,
    client_classes_path: Option<&Path>,
    env_lookup: impl Fn(&str) -> Option<String>,
) -> Result<AuthPolicy, String> {
    let mut keys = Vec::new();
    for raw in raw_api_keys {
        keys.extend(parse_comma_keys(raw, "--api-key")?);
    }
    for path in api_key_files {
        keys.extend(load_api_key_file(path)?);
    }
    if let Some(var_name) = api_key_env {
        let val = env_lookup(var_name).ok_or_else(|| {
            format!("environment variable `{var_name}` required by --api-key-env is not set")
        })?;
        keys.extend(parse_comma_keys(
            &val,
            &format!("environment variable `{var_name}`"),
        )?);
    } else if raw_api_keys.is_empty()
        && api_key_files.is_empty()
        && let Some(val) = env_lookup("FWE_API_KEY")
        && !val.trim().is_empty()
    {
        keys.extend(parse_comma_keys(
            &val,
            "environment variable `FWE_API_KEY`",
        )?);
    }

    let resolved_classes_path: Option<PathBuf> = match client_classes_path {
        Some(p) => {
            if p.as_os_str().is_empty() {
                return Err("--client-classes path must not be empty".to_owned());
            }
            Some(p.to_path_buf())
        }
        None => env_lookup("FWE_CLIENT_CLASSES")
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .map(PathBuf::from),
    };
    let classes = match resolved_classes_path {
        Some(path) => {
            let text = read_bounded_utf8_file(&path, "--client-classes")?;
            ClientClasses::parse(&text)
                .map_err(|err| format!("--client-classes `{}`: {err}", path.display()))?
        }
        None => ClientClasses::default(),
    };
    AuthPolicy::new(keys, classes)
}

/// Parses `--ctx-per-slot N0,N1,...` into validated per-slot context sizes (`>= 16` each).
fn parse_ctx_per_slot_arg(raw: &str) -> Result<Vec<usize>, String> {
    if raw.trim().is_empty() {
        return Err("--ctx-per-slot requires at least one context size".to_owned());
    }
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            return Err(format!("invalid empty entry in --ctx-per-slot `{raw}`"));
        }
        let n: usize = trimmed
            .parse()
            .map_err(|_| format!("invalid context size `{trimmed}` in --ctx-per-slot"))?;
        if n < 16 {
            return Err(format!("every --ctx-per-slot value must be >= 16, got {n}"));
        }
        out.push(n);
    }
    Ok(out)
}

/// Validated slot count and per-slot context table resolved from CLI flags.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ResolvedSlotLayout {
    max_seq_len: usize,
    parallel: usize,
    slots_n_ctx: Box<[usize]>,
    ctx_per_slot_configured: bool,
}

/// Resolves [`ResolvedSlotLayout`] from `--max-seq-len`, `--parallel`, and `--ctx-per-slot`.
fn resolve_slot_layout(
    max_seq_len: usize,
    max_seq_len_explicit: bool,
    parallel: usize,
    parallel_explicit: bool,
    ctx_per_slot_arg: Option<&str>,
) -> Result<ResolvedSlotLayout, String> {
    if let Some(raw) = ctx_per_slot_arg {
        if max_seq_len_explicit {
            return Err("cannot combine --ctx-per-slot with --max-seq-len".to_owned());
        }
        let list = parse_ctx_per_slot_arg(raw)?;
        if parallel_explicit && parallel != list.len() {
            return Err(format!(
                "--ctx-per-slot has {} values, --parallel is {parallel}",
                list.len()
            ));
        }
        let resolved_parallel = list.len();
        let resolved_max = list.iter().copied().max().unwrap_or(16);
        Ok(ResolvedSlotLayout {
            max_seq_len: resolved_max,
            parallel: resolved_parallel,
            slots_n_ctx: list.into_boxed_slice(),
            ctx_per_slot_configured: true,
        })
    } else {
        if max_seq_len < 16 {
            return Err("--max-seq-len must be >= 16".to_owned());
        }
        if parallel == 0 {
            return Err("--parallel must be >= 1".to_owned());
        }
        Ok(ResolvedSlotLayout {
            max_seq_len,
            parallel,
            slots_n_ctx: vec![max_seq_len; parallel].into_boxed_slice(),
            ctx_per_slot_configured: false,
        })
    }
}

/// Resolves a non-negative integer flag from its CLI value or its `FWE_*` environment
/// fallback, so a malformed or negative value is rejected before the model is opened.
fn resolve_non_negative_count(
    flag: &str,
    env_name: &str,
    arg: Option<usize>,
    default: usize,
    env_lookup: impl Fn(&str) -> Option<String>,
) -> Result<usize, String> {
    if let Some(value) = arg {
        return Ok(value);
    }
    match env_lookup(env_name) {
        None => Ok(default),
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Ok(default);
            }
            trimmed.parse::<usize>().map_err(|_| {
                format!("invalid {env_name} `{trimmed}` (expected integer >= 0 for `{flag}`)")
            })
        }
    }
}

/// Resolves the RAM prompt cache budget (`--cache-ram` / `FWE_CACHE_RAM`, in MiB; the CLI
/// flag wins over the environment). `0` disables the cache, `-1` makes it unbounded, a
/// positive value bounds it to that many MiB; anything else is a startup error before the
/// model is opened.
fn resolve_cache_ram(
    arg: Option<i64>,
    env_lookup: impl Fn(&str) -> Option<String>,
) -> Result<prompt_cache::PromptCacheLimit, String> {
    let mib = match arg {
        Some(value) => value,
        None => match env_lookup("FWE_CACHE_RAM") {
            None => DEFAULT_CACHE_RAM_MIB,
            Some(raw) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    DEFAULT_CACHE_RAM_MIB
                } else {
                    trimmed.parse::<i64>().map_err(|_| {
                        format!(
                            "invalid FWE_CACHE_RAM `{trimmed}` (expected integer for `--cache-ram`)"
                        )
                    })?
                }
            }
        },
    };
    match mib {
        0 => Ok(prompt_cache::PromptCacheLimit::Disabled),
        -1 => Ok(prompt_cache::PromptCacheLimit::Unlimited),
        n if n > 0 => {
            let bytes = usize::try_from(n)
                .ok()
                .and_then(|mib| mib.checked_mul(1024 * 1024))
                .ok_or_else(|| format!("--cache-ram {n} MiB overflows the byte budget"))?;
            Ok(prompt_cache::PromptCacheLimit::Bounded(
                NonZeroUsize::new(bytes)
                    .ok_or_else(|| format!("--cache-ram {n} MiB rounds to zero bytes"))?,
            ))
        }
        n => Err(format!(
            "--cache-ram must be 0 (disabled), -1 (unbounded), or a positive MiB value, got {n}"
        )),
    }
}

/// Resolves the graceful-shutdown drain budget (`--shutdown-timeout-ms` /
/// `FWE_SHUTDOWN_TIMEOUT_MS`, in milliseconds): the CLI flag wins over the environment,
/// an empty or whitespace environment value falls back to the default, and negative or
/// non-integer values fail startup before the model is opened. `0` means
/// [`Duration::ZERO`]: already-admitted requests are cancelled immediately on shutdown.
fn resolve_shutdown_timeout(
    arg: Option<u64>,
    env_lookup: impl Fn(&str) -> Option<String>,
) -> Result<Duration, String> {
    let ms = match arg {
        Some(value) => value,
        None => match env_lookup("FWE_SHUTDOWN_TIMEOUT_MS") {
            None => DEFAULT_SHUTDOWN_TIMEOUT_MS,
            Some(raw) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    DEFAULT_SHUTDOWN_TIMEOUT_MS
                } else {
                    let parsed: i64 = trimmed.parse().map_err(|_| {
                        format!(
                            "invalid FWE_SHUTDOWN_TIMEOUT_MS `{trimmed}` (expected an integer of milliseconds >= 0)"
                        )
                    })?;
                    if parsed < 0 {
                        return Err(format!(
                            "FWE_SHUTDOWN_TIMEOUT_MS must be >= 0, got `{trimmed}`"
                        ));
                    }
                    u64::try_from(parsed)
                        .map_err(|_| "FWE_SHUTDOWN_TIMEOUT_MS is out of range".to_owned())?
                }
            }
        },
    };
    Ok(Duration::from_millis(ms))
}

/// Raw `fwe serve` elastic KV CLI flags resolved into [`elastic_kv::ElasticKvPolicy`] by
/// [`resolve_elastic_kv`].
#[derive(Debug, Clone, Default)]
struct ElasticKvCliFlags {
    enabled: Option<bool>,
    refuse: Option<bool>,
    floor_mib: Option<u64>,
    stream_max: Option<usize>,
    floor_cells: Option<usize>,
    gen_reserve: Option<usize>,
    margin: Option<usize>,
    shrink: Option<usize>,
}

/// Parses an on/off setting value (`1`/`true` vs `0`/`false`).
fn parse_on_off(flag: &str, raw: &str) -> Result<bool, String> {
    match raw.trim() {
        "1" | "true" => Ok(true),
        "0" | "false" => Ok(false),
        other => Err(format!(
            "invalid {flag} value `{other}` (expected `1`, `true`, `0`, or `false`)"
        )),
    }
}

/// Resolves one non-negative integer setting: the CLI flag wins over `FWE_*`, which wins
/// over the `LLAMA_*` fallback; empty environment values count as unset and negative
/// values fail.
fn resolve_elastic_count(
    cli: Option<usize>,
    fwe_var: &str,
    llama_var: &str,
    default: usize,
    env_lookup: &impl Fn(&str) -> Option<String>,
) -> Result<usize, String> {
    if let Some(v) = cli {
        return Ok(v);
    }
    for var in [fwe_var, llama_var] {
        let Some(raw) = env_lookup(var) else {
            continue;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('-') {
            return Err(format!("{var} must be >= 0, got `{trimmed}`"));
        }
        return trimmed
            .parse::<usize>()
            .map_err(|_| format!("invalid {var} `{trimmed}` (expected a non-negative integer)"));
    }
    Ok(default)
}

/// Resolves the elastic KV policy: `FWE_ELASTIC_KV*` overrides `LLAMA_ELASTIC_KV*`, the
/// CLI overrides both, and malformed or negative values fail before the model load.
fn resolve_elastic_kv(
    flags: ElasticKvCliFlags,
    env_lookup: &impl Fn(&str) -> Option<String>,
) -> Result<elastic_kv::ElasticKvPolicy, String> {
    let read_bool = |cli: Option<bool>,
                     fwe_var: &str,
                     llama_var: &str,
                     default: bool|
     -> Result<bool, String> {
        if let Some(v) = cli {
            return Ok(v);
        }
        for var in [fwe_var, llama_var] {
            let Some(raw) = env_lookup(var) else {
                continue;
            };
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            return parse_on_off(var, trimmed);
        }
        Ok(default)
    };
    let enabled = read_bool(flags.enabled, "FWE_ELASTIC_KV", "LLAMA_ELASTIC_KV", false)?;
    let refuse = read_bool(
        flags.refuse,
        "FWE_ELASTIC_KV_REFUSE",
        "LLAMA_ELASTIC_KV_REFUSE",
        false,
    )?;
    let floor_mib = match flags.floor_mib {
        Some(v) => v,
        None => {
            let mut parsed = None;
            for var in ["FWE_ELASTIC_KV_FLOOR_MIB", "LLAMA_ELASTIC_KV_FLOOR_MIB"] {
                let Some(raw) = env_lookup(var) else {
                    continue;
                };
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed.starts_with('-') {
                    return Err(format!("{var} must be >= 0, got `{trimmed}`"));
                }
                parsed = Some(trimmed.parse::<u64>().map_err(|_| {
                    format!("invalid {var} `{trimmed}` (expected a non-negative integer)")
                })?);
                break;
            }
            parsed.unwrap_or(2048)
        }
    };
    let floor_bytes = floor_mib.saturating_mul(1024 * 1024);
    let stream_max = resolve_elastic_count(
        flags.stream_max,
        "FWE_ELASTIC_KV_STREAM_MAX",
        "LLAMA_ELASTIC_KV_STREAM_MAX",
        0,
        env_lookup,
    )?;
    let floor_cells = resolve_elastic_count(
        flags.floor_cells,
        "FWE_ELASTIC_KV_FLOOR_CELLS",
        "LLAMA_ELASTIC_KV_FLOOR_CELLS",
        0,
        env_lookup,
    )?;
    let gen_reserve = resolve_elastic_count(
        flags.gen_reserve,
        "FWE_ELASTIC_KV_GEN_RESERVE",
        "LLAMA_ELASTIC_KV_GEN_RESERVE",
        8192,
        env_lookup,
    )?;
    let margin = resolve_elastic_count(
        flags.margin,
        "FWE_ELASTIC_KV_MARGIN",
        "LLAMA_ELASTIC_KV_MARGIN",
        4096,
        env_lookup,
    )?;
    let shrink = resolve_elastic_count(
        flags.shrink,
        "FWE_ELASTIC_KV_SHRINK",
        "LLAMA_ELASTIC_KV_SHRINK",
        65536,
        env_lookup,
    )?;
    if !enabled && (refuse || stream_max > 0 || floor_cells > 0) {
        return Err(
            "--elastic-kv-refuse, --elastic-kv-stream-max, and --elastic-kv-floor-cells need --elastic-kv (or FWE_ELASTIC_KV=1)"
                .to_owned(),
        );
    }
    Ok(elastic_kv::ElasticKvPolicy {
        enabled,
        refuse,
        floor_bytes,
        stream_max,
        floor_cells,
        gen_reserve,
        margin,
        shrink,
    })
}

/// Resolves `--slot-reserve` or `FWE_SLOT_RESERVE` (default `0`).
fn resolve_slot_reserve(
    slot_reserve_arg: Option<usize>,
    env_lookup: impl Fn(&str) -> Option<String>,
) -> Result<usize, String> {
    if let Some(reserve) = slot_reserve_arg {
        return Ok(reserve);
    }
    match env_lookup("FWE_SLOT_RESERVE") {
        None => Ok(0),
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Ok(0);
            }
            trimmed.parse::<usize>().map_err(|_| {
                format!("invalid FWE_SLOT_RESERVE `{trimmed}` (expected integer >= 0)")
            })
        }
    }
}

/// Raw `fwe serve` disk prompt-cache CLI flags resolved by [`resolve_disk_cache`].
#[derive(Debug, Clone, Default)]
struct DiskCacheCliFlags {
    dir: Option<PathBuf>,
    mib: Option<u64>,
    min_free_pct: Option<f64>,
    queue: Option<usize>,
    stream_mib: Option<u64>,
}

/// Raw `fwe serve` round-scheduling CLI flags validated into [`SchedPolicy`] by
/// [`resolve_sched_policy`].
#[derive(Debug, Clone, Copy, Default)]
struct SchedCliFlags {
    decode_batch_max: Option<usize>,
    priority_hold_prompts: bool,
    prefill_turns: bool,
    prefill_short_first: bool,
    prefill_share: Option<f64>,
    prefill_share_same: Option<f64>,
    prefill_same_free: Option<usize>,
    prefill_decode_share: bool,
}

/// Resolves one disk-cache setting: the CLI flag wins over `FWE_PROMPT_CACHE_DISK*`,
/// which wins over the `LLAMA_PROMPT_CACHE_DISK*` fallback; empty or whitespace
/// environment values count as unset.
fn resolve_disk_setting<T>(
    flag: &str,
    cli: Option<T>,
    fwe_var: &str,
    llama_var: &str,
    parse: impl Fn(&str) -> Result<T, String>,
    default: T,
    env_lookup: &impl Fn(&str) -> Option<String>,
) -> Result<T, String> {
    if let Some(value) = cli {
        return Ok(value);
    }
    for var in [fwe_var, llama_var] {
        if let Some(raw) = env_lookup(var) {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            return parse(trimmed)
                .map_err(|err| format!("invalid {var} `{trimmed}` for `{flag}`: {err}"));
        }
    }
    Ok(default)
}

fn parse_mib_setting(raw: &str) -> Result<u64, String> {
    raw.parse::<u64>()
        .map_err(|_| "expected a non-negative integer of MiB".to_owned())
}

fn parse_pct_setting(raw: &str) -> Result<f64, String> {
    raw.parse().map_err(|_| "expected a percentage".to_owned())
}

/// Resolves the disk prompt-cache tier from the `--cache-disk*` flags with
/// `FWE_PROMPT_CACHE_DISK*` and `LLAMA_PROMPT_CACHE_DISK*` environment fallbacks.
/// `None` when no directory is configured: the disk tier is disabled.
fn resolve_disk_cache(
    flags: DiskCacheCliFlags,
    env_lookup: impl Fn(&str) -> Option<String>,
) -> Result<Option<DiskCacheSettings>, String> {
    // Every setting validates even when no directory is configured, so a malformed
    // environment value fails at startup rather than silently doing nothing.
    let mib = resolve_disk_setting(
        "--cache-disk-mib",
        flags.mib,
        "FWE_PROMPT_CACHE_DISK_MIB",
        "LLAMA_PROMPT_CACHE_DISK_MIB",
        parse_mib_setting,
        0,
        &env_lookup,
    )?;
    let limit_bytes = mib
        .checked_mul(1024 * 1024)
        .ok_or_else(|| "--cache-disk-mib overflows the byte cap".to_owned())?;
    let min_free_pct = resolve_disk_setting(
        "--cache-disk-min-free-pct",
        flags.min_free_pct,
        "FWE_PROMPT_CACHE_DISK_MIN_FREE_PCT",
        "LLAMA_PROMPT_CACHE_DISK_MIN_FREE_PCT",
        parse_pct_setting,
        20.0,
        &env_lookup,
    )?;
    // Validated after resolution so the CLI flag gets the same rejection as the
    // environment values.
    if !min_free_pct.is_finite() || !(0.0..=100.0).contains(&min_free_pct) {
        return Err(format!(
            "--cache-disk-min-free-pct must be in 0.0..=100.0, got {min_free_pct}"
        ));
    }
    let queue_max = resolve_disk_setting(
        "--cache-disk-queue",
        flags.queue,
        "FWE_PROMPT_CACHE_DISK_QUEUE",
        "LLAMA_PROMPT_CACHE_DISK_QUEUE",
        |raw| {
            raw.parse::<usize>()
                .map_err(|_| "expected an integer >= 0".to_owned())
        },
        8,
        &env_lookup,
    )?;
    let stream_mib = resolve_disk_setting(
        "--cache-disk-stream-mib",
        flags.stream_mib,
        "FWE_PROMPT_CACHE_DISK_STREAM_MIB",
        "LLAMA_PROMPT_CACHE_DISK_STREAM_MIB",
        parse_mib_setting,
        1024,
        &env_lookup,
    )?;
    let stream_min_bytes = stream_mib
        .checked_mul(1024 * 1024)
        .ok_or_else(|| "--cache-disk-stream-mib overflows the byte threshold".to_owned())?;
    let dir = if let Some(dir) = flags.dir {
        Some(dir)
    } else {
        ["FWE_PROMPT_CACHE_DISK", "LLAMA_PROMPT_CACHE_DISK"]
            .iter()
            .find_map(|var| {
                env_lookup(var)
                    .map(|raw| raw.trim().to_owned())
                    .filter(|raw| !raw.is_empty())
                    .map(PathBuf::from)
            })
    };
    let Some(dir) = dir else {
        return Ok(None);
    };
    if dir.as_os_str().to_string_lossy().trim().is_empty() {
        return Err("--cache-disk requires a non-empty directory path".to_owned());
    }
    Ok(Some(DiskCacheSettings {
        dir,
        limit_bytes,
        min_free_pct,
        queue_max,
        stream_min_bytes,
    }))
}

/// Resolves [`SchedPolicy`] from the `fwe serve` round-scheduling flags.
fn resolve_sched_policy(flags: SchedCliFlags) -> Result<SchedPolicy, String> {
    let batch_max = flags.decode_batch_max.unwrap_or(MAX_DECODE_COLUMNS);
    let share_limits = match flags.prefill_share {
        Some(share) => {
            if let Some(same) = flags.prefill_share_same
                && (!same.is_finite() || same < 0.0)
            {
                return Err(format!(
                    "--prefill-share-same must be 0 or in 0.01..=0.9, got {same}"
                ));
            }
            Some(ShareLimits::new(
                share,
                flags.prefill_share_same.unwrap_or(0.0),
                flags.prefill_same_free.unwrap_or(0),
                flags.prefill_decode_share,
            )?)
        }
        None => {
            if flags.prefill_share_same.is_some()
                || flags.prefill_same_free.is_some()
                || flags.prefill_decode_share
            {
                return Err(
                    "--prefill-share-same, --prefill-same-free, and --prefill-decode-share require --prefill-share"
                        .to_owned(),
                );
            }
            None
        }
    };
    SchedPolicy::new(
        batch_max,
        flags.priority_hold_prompts,
        flags.prefill_turns,
        flags.prefill_short_first,
        share_limits,
    )
}

/// Entrypoint for `fwe serve <path.gguf> ...`.
pub(crate) fn cmd_serve(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args.is_empty() {
        return Err("usage: fwe serve <path.gguf> [--host 0.0.0.0] [--port 8090] [--alias qwen3.8-27b] [--mmproj <path.gguf>] [--image-min-tokens N] [--image-max-tokens N] [--threads N] [--max-seq-len N | --ctx-per-slot N0,N1,...] [--ctx-per-slot-headroom N] [--slot-reserve N] [--decode-batch-max N] [--priority-hold-prompts] [--prefill-turns [--prefill-short-first]] [--prefill-share F [--prefill-share-same F] [--prefill-same-free N] [--prefill-decode-share]] [--kv f32|f16|q8_0] [--gpu-vram-mib N] [--gpu-backend cpu|auto|cuda|hip] [--glm-prefill-order int8-tile|lane32] [--fpga-dev /dev/xdma0] [--fpga-bdf 0000:01:00.0] [--fpga-share 0.08] [--fpga-cpu N] [--fpga-max-k N] [--no-fpga-prefill] [--use-mtp] [--spec-ngram N] [--spec-draft-max N] [--ctx-checkpoints N] [--checkpoint-min-step N] [--elastic-kv [--elastic-kv-refuse] [--elastic-kv-floor-mib N] [--elastic-kv-stream-max N] [--elastic-kv-floor-cells N] [--elastic-kv-gen-reserve N] [--elastic-kv-margin N] [--elastic-kv-shrink N]] [(-cram | --cache-ram) MIB] [--cache-disk DIR [--cache-disk-mib MIB] [--cache-disk-min-free-pct PCT] [--cache-disk-queue N] [--cache-disk-stream-mib MIB]] [--shutdown-timeout-ms MS] [--parallel N] [--api-key KEY[,KEY2,...]] [--api-key-file PATH] [--api-key-env VAR] [--client-classes PATH] [--signals-salt-env VAR] [--static-dir DIR] [--default-max-tokens N] [--temp F] [--top-p F] [--top-k N] [--min-p F] [--repeat-penalty F] [--repeat-last-n N] [--frequency-penalty F] [--presence-penalty F] [--reasoning-budget N] [--reasoning-budget-message STR] [--metrics] [(--expert-store store.k3xs | --nvme-p2p 0000:02:00.0 [--nvme-p2p-model <substr>]) (--expert-bank-mib N | --expert-bank-records N) [--expert-bank-lru] [--expert-lfu-half-life N] [--expert-second-chance N] [--expert-snapshot <bank.k3sn> [--expert-snapshot-every SECS]] [--expert-reserve-mib N [--expert-valve-floor 0..=100] [--expert-valve-interval-ms MS] [--expert-valve-regrow-secs S]]]".into());
    }
    let gguf_path = Path::new(&args[0]);
    let mut host = String::from("0.0.0.0");
    let mut port: u16 = 8090;
    let mut alias: Option<String> = None;
    let mut mmproj_path: Option<PathBuf> = None;
    let mut image_min_tokens: Option<u32> = None;
    let mut image_max_tokens: Option<u32> = None;
    let mut threads: usize = crate::DEFAULT_CPU_THREADS;
    let mut max_seq_len: usize = 32768;
    let mut max_seq_len_explicit = false;
    let mut ctx_per_slot_arg: Option<String> = None;
    let mut ctx_slot_headroom: usize = DEFAULT_CTX_SLOT_HEADROOM;
    let mut slot_reserve_arg: Option<usize> = None;
    let mut sched_flags = SchedCliFlags::default();
    let mut kv_precision: Option<KvPrecision> = None;
    let mut gpu_vram_mib: u64 = 0;
    let mut gpu_backend: Option<crate::glm5_gpu_model::GpuBackendChoice> = None;
    let mut glm_prefill_policy = fwe_runtime::glm5_ieee_ref::Glm5GpuPrefillPolicy::default();
    let mut fpga_dev: Option<String> = None;
    let mut fpga_bdf: Option<String> = None;
    let mut fpga_share: Option<f64> = None;
    let mut fpga_cpu: Option<usize> = None;
    let mut fpga_max_k: Option<usize> = None;
    let mut fpga_prefill = true;
    let mut use_mtp = false;
    let mut no_cuda_qsa = false;
    let mut spec_ngram: usize = 0;
    let mut spec_draft_max: Option<usize> = None;
    let mut ctx_checkpoints: Option<usize> = None;
    let mut checkpoint_min_step: Option<usize> = None;
    let mut cache_ram_mib: Option<i64> = None;
    let mut shutdown_timeout_ms: Option<u64> = None;
    let mut disk_flags = DiskCacheCliFlags::default();
    let mut raw_api_keys: Vec<String> = Vec::new();
    let mut api_key_files: Vec<PathBuf> = Vec::new();
    let mut api_key_env: Option<String> = None;
    let mut client_classes_path: Option<PathBuf> = None;
    let mut signals_salt_env: Option<String> = None;
    let mut static_dir: Option<PathBuf> = None;
    let mut default_max_tokens: usize = 4096;
    let mut parallel: usize = 1;
    let mut parallel_explicit = false;
    let mut endpoint_metrics = false;
    let mut default_sampling = DefaultSamplingConfig::default();
    let mut expert_store: Option<String> = None;
    let mut valve_flags = crate::glm5_expert_store::ExpertValveCliFlags::default();
    let mut lfu_half_life: Option<u32> = None;
    let mut second_chance: Option<u8> = None;
    let mut nvme_p2p: Option<String> = None;
    let mut nvme_p2p_model: Option<String> = None;
    let mut expert_bank_mib: Option<std::num::NonZeroU64> = None;
    let mut expert_bank_records: Option<std::num::NonZeroU32> = None;
    let mut expert_bank_lru = false;
    let mut expert_snapshot: Option<String> = None;
    let mut expert_store_snapshot: Option<String> = None;
    let mut expert_snapshot_every: Option<String> = None;
    let mut elastic_flags = ElasticKvCliFlags::default();

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => {
                i += 1;
                host = args.get(i).ok_or("--host requires a value")?.clone();
            }
            "--port" => {
                i += 1;
                port = args.get(i).ok_or("--port requires a value")?.parse()?;
            }
            "--alias" => {
                i += 1;
                alias = Some(args.get(i).ok_or("--alias requires a value")?.clone());
            }
            "--mmproj" => {
                i += 1;
                mmproj_path = Some(PathBuf::from(
                    args.get(i).ok_or("--mmproj requires a value")?,
                ));
            }
            "--image-min-tokens" => {
                i += 1;
                let raw = args.get(i).ok_or("--image-min-tokens requires a value")?;
                let val: u32 = raw
                    .parse()
                    .map_err(|_| format!("invalid --image-min-tokens `{raw}` (expected >= 1)"))?;
                if val == 0 {
                    return Err("--image-min-tokens must be >= 1".into());
                }
                image_min_tokens = Some(val);
            }
            "--image-max-tokens" => {
                i += 1;
                let raw = args.get(i).ok_or("--image-max-tokens requires a value")?;
                let val: u32 = raw
                    .parse()
                    .map_err(|_| format!("invalid --image-max-tokens `{raw}` (expected >= 1)"))?;
                if val == 0 {
                    return Err("--image-max-tokens must be >= 1".into());
                }
                image_max_tokens = Some(val);
            }
            "--threads" => {
                i += 1;
                threads = args.get(i).ok_or("--threads requires a value")?.parse()?;
            }
            "--max-seq-len" => {
                i += 1;
                max_seq_len = args
                    .get(i)
                    .ok_or("--max-seq-len requires a value")?
                    .parse()?;
                max_seq_len_explicit = true;
            }
            "--ctx-per-slot" => {
                i += 1;
                ctx_per_slot_arg = Some(
                    args.get(i)
                        .ok_or("--ctx-per-slot requires a value")?
                        .clone(),
                );
            }
            "--ctx-per-slot-headroom" => {
                i += 1;
                ctx_slot_headroom = args
                    .get(i)
                    .ok_or("--ctx-per-slot-headroom requires a value")?
                    .parse()?;
            }
            "--slot-reserve" => {
                i += 1;
                slot_reserve_arg = Some(
                    args.get(i)
                        .ok_or("--slot-reserve requires a value")?
                        .parse()?,
                );
            }
            "--decode-batch-max" => {
                i += 1;
                sched_flags.decode_batch_max = Some(
                    args.get(i)
                        .ok_or("--decode-batch-max requires a value")?
                        .parse()?,
                );
            }
            "--priority-hold-prompts" => {
                sched_flags.priority_hold_prompts = true;
            }
            "--prefill-turns" => {
                sched_flags.prefill_turns = true;
            }
            "--prefill-short-first" => {
                sched_flags.prefill_short_first = true;
            }
            "--prefill-share" => {
                i += 1;
                sched_flags.prefill_share = Some(
                    args.get(i)
                        .ok_or("--prefill-share requires a value")?
                        .parse()?,
                );
            }
            "--prefill-share-same" => {
                i += 1;
                sched_flags.prefill_share_same = Some(
                    args.get(i)
                        .ok_or("--prefill-share-same requires a value")?
                        .parse()?,
                );
            }
            "--prefill-same-free" => {
                i += 1;
                sched_flags.prefill_same_free = Some(
                    args.get(i)
                        .ok_or("--prefill-same-free requires a value")?
                        .parse()?,
                );
            }
            "--prefill-decode-share" => {
                sched_flags.prefill_decode_share = true;
            }
            "--kv" => {
                i += 1;
                kv_precision = Some(match args.get(i).ok_or("--kv requires a value")?.as_str() {
                    "f32" => KvPrecision::F32,
                    "f16" => KvPrecision::F16,
                    "q8_0" => KvPrecision::Q8_0,
                    other => {
                        return Err(
                            format!("unknown --kv `{other}` (use f32, f16, or q8_0)").into()
                        );
                    }
                });
            }
            "--gpu-vram-mib" => {
                i += 1;
                gpu_vram_mib = args
                    .get(i)
                    .ok_or("--gpu-vram-mib requires a value")?
                    .parse()?;
            }
            "--gpu-backend" => {
                i += 1;
                let raw = args.get(i).ok_or("--gpu-backend requires a value")?;
                gpu_backend = Some(crate::glm5_gpu_model::GpuBackendChoice::parse(raw)?);
            }
            "--glm-prefill-order" => {
                i += 1;
                let raw = args.get(i).ok_or("--glm-prefill-order requires a value")?;
                glm_prefill_policy = crate::glm5_gpu_model::parse_glm_prefill_order(raw)?;
            }
            "--fpga-dev" => {
                i += 1;
                fpga_dev = Some(args.get(i).ok_or("--fpga-dev requires a value")?.clone());
            }
            "--fpga-bdf" => {
                i += 1;
                fpga_bdf = Some(args.get(i).ok_or("--fpga-bdf requires a value")?.clone());
            }
            "--fpga-share" => {
                i += 1;
                fpga_share = Some(
                    args.get(i)
                        .ok_or("--fpga-share requires a value")?
                        .parse()?,
                );
            }
            "--fpga-cpu" => {
                i += 1;
                fpga_cpu = Some(args.get(i).ok_or("--fpga-cpu requires a value")?.parse()?);
            }
            "--fpga-max-k" => {
                i += 1;
                fpga_max_k = Some(
                    args.get(i)
                        .ok_or("--fpga-max-k requires a value")?
                        .parse()?,
                );
            }
            "--no-fpga-prefill" => {
                fpga_prefill = false;
            }
            "--use-mtp" => {
                use_mtp = true;
            }
            "--no-cuda-qsa" => {
                no_cuda_qsa = true;
            }
            "--spec-ngram" => {
                i += 1;
                spec_ngram = args
                    .get(i)
                    .ok_or("--spec-ngram requires a value")?
                    .parse()?;
            }
            "--spec-draft-max" => {
                i += 1;
                spec_draft_max = Some(
                    args.get(i)
                        .ok_or("--spec-draft-max requires a value")?
                        .parse()?,
                );
            }
            "--ctx-checkpoints" => {
                i += 1;
                ctx_checkpoints = Some(
                    args.get(i)
                        .ok_or("--ctx-checkpoints requires a value")?
                        .parse()?,
                );
            }
            "--checkpoint-min-step" => {
                i += 1;
                checkpoint_min_step = Some(
                    args.get(i)
                        .ok_or("--checkpoint-min-step requires a value")?
                        .parse()?,
                );
            }
            "-cram" | "--cache-ram" => {
                let flag = args[i].as_str();
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| format!("{flag} requires a value"))?;
                cache_ram_mib = Some(
                    raw.parse()
                        .map_err(|err| format!("invalid {flag} `{raw}`: {err}"))?,
                );
            }
            "--cache-disk" => {
                i += 1;
                disk_flags.dir = Some(PathBuf::from(
                    args.get(i).ok_or("--cache-disk requires a value")?,
                ));
            }
            "--cache-disk-mib" => {
                i += 1;
                let raw = args.get(i).ok_or("--cache-disk-mib requires a value")?;
                disk_flags.mib = Some(
                    raw.parse::<u64>()
                        .map_err(|err| format!("invalid --cache-disk-mib `{raw}`: {err}"))?,
                );
            }
            "--cache-disk-min-free-pct" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("--cache-disk-min-free-pct requires a value")?;
                disk_flags.min_free_pct =
                    Some(raw.parse::<f64>().map_err(|err| {
                        format!("invalid --cache-disk-min-free-pct `{raw}`: {err}")
                    })?);
            }
            "--cache-disk-queue" => {
                i += 1;
                let raw = args.get(i).ok_or("--cache-disk-queue requires a value")?;
                disk_flags.queue = Some(
                    raw.parse::<usize>()
                        .map_err(|err| format!("invalid --cache-disk-queue `{raw}`: {err}"))?,
                );
            }
            "--cache-disk-stream-mib" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("--cache-disk-stream-mib requires a value")?;
                disk_flags.stream_mib =
                    Some(raw.parse::<u64>().map_err(|err| {
                        format!("invalid --cache-disk-stream-mib `{raw}`: {err}")
                    })?);
            }
            "--shutdown-timeout-ms" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("--shutdown-timeout-ms requires a value")?;
                shutdown_timeout_ms = Some(
                    raw.parse::<u64>()
                        .map_err(|err| format!("invalid --shutdown-timeout-ms `{raw}`: {err}"))?,
                );
            }
            "--parallel" => {
                i += 1;
                parallel = args.get(i).ok_or("--parallel requires a value")?.parse()?;
                parallel_explicit = true;
            }
            "--api-key" => {
                i += 1;
                raw_api_keys.push(args.get(i).ok_or("--api-key requires a value")?.clone());
            }
            "--api-key-file" => {
                i += 1;
                api_key_files.push(PathBuf::from(
                    args.get(i).ok_or("--api-key-file requires a value")?,
                ));
            }
            "--api-key-env" => {
                i += 1;
                api_key_env = Some(args.get(i).ok_or("--api-key-env requires a value")?.clone());
            }
            "--client-classes" => {
                i += 1;
                client_classes_path = Some(PathBuf::from(
                    args.get(i).ok_or("--client-classes requires a value")?,
                ));
            }
            "--signals-salt-env" => {
                i += 1;
                signals_salt_env = Some(
                    args.get(i)
                        .ok_or("--signals-salt-env requires a value")?
                        .clone(),
                );
            }
            "--static-dir" => {
                i += 1;
                static_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--static-dir requires a value")?,
                ));
            }
            "--default-max-tokens" => {
                i += 1;
                default_max_tokens = args
                    .get(i)
                    .ok_or("--default-max-tokens requires a value")?
                    .parse()?;
            }
            "--metrics" => {
                endpoint_metrics = true;
            }
            "--temp" | "--temperature" => {
                i += 1;
                default_sampling.temperature =
                    args.get(i).ok_or("--temp requires a value")?.parse()?;
            }
            "--top-p" => {
                i += 1;
                default_sampling.top_p = args.get(i).ok_or("--top-p requires a value")?.parse()?;
            }
            "--top-k" => {
                i += 1;
                default_sampling.top_k = args.get(i).ok_or("--top-k requires a value")?.parse()?;
            }
            "--min-p" => {
                i += 1;
                default_sampling.min_p = args.get(i).ok_or("--min-p requires a value")?.parse()?;
            }
            "--repeat-penalty" => {
                i += 1;
                default_sampling.repeat_penalty = args
                    .get(i)
                    .ok_or("--repeat-penalty requires a value")?
                    .parse()?;
            }
            "--repeat-last-n" => {
                i += 1;
                default_sampling.repeat_last_n = args
                    .get(i)
                    .ok_or("--repeat-last-n requires a value")?
                    .parse()?;
            }
            "--frequency-penalty" => {
                i += 1;
                default_sampling.frequency_penalty = args
                    .get(i)
                    .ok_or("--frequency-penalty requires a value")?
                    .parse()?;
            }
            "--presence-penalty" => {
                i += 1;
                default_sampling.presence_penalty = args
                    .get(i)
                    .ok_or("--presence-penalty requires a value")?
                    .parse()?;
            }
            "--reasoning-budget" => {
                i += 1;
                default_sampling.reasoning_budget = args
                    .get(i)
                    .ok_or("--reasoning-budget requires a value")?
                    .parse()?;
            }
            "--reasoning-budget-message" => {
                i += 1;
                default_sampling.reasoning_budget_message = args
                    .get(i)
                    .ok_or("--reasoning-budget-message requires a value")?
                    .clone();
            }
            "--expert-store" => {
                i += 1;
                expert_store = Some(
                    args.get(i)
                        .ok_or("--expert-store requires a value")?
                        .clone(),
                );
            }
            "--nvme-p2p" => {
                i += 1;
                nvme_p2p = Some(args.get(i).ok_or("--nvme-p2p requires a value")?.clone());
            }
            "--nvme-p2p-model" => {
                i += 1;
                nvme_p2p_model = Some(
                    args.get(i)
                        .ok_or("--nvme-p2p-model requires a value")?
                        .clone(),
                );
            }
            "--expert-bank-mib" => {
                i += 1;
                expert_bank_mib = Some(
                    args.get(i)
                        .ok_or("--expert-bank-mib requires a value")?
                        .parse()
                        .map_err(|_| "`--expert-bank-mib` takes a number of at least 1")?,
                );
            }
            "--expert-bank-records" => {
                i += 1;
                expert_bank_records = Some(
                    args.get(i)
                        .ok_or("--expert-bank-records requires a value")?
                        .parse()
                        .map_err(|_| "`--expert-bank-records` takes a number of at least 1")?,
                );
            }
            "--expert-bank-lru" => {
                expert_bank_lru = true;
            }
            "--expert-snapshot" => {
                i += 1;
                expert_snapshot = Some(
                    args.get(i)
                        .ok_or("--expert-snapshot requires a value")?
                        .clone(),
                );
            }
            "--expert-store-snapshot" => {
                i += 1;
                expert_store_snapshot = Some(
                    args.get(i)
                        .ok_or("--expert-store-snapshot requires a value")?
                        .clone(),
                );
            }
            "--expert-snapshot-every" => {
                i += 1;
                expert_snapshot_every = Some(
                    args.get(i)
                        .ok_or("--expert-snapshot-every requires a value")?
                        .clone(),
                );
            }
            "--expert-reserve-mib" | "--expert-store-reserve-mib" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("--expert-reserve-mib requires a value")?
                    .clone();
                valve_flags.reserve_mib = Some(raw.parse().map_err(|_| {
                    format!("`--expert-reserve-mib` takes a number of MiB, not `{raw}`")
                })?);
            }
            "--expert-valve-floor" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("--expert-valve-floor requires a value")?
                    .clone();
                valve_flags.floor = Some(raw.parse().map_err(|_| {
                    format!("`--expert-valve-floor` takes a floor of 0..=100, not `{raw}`")
                })?);
            }
            "--expert-valve-interval-ms" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("--expert-valve-interval-ms requires a value")?
                    .clone();
                valve_flags.interval_ms = Some(raw.parse().map_err(|_| {
                    format!(
                        "`--expert-valve-interval-ms` takes a number of milliseconds, not `{raw}`"
                    )
                })?);
            }
            "--expert-valve-regrow-secs" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("--expert-valve-regrow-secs requires a value")?
                    .clone();
                valve_flags.regrow_secs = Some(raw.parse().map_err(|_| {
                    format!("`--expert-valve-regrow-secs` takes a number of seconds, not `{raw}`")
                })?);
            }
            "--expert-lfu-half-life" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("--expert-lfu-half-life requires a value")?
                    .clone();
                lfu_half_life = Some(raw.parse().map_err(|_| {
                    format!("`--expert-lfu-half-life` takes a half-life of at least 1, not `{raw}`")
                })?);
            }
            "--expert-second-chance" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("--expert-second-chance requires a value")?
                    .clone();
                second_chance = Some(raw.parse().map_err(|_| {
                    format!("`--expert-second-chance` takes a reprieve of 0..=255, not `{raw}`")
                })?);
            }
            "--elastic-kv" => {
                elastic_flags.enabled = Some(true);
            }
            "--elastic-kv-refuse" => {
                elastic_flags.refuse = Some(true);
            }
            "--elastic-kv-refuse=false" | "--elastic-kv-refuse=0" => {
                elastic_flags.refuse = Some(false);
            }
            "--elastic-kv-floor-mib" => {
                i += 1;
                elastic_flags.floor_mib = Some(
                    args.get(i)
                        .ok_or("--elastic-kv-floor-mib requires a value")?
                        .parse()?,
                );
            }
            "--elastic-kv-stream-max" => {
                i += 1;
                elastic_flags.stream_max = Some(
                    args.get(i)
                        .ok_or("--elastic-kv-stream-max requires a value")?
                        .parse()?,
                );
            }
            "--elastic-kv-floor-cells" => {
                i += 1;
                elastic_flags.floor_cells = Some(
                    args.get(i)
                        .ok_or("--elastic-kv-floor-cells requires a value")?
                        .parse()?,
                );
            }
            "--elastic-kv-gen-reserve" => {
                i += 1;
                elastic_flags.gen_reserve = Some(
                    args.get(i)
                        .ok_or("--elastic-kv-gen-reserve requires a value")?
                        .parse()?,
                );
            }
            "--elastic-kv-margin" => {
                i += 1;
                elastic_flags.margin = Some(
                    args.get(i)
                        .ok_or("--elastic-kv-margin requires a value")?
                        .parse()?,
                );
            }
            "--elastic-kv-shrink" => {
                i += 1;
                elastic_flags.shrink = Some(
                    args.get(i)
                        .ok_or("--elastic-kv-shrink requires a value")?
                        .parse()?,
                );
            }
            other => return Err(format!("unknown flag `{other}` for `fwe serve`").into()),
        }
        i += 1;
    }

    if threads == 0 {
        return Err("--threads must be >= 1".into());
    }
    let mmproj_path = mmproj_path.or_else(|| {
        std::env::var("FWE_MMPROJ")
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    });
    if (image_min_tokens.is_some() || image_max_tokens.is_some()) && mmproj_path.is_none() {
        return Err("--image-min-tokens and --image-max-tokens require --mmproj <path>".into());
    }
    let ResolvedSlotLayout {
        max_seq_len,
        parallel,
        slots_n_ctx,
        ctx_per_slot_configured,
    } = resolve_slot_layout(
        max_seq_len,
        max_seq_len_explicit,
        parallel,
        parallel_explicit,
        ctx_per_slot_arg.as_deref(),
    )?;
    let slot_reserve = resolve_slot_reserve(slot_reserve_arg, |k| std::env::var(k).ok())?;
    let elastic_policy = resolve_elastic_kv(elastic_flags, &|k| std::env::var(k).ok())?;
    let ctx_checkpoints = resolve_non_negative_count(
        "--ctx-checkpoints",
        "FWE_CTX_CHECKPOINTS",
        ctx_checkpoints,
        DEFAULT_CTX_CHECKPOINTS,
        |k| std::env::var(k).ok(),
    )?;
    let checkpoint_min_step = resolve_non_negative_count(
        "--checkpoint-min-step",
        "FWE_CHECKPOINT_MIN_STEP",
        checkpoint_min_step,
        DEFAULT_CHECKPOINT_MIN_STEP,
        |k| std::env::var(k).ok(),
    )?;
    let cache_ram = resolve_cache_ram(cache_ram_mib, |k| std::env::var(k).ok())?;
    let shutdown_timeout =
        resolve_shutdown_timeout(shutdown_timeout_ms, |k| std::env::var(k).ok())?;
    let disk_settings = resolve_disk_cache(disk_flags, |k| std::env::var(k).ok())?;
    let sched = resolve_sched_policy(sched_flags)?;
    if default_max_tokens == 0 {
        return Err("--default-max-tokens must be >= 1".into());
    }
    default_sampling.validate()?;
    let use_speculative = use_mtp || spec_ngram > 0;
    if let Some(dm) = spec_draft_max {
        if !use_speculative {
            return Err("`--spec-draft-max` requires `--use-mtp` or `--spec-ngram <N>`".into());
        }
        if dm == 0 || dm >= MAX_DECODE_COLUMNS {
            return Err(
                format!("--spec-draft-max must be in 1..={}", MAX_DECODE_COLUMNS - 1).into(),
            );
        }
    }
    if fpga_bdf.is_some() && fpga_dev.is_none() {
        return Err("`--fpga-bdf` requires `--fpga-dev`".into());
    }
    let fpga_cfg =
        FpgaSplitConfig::from_cli_args(fpga_dev, fpga_share, fpga_cpu, fpga_max_k, fpga_prefill)?
            .map(|cfg| cfg.with_pci_bdf(fpga_bdf));
    if nvme_p2p_model.is_some() && nvme_p2p.is_none() {
        return Err("`--nvme-p2p-model` requires `--nvme-p2p <bdf>`".into());
    }
    if expert_store.is_some() && nvme_p2p.is_some() {
        return Err(
            "specify either `--expert-store <path>` or `--nvme-p2p <bdf>`, not both".into(),
        );
    }
    if expert_store.is_none()
        && nvme_p2p.is_none()
        && (expert_bank_mib.is_some() || expert_bank_records.is_some() || expert_bank_lru)
    {
        return Err(
            "`--expert-bank-mib` and `--expert-bank-records` size, and `--expert-bank-lru` chooses, the bank of `--expert-store`"
                .into(),
        );
    }
    let expert_snapshot_args = crate::glm5_expert_store::resolve_expert_snapshot_args(
        match (&expert_snapshot, &expert_store_snapshot) {
            (Some(one), Some(two)) if one == two => Some(one.as_str()),
            (Some(_), Some(_)) => {
                return Err(
                    "specify `--expert-snapshot` or its alias `--expert-store-snapshot`, not both"
                        .into(),
                );
            }
            (one, two) => one.as_deref().or(two.as_deref()),
        },
        expert_snapshot_every.as_deref(),
        expert_store.is_some(),
        |name| std::env::var(name).ok(),
    )?;
    let valve_config = crate::glm5_expert_store::resolve_expert_valve_args(
        valve_flags,
        expert_store.is_some(),
        |name| std::env::var(name).ok(),
    )?;
    let (half_life, second_chance) = crate::glm5_expert_store::resolve_expert_bank_policy_args(
        lfu_half_life,
        second_chance,
        expert_bank_lru,
        expert_store.is_some() || nvme_p2p.is_some(),
        |name| std::env::var(name).ok(),
    )?;
    let mut expert_store_options = match (&expert_store, &nvme_p2p) {
        (Some(path), None) => Some(crate::glm5_expert_store::ExpertStoreOptions::new(
            PathBuf::from(path),
            expert_bank_mib,
            expert_bank_records,
            expert_bank_lru,
        )?),
        (None, Some(bdf)) => Some(crate::glm5_expert_store::ExpertStoreOptions::new_nvme_p2p(
            bdf.clone(),
            nvme_p2p_model,
            expert_bank_mib,
            expert_bank_records,
            expert_bank_lru,
        )?),
        _ => None,
    };
    if let (Some(options), Some((path, every))) =
        (expert_store_options.as_mut(), expert_snapshot_args)
    {
        *options = options.clone().with_snapshot(Some(path), every)?;
    }
    if let Some(options) = expert_store_options.as_mut() {
        *options = options
            .clone()
            .with_bank_policy(half_life, second_chance)
            .with_valve(valve_config, None);
    }
    let auth = resolve_auth_policy(
        &raw_api_keys,
        &api_key_files,
        api_key_env.as_deref(),
        client_classes_path.as_deref(),
        |k| std::env::var(k).ok(),
    )?;
    let signals_salt = match signals_salt_env {
        Some(var_name) => {
            let val = std::env::var(&var_name).map_err(|_| {
                format!(
                    "environment variable `{var_name}` required by --signals-salt-env is not set"
                )
            })?;
            let trimmed = val.trim();
            if trimmed.is_empty() {
                return Err(format!("environment variable `{var_name}` is empty").into());
            }
            // The salt string keys BLAKE3 through its own digest, so any passphrase
            // length works and the key never appears in the emitted hashes.
            let mut key = [0u8; 32];
            key.copy_from_slice(blake3::hash(trimmed.as_bytes()).as_bytes());
            Some(key)
        }
        None => None,
    };
    let canonical_static = match static_dir {
        Some(dir) => {
            let canon = fs::canonicalize(&dir)
                .map_err(|err| format!("invalid --static-dir `{}`: {err}", dir.display()))?;
            if !canon.is_dir() {
                return Err(format!("--static-dir `{}` is not a directory", dir.display()).into());
            }
            Some(canon)
        }
        None => None,
    };

    let gpu_vram_bytes = gpu_vram_mib
        .checked_mul(1024 * 1024)
        .ok_or("--gpu-vram-mib overflow")?;

    // Arm immediate `128 + sig` termination on SIGINT/SIGTERM while the checkpoint and
    // expert store load, so Ctrl-C or a container stop during a multi-minute load exits
    // at once (including when running as PID 1, where default dispositions are ignored).
    let mut shutdown_guard = fwe_formats::signal_os::arm_process_shutdown()?;
    let t_load = Instant::now();
    let registry = ModelLoaderRegistry::builtin()?;
    let (arch, checkpoint) = ModelCheckpoint::open(gguf_path)?;
    let _ = registry.resolve(&arch)?;
    let dialect = select_chat_dialect(&arch)?;
    default_sampling.validate_for_dialect(dialect.as_ref())?;
    let page_bytes = u64::try_from(fwe_expert_store::page_size()?.bytes())?;
    let mut model_weights = signals::weights_identity(&checkpoint, page_bytes)?;
    let elastic_allocator: Option<std::sync::Arc<dyn fwe_core::elastic::ElasticAllocator>> =
        elastic_policy.is_enabled().then(|| {
            std::sync::Arc::new(fwe_expert_store::elastic_vm::VirtualElasticAllocator)
                as std::sync::Arc<dyn fwe_core::elastic::ElasticAllocator>
        });
    let LoadedEngine {
        tokenizer,
        engine,
        kv_precision: resolved_kv,
        compute_placement,
    } = registry.load_opened(
        &arch,
        checkpoint,
        EngineLoadOptions {
            threads,
            max_seq_len,
            kv_precision,
            gpu_vram_bytes,
            gpu_backend,
            glm_prefill_policy,
            initial_slots: parallel.max(1),
            fpga_cfg: fpga_cfg.as_ref(),
            use_speculative,
            accel_qsa: !no_cuda_qsa,
            mmap_release_after_use: false,
            expert_store: expert_store_options.as_ref(),
            allocator: elastic_allocator,
        },
    )?;
    let vision = match mmproj_path {
        Some(ref path) => {
            let text_cfg = engine.glm5_text_config().ok_or_else(|| {
                format!(
                    "--mmproj requires a `glm5-next` text model, got `{}`",
                    engine.arch_label()
                )
            })?;
            let mmproj = fwe_formats::mmproj::LoadedGlm5Mmproj::open(path)?;
            mmproj.require_text_compatibility(text_cfg)?;
            let active_vision_cfg = mmproj
                .vision_config()
                .with_token_budget(image_min_tokens, image_max_tokens)?;
            model_weights = vision::vision_model_weights_identity(
                &model_weights,
                &mmproj.weights_digest(),
                &active_vision_cfg,
            );
            Some(Arc::new(vision::VisionProcessor::new(
                mmproj,
                active_vision_cfg,
                text_cfg.hidden(),
                threads,
            )?))
        }
        None => None,
    };
    if parallel > 1 && !engine.supports_multi_slot() {
        return Err(
            "--parallel above 1 needs multi-slot conversation state, which this single-conversation GPU backend does not support"
                .into(),
        );
    }
    let order_id = serve_order_id(compute_placement);
    let cache_key = build_engine_disk_cache_key(
        &*engine,
        &EngineDiskCacheKeyArgs {
            model_weights: &model_weights,
            order_id: order_id.as_deref(),
            placement: compute_placement,
            gpu_vram_bytes,
            accel_qsa: !no_cuda_qsa,
            fpga_cfg: fpga_cfg.as_ref(),
            resolved_kv,
            use_mtp,
        },
    );
    let load_secs = t_load.elapsed().as_secs_f64();

    if use_mtp && !engine.has_mtp() {
        return Err("`--use-mtp` requested, but GGUF checkpoint has no MTP draft weights".into());
    }
    let vocab_size = engine.vocab_size();
    let fallback_eos = engine.eos_token_id();
    let stop_token_ids = dialect.stop_token_ids(&tokenizer, fallback_eos);

    let model_alias = alias.unwrap_or_else(|| {
        gguf_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(engine.arch_label())
            .to_owned()
    });
    let model_path_label = gguf_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf")
        .to_owned();
    let created_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    eprintln!(
        "{}",
        engine.format_load_summary(
            load_secs,
            resolved_kv,
            &format!(
                "alias={model_alias}, dialect={} (tool_tag={}), ctx={max_seq_len}, parallel={parallel}, mtp={use_mtp}, ngram={spec_ngram}, auth={}, auth_keys={}, classes_top={}, reserve={slot_reserve}",
                dialect.id(),
                dialect.tool_call_grammar().open_tag(),
                auth.is_enabled(),
                auth.key_count(),
                auth.classes().top(),
            ),
        )
    );

    // Seeded before the listener binds, so the first scrape after startup already reports
    // the bank's shape and what the startup restore read back.
    let expert_seed = engine.expert_store_stats();
    let listener = TcpListener::bind((host.as_str(), port))?;
    // Switch from immediate startup exit to latched graceful drain before publishing
    // the listening address or accepting connections: the first signal drains active
    // requests and flushes the prompt cache, and a second signal force-exits.
    let signal_watch = shutdown_guard.enter_graceful_drain();
    eprintln!("fwe serve listening on http://{}", listener.local_addr()?);

    let tokenizer = Arc::new(tokenizer);
    let slot_contexts_for_engine = slots_n_ctx.clone();
    let cfg = ServerConfig {
        model_alias,
        model_path_label,
        model_weights,
        order_id,
        slot: SlotSettings {
            max_seq_len,
            use_mtp,
            spec_ngram,
            spec_draft_max,
            ctx_checkpoints,
            checkpoint_min_step,
            cache_ram,
        },
        parallel,
        slots_n_ctx,
        ctx_per_slot_configured,
        ctx_slot_headroom,
        slot_reserve,
        sched,
        default_max_tokens,
        default_sampling,
        auth,
        signals_salt,
        instance: server_instance()?,
        static_dir: canonical_static,
        created_unix,
        endpoint_metrics,
        elastic: elastic_policy,
        shutdown_timeout,
        shutdown: ShutdownSignal::from_os_watch(signal_watch),
    };
    let settings = cfg.slot;
    let (shared, jobs) = start_http(
        listener,
        cfg,
        Arc::clone(&tokenizer),
        dialect,
        vision,
        expert_seed,
    )?;
    // The engine stays on this thread, the one that initialized the CUDA context.
    let elastic_state = elastic_policy.is_enabled().then(|| {
        elastic_kv::ElasticKvState::new(
            elastic_policy,
            Arc::new(fwe_expert_store::elastic_vm::host_mem_available_bytes),
            engine.kv_bytes_per_cell(),
            parallel,
        )
    });
    let mut slot = ModelSlot::with_slot_contexts(
        engine,
        settings,
        tokenizer,
        vocab_size,
        stop_token_ids,
        &slot_contexts_for_engine,
        elastic_state,
    )?;
    if let Some(disk_settings) = disk_settings
        && let Some(disk) = PromptCacheDisk::open(DiskCacheConfig {
            settings: disk_settings,
            key: cache_key,
        })?
    {
        slot.set_disk_prompt_cache(disk);
    }
    run_slot_worker(&mut slot, &shared, jobs);
    // The worker has returned and dropped the job receiver: stop the acceptor, give
    // in-flight HTTP responses up to 250 ms to finish their writes, then drop the slot
    // — stopping the disk writer and releasing the cache directory's lock — before exit.
    shared.stop_http(Duration::from_millis(250));
    drop(slot);
    Ok(())
}

/// Inputs determining whether two `fwe serve` instances produce bit-compatible sequence
/// state on disk.
#[derive(Debug, Clone, Copy)]
pub(super) struct DiskCacheKeyInputs<'a> {
    pub(super) arch_label: &'a str,
    pub(super) model_weights: &'a str,
    pub(super) order_id: Option<&'a str>,
    pub(super) placement: ComputePlacement,
    pub(super) cpu_arch: &'a str,
    pub(super) cpu_kernel: &'a str,
    pub(super) gpu_vram_bytes: u64,
    pub(super) accel_qsa: bool,
    pub(super) fpga_fingerprint: Option<&'a str>,
    pub(super) realized_placement: &'a str,
    pub(super) resolved_kv: KvPrecision,
    pub(super) use_mtp: bool,
}

/// Loaded-engine placement arguments bound into [`build_engine_disk_cache_key`].
#[derive(Debug, Clone, Copy)]
pub(super) struct EngineDiskCacheKeyArgs<'a> {
    pub(super) model_weights: &'a str,
    pub(super) order_id: Option<&'a str>,
    pub(super) placement: ComputePlacement,
    pub(super) gpu_vram_bytes: u64,
    pub(super) accel_qsa: bool,
    pub(super) fpga_cfg: Option<&'a FpgaSplitConfig>,
    pub(super) resolved_kv: KvPrecision,
    pub(super) use_mtp: bool,
}

/// Builds the on-disk prompt-cache compatibility key from a loaded [`EngineHandle`] and its
/// resolved placement flags.
pub(super) fn build_engine_disk_cache_key(
    engine: &dyn crate::engine::EngineHandle,
    args: &EngineDiskCacheKeyArgs<'_>,
) -> String {
    let fpga_fingerprint = args.fpga_cfg.map(FpgaSplitConfig::placement_fingerprint);
    let realized_placement = engine.realized_placement_fingerprint();
    disk_cache_compatibility_key(&DiskCacheKeyInputs {
        arch_label: engine.arch_label(),
        model_weights: args.model_weights,
        order_id: args.order_id,
        placement: args.placement,
        cpu_arch: std::env::consts::ARCH,
        cpu_kernel: fwe_backend_cpu::active_cpu_kernel_label(),
        gpu_vram_bytes: args.gpu_vram_bytes,
        accel_qsa: args.accel_qsa,
        fpga_fingerprint: fpga_fingerprint.as_deref(),
        realized_placement: &realized_placement,
        resolved_kv: args.resolved_kv,
        use_mtp: args.use_mtp,
    })
}

/// Builds the on-disk prompt-cache compatibility key binding every persisted `FWED` file to
/// the exact model architecture, weights digest, arithmetic order (the canonical
/// [`ReferenceOrder`] when single-backend tracked, or a full configured + realized
/// placement and CPU-kernel fingerprint when untracked so cross-placement restores are
/// refused), KV precision, and MTP draft-weight activation.
pub(super) fn disk_cache_compatibility_key(inputs: &DiskCacheKeyInputs<'_>) -> String {
    let DiskCacheKeyInputs {
        arch_label,
        model_weights,
        order_id,
        placement,
        cpu_arch,
        cpu_kernel,
        gpu_vram_bytes,
        accel_qsa,
        fpga_fingerprint,
        realized_placement,
        resolved_kv,
        use_mtp,
    } = *inputs;
    let order_field = match order_id {
        Some(id) => id.to_owned(),
        None => format!(
            "untracked(cpu={cpu_arch}/{cpu_kernel},placement={placement:?},gpu_vram={gpu_vram_bytes},accel_qsa={accel_qsa},fpga={},realized=[{realized_placement}])",
            fpga_fingerprint.unwrap_or("none"),
        ),
    };
    format!(
        "{arch_label}|weights={model_weights}|order={order_field}|kv={resolved_kv:?}|mtp={use_mtp}"
    )
}

/// Every token's raw byte piece, indexed by token id up to `vocab_size`: the grammar's
/// view of a tokenizer's vocabulary. Tokens the tokenizer does not know (padded engine
/// vocabularies) carry empty pieces and are never grammar-viable.
pub(super) fn grammar_vocab_pieces(
    tokenizer: &BpeTokenizer,
    vocab_size: usize,
) -> Result<Vec<Vec<u8>>, String> {
    let mut pieces = Vec::with_capacity(vocab_size);
    for id in 0..vocab_size {
        let Ok(id) = u32::try_from(id) else {
            return Err("vocabulary size exceeds the token id range".to_owned());
        };
        pieces.push(tokenizer.decode_token_bytes(id, false).unwrap_or_default());
    }
    Ok(pieces)
}

/// Starts the acceptor thread on `listener` and returns the shared state plus the job queue a
/// slot worker drains with [`run_slot_worker`].
fn start_http(
    listener: TcpListener,
    cfg: ServerConfig,
    tokenizer: Arc<BpeTokenizer>,
    dialect: Arc<dyn ChatDialect>,
    vision: Option<Arc<vision::VisionProcessor>>,
    expert_store: Option<crate::glm5_expert_store::ExpertStoreStats>,
) -> io::Result<(Arc<SharedState>, mpsc::Receiver<InferenceJob>)> {
    let (job_tx, job_rx) = mpsc::sync_channel::<InferenceJob>(MAX_CONCURRENT_CONNS);
    let slots = (0..cfg.parallel)
        .map(|_| Mutex::new(PublishedSlot::default()))
        .collect();
    let mut metrics = MetricsState::default();
    metrics.init();
    metrics.set_expert_store(expert_store);
    let grammar_vocab = grammar_vocab_pieces(&tokenizer, tokenizer.vocab_size())
        .and_then(|pieces| {
            GrammarVocab::new(pieces, tokenizer.eos_token_ids())
                .map(Arc::new)
                .map_err(|err| format!("grammar vocabulary: {err}"))
        })
        .map_err(io::Error::other)?;
    listener.set_nonblocking(true)?;
    let shared = Arc::new(SharedState {
        cfg,
        tokenizer,
        dialect,
        vision,
        grammar_vocab,
        job_tx: Mutex::new(job_tx),
        slots,
        rates: Mutex::new(RateTracker::default()),
        queue_depth: Arc::new(AtomicUsize::new(0)),
        draining: AtomicBool::new(false),
        active_conns: AtomicUsize::new(0),
        request_counter: AtomicU64::new(1),
        metrics: Mutex::new(metrics),
        accept_stop: AtomicBool::new(false),
        accept_thread: Mutex::new(None),
        conns_lock: Mutex::new(()),
        conns_cv: Condvar::new(),
    });

    let accept_state = Arc::clone(&shared);
    let accept_handle = std::thread::Builder::new()
        .name("fwe-accept".into())
        .spawn(move || {
            loop {
                if accept_state.accept_stop.load(Ordering::Acquire) {
                    break;
                }
                let mut stream = match listener.accept() {
                    Ok((s, _peer)) => {
                        if let Err(err) = s.set_nonblocking(false) {
                            eprintln!("accept configure error: {err}");
                            continue;
                        }
                        s
                    }
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                        if let Err(poll_err) = fwe_formats::signal_os::poll_listener_readable(
                            &listener,
                            ACCEPT_POLL_INTERVAL,
                        ) {
                            eprintln!("accept poll error: {poll_err}");
                            std::thread::sleep(ACCEPT_POLL_INTERVAL);
                        }
                        continue;
                    }
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => {
                        eprintln!("accept error: {err}");
                        std::thread::sleep(ACCEPT_POLL_INTERVAL);
                        continue;
                    }
                };
                let prev = accept_state.active_conns.fetch_add(1, Ordering::AcqRel);
                if prev >= MAX_CONCURRENT_CONNS {
                    accept_state.decrement_active_conns();
                    let _ = stream.set_write_timeout(Some(REJECT_WRITE_TIMEOUT));
                    let _ = write_json_response(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        &json!({"error": {"message": "too many concurrent connections", "type": "server_error"}}),
                    );
                    continue;
                }
                let state = Arc::clone(&accept_state);
                if let Err(err) = std::thread::Builder::new()
                    .name("fwe-http".into())
                    .spawn(move || {
                        let _guard = ConnGuard { state: &state };
                        handle_connection(&state, stream);
                    })
                {
                    accept_state.decrement_active_conns();
                    eprintln!("failed to spawn HTTP worker thread: {err}");
                }
            }
        })?;
    *shared
        .accept_thread
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(accept_handle);
    Ok((shared, job_rx))
}

/// A request admitted into a conversation of the engine.
struct ActiveJob {
    /// The conversation serving the request; `None` once it is retired and only events are
    /// left to deliver.
    seq: Option<SeqId>,
    cancel: Arc<AtomicBool>,
    event_tx: mpsc::SyncSender<StreamEvent>,
    /// Events the client's channel had no room for yet, oldest first.
    backlog: VecDeque<StreamEvent>,
    /// Rounds the request spent decoding and the sum of active-conversation counts over
    /// them, for the average-concurrency figure the decode rate is recorded under.
    busy_rounds: u64,
    busy_sum: u64,
    /// The request's prefix-chain context (`§Generated assistant turn`).
    chain: Option<ChainRequest>,
    /// The state last published for the request's conversation, so a step that leaves it
    /// unchanged writes nothing.
    published: RequestPhase,
    /// The generated answer accumulated from every delta of this request: at retire it
    /// becomes the assistant message the server answers with, which the slot's resident
    /// chain is derived from.
    content: String,
    reasoning: String,
}

impl ActiveJob {
    /// Hands queued events to the client's channel until it is full. Returns `false` while some
    /// remain. A client that is gone cancels the request and drops its events.
    fn flush(&mut self) -> bool {
        while let Some(event) = self.backlog.pop_front() {
            match self.event_tx.try_send(event) {
                Ok(()) => {}
                Err(mpsc::TrySendError::Full(event)) => {
                    self.backlog.push_front(event);
                    return false;
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    self.cancel.store(true, Ordering::Release);
                    self.backlog.clear();
                }
            }
        }
        true
    }
}

/// Pause between rounds in which no conversation could move because every client's channel
/// was full.
const STALLED_ROUND_PAUSE: Duration = Duration::from_millis(1);

/// One deferred unpinned request in the worker's class-ordered wait list.
struct WaitingJob {
    arrival_seq: u64,
    job: InferenceJob,
}

/// Evaluates and admits or refuses a pinned request immediately (`§Slot pinning`), dropping
/// its [`QueueTicket`] so it never enters the deferred wait list.
fn admit_pinned_job(
    engine: &mut dyn SlotEngine,
    shared: &SharedState,
    job: InferenceJob,
    arrival_seq: u64,
    active: &mut Vec<ActiveJob>,
) {
    let InferenceJob {
        request,
        requested_max_tokens: _,
        priority,
        chain,
        pin,
        cancel,
        event_tx,
        ticket,
    } = job;
    drop(ticket);
    if cancel.load(Ordering::Acquire) {
        return;
    }
    let Some(pin) = pin else {
        return;
    };
    let choice = {
        let infos = engine.slot_infos();
        evaluate_pin(&infos, pin, request.prompt_tokens.len())
    };
    match choice {
        PinChoice::Run(id_slot) => {
            let prompt_len = request.prompt_tokens.len();
            match engine.admit_at(id_slot, request, priority, arrival_seq) {
                Ok(Admission { seq, epoch }) => {
                    publish_admission(shared, seq, epoch, prompt_len);
                    active.push(ActiveJob {
                        seq: Some(seq),
                        cancel,
                        event_tx,
                        backlog: VecDeque::new(),
                        busy_rounds: 0,
                        busy_sum: 0,
                        chain,
                        published: RequestPhase::Prefill,
                        content: String::new(),
                        reasoning: String::new(),
                    });
                }
                Err(slot::AdmitError::Unavailable(msg)) => {
                    publish_elastic_refusal_state(engine, shared, id_slot);
                    let _ = event_tx.send(StreamEvent::Unavailable(msg));
                }
                Err(err) => {
                    let _ = event_tx.send(StreamEvent::Finished(Err(err.to_string())));
                }
            }
        }
        PinChoice::Refused(PinRefusal::Conflict(conflict)) => {
            let _ = event_tx.send(StreamEvent::Refused(conflict));
        }
        PinChoice::Refused(PinRefusal::NoSuchSlot(id)) => {
            let _ = event_tx.send(StreamEvent::Finished(Err(format!(
                "fwe_slot.id {id} does not exist"
            ))));
        }
    }
}

/// Admits an unpinned job into `target_seq` selected by [`select_unpinned_whole_prefix`],
/// dropping its [`QueueTicket`].
fn admit_planned_job(
    engine: &mut dyn SlotEngine,
    shared: &SharedState,
    target_seq: SeqId,
    job: InferenceJob,
    arrival_seq: u64,
    active: &mut Vec<ActiveJob>,
) {
    let InferenceJob {
        request,
        requested_max_tokens: _,
        priority,
        chain,
        pin: _,
        cancel,
        event_tx,
        ticket,
    } = job;
    drop(ticket);
    if cancel.load(Ordering::Acquire) {
        return;
    }
    let prompt_len = request.prompt_tokens.len();
    match engine.admit_at(target_seq, request, priority, arrival_seq) {
        Ok(Admission { seq, epoch }) => {
            publish_admission(shared, seq, epoch, prompt_len);
            active.push(ActiveJob {
                seq: Some(seq),
                cancel,
                event_tx,
                backlog: VecDeque::new(),
                busy_rounds: 0,
                busy_sum: 0,
                chain,
                published: RequestPhase::Prefill,
                content: String::new(),
                reasoning: String::new(),
            });
        }
        Err(slot::AdmitError::Unavailable(msg)) => {
            publish_elastic_refusal_state(engine, shared, target_seq);
            let _ = event_tx.send(StreamEvent::Unavailable(msg));
        }
        Err(err) => {
            let _ = event_tx.send(StreamEvent::Finished(Err(err.to_string())));
        }
    }
}

/// Synchronizes `/fwe/v1/signals` after an elastic admission refusal: when non-floor mode
/// yielded and cleared the slot (`n_tokens == 0`), publishes the bumped epoch with an idle
/// empty resident chain; when floor mode preserved a resident conversation (`n_tokens > 0`),
/// leaves the slot's published `epoch`, `cached_tokens`, and `prefix` chain untouched.
fn publish_elastic_refusal_state(engine: &mut dyn SlotEngine, shared: &SharedState, seq: SeqId) {
    let (epoch, n_tokens) = engine
        .slot_infos()
        .into_iter()
        .find(|info| info.id == seq)
        .map(|info| (info.epoch, info.prompt_tokens.len()))
        .unwrap_or((0, 0));
    if n_tokens == 0 {
        publish_slot_admission_state(shared, seq, epoch, SlotState::Idle(None), 0);
    }
}

/// Moves generating conversations that filled their slot (`outgrows_slot`) into the smallest
/// larger free unreserved slot (`larger_free_slot`) before newly waiting requests take free
/// slots. When no larger slot is free (or the remaining free slots are reserved for a higher
/// class), the conversation stays put and finishes cleanly at its slot's `n_ctx` boundary.
fn move_outgrown_conversations(
    engine: &mut dyn SlotEngine,
    shared: &SharedState,
    active: &mut [ActiveJob],
) {
    for job in active.iter_mut() {
        let Some(cur_seq) = job.seq else {
            continue;
        };
        let dst_opt = {
            let infos = engine.slot_infos();
            if !infos
                .iter()
                .find(|s| s.id == cur_seq)
                .is_some_and(outgrows_slot)
            {
                None
            } else {
                larger_free_slot(
                    &infos,
                    cur_seq,
                    shared.cfg.slot_reserve,
                    shared.cfg.auth.classes(),
                )
            }
        };
        if let Some(dst_seq) = dst_opt {
            match engine.move_conversation(cur_seq, dst_seq) {
                Ok(Admission { seq, epoch }) => {
                    job.seq = Some(seq);
                    publish_slot_state(
                        shared,
                        cur_seq,
                        SlotState::Idle(None),
                        engine.resident_len(cur_seq),
                    );
                    publish_slot_admission_state(
                        shared,
                        seq,
                        epoch,
                        busy_state(job.published),
                        engine.resident_len(seq),
                    );
                }
                Err(err) => {
                    eprintln!("conversation move {cur_seq} -> {dst_seq} failed: {err}");
                }
            }
        }
    }
}

/// Settles `job` after one prefill or decode step on `seq` returned `status`: updates published
/// slot state (and decode-concurrency accounting when `is_decode_round`), or retires `seq`,
/// publishes its idle resident chain, records measured rates, and queues `StreamEvent::Finished`
/// in `job.backlog` so round metrics merge into `shared.metrics` before events flush to clients.
fn settle_active_job(
    engine: &mut dyn SlotEngine,
    shared: &SharedState,
    job: &mut ActiveJob,
    seq: SeqId,
    status: Result<StepStatus, String>,
    is_decode_round: bool,
    round_decoding: usize,
) {
    let outcome = match status {
        Ok(StepStatus::Running) => {
            if let Some(phase) = engine.request_phase(seq) {
                if is_decode_round && phase == RequestPhase::Decode {
                    job.busy_sum += round_decoding as u64;
                    job.busy_rounds += 1;
                }
                if phase != job.published {
                    job.published = phase;
                    publish_slot_state(shared, seq, busy_state(phase), engine.resident_len(seq));
                }
            }
            return;
        }
        Ok(StepStatus::Finished) => engine.retire(seq),
        Err(err) => {
            let _ = engine.retire(seq);
            // A mid-decode elastic refusal streams a `503` refusal for THIS request
            // only, leaving every other conversation in the batch untouched: the slot
            // publishes idle and empty (the step cleared and shrank it).
            if elastic_kv::is_unavailable(&err) {
                publish_slot_state(shared, seq, SlotState::Idle(None), engine.resident_len(seq));
                job.seq = None;
                job.backlog.push_back(StreamEvent::Unavailable(err));
                return;
            }
            Err(err)
        }
    };
    job.seq = None;
    let resident = match &outcome {
        Ok(out) => job.chain.as_ref().and_then(|chain| {
            let turn = routes::assistant_message(&job.content, &job.reasoning, &out.tool_calls);
            let committed = engine.reusable_prefix(seq)?;
            chain.resident(
                &*shared.dialect,
                &shared.tokenizer,
                shared.cfg.signals_salt.as_ref(),
                &turn,
                committed,
            )
        }),
        Err(_) => None,
    };
    publish_slot_state(
        shared,
        seq,
        SlotState::Idle(resident),
        engine.resident_len(seq),
    );
    if let Ok(out) = &outcome {
        record_rates(shared, out, round_decoding, job.busy_rounds, job.busy_sum);
    }
    job.backlog.push_back(StreamEvent::Finished(outcome));
}

/// Folds pending engine metrics into `shared.metrics` and closes the prompt wall-time window
/// once no active conversation remains in prefill (`metrics_flush_idle`).
fn drain_round_metrics(engine: &mut dyn SlotEngine, shared: &SharedState, active: &[ActiveJob]) {
    let all_idle = active.iter().all(|job| {
        job.seq
            .is_none_or(|seq| engine.request_phase(seq) != Some(RequestPhase::Prefill))
    });
    let metrics = engine.take_metrics();
    if let Ok(mut shared_metrics) = shared.metrics.lock() {
        shared_metrics.merge(metrics);
        shared_metrics.settle_prompt_window(all_idle);
    }
}

/// Refuses a request the worker never admitted: releases its queue count and, unless the
/// client already cancelled, tells it the worker is shutting down (the HTTP side answers
/// `503 Service Unavailable`).
fn refuse_unstarted_for_shutdown(job: InferenceJob) {
    let refused = !job.cancel.load(Ordering::Acquire);
    let event =
        refused.then(|| StreamEvent::Unavailable("inference worker is shutting down".to_owned()));
    let InferenceJob { event_tx, .. } = job;
    // The job's remaining fields — its `queue_depth` ticket included — drop here.
    if let Some(event) = event {
        let _ = event_tx.send(event);
    }
}

/// Drains every unpopped job from `jobs`, refusing each, and reports whether the queue
/// is still open.
fn refuse_queued_jobs_for_shutdown(jobs: &mpsc::Receiver<InferenceJob>) -> bool {
    let mut open = true;
    loop {
        match jobs.try_recv() {
            Ok(job) => refuse_unstarted_for_shutdown(job),
            Err(mpsc::TryRecvError::Empty) => break,
            Err(mpsc::TryRecvError::Disconnected) => {
                open = false;
                break;
            }
        }
    }
    open
}

/// Flushes idle conversations and the RAM prompt cache to the disk tier, then refuses
/// any job that entered `jobs` while the flush ran before dropping the receiver.
fn finish_worker_shutdown(engine: &mut dyn SlotEngine, jobs: mpsc::Receiver<InferenceJob>) {
    engine.shutdown_flush();
    let _ = refuse_queued_jobs_for_shutdown(&jobs);
}

/// Runs queued jobs on `engine` until every job sender is gone, or until a graceful
/// shutdown drains them within `cfg.shutdown_timeout`.
///
/// Admits jobs through [`select_unpinned_whole_prefix`] and [`reserve_defers`], then executes
/// isolated rounds planned by [`plan_round`]: each round runs either one prompt prefill chunk
/// on a single conversation or one decode batch across up to `MAX_DECODE_COLUMNS` generating
/// conversations, never both. A pinned request is examined the moment it is read: it is
/// admitted to its slot or refused with the conflict, never held (`§Slot pinning`). Unpinned
/// requests that cannot run yet — because every fitting slot is busy, or because the remaining
/// free slots are reserved for the top client class — stay in `waiting` ordered by highest
/// [`ClassPriority`] first and arrival order second, keeping their [`QueueTicket`] so both
/// `queue_depth` and `llamacpp:requests_deferred` count them. When a large waiting request
/// needs a busy larger slot while smaller slots are free, later smaller requests bypass it
/// into the smaller free slots without head-of-line blocking.
///
/// On a graceful shutdown ([`SharedState::is_draining`]) the worker stops admitting at once,
/// refuses every unstarted request (queued or deferred), lets already-admitted requests
/// finish within the drain budget, then flushes idle conversations and the RAM prompt cache
/// to the disk tier and drops `jobs` before exiting. When the budget expires with requests
/// still active, they are cancelled and retired — their unfinished state is never persisted
/// — and their clients receive `503`.
fn run_slot_worker(
    engine: &mut dyn SlotEngine,
    shared: &SharedState,
    jobs: mpsc::Receiver<InferenceJob>,
) {
    let _drain = DrainOnExit(&shared.draining);
    let capacity = engine.capacity();
    let piece_cap = engine.max_prefill_columns();
    let mut share_accounts = ShareAccounts::default();
    let mut pre_step_slots: Vec<SlotInfo<'static>> = Vec::with_capacity(capacity);
    let mut ready: Vec<bool> = vec![false; capacity];
    let mut active: Vec<ActiveJob> = Vec::with_capacity(capacity);
    let mut waiting: Vec<WaitingJob> = Vec::new();
    let mut next_arrival_seq: u64 = 0;
    let mut draining_since: Option<Instant> = None;
    let mut open = true;
    loop {
        waiting.retain(|w| !w.job.cancel.load(Ordering::Acquire));

        // A graceful shutdown stops intake at once: refuse every queued and deferred
        // request so their clients see `503` immediately, and admit nothing further.
        if shared.is_draining() {
            draining_since.get_or_insert_with(Instant::now);
            open = refuse_queued_jobs_for_shutdown(&jobs) && open;
            for w in waiting.drain(..) {
                refuse_unstarted_for_shutdown(w.job);
            }
        }

        while open && draining_since.is_none() {
            let next = if active.is_empty() && waiting.is_empty() {
                // Idle: poll on a short timeout so a shutdown request is noticed even
                // with no work and no sender movement.
                match jobs.recv_timeout(IDLE_SHUTDOWN_POLL) {
                    Ok(job) => Ok(job),
                    Err(mpsc::RecvTimeoutError::Timeout) => Err(mpsc::TryRecvError::Empty),
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        Err(mpsc::TryRecvError::Disconnected)
                    }
                }
            } else {
                jobs.try_recv()
            };
            let job = match next {
                Ok(job) => {
                    if shared.is_draining() {
                        draining_since.get_or_insert_with(Instant::now);
                        refuse_unstarted_for_shutdown(job);
                        open = refuse_queued_jobs_for_shutdown(&jobs) && open;
                        for w in waiting.drain(..) {
                            refuse_unstarted_for_shutdown(w.job);
                        }
                        break;
                    }
                    job
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    open = false;
                    break;
                }
            };
            next_arrival_seq += 1;
            if job.pin.is_some() {
                move_outgrown_conversations(engine, shared, &mut active);
                admit_pinned_job(engine, shared, job, next_arrival_seq, &mut active);
                continue;
            }
            let pos = waiting.partition_point(|w| {
                (Reverse(w.job.priority), w.arrival_seq)
                    <= (Reverse(job.priority), next_arrival_seq)
            });
            waiting.insert(
                pos,
                WaitingJob {
                    arrival_seq: next_arrival_seq,
                    job,
                },
            );
        }

        move_outgrown_conversations(engine, shared, &mut active);

        let mut idx = 0usize;
        while idx < waiting.len() {
            if waiting[idx].job.cancel.load(Ordering::Acquire) {
                waiting.remove(idx);
                continue;
            }
            let target_opt = {
                let infos = engine.slot_infos();
                let n_free = infos.iter().filter(|s| !s.is_busy()).count();
                if n_free == 0 {
                    break;
                }
                if reserve_defers(
                    false,
                    n_free,
                    shared.cfg.slot_reserve,
                    waiting[idx].job.priority,
                    shared.cfg.auth.classes(),
                ) {
                    // `waiting` is sorted descending by priority, so every subsequent
                    // entry also has `priority < classes.top()`.
                    break;
                }
                select_unpinned_whole_prefix(
                    &infos,
                    &waiting[idx].job.request.prompt_tokens,
                    &waiting[idx].job.request.image_spans,
                    waiting[idx].job.requested_max_tokens,
                    shared.cfg.ctx_slot_headroom,
                    shared.cfg.auth.classes(),
                    waiting[idx].job.priority,
                )
            };
            match target_opt {
                Some(id_slot) => {
                    let w = waiting.remove(idx);
                    admit_planned_job(engine, shared, id_slot, w.job, w.arrival_seq, &mut active);
                }
                None => {
                    idx += 1;
                }
            }
        }

        ready.resize(engine.capacity(), false);
        ready.fill(false);
        active.retain_mut(|job| {
            let flushed = job.flush();
            if let Some(seq) = job.seq {
                if let Some(slot_ready) = ready.get_mut(seq) {
                    *slot_ready = flushed;
                }
                true
            } else {
                !flushed
            }
        });

        if active.is_empty() {
            if draining_since.is_some() || !open {
                finish_worker_shutdown(engine, jobs);
                return;
            }
            continue;
        }
        if let Some(started) = draining_since
            && started.elapsed() >= shared.cfg.shutdown_timeout
        {
            // The drain budget expired with requests still active: cancel and retire
            // them so dirty partial state is never persisted, tell their clients, and
            // shut down.
            for mut job in active.drain(..) {
                job.cancel.store(true, Ordering::Release);
                if let Some(seq) = job.seq.take() {
                    let _ = engine.retire(seq);
                    publish_slot_state(
                        shared,
                        seq,
                        SlotState::Idle(None),
                        engine.resident_len(seq),
                    );
                }
                let _ = job.flush();
                let _ = job.event_tx.try_send(StreamEvent::Unavailable(
                    "inference worker is shutting down".to_owned(),
                ));
            }
            drain_round_metrics(engine, shared, &[]);
            finish_worker_shutdown(engine, jobs);
            return;
        }
        if !ready.iter().copied().any(std::convert::identity) {
            std::thread::sleep(STALLED_ROUND_PAUSE);
            drain_round_metrics(engine, shared, &active);
            continue;
        }

        // The contention figure every request decoding in this round records
        // (`§Rate semantics`): the conversations in the decode phase at the start of
        // the round. One definition serves both the multi-round average and a request
        // that decoded only in its final step.
        let round_decoding = active
            .iter()
            .filter(|job| {
                job.seq
                    .is_some_and(|seq| engine.request_phase(seq) == Some(RequestPhase::Decode))
            })
            .count();

        let round_plan = {
            let infos = engine.slot_infos();
            pre_step_slots.clear();
            if shared.cfg.sched.share_limits().is_some() {
                pre_step_slots.extend(infos.iter().map(|s| {
                    s.effective_pre_step_snapshot(ready.get(s.id).copied().unwrap_or(false))
                }));
            }
            plan_round(
                &infos,
                &ready,
                &shared.cfg.sched,
                shared.cfg.auth.classes(),
                piece_cap,
                &mut share_accounts,
            )
        };

        match round_plan {
            RoundPlan::Idle => {
                std::thread::sleep(STALLED_ROUND_PAUSE);
            }
            RoundPlan::Prefill { slot: seq } => {
                if let Some(job) = active.iter_mut().find(|j| j.seq == Some(seq)) {
                    let t0 = Instant::now();
                    let mut content = String::new();
                    let mut reasoning = String::new();
                    let backlog = &mut job.backlog;
                    let res = engine.step_prefill(seq, &job.cancel, &mut |delta| {
                        content.push_str(&delta.content);
                        reasoning.push_str(&delta.reasoning);
                        backlog.push_back(StreamEvent::Delta(delta));
                    });
                    let dt_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
                    job.content.push_str(&content);
                    job.reasoning.push_str(&reasoning);
                    let status = match res {
                        Ok((st, chunk)) => {
                            if let Some(limits) = shared.cfg.sched.share_limits().as_ref() {
                                share_accounts.record_step(
                                    &pre_step_slots,
                                    limits,
                                    StepRecord {
                                        dt_us,
                                        work: StepWork::Prompt { slot: seq, chunk },
                                    },
                                );
                            }
                            Ok(st)
                        }
                        Err(err) => Err(err),
                    };
                    settle_active_job(engine, shared, job, seq, status, false, round_decoding);
                }
            }
            RoundPlan::Decode(DecodeBatchPlan { slots, top, lower }) => {
                let tasks: Vec<DecodeTask<'_>> = slots
                    .iter()
                    .filter_map(|&seq| {
                        active
                            .iter()
                            .find(|j| j.seq == Some(seq))
                            .map(|j| DecodeTask {
                                seq,
                                cancel: &j.cancel,
                            })
                    })
                    .collect();
                if tasks.is_empty() {
                    std::thread::sleep(STALLED_ROUND_PAUSE);
                } else {
                    let t0 = Instant::now();
                    let mut deltas: Vec<(SeqId, StreamDelta)> = Vec::new();
                    let results = engine.step_decode_batch(&tasks, &mut |seq, delta| {
                        deltas.push((seq, delta));
                    });
                    let dt_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
                    if let Some(limits) = shared.cfg.sched.share_limits().as_ref() {
                        share_accounts.record_step(
                            &pre_step_slots,
                            limits,
                            StepRecord {
                                dt_us,
                                work: StepWork::Decode { top, lower },
                            },
                        );
                    }
                    for (seq, delta) in deltas {
                        if let Some(job) = active.iter_mut().find(|j| j.seq == Some(seq)) {
                            job.content.push_str(&delta.content);
                            job.reasoning.push_str(&delta.reasoning);
                            job.backlog.push_back(StreamEvent::Delta(delta));
                        }
                    }
                    for (seq, status) in results {
                        if let Some(job) = active.iter_mut().find(|j| j.seq == Some(seq)) {
                            settle_active_job(
                                engine,
                                shared,
                                job,
                                seq,
                                status,
                                true,
                                round_decoding,
                            );
                        }
                    }
                }
            }
        }

        // Merge engine metrics before flushing `StreamEvent::Delta` / `StreamEvent::Finished` so
        // any `/metrics` scrape triggered by response completion observes this round's counters.
        drain_round_metrics(engine, shared, &active);
        active.retain_mut(|job| {
            let flushed = job.flush();
            job.seq.is_some() || !flushed
        });
    }
}

/// The published state of a conversation serving a request in `phase`.
fn busy_state(phase: RequestPhase) -> SlotState {
    match phase {
        RequestPhase::Prefill => SlotState::Prefill,
        RequestPhase::Decode => SlotState::Decode,
    }
}

/// Replaces conversation `seq`'s published snapshot with its admission epoch and the
/// prefill state in one lock write: the epoch changes on every admission to the slot and
/// never otherwise (`§Slot pinning`).
fn publish_admission(shared: &SharedState, seq: SeqId, epoch: u64, n_tokens: usize) {
    publish_slot_admission_state(shared, seq, epoch, SlotState::Prefill, n_tokens);
}

/// Replaces conversation `seq`'s published snapshot with a new admission epoch, `state`,
/// and `n_tokens` in one lock write.
fn publish_slot_admission_state(
    shared: &SharedState,
    seq: SeqId,
    epoch: u64,
    state: SlotState,
    n_tokens: usize,
) {
    if let Some(slot) = shared.slots.get(seq) {
        *slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = PublishedSlot {
            epoch,
            state,
            n_tokens,
        };
    }
}

/// Replaces conversation `seq`'s published state and `n_tokens`, keeping its epoch: the
/// one lock write of each state change.
fn publish_slot_state(shared: &SharedState, seq: SeqId, state: SlotState, n_tokens: usize) {
    if let Some(slot) = shared.slots.get(seq) {
        let mut slot = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        slot.state = state;
        slot.n_tokens = n_tokens;
    }
}

/// Draws this server process's `instance` name: 16 lower-case hex characters from 8
/// bytes of the operating system's random pool (`§Slot pinning`).
fn server_instance() -> Result<String, String> {
    use std::io::Read;

    let mut bytes = [0u8; 8];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut file| file.read_exact(&mut bytes))
        .map_err(|err| format!("cannot read /dev/urandom for the server instance: {err}"))?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

/// Records one finished request's measured rates (`§Rate semantics`). `fallback_busy` is
/// the conversation count when the request never observed a decode round (it decoded in
/// its final step); otherwise the average over its decode rounds is used.
fn record_rates(
    shared: &SharedState,
    outcome: &GenerationOutcome,
    fallback_busy: usize,
    busy_rounds: u64,
    busy_sum: u64,
) {
    let timings = &outcome.timings;
    // A poisoned mutex still carries usable data; the tracker has no panic path.
    let mut rates = shared
        .rates
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if timings.prompt_n > 0 && timings.prompt_ms > 0.0 {
        rates.record_prefill(timings.prompt_n, timings.prompt_per_second);
    }
    if let Some(per_stream) = decode_tok_per_s(timings.predicted_n, timings.predicted_ms) {
        let busy = if busy_rounds > 0 {
            ((busy_sum as f64 / busy_rounds as f64).round() as usize).max(1)
        } else {
            fallback_busy.max(1)
        };
        rates.record_decode(busy, per_stream);
    }
}

/// A request's decode throughput for the signals rates (`§Rate semantics`): its decode
/// window starts just before the first token is sampled, so it covers the
/// `generated_tokens - 1` tokens after the first; a generation of at most one token has
/// no window and yields nothing. (The API's `timings.predicted_per_second` keeps its own
/// definition.)
fn decode_tok_per_s(generated_tokens: usize, predicted_ms: f64) -> Option<f64> {
    (generated_tokens > 1 && predicted_ms > 0.0)
        .then(|| (generated_tokens - 1) as f64 / (predicted_ms / 1000.0))
}

/// The signals endpoint's `model.order_id` (`docs/spec/scheduler-signals.md`,
/// arithmetic order): the reference-order identifier of the backend that holds every
/// matrix after load, or `None` when the compute spans backends (CPU+GPU rows,
/// CPU/FPGA splits) or the CPU path has no reference-order variant (x86 AVX2; the
/// reference registry only names the NEON order).
fn serve_order_id(placement: ComputePlacement) -> Option<String> {
    match placement {
        ComputePlacement::Split => None,
        ComputePlacement::SingleCuda => {
            #[cfg(feature = "cuda")]
            {
                Some(fwe_backend_cuda::REFERENCE_ORDER.order_id().to_owned())
            }
            #[cfg(not(feature = "cuda"))]
            {
                None
            }
        }
        ComputePlacement::SingleGpuIeee {
            int8_tile_prefill: false,
        } => Some(
            fwe_core::reference_order::ReferenceOrder::IeeeLane32
                .order_id()
                .to_owned(),
        ),
        ComputePlacement::SingleGpuIeee {
            int8_tile_prefill: true,
        } => Some(
            fwe_core::reference_order::ReferenceOrder::IeeeLane32Int8Tile
                .order_id()
                .to_owned(),
        ),
        ComputePlacement::SingleCpu => cfg!(target_arch = "aarch64")
            .then(|| fwe_backend_cpu::REFERENCE_ORDER.order_id().to_owned()),
    }
}
