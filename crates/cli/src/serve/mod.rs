//! Pure-Rust OpenAI-compatible HTTP/1.1 inference server (`fwe serve`).
//!
//! Zero extra HTTP framework dependencies: uses bounded `std::net::TcpListener` I/O,
//! main-thread execution of `--parallel N` interleaved conversations (pinning CUDA context
//! ownership cleanly without `unsafe`),
//! concurrent non-blocking health/model/props/static routes, exact multi-turn prompt prefix
//! KV+GDN cache reuse, Qwen3.8 ChatML + `<think>` + tool calling, SSE streaming, and lossless
//! MTP + n-gram speculative decoding.

use std::collections::VecDeque;
use std::fs;
use std::io;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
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
#[cfg(test)]
mod fake;
mod http;
mod jcs;
mod metrics;
mod routes;
mod sched;
mod signals;
mod slot;
#[cfg(test)]
mod tests;

use http::write_json_response;
use routes::handle_connection;
use signals::{ChainRequest, PublishedSlot, RateTracker, SlotState};
use slot::{
    Admission, AdmitError, GenerationOutcome, GenerationRequest, ModelSlot, RequestPhase, SeqId,
    SlotConflict, SlotEngine, SlotPin, SlotSettings, StepStatus, StreamDelta,
};

const MAX_CONCURRENT_CONNS: usize = 64;
const MAX_QUEUED_JOBS: usize = 16;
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

/// Immutable server configuration shared across connection handler threads.
#[derive(Debug)]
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
    default_max_tokens: usize,
    /// Sampling defaults every request field left unset falls back to.
    default_sampling: DefaultSamplingConfig,
    api_key: Option<String>,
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
}

enum StreamEvent {
    Delta(StreamDelta),
    /// The request's pin was refused at admission (`§Slot pinning`): the worker admitted
    /// nothing. Always sent before any delta, so the HTTP side can still answer 409.
    Refused(SlotConflict),
    Finished(Result<GenerationOutcome, String>),
}

struct InferenceJob {
    request: GenerationRequest,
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
}

struct ConnGuard<'a> {
    counter: &'a AtomicUsize,
}

impl Drop for ConnGuard<'_> {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Entrypoint for `fwe serve <path.gguf> ...`.
pub(crate) fn cmd_serve(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args.is_empty() {
        return Err("usage: fwe serve <path.gguf> [--host 0.0.0.0] [--port 8090] [--alias qwen3.8-27b] [--threads N] [--max-seq-len N] [--kv f32|f16|q8_0] [--gpu-vram-mib N] [--fpga-dev /dev/xdma0] [--fpga-bdf 0000:01:00.0] [--fpga-share 0.08] [--fpga-cpu N] [--fpga-max-k N] [--no-fpga-prefill] [--use-mtp] [--spec-ngram N] [--spec-draft-max N] [--parallel N] [--api-key-env VAR] [--signals-salt-env VAR] [--static-dir DIR] [--default-max-tokens N] [--temp F] [--top-p F] [--top-k N] [--min-p F] [--repeat-penalty F] [--repeat-last-n N] [--frequency-penalty F] [--presence-penalty F] [--reasoning-budget N] [--reasoning-budget-message STR] [--metrics] [(--expert-store store.k3xs | --nvme-p2p 0000:02:00.0 [--nvme-p2p-model <substr>]) (--expert-bank-mib N | --expert-bank-records N) [--expert-bank-lru]]".into());
    }
    let gguf_path = Path::new(&args[0]);
    let mut host = String::from("0.0.0.0");
    let mut port: u16 = 8090;
    let mut alias: Option<String> = None;
    let mut threads: usize = crate::DEFAULT_CPU_THREADS;
    let mut max_seq_len: usize = 32768;
    let mut kv_precision: Option<KvPrecision> = None;
    let mut gpu_vram_mib: u64 = 0;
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
    let mut api_key_env: Option<String> = None;
    let mut signals_salt_env: Option<String> = None;
    let mut static_dir: Option<PathBuf> = None;
    let mut default_max_tokens: usize = 4096;
    let mut parallel: usize = 1;
    let mut endpoint_metrics = false;
    let mut default_sampling = DefaultSamplingConfig::default();
    let mut expert_store: Option<String> = None;
    let mut nvme_p2p: Option<String> = None;
    let mut nvme_p2p_model: Option<String> = None;
    let mut expert_bank_mib: Option<std::num::NonZeroU64> = None;
    let mut expert_bank_records: Option<std::num::NonZeroU32> = None;
    let mut expert_bank_lru = false;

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
            "--parallel" => {
                i += 1;
                parallel = args.get(i).ok_or("--parallel requires a value")?.parse()?;
            }
            "--api-key-env" => {
                i += 1;
                api_key_env = Some(args.get(i).ok_or("--api-key-env requires a value")?.clone());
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
            other => return Err(format!("unknown flag `{other}` for `fwe serve`").into()),
        }
        i += 1;
    }

    if threads == 0 {
        return Err("--threads must be >= 1".into());
    }
    if max_seq_len < 16 {
        return Err("--max-seq-len must be >= 16".into());
    }
    if default_max_tokens == 0 {
        return Err("--default-max-tokens must be >= 1".into());
    }
    default_sampling.validate()?;
    if parallel == 0 {
        return Err("--parallel must be >= 1".into());
    }
    if parallel > 1 && gpu_vram_mib > 0 {
        return Err(
            "--parallel above 1 needs host-resident conversation state, but \
             --gpu-vram-mib keeps KV and recurrent state on the GPU, which holds one conversation"
                .into(),
        );
    }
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
    let expert_store_options = match (&expert_store, &nvme_p2p) {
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
    let api_key = match api_key_env {
        Some(var_name) => {
            let val = std::env::var(&var_name).map_err(|_| {
                format!("environment variable `{var_name}` required by --api-key-env is not set")
            })?;
            let trimmed = val.trim().to_owned();
            if trimmed.is_empty() {
                return Err(format!("environment variable `{var_name}` is empty").into());
            }
            Some(trimmed)
        }
        None => std::env::var("FWE_API_KEY")
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty()),
    };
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

    let t_load = Instant::now();
    let registry = ModelLoaderRegistry::builtin()?;
    let (arch, checkpoint) = ModelCheckpoint::open(gguf_path)?;
    let _ = registry.resolve(&arch)?;
    let dialect = select_chat_dialect(&arch)?;
    default_sampling.validate_for_dialect(dialect.as_ref())?;
    let page_bytes = u64::try_from(fwe_expert_store::page_size()?.bytes())?;
    let model_weights = signals::weights_identity(&checkpoint, page_bytes)?;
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
            fpga_cfg: fpga_cfg.as_ref(),
            use_speculative,
            accel_qsa: !no_cuda_qsa,
            mmap_release_after_use: false,
            expert_store: expert_store_options.as_ref(),
        },
    )?;
    let order_id = serve_order_id(compute_placement);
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
                "alias={model_alias}, dialect={} (tool_tag={}), ctx={max_seq_len}, parallel={parallel}, mtp={use_mtp}, ngram={spec_ngram}, auth={}",
                dialect.id(),
                dialect.tool_call_grammar().open_tag(),
                api_key.is_some()
            ),
        )
    );

    let listener = TcpListener::bind((host.as_str(), port))?;
    eprintln!("fwe serve listening on http://{}", listener.local_addr()?);

    let tokenizer = Arc::new(tokenizer);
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
        },
        parallel,
        default_max_tokens,
        default_sampling,
        api_key,
        signals_salt,
        instance: server_instance()?,
        static_dir: canonical_static,
        created_unix,
        endpoint_metrics,
    };
    let settings = cfg.slot;
    let (shared, jobs) = start_http(listener, cfg, Arc::clone(&tokenizer), dialect)?;
    // The engine stays on this thread, the one that initialized the CUDA context.
    let mut slot = ModelSlot::new(
        engine,
        settings,
        tokenizer,
        vocab_size,
        stop_token_ids,
        parallel,
    )?;
    run_slot_worker(&mut slot, &shared, &jobs);
    Ok(())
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
) -> io::Result<(Arc<SharedState>, mpsc::Receiver<InferenceJob>)> {
    let (job_tx, job_rx) = mpsc::sync_channel::<InferenceJob>(MAX_CONCURRENT_CONNS);
    let slots = (0..cfg.parallel)
        .map(|_| Mutex::new(PublishedSlot::default()))
        .collect();
    let mut metrics = MetricsState::default();
    metrics.init();
    let grammar_vocab = grammar_vocab_pieces(&tokenizer, tokenizer.vocab_size())
        .and_then(|pieces| {
            GrammarVocab::new(pieces, tokenizer.eos_token_ids())
                .map(Arc::new)
                .map_err(|err| format!("grammar vocabulary: {err}"))
        })
        .map_err(io::Error::other)?;
    let shared = Arc::new(SharedState {
        cfg,
        tokenizer,
        dialect,
        grammar_vocab,
        job_tx: Mutex::new(job_tx),
        slots,
        rates: Mutex::new(RateTracker::default()),
        queue_depth: Arc::new(AtomicUsize::new(0)),
        draining: AtomicBool::new(false),
        active_conns: AtomicUsize::new(0),
        request_counter: AtomicU64::new(1),
        metrics: Mutex::new(metrics),
    });

    let accept_state = Arc::clone(&shared);
    std::thread::Builder::new()
        .name("fwe-accept".into())
        .spawn(move || {
            for incoming in listener.incoming() {
                let mut stream = match incoming {
                    Ok(s) => s,
                    Err(err) => {
                        eprintln!("accept error: {err}");
                        continue;
                    }
                };
                let prev = accept_state.active_conns.fetch_add(1, Ordering::AcqRel);
                if prev >= MAX_CONCURRENT_CONNS {
                    accept_state.active_conns.fetch_sub(1, Ordering::AcqRel);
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
                        let _guard = ConnGuard {
                            counter: &state.active_conns,
                        };
                        handle_connection(&state, stream);
                    })
                {
                    accept_state.active_conns.fetch_sub(1, Ordering::AcqRel);
                    eprintln!("failed to spawn HTTP worker thread: {err}");
                }
            }
        })?;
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

/// Admits one job into the engine on the caller's behalf: the job's ticket is dropped (it no
/// longer counts as waiting), a cancelled request is dropped unread, an admission is
/// published and takes a conversation, and a refused pin or an engine error goes to the
/// client as the request's answer (`§Slot pinning`).
fn admit_job(
    engine: &mut dyn SlotEngine,
    shared: &SharedState,
    job: InferenceJob,
    active: &mut Vec<ActiveJob>,
    free: &mut usize,
) {
    let InferenceJob {
        request,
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
    match engine.admit(request, pin) {
        Ok(Admission { seq, epoch }) => {
            publish_admission(shared, seq, epoch);
            *free -= 1;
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
        // A refused pin admits nothing: no capacity taken, no publication, the
        // conflict goes to the client as its answer (`§Slot pinning`).
        Err(AdmitError::Conflict(conflict)) => {
            let _ = event_tx.send(StreamEvent::Refused(conflict));
        }
        Err(err) => {
            let _ = event_tx.send(StreamEvent::Finished(Err(err.to_string())));
        }
    }
}

/// Runs queued jobs on `engine` until every job sender is gone.
///
/// Admits jobs while the engine has a free conversation, then gives every admitted
/// conversation one step per round, so up to `capacity()` requests decode interleaved. Waits
/// for a job only when nothing is admitted and none is waiting. A pinned request is examined
/// the moment it is read: it is admitted to its slot or refused with the conflict, never
/// held for capacity (`§Slot pinning`). An unpinned request that arrives while every
/// conversation is busy is held in `waiting`, still counted by `queue_depth` through its
/// ticket, and admitted in arrival order once one frees. A client that reads slowly holds
/// back only its own conversation: its events queue in the job, and the conversation is not
/// stepped until they are delivered. However the worker exits, the server is marked draining.
fn run_slot_worker(
    engine: &mut dyn SlotEngine,
    shared: &SharedState,
    jobs: &mpsc::Receiver<InferenceJob>,
) {
    let _drain = DrainOnExit(&shared.draining);
    let mut active: Vec<ActiveJob> = Vec::with_capacity(engine.capacity());
    // Unpinned requests that arrived while every conversation was busy, in arrival order;
    // each still holds its queue ticket, so `queue_depth` keeps counting it.
    let mut waiting: VecDeque<InferenceJob> = VecDeque::new();
    let mut open = true;
    loop {
        let admitted = active.iter().filter(|job| job.seq.is_some()).count();
        let mut free = engine.capacity().saturating_sub(admitted);
        while free > 0 {
            let Some(job) = waiting.pop_front() else {
                break;
            };
            admit_job(engine, shared, job, &mut active, &mut free);
        }
        while open {
            let next = if active.is_empty() && waiting.is_empty() {
                jobs.recv().map_err(|_| mpsc::TryRecvError::Disconnected)
            } else {
                jobs.try_recv()
            };
            let job = match next {
                Ok(job) => job,
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    open = false;
                    break;
                }
            };
            // A pinned request gets its answer now whatever the capacity; an unpinned one is
            // held only while no conversation is free, keeping its ticket.
            if job.pin.is_none() && free == 0 {
                waiting.push_back(job);
                continue;
            }
            admit_job(engine, shared, job, &mut active, &mut free);
        }
        if active.is_empty() {
            if open || !waiting.is_empty() {
                continue;
            }
            return;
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
        let mut moved = false;
        active.retain_mut(|job| {
            if !job.flush() {
                return true;
            }
            let Some(seq) = job.seq else {
                return false;
            };
            moved = true;
            let backlog = &mut job.backlog;
            let mut content = String::new();
            let mut reasoning = String::new();
            let status = engine.step(seq, &job.cancel, &mut |delta| {
                content.push_str(&delta.content);
                reasoning.push_str(&delta.reasoning);
                backlog.push_back(StreamEvent::Delta(delta));
            });
            job.content.push_str(&content);
            job.reasoning.push_str(&reasoning);
            let outcome = match status {
                Ok(StepStatus::Running) => {
                    if let Some(phase) = engine.request_phase(seq) {
                        if phase == RequestPhase::Decode {
                            job.busy_sum += round_decoding as u64;
                            job.busy_rounds += 1;
                        }
                        if phase != job.published {
                            job.published = phase;
                            publish_slot_state(shared, seq, busy_state(phase));
                        }
                    }
                    job.flush();
                    return true;
                }
                Ok(StepStatus::Finished) => engine.retire(seq),
                Err(err) => {
                    let _ = engine.retire(seq);
                    Err(err)
                }
            };
            job.seq = None;
            let resident = match &outcome {
                Ok(out) => job.chain.as_ref().and_then(|chain| {
                    let turn =
                        routes::assistant_message(&job.content, &job.reasoning, &out.tool_calls);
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
            publish_slot_state(shared, seq, SlotState::Idle(resident));
            if let Ok(out) = &outcome {
                record_rates(shared, out, round_decoding, job.busy_rounds, job.busy_sum);
            }
            job.backlog.push_back(StreamEvent::Finished(outcome));
            !job.flush()
        });
        if !moved {
            std::thread::sleep(STALLED_ROUND_PAUSE);
        }
        // The prompt wall-time window closes when nothing is prefilling
        // (`metrics_flush_idle`), so the drain passes whether any conversation still is.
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
fn publish_admission(shared: &SharedState, seq: SeqId, epoch: u64) {
    if let Some(slot) = shared.slots.get(seq) {
        *slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = PublishedSlot {
            epoch,
            state: SlotState::Prefill,
        };
    }
}

/// Replaces conversation `seq`'s published state, keeping its epoch: the one lock write
/// of each state change.
fn publish_slot_state(shared: &SharedState, seq: SeqId, state: SlotState) {
    if let Some(slot) = shared.slots.get(seq) {
        let mut slot = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        slot.state = state;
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
        ComputePlacement::SingleCpu => cfg!(target_arch = "aarch64")
            .then(|| fwe_backend_cpu::REFERENCE_ORDER.order_id().to_owned()),
    }
}
