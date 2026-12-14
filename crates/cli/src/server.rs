//! Pure-Rust OpenAI-compatible HTTP/1.1 inference server (`fwe serve`).
//!
//! Zero extra HTTP framework dependencies: uses bounded `std::net::TcpListener` I/O,
//! single-slot main-thread execution (pinning CUDA context ownership cleanly without `unsafe`),
//! concurrent non-blocking health/model/props/static routes, exact multi-turn prompt prefix
//! KV+GDN cache reuse, Qwen3.8 ChatML + `<think>` + tool calling, SSE streaming, and lossless
//! MTP + n-gram speculative decoding.

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use fwe_core::attention::KvPrecision;
use fwe_core::tensor::{MAX_BATCH_COLUMNS, MAX_DECODE_COLUMNS};
use fwe_formats::gguf::GgufFile;
use fwe_formats::tokenizer::BpeTokenizer;
use fwe_runtime::cache::TrunkSnapshot;
use fwe_runtime::model::{Qwen35Runner, argmax_token};
use fwe_runtime::sampling::{SamplingParams, TokenSampler};
use fwe_runtime::speculate::draft_ngram_from_history;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::chat::{
    ChatCompletionRequest, StreamContentSplitter, ToolCallOut, ToolParamSchemas,
    render_qwen38_chat_prompt,
};
use crate::flush_utf8_to_string;
use crate::gguf_model::{CudaStateConfig, FpgaSplitConfig, GgufCpuModel};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_CHUNK_LINE_BYTES: usize = 8 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_STATIC_FILE_BYTES: usize = 16 * 1024 * 1024;
const MAX_CONCURRENT_CONNS: usize = 64;
const MAX_QUEUED_JOBS: usize = 16;
const READ_TIMEOUT: Duration = Duration::from_secs(30);
const WRITE_TIMEOUT: Duration = Duration::from_secs(60);
const REJECT_WRITE_TIMEOUT: Duration = Duration::from_secs(2);

/// Immutable server configuration shared across connection handler threads.
#[derive(Debug)]
pub(crate) struct ServerConfig {
    pub(crate) model_alias: String,
    pub(crate) model_path_label: String,
    pub(crate) max_seq_len: usize,
    pub(crate) default_max_tokens: usize,
    pub(crate) use_mtp: bool,
    pub(crate) spec_ngram: usize,
    pub(crate) spec_draft_max: Option<usize>,
    pub(crate) api_key: Option<String>,
    pub(crate) static_dir: Option<PathBuf>,
    pub(crate) created_unix: u64,
}

struct InferenceSlot {
    model: GgufCpuModel,
    runner: Box<Qwen35Runner>,
    snap: Option<Box<TrunkSnapshot>>,
    sampler: TokenSampler,
    stop_token_ids: Vec<u32>,
    /// Exact sequence of tokens currently resident in `runner` (`len == runner.trunk_position()`).
    committed_tokens: Vec<u32>,
    /// Trunk logits emitted for `committed_tokens.last()` (valid iff `!committed_tokens.is_empty()`).
    last_logits: Vec<f32>,
    /// Column index and position of `committed_tokens.last()` in `runner.scratch.trunk_normed`.
    last_h_col: usize,
    last_h_pos: u32,
    /// Reusable speculative decode buffers (allocated once per slot).
    drafts: [u32; MAX_DECODE_COLUMNS],
    verify_buf: [u32; MAX_DECODE_COLUMNS],
}

enum StreamEvent {
    Delta { reasoning: String, content: String },
    Finished(Result<GenerationOutcome, String>),
}

struct InferenceJob {
    prompt_tokens: Vec<u32>,
    max_tokens: usize,
    sampling: SamplingParams,
    splitter: StreamContentSplitter,
    cancel: Arc<AtomicBool>,
    event_tx: mpsc::SyncSender<StreamEvent>,
}

struct EnqueuedJob {
    events: mpsc::Receiver<StreamEvent>,
    cancel: Arc<AtomicBool>,
}

struct SharedState {
    cfg: ServerConfig,
    tokenizer: BpeTokenizer,
    job_tx: Mutex<mpsc::SyncSender<InferenceJob>>,
    slot_busy: AtomicBool,
    active_conns: AtomicUsize,
    request_counter: AtomicU64,
}

struct ConnGuard<'a> {
    counter: &'a AtomicUsize,
}

impl Drop for ConnGuard<'_> {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

struct BusyGuard<'a> {
    flag: &'a AtomicBool,
}

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

#[derive(Debug)]
struct HttpRequest {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpRequest {
    fn header(&self, lower_name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == lower_name)
            .map(|(_, v)| v.as_str())
    }
}

#[derive(Debug, Clone, Deserialize)]
struct LegacyCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: String,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    repeat_penalty: Option<f32>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stop: Option<crate::chat::StopParam>,
    #[serde(default)]
    seed: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
struct UsageOut {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
struct TimingsOut {
    cache_n: usize,
    prompt_n: usize,
    prompt_ms: f64,
    prompt_per_second: f64,
    predicted_n: usize,
    predicted_ms: f64,
    predicted_per_second: f64,
}

struct GenerationOutcome {
    generated_tokens: usize,
    hit_stop_or_eos: bool,
    tool_calls: Vec<ToolCallOut>,
    timings: TimingsOut,
}

/// Entrypoint for `fwe serve <path.gguf> ...`.
pub(crate) fn cmd_serve(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args.is_empty() {
        return Err("usage: fwe serve <path.gguf> [--host 0.0.0.0] [--port 8090] [--alias qwen3.8-27b] [--threads N] [--max-seq-len N] [--kv f32|f16|q8_0] [--gpu-vram-mib N] [--fpga-dev /dev/xdma0] [--fpga-share 0.08] [--fpga-cpu N] [--fpga-max-k N] [--use-mtp] [--spec-ngram N] [--spec-draft-max N] [--api-key-env VAR] [--static-dir DIR] [--default-max-tokens N]".into());
    }
    let gguf_path = Path::new(&args[0]);
    let mut host = String::from("0.0.0.0");
    let mut port: u16 = 8090;
    let mut alias: Option<String> = None;
    let mut threads: usize = crate::DEFAULT_CPU_THREADS;
    let mut max_seq_len: usize = 32768;
    let mut kv_precision = KvPrecision::Q8_0;
    let mut gpu_vram_mib: u64 = 0;
    let mut fpga_dev: Option<String> = None;
    let mut fpga_share: Option<f64> = None;
    let mut fpga_cpu: Option<usize> = None;
    let mut fpga_max_k: Option<usize> = None;
    let mut use_mtp = false;
    let mut spec_ngram: usize = 0;
    let mut spec_draft_max: Option<usize> = None;
    let mut api_key_env: Option<String> = None;
    let mut static_dir: Option<PathBuf> = None;
    let mut default_max_tokens: usize = 4096;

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
                kv_precision = match args.get(i).ok_or("--kv requires a value")?.as_str() {
                    "f32" => KvPrecision::F32,
                    "f16" => KvPrecision::F16,
                    "q8_0" => KvPrecision::Q8_0,
                    other => {
                        return Err(
                            format!("unknown --kv `{other}` (use f32, f16, or q8_0)").into()
                        );
                    }
                };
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
            "--use-mtp" => {
                use_mtp = true;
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
            "--api-key-env" => {
                i += 1;
                api_key_env = Some(args.get(i).ok_or("--api-key-env requires a value")?.clone());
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
    if (fpga_share.is_some() || fpga_cpu.is_some() || fpga_max_k.is_some()) && fpga_dev.is_none() {
        return Err(
            "`--fpga-share`, `--fpga-cpu`, and `--fpga-max-k` require `--fpga-dev <prefix>`".into(),
        );
    }
    let fpga_cfg = match fpga_dev {
        Some(dev_prefix) => {
            let mut cfg = FpgaSplitConfig::xdma(dev_prefix, fpga_share.unwrap_or(0.08))?
                .with_pin_cpu(fpga_cpu);
            if let Some(mk) = fpga_max_k {
                cfg = cfg.with_max_k(mk)?;
            }
            Some(cfg)
        }
        None => None,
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
    let cuda_state = (gpu_vram_bytes > 0).then_some(CudaStateConfig {
        max_seq_len,
        kv_precision,
        enable_snapshots: use_speculative,
    });

    let t_load = Instant::now();
    let mut gguf = GgufFile::open(gguf_path)?;
    let tokenizer = BpeTokenizer::from_gguf(&mut gguf)?;
    let model = GgufCpuModel::from_gguf(
        &mut gguf,
        threads,
        gpu_vram_bytes,
        cuda_state,
        fpga_cfg.as_ref(),
    )?;
    let load_secs = t_load.elapsed().as_secs_f64();

    if use_mtp && !model.has_mtp() {
        return Err("`--use-mtp` requested, but GGUF checkpoint has no MTP draft weights".into());
    }
    let model_cfg = model.config().clone();
    let vocab_size = model_cfg.vocab_size();
    let fallback_eos = model_cfg.eos_token_id();
    let runner = Qwen35Runner::new_boxed(model_cfg, max_seq_len, kv_precision)?;
    let snap = if use_speculative {
        Some(runner.allocate_trunk_snapshot())
    } else {
        None
    };

    let mut stop_token_ids = Vec::new();
    let primary_eos = tokenizer.eos_token_id().unwrap_or(fallback_eos);
    stop_token_ids.push(primary_eos);
    for tok in ["<|im_end|>", "<|endoftext|>"] {
        if let Some(id) = tokenizer.token_id(tok)
            && !stop_token_ids.contains(&id)
        {
            stop_token_ids.push(id);
        }
    }

    let model_alias = alias.unwrap_or_else(|| {
        gguf_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("qwen3.8-27b")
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
        "Loaded {:.2} GiB weights in {:.2}s (alias={}, threads={}, avx2={}, gpu_vram={:.1} MiB [kv={}, gdn={}], fpga_ddr4={:.1} MiB [{} matrices, cpu={:?}, poll={:?}], kv={:?}, ctx={}, mtp={}, ngram={}, auth={})",
        (model.resident_weight_bytes() as f64) / (1024.0 * 1024.0 * 1024.0),
        load_secs,
        model_alias,
        model.num_threads(),
        model.avx2_enabled(),
        (model.cuda_vram_allocated_bytes() as f64) / (1024.0 * 1024.0),
        model.cuda_kv_layers(),
        model.cuda_gdn_layers(),
        (model.fpga_ddr4_used_bytes() as f64) / (1024.0 * 1024.0),
        model.fpga_split_matrices(),
        model.fpga_pinned_cpu(),
        model.fpga_poll_mode(),
        kv_precision,
        max_seq_len,
        use_mtp,
        spec_ngram,
        api_key.is_some(),
    );

    let listener = TcpListener::bind((host.as_str(), port))?;
    let local_addr = listener.local_addr()?;
    eprintln!("fwe serve listening on http://{local_addr}");

    let (job_tx, job_rx) = mpsc::sync_channel::<InferenceJob>(MAX_QUEUED_JOBS);
    let shared = Arc::new(SharedState {
        cfg: ServerConfig {
            model_alias,
            model_path_label,
            max_seq_len,
            default_max_tokens,
            use_mtp,
            spec_ngram,
            spec_draft_max,
            api_key,
            static_dir: canonical_static,
            created_unix,
        },
        tokenizer,
        job_tx: Mutex::new(job_tx),
        slot_busy: AtomicBool::new(false),
        active_conns: AtomicUsize::new(0),
        request_counter: AtomicU64::new(1),
    });

    // Pin `InferenceSlot` exclusively to this OS thread (the thread that initialized the CUDA
    // context) while a background acceptor thread serves HTTP connections concurrently.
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

    let mut slot = InferenceSlot {
        model,
        runner,
        snap,
        sampler: TokenSampler::new(vocab_size),
        stop_token_ids,
        committed_tokens: Vec::with_capacity(max_seq_len.min(4096)),
        last_logits: vec![0.0_f32; vocab_size],
        last_h_col: 0,
        last_h_pos: 0,
        drafts: [0u32; MAX_DECODE_COLUMNS],
        verify_buf: [0u32; MAX_DECODE_COLUMNS],
    };

    while let Ok(job) = job_rx.recv() {
        if job.cancel.load(Ordering::Acquire) {
            continue;
        }
        shared.slot_busy.store(true, Ordering::Release);
        let _busy = BusyGuard {
            flag: &shared.slot_busy,
        };
        let tx = job.event_tx;
        let outcome = run_slot_generation(
            &mut slot,
            &shared.cfg,
            &shared.tokenizer,
            &job.prompt_tokens,
            job.max_tokens,
            job.sampling,
            job.splitter,
            &job.cancel,
            |reasoning, content| {
                if tx.send(StreamEvent::Delta { reasoning, content }).is_err() {
                    job.cancel.store(true, Ordering::Release);
                    return false;
                }
                true
            },
        );
        let _ = tx.send(StreamEvent::Finished(outcome));
    }
    Ok(())
}

fn handle_connection(state: &SharedState, mut stream: TcpStream) {
    let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
    let _ = stream.set_write_timeout(Some(WRITE_TIMEOUT));
    let _ = stream.set_nodelay(true);

    let req = match read_http_request(&mut stream) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err((status, reason, msg)) => {
            let _ = write_json_response(
                &mut stream,
                status,
                reason,
                &json!({"error": {"message": msg, "type": "invalid_request_error"}}),
            );
            return;
        }
    };

    let route = req.path.split('?').next().unwrap_or(req.path.as_str());

    if req.method == "OPTIONS" {
        let _ = write_empty_cors(&mut stream, 204, "No Content");
        return;
    }

    if (req.method == "GET" || req.method == "HEAD") && route == "/health" {
        let payload = br#"{"status":"ok"}"#;
        let _ = write_bytes_response(
            &mut stream,
            200,
            "OK",
            "application/json",
            payload,
            req.method == "HEAD",
        );
        return;
    }

    let is_api_route = matches!(
        route,
        "/v1/models" | "/models" | "/props" | "/slots" | "/v1/chat/completions" | "/v1/completions"
    );

    if is_api_route && !is_authorized(&req, state.cfg.api_key.as_deref()) {
        let _ = write_json_response(
            &mut stream,
            401,
            "Unauthorized",
            &json!({"error": {"message": "invalid or missing API key", "type": "authentication_error"}}),
        );
        return;
    }

    match (req.method.as_str(), route) {
        ("GET", "/v1/models" | "/models") => {
            let body = json!({
                "object": "list",
                "data": [{
                    "id": state.cfg.model_alias,
                    "object": "model",
                    "created": state.cfg.created_unix,
                    "owned_by": "fwe-engine"
                }]
            });
            let _ = write_json_response(&mut stream, 200, "OK", &body);
        }
        ("GET", "/props") => {
            let body = json!({
                "default_generation_settings": {
                    "n_ctx": state.cfg.max_seq_len,
                    "n_predict": state.cfg.default_max_tokens,
                    "model": state.cfg.model_alias
                },
                "total_slots": 1,
                "model_alias": state.cfg.model_alias,
                "model_path": state.cfg.model_path_label,
                "modalities": { "vision": false, "audio": false },
                "build_info": "fwe-engine"
            });
            let _ = write_json_response(&mut stream, 200, "OK", &body);
        }
        ("GET", "/slots") => {
            let busy = state.slot_busy.load(Ordering::Acquire);
            let body = json!([{
                "id": 0,
                "is_processing": busy,
                "n_ctx": state.cfg.max_seq_len
            }]);
            let _ = write_json_response(&mut stream, 200, "OK", &body);
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions(state, &req, &mut stream);
        }
        ("POST", "/v1/completions") => {
            handle_legacy_completions(state, &req, &mut stream);
        }
        ("GET" | "HEAD", _) if state.cfg.static_dir.is_some() => {
            if let Some(ref root) = state.cfg.static_dir {
                serve_static_file(root, route, req.method == "HEAD", &mut stream);
            }
        }
        _ => {
            let _ = write_json_response(
                &mut stream,
                404,
                "Not Found",
                &json!({"error": {"message": format!("unknown route `{} {}`", req.method, route), "type": "invalid_request_error"}}),
            );
        }
    }
}

struct CompletionJobSpec {
    prompt_tokens: Vec<u32>,
    max_tokens: usize,
    sampling: SamplingParams,
    splitter: StreamContentSplitter,
}

enum CompletionMode<'a> {
    Chat {
        completion_id: &'a str,
        created: u64,
        model: &'a str,
        stream: bool,
        include_usage: bool,
    },
    Legacy {
        completion_id: &'a str,
        created: u64,
        model: &'a str,
        stream: bool,
    },
}

fn validate_common_params(
    max_tokens: usize,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    repeat_penalty: Option<f32>,
    seed: Option<u64>,
    req_seq: u64,
) -> Result<SamplingParams, &'static str> {
    if max_tokens == 0 {
        return Err("max_tokens must be >= 1");
    }
    let sampling = SamplingParams {
        temperature: temperature.unwrap_or(0.0),
        top_p: top_p.unwrap_or(1.0),
        top_k: top_k.unwrap_or(0),
        repeat_penalty: repeat_penalty.unwrap_or(1.0),
        repeat_last_n: 64,
        seed: seed.unwrap_or(req_seq),
    };
    sampling.validate()?;
    Ok(sampling)
}

fn handle_chat_completions(state: &SharedState, req: &HttpRequest, stream: &mut TcpStream) {
    let parsed: ChatCompletionRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(err) => {
            let _ = write_json_response(
                stream,
                400,
                "Bad Request",
                &json!({"error": {"message": format!("invalid JSON request: {err}"), "type": "invalid_request_error"}}),
            );
            return;
        }
    };

    let rendered = match render_qwen38_chat_prompt(&parsed) {
        Ok(r) => r,
        Err(msg) => {
            let _ = write_json_response(
                stream,
                400,
                "Bad Request",
                &json!({"error": {"message": msg, "type": "invalid_request_error"}}),
            );
            return;
        }
    };

    let req_seq = state.request_counter.fetch_add(1, Ordering::Relaxed);
    let max_tokens = parsed
        .max_completion_tokens
        .or(parsed.max_tokens)
        .unwrap_or(state.cfg.default_max_tokens);
    let sampling = match validate_common_params(
        max_tokens,
        parsed.temperature,
        parsed.top_p,
        parsed.top_k,
        parsed.repeat_penalty,
        parsed.seed,
        req_seq,
    ) {
        Ok(s) => s,
        Err(msg) => {
            let _ = write_json_response(
                stream,
                400,
                "Bad Request",
                &json!({"error": {"message": msg, "type": "invalid_request_error"}}),
            );
            return;
        }
    };

    let prompt_tokens = rendered.encode(&state.tokenizer);
    let stops = parsed
        .stop
        .map(crate::chat::StopParam::into_vec)
        .unwrap_or_default();
    let splitter = StreamContentSplitter::new(
        rendered.started_in_think,
        rendered.has_tools,
        stops,
        rendered.tool_schemas,
        req_seq,
    );
    let response_model = parsed
        .model
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(&state.cfg.model_alias);
    let completion_id = format!("chatcmpl-fwe-{req_seq}");
    let include_usage = parsed
        .stream_options
        .as_ref()
        .is_some_and(|s| s.include_usage);

    execute_completion_http(
        state,
        stream,
        CompletionJobSpec {
            prompt_tokens,
            max_tokens,
            sampling,
            splitter,
        },
        CompletionMode::Chat {
            completion_id: &completion_id,
            created: unix_now(),
            model: response_model,
            stream: parsed.stream,
            include_usage,
        },
    );
}

fn handle_legacy_completions(state: &SharedState, req: &HttpRequest, stream: &mut TcpStream) {
    let parsed: LegacyCompletionRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(err) => {
            let _ = write_json_response(
                stream,
                400,
                "Bad Request",
                &json!({"error": {"message": format!("invalid JSON request: {err}"), "type": "invalid_request_error"}}),
            );
            return;
        }
    };

    let req_seq = state.request_counter.fetch_add(1, Ordering::Relaxed);
    let max_tokens = parsed.max_tokens.unwrap_or(state.cfg.default_max_tokens);
    let sampling = match validate_common_params(
        max_tokens,
        parsed.temperature,
        parsed.top_p,
        parsed.top_k,
        parsed.repeat_penalty,
        parsed.seed,
        req_seq,
    ) {
        Ok(s) => s,
        Err(msg) => {
            let _ = write_json_response(
                stream,
                400,
                "Bad Request",
                &json!({"error": {"message": msg, "type": "invalid_request_error"}}),
            );
            return;
        }
    };

    let prompt_tokens = state.tokenizer.encode(&parsed.prompt, false);
    let stops = parsed
        .stop
        .map(crate::chat::StopParam::into_vec)
        .unwrap_or_default();
    let splitter =
        StreamContentSplitter::new(false, false, stops, ToolParamSchemas::new(), req_seq);
    let response_model = parsed
        .model
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(&state.cfg.model_alias);
    let completion_id = format!("cmpl-fwe-{req_seq}");

    execute_completion_http(
        state,
        stream,
        CompletionJobSpec {
            prompt_tokens,
            max_tokens,
            sampling,
            splitter,
        },
        CompletionMode::Legacy {
            completion_id: &completion_id,
            created: unix_now(),
            model: response_model,
            stream: parsed.stream,
        },
    );
}

fn execute_completion_http(
    state: &SharedState,
    stream: &mut TcpStream,
    spec: CompletionJobSpec,
    mode: CompletionMode<'_>,
) {
    let prompt_len = spec.prompt_tokens.len();
    if prompt_len == 0 || prompt_len >= state.cfg.max_seq_len {
        let _ = write_json_response(
            stream,
            400,
            "Bad Request",
            &json!({"error": {"message": format!("prompt token count {prompt_len} outside valid range 1..{}", state.cfg.max_seq_len), "type": "invalid_request_error"}}),
        );
        return;
    }

    let EnqueuedJob {
        events: event_rx,
        cancel,
    } = match enqueue_inference_job(state, spec) {
        Ok(job) => job,
        Err((status, reason, msg)) => {
            let _ = write_json_response(
                stream,
                status,
                reason,
                &json!({"error": {"message": msg, "type": "server_error"}}),
            );
            return;
        }
    };

    let is_stream = match mode {
        CompletionMode::Chat { stream, .. } | CompletionMode::Legacy { stream, .. } => stream,
    };
    let mut reasoning_acc = String::new();
    let mut content_acc = String::new();
    let mut stream_headers_sent = false;
    let mut client_disconnected = false;
    let mut final_outcome: Option<Result<GenerationOutcome, String>> = None;

    while let Ok(ev) = event_rx.recv() {
        match ev {
            StreamEvent::Delta { reasoning, content } => {
                if is_stream {
                    if !stream_headers_sent {
                        let init_ok = match mode {
                            CompletionMode::Chat {
                                completion_id,
                                created,
                                model,
                                ..
                            } => {
                                write_sse_headers(stream).is_ok()
                                    && write_sse_chunk(
                                        stream,
                                        completion_id,
                                        created,
                                        model,
                                        json!({"role": "assistant", "content": ""}),
                                        None,
                                    )
                                    .is_ok()
                            }
                            CompletionMode::Legacy { .. } => write_sse_headers(stream).is_ok(),
                        };
                        if !init_ok {
                            client_disconnected = true;
                            cancel.store(true, Ordering::Release);
                            break;
                        }
                        stream_headers_sent = true;
                    }
                    let write_ok = match mode {
                        CompletionMode::Chat {
                            completion_id,
                            created,
                            model,
                            ..
                        } => {
                            let r_ok = reasoning.is_empty()
                                || write_sse_chunk(
                                    stream,
                                    completion_id,
                                    created,
                                    model,
                                    json!({"reasoning_content": reasoning}),
                                    None,
                                )
                                .is_ok();
                            let c_ok = !r_ok
                                || content.is_empty()
                                || write_sse_chunk(
                                    stream,
                                    completion_id,
                                    created,
                                    model,
                                    json!({"content": content}),
                                    None,
                                )
                                .is_ok();
                            r_ok && c_ok
                        }
                        CompletionMode::Legacy {
                            completion_id,
                            created,
                            model,
                            ..
                        } => {
                            content.is_empty()
                                || write_sse_json(
                                    stream,
                                    &json!({
                                        "id": completion_id,
                                        "object": "text_completion",
                                        "created": created,
                                        "model": model,
                                        "choices": [{"index": 0, "text": content, "finish_reason": Value::Null}],
                                    }),
                                )
                                .is_ok()
                        }
                    };
                    if !write_ok {
                        client_disconnected = true;
                        cancel.store(true, Ordering::Release);
                        break;
                    }
                } else {
                    reasoning_acc.push_str(&reasoning);
                    content_acc.push_str(&content);
                }
            }
            StreamEvent::Finished(res) => {
                final_outcome = Some(res);
                break;
            }
        }
    }
    drop(event_rx);

    if client_disconnected {
        return;
    }

    let outcome = match final_outcome {
        Some(Ok(o)) => o,
        Some(Err(err)) => {
            if !stream_headers_sent {
                let _ = write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({"error": {"message": err, "type": "server_error"}}),
                );
            }
            return;
        }
        None => {
            if !stream_headers_sent {
                let _ = write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({"error": {"message": "inference worker disconnected", "type": "server_error"}}),
                );
            }
            return;
        }
    };

    let usage = UsageOut {
        prompt_tokens: prompt_len,
        completion_tokens: outcome.generated_tokens,
        total_tokens: prompt_len + outcome.generated_tokens,
    };

    match mode {
        CompletionMode::Chat {
            completion_id,
            created,
            model,
            stream: true,
            include_usage,
        } => {
            let finish_reason = if !outcome.tool_calls.is_empty() {
                "tool_calls"
            } else if outcome.hit_stop_or_eos {
                "stop"
            } else {
                "length"
            };
            if !stream_headers_sent
                && (write_sse_headers(stream).is_err()
                    || write_sse_chunk(
                        stream,
                        completion_id,
                        created,
                        model,
                        json!({"role": "assistant", "content": ""}),
                        None,
                    )
                    .is_err())
            {
                return;
            }
            if !outcome.tool_calls.is_empty() {
                let indexed: Vec<Value> = outcome
                    .tool_calls
                    .iter()
                    .enumerate()
                    .map(|(idx, tc)| {
                        json!({
                            "index": idx,
                            "id": tc.id,
                            "type": tc.kind,
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            }
                        })
                    })
                    .collect();
                let _ = write_sse_chunk(
                    stream,
                    completion_id,
                    created,
                    model,
                    json!({"tool_calls": indexed}),
                    None,
                );
            }
            let _ = write_sse_chunk(
                stream,
                completion_id,
                created,
                model,
                json!({}),
                Some(finish_reason),
            );
            if include_usage {
                let usage_chunk = json!({
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [],
                    "usage": usage,
                    "timings": outcome.timings,
                });
                let _ = write_sse_json(stream, &usage_chunk);
            }
            let _ = stream.write_all(b"data: [DONE]\n\n");
            let _ = stream.flush();
        }
        CompletionMode::Chat {
            completion_id,
            created,
            model,
            stream: false,
            ..
        } => {
            let finish_reason = if !outcome.tool_calls.is_empty() {
                "tool_calls"
            } else if outcome.hit_stop_or_eos {
                "stop"
            } else {
                "length"
            };
            let mut msg = serde_json::Map::new();
            msg.insert("role".to_owned(), Value::String("assistant".to_owned()));
            if content_acc.is_empty() && !outcome.tool_calls.is_empty() {
                msg.insert("content".to_owned(), Value::Null);
            } else {
                msg.insert("content".to_owned(), Value::String(content_acc));
            }
            if !reasoning_acc.is_empty() {
                msg.insert("reasoning_content".to_owned(), Value::String(reasoning_acc));
            }
            if !outcome.tool_calls.is_empty()
                && let Ok(tc_val) = serde_json::to_value(&outcome.tool_calls)
            {
                msg.insert("tool_calls".to_owned(), tc_val);
            }
            let body = json!({
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": Value::Object(msg),
                    "finish_reason": finish_reason
                }],
                "usage": usage,
                "timings": outcome.timings,
            });
            let _ = write_json_response(stream, 200, "OK", &body);
        }
        CompletionMode::Legacy {
            completion_id,
            created,
            model,
            stream: true,
        } => {
            let finish_reason = if outcome.hit_stop_or_eos {
                "stop"
            } else {
                "length"
            };
            if !stream_headers_sent && write_sse_headers(stream).is_err() {
                return;
            }
            let end_ev = json!({
                "id": completion_id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                "usage": usage,
                "timings": outcome.timings,
            });
            let _ = write_sse_json(stream, &end_ev);
            let _ = stream.write_all(b"data: [DONE]\n\n");
            let _ = stream.flush();
        }
        CompletionMode::Legacy {
            completion_id,
            created,
            model,
            stream: false,
        } => {
            let finish_reason = if outcome.hit_stop_or_eos {
                "stop"
            } else {
                "length"
            };
            let body = json!({
                "id": completion_id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "text": content_acc,
                    "finish_reason": finish_reason,
                }],
                "usage": usage,
                "timings": outcome.timings,
            });
            let _ = write_json_response(stream, 200, "OK", &body);
        }
    }
}

fn enqueue_inference_job(
    state: &SharedState,
    spec: CompletionJobSpec,
) -> Result<EnqueuedJob, (u16, &'static str, &'static str)> {
    let (event_tx, events) = mpsc::sync_channel::<StreamEvent>(64);
    let cancel = Arc::new(AtomicBool::new(false));
    let job = InferenceJob {
        prompt_tokens: spec.prompt_tokens,
        max_tokens: spec.max_tokens,
        sampling: spec.sampling,
        splitter: spec.splitter,
        cancel: Arc::clone(&cancel),
        event_tx,
    };
    let guard = state.job_tx.lock().map_err(|_| {
        (
            500,
            "Internal Server Error",
            "inference queue mutex poisoned",
        )
    })?;
    guard.try_send(job).map_err(|err| match err {
        mpsc::TrySendError::Full(_) => (
            503,
            "Service Unavailable",
            "inference queue is full; retry shortly",
        ),
        mpsc::TrySendError::Disconnected(_) => (
            503,
            "Service Unavailable",
            "inference worker is shutting down",
        ),
    })?;
    Ok(EnqueuedJob { events, cancel })
}

#[allow(clippy::too_many_arguments)]
fn run_slot_generation<F>(
    slot: &mut InferenceSlot,
    cfg: &ServerConfig,
    tokenizer: &BpeTokenizer,
    prompt_tokens: &[u32],
    max_tokens: usize,
    sampling: SamplingParams,
    splitter: StreamContentSplitter,
    cancel: &AtomicBool,
    on_delta: F,
) -> Result<GenerationOutcome, String>
where
    F: FnMut(String, String) -> bool,
{
    let res = run_slot_generation_inner(
        slot,
        cfg,
        tokenizer,
        prompt_tokens,
        max_tokens,
        sampling,
        splitter,
        cancel,
        on_delta,
    );
    if res.is_err() {
        // Own the cache invariant inside `InferenceSlot`: any mid-flight failure invalidates the
        // prefix cache so the next request cleanly resets runner + accelerator states.
        slot.committed_tokens.clear();
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn run_slot_generation_inner<F>(
    slot: &mut InferenceSlot,
    cfg: &ServerConfig,
    tokenizer: &BpeTokenizer,
    prompt_tokens: &[u32],
    max_tokens: usize,
    sampling: SamplingParams,
    mut splitter: StreamContentSplitter,
    cancel: &AtomicBool,
    mut on_delta: F,
) -> Result<GenerationOutcome, String>
where
    F: FnMut(String, String) -> bool,
{
    let vocab_size = slot.model.config().vocab_size();
    let max_seq_len = cfg.max_seq_len;
    let use_mtp = cfg.use_mtp;
    let spec_ngram = cfg.spec_ngram;
    let use_speculative = (use_mtp || spec_ngram > 0) && sampling.is_pure_greedy();

    // 1. Prompt prefix KV+GDN+MTP cache reuse (strictly checks trunk position, MTP position,
    //    and retained hidden column validity before reusing state).
    let t_prefill = Instant::now();
    let cache_n = if !slot.committed_tokens.is_empty()
        && slot.committed_tokens.len() == slot.runner.trunk_position()
        && (!use_mtp || slot.runner.mtp_position() == Some(slot.committed_tokens.len() - 1))
        && slot.runner.last_normed_hidden(slot.last_h_col).is_some()
        && prompt_tokens.len() >= slot.committed_tokens.len()
        && prompt_tokens[..slot.committed_tokens.len()] == slot.committed_tokens[..]
    {
        slot.committed_tokens.len()
    } else {
        slot.runner
            .reset_with_weights(&mut slot.model)
            .map_err(|err| err.to_string())?;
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
            && slot.runner.mtp_position().unwrap_or(max_seq_len) < max_seq_len
        {
            slot.runner
                .sync_mtp_kv_from_trunk_col(
                    &mut slot.model,
                    chunk[0],
                    slot.last_h_col,
                    slot.last_h_pos,
                )
                .map_err(|err| err.to_string())?;
        }

        if let Some(last_logits) = slot
            .runner
            .forward_prefill_chunk(&mut slot.model, chunk, is_last_chunk)
            .map_err(|err| err.to_string())?
        {
            slot.last_logits.copy_from_slice(last_logits);
        }
        let last_col = chunk_len - 1;
        slot.committed_tokens.extend_from_slice(chunk);

        if use_mtp {
            for j in 0..last_col {
                if slot.runner.mtp_position().unwrap_or(max_seq_len) < max_seq_len {
                    let pos_u32 = u32::try_from(chunk_start_pos + j)
                        .map_err(|_| "prefill position overflow".to_owned())?;
                    slot.runner
                        .sync_mtp_kv_from_trunk_col(&mut slot.model, chunk[j + 1], j, pos_u32)
                        .map_err(|err| err.to_string())?;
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
            let Some(mut snap) = slot.snap.take() else {
                return Err("missing trunk snapshot for speculative serve loop".to_owned());
            };
            let spec_res = (|| -> Result<(), String> {
                let mut cur_tok = first_tok;
                let mut cur_h_col = slot.last_h_col;
                let mut cur_h_pos = slot.last_h_pos;

                loop {
                    if cancel.load(Ordering::Acquire) {
                        client_cancelled = true;
                        break;
                    }
                    let trunk_pos = slot.runner.trunk_position();
                    if trunk_pos >= max_seq_len {
                        break;
                    }
                    let rem = max_tokens.saturating_sub(generated_tokens);
                    if rem == 0 {
                        break;
                    }
                    let mtp_pos = slot.runner.mtp_position().unwrap_or(0);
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
                        m = draft_ngram_from_history(
                            &history,
                            spec_ngram,
                            &mut slot.drafts[..ng_cap],
                        );
                        if m > 0 && use_mtp && mtp_pos < max_seq_len {
                            slot.runner
                                .sync_mtp_kv_from_trunk_col(
                                    &mut slot.model,
                                    cur_tok,
                                    cur_h_col,
                                    cur_h_pos,
                                )
                                .map_err(|err| err.to_string())?;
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
                            .runner
                            .forward_mtp_draft_from_trunk_col(
                                &mut slot.model,
                                cur_tok,
                                cur_h_col,
                                cur_h_pos,
                            )
                            .map_err(|err| err.to_string())?;
                        let mut prev_draft =
                            argmax_token(mtp_logits).map_err(|err| err.to_string())?;
                        slot.drafts[0] = prev_draft;
                        m = 1;

                        if mtp_cap >= 2 && !slot.stop_token_ids.contains(&prev_draft) {
                            let mtp_verified_pos = slot.runner.mtp_position().unwrap_or(0);
                            for (step, d_slot) in
                                slot.drafts.iter_mut().enumerate().take(mtp_cap).skip(1)
                            {
                                if slot.runner.mtp_position().unwrap_or(max_seq_len) >= max_seq_len
                                {
                                    break;
                                }
                                let step_pos = cur_h_pos
                                    .checked_add(
                                        u32::try_from(step)
                                            .map_err(|_| "step overflow".to_owned())?,
                                    )
                                    .ok_or("MTP draft position overflow")?;
                                let next_logits = slot
                                    .runner
                                    .forward_mtp_draft_from_mtp_hidden(
                                        &mut slot.model,
                                        prev_draft,
                                        step_pos,
                                    )
                                    .map_err(|err| err.to_string())?;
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
                                slot.runner
                                    .rollback_mtp_to(mtp_verified_pos)
                                    .map_err(|err| err.to_string())?;
                            }
                        }
                    }

                    if m == 0 {
                        if use_mtp && mtp_pos < max_seq_len {
                            slot.runner
                                .sync_mtp_kv_from_trunk_col(
                                    &mut slot.model,
                                    cur_tok,
                                    cur_h_col,
                                    cur_h_pos,
                                )
                                .map_err(|err| err.to_string())?;
                        }
                        let logits = slot
                            .runner
                            .forward_columns(&mut slot.model, &[cur_tok])
                            .map_err(|err| err.to_string())?;
                        slot.last_logits.copy_from_slice(&logits[..vocab_size]);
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
                    let logits = slot
                        .runner
                        .forward_columns_with_snapshot(
                            &mut slot.model,
                            &slot.verify_buf[..=m],
                            Some((&mut snap, 0)),
                        )
                        .map_err(|err| err.to_string())?;

                    let mut accepted = 0usize;
                    let mut mismatch_tok = 0u32;
                    for j in 0..m {
                        let v_next = argmax_token(&logits[j * vocab_size..(j + 1) * vocab_size])
                            .map_err(|err| err.to_string())?;
                        if v_next == slot.drafts[j] {
                            accepted += 1;
                        } else {
                            mismatch_tok = v_next;
                            break;
                        }
                    }
                    let bonus_tok = if accepted == m {
                        slot.last_logits
                            .copy_from_slice(&logits[m * vocab_size..(m + 1) * vocab_size]);
                        argmax_token(&slot.last_logits).map_err(|err| err.to_string())?
                    } else {
                        0
                    };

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
                        if use_mtp {
                            for j in 0..m {
                                if slot.runner.mtp_position().unwrap_or(max_seq_len) < max_seq_len {
                                    let sync_pos = pos_t0
                                        .checked_add(
                                            u32::try_from(j)
                                                .map_err(|_| "pos overflow".to_owned())?,
                                        )
                                        .ok_or("MTP sync position overflow")?;
                                    slot.runner
                                        .sync_mtp_kv_from_trunk_col(
                                            &mut slot.model,
                                            slot.drafts[j],
                                            j,
                                            sync_pos,
                                        )
                                        .map_err(|err| err.to_string())?;
                                }
                            }
                        }
                        cur_h_col = m;
                        cur_h_pos = pos_t0
                            .checked_add(u32::try_from(m).map_err(|_| "pos overflow".to_owned())?)
                            .ok_or("trunk position overflow")?;
                        slot.last_h_col = cur_h_col;
                        slot.last_h_pos = cur_h_pos;
                        if emit_one(
                            bonus_tok,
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
                        cur_tok = bonus_tok;
                    } else if accepted == 0 {
                        slot.last_logits.copy_from_slice(&logits[..vocab_size]);
                        slot.runner
                            .restore_trunk_snapshot_with_weights(&mut slot.model, &snap)
                            .map_err(|err| err.to_string())?;
                        slot.committed_tokens.push(cur_tok);
                        cur_h_col = 0;
                        cur_h_pos = pos_t0;
                        slot.last_h_col = cur_h_col;
                        slot.last_h_pos = cur_h_pos;
                        if emit_one(
                            mismatch_tok,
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
                        cur_tok = mismatch_tok;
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
                                mismatch_tok,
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
                        slot.runner
                            .restore_trunk_snapshot_with_weights(&mut slot.model, &snap)
                            .map_err(|err| err.to_string())?;
                        slot.committed_tokens.push(cur_tok);
                        if use_mtp
                            && slot.runner.mtp_position().unwrap_or(max_seq_len) < max_seq_len
                        {
                            slot.runner
                                .sync_mtp_kv_from_trunk_col(
                                    &mut slot.model,
                                    slot.drafts[0],
                                    0,
                                    pos_t0,
                                )
                                .map_err(|err| err.to_string())?;
                        }
                        let replay_slice = &slot.drafts[..accepted];
                        let replay_logits = slot
                            .runner
                            .forward_columns(&mut slot.model, replay_slice)
                            .map_err(|err| err.to_string())?;
                        let last_rep = accepted - 1;
                        slot.last_logits.copy_from_slice(
                            &replay_logits[last_rep * vocab_size..(last_rep + 1) * vocab_size],
                        );
                        slot.committed_tokens.extend_from_slice(replay_slice);
                        if use_mtp {
                            for j in 1..accepted {
                                if slot.runner.mtp_position().unwrap_or(max_seq_len) < max_seq_len {
                                    let sync_pos = pos_t0
                                        .checked_add(
                                            u32::try_from(j)
                                                .map_err(|_| "pos overflow".to_owned())?,
                                        )
                                        .ok_or("MTP sync position overflow")?;
                                    slot.runner
                                        .sync_mtp_kv_from_trunk_col(
                                            &mut slot.model,
                                            slot.drafts[j],
                                            j - 1,
                                            sync_pos,
                                        )
                                        .map_err(|err| err.to_string())?;
                                }
                            }
                        }
                        cur_tok = mismatch_tok;
                        cur_h_col = accepted - 1;
                        cur_h_pos = pos_t0
                            .checked_add(
                                u32::try_from(accepted).map_err(|_| "pos overflow".to_owned())?,
                            )
                            .ok_or("trunk position overflow")?;
                        slot.last_h_col = cur_h_col;
                        slot.last_h_pos = cur_h_pos;
                    }
                }
                Ok(())
            })();
            slot.snap = Some(snap);
            spec_res?;
        } else {
            let mut next_tok = first_tok;
            loop {
                if cancel.load(Ordering::Acquire) {
                    client_cancelled = true;
                    break;
                }
                let trunk_pos = slot.runner.trunk_position();
                if trunk_pos >= max_seq_len {
                    break;
                }
                if use_mtp && slot.runner.mtp_position().unwrap_or(max_seq_len) < max_seq_len {
                    slot.runner
                        .sync_mtp_kv_from_trunk_col(
                            &mut slot.model,
                            next_tok,
                            slot.last_h_col,
                            slot.last_h_pos,
                        )
                        .map_err(|err| err.to_string())?;
                }
                let logits = slot
                    .runner
                    .forward_columns(&mut slot.model, &[next_tok])
                    .map_err(|err| err.to_string())?;
                slot.last_logits.copy_from_slice(&logits[..vocab_size]);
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

/// `Read` adapter over `TcpStream` that enforces a single cumulative deadline across every
/// underlying `read()` syscall, preventing slowloris trickle attacks inside headers or bodies.
struct DeadlineReader<'a> {
    stream: &'a mut TcpStream,
    deadline: Instant,
}

impl<'a> DeadlineReader<'a> {
    fn new(stream: &'a mut TcpStream, deadline: Instant) -> Self {
        Self { stream, deadline }
    }

    fn inner_stream_mut(&mut self) -> &mut TcpStream {
        self.stream
    }
}

impl Read for DeadlineReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let now = Instant::now();
        if now >= self.deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "HTTP request read deadline exceeded",
            ));
        }
        let _ = self.stream.set_read_timeout(Some(self.deadline - now));
        self.stream.read(buf)
    }
}

fn map_read_err(err: &io::Error, context: &str) -> (u16, &'static str, String) {
    if err.kind() == io::ErrorKind::TimedOut || err.kind() == io::ErrorKind::WouldBlock {
        (408, "Request Timeout", "HTTP request read timed out".into())
    } else {
        (400, "Bad Request", format!("{context}: {err}"))
    }
}

/// Reads a single `\n`-terminated line without ever buffering more than `max_bytes` bytes.
fn read_line_bounded<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
    overflow_status: (u16, &'static str, &'static str),
) -> Result<Option<Vec<u8>>, (u16, &'static str, String)> {
    let mut line = Vec::new();
    loop {
        let buf = reader
            .fill_buf()
            .map_err(|err| map_read_err(&err, "HTTP read error"))?;
        if buf.is_empty() {
            if line.is_empty() {
                return Ok(None);
            }
            return Err((400, "Bad Request", "unexpected EOF in HTTP framing".into()));
        }
        if let Some(nl_pos) = buf.iter().position(|&b| b == b'\n') {
            let take = nl_pos + 1;
            if line.len().saturating_add(take) > max_bytes {
                return Err((
                    overflow_status.0,
                    overflow_status.1,
                    overflow_status.2.into(),
                ));
            }
            line.extend_from_slice(&buf[..take]);
            reader.consume(take);
            return Ok(Some(line));
        }
        let avail = buf.len();
        if line.len().saturating_add(avail) > max_bytes {
            return Err((
                overflow_status.0,
                overflow_status.1,
                overflow_status.2.into(),
            ));
        }
        line.extend_from_slice(buf);
        reader.consume(avail);
    }
}

fn is_valid_header_name(name: &str) -> bool {
    !name.is_empty()
        && name.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(
                    b,
                    b'!' | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'\''
                        | b'*'
                        | b'+'
                        | b'-'
                        | b'.'
                        | b'^'
                        | b'_'
                        | b'`'
                        | b'|'
                        | b'~'
                )
        })
}

fn read_http_request(
    stream: &mut TcpStream,
) -> Result<Option<HttpRequest>, (u16, &'static str, String)> {
    let deadline = Instant::now() + READ_TIMEOUT;
    let mut reader = BufReader::new(DeadlineReader::new(stream, deadline));
    let mut raw_lines: Vec<String> = Vec::new();
    let mut total_hdr = 0usize;

    loop {
        let remaining = MAX_HEADER_BYTES.saturating_sub(total_hdr);
        if remaining == 0 {
            return Err((
                431,
                "Request Header Fields Too Large",
                "HTTP headers exceed 64 KiB cap".into(),
            ));
        }
        let Some(raw) = read_line_bounded(
            &mut reader,
            remaining,
            (
                431,
                "Request Header Fields Too Large",
                "HTTP headers exceed 64 KiB cap",
            ),
        )?
        else {
            if raw_lines.is_empty() {
                return Ok(None);
            }
            return Err((400, "Bad Request", "unexpected EOF in HTTP headers".into()));
        };
        total_hdr = total_hdr.saturating_add(raw.len());
        let line_str = String::from_utf8(raw)
            .map_err(|_| (400, "Bad Request", "non-UTF-8 HTTP headers".into()))?;
        let stripped = line_str
            .strip_suffix("\r\n")
            .or_else(|| line_str.strip_suffix('\n'))
            .unwrap_or(&line_str);
        if stripped.contains('\r') {
            return Err((400, "Bad Request", "bare CR inside HTTP header line".into()));
        }
        if stripped.is_empty() {
            break;
        }
        raw_lines.push(stripped.to_owned());
    }

    let mut lines = raw_lines.into_iter();
    let req_line = lines
        .next()
        .ok_or_else(|| (400, "Bad Request", "empty HTTP request line".to_owned()))?;
    let mut parts = req_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| (400, "Bad Request", "missing HTTP method".to_owned()))?
        .to_owned();
    let path = parts
        .next()
        .ok_or_else(|| (400, "Bad Request", "missing HTTP path".to_owned()))?
        .to_owned();
    let version = parts
        .next()
        .ok_or_else(|| (400, "Bad Request", "missing HTTP version".to_owned()))?;
    if parts.next().is_some() || (version != "HTTP/1.1" && version != "HTTP/1.0") {
        return Err((400, "Bad Request", "invalid HTTP request line".into()));
    }

    let mut headers = Vec::new();
    let mut content_length: Option<usize> = None;
    let mut transfer_encoding: Option<String> = None;
    let mut expect_continue = false;

    for hline in lines {
        let Some((raw_name, raw_val)) = hline.split_once(':') else {
            return Err((400, "Bad Request", "malformed HTTP header line".into()));
        };
        if !is_valid_header_name(raw_name) {
            return Err((400, "Bad Request", "invalid HTTP header name".into()));
        }
        let lower_name = raw_name.to_ascii_lowercase();
        let val = raw_val.trim().to_owned();
        match lower_name.as_str() {
            "content-length" => {
                if content_length.is_some() {
                    return Err((400, "Bad Request", "duplicate Content-Length header".into()));
                }
                if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                    return Err((400, "Bad Request", "invalid Content-Length header".into()));
                }
                let parsed: usize = val
                    .parse()
                    .map_err(|_| (400, "Bad Request", "Content-Length overflow".into()))?;
                content_length = Some(parsed);
            }
            "transfer-encoding" => {
                if transfer_encoding.is_some() {
                    return Err((
                        400,
                        "Bad Request",
                        "duplicate Transfer-Encoding header".into(),
                    ));
                }
                transfer_encoding = Some(val.to_ascii_lowercase());
            }
            "expect" if val.eq_ignore_ascii_case("100-continue") => {
                expect_continue = true;
            }
            _ => {}
        }
        headers.push((lower_name, val));
    }

    if transfer_encoding.is_some() && content_length.is_some() {
        return Err((
            400,
            "Bad Request",
            "conflicting Transfer-Encoding and Content-Length headers".into(),
        ));
    }

    let is_chunked = match transfer_encoding.as_deref() {
        None => false,
        Some("chunked") => true,
        Some(_) => {
            return Err((
                501,
                "Not Implemented",
                "unsupported Transfer-Encoding (only `chunked` is supported)".into(),
            ));
        }
    };

    if let Some(len) = content_length
        && len > MAX_BODY_BYTES
    {
        return Err((
            413,
            "Payload Too Large",
            format!("request body exceeds {MAX_BODY_BYTES} byte cap"),
        ));
    }

    if expect_continue && version == "HTTP/1.1" {
        let sock = reader.get_mut().inner_stream_mut();
        let _ = sock.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = sock.flush();
    }

    let body = if is_chunked {
        read_chunked_body(&mut reader)?
    } else if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        reader
            .read_exact(&mut buf)
            .map_err(|err| map_read_err(&err, "incomplete HTTP request body"))?;
        buf
    } else {
        Vec::new()
    };

    Ok(Some(HttpRequest {
        method,
        path,
        headers,
        body,
    }))
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>, (u16, &'static str, String)> {
    let mut out = Vec::new();
    loop {
        let Some(raw_size) = read_line_bounded(
            reader,
            MAX_CHUNK_LINE_BYTES,
            (400, "Bad Request", "chunk size line exceeds 8 KiB cap"),
        )?
        else {
            return Err((400, "Bad Request", "unexpected EOF in chunked body".into()));
        };
        if !raw_size.ends_with(b"\r\n") {
            return Err((
                400,
                "Bad Request",
                "chunk size line must be terminated by CRLF".into(),
            ));
        }
        let size_str = std::str::from_utf8(&raw_size[..raw_size.len() - 2])
            .map_err(|_| (400, "Bad Request", "non-UTF-8 chunk size line".into()))?;
        let hex = size_str.split(';').next().unwrap_or("").trim();
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err((400, "Bad Request", "invalid chunk size".into()));
        }
        let chunk_len = usize::from_str_radix(hex, 16)
            .map_err(|_| (400, "Bad Request", "chunk size overflow".into()))?;
        if chunk_len == 0 {
            let mut trailer_bytes = 0usize;
            loop {
                let remaining = MAX_HEADER_BYTES.saturating_sub(trailer_bytes);
                if remaining == 0 {
                    return Err((
                        431,
                        "Request Header Fields Too Large",
                        "chunked trailers exceed 64 KiB cap".into(),
                    ));
                }
                let Some(trailer) = read_line_bounded(
                    reader,
                    remaining,
                    (
                        431,
                        "Request Header Fields Too Large",
                        "chunked trailers exceed 64 KiB cap",
                    ),
                )?
                else {
                    return Err((
                        400,
                        "Bad Request",
                        "unexpected EOF in chunked trailers".into(),
                    ));
                };
                if !trailer.ends_with(b"\r\n") {
                    return Err((
                        400,
                        "Bad Request",
                        "chunked trailer must be terminated by CRLF".into(),
                    ));
                }
                trailer_bytes = trailer_bytes.saturating_add(trailer.len());
                if trailer == b"\r\n" {
                    break;
                }
            }
            break;
        }
        let next_total = out.len().saturating_add(chunk_len);
        if next_total > MAX_BODY_BYTES {
            return Err((
                413,
                "Payload Too Large",
                "chunked request body exceeds 16 MiB cap".into(),
            ));
        }
        let start = out.len();
        out.resize(next_total, 0);
        reader
            .read_exact(&mut out[start..])
            .map_err(|err| map_read_err(&err, "incomplete chunk payload"))?;
        let mut crlf = [0u8; 2];
        reader
            .read_exact(&mut crlf)
            .map_err(|err| map_read_err(&err, "missing CRLF after chunk"))?;
        if crlf != *b"\r\n" {
            return Err((
                400,
                "Bad Request",
                "invalid chunk terminator (expected CRLF)".into(),
            ));
        }
    }
    Ok(out)
}

fn is_authorized(req: &HttpRequest, expected_key: Option<&str>) -> bool {
    let Some(expected) = expected_key else {
        return true;
    };
    if let Some(auth) = req.header("authorization")
        && let Some((scheme, token)) = auth.split_once(' ')
        && scheme.eq_ignore_ascii_case("bearer")
    {
        return constant_time_eq(token.trim().as_bytes(), expected.as_bytes());
    }
    if let Some(key) = req.header("x-api-key") {
        return constant_time_eq(key.trim().as_bytes(), expected.as_bytes());
    }
    false
}

/// Constant-time secret comparison whose loop trip count depends solely on `expected.len()`.
fn constant_time_eq(candidate: &[u8], expected: &[u8]) -> bool {
    let mut diff = candidate.len() ^ expected.len();
    for (i, &exp_byte) in expected.iter().enumerate() {
        let cand_byte = if candidate.is_empty() {
            0u8
        } else {
            candidate[i % candidate.len()]
        };
        diff |= core::hint::black_box(usize::from(cand_byte ^ exp_byte));
    }
    core::hint::black_box(diff) == 0
}

fn percent_decode_path(raw: &str) -> Result<String, &'static str> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err("truncated percent escape");
            }
            let hi = (bytes[i + 1] as char)
                .to_digit(16)
                .ok_or("invalid percent escape")?;
            let lo = (bytes[i + 2] as char)
                .to_digit(16)
                .ok_or("invalid percent escape")?;
            let val = ((hi << 4) | lo) as u8;
            if val == 0 {
                return Err("null byte in path");
            }
            out.push(val);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| "non-UTF-8 path")
}

fn serve_static_file(static_root: &Path, route: &str, head_only: bool, stream: &mut TcpStream) {
    let Ok(decoded) = percent_decode_path(route) else {
        let _ = write_plain_response(stream, 400, "Bad Request", "invalid path");
        return;
    };
    let rel = decoded.trim_start_matches('/');
    if rel.contains('\0') || rel.contains('\\') || rel.split('/').any(|seg| seg == "..") {
        let _ = write_plain_response(stream, 400, "Bad Request", "invalid path");
        return;
    }
    let candidate = if rel.is_empty() {
        static_root.join("index.html")
    } else {
        static_root.join(rel)
    };
    let target = match fs::canonicalize(&candidate) {
        Ok(p) if p.starts_with(static_root) && p.is_file() => p,
        _ => match fs::canonicalize(static_root.join("index.html")) {
            Ok(idx) if idx.starts_with(static_root) && idx.is_file() && !rel.contains('.') => idx,
            _ => {
                let _ = write_plain_response(stream, 404, "Not Found", "not found");
                return;
            }
        },
    };
    let Ok(file) = File::open(&target) else {
        let _ = write_plain_response(stream, 404, "Not Found", "not found");
        return;
    };
    let Ok(meta) = file.metadata() else {
        let _ = write_plain_response(stream, 404, "Not Found", "not found");
        return;
    };
    if !meta.is_file() {
        let _ = write_plain_response(stream, 404, "Not Found", "not found");
        return;
    }
    if meta.len() > MAX_STATIC_FILE_BYTES as u64 {
        let _ = write_plain_response(stream, 413, "Payload Too Large", "static asset too large");
        return;
    }
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(MAX_STATIC_FILE_BYTES));
    if file
        .take((MAX_STATIC_FILE_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .is_err()
    {
        let _ = write_plain_response(stream, 500, "Internal Server Error", "read error");
        return;
    }
    if bytes.len() > MAX_STATIC_FILE_BYTES {
        let _ = write_plain_response(stream, 413, "Payload Too Large", "static asset too large");
        return;
    }
    let mime = match target.extension().and_then(|e| e.to_str()) {
        Some("html") => "text/html; charset=utf-8",
        Some("js" | "mjs") => "application/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("json") => "application/json; charset=utf-8",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("ico") => "image/x-icon",
        Some("woff2") => "font/woff2",
        Some("wasm") => "application/wasm",
        _ => "application/octet-stream",
    };
    let _ = write_bytes_response(stream, 200, "OK", mime, &bytes, head_only);
}

fn write_empty_cors(stream: &mut TcpStream, status: u16, reason: &str) -> io::Result<()> {
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, HEAD, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key\r\n\
         Content-Length: 0\r\n\
         Connection: close\r\n\r\n"
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn write_plain_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    body: &str,
) -> io::Result<()> {
    write_bytes_response(
        stream,
        status,
        reason,
        "text/plain; charset=utf-8",
        body.as_bytes(),
        false,
    )
}

fn write_bytes_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
    head_only: bool,
) -> io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    if !head_only {
        stream.write_all(body)?;
    }
    stream.flush()
}

fn write_json_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    body: &Value,
) -> io::Result<()> {
    let payload =
        serde_json::to_vec(body).map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
    write_bytes_response(stream, status, reason, "application/json", &payload, false)
}

fn write_sse_headers(stream: &mut TcpStream) -> io::Result<()> {
    let header = "HTTP/1.1 200 OK\r\n\
        Content-Type: text/event-stream\r\n\
        Cache-Control: no-cache\r\n\
        X-Content-Type-Options: nosniff\r\n\
        Access-Control-Allow-Origin: *\r\n\
        Connection: close\r\n\r\n";
    stream.write_all(header.as_bytes())?;
    stream.flush()
}

fn write_sse_chunk(
    stream: &mut TcpStream,
    id: &str,
    created: u64,
    model: &str,
    delta: Value,
    finish_reason: Option<&str>,
) -> io::Result<()> {
    let payload = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    });
    write_sse_json(stream, &payload)
}

fn write_sse_json(stream: &mut TcpStream, payload: &Value) -> io::Result<()> {
    let line = serde_json::to_string(payload)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
    stream.write_all(b"data: ")?;
    stream.write_all(line.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_time_eq_and_case_insensitive_bearer_auth_behave_strictly() {
        assert!(constant_time_eq(b"secret123", b"secret123"));
        assert!(!constant_time_eq(b"secret123", b"secret124"));
        assert!(!constant_time_eq(b"secret123", b"secret12"));
        assert!(!constant_time_eq(b"", b"secret123"));

        let req = HttpRequest {
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            headers: vec![("authorization".into(), "BEARER top-secret".into())],
            body: Vec::new(),
        };
        assert!(is_authorized(&req, None));
        assert!(is_authorized(&req, Some("top-secret")));
        assert!(!is_authorized(&req, Some("wrong")));

        let no_auth = HttpRequest {
            method: "GET".into(),
            path: "/v1/models".into(),
            headers: Vec::new(),
            body: Vec::new(),
        };
        assert!(!is_authorized(&no_auth, Some("top-secret")));
    }

    #[test]
    fn read_chunked_body_enforces_strict_crlf_hex_and_line_caps() {
        let raw = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        let mut cursor = io::Cursor::new(&raw[..]);
        let decoded = read_chunked_body(&mut cursor);
        assert!(matches!(decoded, Ok(ref b) if b == b"hello world"));

        // Reject leading `+` in hex size, invalid trailing bytes, and LF-only framing.
        for bad in [
            &b"+5\r\nhello\r\n0\r\n\r\n"[..],
            &b"5\r\nhelloXX0\r\n\r\n"[..],
            &b"5\nhello\n0\n\n"[..],
            &b"ZZ\r\n"[..],
        ] {
            let mut c = io::Cursor::new(bad);
            assert!(read_chunked_body(&mut c).is_err());
        }

        // Bounded line reader rejects oversized line without reading unbounded input.
        let huge = vec![b'A'; MAX_CHUNK_LINE_BYTES + 128];
        let mut c_huge = io::Cursor::new(&huge[..]);
        assert!(read_chunked_body(&mut c_huge).is_err());
    }

    #[test]
    fn read_http_request_rejects_smuggling_and_parses_valid_post()
    -> Result<(), Box<dyn std::error::Error>> {
        let send_and_parse =
            |raw: &'static [u8]| -> Result<Option<HttpRequest>, (u16, &'static str, String)> {
                let Ok(listener) = TcpListener::bind("127.0.0.1:0") else {
                    return Err((500, "Internal Server Error", "bind failed".into()));
                };
                let Ok(addr) = listener.local_addr() else {
                    return Err((500, "Internal Server Error", "local_addr failed".into()));
                };
                let handle = std::thread::spawn(move || {
                    if let Ok(mut client) = TcpStream::connect(addr) {
                        let _ = client.write_all(raw);
                        let _ = client.flush();
                    }
                });
                let res = match listener.accept() {
                    Ok((mut srv, _)) => read_http_request(&mut srv),
                    Err(e) => Err((500, "Internal Server Error", e.to_string())),
                };
                let _ = handle.join();
                res
            };

        // Valid POST.
        let ok = send_and_parse(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer abc\r\nContent-Length: 17\r\n\r\n{\"hello\":\"world\"}",
        )
        .map_err(|(_, _, m)| m)?
        .ok_or("expected request")?;
        assert_eq!(ok.method, "POST");
        assert_eq!(ok.body, br#"{"hello":"world"}"#);

        // Reject duplicate Content-Length (CL-CL smuggling).
        assert!(
            send_and_parse(
                b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}",
            )
            .is_err()
        );
        // Reject simultaneous Transfer-Encoding + Content-Length (CL-TE smuggling).
        assert!(
            send_and_parse(
                b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n0\r\n\r\n",
            )
            .is_err()
        );
        // Reject space before colon in header name.
        assert!(send_and_parse(b"GET /health HTTP/1.1\r\nHost : localhost\r\n\r\n").is_err());
        // Reject unsupported transfer coding.
        assert!(matches!(
            send_and_parse(
                b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: gzip, chunked\r\n\r\n",
            ),
            Err((501, _, _))
        ));
        Ok(())
    }

    #[test]
    fn percent_decode_handles_valid_and_rejects_null_or_truncated() {
        assert_eq!(
            percent_decode_path("/my%20file.js").ok().as_deref(),
            Some("/my file.js")
        );
        assert!(percent_decode_path("/bad%00path").is_err());
        assert!(percent_decode_path("/trunc%2").is_err());
    }
}
