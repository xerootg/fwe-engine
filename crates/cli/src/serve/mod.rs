//! Pure-Rust OpenAI-compatible HTTP/1.1 inference server (`fwe serve`).
//!
//! Zero extra HTTP framework dependencies: uses bounded `std::net::TcpListener` I/O,
//! single-slot main-thread execution (pinning CUDA context ownership cleanly without `unsafe`),
//! concurrent non-blocking health/model/props/static routes, exact multi-turn prompt prefix
//! KV+GDN cache reuse, Qwen3.8 ChatML + `<think>` + tool calling, SSE streaming, and lossless
//! MTP + n-gram speculative decoding.

use std::fs::{self};
use std::io::{self};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use fwe_core::attention::KvPrecision;
use fwe_core::tensor::MAX_DECODE_COLUMNS;
use fwe_formats::tokenizer::BpeTokenizer;
use serde_json::json;

use crate::engine::ActiveEngine;
use crate::gguf_model::FpgaSplitConfig;

#[cfg(test)]
mod fake;
mod http;
mod routes;
mod slot;
#[cfg(test)]
mod tests;

use http::write_json_response;
use routes::handle_connection;
use slot::{GenerationOutcome, GenerationRequest, ModelSlot, SlotEngine, SlotSettings};

const MAX_CONCURRENT_CONNS: usize = 64;
const MAX_QUEUED_JOBS: usize = 16;
const READ_TIMEOUT: Duration = Duration::from_secs(30);
const WRITE_TIMEOUT: Duration = Duration::from_secs(60);
const REJECT_WRITE_TIMEOUT: Duration = Duration::from_secs(2);

/// Immutable server configuration shared across connection handler threads.
#[derive(Debug)]
struct ServerConfig {
    model_alias: String,
    model_path_label: String,
    /// Decode settings; the slot gets its copy from here, the HTTP side reads the context size.
    slot: SlotSettings,
    default_max_tokens: usize,
    api_key: Option<String>,
    static_dir: Option<PathBuf>,
    created_unix: u64,
}

enum StreamEvent {
    Delta { reasoning: String, content: String },
    Finished(Result<GenerationOutcome, String>),
}

struct InferenceJob {
    request: GenerationRequest,
    cancel: Arc<AtomicBool>,
    event_tx: mpsc::SyncSender<StreamEvent>,
}

struct EnqueuedJob {
    events: mpsc::Receiver<StreamEvent>,
    cancel: Arc<AtomicBool>,
}

struct SharedState {
    cfg: ServerConfig,
    tokenizer: Arc<BpeTokenizer>,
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
    let mut no_cuda_qsa = false;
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
    let fpga_cfg = FpgaSplitConfig::from_cli_args(fpga_dev, fpga_share, fpga_cpu, fpga_max_k)?;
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

    let t_load = Instant::now();
    let (tokenizer, engine) = ActiveEngine::load(
        gguf_path,
        threads,
        max_seq_len,
        kv_precision,
        gpu_vram_bytes,
        fpga_cfg.as_ref(),
        use_speculative,
        !no_cuda_qsa,
    )?;
    let load_secs = t_load.elapsed().as_secs_f64();

    if use_mtp && !engine.has_mtp() {
        return Err("`--use-mtp` requested, but GGUF checkpoint has no MTP draft weights".into());
    }
    let vocab_size = engine.vocab_size();
    let fallback_eos = engine.eos_token_id();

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
            kv_precision,
            &format!(
                "alias={model_alias}, ctx={max_seq_len}, mtp={use_mtp}, ngram={spec_ngram}, auth={}",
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
        slot: SlotSettings {
            max_seq_len,
            use_mtp,
            spec_ngram,
            spec_draft_max,
        },
        default_max_tokens,
        api_key,
        static_dir: canonical_static,
        created_unix,
    };
    let settings = cfg.slot;
    let (shared, jobs) = start_http(listener, cfg, Arc::clone(&tokenizer))?;
    // The slot stays on this thread, the one that initialized the CUDA context.
    let mut slot = ModelSlot::new(engine, settings, tokenizer, vocab_size, stop_token_ids);
    run_slot_worker(&mut slot, &shared, &jobs);
    Ok(())
}

/// Starts the acceptor thread on `listener` and returns the shared state plus the job queue a
/// slot worker drains with [`run_slot_worker`].
fn start_http(
    listener: TcpListener,
    cfg: ServerConfig,
    tokenizer: Arc<BpeTokenizer>,
) -> io::Result<(Arc<SharedState>, mpsc::Receiver<InferenceJob>)> {
    let (job_tx, job_rx) = mpsc::sync_channel::<InferenceJob>(MAX_QUEUED_JOBS);
    let shared = Arc::new(SharedState {
        cfg,
        tokenizer,
        job_tx: Mutex::new(job_tx),
        slot_busy: AtomicBool::new(false),
        active_conns: AtomicUsize::new(0),
        request_counter: AtomicU64::new(1),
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

/// Runs queued jobs on `slot` one at a time until every job sender is gone.
fn run_slot_worker(
    slot: &mut dyn SlotEngine,
    shared: &SharedState,
    jobs: &mpsc::Receiver<InferenceJob>,
) {
    while let Ok(job) = jobs.recv() {
        if job.cancel.load(Ordering::Acquire) {
            continue;
        }
        shared.slot_busy.store(true, Ordering::Release);
        let _busy = BusyGuard {
            flag: &shared.slot_busy,
        };
        let tx = job.event_tx;
        let cancel = job.cancel;
        let outcome = slot.generate(job.request, &cancel, &mut |reasoning, content| {
            if tx.send(StreamEvent::Delta { reasoning, content }).is_err() {
                cancel.store(true, Ordering::Release);
                return false;
            }
            true
        });
        let _ = tx.send(StreamEvent::Finished(outcome));
    }
}
