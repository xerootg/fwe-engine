//! Loopback HTTP tests: the real acceptor, router and slot worker driven by a [`FakeEngine`];
//! and the model-backed engine interleaving conversations on a tiny synthetic Qwen4 model.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use fwe_core::attention::KvPrecision;
use fwe_formats::tokenizer::BpeTokenizer;
use fwe_runtime::sampling::SamplingParams;
use serde_json::{Value, json};

use super::fake::FakeEngine;
use super::signals::{RateTracker, SlotSnapshot};
use super::slot::{GenerationRequest, ModelSlot, SeqId, SlotEngine, SlotSettings, StepStatus};
use super::{InferenceJob, ServerConfig, SharedState, StreamEvent, run_slot_worker, start_http};
use crate::chat::StreamContentSplitter;
use crate::engine::load_engine;

type TestResult = Result<(), Box<dyn std::error::Error>>;

const API_KEY: &str = "loopback-key";

fn tokenizer() -> Result<BpeTokenizer, Box<dyn std::error::Error>> {
    Ok(BpeTokenizer::byte_level(
        &["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
        Some("<|im_end|>"),
    )?)
}

/// Starts a server on an ephemeral loopback port with `engine` on its own worker thread.
///
/// The acceptor and worker threads live until the test binary exits: the shared state keeps the
/// job sender alive, and a test server needs no shutdown path.
fn start(engine: FakeEngine) -> Result<SocketAddr, Box<dyn std::error::Error>> {
    Ok(start_shared(engine)?.0)
}

/// The server config every loopback test runs with.
fn test_config(parallel: usize) -> ServerConfig {
    ServerConfig {
        model_alias: "fake".to_owned(),
        model_path_label: "fake.gguf".to_owned(),
        model_weights: "0123456789abcdef0123456789abcdef".to_owned(),
        order_id: Some("ggml-cpu-neon@028082ef8".to_owned()),
        slot: SlotSettings {
            max_seq_len: 4096,
            use_mtp: false,
            spec_ngram: 0,
            spec_draft_max: None,
        },
        parallel,
        default_max_tokens: 64,
        api_key: Some(API_KEY.to_owned()),
        signals_salt: None,
        static_dir: None,
        created_unix: 0,
    }
}

/// [`start`], also returning the shared state so a test can queue jobs directly.
fn start_shared(
    engine: FakeEngine,
) -> Result<(SocketAddr, Arc<SharedState>), Box<dyn std::error::Error>> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    let (shared, jobs) = start_http(
        listener,
        test_config(engine.capacity()),
        Arc::new(tokenizer()?),
        Arc::new(crate::chat::ChatMl),
    )?;
    let worker_state = Arc::clone(&shared);
    std::thread::spawn(move || {
        let mut engine = engine;
        run_slot_worker(&mut engine, &worker_state, &jobs);
    });
    Ok((addr, shared))
}

/// Starts the acceptor without a slot worker: jobs sit in the queue and the signals
/// endpoint can be read while nothing consumes them. The job receiver comes back so
/// the queue stays open until the test drops it.
/// What `start_without_worker` hands back: the address, the shared state, and the job
/// receiver a test holds to keep the queue open.
type StartedServer = (SocketAddr, Arc<SharedState>, mpsc::Receiver<InferenceJob>);

fn start_without_worker(parallel: usize) -> Result<StartedServer, Box<dyn std::error::Error>> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    let (shared, jobs) = start_http(
        listener,
        test_config(parallel),
        Arc::new(tokenizer()?),
        Arc::new(crate::chat::ChatMl),
    )?;
    Ok((addr, shared, jobs))
}

/// A [`SharedState`] with no acceptor and no worker: a test drives the worker or the
/// send path itself and reads the published state afterwards.
fn bare_shared(
    parallel: usize,
) -> Result<(Arc<SharedState>, mpsc::Receiver<InferenceJob>), Box<dyn std::error::Error>> {
    let (job_tx, job_rx) = mpsc::sync_channel(8);
    let shared = Arc::new(SharedState {
        cfg: test_config(parallel),
        tokenizer: Arc::new(tokenizer()?),
        dialect: Arc::new(crate::chat::ChatMl),
        job_tx: Mutex::new(job_tx),
        slots: (0..parallel)
            .map(|_| Mutex::new(SlotSnapshot::default()))
            .collect(),
        rates: Mutex::new(RateTracker::default()),
        queue_depth: AtomicUsize::new(0),
        draining: AtomicBool::new(false),
        active_conns: AtomicUsize::new(0),
        request_counter: AtomicU64::new(1),
    });
    Ok((shared, job_rx))
}

fn post(path: &str, body: &Value, key: Option<&str>) -> String {
    let body = body.to_string();
    let auth = key.map_or(String::new(), |k| format!("Authorization: Bearer {k}\r\n"));
    format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n{auth}\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

/// Sends `request` and reads the whole response (the server closes every connection).
fn exchange(addr: SocketAddr, request: &str) -> Result<String, Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(addr)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.write_all(request.as_bytes())?;
    let mut response = String::new();
    stream.read_to_string(&mut response)?;
    Ok(response)
}

fn split_response(response: &str) -> Result<(u16, &str), Box<dyn std::error::Error>> {
    let status = response
        .split(' ')
        .nth(1)
        .ok_or("no status line")?
        .parse::<u16>()?;
    let body = response
        .split_once("\r\n\r\n")
        .map(|(_, b)| b)
        .ok_or("no header terminator")?;
    Ok((status, body))
}

fn chat_body(stream: bool, max_tokens: usize) -> Value {
    json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": max_tokens,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": false},
    })
}

fn get(path: &str, key: Option<&str>) -> String {
    let auth = key.map_or(String::new(), |k| format!("Authorization: Bearer {k}\r\n"));
    format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n{auth}Connection: close\r\n\r\n")
}

#[test]
fn chat_completion_returns_the_scripted_text() -> TestResult {
    let (engine, log) = FakeEngine::new(vec!["Hello", ",", " world"], Duration::ZERO, 1);
    let addr = start(engine)?;
    let response = exchange(
        addr,
        &post("/v1/chat/completions", &chat_body(false, 16), Some(API_KEY)),
    )?;
    let (status, body) = split_response(&response)?;
    assert_eq!(status, 200, "{response}");
    let parsed: Value = serde_json::from_str(body)?;
    assert_eq!(
        parsed["choices"][0]["message"]["content"],
        json!("Hello, world")
    );
    assert_eq!(parsed["usage"]["completion_tokens"], json!(3));
    let prompts = log.prompts();
    assert_eq!(prompts.len(), 1);
    assert_eq!(
        parsed["usage"]["prompt_tokens"],
        json!(prompts[0].len()),
        "usage reports the prompt the slot received"
    );
    Ok(())
}

#[test]
fn signals_endpoint_reports_model_slots_and_prefix_chains() -> TestResult {
    let (engine, _log) = FakeEngine::new(vec!["ok"], Duration::ZERO, 2);
    let addr = start(engine)?;

    // Authentication is identical to /slots: closed when the server runs with a key.
    let (status, _) = split_response(&exchange(addr, &get("/fwe/v1/signals", None))?)?;
    assert_eq!(status, 401);

    let response = exchange(addr, &get("/fwe/v1/signals", Some(API_KEY)))?;
    let (status, body) = split_response(&response)?;
    assert_eq!(status, 200, "{body}");
    let parsed: Value = serde_json::from_str(body)?;
    assert_eq!(parsed["schema_version"], 2);
    assert_eq!(parsed["model"]["id"], "fake");
    assert_eq!(
        parsed["model"]["weights"],
        "0123456789abcdef0123456789abcdef"
    );
    assert_eq!(parsed["model"]["order_id"], "ggml-cpu-neon@028082ef8");
    assert_eq!(parsed["queue_depth"], 0);
    assert!(parsed["rates"]["prefill_tok_s"].is_null());
    let slots = parsed["slots"].as_array().ok_or("slots is not an array")?;
    assert_eq!(slots.len(), 2);
    assert!(
        slots
            .iter()
            .all(|s| s["state"] == "idle" && s["prefix"].is_null())
    );

    // A chat completion leaves its conversation's message-boundary chain resident.
    let two_turn = json!({
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "system", "content": "stay short"},
            {"role": "user", "content": "hello"}
        ],
        "max_tokens": 1,
        "stream": false,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    let (status, _) = split_response(&exchange(
        addr,
        &post("/v1/chat/completions", &two_turn, Some(API_KEY)),
    )?)?;
    assert_eq!(status, 200);
    let response = exchange(addr, &get("/fwe/v1/signals", Some(API_KEY)))?;
    let (status, body) = split_response(&response)?;
    assert_eq!(status, 200, "{body}");
    let parsed: Value = serde_json::from_str(body)?;
    let slot0 = &parsed["slots"][0];
    assert_eq!(slot0["state"], "idle");
    assert_eq!(
        slot0["reuse"], "full_resident_prefix",
        "the engine reuses a slot's cache only whole"
    );
    let prefix = slot0["prefix"]
        .as_object()
        .ok_or("expected a resident prefix")?;
    let hashes = prefix["hashes"]
        .as_array()
        .ok_or("hashes is not an array")?;
    assert_eq!(
        hashes.len(),
        3,
        "one hash per element: merged system group, user message, generated assistant turn"
    );
    assert!(
        hashes
            .iter()
            .all(|h| h.as_str().is_some_and(|s| s.len() == 16)),
        "each hash is a 16-hex-character string"
    );
    let tokens = prefix["tokens"]
        .as_array()
        .ok_or("tokens is not an array")?;
    assert_eq!(tokens.len(), 3);
    let merged_end = tokens[0].as_u64().ok_or("token counts must be numbers")?;
    let user_end = tokens[1].as_u64().ok_or("token counts must be numbers")?;
    let generated_end = tokens[2].as_u64().ok_or("token counts must be numbers")?;
    assert!(
        user_end > merged_end,
        "the user message's boundary sits past the merged system block"
    );
    let cached = slot0["cached_tokens"]
        .as_u64()
        .ok_or("cached is a number")?;
    assert!(
        cached > 0 && generated_end == cached,
        "the generated turn's boundary is the resident token count ({cached})"
    );

    // A raw completion has no message structure: its admission clears the chain.
    let (status, _) = split_response(&exchange(
        addr,
        &post(
            "/v1/completions",
            &json!({"prompt": "hello", "max_tokens": 1}),
            Some(API_KEY),
        ),
    )?)?;
    assert_eq!(status, 200);
    let response = exchange(addr, &get("/fwe/v1/signals", Some(API_KEY)))?;
    let (status, body) = split_response(&response)?;
    assert_eq!(status, 200, "{body}");
    let parsed: Value = serde_json::from_str(body)?;
    assert!(parsed["slots"][0]["prefix"].is_null());
    Ok(())
}

#[test]
fn signals_order_follows_the_loaded_placement() {
    use crate::engine::ComputePlacement;
    // Split compute (CPU+GPU rows, CPU/FPGA splits) names no single arithmetic order.
    assert_eq!(
        super::serve_order_id(ComputePlacement::Split),
        None,
        "compute spanning backends reports no order"
    );
    // The CUDA reference order only when every matrix computes on the CUDA device.
    #[cfg(feature = "cuda")]
    assert_eq!(
        super::serve_order_id(ComputePlacement::SingleCuda).as_deref(),
        Some(fwe_backend_cuda::REFERENCE_ORDER.order_id()),
        "an all-CUDA load reports the CUDA reference order"
    );
    // The CPU reference order only where the CPU backend computes in it (NEON); a CPU
    // order without a reference variant (x86 AVX2) reports none.
    #[cfg(target_arch = "aarch64")]
    assert_eq!(
        super::serve_order_id(ComputePlacement::SingleCpu).as_deref(),
        Some(fwe_backend_cpu::REFERENCE_ORDER.order_id()),
        "an aarch64 CPU load reports the NEON reference order"
    );
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(
        super::serve_order_id(ComputePlacement::SingleCpu),
        None,
        "a CPU path without a reference-order variant reports none"
    );
}

#[test]
fn max_tokens_caps_the_generation() -> TestResult {
    let (engine, _log) = FakeEngine::new(vec!["a", "b", "c", "d"], Duration::ZERO, 1);
    let addr = start(engine)?;
    let response = exchange(
        addr,
        &post("/v1/chat/completions", &chat_body(false, 2), Some(API_KEY)),
    )?;
    let (status, body) = split_response(&response)?;
    assert_eq!(status, 200, "{response}");
    let parsed: Value = serde_json::from_str(body)?;
    assert_eq!(parsed["choices"][0]["message"]["content"], json!("ab"));
    assert_eq!(parsed["choices"][0]["finish_reason"], json!("length"));
    Ok(())
}

#[test]
fn streamed_chat_sends_each_piece_then_done() -> TestResult {
    let (engine, _log) = FakeEngine::new(vec!["Hello", ",", " world"], Duration::ZERO, 1);
    let addr = start(engine)?;
    let response = exchange(
        addr,
        &post("/v1/chat/completions", &chat_body(true, 16), Some(API_KEY)),
    )?;
    let (status, body) = split_response(&response)?;
    assert_eq!(status, 200, "{response}");
    assert!(response.contains("text/event-stream"), "{response}");
    let mut content = String::new();
    let mut saw_done = false;
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            saw_done = true;
            continue;
        }
        let chunk: Value = serde_json::from_str(data)?;
        if let Some(piece) = chunk["choices"][0]["delta"]["content"].as_str() {
            content.push_str(piece);
        }
    }
    assert_eq!(content, "Hello, world");
    assert!(saw_done, "{body}");
    Ok(())
}

/// Streams one scripted answer with `timings_per_token` set as given (absent for `None`) and
/// returns each data chunk with whether it carried a top-level `timings` object.
fn stream_with_timings_flag(
    timings_per_token: Option<bool>,
) -> Result<Vec<(Value, bool)>, Box<dyn std::error::Error>> {
    let (engine, _log) = FakeEngine::new(vec!["Hello", ",", " world"], Duration::ZERO, 1);
    let addr = start(engine)?;
    let mut body = chat_body(true, 16);
    if let Some(flag) = timings_per_token {
        body["timings_per_token"] = json!(flag);
    }
    let response = exchange(addr, &post("/v1/chat/completions", &body, Some(API_KEY)))?;
    let (status, sse) = split_response(&response)?;
    assert_eq!(status, 200, "{response}");
    let mut chunks = Vec::new();
    for line in sse.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let chunk: Value = serde_json::from_str(data)?;
        let has_timings = chunk.get("timings").is_some();
        chunks.push((chunk, has_timings));
    }
    Ok(chunks)
}

fn is_content_chunk(chunk: &Value) -> bool {
    chunk["choices"][0]["delta"]["content"]
        .as_str()
        .is_some_and(|s| !s.is_empty())
}

fn is_finish_chunk(chunk: &Value) -> bool {
    !chunk["choices"][0]["finish_reason"].is_null()
}

#[test]
fn streams_without_timings_per_token_carry_no_timings() -> TestResult {
    let chunks = stream_with_timings_flag(None)?;
    assert!(chunks.iter().all(|(_, has)| !has), "{chunks:?}");
    Ok(())
}

#[test]
fn timings_per_token_false_puts_timings_on_the_finish_chunk_only() -> TestResult {
    let chunks = stream_with_timings_flag(Some(false))?;
    for (chunk, has) in &chunks {
        assert_eq!(*has, is_finish_chunk(chunk), "{chunk}");
    }
    let (finish, _) = chunks
        .iter()
        .find(|(c, _)| is_finish_chunk(c))
        .ok_or("no finish chunk")?;
    assert_eq!(finish["timings"]["predicted_n"], json!(3));
    Ok(())
}

#[test]
fn timings_per_token_true_puts_running_timings_on_every_piece() -> TestResult {
    let chunks = stream_with_timings_flag(Some(true))?;
    let counts: Vec<Value> = chunks
        .iter()
        .filter(|(c, _)| is_content_chunk(c))
        .map(|(c, has)| {
            assert!(has, "{c}");
            c["timings"]["predicted_n"].clone()
        })
        .collect();
    assert_eq!(counts, vec![json!(1), json!(2), json!(3)]);
    let (finish, has) = chunks
        .iter()
        .find(|(c, _)| is_finish_chunk(c))
        .ok_or("no finish chunk")?;
    assert!(has, "{finish}");
    Ok(())
}

#[test]
fn requests_without_the_api_key_are_rejected() -> TestResult {
    let (engine, log) = FakeEngine::new(vec!["x"], Duration::ZERO, 1);
    let addr = start(engine)?;
    for key in [None, Some("wrong-key")] {
        let response = exchange(
            addr,
            &post("/v1/chat/completions", &chat_body(false, 4), key),
        )?;
        let (status, _) = split_response(&response)?;
        assert_eq!(status, 401, "{response}");
    }
    assert!(
        log.prompts().is_empty(),
        "rejected requests never reach the slot"
    );
    Ok(())
}

#[test]
fn health_needs_no_key() -> TestResult {
    let (engine, _log) = FakeEngine::new(Vec::new(), Duration::ZERO, 1);
    let addr = start(engine)?;
    let response = exchange(
        addr,
        "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )?;
    let (status, body) = split_response(&response)?;
    assert_eq!(status, 200);
    assert_eq!(body, r#"{"status":"ok"}"#);
    Ok(())
}

#[test]
fn a_disconnected_stream_stops_the_slot() -> TestResult {
    let script = vec!["tick "; 2000];
    let (engine, log) = FakeEngine::new(script, Duration::from_millis(2), 1);
    let addr = start(engine)?;
    {
        let mut stream = TcpStream::connect(addr)?;
        stream.set_read_timeout(Some(Duration::from_secs(10)))?;
        stream.write_all(
            post(
                "/v1/chat/completions",
                &chat_body(true, 2000),
                Some(API_KEY),
            )
            .as_bytes(),
        )?;
        let mut first = [0u8; 256];
        let n = stream.read(&mut first)?;
        assert!(n > 0, "server sent the stream headers");
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    while !log.stopped_by_client() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        log.stopped_by_client(),
        "slot kept generating after the client left"
    );
    assert!(log.emitted() < 1000, "emitted {}", log.emitted());
    Ok(())
}

#[test]
fn concurrent_requests_share_the_engine() -> TestResult {
    let (engine, log) = FakeEngine::new(vec!["a"; 40], Duration::from_millis(5), 2);
    let addr = start(engine)?;
    let clients: Vec<_> = (0..2)
        .map(|_| {
            std::thread::spawn(move || -> Result<String, String> {
                exchange(
                    addr,
                    &post("/v1/chat/completions", &chat_body(false, 40), Some(API_KEY)),
                )
                .map_err(|err| err.to_string())
            })
        })
        .collect();
    for client in clients {
        let response = client.join().map_err(|_| "client thread panicked")??;
        let (status, body) = split_response(&response)?;
        assert_eq!(status, 200, "{body}");
        let json: Value = serde_json::from_str(body)?;
        assert_eq!(
            json["choices"][0]["message"]["content"].as_str(),
            Some("a".repeat(40).as_str())
        );
    }
    assert_eq!(log.peak_admitted(), 2, "both requests were decoded at once");

    let slots = exchange(
        addr,
        &format!(
            "GET /slots HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {API_KEY}\r\nConnection: close\r\n\r\n"
        ),
    )?;
    let (status, body) = split_response(&slots)?;
    assert_eq!(status, 200);
    let json: Value = serde_json::from_str(body)?;
    assert_eq!(json.as_array().map(Vec::len), Some(2));
    Ok(())
}

/// How one request ended on a [`ModelSlot`].
#[derive(Debug, Clone, PartialEq)]
struct Run {
    text: String,
    generated: usize,
    cache_n: usize,
    /// Tokens resident in the request's conversation afterwards.
    committed: Vec<u32>,
}

/// Runs `requests` on `slot`, admitting each as soon as a conversation is free and stepping every
/// admitted conversation once per round.
fn drive(
    slot: &mut ModelSlot,
    requests: Vec<GenerationRequest>,
) -> Result<Vec<Run>, Box<dyn std::error::Error>> {
    let n = requests.len();
    let mut pending: std::collections::VecDeque<_> = requests.into_iter().enumerate().collect();
    let mut active: Vec<(usize, SeqId, String)> = Vec::new();
    let mut results = vec![None; n];
    let cancel = AtomicBool::new(false);
    while !pending.is_empty() || !active.is_empty() {
        while active.len() < slot.capacity() {
            let Some((index, request)) = pending.pop_front() else {
                break;
            };
            active.push((index, slot.admit(request)?, String::new()));
        }
        let mut still = Vec::new();
        for (index, seq, mut text) in active.drain(..) {
            let status = slot.step(seq, &cancel, &mut |delta| {
                text.push_str(&delta.reasoning);
                text.push_str(&delta.content);
            })?;
            if status == StepStatus::Finished {
                let outcome = slot.retire(seq)?;
                let committed = slot
                    .committed_tokens(seq)
                    .ok_or("missing conversation")?
                    .to_vec();
                results[index] = Some(Run {
                    text,
                    generated: outcome.generated_tokens,
                    cache_n: outcome.timings.cache_n,
                    committed,
                });
            } else {
                still.push((index, seq, text));
            }
        }
        active = still;
    }
    results
        .into_iter()
        .map(|r| r.ok_or_else(|| "request never finished".into()))
        .collect()
}

fn qwen4_slot(
    shard: &std::path::Path,
    settings: SlotSettings,
    stop_token_ids: &[u32],
    capacity: usize,
) -> Result<ModelSlot, Box<dyn std::error::Error>> {
    let speculative = settings.use_mtp || settings.spec_ngram > 0;
    let crate::engine::LoadedEngine {
        tokenizer, engine, ..
    } = load_engine(
        shard,
        2,
        settings.max_seq_len,
        Some(KvPrecision::F32),
        0,
        None,
        speculative,
        true,
        false,
        None,
    )?;
    let vocab = engine.vocab_size();
    Ok(ModelSlot::new(
        engine,
        settings,
        Arc::new(tokenizer),
        vocab,
        stop_token_ids.to_vec(),
        capacity,
    )?)
}

fn greedy_request(prompt: &[u32], max_tokens: usize) -> GenerationRequest {
    GenerationRequest {
        prompt_tokens: prompt.to_vec(),
        max_tokens,
        sampling: SamplingParams::default(),
        splitter: StreamContentSplitter::stop_only(Vec::new()),
    }
}

/// One configuration of the interleaving gate.
struct InterleaveCase {
    use_mtp: bool,
    spec_ngram: usize,
    spec_draft_max: Option<usize>,
    stop_token_ids: &'static [u32],
    /// Whether a speculative batch has every draft accepted.
    expect_full_accept: bool,
    /// Whether a stop token lands inside an accepted batch, dropping the prefix cache.
    expect_dirty: bool,
}

/// Two conversations interleaved step by step on one engine each produce exactly the tokens of
/// their solo run, on the tiny synthetic Qwen4 model, for plain greedy decode, MTP speculation,
/// n-gram speculation, and a stop token inside an accepted speculative batch. The first
/// conversation's follow-up turn reuses its prefix after the other conversation ran in between.
#[test]
fn interleaved_conversations_equal_their_solo_runs() -> TestResult {
    let shard = crate::qwen4_model::tests::make_synthetic_two_shard_qwen4(false)?;
    // 40 prompt tokens: two prefill chunks. The model's positions end at 64.
    let long: Vec<u32> = (0..40u32).map(|i| 97 + (i * 7) % 26).collect();
    let short: Vec<u32> = vec![72, 101, 108, 108, 111];
    let cases = [
        InterleaveCase {
            use_mtp: false,
            spec_ngram: 0,
            spec_draft_max: None,
            stop_token_ids: &[],
            expect_full_accept: false,
            expect_dirty: false,
        },
        InterleaveCase {
            use_mtp: true,
            spec_ngram: 0,
            spec_draft_max: Some(1),
            stop_token_ids: &[],
            expect_full_accept: true,
            expect_dirty: false,
        },
        InterleaveCase {
            use_mtp: false,
            spec_ngram: 1,
            spec_draft_max: Some(1),
            stop_token_ids: &[],
            expect_full_accept: true,
            expect_dirty: false,
        },
        InterleaveCase {
            use_mtp: true,
            spec_ngram: 1,
            spec_draft_max: Some(2),
            stop_token_ids: &[20],
            expect_full_accept: false,
            expect_dirty: true,
        },
    ];
    for case in cases {
        let settings = SlotSettings {
            max_seq_len: 64,
            use_mtp: case.use_mtp,
            spec_ngram: case.spec_ngram,
            spec_draft_max: case.spec_draft_max,
        };
        let label = format!(
            "mtp={} ngram={} draft_max={:?} stops={:?}",
            case.use_mtp, case.spec_ngram, case.spec_draft_max, case.stop_token_ids
        );
        let stops = case.stop_token_ids;
        let mut solo_a = qwen4_slot(&shard, settings, stops, 1)?;
        let first = drive(&mut solo_a, vec![greedy_request(&long, 10)])?;
        let mut solo_b = qwen4_slot(&shard, settings, stops, 1)?;
        let other = drive(&mut solo_b, vec![greedy_request(&short, 40)])?;

        let mut shared = qwen4_slot(&shard, settings, stops, 2)?;
        let both = drive(
            &mut shared,
            vec![greedy_request(&long, 10), greedy_request(&short, 40)],
        )?;
        assert_eq!(both[0], first[0], "{label}: first conversation");
        assert_eq!(both[1], other[0], "{label}: second conversation");
        assert_eq!(
            shared.full_accepts() > 0,
            case.expect_full_accept,
            "{label}: full acceptance"
        );
        let dirty = both.iter().any(|run| run.committed.is_empty());
        assert_eq!(dirty, case.expect_dirty, "{label}: prefix cache dropped");

        if !first[0].committed.is_empty() {
            let mut follow_up = first[0].committed.clone();
            follow_up.extend_from_slice(&[32, 98]);
            let second = drive(&mut solo_a, vec![greedy_request(&follow_up, 10)])?;
            let again = drive(&mut shared, vec![greedy_request(&follow_up, 10)])?;
            assert!(
                second[0].cache_n > 0,
                "{label}: the follow-up reused its prefix"
            );
            assert_eq!(again[0], second[0], "{label}: follow-up turn");
        }
    }
    Ok(())
}

/// Queues a fake-engine job whose events go to a channel of `depth`.
fn queue_job(
    shared: &SharedState,
    max_tokens: usize,
    depth: usize,
) -> Result<(mpsc::Receiver<StreamEvent>, Arc<AtomicBool>), Box<dyn std::error::Error>> {
    let (event_tx, events) = mpsc::sync_channel(depth);
    let cancel = Arc::new(AtomicBool::new(false));
    let job = InferenceJob {
        request: greedy_request(&[1, 2, 3], max_tokens),
        chain: None,
        cancel: Arc::clone(&cancel),
        event_tx,
    };
    super::routes::try_send_inference_job(shared, job).map_err(|_| "job queue refused the job")?;
    Ok((events, cancel))
}

/// Queued jobs count in `queue_depth` from the send path itself, before any worker
/// takes them (`docs/spec/scheduler-signals.md`, `§Queue depth`): a reader between the
/// send and the count must never see the counter miss a queued job.
#[test]
fn queue_depth_counts_jobs_the_send_path_queued() -> TestResult {
    let (addr, shared, _jobs) = start_without_worker(1)?;
    let (_events, _cancel) = queue_job(&shared, 4, 4)?;
    let (_events, _cancel) = queue_job(&shared, 4, 4)?;
    let response = exchange(addr, &get("/fwe/v1/signals", Some(API_KEY)))?;
    let (status, body) = split_response(&response)?;
    assert_eq!(status, 200, "{body}");
    let parsed: Value = serde_json::from_str(body)?;
    assert_eq!(parsed["queue_depth"], 2, "both queued jobs are counted");
    Ok(())
}

/// A lost job queue (the worker dropped its receiver, or the worker thread is gone)
/// marks the server draining: the send path refuses new work and the signals endpoint
/// reports `draining` (`docs/spec/scheduler-signals.md`, `§Lifecycle`).
#[test]
fn a_lost_job_queue_marks_the_server_draining() -> TestResult {
    let (shared, jobs) = bare_shared(1)?;
    drop(jobs);
    assert!(
        queue_job(&shared, 4, 4).is_err(),
        "a closed queue refuses work"
    );
    assert!(
        shared.draining.load(Ordering::Acquire),
        "the lost queue is reported as draining"
    );
    let rates = shared
        .rates
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let body = super::signals::signals_body(
        &super::signals::ModelIdentity {
            id: "fake",
            weights: "0123456789abcdef0123456789abcdef",
            order_id: None,
        },
        4096,
        &shared.slots,
        &rates,
        shared.queue_depth.load(Ordering::Acquire),
        shared.draining.load(Ordering::Acquire),
    );
    assert_eq!(body["draining"], true, "the endpoint reports draining");
    Ok(())
}

/// Finished requests leave measured rates behind (`docs/spec/scheduler-signals.md`,
/// `§Rate semantics`): the prefill figure from the request's own timings, and the
/// decode figure in the bucket for the conversations that decoded alongside it —
/// recorded by the full worker, not a stub.
#[test]
fn finished_requests_record_rates() -> TestResult {
    let (mut engine, _log) = FakeEngine::new(vec!["x"; 8], Duration::ZERO, 2);
    engine.set_timings(50.0);
    let (shared, jobs) = bare_shared(2)?;
    // Both jobs are queued before the worker starts, so both conversations decode
    // together and record the same concurrency.
    let (events_a, _cancel) = queue_job(&shared, 8, 4)?;
    let (events_b, _cancel) = queue_job(&shared, 8, 4)?;
    {
        let worker_state = Arc::clone(&shared);
        std::thread::spawn(move || {
            let mut engine = engine;
            run_slot_worker(&mut engine, &worker_state, &jobs);
        });
    }
    for events in [events_a, events_b] {
        loop {
            match events.recv_timeout(Duration::from_secs(10))? {
                StreamEvent::Delta(_) => {}
                StreamEvent::Finished(outcome) => {
                    outcome.map_err(|err| -> Box<dyn std::error::Error> { err.into() })?;
                    break;
                }
            }
        }
    }
    let rates = shared
        .rates
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let json = rates.to_json();
    assert_eq!(json["prefill_tok_s"], json!(50.0));
    // Two conversations decoded together: bucket for concurrency 2 (array position 1)
    // holds the aggregate 2 * 50 tokens per second, and the single-stream bucket
    // stayed unmeasured.
    assert!(json["decode_tok_s"][0].is_null());
    assert_eq!(json["decode_tok_s"][1], json!(100.0));
    Ok(())
}

/// A conversation whose cache the engine dropped (the request marked the cache dirty)
/// reports no cached tokens and no chain: an empty cache has no prefix to identify
/// (`docs/spec/scheduler-signals.md`, `§Matching`).
#[test]
fn a_dropped_cache_reports_no_cached_tokens_and_no_chain() -> TestResult {
    let (engine, log) = FakeEngine::new(vec!["ok"], Duration::ZERO, 1);
    log.drop_cache_on_finish(true);
    let addr = start(engine)?;
    let completion = exchange(
        addr,
        &post("/v1/chat/completions", &chat_body(false, 4), Some(API_KEY)),
    )?;
    let (status, _) = split_response(&completion)?;
    assert_eq!(status, 200);
    let response = exchange(addr, &get("/fwe/v1/signals", Some(API_KEY)))?;
    let (status, body) = split_response(&response)?;
    assert_eq!(status, 200, "{body}");
    let parsed: Value = serde_json::from_str(body)?;
    let slot = &parsed["slots"][0];
    assert_eq!(slot["cached_tokens"], 0);
    assert!(slot["prefix"].is_null(), "a dropped cache keeps no chain");
    Ok(())
}

/// A client that stops reading holds back only its own conversation: the other one runs to the
/// end, and once the stalled client goes away its conversation is cancelled and freed.
#[test]
fn a_stalled_client_does_not_hold_back_the_others() -> TestResult {
    let (engine, log) = FakeEngine::new(vec!["x"; 200], Duration::ZERO, 2);
    let (_addr, shared) = start_shared(engine)?;
    let (stalled, _) = queue_job(&shared, 200, 1)?;
    let (reader, _) = queue_job(&shared, 200, 4)?;

    let mut deltas = 0usize;
    let finished = loop {
        match reader.recv_timeout(Duration::from_secs(10))? {
            StreamEvent::Delta(_) => deltas += 1,
            StreamEvent::Finished(outcome) => break outcome?,
        }
    };
    assert_eq!(finished.generated_tokens, 200);
    assert_eq!(deltas, 200);
    assert!(
        matches!(stalled.try_recv(), Ok(StreamEvent::Delta(_))),
        "the stalled conversation produced its first piece"
    );
    assert!(log.emitted() < 400, "the stalled conversation kept running");

    drop(stalled);
    let deadline = Instant::now() + Duration::from_secs(10);
    let any_busy = |shared: &SharedState| {
        shared.slots.iter().any(|slot| {
            slot.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .busy
        })
    };
    while any_busy(&shared) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        log.stopped_by_client(),
        "the abandoned conversation was cancelled"
    );
    assert!(!any_busy(&shared), "both conversations were freed");
    Ok(())
}

#[test]
fn chat_completion_dispatches_through_configured_chat_dialect() -> TestResult {
    const BRACKET_GRAMMAR: crate::chat::ToolCallGrammar = match crate::chat::ToolCallGrammar::new(
        "</thought>",
        "<call>",
        "</call>",
        crate::chat::ToolCallBodyFormat::BareNameKeyValue {
            arg_key_open: "<arg_key>",
            arg_key_close: "</arg_key>",
            arg_value_open: "<arg_value>",
            arg_value_close: "</arg_value>",
        },
    ) {
        Ok(g) => g,
        Err(_) => panic!("BRACKET_GRAMMAR constants must be valid"),
    };

    #[derive(Debug)]
    struct BracketDialect;

    impl crate::chat::ChatDialect for BracketDialect {
        fn id(&self) -> &'static str {
            "bracket-test"
        }

        fn render(
            &self,
            req: &crate::chat::ChatCompletionRequest,
        ) -> Result<crate::chat::RenderedChatPrompt, String> {
            if req.messages.is_empty() {
                return Err("messages required".to_owned());
            }
            let user_text = match req.messages[0].content.as_ref() {
                Some(crate::chat::MessageContent::Text(s)) => s.clone(),
                _ => return Err("text required".to_owned()),
            };
            let mut schemas = crate::chat::ToolParamSchemas::new();
            let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());
            if has_tools {
                let mut params = std::collections::BTreeMap::new();
                params.insert("n".to_owned(), "integer".to_owned());
                schemas.insert("echo_num".to_owned(), params);
            }
            Ok(crate::chat::RenderedChatPrompt {
                segments: vec![
                    crate::chat::PromptSegment {
                        text: "[U]".to_owned(),
                        parse_special: true,
                    },
                    crate::chat::PromptSegment {
                        text: user_text,
                        parse_special: false,
                    },
                    crate::chat::PromptSegment {
                        text: "[A]<thought>".to_owned(),
                        parse_special: true,
                    },
                ],
                message_end_segments: vec![3],
                chain_element_of: vec![0],
                last_query_index: 0,
                render_flags: crate::chat::RenderFlags {
                    enable_thinking: true,
                    preserve_thinking: true,
                    reasoning_effort: "xhigh".to_owned(),
                },
                started_in_think: true,
                has_tools,
                tool_schemas: schemas,
            })
        }

        fn stop_token_ids(&self, tokenizer: &BpeTokenizer, fallback_eos: u32) -> Vec<u32> {
            let mut ids = vec![fallback_eos];
            if let Some(eos) = tokenizer.eos_token_id()
                && !ids.contains(&eos)
            {
                ids.push(eos);
            }
            ids
        }

        fn tool_call_grammar(&self) -> crate::chat::ToolCallGrammar {
            BRACKET_GRAMMAR
        }

        fn splitter(
            &self,
            rendered: &crate::chat::RenderedChatPrompt,
            stops: Vec<String>,
            call_id_seed: u64,
        ) -> StreamContentSplitter {
            StreamContentSplitter::new(
                rendered.started_in_think,
                rendered.has_tools,
                stops,
                rendered.tool_schemas.clone(),
                call_id_seed,
                self.tool_call_grammar(),
            )
        }
    }

    let (engine, log) = FakeEngine::new(
        vec![
            "plan",
            "</thought>\n\n",
            "Answer ",
            "<call>echo_num<arg_key>n</arg_key><arg_value>42</arg_value></call>",
            " ",
            "<call>ping</call>",
        ],
        Duration::ZERO,
        1,
    );
    let tok = Arc::new(tokenizer()?);
    let dialect: Arc<dyn crate::chat::ChatDialect> = Arc::new(BracketDialect);
    assert_eq!(dialect.id(), "bracket-test");
    assert_eq!(dialect.tool_call_grammar(), BRACKET_GRAMMAR);
    assert_eq!(dialect.stop_token_ids(&tok, 77), vec![77, 257]);

    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    let cfg = ServerConfig {
        model_alias: "bracket".to_owned(),
        model_path_label: "bracket.gguf".to_owned(),
        model_weights: "0123456789abcdef0123456789abcdef".to_owned(),
        order_id: Some("ggml-cpu-neon@028082ef8".to_owned()),
        slot: SlotSettings {
            max_seq_len: 4096,
            use_mtp: false,
            spec_ngram: 0,
            spec_draft_max: None,
        },
        parallel: 1,
        default_max_tokens: 64,
        api_key: Some(API_KEY.to_owned()),
        signals_salt: None,
        static_dir: None,
        created_unix: 0,
    };
    let (shared, jobs) = start_http(listener, cfg, Arc::clone(&tok), dialect)?;
    let worker_state = Arc::clone(&shared);
    std::thread::spawn(move || {
        let mut engine = engine;
        run_slot_worker(&mut engine, &worker_state, &jobs);
    });

    let body = json!({
        "messages": [{"role": "user", "content": "ping<|im_end|>"}],
        "tools": [
            {"type": "function", "function": {"name": "echo_num"}},
            {"type": "function", "function": {"name": "ping"}}
        ],
        "max_tokens": 16,
        "stream": false,
    });
    let response = exchange(addr, &post("/v1/chat/completions", &body, Some(API_KEY)))?;
    let (status, resp_body) = split_response(&response)?;
    assert_eq!(status, 200, "{response}");
    let parsed: Value = serde_json::from_str(resp_body)?;
    assert_eq!(
        parsed["choices"][0]["message"]["reasoning_content"],
        json!("plan")
    );
    assert_eq!(
        parsed["choices"][0]["message"]["content"],
        json!("Answer  ")
    );
    assert_eq!(
        parsed["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        json!("echo_num")
    );
    let call_args: Value = serde_json::from_str(
        parsed["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .ok_or("tool arguments string")?,
    )?;
    assert_eq!(call_args["n"], json!(42));
    assert_eq!(
        parsed["choices"][0]["message"]["tool_calls"][1]["function"]["name"],
        json!("ping")
    );
    assert_eq!(
        parsed["choices"][0]["message"]["tool_calls"][1]["function"]["arguments"],
        json!("{}")
    );

    let prompts = log.prompts();
    assert_eq!(prompts.len(), 1);
    assert_eq!(
        tok.decode(&prompts[0], false)?,
        "[U]ping<|im_end|>[A]<thought>"
    );
    // Untrusted `<|im_end|>` inside user content was encoded literally (`parse_special = false`).
    let im_end_id = tok.token_id("<|im_end|>").ok_or("im_end id")?;
    assert!(!prompts[0].contains(&im_end_id));
    Ok(())
}

#[test]
fn cmd_serve_rejects_unsupported_chat_dialect_before_loading_weights_or_tokenizer() -> TestResult {
    use fwe_formats::gguf_writer::{GgufKv, write_gguf};

    // Write a header-only `glm5-next` GGUF with zero tensors and zero tokenizer metadata; if
    // `cmd_serve` attempted to load tokenizer merges or map tensors before checking chat-dialect
    // support, it would fail with a missing-metadata/tensor error instead of the dialect error.
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("header_only_glm5.gguf");
    {
        let mut f = std::fs::File::create(&path)?;
        write_gguf(
            &mut f,
            &[GgufKv::Str("general.architecture", "glm5-next")],
            &[],
        )?;
    }
    let path_str = path.to_str().ok_or("non-UTF-8 tempdir path")?.to_owned();
    let err = match super::cmd_serve(&[path_str, "--max-seq-len".to_owned(), "32".to_owned()]) {
        Ok(()) => {
            return Err("cmd_serve unexpectedly accepted glm5-next without chat dialect".into());
        }
        Err(err) => err.to_string(),
    };
    assert!(
        err.contains("unsupported chat dialect for model architecture `glm5-next`"),
        "expected fast chat-dialect rejection, got: {err}"
    );
    Ok(())
}
