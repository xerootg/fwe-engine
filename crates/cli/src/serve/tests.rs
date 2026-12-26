//! Loopback HTTP tests: the real acceptor, router and slot worker driven by a [`FakeEngine`];
//! and the model-backed engine interleaving conversations on a tiny synthetic Qwen4 model.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use fwe_core::attention::KvPrecision;
use fwe_formats::tokenizer::BpeTokenizer;
use fwe_runtime::sampling::SamplingParams;
use serde_json::{Value, json};

use super::fake::FakeEngine;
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

/// The GPT-2 byte-to-unicode table (`bytes_to_unicode`): printable bytes map to themselves,
/// the rest to code points from U+0100 up, in byte order.
fn gpt2_byte_chars() -> [char; 256] {
    let mut next = 256u32;
    let mut chars = [0u32; 256];
    for (byte, slot) in chars.iter_mut().enumerate() {
        let b = byte as u32;
        *slot = if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
            b
        } else {
            let mapped = next;
            next += 1;
            mapped
        };
    }
    chars.map(|c| char::from_u32(c).unwrap_or('\0'))
}

/// A byte-level tokenizer like [`tokenizer`], plus a BOS token (id 256) so the `add_special`
/// behaviour has something to prepend. The two control tokens sit at ids 256 and 257.
fn bos_tokenizer() -> Result<BpeTokenizer, Box<dyn std::error::Error>> {
    let mut vocab: Vec<String> = gpt2_byte_chars().iter().map(char::to_string).collect();
    let mut kinds = vec![0i32; 256];
    for name in ["<|s|>", "<|e|>"] {
        vocab.push(name.to_owned());
        kinds.push(2); // control
    }
    Ok(BpeTokenizer::from_parts(
        vocab,
        &[],
        Some(&kinds),
        Some(256),
        Some(257),
        None,
    )?)
}

/// Starts a server on an ephemeral loopback port with `engine` on its own worker thread.
///
/// The acceptor and worker threads live until the test binary exits: the shared state keeps the
/// job sender alive, and a test server needs no shutdown path.
fn start(engine: FakeEngine) -> Result<SocketAddr, Box<dyn std::error::Error>> {
    Ok(start_shared(engine)?.0)
}

/// [`start`], also returning the shared state so a test can queue jobs directly.
fn start_shared(
    engine: FakeEngine,
) -> Result<(SocketAddr, Arc<SharedState>), Box<dyn std::error::Error>> {
    start_shared_metrics(engine, false)
}

/// [`start_shared`], with the `--metrics` flag state under test.
fn start_shared_metrics(
    engine: FakeEngine,
    endpoint_metrics: bool,
) -> Result<(SocketAddr, Arc<SharedState>), Box<dyn std::error::Error>> {
    start_shared_tokenizer(engine, tokenizer()?, endpoint_metrics)
}

/// [`start_shared_metrics`], with a caller-supplied tokenizer (e.g. one that has a BOS token).
fn start_shared_tokenizer(
    engine: FakeEngine,
    tokenizer: BpeTokenizer,
    endpoint_metrics: bool,
) -> Result<(SocketAddr, Arc<SharedState>), Box<dyn std::error::Error>> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    let cfg = ServerConfig {
        model_alias: "fake".to_owned(),
        model_path_label: "fake.gguf".to_owned(),
        slot: SlotSettings {
            max_seq_len: 4096,
            use_mtp: false,
            spec_ngram: 0,
            spec_draft_max: None,
        },
        parallel: engine.capacity(),
        default_max_tokens: 64,
        api_key: Some(API_KEY.to_owned()),
        static_dir: None,
        created_unix: 0,
        endpoint_metrics,
    };
    let (shared, jobs) = start_http(
        listener,
        cfg,
        Arc::new(tokenizer),
        Arc::new(crate::chat::ChatMl),
    )?;
    let worker_state = Arc::clone(&shared);
    std::thread::spawn(move || {
        let mut engine = engine;
        run_slot_worker(&mut engine, &worker_state, &jobs);
    });
    Ok((addr, shared))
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

/// Renders `metrics` and parses one `llamacpp:<name>` counter sample out of it.
fn counter_sample(
    metrics: &mut super::MetricsState,
    name: &str,
) -> Result<u64, Box<dyn std::error::Error>> {
    let text = metrics.render_and_reset_bucket(0, 0);
    let prefix = format!("llamacpp:{name} ");
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix(&prefix))
        .ok_or_else(|| format!("{name} missing from:\n{text}"))?;
    Ok(line.parse::<u64>()?)
}

/// Runs one greedy request to completion on `slot` and returns its generated token count.
fn run_one(
    slot: &mut ModelSlot,
    prompt: &[u32],
    max_tokens: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
    let seq = slot.admit(greedy_request(prompt, max_tokens))?;
    let cancel = AtomicBool::new(false);
    loop {
        let status = slot.step(seq, &cancel, &mut |_delta| {})?;
        if status == StepStatus::Finished {
            let outcome = slot.retire(seq)?;
            return Ok(outcome.generated_tokens);
        }
    }
}

#[test]
fn slot_metrics_account_forwards_prompt_flush_and_prediction() -> TestResult {
    let shard = crate::qwen4_model::tests::make_synthetic_two_shard_qwen4(false)?;
    let settings = SlotSettings {
        max_seq_len: 64,
        use_mtp: false,
        spec_ngram: 0,
        spec_draft_max: None,
    };
    let mut slot = qwen4_slot(&shard, settings, &[], 1)?;
    let prompt: Vec<u32> = (0..6u32).map(|i| 97 + i).collect();
    let generated = run_one(&mut slot, &prompt, 3)?;
    assert!(generated > 0, "the request generated tokens");

    let mut metrics = slot.take_metrics();
    assert!(counter_sample(&mut metrics, "n_decode_total")? > 0);
    let text = metrics.render_and_reset_bucket(0, 0);
    assert!(
        text.contains("llamacpp:n_busy_slots_per_decode 1\n"),
        "one conversation was busy at every forward:\n{text}"
    );
    // Fresh state: every prompt token was either prefilled or reused from the cache.
    assert_eq!(
        counter_sample(&mut metrics, "prompt_tokens_total")?
            + counter_sample(&mut metrics, "prompt_tokens_cached_total")?,
        6
    );
    assert_eq!(
        counter_sample(&mut metrics, "tokens_predicted_total")?,
        generated as u64
    );
    assert_eq!(
        counter_sample(&mut metrics, "n_tokens_max")?,
        6 + generated as u64
    );
    assert_eq!(
        counter_sample(&mut metrics, "spec_decode_num_drafts_total")?,
        0
    );
    assert!(
        !text.contains("_per_pos_total{"),
        "no per-position series without speculative rounds:\n{text}"
    );
    Ok(())
}

#[test]
fn slot_metrics_account_speculative_drafts_per_position() -> TestResult {
    let shard = crate::qwen4_model::tests::make_synthetic_two_shard_qwen4(false)?;
    let settings = SlotSettings {
        max_seq_len: 64,
        use_mtp: true,
        spec_ngram: 0,
        spec_draft_max: Some(1),
    };
    let mut slot = qwen4_slot(&shard, settings, &[], 1)?;
    let prompt: Vec<u32> = (0..6u32).map(|i| 97 + i).collect();
    let generated = run_one(&mut slot, &prompt, 4)?;
    assert!(generated > 0);

    let mut metrics = slot.take_metrics();
    assert!(counter_sample(&mut metrics, "spec_decode_num_drafts_total")? > 0);
    assert!(counter_sample(&mut metrics, "spec_decode_num_draft_tokens_total")? > 0);
    assert!(counter_sample(&mut metrics, "spec_decode_num_accepted_tokens_total")? > 0);
    let text = metrics.render_and_reset_bucket(0, 0);
    let prefix = "spec_decode_num_accepted_tokens_per_pos_total{position=\"0\"} ";
    let value = text
        .lines()
        .find_map(|line| line.strip_prefix(&format!("llamacpp:{prefix}")))
        .ok_or_else(|| format!("per-position series missing:\n{text}"))?;
    assert_ne!(
        value.parse::<u64>()?,
        0,
        "accepted drafts land on their draft position:\n{text}"
    );
    Ok(())
}

#[test]
fn slot_metrics_skip_prediction_accounting_for_zero_generated_tokens() -> TestResult {
    let shard = crate::qwen4_model::tests::make_synthetic_two_shard_qwen4(false)?;
    let settings = SlotSettings {
        max_seq_len: 64,
        use_mtp: false,
        spec_ngram: 0,
        spec_draft_max: None,
    };
    let mut slot = qwen4_slot(&shard, settings, &[], 1)?;
    let prompt: Vec<u32> = (0..6u32).map(|i| 97 + i).collect();
    // The model's own first greedy token, used as a stop token so the request ends before
    // any generated token counts.
    run_one(&mut slot, &prompt, 2)?;
    let first_token = slot
        .committed_tokens(0)
        .ok_or("no conversation after the probe run")?
        .get(prompt.len())
        .copied()
        .ok_or("no generated token after the probe run")?;
    let mut slot = qwen4_slot(&shard, settings, &[first_token], 1)?;
    let generated = run_one(&mut slot, &prompt, 4)?;
    assert_eq!(generated, 0, "a first-token stop generates nothing");

    let mut metrics = slot.take_metrics();
    // The prompt accounting still happened.
    assert_eq!(
        counter_sample(&mut metrics, "prompt_tokens_total")?
            + counter_sample(&mut metrics, "prompt_tokens_cached_total")?,
        6
    );
    // ...but no prediction tokens or prediction time without generated tokens.
    assert_eq!(counter_sample(&mut metrics, "tokens_predicted_total")?, 0);
    let text = metrics.render_and_reset_bucket(0, 0);
    assert!(
        text.contains("llamacpp:tokens_predicted_seconds_total 0\n"),
        "no prediction time without generated tokens:\n{text}"
    );
    Ok(())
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
        cancel: Arc::clone(&cancel),
        event_tx,
    };
    shared
        .job_tx
        .lock()
        .map_err(|_| "job queue poisoned")?
        .try_send(job)
        .map_err(|_| "job queue full")?;
    Ok((events, cancel))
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
    while shared.slot_busy.iter().any(|b| b.load(Ordering::Acquire)) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        log.stopped_by_client(),
        "the abandoned conversation was cancelled"
    );
    assert!(
        !shared.slot_busy.iter().any(|b| b.load(Ordering::Acquire)),
        "both conversations were freed"
    );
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
        slot: SlotSettings {
            max_seq_len: 4096,
            use_mtp: false,
            spec_ngram: 0,
            spec_draft_max: None,
        },
        parallel: 1,
        default_max_tokens: 64,
        api_key: Some(API_KEY.to_owned()),
        static_dir: None,
        created_unix: 0,
        endpoint_metrics: false,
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

fn get(addr: SocketAddr, path: &str) -> Result<String, Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(addr)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    let request = format!(
        "GET {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {API_KEY}\r\n\
         Connection: close\r\n\r\n"
    );
    stream.write_all(request.as_bytes())?;
    let mut response = String::new();
    stream.read_to_string(&mut response)?;
    Ok(response)
}

fn header_value<'a>(response: &'a str, name: &str) -> Option<&'a str> {
    response.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.trim().eq_ignore_ascii_case(name).then(|| value.trim())
    })
}

/// The rendered value of one `llamacpp:<name>` sample in a Prometheus body.
fn metric_value<'a>(body: &'a str, name: &str) -> Option<&'a str> {
    let prefix = format!("llamacpp:{name} ");
    body.lines().find_map(|line| line.strip_prefix(&prefix))
}

/// Scrapes `/metrics` until `check` holds (the worker merges each round's accounting
/// asynchronously), returning the winning body.
fn wait_for_metrics(
    addr: SocketAddr,
    check: impl Fn(&str) -> bool,
) -> Result<String, Box<dyn std::error::Error>> {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let response = get(addr, "/metrics")?;
        let (_, body) = split_response(&response)?;
        if check(body) {
            return Ok(body.to_owned());
        }
        if Instant::now() >= deadline {
            return Err(format!("metrics never satisfied the check: {body}").into());
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The 15 series the fork's `/metrics` renders, in its order.
const METRIC_NAMES: &[&str] = &[
    "prompt_tokens_total",
    "prompt_tokens_cached_total",
    "prompt_seconds_total",
    "tokens_predicted_total",
    "tokens_predicted_seconds_total",
    "n_decode_total",
    "n_tokens_max",
    "spec_decode_num_draft_tokens_total",
    "spec_decode_num_accepted_tokens_total",
    "spec_decode_num_drafts_total",
    "prompt_tokens_seconds",
    "predicted_tokens_seconds",
    "requests_processing",
    "requests_deferred",
    "n_busy_slots_per_decode",
];

#[test]
fn metrics_without_the_flag_answers_the_forks_501() -> TestResult {
    let (engine, _log) = FakeEngine::new(vec![], Duration::ZERO, 1);
    let addr = start(engine)?;
    let response = get(addr, "/metrics")?;
    let (status, body) = split_response(&response)?;
    assert_eq!(status, 501, "{response}");
    let parsed: Value = serde_json::from_str(body)?;
    assert_eq!(
        parsed["error"]["message"],
        json!("This server does not support metrics endpoint. Start it with `--metrics`")
    );
    assert_eq!(parsed["error"]["type"], json!("not_supported_error"));
    Ok(())
}

#[test]
fn metrics_with_the_flag_renders_the_forks_prometheus_shape() -> TestResult {
    let (engine, _log) = FakeEngine::new(vec![], Duration::ZERO, 1);
    let (addr, _shared) = start_shared_metrics(engine, true)?;
    let response = get(addr, "/metrics")?;
    assert!(response.starts_with("HTTP/1.1 200 "), "{response}");
    assert_eq!(
        header_value(&response, "content-type"),
        Some("text/plain; version=0.0.4")
    );
    let start = header_value(&response, "process-start-time-unix")
        .ok_or("missing Process-Start-Time-Unix header")?;
    assert!(
        !start.is_empty() && start.chars().all(|c| c.is_ascii_digit()),
        "Process-Start-Time-Unix must be an integer, got: {start}"
    );
    let (_, body) = split_response(&response)?;
    for name in METRIC_NAMES {
        assert!(
            body.contains(&format!("# TYPE llamacpp:{name} ")),
            "{name} missing from:\n{body}"
        );
    }
    assert!(
        !body.contains("_per_pos_total{"),
        "no per-position series before a speculative round:\n{body}"
    );
    Ok(())
}

#[test]
fn metrics_counters_move_after_a_chat_completion() -> TestResult {
    let (engine, _log) = FakeEngine::new(vec!["a", "b", "c"], Duration::ZERO, 1);
    let (addr, _shared) = start_shared_metrics(engine, true)?;
    let response = exchange(
        addr,
        &post("/v1/chat/completions", &chat_body(false, 16), Some(API_KEY)),
    )?;
    let status_line = response
        .lines()
        .next()
        .ok_or("chat completion returned no status line")?;
    assert_eq!(status_line, "HTTP/1.1 200 OK", "{response}");

    let body = wait_for_metrics(addr, |body| {
        metric_value(body, "n_decode_total").is_some_and(|v| v != "0")
    })?;
    assert_eq!(metric_value(&body, "n_busy_slots_per_decode"), Some("1"));
    let decode = metric_value(&body, "n_decode_total").ok_or("n_decode_total vanished")?;

    // The cumulative counter survives the scrape; only the rate buckets reset.
    let second = get(addr, "/metrics")?;
    let (_, second_body) = split_response(&second)?;
    assert_eq!(metric_value(second_body, "n_decode_total"), Some(decode));
    Ok(())
}

#[test]
fn tokenize_defaults_match_the_fork() -> TestResult {
    let (engine, _log) = FakeEngine::new(vec![], Duration::ZERO, 1);
    let addr = start(engine)?;
    let response = exchange(
        addr,
        &post("/tokenize", &json!({"content": "hi"}), Some(API_KEY)),
    )?;
    let (status, body) = split_response(&response)?;
    assert_eq!(status, 200, "{response}");
    let parsed: Value = serde_json::from_str(body)?;
    assert_eq!(parsed["tokens"], json!([104, 105]));
    Ok(())
}

#[test]
fn tokenize_parses_special_tokens_by_default_and_skips_on_request() -> TestResult {
    let (engine, _log) = FakeEngine::new(vec![], Duration::ZERO, 1);
    let addr = start(engine)?;
    let default = exchange(
        addr,
        &post(
            "/tokenize",
            &json!({"content": "<|im_start|>"}),
            Some(API_KEY),
        ),
    )?;
    let (_, body) = split_response(&default)?;
    let parsed: Value = serde_json::from_str(body)?;
    assert_eq!(parsed["tokens"], json!([256]));

    let raw = exchange(
        addr,
        &post(
            "/tokenize",
            &json!({"content": "<|im_start|>", "parse_special": false}),
            Some(API_KEY),
        ),
    )?;
    let (_, body) = split_response(&raw)?;
    let parsed: Value = serde_json::from_str(body)?;
    assert_eq!(
        parsed["tokens"],
        json!([60, 124, 105, 109, 95, 115, 116, 97, 114, 116, 124, 62])
    );
    Ok(())
}

#[test]
fn tokenize_add_special_prepends_the_bos_token() -> TestResult {
    let (engine, _log) = FakeEngine::new(vec![], Duration::ZERO, 1);
    let addr = start_shared_tokenizer(engine, bos_tokenizer()?, false)?.0;
    let plain = exchange(
        addr,
        &post("/tokenize", &json!({"content": "hi"}), Some(API_KEY)),
    )?;
    let (_, body) = split_response(&plain)?;
    let parsed: Value = serde_json::from_str(body)?;
    assert_eq!(parsed["tokens"], json!([104, 105]));

    let with_bos = exchange(
        addr,
        &post(
            "/tokenize",
            &json!({"content": "hi", "add_special": true}),
            Some(API_KEY),
        ),
    )?;
    let (_, body) = split_response(&with_bos)?;
    let parsed: Value = serde_json::from_str(body)?;
    assert_eq!(parsed["tokens"], json!([256, 104, 105]));
    Ok(())
}

#[test]
fn tokenize_mixed_array_gives_add_special_to_the_first_element_only() -> TestResult {
    let (engine, _log) = FakeEngine::new(vec![], Duration::ZERO, 1);
    let addr = start_shared_tokenizer(engine, bos_tokenizer()?, false)?.0;

    let strings = exchange(
        addr,
        &post(
            "/tokenize",
            &json!({"content": ["a", "b"], "add_special": true}),
            Some(API_KEY),
        ),
    )?;
    let (_, body) = split_response(&strings)?;
    let parsed: Value = serde_json::from_str(body)?;
    assert_eq!(parsed["tokens"], json!([256, 97, 98]));

    // An integer first element consumes `add_special` too, so the later string gets no BOS.
    let int_first = exchange(
        addr,
        &post(
            "/tokenize",
            &json!({"content": [7, "a"], "add_special": true}),
            Some(API_KEY),
        ),
    )?;
    let (_, body) = split_response(&int_first)?;
    let parsed: Value = serde_json::from_str(body)?;
    assert_eq!(parsed["tokens"], json!([7, 97]));

    let rejected = exchange(
        addr,
        &post("/tokenize", &json!({"content": [1.5]}), Some(API_KEY)),
    )?;
    let (status, body) = split_response(&rejected)?;
    assert_eq!(status, 400, "{rejected}");
    let parsed: Value = serde_json::from_str(body)?;
    assert_eq!(parsed["error"]["type"], json!("invalid_request_error"));
    Ok(())
}

#[test]
fn tokenize_with_pieces_renders_strings_and_byte_arrays() -> TestResult {
    let (engine, _log) = FakeEngine::new(vec![], Duration::ZERO, 1);
    let addr = start(engine)?;
    let response = exchange(
        addr,
        &post(
            "/tokenize",
            &json!({"content": "<|im_start|>é", "with_pieces": true}),
            Some(API_KEY),
        ),
    )?;
    let (status, body) = split_response(&response)?;
    assert_eq!(status, 200, "{response}");
    let parsed: Value = serde_json::from_str(body)?;
    assert_eq!(
        parsed["tokens"],
        json!([
            {"id": 256, "piece": "<|im_start|>"},
            {"id": 195, "piece": [195]},
            {"id": 169, "piece": [169]},
        ])
    );
    Ok(())
}

#[test]
fn detokenize_joins_pieces_skips_unknown_ids_and_defaults_to_empty() -> TestResult {
    let (engine, _log) = FakeEngine::new(vec![], Duration::ZERO, 1);
    let addr = start(engine)?;

    let response = exchange(
        addr,
        &post(
            "/detokenize",
            &json!({"tokens": [104, 105, 999_999]}),
            Some(API_KEY),
        ),
    )?;
    let (status, body) = split_response(&response)?;
    assert_eq!(status, 200, "{response}");
    let parsed: Value = serde_json::from_str(body)?;
    assert_eq!(parsed["content"], json!("hi"));

    // Specials render as text.
    let special = exchange(
        addr,
        &post("/detokenize", &json!({"tokens": [256]}), Some(API_KEY)),
    )?;
    let (_, body) = split_response(&special)?;
    let parsed: Value = serde_json::from_str(body)?;
    assert_eq!(parsed["content"], json!("<|im_start|>"));

    let empty = exchange(addr, &post("/detokenize", &json!({}), Some(API_KEY)))?;
    let (_, body) = split_response(&empty)?;
    let parsed: Value = serde_json::from_str(body)?;
    assert_eq!(parsed["content"], json!(""));
    Ok(())
}

#[test]
fn apply_template_returns_the_rendered_prompt() -> TestResult {
    let (engine, _log) = FakeEngine::new(vec![], Duration::ZERO, 1);
    let addr = start(engine)?;
    let response = exchange(
        addr,
        &post("/apply-template", &chat_body(false, 16), Some(API_KEY)),
    )?;
    let (status, body) = split_response(&response)?;
    assert_eq!(status, 200, "{response}");
    let parsed: Value = serde_json::from_str(body)?;
    assert_eq!(
        parsed["prompt"],
        json!("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    );
    Ok(())
}
