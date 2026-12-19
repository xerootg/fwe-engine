//! Loopback HTTP tests: the real acceptor, router and slot worker driven by a [`FakeEngine`].

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use fwe_formats::tokenizer::BpeTokenizer;
use serde_json::{Value, json};

use super::fake::FakeEngine;
use super::slot::SlotSettings;
use super::{ServerConfig, run_slot_worker, start_http};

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
        default_max_tokens: 64,
        api_key: Some(API_KEY.to_owned()),
        static_dir: None,
        created_unix: 0,
    };
    let (shared, jobs) = start_http(listener, cfg, Arc::new(tokenizer()?))?;
    std::thread::spawn(move || {
        let mut engine = engine;
        run_slot_worker(&mut engine, &shared, &jobs);
    });
    Ok(addr)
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
    let (engine, log) = FakeEngine::new(vec!["Hello", ",", " world"], Duration::ZERO);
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
    let (engine, _log) = FakeEngine::new(vec!["a", "b", "c", "d"], Duration::ZERO);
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
    let (engine, _log) = FakeEngine::new(vec!["Hello", ",", " world"], Duration::ZERO);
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

#[test]
fn requests_without_the_api_key_are_rejected() -> TestResult {
    let (engine, log) = FakeEngine::new(vec!["x"], Duration::ZERO);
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
    let (engine, _log) = FakeEngine::new(Vec::new(), Duration::ZERO);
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
    let (engine, log) = FakeEngine::new(script, Duration::from_millis(2));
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
