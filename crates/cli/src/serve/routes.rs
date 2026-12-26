//! Request routing and the OpenAI-compatible completion handlers.

use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

use fwe_runtime::sampling::SamplingParams;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::chat::{ChatCompletionRequest, StreamContentSplitter};

use super::http::{
    HttpRequest, is_authorized, read_http_request, serve_static_file, unix_now,
    write_bytes_response, write_empty_cors, write_json_response, write_sse_chunk,
    write_sse_headers, write_sse_json,
};
use super::signals::{ChainSeed, ModelIdentity, PrefixChain, signals_body};
use super::slot::{GenerationOutcome, GenerationRequest, StreamDelta};
use super::{EnqueuedJob, InferenceJob, READ_TIMEOUT, SharedState, StreamEvent, WRITE_TIMEOUT};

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

pub(super) fn handle_connection(state: &SharedState, mut stream: TcpStream) {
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

    let route = req.path().split('?').next().unwrap_or(req.path());

    if req.method() == "OPTIONS" {
        let _ = write_empty_cors(&mut stream, 204, "No Content");
        return;
    }

    if (req.method() == "GET" || req.method() == "HEAD") && route == "/health" {
        let payload = br#"{"status":"ok"}"#;
        let _ = write_bytes_response(
            &mut stream,
            200,
            "OK",
            "application/json",
            payload,
            req.method() == "HEAD",
        );
        return;
    }

    let is_api_route = matches!(
        route,
        "/v1/models"
            | "/models"
            | "/props"
            | "/slots"
            | "/fwe/v1/signals"
            | "/v1/chat/completions"
            | "/v1/completions"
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

    match (req.method(), route) {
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
                    "n_ctx": state.cfg.slot.max_seq_len,
                    "n_predict": state.cfg.default_max_tokens,
                    "model": state.cfg.model_alias
                },
                "total_slots": state.cfg.parallel,
                "model_alias": state.cfg.model_alias,
                "model_path": state.cfg.model_path_label,
                "modalities": { "vision": false, "audio": false },
                "build_info": "fwe-engine"
            });
            let _ = write_json_response(&mut stream, 200, "OK", &body);
        }
        ("GET", "/slots") => {
            let slots: Vec<Value> = state
                .slots
                .iter()
                .enumerate()
                .map(|(id, slot)| {
                    // A poisoned mutex still carries the last written snapshot.
                    let snapshot = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                    json!({
                        "id": id,
                        "is_processing": snapshot.busy,
                        "n_ctx": state.cfg.slot.max_seq_len
                    })
                })
                .collect();
            let body = Value::Array(slots);
            let _ = write_json_response(&mut stream, 200, "OK", &body);
        }
        ("GET", "/fwe/v1/signals") => {
            // A poisoned lock still carries usable data; neither guard has a panic path.
            let rates = state
                .rates
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let identity = ModelIdentity {
                id: &state.cfg.model_alias,
                weights: &state.cfg.model_weights,
                order_id: state.cfg.order_id.as_deref(),
            };
            let body = signals_body(
                &identity,
                state.cfg.slot.max_seq_len,
                &state.slots,
                &rates,
                state.queue_depth.load(Ordering::Acquire),
                state.draining.load(Ordering::Acquire),
            );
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
                serve_static_file(root, route, req.method() == "HEAD", &mut stream);
            }
        }
        _ => {
            let _ = write_json_response(
                &mut stream,
                404,
                "Not Found",
                &json!({"error": {"message": format!("unknown route `{} {}`", req.method(), route), "type": "invalid_request_error"}}),
            );
        }
    }
}

struct CompletionJobSpec {
    prompt_tokens: Vec<u32>,
    /// The chat request's message-boundary prefix chain; `None` for raw completions.
    chain: Option<PrefixChain>,
    max_tokens: usize,
    sampling: SamplingParams,
    splitter: StreamContentSplitter,
}

/// Which chunks of a streamed chat answer carry llama.cpp's top-level `timings` object.
///
/// The llama.cpp web UI asks for it with `timings_per_token` and reads it from the stream to
/// show the token rate; plain OpenAI clients never send that field and get no extra data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamTimings {
    Off,
    LastChunk,
    EveryChunk,
}

impl StreamTimings {
    fn from_request(timings_per_token: Option<bool>) -> Self {
        match timings_per_token {
            None => Self::Off,
            Some(false) => Self::LastChunk,
            Some(true) => Self::EveryChunk,
        }
    }
}

enum CompletionMode<'a> {
    Chat {
        completion_id: &'a str,
        created: u64,
        model: &'a str,
        stream: bool,
        include_usage: bool,
        timings: StreamTimings,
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
    let parsed: ChatCompletionRequest = match serde_json::from_slice(req.body()) {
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

    let rendered = match state.dialect.render(&parsed) {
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

    let (prompt_tokens, message_tokens) = rendered.encode_with_message_boundaries(&state.tokenizer);
    let chain_seed = ChainSeed {
        template: state.dialect.id(),
        tools: parsed.tools.as_deref(),
        flags: &rendered.render_flags,
    };
    // When rendering is not prefix-stable the chain stops at the last query
    // (`chain_cut`): a later element's token count could only be wrong.
    let cut = chain_cut(
        &rendered.render_flags,
        rendered.last_query_index,
        parsed.messages.len(),
    );
    let chain = match PrefixChain::compute(
        &chain_seed,
        &parsed.messages[..cut],
        &rendered.chain_element_of[..cut],
        &message_tokens[..cut],
        state.cfg.signals_salt.as_ref(),
    ) {
        Ok(chain) => chain,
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
    let stops = parsed
        .stop
        .map(crate::chat::StopParam::into_vec)
        .unwrap_or_default();
    let splitter = state.dialect.splitter(&rendered, stops, req_seq);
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
            chain: Some(chain),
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
            timings: StreamTimings::from_request(parsed.timings_per_token),
        },
    );
}

fn handle_legacy_completions(state: &SharedState, req: &HttpRequest, stream: &mut TcpStream) {
    let parsed: LegacyCompletionRequest = match serde_json::from_slice(req.body()) {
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
    let splitter = StreamContentSplitter::stop_only(stops);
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
            chain: None,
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
    if prompt_len == 0 || prompt_len >= state.cfg.slot.max_seq_len {
        let _ = write_json_response(
            stream,
            400,
            "Bad Request",
            &json!({"error": {"message": format!("prompt token count {prompt_len} outside valid range 1..{}", state.cfg.slot.max_seq_len), "type": "invalid_request_error"}}),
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
            StreamEvent::Delta(StreamDelta {
                reasoning,
                content,
                timings: delta_timings,
            }) => {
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
                            timings,
                            ..
                        } => {
                            let chunk_timings =
                                (timings == StreamTimings::EveryChunk).then_some(&delta_timings);
                            let r_ok = reasoning.is_empty()
                                || write_sse_chunk(
                                    stream,
                                    completion_id,
                                    created,
                                    model,
                                    json!({"reasoning_content": reasoning}),
                                    None,
                                    chunk_timings,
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
                                    chunk_timings,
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
            timings,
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
                (timings != StreamTimings::Off).then_some(&outcome.timings),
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

/// Why a job could not be queued.
#[derive(Debug)]
pub(super) enum QueueError {
    /// The worker's queue is full.
    Full,
    /// The job queue is lost: the server is draining.
    WorkerGone,
}

/// Sends `job` to the slot worker's queue, keeping `queue_depth` in step: the count
/// rises before the send (a worker can receive and take its count the moment the send
/// lands, so counting afterwards could let the counter wrap) and falls back on a
/// failed send. A queue known to be lost — the server is draining — refuses the job
/// outright, and a send that comes back disconnected marks the server draining (the
/// worker dropped its receiver, or the worker thread is gone).
pub(super) fn try_send_inference_job(
    state: &SharedState,
    job: InferenceJob,
) -> Result<(), QueueError> {
    if state.draining.load(Ordering::Acquire) {
        return Err(QueueError::WorkerGone);
    }
    state.queue_depth.fetch_add(1, Ordering::AcqRel);
    match state
        .job_tx
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .try_send(job)
    {
        Ok(()) => Ok(()),
        Err(mpsc::TrySendError::Full(_)) => {
            state.queue_depth.fetch_sub(1, Ordering::AcqRel);
            Err(QueueError::Full)
        }
        Err(mpsc::TrySendError::Disconnected(_)) => {
            state.queue_depth.fetch_sub(1, Ordering::AcqRel);
            state.draining.store(true, Ordering::Release);
            Err(QueueError::WorkerGone)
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
        request: GenerationRequest {
            prompt_tokens: spec.prompt_tokens,
            max_tokens: spec.max_tokens,
            sampling: spec.sampling,
            splitter: spec.splitter,
        },
        chain: spec.chain,
        cancel: Arc::clone(&cancel),
        event_tx,
    };
    try_send_inference_job(state, job).map_err(|err| match err {
        QueueError::Full => (
            503,
            "Service Unavailable",
            "inference queue is full; retry shortly",
        ),
        QueueError::WorkerGone => (
            503,
            "Service Unavailable",
            "inference worker is shutting down",
        ),
    })?;
    Ok(EnqueuedJob { events, cancel })
}

/// Messages the request's prefix chain covers (`§Prefix chain`): all of them when the
/// render is prefix-stable; otherwise only up to the last query message. When thinking
/// is not preserved, a message after the last query renders differently in a follow-up
/// request (the query boundary moves), so its element's token count could be wrong.
/// Omitting such an element is an undercount, which the contract allows; emitting one
/// never happens.
fn chain_cut(
    render_flags: &crate::chat::RenderFlags,
    last_query_index: usize,
    message_count: usize,
) -> usize {
    if render_flags.preserve_thinking {
        return message_count;
    }
    last_query_index + 1
}

#[cfg(test)]
mod tests {
    use super::chain_cut;
    use crate::chat::RenderFlags;

    fn flags(preserve: bool) -> RenderFlags {
        RenderFlags {
            enable_thinking: true,
            preserve_thinking: preserve,
            reasoning_effort: "xhigh".to_owned(),
        }
    }

    #[test]
    fn chain_cuts_at_the_last_query_when_thinking_is_not_preserved() {
        let count = 6;
        assert_eq!(
            chain_cut(&flags(true), 4, count),
            count,
            "a prefix-stable render covers every message"
        );
        assert_eq!(
            chain_cut(&flags(false), 4, count),
            5,
            "elements after the last query are omitted"
        );
        assert_eq!(
            chain_cut(&flags(false), count - 1, count),
            count,
            "a trailing query cuts nothing"
        );
    }
}
