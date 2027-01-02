//! Request routing and the OpenAI-compatible completion handlers.

use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

use fwe_formats::tokenizer::BpeTokenizer;
use fwe_runtime::grammar::Grammar;
use fwe_runtime::reasoning_budget::ReasoningBudgetState;
use fwe_runtime::sampling::{LogitBias, SamplingParams};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::chat::{
    ChatCompletionRequest, SlotPinRequest, StreamContentSplitter, ToolCallGrammar, ToolCallOut,
    ToolChoice, parse_tool_choice,
};
use crate::tool_grammar::build_tool_call_grammar;

use super::http::{
    HttpRequest, read_http_request, serve_static_file, unix_now, write_bytes_response,
    write_bytes_response_with_headers, write_empty_cors, write_json_response, write_sse_chunk,
    write_sse_headers, write_sse_json,
};
use super::sched::{ClassPriority, reserve_defers};
use super::signals::{ChainRequest, ModelIdentity, signals_body};
use super::slot::{
    GenerationOutcome, GenerationRequest, ReasoningBudgetPlan, SlotPin, StreamDelta,
};
use super::vision::{
    ImageSpan, encode_rendered_prompt_with_images, extract_emitted_image_payloads,
    resolve_image_token_id, validate_request_media,
};
use super::{
    DefaultSamplingConfig, EnqueuedJob, InferenceJob, MAX_QUEUED_JOBS, QueueTicket, READ_TIMEOUT,
    SharedState, StreamEvent, WRITE_TIMEOUT,
};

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
    min_p: Option<f32>,
    #[serde(default)]
    repeat_penalty: Option<f32>,
    #[serde(default)]
    repeat_last_n: Option<i64>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    logit_bias: Option<Value>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stop: Option<crate::chat::StopParam>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    fwe_slot: Option<SlotPinRequest>,
    /// A GBNF grammar constraining the completion; empty or whitespace-only means none.
    #[serde(default)]
    grammar: Option<String>,
    /// A JSON Schema constraining the completion, directly or via `response_format`.
    #[serde(default)]
    json_schema: Option<crate::json_schema::OrderedJson>,
    /// The OpenAI `response_format` object (`text`, `json_object`, or `json_schema`).
    #[serde(default)]
    response_format: Option<crate::json_schema::OrderedJson>,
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
        // Unauthenticated, and drain-state aware: a container orchestrator's readiness
        // probe must see the drain the moment it starts, before the process exits.
        let (status, reason, payload) = if state.is_draining() {
            (503, "Service Unavailable", &br#"{"status":"draining"}"#[..])
        } else {
            (200, "OK", &br#"{"status":"ok"}"#[..])
        };
        let _ = write_bytes_response(
            &mut stream,
            status,
            reason,
            "application/json",
            payload,
            req.method() == "HEAD",
        );
        return;
    }

    let is_anthropic_route = matches!(route, "/v1/messages" | "/v1/messages/count_tokens");
    let is_api_route = is_anthropic_route
        || matches!(
            route,
            "/v1/models"
                | "/models"
                | "/props"
                | "/slots"
                | "/metrics"
                | "/tokenize"
                | "/detokenize"
                | "/apply-template"
                | "/fwe/v1/signals"
                | "/v1/chat/completions"
                | "/v1/completions"
        );

    let client_priority = if is_api_route {
        match state.cfg.auth.authenticate(&req) {
            Ok(priority) => priority,
            Err(()) => {
                let body = if is_anthropic_route {
                    super::anthropic::anthropic_error_body(
                        401,
                        "authentication_error",
                        "invalid or missing API key",
                    )
                } else {
                    json!({"error": {"message": "invalid or missing API key", "type": "authentication_error"}})
                };
                let _ = write_json_response(&mut stream, 401, "Unauthorized", &body);
                return;
            }
        }
    } else {
        0
    };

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
            let defaults = &state.cfg.default_sampling;
            let mut body = json!({
                "default_generation_settings": {
                    "n_ctx": state.cfg.slot.max_seq_len,
                    "n_predict": state.cfg.default_max_tokens,
                    "model": state.cfg.model_alias,
                    "temperature": defaults.temperature,
                    "top_p": defaults.top_p,
                    "top_k": defaults.top_k,
                    "min_p": defaults.min_p,
                    "repeat_penalty": defaults.repeat_penalty,
                    "repeat_last_n": defaults.repeat_last_n,
                    "frequency_penalty": defaults.frequency_penalty,
                    "presence_penalty": defaults.presence_penalty,
                },
                "total_slots": state.cfg.parallel,
                "model_alias": state.cfg.model_alias,
                "model_path": state.cfg.model_path_label,
                "weights": state.cfg.model_weights,
                "order_id": state.cfg.order_id,
                "modalities": { "vision": state.vision.is_some(), "audio": false },
                "build_info": "fwe-engine"
            });
            if state.cfg.ctx_per_slot_configured {
                body["slots_n_ctx"] = json!(&state.cfg.slots_n_ctx);
            }
            let _ = write_json_response(&mut stream, 200, "OK", &body);
        }
        ("GET", "/slots") => {
            let mut idle_slots = 0usize;
            let slots: Vec<Value> = state
                .slots
                .iter()
                .enumerate()
                .map(|(id, slot)| {
                    // A poisoned mutex still carries the last written snapshot.
                    let slot = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                    let busy = slot.state.is_busy();
                    if !busy {
                        idle_slots += 1;
                    }
                    let slot_n_ctx = state
                        .cfg
                        .slots_n_ctx
                        .get(id)
                        .copied()
                        .unwrap_or(state.cfg.slot.max_seq_len);
                    json!({
                        "id": id,
                        "is_processing": busy,
                        "n_ctx": slot_n_ctx,
                        "n_prompt_tokens": slot.n_tokens,
                    })
                })
                .collect();
            if query_param(req.path(), "fail_on_no_slot").is_some_and(|v| !v.is_empty())
                && idle_slots == 0
            {
                let _ = write_json_response(
                    &mut stream,
                    503,
                    "Service Unavailable",
                    &json!({"error": {"code": 503, "message": "no slot available", "type": "unavailable_error"}}),
                );
                return;
            }
            let body = Value::Array(slots);
            let _ = write_json_response(&mut stream, 200, "OK", &body);
        }
        ("GET", "/fwe/v1/signals") => {
            let _ = write_signals(state, &mut stream);
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions(state, &req, client_priority, &mut stream);
        }
        ("POST", "/v1/messages") => {
            super::anthropic::handle_anthropic_messages(state, &req, client_priority, &mut stream);
        }
        ("POST", "/v1/messages/count_tokens") => {
            super::anthropic::handle_anthropic_count_tokens(state, &req, &mut stream);
        }
        ("POST", "/v1/completions") => {
            handle_legacy_completions(state, &req, client_priority, &mut stream);
        }
        ("GET", "/metrics") => {
            handle_metrics(state, &mut stream);
        }
        ("POST", "/tokenize") => {
            handle_tokenize(state, &req, &mut stream);
        }
        ("POST", "/detokenize") => {
            handle_detokenize(state, &req, &mut stream);
        }
        ("POST", "/apply-template") => {
            handle_apply_template(state, &req, &mut stream);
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

fn query_param<'a>(raw_path: &'a str, name: &str) -> Option<&'a str> {
    let (_, query) = raw_path.split_once('?')?;
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == name
        {
            return Some(v);
        }
    }
    None
}

/// Writes the `GET /fwe/v1/signals` response. The rates are copied out under their lock
/// and the lock is released before anything is written, so a client that reads slowly
/// never holds back the slot worker recording rates.
pub(super) fn write_signals(state: &SharedState, out: &mut impl Write) -> std::io::Result<()> {
    // A poisoned lock still carries usable data; the tracker has no panic path.
    let rates = state
        .rates
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone();
    let identity = ModelIdentity {
        id: &state.cfg.model_alias,
        weights: &state.cfg.model_weights,
        order_id: state.cfg.order_id.as_deref(),
    };
    let body = signals_body(
        &identity,
        &state.cfg.instance,
        &state.cfg.slots_n_ctx,
        &state.slots,
        &rates,
        state.queue_depth.load(Ordering::Acquire),
        state.is_draining(),
    );
    write_json_response(out, 200, "OK", &body)
}

/// The assistant message a non-streamed chat completion answers with
/// (`choices[0].message`), built from the request's streamed text and its tool calls. The
/// slot worker derives a slot's resident chain from the same message, so a client that
/// echoes the answer back hashes exactly what the slot publishes.
pub(super) fn assistant_message(
    content: &str,
    reasoning: &str,
    tool_calls: &[ToolCallOut],
) -> Value {
    let mut msg = serde_json::Map::new();
    msg.insert("role".to_owned(), Value::String("assistant".to_owned()));
    if content.is_empty() && !tool_calls.is_empty() {
        msg.insert("content".to_owned(), Value::Null);
    } else {
        msg.insert("content".to_owned(), Value::String(content.to_owned()));
    }
    if !reasoning.is_empty() {
        msg.insert(
            "reasoning_content".to_owned(),
            Value::String(reasoning.to_owned()),
        );
    }
    if !tool_calls.is_empty()
        && let Ok(tc_val) = serde_json::to_value(tool_calls)
    {
        msg.insert("tool_calls".to_owned(), tc_val);
    }
    Value::Object(msg)
}

pub(super) struct CompletionJobSpec {
    prompt_tokens: Vec<u32>,
    image_spans: Vec<ImageSpan>,
    image_embeddings: Option<(Arc<[f32]>, usize, u32)>,
    /// The chat request's prefix-chain context; `None` for raw completions and requests
    /// that cannot carry a chain.
    chain: Option<ChainRequest>,
    /// The request's validated pin (`§Slot pinning`), `None` when unpinned.
    pin: Option<SlotPin>,
    max_tokens: usize,
    /// Explicit token limit sent by the client (`None` when falling back to server default).
    requested_max_tokens: Option<usize>,
    /// Authenticated client-class priority (`0` when auth or classes are off).
    priority: ClassPriority,
    sampling: SamplingParams,
    splitter: StreamContentSplitter,
    /// The request's compiled grammar; `None` samples freely.
    grammar: Option<Arc<Grammar>>,
    /// Byte patterns a lazy grammar triggers on; `None` builds the grammar sampler eager.
    grammar_trigger: Option<Vec<Vec<u8>>>,
    /// Per-token logit adjustments.
    logit_bias: Vec<LogitBias>,
    /// The resolved reasoning budget; `None` samples without one.
    reasoning_budget: Option<ReasoningBudgetPlan>,
}

impl CompletionJobSpec {
    pub(super) fn set_prompt_tokens(&mut self, prompt_tokens: Vec<u32>) {
        self.prompt_tokens = prompt_tokens;
    }

    pub(super) fn set_prompt_images(
        &mut self,
        image_spans: Vec<ImageSpan>,
        image_embeddings: Option<(Arc<[f32]>, usize, u32)>,
    ) {
        self.image_spans = image_spans;
        self.image_embeddings = image_embeddings;
    }

    pub(super) fn set_priority(&mut self, priority: ClassPriority) {
        self.priority = priority;
    }
}

/// Resolves the request's JSON-schema constraint from a top-level `json_schema` and the
/// OpenAI `response_format` object. `None`/`null` means absent. fwe's own rules (stricter
/// than the reference's request parse, which passes JSON values through with only a
/// warning): every non-null schema is required to be a JSON Schema object, explicit null
/// falls back to the empty-object schema where the reference defaults, a `json_object`
/// response_format supplies its own `schema` or — with no top-level schema — the
/// empty-object schema, and a `json_schema` response_format supplies its wrapper's
/// `schema` or — with no top-level schema — the empty-object schema. The resolved schema
/// is `Some` exactly when the completion is schema-constrained.
pub(super) fn resolve_json_schema(
    json_schema: Option<&crate::json_schema::OrderedJson>,
    response_format: Option<&crate::json_schema::OrderedJson>,
) -> Result<Option<crate::json_schema::OrderedJson>, String> {
    use crate::json_schema::OrderedJson;
    let empty_object = || OrderedJson::Object(std::sync::Arc::new(Vec::new()));
    // A non-null schema member must be a JSON Schema object (fwe's own, stricter rule);
    // explicit null falls back to the empty-object schema.
    let schema_member = |value: Option<&OrderedJson>, field: &str| -> Result<OrderedJson, String> {
        match value {
            None | Some(OrderedJson::Null) => Ok(empty_object()),
            Some(schema) if schema.is_object() => Ok(schema.clone()),
            Some(other) => Err(format!(
                "{field} must be a JSON object, but got {}",
                other.dump()
            )),
        }
    };

    let top = match json_schema {
        None | Some(OrderedJson::Null) => Ok(None),
        Some(value) if value.is_object() => Ok(Some(value.clone())),
        Some(other) => Err(format!(
            "json_schema must be a JSON Schema object, but got {}",
            other.dump()
        )),
    }?;

    let Some(response_format) = response_format.filter(|rf| !rf.is_null()) else {
        return Ok(top);
    };
    if !response_format.is_object() {
        return Err(format!(
            "response_format must be a JSON object, but got {}",
            response_format.dump()
        ));
    }
    let response_type = match response_format.get("type") {
        None | Some(OrderedJson::Null) => "",
        Some(OrderedJson::String(text)) => text.as_ref(),
        Some(other) => {
            return Err(format!(
                "response_format type must be a string, but got {}",
                other.dump()
            ));
        }
    };
    let conflict = "cannot specify both json_schema and response_format with a schema".to_owned();
    let schema = match response_type {
        "" | "text" => top,
        "json_object" => match response_format.get("schema") {
            None | Some(OrderedJson::Null) => Some(top.unwrap_or_else(empty_object)),
            Some(_) => {
                if top.is_some() {
                    return Err(conflict);
                }
                Some(schema_member(
                    response_format.get("schema"),
                    "response_format.schema",
                )?)
            }
        },
        "json_schema" => {
            let wrapper = match response_format.get("json_schema") {
                None | Some(OrderedJson::Null) => empty_object(),
                Some(wrapper) if wrapper.is_object() => wrapper.clone(),
                Some(other) => {
                    return Err(format!(
                        "response_format.json_schema must be a JSON object, but got {}",
                        other.dump()
                    ));
                }
            };
            match wrapper.get("schema") {
                None | Some(OrderedJson::Null) => Some(top.unwrap_or_else(empty_object)),
                Some(_) => {
                    if top.is_some() {
                        return Err(conflict);
                    }
                    Some(schema_member(
                        wrapper.get("schema"),
                        "response_format.json_schema.schema",
                    )?)
                }
            }
        }
        other => {
            return Err(format!(
                "response_format type must be one of \"text\" or \"json_object\" or \
                 \"json_schema\", but got: {other}"
            ));
        }
    };
    Ok(schema)
}

/// Converts the resolved schema to GBNF and compiles it against the server's grammar
/// vocabulary; `None` samples freely. Every failure is a request error.
fn compile_schema_grammar(
    state: &SharedState,
    schema: &Option<crate::json_schema::OrderedJson>,
    think_close: Option<&str>,
) -> Result<Option<Arc<Grammar>>, String> {
    let Some(schema) = schema else {
        return Ok(None);
    };
    let gbnf = match think_close {
        Some(tag) => crate::tool_grammar::build_json_schema_grammar_with_think_close(schema, tag)?,
        None => crate::json_schema::json_schema_to_grammar(schema)
            .map_err(|err| format!("invalid json_schema: {err}"))?,
    };
    fwe_runtime::grammar::Grammar::compile(&gbnf, "root", Some(&state.grammar_vocab))
        .map(|grammar| Some(Arc::new(grammar)))
        .map_err(|err| format!("invalid json_schema grammar: {err}"))
}

/// Builds and compiles the tool-call grammar for `allowed` over `tools`.
fn compile_tool_grammar(
    state: &SharedState,
    tools: &[Value],
    allowed: &[String],
    tool_grammar: &ToolCallGrammar,
    parallel: bool,
    think_close: Option<&str>,
) -> Result<Arc<Grammar>, String> {
    let gbnf = build_tool_call_grammar(tools, allowed, tool_grammar, parallel, think_close)?;
    Grammar::compile(&gbnf, "root", Some(&state.grammar_vocab))
        .map(Arc::new)
        .map_err(|err| format!("invalid tool grammar: {err}"))
}

/// Compiles the request's `grammar` field: `None`, empty or whitespace-only means no
/// constraint (the fork's `grammar: ""`), anything else must parse against the server's
/// grammar vocabulary or the request is invalid.
fn request_grammar(
    state: &SharedState,
    grammar: Option<&str>,
) -> Result<Option<Arc<Grammar>>, String> {
    let Some(text) = grammar.map(str::trim).filter(|text| !text.is_empty()) else {
        return Ok(None);
    };
    Grammar::compile(text, "root", Some(&state.grammar_vocab))
        .map(|grammar| Some(Arc::new(grammar)))
        .map_err(|err| format!("invalid grammar: {err}"))
}

/// An integer-shaped `logit_bias` key: an optional `-` followed by ASCII digits. Such a
/// key is always a token id (never tokenized as text); a digit run too long for `i64` is
/// a request error.
fn integer_key(key: &str) -> Result<Option<i64>, String> {
    let digits = key.strip_prefix('-').unwrap_or(key);
    let int_shaped = !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit());
    if !int_shaped {
        return Ok(None);
    }
    key.parse::<i64>()
        .map(Some)
        .map_err(|_| format!("logit_bias token id `{key}` is out of range"))
}

/// The bias value of one `logit_bias` entry: a finite number, or boolean `false` to ban
/// the token outright.
fn logit_bias_value(value: &Value) -> Result<f32, String> {
    match value {
        Value::Number(number) => {
            let raw = number
                .as_f64()
                .ok_or("logit_bias values must be finite numbers")?;
            let bias = raw as f32;
            if !bias.is_finite() {
                return Err(format!("logit_bias value `{raw}` is outside the f32 range"));
            }
            Ok(bias)
        }
        Value::Bool(false) => Ok(f32::NEG_INFINITY),
        Value::Bool(true) => Err("logit_bias boolean values must be false (a ban)".to_owned()),
        _ => Err("logit_bias values must be numbers or false".to_owned()),
    }
}

/// Tokenizes one `logit_bias` text target into its tokens, each carrying `bias`.
fn tokenized_target(state: &SharedState, text: &str, bias: f32) -> Result<Vec<LogitBias>, String> {
    if text.is_empty() {
        return Err("logit_bias text targets must not be empty".to_owned());
    }
    Ok(state
        .tokenizer
        .encode(text, false)
        .into_iter()
        .map(|token_id| LogitBias { token_id, bias })
        .collect())
}

/// Parses a request's `logit_bias` into per-token adjustments: absent or null means no
/// adjustments, an object maps token ids or text pieces to a finite bias or `false`
/// (ban), and an array carries `[token id or text, bias]` pairs. Anything else, an
/// out-of-range id, or a non-integer numeric id is a request error.
fn parse_logit_bias(state: &SharedState, value: Option<&Value>) -> Result<Vec<LogitBias>, String> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    let vocab_size = state.tokenizer.vocab_size();
    let check_id = |id: i64| -> Result<u32, String> {
        u32::try_from(id)
            .ok()
            .filter(|id| (*id as usize) < vocab_size)
            .ok_or_else(|| {
                format!("logit_bias token id {id} is outside the vocabulary (0..{vocab_size})")
            })
    };
    let mut out = Vec::new();
    match value {
        Value::Object(map) => {
            for (key, bias_value) in map {
                let bias = logit_bias_value(bias_value)?;
                match integer_key(key)? {
                    Some(id) => out.push(LogitBias {
                        token_id: check_id(id)?,
                        bias,
                    }),
                    None => out.extend(tokenized_target(state, key, bias)?),
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                let pair = item
                    .as_array()
                    .ok_or("logit_bias array entries must be [token, bias] pairs")?;
                if pair.len() != 2 {
                    return Err("logit_bias array entries must be [token, bias] pairs".to_owned());
                }
                let bias = logit_bias_value(&pair[1])?;
                match &pair[0] {
                    Value::Number(number) => {
                        let id = number
                            .as_i64()
                            .ok_or("logit_bias token ids must be integers")?;
                        out.push(LogitBias {
                            token_id: check_id(id)?,
                            bias,
                        });
                    }
                    Value::String(text) => out.extend(tokenized_target(state, text, bias)?),
                    _ => {
                        return Err("logit_bias targets must be token ids or strings".to_owned());
                    }
                }
            }
        }
        _ => {
            return Err(
                "logit_bias must be an object or an array of [token, bias] pairs".to_owned(),
            );
        }
    }
    Ok(out)
}

/// The declared function tools' names, in request order: every tool object carrying a
/// non-empty function name (the OpenAI wrapper shape or a bare function object).
fn declared_function_tools(tools: &[Value]) -> Vec<String> {
    tools
        .iter()
        .filter_map(|tool| {
            let function = tool.get("function").unwrap_or(tool);
            function
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| !name.trim().is_empty())
                .map(ToOwned::to_owned)
        })
        .collect()
}

/// Validates the request's `fwe_slot` against this server (`§Slot pinning` of
/// `docs/spec/scheduler-signals.md`): the instance must name this process and the slot
/// must exist. The epoch itself is checked by the slot worker at admission, the one place
/// that knows the conversation's state. Errors carry the HTTP status, reason phrase and
/// response body.
pub(super) fn slot_pin(
    state: &SharedState,
    pin: Option<&SlotPinRequest>,
) -> Result<Option<SlotPin>, (u16, &'static str, Value)> {
    let Some(pin) = pin else {
        return Ok(None);
    };
    let hex_ok = pin.instance.len() == 16
        && pin
            .instance
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    if !hex_ok {
        return Err((
            400,
            "Bad Request",
            invalid_request_body("fwe_slot.instance must be 16 lower-case hex characters"),
        ));
    }
    if pin.id >= state.cfg.parallel {
        return Err((
            400,
            "Bad Request",
            invalid_request_body(format!(
                "fwe_slot.id {} does not exist: this server has slots 0 to {}",
                pin.id,
                state.cfg.parallel - 1
            )),
        ));
    }
    if pin.instance != state.cfg.instance {
        return Err((
            409,
            "Conflict",
            json!({"error": {
                "message": format!(
                    "fwe_slot.instance {} is not this server's instance {}",
                    pin.instance, state.cfg.instance
                ),
                "type": "slot_conflict",
                "code": "slot_instance",
            }}),
        ));
    }
    Ok(Some(SlotPin {
        seq: pin.id,
        epoch: pin.epoch,
    }))
}

/// Which chunks of a streamed chat answer carry llama.cpp's top-level `timings` object: the
/// finish chunk always (as llama-server does), every content chunk too when the request sets
/// `timings_per_token: true`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamTimings {
    LastChunk,
    EveryChunk,
}

impl StreamTimings {
    fn from_request(timings_per_token: Option<bool>) -> Self {
        match timings_per_token {
            None | Some(false) => Self::LastChunk,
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

struct RawSamplingFields {
    max_tokens: usize,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    repeat_penalty: Option<f32>,
    repeat_last_n: Option<i64>,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    seed: Option<u64>,
}

fn validate_common_params(
    raw: RawSamplingFields,
    defaults: &DefaultSamplingConfig,
    max_seq_len: usize,
    req_seq: u64,
) -> Result<SamplingParams, &'static str> {
    if raw.max_tokens == 0 {
        return Err("max_tokens must be >= 1");
    }
    let repeat_last_n = match raw.repeat_last_n.unwrap_or(defaults.repeat_last_n) {
        // `-1` resolves to the context size; `0` disables the penalties.
        -1 => i64::try_from(max_seq_len)
            .map_err(|_| "context size exceeds the repeat window range")?,
        n if n < -1 => return Err("repeat_last_n must be >= -1"),
        n => n,
    };
    let sampling = SamplingParams {
        temperature: raw.temperature.unwrap_or(defaults.temperature),
        top_p: raw.top_p.unwrap_or(defaults.top_p),
        top_k: raw.top_k.unwrap_or(defaults.top_k),
        min_p: raw.min_p.unwrap_or(defaults.min_p),
        repeat_penalty: raw.repeat_penalty.unwrap_or(defaults.repeat_penalty),
        repeat_last_n: usize::try_from(repeat_last_n).map_err(|_| "repeat_last_n must be >= -1")?,
        frequency_penalty: raw.frequency_penalty.unwrap_or(defaults.frequency_penalty),
        presence_penalty: raw.presence_penalty.unwrap_or(defaults.presence_penalty),
        seed: raw.seed.unwrap_or(req_seq),
    };
    sampling.validate()?;
    Ok(sampling)
}

/// The shared `invalid_request_error` body shape: the fork's `format_error_response`
/// carries the numeric status beside the message and type (`server-common.cpp:138-142`),
/// and the 501 body in this file does the same.
fn invalid_request_body(message: impl std::fmt::Display) -> Value {
    json!({"error": {"code": 400, "message": message.to_string(), "type": "invalid_request_error"}})
}

/// Writes the shared `invalid_request_error` body shape (see [`invalid_request_body`]).
fn write_invalid_request(stream: &mut TcpStream, message: impl std::fmt::Display) {
    let _ = write_json_response(stream, 400, "Bad Request", &invalid_request_body(message));
}

fn handle_metrics(state: &SharedState, stream: &mut TcpStream) {
    if !state.cfg.endpoint_metrics {
        let _ = write_json_response(
            stream,
            501,
            "Not Implemented",
            &json!({"error": {"code": 501, "message": "This server does not support metrics endpoint. Start it with `--metrics`", "type": "not_supported_error"}}),
        );
        return;
    }
    let n_processing = state
        .slots
        .iter()
        .filter(|slot| {
            slot.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .state
                .is_busy()
        })
        .count() as u64;
    let n_deferred = state.queue_depth.load(Ordering::Acquire) as u64;
    let (start_header, body) = match state.metrics.lock() {
        Ok(mut metrics) => {
            let start = metrics.process_start_unix_us();
            (
                start,
                metrics.render_and_reset_bucket(n_processing, n_deferred),
            )
        }
        Err(_) => {
            let _ = write_json_response(
                stream,
                500,
                "Internal Server Error",
                &json!({"error": {"message": "metrics mutex poisoned", "type": "server_error"}}),
            );
            return;
        }
    };
    let _ = write_bytes_response_with_headers(
        stream,
        200,
        "OK",
        "text/plain; version=0.0.4",
        body.as_bytes(),
        false,
        &[("Process-Start-Time-Unix", start_header.to_string())],
    );
}

/// A `/tokenize` content entry: a string, or a mixed array of strings and token ids.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum TokenizeContent {
    Text(String),
    Mixed(Vec<Value>),
}

#[derive(Debug, Deserialize)]
struct TokenizeBody {
    #[serde(default)]
    content: Option<TokenizeContent>,
    #[serde(default)]
    add_special: bool,
    #[serde(default = "default_true")]
    parse_special: bool,
    #[serde(default)]
    with_pieces: bool,
}

fn default_true() -> bool {
    true
}

/// Tokenizes like the fork's `tokenize_mixed`: a string gets `add_special`; in an array the
/// first element of any type consumes `add_special`, later strings never get it, and
/// integers pass through as token ids.
fn tokenize_mixed(
    tokenizer: &BpeTokenizer,
    content: TokenizeContent,
    add_special: bool,
    parse_special: bool,
) -> Result<Vec<u32>, String> {
    fn encode(
        tokenizer: &BpeTokenizer,
        text: &str,
        add_special: bool,
        parse_special: bool,
    ) -> Vec<u32> {
        let mut tokens = tokenizer.encode(text, parse_special);
        if add_special && let Some(bos) = tokenizer.bos_token_id() {
            tokens.insert(0, bos);
        }
        tokens
    }

    match content {
        TokenizeContent::Text(text) => Ok(encode(tokenizer, &text, add_special, parse_special)),
        TokenizeContent::Mixed(parts) => {
            let mut out = Vec::new();
            let mut first = true;
            for part in parts {
                match part {
                    Value::String(text) => {
                        let with_special = std::mem::take(&mut first) && add_special;
                        out.extend(encode(tokenizer, &text, with_special, parse_special));
                    }
                    Value::Number(n) => {
                        first = false;
                        let id = n
                            .as_u64()
                            .filter(|v| *v <= u32::MAX as u64)
                            .ok_or("token array elements must be strings or token ids")?;
                        out.push(id as u32);
                    }
                    _ => return Err("token array elements must be strings or token ids".into()),
                }
            }
            Ok(out)
        }
    }
}

fn handle_tokenize(state: &SharedState, req: &HttpRequest, stream: &mut TcpStream) {
    let parsed: TokenizeBody = match serde_json::from_slice(req.body()) {
        Ok(b) => b,
        Err(err) => {
            write_invalid_request(stream, format!("invalid JSON request: {err}"));
            return;
        }
    };
    let tokens = match parsed.content {
        None => Vec::new(),
        Some(content) => {
            match tokenize_mixed(
                &state.tokenizer,
                content,
                parsed.add_special,
                parsed.parse_special,
            ) {
                Ok(t) => t,
                Err(msg) => {
                    write_invalid_request(stream, msg);
                    return;
                }
            }
        }
    };
    let body = if parsed.with_pieces {
        let pieces: Vec<Value> = tokens
            .iter()
            .map(|&id| {
                let raw = state
                    .tokenizer
                    .decode_token_bytes(id, false)
                    .unwrap_or_default();
                let piece = match String::from_utf8(raw) {
                    Ok(text) => json!(text),
                    Err(err) => json!(err.into_bytes()),
                };
                json!({"id": id, "piece": piece})
            })
            .collect();
        json!({ "tokens": pieces })
    } else {
        json!({ "tokens": tokens })
    };
    let _ = write_json_response(stream, 200, "OK", &body);
}

#[derive(Debug, Deserialize)]
struct DetokenizeBody {
    #[serde(default)]
    tokens: Option<Vec<u32>>,
}

fn handle_detokenize(state: &SharedState, req: &HttpRequest, stream: &mut TcpStream) {
    let parsed: DetokenizeBody = match serde_json::from_slice(req.body()) {
        Ok(b) => b,
        Err(err) => {
            write_invalid_request(stream, format!("invalid JSON request: {err}"));
            return;
        }
    };
    let mut raw = Vec::new();
    for id in parsed.tokens.unwrap_or_default() {
        // Ids outside the vocabulary contribute nothing.
        if let Ok(bytes) = state.tokenizer.decode_token_bytes(id, false) {
            raw.extend_from_slice(&bytes);
        }
    }
    // The fork serializes the content through nlohmann's replace error handler
    // (`vendor/nlohmann/json.hpp` `serializer::dump_escaped`), so invalid UTF-8
    // answers 200 with U+FFFD instead of failing. `String::from_utf8_lossy` follows
    // the same maximal-invalid-subsequence replacement, verified byte-identical to
    // that handler on every byte sequence of length 1-3 and two million random
    // sequences of length 4-12 weighted toward the bytes 0x80..=0xFF.
    let content = String::from_utf8_lossy(&raw).into_owned();
    let _ = write_json_response(stream, 200, "OK", &json!({ "content": content }));
}

fn handle_apply_template(state: &SharedState, req: &HttpRequest, stream: &mut TcpStream) {
    let parsed: ChatCompletionRequest = match serde_json::from_slice(req.body()) {
        Ok(r) => r,
        Err(err) => {
            write_invalid_request(stream, format!("invalid JSON request: {err}"));
            return;
        }
    };
    let rendered = match state.dialect.render(&parsed) {
        Ok(r) => r,
        Err(msg) => {
            write_invalid_request(stream, msg);
            return;
        }
    };
    let _ = write_json_response(
        stream,
        200,
        "OK",
        &json!({ "prompt": rendered.joined_text() }),
    );
}

/// Validates sampling, logit bias, JSON-schema / GBNF grammar constraints, `tool_choice`
/// grammar generation, and the reasoning-budget plan for a rendered chat request.
///
/// Shared between `POST /v1/chat/completions` and `POST /v1/messages` so both endpoints
/// enforce identical sampling bounds, tool-call grammars, and reasoning-budget rules.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_chat_job_spec(
    state: &SharedState,
    parsed: &ChatCompletionRequest,
    rendered: &crate::chat::RenderedChatPrompt,
    prompt_tokens: Vec<u32>,
    chain: Option<ChainRequest>,
    pin: Option<SlotPin>,
    default_max_tokens: usize,
    req_seq: u64,
) -> Result<CompletionJobSpec, String> {
    let requested_max_tokens = parsed.max_completion_tokens.or(parsed.max_tokens);
    let max_tokens = requested_max_tokens.unwrap_or(default_max_tokens);
    let sampling = validate_common_params(
        RawSamplingFields {
            max_tokens,
            temperature: parsed.temperature,
            top_p: parsed.top_p,
            top_k: parsed.top_k,
            min_p: parsed.min_p,
            repeat_penalty: parsed.repeat_penalty,
            repeat_last_n: parsed.repeat_last_n,
            frequency_penalty: parsed.frequency_penalty,
            presence_penalty: parsed.presence_penalty,
            seed: parsed.seed,
        },
        &state.cfg.default_sampling,
        state.cfg.slot.max_seq_len,
        req_seq,
    )
    .map_err(ToOwned::to_owned)?;
    let logit_bias = parse_logit_bias(state, parsed.logit_bias.as_ref())?;
    let stops = parsed
        .stop
        .clone()
        .map(crate::chat::StopParam::into_vec)
        .unwrap_or_default();
    let mut splitter = state.dialect.splitter(rendered, stops, req_seq);

    let schema = resolve_json_schema(parsed.json_schema.as_ref(), parsed.response_format.as_ref())?;
    if schema.is_some()
        && parsed
            .grammar
            .as_deref()
            .is_some_and(|g| !g.trim().is_empty())
    {
        return Err("cannot specify both grammar and json_schema / response_format".to_owned());
    }
    let tool_grammar = state.dialect.tool_call_grammar();
    let schema_think_close = rendered
        .started_in_think
        .then(|| tool_grammar.think_close_tag());
    let schema_grammar = compile_schema_grammar(state, &schema, schema_think_close)?;
    let grammar = request_grammar(state, parsed.grammar.as_deref())?;
    let mut grammar = schema_grammar.or(grammar);

    // `tool_choice` decides whether the completion is constrained to tool calls: `none`
    // turns tool-call parsing off, `auto` builds a lazy grammar triggered by the
    // tool-call open tag (unless a response schema wins), and `required` / a named
    // function build an eager grammar over the declared tools.
    let tool_choice = parse_tool_choice(parsed.tool_choice.as_ref())?;
    let tools_values: Vec<Value> = parsed
        .tools
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .map(crate::chat::ChatJson::to_serde_value)
        .collect();
    let tools = tools_values.as_slice();
    let function_tools = declared_function_tools(tools);
    let parallel_tool_calls = parsed.parallel_tool_calls.unwrap_or(true);
    let mut grammar_trigger: Option<Vec<Vec<u8>>> = None;
    let open_tag = tool_grammar.open_tag();
    let eager: Option<(Vec<String>, Option<String>)> = match tool_choice {
        ToolChoice::None => {
            splitter.disable_tool_parsing();
            None
        }
        ToolChoice::Auto => {
            if !function_tools.is_empty() && schema.is_none() {
                if grammar.is_some() {
                    return Err(
                        "cannot specify both grammar and tools unless tool_choice is \"none\""
                            .to_owned(),
                    );
                }
                let compiled = compile_tool_grammar(
                    state,
                    tools,
                    &function_tools,
                    &tool_grammar,
                    parallel_tool_calls,
                    None,
                )?;
                grammar = Some(compiled);
                grammar_trigger = Some(vec![open_tag.as_bytes().to_vec()]);
            }
            None
        }
        ToolChoice::Required => Some((function_tools.clone(), None)),
        ToolChoice::Named(name) => Some((vec![name.clone()], Some(name))),
    };
    if let Some((allowed, named)) = eager {
        if allowed.is_empty() {
            return Err(
                "tool_choice \"required\" (or a named function) requires at least one \
                 function tool in `tools`"
                    .to_owned(),
            );
        }
        if let Some(name) = named
            && !function_tools.iter().any(|tool| tool == &name)
        {
            return Err(format!(
                "tool_choice names `{name}`, which is not in `tools`"
            ));
        }
        if grammar.is_some() || schema.is_some() {
            return Err(
                "cannot combine tool_choice \"required\" (or a named function) with a \
                 grammar or a response schema"
                    .to_owned(),
            );
        }
        let think_close = rendered
            .started_in_think
            .then(|| tool_grammar.think_close_tag());
        grammar = Some(compile_tool_grammar(
            state,
            tools,
            &allowed,
            &tool_grammar,
            parallel_tool_calls,
            think_close,
        )?);
    }

    // The reasoning budget: the request's token cap (or the server default) around the
    // dialect's reasoning block. A lazy tool grammar needs one even when the cap is
    // unlimited, so its trigger stays suppressed inside a reasoning block.
    let requested_budget = match (
        parsed.thinking_budget_tokens,
        parsed.reasoning_budget_tokens,
    ) {
        (Some(one), Some(other)) if one != other => {
            return Err(
                "thinking_budget_tokens and reasoning_budget_tokens must agree when both \
                 are set"
                    .to_owned(),
            );
        }
        (Some(one), _) => Some(one),
        (None, other) => other,
    };
    if requested_budget.is_some_and(|budget| budget < -1) {
        return Err("reasoning_budget_tokens must be >= -1".to_owned());
    }
    let reasoning_budget = requested_budget.unwrap_or(state.cfg.default_sampling.reasoning_budget);
    let budget_message = parsed
        .reasoning_budget_message
        .as_deref()
        .unwrap_or(&state.cfg.default_sampling.reasoning_budget_message)
        .to_owned();
    let think_open = state.dialect.think_open_tag();
    let think_close = tool_grammar.think_close_tag();
    if budget_message.contains(think_open) || budget_message.contains(think_close) {
        return Err(
            "reasoning_budget_message must not contain the reasoning delimiter tags".to_owned(),
        );
    }
    let reasoning_budget_plan = (reasoning_budget >= 0 || grammar_trigger.is_some()).then(|| {
        // Tokenize the message text literally (`parse_special = false`) so client text
        // never injects special control tokens before the reasoning close delimiter.
        let mut forced_tokens = state.tokenizer.encode(&budget_message, false);
        forced_tokens.extend(state.tokenizer.encode(think_close, true));
        ReasoningBudgetPlan {
            start_tokens: state.tokenizer.encode(think_open, true),
            end_tokens: state.tokenizer.encode(think_close, true),
            forced_tokens,
            budget: if reasoning_budget < 0 {
                i32::MAX
            } else {
                reasoning_budget
            },
            initial_state: if rendered.started_in_think {
                ReasoningBudgetState::Counting
            } else {
                ReasoningBudgetState::Idle
            },
        }
    });

    Ok(CompletionJobSpec {
        prompt_tokens,
        image_spans: Vec::new(),
        image_embeddings: None,
        chain,
        pin,
        max_tokens,
        requested_max_tokens,
        priority: 0,
        sampling,
        splitter,
        grammar,
        grammar_trigger,
        logit_bias,
        reasoning_budget: reasoning_budget_plan,
    })
}

fn handle_chat_completions(
    state: &SharedState,
    req: &HttpRequest,
    client_priority: ClassPriority,
    stream: &mut TcpStream,
) {
    let parsed: ChatCompletionRequest = match serde_json::from_slice(req.body()) {
        Ok(r) => r,
        Err(err) => {
            write_invalid_request(stream, format!("invalid JSON request: {err}"));
            return;
        }
    };
    if let Err(msg) = validate_request_media(&parsed.messages, state.vision.is_some()) {
        write_invalid_request(stream, msg);
        return;
    }
    let pin = match slot_pin(state, parsed.fwe_slot.as_ref()) {
        Ok(pin) => pin,
        Err((status, reason, body)) => {
            let _ = write_json_response(stream, status, reason, &body);
            return;
        }
    };

    let rendered = match state.dialect.render(&parsed) {
        Ok(r) => r,
        Err(msg) => {
            write_invalid_request(stream, msg);
            return;
        }
    };

    let req_seq = state.request_counter.fetch_add(1, Ordering::Relaxed);
    let mut spec = match prepare_chat_job_spec(
        state,
        &parsed,
        &rendered,
        Vec::new(),
        None,
        pin,
        state.cfg.default_max_tokens,
        req_seq,
    ) {
        Ok(spec) => spec,
        Err(msg) => {
            write_invalid_request(stream, msg);
            return;
        }
    };
    let image_token_id = resolve_image_token_id(&state.tokenizer);
    let (prompt_tokens, message_tokens, image_spans, image_embeddings) =
        if rendered.emitted_images.is_empty() {
            let (tokens, boundaries) = rendered.encode_with_message_boundaries(&state.tokenizer);
            (tokens, boundaries, Vec::new(), None)
        } else {
            let Some(vision) = state.vision.as_ref() else {
                write_invalid_request(
                    stream,
                    "image input requires a server started with --mmproj",
                );
                return;
            };
            let payloads = match extract_emitted_image_payloads(&rendered.emitted_images) {
                Ok(p) => p,
                Err(msg) => {
                    write_invalid_request(stream, msg);
                    return;
                }
            };
            let prepared = match vision.encode_images(&payloads) {
                Ok(p) => p,
                Err(msg) => {
                    write_invalid_request(stream, msg);
                    return;
                }
            };
            let encoded = match encode_rendered_prompt_with_images(
                &rendered,
                &state.tokenizer,
                &prepared.plans,
                image_token_id,
            ) {
                Ok(out) => out,
                Err(msg) => {
                    write_invalid_request(stream, msg);
                    return;
                }
            };
            (
                encoded.tokens,
                encoded.message_tokens,
                encoded.image_spans,
                Some((prepared.embeddings, prepared.hidden, image_token_id)),
            )
        };
    // The chain hashes each message object exactly as the client sent it (explicit nulls
    // and unmodelled keys included), so the body is read once more as plain JSON only
    // after request, grammar, and sampling validation succeeded.
    let raw_messages: Vec<Value> = serde_json::from_slice::<Value>(req.body())
        .ok()
        .and_then(|body| match body {
            Value::Object(mut map) => match map.remove("messages") {
                Some(Value::Array(messages)) => Some(messages),
                _ => None,
            },
            _ => None,
        })
        .unwrap_or_default();
    spec.chain = ChainRequest::new(
        state.dialect.id(),
        parsed.clone(),
        &raw_messages,
        &rendered,
        &prompt_tokens,
        &message_tokens,
        state.cfg.signals_salt.as_ref(),
    );
    spec.prompt_tokens = prompt_tokens;
    spec.set_prompt_images(image_spans, image_embeddings);
    spec.set_priority(client_priority);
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
        spec,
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

fn handle_legacy_completions(
    state: &SharedState,
    req: &HttpRequest,
    client_priority: ClassPriority,
    stream: &mut TcpStream,
) {
    let parsed: LegacyCompletionRequest = match serde_json::from_slice(req.body()) {
        Ok(r) => r,
        Err(err) => {
            write_invalid_request(stream, format!("invalid JSON request: {err}"));
            return;
        }
    };
    let pin = match slot_pin(state, parsed.fwe_slot.as_ref()) {
        Ok(pin) => pin,
        Err((status, reason, body)) => {
            let _ = write_json_response(stream, status, reason, &body);
            return;
        }
    };

    let req_seq = state.request_counter.fetch_add(1, Ordering::Relaxed);
    let requested_max_tokens = parsed.max_tokens;
    let max_tokens = requested_max_tokens.unwrap_or(state.cfg.default_max_tokens);
    let sampling = match validate_common_params(
        RawSamplingFields {
            max_tokens,
            temperature: parsed.temperature,
            top_p: parsed.top_p,
            top_k: parsed.top_k,
            min_p: parsed.min_p,
            repeat_penalty: parsed.repeat_penalty,
            repeat_last_n: parsed.repeat_last_n,
            frequency_penalty: parsed.frequency_penalty,
            presence_penalty: parsed.presence_penalty,
            seed: parsed.seed,
        },
        &state.cfg.default_sampling,
        state.cfg.slot.max_seq_len,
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
    let logit_bias = match parse_logit_bias(state, parsed.logit_bias.as_ref()) {
        Ok(bias) => bias,
        Err(msg) => {
            write_invalid_request(stream, msg);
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
    let schema =
        match resolve_json_schema(parsed.json_schema.as_ref(), parsed.response_format.as_ref()) {
            Ok(schema) => schema,
            Err(msg) => {
                write_invalid_request(stream, msg);
                return;
            }
        };
    if schema.is_some()
        && parsed
            .grammar
            .as_deref()
            .is_some_and(|g| !g.trim().is_empty())
    {
        write_invalid_request(
            stream,
            "cannot specify both grammar and json_schema / response_format",
        );
        return;
    }
    let schema_grammar = match compile_schema_grammar(state, &schema, None) {
        Ok(grammar) => grammar,
        Err(msg) => {
            write_invalid_request(stream, msg);
            return;
        }
    };
    let grammar = match request_grammar(state, parsed.grammar.as_deref()) {
        Ok(grammar) => grammar,
        Err(msg) => {
            write_invalid_request(stream, msg);
            return;
        }
    };
    let grammar = schema_grammar.or(grammar);

    execute_completion_http(
        state,
        stream,
        CompletionJobSpec {
            prompt_tokens,
            image_spans: Vec::new(),
            image_embeddings: None,
            chain: None,
            pin,
            max_tokens,
            requested_max_tokens,
            priority: client_priority,
            sampling,
            splitter,
            grammar,
            grammar_trigger: None,
            logit_bias,
            reasoning_budget: None,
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
            let err_body = if status == 503 {
                json!({"error": {"code": 503, "message": msg, "type": "unavailable_error"}})
            } else {
                json!({"error": {"message": msg, "type": "server_error"}})
            };
            let _ = write_json_response(stream, status, reason, &err_body);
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
            StreamEvent::Refused(c) => {
                // A pin refused at admission: the worker admitted nothing, so the answer is
                // the conflict itself, written before any stream byte (`§Slot pinning`).
                let (message, code, slot) = c.describe();
                let _ = write_json_response(
                    stream,
                    409,
                    "Conflict",
                    &json!({"error": {
                        "message": message,
                        "type": "slot_conflict",
                        "code": code,
                        "slot": slot,
                    }}),
                );
                return;
            }
            StreamEvent::Unavailable(msg) => {
                // The elastic KV policy refused the request: `503` before any stream
                // byte, an in-stream error event once the stream has started.
                if !stream_headers_sent {
                    let _ = write_json_response(
                        stream,
                        503,
                        "Service Unavailable",
                        &json!({"error": {"code": 503, "message": msg, "type": "unavailable_error"}}),
                    );
                } else {
                    let _ = write_sse_json(
                        stream,
                        &json!({"error": {"code": 503, "message": msg, "type": "unavailable_error"}}),
                    );
                }
                return;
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
            if state.is_shutting_down() {
                if !stream_headers_sent {
                    let _ = write_json_response(
                        stream,
                        503,
                        "Service Unavailable",
                        &json!({"error": {"code": 503, "message": "inference worker is shutting down", "type": "unavailable_error"}}),
                    );
                } else {
                    let _ = write_sse_json(
                        stream,
                        &json!({"error": {"code": 503, "message": "inference worker is shutting down", "type": "unavailable_error"}}),
                    );
                }
            } else if !stream_headers_sent {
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
            ..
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
                Some(&outcome.timings),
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
            let msg = assistant_message(&content_acc, &reasoning_acc, &outcome.tool_calls);
            let body = json!({
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": msg,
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

/// Sends `job` to the slot worker's queue. The job already counts in `queue_depth`
/// through its [`QueueTicket`]; a send that fails drops the job and so its count. A queue
/// known to be lost — the server is draining — refuses the job outright, and a send that
/// comes back disconnected marks the server draining (the worker dropped its receiver, or
/// the worker thread is gone).
pub(super) fn try_send_inference_job(
    state: &SharedState,
    job: InferenceJob,
) -> Result<(), QueueError> {
    if state.is_draining() {
        return Err(QueueError::WorkerGone);
    }
    match state
        .job_tx
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .try_send(job)
    {
        Ok(()) => Ok(()),
        Err(mpsc::TrySendError::Full(_)) => Err(QueueError::Full),
        Err(mpsc::TrySendError::Disconnected(_)) => {
            state.draining.store(true, Ordering::Release);
            Err(QueueError::WorkerGone)
        }
    }
}

pub(super) fn enqueue_inference_job(
    state: &SharedState,
    spec: CompletionJobSpec,
) -> Result<EnqueuedJob, (u16, &'static str, &'static str)> {
    // A draining server admits no new work, before any queue accounting: the request is
    // refused with `503` and never enters `queue_depth`.
    if state.is_draining() {
        return Err((
            503,
            "Service Unavailable",
            "inference worker is shutting down",
        ));
    }
    if spec.pin.is_none()
        && reserve_defers(
            false,
            state.cfg.parallel,
            state.cfg.slot_reserve,
            spec.priority,
            state.cfg.auth.classes(),
        )
    {
        return Err((
            503,
            "Service Unavailable",
            "no slot available for client class",
        ));
    }
    let (event_tx, events) = mpsc::sync_channel::<StreamEvent>(64);
    let cancel = Arc::new(AtomicBool::new(false));
    let ticket = QueueTicket::take(&state.queue_depth);
    // The bound counts every request the worker has not admitted yet: the ones still in
    // the channel and the unpinned ones it holds while every fitting slot is busy or reserved.
    if spec.pin.is_none() && state.queue_depth.load(Ordering::Acquire) > MAX_QUEUED_JOBS {
        drop(ticket);
        return Err((
            503,
            "Service Unavailable",
            "inference queue is full; retry shortly",
        ));
    }
    let job = InferenceJob {
        request: GenerationRequest {
            prompt_tokens: spec.prompt_tokens,
            image_spans: spec.image_spans,
            image_embeddings: spec.image_embeddings,
            max_tokens: spec.max_tokens,
            requested_max_tokens: spec.requested_max_tokens,
            sampling: spec.sampling,
            splitter: spec.splitter,
            grammar: spec.grammar,
            grammar_trigger: spec.grammar_trigger,
            logit_bias: spec.logit_bias,
            reasoning_budget: spec.reasoning_budget,
        },
        requested_max_tokens: spec.requested_max_tokens,
        priority: spec.priority,
        chain: spec.chain,
        pin: spec.pin,
        cancel: Arc::clone(&cancel),
        event_tx,
        ticket,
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
