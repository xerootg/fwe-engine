//! Anthropic Messages API (`POST /v1/messages` and `POST /v1/messages/count_tokens`).
//!
//! Converts Anthropic message, system, tool, thinking, effort, and stop-sequence payloads
//! into [`ChatCompletionRequest`] so prompt rendering, control-token-safe segmentation,
//! GBNF tool/schema grammars, reasoning budgets, and in-slot prompt-prefix KV cache reuse
//! share one execution path with `POST /v1/chat/completions`.
//!
//! Deliberate HTTP behaviors alongside reference parity:
//! - Duplicate top-level typed keys and present-but-wrong-typed optional fields return `400`
//!   (`invalid_request_error`) rather than silently falling back to defaults.
//! - Multimodal `image` blocks are supported on `user` messages and inside `tool_result`
//!   content arrays when the server runs with `--mmproj`; `image` blocks in `system` or
//!   `assistant` messages, `source.type = "url"`, `document` blocks, and image input on a
//!   text-only server return `400` (`invalid_request_error`) rather than an uncaught `500`.
//! - Tool `defer_loading: true` is placed inside the converted tool's `function` object so
//!   dialects whose templates unwrap `tool["function"]` before checking `defer_loading`
//!   (`glm5-next`) withhold deferred tools until a `tool_reference` reveals them.
//! - Non-streaming `tool_use.input` objects serialize through [`ChatJson`] so emitted
//!   argument key insertion order is preserved verbatim when a client echoes a non-streamed
//!   assistant turn back into `glm5-next`.
//! - Streamed content blocks close strictly in sequential order (`thinking` closes with
//!   `signature_delta` + `content_block_stop` before `text` or `tool_use` opens; `text`
//!   closes before `tool_use` opens), matching the `@anthropic-ai/sdk` streaming state
//!   machine.
//! - When a request `stop_sequences` string terminates generation (without tool calls),
//!   `stop_reason` reports `"stop_sequence"` alongside `stop_sequence: "<matched>"`.
//! - `409` `slot_conflict` responses keep the string `error.code` (`"slot_instance"`,
//!   `"slot_epoch"`, `"slot_busy"`) defined by `docs/spec/scheduler-signals.md`
//!   `§Slot pinning`, wrapped in Anthropic's `"type": "error"` envelope.

use std::fmt;
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::chat::{
    ChatCompletionRequest, ChatJson, ChatMessage, ChatTemplateKwargs, ContentPart,
    IncomingFunctionCall, IncomingToolCall, MessageContent, SlotPinRequest, StopParam,
};
use crate::json_schema::OrderedJson;

use super::http::{
    HttpRequest, write_anthropic_sse_event, write_json_response, write_serializable_json_response,
    write_sse_headers,
};
use super::routes::{enqueue_inference_job, prepare_chat_job_spec, slot_pin};
use super::slot::{GenerationOutcome, StreamDelta};
use super::vision::{
    encode_rendered_prompt_with_images, extract_emitted_image_payloads,
    extract_image_payload_from_fields, resolve_image_token_id, validate_request_media,
};
use super::{EnqueuedJob, SharedState, StreamEvent};

/// Default `max_tokens` when an Anthropic `/v1/messages` caller omits `max_tokens`
/// (matching the reference server's permissive `4096` fallback).
const ANTHROPIC_DEFAULT_MAX_TOKENS: usize = 4096;

/// Default `budget_tokens` when `thinking: {"type": "enabled"}` omits `budget_tokens`.
const ANTHROPIC_DEFAULT_THINKING_BUDGET: i32 = 10_000;

/// Prefix identifying Claude Code's billing attribution header inside `system` prompts.
const BILLING_HEADER_PREFIX: &str = "x-anthropic-billing-header:";

/// Maximum byte length of a `cch=<stamp>;` value rewritten inside a billing header.
const MAX_CCH_STAMP_BYTES: usize = 256;

/// Builds an Anthropic error envelope (`{"type": "error", "error": {"code", "type", "message"}}`).
pub(super) fn anthropic_error_body(
    status: u16,
    err_type: &str,
    message: impl fmt::Display,
) -> Value {
    json!({
        "type": "error",
        "error": {
            "code": status,
            "type": err_type,
            "message": message.to_string(),
        }
    })
}

fn write_anthropic_error(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    err_type: &str,
    message: impl fmt::Display,
) {
    let _ = write_json_response(
        stream,
        status,
        reason,
        &anthropic_error_body(status, err_type, message),
    );
}

fn write_anthropic_invalid_request(stream: &mut TcpStream, message: impl fmt::Display) {
    write_anthropic_error(stream, 400, "Bad Request", "invalid_request_error", message);
}

/// Normalizes a changing `cch=<stamp>;` token inside an `"x-anthropic-billing-header:"`
/// system prompt in place so repeated turns from Claude Code hit the resident prompt-prefix
/// cache instead of invalidating at the header.
///
/// Only prompts starting with `"x-anthropic-billing-header:"` are touched. Scans left to
/// right after the prefix for the first `"cch="` followed by `1..=256` bytes none of which
/// is `';'`, terminated by `';'`, and overwrites those `1..=256` bytes with `'f'` of the
/// exact same byte length. Because both `"cch="` and `";"` are ASCII, the replaced byte
/// span always lies on valid UTF-8 character boundaries even when the stamp contains
/// multi-byte UTF-8 characters.
pub(super) fn normalize_anthropic_billing_header(system_text: &mut String) {
    if !system_text.starts_with(BILLING_HEADER_PREFIX) {
        return;
    }
    let mut search_from = BILLING_HEADER_PREFIX.len();
    while let Some(rel) = system_text[search_from..].find("cch=") {
        let val_start = search_from + rel + "cch=".len();
        let window_end = system_text
            .len()
            .min(val_start.saturating_add(MAX_CCH_STAMP_BYTES + 1));
        if let Some(semi_rel) = system_text.as_bytes()[val_start..window_end]
            .iter()
            .position(|&b| b == b';')
            && semi_rel >= 1
        {
            let replacement = "f".repeat(semi_rel);
            system_text.replace_range(val_start..val_start + semi_rel, &replacement);
            return;
        }
        search_from = val_start;
    }
}

/// Appends `piece` onto `acc`, inserting a single `'\n'` separator only when both sides are
/// non-empty and neither side already breaks the line at the boundary.
fn join_non_fusing_lines(acc: &mut String, piece: &str) {
    if !acc.is_empty() && !piece.is_empty() && !acc.ends_with('\n') && !piece.starts_with('\n') {
        acc.push('\n');
    }
    acc.push_str(piece);
}

/// Raw Anthropic request parsed with duplicate-key rejection on all typed top-level fields
/// and order preservation (`ChatJson`) on nested schemas and tool arguments.
#[derive(Debug)]
struct RawAnthropicRequest {
    model: Option<ChatJson>,
    messages: Option<ChatJson>,
    system: Option<ChatJson>,
    max_tokens: Option<ChatJson>,
    tools: Option<ChatJson>,
    tool_choice: Option<ChatJson>,
    thinking: Option<ChatJson>,
    output_config: Option<ChatJson>,
    stop_sequences: Option<ChatJson>,
    temperature: Option<ChatJson>,
    top_p: Option<ChatJson>,
    top_k: Option<ChatJson>,
    stream: Option<ChatJson>,
    metadata: Option<ChatJson>,
    chat_template_kwargs: Option<ChatJson>,
    extra_params: Option<ChatJson>,
    fwe_slot: Option<ChatJson>,
}

impl<'de> Deserialize<'de> for RawAnthropicRequest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RawAnthropicVisitor;
        impl<'de> Visitor<'de> for RawAnthropicVisitor {
            type Value = RawAnthropicRequest;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an Anthropic messages request object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut model = None;
                let mut messages = None;
                let mut system = None;
                let mut max_tokens = None;
                let mut tools = None;
                let mut tool_choice = None;
                let mut thinking = None;
                let mut output_config = None;
                let mut stop_sequences = None;
                let mut temperature = None;
                let mut top_p = None;
                let mut top_k = None;
                let mut stream = None;
                let mut metadata = None;
                let mut chat_template_kwargs = None;
                let mut extra_params = None;
                let mut fwe_slot = None;

                while let Some(key) = map.next_key::<String>()? {
                    macro_rules! set_once {
                        ($slot:ident, $lit:literal) => {{
                            if $slot.is_some() {
                                return Err(de::Error::duplicate_field($lit));
                            }
                            $slot = Some(map.next_value::<ChatJson>()?);
                        }};
                    }
                    match key.as_str() {
                        "model" => set_once!(model, "model"),
                        "messages" => set_once!(messages, "messages"),
                        "system" => set_once!(system, "system"),
                        "max_tokens" => set_once!(max_tokens, "max_tokens"),
                        "tools" => set_once!(tools, "tools"),
                        "tool_choice" => set_once!(tool_choice, "tool_choice"),
                        "thinking" => set_once!(thinking, "thinking"),
                        "output_config" => set_once!(output_config, "output_config"),
                        "stop_sequences" => set_once!(stop_sequences, "stop_sequences"),
                        "temperature" => set_once!(temperature, "temperature"),
                        "top_p" => set_once!(top_p, "top_p"),
                        "top_k" => set_once!(top_k, "top_k"),
                        "stream" => set_once!(stream, "stream"),
                        "metadata" => set_once!(metadata, "metadata"),
                        "chat_template_kwargs" => {
                            set_once!(chat_template_kwargs, "chat_template_kwargs")
                        }
                        "extra_params" => set_once!(extra_params, "extra_params"),
                        "fwe_slot" => set_once!(fwe_slot, "fwe_slot"),
                        _ => {
                            let _ignored: de::IgnoredAny = map.next_value()?;
                        }
                    }
                }

                Ok(RawAnthropicRequest {
                    model,
                    messages,
                    system,
                    max_tokens,
                    tools,
                    tool_choice,
                    thinking,
                    output_config,
                    stop_sequences,
                    temperature,
                    top_p,
                    top_k,
                    stream,
                    metadata,
                    chat_template_kwargs,
                    extra_params,
                    fwe_slot,
                })
            }
        }
        deserializer.deserialize_map(RawAnthropicVisitor)
    }
}

fn find_member<'a>(members: &'a [(String, ChatJson)], name: &str) -> Option<&'a ChatJson> {
    members.iter().find(|(k, _)| k == name).map(|(_, v)| v)
}

fn opt_string_field(value: Option<&ChatJson>, field: &str) -> Result<Option<String>, String> {
    match value {
        None | Some(ChatJson::Null) => Ok(None),
        Some(ChatJson::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(format!("`{field}` must be a string")),
    }
}

fn opt_bool_field(value: Option<&ChatJson>, field: &str) -> Result<Option<bool>, String> {
    match value {
        None | Some(ChatJson::Null) => Ok(None),
        Some(ChatJson::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!("`{field}` must be a boolean")),
    }
}

fn opt_f32_field(value: Option<&ChatJson>, field: &str) -> Result<Option<f32>, String> {
    match value {
        None | Some(ChatJson::Null) => Ok(None),
        Some(ChatJson::Number(n)) => {
            let raw = n
                .as_f64()
                .ok_or_else(|| format!("`{field}` must be a finite number"))?;
            let val = raw as f32;
            if !val.is_finite() {
                return Err(format!("`{field}` is outside the f32 range"));
            }
            Ok(Some(val))
        }
        Some(_) => Err(format!("`{field}` must be a number")),
    }
}

fn opt_usize_field(value: Option<&ChatJson>, field: &str) -> Result<Option<usize>, String> {
    match value {
        None | Some(ChatJson::Null) => Ok(None),
        Some(ChatJson::Number(n)) => {
            let raw = n
                .as_u64()
                .ok_or_else(|| format!("`{field}` must be a non-negative integer"))?;
            usize::try_from(raw)
                .map(Some)
                .map_err(|_| format!("`{field}` is out of range"))
        }
        Some(_) => Err(format!("`{field}` must be a non-negative integer")),
    }
}

fn opt_i64_field(value: Option<&ChatJson>, field: &str) -> Result<Option<i64>, String> {
    match value {
        None | Some(ChatJson::Null) => Ok(None),
        Some(ChatJson::Number(n)) => n
            .as_i64()
            .map(Some)
            .ok_or_else(|| format!("`{field}` must be an integer")),
        Some(_) => Err(format!("`{field}` must be an integer")),
    }
}

fn opt_i32_field(value: Option<&ChatJson>, field: &str) -> Result<Option<i32>, String> {
    let Some(raw) = opt_i64_field(value, field)? else {
        return Ok(None);
    };
    i32::try_from(raw)
        .map(Some)
        .map_err(|_| format!("`{field}` is out of range"))
}

fn opt_u64_field(value: Option<&ChatJson>, field: &str) -> Result<Option<u64>, String> {
    match value {
        None | Some(ChatJson::Null) => Ok(None),
        Some(ChatJson::Number(n)) => n
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("`{field}` must be a non-negative integer")),
        Some(_) => Err(format!("`{field}` must be a non-negative integer")),
    }
}

fn chat_json_to_ordered(value: &ChatJson) -> Result<OrderedJson, String> {
    match value {
        ChatJson::Null => Ok(OrderedJson::Null),
        ChatJson::Bool(b) => Ok(OrderedJson::Bool(*b)),
        ChatJson::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(OrderedJson::Int(i))
            } else if let Some(u) = n.as_u64() {
                Ok(OrderedJson::Uint(u))
            } else if let Some(f) = n.as_f64() {
                Ok(OrderedJson::Float(f))
            } else {
                Err("unsupported JSON number in schema".to_owned())
            }
        }
        ChatJson::String(s) => Ok(OrderedJson::String(Arc::from(s.as_str()))),
        ChatJson::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(chat_json_to_ordered(item)?);
            }
            Ok(OrderedJson::Array(Arc::new(out)))
        }
        ChatJson::Object(entries) => {
            let mut out = Vec::with_capacity(entries.len());
            for (k, v) in entries {
                out.push((k.clone(), chat_json_to_ordered(v)?));
            }
            Ok(OrderedJson::Object(Arc::new(out)))
        }
    }
}

/// Normalizes an Anthropic reasoning-effort string (`low`, `medium`, `high`, `xhigh`,
/// `max`) for the active [`ChatDialect`]:
/// - `chatml` maps `"max"` onto `"xhigh"` (its highest reasoning instruction tier);
/// - `glm5-next` keeps `"max"` verbatim so `"Reasoning Effort: Max"` renders natively.
fn normalize_anthropic_effort(raw: &str, dialect_id: &str, field: &str) -> Result<String, String> {
    match raw {
        "low" | "medium" | "high" | "xhigh" => Ok(raw.to_owned()),
        "max" => {
            if dialect_id == "chatml" {
                Ok("xhigh".to_owned())
            } else {
                Ok("max".to_owned())
            }
        }
        other => Err(format!(
            "unsupported `{field}` `{other}` (expected low, medium, high, xhigh, or max)"
        )),
    }
}

fn convert_system(
    system: Option<ChatJson>,
    messages_out: &mut Vec<ChatMessage>,
) -> Result<(), String> {
    let Some(system) = system else {
        return Ok(());
    };
    let system_content = match system {
        ChatJson::Null => return Ok(()),
        ChatJson::String(mut text) => {
            normalize_anthropic_billing_header(&mut text);
            text
        }
        ChatJson::Array(blocks) => {
            let mut acc = String::new();
            for block in blocks {
                let members = block
                    .as_object()
                    .ok_or("each block in `system` must be a JSON object")?;
                let kind = find_member(members, "type")
                    .and_then(ChatJson::as_str)
                    .ok_or("each `system` block must carry a string `type`")?;
                match kind {
                    "text" => {
                        let mut piece = match find_member(members, "text") {
                            Some(ChatJson::String(s)) => s.clone(),
                            None | Some(ChatJson::Null) => String::new(),
                            Some(_) => {
                                return Err("`system` text block `text` must be a string".into());
                            }
                        };
                        normalize_anthropic_billing_header(&mut piece);
                        join_non_fusing_lines(&mut acc, &piece);
                    }
                    "image" => {
                        return Err("image input is not supported in `system` messages".into());
                    }
                    "document" => {
                        return Err("document input is not supported".into());
                    }
                    other => {
                        return Err(format!("unsupported `system` content block type `{other}`"));
                    }
                }
            }
            acc
        }
        _ => return Err("`system` must be a string or an array of content blocks".to_owned()),
    };

    messages_out.push(ChatMessage {
        role: "system".to_owned(),
        content: Some(MessageContent::Text(system_content)),
        reasoning_content: None,
        tool_calls: None,
        extra: Vec::new(),
    });
    Ok(())
}

/// Validates an Anthropic `"type": "image"` block (`{"source": {"type": "base64",
/// "media_type": "image/...", "data": "..."}}`) and converts it into a [`ContentPart::Object`]
/// ready for `chat_glm.rs` and `vision.rs`.
fn parse_anthropic_image_block(members: &[(String, ChatJson)]) -> Result<ContentPart, String> {
    let source = find_member(members, "source")
        .ok_or_else(|| "`image` block is missing required `source` object".to_owned())?;
    let extra = vec![("source".to_owned(), source.clone())];
    let _ = extract_image_payload_from_fields("image", &extra)?;
    Ok(ContentPart::Object {
        kind: Some("image".to_owned()),
        text: None,
        extra,
    })
}

fn convert_tool_result_block(members: &[(String, ChatJson)]) -> Result<ChatMessage, String> {
    let tool_use_id = opt_string_field(
        find_member(members, "tool_use_id"),
        "tool_result.tool_use_id",
    )?
    .unwrap_or_default();
    if let Some(is_err) = find_member(members, "is_error") {
        let _ = opt_bool_field(Some(is_err), "tool_result.is_error")?;
    }

    let content = match find_member(members, "content") {
        None | Some(ChatJson::Null) => MessageContent::Text(String::new()),
        Some(ChatJson::String(s)) => MessageContent::Text(s.clone()),
        Some(ChatJson::Array(sub_blocks)) => {
            let mut result_text = String::new();
            let mut content_parts = Vec::with_capacity(sub_blocks.len());
            let mut keep_parts = false;

            for sub in sub_blocks {
                let sub_members = sub
                    .as_object()
                    .ok_or("each block in `tool_result.content` must be a JSON object")?;
                let sub_type = find_member(sub_members, "type")
                    .and_then(ChatJson::as_str)
                    .ok_or("each `tool_result.content` block must carry a string `type`")?;
                match sub_type {
                    "text" => {
                        let text = opt_string_field(
                            find_member(sub_members, "text"),
                            "tool_result.content[].text",
                        )?
                        .unwrap_or_default();
                        join_non_fusing_lines(&mut result_text, &text);
                        content_parts.push(ContentPart::Object {
                            kind: Some("text".to_owned()),
                            text: Some(Some(text)),
                            extra: Vec::new(),
                        });
                    }
                    "tool_reference" => {
                        let tool_name = opt_string_field(
                            find_member(sub_members, "tool_name"),
                            "tool_reference.tool_name",
                        )?
                        .unwrap_or_default();
                        keep_parts = true;
                        content_parts.push(ContentPart::Object {
                            kind: Some("tool_reference".to_owned()),
                            text: None,
                            extra: vec![("name".to_owned(), ChatJson::String(tool_name))],
                        });
                    }
                    "image" => {
                        keep_parts = true;
                        content_parts.push(parse_anthropic_image_block(sub_members)?);
                    }
                    "document" => {
                        return Err("document input is not supported".into());
                    }
                    other => {
                        return Err(format!(
                            "unsupported `tool_result` content block type `{other}`"
                        ));
                    }
                }
            }

            if keep_parts {
                MessageContent::Parts(content_parts)
            } else {
                MessageContent::Text(result_text)
            }
        }
        Some(_) => {
            return Err(
                "`tool_result.content` must be a string or an array of content blocks".to_owned(),
            );
        }
    };

    Ok(ChatMessage {
        role: "tool".to_owned(),
        content: Some(content),
        reasoning_content: None,
        tool_calls: None,
        extra: vec![("tool_call_id".to_owned(), ChatJson::String(tool_use_id))],
    })
}

fn convert_messages(
    raw_messages: Option<ChatJson>,
    dialect_id: &str,
    messages_out: &mut Vec<ChatMessage>,
) -> Result<(), String> {
    let items = match raw_messages {
        None | Some(ChatJson::Null) => return Err("'messages' is required".to_owned()),
        Some(ChatJson::Array(items)) => items,
        Some(_) => return Err("'messages' must be an array".to_owned()),
    };

    let mut still_leading_system = messages_out.iter().all(|m| m.role == "system");

    for item in items {
        let members = item
            .as_object()
            .ok_or("each entry in `messages` must be a JSON object")?;
        let raw_role = find_member(members, "role")
            .and_then(ChatJson::as_str)
            .ok_or("each message must carry a string `role`")?;
        let role = match raw_role {
            "user" | "assistant" => {
                still_leading_system = false;
                raw_role.to_owned()
            }
            "system" => {
                if !still_leading_system && dialect_id == "chatml" {
                    // `chatml` forbids non-leading `system` messages, whereas newer Claude
                    // Code betas append mid-turn `role: "system"` environment reminders after
                    // the opening user message; mapping non-leading `system` messages to
                    // `user` on `chatml` keeps multi-turn prefixes stable while `glm5-next`
                    // renders `<|system|>` natively at any position.
                    "user".to_owned()
                } else {
                    "system".to_owned()
                }
            }
            "developer" if dialect_id == "chatml" => {
                if !still_leading_system {
                    "user".to_owned()
                } else {
                    "developer".to_owned()
                }
            }
            other => return Err(format!("unsupported message role `{other}`")),
        };

        let Some(content_val) = find_member(members, "content") else {
            if role == "assistant" {
                continue;
            }
            messages_out.push(ChatMessage {
                role,
                content: Some(MessageContent::Text(String::new())),
                reasoning_content: None,
                tool_calls: None,
                extra: Vec::new(),
            });
            continue;
        };

        match content_val {
            ChatJson::Null => {
                if role == "assistant" {
                    continue;
                }
                messages_out.push(ChatMessage {
                    role,
                    content: Some(MessageContent::Text(String::new())),
                    reasoning_content: None,
                    tool_calls: None,
                    extra: Vec::new(),
                });
            }
            ChatJson::String(s) => {
                messages_out.push(ChatMessage {
                    role,
                    content: Some(MessageContent::Text(s.clone())),
                    reasoning_content: None,
                    tool_calls: None,
                    extra: Vec::new(),
                });
            }
            ChatJson::Array(blocks) => {
                let mut content_parts: Vec<ContentPart> = Vec::new();
                let mut has_image_parts = false;
                let mut reasoning_content = String::new();
                let mut tool_calls: Vec<IncomingToolCall> = Vec::new();
                let mut tool_results: Vec<ChatMessage> = Vec::new();

                for block in blocks {
                    let block_members = block
                        .as_object()
                        .ok_or("each block in message `content` must be a JSON object")?;
                    let block_type = find_member(block_members, "type")
                        .and_then(ChatJson::as_str)
                        .ok_or("each message `content` block must carry a string `type`")?;
                    match block_type {
                        "text" => {
                            let text = opt_string_field(
                                find_member(block_members, "text"),
                                "content[].text",
                            )?
                            .unwrap_or_default();
                            content_parts.push(ContentPart::Object {
                                kind: Some("text".to_owned()),
                                text: Some(Some(text)),
                                extra: Vec::new(),
                            });
                        }
                        "thinking" => {
                            let thinking = opt_string_field(
                                find_member(block_members, "thinking"),
                                "content[].thinking",
                            )?
                            .unwrap_or_default();
                            reasoning_content.push_str(&thinking);
                        }
                        "redacted_thinking" => {}
                        "tool_use" => {
                            let id =
                                opt_string_field(find_member(block_members, "id"), "tool_use.id")?
                                    .unwrap_or_default();
                            let name = opt_string_field(
                                find_member(block_members, "name"),
                                "tool_use.name",
                            )?
                            .filter(|s| !s.trim().is_empty())
                            .ok_or("`tool_use.name` must be a non-empty string")?;
                            let input_json = match find_member(block_members, "input") {
                                None | Some(ChatJson::Null) => ChatJson::Object(Vec::new()),
                                Some(obj @ ChatJson::Object(_)) => obj.clone(),
                                Some(_) => {
                                    return Err("`tool_use.input` must be a JSON object".to_owned());
                                }
                            };
                            let mut args_compact = String::new();
                            input_json.write_compact_json(&mut args_compact);
                            tool_calls.push(IncomingToolCall {
                                function: Some(IncomingFunctionCall {
                                    name,
                                    arguments: Some(ChatJson::String(args_compact)),
                                }),
                                name: None,
                                arguments: None,
                                extra: vec![
                                    ("id".to_owned(), ChatJson::String(id)),
                                    ("type".to_owned(), ChatJson::String("function".to_owned())),
                                ],
                            });
                        }
                        "tool_result" => {
                            tool_results.push(convert_tool_result_block(block_members)?);
                        }
                        "image" => {
                            if raw_role != "user" {
                                return Err(format!(
                                    "image input is not supported in `{raw_role}` messages"
                                ));
                            }
                            has_image_parts = true;
                            content_parts.push(parse_anthropic_image_block(block_members)?);
                        }
                        "document" => {
                            return Err("document input is not supported".into());
                        }
                        other => {
                            return Err(format!(
                                "unsupported message `content` block type `{other}`"
                            ));
                        }
                    }
                }

                let has_tool_calls = !tool_calls.is_empty();
                let has_reasoning = !reasoning_content.is_empty();
                if !content_parts.is_empty() || has_tool_calls || has_reasoning {
                    let msg_content = if !has_image_parts && content_parts.len() == 1 {
                        match content_parts.remove(0) {
                            ContentPart::Object {
                                text: Some(Some(t)),
                                ..
                            } => Some(MessageContent::Text(t)),
                            other => Some(MessageContent::Parts(vec![other])),
                        }
                    } else if !content_parts.is_empty() {
                        Some(MessageContent::Parts(content_parts))
                    } else {
                        Some(MessageContent::Text(String::new()))
                    };
                    messages_out.push(ChatMessage {
                        role: role.clone(),
                        content: msg_content,
                        reasoning_content: has_reasoning.then_some(reasoning_content),
                        tool_calls: has_tool_calls.then_some(tool_calls),
                        extra: Vec::new(),
                    });
                }

                messages_out.extend(tool_results);
            }
            _ => {
                return Err(
                    "message `content` must be a string or an array of content blocks".to_owned(),
                );
            }
        }
    }
    Ok(())
}

fn convert_tools(raw_tools: Option<ChatJson>) -> Result<Option<Vec<ChatJson>>, String> {
    let Some(raw_tools) = raw_tools else {
        return Ok(None);
    };
    let items = match raw_tools {
        ChatJson::Null => return Ok(None),
        ChatJson::Array(items) => items,
        _ => return Err("`tools` must be an array".to_owned()),
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let members = item
            .as_object()
            .ok_or("each entry in `tools` must be a JSON object")?;
        if let Some(kind) = find_member(members, "type") {
            let _ = opt_string_field(Some(kind), "tools[].type")?;
        }
        let name = opt_string_field(find_member(members, "name"), "tools[].name")?
            .filter(|s| !s.trim().is_empty())
            .ok_or("`tools[].name` must be a non-empty string")?;
        let description =
            opt_string_field(find_member(members, "description"), "tools[].description")?
                .unwrap_or_default();
        let parameters = match find_member(members, "input_schema") {
            None | Some(ChatJson::Null) => ChatJson::Object(Vec::new()),
            Some(obj @ ChatJson::Object(_)) => obj.clone(),
            Some(_) => return Err("`tools[].input_schema` must be a JSON object".to_owned()),
        };
        let defer_loading = opt_bool_field(
            find_member(members, "defer_loading"),
            "tools[].defer_loading",
        )?;

        let mut fn_members = vec![
            ("name".to_owned(), ChatJson::String(name)),
            ("description".to_owned(), ChatJson::String(description)),
            ("parameters".to_owned(), parameters),
        ];
        if defer_loading == Some(true) {
            fn_members.push(("defer_loading".to_owned(), ChatJson::Bool(true)));
        }
        out.push(ChatJson::Object(vec![
            ("type".to_owned(), ChatJson::String("function".to_owned())),
            ("function".to_owned(), ChatJson::Object(fn_members)),
        ]));
    }
    Ok(Some(out))
}

fn convert_tool_choice(raw_tc: Option<ChatJson>) -> Result<(Option<Value>, Option<bool>), String> {
    let Some(raw_tc) = raw_tc else {
        return Ok((None, None));
    };
    let members = match raw_tc {
        ChatJson::Null => return Ok((None, None)),
        ChatJson::Object(ref members) => members.as_slice(),
        _ => return Err("`tool_choice` must be a JSON object".to_owned()),
    };
    let kind = opt_string_field(find_member(members, "type"), "tool_choice.type")?
        .ok_or("`tool_choice.type` is required")?;
    let disable_parallel = opt_bool_field(
        find_member(members, "disable_parallel_tool_use"),
        "tool_choice.disable_parallel_tool_use",
    )?;
    let parallel_tool_calls = disable_parallel.map(|disable| !disable);
    let choice = match kind.as_str() {
        "auto" => Value::String("auto".to_owned()),
        "any" => Value::String("required".to_owned()),
        "none" => Value::String("none".to_owned()),
        "tool" => {
            let name = opt_string_field(find_member(members, "name"), "tool_choice.name")?
                .filter(|s| !s.trim().is_empty())
                .ok_or("`tool_choice.name` must be a non-empty string when `type` is \"tool\"")?;
            json!({
                "type": "function",
                "function": { "name": name },
            })
        }
        other => {
            return Err(format!(
                "invalid `tool_choice.type` `{other}` (expected \"auto\", \"any\", \"tool\", or \"none\")"
            ));
        }
    };
    Ok((Some(choice), parallel_tool_calls))
}

fn parse_chat_template_kwargs(raw: &ChatJson) -> Result<ChatTemplateKwargs, String> {
    serde_json::from_value::<ChatTemplateKwargs>(raw.to_serde_value())
        .map_err(|err| format!("invalid `chat_template_kwargs`: {err}"))
}

fn parse_slot_pin_request(raw: &ChatJson) -> Result<SlotPinRequest, String> {
    serde_json::from_value::<SlotPinRequest>(raw.to_serde_value())
        .map_err(|err| format!("invalid `fwe_slot`: {err}"))
}

fn parse_stop_override(value: &ChatJson, field: &str) -> Result<Option<StopParam>, String> {
    match value {
        ChatJson::Null => Ok(None),
        ChatJson::String(s) => Ok(Some(StopParam::Single(s.clone()))),
        ChatJson::Array(items) => {
            let mut seqs = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    ChatJson::String(s) => seqs.push(s.clone()),
                    _ => return Err(format!("`{field}` entries must be strings")),
                }
            }
            Ok(Some(StopParam::Multiple(seqs)))
        }
        _ => Err(format!("`{field}` must be a string or an array of strings")),
    }
}

fn parse_positive_max_tokens(value: &ChatJson, field: &str) -> Result<Option<usize>, String> {
    match opt_i64_field(Some(value), field)? {
        None => Ok(None),
        Some(n) if n < 1 => Err(format!("{field} must be >= 1")),
        Some(n) => usize::try_from(n)
            .map(Some)
            .map_err(|_| format!("`{field}` is out of range")),
    }
}

fn apply_extra_params(
    req: &mut ChatCompletionRequest,
    extra: &[(String, ChatJson)],
    dialect_id: &str,
) -> Result<(), String> {
    for (k, v) in extra {
        match k.as_str() {
            "temperature" => {
                if let Some(val) = opt_f32_field(Some(v), "extra_params.temperature")? {
                    req.temperature = Some(val);
                }
            }
            "top_p" => {
                if let Some(val) = opt_f32_field(Some(v), "extra_params.top_p")? {
                    req.top_p = Some(val);
                }
            }
            "top_k" => {
                if let Some(val) = opt_usize_field(Some(v), "extra_params.top_k")? {
                    req.top_k = Some(val);
                }
            }
            "max_tokens" => {
                if let Some(val) = parse_positive_max_tokens(v, "extra_params.max_tokens")? {
                    req.max_tokens = Some(val);
                }
            }
            "max_completion_tokens" => {
                if let Some(val) =
                    parse_positive_max_tokens(v, "extra_params.max_completion_tokens")?
                {
                    req.max_completion_tokens = Some(val);
                }
            }
            "stop" => {
                if let Some(stop) = parse_stop_override(v, "extra_params.stop")? {
                    req.stop = Some(stop);
                }
            }
            "stop_sequences" => {
                if let Some(stop) = parse_stop_override(v, "extra_params.stop_sequences")? {
                    req.stop = Some(stop);
                }
            }
            "seed" => {
                if let Some(seed) = opt_u64_field(Some(v), "extra_params.seed")? {
                    req.seed = Some(seed);
                }
            }
            "min_p" => {
                if let Some(val) = opt_f32_field(Some(v), "extra_params.min_p")? {
                    req.min_p = Some(val);
                }
            }
            "repeat_penalty" => {
                if let Some(val) = opt_f32_field(Some(v), "extra_params.repeat_penalty")? {
                    req.repeat_penalty = Some(val);
                }
            }
            "repeat_last_n" => {
                if let Some(val) = opt_i64_field(Some(v), "extra_params.repeat_last_n")? {
                    req.repeat_last_n = Some(val);
                }
            }
            "frequency_penalty" => {
                if let Some(val) = opt_f32_field(Some(v), "extra_params.frequency_penalty")? {
                    req.frequency_penalty = Some(val);
                }
            }
            "presence_penalty" => {
                if let Some(val) = opt_f32_field(Some(v), "extra_params.presence_penalty")? {
                    req.presence_penalty = Some(val);
                }
            }
            "logit_bias" => match v {
                ChatJson::Null => {}
                other => req.logit_bias = Some(other.to_serde_value()),
            },
            "grammar" => {
                req.grammar = opt_string_field(Some(v), "extra_params.grammar")?;
            }
            "json_schema" => match v {
                ChatJson::Null => {}
                other => req.json_schema = Some(chat_json_to_ordered(other)?),
            },
            "response_format" => match v {
                ChatJson::Null => {}
                other => req.response_format = Some(chat_json_to_ordered(other)?),
            },
            "thinking_budget_tokens" => {
                if let Some(val) = opt_i32_field(Some(v), "extra_params.thinking_budget_tokens")? {
                    req.thinking_budget_tokens = Some(val);
                }
            }
            "reasoning_budget_tokens" => {
                if let Some(val) = opt_i32_field(Some(v), "extra_params.reasoning_budget_tokens")? {
                    req.reasoning_budget_tokens = Some(val);
                }
            }
            "reasoning_budget_message" => {
                if let Some(val) =
                    opt_string_field(Some(v), "extra_params.reasoning_budget_message")?
                {
                    req.reasoning_budget_message = Some(val);
                }
            }
            "parallel_tool_calls" => {
                if let Some(val) = opt_bool_field(Some(v), "extra_params.parallel_tool_calls")? {
                    req.parallel_tool_calls = Some(val);
                }
            }
            "enable_thinking" => {
                if let Some(val) = opt_bool_field(Some(v), "extra_params.enable_thinking")? {
                    req.enable_thinking = Some(val);
                }
            }
            "clear_thinking" => {
                if let Some(val) = opt_bool_field(Some(v), "extra_params.clear_thinking")? {
                    req.clear_thinking = Some(val);
                }
            }
            "reasoning_effort" => {
                if let Some(val) = opt_string_field(Some(v), "extra_params.reasoning_effort")?
                    && !val.is_empty()
                {
                    req.reasoning_effort = Some(normalize_anthropic_effort(
                        &val,
                        dialect_id,
                        "extra_params.reasoning_effort",
                    )?);
                }
            }
            "add_generation_prompt" => {
                if let Some(val) = opt_bool_field(Some(v), "extra_params.add_generation_prompt")? {
                    req.add_generation_prompt = Some(val);
                }
            }
            "timings_per_token" => {
                if let Some(val) = opt_bool_field(Some(v), "extra_params.timings_per_token")? {
                    req.timings_per_token = Some(val);
                }
            }
            "chat_template_kwargs" => match v {
                ChatJson::Null => {}
                other => req.chat_template_kwargs = Some(parse_chat_template_kwargs(other)?),
            },
            other => {
                return Err(format!("unknown `extra_params` field `{other}`"));
            }
        }
    }
    Ok(())
}

/// Converts a raw HTTP request body on `/v1/messages` or `/v1/messages/count_tokens` into a
/// validated [`ChatCompletionRequest`].
pub(super) fn parse_anthropic_request(
    body: &[u8],
    dialect_id: &str,
) -> Result<ChatCompletionRequest, String> {
    let raw: RawAnthropicRequest =
        serde_json::from_slice(body).map_err(|err| format!("invalid JSON request: {err}"))?;

    let model = opt_string_field(raw.model.as_ref(), "model")?;
    let max_tokens = match opt_i64_field(raw.max_tokens.as_ref(), "max_tokens")? {
        None => None,
        Some(n) if n < 1 => return Err("max_tokens must be >= 1".to_owned()),
        Some(n) => Some(usize::try_from(n).map_err(|_| "`max_tokens` is out of range")?),
    };
    let temperature = opt_f32_field(raw.temperature.as_ref(), "temperature")?;
    let top_p = opt_f32_field(raw.top_p.as_ref(), "top_p")?;
    let top_k = opt_usize_field(raw.top_k.as_ref(), "top_k")?;
    let stream = opt_bool_field(raw.stream.as_ref(), "stream")?.unwrap_or(false);

    if let Some(ref meta) = raw.metadata
        && !matches!(meta, ChatJson::Null)
    {
        let members = meta.as_object().ok_or("`metadata` must be a JSON object")?;
        if let Some(uid) = find_member(members, "user_id") {
            let _ = opt_string_field(Some(uid), "metadata.user_id")?;
        }
    }

    let stop = match raw.stop_sequences {
        None | Some(ChatJson::Null) => None,
        Some(ChatJson::Array(items)) => {
            let mut seqs = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    ChatJson::String(s) => seqs.push(s),
                    _ => return Err("`stop_sequences` entries must be strings".to_owned()),
                }
            }
            Some(StopParam::Multiple(seqs))
        }
        Some(_) => return Err("`stop_sequences` must be an array of strings".to_owned()),
    };

    let chat_template_kwargs = match raw.chat_template_kwargs.as_ref() {
        None | Some(ChatJson::Null) => None,
        Some(val) => Some(parse_chat_template_kwargs(val)?),
    };
    let fwe_slot = match raw.fwe_slot.as_ref() {
        None | Some(ChatJson::Null) => None,
        Some(val) => Some(parse_slot_pin_request(val)?),
    };

    let mut messages = Vec::new();
    convert_system(raw.system, &mut messages)?;
    convert_messages(raw.messages, dialect_id, &mut messages)?;
    let tools = convert_tools(raw.tools)?;
    let (tool_choice, parallel_tool_calls) = convert_tool_choice(raw.tool_choice)?;

    // Parse `output_config` first so `thinking: {"type": "adaptive"}` can fall back to
    // `output_config.effort` when `thinking.effort` is omitted.
    let mut output_effort: Option<String> = None;
    let mut output_schema: Option<OrderedJson> = None;
    if let Some(ref oc) = raw.output_config
        && !matches!(oc, ChatJson::Null)
    {
        let members = oc
            .as_object()
            .ok_or("`output_config` must be a JSON object")?;
        if let Some(eff) = opt_string_field(find_member(members, "effort"), "output_config.effort")?
            && !eff.is_empty()
        {
            output_effort = Some(normalize_anthropic_effort(
                &eff,
                dialect_id,
                "output_config.effort",
            )?);
        }
        if let Some(fmt_val) = find_member(members, "format")
            && !matches!(fmt_val, ChatJson::Null)
        {
            let fmt_members = fmt_val
                .as_object()
                .ok_or("`output_config.format` must be a JSON object")?;
            let fmt_type = opt_string_field(
                find_member(fmt_members, "type"),
                "output_config.format.type",
            )?
            .ok_or("`output_config.format.type` is required")?;
            match fmt_type.as_str() {
                "text" => {}
                "json_schema" => {
                    let schema = find_member(fmt_members, "schema")
                        .ok_or("`output_config.format.schema` is required for `json_schema`")?;
                    if !matches!(schema, ChatJson::Object(_)) {
                        return Err("`output_config.format.schema` must be a JSON object".into());
                    }
                    output_schema = Some(chat_json_to_ordered(schema)?);
                }
                other => {
                    return Err(format!(
                        "unsupported `output_config.format.type` `{other}` (expected \"text\" or \"json_schema\")"
                    ));
                }
            }
        }
    }

    let mut enable_thinking: Option<bool> = None;
    let mut thinking_budget_tokens: Option<i32> = None;
    let mut reasoning_effort: Option<String> = None;

    if let Some(ref th) = raw.thinking
        && !matches!(th, ChatJson::Null)
    {
        let members = th.as_object().ok_or("`thinking` must be a JSON object")?;
        let th_type = opt_string_field(find_member(members, "type"), "thinking.type")?
            .ok_or("`thinking.type` is required")?;
        if let Some(disp) = find_member(members, "display") {
            let _ = opt_string_field(Some(disp), "thinking.display")?;
        }
        match th_type.as_str() {
            "enabled" => {
                let budget = opt_i32_field(
                    find_member(members, "budget_tokens"),
                    "thinking.budget_tokens",
                )?
                .unwrap_or(ANTHROPIC_DEFAULT_THINKING_BUDGET);
                if budget < 0 {
                    return Err("`thinking.budget_tokens` must be >= 0".to_owned());
                }
                enable_thinking = Some(true);
                thinking_budget_tokens = Some(budget);
            }
            "adaptive" => {
                if let Some(budget) = opt_i32_field(
                    find_member(members, "budget_tokens"),
                    "thinking.budget_tokens",
                )? {
                    if budget < 0 {
                        return Err("`thinking.budget_tokens` must be >= 0".to_owned());
                    }
                    thinking_budget_tokens = Some(budget);
                }
                let th_effort =
                    opt_string_field(find_member(members, "effort"), "thinking.effort")?
                        .filter(|s| !s.is_empty());
                let resolved_effort = match th_effort {
                    Some(eff) => normalize_anthropic_effort(&eff, dialect_id, "thinking.effort")?,
                    None => output_effort.clone().unwrap_or_else(|| "high".to_owned()),
                };
                enable_thinking = Some(true);
                reasoning_effort = Some(resolved_effort);
            }
            "disabled" => {
                if find_member(members, "budget_tokens")
                    .is_some_and(|v| !matches!(v, ChatJson::Null))
                {
                    return Err(
                        "`thinking.budget_tokens` cannot be set when `thinking.type` is \"disabled\""
                            .to_owned(),
                    );
                }
                enable_thinking = Some(false);
                thinking_budget_tokens = Some(0);
            }
            other => {
                return Err(format!(
                    "unsupported `thinking.type` `{other}` (expected \"enabled\", \"adaptive\", or \"disabled\")"
                ));
            }
        }
    }

    if reasoning_effort.is_none() {
        reasoning_effort = output_effort;
    }

    let mut req = ChatCompletionRequest {
        model,
        messages,
        tools,
        temperature,
        top_p,
        top_k,
        min_p: None,
        repeat_penalty: None,
        repeat_last_n: None,
        frequency_penalty: None,
        presence_penalty: None,
        logit_bias: None,
        max_tokens,
        max_completion_tokens: None,
        thinking_budget_tokens,
        reasoning_budget_tokens: None,
        reasoning_budget_message: None,
        tool_choice,
        parallel_tool_calls,
        stream,
        stream_options: None,
        timings_per_token: None,
        stop,
        seed: None,
        reasoning_effort,
        enable_thinking,
        clear_thinking: None,
        chat_template_kwargs,
        add_generation_prompt: None,
        fwe_slot,
        grammar: None,
        json_schema: output_schema,
        response_format: None,
    };

    if let Some(ref extra_val) = raw.extra_params
        && !matches!(extra_val, ChatJson::Null)
    {
        let extra_members = extra_val
            .as_object()
            .ok_or("`extra_params` must be a JSON object")?;
        if req.json_schema.is_some()
            && (find_member(extra_members, "json_schema")
                .is_some_and(|v| !matches!(v, ChatJson::Null))
                || find_member(extra_members, "response_format")
                    .is_some_and(|v| !matches!(v, ChatJson::Null)))
        {
            return Err(
                "cannot specify both `output_config.format` and `extra_params` schema".to_owned(),
            );
        }
        apply_extra_params(&mut req, extra_members, dialect_id)?;
    }

    Ok(req)
}

/// Computes Anthropic `(cache_read_input_tokens, cache_creation_input_tokens, input_tokens)`
/// from total prompt length, reused prefix cache tokens, and newly prefilled prompt tokens.
fn anthropic_input_usage(
    prompt_len: usize,
    cache_n: usize,
    prefilled_n: usize,
) -> (usize, usize, usize) {
    let uncached = prompt_len.saturating_sub(cache_n);
    let cache_creation = prefilled_n.min(uncached);
    let plain_input = uncached - cache_creation;
    (cache_n, cache_creation, plain_input)
}

/// Resolves Anthropic `(stop_reason, stop_sequence)` from a completed generation outcome.
fn anthropic_stop_info(outcome: &GenerationOutcome) -> (&'static str, Option<&str>) {
    if !outcome.tool_calls.is_empty() {
        ("tool_use", outcome.matched_stop.as_deref())
    } else if let Some(seq) = outcome.matched_stop.as_deref() {
        ("stop_sequence", Some(seq))
    } else if outcome.hit_stop_or_eos {
        ("end_turn", None)
    } else {
        ("max_tokens", None)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpenBlockKind {
    Thinking,
    Text,
}

fn close_open_block(
    stream: &mut TcpStream,
    open_block: &mut Option<(usize, OpenBlockKind)>,
) -> bool {
    let Some((idx, kind)) = open_block.take() else {
        return true;
    };
    if kind == OpenBlockKind::Thinking
        && write_anthropic_sse_event(
            stream,
            "content_block_delta",
            &json!({
                "type": "content_block_delta",
                "index": idx,
                "delta": {
                    "type": "signature_delta",
                    "signature": "",
                },
            }),
        )
        .is_err()
    {
        return false;
    }
    write_anthropic_sse_event(
        stream,
        "content_block_stop",
        &json!({
            "type": "content_block_stop",
            "index": idx,
        }),
    )
    .is_ok()
}

fn write_message_start_sse(
    stream: &mut TcpStream,
    msg_id: &str,
    model: &str,
    prompt_len: usize,
    cache_n: usize,
    prefilled_n: usize,
) -> bool {
    let (cache_read, cache_creation, plain_input) =
        anthropic_input_usage(prompt_len, cache_n, prefilled_n);
    write_sse_headers(stream).is_ok()
        && write_anthropic_sse_event(
            stream,
            "message_start",
            &json!({
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": model,
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": {
                        "cache_read_input_tokens": cache_read,
                        "cache_creation_input_tokens": cache_creation,
                        "input_tokens": plain_input,
                        "output_tokens": 0,
                    },
                },
            }),
        )
        .is_ok()
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicContentBlockOut<'a> {
    Thinking {
        thinking: &'a str,
        signature: &'static str,
    },
    Text {
        text: &'a str,
    },
    ToolUse {
        id: &'a str,
        name: &'a str,
        input: ChatJson,
    },
}

#[derive(Serialize)]
struct AnthropicUsageOut {
    cache_read_input_tokens: usize,
    cache_creation_input_tokens: usize,
    input_tokens: usize,
    output_tokens: usize,
}

#[derive(Serialize)]
struct AnthropicMessageResponse<'a> {
    id: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    content: Vec<AnthropicContentBlockOut<'a>>,
    model: &'a str,
    stop_reason: &'static str,
    stop_sequence: Option<&'a str>,
    usage: AnthropicUsageOut,
    timings: &'a super::slot::TimingsOut,
}

/// Parses `ToolCallOut.function.arguments` into an order-preserving [`ChatJson::Object`]
/// for non-streaming `tool_use.input`, falling back to `{}` if malformed or non-object.
fn parse_tool_use_output_input(arguments: &str) -> ChatJson {
    match ChatJson::parse(arguments) {
        Ok(obj @ ChatJson::Object(_)) => obj,
        _ => ChatJson::Object(Vec::new()),
    }
}

/// Handles `POST /v1/messages/count_tokens`.
pub(super) fn handle_anthropic_count_tokens(
    state: &SharedState,
    req: &HttpRequest,
    stream: &mut TcpStream,
) {
    let parsed = match parse_anthropic_request(req.body(), state.dialect.id()) {
        Ok(r) => r,
        Err(msg) => {
            write_anthropic_invalid_request(stream, msg);
            return;
        }
    };
    if let Err(msg) = validate_request_media(&parsed.messages, state.vision.is_some()) {
        write_anthropic_invalid_request(stream, msg);
        return;
    }
    let rendered = match state.dialect.render_allowing_empty(&parsed) {
        Ok(r) => r,
        Err(msg) => {
            write_anthropic_invalid_request(stream, msg);
            return;
        }
    };
    if let Err(msg) = prepare_chat_job_spec(
        state,
        &parsed,
        &rendered,
        Vec::new(),
        None,
        None,
        ANTHROPIC_DEFAULT_MAX_TOKENS,
        0,
    ) {
        write_anthropic_invalid_request(stream, msg);
        return;
    }
    let prompt_len = if rendered.emitted_images.is_empty() {
        let (prompt_tokens, _) = rendered.encode_with_message_boundaries(&state.tokenizer);
        prompt_tokens.len()
    } else {
        let Some(vision) = state.vision.as_ref() else {
            write_anthropic_invalid_request(
                stream,
                "image input requires a server started with --mmproj",
            );
            return;
        };
        let payloads = match extract_emitted_image_payloads(&rendered.emitted_images) {
            Ok(p) => p,
            Err(msg) => {
                write_anthropic_invalid_request(stream, msg);
                return;
            }
        };
        let plans = match vision.plan_only(&payloads) {
            Ok(p) => p,
            Err(msg) => {
                write_anthropic_invalid_request(stream, msg);
                return;
            }
        };
        let image_token_id = resolve_image_token_id(&state.tokenizer);
        match encode_rendered_prompt_with_images(
            &rendered,
            &state.tokenizer,
            &plans,
            image_token_id,
        ) {
            Ok(encoded) => encoded.tokens.len(),
            Err(msg) => {
                write_anthropic_invalid_request(stream, msg);
                return;
            }
        }
    };
    let _ = write_json_response(stream, 200, "OK", &json!({ "input_tokens": prompt_len }));
}

/// Handles `POST /v1/messages`.
pub(super) fn handle_anthropic_messages(
    state: &SharedState,
    req: &HttpRequest,
    client_priority: super::sched::ClassPriority,
    stream: &mut TcpStream,
) {
    let parsed = match parse_anthropic_request(req.body(), state.dialect.id()) {
        Ok(r) => r,
        Err(msg) => {
            write_anthropic_invalid_request(stream, msg);
            return;
        }
    };
    if let Err(msg) = validate_request_media(&parsed.messages, state.vision.is_some()) {
        write_anthropic_invalid_request(stream, msg);
        return;
    }
    let pin = match slot_pin(state, parsed.fwe_slot.as_ref()) {
        Ok(pin) => pin,
        Err((status, reason, mut body)) => {
            if let Some(obj) = body.as_object_mut() {
                obj.insert("type".to_owned(), Value::String("error".to_owned()));
            }
            let _ = write_json_response(stream, status, reason, &body);
            return;
        }
    };

    let rendered = match state.dialect.render_allowing_empty(&parsed) {
        Ok(r) => r,
        Err(msg) => {
            write_anthropic_invalid_request(stream, msg);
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
        ANTHROPIC_DEFAULT_MAX_TOKENS,
        req_seq,
    ) {
        Ok(spec) => spec,
        Err(msg) => {
            write_anthropic_invalid_request(stream, msg);
            return;
        }
    };
    let image_token_id = resolve_image_token_id(&state.tokenizer);
    let (prompt_tokens, image_spans, image_embeddings) = if rendered.emitted_images.is_empty() {
        let (tokens, _) = rendered.encode_with_message_boundaries(&state.tokenizer);
        (tokens, Vec::new(), None)
    } else {
        let Some(vision) = state.vision.as_ref() else {
            write_anthropic_invalid_request(
                stream,
                "image input requires a server started with --mmproj",
            );
            return;
        };
        let payloads = match extract_emitted_image_payloads(&rendered.emitted_images) {
            Ok(p) => p,
            Err(msg) => {
                write_anthropic_invalid_request(stream, msg);
                return;
            }
        };
        let prepared = match vision.encode_images(&payloads) {
            Ok(p) => p,
            Err(msg) => {
                write_anthropic_invalid_request(stream, msg);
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
                write_anthropic_invalid_request(stream, msg);
                return;
            }
        };
        (
            encoded.tokens,
            encoded.image_spans,
            Some((prepared.embeddings, prepared.hidden, image_token_id)),
        )
    };
    let prompt_len = prompt_tokens.len();
    if prompt_len == 0 || prompt_len >= state.cfg.slot.max_seq_len {
        write_anthropic_invalid_request(
            stream,
            format!(
                "prompt token count {prompt_len} outside valid range 1..{}",
                state.cfg.slot.max_seq_len
            ),
        );
        return;
    }
    spec.set_prompt_tokens(prompt_tokens);
    spec.set_prompt_images(image_spans, image_embeddings);
    spec.set_priority(client_priority);

    let response_model = parsed
        .model
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(&state.cfg.model_alias);
    let msg_id = format!("msg_fwe_{req_seq}");
    let is_stream = parsed.stream;

    let EnqueuedJob {
        events: event_rx,
        cancel,
    } = match enqueue_inference_job(state, spec) {
        Ok(job) => job,
        Err((status, reason, msg)) => {
            let err_type = if status == 503 {
                "overloaded_error"
            } else {
                "api_error"
            };
            write_anthropic_error(stream, status, reason, err_type, msg);
            return;
        }
    };

    let mut reasoning_acc = String::new();
    let mut content_acc = String::new();
    let mut stream_headers_sent = false;
    let mut client_disconnected = false;
    let mut next_block_index = 0usize;
    let mut open_block: Option<(usize, OpenBlockKind)> = None;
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
                        if !write_message_start_sse(
                            stream,
                            &msg_id,
                            response_model,
                            prompt_len,
                            delta_timings.cache_n,
                            delta_timings.prompt_n,
                        ) {
                            client_disconnected = true;
                            cancel.store(true, Ordering::Release);
                            break;
                        }
                        stream_headers_sent = true;
                    }

                    let mut write_ok = true;
                    if !reasoning.is_empty() {
                        if open_block.is_some_and(|(_, k)| k != OpenBlockKind::Thinking) {
                            write_ok = close_open_block(stream, &mut open_block);
                        }
                        let idx = if let Some((idx, OpenBlockKind::Thinking)) = open_block {
                            idx
                        } else {
                            let idx = next_block_index;
                            next_block_index += 1;
                            if write_ok {
                                write_ok = write_anthropic_sse_event(
                                    stream,
                                    "content_block_start",
                                    &json!({
                                        "type": "content_block_start",
                                        "index": idx,
                                        "content_block": {
                                            "type": "thinking",
                                            "thinking": "",
                                        },
                                    }),
                                )
                                .is_ok();
                            }
                            open_block = Some((idx, OpenBlockKind::Thinking));
                            idx
                        };
                        if write_ok {
                            write_ok = write_anthropic_sse_event(
                                stream,
                                "content_block_delta",
                                &json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {
                                        "type": "thinking_delta",
                                        "thinking": reasoning,
                                    },
                                }),
                            )
                            .is_ok();
                        }
                    }

                    if write_ok && !content.is_empty() {
                        if open_block.is_some_and(|(_, k)| k != OpenBlockKind::Text) {
                            write_ok = close_open_block(stream, &mut open_block);
                        }
                        let idx = if let Some((idx, OpenBlockKind::Text)) = open_block {
                            idx
                        } else {
                            let idx = next_block_index;
                            next_block_index += 1;
                            if write_ok {
                                write_ok = write_anthropic_sse_event(
                                    stream,
                                    "content_block_start",
                                    &json!({
                                        "type": "content_block_start",
                                        "index": idx,
                                        "content_block": {
                                            "type": "text",
                                            "text": "",
                                        },
                                    }),
                                )
                                .is_ok();
                            }
                            open_block = Some((idx, OpenBlockKind::Text));
                            idx
                        };
                        if write_ok {
                            write_ok = write_anthropic_sse_event(
                                stream,
                                "content_block_delta",
                                &json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {
                                        "type": "text_delta",
                                        "text": content,
                                    },
                                }),
                            )
                            .is_ok();
                        }
                    }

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
            StreamEvent::Unavailable(msg) => {
                // The elastic KV policy refused the request: `503` before any stream
                // byte, an in-stream `error` event once the stream has started.
                if !stream_headers_sent {
                    write_anthropic_error(
                        stream,
                        503,
                        "Service Unavailable",
                        "overloaded_error",
                        &msg,
                    );
                } else {
                    let _ = write_anthropic_sse_event(
                        stream,
                        "error",
                        &json!({
                            "type": "error",
                            "error": {"type": "overloaded_error", "message": msg},
                        }),
                    );
                }
                return;
            }
            StreamEvent::Refused(c) => {
                let (message, code, slot) = c.describe();
                let _ = write_json_response(
                    stream,
                    409,
                    "Conflict",
                    &json!({
                        "type": "error",
                        "error": {
                            "message": message,
                            "type": "slot_conflict",
                            "code": code,
                            "slot": slot,
                        }
                    }),
                );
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
                write_anthropic_error(stream, 500, "Internal Server Error", "api_error", err);
            } else {
                let _ = write_anthropic_sse_event(
                    stream,
                    "error",
                    &anthropic_error_body(500, "api_error", err),
                );
            }
            return;
        }
        None => {
            if state.is_shutting_down() {
                if !stream_headers_sent {
                    write_anthropic_error(
                        stream,
                        503,
                        "Service Unavailable",
                        "overloaded_error",
                        "inference worker is shutting down",
                    );
                } else {
                    let _ = write_anthropic_sse_event(
                        stream,
                        "error",
                        &json!({
                            "type": "error",
                            "error": {
                                "type": "overloaded_error",
                                "message": "inference worker is shutting down",
                            },
                        }),
                    );
                }
            } else if !stream_headers_sent {
                write_anthropic_error(
                    stream,
                    500,
                    "Internal Server Error",
                    "api_error",
                    "inference worker disconnected",
                );
            }
            return;
        }
    };

    let (stop_reason, stop_sequence) = anthropic_stop_info(&outcome);

    if is_stream {
        if !stream_headers_sent
            && !write_message_start_sse(
                stream,
                &msg_id,
                response_model,
                prompt_len,
                outcome.timings.cache_n,
                outcome.timings.prompt_n,
            )
        {
            return;
        }
        if !close_open_block(stream, &mut open_block) {
            return;
        }
        for tc in &outcome.tool_calls {
            let idx = next_block_index;
            next_block_index += 1;
            let partial = if tc.function.arguments.is_empty() {
                "{}"
            } else {
                tc.function.arguments.as_str()
            };
            if write_anthropic_sse_event(
                stream,
                "content_block_start",
                &json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.function.name,
                        "input": {},
                    },
                }),
            )
            .is_err()
                || write_anthropic_sse_event(
                    stream,
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": partial,
                        },
                    }),
                )
                .is_err()
                || write_anthropic_sse_event(
                    stream,
                    "content_block_stop",
                    &json!({
                        "type": "content_block_stop",
                        "index": idx,
                    }),
                )
                .is_err()
            {
                return;
            }
        }

        let _ = write_anthropic_sse_event(
            stream,
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": stop_sequence,
                },
                "usage": {
                    "output_tokens": outcome.generated_tokens,
                },
                "timings": outcome.timings,
            }),
        );
        let _ = write_anthropic_sse_event(
            stream,
            "message_stop",
            &json!({
                "type": "message_stop",
            }),
        );
    } else {
        let mut content_blocks = Vec::with_capacity(2 + outcome.tool_calls.len());
        if !reasoning_acc.is_empty() {
            content_blocks.push(AnthropicContentBlockOut::Thinking {
                thinking: &reasoning_acc,
                signature: "",
            });
        }
        if !content_acc.is_empty() {
            content_blocks.push(AnthropicContentBlockOut::Text { text: &content_acc });
        }
        for tc in &outcome.tool_calls {
            content_blocks.push(AnthropicContentBlockOut::ToolUse {
                id: &tc.id,
                name: &tc.function.name,
                input: parse_tool_use_output_input(&tc.function.arguments),
            });
        }
        let (cache_read, cache_creation, plain_input) = anthropic_input_usage(
            prompt_len,
            outcome.timings.cache_n,
            outcome.timings.prompt_n,
        );
        let body = AnthropicMessageResponse {
            id: &msg_id,
            kind: "message",
            role: "assistant",
            content: content_blocks,
            model: response_model,
            stop_reason,
            stop_sequence,
            usage: AnthropicUsageOut {
                cache_read_input_tokens: cache_read,
                cache_creation_input_tokens: cache_creation,
                input_tokens: plain_input,
                output_tokens: outcome.generated_tokens,
            },
            timings: &outcome.timings,
        };
        let _ = write_serializable_json_response(stream, 200, "OK", &body);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn billing_header_cch_normalization_covers_lengths_unicode_and_prefix_guards() {
        // Standard 5-char hex stamp.
        let mut standard = String::from(
            "x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch=a5145;You are Claude Code.",
        );
        normalize_anthropic_billing_header(&mut standard);
        assert_eq!(
            standard,
            "x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch=fffff;You are Claude Code."
        );

        // Exact lower boundary (1 byte) and upper boundary (256 bytes).
        let mut one = String::from("x-anthropic-billing-header: cch=z;rest");
        normalize_anthropic_billing_header(&mut one);
        assert_eq!(one, "x-anthropic-billing-header: cch=f;rest");

        let stamp_256 = "a".repeat(256);
        let mut at_max = format!("x-anthropic-billing-header: cch={stamp_256};tail");
        normalize_anthropic_billing_header(&mut at_max);
        assert_eq!(
            at_max,
            format!("x-anthropic-billing-header: cch={};tail", "f".repeat(256))
        );

        // Out-of-bounds stamps: 0 bytes (`cch=;`) and 257 bytes are skipped, while a
        // subsequent valid stamp in the same header still normalizes.
        let mut empty_only = String::from("x-anthropic-billing-header: cch=;tail");
        normalize_anthropic_billing_header(&mut empty_only);
        assert_eq!(empty_only, "x-anthropic-billing-header: cch=;tail");

        let mut empty_then_valid = String::from("x-anthropic-billing-header: cch=; cch=12ab;tail");
        normalize_anthropic_billing_header(&mut empty_then_valid);
        assert_eq!(
            empty_then_valid,
            "x-anthropic-billing-header: cch=; cch=ffff;tail"
        );

        let stamp_257 = "b".repeat(257);
        let mut over_max = format!("x-anthropic-billing-header: cch={stamp_257};tail");
        let over_expected = over_max.clone();
        normalize_anthropic_billing_header(&mut over_max);
        assert_eq!(over_max, over_expected);

        let mut over_then_valid =
            format!("x-anthropic-billing-header: cch={stamp_257} cch=99;tail");
        normalize_anthropic_billing_header(&mut over_then_valid);
        assert_eq!(
            over_then_valid,
            format!("x-anthropic-billing-header: cch={stamp_257} cch=ff;tail")
        );

        // Multi-byte UTF-8 inside the stamp and straddling byte offset `val_start + 257`
        // must never slice across a char boundary or panic.
        let mut utf8_stamp = String::from("x-anthropic-billing-header: cch=é🦀;ok");
        let expected_fs = "f".repeat("é🦀".len());
        normalize_anthropic_billing_header(&mut utf8_stamp);
        assert_eq!(
            utf8_stamp,
            format!("x-anthropic-billing-header: cch={expected_fs};ok")
        );

        for pad in 253..=258 {
            let mut straddle = format!(
                "x-anthropic-billing-header: cch={}🦀;after",
                "x".repeat(pad)
            );
            normalize_anthropic_billing_header(&mut straddle);
            assert!(straddle.is_char_boundary(0));
        }

        // Non-billing prompts containing `cch=...;` must never be modified.
        let mut non_billing = String::from("You are helpful. Example: cch=a5145; keep this.");
        let untouched = non_billing.clone();
        normalize_anthropic_billing_header(&mut non_billing);
        assert_eq!(non_billing, untouched);
    }

    #[test]
    fn non_fusing_line_joiner_preserves_existing_newlines_and_skips_empties() {
        let join_all = |parts: &[&str]| -> String {
            let mut acc = String::new();
            for p in parts {
                join_non_fusing_lines(&mut acc, p);
            }
            acc
        };
        assert_eq!(join_all(&["alpha", "beta"]), "alpha\nbeta");
        assert_eq!(join_all(&["alpha\n", "beta"]), "alpha\nbeta");
        assert_eq!(join_all(&["alpha", "\nbeta"]), "alpha\nbeta");
        assert_eq!(join_all(&["alpha\n", "\nbeta"]), "alpha\n\nbeta");
        assert_eq!(join_all(&["", "beta"]), "beta");
        assert_eq!(join_all(&["alpha", ""]), "alpha");
        assert_eq!(join_all(&["", "", "gamma", ""]), "gamma");
    }

    #[test]
    fn tool_use_output_input_preserves_key_order_and_falls_back_to_empty_object()
    -> Result<(), serde_json::Error> {
        let ordered =
            parse_tool_use_output_input(r#"{"z_outer":{"z_inner":1,"a_inner":2},"a_outer":"ok"}"#);
        assert_eq!(
            serde_json::to_string(&ordered)?,
            r#"{"z_outer":{"z_inner":1,"a_inner":2},"a_outer":"ok"}"#
        );
        for non_obj in ["", "not-json", "[1, 2]", "42", "\"str\"", "true", "null"] {
            assert_eq!(
                serde_json::to_string(&parse_tool_use_output_input(non_obj))?,
                "{}"
            );
        }
        Ok(())
    }
}
