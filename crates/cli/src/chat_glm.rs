//! Hand-written renderer for the `GLM-5.3-Flash` (`glm5-next`) HuggingFace
//! `chat_template.jinja` (`docs/spec/glm-5.3-flash/SPEC.md` §9), paired with
//! control-token-safe prompt segmentation.
//!
//! Every boundary between a `parse_special: true` segment and a `parse_special: false`
//! segment falls strictly on an added token of the `GLM-5.3-Flash` vocabulary (`[gMASK]`,
//! `<sop>`, `<|...|>` control tokens, `<think>`/`</think>`, `<tool_call>`/`</tool_call>`,
//! `<arg_key>`/`</arg_key>`, `<arg_value>`/`</arg_value>`, and
//! `<tool_response>`/`</tool_response>`). Because `BpeTokenizer::encode` partitions added
//! tokens before running `Glm4Split`, normal prompts tokenize to the exact token-ID
//! sequence of `tokenizer.encode(&rendered.joined_text(), true)` while untrusted message,
//! tool-schema, and argument payloads stay in `parse_special: false` segments and cannot
//! inject special control tokens.
//!
//! Intentional HTTP-layer divergences from raw Jinja evaluation:
//! - Only `system`, `user`, `assistant`, and `tool` message roles are accepted; any other
//!   role (including `developer`, which `chat_template.jinja` has no branch for and would
//!   silently drop) returns a request error (`400`) instead of vanishing from the prompt.
//! - Assistant `tool_calls[].function.arguments` (and flat `tool_calls[].arguments`) may
//!   be passed either as a JSON object or as an OpenAI JSON-encoded object string (or
//!   `null`/empty/omitted for zero-argument calls).
//! - Multi-output `tool` entries (`tr.output`) accept `null`, scalars (`string`, `number`,
//!   `boolean`), or arrays of strings and content-part objects (whose `type`, and `text`
//!   when `type == "text"`, must be `string` or `null`); object-valued `output`, other
//!   `output` array element types, non-string `type`/`text`, and array- or object-valued
//!   `tool_call_id` (or `id` when `tool_call_id` is absent or falsy) return `400` rather
//!   than formatting Python `repr` or depending on unhashed object key order.
//! - Rendered prompts are capped at [`MAX_RENDERED_PROMPT_BYTES`] (`32 MiB`) so repeated
//!   `tool_reference` expansions cannot amplify a bounded HTTP body into unbounded memory.

use std::collections::{HashMap, HashSet};

use crate::chat::{
    ChatCompletionRequest, ChatJson, ChatMessage, ContentPart, EmittedImagePart, IncomingToolCall,
    MessageContent, PromptSegment, ReasoningEffort, RenderFlags, RenderedChatPrompt,
    extract_tool_schemas_ordered, template_trim,
};

/// Upper bound on total rendered prompt bytes for a single chat request (`32 MiB`, twice
/// the default `16 MiB` text-only HTTP request-body limit; vision-enabled servers permit up
/// to `64 MiB` request bodies for base64 image payloads whose raw bytes are not copied into
/// the rendered prompt text), preventing `tool_reference` expansion from amplifying a small
/// request into unbounded memory.
const MAX_RENDERED_PROMPT_BYTES: usize = 32 * 1024 * 1024;

const HEADER_PREFIX: &str = concat!("[", "gMASK", "]<", "sop", "><|", "system", "|>");
const ROLE_SYSTEM: &str = concat!("<|", "system", "|>");
const ROLE_USER: &str = concat!("<|", "user", "|>");
const ROLE_ASSISTANT: &str = concat!("<|", "assistant", "|>");
const ROLE_OBSERVATION: &str = concat!("<|", "observation", "|>");

const THINK_OPEN: &str = concat!("<", "think", ">");
const THINK_CLOSE: &str = concat!("</", "think", ">");
const TOOL_CALL_OPEN: &str = concat!("<", "tool_call", ">");
const TOOL_CALL_CLOSE: &str = concat!("</", "tool_call", ">");
const ARG_KEY_OPEN: &str = concat!("<", "arg_key", ">");
const ARG_KEY_CLOSE: &str = concat!("</", "arg_key", ">");
const ARG_VALUE_OPEN: &str = concat!("<", "arg_value", ">");
const ARG_VALUE_CLOSE: &str = concat!("</", "arg_value", ">");
const TOOL_RESPONSE_OPEN: &str = concat!("<", "tool_response", ">");
const TOOL_RESPONSE_CLOSE: &str = concat!("</", "tool_response", ">");

const IMAGE_PLACEHOLDER: &str = concat!(
    "<|",
    "begin_of_image",
    "|><|",
    "image",
    "|><|",
    "end_of_image",
    "|>"
);
const VIDEO_PLACEHOLDER: &str = concat!(
    "<|",
    "begin_of_video",
    "|><|",
    "video",
    "|><|",
    "end_of_video",
    "|>"
);
const AUDIO_PLACEHOLDER: &str = concat!("<|", "begin_of_audio", "|><|", "end_of_audio", "|>");

const TOOLS_PREAMBLE: &str = "\n# Tools\n\n\
You may call one or more functions to assist with the user query.\n\n\
You are provided with function signatures within <tools></tools> XML tags:\n\
<tools>\n";

const TOOLS_EPILOGUE_PREFIX: &str = "</tools>\n\n\
For each function call, output the function name and arguments within the following XML format:\n";

/// Accumulates [`PromptSegment`]s while enforcing [`MAX_RENDERED_PROMPT_BYTES`] across the
/// entire prompt render.
struct PromptBuilder {
    segs: Vec<PromptSegment>,
    total_bytes: usize,
    emitted_images: Vec<EmittedImagePart>,
}

impl PromptBuilder {
    fn with_capacity(cap: usize) -> Self {
        Self {
            segs: Vec::with_capacity(cap),
            total_bytes: 0,
            emitted_images: Vec::new(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.segs.len()
    }

    /// Verifies that adding `extra` more bytes would stay within [`MAX_RENDERED_PROMPT_BYTES`]
    /// without mutating `self.total_bytes` (used to guard intermediate `String` buffers
    /// before growing them).
    #[inline]
    fn check_extra(&self, extra: usize) -> Result<(), String> {
        if self
            .total_bytes
            .checked_add(extra)
            .is_none_or(|n| n > MAX_RENDERED_PROMPT_BYTES)
        {
            return Err(format!(
                "rendered prompt exceeds {MAX_RENDERED_PROMPT_BYTES}-byte limit"
            ));
        }
        Ok(())
    }

    #[inline]
    fn charge(&mut self, bytes: usize) -> Result<(), String> {
        self.check_extra(bytes)?;
        self.total_bytes += bytes;
        Ok(())
    }

    /// Starts a fresh `parse_special: true` segment for a role opener (`<|system|>`,
    /// `<|user|>`, `<|assistant|>`, `<|observation|>`) so a message's opener never merges
    /// into the preceding message's closing segment across a `message_end_segments` boundary.
    fn push_role_opener(&mut self, role_tag: &str) -> Result<(), String> {
        if role_tag.is_empty() {
            return Ok(());
        }
        self.charge(role_tag.len())?;
        self.segs.push(PromptSegment {
            text: role_tag.to_owned(),
            parse_special: true,
        });
        Ok(())
    }

    /// Appends an added template delimiter (`<think>`, `</think>`, `<tool_call>`, media
    /// placeholders, etc.) with `parse_special: true` inside the current message block.
    fn push_added_tag(&mut self, tag: &str) -> Result<(), String> {
        if tag.is_empty() {
            return Ok(());
        }
        self.charge(tag.len())?;
        if let Some(last) = self.segs.last_mut()
            && last.parse_special
        {
            last.text.push_str(tag);
            return Ok(());
        }
        self.segs.push(PromptSegment {
            text: tag.to_owned(),
            parse_special: true,
        });
        Ok(())
    }

    /// Appends an image placeholder tag and records the originating image part in emission order.
    fn push_image_placeholder(
        &mut self,
        kind: &str,
        fields: &[(String, ChatJson)],
    ) -> Result<(), String> {
        self.push_added_tag(IMAGE_PLACEHOLDER)?;
        self.emitted_images.push(EmittedImagePart {
            kind: kind.to_owned(),
            fields: fields.to_vec(),
        });
        Ok(())
    }

    /// Appends untrusted payload text with `parse_special: false`.
    fn push_literal(&mut self, text: &str) -> Result<(), String> {
        if text.is_empty() {
            return Ok(());
        }
        self.charge(text.len())?;
        if let Some(last) = self.segs.last_mut()
            && !last.parse_special
        {
            last.text.push_str(text);
            return Ok(());
        }
        self.segs.push(PromptSegment {
            text: text.to_owned(),
            parse_special: false,
        });
        Ok(())
    }
}

/// Resolves `reasoning_effort` per `chat_template.jinja` line 2:
/// `reasoning_effort if reasoning_effort in ['low', 'high'] else 'max'`.
fn resolve_glm5_reasoning_effort(req: &ChatCompletionRequest) -> (ReasoningEffort, &'static str) {
    let raw = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.reasoning_effort.as_deref())
        .or(req.reasoning_effort.as_deref());
    match raw {
        Some("low") => (ReasoningEffort::Low, "Low"),
        Some("high") => (ReasoningEffort::High, "High"),
        _ => (ReasoningEffort::Max, "Max"),
    }
}

/// Resolves `clear_thinking` per `chat_template.jinja` line 4 (default `false`,
/// `chat_template_kwargs.clear_thinking` taking precedence over top-level `clear_thinking`).
fn resolve_clear_thinking(req: &ChatCompletionRequest) -> bool {
    req.chat_template_kwargs
        .as_ref()
        .and_then(|k| k.clear_thinking)
        .or(req.clear_thinking)
        .unwrap_or(false)
}

/// Unwraps `tool["function"]` when the key `"function"` is present on `tool`
/// (`chat_template.jinja` lines 24-26, 43-45).
fn unwrap_tool_object(tool: &ChatJson) -> Result<&[(String, ChatJson)], String> {
    let Some(members) = tool.as_object() else {
        return Err("each entry in `tools` must be a JSON object".to_owned());
    };
    if let Some((_, inner)) = members.iter().find(|(k, _)| k == "function") {
        inner
            .as_object()
            .ok_or_else(|| "tool `function` field must be a JSON object".to_owned())
    } else {
        Ok(members)
    }
}

/// Formats `tool` according to `macro tool_to_json(tool)` (`chat_template.jinja` lines 6-19):
/// iterates keys in insertion order, omitting `defer_loading` and `strict`, and serializes
/// each value with Python `tojson(ensure_ascii=False)`.
fn write_tool_to_json(members: &[(String, ChatJson)], out: &mut String) {
    out.push('{');
    let mut first = true;
    for (k, v) in members {
        if k == "defer_loading" || k == "strict" {
            continue;
        }
        if !first {
            out.push_str(", ");
        }
        first = false;
        out.push('"');
        out.push_str(k);
        out.push_str("\": ");
        v.write_python_json(out);
    }
    out.push('}');
}

fn format_tool_to_json(members: &[(String, ChatJson)]) -> String {
    let mut out = String::new();
    write_tool_to_json(members, &mut out);
    out
}

/// Appends `visible_text(content)` (`chat_template.jinja` lines 57-75) for a message's
/// `content`, keeping plain text in `parse_special: false` segments and media markers in
/// `parse_special: true` segments.
fn append_visible_message_content(
    out: &mut PromptBuilder,
    content: Option<&MessageContent>,
) -> Result<(), String> {
    match content {
        None => {}
        Some(MessageContent::Text(s)) => out.push_literal(s)?,
        Some(MessageContent::Parts(parts)) => {
            for part in parts {
                match part {
                    ContentPart::Text(s) => out.push_literal(s)?,
                    ContentPart::Object { kind, text, extra } => match kind.as_deref() {
                        Some("text") => match text {
                            None => {}
                            Some(None) => out.push_literal("None")?,
                            Some(Some(s)) => out.push_literal(s)?,
                        },
                        Some(img_kind @ ("image" | "image_url")) => {
                            out.push_image_placeholder(img_kind, extra)?;
                        }
                        Some("video" | "video_url") => out.push_added_tag(VIDEO_PLACEHOLDER)?,
                        Some("audio" | "audio_url" | "input_audio") => {
                            out.push_added_tag(AUDIO_PLACEHOLDER)?;
                        }
                        _ => {}
                    },
                }
            }
        }
    }
    Ok(())
}

/// Appends `visible_text(value)` for `tr.output` inside a multi-output `tool` message.
///
/// Mirrors [`MessageContent`] / [`ContentPart`] validation on structured content parts
/// while also allowing scalar `bool` / `number` / `string` / `null` outputs; rejects
/// object-valued outputs and non-string `text` fields so rendering never emits Python
/// `repr` or depends on unhashed object key order.
fn append_visible_json(out: &mut PromptBuilder, value: Option<&ChatJson>) -> Result<(), String> {
    let Some(value) = value else {
        return Ok(());
    };
    match value {
        ChatJson::Null => {}
        ChatJson::String(s) => out.push_literal(s)?,
        ChatJson::Bool(true) => out.push_literal("True")?,
        ChatJson::Bool(false) => out.push_literal("False")?,
        ChatJson::Number(_) => {
            let mut tmp = String::new();
            value.write_python_json(&mut tmp);
            out.push_literal(&tmp)?;
        }
        ChatJson::Array(items) => {
            for item in items {
                match item {
                    ChatJson::String(s) => out.push_literal(s)?,
                    ChatJson::Object(members) => {
                        let kind = match members.iter().find(|(k, _)| k == "type").map(|(_, v)| v) {
                            None | Some(ChatJson::Null) => None,
                            Some(ChatJson::String(s)) => Some(s.as_str()),
                            Some(_) => {
                                return Err(
                                    "tool output content-part `type` must be a string or null"
                                        .to_owned(),
                                );
                            }
                        };
                        match kind {
                            Some("text") => {
                                match members.iter().find(|(k, _)| k == "text").map(|(_, v)| v) {
                                    None => {}
                                    Some(ChatJson::Null) => out.push_literal("None")?,
                                    Some(ChatJson::String(s)) => out.push_literal(s)?,
                                    Some(_) => {
                                        return Err(
                                            "tool output text part `text` must be a string or null"
                                                .to_owned(),
                                        );
                                    }
                                }
                            }
                            Some(img_kind @ ("image" | "image_url")) => {
                                out.push_image_placeholder(img_kind, members)?;
                            }
                            Some("video" | "video_url") => out.push_added_tag(VIDEO_PLACEHOLDER)?,
                            Some("audio" | "audio_url" | "input_audio") => {
                                out.push_added_tag(AUDIO_PLACEHOLDER)?;
                            }
                            _ => {}
                        }
                    }
                    _ => {
                        return Err(
                            "each element of a tool `output` array must be a string or content-part object"
                                .to_owned(),
                        );
                    }
                }
            }
        }
        ChatJson::Object(_) => {
            return Err(
                "tool `output` must be a string, scalar, null, or content-part array, not an object"
                    .to_owned(),
            );
        }
    }
    Ok(())
}

/// Evaluates `visible_text(m.content)` into a single structure suitable for assistant-turn
/// inline-`</think>` splitting and whitespace stripping while preserving media-token
/// segment safety.
enum AssistantPiece {
    Literal(String),
    Media(&'static str, Option<EmittedImagePart>),
}

fn collect_assistant_pieces(content: Option<&MessageContent>) -> Vec<AssistantPiece> {
    let mut out = Vec::new();
    let push_lit = |out: &mut Vec<AssistantPiece>, s: &str| {
        if s.is_empty() {
            return;
        }
        if let Some(AssistantPiece::Literal(prev)) = out.last_mut() {
            prev.push_str(s);
        } else {
            out.push(AssistantPiece::Literal(s.to_owned()));
        }
    };
    match content {
        None => {}
        Some(MessageContent::Text(s)) => push_lit(&mut out, s),
        Some(MessageContent::Parts(parts)) => {
            for part in parts {
                match part {
                    ContentPart::Text(s) => push_lit(&mut out, s),
                    ContentPart::Object { kind, text, extra } => match kind.as_deref() {
                        Some("text") => match text {
                            None => {}
                            Some(None) => push_lit(&mut out, "None"),
                            Some(Some(s)) => push_lit(&mut out, s),
                        },
                        Some(img_kind @ ("image" | "image_url")) => {
                            out.push(AssistantPiece::Media(
                                IMAGE_PLACEHOLDER,
                                Some(EmittedImagePart {
                                    kind: img_kind.to_owned(),
                                    fields: extra.clone(),
                                }),
                            ));
                        }
                        Some("video" | "video_url") => {
                            out.push(AssistantPiece::Media(VIDEO_PLACEHOLDER, None));
                        }
                        Some("audio" | "audio_url" | "input_audio") => {
                            out.push(AssistantPiece::Media(AUDIO_PLACEHOLDER, None));
                        }
                        _ => {}
                    },
                }
            }
        }
    }
    out
}

/// Extracts `id_of(obj)` (`chat_template.jinja` lines 92-98): truthy `tool_call_id` wins,
/// falling back to truthy `id`, or `""` when neither is truthy. Rejects array- or
/// object-valued IDs so ID matching never falls through to Python `list`/`dict` `repr`.
fn id_from_extra(extra: &[(String, ChatJson)]) -> Result<String, String> {
    let as_jinja_str = |val: &ChatJson| -> Result<Option<String>, String> {
        match val {
            ChatJson::Array(_) | ChatJson::Object(_) => Err(
                "`tool_call_id` and `id` in tool calls/results must be scalar or null".to_owned(),
            ),
            _ if !val.is_python_truthy() => Ok(None),
            ChatJson::String(s) => Ok(Some(s.clone())),
            ChatJson::Bool(true) => Ok(Some("True".to_owned())),
            ChatJson::Number(_) => {
                let mut s = String::new();
                val.write_python_json(&mut s);
                Ok(Some(s))
            }
            ChatJson::Null | ChatJson::Bool(false) => Ok(None),
        }
    };
    if let Some((_, v)) = extra.iter().find(|(k, _)| k == "tool_call_id")
        && let Some(s) = as_jinja_str(v)?
    {
        return Ok(s);
    }
    if let Some((_, v)) = extra.iter().find(|(k, _)| k == "id")
        && let Some(s) = as_jinja_str(v)?
    {
        return Ok(s);
    }
    Ok(String::new())
}

/// Returns whether `m` satisfies `is_list_of_outputs(m)` (`chat_template.jinja` lines 99-101):
/// `m.content` is a non-empty list whose first item is an object defining key `"output"`.
fn is_list_of_outputs(msg: &ChatMessage) -> bool {
    match msg.content.as_ref() {
        Some(MessageContent::Parts(parts)) => match parts.first() {
            Some(ContentPart::Object { extra, .. }) => extra.iter().any(|(k, _)| k == "output"),
            _ => false,
        },
        _ => false,
    }
}

/// Returns whether `parts` is a non-empty `tool_reference` list (`m.content.0.type == "tool_reference"`).
fn is_tool_reference_parts(parts: &[ContentPart]) -> bool {
    matches!(
        parts.first(),
        Some(ContentPart::Object {
            kind: Some(k),
            ..
        }) if k == "tool_reference"
    )
}

/// Returns whether a [`ChatJson`] value is a non-empty array whose first element is an
/// object with `type == "tool_reference"` (`chat_template.jinja` line 84).
fn is_tool_reference_json_array(val: &ChatJson) -> Option<&[ChatJson]> {
    let items = val.as_array()?;
    let first_members = items.first()?.as_object()?;
    let is_ref = first_members
        .iter()
        .find(|(k, _)| k == "type")
        .and_then(|(_, v)| v.as_str())
        == Some("tool_reference");
    is_ref.then_some(items)
}

/// Canonical equivalence key for Python / Jinja2 `==` over [`ChatJson`] values:
/// - `Undefined` (`None`) equals only `Undefined`;
/// - `bool` and numeric values share one domain (`False == 0 == 0.0 == -0.0`,
///   `True == 1 == 1.0`, exact `i128` comparison against integral `f64` inside `±2^127`,
///   and exact IEEE-754 bits for non-integral or larger `f64`);
/// - JSON objects sort their unique `(key, canonical_value)` entries by key so comparison
///   is key-order-insensitive (matching both Python `dict == dict` and RFC 8785 JCS).
///
/// Indexing tool names by [`ToolNameKey`] lets [`PreparedTools`] resolve every
/// `tool_reference` in amortized `O(1)` time regardless of whether tool names are strings,
/// absent, numbers, arrays, or nested objects.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ToolNameKey<'a> {
    Undefined,
    Null,
    Int(i128),
    FloatBits(u64),
    RawNumber(String),
    Str(&'a str),
    Array(Vec<ToolNameKey<'a>>),
    Object(Vec<(&'a str, ToolNameKey<'a>)>),
}

impl<'a> ToolNameKey<'a> {
    fn from_opt(value: Option<&'a ChatJson>) -> Self {
        match value {
            None => Self::Undefined,
            Some(v) => Self::from_json(v),
        }
    }

    fn from_json(value: &'a ChatJson) -> Self {
        match value {
            ChatJson::Null => Self::Null,
            ChatJson::Bool(false) => Self::Int(0),
            ChatJson::Bool(true) => Self::Int(1),
            ChatJson::Number(n) => {
                if let Some(u) = n.as_u64() {
                    Self::Int(i128::from(u))
                } else if let Some(i) = n.as_i64() {
                    Self::Int(i128::from(i))
                } else if let Some(f) = n.as_f64() {
                    // Two powers of two bracket `i128` without precision loss (`2^127` is
                    // exact in `f64`), and `-0.0 as i128 == 0`.
                    if f.is_finite()
                        && f.fract() == 0.0
                        && (-170_141_183_460_469_231_731_687_303_715_884_105_728.0
                            ..170_141_183_460_469_231_731_687_303_715_884_105_728.0)
                            .contains(&f)
                    {
                        Self::Int(f as i128)
                    } else {
                        Self::FloatBits(f.to_bits())
                    }
                } else {
                    Self::RawNumber(n.to_string())
                }
            }
            ChatJson::String(s) => Self::Str(s.as_str()),
            ChatJson::Array(items) => Self::Array(items.iter().map(Self::from_json).collect()),
            ChatJson::Object(members) => {
                let mut pairs: Vec<(&'a str, ToolNameKey<'a>)> = members
                    .iter()
                    .map(|(k, v)| (k.as_str(), Self::from_json(v)))
                    .collect();
                pairs.sort_unstable_by_key(|&(k, _)| k);
                Self::Object(pairs)
            }
        }
    }
}

/// Pre-unwrapped, name-indexed `tools` table for one prompt render, caching formatted
/// `tool_to_json` lines lazily when referenced by `tool_reference`.
struct PreparedTools<'a> {
    unwrapped: Vec<&'a [(String, ChatJson)]>,
    formatted: HashMap<usize, String>,
    by_name: HashMap<ToolNameKey<'a>, Vec<usize>>,
}

impl<'a> PreparedTools<'a> {
    fn new(tools: &'a [ChatJson]) -> Result<Self, String> {
        let mut unwrapped = Vec::with_capacity(tools.len());
        let mut by_name: HashMap<ToolNameKey<'a>, Vec<usize>> = HashMap::with_capacity(tools.len());
        for (idx, tool) in tools.iter().enumerate() {
            let members = unwrap_tool_object(tool)?;
            let name = members.iter().find(|(k, _)| k == "name").map(|(_, v)| v);
            by_name
                .entry(ToolNameKey::from_opt(name))
                .or_default()
                .push(idx);
            unwrapped.push(members);
        }
        Ok(Self {
            formatted: HashMap::new(),
            unwrapped,
            by_name,
        })
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.unwrapped.is_empty()
    }

    fn formatted_line(&mut self, idx: usize) -> &str {
        let members = self.unwrapped[idx];
        self.formatted
            .entry(idx)
            .or_insert_with(|| format_tool_to_json(members))
            .as_str()
    }
}

/// Appends `tool_references_to_response(refs)` (`chat_template.jinja` lines 20-34).
///
/// In `chat_template.jinja`, `tool_references_to_response` is defined inside `{%- if tools -%}`,
/// so referencing it when `tools` is absent or empty is an error. `ref_names` yields
/// `Some(value)` when the reference entry defined key `"name"` and `None` when `"name"`
/// was absent (`Undefined` in Jinja2, which matches tools whose unwrapped definition also
/// omits `"name"`).
fn append_tool_references<'a>(
    out: &mut PromptBuilder,
    tools: &mut PreparedTools<'a>,
    ref_names: impl Iterator<Item = Option<&'a ChatJson>>,
) -> Result<(), String> {
    if tools.is_empty() {
        return Err("tool_reference in tool message requires non-empty `tools`".to_owned());
    }
    out.push_added_tag(TOOL_RESPONSE_OPEN)?;
    let mut body = String::from("<tools>\n");
    for ref_name in ref_names {
        let key = ToolNameKey::from_opt(ref_name);
        if let Some(matched_indices) = tools.by_name.get(&key).cloned() {
            for idx in matched_indices {
                let line = tools.formatted_line(idx);
                let next_len = body
                    .len()
                    .checked_add(line.len())
                    .and_then(|n| n.checked_add(1 + "</tools>".len() + TOOL_RESPONSE_CLOSE.len()))
                    .ok_or_else(|| {
                        format!("rendered prompt exceeds {MAX_RENDERED_PROMPT_BYTES}-byte limit")
                    })?;
                out.check_extra(next_len)?;
                body.push_str(line);
                body.push('\n');
            }
        }
    }
    body.push_str("</tools>");
    out.push_literal(&body)?;
    out.push_added_tag(TOOL_RESPONSE_CLOSE)?;
    Ok(())
}

/// Renders one entry `entry` inside an `is_list_of_outputs` tool message.
fn render_tool_output_entry<'a>(
    out: &mut PromptBuilder,
    tools: &mut PreparedTools<'a>,
    entry: &'a ContentPart,
) -> Result<(), String> {
    let output = match entry {
        ContentPart::Object { extra, .. } => {
            extra.iter().find(|(k, _)| k == "output").map(|(_, v)| v)
        }
        ContentPart::Text(_) => None,
    };
    if let Some(out_val) = output
        && let Some(ref_items) = is_tool_reference_json_array(out_val)
    {
        let names = ref_items.iter().map(|item| {
            item.as_object()
                .and_then(|m| m.iter().find(|(k, _)| k == "name").map(|(_, v)| v))
        });
        return append_tool_references(out, tools, names);
    }
    out.push_added_tag(TOOL_RESPONSE_OPEN)?;
    append_visible_json(out, output)?;
    out.push_added_tag(TOOL_RESPONSE_CLOSE)?;
    Ok(())
}

/// Renders `render_tool_response(m)` (`chat_template.jinja` lines 78-91).
fn render_whole_tool_message<'a>(
    out: &mut PromptBuilder,
    tools: &mut PreparedTools<'a>,
    msg: &'a ChatMessage,
) -> Result<(), String> {
    match msg.content.as_ref() {
        Some(MessageContent::Text(s)) => {
            out.push_added_tag(TOOL_RESPONSE_OPEN)?;
            out.push_literal(s)?;
            out.push_added_tag(TOOL_RESPONSE_CLOSE)?;
        }
        Some(MessageContent::Parts(parts)) if is_tool_reference_parts(parts) => {
            let names = parts.iter().map(|part| match part {
                ContentPart::Object { extra, .. } => {
                    extra.iter().find(|(k, _)| k == "name").map(|(_, v)| v)
                }
                ContentPart::Text(_) => None,
            });
            append_tool_references(out, tools, names)?;
        }
        Some(MessageContent::Parts(parts)) if is_list_of_outputs(msg) => {
            for entry in parts {
                render_tool_output_entry(out, tools, entry)?;
            }
        }
        other => {
            out.push_added_tag(TOOL_RESPONSE_OPEN)?;
            append_visible_message_content(out, other)?;
            out.push_added_tag(TOOL_RESPONSE_CLOSE)?;
        }
    }
    Ok(())
}

/// Parses an assistant tool call's `arguments` into ordered `(key, value)` pairs.
/// Accepts both an already-parsed JSON object and an OpenAI JSON-encoded object string.
fn parse_ordered_tool_arguments(
    fn_name: &str,
    raw_args: Option<&ChatJson>,
) -> Result<Vec<(String, ChatJson)>, String> {
    match raw_args {
        None | Some(ChatJson::Null) => Ok(Vec::new()),
        Some(ChatJson::Object(entries)) => Ok(entries.clone()),
        Some(ChatJson::String(s)) if s.trim().is_empty() => Ok(Vec::new()),
        Some(ChatJson::String(s)) => {
            let parsed = ChatJson::parse(s)
                .map_err(|err| format!("invalid JSON arguments for tool `{fn_name}`: {err}"))?;
            match parsed {
                ChatJson::Object(entries) => Ok(entries),
                _ => Err(format!("tool `{fn_name}` arguments JSON must be an object")),
            }
        }
        Some(_) => Err(format!(
            "tool `{fn_name}` arguments must be a JSON object or string"
        )),
    }
}

/// Renders one assistant tool call (`<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`).
fn render_assistant_tool_call(
    out: &mut PromptBuilder,
    tc: &IncomingToolCall,
) -> Result<(), String> {
    let (fn_name, raw_args) = if let Some(ref f) = tc.function {
        (f.name.as_str(), f.arguments.as_ref())
    } else if let Some(ref n) = tc.name {
        (n.as_str(), tc.arguments.as_ref())
    } else {
        return Err("assistant tool_call is missing function name".to_owned());
    };
    if fn_name.trim().is_empty() {
        return Err("assistant tool_call function name cannot be empty".to_owned());
    }
    let args = parse_ordered_tool_arguments(fn_name, raw_args)?;
    out.push_added_tag(TOOL_CALL_OPEN)?;
    out.push_literal(fn_name)?;
    for (k, v) in args {
        out.push_added_tag(ARG_KEY_OPEN)?;
        out.push_literal(&k)?;
        out.push_added_tag(ARG_KEY_CLOSE)?;
        out.push_added_tag(ARG_VALUE_OPEN)?;
        match v {
            ChatJson::String(s) => out.push_literal(&s)?,
            other => {
                let mut formatted = String::new();
                other.write_python_json(&mut formatted);
                out.push_literal(&formatted)?;
            }
        }
        out.push_added_tag(ARG_VALUE_CLOSE)?;
    }
    out.push_added_tag(TOOL_CALL_CLOSE)?;
    Ok(())
}

/// Renders an OpenAI chat request according to `docs/spec/glm-5.3-flash/chat_template.jinja`
/// (`SPEC.md` §9) into control-token-safe [`RenderedChatPrompt`] segments.
pub(crate) fn render_glm5_chat_prompt(
    req: &ChatCompletionRequest,
) -> Result<RenderedChatPrompt, String> {
    render_glm5_chat_prompt_with_options(req, false)
}

/// Renders a `GLM-5.3-Flash` prompt, optionally allowing `messages` to be empty (used by
/// the Anthropic `/v1/messages` compatibility layer, where `messages: []` renders the
/// system header and generation prompt).
pub(crate) fn render_glm5_chat_prompt_with_options(
    req: &ChatCompletionRequest,
    allow_empty_messages: bool,
) -> Result<RenderedChatPrompt, String> {
    if !allow_empty_messages && req.messages.is_empty() {
        return Err("`messages` cannot be empty".to_owned());
    }

    let (reasoning_effort, effort_capitalized) = resolve_glm5_reasoning_effort(req);
    let clear_thinking = resolve_clear_thinking(req);
    let add_generation_prompt = req.add_generation_prompt.unwrap_or(true);
    let tools_slice = req.tools.as_deref().unwrap_or(&[]);
    let has_tools = !tools_slice.is_empty();
    let mut prepared_tools = PreparedTools::new(tools_slice)?;
    let tool_schemas = extract_tool_schemas_ordered(tools_slice);

    let mut out = PromptBuilder::with_capacity(req.messages.len() * 4 + 8);

    // 1. `[gMASK]<sop><|system|>Reasoning Effort: {Low|High|Max}` (`chat_template.jinja` lines 1-3).
    out.push_role_opener(HEADER_PREFIX)?;
    out.push_literal(&format!("Reasoning Effort: {effort_capitalized}"))?;

    // 2. Optional `<|system|>\n# Tools...` block when `tools` is non-empty (`lines 5-53`).
    if has_tools {
        out.push_role_opener(ROLE_SYSTEM)?;
        let mut tools_block = String::from(TOOLS_PREAMBLE);
        for &members in &prepared_tools.unwrapped {
            let deferred = members
                .iter()
                .find(|(k, _)| k == "defer_loading")
                .is_some_and(|(_, v)| v.is_python_truthy());
            if !deferred {
                write_tool_to_json(members, &mut tools_block);
                tools_block.push('\n');
                let next_len = tools_block
                    .len()
                    .checked_add(TOOLS_EPILOGUE_PREFIX.len())
                    .ok_or_else(|| {
                        format!("rendered prompt exceeds {MAX_RENDERED_PROMPT_BYTES}-byte limit")
                    })?;
                out.check_extra(next_len)?;
            }
        }
        tools_block.push_str(TOOLS_EPILOGUE_PREFIX);
        out.push_literal(&tools_block)?;
        out.push_added_tag(TOOL_CALL_OPEN)?;
        out.push_literal("{function-name}")?;
        out.push_added_tag(ARG_KEY_OPEN)?;
        out.push_literal("{arg-key-1}")?;
        out.push_added_tag(ARG_KEY_CLOSE)?;
        out.push_added_tag(ARG_VALUE_OPEN)?;
        out.push_literal("{arg-value-1}")?;
        out.push_added_tag(ARG_VALUE_CLOSE)?;
        out.push_added_tag(ARG_KEY_OPEN)?;
        out.push_literal("{arg-key-2}")?;
        out.push_added_tag(ARG_KEY_CLOSE)?;
        out.push_added_tag(ARG_VALUE_OPEN)?;
        out.push_literal("{arg-value-2}")?;
        out.push_added_tag(ARG_VALUE_CLOSE)?;
        out.push_literal("...")?;
        out.push_added_tag(TOOL_CALL_CLOSE)?;
    }

    // Leading `system` messages form prefix-chain element 0 (`§Chain elements` of
    // `docs/spec/scheduler-signals.md`), sharing the boundary at the end of the leading run;
    // every later message (including any mid-conversation `system` message) is its own element.
    let num_sys = req
        .messages
        .iter()
        .take_while(|m| m.role == "system")
        .count();
    let chain_element_of: Vec<usize> = (0..req.messages.len())
        .map(|idx| if idx < num_sys { 0 } else { idx - num_sys + 1 })
        .collect();
    let mut message_ends: Vec<usize> = vec![0; req.messages.len()];

    let last_user_index: isize = req
        .messages
        .iter()
        .rposition(|m| m.role == "user")
        .map_or(-1, |i| i as isize);

    // 3. Render messages (`chat_template.jinja` lines 133-253).
    let mut idx = 0usize;
    while idx < req.messages.len() {
        let msg = &req.messages[idx];
        match msg.role.as_str() {
            "system" => {
                out.push_role_opener(ROLE_SYSTEM)?;
                append_visible_message_content(&mut out, msg.content.as_ref())?;
                message_ends[idx] = out.len();
                if idx + 1 == num_sys {
                    let sys_end = out.len();
                    for slot in &mut message_ends[..num_sys] {
                        *slot = sys_end;
                    }
                }
                idx += 1;
            }
            "user" => {
                out.push_role_opener(ROLE_USER)?;
                append_visible_message_content(&mut out, msg.content.as_ref())?;
                message_ends[idx] = out.len();
                idx += 1;
            }
            "assistant" => {
                out.push_role_opener(ROLE_ASSISTANT)?;
                let pieces = collect_assistant_pieces(msg.content.as_ref());
                let keep_reasoning = !clear_thinking || (idx as isize) > last_user_index;
                match msg.reasoning_content.as_deref() {
                    Some(rc) => {
                        out.push_added_tag(THINK_OPEN)?;
                        if keep_reasoning {
                            out.push_literal(rc)?;
                        }
                        out.push_added_tag(THINK_CLOSE)?;
                        append_trimmed_assistant_pieces(&mut out, &pieces)?;
                    }
                    None => {
                        // Reconstruct the exact Jinja `visible_text(m.content)` inline
                        // `</think>` splitting rule by exact byte range inside `joined`, so
                        // spans originating from `AssistantPiece::Media` stay `parse_special`
                        // while untrusted literal text mentioning media tokens never becomes
                        // `parse_special`.
                        let joined = join_assistant_pieces(&pieces);
                        if let Some(first_close) = joined.find(THINK_CLOSE) {
                            let rc_start = joined[..first_close]
                                .rfind(THINK_OPEN)
                                .map_or(0, |open_pos| open_pos + THINK_OPEN.len());
                            let tail_start = joined
                                .rfind(THINK_CLOSE)
                                .map_or(joined.len(), |last_pos| last_pos + THINK_CLOSE.len());
                            out.push_added_tag(THINK_OPEN)?;
                            if keep_reasoning {
                                push_assistant_range_with_media(
                                    &mut out,
                                    &pieces,
                                    rc_start..first_close,
                                )?;
                            }
                            out.push_added_tag(THINK_CLOSE)?;
                            let trimmed_tail = trim_byte_range(&joined, tail_start..joined.len());
                            if !trimmed_tail.is_empty() {
                                push_assistant_range_with_media(&mut out, &pieces, trimmed_tail)?;
                            }
                        } else {
                            out.push_added_tag(THINK_OPEN)?;
                            out.push_added_tag(THINK_CLOSE)?;
                            append_trimmed_assistant_pieces(&mut out, &pieces)?;
                        }
                    }
                }
                if let Some(ref tool_calls) = msg.tool_calls {
                    for tc in tool_calls {
                        render_assistant_tool_call(&mut out, tc)?;
                    }
                }
                message_ends[idx] = out.len();
                idx += 1;
            }
            "tool" => {
                // Consecutive `tool` messages share one `<|observation|>` header and may
                // reorder their `<tool_response>` bodies against `messages[block_start - 1]`.
                let block_start = idx;
                let mut block_end = idx;
                while block_end + 1 < req.messages.len()
                    && req.messages[block_end + 1].role == "tool"
                {
                    block_end += 1;
                }
                out.push_role_opener(ROLE_OBSERVATION)?;
                // Anchor every tool message in the run right after `<|observation|>` so its
                // cumulative token bound remains a lower bound even if a later request
                // appends another tool result that reorders earlier in the run.
                let obs_boundary = out.len();
                render_tool_run(
                    &mut out,
                    &mut prepared_tools,
                    &req.messages,
                    block_start,
                    block_end,
                )?;
                for slot in &mut message_ends[block_start..=block_end] {
                    *slot = obs_boundary;
                }
                idx = block_end + 1;
            }
            other => {
                return Err(format!("unsupported message role `{other}`"));
            }
        }
    }

    // 4. Generation prompt (`chat_template.jinja` lines 254-256).
    // `GLM-5.3-Flash`'s template always appends `<|assistant|><think>` when
    // `add_generation_prompt` is true; `enable_thinking` is not read by the template.
    if add_generation_prompt {
        out.push_role_opener(ROLE_ASSISTANT)?;
        out.push_added_tag(THINK_OPEN)?;
    }

    Ok(RenderedChatPrompt {
        segments: out.segs,
        message_end_segments: message_ends,
        chain_element_of,
        render_flags: RenderFlags {
            enable_thinking: true,
            preserve_thinking: !clear_thinking,
            reasoning_effort: Some(reasoning_effort),
            add_generation_prompt,
        },
        started_in_think: add_generation_prompt,
        has_tools,
        tool_schemas,
        emitted_images: out.emitted_images,
    })
}

fn join_assistant_pieces(pieces: &[AssistantPiece]) -> String {
    let mut s = String::new();
    for piece in pieces {
        match piece {
            AssistantPiece::Literal(t) => s.push_str(t),
            AssistantPiece::Media(tag, _) => s.push_str(tag),
        }
    }
    s
}

/// Computes the byte sub-range of `range` inside `joined` after stripping leading and
/// trailing Python `str.strip()` whitespace (`template_trim`).
fn trim_byte_range(joined: &str, range: std::ops::Range<usize>) -> std::ops::Range<usize> {
    let sub = &joined[range.clone()];
    let trimmed = template_trim(sub);
    if trimmed.is_empty() {
        return range.start..range.start;
    }
    let lead = trimmed.as_ptr() as usize - sub.as_ptr() as usize;
    let start = range.start + lead;
    start..(start + trimmed.len())
}

/// Emits `pieces` trimmed with Python `str.strip()` (`template_trim`), keeping media
/// placeholders in `parse_special: true` segments and untrusted text in `parse_special: false`.
fn append_trimmed_assistant_pieces(
    out: &mut PromptBuilder,
    pieces: &[AssistantPiece],
) -> Result<(), String> {
    if pieces.is_empty() {
        return Ok(());
    }
    if let [AssistantPiece::Literal(text)] = pieces {
        let trimmed = template_trim(text);
        if !trimmed.is_empty() {
            out.push_literal(trimmed)?;
        }
        return Ok(());
    }
    let joined = join_assistant_pieces(pieces);
    let trimmed = trim_byte_range(&joined, 0..joined.len());
    if !trimmed.is_empty() {
        push_assistant_range_with_media(out, pieces, trimmed)?;
    }
    Ok(())
}

/// Emits `range` of `join_assistant_pieces(pieces)`, preserving `parse_special: true`
/// strictly for whole spans originating from [`AssistantPiece::Media`] and
/// `parse_special: false` for spans originating from [`AssistantPiece::Literal`].
fn push_assistant_range_with_media(
    out: &mut PromptBuilder,
    pieces: &[AssistantPiece],
    range: std::ops::Range<usize>,
) -> Result<(), String> {
    if range.is_empty() {
        return Ok(());
    }
    let mut cursor = 0usize;
    for piece in pieces {
        let (text, is_media, image_part) = match piece {
            AssistantPiece::Literal(t) => (t.as_str(), false, None),
            AssistantPiece::Media(tag, img) => (*tag, true, img.as_ref()),
        };
        let next = cursor + text.len();
        let seg_lo = range.start.max(cursor);
        let seg_hi = range.end.min(next);
        if seg_lo < seg_hi {
            let sub = &text[seg_lo - cursor..seg_hi - cursor];
            if is_media && sub == text {
                if let Some(img) = image_part {
                    out.push_image_placeholder(&img.kind, &img.fields)?;
                } else {
                    out.push_added_tag(sub)?;
                }
            } else {
                out.push_literal(sub)?;
            }
        }
        cursor = next;
    }
    Ok(())
}

/// Renders a contiguous run of `tool` messages `messages[block_start..=block_end]`,
/// reordering results to match `messages[block_start - 1].tool_calls` when every ID is
/// non-empty, unique, and matched (`chat_template.jinja` lines 172-249).
fn render_tool_run<'a>(
    out: &mut PromptBuilder,
    tools: &mut PreparedTools<'a>,
    messages: &'a [ChatMessage],
    block_start: usize,
    block_end: usize,
) -> Result<(), String> {
    struct ResultItem {
        id: String,
        msg_idx: usize,
        entry_idx: Option<usize>,
    }

    let mut res_items: Vec<ResultItem> = Vec::new();
    for (offset, msg) in messages[block_start..=block_end].iter().enumerate() {
        let k = block_start + offset;
        if is_list_of_outputs(msg) {
            if let Some(MessageContent::Parts(ref parts)) = msg.content {
                for (entry_idx, entry) in parts.iter().enumerate() {
                    let id = match entry {
                        ContentPart::Object { extra, .. } => id_from_extra(extra)?,
                        ContentPart::Text(_) => String::new(),
                    };
                    res_items.push(ResultItem {
                        id,
                        msg_idx: k,
                        entry_idx: Some(entry_idx),
                    });
                }
            }
        } else {
            res_items.push(ResultItem {
                id: id_from_extra(&msg.extra)?,
                msg_idx: k,
                entry_idx: None,
            });
        }
    }

    let prev_tool_calls = if block_start > 0 && messages[block_start - 1].role == "assistant" {
        messages[block_start - 1]
            .tool_calls
            .as_deref()
            .filter(|tcs| !tcs.is_empty())
    } else {
        None
    };

    let tc_ids: Option<Vec<String>> = match prev_tool_calls {
        Some(tcs) => Some(
            tcs.iter()
                .map(|tc| id_from_extra(&tc.extra))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        None => None,
    };

    let ordered_indices: Option<Vec<usize>> = tc_ids.as_deref().and_then(|tc_ids| {
        if res_items.iter().any(|r| r.id.is_empty()) || tc_ids.iter().any(String::is_empty) {
            return None;
        }
        let mut res_by_id: HashMap<&str, usize> = HashMap::with_capacity(res_items.len());
        for (idx, item) in res_items.iter().enumerate() {
            if res_by_id.insert(item.id.as_str(), idx).is_some() {
                return None;
            }
        }
        let mut unique_tcs: HashSet<&str> = HashSet::with_capacity(tc_ids.len());
        for tc_id in tc_ids {
            if !unique_tcs.insert(tc_id.as_str()) {
                return None;
            }
        }
        if !res_items.iter().all(|r| unique_tcs.contains(r.id.as_str())) {
            return None;
        }
        // Every result ID is unique and appears in the unique `tc_ids` list: emit matching
        // results in the order their IDs appear in `tc_ids` in O(n + m) time.
        let mut indices = Vec::with_capacity(res_items.len());
        for tc_id in tc_ids {
            if let Some(&pos) = res_by_id.get(tc_id.as_str()) {
                indices.push(pos);
            }
        }
        Some(indices)
    });

    if let Some(order) = ordered_indices {
        for pos in order {
            let item = &res_items[pos];
            let msg = &messages[item.msg_idx];
            match item.entry_idx {
                Some(eidx) => {
                    if let Some(MessageContent::Parts(ref parts)) = msg.content
                        && let Some(entry) = parts.get(eidx)
                    {
                        render_tool_output_entry(out, tools, entry)?;
                    }
                }
                None => render_whole_tool_message(out, tools, msg)?,
            }
        }
    } else {
        for msg in &messages[block_start..=block_end] {
            render_whole_tool_message(out, tools, msg)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use fwe_formats::gguf::GgufFile;
    use fwe_formats::tokenizer::BpeTokenizer;
    use fwe_runtime::grammar::{Grammar, GrammarSampler, GrammarVocab};
    use serde::Deserialize;
    use serde_json::{Value, json};

    use super::*;
    use crate::chat::{
        ChatDialect, Glm5Next, StreamContentSplitter, ToolCallGrammar, ToolParamSchemas,
        encode_segments, select_chat_dialect,
    };
    use crate::tool_grammar::build_tool_call_grammar;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[derive(Debug, Deserialize)]
    struct OracleCase {
        name: String,
        request_json: String,
        expected: String,
    }

    fn glm4_fixture_tokenizer() -> Result<BpeTokenizer, Box<dyn std::error::Error>> {
        let bytes = fwe_glm5_fixture::glm4_tokenizer_gguf()?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("glm4_tok.gguf");
        std::fs::write(&path, bytes)?;
        let mut gguf = GgufFile::open(&path)?;
        Ok(BpeTokenizer::from_gguf(&mut gguf)?)
    }

    #[test]
    fn corpus_matches_huggingface_jinja_oracle_bytes_and_token_ids() -> TestResult {
        let cases: Vec<OracleCase> =
            serde_json::from_str(include_str!("testdata/glm5_chat_template_cases.json"))?;
        assert!(
            cases.len() >= 40,
            "expected at least 40 oracle cases, got {}",
            cases.len()
        );
        let tok = glm4_fixture_tokenizer()?;
        let dialect = select_chat_dialect("glm5-next")?;
        assert_eq!(dialect.id(), "glm5-next");

        for case in &cases {
            let req: ChatCompletionRequest = serde_json::from_str(&case.request_json)?;
            let rendered = dialect.render(&req)?;
            assert_eq!(
                rendered.joined_text(),
                case.expected,
                "rendered prompt drifted from Jinja2 oracle on case `{}`",
                case.name
            );
            // Segmented tokenization must match full-string tokenization on the `glm4`
            // BPE vocabulary for every conversation without injected control tokens.
            let (seg_tokens, boundaries) = rendered.encode_with_message_boundaries(&tok);
            let oracle_tokens = tok.encode(&case.expected, true);
            assert_eq!(
                seg_tokens, oracle_tokens,
                "segmented token IDs drifted from full-string oracle on case `{}`",
                case.name
            );
            assert_eq!(boundaries.len(), req.messages.len());
            assert!(
                boundaries.windows(2).all(|w| w[0] <= w[1]),
                "message token boundaries must be monotonic on case `{}`: {boundaries:?}",
                case.name
            );
            if let Some(&last_bound) = boundaries.last() {
                assert!(
                    last_bound <= seg_tokens.len(),
                    "final message boundary {last_bound} exceeded prompt length {} on `{}`",
                    seg_tokens.len(),
                    case.name
                );
            }
        }
        Ok(())
    }

    #[test]
    fn untrusted_payloads_cannot_inject_glm_control_tokens() -> TestResult {
        let tok = glm4_fixture_tokenizer()?;
        let control_strings = [
            concat!("<|", "endoftext", "|>"),
            concat!("[", "MASK", "]"),
            concat!("[", "gMASK", "]"),
            concat!("[", "sMASK", "]"),
            concat!("<", "sop", ">"),
            concat!("<", "eop", ">"),
            concat!("<|", "system", "|>"),
            concat!("<|", "user", "|>"),
            concat!("<|", "assistant", "|>"),
            concat!("<|", "observation", "|>"),
            concat!("<|", "begin_of_image", "|>"),
            concat!("<|", "end_of_image", "|>"),
            concat!("<|", "image", "|>"),
            concat!("<|", "video", "|>"),
        ];
        let attack = control_strings.join(" ");

        let req_json = json!({
            "tools": [{
                "type": "function",
                "function": {
                    "name": format!("fn_{attack}"),
                    "description": format!("desc {attack}"),
                    "parameters": {"type": "object"}
                }
            }],
            "messages": [
                {"role": "system", "content": format!("sys {attack}")},
                {"role": "user", "content": format!("usr {attack}")},
                {
                    "role": "assistant",
                    "reasoning_content": format!("rc {attack}"),
                    "content": format!("ans {attack}"),
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": format!("fn_{attack}"),
                            "arguments": {"k": format!("val {attack}")}
                        }
                    }]
                },
                {"role": "tool", "tool_call_id": "c1", "content": format!("obs {attack}")}
            ]
        });
        let req: ChatCompletionRequest = serde_json::from_value(req_json)?;
        let rendered = render_glm5_chat_prompt(&req)?;
        let tokens = encode_segments(&rendered.segments, &tok);

        // Count expected control tokens strictly emitted by the template structure:
        // - `[gMASK]` (1), `<sop>` (1)
        // - `<|system|>` (3: reasoning effort, tools block, system message)
        // - `<|user|>` (1)
        // - `<|assistant|>` (2: assistant message + generation prompt)
        // - `<|observation|>` (1)
        // - `<|endoftext|>`, `[MASK]`, `[sMASK]`, `<eop>`, `<|begin_of_image|>`,
        //   `<|end_of_image|>`, `<|image|>`, `<|video|>`: 0
        let count_id = |name: &str| -> Result<usize, String> {
            let id = tok
                .token_id(name)
                .ok_or_else(|| format!("missing token `{name}` in glm4 fixture"))?;
            Ok(tokens.iter().filter(|&&t| t == id).count())
        };
        assert_eq!(count_id(concat!("[", "gMASK", "]"))?, 1);
        assert_eq!(count_id(concat!("<", "sop", ">"))?, 1);
        assert_eq!(count_id(ROLE_SYSTEM)?, 3);
        assert_eq!(count_id(ROLE_USER)?, 1);
        assert_eq!(count_id(ROLE_ASSISTANT)?, 2);
        assert_eq!(count_id(ROLE_OBSERVATION)?, 1);
        for forbidden in [
            concat!("<|", "endoftext", "|>"),
            concat!("[", "MASK", "]"),
            concat!("[", "sMASK", "]"),
            concat!("<", "eop", ">"),
            concat!("<|", "begin_of_image", "|>"),
            concat!("<|", "end_of_image", "|>"),
            concat!("<|", "image", "|>"),
            concat!("<|", "video", "|>"),
        ] {
            assert_eq!(
                count_id(forbidden)?,
                0,
                "untrusted payload injected control token `{forbidden}`"
            );
        }

        // Stop tokens include all three GLM-5.3-Flash EOS IDs (`<|endoftext|>`, `<|user|>`,
        // `<|observation|>`) without duplicates.
        let stops = Glm5Next.stop_token_ids(&tok, 0);
        let expected_stops = vec![
            tok.token_id(concat!("<|", "endoftext", "|>"))
                .ok_or("endoftext")?,
            tok.token_id(ROLE_USER).ok_or("user")?,
            tok.token_id(ROLE_OBSERVATION).ok_or("observation")?,
        ];
        assert_eq!(stops, expected_stops);
        Ok(())
    }

    #[test]
    fn openai_string_and_omitted_tool_arguments_match_object_form() -> TestResult {
        // Raw `chat_template.jinja` calls `.items()` on `tc.arguments` and therefore only
        // accepts Python dicts; OpenAI chat requests encode `arguments` as a JSON string
        // (or omit / pass `null` / `""` on zero-argument calls). Verify the extension
        // produces the exact render of the corresponding insertion-ordered JSON object.
        let as_string: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "messages": [
                    {"role": "user", "content": "Run"},
                    {
                        "role": "assistant",
                        "reasoning_content": "Calling tools.",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "edit",
                                    "arguments": "{\"zeta\": 1, \"alpha\": \"two\\nlines\", \"nested\": {\"second\": true, \"first\": [1, 2]}}"
                                }
                            },
                            {"id": "c2", "type": "function", "function": {"name": "noop_empty", "arguments": "   "}},
                            {"id": "c3", "type": "function", "function": {"name": "noop_null", "arguments": null}},
                            {"id": "c4", "type": "function", "function": {"name": "noop_omitted"}}
                        ]
                    }
                ]
            }"#,
        )?;
        let as_object: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "messages": [
                    {"role": "user", "content": "Run"},
                    {
                        "role": "assistant",
                        "reasoning_content": "Calling tools.",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "edit",
                                    "arguments": {"zeta": 1, "alpha": "two\nlines", "nested": {"second": true, "first": [1, 2]}}
                                }
                            },
                            {"id": "c2", "type": "function", "function": {"name": "noop_empty", "arguments": {}}},
                            {"id": "c3", "type": "function", "function": {"name": "noop_null", "arguments": {}}},
                            {"id": "c4", "type": "function", "function": {"name": "noop_omitted", "arguments": {}}}
                        ]
                    }
                ]
            }"#,
        )?;
        let rendered_str = render_glm5_chat_prompt(&as_string)?;
        let rendered_obj = render_glm5_chat_prompt(&as_object)?;
        assert_eq!(rendered_str.joined_text(), rendered_obj.joined_text());
        assert!(
            rendered_str.joined_text().contains(
                "<tool_call>edit<arg_key>zeta</arg_key><arg_value>1</arg_value><arg_key>alpha</arg_key><arg_value>two\nlines</arg_value><arg_key>nested</arg_key><arg_value>{\"second\": true, \"first\": [1, 2]}</arg_value></tool_call><tool_call>noop_empty</tool_call><tool_call>noop_null</tool_call><tool_call>noop_omitted</tool_call>"
            )
        );
        Ok(())
    }

    #[test]
    fn rejects_invalid_glm_requests_cleanly() {
        for bad in [
            r#"{"messages":[]}"#,
            r#"{"messages":[{"role":"developer","content":"x"}]}"#,
            r#"{"messages":[{"role":"wizard","content":"x"}]}"#,
            r#"{"tools":[123],"messages":[{"role":"user","content":"hi"}]}"#,
            r#"{"tools":[{"function":null}],"messages":[{"role":"user","content":"hi"}]}"#,
            r#"{"messages":[{"role":"tool","content":[{"type":"tool_reference","name":"f"}]}]}"#,
            r#"{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"   ","arguments":{}}}]}]}"#,
            r#"{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"not-json"}}]}]}"#,
            r#"{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"[1,2]"}}]}]}"#,
            r#"{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":42}}]}]}"#,
            r#"{"messages":[{"role":"tool","content":[{"tool_call_id":"a","output":{"k":1}}]}]}"#,
            r#"{"messages":[{"role":"tool","content":[{"tool_call_id":"a","output":[["x"]]}]}]}"#,
            r#"{"messages":[{"role":"tool","content":[{"tool_call_id":"a","output":[{"type":"text","text":{"d":1}}]}]}]}"#,
            r#"{"messages":[{"role":"tool","content":[{"tool_call_id":"a","output":[{"type":"text","text":7}]}]}]}"#,
            r#"{"messages":[{"role":"tool","content":[{"tool_call_id":"a","output":[{"type":9,"text":"x"}]}]}]}"#,
            r#"{"messages":[{"role":"tool","tool_call_id":["x"],"content":"r"}]}"#,
            r#"{"messages":[{"role":"assistant","content":"","tool_calls":[{"id":{"k":1},"function":{"name":"f","arguments":{}}}]},{"role":"tool","tool_call_id":"a","content":"r"}]}"#,
        ] {
            let parsed: Result<ChatCompletionRequest, _> = serde_json::from_str(bad);
            if let Ok(req) = parsed {
                assert!(
                    render_glm5_chat_prompt(&req).is_err(),
                    "expected render error for `{bad}`"
                );
            }
        }
    }

    #[test]
    fn glm5_splitter_preserves_newlines_nested_tags_and_streams_byte_by_byte() -> TestResult {
        let mut schemas = ToolParamSchemas::new();
        let mut edit_params = BTreeMap::new();
        edit_params.insert("path".to_owned(), "string".to_owned());
        edit_params.insert("content".to_owned(), "string".to_owned());
        edit_params.insert("line".to_owned(), "integer".to_owned());
        edit_params.insert("create".to_owned(), "boolean".to_owned());
        edit_params.insert("tags".to_owned(), "array".to_owned());
        edit_params.insert("meta".to_owned(), "object".to_owned());
        schemas.insert("edit_file".to_owned(), edit_params);
        schemas.insert("read_diff".to_owned(), BTreeMap::new());

        // Exercises:
        // 1. Multi-line reasoning before `</think>`,
        // 2. Leading and trailing `\n` inside a GLM `<arg_value>` string (which must NOT be
        //    stripped, unlike ChatML `<parameter=k>\n...\n</parameter>`),
        // 3. Literal `<tool_call>` and `</tool_call>` substrings inside `<arg_value>`,
        // 4. Integer, boolean, array, and object coercion,
        // 5. Back-to-back parallel zero-arg call `<tool_call>read_diff</tool_call>` with no
        //    intervening whitespace.
        let inner_body =
            format!("\nfn tag() -> &'static str {{ \"{TOOL_CALL_OPEN}{TOOL_CALL_CLOSE}\" }}\n");
        let stream_text = format!(
            "Step 1\nStep 2{THINK_CLOSE}\
             {TOOL_CALL_OPEN}edit_file\
             {ARG_KEY_OPEN}path{ARG_KEY_CLOSE}{ARG_VALUE_OPEN}src/lib.rs{ARG_VALUE_CLOSE}\
             {ARG_KEY_OPEN}content{ARG_KEY_CLOSE}{ARG_VALUE_OPEN}{inner_body}{ARG_VALUE_CLOSE}\
             {ARG_KEY_OPEN}line{ARG_KEY_CLOSE}{ARG_VALUE_OPEN}17{ARG_VALUE_CLOSE}\
             {ARG_KEY_OPEN}create{ARG_KEY_CLOSE}{ARG_VALUE_OPEN}false{ARG_VALUE_CLOSE}\
             {ARG_KEY_OPEN}tags{ARG_KEY_CLOSE}{ARG_VALUE_OPEN}[\"a\", \"b\"]{ARG_VALUE_CLOSE}\
             {ARG_KEY_OPEN}meta{ARG_KEY_CLOSE}{ARG_VALUE_OPEN}{{\"ok\": true, \"alpha\": 1}}{ARG_VALUE_CLOSE}\
             {ARG_KEY_OPEN}untyped_extra{ARG_KEY_CLOSE}{ARG_VALUE_OPEN}{{\"zeta\": [true, {{\"second\": 2, \"first\": 1}}], \"beta\": 0}}{ARG_VALUE_CLOSE}\
             {TOOL_CALL_CLOSE}\
             {TOOL_CALL_OPEN}read_diff{TOOL_CALL_CLOSE}"
        );

        // Stream 1 UTF-8 scalar at a time to exercise every partial-delimiter boundary.
        let mut sp = StreamContentSplitter::new(
            true,
            true,
            Vec::new(),
            schemas,
            0xbeef,
            ToolCallGrammar::GLM5,
        );
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut buf = [0u8; 4];
        for ch in stream_text.chars() {
            let s = ch.encode_utf8(&mut buf);
            let d = sp.push_text(s);
            reasoning.push_str(&d.reasoning);
            content.push_str(&d.content);
        }
        let (tail, calls) = sp.finish();
        reasoning.push_str(&tail.reasoning);
        content.push_str(&tail.content);

        assert_eq!(reasoning, "Step 1\nStep 2");
        assert_eq!(content, "");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "edit_file");
        let parsed_ordered = ChatJson::parse(&calls[0].function.arguments)?;
        let top_keys: Vec<&str> = parsed_ordered
            .as_object()
            .ok_or("arguments object")?
            .iter()
            .map(|(k, _)| k.as_str())
            .collect();
        assert_eq!(
            top_keys,
            vec![
                "path",
                "content",
                "line",
                "create",
                "tags",
                "meta",
                "untyped_extra"
            ],
            "GLM splitter must preserve non-alphabetical emitted argument order"
        );
        let meta_keys: Vec<&str> = parsed_ordered
            .as_object()
            .and_then(|m| m.iter().find(|(k, _)| k == "meta"))
            .and_then(|(_, v)| v.as_object())
            .ok_or("meta object")?
            .iter()
            .map(|(k, _)| k.as_str())
            .collect();
        assert_eq!(meta_keys, vec!["ok", "alpha"]);
        let untyped_extra_obj = parsed_ordered
            .as_object()
            .and_then(|m| m.iter().find(|(k, _)| k == "untyped_extra"))
            .and_then(|(_, v)| v.as_object())
            .ok_or("untyped_extra object")?;
        let untyped_keys: Vec<&str> = untyped_extra_obj.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(
            untyped_keys,
            vec!["zeta", "beta"],
            "untyped nested JSON object coercion must also preserve emitted key order"
        );
        let untyped_inner_keys: Vec<&str> = untyped_extra_obj[0]
            .1
            .as_array()
            .and_then(|arr| arr.get(1))
            .and_then(ChatJson::as_object)
            .ok_or("untyped inner object")?
            .iter()
            .map(|(k, _)| k.as_str())
            .collect();
        assert_eq!(untyped_inner_keys, vec!["second", "first"]);
        let args0: Value = serde_json::from_str(&calls[0].function.arguments)?;
        assert_eq!(args0["path"], json!("src/lib.rs"));
        assert_eq!(args0["content"], json!(inner_body));
        assert_eq!(args0["line"], json!(17));
        assert_eq!(args0["create"], json!(false));
        assert_eq!(args0["tags"], json!(["a", "b"]));
        assert_eq!(args0["meta"], json!({"ok": true, "alpha": 1}));

        assert_eq!(calls[1].function.name, "read_diff");
        assert_eq!(calls[1].function.arguments, "{}");
        Ok(())
    }

    #[test]
    fn glm5_tool_call_grammar_accepts_compact_parallel_and_zero_arg_calls() -> TestResult {
        let mut pieces: Vec<Vec<u8>> = (0u8..=255).map(|b| vec![b]).collect();
        pieces.push(Vec::new()); // 256: EOG
        let vocab = Arc::new(GrammarVocab::new(pieces, &[256])?);

        let tools = [
            json!({
                "type": "function",
                "function": {
                    "name": "special_fn",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "arg1": {"type": "integer"},
                            "note": {"type": "string"}
                        },
                        "required": ["arg1"],
                        "additionalProperties": false
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "no_args",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": false
                    }
                }
            }),
        ];
        let allowed = ["special_fn".to_owned(), "no_args".to_owned()];
        let gbnf = build_tool_call_grammar(
            &tools,
            &allowed,
            &ToolCallGrammar::GLM5,
            true,
            Some(THINK_CLOSE),
        )?;
        let grammar = Arc::new(Grammar::compile(&gbnf, "root", Some(&vocab))?);

        let matches = |text: &str| -> Result<bool, Box<dyn std::error::Error>> {
            let mut sampler = GrammarSampler::new(Arc::clone(&grammar), Arc::clone(&vocab));
            for &b in text.as_bytes() {
                let tok = u32::from(b);
                if !sampler.allows(tok) {
                    return Ok(false);
                }
                sampler.accept(tok)?;
            }
            Ok(sampler.allows(256))
        };

        let valid_parallel = format!(
            "Thinking first.{THINK_CLOSE}\
             {TOOL_CALL_OPEN}special_fn\
             {ARG_KEY_OPEN}arg1{ARG_KEY_CLOSE}{ARG_VALUE_OPEN}42{ARG_VALUE_CLOSE}\
             {ARG_KEY_OPEN}note{ARG_KEY_CLOSE}{ARG_VALUE_OPEN}line1\n{TOOL_CALL_CLOSE} ok{ARG_VALUE_CLOSE}\
             {TOOL_CALL_CLOSE}\
             {TOOL_CALL_OPEN}no_args{TOOL_CALL_CLOSE}"
        );
        assert!(matches(&valid_parallel)?);

        let missing_required =
            format!("ok{THINK_CLOSE}{TOOL_CALL_OPEN}special_fn{TOOL_CALL_CLOSE}");
        assert!(!matches(&missing_required)?);

        let wrong_type = format!(
            "ok{THINK_CLOSE}{TOOL_CALL_OPEN}special_fn\
             {ARG_KEY_OPEN}arg1{ARG_KEY_CLOSE}{ARG_VALUE_OPEN}not_int{ARG_VALUE_CLOSE}\
             {TOOL_CALL_CLOSE}"
        );
        assert!(!matches(&wrong_type)?);
        Ok(())
    }

    #[test]
    fn stop_tokens_fallback_media_inline_think_isolation_and_2mib_bounds() -> TestResult {
        // 1. On an EOS-less tokenizer, `Glm5Next::stop_token_ids` seeds `fallback_eos` and
        //    adds `<|endoftext|>`, `<|user|>`, and `<|observation|>` by token lookup without
        //    duplicating `fallback_eos` when it already matches one of them.
        let tok_no_eos = BpeTokenizer::byte_level(
            &[
                concat!("<|", "endoftext", "|>"),
                ROLE_USER,
                ROLE_OBSERVATION,
            ],
            None,
        )?;
        let eot_id = tok_no_eos
            .token_id(concat!("<|", "endoftext", "|>"))
            .ok_or("eot")?;
        let user_id = tok_no_eos.token_id(ROLE_USER).ok_or("user")?;
        let obs_id = tok_no_eos.token_id(ROLE_OBSERVATION).ok_or("obs")?;
        assert_eq!(
            Glm5Next.stop_token_ids(&tok_no_eos, 77),
            vec![77, eot_id, user_id, obs_id]
        );
        assert_eq!(
            Glm5Next.stop_token_ids(&tok_no_eos, user_id),
            vec![user_id, eot_id, obs_id]
        );

        // 2. Assistant multimodal content with inline `</think>`: a real `{"type":"image"}`
        //    part before `</think>` emits `<|image|>` as a control token, while an identical
        //    literal `<|begin_of_image|><|image|><|end_of_image|>` text part after `</think>`
        //    remains in `parse_special: false` and never injects `<|image|>`.
        let glm_tok = glm4_fixture_tokenizer()?;
        let image_id = glm_tok
            .token_id(concat!("<|", "image", "|>"))
            .ok_or("image token")?;
        let media_req: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": format!("thought{THINK_CLOSE}{IMAGE_PLACEHOLDER}")}
                    ]
                },
                {"role": "user", "content": "follow"}
            ]
        }))?;
        let rendered_keep = render_glm5_chat_prompt(&media_req)?;
        let toks_keep = encode_segments(&rendered_keep.segments, &glm_tok);
        assert_eq!(
            toks_keep.iter().filter(|&&t| t == image_id).count(),
            1,
            "only the real image part may emit the `<|image|>` control token"
        );
        let mut media_cleared = media_req;
        media_cleared.clear_thinking = Some(true);
        let rendered_clear = render_glm5_chat_prompt(&media_cleared)?;
        let toks_clear = encode_segments(&rendered_clear.segments, &glm_tok);
        assert_eq!(
            toks_clear.iter().filter(|&&t| t == image_id).count(),
            0,
            "clearing reasoning before last user turn must drop the reasoning image token too"
        );

        // 3. Reorderable `tool` runs anchor `message_end_segments` right after `<|observation|>`
        //    so extending the run with an earlier-ordered `tool_call_id` preserves the prefix
        //    tokens through the tool message's reported boundary.
        let short_req: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [
                {"role": "user", "content": "run"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "f1", "arguments": {}}},
                        {"id": "c2", "function": {"name": "f2", "arguments": {}}}
                    ]
                },
                {"role": "tool", "tool_call_id": "c2", "content": "long_second_result_payload"}
            ]
        }))?;
        let extended_req: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [
                {"role": "user", "content": "run"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "f1", "arguments": {}}},
                        {"id": "c2", "function": {"name": "f2", "arguments": {}}}
                    ]
                },
                {"role": "tool", "tool_call_id": "c2", "content": "long_second_result_payload"},
                {"role": "tool", "tool_call_id": "c1", "content": "short"}
            ]
        }))?;
        let (short_toks, short_bounds) =
            render_glm5_chat_prompt(&short_req)?.encode_with_message_boundaries(&glm_tok);
        let (ext_toks, ext_bounds) =
            render_glm5_chat_prompt(&extended_req)?.encode_with_message_boundaries(&glm_tok);
        assert_eq!(short_bounds[2], ext_bounds[2]);
        assert_eq!(
            &short_toks[..short_bounds[2]],
            &ext_toks[..short_bounds[2]],
            "tool message boundary must sit before reordered `<tool_response>` bodies"
        );

        // 4. `ChatMl` (`TaggedFunction`) closes on the first `</tool_call>` when a
        //    malformed parameter omits `</parameter>` (without swallowing trailing prose
        //    or a following tool call), and `Glm5Next` (`BareNameKeyValue`) likewise
        //    recovers trailing prose and later tool calls at EOF if an `<arg_value>` was
        //    left unclosed before `</tool_call>`.
        let mut chatml_schemas = ToolParamSchemas::new();
        let mut p = BTreeMap::new();
        p.insert("n".to_owned(), "integer".to_owned());
        chatml_schemas.insert("g".to_owned(), p.clone());
        let mut chatml_sp = StreamContentSplitter::new(
            false,
            true,
            Vec::new(),
            chatml_schemas,
            1,
            ToolCallGrammar::CHATML,
        );
        let chatml_stream = format!(
            "{TOOL_CALL_OPEN}\n<function=f>\n<parameter=s>\nv\n</function>\n{TOOL_CALL_CLOSE}\nDone. {TOOL_CALL_OPEN}\n<function=g>\n<parameter=n>\n1\n</parameter>\n</function>\n{TOOL_CALL_CLOSE}"
        );
        let d_chatml = chatml_sp.push_text(&chatml_stream);
        let (rem_chatml, chatml_calls) = chatml_sp.finish();
        assert_eq!(
            format!("{}{}", d_chatml.content, rem_chatml.content),
            "\nDone. "
        );
        assert_eq!(chatml_calls.len(), 2);
        assert_eq!(chatml_calls[0].function.name, "f");
        assert_eq!(chatml_calls[0].function.arguments, "{}");
        assert_eq!(chatml_calls[1].function.name, "g");
        assert_eq!(chatml_calls[1].function.arguments, "{\"n\":1}");

        let glm_schemas = ToolParamSchemas::new();
        let mut glm_sp = StreamContentSplitter::new(
            false,
            true,
            Vec::new(),
            glm_schemas,
            2,
            ToolCallGrammar::GLM5,
        );
        let glm_malformed = format!(
            "{TOOL_CALL_OPEN}f{ARG_KEY_OPEN}ok{ARG_KEY_CLOSE}{ARG_VALUE_OPEN}yes{ARG_VALUE_CLOSE}{ARG_KEY_OPEN}broken{ARG_KEY_CLOSE}{ARG_VALUE_OPEN}unclosed{TOOL_CALL_CLOSE}Done. {TOOL_CALL_OPEN}noop{TOOL_CALL_CLOSE}"
        );
        let d_glm = glm_sp.push_text(&glm_malformed);
        let (rem_glm, glm_calls) = glm_sp.finish();
        assert_eq!(format!("{}{}", d_glm.content, rem_glm.content), "Done. ");
        assert_eq!(glm_calls.len(), 2);
        assert_eq!(glm_calls[0].function.name, "f");
        assert_eq!(glm_calls[0].function.arguments, "{\"ok\":\"yes\"}");
        assert_eq!(glm_calls[1].function.name, "noop");
        assert_eq!(glm_calls[1].function.arguments, "{}");

        // 5. Order-insensitive and Python-numeric `tool_reference` name matching:
        //    - reordering flat AND nested object/array-of-object keys inside a
        //      `tool_reference.name` matches the same tool and emits identical prompt bytes;
        //    - `1 == 1.0 == true` matches Python's `==`, while `(1<<53) + 1`
        //      (`9007199254740993`) does not falsely match `9007199254740992.0`;
        //    - `"name": null` does not falsely match a nameless tool (`Undefined != None`).
        let ref_req_ab: ChatCompletionRequest = serde_json::from_str(
            r#"{"tools":[{"function":{"name":{"a":1,"b":{"y":2,"x":[{"q":1,"p":0}]}},"description":"obj","defer_loading":true}},{"function":{"name":1,"description":"num","defer_loading":true}},{"function":{"name":9007199254740992.0,"description":"two53","defer_loading":true}},{"function":{"description":"nameless","defer_loading":true}}],"messages":[{"role":"tool","content":[{"type":"tool_reference","name":{"a":1,"b":{"y":2,"x":[{"q":1,"p":0}]}}},{"type":"tool_reference","name":1.0},{"type":"tool_reference","name":true},{"type":"tool_reference","name":9007199254740993},{"type":"tool_reference","name":9007199254740992},{"type":"tool_reference","name":null}]}]}"#,
        )?;
        let ref_req_ba: ChatCompletionRequest = serde_json::from_str(
            r#"{"tools":[{"function":{"name":{"a":1,"b":{"y":2,"x":[{"q":1,"p":0}]}},"description":"obj","defer_loading":true}},{"function":{"name":1,"description":"num","defer_loading":true}},{"function":{"name":9007199254740992.0,"description":"two53","defer_loading":true}},{"function":{"description":"nameless","defer_loading":true}}],"messages":[{"role":"tool","content":[{"type":"tool_reference","name":{"b":{"x":[{"p":0,"q":1}],"y":2},"a":1}},{"type":"tool_reference","name":1.0},{"type":"tool_reference","name":true},{"type":"tool_reference","name":9007199254740993},{"type":"tool_reference","name":9007199254740992},{"type":"tool_reference","name":null}]}]}"#,
        )?;
        let rendered_ref_ab = render_glm5_chat_prompt(&ref_req_ab)?.joined_text();
        let rendered_ref_ba = render_glm5_chat_prompt(&ref_req_ba)?.joined_text();
        assert_eq!(rendered_ref_ab, rendered_ref_ba);
        assert!(
            rendered_ref_ab.contains(
                "<tool_response><tools>\n{\"name\": {\"a\": 1, \"b\": {\"y\": 2, \"x\": [{\"q\": 1, \"p\": 0}]}}, \"description\": \"obj\"}\n{\"name\": 1, \"description\": \"num\"}\n{\"name\": 1, \"description\": \"num\"}\n{\"name\": 9007199254740992.0, \"description\": \"two53\"}\n</tools></tool_response>"
            ),
            "unexpected tool_reference render: {rendered_ref_ab}"
        );
        assert!(
            !rendered_ref_ab.contains("nameless"),
            "`name: null` must not match a tool that omits `name`"
        );

        //    - multiple tools sharing a name emit all matching definitions in `tools`
        //      order (`first` then `second`);
        //    - non-integral floats (`1.5`) do not match integers (`1`), and floats at or
        //      above `2^127` (`1e300` vs `2e300`) compare without `i128` saturation;
        //    - `append_tool_references` enforces the byte cap per matched reference before
        //      growing `body`, stopping iteration after a handful of items rather than
        //      draining the entire reference list into memory first.
        let dup_and_float_req: ChatCompletionRequest = serde_json::from_str(
            r#"{"tools":[{"function":{"name":"dup","description":"first","defer_loading":true}},{"function":{"name":"other","description":"mid","defer_loading":true}},{"function":{"name":"dup","description":"second","defer_loading":true}},{"function":{"name":1,"description":"int_one","defer_loading":true}},{"function":{"name":1e300,"description":"huge_float","defer_loading":true}}],"messages":[{"role":"tool","content":[{"type":"tool_reference","name":"dup"}]},{"role":"tool","content":[{"type":"tool_reference","name":1.5},{"type":"tool_reference","name":2e300}]},{"role":"tool","content":[{"type":"tool_reference","name":1e300}]}]}"#,
        )?;
        let dup_and_float_out = render_glm5_chat_prompt(&dup_and_float_req)?.joined_text();
        assert!(
            dup_and_float_out.contains(
                "<tool_response><tools>\n{\"name\": \"dup\", \"description\": \"first\"}\n{\"name\": \"dup\", \"description\": \"second\"}\n</tools></tool_response><tool_response><tools>\n</tools></tool_response><tool_response><tools>\n{\"name\": 1e+300, \"description\": \"huge_float\"}\n</tools></tool_response>"
            ),
            "unexpected duplicate/float tool_reference render: {dup_and_float_out}"
        );

        let one_kb_tool = ChatJson::parse(&format!(
            r#"{{"name":"k","description":"{}","defer_loading":true}}"#,
            "x".repeat(1024)
        ))?;
        let tools_arr = [one_kb_tool];
        let mut prep = PreparedTools::new(&tools_arr)?;
        let mut near_cap = PromptBuilder {
            segs: Vec::new(),
            total_bytes: MAX_RENDERED_PROMPT_BYTES - 4096,
            emitted_images: Vec::new(),
        };
        let target_name = ChatJson::String("k".to_owned());
        let pulled = std::cell::Cell::new(0usize);
        let iter = std::iter::repeat_n(Some(&target_name), 10_000)
            .inspect(|_| pulled.set(pulled.get() + 1));
        assert!(append_tool_references(&mut near_cap, &mut prep, iter).is_err());
        assert!(
            pulled.get() <= 5,
            "per-reference budget check must stop before draining all 10,000 references, pulled={}",
            pulled.get()
        );

        // 6. On a 2 MiB HTTP-sized thread stack:
        //    - 5,000-deep nested `tools` JSON fails cleanly without overflowing the stack;
        //    - a message with 5,000 extra keys parses linearly;
        //    - reordering 60,000 reversed tool results runs in linear time;
        //    - 20,000 tools (string- and object-named) x 20,000 `tool_reference` items
        //      resolves in linear time via `PreparedTools`;
        //    - `tool_reference` amplification exceeding `MAX_RENDERED_PROMPT_BYTES` (both
        //      within a single `tool` message and split across many `tool` messages) fails
        //      fast with a clean request error instead of unbounded allocation.
        let handle = std::thread::Builder::new()
            .stack_size(2 * 1024 * 1024)
            .spawn(|| -> Result<(), String> {
                let deep = format!(
                    "{{\"tools\":{}{},\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]}}",
                    "[".repeat(5_000),
                    "]".repeat(5_000),
                );
                assert!(serde_json::from_str::<ChatCompletionRequest>(&deep).is_err());

                let mut big_msg = String::from(r#"{"messages":[{"role":"user","content":"hi""#);
                for i in 0..5_000 {
                    let _ =
                        std::fmt::Write::write_fmt(&mut big_msg, format_args!(r#","k{i}":{i}"#));
                }
                big_msg.push_str("}]}");
                let parsed: ChatCompletionRequest =
                    serde_json::from_str(&big_msg).map_err(|e| e.to_string())?;
                assert_eq!(parsed.messages[0].extra.len(), 5_000);
                let _ = render_glm5_chat_prompt(&parsed)?;

                let n_tools = 60_000usize;
                let mut many_tcs = String::from(
                    r#"{"messages":[{"role":"user","content":"q"},{"role":"assistant","content":null,"tool_calls":["#,
                );
                for i in 0..n_tools {
                    if i > 0 {
                        many_tcs.push(',');
                    }
                    let _ = std::fmt::Write::write_fmt(
                        &mut many_tcs,
                        format_args!(r#"{{"id":"c{i}","function":{{"name":"f","arguments":{{}}}}}}"#),
                    );
                }
                many_tcs.push_str(r#"]},{"role":"tool","content":["#);
                for j in 0..n_tools {
                    if j > 0 {
                        many_tcs.push(',');
                    }
                    let i = n_tools - 1 - j;
                    let _ = std::fmt::Write::write_fmt(
                        &mut many_tcs,
                        format_args!(r#"{{"tool_call_id":"c{i}","output":"r-{i}"}}"#),
                    );
                }
                many_tcs.push_str("]}]}");
                let reorder_req: ChatCompletionRequest =
                    serde_json::from_str(&many_tcs).map_err(|e| e.to_string())?;
                let started = std::time::Instant::now();
                let reordered = render_glm5_chat_prompt(&reorder_req)?.joined_text();
                let elapsed = started.elapsed();
                assert!(
                    elapsed < std::time::Duration::from_secs(5),
                    "60k tool-result reorder took {elapsed:?}"
                );
                let p_first = reordered.find("<tool_response>r-0</tool_response>").ok_or("r-0")?;
                let p_last = reordered
                    .find("<tool_response>r-59999</tool_response>")
                    .ok_or("r-59999")?;
                assert!(p_first < p_last);

                // 20,000 tools (10,000 string-named + 10,000 object-named) x 20,000
                // non-matching `tool_reference` items must finish well under 4 s in debug
                // (a quadratic scan takes ~30 s in debug).
                let n_ref_probe = 20_000usize;
                let mut many_refs_json = String::from(r#"{"tools":["#);
                for i in 0..n_ref_probe {
                    if i > 0 {
                        many_refs_json.push(',');
                    }
                    if i % 2 == 0 {
                        let _ = std::fmt::Write::write_fmt(
                            &mut many_refs_json,
                            format_args!(r#"{{"name":"t{i}","defer_loading":true}}"#),
                        );
                    } else {
                        let _ = std::fmt::Write::write_fmt(
                            &mut many_refs_json,
                            format_args!(r#"{{"name":{{"id":{i}}},"defer_loading":true}}"#),
                        );
                    }
                }
                many_refs_json.push_str(r#"],"messages":[{"role":"tool","content":["#);
                for i in 0..n_ref_probe {
                    if i > 0 {
                        many_refs_json.push(',');
                    }
                    if i % 2 == 0 {
                        let _ = std::fmt::Write::write_fmt(
                            &mut many_refs_json,
                            format_args!(r#"{{"type":"tool_reference","name":"miss{i}"}}"#),
                        );
                    } else {
                        let _ = std::fmt::Write::write_fmt(
                            &mut many_refs_json,
                            format_args!(
                                r#"{{"type":"tool_reference","name":{{"id":{}}}}}"#,
                                i + n_ref_probe
                            ),
                        );
                    }
                }
                many_refs_json.push_str("]}]}");
                let many_refs_req: ChatCompletionRequest =
                    serde_json::from_str(&many_refs_json).map_err(|e| e.to_string())?;
                let ref_started = std::time::Instant::now();
                let many_refs_out = render_glm5_chat_prompt(&many_refs_req)?.joined_text();
                let ref_elapsed = ref_started.elapsed();
                assert!(
                    ref_elapsed < std::time::Duration::from_secs(4),
                    "20k x 20k tool_reference lookup took {ref_elapsed:?}"
                );
                assert!(many_refs_out.contains("<tool_response><tools>\n</tools></tool_response>"));

                // Amplification guard (100 KB tool x 400 references > 32 MiB) fails fast
                // both in a single `tool` message and split across 400 `tool` messages.
                let big_desc = "x".repeat(100_000);
                let mut single_amp = format!(
                    r#"{{"tools":[{{"name":"big","description":"{big_desc}","defer_loading":true}}],"messages":[{{"role":"tool","content":["#
                );
                for i in 0..400 {
                    if i > 0 {
                        single_amp.push(',');
                    }
                    single_amp.push_str(r#"{"type":"tool_reference","name":"big"}"#);
                }
                single_amp.push_str("]}]}");
                let single_amp_req: ChatCompletionRequest =
                    serde_json::from_str(&single_amp).map_err(|e| e.to_string())?;
                let err_single = render_glm5_chat_prompt(&single_amp_req)
                    .err()
                    .ok_or("single-message tool_reference amplification must fail")?;
                assert!(err_single.contains("exceeds"), "{err_single}");

                let mut split_amp = format!(
                    r#"{{"tools":[{{"name":"big","description":"{big_desc}","defer_loading":true}}],"messages":["#
                );
                for i in 0..400 {
                    if i > 0 {
                        split_amp.push(',');
                    }
                    split_amp.push_str(
                        r#"{"role":"tool","content":[{"type":"tool_reference","name":"big"}]}"#,
                    );
                }
                split_amp.push_str("]}");
                let split_amp_req: ChatCompletionRequest =
                    serde_json::from_str(&split_amp).map_err(|e| e.to_string())?;
                let err_split = render_glm5_chat_prompt(&split_amp_req)
                    .err()
                    .ok_or("multi-message tool_reference amplification must fail")?;
                assert!(err_split.contains("exceeds"), "{err_split}");
                Ok(())
            })?;
        handle
            .join()
            .map_err(|_| "2 MiB thread panicked")?
            .map_err(Box::<dyn std::error::Error>::from)?;
        Ok(())
    }
}
