//! Qwen3.8 ChatML prompt formatting, incremental `<think>` / `<tool_call>` splitting,
//! and bounded stop-sequence matching for OpenAI-compatible HTTP endpoints.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// OpenAI `/v1/chat/completions` request payload (subset covering chat, streaming, tools,
/// reasoning controls, and standard sampling parameters).
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ChatCompletionRequest {
    #[serde(default)]
    pub(crate) model: Option<String>,
    pub(crate) messages: Vec<ChatMessage>,
    #[serde(default)]
    pub(crate) tools: Option<Vec<Value>>,
    #[serde(default)]
    pub(crate) temperature: Option<f32>,
    #[serde(default)]
    pub(crate) top_p: Option<f32>,
    #[serde(default)]
    pub(crate) top_k: Option<usize>,
    #[serde(default)]
    pub(crate) repeat_penalty: Option<f32>,
    #[serde(default)]
    pub(crate) max_tokens: Option<usize>,
    #[serde(default)]
    pub(crate) max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub(crate) stream: bool,
    #[serde(default)]
    pub(crate) stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub(crate) stop: Option<StopParam>,
    #[serde(default)]
    pub(crate) seed: Option<u64>,
    #[serde(default)]
    pub(crate) reasoning_effort: Option<String>,
    #[serde(default)]
    pub(crate) enable_thinking: Option<bool>,
    #[serde(default)]
    pub(crate) chat_template_kwargs: Option<ChatTemplateKwargs>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct StreamOptions {
    #[serde(default)]
    pub(crate) include_usage: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ChatTemplateKwargs {
    #[serde(default)]
    pub(crate) enable_thinking: Option<bool>,
    #[serde(default)]
    pub(crate) preserve_thinking: Option<bool>,
    #[serde(default)]
    pub(crate) reasoning_effort: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub(crate) enum StopParam {
    Single(String),
    Multiple(Vec<String>),
}

impl StopParam {
    pub(crate) fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) if !s.is_empty() => vec![s],
            Self::Single(_) => Vec::new(),
            Self::Multiple(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ChatMessage {
    pub(crate) role: String,
    #[serde(default)]
    pub(crate) content: Option<MessageContent>,
    #[serde(default)]
    pub(crate) reasoning_content: Option<String>,
    #[serde(default)]
    pub(crate) tool_calls: Option<Vec<IncomingToolCall>>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub(crate) enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ContentPart {
    #[serde(rename = "type", default)]
    pub(crate) kind: Option<String>,
    #[serde(default)]
    pub(crate) text: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct IncomingToolCall {
    #[serde(default)]
    pub(crate) function: Option<IncomingFunctionCall>,
    #[serde(default)]
    pub(crate) name: Option<String>,
    #[serde(default)]
    pub(crate) arguments: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct IncomingFunctionCall {
    pub(crate) name: String,
    #[serde(default)]
    pub(crate) arguments: Option<Value>,
}

/// Structured OpenAI tool call emitted in assistant responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct ToolCallOut {
    pub(crate) id: String,
    #[serde(rename = "type")]
    pub(crate) kind: &'static str,
    pub(crate) function: FunctionCallOut,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct FunctionCallOut {
    pub(crate) name: String,
    pub(crate) arguments: String,
}

/// Extracted tool parameter schema types (`function_name -> { param_name -> json_schema_type }`)
/// used to preserve string vs numeric/boolean/object JSON types when parsing Qwen XML tool calls.
pub(crate) type ToolParamSchemas = BTreeMap<String, BTreeMap<String, String>>;

/// Rendered Qwen3.8 ChatML prompt plus metadata needed by the output splitter.
#[derive(Debug, Clone)]
pub(crate) struct RenderedChatPrompt {
    pub(crate) prompt: String,
    pub(crate) started_in_think: bool,
    pub(crate) has_tools: bool,
    pub(crate) tool_schemas: ToolParamSchemas,
}

fn render_content(content: Option<&MessageContent>) -> Result<String, String> {
    match content {
        None => Ok(String::new()),
        Some(MessageContent::Text(s)) => Ok(s.clone()),
        Some(MessageContent::Parts(parts)) => {
            let mut out = String::new();
            for part in parts {
                if let Some(ref text) = part.text {
                    out.push_str(text);
                } else if let Some(ref kind) = part.kind
                    && (kind == "image" || kind == "image_url" || kind == "video")
                {
                    return Err(format!("unsupported multimodal content part `{kind}`"));
                }
            }
            Ok(out)
        }
    }
}

fn extract_tool_schemas(tools: &[Value]) -> ToolParamSchemas {
    let mut schemas = ToolParamSchemas::new();
    for tool in tools {
        let func = tool.get("function").unwrap_or(tool);
        let Some(name) = func.get("name").and_then(Value::as_str) else {
            continue;
        };
        let mut params = BTreeMap::new();
        if let Some(props) = func
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(Value::as_object)
        {
            for (param_name, prop_val) in props {
                if let Some(ty) = prop_val.get("type").and_then(Value::as_str) {
                    params.insert(param_name.clone(), ty.to_owned());
                }
            }
        }
        schemas.insert(name.to_owned(), params);
    }
    schemas
}

/// Renders an OpenAI chat request into Qwen3.8's native ChatML format (matching the model's
/// embedded `tokenizer.chat_template`, including merged leading system/developer prompts,
/// `reasoning_effort`, XML `<tool_call>` formatting, and `<think>` generation prefix).
pub(crate) fn render_qwen38_chat_prompt(
    req: &ChatCompletionRequest,
) -> Result<RenderedChatPrompt, String> {
    if req.messages.is_empty() {
        return Err("`messages` cannot be empty".to_owned());
    }

    let enable_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.enable_thinking)
        .or(req.enable_thinking)
        .unwrap_or(true);
    let preserve_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.preserve_thinking)
        .unwrap_or(true);
    let reasoning_effort_raw = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.reasoning_effort.as_deref())
        .or(req.reasoning_effort.as_deref())
        .unwrap_or("xhigh");

    let reasoning_instructions = if enable_thinking {
        match reasoning_effort_raw {
            "xhigh" | "high" => {
                "Reasoning effort is set to xhigh. Please think carefully through the task, \
                 validate key assumptions, consider plausible alternatives, and prioritize \
                 correctness, consistency, and clarity in the final answer."
            }
            "low" => {
                "Reasoning effort is set to low. Keep your thinking brief and focused, moving \
                 directly to the conclusion without unnecessary elaboration."
            }
            "medium" => "",
            other => {
                return Err(format!(
                    "unsupported reasoning_effort `{other}` (expected xhigh, high, medium, or low)"
                ));
            }
        }
    } else {
        ""
    };

    // Merge consecutive leading `system` / `developer` messages.
    let mut num_sys = 0usize;
    let mut merged_system = String::new();
    for msg in &req.messages {
        if msg.role == "system" || msg.role == "developer" {
            let rendered = render_content(msg.content.as_ref())?;
            let trimmed = rendered.trim();
            if !trimmed.is_empty() {
                if !merged_system.is_empty() {
                    merged_system.push('\n');
                }
                merged_system.push_str(trimmed);
            }
            num_sys += 1;
        } else {
            break;
        }
    }

    let mut prompt = String::with_capacity(1024);
    let tools_slice = req.tools.as_deref().unwrap_or(&[]);
    let has_tools = !tools_slice.is_empty();
    let tool_schemas = extract_tool_schemas(tools_slice);

    if has_tools {
        prompt.push_str("<|im_start|>system\n");
        if !reasoning_instructions.is_empty() {
            prompt.push_str(reasoning_instructions);
            prompt.push_str("\n\n");
        }
        prompt.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for tool in tools_slice {
            prompt.push('\n');
            let serialized = serde_json::to_string(tool)
                .map_err(|err| format!("failed to serialize tool definition: {err}"))?;
            prompt.push_str(&serialized);
        }
        prompt.push_str(
            "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format \
             with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n\
             <parameter=example_parameter_1>\nvalue_1\n</parameter>\n\
             <parameter=example_parameter_2>\nThis is the value for the second parameter\n\
             that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n\
             <IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner \
             <function=...></function> block must be nested within <tool_call></tool_call> XML \
             tags\n- Required parameters MUST be specified\n- You may provide optional reasoning \
             for your function call in natural language BEFORE the function call, but NOT after\n\
             - If there is no function call available, answer the question like normal with your \
             current knowledge and do not tell the user about function calls\n</IMPORTANT>",
        );
        if !merged_system.is_empty() {
            prompt.push_str("\n\n");
            prompt.push_str(&merged_system);
        }
        prompt.push_str("<|im_end|>\n");
    } else if !merged_system.is_empty() || !reasoning_instructions.is_empty() {
        prompt.push_str("<|im_start|>system\n");
        if !reasoning_instructions.is_empty() {
            prompt.push_str(reasoning_instructions);
            if !merged_system.is_empty() {
                prompt.push_str("\n\n");
            }
        }
        prompt.push_str(&merged_system);
        prompt.push_str("<|im_end|>\n");
    }

    // Locate the last non-tool-response user message (used when `preserve_thinking == false`).
    let mut last_query_index = req.messages.len().saturating_sub(1);
    for (idx, msg) in req.messages.iter().enumerate().rev() {
        if msg.role == "user" {
            let text = render_content(msg.content.as_ref())?;
            let trimmed = text.trim();
            if !(trimmed.starts_with("<tool_response>") && trimmed.ends_with("</tool_response>")) {
                last_query_index = idx;
                break;
            }
        }
    }

    for (idx, msg) in req.messages.iter().enumerate().skip(num_sys) {
        let content_raw = render_content(msg.content.as_ref())?;
        let content = content_raw.trim();
        match msg.role.as_str() {
            "system" | "developer" => {
                return Err("system/developer messages must appear at the beginning".to_owned());
            }
            "user" => {
                prompt.push_str("<|im_start|>user\n");
                prompt.push_str(content);
                prompt.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let reasoning = msg.reasoning_content.as_deref().unwrap_or("").trim();
                prompt.push_str("<|im_start|>assistant\n");
                if preserve_thinking || idx > last_query_index {
                    prompt.push_str("<think>\n");
                    prompt.push_str(reasoning);
                    prompt.push_str("\n</think>\n\n");
                }
                prompt.push_str(content);

                if let Some(ref tool_calls) = msg.tool_calls {
                    for (tc_idx, tc) in tool_calls.iter().enumerate() {
                        let (fn_name, raw_args) = if let Some(ref f) = tc.function {
                            (f.name.as_str(), f.arguments.as_ref())
                        } else if let Some(ref n) = tc.name {
                            (n.as_str(), tc.arguments.as_ref())
                        } else {
                            return Err("assistant tool_call is missing function name".to_owned());
                        };
                        if tc_idx == 0 {
                            if !content.is_empty() {
                                prompt.push_str("\n\n");
                            }
                        } else {
                            prompt.push('\n');
                        }
                        prompt.push_str("<tool_call>\n<function=");
                        prompt.push_str(fn_name);
                        prompt.push_str(">\n");
                        let parsed_obj: Option<Map<String, Value>> = match raw_args {
                            None | Some(Value::Null) => None,
                            Some(Value::Object(map)) => Some(map.clone()),
                            Some(Value::String(s)) if s.trim().is_empty() => None,
                            Some(Value::String(s)) => {
                                let v: Value = serde_json::from_str(s).map_err(|err| {
                                    format!("invalid JSON arguments for tool `{fn_name}`: {err}")
                                })?;
                                match v {
                                    Value::Object(map) => Some(map),
                                    _ => {
                                        return Err(format!(
                                            "tool `{fn_name}` arguments JSON must be an object"
                                        ));
                                    }
                                }
                            }
                            Some(_) => {
                                return Err(format!(
                                    "tool `{fn_name}` arguments must be a JSON object or string"
                                ));
                            }
                        };
                        if let Some(map) = parsed_obj {
                            for (arg_k, arg_v) in map {
                                prompt.push_str("<parameter=");
                                prompt.push_str(&arg_k);
                                prompt.push_str(">\n");
                                match arg_v {
                                    Value::String(s) => prompt.push_str(&s),
                                    other => {
                                        let serialized = serde_json::to_string(&other)
                                            .map_err(|err| format!("serialize arg error: {err}"))?;
                                        prompt.push_str(&serialized);
                                    }
                                }
                                prompt.push_str("\n</parameter>\n");
                            }
                        }
                        prompt.push_str("</function>\n</tool_call>");
                    }
                }
                prompt.push_str("<|im_end|>\n");
            }
            "tool" => {
                let prev_is_tool = idx > num_sys && req.messages[idx - 1].role == "tool";
                let next_is_tool =
                    idx + 1 < req.messages.len() && req.messages[idx + 1].role == "tool";
                if !prev_is_tool {
                    prompt.push_str("<|im_start|>user");
                }
                prompt.push_str("\n<tool_response>\n");
                prompt.push_str(content);
                prompt.push_str("\n</tool_response>");
                if !next_is_tool {
                    prompt.push_str("<|im_end|>\n");
                }
            }
            other => {
                return Err(format!("unsupported message role `{other}`"));
            }
        }
    }

    prompt.push_str("<|im_start|>assistant\n");
    if enable_thinking {
        prompt.push_str("<think>\n");
    } else {
        prompt.push_str("<think>\n\n</think>\n\n");
    }

    Ok(RenderedChatPrompt {
        prompt,
        started_in_think: enable_thinking,
        has_tools,
        tool_schemas,
    })
}

/// Incremental delta emitted by `StreamContentSplitter`.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct SplitDelta {
    pub(crate) reasoning: String,
    pub(crate) content: String,
    pub(crate) hit_stop: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SplitPhase {
    Thinking,
    SkipThinkGap,
    Content,
    ToolCallBuffer,
}

/// Stateful incremental output splitter that handles:
/// 1. User `stop` sequences without ever leaking a partial stop prefix into streamed output,
/// 2. `<think> ... </think>` separation into OpenAI `reasoning_content` vs `content`,
/// 3. Buffering `<tool_call>...</tool_call>` XML blocks into structured OpenAI `tool_calls`.
#[derive(Debug)]
pub(crate) struct StreamContentSplitter {
    phase: SplitPhase,
    stops: Vec<String>,
    max_stop_len: usize,
    stop_buf: String,
    phase_buf: String,
    tool_buf: String,
    skip_newlines_left: usize,
    enable_tool_parsing: bool,
    stopped: bool,
}

const THINK_CLOSE_TAG: &str = "</think>";
const TOOL_OPEN_TAG: &str = "<tool_call>";

impl StreamContentSplitter {
    pub(crate) fn new(
        started_in_think: bool,
        enable_tool_parsing: bool,
        stops: Vec<String>,
    ) -> Self {
        let max_stop_len = stops.iter().map(String::len).max().unwrap_or(0);
        Self {
            phase: if started_in_think {
                SplitPhase::Thinking
            } else {
                SplitPhase::Content
            },
            stops,
            max_stop_len,
            stop_buf: String::new(),
            phase_buf: String::new(),
            tool_buf: String::new(),
            skip_newlines_left: 0,
            enable_tool_parsing,
            stopped: false,
        }
    }

    /// Feeds newly decoded UTF-8 text and returns safe-to-emit `reasoning`/`content` deltas.
    pub(crate) fn push_text(&mut self, text: &str) -> SplitDelta {
        let mut delta = SplitDelta::default();
        if self.stopped || text.is_empty() {
            delta.hit_stop = self.stopped;
            return delta;
        }

        if self.stops.is_empty() {
            self.push_post_stop(text, false, &mut delta);
            return delta;
        }

        self.stop_buf.push_str(text);
        if let Some(earliest) = self.find_earliest_stop() {
            let prefix = self.stop_buf[..earliest].to_owned();
            self.stop_buf.clear();
            self.stopped = true;
            if !prefix.is_empty() {
                self.push_post_stop(&prefix, false, &mut delta);
            }
            delta.hit_stop = true;
            return delta;
        }

        let hold = self.max_stop_len.saturating_sub(1);
        if self.stop_buf.len() > hold {
            let cut = floor_char_boundary(&self.stop_buf, self.stop_buf.len() - hold);
            if cut > 0 {
                let ready = self.stop_buf[..cut].to_owned();
                self.stop_buf.drain(..cut);
                self.push_post_stop(&ready, false, &mut delta);
            }
        }
        delta
    }

    /// Flushes any held-back tail bytes at end-of-stream and parses any buffered XML tool calls.
    pub(crate) fn finish(
        &mut self,
        tool_schemas: &ToolParamSchemas,
        call_id_seed: u64,
    ) -> (SplitDelta, Vec<ToolCallOut>) {
        let mut delta = SplitDelta::default();
        if !self.stopped && !self.stop_buf.is_empty() {
            let rest = std::mem::take(&mut self.stop_buf);
            self.push_post_stop(&rest, true, &mut delta);
        } else {
            self.push_post_stop("", true, &mut delta);
        }
        delta.hit_stop = self.stopped;

        let calls = if self.tool_buf.is_empty() {
            Vec::new()
        } else {
            let parsed = parse_qwen_tool_calls(&self.tool_buf, tool_schemas, call_id_seed);
            if parsed.is_empty() {
                // If `<tool_call>` was never properly closed, return raw text rather than dropping it.
                delta.content.push_str(&self.tool_buf);
                self.tool_buf.clear();
            }
            parsed
        };
        (delta, calls)
    }

    fn find_earliest_stop(&self) -> Option<usize> {
        self.stops
            .iter()
            .filter_map(|stop| self.stop_buf.find(stop.as_str()))
            .min()
    }

    fn push_post_stop(&mut self, incoming: &str, flush_all: bool, delta: &mut SplitDelta) {
        if !incoming.is_empty() {
            match self.phase {
                SplitPhase::ToolCallBuffer => {
                    self.tool_buf.push_str(incoming);
                    return;
                }
                _ => self.phase_buf.push_str(incoming),
            }
        }

        loop {
            match self.phase {
                SplitPhase::Thinking => {
                    if let Some(pos) = self.phase_buf.find(THINK_CLOSE_TAG) {
                        delta.reasoning.push_str(&self.phase_buf[..pos]);
                        self.phase_buf.drain(..pos + THINK_CLOSE_TAG.len());
                        self.phase = SplitPhase::SkipThinkGap;
                        self.skip_newlines_left = 2;
                        continue;
                    }
                    if flush_all {
                        delta.reasoning.push_str(&self.phase_buf);
                        self.phase_buf.clear();
                        break;
                    }
                    let hold = THINK_CLOSE_TAG.len() - 1;
                    if self.phase_buf.len() > hold {
                        let cut = floor_char_boundary(&self.phase_buf, self.phase_buf.len() - hold);
                        if cut > 0 {
                            delta.reasoning.push_str(&self.phase_buf[..cut]);
                            self.phase_buf.drain(..cut);
                        }
                    }
                    break;
                }
                SplitPhase::SkipThinkGap => {
                    while self.skip_newlines_left > 0 && self.phase_buf.starts_with('\n') {
                        self.phase_buf.drain(..1);
                        self.skip_newlines_left -= 1;
                    }
                    if self.skip_newlines_left == 0 || !self.phase_buf.is_empty() || flush_all {
                        self.phase = SplitPhase::Content;
                        continue;
                    }
                    break;
                }
                SplitPhase::Content => {
                    if !self.enable_tool_parsing {
                        delta.content.push_str(&self.phase_buf);
                        self.phase_buf.clear();
                        break;
                    }
                    if let Some(pos) = self.phase_buf.find(TOOL_OPEN_TAG) {
                        delta.content.push_str(&self.phase_buf[..pos]);
                        self.tool_buf.push_str(&self.phase_buf[pos..]);
                        self.phase_buf.clear();
                        self.phase = SplitPhase::ToolCallBuffer;
                        break;
                    }
                    if flush_all {
                        delta.content.push_str(&self.phase_buf);
                        self.phase_buf.clear();
                        break;
                    }
                    let hold = TOOL_OPEN_TAG.len() - 1;
                    if self.phase_buf.len() > hold {
                        let cut = floor_char_boundary(&self.phase_buf, self.phase_buf.len() - hold);
                        if cut > 0 {
                            delta.content.push_str(&self.phase_buf[..cut]);
                            self.phase_buf.drain(..cut);
                        }
                    }
                    break;
                }
                SplitPhase::ToolCallBuffer => break,
            }
        }
    }
}

#[inline]
fn floor_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Parses Qwen3.8 XML `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`
/// blocks into OpenAI-compatible `ToolCallOut` structs.
pub(crate) fn parse_qwen_tool_calls(
    raw: &str,
    tool_schemas: &ToolParamSchemas,
    call_id_seed: u64,
) -> Vec<ToolCallOut> {
    let mut out = Vec::new();
    let mut rest = raw;
    let mut seq = 0u64;

    while let Some(open) = rest.find("<tool_call>") {
        rest = &rest[open + "<tool_call>".len()..];
        let Some(close) = rest.find("</tool_call>") else {
            break;
        };
        let block = &rest[..close];
        rest = &rest[close + "</tool_call>".len()..];

        let Some(fn_open) = block.find("<function=") else {
            continue;
        };
        let after_fn = &block[fn_open + "<function=".len()..];
        let Some(fn_gt) = after_fn.find('>') else {
            continue;
        };
        let fn_name = after_fn[..fn_gt].trim();
        if fn_name.is_empty() {
            continue;
        }
        let body_start = &after_fn[fn_gt + 1..];
        let fn_body = body_start
            .find("</function>")
            .map_or(body_start, |end| &body_start[..end]);

        let schema_for_fn = tool_schemas.get(fn_name);
        let mut args = Map::new();
        let mut p_rest = fn_body;
        while let Some(p_open) = p_rest.find("<parameter=") {
            p_rest = &p_rest[p_open + "<parameter=".len()..];
            let Some(p_gt) = p_rest.find('>') else {
                break;
            };
            let param_name = p_rest[..p_gt].trim();
            p_rest = &p_rest[p_gt + 1..];
            let Some(p_close) = p_rest.find("</parameter>") else {
                break;
            };
            let mut val_raw = &p_rest[..p_close];
            p_rest = &p_rest[p_close + "</parameter>".len()..];
            if let Some(stripped) = val_raw.strip_prefix('\n') {
                val_raw = stripped;
            }
            if let Some(stripped) = val_raw.strip_suffix('\n') {
                val_raw = stripped;
            }
            let declared_ty = schema_for_fn
                .and_then(|m| m.get(param_name))
                .map(String::as_str);
            let json_val = coerce_param_value(val_raw, declared_ty);
            args.insert(param_name.to_owned(), json_val);
        }

        let arguments = serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".into());
        seq = seq.saturating_add(1);
        out.push(ToolCallOut {
            id: format!("call_{call_id_seed:x}_{seq}"),
            kind: "function",
            function: FunctionCallOut {
                name: fn_name.to_owned(),
                arguments,
            },
        });
    }
    out
}

fn coerce_param_value(raw: &str, declared_type: Option<&str>) -> Value {
    match declared_type {
        Some("string") => Value::String(raw.to_owned()),
        Some("integer" | "number" | "boolean" | "object" | "array") => {
            serde_json::from_str::<Value>(raw.trim())
                .unwrap_or_else(|_| Value::String(raw.to_owned()))
        }
        _ => {
            let t = raw.trim();
            if t.starts_with('{')
                || t.starts_with('[')
                || t == "true"
                || t == "false"
                || t == "null"
            {
                serde_json::from_str::<Value>(t).unwrap_or_else(|_| Value::String(raw.to_owned()))
            } else {
                Value::String(raw.to_owned())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_qwen38_chatml_with_tools_and_thinking_toggle() -> Result<(), String> {
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Check weather in Seattle."}
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "days": {"type": "integer"}
                            }
                        }
                    }
                }],
                "reasoning_effort": "low"
            }"#,
        )
        .map_err(|e| e.to_string())?;

        let rendered = render_qwen38_chat_prompt(&req)?;
        assert!(rendered.started_in_think);
        assert!(rendered.has_tools);
        assert!(
            rendered
                .prompt
                .starts_with("<|im_start|>system\nReasoning effort is set to low.")
        );
        assert!(rendered.prompt.contains("<tools>\n"));
        assert!(rendered.prompt.contains("Be concise.<|im_end|>\n"));
        assert!(
            rendered
                .prompt
                .ends_with("<|im_start|>assistant\n<think>\n")
        );
        assert_eq!(
            rendered.tool_schemas["get_weather"]["days"].as_str(),
            "integer"
        );

        let no_think: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "messages": [{"role": "user", "content": "Hi"}],
                "enable_thinking": false
            }"#,
        )
        .map_err(|e| e.to_string())?;
        let r2 = render_qwen38_chat_prompt(&no_think)?;
        assert!(!r2.started_in_think);
        assert!(
            r2.prompt
                .ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        );
        Ok(())
    }

    #[test]
    fn splitter_handles_chunked_think_tool_calls_utf8_and_stop_sequences() {
        let mut schemas = ToolParamSchemas::new();
        let mut params = BTreeMap::new();
        params.insert("city".to_owned(), "string".to_owned());
        params.insert("days".to_owned(), "integer".to_owned());
        schemas.insert("get_weather".to_owned(), params);

        let mut sp = StreamContentSplitter::new(true, true, vec!["STOP!".to_owned()]);
        let chunks = [
            "Plan: ",
            "check 🌤️</th",
            "ink>\n\nSure!<tool_",
            "call>\n<function=get_weather>\n<parameter=city>\nSeattle\n</parameter>\n",
            "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>ST",
            "OP!ignored",
        ];
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut hit_stop = false;
        for c in chunks {
            let d = sp.push_text(c);
            reasoning.push_str(&d.reasoning);
            content.push_str(&d.content);
            if d.hit_stop {
                hit_stop = true;
                break;
            }
        }
        let (tail, calls) = sp.finish(&schemas, 7);
        reasoning.push_str(&tail.reasoning);
        content.push_str(&tail.content);

        assert!(hit_stop);
        assert_eq!(reasoning, "Plan: check 🌤️");
        assert_eq!(content, "Sure!");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        let parsed: Value =
            serde_json::from_str(&calls[0].function.arguments).unwrap_or(Value::Null);
        assert_eq!(parsed["city"], Value::String("Seattle".to_owned()));
        assert_eq!(parsed["days"], Value::from(3));
    }
}
