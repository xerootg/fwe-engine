//! Scheduler signals (`docs/spec/scheduler-signals.md`): per-slot KV-prefix chains,
//! measured throughput rates, the weights identity and the arithmetic order that say
//! which servers can continue each other's text.

use std::sync::Mutex;

use blake3::Hasher;
use fwe_formats::tokenizer::BpeTokenizer;
use serde_json::{Value, json};

use super::jcs;
use crate::chat::{
    ChatCompletionRequest, ChatDialect, ChatMessage, PromptSegment, ReasoningEffort,
    RenderedChatPrompt, encode_segments,
};
use crate::engine::ModelCheckpoint;
use fwe_formats::gguf::ReadPattern;

/// Contract version of the signals body (`schema_version`). Version 4 added
/// `add_generation_prompt` to the chain seed record, which changes every hash. Version 5
/// added the server `instance` and the per-slot admission `epoch`, and makes credit valid
/// only for a request pinned to the slot it names (`§Slot pinning`).
pub(super) const SCHEMA_VERSION: u64 = 5;

/// One conversation's published snapshot: its admission epoch, state, and resident or
/// active prompt token count. The slot worker replaces it with one lock write per state
/// change, the HTTP side reads it.
#[derive(Debug, Default)]
pub(super) struct PublishedSlot {
    /// The server-wide admission number of the request this slot last admitted, 0 when it
    /// has admitted none since the server started (`§Slot pinning`).
    pub(super) epoch: u64,
    pub(super) state: SlotState,
    /// Prompt or resident token count reported on `GET /slots` (`n_prompt_tokens`).
    pub(super) n_tokens: usize,
}

/// The chain digest: BLAKE3 (keyed when a fleet salt is configured) truncated to its
/// first 8 bytes, read little-endian (`§Chain definition` of `docs/spec/scheduler-signals.md`).
fn blake3_64(salt: Option<&[u8; 32]>, data: &[u8]) -> u64 {
    let mut hasher = match salt {
        Some(key) => Hasher::new_keyed(key),
        None => Hasher::new(),
    };
    hasher.update(data);
    let out = hasher.finalize();
    let mut le = [0u8; 8];
    le.copy_from_slice(&out.as_bytes()[..8]);
    u64::from_le_bytes(le)
}

/// One chain step: `BLAKE3_64(prev as 8 little-endian bytes || chain form of element)`.
fn chain_step(
    salt: Option<&[u8; 32]>,
    prev: u64,
    element: &Value,
) -> Result<u64, jcs::CanonicalError> {
    let form = jcs::chain_form(element)?;
    let mut data = Vec::with_capacity(8 + form.len());
    data.extend_from_slice(&prev.to_le_bytes());
    data.extend_from_slice(form.as_bytes());
    Ok(blake3_64(salt, &data))
}

/// Formats one chain hash the way the contract emits it: 16 lower-case hex characters.
fn chain_hash_hex(h: u64) -> String {
    format!("{h:016x}")
}

/// The chain's seed record (`§Seed record`): everything but the messages that changes
/// how a request renders. On `glm5-next`, whose Jinja template iterates `tools` keys in
/// insertion order, JSON objects inside `tools` are encoded as `[key, value]` pair arrays
/// so key reorderings produce distinct seeds while canonical number validation still runs.
fn seed_record(
    template: &str,
    request: &ChatCompletionRequest,
    rendered: &RenderedChatPrompt,
) -> Value {
    let tools = match (template, &request.tools) {
        (_, None) => Value::Null,
        ("glm5-next", Some(tools)) => Value::Array(
            tools
                .iter()
                .map(crate::chat::ChatJson::to_ordered_key_tree)
                .collect(),
        ),
        (_, Some(_)) => request.tools_as_values().map_or(Value::Null, Value::Array),
    };
    json!({
        "add_generation_prompt": rendered.render_flags.add_generation_prompt,
        "enable_thinking": rendered.render_flags.enable_thinking,
        "preserve_thinking": rendered.render_flags.preserve_thinking,
        "reasoning_effort": rendered.render_flags.reasoning_effort.map(ReasoningEffort::as_str),
        "template": template,
        "tools": tools,
    })
}

/// Preserves insertion key order on object-typed `tool_calls[].arguments` when hashing a
/// `glm5-next` message element (string-typed OpenAI `arguments` already carry their exact
/// character order). Leaves `chatml` message elements untouched.
fn message_for_chain(template: &str, typed: &ChatMessage, raw: &Value) -> Value {
    if template != "glm5-next" {
        return raw.clone();
    }
    let Some(ref typed_calls) = typed.tool_calls else {
        return raw.clone();
    };
    let has_object_args = typed_calls.iter().any(|tc| {
        let args = tc
            .function
            .as_ref()
            .and_then(|f| f.arguments.as_ref())
            .or(tc.arguments.as_ref());
        matches!(args, Some(crate::chat::ChatJson::Object(_)))
    });
    if !has_object_args {
        return raw.clone();
    }
    let mut cloned = raw.clone();
    if let Some(raw_calls) = cloned.get_mut("tool_calls").and_then(Value::as_array_mut) {
        for (tc, raw_tc) in typed_calls.iter().zip(raw_calls.iter_mut()) {
            if let Some(ref func) = tc.function {
                if let Some(args @ crate::chat::ChatJson::Object(_)) = func.arguments.as_ref()
                    && let Some(raw_fn) = raw_tc.get_mut("function").and_then(Value::as_object_mut)
                {
                    raw_fn.insert("arguments".to_owned(), args.to_ordered_key_tree());
                }
            } else if let Some(args @ crate::chat::ChatJson::Object(_)) = tc.arguments.as_ref()
                && let Some(raw_obj) = raw_tc.as_object_mut()
            {
                raw_obj.insert("arguments".to_owned(), args.to_ordered_key_tree());
            }
        }
    }
    cloned
}

/// A message-boundary identity: `hashes[i]` identifies chain elements `0..=i`
/// (`§Prefix chain`), `tokens[i]` is a lower bound on the prompt tokens the server's own
/// tokenizer produces through element `i`'s rendered block.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PrefixChain {
    hashes: Vec<u64>,
    tokens: Vec<usize>,
}

impl PrefixChain {
    fn to_json(&self) -> Value {
        json!({
            "hashes": self.hashes.iter().copied().map(chain_hash_hex).collect::<Vec<_>>(),
            "tokens": self.tokens,
        })
    }
}

/// A chat request whose messages can identify a slot's resident cache once the request
/// has run (`§Generated assistant turn`). It exists only for a request whose render is
/// prefix-stable (`preserve_thinking: true`) and whose seed record and messages all have
/// a chain form; every other request leaves its slot with no chain.
///
/// It keeps what the slot worker needs at retire to derive the resident chain from what
/// is verified resident: the typed request (to render the conversation again with the
/// generated turn appended), the request's own render and chain, and the prompt tokens
/// up to the end of the last request message.
pub(super) struct ChainRequest {
    request: ChatCompletionRequest,
    segments: Vec<PromptSegment>,
    chain: PrefixChain,
    /// Whether the request rendered with `add_generation_prompt: true`; requests without
    /// the generation prompt never publish a resident chain (`§Seed record`).
    add_generation_prompt: bool,
    /// Segments wholly within the request's messages: `segments[..boundary_segments]`.
    boundary_segments: usize,
    /// The prompt tokens of `segments[..boundary_segments]`.
    boundary_prompt: Vec<u32>,
}

impl ChainRequest {
    /// The chain context of `request`, or `None` when the request cannot carry a chain:
    /// the render is not prefix-stable, or the seed record or a message has no chain
    /// form (`jcs::chain_form`). `raw_messages` are the request's message objects exactly
    /// as parsed from the body, explicit nulls and unmodelled keys included; `rendered`,
    /// `prompt_tokens` and `boundary_tokens` are the request's render, its tokens and the
    /// per-message boundary counts from one encoding pass.
    pub(super) fn new(
        template: &str,
        request: ChatCompletionRequest,
        raw_messages: &[Value],
        rendered: &RenderedChatPrompt,
        prompt_tokens: &[u32],
        boundary_tokens: &[usize],
        salt: Option<&[u8; 32]>,
    ) -> Option<Self> {
        if !rendered.render_flags.preserve_thinking {
            return None;
        }
        let n = request.messages.len();
        if n == 0
            || raw_messages.len() != n
            || rendered.chain_element_of.len() != n
            || rendered.message_end_segments.len() != n
            || boundary_tokens.len() != n
        {
            return None;
        }
        // Group message indices by element, in request order: consecutive messages that
        // share an element id form one element (the leading merged system group, id 0).
        let mut groups: Vec<std::ops::Range<usize>> = Vec::new();
        for idx in 0..n {
            match groups.last_mut() {
                Some(group)
                    if rendered.chain_element_of[group.start] == rendered.chain_element_of[idx] =>
                {
                    group.end = idx + 1;
                }
                _ => groups.push(idx..idx + 1),
            }
        }
        let mut h = blake3_64(
            salt,
            jcs::chain_form(&seed_record(template, &request, rendered))
                .ok()?
                .as_bytes(),
        );
        let mut hashes = Vec::with_capacity(groups.len());
        let mut tokens = Vec::with_capacity(groups.len());
        for group in groups {
            let element = if rendered.chain_element_of[group.start] == 0 {
                Value::Array(
                    group
                        .clone()
                        .map(|i| {
                            message_for_chain(template, &request.messages[i], &raw_messages[i])
                        })
                        .collect(),
                )
            } else {
                let i = group.start;
                message_for_chain(template, &request.messages[i], &raw_messages[i])
            };
            h = chain_step(salt, h, &element).ok()?;
            hashes.push(h);
            tokens.push(boundary_tokens[group.end - 1]);
        }
        let boundary_segments = rendered.message_end_segments[n - 1];
        let boundary_prompt = prompt_tokens.get(..boundary_tokens[n - 1])?.to_vec();
        Some(Self {
            request,
            segments: rendered.segments.clone(),
            chain: PrefixChain { hashes, tokens },
            add_generation_prompt: rendered.render_flags.add_generation_prompt,
            boundary_segments,
            boundary_prompt,
        })
    }

    /// The slot's resident prefix after this request generated `turn` (the assistant
    /// message the server answers with) and the engine kept `committed` resident and
    /// reusable — or `None` unless every resident token is verified.
    ///
    /// The conversation is rendered again with `turn` appended, exactly as a follow-up
    /// request that echoes the turn renders it. The appended element is published only
    /// when `committed` is a prefix of that render's tokens through the end of the turn's
    /// block; then any request whose chain starts with the published chain renders to
    /// tokens that start with `committed`, and the engine reuses all of it. Re-tokenized
    /// text that differs from the sampled tokens, text the stream splitter held back or
    /// dropped (a cancelled request, a stop string), or a turn whose rendering differs from
    /// the generated text all leave the slot with no chain.
    pub(super) fn resident(
        &self,
        dialect: &dyn ChatDialect,
        tokenizer: &BpeTokenizer,
        salt: Option<&[u8; 32]>,
        turn: &Value,
        committed: &[u32],
    ) -> Option<ResidentPrefix> {
        if committed.is_empty() || !self.add_generation_prompt {
            return None;
        }
        let message: ChatMessage = serde_json::from_value(turn.clone()).ok()?;
        let mut follow_up = self.request.clone();
        follow_up.messages.push(message);
        let rendered = dialect.render(&follow_up).ok()?;
        let k = self.boundary_segments;
        if rendered.segments.get(..k)? != self.segments.get(..k)? {
            return None;
        }
        // The turn's block runs through `segments[..turn_end]`, then into a template segment
        // its closing text shares with whatever follows. The tokenizer splits template text
        // at control tokens before merging (`BpeTokenizer::encode`), so the tokens of that
        // segment before its first control token are the same in every follow-up.
        let turn_end = *rendered.message_end_segments.last()?;
        let mut tail = encode_segments(rendered.segments.get(k..turn_end)?, tokenizer);
        if let Some(closing) = rendered.segments.get(turn_end) {
            tail.extend(
                tokenizer
                    .encode(&closing.text, closing.parse_special)
                    .into_iter()
                    .take_while(|&id| !tokenizer.is_special_token(id)),
            );
        }
        let generated = committed.strip_prefix(self.boundary_prompt.as_slice())?;
        if tail.get(..generated.len())? != generated {
            return None;
        }
        let hash = chain_step(salt, *self.chain.hashes.last()?, turn).ok()?;
        let mut chain = self.chain.clone();
        chain.hashes.push(hash);
        chain.tokens.push(self.boundary_prompt.len() + tail.len());
        Some(ResidentPrefix {
            chain,
            cached_tokens: committed.len(),
        })
    }
}

/// A slot's verified resident prefix: the chain that identifies it and the tokens the
/// engine reuses for a request whose chain starts with it. Only
/// [`ChainRequest::resident`] builds one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ResidentPrefix {
    chain: PrefixChain,
    cached_tokens: usize,
}

/// One conversation's published state (`slots[]` of the signals body). A slot serving a
/// request publishes no chain and no cached tokens: its resident cache is changing and
/// will be replaced at retire. An idle slot publishes its verified resident prefix, or
/// nothing reusable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum SlotState {
    Idle(Option<ResidentPrefix>),
    Prefill,
    Decode,
}

impl Default for SlotState {
    fn default() -> Self {
        Self::Idle(None)
    }
}

impl SlotState {
    /// Whether the slot is serving a request (`/slots`' `is_processing`).
    pub(super) fn is_busy(&self) -> bool {
        !matches!(self, Self::Idle(_))
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Idle(_) => "idle",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }

    fn resident(&self) -> Option<&ResidentPrefix> {
        match self {
            Self::Idle(resident) => resident.as_ref(),
            Self::Prefill | Self::Decode => None,
        }
    }
}

/// The weights digest: BLAKE3 truncated to its first 16 bytes, emitted as 32
/// lower-case hex characters (`§Weights identity` of `docs/spec/scheduler-signals.md`).
fn weights_digest_hex(digest: &blake3::Hash) -> String {
    digest.as_bytes()[..16]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Stable quantization-format name folded into the weights digest (`§Weights
/// identity`): the name string, never a numeric discriminant, enters the digest so
/// reordering an enum cannot silently change a running fleet's identity.
fn quant_type_name(qtype: fwe_core::ggml_quant::QuantType) -> &'static str {
    use fwe_core::ggml_quant::QuantType as Q;
    match qtype {
        Q::F32 => "f32",
        Q::F16 => "f16",
        Q::Bf16 => "bf16",
        Q::Q8_0 => "q8_0",
        Q::Q2K => "q2_k",
        Q::Q3K => "q3_k",
        Q::Q4K => "q4_k",
        Q::Q5K => "q5_k",
        Q::Q6K => "q6_k",
        Q::Iq2Xs => "iq2_xs",
        Q::Iq3Xxs => "iq3_xxs",
        Q::Iq4Nl => "iq4_nl",
        Q::Iq3S => "iq3_s",
        Q::Iq4Xs => "iq4_xs",
    }
}

/// Stable storage name for a bundle tensor (`§Weights identity`).
fn bundle_storage_name(storage: fwe_formats::model_bundle::ModelTensorStorage) -> &'static str {
    use fwe_formats::model_bundle::ModelTensorStorage as S;
    match storage {
        S::F32 => "f32",
        S::Iq4Xs => "iq4_xs",
        S::GgmlRaw { qtype } => quant_type_name(qtype),
        S::CptcTrellis => "cptc_trellis",
    }
}

/// Size of one sampled content block (`§Weights identity`).
const SAMPLE_BLOCK_BYTES: u64 = 4096;
/// Sampled content blocks between the first and the last (`§Weights identity`).
const SAMPLE_MIDDLE_COUNT: u64 = 4;

/// The sampled-content windows for a tensor of `byte_len`, in digest order: the first
/// 4 KiB, four 4 KiB blocks starting at `⌊byte_len·k/5⌋` for `k` in `1..=4`, then the
/// last 4 KiB. Windows are clamped to the tensor and may overlap or repeat on small
/// tensors; a window that would be empty is skipped, so a zero-length tensor has none.
/// The order and the formula are part of the contract.
fn sample_ranges(byte_len: u64) -> Vec<(u64, u64)> {
    let mut ranges = Vec::with_capacity(2 + SAMPLE_MIDDLE_COUNT as usize);
    if byte_len == 0 {
        return ranges;
    }
    ranges.push((0, byte_len.min(SAMPLE_BLOCK_BYTES)));
    for k in 1..=SAMPLE_MIDDLE_COUNT {
        if let Some(rel) = byte_len
            .checked_mul(k)
            .map(|v| v / (SAMPLE_MIDDLE_COUNT + 1))
            && rel < byte_len
        {
            ranges.push((rel, SAMPLE_BLOCK_BYTES.min(byte_len - rel)));
        }
    }
    let last_rel = byte_len.saturating_sub(SAMPLE_BLOCK_BYTES);
    ranges.push((last_rel, byte_len - last_rel));
    ranges
}

/// Folds one tensor's directory entry into the weights digest: length-prefixed name,
/// dimension list and quantization name, then the data offset and byte length as
/// little-endian `u64`s (`§Weights identity`).
fn fold_tensor_header(
    hasher: &mut Hasher,
    name: &str,
    dims: &[u64],
    quant: &str,
    data_offset: u64,
    byte_len: u64,
) {
    hasher.update(&(name.len() as u64).to_le_bytes());
    hasher.update(name.as_bytes());
    hasher.update(&(dims.len() as u64).to_le_bytes());
    for dim in dims {
        hasher.update(&dim.to_le_bytes());
    }
    hasher.update(&(quant.len() as u64).to_le_bytes());
    hasher.update(quant.as_bytes());
    hasher.update(&data_offset.to_le_bytes());
    hasher.update(&byte_len.to_le_bytes());
}

/// Folds one sampled content window into the weights digest: its relative offset and
/// byte count as little-endian `u64`s, then the raw bytes (`§Weights identity`).
fn fold_sample(hasher: &mut Hasher, rel_offset: u64, bytes: &[u8]) {
    hasher.update(&rel_offset.to_le_bytes());
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

/// The server's `model.weights` identity (`§Weights identity`): a BLAKE3-128 digest
/// over every tensor's directory entry plus sampled weight content, in file order. It
/// is a sampled digest, not an integrity check: a weight byte outside the sampled
/// windows can change without changing the identity. A checkpoint that stores tensors
/// in a quantization format the engine cannot compute in is an error, never a
/// placeholder value.
///
/// The reads run with readahead off (`ReadPattern::Random`) and every window's pages,
/// widened to whole `page_bytes` pages, are dropped from the page cache afterwards, so the
/// identity leaves no page cache behind for the loader to trip over on unified-memory
/// machines; normal readahead is restored before the loader runs.
pub(super) fn weights_identity(
    checkpoint: &ModelCheckpoint,
    page_bytes: u64,
) -> Result<String, String> {
    match checkpoint {
        ModelCheckpoint::Gguf(sharded) => sharded.advise_read_pattern(ReadPattern::Random),
        ModelCheckpoint::Bundle(reader) => reader.advise_read_pattern(ReadPattern::Random),
    }
    let digest = sampled_digest(checkpoint, page_bytes);
    match checkpoint {
        ModelCheckpoint::Gguf(sharded) => sharded.advise_read_pattern(ReadPattern::Normal),
        ModelCheckpoint::Bundle(reader) => reader.advise_read_pattern(ReadPattern::Normal),
    }
    digest
}

fn sampled_digest(checkpoint: &ModelCheckpoint, page_bytes: u64) -> Result<String, String> {
    let mut hasher = Hasher::new();
    match checkpoint {
        ModelCheckpoint::Gguf(sharded) => {
            for tensor in sharded.tensors() {
                let quant = tensor
                    .ggml_type()
                    .to_core_quant_type()
                    .map_err(|err| format!("tensor `{}`: {err}", tensor.name()))
                    .map(quant_type_name)?;
                fold_tensor_header(
                    &mut hasher,
                    tensor.name(),
                    tensor.dims(),
                    quant,
                    tensor.data_rel_offset(),
                    tensor.byte_len(),
                );
                let ranges = sample_ranges(tensor.byte_len());
                let mut block = [0u8; SAMPLE_BLOCK_BYTES as usize];
                for &(rel, len) in &ranges {
                    // `len` never exceeds `SAMPLE_BLOCK_BYTES` by construction.
                    let dst = &mut block[..len as usize];
                    sharded
                        .read_tensor_slice_at(tensor.name(), rel, dst)
                        .map_err(|err| format!("sampling tensor `{}`: {err}", tensor.name()))?;
                    fold_sample(&mut hasher, rel, dst);
                }
                for &(rel, len) in &ranges {
                    sharded
                        .advise_tensor_pages_dontneed(tensor.name(), rel, len, page_bytes)
                        .map_err(|err| format!("sampling tensor `{}`: {err}", tensor.name()))?;
                }
            }
        }
        ModelCheckpoint::Bundle(reader) => {
            for tensor in reader.manifest().tensors() {
                fold_tensor_header(
                    &mut hasher,
                    tensor.name(),
                    tensor.dims(),
                    bundle_storage_name(tensor.storage()),
                    tensor.byte_offset(),
                    tensor.byte_len(),
                );
                let ranges = sample_ranges(tensor.byte_len());
                let mut block = [0u8; SAMPLE_BLOCK_BYTES as usize];
                for &(rel, len) in &ranges {
                    let dst = &mut block[..len as usize];
                    reader
                        .read_tensor_slice_bytes_into(tensor, rel, dst)
                        .map_err(|err| format!("sampling tensor `{}`: {err}", tensor.name()))?;
                    fold_sample(&mut hasher, rel, dst);
                }
                for &(rel, len) in &ranges {
                    reader
                        .advise_tensor_pages_dontneed(tensor, rel, len, page_bytes)
                        .map_err(|err| format!("sampling tensor `{}`: {err}", tensor.name()))?;
                }
            }
        }
    }
    Ok(weights_digest_hex(&hasher.finalize()))
}

/// Measured throughput rates (`§Rate semantics`): one prefill figure and one aggregate
/// decode figure per observed concurrency. Every figure is `None` until measured. The
/// prefill figure is a token-weighted running average whose history weight is capped,
/// so old samples fade; the decode figures are EWMA-smoothed per concurrency bucket;
/// every stored average is clamped so one outlier request cannot swing routing.
#[derive(Debug, Default, Clone)]
pub(super) struct RateTracker {
    /// Stored prefill average and the prompt tokens of history it weighs (capped).
    prefill: Option<(f64, f64)>,
    decode: Vec<Option<f64>>,
}

impl RateTracker {
    /// Weight of each new sample in the decode EWMA.
    const ALPHA: f64 = 0.25;
    /// Cap on the prompt tokens of history the prefill average weighs.
    const PREFILL_HISTORY_TOKENS: f64 = 1_048_576.0;
    /// Clamp on every stored average: one outlier request cannot swing routing.
    const CLAMP_MIN: f64 = 0.1;
    const CLAMP_MAX: f64 = 100_000.0;

    fn clamp(average: f64) -> f64 {
        average.clamp(Self::CLAMP_MIN, Self::CLAMP_MAX)
    }

    fn decode_ewma(current: Option<f64>, sample: f64) -> f64 {
        let next = match current {
            None => sample,
            Some(c) => c + Self::ALPHA * (sample - c),
        };
        Self::clamp(next)
    }

    /// Records one finished request's prefill throughput (`prompt_tokens` over prefill
    /// wall time, contention included), weighted by its prompt tokens so a large
    /// prefill moves the average more than a small one; the history it is averaged
    /// against weighs at most [`Self::PREFILL_HISTORY_TOKENS`].
    pub(super) fn record_prefill(&mut self, prompt_tokens: usize, tok_per_s: f64) {
        let weight = prompt_tokens as f64;
        let next = match self.prefill {
            None => (tok_per_s, weight),
            Some((average, seen)) => (
                (average * seen + tok_per_s * weight) / (seen + weight),
                seen + weight,
            ),
        };
        self.prefill = Some((
            Self::clamp(next.0),
            next.1.min(Self::PREFILL_HISTORY_TOKENS),
        ));
    }

    /// Records one finished request's decode: it ran with `busy` conversations in the
    /// decode phase and saw `per_stream_tok_per_s`. The bucket stores the aggregate
    /// rate the spec defines (`per-stream rate * busy`).
    pub(super) fn record_decode(&mut self, busy: usize, per_stream_tok_per_s: f64) {
        if busy == 0 {
            return;
        }
        let idx = busy - 1;
        if idx >= self.decode.len() {
            self.decode.resize(idx + 1, None);
        }
        self.decode[idx] = Some(Self::decode_ewma(
            self.decode[idx],
            per_stream_tok_per_s * busy as f64,
        ));
    }

    pub(super) fn to_json(&self) -> Value {
        json!({
            "prefill_tok_s": self.prefill.as_ref().map(|(rate, _)| rate),
            "decode_tok_s": self.decode,
        })
    }
}

/// The `model` block of the signals response: which weights the server holds and the
/// arithmetic order it computes in (§Weights identity and arithmetic order).
pub(super) struct ModelIdentity<'a> {
    pub(super) id: &'a str,
    pub(super) weights: &'a str,
    pub(super) order_id: Option<&'a str>,
}

/// Builds the `GET /fwe/v1/signals` response body. `instance` names this server process;
/// `slots` carries one mutex-guarded snapshot per conversation and sizes the slot list;
/// `rates` is a copy of the measured figures, so no lock is held while the body is
/// written; `draining` is true once the slot worker is gone. Every slot reports
/// `reuse: "full_resident_prefix"`: its chain covers the whole resident prefix, so a
/// router may count `cached_tokens` only when the slot's whole chain is a prefix of the
/// request's chain and the request is pinned to the slot (`§Matching`).
pub(super) fn signals_body(
    identity: &ModelIdentity<'_>,
    instance: &str,
    slots_n_ctx: &[usize],
    slots: &[Mutex<PublishedSlot>],
    rates: &RateTracker,
    queue_depth: usize,
    draining: bool,
) -> Value {
    let slot_list: Vec<Value> = slots
        .iter()
        .enumerate()
        .map(|(i, slot)| {
            // A poisoned mutex still carries the last written snapshot; no writer of
            // this lock can panic while holding it.
            let slot = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            let resident = slot.state.resident();
            let slot_n_ctx = slots_n_ctx
                .get(i)
                .copied()
                .or_else(|| slots_n_ctx.last().copied())
                .unwrap_or(0);
            json!({
                "id": i,
                "epoch": slot.epoch,
                "state": slot.state.name(),
                "n_ctx": slot_n_ctx,
                "cached_tokens": resident.map_or(0, |r| r.cached_tokens),
                "reuse": "full_resident_prefix",
                "prefix": resident.map_or(Value::Null, |r| r.chain.to_json()),
            })
        })
        .collect();
    json!({
        "schema_version": SCHEMA_VERSION,
        "instance": instance,
        "model": { "id": identity.id, "weights": identity.weights, "order_id": identity.order_id },
        "draining": draining,
        "queue_depth": queue_depth,
        "slots": slot_list,
        "rates": rates.to_json(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::ChatMl;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn tokenizer() -> Result<BpeTokenizer, Box<dyn std::error::Error>> {
        Ok(BpeTokenizer::byte_level(
            &["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
            Some("<|im_end|>"),
        )?)
    }

    /// A parsed chat request plus everything [`ChainRequest::new`] takes, built the way
    /// the chat route builds it.
    struct Prepared {
        request: ChatCompletionRequest,
        raw_messages: Vec<Value>,
        rendered: RenderedChatPrompt,
        prompt: Vec<u32>,
        boundaries: Vec<usize>,
    }

    fn prepare(body: &str) -> Result<Prepared, Box<dyn std::error::Error>> {
        let request: ChatCompletionRequest = serde_json::from_str(body)?;
        let raw: Value = serde_json::from_str(body)?;
        let raw_messages = raw["messages"].as_array().ok_or("messages")?.clone();
        let rendered = ChatMl.render(&request)?;
        let (prompt, boundaries) = rendered.encode_with_message_boundaries(&tokenizer()?);
        Ok(Prepared {
            request,
            raw_messages,
            rendered,
            prompt,
            boundaries,
        })
    }

    fn chain_request(
        body: &str,
        salt: Option<&[u8; 32]>,
    ) -> Result<Option<ChainRequest>, Box<dyn std::error::Error>> {
        let p = prepare(body)?;
        Ok(ChainRequest::new(
            "chatml",
            p.request,
            &p.raw_messages,
            &p.rendered,
            &p.prompt,
            &p.boundaries,
            salt,
        ))
    }

    fn hashes(body: &str) -> Result<Vec<u64>, Box<dyn std::error::Error>> {
        Ok(chain_request(body, None)?
            .ok_or("request carries a chain")?
            .chain
            .hashes)
    }

    /// BLAKE3 truncated to 8 bytes, little-endian, over `parts` — recomputed here from
    /// the rule the spec pins, independent of the helpers under test.
    fn pinned(parts: &[&[u8]]) -> u64 {
        let mut hasher = Hasher::new();
        for part in parts {
            hasher.update(part);
        }
        let mut le = [0u8; 8];
        le.copy_from_slice(&hasher.finalize().as_bytes()[..8]);
        u64::from_le_bytes(le)
    }

    #[test]
    fn chain_hash_matches_pinned_bytes() -> TestResult {
        let chain = chain_request(r#"{"messages":[{"role":"user","content":"hello"}]}"#, None)?
            .ok_or("chain")?;
        let seed = pinned(&[br#"{"add_generation_prompt":true,"enable_thinking":true,"preserve_thinking":true,"reasoning_effort":"xhigh","template":"chatml","tools":null}"#]);
        let h0 = pinned(&[&seed.to_le_bytes(), br#"{"content":"hello","role":"user"}"#]);
        assert_eq!(chain.chain.hashes, vec![h0]);
        Ok(())
    }

    #[test]
    fn chain_seed_captures_render_context() -> TestResult {
        let base = hashes(r#"{"messages":[{"role":"user","content":"hello"}]}"#)?;
        for variant in [
            r#"{"messages":[{"role":"user","content":"hello"}],"reasoning_effort":"low"}"#,
            r#"{"messages":[{"role":"user","content":"hello"}],"enable_thinking":false}"#,
            r#"{"messages":[{"role":"user","content":"hello"}],"add_generation_prompt":false}"#,
            r#"{"messages":[{"role":"user","content":"hello"}],"tools":[{"type":"function","function":{"name":"f"}}]}"#,
        ] {
            assert_ne!(hashes(variant)?, base, "{variant} must seed differently");
        }
        Ok(())
    }

    /// The seed carries the controls as resolved: spellings that render identically seed
    /// identically.
    #[test]
    fn chain_seed_carries_resolved_controls() -> TestResult {
        let same = |a: &str, b: &str| -> TestResult {
            let user = r#""messages":[{"role":"user","content":"hello"}]"#;
            assert_eq!(
                hashes(&format!("{{{user},{a}}}"))?,
                hashes(&format!("{{{user},{b}}}"))?,
                "{a} and {b} render identically"
            );
            Ok(())
        };
        // Absent, explicit `true` and explicit `null` all resolve the same way.
        same(
            r#""add_generation_prompt":true"#,
            r#""add_generation_prompt":null"#,
        )?;
        assert_eq!(
            hashes(r#"{"messages":[{"role":"user","content":"hello"}]}"#)?,
            hashes(
                r#"{"messages":[{"role":"user","content":"hello"}],"add_generation_prompt":true}"#
            )?,
            "absent and explicit true are the same control"
        );
        same(
            r#""reasoning_effort":"high""#,
            r#""reasoning_effort":"xhigh""#,
        )?;
        same(
            r#""chat_template_kwargs":{"reasoning_effort":"high"}"#,
            r#""reasoning_effort":"xhigh""#,
        )?;
        // With thinking off no effort renders, so none is seeded.
        same(
            r#""enable_thinking":false,"reasoning_effort":"low""#,
            r#""enable_thinking":false"#,
        )?;
        // Explicit nulls count as absent; the kwargs take precedence over the top level.
        same(
            r#""chat_template_kwargs":{"enable_thinking":null},"enable_thinking":false"#,
            r#""enable_thinking":false"#,
        )?;
        same(
            r#""chat_template_kwargs":{"enable_thinking":true},"enable_thinking":false"#,
            r#""enable_thinking":true"#,
        )?;
        Ok(())
    }

    /// The hashed value is the message object as received: an explicit `null` differs
    /// from an absent key, an unmodelled key reaches the digest, and key order does not.
    #[test]
    fn chain_hashes_the_raw_message_object() -> TestResult {
        let call = r#""tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]"#;
        let with_null = hashes(&format!(
            r#"{{"messages":[{{"role":"user","content":"q"}},{{"role":"assistant","content":null,{call}}}]}}"#
        ))?;
        let without = hashes(&format!(
            r#"{{"messages":[{{"role":"user","content":"q"}},{{"role":"assistant",{call}}}]}}"#
        ))?;
        assert_eq!(with_null[0], without[0]);
        assert_ne!(
            with_null[1], without[1],
            "explicit null is part of the object"
        );

        let named = hashes(r#"{"messages":[{"role":"user","content":"q","name":"sam"}]}"#)?;
        let plain = hashes(r#"{"messages":[{"role":"user","content":"q"}]}"#)?;
        assert_ne!(named, plain, "an unmodelled key reaches the digest");
        let reordered = hashes(r#"{"messages":[{"name":"sam","content":"q","role":"user"}]}"#)?;
        assert_eq!(named, reordered, "key order does not");
        Ok(())
    }

    /// The leading system/developer group is one element hashing the array of its member
    /// objects, even with a single member; its token count is the merged block's end.
    #[test]
    fn system_group_is_one_array_element() -> TestResult {
        let body = r#"{"messages":[{"role":"system","content":"a"},{"role":"developer","content":"b"},{"role":"user","content":"hi"}]}"#;
        let chain = chain_request(body, None)?.ok_or("chain")?;
        assert_eq!(chain.chain.hashes.len(), 2);
        let p = prepare(body)?;
        assert_eq!(chain.chain.tokens, vec![p.boundaries[1], p.boundaries[2]]);
        assert_eq!(
            p.boundaries[0], p.boundaries[1],
            "members share the merged boundary"
        );
        let seed = blake3_64(
            None,
            jcs::chain_form(&seed_record("chatml", &p.request, &p.rendered))?.as_bytes(),
        );
        let group = br#"[{"content":"a","role":"system"},{"content":"b","role":"developer"}]"#;
        assert_eq!(chain.chain.hashes[0], pinned(&[&seed.to_le_bytes(), group]));

        let single = chain_request(
            r#"{"messages":[{"role":"system","content":"a"},{"role":"user","content":"hi"}]}"#,
            None,
        )?
        .ok_or("chain")?;
        let p = prepare(
            r#"{"messages":[{"role":"system","content":"a"},{"role":"user","content":"hi"}]}"#,
        )?;
        let seed = blake3_64(
            None,
            jcs::chain_form(&seed_record("chatml", &p.request, &p.rendered))?.as_bytes(),
        );
        assert_eq!(
            single.chain.hashes[0],
            pinned(&[&seed.to_le_bytes(), br#"[{"content":"a","role":"system"}]"#])
        );
        Ok(())
    }

    #[test]
    fn salt_changes_hashes() -> TestResult {
        let body = r#"{"messages":[{"role":"user","content":"hello"}]}"#;
        let mut salt = [0u8; 32];
        salt[0] = 7;
        let unsalted = chain_request(body, None)?.ok_or("chain")?.chain.hashes;
        let salted = chain_request(body, Some(&salt))?
            .ok_or("chain")?
            .chain
            .hashes;
        let again = chain_request(body, Some(&salt))?
            .ok_or("chain")?
            .chain
            .hashes;
        assert_ne!(unsalted, salted);
        assert_eq!(salted, again);
        Ok(())
    }

    /// A render that is not prefix-stable carries no chain: with `preserve_thinking:
    /// false` an assistant turn renders differently once a later query follows it.
    #[test]
    fn unpreserved_thinking_carries_no_chain() -> TestResult {
        for body in [
            r#"{"messages":[{"role":"user","content":"q"}],"chat_template_kwargs":{"preserve_thinking":false}}"#,
            r#"{"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"a"},{"role":"user","content":"q2"}],"chat_template_kwargs":{"preserve_thinking":false}}"#,
        ] {
            assert!(chain_request(body, None)?.is_none(), "{body}");
        }
        Ok(())
    }

    /// A number whose rendered text differs from its canonical text gives the request no
    /// chain: `0.0` and `0` hash alike under JCS but render differently.
    #[test]
    fn ambiguous_numbers_carry_no_chain() -> TestResult {
        let tool = |min: &str| {
            format!(
                r#"{{"tools":[{{"type":"function","function":{{"name":"f","parameters":{{"type":"object","properties":{{"x":{{"type":"number","minimum":{min}}}}}}}}}}}],"messages":[{{"role":"user","content":"q"}}]}}"#
            )
        };
        assert!(chain_request(&tool("0"), None)?.is_some());
        assert!(chain_request(&tool("0.5"), None)?.is_some());
        assert!(chain_request(&tool("0.0"), None)?.is_none());
        assert!(chain_request(&tool("1e2"), None)?.is_none());
        let args = |v: &str| {
            format!(
                r#"{{"messages":[{{"role":"user","content":"q"}},{{"role":"assistant","content":"","tool_calls":[{{"function":{{"name":"f","arguments":{{"x":{v}}}}}}}]}}]}}"#
            )
        };
        assert!(chain_request(&args("3"), None)?.is_some());
        assert!(chain_request(&args("-0.0"), None)?.is_none());
        assert!(chain_request(&args("9007199254740993"), None)?.is_none());
        Ok(())
    }

    fn turn(content: Option<&str>, reasoning: Option<&str>) -> Value {
        let mut m = serde_json::Map::new();
        m.insert("role".to_owned(), json!("assistant"));
        m.insert(
            "content".to_owned(),
            content.map_or(Value::Null, |c| json!(c)),
        );
        if let Some(r) = reasoning {
            m.insert("reasoning_content".to_owned(), json!(r));
        }
        Value::Object(m)
    }

    /// The resident chain appends the generated turn only when the committed tokens are
    /// verified to be a prefix of the follow-up render.
    #[test]
    fn resident_chain_appends_only_verified_turns() -> TestResult {
        let tok = tokenizer()?;
        let body = r#"{"messages":[{"role":"user","content":"q"}],"chat_template_kwargs":{"enable_thinking":false}}"#;
        let p = prepare(body)?;
        let chain = chain_request(body, None)?.ok_or("chain")?;
        // The engine committed the prompt plus the answer's tokens (the final stop token is
        // sampled, not fed).
        let mut committed = p.prompt.clone();
        committed.extend(tok.encode("answer", false));
        let resident = chain
            .resident(&ChatMl, &tok, None, &turn(Some("answer"), None), &committed)
            .ok_or("a verified turn is published")?;
        assert_eq!(resident.cached_tokens, committed.len());
        assert_eq!(resident.chain.hashes.len(), 2);
        assert_eq!(resident.chain.hashes[0], chain.chain.hashes[0]);
        let expect = pinned(&[
            &chain.chain.hashes[0].to_le_bytes(),
            br#"{"content":"answer","role":"assistant"}"#,
        ]);
        assert_eq!(resident.chain.hashes[1], expect);
        assert!(resident.chain.tokens[1] >= resident.cached_tokens);

        // A turn that stopped short of what was streamed (the last emitted token is not
        // fed) is still a prefix of the render.
        let short = &committed[..committed.len() - 1];
        assert!(
            chain
                .resident(&ChatMl, &tok, None, &turn(Some("answer"), None), short)
                .is_some()
        );

        // Tokens the stream never showed (held back by the splitter, or text the turn
        // does not render) are not verified: no chain.
        let mut extra = committed.clone();
        extra.extend(tok.encode(" more", false));
        assert!(
            chain
                .resident(&ChatMl, &tok, None, &turn(Some("answer"), None), &extra)
                .is_none()
        );

        // Sampled tokens that differ from the re-tokenized text are not verified either.
        let mut special = p.prompt.clone();
        special.extend(tok.encode("<think>", true));
        assert!(
            chain
                .resident(&ChatMl, &tok, None, &turn(Some("<think>"), None), &special)
                .is_none()
        );
        Ok(())
    }

    /// A request without the generation prompt renders a plain continuation: the last
    /// message keeps its closing template and no assistant opener follows it, so no
    /// follow-up render can start with the request's own render. The request still
    /// carries a chain (the seed records the switch), but the slot publishes none for
    /// it and a router credits none.
    #[test]
    fn no_chain_is_published_without_the_generation_prompt() -> TestResult {
        let tok = tokenizer()?;
        let false_body = r#"{"messages":[{"role":"user","content":"q"}],"add_generation_prompt":false,"chat_template_kwargs":{"enable_thinking":false}}"#;
        let chain = chain_request(false_body, None)?.ok_or("the request still carries a chain")?;
        let p = prepare(false_body)?;
        // The last message's boundary covers every rendered segment, closing template
        // included: nothing is reserved for a generated opener.
        assert_eq!(
            p.rendered.message_end_segments,
            vec![p.rendered.segments.len()]
        );
        assert_eq!(chain.chain.tokens, vec![p.prompt.len()]);
        let mut committed = p.prompt.clone();
        committed.extend(tok.encode("answer", false));
        assert!(
            chain
                .resident(&ChatMl, &tok, None, &turn(Some("answer"), None), &committed)
                .is_none(),
            "no chain is published without the generation prompt"
        );

        // The same request with the generation prompt publishes one: the switch is the
        // only difference.
        let true_body = r#"{"messages":[{"role":"user","content":"q"}],"add_generation_prompt":true,"chat_template_kwargs":{"enable_thinking":false}}"#;
        let chain = chain_request(true_body, None)?.ok_or("chain")?;
        let p = prepare(true_body)?;
        // The closing template and the assistant opener merge into one follow-up-owned
        // segment that the last message's boundary excludes.
        assert_eq!(
            p.rendered.message_end_segments,
            vec![p.rendered.segments.len() - 1]
        );
        let mut committed = p.prompt.clone();
        committed.extend(tok.encode("answer", false));
        assert!(
            chain
                .resident(&ChatMl, &tok, None, &turn(Some("answer"), None), &committed)
                .is_some()
        );
        Ok(())
    }

    /// A thinking turn whose reasoning keeps the model's own newline before the closing
    /// tag renders back to exactly the generated tokens (the template trims the
    /// reasoning), so the slot publishes the turn with every committed token.
    #[test]
    fn thinking_turn_with_trailing_newline_is_published() -> TestResult {
        let tok = tokenizer()?;
        let body = r#"{"messages":[{"role":"user","content":"q"}]}"#;
        let p = prepare(body)?;
        let chain = chain_request(body, None)?.ok_or("chain")?;
        let close_think = ["</", "think>"].concat();
        let mut committed = p.prompt.clone();
        committed.extend(tok.encode(&format!("abc\n{close_think}\n\nanswer"), true));
        let resident = chain
            .resident(
                &ChatMl,
                &tok,
                None,
                &turn(Some("answer"), Some("abc\n")),
                &committed,
            )
            .ok_or("the turn is published")?;
        assert_eq!(resident.cached_tokens, committed.len());
        assert_eq!(resident.chain.hashes.len(), 2);
        assert_eq!(resident.chain.hashes[0], chain.chain.hashes[0]);
        assert!(resident.chain.tokens[1] >= committed.len());
        Ok(())
    }

    #[test]
    fn rate_tracker_ewma_clamps_and_buckets_by_concurrency() -> TestResult {
        let mut rates = RateTracker::default();
        assert!(rates.to_json()["prefill_tok_s"].is_null());
        rates.record_prefill(1, 1000.0);
        rates.record_prefill(1, 1000.0);
        rates.record_prefill(1, 1_000_000.0);
        let (p, _) = rates.prefill.ok_or("prefill should be measured")?;
        assert!((p - 100_000.0).abs() < 1e-9, "stored average clamped: {p}");

        rates.record_decode(0, 5.0); // ignored: no conversation in the decode phase
        rates.record_decode(2, 10.0);
        rates.record_decode(1, 100.0);
        assert_eq!(rates.decode.len(), 2);
        assert_eq!(rates.decode[1], Some(20.0)); // 10 tok/s per stream * 2 busy
        assert_eq!(rates.decode[0], Some(100.0));
        Ok(())
    }

    /// The prefill average weighs at most a capped history, so a lasting change in the
    /// server's prefill speed moves the figure (`§Rate semantics`).
    #[test]
    fn prefill_average_forgets_old_samples() -> TestResult {
        let mut rates = RateTracker::default();
        for _ in 0..64 {
            rates.record_prefill(1_000_000, 1_000.0);
        }
        rates.record_prefill(1_048_576, 3_000.0);
        let (stored, seen) = rates.prefill.ok_or("measured")?;
        assert!(
            (stored - 2_000.0).abs() < 1e-6,
            "history and the new sample weigh alike: {stored}"
        );
        assert_eq!(seen, RateTracker::PREFILL_HISTORY_TOKENS);
        Ok(())
    }

    /// A zero-length tensor has no sampled windows (`§Weights identity`).
    #[test]
    fn zero_length_tensor_has_no_windows() {
        assert!(sample_ranges(0).is_empty());
        assert_eq!(sample_ranges(1), vec![(0, 1); 6]);
    }

    /// Deterministic payload bytes so two checkpoints differ only where a test flips them.
    fn pattern_payload(len: usize, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
            .collect()
    }

    struct TestGgufTensor {
        name: &'static str,
        dims: &'static [u64],
        ggml_type: fwe_formats::gguf::GgmlType,
        payload: Vec<u8>,
    }

    /// Writes a single-file GGUF checkpoint with the given tensors and opens it the way
    /// `cmd_serve` does, so the weights identity is exercised against real file reads.
    fn open_test_checkpoint(
        dir: &tempfile::TempDir,
        tensors: &[TestGgufTensor],
    ) -> Result<ModelCheckpoint, Box<dyn std::error::Error>> {
        use fwe_formats::gguf_writer::{GgufKv, GgufTensorData, write_gguf};
        let path = dir.path().join("model.gguf");
        let mut file = std::fs::File::create(&path)?;
        let data: Vec<GgufTensorData<'_>> = tensors
            .iter()
            .map(|t| GgufTensorData {
                name: t.name,
                dims: t.dims,
                ggml_type: t.ggml_type,
                payload: &t.payload,
            })
            .collect();
        write_gguf(
            &mut file,
            &[GgufKv::Str("general.architecture", "qwen38")],
            &data,
        )?;
        drop(file);
        let (_, checkpoint) = ModelCheckpoint::open(&path)?;
        Ok(checkpoint)
    }

    #[test]
    fn weights_string_is_32_lowercase_hex_characters() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let checkpoint = open_test_checkpoint(
            &dir,
            &[TestGgufTensor {
                name: "blk.0.attn_q",
                dims: &[1024],
                ggml_type: fwe_formats::gguf::GgmlType::F32,
                payload: pattern_payload(4096, 0),
            }],
        )?;
        let weights = weights_identity(&checkpoint, 4096)?;
        assert_eq!(
            weights.len(),
            32,
            "128-bit digest renders as 32 hex characters: {weights}"
        );
        assert!(
            weights
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "weights is lower-case hex: {weights}"
        );
        Ok(())
    }

    #[test]
    fn weights_differ_when_a_sampled_weight_byte_differs() -> Result<(), Box<dyn std::error::Error>>
    {
        // 65536 bytes: the sampled blocks are the first 4 KiB, four 4 KiB blocks at
        // byte_len·k/5 (13107, 26214, 39321, 52428) and the last 4 KiB. Offset 14000
        // lies inside the first middle block.
        let payload_a = pattern_payload(65536, 0);
        let mut payload_b = payload_a.clone();
        payload_b[14_000] ^= 0xff;
        let dir = tempfile::tempdir()?;
        let checkpoint_a = open_test_checkpoint(
            &dir,
            &[TestGgufTensor {
                name: "blk.0.attn_q",
                dims: &[16384],
                ggml_type: fwe_formats::gguf::GgmlType::F32,
                payload: payload_a,
            }],
        )?;
        let dir_b = tempfile::tempdir()?;
        let checkpoint_b = open_test_checkpoint(
            &dir_b,
            &[TestGgufTensor {
                name: "blk.0.attn_q",
                dims: &[16384],
                ggml_type: fwe_formats::gguf::GgmlType::F32,
                payload: payload_b,
            }],
        )?;
        assert_ne!(
            weights_identity(&checkpoint_a, 4096)?,
            weights_identity(&checkpoint_b, 4096)?,
            "a weight byte inside a sampled block must change the digest"
        );
        Ok(())
    }

    #[test]
    fn weights_ignore_change_outside_sampled_blocks() -> Result<(), Box<dyn std::error::Error>> {
        // Offset 20000 lies in the gap between the sampled blocks of a 65536-byte tensor;
        // the identity is a sampled digest, so this flip must not change it.
        let payload_a = pattern_payload(65536, 0);
        let mut payload_b = payload_a.clone();
        payload_b[20_000] ^= 0xff;
        let dir = tempfile::tempdir()?;
        let checkpoint_a = open_test_checkpoint(
            &dir,
            &[TestGgufTensor {
                name: "blk.0.attn_q",
                dims: &[16384],
                ggml_type: fwe_formats::gguf::GgmlType::F32,
                payload: payload_a,
            }],
        )?;
        let dir_b = tempfile::tempdir()?;
        let checkpoint_b = open_test_checkpoint(
            &dir_b,
            &[TestGgufTensor {
                name: "blk.0.attn_q",
                dims: &[16384],
                ggml_type: fwe_formats::gguf::GgmlType::F32,
                payload: payload_b,
            }],
        )?;
        assert_eq!(
            weights_identity(&checkpoint_a, 4096)?,
            weights_identity(&checkpoint_b, 4096)?,
            "changes outside the sampled blocks must not change the digest"
        );
        Ok(())
    }

    #[test]
    fn weights_unsupported_ggml_quant_type_is_an_error() -> Result<(), Box<dyn std::error::Error>> {
        // `Q4_0` is a valid GGUF tensor type but has no fwe-core `QuantType`; the identity
        // must refuse it instead of silently folding a placeholder value.
        let dir = tempfile::tempdir()?;
        let checkpoint = open_test_checkpoint(
            &dir,
            &[TestGgufTensor {
                name: "blk.0.attn_q",
                dims: &[32],
                ggml_type: fwe_formats::gguf::GgmlType::Q4_0,
                payload: vec![0u8; 18],
            }],
        )?;
        match weights_identity(&checkpoint, 4096) {
            Ok(weights) => {
                Err(format!("unsupported quant type must error, got weights {weights}").into())
            }
            Err(err) => {
                assert!(
                    err.contains("blk.0.attn_q"),
                    "error names the offending tensor: {err}"
                );
                Ok(())
            }
        }
    }

    #[test]
    fn weights_matches_independent_blake3_reference() -> Result<(), Box<dyn std::error::Error>> {
        // The expected digest is built here from the contract framing by hand, without
        // `weights_identity`, so the fixture pins the exact folded byte layout.
        let payload_a = pattern_payload(65536, 0);
        let payload_b = pattern_payload(4096, 7);
        let dir = tempfile::tempdir()?;
        let checkpoint = open_test_checkpoint(
            &dir,
            &[
                TestGgufTensor {
                    name: "blk.0.attn_q",
                    dims: &[16384],
                    ggml_type: fwe_formats::gguf::GgmlType::F32,
                    payload: payload_a.clone(),
                },
                TestGgufTensor {
                    name: "blk.0.ffn",
                    dims: &[2048],
                    ggml_type: fwe_formats::gguf::GgmlType::F16,
                    payload: payload_b.clone(),
                },
            ],
        )?;
        let mut h = blake3::Hasher::new();
        h.update(&12u64.to_le_bytes());
        h.update(b"blk.0.attn_q");
        h.update(&1u64.to_le_bytes());
        h.update(&16384u64.to_le_bytes());
        h.update(&3u64.to_le_bytes());
        h.update(b"f32");
        h.update(&0u64.to_le_bytes());
        h.update(&65536u64.to_le_bytes());
        for (rel, len) in [
            (0u64, 4096u64),
            (13107, 4096),
            (26214, 4096),
            (39321, 4096),
            (52428, 4096),
            (61440, 4096),
        ] {
            h.update(&rel.to_le_bytes());
            h.update(&len.to_le_bytes());
            h.update(&payload_a[rel as usize..(rel + len) as usize]);
        }
        h.update(&9u64.to_le_bytes());
        h.update(b"blk.0.ffn");
        h.update(&1u64.to_le_bytes());
        h.update(&2048u64.to_le_bytes());
        h.update(&3u64.to_le_bytes());
        h.update(b"f16");
        h.update(&65536u64.to_le_bytes());
        h.update(&4096u64.to_le_bytes());
        for (rel, len) in [
            (0u64, 4096u64),
            (819, 3277),
            (1638, 2458),
            (2457, 1639),
            (3276, 820),
            (0, 4096),
        ] {
            h.update(&rel.to_le_bytes());
            h.update(&len.to_le_bytes());
            h.update(&payload_b[rel as usize..(rel + len) as usize]);
        }
        let out = h.finalize();
        let expected: String = out.as_bytes()[..16]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(weights_identity(&checkpoint, 4096)?, expected);
        Ok(())
    }

    #[test]
    fn signals_body_reports_slots_and_null_rates() -> TestResult {
        let tok = tokenizer()?;
        let body = r#"{"messages":[{"role":"user","content":"q"}],"chat_template_kwargs":{"enable_thinking":false}}"#;
        let p = prepare(body)?;
        let resident = chain_request(body, None)?
            .ok_or("chain")?
            .resident(&ChatMl, &tok, None, &turn(Some("a"), None), &p.prompt)
            .ok_or("resident")?;
        let slots = vec![
            Mutex::new(PublishedSlot {
                epoch: 3,
                state: SlotState::Decode,
                n_tokens: 12,
            }),
            Mutex::new(PublishedSlot {
                epoch: 1,
                state: SlotState::Idle(Some(resident)),
                n_tokens: p.prompt.len(),
            }),
            Mutex::new(PublishedSlot::default()),
        ];
        let rates = RateTracker::default();
        let identity = ModelIdentity {
            id: "qwen3.8-27b",
            weights: "9f34c8d21b7e0a559f34c8d21b7e0a55",
            order_id: Some("ggml-cpu-neon@028082ef8"),
        };
        let body = signals_body(
            &identity,
            "5eed5eed5eed5eed",
            &[1_048_576, 204_800, 32_768],
            &slots,
            &rates,
            2,
            false,
        );
        assert_eq!(body["schema_version"], SCHEMA_VERSION);
        assert_eq!(body["instance"], "5eed5eed5eed5eed");
        assert_eq!(body["slots"][0]["epoch"], 3);
        assert_eq!(body["slots"][0]["n_ctx"], 1_048_576);
        assert_eq!(body["slots"][1]["n_ctx"], 204_800);
        assert_eq!(body["slots"][2]["n_ctx"], 32_768);
        assert_eq!(body["model"]["order_id"], "ggml-cpu-neon@028082ef8");
        assert_eq!(body["queue_depth"], 2);
        // A busy slot publishes no chain and no cached tokens.
        assert_eq!(body["slots"][0]["state"], "decode");
        assert_eq!(body["slots"][0]["cached_tokens"], 0);
        assert!(body["slots"][0]["prefix"].is_null());
        // An idle slot publishes its verified resident prefix.
        assert_eq!(body["slots"][1]["state"], "idle");
        assert_eq!(body["slots"][1]["cached_tokens"], p.prompt.len());
        let hash = body["slots"][1]["prefix"]["hashes"][1]
            .as_str()
            .ok_or("prefix hash must be a string")?;
        assert_eq!(hash.len(), 16);
        assert!(
            hash.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        );
        assert_eq!(body["slots"][2]["cached_tokens"], 0);
        assert!(body["slots"][2]["prefix"].is_null());
        assert!(body["rates"]["prefill_tok_s"].is_null());
        assert_eq!(body["rates"]["decode_tok_s"], Value::Array(vec![]));
        Ok(())
    }

    /// Golden fixture: the signals body for a fixed resident conversation, checked against
    /// `testdata/signals_golden.json` so wire-format changes are explicit.
    #[test]
    fn golden_body_matches_fixture() -> TestResult {
        let tok = tokenizer()?;
        let body = r#"{"messages":[{"role":"system","content":"You are terse."},{"role":"user","content":"Name the moons of Mars."},{"role":"assistant","content":"Phobos and Deimos."},{"role":"user","content":"Which is larger?"}],"chat_template_kwargs":{"enable_thinking":false}}"#;
        let p = prepare(body)?;
        let mut committed = p.prompt.clone();
        committed.extend(tok.encode("Phobos.", false));
        let resident = chain_request(body, None)?
            .ok_or("chain")?
            .resident(
                &ChatMl,
                &tok,
                None,
                &turn(Some("Phobos."), None),
                &committed,
            )
            .ok_or("resident")?;
        let slots = [Mutex::new(PublishedSlot {
            epoch: 1,
            state: SlotState::Idle(Some(resident)),
            n_tokens: committed.len(),
        })];
        let body = signals_body(
            &ModelIdentity {
                id: "qwen3.8-27b",
                weights: "0123456789abcdef0123456789abcdef",
                order_id: Some("ggml-cpu-neon@028082ef8"),
            },
            "5eed5eed5eed5eed",
            &[32_768],
            &slots,
            &RateTracker::default(),
            0,
            false,
        );
        let golden = include_str!("testdata/signals_golden.json");
        assert_eq!(
            serde_json::to_string_pretty(&body)?,
            golden.trim_end(),
            "body diverged from the fixture"
        );
        Ok(())
    }

    /// The stored decode average is clamped, not the sample: an outlier pulls the
    /// average to the clamp ceiling but no further (`§Rate semantics`).
    #[test]
    fn decode_ewma_clamps_the_stored_average() {
        let mut rates = RateTracker::default();
        rates.record_decode(1, 50_000.0);
        rates.record_decode(1, 1_000_000.0);
        assert_eq!(rates.decode[0], Some(100_000.0));
    }

    /// Prefill samples average weighted by their prompt tokens (`§Rate semantics`).
    #[test]
    fn prefill_average_weights_by_prompt_tokens() -> TestResult {
        let mut rates = RateTracker::default();
        rates.record_prefill(100, 1_000.0);
        rates.record_prefill(10, 2_000.0);
        let weighted = (1_000.0 * 100.0 + 2_000.0 * 10.0) / 110.0;
        let (stored, _) = rates.prefill.ok_or("a prefill figure was recorded")?;
        assert!(
            (stored - weighted).abs() < 1e-9,
            "token-weighted average {stored}, expected {weighted}"
        );
        Ok(())
    }
}
