//! Scheduler signals (`docs/spec/scheduler-signals.md`): per-slot KV-prefix chains,
//! measured throughput rates, the weights identity and the arithmetic order that say
//! which servers can continue each other's text.

use std::sync::Mutex;

use blake3::Hasher;
use serde_json::{Value, json};

use crate::chat::{ChatMessage, RenderFlags};
use crate::engine::ModelCheckpoint;
/// The chain digest: BLAKE3 (keyed when a fleet salt is configured) truncated to its
/// first 8 bytes, read little-endian (`§Prefix chain` of `docs/spec/scheduler-signals.md`).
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

/// Formats one chain hash the way the contract emits it: 16 lower-case hex characters.
fn chain_hash_hex(h: u64) -> String {
    format!("{h:016x}")
}

/// Canonicalizes a JSON value to its RFC 8785 (JCS) form. Serialization of the whole
/// message object goes through this, so both ends of the contract hash identical bytes.
fn jcs(value: &Value) -> Result<Vec<u8>, String> {
    serde_jcs::to_string(value)
        .map(String::into_bytes)
        .map_err(|err| format!("JCS canonicalization failed: {err}"))
}

/// The chain's seed record (`§Prefix chain`): everything but the messages that changes
/// how a request renders. `tools` is the request's tool-definition array verbatim.
pub(super) struct ChainSeed<'a> {
    pub(super) template: &'a str,
    pub(super) tools: Option<&'a [Value]>,
    pub(super) flags: &'a RenderFlags,
}

impl ChainSeed<'_> {
    fn record(&self) -> Value {
        json!({
            "enable_thinking": self.flags.enable_thinking,
            "preserve_thinking": self.flags.preserve_thinking,
            "reasoning_effort": self.flags.reasoning_effort,
            "template": self.template,
            "tools": self.tools,
        })
    }
}

/// The message-boundary identity of one slot's resident KV prefix: `hashes[i]` identifies
/// chain element `0..=i` (`§Prefix chain`), `tokens[i]` is the prompt-token count the
/// server's own tokenizer produces up to that element's rendered block.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct PrefixChain {
    hashes: Vec<u64>,
    tokens: Vec<usize>,
}

impl PrefixChain {
    /// Extends the chain with the generated assistant turn (`§Prefix chain`): the new
    /// element hashes the canonical form of the assistant message the way a follow-up
    /// request will carry it (content, then reasoning content when non-empty, then the
    /// role), chained from the current last hash, with the resident token count after
    /// this turn as its boundary. An empty chain has no hash to continue from, which
    /// cannot happen for a slot that actually generated a turn.
    pub(super) fn append(
        &self,
        salt: Option<&[u8; 32]>,
        content: &str,
        reasoning: &str,
        cumulative_tokens: usize,
    ) -> Result<PrefixChain, String> {
        let Some(&prev) = self.hashes.last() else {
            return Err("cannot append the generated turn to an empty chain".to_owned());
        };
        let mut value = json!({
            "content": content,
            "role": "assistant",
        });
        if !reasoning.is_empty() {
            value["reasoning_content"] = Value::String(reasoning.to_owned());
        }
        let mut data = Vec::with_capacity(8 + 64);
        data.extend_from_slice(&prev.to_le_bytes());
        data.extend_from_slice(&jcs(&value)?);
        let mut hashes = self.hashes.clone();
        let mut tokens = self.tokens.clone();
        hashes.push(blake3_64(salt, &data));
        tokens.push(cumulative_tokens);
        Ok(Self { hashes, tokens })
    }

    /// Computes the chain over `messages` grouped into chain elements by
    /// `chain_element_of` (parallel to `messages`; the merged leading system group is
    /// element 0), with the cumulative token counts `boundary_tokens` produced by the
    /// renderer. All slices come from one request, so length mismatches truncate to the
    /// shortest (which cannot happen). The error case is unreachable for values that
    /// came out of a JSON parse; it surfaces instead of hashing a degraded form.
    pub(super) fn compute(
        seed: &ChainSeed<'_>,
        messages: &[ChatMessage],
        chain_element_of: &[usize],
        boundary_tokens: &[usize],
        salt: Option<&[u8; 32]>,
    ) -> Result<Self, String> {
        let n = messages
            .len()
            .min(chain_element_of.len())
            .min(boundary_tokens.len());
        // Group message indices by element, in request order: consecutive messages that
        // share an element id belong to one element (the leading merged system group).
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for idx in 0..n {
            match groups.last_mut() {
                Some(group) if chain_element_of[group[0]] == chain_element_of[idx] => {
                    group.push(idx)
                }
                _ => groups.push(vec![idx]),
            }
        }

        let mut h = blake3_64(salt, &jcs(&seed.record())?);
        let mut hashes = Vec::with_capacity(groups.len());
        let mut tokens = Vec::with_capacity(groups.len());
        for element in &groups {
            let value: Value = if element.len() == 1 {
                serde_json::to_value(&messages[element[0]])
                    .map_err(|err| format!("message does not serialize to JSON: {err}"))?
            } else {
                let group: Vec<Value> = element
                    .iter()
                    .map(|&idx| serde_json::to_value(&messages[idx]))
                    .collect::<Result<_, _>>()
                    .map_err(|err| format!("message does not serialize to JSON: {err}"))?;
                Value::Array(group)
            };
            let mut data = Vec::with_capacity(8 + 64);
            data.extend_from_slice(&h.to_le_bytes());
            data.extend_from_slice(&jcs(&value)?);
            h = blake3_64(salt, &data);
            hashes.push(h);
            tokens.push(boundary_tokens[element[element.len() - 1]]);
        }
        Ok(Self { hashes, tokens })
    }

    fn to_json(&self) -> Value {
        json!({
            "hashes": self.hashes.iter().copied().map(chain_hash_hex).collect::<Vec<_>>(),
            "tokens": self.tokens,
        })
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
/// tensors; the order and the formula are part of the contract.
fn sample_ranges(byte_len: u64) -> Vec<(u64, u64)> {
    let mut ranges = Vec::with_capacity(2 + SAMPLE_MIDDLE_COUNT as usize);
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
    let last_len = byte_len - last_rel;
    if last_len > 0 {
        ranges.push((last_rel, last_len));
    }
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
pub(super) fn weights_identity(checkpoint: &ModelCheckpoint) -> Result<String, String> {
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
                        .advise_tensor_slice_dontneed(tensor.name(), rel, len)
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
                        .advise_tensor_slice_dontneed(tensor, rel, len)
                        .map_err(|err| format!("sampling tensor `{}`: {err}", tensor.name()))?;
                }
            }
        }
    }
    Ok(weights_digest_hex(&hasher.finalize()))
}

/// Measured throughput rates (`§Rate semantics`): one prefill figure and one aggregate
/// decode figure per observed concurrency. Every figure is `None` until measured. The
/// prefill figure averages its samples weighted by prompt tokens; the decode figures
/// are EWMA-smoothed per concurrency bucket; every stored average is clamped so one
/// outlier request cannot swing routing.
#[derive(Debug, Default)]
pub(super) struct RateTracker {
    /// Stored prefill average and the prompt tokens it already weighs.
    prefill: Option<(f64, f64)>,
    decode: Vec<Option<f64>>,
}

impl RateTracker {
    /// Weight of each new sample in the decode EWMA.
    const ALPHA: f64 = 0.25;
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
    /// prefill moves the average more than a small one.
    pub(super) fn record_prefill(&mut self, prompt_tokens: usize, tok_per_s: f64) {
        let weight = prompt_tokens as f64;
        let next = match self.prefill {
            None => (tok_per_s, weight),
            Some((average, seen)) => (
                (average * seen + tok_per_s * weight) / (seen + weight),
                seen + weight,
            ),
        };
        self.prefill = Some((Self::clamp(next.0), next.1));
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

/// What phase of a request one conversation is in, as the contract names it.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) enum SlotPhase {
    #[default]
    Idle,
    Prefill,
    Decode,
}

impl SlotPhase {
    fn name(self) -> &'static str {
        match self {
            SlotPhase::Idle => "idle",
            SlotPhase::Prefill => "prefill",
            SlotPhase::Decode => "decode",
        }
    }
}

/// One conversation's published live state: its phase, its resident token count, its
/// resident prefix chain, and whether it is serving a request. The slot worker writes
/// it and the HTTP side reads it behind one mutex per conversation, so a reader never
/// sees a new chain with an old token count (`§Matching`: the count is only credited
/// when it identifies the chain's last element).
#[derive(Debug, Default)]
pub(super) struct SlotSnapshot {
    pub(super) phase: SlotPhase,
    /// Tokens resident in the conversation's KV cache.
    pub(super) cached_tokens: usize,
    pub(super) chain: Option<PrefixChain>,
    /// Whether the conversation is currently serving a request (`/slots`).
    pub(super) busy: bool,
}

/// The `model` block of the signals response: which weights the server holds and the
/// arithmetic order it computes in (§Weights identity and arithmetic order).
pub(super) struct ModelIdentity<'a> {
    pub(super) id: &'a str,
    pub(super) weights: &'a str,
    pub(super) order_id: Option<&'a str>,
}

/// Builds the `GET /fwe/v1/signals` response body from the shared state's published
/// values. `slots` carries one mutex-guarded snapshot per conversation and sizes the
/// slot list; `rates` and `queue_depth` are the measured figures; `draining` is true
/// once the slot worker is gone (every job sender dropped), after which the server
/// accepts no new work. Every slot reports `reuse: "full_resident_prefix"`: its chain
/// covers the whole resident prefix, so the router may count `cached_tokens` only when
/// the slot's whole chain is a prefix of the request's chain (`§Matching`).
pub(super) fn signals_body(
    identity: &ModelIdentity<'_>,
    n_ctx: usize,
    slots: &[Mutex<SlotSnapshot>],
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
            let snapshot = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            json!({
                "id": i,
                "state": snapshot.phase.name(),
                "n_ctx": n_ctx,
                "cached_tokens": snapshot.cached_tokens,
                "reuse": "full_resident_prefix",
                "prefix": snapshot.chain.as_ref().map_or(Value::Null, |c| c.to_json()),
            })
        })
        .collect();
    json!({
        "schema_version": 2,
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
    use crate::chat::{ContentPart, IncomingFunctionCall, IncomingToolCall, MessageContent};
    use serde_json::Map;

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_owned(),
            content: Some(MessageContent::Text(content.to_owned())),
            reasoning_content: None,
            tool_calls: None,
            extra: Map::new(),
        }
    }

    fn flags() -> RenderFlags {
        RenderFlags {
            enable_thinking: true,
            preserve_thinking: true,
            reasoning_effort: "xhigh".to_owned(),
        }
    }

    fn seed<'a>(f: &'a RenderFlags, tools: Option<&'a Value>) -> ChainSeed<'a> {
        ChainSeed {
            template: "chatml",
            tools: tools.map(std::slice::from_ref),
            flags: f,
        }
    }

    /// Computes a one-element-per-message chain (no leading system merge).
    fn compute_simple(messages: &[ChatMessage], tokens: &[usize]) -> Result<PrefixChain, String> {
        let f = flags();
        PrefixChain::compute(
            &seed(&f, None),
            messages,
            &(0..messages.len()).collect::<Vec<_>>(),
            tokens,
            None,
        )
    }

    /// The pinned digest: BLAKE3 (keyed with `salt` when set) truncated to the first
    /// 8 output bytes, little-endian. Recomputed here from the rule the spec pins, so a
    /// drift in the helper cannot pass silently.
    fn expect_hash(salt: Option<&[u8; 32]>, prev: u64, data: &[u8]) -> u64 {
        let mut hasher = match salt {
            Some(key) => Hasher::new_keyed(key),
            None => Hasher::new(),
        };
        hasher.update(&prev.to_le_bytes());
        hasher.update(data);
        let out = hasher.finalize();
        let mut le = [0u8; 8];
        le.copy_from_slice(&out.as_bytes()[..8]);
        u64::from_le_bytes(le)
    }

    #[test]
    fn chain_append_adds_the_generated_turn_element() -> Result<(), Box<dyn std::error::Error>> {
        let messages = [msg("user", "hello")];
        let chain = compute_simple(&messages, &[40])?;
        assert_eq!(chain.hashes.len(), 1);

        // Content-only turn: the element hashes exactly {"content","role"} in JCS form,
        // chained from the previous hash; the cumulative count is the resident total.
        let extended = chain.append(None, "ok", "", 200)?;
        assert_eq!(extended.hashes.len(), 2);
        assert_eq!(extended.tokens, vec![40, 200]);
        let turn_jcs = r#"{"content":"ok","role":"assistant"}"#;
        let expected = expect_hash(None, chain.hashes[0], turn_jcs.as_bytes());
        assert_eq!(extended.hashes[1], expected);

        // A turn that streamed reasoning folds the reasoning_content field too.
        let with_reasoning = chain.append(None, "ok", "thinking", 200)?;
        let reasoning_jcs = r#"{"content":"ok","reasoning_content":"thinking","role":"assistant"}"#;
        let expected_r = expect_hash(None, chain.hashes[0], reasoning_jcs.as_bytes());
        assert_eq!(with_reasoning.hashes[1], expected_r);

        // A chain with no elements has nothing to continue.
        let empty = PrefixChain {
            hashes: Vec::new(),
            tokens: Vec::new(),
        };
        assert!(empty.append(None, "ok", "", 1).is_err());
        Ok(())
    }

    #[test]
    fn chain_hash_matches_pinned_bytes() -> Result<(), Box<dyn std::error::Error>> {
        // The seed record and the message object, written out as their exact JCS forms
        // by hand (keys in UTF-16 code-unit order). Both expected hashes come from
        // hashing those bytes with blake3 directly, independent of `PrefixChain`.
        let f = flags();
        let s = seed(&f, None);
        let seed_jcs = r#"{"enable_thinking":true,"preserve_thinking":true,"reasoning_effort":"xhigh","template":"chatml","tools":null}"#;
        let message_jcs = r#"{"content":"hello","role":"user"}"#;
        // The hand-written form must be the record's canonical form, byte for byte.
        assert_eq!(jcs(&s.record())?, seed_jcs.as_bytes());
        let messages = [msg("user", "hello")];
        assert_eq!(
            jcs(&serde_json::to_value(&messages[0])?)?,
            message_jcs.as_bytes()
        );

        // The seed hash digests the record alone; h_0 then chains the message object
        // over it (previous hash as 8 little-endian bytes).
        let mut hasher = Hasher::new();
        hasher.update(seed_jcs.as_bytes());
        let out = hasher.finalize();
        let mut le = [0u8; 8];
        le.copy_from_slice(&out.as_bytes()[..8]);
        let h_seed = u64::from_le_bytes(le);
        let h0 = expect_hash(None, h_seed, message_jcs.as_bytes());

        let chain = compute_simple(&messages, &[16])?;
        assert_eq!(chain.tokens, vec![16]);
        assert_eq!(chain.hashes, vec![h0]);
        Ok(())
    }

    #[test]
    fn chain_seed_captures_render_context() -> Result<(), Box<dyn std::error::Error>> {
        let f = flags();
        let messages = [msg("user", "hello")];
        let base = compute_simple(&messages, &[16])?;

        let mut alt_flags = flags();
        alt_flags.reasoning_effort = "low".to_owned();
        let alt = PrefixChain::compute(&seed(&alt_flags, None), &messages, &[0], &[16], None)?;
        assert_ne!(base.hashes, alt.hashes, "reasoning_effort must seed h_-1");

        let tools = serde_json::json!([{"type": "function"}]);
        let alt2 = PrefixChain::compute(&seed(&f, Some(&tools)), &messages, &[0], &[16], None)?;
        assert_ne!(base.hashes, alt2.hashes, "tools must seed h_-1");

        let mut disabled = flags();
        disabled.enable_thinking = false;
        let alt3 = PrefixChain::compute(&seed(&disabled, None), &messages, &[0], &[16], None)?;
        assert_ne!(base.hashes, alt3.hashes, "enable_thinking must seed h_-1");
        Ok(())
    }

    #[test]
    fn chain_hashes_whole_message_object() -> Result<(), Box<dyn std::error::Error>> {
        // A field the fork does not model (assistant `name`, user `tool_call_id`) must
        // reach the digest; key order must not.
        let mut named = msg("user", "hello");
        named
            .extra
            .insert("name".to_owned(), Value::String("sam".to_owned()));
        let plain = compute_simple(&[msg("user", "hello")], &[16])?;
        let with_extra = compute_simple(std::slice::from_ref(&named), &[16])?;
        assert_ne!(plain.hashes, with_extra.hashes);

        // Same extra field under a different insertion order hashes identically (JCS).
        let mut reordered = msg("user", "hello");
        reordered
            .extra
            .insert("name".to_owned(), Value::String("sam".to_owned()));
        reordered
            .extra
            .insert("tool_call_id".to_owned(), Value::String("t1".to_owned()));
        let mut other_order = msg("user", "hello");
        other_order
            .extra
            .insert("tool_call_id".to_owned(), Value::String("t1".to_owned()));
        other_order
            .extra
            .insert("name".to_owned(), Value::String("sam".to_owned()));
        let a = compute_simple(std::slice::from_ref(&reordered), &[16])?;
        let b = compute_simple(std::slice::from_ref(&other_order), &[16])?;
        assert_eq!(a.hashes, b.hashes);
        Ok(())
    }

    #[test]
    fn merged_system_group_is_one_element() -> Result<(), Box<dyn std::error::Error>> {
        let messages = [msg("system", "a"), msg("system", "b"), msg("user", "hi")];
        let f = flags();
        let s = seed(&f, None);
        let chain = PrefixChain::compute(&s, &messages, &[0, 0, 1], &[16, 16, 40], None)?;
        assert_eq!(
            chain.hashes.len(),
            2,
            "two system messages hash as one element"
        );
        assert_eq!(
            chain.tokens,
            vec![16, 40],
            "group tokens are the merged block's"
        );

        // The group element hashes the JCS array of the member objects, chained once.
        let group: Vec<Value> = messages[..2]
            .iter()
            .map(serde_json::to_value)
            .collect::<Result<_, _>>()?;
        let h_seed = blake3_64(None, &jcs(&s.record())?);
        let h0 = expect_hash(None, h_seed, &jcs(&Value::Array(group))?);
        let h1 = expect_hash(None, h0, &jcs(&serde_json::to_value(&messages[2])?)?);
        assert_eq!(chain.hashes, vec![h0, h1]);
        Ok(())
    }

    #[test]
    fn salt_changes_hashes() -> Result<(), Box<dyn std::error::Error>> {
        let messages = [msg("user", "hello")];
        let f = flags();
        let s = seed(&f, None);
        let unsalted = PrefixChain::compute(&s, &messages, &[0], &[16], None)?;
        let mut salt = [0u8; 32];
        salt[0] = 7;
        let salted = PrefixChain::compute(&s, &messages, &[0], &[16], Some(&salt))?;
        let salted_again = PrefixChain::compute(&s, &messages, &[0], &[16], Some(&salt))?;
        assert_ne!(unsalted.hashes, salted.hashes);
        assert_eq!(salted.hashes, salted_again.hashes);
        Ok(())
    }

    #[test]
    fn chain_distinguishes_reasoning_tool_calls_and_content_forms()
    -> Result<(), Box<dyn std::error::Error>> {
        let assistant_plain = msg("assistant", "answer");
        let mut assistant_reasoning = msg("assistant", "answer");
        assistant_reasoning.reasoning_content = Some("think".to_owned());
        let plain = compute_simple(std::slice::from_ref(&assistant_plain), &[1])?;
        let reasoned = compute_simple(std::slice::from_ref(&assistant_reasoning), &[1])?;
        assert_ne!(plain.hashes, reasoned.hashes);

        let mut with_call = msg("assistant", "");
        with_call.tool_calls = Some(vec![IncomingToolCall {
            function: Some(IncomingFunctionCall {
                name: "f".to_owned(),
                arguments: Some(serde_json::json!({"b": 1, "a": "x"})),
                extra: Map::new(),
            }),
            name: None,
            arguments: None,
            extra: Map::new(),
        }]);
        let called = compute_simple(&[with_call], &[1])?;
        assert_ne!(plain.hashes, called.hashes);

        // A parts-array text message and its plain-text twin are distinct objects.
        let mut parts = msg("user", "");
        parts.content = Some(MessageContent::Parts(vec![ContentPart {
            kind: Some("text".to_owned()),
            text: Some("hello".to_owned()),
            extra: Map::new(),
        }]));
        let as_parts = compute_simple(&[parts], &[1])?;
        let as_text = compute_simple(&[msg("user", "hello")], &[1])?;
        assert_ne!(as_parts.hashes, as_text.hashes);
        assert_eq!(as_parts.tokens, as_text.tokens);
        Ok(())
    }

    #[test]
    fn rate_tracker_ewma_clamps_and_buckets_by_concurrency()
    -> Result<(), Box<dyn std::error::Error>> {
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
        let weights = weights_identity(&checkpoint)?;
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
            weights_identity(&checkpoint_a)?,
            weights_identity(&checkpoint_b)?,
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
            weights_identity(&checkpoint_a)?,
            weights_identity(&checkpoint_b)?,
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
        match weights_identity(&checkpoint) {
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
        assert_eq!(weights_identity(&checkpoint)?, expected);
        Ok(())
    }

    #[test]
    fn signals_body_reports_slots_and_null_rates() -> Result<(), Box<dyn std::error::Error>> {
        let chain = PrefixChain {
            hashes: vec![7_103_028_104_395_193_265],
            tokens: vec![128],
        };
        let slots = vec![
            Mutex::new(SlotSnapshot {
                phase: SlotPhase::Decode,
                cached_tokens: 8421,
                chain: Some(chain),
                busy: true,
            }),
            Mutex::new(SlotSnapshot::default()),
        ];
        let rates = RateTracker::default();
        let identity = ModelIdentity {
            id: "qwen3.8-27b",
            weights: "9f34c8d21b7e0a559f34c8d21b7e0a55",
            order_id: Some("ggml-cpu-neon@028082ef8"),
        };
        let body = signals_body(&identity, 32_768, &slots, &rates, 2, false);
        assert_eq!(body["schema_version"], 2);
        assert_eq!(body["model"]["id"], "qwen3.8-27b");
        assert_eq!(body["model"]["weights"], "9f34c8d21b7e0a559f34c8d21b7e0a55");
        assert_eq!(body["model"]["order_id"], "ggml-cpu-neon@028082ef8");
        assert_eq!(body["draining"], false);
        assert_eq!(body["queue_depth"], 2);
        assert_eq!(body["slots"][0]["state"], "decode");
        assert_eq!(body["slots"][0]["cached_tokens"], 8421);
        assert_eq!(body["slots"][0]["prefix"]["tokens"][0], 128);
        let hash = body["slots"][0]["prefix"]["hashes"][0]
            .as_str()
            .ok_or("prefix hash must be a string")?;
        assert_eq!(hash.len(), 16, "64-bit hash renders as 16 hex characters");
        assert!(
            hash.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "hash is lower-case hex: {hash}"
        );
        assert_eq!(body["slots"][1]["state"], "idle");
        assert!(body["slots"][1]["prefix"].is_null());
        assert!(body["rates"]["prefill_tok_s"].is_null());
        assert_eq!(body["rates"]["decode_tok_s"], Value::Array(vec![]));

        let orderless = signals_body(
            &ModelIdentity {
                id: "qwen3.8-27b",
                weights: "9f34c8d21b7e0a559f34c8d21b7e0a55",
                order_id: None,
            },
            32_768,
            &[Mutex::new(SlotSnapshot::default())],
            &rates,
            0,
            false,
        );
        assert!(orderless["model"]["order_id"].is_null());
        Ok(())
    }

    /// Golden fixture: the chain and signals body for a fixed two-turn request, checked
    /// against `testdata/signals_golden.json` so wire-format changes are explicit.
    #[test]
    fn golden_body_matches_fixture() -> Result<(), Box<dyn std::error::Error>> {
        let messages = [
            msg("system", "You are terse."),
            msg("user", "Name the moons of Mars."),
            msg("assistant", "Phobos and Deimos."),
            msg("user", "Which is larger?"),
        ];
        let tokens = [16, 40, 88, 124];
        // The leading system message is element 0; the later messages are their own
        // elements, exactly as the renderer groups them.
        let grouping = [0, 1, 2, 3];
        let f = flags();
        let chain = PrefixChain::compute(&seed(&f, None), &messages, &grouping, &tokens, None)?;
        let slots = [Mutex::new(SlotSnapshot {
            cached_tokens: 88,
            chain: Some(chain),
            ..SlotSnapshot::default()
        })];
        let body = signals_body(
            &ModelIdentity {
                id: "qwen3.8-27b",
                weights: "0123456789abcdef0123456789abcdef",
                order_id: Some("ggml-cpu-neon@028082ef8"),
            },
            32_768,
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
    /// average to the clamp ceiling but no further, and later normal samples can still
    /// pull it back down (`§Rate semantics`).
    #[test]
    fn decode_ewma_clamps_the_stored_average() {
        let mut rates = RateTracker::default();
        rates.record_decode(1, 50_000.0);
        rates.record_decode(1, 1_000_000.0);
        assert_eq!(rates.decode[0], Some(100_000.0));
    }

    /// Prefill samples average weighted by their prompt tokens: a large prefill says
    /// more about the server's prefill throughput than a small one (`§Rate
    /// semantics`).
    #[test]
    fn prefill_ewma_weights_by_prompt_tokens() -> Result<(), Box<dyn std::error::Error>> {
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
