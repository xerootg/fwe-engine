//! Scheduler signals (`docs/spec/scheduler-signals.md`): per-slot KV-prefix chains,
//! measured throughput rates, the weights identity and the arithmetic order that say
//! which servers can continue each other's text.

use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use blake3::Hasher;
use fwe_core::digest::FNV_PRIME_64;
use serde_json::{Value, json};

use crate::chat::{ChatMessage, RenderFlags};
use crate::engine::ModelCheckpoint;
/// Standard 64-bit FNV-1a offset basis (`0xcbf29ce484222325`).
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// Folds `bytes` into a standard 64-bit FNV-1a accumulator. The prime is the reference
/// fork's, which is the standard FNV-1a 64 prime.
const fn fnv1a64(mut h: u64, bytes: &[u8]) -> u64 {
    let mut i = 0usize;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(FNV_PRIME_64);
        i += 1;
    }
    h
}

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

/// Accumulates the weights-identity digest (`§Weights identity and arithmetic order`):
/// FNV-1a 64 over the architecture label and every tensor's directory entry.
pub(super) struct WeightsIdentity {
    h: u64,
}

impl WeightsIdentity {
    /// Starts the digest over `arch`.
    pub(super) fn new(arch: &str) -> Self {
        Self {
            h: fnv1a64(FNV_OFFSET_BASIS, arch.as_bytes()),
        }
    }

    /// Folds one tensor's directory entry: name, dimensions, storage type and byte length.
    pub(super) fn tensor(&mut self, name: &str, dims: &[u64], storage: u32, byte_len: u64) {
        let h = &mut self.h;
        *h = fnv1a64(*h, name.as_bytes());
        *h = fnv1a64(*h, &[0x00]);
        for d in dims {
            *h = fnv1a64(*h, &d.to_le_bytes());
        }
        *h = fnv1a64(*h, &storage.to_le_bytes());
        *h = fnv1a64(*h, &byte_len.to_le_bytes());
    }

    /// Finishes the digest as the 16-hex-character weights string.
    pub(super) fn finish(self) -> String {
        format!("{:016x}", self.h)
    }
}

/// A stable numeric identity for a bundle tensor's storage layout (`§Weights identity
/// and arithmetic order`): the enum order is fixed, so the mapping never changes under
/// an existing server.
pub(super) fn bundle_storage_identity(
    storage: fwe_formats::model_bundle::ModelTensorStorage,
) -> u32 {
    use fwe_core::ggml_quant::QuantType;
    use fwe_formats::model_bundle::ModelTensorStorage;
    match storage {
        ModelTensorStorage::F32 => 0,
        ModelTensorStorage::Iq4Xs => 1,
        ModelTensorStorage::GgmlRaw { qtype } => {
            2 + QuantType::ALL.iter().position(|&q| q == qtype).unwrap_or(0) as u32
        }
        ModelTensorStorage::CptcTrellis => 2 + QuantType::ALL.len() as u32,
    }
}

/// The server's `model.weights` identity (`§Weights identity and arithmetic order`):
/// the FNV-1a 64 digest over the architecture label and every tensor's directory
/// entry, taken from the checkpoint header only.
pub(super) fn weights_identity(checkpoint: &ModelCheckpoint, arch: &str) -> String {
    let mut id = WeightsIdentity::new(arch);
    match checkpoint {
        ModelCheckpoint::Gguf(sharded) => {
            for tensor in sharded.tensors() {
                id.tensor(
                    tensor.name(),
                    tensor.dims(),
                    tensor.ggml_type().raw(),
                    tensor.byte_len(),
                );
            }
        }
        ModelCheckpoint::Bundle(reader) => {
            for tensor in reader.manifest().tensors() {
                id.tensor(
                    tensor.name(),
                    tensor.dims(),
                    bundle_storage_identity(tensor.storage()),
                    tensor.byte_len(),
                );
            }
        }
    }
    id.finish()
}

/// Measured throughput rates (`§Rate semantics`): one prefill figure and one aggregate
/// decode figure per observed concurrency. Every figure is `None` until measured.
#[derive(Debug, Default)]
pub(super) struct RateTracker {
    prefill: Option<f64>,
    decode: Vec<Option<f64>>,
}

impl RateTracker {
    /// Weight of each new sample in the EWMA.
    const ALPHA: f64 = 0.25;
    /// Sample clamp: one outlier request cannot swing routing.
    const CLAMP_MIN: f64 = 0.1;
    const CLAMP_MAX: f64 = 100_000.0;

    fn ewma(current: Option<f64>, sample: f64) -> f64 {
        let s = sample.clamp(Self::CLAMP_MIN, Self::CLAMP_MAX);
        match current {
            None => s,
            Some(c) => c + Self::ALPHA * (s - c),
        }
    }

    /// Records one finished request's prefill throughput (prompt tokens over prefill
    /// wall time, contention included).
    pub(super) fn record_prefill(&mut self, tok_per_s: f64) {
        self.prefill = Some(Self::ewma(self.prefill, tok_per_s));
    }

    /// Records one finished request's decode: it ran with `busy` conversations busy on
    /// average and saw `per_stream_tok_per_s`. The bucket stores the aggregate rate the
    /// spec defines (`per-stream rate * busy`).
    pub(super) fn record_decode(&mut self, busy: usize, per_stream_tok_per_s: f64) {
        if busy == 0 {
            return;
        }
        let idx = busy - 1;
        if idx >= self.decode.len() {
            self.decode.resize(idx + 1, None);
        }
        self.decode[idx] = Some(Self::ewma(
            self.decode[idx],
            per_stream_tok_per_s * busy as f64,
        ));
    }

    fn to_json(&self) -> Value {
        json!({
            "prefill_tok_s": self.prefill,
            "decode_tok_s": self.decode,
        })
    }
}

/// Per-slot live state the slot worker publishes for the signals endpoint. The worker
/// owns the engine, so the HTTP side reads these atomics instead of the conversations.
pub(super) struct SlotSignals {
    /// `SLOT_IDLE` / `SLOT_PREFILL` / `SLOT_DECODE` per conversation.
    pub(super) phase: Box<[AtomicU8]>,
    /// Tokens resident in each conversation's KV cache.
    pub(super) cached_tokens: Box<[AtomicUsize]>,
}

impl SlotSignals {
    /// Zeroed state for `conversations` conversations.
    pub(super) fn new(conversations: usize) -> Self {
        Self {
            phase: (0..conversations)
                .map(|_| AtomicU8::new(SLOT_IDLE))
                .collect(),
            cached_tokens: (0..conversations).map(|_| AtomicUsize::new(0)).collect(),
        }
    }
}

/// Slot state names as the contract defines them.
pub(super) const SLOT_IDLE: u8 = 0;
pub(super) const SLOT_PREFILL: u8 = 1;
pub(super) const SLOT_DECODE: u8 = 2;

/// The `model` block of the signals response: which weights the server holds and the
/// arithmetic order it computes in (§Weights identity and arithmetic order).
pub(super) struct ModelIdentity<'a> {
    pub(super) id: &'a str,
    pub(super) weights: &'a str,
    pub(super) order_id: Option<&'a str>,
}

/// Builds the `GET /fwe/v1/signals` response body from the shared state's published
/// values. `slots` carries the per-slot published state and sizes the slot list;
/// `chain(slot)` returns the slot's resident prefix chain; `rates` and `queue_depth`
/// are the measured figures; `draining` is always false for this server (it has no
/// drain state).
pub(super) fn signals_body(
    identity: &ModelIdentity<'_>,
    n_ctx: usize,
    slots: &SlotSignals,
    chain: impl Fn(usize) -> Option<PrefixChain>,
    rates: &RateTracker,
    queue_depth: usize,
) -> Value {
    let slot_list: Vec<Value> = (0..slots.phase.len())
        .map(|i| {
            let state = slots
                .phase
                .get(i)
                .map_or(SLOT_IDLE, |p| p.load(Ordering::Acquire));
            let state_name = match state {
                SLOT_PREFILL => "prefill",
                SLOT_DECODE => "decode",
                _ => "idle",
            };
            let cached = slots
                .cached_tokens
                .get(i)
                .map_or(0, |c| c.load(Ordering::Acquire));
            let prefix = chain(i).map_or(Value::Null, |c| c.to_json());
            json!({
                "id": i,
                "state": state_name,
                "n_ctx": n_ctx,
                "cached_tokens": cached,
                "prefix": prefix,
            })
        })
        .collect();
    json!({
        "schema_version": 2,
        "model": { "id": identity.id, "weights": identity.weights, "order_id": identity.order_id },
        "draining": false,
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
    fn rate_tracker_ewma_clamps_and_buckets_by_concurrency() {
        let mut rates = RateTracker::default();
        assert!(rates.to_json()["prefill_tok_s"].is_null());
        rates.record_prefill(1000.0);
        rates.record_prefill(1000.0);
        rates.record_prefill(1_000_000.0); // clamped to 100 000
        assert!(rates.prefill.is_some(), "prefill should be measured");
        let p = rates.prefill.unwrap_or_default();
        assert!((p - 25_750.0).abs() < 1e-9, "ewma drift: {p}");

        rates.record_decode(0, 5.0); // ignored: no conversation busy
        rates.record_decode(2, 10.0);
        rates.record_decode(1, 100.0);
        assert_eq!(rates.decode.len(), 2);
        assert_eq!(rates.decode[1], Some(20.0)); // 10 tok/s per stream * 2 busy
        assert_eq!(rates.decode[0], Some(100.0));
    }

    #[test]
    fn weights_identity_folds_arch_and_tensor_directory() {
        let mut a = WeightsIdentity::new("qwen35");
        a.tensor("blk.0.attn_q", &[4096, 4096], 8, 4_194_304);
        let weights_a = a.finish();
        let mut b = WeightsIdentity::new("qwen35");
        b.tensor("blk.0.attn_q", &[4096, 4096], 8, 4_194_304);
        assert_eq!(weights_a, b.finish());
        assert_eq!(weights_a.len(), 16);

        let mut c = WeightsIdentity::new("qwen35");
        c.tensor("blk.0.attn_q", &[4096, 4096], 8, 4_194_303);
        assert_ne!(weights_a, c.finish(), "byte length must enter the digest");
        let mut d = WeightsIdentity::new("qwen35");
        d.tensor("blk.0.attn_k", &[4096, 4096], 8, 4_194_304);
        assert_ne!(weights_a, d.finish(), "tensor name must enter the digest");
        let mut e = WeightsIdentity::new("glm5");
        e.tensor("blk.0.attn_q", &[4096, 4096], 8, 4_194_304);
        assert_ne!(weights_a, e.finish(), "architecture must enter the digest");
    }

    #[test]
    fn signals_body_reports_slots_and_null_rates() -> Result<(), Box<dyn std::error::Error>> {
        let slots = SlotSignals::new(2);
        slots.phase[0].store(SLOT_DECODE, Ordering::Relaxed);
        slots.cached_tokens[0].store(8421, Ordering::Relaxed);
        let rates = RateTracker::default();
        let chain = PrefixChain {
            hashes: vec![7_103_028_104_395_193_265],
            tokens: vec![128],
        };
        let identity = ModelIdentity {
            id: "qwen3.8-27b",
            weights: "9f34c8d21b7e0a55",
            order_id: Some("ggml-cpu-neon@028082ef8"),
        };
        let body = signals_body(
            &identity,
            32_768,
            &slots,
            |i| (i == 0).then_some(chain.clone()),
            &rates,
            2,
        );
        assert_eq!(body["schema_version"], 2);
        assert_eq!(body["model"]["id"], "qwen3.8-27b");
        assert_eq!(body["model"]["weights"], "9f34c8d21b7e0a55");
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
                weights: "9f34c8d21b7e0a55",
                order_id: None,
            },
            32_768,
            &SlotSignals::new(1),
            |_| None,
            &rates,
            0,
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
        let slots = SlotSignals::new(1);
        slots.cached_tokens[0].store(88, Ordering::Relaxed);
        let body = signals_body(
            &ModelIdentity {
                id: "qwen3.8-27b",
                weights: "0123456789abcdef",
                order_id: Some("ggml-cpu-neon@028082ef8"),
            },
            32_768,
            &slots,
            |_| Some(chain.clone()),
            &RateTracker::default(),
            0,
        );
        let golden = include_str!("testdata/signals_golden.json");
        assert_eq!(
            serde_json::to_string_pretty(&body)?,
            golden.trim_end(),
            "body diverged from the fixture"
        );
        Ok(())
    }
}
