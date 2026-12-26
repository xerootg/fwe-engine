//! Scheduler signals (`docs/spec/scheduler-signals.md`): per-slot KV-prefix chains,
//! measured throughput rates, the weights identity and the arithmetic order that say
//! which servers can continue each other's text.

use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use fwe_core::digest::FNV_PRIME_64;
use serde_json::{Value, json};

use crate::chat::{ChatMessage, IncomingToolCall, MessageContent};
use crate::engine::ModelCheckpoint;

/// Standard 64-bit FNV-1a offset basis (`0xcbf29ce484222325`). The chain digest uses the
/// standard basis, not the fork's, so a router computes the same chain with any FNV-1a
/// implementation (`§Prefix chain` of the spec).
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

/// The message-boundary identity of one slot's resident KV prefix: `hashes[i]` identifies
/// the request messages `0..=i` (`§Prefix chain`), `tokens[i]` is the prompt-token count
/// the server's own tokenizer produces up to message `i`'s rendered block.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct PrefixChain {
    hashes: Vec<u64>,
    tokens: Vec<usize>,
}

impl PrefixChain {
    /// Computes the chain over `messages`, with the cumulative token counts
    /// `boundary_tokens` produced by the renderer. The two slices are parallel; a
    /// mismatch truncates to the shorter (cannot happen: both come from one request).
    pub(super) fn compute(messages: &[ChatMessage], boundary_tokens: &[usize]) -> Self {
        let n = messages.len().min(boundary_tokens.len());
        let mut hashes = Vec::with_capacity(n);
        let mut h = FNV_OFFSET_BASIS;
        for msg in &messages[..n] {
            let mut buf = Vec::new();
            buf.extend_from_slice(&h.to_le_bytes());
            buf.extend_from_slice(msg.role.as_bytes());
            buf.push(0x00);
            buf.extend_from_slice(&canonical_content(msg));
            h = fnv1a64(FNV_OFFSET_BASIS, &buf);
            hashes.push(h);
        }
        Self {
            hashes,
            tokens: boundary_tokens[..n].to_vec(),
        }
    }

    fn to_json(&self) -> Value {
        json!({
            "hashes": self.hashes,
            "tokens": self.tokens,
        })
    }
}

/// The canonical content bytes of one chat message (`§Canonical content`): content text
/// or text parts, then `reasoning_content`, then tool calls, each field tagged.
fn canonical_content(msg: &ChatMessage) -> Vec<u8> {
    let mut out = Vec::new();
    match msg.content.as_ref() {
        None => {}
        Some(MessageContent::Text(s)) => out.extend_from_slice(s.as_bytes()),
        Some(MessageContent::Parts(parts)) => {
            for part in parts {
                out.push(0x01);
                out.extend_from_slice(part.text.as_deref().unwrap_or("").as_bytes());
            }
        }
    }
    if let Some(reasoning) = msg.reasoning_content.as_deref() {
        out.push(0x03);
        out.extend_from_slice(reasoning.as_bytes());
    }
    if let Some(calls) = msg.tool_calls.as_ref() {
        for call in calls {
            out.push(0x04);
            let (name, arguments) = tool_call_parts(call);
            out.extend_from_slice(name.as_bytes());
            out.push(0x00);
            if let Some(value) = arguments {
                // serde_json objects are BTreeMaps here (no `preserve_order`), so the
                // compact serialization has lexicographically sorted keys.
                if let Ok(encoded) = serde_json::to_vec(value) {
                    out.extend_from_slice(&encoded);
                }
            }
        }
    }
    out
}

/// A tool call's function name and arguments, accepting the `function` object form and
/// the bare `name`/`arguments` form. Arguments that are JSON strings are parsed so both
/// client shapes hash alike; unparseable ones hash as absent (the renderer rejects them
/// before a chain is computed, so this only guards the hashing itself).
fn tool_call_parts(call: &IncomingToolCall) -> (&str, Option<&serde_json::Value>) {
    match (call.function.as_ref(), call.name.as_deref()) {
        (Some(function), _) => (function.name.as_str(), function.arguments.as_ref()),
        (None, Some(name)) => (name, call.arguments.as_ref()),
        (None, None) => ("", None),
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
        "schema_version": 1,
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
    use crate::chat::{ChatMessage, IncomingFunctionCall};

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_owned(),
            content: Some(MessageContent::Text(content.to_owned())),
            reasoning_content: None,
            tool_calls: None,
        }
    }

    /// FNV-1a 64 test vectors from the reference specification.
    #[test]
    fn fnv1a64_matches_reference_vectors() {
        assert_eq!(fnv1a64(FNV_OFFSET_BASIS, b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(FNV_OFFSET_BASIS, b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a64(FNV_OFFSET_BASIS, b"foobar"), 0x85944171f73967e8);
    }

    #[test]
    fn chain_hashes_role_and_content_in_order() {
        // h_i = FNV1a64(h_{i-1} LE || role || 0x00 || content), recomputed by hand here
        // from the same rule the spec pins, so a drift in the helper cannot pass silently.
        let messages = [msg("system", "be brief"), msg("user", "hello")];
        let chain = PrefixChain::compute(&messages, &[16, 32]);
        assert_eq!(chain.hashes.len(), 2);
        assert_eq!(chain.tokens, vec![16, 32]);

        let expect = |prev: u64, role: &str, content: &str| -> u64 {
            let mut buf = Vec::new();
            buf.extend_from_slice(&prev.to_le_bytes());
            buf.extend_from_slice(role.as_bytes());
            buf.push(0x00);
            buf.extend_from_slice(content.as_bytes());
            fnv1a64(FNV_OFFSET_BASIS, &buf)
        };
        let h0 = expect(FNV_OFFSET_BASIS, "system", "be brief");
        let h1 = expect(h0, "user", "hello");
        assert_eq!(chain.hashes, vec![h0, h1]);
    }

    #[test]
    fn chain_distinguishes_reasoning_tool_calls_and_content_forms() {
        let assistant_plain = msg("assistant", "answer");
        let mut assistant_reasoning = msg("assistant", "answer");
        assistant_reasoning.reasoning_content = Some("think".to_owned());
        let plain = PrefixChain::compute(std::slice::from_ref(&assistant_plain), &[1]);
        let reasoned = PrefixChain::compute(std::slice::from_ref(&assistant_reasoning), &[1]);
        assert_ne!(plain.hashes, reasoned.hashes);

        let mut with_call = msg("assistant", "");
        with_call.tool_calls = Some(vec![IncomingToolCall {
            function: Some(IncomingFunctionCall {
                name: "f".to_owned(),
                arguments: Some(serde_json::json!({"b": 1, "a": "x"})),
            }),
            name: None,
            arguments: None,
        }]);
        let called = PrefixChain::compute(&[with_call], &[1]);
        assert_ne!(plain.hashes, called.hashes);

        // A parts-array text message hashes like its concatenated text: the part tag
        // bytes differ from raw concatenation, so the two forms are distinct chains.
        let mut parts = msg("user", "");
        parts.content = Some(MessageContent::Parts(vec![crate::chat::ContentPart {
            kind: Some("text".to_owned()),
            text: Some("hello".to_owned()),
        }]));
        let as_parts = PrefixChain::compute(&[parts], &[1]);
        let as_text = PrefixChain::compute(&[msg("user", "hello")], &[1]);
        assert_ne!(as_parts.hashes, as_text.hashes);
        assert_eq!(as_parts.tokens, as_text.tokens);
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
    fn signals_body_reports_slots_and_null_rates() {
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
        assert_eq!(body["schema_version"], 1);
        assert_eq!(body["model"]["id"], "qwen3.8-27b");
        assert_eq!(body["model"]["weights"], "9f34c8d21b7e0a55");
        assert_eq!(body["model"]["order_id"], "ggml-cpu-neon@028082ef8");
        assert_eq!(body["draining"], false);
        assert_eq!(body["queue_depth"], 2);
        assert_eq!(body["slots"][0]["state"], "decode");
        assert_eq!(body["slots"][0]["cached_tokens"], 8421);
        assert_eq!(body["slots"][0]["prefix"]["tokens"][0], 128);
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
        let chain = PrefixChain::compute(&messages, &tokens);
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
