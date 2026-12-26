# Scheduler signals contract

Version 1 — `schema_version: 1`.

`fwe serve` exposes one GET endpoint that reports the scheduling signals an external
router needs to place requests across a fleet of inference servers: per-slot KV-cache
prefix identity, per-slot state, queue depth, measured throughput rates, the server's
weight-set identity, and the arithmetic order it computes in — together they say which
servers can continue each other's text bit-for-bit.

The contract is engine-neutral. Nothing in it is shaped around a particular server's
internals: a router consumes `schema_version` and the fields below, and each server
implementation reports what it can measure and `null` for what it cannot. A server
must never invent a value.

## Endpoint

`GET /fwe/v1/signals`

Authentication is identical to `/slots`: when the server runs with an API key, the
request must carry it (`Authorization: Bearer …` or `X-Api-Key`); without a key the
endpoint is open. The response is `application/json`.

## Response

```json
{
  "schema_version": 1,
  "model": {
    "id": "qwen3.8-27b",
    "weights": "9f34c8d21b7e0a55",
    "order_id": "cuda-mmvq-fourwarp-fastmath@028082ef8"
  },
  "draining": false,
  "queue_depth": 2,
  "slots": [
    {
      "id": 0,
      "state": "decode",
      "n_ctx": 32768,
      "cached_tokens": 8421,
      "prefix": {
        "hashes": [7103028104395193265, 13390813779809553654],
        "tokens": [128, 640]
      }
    },
    { "id": 1, "state": "idle", "n_ctx": 32768, "cached_tokens": 0, "prefix": null }
  ],
  "rates": {
    "prefill_tok_s": 912.4,
    "decode_tok_s": [14.8, 19.0, 24.9, null]
  }
}
```

| field | type | meaning |
|---|---|---|
| `schema_version` | integer | Contract version of this document. Bumped on any breaking field change. |
| `model.id` | string | The model identifier the server answers with (its served alias). |
| `model.weights` | string | Opaque weights-identity digest, equal exactly when two servers load the same weight files. See [Weights identity and arithmetic order](#weights-identity-and-arithmetic-order). |
| `model.order_id` | string or null | The canonical arithmetic-order identifier the server computes in, or `null` when it cannot name one. See the same section. |
| `draining` | boolean | True while the server is shutting down or otherwise refusing new work but still serving running requests. |
| `queue_depth` | integer | Requests admitted by the HTTP layer that wait for a free conversation slot. |
| `slots[].id` | integer | Conversation index, stable while the server runs. |
| `slots[].state` | string | `idle` (no request), `prefill` (reading a prompt), `decode` (generating, including its final steps). |
| `slots[].n_ctx` | integer | The slot's context window in tokens. |
| `slots[].cached_tokens` | integer | Tokens resident in the slot's KV cache: the exact sequence the engine would extend if the next prompt continued it (prompt and generated tokens of the request that produced the resident state). 0 for a slot that holds nothing reusable. |
| `slots[].prefix` | object or null | The message-boundary identity of the resident KV prefix; null when the slot holds nothing reusable or the resident request had no message structure (raw completion prompts). See [Prefix chain](#prefix-chain). |
| `rates.prefill_tok_s` | number or null | Measured prompt-processing throughput in tokens per second, `null` until the first request finished. |
| `rates.decode_tok_s` | array of number or null | Element `i` is the aggregate decode throughput in tokens per second observed with `i+1` requests decoding concurrently; `null` until a request finished at that concurrency. The array is as long as measurements exist, at most the conversation count. |

A router that does not understand `schema_version` above the highest version it knows
must treat the server as signal-less and fall back to its own estimates, not guess at
field meanings.

## Prefix chain

The router computes, for every incoming chat request, the same chain the server
computes over that request's messages. The chain identifies *which part of an
incoming prompt a slot's KV cache already holds*, exactly, without a tokenizer on the
router side.

### Chain definition

Given a request's messages `m_0 … m_{n-1}` in request order (leading `system` /
`developer` messages first, as the client sent them):

```
h_-1 = 0
h_i  = FNV1a64( h_{i-1} as 8 little-endian bytes
             || role_utf8(m_i) || 0x00
             || canonical_content(m_i) )
```

`FNV1a64` is the standard 64-bit FNV-1a: offset basis `0xcbf29ce484222325`, prime
`0x100000001b3`, per byte `h = (h XOR byte) * prime`, all modulo 2^64.

### Canonical content

The canonical content bytes of a message are the concatenation, in this order, of
every field it carries:

| field | bytes |
|---|---|
| text content | the content string, UTF-8 |
| a content parts array | for each part in order: `0x01 \|\| part.text UTF-8` (text parts; the only part type this engine serves) |
| `reasoning_content`, when present | `0x03 \|\| the string, UTF-8` |
| each tool call, in order | `0x04 \|\| function name UTF-8 \|\| 0x00 \|\| arguments JSON` |

Arguments JSON is compact (no whitespace), object keys sorted lexicographically,
integers without a fractional part, and floats in shortest round-trip form. A
hash mismatch across implementations only loses a cache hit (the router
under-counts reuse); it can never misroute, so implementations that differ on
exotic JSON degrade gracefully.

### Cumulative token counts

Alongside the hashes the server reports, for every message `i`, `tokens[i]`: the
number of prompt tokens its own tokenizer produces for the rendered prompt up to the
end of message `i`'s rendered block. These counts are the server's own tokenization:
the router never tokenizes.

Consecutive leading `system`/`developer` messages are merged by the chat template
into one rendered block; every message of that group reports the token count of the
whole merged block. A boundary count is therefore exact for matching the group's
end, and each entry of a group repeats it.

### Matching

The router computes the incoming request's chain, then for each slot walks the
slot's `hashes` from the start and finds the longest position `k` where the hash
sequences agree. If `k >= 0`, a request whose first `k+1` messages match the slot's
resident prefix gets approximately `tokens[k]` prompt tokens served from that slot's
cache. The count is exact at message boundaries; tokenization inside a message is
deterministic for identical message content, so a match at `k` implies the same
rendered prefix.

A slot's `prefix` describes the conversation resident at admission time of the
request that produced the KV: the chain is replaced when a new request is admitted
on the slot and cleared when the slot's cache is dropped (a failed request). Between
admission and the prefill completing, the reported chain is the incoming request's —
the slot is busy, so this is the state the next routing decision should reason
about.

## Weights identity and arithmetic order

Two servers produce the same continuation bits only when they load the same weights
and compute in the same arithmetic order. The contract reports the two as separate
fields so a router can grade its choices.

`model.weights` is a 16-hex-character string, the FNV-1a 64 digest (standard basis
and prime, as above) over the server's weight-set identity:

- for a GGUF checkpoint: `general.architecture` UTF-8, then for every tensor in
  directory order: its name UTF-8, `0x00`, each dimension as 8 little-endian bytes,
  the quantization type as 4 little-endian bytes, and the tensor's byte length as 8
  little-endian bytes;
- for a model bundle: `general.architecture`, then the same fields taken from the
  bundle's tensor directory.

The digest covers the tensor directory (names, shapes, quantization types, sizes),
which fully determines the weight layout. It does not read tensor data, so two files
with an identical directory but different tensor bytes would share an identity;
servers built from the same completed weight file always match. Quantized
differently or re-sharded weights produce different identities.

`model.order_id` is the canonical arithmetic-order identifier the server's execution
backend declares, reused verbatim from the engine's own reference-order registry
(for the reference engine the identifiers look like `ggml-cpu-neon@028082ef8`,
`cuda-mmvq-fourwarp-fastmath@028082ef8`, or `ieee-lane32@v1`). It is `null` when the
server cannot name a single order for its compute: a server that does not track the
concept (the llama-server adapter) or one whose work is split across backends
without one declared order.

A router matching servers uses this ladder, cheapest first:

1. **Cache scoring and stream continuation prefer the same weights and the same
   order.** Equal on both fields means bit-identical continuation.
2. **The next choice is the same weights with another order.** The text continues
   coherently but the bits change at the handover; the router counts the event under
   a metric label and logs it as a bit change.
3. **A different weights file is used only if configuration allows it.**

## Rate semantics

All rates are measured on finished requests and smoothed with an EWMA (factor 1/4
toward each new sample), clamped to at least 0.1 and at most 100 000 tokens per
second so a single outlier sample cannot swing routing.

- `prefill_tok_s`: uncached prompt tokens divided by the request's prefill wall
  time. Wall time includes contention from other conversations, so the figure is
  the prefill throughput a request actually sees at typical load, not the
  hardware peak.
- `decode_tok_s[i]`: for a request that decoded with `n` conversations busy on
  average, its generated tokens divided by its decode wall time (its per-stream
  rate, contention included), multiplied by `n`, accumulated in bucket `n-1`. The
  value is the fleet answer to "if this server runs `n` streams, how many tokens per
  second come out in total"; a router divides by `n` for the per-stream rate.
