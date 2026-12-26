# Scheduler signals contract

Version 2 — `schema_version: 2`.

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
  "schema_version": 2,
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
      "reuse": "full_resident_prefix",
      "prefix": {
        "hashes": ["a4c93f1b0d5e8726", "8b1e4d02c9f7a635"],
        "tokens": [128, 640]
      }
    },
    {
      "id": 1,
      "state": "idle",
      "n_ctx": 32768,
      "cached_tokens": 768,
      "reuse": "full_resident_prefix",
      "prefix": {
        "hashes": ["a4c93f1b0d5e8726", "8b1e4d02c9f7a635", "5d9e2c41a8b73f06"],
        "tokens": [128, 640, 768]
      }
    }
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
| `model.weights` | string | Opaque weights-identity digest: the same weight files produce the same value. It is a sampled digest, not an integrity check. See [Weights identity and arithmetic order](#weights-identity-and-arithmetic-order). |
| `model.order_id` | string or null | The canonical arithmetic-order identifier of the backend that holds every matrix after load, or `null` when the compute spans backends or has no reference-order variant. See the same section. |
| `draining` | boolean | True once the server's job queue is lost (`§Lifecycle`): the slot worker stopped. The server still serves its running requests but accepts no new work. |
| `queue_depth` | integer | Requests admitted by the HTTP layer that wait for a free conversation slot. |
| `slots[].id` | integer | Conversation index, stable while the server runs. |
| `slots[].state` | string | `idle` (no request), `prefill` (reading a prompt), `decode` (generating, including its final steps). |
| `slots[].n_ctx` | integer | The slot's context window in tokens. |
| `slots[].cached_tokens` | integer | Tokens resident in the slot's KV cache: the exact sequence the engine would extend if the next prompt continued it (prompt and generated tokens of the request that produced the resident state). 0 for a slot that holds nothing reusable. |
| `slots[].reuse` | string | What the slot's `prefix` claims. `full_resident_prefix`: the chain covers the whole resident prefix, so `cached_tokens` may be counted only when the slot's whole chain is a prefix of the request's chain. `longest_common_prefix`: reserved for a later version, not emitted by this one. See [Matching](#matching). |
| `slots[].prefix` | object or null | The message-boundary identity of the resident KV prefix; null when the slot holds nothing reusable or the resident request had no message structure (raw completion prompts). See [Prefix chain](#prefix-chain). |
| `slots[].prefix.hashes` | array of strings | One 16-lower-case-hex-character chain hash per [chain element](#prefix-chain). |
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

### Chain elements

The chat template groups a request's messages into chain elements: consecutive
leading `system`/`developer` messages are merged by the template into one rendered
block and form **one element** (element 0); every later message is its own element,
numbered in request order. A request with messages `[system, system, user,
assistant, user]` has four elements: the merged system group, then one element per
remaining message.

### Chain coverage

The chain covers a prefix of the request's messages, never all of them blindly: when
the thinking controls make rendering depend on the request's tail
(`preserve_thinking: false`), the chain covers only the messages up to and including
the last `user` message that is not a tool response (the **last query**). A message
after the last query renders differently once a follow-up request moves that query
boundary, so its element's token count could only be wrong; omitting it is an
under-count, which this contract allows, while emitting a wrong count never happens.
When `preserve_thinking: true` the render is prefix-stable and the chain covers every
message. A request with no user message has no last query; when rendering is not
prefix-stable such a request reports no chain at all.

### Seed record

The chain is seeded with a hash over everything but the messages that changes how a
request renders. The seed record is this JSON object:

```json
{
  "enable_thinking": true,
  "preserve_thinking": true,
  "reasoning_effort": "xhigh",
  "template": "chatml",
  "tools": null
}
```

- `template`: the chat template's canonical identifier (for the reference engine,
  `chatml`).
- `tools`: the request's `tools` array verbatim when the request carried tools,
  `null` otherwise.
- `enable_thinking`, `preserve_thinking`, `reasoning_effort`: the thinking controls
  as the renderer resolved them, defaults included (the reference engine resolves
  `enable_thinking: true`, `preserve_thinking: true`, `reasoning_effort: "xhigh"`
  when the request says nothing).

### Chain definition

`JCS(x)` is the canonical JSON form of `x` per RFC 8785 (sorted object keys in
UTF-16 code-unit order, ECMAScript number format, minimal escaping). `BLAKE3_64(x)`
is the first 8 bytes of the BLAKE3 digest of `x`, read as a little-endian 64-bit
integer. A chain hash is emitted as that value in 16 lower-case hex characters.

```
h_-1 = BLAKE3_64( JCS(seed_record) )
h_e  = BLAKE3_64( h_{e-1} as 8 little-endian bytes || JCS(element_e) )
```

Element 0 (the merged system group) hashes the JCS form of the JSON **array** of its
member message objects; every other element hashes the JCS form of its single
message object. A message object is the whole object the client sent — `role`,
`content`, `reasoning_content`, `tool_calls`, and every field beyond the ones this
contract names (`name`, `tool_call_id`, extension keys), exactly as received. Two
clients that send the same message with different key order produce the same hash;
two clients that send semantically different objects never do.

A hash mismatch across implementations only loses a cache hit (the router
under-counts reuse); it can never misroute, so implementations that differ on exotic
JSON degrade gracefully.

### Fleet salt

`fwe serve --signals-salt-env VAR` reads a fleet salt from the environment. The
BLAKE3 key is `BLAKE3(salt string)` (32 bytes), and every digest above then runs as
keyed BLAKE3. Servers configured with the same salt compute identical chains;
salted and unsalted hashes are never comparable, so a router must not mix fleets.

The salt does not hide prompt metadata: `tokens[]` is plain text, so a signals
response still reveals prompt lengths to anyone who can read it. The salt prevents
cross-fleet chain comparison and dictionary precomputation of hashes, nothing more.

### Cumulative token counts

Alongside the hashes the server reports, for every element `e`, `tokens[e]`: the
number of prompt tokens its own tokenizer produces for the rendered prompt up to the
end of element `e`'s rendered block. For the merged system group that is the merged
block's end. These counts are the server's own tokenization: the router never
tokenizes.

### Generated assistant turn

When a request finishes on a slot, the server appends one element for the generated
assistant turn, so a follow-up request that carries that turn as a message can match
the slot's whole resident cache. The appended element hashes the JCS form of

```json
{ "content": "...", "reasoning_content": "...", "role": "assistant" }
```

with `reasoning_content` present only when the turn produced reasoning text, chained
from the request's last hash, and its cumulative token count is the slot's resident
token count after the turn. Because the element hashes exactly these keys, a
follow-up whose assistant message carries additional keys (`name`, tool calls,
extension fields) hashes differently and loses the cache hit — an under-count, never
a wrong count. The appended element exists only when the slot still holds the turn's
cache; a slot whose cache was dropped reports no chain.

### Matching

The router computes the incoming request's chain, then for each slot checks whether
the slot's **whole** `hashes` sequence is a prefix of the request's. With
`reuse: "full_resident_prefix"`, a matching slot's `cached_tokens` is the prompt
token count that request reuses from the slot's cache; a slot whose chain does not
fully prefix the request's chain counts as holding nothing reusable, even when some
leading hashes agree. A partial match is never credited: the slot's resident cache
continues past the agreed elements into text the request does not contain, and this
version's engine can only reuse a resident cache whole. The `tokens` array lets a
router reason about prefix sizes without crediting them; a later
`longest_common_prefix` reuse mode will credit `tokens[k]` for the agreed prefix
instead.

The count is exact at element boundaries; tokenization inside a message is
deterministic for identical message content, so a full-chain match implies the same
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

`model.weights` is a 32-lower-case-hex-character string: BLAKE3 truncated to its
first 16 bytes, rendered as hex. The digest folds every tensor in file order —
directory order for a GGUF checkpoint, manifest order for a model bundle — as this
byte sequence:

- the tensor name as UTF-8, preceded by its byte count as 8 little-endian bytes;
- the dimension count as 8 little-endian bytes, then each dimension as 8
  little-endian bytes (`ne0` first);
- the quantization type as a stable name string (below), preceded by its byte count
  as 8 little-endian bytes;
- the tensor's data offset as 8 little-endian bytes (GGUF: relative to the start of
  the tensor-data section; bundle: relative to the start of its weight blob);
- the tensor's byte length as 8 little-endian bytes;
- six sampled content windows, each as the window's relative offset and byte count
  as 8 little-endian bytes followed by the raw bytes read there.

The sampled windows are, in this order: the first 4 KiB of the tensor, four 4 KiB
windows starting at `⌊byte_len·k/5⌋` for `k` = 1, 2, 3, 4, then the last 4 KiB.
Windows are clamped to the tensor and may overlap or coincide on small tensors;
zero-length windows are skipped. After the reads the server advises the kernel with
`posix_fadvise(POSIX_FADV_DONTNEED)` over each window, so computing the identity
leaves no page-cache footprint.

The quantization name strings are `f32`, `f16`, `bf16`, `q8_0`, `q2_k`, `q3_k`,
`q4_k`, `q5_k`, `q6_k`, `iq2_xs`, `iq3_xxs`, `iq4_nl`, `iq3_s`, `iq4_xs`, and, for
model bundles only, `cptc_trellis`. A checkpoint that stores a tensor in a format
the engine cannot compute in (for example GGUF `Q4_0`) makes identity computation
fail and the server refuse to start; a placeholder value is never folded.

`model.weights` is a **sampled digest, not an integrity check**: it reads a few
kilobytes per tensor, so a weight byte outside the sampled windows can change
without changing the identity. Two servers built from the same completed weight
files always match; servers from files with different directories, quantization or
sampled bytes produce different values. A router must not treat equality as proof
the weights are uncorrupted — only as evidence they come from the same build.

`model.order_id` is the canonical arithmetic-order identifier of the backend that
holds **every** matrix after the model loads, reused verbatim from the engine's own
reference-order registry (for the reference engine the identifiers look like
`ggml-cpu-neon@028082ef8`, `cuda-mmvq-fourwarp-fastmath@028082ef8`, or
`ieee-lane32@v1`). The server derives the field from where the loader actually
placed the compute, not from configuration flags: it is `null` when the compute
spans backends without one declared order — a GPU offload that left matrices on the
host CPU, a CPU/FPGA row split, or a MoE model whose routed experts always compute
on the CPU beside CUDA projections — and also when the server computes on a CPU
path its reference-order registry has no variant for (x86 AVX2; the registry only
names the NEON order). A server that does not track the concept (the llama-server
adapter) reports `null` as well.

A router matching servers uses this ladder, cheapest first:

1. **Cache scoring and stream continuation prefer the same weights and the same
   order.** Equal on both fields means bit-identical continuation.
2. **The next choice is the same weights with another order.** The text continues
   coherently but the bits change at the handover; the router counts the event under
   a metric label and logs it as a bit change.
3. **A different weights file is used only if configuration allows it.**

## Rate semantics

All rates are measured on finished requests. Each stored figure is an average
over that figure's samples — the decode figures with an EWMA (factor 1/4
toward each new sample), the prefill figure weighted by prompt tokens — and
every stored average is clamped to at least 0.1 and at most 100 000 tokens
per second, so a single outlier sample cannot swing routing and later
normal samples can pull the average back.

- `prefill_tok_s`: uncached prompt tokens divided by the request's prefill wall
  time. Wall time includes contention from other conversations, so the figure is
  the prefill throughput a request actually sees at typical load, not the
  hardware peak. Samples are averaged weighted by prompt tokens: a large
  prefill says more about the server than a small one.
- `decode_tok_s[i]`: a request's decode window starts just before its first
  token is sampled, so it covers the tokens after the first; its per-stream
  rate is those tokens divided by the window's wall time (contention
  included), and a generation that produced at most one token has no window
  and records nothing. For a request that decoded with `n` conversations in
  the decode phase on average, that rate multiplied by `n` is accumulated in
  bucket `n-1`. `n` has one definition: the number of conversations in the
  decode phase in the same scheduling round, averaged over the request's
  decode rounds; a request that decoded only in its final round uses that
  round's count, at least one. The value is the fleet answer to "if this
  server runs `n` streams, how many tokens per second come out in total"; a
  router divides by `n` for the per-stream rate.

## Lifecycle

`draining` is true once the server's job queue is lost: the slot worker
stopped (every job sender was dropped, or the worker thread is gone). A
server in that state still serves its running requests but accepts no new
work — a completion request returns `503 Service Unavailable` — and the
signals endpoint keeps reporting until the process exits.
