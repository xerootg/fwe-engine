# Scheduler signals contract

Version 5 — `schema_version: 5`. Version 5 added the server `instance` and the
per-slot admission `epoch`, and made a `cached_tokens` credit valid only for a
request pinned to the slot it names (`§Slot pinning`). Version 4 added
`add_generation_prompt` to the seed record (`§Seed record`), which changes every
chain hash.

`fwe serve` exposes one GET endpoint that reports the scheduling signals an external
router needs to place requests across a fleet of inference servers: per-slot KV-cache
prefix identity, per-slot state, queue depth, measured throughput rates, the server's
weight-set identity, and the arithmetic order it computes in — together they say which
servers can continue each other's text bit-for-bit.

The contract is engine-neutral. Nothing in it is shaped around a particular server's
internals: a router consumes `schema_version` and the fields below, and each server
implementation reports what it can measure and `null` for what it cannot. A server
must never invent a value.

**Governing rule.** A router that follows this document never credits a request with
more cached tokens than the server then reuses. Every rule below that makes the server
report less than it holds (no chain, a zero count, a lower bound) exists to keep that
promise; an under-count costs a routing opportunity, an over-count would cost a full
recompute the router did not plan for.

## Endpoint

`GET /fwe/v1/signals`

Authentication is identical to `/slots`: when the server runs with an API key, the
request must carry it (`Authorization: Bearer …` or `X-Api-Key`); without a key the
endpoint is open. The response is `application/json`.

## Response

```json
{
  "schema_version": 5,
  "model": {
    "id": "qwen3.8-27b",
    "weights": "9f34c8d21b7e0a559f34c8d21b7e0a55",
    "order_id": "ggml-cpu-neon@028082ef8"
  },
  "draining": false,
  "instance": "9c41e07a5b3d2f18",
  "queue_depth": 2,
  "slots": [
    {
      "id": 0,
      "epoch": 17,
      "state": "decode",
      "n_ctx": 32768,
      "cached_tokens": 0,
      "reuse": "full_resident_prefix",
      "prefix": null
    },
    {
      "id": 1,
      "epoch": 12,
      "state": "idle",
      "n_ctx": 32768,
      "cached_tokens": 760,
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
| `model.order_id` | string or null | The arithmetic-order identifier of the one backend that holds all compute and state after load, or `null` otherwise. See the same section. |
| `draining` | boolean | True from the moment a graceful shutdown begins (`§Lifecycle`): an explicit shutdown request, the first `SIGINT`/`SIGTERM` delivered after serving begins, or the slot worker gone. The server accepts no new work. |
| `instance` | string | 16 lower-case hex characters drawn when the server process starts. A different value means a different process: nothing a router learned from an earlier instance applies. |
| `queue_depth` | integer | Requests the HTTP layer has accepted that the worker has not yet admitted. A request counts from the moment its job exists, before it is sent to the worker, and stops counting when the worker admits it (or evaluates its pin) or the send is refused. An unpinned request that the worker defers — while every fitting conversation is busy, or while the remaining free slots are reserved for a higher client class — is held by the worker and keeps counting until it is admitted. |
| `slots[].id` | integer | Conversation index, stable while the server runs. |
| `slots[].epoch` | integer | The server-wide admission number of the request this slot last admitted (or a fresh server-wide admission number assigned when an active conversation moves into this slot upon outgrowing a smaller slot; see [Outgrow moves](#outgrow-moves)), 0 if none has entered since the server started. It never changes while the slot remains idle, so an idle slot's resident cache is fixed for as long as its epoch is. |
| `slots[].state` | string | One value per slot: `idle` (no request), `prefill` (reading a prompt), `decode` (generating, including its final steps). |
| `slots[].n_ctx` | integer | The slot's context window in tokens. |
| `slots[].cached_tokens` | integer | The prompt tokens a request reuses from this slot when the slot's whole chain is a prefix of the request's chain and the rendered prompt extends past the resident sequence by at least one token (`§Matching`). It is 0 whenever `prefix` is null. |
| `slots[].reuse` | string | What the slot's `prefix` claims for router credit. `full_resident_prefix`: a router may credit `cached_tokens` only when the slot's whole chain is a prefix of the request's chain and the rendered prompt extends past the resident sequence by at least one token (a prompt whose entire token sequence equals the resident sequence reuses at most an earlier sequence checkpoint or zero so at least one prompt token is evaluated; checkpointed partial-prefix reuse under `--ctx-checkpoints` is a server-local bonus that a router under this version does not credit). `longest_common_prefix`: reserved for a later version, not emitted by this one. |
| `slots[].prefix` | object or null | The message-boundary identity of the slot's verified resident cache, or null (`§When a slot has no chain`). |
| `slots[].prefix.hashes` | array of strings | One 16-lower-case-hex-character chain hash per [chain element](#chain-elements). |
| `slots[].prefix.tokens` | array of integers | `tokens[e]` is a lower bound on the prompt tokens through element `e` (`§Token counts`). |
| `rates.prefill_tok_s` | number or null | Measured prompt-processing throughput in tokens per second, `null` until the first request finished. |
| `rates.decode_tok_s` | array of number or null | Element `i` is the aggregate decode throughput in tokens per second observed with `i+1` requests decoding concurrently; `null` until a request finished at that concurrency. The array is as long as measurements exist, at most the conversation count. |

A router that does not understand `schema_version` above the highest version it knows
must treat the server as signal-less and fall back to its own estimates, not guess at
field meanings.

## Prefix chain

The router computes, for every incoming chat request, the same chain the server
computes over that request's messages. The chain identifies which part of an incoming
prompt a slot's KV cache already holds, without a tokenizer on the router side.

### Chain elements

When a request starts with `system` or `developer` messages (`system` only on
`glm5-next`, which accepts `system`, `user`, `assistant`, and `tool` and rejects
`developer` and other roles with 400), the chat template merges those leading messages
into one rendered block, and they form **element 0**. Every later message is its own
element, in request order. A request with messages `[system, system, user, assistant,
user]` has four elements: the system group, then one element per remaining message. A
request that starts with a `user` message has no system group; its first element is
that message.

The chain covers every message of the request. A request whose thinking controls make
rendering depend on the request's tail (`preserve_thinking: false`) has no chain at
all: the server publishes none for it and a router credits none.

### Seed record

The chain is seeded with a hash over everything but the messages that changes how a
request renders. The seed record is this JSON object:

```json
{
  "add_generation_prompt": true,
  "enable_thinking": true,
  "preserve_thinking": true,
  "reasoning_effort": "xhigh",
  "template": "chatml",
  "tools": null
}
```

- `add_generation_prompt`: the request's `add_generation_prompt` as the chat template
  resolves it: `true` when the field is absent or `null`, so the assistant opener is
  appended after the last message. A request that renders without the opener carries a
  chain whose seed records the switch, but no server publishes a resident chain for it:
  no follow-up render can start with the request's own render.
- `template`: the chat template's canonical identifier (`chatml` or `glm5-next`).
- `tools`: the request's `tools` value when the request carried one, an empty array
  included; `null` when the request had no `tools` or sent `null`. On `chatml`, which
  serializes tool schemas with sorted object keys, `tools` enters as its parsed JSON
  value. On `glm5-next`, whose Jinja template iterates `tools` keys in insertion order,
  every JSON object inside `tools` is encoded as an array of `[key, value]` pairs in
  first-seen key order before canonicalization so reordered tool keys do not share a seed.
- `enable_thinking`, `preserve_thinking`, `reasoning_effort`: the thinking controls
  resolved as in `§Thinking controls`.

### Thinking controls

The reference engine reads the thinking controls from these request fields. Where two
fields carry a control, the first one present wins. A field whose value is `null` counts
as absent, and so does a `chat_template_kwargs` that is `null`.

On `chatml`:

| control | fields, in precedence order | default | seed value |
|---|---|---|---|
| `enable_thinking` | `chat_template_kwargs.enable_thinking`, then top-level `enable_thinking` | `true` | the resolved boolean |
| `preserve_thinking` | `chat_template_kwargs.preserve_thinking` only | `true` | the resolved boolean; when `false` the request has no chain at all |
| `reasoning_effort` | `chat_template_kwargs.reasoning_effort`, then top-level `reasoning_effort` | `"xhigh"` | with thinking on: `"xhigh"` for `"xhigh"` or `"high"` (they render identically), `"medium"`, or `"low"`; with thinking off: `null`, whatever the request sent, because no effort renders |

With thinking on, any other effort string on `chatml` makes the server reject the
request (400), and a router gives it no chain. With thinking off the effort is not read.

On `glm5-next`:

| control | fields, in precedence order | default | seed value |
|---|---|---|---|
| `enable_thinking` | not read by the `glm5-next` template (it always opens `<think>` when `add_generation_prompt` is true) | `true` | `true` |
| `preserve_thinking` | inverse of `clear_thinking` (`chat_template_kwargs.clear_thinking`, then top-level `clear_thinking`, default `false`) | `true` | `!clear_thinking`; when `clear_thinking` is `true` the request has no chain at all |
| `reasoning_effort` | `chat_template_kwargs.reasoning_effort`, then top-level `reasoning_effort` | `"max"` | `"low"` for `"low"`, `"high"` for `"high"`, and `"max"` for any other value or absent |

### Chain definition

`JCS(x)` is the canonical JSON form of `x` per RFC 8785: object keys sorted by UTF-16
code units, numbers in the ECMAScript `Number.prototype.toString` form, strings with
minimal escaping. `BLAKE3_64(x)` is the first 8 bytes of the BLAKE3 digest of `x`,
read as a little-endian 64-bit integer. A chain hash is emitted as that value in 16
lower-case hex characters.

```
h_-1 = BLAKE3_64( JCS(seed_record) )
h_e  = BLAKE3_64( h_{e-1} as 8 little-endian bytes || JCS(element_e) )
```

The system group (element 0) hashes the JCS form of the JSON **array** of its member
message objects, also when it has one member (`system` or `developer` on `chatml`;
`system` on `glm5-next`). Every other element hashes the JCS form of its single message
object. A message object is the whole object the client sent, as parsed: every key,
including keys this contract does not name and keys whose value is an explicit `null`.
An explicit `"content": null` and an absent `content` hash differently. Key order on the
message object does not matter; on `glm5-next`, an object-typed `arguments` value inside
`tool_calls` (as opposed to the standard OpenAI JSON string) is encoded as an array of
`[key, value]` pairs in first-seen key order before canonicalization because the
template renders those keys in insertion order.

When a JSON object repeats a key, the server's request parse rejects the request (400)
if the key is a field of its typed request:

- at the top level: `model`, `messages`, `tools`, `temperature`, `top_p`, `top_k`,
  `min_p`, `repeat_penalty`, `repeat_last_n`, `frequency_penalty`, `presence_penalty`,
  `logit_bias`, `max_tokens`, `max_completion_tokens`, `stream`, `stream_options`,
  `timings_per_token`, `stop`, `seed`, `reasoning_effort`, `enable_thinking`,
  `clear_thinking`, `chat_template_kwargs`, `add_generation_prompt`, `fwe_slot`,
  `grammar`, `json_schema`, `response_format`, `thinking_budget_tokens`,
  `reasoning_budget_tokens`, `reasoning_budget_message`, `tool_choice`,
  `parallel_tool_calls`;
- in `stream_options`: `include_usage`;
- in `fwe_slot`: `instance`, `id`, `epoch`;
- in `chat_template_kwargs`: `enable_thinking`, `preserve_thinking`, `clear_thinking`,
  `reasoning_effort`;
- in a message: `role`, `content`, `reasoning_content`, `tool_calls`;
- in a content part: `type`, `text`;
- in a tool call: `function`, `name`, `arguments`; in its `function`: `name`,
  `arguments`.

For any other key (for example a message's `tool_call_id`, or any key inside `tools` or
inside an `arguments` object) the last occurrence wins, and a router must parse the same
way.

The sampling, budget, and tool-selection controls (`temperature`, `top_p`, `top_k`,
`min_p`, `repeat_penalty`, `repeat_last_n`, `frequency_penalty`, `presence_penalty`,
`logit_bias`, `max_tokens`, `max_completion_tokens`, `stop`, `seed`, `grammar`,
`json_schema`, `response_format`, `thinking_budget_tokens`, `reasoning_budget_tokens`,
`reasoning_budget_message`, `tool_choice`, `parallel_tool_calls`) do not alter prompt
rendering or the seed record, so two requests that differ only in them share a chain;
they change only how the completion is sampled or stopped.

A hash mismatch across implementations only loses a cache hit (the router
under-counts reuse); it can never misroute.

### Numbers

RFC 8785 maps several JSON spellings of one number to one canonical form (`0` and
`0.0` both become `0`), but the chat template renders the spelling the client sent.
Two requests whose messages or tools differ only in such a spelling would share a
chain and render to different tokens. So:

- **Router:** a request has no chain, and earns no credit, when any number literal
  inside its `messages` or `tools` value is not written exactly in its canonical
  form (`0.0`, `1.50`, `1e2` and `-0` are not; `0`, `1.5`, `100` and `1e-7` are).
  Number literals elsewhere in the body (`temperature`, `max_tokens`) do not matter.
- **Server:** it reads the parsed values, not the request text. It publishes no chain
  for a request when any number in the hashed values renders differently from its
  canonical form, or when the canonical text would parse back to a different value
  (integers beyond 2^53). A literal the parser normalises (`0.10` parses to the value
  that renders `0.1`) still gets a chain; the router's text rule refuses it, which only
  under-counts.

### Fleet salt

`fwe serve --signals-salt-env VAR` reads a fleet salt from the environment. The
server trims leading and trailing whitespace from the variable's value and refuses
to start when nothing is left. The BLAKE3 key is `BLAKE3(trimmed salt)` (32 bytes),
and every digest above then runs as keyed BLAKE3. Servers configured with the same
salt compute identical chains; salted and unsalted hashes are never comparable, so a
router must not mix fleets.

The salt does not hide prompt metadata: `tokens[]` is plain text, so a signals
response still reveals prompt lengths to anyone who can read it. The salt prevents
cross-fleet chain comparison and dictionary precomputation of hashes, nothing more.

### Token counts

`tokens[e]` is a lower bound on the number of prompt tokens the server's own
tokenizer produces for the rendered prompt through the end of element `e`'s rendered
block (for the system group, the merged block's end; on `glm5-next`, right after
`<|observation|>` for consecutive `tool` messages whose `<tool_response>` bodies can
reorder by tool-call id). It may be smaller than the exact count where the tokenizer
would merge text across the boundary. The router never tokenizes, and never credits
`tokens[]`.

### Generated assistant turn

When a request finishes on a slot, the server derives whether a client that echoes
the answer back will hit the slot's cache, and publishes a chain only if it will:

1. It builds the assistant message it answered with, the object a non-streamed
   completion returns as `choices[0].message`: `role`, `content` (`null` when the
   turn produced only tool calls), `reasoning_content` when the turn produced
   reasoning text, and `tool_calls` when it called tools.
2. It renders the request's messages followed by that message, checks that the
   request's own messages render unchanged, and tokenizes the rendered turn.
3. It checks that the tokens the slot holds — the request's prompt followed by every
   generated token the engine fed back — are the prompt up to the request's last
   message followed by a prefix of those turn tokens.

Only when every check holds does the slot's chain gain one element for the turn,
hashed from that message object, with `cached_tokens` the tokens the slot holds and
the element's `tokens` entry a lower bound on the tokens through the end of the turn.
The hash is over the parsed value, so an echo that writes characters as escapes, adds
whitespace or reorders keys hashes the same. An echo whose parsed value differs hashes
differently and earns no credit: an extra or missing key, `""` where the server sent
`null`, a parts array where it sent a string, tool arguments as an object where it sent
a string. A client that reassembles a streamed answer earns credit only when the
object it builds equals the non-streamed message.

### When a slot has no chain

`prefix` is null, and `cached_tokens` 0, when:

- the slot serves a request (`state` is `prefill` or `decode`): its cache is
  changing, and the next routing decision cannot count on any part of it;
- the slot never served a chat request, or its last request was a raw completion
  or an Anthropic `/v1/messages` request (which reuses in-slot token prefixes
  without publishing an OpenAI prefix chain);
- the last request had no chain (`preserve_thinking: false`, or a number rule in
  `§Numbers`);
- the generated turn failed the derivation in `§Generated assistant turn` (for
  example a cancelled request, or generated text the template renders differently);
- the engine no longer holds a reusable cache for the slot (a failed request).

### Matching

The router computes the incoming request's chain, then for each slot checks whether
the slot's **whole** `hashes` sequence is a prefix of the request's. With
`reuse: "full_resident_prefix"`, a matching slot's `cached_tokens` is the prompt
token count the request reuses from the slot's resident cache whenever the rendered
prompt extends past the resident sequence by at least one token (a chat follow-up
always appends at least the new turn or generation prompt; an identical non-extending
prompt reuses at most an earlier sequence checkpoint so at least one prompt token is
evaluated); a slot whose chain does not fully prefix the request's chain counts as
holding nothing reusable for routing credit, even when some leading hashes agree or
an in-slot sequence checkpoint (`--ctx-checkpoints`) will salvage a prefix locally.
A partial chain match is never credited: the slot's resident cache continues past the
agreed elements into text the request does not contain, and the router has no token
boundaries for internal sequence checkpoints.

The router credits a request with the largest `cached_tokens` among matching slots,
and 0 when none matches. A router may credit a request with a slot's `cached_tokens`
only when it sends the request pinned (`§Slot pinning`) to that slot at the `epoch`
and `instance` of the body it matched against. The server then either admits the
request to that slot — reusing `cached_tokens` whenever at least one prompt token
remains to evaluate past the resident prefix — or refuses it with 409, and it reuses
nothing. A request sent unpinned earns no credit. It applies only to
requests the server accepts: a request the server rejects (a repeated typed field, an
unknown effort, a prompt longer than the context window, any other 400) reuses
nothing, and a router that sends it anyway has spent the credit on an error.

A router should pin requests without credit too, to an idle slot it has not already
pinned, preferring a slot with no chain, then fewer cached tokens, then a lower
epoch, so they do not take slots its credited requests are aimed at.

## Slot pinning

A request may name the slot it must run in and the state it must still find there.
The field is a top-level `fwe_slot` object on `POST /v1/chat/completions`,
`POST /v1/completions`, and `POST /v1/messages`:

```json
"fwe_slot": {"instance": "9c41e07a5b3d2f18", "id": 1, "epoch": 17}
```

- `instance`: string, exactly 16 lower-case hex characters. It must equal the
  server's `instance` from the signals body.
- `id`: non-negative integer, the slot id (`slots[].id`). It must be below the
  server's slot count.
- `epoch`: non-negative integer, the slot's `epoch` from the signals body.

`"fwe_slot": null` and an absent field both mean "not pinned". Unknown keys inside
the object are refused, and a repeated `fwe_slot` key — at the top level or inside
the object — is refused: the field carries correctness, so a typo must fail loudly.

The server admits a pinned request only when the named slot is free and its
admission `epoch` equals the pinned `epoch`. Otherwise it refuses the request with
**409 Conflict** and admits nothing; it never waits for the slot and never falls
back to another slot. The refusals, in the order the server checks them:

- the `id` is not a slot of this server: **400**, an `invalid_request_error`;
- the `instance` is not this server's: **409**, `code: "slot_instance"`, checked
  before the request is tokenized;
- the slot's `epoch` moved on since the pinned one (anything was admitted there
  since the body the router matched against): **409**, `code: "slot_epoch"`,
  checked at admission;
- the slot is busy at the pinned `epoch`: **409**, `code: "slot_busy"`, checked at
  admission. Only a router that pinned a slot its body showed busy sees this, which
  a router following this document never does;
- the prompt fits the server's largest context window (`< max(slots[].n_ctx)`) but is
  at least as long as the pinned slot's `n_ctx`: **409**, `code: "slot_ctx"`, checked
  at admission.

A refused request reuses nothing and produces no stream. The refusal is the whole
answer: a 409 body with `type: "slot_conflict"` and a `code`. The `slot_epoch`,
`slot_busy`, and `slot_ctx` bodies also carry the `slot` object — the slot's `id`,
`epoch`, and busy state as the server sees them (plus `n_ctx` on `slot_ctx`); a
`slot_instance` body carries no `slot` object, since no slot is named.

A valid pinned request is never held by `--slot-reserve` (`FWE_SLOT_RESERVE`) and
does not consult `keeps_for_top`: when its named slot is idle at the pinned `epoch`
and fits the prompt, it runs there at once, and otherwise it is refused with 409. A
router that exposes the server to untrusted callers should reject client-supplied
`fwe_slot` fields (for example with `400`, `code: "fwe_slot_reserved"`) and generate
pins itself so callers cannot steer pins directly.

### Unpinned placement, reservation, and outgrow moves

An unpinned request needs `n_ctx_need = max(prompt_len + limit, prompt_len + 1)`
tokens of context, where `limit` is the request's explicit token cap (`max_tokens` /
`max_completion_tokens`) when positive, or `--ctx-per-slot-headroom` (default `4096`)
when omitted. A slot fits `n_ctx_need` when `slot.n_ctx >= n_ctx_need` or when
`slot.n_ctx` equals the server's largest slot context.

When `--slot-reserve R` (`FWE_SLOT_RESERVE`) and `--client-classes`
(`FWE_CLIENT_CLASSES`) are configured, the last `R` free slots are reserved for the
top client class:

- If `R >= parallel`, no unreserved slot exists for a client below the top class,
  and an unpinned request from that class is refused immediately with **503 Service
  Unavailable** (`type: "unavailable_error"` on OpenAI routes,
  `type: "overloaded_error"` on `/v1/messages`) without entering the wait queue.
- Otherwise, while `free_slots <= R`, unpinned requests below the top class wait in
  the worker's deferred queue ordered by `(ClassPriority descending, arrival FIFO)`.

Independently of class reservation, `GET /slots?fail_on_no_slot=<non-empty>` answers
**503 Service Unavailable** (`type: "unavailable_error"`) whenever zero slots are
idle (`idle_slots == 0`).

When an unpinned request is eligible to take a slot:

1. Among idle slots that fit `n_ctx_need`, a slot matches the request when its
   entire resident sequence is a prefix of the prompt (`full_resident_prefix`)
   or when one of its sequence checkpoints (`--ctx-checkpoints`, captured at the
   conversation's prefill chunk boundaries) is a strict prefix of the prompt —
   strict in the same sense for both: at least one prompt token must remain to
   evaluate, so a prefix covering the whole prompt never matches. The slot with
   the longest reusable prefix wins — breaking equal-length ties in favor of a
   whole-resident match over a checkpoint match (restoring a checkpoint rolls the
   resident cache back, so a live whole prefix of the same length is preferred),
   then by avoiding slots holding a top-class resident conversation
   (`keeps_for_top`), then smallest fitting `n_ctx`, then lowest slot `id`.
   Undersized idle slots are left untouched so their published `epoch` and
   resident cache stay fixed.
2. When no fitting idle slot matches, the server picks among fitting
   idle slots in order: slots not kept for the top client class first, smallest
   fitting `n_ctx` first, empty slots before occupied ones, and least recently
   admitted (`t_last_used`) first. If every fitting slot is busy while smaller
   non-fitting slots are idle, the large request stays in the deferred queue and
   later smaller requests that fit the idle slots bypass it without head-of-line
   blocking.

#### Outgrow moves

Under `--ctx-per-slot`, an actively generating conversation can start in a smaller
slot (for example when `max_tokens` was omitted and actual output exceeds
`--ctx-per-slot-headroom`) and reach that slot's boundary
(`resident_tokens + 1 >= slot.n_ctx`). Before admitting waiting or pinned work, the
worker checks whether a larger idle slot is available (respecting `--slot-reserve`
and preferring non-top-class, smallest larger `n_ctx`, least recently admitted):

- When a larger unreserved slot `dst` is free, the engine swaps the active sequence
  into `dst` in O(1), assigns `dst` a fresh server-wide admission `epoch` in
  `decode` state, and resets the vacated smaller slot `src` to `idle` empty
  (`cached_tokens: 0`, `prefix: null`) at `src`'s existing `epoch`. Because `src`
  was busy (`decode`) prior to vacating and `dst`'s `epoch` increments upon
  receiving the migrated conversation, no idle slot's resident cache ever changes
  without an `epoch` change.
- When no larger unreserved slot is free, the conversation stays in its slot and
  terminates cleanly at `slot.n_ctx` with `finish_reason: "length"` (`stop_reason:
  "max_tokens"` on `/v1/messages`).

`fwe_slot` is not part of the chain: the chain covers only `messages` plus the seed
record (`§Chain definition`), so pinning a request never changes what it reuses or
hashes.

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
- the tensor's sampled content windows, each as the window's relative offset and
  byte count as 8 little-endian bytes followed by the raw bytes read there.

The sampled windows are, in this order: the first 4 KiB of the tensor, four 4 KiB
windows starting at `⌊byte_len·k/5⌋` for `k` = 1, 2, 3, 4, then the last 4 KiB.
Windows are clamped to the tensor and may overlap or coincide on small tensors; a
zero-length tensor has no windows.

While sampling, the server advises the kernel that the weight files are read at
random (`POSIX_FADV_RANDOM`), so reads do not pull readahead into the page cache.
After reading a tensor's windows it advises `POSIX_FADV_DONTNEED` over each of them,
widened to whole pages, and after the last tensor it restores normal readahead. The kernel then drops the pages the sampling
read, except pages that are mapped or locked elsewhere, for example by a loader that
maps the same file.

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

`model.order_id` is the arithmetic-order identifier, reused verbatim from the
engine's reference-order registry (identifiers look like `ggml-cpu-neon@028082ef8`
or `cuda-mmvq-fourwarp-fastmath@028082ef8`), of the one backend that holds all of
the model's compute and state after load. It is `null` whenever any compute or state
is on a different backend than the matrices, or the matrices themselves span
backends: a GPU offload that left matrices on the host CPU, a CPU/FPGA expert split,
a MoE model whose routed experts compute on the CPU beside GPU projections, or a
model whose matrices are on the GPU while its token embedding, recurrent state or KV
cache is on the host. The current loaders keep the token embedding on the host CPU,
so every server that uses a GPU reports `null`. It is also `null` when the server
computes on a CPU path the registry has no variant for (x86 AVX2; the registry only
names the NEON order). The server derives the field from where the loader actually
placed the compute, not from configuration flags. A server that does not track the
concept (the llama-server adapter) reports `null` as well. `GET /props` exposes the
same `weights` and `order_id` values at top level so operator and canary preflight
checks can verify arithmetic-order identity before sending prompts.

A router matching servers uses this ladder, cheapest first:

1. **Cache scoring and stream continuation prefer the same weights and the same
   order.** Equal on both fields means bit-identical continuation.
2. **The next choice is the same weights with another order.** The text continues
   coherently but the bits change at the handover; the router counts the event under
   a metric label and logs it as a bit change.
3. **A different weights file is used only if configuration allows it.**

## Rate semantics

All rates are measured on finished requests. Each stored figure is an average
over that figure's samples, and every stored average is clamped to at least 0.1
and at most 100 000 tokens per second, so a single outlier sample cannot swing
routing and later normal samples can pull the average back.

- `prefill_tok_s`: uncached prompt tokens divided by the request's prefill wall
  time. Wall time includes contention from other conversations, so the figure is
  the prefill throughput a request actually sees at typical load, not the
  hardware peak. Samples are averaged weighted by prompt tokens, and the history
  a new sample is averaged against weighs at most 1 048 576 prompt tokens, so
  the figure follows a server whose speed changes.
- `decode_tok_s[i]`: a request's decode window starts just before its first
  token is sampled, so it covers the tokens after the first; its per-stream
  rate is those tokens divided by the window's wall time (contention
  included), and a generation that produced at most one token has no window
  and records nothing. For a request that decoded with `n` conversations in
  the decode phase on average, that rate multiplied by `n` is averaged into
  bucket `n-1` with an exponentially weighted moving average (factor 1/4
  toward each new sample). `n` has one definition: the number of
  conversations in the decode phase in the same scheduling round, averaged
  over the request's decode rounds; a request that decoded only in its final
  round uses that round's count, at least one. The value is the fleet answer
  to "if this server runs `n` streams, how many tokens per second come out in
  total"; a router divides by `n` for the per-stream rate.

These rates are the signals endpoint's own. The `timings` object of a completion
response keeps its own definitions and is not derived from them.

## Lifecycle

During startup (while the checkpoint and expert store are still loading), `fwe serve`
installs explicit `sigaction` handlers for `SIGINT` and `SIGTERM` that terminate the
process immediately with status `128 + signal`, so `Ctrl-C` or a container stop never
waits out a multi-minute load (including when `fwe serve` runs as PID 1 in a container,
where default signal dispositions are ignored).

Once the listener is bound and serving begins, a graceful shutdown starts when the
process receives its first `SIGINT` or `SIGTERM` (a second `SIGINT` or `SIGTERM` during
the drain force-exits immediately with status `128 + signal`, matching the reference
server; staged `.tmp` disk-cache files are cleaned up on the next startup), or when the
slot worker exits for any reason — every job sender was dropped, or the worker thread
panicked. `draining` becomes true at that moment, and a send to the worker that finds
it gone marks it too.

`fwe serve --shutdown-timeout-ms MS` (environment fallback `FWE_SHUTDOWN_TIMEOUT_MS`,
default `25000`, sized inside Kubernetes' default 30 s `terminationGracePeriodSeconds`;
under plain `docker stop`, whose default timeout is 10 s, raise `-t` / `--timeout` or
`stop_grace_period` above `--shutdown-timeout-ms` plus flush time or lower
`--shutdown-timeout-ms`) bounds the drain; `0` cancels already-admitted requests
immediately. While draining:

- `GET /health` (unauthenticated) answers `503 Service Unavailable` with
  `{"status":"draining"}` at once, and `HEAD /health` answers the same with no body;
- `GET /fwe/v1/signals` keeps reporting and shows `"draining": true` immediately;
- every request that has not been admitted — queued, deferred, or brand-new on
  `POST /v1/chat/completions`, `POST /v1/completions`, and `POST /v1/messages` — is
  refused with `503 Service Unavailable` (`unavailable_error` on the OpenAI routes,
  `overloaded_error` on `/v1/messages`, message "inference worker is shutting down");
- requests that were already admitted finish all of their tokens within the drain
  budget, the acceptor stops taking new connections, and open HTTP connections are
  given up to 250 ms after the worker exits to finish writing their responses;
- when the budget expires with requests still active, they are cancelled and retired —
  their unfinished conversation state is never persisted — and their clients receive
  `503 Service Unavailable` (before the response headers, or as an in-stream error
  event once streaming has begun);
- idle slot conversations and every RAM prompt-cache entry are parked and flushed to
  the disk tier (`§Prompt cache`) newest-conversation last, the disk-cache directory
  lock is released, and the process exits with code `0`.

## Prompt cache (`--cache-ram` and `--cache-disk`)

`fwe serve --cache-ram <MiB>` (short form `-cram`, environment fallback
`FWE_CACHE_RAM`, default `8192`) parks whole conversations in RAM when a slot must
serve different work: the conversation's serialized engine state and its sequence
checkpoints move out of the slot into a byte-bounded, oldest-first cache, and a later
request whose prompt continues a parked conversation (or matches one of its
checkpoints) restores that state instead of paying a cold prefill. `0` disables the
RAM tier and `-1` removes the byte bound.

`fwe serve --cache-disk <DIR>` (with `--cache-disk-mib`, `--cache-disk-min-free-pct`,
`--cache-disk-queue`, and `--cache-disk-stream-mib`, plus `FWE_PROMPT_CACHE_DISK*`
and `LLAMA_PROMPT_CACHE_DISK*` environment fallbacks) adds a persistent disk tier
behind the RAM cache:

- Entries evicted from a bounded RAM cache spill into one `pc-<16hex>.bin` file per
  conversation (`0600` files inside a `0700` directory, tightening permissions on
  pre-existing directories and `.lock` files once the lock is held) under an
  exclusively locked cache directory (`<dir>/.lock`); entries that exceed
  `--cache-ram` (or all entries when `--cache-ram 0`) park straight to disk,
  streaming states at or above `--cache-disk-stream-mib` (default `1024`) directly
  from the live slot without holding a full-state copy in RAM.
- Startup indexing removes unfinished `.tmp` files and any `pc-*.bin` whose header,
  sequence number (above `2^62`, reserving `2^62 - 1` runtime allocations below the
  `2^63 - 1` allocation ceiling), or model-compatibility key (architecture, weights
  digest, canonical `ReferenceOrder` or full configured and realized placement/SIMD
  fingerprint when untracked, KV precision, and MTP configuration) fails verification,
  then trims oldest-first to the byte cap. Writes enforce both `--cache-disk-mib` (default `0`, uncapped) and the filesystem free-space floor
  (`--cache-disk-min-free-pct`, default `20`), with a bounded background writer queue
  (`--cache-disk-queue`, default `8`, `0` = synchronous); negative or malformed
  environment values fail startup before model load. Entries written to disk persist
  across server restarts (conversations still resident in slots or in the RAM tier
  remain in-memory only — until a graceful shutdown, below).

On a graceful shutdown (`§Lifecycle`), every idle slot conversation is parked (its
turn-end checkpoint captured first) and then the whole RAM tier is flushed to the disk
tier, so conversations that lived only in slots or in RAM survive a restart. The flush
reserves a sequence number per RAM entry first and writes the newest conversation at
the highest reserved sequence, keeping the on-disk index oldest-conversation first;
under `--cache-disk-mib` and the free-space floor it evicts only entries older than
the one being written, so an already-flushed newer conversation is never evicted by an
older one (a flush that does not fit is dropped instead). A conversation already
covered by a newer flushed entry is not written again.

Both tiers are invisible to this document: `schema_version` stays `5` and every slot
keeps reporting `reuse: "full_resident_prefix"` about its own resident state only —
parked RAM and disk entries are never advertised. The invariants they add are
scheduler rules, not signal changes:

- **Idle slots never mutate while idle.** Outgoing state is parked only on a slot
  whose request was just admitted (its `epoch` already bumped) or on the destination
  of an outgrow move, right before that move overwrites it (the destination's `epoch`
  bumps on the move, as before).
- **Parking happens on admission** whenever the incoming prompt keeps less than half of
  the slot's resident tokens (`f_keep < 0.5`, including `0` on an unrelated prompt) or
  when a parked entry replaces the slot's state (unless that winning entry already
  starts with the slot's resident tokens, in which case saving the shorter prefix would
  be redundant). Taking a RAM winner or claiming and unlinking a disk winner before
  parking frees its budget first, so a one-entry cache can swap two conversations
  without evicting the one being saved or restored.
- **Both pinned and unpinned admissions consult both tiers**: the RAM tier scans
  oldest-first, then the disk tier competes against the RAM winner under the same
  rule (`entry_tokens <= slot.n_ctx`, `f_keep >= 0.25`, `f_keep >= best_f_keep`, and
  `reusable > best_reusable`, with an empty or unusable slot at `slot_f_keep = -1.0`).
  Restores work across slot boundaries and across server restarts (parked checkpoints
  rebind or deserialize onto the destination slot's cache identity before a divergent
  turn restores them).

A parked RAM or disk entry whose bytes fail validation on restore (corruption, digest
mismatch, geometry change) deletes any bad disk file, resets the slot, keeps trying
any remaining matching RAM or disk candidates, and otherwise completes via cold
prefill.

## Elastic KV (`--elastic-kv*`)

By default a slot commits its whole context window's KV storage at load. With
`--elastic-kv` the slot reserves the address space and commits physical pages only
as conversations need cells (every `FWE_ELASTIC_KV*` variable falls back to its
`LLAMA_ELASTIC_KV*` counterpart when unset):

- `--elastic-kv` (`FWE_ELASTIC_KV`, fallback `LLAMA_ELASTIC_KV`): reserve on demand
  instead of committing every slot's context at load. The advertised per-slot
  context window (`slots[].n_ctx`) is unchanged — it stays the virtual ceiling a
  request may plan against. Whenever a reservation fails — whether from
  `--elastic-kv-stream-max`, `--elastic-kv-refuse`'s host-memory check, or an
  operating-system page-commit failure — the request is refused with HTTP
  `503 Service Unavailable` (`unavailable_error` on the OpenAI routes,
  `overloaded_error` on `/v1/messages`), or an in-stream error event for that
  request alone once streaming has begun while every sibling stream in the same
  decode batch finishes normally.
- `--elastic-kv-refuse` (`FWE_ELASTIC_KV_REFUSE`): consult the host's `MemAvailable`
  before committing new KV pages instead of committing unconditionally.
- `--elastic-kv-floor-mib` (`FWE_ELASTIC_KV_FLOOR_MIB`, default `2048`): bytes kept
  free for the rest of the host under `--elastic-kv-refuse`.
- `--elastic-kv-stream-max` (`FWE_ELASTIC_KV_STREAM_MAX`, default `0` = uncapped):
  per-slot cell cap for one request's need (enforced whenever `--elastic-kv` is on).
- `--elastic-kv-floor-cells` (`FWE_ELASTIC_KV_FLOOR_CELLS`, default `0` = off):
  a per-slot guaranteed floor. Growth to or below the floor is never refused by the
  host-memory check, and an admission refusal past the floor leaves the slot's
  resident conversation, its pin `epoch`, its published `prefix` chain, and
  `cached_tokens` completely intact — a client retrying a shorter turn reuses the
  cached prefix. In floor mode a request's declared generation (`max_tokens`, or
  `--elastic-kv-gen-reserve` when omitted) is reserved up front. Without a floor
  (`floor-cells == 0`), an admission refusal yields the slot instead: the published
  state drops to `prefix == null` and `cached_tokens == 0`, and when the slot held
  a resident conversation its `epoch` advances.
- `--elastic-kv-gen-reserve` (`FWE_ELASTIC_KV_GEN_RESERVE`, default `8192`),
  `--elastic-kv-margin` (`FWE_ELASTIC_KV_MARGIN`, default `4096`),
  `--elastic-kv-shrink` (`FWE_ELASTIC_KV_SHRINK`, default `65536`): the up-front
  generation reserve in floor mode, the headroom added to every reservation target,
  and the hysteresis a retired conversation's overcommit must exceed before its
  released backing shrinks.

Configuring `--elastic-kv-refuse`, a non-zero `--elastic-kv-stream-max`, or a
non-zero `--elastic-kv-floor-cells` without `--elastic-kv` fails at startup, before
the model loads.
