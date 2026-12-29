# `fwe serve` canary harness and per-order gold gate

Parameterized exactness canary harness (`canary-fwe.sh`) and per-arithmetic-order digest verifier
(`gate.py`) for `fwe serve`. Zero hostnames, addresses, or deployment paths are hard-coded here;
deployment-specific gold `ConfigMap`s live in the GitOps repository and are keyed by
`(model_sha256, order_id)`.

| File | Role |
|---|---|
| `canary-fwe.sh` | Window and Kubernetes `Job` entrypoint: probes an existing `--url`, or launches a local `--fwe-bin` / containerized `--image` `fwe serve` instance under an optional `flock` and `/proc/meminfo` `MemAvailable` floor watchdog (using a `0600` `--env-file` so secrets survive `sudo -n docker` without entering `argv`), optionally restarts with `--second-pass-args` to verify bank-size invariance against the same golds, and writes `result.json`, `result.txt`, `lowmem.txt`, and `server.log`. |
| `gate.py` | Pure-stdlib Python 3 verifier and gold-capture tool: checks `/health`, enforces `401` on unauthenticated and invalid-key requests plus mandatory non-empty secondary client-class keys when configured, verifies `/props` and `/fwe/v1/signals` agree on `order_id` and `weights`, refuses any mismatched `order_id` before sending prompts (`digestsChecked = 0`, exit code `2`, recording the observed backend `orderId`), and runs solo, concurrent batch-invariance, and slot-churn exactness legs. |
| `prompt_suite.json` | Standard three-prompt template (short greedy raw completion, deterministic synthetic multi-kilotoken log depth prompt, and chat completion) used with `--capture-out` to record a gold table for a `(model_sha256, order_id)` pair. |
| `test_canary.py` | Self-contained unit, HTTP, process, and container-mock test suite exercising `gate.py`, `canary-fwe.sh`, and `.dockerignore` build-context rules. |

## Arithmetic-order rule

Every production gold table declares its backend family's canonical `order_id` (for example
`cuda-mmvq-fourwarp-fastmath@028082ef8`, `ggml-cpu-neon@028082ef8`, or `ieee-lane32@v1`).

1. Before sending any completion request, `gate.py` reads `GET /props` and
   `GET /fwe/v1/signals` and requires both endpoints to report the same `order_id` and `weights`
   with `draining: false`.
2. If the backend's `order_id` differs from the gold table's `order_id` (or from
   `--expect-order-id`, or between a gold `ConfigMap`'s `order_id` key and `golds.json`),
   `gate.py` **refuses immediately** with `result: "Fail"`, `reason: "OrderMismatch"`,
   `digestsChecked: 0`, and exit code `2` — never comparing digests across distinct arithmetic
   orders.
3. A `null` `order_id` (split compute across backends, or untracked x86 CPU paths) is rejected by
   default. Passing `--allow-untracked-order` permits `order_id: null` strictly for local dry runs
   when both the backend and the dry-run gold file carry `null`.
4. Capture runs (`--capture-out`) emit `"result": "Captured"` rather than `"Pass"`, so an operator
   deserializing `ServingCanaryStatus` (`Pass` | `Fail`) never accepts a capture run as a passing
   canary check.

## Gold `ConfigMap` and JSON format

`--golds` accepts either a standalone JSON file or a directory mounted from a Kubernetes
`v1/ConfigMap`:

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: example-model-cuda-golds
data:
  order_id: cuda-mmvq-fourwarp-fastmath@028082ef8
  model_sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
  weights: "9f34c8d21b7e0a559f34c8d21b7e0a55"
  golds.json: |
    {
      "schema_version": 1,
      "order_id": "cuda-mmvq-fourwarp-fastmath@028082ef8",
      "model_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
      "weights": "9f34c8d21b7e0a559f34c8d21b7e0a55",
      "prompts": [
        {
          "id": "quicksort-raw",
          "endpoint": "/v1/completions",
          "prompt": "Write a Python quicksort function and explain it.",
          "max_tokens": 64,
          "seed": 1,
          "expected_tokens": 64,
          "sha256": "<64-hex-sha256>",
          "md5_10": "<10-hex-md5>"
        }
      ]
    }
```

Canonical hashed bytes (`sha256` and `md5_10`, UTF-8):
- `/v1/completions`: `choices[0].text`
- `/v1/chat/completions`: optional `<think>{reasoning_content}</think>`, followed by
  `choices[0].message.content`, followed by compact `{"name":...,"arguments":...}` entries for any
  `choices[0].message.tool_calls`
- `/v1/messages`: concatenated `thinking` (`<think>...</think>`), `text`, and compact
  `{"name":...,"input":...}` `tool_use` blocks in response order

## Usage

Record golds during a calibration window:

```sh
FWE_API_KEY="<secret>" tools/canary/canary-fwe.sh \
  --url http://127.0.0.1:8080 \
  --golds tools/canary/prompt_suite.json \
  --model-file /path/to/model-00001-of-00004.gguf \
  --capture-out /tmp/golds.json \
  --out /tmp/canary-capture
```

Gate a Kubernetes `Service` or container window (with optional second-pass bank-size invariance):

```sh
FWE_API_KEY="<secret>" tools/canary/canary-fwe.sh \
  --url http://example-backend.namespace.svc:8080 \
  --golds /golds \
  --expect-order-id cuda-mmvq-fourwarp-fastmath@028082ef8 \
  --out /tmp/canary-out
```

Run the self-contained test suite:

```sh
python3 -W error tools/canary/test_canary.py
```
