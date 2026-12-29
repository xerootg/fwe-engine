#!/usr/bin/env python3
"""Per-arithmetic-order canary digest gate and gold-table recorder for `fwe serve`.

Contract:
  - Gold tables are keyed by arithmetic `order_id` (and optional `model_sha256` / `weights`),
    never by hostname or box identity.
  - Before sending any inference prompt, `gate.py` verifies:
      1. `GET /health` answers `200 {"status": "ok"}` without credentials;
      2. When auth is required (default unless `--no-auth`), unauthenticated and invalid-key
         requests to `/props` and `/fwe/v1/signals` are rejected with HTTP `401`, and an
         optional secondary client-class key (`--secondary-api-key` / `--secondary-api-key-env`)
         is non-empty and accepted with HTTP `200`;
      3. `GET /props` and `GET /fwe/v1/signals` agree on `order_id` and `weights`, and the
         server is not `draining`;
      4. The backend's `order_id` equals the gold table's `order_id` (and `--expect-order-id`
         when supplied), with `null` rejected unless `--allow-untracked-order` is explicitly
         enabled for a dry run on split-compute or untracked x86 CPU hardware. Any order
         mismatch is refused immediately (exit code 2, `digestsChecked = 0`), never compared.
  - Once identity passes, `gate.py` runs three deterministic greedy legs (`temperature = 0`):
      1. `solo`: every prompt run sequentially (`concurrency = 1`);
      2. `concurrent`: prompts launched together behind a barrier (`--concurrency`, default 2)
         to enforce batch invariance;
      3. `churn`: distinct short prompts rotated across slots (`max(total_slots, 2)` turns) to
         evict/overwrite slot prefix state, followed by re-verifying the primary gold prompt
         and confirming `/fwe/v1/signals` remains non-draining.

Exit codes:
  0  Pass (`result = "Pass"` in check mode, or `"Captured"` in `--capture-out` mode)
  1  Prompt output digest or token-count mismatch (`reason = "DigestMismatch"`)
  2  Arithmetic `order_id`, `weights`, or `model_sha256` mismatch (`digestsChecked = 0`)
  3  Authentication enforcement check failed (`reason = "AuthCheckFailed"`)
  4  Invalid arguments/gold schema, `/health` failure, or HTTP/server/runtime error
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import secrets
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, NoReturn

EXIT_PASS = 0
EXIT_DIGEST_MISMATCH = 1
EXIT_IDENTITY_MISMATCH = 2
EXIT_AUTH_FAILED = 3
EXIT_RUNTIME_ERROR = 4

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
HEX10_RE = re.compile(r"^[0-9a-f]{10}$")

# Neutral 64-word computing vocabulary for deterministic multi-kilotoken depth prompts so
# gold ConfigMaps stay compact without embedding large raw texts.
SYNTHETIC_LOG_WORDS: tuple[str, ...] = (
    "algorithm",
    "array",
    "atomic",
    "balance",
    "bandwidth",
    "barrier",
    "binary",
    "block",
    "buffer",
    "cache",
    "channel",
    "checksum",
    "circuit",
    "clock",
    "column",
    "compile",
    "compute",
    "context",
    "counter",
    "cursor",
    "cycle",
    "decimal",
    "decode",
    "digest",
    "dispatch",
    "encode",
    "entropy",
    "epoch",
    "filter",
    "frame",
    "graph",
    "header",
    "index",
    "integer",
    "kernel",
    "latency",
    "layer",
    "linear",
    "lookup",
    "matrix",
    "memory",
    "metric",
    "module",
    "network",
    "offset",
    "packet",
    "parallel",
    "parser",
    "pointer",
    "prefix",
    "queue",
    "record",
    "register",
    "router",
    "sample",
    "scalar",
    "schema",
    "segment",
    "sequence",
    "signal",
    "stream",
    "tensor",
    "thread",
    "vector",
)

SUPPORTED_ENDPOINTS = frozenset(
    ("/v1/completions", "/v1/chat/completions", "/v1/messages")
)


class GateError(Exception):
    """Structured canary failure carrying its terminal reason and process exit code."""

    def __init__(self, reason: str, message: str, exit_code: int) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message
        self.exit_code = exit_code


class GateArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that raises `GateError` (exit 4) instead of exiting with code 2."""

    def error(self, message: str) -> NoReturn:
        raise GateError("InvalidArguments", message, EXIT_RUNTIME_ERROR)


def utc_rfc3339_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_valid_order_id(value: Any) -> bool:
    return (
        isinstance(value, str)
        and 1 <= len(value) <= 128
        and all(0x21 <= ord(ch) <= 0x7E for ch in value)
    )


def normalize_hex(value: Any, pattern: re.Pattern[str], field: str) -> str:
    if not isinstance(value, str):
        raise GateError(
            "InvalidGoldTable",
            f"`{field}` must be a hex string",
            EXIT_RUNTIME_ERROR,
        )
    lowered = value.strip().lower()
    if not pattern.match(lowered):
        raise GateError(
            "InvalidGoldTable",
            f"`{field}` `{value}` does not match expected lowercase hex width",
            EXIT_RUNTIME_ERROR,
        )
    return lowered


def read_utf8_text(path: Path, label: str) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise GateError(
            "InvalidGoldTable",
            f"failed to read {label} `{path}`: {exc}",
            EXIT_RUNTIME_ERROR,
        ) from exc


def load_strict_json(text: str, source: str) -> Any:
    def no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, val in pairs:
            if key in obj:
                raise GateError(
                    "InvalidGoldTable",
                    f"{source}: duplicate JSON key `{key}`",
                    EXIT_RUNTIME_ERROR,
                )
            obj[key] = val
        return obj

    try:
        return json.loads(text, object_pairs_hook=no_duplicate_keys)
    except GateError:
        raise
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise GateError(
            "InvalidGoldTable",
            f"{source}: malformed JSON: {exc}",
            EXIT_RUNTIME_ERROR,
        ) from exc


def build_synthetic_log_text(target_tokens: int, seed: int) -> str:
    rnd = random.Random(seed)
    n_words = max(1, int(target_tokens / 1.29))
    return "Summarize this record:\n" + " ".join(
        rnd.choice(SYNTHETIC_LOG_WORDS) for _ in range(n_words)
    )


def parse_prompt_spec(raw: Any, idx: int, require_digests: bool) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise GateError(
            "InvalidGoldTable",
            f"`prompts[{idx}]` must be a JSON object",
            EXIT_RUNTIME_ERROR,
        )
    prompt_id = raw.get("id")
    if not isinstance(prompt_id, str) or not prompt_id.strip():
        raise GateError(
            "InvalidGoldTable",
            f"`prompts[{idx}].id` must be a non-empty string",
            EXIT_RUNTIME_ERROR,
        )
    endpoint = raw.get("endpoint", "/v1/completions")
    if endpoint not in SUPPORTED_ENDPOINTS:
        raise GateError(
            "InvalidGoldTable",
            f"prompt `{prompt_id}`: unsupported `endpoint` `{endpoint}`",
            EXIT_RUNTIME_ERROR,
        )

    max_tokens = raw.get("max_tokens")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise GateError(
            "InvalidGoldTable",
            f"prompt `{prompt_id}`: `max_tokens` must be an integer >= 1",
            EXIT_RUNTIME_ERROR,
        )
    seed = raw.get("seed", 1)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise GateError(
            "InvalidGoldTable",
            f"prompt `{prompt_id}`: `seed` must be a non-negative integer",
            EXIT_RUNTIME_ERROR,
        )

    sources = [k for k in ("prompt", "messages", "synthetic_log") if k in raw]
    if len(sources) != 1:
        raise GateError(
            "InvalidGoldTable",
            f"prompt `{prompt_id}` must specify exactly one of `prompt`, `messages`, or `synthetic_log`",
            EXIT_RUNTIME_ERROR,
        )

    prompt_text: str | None = None
    messages: list[dict[str, Any]] | None = None
    if "prompt" in raw:
        if endpoint != "/v1/completions":
            raise GateError(
                "InvalidGoldTable",
                f"prompt `{prompt_id}`: `prompt` is valid only with `/v1/completions`",
                EXIT_RUNTIME_ERROR,
            )
        if not isinstance(raw["prompt"], str) or not raw["prompt"]:
            raise GateError(
                "InvalidGoldTable",
                f"prompt `{prompt_id}`: `prompt` must be a non-empty string",
                EXIT_RUNTIME_ERROR,
            )
        prompt_text = raw["prompt"]
    elif "messages" in raw:
        if endpoint == "/v1/completions":
            raise GateError(
                "InvalidGoldTable",
                f"prompt `{prompt_id}`: `messages` requires `/v1/chat/completions` or `/v1/messages`",
                EXIT_RUNTIME_ERROR,
            )
        if not isinstance(raw["messages"], list) or not raw["messages"]:
            raise GateError(
                "InvalidGoldTable",
                f"prompt `{prompt_id}`: `messages` must be a non-empty array",
                EXIT_RUNTIME_ERROR,
            )
        messages = raw["messages"]
    else:
        syn = raw["synthetic_log"]
        if not isinstance(syn, dict):
            raise GateError(
                "InvalidGoldTable",
                f"prompt `{prompt_id}`: `synthetic_log` must be an object",
                EXIT_RUNTIME_ERROR,
            )
        target_tokens = syn.get("target_tokens")
        syn_seed = syn.get("seed", 7)
        if (
            isinstance(target_tokens, bool)
            or not isinstance(target_tokens, int)
            or target_tokens < 1
            or isinstance(syn_seed, bool)
            or not isinstance(syn_seed, int)
        ):
            raise GateError(
                "InvalidGoldTable",
                f"prompt `{prompt_id}`: `synthetic_log` requires integer `target_tokens >= 1` and `seed`",
                EXIT_RUNTIME_ERROR,
            )
        built = build_synthetic_log_text(target_tokens, syn_seed)
        if endpoint == "/v1/completions":
            prompt_text = built
        else:
            messages = [{"role": "user", "content": built}]

    system_prompt = raw.get("system")
    if system_prompt is not None and not isinstance(system_prompt, (str, list)):
        raise GateError(
            "InvalidGoldTable",
            f"prompt `{prompt_id}`: `system` must be a string or block array",
            EXIT_RUNTIME_ERROR,
        )

    enable_thinking = raw.get("enable_thinking")
    if enable_thinking is not None and not isinstance(enable_thinking, bool):
        raise GateError(
            "InvalidGoldTable",
            f"prompt `{prompt_id}`: `enable_thinking` must be a boolean",
            EXIT_RUNTIME_ERROR,
        )

    reasoning_budget = raw.get("reasoning_budget_tokens")
    if reasoning_budget is not None and (
        isinstance(reasoning_budget, bool)
        or not isinstance(reasoning_budget, int)
        or reasoning_budget < -1
    ):
        raise GateError(
            "InvalidGoldTable",
            f"prompt `{prompt_id}`: `reasoning_budget_tokens` must be an integer >= -1",
            EXIT_RUNTIME_ERROR,
        )

    stop = raw.get("stop")
    if stop is not None and (
        not isinstance(stop, list) or not all(isinstance(s, str) for s in stop)
    ):
        raise GateError(
            "InvalidGoldTable",
            f"prompt `{prompt_id}`: `stop` must be an array of strings",
            EXIT_RUNTIME_ERROR,
        )

    sha256: str | None = None
    if "sha256" in raw and raw["sha256"] is not None:
        sha256 = normalize_hex(raw["sha256"], HEX64_RE, f"prompts[{idx}].sha256")
    elif require_digests:
        raise GateError(
            "InvalidGoldTable",
            f"prompt `{prompt_id}` is missing required 64-hex `sha256`",
            EXIT_RUNTIME_ERROR,
        )

    md5_10: str | None = None
    if "md5_10" in raw and raw["md5_10"] is not None:
        md5_10 = normalize_hex(raw["md5_10"], HEX10_RE, f"prompts[{idx}].md5_10")

    expected_tokens = raw.get("expected_tokens")
    if expected_tokens is not None and (
        isinstance(expected_tokens, bool)
        or not isinstance(expected_tokens, int)
        or expected_tokens < 0
    ):
        raise GateError(
            "InvalidGoldTable",
            f"prompt `{prompt_id}`: `expected_tokens` must be a non-negative integer",
            EXIT_RUNTIME_ERROR,
        )

    return {
        "id": prompt_id,
        "endpoint": endpoint,
        "prompt": prompt_text,
        "messages": messages,
        "system": system_prompt,
        "max_tokens": max_tokens,
        "seed": seed,
        "enable_thinking": enable_thinking,
        "reasoning_budget_tokens": reasoning_budget,
        "stop": stop,
        "sha256": sha256,
        "md5_10": md5_10,
        "expected_tokens": expected_tokens,
        "raw_source": {
            k: raw[k] for k in ("prompt", "messages", "synthetic_log") if k in raw
        },
    }


def read_configmap_pair_key(
    directory: Path, primary_name: str, alias_name: str
) -> str | None:
    p_file = directory / primary_name
    a_file = directory / alias_name
    p_val = read_utf8_text(p_file, primary_name).strip() if p_file.is_file() else None
    a_val = read_utf8_text(a_file, alias_name).strip() if a_file.is_file() else None
    if p_val is not None and a_val is not None and p_val != a_val:
        if primary_name == "order_id":
            raise GateError(
                "OrderMismatch",
                f"gold ConfigMap `{directory}` carries conflicting `{primary_name}` (`{p_val}`) and `{alias_name}` (`{a_val}`)",
                EXIT_IDENTITY_MISMATCH,
            )
        raise GateError(
            "InvalidGoldTable",
            f"gold ConfigMap `{directory}` carries conflicting `{primary_name}` and `{alias_name}`",
            EXIT_RUNTIME_ERROR,
        )
    return p_val if p_val is not None else a_val


def load_gold_table(
    path: Path, *, require_digests: bool, allow_untracked_order: bool
) -> dict[str, Any]:
    """Loads a standalone `golds.json` file or an `fwe-operator` gold ConfigMap directory."""
    cm_order: str | None = None
    cm_sha256: str | None = None
    cm_weights: str | None = None

    if path.is_dir():
        json_path = path / "golds.json"
        if not json_path.is_file():
            raise GateError(
                "InvalidGoldTable",
                f"gold ConfigMap directory `{path}` must contain `golds.json`",
                EXIT_RUNTIME_ERROR,
            )
        cm_order = read_configmap_pair_key(path, "order_id", "orderId")
        cm_sha_raw = read_configmap_pair_key(path, "model_sha256", "modelSha256")
        if cm_order is None or cm_sha_raw is None:
            raise GateError(
                "InvalidGoldTable",
                f"gold ConfigMap directory `{path}` must contain `order_id` and `model_sha256`",
                EXIT_RUNTIME_ERROR,
            )
        if not is_valid_order_id(cm_order):
            raise GateError(
                "InvalidGoldTable",
                f"gold ConfigMap `order_id` `{cm_order}` is not a valid 1..=128 printable ASCII order id",
                EXIT_RUNTIME_ERROR,
            )
        cm_sha256 = normalize_hex(cm_sha_raw, HEX64_RE, "ConfigMap.model_sha256")
        if (path / "weights").is_file():
            cm_weights = normalize_hex(
                read_utf8_text(path / "weights", "weights"),
                HEX32_RE,
                "ConfigMap.weights",
            )
    elif path.is_file():
        json_path = path
    else:
        raise GateError(
            "InvalidGoldTable",
            f"gold path `{path}` does not exist",
            EXIT_RUNTIME_ERROR,
        )

    doc = load_strict_json(read_utf8_text(json_path, "gold table"), str(json_path))
    if not isinstance(doc, dict):
        raise GateError(
            "InvalidGoldTable",
            f"`{json_path}` top-level value must be a JSON object",
            EXIT_RUNTIME_ERROR,
        )
    schema_version = doc.get("schema_version", 1)
    if isinstance(schema_version, bool) or schema_version != 1:
        raise GateError(
            "InvalidGoldTable",
            f"`{json_path}` unsupported `schema_version` `{schema_version}` (expected 1)",
            EXIT_RUNTIME_ERROR,
        )

    order_id_present = ("order_id" in doc) or (cm_order is not None)
    if require_digests and not order_id_present:
        raise GateError(
            "InvalidGoldTable",
            f"`{json_path}` must declare `order_id`",
            EXIT_RUNTIME_ERROR,
        )

    raw_order = doc["order_id"] if "order_id" in doc else cm_order
    if raw_order is None:
        if cm_order is not None:
            raise GateError(
                "OrderMismatch",
                f"ConfigMap `order_id` `{cm_order}` disagrees with `golds.json` `order_id: null`",
                EXIT_IDENTITY_MISMATCH,
            )
        if require_digests and not allow_untracked_order:
            raise GateError(
                "OrderMismatch",
                "gold table has `order_id: null`, which is refused outside `--allow-untracked-order` dry runs",
                EXIT_IDENTITY_MISMATCH,
            )
        order_id: str | None = None
    else:
        if not is_valid_order_id(raw_order):
            raise GateError(
                "InvalidGoldTable",
                f"`order_id` `{raw_order}` must be 1..=128 printable non-whitespace ASCII characters",
                EXIT_RUNTIME_ERROR,
            )
        order_id = raw_order

    if cm_order is not None and order_id != cm_order:
        raise GateError(
            "OrderMismatch",
            f"ConfigMap `order_id` `{cm_order}` disagrees with `golds.json` `order_id` `{order_id}`",
            EXIT_IDENTITY_MISMATCH,
        )

    model_sha256: str | None = cm_sha256
    if "model_sha256" in doc and doc["model_sha256"] is not None:
        doc_sha = normalize_hex(doc["model_sha256"], HEX64_RE, "model_sha256")
        if cm_sha256 is not None and doc_sha != cm_sha256:
            raise GateError(
                "ModelSha256Mismatch",
                f"ConfigMap `model_sha256` `{cm_sha256}` disagrees with `golds.json` `model_sha256` `{doc_sha}`",
                EXIT_IDENTITY_MISMATCH,
            )
        model_sha256 = doc_sha

    weights: str | None = cm_weights
    if "weights" in doc and doc["weights"] is not None:
        doc_weights = normalize_hex(doc["weights"], HEX32_RE, "weights")
        if cm_weights is not None and doc_weights != cm_weights:
            raise GateError(
                "WeightsMismatch",
                f"ConfigMap `weights` `{cm_weights}` disagrees with `golds.json` `weights` `{doc_weights}`",
                EXIT_IDENTITY_MISMATCH,
            )
        weights = doc_weights

    raw_prompts = doc.get("prompts")
    if not isinstance(raw_prompts, list) or not raw_prompts:
        raise GateError(
            "InvalidGoldTable",
            f"`{json_path}` must contain a non-empty `prompts` array",
            EXIT_RUNTIME_ERROR,
        )

    prompts: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_prompts):
        parsed = parse_prompt_spec(item, idx, require_digests)
        if parsed["id"] in seen_ids:
            raise GateError(
                "InvalidGoldTable",
                f"duplicate prompt id `{parsed['id']}` in `{json_path}`",
                EXIT_RUNTIME_ERROR,
            )
        seen_ids.add(parsed["id"])
        prompts.append(parsed)

    return {
        "schema_version": 1,
        "order_id": order_id,
        "order_id_present": order_id_present,
        "model_sha256": model_sha256,
        "weights": weights,
        "prompts": prompts,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(4 * 1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
    except OSError as exc:
        raise GateError(
            "RuntimeError",
            f"failed to read `--model-file` `{path}`: {exc}",
            EXIT_RUNTIME_ERROR,
        ) from exc
    return h.hexdigest()


def http_json(
    method: str,
    url: str,
    *,
    api_key: str | None = None,
    body: dict[str, Any] | None = None,
    timeout: float = 600.0,
) -> tuple[int, Any]:
    headers = {"Accept": "application/json"}
    data: bytes | None = None
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key}"
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            status = resp.status
    except urllib.error.HTTPError as err:
        try:
            raw = err.read().decode("utf-8", errors="replace")
            status = err.code
        finally:
            err.close()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise GateError(
            "ServerError",
            f"{method} {url} failed: {exc}",
            EXIT_RUNTIME_ERROR,
        ) from exc

    try:
        parsed = json.loads(raw) if raw else None
    except (json.JSONDecodeError, ValueError, RecursionError):
        parsed = raw
    return status, parsed


def build_inference_body(spec: dict[str, Any]) -> dict[str, Any]:
    endpoint = spec["endpoint"]
    if endpoint == "/v1/completions":
        body: dict[str, Any] = {
            "prompt": spec["prompt"],
            "max_tokens": spec["max_tokens"],
            "temperature": 0.0,
            "seed": spec["seed"],
        }
        if spec["stop"] is not None:
            body["stop"] = spec["stop"]
        return body

    if endpoint == "/v1/chat/completions":
        body = {
            "messages": spec["messages"],
            "max_tokens": spec["max_tokens"],
            "temperature": 0.0,
            "seed": spec["seed"],
        }
        if spec["enable_thinking"] is not None:
            body["enable_thinking"] = spec["enable_thinking"]
        if spec["reasoning_budget_tokens"] is not None:
            body["reasoning_budget_tokens"] = spec["reasoning_budget_tokens"]
        if spec["stop"] is not None:
            body["stop"] = spec["stop"]
        return body

    # `/v1/messages` (Anthropic Messages API)
    extra_params: dict[str, Any] = {"seed": spec["seed"]}
    if spec["enable_thinking"] is not None:
        extra_params["enable_thinking"] = spec["enable_thinking"]
    if spec["reasoning_budget_tokens"] is not None:
        extra_params["reasoning_budget_tokens"] = spec["reasoning_budget_tokens"]
    body = {
        "messages": spec["messages"],
        "max_tokens": spec["max_tokens"],
        "temperature": 0.0,
        "extra_params": extra_params,
    }
    if spec["system"] is not None:
        body["system"] = spec["system"]
    if spec["stop"] is not None:
        body["stop_sequences"] = spec["stop"]
    return body


def as_nonneg_int(value: Any, field: str, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise GateError(
            "ServerError",
            f"server field `{field}` must be a non-negative integer, got {value!r}",
            EXIT_RUNTIME_ERROR,
        )
    return value


def as_finite_float(value: Any, field: str, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GateError(
            "ServerError",
            f"server field `{field}` must be numeric, got {value!r}",
            EXIT_RUNTIME_ERROR,
        )
    fval = float(value)
    if fval != fval or fval in (float("inf"), float("-inf")):
        raise GateError(
            "ServerError",
            f"server field `{field}` must be finite, got {value!r}",
            EXIT_RUNTIME_ERROR,
        )
    return fval


def extract_canonical_output(
    endpoint: str, status: int, resp: Any, prompt_id: str
) -> dict[str, Any]:
    if status != 200 or not isinstance(resp, dict):
        raise GateError(
            "ServerError",
            f"prompt `{prompt_id}` ({endpoint}) returned HTTP {status}: {resp}",
            EXIT_RUNTIME_ERROR,
        )

    timings = resp.get("timings") if isinstance(resp.get("timings"), dict) else {}
    prompt_tokens = as_nonneg_int(timings.get("prompt_n"), "timings.prompt_n", 0)
    prefill_tps = as_finite_float(
        timings.get("prompt_per_second"), "timings.prompt_per_second", 0.0
    )
    decode_tps = as_finite_float(
        timings.get("predicted_per_second"), "timings.predicted_per_second", 0.0
    )

    if endpoint == "/v1/completions":
        choices = resp.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise GateError(
                "ServerError",
                f"prompt `{prompt_id}`: malformed `/v1/completions` choices: {resp}",
                EXIT_RUNTIME_ERROR,
            )
        text = choices[0].get("text")
        if not isinstance(text, str):
            raise GateError(
                "ServerError",
                f"prompt `{prompt_id}`: missing string `choices[0].text`",
                EXIT_RUNTIME_ERROR,
            )
        usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
        pred_fallback = as_nonneg_int(timings.get("predicted_n"), "timings.predicted_n", 0)
        generated_tokens = as_nonneg_int(
            usage.get("completion_tokens"), "usage.completion_tokens", pred_fallback
        )
        prompt_tokens = as_nonneg_int(
            usage.get("prompt_tokens"), "usage.prompt_tokens", prompt_tokens
        )
        canonical = text
    elif endpoint == "/v1/chat/completions":
        choices = resp.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise GateError(
                "ServerError",
                f"prompt `{prompt_id}`: malformed `/v1/chat/completions` choices: {resp}",
                EXIT_RUNTIME_ERROR,
            )
        msg = choices[0].get("message")
        if not isinstance(msg, dict):
            raise GateError(
                "ServerError",
                f"prompt `{prompt_id}`: missing `choices[0].message`",
                EXIT_RUNTIME_ERROR,
            )
        reasoning = msg.get("reasoning_content") or ""
        content = msg.get("content") or ""
        if not isinstance(reasoning, str) or not isinstance(content, str):
            raise GateError(
                "ServerError",
                f"prompt `{prompt_id}`: non-string message content",
                EXIT_RUNTIME_ERROR,
            )
        parts: list[str] = []
        if reasoning:
            parts.append(f"<think>{reasoning}</think>")
        if content:
            parts.append(content)
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                parts.append(
                    json.dumps(
                        {"name": fn.get("name"), "arguments": fn.get("arguments")},
                        separators=(",", ":"),
                    )
                )
        canonical = "".join(parts)
        usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
        pred_fallback = as_nonneg_int(timings.get("predicted_n"), "timings.predicted_n", 0)
        generated_tokens = as_nonneg_int(
            usage.get("completion_tokens"), "usage.completion_tokens", pred_fallback
        )
        prompt_tokens = as_nonneg_int(
            usage.get("prompt_tokens"), "usage.prompt_tokens", prompt_tokens
        )
    else:
        blocks = resp.get("content")
        if not isinstance(blocks, list):
            raise GateError(
                "ServerError",
                f"prompt `{prompt_id}`: malformed `/v1/messages` content blocks: {resp}",
                EXIT_RUNTIME_ERROR,
            )
        parts = []
        for blk in blocks:
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype == "thinking":
                parts.append(f"<think>{blk.get('thinking', '')}</think>")
            elif btype == "text":
                parts.append(str(blk.get("text", "")))
            elif btype == "tool_use":
                parts.append(
                    json.dumps(
                        {"name": blk.get("name"), "input": blk.get("input")},
                        separators=(",", ":"),
                    )
                )
        canonical = "".join(parts)
        usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
        pred_fallback = as_nonneg_int(timings.get("predicted_n"), "timings.predicted_n", 0)
        generated_tokens = as_nonneg_int(
            usage.get("output_tokens"), "usage.output_tokens", pred_fallback
        )
        prompt_tokens = (
            as_nonneg_int(usage.get("cache_read_input_tokens"), "usage.cache_read_input_tokens", 0)
            + as_nonneg_int(
                usage.get("cache_creation_input_tokens"),
                "usage.cache_creation_input_tokens",
                0,
            )
            + as_nonneg_int(usage.get("input_tokens"), "usage.input_tokens", prompt_tokens)
        )

    encoded = canonical.encode("utf-8")
    return {
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "md5_10": hashlib.md5(encoded).hexdigest()[:10],
        "generated_tokens": generated_tokens,
        "prompt_tokens": prompt_tokens,
        "prefill_tok_s": round(prefill_tps, 2),
        "decode_tok_s": round(decode_tps, 2),
    }


def run_one_prompt(
    base_url: str,
    api_key: str | None,
    spec: dict[str, Any],
    *,
    leg: str,
    timeout: float,
) -> dict[str, Any]:
    body = build_inference_body(spec)
    t0 = time.monotonic()
    status, resp = http_json(
        "POST",
        base_url + spec["endpoint"],
        api_key=api_key,
        body=body,
        timeout=timeout,
    )
    wall_s = round(time.monotonic() - t0, 3)
    out = extract_canonical_output(spec["endpoint"], status, resp, spec["id"])

    matched = True
    mismatches: list[str] = []
    if spec["sha256"] is not None and out["sha256"] != spec["sha256"]:
        matched = False
        mismatches.append(
            f"{spec['id']} ({leg}): sha256 {out['sha256']} != expected {spec['sha256']}"
        )
    if spec["md5_10"] is not None and out["md5_10"] != spec["md5_10"]:
        matched = False
        mismatches.append(
            f"{spec['id']} ({leg}): md5_10 {out['md5_10']} != expected {spec['md5_10']}"
        )
    if (
        spec["expected_tokens"] is not None
        and out["generated_tokens"] != spec["expected_tokens"]
    ):
        matched = False
        mismatches.append(
            f"{spec['id']} ({leg}): generated_tokens {out['generated_tokens']} != expected {spec['expected_tokens']}"
        )

    return {
        "id": spec["id"],
        "leg": leg,
        "endpoint": spec["endpoint"],
        "prompt_tokens": out["prompt_tokens"],
        "generated_tokens": out["generated_tokens"],
        "prefill_tok_s": out["prefill_tok_s"],
        "decode_tok_s": out["decode_tok_s"],
        "wall_s": wall_s,
        "sha256": out["sha256"],
        "md5_10": out["md5_10"],
        "expected_sha256": spec["sha256"],
        "expected_tokens": spec["expected_tokens"],
        "matched": matched,
        "mismatches": mismatches,
    }


def resolve_api_key(args: argparse.Namespace) -> str | None:
    if args.no_auth:
        return None
    if args.api_key is not None:
        key = args.api_key
    elif args.api_key_env:
        key = os.environ.get(args.api_key_env, "")
    else:
        key = os.environ.get("FWE_API_KEY") or os.environ.get("LLAMA_API_KEY") or ""
    if not key:
        raise GateError(
            "AuthCheckFailed",
            "API key is required (pass `--api-key`, `--api-key-env`, set `FWE_API_KEY`/`LLAMA_API_KEY`, or pass `--no-auth`)",
            EXIT_AUTH_FAILED,
        )
    return key


def resolve_secondary_api_key(args: argparse.Namespace) -> str | None:
    if args.secondary_api_key is None and not args.secondary_api_key_env:
        return None
    if args.no_auth:
        raise GateError(
            "InvalidArguments",
            "cannot combine `--secondary-api-key` or `--secondary-api-key-env` with `--no-auth`",
            EXIT_RUNTIME_ERROR,
        )
    if args.secondary_api_key is not None:
        if not args.secondary_api_key:
            raise GateError(
                "AuthCheckFailed",
                "`--secondary-api-key` must not be empty",
                EXIT_AUTH_FAILED,
            )
        return args.secondary_api_key
    val = os.environ.get(args.secondary_api_key_env, "")
    if not val:
        raise GateError(
            "AuthCheckFailed",
            f"secondary API key environment variable `{args.secondary_api_key_env}` is unset or empty",
            EXIT_AUTH_FAILED,
        )
    return val


def verify_preflight(
    base_url: str,
    api_key: str | None,
    secondary_key: str | None,
    gold: dict[str, Any],
    observed: dict[str, Any],
    *,
    expect_order_id: str | None,
    expect_weights: str | None,
    model_file: Path | None,
    allow_untracked_order: bool,
    timeout: float,
) -> dict[str, Any]:
    # 1. `/health` must answer 200 `{"status": "ok"}` without authentication.
    h_status, h_body = http_json("GET", f"{base_url}/health", api_key=None, timeout=timeout)
    if h_status != 200 or not isinstance(h_body, dict) or h_body.get("status") != "ok":
        raise GateError(
            "HealthCheckFailed",
            f"GET /health expected 200 {{'status':'ok'}}, got HTTP {h_status}: {h_body}",
            EXIT_RUNTIME_ERROR,
        )

    # 2. Authentication and client-class key enforcement.
    if api_key is not None:
        bad_probe_key = f"fwe-canary-invalid-{secrets.token_hex(16)}"
        if bad_probe_key == api_key:
            bad_probe_key += "-x"
        for route in ("/props", "/fwe/v1/signals"):
            unauth_status, _ = http_json(
                "GET", f"{base_url}{route}", api_key=None, timeout=timeout
            )
            if unauth_status != 401:
                raise GateError(
                    "AuthCheckFailed",
                    f"unauthenticated GET {route} returned HTTP {unauth_status} (expected 401)",
                    EXIT_AUTH_FAILED,
                )
            bad_status, _ = http_json(
                "GET", f"{base_url}{route}", api_key=bad_probe_key, timeout=timeout
            )
            if bad_status != 401:
                raise GateError(
                    "AuthCheckFailed",
                    f"invalid-key GET {route} returned HTTP {bad_status} (expected 401)",
                    EXIT_AUTH_FAILED,
                )
        if secondary_key is not None:
            sec_status, sec_body = http_json(
                "GET", f"{base_url}/props", api_key=secondary_key, timeout=timeout
            )
            if sec_status != 200:
                raise GateError(
                    "AuthCheckFailed",
                    f"secondary client-class API key rejected on GET /props with HTTP {sec_status}: {sec_body}",
                    EXIT_AUTH_FAILED,
                )

    # 3. Authenticated `/props` and `/fwe/v1/signals`.
    p_status, props = http_json("GET", f"{base_url}/props", api_key=api_key, timeout=timeout)
    if p_status in (401, 403):
        raise GateError(
            "AuthCheckFailed",
            f"primary API key rejected on GET /props with HTTP {p_status}",
            EXIT_AUTH_FAILED,
        )
    if p_status != 200 or not isinstance(props, dict):
        raise GateError(
            "ServerError",
            f"GET /props returned HTTP {p_status}: {props}",
            EXIT_RUNTIME_ERROR,
        )

    s_status, signals = http_json(
        "GET", f"{base_url}/fwe/v1/signals", api_key=api_key, timeout=timeout
    )
    if s_status in (401, 403):
        raise GateError(
            "AuthCheckFailed",
            f"primary API key rejected on GET /fwe/v1/signals with HTTP {s_status}",
            EXIT_AUTH_FAILED,
        )
    if s_status != 200 or not isinstance(signals, dict):
        raise GateError(
            "ServerError",
            f"GET /fwe/v1/signals returned HTTP {s_status}: {signals}",
            EXIT_RUNTIME_ERROR,
        )
    if signals.get("draining") is True:
        raise GateError(
            "ServerDraining",
            "backend `/fwe/v1/signals` reports `draining: true`",
            EXIT_RUNTIME_ERROR,
        )

    sig_model = signals.get("model") if isinstance(signals.get("model"), dict) else None
    props_has_order = "order_id" in props
    sig_has_order = sig_model is not None and "order_id" in sig_model
    props_order = props.get("order_id") if props_has_order else None
    sig_order = sig_model.get("order_id") if sig_model is not None else None

    backend_order = props_order if props_has_order else sig_order
    observed["order_id"] = backend_order

    props_weights = props.get("weights")
    sig_weights = sig_model.get("weights") if sig_model is not None else None
    backend_weights = (
        props_weights
        if isinstance(props_weights, str)
        else (sig_weights if isinstance(sig_weights, str) else None)
    )
    observed["weights"] = backend_weights

    if props_has_order and sig_has_order and props_order != sig_order:
        raise GateError(
            "OrderMismatch",
            f"`/props` order_id `{props_order}` disagrees with `/fwe/v1/signals` model.order_id `{sig_order}`",
            EXIT_IDENTITY_MISMATCH,
        )

    if props_weights is not None and sig_weights is not None and props_weights != sig_weights:
        raise GateError(
            "WeightsMismatch",
            f"`/props` weights `{props_weights}` disagrees with `/fwe/v1/signals` model.weights `{sig_weights}`",
            EXIT_IDENTITY_MISMATCH,
        )

    # 4. Strict arithmetic-order gate: a gold whose order_id differs from the backend's is
    #    refused immediately, never compared.
    if backend_order is None and not allow_untracked_order:
        raise GateError(
            "OrderMismatch",
            f"backend reports `order_id: null` (expected `{gold['order_id']}`); pass `--allow-untracked-order` only for dry runs on untracked hardware",
            EXIT_IDENTITY_MISMATCH,
        )
    if expect_order_id is not None and backend_order != expect_order_id:
        raise GateError(
            "OrderMismatch",
            f"backend `order_id` `{backend_order}` differs from `--expect-order-id` `{expect_order_id}`",
            EXIT_IDENTITY_MISMATCH,
        )
    if (
        not gold.get("is_capture") or gold.get("order_id_present")
    ) and backend_order != gold["order_id"]:
        raise GateError(
            "OrderMismatch",
            f"backend `order_id` `{backend_order}` differs from gold table `order_id` `{gold['order_id']}`",
            EXIT_IDENTITY_MISMATCH,
        )

    want_weights = expect_weights or gold.get("weights")
    if want_weights is not None and backend_weights != want_weights:
        raise GateError(
            "WeightsMismatch",
            f"backend `weights` `{backend_weights}` differs from expected `{want_weights}`",
            EXIT_IDENTITY_MISMATCH,
        )

    if model_file is not None and gold.get("model_sha256") is not None:
        actual_sha = sha256_file(model_file)
        if actual_sha != gold["model_sha256"]:
            raise GateError(
                "ModelSha256Mismatch",
                f"`--model-file` sha256 `{actual_sha}` differs from gold `model_sha256` `{gold['model_sha256']}`",
                EXIT_IDENTITY_MISMATCH,
            )

    total_slots = as_nonneg_int(props.get("total_slots"), "props.total_slots", 1)
    if total_slots < 1:
        raise GateError(
            "ServerError",
            f"`/props` `total_slots` must be >= 1, got {total_slots}",
            EXIT_RUNTIME_ERROR,
        )
    return {
        "order_id": backend_order,
        "weights": backend_weights,
        "total_slots": total_slots,
        "model_alias": props.get("model_alias")
        or (sig_model.get("id") if sig_model is not None else "")
        or "",
    }


def run_concurrent_batch(
    base_url: str,
    api_key: str | None,
    specs: list[dict[str, Any]],
    *,
    timeout: float,
) -> list[dict[str, Any]]:
    n = len(specs)
    barrier = threading.Barrier(n)
    results: list[dict[str, Any] | None] = [None] * n
    errors: list[BaseException] = []
    err_lock = threading.Lock()

    def worker(idx: int) -> None:
        try:
            barrier.wait(timeout=30.0)
            results[idx] = run_one_prompt(
                base_url,
                api_key,
                specs[idx],
                leg="concurrent",
                timeout=timeout,
            )
        except BaseException as exc:  # noqa: BLE001
            with err_lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    if errors:
        first = errors[0]
        if isinstance(first, GateError):
            raise first
        raise GateError(
            "ServerError", f"concurrent worker failed: {first}", EXIT_RUNTIME_ERROR
        )
    return [r for r in results if r is not None]


def run_churn_turns(
    base_url: str,
    api_key: str | None,
    turns: int,
    *,
    timeout: float,
) -> None:
    for turn in range(turns):
        status, resp = http_json(
            "POST",
            f"{base_url}/v1/completions",
            api_key=api_key,
            body={
                "prompt": f"Slot churn state-eviction probe #{turn}: list three prime numbers.",
                "max_tokens": 8,
                "temperature": 0.0,
                "seed": 1,
            },
            timeout=timeout,
        )
        if status != 200:
            raise GateError(
                "ServerError",
                f"slot-churn probe #{turn} failed with HTTP {status}: {resp}",
                EXIT_RUNTIME_ERROR,
            )


def write_report(report: dict[str, Any], out_path: Path | None) -> None:
    rendered = json.dumps(report, indent=2)
    print(json.dumps(report, separators=(",", ":")), flush=True)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")


def prescan_out_arg(argv: list[str]) -> Path | None:
    for i, token in enumerate(argv):
        if token == "--out" and i + 1 < len(argv) and argv[i + 1]:
            return Path(argv[i + 1])
        if token.startswith("--out=") and len(token) > len("--out="):
            return Path(token[len("--out=") :])
    return None


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = GateArgumentParser(
        description="Verify `fwe serve` arithmetic-order identity, auth, and deterministic prompt digests."
    )
    p.add_argument(
        "--url",
        required=True,
        help="Base HTTP URL of `fwe serve` (e.g. http://127.0.0.1:18100)",
    )
    p.add_argument(
        "--golds",
        required=True,
        type=Path,
        help="Path to `golds.json` or a mounted gold `ConfigMap` directory",
    )
    p.add_argument(
        "--out",
        type=Path,
        help="Optional file path to write the structured JSON verdict",
    )
    p.add_argument(
        "--capture-out",
        type=Path,
        help="Record observed digests from `--golds` prompt specs into this JSON file instead of gating",
    )
    p.add_argument("--api-key", help="Bearer API key for `fwe serve`")
    p.add_argument(
        "--api-key-env",
        help="Environment variable holding the Bearer API key (defaults to FWE_API_KEY or LLAMA_API_KEY)",
    )
    p.add_argument(
        "--secondary-api-key",
        help="Optional second client-class API key to verify multi-key auth acceptance",
    )
    p.add_argument(
        "--secondary-api-key-env",
        help="Environment variable holding an optional secondary client-class API key",
    )
    p.add_argument(
        "--no-auth",
        action="store_true",
        help="Allow unauthenticated server (skips the 401 auth-enforcement probe)",
    )
    p.add_argument(
        "--expect-order-id",
        help="Expected arithmetic `order_id` (cross-checked against both gold table and backend `/props`)",
    )
    p.add_argument("--expect-weights", help="Expected 32-hex sampled `weights` digest")
    p.add_argument(
        "--model-file",
        type=Path,
        help="Optional local primary GGUF shard path to verify `model_sha256` against",
    )
    p.add_argument(
        "--allow-untracked-order",
        action="store_true",
        help="Allow `order_id: null` for dry runs on split-compute or untracked x86 CPU hardware",
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="Concurrent request width for the batch-invariance leg (default: 2; 1 skips concurrent leg)",
    )
    p.add_argument(
        "--skip-concurrent",
        action="store_true",
        help="Skip the concurrent batch-invariance leg",
    )
    p.add_argument(
        "--skip-churn",
        action="store_true",
        help="Skip the slot-churn / late-state-read leg",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Per-request HTTP timeout in seconds (default: 600)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    out_path: Path | None = prescan_out_arg(raw_argv)
    observed: dict[str, Any] = {"order_id": None, "weights": None}
    expected_order: str | None = None
    prompt_records: list[dict[str, Any]] = []
    digests_checked = 0

    try:
        args = parse_args(raw_argv)
        out_path = args.out
        base_url = args.url.rstrip("/")
        expected_order = args.expect_order_id

        if args.concurrency < 1:
            raise GateError(
                "InvalidArguments",
                "`--concurrency` must be >= 1",
                EXIT_RUNTIME_ERROR,
            )
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise GateError(
                "InvalidArguments",
                "`--timeout` must be a finite number > 0",
                EXIT_RUNTIME_ERROR,
            )
        if args.expect_order_id is not None and not is_valid_order_id(args.expect_order_id):
            raise GateError(
                "InvalidArguments",
                f"`--expect-order-id` `{args.expect_order_id}` is not a valid order id",
                EXIT_RUNTIME_ERROR,
            )
        expect_weights = (
            normalize_hex(args.expect_weights, HEX32_RE, "--expect-weights")
            if args.expect_weights is not None
            else None
        )

        is_capture = args.capture_out is not None
        gold = load_gold_table(
            args.golds,
            require_digests=not is_capture,
            allow_untracked_order=args.allow_untracked_order,
        )
        if is_capture:
            gold["is_capture"] = True
            if gold.get("order_id_present"):
                expected_order = args.expect_order_id or gold["order_id"]
        else:
            expected_order = args.expect_order_id or gold["order_id"]

        if (
            args.expect_order_id is not None
            and gold.get("order_id_present")
            and gold["order_id"] != args.expect_order_id
        ):
            raise GateError(
                "OrderMismatch",
                f"gold table `order_id` `{gold['order_id']}` differs from `--expect-order-id` `{args.expect_order_id}`",
                EXIT_IDENTITY_MISMATCH,
            )

        api_key = resolve_api_key(args)
        secondary_key = resolve_secondary_api_key(args)

        identity = verify_preflight(
            base_url,
            api_key,
            secondary_key,
            gold,
            observed,
            expect_order_id=args.expect_order_id,
            expect_weights=expect_weights,
            model_file=args.model_file,
            allow_untracked_order=args.allow_untracked_order,
            timeout=args.timeout,
        )

        if is_capture:
            captured_prompts: list[dict[str, Any]] = []
            for spec in gold["prompts"]:
                rec = run_one_prompt(
                    base_url, api_key, spec, leg="capture", timeout=args.timeout
                )
                prompt_records.append(rec)
                digests_checked += 1
                entry: dict[str, Any] = {
                    "id": spec["id"],
                    "endpoint": spec["endpoint"],
                    **spec["raw_source"],
                    "max_tokens": spec["max_tokens"],
                    "seed": spec["seed"],
                }
                if spec["system"] is not None:
                    entry["system"] = spec["system"]
                if spec["enable_thinking"] is not None:
                    entry["enable_thinking"] = spec["enable_thinking"]
                if spec["reasoning_budget_tokens"] is not None:
                    entry["reasoning_budget_tokens"] = spec["reasoning_budget_tokens"]
                if spec["stop"] is not None:
                    entry["stop"] = spec["stop"]
                entry["expected_tokens"] = rec["generated_tokens"]
                entry["sha256"] = rec["sha256"]
                entry["md5_10"] = rec["md5_10"]
                captured_prompts.append(entry)

            captured_doc: dict[str, Any] = {
                "schema_version": 1,
                "order_id": observed["order_id"],
            }
            if gold.get("model_sha256") is not None:
                captured_doc["model_sha256"] = gold["model_sha256"]
            elif args.model_file is not None:
                captured_doc["model_sha256"] = sha256_file(args.model_file)
            if observed["weights"] is not None:
                captured_doc["weights"] = observed["weights"]
            captured_doc["prompts"] = captured_prompts

            assert args.capture_out is not None
            try:
                args.capture_out.parent.mkdir(parents=True, exist_ok=True)
                args.capture_out.write_text(
                    json.dumps(captured_doc, indent=2) + "\n", encoding="utf-8"
                )
            except OSError as exc:
                raise GateError(
                    "RuntimeError",
                    f"failed to write `--capture-out` `{args.capture_out}`: {exc}",
                    EXIT_RUNTIME_ERROR,
                ) from exc

            # Emit `"result": "Captured"` rather than `"Pass"` so an operator deserializing
            # `ServingCanaryStatus` (`Pass` | `Fail`) never treats a capture run as a passing
            # canary check.
            report = {
                "result": "Captured",
                "reason": "CapturedGolds",
                "orderId": observed["order_id"],
                "expectedOrderId": observed["order_id"],
                "weights": observed["weights"],
                "digestsChecked": digests_checked,
                "at": utc_rfc3339_now(),
                "report": f"captured {digests_checked} prompt gold(s) for order_id={observed['order_id']}",
                "prompts": prompt_records,
                "errors": [],
            }
            write_report(report, out_path)
            return EXIT_PASS

        all_mismatches: list[str] = []

        # Leg 1: Solo sequential execution.
        for spec in gold["prompts"]:
            rec = run_one_prompt(
                base_url, api_key, spec, leg="solo", timeout=args.timeout
            )
            prompt_records.append(rec)
            digests_checked += 1
            all_mismatches.extend(rec["mismatches"])

        # Leg 2: Concurrent batch-invariance execution.
        if not args.skip_concurrent and args.concurrency > 1:
            prompts = gold["prompts"]
            if len(prompts) == 1:
                batch_specs = [prompts[0]] * args.concurrency
                conc_recs = run_concurrent_batch(
                    base_url, api_key, batch_specs, timeout=args.timeout
                )
                for rec in conc_recs:
                    prompt_records.append(rec)
                    digests_checked += 1
                    all_mismatches.extend(rec["mismatches"])
            else:
                for offset in range(0, len(prompts), args.concurrency):
                    window = prompts[offset : offset + args.concurrency]
                    if len(window) < 2:
                        window = [prompts[0], window[0]]
                    conc_recs = run_concurrent_batch(
                        base_url, api_key, window, timeout=args.timeout
                    )
                    for rec in conc_recs:
                        prompt_records.append(rec)
                        digests_checked += 1
                        all_mismatches.extend(rec["mismatches"])

        # Leg 3: Slot churn / late state read, then primary prompt re-check + signals health.
        if not args.skip_churn:
            run_churn_turns(
                base_url,
                api_key,
                turns=max(2, identity["total_slots"]),
                timeout=args.timeout,
            )
            churn_rec = run_one_prompt(
                base_url,
                api_key,
                gold["prompts"][0],
                leg="churn",
                timeout=args.timeout,
            )
            prompt_records.append(churn_rec)
            digests_checked += 1
            all_mismatches.extend(churn_rec["mismatches"])

            s_after_status, s_after = http_json(
                "GET",
                f"{base_url}/fwe/v1/signals",
                api_key=api_key,
                timeout=args.timeout,
            )
            if (
                s_after_status != 200
                or not isinstance(s_after, dict)
                or s_after.get("draining") is True
            ):
                raise GateError(
                    "ServerDraining",
                    f"post-churn `/fwe/v1/signals` unhealthy (HTTP {s_after_status}): {s_after}",
                    EXIT_RUNTIME_ERROR,
                )

        if all_mismatches:
            report = {
                "result": "Fail",
                "reason": "DigestMismatch",
                "orderId": observed["order_id"],
                "expectedOrderId": expected_order,
                "weights": observed["weights"],
                "digestsChecked": digests_checked,
                "at": utc_rfc3339_now(),
                "report": f"digest mismatch ({len(all_mismatches)} failure(s)): {all_mismatches[0]}",
                "prompts": prompt_records,
                "errors": all_mismatches,
            }
            write_report(report, out_path)
            return EXIT_DIGEST_MISMATCH

        report = {
            "result": "Pass",
            "reason": "AllDigestsMatched",
            "orderId": observed["order_id"],
            "expectedOrderId": expected_order,
            "weights": observed["weights"],
            "digestsChecked": digests_checked,
            "at": utc_rfc3339_now(),
            "report": f"PASS: {digests_checked} digest check(s) matched for order_id={observed['order_id']}",
            "prompts": prompt_records,
            "errors": [],
        }
        write_report(report, out_path)
        return EXIT_PASS

    except GateError as err:
        report = {
            "result": "Fail",
            "reason": err.reason,
            "orderId": observed["order_id"],
            "expectedOrderId": expected_order,
            "weights": observed["weights"],
            "digestsChecked": digests_checked,
            "at": utc_rfc3339_now(),
            "report": f"{err.reason}: {err.message}",
            "prompts": prompt_records,
            "errors": [err.message],
        }
        try:
            write_report(report, out_path)
        except OSError:
            return EXIT_RUNTIME_ERROR
        return err.exit_code
    except Exception as exc:  # noqa: BLE001
        report = {
            "result": "Fail",
            "reason": "RuntimeError",
            "orderId": observed["order_id"],
            "expectedOrderId": expected_order,
            "weights": observed["weights"],
            "digestsChecked": digests_checked,
            "at": utc_rfc3339_now(),
            "report": f"RuntimeError: {exc}",
            "prompts": prompt_records,
            "errors": [str(exc)],
        }
        try:
            write_report(report, out_path)
        except OSError:
            pass
        return EXIT_RUNTIME_ERROR


if __name__ == "__main__":
    sys.exit(main())
