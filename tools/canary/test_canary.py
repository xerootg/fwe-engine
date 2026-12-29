#!/usr/bin/env python3
"""Self-contained unit, HTTP, process, and container-mock tests for `tools/canary/`."""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
GATE_PY = HERE / "gate.py"
CANARY_SH = HERE / "canary-fwe.sh"
PROMPT_SUITE = HERE / "prompt_suite.json"

sys.path.insert(0, str(HERE))
import gate  # noqa: E402


def digest_pair(text: str) -> tuple[str, str]:
    raw = text.encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), hashlib.md5(raw).hexdigest()[:10]


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class MockFweState:
    def __init__(
        self,
        *,
        api_keys: set[str] | None = None,
        accept_any_nonempty_bearer: bool = False,
        unprotected_routes: set[str] | None = None,
        allow_missing_auth_routes: set[str] | None = None,
        request_delay_s: float = 0.03,
        health_body: dict[str, Any] | None = None,
        health_status: int = 200,
        order_id: str | None = "cuda-mmvq-fourwarp-fastmath@028082ef8",
        signals_order_id: str | None | object = ...,
        weights: str = "9f34c8d21b7e0a559f34c8d21b7e0a55",
        signals_weights: str | object = ...,
        total_slots: int = 2,
        draining: bool = False,
        drain_after_churn: bool = False,
        fail_churn_status: int | None = None,
        fail_concurrent_status: int | None = None,
        diverge_under_concurrency: bool = False,
        diverge_after_churn: bool = False,
        chat_reasoning: str = "step-1",
        chat_tool_arg: str = '{"k":1}',
        anth_thinking: str = "plan",
        anth_tool_input: dict[str, Any] | None = None,
    ) -> None:
        self.api_keys = (
            {"primary-secret-key", "secondary-class-key"} if api_keys is None else api_keys
        )
        self.accept_any_nonempty_bearer = accept_any_nonempty_bearer
        self.unprotected_routes = set() if unprotected_routes is None else unprotected_routes
        self.allow_missing_auth_routes = (
            set() if allow_missing_auth_routes is None else allow_missing_auth_routes
        )
        self.request_delay_s = request_delay_s
        self.health_body = {"status": "ok"} if health_body is None else health_body
        self.health_status = health_status
        self.order_id = order_id
        self.signals_order_id = order_id if signals_order_id is ... else signals_order_id
        self.weights = weights
        self.signals_weights = weights if signals_weights is ... else signals_weights
        self.total_slots = total_slots
        self.draining = draining
        self.drain_after_churn = drain_after_churn
        self.fail_churn_status = fail_churn_status
        self.fail_concurrent_status = fail_concurrent_status
        self.diverge_under_concurrency = diverge_under_concurrency
        self.diverge_after_churn = diverge_after_churn
        self.chat_reasoning = chat_reasoning
        self.chat_tool_arg = chat_tool_arg
        self.anth_thinking = anth_thinking
        self.anth_tool_input = {"z": 1, "a": 2} if anth_tool_input is None else anth_tool_input

        self.lock = threading.Lock()
        self.in_flight = 0
        self.peak_in_flight = 0
        self.completion_calls = 0
        self.churn_calls = 0


def start_mock_server(state: MockFweState) -> tuple[http.server.ThreadingHTTPServer, str]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self, route: str) -> bool:
            if route in state.unprotected_routes:
                return True
            if not state.api_keys and not state.accept_any_nonempty_bearer:
                return True
            auth = self.headers.get("Authorization", "")
            if not auth and route in state.allow_missing_auth_routes:
                return True
            if not auth.startswith("Bearer "):
                return False
            token = auth[len("Bearer ") :]
            if state.accept_any_nonempty_bearer:
                return bool(token)
            return token in state.api_keys

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(state.health_status, state.health_body)
                return
            if not self._authorized(path):
                self._send_json(
                    401,
                    {
                        "error": {
                            "message": "invalid or missing API key",
                            "type": "authentication_error",
                        }
                    },
                )
                return
            if path == "/props":
                self._send_json(
                    200,
                    {
                        "default_generation_settings": {"n_ctx": 32768, "n_predict": 4096},
                        "total_slots": state.total_slots,
                        "model_alias": "mock-model",
                        "weights": state.weights,
                        "order_id": state.order_id,
                    },
                )
                return
            if path == "/fwe/v1/signals":
                with state.lock:
                    is_draining = state.draining or (
                        state.drain_after_churn and state.churn_calls > 0
                    )
                self._send_json(
                    200,
                    {
                        "schema_version": 5,
                        "model": {
                            "id": "mock-model",
                            "weights": state.signals_weights,
                            "order_id": state.signals_order_id,
                        },
                        "draining": is_draining,
                        "instance": "0123456789abcdef",
                        "queue_depth": 0,
                        "slots": [
                            {
                                "id": i,
                                "epoch": 1,
                                "state": "idle",
                                "n_ctx": 32768,
                                "cached_tokens": 0,
                                "reuse": "full_resident_prefix",
                                "prefix": None,
                            }
                            for i in range(state.total_slots)
                        ],
                        "rates": {"prefill_tok_s": 500.0, "decode_tok_s": [25.0]},
                    },
                )
                return
            self._send_json(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if not self._authorized(path):
                self._send_json(401, {"error": {"message": "unauthorized"}})
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))

            # Enforce greedy `temperature == 0.0` on every canary inference call.
            temp = payload.get("temperature")
            if not isinstance(temp, (int, float)) or isinstance(temp, bool) or float(temp) != 0.0:
                self._send_json(
                    400,
                    {"error": {"message": f"canary requests must use temperature 0.0, got {temp!r}"}},
                )
                return

            with state.lock:
                state.completion_calls += 1
                state.in_flight += 1
                if state.in_flight > state.peak_in_flight:
                    state.peak_in_flight = state.in_flight
                concurrent_now = state.in_flight

            try:
                threading.Event().wait(state.request_delay_s)
                with state.lock:
                    concurrent_now = max(concurrent_now, state.in_flight)

                if state.fail_concurrent_status is not None and concurrent_now > 1:
                    self._send_json(
                        state.fail_concurrent_status,
                        {"error": {"message": "injected concurrent failure"}},
                    )
                    return

                max_tok = int(payload.get("max_tokens", 16))
                if path == "/v1/completions":
                    prompt = payload.get("prompt", "")
                    if prompt.startswith("Slot churn state-eviction probe #"):
                        with state.lock:
                            state.churn_calls += 1
                        if state.fail_churn_status is not None:
                            self._send_json(
                                state.fail_churn_status,
                                {"error": {"message": "injected churn failure"}},
                            )
                            return
                    answer = f"RAW[{hashlib.sha256(prompt.encode('utf-8')).hexdigest()[:16]}:{max_tok}]"
                    if state.diverge_under_concurrency and concurrent_now > 1:
                        answer += ":BATCH_DRIFT"
                    if (
                        state.diverge_after_churn
                        and state.churn_calls > 0
                        and not prompt.startswith("Slot churn")
                    ):
                        answer += ":CHURN_DRIFT"
                    self._send_json(
                        200,
                        {
                            "choices": [{"index": 0, "text": answer, "finish_reason": "length"}],
                            "usage": {
                                "prompt_tokens": 12,
                                "completion_tokens": max_tok,
                                "total_tokens": 12 + max_tok,
                            },
                            "timings": {
                                "prompt_n": 12,
                                "prompt_per_second": 600.0,
                                "predicted_n": max_tok,
                                "predicted_per_second": 30.0,
                            },
                        },
                    )
                    return

                if path == "/v1/chat/completions":
                    msgs_raw = json.dumps(payload.get("messages", []), sort_keys=True)
                    answer = (
                        f"CHAT[{hashlib.sha256(msgs_raw.encode('utf-8')).hexdigest()[:16]}:{max_tok}]"
                    )
                    self._send_json(
                        200,
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "reasoning_content": state.chat_reasoning,
                                        "content": answer,
                                        "tool_calls": [
                                            {
                                                "id": "call_1",
                                                "type": "function",
                                                "function": {
                                                    "name": "lookup",
                                                    "arguments": state.chat_tool_arg,
                                                },
                                            }
                                        ],
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": 20,
                                "completion_tokens": max_tok,
                                "total_tokens": 20 + max_tok,
                            },
                            "timings": {
                                "prompt_n": 20,
                                "prompt_per_second": 700.0,
                                "predicted_n": max_tok,
                                "predicted_per_second": 32.0,
                            },
                        },
                    )
                    return

                if path == "/v1/messages":
                    msgs_raw = json.dumps(payload.get("messages", []), sort_keys=True)
                    answer = (
                        f"ANTH[{hashlib.sha256(msgs_raw.encode('utf-8')).hexdigest()[:16]}:{max_tok}]"
                    )
                    self._send_json(
                        200,
                        {
                            "id": "msg_mock",
                            "type": "message",
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "thinking",
                                    "thinking": state.anth_thinking,
                                    "signature": "",
                                },
                                {"type": "text", "text": answer},
                                {
                                    "type": "tool_use",
                                    "id": "tu_1",
                                    "name": "inspect",
                                    "input": state.anth_tool_input,
                                },
                            ],
                            "stop_reason": "tool_use",
                            "stop_sequence": None,
                            "usage": {
                                "cache_read_input_tokens": 0,
                                "cache_creation_input_tokens": 18,
                                "input_tokens": 0,
                                "output_tokens": max_tok,
                            },
                            "timings": {
                                "prompt_n": 18,
                                "prompt_per_second": 650.0,
                                "predicted_n": max_tok,
                                "predicted_per_second": 28.0,
                            },
                        },
                    )
                    return

                self._send_json(404, {"error": {"message": "unknown route"}})
            finally:
                with state.lock:
                    state.in_flight -= 1

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host, port = httpd.server_address
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    return httpd, f"http://{host}:{port}"


class CanaryHarnessTests(unittest.TestCase):
    def test_dockerignore_unignores_canary_scripts_only(self) -> None:
        dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        cleaned = [ln.strip() for ln in dockerignore if ln.strip() and not ln.strip().startswith("#")]
        self.assertIn("!tools/canary/canary-fwe.sh", cleaned)
        self.assertIn("!tools/canary/gate.py", cleaned)

        docker_bin = shutil.which("docker")
        if docker_bin:
            with tempfile.TemporaryDirectory() as tmp:
                df = Path(tmp) / "Dockerfile.ctxcheck"
                df.write_text(
                    "FROM scratch\n"
                    "COPY --chmod=0755 tools/canary/canary-fwe.sh /usr/local/bin/canary-fwe.sh\n"
                    "COPY --chmod=0755 tools/canary/gate.py /usr/local/share/fwe-canary/gate.py\n",
                    encoding="utf-8",
                )
                tag = f"fwe-canary-ctxcheck:{os.getpid()}"
                proc = subprocess.run(
                    [docker_bin, "build", "-q", "-f", str(df), "-t", tag, str(REPO_ROOT)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                try:
                    self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                finally:
                    subprocess.run(
                        [docker_bin, "rmi", "-f", tag],
                        capture_output=True,
                        check=False,
                    )

                # Confirm other files under `tools/` remain excluded from the Docker build context.
                df_excluded = Path(tmp) / "Dockerfile.excluded"
                df_excluded.write_text(
                    "FROM scratch\n"
                    "COPY tools/canary/test_canary.py /excluded.py\n",
                    encoding="utf-8",
                )
                tag_ex = f"fwe-canary-ctxexcluded:{os.getpid()}"
                proc_ex = subprocess.run(
                    [docker_bin, "build", "-q", "-f", str(df_excluded), "-t", tag_ex, str(REPO_ROOT)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                try:
                    self.assertNotEqual(
                        proc_ex.returncode,
                        0,
                        "non-allowlisted files under tools/ must remain excluded by .dockerignore",
                    )
                finally:
                    subprocess.run(
                        [docker_bin, "rmi", "-f", tag_ex],
                        capture_output=True,
                        check=False,
                    )

    def test_capture_emits_captured_result_and_check_passes_json_and_configmap(self) -> None:
        state = MockFweState()
        httpd, url = start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                model_blob = tmp_dir / "shard1.gguf"
                model_blob.write_bytes(b"synthetic-gguf-bytes-for-sha256-test")
                model_sha = hashlib.sha256(model_blob.read_bytes()).hexdigest()

                suite = json.loads(PROMPT_SUITE.read_text(encoding="utf-8"))
                suite["prompts"].append(
                    {
                        "id": "anthropic-turn",
                        "endpoint": "/v1/messages",
                        "system": "Be concise.",
                        "messages": [{"role": "user", "content": "Say hello."}],
                        "max_tokens": 16,
                        "seed": 1,
                    }
                )
                suite_path = tmp_dir / "suite.json"
                suite_path.write_text(json.dumps(suite), encoding="utf-8")

                golds_path = tmp_dir / "golds.json"
                cap_verdict_path = tmp_dir / "capture-verdict.json"
                rc_cap = gate.main(
                    [
                        "--url",
                        url,
                        "--golds",
                        str(suite_path),
                        "--model-file",
                        str(model_blob),
                        "--capture-out",
                        str(golds_path),
                        "--out",
                        str(cap_verdict_path),
                        "--api-key",
                        "primary-secret-key",
                        "--secondary-api-key",
                        "secondary-class-key",
                    ]
                )
                self.assertEqual(rc_cap, 0)
                cap_verdict = json.loads(cap_verdict_path.read_text(encoding="utf-8"))
                self.assertEqual(
                    cap_verdict["result"],
                    "Captured",
                    "capture mode must not emit `Pass` in ServingCanaryStatus",
                )

                captured = json.loads(golds_path.read_text(encoding="utf-8"))
                self.assertEqual(captured["order_id"], "cuda-mmvq-fourwarp-fastmath@028082ef8")
                self.assertEqual(captured["model_sha256"], model_sha)
                self.assertEqual(captured["weights"], state.weights)
                self.assertEqual(len(captured["prompts"]), 4)

                # Mount layout matching an `fwe-operator` gold ConfigMap directory.
                cm_dir = tmp_dir / "cm"
                cm_dir.mkdir()
                (cm_dir / "order_id").write_text(captured["order_id"] + "\n", encoding="utf-8")
                (cm_dir / "model_sha256").write_text(model_sha + "\n", encoding="utf-8")
                (cm_dir / "weights").write_text(state.weights + "\n", encoding="utf-8")
                (cm_dir / "golds.json").write_text(json.dumps(captured), encoding="utf-8")

                out_dir = tmp_dir / "canary-run"
                env = os.environ.copy()
                env["FWE_API_KEY"] = "primary-secret-key"
                env["FWE_SECONDARY_KEY"] = "secondary-class-key"
                proc = subprocess.run(
                    [
                        str(CANARY_SH),
                        "--url",
                        url,
                        "--golds",
                        str(cm_dir),
                        "--expect-order-id",
                        "cuda-mmvq-fourwarp-fastmath@028082ef8",
                        "--expect-weights",
                        state.weights,
                        "--model-file",
                        str(model_blob),
                        "--secondary-api-key-env",
                        "FWE_SECONDARY_KEY",
                        "--out",
                        str(out_dir),
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("CANARY-DONE", proc.stdout)
                verdict = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
                self.assertEqual(verdict["result"], "Pass")
                self.assertEqual(verdict["orderId"], "cuda-mmvq-fourwarp-fastmath@028082ef8")
                self.assertEqual(verdict["digestsChecked"], 9)
                self.assertGreaterEqual(state.peak_in_flight, 2)
                self.assertGreaterEqual(state.churn_calls, 2)

                # Verify canonical bytes hash reasoning/thinking AND tool calls on both chat & Anthropic!
                for mut_field, mut_val in [
                    ("chat_reasoning", "changed-step"),
                    ("chat_tool_arg", '{"k":999}'),
                    ("anth_thinking", "changed-plan"),
                    ("anth_tool_input", {"z": 9, "a": 2}),
                ]:
                    orig_val = getattr(state, mut_field)
                    setattr(state, mut_field, mut_val)
                    try:
                        rc_drift = gate.main(
                            [
                                "--url",
                                url,
                                "--golds",
                                str(golds_path),
                                "--skip-concurrent",
                                "--skip-churn",
                                "--api-key",
                                "primary-secret-key",
                            ]
                        )
                        self.assertEqual(
                            rc_drift,
                            gate.EXIT_DIGEST_MISMATCH,
                            f"drift in `{mut_field}` must fail digest check",
                        )
                    finally:
                        setattr(state, mut_field, orig_val)

                # Corrupted `md5_10` alone (with `sha256` intact) must also fail (`DigestMismatch`).
                bad_md5_doc = json.loads(golds_path.read_text(encoding="utf-8"))
                m0 = bad_md5_doc["prompts"][0]["md5_10"]
                bad_md5_doc["prompts"][0]["md5_10"] = ("0" if m0[0] != "0" else "f") + m0[1:]
                bad_md5_path = tmp_dir / "bad-md5.json"
                bad_md5_path.write_text(json.dumps(bad_md5_doc), encoding="utf-8")
                self.assertEqual(
                    gate.main(
                        [
                            "--url",
                            url,
                            "--golds",
                            str(bad_md5_path),
                            "--skip-concurrent",
                            "--skip-churn",
                            "--api-key",
                            "primary-secret-key",
                        ]
                    ),
                    gate.EXIT_DIGEST_MISMATCH,
                )

                # Verify `canary-fwe.sh` actually forwards `--expect-order-id`, `--expect-weights`,
                # `--model-file`, and `--secondary-api-key-env` (each mismatch fails cleanly).
                wrong_blob = tmp_dir / "wrong.gguf"
                wrong_blob.write_bytes(b"wrong-model-bytes")
                for extra_args, expected_rc in [
                    (["--expect-order-id", "ieee-lane32@v1"], gate.EXIT_IDENTITY_MISMATCH),
                    (["--expect-weights", "0" * 32], gate.EXIT_IDENTITY_MISMATCH),
                    (["--model-file", str(wrong_blob)], gate.EXIT_IDENTITY_MISMATCH),
                    (["--secondary-api-key-env", "UNSET_CLASS_KEY_VAR"], gate.EXIT_AUTH_FAILED),
                ]:
                    p_fail = subprocess.run(
                        [str(CANARY_SH), "--url", url, "--golds", str(cm_dir), *extra_args],
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(
                        p_fail.returncode,
                        expected_rc,
                        f"expected rc {expected_rc} for {extra_args}: {p_fail.stdout}{p_fail.stderr}",
                    )
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_identity_order_weights_and_configmap_refusals_report_observed_order_with_zero_prompts(
        self,
    ) -> None:
        state = MockFweState(order_id="ieee-lane32@v1")
        httpd, url = start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                golds = {
                    "schema_version": 1,
                    "order_id": "cuda-mmvq-fourwarp-fastmath@028082ef8",
                    "weights": state.weights,
                    "prompts": [
                        {
                            "id": "p1",
                            "endpoint": "/v1/completions",
                            "prompt": "hello",
                            "max_tokens": 8,
                            "sha256": "0" * 64,
                        }
                    ],
                }
                gpath = tmp_dir / "golds.json"
                out_json = tmp_dir / "verdict.json"
                gpath.write_text(json.dumps(golds), encoding="utf-8")

                # 1. Gold vs backend order mismatch -> exit 2, zero prompts, observed orderId recorded!
                rc = gate.main(
                    [
                        "--url",
                        url,
                        "--golds",
                        str(gpath),
                        "--api-key",
                        "primary-secret-key",
                        "--out",
                        str(out_json),
                    ]
                )
                self.assertEqual(rc, gate.EXIT_IDENTITY_MISMATCH)
                self.assertEqual(state.completion_calls, 0)
                verdict = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(verdict["result"], "Fail")
                self.assertEqual(verdict["reason"], "OrderMismatch")
                self.assertEqual(verdict["orderId"], "ieee-lane32@v1")
                self.assertEqual(verdict["digestsChecked"], 0)

                # 2. `--expect-order-id` disagreeing with gold table (even when `--expect-order-id`
                #    matches the backend!), `--expect-order-id` disagreeing with backend, and
                #    `--expect-order-id` disagreeing in `--capture-out` mode -> all exit 2 with zero prompts!
                exp_vs_gold_out = tmp_dir / "exp-vs-gold.json"
                self.assertEqual(
                    gate.main(
                        [
                            "--url",
                            url,
                            "--golds",
                            str(gpath),
                            "--expect-order-id",
                            "ieee-lane32@v1",
                            "--api-key",
                            "primary-secret-key",
                            "--out",
                            str(exp_vs_gold_out),
                        ]
                    ),
                    gate.EXIT_IDENTITY_MISMATCH,
                )
                exp_vs_gold_doc = json.loads(exp_vs_gold_out.read_text(encoding="utf-8"))
                self.assertEqual(exp_vs_gold_doc["reason"], "OrderMismatch")
                self.assertIsNone(exp_vs_gold_doc["orderId"])
                self.assertIn("gold table `order_id`", exp_vs_gold_doc["report"])

                matching_gold = dict(golds, order_id="ieee-lane32@v1")
                mg_path = tmp_dir / "matching-gold.json"
                mg_path.write_text(json.dumps(matching_gold), encoding="utf-8")
                self.assertEqual(
                    gate.main(
                        [
                            "--url",
                            url,
                            "--golds",
                            str(mg_path),
                            "--expect-order-id",
                            "ggml-cpu-neon@028082ef8",
                            "--api-key",
                            "primary-secret-key",
                        ]
                    ),
                    gate.EXIT_IDENTITY_MISMATCH,
                )
                self.assertEqual(
                    gate.main(
                        [
                            "--url",
                            url,
                            "--golds",
                            str(PROMPT_SUITE),
                            "--capture-out",
                            str(tmp_dir / "unused-cap.json"),
                            "--expect-order-id",
                            "ggml-cpu-neon@028082ef8",
                            "--api-key",
                            "primary-secret-key",
                        ]
                    ),
                    gate.EXIT_IDENTITY_MISMATCH,
                )
                self.assertEqual(state.completion_calls, 0)

                # 3. Gold `weights` mismatch -> exit 2 (`WeightsMismatch`), zero prompts.
                bad_w_gold = dict(matching_gold, weights="f" * 32)
                bw_path = tmp_dir / "bad-weights.json"
                bw_path.write_text(json.dumps(bad_w_gold), encoding="utf-8")
                self.assertEqual(
                    gate.main(
                        [
                            "--url",
                            url,
                            "--golds",
                            str(bw_path),
                            "--api-key",
                            "primary-secret-key",
                        ]
                    ),
                    gate.EXIT_IDENTITY_MISMATCH,
                )
                self.assertEqual(state.completion_calls, 0)

                # 4. ConfigMap `order_id` conflicts refused at load time (`orderId: null`, exit 2):
                #    4a. `golds.json` matches backend (`ieee-lane32@v1`), but ConfigMap `order_id` differs!
                cm_conflict = tmp_dir / "cm-conflict"
                cm_conflict.mkdir()
                (cm_conflict / "order_id").write_text(
                    "cuda-mmvq-fourwarp-fastmath@028082ef8\n", encoding="utf-8"
                )
                (cm_conflict / "model_sha256").write_text("a" * 64 + "\n", encoding="utf-8")
                (cm_conflict / "golds.json").write_text(json.dumps(matching_gold), encoding="utf-8")
                cm_out = tmp_dir / "cm-conflict-out.json"
                self.assertEqual(
                    gate.main(
                        [
                            "--url",
                            url,
                            "--golds",
                            str(cm_conflict),
                            "--api-key",
                            "primary-secret-key",
                            "--out",
                            str(cm_out),
                        ]
                    ),
                    gate.EXIT_IDENTITY_MISMATCH,
                )
                cm_doc = json.loads(cm_out.read_text(encoding="utf-8"))
                self.assertEqual(cm_doc["reason"], "OrderMismatch")
                self.assertIsNone(cm_doc["orderId"])

                #    4b. `golds.json` has `order_id: null` (even with `--allow-untracked-order`),
                #        while ConfigMap `order_id` is non-null -> exit 2 `OrderMismatch`!
                cm_null_conflict = tmp_dir / "cm-null-conflict"
                cm_null_conflict.mkdir()
                (cm_null_conflict / "order_id").write_text("ieee-lane32@v1\n", encoding="utf-8")
                (cm_null_conflict / "model_sha256").write_text("a" * 64 + "\n", encoding="utf-8")
                (cm_null_conflict / "golds.json").write_text(
                    json.dumps(dict(matching_gold, order_id=None)), encoding="utf-8"
                )
                cm_null_out = tmp_dir / "cm-null-out.json"
                self.assertEqual(
                    gate.main(
                        [
                            "--url",
                            url,
                            "--golds",
                            str(cm_null_conflict),
                            "--allow-untracked-order",
                            "--api-key",
                            "primary-secret-key",
                            "--out",
                            str(cm_null_out),
                        ]
                    ),
                    gate.EXIT_IDENTITY_MISMATCH,
                )
                self.assertIn(
                    "order_id: null",
                    json.loads(cm_null_out.read_text(encoding="utf-8"))["report"],
                )

                #    4c. ConfigMap directory carrying conflicting `order_id` and `orderId` keys
                #        (where `order_id` matches `golds.json` and backend) -> exit 2 `OrderMismatch`!
                cm_pair_conflict = tmp_dir / "cm-pair-conflict"
                cm_pair_conflict.mkdir()
                (cm_pair_conflict / "order_id").write_text("ieee-lane32@v1\n", encoding="utf-8")
                (cm_pair_conflict / "orderId").write_text(
                    "ggml-cpu-neon@028082ef8\n", encoding="utf-8"
                )
                (cm_pair_conflict / "model_sha256").write_text("a" * 64 + "\n", encoding="utf-8")
                (cm_pair_conflict / "golds.json").write_text(
                    json.dumps(matching_gold), encoding="utf-8"
                )
                cm_pair_out = tmp_dir / "cm-pair-out.json"
                self.assertEqual(
                    gate.main(
                        [
                            "--url",
                            url,
                            "--golds",
                            str(cm_pair_conflict),
                            "--api-key",
                            "primary-secret-key",
                            "--out",
                            str(cm_pair_out),
                        ]
                    ),
                    gate.EXIT_IDENTITY_MISMATCH,
                )
                self.assertIn(
                    "conflicting `order_id`",
                    json.loads(cm_pair_out.read_text(encoding="utf-8"))["report"],
                )
                self.assertEqual(state.completion_calls, 0)
        finally:
            httpd.shutdown()
            httpd.server_close()

        # 5. `/props.weights` disagreeing with `/fwe/v1/signals.model.weights` -> exit 2.
        w_dis_state = MockFweState(
            order_id="ieee-lane32@v1",
            weights="1" * 32,
            signals_weights="2" * 32,
        )
        httpd_w, url_w = start_mock_server(w_dis_state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                gpath = Path(tmp) / "g.json"
                gpath.write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "order_id": "ieee-lane32@v1",
                            "prompts": [
                                {
                                    "id": "p1",
                                    "endpoint": "/v1/completions",
                                    "prompt": "hi",
                                    "max_tokens": 4,
                                    "sha256": "0" * 64,
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                self.assertEqual(
                    gate.main(
                        ["--url", url_w, "--golds", str(gpath), "--api-key", "primary-secret-key"]
                    ),
                    gate.EXIT_IDENTITY_MISMATCH,
                )
                self.assertEqual(w_dis_state.completion_calls, 0)
        finally:
            httpd_w.shutdown()
            httpd_w.server_close()

    def test_null_order_id_rejected_by_default_in_shell_and_gate_and_gated_in_dry_run(self) -> None:
        state = MockFweState(order_id=None)
        httpd, url = start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                cap_path = tmp_dir / "dry-golds.json"
                self.assertEqual(
                    gate.main(
                        [
                            "--url",
                            url,
                            "--golds",
                            str(PROMPT_SUITE),
                            "--capture-out",
                            str(cap_path),
                            "--api-key",
                            "primary-secret-key",
                        ]
                    ),
                    gate.EXIT_IDENTITY_MISMATCH,
                )
                self.assertEqual(state.completion_calls, 0)

                self.assertEqual(
                    gate.main(
                        [
                            "--url",
                            url,
                            "--golds",
                            str(PROMPT_SUITE),
                            "--capture-out",
                            str(cap_path),
                            "--allow-untracked-order",
                            "--api-key",
                            "primary-secret-key",
                        ]
                    ),
                    0,
                )

                # Direct `gate.main` WITHOUT `--allow-untracked-order` refuses `order_id: null`
                # at gold-load time (`orderId: null`, before querying backend).
                null_load_verdict = tmp_dir / "null-load-verdict.json"
                self.assertEqual(
                    gate.main(
                        [
                            "--url",
                            url,
                            "--golds",
                            str(cap_path),
                            "--api-key",
                            "primary-secret-key",
                            "--out",
                            str(null_load_verdict),
                        ]
                    ),
                    gate.EXIT_IDENTITY_MISMATCH,
                )
                null_load_doc = json.loads(null_load_verdict.read_text(encoding="utf-8"))
                self.assertEqual(null_load_doc["reason"], "OrderMismatch")
                self.assertIsNone(null_load_doc["orderId"])
                self.assertIn("gold table has `order_id: null`", null_load_doc["report"])

                # Shell WITHOUT `--allow-untracked-order` must refuse `null` golds with exit 2.
                env = os.environ.copy()
                env["FWE_API_KEY"] = "primary-secret-key"
                p_no_flag = subprocess.run(
                    [str(CANARY_SH), "--url", url, "--golds", str(cap_path)],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(p_no_flag.returncode, gate.EXIT_IDENTITY_MISMATCH)

                # Shell WITH `--allow-untracked-order` passes when both are `null`.
                p_with_flag = subprocess.run(
                    [
                        str(CANARY_SH),
                        "--url",
                        url,
                        "--golds",
                        str(cap_path),
                        "--allow-untracked-order",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(p_with_flag.returncode, 0, p_with_flag.stdout + p_with_flag.stderr)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_auth_probes_schema_validation_draining_and_concurrent_or_churn_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            valid_gold = {
                "schema_version": 1,
                "order_id": "cuda-mmvq-fourwarp-fastmath@028082ef8",
                "prompts": [
                    {
                        "id": "p1",
                        "endpoint": "/v1/completions",
                        "prompt": "hi",
                        "max_tokens": 4,
                        "sha256": "a" * 64,
                    }
                ],
            }
            gpath = tmp_dir / "golds.json"
            gpath.write_text(json.dumps(valid_gold), encoding="utf-8")

            # 1a. Unauthenticated GET accepted (missing `Authorization` header returns 200, while
            #     an invalid `Bearer` token still returns 401!) -> caught specifically by the
            #     unauthenticated 401 probe on `/props` AND on `/fwe/v1/signals`!
            for open_route in ("/props", "/fwe/v1/signals"):
                s1 = MockFweState(allow_missing_auth_routes={open_route})
                h1, u1 = start_mock_server(s1)
                try:
                    self.assertEqual(
                        gate.main(
                            ["--url", u1, "--golds", str(gpath), "--api-key", "primary-secret-key"]
                        ),
                        gate.EXIT_AUTH_FAILED,
                        f"missing-header acceptance on {open_route} must fail with exit 3",
                    )
                finally:
                    h1.shutdown()
                    h1.server_close()

            # 1b. Server rejects missing header (401) but accepts ANY non-empty Bearer token -> exit 3!
            s2 = MockFweState(accept_any_nonempty_bearer=True)
            h2, u2 = start_mock_server(s2)
            try:
                self.assertEqual(
                    gate.main(["--url", u2, "--golds", str(gpath), "--api-key", "primary-secret-key"]),
                    gate.EXIT_AUTH_FAILED,
                )
            finally:
                h2.shutdown()
                h2.server_close()

            # 1c. Wrong primary API key (`401` on `/props`) and wrong `--secondary-api-key` -> exit 3!
            s3 = MockFweState()
            h3, u3 = start_mock_server(s3)
            try:
                self.assertEqual(
                    gate.main(["--url", u3, "--golds", str(gpath), "--api-key", "wrong-primary"]),
                    gate.EXIT_AUTH_FAILED,
                )
                self.assertEqual(
                    gate.main(
                        [
                            "--url",
                            u3,
                            "--golds",
                            str(gpath),
                            "--api-key",
                            "primary-secret-key",
                            "--secondary-api-key",
                            "wrong-secondary",
                        ]
                    ),
                    gate.EXIT_AUTH_FAILED,
                )
                # Empty `--secondary-api-key-env` must also fail with exit 3, never skip silently.
                os.environ["EMPTY_SEC_VAR_TEST"] = ""
                try:
                    self.assertEqual(
                        gate.main(
                            [
                                "--url",
                                u3,
                                "--golds",
                                str(gpath),
                                "--api-key",
                                "primary-secret-key",
                                "--secondary-api-key-env",
                                "EMPTY_SEC_VAR_TEST",
                            ]
                        ),
                        gate.EXIT_AUTH_FAILED,
                    )
                finally:
                    os.environ.pop("EMPTY_SEC_VAR_TEST", None)
            finally:
                h3.shutdown()
                h3.server_close()

            # 2. `/health` non-ok body and `draining: true` preflight (with `--skip-churn` and
            #    `--skip-concurrent` so preflight `ServerDraining` must refuse with zero prompts!).
            raw_hi_sha, _ = digest_pair(
                f"RAW[{hashlib.sha256(b'hi').hexdigest()[:16]}:4]"
            )
            matching_hi_gold = tmp_dir / "matching-hi-gold.json"
            matching_hi_gold.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "order_id": "cuda-mmvq-fourwarp-fastmath@028082ef8",
                        "prompts": [
                            {
                                "id": "p1",
                                "endpoint": "/v1/completions",
                                "prompt": "hi",
                                "max_tokens": 4,
                                "sha256": raw_hi_sha,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            for err_state, expected_reason in [
                (MockFweState(health_body={"status": "loading"}), "HealthCheckFailed"),
                (MockFweState(draining=True), "ServerDraining"),
            ]:
                he, ue = start_mock_server(err_state)
                try:
                    pre_verdict = tmp_dir / f"pre-{expected_reason}.json"
                    self.assertEqual(
                        gate.main(
                            [
                                "--url",
                                ue,
                                "--golds",
                                str(matching_hi_gold),
                                "--skip-concurrent",
                                "--skip-churn",
                                "--api-key",
                                "primary-secret-key",
                                "--out",
                                str(pre_verdict),
                            ]
                        ),
                        gate.EXIT_RUNTIME_ERROR,
                    )
                    self.assertEqual(err_state.completion_calls, 0)
                    self.assertEqual(
                        json.loads(pre_verdict.read_text(encoding="utf-8"))["reason"],
                        expected_reason,
                    )
                finally:
                    he.shutdown()
                    he.server_close()

            # 2b. Verify `run_concurrent_batch` barrier synchronizes staggered worker launches:
            #     delay starting the second thread by 70 ms while the server holds requests for
            #     20 ms; only `barrier.wait()` keeps worker 0 waiting so both overlap (`peak == 2`).
            st_bar = MockFweState(api_keys=set(), request_delay_s=0.02)
            hb, ub = start_mock_server(st_bar)
            try:
                bar_gold = gate.load_gold_table(
                    matching_hi_gold, require_digests=True, allow_untracked_order=False
                )
                specs_two = [bar_gold["prompts"][0], bar_gold["prompts"][0]]
                orig_start = threading.Thread.start
                started_count = 0

                def staggered_start(th_self: threading.Thread) -> None:
                    nonlocal started_count
                    started_count += 1
                    if started_count == 2:
                        time.sleep(0.07)
                    orig_start(th_self)

                with unittest.mock.patch.object(threading.Thread, "start", staggered_start):
                    recs = gate.run_concurrent_batch(ub, None, specs_two, timeout=5.0)
                self.assertEqual(len(recs), 2)
                self.assertEqual(
                    st_bar.peak_in_flight,
                    2,
                    "concurrent workers must synchronize at the barrier before sending HTTP requests",
                )
            finally:
                hb.shutdown()
                hb.server_close()

            for runtime_fail_kwargs in [
                {"drain_after_churn": True},
                {"fail_churn_status": 500},
                {"fail_concurrent_status": 500},
            ]:
                st_rt = MockFweState(**runtime_fail_kwargs)
                hr, ur = start_mock_server(st_rt)
                try:
                    cap_rt = tmp_dir / "cap-rt.json"
                    self.assertEqual(
                        gate.main(
                            [
                                "--url",
                                ur,
                                "--golds",
                                str(PROMPT_SUITE),
                                "--capture-out",
                                str(cap_rt),
                                "--api-key",
                                "primary-secret-key",
                            ]
                        ),
                        0,
                    )
                    self.assertEqual(
                        gate.main(
                            [
                                "--url",
                                ur,
                                "--golds",
                                str(cap_rt),
                                "--api-key",
                                "primary-secret-key",
                            ]
                        ),
                        gate.EXIT_RUNTIME_ERROR,
                    )
                finally:
                    hr.shutdown()
                    hr.server_close()

            # 3. Schema & crash-safety guards run against a LIVE server (with matching `order_id`
            #    and matching `sha256`!) so disabling any schema check would otherwise PASS (rc 0)
            #    or reach the backend instead of failing with `InvalidGoldTable`!
            s_schema = MockFweState(api_keys=set(), order_id="ieee-lane32@v1")
            hs, us = start_mock_server(s_schema)
            try:
                dup_with_valid_prompts = (
                    '{"schema_version":1,"order_id":"ieee-lane32@v1","order_id":"ieee-lane32@v1",'
                    '"prompts":[{"id":"p1","endpoint":"/v1/completions","prompt":"hi","max_tokens":4,"sha256":"'
                    + raw_hi_sha
                    + '"}]}'
                )
                dup_path = tmp_dir / "dup-valid.json"
                dup_path.write_text(dup_with_valid_prompts, encoding="utf-8")
                verdict_dup = tmp_dir / "verdict-dup.json"
                self.assertEqual(
                    gate.main(
                        [
                            "--url",
                            us,
                            "--golds",
                            str(dup_path),
                            "--no-auth",
                            "--out",
                            str(verdict_dup),
                        ]
                    ),
                    gate.EXIT_RUNTIME_ERROR,
                )
                dup_doc = json.loads(verdict_dup.read_text(encoding="utf-8"))
                self.assertEqual(dup_doc["reason"], "InvalidGoldTable")
                self.assertIn("duplicate JSON key", dup_doc["report"])

                no_sha_path = tmp_dir / "no-sha.json"
                no_sha_path.write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "order_id": "ieee-lane32@v1",
                            "prompts": [{"id": "p1", "prompt": "hi", "max_tokens": 4}],
                        }
                    ),
                    encoding="utf-8",
                )
                verdict_nosha = tmp_dir / "verdict-nosha.json"
                self.assertEqual(
                    gate.main(
                        [
                            "--url",
                            us,
                            "--golds",
                            str(no_sha_path),
                            "--no-auth",
                            "--out",
                            str(verdict_nosha),
                        ]
                    ),
                    gate.EXIT_RUNTIME_ERROR,
                )
                nosha_doc = json.loads(verdict_nosha.read_text(encoding="utf-8"))
                self.assertEqual(nosha_doc["reason"], "InvalidGoldTable")
                self.assertIn("missing required 64-hex `sha256`", nosha_doc["report"])

                no_order_path = tmp_dir / "no-order.json"
                no_order_path.write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "prompts": [
                                {
                                    "id": "p1",
                                    "prompt": "hi",
                                    "max_tokens": 4,
                                    "sha256": raw_hi_sha,
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                verdict_noord = tmp_dir / "verdict-noord.json"
                self.assertEqual(
                    gate.main(
                        [
                            "--url",
                            us,
                            "--golds",
                            str(no_order_path),
                            "--no-auth",
                            "--out",
                            str(verdict_noord),
                        ]
                    ),
                    gate.EXIT_RUNTIME_ERROR,
                )
                noord_doc = json.loads(verdict_noord.read_text(encoding="utf-8"))
                self.assertEqual(noord_doc["reason"], "InvalidGoldTable")
                self.assertIn("must declare `order_id`", noord_doc["report"])
                self.assertEqual(s_schema.completion_calls, 0)

                for bad_timeout in ("nan", "inf", "0", "-5"):
                    v_to = tmp_dir / f"verdict-to-{bad_timeout}.json"
                    self.assertEqual(
                        gate.main(
                            [
                                "--url",
                                us,
                                "--golds",
                                str(matching_hi_gold),
                                "--no-auth",
                                "--timeout",
                                bad_timeout,
                                "--out",
                                str(v_to),
                            ]
                        ),
                        gate.EXIT_RUNTIME_ERROR,
                    )
                    self.assertEqual(
                        json.loads(v_to.read_text(encoding="utf-8"))["reason"],
                        "InvalidArguments",
                    )
            finally:
                hs.shutdown()
                hs.server_close()

            bad_utf8_path = tmp_dir / "bad-utf8.json"
            bad_utf8_path.write_bytes(b"\xff\xfe\xfd")
            verdict_utf8 = tmp_dir / "verdict-utf8.json"
            self.assertEqual(
                gate.main(
                    [
                        "--url",
                        "http://127.0.0.1:9",
                        "--golds",
                        str(bad_utf8_path),
                        "--no-auth",
                        "--out",
                        str(verdict_utf8),
                    ]
                ),
                gate.EXIT_RUNTIME_ERROR,
            )
            self.assertEqual(
                json.loads(verdict_utf8.read_text(encoding="utf-8"))["result"], "Fail"
            )

            huge_int_path = tmp_dir / "huge-int.json"
            huge_int_path.write_text(
                '{"schema_version":' + ("9" * 5000) + "}", encoding="utf-8"
            )
            verdict_huge = tmp_dir / "verdict-huge.json"
            self.assertEqual(
                gate.main(
                    [
                        "--url",
                        "http://127.0.0.1:9",
                        "--golds",
                        str(huge_int_path),
                        "--no-auth",
                        "--out",
                        str(verdict_huge),
                    ]
                ),
                gate.EXIT_RUNTIME_ERROR,
            )
            self.assertEqual(
                json.loads(verdict_huge.read_text(encoding="utf-8"))["result"], "Fail"
            )

            verdict_cli = tmp_dir / "verdict-cli.json"
            self.assertEqual(
                gate.main(["--out", str(verdict_cli), "--unknown-flag"]),
                gate.EXIT_RUNTIME_ERROR,
            )
            self.assertEqual(
                json.loads(verdict_cli.read_text(encoding="utf-8"))["reason"],
                "InvalidArguments",
            )

    def test_wrong_digest_concurrent_drift_and_churn_drift_exit_one(self) -> None:
        state = MockFweState()
        httpd, url = start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                gpath = tmp_dir / "golds.json"
                gate.main(
                    [
                        "--url",
                        url,
                        "--golds",
                        str(PROMPT_SUITE),
                        "--capture-out",
                        str(gpath),
                        "--api-key",
                        "primary-secret-key",
                    ]
                )
                corrupted = json.loads(gpath.read_text(encoding="utf-8"))
                orig = corrupted["prompts"][0]["sha256"]
                corrupted["prompts"][0]["sha256"] = ("f" if orig[0] != "f" else "0") + orig[1:]
                bad_path = tmp_dir / "bad-digest.json"
                bad_path.write_text(json.dumps(corrupted), encoding="utf-8")

                out_dir = tmp_dir / "bad-out"
                env = os.environ.copy()
                env["FWE_API_KEY"] = "primary-secret-key"
                proc = subprocess.run(
                    [str(CANARY_SH), "--url", url, "--golds", str(bad_path), "--out", str(out_dir)],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, gate.EXIT_DIGEST_MISMATCH)
                self.assertIn("CANARY-FAILED", proc.stdout)
                verdict = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
                self.assertEqual(verdict["result"], "Fail")
                self.assertEqual(verdict["reason"], "DigestMismatch")
        finally:
            httpd.shutdown()
            httpd.server_close()

        for drift_kw in [{"diverge_under_concurrency": True}, {"diverge_after_churn": True}]:
            d_state = MockFweState(**drift_kw)
            hd, ud = start_mock_server(d_state)
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    gpath = Path(tmp) / "golds.json"
                    gate.main(
                        [
                            "--url",
                            ud,
                            "--golds",
                            str(PROMPT_SUITE),
                            "--capture-out",
                            str(gpath),
                            "--api-key",
                            "primary-secret-key",
                        ]
                    )
                    self.assertEqual(
                        gate.main(
                            ["--url", ud, "--golds", str(gpath), "--api-key", "primary-secret-key"]
                        ),
                        gate.EXIT_DIGEST_MISMATCH,
                    )
            finally:
                hd.shutdown()
                hd.server_close()

    def test_shell_hardening_stale_out_sigterm_snapshot_watchdog_second_pass_and_docker_envfile(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mock_bin = tmp_dir / "mock-fwe"
            mock_bin.write_text(
                """#!/usr/bin/env python3
import http.server, json, os, sys, time

args = sys.argv[1:]
assert args[0] == "serve", args
port = int(args[args.index("--port") + 1])
key_env = args[args.index("--api-key-env") + 1]
expected_key = os.environ[key_env]
pid_file = os.environ.get("MOCK_PID_FILE")
if pid_file:
    open(pid_file, "w").write(str(os.getpid()))
if os.environ.get("MOCK_NEVER_HEALTHY") == "1":
    while True:
        time.sleep(1)

bank_val = "default"
for i, tok in enumerate(args):
    if tok == "--expert-bank-mib" and i + 1 < len(args):
        bank_val = args[i + 1]
vary_by_bank = os.environ.get("MOCK_VARY_BY_BANK") == "1"
answer = f"MOCK_OUT_{bank_val}" if vary_by_bank else "MOCK_BIN_DETERMINISTIC_OUTPUT"
health_code = int(os.environ.get("MOCK_HEALTH_CODE", "200"))

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        return
    def _json(self, code, obj):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    def _ok(self):
        return self.headers.get("Authorization") == f"Bearer {expected_key}"
    def do_GET(self):
        if self.path == "/health":
            return self._json(health_code, {"status": "ok" if health_code == 200 else "loading"})
        if not self._ok():
            return self._json(401, {"error": "unauth"})
        if self.path == "/props":
            return self._json(200, {"total_slots": 2, "model_alias": "m", "weights": "1"*32, "order_id": "ieee-lane32@v1"})
        if self.path == "/fwe/v1/signals":
            return self._json(200, {"schema_version": 5, "model": {"id": "m", "weights": "1"*32, "order_id": "ieee-lane32@v1"}, "draining": False, "slots": []})
        return self._json(404, {})
    def do_POST(self):
        if not self._ok():
            return self._json(401, {"error": "unauth"})
        _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        started_marker = os.environ.get("MOCK_POST_STARTED_FILE")
        if started_marker:
            open(started_marker, "w").write("started\\n")
        drop_meminfo = os.environ.get("MOCK_DROP_MEMINFO_FILE")
        if drop_meminfo:
            open(drop_meminfo, "w").write("MemAvailable: 1048576 kB\\n")
            time.sleep(1.5)
        post_sleep = float(os.environ.get("MOCK_POST_SLEEP_SEC", "0"))
        if post_sleep > 0:
            time.sleep(post_sleep)
        return self._json(200, {"choices": [{"index": 0, "text": answer}], "usage": {"prompt_tokens": 5, "completion_tokens": 4}, "timings": {"prompt_n": 5, "predicted_n": 4}})

srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
srv.serve_forever()
""",
                encoding="utf-8",
            )
            mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)

            sha, md5_10 = digest_pair("MOCK_BIN_DETERMINISTIC_OUTPUT")
            gpath = tmp_dir / "golds.json"
            gpath.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "order_id": "ieee-lane32@v1",
                        "weights": "1" * 32,
                        "prompts": [
                            {
                                "id": "mock-p1",
                                "endpoint": "/v1/completions",
                                "prompt": "test",
                                "max_tokens": 4,
                                "expected_tokens": 4,
                                "sha256": sha,
                                "md5_10": md5_10,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            env = os.environ.copy()
            env["FWE_API_KEY"] = "bin-secret"

            # 1. Numeric / missing-value CLI hardening: command-injection, leading-zero octal,
            #    64-bit integer overflow, and invalid flags rejected (exit 4), AND any reused
            #    `--out` directory (whether `--out` precedes or follows the bad flag!) has its
            #    stale `result.json: Pass`, `watchdog_killed.txt`, and `lowmem.txt` purged and
            #    replaced with a `Fail` verdict!
            pwn_file = tmp_dir / "must_not_exist"
            cli_reused = tmp_dir / "cli-reused-out"
            cli_reused.mkdir()
            for bad_cli in [
                ["--out", str(cli_reused), "--golds", str(gpath), "--url"],
                ["--unknown-flag", "--out", str(cli_reused)],
                ["--unknown-flag", f"--out={cli_reused}"],
                ["--port", "abc", "--out", str(cli_reused), "--golds", str(gpath), "--url", "http://127.0.0.1:9", "--health-timeout", "1"],
                [f"--out={cli_reused}", "--unknown-flag"],
                ["--out", str(cli_reused)],
                ["--out", str(cli_reused), "--golds", str(gpath)],
                ["--out", str(cli_reused), "--golds", str(gpath), "--url", "http://127.0.0.1:9", "--health-timeout", "1", "--concurrency", "0"],
                ["--out", str(cli_reused), "--golds", str(gpath), "--url", "http://127.0.0.1:9", "--health-timeout", "1", "--min-free-mib", f"PORT[$(touch {pwn_file})]"],
                ["--out", str(cli_reused), "--golds", str(gpath), "--url", "http://127.0.0.1:9", "--health-timeout", "1", "--min-free-mib", "3G"],
                ["--out", str(cli_reused), "--golds", str(gpath), "--url", "http://127.0.0.1:9", "--health-timeout", "1", "--min-free-mib", "08"],
                ["--out", str(cli_reused), "--golds", str(gpath), "--url", "http://127.0.0.1:9", "--health-timeout", "1", "--min-free-mib", "03072"],
                ["--out", str(cli_reused), "--golds", str(gpath), "--url", "http://127.0.0.1:9", "--health-timeout", "1", "--min-free-mib", "9223372036854775808"],
                ["--out", str(cli_reused), "--golds", str(gpath), "--url", "http://127.0.0.1:9", "--health-timeout", "1", "--port", "08080"],
                ["--out", str(cli_reused), "--golds", str(gpath), "--url", "http://127.0.0.1:9", "--health-timeout", "1", "--port", "18446744073709551617"],
                ["--out", str(cli_reused), "--golds", str(gpath), "--url", "http://127.0.0.1:9", "--health-timeout", "1", "--port", "70000"],
            ]:
                (cli_reused / "result.json").write_text(
                    '{"result":"Pass","digestsChecked":99}\n', encoding="utf-8"
                )
                (cli_reused / "watchdog_killed.txt").write_text("1\n", encoding="utf-8")
                (cli_reused / "lowmem.txt").write_text("512\n", encoding="utf-8")
                p_bad = subprocess.run(
                    [str(CANARY_SH), *bad_cli],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=15.0,
                )
                self.assertEqual(p_bad.returncode, 4, f"{bad_cli}: {p_bad.stdout}{p_bad.stderr}")
                cli_doc = json.loads((cli_reused / "result.json").read_text(encoding="utf-8"))
                self.assertEqual(cli_doc["result"], "Fail", f"stale Pass survived for {bad_cli}")
                self.assertEqual(cli_doc["reason"], "InvalidArguments")
                self.assertFalse((cli_reused / "watchdog_killed.txt").exists())
                self.assertFalse((cli_reused / "lowmem.txt").exists())
            self.assertFalse(pwn_file.exists(), "arithmetic injection must never execute")

            # Empty `--secondary-api-key ""` exits 3 (`AuthCheckFailed`) in shell too, purging stale Pass!
            (cli_reused / "result.json").write_text('{"result":"Pass","digestsChecked":99}\n', encoding="utf-8")
            p_empty_sec = subprocess.run(
                [
                    str(CANARY_SH),
                    "--out",
                    str(cli_reused),
                    "--golds",
                    str(gpath),
                    "--url",
                    "http://127.0.0.1:9",
                    "--secondary-api-key",
                    "",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_empty_sec.returncode, 3)
            self.assertEqual(
                json.loads((cli_reused / "result.json").read_text(encoding="utf-8"))["reason"],
                "AuthCheckFailed",
            )

            # Invalid / unwritable `--out` (e.g. a regular file or read-only directory) exits 4, never 1!
            out_as_file = tmp_dir / "not-a-dir"
            out_as_file.write_text("file\n", encoding="utf-8")
            p_bad_out = subprocess.run(
                [
                    str(CANARY_SH),
                    "--out",
                    str(out_as_file),
                    "--golds",
                    str(gpath),
                    "--url",
                    "http://127.0.0.1:9",
                    "--health-timeout",
                    "1",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=15.0,
            )
            self.assertEqual(p_bad_out.returncode, 4)
            if os.geteuid() != 0:
                ro_dir = tmp_dir / "ro-out"
                ro_dir.mkdir(mode=0o555)
                try:
                    p_ro = subprocess.run(
                        [
                            str(CANARY_SH),
                            "--out",
                            str(ro_dir),
                            "--golds",
                            str(gpath),
                            "--url",
                            "http://127.0.0.1:9",
                            "--health-timeout",
                            "1",
                        ],
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=15.0,
                    )
                    self.assertEqual(p_ro.returncode, 4)
                finally:
                    ro_dir.chmod(0o755)

            # 2. Reused `--out` purges stale `result.json: Pass` and writes `Fail` on early port-in-use or health failure!
            reused_out = tmp_dir / "reused-out"
            reused_out.mkdir()
            (reused_out / "result.json").write_text('{"result":"Pass","digestsChecked":99}\n', encoding="utf-8")
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
                occupied.bind(("127.0.0.1", 0))
                occupied.listen(1)
                occ_port = occupied.getsockname()[1]
                p_occ = subprocess.run(
                    [
                        str(CANARY_SH),
                        "--fwe-bin",
                        str(mock_bin),
                        "--model",
                        str(tmp_dir / "dummy.gguf"),
                        "--port",
                        str(occ_port),
                        "--golds",
                        str(gpath),
                        "--out",
                        str(reused_out),
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(p_occ.returncode, 4)
                occ_verdict = json.loads((reused_out / "result.json").read_text(encoding="utf-8"))
                self.assertEqual(occ_verdict["result"], "Fail")
                self.assertEqual(occ_verdict["reason"], "PortInUse")

            # 3. Server listening on TCP but `/health` returning 503 fails `HealthTimeout` (exit 4).
            unhealthy_env = dict(env, MOCK_HEALTH_CODE="503")
            p_unhealthy = subprocess.run(
                [
                    str(CANARY_SH),
                    "--fwe-bin",
                    str(mock_bin),
                    "--model",
                    str(tmp_dir / "dummy.gguf"),
                    "--port",
                    str(pick_free_port()),
                    "--golds",
                    str(gpath),
                    "--health-timeout",
                    "2",
                    "--out",
                    str(reused_out),
                ],
                env=unhealthy_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_unhealthy.returncode, 4)
            self.assertEqual(
                json.loads((reused_out / "result.json").read_text(encoding="utf-8"))["reason"],
                "HealthTimeout",
            )

            # 3b. Local server process exiting immediately before `/health` answers reports
            #     `ServerExitedBeforeHealthy` (exit 4) rather than waiting for `--health-timeout`.
            exit_immediately_bin = tmp_dir / "mock-fwe-exit"
            exit_immediately_bin.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
            exit_immediately_bin.chmod(exit_immediately_bin.stat().st_mode | stat.S_IXUSR)
            p_early_exit = subprocess.run(
                [
                    str(CANARY_SH),
                    "--fwe-bin",
                    str(exit_immediately_bin),
                    "--model",
                    str(tmp_dir / "dummy.gguf"),
                    "--port",
                    str(pick_free_port()),
                    "--golds",
                    str(gpath),
                    "--health-timeout",
                    "10",
                    "--min-free-mib",
                    "0",
                    "--out",
                    str(reused_out),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=15.0,
            )
            self.assertEqual(p_early_exit.returncode, 4)
            self.assertEqual(
                json.loads((reused_out / "result.json").read_text(encoding="utf-8"))["reason"],
                "ServerExitedBeforeHealthy",
            )

            # 4. `--snapshot-seed` refuses to overwrite or delete an existing destination or `.tmp`!
            seed_src = tmp_dir / "seed.snap"
            precious_dst = tmp_dir / "live.snap"
            precious_tmp = tmp_dir / "live.snap.tmp"
            seed_src.write_bytes(b"seed-bytes")
            precious_dst.write_bytes(b"PRECIOUS_LIVE")
            precious_tmp.write_bytes(b"PRECIOUS_TMP")
            p_snap_refuse = subprocess.run(
                [
                    str(CANARY_SH),
                    "--url",
                    "http://127.0.0.1:9",
                    "--health-timeout",
                    "1",
                    "--golds",
                    str(gpath),
                    "--snapshot-seed",
                    f"{seed_src}:{precious_dst}",
                    "--out",
                    str(tmp_dir / "out-snap-refuse"),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_snap_refuse.returncode, 4)
            self.assertEqual(precious_dst.read_bytes(), b"PRECIOUS_LIVE")
            self.assertEqual(precious_tmp.read_bytes(), b"PRECIOUS_TMP")

            # Dangling symlink at snapshot destination must also be refused and left intact!
            dangling_dst = tmp_dir / "dangling.snap"
            dangling_dst.symlink_to(tmp_dir / "nonexistent-target.snap")
            p_dangling = subprocess.run(
                [
                    str(CANARY_SH),
                    "--url",
                    "http://127.0.0.1:9",
                    "--health-timeout",
                    "1",
                    "--golds",
                    str(gpath),
                    "--snapshot-seed",
                    f"{seed_src}:{dangling_dst}",
                    "--out",
                    str(tmp_dir / "out-dangling"),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_dangling.returncode, 4)
            self.assertTrue(
                dangling_dst.is_symlink(),
                "pre-existing dangling symlink at snapshot destination must not be deleted",
            )

            # 5. Happy two-pass `--second-pass-args` bank-size invariance run + fresh snapshot cleanup
            #    (with pre-seeded stale `watchdog_killed.txt` & `result.json` to prove startup purge!),
            #    followed by a bank-size drift run that fails Pass 2 with exit 1 AND `Fail` verdict!
            fresh_dst = tmp_dir / "canary-copy.snap"
            lock_file = tmp_dir / "canary.lock"
            out_ok = tmp_dir / "out-ok"
            out_ok.mkdir()
            (out_ok / "watchdog_killed.txt").write_text("stale\n", encoding="utf-8")
            (out_ok / "result.json").write_text('{"result":"Fail","reason":"Stale"}\n', encoding="utf-8")
            t0 = time.monotonic()
            proc_ok = subprocess.run(
                [
                    str(CANARY_SH),
                    "--fwe-bin",
                    str(mock_bin),
                    "--model",
                    str(tmp_dir / "dummy.gguf"),
                    "--port",
                    str(pick_free_port()),
                    "--golds",
                    str(gpath),
                    "--snapshot-seed",
                    f"{seed_src}:{fresh_dst}",
                    "--second-pass-args",
                    "--expert-bank-mib 16384",
                    "--lock-file",
                    str(lock_file),
                    "--lock-timeout",
                    "5",
                    "--min-free-mib",
                    "1",
                    "--out",
                    str(out_ok),
                    "--",
                    "--expert-bank-mib",
                    "32768",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_ok.returncode, 0, proc_ok.stdout + proc_ok.stderr)
            self.assertLess(time.monotonic() - t0, 10.0)
            self.assertFalse(fresh_dst.exists())
            ok_verdict = json.loads((out_ok / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(ok_verdict["result"], "Pass")
            # 1 prompt * (1 solo + 2 concurrent + 1 churn) * 2 passes = 8 checks.
            self.assertEqual(ok_verdict["digestsChecked"], 8)

            # Bank-dependent output fails on `--second-pass-args` (`DigestMismatch`, exit 1).
            sha_b32, md5_b32 = digest_pair("MOCK_OUT_32768")
            bank_gold = tmp_dir / "bank-gold.json"
            bank_gold.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "order_id": "ieee-lane32@v1",
                        "weights": "1" * 32,
                        "prompts": [
                            {
                                "id": "mock-p1",
                                "endpoint": "/v1/completions",
                                "prompt": "test",
                                "max_tokens": 4,
                                "expected_tokens": 4,
                                "sha256": sha_b32,
                                "md5_10": md5_b32,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            p_bank_drift = subprocess.run(
                [
                    str(CANARY_SH),
                    "--fwe-bin",
                    str(mock_bin),
                    "--model",
                    str(tmp_dir / "dummy.gguf"),
                    "--port",
                    str(pick_free_port()),
                    "--golds",
                    str(bank_gold),
                    "--second-pass-args",
                    "--expert-bank-mib 16384",
                    "--min-free-mib",
                    "1",
                    "--out",
                    str(tmp_dir / "out-bank-drift"),
                    "--",
                    "--expert-bank-mib",
                    "32768",
                ],
                env=dict(env, MOCK_VARY_BY_BANK="1"),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_bank_drift.returncode, gate.EXIT_DIGEST_MISMATCH)
            drift_verdict = json.loads(
                (tmp_dir / "out-bank-drift" / "result.json").read_text(encoding="utf-8")
            )
            self.assertEqual(drift_verdict["result"], "Fail")
            self.assertEqual(drift_verdict["reason"], "DigestMismatch")
            self.assertIn("second-pass invariance failed", drift_verdict["report"])

            # 5b. `GateCrashed` handling (pass 1 and pass 2) AND post-gate watchdog override
            #     (even when `gate.py` wrote `"Pass"` and exited 0 just as the watchdog tripped,
            #     `canary-fwe.sh` must override `result.json` to `Fail`/`WatchdogKilled` AND exit 4!):
            crash_dir = tmp_dir / "crash-harness"
            crash_dir.mkdir()
            crash_sh = crash_dir / "canary-fwe.sh"
            shutil.copy2(CANARY_SH, crash_sh)
            crash_gate = crash_dir / "gate.py"
            crash_gate.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, pathlib, sys, time\n"
                "argv = sys.argv[1:]\n"
                "out_p = pathlib.Path(argv[argv.index('--out') + 1])\n"
                "mode = os.environ.get('CRASH_MODE', 'pass1')\n"
                "if mode == 'watchdog_after_pass':\n"
                "    out_p.write_text(json.dumps({'result':'Pass','orderId':'ieee-lane32@v1','digestsChecked':1,'prompts':[]}))\n"
                "    pathlib.Path(os.environ['FWE_CANARY_MEMINFO']).write_text('MemAvailable: 1048576 kB\\n')\n"
                "    wd_flag = out_p.parent / 'watchdog_killed.txt'\n"
                "    for _ in range(150):\n"
                "        if wd_flag.exists():\n"
                "            break\n"
                "        time.sleep(0.02)\n"
                "    sys.exit(0)\n"
                "if mode == 'pass2' and out_p.name == 'result.json':\n"
                "    out_p.write_text(json.dumps({'result':'Pass','orderId':'ieee-lane32@v1','digestsChecked':1,'prompts':[]}))\n"
                "    sys.exit(0)\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            crash_gate.chmod(crash_gate.stat().st_mode | stat.S_IXUSR)

            fake_meminfo = tmp_dir / "fake-meminfo"
            fake_meminfo.write_text("MemAvailable: 8388608 kB\n", encoding="utf-8")
            out_mid_wd = tmp_dir / "out-mid-wd"
            p_mid_wd = subprocess.run(
                [
                    str(crash_sh),
                    "--fwe-bin",
                    str(mock_bin),
                    "--model",
                    str(tmp_dir / "dummy.gguf"),
                    "--port",
                    str(pick_free_port()),
                    "--golds",
                    str(gpath),
                    "--min-free-mib",
                    "4096",
                    "--watchdog-interval",
                    "1",
                    "--out",
                    str(out_mid_wd),
                ],
                env=dict(
                    env,
                    CRASH_MODE="watchdog_after_pass",
                    FWE_CANARY_MEMINFO=str(fake_meminfo),
                ),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_mid_wd.returncode, 4, p_mid_wd.stdout + p_mid_wd.stderr)
            mid_wd_doc = json.loads((out_mid_wd / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(mid_wd_doc["result"], "Fail")
            self.assertEqual(mid_wd_doc["reason"], "WatchdogKilled")

            for crash_mode, extra_pass_flags in [
                ("pass1", []),
                ("pass2", ["--second-pass-args", "--expert-bank-mib 16384"]),
            ]:
                out_crash = tmp_dir / f"out-crash-{crash_mode}"
                out_crash.mkdir()
                (out_crash / "result.json").write_text(
                    '{"result":"Pass","digestsChecked":99}\n', encoding="utf-8"
                )
                p_crash = subprocess.run(
                    [
                        str(crash_sh),
                        "--fwe-bin",
                        str(mock_bin),
                        "--model",
                        str(tmp_dir / "dummy.gguf"),
                        "--port",
                        str(pick_free_port()),
                        "--golds",
                        str(gpath),
                        "--min-free-mib",
                        "0",
                        *extra_pass_flags,
                        "--out",
                        str(out_crash),
                    ],
                    env=dict(env, CRASH_MODE=crash_mode),
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=30.0,
                )
                self.assertEqual(p_crash.returncode, 4, f"{crash_mode}: {p_crash.stdout}{p_crash.stderr}")
                crash_doc = json.loads((out_crash / "result.json").read_text(encoding="utf-8"))
                self.assertEqual(crash_doc["result"], "Fail")
                self.assertEqual(crash_doc["reason"], "GateCrashed")

            # 6. Watchdog floor kills a SIGTERM-ignoring hung server via SIGKILL (`WatchdogKilled`,
            #    exit 4) in <10s without stalling 30s in health or SIGTERM teardown, leaving no orphan.
            wd_bin = tmp_dir / "mock-fwe-unstoppable"
            wd_bin.write_text(
                "#!/bin/sh\n"
                "trap '' TERM INT\n"
                'echo "$$" > "${MOCK_PID_FILE}"\n'
                "while :; do sleep 1; done\n",
                encoding="utf-8",
            )
            wd_bin.chmod(wd_bin.stat().st_mode | stat.S_IXUSR)
            wd_pid_file = tmp_dir / "wd-server.pid"
            out_wd = tmp_dir / "out-wd"
            t_wd = time.monotonic()
            proc_wd = subprocess.run(
                [
                    str(CANARY_SH),
                    "--fwe-bin",
                    str(wd_bin),
                    "--model",
                    str(tmp_dir / "dummy.gguf"),
                    "--port",
                    str(pick_free_port()),
                    "--golds",
                    str(gpath),
                    "--health-timeout",
                    "30",
                    "--min-free-mib",
                    "99999999",
                    "--out",
                    str(out_wd),
                ],
                env=dict(env, MOCK_PID_FILE=str(wd_pid_file)),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_wd.returncode, 4, proc_wd.stdout + proc_wd.stderr)
            self.assertLess(
                time.monotonic() - t_wd,
                10.0,
                "watchdog must SIGKILL the server directly without stalling 30s in health or SIGTERM cleanup",
            )
            self.assertEqual(
                json.loads((out_wd / "result.json").read_text(encoding="utf-8"))["reason"],
                "WatchdogKilled",
            )
            if wd_pid_file.exists():
                killed_pid = int(wd_pid_file.read_text(encoding="utf-8").strip())
                with self.assertRaises(ProcessLookupError):
                    os.kill(killed_pid, 0)

            def _new_session_default_sigint() -> None:
                os.setsid()
                signal.signal(signal.SIGINT, signal.SIG_DFL)

            # 7. `SIGTERM` sent to `canary-fwe.sh` during health wait aborts immediately (exit 143)
            #    instead of continuing to poll until `--health-timeout 30`!
            sig_out = tmp_dir / "out-sigterm"
            sig_pid_file = tmp_dir / "sig-server.pid"
            t_sig = time.monotonic()
            child = subprocess.Popen(
                [
                    str(CANARY_SH),
                    "--fwe-bin",
                    str(mock_bin),
                    "--model",
                    str(tmp_dir / "dummy.gguf"),
                    "--port",
                    str(pick_free_port()),
                    "--golds",
                    str(gpath),
                    "--health-timeout",
                    "30",
                    "--min-free-mib",
                    "0",
                    "--out",
                    str(sig_out),
                ],
                env=dict(env, MOCK_NEVER_HEALTHY="1", MOCK_PID_FILE=str(sig_pid_file)),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                preexec_fn=_new_session_default_sigint,
            )
            try:
                for _ in range(50):
                    if sig_pid_file.exists():
                        break
                    time.sleep(0.05)
                child.send_signal(signal.SIGTERM)
                child.communicate(timeout=10.0)
            finally:
                if child.poll() is None:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except OSError:
                        child.kill()
                child.communicate()
            self.assertEqual(child.returncode, 143)
            self.assertLess(time.monotonic() - t_sig, 8.0)
            self.assertEqual(
                json.loads((sig_out / "result.json").read_text(encoding="utf-8"))["reason"],
                "AbortedBySignal",
            )

            # 7b. `SIGINT` sent while `gate.py` is actively blocked in an inference POST kills
            #     `gate.py` and the server immediately (exit 130, <5s, `AbortedBySignal`)!
            #     Reset `SIGINT` to `SIG_DFL` in `preexec_fn` so non-interactive `&` test wrappers
            #     (which set `SIGINT=SIG_IGN` per POSIX) do not block bash from trapping `INT`.
            sigint_out = tmp_dir / "out-sigint-gate"
            post_started = tmp_dir / "gate-post-started"
            t_int = time.monotonic()
            child_int = subprocess.Popen(
                [
                    str(CANARY_SH),
                    "--fwe-bin",
                    str(mock_bin),
                    "--model",
                    str(tmp_dir / "dummy.gguf"),
                    "--port",
                    str(pick_free_port()),
                    "--golds",
                    str(gpath),
                    "--min-free-mib",
                    "0",
                    "--out",
                    str(sigint_out),
                ],
                env=dict(
                    env,
                    MOCK_POST_STARTED_FILE=str(post_started),
                    MOCK_POST_SLEEP_SEC="30",
                ),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                preexec_fn=_new_session_default_sigint,
            )
            try:
                for _ in range(100):
                    if post_started.exists():
                        break
                    time.sleep(0.05)
                self.assertTrue(post_started.exists(), "gate.py must have started POST before SIGINT")
                child_int.send_signal(signal.SIGINT)
                child_int.communicate(timeout=8.0)
            finally:
                if child_int.poll() is None:
                    try:
                        os.killpg(child_int.pid, signal.SIGKILL)
                    except OSError:
                        child_int.kill()
                child_int.communicate()
            self.assertEqual(child_int.returncode, 130)
            self.assertLess(time.monotonic() - t_int, 6.0)
            self.assertEqual(
                json.loads((sigint_out / "result.json").read_text(encoding="utf-8"))["reason"],
                "AbortedBySignal",
            )

            # 8. `--image` mode with a sudo-simulating mock `docker` CLI that strips caller env vars:
            #    verifies secret never appears in `docker` argv and arrives via `0600` `--env-file`!
            mock_docker = tmp_dir / "mock-sudo-docker"
            docker_state_dir = tmp_dir / "docker-state"
            docker_state_dir.mkdir()
            mock_docker.write_text(
                f"""#!/usr/bin/env python3
import os, pathlib, signal, subprocess, sys

state_dir = pathlib.Path({str(docker_state_dir)!r})
mock_fwe = {str(mock_bin)!r}
argv = sys.argv[1:]

# Assert the secret value NEVER appears anywhere in docker's command-line arguments!
for tok in argv:
    if "sudo-safe-secret" in tok:
        sys.stderr.write("SECRET LEAKED IN DOCKER ARGV\\n")
        sys.exit(99)

cmd = argv[0]
if cmd == "rm":
    pid_f = state_dir / "pid"
    if pid_f.exists():
        try:
            os.kill(int(pid_f.read_text()), signal.SIGTERM)
        except OSError:
            pass
        pid_f.unlink(missing_ok=True)
    sys.exit(0)
if cmd == "logs":
    log_f = state_dir / "log"
    if log_f.exists():
        sys.stdout.write(log_f.read_text())
    sys.exit(0)
if cmd == "inspect":
    pid_f = state_dir / "pid"
    running = False
    if pid_f.exists():
        try:
            os.kill(int(pid_f.read_text()), 0)
            running = True
        except OSError:
            running = False
    print("true" if running else "false")
    sys.exit(0)
if cmd == "run":
    # Simulate `sudo` having stripped `FWE_API_KEY` from the environment: read ONLY `--env-file`!
    clean_env = {{"PATH": os.environ.get("PATH", "/usr/bin:/bin")}}
    ef_idx = argv.index("--env-file")
    ef_path = pathlib.Path(argv[ef_idx + 1])
    (state_dir / "last_env_file").write_text(str(ef_path))
    mode = ef_path.stat().st_mode & 0o777
    assert mode == 0o600, f"env-file mode {{oct(mode)}} != 0o600"
    if os.environ.get("MOCK_DOCKER_FAIL_RUN") == "1":
        sys.stderr.write("injected docker run failure\\n")
        sys.exit(1)
    for line in ef_path.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            clean_env[k] = v
    p_idx = argv.index("-p")
    host_port = argv[p_idx + 1].split(":")[1]
    img_idx = argv.index("example/fwe:test")
    serve_args = list(argv[img_idx + 1:])
    serve_args[serve_args.index("--port") + 1] = host_port
    log_fh = (state_dir / "log").open("w")
    proc = subprocess.Popen([mock_fwe, *serve_args], env=clean_env, stdout=log_fh, stderr=log_fh)
    (state_dir / "pid").write_text(str(proc.pid))
    print("mock-container-id")
    sys.exit(0)
sys.exit(1)
""",
                encoding="utf-8",
            )
            mock_docker.chmod(mock_docker.stat().st_mode | stat.S_IXUSR)

            custom_tmpdir = tmp_dir / "private-tmp"
            custom_tmpdir.mkdir()
            img_env = os.environ.copy()
            img_env["FWE_API_KEY"] = "sudo-safe-secret"
            img_env["TMPDIR"] = str(custom_tmpdir)
            out_img = tmp_dir / "out-img"
            p_img = subprocess.run(
                [
                    str(CANARY_SH),
                    "--image",
                    "example/fwe:test",
                    "--docker-cmd",
                    str(mock_docker),
                    "--model",
                    "/models/m.gguf",
                    "--port",
                    str(pick_free_port()),
                    "--golds",
                    str(gpath),
                    "--min-free-mib",
                    "1",
                    "--out",
                    str(out_img),
                ],
                env=img_env,
                capture_output=True,
                text=True,
                check=False,
                timeout=30.0,
            )
            self.assertEqual(p_img.returncode, 0, p_img.stdout + p_img.stderr)
            self.assertIn("CANARY-DONE", p_img.stdout)
            recorded_ef = Path((docker_state_dir / "last_env_file").read_text(encoding="utf-8"))
            self.assertEqual(
                recorded_ef.parent,
                custom_tmpdir,
                "temporary docker env-file must live under $TMPDIR rather than inside --out",
            )
            self.assertFalse(recorded_ef.exists(), "env-file must be deleted after docker run")

            # Also verify `0600` env-file is removed immediately when `docker run` fails!
            out_img_fail = tmp_dir / "out-img-fail"
            p_img_fail = subprocess.run(
                [
                    str(CANARY_SH),
                    "--image",
                    "example/fwe:test",
                    "--docker-cmd",
                    str(mock_docker),
                    "--model",
                    "/models/m.gguf",
                    "--port",
                    str(pick_free_port()),
                    "--golds",
                    str(gpath),
                    "--min-free-mib",
                    "0",
                    "--out",
                    str(out_img_fail),
                ],
                env=dict(img_env, MOCK_DOCKER_FAIL_RUN="1"),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_img_fail.returncode, 4)
            self.assertEqual(
                json.loads((out_img_fail / "result.json").read_text(encoding="utf-8"))["reason"],
                "ContainerStartFailed",
            )
            failed_ef = Path((docker_state_dir / "last_env_file").read_text(encoding="utf-8"))
            self.assertFalse(
                failed_ef.exists(),
                "env-file must be deleted even when `docker run` fails",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
