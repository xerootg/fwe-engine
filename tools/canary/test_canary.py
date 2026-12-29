#!/usr/bin/env python3
"""Self-contained unit and HTTP integration tests for `tools/canary/{gate.py,canary-fwe.sh}`."""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
GATE_PY = HERE / "gate.py"
CANARY_SH = HERE / "canary-fwe.sh"
PROMPT_SUITE = HERE / "prompt_suite.json"

sys.path.insert(0, str(HERE))
import gate  # noqa: E402


def digest_pair(text: str) -> tuple[str, str]:
    raw = text.encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), hashlib.md5(raw).hexdigest()[:10]


class MockFweState:
    def __init__(
        self,
        *,
        api_keys: set[str] | None = None,
        order_id: str | None = "cuda-mmvq-fourwarp-fastmath@028082ef8",
        signals_order_id: str | None | object = ...,
        weights: str = "9f34c8d21b7e0a559f34c8d21b7e0a55",
        total_slots: int = 2,
        draining: bool = False,
        diverge_under_concurrency: bool = False,
        diverge_after_churn: bool = False,
    ) -> None:
        self.api_keys = {"primary-secret-key", "secondary-class-key"} if api_keys is None else api_keys
        self.order_id = order_id
        self.signals_order_id = order_id if signals_order_id is ... else signals_order_id
        self.weights = weights
        self.total_slots = total_slots
        self.draining = draining
        self.diverge_under_concurrency = diverge_under_concurrency
        self.diverge_after_churn = diverge_after_churn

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

        def _authorized(self) -> bool:
            if not state.api_keys:
                return True
            auth = self.headers.get("Authorization", "")
            if auth.startswith("Bearer "):
                return auth[len("Bearer ") :] in state.api_keys
            return False

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            if not self._authorized():
                self._send_json(
                    401,
                    {"error": {"message": "invalid or missing API key", "type": "authentication_error"}},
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
                self._send_json(
                    200,
                    {
                        "schema_version": 5,
                        "model": {
                            "id": "mock-model",
                            "weights": state.weights,
                            "order_id": state.signals_order_id,
                        },
                        "draining": state.draining,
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
            if not self._authorized():
                self._send_json(401, {"error": {"message": "unauthorized"}})
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))

            with state.lock:
                state.completion_calls += 1
                state.in_flight += 1
                if state.in_flight > state.peak_in_flight:
                    state.peak_in_flight = state.in_flight
                concurrent_now = state.in_flight

            try:
                # Hold briefly so barrier-synchronized concurrent calls overlap in flight.
                threading.Event().wait(0.03)
                with state.lock:
                    concurrent_now = max(concurrent_now, state.in_flight)

                max_tok = int(payload.get("max_tokens", 16))
                if path == "/v1/completions":
                    prompt = payload.get("prompt", "")
                    if prompt.startswith("Slot churn state-eviction probe #"):
                        with state.lock:
                            state.churn_calls += 1
                    answer = f"RAW[{hashlib.sha256(prompt.encode('utf-8')).hexdigest()[:16]}:{max_tok}]"
                    if state.diverge_under_concurrency and concurrent_now > 1:
                        answer += ":BATCH_DRIFT"
                    if state.diverge_after_churn and state.churn_calls > 0 and not prompt.startswith(
                        "Slot churn"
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
                    answer = f"CHAT[{hashlib.sha256(msgs_raw.encode('utf-8')).hexdigest()[:16]}:{max_tok}]"
                    self._send_json(
                        200,
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": answer},
                                    "finish_reason": "stop",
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
                    answer = f"ANTH[{hashlib.sha256(msgs_raw.encode('utf-8')).hexdigest()[:16]}:{max_tok}]"
                    self._send_json(
                        200,
                        {
                            "id": "msg_mock",
                            "type": "message",
                            "role": "assistant",
                            "content": [
                                {"type": "thinking", "thinking": "plan", "signature": ""},
                                {"type": "text", "text": answer},
                            ],
                            "stop_reason": "end_turn",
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
    def test_capture_then_pass_json_and_configmap_dir_including_anthropic(self) -> None:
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
                        "--api-key",
                        "primary-secret-key",
                        "--secondary-api-key",
                        "secondary-class-key",
                    ]
                )
                self.assertEqual(rc_cap, 0)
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
                proc = subprocess.run(
                    [
                        str(CANARY_SH),
                        "--url",
                        url,
                        "--golds",
                        str(cm_dir),
                        "--expect-order-id",
                        "cuda-mmvq-fourwarp-fastmath@028082ef8",
                        "--model-file",
                        str(model_blob),
                        "--secondary-api-key",
                        "secondary-class-key",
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
                # 4 solo + 4 concurrent + 1 post-churn = 9 verified digests.
                self.assertEqual(verdict["digestsChecked"], 9)
                self.assertGreaterEqual(state.peak_in_flight, 2)
                self.assertGreaterEqual(state.churn_calls, 2)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_order_id_mismatch_refuses_before_any_prompt_comparison(self) -> None:
        state = MockFweState(order_id="ieee-lane32@v1")
        httpd, url = start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                golds = {
                    "schema_version": 1,
                    "order_id": "cuda-mmvq-fourwarp-fastmath@028082ef8",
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
                self.assertEqual(state.completion_calls, 0, "order mismatch must send zero prompts")
                verdict = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(verdict["result"], "Fail")
                self.assertEqual(verdict["reason"], "OrderMismatch")
                self.assertEqual(verdict["digestsChecked"], 0)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_null_order_id_rejected_by_default_and_gated_in_dry_run_mode(self) -> None:
        state = MockFweState(order_id=None)
        httpd, url = start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                cap_path = tmp_dir / "dry-golds.json"
                # Without `--allow-untracked-order`, capturing or checking against `null` fails with exit 2.
                rc_no_flag = gate.main(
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
                )
                self.assertEqual(rc_no_flag, gate.EXIT_IDENTITY_MISMATCH)
                self.assertEqual(state.completion_calls, 0)

                # With `--allow-untracked-order`, dry-run capture + check succeed when both are `null`.
                rc_cap = gate.main(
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
                )
                self.assertEqual(rc_cap, 0)
                rc_ok = gate.main(
                    [
                        "--url",
                        url,
                        "--golds",
                        str(cap_path),
                        "--allow-untracked-order",
                        "--api-key",
                        "primary-secret-key",
                    ]
                )
                self.assertEqual(rc_ok, 0)

                # Even with `--allow-untracked-order`, a non-null gold order_id against `null` fails!
                mismatch_doc = json.loads(cap_path.read_text(encoding="utf-8"))
                mismatch_doc["order_id"] = "ggml-cpu-neon@028082ef8"
                bad_order_path = tmp_dir / "mismatch.json"
                bad_order_path.write_text(json.dumps(mismatch_doc), encoding="utf-8")
                calls_before = state.completion_calls
                rc_mismatch = gate.main(
                    [
                        "--url",
                        url,
                        "--golds",
                        str(bad_order_path),
                        "--allow-untracked-order",
                        "--api-key",
                        "primary-secret-key",
                    ]
                )
                self.assertEqual(rc_mismatch, gate.EXIT_IDENTITY_MISMATCH)
                self.assertEqual(state.completion_calls, calls_before)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_wrong_digest_concurrent_drift_and_churn_drift_exit_nonzero(self) -> None:
        # 1. Deliberately wrong sha256 in gold file -> exit 1 (`DigestMismatch`).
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

        # 2. Batch-invariance drift (solo matches gold, 2-way concurrent batch diverges) -> exit 1.
        conc_state = MockFweState(diverge_under_concurrency=True)
        httpd_c, url_c = start_mock_server(conc_state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                gpath = tmp_dir / "golds.json"
                gate.main(
                    [
                        "--url",
                        url_c,
                        "--golds",
                        str(PROMPT_SUITE),
                        "--capture-out",
                        str(gpath),
                        "--api-key",
                        "primary-secret-key",
                    ]
                )
                rc_conc = gate.main(
                    ["--url", url_c, "--golds", str(gpath), "--api-key", "primary-secret-key"]
                )
                self.assertEqual(rc_conc, gate.EXIT_DIGEST_MISMATCH)
        finally:
            httpd_c.shutdown()
            httpd_c.server_close()

        # 3. Late-state-read / slot-churn drift (solo & concurrent match, post-churn diverges) -> exit 1.
        churn_state = MockFweState(diverge_after_churn=True)
        httpd_s, url_s = start_mock_server(churn_state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                gpath = tmp_dir / "golds.json"
                gate.main(
                    [
                        "--url",
                        url_s,
                        "--golds",
                        str(PROMPT_SUITE),
                        "--capture-out",
                        str(gpath),
                        "--api-key",
                        "primary-secret-key",
                    ]
                )
                rc_churn = gate.main(
                    ["--url", url_s, "--golds", str(gpath), "--api-key", "primary-secret-key"]
                )
                self.assertEqual(rc_churn, gate.EXIT_DIGEST_MISMATCH)
        finally:
            httpd_s.shutdown()
            httpd_s.server_close()

    def test_dropped_auth_props_signals_disagreement_and_duplicate_keys_rejected(self) -> None:
        # 1. Server accidentally started open (`api_keys=set()`), so unauthenticated `/props` returns 200.
        open_state = MockFweState(api_keys=set())
        httpd_o, url_o = start_mock_server(open_state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                gpath = Path(tmp) / "golds.json"
                gpath.write_text(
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
                                    "sha256": "a" * 64,
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                rc_auth = gate.main(
                    ["--url", url_o, "--golds", str(gpath), "--api-key", "expected-secret"]
                )
                self.assertEqual(rc_auth, gate.EXIT_AUTH_FAILED)
                self.assertEqual(open_state.completion_calls, 0)
        finally:
            httpd_o.shutdown()
            httpd_o.server_close()

        # 2. `/props.order_id` disagrees with `/fwe/v1/signals.model.order_id` -> exit 2.
        dis_state = MockFweState(
            order_id="cuda-mmvq-fourwarp-fastmath@028082ef8",
            signals_order_id="ieee-lane32@v1",
        )
        httpd_d, url_d = start_mock_server(dis_state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                gpath = Path(tmp) / "golds.json"
                gpath.write_text(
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
                                    "sha256": "a" * 64,
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                rc_dis = gate.main(
                    ["--url", url_d, "--golds", str(gpath), "--api-key", "primary-secret-key"]
                )
                self.assertEqual(rc_dis, gate.EXIT_IDENTITY_MISMATCH)
                self.assertEqual(dis_state.completion_calls, 0)
        finally:
            httpd_d.shutdown()
            httpd_d.server_close()

        # 3. Duplicate JSON keys in gold table -> exit 4 (`InvalidGoldTable`).
        with tempfile.TemporaryDirectory() as tmp:
            dup_path = Path(tmp) / "dup.json"
            dup_path.write_text(
                '{"schema_version":1,"order_id":"ieee-lane32@v1","order_id":"ggml-cpu-neon@028082ef8","prompts":[]}',
                encoding="utf-8",
            )
            rc_dup = gate.main(
                ["--url", "http://127.0.0.1:9", "--golds", str(dup_path), "--no-auth"]
            )
            self.assertEqual(rc_dup, gate.EXIT_RUNTIME_ERROR)

    def test_canary_fwe_sh_local_binary_lifecycle_snapshot_cleanup_and_watchdog_kill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mock_bin = tmp_dir / "mock-fwe"
            mock_bin.write_text(
                """#!/usr/bin/env python3
import hashlib, http.server, json, os, signal, sys

args = sys.argv[1:]
assert args[0] == "serve", args
port = int(args[args.index("--port") + 1])
key_env = args[args.index("--api-key-env") + 1]
expected_key = os.environ[key_env]
answer = "MOCK_BIN_DETERMINISTIC_OUTPUT"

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
            return self._json(200, {"status": "ok"})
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

            # Pick an unused ephemeral port dynamically.
            import socket

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", 0))
                free_port = s.getsockname()[1]

            seed_src = tmp_dir / "seed.k3sn"
            seed_dst = tmp_dir / "active.k3sn"
            seed_src.write_bytes(b"snapshot-seed")
            lock_file = tmp_dir / "window.lock"
            out_ok = tmp_dir / "out-ok"

            t0_bin = __import__("time").monotonic()
            proc_ok = subprocess.run(
                [
                    str(CANARY_SH),
                    "--fwe-bin",
                    str(mock_bin),
                    "--model",
                    str(tmp_dir / "dummy.gguf"),
                    "--port",
                    str(free_port),
                    "--golds",
                    str(gpath),
                    "--api-key",
                    "bin-secret",
                    "--snapshot-seed",
                    f"{seed_src}:{seed_dst}",
                    "--lock-file",
                    str(lock_file),
                    "--min-free-mib",
                    "1",
                    "--out",
                    str(out_ok),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            elapsed_bin = __import__("time").monotonic() - t0_bin
            self.assertEqual(proc_ok.returncode, 0, proc_ok.stdout + proc_ok.stderr)
            self.assertLess(
                elapsed_bin,
                10.0,
                f"canary-fwe.sh --fwe-bin teardown must terminate promptly via SIGTERM without stalling 30s on POSIX SIG_IGN SIGINT (took {elapsed_bin:.2f}s)",
            )
            self.assertIn("CANARY-DONE", proc_ok.stdout)
            self.assertFalse(seed_dst.exists(), "temporary snapshot copy must be cleaned up on exit")

            # Watchdog floor higher than total system RAM forces an immediate watchdog kill (exit 4).
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", 0))
                wd_port = s.getsockname()[1]
            out_wd = tmp_dir / "out-wd"
            proc_wd = subprocess.run(
                [
                    str(CANARY_SH),
                    "--fwe-bin",
                    str(mock_bin),
                    "--model",
                    str(tmp_dir / "dummy.gguf"),
                    "--port",
                    str(wd_port),
                    "--golds",
                    str(gpath),
                    "--api-key",
                    "bin-secret",
                    "--min-free-mib",
                    "99999999",
                    "--out",
                    str(out_wd),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_wd.returncode, 4, proc_wd.stdout + proc_wd.stderr)
            self.assertIn("CANARY-FAILED", proc_wd.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
