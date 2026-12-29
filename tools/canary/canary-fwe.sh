#!/usr/bin/env bash
# Parameterized canary harness for `fwe serve` (standalone endpoint, local binary, or container).
#
# Zero hostnames, addresses, or deployment paths are hard-coded here; gold tables and paths come
# exclusively from CLI flags or environment variables.
#
# Target modes (pick exactly one):
#   1. Existing server endpoint (e.g. Kubernetes Service inside an operator canary Job):
#        canary-fwe.sh --url http://127.0.0.1:8080 --golds /golds --out /tmp/canary-out
#   2. Local `fwe serve` process + MemAvailable watchdog (+ optional second-pass bank-size check):
#        canary-fwe.sh --fwe-bin ./target/release/fwe --model /path/to/model.gguf \
#          --golds /path/to/golds.json --out /tmp/canary-out -- --parallel 2 --threads 16
#   3. Containerized `fwe serve` + MemAvailable watchdog:
#        canary-fwe.sh --image ghcr.io/xerootg/fwe-engine:latest --model /models/model.gguf \
#          --mount /host/models:/models:ro --golds /path/to/golds.json --out /tmp/canary-out \
#          -- --parallel 5 --max-seq-len 204800

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/gate.py" ]]; then
  GATE_PY="${SCRIPT_DIR}/gate.py"
elif [[ -f "/usr/local/share/fwe-canary/gate.py" ]]; then
  GATE_PY="/usr/local/share/fwe-canary/gate.py"
else
  echo "canary-fwe.sh: cannot locate gate.py" >&2
  exit 4
fi

usage() {
  cat <<'EOF'
Usage:
  canary-fwe.sh --url <HTTP_URL> --golds <PATH_OR_DIR> [options]
  canary-fwe.sh --fwe-bin <FWE_BIN> --model <MODEL_PATH> --golds <PATH_OR_DIR> [options] [-- <EXTRA_SERVE_ARGS...>]
  canary-fwe.sh --image <IMAGE> --model <CONTAINER_MODEL_PATH> --golds <PATH_OR_DIR> [options] [-- <EXTRA_SERVE_ARGS...>]

Required:
  --golds <PATH_OR_DIR>          Gold JSON file or mounted gold ConfigMap directory

Target selection (exactly one):
  --url <HTTP_URL>               Run against an already-running `fwe serve` HTTP endpoint
  --fwe-bin <PATH>               Start a local `fwe serve` binary for the canary window
  --image <IMAGE>                Start a containerized `fwe serve` for the canary window

Server / container launch options (for `--fwe-bin` and `--image`):
  --model <PATH>                 Model shard or `.fwe` bundle path (host path or in-container path)
  --port <PORT>                  Host loopback port to bind and probe (default: 18100)
  --container-port <PORT>        In-container HTTP port for `--image` (default: 8080)
  --container-name <NAME>        Container name for `--image` (default: fwe-canary-<pid>)
  --docker-cmd <CMD>             Docker CLI command, e.g. "docker" or "sudo -n docker" (default: docker)
  --pull                         Pull `--image` before starting the container
  --gpu-args <ARGS>              Accelerator flags for `docker run` (e.g. "--gpus all")
  --mount <HOST:CONT[:MODE]>     Volume mount for `--image` (repeatable)
  --env <KEY=VAL>                Environment variable for `--image` or `--fwe-bin` (repeatable)
  --snapshot-seed <SRC:DST>      Copy snapshot seed SRC to non-existent DST before start and remove DST on exit
  --snapshot-seed-src <SRC>      Explicit snapshot seed source path (paired with `--snapshot-seed-dst`)
  --snapshot-seed-dst <DST>      Explicit snapshot seed destination path (refuses if DST or DST.tmp exists)
  --second-pass-args <ARGS>      Restart `--fwe-bin` / `--image` with extra args (e.g. a second bank size) and re-verify identical golds
  --lock-file <PATH>             Acquire exclusive `flock` on PATH for the full canary window
  --lock-timeout <SEC>           Optional `flock -w` timeout in seconds (default: wait indefinitely)
  --min-free-mib <MIB>           Host MemAvailable watchdog floor in MiB; 0 disables (default: 3072)
  --watchdog-interval <SEC>      Watchdog poll interval in seconds (default: 1)

Health & gate options:
  --out <DIR>                    Artifact output directory (default: fresh directory under $TMPDIR)
  --health-timeout <SEC>         Seconds to wait for `/health` readiness (default: 480)
  --api-key <KEY>                Bearer API key (prefer `--api-key-env` to avoid placing secrets in argv)
  --api-key-env <VAR>            Env var holding Bearer API key (default: FWE_API_KEY)
  --secondary-api-key <KEY>      Optional secondary client-class API key to verify
  --secondary-api-key-env <VAR>  Env var holding optional secondary client-class API key
  --no-auth                      Run without API-key authentication
  --expect-order-id <ORDER_ID>   Expected arithmetic `order_id`
  --expect-weights <HEX32>       Expected 32-hex sampled `weights` digest
  --model-file <HOST_PATH>       Optional host primary GGUF file to verify `model_sha256` against
  --allow-untracked-order        Allow `order_id: null` (dry runs on split-compute or x86 CPU only)
  --capture-out <PATH>           Capture deterministic golds to PATH instead of gating
  --concurrency <N>              Concurrent batch-invariance width (default: 2)
  --skip-concurrent              Skip concurrent batch-invariance leg
  --skip-churn                   Skip slot-churn leg
  --timeout <SEC>                Per-request HTTP timeout in seconds (default: 600)
  -h, --help                     Show this help text and exit
EOF
}

init_and_purge_out_dir() {
  local dir="$1"
  mkdir -p "${dir}" 2>/dev/null || {
    echo "canary-fwe.sh: failed to create output directory: ${dir}" >&2
    exit 4
  }
  rm -f \
    "${dir}/result.json" \
    "${dir}/result-pass2.json" \
    "${dir}/result.txt" \
    "${dir}/watchdog_killed.txt" \
    "${dir}/lowmem.txt" \
    "${dir}/server.log" \
    "${dir}/server-pass2.log" \
    "${dir}/run.txt" \
    "${dir}/pull.txt" 2>/dev/null || {
    echo "canary-fwe.sh: failed to purge stale artifacts in output directory: ${dir}" >&2
    exit 4
  }
  if ! ( : > "${dir}/result.txt" ) 2>/dev/null; then
    echo "canary-fwe.sh: output directory is not writable: ${dir}" >&2
    exit 4
  fi
}

write_shell_fail_json() {
  local target_dir="$1"
  local reason="$2"
  local msg="$3"
  python3 - "${target_dir}/result.json" "${reason}" "${msg}" "${EXPECT_ORDER_ID-}" <<'PY'
import datetime as dt, json, pathlib, sys
out_path, reason, msg, exp_order = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] or None
doc = {
    "result": "Fail",
    "reason": reason,
    "orderId": None,
    "expectedOrderId": exp_order,
    "weights": None,
    "digestsChecked": 0,
    "at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "report": f"{reason}: {msg}",
    "prompts": [],
    "errors": [msg],
}
pathlib.Path(out_path).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
PY
}

PRESCAN_OUT_DIR=""
_argv=("$@")
_i=0
while (( _i < ${#_argv[@]} )); do
  _tok="${_argv[_i]}"
  if [[ "${_tok}" == "--" ]]; then
    break
  elif [[ "${_tok}" == "-h" || "${_tok}" == "--help" ]]; then
    usage
    exit 0
  elif [[ "${_tok}" == "--out" ]]; then
    if (( _i + 1 < ${#_argv[@]} )) && [[ -n "${_argv[_i + 1]}" && "${_argv[_i + 1]}" != "--" ]]; then
      PRESCAN_OUT_DIR="${_argv[_i + 1]}"
    fi
    _i=$((_i + 2))
    continue
  elif [[ "${_tok}" == --out=* ]]; then
    _val="${_tok#--out=}"
    if [[ -n "${_val}" ]]; then
      PRESCAN_OUT_DIR="${_val}"
    fi
  fi
  _i=$((_i + 1))
done
unset _argv _i _tok _val

die_arg() {
  local msg="$1"
  local code="${2:-4}"
  local reason="${3:-InvalidArguments}"
  echo "canary-fwe.sh: ${msg}" >&2
  local eff_out="${OUT_DIR:-${PRESCAN_OUT_DIR}}"
  if [[ -n "${eff_out}" ]]; then
    init_and_purge_out_dir "${eff_out}"
    echo "${msg}" >> "${eff_out}/result.txt" || true
    echo "CANARY-FAILED (exit ${code})" >> "${eff_out}/result.txt" || true
    write_shell_fail_json "${eff_out}" "${reason}" "${msg}" || true
  fi
  exit "${code}"
}

require_val() {
  local flag="$1"
  local rem="$2"
  local val="${3-}"
  if [[ "${rem}" -lt 2 || -z "${val}" ]]; then
    die_arg "${flag} requires a non-empty value"
  fi
}

require_uint() {
  local flag="$1"
  local val="$2"
  if [[ ! "${val}" =~ ^(0|[1-9][0-9]{0,8})$ ]]; then
    die_arg "${flag} must be a base-10 integer in 0..999999999 (no leading zeros), got: ${val}"
  fi
}

require_pos_int() {
  local flag="$1"
  local val="$2"
  if [[ ! "${val}" =~ ^[1-9][0-9]{0,8}$ ]]; then
    die_arg "${flag} must be a base-10 integer in 1..999999999 (no leading zeros), got: ${val}"
  fi
}

TARGET_URL=""
FWE_BIN=""
IMAGE=""
MODEL_PATH=""
GOLDS_PATH=""
OUT_DIR=""
PORT="18100"
CONTAINER_PORT="8080"
CONTAINER_NAME="fwe-canary-$$"
DOCKER_CMD="docker"
PULL_IMAGE=0
GPU_ARGS=""
LOCK_FILE=""
LOCK_TIMEOUT=""
SNAPSHOT_SEED=""
SNAP_SRC=""
SNAP_DST=""
SECOND_PASS_ARGS=""
MIN_FREE_MIB="3072"
WATCHDOG_INTERVAL="1"
HEALTH_TIMEOUT="480"
API_KEY=""
API_KEY_ENV=""
SECONDARY_API_KEY=""
SECONDARY_API_KEY_ENV=""
NO_AUTH=0
EXPECT_ORDER_ID=""
EXPECT_WEIGHTS=""
MODEL_FILE=""
ALLOW_UNTRACKED_ORDER=0
CAPTURE_OUT=""
CONCURRENCY="2"
SKIP_CONCURRENT=0
SKIP_CHURN=0
REQ_TIMEOUT="600"

declare -a MOUNTS=()
declare -a ENVS=()
declare -a EXTRA_SERVE_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --url)
      require_val "$1" "$#" "${2-}"
      TARGET_URL="$2"
      shift 2
      ;;
    --fwe-bin)
      require_val "$1" "$#" "${2-}"
      FWE_BIN="$2"
      shift 2
      ;;
    --image)
      require_val "$1" "$#" "${2-}"
      IMAGE="$2"
      shift 2
      ;;
    --model)
      require_val "$1" "$#" "${2-}"
      MODEL_PATH="$2"
      shift 2
      ;;
    --golds)
      require_val "$1" "$#" "${2-}"
      GOLDS_PATH="$2"
      shift 2
      ;;
    --out)
      require_val "$1" "$#" "${2-}"
      OUT_DIR="$2"
      shift 2
      ;;
    --out=*)
      OUT_DIR="${1#--out=}"
      if [[ -z "${OUT_DIR}" ]]; then
        die_arg "--out requires a non-empty value"
      fi
      shift
      ;;
    --port)
      require_val "$1" "$#" "${2-}"
      PORT="$2"
      shift 2
      ;;
    --container-port)
      require_val "$1" "$#" "${2-}"
      CONTAINER_PORT="$2"
      shift 2
      ;;
    --container-name)
      require_val "$1" "$#" "${2-}"
      CONTAINER_NAME="$2"
      shift 2
      ;;
    --docker-cmd)
      require_val "$1" "$#" "${2-}"
      DOCKER_CMD="$2"
      shift 2
      ;;
    --pull)
      PULL_IMAGE=1
      shift
      ;;
    --gpu-args)
      require_val "$1" "$#" "${2-}"
      GPU_ARGS="$2"
      shift 2
      ;;
    --mount)
      require_val "$1" "$#" "${2-}"
      MOUNTS+=("$2")
      shift 2
      ;;
    --env)
      require_val "$1" "$#" "${2-}"
      ENVS+=("$2")
      shift 2
      ;;
    --snapshot-seed)
      require_val "$1" "$#" "${2-}"
      SNAPSHOT_SEED="$2"
      shift 2
      ;;
    --snapshot-seed-src)
      require_val "$1" "$#" "${2-}"
      SNAP_SRC="$2"
      shift 2
      ;;
    --snapshot-seed-dst)
      require_val "$1" "$#" "${2-}"
      SNAP_DST="$2"
      shift 2
      ;;
    --second-pass-args)
      require_val "$1" "$#" "${2-}"
      SECOND_PASS_ARGS="$2"
      shift 2
      ;;
    --lock-file)
      require_val "$1" "$#" "${2-}"
      LOCK_FILE="$2"
      shift 2
      ;;
    --lock-timeout)
      require_val "$1" "$#" "${2-}"
      LOCK_TIMEOUT="$2"
      shift 2
      ;;
    --min-free-mib)
      require_val "$1" "$#" "${2-}"
      MIN_FREE_MIB="$2"
      shift 2
      ;;
    --watchdog-interval)
      require_val "$1" "$#" "${2-}"
      WATCHDOG_INTERVAL="$2"
      shift 2
      ;;
    --health-timeout)
      require_val "$1" "$#" "${2-}"
      HEALTH_TIMEOUT="$2"
      shift 2
      ;;
    --api-key)
      require_val "$1" "$#" "${2-}"
      API_KEY="$2"
      shift 2
      ;;
    --api-key-env)
      require_val "$1" "$#" "${2-}"
      API_KEY_ENV="$2"
      shift 2
      ;;
    --secondary-api-key)
      if [[ "$#" -lt 2 ]]; then
        die_arg "--secondary-api-key requires a value"
      fi
      if [[ -z "${2-}" ]]; then
        die_arg "--secondary-api-key must not be empty" 3 "AuthCheckFailed"
      fi
      SECONDARY_API_KEY="$2"
      shift 2
      ;;
    --secondary-api-key-env)
      require_val "$1" "$#" "${2-}"
      SECONDARY_API_KEY_ENV="$2"
      shift 2
      ;;
    --no-auth)
      NO_AUTH=1
      shift
      ;;
    --expect-order-id)
      require_val "$1" "$#" "${2-}"
      EXPECT_ORDER_ID="$2"
      shift 2
      ;;
    --expect-weights)
      require_val "$1" "$#" "${2-}"
      EXPECT_WEIGHTS="$2"
      shift 2
      ;;
    --model-file)
      require_val "$1" "$#" "${2-}"
      MODEL_FILE="$2"
      shift 2
      ;;
    --allow-untracked-order)
      ALLOW_UNTRACKED_ORDER=1
      shift
      ;;
    --capture-out)
      require_val "$1" "$#" "${2-}"
      CAPTURE_OUT="$2"
      shift 2
      ;;
    --concurrency)
      require_val "$1" "$#" "${2-}"
      CONCURRENCY="$2"
      shift 2
      ;;
    --skip-concurrent)
      SKIP_CONCURRENT=1
      shift
      ;;
    --skip-churn)
      SKIP_CHURN=1
      shift
      ;;
    --timeout)
      require_val "$1" "$#" "${2-}"
      REQ_TIMEOUT="$2"
      shift 2
      ;;
    --)
      shift
      EXTRA_SERVE_ARGS=("$@")
      break
      ;;
    *)
      usage >&2
      die_arg "unknown flag: $1"
      ;;
  esac
done

# Validate numeric flags strictly before any arithmetic evaluation.
require_pos_int "--port" "${PORT}"
require_pos_int "--container-port" "${CONTAINER_PORT}"
if (( PORT > 65535 || CONTAINER_PORT > 65535 )); then
  die_arg "TCP port must be <= 65535"
fi
require_uint "--min-free-mib" "${MIN_FREE_MIB}"
require_pos_int "--watchdog-interval" "${WATCHDOG_INTERVAL}"
require_pos_int "--health-timeout" "${HEALTH_TIMEOUT}"
require_pos_int "--concurrency" "${CONCURRENCY}"
require_pos_int "--timeout" "${REQ_TIMEOUT}"
if [[ -n "${LOCK_TIMEOUT}" ]]; then
  require_pos_int "--lock-timeout" "${LOCK_TIMEOUT}"
fi

if [[ -z "${GOLDS_PATH}" ]]; then
  die_arg "--golds is required"
fi

MODE_COUNT=0
[[ -n "${TARGET_URL}" ]] && MODE_COUNT=$((MODE_COUNT + 1))
[[ -n "${FWE_BIN}" ]] && MODE_COUNT=$((MODE_COUNT + 1))
[[ -n "${IMAGE}" ]] && MODE_COUNT=$((MODE_COUNT + 1))
if [[ "${MODE_COUNT}" -ne 1 ]]; then
  die_arg "specify exactly one of --url, --fwe-bin, or --image"
fi

if [[ -z "${TARGET_URL}" && -z "${MODEL_PATH}" ]]; then
  die_arg "--model is required with --fwe-bin or --image"
fi

if [[ -n "${SECOND_PASS_ARGS}" && -n "${TARGET_URL}" ]]; then
  die_arg "--second-pass-args requires --fwe-bin or --image"
fi

if [[ -n "${SECOND_PASS_ARGS}" && -n "${CAPTURE_OUT}" ]]; then
  die_arg "--second-pass-args cannot be combined with --capture-out"
fi

if [[ -n "${SNAPSHOT_SEED}" ]]; then
  if [[ -n "${SNAP_SRC}" || -n "${SNAP_DST}" ]]; then
    die_arg "cannot combine --snapshot-seed with --snapshot-seed-src/--snapshot-seed-dst"
  fi
  SNAP_SRC="${SNAPSHOT_SEED%:*}"
  SNAP_DST="${SNAPSHOT_SEED##*:}"
  if [[ -z "${SNAP_SRC}" || -z "${SNAP_DST}" || "${SNAP_SRC}:${SNAP_DST}" != "${SNAPSHOT_SEED}" ]]; then
    die_arg "--snapshot-seed must be SRC:DST (use --snapshot-seed-src/--snapshot-seed-dst if paths contain colons)"
  fi
elif [[ -n "${SNAP_SRC}" || -n "${SNAP_DST}" ]]; then
  if [[ -z "${SNAP_SRC}" || -z "${SNAP_DST}" ]]; then
    die_arg "--snapshot-seed-src and --snapshot-seed-dst must be passed together"
  fi
fi

EFFECTIVE_KEY_ENV="${API_KEY_ENV:-FWE_API_KEY}"
if [[ ! "${EFFECTIVE_KEY_ENV}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
  die_arg "invalid --api-key-env identifier: ${EFFECTIVE_KEY_ENV}"
fi
for kv in "${ENVS[@]}"; do
  if [[ ! "${kv}" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] || [[ "${kv}" == *$'\n'* ]]; then
    die_arg "--env must be single-line KEY=VALUE with a valid identifier: ${kv%%=*}"
  fi
done
if [[ -n "${API_KEY}" && "${API_KEY}" == *$'\n'* ]]; then
  die_arg "--api-key must not contain newlines"
fi

if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fwe-canary.XXXXXX")" || exit 4
fi
init_and_purge_out_dir "${OUT_DIR}"

fail_early() {
  local reason="$1"
  local msg="$2"
  local code="${3:-4}"
  echo "${msg}" >> "${OUT_DIR}/result.txt"
  echo "CANARY-FAILED (exit ${code})" >> "${OUT_DIR}/result.txt"
  write_shell_fail_json "${OUT_DIR}" "${reason}" "${msg}" || true
  cat "${OUT_DIR}/result.txt"
  exit "${code}"
}

if [[ -n "${LOCK_FILE}" ]]; then
  mkdir -p "$(dirname "${LOCK_FILE}")" || fail_early "LockFailed" "failed to create lock directory" 4
  exec 9>"${LOCK_FILE}" || fail_early "LockFailed" "failed to open lock file ${LOCK_FILE}" 4
  if [[ -n "${LOCK_TIMEOUT}" ]]; then
    flock -w "${LOCK_TIMEOUT}" 9 || fail_early "LockTimeout" "timed out acquiring flock on ${LOCK_FILE}" 4
  else
    flock 9 || fail_early "LockFailed" "failed to acquire flock on ${LOCK_FILE}" 4
  fi
fi

read -r -a DOCKER_ARR <<< "${DOCKER_CMD}"

SERVER_PID=""
WATCHDOG_PID=""
GATE_PID=""
SLEEP_PID=""
CONTAINER_STARTED=0
SNAPSHOT_CREATED=0
DOCKER_ENV_FILE=""
ABORT_SIG=""
ABORT_EXIT=0
ACTIVE_LOG_NAME="server.log"

probe_tcp_listening() {
  local probe_port="$1"
  python3 - "$probe_port" <<'PY'
import socket, sys
port = int(sys.argv[1])
try:
    with socket.create_connection(("127.0.0.1", port), timeout=0.5):
        sys.exit(0)
except OSError:
    sys.exit(1)
PY
}

probe_health_ok() {
  local probe_url="$1"
  python3 - "$probe_url" <<'PY'
import json, sys, urllib.request
try:
    with urllib.request.urlopen(sys.argv[1].rstrip("/") + "/health", timeout=2.0) as resp:
        if resp.status != 200:
            sys.exit(1)
        doc = json.loads(resp.read().decode("utf-8"))
        sys.exit(0 if isinstance(doc, dict) and doc.get("status") == "ok" else 1)
except Exception:
    sys.exit(1)
PY
}

stop_active_instance() {
  if [[ -n "${SLEEP_PID}" ]]; then
    kill "${SLEEP_PID}" 2>/dev/null || true
    wait "${SLEEP_PID}" 2>/dev/null || true
    SLEEP_PID=""
  fi
  if [[ -n "${GATE_PID}" ]]; then
    kill -TERM "${GATE_PID}" 2>/dev/null || true
    wait "${GATE_PID}" 2>/dev/null || true
    GATE_PID=""
  fi
  if [[ -n "${WATCHDOG_PID}" ]]; then
    kill "${WATCHDOG_PID}" 2>/dev/null || true
    wait "${WATCHDOG_PID}" 2>/dev/null || true
    WATCHDOG_PID=""
  fi
  if [[ -n "${DOCKER_ENV_FILE}" ]]; then
    rm -f "${DOCKER_ENV_FILE}"
    DOCKER_ENV_FILE=""
  fi
  if [[ -n "${SERVER_PID}" ]]; then
    if kill -0 "${SERVER_PID}" 2>/dev/null; then
      # Non-interactive POSIX shells set SIGINT=SIG_IGN on asynchronous (`&`) children,
      # so send SIGTERM for immediate teardown before falling back to SIGKILL.
      kill -TERM "${SERVER_PID}" 2>/dev/null || true
      for _ in $(seq 1 30); do
        kill -0 "${SERVER_PID}" 2>/dev/null || break
        sleep 1
      done
      kill -9 "${SERVER_PID}" 2>/dev/null || true
    fi
    wait "${SERVER_PID}" 2>/dev/null || true
    SERVER_PID=""
  fi
  if [[ "${CONTAINER_STARTED}" -eq 1 ]]; then
    "${DOCKER_ARR[@]}" logs "${CONTAINER_NAME}" > "${OUT_DIR}/${ACTIVE_LOG_NAME}" 2>&1 || true
    "${DOCKER_ARR[@]}" rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
    CONTAINER_STARTED=0
  fi
}

cleanup() {
  stop_active_instance
  if [[ "${SNAPSHOT_CREATED}" -eq 1 && -n "${SNAP_DST}" ]]; then
    rm -f "${SNAP_DST}" "${SNAP_DST}.tmp"
    SNAPSHOT_CREATED=0
  fi
  if [[ "${ABORT_EXIT}" -ne 0 ]]; then
    write_shell_fail_json "${OUT_DIR}" "AbortedBySignal" "canary interrupted by SIG${ABORT_SIG}" || true
  fi
}

on_signal() {
  ABORT_SIG="$1"
  ABORT_EXIT="$2"
  exit "${ABORT_EXIT}"
}

trap cleanup EXIT
trap 'on_signal INT 130' INT
trap 'on_signal TERM 143' TERM

if [[ -n "${SNAP_SRC}" ]]; then
  if [[ ! -f "${SNAP_SRC}" ]]; then
    fail_early "SnapshotSeedFailed" "snapshot seed source does not exist: ${SNAP_SRC}" 4
  fi
  if [[ -e "${SNAP_DST}" || -L "${SNAP_DST}" || -e "${SNAP_DST}.tmp" || -L "${SNAP_DST}.tmp" ]]; then
    fail_early "SnapshotSeedFailed" "refusing to overwrite existing snapshot destination: ${SNAP_DST}" 4
  fi
  if ! cp "${SNAP_SRC}" "${SNAP_DST}"; then
    rm -f "${SNAP_DST}"
    fail_early "SnapshotSeedFailed" "failed to copy snapshot seed ${SNAP_SRC} to ${SNAP_DST}" 4
  fi
  SNAPSHOT_CREATED=1
fi

if [[ -n "${API_KEY}" ]]; then
  export "${EFFECTIVE_KEY_ENV}=${API_KEY}"
fi
EFFECTIVE_SEC_KEY_ENV="${SECONDARY_API_KEY_ENV}"
if [[ -n "${SECONDARY_API_KEY}" ]]; then
  export _FWE_CANARY_SECONDARY_API_KEY="${SECONDARY_API_KEY}"
  EFFECTIVE_SEC_KEY_ENV="_FWE_CANARY_SECONDARY_API_KEY"
fi
if [[ -n "${EFFECTIVE_SEC_KEY_ENV}" && ! "${EFFECTIVE_SEC_KEY_ENV}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
  fail_early "InvalidArguments" "invalid --secondary-api-key-env identifier: ${EFFECTIVE_SEC_KEY_ENV}" 4
fi

launch_server_pass() {
  local log_name="$1"
  shift
  local -a pass_serve_args=("$@")
  ACTIVE_LOG_NAME="${log_name}"

  if [[ -n "${FWE_BIN}" ]]; then
    TARGET_URL="http://127.0.0.1:${PORT}"
    if probe_tcp_listening "${PORT}"; then
      fail_early "PortInUse" "PORT ${PORT} ALREADY IN USE BEFORE LAUNCH" 4
    fi
    local -a auth_serve_args=()
    if [[ "${NO_AUTH}" -eq 0 ]]; then
      local has_api_flag=0
      for arg in "${pass_serve_args[@]}"; do
        if [[ "${arg}" == "--api-key-env" || "${arg}" == --api-key-env=* ]]; then
          has_api_flag=1
        fi
      done
      if [[ "${has_api_flag}" -eq 0 ]]; then
        auth_serve_args=(--api-key-env "${EFFECTIVE_KEY_ENV}")
      fi
    fi
    (
      for kv in "${ENVS[@]}"; do
        export "${kv?}"
      done
      exec "${FWE_BIN}" serve "${MODEL_PATH}" \
        --host 127.0.0.1 --port "${PORT}" \
        "${auth_serve_args[@]}" \
        "${pass_serve_args[@]}"
    ) > "${OUT_DIR}/${log_name}" 2>&1 &
    SERVER_PID=$!

    local meminfo_path="${FWE_CANARY_MEMINFO:-/proc/meminfo}"
    if [[ "${MIN_FREE_MIB}" -gt 0 && -r "${meminfo_path}" ]]; then
      (
        low=999999999
        while kill -0 "${SERVER_PID}" 2>/dev/null; do
          avail="$(awk '/MemAvailable/{print int($2/1024)}' "${meminfo_path}")"
          if [[ -n "${avail}" && "${avail}" -lt "${low}" ]]; then
            low="${avail}"
            echo "${low}" > "${OUT_DIR}/lowmem.txt"
          fi
          if [[ -n "${avail}" && "${avail}" -lt "${MIN_FREE_MIB}" ]]; then
            echo "WATCHDOG KILL at ${avail} MiB (floor ${MIN_FREE_MIB} MiB)" >> "${OUT_DIR}/lowmem.txt"
            echo "1" > "${OUT_DIR}/watchdog_killed.txt"
            kill -9 "${SERVER_PID}" 2>/dev/null || true
            break
          fi
          sleep "${WATCHDOG_INTERVAL}"
        done
      ) &
      WATCHDOG_PID=$!
    fi

  elif [[ -n "${IMAGE}" ]]; then
    TARGET_URL="http://127.0.0.1:${PORT}"
    if probe_tcp_listening "${PORT}"; then
      fail_early "PortInUse" "PORT ${PORT} ALREADY IN USE BEFORE LAUNCH" 4
    fi
    if [[ "${PULL_IMAGE}" -eq 1 && "${log_name}" == "server.log" ]]; then
      if ! "${DOCKER_ARR[@]}" pull -q "${IMAGE}" > "${OUT_DIR}/pull.txt" 2>&1; then
        cat "${OUT_DIR}/pull.txt" >&2 || true
        fail_early "PullFailed" "PULL FAILED for ${IMAGE}" 4
      fi
    fi
    "${DOCKER_ARR[@]}" rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

    DOCKER_ENV_FILE="$(umask 077 && mktemp "${TMPDIR:-/tmp}/fwe-canary-env.XXXXXX")" || \
      fail_early "RuntimeError" "failed to create temporary docker env-file" 4
    for kv in "${ENVS[@]}"; do
      printf '%s\n' "${kv}" >> "${DOCKER_ENV_FILE}"
    done

    local -a auth_serve_args=()
    if [[ "${NO_AUTH}" -eq 0 ]]; then
      local key_val="${!EFFECTIVE_KEY_ENV-}"
      if [[ -n "${key_val}" ]]; then
        printf '%s=%s\n' "${EFFECTIVE_KEY_ENV}" "${key_val}" >> "${DOCKER_ENV_FILE}"
      fi
      local has_api_flag=0
      for arg in "${pass_serve_args[@]}"; do
        if [[ "${arg}" == "--api-key-env" || "${arg}" == --api-key-env=* ]]; then
          has_api_flag=1
        fi
      done
      if [[ "${has_api_flag}" -eq 0 ]]; then
        auth_serve_args=(--api-key-env "${EFFECTIVE_KEY_ENV}")
      fi
    fi

    local -a docker_run_args=(
      run -d --name "${CONTAINER_NAME}"
      --cap-add IPC_LOCK --ulimit memlock=-1
      --env-file "${DOCKER_ENV_FILE}"
      -p "127.0.0.1:${PORT}:${CONTAINER_PORT}"
    )
    if [[ -n "${GPU_ARGS}" ]]; then
      local -a gpu_arr=()
      read -r -a gpu_arr <<< "${GPU_ARGS}"
      docker_run_args+=("${gpu_arr[@]}")
    fi
    for m in "${MOUNTS[@]}"; do
      docker_run_args+=(-v "${m}")
    done

    if ! "${DOCKER_ARR[@]}" "${docker_run_args[@]}" "${IMAGE}" \
        serve "${MODEL_PATH}" --host 0.0.0.0 --port "${CONTAINER_PORT}" \
        "${auth_serve_args[@]}" "${pass_serve_args[@]}" > "${OUT_DIR}/run.txt" 2>&1; then
      cat "${OUT_DIR}/run.txt" >&2 || true
      fail_early "ContainerStartFailed" "CONTAINER DID NOT START" 4
    fi
    rm -f "${DOCKER_ENV_FILE}"
    DOCKER_ENV_FILE=""
    CONTAINER_STARTED=1

    if ! "${DOCKER_ARR[@]}" inspect -f "{{.State.Running}}" "${CONTAINER_NAME}" 2>/dev/null | grep -q true; then
      "${DOCKER_ARR[@]}" logs "${CONTAINER_NAME}" > "${OUT_DIR}/${log_name}" 2>&1 || true
      cat "${OUT_DIR}/${log_name}" >&2 || true
      fail_early "ContainerExitedBeforeHealthy" "CONTAINER EXITED AT STARTUP" 4
    fi

    local meminfo_path="${FWE_CANARY_MEMINFO:-/proc/meminfo}"
    if [[ "${MIN_FREE_MIB}" -gt 0 && -r "${meminfo_path}" ]]; then
      (
        low=999999999
        while "${DOCKER_ARR[@]}" inspect -f "{{.State.Running}}" "${CONTAINER_NAME}" 2>/dev/null | grep -q true; do
          avail="$(awk '/MemAvailable/{print int($2/1024)}' "${meminfo_path}")"
          if [[ -n "${avail}" && "${avail}" -lt "${low}" ]]; then
            low="${avail}"
            echo "${low}" > "${OUT_DIR}/lowmem.txt"
          fi
          if [[ -n "${avail}" && "${avail}" -lt "${MIN_FREE_MIB}" ]]; then
            echo "WATCHDOG KILL at ${avail} MiB (floor ${MIN_FREE_MIB} MiB)" >> "${OUT_DIR}/lowmem.txt"
            echo "1" > "${OUT_DIR}/watchdog_killed.txt"
            "${DOCKER_ARR[@]}" kill "${CONTAINER_NAME}" >/dev/null 2>&1 || true
            break
          fi
          sleep "${WATCHDOG_INTERVAL}"
        done
      ) &
      WATCHDOG_PID=$!
    fi
  fi

  local ready=0
  local exited_early=""
  local deadline=$((SECONDS + HEALTH_TIMEOUT))
  local attempts=0
  while (( SECONDS < deadline )); do
    attempts=$((attempts + 1))
    if [[ -f "${OUT_DIR}/watchdog_killed.txt" ]]; then
      break
    fi
    if [[ -n "${SERVER_PID}" ]] && ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      exited_early="SERVER PROCESS EXITED BEFORE HEALTHY"
      break
    fi
    if [[ "${CONTAINER_STARTED}" -eq 1 ]] && \
       ! "${DOCKER_ARR[@]}" inspect -f "{{.State.Running}}" "${CONTAINER_NAME}" 2>/dev/null | grep -q true; then
      exited_early="CONTAINER EXITED BEFORE HEALTHY"
      break
    fi
    if probe_health_ok "${TARGET_URL}"; then
      ready=1
      break
    fi
    sleep 1 &
    SLEEP_PID=$!
    wait "${SLEEP_PID}" || true
    SLEEP_PID=""
  done

  if [[ -f "${OUT_DIR}/watchdog_killed.txt" ]]; then
    fail_early "WatchdogKilled" "WATCHDOG TERMINATED CANARY ($(tail -n 1 "${OUT_DIR}/lowmem.txt" 2>/dev/null || true))" 4
  fi
  if [[ -n "${exited_early}" ]]; then
    fail_early "ServerExitedBeforeHealthy" "${exited_early} (${attempts} probe(s))" 4
  fi
  if [[ "${ready}" -ne 1 ]]; then
    fail_early "HealthTimeout" "NOT HEALTHY after ${HEALTH_TIMEOUT} s (${attempts} probes)" 4
  fi
  echo "health ready after ${attempts} probe(s)" >> "${OUT_DIR}/result.txt"
}

run_gate_once() {
  local json_out="$1"
  local -a gate_args=(
    --url "${TARGET_URL}"
    --golds "${GOLDS_PATH}"
    --out "${json_out}"
    --concurrency "${CONCURRENCY}"
    --timeout "${REQ_TIMEOUT}"
  )
  if [[ "${NO_AUTH}" -eq 1 ]]; then
    gate_args+=(--no-auth)
  else
    gate_args+=(--api-key-env "${EFFECTIVE_KEY_ENV}")
  fi
  if [[ -n "${EFFECTIVE_SEC_KEY_ENV}" ]]; then
    gate_args+=(--secondary-api-key-env "${EFFECTIVE_SEC_KEY_ENV}")
  fi
  [[ -n "${EXPECT_ORDER_ID}" ]] && gate_args+=(--expect-order-id "${EXPECT_ORDER_ID}")
  [[ -n "${EXPECT_WEIGHTS}" ]] && gate_args+=(--expect-weights "${EXPECT_WEIGHTS}")
  [[ -n "${MODEL_FILE}" ]] && gate_args+=(--model-file "${MODEL_FILE}")
  [[ "${ALLOW_UNTRACKED_ORDER}" -eq 1 ]] && gate_args+=(--allow-untracked-order)
  [[ -n "${CAPTURE_OUT}" ]] && gate_args+=(--capture-out "${CAPTURE_OUT}")
  [[ "${SKIP_CONCURRENT}" -eq 1 ]] && gate_args+=(--skip-concurrent)
  [[ "${SKIP_CHURN}" -eq 1 ]] && gate_args+=(--skip-churn)

  python3 "${GATE_PY}" "${gate_args[@]}" >> "${OUT_DIR}/result.txt" 2>&1 &
  GATE_PID=$!
  local rc=0
  wait "${GATE_PID}" || rc=$?
  GATE_PID=""
  return "${rc}"
}

launch_server_pass "server.log" "${EXTRA_SERVE_ARGS[@]}"

GATE_RC=0
run_gate_once "${OUT_DIR}/result.json" || GATE_RC=$?

if [[ -f "${OUT_DIR}/watchdog_killed.txt" ]]; then
  write_shell_fail_json "${OUT_DIR}" "WatchdogKilled" "WATCHDOG TERMINATED CANARY ($(tail -n 1 "${OUT_DIR}/lowmem.txt" 2>/dev/null || true))" || true
  GATE_RC=4
elif [[ "${GATE_RC}" -ne 0 && ! -f "${OUT_DIR}/result.json" ]]; then
  write_shell_fail_json "${OUT_DIR}" "GateCrashed" "gate.py exited with status ${GATE_RC} without writing result.json" || true
  GATE_RC=4
fi

if [[ "${GATE_RC}" -eq 0 && -n "${SECOND_PASS_ARGS}" ]]; then
  stop_active_instance
  read -r -a SECOND_ARR <<< "${SECOND_PASS_ARGS}"
  declare -a COMBINED_PASS2_ARGS=("${EXTRA_SERVE_ARGS[@]}" "${SECOND_ARR[@]}")
  launch_server_pass "server-pass2.log" "${COMBINED_PASS2_ARGS[@]}"

  GATE_RC=0
  run_gate_once "${OUT_DIR}/result-pass2.json" || GATE_RC=$?

  if [[ -f "${OUT_DIR}/watchdog_killed.txt" ]]; then
    write_shell_fail_json "${OUT_DIR}" "WatchdogKilled" "WATCHDOG TERMINATED CANARY PASS 2 ($(tail -n 1 "${OUT_DIR}/lowmem.txt" 2>/dev/null || true))" || true
    GATE_RC=4
  elif [[ ! -f "${OUT_DIR}/result-pass2.json" ]]; then
    write_shell_fail_json "${OUT_DIR}" "GateCrashed" "gate.py pass 2 exited with status ${GATE_RC} without writing result-pass2.json" || true
    GATE_RC=4
  else
    python3 - "${OUT_DIR}/result.json" "${OUT_DIR}/result-pass2.json" <<'PY'
import json, pathlib, sys
p1_path, p2_path = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
p1 = json.loads(p1_path.read_text(encoding="utf-8"))
p2 = json.loads(p2_path.read_text(encoding="utf-8"))
total_checked = int(p1.get("digestsChecked", 0)) + int(p2.get("digestsChecked", 0))
prompts = list(p1.get("prompts", [])) + [
    {**rec, "leg": f"pass2-{rec.get('leg', 'solo')}"} for rec in p2.get("prompts", [])
]
if p2.get("result") != "Pass":
    merged = {
        **p2,
        "digestsChecked": total_checked,
        "prompts": prompts,
        "report": f"second-pass invariance failed: {p2.get('report', '')}",
    }
else:
    merged = {
        **p1,
        "digestsChecked": total_checked,
        "at": p2.get("at", p1.get("at")),
        "prompts": prompts,
        "report": f"PASS: {total_checked} digest check(s) matched across two server passes for order_id={p1.get('orderId')}",
    }
p1_path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
PY
  fi
fi

LOW_MEM_REPORT="n/a"
if [[ -f "${OUT_DIR}/lowmem.txt" ]]; then
  LOW_MEM_REPORT="$(head -n 1 "${OUT_DIR}/lowmem.txt") MiB"
fi

if [[ "${GATE_RC}" -eq 0 ]]; then
  echo "lowest MemAvailable ${LOW_MEM_REPORT}; CANARY-DONE" >> "${OUT_DIR}/result.txt"
else
  echo "lowest MemAvailable ${LOW_MEM_REPORT}; CANARY-FAILED (exit ${GATE_RC})" >> "${OUT_DIR}/result.txt"
fi

cat "${OUT_DIR}/result.txt"
exit "${GATE_RC}"
