#!/usr/bin/env bash
# Parameterized canary harness for `fwe serve` (standalone endpoint, local binary, or container).
#
# Zero hostnames, addresses, or box identities are hard-coded here; box-specific paths and gold
# ConfigMaps come exclusively from CLI flags or environment variables.
#
# Target modes (pick exactly one):
#   1. Existing server endpoint (e.g. Kubernetes Service inside an operator canary Job):
#        canary-fwe.sh --url http://127.0.0.1:8080 --golds /golds --out /tmp/canary-out
#   2. Local `fwe serve` process + MemAvailable watchdog:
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
  --snapshot-seed <SRC:DST>      Copy snapshot seed SRC to DST before start and delete DST on exit
  --lock-file <PATH>             Acquire exclusive `flock` on PATH for the full canary window
  --min-free-mib <MIB>           Host MemAvailable watchdog floor in MiB; 0 disables (default: 3072)
  --watchdog-interval <SEC>      Watchdog poll interval in seconds (default: 1)

Health & gate options:
  --out <DIR>                    Artifact output directory (default: temporary directory or ./canary-out)
  --health-timeout <SEC>         Seconds to wait for `/health` readiness (default: 480)
  --api-key <KEY>                Bearer API key (exported to launched server if `--api-key-env` is used)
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

TARGET_URL=""
FWE_BIN=""
IMAGE=""
MODEL_PATH=""
GOLDS_PATH=""
OUT_DIR=""
PORT=18100
CONTAINER_PORT=8080
CONTAINER_NAME="fwe-canary-$$"
DOCKER_CMD="docker"
PULL_IMAGE=0
GPU_ARGS=""
LOCK_FILE=""
SNAPSHOT_SEED=""
MIN_FREE_MIB=3072
WATCHDOG_INTERVAL=1
HEALTH_TIMEOUT=480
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
CONCURRENCY=2
SKIP_CONCURRENT=0
SKIP_CHURN=0
REQ_TIMEOUT=600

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
      TARGET_URL="${2:?--url requires a value}"
      shift 2
      ;;
    --fwe-bin)
      FWE_BIN="${2:?--fwe-bin requires a value}"
      shift 2
      ;;
    --image)
      IMAGE="${2:?--image requires a value}"
      shift 2
      ;;
    --model)
      MODEL_PATH="${2:?--model requires a value}"
      shift 2
      ;;
    --golds)
      GOLDS_PATH="${2:?--golds requires a value}"
      shift 2
      ;;
    --out)
      OUT_DIR="${2:?--out requires a value}"
      shift 2
      ;;
    --port)
      PORT="${2:?--port requires a value}"
      shift 2
      ;;
    --container-port)
      CONTAINER_PORT="${2:?--container-port requires a value}"
      shift 2
      ;;
    --container-name)
      CONTAINER_NAME="${2:?--container-name requires a value}"
      shift 2
      ;;
    --docker-cmd)
      DOCKER_CMD="${2:?--docker-cmd requires a value}"
      shift 2
      ;;
    --pull)
      PULL_IMAGE=1
      shift
      ;;
    --gpu-args)
      GPU_ARGS="${2:?--gpu-args requires a value}"
      shift 2
      ;;
    --mount)
      MOUNTS+=("${2:?--mount requires a value}")
      shift 2
      ;;
    --env)
      ENVS+=("${2:?--env requires a value}")
      shift 2
      ;;
    --snapshot-seed)
      SNAPSHOT_SEED="${2:?--snapshot-seed requires SRC:DST}"
      shift 2
      ;;
    --lock-file)
      LOCK_FILE="${2:?--lock-file requires a value}"
      shift 2
      ;;
    --min-free-mib)
      MIN_FREE_MIB="${2:?--min-free-mib requires a value}"
      shift 2
      ;;
    --watchdog-interval)
      WATCHDOG_INTERVAL="${2:?--watchdog-interval requires a value}"
      shift 2
      ;;
    --health-timeout)
      HEALTH_TIMEOUT="${2:?--health-timeout requires a value}"
      shift 2
      ;;
    --api-key)
      API_KEY="${2:?--api-key requires a value}"
      shift 2
      ;;
    --api-key-env)
      API_KEY_ENV="${2:?--api-key-env requires a value}"
      shift 2
      ;;
    --secondary-api-key)
      SECONDARY_API_KEY="${2:?--secondary-api-key requires a value}"
      shift 2
      ;;
    --secondary-api-key-env)
      SECONDARY_API_KEY_ENV="${2:?--secondary-api-key-env requires a value}"
      shift 2
      ;;
    --no-auth)
      NO_AUTH=1
      shift
      ;;
    --expect-order-id)
      EXPECT_ORDER_ID="${2:?--expect-order-id requires a value}"
      shift 2
      ;;
    --expect-weights)
      EXPECT_WEIGHTS="${2:?--expect-weights requires a value}"
      shift 2
      ;;
    --model-file)
      MODEL_FILE="${2:?--model-file requires a value}"
      shift 2
      ;;
    --allow-untracked-order)
      ALLOW_UNTRACKED_ORDER=1
      shift
      ;;
    --capture-out)
      CAPTURE_OUT="${2:?--capture-out requires a value}"
      shift 2
      ;;
    --concurrency)
      CONCURRENCY="${2:?--concurrency requires a value}"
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
      REQ_TIMEOUT="${2:?--timeout requires a value}"
      shift 2
      ;;
    --)
      shift
      EXTRA_SERVE_ARGS=("$@")
      break
      ;;
    *)
      echo "canary-fwe.sh: unknown flag: $1" >&2
      usage >&2
      exit 4
      ;;
  esac
done

if [[ -z "${GOLDS_PATH}" ]]; then
  echo "canary-fwe.sh: --golds is required" >&2
  exit 4
fi

MODE_COUNT=0
[[ -n "${TARGET_URL}" ]] && MODE_COUNT=$((MODE_COUNT + 1))
[[ -n "${FWE_BIN}" ]] && MODE_COUNT=$((MODE_COUNT + 1))
[[ -n "${IMAGE}" ]] && MODE_COUNT=$((MODE_COUNT + 1))
if [[ "${MODE_COUNT}" -ne 1 ]]; then
  echo "canary-fwe.sh: specify exactly one of --url, --fwe-bin, or --image" >&2
  exit 4
fi

if [[ -z "${TARGET_URL}" && -z "${MODEL_PATH}" ]]; then
  echo "canary-fwe.sh: --model is required with --fwe-bin or --image" >&2
  exit 4
fi

if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fwe-canary.XXXXXX")"
else
  mkdir -p "${OUT_DIR}"
fi

if [[ -n "${LOCK_FILE}" ]]; then
  mkdir -p "$(dirname "${LOCK_FILE}")"
  exec 9>"${LOCK_FILE}"
  flock 9
fi

read -r -a DOCKER_ARR <<< "${DOCKER_CMD}"

SERVER_PID=""
WATCHDOG_PID=""
CONTAINER_STARTED=0
SNAPSHOT_DST=""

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

cleanup() {
  if [[ -n "${WATCHDOG_PID}" ]]; then
    kill "${WATCHDOG_PID}" 2>/dev/null || true
    wait "${WATCHDOG_PID}" 2>/dev/null || true
    WATCHDOG_PID=""
  fi
  if [[ -n "${SERVER_PID}" ]]; then
    if kill -0 "${SERVER_PID}" 2>/dev/null; then
      # Non-interactive POSIX shells set SIGINT=SIG_IGN on asynchronous (`&`) children,
      # so send SIGTERM for prompt teardown before falling back to SIGKILL.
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
    "${DOCKER_ARR[@]}" logs "${CONTAINER_NAME}" > "${OUT_DIR}/server.log" 2>&1 || true
    "${DOCKER_ARR[@]}" rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
    CONTAINER_STARTED=0
  fi
  if [[ -n "${SNAPSHOT_DST}" ]]; then
    rm -f "${SNAPSHOT_DST}" "${SNAPSHOT_DST}.tmp"
    SNAPSHOT_DST=""
  fi
}
trap cleanup EXIT INT TERM

if [[ -n "${SNAPSHOT_SEED}" ]]; then
  SNAP_SRC="${SNAPSHOT_SEED%%:*}"
  SNAP_DST="${SNAPSHOT_SEED#*:}"
  if [[ -z "${SNAP_SRC}" || -z "${SNAP_DST}" || "${SNAP_SRC}" == "${SNAPSHOT_SEED}" ]]; then
    echo "canary-fwe.sh: --snapshot-seed must be SRC:DST" >&2
    exit 4
  fi
  cp "${SNAP_SRC}" "${SNAP_DST}"
  SNAPSHOT_DST="${SNAP_DST}"
fi

EFFECTIVE_KEY_ENV="${API_KEY_ENV:-FWE_API_KEY}"
if [[ ! "${EFFECTIVE_KEY_ENV}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
  echo "canary-fwe.sh: invalid --api-key-env identifier: ${EFFECTIVE_KEY_ENV}" >&2
  exit 4
fi
for kv in "${ENVS[@]}"; do
  if [[ ! "${kv}" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; then
    echo "canary-fwe.sh: --env must be KEY=VALUE with a valid identifier: ${kv%%=*}" >&2
    exit 4
  fi
done
if [[ -n "${API_KEY}" ]]; then
  export "${EFFECTIVE_KEY_ENV}=${API_KEY}"
fi
EFFECTIVE_SEC_KEY_ENV="${SECONDARY_API_KEY_ENV}"
if [[ -n "${SECONDARY_API_KEY}" ]]; then
  export _FWE_CANARY_SECONDARY_API_KEY="${SECONDARY_API_KEY}"
  EFFECTIVE_SEC_KEY_ENV="_FWE_CANARY_SECONDARY_API_KEY"
fi
if [[ -n "${EFFECTIVE_SEC_KEY_ENV}" && ! "${EFFECTIVE_SEC_KEY_ENV}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
  echo "canary-fwe.sh: invalid --secondary-api-key-env identifier: ${EFFECTIVE_SEC_KEY_ENV}" >&2
  exit 4
fi

: > "${OUT_DIR}/result.txt"

if [[ -n "${FWE_BIN}" ]]; then
  TARGET_URL="http://127.0.0.1:${PORT}"
  if probe_tcp_listening "${PORT}"; then
    echo "PORT ${PORT} ALREADY IN USE BEFORE LAUNCH" | tee -a "${OUT_DIR}/result.txt" >&2
    exit 4
  fi
  declare -a AUTH_SERVE_ARGS=()
  if [[ "${NO_AUTH}" -eq 0 ]]; then
    # Add `--api-key-env` unless the caller already passed it in EXTRA_SERVE_ARGS.
    has_api_flag=0
    for arg in "${EXTRA_SERVE_ARGS[@]}"; do
      [[ "${arg}" == "--api-key-env" ]] && has_api_flag=1
    done
    if [[ "${has_api_flag}" -eq 0 ]]; then
      AUTH_SERVE_ARGS=(--api-key-env "${EFFECTIVE_KEY_ENV}")
    fi
  fi
  (
    for kv in "${ENVS[@]}"; do
      export "${kv?}"
    done
    exec "${FWE_BIN}" serve "${MODEL_PATH}" \
      --host 127.0.0.1 --port "${PORT}" \
      "${AUTH_SERVE_ARGS[@]}" \
      "${EXTRA_SERVE_ARGS[@]}"
  ) > "${OUT_DIR}/server.log" 2>&1 &
  SERVER_PID=$!

  if [[ "${MIN_FREE_MIB}" -gt 0 && -r /proc/meminfo ]]; then
    (
      low=999999999
      while kill -0 "${SERVER_PID}" 2>/dev/null; do
        avail="$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)"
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
    echo "PORT ${PORT} ALREADY IN USE BEFORE LAUNCH" | tee -a "${OUT_DIR}/result.txt" >&2
    exit 4
  fi
  if [[ "${PULL_IMAGE}" -eq 1 ]]; then
    if ! "${DOCKER_ARR[@]}" pull -q "${IMAGE}" > "${OUT_DIR}/pull.txt" 2>&1; then
      echo "PULL FAILED" | tee -a "${OUT_DIR}/result.txt" >&2
      cat "${OUT_DIR}/pull.txt" >&2
      exit 4
    fi
  fi
  "${DOCKER_ARR[@]}" rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

  declare -a DOCKER_RUN_ARGS=(
    run -d --name "${CONTAINER_NAME}"
    --cap-add IPC_LOCK --ulimit memlock=-1
    -p "127.0.0.1:${PORT}:${CONTAINER_PORT}"
  )
  if [[ -n "${GPU_ARGS}" ]]; then
    read -r -a GPU_ARR <<< "${GPU_ARGS}"
    DOCKER_RUN_ARGS+=("${GPU_ARR[@]}")
  fi
  for m in "${MOUNTS[@]}"; do
    DOCKER_RUN_ARGS+=(-v "${m}")
  done
  for kv in "${ENVS[@]}"; do
    DOCKER_RUN_ARGS+=(-e "${kv}")
  done
  declare -a AUTH_SERVE_ARGS=()
  if [[ "${NO_AUTH}" -eq 0 ]]; then
    # Pass `-e VAR` without `=value` so Docker reads the exported secret from our
    # environment instead of exposing it in `docker run` argv.
    export "${EFFECTIVE_KEY_ENV}"
    DOCKER_RUN_ARGS+=(-e "${EFFECTIVE_KEY_ENV}")
    has_api_flag=0
    for arg in "${EXTRA_SERVE_ARGS[@]}"; do
      [[ "${arg}" == "--api-key-env" ]] && has_api_flag=1
    done
    if [[ "${has_api_flag}" -eq 0 ]]; then
      AUTH_SERVE_ARGS=(--api-key-env "${EFFECTIVE_KEY_ENV}")
    fi
  fi

  if ! "${DOCKER_ARR[@]}" "${DOCKER_RUN_ARGS[@]}" "${IMAGE}" \
      serve "${MODEL_PATH}" --host 0.0.0.0 --port "${CONTAINER_PORT}" \
      "${AUTH_SERVE_ARGS[@]}" "${EXTRA_SERVE_ARGS[@]}" > "${OUT_DIR}/run.txt" 2>&1; then
    echo "CONTAINER DID NOT START" | tee -a "${OUT_DIR}/result.txt" >&2
    cat "${OUT_DIR}/run.txt" >&2
    exit 4
  fi
  CONTAINER_STARTED=1

  if ! "${DOCKER_ARR[@]}" inspect -f "{{.State.Running}}" "${CONTAINER_NAME}" 2>/dev/null | grep -q true; then
    echo "CONTAINER EXITED AT STARTUP" | tee -a "${OUT_DIR}/result.txt" >&2
    "${DOCKER_ARR[@]}" logs "${CONTAINER_NAME}" > "${OUT_DIR}/server.log" 2>&1 || true
    cat "${OUT_DIR}/server.log" >&2
    exit 4
  fi

  if [[ "${MIN_FREE_MIB}" -gt 0 && -r /proc/meminfo ]]; then
    (
      low=999999999
      while "${DOCKER_ARR[@]}" inspect -f "{{.State.Running}}" "${CONTAINER_NAME}" 2>/dev/null | grep -q true; do
        avail="$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)"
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

# Wait for `/health` while ensuring the launched process/container has not exited.
READY=0
DEADLINE=$((SECONDS + HEALTH_TIMEOUT))
ATTEMPTS=0
while [[ "${SECONDS}" -lt "${DEADLINE}" ]]; do
  ATTEMPTS=$((ATTEMPTS + 1))
  if [[ -n "${SERVER_PID}" ]] && ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "SERVER PROCESS EXITED BEFORE HEALTHY" >> "${OUT_DIR}/result.txt"
    break
  fi
  if [[ "${CONTAINER_STARTED}" -eq 1 ]] && \
     ! "${DOCKER_ARR[@]}" inspect -f "{{.State.Running}}" "${CONTAINER_NAME}" 2>/dev/null | grep -q true; then
    echo "CONTAINER EXITED BEFORE HEALTHY" >> "${OUT_DIR}/result.txt"
    break
  fi
  if probe_health_ok "${TARGET_URL}"; then
    READY=1
    break
  fi
  sleep 1
done

if [[ -f "${OUT_DIR}/watchdog_killed.txt" ]]; then
  echo "WATCHDOG TERMINATED CANARY ($(cat "${OUT_DIR}/lowmem.txt" 2>/dev/null || true))" >> "${OUT_DIR}/result.txt"
  echo "CANARY-FAILED" >> "${OUT_DIR}/result.txt"
  cat "${OUT_DIR}/result.txt"
  exit 4
fi

if [[ "${READY}" -ne 1 ]]; then
  echo "NOT HEALTHY after ${HEALTH_TIMEOUT} s (${ATTEMPTS} probes)" >> "${OUT_DIR}/result.txt"
  echo "CANARY-FAILED" >> "${OUT_DIR}/result.txt"
  cat "${OUT_DIR}/result.txt"
  exit 4
fi

echo "health ready after ${ATTEMPTS} probe(s)" >> "${OUT_DIR}/result.txt"

declare -a GATE_ARGS=(
  --url "${TARGET_URL}"
  --golds "${GOLDS_PATH}"
  --out "${OUT_DIR}/result.json"
  --concurrency "${CONCURRENCY}"
  --timeout "${REQ_TIMEOUT}"
)
if [[ "${NO_AUTH}" -eq 1 ]]; then
  GATE_ARGS+=(--no-auth)
else
  GATE_ARGS+=(--api-key-env "${EFFECTIVE_KEY_ENV}")
  [[ -n "${EFFECTIVE_SEC_KEY_ENV}" ]] && GATE_ARGS+=(--secondary-api-key-env "${EFFECTIVE_SEC_KEY_ENV}")
fi
[[ -n "${EXPECT_ORDER_ID}" ]] && GATE_ARGS+=(--expect-order-id "${EXPECT_ORDER_ID}")
[[ -n "${EXPECT_WEIGHTS}" ]] && GATE_ARGS+=(--expect-weights "${EXPECT_WEIGHTS}")
[[ -n "${MODEL_FILE}" ]] && GATE_ARGS+=(--model-file "${MODEL_FILE}")
[[ "${ALLOW_UNTRACKED_ORDER}" -eq 1 ]] && GATE_ARGS+=(--allow-untracked-order)
[[ -n "${CAPTURE_OUT}" ]] && GATE_ARGS+=(--capture-out "${CAPTURE_OUT}")
[[ "${SKIP_CONCURRENT}" -eq 1 ]] && GATE_ARGS+=(--skip-concurrent)
[[ "${SKIP_CHURN}" -eq 1 ]] && GATE_ARGS+=(--skip-churn)

set +e
python3 "${GATE_PY}" "${GATE_ARGS[@]}" >> "${OUT_DIR}/result.txt" 2>&1
GATE_RC=$?
set -e

if [[ -f "${OUT_DIR}/watchdog_killed.txt" ]]; then
  GATE_RC=4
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
