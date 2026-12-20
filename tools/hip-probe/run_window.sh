#!/usr/bin/env bash
# Batched ROCm 10.2.0 unified-APU measurement runner (preflight, userspace, hipRTC, allocator
# bandwidth sweep, and floating-point arithmetic/ISA profile).
#
# Usage:
#   /bin/bash run_window.sh                  # Full live GPU measurement batch inside pod window
#   /bin/bash run_window.sh --offline-check  # No-GPU build, hipRTC compile, and gfx1151 ISA check
set -euo pipefail

MODE="${1:-live}"
PROBE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="/tmp/fwe-hip-probe"
SHM_DIR="${FWE_SHM_DIR:-/work-shm}"
if [[ ! -d "${SHM_DIR}" ]]; then
  SHM_DIR="/dev/shm"
fi
trap 'rm -f "${SHM_DIR}/fwe_reg_probe_1gib.bin"' EXIT
mkdir -p "${WORK_DIR}/arith" "${WORK_DIR}/save_default" "${WORK_DIR}/save_engine" "${WORK_DIR}/save_ftz"

export PATH="/opt/rocm/bin:/opt/rocm/llvm/bin:${PATH}"
export LD_LIBRARY_PATH="/opt/rocm/lib:/opt/rocm/core-10.2/lib:${LD_LIBRARY_PATH:-}"

PRELUDE_PATH="${PROBE_DIR}/prelude_hip.cuh"
if [[ ! -f "${PRELUDE_PATH}" && -f "${PROBE_DIR}/../../crates/backend-gpu-kernels/kernels/prelude_hip.cuh" ]]; then
  PRELUDE_PATH="${PROBE_DIR}/../../crates/backend-gpu-kernels/kernels/prelude_hip.cuh"
fi
if [[ ! -f "${PRELUDE_PATH}" ]]; then
  echo "FATAL: prelude_hip.cuh not found" >&2
  exit 1
fi

step_banner() {
  printf '\n====================================================================\n'
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1"
  printf '====================================================================\n'
}

print_peak_rss() {
  if [[ -r /sys/fs/cgroup/memory.peak ]]; then
    printf 'CGROUP_MEMORY_PEAK_BYTES=%s CGROUP_MEMORY_CURRENT_BYTES=%s\n' \
      "$(cat /sys/fs/cgroup/memory.peak)" "$(cat /sys/fs/cgroup/memory.current 2>/dev/null || echo unknown)"
  fi
  grep -E '^Vm(HWM|RSS):' /proc/self/status | tr '\n' ' ' && printf '\n' || true
}

if [[ "${MODE}" != "--offline-check" ]]; then
  step_banner "PREFLIGHT: CPU PINNING GUARD + UNIFIED MEMORY / TTM / VRAM / GTT CHECK"
  ALLOWED_SPEC="${FWE_ALLOWED_CPUS:-12-15,28-31}"
  taskset -pc "${ALLOWED_SPEC}" $$ >/dev/null
  ACTUAL_CPUS="$(awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)"
  printf 'PREFLIGHT_CPUS_ALLOWED_LIST=%s (requested=%s)\n' "${ACTUAL_CPUS}" "${ALLOWED_SPEC}"

  python3 - "${ACTUAL_CPUS}" "${ALLOWED_SPEC}" <<'PY'
import sys

def expand(spec: str) -> set[int]:
    out: set[int] = set()
    for part in spec.strip().split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return out

actual = expand(sys.argv[1])
allowed = expand(sys.argv[2])
forbidden = sorted(actual - allowed)
if not actual or forbidden:
    sys.stderr.write(f"FATAL: process allowed on forbidden CPUs {forbidden} (actual={sorted(actual)})\n")
    sys.exit(1)
print(f"PREFLIGHT_CPU_ISOLATION_VERIFIED={','.join(str(c) for c in sorted(actual))}")
PY

  if [[ -r /sys/module/ttm/parameters/pages_limit ]]; then
    PAGES_LIMIT="$(cat /sys/module/ttm/parameters/pages_limit)"
    python3 - "${PAGES_LIMIT}" <<'PY'
import sys
pages = int(sys.argv[1].strip())
gib = (pages * 4096) / (1024 ** 3)
print(f"PREFLIGHT_TTM_PAGES_LIMIT={pages} ({gib:.2f} GiB)")
PY
  else
    echo "PREFLIGHT_TTM_PAGES_LIMIT=UNREADABLE"
  fi

  for card_dir in /sys/class/drm/card*/device; do
    [[ -d "${card_dir}" ]] || continue
    card_name="$(basename "$(dirname "${card_dir}")")"
    for f in mem_info_vram_total mem_info_vram_used mem_info_vis_vram_total mem_info_gtt_total mem_info_gtt_used; do
      if [[ -r "${card_dir}/${f}" ]]; then
        val="$(cat "${card_dir}/${f}")"
        python3 - "${card_name}" "${f}" "${val}" <<'PY'
import sys
card, field, raw = sys.argv[1], sys.argv[2], int(sys.argv[3].strip())
print(f"PREFLIGHT_DRM_{card}_{field}={raw} ({raw / (1024 ** 3):.2f} GiB)")
PY
      fi
    done
  done

  grep -E '^(MemTotal|MemFree|MemAvailable|Cached|SwapTotal):' /proc/meminfo
  if [[ -r /sys/fs/cgroup/memory.max ]]; then
    printf 'PREFLIGHT_CGROUP_MEMORY_MAX=%s\n' "$(cat /sys/fs/cgroup/memory.max)"
  fi
  ls -la /dev/kfd /dev/dri

  MEM_AVAIL_KB="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
  if (( MEM_AVAIL_KB < 16 * 1024 * 1024 )); then
    echo "FATAL: MemAvailable (${MEM_AVAIL_KB} kB) is below 16 GiB safety floor; aborting window" >&2
    exit 1
  fi

  step_banner "ROCM 10.2.0 USERSPACE & KFD AGENT INVENTORY"
  dpkg-query -W -f='ROCM_PKG_${Package}=${Version}\n' amdrocm-runtime10.2 amdrocm-core-sdk10.2-gfx1151 2>/dev/null || true
  hipcc --version | head -n 2
  ls -la /opt/rocm/lib/libhiprtc.so* /opt/rocm/lib/libamdhip64.so* /opt/rocm/core-10.2/lib/libhiprtc.so* 2>/dev/null || true
  rocminfo | grep -E '^[[:space:]]+(Name:|Marketing Name:|Uuid:|Wavefront Size:|Workgroup Max Size:|Segment:|Size:|Flags:)' || rocminfo
fi

step_banner "BUILD: COMPILING SELF-CONTAINED HIP WINDOW PROBE"
g++ -O2 -std=c++20 -Wall -Wextra -Werror -D__HIP_PLATFORM_AMD__ \
  -I/opt/rocm/include "${PROBE_DIR}/hip_window_probe.cpp" \
  -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -lhiprtc -lpthread \
  -o "${WORK_DIR}/hip_window_probe"

if [[ "${MODE}" == "--offline-check" ]]; then
  "${WORK_DIR}/hip_window_probe" --offline-check "${PRELUDE_PATH}" "${WORK_DIR}/arith"
  cp "${WORK_DIR}/arith/probe_default.co" "${WORK_DIR}/arith/arith_hiprtc_default.co"
  cp "${WORK_DIR}/arith/probe_engine_wgp.co" "${WORK_DIR}/arith/arith_fwe_engine.co"
  cp "${WORK_DIR}/arith/probe_ftz.co" "${WORK_DIR}/arith/arith_neg_ftz.co"
else
  step_banner "HIPRTC RUNTIME COMPILE, MODULE LOAD, LAUNCH & IEEE-LANE32 Q8_0 BIT VERIFY"
  "${WORK_DIR}/hip_window_probe" device-rtc "${PRELUDE_PATH}"
  print_peak_rss

  step_banner "1-GIB MMAP DOUBLE-REGISTER + 4-GIB ALLOCATOR & CPU BANDWIDTH SWEEP"
  "${WORK_DIR}/hip_window_probe" allocator-bw "${PRELUDE_PATH}" "${SHM_DIR}"
  if command -v rocm-bandwidth-test >/dev/null 2>&1; then
    rocm-bandwidth-test || true
  else
    echo "BW_ROCM_BANDWIDTH_TEST=NOT_SHIPPED_IN_ROCM_10_2_IMAGE (covered by hipMemcpy sweep above)"
  fi
  print_peak_rss

  step_banner "HIPRTC ARITHMETIC, DENORMAL, SUDOT4 & SPECIAL-FUNCTION PROBES"
  "${WORK_DIR}/hip_window_probe" arith-profile "${PRELUDE_PATH}" "${WORK_DIR}/arith"
fi

step_banner "ISA VERIFICATION: HIPRTC ELF DISASSEMBLY & HIPCC --SAVE-TEMPS"
echo "--- hipRTC default ELF (fwe_probe_raw_mad_only) ---"
llvm-objdump -d --mcpu=gfx1151 "${WORK_DIR}/arith/arith_hiprtc_default.co" \
  | awk '/<fwe_probe_raw_mad_only>:/,/^$/' \
  | grep -E '([sv]|v_dual)_(fma|fmac|fmaak|fmamk|mul|add)_f32'

echo "--- hipRTC fwe HipOptions ELF (-ffp-contract=off, fwe_probe_raw_mad_only) ---"
ENGINE_RAW_ISA="$(llvm-objdump -d --mcpu=gfx1151 "${WORK_DIR}/arith/arith_fwe_engine.co" \
  | awk '/<fwe_probe_raw_mad_only>:/,/^$/' \
  | grep -E '([sv]|v_dual)_(fma|fmac|fmaak|fmamk|mul|add)_f32')"
printf '%s\n' "${ENGINE_RAW_ISA}"
if printf '%s\n' "${ENGINE_RAW_ISA}" | grep -q -E '([sv]|v_dual)_(fma|fmac|fmaak|fmamk)_f32'; then
  echo "FATAL: hipRTC with -ffp-contract=off emitted contracted FMA in fwe_probe_raw_mad_only!" >&2
  exit 1
fi

echo "--- hipRTC fwe HipOptions ELF (fwe_probe_q8_0_row_dot) ---"
llvm-objdump -d --mcpu=gfx1151 "${WORK_DIR}/arith/arith_fwe_engine.co" \
  | awk '/<fwe_probe_q8_0_row_dot>:/,/^$/' \
  | grep -E '([sv]|v_dual)_(fma|fmac|mul|add)_f32|v_dot4_i32_i'

cat > "${WORK_DIR}/arith_save_temps.hip" <<'EOF'
#include <hip/hip_runtime.h>
extern "C" __global__ void unfused_valu_mad(const float* a, const float* b, const float* c, float* out) {
    unsigned i = threadIdx.x;
    out[i] = a[i] * b[i] + c[i];
}
extern "C" __global__ void explicit_fma_and_sudot4(
    const float* a, const float* b, const float* c,
    const int* qa, const int* qb, float* out, int* iout
) {
    unsigned i = threadIdx.x;
    out[i] = __builtin_fmaf(a[i], b[i], c[i]);
    iout[i] = __builtin_amdgcn_sudot4(true, qa[i], true, qb[i], 0, false);
}
EOF

(
  cd "${WORK_DIR}/save_default"
  hipcc --save-temps -O2 --offload-arch=gfx1151 -c ../arith_save_temps.hip -o probe.o
  echo "--- hipcc --save-temps default (*gfx1151*.s) ---"
  grep -E '([sv]|v_dual)_(fma|fmac|mul|add)_f32|v_dot4_i32_iu8|\.amdhsa_float_denorm_mode_32' ./*gfx1151*.s
)
(
  cd "${WORK_DIR}/save_engine"
  hipcc --save-temps -O2 -ffp-contract=off -fno-gpu-flush-denormals-to-zero -mno-cumode \
    --offload-arch=gfx1151 -c ../arith_save_temps.hip -o probe.o
  echo "--- hipcc --save-temps fwe HipOptions (*gfx1151*.s) ---"
  grep -E '([sv]|v_dual)_(fma|fmac|mul|add)_f32|v_dot4_i32_iu8|\.amdhsa_float_denorm_mode_32' ./*gfx1151*.s
)
(
  cd "${WORK_DIR}/save_ftz"
  hipcc --save-temps -O2 -ffp-contract=off -fgpu-flush-denormals-to-zero -mno-cumode \
    --offload-arch=gfx1151 -c ../arith_save_temps.hip -o probe.o
  echo "--- hipcc --save-temps FTZ negative control (*gfx1151*.s) ---"
  grep -E '\.amdhsa_float_denorm_mode_32' ./*gfx1151*.s
)

print_peak_rss
step_banner "ALL REQUESTED HIP MEASUREMENT STEPS COMPLETED CLEANLY"
