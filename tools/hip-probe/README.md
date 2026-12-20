# ROCm 10.2.0 unified-APU measurement rig

Self-contained hardware probe and Kubernetes pod manifest for characterizing a wave32 AMD RDNA 3.5
APU (`gfx1151`) under the ROCm 10.2.0 userspace (`docker.io/rocm/dev-ubuntu-24.04:10.2.0-full`)
in a single short window without host shell access, external network fetches, or host filesystem
mounts.

| File | Role |
|---|---|
| `hip_window_probe.cpp` | Self-contained host/device probe linked against `libamdhip64.so` and `libhiprtc.so`: device attribute dump and `hipRTC` `IeeeLane32` `Q8_0` row-dot verification (`device-rtc`), 1 GiB read-only `mmap` double-registration check plus 4 GiB allocator and CPU streaming-read bandwidth sweep (`allocator-bw`), and SALU/VALU contraction, IEEE subnormal, `sudot4`, and `fwe_ieee_rcp_f32` / `fwe_ieee_exp_f32` boundary probes (`arith-profile`). |
| `run_window.sh` | Batched runner executing CPU-affinity isolation (`taskset`), read-only TTM/VRAM/GTT/`MemAvailable` inspection, `rocminfo` / `hipcc` / `libhiprtc.so` userspace inventory, all three `hip_window_probe` stages, `llvm-objdump -d --mcpu=gfx1151` disassembly of the `hipRTC` code objects, and `hipcc --save-temps` ISA verification. |
| `render_manifest.py` | Bundles `run_window.sh`, `hip_window_probe.cpp`, and `crates/backend-gpu-kernels/kernels/prelude_hip.cuh` into `measurement-pod.yaml` (`--check` verifies the committed manifest matches the sources). |
| `measurement-pod.yaml` | Multi-document Kubernetes `ConfigMap` + `Pod` manifest (`amd.com/gpu: 1`, `kimi-k3/reserved` toleration, `32Gi` memory cap, CPUs pinned to `12-15,28-31`, placeholder `nodeName: "<TARGET_AMD_GPU_NODE>"`). |

## Offline container check (no GPU required)

```sh
docker run --rm \
  -v "$PWD:/w:ro" \
  docker.io/rocm/dev-ubuntu-24.04:10.2.0-full \
  /bin/bash /w/tools/hip-probe/run_window.sh --offline-check
```

## Batched measurement window execution

Substitute `<TARGET_AMD_GPU_NODE>` and `<namespace>` at apply time (never commit a cluster node
name or address to this repository):

```sh
sed 's/<TARGET_AMD_GPU_NODE>/<node-name>/' tools/hip-probe/measurement-pod.yaml \
  | kubectl -n <namespace> apply -f -
kubectl -n <namespace> wait --for=condition=Ready pod/fwe-hip-window-probe --timeout=180s || true
kubectl -n <namespace> logs -f pod/fwe-hip-window-probe
kubectl -n <namespace> delete -f tools/hip-probe/measurement-pod.yaml --ignore-not-found
```

## Per-stage runtime and peak memory

| Stage | Command inside `run_window.sh` | Estimated time | Peak memory |
|---|---|---|---|
| Preflight & unified memory check | `taskset` CPU guard + `/sys/module/ttm/parameters/pages_limit` + `/sys/class/drm/card*/device/mem_info_*` + `/proc/meminfo` | 0.1 min | 0.05 GiB |
| ROCm 10.2.0 userspace & KFD inventory | `dpkg-query`, `hipcc --version`, `ls /opt/rocm/lib/libhiprtc.so*`, `rocminfo` | 0.2 min | 0.25 GiB |
| `hipRTC` compile, launch & `IeeeLane32` `Q8_0` bit check | `hip_window_probe device-rtc prelude_hip.cuh` (cold + warm `-mno-cumode` & `-mcumode`, 64 rows, K=2048) | 0.5 min | 0.60 GiB |
| 1 GiB `mmap` double-register + 4 GiB allocator & CPU bandwidth sweep | `hip_window_probe allocator-bw prelude_hip.cuh /work-shm` (`hipMalloc`, explicit `hipHostMalloc` coherent/non-coherent, `hipHostRegister` over `mmap`, `hipMallocManaged`, 1 GiB `hipMemcpy`, 4T/8T CPU STREAM) | 1.5 min | 5.00 GiB |
| Arithmetic, subnormal, `sudot4` & ISA disassembly check | `hip_window_probe arith-profile` + `llvm-objdump -d --mcpu=gfx1151` + `hipcc --save-temps -O2 --offload-arch=gfx1151` | 0.7 min | 0.80 GiB |
| **Total single-pod batch** | `/usr/bin/taskset -c 12-15,28-31 /bin/bash /probes/run_window.sh` | **~3.0 min** (excl. image pull) | **~5.00 GiB** (`32Gi` pod limit) |
