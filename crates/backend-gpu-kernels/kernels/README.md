# Shared GPU Device Kernels and Vendor Preludes

Device-side `.cu` translation units and per-vendor preludes live in this directory and obey one
strict boundary:

- Shared `.cu` files (`qwen35_gemv.cu`, `qwen35_state.cu`, `qsa_bench.cu`, `glm_mmvq.cu`, `fwe_device_probe.cu`) contain only minimal
  `extern "C" __global__` compute loops and `__device__` helpers written against the portable
  `FWE_*` / `fwe_*` prelude contract.
- Zero C++ host orchestration, zero external `#include` headers, zero inline vendor ISA assembly,
  and zero vendor BLAS runtime state appear in the shared `.cu` units.
- Vendor differences (`FWE_WARP`, 64-bit `fwe_lane_mask_t`, warp-sync shuffle intrinsics,
  `fwe_f16_to_f32`, `fwe_dp4a`, `fwe_ldg`, bit-casts, and `fwe_fma_*`) live exclusively in
  `prelude_cuda.cuh` and `prelude_hip.cuh`, prepended at runtime compile time (`NVRTC` / `hipRTC`)
  through `fwe_core::backend::KernelBundle::prelude`.
