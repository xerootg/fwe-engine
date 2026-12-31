# Shared GPU Device Kernels and Vendor Preludes

Device-side `.cu` translation units and per-vendor preludes live in this directory and obey one
strict boundary:

- Shared `.cu` files (`qwen35_gemv.cu`, `qwen35_state.cu`, `qsa_bench.cu`, `glm_mmvq.cu`,
  `glm_small.cu`, `glm_kda.cu`, `glm_mla_indexer.cu`, `glm_moe_tile.cu`, `fwe_device_probe.cu`)
  contain only minimal `extern "C" __global__` compute loops and `__device__` helpers written
  against the portable `FWE_*` / `fwe_*` prelude contract.
- Zero C++ host orchestration, zero external `#include` headers, zero inline vendor ISA assembly,
  and zero vendor BLAS runtime state appear in the shared `.cu` units.
- Vendor differences (`FWE_WARP`, 64-bit `fwe_lane_mask_t`, warp-sync shuffle intrinsics,
  `fwe_f16_to_f32`, `fwe_f32_to_f16`, `fwe_dp4a`, `fwe_mma_i32_16x16x{32,16}_s8`, `fwe_ldg`,
  bit-casts, `fwe_fma_*`, and `fwe_ieee_*`) live exclusively in `prelude_cuda.cuh` and
  `prelude_hip.cuh`, prepended at runtime compile time (`NVRTC` / `hipRTC`) through
  `fwe_core::backend::KernelBundle::prelude`.
