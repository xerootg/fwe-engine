#![forbid(unsafe_code)]
//! Shared GPU device-kernel translation units, entry-point descriptors, and per-vendor preludes.
//!
//! CUDA (`NVRTC`) and HIP (`hipRTC`) compile the exact same device `.cu` units under `kernels/`,
//! differing only in the per-vendor prelude (`prelude_cuda.cuh` vs `prelude_hip.cuh`) prepended
//! through [`fwe_core::backend::KernelBundle::prelude`]. Zero host C++, zero external headers, and
//! zero `unsafe` code live in this crate.

use core::ffi::CStr;

use fwe_core::backend::{DeviceTarget, KernelBundle, KernelUnit};

/// Hardware GPU toolchain family selecting the vendor prelude for shared `.cu` units.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuVendor {
    /// NVIDIA CUDA runtime compilation (`NVRTC` -> PTX).
    Cuda,
    /// AMD ROCm HIP runtime compilation (`hipRTC` -> per-gfx code object).
    Hip,
}

/// Per-vendor prelude for NVIDIA `NVRTC` (`FWE_WARP`, 64-bit `fwe_lane_mask_t`, warp-sync
/// shuffles, `fwe_f16_to_f32`, `fwe_dp4a`, `fwe_ldg`, bit-casts, and `fwe_fma_*`).
pub const CUDA_PRELUDE: &str = include_str!("../kernels/prelude_cuda.cuh");

/// Per-vendor prelude for AMD `hipRTC` (`HIP_ENABLE_WARP_SYNC_BUILTINS`, `FWE_WARP`, 64-bit
/// `fwe_lane_mask_t`, warp-sync shuffles, `fwe_f16_to_f32`, `fwe_dp4a`, `fwe_ldg`, bit-casts, and
/// `fwe_fma_*`).
pub const HIP_PRELUDE: &str = include_str!("../kernels/prelude_hip.cuh");

/// Warp-striped GEMV K-column kernels for every quantized weight format.
#[allow(clippy::panic)]
pub const GEMV_UNIT: KernelUnit =
    match KernelUnit::new("qwen35_gemv.cu", include_str!("../kernels/qwen35_gemv.cu")) {
        Ok(unit) => unit,
        Err(_) => panic!("embedded qwen35_gemv.cu unit must be non-empty"),
    };

/// Attention, KV-cache, and GDN state kernels.
#[allow(clippy::panic)]
pub const STATE_UNIT: KernelUnit = match KernelUnit::new(
    "qwen35_state.cu",
    include_str!("../kernels/qwen35_state.cu"),
) {
    Ok(unit) => unit,
    Err(_) => panic!("embedded qwen35_state.cu unit must be non-empty"),
};

/// Serial reference decode-attention kernel for `fwe bench-qsa`.
#[allow(clippy::panic)]
pub const QSA_BENCH_UNIT: KernelUnit =
    match KernelUnit::new("qsa_bench.cu", include_str!("../kernels/qsa_bench.cu")) {
        Ok(unit) => unit,
        Err(_) => panic!("embedded qsa_bench.cu unit must be non-empty"),
    };

/// Complete ordered list of shared device translation units.
pub const SHARED_KERNEL_UNITS: [KernelUnit; 3] = [GEMV_UNIT, STATE_UNIT, QSA_BENCH_UNIT];

/// Every `extern "C" __global__` entry point exported across [`SHARED_KERNEL_UNITS`].
pub const SHARED_ENTRY_POINTS: [&CStr; 24] = [
    c"fwe_gemv_f32_k_col",
    c"fwe_gemv_q8_0_k_col",
    c"fwe_gemv_iq4_nl_k_col",
    c"fwe_gemv_iq4_xs_k_col",
    c"fwe_gemv_q2_k_k_col",
    c"fwe_gemv_q4_k_k_col",
    c"fwe_gemv_q5_k_k_col",
    c"fwe_gemv_q6_k_k_col",
    c"fwe_gemv_iq3_xxs_k_col",
    c"fwe_gemv_iq3_s_k_col",
    c"fwe_swiglu_mul_in_place",
    c"fwe_sigmoid_scale_cols_in_place",
    c"fwe_hc_extract_and_scale_silu",
    c"fwe_hc_gates_mean_and_alpha",
    c"fwe_kv_append_f32",
    c"fwe_kv_append_f16",
    c"fwe_kv_append_q8_0",
    c"fwe_qsa_score",
    c"fwe_qsa_prep",
    c"fwe_qsa_recur",
    c"fwe_qsa_indexer_score",
    c"fwe_gdn_conv1d_silu",
    c"fwe_gdn_recurrent_step",
    c"fwe_qsa_reference_decode_q8_0",
];

/// Required hardware lane width for every shared kernel unit in [`SHARED_KERNEL_UNITS`].
pub const REQUIRED_WARP_LANES: u32 = 32;

/// Returns the vendor prelude for `vendor` when `target` satisfies [`REQUIRED_WARP_LANES`].
#[must_use]
pub fn vendor_prelude(vendor: GpuVendor, target: &dyn DeviceTarget) -> &'static str {
    if target.lane_width() != REQUIRED_WARP_LANES {
        return "#error \"fwe shared GPU kernels require 32-lane warp/wave32 execution\"\n";
    }
    match vendor {
        GpuVendor::Cuda => CUDA_PRELUDE,
        GpuVendor::Hip => HIP_PRELUDE,
    }
}

/// Shared [`KernelBundle`] parameterized by [`GpuVendor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedGpuKernelBundle {
    vendor: GpuVendor,
}

impl SharedGpuKernelBundle {
    /// Constructs the shared kernel bundle for `vendor`.
    #[must_use]
    pub const fn new(vendor: GpuVendor) -> Self {
        Self { vendor }
    }

    /// Shared kernel bundle configured with [`CUDA_PRELUDE`].
    #[must_use]
    pub const fn cuda() -> Self {
        Self::new(GpuVendor::Cuda)
    }

    /// Shared kernel bundle configured with [`HIP_PRELUDE`].
    #[must_use]
    pub const fn hip() -> Self {
        Self::new(GpuVendor::Hip)
    }

    /// Selected vendor prelude family.
    #[must_use]
    pub const fn vendor(self) -> GpuVendor {
        self.vendor
    }
}

impl KernelBundle for SharedGpuKernelBundle {
    fn units(&self) -> &[KernelUnit] {
        &SHARED_KERNEL_UNITS
    }

    fn entry_points(&self) -> &[&'static CStr] {
        &SHARED_ENTRY_POINTS
    }

    fn prelude(&self, target: &dyn DeviceTarget) -> &str {
        vendor_prelude(self.vendor, target)
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::process::{Command, Stdio};

    use super::*;

    /// Minimal C++17 host syntax-check prelude supplying CUDA/HIP execution-space qualifiers,
    /// built-in thread coordinates, math builtins, and the `FWE_*` / `fwe_*` prelude surface so
    /// the system C++ compiler (`c++ -fsyntax-only`) parses every shared `.cu` translation unit
    /// without a GPU SDK.
    const HOST_PARSE_SHIM: &str = r#"
#include <cmath>
#include <cstdint>

#define __global__
#define __device__
#define __shared__
#define __constant__
#define __forceinline__ inline
#define __restrict__
#define __align__(n) __attribute__((aligned(n)))

struct dim3 { unsigned int x, y, z; };
extern const dim3 blockIdx;
extern const dim3 blockDim;
extern const dim3 threadIdx;

struct alignas(16) float4 { float x, y, z, w; };

static inline void __syncthreads() {}

typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define FWE_WARP 32u

typedef unsigned long long fwe_lane_mask_t;
constexpr fwe_lane_mask_t FWE_FULL_MASK = 0xffffffffffffffffull;

template <typename T>
inline T fwe_ldg(const T* p) { return *p; }

template <typename T>
inline T fwe_shfl_sync(fwe_lane_mask_t, T val, int, int = (int)FWE_WARP) { return val; }

template <typename T>
inline T fwe_shfl_down_sync(fwe_lane_mask_t, T val, unsigned int, int = (int)FWE_WARP) { return val; }

template <typename T>
inline T fwe_shfl_xor_sync(fwe_lane_mask_t, T val, int, int = (int)FWE_WARP) { return val; }

inline fwe_lane_mask_t fwe_ballot_sync(fwe_lane_mask_t, int pred) { return pred ? 1ull : 0ull; }

inline u32 fwe_popc32(u32 x) { return (u32)__builtin_popcount(x); }

inline float fwe_uint_as_float(u32 bits) { return __builtin_bit_cast(float, bits); }
inline u32 fwe_float_as_uint(float x) { return __builtin_bit_cast(u32, x); }
inline float fwe_int_as_float(int bits) { return __builtin_bit_cast(float, bits); }

inline float fwe_f16_to_f32(u16 bits) {
    u32 sign = ((u32)(bits >> 15)) << 31;
    u32 exp  = (u32)((bits >> 10) & 0x1fu);
    u32 frac = (u32)(bits & 0x03ffu);
    u32 f32_bits = (exp == 0u) ? sign : ((exp == 31u)
        ? (sign | (0xffu << 23) | (frac << 13))
        : (sign | ((exp + (127u - 15u)) << 23) | (frac << 13)));
    return fwe_uint_as_float(f32_bits);
}

inline int fwe_dp4a(int a, int b, int c) {
    const i8* a8 = (const i8*)&a;
    const i8* b8 = (const i8*)&b;
    return c + (int)a8[0] * (int)b8[0] + (int)a8[1] * (int)b8[1]
             + (int)a8[2] * (int)b8[2] + (int)a8[3] * (int)b8[3];
}

inline bool fwe_isfinite_f32(float x) {
    return (fwe_float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}

inline float fwe_fma_f32(float a, float b, float c) { return std::fma(a, b, c); }
inline double fwe_fma_f64(double a, double b, double c) { return std::fma(a, b, c); }

inline float fwe_warp_reduce_sum_xor_f32(float val) {
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 16);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 8);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 4);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 2);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 1);
    return val;
}

using std::exp;
using std::expf;
using std::fabsf;
using std::fmaxf;
using std::fminf;
using std::log1p;
using std::rintf;
using std::sqrt;
using std::sqrtf;
"#;

    fn syntax_check_unit(unit: &KernelUnit) -> Result<(), String> {
        let mut child = Command::new("c++")
            .args([
                "-fsyntax-only",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Wno-unknown-pragmas",
                "-x",
                "c++",
                "-",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|err| format!("failed to spawn `c++` for {}: {err}", unit.name()))?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(HOST_PARSE_SHIM.as_bytes())
                .and_then(|()| stdin.write_all(b"\n#line 1 \""))
                .and_then(|()| stdin.write_all(unit.name().as_bytes()))
                .and_then(|()| stdin.write_all(b"\"\n"))
                .and_then(|()| stdin.write_all(unit.source().as_bytes()))
                .map_err(|err| format!("failed piping {} into `c++`: {err}", unit.name()))?;
        }

        let out = child
            .wait_with_output()
            .map_err(|err| format!("failed waiting on `c++` for {}: {err}", unit.name()))?;
        if out.status.success() {
            Ok(())
        } else {
            Err(format!(
                "`c++ -fsyntax-only` rejected {} ({}):\n{}",
                unit.name(),
                out.status,
                String::from_utf8_lossy(&out.stderr)
            ))
        }
    }

    #[test]
    fn parse_only_gemv_unit() -> Result<(), String> {
        syntax_check_unit(&GEMV_UNIT)
    }

    #[test]
    fn parse_only_state_unit() -> Result<(), String> {
        syntax_check_unit(&STATE_UNIT)
    }

    #[test]
    fn parse_only_qsa_bench_unit() -> Result<(), String> {
        syntax_check_unit(&QSA_BENCH_UNIT)
    }

    #[test]
    fn parse_only_rejects_broken_unit_and_undeclared_vendor_intrinsics()
    -> Result<(), fwe_core::backend::KernelUnitError> {
        let broken = KernelUnit::new(
            "broken.cu",
            "extern \"C\" __global__ void bad(float* out) { out[0] = undeclared_symbol(1.0f); }",
        )?;
        assert!(syntax_check_unit(&broken).is_err());
        Ok(())
    }

    #[test]
    fn vendor_bundles_expose_distinct_preludes_and_refuse_non_32_lane_targets() {
        #[derive(Debug)]
        struct MockTarget(u32);
        impl DeviceTarget for MockTarget {
            fn id(&self) -> &str {
                "mock"
            }
            fn lane_width(&self) -> u32 {
                self.0
            }
            fn shared_bytes(&self) -> usize {
                49_152
            }
            fn unified_memory(&self) -> bool {
                true
            }
        }

        let cuda = SharedGpuKernelBundle::cuda();
        let hip = SharedGpuKernelBundle::hip();
        assert_eq!(cuda.vendor(), GpuVendor::Cuda);
        assert_eq!(hip.vendor(), GpuVendor::Hip);
        assert_eq!(cuda.units().len(), 3);
        assert_eq!(hip.units(), cuda.units());
        assert_eq!(cuda.entry_points().len(), 24);
        assert_eq!(hip.entry_points(), cuda.entry_points());

        let wave32 = MockTarget(32);
        assert_eq!(cuda.prelude(&wave32), CUDA_PRELUDE);
        assert_eq!(hip.prelude(&wave32), HIP_PRELUDE);
        assert_ne!(cuda.prelude(&wave32), hip.prelude(&wave32));

        let wave64 = MockTarget(64);
        assert!(cuda.prelude(&wave64).contains("#error"));
        assert!(hip.prelude(&wave64).contains("#error"));
    }
}
