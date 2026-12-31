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
/// shuffles, `fwe_f16_to_f32`, `fwe_f32_to_f16`, `fwe_dp4a`, `fwe_ldg`, bit-casts, `fwe_fma_*`,
/// and `ieee-lane32@v1` `fwe_ieee_{add,sub,mul,max,rcp,exp,rsqrt}_f32`).
pub const CUDA_PRELUDE: &str = include_str!("../kernels/prelude_cuda.cuh");

/// Per-vendor prelude for AMD `hipRTC` (`HIP_ENABLE_WARP_SYNC_BUILTINS`, `FWE_WARP`, 64-bit
/// `fwe_lane_mask_t`, warp-sync shuffles, `fwe_f16_to_f32`, `fwe_f32_to_f16`, `fwe_dp4a`,
/// `fwe_ldg`, bit-casts, `fwe_fma_*`, and `ieee-lane32@v1`
/// `fwe_ieee_{add,sub,mul,max,rcp,exp,rsqrt}_f32`).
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

/// Dense `IeeeLane32` GEMV over `Q8_1`-encoded activations for all nine `IeeeDotWeight` weight
/// types, K columns 1..=8.
pub const GLM_MMVQ_UNIT: KernelUnit =
    match KernelUnit::new("glm_mmvq.cu", include_str!("../kernels/glm_mmvq.cu")) {
        Ok(unit) => unit,
        Err(_) => panic!("embedded glm_mmvq.cu unit must be non-empty"),
    };

/// Complete ordered list of shared device translation units.
pub const SHARED_KERNEL_UNITS: [KernelUnit; 4] =
    [GEMV_UNIT, STATE_UNIT, QSA_BENCH_UNIT, GLM_MMVQ_UNIT];

/// Device contract probe unit: executes the exactness-relevant hardware behavior the
/// `IeeeLane32` order is written against (unfused multiply-add, single-rounded explicit `fma`,
/// IEEE subnormal preservation, the signed 4-byte dot, the 32-lane wave) and writes one 32-bit
/// word per probe. Consumed by backends that run the probes at initialization; inputs are
/// [`DEVICE_PROBE_INPUTS`].
pub const DEVICE_PROBE_UNIT: KernelUnit = match KernelUnit::new(
    "fwe_device_probe.cu",
    include_str!("../kernels/fwe_device_probe.cu"),
) {
    Ok(unit) => unit,
    Err(_) => panic!("embedded fwe_device_probe.cu unit must be non-empty"),
};

/// Every `extern "C" __global__` entry point exported by [`DEVICE_PROBE_UNIT`].
pub const DEVICE_PROBE_ENTRY_POINTS: [&CStr; 2] =
    [c"fwe_device_probe_raw_mad", c"fwe_device_probe"];

/// Inputs fed to [`DEVICE_PROBE_UNIT`]: `a`, `b`, `c` for the multiply-add probes (chosen so the
/// single- and double-rounded results differ by exactly the `2^-46` tail), the subnormal
/// operands, and the signed-dot edge case.
pub const DEVICE_PROBE_INPUTS: [u32; 8] = [
    0x3f80_0001,
    0x3f80_0001,
    0xbf80_0002,
    0x0080_0000,
    0x0000_0001,
    0x40ff_7f80,
    0xc07f_7f80,
    0xffff_ffef,
];

/// Every `extern "C" __global__` entry point exported across [`SHARED_KERNEL_UNITS`].
pub const SHARED_ENTRY_POINTS: [&CStr; 34] = [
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
    c"fwe_gdn_recurrent_tile",
    c"fwe_qsa_reference_decode_q8_0",
    c"fwe_glm_quantize_q8_1",
    c"fwe_glm_gemv_q8_0_k_col",
    c"fwe_glm_gemv_q4_k_k_col",
    c"fwe_glm_gemv_q5_k_k_col",
    c"fwe_glm_gemv_q6_k_k_col",
    c"fwe_glm_gemv_q2_k_k_col",
    c"fwe_glm_gemv_q3_k_k_col",
    c"fwe_glm_gemv_iq2_xs_k_col",
    c"fwe_glm_gemv_iq3_xxs_k_col",
    c"fwe_glm_gemv_iq4_xs_k_col",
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
    use fwe_core::splitmix64::SplitMix64;

    /// Minimal host C++ stub supplying only `<math.h>`, CUDA/HIP execution-space qualifiers,
    /// built-in thread coordinates, `__syncthreads`, and the four 64-bit-mask HIP warp-sync
    /// builtins so `c++ -fsyntax-only` parses `HIP_PRELUDE` (`prelude_hip.cuh`) together with
    /// every shared `.cu` translation unit without a GPU SDK.
    const HOST_HIP_RUNTIME_STUB: &str = r#"
#include <math.h>

#define __global__
#define __device__
#define __shared__
#define __constant__
#if defined(__clang__)
#define __forceinline__ inline __attribute__((always_inline))
#else
#define __forceinline__ inline
#endif
#define __restrict__

struct dim3 { unsigned int x, y, z; };
extern const dim3 blockIdx;
extern const dim3 blockDim;
extern const dim3 threadIdx;

struct alignas(16) float4 { float x, y, z, w; };

inline void __syncthreads() {}

template <typename MaskT, typename T>
inline T __shfl_sync(MaskT, T val, int, int = 32) {
    static_assert(sizeof(MaskT) == 8, "HIP warp-sync mask must be 64-bit");
    return val;
}

template <typename MaskT, typename T>
inline T __shfl_down_sync(MaskT, T val, unsigned int, int = 32) {
    static_assert(sizeof(MaskT) == 8, "HIP warp-sync mask must be 64-bit");
    return val;
}

template <typename MaskT, typename T>
inline T __shfl_xor_sync(MaskT, T val, int, int = 32) {
    static_assert(sizeof(MaskT) == 8, "HIP warp-sync mask must be 64-bit");
    return val;
}

template <typename MaskT>
inline unsigned long long __ballot_sync(MaskT, int pred) {
    static_assert(sizeof(MaskT) == 8, "HIP warp-sync mask must be 64-bit");
    return pred ? 1ull : 0ull;
}
"#;

    fn syntax_check_unit_with_args(unit: &KernelUnit, extra_args: &[&str]) -> Result<(), String> {
        let mut cmd = Command::new("c++");
        cmd.args([
            "-fsyntax-only",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Wno-unknown-pragmas",
        ]);
        cmd.args(extra_args);
        cmd.args(["-x", "c++", "-"]);
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|err| format!("failed to spawn `c++` for {}: {err}", unit.name()))?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(HOST_HIP_RUNTIME_STUB.as_bytes())
                .and_then(|()| stdin.write_all(b"\n#line 1 \"prelude_hip.cuh\"\n"))
                .and_then(|()| stdin.write_all(HIP_PRELUDE.as_bytes()))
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

    fn syntax_check_unit(unit: &KernelUnit) -> Result<(), String> {
        syntax_check_unit_with_args(unit, &[])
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
    fn parse_only_glm_mmvq_unit() -> Result<(), String> {
        syntax_check_unit(&GLM_MMVQ_UNIT)
    }

    #[test]
    fn parse_only_rejects_broken_unit_and_wave64_targets()
    -> Result<(), fwe_core::backend::KernelUnitError> {
        let broken = KernelUnit::new(
            "broken.cu",
            "extern \"C\" __global__ void bad(float* out) { out[0] = undeclared_symbol(1.0f); }",
        )?;
        assert!(syntax_check_unit(&broken).is_err());
        assert!(syntax_check_unit_with_args(&QSA_BENCH_UNIT, &["-D__GFX8__=1"]).is_err());
        assert!(syntax_check_unit_with_args(&QSA_BENCH_UNIT, &["-D__GFX9__=1"]).is_err());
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
        assert_eq!(cuda.units().len(), 4);
        assert_eq!(hip.units(), cuda.units());
        assert_eq!(cuda.entry_points().len(), 34);
        assert_eq!(hip.entry_points(), cuda.entry_points());

        let wave32 = MockTarget(32);
        assert_eq!(cuda.prelude(&wave32), CUDA_PRELUDE);
        assert_eq!(hip.prelude(&wave32), HIP_PRELUDE);
        assert_ne!(cuda.prelude(&wave32), hip.prelude(&wave32));

        let wave64 = MockTarget(64);
        assert!(cuda.prelude(&wave64).contains("#error"));
        assert!(hip.prelude(&wave64).contains("#error"));
    }

    #[test]
    fn prelude_special_functions_equal_rust_ieee_lane32_bit_for_bit() -> Result<(), String> {
        use fwe_core::ieee_lane32::{ieee_exp_f32, ieee_max, ieee_rcp_f32, ieee_rsqrt_f32};
        use fwe_core::quant::f32_to_f16;
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        struct TempFiles {
            cpp: std::path::PathBuf,
            inp: std::path::PathBuf,
            bin: std::path::PathBuf,
        }
        impl Drop for TempFiles {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.cpp);
                let _ = std::fs::remove_file(&self.inp);
                let _ = std::fs::remove_file(&self.bin);
            }
        }

        // Assemble power-of-two, subnormal, mantissa-boundary, Cody-Waite range-reduction
        // boundary (`k * ln 2`, `(k + 0.5) * ln 2`), overflow/underflow, and special probes.
        let mut probes: Vec<u32> = Vec::with_capacity(4096);
        probes.extend_from_slice(&[
            0x0000_0000,
            0x8000_0000,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_0000,
            0x7f80_0001,
            0xffc0_1234,
            0x7f7f_ffff,
            0xff7f_ffff,
            0x0040_0000,
            0x0040_0001,
            0x42b1_7216,
            0x42b1_7217,
            0x42b1_7218,
            0x42b1_7219,
            0xc2cf_f1b3,
            0xc2cf_f1b4,
            0xc2cf_f1b5,
            0xc2cf_f1b6,
        ]);
        for e in -149..=127 {
            let base = if e >= -126 {
                ((e + 127) as u32) << 23
            } else {
                1u32 << (e + 149)
            };
            for delta in [-1i32, 0, 1] {
                let u = base.wrapping_add_signed(delta);
                probes.push(u);
                probes.push(0x8000_0000 | u);
            }
        }
        for exp_biased in [0u32, 1, 64, 126, 127, 128, 190, 253, 254] {
            for step in 0..=64u32 {
                let frac = if step == 64 {
                    0x007f_ffff
                } else {
                    step * (0x0080_0000 / 64)
                };
                let u = (exp_biased << 23) | frac;
                probes.push(u);
                probes.push(0x8000_0000 | u);
            }
        }
        let ln2 = core::f64::consts::LN_2;
        for k in -150..=129 {
            for center in [(k as f64) * ln2, ((k as f64) + 0.5) * ln2] {
                let base = (center as f32).to_bits();
                for delta in -2i32..=2 {
                    probes.push(base.wrapping_add_signed(delta));
                }
            }
        }

        let mut stdin_buf = String::with_capacity(probes.len() * 9);
        for &u in &probes {
            stdin_buf.push_str(&format!("{u:08x}\n"));
        }

        let driver_main = r#"
#include <stdio.h>
#include <stdint.h>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    FILE* fp = fopen(argv[1], "r");
    if (!fp) return 3;
    unsigned int u = 0;
    while (fscanf(fp, "%x", &u) == 1) {
        const float x = fwe_uint_as_float(u);
        const u32 rcp_u = fwe_float_as_uint(fwe_ieee_rcp_f32(x));
        const u32 exp_u = fwe_float_as_uint(fwe_ieee_exp_f32(x));
        const u32 rsqrt_u = fwe_float_as_uint(fwe_ieee_rsqrt_f32(x));
        const u32 max_p0 = fwe_float_as_uint(fwe_ieee_max_f32(x, 0.0f));
        const u32 max_n0 = fwe_float_as_uint(fwe_ieee_max_f32(-0.0f, x));
        const u32 max_nan = fwe_float_as_uint(fwe_ieee_max_f32(fwe_uint_as_float(0x7fc00001u), x));
        const u32 f16_u = (u32)fwe_f32_to_f16(x);
        printf("%08x %08x %08x %08x %08x %08x %08x %04x\n",
               u, rcp_u, exp_u, rsqrt_u, max_p0, max_n0, max_nan, f16_u);
    }
    fclose(fp);
    return 0;
}
"#;

        let cuda_runtime_stub = r#"
#include <math.h>

#define __global__
#define __device__
#define __shared__
#define __constant__
#if defined(__clang__)
#define __forceinline__ inline __attribute__((always_inline))
#else
#define __forceinline__ inline
#endif
#define __restrict__

struct dim3 { unsigned int x, y, z; };
extern const dim3 blockIdx;
extern const dim3 blockDim;
extern const dim3 threadIdx;

struct alignas(16) float4 { float x, y, z, w; };

inline void __syncthreads() {}

template <typename MaskT, typename T>
inline T __shfl_sync(MaskT, T val, int, int = 32) {
    static_assert(sizeof(MaskT) == 4, "CUDA warp-sync mask must be 32-bit");
    return val;
}

template <typename MaskT, typename T>
inline T __shfl_down_sync(MaskT, T val, unsigned int, int = 32) {
    static_assert(sizeof(MaskT) == 4, "CUDA warp-sync mask must be 32-bit");
    return val;
}

template <typename MaskT, typename T>
inline T __shfl_xor_sync(MaskT, T val, int, int = 32) {
    static_assert(sizeof(MaskT) == 4, "CUDA warp-sync mask must be 32-bit");
    return val;
}

template <typename MaskT>
inline unsigned int __ballot_sync(MaskT, int pred) {
    static_assert(sizeof(MaskT) == 4, "CUDA warp-sync mask must be 32-bit");
    return pred ? 1u : 0u;
}
"#;

        let qnan_probe = f32::from_bits(0x7fc0_0001);
        for (label, runtime_stub, vendor_extra, prelude_name, prelude_src) in [
            (
                "hip",
                HOST_HIP_RUNTIME_STUB,
                "",
                "prelude_hip.cuh",
                HIP_PRELUDE,
            ),
            (
                "cuda",
                cuda_runtime_stub,
                HOST_CUDA_BUILTINS_STUB,
                "prelude_cuda.cuh",
                CUDA_PRELUDE,
            ),
        ] {
            let tag = format!(
                "fwe_prelude_probe_{label}_{}_{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            );
            let dir = std::env::temp_dir();
            let files = TempFiles {
                cpp: dir.join(format!("{tag}.cpp")),
                inp: dir.join(format!("{tag}.in")),
                bin: dir.join(&tag),
            };

            let full_source = format!(
                "{runtime_stub}\n{vendor_extra}\n#line 1 \"{prelude_name}\"\n{prelude_src}\n{driver_main}"
            );
            std::fs::write(&files.cpp, full_source)
                .map_err(|e| format!("failed writing {label} probe C++ source: {e}"))?;
            std::fs::write(&files.inp, &stdin_buf)
                .map_err(|e| format!("failed writing {label} probe inputs file: {e}"))?;

            let compile = Command::new("c++")
                .args([
                    "-std=c++20",
                    "-O2",
                    "-ffp-contract=off",
                    "-Wall",
                    "-Wextra",
                    "-Wno-unknown-pragmas",
                ])
                .arg(&files.cpp)
                .arg("-lm")
                .arg("-o")
                .arg(&files.bin)
                .output()
                .map_err(|e| format!("failed spawning `c++` for {label} prelude probe: {e}"))?;
            if !compile.status.success() {
                return Err(format!(
                    "`c++` failed compiling {label} prelude probe ({}):\n{}",
                    compile.status,
                    String::from_utf8_lossy(&compile.stderr)
                ));
            }

            let run = Command::new(&files.bin)
                .arg(&files.inp)
                .output()
                .map_err(|e| format!("failed running compiled {label} prelude probe: {e}"))?;
            if !run.status.success() {
                return Err(format!(
                    "{label} prelude probe exited with {}: {}",
                    run.status,
                    String::from_utf8_lossy(&run.stderr)
                ));
            }

            let stdout = String::from_utf8_lossy(&run.stdout);
            let lines: Vec<&str> = stdout.lines().collect();
            if lines.len() != probes.len() {
                return Err(format!(
                    "{label}: expected {} probe output lines, got {}",
                    probes.len(),
                    lines.len()
                ));
            }

            for (&u, line) in probes.iter().zip(lines.iter()) {
                let parts: Vec<&str> = line.split_whitespace().collect();
                let [in_h, rcp_h, exp_h, rsqrt_h, mp0_h, mn0_h, mnan_h, f16_h] = parts[..] else {
                    return Err(format!("malformed {label} probe output line: {line}"));
                };
                let in_u = u32::from_str_radix(in_h, 16).map_err(|e| e.to_string())?;
                let got_rcp = u32::from_str_radix(rcp_h, 16).map_err(|e| e.to_string())?;
                let got_exp = u32::from_str_radix(exp_h, 16).map_err(|e| e.to_string())?;
                let got_rsqrt = u32::from_str_radix(rsqrt_h, 16).map_err(|e| e.to_string())?;
                let got_mp0 = u32::from_str_radix(mp0_h, 16).map_err(|e| e.to_string())?;
                let got_mn0 = u32::from_str_radix(mn0_h, 16).map_err(|e| e.to_string())?;
                let got_mnan = u32::from_str_radix(mnan_h, 16).map_err(|e| e.to_string())?;
                let got_f16 = u16::from_str_radix(f16_h, 16).map_err(|e| e.to_string())?;

                let x = f32::from_bits(u);
                let want_rcp = ieee_rcp_f32(x).to_bits();
                let want_exp = ieee_exp_f32(x).to_bits();
                let want_rsqrt = ieee_rsqrt_f32(x).to_bits();
                let want_mp0 = ieee_max(x, 0.0_f32).to_bits();
                let want_mn0 = ieee_max(-0.0_f32, x).to_bits();
                let want_mnan = ieee_max(qnan_probe, x).to_bits();
                let want_f16 = f32_to_f16(x);

                assert_eq!(in_u, u);
                assert_eq!(
                    got_rcp, want_rcp,
                    "{label} fwe_ieee_rcp_f32 mismatch at 0x{u:08x}: prelude=0x{got_rcp:08x} rust=0x{want_rcp:08x}"
                );
                assert_eq!(
                    got_exp, want_exp,
                    "{label} fwe_ieee_exp_f32 mismatch at 0x{u:08x}: prelude=0x{got_exp:08x} rust=0x{want_exp:08x}"
                );
                assert_eq!(
                    got_rsqrt, want_rsqrt,
                    "{label} fwe_ieee_rsqrt_f32 mismatch at 0x{u:08x}: prelude=0x{got_rsqrt:08x} rust=0x{want_rsqrt:08x}"
                );
                assert_eq!(
                    got_mp0, want_mp0,
                    "{label} fwe_ieee_max_f32(x, +0.0) mismatch at 0x{u:08x}: prelude=0x{got_mp0:08x} rust=0x{want_mp0:08x}"
                );
                assert_eq!(
                    got_mn0, want_mn0,
                    "{label} fwe_ieee_max_f32(-0.0, x) mismatch at 0x{u:08x}: prelude=0x{got_mn0:08x} rust=0x{want_mn0:08x}"
                );
                assert_eq!(
                    got_mnan, want_mnan,
                    "{label} fwe_ieee_max_f32(qnan, x) mismatch at 0x{u:08x}: prelude=0x{got_mnan:08x} rust=0x{want_mnan:08x}"
                );
                assert_eq!(
                    got_f16, want_f16,
                    "{label} fwe_f32_to_f16 mismatch at 0x{u:08x}: prelude=0x{got_f16:04x} rust=0x{want_f16:04x}"
                );
            }
        }
        Ok(())
    }

    const HOST_CUDA_BUILTINS_STUB: &str = r#"
template <typename T>
inline T __ldg(const T* p) { return *p; }

inline int __dp4a(int a, int b, int c) {
    const signed char* a8 = (const signed char*)&a;
    const signed char* b8 = (const signed char*)&b;
    return c + (int)a8[0] * (int)b8[0] + (int)a8[1] * (int)b8[1]
             + (int)a8[2] * (int)b8[2] + (int)a8[3] * (int)b8[3];
}

inline int __popc(unsigned int x) { return __builtin_popcount(x); }
inline int __clz(int x) { return x == 0 ? 32 : __builtin_clz((unsigned int)x); }
inline float __uint_as_float(unsigned int bits) { return __builtin_bit_cast(float, bits); }
inline unsigned int __float_as_uint(float x) { return __builtin_bit_cast(unsigned int, x); }
inline float __int_as_float(int bits) { return __builtin_bit_cast(float, bits); }

[[gnu::noinline]] float __fadd_rn(float a, float b) { return a + b; }
[[gnu::noinline]] float __fsub_rn(float a, float b) { return a - b; }
[[gnu::noinline]] float __fmul_rn(float a, float b) { return a * b; }
inline float __fmaf_rn(float a, float b, float c) { return fmaf(a, b, c); }
"#;

    #[test]
    fn preludes_warp_reduce_all_32_lanes_match_ieee_lane32_butterfly() -> Result<(), String> {
        use fwe_core::ieee_lane32::{butterfly_reduce_add_32, ieee_mul};
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        struct TempFiles {
            cpp: std::path::PathBuf,
            inp: std::path::PathBuf,
            bin: std::path::PathBuf,
        }
        impl Drop for TempFiles {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.cpp);
                let _ = std::fs::remove_file(&self.inp);
                let _ = std::fs::remove_file(&self.bin);
            }
        }

        // Build 32-lane probe vectors `(a[32], b[32])` covering:
        // - all-lane `-0.0` (`[-0.0; 32] -> -0.0`)
        // - stage-1 cancellation plus nonzero sub-ULP values across non-basis lanes (`3, 5, ...`)
        // - non-associative cancellation triples across every butterfly stage and partner lane
        // - dense pseudo-random 32-lane vectors with mixed exponents, signs, and subnormals
        let mut cases: Vec<([u32; 32], [u32; 32])> = Vec::new();
        let neg_zero = (-0.0_f32).to_bits();
        let pos_one = 1.0_f32.to_bits();
        cases.push(([neg_zero; 32], [pos_one; 32]));

        let mut c1_a = [0u32; 32];
        let mut c1_b = [pos_one; 32];
        c1_a[0] = 0x3f80_0001;
        c1_b[0] = 0x3f80_0001;
        c1_a[16] = 0xbf80_0002;
        c1_a[23] = 0x2800_0000; // non-basis lane 23 (`2^-47`) must reach every lane
        cases.push((c1_a, c1_b));

        let big = 1.0e8_f32.to_bits();
        let neg_big = (-1.0e8_f32).to_bits();
        for base_lane in [0usize, 3, 7, 13, 29] {
            for (m_cancel, m_tail) in [(16usize, 8usize), (8, 4), (4, 2), (2, 1)] {
                let mut a = [0u32; 32];
                let b = [pos_one; 32];
                a[base_lane] = big;
                a[base_lane ^ m_cancel] = neg_big;
                a[base_lane ^ m_tail] = pos_one;
                cases.push((a, b));
            }
        }

        let mut rng = SplitMix64::new(0x9e37_79b9_7f4a_7c15);
        let mut next_f32_bits = || -> u32 {
            let r = rng.next_u64();
            let sign = ((r >> 63) as u32) << 31;
            let exp_choice = ((r >> 55) & 0x3f) as u32;
            let exp = if exp_choice == 0 {
                0u32
            } else {
                96 + (exp_choice % 48)
            };
            let frac = ((r >> 24) as u32) & 0x007f_ffff;
            sign | (exp << 23) | frac
        };
        for _ in 0..24 {
            let mut a = [0u32; 32];
            let mut b = [0u32; 32];
            for lane in 0..32 {
                a[lane] = next_f32_bits();
                b[lane] = next_f32_bits();
            }
            cases.push((a, b));
        }

        let mut input_text = String::with_capacity(cases.len() * 64 * 9);
        for (a, b) in &cases {
            for lane in 0..32 {
                input_text.push_str(&format!("{:08x} {:08x} ", a[lane], b[lane]));
            }
            input_text.push('\n');
        }

        let barrier_stub = r#"
#include <barrier>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <thread>

#define __global__
#define __device__
#define __shared__
#define __constant__
#if defined(__clang__)
#define __forceinline__ inline __attribute__((always_inline))
#else
#define __forceinline__ inline
#endif
#define __restrict__

static std::barrier<> g_warp_barrier(32);
static float g_shfl_f32[32];
static thread_local unsigned int g_lane = 0;

template <typename MaskT, typename T>
inline T __shfl_sync(MaskT, T val, int src_lane, int width = 32) {
    g_shfl_f32[g_lane] = (float)val;
    g_warp_barrier.arrive_and_wait();
    const unsigned int base = g_lane & ~(unsigned int)(width - 1);
    const float out = g_shfl_f32[base | ((unsigned int)src_lane & (unsigned int)(width - 1))];
    g_warp_barrier.arrive_and_wait();
    return (T)out;
}

template <typename MaskT, typename T>
inline T __shfl_down_sync(MaskT, T val, unsigned int delta, int width = 32) {
    g_shfl_f32[g_lane] = (float)val;
    g_warp_barrier.arrive_and_wait();
    const unsigned int sub = g_lane & (unsigned int)(width - 1);
    const unsigned int src = (sub + delta < (unsigned int)width) ? (g_lane + delta) : g_lane;
    const float out = g_shfl_f32[src];
    g_warp_barrier.arrive_and_wait();
    return (T)out;
}

template <typename MaskT, typename T>
inline T __shfl_xor_sync(MaskT, T val, int lane_mask, int width = 32) {
    g_shfl_f32[g_lane] = (float)val;
    g_warp_barrier.arrive_and_wait();
    const unsigned int partner = g_lane ^ ((unsigned int)lane_mask & (unsigned int)(width - 1));
    const float out = g_shfl_f32[partner];
    g_warp_barrier.arrive_and_wait();
    return (T)out;
}

template <typename MaskT>
inline unsigned long long __ballot_sync(MaskT, int pred) { return pred ? 1ull : 0ull; }
"#;

        let driver_main = r#"
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    FILE* fp = fopen(argv[1], "r");
    if (!fp) return 3;
    float a[32], b[32];
    u32 out_bits[32];
    for (;;) {
        for (int i = 0; i < 32; ++i) {
            unsigned int ua = 0, ub = 0;
            if (fscanf(fp, "%x %x", &ua, &ub) != 2) {
                fclose(fp);
                return i == 0 ? 0 : 4;
            }
            a[i] = fwe_uint_as_float(ua);
            b[i] = fwe_uint_as_float(ub);
        }
        std::thread threads[32];
        for (unsigned int lane = 0; lane < 32; ++lane) {
            threads[lane] = std::thread([&, lane]() {
                g_lane = lane;
                const float sum = fwe_warp_reduce_sum_xor_f32(a[lane] * b[lane]);
                out_bits[lane] = fwe_float_as_uint(sum);
            });
        }
        for (auto& th : threads) th.join();
        for (int i = 0; i < 32; ++i) {
            printf("%08x%c", out_bits[i], i == 31 ? '\n' : ' ');
        }
    }
}
"#;

        for (label, vendor_extra, prelude_name, prelude_src) in [
            ("hip", "", "prelude_hip.cuh", HIP_PRELUDE),
            (
                "cuda",
                HOST_CUDA_BUILTINS_STUB,
                "prelude_cuda.cuh",
                CUDA_PRELUDE,
            ),
        ] {
            let tag = format!(
                "fwe_warp32_{label}_{}_{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            );
            let dir = std::env::temp_dir();
            let files = TempFiles {
                cpp: dir.join(format!("{tag}.cpp")),
                inp: dir.join(format!("{tag}.in")),
                bin: dir.join(&tag),
            };
            let full_source = format!(
                "{barrier_stub}\n{vendor_extra}\n#line 1 \"{prelude_name}\"\n{prelude_src}\n{driver_main}"
            );
            std::fs::write(&files.cpp, full_source)
                .map_err(|e| format!("failed writing {label} 32-lane probe C++: {e}"))?;
            std::fs::write(&files.inp, &input_text)
                .map_err(|e| format!("failed writing {label} 32-lane probe inputs: {e}"))?;

            let compile = Command::new("c++")
                .args([
                    "-std=c++20",
                    "-O2",
                    "-ffp-contract=off",
                    "-pthread",
                    "-Wall",
                    "-Wextra",
                    "-Wno-unknown-pragmas",
                ])
                .arg(&files.cpp)
                .arg("-lm")
                .arg("-o")
                .arg(&files.bin)
                .output()
                .map_err(|e| format!("failed spawning `c++` for {label} 32-lane probe: {e}"))?;
            if !compile.status.success() {
                return Err(format!(
                    "`c++` failed compiling {label} 32-lane probe ({}):\n{}",
                    compile.status,
                    String::from_utf8_lossy(&compile.stderr)
                ));
            }

            let run = Command::new(&files.bin)
                .arg(&files.inp)
                .output()
                .map_err(|e| format!("failed running {label} 32-lane probe: {e}"))?;
            if !run.status.success() {
                return Err(format!(
                    "{label} 32-lane probe exited with {}: {}",
                    run.status,
                    String::from_utf8_lossy(&run.stderr)
                ));
            }

            let stdout = String::from_utf8_lossy(&run.stdout);
            let lines: Vec<&str> = stdout.lines().collect();
            if lines.len() != cases.len() {
                return Err(format!(
                    "{label} 32-lane probe returned {} lines, expected {}",
                    lines.len(),
                    cases.len()
                ));
            }
            for (case_idx, ((a, b), line)) in cases.iter().zip(lines.iter()).enumerate() {
                let mut products = [0.0_f32; 32];
                for lane in 0..32 {
                    products[lane] = ieee_mul(f32::from_bits(a[lane]), f32::from_bits(b[lane]));
                }
                let expected = butterfly_reduce_add_32(products).to_bits();
                let words: Vec<&str> = line.split_whitespace().collect();
                if words.len() != 32 {
                    return Err(format!("malformed {label} 32-lane output line: {line}"));
                }
                for (lane, word) in words.iter().enumerate() {
                    let got = u32::from_str_radix(word, 16).map_err(|e| e.to_string())?;
                    assert_eq!(
                        got, expected,
                        "{label} prelude warp reduce mismatch on case {case_idx} lane {lane}: got=0x{got:08x} expected=0x{expected:08x}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn preludes_warp_reduce_resist_compiler_fma_contraction() -> Result<(), String> {
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        struct TempFiles {
            cpp: std::path::PathBuf,
            bin: std::path::PathBuf,
        }
        impl Drop for TempFiles {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.cpp);
                let _ = std::fs::remove_file(&self.bin);
            }
        }

        #[cfg(target_arch = "x86_64")]
        let (hw_fma_available, arch_fma_flag): (bool, Option<&str>) =
            if std::arch::is_x86_feature_detected!("fma") {
                (true, Some("-mfma"))
            } else {
                (false, None)
            };
        #[cfg(target_arch = "aarch64")]
        let (hw_fma_available, arch_fma_flag): (bool, Option<&str>) = (true, None);
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let (hw_fma_available, arch_fma_flag): (bool, Option<&str>) = (false, None);

        let stub_header = r#"
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#define __global__
#define __device__
#define __shared__
#define __constant__
#if defined(__clang__)
#define __forceinline__ inline __attribute__((always_inline))
#else
#define __forceinline__ inline
#endif
#define __restrict__

static float g_peers[33] = {};

template <typename MaskT, typename T>
inline T __shfl_sync(MaskT, T val, int, int = 32) { return val; }

template <typename MaskT, typename T>
inline T __shfl_down_sync(MaskT, T val, unsigned int, int = 32) { return val; }

template <typename MaskT>
inline float __shfl_xor_sync(MaskT, float, int lane_mask, int = 32) {
    return g_peers[lane_mask & 31];
}

template <typename MaskT>
inline unsigned long long __ballot_sync(MaskT, int pred) { return pred ? 1ull : 0ull; }
"#;

        // `run_prelude_reduce` calls the shipped prelude's `fwe_warp_reduce_sum_xor_f32(a * b)`;
        // `run_unprotected_reduce` uses raw `val += fwe_shfl_xor_sync(...)` inside the same
        // contracting translation unit so the compiler genuinely contracts `a * b + peer_16` into
        // hardware FMA when FMA codegen is enabled.
        let driver = r#"
static inline float raw_unprotected_warp_reduce(float val) {
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 16);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 8);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 4);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 2);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 1);
    return val;
}

[[gnu::noinline]] float run_prelude_reduce(float a, float b) {
    return fwe_warp_reduce_sum_xor_f32(a * b);
}

[[gnu::noinline]] float run_unprotected_reduce(float a, float b) {
    return raw_unprotected_warp_reduce(a * b);
}

int main() {
    const float a = fwe_uint_as_float(0x3f800001u); // 1 + 2^-23
    const float b = fwe_uint_as_float(0x3f800001u); // 1 + 2^-23
    g_peers[16] = fwe_uint_as_float(0xbf800002u);   // -(1 + 2^-22)
    const u32 got_prelude = fwe_float_as_uint(run_prelude_reduce(a, b));
    const u32 got_raw = fwe_float_as_uint(run_unprotected_reduce(a, b));
    printf("%08x %08x\n", got_prelude, got_raw);
    return 0;
}
"#;

        let run_case = |compiler_bin: &str,
                        contract_flag: &str,
                        label: &str,
                        vendor_extra: &str,
                        prelude_name: &str,
                        prelude_src: &str|
         -> Result<(), String> {
            let tag = format!(
                "fwe_contract_{label}_{}_{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            );
            let dir = std::env::temp_dir();
            let files = TempFiles {
                cpp: dir.join(format!("{tag}.cpp")),
                bin: dir.join(&tag),
            };
            let source = format!(
                "{stub_header}\n{vendor_extra}\n#line 1 \"{prelude_name}\"\n{prelude_src}\n{driver}"
            );
            std::fs::write(&files.cpp, source)
                .map_err(|e| format!("failed writing {label} contraction C++: {e}"))?;

            let mut cmd = Command::new(compiler_bin);
            cmd.args([
                "-std=c++20",
                "-O2",
                contract_flag,
                "-Wall",
                "-Wextra",
                "-Wno-unknown-pragmas",
            ]);
            if let Some(fma_flag) = arch_fma_flag {
                cmd.arg(fma_flag);
            }
            let compile = cmd
                .arg(&files.cpp)
                .arg("-lm")
                .arg("-o")
                .arg(&files.bin)
                .output()
                .map_err(|e| format!("failed spawning `{compiler_bin}` for {label}: {e}"))?;
            if !compile.status.success() {
                return Err(format!(
                    "`{compiler_bin}` failed compiling {label} contraction probe ({}):\n{}",
                    compile.status,
                    String::from_utf8_lossy(&compile.stderr)
                ));
            }
            let out = Command::new(&files.bin)
                .output()
                .map_err(|e| format!("failed executing {label} contraction probe: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "{label} contraction probe exited with {}: {}",
                    out.status,
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            let stdout = String::from_utf8_lossy(&out.stdout);
            let parts: Vec<&str> = stdout.split_whitespace().collect();
            let [prelude_h, raw_h] = parts[..] else {
                return Err(format!("malformed {label} contraction output: {stdout}"));
            };
            let got_prelude = u32::from_str_radix(prelude_h, 16).map_err(|e| e.to_string())?;
            let got_raw = u32::from_str_radix(raw_h, 16).map_err(|e| e.to_string())?;

            // Unfused `(1 + 2^-23)^2` rounds to `1 + 2^-22` and cancels `-(1 + 2^-22)` to `+0.0`
            // (`0x0000_0000`); contracted FMA retains `2^-46` (`0x2880_0000`).
            assert_eq!(
                got_prelude, 0x0000_0000,
                "{label} prelude warp reduce contracted under `{compiler_bin} {contract_flag}`: got 0x{got_prelude:08x}"
            );
            if hw_fma_available {
                assert_eq!(
                    got_raw, 0x2880_0000,
                    "{label} negative control failed to contract under `{compiler_bin} {contract_flag}`: got 0x{got_raw:08x}"
                );
            }
            Ok(())
        };

        let cxx_ver = Command::new("c++")
            .arg("--version")
            .output()
            .map_err(|e| format!("failed invoking `c++ --version`: {e}"))?;
        let cxx_is_clang = String::from_utf8_lossy(&cxx_ver.stdout)
            .to_ascii_lowercase()
            .contains("clang");
        let hip_cxx_contract_flag = if cxx_is_clang {
            "-ffp-contract=fast-honor-pragmas"
        } else {
            "-ffp-contract=fast"
        };

        // 1. Both CUDA and HIP preludes run unconditionally under `c++` in fast-contraction mode
        //    (`-ffp-contract=fast-honor-pragmas` when `c++` is Clang, `-ffp-contract=fast` on GCC):
        //    CUDA's `__fadd_rn` and HIP's per-function contraction barrier must block FMA fusion
        //    while `raw_unprotected_warp_reduce` contracts to `0x2880_0000`.
        run_case(
            "c++",
            "-ffp-contract=fast",
            "cuda",
            HOST_CUDA_BUILTINS_STUB,
            "prelude_cuda.cuh",
            CUDA_PRELUDE,
        )?;
        run_case(
            "c++",
            hip_cxx_contract_flag,
            "hip",
            "",
            "prelude_hip.cuh",
            HIP_PRELUDE,
        )?;

        // 2. When `c++` is GCC and `clang++` is also installed, exercise `clang++`
        //    `-ffp-contract=fast-honor-pragmas` (`hipRTC`'s front-end) with `always_inline`.
        if !cxx_is_clang {
            let clang_available = Command::new("clang++")
                .arg("--version")
                .output()
                .is_ok_and(|o| o.status.success());
            if clang_available {
                run_case(
                    "clang++",
                    "-ffp-contract=fast-honor-pragmas",
                    "hip_clang",
                    "",
                    "prelude_hip.cuh",
                    HIP_PRELUDE,
                )?;
            } else {
                eprintln!(
                    "note: `clang++` not on PATH; HIP contraction already verified under `c++ -ffp-contract=fast`"
                );
            }
        }

        Ok(())
    }

    #[test]
    fn glm_mmvq_quantize_and_gemv_match_ieee_lane32_bit_for_bit() -> Result<(), String> {
        use fwe_core::ggml_quant::{IQ2XS_GRID, IQ3XXS_GRID, write_block_scale_headers};
        use fwe_core::ieee_lane32::{
            IeeeDotWeight, Q8_1_BLOCK_BYTES, Q81Block, q8_1_row_bytes, quantize_q8_1_row,
            vec_dot_ieee_lane32,
        };
        use fwe_core::quant::QuantError;
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        struct TempWorkDir {
            dir: std::path::PathBuf,
        }
        impl Drop for TempWorkDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.dir);
            }
        }

        const IN_DIM: usize = 512;
        const OUT_DIM: usize = 7;
        const MAX_K: usize = 8;
        const KS: [usize; 3] = [1, 3, MAX_K];

        // Build activations exercising normal values, the subnormal `2^24` prescale path,
        // an exact-zero block, and ties-to-even rounding alongside smooth multi-column inputs.
        let mut acts = vec![0.0_f32; MAX_K * IN_DIM];
        for c in 0..MAX_K {
            for i in 0..IN_DIM {
                acts[c * IN_DIM + i] = (((i + c * 29) as f32) * 0.037).sin() * 0.5;
            }
        }
        // Block 0 of column 0: subnormal `d = amax / 127 < 2^-126` triggers the `2^24` prescale.
        let min_norm = f32::from_bits(0x0080_0000);
        acts[0..32].fill(0.0);
        acts[0] = min_norm;
        acts[1] = -0.5_f32 * min_norm;
        acts[2] = 0.25_f32 * min_norm;
        acts[3] = f32::from_bits(0x0000_0001);
        // Block 1 of column 0: exact zeros.
        acts[32..64].fill(0.0);
        // Block 2 of column 0: ties-to-even half-step values (`127 * 0.5 / 127` etc.).
        acts[64..96].fill(0.0);
        acts[64] = 127.0_f32;
        acts[65] = 0.5_f32;
        acts[66] = -0.5_f32;
        acts[67] = 1.5_f32;
        acts[68] = -1.5_f32;
        acts[69] = 2.5_f32;

        let y_row_bytes = q8_1_row_bytes(IN_DIM).map_err(|e| e.to_string())?;
        let mut expected_q8_1 = vec![0_u8; MAX_K * y_row_bytes];
        for c in 0..MAX_K {
            quantize_q8_1_row(
                &acts[c * IN_DIM..(c + 1) * IN_DIM],
                &mut expected_q8_1[c * y_row_bytes..(c + 1) * y_row_bytes],
            )
            .map_err(|e| e.to_string())?;
        }

        // Three non-finite / f16-overflowing 32-element blocks: NaN in lane 19, +Inf in lane 7,
        // and finite `1e8` whose `d = amax / 127` overflows binary16.
        let mut nonfinite_acts = vec![1.0_f32; 96];
        nonfinite_acts[19] = f32::NAN;
        nonfinite_acts[32 + 7] = f32::INFINITY;
        nonfinite_acts[64 + 3] = 1.0e8_f32;

        let weights_all: Vec<(IeeeDotWeight, usize, Vec<u8>)> = IeeeDotWeight::ALL
            .iter()
            .map(|&weight| -> Result<_, String> {
                let qtype = weight.quant_type();
                let row_bytes = qtype.row_bytes(IN_DIM).map_err(|e| e.to_string())?;
                let mut raw = vec![0_u8; OUT_DIM * row_bytes];
                for r in 0..OUT_DIM {
                    let row = &mut raw[r * row_bytes..(r + 1) * row_bytes];
                    for (idx, b) in row.iter_mut().enumerate() {
                        *b = ((r * 19 + idx * 37 + 7) & 0xff) as u8;
                    }
                    let scale_f16: u16 = match r % 3 {
                        0 => 0x2c00, // positive normal
                        1 => 0xac00, // negative normal
                        _ => 0x0001, // positive subnormal
                    };
                    for sb in row.chunks_exact_mut(qtype.block_bytes()) {
                        write_block_scale_headers(qtype, sb, scale_f16, 0x2800);
                    }
                }
                Ok((weight, row_bytes, raw))
            })
            .collect::<Result<Vec<_>, _>>()?;

        let iq2_grid_bytes: Vec<u8> = IQ2XS_GRID.iter().flat_map(|v| v.to_le_bytes()).collect();
        let iq3_grid_bytes: Vec<u8> = IQ3XXS_GRID.iter().flat_map(|v| v.to_le_bytes()).collect();
        let acts_bytes: Vec<u8> = acts.iter().flat_map(|v| v.to_le_bytes()).collect();
        let nonfinite_bytes: Vec<u8> = nonfinite_acts
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let warp_emulator_stub = r#"
#include <barrier>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __shared__
#define __constant__
#if defined(__clang__)
#define __forceinline__ inline __attribute__((always_inline))
#else
#define __forceinline__ inline
#endif
#define __restrict__

struct dim3 { unsigned int x, y, z; };
static thread_local dim3 blockIdx{0u, 0u, 0u};
static thread_local dim3 blockDim{32u, 1u, 1u};
static thread_local dim3 threadIdx{0u, 0u, 0u};

static std::barrier<> g_warp_barrier(32);
static float g_shfl_f32[32];
static unsigned long long g_ballot_lanes[32];

inline void __syncthreads() { g_warp_barrier.arrive_and_wait(); }

template <typename MaskT, typename T>
inline T __shfl_sync(MaskT, T val, int src_lane, int width = 32) {
    g_shfl_f32[threadIdx.x] = (float)val;
    g_warp_barrier.arrive_and_wait();
    const unsigned int base = threadIdx.x & ~(unsigned int)(width - 1);
    const float out = g_shfl_f32[base | ((unsigned int)src_lane & (unsigned int)(width - 1))];
    g_warp_barrier.arrive_and_wait();
    return (T)out;
}

template <typename MaskT, typename T>
inline T __shfl_down_sync(MaskT, T val, unsigned int delta, int width = 32) {
    g_shfl_f32[threadIdx.x] = (float)val;
    g_warp_barrier.arrive_and_wait();
    const unsigned int sub = threadIdx.x & (unsigned int)(width - 1);
    const unsigned int src = (sub + delta < (unsigned int)width) ? (threadIdx.x + delta) : threadIdx.x;
    const float out = g_shfl_f32[src];
    g_warp_barrier.arrive_and_wait();
    return (T)out;
}

template <typename MaskT, typename T>
inline T __shfl_xor_sync(MaskT, T val, int lane_mask, int width = 32) {
    g_shfl_f32[threadIdx.x] = (float)val;
    g_warp_barrier.arrive_and_wait();
    const unsigned int partner = threadIdx.x ^ ((unsigned int)lane_mask & (unsigned int)(width - 1));
    const float out = g_shfl_f32[partner];
    g_warp_barrier.arrive_and_wait();
    return (T)out;
}

template <typename MaskT>
inline unsigned long long __ballot_sync(MaskT mask, int pred) {
    g_ballot_lanes[threadIdx.x] = pred ? (1ull << threadIdx.x) : 0ull;
    g_warp_barrier.arrive_and_wait();
    unsigned long long acc = 0ull;
    for (unsigned int i = 0; i < 32u; ++i) acc |= g_ballot_lanes[i];
    g_warp_barrier.arrive_and_wait();
    return acc & (unsigned long long)mask;
}
"#;

        let driver_main = r#"
static std::vector<u8> read_bin(const std::string& path) {
    FILE* fp = fopen(path.c_str(), "rb");
    if (!fp) { fprintf(stderr, "open read failed: %s\n", path.c_str()); exit(2); }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    std::vector<u8> buf((size_t)sz);
    if (sz > 0 && fread(buf.data(), 1, (size_t)sz, fp) != (size_t)sz) {
        fprintf(stderr, "fread failed: %s\n", path.c_str());
        exit(3);
    }
    fclose(fp);
    return buf;
}

static void write_bin(const std::string& path, const void* data, size_t len) {
    FILE* fp = fopen(path.c_str(), "wb");
    if (!fp) { fprintf(stderr, "open write failed: %s\n", path.c_str()); exit(4); }
    if (len > 0 && fwrite(data, 1, len, fp) != len) {
        fprintf(stderr, "fwrite failed: %s\n", path.c_str());
        exit(5);
    }
    fclose(fp);
}

template <typename Fn>
static void run_grid_warps(unsigned int grid_x, unsigned int warps_y, Fn&& fn) {
    std::thread threads[32];
    for (unsigned int lane = 0; lane < 32u; ++lane) {
        threads[lane] = std::thread([&, lane]() {
            blockDim = {32u, warps_y, 1u};
            for (unsigned int bx = 0; bx < grid_x; ++bx) {
                blockIdx = {bx, 0u, 0u};
                for (unsigned int ty = 0; ty < warps_y; ++ty) {
                    threadIdx = {lane, ty, 0u};
                    fn();
                    g_warp_barrier.arrive_and_wait();
                }
            }
        });
    }
    for (auto& th : threads) th.join();
}

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const std::string dir = argv[1];
    const u32 IN_DIM = 512u;
    const u32 OUT_DIM = 7u;
    const u32 NB = IN_DIM / 32u;
    const u32 WARPS = 4u;
    const u32 ks[3] = {1u, 3u, 8u};

    const auto acts_raw = read_bin(dir + "/acts.bin");
    const auto nonfinite_raw = read_bin(dir + "/nonfinite.bin");
    const auto iq2_raw = read_bin(dir + "/iq2_grid.bin");
    const auto iq3_raw = read_bin(dir + "/iq3_grid.bin");
    const float* acts = (const float*)acts_raw.data();
    const float* nonfinite = (const float*)nonfinite_raw.data();
    const u64* iq2_grid = (const u64*)iq2_raw.data();
    const u32* iq3_grid = (const u32*)iq3_raw.data();

    std::vector<u8> y_q8_full;
    for (int ki = 0; ki < 3; ++ki) {
        const u32 k = ks[ki];
        std::vector<u8> q8((size_t)k * NB * 36u, 0xa5u);
        const u32 gx = (NB * k + WARPS - 1u) / WARPS;
        run_grid_warps(gx, WARPS, [&]() {
            fwe_glm_quantize_q8_1(acts, q8.data(), IN_DIM, k);
        });
        write_bin(dir + "/q8_k" + std::to_string(k) + ".bin", q8.data(), q8.size());
        if (k == 8u) y_q8_full = q8;
    }

    {
        std::vector<u8> q8_nf(3u * 36u, 0xa5u);
        run_grid_warps(2u, 2u, [&]() {
            fwe_glm_quantize_q8_1(nonfinite, q8_nf.data(), 96u, 1u);
        });
        write_bin(dir + "/q8_nonfinite.bin", q8_nf.data(), q8_nf.size());
    }

    const u32 gx_gemv = (OUT_DIM + WARPS - 1u) / WARPS;
    for (int w_idx = 0; w_idx < 9; ++w_idx) {
        const auto w_raw = read_bin(dir + "/w_" + std::to_string(w_idx) + ".bin");
        for (int ki = 0; ki < 3; ++ki) {
            const u32 k = ks[ki];
            std::vector<float> out((size_t)k * OUT_DIM, 0.0f);
            run_grid_warps(gx_gemv, WARPS, [&]() {
                switch (w_idx) {
                    case 0: fwe_glm_gemv_q8_0_k_col(w_raw.data(), y_q8_full.data(), out.data(), IN_DIM, OUT_DIM, k); break;
                    case 1: fwe_glm_gemv_q2_k_k_col(w_raw.data(), y_q8_full.data(), out.data(), IN_DIM, OUT_DIM, k); break;
                    case 2: fwe_glm_gemv_q3_k_k_col(w_raw.data(), y_q8_full.data(), out.data(), IN_DIM, OUT_DIM, k); break;
                    case 3: fwe_glm_gemv_q4_k_k_col(w_raw.data(), y_q8_full.data(), out.data(), IN_DIM, OUT_DIM, k); break;
                    case 4: fwe_glm_gemv_q5_k_k_col(w_raw.data(), y_q8_full.data(), out.data(), IN_DIM, OUT_DIM, k); break;
                    case 5: fwe_glm_gemv_q6_k_k_col(w_raw.data(), y_q8_full.data(), out.data(), IN_DIM, OUT_DIM, k); break;
                    case 6: fwe_glm_gemv_iq2_xs_k_col(w_raw.data(), iq2_grid, y_q8_full.data(), out.data(), IN_DIM, OUT_DIM, k); break;
                    case 7: fwe_glm_gemv_iq3_xxs_k_col(w_raw.data(), iq3_grid, y_q8_full.data(), out.data(), IN_DIM, OUT_DIM, k); break;
                    case 8: fwe_glm_gemv_iq4_xs_k_col(w_raw.data(), y_q8_full.data(), out.data(), IN_DIM, OUT_DIM, k); break;
                    default: break;
                }
            });
            write_bin(
                dir + "/out_" + std::to_string(w_idx) + "_k" + std::to_string(k) + ".bin",
                out.data(),
                out.size() * sizeof(float)
            );
        }
    }
    return 0;
}
"#;

        for (label, vendor_extra, prelude_name, prelude_src) in [
            ("hip", "", "prelude_hip.cuh", HIP_PRELUDE),
            (
                "cuda",
                HOST_CUDA_BUILTINS_STUB,
                "prelude_cuda.cuh",
                CUDA_PRELUDE,
            ),
        ] {
            let tag = format!(
                "fwe_glm_mmvq_warp32_{label}_{}_{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            );
            let work = TempWorkDir {
                dir: std::env::temp_dir().join(&tag),
            };
            std::fs::create_dir_all(&work.dir)
                .map_err(|e| format!("failed creating {label} work dir: {e}"))?;

            std::fs::write(work.dir.join("acts.bin"), &acts_bytes)
                .map_err(|e| format!("failed writing acts.bin: {e}"))?;
            std::fs::write(work.dir.join("nonfinite.bin"), &nonfinite_bytes)
                .map_err(|e| format!("failed writing nonfinite.bin: {e}"))?;
            std::fs::write(work.dir.join("iq2_grid.bin"), &iq2_grid_bytes)
                .map_err(|e| format!("failed writing iq2_grid.bin: {e}"))?;
            std::fs::write(work.dir.join("iq3_grid.bin"), &iq3_grid_bytes)
                .map_err(|e| format!("failed writing iq3_grid.bin: {e}"))?;
            for (idx, (_, _, raw)) in weights_all.iter().enumerate() {
                std::fs::write(work.dir.join(format!("w_{idx}.bin")), raw)
                    .map_err(|e| format!("failed writing w_{idx}.bin: {e}"))?;
            }

            let cpp_path = work.dir.join("driver.cpp");
            let bin_path = work.dir.join("driver");
            let full_source = format!(
                "{warp_emulator_stub}\n{vendor_extra}\n#line 1 \"{prelude_name}\"\n{prelude_src}\n#line 1 \"glm_mmvq.cu\"\n{}\n{driver_main}",
                GLM_MMVQ_UNIT.source()
            );
            std::fs::write(&cpp_path, full_source)
                .map_err(|e| format!("failed writing {label} driver.cpp: {e}"))?;

            let compile = Command::new("c++")
                .args([
                    "-std=c++20",
                    "-O2",
                    "-ffp-contract=off",
                    "-pthread",
                    "-Wall",
                    "-Wextra",
                    "-Wno-unknown-pragmas",
                ])
                .arg(&cpp_path)
                .arg("-lm")
                .arg("-o")
                .arg(&bin_path)
                .output()
                .map_err(|e| format!("failed spawning `c++` for {label} glm_mmvq test: {e}"))?;
            if !compile.status.success() {
                return Err(format!(
                    "`c++` failed compiling {label} glm_mmvq test ({}):\n{}",
                    compile.status,
                    String::from_utf8_lossy(&compile.stderr)
                ));
            }

            let run = Command::new(&bin_path)
                .arg(&work.dir)
                .output()
                .map_err(|e| format!("failed executing {label} glm_mmvq test: {e}"))?;
            if !run.status.success() {
                return Err(format!(
                    "{label} glm_mmvq test exited with {}: {}",
                    run.status,
                    String::from_utf8_lossy(&run.stderr)
                ));
            }

            // 1. Verify on-device `fwe_glm_quantize_q8_1` bit-for-bit across K = 1, 3, 8.
            for &k in &KS {
                let got_q8 = std::fs::read(work.dir.join(format!("q8_k{k}.bin")))
                    .map_err(|e| format!("failed reading {label} q8_k{k}.bin: {e}"))?;
                let want_q8 = &expected_q8_1[..k * y_row_bytes];
                assert_eq!(
                    got_q8, want_q8,
                    "{label}: fwe_glm_quantize_q8_1 differed from quantize_q8_1_row at k={k}"
                );
            }

            // 2. Verify non-finite and f16-overflow blocks emit deterministic 0x7e00 quiet-NaN
            //    headers with zeroed quants that `Q81Block::from_array` rejects.
            let got_nf = std::fs::read(work.dir.join("q8_nonfinite.bin"))
                .map_err(|e| format!("failed reading {label} q8_nonfinite.bin: {e}"))?;
            assert_eq!(got_nf.len(), 3 * Q8_1_BLOCK_BYTES);
            for (blk_idx, blk) in got_nf.as_chunks::<Q8_1_BLOCK_BYTES>().0.iter().enumerate() {
                assert_eq!(
                    &blk[0..4],
                    &[0x00, 0x7e, 0x00, 0x7e],
                    "{label}: non-finite block {blk_idx} header mismatch"
                );
                assert_eq!(
                    &blk[4..Q8_1_BLOCK_BYTES],
                    &[0_u8; 32],
                    "{label}: non-finite block {blk_idx} quants must be zeroed"
                );
                assert_eq!(
                    Q81Block::from_array(blk),
                    Err(QuantError::NonFiniteInput),
                    "{label}: non-finite block {blk_idx} must be rejected by Q81Block::from_array"
                );
            }

            // 3. Verify all 9 `fwe_glm_gemv_*_k_col` kernels bit-for-bit across K = 1, 3, 8,
            //    batch invariance on column 0, and swapped-column negative controls.
            for (w_idx, (weight, row_bytes, raw)) in weights_all.iter().enumerate() {
                let qtype = weight.quant_type();
                let mut col0_k1 = [0_u32; OUT_DIM];
                for (k_idx, &k) in KS.iter().enumerate() {
                    let out_bytes = std::fs::read(work.dir.join(format!("out_{w_idx}_k{k}.bin")))
                        .map_err(|e| {
                        format!("failed reading {label} out_{w_idx}_k{k}.bin: {e}")
                    })?;
                    assert_eq!(out_bytes.len(), k * OUT_DIM * 4);
                    let got: Vec<f32> = out_bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes(*b))
                        .collect();
                    for c in 0..k {
                        let y_col = &expected_q8_1[c * y_row_bytes..(c + 1) * y_row_bytes];
                        for r in 0..OUT_DIM {
                            let row_slice = &raw[r * row_bytes..(r + 1) * row_bytes];
                            let expected = vec_dot_ieee_lane32(*weight, row_slice, y_col)
                                .map_err(|e| e.to_string())?;
                            let got_bits = got[c * OUT_DIM + r].to_bits();
                            assert_eq!(
                                got_bits,
                                expected.to_bits(),
                                "{label} {qtype:?} k={k} col={c} row={r}: got=0x{got_bits:08x} want=0x{:08x}",
                                expected.to_bits()
                            );
                            if c == 0 {
                                if k_idx == 0 {
                                    col0_k1[r] = got_bits;
                                } else {
                                    assert_eq!(
                                        got_bits, col0_k1[r],
                                        "{label} {qtype:?} k={k} row={r}: batch invariance broken"
                                    );
                                }
                            }
                        }
                    }
                }

                // Swapped-column negative control.
                let mut swapped_differs = false;
                for r in 0..OUT_DIM {
                    let row_slice = &raw[r * row_bytes..(r + 1) * row_bytes];
                    let wrong = vec_dot_ieee_lane32(
                        *weight,
                        row_slice,
                        &expected_q8_1[y_row_bytes..2 * y_row_bytes],
                    )
                    .map_err(|e| e.to_string())?;
                    if wrong.to_bits() != col0_k1[r] {
                        swapped_differs = true;
                    }
                }
                assert!(
                    swapped_differs,
                    "{label} {qtype:?}: swapped-column negative control failed to differ"
                );
            }
        }
        Ok(())
    }
}
