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
/// shuffles, `fwe_f16_to_f32`, `fwe_dp4a`, `fwe_ldg`, bit-casts, `fwe_fma_*`, and `ieee-lane32@v1`
/// `fwe_ieee_{add,sub,mul,max,rcp,exp}_f32`).
pub const CUDA_PRELUDE: &str = include_str!("../kernels/prelude_cuda.cuh");

/// Per-vendor prelude for AMD `hipRTC` (`HIP_ENABLE_WARP_SYNC_BUILTINS`, `FWE_WARP`, 64-bit
/// `fwe_lane_mask_t`, warp-sync shuffles, `fwe_f16_to_f32`, `fwe_dp4a`, `fwe_ldg`, bit-casts,
/// `fwe_fma_*`, and `ieee-lane32@v1` `fwe_ieee_{add,sub,mul,max,rcp,exp}_f32`).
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
#define __forceinline__ inline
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

    #[test]
    fn prelude_special_functions_equal_rust_ieee_lane32_bit_for_bit() -> Result<(), String> {
        use fwe_core::ieee_lane32::{ieee_exp_f32, ieee_max, ieee_rcp_f32};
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

        let tag = format!(
            "fwe_prelude_probe_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let dir = std::env::temp_dir();
        let files = TempFiles {
            cpp: dir.join(format!("{tag}.cpp")),
            inp: dir.join(format!("{tag}.in")),
            bin: dir.join(&tag),
        };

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
        const u32 max_p0 = fwe_float_as_uint(fwe_ieee_max_f32(x, 0.0f));
        const u32 max_n0 = fwe_float_as_uint(fwe_ieee_max_f32(-0.0f, x));
        const u32 max_nan = fwe_float_as_uint(fwe_ieee_max_f32(fwe_uint_as_float(0x7fc00001u), x));
        printf("%08x %08x %08x %08x %08x %08x\n", u, rcp_u, exp_u, max_p0, max_n0, max_nan);
    }
    fclose(fp);
    return 0;
}
"#;
        let full_source = format!(
            "{HOST_HIP_RUNTIME_STUB}\n#line 1 \"prelude_hip.cuh\"\n{HIP_PRELUDE}\n{driver_main}"
        );
        std::fs::write(&files.cpp, full_source)
            .map_err(|e| format!("failed writing probe C++ source: {e}"))?;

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
            .map_err(|e| format!("failed spawning `c++` for prelude probe: {e}"))?;
        if !compile.status.success() {
            return Err(format!(
                "`c++` failed compiling prelude probe ({}):\n{}",
                compile.status,
                String::from_utf8_lossy(&compile.stderr)
            ));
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
        std::fs::write(&files.inp, stdin_buf)
            .map_err(|e| format!("failed writing probe inputs file: {e}"))?;

        let run = Command::new(&files.bin)
            .arg(&files.inp)
            .output()
            .map_err(|e| format!("failed running compiled prelude probe: {e}"))?;
        if !run.status.success() {
            return Err(format!(
                "prelude probe exited with {}: {}",
                run.status,
                String::from_utf8_lossy(&run.stderr)
            ));
        }

        let stdout = String::from_utf8_lossy(&run.stdout);
        let lines: Vec<&str> = stdout.lines().collect();
        if lines.len() != probes.len() {
            return Err(format!(
                "expected {} probe output lines, got {}",
                probes.len(),
                lines.len()
            ));
        }

        let qnan_probe = f32::from_bits(0x7fc0_0001);
        for (&u, line) in probes.iter().zip(lines.iter()) {
            let parts: Vec<&str> = line.split_whitespace().collect();
            let [in_h, rcp_h, exp_h, mp0_h, mn0_h, mnan_h] = parts[..] else {
                return Err(format!("malformed probe output line: {line}"));
            };
            let in_u = u32::from_str_radix(in_h, 16).map_err(|e| e.to_string())?;
            let got_rcp = u32::from_str_radix(rcp_h, 16).map_err(|e| e.to_string())?;
            let got_exp = u32::from_str_radix(exp_h, 16).map_err(|e| e.to_string())?;
            let got_mp0 = u32::from_str_radix(mp0_h, 16).map_err(|e| e.to_string())?;
            let got_mn0 = u32::from_str_radix(mn0_h, 16).map_err(|e| e.to_string())?;
            let got_mnan = u32::from_str_radix(mnan_h, 16).map_err(|e| e.to_string())?;

            let x = f32::from_bits(u);
            let want_rcp = ieee_rcp_f32(x).to_bits();
            let want_exp = ieee_exp_f32(x).to_bits();
            let want_mp0 = ieee_max(x, 0.0_f32).to_bits();
            let want_mn0 = ieee_max(-0.0_f32, x).to_bits();
            let want_mnan = ieee_max(qnan_probe, x).to_bits();

            assert_eq!(in_u, u);
            assert_eq!(
                got_rcp, want_rcp,
                "fwe_ieee_rcp_f32 mismatch at 0x{u:08x}: prelude=0x{got_rcp:08x} rust=0x{want_rcp:08x}"
            );
            assert_eq!(
                got_exp, want_exp,
                "fwe_ieee_exp_f32 mismatch at 0x{u:08x}: prelude=0x{got_exp:08x} rust=0x{want_exp:08x}"
            );
            assert_eq!(
                got_mp0, want_mp0,
                "fwe_ieee_max_f32(x, +0.0) mismatch at 0x{u:08x}: prelude=0x{got_mp0:08x} rust=0x{want_mp0:08x}"
            );
            assert_eq!(
                got_mn0, want_mn0,
                "fwe_ieee_max_f32(-0.0, x) mismatch at 0x{u:08x}: prelude=0x{got_mn0:08x} rust=0x{want_mn0:08x}"
            );
            assert_eq!(
                got_mnan, want_mnan,
                "fwe_ieee_max_f32(qnan, x) mismatch at 0x{u:08x}: prelude=0x{got_mnan:08x} rust=0x{want_mnan:08x}"
            );
        }
        Ok(())
    }
}
