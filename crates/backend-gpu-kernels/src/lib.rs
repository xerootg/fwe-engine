#![forbid(unsafe_code)]
//! Shared GPU device-kernel translation units, entry-point descriptors, and per-vendor preludes.
//!
//! CUDA (`NVRTC`) and HIP (`hipRTC`) compile the exact same device `.cu` units under `kernels/`,
//! differing only in the per-vendor prelude (`prelude_cuda.cuh` vs `prelude_hip.cuh`) prepended
//! through [`fwe_core::backend::KernelBundle::prelude`]. Zero host C++, zero external headers, and
//! zero `unsafe` code live in this crate.

use core::ffi::CStr;

use fwe_core::backend::{DeviceTarget, KernelBundle, KernelUnit};

pub mod device_suite;

/// Hardware GPU toolchain family selecting the vendor prelude for shared `.cu` units.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuVendor {
    /// NVIDIA CUDA runtime compilation (`NVRTC` -> PTX).
    Cuda,
    /// AMD ROCm HIP runtime compilation (`hipRTC` -> per-gfx code object).
    Hip,
}

/// Per-vendor prelude for NVIDIA `NVRTC` (`FWE_WARP`, 64-bit `fwe_lane_mask_t`, warp-sync
/// shuffles, `fwe_f16_to_f32`, `fwe_f32_to_f16`, `fwe_dp4a`, `fwe_mma_i32_16x16x{32,16}_s8`,
/// `fwe_ldg`, bit-casts, `fwe_fma_*`, and `ieee-lane32@v1`
/// `fwe_ieee_{add,sub,mul,max,rcp,exp,rsqrt}_f32`).
pub const CUDA_PRELUDE: &str = include_str!("../kernels/prelude_cuda.cuh");

/// Per-vendor prelude for AMD `hipRTC` (`HIP_ENABLE_WARP_SYNC_BUILTINS`, `FWE_WARP`, 64-bit
/// `fwe_lane_mask_t`, warp-sync shuffles, `fwe_f16_to_f32`, `fwe_f32_to_f16`, `fwe_dp4a`,
/// `fwe_mma_i32_16x16x{32,16}_s8`, `fwe_ldg`, bit-casts, `fwe_fma_*`, and `ieee-lane32@v1`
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
#[allow(clippy::panic)]
pub const GLM_MMVQ_UNIT: KernelUnit =
    match KernelUnit::new("glm_mmvq.cu", include_str!("../kernels/glm_mmvq.cu")) {
        Ok(unit) => unit,
        Err(_) => panic!("embedded glm_mmvq.cu unit must be non-empty"),
    };

/// `IeeeLane32` small ops, 4-stream `McHyperConnection` (Sinkhorn), and `Glm5Router` / MoE
/// accumulation kernels for GLM-5.3-Flash.
#[allow(clippy::panic)]
pub const GLM_SMALL_UNIT: KernelUnit =
    match KernelUnit::new("glm_small.cu", include_str!("../kernels/glm_small.cu")) {
        Ok(unit) => unit,
        Err(_) => panic!("embedded glm_small.cu unit must be non-empty"),
    };

/// `IeeeLane32` Kimi Delta Attention (KDA) batched decode and sequence prefill kernels.
#[allow(clippy::panic)]
pub const GLM_KDA_UNIT: KernelUnit =
    match KernelUnit::new("glm_kda.cu", include_str!("../kernels/glm_kda.cu")) {
        Ok(unit) => unit,
        Err(_) => panic!("embedded glm_kda.cu unit must be non-empty"),
    };

/// GLM-5.3-Flash `IeeeLane32` NoPE MLA absorbed latent attention and `k = 4` `k-pool` indexer
/// kernels.
#[allow(clippy::panic)]
pub const GLM_MLA_INDEXER_UNIT: KernelUnit = match KernelUnit::new(
    "glm_mla_indexer.cu",
    include_str!("../kernels/glm_mla_indexer.cu"),
) {
    Ok(unit) => unit,
    Err(_) => panic!("embedded glm_mla_indexer.cu unit must be non-empty"),
};

/// Batch-invariant `IeeeLane32` one-warp MoE GEMV and `IeeeInt8Tile` (`ieee-int8-tile@v1`)
/// hardware `INT8 x INT8 -> INT32` matrix-core prefill GEMM across all 9 `IeeeDotWeight` types.
#[allow(clippy::panic)]
pub const GLM_MOE_TILE_UNIT: KernelUnit = match KernelUnit::new(
    "glm_moe_tile.cu",
    include_str!("../kernels/glm_moe_tile.cu"),
) {
    Ok(unit) => unit,
    Err(_) => panic!("embedded glm_moe_tile.cu unit must be non-empty"),
};

/// Complete ordered list of shared device translation units.
pub const SHARED_KERNEL_UNITS: [KernelUnit; 8] = [
    GEMV_UNIT,
    STATE_UNIT,
    QSA_BENCH_UNIT,
    GLM_MMVQ_UNIT,
    GLM_SMALL_UNIT,
    GLM_KDA_UNIT,
    GLM_MLA_INDEXER_UNIT,
    GLM_MOE_TILE_UNIT,
];

/// Ordered list of the five GLM-5.3-Flash `IeeeLane32` + `IeeeInt8Tile` device translation units.
pub const GLM_KERNEL_UNITS: [KernelUnit; 5] = [
    GLM_MMVQ_UNIT,
    GLM_SMALL_UNIT,
    GLM_KDA_UNIT,
    GLM_MLA_INDEXER_UNIT,
    GLM_MOE_TILE_UNIT,
];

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

/// Probe results read back from a CUDA or HIP device, verified against host-computed expectations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceProbeResults {
    /// `a * b + c` double-rounded: contraction is off, so this must equal the unfused value.
    pub raw_mad_unfused: u32,
    /// `ieee_add(ieee_mul(a, b), c)`: the no-contract-attribute guard result.
    pub guarded_mad: u32,
    /// `fwe_fma_f32(a, b, c)`: single-rounded, the `2^-46` tail preserved.
    pub explicit_fma: u32,
    /// Half the minimum normal: `0x00400000` under IEEE, `0x00000000` under FTZ.
    pub subnormal_half: u32,
    /// The minimum subnormal times one: `0x00000001` under IEEE, `0x00000000` under FTZ.
    pub subnormal_min: u32,
    /// Minimum subnormal plus itself: `0x00000002` under IEEE, `0x00000000` under FTZ.
    pub subnormal_sum: u32,
    /// Signed 4-byte dot edge case, `28273` when `dp4a`/`sudot4` behaves.
    pub sudot4_edge: u32,
    /// Active lanes reported under the fixed 32-thread launch.
    pub wave_lanes: u32,
}

/// Verifies a 32-byte readback of [`DEVICE_PROBE_UNIT`] outputs against the same expressions
/// computed on the host in strict IEEE-754 binary32 semantics.
pub fn verify_device_probe_readback(
    readback: &[u8],
) -> Result<DeviceProbeResults, fwe_core::backend::BackendError> {
    if readback.len() != 32 {
        return Err(fwe_core::backend::BackendError::InvalidCapability(
            "device probe readback must be exactly 32 bytes of little-endian words",
        ));
    }
    let words: [u32; 8] = readback
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| {
            fwe_core::backend::BackendError::InvalidCapability(
                "device probe readback must be exactly 32 bytes of little-endian words",
            )
        })?;
    let results = DeviceProbeResults {
        raw_mad_unfused: words[0],
        guarded_mad: words[1],
        explicit_fma: words[2],
        subnormal_half: words[3],
        subnormal_min: words[4],
        subnormal_sum: words[5],
        sudot4_edge: words[6],
        wave_lanes: words[7],
    };
    let (a, b, c) = (
        f32::from_bits(DEVICE_PROBE_INPUTS[0]),
        f32::from_bits(DEVICE_PROBE_INPUTS[1]),
        f32::from_bits(DEVICE_PROBE_INPUTS[2]),
    );
    let sub_in = f32::from_bits(DEVICE_PROBE_INPUTS[3]);
    let min_sub = f32::from_bits(DEVICE_PROBE_INPUTS[4]);
    let unfused = (a * b + c).to_bits();
    let dot = DEVICE_PROBE_INPUTS[5]
        .to_le_bytes()
        .into_iter()
        .zip(DEVICE_PROBE_INPUTS[6].to_le_bytes())
        .map(|(x, y)| i32::from(x as i8) * i32::from(y as i8))
        .sum::<i32>()
        + (DEVICE_PROBE_INPUTS[7] as i32);
    let probes = [
        (
            "raw multiply-add (contraction must be off)",
            results.raw_mad_unfused,
            unfused,
        ),
        (
            "guarded ieee multiply-add (must stay unfused)",
            results.guarded_mad,
            unfused,
        ),
        (
            "explicit fma (must be single-rounded)",
            results.explicit_fma,
            a.mul_add(b, c).to_bits(),
        ),
        (
            "subnormal times one half (IEEE, not FTZ)",
            results.subnormal_half,
            (sub_in * 0.5).to_bits(),
        ),
        (
            "minimum subnormal times one (IEEE, not FTZ)",
            results.subnormal_min,
            (min_sub * 1.0).to_bits(),
        ),
        (
            "minimum subnormal addition (IEEE, not FTZ)",
            results.subnormal_sum,
            (min_sub + min_sub).to_bits(),
        ),
        (
            "signed 4-byte dot edge case (sudot4)",
            results.sudot4_edge,
            dot as u32,
        ),
        ("wave lane count", results.wave_lanes, REQUIRED_WARP_LANES),
    ];
    for (probe, got, expected) in probes {
        if got != expected {
            return Err(fwe_core::backend::BackendError::ProbeMismatch {
                probe,
                expected,
                got,
            });
        }
    }
    Ok(results)
}

/// Every `extern "C" __global__` entry point exported across [`SHARED_KERNEL_UNITS`].
pub const SHARED_ENTRY_POINTS: [&CStr; 180] = [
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
    c"fwe_glm_multi_gemv_q8_0_k_col",
    c"fwe_glm_multi_gemv_q4_k_k_col",
    c"fwe_glm_multi_gemv_q5_k_k_col",
    c"fwe_glm_multi_gemv_q6_k_k_col",
    c"fwe_glm_multi_gemv_q2_k_k_col",
    c"fwe_glm_multi_gemv_q3_k_k_col",
    c"fwe_glm_multi_gemv_iq2_xs_k_col",
    c"fwe_glm_multi_gemv_iq3_xxs_k_col",
    c"fwe_glm_multi_gemv_iq4_xs_k_col",
    c"fwe_glm_gemv_q8_0_k1",
    c"fwe_glm_gemv_q4_k_k1",
    c"fwe_glm_gemv_q5_k_k1",
    c"fwe_glm_gemv_q6_k_k1",
    c"fwe_glm_gemv_q2_k_k1",
    c"fwe_glm_gemv_q3_k_k1",
    c"fwe_glm_gemv_iq2_xs_k1",
    c"fwe_glm_gemv_iq3_xxs_k1",
    c"fwe_glm_gemv_iq4_xs_k1",
    c"fwe_glm_multi_gemv_q8_0_k1",
    c"fwe_glm_multi_gemv_q4_k_k1",
    c"fwe_glm_multi_gemv_q5_k_k1",
    c"fwe_glm_multi_gemv_q6_k_k1",
    c"fwe_glm_multi_gemv_q2_k_k1",
    c"fwe_glm_multi_gemv_q3_k_k1",
    c"fwe_glm_multi_gemv_iq2_xs_k1",
    c"fwe_glm_multi_gemv_iq3_xxs_k1",
    c"fwe_glm_multi_gemv_iq4_xs_k1",
    c"fwe_glm_rms_norm_f32",
    c"fwe_glm_rms_norm_weighted_f32",
    c"fwe_glm_swiglu_clamp_f32",
    c"fwe_glm_hc_embed_f32",
    c"fwe_glm_hc_coefficients_f32",
    c"fwe_glm_hc_collapse_f32",
    c"fwe_glm_hc_combine_f32",
    c"fwe_glm_hc_mean_f32",
    c"fwe_glm_router_top_k_f32",
    c"fwe_glm_moe_accumulate_with_shared_f32",
    c"fwe_glm_gemv_f32_scaled",
    c"fwe_glm_rms_norm_q8_1",
    c"fwe_glm_hc_pre_norm_q8_1",
    c"fwe_glm_swiglu_clamp_q8_1",
    c"fwe_glm_gemm_f32_scaled_tiled",
    c"fwe_glm_rms_norm_q8_1_warp",
    c"fwe_glm_hc_combine_rms_norm_q8_1",
    c"fwe_glm_quantize_two_q8_1",
    c"fwe_glm_kda_step_batch",
    c"fwe_glm_kda_step_batch_q8_1",
    c"fwe_glm_kda_prefill_prep",
    c"fwe_glm_kda_prefill_recurrence",
    c"fwe_glm_kda_prefill_out_q8_1",
    c"fwe_glm_mla_rms_norm_mul",
    c"fwe_glm_indexer_k_norm",
    c"fwe_glm_mla_latent_append_f16",
    c"fwe_glm_indexer_cache_push_and_fold",
    c"fwe_glm_indexer_cache_push_and_fold_seq",
    c"fwe_glm_indexer_score_pools",
    c"fwe_glm_indexer_score_pools_x4",
    c"fwe_glm_indexer_topk_select",
    c"fwe_glm_indexer_topk_select_accum",
    c"fwe_glm_mla_attend",
    c"fwe_glm_dsa_norms_q8_1",
    c"fwe_glm_mla_scores_f32",
    c"fwe_glm_mla_combine_q8_1",
    c"fwe_glm_mla_attend_cta_q8_1",
    c"fwe_glm_moe_gemv_q8_0",
    c"fwe_glm_moe_gemv_q4_k",
    c"fwe_glm_moe_gemv_q5_k",
    c"fwe_glm_moe_gemv_q6_k",
    c"fwe_glm_moe_gemv_q2_k",
    c"fwe_glm_moe_gemv_q3_k",
    c"fwe_glm_moe_gemv_iq2_xs",
    c"fwe_glm_moe_gemv_iq3_xxs",
    c"fwe_glm_moe_gemv_iq4_xs",
    c"fwe_glm_moe_gemv_gate_up_q8_0",
    c"fwe_glm_moe_gemv_gate_up_q4_k",
    c"fwe_glm_moe_gemv_gate_up_q5_k",
    c"fwe_glm_moe_gemv_gate_up_q6_k",
    c"fwe_glm_moe_gemv_gate_up_q2_k",
    c"fwe_glm_moe_gemv_gate_up_q3_k",
    c"fwe_glm_moe_gemv_gate_up_iq2_xs",
    c"fwe_glm_moe_gemv_gate_up_iq3_xxs",
    c"fwe_glm_moe_gemv_gate_up_iq4_xs",
    c"fwe_glm_head_gemv_q8_0",
    c"fwe_glm_head_gemv_q4_k",
    c"fwe_glm_head_gemv_q5_k",
    c"fwe_glm_head_gemv_q6_k",
    c"fwe_glm_head_gemv_q2_k",
    c"fwe_glm_head_gemv_q3_k",
    c"fwe_glm_head_gemv_iq2_xs",
    c"fwe_glm_head_gemv_iq3_xxs",
    c"fwe_glm_head_gemv_iq4_xs",
    c"fwe_glm_int8_tile_q8_0",
    c"fwe_glm_int8_tile_q4_k",
    c"fwe_glm_int8_tile_q5_k",
    c"fwe_glm_int8_tile_q6_k",
    c"fwe_glm_int8_tile_q2_k",
    c"fwe_glm_int8_tile_q3_k",
    c"fwe_glm_int8_tile_iq2_xs",
    c"fwe_glm_int8_tile_iq3_xxs",
    c"fwe_glm_int8_tile_iq4_xs",
    c"fwe_glm_head_int8_tile_q8_0",
    c"fwe_glm_head_int8_tile_q4_k",
    c"fwe_glm_head_int8_tile_q5_k",
    c"fwe_glm_head_int8_tile_q6_k",
    c"fwe_glm_head_int8_tile_q2_k",
    c"fwe_glm_head_int8_tile_q3_k",
    c"fwe_glm_head_int8_tile_iq2_xs",
    c"fwe_glm_head_int8_tile_iq3_xxs",
    c"fwe_glm_head_int8_tile_iq4_xs",
    c"fwe_glm_moe_build_tile_buckets",
    c"fwe_glm_moe_int8_tile_q8_0",
    c"fwe_glm_moe_int8_tile_q4_k",
    c"fwe_glm_moe_int8_tile_q5_k",
    c"fwe_glm_moe_int8_tile_q6_k",
    c"fwe_glm_moe_int8_tile_q2_k",
    c"fwe_glm_moe_int8_tile_q3_k",
    c"fwe_glm_moe_int8_tile_iq2_xs",
    c"fwe_glm_moe_int8_tile_iq3_xxs",
    c"fwe_glm_moe_int8_tile_iq4_xs",
    c"fwe_glm_moe_gate_up_swiglu_q8_1_q8_0",
    c"fwe_glm_moe_gate_up_swiglu_q8_1_q4_k",
    c"fwe_glm_moe_gate_up_swiglu_q8_1_q5_k",
    c"fwe_glm_moe_gate_up_swiglu_q8_1_q6_k",
    c"fwe_glm_moe_gate_up_swiglu_q8_1_q2_k",
    c"fwe_glm_moe_gate_up_swiglu_q8_1_q3_k",
    c"fwe_glm_moe_gate_up_swiglu_q8_1_iq2_xs",
    c"fwe_glm_moe_gate_up_swiglu_q8_1_iq3_xxs",
    c"fwe_glm_moe_gate_up_swiglu_q8_1_iq4_xs",
    c"fwe_glm_moe_down_accum_q8_0",
    c"fwe_glm_moe_down_accum_q4_k",
    c"fwe_glm_moe_down_accum_q5_k",
    c"fwe_glm_moe_down_accum_q6_k",
    c"fwe_glm_moe_down_accum_q2_k",
    c"fwe_glm_moe_down_accum_q3_k",
    c"fwe_glm_moe_down_accum_iq2_xs",
    c"fwe_glm_moe_down_accum_iq3_xxs",
    c"fwe_glm_moe_down_accum_iq4_xs",
    c"fwe_glm_head_gemv_q8_0_k1",
    c"fwe_glm_head_gemv_q4_k_k1",
    c"fwe_glm_head_gemv_q5_k_k1",
    c"fwe_glm_head_gemv_q6_k_k1",
    c"fwe_glm_head_gemv_q2_k_k1",
    c"fwe_glm_head_gemv_q3_k_k1",
    c"fwe_glm_head_gemv_iq2_xs_k1",
    c"fwe_glm_head_gemv_iq3_xxs_k1",
    c"fwe_glm_head_gemv_iq4_xs_k1",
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
#define __launch_bounds__(...)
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

inline unsigned int atomicAdd(unsigned int* addr, unsigned int val) {
    unsigned int old = *addr;
    *addr = old + val;
    return old;
}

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
    fn parse_only_glm_small_unit() -> Result<(), String> {
        syntax_check_unit(&GLM_SMALL_UNIT)
    }

    #[test]
    fn parse_only_glm_kda_unit() -> Result<(), String> {
        syntax_check_unit(&GLM_KDA_UNIT)
    }

    #[test]
    fn parse_only_glm_mla_indexer_unit() -> Result<(), String> {
        syntax_check_unit(&GLM_MLA_INDEXER_UNIT)
    }

    #[test]
    fn parse_only_glm_moe_tile_unit() -> Result<(), String> {
        syntax_check_unit(&GLM_MOE_TILE_UNIT)?;
        // Also parse under `CUDA_PRELUDE` with a 32-bit-mask CUDA warp-sync stub.
        const HOST_CUDA_PARSE_STUB: &str = r#"
#include <math.h>

#define __global__
#define __launch_bounds__(...)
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

inline unsigned int atomicAdd(unsigned int* addr, unsigned int val) {
    unsigned int old = *addr;
    *addr = old + val;
    return old;
}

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
        let mut cmd = Command::new("c++");
        cmd.args([
            "-fsyntax-only",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Wno-unknown-pragmas",
            "-x",
            "c++",
            "-",
        ]);
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|err| format!("failed spawning `c++` for CUDA parse check: {err}"))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(HOST_CUDA_PARSE_STUB.as_bytes())
                .and_then(|()| stdin.write_all(HOST_CUDA_BUILTINS_STUB.as_bytes()))
                .and_then(|()| stdin.write_all(b"\n#line 1 \"prelude_cuda.cuh\"\n"))
                .and_then(|()| stdin.write_all(CUDA_PRELUDE.as_bytes()))
                .and_then(|()| stdin.write_all(b"\n#line 1 \"glm_moe_tile.cu\"\n"))
                .and_then(|()| stdin.write_all(GLM_MOE_TILE_UNIT.source().as_bytes()))
                .map_err(|err| format!("failed piping glm_moe_tile.cu into `c++`: {err}"))?;
        }
        let out = child
            .wait_with_output()
            .map_err(|err| format!("failed waiting on `c++` for CUDA parse check: {err}"))?;
        if out.status.success() {
            Ok(())
        } else {
            Err(format!(
                "`c++ -fsyntax-only` rejected glm_moe_tile.cu under CUDA_PRELUDE ({}):\n{}",
                out.status,
                String::from_utf8_lossy(&out.stderr)
            ))
        }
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
        assert_eq!(cuda.units().len(), SHARED_KERNEL_UNITS.len());
        assert_eq!(hip.units(), cuda.units());
        assert_eq!(cuda.entry_points().len(), SHARED_ENTRY_POINTS.len());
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
#define __launch_bounds__(...)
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

inline unsigned int atomicAdd(unsigned int* addr, unsigned int val) {
    unsigned int old = *addr;
    *addr = old + val;
    return old;
}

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
#define __launch_bounds__(...)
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
                    "-pthread",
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
#define __launch_bounds__(...)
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
#define __launch_bounds__(...)
#define __device__
#define __shared__ static
#define __constant__
#if defined(__clang__)
#define __forceinline__ inline __attribute__((always_inline))
#else
#define __forceinline__ inline
#endif
#define __restrict__

struct dim3 { unsigned int x, y, z; };
static dim3 blockIdx{0u, 0u, 0u};
static dim3 blockDim{32u, 1u, 1u};
static thread_local dim3 threadIdx{0u, 0u, 0u};

static std::barrier<> g_cta_bar_128(128);
static std::barrier<> g_cta_bar_64(64);
static std::barrier<> g_warp_barrier[4] = {
    std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32)
};
static float g_shfl_f32[4][32];
static unsigned long long g_ballot_lanes[4][32];

inline void __syncthreads() {
    if (blockDim.y == 4u) {
        g_cta_bar_128.arrive_and_wait();
    } else {
        g_cta_bar_64.arrive_and_wait();
    }
}

template <typename MaskT, typename T>
inline T __shfl_sync(MaskT, T val, int src_lane, int width = 32) {
    const unsigned int w = threadIdx.y;
    g_shfl_f32[w][threadIdx.x] = (float)val;
    g_warp_barrier[w].arrive_and_wait();
    const unsigned int base = threadIdx.x & ~(unsigned int)(width - 1);
    const float out = g_shfl_f32[w][base | ((unsigned int)src_lane & (unsigned int)(width - 1))];
    g_warp_barrier[w].arrive_and_wait();
    return (T)out;
}

template <typename MaskT, typename T>
inline T __shfl_down_sync(MaskT, T val, unsigned int delta, int width = 32) {
    const unsigned int w = threadIdx.y;
    g_shfl_f32[w][threadIdx.x] = (float)val;
    g_warp_barrier[w].arrive_and_wait();
    const unsigned int sub = threadIdx.x & (unsigned int)(width - 1);
    const unsigned int src = (sub + delta < (unsigned int)width) ? (threadIdx.x + delta) : threadIdx.x;
    const float out = g_shfl_f32[w][src];
    g_warp_barrier[w].arrive_and_wait();
    return (T)out;
}

template <typename MaskT, typename T>
inline T __shfl_xor_sync(MaskT, T val, int lane_mask, int width = 32) {
    const unsigned int w = threadIdx.y;
    g_shfl_f32[w][threadIdx.x] = (float)val;
    g_warp_barrier[w].arrive_and_wait();
    const unsigned int partner = threadIdx.x ^ ((unsigned int)lane_mask & (unsigned int)(width - 1));
    const float out = g_shfl_f32[w][partner];
    g_warp_barrier[w].arrive_and_wait();
    return (T)out;
}

template <typename MaskT>
inline unsigned long long __ballot_sync(MaskT mask, int pred) {
    const unsigned int w = threadIdx.y;
    g_ballot_lanes[w][threadIdx.x] = pred ? (1ull << threadIdx.x) : 0ull;
    g_warp_barrier[w].arrive_and_wait();
    unsigned long long acc = 0ull;
    for (unsigned int i = 0; i < 32u; ++i) acc |= g_ballot_lanes[w][i];
    g_warp_barrier[w].arrive_and_wait();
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
    const unsigned int n_threads = 32u * warps_y;
    std::barrier<> step_bar(n_threads);
    std::vector<std::thread> threads;
    threads.reserve(n_threads);
    for (unsigned int tid = 0; tid < n_threads; ++tid) {
        threads.emplace_back([&, tid]() {
            const unsigned int lane = tid & 31u;
            const unsigned int ty = tid >> 5u;
            for (unsigned int bx = 0; bx < grid_x; ++bx) {
                if (tid == 0u) {
                    blockDim = {32u, warps_y, 1u};
                    blockIdx = {bx, 0u, 0u};
                }
                step_bar.arrive_and_wait();
                threadIdx = {lane, ty, 0u};
                fn();
                step_bar.arrive_and_wait();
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
        std::vector<float> out_k1(OUT_DIM, 0.0f);
        run_grid_warps(1u, WARPS, [&]() {
            switch (w_idx) {
                case 0: fwe_glm_gemv_q8_0_k1(w_raw.data(), y_q8_full.data(), out_k1.data(), IN_DIM, OUT_DIM); break;
                case 1: fwe_glm_gemv_q2_k_k1(w_raw.data(), y_q8_full.data(), out_k1.data(), IN_DIM, OUT_DIM); break;
                case 2: fwe_glm_gemv_q3_k_k1(w_raw.data(), y_q8_full.data(), out_k1.data(), IN_DIM, OUT_DIM); break;
                case 3: fwe_glm_gemv_q4_k_k1(w_raw.data(), y_q8_full.data(), out_k1.data(), IN_DIM, OUT_DIM); break;
                case 4: fwe_glm_gemv_q5_k_k1(w_raw.data(), y_q8_full.data(), out_k1.data(), IN_DIM, OUT_DIM); break;
                case 5: fwe_glm_gemv_q6_k_k1(w_raw.data(), y_q8_full.data(), out_k1.data(), IN_DIM, OUT_DIM); break;
                case 6: fwe_glm_gemv_iq2_xs_k1(w_raw.data(), iq2_grid, y_q8_full.data(), out_k1.data(), IN_DIM, OUT_DIM); break;
                case 7: fwe_glm_gemv_iq3_xxs_k1(w_raw.data(), iq3_grid, y_q8_full.data(), out_k1.data(), IN_DIM, OUT_DIM); break;
                case 8: fwe_glm_gemv_iq4_xs_k1(w_raw.data(), y_q8_full.data(), out_k1.data(), IN_DIM, OUT_DIM); break;
                default: break;
            }
        });
        write_bin(
            dir + "/out_" + std::to_string(w_idx) + "_fast_k1.bin",
            out_k1.data(),
            out_k1.size() * sizeof(float)
        );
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
                    "-pthread",
                    "-ffp-contract=off",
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

                let fast_k1_bytes = std::fs::read(
                    work.dir.join(format!("out_{w_idx}_fast_k1.bin")),
                )
                .map_err(|e| format!("failed reading {label} out_{w_idx}_fast_k1.bin: {e}"))?;
                assert_eq!(fast_k1_bytes.len(), OUT_DIM * 4);
                for (r, chunk) in fast_k1_bytes.as_chunks::<4>().0.iter().enumerate() {
                    let got_bits = u32::from_le_bytes(*chunk);
                    assert_eq!(
                        got_bits, col0_k1[r],
                        "{label} {qtype:?} fast_k1 row={r}: got=0x{got_bits:08x} want=0x{:08x}",
                        col0_k1[r]
                    );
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

    #[test]
    fn glm_small_kernels_match_ieee_glm5_ops_bit_for_bit_on_hip_and_cuda() -> Result<(), String> {
        use fwe_core::glm5::{HC_MIX, HC_STREAMS};
        use fwe_core::ieee_glm5_ops::{
            ieee_gemv_f32_scaled, ieee_hc_coefficients, ieee_hc_collapse, ieee_hc_combine,
            ieee_hc_embed, ieee_hc_mean, ieee_moe_accumulate, ieee_rms_norm_unweighted,
            ieee_rms_norm_weighted, ieee_route_top_k, ieee_swiglu_clamp,
        };
        use fwe_core::ieee_lane32::ieee_rsqrt_f32;
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        struct TempFiles {
            cpp: std::path::PathBuf,
            inp: std::path::PathBuf,
            out: std::path::PathBuf,
            bin: std::path::PathBuf,
        }
        impl Drop for TempFiles {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.cpp);
                let _ = std::fs::remove_file(&self.inp);
                let _ = std::fs::remove_file(&self.out);
                let _ = std::fs::remove_file(&self.bin);
            }
        }

        let warp_emu_stub = r#"
#include <barrier>
#include <functional>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <thread>
#include <vector>

#define __global__
#define __launch_bounds__(...)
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
static thread_local dim3 blockIdx = {0, 0, 0};
static thread_local dim3 blockDim = {32, 1, 1};
static thread_local dim3 threadIdx = {0, 0, 0};

inline void __syncthreads() {}

float sm_collapsed[65536];

static std::barrier<> g_shfl_barrier(32);
static unsigned int g_shfl_u32[32];
static thread_local unsigned int g_lane = 0;

template <typename MaskT, typename T>
inline T __shfl_sync(MaskT, T val, int src_lane, int width = 32) {
    static_assert(sizeof(T) == 4, "shfl expects 32-bit lane value");
    g_shfl_u32[g_lane] = __builtin_bit_cast(unsigned int, val);
    g_shfl_barrier.arrive_and_wait();
    const unsigned int base = g_lane & ~(unsigned int)(width - 1);
    const unsigned int out = g_shfl_u32[base | ((unsigned int)src_lane & (unsigned int)(width - 1))];
    g_shfl_barrier.arrive_and_wait();
    return __builtin_bit_cast(T, out);
}

template <typename MaskT, typename T>
inline T __shfl_down_sync(MaskT, T val, unsigned int delta, int width = 32) {
    static_assert(sizeof(T) == 4, "shfl expects 32-bit lane value");
    g_shfl_u32[g_lane] = __builtin_bit_cast(unsigned int, val);
    g_shfl_barrier.arrive_and_wait();
    const unsigned int sub = g_lane & (unsigned int)(width - 1);
    const unsigned int src = (sub + delta < (unsigned int)width) ? (g_lane + delta) : g_lane;
    const unsigned int out = g_shfl_u32[src];
    g_shfl_barrier.arrive_and_wait();
    return __builtin_bit_cast(T, out);
}

template <typename MaskT, typename T>
inline T __shfl_xor_sync(MaskT, T val, int lane_mask, int width = 32) {
    static_assert(sizeof(T) == 4, "shfl expects 32-bit lane value");
    g_shfl_u32[g_lane] = __builtin_bit_cast(unsigned int, val);
    g_shfl_barrier.arrive_and_wait();
    const unsigned int partner = g_lane ^ ((unsigned int)lane_mask & (unsigned int)(width - 1));
    const unsigned int out = g_shfl_u32[partner];
    g_shfl_barrier.arrive_and_wait();
    return __builtin_bit_cast(T, out);
}

template <typename MaskT>
inline unsigned long long __ballot_sync(MaskT, int pred) { return pred ? 1ull : 0ull; }
"#;

        let driver_main = r#"
struct WarpPool {
    std::barrier<> start_bar;
    std::barrier<> done_bar;
    std::function<void(u32)> task;
    bool stop = false;
    std::vector<std::thread> workers;

    WarpPool() : start_bar(33), done_bar(33) {
        workers.reserve(32);
        for (u32 lane = 0; lane < 32; ++lane) {
            workers.emplace_back([this, lane]() {
                g_lane = lane;
                for (;;) {
                    start_bar.arrive_and_wait();
                    if (stop) break;
                    task(lane);
                    done_bar.arrive_and_wait();
                }
            });
        }
    }

    ~WarpPool() {
        stop = true;
        start_bar.arrive_and_wait();
        for (auto& th : workers) th.join();
    }

    void run_warp_grid(u32 n_warps, const std::function<void()>& fn) {
        for (u32 w = 0; w < n_warps; ++w) {
            task = [w, &fn](u32 lane) {
                blockIdx = {w, 0u, 0u};
                blockDim = {32u, 1u, 1u};
                threadIdx = {lane, 0u, 0u};
                fn();
            };
            start_bar.arrive_and_wait();
            done_bar.arrive_and_wait();
        }
    }

    void run_1d(u64 total, const std::function<void()>& fn) {
        const u32 blocks = (u32)((total + 31ull) / 32ull);
        run_warp_grid(blocks, fn);
    }

    void run_2d_warps(u32 grid_x, u32 grid_y, const std::function<void()>& fn) {
        for (u32 by = 0; by < grid_y; ++by) {
            for (u32 bx = 0; bx < grid_x; ++bx) {
                task = [bx, by, &fn](u32 lane) {
                    blockIdx = {bx, by, 0u};
                    blockDim = {32u, 1u, 1u};
                    threadIdx = {lane, 0u, 0u};
                    fn();
                };
                start_bar.arrive_and_wait();
                done_bar.arrive_and_wait();
            }
        }
    }
};

static bool read_f32(FILE* fp, std::vector<float>& dst) {
    return fread(dst.data(), sizeof(float), dst.size(), fp) == dst.size();
}
static bool write_f32(FILE* fp, const std::vector<float>& src) {
    return fwrite(src.data(), sizeof(float), src.size(), fp) == src.size();
}
static bool write_u32(FILE* fp, const std::vector<u32>& src) {
    return fwrite(src.data(), sizeof(u32), src.size(), fp) == src.size();
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    FILE* in_fp = fopen(argv[1], "rb");
    FILE* out_fp = fopen(argv[2], "wb");
    if (!in_fp || !out_fp) return 3;

    u32 header[7] = {};
    if (fread(header, sizeof(u32), 7, in_fp) != 7) return 4;
    const u32 cols = header[0];
    const u32 n_vec = header[1];
    const u32 n_short = header[2];
    const u32 hidden = header[3];
    const u32 n_experts = header[4];
    const u32 top_k = header[5];
    const u32 sinkhorn_iters = header[6];

    float scalars[5] = {};
    if (fread(scalars, sizeof(float), 5, in_fp) != 5) return 5;
    const float rms_eps = scalars[0];
    const float hc_eps = scalars[1];
    const float swiglu_limit = scalars[2];
    const float routing_scale = scalars[3];
    const float gemv_scale = scalars[4];

    std::vector<float> x_vec((size_t)cols * n_vec);
    std::vector<float> w_vec(n_vec);
    std::vector<float> b_vec(n_vec);
    std::vector<float> x_short((size_t)cols * n_short);
    std::vector<float> gate_vec((size_t)cols * n_vec);
    std::vector<float> up_vec((size_t)cols * n_vec);
    std::vector<float> emb((size_t)cols * hidden);
    std::vector<float> hc_mixes((size_t)cols * GLM_HC_MIX);
    std::vector<float> hc_scale(3);
    std::vector<float> hc_base(GLM_HC_MIX);
    std::vector<float> hc_y((size_t)cols * hidden);
    std::vector<float> hc_res((size_t)cols * GLM_HC_STREAMS * hidden);
    std::vector<float> router_logits((size_t)cols * n_experts);
    std::vector<float> router_bias(n_experts);
    std::vector<float> moe_exps((size_t)cols * top_k * hidden);
    std::vector<float> moe_shared((size_t)cols * hidden);
    std::vector<float> gemv_w((size_t)n_experts * hidden);

    if (!read_f32(in_fp, x_vec) || !read_f32(in_fp, w_vec) || !read_f32(in_fp, b_vec) ||
        !read_f32(in_fp, x_short) || !read_f32(in_fp, gate_vec) || !read_f32(in_fp, up_vec) ||
        !read_f32(in_fp, emb) || !read_f32(in_fp, hc_mixes) || !read_f32(in_fp, hc_scale) ||
        !read_f32(in_fp, hc_base) || !read_f32(in_fp, hc_y) || !read_f32(in_fp, hc_res) ||
        !read_f32(in_fp, router_logits) || !read_f32(in_fp, router_bias) ||
        !read_f32(in_fp, moe_exps) || !read_f32(in_fp, moe_shared) || !read_f32(in_fp, gemv_w)) {
        return 6;
    }

    WarpPool pool;

    std::vector<float> out_rms_u((size_t)cols * n_vec);
    pool.run_warp_grid(cols, [&]() {
        fwe_glm_rms_norm_f32(x_vec.data(), out_rms_u.data(), n_vec, cols, rms_eps);
    });

    std::vector<float> out_rms_short((size_t)cols * n_short);
    pool.run_warp_grid(cols, [&]() {
        fwe_glm_rms_norm_f32(x_short.data(), out_rms_short.data(), n_short, cols, rms_eps);
    });

    std::vector<float> out_rms_w((size_t)cols * n_vec);
    pool.run_warp_grid(cols, [&]() {
        fwe_glm_rms_norm_weighted_f32(x_vec.data(), w_vec.data(), out_rms_w.data(), n_vec, cols, rms_eps);
    });

    std::vector<float> out_swiglu((size_t)cols * n_vec);
    pool.run_1d((u64)cols * n_vec, [&]() {
        fwe_glm_swiglu_clamp_f32(gate_vec.data(), up_vec.data(), out_swiglu.data(), n_vec, cols, swiglu_limit);
    });

    std::vector<float> out_hc_emb((size_t)cols * GLM_HC_STREAMS * hidden);
    pool.run_1d((u64)cols * hidden, [&]() {
        fwe_glm_hc_embed_f32(emb.data(), out_hc_emb.data(), hidden, cols);
    });

    std::vector<float> out_hc_norm((size_t)cols * GLM_HC_STREAMS * hidden);
    pool.run_warp_grid(cols, [&]() {
        fwe_glm_rms_norm_f32(hc_res.data(), out_hc_norm.data(), GLM_HC_STREAMS * hidden, cols, rms_eps);
    });

    std::vector<float> out_hc_pre((size_t)cols * GLM_HC_STREAMS);
    std::vector<float> out_hc_post((size_t)cols * GLM_HC_STREAMS);
    std::vector<float> out_hc_comb((size_t)cols * GLM_HC_STREAMS * GLM_HC_STREAMS);
    pool.run_1d((u64)cols, [&]() {
        fwe_glm_hc_coefficients_f32(
            hc_mixes.data(), hc_scale.data(), hc_base.data(),
            out_hc_pre.data(), out_hc_post.data(), out_hc_comb.data(),
            cols, hc_eps, sinkhorn_iters
        );
    });

    std::vector<float> out_hc_col((size_t)cols * hidden);
    pool.run_1d((u64)cols * hidden, [&]() {
        fwe_glm_hc_collapse_f32(hc_res.data(), out_hc_pre.data(), out_hc_col.data(), hidden, cols);
    });

    std::vector<float> out_hc_comb_res((size_t)cols * GLM_HC_STREAMS * hidden);
    pool.run_1d((u64)cols * hidden, [&]() {
        fwe_glm_hc_combine_f32(
            hc_y.data(), hc_res.data(), out_hc_post.data(), out_hc_comb.data(),
            out_hc_comb_res.data(), hidden, cols
        );
    });

    std::vector<float> out_hc_mean((size_t)cols * hidden);
    pool.run_1d((u64)cols * hidden, [&]() {
        fwe_glm_hc_mean_f32(out_hc_comb_res.data(), out_hc_mean.data(), hidden, cols);
    });

    std::vector<u32> out_r_exp_norm((size_t)cols * top_k);
    std::vector<float> out_r_w_norm((size_t)cols * top_k);
    pool.run_warp_grid(cols, [&]() {
        fwe_glm_router_top_k_f32(
            router_logits.data(), router_bias.data(),
            out_r_exp_norm.data(), out_r_w_norm.data(),
            n_experts, top_k, cols, 1u, routing_scale
        );
    });

    std::vector<u32> out_r_exp_raw((size_t)cols * top_k);
    std::vector<float> out_r_w_raw((size_t)cols * top_k);
    pool.run_warp_grid(cols, [&]() {
        fwe_glm_router_top_k_f32(
            router_logits.data(), router_bias.data(),
            out_r_exp_raw.data(), out_r_w_raw.data(),
            n_experts, top_k, cols, 0u, routing_scale
        );
    });

    std::vector<float> out_moe_shared((size_t)cols * hidden);
    pool.run_1d((u64)cols * hidden, [&]() {
        fwe_glm_moe_accumulate_with_shared_f32(
            moe_exps.data(), out_r_w_norm.data(), moe_shared.data(), out_moe_shared.data(),
            hidden, top_k, cols
        );
    });

    std::vector<float> out_gemv_scaled((size_t)cols * n_experts);
    pool.run_2d_warps(n_experts, cols, [&]() {
        fwe_glm_gemv_f32_scaled(
            gemv_w.data(), emb.data(), out_gemv_scaled.data(),
            hidden, n_experts, cols, gemv_scale
        );
    });

    if (!write_f32(out_fp, out_rms_u) || !write_f32(out_fp, out_rms_short) ||
        !write_f32(out_fp, out_rms_w) || !write_f32(out_fp, out_swiglu) || !write_f32(out_fp, out_hc_emb) ||
        !write_f32(out_fp, out_hc_norm) || !write_f32(out_fp, out_hc_pre) ||
        !write_f32(out_fp, out_hc_post) || !write_f32(out_fp, out_hc_comb) ||
        !write_f32(out_fp, out_hc_col) || !write_f32(out_fp, out_hc_comb_res) ||
        !write_f32(out_fp, out_hc_mean) || !write_u32(out_fp, out_r_exp_norm) ||
        !write_f32(out_fp, out_r_w_norm) || !write_u32(out_fp, out_r_exp_raw) ||
        !write_f32(out_fp, out_r_w_raw) || !write_f32(out_fp, out_moe_shared) || !write_f32(out_fp, out_gemv_scaled)) {
        return 7;
    }
    fclose(in_fp);
    fclose(out_fp);
    return 0;
}
"#;

        let n_vec = 128usize;
        let n_short = 37usize;
        let hidden = 64usize;
        let n_experts = 288usize;
        let top_k = 8usize;
        let sinkhorn_iters = 20u32;
        let rms_eps = 1e-5_f32;
        let hc_eps = 1e-6_f32;
        let swiglu_limit = 10.0_f32;
        let routing_scale = 2.5_f32;

        let mut rng = SplitMix64::new(0x51a7_c0de_2026_1230);
        let mut next_f32 = |scale: f32| -> f32 {
            let r = rng.next_u64();
            let unit = ((r >> 40) as f32) * (1.0_f32 / ((1u64 << 24) as f32));
            (unit * 2.0_f32 - 1.0_f32) * scale
        };

        let push_f32s = |buf: &mut Vec<u8>, xs: &[f32]| {
            for &v in xs {
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        };
        let push_u32s = |buf: &mut Vec<u8>, xs: &[u32]| {
            for &v in xs {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        };

        // Compile one binary per vendor prelude, then test `cols = 1, 4, 8` against Rust reference.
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
                "fwe_glm_small_{label}_{}_{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            );
            let dir = std::env::temp_dir();
            let files = TempFiles {
                cpp: dir.join(format!("{tag}.cpp")),
                inp: dir.join(format!("{tag}.in")),
                out: dir.join(format!("{tag}.out")),
                bin: dir.join(&tag),
            };
            let asm_open = if label == "cuda" {
                "#define asm(...) (res = 0.0f)\n"
            } else {
                ""
            };
            let asm_close = if label == "cuda" {
                "\n#undef asm\n"
            } else {
                ""
            };
            let source = format!(
                "{warp_emu_stub}\n{vendor_extra}\n{asm_open}#line 1 \"{prelude_name}\"\n{prelude_src}{asm_close}\n#line 1 \"glm_small.cu\"\n{}\n{driver_main}",
                GLM_SMALL_UNIT.source()
            );
            std::fs::write(&files.cpp, source)
                .map_err(|e| format!("failed writing {label} glm_small C++: {e}"))?;

            let compile = Command::new("c++")
                .args([
                    "-std=c++20",
                    "-O2",
                    "-pthread",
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
                .map_err(|e| format!("failed spawning `c++` for {label} glm_small: {e}"))?;
            if !compile.status.success() {
                return Err(format!(
                    "`c++` failed compiling {label} glm_small ({}):\n{}",
                    compile.status,
                    String::from_utf8_lossy(&compile.stderr)
                ));
            }

            for cols in [1usize, 4, 8] {
                let mut x_vec: Vec<f32> = (0..cols * n_vec).map(|_| next_f32(6.0)).collect();
                // Inject edge values: -0.0, positive/negative binary32 subnormals, extremes.
                x_vec[0] = -0.0_f32;
                x_vec[1] = f32::from_bits(0x0000_0007);
                x_vec[2] = f32::from_bits(0x8000_0123);
                x_vec[3] = -95.0_f32;
                x_vec[4] = 85.0_f32;
                if cols >= 4 {
                    // Entire column 2 filled with tiny subnormals to stress L2/RMS/softmax.
                    for i in 0..n_vec {
                        x_vec[2 * n_vec + i] = f32::from_bits(0x0000_0010 + (i as u32));
                    }
                }
                let w_vec: Vec<f32> = (0..n_vec).map(|_| next_f32(2.0)).collect();
                let b_vec: Vec<f32> = (0..n_vec).map(|_| next_f32(1.0)).collect();
                let x_short: Vec<f32> = (0..cols * n_short).map(|_| next_f32(4.0)).collect();

                let mut gate_vec: Vec<f32> = (0..cols * n_vec).map(|_| next_f32(20.0)).collect();
                let mut up_vec: Vec<f32> = (0..cols * n_vec).map(|_| next_f32(20.0)).collect();
                gate_vec[0] = -25.0_f32;
                gate_vec[1] = 25.0_f32;
                gate_vec[2] = swiglu_limit;
                gate_vec[3] = f32::from_bits(0x7fc0_0005);
                up_vec[0] = -25.0_f32;
                up_vec[1] = 25.0_f32;
                up_vec[2] = -0.0_f32;
                up_vec[3] = 1.0_f32;

                let emb: Vec<f32> = (0..cols * hidden).map(|_| next_f32(3.0)).collect();
                let hc_mixes: Vec<f32> = (0..cols * HC_MIX).map(|_| next_f32(3.0)).collect();
                let hc_scale = [0.25_f32, 0.35, 0.45];
                let mut hc_base = [0.0_f32; HC_MIX];
                for v in &mut hc_base {
                    *v = next_f32(0.5);
                }
                let hc_y: Vec<f32> = (0..cols * hidden).map(|_| next_f32(2.0)).collect();
                let hc_res: Vec<f32> = (0..cols * HC_STREAMS * hidden)
                    .map(|_| next_f32(2.0))
                    .collect();

                let mut router_logits: Vec<f32> =
                    (0..cols * n_experts).map(|_| next_f32(3.0)).collect();
                let mut router_bias: Vec<f32> = (0..n_experts).map(|_| next_f32(0.25)).collect();
                // Intentional exact multi-way tie across different warp lanes in col 0:
                // experts 3, 35 (same lane), 130, 260 share identical logit & bias -> 3 < 35 < 130 < 260 must win.
                for &e in &[3usize, 35, 130, 260] {
                    router_logits[e] = 5.5_f32;
                    router_bias[e] = 0.5_f32;
                }
                if cols >= 4 {
                    // Cold-logit column forcing ROUTER_SUM_FLOOR (2^-14) clamping.
                    for e in 0..n_experts {
                        router_logits[3 * n_experts + e] = -100.0_f32;
                    }
                }

                let mut moe_exps: Vec<f32> =
                    (0..cols * top_k * hidden).map(|_| next_f32(2.0)).collect();
                moe_exps[0] = -0.0_f32;
                let moe_shared: Vec<f32> = (0..cols * hidden).map(|_| next_f32(1.5)).collect();
                let gemv_w: Vec<f32> = (0..n_experts * hidden).map(|_| next_f32(0.5)).collect();
                let gemv_scale = ieee_rsqrt_f32((128 * 32) as f32);

                let mut in_bytes = Vec::new();
                push_u32s(
                    &mut in_bytes,
                    &[
                        cols as u32,
                        n_vec as u32,
                        n_short as u32,
                        hidden as u32,
                        n_experts as u32,
                        top_k as u32,
                        sinkhorn_iters,
                    ],
                );
                push_f32s(
                    &mut in_bytes,
                    &[rms_eps, hc_eps, swiglu_limit, routing_scale, gemv_scale],
                );
                for slice in [
                    &x_vec[..],
                    &w_vec[..],
                    &b_vec[..],
                    &x_short[..],
                    &gate_vec[..],
                    &up_vec[..],
                    &emb[..],
                    &hc_mixes[..],
                    &hc_scale[..],
                    &hc_base[..],
                    &hc_y[..],
                    &hc_res[..],
                    &router_logits[..],
                    &router_bias[..],
                    &moe_exps[..],
                    &moe_shared[..],
                    &gemv_w[..],
                ] {
                    push_f32s(&mut in_bytes, slice);
                }
                std::fs::write(&files.inp, &in_bytes)
                    .map_err(|e| format!("failed writing {label} k={cols} input: {e}"))?;

                let run = Command::new(&files.bin)
                    .arg(&files.inp)
                    .arg(&files.out)
                    .output()
                    .map_err(|e| format!("failed running {label} k={cols} glm_small: {e}"))?;
                if !run.status.success() {
                    return Err(format!(
                        "{label} k={cols} glm_small exited with {}: {}",
                        run.status,
                        String::from_utf8_lossy(&run.stderr)
                    ));
                }

                let got_raw = std::fs::read(&files.out)
                    .map_err(|e| format!("failed reading {label} k={cols} output: {e}"))?;
                if !got_raw.len().is_multiple_of(4) {
                    return Err(format!(
                        "{label} k={cols} output byte length {} not divisible by 4",
                        got_raw.len()
                    ));
                }
                let got_words: Vec<u32> = got_raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| u32::from_le_bytes(b))
                    .collect();

                // Compute Rust `fwe_core::ieee_glm5_ops` ground truth across all `cols` columns.
                let mut ref_rms_u = vec![0.0_f32; cols * n_vec];
                let mut ref_rms_short = vec![0.0_f32; cols * n_short];
                let mut ref_rms_w = vec![0.0_f32; cols * n_vec];
                let mut ref_swiglu = vec![0.0_f32; cols * n_vec];
                let mut ref_hc_emb = vec![0.0_f32; cols * HC_STREAMS * hidden];
                let mut ref_hc_norm = vec![0.0_f32; cols * HC_STREAMS * hidden];
                let mut ref_hc_pre = vec![0.0_f32; cols * HC_STREAMS];
                let mut ref_hc_post = vec![0.0_f32; cols * HC_STREAMS];
                let mut ref_hc_comb = vec![0.0_f32; cols * HC_STREAMS * HC_STREAMS];
                let mut ref_hc_col = vec![0.0_f32; cols * hidden];
                let mut ref_hc_comb_res = vec![0.0_f32; cols * HC_STREAMS * hidden];
                let mut ref_hc_mean = vec![0.0_f32; cols * hidden];
                let mut ref_r_exp_norm = vec![0u32; cols * top_k];
                let mut ref_r_w_norm = vec![0.0_f32; cols * top_k];
                let mut ref_r_exp_raw = vec![0u32; cols * top_k];
                let mut ref_r_w_raw = vec![0.0_f32; cols * top_k];
                let mut ref_moe_shared = vec![0.0_f32; cols * hidden];

                for c in 0..cols {
                    let xv = &x_vec[c * n_vec..(c + 1) * n_vec];
                    let xs = &x_short[c * n_short..(c + 1) * n_short];
                    ieee_rms_norm_unweighted(
                        xv,
                        rms_eps,
                        &mut ref_rms_u[c * n_vec..(c + 1) * n_vec],
                    )
                    .map_err(|e| e.to_string())?;
                    ieee_rms_norm_unweighted(
                        xs,
                        rms_eps,
                        &mut ref_rms_short[c * n_short..(c + 1) * n_short],
                    )
                    .map_err(|e| e.to_string())?;
                    ieee_rms_norm_weighted(
                        xv,
                        &w_vec,
                        rms_eps,
                        &mut ref_rms_w[c * n_vec..(c + 1) * n_vec],
                    )
                    .map_err(|e| e.to_string())?;
                    ieee_swiglu_clamp(
                        &gate_vec[c * n_vec..(c + 1) * n_vec],
                        &up_vec[c * n_vec..(c + 1) * n_vec],
                        swiglu_limit,
                        &mut ref_swiglu[c * n_vec..(c + 1) * n_vec],
                    )
                    .map_err(|e| e.to_string())?;

                    let s_span = HC_STREAMS * hidden;
                    ieee_hc_embed(
                        &emb[c * hidden..(c + 1) * hidden],
                        &mut ref_hc_emb[c * s_span..(c + 1) * s_span],
                    )
                    .map_err(|e| e.to_string())?;
                    ieee_rms_norm_unweighted(
                        &hc_res[c * s_span..(c + 1) * s_span],
                        rms_eps,
                        &mut ref_hc_norm[c * s_span..(c + 1) * s_span],
                    )
                    .map_err(|e| e.to_string())?;
                    let mut m_arr = [0.0_f32; HC_MIX];
                    m_arr.copy_from_slice(&hc_mixes[c * HC_MIX..(c + 1) * HC_MIX]);
                    let coeffs =
                        ieee_hc_coefficients(&m_arr, &hc_scale, &hc_base, hc_eps, sinkhorn_iters)
                            .map_err(|e| e.to_string())?;
                    ref_hc_pre[c * HC_STREAMS..(c + 1) * HC_STREAMS].copy_from_slice(coeffs.pre());
                    ref_hc_post[c * HC_STREAMS..(c + 1) * HC_STREAMS]
                        .copy_from_slice(coeffs.post());
                    for s in 0..HC_STREAMS {
                        for d in 0..HC_STREAMS {
                            ref_hc_comb[c * HC_STREAMS * HC_STREAMS + s * HC_STREAMS + d] =
                                coeffs.comb()[s][d];
                        }
                    }
                    ieee_hc_collapse(
                        &hc_res[c * s_span..(c + 1) * s_span],
                        coeffs.pre(),
                        &mut ref_hc_col[c * hidden..(c + 1) * hidden],
                    )
                    .map_err(|e| e.to_string())?;
                    ieee_hc_combine(
                        &hc_y[c * hidden..(c + 1) * hidden],
                        &hc_res[c * s_span..(c + 1) * s_span],
                        coeffs.post(),
                        coeffs.comb(),
                        &mut ref_hc_comb_res[c * s_span..(c + 1) * s_span],
                    )
                    .map_err(|e| e.to_string())?;
                    ieee_hc_mean(
                        &ref_hc_comb_res[c * s_span..(c + 1) * s_span],
                        &mut ref_hc_mean[c * hidden..(c + 1) * hidden],
                    )
                    .map_err(|e| e.to_string())?;

                    let meta_norm = ieee_route_top_k(
                        &router_logits[c * n_experts..(c + 1) * n_experts],
                        &router_bias,
                        top_k,
                        true,
                        routing_scale,
                        &mut ref_r_exp_norm[c * top_k..(c + 1) * top_k],
                        &mut ref_r_w_norm[c * top_k..(c + 1) * top_k],
                    )
                    .map_err(|e| e.to_string())?;
                    if c == 0 {
                        assert!(meta_norm.tied());
                        assert_eq!(&ref_r_exp_norm[..4], &[3, 35, 130, 260]);
                    }
                    ieee_route_top_k(
                        &router_logits[c * n_experts..(c + 1) * n_experts],
                        &router_bias,
                        top_k,
                        false,
                        routing_scale,
                        &mut ref_r_exp_raw[c * top_k..(c + 1) * top_k],
                        &mut ref_r_w_raw[c * top_k..(c + 1) * top_k],
                    )
                    .map_err(|e| e.to_string())?;

                    ieee_moe_accumulate(
                        &moe_exps[c * top_k * hidden..(c + 1) * top_k * hidden],
                        &ref_r_w_norm[c * top_k..(c + 1) * top_k],
                        Some(&moe_shared[c * hidden..(c + 1) * hidden]),
                        hidden,
                        &mut ref_moe_shared[c * hidden..(c + 1) * hidden],
                    )
                    .map_err(|e| e.to_string())?;
                }

                let mut cursor = 0usize;
                let check_f32_block = |cursor: &mut usize,
                                       name: &str,
                                       want: &[f32]|
                 -> Result<(), String> {
                    let got = got_words
                        .get(*cursor..*cursor + want.len())
                        .ok_or_else(|| format!("{label} k={cols} truncated output at {name}"))?;
                    *cursor += want.len();
                    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                        if w.is_nan() {
                            if !f32::from_bits(g).is_nan() {
                                return Err(format!(
                                    "{label} k={cols} {name}[{i}] expected NaN propagation, got gpu=0x{g:08x}"
                                ));
                            }
                            continue;
                        }
                        let wb = w.to_bits();
                        if g != wb {
                            return Err(format!(
                                "{label} k={cols} {name}[{i}] bit mismatch: gpu=0x{g:08x} rust=0x{wb:08x}"
                            ));
                        }
                    }
                    Ok(())
                };
                let check_u32_block = |cursor: &mut usize,
                                       name: &str,
                                       want: &[u32]|
                 -> Result<(), String> {
                    let got = got_words
                        .get(*cursor..*cursor + want.len())
                        .ok_or_else(|| format!("{label} k={cols} truncated output at {name}"))?;
                    *cursor += want.len();
                    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                        if g != w {
                            return Err(format!(
                                "{label} k={cols} {name}[{i}] mismatch: gpu={g} rust={w}"
                            ));
                        }
                    }
                    Ok(())
                };

                let mut ref_gemv_scaled = vec![0.0_f32; cols * n_experts];
                ieee_gemv_f32_scaled(
                    &gemv_w,
                    &emb,
                    hidden,
                    n_experts,
                    cols,
                    gemv_scale,
                    &mut ref_gemv_scaled,
                )
                .map_err(|e| e.to_string())?;

                check_f32_block(&mut cursor, "rms_norm_unweighted", &ref_rms_u)?;
                check_f32_block(&mut cursor, "rms_norm_short", &ref_rms_short)?;
                check_f32_block(&mut cursor, "rms_norm_weighted", &ref_rms_w)?;
                check_f32_block(&mut cursor, "swiglu_clamp", &ref_swiglu)?;
                check_f32_block(&mut cursor, "hc_embed", &ref_hc_emb)?;
                check_f32_block(&mut cursor, "hc_normalize", &ref_hc_norm)?;
                check_f32_block(&mut cursor, "hc_pre", &ref_hc_pre)?;
                check_f32_block(&mut cursor, "hc_post", &ref_hc_post)?;
                check_f32_block(&mut cursor, "hc_comb", &ref_hc_comb)?;
                check_f32_block(&mut cursor, "hc_collapse", &ref_hc_col)?;
                check_f32_block(&mut cursor, "hc_combine", &ref_hc_comb_res)?;
                check_f32_block(&mut cursor, "hc_mean", &ref_hc_mean)?;
                check_u32_block(&mut cursor, "router_experts_norm", &ref_r_exp_norm)?;
                check_f32_block(&mut cursor, "router_weights_norm", &ref_r_w_norm)?;
                check_u32_block(&mut cursor, "router_experts_raw", &ref_r_exp_raw)?;
                check_f32_block(&mut cursor, "router_weights_raw", &ref_r_w_raw)?;
                check_f32_block(&mut cursor, "moe_accumulate_shared", &ref_moe_shared)?;
                check_f32_block(&mut cursor, "gemv_f32_scaled", &ref_gemv_scaled)?;
                assert_eq!(cursor, got_words.len());
            }
        }
        Ok(())
    }

    #[test]
    fn glm_kda_kernel_matches_rust_ieee_kda_bit_for_bit() -> Result<(), String> {
        use fwe_core::ieee_kda::{
            IeeeKdaArena, IeeeKdaLayerParams, IeeeKdaProjectedInputs, IeeeKdaSpec,
        };
        use fwe_core::ieee_lane32::{q8_1_row_bytes, quantize_q8_1_row};
        use fwe_core::kda::{GateForm, KDA_CONV_KERNEL};
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        struct TempFiles {
            cpp: std::path::PathBuf,
            inp: std::path::PathBuf,
            out: std::path::PathBuf,
            bin: std::path::PathBuf,
        }
        impl Drop for TempFiles {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.cpp);
                let _ = std::fs::remove_file(&self.inp);
                let _ = std::fs::remove_file(&self.out);
                let _ = std::fs::remove_file(&self.bin);
            }
        }

        let warp_stub = r#"
#include <cstring>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <ucontext.h>
#include <vector>

#define __global__
#define __launch_bounds__(...)
#define __device__
#define __shared__ static
#define __constant__
#if defined(__clang__)
#define __forceinline__ inline __attribute__((always_inline))
#else
#define __forceinline__ inline
#endif
#define __restrict__

struct dim3 { unsigned int x, y, z; };
static constexpr unsigned int MAX_WARPS = 16u;
static constexpr unsigned int MAX_THREADS = MAX_WARPS * 32u;
static ucontext_t g_main_ctx;
static ucontext_t g_tid_ctx[MAX_THREADS];
static unsigned int g_tid = 0u;
static unsigned int g_n_warps = 1u;
static unsigned int g_shfl_buf[MAX_THREADS] = {};
static uint32_t g_shfl_bits[2][32];
static dim3 g_blockIdx = {0u, 0u, 0u};
static dim3 g_blockDim = {32u, 1u, 1u};
static dim3 g_threadIdx[MAX_THREADS];

#define blockIdx (g_blockIdx)
#define blockDim (g_blockDim)
#define threadIdx (g_threadIdx[g_tid])

static inline void warp_barrier_wait() {
    const unsigned int cur = g_tid;
    const unsigned int base = cur & ~31u;
    const unsigned int next = base | ((cur + 1u) & 31u);
    g_tid = next;
    swapcontext(&g_tid_ctx[cur], &g_tid_ctx[next]);
}

inline void __syncthreads() {
    const unsigned int cur = g_tid;
    const unsigned int total = g_n_warps * 32u;
    const unsigned int next = (cur + 1u < total) ? (cur + 1u) : 0u;
    g_tid = next;
    swapcontext(&g_tid_ctx[cur], &g_tid_ctx[next]);
}

template <typename MaskT, typename T>
inline T __shfl_sync(MaskT, T val, int src_lane, int width = 32) {
    uint32_t raw = 0u;
    std::memcpy(&raw, &val, sizeof(T));
    const unsigned int lane = g_tid & 31u;
    const unsigned int buf = g_shfl_buf[g_tid];
    g_shfl_buf[g_tid] = buf ^ 1u;
    g_shfl_bits[buf][lane] = raw;
    warp_barrier_wait();
    const unsigned int base = lane & ~(unsigned int)(width - 1);
    const uint32_t out_raw = g_shfl_bits[buf][base | ((unsigned int)src_lane & (unsigned int)(width - 1))];
    T out{};
    std::memcpy(&out, &out_raw, sizeof(T));
    return out;
}

template <typename MaskT, typename T>
inline T __shfl_down_sync(MaskT, T val, unsigned int delta, int width = 32) {
    uint32_t raw = 0u;
    std::memcpy(&raw, &val, sizeof(T));
    const unsigned int lane = g_tid & 31u;
    const unsigned int buf = g_shfl_buf[g_tid];
    g_shfl_buf[g_tid] = buf ^ 1u;
    g_shfl_bits[buf][lane] = raw;
    warp_barrier_wait();
    const unsigned int sub = lane & (unsigned int)(width - 1);
    const unsigned int src = (sub + delta < (unsigned int)width) ? (lane + delta) : lane;
    const uint32_t out_raw = g_shfl_bits[buf][src];
    T out{};
    std::memcpy(&out, &out_raw, sizeof(T));
    return out;
}

template <typename MaskT, typename T>
inline T __shfl_xor_sync(MaskT, T val, int lane_mask, int width = 32) {
    uint32_t raw = 0u;
    std::memcpy(&raw, &val, sizeof(T));
    const unsigned int lane = g_tid & 31u;
    const unsigned int buf = g_shfl_buf[g_tid];
    g_shfl_buf[g_tid] = buf ^ 1u;
    g_shfl_bits[buf][lane] = raw;
    warp_barrier_wait();
    const unsigned int partner = lane ^ ((unsigned int)lane_mask & (unsigned int)(width - 1));
    const uint32_t out_raw = g_shfl_bits[buf][partner];
    T out{};
    std::memcpy(&out, &out_raw, sizeof(T));
    return out;
}

template <typename MaskT>
inline unsigned long long __ballot_sync(MaskT mask, int pred) {
    const unsigned int lane = g_tid & 31u;
    const unsigned int buf = g_shfl_buf[g_tid];
    g_shfl_buf[g_tid] = buf ^ 1u;
    g_shfl_bits[buf][lane] = pred ? 1u : 0u;
    warp_barrier_wait();
    unsigned long long acc = 0ull;
    for (unsigned int i = 0u; i < 32u; ++i) {
        if (g_shfl_bits[buf][i] != 0u) acc |= (1ull << i);
    }
    return acc & (unsigned long long)mask;
}
"#;

        let driver_main = r#"
static bool read_exact(FILE* fp, void* dst, size_t nbytes) {
    return fread(dst, 1, nbytes, fp) == nbytes;
}

static bool write_exact(FILE* fp, const void* src, size_t nbytes) {
    return fwrite(src, 1, nbytes, fp) == nbytes;
}

struct RunCtx {
    u32 mode;
    u32 heads;
    u32 head_dim;
    u32 k_or_tokens;
    u32 n_steps;
    u32 slot_id_prefill;
    float gate_bound;
    float rms_eps;
    size_t inner;
    std::vector<u32>* slot_ids;
    std::vector<float>* q_conv_w;
    std::vector<float>* k_conv_w;
    std::vector<float>* v_conv_w;
    std::vector<float>* dt_bias;
    std::vector<float>* ssm_a;
    std::vector<float>* norm_w;
    std::vector<float>* conv_arena;
    std::vector<float>* state_arena;
    std::vector<float>* q_proj;
    std::vector<float>* k_proj;
    std::vector<float>* v_proj;
    std::vector<float>* f_proj;
    std::vector<float>* beta_proj;
    std::vector<float>* out_gate_proj;
    std::vector<float>* gated_out;
    std::vector<float>* gated_out_noq;
    std::vector<float>* q_prep;
    std::vector<float>* k_prep;
    std::vector<float>* v_prep;
    std::vector<float>* decay_prep;
    std::vector<float>* beta_prep;
    std::vector<float>* o_scratch;
    std::vector<u8>* y_q8_1_out;
    std::vector<u8>* y_q8_1_noq;
};

static RunCtx* g_run_ctx = nullptr;

static void run_lane_fiber() {
    const u32 tid = g_tid;
    const u32 total = g_n_warps * 32u;
    RunCtx& ctx = *g_run_ctx;
    if (ctx.mode == 0u) {
        const u32 grid_x = ctx.k_or_tokens * ctx.heads;
        for (u32 s = 0u; s < ctx.n_steps; ++s) {
            const size_t row_off = (size_t)s * (size_t)ctx.k_or_tokens;
            const size_t in_off = row_off * ctx.inner;
            const size_t b_off = row_off * (size_t)ctx.heads;
            for (u32 bx = 0u; bx < grid_x; ++bx) {
                if (tid == 0u) g_blockIdx = {bx, 0u, 0u};
                __syncthreads();
                fwe_glm_kda_step_batch(
                    ctx.conv_arena->data(),
                    ctx.state_arena->data(),
                    ctx.slot_ids->data(),
                    ctx.q_proj->data() + in_off,
                    ctx.k_proj->data() + in_off,
                    ctx.v_proj->data() + in_off,
                    ctx.f_proj->data() + in_off,
                    ctx.beta_proj->data() + b_off,
                    ctx.out_gate_proj->data() + in_off,
                    ctx.q_conv_w->data(),
                    ctx.k_conv_w->data(),
                    ctx.v_conv_w->data(),
                    ctx.dt_bias->data(),
                    ctx.ssm_a->data(),
                    ctx.norm_w->data(),
                    ctx.gated_out->data() + in_off,
                    ctx.heads,
                    ctx.head_dim,
                    ctx.k_or_tokens,
                    ctx.gate_bound,
                    ctx.rms_eps
                );
                __syncthreads();
            }
        }
    } else {
        const u32 prep_grid_x = (ctx.k_or_tokens * ctx.heads + 3u) / 4u;
        for (u32 bx = 0u; bx < prep_grid_x; ++bx) {
            if (tid == 0u) g_blockIdx = {bx, 0u, 0u};
            __syncthreads();
            fwe_glm_kda_prefill_prep(
                ctx.conv_arena->data(),
                ctx.slot_id_prefill,
                ctx.q_proj->data(),
                ctx.k_proj->data(),
                ctx.v_proj->data(),
                ctx.f_proj->data(),
                ctx.beta_proj->data(),
                ctx.q_conv_w->data(),
                ctx.k_conv_w->data(),
                ctx.v_conv_w->data(),
                ctx.dt_bias->data(),
                ctx.ssm_a->data(),
                ctx.q_prep->data(),
                ctx.k_prep->data(),
                ctx.v_prep->data(),
                ctx.decay_prep->data(),
                ctx.beta_prep->data(),
                ctx.heads,
                ctx.head_dim,
                ctx.k_or_tokens,
                ctx.gate_bound
            );
            __syncthreads();
        }
        const u32 rec_grid_y = (ctx.head_dim + 15u) / 16u;
        for (u32 by = 0u; by < rec_grid_y; ++by) {
            for (u32 bx = 0u; bx < ctx.heads; ++bx) {
                if (tid == 0u) g_blockIdx = {bx, by, 0u};
                __syncthreads();
                fwe_glm_kda_prefill_recurrence(
                    ctx.conv_arena->data(),
                    ctx.state_arena->data(),
                    ctx.slot_id_prefill,
                    ctx.q_proj->data(),
                    ctx.k_proj->data(),
                    ctx.v_proj->data(),
                    ctx.q_prep->data(),
                    ctx.k_prep->data(),
                    ctx.v_prep->data(),
                    ctx.decay_prep->data(),
                    ctx.beta_prep->data(),
                    ctx.o_scratch->data(),
                    ctx.heads,
                    ctx.head_dim,
                    ctx.k_or_tokens
                );
                __syncthreads();
            }
        }
        for (u32 bx = 0u; bx < prep_grid_x; ++bx) {
            if (tid == 0u) g_blockIdx = {bx, 0u, 0u};
            __syncthreads();
            fwe_glm_kda_prefill_out_q8_1(
                ctx.o_scratch->data(),
                ctx.out_gate_proj->data(),
                ctx.norm_w->data(),
                ctx.gated_out->data(),
                ctx.y_q8_1_out->empty() ? nullptr : ctx.y_q8_1_out->data(),
                ctx.heads,
                ctx.head_dim,
                ctx.k_or_tokens,
                ctx.rms_eps,
                1u
            );
            __syncthreads();
        }
        for (u32 bx = 0u; bx < prep_grid_x; ++bx) {
            if (tid == 0u) g_blockIdx = {bx, 0u, 0u};
            __syncthreads();
            fwe_glm_kda_prefill_out_q8_1(
                ctx.o_scratch->data(),
                ctx.out_gate_proj->data(),
                ctx.norm_w->data(),
                ctx.gated_out_noq->data(),
                ctx.y_q8_1_noq->empty() ? nullptr : ctx.y_q8_1_noq->data(),
                ctx.heads,
                ctx.head_dim,
                ctx.k_or_tokens,
                ctx.rms_eps,
                0u
            );
            __syncthreads();
        }
    }
    if (tid + 1u < total) {
        g_tid = tid + 1u;
        setcontext(&g_tid_ctx[tid + 1u]);
    } else {
        setcontext(&g_main_ctx);
    }
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    FILE* fin = fopen(argv[1], "rb");
    if (!fin) return 3;

    u32 hdr[9];
    if (!read_exact(fin, hdr, sizeof(hdr))) { fclose(fin); return 4; }
    const u32 mode = hdr[0];
    const u32 heads = hdr[1];
    const u32 head_dim = hdr[2];
    const u32 num_slots = hdr[3];
    const u32 k_or_tokens = hdr[4];
    const u32 n_steps = hdr[5];
    const u32 slot_id_prefill = hdr[6];
    const float gate_bound = fwe_uint_as_float(hdr[7]);
    const float rms_eps = fwe_uint_as_float(hdr[8]);
    if (mode > 1u) { fclose(fin); return 9; }

    const size_t inner = (size_t)heads * (size_t)head_dim;
    const size_t conv_slot = 3u * inner * 3u;
    const size_t state_slot = (size_t)heads * (size_t)head_dim * (size_t)head_dim;
    const size_t total_rows = (mode == 0u) ? ((size_t)n_steps * (size_t)k_or_tokens) : (size_t)k_or_tokens;

    std::vector<u32> slot_ids;
    if (mode == 0u) {
        slot_ids.resize(k_or_tokens);
        if (!read_exact(fin, slot_ids.data(), slot_ids.size() * sizeof(u32))) { fclose(fin); return 5; }
    }

    std::vector<float> q_conv_w(inner * 4u);
    std::vector<float> k_conv_w(inner * 4u);
    std::vector<float> v_conv_w(inner * 4u);
    std::vector<float> dt_bias(inner);
    std::vector<float> ssm_a(heads);
    std::vector<float> norm_w(head_dim);
    std::vector<float> conv_arena((size_t)num_slots * conv_slot);
    std::vector<float> state_arena((size_t)num_slots * state_slot);
    std::vector<float> q_proj(total_rows * inner);
    std::vector<float> k_proj(total_rows * inner);
    std::vector<float> v_proj(total_rows * inner);
    std::vector<float> f_proj(total_rows * inner);
    std::vector<float> beta_proj(total_rows * (size_t)heads);
    std::vector<float> out_gate_proj(total_rows * inner);
    std::vector<float> gated_out(total_rows * inner, 0.0f);
    std::vector<float> gated_out_noq(mode == 1u ? total_rows * inner : 0u, 0.0f);
    std::vector<float> q_prep(mode == 1u ? total_rows * inner : 0u, 0.0f);
    std::vector<float> k_prep(mode == 1u ? total_rows * inner : 0u, 0.0f);
    std::vector<float> v_prep(mode == 1u ? total_rows * inner : 0u, 0.0f);
    std::vector<float> decay_prep(mode == 1u ? total_rows * inner : 0u, 0.0f);
    std::vector<float> beta_prep(mode == 1u ? total_rows * (size_t)heads : 0u, 0.0f);
    std::vector<float> o_scratch(mode == 1u ? total_rows * inner : 0u, 0.0f);
    const size_t y_q8_bytes = (mode == 1u && (head_dim & 31u) == 0u)
        ? (total_rows * (inner / 32u) * 36u)
        : 0u;
    std::vector<u8> y_q8_1_out(y_q8_bytes, 0x5au);
    std::vector<u8> y_q8_1_noq(y_q8_bytes, 0x5au);

    if (!read_exact(fin, q_conv_w.data(), q_conv_w.size() * sizeof(float)) ||
        !read_exact(fin, k_conv_w.data(), k_conv_w.size() * sizeof(float)) ||
        !read_exact(fin, v_conv_w.data(), v_conv_w.size() * sizeof(float)) ||
        !read_exact(fin, dt_bias.data(), dt_bias.size() * sizeof(float)) ||
        !read_exact(fin, ssm_a.data(), ssm_a.size() * sizeof(float)) ||
        !read_exact(fin, norm_w.data(), norm_w.size() * sizeof(float)) ||
        !read_exact(fin, conv_arena.data(), conv_arena.size() * sizeof(float)) ||
        !read_exact(fin, state_arena.data(), state_arena.size() * sizeof(float)) ||
        !read_exact(fin, q_proj.data(), q_proj.size() * sizeof(float)) ||
        !read_exact(fin, k_proj.data(), k_proj.size() * sizeof(float)) ||
        !read_exact(fin, v_proj.data(), v_proj.size() * sizeof(float)) ||
        !read_exact(fin, f_proj.data(), f_proj.size() * sizeof(float)) ||
        !read_exact(fin, beta_proj.data(), beta_proj.size() * sizeof(float)) ||
        !read_exact(fin, out_gate_proj.data(), out_gate_proj.size() * sizeof(float))) {
        fclose(fin);
        return 6;
    }
    fclose(fin);

    RunCtx ctx{
        mode, heads, head_dim, k_or_tokens, n_steps, slot_id_prefill, gate_bound, rms_eps, inner,
        &slot_ids, &q_conv_w, &k_conv_w, &v_conv_w, &dt_bias, &ssm_a, &norm_w,
        &conv_arena, &state_arena, &q_proj, &k_proj, &v_proj, &f_proj, &beta_proj,
        &out_gate_proj, &gated_out, &gated_out_noq, &q_prep, &k_prep, &v_prep, &decay_prep,
        &beta_prep, &o_scratch, &y_q8_1_out, &y_q8_1_noq
    };
    g_run_ctx = &ctx;

    // mode 0: step_batch (8 warps/CTA); mode 1: 3-stage single-slot prefill
    // (prep -> recurrence -> out_q8_1, 4 warps/CTA).
    g_n_warps = (mode == 0u) ? 8u : 4u;
    g_blockDim = {32u, g_n_warps, 1u};
    const u32 total_threads = g_n_warps * 32u;

    constexpr size_t STACK_BYTES = 32u * 1024u;
    std::vector<char> stacks((size_t)total_threads * STACK_BYTES);
    for (u32 tid = 0u; tid < total_threads; ++tid) {
        g_shfl_buf[tid] = 0u;
        g_threadIdx[tid] = {tid & 31u, tid >> 5u, 0u};
        getcontext(&g_tid_ctx[tid]);
        g_tid_ctx[tid].uc_stack.ss_sp = stacks.data() + (size_t)tid * STACK_BYTES;
        g_tid_ctx[tid].uc_stack.ss_size = STACK_BYTES;
        g_tid_ctx[tid].uc_link = nullptr;
        makecontext(&g_tid_ctx[tid], run_lane_fiber, 0);
    }
    g_tid = 0u;
    swapcontext(&g_main_ctx, &g_tid_ctx[0]);

    FILE* fout = fopen(argv[2], "wb");
    if (!fout) return 7;
    if (!write_exact(fout, gated_out.data(), gated_out.size() * sizeof(float)) ||
        (mode == 1u && !write_exact(fout, gated_out_noq.data(), gated_out_noq.size() * sizeof(float))) ||
        !write_exact(fout, conv_arena.data(), conv_arena.size() * sizeof(float)) ||
        !write_exact(fout, state_arena.data(), state_arena.size() * sizeof(float)) ||
        (mode == 1u && y_q8_bytes > 0u && !write_exact(fout, y_q8_1_out.data(), y_q8_bytes)) ||
        (mode == 1u && y_q8_bytes > 0u && !write_exact(fout, y_q8_1_noq.data(), y_q8_bytes))) {
        fclose(fout);
        return 8;
    }
    fclose(fout);
    return 0;
}
"#;

        let push_u32s = |buf: &mut Vec<u8>, vals: &[u32]| {
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        };
        let push_f32s = |buf: &mut Vec<u8>, vals: &[f32]| {
            for &v in vals {
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        };
        let det_vec = |rng: &mut SplitMix64, len: usize, scale: f32| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    let bits = (rng.next_u64() >> 40) as u32;
                    let unit = (bits as f32) * (1.0_f32 / 16_777_216.0_f32) - 0.5_f32;
                    unit * scale
                })
                .collect()
        };
        let parse_f32_bits = |bytes: &[u8]| -> Result<Vec<u32>, String> {
            if !bytes.len().is_multiple_of(4) {
                return Err(format!("unaligned output byte length {}", bytes.len()));
            }
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect())
        };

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
                "fwe_glm_kda_{label}_{}_{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            );
            let dir = std::env::temp_dir();
            let files = TempFiles {
                cpp: dir.join(format!("{tag}.cpp")),
                inp: dir.join(format!("{tag}.in")),
                out: dir.join(format!("{tag}.out")),
                bin: dir.join(&tag),
            };
            let asm_open = if label == "cuda" {
                "#define asm(...) (res = 0.0f)\n"
            } else {
                ""
            };
            let asm_close = if label == "cuda" {
                "\n#undef asm\n"
            } else {
                ""
            };
            let full_source = format!(
                "{warp_stub}\n{vendor_extra}\n{asm_open}#line 1 \"{prelude_name}\"\n{prelude_src}{asm_close}\n#line 1 \"glm_kda.cu\"\n{}\n{driver_main}",
                GLM_KDA_UNIT.source()
            );
            std::fs::write(&files.cpp, full_source)
                .map_err(|e| format!("failed writing {label} glm_kda emulator C++: {e}"))?;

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
                .map_err(|e| format!("failed spawning `c++` for {label} glm_kda: {e}"))?;
            if !compile.status.success() {
                return Err(format!(
                    "`c++` failed compiling {label} glm_kda ({}):\n{}",
                    compile.status,
                    String::from_utf8_lossy(&compile.stderr)
                ));
            }

            let run_emu_raw = |payload: &[u8]| -> Result<Vec<u8>, String> {
                std::fs::write(&files.inp, payload)
                    .map_err(|e| format!("failed writing {label} glm_kda payload: {e}"))?;
                let run = Command::new(&files.bin)
                    .arg(&files.inp)
                    .arg(&files.out)
                    .output()
                    .map_err(|e| format!("failed executing {label} glm_kda emulator: {e}"))?;
                if !run.status.success() {
                    return Err(format!(
                        "{label} glm_kda emulator exited with {}: {}",
                        run.status,
                        String::from_utf8_lossy(&run.stderr)
                    ));
                }
                std::fs::read(&files.out)
                    .map_err(|e| format!("failed reading {label} glm_kda output: {e}"))
            };
            let run_emu = |payload: &[u8]| -> Result<Vec<u32>, String> {
                let raw = run_emu_raw(payload)?;
                parse_f32_bits(&raw)
            };

            // Exercise every chunk dispatch tier: `<= 32` (`8`, `16`), `<= 64` (`48`),
            // `<= 128` (`128`, tiny-fixture & production width), and `<= 256` (`256`).
            for &(heads, head_dim, n_steps, t_prefill) in &[
                (2usize, 8usize, 4usize, 5usize),
                (2, 16, 4, 5),
                (1, 48, 2, 2),
                (2, 128, 4, 5),
                (1, 256, 2, 2),
            ] {
                let gate_bound = -5.0_f32;
                let rms_eps = 1e-5_f32;
                let spec = IeeeKdaSpec::new(
                    heads,
                    head_dim,
                    GateForm::LowerBoundSigmoid { bound: gate_bound },
                    rms_eps,
                )
                .map_err(|e| e.to_string())?;
                let inner = spec.inner();
                let mut rng = SplitMix64::new(0x2026_1230_u64 ^ ((head_dim as u64) << 16));

                let q_conv_w = det_vec(&mut rng, inner * KDA_CONV_KERNEL, 1.2);
                let k_conv_w = det_vec(&mut rng, inner * KDA_CONV_KERNEL, 1.2);
                let v_conv_w = det_vec(&mut rng, inner * KDA_CONV_KERNEL, 1.2);
                let dt_bias = det_vec(&mut rng, inner, 0.8);
                let ssm_a: Vec<f32> = (0..heads)
                    .map(|_| -0.25_f32 - ((rng.next_u64() & 0xff) as f32) * 0.004_f32)
                    .collect();
                let norm_w: Vec<f32> = (0..head_dim)
                    .map(|_| 0.75_f32 + ((rng.next_u64() & 0xff) as f32) * 0.002_f32)
                    .collect();
                let params = IeeeKdaLayerParams {
                    q_conv_w: &q_conv_w,
                    k_conv_w: &k_conv_w,
                    v_conv_w: &v_conv_w,
                    dt_bias: &dt_bias,
                    ssm_a: &ssm_a,
                    norm_w: &norm_w,
                };

                // --- Test A: `n_steps` decode steps, 4-sequence `ColumnPlan` (`slot_ids = [2, 0, 3, 1]`)
                //     vs Rust `IeeeKdaArena` AND solo `k = 1` GPU execution ---
                let num_slots = 4usize;
                let k_cols = 4usize;
                let slot_ids = [2u32, 0, 3, 1];
                let total_rows = n_steps * k_cols;

                let q_proj = det_vec(&mut rng, total_rows * inner, 2.0);
                let k_proj = det_vec(&mut rng, total_rows * inner, 2.0);
                let v_proj = det_vec(&mut rng, total_rows * inner, 2.0);
                let f_proj = det_vec(&mut rng, total_rows * inner, 3.0);
                let beta_proj = det_vec(&mut rng, total_rows * heads, 2.0);
                let out_gate_proj = det_vec(&mut rng, total_rows * inner, 2.5);

                let mut ref_arena =
                    IeeeKdaArena::new_boxed(spec, num_slots).map_err(|e| e.to_string())?;
                let mut ref_out = vec![0.0_f32; total_rows * inner];
                for s in 0..n_steps {
                    let row_off = s * k_cols;
                    let i0 = row_off * inner;
                    let i1 = (row_off + k_cols) * inner;
                    let b0 = row_off * heads;
                    let b1 = (row_off + k_cols) * heads;
                    let step_in = IeeeKdaProjectedInputs {
                        q_proj: &q_proj[i0..i1],
                        k_proj: &k_proj[i0..i1],
                        v_proj: &v_proj[i0..i1],
                        f_proj: &f_proj[i0..i1],
                        beta_proj: &beta_proj[b0..b1],
                        out_gate_proj: &out_gate_proj[i0..i1],
                    };
                    ref_arena
                        .step_projected_batch(&slot_ids, &params, &step_in, &mut ref_out[i0..i1])
                        .map_err(|e| e.to_string())?;
                }

                let conv_total = num_slots * spec.conv_slot_len();
                let state_total = num_slots * spec.state_slot_len();
                let mut batch_payload = Vec::new();
                push_u32s(
                    &mut batch_payload,
                    &[
                        0u32,
                        heads as u32,
                        head_dim as u32,
                        num_slots as u32,
                        k_cols as u32,
                        n_steps as u32,
                        0u32,
                        gate_bound.to_bits(),
                        rms_eps.to_bits(),
                    ],
                );
                push_u32s(&mut batch_payload, &slot_ids);
                push_f32s(&mut batch_payload, &q_conv_w);
                push_f32s(&mut batch_payload, &k_conv_w);
                push_f32s(&mut batch_payload, &v_conv_w);
                push_f32s(&mut batch_payload, &dt_bias);
                push_f32s(&mut batch_payload, &ssm_a);
                push_f32s(&mut batch_payload, &norm_w);
                push_f32s(&mut batch_payload, &vec![0.0_f32; conv_total]);
                push_f32s(&mut batch_payload, &vec![0.0_f32; state_total]);
                push_f32s(&mut batch_payload, &q_proj);
                push_f32s(&mut batch_payload, &k_proj);
                push_f32s(&mut batch_payload, &v_proj);
                push_f32s(&mut batch_payload, &f_proj);
                push_f32s(&mut batch_payload, &beta_proj);
                push_f32s(&mut batch_payload, &out_gate_proj);

                let got = run_emu(&batch_payload)?;
                let out_len = total_rows * inner;
                assert_eq!(got.len(), out_len + conv_total + state_total);
                let got_out = &got[..out_len];
                let got_conv = &got[out_len..out_len + conv_total];
                let got_state = &got[out_len + conv_total..];

                let want_out: Vec<u32> = ref_out.iter().map(|v| v.to_bits()).collect();
                let want_conv: Vec<u32> =
                    ref_arena.conv_arena().iter().map(|v| v.to_bits()).collect();
                let want_state: Vec<u32> = ref_arena
                    .state_arena()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(
                    got_out,
                    want_out.as_slice(),
                    "{label} step_batch output bit mismatch for head_dim={head_dim}"
                );
                assert_eq!(
                    got_conv,
                    want_conv.as_slice(),
                    "{label} step_batch conv_arena bit mismatch for head_dim={head_dim}"
                );
                assert_eq!(
                    got_state,
                    want_state.as_slice(),
                    "{label} step_batch state_arena bit mismatch for head_dim={head_dim}"
                );

                // Solo `k = 1` on column 0 (slot 2) over the exact same 4 steps must match
                // column 0 / slot 2 of the 4-column batch to 0 differing bits.
                let mut solo_q = Vec::with_capacity(n_steps * inner);
                let mut solo_k = Vec::with_capacity(n_steps * inner);
                let mut solo_v = Vec::with_capacity(n_steps * inner);
                let mut solo_f = Vec::with_capacity(n_steps * inner);
                let mut solo_b = Vec::with_capacity(n_steps * heads);
                let mut solo_g = Vec::with_capacity(n_steps * inner);
                let mut batch_col0_out = Vec::with_capacity(n_steps * inner);
                for s in 0..n_steps {
                    let row = s * k_cols;
                    let i0 = row * inner;
                    let b0 = row * heads;
                    solo_q.extend_from_slice(&q_proj[i0..i0 + inner]);
                    solo_k.extend_from_slice(&k_proj[i0..i0 + inner]);
                    solo_v.extend_from_slice(&v_proj[i0..i0 + inner]);
                    solo_f.extend_from_slice(&f_proj[i0..i0 + inner]);
                    solo_b.extend_from_slice(&beta_proj[b0..b0 + heads]);
                    solo_g.extend_from_slice(&out_gate_proj[i0..i0 + inner]);
                    batch_col0_out.extend_from_slice(&got_out[i0..i0 + inner]);
                }
                let mut solo_payload = Vec::new();
                push_u32s(
                    &mut solo_payload,
                    &[
                        0u32,
                        heads as u32,
                        head_dim as u32,
                        1u32,
                        1u32,
                        n_steps as u32,
                        0u32,
                        gate_bound.to_bits(),
                        rms_eps.to_bits(),
                    ],
                );
                push_u32s(&mut solo_payload, &[0u32]);
                push_f32s(&mut solo_payload, &q_conv_w);
                push_f32s(&mut solo_payload, &k_conv_w);
                push_f32s(&mut solo_payload, &v_conv_w);
                push_f32s(&mut solo_payload, &dt_bias);
                push_f32s(&mut solo_payload, &ssm_a);
                push_f32s(&mut solo_payload, &norm_w);
                push_f32s(&mut solo_payload, &vec![0.0_f32; spec.conv_slot_len()]);
                push_f32s(&mut solo_payload, &vec![0.0_f32; spec.state_slot_len()]);
                push_f32s(&mut solo_payload, &solo_q);
                push_f32s(&mut solo_payload, &solo_k);
                push_f32s(&mut solo_payload, &solo_v);
                push_f32s(&mut solo_payload, &solo_f);
                push_f32s(&mut solo_payload, &solo_b);
                push_f32s(&mut solo_payload, &solo_g);

                let solo_got = run_emu(&solo_payload)?;
                let solo_out_len = n_steps * inner;
                assert_eq!(
                    &solo_got[..solo_out_len],
                    batch_col0_out.as_slice(),
                    "{label} solo k=1 vs batch k=4 output drifted for head_dim={head_dim}"
                );
                let slot2 = slot_ids[0] as usize;
                let c_stride = spec.conv_slot_len();
                let s_stride = spec.state_slot_len();
                assert_eq!(
                    &solo_got[solo_out_len..solo_out_len + c_stride],
                    &got_conv[slot2 * c_stride..(slot2 + 1) * c_stride],
                    "{label} solo k=1 vs batch k=4 conv_arena drifted for head_dim={head_dim}"
                );
                assert_eq!(
                    &solo_got[solo_out_len + c_stride..],
                    &got_state[slot2 * s_stride..(slot2 + 1) * s_stride],
                    "{label} solo k=1 vs batch k=4 state_arena drifted for head_dim={head_dim}"
                );

                // --- Test B: 3-stage multi-token prefill (`t_prefill`) on slot 1 of a zeroed 2-slot
                //     arena vs Rust `prefill_projected_slot` AND sequential GPU decode steps ---
                let prefill_slots = 2usize;
                let target_slot = 1u32;
                let pq = det_vec(&mut rng, t_prefill * inner, 2.0);
                let pk = det_vec(&mut rng, t_prefill * inner, 2.0);
                let pv = det_vec(&mut rng, t_prefill * inner, 2.0);
                let pf = det_vec(&mut rng, t_prefill * inner, 3.0);
                let pb = det_vec(&mut rng, t_prefill * heads, 2.0);
                let pg = det_vec(&mut rng, t_prefill * inner, 2.5);
                let prefill_in = IeeeKdaProjectedInputs {
                    q_proj: &pq,
                    k_proj: &pk,
                    v_proj: &pv,
                    f_proj: &pf,
                    beta_proj: &pb,
                    out_gate_proj: &pg,
                };

                let mut ref_prefill_arena =
                    IeeeKdaArena::new_boxed(spec, prefill_slots).map_err(|e| e.to_string())?;
                let mut ref_prefill_out = vec![0.0_f32; t_prefill * inner];
                ref_prefill_arena
                    .prefill_projected_slot(
                        target_slot,
                        &params,
                        &prefill_in,
                        t_prefill,
                        &mut ref_prefill_out,
                    )
                    .map_err(|e| e.to_string())?;

                let p_conv_total = prefill_slots * c_stride;
                let p_state_total = prefill_slots * s_stride;
                let mut prefill_payload = Vec::new();
                push_u32s(
                    &mut prefill_payload,
                    &[
                        1u32,
                        heads as u32,
                        head_dim as u32,
                        prefill_slots as u32,
                        t_prefill as u32,
                        1u32,
                        target_slot,
                        gate_bound.to_bits(),
                        rms_eps.to_bits(),
                    ],
                );
                push_f32s(&mut prefill_payload, &q_conv_w);
                push_f32s(&mut prefill_payload, &k_conv_w);
                push_f32s(&mut prefill_payload, &v_conv_w);
                push_f32s(&mut prefill_payload, &dt_bias);
                push_f32s(&mut prefill_payload, &ssm_a);
                push_f32s(&mut prefill_payload, &norm_w);
                push_f32s(&mut prefill_payload, &vec![0.0_f32; p_conv_total]);
                push_f32s(&mut prefill_payload, &vec![0.0_f32; p_state_total]);
                push_f32s(&mut prefill_payload, &pq);
                push_f32s(&mut prefill_payload, &pk);
                push_f32s(&mut prefill_payload, &pv);
                push_f32s(&mut prefill_payload, &pf);
                push_f32s(&mut prefill_payload, &pb);
                push_f32s(&mut prefill_payload, &pg);

                let raw_prefill = run_emu_raw(&prefill_payload)?;
                let p_out_len = t_prefill * inner;
                let p_y_bytes = if head_dim.is_multiple_of(32) {
                    2 * t_prefill * q8_1_row_bytes(inner).map_err(|e| e.to_string())?
                } else {
                    0
                };
                assert_eq!(
                    raw_prefill.len(),
                    4 * (2 * p_out_len + p_conv_total + p_state_total) + p_y_bytes
                );
                let got_all = parse_f32_bits(&raw_prefill[..raw_prefill.len() - p_y_bytes])?;
                assert_eq!(
                    &got_all[..p_out_len],
                    &got_all[p_out_len..2 * p_out_len],
                    "{label} 3-stage prefill gated_out depends on write_q8_1 for head_dim={head_dim}"
                );
                // `[gated_out | conv_arena | state_arena]`, the layout `step_batch` writes.
                let got_prefill: Vec<u32> = got_all[..p_out_len]
                    .iter()
                    .chain(&got_all[2 * p_out_len..])
                    .copied()
                    .collect();

                // Also run the same 5 tokens as 5 single-token decode steps via `step_batch`.
                let mut seq_decode_payload = Vec::new();
                push_u32s(
                    &mut seq_decode_payload,
                    &[
                        0u32,
                        heads as u32,
                        head_dim as u32,
                        prefill_slots as u32,
                        1u32,
                        t_prefill as u32,
                        0u32,
                        gate_bound.to_bits(),
                        rms_eps.to_bits(),
                    ],
                );
                push_u32s(&mut seq_decode_payload, &[target_slot]);
                push_f32s(&mut seq_decode_payload, &q_conv_w);
                push_f32s(&mut seq_decode_payload, &k_conv_w);
                push_f32s(&mut seq_decode_payload, &v_conv_w);
                push_f32s(&mut seq_decode_payload, &dt_bias);
                push_f32s(&mut seq_decode_payload, &ssm_a);
                push_f32s(&mut seq_decode_payload, &norm_w);
                push_f32s(&mut seq_decode_payload, &vec![0.0_f32; p_conv_total]);
                push_f32s(&mut seq_decode_payload, &vec![0.0_f32; p_state_total]);
                push_f32s(&mut seq_decode_payload, &pq);
                push_f32s(&mut seq_decode_payload, &pk);
                push_f32s(&mut seq_decode_payload, &pv);
                push_f32s(&mut seq_decode_payload, &pf);
                push_f32s(&mut seq_decode_payload, &pb);
                push_f32s(&mut seq_decode_payload, &pg);

                let got_seq_decode = run_emu(&seq_decode_payload)?;
                assert_eq!(
                    got_prefill, got_seq_decode,
                    "{label} 3-stage prefill (T=5) vs 5x step_batch (k=1) bit mismatch for head_dim={head_dim}"
                );

                let want_p_out: Vec<u32> = ref_prefill_out.iter().map(|v| v.to_bits()).collect();
                let want_p_conv: Vec<u32> = ref_prefill_arena
                    .conv_arena()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                let want_p_state: Vec<u32> = ref_prefill_arena
                    .state_arena()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(
                    &got_prefill[..p_out_len],
                    want_p_out.as_slice(),
                    "{label} 3-stage prefill output vs Rust mismatch for head_dim={head_dim}"
                );
                assert_eq!(
                    &got_prefill[p_out_len..p_out_len + p_conv_total],
                    want_p_conv.as_slice(),
                    "{label} 3-stage prefill conv_arena vs Rust mismatch for head_dim={head_dim}"
                );
                assert_eq!(
                    &got_prefill[p_out_len + p_conv_total..],
                    want_p_state.as_slice(),
                    "{label} 3-stage prefill state_arena vs Rust mismatch for head_dim={head_dim}"
                );

                // --- Test C: 3-stage parallel KDA prefill pipeline (`prep` -> `recurrence` ->
                //     `out_q8_1`) for `n_tokens = 1, 2, 5` with non-zero initial `conv_arena` &
                //     `state_arena` and both `write_q8_1 = 1` and `write_q8_1 = 0`. ---
                if head_dim == 128 || head_dim == 16 || head_dim == 256 {
                    let token_counts: &[usize] = if head_dim == 256 { &[1, 2] } else { &[1, 2, 5] };
                    for &nt in token_counts {
                        let init_conv = det_vec(&mut rng, p_conv_total, 1.1);
                        let init_state = det_vec(&mut rng, p_state_total, 0.7);
                        let sq = det_vec(&mut rng, nt * inner, 2.0);
                        let sk = det_vec(&mut rng, nt * inner, 2.0);
                        let sv = det_vec(&mut rng, nt * inner, 2.0);
                        let sf = det_vec(&mut rng, nt * inner, 3.0);
                        let sb = det_vec(&mut rng, nt * heads, 2.0);
                        let sg = det_vec(&mut rng, nt * inner, 2.5);
                        let s_in = IeeeKdaProjectedInputs {
                            q_proj: &sq,
                            k_proj: &sk,
                            v_proj: &sv,
                            f_proj: &sf,
                            beta_proj: &sb,
                            out_gate_proj: &sg,
                        };
                        let mut ref_s_arena = IeeeKdaArena::new_boxed(spec, prefill_slots)
                            .map_err(|e| e.to_string())?;
                        for s in 0..prefill_slots {
                            ref_s_arena
                                .restore_slot_snapshot(
                                    s,
                                    &init_conv[s * c_stride..(s + 1) * c_stride],
                                    &init_state[s * s_stride..(s + 1) * s_stride],
                                )
                                .map_err(|e| e.to_string())?;
                        }
                        let mut ref_s_out = vec![0.0_f32; nt * inner];
                        ref_s_arena
                            .prefill_projected_slot(target_slot, &params, &s_in, nt, &mut ref_s_out)
                            .map_err(|e| e.to_string())?;

                        let mut stage_payload = Vec::new();
                        push_u32s(
                            &mut stage_payload,
                            &[
                                1u32,
                                heads as u32,
                                head_dim as u32,
                                prefill_slots as u32,
                                nt as u32,
                                1u32,
                                target_slot,
                                gate_bound.to_bits(),
                                rms_eps.to_bits(),
                            ],
                        );
                        push_f32s(&mut stage_payload, &q_conv_w);
                        push_f32s(&mut stage_payload, &k_conv_w);
                        push_f32s(&mut stage_payload, &v_conv_w);
                        push_f32s(&mut stage_payload, &dt_bias);
                        push_f32s(&mut stage_payload, &ssm_a);
                        push_f32s(&mut stage_payload, &norm_w);
                        push_f32s(&mut stage_payload, &init_conv);
                        push_f32s(&mut stage_payload, &init_state);
                        push_f32s(&mut stage_payload, &sq);
                        push_f32s(&mut stage_payload, &sk);
                        push_f32s(&mut stage_payload, &sv);
                        push_f32s(&mut stage_payload, &sf);
                        push_f32s(&mut stage_payload, &sb);
                        push_f32s(&mut stage_payload, &sg);

                        let raw = run_emu_raw(&stage_payload)?;
                        let f32_out_bytes = nt * inner * 4;
                        let conv_bytes = p_conv_total * 4;
                        let state_bytes = p_state_total * 4;
                        let y_q8_bytes = if head_dim.is_multiple_of(32) {
                            nt * q8_1_row_bytes(inner).map_err(|e| e.to_string())?
                        } else {
                            0
                        };
                        assert_eq!(
                            raw.len(),
                            2 * f32_out_bytes + conv_bytes + state_bytes + 2 * y_q8_bytes
                        );
                        let mut off = 0usize;
                        let got_g1 = parse_f32_bits(&raw[off..off + f32_out_bytes])?;
                        off += f32_out_bytes;
                        let got_g0 = parse_f32_bits(&raw[off..off + f32_out_bytes])?;
                        off += f32_out_bytes;
                        let got_sc = parse_f32_bits(&raw[off..off + conv_bytes])?;
                        off += conv_bytes;
                        let got_ss = parse_f32_bits(&raw[off..off + state_bytes])?;
                        off += state_bytes;
                        let got_y1 = &raw[off..off + y_q8_bytes];
                        off += y_q8_bytes;
                        let got_y0 = &raw[off..off + y_q8_bytes];

                        let want_s_out: Vec<u32> = ref_s_out.iter().map(|v| v.to_bits()).collect();
                        let want_s_conv: Vec<u32> = ref_s_arena
                            .conv_arena()
                            .iter()
                            .map(|v| v.to_bits())
                            .collect();
                        let want_s_state: Vec<u32> = ref_s_arena
                            .state_arena()
                            .iter()
                            .map(|v| v.to_bits())
                            .collect();
                        assert_eq!(
                            got_g1, want_s_out,
                            "{label} 3-stage KDA prefill gated_out (write_q8_1=1) mismatch head_dim={head_dim} nt={nt}"
                        );
                        assert_eq!(
                            got_g0, want_s_out,
                            "{label} 3-stage KDA prefill gated_out (write_q8_1=0) mismatch head_dim={head_dim} nt={nt}"
                        );
                        assert_eq!(
                            got_sc, want_s_conv,
                            "{label} 3-stage KDA prefill conv_arena mismatch head_dim={head_dim} nt={nt}"
                        );
                        assert_eq!(
                            got_ss, want_s_state,
                            "{label} 3-stage KDA prefill state_arena mismatch head_dim={head_dim} nt={nt}"
                        );
                        if y_q8_bytes > 0 {
                            let row_b = q8_1_row_bytes(inner).map_err(|e| e.to_string())?;
                            let mut want_y = vec![0u8; nt * row_b];
                            for t in 0..nt {
                                quantize_q8_1_row(
                                    &ref_s_out[t * inner..(t + 1) * inner],
                                    &mut want_y[t * row_b..(t + 1) * row_b],
                                )
                                .map_err(|e| e.to_string())?;
                            }
                            assert_eq!(
                                got_y1,
                                want_y.as_slice(),
                                "{label} 3-stage KDA prefill y_q8_1_out (write_q8_1=1) mismatch head_dim={head_dim} nt={nt}"
                            );
                            assert!(
                                got_y0.iter().all(|&b| b == 0x5a),
                                "{label} 3-stage KDA prefill write_q8_1=0 clobbered y_q8_1_out head_dim={head_dim} nt={nt}"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn glm_mla_indexer_warp32_bit_exact_cuda_and_hip() -> Result<(), String> {
        use fwe_core::glm5_indexer::IndexerSpec;
        use fwe_core::glm5_mla::MlaSpec;
        use fwe_core::ieee_mla_indexer::{
            DsaColumnSlot, KPOOL_SIZE, ieee_indexer_cache_push_and_fold, ieee_indexer_k_norm,
            ieee_indexer_score_pools, ieee_indexer_topk_select, ieee_indexer_weight_scale,
            ieee_mla_attend, ieee_mla_kq_scale, ieee_mla_latent_append_f16, ieee_mla_rms_norm_mul,
            visible_kpools,
        };
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        struct TempFiles {
            cpp: std::path::PathBuf,
            inp: std::path::PathBuf,
            out: std::path::PathBuf,
            bin: std::path::PathBuf,
        }
        impl Drop for TempFiles {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.cpp);
                let _ = std::fs::remove_file(&self.inp);
                let _ = std::fs::remove_file(&self.out);
                let _ = std::fs::remove_file(&self.bin);
            }
        }

        fn push_u32(buf: &mut Vec<u8>, v: u32) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        fn push_f32_slice(buf: &mut Vec<u8>, xs: &[f32]) {
            for &x in xs {
                buf.extend_from_slice(&x.to_bits().to_le_bytes());
            }
        }
        fn push_u32_slice(buf: &mut Vec<u8>, xs: &[u32]) {
            for &x in xs {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        fn read_u32(bytes: &[u8], cursor: &mut usize) -> Result<u32, String> {
            let end = cursor
                .checked_add(4)
                .ok_or("binary output cursor overflow")?;
            let slice = bytes
                .get(*cursor..end)
                .ok_or("unexpected EOF reading u32 from emulator output")?;
            *cursor = end;
            let arr: [u8; 4] = slice
                .try_into()
                .map_err(|_| "u32 slice length mismatch".to_string())?;
            Ok(u32::from_le_bytes(arr))
        }
        fn read_u16_vec(bytes: &[u8], cursor: &mut usize, n: usize) -> Result<Vec<u16>, String> {
            let byte_len = n.checked_mul(2).ok_or("u16 vec byte length overflow")?;
            let end = cursor
                .checked_add(byte_len)
                .ok_or("binary output cursor overflow")?;
            let slice = bytes
                .get(*cursor..end)
                .ok_or("unexpected EOF reading u16 vec from emulator output")?;
            *cursor = end;
            let mut out = Vec::with_capacity(n);
            for chunk in slice.as_chunks::<2>().0 {
                out.push(u16::from_le_bytes(*chunk));
            }
            Ok(out)
        }
        fn read_u32_vec(bytes: &[u8], cursor: &mut usize, n: usize) -> Result<Vec<u32>, String> {
            let byte_len = n.checked_mul(4).ok_or("u32 vec byte length overflow")?;
            let end = cursor
                .checked_add(byte_len)
                .ok_or("binary output cursor overflow")?;
            let slice = bytes
                .get(*cursor..end)
                .ok_or("unexpected EOF reading u32 vec from emulator output")?;
            *cursor = end;
            let mut out = Vec::with_capacity(n);
            for chunk in slice.as_chunks::<4>().0 {
                out.push(u32::from_le_bytes(*chunk));
            }
            Ok(out)
        }
        fn det_f32(rng: &mut SplitMix64, scale: f32) -> f32 {
            let u = (rng.next_u64() >> 40) as f32 * (1.0 / 16_777_216.0);
            (2.0 * u - 1.0) * scale
        }

        let mut rng = SplitMix64::new(0x2026_1230_5a17_9c31);

        // --- Norm test inputs (k = 4, dim = 64 & 512 for RMSNorm; dim = 32 & 128 for k_norm) ---
        let norm_k = 4usize;
        let rms512_in: Vec<f32> = (0..norm_k * 512).map(|_| det_f32(&mut rng, 1.5)).collect();
        let rms512_w: Vec<f32> = (0..512).map(|_| 0.8 + det_f32(&mut rng, 0.25)).collect();
        let mut want_rms512 = vec![0.0_f32; norm_k * 512];
        ieee_mla_rms_norm_mul(&rms512_in, &rms512_w, 512, norm_k, 1e-5, &mut want_rms512)
            .map_err(|e| e.to_string())?;

        let ln128_in: Vec<f32> = (0..norm_k * 128).map(|_| det_f32(&mut rng, 1.5)).collect();
        let ln128_w: Vec<f32> = (0..128).map(|_| 0.8 + det_f32(&mut rng, 0.25)).collect();
        let ln128_b: Vec<f32> = (0..128).map(|_| det_f32(&mut rng, 0.1)).collect();
        let mut want_ln128 = vec![0.0_f32; norm_k * 128];
        ieee_indexer_k_norm(
            &ln128_in,
            &ln128_w,
            &ln128_b,
            128,
            norm_k,
            1e-6,
            &mut want_ln128,
        )
        .map_err(|e| e.to_string())?;

        // --- Suite A: production top_k = 2048 (pool_budget = 512, pool = 4) across ALL required
        // boundary token counts {1, 3, 4, 5, 2047, 2048, 2049, 8192, 8193, 8194, 8195} + 4-slot
        // mixed-context ColumnPlan [1, 4, 2049, 8195]. ---
        let a_n_slots = 4usize;
        let a_slot_lens: [usize; 4] = [1, 4, 2049, 8195];
        let a_slot_max_tokens = 8195usize;
        let a_slot_max_pools = a_slot_max_tokens / KPOOL_SIZE; // 2048
        let a_mla_heads = 2usize;
        let a_latent = 64usize;
        let a_idx_heads = 2usize;
        let a_idx_dim = 32usize;
        let a_pool_budget = 512usize; // top_k = 2048
        let a_max_sel = a_pool_budget * KPOOL_SIZE + (KPOOL_SIZE - 1); // 2051
        let a_mla_spec =
            MlaSpec::new(a_mla_heads, 64, a_latent, 64, 64, 1e-5).map_err(|e| e.to_string())?;
        let a_idx_spec =
            IndexerSpec::new(a_idx_heads, a_idx_dim, 4, 2048, 1e-6).map_err(|e| e.to_string())?;
        let a_kq_scale = ieee_mla_kq_scale(&a_mla_spec);
        let a_w_scale = ieee_indexer_weight_scale(&a_idx_spec);
        let a_ape: Vec<f32> = (0..4 * a_idx_dim).map(|_| det_f32(&mut rng, 0.5)).collect();

        let mut a_latent_cache = vec![0u16; a_n_slots * a_slot_max_tokens * a_latent];
        let mut a_open_cache = vec![0u16; a_n_slots * 8 * a_idx_dim];
        let mut a_pooled_cache = vec![0u16; a_n_slots * a_slot_max_pools * a_idx_dim];

        // Generate all token rows for each slot (only up to each slot's length).
        let mut a_slot_latents: Vec<Vec<f32>> = Vec::with_capacity(a_n_slots);
        let mut a_slot_keys: Vec<Vec<f32>> = Vec::with_capacity(a_n_slots);
        let mut a_slot_gates: Vec<Vec<f32>> = Vec::with_capacity(a_n_slots);
        for &len in &a_slot_lens {
            a_slot_latents.push(
                (0..len * a_latent)
                    .map(|_| det_f32(&mut rng, 0.75))
                    .collect(),
            );
            a_slot_keys.push(
                (0..len * a_idx_dim)
                    .map(|_| det_f32(&mut rng, 0.75))
                    .collect(),
            );
            a_slot_gates.push(
                (0..len * a_idx_dim)
                    .map(|_| det_f32(&mut rng, 0.75))
                    .collect(),
            );
        }
        // Populate Rust reference caches in grouped multi-slot batches (exercising k=4, 3, 2, 1).
        for pos in 0..a_slot_max_tokens {
            let mut active_slots = Vec::new();
            let mut lat_batch = Vec::new();
            let mut key_batch = Vec::new();
            let mut gate_batch = Vec::new();
            for s in 0..a_n_slots {
                if pos < a_slot_lens[s] {
                    active_slots.push(DsaColumnSlot::new(s, pos));
                    lat_batch.extend_from_slice(
                        &a_slot_latents[s][pos * a_latent..(pos + 1) * a_latent],
                    );
                    key_batch
                        .extend_from_slice(&a_slot_keys[s][pos * a_idx_dim..(pos + 1) * a_idx_dim]);
                    gate_batch.extend_from_slice(
                        &a_slot_gates[s][pos * a_idx_dim..(pos + 1) * a_idx_dim],
                    );
                }
            }
            ieee_mla_latent_append_f16(
                &lat_batch,
                &active_slots,
                a_latent,
                a_slot_max_tokens,
                &mut a_latent_cache,
            )
            .map_err(|e| e.to_string())?;
            ieee_indexer_cache_push_and_fold(
                &key_batch,
                &gate_batch,
                &a_ape,
                &active_slots,
                a_idx_dim,
                a_slot_max_pools,
                &mut a_open_cache,
                &mut a_pooled_cache,
            )
            .map_err(|e| e.to_string())?;
        }

        let boundary_lens: [usize; 11] = [1, 3, 4, 5, 2047, 2048, 2049, 8192, 8193, 8194, 8195];
        let a_b_idx_q: Vec<Vec<f32>> = boundary_lens
            .iter()
            .map(|_| {
                (0..a_idx_heads * a_idx_dim)
                    .map(|_| det_f32(&mut rng, 0.5))
                    .collect()
            })
            .collect();
        let a_b_idx_w: Vec<Vec<f32>> = boundary_lens
            .iter()
            .map(|_| {
                (0..a_idx_heads)
                    .map(|_| det_f32(&mut rng, 0.3) * a_w_scale)
                    .collect()
            })
            .collect();
        let a_b_mla_q: Vec<Vec<f32>> = boundary_lens
            .iter()
            .map(|_| {
                (0..a_mla_heads * a_latent)
                    .map(|_| det_f32(&mut rng, 0.5))
                    .collect()
            })
            .collect();

        let mut want_b_scores: Vec<Vec<f32>> = Vec::with_capacity(boundary_lens.len());
        let mut want_b_sel: Vec<Vec<u32>> = Vec::with_capacity(boundary_lens.len());
        let mut want_b_cnt: Vec<u32> = Vec::with_capacity(boundary_lens.len());
        let mut want_b_tie: Vec<u32> = Vec::with_capacity(boundary_lens.len());
        let mut want_b_out: Vec<Vec<f32>> = Vec::with_capacity(boundary_lens.len());
        for (bi, &n_tok) in boundary_lens.iter().enumerate() {
            let pos = n_tok - 1;
            let vis = visible_kpools(pos);
            let col = [DsaColumnSlot::new(3, pos)];
            let mut sc = vec![0.0_f32; a_slot_max_pools];
            let mut sel = vec![0u32; a_max_sel];
            let mut cnt = [0u32; 1];
            let mut tie = [0u32; 1];
            let mut out = vec![0.0_f32; a_mla_heads * a_latent];
            ieee_indexer_score_pools(
                &a_b_idx_q[bi],
                &a_b_idx_w[bi],
                &a_pooled_cache,
                &col,
                a_idx_heads,
                a_idx_dim,
                a_slot_max_pools,
                a_slot_max_pools,
                &mut sc,
            )
            .map_err(|e| e.to_string())?;
            ieee_indexer_topk_select(
                &sc,
                &col,
                a_pool_budget,
                a_slot_max_pools,
                a_max_sel,
                &mut sel,
                &mut cnt,
                &mut tie,
            )
            .map_err(|e| e.to_string())?;
            ieee_mla_attend(
                &a_b_mla_q[bi],
                &a_latent_cache,
                &col,
                &sel,
                &cnt,
                a_mla_heads,
                a_latent,
                a_slot_max_tokens,
                a_max_sel,
                a_kq_scale,
                &mut out,
            )
            .map_err(|e| e.to_string())?;
            want_b_scores.push(sc[..vis].to_vec());
            want_b_sel.push(sel[..cnt[0] as usize].to_vec());
            want_b_cnt.push(cnt[0]);
            want_b_tie.push(tie[0]);
            want_b_out.push(out);
        }

        // 4-column mixed-context ColumnPlan [1, 4, 2049, 8195] inputs + Rust reference.
        let plan_slots: [DsaColumnSlot; 4] = [
            DsaColumnSlot::new(0, a_slot_lens[0] - 1),
            DsaColumnSlot::new(1, a_slot_lens[1] - 1),
            DsaColumnSlot::new(2, a_slot_lens[2] - 1),
            DsaColumnSlot::new(3, a_slot_lens[3] - 1),
        ];
        let plan_idx_q: Vec<f32> = (0..4 * a_idx_heads * a_idx_dim)
            .map(|_| det_f32(&mut rng, 0.5))
            .collect();
        let plan_idx_w: Vec<f32> = (0..4 * a_idx_heads)
            .map(|_| det_f32(&mut rng, 0.3) * a_w_scale)
            .collect();
        let plan_mla_q: Vec<f32> = (0..4 * a_mla_heads * a_latent)
            .map(|_| det_f32(&mut rng, 0.5))
            .collect();
        let mut want_plan_scores = vec![0.0_f32; 4 * a_slot_max_pools];
        let mut want_plan_sel = vec![0u32; 4 * a_max_sel];
        let mut want_plan_cnt = [0u32; 4];
        let mut want_plan_tie = [0u32; 4];
        let mut want_plan_out = vec![0.0_f32; 4 * a_mla_heads * a_latent];
        ieee_indexer_score_pools(
            &plan_idx_q,
            &plan_idx_w,
            &a_pooled_cache,
            &plan_slots,
            a_idx_heads,
            a_idx_dim,
            a_slot_max_pools,
            a_slot_max_pools,
            &mut want_plan_scores,
        )
        .map_err(|e| e.to_string())?;
        ieee_indexer_topk_select(
            &want_plan_scores,
            &plan_slots,
            a_pool_budget,
            a_slot_max_pools,
            a_max_sel,
            &mut want_plan_sel,
            &mut want_plan_cnt,
            &mut want_plan_tie,
        )
        .map_err(|e| e.to_string())?;
        ieee_mla_attend(
            &plan_mla_q,
            &a_latent_cache,
            &plan_slots,
            &want_plan_sel,
            &want_plan_cnt,
            a_mla_heads,
            a_latent,
            a_slot_max_tokens,
            a_max_sel,
            a_kq_scale,
            &mut want_plan_out,
        )
        .map_err(|e| e.to_string())?;

        // --- Suite B: production widths (latent = 512, idx_head_dim = 128, idx_heads = 32,
        // mla_heads = 4, top_k = 32, n_tokens = 131). ---
        let b_tokens = 131usize;
        let b_pools = b_tokens / KPOOL_SIZE; // 32
        let b_mla_heads = 4usize;
        let b_latent = 512usize;
        let b_idx_heads = 32usize;
        let b_idx_dim = 128usize;
        let b_pool_budget = 8usize;
        let b_max_sel = b_pool_budget * KPOOL_SIZE + (KPOOL_SIZE - 1);
        let b_mla_spec =
            MlaSpec::new(b_mla_heads, 1536, b_latent, 256, 256, 1e-5).map_err(|e| e.to_string())?;
        let b_idx_spec =
            IndexerSpec::new(b_idx_heads, b_idx_dim, 4, 32, 1e-6).map_err(|e| e.to_string())?;
        let b_kq_scale = ieee_mla_kq_scale(&b_mla_spec);
        let b_w_scale = ieee_indexer_weight_scale(&b_idx_spec);
        let b_ape: Vec<f32> = (0..4 * b_idx_dim).map(|_| det_f32(&mut rng, 0.5)).collect();
        let b_latents: Vec<f32> = (0..b_tokens * b_latent)
            .map(|_| det_f32(&mut rng, 0.75))
            .collect();
        let b_keys: Vec<f32> = (0..b_tokens * b_idx_dim)
            .map(|_| det_f32(&mut rng, 0.75))
            .collect();
        let b_gates: Vec<f32> = (0..b_tokens * b_idx_dim)
            .map(|_| det_f32(&mut rng, 0.75))
            .collect();
        let b_idx_q: Vec<f32> = (0..b_idx_heads * b_idx_dim)
            .map(|_| det_f32(&mut rng, 0.5))
            .collect();
        let b_idx_w: Vec<f32> = (0..b_idx_heads)
            .map(|_| det_f32(&mut rng, 0.3) * b_w_scale)
            .collect();
        let b_mla_q: Vec<f32> = (0..b_mla_heads * b_latent)
            .map(|_| det_f32(&mut rng, 0.5))
            .collect();
        let mut b_lat_cache = vec![0u16; b_tokens * b_latent];
        let mut b_open_cache = vec![0u16; 8 * b_idx_dim];
        let mut b_pooled_cache = vec![0u16; b_pools * b_idx_dim];
        for t in 0..b_tokens {
            let slot = [DsaColumnSlot::new(0, t)];
            ieee_mla_latent_append_f16(
                &b_latents[t * b_latent..(t + 1) * b_latent],
                &slot,
                b_latent,
                b_tokens,
                &mut b_lat_cache,
            )
            .map_err(|e| e.to_string())?;
            ieee_indexer_cache_push_and_fold(
                &b_keys[t * b_idx_dim..(t + 1) * b_idx_dim],
                &b_gates[t * b_idx_dim..(t + 1) * b_idx_dim],
                &b_ape,
                &slot,
                b_idx_dim,
                b_pools,
                &mut b_open_cache,
                &mut b_pooled_cache,
            )
            .map_err(|e| e.to_string())?;
        }
        let b_col = [DsaColumnSlot::new(0, b_tokens - 1)];
        let mut want_b_prod_scores = vec![0.0_f32; b_pools];
        let mut want_b_prod_sel = vec![0u32; b_max_sel];
        let mut want_b_prod_cnt = [0u32; 1];
        let mut want_b_prod_tie = [0u32; 1];
        let mut want_b_prod_out = vec![0.0_f32; b_mla_heads * b_latent];
        ieee_indexer_score_pools(
            &b_idx_q,
            &b_idx_w,
            &b_pooled_cache,
            &b_col,
            b_idx_heads,
            b_idx_dim,
            b_pools,
            b_pools,
            &mut want_b_prod_scores,
        )
        .map_err(|e| e.to_string())?;
        ieee_indexer_topk_select(
            &want_b_prod_scores,
            &b_col,
            b_pool_budget,
            b_pools,
            b_max_sel,
            &mut want_b_prod_sel,
            &mut want_b_prod_cnt,
            &mut want_b_prod_tie,
        )
        .map_err(|e| e.to_string())?;
        ieee_mla_attend(
            &b_mla_q,
            &b_lat_cache,
            &b_col,
            &want_b_prod_sel,
            &want_b_prod_cnt,
            b_mla_heads,
            b_latent,
            b_tokens,
            b_max_sel,
            b_kq_scale,
            &mut want_b_prod_out,
        )
        .map_err(|e| e.to_string())?;

        // Serialize input payload once for both HIP and CUDA emulator runs.
        let mut payload = Vec::with_capacity(8 * 1024 * 1024);
        push_f32_slice(&mut payload, &rms512_in);
        push_f32_slice(&mut payload, &rms512_w);
        push_f32_slice(&mut payload, &ln128_in);
        push_f32_slice(&mut payload, &ln128_w);
        push_f32_slice(&mut payload, &ln128_b);

        // Suite A data
        push_u32_slice(&mut payload, &a_slot_lens.map(|v| v as u32));
        push_f32_slice(&mut payload, &a_ape);
        for s in 0..a_n_slots {
            push_f32_slice(&mut payload, &a_slot_latents[s]);
            push_f32_slice(&mut payload, &a_slot_keys[s]);
            push_f32_slice(&mut payload, &a_slot_gates[s]);
        }
        push_u32(&mut payload, a_kq_scale.to_bits());
        push_u32_slice(&mut payload, &boundary_lens.map(|v| v as u32));
        for bi in 0..boundary_lens.len() {
            push_f32_slice(&mut payload, &a_b_idx_q[bi]);
            push_f32_slice(&mut payload, &a_b_idx_w[bi]);
            push_f32_slice(&mut payload, &a_b_mla_q[bi]);
        }
        push_f32_slice(&mut payload, &plan_idx_q);
        push_f32_slice(&mut payload, &plan_idx_w);
        push_f32_slice(&mut payload, &plan_mla_q);

        // Suite B data
        push_u32(&mut payload, b_kq_scale.to_bits());
        push_f32_slice(&mut payload, &b_ape);
        push_f32_slice(&mut payload, &b_latents);
        push_f32_slice(&mut payload, &b_keys);
        push_f32_slice(&mut payload, &b_gates);
        push_f32_slice(&mut payload, &b_idx_q);
        push_f32_slice(&mut payload, &b_idx_w);
        push_f32_slice(&mut payload, &b_mla_q);

        // --- Suite D: fallback branches (> 128 head_dim = 160, > 512 latent = 544, non-multiple-of-32
        // dim = 48) and MLA attend edge cases (n_sel == 0, all -inf scores, causal tok > query_pos). ---
        let d_tokens = 8usize;
        let d_pools = d_tokens / KPOOL_SIZE; // 2
        let d_idx_heads = 2usize;
        let d_idx_dim = 160usize; // > 128 fallback
        let d_mla_heads = 2usize;
        let d_latent = 544usize; // > 512 fallback
        let d_kq_scale = fwe_core::ieee_lane32::ieee_rsqrt_f32(256.0);
        let d_ape: Vec<f32> = (0..4 * d_idx_dim).map(|_| det_f32(&mut rng, 0.5)).collect();
        let d_latents: Vec<f32> = (0..d_tokens * d_latent)
            .map(|_| det_f32(&mut rng, 0.75))
            .collect();
        let d_keys: Vec<f32> = (0..d_tokens * d_idx_dim)
            .map(|_| det_f32(&mut rng, 0.75))
            .collect();
        let d_gates: Vec<f32> = (0..d_tokens * d_idx_dim)
            .map(|_| det_f32(&mut rng, 0.75))
            .collect();
        let d_idx_q: Vec<f32> = (0..d_idx_heads * d_idx_dim)
            .map(|_| det_f32(&mut rng, 0.5))
            .collect();
        let d_idx_w: Vec<f32> = (0..d_idx_heads).map(|_| det_f32(&mut rng, 0.25)).collect();
        let d_mla_q: Vec<f32> = (0..d_mla_heads * d_latent)
            .map(|_| det_f32(&mut rng, 0.5))
            .collect();

        let mut d_lat_cache = vec![0u16; d_tokens * d_latent];
        let mut d_open_cache = vec![0u16; 8 * d_idx_dim];
        let mut d_pooled_cache = vec![0u16; d_pools * d_idx_dim];
        for t in 0..d_tokens {
            let slot = [DsaColumnSlot::new(0, t)];
            ieee_mla_latent_append_f16(
                &d_latents[t * d_latent..(t + 1) * d_latent],
                &slot,
                d_latent,
                d_tokens,
                &mut d_lat_cache,
            )
            .map_err(|e| e.to_string())?;
            ieee_indexer_cache_push_and_fold(
                &d_keys[t * d_idx_dim..(t + 1) * d_idx_dim],
                &d_gates[t * d_idx_dim..(t + 1) * d_idx_dim],
                &d_ape,
                &slot,
                d_idx_dim,
                d_pools,
                &mut d_open_cache,
                &mut d_pooled_cache,
            )
            .map_err(|e| e.to_string())?;
        }
        let d_col = [DsaColumnSlot::new(0, d_tokens - 1)];
        let mut want_d_scores = vec![0.0_f32; d_pools];
        let d_sel_tokens: Vec<u32> = (0..d_tokens as u32).collect();
        let d_sel_cnt = [d_tokens as u32];
        let mut want_d_out = vec![0.0_f32; d_mla_heads * d_latent];
        ieee_indexer_score_pools(
            &d_idx_q,
            &d_idx_w,
            &d_pooled_cache,
            &d_col,
            d_idx_heads,
            d_idx_dim,
            d_pools,
            d_pools,
            &mut want_d_scores,
        )
        .map_err(|e| e.to_string())?;
        ieee_mla_attend(
            &d_mla_q,
            &d_lat_cache,
            &d_col,
            &d_sel_tokens,
            &d_sel_cnt,
            d_mla_heads,
            d_latent,
            d_tokens,
            d_tokens,
            d_kq_scale,
            &mut want_d_out,
        )
        .map_err(|e| e.to_string())?;

        // Causal skip check on Suite D (`query_pos = 2`, `selected_tokens = [0, 1, 2, 3, 4, 5]`):
        // must equal attending `[0, 1, 2]` only bit-for-bit.
        let mut want_d_causal = vec![0.0_f32; d_mla_heads * d_latent];
        ieee_mla_attend(
            &d_mla_q,
            &d_lat_cache,
            &[DsaColumnSlot::new(0, 2)],
            &[0u32, 1, 2],
            &[3u32],
            d_mla_heads,
            d_latent,
            d_tokens,
            3,
            d_kq_scale,
            &mut want_d_causal,
        )
        .map_err(|e| e.to_string())?;

        // Non-multiple-of-32 (`dim = 48`) reference computed in exact 32-lane strided IeeeLane32 order
        // (inactive lanes padded with `+0.0f` before `butterfly_reduce_add_32`).
        let d48_dim = 48usize;
        let d48_toks = 6usize;
        let d48_pools = 1usize;
        let d48_heads = 2usize;
        let d48_lat_f16: Vec<u16> = (0..d48_toks * d48_dim)
            .map(|_| fwe_core::quant::f32_to_f16(det_f32(&mut rng, 0.75)))
            .collect();
        let d48_pooled_f16: Vec<u16> = (0..d48_pools * d48_dim)
            .map(|_| fwe_core::quant::f32_to_f16(det_f32(&mut rng, 0.75)))
            .collect();
        let d48_iq: Vec<f32> = (0..d48_heads * d48_dim)
            .map(|_| det_f32(&mut rng, 0.5))
            .collect();
        let d48_iw: Vec<f32> = (0..d48_heads).map(|_| det_f32(&mut rng, 0.25)).collect();
        let d48_mq: Vec<f32> = (0..d48_heads * d48_dim)
            .map(|_| det_f32(&mut rng, 0.5))
            .collect();
        let want_d48_score = {
            use fwe_core::ieee_lane32::{butterfly_reduce_add_32, ieee_add, ieee_fma};
            use fwe_core::quant::f16_to_f32;
            let mut sc = 0.0_f32;
            for h in 0..d48_heads {
                let mut lanes = [0.0_f32; 32];
                for (lane, acc) in lanes.iter_mut().enumerate() {
                    let mut s = 0.0_f32;
                    let mut d = lane;
                    while d < d48_dim {
                        s = ieee_fma(d48_iq[h * d48_dim + d], f16_to_f32(d48_pooled_f16[d]), s);
                        d += 32;
                    }
                    *acc = s;
                }
                let qk = butterfly_reduce_add_32(lanes);
                let relu = if qk > 0.0 { qk } else { 0.0 };
                sc = ieee_fma(relu, d48_iw[h], sc);
            }
            ieee_add(sc, 0.0)
        };
        let mut want_d48_out = vec![0.0_f32; d48_heads * d48_dim];
        {
            use fwe_core::ieee_lane32::{
                butterfly_reduce_add_32, ieee_exp_f32, ieee_fma, ieee_mul, ieee_rcp_f32, ieee_sub,
            };
            use fwe_core::quant::f16_to_f32;
            for h in 0..d48_heads {
                let q_h = &d48_mq[h * d48_dim..(h + 1) * d48_dim];
                let mut acc = vec![0.0_f32; d48_dim];
                let mut rmax = f32::NEG_INFINITY;
                let mut rsum = 0.0_f32;
                for tok in 0..d48_toks {
                    let kv = &d48_lat_f16[tok * d48_dim..(tok + 1) * d48_dim];
                    let mut lanes = [0.0_f32; 32];
                    for (lane, l_acc) in lanes.iter_mut().enumerate() {
                        let mut s = 0.0_f32;
                        let mut d = lane;
                        while d < d48_dim {
                            s = ieee_fma(q_h[d], f16_to_f32(kv[d]), s);
                            d += 32;
                        }
                        *l_acc = s;
                    }
                    let s = ieee_mul(butterfly_reduce_add_32(lanes), d_kq_scale);
                    let (ms, vs) = if s > rmax {
                        let old = rmax;
                        rmax = s;
                        let ms = ieee_exp_f32(ieee_sub(old, rmax));
                        for a in acc.iter_mut() {
                            *a = ieee_mul(*a, ms);
                        }
                        (ms, 1.0_f32)
                    } else {
                        (1.0_f32, ieee_exp_f32(ieee_sub(s, rmax)))
                    };
                    for (a, &v) in acc.iter_mut().zip(kv.iter()) {
                        *a = ieee_fma(f16_to_f32(v), vs, *a);
                    }
                    rsum = ieee_fma(rsum, ms, vs);
                }
                let inv = ieee_rcp_f32(rsum);
                for d in 0..d48_dim {
                    want_d48_out[h * d48_dim + d] = ieee_mul(acc[d], inv);
                }
            }
        }

        // Append Suite D payload.
        push_u32(&mut payload, d_kq_scale.to_bits());
        push_f32_slice(&mut payload, &d_ape);
        push_f32_slice(&mut payload, &d_latents);
        push_f32_slice(&mut payload, &d_keys);
        push_f32_slice(&mut payload, &d_gates);
        push_f32_slice(&mut payload, &d_idx_q);
        push_f32_slice(&mut payload, &d_idx_w);
        push_f32_slice(&mut payload, &d_mla_q);
        for &v in &d48_lat_f16 {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &d48_pooled_f16 {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        push_f32_slice(&mut payload, &d48_iq);
        push_f32_slice(&mut payload, &d48_iw);
        push_f32_slice(&mut payload, &d48_mq);

        let warp_emulator_stub = r#"
#include <functional>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ucontext.h>
#include <vector>

#define __global__
#define __launch_bounds__(...)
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
static unsigned int g_cur_lane = 0u;
static dim3 g_blockIdx[32];
static dim3 g_blockDim[32];
static dim3 g_threadIdx[32];
#define blockIdx (g_blockIdx[g_cur_lane])
#define blockDim (g_blockDim[g_cur_lane])
#define threadIdx (g_threadIdx[g_cur_lane])

static ucontext_t g_sched_ctx;
static ucontext_t g_lane_ctx[32];
static unsigned char g_lane_stacks[32][65536];
static bool g_lane_done[32];

static uint64_t g_shfl_bits[2][32];
static unsigned int g_ballot_bits[2][32];
static unsigned int g_shfl_phase[32];
static unsigned int g_ballot_phase[32];

static inline void warp_barrier_wait() {
    swapcontext(&g_lane_ctx[g_cur_lane], &g_sched_ctx);
}

inline void __syncthreads() { warp_barrier_wait(); }

template <typename MaskT, typename T>
inline T __shfl_sync(MaskT, T val, int src_lane, int width = 32) {
    const unsigned int lane = g_cur_lane;
    const unsigned int p = g_shfl_phase[lane];
    g_shfl_phase[lane] = p ^ 1u;
    uint64_t raw = 0;
    memcpy(&raw, &val, sizeof(T));
    g_shfl_bits[p][lane] = raw;
    warp_barrier_wait();
    const unsigned int base = lane & ~(unsigned int)(width - 1);
    const uint64_t out_raw = g_shfl_bits[p][base | ((unsigned int)src_lane & (unsigned int)(width - 1))];
    T out{};
    memcpy(&out, &out_raw, sizeof(T));
    return out;
}

template <typename MaskT, typename T>
inline T __shfl_down_sync(MaskT, T val, unsigned int delta, int width = 32) {
    const unsigned int lane = g_cur_lane;
    const unsigned int p = g_shfl_phase[lane];
    g_shfl_phase[lane] = p ^ 1u;
    uint64_t raw = 0;
    memcpy(&raw, &val, sizeof(T));
    g_shfl_bits[p][lane] = raw;
    warp_barrier_wait();
    const unsigned int sub = lane & (unsigned int)(width - 1);
    const unsigned int src = (sub + delta < (unsigned int)width) ? (lane + delta) : lane;
    const uint64_t out_raw = g_shfl_bits[p][src];
    T out{};
    memcpy(&out, &out_raw, sizeof(T));
    return out;
}

template <typename MaskT, typename T>
inline T __shfl_xor_sync(MaskT, T val, int lane_mask, int width = 32) {
    const unsigned int lane = g_cur_lane;
    const unsigned int p = g_shfl_phase[lane];
    g_shfl_phase[lane] = p ^ 1u;
    uint64_t raw = 0;
    memcpy(&raw, &val, sizeof(T));
    g_shfl_bits[p][lane] = raw;
    warp_barrier_wait();
    const unsigned int partner = lane ^ ((unsigned int)lane_mask & (unsigned int)(width - 1));
    const uint64_t out_raw = g_shfl_bits[p][partner];
    T out{};
    memcpy(&out, &out_raw, sizeof(T));
    return out;
}

template <typename MaskT>
inline unsigned long long __ballot_sync(MaskT, int pred) {
    const unsigned int lane = g_cur_lane;
    const unsigned int p = g_ballot_phase[lane];
    g_ballot_phase[lane] = p ^ 1u;
    g_ballot_bits[p][lane] = pred ? (1u << lane) : 0u;
    warp_barrier_wait();
    unsigned int mask = 0u;
    for (unsigned int i = 0; i < 32u; ++i) mask |= g_ballot_bits[p][i];
    return (unsigned long long)mask;
}

static inline float fwe_host_f16_to_f32(unsigned short bits) {
    const unsigned int sign = ((unsigned int)(bits >> 15)) << 31;
    const unsigned int exp = (unsigned int)((bits >> 10) & 0x1fu);
    const unsigned int frac = (unsigned int)(bits & 0x03ffu);
    unsigned int f32_bits;
    if (exp == 0u) {
        if (frac == 0u) {
            f32_bits = sign;
        } else {
            unsigned int m = frac;
            int e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; e -= 1; }
            m &= 0x03ffu;
            f32_bits = sign | ((unsigned int)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        if (frac == 0u) {
            f32_bits = sign | (0xffu << 23);
        } else {
            f32_bits = sign | (0xffu << 23) | (frac << 13) | 0x00400000u;
        }
    } else {
        f32_bits = sign | ((exp + (127u - 15u)) << 23) | (frac << 13);
    }
    float res = 0.0f;
    memcpy(&res, &f32_bits, sizeof(float));
    return res;
}
"#;

        let driver_main = r#"
static unsigned int g_gx = 0, g_gy = 0, g_by = 1;
static std::function<void()> g_kernel_fn;

static void lane_trampoline(int lane_i) {
    const unsigned int lane = (unsigned int)lane_i;
    g_shfl_phase[lane] = 0u;
    g_ballot_phase[lane] = 0u;
    for (unsigned int by = 0; by < g_gy; ++by) {
        for (unsigned int bx = 0; bx < g_gx; ++bx) {
            for (unsigned int ty = 0; ty < g_by; ++ty) {
                g_blockIdx[lane] = {bx, by, 0};
                g_blockDim[lane] = {32u, g_by, 1u};
                g_threadIdx[lane] = {lane, ty, 0};
                g_kernel_fn();
            }
        }
    }
    g_lane_done[lane] = true;
    swapcontext(&g_lane_ctx[lane], &g_sched_ctx);
}

static void launch_32(unsigned int gx, unsigned int gy, unsigned int by, std::function<void()> fn) {
    g_gx = gx;
    g_gy = gy;
    g_by = by;
    g_kernel_fn = std::move(fn);
    for (int l = 0; l < 32; ++l) {
        g_lane_done[l] = false;
        getcontext(&g_lane_ctx[l]);
        g_lane_ctx[l].uc_stack.ss_sp = g_lane_stacks[l];
        g_lane_ctx[l].uc_stack.ss_size = sizeof(g_lane_stacks[l]);
        g_lane_ctx[l].uc_link = &g_sched_ctx;
        makecontext(&g_lane_ctx[l], (void(*)())lane_trampoline, 1, l);
    }
    for (;;) {
        bool any_alive = false;
        for (unsigned int l = 0; l < 32u; ++l) {
            if (!g_lane_done[l]) {
                any_alive = true;
                g_cur_lane = l;
                swapcontext(&g_sched_ctx, &g_lane_ctx[l]);
            }
        }
        if (!any_alive) break;
    }
}

template <typename T>
static void read_vec(FILE* fp, std::vector<T>& v) {
    if (!v.empty() && fread(v.data(), sizeof(T), v.size(), fp) != v.size()) {
        exit(10);
    }
}

template <typename T>
static void write_vec(FILE* fp, const std::vector<T>& v) {
    if (!v.empty() && fwrite(v.data(), sizeof(T), v.size(), fp) != v.size()) {
        exit(11);
    }
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    FILE* fin = fopen(argv[1], "rb");
    FILE* fout = fopen(argv[2], "wb");
    if (!fin || !fout) return 3;

    // 1. RMSNorm & LayerNorm
    std::vector<float> rms512_in(4 * 512), rms512_w(512), rms512_out(4 * 512, 0.0f);
    std::vector<float> ln128_in(4 * 128), ln128_w(128), ln128_b(128), ln128_out(4 * 128, 0.0f);
    read_vec(fin, rms512_in); read_vec(fin, rms512_w);
    read_vec(fin, ln128_in); read_vec(fin, ln128_w); read_vec(fin, ln128_b);

    launch_32(4u, 1u, 1u, [&]() {
        fwe_glm_mla_rms_norm_mul(rms512_in.data(), rms512_w.data(), rms512_out.data(), 512u, 4u, 1e-5f);
    });
    launch_32(4u, 1u, 1u, [&]() {
        fwe_glm_indexer_k_norm(ln128_in.data(), ln128_w.data(), ln128_b.data(), ln128_out.data(), 128u, 4u, 1e-6f);
    });
    write_vec(fout, rms512_out);
    write_vec(fout, ln128_out);

    // 2. Suite A (top_k = 2048, pool_budget = 512, 4 slots, lengths [1, 4, 2049, 8195])
    const u32 a_n_slots = 4u, a_max_tok = 8195u, a_max_pools = 2048u;
    const u32 a_mla_heads = 2u, a_latent = 64u, a_idx_heads = 2u, a_idx_dim = 32u;
    const u32 a_budget = 512u, a_max_sel = 2051u;
    std::vector<u32> a_lens(4);
    read_vec(fin, a_lens);
    std::vector<float> a_ape(4 * a_idx_dim);
    read_vec(fin, a_ape);
    std::vector<std::vector<float>> a_lat(4), a_key(4), a_gate(4);
    for (u32 s = 0; s < 4u; ++s) {
        a_lat[s].resize(a_lens[s] * a_latent);
        a_key[s].resize(a_lens[s] * a_idx_dim);
        a_gate[s].resize(a_lens[s] * a_idx_dim);
        read_vec(fin, a_lat[s]); read_vec(fin, a_key[s]); read_vec(fin, a_gate[s]);
    }
    u32 a_kq_bits = 0;
    if (fread(&a_kq_bits, sizeof(u32), 1, fin) != 1) return 12;
    const float a_kq_scale = fwe_uint_as_float(a_kq_bits);

    std::vector<u16> a_lat_cache(a_n_slots * a_max_tok * a_latent, 0u);
    std::vector<u16> a_open_cache(a_n_slots * 8u * a_idx_dim, 0u);
    std::vector<u16> a_pooled_cache(a_n_slots * a_max_pools * a_idx_dim, 0u);

    // Populate all 4 slots using `fwe_glm_mla_latent_append_f16` and
    // `fwe_glm_indexer_cache_push_and_fold` in one 32-lane sweep (zero warp shuffles).
    launch_32(1u, 1u, 1u, [&]() {
        const u32 lane = threadIdx.x;
        for (u32 s = 0; s < 4u; ++s) {
            for (u32 pos = 0; pos < a_lens[s]; ++pos) {
                u32 s1[1] = {s};
                u32 p1[1] = {pos};
                for (u32 bx = 0; bx < (a_latent + 31u) / 32u; ++bx) {
                    blockIdx = {bx, 0u, 0u};
                    blockDim = {32u, 1u, 1u};
                    threadIdx = {lane, 0u, 0u};
                    fwe_glm_mla_latent_append_f16(
                        a_lat[s].data() + pos * a_latent, s1, p1,
                        a_lat_cache.data(), a_latent, a_max_tok, 1u
                    );
                }
                for (u32 bx = 0; bx < (a_idx_dim + 31u) / 32u; ++bx) {
                    blockIdx = {bx, 0u, 0u};
                    blockDim = {32u, 1u, 1u};
                    threadIdx = {lane, 0u, 0u};
                    fwe_glm_indexer_cache_push_and_fold(
                        a_key[s].data() + pos * a_idx_dim,
                        a_gate[s].data() + pos * a_idx_dim,
                        a_ape.data(), s1, p1,
                        a_open_cache.data(), a_pooled_cache.data(),
                        a_idx_dim, a_max_pools, 1u
                    );
                }
            }
        }
    });
    // Also exercise multi-slot k=4 batched append/fold across positions 0..4 directly
    // (verifying both open-pool writes and k=4 pool-0 fold match slots 1, 2, 3).
    {
        std::vector<u16> tmp_lat(a_n_slots * a_max_tok * a_latent, 0u);
        std::vector<u16> tmp_open(a_n_slots * 8u * a_idx_dim, 0u);
        std::vector<u16> tmp_pool(a_n_slots * a_max_pools * a_idx_dim, 0u);
        u32 s4[4] = {0u, 1u, 2u, 3u};
        for (u32 p = 0; p < 4u; ++p) {
            u32 p4[4] = {p, p, p, p};
            std::vector<float> l4, k4, g4;
            for (u32 s = 0; s < 4u; ++s) {
                const u32 src_p = (p < a_lens[s]) ? p : 0u;
                l4.insert(l4.end(), a_lat[s].begin() + src_p * a_latent, a_lat[s].begin() + (src_p + 1) * a_latent);
                k4.insert(k4.end(), a_key[s].begin() + src_p * a_idx_dim, a_key[s].begin() + (src_p + 1) * a_idx_dim);
                g4.insert(g4.end(), a_gate[s].begin() + src_p * a_idx_dim, a_gate[s].begin() + (src_p + 1) * a_idx_dim);
            }
            launch_32((a_latent + 31u) / 32u, 4u, 1u, [&]() {
                fwe_glm_mla_latent_append_f16(l4.data(), s4, p4, tmp_lat.data(), a_latent, a_max_tok, 4u);
            });
            launch_32((a_idx_dim + 31u) / 32u, 4u, 1u, [&]() {
                fwe_glm_indexer_cache_push_and_fold(
                    k4.data(), g4.data(), a_ape.data(), s4, p4,
                    tmp_open.data(), tmp_pool.data(), a_idx_dim, a_max_pools, 4u
                );
            });
        }
        for (u32 s = 1; s < 4u; ++s) {
            for (u32 d = 0; d < a_latent; ++d) {
                if (tmp_lat[(u64)s * a_max_tok * a_latent + d] != a_lat_cache[(u64)s * a_max_tok * a_latent + d]) {
                    fprintf(stderr, "k=4 latent mismatch slot %u d %u\n", s, d);
                    exit(18);
                }
            }
            for (u32 c = 0; c < a_idx_dim; ++c) {
                if (tmp_pool[(u64)s * a_max_pools * a_idx_dim + c] != a_pooled_cache[(u64)s * a_max_pools * a_idx_dim + c]) {
                    fprintf(stderr, "k=4 pool-0 mismatch slot %u c %u\n", s, c);
                    exit(19);
                }
            }
        }
    }
    write_vec(fout, a_lat_cache);
    write_vec(fout, a_open_cache);
    write_vec(fout, a_pooled_cache);

    // Boundary queries on slot 3: {1, 3, 4, 5, 2047, 2048, 2049, 8192, 8193, 8194, 8195}
    std::vector<u32> b_lens(11);
    read_vec(fin, b_lens);
    std::vector<float> q_idx(a_idx_heads * a_idx_dim), w_idx(a_idx_heads), q_mla(a_mla_heads * a_latent);
    std::vector<float> sc_buf(a_max_pools, 0.0f), mla_out(a_mla_heads * a_latent, 0.0f);
    std::vector<u32> sel_tok(a_max_sel, 0u), sel_cnt(1, 0u), sel_tie(1, 0u), sel_err(1, 0u);
    for (u32 bi = 0; bi < 11u; ++bi) {
        read_vec(fin, q_idx); read_vec(fin, w_idx); read_vec(fin, q_mla);
        u32 slot_arr[1] = {3u};
        u32 pos_arr[1] = {b_lens[bi] - 1u};
        const u32 vis = glm_visible_kpools(pos_arr[0]);
        if (vis > 0u) {
            launch_32(vis, 1u, 1u, [&]() {
                fwe_glm_indexer_score_pools(
                    q_idx.data(), w_idx.data(), a_pooled_cache.data(),
                    slot_arr, pos_arr, sc_buf.data(),
                    a_idx_heads, a_idx_dim, a_max_pools, a_max_pools, 1u
                );
            });
        }
        launch_32(1u, 1u, 1u, [&]() {
            fwe_glm_indexer_topk_select(
                sc_buf.data(), pos_arr, sel_tok.data(),
                sel_cnt.data(), sel_tie.data(), sel_err.data(),
                a_budget, a_max_pools, a_max_sel, 1u
            );
        });
        launch_32(a_mla_heads, 1u, 1u, [&]() {
            fwe_glm_mla_attend(
                q_mla.data(), a_lat_cache.data(), slot_arr, pos_arr,
                sel_tok.data(), sel_cnt.data(), mla_out.data(),
                a_mla_heads, a_latent, a_max_tok, a_max_sel, a_kq_scale, 1u
            );
        });
        if (vis > 0u && fwrite(sc_buf.data(), sizeof(float), vis, fout) != vis) return 13;
        write_vec(fout, sel_cnt);
        write_vec(fout, sel_tie);
        write_vec(fout, sel_err);
        if (sel_cnt[0] > 0u && fwrite(sel_tok.data(), sizeof(u32), sel_cnt[0], fout) != sel_cnt[0]) return 14;
        write_vec(fout, mla_out);
    }

    // 4-column mixed-context ColumnPlan [1, 4, 2049, 8195] (batched k=4 AND solo k=1 per col)
    std::vector<float> p_idx_q(4 * a_idx_heads * a_idx_dim);
    std::vector<float> p_idx_w(4 * a_idx_heads);
    std::vector<float> p_mla_q(4 * a_mla_heads * a_latent);
    read_vec(fin, p_idx_q); read_vec(fin, p_idx_w); read_vec(fin, p_mla_q);
    u32 p_slots[4] = {0u, 1u, 2u, 3u};
    u32 p_pos[4] = {a_lens[0] - 1u, a_lens[1] - 1u, a_lens[2] - 1u, a_lens[3] - 1u};
    std::vector<float> p_sc(4 * a_max_pools, 0.0f), p_out(4 * a_mla_heads * a_latent, 0.0f);
    std::vector<u32> p_sel(4 * a_max_sel, 0u), p_cnt(4, 0u), p_tie(4, 0u), p_err(4, 0u);
    launch_32(a_max_pools, 4u, 1u, [&]() {
        fwe_glm_indexer_score_pools(
            p_idx_q.data(), p_idx_w.data(), a_pooled_cache.data(),
            p_slots, p_pos, p_sc.data(),
            a_idx_heads, a_idx_dim, a_max_pools, a_max_pools, 4u
        );
    });
    launch_32(4u, 1u, 1u, [&]() {
        fwe_glm_indexer_topk_select(
            p_sc.data(), p_pos, p_sel.data(),
            p_cnt.data(), p_tie.data(), p_err.data(),
            a_budget, a_max_pools, a_max_sel, 4u
        );
    });
    launch_32(a_mla_heads, 4u, 1u, [&]() {
        fwe_glm_mla_attend(
            p_mla_q.data(), a_lat_cache.data(), p_slots, p_pos,
            p_sel.data(), p_cnt.data(), p_out.data(),
            a_mla_heads, a_latent, a_max_tok, a_max_sel, a_kq_scale, 4u
        );
    });
    write_vec(fout, p_cnt);
    write_vec(fout, p_tie);
    write_vec(fout, p_err);
    for (u32 c = 0; c < 4u; ++c) {
        if (p_cnt[c] > 0u && fwrite(p_sel.data() + c * a_max_sel, sizeof(u32), p_cnt[c], fout) != p_cnt[c]) return 15;
    }
    write_vec(fout, p_out);

    // Solo k=1 runs for the exact same 4 columns to verify GPU batch invariance directly.
    for (u32 c = 0; c < 4u; ++c) {
        u32 s1[1] = {p_slots[c]};
        u32 pos1[1] = {p_pos[c]};
        const u32 vis = glm_visible_kpools(pos1[0]);
        if (vis > 0u) {
            launch_32(vis, 1u, 1u, [&]() {
                fwe_glm_indexer_score_pools(
                    p_idx_q.data() + c * a_idx_heads * a_idx_dim,
                    p_idx_w.data() + c * a_idx_heads,
                    a_pooled_cache.data(), s1, pos1, sc_buf.data(),
                    a_idx_heads, a_idx_dim, a_max_pools, a_max_pools, 1u
                );
            });
        }
        launch_32(1u, 1u, 1u, [&]() {
            fwe_glm_indexer_topk_select(
                sc_buf.data(), pos1, sel_tok.data(),
                sel_cnt.data(), sel_tie.data(), sel_err.data(),
                a_budget, a_max_pools, a_max_sel, 1u
            );
        });
        launch_32(a_mla_heads, 1u, 1u, [&]() {
            fwe_glm_mla_attend(
                p_mla_q.data() + c * a_mla_heads * a_latent,
                a_lat_cache.data(), s1, pos1,
                sel_tok.data(), sel_cnt.data(), mla_out.data(),
                a_mla_heads, a_latent, a_max_tok, a_max_sel, a_kq_scale, 1u
            );
        });
        write_vec(fout, mla_out);
    }

    // 3. Suite B (production widths: latent=512, idx_dim=128, idx_heads=32, mla_heads=4, top_k=32, n=131)
    const u32 b_tok = 131u, b_pools = 32u, b_mh = 4u, b_lat = 512u, b_ih = 32u, b_id = 128u;
    const u32 b_bud = 8u, b_msel = 35u;
    u32 b_kq_bits = 0;
    if (fread(&b_kq_bits, sizeof(u32), 1, fin) != 1) return 16;
    const float b_kq_scale = fwe_uint_as_float(b_kq_bits);
    std::vector<float> b_ape(4 * b_id), b_lats(b_tok * b_lat), b_ks(b_tok * b_id), b_gs(b_tok * b_id);
    std::vector<float> b_iq(b_ih * b_id), b_iw(b_ih), b_mq(b_mh * b_lat);
    read_vec(fin, b_ape); read_vec(fin, b_lats); read_vec(fin, b_ks); read_vec(fin, b_gs);
    read_vec(fin, b_iq); read_vec(fin, b_iw); read_vec(fin, b_mq);
    std::vector<u16> b_lcache(b_tok * b_lat, 0u), b_ocache(8u * b_id, 0u), b_pcache(b_pools * b_id, 0u);
    for (u32 t = 0; t < b_tok; ++t) {
        u32 s1[1] = {0u};
        u32 p1[1] = {t};
        launch_32(b_lat / 32u, 1u, 1u, [&]() {
            fwe_glm_mla_latent_append_f16(
                b_lats.data() + t * b_lat, s1, p1, b_lcache.data(), b_lat, b_tok, 1u
            );
        });
        launch_32(b_id / 32u, 1u, 1u, [&]() {
            fwe_glm_indexer_cache_push_and_fold(
                b_ks.data() + t * b_id, b_gs.data() + t * b_id, b_ape.data(),
                s1, p1, b_ocache.data(), b_pcache.data(), b_id, b_pools, 1u
            );
        });
    }
    u32 bs1[1] = {0u}, bp1[1] = {b_tok - 1u};
    std::vector<float> b_sc(b_pools, 0.0f), b_out(b_mh * b_lat, 0.0f);
    std::vector<u32> b_sel(b_msel, 0u), b_cnt(1, 0u), b_tie(1, 0u), b_err(1, 0u);
    launch_32(b_pools, 1u, 1u, [&]() {
        fwe_glm_indexer_score_pools(
            b_iq.data(), b_iw.data(), b_pcache.data(),
            bs1, bp1, b_sc.data(), b_ih, b_id, b_pools, b_pools, 1u
        );
    });
    launch_32(1u, 1u, 1u, [&]() {
        fwe_glm_indexer_topk_select(
            b_sc.data(), bp1, b_sel.data(), b_cnt.data(), b_tie.data(), b_err.data(),
            b_bud, b_pools, b_msel, 1u
        );
    });
    launch_32(b_mh, 1u, 1u, [&]() {
        fwe_glm_mla_attend(
            b_mq.data(), b_lcache.data(), bs1, bp1, b_sel.data(), b_cnt.data(),
            b_out.data(), b_mh, b_lat, b_tok, b_msel, b_kq_scale, 1u
        );
    });
    write_vec(fout, b_sc);
    write_vec(fout, b_cnt);
    write_vec(fout, b_tie);
    write_vec(fout, b_err);
    if (b_cnt[0] > 0u && fwrite(b_sel.data(), sizeof(u32), b_cnt[0], fout) != b_cnt[0]) return 17;
    write_vec(fout, b_out);

    // 4. Suite C: topk_select synthetic ties, -0.0 == +0.0, NaN, and -inf (both <= budget & > budget & all -inf).
    {
        const float ninf = fwe_uint_as_float(0xff800000u);
        std::vector<float> c_sc(6 * 8, 0.0f);
        // Col 0: pos = 16 (4 pools + 1 tail), budget = 2 -> tie at 2.0 between pools 0 & 2 -> {0,1} + tail 16, cut_tied=1
        c_sc[0] = 2.0f; c_sc[1] = 3.0f; c_sc[2] = 2.0f; c_sc[3] = 1.0f;
        // Col 1: pos = 11 (3 pools, no tail), budget = 2 -> -0.0 vs +0.0 tie -> pools {0, 2}, cut_tied=1
        c_sc[8] = -0.0f; c_sc[9] = 0.0f; c_sc[10] = 1.0f;
        // Col 2: pos = 31 (8 pools), budget = 2 -> NaN at pools 5 & 7 -> error = 6 (5 + 1)
        c_sc[16 + 5] = fwe_uint_as_float(0x7fc00001u);
        c_sc[16 + 7] = fwe_uint_as_float(0x7fc00002u);
        // Col 3: pos = 11 (3 pools, no tail), -inf with eligible_count (1) <= pool_budget (2) -> pool 2 only
        c_sc[24 + 0] = ninf; c_sc[24 + 1] = ninf; c_sc[24 + 2] = 1.0f;
        // Col 4: pos = 20 (5 pools + 1 tail 20), -inf with eligible_count (3) > pool_budget (2) -> pools {3, 4} + tail 20
        c_sc[32 + 0] = ninf; c_sc[32 + 1] = 1.5f; c_sc[32 + 2] = ninf; c_sc[32 + 3] = 3.0f; c_sc[32 + 4] = 2.0f;
        // Col 5: pos = 11 (3 pools, no tail), all -inf -> 0 selected tokens
        c_sc[40 + 0] = ninf; c_sc[40 + 1] = ninf; c_sc[40 + 2] = ninf;
        u32 c_pos[6] = {16u, 11u, 31u, 11u, 20u, 11u};
        std::vector<u32> c_sel(6 * 11, 0u), c_cnt(6, 0u), c_tie(6, 0u), c_err(6, 0u);
        launch_32(6u, 1u, 1u, [&]() {
            fwe_glm_indexer_topk_select(
                c_sc.data(), c_pos, c_sel.data(), c_cnt.data(), c_tie.data(), c_err.data(),
                2u, 8u, 11u, 6u
            );
        });
        write_vec(fout, c_cnt);
        write_vec(fout, c_tie);
        write_vec(fout, c_err);
        write_vec(fout, c_sel);
    }

    // 5. Suite D: fallback branches (head_dim=160 > 128, latent=544 > 512, non-multiple-of-32 dim=48)
    // and MLA attend edge cases (n_sel==0, all -inf scores, causal tok > query_pos skip).
    {
        const u32 d_tok = 8u, d_pools = 2u, d_ih = 2u, d_id = 160u, d_mh = 2u, d_lat = 544u;
        u32 d_kq_bits = 0;
        if (fread(&d_kq_bits, sizeof(u32), 1, fin) != 1) return 20;
        const float d_kq_scale = fwe_uint_as_float(d_kq_bits);
        std::vector<float> d_ape(4 * d_id), d_lats(d_tok * d_lat), d_ks(d_tok * d_id), d_gs(d_tok * d_id);
        std::vector<float> d_iq(d_ih * d_id), d_iw(d_ih), d_mq(d_mh * d_lat);
        read_vec(fin, d_ape); read_vec(fin, d_lats); read_vec(fin, d_ks); read_vec(fin, d_gs);
        read_vec(fin, d_iq); read_vec(fin, d_iw); read_vec(fin, d_mq);

        std::vector<u16> d_lcache(d_tok * d_lat, 0u), d_ocache(8u * d_id, 0u), d_pcache(d_pools * d_id, 0u);
        for (u32 t = 0; t < d_tok; ++t) {
            u32 s1[1] = {0u}, p1[1] = {t};
            launch_32((d_lat + 31u) / 32u, 1u, 1u, [&]() {
                fwe_glm_mla_latent_append_f16(d_lats.data() + t * d_lat, s1, p1, d_lcache.data(), d_lat, d_tok, 1u);
            });
            launch_32((d_id + 31u) / 32u, 1u, 1u, [&]() {
                fwe_glm_indexer_cache_push_and_fold(
                    d_ks.data() + t * d_id, d_gs.data() + t * d_id, d_ape.data(),
                    s1, p1, d_ocache.data(), d_pcache.data(), d_id, d_pools, 1u
                );
            });
        }
        u32 ds1[1] = {0u}, dp1[1] = {d_tok - 1u};
        std::vector<float> d_sc(d_pools, 0.0f), d_out(d_mh * d_lat, 7.0f);
        u32 d_sel[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
        u32 d_cnt[1] = {8u};
        launch_32(d_pools, 1u, 1u, [&]() {
            fwe_glm_indexer_score_pools(
                d_iq.data(), d_iw.data(), d_pcache.data(), ds1, dp1, d_sc.data(),
                d_ih, d_id, d_pools, d_pools, 1u
            );
        });
        launch_32(d_mh, 1u, 1u, [&]() {
            fwe_glm_mla_attend(
                d_mq.data(), d_lcache.data(), ds1, dp1, d_sel, d_cnt, d_out.data(),
                d_mh, d_lat, d_tok, 8u, d_kq_scale, 1u
            );
        });
        write_vec(fout, d_sc);
        write_vec(fout, d_out);

        // Causal skip check: pass tokens [0..6] with query_pos = 2 (tokens 3,4,5 must be skipped).
        u32 dc_pos[1] = {2u}, dc_cnt[1] = {6u};
        std::vector<float> dc_out(d_mh * d_lat, 7.0f);
        launch_32(d_mh, 1u, 1u, [&]() {
            fwe_glm_mla_attend(
                d_mq.data(), d_lcache.data(), ds1, dc_pos, d_sel, dc_cnt, dc_out.data(),
                d_mh, d_lat, d_tok, 8u, d_kq_scale, 1u
            );
        });
        write_vec(fout, dc_out);

        // n_sel == 0 check (sentinel 7.0f must become exact +0.0f on both <=512 and >512 paths).
        u32 d0_cnt[1] = {0u};
        std::vector<float> d0_out(d_mh * d_lat, 7.0f);
        launch_32(d_mh, 1u, 1u, [&]() {
            fwe_glm_mla_attend(
                d_mq.data(), d_lcache.data(), ds1, dp1, d_sel, d0_cnt, d0_out.data(),
                d_mh, d_lat, d_tok, 8u, d_kq_scale, 1u
            );
        });
        write_vec(fout, d0_out);

        // All -inf score check inside fwe_glm_mla_attend (huge negative dot -> -inf score skipped -> exact +0.0f).
        std::vector<float> ninf_q(64, 0.0f);
        ninf_q[0] = -1.0e38f;
        std::vector<u16> ninf_kv(2 * 64, 0u);
        ninf_kv[0] = 0x7bffu; // +65504.0
        ninf_kv[64] = 0x7bffu;
        u32 ninf_sel[2] = {0u, 1u}, ninf_cnt[1] = {2u}, ninf_pos[1] = {1u};
        std::vector<float> ninf_out(64, 7.0f);
        launch_32(1u, 1u, 1u, [&]() {
            fwe_glm_mla_attend(
                ninf_q.data(), ninf_kv.data(), ds1, ninf_pos, ninf_sel, ninf_cnt, ninf_out.data(),
                1u, 64u, 2u, 2u, 1.0f, 1u
            );
        });
        write_vec(fout, ninf_out);

        // Non-multiple-of-32 width (dim = 48) through both score_pools and mla_attend general branches.
        const u32 d48_dim = 48u, d48_tok = 6u, d48_pools = 1u, d48_h = 2u;
        std::vector<u16> d48_lcache(d48_tok * d48_dim), d48_pcache(d48_pools * d48_dim);
        std::vector<float> d48_iq(d48_h * d48_dim), d48_iw(d48_h), d48_mq(d48_h * d48_dim);
        read_vec(fin, d48_lcache); read_vec(fin, d48_pcache);
        read_vec(fin, d48_iq); read_vec(fin, d48_iw); read_vec(fin, d48_mq);
        u32 p48[1] = {d48_tok - 1u}, sel48[6] = {0u, 1u, 2u, 3u, 4u, 5u}, cnt48[1] = {6u};
        std::vector<float> sc48(1, 0.0f), out48(d48_h * d48_dim, 7.0f);
        launch_32(1u, 1u, 1u, [&]() {
            fwe_glm_indexer_score_pools(
                d48_iq.data(), d48_iw.data(), d48_pcache.data(), ds1, p48, sc48.data(),
                d48_h, d48_dim, d48_pools, d48_pools, 1u
            );
        });
        launch_32(d48_h, 1u, 1u, [&]() {
            fwe_glm_mla_attend(
                d48_mq.data(), d48_lcache.data(), ds1, p48, sel48, cnt48, out48.data(),
                d48_h, d48_dim, d48_tok, 6u, d_kq_scale, 1u
            );
        });
        write_vec(fout, sc48);
        write_vec(fout, out48);
    }

    fclose(fin);
    fclose(fout);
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
                "fwe_glm_mla_idx_{label}_{}_{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            );
            let dir = std::env::temp_dir();
            let files = TempFiles {
                cpp: dir.join(format!("{tag}.cpp")),
                inp: dir.join(format!("{tag}.in")),
                out: dir.join(format!("{tag}.out")),
                bin: dir.join(&tag),
            };
            let asm_open = if label == "cuda" {
                "#define asm(...) (res = fwe_host_f16_to_f32(bits))\n"
            } else {
                ""
            };
            let asm_close = if label == "cuda" {
                "\n#undef asm\n"
            } else {
                ""
            };
            let full_source = format!(
                "{warp_emulator_stub}\n{vendor_extra}\n{asm_open}#line 1 \"{prelude_name}\"\n{prelude_src}{asm_close}\n#line 1 \"glm_mla_indexer.cu\"\n{}\n{driver_main}",
                GLM_MLA_INDEXER_UNIT.source()
            );
            std::fs::write(&files.cpp, full_source)
                .map_err(|e| format!("failed writing {label} mla/indexer C++: {e}"))?;
            std::fs::write(&files.inp, &payload)
                .map_err(|e| format!("failed writing {label} mla/indexer payload: {e}"))?;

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
                .map_err(|e| format!("failed spawning `c++` for {label} mla/indexer: {e}"))?;
            if !compile.status.success() {
                return Err(format!(
                    "`c++` failed compiling {label} mla/indexer ({}):\n{}",
                    compile.status,
                    String::from_utf8_lossy(&compile.stderr)
                ));
            }

            let run = Command::new(&files.bin)
                .arg(&files.inp)
                .arg(&files.out)
                .output()
                .map_err(|e| format!("failed executing {label} mla/indexer: {e}"))?;
            if !run.status.success() {
                return Err(format!(
                    "{label} mla/indexer exited with {}: {}",
                    run.status,
                    String::from_utf8_lossy(&run.stderr)
                ));
            }

            let out_bytes = std::fs::read(&files.out)
                .map_err(|e| format!("failed reading {label} mla/indexer output: {e}"))?;
            let mut cur = 0usize;

            // 1. Check RMSNorm and LayerNorm bit-for-bit.
            let got_rms512 = read_u32_vec(&out_bytes, &mut cur, norm_k * 512)?;
            let want_rms512_bits: Vec<u32> = want_rms512.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got_rms512, want_rms512_bits,
                "{label} rms_norm_mul mismatch"
            );

            let got_ln128 = read_u32_vec(&out_bytes, &mut cur, norm_k * 128)?;
            let want_ln128_bits: Vec<u32> = want_ln128.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got_ln128, want_ln128_bits,
                "{label} indexer_k_norm mismatch"
            );

            // 2. Check Suite A caches bit-for-bit.
            let got_a_lat = read_u16_vec(&out_bytes, &mut cur, a_latent_cache.len())?;
            let got_a_open = read_u16_vec(&out_bytes, &mut cur, a_open_cache.len())?;
            let got_a_pooled = read_u16_vec(&out_bytes, &mut cur, a_pooled_cache.len())?;
            assert_eq!(
                got_a_lat, a_latent_cache,
                "{label} Suite A latent_cache mismatch"
            );
            assert_eq!(
                got_a_open, a_open_cache,
                "{label} Suite A open_cache mismatch"
            );
            assert_eq!(
                got_a_pooled, a_pooled_cache,
                "{label} Suite A pooled_cache mismatch"
            );

            // Check ALL 11 boundary token counts bit-for-bit.
            for (bi, &n_tok) in boundary_lens.iter().enumerate() {
                let vis = visible_kpools(n_tok - 1);
                let got_sc = read_u32_vec(&out_bytes, &mut cur, vis)?;
                let want_sc: Vec<u32> = want_b_scores[bi].iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    got_sc, want_sc,
                    "{label} boundary n_tokens={n_tok} scores mismatch"
                );

                let got_cnt = read_u32(&out_bytes, &mut cur)?;
                let got_tie = read_u32(&out_bytes, &mut cur)?;
                let got_err = read_u32(&out_bytes, &mut cur)?;
                assert_eq!(
                    got_err, 0,
                    "{label} boundary n_tokens={n_tok} unexpected error"
                );
                assert_eq!(
                    got_cnt, want_b_cnt[bi],
                    "{label} boundary n_tokens={n_tok} count mismatch"
                );
                assert_eq!(
                    got_tie, want_b_tie[bi],
                    "{label} boundary n_tokens={n_tok} tie mismatch"
                );

                let got_sel = read_u32_vec(&out_bytes, &mut cur, got_cnt as usize)?;
                assert_eq!(
                    got_sel, want_b_sel[bi],
                    "{label} boundary n_tokens={n_tok} selected tokens mismatch"
                );

                let got_out = read_u32_vec(&out_bytes, &mut cur, a_mla_heads * a_latent)?;
                let want_out: Vec<u32> = want_b_out[bi].iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    got_out, want_out,
                    "{label} boundary n_tokens={n_tok} MLA output mismatch"
                );
            }

            // Check 4-column ColumnPlan [1, 4, 2049, 8195] vs Rust AND vs GPU solo k=1!
            let got_p_cnt = read_u32_vec(&out_bytes, &mut cur, 4)?;
            let got_p_tie = read_u32_vec(&out_bytes, &mut cur, 4)?;
            let got_p_err = read_u32_vec(&out_bytes, &mut cur, 4)?;
            assert_eq!(
                got_p_err,
                vec![0u32; 4],
                "{label} ColumnPlan error_out non-zero"
            );
            assert_eq!(
                got_p_cnt,
                want_plan_cnt.to_vec(),
                "{label} ColumnPlan counts mismatch"
            );
            assert_eq!(
                got_p_tie,
                want_plan_tie.to_vec(),
                "{label} ColumnPlan ties mismatch"
            );
            for c in 0..4 {
                let cnt = got_p_cnt[c] as usize;
                let got_sel = read_u32_vec(&out_bytes, &mut cur, cnt)?;
                assert_eq!(
                    got_sel,
                    want_plan_sel[c * a_max_sel..c * a_max_sel + cnt],
                    "{label} ColumnPlan col {c} selected tokens mismatch"
                );
            }
            let got_p_out = read_u32_vec(&out_bytes, &mut cur, 4 * a_mla_heads * a_latent)?;
            let want_p_out: Vec<u32> = want_plan_out.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got_p_out, want_p_out,
                "{label} ColumnPlan MLA output vs Rust mismatch"
            );
            for c in 0..4 {
                let got_solo = read_u32_vec(&out_bytes, &mut cur, a_mla_heads * a_latent)?;
                let col_dim = a_mla_heads * a_latent;
                assert_eq!(
                    got_solo,
                    got_p_out[c * col_dim..(c + 1) * col_dim],
                    "{label} ColumnPlan batch invariance violated at col {c}"
                );
            }

            // 3. Check Suite B (production widths latent=512, idx_dim=128) bit-for-bit.
            let got_b_sc = read_u32_vec(&out_bytes, &mut cur, b_pools)?;
            let want_b_sc: Vec<u32> = want_b_prod_scores.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got_b_sc, want_b_sc, "{label} Suite B scores mismatch");
            let got_b_cnt = read_u32(&out_bytes, &mut cur)?;
            let got_b_tie = read_u32(&out_bytes, &mut cur)?;
            let got_b_err = read_u32(&out_bytes, &mut cur)?;
            assert_eq!(got_b_err, 0, "{label} Suite B error_out non-zero");
            assert_eq!(
                got_b_cnt, want_b_prod_cnt[0],
                "{label} Suite B count mismatch"
            );
            assert_eq!(
                got_b_tie, want_b_prod_tie[0],
                "{label} Suite B tie mismatch"
            );
            let got_b_sel = read_u32_vec(&out_bytes, &mut cur, got_b_cnt as usize)?;
            assert_eq!(
                got_b_sel,
                want_b_prod_sel[..got_b_cnt as usize],
                "{label} Suite B selected tokens mismatch"
            );
            let got_b_out = read_u32_vec(&out_bytes, &mut cur, b_mla_heads * b_latent)?;
            let want_b_out_bits: Vec<u32> = want_b_prod_out.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got_b_out, want_b_out_bits,
                "{label} Suite B MLA output mismatch"
            );

            // 4. Check Suite C (synthetic ties, -0.0 == +0.0, NaN, and -inf paths).
            let got_c_cnt = read_u32_vec(&out_bytes, &mut cur, 6)?;
            let got_c_tie = read_u32_vec(&out_bytes, &mut cur, 6)?;
            let got_c_err = read_u32_vec(&out_bytes, &mut cur, 6)?;
            let got_c_sel = read_u32_vec(&out_bytes, &mut cur, 6 * 11)?;
            assert_eq!(
                got_c_cnt,
                vec![9, 8, 0, 4, 9, 0],
                "{label} Suite C counts mismatch"
            );
            assert_eq!(
                got_c_tie,
                vec![1, 1, 0, 0, 0, 0],
                "{label} Suite C tie flags mismatch"
            );
            assert_eq!(
                got_c_err,
                vec![0, 0, 6, 0, 0, 0],
                "{label} Suite C error flags mismatch"
            );
            assert_eq!(&got_c_sel[0..9], &[0, 1, 2, 3, 4, 5, 6, 7, 16]);
            assert_eq!(&got_c_sel[11..19], &[0, 1, 2, 3, 8, 9, 10, 11]);
            assert_eq!(&got_c_sel[33..37], &[8, 9, 10, 11]);
            assert_eq!(&got_c_sel[44..53], &[12, 13, 14, 15, 16, 17, 18, 19, 20]);

            // 5. Check Suite D (fallback branches >128 / >512 / dim=48, n_sel==0, all -inf, causal skip).
            let got_d_sc = read_u32_vec(&out_bytes, &mut cur, d_pools)?;
            let want_d_sc: Vec<u32> = want_d_scores.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got_d_sc, want_d_sc,
                "{label} Suite D head_dim=160 scores mismatch"
            );
            let got_d_out = read_u32_vec(&out_bytes, &mut cur, d_mla_heads * d_latent)?;
            let want_d_out_bits: Vec<u32> = want_d_out.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got_d_out, want_d_out_bits,
                "{label} Suite D latent=544 MLA output mismatch"
            );
            let got_dc_out = read_u32_vec(&out_bytes, &mut cur, d_mla_heads * d_latent)?;
            let want_dc_bits: Vec<u32> = want_d_causal.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got_dc_out, want_dc_bits,
                "{label} Suite D causal skip MLA output mismatch"
            );
            let got_d0_out = read_u32_vec(&out_bytes, &mut cur, d_mla_heads * d_latent)?;
            assert_eq!(
                got_d0_out,
                vec![0u32; d_mla_heads * d_latent],
                "{label} Suite D n_sel==0 must produce exact +0.0"
            );
            let got_ninf_out = read_u32_vec(&out_bytes, &mut cur, 64)?;
            assert_eq!(
                got_ninf_out,
                vec![0u32; 64],
                "{label} Suite D all -inf scores must produce exact +0.0"
            );
            let got_sc48 = read_u32(&out_bytes, &mut cur)?;
            assert_eq!(
                got_sc48,
                want_d48_score.to_bits(),
                "{label} Suite D head_dim=48 score mismatch"
            );
            let got_out48 = read_u32_vec(&out_bytes, &mut cur, d48_heads * d48_dim)?;
            let want_out48_bits: Vec<u32> = want_d48_out.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got_out48, want_out48_bits,
                "{label} Suite D latent=48 MLA output mismatch"
            );
            assert_eq!(
                cur,
                out_bytes.len(),
                "{label} trailing unread bytes in output"
            );
        }

        Ok(())
    }

    #[test]
    fn glm_moe_and_int8_tile_kernels_equal_rust_bit_for_bit_both_preludes() -> Result<(), String> {
        use fwe_core::ggml_quant::{IQ2XS_GRID, IQ3XXS_GRID};
        use fwe_core::ieee_int8_tile::{
            MoeActivationMode, MoeWeightLayout, mat_mul_q8_1_ieee_int8_tile,
            moe_gemv_q8_1_ieee_lane32,
        };
        use fwe_core::ieee_lane32::{IeeeDotWeight, q8_1_row_bytes, quantize_q8_1_row};
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        struct TempFiles {
            cpp: std::path::PathBuf,
            inp: std::path::PathBuf,
            out: std::path::PathBuf,
            bin: std::path::PathBuf,
        }
        impl Drop for TempFiles {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.cpp);
                let _ = std::fs::remove_file(&self.inp);
                let _ = std::fs::remove_file(&self.out);
                let _ = std::fs::remove_file(&self.bin);
            }
        }

        let pick_f16 = |rng: &mut SplitMix64, idx: usize| -> u16 {
            let r = (rng.next_u64() >> 32) as u32;
            let sign = if (r & 1) != 0 { 0x8000u16 } else { 0u16 };
            if idx.is_multiple_of(11) {
                let frac = 1u16 + (((r >> 1) % 1023) as u16);
                return sign | frac;
            }
            let exp = 9u16 + (((r >> 1) % 6) as u16);
            let frac = ((r >> 8) & 0x03ff) as u16;
            sign | (exp << 10) | frac
        };

        let gen_weights = |weight: IeeeDotWeight,
                           rows: usize,
                           in_dim: usize,
                           seed: u64|
         -> Result<Vec<u8>, String> {
            let qtype = weight.quant_type();
            let row_bytes = qtype.row_bytes(in_dim).map_err(|e| e.to_string())?;
            let bb = qtype.block_bytes();
            let mut buf = vec![0u8; row_bytes * rows];
            let mut rng = SplitMix64::new(seed);
            for (blk_idx, blk) in buf.chunks_exact_mut(bb).enumerate() {
                for b in blk.iter_mut() {
                    *b = (rng.next_u64() & 0xff) as u8;
                }
                let d = pick_f16(&mut rng, blk_idx);
                let dmin = pick_f16(&mut rng, blk_idx + 3);
                match weight {
                    IeeeDotWeight::Q8_0
                    | IeeeDotWeight::Iq2Xs
                    | IeeeDotWeight::Iq3Xxs
                    | IeeeDotWeight::Iq4Xs => {
                        blk[0..2].copy_from_slice(&d.to_le_bytes());
                    }
                    IeeeDotWeight::Q2K => {
                        blk[80..82].copy_from_slice(&(d & 0x7fff).to_le_bytes());
                        blk[82..84].copy_from_slice(&(dmin & 0x7fff).to_le_bytes());
                    }
                    IeeeDotWeight::Q3K => {
                        blk[108..110].copy_from_slice(&d.to_le_bytes());
                    }
                    IeeeDotWeight::Q4K | IeeeDotWeight::Q5K => {
                        blk[0..2].copy_from_slice(&(d & 0x7fff).to_le_bytes());
                        blk[2..4].copy_from_slice(&(dmin & 0x7fff).to_le_bytes());
                    }
                    IeeeDotWeight::Q6K => {
                        blk[208..210].copy_from_slice(&d.to_le_bytes());
                    }
                }
            }
            Ok(buf)
        };

        const IN_DIM: usize = 512;
        const OUT_DIM: usize = 19;
        const TILE_COLS: [usize; 3] = [9, 33, 65];
        const MAX_TILE_COLS: usize = 65;
        const MOE_SLOTS: usize = 6;
        const MOE_N_COLS: usize = 3;
        const MOE_TOP_K: usize = 2;
        const MOE_PAIRS: usize = MOE_N_COLS * MOE_TOP_K;
        const MOE_SLOT_INDICES: [u32; MOE_PAIRS] = [5, 2, 0, 5, 3, 1];
        const MOE_TENSOR_OFFSET: usize = 256;

        let y_row_bytes = q8_1_row_bytes(IN_DIM).map_err(|e| e.to_string())?;
        let mut act_rng = SplitMix64::new(0x2026_1230_55AA_9911);
        let mut y_tile = vec![0u8; MAX_TILE_COLS * y_row_bytes];
        for col in 0..MAX_TILE_COLS {
            let mut x = vec![0.0_f32; IN_DIM];
            for (i, slot) in x.iter_mut().enumerate() {
                let r = ((act_rng.next_u64() & 0xffff) as i32 - 32768) as f32 * (1.0 / 16384.0);
                *slot = if i.is_multiple_of(89) { r * 12.0 } else { r };
            }
            quantize_q8_1_row(&x, &mut y_tile[col * y_row_bytes..(col + 1) * y_row_bytes])
                .map_err(|e| e.to_string())?;
        }

        // Format order matching the C++ driver switch (`0..9`):
        let formats: [IeeeDotWeight; 9] = [
            IeeeDotWeight::Q8_0,
            IeeeDotWeight::Q4K,
            IeeeDotWeight::Q5K,
            IeeeDotWeight::Q6K,
            IeeeDotWeight::Q2K,
            IeeeDotWeight::Q3K,
            IeeeDotWeight::Iq2Xs,
            IeeeDotWeight::Iq3Xxs,
            IeeeDotWeight::Iq4Xs,
        ];

        // Serialize binary fixture and compute Rust reference outputs.
        let mut payload: Vec<u8> = Vec::new();
        for &g in &IQ2XS_GRID {
            payload.extend_from_slice(&g.to_le_bytes());
        }
        for &g in &IQ3XXS_GRID {
            payload.extend_from_slice(&g.to_le_bytes());
        }
        payload.extend_from_slice(&y_tile);
        for &idx in &MOE_SLOT_INDICES {
            payload.extend_from_slice(&idx.to_le_bytes());
        }

        let mut expected_bits: Vec<(String, Vec<u32>)> = Vec::new();
        for (fi, &weight) in formats.iter().enumerate() {
            let w_tile = gen_weights(weight, OUT_DIM, IN_DIM, 0x1000_0000 + fi as u64)?;
            let row_bytes = weight
                .quant_type()
                .row_bytes(IN_DIM)
                .map_err(|e| e.to_string())?;
            let mat_bytes = row_bytes * OUT_DIM;
            let slot_stride = (MOE_TENSOR_OFFSET + mat_bytes).next_multiple_of(4096);
            let layout = MoeWeightLayout::bank_slots(
                weight,
                IN_DIM,
                OUT_DIM,
                slot_stride,
                MOE_TENSOR_OFFSET,
                MOE_SLOTS,
            )
            .map_err(|e| e.to_string())?;
            let raw_experts =
                gen_weights(weight, OUT_DIM * MOE_SLOTS, IN_DIM, 0x2000_0000 + fi as u64)?;
            let mut bank_region = vec![0xA5u8; layout.required_bytes()];
            for s in 0..MOE_SLOTS {
                let dst = s * slot_stride + MOE_TENSOR_OFFSET;
                let src = s * mat_bytes;
                bank_region[dst..dst + mat_bytes]
                    .copy_from_slice(&raw_experts[src..src + mat_bytes]);
            }

            payload.extend_from_slice(&(w_tile.len() as u64).to_le_bytes());
            payload.extend_from_slice(&w_tile);
            payload.extend_from_slice(&(slot_stride as u64).to_le_bytes());
            payload.extend_from_slice(&(bank_region.len() as u64).to_le_bytes());
            payload.extend_from_slice(&bank_region);

            for &n_cols in &TILE_COLS {
                let mut ref_out = vec![0.0_f32; n_cols * OUT_DIM];
                mat_mul_q8_1_ieee_int8_tile(
                    weight,
                    &w_tile,
                    &y_tile[..n_cols * y_row_bytes],
                    IN_DIM,
                    OUT_DIM,
                    n_cols,
                    &mut ref_out,
                )
                .map_err(|e| e.to_string())?;
                expected_bits.push((
                    format!("tile {weight:?} n_cols={n_cols}"),
                    ref_out.iter().map(|v| v.to_bits()).collect(),
                ));
            }

            for mode in [
                MoeActivationMode::SharedPerColumn,
                MoeActivationMode::PerRoutedSlot,
            ] {
                let act_rows = match mode {
                    MoeActivationMode::SharedPerColumn => MOE_N_COLS,
                    MoeActivationMode::PerRoutedSlot => MOE_PAIRS,
                };
                let mut ref_out = vec![0.0_f32; MOE_PAIRS * OUT_DIM];
                moe_gemv_q8_1_ieee_lane32(
                    layout,
                    &bank_region,
                    &MOE_SLOT_INDICES,
                    &y_tile[..act_rows * y_row_bytes],
                    MOE_N_COLS,
                    MOE_TOP_K,
                    mode,
                    &mut ref_out,
                )
                .map_err(|e| e.to_string())?;
                expected_bits.push((
                    format!("moe {weight:?} mode={mode:?}"),
                    ref_out.iter().map(|v| v.to_bits()).collect(),
                ));
            }
        }

        let cta_emulator_stub = r#"
#include <atomic>
#include <barrier>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <math.h>
#include <thread>
#include <vector>

#define __global__
#define __launch_bounds__(...)
#define __device__
#define __shared__ static
#define __constant__
#if defined(__clang__)
#define __forceinline__ inline __attribute__((always_inline))
#else
#define __forceinline__ inline
#endif
#define __restrict__

struct dim3 { unsigned int x, y, z; };
static dim3 blockIdx = {0, 0, 0};
static dim3 blockDim = {32, 8, 1};
static thread_local dim3 threadIdx = {0, 0, 0};
struct alignas(16) float4 { float x, y, z, w; };

static std::atomic<int> g_active_threads{256};
static std::barrier<> g_bar_256(256);
static std::barrier<> g_bar_128(128);
static std::barrier<> g_warp_sync[8] = {
    std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32),
    std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32)
};
static uint32_t g_shfl_bits[8][32];

inline void __syncthreads() {
    if (g_active_threads.load(std::memory_order_relaxed) == 256) {
        g_bar_256.arrive_and_wait();
    } else {
        g_bar_128.arrive_and_wait();
    }
}

inline unsigned int atomicAdd(unsigned int* addr, unsigned int val) {
    return std::atomic_ref<unsigned int>(*addr).fetch_add(val, std::memory_order_relaxed);
}

template <typename MaskT, typename T>
inline T __shfl_sync(MaskT, T val, int src_lane, int width = 32) {
    uint32_t raw = 0;
    std::memcpy(&raw, &val, sizeof(T));
    const unsigned int lin = threadIdx.y * blockDim.x + threadIdx.x;
    const unsigned int w = lin >> 5u;
    const unsigned int lane = lin & 31u;
    g_shfl_bits[w][lane] = raw;
    g_warp_sync[w].arrive_and_wait();
    const unsigned int base = lane & ~(unsigned int)(width - 1);
    const uint32_t out_raw = g_shfl_bits[w][base | ((unsigned int)src_lane & (unsigned int)(width - 1))];
    g_warp_sync[w].arrive_and_wait();
    T out{};
    std::memcpy(&out, &out_raw, sizeof(T));
    return out;
}

template <typename MaskT, typename T>
inline T __shfl_down_sync(MaskT, T val, unsigned int delta, int width = 32) {
    uint32_t raw = 0;
    std::memcpy(&raw, &val, sizeof(T));
    const unsigned int lin = threadIdx.y * blockDim.x + threadIdx.x;
    const unsigned int w = lin >> 5u;
    const unsigned int lane = lin & 31u;
    g_shfl_bits[w][lane] = raw;
    g_warp_sync[w].arrive_and_wait();
    const unsigned int sub = lane & (unsigned int)(width - 1);
    const unsigned int src = (sub + delta < (unsigned int)width) ? (lane + delta) : lane;
    const uint32_t out_raw = g_shfl_bits[w][src];
    g_warp_sync[w].arrive_and_wait();
    T out{};
    std::memcpy(&out, &out_raw, sizeof(T));
    return out;
}

template <typename MaskT, typename T>
inline T __shfl_xor_sync(MaskT, T val, int lane_mask, int width = 32) {
    uint32_t raw = 0;
    std::memcpy(&raw, &val, sizeof(T));
    const unsigned int lin = threadIdx.y * blockDim.x + threadIdx.x;
    const unsigned int w = lin >> 5u;
    const unsigned int lane = lin & 31u;
    g_shfl_bits[w][lane] = raw;
    g_warp_sync[w].arrive_and_wait();
    const unsigned int partner = lane ^ ((unsigned int)lane_mask & (unsigned int)(width - 1));
    const uint32_t out_raw = g_shfl_bits[w][partner];
    g_warp_sync[w].arrive_and_wait();
    T out{};
    std::memcpy(&out, &out_raw, sizeof(T));
    return out;
}

template <typename MaskT>
inline unsigned long long __ballot_sync(MaskT, int pred) { return pred ? 1ull : 0ull; }
"#;

        let driver_main = r#"
static std::barrier<> g_cta_start(257);
static std::barrier<> g_cta_done(257);
static std::function<void()> g_cta_fn;
static std::atomic<bool> g_pool_stop{false};

template <typename Fn>
static void launch_grid_32x(u32 gx, u32 gy, u32 bdy, Fn&& fn) {
    blockDim = {32u, bdy, 1u};
    g_active_threads.store((int)(32u * bdy), std::memory_order_relaxed);
    for (u32 by = 0; by < gy; ++by) {
        for (u32 bx = 0; bx < gx; ++bx) {
            blockIdx = {bx, by, 0u};
            g_cta_fn = fn;
            g_cta_start.arrive_and_wait();
            g_cta_done.arrive_and_wait();
        }
    }
}

static bool read_exact(FILE* fp, void* dst, size_t n) {
    return n == 0 || std::fread(dst, 1, n, fp) == n;
}

static void write_f32_bits(FILE* fp, const std::vector<float>& v) {
    for (float x : v) {
        const u32 bits = fwe_float_as_uint(x);
        std::fwrite(&bits, sizeof(u32), 1, fp);
    }
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    FILE* fin = std::fopen(argv[1], "rb");
    FILE* fout = std::fopen(argv[2], "wb");
    if (!fin || !fout) return 3;

    const u32 IN_DIM = 512u;
    const u32 OUT_DIM = 19u;
    const u32 TILE_COLS[3] = {9u, 33u, 65u};
    const u32 MAX_TILE_COLS = 65u;
    const u32 MOE_N_COLS = 3u;
    const u32 MOE_TOP_K = 2u;
    const u32 MOE_PAIRS = 6u;
    const u32 MOE_TENSOR_OFFSET = 256u;
    const size_t y_row_bytes = (size_t)(IN_DIM / 32u) * 36ull;

    std::vector<u64> iq2_grid(512);
    std::vector<u32> iq3_grid(256);
    std::vector<u8> y_tile(MAX_TILE_COLS * y_row_bytes);
    std::vector<u32> slot_indices(MOE_PAIRS);
    if (!read_exact(fin, iq2_grid.data(), iq2_grid.size() * sizeof(u64))) return 4;
    if (!read_exact(fin, iq3_grid.data(), iq3_grid.size() * sizeof(u32))) return 5;
    if (!read_exact(fin, y_tile.data(), y_tile.size())) return 6;
    if (!read_exact(fin, slot_indices.data(), slot_indices.size() * sizeof(u32))) return 7;

    std::thread pool[256];
    for (u32 tid = 0; tid < 256u; ++tid) {
        pool[tid] = std::thread([tid]() {
            threadIdx = {tid % 32u, tid / 32u, 0u};
            for (;;) {
                g_cta_start.arrive_and_wait();
                if (g_pool_stop.load(std::memory_order_relaxed)) break;
                if (tid < (u32)g_active_threads.load(std::memory_order_relaxed)) {
                    g_cta_fn();
                }
                g_cta_done.arrive_and_wait();
            }
        });
    }

    for (int fi = 0; fi < 9; ++fi) {
        u64 w_tile_len = 0, slot_stride = 0, bank_len = 0;
        if (!read_exact(fin, &w_tile_len, sizeof(u64))) return 10;
        std::vector<u8> w_tile((size_t)w_tile_len);
        if (!read_exact(fin, w_tile.data(), w_tile.size())) return 11;
        if (!read_exact(fin, &slot_stride, sizeof(u64))) return 12;
        if (!read_exact(fin, &bank_len, sizeof(u64))) return 13;
        std::vector<u8> bank_region((size_t)bank_len);
        if (!read_exact(fin, bank_region.data(), bank_region.size())) return 14;

        for (int ci = 0; ci < 3; ++ci) {
            const u32 n_cols = TILE_COLS[ci];
            std::vector<float> out(n_cols * OUT_DIM, -999.0f);
            const u32 gx = (OUT_DIM + 63u) / 64u;
            const u32 gy = (n_cols + 63u) / 64u;
            launch_grid_32x(gx, gy, 8u, [&]() {
                switch (fi) {
                    case 0: fwe_glm_int8_tile_q8_0(w_tile.data(), y_tile.data(), out.data(), IN_DIM, OUT_DIM, n_cols); break;
                    case 1: fwe_glm_int8_tile_q4_k(w_tile.data(), y_tile.data(), out.data(), IN_DIM, OUT_DIM, n_cols); break;
                    case 2: fwe_glm_int8_tile_q5_k(w_tile.data(), y_tile.data(), out.data(), IN_DIM, OUT_DIM, n_cols); break;
                    case 3: fwe_glm_int8_tile_q6_k(w_tile.data(), y_tile.data(), out.data(), IN_DIM, OUT_DIM, n_cols); break;
                    case 4: fwe_glm_int8_tile_q2_k(w_tile.data(), y_tile.data(), out.data(), IN_DIM, OUT_DIM, n_cols); break;
                    case 5: fwe_glm_int8_tile_q3_k(w_tile.data(), y_tile.data(), out.data(), IN_DIM, OUT_DIM, n_cols); break;
                    case 6: fwe_glm_int8_tile_iq2_xs(w_tile.data(), iq2_grid.data(), y_tile.data(), out.data(), IN_DIM, OUT_DIM, n_cols); break;
                    case 7: fwe_glm_int8_tile_iq3_xxs(w_tile.data(), iq3_grid.data(), y_tile.data(), out.data(), IN_DIM, OUT_DIM, n_cols); break;
                    case 8: fwe_glm_int8_tile_iq4_xs(w_tile.data(), y_tile.data(), out.data(), IN_DIM, OUT_DIM, n_cols); break;
                    default: break;
                }
            });
            write_f32_bits(fout, out);
        }

        const u8* moe_base = bank_region.data() + MOE_TENSOR_OFFSET;
        for (u32 act_per_slot = 0u; act_per_slot <= 1u; ++act_per_slot) {
            std::vector<float> out(MOE_PAIRS * OUT_DIM, -999.0f);
            const u32 gx = (OUT_DIM + 3u) / 4u;
            const u32 gy = MOE_PAIRS;
            launch_grid_32x(gx, gy, 4u, [&]() {
                switch (fi) {
                    case 0: fwe_glm_moe_gemv_q8_0(moe_base, slot_indices.data(), y_tile.data(), out.data(), slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K, act_per_slot); break;
                    case 1: fwe_glm_moe_gemv_q4_k(moe_base, slot_indices.data(), y_tile.data(), out.data(), slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K, act_per_slot); break;
                    case 2: fwe_glm_moe_gemv_q5_k(moe_base, slot_indices.data(), y_tile.data(), out.data(), slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K, act_per_slot); break;
                    case 3: fwe_glm_moe_gemv_q6_k(moe_base, slot_indices.data(), y_tile.data(), out.data(), slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K, act_per_slot); break;
                    case 4: fwe_glm_moe_gemv_q2_k(moe_base, slot_indices.data(), y_tile.data(), out.data(), slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K, act_per_slot); break;
                    case 5: fwe_glm_moe_gemv_q3_k(moe_base, slot_indices.data(), y_tile.data(), out.data(), slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K, act_per_slot); break;
                    case 6: fwe_glm_moe_gemv_iq2_xs(moe_base, iq2_grid.data(), slot_indices.data(), y_tile.data(), out.data(), slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K, act_per_slot); break;
                    case 7: fwe_glm_moe_gemv_iq3_xxs(moe_base, iq3_grid.data(), slot_indices.data(), y_tile.data(), out.data(), slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K, act_per_slot); break;
                    case 8: fwe_glm_moe_gemv_iq4_xs(moe_base, slot_indices.data(), y_tile.data(), out.data(), slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K, act_per_slot); break;
                    default: break;
                }
            });
            write_f32_bits(fout, out);
        }

        // Batch-invariance check directly on the device kernel: launch a single routed pair
        // (`n_cols = 1, top_k = 1`) for `(col = 2, slot = 1)` (pair 5) in SharedPerColumn mode
        // and verify bit-for-bit equality against the batched run inside the driver.
        {
            const u32 single_slot = slot_indices[5];
            std::vector<float> out_single(OUT_DIM, -999.0f);
            std::vector<float> out_batch_ref(MOE_PAIRS * OUT_DIM, -999.0f);
            const u32 gx = (OUT_DIM + 3u) / 4u;
            const u8* y_col2 = y_tile.data() + 2ull * y_row_bytes;
            launch_grid_32x(gx, 1u, 4u, [&]() {
                switch (fi) {
                    case 0: fwe_glm_moe_gemv_q8_0(moe_base, &single_slot, y_col2, out_single.data(), slot_stride, IN_DIM, OUT_DIM, 1u, 1u, 0u); break;
                    case 1: fwe_glm_moe_gemv_q4_k(moe_base, &single_slot, y_col2, out_single.data(), slot_stride, IN_DIM, OUT_DIM, 1u, 1u, 0u); break;
                    case 2: fwe_glm_moe_gemv_q5_k(moe_base, &single_slot, y_col2, out_single.data(), slot_stride, IN_DIM, OUT_DIM, 1u, 1u, 0u); break;
                    case 3: fwe_glm_moe_gemv_q6_k(moe_base, &single_slot, y_col2, out_single.data(), slot_stride, IN_DIM, OUT_DIM, 1u, 1u, 0u); break;
                    case 4: fwe_glm_moe_gemv_q2_k(moe_base, &single_slot, y_col2, out_single.data(), slot_stride, IN_DIM, OUT_DIM, 1u, 1u, 0u); break;
                    case 5: fwe_glm_moe_gemv_q3_k(moe_base, &single_slot, y_col2, out_single.data(), slot_stride, IN_DIM, OUT_DIM, 1u, 1u, 0u); break;
                    case 6: fwe_glm_moe_gemv_iq2_xs(moe_base, iq2_grid.data(), &single_slot, y_col2, out_single.data(), slot_stride, IN_DIM, OUT_DIM, 1u, 1u, 0u); break;
                    case 7: fwe_glm_moe_gemv_iq3_xxs(moe_base, iq3_grid.data(), &single_slot, y_col2, out_single.data(), slot_stride, IN_DIM, OUT_DIM, 1u, 1u, 0u); break;
                    case 8: fwe_glm_moe_gemv_iq4_xs(moe_base, &single_slot, y_col2, out_single.data(), slot_stride, IN_DIM, OUT_DIM, 1u, 1u, 0u); break;
                    default: break;
                }
            });
            launch_grid_32x(gx, MOE_PAIRS, 4u, [&]() {
                switch (fi) {
                    case 0: fwe_glm_moe_gemv_q8_0(moe_base, slot_indices.data(), y_tile.data(), out_batch_ref.data(), slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K, 0u); break;
                    case 1: fwe_glm_moe_gemv_q4_k(moe_base, slot_indices.data(), y_tile.data(), out_batch_ref.data(), slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K, 0u); break;
                    case 2: fwe_glm_moe_gemv_q5_k(moe_base, slot_indices.data(), y_tile.data(), out_batch_ref.data(), slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K, 0u); break;
                    case 3: fwe_glm_moe_gemv_q6_k(moe_base, slot_indices.data(), y_tile.data(), out_batch_ref.data(), slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K, 0u); break;
                    case 4: fwe_glm_moe_gemv_q2_k(moe_base, slot_indices.data(), y_tile.data(), out_batch_ref.data(), slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K, 0u); break;
                    case 5: fwe_glm_moe_gemv_q3_k(moe_base, slot_indices.data(), y_tile.data(), out_batch_ref.data(), slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K, 0u); break;
                    case 6: fwe_glm_moe_gemv_iq2_xs(moe_base, iq2_grid.data(), slot_indices.data(), y_tile.data(), out_batch_ref.data(), slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K, 0u); break;
                    case 7: fwe_glm_moe_gemv_iq3_xxs(moe_base, iq3_grid.data(), slot_indices.data(), y_tile.data(), out_batch_ref.data(), slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K, 0u); break;
                    case 8: fwe_glm_moe_gemv_iq4_xs(moe_base, slot_indices.data(), y_tile.data(), out_batch_ref.data(), slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K, 0u); break;
                    default: break;
                }
            });
            for (u32 r = 0u; r < OUT_DIM; ++r) {
                if (fwe_float_as_uint(out_single[r]) != fwe_float_as_uint(out_batch_ref[5u * OUT_DIM + r])) {
                    return 30 + fi;
                }
            }
        }
    }

    g_pool_stop.store(true, std::memory_order_relaxed);
    g_cta_start.arrive_and_wait();
    for (auto& th : pool) th.join();
    std::fclose(fin);
    std::fclose(fout);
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
                "fwe_moe_tile_{label}_{}_{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            );
            let dir = std::env::temp_dir();
            let files = TempFiles {
                cpp: dir.join(format!("{tag}.cpp")),
                inp: dir.join(format!("{tag}.in")),
                out: dir.join(format!("{tag}.out")),
                bin: dir.join(&tag),
            };
            let full_source = format!(
                "{cta_emulator_stub}\n{vendor_extra}\n#line 1 \"{prelude_name}\"\n{prelude_src}\n#line 1 \"glm_moe_tile.cu\"\n{}\n{driver_main}",
                GLM_MOE_TILE_UNIT.source()
            );
            std::fs::write(&files.cpp, full_source)
                .map_err(|e| format!("failed writing {label} moe/tile emulator C++: {e}"))?;
            std::fs::write(&files.inp, &payload)
                .map_err(|e| format!("failed writing {label} moe/tile fixture input: {e}"))?;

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
                .map_err(|e| format!("failed spawning `c++` for {label} moe/tile emulator: {e}"))?;
            if !compile.status.success() {
                return Err(format!(
                    "`c++` failed compiling {label} moe/tile emulator ({}):\n{}",
                    compile.status,
                    String::from_utf8_lossy(&compile.stderr)
                ));
            }

            let run = Command::new(&files.bin)
                .arg(&files.inp)
                .arg(&files.out)
                .output()
                .map_err(|e| format!("failed running {label} moe/tile emulator: {e}"))?;
            if !run.status.success() {
                return Err(format!(
                    "{label} moe/tile emulator exited with {}: {}",
                    run.status,
                    String::from_utf8_lossy(&run.stderr)
                ));
            }

            let out_bytes = std::fs::read(&files.out)
                .map_err(|e| format!("failed reading {label} moe/tile emulator output: {e}"))?;
            let mut offset = 0usize;
            for (desc, want) in &expected_bits {
                let need = want.len() * 4;
                if offset + need > out_bytes.len() {
                    return Err(format!(
                        "{label} output truncated at {desc}: need {} bytes at {offset}, total {}",
                        need,
                        out_bytes.len()
                    ));
                }
                for (i, &w_bits) in want.iter().enumerate() {
                    let b = &out_bytes[offset + 4 * i..offset + 4 * i + 4];
                    let got_bits = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    assert_eq!(
                        got_bits, w_bits,
                        "{label} prelude mismatch in {desc} elem {i}: got=0x{got_bits:08x} want=0x{w_bits:08x}"
                    );
                }
                offset += need;
            }
            assert_eq!(
                offset,
                out_bytes.len(),
                "{label} output had unexpected trailing bytes"
            );
        }
        Ok(())
    }

    #[test]
    fn glm_fused_multi_head_and_bucketed_kernels_bit_exact_both_preludes() -> Result<(), String> {
        use fwe_core::ggml_quant::{IQ2XS_GRID, IQ3XXS_GRID, write_block_scale_headers};
        use fwe_core::glm5::{HC_MIX, HC_STREAMS};
        use fwe_core::ieee_glm5_ops::{
            ieee_hc_coefficients, ieee_hc_collapse, ieee_hc_combine, ieee_rms_norm_unweighted,
            ieee_rms_norm_weighted, ieee_swiglu_clamp,
        };
        use fwe_core::ieee_int8_tile::{
            MoeActivationMode, MoeWeightLayout, mat_mul_q8_1_ieee_int8_tile,
            moe_gemv_q8_1_ieee_lane32,
        };
        use fwe_core::ieee_lane32::{
            IeeeDotWeight, q8_1_row_bytes, quantize_q8_1_row, vec_dot_ieee_lane32,
        };
        use fwe_core::ieee_mla_indexer::{
            DsaColumnSlot, ieee_indexer_k_norm, ieee_indexer_topk_select, ieee_mla_attend,
            ieee_mla_rms_norm_mul,
        };
        use fwe_core::quant::f32_to_f16;
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        struct TempFiles {
            cpp: std::path::PathBuf,
            inp: std::path::PathBuf,
            out: std::path::PathBuf,
            bin: std::path::PathBuf,
        }
        impl Drop for TempFiles {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.cpp);
                let _ = std::fs::remove_file(&self.inp);
                let _ = std::fs::remove_file(&self.out);
                let _ = std::fs::remove_file(&self.bin);
            }
        }

        let mut rng = SplitMix64::new(0x2026_1231_beef_cafe);
        let mut next_f32 = |scale: f32| -> f32 {
            let r = rng.next_u64();
            let unit = ((r >> 40) as f32) * (1.0_f32 / ((1u64 << 24) as f32));
            (unit * 2.0_f32 - 1.0_f32) * scale
        };

        // ---- Fixture A: glm_small fused Q8_1 kernels ----
        const SM_COLS: usize = 3;
        const SM_N: usize = 4160;
        const SM_HID: usize = 64;
        const RMS_EPS: f32 = 1e-5;
        const HC_EPS: f32 = 1e-6;
        const SINKHORN_ITERS: u32 = 20;
        const SWIGLU_LIMIT: f32 = 10.0;
        let sm_x: Vec<f32> = (0..SM_COLS * SM_N).map(|_| next_f32(5.0)).collect();
        let sm_w: Vec<f32> = (0..SM_N).map(|_| 0.7 + next_f32(0.4)).collect();
        let mut sm_gate: Vec<f32> = (0..SM_COLS * SM_N).map(|_| next_f32(18.0)).collect();
        let mut sm_up: Vec<f32> = (0..SM_COLS * SM_N).map(|_| next_f32(18.0)).collect();
        sm_gate[3] = f32::from_bits(0x7fc0_0005); // NaN in col 0 block 0
        sm_up[0] = -25.0;
        sm_gate[1] = 25.0;
        let hc_streams: Vec<f32> = (0..SM_COLS * HC_STREAMS * SM_HID)
            .map(|_| next_f32(2.0))
            .collect();
        let hc_mixes: Vec<f32> = (0..SM_COLS * HC_MIX).map(|_| next_f32(2.5)).collect();
        let hc_scale = [0.25_f32, 0.35, 0.45];
        let hc_base: [f32; HC_MIX] = core::array::from_fn(|_| next_f32(0.5));

        let sm_y_row = q8_1_row_bytes(SM_N).map_err(|e| e.to_string())?;
        let hid_y_row = q8_1_row_bytes(SM_HID).map_err(|e| e.to_string())?;
        let mut want_rms_w_f32 = vec![0.0_f32; SM_COLS * SM_N];
        let mut want_rms_w_y = vec![0u8; SM_COLS * sm_y_row];
        let mut want_rms_u_y = vec![0u8; SM_COLS * sm_y_row];
        let mut want_hc_post = vec![0.0_f32; SM_COLS * HC_STREAMS];
        let mut want_hc_comb = vec![0.0_f32; SM_COLS * HC_STREAMS * HC_STREAMS];
        let mut want_hc_norm = vec![0.0_f32; SM_COLS * SM_HID];
        let mut want_hc_y = vec![0u8; SM_COLS * hid_y_row];
        let mut want_sw_y = vec![0u8; SM_COLS * sm_y_row];
        for c in 0..SM_COLS {
            let mut rms_u = vec![0.0_f32; SM_N];
            ieee_rms_norm_unweighted(&sm_x[c * SM_N..(c + 1) * SM_N], RMS_EPS, &mut rms_u)
                .map_err(|e| e.to_string())?;
            ieee_rms_norm_weighted(
                &sm_x[c * SM_N..(c + 1) * SM_N],
                &sm_w,
                RMS_EPS,
                &mut want_rms_w_f32[c * SM_N..(c + 1) * SM_N],
            )
            .map_err(|e| e.to_string())?;
            quantize_q8_1_row(
                &want_rms_w_f32[c * SM_N..(c + 1) * SM_N],
                &mut want_rms_w_y[c * sm_y_row..(c + 1) * sm_y_row],
            )
            .map_err(|e| e.to_string())?;
            quantize_q8_1_row(&rms_u, &mut want_rms_u_y[c * sm_y_row..(c + 1) * sm_y_row])
                .map_err(|e| e.to_string())?;

            let mut m_arr = [0.0_f32; HC_MIX];
            m_arr.copy_from_slice(&hc_mixes[c * HC_MIX..(c + 1) * HC_MIX]);
            let coeffs = ieee_hc_coefficients(&m_arr, &hc_scale, &hc_base, HC_EPS, SINKHORN_ITERS)
                .map_err(|e| e.to_string())?;
            want_hc_post[c * HC_STREAMS..(c + 1) * HC_STREAMS].copy_from_slice(coeffs.post());
            for s in 0..HC_STREAMS {
                for d in 0..HC_STREAMS {
                    want_hc_comb[c * HC_STREAMS * HC_STREAMS + s * HC_STREAMS + d] =
                        coeffs.comb()[s][d];
                }
            }
            let mut col_buf = vec![0.0_f32; SM_HID];
            ieee_hc_collapse(
                &hc_streams[c * HC_STREAMS * SM_HID..(c + 1) * HC_STREAMS * SM_HID],
                coeffs.pre(),
                &mut col_buf,
            )
            .map_err(|e| e.to_string())?;
            ieee_rms_norm_weighted(
                &col_buf,
                &sm_w[..SM_HID],
                RMS_EPS,
                &mut want_hc_norm[c * SM_HID..(c + 1) * SM_HID],
            )
            .map_err(|e| e.to_string())?;
            quantize_q8_1_row(
                &want_hc_norm[c * SM_HID..(c + 1) * SM_HID],
                &mut want_hc_y[c * hid_y_row..(c + 1) * hid_y_row],
            )
            .map_err(|e| e.to_string())?;

            let mut sw = vec![0.0_f32; SM_N];
            ieee_swiglu_clamp(
                &sm_gate[c * SM_N..(c + 1) * SM_N],
                &sm_up[c * SM_N..(c + 1) * SM_N],
                SWIGLU_LIMIT,
                &mut sw,
            )
            .map_err(|e| e.to_string())?;
            if c == 0 {
                want_sw_y[0..4].copy_from_slice(&[0x00, 0x7e, 0x00, 0x7e]);
                quantize_q8_1_row(&sw[32..SM_N], &mut want_sw_y[36..sm_y_row])
                    .map_err(|e| e.to_string())?;
            } else {
                quantize_q8_1_row(&sw, &mut want_sw_y[c * sm_y_row..(c + 1) * sm_y_row])
                    .map_err(|e| e.to_string())?;
            }
        }

        // ---- Fixture A2: register-resident `fwe_glm_hc_combine_rms_norm_q8_1` ----
        // `hidden = 2080`: register slot 4 only partly filled (warp 1 onward idle there) and the
        // `8320`-float stream row spans a full and a ragged LDS tile.
        const HCC_COLS: usize = 2;
        const HCC_HID: usize = 2080;
        let hcc_dim = HC_STREAMS * HCC_HID;
        let hcc_y: Vec<f32> = (0..HCC_COLS * HCC_HID).map(|_| next_f32(3.0)).collect();
        let hcc_res: Vec<f32> = (0..HCC_COLS * hcc_dim).map(|_| next_f32(2.0)).collect();
        let hcc_post: Vec<f32> = (0..HCC_COLS * HC_STREAMS).map(|_| next_f32(1.5)).collect();
        let hcc_comb: Vec<f32> = (0..HCC_COLS * HC_STREAMS * HC_STREAMS)
            .map(|_| next_f32(1.0))
            .collect();
        let hcc_y_row = q8_1_row_bytes(hcc_dim).map_err(|e| e.to_string())?;
        let mut want_hcc_streams = vec![0.0_f32; HCC_COLS * hcc_dim];
        let mut want_hcc_y = vec![0u8; HCC_COLS * hcc_y_row];
        for c in 0..HCC_COLS {
            let post: [f32; HC_STREAMS] = hcc_post[c * HC_STREAMS..(c + 1) * HC_STREAMS]
                .try_into()
                .map_err(|_| "hcc post slice".to_owned())?;
            let comb: [[f32; HC_STREAMS]; HC_STREAMS] = core::array::from_fn(|s_i| {
                core::array::from_fn(|d_i| {
                    hcc_comb[c * HC_STREAMS * HC_STREAMS + s_i * HC_STREAMS + d_i]
                })
            });
            ieee_hc_combine(
                &hcc_y[c * HCC_HID..(c + 1) * HCC_HID],
                &hcc_res[c * hcc_dim..(c + 1) * hcc_dim],
                &post,
                &comb,
                &mut want_hcc_streams[c * hcc_dim..(c + 1) * hcc_dim],
            )
            .map_err(|e| e.to_string())?;
            let mut normed = vec![0.0_f32; hcc_dim];
            ieee_rms_norm_unweighted(
                &want_hcc_streams[c * hcc_dim..(c + 1) * hcc_dim],
                RMS_EPS,
                &mut normed,
            )
            .map_err(|e| e.to_string())?;
            quantize_q8_1_row(&normed, &mut want_hcc_y[c * hcc_y_row..(c + 1) * hcc_y_row])
                .map_err(|e| e.to_string())?;
        }

        // ---- Fixture B: glm_mla_indexer new kernels ----
        const DSA_COLS: usize = 3;
        const Q_RANK: usize = 128;
        const LATENT: usize = 64;
        const IDX_D: usize = 64;
        const SLOT_MAX_TOK: usize = 32;
        let dsa_slot_ids = [2u32, 0, 1];
        let dsa_positions = [19u32, 16, 15];
        let qa_raw: Vec<f32> = (0..DSA_COLS * Q_RANK).map(|_| next_f32(2.5)).collect();
        let qa_norm: Vec<f32> = (0..Q_RANK).map(|_| 0.8 + next_f32(0.3)).collect();
        let kv_raw: Vec<f32> = (0..DSA_COLS * LATENT).map(|_| next_f32(2.5)).collect();
        let kv_norm: Vec<f32> = (0..LATENT).map(|_| 0.7 + next_f32(0.3)).collect();
        let idx_k_raw: Vec<f32> = (0..DSA_COLS * IDX_D).map(|_| next_f32(2.5)).collect();
        let idx_k_norm: Vec<f32> = (0..IDX_D).map(|_| 0.9 + next_f32(0.2)).collect();
        let idx_k_bias: Vec<f32> = (0..IDX_D).map(|_| next_f32(0.25)).collect();

        let mut want_q_resid = vec![0.0_f32; DSA_COLS * Q_RANK];
        ieee_mla_rms_norm_mul(
            &qa_raw,
            &qa_norm,
            Q_RANK,
            DSA_COLS,
            RMS_EPS,
            &mut want_q_resid,
        )
        .map_err(|e| e.to_string())?;
        let qa_y_row = q8_1_row_bytes(Q_RANK).map_err(|e| e.to_string())?;
        let mut want_q_resid_y = vec![0u8; DSA_COLS * qa_y_row];
        for c in 0..DSA_COLS {
            quantize_q8_1_row(
                &want_q_resid[c * Q_RANK..(c + 1) * Q_RANK],
                &mut want_q_resid_y[c * qa_y_row..(c + 1) * qa_y_row],
            )
            .map_err(|e| e.to_string())?;
        }
        let mut want_lat_cur = vec![0.0_f32; DSA_COLS * LATENT];
        ieee_mla_rms_norm_mul(
            &kv_raw,
            &kv_norm,
            LATENT,
            DSA_COLS,
            RMS_EPS,
            &mut want_lat_cur,
        )
        .map_err(|e| e.to_string())?;
        let mut want_lat_cache = vec![0u16; 3 * SLOT_MAX_TOK * LATENT];
        for c in 0..DSA_COLS {
            let base =
                (dsa_slot_ids[c] as usize * SLOT_MAX_TOK + dsa_positions[c] as usize) * LATENT;
            for d in 0..LATENT {
                want_lat_cache[base + d] = f32_to_f16(want_lat_cur[c * LATENT + d]);
            }
        }
        let mut want_idx_k = vec![0.0_f32; DSA_COLS * IDX_D];
        ieee_indexer_k_norm(
            &idx_k_raw,
            &idx_k_norm,
            &idx_k_bias,
            IDX_D,
            DSA_COLS,
            HC_EPS,
            &mut want_idx_k,
        )
        .map_err(|e| e.to_string())?;

        // Topk accum scores: col 0 has tie at cut (pools 0,1,2,3 = 1.0, budget=2), col 1 clean, col 2 tie.
        const TOPK_STRIDE: usize = 8;
        const TOPK_SEL_STRIDE: usize = 12;
        const TOPK_BUDGET: usize = 2;
        let topk_scores: Vec<f32> = vec![
            1.0, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, // col 0 (pos 19 -> 5 pools, tie)
            3.0, 2.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, // col 1 (pos 16 -> 4 pools, no tie)
            2.0, 2.0, 2.0, 0.1, 0.0, 0.0, 0.0, 0.0, // col 2 (pos 15 -> 4 pools, tie)
        ];
        let mut topk_scores_nan = topk_scores.clone();
        topk_scores_nan[TOPK_STRIDE + 2] = f32::NAN; // col 1 pool 2 -> sticky err 3
        let topk_slots = [
            DsaColumnSlot::new(2, 19),
            DsaColumnSlot::new(0, 16),
            DsaColumnSlot::new(1, 15),
        ];
        let mut want_tk_toks = vec![0u32; DSA_COLS * TOPK_SEL_STRIDE];
        let mut want_tk_cnt = vec![0u32; DSA_COLS];
        let mut want_tk_tied = vec![0u32; DSA_COLS];
        ieee_indexer_topk_select(
            &topk_scores,
            &topk_slots,
            TOPK_BUDGET,
            TOPK_STRIDE,
            TOPK_SEL_STRIDE,
            &mut want_tk_toks,
            &mut want_tk_cnt,
            &mut want_tk_tied,
        )
        .map_err(|e| e.to_string())?;
        // Sequence in driver: 2 clean launches, 1 NaN launch (col 1 fails -> sticky 3, col 0 & 2 add tie),
        // 1 clean launch (col 1 stays sticky 3, col 1 adds 0, col 0 & 2 add tie -> total ties [4, 0, 4]).
        // Then col 0..2 budget=0 launch on a fresh status_accum -> sticky 0xffffffff.
        let want_status_accum = vec![0u32, 3u32, 0u32, 4u32, 0u32, 4u32];

        // ---- Fixture B2: 2-stage parallel MLA attention (`scores_f32` -> `combine_q8_1`) ----
        // Case 1: production `latent = 512` (16 active warps), `n_heads = 10` (2 8-head CTAs),
        // `n_sel = [19, 13]` spanning multiple 8-token tiles with out-of-range causal & OOB tokens.
        const MLA2_C1_SLOTS: usize = 3;
        const MLA2_C1_MAX_TOK: usize = 32;
        const MLA2_C1_HEADS: usize = 10;
        const MLA2_C1_LATENT: usize = 512;
        const MLA2_C1_COLS: usize = 2;
        const MLA2_C1_SEL_STRIDE: usize = 24;
        let mla2_c1_kq_scale = fwe_core::ieee_lane32::ieee_rsqrt_f32(192.0);
        let mla2_c1_slot_ids = [2u32, 0u32];
        let mla2_c1_query_pos = [20u32, 12u32];
        let mla2_c1_sel_cnt = [19u32, 13u32];
        let mut mla2_c1_sel_toks = vec![0u32; MLA2_C1_COLS * MLA2_C1_SEL_STRIDE];
        let c1_col0: [u32; 19] = [
            0, 1, 2, 3, 5, 7, 9, 10, 11, 13, 14, 15, 17, 18, 20, 21, 25, 29, 31,
        ];
        let c1_col1: [u32; 13] = [0, 2, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 28];
        mla2_c1_sel_toks[..19].copy_from_slice(&c1_col0);
        mla2_c1_sel_toks[MLA2_C1_SEL_STRIDE..MLA2_C1_SEL_STRIDE + 13].copy_from_slice(&c1_col1);
        let mla2_c1_q: Vec<f32> = (0..MLA2_C1_COLS * MLA2_C1_HEADS * MLA2_C1_LATENT)
            .map(|_| next_f32(0.8))
            .collect();
        let mla2_c1_cache: Vec<u16> = (0..MLA2_C1_SLOTS * MLA2_C1_MAX_TOK * MLA2_C1_LATENT)
            .map(|_| f32_to_f16(next_f32(0.75)))
            .collect();
        let mla2_c1_slots = [
            DsaColumnSlot::new(mla2_c1_slot_ids[0] as usize, mla2_c1_query_pos[0] as usize),
            DsaColumnSlot::new(mla2_c1_slot_ids[1] as usize, mla2_c1_query_pos[1] as usize),
        ];
        let mut want_mla2_c1_out = vec![0.0_f32; MLA2_C1_COLS * MLA2_C1_HEADS * MLA2_C1_LATENT];
        ieee_mla_attend(
            &mla2_c1_q,
            &mla2_c1_cache,
            &mla2_c1_slots,
            &mla2_c1_sel_toks,
            &mla2_c1_sel_cnt,
            MLA2_C1_HEADS,
            MLA2_C1_LATENT,
            MLA2_C1_MAX_TOK,
            MLA2_C1_SEL_STRIDE,
            mla2_c1_kq_scale,
            &mut want_mla2_c1_out,
        )
        .map_err(|e| e.to_string())?;
        let mla2_c1_y_row = q8_1_row_bytes(MLA2_C1_LATENT).map_err(|e| e.to_string())?;
        let mut want_mla2_c1_y = vec![0u8; MLA2_C1_COLS * MLA2_C1_HEADS * mla2_c1_y_row];
        for r in 0..(MLA2_C1_COLS * MLA2_C1_HEADS) {
            quantize_q8_1_row(
                &want_mla2_c1_out[r * MLA2_C1_LATENT..(r + 1) * MLA2_C1_LATENT],
                &mut want_mla2_c1_y[r * mla2_c1_y_row..(r + 1) * mla2_c1_y_row],
            )
            .map_err(|e| e.to_string())?;
        }
        let want_mla2_c1_y_sentinel = vec![0xa5u8; want_mla2_c1_y.len()];

        // Case 2: `latent = 64` (2 active warps, 14 early-exit warps in `combine_q8_1`),
        // col 0 has 11 tokens with causal & OOB skips, col 1 has all tokens causally masked.
        const MLA2_C2_SLOTS: usize = 2;
        const MLA2_C2_MAX_TOK: usize = 24;
        const MLA2_C2_HEADS: usize = 4;
        const MLA2_C2_LATENT: usize = 64;
        const MLA2_C2_COLS: usize = 2;
        const MLA2_C2_SEL_STRIDE: usize = 16;
        let mla2_c2_kq_scale = fwe_core::ieee_lane32::ieee_rsqrt_f32(64.0);
        let mla2_c2_slot_ids = [1u32, 0u32];
        let mla2_c2_query_pos = [10u32, 5u32];
        let mla2_c2_sel_cnt = [11u32, 10u32];
        let mut mla2_c2_sel_toks = vec![0u32; MLA2_C2_COLS * MLA2_C2_SEL_STRIDE];
        let c2_col0: [u32; 11] = [0, 1, 2, 4, 6, 7, 8, 9, 10, 11, 22];
        let c2_col1: [u32; 10] = [6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        mla2_c2_sel_toks[..11].copy_from_slice(&c2_col0);
        mla2_c2_sel_toks[MLA2_C2_SEL_STRIDE..MLA2_C2_SEL_STRIDE + 10].copy_from_slice(&c2_col1);
        let mla2_c2_q: Vec<f32> = (0..MLA2_C2_COLS * MLA2_C2_HEADS * MLA2_C2_LATENT)
            .map(|_| next_f32(0.8))
            .collect();
        let mla2_c2_cache: Vec<u16> = (0..MLA2_C2_SLOTS * MLA2_C2_MAX_TOK * MLA2_C2_LATENT)
            .map(|_| f32_to_f16(next_f32(0.75)))
            .collect();
        let mla2_c2_slots = [
            DsaColumnSlot::new(mla2_c2_slot_ids[0] as usize, mla2_c2_query_pos[0] as usize),
            DsaColumnSlot::new(mla2_c2_slot_ids[1] as usize, mla2_c2_query_pos[1] as usize),
        ];
        let mut want_mla2_c2_out = vec![0.0_f32; MLA2_C2_COLS * MLA2_C2_HEADS * MLA2_C2_LATENT];
        ieee_mla_attend(
            &mla2_c2_q,
            &mla2_c2_cache,
            &mla2_c2_slots,
            &mla2_c2_sel_toks,
            &mla2_c2_sel_cnt,
            MLA2_C2_HEADS,
            MLA2_C2_LATENT,
            MLA2_C2_MAX_TOK,
            MLA2_C2_SEL_STRIDE,
            mla2_c2_kq_scale,
            &mut want_mla2_c2_out,
        )
        .map_err(|e| e.to_string())?;
        let mla2_c2_y_row = q8_1_row_bytes(MLA2_C2_LATENT).map_err(|e| e.to_string())?;
        let mut want_mla2_c2_y = vec![0u8; MLA2_C2_COLS * MLA2_C2_HEADS * mla2_c2_y_row];
        for r in 0..(MLA2_C2_COLS * MLA2_C2_HEADS) {
            quantize_q8_1_row(
                &want_mla2_c2_out[r * MLA2_C2_LATENT..(r + 1) * MLA2_C2_LATENT],
                &mut want_mla2_c2_y[r * mla2_c2_y_row..(r + 1) * mla2_c2_y_row],
            )
            .map_err(|e| e.to_string())?;
        }
        let want_mla2_c2_y_sentinel = vec![0xa5u8; want_mla2_c2_y.len()];

        // ---- Fixture C: glm_mmvq multi-gemv + glm_moe_tile gate_up/head/bucketed across all 9 formats ----
        const IN_DIM: usize = 256;
        const OUT_DIM: usize = 19;
        const FUSED_GU_OUT_DIM: usize = 32;
        const MULTI_OUTS: [usize; 6] = [5, 9, 4, 11, 7, 6];
        const MULTI_K: usize = 4;
        const HEAD_N_HEADS: usize = 3;
        const HEAD_COLS_GEMV: usize = 9; // exercises > 8 chunking!
        const HEAD_COLS_TILE: usize = 11;
        const MOE_N_COLS: usize = 2;
        const MOE_TOP_K: usize = 2;
        const MOE_PAIRS: usize = 4;
        const MOE_SLOTS: usize = 5;
        const BUCKET_N_COLS: usize = 36;
        const BUCKET_PAIRS: usize = BUCKET_N_COLS * MOE_TOP_K; // 72 pairs
        const Y_TOTAL_ROWS: usize = BUCKET_PAIRS; // 72 >= max(4, 9*3=27, 11*3=33, 72)

        let y_row_bytes = q8_1_row_bytes(IN_DIM).map_err(|e| e.to_string())?;
        let mut y_all = vec![0u8; Y_TOTAL_ROWS * y_row_bytes];
        for r in 0..Y_TOTAL_ROWS {
            let x: Vec<f32> = (0..IN_DIM).map(|_| next_f32(1.5)).collect();
            quantize_q8_1_row(&x, &mut y_all[r * y_row_bytes..(r + 1) * y_row_bytes])
                .map_err(|e| e.to_string())?;
        }
        let gu_slots = [4u32, 1, 2, 0];
        let mut bucket_slots = [0u32; BUCKET_PAIRS];
        for (p, s) in bucket_slots.iter_mut().enumerate() {
            *s = match p {
                0..=65 => 2, // 66 pairs -> 2 tiles (64 + 2)
                66 | 67 => 0,
                68 | 69 => 4,
                _ => 3, // expert 1 has 0 pairs
            };
        }

        let formats: [IeeeDotWeight; 9] = [
            IeeeDotWeight::Q8_0,
            IeeeDotWeight::Q4K,
            IeeeDotWeight::Q5K,
            IeeeDotWeight::Q6K,
            IeeeDotWeight::Q2K,
            IeeeDotWeight::Q3K,
            IeeeDotWeight::Iq2Xs,
            IeeeDotWeight::Iq3Xxs,
            IeeeDotWeight::Iq4Xs,
        ];

        let mut payload = Vec::new();
        let push_f32 = |buf: &mut Vec<u8>, xs: &[f32]| {
            for &v in xs {
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        };
        let push_u32 = |buf: &mut Vec<u8>, xs: &[u32]| {
            for &v in xs {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        };
        push_f32(&mut payload, &sm_x);
        push_f32(&mut payload, &sm_w);
        push_f32(&mut payload, &sm_gate);
        push_f32(&mut payload, &sm_up);
        push_f32(&mut payload, &hc_streams);
        push_f32(&mut payload, &hc_mixes);
        push_f32(&mut payload, &hc_scale);
        push_f32(&mut payload, &hc_base);
        push_u32(&mut payload, &dsa_slot_ids);
        push_u32(&mut payload, &dsa_positions);
        push_f32(&mut payload, &qa_raw);
        push_f32(&mut payload, &qa_norm);
        push_f32(&mut payload, &kv_raw);
        push_f32(&mut payload, &kv_norm);
        push_f32(&mut payload, &idx_k_raw);
        push_f32(&mut payload, &idx_k_norm);
        push_f32(&mut payload, &idx_k_bias);
        push_f32(&mut payload, &topk_scores);
        push_f32(&mut payload, &topk_scores_nan);
        push_u32(&mut payload, &mla2_c1_slot_ids);
        push_u32(&mut payload, &mla2_c1_query_pos);
        push_u32(&mut payload, &mla2_c1_sel_cnt);
        push_u32(&mut payload, &mla2_c1_sel_toks);
        push_f32(&mut payload, &[mla2_c1_kq_scale]);
        push_f32(&mut payload, &mla2_c1_q);
        for &v in &mla2_c1_cache {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        push_u32(&mut payload, &mla2_c2_slot_ids);
        push_u32(&mut payload, &mla2_c2_query_pos);
        push_u32(&mut payload, &mla2_c2_sel_cnt);
        push_u32(&mut payload, &mla2_c2_sel_toks);
        push_f32(&mut payload, &[mla2_c2_kq_scale]);
        push_f32(&mut payload, &mla2_c2_q);
        for &v in &mla2_c2_cache {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        for &g in &IQ2XS_GRID {
            payload.extend_from_slice(&g.to_le_bytes());
        }
        for &g in &IQ3XXS_GRID {
            payload.extend_from_slice(&g.to_le_bytes());
        }
        payload.extend_from_slice(&y_all);
        push_u32(&mut payload, &gu_slots);
        push_u32(&mut payload, &bucket_slots);
        push_f32(&mut payload, &hcc_y);
        push_f32(&mut payload, &hcc_res);
        push_f32(&mut payload, &hcc_post);
        push_f32(&mut payload, &hcc_comb);

        let mut want_bytes: Vec<(String, Vec<u8>)> = Vec::new();
        let f32_to_bytes =
            |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect() };
        let u32_to_bytes =
            |xs: &[u32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let u16_to_bytes =
            |xs: &[u16]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        want_bytes.push(("rms_norm_q8_1_normed".into(), f32_to_bytes(&want_rms_w_f32)));
        want_bytes.push(("rms_norm_q8_1_w_bytes".into(), want_rms_w_y));
        want_bytes.push(("rms_norm_q8_1_u_bytes".into(), want_rms_u_y));
        want_bytes.push(("hc_pre_norm_q8_1_post".into(), f32_to_bytes(&want_hc_post)));
        want_bytes.push(("hc_pre_norm_q8_1_comb".into(), f32_to_bytes(&want_hc_comb)));
        want_bytes.push(("hc_pre_norm_q8_1_norm".into(), f32_to_bytes(&want_hc_norm)));
        want_bytes.push(("hc_pre_norm_q8_1_y".into(), want_hc_y));
        want_bytes.push(("swiglu_clamp_q8_1_y".into(), want_sw_y));
        want_bytes.push((
            "hc_combine_rms_norm_q8_1_streams".into(),
            f32_to_bytes(&want_hcc_streams),
        ));
        want_bytes.push(("hc_combine_rms_norm_q8_1_y".into(), want_hcc_y));
        want_bytes.push(("dsa_norms_q_resid".into(), f32_to_bytes(&want_q_resid)));
        want_bytes.push(("dsa_norms_q_resid_y".into(), want_q_resid_y));
        want_bytes.push(("dsa_norms_lat_cur".into(), f32_to_bytes(&want_lat_cur)));
        want_bytes.push(("dsa_norms_lat_cache".into(), u16_to_bytes(&want_lat_cache)));
        want_bytes.push(("dsa_norms_idx_k".into(), f32_to_bytes(&want_idx_k)));
        want_bytes.push(("topk_accum_cnt".into(), u32_to_bytes(&want_tk_cnt)));
        want_bytes.push(("topk_accum_status".into(), u32_to_bytes(&want_status_accum)));
        want_bytes.push((
            "topk_accum_zero_budget".into(),
            u32_to_bytes(&[0xffff_ffff, 0xffff_ffff, 0xffff_ffff, 0, 0, 0]),
        ));
        want_bytes.push(("mla2_c1_out_q1".into(), f32_to_bytes(&want_mla2_c1_out)));
        want_bytes.push(("mla2_c1_y_q1".into(), want_mla2_c1_y.clone()));
        want_bytes.push(("mla2_c1_out_q0".into(), f32_to_bytes(&want_mla2_c1_out)));
        want_bytes.push((
            "mla2_c1_y_q0_sentinel".into(),
            want_mla2_c1_y_sentinel.clone(),
        ));
        want_bytes.push(("mla2_c2_out_q1".into(), f32_to_bytes(&want_mla2_c2_out)));
        want_bytes.push(("mla2_c2_y_q1".into(), want_mla2_c2_y.clone()));
        want_bytes.push(("mla2_c2_out_q0".into(), f32_to_bytes(&want_mla2_c2_out)));
        want_bytes.push((
            "mla2_c2_y_q0_sentinel".into(),
            want_mla2_c2_y_sentinel.clone(),
        ));
        // `n_sel = [19, 13]` under `max_sel_active = 16`: only column 0 overflows.
        want_bytes.push(("mla2_status_in_bounds".into(), u32_to_bytes(&[0, 0])));
        want_bytes.push((
            "mla2_status_overflow".into(),
            u32_to_bytes(&[0xffff_fffe, 0]),
        ));
        want_bytes.push(("mla_cta_c1_out_q1".into(), f32_to_bytes(&want_mla2_c1_out)));
        want_bytes.push(("mla_cta_c1_y_q1".into(), want_mla2_c1_y.clone()));
        want_bytes.push(("mla_cta_c1_out_q0".into(), f32_to_bytes(&want_mla2_c1_out)));
        want_bytes.push((
            "mla_cta_c1_y_q0_sentinel".into(),
            want_mla2_c1_y_sentinel.clone(),
        ));
        want_bytes.push(("mla_cta_c2_out_q1".into(), f32_to_bytes(&want_mla2_c2_out)));
        want_bytes.push(("mla_cta_c2_y_q1".into(), want_mla2_c2_y.clone()));
        want_bytes.push(("mla_cta_c2_out_q0".into(), f32_to_bytes(&want_mla2_c2_out)));
        want_bytes.push(("mla_cta_c2_y_q0_sentinel".into(), want_mla2_c2_y_sentinel));

        for (fi, &weight) in formats.iter().enumerate() {
            let qtype = weight.quant_type();
            let row_bytes = qtype.row_bytes(IN_DIM).map_err(|e| e.to_string())?;
            let mat_bytes = OUT_DIM * row_bytes;
            let slot_stride = mat_bytes.next_multiple_of(256);
            let mut bank = vec![0u8; MOE_SLOTS * slot_stride];
            for s in 0..MOE_SLOTS {
                let mat = &mut bank[s * slot_stride..s * slot_stride + mat_bytes];
                for r in 0..OUT_DIM {
                    let row = &mut mat[r * row_bytes..(r + 1) * row_bytes];
                    for (idx, b) in row.iter_mut().enumerate() {
                        *b = ((fi * 71 + s * 43 + r * 19 + idx * 37 + 7) & 0xff) as u8;
                    }
                    let sc: u16 = match (s + r) % 3 {
                        0 => 0x2c00,
                        1 => 0xac00,
                        _ => 0x0001,
                    };
                    for sb in row.chunks_exact_mut(qtype.block_bytes()) {
                        write_block_scale_headers(qtype, sb, sc, 0x2800);
                    }
                }
            }
            let mut bank_up = bank.clone();
            for b in &mut bank_up {
                *b ^= 0x13;
            }
            for s in 0..MOE_SLOTS {
                let mat = &mut bank_up[s * slot_stride..s * slot_stride + mat_bytes];
                for r in 0..OUT_DIM {
                    let row = &mut mat[r * row_bytes..(r + 1) * row_bytes];
                    for sb in row.chunks_exact_mut(qtype.block_bytes()) {
                        write_block_scale_headers(qtype, sb, 0x2a00, 0x2600);
                    }
                }
            }
            payload.extend_from_slice(&(slot_stride as u64).to_le_bytes());
            payload.extend_from_slice(&(bank.len() as u64).to_le_bytes());
            payload.extend_from_slice(&bank);
            payload.extend_from_slice(&bank_up);

            // Multi-GEMV 6 matrices (slice rows from bank slots 0..4 + bank_up slot 0).
            let mut k1_refs: Vec<Vec<f32>> = Vec::with_capacity(MULTI_OUTS.len());
            for (m, &d) in MULTI_OUTS.iter().enumerate() {
                let src_bank = if m < MOE_SLOTS { &bank } else { &bank_up };
                let s = m % MOE_SLOTS;
                let w_m = &src_bank[s * slot_stride..s * slot_stride + d * row_bytes];
                let mut ref_m = vec![0.0_f32; MULTI_K * d];
                for c in 0..MULTI_K {
                    let y_row = &y_all[c * y_row_bytes..(c + 1) * y_row_bytes];
                    for r in 0..d {
                        ref_m[c * d + r] = vec_dot_ieee_lane32(
                            weight,
                            &w_m[r * row_bytes..(r + 1) * row_bytes],
                            y_row,
                        )
                        .map_err(|e| e.to_string())?;
                    }
                }
                want_bytes.push((format!("multi_gemv_{qtype:?}_m{m}"), f32_to_bytes(&ref_m)));
                k1_refs.push(ref_m[..d].to_vec());
            }
            // K=1 multi-row kernels on column 0: the multi-matrix form (warps straddling the odd
            // `ends` 5 and 29) and the single-matrix form on 4 rows (no tail) and 11 rows (tail).
            for (m, r) in k1_refs.iter().enumerate() {
                want_bytes.push((format!("multi_gemv_k1_{qtype:?}_m{m}"), f32_to_bytes(r)));
            }
            want_bytes.push((
                format!("gemv_k1_{qtype:?}_4rows"),
                f32_to_bytes(&k1_refs[2]),
            ));
            want_bytes.push((
                format!("gemv_k1_{qtype:?}_11rows"),
                f32_to_bytes(&k1_refs[3]),
            ));

            // Gate+Up MoE GEMV
            let layout =
                MoeWeightLayout::bank_slots(weight, IN_DIM, OUT_DIM, slot_stride, 0, MOE_SLOTS)
                    .map_err(|e| e.to_string())?;
            let mut ref_gate = vec![0.0_f32; MOE_PAIRS * OUT_DIM];
            let mut ref_up = vec![0.0_f32; MOE_PAIRS * OUT_DIM];
            moe_gemv_q8_1_ieee_lane32(
                layout,
                &bank,
                &gu_slots,
                &y_all[..MOE_N_COLS * y_row_bytes],
                MOE_N_COLS,
                MOE_TOP_K,
                MoeActivationMode::SharedPerColumn,
                &mut ref_gate,
            )
            .map_err(|e| e.to_string())?;
            moe_gemv_q8_1_ieee_lane32(
                layout,
                &bank_up,
                &gu_slots,
                &y_all[..MOE_N_COLS * y_row_bytes],
                MOE_N_COLS,
                MOE_TOP_K,
                MoeActivationMode::SharedPerColumn,
                &mut ref_up,
            )
            .map_err(|e| e.to_string())?;
            want_bytes.push((format!("gate_up_{qtype:?}_gate"), f32_to_bytes(&ref_gate)));
            want_bytes.push((format!("gate_up_{qtype:?}_up"), f32_to_bytes(&ref_up)));

            // Head GEMV (`n_cols = 9`, `n_heads = 3`)
            let mut ref_hg = vec![0.0_f32; HEAD_COLS_GEMV * HEAD_N_HEADS * OUT_DIM];
            for h in 0..HEAD_N_HEADS {
                let w_h = &bank[h * slot_stride..h * slot_stride + mat_bytes];
                for c in 0..HEAD_COLS_GEMV {
                    let idx = c * HEAD_N_HEADS + h;
                    let y_row = &y_all[idx * y_row_bytes..(idx + 1) * y_row_bytes];
                    for r in 0..OUT_DIM {
                        ref_hg[idx * OUT_DIM + r] = vec_dot_ieee_lane32(
                            weight,
                            &w_h[r * row_bytes..(r + 1) * row_bytes],
                            y_row,
                        )
                        .map_err(|e| e.to_string())?;
                    }
                }
            }
            want_bytes.push((format!("head_gemv_{qtype:?}"), f32_to_bytes(&ref_hg)));

            // Head INT8 tile (`n_cols = 11`, `n_heads = 3`)
            let mut ref_ht = vec![0.0_f32; HEAD_COLS_TILE * HEAD_N_HEADS * OUT_DIM];
            for h in 0..HEAD_N_HEADS {
                let w_h = &bank[h * slot_stride..h * slot_stride + mat_bytes];
                for c in 0..HEAD_COLS_TILE {
                    let idx = c * HEAD_N_HEADS + h;
                    mat_mul_q8_1_ieee_int8_tile(
                        weight,
                        w_h,
                        &y_all[idx * y_row_bytes..(idx + 1) * y_row_bytes],
                        IN_DIM,
                        OUT_DIM,
                        1,
                        &mut ref_ht[idx * OUT_DIM..(idx + 1) * OUT_DIM],
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
            want_bytes.push((format!("head_tile_{qtype:?}"), f32_to_bytes(&ref_ht)));

            // Bucketed MoE INT8 tile (both `act_per_slot = 0` and `act_per_slot = 1`)
            for act_per_slot in [0u32, 1u32] {
                let mut ref_mt = vec![0.0_f32; BUCKET_PAIRS * OUT_DIM];
                for (pair, &exp_u32) in bucket_slots.iter().enumerate() {
                    let exp = exp_u32 as usize;
                    let act_idx = if act_per_slot != 0 {
                        pair
                    } else {
                        pair / MOE_TOP_K
                    };
                    let w_e = &bank[exp * slot_stride..exp * slot_stride + mat_bytes];
                    mat_mul_q8_1_ieee_int8_tile(
                        weight,
                        w_e,
                        &y_all[act_idx * y_row_bytes..(act_idx + 1) * y_row_bytes],
                        IN_DIM,
                        OUT_DIM,
                        1,
                        &mut ref_mt[pair * OUT_DIM..(pair + 1) * OUT_DIM],
                    )
                    .map_err(|e| e.to_string())?;
                }
                want_bytes.push((
                    format!("moe_tile_{qtype:?}_act{act_per_slot}"),
                    f32_to_bytes(&ref_mt),
                ));
            }

            // 16-warp `fwe_glm_moe_gate_up_swiglu_q8_1_*` (`FUSED_GU_OUT_DIM = 32`, `block = (32, 16, 1)`).
            let fused_mat_bytes = FUSED_GU_OUT_DIM * row_bytes;
            let fused_stride = fused_mat_bytes.next_multiple_of(256);
            let mut fbank = vec![0u8; MOE_SLOTS * fused_stride];
            let mut fbank_up = vec![0u8; MOE_SLOTS * fused_stride];
            for s in 0..MOE_SLOTS {
                for (dst_bank, salt) in [(&mut fbank, 11usize), (&mut fbank_up, 29usize)] {
                    let mat = &mut dst_bank[s * fused_stride..s * fused_stride + fused_mat_bytes];
                    for r in 0..FUSED_GU_OUT_DIM {
                        let row = &mut mat[r * row_bytes..(r + 1) * row_bytes];
                        for (idx, b) in row.iter_mut().enumerate() {
                            *b = ((fi * 53 + s * 41 + r * 17 + idx * 31 + salt) & 0xff) as u8;
                        }
                        let sc: u16 = match (s + r + salt) % 3 {
                            0 => 0x2c00,
                            1 => 0xac00,
                            _ => 0x0001,
                        };
                        for sb in row.chunks_exact_mut(qtype.block_bytes()) {
                            write_block_scale_headers(qtype, sb, sc, 0x2800);
                        }
                    }
                }
            }
            payload.extend_from_slice(&(fused_stride as u64).to_le_bytes());
            payload.extend_from_slice(&(fbank.len() as u64).to_le_bytes());
            payload.extend_from_slice(&fbank);
            payload.extend_from_slice(&fbank_up);
            let flayout = MoeWeightLayout::bank_slots(
                weight,
                IN_DIM,
                FUSED_GU_OUT_DIM,
                fused_stride,
                0,
                MOE_SLOTS,
            )
            .map_err(|e| e.to_string())?;
            let mut ref_fg = vec![0.0_f32; MOE_PAIRS * FUSED_GU_OUT_DIM];
            let mut ref_fu = vec![0.0_f32; MOE_PAIRS * FUSED_GU_OUT_DIM];
            moe_gemv_q8_1_ieee_lane32(
                flayout,
                &fbank,
                &gu_slots,
                &y_all[..MOE_N_COLS * y_row_bytes],
                MOE_N_COLS,
                MOE_TOP_K,
                MoeActivationMode::SharedPerColumn,
                &mut ref_fg,
            )
            .map_err(|e| e.to_string())?;
            moe_gemv_q8_1_ieee_lane32(
                flayout,
                &fbank_up,
                &gu_slots,
                &y_all[..MOE_N_COLS * y_row_bytes],
                MOE_N_COLS,
                MOE_TOP_K,
                MoeActivationMode::SharedPerColumn,
                &mut ref_fu,
            )
            .map_err(|e| e.to_string())?;
            let f_y_row = q8_1_row_bytes(FUSED_GU_OUT_DIM).map_err(|e| e.to_string())?;
            let mut ref_fsw = vec![0u8; MOE_PAIRS * f_y_row];
            let mut sw_tmp = vec![0.0_f32; FUSED_GU_OUT_DIM];
            for p in 0..MOE_PAIRS {
                ieee_swiglu_clamp(
                    &ref_fg[p * FUSED_GU_OUT_DIM..(p + 1) * FUSED_GU_OUT_DIM],
                    &ref_fu[p * FUSED_GU_OUT_DIM..(p + 1) * FUSED_GU_OUT_DIM],
                    SWIGLU_LIMIT,
                    &mut sw_tmp,
                )
                .map_err(|e| e.to_string())?;
                quantize_q8_1_row(&sw_tmp, &mut ref_fsw[p * f_y_row..(p + 1) * f_y_row])
                    .map_err(|e| e.to_string())?;
            }
            want_bytes.push((format!("moe_gate_up_swiglu_q8_1_{qtype:?}"), ref_fsw));
        }

        let cta512_stub = r#"
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <math.h>
#include <ucontext.h>
#include <vector>

#define __global__
#define __launch_bounds__(...)
#define __device__
#define __shared__ static
#define __constant__
#if defined(__clang__)
#define __forceinline__ inline __attribute__((always_inline))
#else
#define __forceinline__ inline
#endif
#define __restrict__

struct dim3 { unsigned int x, y, z; };
static constexpr unsigned int MAX_FIBERS = 512u;
static dim3 blockIdx = {0, 0, 0};
static dim3 blockDim = {32, 16, 1};
static dim3 g_threadIdx[MAX_FIBERS];
static unsigned int g_cur_tid = 0u;
#define threadIdx (g_threadIdx[g_cur_tid])
struct alignas(16) float4 { float x, y, z, w; };
float sm_collapsed[65536];

enum FiberWait : unsigned char {
    WAIT_NONE = 0,
    WAIT_WARP = 1,
    WAIT_CTA = 2,
    WAIT_DONE = 3,
};

static ucontext_t g_sched_ctx;
static ucontext_t g_ctx[MAX_FIBERS];
alignas(16) static unsigned char g_stacks[MAX_FIBERS][65536];
static FiberWait g_wait[MAX_FIBERS];
static unsigned int g_shfl_phase[MAX_FIBERS];
static unsigned int g_ballot_phase[MAX_FIBERS];
static uint32_t g_shfl_bits[16][2][32];
static uint32_t g_ballot_bits[16][2][32];

static inline void warp_barrier_wait() {
    const unsigned int cur = g_cur_tid;
    g_wait[cur] = WAIT_WARP;
    swapcontext(&g_ctx[cur], &g_sched_ctx);
}

inline void __syncthreads() {
    const unsigned int cur = g_cur_tid;
    g_wait[cur] = WAIT_CTA;
    swapcontext(&g_ctx[cur], &g_sched_ctx);
}

inline unsigned int atomicAdd(unsigned int* addr, unsigned int val) {
    return std::atomic_ref<unsigned int>(*addr).fetch_add(val, std::memory_order_relaxed);
}

template <typename MaskT, typename T>
inline T __shfl_sync(MaskT, T val, int src_lane, int width = 32) {
    uint32_t raw = 0;
    std::memcpy(&raw, &val, sizeof(T));
    const unsigned int lin = g_cur_tid;
    const unsigned int w = lin >> 5u;
    const unsigned int lane = lin & 31u;
    const unsigned int p = g_shfl_phase[lin];
    g_shfl_phase[lin] = p ^ 1u;
    g_shfl_bits[w][p][lane] = raw;
    warp_barrier_wait();
    const unsigned int base = lane & ~(unsigned int)(width - 1);
    const uint32_t out_raw = g_shfl_bits[w][p][base | ((unsigned int)src_lane & (unsigned int)(width - 1))];
    T out{};
    std::memcpy(&out, &out_raw, sizeof(T));
    return out;
}

template <typename MaskT, typename T>
inline T __shfl_down_sync(MaskT, T val, unsigned int delta, int width = 32) {
    uint32_t raw = 0;
    std::memcpy(&raw, &val, sizeof(T));
    const unsigned int lin = g_cur_tid;
    const unsigned int w = lin >> 5u;
    const unsigned int lane = lin & 31u;
    const unsigned int p = g_shfl_phase[lin];
    g_shfl_phase[lin] = p ^ 1u;
    g_shfl_bits[w][p][lane] = raw;
    warp_barrier_wait();
    const unsigned int sub = lane & (unsigned int)(width - 1);
    const unsigned int src = (sub + delta < (unsigned int)width) ? (lane + delta) : lane;
    const uint32_t out_raw = g_shfl_bits[w][p][src];
    T out{};
    std::memcpy(&out, &out_raw, sizeof(T));
    return out;
}

template <typename MaskT, typename T>
inline T __shfl_xor_sync(MaskT, T val, int lane_mask, int width = 32) {
    uint32_t raw = 0;
    std::memcpy(&raw, &val, sizeof(T));
    const unsigned int lin = g_cur_tid;
    const unsigned int w = lin >> 5u;
    const unsigned int lane = lin & 31u;
    const unsigned int p = g_shfl_phase[lin];
    g_shfl_phase[lin] = p ^ 1u;
    g_shfl_bits[w][p][lane] = raw;
    warp_barrier_wait();
    const unsigned int partner = lane ^ ((unsigned int)lane_mask & (unsigned int)(width - 1));
    const uint32_t out_raw = g_shfl_bits[w][p][partner];
    T out{};
    std::memcpy(&out, &out_raw, sizeof(T));
    return out;
}

template <typename MaskT>
inline unsigned long long __ballot_sync(MaskT mask, int pred) {
    const unsigned int lin = g_cur_tid;
    const unsigned int w = lin >> 5u;
    const unsigned int lane = lin & 31u;
    const unsigned int p = g_ballot_phase[lin];
    g_ballot_phase[lin] = p ^ 1u;
    g_ballot_bits[w][p][lane] = pred ? 1u : 0u;
    warp_barrier_wait();
    unsigned long long out = 0ull;
    for (unsigned int i = 0u; i < 32u; ++i) {
        if (g_ballot_bits[w][p][i] != 0u) out |= (1ull << i);
    }
    return out & (unsigned long long)mask;
}
"#;

        let driver_main = r#"
static std::function<void()> g_fn;

static void fiber_entry() {
    const u32 tid = g_cur_tid;
    if (blockDim.x == 32u) {
        g_threadIdx[tid] = {tid % 32u, tid / 32u, 0u};
    } else {
        g_threadIdx[tid] = {tid, 0u, 0u};
    }
    g_fn();
    g_wait[tid] = WAIT_DONE;
    swapcontext(&g_ctx[tid], &g_sched_ctx);
}

static inline void resume_range(u32 t0, u32 t1, bool descending) {
    if (descending) {
        for (u32 t = t1; t > t0; --t) {
            g_cur_tid = t - 1u;
            swapcontext(&g_sched_ctx, &g_ctx[t - 1u]);
        }
    } else {
        for (u32 t = t0; t < t1; ++t) {
            g_cur_tid = t;
            swapcontext(&g_sched_ctx, &g_ctx[t]);
        }
    }
}

template <typename Fn>
static void launch(u32 gx, u32 gy, u32 gz, u32 bdx, u32 bdy, Fn&& fn) {
    blockDim = {bdx, bdy, 1u};
    const u32 n = bdx * bdy;
    if (n == 0u || n > MAX_FIBERS) std::abort();
    g_fn = fn;
    u32 sched_epoch = 0u;
    for (u32 bz = 0; bz < gz; ++bz) {
        for (u32 by = 0; by < gy; ++by) {
            for (u32 bx = 0; bx < gx; ++bx) {
                blockIdx = {bx, by, bz};
                std::memset(sm_collapsed, 0xff, sizeof(sm_collapsed));
                for (u32 t = 0; t < n; ++t) {
                    g_wait[t] = WAIT_NONE;
                    g_shfl_phase[t] = 0u;
                    g_ballot_phase[t] = 0u;
                    getcontext(&g_ctx[t]);
                    g_ctx[t].uc_stack.ss_sp = g_stacks[t];
                    g_ctx[t].uc_stack.ss_size = sizeof(g_stacks[t]);
                    g_ctx[t].uc_link = &g_sched_ctx;
                    makecontext(&g_ctx[t], fiber_entry, 0);
                }
                // Alternate descending and ascending resumption across CTAs and barriers so a
                // missing barrier between low-to-high or high-to-low lane writes cannot hide.
                resume_range(0u, n, ((++sched_epoch) & 1u) != 0u);
                for (;;) {
                    bool progressed = false;
                    const u32 n_warps = (n + 31u) / 32u;
                    for (u32 w = 0; w < n_warps; ++w) {
                        const u32 t0 = w * 32u;
                        const u32 t1 = (t0 + 32u < n) ? (t0 + 32u) : n;
                        bool warp_ready = true;
                        for (u32 t = t0; t < t1; ++t) {
                            if (g_wait[t] != WAIT_WARP) { warp_ready = false; break; }
                        }
                        if (warp_ready) {
                            progressed = true;
                            for (u32 t = t0; t < t1; ++t) g_wait[t] = WAIT_NONE;
                            resume_range(t0, t1, ((++sched_epoch) & 1u) != 0u);
                        }
                    }
                    if (progressed) continue;

                    bool all_cta = true;
                    for (u32 t = 0; t < n; ++t) {
                        if (g_wait[t] != WAIT_CTA) { all_cta = false; break; }
                    }
                    if (all_cta) {
                        for (u32 t = 0; t < n; ++t) g_wait[t] = WAIT_NONE;
                        resume_range(0u, n, ((++sched_epoch) & 1u) != 0u);
                        continue;
                    }

                    bool all_done = true;
                    for (u32 t = 0; t < n; ++t) {
                        if (g_wait[t] != WAIT_DONE) { all_done = false; break; }
                    }
                    if (all_done) break;

                    std::fprintf(stderr, "fiber scheduler deadlock (n=%u)\n", n);
                    std::abort();
                }
            }
        }
    }
}

static bool read_exact(FILE* fp, void* dst, size_t n) {
    return n == 0 || std::fread(dst, 1, n, fp) == n;
}
static void write_f32_bits(FILE* fp, const std::vector<float>& v) {
    for (float x : v) { u32 u = fwe_float_as_uint(x); std::fwrite(&u, 4, 1, fp); }
}
static void write_u32(FILE* fp, const std::vector<u32>& v) {
    std::fwrite(v.data(), 4, v.size(), fp);
}
static void write_u16(FILE* fp, const std::vector<u16>& v) {
    std::fwrite(v.data(), 2, v.size(), fp);
}
static void write_u8(FILE* fp, const std::vector<u8>& v) {
    std::fwrite(v.data(), 1, v.size(), fp);
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    FILE* fin = std::fopen(argv[1], "rb");
    FILE* fout = std::fopen(argv[2], "wb");
    if (!fin || !fout) return 3;

    const u32 SM_COLS = 3u, SM_N = 4160u, SM_HID = 64u;
    const u32 HCC_COLS = 2u, HCC_HID = 2080u;
    const float RMS_EPS = 1e-5f, HC_EPS = 1e-6f, SWIGLU_LIMIT = 10.0f;
    const u32 DSA_COLS = 3u, Q_RANK = 128u, LATENT = 64u, IDX_D = 64u, SLOT_MAX_TOK = 32u;
    const u32 TOPK_STRIDE = 8u, TOPK_SEL_STRIDE = 12u, TOPK_BUDGET = 2u;
    const u32 MLA2_C1_SLOTS = 3u, MLA2_C1_MAX_TOK = 32u, MLA2_C1_HEADS = 10u, MLA2_C1_LATENT = 512u;
    const u32 MLA2_C1_COLS = 2u, MLA2_C1_SEL_STRIDE = 24u, MLA2_C1_SEL_ACTIVE = 21u;
    const u32 MLA2_C2_SLOTS = 2u, MLA2_C2_MAX_TOK = 24u, MLA2_C2_HEADS = 4u, MLA2_C2_LATENT = 64u;
    const u32 MLA2_C2_COLS = 2u, MLA2_C2_SEL_STRIDE = 16u, MLA2_C2_SEL_ACTIVE = 12u;
    const u32 IN_DIM = 256u, OUT_DIM = 19u, FUSED_GU_OUT_DIM = 32u;
    const u32 MULTI_OUTS[6] = {5u, 9u, 4u, 11u, 7u, 6u};
    const u32 MULTI_ENDS[6] = {5u, 14u, 18u, 29u, 36u, 42u};
    const u32 MULTI_K = 4u;
    const u32 HEAD_N_HEADS = 3u, HEAD_COLS_GEMV = 9u, HEAD_COLS_TILE = 11u;
    const u32 MOE_N_COLS = 2u, MOE_TOP_K = 2u, MOE_PAIRS = 4u, MOE_SLOTS = 5u;
    const u32 BUCKET_PAIRS = 72u, BUCKET_MAX_TILES = 16u;
    const size_t y_row_bytes = (size_t)(IN_DIM / 32u) * 36ull;

    std::vector<float> sm_x(SM_COLS * SM_N), sm_w(SM_N), sm_gate(SM_COLS * SM_N), sm_up(SM_COLS * SM_N);
    std::vector<float> hc_streams(SM_COLS * 4u * SM_HID), hc_mixes(SM_COLS * 24u), hc_scale(3), hc_base(24);
    std::vector<u32> dsa_slot_ids(DSA_COLS), dsa_positions(DSA_COLS);
    std::vector<float> qa_raw(DSA_COLS * Q_RANK), qa_norm(Q_RANK), kv_raw(DSA_COLS * LATENT), kv_norm(LATENT);
    std::vector<float> idx_k_raw(DSA_COLS * IDX_D), idx_k_norm(IDX_D), idx_k_bias(IDX_D);
    std::vector<float> topk_scores(DSA_COLS * TOPK_STRIDE), topk_scores_nan(DSA_COLS * TOPK_STRIDE);
    std::vector<u32> mla2_c1_slot_ids(MLA2_C1_COLS), mla2_c1_query_pos(MLA2_C1_COLS), mla2_c1_sel_cnt(MLA2_C1_COLS);
    std::vector<u32> mla2_c1_sel_toks(MLA2_C1_COLS * MLA2_C1_SEL_STRIDE);
    float mla2_c1_kq_scale = 0.0f;
    std::vector<float> mla2_c1_q(MLA2_C1_COLS * MLA2_C1_HEADS * MLA2_C1_LATENT);
    std::vector<u16> mla2_c1_cache(MLA2_C1_SLOTS * MLA2_C1_MAX_TOK * MLA2_C1_LATENT);
    std::vector<u32> mla2_c2_slot_ids(MLA2_C2_COLS), mla2_c2_query_pos(MLA2_C2_COLS), mla2_c2_sel_cnt(MLA2_C2_COLS);
    std::vector<u32> mla2_c2_sel_toks(MLA2_C2_COLS * MLA2_C2_SEL_STRIDE);
    float mla2_c2_kq_scale = 0.0f;
    std::vector<float> mla2_c2_q(MLA2_C2_COLS * MLA2_C2_HEADS * MLA2_C2_LATENT);
    std::vector<u16> mla2_c2_cache(MLA2_C2_SLOTS * MLA2_C2_MAX_TOK * MLA2_C2_LATENT);
    std::vector<u64> iq2_grid(512);
    std::vector<u32> iq3_grid(256);
    std::vector<u8> y_all(BUCKET_PAIRS * y_row_bytes);
    std::vector<u32> gu_slots(MOE_PAIRS), bucket_slots(BUCKET_PAIRS);

    if (!read_exact(fin, sm_x.data(), sm_x.size() * 4)) return 10;
    if (!read_exact(fin, sm_w.data(), sm_w.size() * 4)) return 11;
    if (!read_exact(fin, sm_gate.data(), sm_gate.size() * 4)) return 12;
    if (!read_exact(fin, sm_up.data(), sm_up.size() * 4)) return 13;
    if (!read_exact(fin, hc_streams.data(), hc_streams.size() * 4)) return 14;
    if (!read_exact(fin, hc_mixes.data(), hc_mixes.size() * 4)) return 15;
    if (!read_exact(fin, hc_scale.data(), hc_scale.size() * 4)) return 16;
    if (!read_exact(fin, hc_base.data(), hc_base.size() * 4)) return 17;
    if (!read_exact(fin, dsa_slot_ids.data(), dsa_slot_ids.size() * 4)) return 18;
    if (!read_exact(fin, dsa_positions.data(), dsa_positions.size() * 4)) return 19;
    if (!read_exact(fin, qa_raw.data(), qa_raw.size() * 4)) return 20;
    if (!read_exact(fin, qa_norm.data(), qa_norm.size() * 4)) return 21;
    if (!read_exact(fin, kv_raw.data(), kv_raw.size() * 4)) return 22;
    if (!read_exact(fin, kv_norm.data(), kv_norm.size() * 4)) return 23;
    if (!read_exact(fin, idx_k_raw.data(), idx_k_raw.size() * 4)) return 24;
    if (!read_exact(fin, idx_k_norm.data(), idx_k_norm.size() * 4)) return 25;
    if (!read_exact(fin, idx_k_bias.data(), idx_k_bias.size() * 4)) return 26;
    if (!read_exact(fin, topk_scores.data(), topk_scores.size() * 4)) return 27;
    if (!read_exact(fin, topk_scores_nan.data(), topk_scores_nan.size() * 4)) return 28;
    if (!read_exact(fin, mla2_c1_slot_ids.data(), mla2_c1_slot_ids.size() * 4)) return 34;
    if (!read_exact(fin, mla2_c1_query_pos.data(), mla2_c1_query_pos.size() * 4)) return 35;
    if (!read_exact(fin, mla2_c1_sel_cnt.data(), mla2_c1_sel_cnt.size() * 4)) return 36;
    if (!read_exact(fin, mla2_c1_sel_toks.data(), mla2_c1_sel_toks.size() * 4)) return 37;
    if (!read_exact(fin, &mla2_c1_kq_scale, 4)) return 38;
    if (!read_exact(fin, mla2_c1_q.data(), mla2_c1_q.size() * 4)) return 39;
    if (!read_exact(fin, mla2_c1_cache.data(), mla2_c1_cache.size() * 2)) return 40;
    if (!read_exact(fin, mla2_c2_slot_ids.data(), mla2_c2_slot_ids.size() * 4)) return 41;
    if (!read_exact(fin, mla2_c2_query_pos.data(), mla2_c2_query_pos.size() * 4)) return 42;
    if (!read_exact(fin, mla2_c2_sel_cnt.data(), mla2_c2_sel_cnt.size() * 4)) return 43;
    if (!read_exact(fin, mla2_c2_sel_toks.data(), mla2_c2_sel_toks.size() * 4)) return 44;
    if (!read_exact(fin, &mla2_c2_kq_scale, 4)) return 45;
    if (!read_exact(fin, mla2_c2_q.data(), mla2_c2_q.size() * 4)) return 46;
    if (!read_exact(fin, mla2_c2_cache.data(), mla2_c2_cache.size() * 2)) return 47;
    if (!read_exact(fin, iq2_grid.data(), iq2_grid.size() * 8)) return 29;
    if (!read_exact(fin, iq3_grid.data(), iq3_grid.size() * 4)) return 30;
    if (!read_exact(fin, y_all.data(), y_all.size())) return 31;
    if (!read_exact(fin, gu_slots.data(), gu_slots.size() * 4)) return 32;
    if (!read_exact(fin, bucket_slots.data(), bucket_slots.size() * 4)) return 33;
    std::vector<float> hcc_y(HCC_COLS * HCC_HID), hcc_res(HCC_COLS * 4u * HCC_HID);
    std::vector<float> hcc_post(HCC_COLS * 4u), hcc_comb(HCC_COLS * 16u);
    if (!read_exact(fin, hcc_y.data(), hcc_y.size() * 4)) return 48;
    if (!read_exact(fin, hcc_res.data(), hcc_res.size() * 4)) return 49;
    if (!read_exact(fin, hcc_post.data(), hcc_post.size() * 4)) return 50;
    if (!read_exact(fin, hcc_comb.data(), hcc_comb.size() * 4)) return 51;

    // A. glm_small fused Q8_1 kernels
    std::vector<float> rms_w_out(SM_COLS * SM_N, 0.0f);
    std::vector<u8> rms_w_y(SM_COLS * (SM_N / 32u) * 36u, 0u);
    std::vector<u8> rms_u_y(SM_COLS * (SM_N / 32u) * 36u, 0u);
    launch(SM_COLS, 1u, 1u, 32u, 8u, [&]() {
        fwe_glm_rms_norm_q8_1(sm_x.data(), sm_w.data(), rms_w_out.data(), rms_w_y.data(), SM_N, SM_COLS, RMS_EPS, 1u, 1u);
    });
    launch(SM_COLS, 1u, 1u, 32u, 8u, [&]() {
        fwe_glm_rms_norm_q8_1(sm_x.data(), nullptr, nullptr, rms_u_y.data(), SM_N, SM_COLS, RMS_EPS, 0u, 0u);
    });
    std::vector<float> hc_post(SM_COLS * 4u, 0.0f), hc_comb(SM_COLS * 16u, 0.0f), hc_norm(SM_COLS * SM_HID, 0.0f);
    std::vector<u8> hc_y(SM_COLS * (SM_HID / 32u) * 36u, 0u);
    launch(SM_COLS, 1u, 1u, 32u, 8u, [&]() {
        fwe_glm_hc_pre_norm_q8_1(
            hc_streams.data(), hc_mixes.data(), hc_scale.data(), hc_base.data(), sm_w.data(),
            hc_post.data(), hc_comb.data(), hc_norm.data(), hc_y.data(),
            SM_HID, SM_COLS, HC_EPS, 20u, RMS_EPS
        );
    });
    std::vector<u8> sw_y(SM_COLS * (SM_N / 32u) * 36u, 0u);
    const u32 sw_blocks = (SM_N / 32u) * SM_COLS;
    launch((sw_blocks + 3u) / 4u, 1u, 1u, 32u, 4u, [&]() {
        fwe_glm_swiglu_clamp_q8_1(sm_gate.data(), sm_up.data(), sw_y.data(), SM_N, SM_COLS, SWIGLU_LIMIT);
    });
    write_f32_bits(fout, rms_w_out);
    write_u8(fout, rms_w_y);
    write_u8(fout, rms_u_y);
    write_f32_bits(fout, hc_post);
    write_f32_bits(fout, hc_comb);
    write_f32_bits(fout, hc_norm);
    write_u8(fout, hc_y);
    write_u8(fout, sw_y);
    {
        std::vector<float> hcc_out(HCC_COLS * 4u * HCC_HID, -55.0f);
        std::vector<u8> hcc_q(HCC_COLS * (4u * HCC_HID / 32u) * 36u, 0u);
        launch(HCC_COLS, 1u, 1u, 32u, 16u, [&]() {
            fwe_glm_hc_combine_rms_norm_q8_1(
                hcc_y.data(), hcc_res.data(), hcc_post.data(), hcc_comb.data(),
                hcc_out.data(), hcc_q.data(), HCC_HID, HCC_COLS, RMS_EPS
            );
        });
        write_f32_bits(fout, hcc_out);
        write_u8(fout, hcc_q);
    }

    // B. glm_mla_indexer new kernels
    std::vector<float> q_resid(DSA_COLS * Q_RANK, 0.0f), lat_cur(DSA_COLS * LATENT, 0.0f), idx_k(DSA_COLS * IDX_D, 0.0f);
    std::vector<u8> q_resid_y(DSA_COLS * (Q_RANK / 32u) * 36u, 0u);
    std::vector<u16> lat_cache(3u * SLOT_MAX_TOK * LATENT, 0u);
    launch(DSA_COLS, 3u, 1u, 32u, 4u, [&]() {
        fwe_glm_dsa_norms_q8_1(
            qa_raw.data(), qa_norm.data(), q_resid.data(), q_resid_y.data(),
            kv_raw.data(), kv_norm.data(), lat_cur.data(), lat_cache.data(),
            idx_k_raw.data(), idx_k_norm.data(), idx_k_bias.data(), idx_k.data(),
            dsa_slot_ids.data(), dsa_positions.data(),
            Q_RANK, LATENT, IDX_D, SLOT_MAX_TOK, DSA_COLS, RMS_EPS, HC_EPS
        );
    });
    write_f32_bits(fout, q_resid);
    write_u8(fout, q_resid_y);
    write_f32_bits(fout, lat_cur);
    write_u16(fout, lat_cache);
    write_f32_bits(fout, idx_k);

    std::vector<u32> tk_toks(DSA_COLS * TOPK_SEL_STRIDE, 0u), tk_cnt(DSA_COLS, 0u);
    std::vector<u32> tk_status(2u * DSA_COLS, 0u), tk_zero_status(2u * DSA_COLS, 0u);
    for (int r = 0; r < 2; ++r) {
        launch(DSA_COLS, 1u, 1u, 32u, 1u, [&]() {
            fwe_glm_indexer_topk_select_accum(
                topk_scores.data(), dsa_positions.data(), tk_toks.data(), tk_cnt.data(),
                tk_status.data(), TOPK_BUDGET, TOPK_STRIDE, TOPK_SEL_STRIDE, DSA_COLS
            );
        });
    }
    launch(DSA_COLS, 1u, 1u, 32u, 1u, [&]() {
        fwe_glm_indexer_topk_select_accum(
            topk_scores_nan.data(), dsa_positions.data(), tk_toks.data(), tk_cnt.data(),
            tk_status.data(), TOPK_BUDGET, TOPK_STRIDE, TOPK_SEL_STRIDE, DSA_COLS
        );
    });
    launch(DSA_COLS, 1u, 1u, 32u, 1u, [&]() {
        fwe_glm_indexer_topk_select_accum(
            topk_scores.data(), dsa_positions.data(), tk_toks.data(), tk_cnt.data(),
            tk_status.data(), TOPK_BUDGET, TOPK_STRIDE, TOPK_SEL_STRIDE, DSA_COLS
        );
    });
    std::vector<u32> tk_cnt_z(DSA_COLS, 99u);
    launch(DSA_COLS, 1u, 1u, 32u, 1u, [&]() {
        fwe_glm_indexer_topk_select_accum(
            topk_scores.data(), dsa_positions.data(), tk_toks.data(), tk_cnt_z.data(),
            tk_zero_status.data(), 0u, TOPK_STRIDE, TOPK_SEL_STRIDE, DSA_COLS
        );
    });
    write_u32(fout, tk_cnt);
    write_u32(fout, tk_status);
    write_u32(fout, tk_zero_status);

    // B2. 2-stage parallel MLA attention (`fwe_glm_mla_scores_f32` -> `fwe_glm_mla_combine_q8_1`)
    {
        std::vector<float> c1_scores(MLA2_C1_COLS * MLA2_C1_HEADS * MLA2_C1_SEL_STRIDE, -99.0f);
        std::vector<float> c1_out_q1(MLA2_C1_COLS * MLA2_C1_HEADS * MLA2_C1_LATENT, -77.0f);
        std::vector<float> c1_out_q0(MLA2_C1_COLS * MLA2_C1_HEADS * MLA2_C1_LATENT, -77.0f);
        const size_t c1_y_len = (size_t)MLA2_C1_COLS * MLA2_C1_HEADS * (MLA2_C1_LATENT / 32u) * 36u;
        std::vector<u8> c1_y_q1(c1_y_len, 0xa5u);
        std::vector<u8> c1_y_q0(c1_y_len, 0xa5u);
        std::vector<u32> c1_status(MLA2_C1_COLS, 0u);
        launch((MLA2_C1_SEL_ACTIVE + 7u) / 8u, (MLA2_C1_HEADS + 7u) / 8u, MLA2_C1_COLS, 32u, 8u, [&]() {
            fwe_glm_mla_scores_f32(
                mla2_c1_q.data(), mla2_c1_cache.data(), mla2_c1_slot_ids.data(),
                mla2_c1_query_pos.data(), mla2_c1_sel_toks.data(), mla2_c1_sel_cnt.data(),
                c1_scores.data(), c1_status.data(), MLA2_C1_HEADS, MLA2_C1_LATENT, MLA2_C1_MAX_TOK,
                MLA2_C1_SEL_STRIDE, MLA2_C1_SEL_ACTIVE, mla2_c1_kq_scale, MLA2_C1_COLS
            );
        });
        launch(MLA2_C1_HEADS, MLA2_C1_COLS, 1u, 32u, MLA2_C1_LATENT / 32u, [&]() {
            fwe_glm_mla_combine_q8_1(
                c1_scores.data(), mla2_c1_cache.data(), mla2_c1_slot_ids.data(),
                mla2_c1_sel_toks.data(), mla2_c1_sel_cnt.data(), c1_out_q1.data(), c1_y_q1.data(),
                MLA2_C1_HEADS, MLA2_C1_LATENT, MLA2_C1_MAX_TOK,
                MLA2_C1_SEL_STRIDE, MLA2_C1_SEL_ACTIVE, MLA2_C1_COLS, 1u
            );
        });
        launch(MLA2_C1_HEADS, MLA2_C1_COLS, 1u, 32u, MLA2_C1_LATENT / 32u, [&]() {
            fwe_glm_mla_combine_q8_1(
                c1_scores.data(), mla2_c1_cache.data(), mla2_c1_slot_ids.data(),
                mla2_c1_sel_toks.data(), mla2_c1_sel_cnt.data(), c1_out_q0.data(), c1_y_q0.data(),
                MLA2_C1_HEADS, MLA2_C1_LATENT, MLA2_C1_MAX_TOK,
                MLA2_C1_SEL_STRIDE, MLA2_C1_SEL_ACTIVE, MLA2_C1_COLS, 0u
            );
        });
        write_f32_bits(fout, c1_out_q1);
        write_u8(fout, c1_y_q1);
        write_f32_bits(fout, c1_out_q0);
        write_u8(fout, c1_y_q0);

        std::vector<float> c2_scores(MLA2_C2_COLS * MLA2_C2_HEADS * MLA2_C2_SEL_STRIDE, -99.0f);
        std::vector<float> c2_out_q1(MLA2_C2_COLS * MLA2_C2_HEADS * MLA2_C2_LATENT, -77.0f);
        std::vector<float> c2_out_q0(MLA2_C2_COLS * MLA2_C2_HEADS * MLA2_C2_LATENT, -77.0f);
        const size_t c2_y_len = (size_t)MLA2_C2_COLS * MLA2_C2_HEADS * (MLA2_C2_LATENT / 32u) * 36u;
        std::vector<u8> c2_y_q1(c2_y_len, 0xa5u);
        std::vector<u8> c2_y_q0(c2_y_len, 0xa5u);
        std::vector<u32> c2_status(MLA2_C2_COLS, 0u);
        launch((MLA2_C2_SEL_ACTIVE + 7u) / 8u, (MLA2_C2_HEADS + 7u) / 8u, MLA2_C2_COLS, 32u, 8u, [&]() {
            fwe_glm_mla_scores_f32(
                mla2_c2_q.data(), mla2_c2_cache.data(), mla2_c2_slot_ids.data(),
                mla2_c2_query_pos.data(), mla2_c2_sel_toks.data(), mla2_c2_sel_cnt.data(),
                c2_scores.data(), c2_status.data(), MLA2_C2_HEADS, MLA2_C2_LATENT, MLA2_C2_MAX_TOK,
                MLA2_C2_SEL_STRIDE, MLA2_C2_SEL_ACTIVE, mla2_c2_kq_scale, MLA2_C2_COLS
            );
        });
        launch(MLA2_C2_HEADS, MLA2_C2_COLS, 1u, 32u, MLA2_C2_LATENT / 32u, [&]() {
            fwe_glm_mla_combine_q8_1(
                c2_scores.data(), mla2_c2_cache.data(), mla2_c2_slot_ids.data(),
                mla2_c2_sel_toks.data(), mla2_c2_sel_cnt.data(), c2_out_q1.data(), c2_y_q1.data(),
                MLA2_C2_HEADS, MLA2_C2_LATENT, MLA2_C2_MAX_TOK,
                MLA2_C2_SEL_STRIDE, MLA2_C2_SEL_ACTIVE, MLA2_C2_COLS, 1u
            );
        });
        launch(MLA2_C2_HEADS, MLA2_C2_COLS, 1u, 32u, MLA2_C2_LATENT / 32u, [&]() {
            fwe_glm_mla_combine_q8_1(
                c2_scores.data(), mla2_c2_cache.data(), mla2_c2_slot_ids.data(),
                mla2_c2_sel_toks.data(), mla2_c2_sel_cnt.data(), c2_out_q0.data(), c2_y_q0.data(),
                MLA2_C2_HEADS, MLA2_C2_LATENT, MLA2_C2_MAX_TOK,
                MLA2_C2_SEL_STRIDE, MLA2_C2_SEL_ACTIVE, MLA2_C2_COLS, 0u
            );
        });
        write_f32_bits(fout, c2_out_q1);
        write_u8(fout, c2_y_q1);
        write_f32_bits(fout, c2_out_q0);
        write_u8(fout, c2_y_q0);

        // Launch-bound check: a grid sized for 16 tokens raises the sticky status on column 0.
        write_u32(fout, c1_status);
        std::vector<float> ov_scores(MLA2_C1_COLS * MLA2_C1_HEADS * MLA2_C1_SEL_STRIDE, -99.0f);
        std::vector<u32> ov_status(MLA2_C1_COLS, 0u);
        launch(2u, (MLA2_C1_HEADS + 7u) / 8u, MLA2_C1_COLS, 32u, 8u, [&]() {
            fwe_glm_mla_scores_f32(
                mla2_c1_q.data(), mla2_c1_cache.data(), mla2_c1_slot_ids.data(),
                mla2_c1_query_pos.data(), mla2_c1_sel_toks.data(), mla2_c1_sel_cnt.data(),
                ov_scores.data(), ov_status.data(), MLA2_C1_HEADS, MLA2_C1_LATENT, MLA2_C1_MAX_TOK,
                MLA2_C1_SEL_STRIDE, 16u, mla2_c1_kq_scale, MLA2_C1_COLS
            );
        });
        write_u32(fout, ov_status);

        // 8-head LDS-shared attend (wide-launch path) on both fixtures, Q8_1 on and off.
        std::vector<float> k1_out_q1(c1_out_q1.size(), -77.0f), k1_out_q0(c1_out_q1.size(), -77.0f);
        std::vector<u8> k1_y_q1(c1_y_len, 0xa5u), k1_y_q0(c1_y_len, 0xa5u);
        for (u32 wq = 0u; wq < 2u; ++wq) {
            launch((MLA2_C1_HEADS + 7u) / 8u, MLA2_C1_COLS, 1u, 32u, 8u, [&]() {
                fwe_glm_mla_attend_cta_q8_1(
                    mla2_c1_q.data(), mla2_c1_cache.data(), mla2_c1_slot_ids.data(),
                    mla2_c1_query_pos.data(), mla2_c1_sel_toks.data(), mla2_c1_sel_cnt.data(),
                    wq ? k1_out_q1.data() : k1_out_q0.data(), wq ? k1_y_q1.data() : k1_y_q0.data(),
                    MLA2_C1_HEADS, MLA2_C1_LATENT, MLA2_C1_MAX_TOK, MLA2_C1_SEL_STRIDE,
                    mla2_c1_kq_scale, MLA2_C1_COLS, wq
                );
            });
        }
        write_f32_bits(fout, k1_out_q1);
        write_u8(fout, k1_y_q1);
        write_f32_bits(fout, k1_out_q0);
        write_u8(fout, k1_y_q0);
        std::vector<float> k2_out_q1(c2_out_q1.size(), -77.0f), k2_out_q0(c2_out_q1.size(), -77.0f);
        std::vector<u8> k2_y_q1(c2_y_len, 0xa5u), k2_y_q0(c2_y_len, 0xa5u);
        for (u32 wq = 0u; wq < 2u; ++wq) {
            launch((MLA2_C2_HEADS + 7u) / 8u, MLA2_C2_COLS, 1u, 32u, 8u, [&]() {
                fwe_glm_mla_attend_cta_q8_1(
                    mla2_c2_q.data(), mla2_c2_cache.data(), mla2_c2_slot_ids.data(),
                    mla2_c2_query_pos.data(), mla2_c2_sel_toks.data(), mla2_c2_sel_cnt.data(),
                    wq ? k2_out_q1.data() : k2_out_q0.data(), wq ? k2_y_q1.data() : k2_y_q0.data(),
                    MLA2_C2_HEADS, MLA2_C2_LATENT, MLA2_C2_MAX_TOK, MLA2_C2_SEL_STRIDE,
                    mla2_c2_kq_scale, MLA2_C2_COLS, wq
                );
            });
        }
        write_f32_bits(fout, k2_out_q1);
        write_u8(fout, k2_y_q1);
        write_f32_bits(fout, k2_out_q0);
        write_u8(fout, k2_y_q0);
    }

    // Build MoE tile buckets once
    std::vector<u32> b_pairs(BUCKET_PAIRS, 0u), t_exp(BUCKET_MAX_TILES, 0u),
                     t_start(BUCKET_MAX_TILES, 0u), t_cnt(BUCKET_MAX_TILES, 0u);
    u32 total_tiles = 0u;
    launch(1u, 1u, 1u, 256u, 1u, [&]() {
        fwe_glm_moe_build_tile_buckets(
            bucket_slots.data(), b_pairs.data(), t_exp.data(), t_start.data(), t_cnt.data(),
            &total_tiles, BUCKET_PAIRS, MOE_SLOTS, BUCKET_MAX_TILES
        );
    });
    if (total_tiles != 5u) return 50;

    // C. All 9 quant formats: multi_gemv, gate_up, head_gemv, head_int8_tile, moe_int8_tile
    for (int fi = 0; fi < 9; ++fi) {
        u64 slot_stride = 0, bank_len = 0;
        if (!read_exact(fin, &slot_stride, 8)) return 60;
        if (!read_exact(fin, &bank_len, 8)) return 61;
        std::vector<u8> bank((size_t)bank_len), bank_up((size_t)bank_len);
        if (!read_exact(fin, bank.data(), bank.size())) return 62;
        if (!read_exact(fin, bank_up.data(), bank_up.size())) return 63;

        // 1. fwe_glm_multi_gemv_*_k_col
        const u8* mw[6] = {
            bank.data() + 0 * slot_stride, bank.data() + 1 * slot_stride,
            bank.data() + 2 * slot_stride, bank.data() + 3 * slot_stride,
            bank.data() + 4 * slot_stride, bank_up.data() + 0 * slot_stride
        };
        std::vector<float> mo[6];
        for (int m = 0; m < 6; ++m) mo[m].assign(MULTI_K * MULTI_OUTS[m], -77.0f);
        launch((MULTI_ENDS[5] + 3u) / 4u, 1u, 1u, 32u, 4u, [&]() {
            switch (fi) {
                case 0: fwe_glm_multi_gemv_q8_0_k_col(mw[0], mo[0].data(), MULTI_ENDS[0], mw[1], mo[1].data(), MULTI_ENDS[1], mw[2], mo[2].data(), MULTI_ENDS[2], mw[3], mo[3].data(), MULTI_ENDS[3], mw[4], mo[4].data(), MULTI_ENDS[4], mw[5], mo[5].data(), MULTI_ENDS[5], y_all.data(), 6u, IN_DIM, MULTI_K); break;
                case 1: fwe_glm_multi_gemv_q4_k_k_col(mw[0], mo[0].data(), MULTI_ENDS[0], mw[1], mo[1].data(), MULTI_ENDS[1], mw[2], mo[2].data(), MULTI_ENDS[2], mw[3], mo[3].data(), MULTI_ENDS[3], mw[4], mo[4].data(), MULTI_ENDS[4], mw[5], mo[5].data(), MULTI_ENDS[5], y_all.data(), 6u, IN_DIM, MULTI_K); break;
                case 2: fwe_glm_multi_gemv_q5_k_k_col(mw[0], mo[0].data(), MULTI_ENDS[0], mw[1], mo[1].data(), MULTI_ENDS[1], mw[2], mo[2].data(), MULTI_ENDS[2], mw[3], mo[3].data(), MULTI_ENDS[3], mw[4], mo[4].data(), MULTI_ENDS[4], mw[5], mo[5].data(), MULTI_ENDS[5], y_all.data(), 6u, IN_DIM, MULTI_K); break;
                case 3: fwe_glm_multi_gemv_q6_k_k_col(mw[0], mo[0].data(), MULTI_ENDS[0], mw[1], mo[1].data(), MULTI_ENDS[1], mw[2], mo[2].data(), MULTI_ENDS[2], mw[3], mo[3].data(), MULTI_ENDS[3], mw[4], mo[4].data(), MULTI_ENDS[4], mw[5], mo[5].data(), MULTI_ENDS[5], y_all.data(), 6u, IN_DIM, MULTI_K); break;
                case 4: fwe_glm_multi_gemv_q2_k_k_col(mw[0], mo[0].data(), MULTI_ENDS[0], mw[1], mo[1].data(), MULTI_ENDS[1], mw[2], mo[2].data(), MULTI_ENDS[2], mw[3], mo[3].data(), MULTI_ENDS[3], mw[4], mo[4].data(), MULTI_ENDS[4], mw[5], mo[5].data(), MULTI_ENDS[5], y_all.data(), 6u, IN_DIM, MULTI_K); break;
                case 5: fwe_glm_multi_gemv_q3_k_k_col(mw[0], mo[0].data(), MULTI_ENDS[0], mw[1], mo[1].data(), MULTI_ENDS[1], mw[2], mo[2].data(), MULTI_ENDS[2], mw[3], mo[3].data(), MULTI_ENDS[3], mw[4], mo[4].data(), MULTI_ENDS[4], mw[5], mo[5].data(), MULTI_ENDS[5], y_all.data(), 6u, IN_DIM, MULTI_K); break;
                case 6: fwe_glm_multi_gemv_iq2_xs_k_col(mw[0], mo[0].data(), MULTI_ENDS[0], mw[1], mo[1].data(), MULTI_ENDS[1], mw[2], mo[2].data(), MULTI_ENDS[2], mw[3], mo[3].data(), MULTI_ENDS[3], mw[4], mo[4].data(), MULTI_ENDS[4], mw[5], mo[5].data(), MULTI_ENDS[5], iq2_grid.data(), y_all.data(), 6u, IN_DIM, MULTI_K); break;
                case 7: fwe_glm_multi_gemv_iq3_xxs_k_col(mw[0], mo[0].data(), MULTI_ENDS[0], mw[1], mo[1].data(), MULTI_ENDS[1], mw[2], mo[2].data(), MULTI_ENDS[2], mw[3], mo[3].data(), MULTI_ENDS[3], mw[4], mo[4].data(), MULTI_ENDS[4], mw[5], mo[5].data(), MULTI_ENDS[5], iq3_grid.data(), y_all.data(), 6u, IN_DIM, MULTI_K); break;
                case 8: fwe_glm_multi_gemv_iq4_xs_k_col(mw[0], mo[0].data(), MULTI_ENDS[0], mw[1], mo[1].data(), MULTI_ENDS[1], mw[2], mo[2].data(), MULTI_ENDS[2], mw[3], mo[3].data(), MULTI_ENDS[3], mw[4], mo[4].data(), MULTI_ENDS[4], mw[5], mo[5].data(), MULTI_ENDS[5], y_all.data(), 6u, IN_DIM, MULTI_K); break;
                default: break;
            }
        });
        for (int m = 0; m < 6; ++m) write_f32_bits(fout, mo[m]);

        // 1b. fwe_glm_multi_gemv_*_k1 / fwe_glm_gemv_*_k1 on column 0 of `y_all`.
        const u32 k1_rows = (fi >= 6u) ? 16u : 8u;
        std::vector<float> mk[6];
        for (int m = 0; m < 6; ++m) mk[m].assign(MULTI_OUTS[m], -77.0f);
        launch((MULTI_ENDS[5] + k1_rows - 1u) / k1_rows, 1u, 1u, 32u, 4u, [&]() {
            switch (fi) {
                case 0: fwe_glm_multi_gemv_q8_0_k1(mw[0], mk[0].data(), MULTI_ENDS[0], mw[1], mk[1].data(), MULTI_ENDS[1], mw[2], mk[2].data(), MULTI_ENDS[2], mw[3], mk[3].data(), MULTI_ENDS[3], mw[4], mk[4].data(), MULTI_ENDS[4], mw[5], mk[5].data(), MULTI_ENDS[5], y_all.data(), 6u, IN_DIM); break;
                case 1: fwe_glm_multi_gemv_q4_k_k1(mw[0], mk[0].data(), MULTI_ENDS[0], mw[1], mk[1].data(), MULTI_ENDS[1], mw[2], mk[2].data(), MULTI_ENDS[2], mw[3], mk[3].data(), MULTI_ENDS[3], mw[4], mk[4].data(), MULTI_ENDS[4], mw[5], mk[5].data(), MULTI_ENDS[5], y_all.data(), 6u, IN_DIM); break;
                case 2: fwe_glm_multi_gemv_q5_k_k1(mw[0], mk[0].data(), MULTI_ENDS[0], mw[1], mk[1].data(), MULTI_ENDS[1], mw[2], mk[2].data(), MULTI_ENDS[2], mw[3], mk[3].data(), MULTI_ENDS[3], mw[4], mk[4].data(), MULTI_ENDS[4], mw[5], mk[5].data(), MULTI_ENDS[5], y_all.data(), 6u, IN_DIM); break;
                case 3: fwe_glm_multi_gemv_q6_k_k1(mw[0], mk[0].data(), MULTI_ENDS[0], mw[1], mk[1].data(), MULTI_ENDS[1], mw[2], mk[2].data(), MULTI_ENDS[2], mw[3], mk[3].data(), MULTI_ENDS[3], mw[4], mk[4].data(), MULTI_ENDS[4], mw[5], mk[5].data(), MULTI_ENDS[5], y_all.data(), 6u, IN_DIM); break;
                case 4: fwe_glm_multi_gemv_q2_k_k1(mw[0], mk[0].data(), MULTI_ENDS[0], mw[1], mk[1].data(), MULTI_ENDS[1], mw[2], mk[2].data(), MULTI_ENDS[2], mw[3], mk[3].data(), MULTI_ENDS[3], mw[4], mk[4].data(), MULTI_ENDS[4], mw[5], mk[5].data(), MULTI_ENDS[5], y_all.data(), 6u, IN_DIM); break;
                case 5: fwe_glm_multi_gemv_q3_k_k1(mw[0], mk[0].data(), MULTI_ENDS[0], mw[1], mk[1].data(), MULTI_ENDS[1], mw[2], mk[2].data(), MULTI_ENDS[2], mw[3], mk[3].data(), MULTI_ENDS[3], mw[4], mk[4].data(), MULTI_ENDS[4], mw[5], mk[5].data(), MULTI_ENDS[5], y_all.data(), 6u, IN_DIM); break;
                case 6: fwe_glm_multi_gemv_iq2_xs_k1(mw[0], mk[0].data(), MULTI_ENDS[0], mw[1], mk[1].data(), MULTI_ENDS[1], mw[2], mk[2].data(), MULTI_ENDS[2], mw[3], mk[3].data(), MULTI_ENDS[3], mw[4], mk[4].data(), MULTI_ENDS[4], mw[5], mk[5].data(), MULTI_ENDS[5], iq2_grid.data(), y_all.data(), 6u, IN_DIM); break;
                case 7: fwe_glm_multi_gemv_iq3_xxs_k1(mw[0], mk[0].data(), MULTI_ENDS[0], mw[1], mk[1].data(), MULTI_ENDS[1], mw[2], mk[2].data(), MULTI_ENDS[2], mw[3], mk[3].data(), MULTI_ENDS[3], mw[4], mk[4].data(), MULTI_ENDS[4], mw[5], mk[5].data(), MULTI_ENDS[5], iq3_grid.data(), y_all.data(), 6u, IN_DIM); break;
                case 8: fwe_glm_multi_gemv_iq4_xs_k1(mw[0], mk[0].data(), MULTI_ENDS[0], mw[1], mk[1].data(), MULTI_ENDS[1], mw[2], mk[2].data(), MULTI_ENDS[2], mw[3], mk[3].data(), MULTI_ENDS[3], mw[4], mk[4].data(), MULTI_ENDS[4], mw[5], mk[5].data(), MULTI_ENDS[5], y_all.data(), 6u, IN_DIM); break;
                default: break;
            }
        });
        for (int m = 0; m < 6; ++m) write_f32_bits(fout, mk[m]);
        for (int m = 2; m <= 3; ++m) {
            std::vector<float> gk(MULTI_OUTS[m], -77.0f);
            launch((MULTI_OUTS[m] + k1_rows - 1u) / k1_rows, 1u, 1u, 32u, 4u, [&]() {
                switch (fi) {
                    case 0: fwe_glm_gemv_q8_0_k1(mw[m], y_all.data(), gk.data(), IN_DIM, MULTI_OUTS[m]); break;
                    case 1: fwe_glm_gemv_q4_k_k1(mw[m], y_all.data(), gk.data(), IN_DIM, MULTI_OUTS[m]); break;
                    case 2: fwe_glm_gemv_q5_k_k1(mw[m], y_all.data(), gk.data(), IN_DIM, MULTI_OUTS[m]); break;
                    case 3: fwe_glm_gemv_q6_k_k1(mw[m], y_all.data(), gk.data(), IN_DIM, MULTI_OUTS[m]); break;
                    case 4: fwe_glm_gemv_q2_k_k1(mw[m], y_all.data(), gk.data(), IN_DIM, MULTI_OUTS[m]); break;
                    case 5: fwe_glm_gemv_q3_k_k1(mw[m], y_all.data(), gk.data(), IN_DIM, MULTI_OUTS[m]); break;
                    case 6: fwe_glm_gemv_iq2_xs_k1(mw[m], iq2_grid.data(), y_all.data(), gk.data(), IN_DIM, MULTI_OUTS[m]); break;
                    case 7: fwe_glm_gemv_iq3_xxs_k1(mw[m], iq3_grid.data(), y_all.data(), gk.data(), IN_DIM, MULTI_OUTS[m]); break;
                    case 8: fwe_glm_gemv_iq4_xs_k1(mw[m], y_all.data(), gk.data(), IN_DIM, MULTI_OUTS[m]); break;
                    default: break;
                }
            });
            write_f32_bits(fout, gk);
        }

        // 2. fwe_glm_moe_gemv_gate_up_*
        std::vector<float> gu_g(MOE_PAIRS * OUT_DIM, -77.0f), gu_u(MOE_PAIRS * OUT_DIM, -77.0f);
        launch((OUT_DIM + 3u) / 4u, MOE_PAIRS, 2u, 32u, 4u, [&]() {
            switch (fi) {
                case 0: fwe_glm_moe_gemv_gate_up_q8_0(bank.data(), bank_up.data(), gu_slots.data(), y_all.data(), gu_g.data(), gu_u.data(), slot_stride, slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K); break;
                case 1: fwe_glm_moe_gemv_gate_up_q4_k(bank.data(), bank_up.data(), gu_slots.data(), y_all.data(), gu_g.data(), gu_u.data(), slot_stride, slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K); break;
                case 2: fwe_glm_moe_gemv_gate_up_q5_k(bank.data(), bank_up.data(), gu_slots.data(), y_all.data(), gu_g.data(), gu_u.data(), slot_stride, slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K); break;
                case 3: fwe_glm_moe_gemv_gate_up_q6_k(bank.data(), bank_up.data(), gu_slots.data(), y_all.data(), gu_g.data(), gu_u.data(), slot_stride, slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K); break;
                case 4: fwe_glm_moe_gemv_gate_up_q2_k(bank.data(), bank_up.data(), gu_slots.data(), y_all.data(), gu_g.data(), gu_u.data(), slot_stride, slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K); break;
                case 5: fwe_glm_moe_gemv_gate_up_q3_k(bank.data(), bank_up.data(), gu_slots.data(), y_all.data(), gu_g.data(), gu_u.data(), slot_stride, slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K); break;
                case 6: fwe_glm_moe_gemv_gate_up_iq2_xs(bank.data(), bank_up.data(), iq2_grid.data(), gu_slots.data(), y_all.data(), gu_g.data(), gu_u.data(), slot_stride, slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K); break;
                case 7: fwe_glm_moe_gemv_gate_up_iq3_xxs(bank.data(), bank_up.data(), iq3_grid.data(), gu_slots.data(), y_all.data(), gu_g.data(), gu_u.data(), slot_stride, slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K); break;
                case 8: fwe_glm_moe_gemv_gate_up_iq4_xs(bank.data(), bank_up.data(), gu_slots.data(), y_all.data(), gu_g.data(), gu_u.data(), slot_stride, slot_stride, IN_DIM, OUT_DIM, MOE_N_COLS, MOE_TOP_K); break;
                default: break;
            }
        });
        write_f32_bits(fout, gu_g);
        write_f32_bits(fout, gu_u);

        // 3. fwe_glm_head_gemv_*
        std::vector<float> hg_out(HEAD_COLS_GEMV * HEAD_N_HEADS * OUT_DIM, -77.0f);
        launch((OUT_DIM + 3u) / 4u, HEAD_N_HEADS, 1u, 32u, 4u, [&]() {
            switch (fi) {
                case 0: fwe_glm_head_gemv_q8_0(bank.data(), y_all.data(), hg_out.data(), slot_stride, IN_DIM, OUT_DIM, HEAD_COLS_GEMV, HEAD_N_HEADS); break;
                case 1: fwe_glm_head_gemv_q4_k(bank.data(), y_all.data(), hg_out.data(), slot_stride, IN_DIM, OUT_DIM, HEAD_COLS_GEMV, HEAD_N_HEADS); break;
                case 2: fwe_glm_head_gemv_q5_k(bank.data(), y_all.data(), hg_out.data(), slot_stride, IN_DIM, OUT_DIM, HEAD_COLS_GEMV, HEAD_N_HEADS); break;
                case 3: fwe_glm_head_gemv_q6_k(bank.data(), y_all.data(), hg_out.data(), slot_stride, IN_DIM, OUT_DIM, HEAD_COLS_GEMV, HEAD_N_HEADS); break;
                case 4: fwe_glm_head_gemv_q2_k(bank.data(), y_all.data(), hg_out.data(), slot_stride, IN_DIM, OUT_DIM, HEAD_COLS_GEMV, HEAD_N_HEADS); break;
                case 5: fwe_glm_head_gemv_q3_k(bank.data(), y_all.data(), hg_out.data(), slot_stride, IN_DIM, OUT_DIM, HEAD_COLS_GEMV, HEAD_N_HEADS); break;
                case 6: fwe_glm_head_gemv_iq2_xs(bank.data(), iq2_grid.data(), y_all.data(), hg_out.data(), slot_stride, IN_DIM, OUT_DIM, HEAD_COLS_GEMV, HEAD_N_HEADS); break;
                case 7: fwe_glm_head_gemv_iq3_xxs(bank.data(), iq3_grid.data(), y_all.data(), hg_out.data(), slot_stride, IN_DIM, OUT_DIM, HEAD_COLS_GEMV, HEAD_N_HEADS); break;
                case 8: fwe_glm_head_gemv_iq4_xs(bank.data(), y_all.data(), hg_out.data(), slot_stride, IN_DIM, OUT_DIM, HEAD_COLS_GEMV, HEAD_N_HEADS); break;
                default: break;
            }
        });
        write_f32_bits(fout, hg_out);

        // 4. fwe_glm_head_int8_tile_*
        std::vector<float> ht_out(HEAD_COLS_TILE * HEAD_N_HEADS * OUT_DIM, -77.0f);
        launch((OUT_DIM + 63u) / 64u, (HEAD_COLS_TILE + 63u) / 64u, HEAD_N_HEADS, 32u, 8u, [&]() {
            switch (fi) {
                case 0: fwe_glm_head_int8_tile_q8_0(bank.data(), y_all.data(), ht_out.data(), slot_stride, IN_DIM, OUT_DIM, HEAD_COLS_TILE, HEAD_N_HEADS); break;
                case 1: fwe_glm_head_int8_tile_q4_k(bank.data(), y_all.data(), ht_out.data(), slot_stride, IN_DIM, OUT_DIM, HEAD_COLS_TILE, HEAD_N_HEADS); break;
                case 2: fwe_glm_head_int8_tile_q5_k(bank.data(), y_all.data(), ht_out.data(), slot_stride, IN_DIM, OUT_DIM, HEAD_COLS_TILE, HEAD_N_HEADS); break;
                case 3: fwe_glm_head_int8_tile_q6_k(bank.data(), y_all.data(), ht_out.data(), slot_stride, IN_DIM, OUT_DIM, HEAD_COLS_TILE, HEAD_N_HEADS); break;
                case 4: fwe_glm_head_int8_tile_q2_k(bank.data(), y_all.data(), ht_out.data(), slot_stride, IN_DIM, OUT_DIM, HEAD_COLS_TILE, HEAD_N_HEADS); break;
                case 5: fwe_glm_head_int8_tile_q3_k(bank.data(), y_all.data(), ht_out.data(), slot_stride, IN_DIM, OUT_DIM, HEAD_COLS_TILE, HEAD_N_HEADS); break;
                case 6: fwe_glm_head_int8_tile_iq2_xs(bank.data(), iq2_grid.data(), y_all.data(), ht_out.data(), slot_stride, IN_DIM, OUT_DIM, HEAD_COLS_TILE, HEAD_N_HEADS); break;
                case 7: fwe_glm_head_int8_tile_iq3_xxs(bank.data(), iq3_grid.data(), y_all.data(), ht_out.data(), slot_stride, IN_DIM, OUT_DIM, HEAD_COLS_TILE, HEAD_N_HEADS); break;
                case 8: fwe_glm_head_int8_tile_iq4_xs(bank.data(), y_all.data(), ht_out.data(), slot_stride, IN_DIM, OUT_DIM, HEAD_COLS_TILE, HEAD_N_HEADS); break;
                default: break;
            }
        });
        write_f32_bits(fout, ht_out);

        // 5. fwe_glm_moe_int8_tile_* (act_per_slot = 0 and 1)
        for (u32 aps = 0u; aps <= 1u; ++aps) {
            std::vector<float> mt_out(BUCKET_PAIRS * OUT_DIM, -77.0f);
            launch((OUT_DIM + 63u) / 64u, BUCKET_MAX_TILES, 1u, 32u, 8u, [&]() {
                switch (fi) {
                    case 0: fwe_glm_moe_int8_tile_q8_0(bank.data(), y_all.data(), b_pairs.data(), t_exp.data(), t_start.data(), t_cnt.data(), &total_tiles, mt_out.data(), slot_stride, IN_DIM, OUT_DIM, MOE_TOP_K, aps); break;
                    case 1: fwe_glm_moe_int8_tile_q4_k(bank.data(), y_all.data(), b_pairs.data(), t_exp.data(), t_start.data(), t_cnt.data(), &total_tiles, mt_out.data(), slot_stride, IN_DIM, OUT_DIM, MOE_TOP_K, aps); break;
                    case 2: fwe_glm_moe_int8_tile_q5_k(bank.data(), y_all.data(), b_pairs.data(), t_exp.data(), t_start.data(), t_cnt.data(), &total_tiles, mt_out.data(), slot_stride, IN_DIM, OUT_DIM, MOE_TOP_K, aps); break;
                    case 3: fwe_glm_moe_int8_tile_q6_k(bank.data(), y_all.data(), b_pairs.data(), t_exp.data(), t_start.data(), t_cnt.data(), &total_tiles, mt_out.data(), slot_stride, IN_DIM, OUT_DIM, MOE_TOP_K, aps); break;
                    case 4: fwe_glm_moe_int8_tile_q2_k(bank.data(), y_all.data(), b_pairs.data(), t_exp.data(), t_start.data(), t_cnt.data(), &total_tiles, mt_out.data(), slot_stride, IN_DIM, OUT_DIM, MOE_TOP_K, aps); break;
                    case 5: fwe_glm_moe_int8_tile_q3_k(bank.data(), y_all.data(), b_pairs.data(), t_exp.data(), t_start.data(), t_cnt.data(), &total_tiles, mt_out.data(), slot_stride, IN_DIM, OUT_DIM, MOE_TOP_K, aps); break;
                    case 6: fwe_glm_moe_int8_tile_iq2_xs(bank.data(), iq2_grid.data(), y_all.data(), b_pairs.data(), t_exp.data(), t_start.data(), t_cnt.data(), &total_tiles, mt_out.data(), slot_stride, IN_DIM, OUT_DIM, MOE_TOP_K, aps); break;
                    case 7: fwe_glm_moe_int8_tile_iq3_xxs(bank.data(), iq3_grid.data(), y_all.data(), b_pairs.data(), t_exp.data(), t_start.data(), t_cnt.data(), &total_tiles, mt_out.data(), slot_stride, IN_DIM, OUT_DIM, MOE_TOP_K, aps); break;
                    case 8: fwe_glm_moe_int8_tile_iq4_xs(bank.data(), y_all.data(), b_pairs.data(), t_exp.data(), t_start.data(), t_cnt.data(), &total_tiles, mt_out.data(), slot_stride, IN_DIM, OUT_DIM, MOE_TOP_K, aps); break;
                    default: break;
                }
            });
            write_f32_bits(fout, mt_out);
        }

        // 6. 16-warp fwe_glm_moe_gate_up_swiglu_q8_1_* (`block = (32, 16, 1)`)
        u64 fused_stride = 0, fbank_len = 0;
        if (!read_exact(fin, &fused_stride, 8)) return 64;
        if (!read_exact(fin, &fbank_len, 8)) return 65;
        std::vector<u8> fbank((size_t)fbank_len), fbank_up((size_t)fbank_len);
        if (!read_exact(fin, fbank.data(), fbank.size())) return 66;
        if (!read_exact(fin, fbank_up.data(), fbank_up.size())) return 67;
        std::vector<u8> fsw_out((size_t)MOE_PAIRS * (FUSED_GU_OUT_DIM / 32u) * 36u, 0x5au);
        launch(FUSED_GU_OUT_DIM / 32u, MOE_PAIRS, 1u, 32u, 16u, [&]() {
            switch (fi) {
                case 0: fwe_glm_moe_gate_up_swiglu_q8_1_q8_0(fbank.data(), fbank_up.data(), gu_slots.data(), y_all.data(), fsw_out.data(), fused_stride, fused_stride, IN_DIM, FUSED_GU_OUT_DIM, MOE_N_COLS, MOE_TOP_K, SWIGLU_LIMIT); break;
                case 1: fwe_glm_moe_gate_up_swiglu_q8_1_q4_k(fbank.data(), fbank_up.data(), gu_slots.data(), y_all.data(), fsw_out.data(), fused_stride, fused_stride, IN_DIM, FUSED_GU_OUT_DIM, MOE_N_COLS, MOE_TOP_K, SWIGLU_LIMIT); break;
                case 2: fwe_glm_moe_gate_up_swiglu_q8_1_q5_k(fbank.data(), fbank_up.data(), gu_slots.data(), y_all.data(), fsw_out.data(), fused_stride, fused_stride, IN_DIM, FUSED_GU_OUT_DIM, MOE_N_COLS, MOE_TOP_K, SWIGLU_LIMIT); break;
                case 3: fwe_glm_moe_gate_up_swiglu_q8_1_q6_k(fbank.data(), fbank_up.data(), gu_slots.data(), y_all.data(), fsw_out.data(), fused_stride, fused_stride, IN_DIM, FUSED_GU_OUT_DIM, MOE_N_COLS, MOE_TOP_K, SWIGLU_LIMIT); break;
                case 4: fwe_glm_moe_gate_up_swiglu_q8_1_q2_k(fbank.data(), fbank_up.data(), gu_slots.data(), y_all.data(), fsw_out.data(), fused_stride, fused_stride, IN_DIM, FUSED_GU_OUT_DIM, MOE_N_COLS, MOE_TOP_K, SWIGLU_LIMIT); break;
                case 5: fwe_glm_moe_gate_up_swiglu_q8_1_q3_k(fbank.data(), fbank_up.data(), gu_slots.data(), y_all.data(), fsw_out.data(), fused_stride, fused_stride, IN_DIM, FUSED_GU_OUT_DIM, MOE_N_COLS, MOE_TOP_K, SWIGLU_LIMIT); break;
                case 6: fwe_glm_moe_gate_up_swiglu_q8_1_iq2_xs(fbank.data(), fbank_up.data(), iq2_grid.data(), gu_slots.data(), y_all.data(), fsw_out.data(), fused_stride, fused_stride, IN_DIM, FUSED_GU_OUT_DIM, MOE_N_COLS, MOE_TOP_K, SWIGLU_LIMIT); break;
                case 7: fwe_glm_moe_gate_up_swiglu_q8_1_iq3_xxs(fbank.data(), fbank_up.data(), iq3_grid.data(), gu_slots.data(), y_all.data(), fsw_out.data(), fused_stride, fused_stride, IN_DIM, FUSED_GU_OUT_DIM, MOE_N_COLS, MOE_TOP_K, SWIGLU_LIMIT); break;
                case 8: fwe_glm_moe_gate_up_swiglu_q8_1_iq4_xs(fbank.data(), fbank_up.data(), gu_slots.data(), y_all.data(), fsw_out.data(), fused_stride, fused_stride, IN_DIM, FUSED_GU_OUT_DIM, MOE_N_COLS, MOE_TOP_K, SWIGLU_LIMIT); break;
                default: break;
            }
        });
        write_u8(fout, fsw_out);
    }

    std::fclose(fin);
    std::fclose(fout);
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
                "fwe_fused_all_{label}_{}_{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            );
            let dir = std::env::temp_dir();
            let files = TempFiles {
                cpp: dir.join(format!("{tag}.cpp")),
                inp: dir.join(format!("{tag}.in")),
                out: dir.join(format!("{tag}.out")),
                bin: dir.join(&tag),
            };
            let full_source = format!(
                "{cta512_stub}\n{vendor_extra}\n#line 1 \"{prelude_name}\"\n{prelude_src}\n#line 1 \"glm_small.cu\"\n{}\n#line 1 \"glm_mla_indexer.cu\"\n{}\n#line 1 \"glm_mmvq.cu\"\n{}\n#line 1 \"glm_moe_tile.cu\"\n{}\n{driver_main}",
                GLM_SMALL_UNIT
                    .source()
                    .replace("extern __shared__", "extern"),
                GLM_MLA_INDEXER_UNIT.source(),
                GLM_MMVQ_UNIT.source(),
                GLM_MOE_TILE_UNIT.source(),
            );
            std::fs::write(&files.cpp, full_source)
                .map_err(|e| format!("failed writing {label} fused emulator C++: {e}"))?;
            std::fs::write(&files.inp, &payload)
                .map_err(|e| format!("failed writing {label} fused fixture input: {e}"))?;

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
                .map_err(|e| format!("failed spawning `c++` for {label} fused emulator: {e}"))?;
            if !compile.status.success() {
                return Err(format!(
                    "`c++` failed compiling {label} fused emulator ({}):\n{}",
                    compile.status,
                    String::from_utf8_lossy(&compile.stderr)
                ));
            }

            let run = Command::new(&files.bin)
                .arg(&files.inp)
                .arg(&files.out)
                .output()
                .map_err(|e| format!("failed running {label} fused emulator: {e}"))?;
            if !run.status.success() {
                return Err(format!(
                    "{label} fused emulator exited with {}: {}",
                    run.status,
                    String::from_utf8_lossy(&run.stderr)
                ));
            }

            let out_bytes = std::fs::read(&files.out)
                .map_err(|e| format!("failed reading {label} fused emulator output: {e}"))?;
            let mut offset = 0usize;
            for (desc, want) in &want_bytes {
                let need = want.len();
                if offset + need > out_bytes.len() {
                    return Err(format!(
                        "{label} output truncated at {desc}: need {need} bytes at {offset}, total {}",
                        out_bytes.len()
                    ));
                }
                let got = &out_bytes[offset..offset + need];
                if got != want.as_slice() {
                    let first = got
                        .iter()
                        .zip(want.iter())
                        .enumerate()
                        .find(|(_, (a, b))| a != b);
                    return Err(format!(
                        "{label} prelude bit mismatch in {desc} (first byte diff at {first:?})"
                    ));
                }
                offset += need;
            }
            assert_eq!(
                offset,
                out_bytes.len(),
                "{label} fused output had unexpected trailing bytes"
            );
        }
        Ok(())
    }
}
