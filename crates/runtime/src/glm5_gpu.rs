#![forbid(unsafe_code)]
//! Vendor-neutral generic `Glm5GpuExecutor<B: GpuDeviceBackend>` for CUDA and HIP (`IeeeLane32`
//! + `IeeeInt8Tile`).
//!
//! Compiles and dispatches the five shared GLM-5.3-Flash `.cu` translation units identically
//! across NVIDIA CUDA (`NVRTC`) and AMD HIP (`hipRTC`) with zero duplicate host orchestration:
//! - Multi-slot device-resident KDA (`conv`, `S`) and DSA (`latent`, `open`, `pooled`) arenas
//! - Pre-allocated device activation scratch (zero hot-path `alloc_device`)
//! - Shared `Q8_1` activation reuse across same-input layer projections
//! - Batched 3D per-head MLA `k_b`/`v_b` and MoE routed experts via `fwe_glm_moe_gemv_*`
//! - Both `Contiguous` (VRAM / coarse-grain arena / registered GGUF shards) and `BankMapped`
//!   (`ExpertBank` `register_host`) MoE weights with strict stream sync before bank eviction/fill

use core::ffi::CStr;
use core::fmt;

use fwe_core::backend::{
    BackendError, CompileOptions, DevicePtr, FnHandle, GpuDeviceBackend, KernelArg, KernelUnit,
    StreamHandle,
};
use fwe_core::ggml_quant::{IQ2XS_GRID, IQ3XXS_GRID};
use fwe_core::glm5::{Glm5Config, Glm5Ffn, Glm5Mixer, HC_MIX, HC_STREAMS};
use fwe_core::ieee_lane32::{IeeeDotWeight, q8_1_row_bytes};
use fwe_core::ieee_mla_indexer::{
    INDEXER_OPEN_ROW_FACTOR, KPOOL_SIZE, ieee_indexer_weight_scale, ieee_mla_kq_scale,
};
use fwe_core::kda::{GateForm, KDA_CONV_KERNEL};
use fwe_core::tensor::{DeviceKind, MAX_DECODE_COLUMNS};

use crate::cache::CacheError;
use crate::glm5_ieee_ref::Glm5GpuPrefillPolicy;
use crate::glm5_model::{
    Glm5GpuTrunk, Glm5KdaPrefixState, Glm5RunnerError, Glm5TrunkDsaFullUpload, Glm5TrunkKdaCompact,
};
use crate::stage_digest::{StageId, fork_fnv1a64_f32, fork_fnv1a64_update_f32};

const WARPS_PER_BLOCK: u32 = 4;
const KDA_PREFILL_STAGE_WARPS: u32 = 4;
const KDA_STEP_WARPS_PER_BLOCK: u32 = 8;
const KDA_MAX_HEAD_DIM: usize = 256;
const ELEM_BLOCK_THREADS: u32 = 256;
const HC_COEFF_BLOCK_THREADS: u32 = 64;
const HC_PRE_NORM_MAX_HIDDEN: usize = 8192;
/// `GLM_HC_CRN_MAX_HIDDEN` in `glm_small.cu`: the register-resident fused mHC combine + RMSNorm
/// keeps `hidden / 512` elements of each of the 4 streams per thread.
const HC_COMBINE_NORM_MAX_HIDDEN: usize = 4096;
const HC_COMBINE_NORM_WARPS: u32 = 16;
const MOE_BUCKET_GPU_MAX_EXPERTS: usize = 512;
const MOE_TILE_BUCKET_COLS: usize = 64;
const MULTI_GEMV_MAX_MATS: usize = 6;
const SCRATCH_SLICE_ALIGN: usize = 256;
const RMS_NORM_WARP_MIN_ROWS: usize = 64;
const MLA_Q8_1_MAX_LATENT: usize = 512;
const MLA_PARALLEL_STRIP_COLS: usize = 64;
const MLA_CTA_HEADS: u32 = 8;
/// Resident CTAs per driver-reported multiprocessor that a launch needs before the wide-grid
/// kernel variants (multi-row K=1 GEMV, 8-head MLA attend) fill the device.
const fn fill_ctas_per_multiprocessor(device: DeviceKind) -> u32 {
    match device {
        // AMD HIP reports 2-CU workgroup processors (WGPs) for `MultiProcessorCount`; 4 CTAs per
        // WGP equals 2 resident CTAs per compute unit.
        DeviceKind::Hip => 4,
        // NVIDIA CUDA reports individual SMs; 1 CTA per SM keeps 256-CTA K=1 GEMVs (`out_dim =
        // 4096`, 16 rows/CTA) on the multi-row K=1 path even on 132-SM devices.
        DeviceKind::Cuda | DeviceKind::Cpu | DeviceKind::Fpga => 1,
    }
}
/// `GLM_MLA_SEL_OVERFLOW_STATUS` in `glm_mla_indexer.cu`.
const DSA_STATUS_MLA_SEL_OVERFLOW: u32 = 0xffff_fffe;

const fn ceil_div_u32(n: u32, d: u32) -> u32 {
    n.saturating_add(d - 1) / d
}

const fn ceil_div_usize(n: usize, d: usize) -> usize {
    n.saturating_add(d - 1) / d
}

/// Groups `slot_indices[0..n_pairs]` by slot on the host into `<= 64`-pair tiles and packs
/// `[bucket_pairs | tile_expert | tile_start | tile_count | total_tiles]` as contiguous LE u32s.
/// Used for `BankMapped` runs whose bank group exceeds `MOE_BUCKET_GPU_MAX_EXPERTS` slots.
fn pack_host_moe_tile_buckets(slot_indices: &[u32], out_bytes: &mut Vec<u8>) -> usize {
    let n_pairs = slot_indices.len();
    let mut pairs: Vec<(u32, u32)> = slot_indices
        .iter()
        .enumerate()
        .map(|(pair, &slot)| (slot, pair as u32))
        .collect();
    pairs.sort_unstable();
    let mut tile_expert = Vec::with_capacity(n_pairs);
    let mut tile_start = Vec::with_capacity(n_pairs);
    let mut tile_count = Vec::with_capacity(n_pairs);
    let mut i = 0usize;
    while i < n_pairs {
        let exp = pairs[i].0;
        let mut j = i + 1;
        while j < n_pairs && pairs[j].0 == exp {
            j += 1;
        }
        let mut off = i;
        while off < j {
            let cnt = (j - off).min(MOE_TILE_BUCKET_COLS);
            tile_expert.push(exp);
            tile_start.push(off as u32);
            tile_count.push(cnt as u32);
            off += cnt;
        }
        i = j;
    }
    let total_tiles = tile_expert.len();
    out_bytes.clear();
    out_bytes.reserve((n_pairs + 3 * total_tiles + 1) * 4);
    for &(_, pair) in &pairs {
        out_bytes.extend_from_slice(&pair.to_le_bytes());
    }
    for &v in &tile_expert {
        out_bytes.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &tile_start {
        out_bytes.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &tile_count {
        out_bytes.extend_from_slice(&v.to_le_bytes());
    }
    out_bytes.extend_from_slice(&(total_tiles as u32).to_le_bytes());
    total_tiles
}

fn to_u32(v: usize) -> Result<u32, Glm5RunnerError> {
    u32::try_from(v).map_err(|_| CacheError::CapacityOverflow.into())
}

fn weight_index(w: IeeeDotWeight) -> usize {
    match w {
        IeeeDotWeight::Q8_0 => 0,
        IeeeDotWeight::Q2K => 1,
        IeeeDotWeight::Q3K => 2,
        IeeeDotWeight::Q4K => 3,
        IeeeDotWeight::Q5K => 4,
        IeeeDotWeight::Q6K => 5,
        IeeeDotWeight::Iq2Xs => 6,
        IeeeDotWeight::Iq3Xxs => 7,
        IeeeDotWeight::Iq4Xs => 8,
    }
}

fn f32_slice_to_le_bytes(src: &[f32], dst: &mut Vec<u8>) {
    dst.clear();
    dst.reserve(src.len() * 4);
    for &v in src {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

fn u32_slice_to_le_bytes(src: &[u32], dst: &mut Vec<u8>) {
    dst.clear();
    dst.reserve(src.len() * 4);
    for &v in src {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

fn u16_slice_to_le_bytes(src: &[u16], dst: &mut Vec<u8>) {
    dst.clear();
    dst.reserve(src.len() * 2);
    for &v in src {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

fn le_bytes_to_f32_slice(src: &[u8], dst: &mut [f32]) -> Result<(), Glm5RunnerError> {
    if src.len() != dst.len() * 4 {
        return Err(Glm5RunnerError::InvalidSnapshot);
    }
    for (o, chunk) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
        *o = f32::from_le_bytes(*chunk);
    }
    Ok(())
}

fn le_bytes_to_u32_slice(src: &[u8], dst: &mut [u32]) -> Result<(), Glm5RunnerError> {
    if src.len() != dst.len() * 4 {
        return Err(Glm5RunnerError::InvalidSnapshot);
    }
    for (o, chunk) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
        *o = u32::from_le_bytes(*chunk);
    }
    Ok(())
}

fn le_bytes_to_u16_slice(src: &[u8], dst: &mut [u16]) -> Result<(), Glm5RunnerError> {
    if src.len() != dst.len() * 2 {
        return Err(Glm5RunnerError::InvalidSnapshot);
    }
    for (o, chunk) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
        *o = u16::from_le_bytes(*chunk);
    }
    Ok(())
}

/// Host-side expert-bank slot resolver for [`Glm5GpuMoeWeights::BankMapped`].
///
/// The GPU executor synchronizes its execution stream before invoking
/// [`Self::retain_and_resolve_slots`], guaranteeing no in-flight GPU kernel reads an evicted slot
/// while the bank fills misses into host-registered memory.
pub trait Glm5GpuBankResolver: fmt::Debug + Send + Sync {
    /// Makes resident the experts of the longest contiguous column run starting at `from_col`
    /// (`expert_ids` has length `n_cols * top_k`), writes the resolved bank slot indices for that
    /// run into `out_slots[..run_cols * top_k]`, and returns `run_cols` (`>= 1`).
    fn retain_and_resolve_slots(
        &self,
        layer: usize,
        expert_ids: &[u32],
        top_k: usize,
        from_col: usize,
        out_slots: &mut [u32],
    ) -> Result<usize, Glm5RunnerError>;
}

/// Validated read-only quantized weight matrix in device address space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuQuantMatrix {
    pub ptr: DevicePtr,
    pub weight: IeeeDotWeight,
    pub in_dim: usize,
    pub out_dim: usize,
}

/// Validated read-only F32 tensor in device address space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuF32Tensor {
    pub ptr: DevicePtr,
    pub elems: usize,
}

/// Device-resident KDA layer weights.
#[derive(Debug, Clone, Copy)]
pub struct Glm5GpuKdaWeights {
    pub q: GpuQuantMatrix,
    pub k: GpuQuantMatrix,
    pub v: GpuQuantMatrix,
    pub q_conv: GpuF32Tensor,
    pub k_conv: GpuF32Tensor,
    pub v_conv: GpuF32Tensor,
    pub f_a: GpuQuantMatrix,
    pub f_b: GpuQuantMatrix,
    pub dt_bias: GpuF32Tensor,
    pub ssm_a: GpuF32Tensor,
    pub beta: GpuQuantMatrix,
    pub g_a: GpuQuantMatrix,
    pub g_b: GpuQuantMatrix,
    pub norm: GpuF32Tensor,
    pub out: GpuQuantMatrix,
}

/// Device-resident DSA (`MLA` + `Indexer`) layer weights.
#[derive(Debug, Clone, Copy)]
pub struct Glm5GpuDsaWeights {
    pub q_a: GpuQuantMatrix,
    pub q_a_norm: GpuF32Tensor,
    pub q_b: GpuQuantMatrix,
    pub kv_a: GpuQuantMatrix,
    pub kv_a_norm: GpuF32Tensor,
    pub k_b: GpuQuantMatrix,
    pub k_b_head_stride_bytes: u64,
    pub v_b: GpuQuantMatrix,
    pub v_b_head_stride_bytes: u64,
    pub out: GpuQuantMatrix,
    pub idx_q_b: GpuQuantMatrix,
    pub idx_k: GpuQuantMatrix,
    pub idx_k_norm: GpuF32Tensor,
    pub idx_k_norm_bias: GpuF32Tensor,
    pub idx_gate: GpuQuantMatrix,
    pub idx_proj: GpuF32Tensor,
    pub idx_ape: GpuF32Tensor,
}

/// Device-resident token mixer weights for one trunk block.
#[derive(Debug, Clone, Copy)]
pub enum Glm5GpuMixerWeights {
    Kda(Glm5GpuKdaWeights),
    Dsa(Glm5GpuDsaWeights),
}

/// Device-resident routed MoE expert placement.
#[derive(Debug, Clone, Copy)]
pub enum Glm5GpuMoeWeights {
    /// Contiguous 3D expert tensors in device VRAM, HIP coarse-grain arena, or registered GGUF.
    Contiguous {
        gate: GpuQuantMatrix,
        up: GpuQuantMatrix,
        down: GpuQuantMatrix,
        gate_stride_bytes: u64,
        up_stride_bytes: u64,
        down_stride_bytes: u64,
    },
    /// Host `ExpertBank` slot-mapped registered region (`DeviceAllocator::register_host`).
    BankMapped {
        layer: usize,
        gate_base: DevicePtr,
        up_base: DevicePtr,
        down_base: DevicePtr,
        gate_weight: IeeeDotWeight,
        up_weight: IeeeDotWeight,
        down_weight: IeeeDotWeight,
        slot_stride_bytes: u64,
    },
}

/// Device-resident SwiGLU weights (dense FFN or MoE shared expert).
#[derive(Debug, Clone, Copy)]
pub struct Glm5GpuSwiGlu {
    pub gate: GpuQuantMatrix,
    pub up: GpuQuantMatrix,
    pub down: GpuQuantMatrix,
    pub limit: f32,
}

/// Device-resident FFN weights for one trunk block.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Copy)]
pub enum Glm5GpuFfnWeights {
    Dense(Glm5GpuSwiGlu),
    Moe {
        router_w: GpuF32Tensor,
        router_bias: GpuF32Tensor,
        routed_scale: f32,
        exp_limit: f32,
        routed: Glm5GpuMoeWeights,
        shared: Glm5GpuSwiGlu,
    },
}

/// Device-resident weights for one GLM-5.3-Flash trunk block.
#[derive(Debug, Clone, Copy)]
pub struct Glm5GpuLayerWeights {
    pub hc_attn_fn: GpuQuantMatrix,
    pub hc_attn_scale: GpuF32Tensor,
    pub hc_attn_base: GpuF32Tensor,
    pub attn_norm: GpuF32Tensor,
    pub mixer: Glm5GpuMixerWeights,
    pub hc_ffn_fn: GpuQuantMatrix,
    pub hc_ffn_scale: GpuF32Tensor,
    pub hc_ffn_base: GpuF32Tensor,
    pub ffn_norm: GpuF32Tensor,
    pub ffn: Glm5GpuFfnWeights,
}

/// Complete device-resident weight table for a GLM-5.3-Flash model.
#[derive(Debug)]
pub struct Glm5GpuWeights {
    pub layers: Vec<Glm5GpuLayerWeights>,
    pub output_norm: GpuF32Tensor,
    pub lm_head: GpuQuantMatrix,
}

/// Resolved kernel function handles across all five shared GLM-5.3-Flash `.cu` units.
#[derive(Debug, Clone, Copy)]
pub struct Glm5GpuKernels {
    quantize_q8_1: FnHandle,
    quantize_two_q8_1: FnHandle,
    gemv: [FnHandle; 9],
    gemv_k1: [FnHandle; 9],
    multi_gemv: [FnHandle; 9],
    multi_gemv_k1: [FnHandle; 9],
    int8_tile: [FnHandle; 9],
    moe_gemv: [FnHandle; 9],
    moe_gemv_gate_up: [FnHandle; 9],
    moe_gate_up_swiglu_q8_1: [FnHandle; 9],
    moe_down_accum: [FnHandle; 9],
    head_gemv: [FnHandle; 9],
    head_gemv_k1: [FnHandle; 9],
    head_int8_tile: [FnHandle; 9],
    moe_build_tile_buckets: FnHandle,
    moe_int8_tile: [FnHandle; 9],
    gemv_f32_scaled: FnHandle,
    gemm_f32_scaled_tiled: FnHandle,
    rms_norm_weighted: FnHandle,
    rms_norm_q8_1: FnHandle,
    rms_norm_q8_1_warp: FnHandle,
    hc_embed: FnHandle,
    hc_coefficients: FnHandle,
    hc_collapse: FnHandle,
    hc_pre_norm_q8_1: FnHandle,
    hc_combine: FnHandle,
    hc_combine_rms_norm_q8_1: FnHandle,
    hc_mean: FnHandle,
    swiglu_clamp_q8_1: FnHandle,
    router_top_k: FnHandle,
    moe_accumulate_with_shared: FnHandle,
    kda_step_batch: FnHandle,
    kda_step_batch_q8_1: FnHandle,
    kda_prefill_prep: FnHandle,
    kda_prefill_recurrence: FnHandle,
    kda_prefill_out_q8_1: FnHandle,
    dsa_norms_q8_1: FnHandle,
    indexer_cache_push_and_fold: FnHandle,
    indexer_cache_push_and_fold_seq: FnHandle,
    indexer_score_pools_x4: FnHandle,
    indexer_topk_select_accum: FnHandle,
    mla_attend: FnHandle,
    mla_scores_f32: FnHandle,
    mla_combine_q8_1: FnHandle,
    mla_attend_cta_q8_1: FnHandle,
    /// Grid size at which a launch fills the device
    /// (`FILL_CTAS_PER_MULTIPROCESSOR * multiprocessor_count`).
    fill_ctas: u32,
}

impl Glm5GpuKernels {
    /// Compiles and loads `units` (typically `fwe_backend_gpu_kernels::GLM_KERNEL_UNITS`) under
    /// [`CompileOptions::ieee_lane32`] and resolves every GLM-5.3-Flash kernel handle once.
    pub fn compile_and_load<B: GpuDeviceBackend>(
        dev: &mut B,
        units: &[KernelUnit],
    ) -> Result<Self, BackendError> {
        let opts = CompileOptions::ieee_lane32().with_prelude(dev.kernel_prelude());
        let target_id = dev.target().id().to_owned();
        let mut modules = Vec::with_capacity(units.len());
        for unit in units {
            let compiled = dev.compiler().compile(unit, &target_id, &opts)?;
            let handle = dev.load_module(&compiled)?;
            modules.push((unit.name(), handle));
        }

        let find_mod = |expected: &str| -> Result<fwe_core::backend::ModuleHandle, BackendError> {
            modules
                .iter()
                .find(|(name, _)| *name == expected)
                .map(|(_, h)| *h)
                .ok_or(BackendError::InvalidCapability(
                    "missing required GLM kernel translation unit",
                ))
        };

        let mmvq_mod = find_mod("glm_mmvq.cu")?;
        let small_mod = find_mod("glm_small.cu")?;
        let kda_mod = find_mod("glm_kda.cu")?;
        let mla_mod = find_mod("glm_mla_indexer.cu")?;
        let moe_mod = find_mod("glm_moe_tile.cu")?;

        let resolve_9 = |dev: &mut B,
                         m: fwe_core::backend::ModuleHandle,
                         names: [&CStr; 9]|
         -> Result<[FnHandle; 9], BackendError> {
            Ok([
                dev.function(m, names[0])?,
                dev.function(m, names[1])?,
                dev.function(m, names[2])?,
                dev.function(m, names[3])?,
                dev.function(m, names[4])?,
                dev.function(m, names[5])?,
                dev.function(m, names[6])?,
                dev.function(m, names[7])?,
                dev.function(m, names[8])?,
            ])
        };

        let gemv = resolve_9(
            dev,
            mmvq_mod,
            [
                c"fwe_glm_gemv_q8_0_k_col",
                c"fwe_glm_gemv_q2_k_k_col",
                c"fwe_glm_gemv_q3_k_k_col",
                c"fwe_glm_gemv_q4_k_k_col",
                c"fwe_glm_gemv_q5_k_k_col",
                c"fwe_glm_gemv_q6_k_k_col",
                c"fwe_glm_gemv_iq2_xs_k_col",
                c"fwe_glm_gemv_iq3_xxs_k_col",
                c"fwe_glm_gemv_iq4_xs_k_col",
            ],
        )?;
        let gemv_k1 = resolve_9(
            dev,
            mmvq_mod,
            [
                c"fwe_glm_gemv_q8_0_k1",
                c"fwe_glm_gemv_q2_k_k1",
                c"fwe_glm_gemv_q3_k_k1",
                c"fwe_glm_gemv_q4_k_k1",
                c"fwe_glm_gemv_q5_k_k1",
                c"fwe_glm_gemv_q6_k_k1",
                c"fwe_glm_gemv_iq2_xs_k1",
                c"fwe_glm_gemv_iq3_xxs_k1",
                c"fwe_glm_gemv_iq4_xs_k1",
            ],
        )?;
        let multi_gemv = resolve_9(
            dev,
            mmvq_mod,
            [
                c"fwe_glm_multi_gemv_q8_0_k_col",
                c"fwe_glm_multi_gemv_q2_k_k_col",
                c"fwe_glm_multi_gemv_q3_k_k_col",
                c"fwe_glm_multi_gemv_q4_k_k_col",
                c"fwe_glm_multi_gemv_q5_k_k_col",
                c"fwe_glm_multi_gemv_q6_k_k_col",
                c"fwe_glm_multi_gemv_iq2_xs_k_col",
                c"fwe_glm_multi_gemv_iq3_xxs_k_col",
                c"fwe_glm_multi_gemv_iq4_xs_k_col",
            ],
        )?;
        let multi_gemv_k1 = resolve_9(
            dev,
            mmvq_mod,
            [
                c"fwe_glm_multi_gemv_q8_0_k1",
                c"fwe_glm_multi_gemv_q2_k_k1",
                c"fwe_glm_multi_gemv_q3_k_k1",
                c"fwe_glm_multi_gemv_q4_k_k1",
                c"fwe_glm_multi_gemv_q5_k_k1",
                c"fwe_glm_multi_gemv_q6_k_k1",
                c"fwe_glm_multi_gemv_iq2_xs_k1",
                c"fwe_glm_multi_gemv_iq3_xxs_k1",
                c"fwe_glm_multi_gemv_iq4_xs_k1",
            ],
        )?;
        let int8_tile = resolve_9(
            dev,
            moe_mod,
            [
                c"fwe_glm_int8_tile_q8_0",
                c"fwe_glm_int8_tile_q2_k",
                c"fwe_glm_int8_tile_q3_k",
                c"fwe_glm_int8_tile_q4_k",
                c"fwe_glm_int8_tile_q5_k",
                c"fwe_glm_int8_tile_q6_k",
                c"fwe_glm_int8_tile_iq2_xs",
                c"fwe_glm_int8_tile_iq3_xxs",
                c"fwe_glm_int8_tile_iq4_xs",
            ],
        )?;
        let moe_gemv = resolve_9(
            dev,
            moe_mod,
            [
                c"fwe_glm_moe_gemv_q8_0",
                c"fwe_glm_moe_gemv_q2_k",
                c"fwe_glm_moe_gemv_q3_k",
                c"fwe_glm_moe_gemv_q4_k",
                c"fwe_glm_moe_gemv_q5_k",
                c"fwe_glm_moe_gemv_q6_k",
                c"fwe_glm_moe_gemv_iq2_xs",
                c"fwe_glm_moe_gemv_iq3_xxs",
                c"fwe_glm_moe_gemv_iq4_xs",
            ],
        )?;
        let moe_gemv_gate_up = resolve_9(
            dev,
            moe_mod,
            [
                c"fwe_glm_moe_gemv_gate_up_q8_0",
                c"fwe_glm_moe_gemv_gate_up_q2_k",
                c"fwe_glm_moe_gemv_gate_up_q3_k",
                c"fwe_glm_moe_gemv_gate_up_q4_k",
                c"fwe_glm_moe_gemv_gate_up_q5_k",
                c"fwe_glm_moe_gemv_gate_up_q6_k",
                c"fwe_glm_moe_gemv_gate_up_iq2_xs",
                c"fwe_glm_moe_gemv_gate_up_iq3_xxs",
                c"fwe_glm_moe_gemv_gate_up_iq4_xs",
            ],
        )?;
        let moe_gate_up_swiglu_q8_1 = resolve_9(
            dev,
            moe_mod,
            [
                c"fwe_glm_moe_gate_up_swiglu_q8_1_q8_0",
                c"fwe_glm_moe_gate_up_swiglu_q8_1_q2_k",
                c"fwe_glm_moe_gate_up_swiglu_q8_1_q3_k",
                c"fwe_glm_moe_gate_up_swiglu_q8_1_q4_k",
                c"fwe_glm_moe_gate_up_swiglu_q8_1_q5_k",
                c"fwe_glm_moe_gate_up_swiglu_q8_1_q6_k",
                c"fwe_glm_moe_gate_up_swiglu_q8_1_iq2_xs",
                c"fwe_glm_moe_gate_up_swiglu_q8_1_iq3_xxs",
                c"fwe_glm_moe_gate_up_swiglu_q8_1_iq4_xs",
            ],
        )?;
        let moe_down_accum = resolve_9(
            dev,
            moe_mod,
            [
                c"fwe_glm_moe_down_accum_q8_0",
                c"fwe_glm_moe_down_accum_q2_k",
                c"fwe_glm_moe_down_accum_q3_k",
                c"fwe_glm_moe_down_accum_q4_k",
                c"fwe_glm_moe_down_accum_q5_k",
                c"fwe_glm_moe_down_accum_q6_k",
                c"fwe_glm_moe_down_accum_iq2_xs",
                c"fwe_glm_moe_down_accum_iq3_xxs",
                c"fwe_glm_moe_down_accum_iq4_xs",
            ],
        )?;
        let head_gemv = resolve_9(
            dev,
            moe_mod,
            [
                c"fwe_glm_head_gemv_q8_0",
                c"fwe_glm_head_gemv_q2_k",
                c"fwe_glm_head_gemv_q3_k",
                c"fwe_glm_head_gemv_q4_k",
                c"fwe_glm_head_gemv_q5_k",
                c"fwe_glm_head_gemv_q6_k",
                c"fwe_glm_head_gemv_iq2_xs",
                c"fwe_glm_head_gemv_iq3_xxs",
                c"fwe_glm_head_gemv_iq4_xs",
            ],
        )?;
        let head_gemv_k1 = resolve_9(
            dev,
            moe_mod,
            [
                c"fwe_glm_head_gemv_q8_0_k1",
                c"fwe_glm_head_gemv_q2_k_k1",
                c"fwe_glm_head_gemv_q3_k_k1",
                c"fwe_glm_head_gemv_q4_k_k1",
                c"fwe_glm_head_gemv_q5_k_k1",
                c"fwe_glm_head_gemv_q6_k_k1",
                c"fwe_glm_head_gemv_iq2_xs_k1",
                c"fwe_glm_head_gemv_iq3_xxs_k1",
                c"fwe_glm_head_gemv_iq4_xs_k1",
            ],
        )?;
        let head_int8_tile = resolve_9(
            dev,
            moe_mod,
            [
                c"fwe_glm_head_int8_tile_q8_0",
                c"fwe_glm_head_int8_tile_q2_k",
                c"fwe_glm_head_int8_tile_q3_k",
                c"fwe_glm_head_int8_tile_q4_k",
                c"fwe_glm_head_int8_tile_q5_k",
                c"fwe_glm_head_int8_tile_q6_k",
                c"fwe_glm_head_int8_tile_iq2_xs",
                c"fwe_glm_head_int8_tile_iq3_xxs",
                c"fwe_glm_head_int8_tile_iq4_xs",
            ],
        )?;
        let moe_int8_tile = resolve_9(
            dev,
            moe_mod,
            [
                c"fwe_glm_moe_int8_tile_q8_0",
                c"fwe_glm_moe_int8_tile_q2_k",
                c"fwe_glm_moe_int8_tile_q3_k",
                c"fwe_glm_moe_int8_tile_q4_k",
                c"fwe_glm_moe_int8_tile_q5_k",
                c"fwe_glm_moe_int8_tile_q6_k",
                c"fwe_glm_moe_int8_tile_iq2_xs",
                c"fwe_glm_moe_int8_tile_iq3_xxs",
                c"fwe_glm_moe_int8_tile_iq4_xs",
            ],
        )?;

        Ok(Self {
            quantize_q8_1: dev.function(mmvq_mod, c"fwe_glm_quantize_q8_1")?,
            quantize_two_q8_1: dev.function(small_mod, c"fwe_glm_quantize_two_q8_1")?,
            gemv,
            gemv_k1,
            multi_gemv,
            multi_gemv_k1,
            int8_tile,
            moe_gemv,
            moe_gemv_gate_up,
            moe_gate_up_swiglu_q8_1,
            moe_down_accum,
            head_gemv,
            head_gemv_k1,
            head_int8_tile,
            moe_build_tile_buckets: dev.function(moe_mod, c"fwe_glm_moe_build_tile_buckets")?,
            moe_int8_tile,
            gemv_f32_scaled: dev.function(small_mod, c"fwe_glm_gemv_f32_scaled")?,
            gemm_f32_scaled_tiled: dev.function(small_mod, c"fwe_glm_gemm_f32_scaled_tiled")?,
            rms_norm_weighted: dev.function(small_mod, c"fwe_glm_rms_norm_weighted_f32")?,
            rms_norm_q8_1: dev.function(small_mod, c"fwe_glm_rms_norm_q8_1")?,
            rms_norm_q8_1_warp: dev.function(small_mod, c"fwe_glm_rms_norm_q8_1_warp")?,
            hc_embed: dev.function(small_mod, c"fwe_glm_hc_embed_f32")?,
            hc_coefficients: dev.function(small_mod, c"fwe_glm_hc_coefficients_f32")?,
            hc_collapse: dev.function(small_mod, c"fwe_glm_hc_collapse_f32")?,
            hc_pre_norm_q8_1: dev.function(small_mod, c"fwe_glm_hc_pre_norm_q8_1")?,
            hc_combine: dev.function(small_mod, c"fwe_glm_hc_combine_f32")?,
            hc_combine_rms_norm_q8_1: dev
                .function(small_mod, c"fwe_glm_hc_combine_rms_norm_q8_1")?,
            hc_mean: dev.function(small_mod, c"fwe_glm_hc_mean_f32")?,
            swiglu_clamp_q8_1: dev.function(small_mod, c"fwe_glm_swiglu_clamp_q8_1")?,
            router_top_k: dev.function(small_mod, c"fwe_glm_router_top_k_f32")?,
            moe_accumulate_with_shared: dev
                .function(small_mod, c"fwe_glm_moe_accumulate_with_shared_f32")?,
            kda_step_batch: dev.function(kda_mod, c"fwe_glm_kda_step_batch")?,
            kda_step_batch_q8_1: dev.function(kda_mod, c"fwe_glm_kda_step_batch_q8_1")?,
            kda_prefill_prep: dev.function(kda_mod, c"fwe_glm_kda_prefill_prep")?,
            kda_prefill_recurrence: dev.function(kda_mod, c"fwe_glm_kda_prefill_recurrence")?,
            kda_prefill_out_q8_1: dev.function(kda_mod, c"fwe_glm_kda_prefill_out_q8_1")?,
            dsa_norms_q8_1: dev.function(mla_mod, c"fwe_glm_dsa_norms_q8_1")?,
            indexer_cache_push_and_fold: dev
                .function(mla_mod, c"fwe_glm_indexer_cache_push_and_fold")?,
            indexer_cache_push_and_fold_seq: dev
                .function(mla_mod, c"fwe_glm_indexer_cache_push_and_fold_seq")?,
            indexer_score_pools_x4: dev.function(mla_mod, c"fwe_glm_indexer_score_pools_x4")?,
            indexer_topk_select_accum: dev
                .function(mla_mod, c"fwe_glm_indexer_topk_select_accum")?,
            mla_attend: dev.function(mla_mod, c"fwe_glm_mla_attend")?,
            mla_scores_f32: dev.function(mla_mod, c"fwe_glm_mla_scores_f32")?,
            mla_combine_q8_1: dev.function(mla_mod, c"fwe_glm_mla_combine_q8_1")?,
            mla_attend_cta_q8_1: dev.function(mla_mod, c"fwe_glm_mla_attend_cta_q8_1")?,
            fill_ctas: fill_ctas_per_multiprocessor(dev.capabilities().device())
                .saturating_mul(dev.multiprocessor_count())
                .max(1),
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct KdaSlotArena {
    conv_arena: DevicePtr,
    state_arena: DevicePtr,
    conv_slot_bytes: usize,
    state_slot_bytes: usize,
}

#[derive(Debug, Clone, Copy)]
struct DsaSlotArena {
    latent_cache: DevicePtr,
    open_cache: DevicePtr,
    pooled_cache: DevicePtr,
    latent_slot_bytes: usize,
    open_slot_bytes: usize,
    pooled_slot_bytes: usize,
}

#[derive(Debug)]
struct Glm5GpuStateArena {
    slot_capacity: usize,
    max_seq_len: usize,
    slot_max_pools: usize,
    kda_layers: Vec<KdaSlotArena>,
    dsa_layers: Vec<DsaSlotArena>,
}

impl Glm5GpuStateArena {
    fn alloc<B: GpuDeviceBackend>(
        dev: &mut B,
        config: &Glm5Config,
        max_seq_len: usize,
        initial_slots: usize,
    ) -> Result<Self, Glm5RunnerError> {
        let initial_slots = initial_slots.max(1);
        let kda_cfg = config.kda();
        let conv_slot_bytes = 3usize
            .checked_mul(kda_cfg.inner())
            .and_then(|v| v.checked_mul(KDA_CONV_KERNEL - 1))
            .and_then(|v| v.checked_mul(4))
            .ok_or(CacheError::CapacityOverflow)?;
        let state_slot_bytes = kda_cfg
            .heads()
            .checked_mul(kda_cfg.head_dim())
            .and_then(|v| v.checked_mul(kda_cfg.head_dim()))
            .and_then(|v| v.checked_mul(4))
            .ok_or(CacheError::CapacityOverflow)?;

        let mla = config.mla();
        let idx = config.indexer();
        let slot_max_pools = (max_seq_len / KPOOL_SIZE).max(1);
        let latent_slot_bytes = max_seq_len
            .checked_mul(mla.latent())
            .and_then(|v| v.checked_mul(2))
            .ok_or(CacheError::CapacityOverflow)?;
        let open_slot_bytes = KPOOL_SIZE
            .checked_mul(INDEXER_OPEN_ROW_FACTOR)
            .and_then(|v| v.checked_mul(idx.head_dim()))
            .and_then(|v| v.checked_mul(2))
            .ok_or(CacheError::CapacityOverflow)?;
        let pooled_slot_bytes = slot_max_pools
            .checked_mul(idx.head_dim())
            .and_then(|v| v.checked_mul(2))
            .ok_or(CacheError::CapacityOverflow)?;

        let mut kda_layers = Vec::with_capacity(config.kda_layer_count());
        let mut dsa_layers = Vec::with_capacity(config.dsa_layer_count());
        for &mixer in config.spec().mixers() {
            match mixer {
                Glm5Mixer::Kda => {
                    let conv = dev.alloc_device(
                        initial_slots
                            .checked_mul(conv_slot_bytes)
                            .ok_or(CacheError::CapacityOverflow)?,
                    )?;
                    let state = dev.alloc_device(
                        initial_slots
                            .checked_mul(state_slot_bytes)
                            .ok_or(CacheError::CapacityOverflow)?,
                    )?;
                    dev.zero_device(conv, StreamHandle::DEFAULT)?;
                    dev.zero_device(state, StreamHandle::DEFAULT)?;
                    kda_layers.push(KdaSlotArena {
                        conv_arena: conv,
                        state_arena: state,
                        conv_slot_bytes,
                        state_slot_bytes,
                    });
                }
                Glm5Mixer::Dsa => {
                    let latent = dev.alloc_device(
                        initial_slots
                            .checked_mul(latent_slot_bytes)
                            .ok_or(CacheError::CapacityOverflow)?,
                    )?;
                    let open = dev.alloc_device(
                        initial_slots
                            .checked_mul(open_slot_bytes)
                            .ok_or(CacheError::CapacityOverflow)?,
                    )?;
                    let pooled = dev.alloc_device(
                        initial_slots
                            .checked_mul(pooled_slot_bytes)
                            .ok_or(CacheError::CapacityOverflow)?,
                    )?;
                    dev.zero_device(latent, StreamHandle::DEFAULT)?;
                    dev.zero_device(open, StreamHandle::DEFAULT)?;
                    dev.zero_device(pooled, StreamHandle::DEFAULT)?;
                    dsa_layers.push(DsaSlotArena {
                        latent_cache: latent,
                        open_cache: open,
                        pooled_cache: pooled,
                        latent_slot_bytes,
                        open_slot_bytes,
                        pooled_slot_bytes,
                    });
                }
            }
        }
        dev.synchronize(StreamHandle::DEFAULT)?;
        Ok(Self {
            slot_capacity: initial_slots,
            max_seq_len,
            slot_max_pools,
            kda_layers,
            dsa_layers,
        })
    }

    fn ensure_slot<B: GpuDeviceBackend>(
        &mut self,
        dev: &mut B,
        slot_id: u32,
    ) -> Result<(), Glm5RunnerError> {
        let needed = (slot_id as usize)
            .checked_add(1)
            .ok_or(CacheError::CapacityOverflow)?;
        if needed <= self.slot_capacity {
            return Ok(());
        }
        let old_cap = self.slot_capacity;
        let new_cap = needed.max(old_cap.saturating_mul(2));
        let grow_buf = |dev: &mut B,
                        old: DevicePtr,
                        slot_bytes: usize|
         -> Result<DevicePtr, Glm5RunnerError> {
            let new_bytes = new_cap
                .checked_mul(slot_bytes)
                .ok_or(CacheError::CapacityOverflow)?;
            let old_bytes = old_cap
                .checked_mul(slot_bytes)
                .ok_or(CacheError::CapacityOverflow)?;
            let new_ptr = dev.alloc_device(new_bytes)?;
            let init_res = (|| -> Result<(), BackendError> {
                dev.zero_device(new_ptr, StreamHandle::DEFAULT)?;
                if old_bytes > 0 {
                    dev.copy_device_to_device(new_ptr, old, old_bytes, StreamHandle::DEFAULT)?;
                }
                dev.synchronize(StreamHandle::DEFAULT)?;
                Ok(())
            })();
            if let Err(err) = init_res {
                let _ = dev.free_device(new_ptr);
                return Err(err.into());
            }
            Ok(new_ptr)
        };

        // Stage all grown buffers before mutating `self` or freeing any old buffer so OOM/errors
        // leave the arena completely intact with zero device memory leaks.
        let mut staged_kda: Vec<(DevicePtr, DevicePtr)> = Vec::with_capacity(self.kda_layers.len());
        let mut staged_dsa: Vec<(DevicePtr, DevicePtr, DevicePtr)> =
            Vec::with_capacity(self.dsa_layers.len());
        let stage_res = (|| -> Result<(), Glm5RunnerError> {
            for kda in &self.kda_layers {
                let new_conv = grow_buf(dev, kda.conv_arena, kda.conv_slot_bytes)?;
                let new_state = match grow_buf(dev, kda.state_arena, kda.state_slot_bytes) {
                    Ok(ptr) => ptr,
                    Err(err) => {
                        let _ = dev.free_device(new_conv);
                        return Err(err);
                    }
                };
                staged_kda.push((new_conv, new_state));
            }
            for dsa in &self.dsa_layers {
                let new_latent = grow_buf(dev, dsa.latent_cache, dsa.latent_slot_bytes)?;
                let new_open = match grow_buf(dev, dsa.open_cache, dsa.open_slot_bytes) {
                    Ok(ptr) => ptr,
                    Err(err) => {
                        let _ = dev.free_device(new_latent);
                        return Err(err);
                    }
                };
                let new_pooled = match grow_buf(dev, dsa.pooled_cache, dsa.pooled_slot_bytes) {
                    Ok(ptr) => ptr,
                    Err(err) => {
                        let _ = dev.free_device(new_latent);
                        let _ = dev.free_device(new_open);
                        return Err(err);
                    }
                };
                staged_dsa.push((new_latent, new_open, new_pooled));
            }
            Ok(())
        })();
        if let Err(err) = stage_res {
            for (c, s) in staged_kda {
                let _ = dev.free_device(c);
                let _ = dev.free_device(s);
            }
            for (l, o, p) in staged_dsa {
                let _ = dev.free_device(l);
                let _ = dev.free_device(o);
                let _ = dev.free_device(p);
            }
            return Err(err);
        }

        for (kda, (new_conv, new_state)) in self.kda_layers.iter_mut().zip(staged_kda) {
            let old_conv = core::mem::replace(&mut kda.conv_arena, new_conv);
            let old_state = core::mem::replace(&mut kda.state_arena, new_state);
            let _ = dev.free_device(old_conv);
            let _ = dev.free_device(old_state);
        }
        for (dsa, (new_latent, new_open, new_pooled)) in self.dsa_layers.iter_mut().zip(staged_dsa)
        {
            let old_latent = core::mem::replace(&mut dsa.latent_cache, new_latent);
            let old_open = core::mem::replace(&mut dsa.open_cache, new_open);
            let old_pooled = core::mem::replace(&mut dsa.pooled_cache, new_pooled);
            let _ = dev.free_device(old_latent);
            let _ = dev.free_device(old_open);
            let _ = dev.free_device(old_pooled);
        }
        self.slot_capacity = new_cap;
        Ok(())
    }

    fn reset_slot<B: GpuDeviceBackend>(
        &mut self,
        dev: &mut B,
        slot_id: u32,
    ) -> Result<(), Glm5RunnerError> {
        let slot = slot_id as usize;
        if slot >= self.slot_capacity {
            return Ok(());
        }
        for kda in &self.kda_layers {
            let c = kda
                .conv_arena
                .slice(slot * kda.conv_slot_bytes, kda.conv_slot_bytes)?;
            let s = kda
                .state_arena
                .slice(slot * kda.state_slot_bytes, kda.state_slot_bytes)?;
            dev.zero_device(c, StreamHandle::DEFAULT)?;
            dev.zero_device(s, StreamHandle::DEFAULT)?;
        }
        for dsa in &self.dsa_layers {
            let l = dsa
                .latent_cache
                .slice(slot * dsa.latent_slot_bytes, dsa.latent_slot_bytes)?;
            let o = dsa
                .open_cache
                .slice(slot * dsa.open_slot_bytes, dsa.open_slot_bytes)?;
            let p = dsa
                .pooled_cache
                .slice(slot * dsa.pooled_slot_bytes, dsa.pooled_slot_bytes)?;
            dev.zero_device(l, StreamHandle::DEFAULT)?;
            dev.zero_device(o, StreamHandle::DEFAULT)?;
            dev.zero_device(p, StreamHandle::DEFAULT)?;
        }
        dev.synchronize(StreamHandle::DEFAULT)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct ArenaSliceSpec {
    offset: usize,
    bytes: usize,
}

#[derive(Debug, Default, Clone, Copy)]
struct ArenaCursor {
    offset: usize,
}

impl ArenaCursor {
    fn reserve(&mut self, bytes: usize) -> Result<ArenaSliceSpec, Glm5RunnerError> {
        let len = bytes.max(4);
        let rem = self.offset % SCRATCH_SLICE_ALIGN;
        let pad = if rem == 0 {
            0
        } else {
            SCRATCH_SLICE_ALIGN - rem
        };
        let aligned_off = self
            .offset
            .checked_add(pad)
            .ok_or(CacheError::CapacityOverflow)?;
        let next = aligned_off
            .checked_add(len)
            .ok_or(CacheError::CapacityOverflow)?;
        self.offset = next;
        Ok(ArenaSliceSpec {
            offset: aligned_off,
            bytes: len,
        })
    }

    fn reserve_f32(&mut self, elems: usize) -> Result<ArenaSliceSpec, Glm5RunnerError> {
        let bytes = elems
            .max(1)
            .checked_mul(4)
            .ok_or(CacheError::CapacityOverflow)?;
        self.reserve(bytes)
    }

    const fn total_bytes(&self) -> usize {
        self.offset
    }
}

fn checked_f32_bytes(elems: usize) -> Result<usize, Glm5RunnerError> {
    elems
        .max(1)
        .checked_mul(4)
        .ok_or(CacheError::CapacityOverflow.into())
}

fn checked_mul2(a: usize, b: usize) -> Result<usize, Glm5RunnerError> {
    a.checked_mul(b).ok_or(CacheError::CapacityOverflow.into())
}

fn checked_mul3(a: usize, b: usize, c: usize) -> Result<usize, Glm5RunnerError> {
    a.checked_mul(b)
        .and_then(|v| v.checked_mul(c))
        .ok_or(CacheError::CapacityOverflow.into())
}

#[derive(Debug, Clone, Copy)]
struct ScratchLayout {
    max_cols: usize,
    max_pools_stride: usize,
    max_sel_stride: usize,
    step_in_bytes: usize,
    step_out_bytes: usize,
    y_q8_bytes: usize,
    y_q8_alt_bytes: usize,
    moe_tile_meta_bytes: usize,
    sublayer_arena_bytes: usize,
    // Phase 1: KDA
    q_proj: ArenaSliceSpec,
    k_proj: ArenaSliceSpec,
    v_proj: ArenaSliceSpec,
    f_low: ArenaSliceSpec,
    f_proj: ArenaSliceSpec,
    beta_proj: ArenaSliceSpec,
    g_low: ArenaSliceSpec,
    g_proj: ArenaSliceSpec,
    kda_gated: ArenaSliceSpec,
    kda_q_prep: ArenaSliceSpec,
    kda_k_prep: ArenaSliceSpec,
    kda_v_prep: ArenaSliceSpec,
    kda_decay_prep: ArenaSliceSpec,
    kda_beta_prep: ArenaSliceSpec,
    kda_o_scratch: ArenaSliceSpec,
    // Phase 2: DSA
    q_a_raw: ArenaSliceSpec,
    q_resid: ArenaSliceSpec,
    q_heads: ArenaSliceSpec,
    q_absorbed: ArenaSliceSpec,
    kv_raw: ArenaSliceSpec,
    latent_cur: ArenaSliceSpec,
    idx_q: ArenaSliceSpec,
    idx_k_raw: ArenaSliceSpec,
    idx_k: ArenaSliceSpec,
    idx_gate: ArenaSliceSpec,
    idx_w: ArenaSliceSpec,
    pool_scores: ArenaSliceSpec,
    selected_tokens: ArenaSliceSpec,
    selected_counts: ArenaSliceSpec,
    mla_scores: ArenaSliceSpec,
    mla_attn: ArenaSliceSpec,
    mla_values: ArenaSliceSpec,
    // Phase 3: Dense FFN
    ffn_gate: ArenaSliceSpec,
    ffn_up: ArenaSliceSpec,
    // Phase 4: MoE FFN
    router_logits: ArenaSliceSpec,
    router_experts: ArenaSliceSpec,
    bank_slot_indices: ArenaSliceSpec,
    router_weights: ArenaSliceSpec,
    moe_tile_meta: ArenaSliceSpec,
    moe_gate: ArenaSliceSpec,
    moe_up: ArenaSliceSpec,
    moe_expert_outs: ArenaSliceSpec,
    shared_gate: ArenaSliceSpec,
    shared_up: ArenaSliceSpec,
    shared_down: ArenaSliceSpec,
    total_device_bytes: u64,
}

impl ScratchLayout {
    fn compute(
        config: &Glm5Config,
        max_seq_len: usize,
        max_cols: usize,
    ) -> Result<Self, Glm5RunnerError> {
        let max_cols = max_cols.max(MAX_DECODE_COLUMNS);
        let hidden = config.hidden();
        let hc_dim = checked_mul2(hidden, HC_STREAMS)?;
        let kda = config.kda();
        let mla = config.mla();
        let idx = config.indexer();
        let top_k = config.experts_per_tok();
        let n_exp = config.num_experts();
        let dense_inter = config.dense_ffn();
        let exp_inter = config.expert_ffn();
        let sh_inter = config.shared_ffn();
        let vocab = config.vocab_size();

        let max_pools_stride = (max_seq_len / KPOOL_SIZE).max(1);
        let max_sel_stride = idx
            .pool_budget()
            .checked_mul(KPOOL_SIZE)
            .and_then(|v| v.checked_add(KPOOL_SIZE - 1))
            .ok_or(CacheError::CapacityOverflow)?;

        let max_pairs = checked_mul2(max_cols, top_k)?;

        let y_q8_bytes = [
            checked_mul2(max_cols, q8_1_row_bytes(hc_dim)?)?,
            checked_mul2(max_cols, q8_1_row_bytes(hidden)?)?,
            checked_mul2(max_cols, q8_1_row_bytes(kda.inner())?)?,
            checked_mul2(max_cols, q8_1_row_bytes(kda.head_dim())?)?,
            checked_mul2(max_cols, q8_1_row_bytes(mla.q_rank())?)?,
            checked_mul3(max_cols, mla.heads(), q8_1_row_bytes(mla.key_dim())?)?,
            checked_mul3(max_cols, mla.heads(), q8_1_row_bytes(mla.latent())?)?,
            checked_mul2(
                max_cols,
                q8_1_row_bytes(checked_mul2(mla.heads(), mla.value_dim())?)?,
            )?,
            checked_mul2(max_cols, q8_1_row_bytes(dense_inter)?)?,
            checked_mul2(max_pairs, q8_1_row_bytes(exp_inter)?)?,
            checked_mul2(max_cols, q8_1_row_bytes(sh_inter)?)?,
        ]
        .into_iter()
        .max()
        .unwrap_or(36)
        .max(36);

        let y_q8_alt_bytes = [
            checked_mul2(max_pairs, q8_1_row_bytes(exp_inter)?)?,
            checked_mul2(max_cols, q8_1_row_bytes(kda.head_dim())?)?,
            checked_mul2(max_cols, q8_1_row_bytes(sh_inter)?)?,
        ]
        .into_iter()
        .max()
        .unwrap_or(36)
        .max(36);

        let step_in_bytes = max_cols
            .checked_mul(hidden)
            .and_then(|v| v.checked_add(max_cols.checked_mul(2)?))
            .and_then(|v| v.checked_mul(4))
            .ok_or(CacheError::CapacityOverflow)?
            .max(16);
        let status_raw = max_cols
            .checked_mul(8)
            .ok_or(CacheError::CapacityOverflow)?;
        let status_max_bytes = status_raw
            .checked_add(15)
            .map(|v| v & !15)
            .ok_or(CacheError::CapacityOverflow)?;
        let hidden_out_bytes = checked_mul3(2, max_cols, hidden)?
            .checked_mul(4)
            .ok_or(CacheError::CapacityOverflow)?;
        let logits_max_bytes = checked_mul2(MAX_DECODE_COLUMNS, vocab)?
            .checked_mul(4)
            .ok_or(CacheError::CapacityOverflow)?;
        let step_out_bytes = status_max_bytes
            .checked_add(hidden_out_bytes)
            .and_then(|v| v.checked_add(logits_max_bytes))
            .ok_or(CacheError::CapacityOverflow)?
            .max(16);
        let moe_tile_meta_bytes = max_pairs
            .checked_mul(4)
            .and_then(|v| v.checked_add(1))
            .and_then(|v| v.checked_mul(4))
            .ok_or(CacheError::CapacityOverflow)?
            .max(16);

        // Phase 1: KDA.
        // Lifetimes inside Phase 1 are disjoint across stages so we alias non-overlapping
        // buffers without ever passing two aliased pointers to the same `__restrict__` kernel:
        // - `f_low` / `g_low` die immediately after `quantize_two_q8_1`, before `kda_prefill_prep`
        //   or `kda_step_batch*` runs, so they share the leading bytes of `kda_q_prep` /
        //   `kda_k_prep` (`head_dim <= inner` whenever `heads >= 1`).
        // - `f_proj` dies after `kda_prefill_prep`, before `kda_prefill_recurrence` writes
        //   `kda_o_scratch`, so `kda_o_scratch` aliases `f_proj`.
        // - `kda_gated` is only written by `kda_prefill_out_q8_1` (after `kda_q_prep` dies) or
        //   by `kda_step_batch*` (which never touches `kda_q_prep`), so `kda_gated` aliases
        //   `kda_q_prep`.
        let mut kda_cur = ArenaCursor::default();
        let q_proj = kda_cur.reserve_f32(checked_mul2(max_cols, kda.inner())?)?;
        let k_proj = kda_cur.reserve_f32(checked_mul2(max_cols, kda.inner())?)?;
        let v_proj = kda_cur.reserve_f32(checked_mul2(max_cols, kda.inner())?)?;
        let f_proj = kda_cur.reserve_f32(checked_mul2(max_cols, kda.inner())?)?;
        let beta_proj = kda_cur.reserve_f32(checked_mul2(max_cols, kda.heads())?)?;
        let g_proj = kda_cur.reserve_f32(checked_mul2(max_cols, kda.inner())?)?;
        let kda_q_prep = kda_cur.reserve_f32(checked_mul2(max_cols, kda.inner())?)?;
        let kda_k_prep = kda_cur.reserve_f32(checked_mul2(max_cols, kda.inner())?)?;
        let kda_v_prep = kda_cur.reserve_f32(checked_mul2(max_cols, kda.inner())?)?;
        let kda_decay_prep = kda_cur.reserve_f32(checked_mul2(max_cols, kda.inner())?)?;
        let kda_beta_prep = kda_cur.reserve_f32(checked_mul2(max_cols, kda.heads())?)?;
        let low_bytes = checked_f32_bytes(checked_mul2(max_cols, kda.head_dim())?)?;
        let f_low = ArenaSliceSpec {
            offset: kda_q_prep.offset,
            bytes: low_bytes,
        };
        let g_low = ArenaSliceSpec {
            offset: kda_k_prep.offset,
            bytes: low_bytes,
        };
        let kda_gated = kda_q_prep;
        let kda_o_scratch = f_proj;

        // Phase 2: DSA.
        // Only `q_absorbed`, `selected_tokens`, and `selected_counts` survive across the
        // indexer-to-MLA boundary (`indexer_topk_select_accum` -> `mla_scores_f32`/`mla_attend`).
        // All pre-MLA indexer buffers (`q_a_raw..pool_scores`) die before MLA starts, so the
        // post-MLA buffers (`mla_scores`, `mla_attn`, `mla_values`) share their arena region
        // without any overlapping lifetimes.
        let mut dsa_cur = ArenaCursor::default();
        let q_absorbed = dsa_cur.reserve_f32(checked_mul3(max_cols, mla.heads(), mla.latent())?)?;
        let selected_tokens = dsa_cur.reserve_f32(checked_mul2(max_cols, max_sel_stride)?)?;
        let selected_counts = dsa_cur.reserve_f32(max_cols)?;
        let mut dsa_pre_cur = dsa_cur;
        let q_a_raw = dsa_pre_cur.reserve_f32(checked_mul2(max_cols, mla.q_rank())?)?;
        let q_resid = dsa_pre_cur.reserve_f32(checked_mul2(max_cols, mla.q_rank())?)?;
        let q_heads =
            dsa_pre_cur.reserve_f32(checked_mul3(max_cols, mla.heads(), mla.key_dim())?)?;
        let kv_raw = dsa_pre_cur.reserve_f32(checked_mul2(max_cols, mla.latent())?)?;
        let latent_cur = dsa_pre_cur.reserve_f32(checked_mul2(max_cols, mla.latent())?)?;
        let idx_q =
            dsa_pre_cur.reserve_f32(checked_mul3(max_cols, idx.heads(), idx.head_dim())?)?;
        let idx_k_raw = dsa_pre_cur.reserve_f32(checked_mul2(max_cols, idx.head_dim())?)?;
        let idx_k = dsa_pre_cur.reserve_f32(checked_mul2(max_cols, idx.head_dim())?)?;
        let idx_gate = dsa_pre_cur.reserve_f32(checked_mul2(max_cols, idx.head_dim())?)?;
        let idx_w = dsa_pre_cur.reserve_f32(checked_mul2(max_cols, idx.heads())?)?;
        let pool_scores = dsa_pre_cur.reserve_f32(checked_mul2(max_cols, max_pools_stride)?)?;
        let mut dsa_post_cur = dsa_cur;
        let mla_scores = dsa_post_cur.reserve_f32(checked_mul3(
            max_cols.min(MLA_PARALLEL_STRIP_COLS),
            mla.heads(),
            max_sel_stride,
        )?)?;
        let mla_attn =
            dsa_post_cur.reserve_f32(checked_mul3(max_cols, mla.heads(), mla.latent())?)?;
        let mla_values =
            dsa_post_cur.reserve_f32(checked_mul3(max_cols, mla.heads(), mla.value_dim())?)?;
        let dsa_total_bytes = dsa_pre_cur.total_bytes().max(dsa_post_cur.total_bytes());

        // Phase 3: Dense FFN
        let mut dense_cur = ArenaCursor::default();
        let ffn_gate = dense_cur.reserve_f32(checked_mul2(max_cols, dense_inter)?)?;
        let ffn_up = dense_cur.reserve_f32(checked_mul2(max_cols, dense_inter)?)?;

        // Phase 4: MoE FFN
        let mut moe_cur = ArenaCursor::default();
        let router_logits = moe_cur.reserve_f32(checked_mul2(max_cols, n_exp)?)?;
        let router_experts = moe_cur.reserve_f32(max_pairs)?;
        let bank_slot_indices = moe_cur.reserve_f32(max_pairs)?;
        let router_weights = moe_cur.reserve_f32(max_pairs)?;
        let moe_tile_meta = moe_cur.reserve(moe_tile_meta_bytes)?;
        let moe_gate = moe_cur.reserve_f32(checked_mul2(max_pairs, exp_inter)?)?;
        let moe_up = moe_cur.reserve_f32(checked_mul2(max_pairs, exp_inter)?)?;
        let moe_expert_outs = moe_cur.reserve_f32(checked_mul2(max_pairs, hidden)?)?;
        let shared_gate = moe_cur.reserve_f32(checked_mul2(max_cols, sh_inter)?)?;
        let shared_up = moe_cur.reserve_f32(checked_mul2(max_cols, sh_inter)?)?;
        let shared_down = moe_cur.reserve_f32(checked_mul2(max_cols, hidden)?)?;

        let sublayer_arena_bytes = kda_cur
            .total_bytes()
            .max(dsa_total_bytes)
            .max(dense_cur.total_bytes())
            .max(moe_cur.total_bytes())
            .max(SCRATCH_SLICE_ALIGN);

        let fixed_sizes: [usize; 17] = [
            IQ2XS_GRID.len() * 8,
            IQ3XXS_GRID.len() * 4,
            step_in_bytes,
            step_out_bytes,
            checked_f32_bytes(checked_mul2(max_cols, hc_dim)?)?,
            checked_f32_bytes(checked_mul2(max_cols, hc_dim)?)?,
            checked_f32_bytes(checked_mul2(max_cols, hc_dim)?)?,
            checked_f32_bytes(checked_mul2(max_cols, HC_MIX)?)?,
            checked_f32_bytes(checked_mul2(max_cols, HC_STREAMS)?)?,
            checked_f32_bytes(checked_mul2(max_cols, HC_STREAMS)?)?,
            checked_f32_bytes(checked_mul3(max_cols, HC_STREAMS, HC_STREAMS)?)?,
            checked_f32_bytes(checked_mul2(max_cols, hidden)?)?,
            checked_f32_bytes(checked_mul2(max_cols, hidden)?)?,
            checked_f32_bytes(checked_mul2(max_cols, hidden)?)?,
            y_q8_bytes,
            y_q8_alt_bytes,
            sublayer_arena_bytes,
        ];
        let mut total_device_bytes = 0u64;
        for sz in fixed_sizes {
            total_device_bytes = total_device_bytes
                .checked_add(u64::try_from(sz).map_err(|_| CacheError::CapacityOverflow)?)
                .ok_or(CacheError::CapacityOverflow)?;
        }

        Ok(Self {
            max_cols,
            max_pools_stride,
            max_sel_stride,
            step_in_bytes,
            step_out_bytes,
            y_q8_bytes,
            y_q8_alt_bytes,
            moe_tile_meta_bytes,
            sublayer_arena_bytes,
            q_proj,
            k_proj,
            v_proj,
            f_low,
            f_proj,
            beta_proj,
            g_low,
            g_proj,
            kda_gated,
            kda_q_prep,
            kda_k_prep,
            kda_v_prep,
            kda_decay_prep,
            kda_beta_prep,
            kda_o_scratch,
            q_a_raw,
            q_resid,
            q_heads,
            q_absorbed,
            kv_raw,
            latent_cur,
            idx_q,
            idx_k_raw,
            idx_k,
            idx_gate,
            idx_w,
            pool_scores,
            selected_tokens,
            selected_counts,
            mla_scores,
            mla_attn,
            mla_values,
            ffn_gate,
            ffn_up,
            router_logits,
            router_experts,
            bank_slot_indices,
            router_weights,
            moe_tile_meta,
            moe_gate,
            moe_up,
            moe_expert_outs,
            shared_gate,
            shared_up,
            shared_down,
            total_device_bytes,
        })
    }
}

/// Computes the exact total device scratch bytes allocated by [`Glm5GpuExecutor::new`] for
/// `(config, max_seq_len, max_cols)` with 4-phase sublayer scratch aliasing.
pub fn estimate_glm5_gpu_scratch_bytes(
    config: &Glm5Config,
    max_seq_len: usize,
    max_cols: usize,
) -> Result<u64, Glm5RunnerError> {
    Ok(ScratchLayout::compute(config, max_seq_len, max_cols)?.total_device_bytes)
}

#[derive(Debug)]
struct Glm5GpuScratch {
    max_cols: usize,
    max_pools_stride: usize,
    max_sel_stride: usize,
    total_device_bytes: u64,
    iq2_grid: DevicePtr,
    iq3_grid: DevicePtr,
    // Packed H2D step input staging: [embed_in | slot_ids | positions]
    d_step_in: DevicePtr,
    // Packed D2H step output staging: [dsa_status (16B-aligned) | trunk_out | hc_mean | logits]
    d_step_out: DevicePtr,
    streams_a: DevicePtr,
    streams_b: DevicePtr,
    hc_normed: DevicePtr,
    hc_mixes: DevicePtr,
    hc_pre: DevicePtr,
    hc_post: DevicePtr,
    hc_comb: DevicePtr,
    collapsed: DevicePtr,
    normed_cols: DevicePtr,
    sublayer_cols: DevicePtr,
    y_q8_1: DevicePtr,
    // Distinct secondary Q8_1 scratch for conflict-free `moe_gate_up_swiglu_q8_1`,
    // `quantize_two_q8_1`, and shared-expert SwiGLU without clobbering `y_q8_1`.
    y_q8_1_alt: DevicePtr,
    // Phase 1 (KDA) — aliased from `sublayer_work_arena`
    q_proj: DevicePtr,
    k_proj: DevicePtr,
    v_proj: DevicePtr,
    f_low: DevicePtr,
    f_proj: DevicePtr,
    beta_proj: DevicePtr,
    g_low: DevicePtr,
    g_proj: DevicePtr,
    kda_gated: DevicePtr,
    kda_q_prep: DevicePtr,
    kda_k_prep: DevicePtr,
    kda_v_prep: DevicePtr,
    kda_decay_prep: DevicePtr,
    kda_beta_prep: DevicePtr,
    kda_o_scratch: DevicePtr,
    // Phase 2 (DSA) — aliased from `sublayer_work_arena`
    q_a_raw: DevicePtr,
    q_resid: DevicePtr,
    q_heads: DevicePtr,
    q_absorbed: DevicePtr,
    kv_raw: DevicePtr,
    latent_cur: DevicePtr,
    idx_q: DevicePtr,
    idx_k_raw: DevicePtr,
    idx_k: DevicePtr,
    idx_gate: DevicePtr,
    idx_w: DevicePtr,
    pool_scores: DevicePtr,
    selected_tokens: DevicePtr,
    selected_counts: DevicePtr,
    mla_scores: DevicePtr,
    mla_attn: DevicePtr,
    mla_values: DevicePtr,
    // Phase 3 (Dense FFN) — aliased from `sublayer_work_arena`
    ffn_gate: DevicePtr,
    ffn_up: DevicePtr,
    // Phase 4 (MoE FFN) — aliased from `sublayer_work_arena`
    router_logits: DevicePtr,
    router_experts: DevicePtr,
    bank_slot_indices: DevicePtr,
    router_weights: DevicePtr,
    // Contiguous bucket arrays for `fwe_glm_moe_int8_tile_*`:
    // [bucket_pairs | tile_expert | tile_start | tile_count | total_tiles]
    moe_tile_meta: DevicePtr,
    moe_gate: DevicePtr,
    moe_up: DevicePtr,
    moe_expert_outs: DevicePtr,
    shared_gate: DevicePtr,
    shared_up: DevicePtr,
    shared_down: DevicePtr,
    // Reusable host byte staging (zero hot-path allocations after init)
    host_stage: Vec<u8>,
    host_u32_stage: Vec<u32>,
    host_slots_stage: Vec<u32>,
    host_stage_f32: Vec<f32>,
    prefill_hc_means_host: Box<[f32]>,
    prefill_ties_host: Box<[u64]>,
    prefill_slot_ids_host: Box<[u32]>,
    prefill_positions_host: Box<[u32]>,
}

impl Glm5GpuScratch {
    fn alloc<B: GpuDeviceBackend>(
        dev: &mut B,
        config: &Glm5Config,
        max_seq_len: usize,
        max_cols: usize,
    ) -> Result<Self, Glm5RunnerError> {
        let layout = ScratchLayout::compute(config, max_seq_len, max_cols)?;
        let max_cols = layout.max_cols;
        let hidden = config.hidden();
        let hc_dim = checked_mul2(hidden, HC_STREAMS)?;
        let top_k = config.experts_per_tok();

        let mut iq2_bytes = Vec::with_capacity(IQ2XS_GRID.len() * 8);
        for &g in &IQ2XS_GRID {
            iq2_bytes.extend_from_slice(&g.to_le_bytes());
        }
        let iq2_grid = dev.upload_readonly_weight(&iq2_bytes)?;

        let mut iq3_bytes = Vec::with_capacity(IQ3XXS_GRID.len() * 4);
        for &g in &IQ3XXS_GRID {
            iq3_bytes.extend_from_slice(&g.to_le_bytes());
        }
        let iq3_grid = dev.upload_readonly_weight(&iq3_bytes)?;

        let alloc_f32 = |dev: &mut B, elems: usize| -> Result<DevicePtr, Glm5RunnerError> {
            Ok(dev.alloc_device(checked_f32_bytes(elems)?)?)
        };

        let sublayer_work_arena = dev.alloc_device(layout.sublayer_arena_bytes)?;
        let slice_arena = |spec: ArenaSliceSpec| -> Result<DevicePtr, Glm5RunnerError> {
            Ok(sublayer_work_arena.slice(spec.offset, spec.bytes)?)
        };

        let host_stage_cap = layout
            .step_out_bytes
            .max(layout.step_in_bytes)
            .max(layout.moe_tile_meta_bytes);

        Ok(Self {
            max_cols,
            max_pools_stride: layout.max_pools_stride,
            max_sel_stride: layout.max_sel_stride,
            total_device_bytes: layout.total_device_bytes,
            iq2_grid,
            iq3_grid,
            d_step_in: dev.alloc_device(layout.step_in_bytes)?,
            d_step_out: dev.alloc_device(layout.step_out_bytes)?,
            streams_a: alloc_f32(dev, checked_mul2(max_cols, hc_dim)?)?,
            streams_b: alloc_f32(dev, checked_mul2(max_cols, hc_dim)?)?,
            hc_normed: alloc_f32(dev, checked_mul2(max_cols, hc_dim)?)?,
            hc_mixes: alloc_f32(dev, checked_mul2(max_cols, HC_MIX)?)?,
            hc_pre: alloc_f32(dev, checked_mul2(max_cols, HC_STREAMS)?)?,
            hc_post: alloc_f32(dev, checked_mul2(max_cols, HC_STREAMS)?)?,
            hc_comb: alloc_f32(dev, checked_mul3(max_cols, HC_STREAMS, HC_STREAMS)?)?,
            collapsed: alloc_f32(dev, checked_mul2(max_cols, hidden)?)?,
            normed_cols: alloc_f32(dev, checked_mul2(max_cols, hidden)?)?,
            sublayer_cols: alloc_f32(dev, checked_mul2(max_cols, hidden)?)?,
            y_q8_1: dev.alloc_device(layout.y_q8_bytes)?,
            y_q8_1_alt: dev.alloc_device(layout.y_q8_alt_bytes)?,
            q_proj: slice_arena(layout.q_proj)?,
            k_proj: slice_arena(layout.k_proj)?,
            v_proj: slice_arena(layout.v_proj)?,
            f_low: slice_arena(layout.f_low)?,
            f_proj: slice_arena(layout.f_proj)?,
            beta_proj: slice_arena(layout.beta_proj)?,
            g_low: slice_arena(layout.g_low)?,
            g_proj: slice_arena(layout.g_proj)?,
            kda_gated: slice_arena(layout.kda_gated)?,
            kda_q_prep: slice_arena(layout.kda_q_prep)?,
            kda_k_prep: slice_arena(layout.kda_k_prep)?,
            kda_v_prep: slice_arena(layout.kda_v_prep)?,
            kda_decay_prep: slice_arena(layout.kda_decay_prep)?,
            kda_beta_prep: slice_arena(layout.kda_beta_prep)?,
            kda_o_scratch: slice_arena(layout.kda_o_scratch)?,
            q_a_raw: slice_arena(layout.q_a_raw)?,
            q_resid: slice_arena(layout.q_resid)?,
            q_heads: slice_arena(layout.q_heads)?,
            q_absorbed: slice_arena(layout.q_absorbed)?,
            kv_raw: slice_arena(layout.kv_raw)?,
            latent_cur: slice_arena(layout.latent_cur)?,
            idx_q: slice_arena(layout.idx_q)?,
            idx_k_raw: slice_arena(layout.idx_k_raw)?,
            idx_k: slice_arena(layout.idx_k)?,
            idx_gate: slice_arena(layout.idx_gate)?,
            idx_w: slice_arena(layout.idx_w)?,
            pool_scores: slice_arena(layout.pool_scores)?,
            selected_tokens: slice_arena(layout.selected_tokens)?,
            selected_counts: slice_arena(layout.selected_counts)?,
            mla_scores: slice_arena(layout.mla_scores)?,
            mla_attn: slice_arena(layout.mla_attn)?,
            mla_values: slice_arena(layout.mla_values)?,
            ffn_gate: slice_arena(layout.ffn_gate)?,
            ffn_up: slice_arena(layout.ffn_up)?,
            router_logits: slice_arena(layout.router_logits)?,
            router_experts: slice_arena(layout.router_experts)?,
            bank_slot_indices: slice_arena(layout.bank_slot_indices)?,
            router_weights: slice_arena(layout.router_weights)?,
            moe_tile_meta: slice_arena(layout.moe_tile_meta)?,
            moe_gate: slice_arena(layout.moe_gate)?,
            moe_up: slice_arena(layout.moe_up)?,
            moe_expert_outs: slice_arena(layout.moe_expert_outs)?,
            shared_gate: slice_arena(layout.shared_gate)?,
            shared_up: slice_arena(layout.shared_up)?,
            shared_down: slice_arena(layout.shared_down)?,
            host_stage: Vec::with_capacity(host_stage_cap),
            host_u32_stage: vec![0_u32; max_cols * top_k.max(2)],
            host_slots_stage: vec![0_u32; max_cols * top_k.max(1)],
            host_stage_f32: Vec::new(),
            prefill_hc_means_host: vec![0.0_f32; max_cols * hidden].into_boxed_slice(),
            prefill_ties_host: vec![0_u64; max_cols].into_boxed_slice(),
            prefill_slot_ids_host: vec![0_u32; max_cols].into_boxed_slice(),
            prefill_positions_host: vec![0_u32; max_cols].into_boxed_slice(),
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct MoeTileBuckets {
    bucket_pairs: DevicePtr,
    tile_expert: DevicePtr,
    tile_start: DevicePtr,
    tile_count: DevicePtr,
    total_tiles: DevicePtr,
    max_tiles: usize,
}

enum InPassLmHead<'a> {
    None,
    LastColumn { logits_out: &'a mut [f32] },
    AllColumns { logits_out: &'a mut [f32] },
}

/// Single vendor-neutral GPU executor for GLM-5.3-Flash shared across CUDA and HIP.
pub struct Glm5GpuExecutor<B: GpuDeviceBackend> {
    dev: B,
    config: Glm5Config,
    policy: Glm5GpuPrefillPolicy,
    kernels: Glm5GpuKernels,
    weights: Glm5GpuWeights,
    arena: Glm5GpuStateArena,
    scratch: Glm5GpuScratch,
    bank_resolver: Option<Box<dyn Glm5GpuBankResolver>>,
}

impl<B: GpuDeviceBackend> fmt::Debug for Glm5GpuExecutor<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Glm5GpuExecutor")
            .field("target", &self.dev.target().id())
            .field("policy", &self.policy)
            .field("slot_capacity", &self.arena.slot_capacity)
            .field("max_seq_len", &self.arena.max_seq_len)
            .field("has_bank_resolver", &self.bank_resolver.is_some())
            .finish()
    }
}

impl<B: GpuDeviceBackend> Glm5GpuExecutor<B> {
    /// Initializes the generic GPU executor over an already-compiled kernel table, uploaded
    /// weights, and multi-slot state arena.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mut dev: B,
        config: Glm5Config,
        max_seq_len: usize,
        initial_slots: usize,
        max_scratch_cols: usize,
        policy: Glm5GpuPrefillPolicy,
        kernels: Glm5GpuKernels,
        weights: Glm5GpuWeights,
        bank_resolver: Option<Box<dyn Glm5GpuBankResolver>>,
    ) -> Result<Self, Glm5RunnerError> {
        if weights.layers.len() != config.spec().layers() {
            return Err(Glm5RunnerError::ConfigMismatch);
        }
        // The KDA kernels stage one head in fixed LDS arrays and skip any launch with a wider
        // head, so refuse such a config here rather than produce zeros mid-forward.
        if config.kda_layer_count() > 0 && config.kda().head_dim() > KDA_MAX_HEAD_DIM {
            return Err(Glm5RunnerError::Backend(Box::new(
                BackendError::InvalidCapability("GLM-5 KDA requires head_dim <= 256"),
            )));
        }
        let arena = Glm5GpuStateArena::alloc(&mut dev, &config, max_seq_len, initial_slots)?;
        let scratch = Glm5GpuScratch::alloc(&mut dev, &config, max_seq_len, max_scratch_cols)?;
        Ok(Self {
            dev,
            config,
            policy,
            kernels,
            weights,
            arena,
            scratch,
            bank_resolver,
        })
    }

    #[must_use]
    pub const fn backend(&self) -> &B {
        &self.dev
    }

    #[must_use]
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.dev
    }

    #[must_use]
    pub const fn policy(&self) -> Glm5GpuPrefillPolicy {
        self.policy
    }

    #[must_use]
    pub const fn max_scratch_cols(&self) -> usize {
        self.scratch.max_cols
    }

    #[must_use]
    pub const fn scratch_device_bytes(&self) -> u64 {
        self.scratch.total_device_bytes
    }

    const fn k1_rows_per_cta(weight: IeeeDotWeight) -> u32 {
        match weight {
            IeeeDotWeight::Iq2Xs | IeeeDotWeight::Iq3Xxs | IeeeDotWeight::Iq4Xs => 16,
            _ => 8,
        }
    }

    fn quantize_q8_1(
        dev: &mut B,
        kernels: &Glm5GpuKernels,
        x_ptr: DevicePtr,
        y_ptr: DevicePtr,
        in_dim: usize,
        n_rows: usize,
    ) -> Result<(), Glm5RunnerError> {
        let total_blocks = (in_dim / 32)
            .checked_mul(n_rows)
            .ok_or(CacheError::CapacityOverflow)?;
        let grid_x = ceil_div_u32(to_u32(total_blocks)?, WARPS_PER_BLOCK);
        dev.launch(
            kernels.quantize_q8_1,
            [grid_x, 1, 1],
            [32, WARPS_PER_BLOCK, 1],
            0,
            &[
                KernelArg::DevPtr(x_ptr),
                KernelArg::DevPtr(y_ptr),
                KernelArg::U32(to_u32(in_dim)?),
                KernelArg::U32(to_u32(n_rows)?),
            ],
            StreamHandle::DEFAULT,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn quantize_two_q8_1(
        dev: &mut B,
        kernels: &Glm5GpuKernels,
        x0_ptr: DevicePtr,
        y0_ptr: DevicePtr,
        dim0: usize,
        x1_ptr: DevicePtr,
        y1_ptr: DevicePtr,
        dim1: usize,
        n_rows: usize,
    ) -> Result<(), Glm5RunnerError> {
        let total_dim = dim0.checked_add(dim1).ok_or(CacheError::CapacityOverflow)?;
        let total_blocks = (total_dim / 32)
            .checked_mul(n_rows)
            .ok_or(CacheError::CapacityOverflow)?;
        let grid_x = ceil_div_u32(to_u32(total_blocks)?, WARPS_PER_BLOCK);
        dev.launch(
            kernels.quantize_two_q8_1,
            [grid_x, 1, 1],
            [32, WARPS_PER_BLOCK, 1],
            0,
            &[
                KernelArg::DevPtr(x0_ptr),
                KernelArg::DevPtr(y0_ptr),
                KernelArg::U32(to_u32(dim0)?),
                KernelArg::DevPtr(x1_ptr),
                KernelArg::DevPtr(y1_ptr),
                KernelArg::U32(to_u32(dim1)?),
                KernelArg::U32(to_u32(n_rows)?),
            ],
            StreamHandle::DEFAULT,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_rms_norm_q8_1(
        dev: &mut B,
        kernels: &Glm5GpuKernels,
        x: DevicePtr,
        weight: DevicePtr,
        normed_out: DevicePtr,
        y_q8_1: DevicePtr,
        n: usize,
        n_rows: usize,
        eps: f32,
        has_weight: bool,
        write_normed: bool,
    ) -> Result<(), Glm5RunnerError> {
        let n_rows_u32 = to_u32(n_rows)?;
        let args = [
            KernelArg::DevPtr(x),
            KernelArg::DevPtr(weight),
            KernelArg::DevPtr(normed_out),
            KernelArg::DevPtr(y_q8_1),
            KernelArg::U32(to_u32(n)?),
            KernelArg::U32(n_rows_u32),
            KernelArg::F32(eps),
            KernelArg::U32(u32::from(has_weight)),
            KernelArg::U32(u32::from(write_normed)),
        ];
        if n_rows >= RMS_NORM_WARP_MIN_ROWS {
            dev.launch(
                kernels.rms_norm_q8_1_warp,
                [ceil_div_u32(n_rows_u32, WARPS_PER_BLOCK), 1, 1],
                [32, WARPS_PER_BLOCK, 1],
                0,
                &args,
                StreamHandle::DEFAULT,
            )?;
        } else {
            dev.launch(
                kernels.rms_norm_q8_1,
                [n_rows_u32, 1, 1],
                [32, 8, 1],
                0,
                &args,
                StreamHandle::DEFAULT,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dense_matmul(
        dev: &mut B,
        kernels: &Glm5GpuKernels,
        iq2_grid: DevicePtr,
        iq3_grid: DevicePtr,
        mat: GpuQuantMatrix,
        y_q8_1: DevicePtr,
        out: DevicePtr,
        n_cols: usize,
        policy: Glm5GpuPrefillPolicy,
    ) -> Result<(), Glm5RunnerError> {
        let w_idx = weight_index(mat.weight);
        let in_u32 = to_u32(mat.in_dim)?;
        let out_u32 = to_u32(mat.out_dim)?;
        if policy.use_int8_tile(n_cols) {
            let fn_h = kernels.int8_tile[w_idx];
            let grid = [
                ceil_div_u32(out_u32, 64),
                ceil_div_u32(to_u32(n_cols)?, 64),
                1,
            ];
            let args_plain = [
                KernelArg::DevPtr(mat.ptr),
                KernelArg::DevPtr(y_q8_1),
                KernelArg::DevPtr(out),
                KernelArg::U32(in_u32),
                KernelArg::U32(out_u32),
                KernelArg::U32(to_u32(n_cols)?),
            ];
            let args_iq2 = [
                KernelArg::DevPtr(mat.ptr),
                KernelArg::DevPtr(iq2_grid),
                KernelArg::DevPtr(y_q8_1),
                KernelArg::DevPtr(out),
                KernelArg::U32(in_u32),
                KernelArg::U32(out_u32),
                KernelArg::U32(to_u32(n_cols)?),
            ];
            let args_iq3 = [
                KernelArg::DevPtr(mat.ptr),
                KernelArg::DevPtr(iq3_grid),
                KernelArg::DevPtr(y_q8_1),
                KernelArg::DevPtr(out),
                KernelArg::U32(in_u32),
                KernelArg::U32(out_u32),
                KernelArg::U32(to_u32(n_cols)?),
            ];
            let args: &[KernelArg] = match mat.weight {
                IeeeDotWeight::Iq2Xs => &args_iq2,
                IeeeDotWeight::Iq3Xxs => &args_iq3,
                _ => &args_plain,
            };
            dev.launch(fn_h, grid, [32, 8, 1], 0, args, StreamHandle::DEFAULT)?;
            return Ok(());
        }

        let y_row_bytes = q8_1_row_bytes(mat.in_dim)?;
        let out_col_bytes = mat
            .out_dim
            .checked_mul(4)
            .ok_or(CacheError::CapacityOverflow)?;
        if n_cols == 1
            && ceil_div_u32(out_u32, Self::k1_rows_per_cta(mat.weight)) >= kernels.fill_ctas
        {
            let fn_h = kernels.gemv_k1[w_idx];
            let y_slice = y_q8_1.slice(0, y_row_bytes)?;
            let o_slice = out.slice(0, out_col_bytes)?;
            let grid_x = ceil_div_u32(out_u32, Self::k1_rows_per_cta(mat.weight));
            let args_plain = [
                KernelArg::DevPtr(mat.ptr),
                KernelArg::DevPtr(y_slice),
                KernelArg::DevPtr(o_slice),
                KernelArg::U32(in_u32),
                KernelArg::U32(out_u32),
            ];
            let args_iq2 = [
                KernelArg::DevPtr(mat.ptr),
                KernelArg::DevPtr(iq2_grid),
                KernelArg::DevPtr(y_slice),
                KernelArg::DevPtr(o_slice),
                KernelArg::U32(in_u32),
                KernelArg::U32(out_u32),
            ];
            let args_iq3 = [
                KernelArg::DevPtr(mat.ptr),
                KernelArg::DevPtr(iq3_grid),
                KernelArg::DevPtr(y_slice),
                KernelArg::DevPtr(o_slice),
                KernelArg::U32(in_u32),
                KernelArg::U32(out_u32),
            ];
            let args: &[KernelArg] = match mat.weight {
                IeeeDotWeight::Iq2Xs => &args_iq2,
                IeeeDotWeight::Iq3Xxs => &args_iq3,
                _ => &args_plain,
            };
            dev.launch(
                fn_h,
                [grid_x, 1, 1],
                [32, WARPS_PER_BLOCK, 1],
                0,
                args,
                StreamHandle::DEFAULT,
            )?;
            return Ok(());
        }

        let fn_h = kernels.gemv[w_idx];
        let warps_y = if out_u32 <= 64 {
            1
        } else if out_u32 <= 256 {
            2
        } else {
            WARPS_PER_BLOCK
        };
        let grid_x = ceil_div_u32(out_u32, warps_y);
        let mut col_off = 0usize;
        while col_off < n_cols {
            let strip = (n_cols - col_off).min(MAX_DECODE_COLUMNS);
            let y_slice = y_q8_1.slice(col_off * y_row_bytes, strip * y_row_bytes)?;
            let o_slice = out.slice(col_off * out_col_bytes, strip * out_col_bytes)?;
            let strip_u32 = to_u32(strip)?;
            let args_plain = [
                KernelArg::DevPtr(mat.ptr),
                KernelArg::DevPtr(y_slice),
                KernelArg::DevPtr(o_slice),
                KernelArg::U32(in_u32),
                KernelArg::U32(out_u32),
                KernelArg::U32(strip_u32),
            ];
            let args_iq2 = [
                KernelArg::DevPtr(mat.ptr),
                KernelArg::DevPtr(iq2_grid),
                KernelArg::DevPtr(y_slice),
                KernelArg::DevPtr(o_slice),
                KernelArg::U32(in_u32),
                KernelArg::U32(out_u32),
                KernelArg::U32(strip_u32),
            ];
            let args_iq3 = [
                KernelArg::DevPtr(mat.ptr),
                KernelArg::DevPtr(iq3_grid),
                KernelArg::DevPtr(y_slice),
                KernelArg::DevPtr(o_slice),
                KernelArg::U32(in_u32),
                KernelArg::U32(out_u32),
                KernelArg::U32(strip_u32),
            ];
            let args: &[KernelArg] = match mat.weight {
                IeeeDotWeight::Iq2Xs => &args_iq2,
                IeeeDotWeight::Iq3Xxs => &args_iq3,
                _ => &args_plain,
            };
            dev.launch(
                fn_h,
                [grid_x, 1, 1],
                [32, warps_y, 1],
                0,
                args,
                StreamHandle::DEFAULT,
            )?;
            col_off += strip;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_moe_gemv(
        dev: &mut B,
        kernels: &Glm5GpuKernels,
        iq2_grid: DevicePtr,
        iq3_grid: DevicePtr,
        weight: IeeeDotWeight,
        weights_ptr: DevicePtr,
        slot_indices: DevicePtr,
        y_q8_1: DevicePtr,
        out: DevicePtr,
        slot_stride_bytes: u64,
        in_dim: usize,
        out_dim: usize,
        n_cols: usize,
        top_k: usize,
        act_per_slot: bool,
    ) -> Result<(), Glm5RunnerError> {
        let fn_h = kernels.moe_gemv[weight_index(weight)];
        let in_u32 = to_u32(in_dim)?;
        let out_u32 = to_u32(out_dim)?;
        let n_cols_u32 = to_u32(n_cols)?;
        let top_k_u32 = to_u32(top_k)?;
        let act_u32 = u32::from(act_per_slot);
        let pairs = n_cols
            .checked_mul(top_k)
            .ok_or(CacheError::CapacityOverflow)?;
        let grid = [ceil_div_u32(out_u32, WARPS_PER_BLOCK), to_u32(pairs)?, 1];
        let args_plain = [
            KernelArg::DevPtr(weights_ptr),
            KernelArg::DevPtr(slot_indices),
            KernelArg::DevPtr(y_q8_1),
            KernelArg::DevPtr(out),
            KernelArg::U64(slot_stride_bytes),
            KernelArg::U32(in_u32),
            KernelArg::U32(out_u32),
            KernelArg::U32(n_cols_u32),
            KernelArg::U32(top_k_u32),
            KernelArg::U32(act_u32),
        ];
        let args_iq2 = [
            KernelArg::DevPtr(weights_ptr),
            KernelArg::DevPtr(iq2_grid),
            KernelArg::DevPtr(slot_indices),
            KernelArg::DevPtr(y_q8_1),
            KernelArg::DevPtr(out),
            KernelArg::U64(slot_stride_bytes),
            KernelArg::U32(in_u32),
            KernelArg::U32(out_u32),
            KernelArg::U32(n_cols_u32),
            KernelArg::U32(top_k_u32),
            KernelArg::U32(act_u32),
        ];
        let args_iq3 = [
            KernelArg::DevPtr(weights_ptr),
            KernelArg::DevPtr(iq3_grid),
            KernelArg::DevPtr(slot_indices),
            KernelArg::DevPtr(y_q8_1),
            KernelArg::DevPtr(out),
            KernelArg::U64(slot_stride_bytes),
            KernelArg::U32(in_u32),
            KernelArg::U32(out_u32),
            KernelArg::U32(n_cols_u32),
            KernelArg::U32(top_k_u32),
            KernelArg::U32(act_u32),
        ];
        let args: &[KernelArg] = match weight {
            IeeeDotWeight::Iq2Xs => &args_iq2,
            IeeeDotWeight::Iq3Xxs => &args_iq3,
            _ => &args_plain,
        };
        dev.launch(
            fn_h,
            grid,
            [32, WARPS_PER_BLOCK, 1],
            0,
            args,
            StreamHandle::DEFAULT,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_multi_dense_matmul(
        dev: &mut B,
        kernels: &Glm5GpuKernels,
        iq2_grid: DevicePtr,
        iq3_grid: DevicePtr,
        mats: &[(GpuQuantMatrix, DevicePtr)],
        y_q8_1: DevicePtr,
        n_cols: usize,
        policy: Glm5GpuPrefillPolicy,
    ) -> Result<(), Glm5RunnerError> {
        if mats.is_empty() {
            return Ok(());
        }
        if policy.use_int8_tile(n_cols) {
            for &(mat, out) in mats {
                Self::launch_dense_matmul(
                    dev, kernels, iq2_grid, iq3_grid, mat, y_q8_1, out, n_cols, policy,
                )?;
            }
            return Ok(());
        }

        // Group same-quant matrices (up to 6 per launch) while preserving bit-exact results.
        let mut visited = [false; MULTI_GEMV_MAX_MATS];
        debug_assert!(mats.len() <= MULTI_GEMV_MAX_MATS);
        for start in 0..mats.len() {
            if visited[start] {
                continue;
            }
            let (first_mat, _) = mats[start];
            let weight = first_mat.weight;
            let in_dim = first_mat.in_dim;
            let mut group = [(first_mat, mats[start].1); MULTI_GEMV_MAX_MATS];
            let mut g_len = 0usize;
            for (idx, &(mat, out)) in mats.iter().enumerate().skip(start) {
                if !visited[idx]
                    && mat.weight == weight
                    && mat.in_dim == in_dim
                    && g_len < MULTI_GEMV_MAX_MATS
                {
                    visited[idx] = true;
                    group[g_len] = (mat, out);
                    g_len += 1;
                }
            }
            if g_len == 1 {
                let (mat, out) = group[0];
                Self::launch_dense_matmul(
                    dev, kernels, iq2_grid, iq3_grid, mat, y_q8_1, out, n_cols, policy,
                )?;
                continue;
            }

            let y_row_bytes = q8_1_row_bytes(in_dim)?;
            let in_u32 = to_u32(in_dim)?;
            let mut ends = [0_u32; MULTI_GEMV_MAX_MATS];
            let mut acc_rows = 0usize;
            for i in 0..g_len {
                acc_rows = acc_rows
                    .checked_add(group[i].0.out_dim)
                    .ok_or(CacheError::CapacityOverflow)?;
                ends[i] = to_u32(acc_rows)?;
            }
            let end_last = ends[g_len - 1];
            for e in &mut ends[g_len..] {
                *e = end_last;
            }
            let n_mats_u32 = to_u32(g_len)?;

            if n_cols == 1
                && ceil_div_u32(end_last, Self::k1_rows_per_cta(weight)) >= kernels.fill_ctas
            {
                let fn_h = kernels.multi_gemv_k1[weight_index(weight)];
                let y_slice = y_q8_1.slice(0, y_row_bytes)?;
                let mut o_slices = [group[0].1; MULTI_GEMV_MAX_MATS];
                for i in 0..g_len {
                    let out_col_bytes = group[i]
                        .0
                        .out_dim
                        .checked_mul(4)
                        .ok_or(CacheError::CapacityOverflow)?;
                    o_slices[i] = group[i].1.slice(0, out_col_bytes)?;
                }
                let mut w_ptrs = [group[0].0.ptr; MULTI_GEMV_MAX_MATS];
                for i in 0..g_len {
                    w_ptrs[i] = group[i].0.ptr;
                }
                for i in g_len..MULTI_GEMV_MAX_MATS {
                    w_ptrs[i] = w_ptrs[0];
                    o_slices[i] = o_slices[0];
                }
                let grid_x = ceil_div_u32(end_last, Self::k1_rows_per_cta(weight));
                let args_plain = [
                    KernelArg::DevPtr(w_ptrs[0]),
                    KernelArg::DevPtr(o_slices[0]),
                    KernelArg::U32(ends[0]),
                    KernelArg::DevPtr(w_ptrs[1]),
                    KernelArg::DevPtr(o_slices[1]),
                    KernelArg::U32(ends[1]),
                    KernelArg::DevPtr(w_ptrs[2]),
                    KernelArg::DevPtr(o_slices[2]),
                    KernelArg::U32(ends[2]),
                    KernelArg::DevPtr(w_ptrs[3]),
                    KernelArg::DevPtr(o_slices[3]),
                    KernelArg::U32(ends[3]),
                    KernelArg::DevPtr(w_ptrs[4]),
                    KernelArg::DevPtr(o_slices[4]),
                    KernelArg::U32(ends[4]),
                    KernelArg::DevPtr(w_ptrs[5]),
                    KernelArg::DevPtr(o_slices[5]),
                    KernelArg::U32(ends[5]),
                    KernelArg::DevPtr(y_slice),
                    KernelArg::U32(n_mats_u32),
                    KernelArg::U32(in_u32),
                ];
                let args_iq2 = [
                    KernelArg::DevPtr(w_ptrs[0]),
                    KernelArg::DevPtr(o_slices[0]),
                    KernelArg::U32(ends[0]),
                    KernelArg::DevPtr(w_ptrs[1]),
                    KernelArg::DevPtr(o_slices[1]),
                    KernelArg::U32(ends[1]),
                    KernelArg::DevPtr(w_ptrs[2]),
                    KernelArg::DevPtr(o_slices[2]),
                    KernelArg::U32(ends[2]),
                    KernelArg::DevPtr(w_ptrs[3]),
                    KernelArg::DevPtr(o_slices[3]),
                    KernelArg::U32(ends[3]),
                    KernelArg::DevPtr(w_ptrs[4]),
                    KernelArg::DevPtr(o_slices[4]),
                    KernelArg::U32(ends[4]),
                    KernelArg::DevPtr(w_ptrs[5]),
                    KernelArg::DevPtr(o_slices[5]),
                    KernelArg::U32(ends[5]),
                    KernelArg::DevPtr(iq2_grid),
                    KernelArg::DevPtr(y_slice),
                    KernelArg::U32(n_mats_u32),
                    KernelArg::U32(in_u32),
                ];
                let args_iq3 = [
                    KernelArg::DevPtr(w_ptrs[0]),
                    KernelArg::DevPtr(o_slices[0]),
                    KernelArg::U32(ends[0]),
                    KernelArg::DevPtr(w_ptrs[1]),
                    KernelArg::DevPtr(o_slices[1]),
                    KernelArg::U32(ends[1]),
                    KernelArg::DevPtr(w_ptrs[2]),
                    KernelArg::DevPtr(o_slices[2]),
                    KernelArg::U32(ends[2]),
                    KernelArg::DevPtr(w_ptrs[3]),
                    KernelArg::DevPtr(o_slices[3]),
                    KernelArg::U32(ends[3]),
                    KernelArg::DevPtr(w_ptrs[4]),
                    KernelArg::DevPtr(o_slices[4]),
                    KernelArg::U32(ends[4]),
                    KernelArg::DevPtr(w_ptrs[5]),
                    KernelArg::DevPtr(o_slices[5]),
                    KernelArg::U32(ends[5]),
                    KernelArg::DevPtr(iq3_grid),
                    KernelArg::DevPtr(y_slice),
                    KernelArg::U32(n_mats_u32),
                    KernelArg::U32(in_u32),
                ];
                let args: &[KernelArg] = match weight {
                    IeeeDotWeight::Iq2Xs => &args_iq2,
                    IeeeDotWeight::Iq3Xxs => &args_iq3,
                    _ => &args_plain,
                };
                dev.launch(
                    fn_h,
                    [grid_x, 1, 1],
                    [32, WARPS_PER_BLOCK, 1],
                    0,
                    args,
                    StreamHandle::DEFAULT,
                )?;
                continue;
            }

            let fn_h = kernels.multi_gemv[weight_index(weight)];
            let warps_y = if end_last <= 64 {
                1
            } else if end_last <= 256 {
                2
            } else {
                WARPS_PER_BLOCK
            };
            let grid_x = ceil_div_u32(end_last, warps_y);

            let mut col_off = 0usize;
            while col_off < n_cols {
                let strip = (n_cols - col_off).min(MAX_DECODE_COLUMNS);
                let y_slice = y_q8_1.slice(col_off * y_row_bytes, strip * y_row_bytes)?;
                let mut o_slices = [group[0].1; MULTI_GEMV_MAX_MATS];
                for i in 0..g_len {
                    let out_col_bytes = group[i]
                        .0
                        .out_dim
                        .checked_mul(4)
                        .ok_or(CacheError::CapacityOverflow)?;
                    o_slices[i] = group[i]
                        .1
                        .slice(col_off * out_col_bytes, strip * out_col_bytes)?;
                }
                let mut w_ptrs = [group[0].0.ptr; MULTI_GEMV_MAX_MATS];
                for i in 0..g_len {
                    w_ptrs[i] = group[i].0.ptr;
                }
                for i in g_len..MULTI_GEMV_MAX_MATS {
                    w_ptrs[i] = w_ptrs[0];
                    o_slices[i] = o_slices[0];
                }
                let strip_u32 = to_u32(strip)?;
                let args_plain = [
                    KernelArg::DevPtr(w_ptrs[0]),
                    KernelArg::DevPtr(o_slices[0]),
                    KernelArg::U32(ends[0]),
                    KernelArg::DevPtr(w_ptrs[1]),
                    KernelArg::DevPtr(o_slices[1]),
                    KernelArg::U32(ends[1]),
                    KernelArg::DevPtr(w_ptrs[2]),
                    KernelArg::DevPtr(o_slices[2]),
                    KernelArg::U32(ends[2]),
                    KernelArg::DevPtr(w_ptrs[3]),
                    KernelArg::DevPtr(o_slices[3]),
                    KernelArg::U32(ends[3]),
                    KernelArg::DevPtr(w_ptrs[4]),
                    KernelArg::DevPtr(o_slices[4]),
                    KernelArg::U32(ends[4]),
                    KernelArg::DevPtr(w_ptrs[5]),
                    KernelArg::DevPtr(o_slices[5]),
                    KernelArg::U32(ends[5]),
                    KernelArg::DevPtr(y_slice),
                    KernelArg::U32(n_mats_u32),
                    KernelArg::U32(in_u32),
                    KernelArg::U32(strip_u32),
                ];
                let args_iq2 = [
                    KernelArg::DevPtr(w_ptrs[0]),
                    KernelArg::DevPtr(o_slices[0]),
                    KernelArg::U32(ends[0]),
                    KernelArg::DevPtr(w_ptrs[1]),
                    KernelArg::DevPtr(o_slices[1]),
                    KernelArg::U32(ends[1]),
                    KernelArg::DevPtr(w_ptrs[2]),
                    KernelArg::DevPtr(o_slices[2]),
                    KernelArg::U32(ends[2]),
                    KernelArg::DevPtr(w_ptrs[3]),
                    KernelArg::DevPtr(o_slices[3]),
                    KernelArg::U32(ends[3]),
                    KernelArg::DevPtr(w_ptrs[4]),
                    KernelArg::DevPtr(o_slices[4]),
                    KernelArg::U32(ends[4]),
                    KernelArg::DevPtr(w_ptrs[5]),
                    KernelArg::DevPtr(o_slices[5]),
                    KernelArg::U32(ends[5]),
                    KernelArg::DevPtr(iq2_grid),
                    KernelArg::DevPtr(y_slice),
                    KernelArg::U32(n_mats_u32),
                    KernelArg::U32(in_u32),
                    KernelArg::U32(strip_u32),
                ];
                let args_iq3 = [
                    KernelArg::DevPtr(w_ptrs[0]),
                    KernelArg::DevPtr(o_slices[0]),
                    KernelArg::U32(ends[0]),
                    KernelArg::DevPtr(w_ptrs[1]),
                    KernelArg::DevPtr(o_slices[1]),
                    KernelArg::U32(ends[1]),
                    KernelArg::DevPtr(w_ptrs[2]),
                    KernelArg::DevPtr(o_slices[2]),
                    KernelArg::U32(ends[2]),
                    KernelArg::DevPtr(w_ptrs[3]),
                    KernelArg::DevPtr(o_slices[3]),
                    KernelArg::U32(ends[3]),
                    KernelArg::DevPtr(w_ptrs[4]),
                    KernelArg::DevPtr(o_slices[4]),
                    KernelArg::U32(ends[4]),
                    KernelArg::DevPtr(w_ptrs[5]),
                    KernelArg::DevPtr(o_slices[5]),
                    KernelArg::U32(ends[5]),
                    KernelArg::DevPtr(iq3_grid),
                    KernelArg::DevPtr(y_slice),
                    KernelArg::U32(n_mats_u32),
                    KernelArg::U32(in_u32),
                    KernelArg::U32(strip_u32),
                ];
                let args: &[KernelArg] = match weight {
                    IeeeDotWeight::Iq2Xs => &args_iq2,
                    IeeeDotWeight::Iq3Xxs => &args_iq3,
                    _ => &args_plain,
                };
                dev.launch(
                    fn_h,
                    [grid_x, 1, 1],
                    [32, warps_y, 1],
                    0,
                    args,
                    StreamHandle::DEFAULT,
                )?;
                col_off += strip;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_head_matmul(
        dev: &mut B,
        kernels: &Glm5GpuKernels,
        iq2_grid: DevicePtr,
        iq3_grid: DevicePtr,
        weight: IeeeDotWeight,
        weights_ptr: DevicePtr,
        y_q8_1: DevicePtr,
        out: DevicePtr,
        head_stride_bytes: u64,
        in_dim: usize,
        out_dim: usize,
        n_cols: usize,
        n_heads: usize,
        policy: Glm5GpuPrefillPolicy,
    ) -> Result<(), Glm5RunnerError> {
        let w_idx = weight_index(weight);
        let in_u32 = to_u32(in_dim)?;
        let out_u32 = to_u32(out_dim)?;
        let n_heads_u32 = to_u32(n_heads)?;
        if policy.use_int8_tile(n_cols) {
            let fn_h = kernels.head_int8_tile[w_idx];
            let n_cols_u32 = to_u32(n_cols)?;
            let grid = [
                ceil_div_u32(out_u32, 64),
                ceil_div_u32(n_cols_u32, 64),
                n_heads_u32,
            ];
            let args_plain = [
                KernelArg::DevPtr(weights_ptr),
                KernelArg::DevPtr(y_q8_1),
                KernelArg::DevPtr(out),
                KernelArg::U64(head_stride_bytes),
                KernelArg::U32(in_u32),
                KernelArg::U32(out_u32),
                KernelArg::U32(n_cols_u32),
                KernelArg::U32(n_heads_u32),
            ];
            let args_iq2 = [
                KernelArg::DevPtr(weights_ptr),
                KernelArg::DevPtr(iq2_grid),
                KernelArg::DevPtr(y_q8_1),
                KernelArg::DevPtr(out),
                KernelArg::U64(head_stride_bytes),
                KernelArg::U32(in_u32),
                KernelArg::U32(out_u32),
                KernelArg::U32(n_cols_u32),
                KernelArg::U32(n_heads_u32),
            ];
            let args_iq3 = [
                KernelArg::DevPtr(weights_ptr),
                KernelArg::DevPtr(iq3_grid),
                KernelArg::DevPtr(y_q8_1),
                KernelArg::DevPtr(out),
                KernelArg::U64(head_stride_bytes),
                KernelArg::U32(in_u32),
                KernelArg::U32(out_u32),
                KernelArg::U32(n_cols_u32),
                KernelArg::U32(n_heads_u32),
            ];
            let args: &[KernelArg] = match weight {
                IeeeDotWeight::Iq2Xs => &args_iq2,
                IeeeDotWeight::Iq3Xxs => &args_iq3,
                _ => &args_plain,
            };
            dev.launch(fn_h, grid, [32, 8, 1], 0, args, StreamHandle::DEFAULT)?;
            return Ok(());
        }

        let y_col_bytes = n_heads
            .checked_mul(q8_1_row_bytes(in_dim)?)
            .ok_or(CacheError::CapacityOverflow)?;
        let out_col_bytes = n_heads
            .checked_mul(out_dim)
            .and_then(|v| v.checked_mul(4))
            .ok_or(CacheError::CapacityOverflow)?;
        if n_cols == 1 {
            let fn_h = kernels.head_gemv_k1[w_idx];
            let y_slice = y_q8_1.slice(0, y_col_bytes)?;
            let o_slice = out.slice(0, out_col_bytes)?;
            let grid = [ceil_div_u32(out_u32, 16), n_heads_u32, 1];
            let args_plain = [
                KernelArg::DevPtr(weights_ptr),
                KernelArg::DevPtr(y_slice),
                KernelArg::DevPtr(o_slice),
                KernelArg::U64(head_stride_bytes),
                KernelArg::U32(in_u32),
                KernelArg::U32(out_u32),
                KernelArg::U32(n_heads_u32),
            ];
            let args_iq2 = [
                KernelArg::DevPtr(weights_ptr),
                KernelArg::DevPtr(iq2_grid),
                KernelArg::DevPtr(y_slice),
                KernelArg::DevPtr(o_slice),
                KernelArg::U64(head_stride_bytes),
                KernelArg::U32(in_u32),
                KernelArg::U32(out_u32),
                KernelArg::U32(n_heads_u32),
            ];
            let args_iq3 = [
                KernelArg::DevPtr(weights_ptr),
                KernelArg::DevPtr(iq3_grid),
                KernelArg::DevPtr(y_slice),
                KernelArg::DevPtr(o_slice),
                KernelArg::U64(head_stride_bytes),
                KernelArg::U32(in_u32),
                KernelArg::U32(out_u32),
                KernelArg::U32(n_heads_u32),
            ];
            let args: &[KernelArg] = match weight {
                IeeeDotWeight::Iq2Xs => &args_iq2,
                IeeeDotWeight::Iq3Xxs => &args_iq3,
                _ => &args_plain,
            };
            dev.launch(
                fn_h,
                grid,
                [32, WARPS_PER_BLOCK, 1],
                0,
                args,
                StreamHandle::DEFAULT,
            )?;
            return Ok(());
        }

        let fn_h = kernels.head_gemv[w_idx];
        let grid = [ceil_div_u32(out_u32, WARPS_PER_BLOCK), n_heads_u32, 1];
        let mut col_off = 0usize;
        while col_off < n_cols {
            let strip = (n_cols - col_off).min(MAX_DECODE_COLUMNS);
            let y_slice = y_q8_1.slice(col_off * y_col_bytes, strip * y_col_bytes)?;
            let o_slice = out.slice(col_off * out_col_bytes, strip * out_col_bytes)?;
            let strip_u32 = to_u32(strip)?;
            let args_plain = [
                KernelArg::DevPtr(weights_ptr),
                KernelArg::DevPtr(y_slice),
                KernelArg::DevPtr(o_slice),
                KernelArg::U64(head_stride_bytes),
                KernelArg::U32(in_u32),
                KernelArg::U32(out_u32),
                KernelArg::U32(strip_u32),
                KernelArg::U32(n_heads_u32),
            ];
            let args_iq2 = [
                KernelArg::DevPtr(weights_ptr),
                KernelArg::DevPtr(iq2_grid),
                KernelArg::DevPtr(y_slice),
                KernelArg::DevPtr(o_slice),
                KernelArg::U64(head_stride_bytes),
                KernelArg::U32(in_u32),
                KernelArg::U32(out_u32),
                KernelArg::U32(strip_u32),
                KernelArg::U32(n_heads_u32),
            ];
            let args_iq3 = [
                KernelArg::DevPtr(weights_ptr),
                KernelArg::DevPtr(iq3_grid),
                KernelArg::DevPtr(y_slice),
                KernelArg::DevPtr(o_slice),
                KernelArg::U64(head_stride_bytes),
                KernelArg::U32(in_u32),
                KernelArg::U32(out_u32),
                KernelArg::U32(strip_u32),
                KernelArg::U32(n_heads_u32),
            ];
            let args: &[KernelArg] = match weight {
                IeeeDotWeight::Iq2Xs => &args_iq2,
                IeeeDotWeight::Iq3Xxs => &args_iq3,
                _ => &args_plain,
            };
            dev.launch(
                fn_h,
                grid,
                [32, WARPS_PER_BLOCK, 1],
                0,
                args,
                StreamHandle::DEFAULT,
            )?;
            col_off += strip;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_moe_gemv_gate_up(
        dev: &mut B,
        kernels: &Glm5GpuKernels,
        iq2_grid: DevicePtr,
        iq3_grid: DevicePtr,
        weight: IeeeDotWeight,
        gate_ptr: DevicePtr,
        up_ptr: DevicePtr,
        slot_indices: DevicePtr,
        y_q8_1: DevicePtr,
        gate_out: DevicePtr,
        up_out: DevicePtr,
        gate_stride_bytes: u64,
        up_stride_bytes: u64,
        in_dim: usize,
        out_dim: usize,
        n_cols: usize,
        top_k: usize,
    ) -> Result<(), Glm5RunnerError> {
        let fn_h = kernels.moe_gemv_gate_up[weight_index(weight)];
        let in_u32 = to_u32(in_dim)?;
        let out_u32 = to_u32(out_dim)?;
        let n_cols_u32 = to_u32(n_cols)?;
        let top_k_u32 = to_u32(top_k)?;
        let pairs = n_cols
            .checked_mul(top_k)
            .ok_or(CacheError::CapacityOverflow)?;
        let grid = [ceil_div_u32(out_u32, WARPS_PER_BLOCK), to_u32(pairs)?, 2];
        let args_plain = [
            KernelArg::DevPtr(gate_ptr),
            KernelArg::DevPtr(up_ptr),
            KernelArg::DevPtr(slot_indices),
            KernelArg::DevPtr(y_q8_1),
            KernelArg::DevPtr(gate_out),
            KernelArg::DevPtr(up_out),
            KernelArg::U64(gate_stride_bytes),
            KernelArg::U64(up_stride_bytes),
            KernelArg::U32(in_u32),
            KernelArg::U32(out_u32),
            KernelArg::U32(n_cols_u32),
            KernelArg::U32(top_k_u32),
        ];
        let args_iq2 = [
            KernelArg::DevPtr(gate_ptr),
            KernelArg::DevPtr(up_ptr),
            KernelArg::DevPtr(iq2_grid),
            KernelArg::DevPtr(slot_indices),
            KernelArg::DevPtr(y_q8_1),
            KernelArg::DevPtr(gate_out),
            KernelArg::DevPtr(up_out),
            KernelArg::U64(gate_stride_bytes),
            KernelArg::U64(up_stride_bytes),
            KernelArg::U32(in_u32),
            KernelArg::U32(out_u32),
            KernelArg::U32(n_cols_u32),
            KernelArg::U32(top_k_u32),
        ];
        let args_iq3 = [
            KernelArg::DevPtr(gate_ptr),
            KernelArg::DevPtr(up_ptr),
            KernelArg::DevPtr(iq3_grid),
            KernelArg::DevPtr(slot_indices),
            KernelArg::DevPtr(y_q8_1),
            KernelArg::DevPtr(gate_out),
            KernelArg::DevPtr(up_out),
            KernelArg::U64(gate_stride_bytes),
            KernelArg::U64(up_stride_bytes),
            KernelArg::U32(in_u32),
            KernelArg::U32(out_u32),
            KernelArg::U32(n_cols_u32),
            KernelArg::U32(top_k_u32),
        ];
        let args: &[KernelArg] = match weight {
            IeeeDotWeight::Iq2Xs => &args_iq2,
            IeeeDotWeight::Iq3Xxs => &args_iq3,
            _ => &args_plain,
        };
        dev.launch(
            fn_h,
            grid,
            [32, WARPS_PER_BLOCK, 1],
            0,
            args,
            StreamHandle::DEFAULT,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_moe_gate_up_swiglu_q8_1(
        dev: &mut B,
        kernels: &Glm5GpuKernels,
        iq2_grid: DevicePtr,
        iq3_grid: DevicePtr,
        weight: IeeeDotWeight,
        gate_ptr: DevicePtr,
        up_ptr: DevicePtr,
        slot_indices: DevicePtr,
        y_q8_1: DevicePtr,
        y_out_q8_1: DevicePtr,
        gate_stride_bytes: u64,
        up_stride_bytes: u64,
        in_dim: usize,
        out_dim: usize,
        n_cols: usize,
        top_k: usize,
        limit: f32,
    ) -> Result<(), Glm5RunnerError> {
        let fn_h = kernels.moe_gate_up_swiglu_q8_1[weight_index(weight)];
        let in_u32 = to_u32(in_dim)?;
        let out_u32 = to_u32(out_dim)?;
        let n_cols_u32 = to_u32(n_cols)?;
        let top_k_u32 = to_u32(top_k)?;
        let pairs = n_cols
            .checked_mul(top_k)
            .ok_or(CacheError::CapacityOverflow)?;
        let grid = [to_u32(out_dim / 32)?, to_u32(pairs)?, 1];
        let args_plain = [
            KernelArg::DevPtr(gate_ptr),
            KernelArg::DevPtr(up_ptr),
            KernelArg::DevPtr(slot_indices),
            KernelArg::DevPtr(y_q8_1),
            KernelArg::DevPtr(y_out_q8_1),
            KernelArg::U64(gate_stride_bytes),
            KernelArg::U64(up_stride_bytes),
            KernelArg::U32(in_u32),
            KernelArg::U32(out_u32),
            KernelArg::U32(n_cols_u32),
            KernelArg::U32(top_k_u32),
            KernelArg::F32(limit),
        ];
        let args_iq2 = [
            KernelArg::DevPtr(gate_ptr),
            KernelArg::DevPtr(up_ptr),
            KernelArg::DevPtr(iq2_grid),
            KernelArg::DevPtr(slot_indices),
            KernelArg::DevPtr(y_q8_1),
            KernelArg::DevPtr(y_out_q8_1),
            KernelArg::U64(gate_stride_bytes),
            KernelArg::U64(up_stride_bytes),
            KernelArg::U32(in_u32),
            KernelArg::U32(out_u32),
            KernelArg::U32(n_cols_u32),
            KernelArg::U32(top_k_u32),
            KernelArg::F32(limit),
        ];
        let args_iq3 = [
            KernelArg::DevPtr(gate_ptr),
            KernelArg::DevPtr(up_ptr),
            KernelArg::DevPtr(iq3_grid),
            KernelArg::DevPtr(slot_indices),
            KernelArg::DevPtr(y_q8_1),
            KernelArg::DevPtr(y_out_q8_1),
            KernelArg::U64(gate_stride_bytes),
            KernelArg::U64(up_stride_bytes),
            KernelArg::U32(in_u32),
            KernelArg::U32(out_u32),
            KernelArg::U32(n_cols_u32),
            KernelArg::U32(top_k_u32),
            KernelArg::F32(limit),
        ];
        let args: &[KernelArg] = match weight {
            IeeeDotWeight::Iq2Xs => &args_iq2,
            IeeeDotWeight::Iq3Xxs => &args_iq3,
            _ => &args_plain,
        };
        dev.launch(fn_h, grid, [32, 16, 1], 0, args, StreamHandle::DEFAULT)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_moe_down_accum(
        dev: &mut B,
        kernels: &Glm5GpuKernels,
        iq2_grid: DevicePtr,
        iq3_grid: DevicePtr,
        weight: IeeeDotWeight,
        down_ptr: DevicePtr,
        slot_indices: DevicePtr,
        router_weights: DevicePtr,
        y_pair_q8_1: DevicePtr,
        shared_out: Option<DevicePtr>,
        output: DevicePtr,
        down_stride_bytes: u64,
        in_dim: usize,
        out_dim: usize,
        n_cols: usize,
        top_k: usize,
    ) -> Result<(), Glm5RunnerError> {
        let fn_h = kernels.moe_down_accum[weight_index(weight)];
        let in_u32 = to_u32(in_dim)?;
        let out_u32 = to_u32(out_dim)?;
        let n_cols_u32 = to_u32(n_cols)?;
        let top_k_u32 = to_u32(top_k)?;
        let shared_ptr = shared_out.unwrap_or(output);
        let has_shared_u32 = u32::from(shared_out.is_some());
        let grid = [ceil_div_u32(out_u32, 8), n_cols_u32, 1];
        let args_plain = [
            KernelArg::DevPtr(down_ptr),
            KernelArg::DevPtr(slot_indices),
            KernelArg::DevPtr(router_weights),
            KernelArg::DevPtr(y_pair_q8_1),
            KernelArg::DevPtr(shared_ptr),
            KernelArg::DevPtr(output),
            KernelArg::U64(down_stride_bytes),
            KernelArg::U32(in_u32),
            KernelArg::U32(out_u32),
            KernelArg::U32(n_cols_u32),
            KernelArg::U32(top_k_u32),
            KernelArg::U32(has_shared_u32),
        ];
        let args_iq2 = [
            KernelArg::DevPtr(down_ptr),
            KernelArg::DevPtr(iq2_grid),
            KernelArg::DevPtr(slot_indices),
            KernelArg::DevPtr(router_weights),
            KernelArg::DevPtr(y_pair_q8_1),
            KernelArg::DevPtr(shared_ptr),
            KernelArg::DevPtr(output),
            KernelArg::U64(down_stride_bytes),
            KernelArg::U32(in_u32),
            KernelArg::U32(out_u32),
            KernelArg::U32(n_cols_u32),
            KernelArg::U32(top_k_u32),
            KernelArg::U32(has_shared_u32),
        ];
        let args_iq3 = [
            KernelArg::DevPtr(down_ptr),
            KernelArg::DevPtr(iq3_grid),
            KernelArg::DevPtr(slot_indices),
            KernelArg::DevPtr(router_weights),
            KernelArg::DevPtr(y_pair_q8_1),
            KernelArg::DevPtr(shared_ptr),
            KernelArg::DevPtr(output),
            KernelArg::U64(down_stride_bytes),
            KernelArg::U32(in_u32),
            KernelArg::U32(out_u32),
            KernelArg::U32(n_cols_u32),
            KernelArg::U32(top_k_u32),
            KernelArg::U32(has_shared_u32),
        ];
        let args: &[KernelArg] = match weight {
            IeeeDotWeight::Iq2Xs => &args_iq2,
            IeeeDotWeight::Iq3Xxs => &args_iq3,
            _ => &args_plain,
        };
        dev.launch(
            fn_h,
            grid,
            [32, WARPS_PER_BLOCK, 1],
            0,
            args,
            StreamHandle::DEFAULT,
        )?;
        Ok(())
    }

    fn slice_moe_tile_buckets(
        tile_meta: DevicePtr,
        n_pairs: usize,
        max_tiles: usize,
    ) -> Result<MoeTileBuckets, Glm5RunnerError> {
        let pairs_bytes = n_pairs.checked_mul(4).ok_or(CacheError::CapacityOverflow)?;
        let tiles_bytes = max_tiles
            .checked_mul(4)
            .ok_or(CacheError::CapacityOverflow)?;
        let bucket_pairs = tile_meta.slice(0, pairs_bytes)?;
        let tile_expert = tile_meta.slice(pairs_bytes, tiles_bytes)?;
        let tile_start = tile_meta.slice(pairs_bytes + tiles_bytes, tiles_bytes)?;
        let tile_count = tile_meta.slice(pairs_bytes + 2 * tiles_bytes, tiles_bytes)?;
        let total_tiles = tile_meta.slice(pairs_bytes + 3 * tiles_bytes, 4)?;
        Ok(MoeTileBuckets {
            bucket_pairs,
            tile_expert,
            tile_start,
            tile_count,
            total_tiles,
            max_tiles,
        })
    }

    fn launch_moe_build_tile_buckets(
        dev: &mut B,
        kernels: &Glm5GpuKernels,
        slot_indices: DevicePtr,
        tile_meta: DevicePtr,
        n_pairs: usize,
        n_experts: usize,
    ) -> Result<MoeTileBuckets, Glm5RunnerError> {
        let max_tiles =
            n_pairs.min(n_experts.saturating_add(ceil_div_usize(n_pairs, MOE_TILE_BUCKET_COLS)));
        let buckets = Self::slice_moe_tile_buckets(tile_meta, n_pairs, max_tiles)?;
        dev.launch(
            kernels.moe_build_tile_buckets,
            [1, 1, 1],
            [256, 1, 1],
            0,
            &[
                KernelArg::DevPtr(slot_indices),
                KernelArg::DevPtr(buckets.bucket_pairs),
                KernelArg::DevPtr(buckets.tile_expert),
                KernelArg::DevPtr(buckets.tile_start),
                KernelArg::DevPtr(buckets.tile_count),
                KernelArg::DevPtr(buckets.total_tiles),
                KernelArg::U32(to_u32(n_pairs)?),
                KernelArg::U32(to_u32(n_experts)?),
                KernelArg::U32(to_u32(max_tiles)?),
            ],
            StreamHandle::DEFAULT,
        )?;
        Ok(buckets)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_moe_int8_tile(
        dev: &mut B,
        kernels: &Glm5GpuKernels,
        iq2_grid: DevicePtr,
        iq3_grid: DevicePtr,
        weight: IeeeDotWeight,
        weights_ptr: DevicePtr,
        y_q8_1: DevicePtr,
        buckets: MoeTileBuckets,
        out: DevicePtr,
        slot_stride_bytes: u64,
        in_dim: usize,
        out_dim: usize,
        top_k: usize,
        act_per_slot: bool,
    ) -> Result<(), Glm5RunnerError> {
        let fn_h = kernels.moe_int8_tile[weight_index(weight)];
        let in_u32 = to_u32(in_dim)?;
        let out_u32 = to_u32(out_dim)?;
        let top_k_u32 = to_u32(top_k)?;
        let act_u32 = u32::from(act_per_slot);
        let grid = [ceil_div_u32(out_u32, 64), to_u32(buckets.max_tiles)?, 1];
        let args_plain = [
            KernelArg::DevPtr(weights_ptr),
            KernelArg::DevPtr(y_q8_1),
            KernelArg::DevPtr(buckets.bucket_pairs),
            KernelArg::DevPtr(buckets.tile_expert),
            KernelArg::DevPtr(buckets.tile_start),
            KernelArg::DevPtr(buckets.tile_count),
            KernelArg::DevPtr(buckets.total_tiles),
            KernelArg::DevPtr(out),
            KernelArg::U64(slot_stride_bytes),
            KernelArg::U32(in_u32),
            KernelArg::U32(out_u32),
            KernelArg::U32(top_k_u32),
            KernelArg::U32(act_u32),
        ];
        let args_iq2 = [
            KernelArg::DevPtr(weights_ptr),
            KernelArg::DevPtr(iq2_grid),
            KernelArg::DevPtr(y_q8_1),
            KernelArg::DevPtr(buckets.bucket_pairs),
            KernelArg::DevPtr(buckets.tile_expert),
            KernelArg::DevPtr(buckets.tile_start),
            KernelArg::DevPtr(buckets.tile_count),
            KernelArg::DevPtr(buckets.total_tiles),
            KernelArg::DevPtr(out),
            KernelArg::U64(slot_stride_bytes),
            KernelArg::U32(in_u32),
            KernelArg::U32(out_u32),
            KernelArg::U32(top_k_u32),
            KernelArg::U32(act_u32),
        ];
        let args_iq3 = [
            KernelArg::DevPtr(weights_ptr),
            KernelArg::DevPtr(iq3_grid),
            KernelArg::DevPtr(y_q8_1),
            KernelArg::DevPtr(buckets.bucket_pairs),
            KernelArg::DevPtr(buckets.tile_expert),
            KernelArg::DevPtr(buckets.tile_start),
            KernelArg::DevPtr(buckets.tile_count),
            KernelArg::DevPtr(buckets.total_tiles),
            KernelArg::DevPtr(out),
            KernelArg::U64(slot_stride_bytes),
            KernelArg::U32(in_u32),
            KernelArg::U32(out_u32),
            KernelArg::U32(top_k_u32),
            KernelArg::U32(act_u32),
        ];
        let args: &[KernelArg] = match weight {
            IeeeDotWeight::Iq2Xs => &args_iq2,
            IeeeDotWeight::Iq3Xxs => &args_iq3,
            _ => &args_plain,
        };
        dev.launch(fn_h, grid, [32, 8, 1], 0, args, StreamHandle::DEFAULT)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_swiglu_clamp_q8_1(
        dev: &mut B,
        kernels: &Glm5GpuKernels,
        gate: DevicePtr,
        up: DevicePtr,
        y_q8_1: DevicePtr,
        inter: usize,
        cols: usize,
        limit: f32,
    ) -> Result<(), Glm5RunnerError> {
        let total_blocks = (inter / 32)
            .checked_mul(cols)
            .ok_or(CacheError::CapacityOverflow)?;
        let grid_x = ceil_div_u32(to_u32(total_blocks)?, 4);
        dev.launch(
            kernels.swiglu_clamp_q8_1,
            [grid_x, 1, 1],
            [32, 4, 1],
            0,
            &[
                KernelArg::DevPtr(gate),
                KernelArg::DevPtr(up),
                KernelArg::DevPtr(y_q8_1),
                KernelArg::U32(to_u32(inter)?),
                KernelArg::U32(to_u32(cols)?),
                KernelArg::F32(limit),
            ],
            StreamHandle::DEFAULT,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_hc_pre_norm_q8_1(
        dev: &mut B,
        kernels: &Glm5GpuKernels,
        streams_cur: DevicePtr,
        hc_mixes: DevicePtr,
        hc_scale: DevicePtr,
        hc_base: DevicePtr,
        norm_weight: DevicePtr,
        hc_pre: DevicePtr,
        hc_post: DevicePtr,
        hc_comb: DevicePtr,
        collapsed: DevicePtr,
        normed_cols: DevicePtr,
        y_q8_1: DevicePtr,
        hidden: usize,
        cols: usize,
        hc_eps: f32,
        sinkhorn_iters: u32,
        rms_eps: f32,
    ) -> Result<(), Glm5RunnerError> {
        if hidden <= HC_PRE_NORM_MAX_HIDDEN {
            dev.launch(
                kernels.hc_pre_norm_q8_1,
                [to_u32(cols)?, 1, 1],
                [32, 8, 1],
                to_u32(hidden.checked_mul(4).ok_or(CacheError::CapacityOverflow)?)?,
                &[
                    KernelArg::DevPtr(streams_cur),
                    KernelArg::DevPtr(hc_mixes),
                    KernelArg::DevPtr(hc_scale),
                    KernelArg::DevPtr(hc_base),
                    KernelArg::DevPtr(norm_weight),
                    KernelArg::DevPtr(hc_post),
                    KernelArg::DevPtr(hc_comb),
                    KernelArg::DevPtr(normed_cols),
                    KernelArg::DevPtr(y_q8_1),
                    KernelArg::U32(to_u32(hidden)?),
                    KernelArg::U32(to_u32(cols)?),
                    KernelArg::F32(hc_eps),
                    KernelArg::U32(sinkhorn_iters),
                    KernelArg::F32(rms_eps),
                ],
                StreamHandle::DEFAULT,
            )?;
            return Ok(());
        }
        dev.launch(
            kernels.hc_coefficients,
            [ceil_div_u32(to_u32(cols)?, HC_COEFF_BLOCK_THREADS), 1, 1],
            [HC_COEFF_BLOCK_THREADS, 1, 1],
            0,
            &[
                KernelArg::DevPtr(hc_mixes),
                KernelArg::DevPtr(hc_scale),
                KernelArg::DevPtr(hc_base),
                KernelArg::DevPtr(hc_pre),
                KernelArg::DevPtr(hc_post),
                KernelArg::DevPtr(hc_comb),
                KernelArg::U32(to_u32(cols)?),
                KernelArg::F32(hc_eps),
                KernelArg::U32(sinkhorn_iters),
            ],
            StreamHandle::DEFAULT,
        )?;
        dev.launch(
            kernels.hc_collapse,
            [
                ceil_div_u32(to_u32(cols * hidden)?, ELEM_BLOCK_THREADS),
                1,
                1,
            ],
            [ELEM_BLOCK_THREADS, 1, 1],
            0,
            &[
                KernelArg::DevPtr(streams_cur),
                KernelArg::DevPtr(hc_pre),
                KernelArg::DevPtr(collapsed),
                KernelArg::U32(to_u32(hidden)?),
                KernelArg::U32(to_u32(cols)?),
            ],
            StreamHandle::DEFAULT,
        )?;
        dev.launch(
            kernels.rms_norm_weighted,
            [ceil_div_u32(to_u32(cols)?, WARPS_PER_BLOCK), 1, 1],
            [32, WARPS_PER_BLOCK, 1],
            0,
            &[
                KernelArg::DevPtr(collapsed),
                KernelArg::DevPtr(norm_weight),
                KernelArg::DevPtr(normed_cols),
                KernelArg::U32(to_u32(hidden)?),
                KernelArg::U32(to_u32(cols)?),
                KernelArg::F32(rms_eps),
            ],
            StreamHandle::DEFAULT,
        )?;
        Self::quantize_q8_1(dev, kernels, normed_cols, y_q8_1, hidden, cols)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_f32_gemv_scaled(
        dev: &mut B,
        kernels: &Glm5GpuKernels,
        weights: DevicePtr,
        x: DevicePtr,
        out: DevicePtr,
        in_dim: usize,
        out_dim: usize,
        cols: usize,
        scale: f32,
    ) -> Result<(), Glm5RunnerError> {
        let out_u32 = to_u32(out_dim)?;
        let cols_u32 = to_u32(cols)?;
        let args = [
            KernelArg::DevPtr(weights),
            KernelArg::DevPtr(x),
            KernelArg::DevPtr(out),
            KernelArg::U32(to_u32(in_dim)?),
            KernelArg::U32(out_u32),
            KernelArg::U32(cols_u32),
            KernelArg::F32(scale),
        ];
        if cols <= 2 {
            let warps_y = if out_u32 <= 64 {
                1
            } else if out_u32 <= 160 {
                2
            } else {
                WARPS_PER_BLOCK
            };
            let grid = [ceil_div_u32(out_u32, warps_y), cols_u32, 1];
            dev.launch(
                kernels.gemv_f32_scaled,
                grid,
                [32, warps_y, 1],
                0,
                &args,
                StreamHandle::DEFAULT,
            )?;
            return Ok(());
        }
        let grid = [ceil_div_u32(out_u32, 16), ceil_div_u32(cols_u32, 8), 1];
        dev.launch(
            kernels.gemm_f32_scaled_tiled,
            grid,
            [32, WARPS_PER_BLOCK, 1],
            0,
            &args,
            StreamHandle::DEFAULT,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_gpu_stage(
        dev: &B,
        host_bytes: &mut Vec<u8>,
        host_f32: &mut Vec<f32>,
        stages: &mut Vec<(StageId, u64)>,
        cursor: &mut usize,
        id: StageId,
        ptr: DevicePtr,
        elems: usize,
    ) -> Result<(), Glm5RunnerError> {
        let byte_len = elems.checked_mul(4).ok_or(CacheError::CapacityOverflow)?;
        host_bytes.resize(byte_len, 0);
        dev.copy_device_to_host(ptr.slice(0, byte_len)?, host_bytes)?;
        host_f32.resize(elems, 0.0);
        le_bytes_to_f32_slice(host_bytes, host_f32)?;
        if let Some((_, digest)) = stages.get_mut(*cursor) {
            *digest = fork_fnv1a64_update_f32(*digest, host_f32);
        } else {
            stages.push((id, fork_fnv1a64_f32(host_f32)));
        }
        *cursor += 1;
        Ok(())
    }

    /// Executes one chunk (`1..=self.scratch.max_cols`) through all trunk layers, optionally
    /// projecting `lm_head` on-device before a single packed D2H readback.
    #[allow(clippy::too_many_arguments)]
    fn run_trunk_chunk(
        &mut self,
        slot_ids: &[u32],
        positions: &[u32],
        embeddings: &[f32],
        single_slot_prefill: bool,
        trunk_out: &mut [f32],
        hc_means_out: &mut [f32],
        indexer_ties_out: &mut [u64],
        lm_head: InPassLmHead<'_>,
        mut stage_out: Option<&mut Vec<(StageId, u64)>>,
    ) -> Result<(), Glm5RunnerError> {
        let k = slot_ids.len();
        let hidden = self.config.hidden();
        let hc_dim = hidden * HC_STREAMS;
        let spec = self.config.spec();
        let rms_eps = spec.rms_eps();
        let hc_eps = spec.hc_eps();
        let sinkhorn_iters = spec.sinkhorn_iterations();
        let kda_cfg = self.config.kda();
        let GateForm::LowerBoundSigmoid { bound: kda_bound } = kda_cfg.gate_form();
        let mla_spec = self.config.mla();
        let idx_spec = self.config.indexer();
        let policy = self.policy;

        // Pack embeddings, slot_ids, and positions into one contiguous H2D transfer.
        let embed_bytes = k * hidden * 4;
        let meta_bytes = k * 4;
        let step_in_bytes = embed_bytes + 2 * meta_bytes;
        self.scratch.host_stage.clear();
        self.scratch.host_stage.reserve(step_in_bytes);
        for &v in embeddings {
            self.scratch.host_stage.extend_from_slice(&v.to_le_bytes());
        }
        for &s in slot_ids {
            self.scratch.host_stage.extend_from_slice(&s.to_le_bytes());
        }
        for &p in positions {
            self.scratch.host_stage.extend_from_slice(&p.to_le_bytes());
        }
        self.dev.copy_host_to_device(
            self.scratch.d_step_in.slice(0, step_in_bytes)?,
            &self.scratch.host_stage,
        )?;
        let d_embed_in = self.scratch.d_step_in.slice(0, embed_bytes)?;
        let d_slot_ids = self.scratch.d_step_in.slice(embed_bytes, meta_bytes)?;
        let d_positions = self
            .scratch
            .d_step_in
            .slice(embed_bytes + meta_bytes, meta_bytes)?;

        // Slice contiguous D2H step output staging and zero DSA status accumulator asynchronously.
        let status_words = 2 * k;
        let status_raw_bytes = status_words * 4;
        let status_bytes = status_raw_bytes.next_multiple_of(16);
        let out_bytes = k * hidden * 4;
        let vocab = self.config.vocab_size();
        let logits_bytes = match &lm_head {
            InPassLmHead::None => 0,
            InPassLmHead::LastColumn { .. } => vocab * 4,
            InPassLmHead::AllColumns { .. } => k * vocab * 4,
        };
        let d_dsa_status = self.scratch.d_step_out.slice(0, status_raw_bytes)?;
        let d_trunk_out = self.scratch.d_step_out.slice(status_bytes, out_bytes)?;
        let d_hc_mean = self
            .scratch
            .d_step_out
            .slice(status_bytes + out_bytes, out_bytes)?;
        self.dev.zero_device(d_dsa_status, StreamHandle::DEFAULT)?;

        let mut streams_cur = self.scratch.streams_a;
        let mut streams_nxt = self.scratch.streams_b;
        let mut stage_cursor = 0usize;

        // 1. hc_embed
        self.dev.launch(
            self.kernels.hc_embed,
            [ceil_div_u32(to_u32(k * hidden)?, ELEM_BLOCK_THREADS), 1, 1],
            [ELEM_BLOCK_THREADS, 1, 1],
            0,
            &[
                KernelArg::DevPtr(d_embed_in),
                KernelArg::DevPtr(streams_cur),
                KernelArg::U32(to_u32(hidden)?),
                KernelArg::U32(to_u32(k)?),
            ],
            StreamHandle::DEFAULT,
        )?;
        if let Some(stages) = stage_out.as_deref_mut() {
            Self::record_gpu_stage(
                &self.dev,
                &mut self.scratch.host_stage,
                &mut self.scratch.host_stage_f32,
                stages,
                &mut stage_cursor,
                StageId::Embed,
                streams_cur,
                k * hc_dim,
            )?;
        }

        let max_pos = positions.iter().copied().max().unwrap_or(0);
        let max_visible_pools = (max_pos >> 2) + u32::from((max_pos & 3) == 3);
        let single_slot_seq = single_slot_prefill && k > 1;

        let mut kda_idx = 0usize;
        let mut dsa_idx = 0usize;
        let num_layers = spec.layers();
        let mut y_q8_1_ready = false;

        for il in 0..num_layers {
            let lw = self.weights.layers[il];
            let layer_u16 = u16::try_from(il).map_err(|_| CacheError::CapacityOverflow)?;

            // 2a. hc_attn pre-collapse + attn_norm + Q8_1
            if !y_q8_1_ready {
                Self::launch_rms_norm_q8_1(
                    &mut self.dev,
                    &self.kernels,
                    streams_cur,
                    streams_cur,
                    self.scratch.hc_normed,
                    self.scratch.y_q8_1,
                    hc_dim,
                    k,
                    rms_eps,
                    false,
                    false,
                )?;
            }
            Self::launch_dense_matmul(
                &mut self.dev,
                &self.kernels,
                self.scratch.iq2_grid,
                self.scratch.iq3_grid,
                lw.hc_attn_fn,
                self.scratch.y_q8_1,
                self.scratch.hc_mixes,
                k,
                policy,
            )?;
            Self::launch_hc_pre_norm_q8_1(
                &mut self.dev,
                &self.kernels,
                streams_cur,
                self.scratch.hc_mixes,
                lw.hc_attn_scale.ptr,
                lw.hc_attn_base.ptr,
                lw.attn_norm.ptr,
                self.scratch.hc_pre,
                self.scratch.hc_post,
                self.scratch.hc_comb,
                self.scratch.collapsed,
                self.scratch.normed_cols,
                self.scratch.y_q8_1,
                hidden,
                k,
                hc_eps,
                sinkhorn_iters,
                rms_eps,
            )?;

            // 2b. Mixer (KDA or DSA) — `y_q8_1` already holds quantized `normed_cols`.
            match lw.mixer {
                Glm5GpuMixerWeights::Kda(kda_w) => {
                    let inner = kda_cfg.inner();
                    let heads = kda_cfg.heads();
                    let head_dim = kda_cfg.head_dim();
                    Self::launch_multi_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        &[
                            (kda_w.q, self.scratch.q_proj),
                            (kda_w.k, self.scratch.k_proj),
                            (kda_w.v, self.scratch.v_proj),
                            (kda_w.f_a, self.scratch.f_low),
                            (kda_w.beta, self.scratch.beta_proj),
                            (kda_w.g_a, self.scratch.g_low),
                        ],
                        self.scratch.y_q8_1,
                        k,
                        policy,
                    )?;

                    Self::quantize_two_q8_1(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.f_low,
                        self.scratch.y_q8_1,
                        head_dim,
                        self.scratch.g_low,
                        self.scratch.y_q8_1_alt,
                        head_dim,
                        k,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        kda_w.f_b,
                        self.scratch.y_q8_1,
                        self.scratch.f_proj,
                        k,
                        policy,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        kda_w.g_b,
                        self.scratch.y_q8_1_alt,
                        self.scratch.g_proj,
                        k,
                        policy,
                    )?;

                    let ka = self.arena.kda_layers[kda_idx];
                    let kda_fused_q8_1 = head_dim.is_multiple_of(32);
                    if single_slot_seq {
                        let prep_grid_x = ceil_div_u32(to_u32(k * heads)?, KDA_PREFILL_STAGE_WARPS);
                        self.dev.launch(
                            self.kernels.kda_prefill_prep,
                            [prep_grid_x, 1, 1],
                            [32, KDA_PREFILL_STAGE_WARPS, 1],
                            0,
                            &[
                                KernelArg::DevPtr(ka.conv_arena),
                                KernelArg::U32(slot_ids[0]),
                                KernelArg::DevPtr(self.scratch.q_proj),
                                KernelArg::DevPtr(self.scratch.k_proj),
                                KernelArg::DevPtr(self.scratch.v_proj),
                                KernelArg::DevPtr(self.scratch.f_proj),
                                KernelArg::DevPtr(self.scratch.beta_proj),
                                KernelArg::DevPtr(kda_w.q_conv.ptr),
                                KernelArg::DevPtr(kda_w.k_conv.ptr),
                                KernelArg::DevPtr(kda_w.v_conv.ptr),
                                KernelArg::DevPtr(kda_w.dt_bias.ptr),
                                KernelArg::DevPtr(kda_w.ssm_a.ptr),
                                KernelArg::DevPtr(self.scratch.kda_q_prep),
                                KernelArg::DevPtr(self.scratch.kda_k_prep),
                                KernelArg::DevPtr(self.scratch.kda_v_prep),
                                KernelArg::DevPtr(self.scratch.kda_decay_prep),
                                KernelArg::DevPtr(self.scratch.kda_beta_prep),
                                KernelArg::U32(to_u32(heads)?),
                                KernelArg::U32(to_u32(head_dim)?),
                                KernelArg::U32(to_u32(k)?),
                                KernelArg::F32(kda_bound),
                            ],
                            StreamHandle::DEFAULT,
                        )?;
                        self.dev.launch(
                            self.kernels.kda_prefill_recurrence,
                            [to_u32(heads)?, ceil_div_u32(to_u32(head_dim)?, 16), 1],
                            [32, KDA_PREFILL_STAGE_WARPS, 1],
                            0,
                            &[
                                KernelArg::DevPtr(ka.conv_arena),
                                KernelArg::DevPtr(ka.state_arena),
                                KernelArg::U32(slot_ids[0]),
                                KernelArg::DevPtr(self.scratch.q_proj),
                                KernelArg::DevPtr(self.scratch.k_proj),
                                KernelArg::DevPtr(self.scratch.v_proj),
                                KernelArg::DevPtr(self.scratch.kda_q_prep),
                                KernelArg::DevPtr(self.scratch.kda_k_prep),
                                KernelArg::DevPtr(self.scratch.kda_v_prep),
                                KernelArg::DevPtr(self.scratch.kda_decay_prep),
                                KernelArg::DevPtr(self.scratch.kda_beta_prep),
                                KernelArg::DevPtr(self.scratch.kda_o_scratch),
                                KernelArg::U32(to_u32(heads)?),
                                KernelArg::U32(to_u32(head_dim)?),
                                KernelArg::U32(to_u32(k)?),
                            ],
                            StreamHandle::DEFAULT,
                        )?;
                        self.dev.launch(
                            self.kernels.kda_prefill_out_q8_1,
                            [prep_grid_x, 1, 1],
                            [32, KDA_PREFILL_STAGE_WARPS, 1],
                            0,
                            &[
                                KernelArg::DevPtr(self.scratch.kda_o_scratch),
                                KernelArg::DevPtr(self.scratch.g_proj),
                                KernelArg::DevPtr(kda_w.norm.ptr),
                                KernelArg::DevPtr(self.scratch.kda_gated),
                                KernelArg::DevPtr(self.scratch.y_q8_1),
                                KernelArg::U32(to_u32(heads)?),
                                KernelArg::U32(to_u32(head_dim)?),
                                KernelArg::U32(to_u32(k)?),
                                KernelArg::F32(kda_cfg.rms_eps()),
                                KernelArg::U32(u32::from(kda_fused_q8_1)),
                            ],
                            StreamHandle::DEFAULT,
                        )?;
                    } else if kda_fused_q8_1 {
                        self.dev.launch(
                            self.kernels.kda_step_batch_q8_1,
                            [to_u32(k * heads)?, 1, 1],
                            [32, KDA_STEP_WARPS_PER_BLOCK, 1],
                            0,
                            &[
                                KernelArg::DevPtr(ka.conv_arena),
                                KernelArg::DevPtr(ka.state_arena),
                                KernelArg::DevPtr(d_slot_ids),
                                KernelArg::DevPtr(self.scratch.q_proj),
                                KernelArg::DevPtr(self.scratch.k_proj),
                                KernelArg::DevPtr(self.scratch.v_proj),
                                KernelArg::DevPtr(self.scratch.f_proj),
                                KernelArg::DevPtr(self.scratch.beta_proj),
                                KernelArg::DevPtr(self.scratch.g_proj),
                                KernelArg::DevPtr(kda_w.q_conv.ptr),
                                KernelArg::DevPtr(kda_w.k_conv.ptr),
                                KernelArg::DevPtr(kda_w.v_conv.ptr),
                                KernelArg::DevPtr(kda_w.dt_bias.ptr),
                                KernelArg::DevPtr(kda_w.ssm_a.ptr),
                                KernelArg::DevPtr(kda_w.norm.ptr),
                                KernelArg::DevPtr(self.scratch.kda_gated),
                                KernelArg::DevPtr(self.scratch.y_q8_1),
                                KernelArg::U32(to_u32(heads)?),
                                KernelArg::U32(to_u32(head_dim)?),
                                KernelArg::U32(to_u32(k)?),
                                KernelArg::F32(kda_bound),
                                KernelArg::F32(kda_cfg.rms_eps()),
                            ],
                            StreamHandle::DEFAULT,
                        )?;
                    } else {
                        self.dev.launch(
                            self.kernels.kda_step_batch,
                            [to_u32(k * heads)?, 1, 1],
                            [32, KDA_STEP_WARPS_PER_BLOCK, 1],
                            0,
                            &[
                                KernelArg::DevPtr(ka.conv_arena),
                                KernelArg::DevPtr(ka.state_arena),
                                KernelArg::DevPtr(d_slot_ids),
                                KernelArg::DevPtr(self.scratch.q_proj),
                                KernelArg::DevPtr(self.scratch.k_proj),
                                KernelArg::DevPtr(self.scratch.v_proj),
                                KernelArg::DevPtr(self.scratch.f_proj),
                                KernelArg::DevPtr(self.scratch.beta_proj),
                                KernelArg::DevPtr(self.scratch.g_proj),
                                KernelArg::DevPtr(kda_w.q_conv.ptr),
                                KernelArg::DevPtr(kda_w.k_conv.ptr),
                                KernelArg::DevPtr(kda_w.v_conv.ptr),
                                KernelArg::DevPtr(kda_w.dt_bias.ptr),
                                KernelArg::DevPtr(kda_w.ssm_a.ptr),
                                KernelArg::DevPtr(kda_w.norm.ptr),
                                KernelArg::DevPtr(self.scratch.kda_gated),
                                KernelArg::U32(to_u32(heads)?),
                                KernelArg::U32(to_u32(head_dim)?),
                                KernelArg::U32(to_u32(k)?),
                                KernelArg::F32(kda_bound),
                                KernelArg::F32(kda_cfg.rms_eps()),
                            ],
                            StreamHandle::DEFAULT,
                        )?;
                    }
                    kda_idx += 1;

                    if !kda_fused_q8_1 {
                        Self::quantize_q8_1(
                            &mut self.dev,
                            &self.kernels,
                            self.scratch.kda_gated,
                            self.scratch.y_q8_1,
                            inner,
                            k,
                        )?;
                    }
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        kda_w.out,
                        self.scratch.y_q8_1,
                        self.scratch.sublayer_cols,
                        k,
                        policy,
                    )?;
                }
                Glm5GpuMixerWeights::Dsa(dsa_w) => {
                    let q_rank = mla_spec.q_rank();
                    let mla_heads = mla_spec.heads();
                    let key_dim = mla_spec.key_dim();
                    let latent = mla_spec.latent();
                    let value_dim = mla_spec.value_dim();
                    let idx_heads = idx_spec.heads();
                    let idx_d = idx_spec.head_dim();
                    let da = self.arena.dsa_layers[dsa_idx];

                    Self::launch_multi_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        &[
                            (dsa_w.q_a, self.scratch.q_a_raw),
                            (dsa_w.kv_a, self.scratch.kv_raw),
                            (dsa_w.idx_k, self.scratch.idx_k_raw),
                            (dsa_w.idx_gate, self.scratch.idx_gate),
                        ],
                        self.scratch.y_q8_1,
                        k,
                        policy,
                    )?;

                    // Fused q_a_norm + Q8_1(q_resid) + kv_a_norm + latent_append_f16 + idx_k_norm.
                    self.dev.launch(
                        self.kernels.dsa_norms_q8_1,
                        [to_u32(k)?, 3, 1],
                        [32, 4, 1],
                        0,
                        &[
                            KernelArg::DevPtr(self.scratch.q_a_raw),
                            KernelArg::DevPtr(dsa_w.q_a_norm.ptr),
                            KernelArg::DevPtr(self.scratch.q_resid),
                            KernelArg::DevPtr(self.scratch.y_q8_1),
                            KernelArg::DevPtr(self.scratch.kv_raw),
                            KernelArg::DevPtr(dsa_w.kv_a_norm.ptr),
                            KernelArg::DevPtr(self.scratch.latent_cur),
                            KernelArg::DevPtr(da.latent_cache),
                            KernelArg::DevPtr(self.scratch.idx_k_raw),
                            KernelArg::DevPtr(dsa_w.idx_k_norm.ptr),
                            KernelArg::DevPtr(dsa_w.idx_k_norm_bias.ptr),
                            KernelArg::DevPtr(self.scratch.idx_k),
                            KernelArg::DevPtr(d_slot_ids),
                            KernelArg::DevPtr(d_positions),
                            KernelArg::U32(to_u32(q_rank)?),
                            KernelArg::U32(to_u32(latent)?),
                            KernelArg::U32(to_u32(idx_d)?),
                            KernelArg::U32(to_u32(self.arena.max_seq_len)?),
                            KernelArg::U32(to_u32(k)?),
                            KernelArg::F32(mla_spec.rms_eps()),
                            KernelArg::F32(idx_spec.norm_eps()),
                        ],
                        StreamHandle::DEFAULT,
                    )?;
                    Self::launch_f32_gemv_scaled(
                        &mut self.dev,
                        &self.kernels,
                        dsa_w.idx_proj.ptr,
                        self.scratch.normed_cols,
                        self.scratch.idx_w,
                        hidden,
                        idx_heads,
                        k,
                        ieee_indexer_weight_scale(&idx_spec),
                    )?;

                    // `y_q8_1` already holds quantized `q_resid` from `dsa_norms_q8_1`.
                    Self::launch_multi_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        &[
                            (dsa_w.q_b, self.scratch.q_heads),
                            (dsa_w.idx_q_b, self.scratch.idx_q),
                        ],
                        self.scratch.y_q8_1,
                        k,
                        policy,
                    )?;

                    // Per-head k_b absorption (`head_int8_tile` or `head_gemv`).
                    Self::quantize_q8_1(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.q_heads,
                        self.scratch.y_q8_1,
                        key_dim,
                        k * mla_heads,
                    )?;
                    Self::launch_head_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        dsa_w.k_b.weight,
                        dsa_w.k_b.ptr,
                        self.scratch.y_q8_1,
                        self.scratch.q_absorbed,
                        dsa_w.k_b_head_stride_bytes,
                        key_dim,
                        latent,
                        k,
                        mla_heads,
                        policy,
                    )?;

                    // Push & fold k=4 indexer cache (`latent_cache` was appended in `dsa_norms_q8_1`).
                    if single_slot_seq && positions.windows(2).all(|w| w[1] == w[0] + 1) {
                        self.dev.launch(
                            self.kernels.indexer_cache_push_and_fold_seq,
                            [ceil_div_u32(to_u32(idx_d)?, 32), 1, 1],
                            [32, 8, 1],
                            0,
                            &[
                                KernelArg::DevPtr(self.scratch.idx_k),
                                KernelArg::DevPtr(self.scratch.idx_gate),
                                KernelArg::DevPtr(dsa_w.idx_ape.ptr),
                                KernelArg::U32(slot_ids[0]),
                                KernelArg::U32(positions[0]),
                                KernelArg::U32(to_u32(k)?),
                                KernelArg::DevPtr(da.open_cache),
                                KernelArg::DevPtr(da.pooled_cache),
                                KernelArg::U32(to_u32(idx_d)?),
                                KernelArg::U32(to_u32(self.arena.slot_max_pools)?),
                            ],
                            StreamHandle::DEFAULT,
                        )?;
                    } else if single_slot_seq {
                        let row_bytes = idx_d * 4;
                        for t in 0..k {
                            self.dev.launch(
                                self.kernels.indexer_cache_push_and_fold,
                                [ceil_div_u32(to_u32(idx_d)?, 32), 1, 1],
                                [32, 1, 1],
                                0,
                                &[
                                    KernelArg::DevPtr(
                                        self.scratch.idx_k.slice(t * row_bytes, row_bytes)?,
                                    ),
                                    KernelArg::DevPtr(
                                        self.scratch.idx_gate.slice(t * row_bytes, row_bytes)?,
                                    ),
                                    KernelArg::DevPtr(dsa_w.idx_ape.ptr),
                                    KernelArg::DevPtr(d_slot_ids.slice(t * 4, 4)?),
                                    KernelArg::DevPtr(d_positions.slice(t * 4, 4)?),
                                    KernelArg::DevPtr(da.open_cache),
                                    KernelArg::DevPtr(da.pooled_cache),
                                    KernelArg::U32(to_u32(idx_d)?),
                                    KernelArg::U32(to_u32(self.arena.slot_max_pools)?),
                                    KernelArg::U32(1),
                                ],
                                StreamHandle::DEFAULT,
                            )?;
                        }
                    } else {
                        self.dev.launch(
                            self.kernels.indexer_cache_push_and_fold,
                            [ceil_div_u32(to_u32(idx_d)?, 32), to_u32(k)?, 1],
                            [32, 1, 1],
                            0,
                            &[
                                KernelArg::DevPtr(self.scratch.idx_k),
                                KernelArg::DevPtr(self.scratch.idx_gate),
                                KernelArg::DevPtr(dsa_w.idx_ape.ptr),
                                KernelArg::DevPtr(d_slot_ids),
                                KernelArg::DevPtr(d_positions),
                                KernelArg::DevPtr(da.open_cache),
                                KernelArg::DevPtr(da.pooled_cache),
                                KernelArg::U32(to_u32(idx_d)?),
                                KernelArg::U32(to_u32(self.arena.slot_max_pools)?),
                                KernelArg::U32(to_u32(k)?),
                            ],
                            StreamHandle::DEFAULT,
                        )?;
                    }

                    // Score visible pools when at least one pool is closed (4 pools/warp, 16/CTA).
                    if max_visible_pools > 0 {
                        self.dev.launch(
                            self.kernels.indexer_score_pools_x4,
                            [ceil_div_u32(max_visible_pools, 16), to_u32(k)?, 1],
                            [32, WARPS_PER_BLOCK, 1],
                            0,
                            &[
                                KernelArg::DevPtr(self.scratch.idx_q),
                                KernelArg::DevPtr(self.scratch.idx_w),
                                KernelArg::DevPtr(da.pooled_cache),
                                KernelArg::DevPtr(d_slot_ids),
                                KernelArg::DevPtr(d_positions),
                                KernelArg::DevPtr(self.scratch.pool_scores),
                                KernelArg::U32(to_u32(idx_heads)?),
                                KernelArg::U32(to_u32(idx_d)?),
                                KernelArg::U32(to_u32(self.arena.slot_max_pools)?),
                                KernelArg::U32(to_u32(self.scratch.max_pools_stride)?),
                                KernelArg::U32(to_u32(k)?),
                            ],
                            StreamHandle::DEFAULT,
                        )?;
                    }

                    // Exact 4-bit radix top-M pool selection + sticky status/tie accumulation
                    // (zero mid-step D2H sync).
                    self.dev.launch(
                        self.kernels.indexer_topk_select_accum,
                        [to_u32(k)?, 1, 1],
                        [32, 1, 1],
                        0,
                        &[
                            KernelArg::DevPtr(self.scratch.pool_scores),
                            KernelArg::DevPtr(d_positions),
                            KernelArg::DevPtr(self.scratch.selected_tokens),
                            KernelArg::DevPtr(self.scratch.selected_counts),
                            KernelArg::DevPtr(d_dsa_status),
                            KernelArg::U32(to_u32(idx_spec.pool_budget())?),
                            KernelArg::U32(to_u32(self.scratch.max_pools_stride)?),
                            KernelArg::U32(to_u32(self.scratch.max_sel_stride)?),
                            KernelArg::U32(to_u32(k)?),
                        ],
                        StreamHandle::DEFAULT,
                    )?;

                    // MLA absorbed latent attention with fused Q8_1 output when `latent <= 512`
                    // and a multiple of 32. Wide launches share each latent row across 8 heads in
                    // LDS; narrow ones (decode) split the selected tokens across the device with
                    // the 2-stage scores + combine pair. Both give bit-identical output.
                    let mla_fused_q8_1 = latent <= MLA_Q8_1_MAX_LATENT && latent.is_multiple_of(32);
                    let mla_cta_grid =
                        ceil_div_u32(to_u32(mla_heads)?, MLA_CTA_HEADS).saturating_mul(to_u32(k)?);
                    if mla_fused_q8_1 && mla_cta_grid >= self.kernels.fill_ctas {
                        self.dev.launch(
                            self.kernels.mla_attend_cta_q8_1,
                            [
                                ceil_div_u32(to_u32(mla_heads)?, MLA_CTA_HEADS),
                                to_u32(k)?,
                                1,
                            ],
                            [32, MLA_CTA_HEADS, 1],
                            0,
                            &[
                                KernelArg::DevPtr(self.scratch.q_absorbed),
                                KernelArg::DevPtr(da.latent_cache),
                                KernelArg::DevPtr(d_slot_ids),
                                KernelArg::DevPtr(d_positions),
                                KernelArg::DevPtr(self.scratch.selected_tokens),
                                KernelArg::DevPtr(self.scratch.selected_counts),
                                KernelArg::DevPtr(self.scratch.mla_attn),
                                KernelArg::DevPtr(self.scratch.y_q8_1),
                                KernelArg::U32(to_u32(mla_heads)?),
                                KernelArg::U32(to_u32(latent)?),
                                KernelArg::U32(to_u32(self.arena.max_seq_len)?),
                                KernelArg::U32(to_u32(self.scratch.max_sel_stride)?),
                                KernelArg::F32(ieee_mla_kq_scale(&mla_spec)),
                                KernelArg::U32(to_u32(k)?),
                                KernelArg::U32(1),
                            ],
                            StreamHandle::DEFAULT,
                        )?;
                    } else if mla_fused_q8_1 {
                        let q_col_bytes = checked_mul2(mla_heads, latent)?
                            .checked_mul(4)
                            .ok_or(CacheError::CapacityOverflow)?;
                        let sel_col_bytes = self
                            .scratch
                            .max_sel_stride
                            .checked_mul(4)
                            .ok_or(CacheError::CapacityOverflow)?;
                        let y_col_bytes = checked_mul2(mla_heads, q8_1_row_bytes(latent)?)?;
                        let scores_col_bytes =
                            checked_mul2(mla_heads, self.scratch.max_sel_stride)?
                                .checked_mul(4)
                                .ok_or(CacheError::CapacityOverflow)?;
                        let kq_scale = ieee_mla_kq_scale(&mla_spec);
                        let mut col_off = 0usize;
                        while col_off < k {
                            let strip = (k - col_off).min(MLA_PARALLEL_STRIP_COLS);
                            let strip_max_pos = positions[col_off..col_off + strip]
                                .iter()
                                .copied()
                                .max()
                                .unwrap_or(0);
                            let max_sel_active = (strip_max_pos as usize)
                                .saturating_add(1)
                                .min(self.scratch.max_sel_stride)
                                .max(1);
                            let q_slice = self
                                .scratch
                                .q_absorbed
                                .slice(col_off * q_col_bytes, strip * q_col_bytes)?;
                            let slot_slice = d_slot_ids.slice(col_off * 4, strip * 4)?;
                            let pos_slice = d_positions.slice(col_off * 4, strip * 4)?;
                            let sel_tok_slice = self
                                .scratch
                                .selected_tokens
                                .slice(col_off * sel_col_bytes, strip * sel_col_bytes)?;
                            let sel_cnt_slice =
                                self.scratch.selected_counts.slice(col_off * 4, strip * 4)?;
                            let out_slice = self
                                .scratch
                                .mla_attn
                                .slice(col_off * q_col_bytes, strip * q_col_bytes)?;
                            let y_slice = self
                                .scratch
                                .y_q8_1
                                .slice(col_off * y_col_bytes, strip * y_col_bytes)?;
                            let scores_slice =
                                self.scratch.mla_scores.slice(0, strip * scores_col_bytes)?;
                            let status_slice = d_dsa_status.slice(col_off * 4, strip * 4)?;

                            self.dev.launch(
                                self.kernels.mla_scores_f32,
                                [
                                    ceil_div_u32(to_u32(max_sel_active)?, 8),
                                    ceil_div_u32(to_u32(mla_heads)?, 8),
                                    to_u32(strip)?,
                                ],
                                [32, 8, 1],
                                0,
                                &[
                                    KernelArg::DevPtr(q_slice),
                                    KernelArg::DevPtr(da.latent_cache),
                                    KernelArg::DevPtr(slot_slice),
                                    KernelArg::DevPtr(pos_slice),
                                    KernelArg::DevPtr(sel_tok_slice),
                                    KernelArg::DevPtr(sel_cnt_slice),
                                    KernelArg::DevPtr(scores_slice),
                                    KernelArg::DevPtr(status_slice),
                                    KernelArg::U32(to_u32(mla_heads)?),
                                    KernelArg::U32(to_u32(latent)?),
                                    KernelArg::U32(to_u32(self.arena.max_seq_len)?),
                                    KernelArg::U32(to_u32(self.scratch.max_sel_stride)?),
                                    KernelArg::U32(to_u32(max_sel_active)?),
                                    KernelArg::F32(kq_scale),
                                    KernelArg::U32(to_u32(strip)?),
                                ],
                                StreamHandle::DEFAULT,
                            )?;
                            self.dev.launch(
                                self.kernels.mla_combine_q8_1,
                                [to_u32(mla_heads)?, to_u32(strip)?, 1],
                                [32, to_u32(latent / 32)?, 1],
                                0,
                                &[
                                    KernelArg::DevPtr(scores_slice),
                                    KernelArg::DevPtr(da.latent_cache),
                                    KernelArg::DevPtr(slot_slice),
                                    KernelArg::DevPtr(sel_tok_slice),
                                    KernelArg::DevPtr(sel_cnt_slice),
                                    KernelArg::DevPtr(out_slice),
                                    KernelArg::DevPtr(y_slice),
                                    KernelArg::U32(to_u32(mla_heads)?),
                                    KernelArg::U32(to_u32(latent)?),
                                    KernelArg::U32(to_u32(self.arena.max_seq_len)?),
                                    KernelArg::U32(to_u32(self.scratch.max_sel_stride)?),
                                    KernelArg::U32(to_u32(max_sel_active)?),
                                    KernelArg::U32(to_u32(strip)?),
                                    KernelArg::U32(1),
                                ],
                                StreamHandle::DEFAULT,
                            )?;
                            col_off += strip;
                        }
                    } else {
                        self.dev.launch(
                            self.kernels.mla_attend,
                            [to_u32(mla_heads)?, to_u32(k)?, 1],
                            [32, 1, 1],
                            0,
                            &[
                                KernelArg::DevPtr(self.scratch.q_absorbed),
                                KernelArg::DevPtr(da.latent_cache),
                                KernelArg::DevPtr(d_slot_ids),
                                KernelArg::DevPtr(d_positions),
                                KernelArg::DevPtr(self.scratch.selected_tokens),
                                KernelArg::DevPtr(self.scratch.selected_counts),
                                KernelArg::DevPtr(self.scratch.mla_attn),
                                KernelArg::U32(to_u32(mla_heads)?),
                                KernelArg::U32(to_u32(latent)?),
                                KernelArg::U32(to_u32(self.arena.max_seq_len)?),
                                KernelArg::U32(to_u32(self.scratch.max_sel_stride)?),
                                KernelArg::F32(ieee_mla_kq_scale(&mla_spec)),
                                KernelArg::U32(to_u32(k)?),
                            ],
                            StreamHandle::DEFAULT,
                        )?;
                        Self::quantize_q8_1(
                            &mut self.dev,
                            &self.kernels,
                            self.scratch.mla_attn,
                            self.scratch.y_q8_1,
                            latent,
                            k * mla_heads,
                        )?;
                    }
                    dsa_idx += 1;

                    // Per-head v_b projection (`head_int8_tile`, `head_gemv_k1`, or `head_gemv`) + o_proj.
                    Self::launch_head_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        dsa_w.v_b.weight,
                        dsa_w.v_b.ptr,
                        self.scratch.y_q8_1,
                        self.scratch.mla_values,
                        dsa_w.v_b_head_stride_bytes,
                        latent,
                        value_dim,
                        k,
                        mla_heads,
                        policy,
                    )?;
                    Self::quantize_q8_1(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.mla_values,
                        self.scratch.y_q8_1,
                        mla_heads * value_dim,
                        k,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        dsa_w.out,
                        self.scratch.y_q8_1,
                        self.scratch.sublayer_cols,
                        k,
                        policy,
                    )?;
                }
            }

            // 2c. hc_attn post-combine (fused with 2d `hc_ffn rms_norm_q8_1` when no stage capture
            // is active and `hidden` fits the register-resident fused kernel)
            if stage_out.is_some() || hidden > HC_COMBINE_NORM_MAX_HIDDEN {
                self.dev.launch(
                    self.kernels.hc_combine,
                    [ceil_div_u32(to_u32(k * hidden)?, ELEM_BLOCK_THREADS), 1, 1],
                    [ELEM_BLOCK_THREADS, 1, 1],
                    0,
                    &[
                        KernelArg::DevPtr(self.scratch.sublayer_cols),
                        KernelArg::DevPtr(streams_cur),
                        KernelArg::DevPtr(self.scratch.hc_post),
                        KernelArg::DevPtr(self.scratch.hc_comb),
                        KernelArg::DevPtr(streams_nxt),
                        KernelArg::U32(to_u32(hidden)?),
                        KernelArg::U32(to_u32(k)?),
                    ],
                    StreamHandle::DEFAULT,
                )?;
                core::mem::swap(&mut streams_cur, &mut streams_nxt);
                if let Some(stages) = stage_out.as_deref_mut() {
                    Self::record_gpu_stage(
                        &self.dev,
                        &mut self.scratch.host_stage,
                        &mut self.scratch.host_stage_f32,
                        stages,
                        &mut stage_cursor,
                        StageId::LayerAttn { layer: layer_u16 },
                        streams_cur,
                        k * hc_dim,
                    )?;
                }
                y_q8_1_ready = false;
            } else {
                self.dev.launch(
                    self.kernels.hc_combine_rms_norm_q8_1,
                    [to_u32(k)?, 1, 1],
                    [32, HC_COMBINE_NORM_WARPS, 1],
                    0,
                    &[
                        KernelArg::DevPtr(self.scratch.sublayer_cols),
                        KernelArg::DevPtr(streams_cur),
                        KernelArg::DevPtr(self.scratch.hc_post),
                        KernelArg::DevPtr(self.scratch.hc_comb),
                        KernelArg::DevPtr(streams_nxt),
                        KernelArg::DevPtr(self.scratch.y_q8_1),
                        KernelArg::U32(to_u32(hidden)?),
                        KernelArg::U32(to_u32(k)?),
                        KernelArg::F32(rms_eps),
                    ],
                    StreamHandle::DEFAULT,
                )?;
                core::mem::swap(&mut streams_cur, &mut streams_nxt);
                y_q8_1_ready = true;
            }

            // 2d. hc_ffn pre-collapse + ffn_norm + Q8_1
            if !y_q8_1_ready {
                Self::launch_rms_norm_q8_1(
                    &mut self.dev,
                    &self.kernels,
                    streams_cur,
                    streams_cur,
                    self.scratch.hc_normed,
                    self.scratch.y_q8_1,
                    hc_dim,
                    k,
                    rms_eps,
                    false,
                    false,
                )?;
            }
            Self::launch_dense_matmul(
                &mut self.dev,
                &self.kernels,
                self.scratch.iq2_grid,
                self.scratch.iq3_grid,
                lw.hc_ffn_fn,
                self.scratch.y_q8_1,
                self.scratch.hc_mixes,
                k,
                policy,
            )?;
            Self::launch_hc_pre_norm_q8_1(
                &mut self.dev,
                &self.kernels,
                streams_cur,
                self.scratch.hc_mixes,
                lw.hc_ffn_scale.ptr,
                lw.hc_ffn_base.ptr,
                lw.ffn_norm.ptr,
                self.scratch.hc_pre,
                self.scratch.hc_post,
                self.scratch.hc_comb,
                self.scratch.collapsed,
                self.scratch.normed_cols,
                self.scratch.y_q8_1,
                hidden,
                k,
                hc_eps,
                sinkhorn_iters,
                rms_eps,
            )?;

            // 2e. FFN (Dense or MoE) — `y_q8_1` already holds quantized `normed_cols`.
            match (spec.ffn(il), lw.ffn) {
                (Some(Glm5Ffn::Dense), Glm5GpuFfnWeights::Dense(swiglu)) => {
                    let inter = swiglu.gate.out_dim;
                    Self::launch_multi_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        &[
                            (swiglu.gate, self.scratch.ffn_gate),
                            (swiglu.up, self.scratch.ffn_up),
                        ],
                        self.scratch.y_q8_1,
                        k,
                        policy,
                    )?;
                    Self::launch_swiglu_clamp_q8_1(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.ffn_gate,
                        self.scratch.ffn_up,
                        self.scratch.y_q8_1,
                        inter,
                        k,
                        swiglu.limit,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        swiglu.down,
                        self.scratch.y_q8_1,
                        self.scratch.sublayer_cols,
                        k,
                        policy,
                    )?;
                }
                (
                    Some(Glm5Ffn::Moe),
                    Glm5GpuFfnWeights::Moe {
                        router_w,
                        router_bias,
                        routed_scale,
                        exp_limit,
                        routed,
                        shared,
                    },
                ) => {
                    let n_exp = self.config.num_experts();
                    let top_k = self.config.experts_per_tok();
                    let exp_inter = self.config.expert_ffn();
                    let sh_inter = self.config.shared_ffn();

                    // Router logits (F32 island) + top-k selection.
                    Self::launch_f32_gemv_scaled(
                        &mut self.dev,
                        &self.kernels,
                        router_w.ptr,
                        self.scratch.normed_cols,
                        self.scratch.router_logits,
                        hidden,
                        n_exp,
                        k,
                        1.0_f32,
                    )?;
                    self.dev.launch(
                        self.kernels.router_top_k,
                        [ceil_div_u32(to_u32(k)?, WARPS_PER_BLOCK), 1, 1],
                        [32, WARPS_PER_BLOCK, 1],
                        0,
                        &[
                            KernelArg::DevPtr(self.scratch.router_logits),
                            KernelArg::DevPtr(router_bias.ptr),
                            KernelArg::DevPtr(self.scratch.router_experts),
                            KernelArg::DevPtr(self.scratch.router_weights),
                            KernelArg::U32(to_u32(n_exp)?),
                            KernelArg::U32(to_u32(top_k)?),
                            KernelArg::U32(to_u32(k)?),
                            KernelArg::U32(1),
                            KernelArg::F32(routed_scale),
                        ],
                        StreamHandle::DEFAULT,
                    )?;

                    // Shared expert gate/up/swiglu/down runs before routed experts using `y_q8_1_alt`
                    // so `y_q8_1` keeps quantized `normed_cols` intact AND `shared_down` is ready
                    // for fused `moe_down_accum(..., has_shared = 1)`.
                    Self::launch_multi_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        &[
                            (shared.gate, self.scratch.shared_gate),
                            (shared.up, self.scratch.shared_up),
                        ],
                        self.scratch.y_q8_1,
                        k,
                        policy,
                    )?;
                    Self::launch_swiglu_clamp_q8_1(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.shared_gate,
                        self.scratch.shared_up,
                        self.scratch.y_q8_1_alt,
                        sh_inter,
                        k,
                        shared.limit,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        shared.down,
                        self.scratch.y_q8_1_alt,
                        self.scratch.shared_down,
                        k,
                        policy,
                    )?;

                    let use_moe_tile = policy.use_moe_int8_tile(k, n_exp, top_k);
                    match routed {
                        Glm5GpuMoeWeights::Contiguous {
                            gate,
                            up,
                            down,
                            gate_stride_bytes,
                            up_stride_bytes,
                            down_stride_bytes,
                        } => {
                            let n_pairs = k * top_k;
                            if use_moe_tile {
                                let buckets = Self::launch_moe_build_tile_buckets(
                                    &mut self.dev,
                                    &self.kernels,
                                    self.scratch.router_experts,
                                    self.scratch.moe_tile_meta,
                                    n_pairs,
                                    n_exp,
                                )?;
                                Self::launch_moe_int8_tile(
                                    &mut self.dev,
                                    &self.kernels,
                                    self.scratch.iq2_grid,
                                    self.scratch.iq3_grid,
                                    gate.weight,
                                    gate.ptr,
                                    self.scratch.y_q8_1,
                                    buckets,
                                    self.scratch.moe_gate,
                                    gate_stride_bytes,
                                    hidden,
                                    exp_inter,
                                    top_k,
                                    false,
                                )?;
                                Self::launch_moe_int8_tile(
                                    &mut self.dev,
                                    &self.kernels,
                                    self.scratch.iq2_grid,
                                    self.scratch.iq3_grid,
                                    up.weight,
                                    up.ptr,
                                    self.scratch.y_q8_1,
                                    buckets,
                                    self.scratch.moe_up,
                                    up_stride_bytes,
                                    hidden,
                                    exp_inter,
                                    top_k,
                                    false,
                                )?;
                                Self::launch_swiglu_clamp_q8_1(
                                    &mut self.dev,
                                    &self.kernels,
                                    self.scratch.moe_gate,
                                    self.scratch.moe_up,
                                    self.scratch.y_q8_1_alt,
                                    exp_inter,
                                    n_pairs,
                                    exp_limit,
                                )?;
                                Self::launch_moe_int8_tile(
                                    &mut self.dev,
                                    &self.kernels,
                                    self.scratch.iq2_grid,
                                    self.scratch.iq3_grid,
                                    down.weight,
                                    down.ptr,
                                    self.scratch.y_q8_1_alt,
                                    buckets,
                                    self.scratch.moe_expert_outs,
                                    down_stride_bytes,
                                    exp_inter,
                                    hidden,
                                    top_k,
                                    true,
                                )?;
                            } else {
                                if gate.weight == up.weight && exp_inter.is_multiple_of(32) {
                                    Self::launch_moe_gate_up_swiglu_q8_1(
                                        &mut self.dev,
                                        &self.kernels,
                                        self.scratch.iq2_grid,
                                        self.scratch.iq3_grid,
                                        gate.weight,
                                        gate.ptr,
                                        up.ptr,
                                        self.scratch.router_experts,
                                        self.scratch.y_q8_1,
                                        self.scratch.y_q8_1_alt,
                                        gate_stride_bytes,
                                        up_stride_bytes,
                                        hidden,
                                        exp_inter,
                                        k,
                                        top_k,
                                        exp_limit,
                                    )?;
                                } else {
                                    if gate.weight == up.weight {
                                        Self::launch_moe_gemv_gate_up(
                                            &mut self.dev,
                                            &self.kernels,
                                            self.scratch.iq2_grid,
                                            self.scratch.iq3_grid,
                                            gate.weight,
                                            gate.ptr,
                                            up.ptr,
                                            self.scratch.router_experts,
                                            self.scratch.y_q8_1,
                                            self.scratch.moe_gate,
                                            self.scratch.moe_up,
                                            gate_stride_bytes,
                                            up_stride_bytes,
                                            hidden,
                                            exp_inter,
                                            k,
                                            top_k,
                                        )?;
                                    } else {
                                        Self::launch_moe_gemv(
                                            &mut self.dev,
                                            &self.kernels,
                                            self.scratch.iq2_grid,
                                            self.scratch.iq3_grid,
                                            gate.weight,
                                            gate.ptr,
                                            self.scratch.router_experts,
                                            self.scratch.y_q8_1,
                                            self.scratch.moe_gate,
                                            gate_stride_bytes,
                                            hidden,
                                            exp_inter,
                                            k,
                                            top_k,
                                            false,
                                        )?;
                                        Self::launch_moe_gemv(
                                            &mut self.dev,
                                            &self.kernels,
                                            self.scratch.iq2_grid,
                                            self.scratch.iq3_grid,
                                            up.weight,
                                            up.ptr,
                                            self.scratch.router_experts,
                                            self.scratch.y_q8_1,
                                            self.scratch.moe_up,
                                            up_stride_bytes,
                                            hidden,
                                            exp_inter,
                                            k,
                                            top_k,
                                            false,
                                        )?;
                                    }
                                    Self::launch_swiglu_clamp_q8_1(
                                        &mut self.dev,
                                        &self.kernels,
                                        self.scratch.moe_gate,
                                        self.scratch.moe_up,
                                        self.scratch.y_q8_1_alt,
                                        exp_inter,
                                        n_pairs,
                                        exp_limit,
                                    )?;
                                }
                                Self::launch_moe_down_accum(
                                    &mut self.dev,
                                    &self.kernels,
                                    self.scratch.iq2_grid,
                                    self.scratch.iq3_grid,
                                    down.weight,
                                    down.ptr,
                                    self.scratch.router_experts,
                                    self.scratch.router_weights,
                                    self.scratch.y_q8_1_alt,
                                    Some(self.scratch.shared_down),
                                    self.scratch.sublayer_cols,
                                    down_stride_bytes,
                                    exp_inter,
                                    hidden,
                                    k,
                                    top_k,
                                )?;
                            }
                        }
                        Glm5GpuMoeWeights::BankMapped {
                            layer,
                            gate_base,
                            up_base,
                            down_base,
                            gate_weight,
                            up_weight,
                            down_weight,
                            slot_stride_bytes,
                        } => {
                            let resolver =
                                self.bank_resolver.as_ref().ok_or(Glm5RunnerError::Backend(
                                    Box::new(BackendError::InvalidCapability(
                                        "BankMapped MoE layer requires a Glm5GpuBankResolver",
                                    )),
                                ))?;
                            let total_pairs = k * top_k;
                            let hidden_y_row_bytes = q8_1_row_bytes(hidden)?;
                            self.scratch.host_stage.resize(total_pairs * 4, 0);
                            // Synchronize stream and read routed expert IDs before any bank fill.
                            self.dev.copy_device_to_host(
                                self.scratch.router_experts.slice(0, total_pairs * 4)?,
                                &mut self.scratch.host_stage,
                            )?;
                            le_bytes_to_u32_slice(
                                &self.scratch.host_stage,
                                &mut self.scratch.host_u32_stage[..total_pairs],
                            )?;

                            let mut from_col = 0usize;
                            while from_col < k {
                                // Ensure no in-flight GPU kernel reads a bank slot about to be evicted.
                                self.dev.synchronize(StreamHandle::DEFAULT)?;
                                let run = resolver.retain_and_resolve_slots(
                                    layer,
                                    &self.scratch.host_u32_stage[..total_pairs],
                                    top_k,
                                    from_col,
                                    &mut self.scratch.host_slots_stage,
                                )?;
                                if run == 0 || run > k - from_col {
                                    return Err(Glm5RunnerError::InvalidSnapshot);
                                }
                                let run_pairs = run * top_k;
                                // `y_q8_1` stays read-only across the entire MoE FFN because
                                // SwiGLU writes into `y_q8_1_alt`.
                                let run_y = self.scratch.y_q8_1.slice(
                                    from_col * hidden_y_row_bytes,
                                    run * hidden_y_row_bytes,
                                )?;

                                if use_moe_tile {
                                    let run_out = self.scratch.moe_expert_outs.slice(
                                        from_col * top_k * hidden * 4,
                                        run_pairs * hidden * 4,
                                    )?;
                                    let max_slot = self.scratch.host_slots_stage[..run_pairs]
                                        .iter()
                                        .copied()
                                        .max()
                                        .unwrap_or(0)
                                        as usize;
                                    let n_bucket_slots = max_slot + 1;
                                    let buckets = if n_bucket_slots <= MOE_BUCKET_GPU_MAX_EXPERTS {
                                        u32_slice_to_le_bytes(
                                            &self.scratch.host_slots_stage[..run_pairs],
                                            &mut self.scratch.host_stage,
                                        );
                                        let slot_ptr = self
                                            .scratch
                                            .bank_slot_indices
                                            .slice(0, run_pairs * 4)?;
                                        self.dev.copy_host_to_device(
                                            slot_ptr,
                                            &self.scratch.host_stage,
                                        )?;
                                        Self::launch_moe_build_tile_buckets(
                                            &mut self.dev,
                                            &self.kernels,
                                            slot_ptr,
                                            self.scratch.moe_tile_meta,
                                            run_pairs,
                                            n_bucket_slots,
                                        )?
                                    } else {
                                        let total_tiles = pack_host_moe_tile_buckets(
                                            &self.scratch.host_slots_stage[..run_pairs],
                                            &mut self.scratch.host_stage,
                                        );
                                        let upload_bytes = self.scratch.host_stage.len();
                                        self.dev.copy_host_to_device(
                                            self.scratch.moe_tile_meta.slice(0, upload_bytes)?,
                                            &self.scratch.host_stage,
                                        )?;
                                        Self::slice_moe_tile_buckets(
                                            self.scratch.moe_tile_meta,
                                            run_pairs,
                                            total_tiles,
                                        )?
                                    };
                                    Self::launch_moe_int8_tile(
                                        &mut self.dev,
                                        &self.kernels,
                                        self.scratch.iq2_grid,
                                        self.scratch.iq3_grid,
                                        gate_weight,
                                        gate_base,
                                        run_y,
                                        buckets,
                                        self.scratch.moe_gate,
                                        slot_stride_bytes,
                                        hidden,
                                        exp_inter,
                                        top_k,
                                        false,
                                    )?;
                                    Self::launch_moe_int8_tile(
                                        &mut self.dev,
                                        &self.kernels,
                                        self.scratch.iq2_grid,
                                        self.scratch.iq3_grid,
                                        up_weight,
                                        up_base,
                                        run_y,
                                        buckets,
                                        self.scratch.moe_up,
                                        slot_stride_bytes,
                                        hidden,
                                        exp_inter,
                                        top_k,
                                        false,
                                    )?;
                                    Self::launch_swiglu_clamp_q8_1(
                                        &mut self.dev,
                                        &self.kernels,
                                        self.scratch.moe_gate,
                                        self.scratch.moe_up,
                                        self.scratch.y_q8_1_alt,
                                        exp_inter,
                                        run_pairs,
                                        exp_limit,
                                    )?;
                                    Self::launch_moe_int8_tile(
                                        &mut self.dev,
                                        &self.kernels,
                                        self.scratch.iq2_grid,
                                        self.scratch.iq3_grid,
                                        down_weight,
                                        down_base,
                                        self.scratch.y_q8_1_alt,
                                        buckets,
                                        run_out,
                                        slot_stride_bytes,
                                        exp_inter,
                                        hidden,
                                        top_k,
                                        true,
                                    )?;
                                } else {
                                    u32_slice_to_le_bytes(
                                        &self.scratch.host_slots_stage[..run_pairs],
                                        &mut self.scratch.host_stage,
                                    );
                                    let slot_ptr =
                                        self.scratch.bank_slot_indices.slice(0, run_pairs * 4)?;
                                    self.dev
                                        .copy_host_to_device(slot_ptr, &self.scratch.host_stage)?;
                                    if gate_weight == up_weight && exp_inter.is_multiple_of(32) {
                                        Self::launch_moe_gate_up_swiglu_q8_1(
                                            &mut self.dev,
                                            &self.kernels,
                                            self.scratch.iq2_grid,
                                            self.scratch.iq3_grid,
                                            gate_weight,
                                            gate_base,
                                            up_base,
                                            slot_ptr,
                                            run_y,
                                            self.scratch.y_q8_1_alt,
                                            slot_stride_bytes,
                                            slot_stride_bytes,
                                            hidden,
                                            exp_inter,
                                            run,
                                            top_k,
                                            exp_limit,
                                        )?;
                                    } else {
                                        if gate_weight == up_weight {
                                            Self::launch_moe_gemv_gate_up(
                                                &mut self.dev,
                                                &self.kernels,
                                                self.scratch.iq2_grid,
                                                self.scratch.iq3_grid,
                                                gate_weight,
                                                gate_base,
                                                up_base,
                                                slot_ptr,
                                                run_y,
                                                self.scratch.moe_gate,
                                                self.scratch.moe_up,
                                                slot_stride_bytes,
                                                slot_stride_bytes,
                                                hidden,
                                                exp_inter,
                                                run,
                                                top_k,
                                            )?;
                                        } else {
                                            Self::launch_moe_gemv(
                                                &mut self.dev,
                                                &self.kernels,
                                                self.scratch.iq2_grid,
                                                self.scratch.iq3_grid,
                                                gate_weight,
                                                gate_base,
                                                slot_ptr,
                                                run_y,
                                                self.scratch.moe_gate,
                                                slot_stride_bytes,
                                                hidden,
                                                exp_inter,
                                                run,
                                                top_k,
                                                false,
                                            )?;
                                            Self::launch_moe_gemv(
                                                &mut self.dev,
                                                &self.kernels,
                                                self.scratch.iq2_grid,
                                                self.scratch.iq3_grid,
                                                up_weight,
                                                up_base,
                                                slot_ptr,
                                                run_y,
                                                self.scratch.moe_up,
                                                slot_stride_bytes,
                                                hidden,
                                                exp_inter,
                                                run,
                                                top_k,
                                                false,
                                            )?;
                                        }
                                        Self::launch_swiglu_clamp_q8_1(
                                            &mut self.dev,
                                            &self.kernels,
                                            self.scratch.moe_gate,
                                            self.scratch.moe_up,
                                            self.scratch.y_q8_1_alt,
                                            exp_inter,
                                            run_pairs,
                                            exp_limit,
                                        )?;
                                    }
                                    let run_weights = self
                                        .scratch
                                        .router_weights
                                        .slice(from_col * top_k * 4, run_pairs * 4)?;
                                    let run_shared = self
                                        .scratch
                                        .shared_down
                                        .slice(from_col * hidden * 4, run * hidden * 4)?;
                                    let run_sublayer = self
                                        .scratch
                                        .sublayer_cols
                                        .slice(from_col * hidden * 4, run * hidden * 4)?;
                                    Self::launch_moe_down_accum(
                                        &mut self.dev,
                                        &self.kernels,
                                        self.scratch.iq2_grid,
                                        self.scratch.iq3_grid,
                                        down_weight,
                                        down_base,
                                        slot_ptr,
                                        run_weights,
                                        self.scratch.y_q8_1_alt,
                                        Some(run_shared),
                                        run_sublayer,
                                        slot_stride_bytes,
                                        exp_inter,
                                        hidden,
                                        run,
                                        top_k,
                                    )?;
                                }
                                from_col += run;
                            }
                        }
                    }

                    // Accumulate routed experts + shared expert for the `IeeeInt8Tile` path
                    // (the `IeeeLane32` path already fused accumulation in `moe_down_accum`).
                    if use_moe_tile {
                        self.dev.launch(
                            self.kernels.moe_accumulate_with_shared,
                            [ceil_div_u32(to_u32(hidden * k)?, ELEM_BLOCK_THREADS), 1, 1],
                            [ELEM_BLOCK_THREADS, 1, 1],
                            0,
                            &[
                                KernelArg::DevPtr(self.scratch.moe_expert_outs),
                                KernelArg::DevPtr(self.scratch.router_weights),
                                KernelArg::DevPtr(self.scratch.shared_down),
                                KernelArg::DevPtr(self.scratch.sublayer_cols),
                                KernelArg::U32(to_u32(hidden)?),
                                KernelArg::U32(to_u32(top_k)?),
                                KernelArg::U32(to_u32(k)?),
                            ],
                            StreamHandle::DEFAULT,
                        )?;
                    }
                }
                _ => return Err(Glm5RunnerError::LayerKindMismatch { layer: il }),
            }

            // 2f. hc_ffn post-combine (fused with next layer's 2a `hc_attn rms_norm_q8_1` when
            // no stage capture is active and another layer follows).
            if stage_out.is_none() && il + 1 < num_layers && hidden <= HC_COMBINE_NORM_MAX_HIDDEN {
                self.dev.launch(
                    self.kernels.hc_combine_rms_norm_q8_1,
                    [to_u32(k)?, 1, 1],
                    [32, HC_COMBINE_NORM_WARPS, 1],
                    0,
                    &[
                        KernelArg::DevPtr(self.scratch.sublayer_cols),
                        KernelArg::DevPtr(streams_cur),
                        KernelArg::DevPtr(self.scratch.hc_post),
                        KernelArg::DevPtr(self.scratch.hc_comb),
                        KernelArg::DevPtr(streams_nxt),
                        KernelArg::DevPtr(self.scratch.y_q8_1),
                        KernelArg::U32(to_u32(hidden)?),
                        KernelArg::U32(to_u32(k)?),
                        KernelArg::F32(rms_eps),
                    ],
                    StreamHandle::DEFAULT,
                )?;
                core::mem::swap(&mut streams_cur, &mut streams_nxt);
                y_q8_1_ready = true;
            } else {
                self.dev.launch(
                    self.kernels.hc_combine,
                    [ceil_div_u32(to_u32(k * hidden)?, ELEM_BLOCK_THREADS), 1, 1],
                    [ELEM_BLOCK_THREADS, 1, 1],
                    0,
                    &[
                        KernelArg::DevPtr(self.scratch.sublayer_cols),
                        KernelArg::DevPtr(streams_cur),
                        KernelArg::DevPtr(self.scratch.hc_post),
                        KernelArg::DevPtr(self.scratch.hc_comb),
                        KernelArg::DevPtr(streams_nxt),
                        KernelArg::U32(to_u32(hidden)?),
                        KernelArg::U32(to_u32(k)?),
                    ],
                    StreamHandle::DEFAULT,
                )?;
                core::mem::swap(&mut streams_cur, &mut streams_nxt);
                if let Some(stages) = stage_out.as_deref_mut() {
                    Self::record_gpu_stage(
                        &self.dev,
                        &mut self.scratch.host_stage,
                        &mut self.scratch.host_stage_f32,
                        stages,
                        &mut stage_cursor,
                        StageId::LayerFfn { layer: layer_u16 },
                        streams_cur,
                        k * hc_dim,
                    )?;
                }
                y_q8_1_ready = false;
            }
        }

        // 3. Trunk exit: hc_mean + output_norm (+ optional on-device lm_head projection)
        self.dev.launch(
            self.kernels.hc_mean,
            [ceil_div_u32(to_u32(k * hidden)?, ELEM_BLOCK_THREADS), 1, 1],
            [ELEM_BLOCK_THREADS, 1, 1],
            0,
            &[
                KernelArg::DevPtr(streams_cur),
                KernelArg::DevPtr(d_hc_mean),
                KernelArg::U32(to_u32(hidden)?),
                KernelArg::U32(to_u32(k)?),
            ],
            StreamHandle::DEFAULT,
        )?;
        match &lm_head {
            InPassLmHead::None => {
                self.dev.launch(
                    self.kernels.rms_norm_weighted,
                    [ceil_div_u32(to_u32(k)?, WARPS_PER_BLOCK), 1, 1],
                    [32, WARPS_PER_BLOCK, 1],
                    0,
                    &[
                        KernelArg::DevPtr(d_hc_mean),
                        KernelArg::DevPtr(self.weights.output_norm.ptr),
                        KernelArg::DevPtr(d_trunk_out),
                        KernelArg::U32(to_u32(hidden)?),
                        KernelArg::U32(to_u32(k)?),
                        KernelArg::F32(rms_eps),
                    ],
                    StreamHandle::DEFAULT,
                )?;
            }
            InPassLmHead::LastColumn { .. } => {
                Self::launch_rms_norm_q8_1(
                    &mut self.dev,
                    &self.kernels,
                    d_hc_mean,
                    self.weights.output_norm.ptr,
                    d_trunk_out,
                    self.scratch.y_q8_1,
                    hidden,
                    k,
                    rms_eps,
                    true,
                    true,
                )?;
                let y_row_bytes = q8_1_row_bytes(hidden)?;
                let last_y = self
                    .scratch
                    .y_q8_1
                    .slice((k - 1) * y_row_bytes, y_row_bytes)?;
                let d_logits = self
                    .scratch
                    .d_step_out
                    .slice(status_bytes + 2 * out_bytes, logits_bytes)?;
                Self::launch_dense_matmul(
                    &mut self.dev,
                    &self.kernels,
                    self.scratch.iq2_grid,
                    self.scratch.iq3_grid,
                    self.weights.lm_head,
                    last_y,
                    d_logits,
                    1,
                    Glm5GpuPrefillPolicy::IeeeLane32Only,
                )?;
            }
            InPassLmHead::AllColumns { .. } => {
                Self::launch_rms_norm_q8_1(
                    &mut self.dev,
                    &self.kernels,
                    d_hc_mean,
                    self.weights.output_norm.ptr,
                    d_trunk_out,
                    self.scratch.y_q8_1,
                    hidden,
                    k,
                    rms_eps,
                    true,
                    true,
                )?;
                let d_logits = self
                    .scratch
                    .d_step_out
                    .slice(status_bytes + 2 * out_bytes, logits_bytes)?;
                Self::launch_dense_matmul(
                    &mut self.dev,
                    &self.kernels,
                    self.scratch.iq2_grid,
                    self.scratch.iq3_grid,
                    self.weights.lm_head,
                    self.scratch.y_q8_1,
                    d_logits,
                    k,
                    policy,
                )?;
            }
        }

        // Single packed D2H readback for DSA status + trunk_out + hc_mean (+ optional logits).
        let total_out_bytes = status_bytes + 2 * out_bytes + logits_bytes;
        self.scratch.host_stage.resize(total_out_bytes, 0);
        self.dev.copy_device_to_host(
            self.scratch.d_step_out.slice(0, total_out_bytes)?,
            &mut self.scratch.host_stage,
        )?;

        // Check deferred DSA status codes before committing any outputs.
        le_bytes_to_u32_slice(
            &self.scratch.host_stage[..status_raw_bytes],
            &mut self.scratch.host_u32_stage[..status_words],
        )?;
        let dsa_status = &self.scratch.host_u32_stage[..k];
        if dsa_status.contains(&DSA_STATUS_MLA_SEL_OVERFLOW) {
            return Err(Glm5RunnerError::Backend(Box::new(
                BackendError::InvalidCapability(
                    "MLA selection exceeded the launch bound (max_sel_active)",
                ),
            )));
        }
        if dsa_status.iter().any(|&e| e != 0) {
            return Err(Glm5RunnerError::Backend(Box::new(
                BackendError::InvalidCapability("DSA indexer detected non-finite pool score"),
            )));
        }
        for (dst, &tied) in indexer_ties_out
            .iter_mut()
            .zip(self.scratch.host_u32_stage[k..2 * k].iter())
        {
            *dst = dst.saturating_add(u64::from(tied));
        }
        le_bytes_to_f32_slice(
            &self.scratch.host_stage[status_bytes..status_bytes + out_bytes],
            trunk_out,
        )?;
        le_bytes_to_f32_slice(
            &self.scratch.host_stage[status_bytes + out_bytes..status_bytes + 2 * out_bytes],
            hc_means_out,
        )?;
        match lm_head {
            InPassLmHead::None => {}
            InPassLmHead::LastColumn { logits_out } | InPassLmHead::AllColumns { logits_out } => {
                le_bytes_to_f32_slice(
                    &self.scratch.host_stage[status_bytes + 2 * out_bytes..total_out_bytes],
                    logits_out,
                )?;
            }
        }
        Ok(())
    }
}

impl<B: GpuDeviceBackend> Glm5GpuTrunk for Glm5GpuExecutor<B> {
    fn prefill_policy(&self) -> Glm5GpuPrefillPolicy {
        self.policy
    }

    fn ensure_slot(&mut self, slot_id: u32) -> Result<(), Glm5RunnerError> {
        self.arena.ensure_slot(&mut self.dev, slot_id)
    }

    fn reset_slot(&mut self, slot_id: u32) -> Result<(), Glm5RunnerError> {
        self.arena.reset_slot(&mut self.dev, slot_id)
    }

    fn forward_prefill_slot(
        &mut self,
        slot_id: u32,
        start_pos: usize,
        embeddings: &[f32],
        trunk_out: &mut [f32],
        last_hc_mean: &mut [f32],
        mut last_logits_out: Option<&mut [f32]>,
        mut stage_out: Option<&mut Vec<(StageId, u64)>>,
    ) -> Result<(u64, u64), Glm5RunnerError> {
        let hidden = self.config.hidden();
        let vocab = self.config.vocab_size();
        if !embeddings.len().is_multiple_of(hidden)
            || trunk_out.len() != embeddings.len()
            || last_hc_mean.len() != hidden
        {
            return Err(Glm5RunnerError::InvalidSnapshot);
        }
        if let Some(logits) = last_logits_out.as_deref()
            && logits.len() != vocab
        {
            return Err(Glm5RunnerError::InvalidSnapshot);
        }
        let n_cols = embeddings.len() / hidden;
        if n_cols == 0 {
            return Err(Glm5RunnerError::EmptyTokenBatch);
        }
        let end_pos = start_pos
            .checked_add(n_cols)
            .ok_or(CacheError::CapacityOverflow)?;
        if end_pos > self.arena.max_seq_len {
            return Err(CacheError::SequenceFull {
                max_seq_len: self.arena.max_seq_len,
            }
            .into());
        }
        let _ = to_u32(end_pos)?;

        self.arena.ensure_slot(&mut self.dev, slot_id)?;
        if start_pos == 0 {
            // Reclaimed `GpuSlotPool` slots may hold stale KDA/DSA state from a dropped
            // conversation; clear device state before the first token at position 0.
            self.arena.reset_slot(&mut self.dev, slot_id)?;
        }

        let max_chunk = self.scratch.max_cols;
        let mut total_idx_ties = 0_u64;
        let mut off = 0usize;

        while off < n_cols {
            let chunk = (n_cols - off).min(max_chunk);
            let is_last_chunk = off + chunk == n_cols;
            let mut slot_ids_buf = core::mem::take(&mut self.scratch.prefill_slot_ids_host);
            let mut positions_buf = core::mem::take(&mut self.scratch.prefill_positions_host);
            let mut hc_means_buf = core::mem::take(&mut self.scratch.prefill_hc_means_host);
            let mut chunk_ties_buf = core::mem::take(&mut self.scratch.prefill_ties_host);

            // Infallible setup (`to_u32(end_pos)` validated above) so every taken buffer is
            // unconditionally restored before any error returns.
            slot_ids_buf[..chunk].fill(slot_id);
            for (i, p) in positions_buf[..chunk].iter_mut().enumerate() {
                *p = (start_pos + off + i) as u32;
            }
            chunk_ties_buf[..chunk].fill(0);
            let lm_head = if is_last_chunk {
                match last_logits_out.take() {
                    Some(logits_out) => InPassLmHead::LastColumn { logits_out },
                    None => InPassLmHead::None,
                }
            } else {
                InPassLmHead::None
            };
            let run_res = self.run_trunk_chunk(
                &slot_ids_buf[..chunk],
                &positions_buf[..chunk],
                &embeddings[off * hidden..(off + chunk) * hidden],
                true,
                &mut trunk_out[off * hidden..(off + chunk) * hidden],
                &mut hc_means_buf[..chunk * hidden],
                &mut chunk_ties_buf[..chunk],
                lm_head,
                stage_out.as_deref_mut(),
            );
            if run_res.is_ok() {
                for &t in &chunk_ties_buf[..chunk] {
                    total_idx_ties = total_idx_ties.saturating_add(t);
                }
                if is_last_chunk {
                    last_hc_mean
                        .copy_from_slice(&hc_means_buf[(chunk - 1) * hidden..chunk * hidden]);
                }
            }
            self.scratch.prefill_slot_ids_host = slot_ids_buf;
            self.scratch.prefill_positions_host = positions_buf;
            self.scratch.prefill_hc_means_host = hc_means_buf;
            self.scratch.prefill_ties_host = chunk_ties_buf;
            run_res?;
            off += chunk;
        }
        Ok((0, total_idx_ties))
    }

    fn forward_decode_batch_slots(
        &mut self,
        slot_ids: &[u32],
        positions: &[u32],
        embeddings: &[f32],
        trunk_outs: &mut [f32],
        hc_means: &mut [f32],
        logits_out: &mut [f32],
        ties_out: &mut [(u64, u64)],
        stage_out: Option<&mut Vec<(StageId, u64)>>,
    ) -> Result<(), Glm5RunnerError> {
        let k = slot_ids.len();
        let hidden = self.config.hidden();
        let vocab = self.config.vocab_size();
        if k == 0 || k > MAX_DECODE_COLUMNS || positions.len() != k || ties_out.len() != k {
            return Err(Glm5RunnerError::DecodeBatchSequenceMismatch {
                seqs: slot_ids.len(),
                tokens: positions.len(),
            });
        }
        if embeddings.len() != k * hidden
            || trunk_outs.len() != k * hidden
            || hc_means.len() != k * hidden
            || logits_out.len() != k * vocab
        {
            return Err(Glm5RunnerError::InvalidSnapshot);
        }
        for col in 0..k {
            if slot_ids[..col].contains(&slot_ids[col]) {
                return Err(Glm5RunnerError::InvalidSnapshot);
            }
            if (positions[col] as usize) >= self.arena.max_seq_len {
                return Err(CacheError::SequenceFull {
                    max_seq_len: self.arena.max_seq_len,
                }
                .into());
            }
        }
        for (&sid, &pos) in slot_ids.iter().zip(positions.iter()) {
            self.arena.ensure_slot(&mut self.dev, sid)?;
            if pos == 0 {
                // Reclaimed `GpuSlotPool` slots may hold stale KDA/DSA state from a dropped
                // conversation; clear device state before the first token at position 0.
                self.arena.reset_slot(&mut self.dev, sid)?;
            }
        }
        let mut idx_ties = [0_u64; MAX_DECODE_COLUMNS];
        self.run_trunk_chunk(
            slot_ids,
            positions,
            embeddings,
            false,
            trunk_outs,
            hc_means,
            &mut idx_ties[..k],
            InPassLmHead::AllColumns { logits_out },
            stage_out,
        )?;
        for col in 0..k {
            ties_out[col] = (0, idx_ties[col]);
        }
        Ok(())
    }

    fn project_lm_head_gpu(
        &mut self,
        hidden_vec: &[f32],
        logits_out: &mut [f32],
    ) -> Result<(), Glm5RunnerError> {
        let hidden = self.config.hidden();
        let vocab = self.config.vocab_size();
        if hidden_vec.len() != hidden || logits_out.len() != vocab {
            return Err(Glm5RunnerError::InvalidSnapshot);
        }
        f32_slice_to_le_bytes(hidden_vec, &mut self.scratch.host_stage);
        let d_hidden = self.scratch.d_step_in.slice(0, hidden * 4)?;
        let d_logits = self.scratch.d_step_out.slice(0, vocab * 4)?;
        self.dev
            .copy_host_to_device(d_hidden, &self.scratch.host_stage)?;
        Self::quantize_q8_1(
            &mut self.dev,
            &self.kernels,
            d_hidden,
            self.scratch.y_q8_1,
            hidden,
            1,
        )?;
        Self::launch_dense_matmul(
            &mut self.dev,
            &self.kernels,
            self.scratch.iq2_grid,
            self.scratch.iq3_grid,
            self.weights.lm_head,
            self.scratch.y_q8_1,
            d_logits,
            1,
            Glm5GpuPrefillPolicy::IeeeLane32Only,
        )?;
        let logit_bytes = vocab * 4;
        self.scratch.host_stage.resize(logit_bytes, 0);
        self.dev
            .copy_device_to_host(d_logits, &mut self.scratch.host_stage)?;
        le_bytes_to_f32_slice(&self.scratch.host_stage, logits_out)
    }

    fn download_slot_compact_state(
        &self,
        slot_id: u32,
        seq_len: usize,
        kda_out: &mut Vec<Glm5KdaPrefixState>,
        dsa_out: &mut Vec<(Box<[u16]>, Box<[u16]>, usize)>,
    ) -> Result<(), Glm5RunnerError> {
        if seq_len > self.arena.max_seq_len {
            return Err(Glm5RunnerError::InvalidSnapshot);
        }
        if seq_len == 0 {
            // An empty conversation (`seq_len == 0`) always represents zeroed KDA state and empty
            // DSA pools, regardless of whether `slot_id` was reclaimed or not yet grown in VRAM.
            kda_out.clear();
            kda_out.reserve(self.arena.kda_layers.len());
            for kda in &self.arena.kda_layers {
                kda_out.push(Glm5KdaPrefixState {
                    conv_windows: vec![0.0_f32; kda.conv_slot_bytes / 4].into_boxed_slice(),
                    recurrent_state: vec![0.0_f32; kda.state_slot_bytes / 4].into_boxed_slice(),
                });
            }
            dsa_out.clear();
            dsa_out.reserve(self.arena.dsa_layers.len());
            for _ in &self.arena.dsa_layers {
                dsa_out.push((Box::new([]), Box::new([]), 0));
            }
            return Ok(());
        }
        let slot = slot_id as usize;
        if slot >= self.arena.slot_capacity {
            return Err(Glm5RunnerError::InvalidSnapshot);
        }
        kda_out.clear();
        kda_out.reserve(self.arena.kda_layers.len());
        let mut tmp_bytes = Vec::new();
        for kda in &self.arena.kda_layers {
            tmp_bytes.resize(kda.conv_slot_bytes, 0);
            self.dev.copy_device_to_host(
                kda.conv_arena
                    .slice(slot * kda.conv_slot_bytes, kda.conv_slot_bytes)?,
                &mut tmp_bytes,
            )?;
            let mut conv = vec![0.0_f32; kda.conv_slot_bytes / 4].into_boxed_slice();
            le_bytes_to_f32_slice(&tmp_bytes, &mut conv)?;

            tmp_bytes.resize(kda.state_slot_bytes, 0);
            self.dev.copy_device_to_host(
                kda.state_arena
                    .slice(slot * kda.state_slot_bytes, kda.state_slot_bytes)?,
                &mut tmp_bytes,
            )?;
            let mut state = vec![0.0_f32; kda.state_slot_bytes / 4].into_boxed_slice();
            le_bytes_to_f32_slice(&tmp_bytes, &mut state)?;
            kda_out.push(Glm5KdaPrefixState {
                conv_windows: conv,
                recurrent_state: state,
            });
        }

        let idx_d = self.config.indexer().head_dim();
        let tail = seq_len % KPOOL_SIZE;
        let pools = seq_len / KPOOL_SIZE;
        let open_elems = tail * INDEXER_OPEN_ROW_FACTOR * idx_d;
        let pooled_elems = pools * idx_d;

        dsa_out.clear();
        dsa_out.reserve(self.arena.dsa_layers.len());
        for dsa in &self.arena.dsa_layers {
            let mut open_rows = vec![0_u16; open_elems].into_boxed_slice();
            if open_elems > 0 {
                let bytes = open_elems * 2;
                tmp_bytes.resize(bytes, 0);
                self.dev.copy_device_to_host(
                    dsa.open_cache.slice(slot * dsa.open_slot_bytes, bytes)?,
                    &mut tmp_bytes,
                )?;
                le_bytes_to_u16_slice(&tmp_bytes, &mut open_rows)?;
            }
            let mut pooled_keys = vec![0_u16; pooled_elems].into_boxed_slice();
            if pooled_elems > 0 {
                let bytes = pooled_elems * 2;
                tmp_bytes.resize(bytes, 0);
                self.dev.copy_device_to_host(
                    dsa.pooled_cache
                        .slice(slot * dsa.pooled_slot_bytes, bytes)?,
                    &mut tmp_bytes,
                )?;
                le_bytes_to_u16_slice(&tmp_bytes, &mut pooled_keys)?;
            }
            dsa_out.push((open_rows, pooled_keys, tail));
        }
        Ok(())
    }

    fn upload_slot_compact_state(
        &mut self,
        slot_id: u32,
        new_seq_len: usize,
        kda_in: &[Glm5TrunkKdaCompact<'_>],
        dsa_in: &[(&[u16], &[u16], usize)],
    ) -> Result<(), Glm5RunnerError> {
        self.arena.ensure_slot(&mut self.dev, slot_id)?;
        let slot = slot_id as usize;
        if new_seq_len > self.arena.max_seq_len
            || kda_in.len() != self.arena.kda_layers.len()
            || dsa_in.len() != self.arena.dsa_layers.len()
        {
            return Err(Glm5RunnerError::InvalidSnapshot);
        }
        let d_idx = self.config.indexer().head_dim();
        let expected_tail = new_seq_len % KPOOL_SIZE;
        let expected_open_len = expected_tail * INDEXER_OPEN_ROW_FACTOR * d_idx;
        let expected_pooled_len = (new_seq_len / KPOOL_SIZE) * d_idx;
        for (kda, saved) in self.arena.kda_layers.iter().zip(kda_in.iter()) {
            if saved.conv_windows.len().checked_mul(4) != Some(kda.conv_slot_bytes)
                || saved.recurrent_state.len().checked_mul(4) != Some(kda.state_slot_bytes)
            {
                return Err(Glm5RunnerError::InvalidSnapshot);
            }
        }
        for (open_rows, pooled_keys, tail) in dsa_in {
            if *tail != expected_tail
                || open_rows.len() != expected_open_len
                || pooled_keys.len() != expected_pooled_len
            {
                return Err(Glm5RunnerError::InvalidSnapshot);
            }
        }
        for (kda, saved) in self.arena.kda_layers.iter().zip(kda_in.iter()) {
            f32_slice_to_le_bytes(saved.conv_windows, &mut self.scratch.host_stage);
            self.dev.copy_host_to_device(
                kda.conv_arena
                    .slice(slot * kda.conv_slot_bytes, kda.conv_slot_bytes)?,
                &self.scratch.host_stage,
            )?;
            f32_slice_to_le_bytes(saved.recurrent_state, &mut self.scratch.host_stage);
            self.dev.copy_host_to_device(
                kda.state_arena
                    .slice(slot * kda.state_slot_bytes, kda.state_slot_bytes)?,
                &self.scratch.host_stage,
            )?;
        }
        for (dsa, (open_rows, pooled_keys, _tail)) in
            self.arena.dsa_layers.iter().zip(dsa_in.iter())
        {
            let full_open = dsa
                .open_cache
                .slice(slot * dsa.open_slot_bytes, dsa.open_slot_bytes)?;
            self.dev.zero_device(full_open, StreamHandle::DEFAULT)?;
            if !open_rows.is_empty() {
                u16_slice_to_le_bytes(open_rows, &mut self.scratch.host_stage);
                self.dev.copy_host_to_device(
                    dsa.open_cache
                        .slice(slot * dsa.open_slot_bytes, open_rows.len() * 2)?,
                    &self.scratch.host_stage,
                )?;
            }
            if !pooled_keys.is_empty() {
                u16_slice_to_le_bytes(pooled_keys, &mut self.scratch.host_stage);
                self.dev.copy_host_to_device(
                    dsa.pooled_cache
                        .slice(slot * dsa.pooled_slot_bytes, pooled_keys.len() * 2)?,
                    &self.scratch.host_stage,
                )?;
            }
        }
        self.dev.synchronize(StreamHandle::DEFAULT)?;
        Ok(())
    }

    fn download_slot_full_state(
        &self,
        slot_id: u32,
        seq_len: usize,
        kda_out: &mut Vec<Glm5KdaPrefixState>,
        dsa_out: &mut Vec<(Box<[u16]>, Box<[u16]>, Box<[u16]>, usize)>,
    ) -> Result<(), Glm5RunnerError> {
        let mut compact_dsa = Vec::new();
        self.download_slot_compact_state(slot_id, seq_len, kda_out, &mut compact_dsa)?;

        let slot = slot_id as usize;
        let latent = self.config.mla().latent();
        let latent_elems = seq_len * latent;
        let mut tmp_bytes = Vec::new();
        dsa_out.clear();
        dsa_out.reserve(self.arena.dsa_layers.len());
        for (dsa, (open_rows, pooled_keys, tail)) in self.arena.dsa_layers.iter().zip(compact_dsa) {
            let mut latent_rows = vec![0_u16; latent_elems].into_boxed_slice();
            if latent_elems > 0 {
                let bytes = latent_elems * 2;
                tmp_bytes.resize(bytes, 0);
                self.dev.copy_device_to_host(
                    dsa.latent_cache
                        .slice(slot * dsa.latent_slot_bytes, bytes)?,
                    &mut tmp_bytes,
                )?;
                le_bytes_to_u16_slice(&tmp_bytes, &mut latent_rows)?;
            }
            dsa_out.push((latent_rows, open_rows, pooled_keys, tail));
        }
        Ok(())
    }

    fn upload_slot_full_state(
        &mut self,
        slot_id: u32,
        seq_len: usize,
        kda_in: &[Glm5TrunkKdaCompact<'_>],
        dsa_in: &[Glm5TrunkDsaFullUpload<'_>],
    ) -> Result<(), Glm5RunnerError> {
        let expected_latent_len = seq_len
            .checked_mul(self.config.mla().latent())
            .ok_or(CacheError::CapacityOverflow)?;
        if dsa_in.len() != self.arena.dsa_layers.len()
            || dsa_in
                .iter()
                .any(|d| d.latent_rows.len() != expected_latent_len)
        {
            return Err(Glm5RunnerError::InvalidSnapshot);
        }
        let compact_dsa: Vec<(&[u16], &[u16], usize)> = dsa_in
            .iter()
            .map(|d| (d.open_rows, d.pooled_keys, d.tail_count))
            .collect();
        self.upload_slot_compact_state(slot_id, seq_len, kda_in, &compact_dsa)?;

        let slot = slot_id as usize;
        for (dsa, saved) in self.arena.dsa_layers.iter().zip(dsa_in.iter()) {
            let full_latent = dsa
                .latent_cache
                .slice(slot * dsa.latent_slot_bytes, dsa.latent_slot_bytes)?;
            self.dev.zero_device(full_latent, StreamHandle::DEFAULT)?;
            if !saved.latent_rows.is_empty() {
                u16_slice_to_le_bytes(saved.latent_rows, &mut self.scratch.host_stage);
                self.dev.copy_host_to_device(
                    dsa.latent_cache
                        .slice(slot * dsa.latent_slot_bytes, saved.latent_rows.len() * 2)?,
                    &self.scratch.host_stage,
                )?;
            }
        }
        self.dev.synchronize(StreamHandle::DEFAULT)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::BTreeMap;
    use std::io::Cursor;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use fwe_core::attention::KvPrecision;
    use fwe_core::backend::{
        CompiledModule, DeviceAllocator, DeviceCapabilities, DeviceCodeCompiler, DeviceTarget,
        DeviceTransfer, DigestHook, HostBuffer, HostKind, Launch, MemoryTopology, ModuleHandle,
        SharedHostRegion,
    };
    use fwe_core::ggml_dot::{DotMatrix, DotWeight};
    use fwe_core::ggml_quant::QuantType;
    use fwe_core::glm5::{Glm5Config, Glm5FfnSpec, Glm5Spec, McHyperConnection};
    use fwe_core::glm5_ffn::{ExpertStack, Glm5Moe, Glm5Router, RoutedExperts, SwiGlu};
    use fwe_core::glm5_indexer::{IndexerSpec, IndexerWeights};
    use fwe_core::glm5_mla::{MlaSpec, MlaWeights};
    use fwe_core::ieee_glm5_ops::{
        ieee_gemv_f32_scaled, ieee_hc_coefficients, ieee_hc_collapse, ieee_hc_combine,
        ieee_hc_embed, ieee_hc_mean, ieee_moe_accumulate, ieee_rms_norm_unweighted,
        ieee_rms_norm_weighted, ieee_route_top_k, ieee_swiglu_clamp,
    };
    use fwe_core::ieee_int8_tile::{
        MoeActivationMode, MoeWeightLayout, mat_mul_q8_1_ieee_int8_tile, moe_gemv_q8_1_ieee_lane32,
    };
    use fwe_core::ieee_kda::{
        IEEE_KDA_CONV_HISTORY, IeeeKdaArena, IeeeKdaLayerParams, IeeeKdaProjectedInputs,
        IeeeKdaSpec, ieee_sigmoid_f32, ieee_silu_f32, lane32_dot_f32, lane32_sum_sq_f32,
        output_gate_ieee, output_norm_ieee,
    };
    use fwe_core::ieee_lane32::{
        ieee_add, ieee_exp_f32, ieee_fma, ieee_mul, ieee_rcp_f32, ieee_rsqrt_f32, ieee_sub,
        quantize_q8_1_row, vec_dot_ieee_lane32,
    };
    use fwe_core::ieee_mla_indexer::{
        DsaColumnSlot, ieee_indexer_cache_push_and_fold, ieee_indexer_k_norm,
        ieee_indexer_score_pools, ieee_indexer_topk_select, ieee_mla_attend,
        ieee_mla_latent_append_f16, ieee_mla_rms_norm_mul,
    };
    use fwe_core::kda::{KDA_L2_EPS, KdaSpec, KdaWeights};
    use fwe_core::quant::{Q8_0_BLOCK_BYTES, QK8_0, f16_to_f32, quantize_q8_0_block};
    use fwe_core::tensor::DeviceKind;

    use crate::glm5_ieee_ref::Glm5IeeeReferenceRunner;
    use crate::glm5_model::{
        Glm5FfnWeights, Glm5MatrixOps, Glm5MixerWeights, Glm5Runner, Glm5TrunkLayerWeights,
        Glm5WeightProvider, SequentialMatrixOps,
    };
    use crate::model::argmax_token;
    use crate::runner::ModelRunner;
    use crate::stage_digest::StageDigest;

    #[derive(Debug)]
    struct MockTarget;

    impl DeviceTarget for MockTarget {
        fn id(&self) -> &str {
            "mock-ieee-gpu"
        }

        fn lane_width(&self) -> u32 {
            32
        }

        fn shared_bytes(&self) -> usize {
            64 * 1024
        }

        fn unified_memory(&self) -> bool {
            false
        }
    }

    #[derive(Debug, Default)]
    struct MockCompiler;

    impl DeviceCodeCompiler for MockCompiler {
        fn targets(&self) -> Result<Vec<String>, BackendError> {
            Ok(vec!["mock-ieee-gpu".to_owned()])
        }

        fn compile(
            &self,
            unit: &KernelUnit,
            target: &str,
            _options: &CompileOptions,
        ) -> Result<CompiledModule, BackendError> {
            CompiledModule::new(unit.name(), target, unit.name().as_bytes().to_vec())
        }
    }

    /// Mock multiprocessor count of a 40-CU RDNA 3.5 APU (20 2-CU WGPs): `fill_ctas = 4 * 20 = 80`.
    const MOCK_MULTIPROCESSORS: u32 = 20;

    #[derive(Debug)]
    struct MockGpuDevice {
        target: MockTarget,
        caps: DeviceCapabilities,
        multiprocessors: u32,
        inject_mla_sel_overflow: bool,
        compiler: MockCompiler,
        next_addr: u64,
        allocs: BTreeMap<u64, Vec<u8>>,
        shared_bank: Option<(u64, Arc<Mutex<Vec<u8>>>)>,
        modules: Vec<String>,
        fns: Vec<String>,
        sync_count: AtomicU64,
        h2d_count: AtomicU64,
        d2h_count: AtomicU64,
        int8_tile_launches: u64,
        mmvq_launches: u64,
        gemv_k1_launches: u64,
        multi_gemv_launches: u64,
        multi_gemv_k1_launches: u64,
        moe_gemv_gate_up_launches: u64,
        moe_gate_up_swiglu_launches: u64,
        moe_down_accum_launches: u64,
        head_gemv_launches: u64,
        head_gemv_k1_launches: u64,
        head_int8_tile_launches: u64,
        moe_int8_tile_launches: u64,
        hc_combine_rms_norm_launches: u64,
        rms_norm_warp_launches: u64,
        quantize_two_launches: u64,
        gemv_f32_scaled_launches: u64,
        gemm_f32_scaled_tiled_launches: u64,
        kda_step_batch_q8_1_launches: u64,
        kda_prefill_prep_launches: u64,
        kda_prefill_recurrence_launches: u64,
        kda_prefill_out_q8_1_launches: u64,
        mla_scores_f32_launches: u64,
        mla_combine_q8_1_launches: u64,
        mla_attend_cta_q8_1_launches: u64,
        indexer_push_seq_launches: u64,
        fail_after_allocs: Option<usize>,
    }

    impl MockGpuDevice {
        fn new() -> Result<Self, BackendError> {
            Ok(Self {
                target: MockTarget,
                caps: DeviceCapabilities::new(
                    DeviceKind::Hip,
                    "Mock IEEE GPU",
                    MemoryTopology::Discrete,
                    16 * 1024 * 1024 * 1024,
                    500.0,
                    64 * 1024,
                    Vec::new(),
                    vec![QuantType::Q8_0],
                )?,
                multiprocessors: MOCK_MULTIPROCESSORS,
                inject_mla_sel_overflow: false,
                compiler: MockCompiler,
                next_addr: 0x1000_0000,
                allocs: BTreeMap::new(),
                shared_bank: None,
                modules: Vec::new(),
                fns: Vec::new(),
                sync_count: AtomicU64::new(0),
                h2d_count: AtomicU64::new(0),
                d2h_count: AtomicU64::new(0),
                int8_tile_launches: 0,
                mmvq_launches: 0,
                gemv_k1_launches: 0,
                multi_gemv_launches: 0,
                multi_gemv_k1_launches: 0,
                moe_gemv_gate_up_launches: 0,
                moe_gate_up_swiglu_launches: 0,
                moe_down_accum_launches: 0,
                head_gemv_launches: 0,
                head_gemv_k1_launches: 0,
                head_int8_tile_launches: 0,
                moe_int8_tile_launches: 0,
                hc_combine_rms_norm_launches: 0,
                rms_norm_warp_launches: 0,
                quantize_two_launches: 0,
                gemv_f32_scaled_launches: 0,
                gemm_f32_scaled_tiled_launches: 0,
                kda_step_batch_q8_1_launches: 0,
                kda_prefill_prep_launches: 0,
                kda_prefill_recurrence_launches: 0,
                kda_prefill_out_q8_1_launches: 0,
                mla_scores_f32_launches: 0,
                mla_combine_q8_1_launches: 0,
                mla_attend_cta_q8_1_launches: 0,
                indexer_push_seq_launches: 0,
                fail_after_allocs: None,
            })
        }

        fn reset_transfer_counters(&self) {
            self.h2d_count.store(0, Ordering::Relaxed);
            self.d2h_count.store(0, Ordering::Relaxed);
        }

        fn register_shared_bank(
            &mut self,
            buf: Arc<Mutex<Vec<u8>>>,
        ) -> Result<DevicePtr, BackendError> {
            let len = buf.lock().unwrap_or_else(|e| e.into_inner()).len();
            let base = self.next_addr;
            self.next_addr = base
                .saturating_add((len as u64).max(4096))
                .next_multiple_of(4096);
            self.shared_bank = Some((base, buf));
            DevicePtr::new_read_only(base, len)
        }

        fn read_bytes(&self, ptr: DevicePtr) -> Result<Vec<u8>, BackendError> {
            let addr = ptr.raw();
            let len = ptr.byte_len();
            if let Some((base, shared)) = &self.shared_bank {
                let guard = shared.lock().unwrap_or_else(|e| e.into_inner());
                let end = base.saturating_add(guard.len() as u64);
                if addr >= *base && addr.saturating_add(len as u64) <= end {
                    let off = (addr - *base) as usize;
                    return Ok(guard[off..off + len].to_vec());
                }
            }
            if let Some((&base, buf)) = self.allocs.range(..=addr).next_back() {
                let end = base.saturating_add(buf.len() as u64);
                if addr.saturating_add(len as u64) <= end {
                    let off = (addr - base) as usize;
                    return Ok(buf[off..off + len].to_vec());
                }
            }
            Err(BackendError::BufferBoundsExceeded {
                buffer_len: 0,
                offset: 0,
                len,
            })
        }

        fn write_bytes(&mut self, ptr: DevicePtr, data: &[u8]) -> Result<(), BackendError> {
            if ptr.is_read_only() {
                return Err(BackendError::InvalidCapability("read-only buffer write"));
            }
            let addr = ptr.raw();
            let len = data.len();
            if len > ptr.byte_len() {
                return Err(BackendError::BufferBoundsExceeded {
                    buffer_len: ptr.byte_len(),
                    offset: 0,
                    len,
                });
            }
            if let Some((&base, buf)) = self.allocs.range_mut(..=addr).next_back() {
                let end = base.saturating_add(buf.len() as u64);
                if addr.saturating_add(len as u64) <= end {
                    let off = (addr - base) as usize;
                    buf[off..off + len].copy_from_slice(data);
                    return Ok(());
                }
            }
            Err(BackendError::BufferBoundsExceeded {
                buffer_len: 0,
                offset: 0,
                len,
            })
        }

        fn read_f32(&self, ptr: DevicePtr, elems: usize) -> Result<Vec<f32>, BackendError> {
            let bytes = self.read_bytes(ptr.slice(0, elems * 4)?)?;
            let mut out = vec![0.0_f32; elems];
            for (o, c) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*c);
            }
            Ok(out)
        }

        fn write_f32(&mut self, ptr: DevicePtr, vals: &[f32]) -> Result<(), BackendError> {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.write_bytes(ptr, &bytes)
        }

        fn read_u32(&self, ptr: DevicePtr, elems: usize) -> Result<Vec<u32>, BackendError> {
            let bytes = self.read_bytes(ptr.slice(0, elems * 4)?)?;
            let mut out = vec![0_u32; elems];
            for (o, c) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *o = u32::from_le_bytes(*c);
            }
            Ok(out)
        }

        fn write_u32(&mut self, ptr: DevicePtr, vals: &[u32]) -> Result<(), BackendError> {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.write_bytes(ptr, &bytes)
        }

        fn read_u16(&self, ptr: DevicePtr, elems: usize) -> Result<Vec<u16>, BackendError> {
            let bytes = self.read_bytes(ptr.slice(0, elems * 2)?)?;
            let mut out = vec![0_u16; elems];
            for (o, c) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *o = u16::from_le_bytes(*c);
            }
            Ok(out)
        }

        fn write_u16(&mut self, ptr: DevicePtr, vals: &[u16]) -> Result<(), BackendError> {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.write_bytes(ptr, &bytes)
        }
    }

    fn arg_ptr(args: &[KernelArg], i: usize) -> Result<DevicePtr, BackendError> {
        match args.get(i) {
            Some(KernelArg::DevPtr(p)) => Ok(*p),
            _ => Err(BackendError::InvalidCapability("expected DevPtr arg")),
        }
    }
    fn arg_u32(args: &[KernelArg], i: usize) -> Result<u32, BackendError> {
        match args.get(i) {
            Some(KernelArg::U32(v)) => Ok(*v),
            _ => Err(BackendError::InvalidCapability("expected U32 arg")),
        }
    }
    fn arg_u64(args: &[KernelArg], i: usize) -> Result<u64, BackendError> {
        match args.get(i) {
            Some(KernelArg::U64(v)) => Ok(*v),
            _ => Err(BackendError::InvalidCapability("expected U64 arg")),
        }
    }
    fn arg_f32(args: &[KernelArg], i: usize) -> Result<f32, BackendError> {
        match args.get(i) {
            Some(KernelArg::F32(v)) => Ok(*v),
            _ => Err(BackendError::InvalidCapability("expected F32 arg")),
        }
    }

    fn parse_qtype_suffix(name: &str, prefix: &str, suffix: &str) -> Option<IeeeDotWeight> {
        let mid = name.strip_prefix(prefix)?.strip_suffix(suffix)?;
        match mid {
            "q8_0" => Some(IeeeDotWeight::Q8_0),
            "q2_k" => Some(IeeeDotWeight::Q2K),
            "q3_k" => Some(IeeeDotWeight::Q3K),
            "q4_k" => Some(IeeeDotWeight::Q4K),
            "q5_k" => Some(IeeeDotWeight::Q5K),
            "q6_k" => Some(IeeeDotWeight::Q6K),
            "iq2_xs" => Some(IeeeDotWeight::Iq2Xs),
            "iq3_xxs" => Some(IeeeDotWeight::Iq3Xxs),
            "iq4_xs" => Some(IeeeDotWeight::Iq4Xs),
            _ => None,
        }
    }

    impl DeviceAllocator for MockGpuDevice {
        fn alloc_device(&mut self, bytes: usize) -> Result<DevicePtr, BackendError> {
            if let Some(remaining) = self.fail_after_allocs.as_mut() {
                if *remaining == 0 {
                    return Err(BackendError::HardwareUnavailable("simulated device OOM"));
                }
                *remaining -= 1;
            }
            let base = self.next_addr;
            self.next_addr = base
                .saturating_add((bytes as u64).max(4096))
                .next_multiple_of(4096);
            self.allocs.insert(base, vec![0_u8; bytes]);
            DevicePtr::new(base, bytes)
        }

        fn alloc_host(
            &mut self,
            _bytes: usize,
            _kind: HostKind,
        ) -> Result<HostBuffer, BackendError> {
            Err(BackendError::InvalidCapability("alloc_host unused in mock"))
        }

        fn host_slice(&self, _buf: HostBuffer) -> Result<&[u8], BackendError> {
            Err(BackendError::InvalidCapability("host_slice unused in mock"))
        }

        fn host_slice_mut(&mut self, _buf: HostBuffer) -> Result<&mut [u8], BackendError> {
            Err(BackendError::InvalidCapability(
                "host_slice_mut unused in mock",
            ))
        }

        fn free_device(&mut self, ptr: DevicePtr) -> Result<(), BackendError> {
            self.allocs.remove(&ptr.raw());
            Ok(())
        }

        fn free_host(&mut self, _buf: HostBuffer) -> Result<(), BackendError> {
            Ok(())
        }

        fn register_host(&mut self, _region: SharedHostRegion) -> Result<DevicePtr, BackendError> {
            Err(BackendError::InvalidCapability(
                "MockGpuDevice uses register_shared_bank in safe Rust tests",
            ))
        }

        fn unregister_host(&mut self, _ptr: DevicePtr) -> Result<(), BackendError> {
            Ok(())
        }
    }

    impl DeviceTransfer for MockGpuDevice {
        fn copy_host_to_device(&mut self, dst: DevicePtr, src: &[u8]) -> Result<(), BackendError> {
            if src.len() != dst.byte_len() {
                return Err(BackendError::BufferBoundsExceeded {
                    buffer_len: dst.byte_len(),
                    offset: 0,
                    len: src.len(),
                });
            }
            self.h2d_count.fetch_add(1, Ordering::Relaxed);
            self.write_bytes(dst, src)
        }

        fn copy_device_to_host(&self, src: DevicePtr, dst: &mut [u8]) -> Result<(), BackendError> {
            let bytes = self.read_bytes(src)?;
            if bytes.len() != dst.len() {
                return Err(BackendError::BufferBoundsExceeded {
                    buffer_len: bytes.len(),
                    offset: 0,
                    len: dst.len(),
                });
            }
            self.d2h_count.fetch_add(1, Ordering::Relaxed);
            dst.copy_from_slice(&bytes);
            Ok(())
        }

        fn copy_device_to_device(
            &mut self,
            dst: DevicePtr,
            src: DevicePtr,
            bytes: usize,
            _stream: StreamHandle,
        ) -> Result<(), BackendError> {
            let data = self.read_bytes(src.slice(0, bytes)?)?;
            self.write_bytes(dst.slice(0, bytes)?, &data)
        }

        fn zero_device(
            &mut self,
            dst: DevicePtr,
            _stream: StreamHandle,
        ) -> Result<(), BackendError> {
            let zeros = vec![0_u8; dst.byte_len()];
            self.write_bytes(dst, &zeros)
        }
    }

    impl DigestHook for MockGpuDevice {
        fn readback_digest(&self, _ptr: DevicePtr, _bytes: usize) -> Result<u64, BackendError> {
            Ok(0)
        }
    }

    impl Launch for MockGpuDevice {
        fn load_module(&mut self, module: &CompiledModule) -> Result<ModuleHandle, BackendError> {
            let idx = self.modules.len();
            self.modules.push(module.unit_name().to_owned());
            Ok(ModuleHandle::new(idx))
        }

        fn function(
            &mut self,
            _module: ModuleHandle,
            name: &CStr,
        ) -> Result<FnHandle, BackendError> {
            let idx = self.fns.len();
            self.fns.push(name.to_string_lossy().into_owned());
            Ok(FnHandle::new(idx))
        }

        fn launch(
            &mut self,
            function: FnHandle,
            grid: [u32; 3],
            block: [u32; 3],
            _shared_mem_bytes: u32,
            args: &[KernelArg],
            _stream: StreamHandle,
        ) -> Result<(), BackendError> {
            let name = self
                .fns
                .get(function.index())
                .ok_or(BackendError::InvalidCapability("unknown fn handle"))?
                .clone();

            if name == "fwe_glm_quantize_q8_1" {
                let x_ptr = arg_ptr(args, 0)?;
                let y_ptr = arg_ptr(args, 1)?;
                let in_dim = arg_u32(args, 2)? as usize;
                let k = arg_u32(args, 3)? as usize;
                let x = self.read_f32(x_ptr, k * in_dim)?;
                let row_b = q8_1_row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                let mut y = vec![0_u8; k * row_b];
                for c in 0..k {
                    quantize_q8_1_row(
                        &x[c * in_dim..(c + 1) * in_dim],
                        &mut y[c * row_b..(c + 1) * row_b],
                    )
                    .map_err(|_| BackendError::InvalidCapability("quantize_q8_1_row"))?;
                }
                return self.write_bytes(y_ptr, &y);
            }

            if name == "fwe_glm_quantize_two_q8_1" {
                self.quantize_two_launches += 1;
                let x0_ptr = arg_ptr(args, 0)?;
                let y0_ptr = arg_ptr(args, 1)?;
                let dim0 = arg_u32(args, 2)? as usize;
                let x1_ptr = arg_ptr(args, 3)?;
                let y1_ptr = arg_ptr(args, 4)?;
                let dim1 = arg_u32(args, 5)? as usize;
                let k = arg_u32(args, 6)? as usize;
                assert_eq!(block, [32, WARPS_PER_BLOCK, 1]);
                assert_eq!(
                    grid,
                    [
                        ceil_div_u32((((dim0 + dim1) / 32) * k) as u32, WARPS_PER_BLOCK),
                        1,
                        1
                    ]
                );
                let x0 = self.read_f32(x0_ptr, k * dim0)?;
                let x1 = self.read_f32(x1_ptr, k * dim1)?;
                let rb0 = q8_1_row_bytes(dim0)
                    .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                let rb1 = q8_1_row_bytes(dim1)
                    .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                let mut y0 = vec![0_u8; k * rb0];
                let mut y1 = vec![0_u8; k * rb1];
                for c in 0..k {
                    quantize_q8_1_row(
                        &x0[c * dim0..(c + 1) * dim0],
                        &mut y0[c * rb0..(c + 1) * rb0],
                    )
                    .map_err(|_| BackendError::InvalidCapability("quantize_q8_1_row"))?;
                    quantize_q8_1_row(
                        &x1[c * dim1..(c + 1) * dim1],
                        &mut y1[c * rb1..(c + 1) * rb1],
                    )
                    .map_err(|_| BackendError::InvalidCapability("quantize_q8_1_row"))?;
                }
                self.write_bytes(y0_ptr, &y0)?;
                return self.write_bytes(y1_ptr, &y1);
            }

            if let Some(w) = parse_qtype_suffix(&name, "fwe_glm_multi_gemv_", "_k1") {
                self.mmvq_launches += 1;
                self.multi_gemv_launches += 1;
                self.multi_gemv_k1_launches += 1;
                let has_grid = matches!(w, IeeeDotWeight::Iq2Xs | IeeeDotWeight::Iq3Xxs);
                let off = usize::from(has_grid);
                let mut w_ptrs = [DevicePtr::new(0x1000, 4)?; MULTI_GEMV_MAX_MATS];
                let mut o_ptrs = [DevicePtr::new(0x1000, 4)?; MULTI_GEMV_MAX_MATS];
                let mut ends = [0usize; MULTI_GEMV_MAX_MATS];
                for m in 0..MULTI_GEMV_MAX_MATS {
                    w_ptrs[m] = arg_ptr(args, 3 * m)?;
                    o_ptrs[m] = arg_ptr(args, 3 * m + 1)?;
                    if o_ptrs[m].is_read_only() {
                        return Err(BackendError::InvalidCapability(
                            "multi_gemv_k1 output slot must be writable",
                        ));
                    }
                    ends[m] = arg_u32(args, 3 * m + 2)? as usize;
                }
                let y_ptr = arg_ptr(args, 18 + off)?;
                let n_mats = arg_u32(args, 19 + off)? as usize;
                let in_dim = arg_u32(args, 20 + off)? as usize;
                assert_eq!(block, [32, WARPS_PER_BLOCK, 1]);
                assert_eq!(
                    grid,
                    [
                        ceil_div_u32(
                            ends[n_mats - 1] as u32,
                            Glm5GpuExecutor::<MockGpuDevice>::k1_rows_per_cta(w)
                        ),
                        1,
                        1
                    ]
                );
                let row_w = w
                    .quant_type()
                    .row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("row_bytes"))?;
                let row_y = q8_1_row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                let yb = self.read_bytes(y_ptr.slice(0, row_y)?)?;
                let mut prev_end = 0usize;
                for m in 0..n_mats {
                    let out_dim = ends[m]
                        .checked_sub(prev_end)
                        .ok_or(BackendError::InvalidCapability("multi_gemv_k1 ends"))?;
                    prev_end = ends[m];
                    let wb = self.read_bytes(w_ptrs[m].slice(0, out_dim * row_w)?)?;
                    let mut out = vec![0.0_f32; out_dim];
                    for r in 0..out_dim {
                        out[r] = vec_dot_ieee_lane32(w, &wb[r * row_w..(r + 1) * row_w], &yb)
                            .map_err(|_| BackendError::InvalidCapability("vec_dot"))?;
                    }
                    self.write_f32(o_ptrs[m], &out)?;
                }
                return Ok(());
            }

            if let Some(w) = parse_qtype_suffix(&name, "fwe_glm_multi_gemv_", "_k_col") {
                self.mmvq_launches += 1;
                self.multi_gemv_launches += 1;
                let has_grid = matches!(w, IeeeDotWeight::Iq2Xs | IeeeDotWeight::Iq3Xxs);
                let off = usize::from(has_grid);
                let mut w_ptrs = [DevicePtr::new(0x1000, 4)?; MULTI_GEMV_MAX_MATS];
                let mut o_ptrs = [DevicePtr::new(0x1000, 4)?; MULTI_GEMV_MAX_MATS];
                let mut ends = [0usize; MULTI_GEMV_MAX_MATS];
                for m in 0..MULTI_GEMV_MAX_MATS {
                    w_ptrs[m] = arg_ptr(args, 3 * m)?;
                    o_ptrs[m] = arg_ptr(args, 3 * m + 1)?;
                    if o_ptrs[m].is_read_only() {
                        return Err(BackendError::InvalidCapability(
                            "multi_gemv output slot must be writable",
                        ));
                    }
                    ends[m] = arg_u32(args, 3 * m + 2)? as usize;
                }
                let y_ptr = arg_ptr(args, 18 + off)?;
                let n_mats = arg_u32(args, 19 + off)? as usize;
                let in_dim = arg_u32(args, 20 + off)? as usize;
                let k = arg_u32(args, 21 + off)? as usize;
                assert_eq!(block[0], 32);
                assert!(matches!(block[1], 1 | 2 | 4));
                assert_eq!(block[2], 1);
                assert_eq!(
                    grid,
                    [ceil_div_u32(ends[n_mats - 1] as u32, block[1]), 1, 1]
                );
                let row_w = w
                    .quant_type()
                    .row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("row_bytes"))?;
                let row_y = q8_1_row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                let yb = self.read_bytes(y_ptr.slice(0, k * row_y)?)?;
                let mut prev_end = 0usize;
                for m in 0..n_mats {
                    let out_dim = ends[m]
                        .checked_sub(prev_end)
                        .ok_or(BackendError::InvalidCapability("multi_gemv ends"))?;
                    prev_end = ends[m];
                    let wb = self.read_bytes(w_ptrs[m].slice(0, out_dim * row_w)?)?;
                    let mut out = vec![0.0_f32; k * out_dim];
                    for c in 0..k {
                        let y_row = &yb[c * row_y..(c + 1) * row_y];
                        for r in 0..out_dim {
                            out[c * out_dim + r] =
                                vec_dot_ieee_lane32(w, &wb[r * row_w..(r + 1) * row_w], y_row)
                                    .map_err(|_| BackendError::InvalidCapability("vec_dot"))?;
                        }
                    }
                    self.write_f32(o_ptrs[m], &out)?;
                }
                return Ok(());
            }

            if let Some(w) = parse_qtype_suffix(&name, "fwe_glm_gemv_", "_k1") {
                self.mmvq_launches += 1;
                self.gemv_k1_launches += 1;
                let has_grid = matches!(w, IeeeDotWeight::Iq2Xs | IeeeDotWeight::Iq3Xxs);
                let off = usize::from(has_grid);
                let w_ptr = arg_ptr(args, 0)?;
                let y_ptr = arg_ptr(args, 1 + off)?;
                let out_ptr = arg_ptr(args, 2 + off)?;
                let in_dim = arg_u32(args, 3 + off)? as usize;
                let out_dim = arg_u32(args, 4 + off)? as usize;
                assert_eq!(block, [32, WARPS_PER_BLOCK, 1]);
                assert_eq!(
                    grid,
                    [
                        ceil_div_u32(
                            out_dim as u32,
                            Glm5GpuExecutor::<MockGpuDevice>::k1_rows_per_cta(w)
                        ),
                        1,
                        1
                    ]
                );
                let row_w = w
                    .quant_type()
                    .row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("row_bytes"))?;
                let row_y = q8_1_row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                let wb = self.read_bytes(w_ptr.slice(0, out_dim * row_w)?)?;
                let yb = self.read_bytes(y_ptr.slice(0, row_y)?)?;
                let mut out = vec![0.0_f32; out_dim];
                for r in 0..out_dim {
                    out[r] = vec_dot_ieee_lane32(w, &wb[r * row_w..(r + 1) * row_w], &yb)
                        .map_err(|_| BackendError::InvalidCapability("vec_dot"))?;
                }
                return self.write_f32(out_ptr, &out);
            }

            if let Some(w) = parse_qtype_suffix(&name, "fwe_glm_gemv_", "_k_col") {
                self.mmvq_launches += 1;
                let has_grid = matches!(w, IeeeDotWeight::Iq2Xs | IeeeDotWeight::Iq3Xxs);
                let off = usize::from(has_grid);
                let w_ptr = arg_ptr(args, 0)?;
                let y_ptr = arg_ptr(args, 1 + off)?;
                let out_ptr = arg_ptr(args, 2 + off)?;
                let in_dim = arg_u32(args, 3 + off)? as usize;
                let out_dim = arg_u32(args, 4 + off)? as usize;
                let k = arg_u32(args, 5 + off)? as usize;
                assert_eq!(block[0], 32);
                assert!(matches!(block[1], 1 | 2 | 4));
                assert_eq!(block[2], 1);
                assert_eq!(grid, [ceil_div_u32(out_dim as u32, block[1]), 1, 1]);
                let row_w = w
                    .quant_type()
                    .row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("row_bytes"))?;
                let row_y = q8_1_row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                let wb = self.read_bytes(w_ptr.slice(0, out_dim * row_w)?)?;
                let yb = self.read_bytes(y_ptr.slice(0, k * row_y)?)?;
                let mut out = vec![0.0_f32; k * out_dim];
                for c in 0..k {
                    let y_row = &yb[c * row_y..(c + 1) * row_y];
                    for r in 0..out_dim {
                        out[c * out_dim + r] =
                            vec_dot_ieee_lane32(w, &wb[r * row_w..(r + 1) * row_w], y_row)
                                .map_err(|_| BackendError::InvalidCapability("vec_dot"))?;
                    }
                }
                return self.write_f32(out_ptr, &out);
            }

            if let Some(w) = parse_qtype_suffix(&name, "fwe_glm_int8_tile_", "") {
                self.int8_tile_launches += 1;
                let has_grid = matches!(w, IeeeDotWeight::Iq2Xs | IeeeDotWeight::Iq3Xxs);
                let off = usize::from(has_grid);
                let w_ptr = arg_ptr(args, 0)?;
                let y_ptr = arg_ptr(args, 1 + off)?;
                let out_ptr = arg_ptr(args, 2 + off)?;
                let in_dim = arg_u32(args, 3 + off)? as usize;
                let out_dim = arg_u32(args, 4 + off)? as usize;
                let n_cols = arg_u32(args, 5 + off)? as usize;
                assert_eq!(block, [32, 8, 1]);
                assert_eq!(
                    grid,
                    [
                        ceil_div_u32(out_dim as u32, 64),
                        ceil_div_u32(n_cols as u32, 64),
                        1
                    ]
                );
                let row_w = w
                    .quant_type()
                    .row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("row_bytes"))?;
                let row_y = q8_1_row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                let wb = self.read_bytes(w_ptr.slice(0, out_dim * row_w)?)?;
                let yb = self.read_bytes(y_ptr.slice(0, n_cols * row_y)?)?;
                let mut out = vec![0.0_f32; n_cols * out_dim];
                mat_mul_q8_1_ieee_int8_tile(w, &wb, &yb, in_dim, out_dim, n_cols, &mut out)
                    .map_err(|_| BackendError::InvalidCapability("int8_tile"))?;
                return self.write_f32(out_ptr, &out);
            }

            if let Some(w) = parse_qtype_suffix(&name, "fwe_glm_moe_gemv_gate_up_", "") {
                self.mmvq_launches += 1;
                self.moe_gemv_gate_up_launches += 1;
                let has_grid = matches!(w, IeeeDotWeight::Iq2Xs | IeeeDotWeight::Iq3Xxs);
                let off = usize::from(has_grid);
                let g_ptr = arg_ptr(args, 0)?;
                let u_ptr = arg_ptr(args, 1)?;
                let slots_ptr = arg_ptr(args, 2 + off)?;
                let y_ptr = arg_ptr(args, 3 + off)?;
                let g_out_ptr = arg_ptr(args, 4 + off)?;
                let u_out_ptr = arg_ptr(args, 5 + off)?;
                let g_stride = arg_u64(args, 6 + off)? as usize;
                let u_stride = arg_u64(args, 7 + off)? as usize;
                let in_dim = arg_u32(args, 8 + off)? as usize;
                let out_dim = arg_u32(args, 9 + off)? as usize;
                let n_cols = arg_u32(args, 10 + off)? as usize;
                let top_k = arg_u32(args, 11 + off)? as usize;
                let slots = self.read_u32(slots_ptr, n_cols * top_k)?;
                let max_slot = slots.iter().copied().max().unwrap_or(0) as usize;
                let n_slots = max_slot + 1;
                let row_w = w
                    .quant_type()
                    .row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("row_bytes"))?;
                let mat_bytes = out_dim * row_w;
                let row_y = q8_1_row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                let yb = self.read_bytes(y_ptr.slice(0, n_cols * row_y)?)?;

                let mut gb = self.read_bytes(g_ptr.slice(0, max_slot * g_stride + mat_bytes)?)?;
                if gb.len() < n_slots * g_stride {
                    gb.resize(n_slots * g_stride, 0);
                }
                let g_layout =
                    MoeWeightLayout::bank_slots(w, in_dim, out_dim, g_stride, 0, n_slots)
                        .map_err(|_| BackendError::InvalidCapability("MoeWeightLayout"))?;
                let mut g_out = vec![0.0_f32; n_cols * top_k * out_dim];
                moe_gemv_q8_1_ieee_lane32(
                    g_layout,
                    &gb,
                    &slots,
                    &yb,
                    n_cols,
                    top_k,
                    MoeActivationMode::SharedPerColumn,
                    &mut g_out,
                )
                .map_err(|_| BackendError::InvalidCapability("moe_gemv_gate"))?;
                self.write_f32(g_out_ptr, &g_out)?;

                let mut ub = self.read_bytes(u_ptr.slice(0, max_slot * u_stride + mat_bytes)?)?;
                if ub.len() < n_slots * u_stride {
                    ub.resize(n_slots * u_stride, 0);
                }
                let u_layout =
                    MoeWeightLayout::bank_slots(w, in_dim, out_dim, u_stride, 0, n_slots)
                        .map_err(|_| BackendError::InvalidCapability("MoeWeightLayout"))?;
                let mut u_out = vec![0.0_f32; n_cols * top_k * out_dim];
                moe_gemv_q8_1_ieee_lane32(
                    u_layout,
                    &ub,
                    &slots,
                    &yb,
                    n_cols,
                    top_k,
                    MoeActivationMode::SharedPerColumn,
                    &mut u_out,
                )
                .map_err(|_| BackendError::InvalidCapability("moe_gemv_up"))?;
                return self.write_f32(u_out_ptr, &u_out);
            }

            if let Some(w) = parse_qtype_suffix(&name, "fwe_glm_moe_gate_up_swiglu_q8_1_", "") {
                self.mmvq_launches += 1;
                self.moe_gate_up_swiglu_launches += 1;
                let has_grid = matches!(w, IeeeDotWeight::Iq2Xs | IeeeDotWeight::Iq3Xxs);
                let off = usize::from(has_grid);
                let g_ptr = arg_ptr(args, 0)?;
                let u_ptr = arg_ptr(args, 1)?;
                let slots_ptr = arg_ptr(args, 2 + off)?;
                let y_in_ptr = arg_ptr(args, 3 + off)?;
                let y_out_ptr = arg_ptr(args, 4 + off)?;
                let g_stride = arg_u64(args, 5 + off)? as usize;
                let u_stride = arg_u64(args, 6 + off)? as usize;
                let in_dim = arg_u32(args, 7 + off)? as usize;
                let out_dim = arg_u32(args, 8 + off)? as usize;
                let n_cols = arg_u32(args, 9 + off)? as usize;
                let top_k = arg_u32(args, 10 + off)? as usize;
                let limit = arg_f32(args, 11 + off)?;
                assert_eq!(block, [32, 16, 1]);
                assert_eq!(grid, [(out_dim / 32) as u32, (n_cols * top_k) as u32, 1]);
                let in_start = y_in_ptr.raw();
                let in_end = in_start.saturating_add(y_in_ptr.byte_len() as u64);
                let out_start = y_out_ptr.raw();
                let out_end = out_start.saturating_add(y_out_ptr.byte_len() as u64);
                if in_start < out_end && out_start < in_end {
                    return Err(BackendError::InvalidCapability(
                        "moe_gate_up_swiglu_q8_1 input and output Q8_1 buffers must not alias",
                    ));
                }
                let slots = self.read_u32(slots_ptr, n_cols * top_k)?;
                let max_slot = slots.iter().copied().max().unwrap_or(0) as usize;
                let n_slots = max_slot + 1;
                let row_w = w
                    .quant_type()
                    .row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("row_bytes"))?;
                let mat_bytes = out_dim * row_w;
                let row_y = q8_1_row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                let yb = self.read_bytes(y_in_ptr.slice(0, n_cols * row_y)?)?;

                let mut gb = self.read_bytes(g_ptr.slice(0, max_slot * g_stride + mat_bytes)?)?;
                if gb.len() < n_slots * g_stride {
                    gb.resize(n_slots * g_stride, 0);
                }
                let g_layout =
                    MoeWeightLayout::bank_slots(w, in_dim, out_dim, g_stride, 0, n_slots)
                        .map_err(|_| BackendError::InvalidCapability("MoeWeightLayout"))?;
                let mut g_out = vec![0.0_f32; n_cols * top_k * out_dim];
                moe_gemv_q8_1_ieee_lane32(
                    g_layout,
                    &gb,
                    &slots,
                    &yb,
                    n_cols,
                    top_k,
                    MoeActivationMode::SharedPerColumn,
                    &mut g_out,
                )
                .map_err(|_| BackendError::InvalidCapability("moe_gate_up_swiglu_gate"))?;

                let mut ub = self.read_bytes(u_ptr.slice(0, max_slot * u_stride + mat_bytes)?)?;
                if ub.len() < n_slots * u_stride {
                    ub.resize(n_slots * u_stride, 0);
                }
                let u_layout =
                    MoeWeightLayout::bank_slots(w, in_dim, out_dim, u_stride, 0, n_slots)
                        .map_err(|_| BackendError::InvalidCapability("MoeWeightLayout"))?;
                let mut u_out = vec![0.0_f32; n_cols * top_k * out_dim];
                moe_gemv_q8_1_ieee_lane32(
                    u_layout,
                    &ub,
                    &slots,
                    &yb,
                    n_cols,
                    top_k,
                    MoeActivationMode::SharedPerColumn,
                    &mut u_out,
                )
                .map_err(|_| BackendError::InvalidCapability("moe_gate_up_swiglu_up"))?;

                let row_y_out = q8_1_row_bytes(out_dim)
                    .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                let n_pairs = n_cols * top_k;
                let mut y_out = vec![0_u8; n_pairs * row_y_out];
                let mut act = vec![0.0_f32; out_dim];
                for p in 0..n_pairs {
                    ieee_swiglu_clamp(
                        &g_out[p * out_dim..(p + 1) * out_dim],
                        &u_out[p * out_dim..(p + 1) * out_dim],
                        limit,
                        &mut act,
                    )
                    .map_err(|_| BackendError::InvalidCapability("swiglu"))?;
                    quantize_q8_1_row(&act, &mut y_out[p * row_y_out..(p + 1) * row_y_out])
                        .map_err(|_| BackendError::InvalidCapability("quantize_q8_1_row"))?;
                }
                return self.write_bytes(y_out_ptr, &y_out);
            }

            if let Some(w) = parse_qtype_suffix(&name, "fwe_glm_moe_down_accum_", "") {
                self.mmvq_launches += 1;
                self.moe_down_accum_launches += 1;
                let has_grid = matches!(w, IeeeDotWeight::Iq2Xs | IeeeDotWeight::Iq3Xxs);
                let off = usize::from(has_grid);
                let w_ptr = arg_ptr(args, 0)?;
                let slots_ptr = arg_ptr(args, 1 + off)?;
                let rw_ptr = arg_ptr(args, 2 + off)?;
                let y_pair_ptr = arg_ptr(args, 3 + off)?;
                let shared_ptr = arg_ptr(args, 4 + off)?;
                let out_ptr = arg_ptr(args, 5 + off)?;
                let stride = arg_u64(args, 6 + off)? as usize;
                let in_dim = arg_u32(args, 7 + off)? as usize;
                let out_dim = arg_u32(args, 8 + off)? as usize;
                let n_cols = arg_u32(args, 9 + off)? as usize;
                let top_k = arg_u32(args, 10 + off)? as usize;
                let has_shared = arg_u32(args, 11 + off)? != 0;
                assert_eq!(block, [32, WARPS_PER_BLOCK, 1]);
                assert_eq!(grid, [ceil_div_u32(out_dim as u32, 8), n_cols as u32, 1]);
                let slots = self.read_u32(slots_ptr, n_cols * top_k)?;
                let rw = self.read_f32(rw_ptr, n_cols * top_k)?;
                let shared = if has_shared {
                    self.read_f32(shared_ptr, n_cols * out_dim)?
                } else {
                    Vec::new()
                };
                let max_slot = slots.iter().copied().max().unwrap_or(0) as usize;
                let n_slots = max_slot + 1;
                let row_w = w
                    .quant_type()
                    .row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("row_bytes"))?;
                let mat_bytes = out_dim * row_w;
                let mut wb = self.read_bytes(w_ptr.slice(0, max_slot * stride + mat_bytes)?)?;
                if wb.len() < n_slots * stride {
                    wb.resize(n_slots * stride, 0);
                }
                let row_y = q8_1_row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                let yb = self.read_bytes(y_pair_ptr.slice(0, n_cols * top_k * row_y)?)?;
                let layout = MoeWeightLayout::bank_slots(w, in_dim, out_dim, stride, 0, n_slots)
                    .map_err(|_| BackendError::InvalidCapability("MoeWeightLayout"))?;
                let mut expert_outs = vec![0.0_f32; n_cols * top_k * out_dim];
                moe_gemv_q8_1_ieee_lane32(
                    layout,
                    &wb,
                    &slots,
                    &yb,
                    n_cols,
                    top_k,
                    MoeActivationMode::PerRoutedSlot,
                    &mut expert_outs,
                )
                .map_err(|_| BackendError::InvalidCapability("moe_down_accum"))?;
                let mut out = vec![0.0_f32; n_cols * out_dim];
                for c in 0..n_cols {
                    let sh = if has_shared {
                        Some(&shared[c * out_dim..(c + 1) * out_dim])
                    } else {
                        None
                    };
                    ieee_moe_accumulate(
                        &expert_outs[c * top_k * out_dim..(c + 1) * top_k * out_dim],
                        &rw[c * top_k..(c + 1) * top_k],
                        sh,
                        out_dim,
                        &mut out[c * out_dim..(c + 1) * out_dim],
                    )
                    .map_err(|_| BackendError::InvalidCapability("moe_down_accum_sum"))?;
                }
                return self.write_f32(out_ptr, &out);
            }

            if let Some(w) = parse_qtype_suffix(&name, "fwe_glm_head_gemv_", "_k1") {
                self.mmvq_launches += 1;
                self.head_gemv_launches += 1;
                self.head_gemv_k1_launches += 1;
                let has_grid = matches!(w, IeeeDotWeight::Iq2Xs | IeeeDotWeight::Iq3Xxs);
                let off = usize::from(has_grid);
                let w_ptr = arg_ptr(args, 0)?;
                let y_ptr = arg_ptr(args, 1 + off)?;
                let out_ptr = arg_ptr(args, 2 + off)?;
                let stride = arg_u64(args, 3 + off)? as usize;
                let in_dim = arg_u32(args, 4 + off)? as usize;
                let out_dim = arg_u32(args, 5 + off)? as usize;
                let n_heads = arg_u32(args, 6 + off)? as usize;
                assert_eq!(block, [32, WARPS_PER_BLOCK, 1]);
                assert_eq!(grid, [ceil_div_u32(out_dim as u32, 16), n_heads as u32, 1]);
                let row_w = w
                    .quant_type()
                    .row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("row_bytes"))?;
                let mat_bytes = out_dim * row_w;
                let row_y = q8_1_row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                let yb = self.read_bytes(y_ptr.slice(0, n_heads * row_y)?)?;
                let mut out = vec![0.0_f32; n_heads * out_dim];
                for h in 0..n_heads {
                    let wb = self.read_bytes(w_ptr.slice(h * stride, mat_bytes)?)?;
                    let y_row = &yb[h * row_y..(h + 1) * row_y];
                    for r in 0..out_dim {
                        out[h * out_dim + r] =
                            vec_dot_ieee_lane32(w, &wb[r * row_w..(r + 1) * row_w], y_row)
                                .map_err(|_| BackendError::InvalidCapability("head_gemv_k1"))?;
                    }
                }
                return self.write_f32(out_ptr, &out);
            }

            if let Some(w) = parse_qtype_suffix(&name, "fwe_glm_head_gemv_", "") {
                self.mmvq_launches += 1;
                self.head_gemv_launches += 1;
                let has_grid = matches!(w, IeeeDotWeight::Iq2Xs | IeeeDotWeight::Iq3Xxs);
                let off = usize::from(has_grid);
                let w_ptr = arg_ptr(args, 0)?;
                let y_ptr = arg_ptr(args, 1 + off)?;
                let out_ptr = arg_ptr(args, 2 + off)?;
                let stride = arg_u64(args, 3 + off)? as usize;
                let in_dim = arg_u32(args, 4 + off)? as usize;
                let out_dim = arg_u32(args, 5 + off)? as usize;
                let n_cols = arg_u32(args, 6 + off)? as usize;
                let n_heads = arg_u32(args, 7 + off)? as usize;
                assert_eq!(block, [32, WARPS_PER_BLOCK, 1]);
                assert_eq!(
                    grid,
                    [
                        ceil_div_u32(out_dim as u32, WARPS_PER_BLOCK),
                        n_heads as u32,
                        1
                    ]
                );
                let row_w = w
                    .quant_type()
                    .row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("row_bytes"))?;
                let mat_bytes = out_dim * row_w;
                let row_y = q8_1_row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                let yb = self.read_bytes(y_ptr.slice(0, n_cols * n_heads * row_y)?)?;
                let mut out = vec![0.0_f32; n_cols * n_heads * out_dim];
                for h in 0..n_heads {
                    let wb = self.read_bytes(w_ptr.slice(h * stride, mat_bytes)?)?;
                    for c in 0..n_cols {
                        let pair = c * n_heads + h;
                        let y_row = &yb[pair * row_y..(pair + 1) * row_y];
                        for r in 0..out_dim {
                            out[pair * out_dim + r] =
                                vec_dot_ieee_lane32(w, &wb[r * row_w..(r + 1) * row_w], y_row)
                                    .map_err(|_| BackendError::InvalidCapability("head_gemv"))?;
                        }
                    }
                }
                return self.write_f32(out_ptr, &out);
            }

            if let Some(w) = parse_qtype_suffix(&name, "fwe_glm_head_int8_tile_", "") {
                self.int8_tile_launches += 1;
                self.head_int8_tile_launches += 1;
                let has_grid = matches!(w, IeeeDotWeight::Iq2Xs | IeeeDotWeight::Iq3Xxs);
                let off = usize::from(has_grid);
                let w_ptr = arg_ptr(args, 0)?;
                let y_ptr = arg_ptr(args, 1 + off)?;
                let out_ptr = arg_ptr(args, 2 + off)?;
                let stride = arg_u64(args, 3 + off)? as usize;
                let in_dim = arg_u32(args, 4 + off)? as usize;
                let out_dim = arg_u32(args, 5 + off)? as usize;
                let n_cols = arg_u32(args, 6 + off)? as usize;
                let n_heads = arg_u32(args, 7 + off)? as usize;
                assert_eq!(block, [32, 8, 1]);
                assert_eq!(
                    grid,
                    [
                        ceil_div_u32(out_dim as u32, 64),
                        ceil_div_u32(n_cols as u32, 64),
                        n_heads as u32
                    ]
                );
                let row_w = w
                    .quant_type()
                    .row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("row_bytes"))?;
                let mat_bytes = out_dim * row_w;
                let row_y = q8_1_row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                let yb = self.read_bytes(y_ptr.slice(0, n_cols * n_heads * row_y)?)?;
                let mut out = vec![0.0_f32; n_cols * n_heads * out_dim];
                for h in 0..n_heads {
                    let wb = self.read_bytes(w_ptr.slice(h * stride, mat_bytes)?)?;
                    for c in 0..n_cols {
                        let pair = c * n_heads + h;
                        mat_mul_q8_1_ieee_int8_tile(
                            w,
                            &wb,
                            &yb[pair * row_y..(pair + 1) * row_y],
                            in_dim,
                            out_dim,
                            1,
                            &mut out[pair * out_dim..(pair + 1) * out_dim],
                        )
                        .map_err(|_| BackendError::InvalidCapability("head_int8_tile"))?;
                    }
                }
                return self.write_f32(out_ptr, &out);
            }

            if let Some(w) = parse_qtype_suffix(&name, "fwe_glm_moe_int8_tile_", "") {
                self.int8_tile_launches += 1;
                self.moe_int8_tile_launches += 1;
                let has_grid = matches!(w, IeeeDotWeight::Iq2Xs | IeeeDotWeight::Iq3Xxs);
                let off = usize::from(has_grid);
                let w_ptr = arg_ptr(args, 0)?;
                let y_ptr = arg_ptr(args, 1 + off)?;
                let bp_ptr = arg_ptr(args, 2 + off)?;
                let te_ptr = arg_ptr(args, 3 + off)?;
                let ts_ptr = arg_ptr(args, 4 + off)?;
                let tc_ptr = arg_ptr(args, 5 + off)?;
                let tt_ptr = arg_ptr(args, 6 + off)?;
                let out_ptr = arg_ptr(args, 7 + off)?;
                let stride = arg_u64(args, 8 + off)? as usize;
                let in_dim = arg_u32(args, 9 + off)? as usize;
                let out_dim = arg_u32(args, 10 + off)? as usize;
                let top_k = arg_u32(args, 11 + off)? as usize;
                let act_per_slot = arg_u32(args, 12 + off)?;
                assert_eq!(block, [32, 8, 1]);
                assert_eq!(grid[0], ceil_div_u32(out_dim as u32, 64));
                let n_pairs = bp_ptr.byte_len() / 4;
                let bucket_pairs = self.read_u32(bp_ptr, n_pairs)?;
                let total_tiles = self.read_u32(tt_ptr, 1)?[0] as usize;
                let tile_expert = self.read_u32(te_ptr, total_tiles)?;
                let tile_start = self.read_u32(ts_ptr, total_tiles)?;
                let tile_count = self.read_u32(tc_ptr, total_tiles)?;
                let row_w = w
                    .quant_type()
                    .row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("row_bytes"))?;
                let mat_bytes = out_dim * row_w;
                let row_y = q8_1_row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                let act_rows = if act_per_slot == 0 {
                    n_pairs / top_k
                } else {
                    n_pairs
                };
                let yb = self.read_bytes(y_ptr.slice(0, act_rows * row_y)?)?;
                let mut out = vec![0.0_f32; n_pairs * out_dim];
                for t in 0..total_tiles {
                    let exp = tile_expert[t] as usize;
                    let start = tile_start[t] as usize;
                    let count = tile_count[t] as usize;
                    let wb = self.read_bytes(w_ptr.slice(exp * stride, mat_bytes)?)?;
                    for j in 0..count {
                        let pair = bucket_pairs[start + j] as usize;
                        let act_row = if act_per_slot == 0 {
                            pair / top_k
                        } else {
                            pair
                        };
                        mat_mul_q8_1_ieee_int8_tile(
                            w,
                            &wb,
                            &yb[act_row * row_y..(act_row + 1) * row_y],
                            in_dim,
                            out_dim,
                            1,
                            &mut out[pair * out_dim..(pair + 1) * out_dim],
                        )
                        .map_err(|_| BackendError::InvalidCapability("moe_int8_tile"))?;
                    }
                }
                return self.write_f32(out_ptr, &out);
            }

            if let Some(w) = parse_qtype_suffix(&name, "fwe_glm_moe_gemv_", "") {
                let has_grid = matches!(w, IeeeDotWeight::Iq2Xs | IeeeDotWeight::Iq3Xxs);
                let off = usize::from(has_grid);
                let w_ptr = arg_ptr(args, 0)?;
                let slots_ptr = arg_ptr(args, 1 + off)?;
                let y_ptr = arg_ptr(args, 2 + off)?;
                let out_ptr = arg_ptr(args, 3 + off)?;
                let stride = arg_u64(args, 4 + off)? as usize;
                let in_dim = arg_u32(args, 5 + off)? as usize;
                let out_dim = arg_u32(args, 6 + off)? as usize;
                let n_cols = arg_u32(args, 7 + off)? as usize;
                let top_k = arg_u32(args, 8 + off)? as usize;
                let act_per_slot = arg_u32(args, 9 + off)?;
                let slots = self.read_u32(slots_ptr, n_cols * top_k)?;
                let max_slot = slots.iter().copied().max().unwrap_or(0) as usize;
                let n_slots = max_slot + 1;
                let row_w = w
                    .quant_type()
                    .row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("row_bytes"))?;
                let mat_bytes = out_dim * row_w;
                let needed_w_bytes = max_slot * stride + mat_bytes;
                let mut wb = self.read_bytes(w_ptr.slice(0, needed_w_bytes)?)?;
                if wb.len() < n_slots * stride {
                    wb.resize(n_slots * stride, 0);
                }
                let row_y = q8_1_row_bytes(in_dim)
                    .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                let act_rows = if act_per_slot == 0 {
                    n_cols
                } else {
                    n_cols * top_k
                };
                let yb = self.read_bytes(y_ptr.slice(0, act_rows * row_y)?)?;
                let layout = MoeWeightLayout::bank_slots(w, in_dim, out_dim, stride, 0, n_slots)
                    .map_err(|_| BackendError::InvalidCapability("MoeWeightLayout"))?;
                let mode = if act_per_slot == 0 {
                    MoeActivationMode::SharedPerColumn
                } else {
                    MoeActivationMode::PerRoutedSlot
                };
                let mut out = vec![0.0_f32; n_cols * top_k * out_dim];
                moe_gemv_q8_1_ieee_lane32(layout, &wb, &slots, &yb, n_cols, top_k, mode, &mut out)
                    .map_err(|_| BackendError::InvalidCapability("moe_gemv"))?;
                return self.write_f32(out_ptr, &out);
            }

            match name.as_str() {
                "fwe_glm_rms_norm_q8_1" | "fwe_glm_rms_norm_q8_1_warp" => {
                    let is_warp = name == "fwe_glm_rms_norm_q8_1_warp";
                    let x_ptr = arg_ptr(args, 0)?;
                    let w_ptr = arg_ptr(args, 1)?;
                    let normed_ptr = arg_ptr(args, 2)?;
                    let y_ptr = arg_ptr(args, 3)?;
                    let n = arg_u32(args, 4)? as usize;
                    let n_rows = arg_u32(args, 5)? as usize;
                    let eps = arg_f32(args, 6)?;
                    let has_weight = arg_u32(args, 7)? != 0;
                    let write_normed = arg_u32(args, 8)? != 0;
                    if is_warp {
                        self.rms_norm_warp_launches += 1;
                        assert_eq!(block, [32, WARPS_PER_BLOCK, 1]);
                        assert_eq!(grid, [ceil_div_u32(n_rows as u32, WARPS_PER_BLOCK), 1, 1]);
                    } else {
                        assert_eq!(block, [32, 8, 1]);
                        assert_eq!(grid, [n_rows as u32, 1, 1]);
                    }
                    if normed_ptr.is_read_only() {
                        return Err(BackendError::InvalidCapability(
                            "rms_norm_q8_1 normed_out must be writable even when write_normed == 0",
                        ));
                    }
                    let x = self.read_f32(x_ptr, n_rows * n)?;
                    let w = if has_weight {
                        self.read_f32(w_ptr, n)?
                    } else {
                        Vec::new()
                    };
                    let mut normed = vec![0.0_f32; n_rows * n];
                    let row_b = q8_1_row_bytes(n)
                        .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                    let mut y = vec![0_u8; n_rows * row_b];
                    for r in 0..n_rows {
                        if has_weight {
                            ieee_rms_norm_weighted(
                                &x[r * n..(r + 1) * n],
                                &w,
                                eps,
                                &mut normed[r * n..(r + 1) * n],
                            )
                            .map_err(|_| BackendError::InvalidCapability("rms_norm_w"))?;
                        } else {
                            ieee_rms_norm_unweighted(
                                &x[r * n..(r + 1) * n],
                                eps,
                                &mut normed[r * n..(r + 1) * n],
                            )
                            .map_err(|_| BackendError::InvalidCapability("rms_norm"))?;
                        }
                        quantize_q8_1_row(
                            &normed[r * n..(r + 1) * n],
                            &mut y[r * row_b..(r + 1) * row_b],
                        )
                        .map_err(|_| BackendError::InvalidCapability("quantize_q8_1_row"))?;
                    }
                    if write_normed {
                        self.write_f32(normed_ptr, &normed)?;
                    }
                    self.write_bytes(y_ptr, &y)
                }
                "fwe_glm_hc_pre_norm_q8_1" => {
                    let s_ptr = arg_ptr(args, 0)?;
                    let m_ptr = arg_ptr(args, 1)?;
                    let sc_ptr = arg_ptr(args, 2)?;
                    let b_ptr = arg_ptr(args, 3)?;
                    let nw_ptr = arg_ptr(args, 4)?;
                    let post_ptr = arg_ptr(args, 5)?;
                    let comb_ptr = arg_ptr(args, 6)?;
                    let normed_ptr = arg_ptr(args, 7)?;
                    let y_ptr = arg_ptr(args, 8)?;
                    let hidden = arg_u32(args, 9)? as usize;
                    let cols = arg_u32(args, 10)? as usize;
                    let hc_eps = arg_f32(args, 11)?;
                    let iters = arg_u32(args, 12)?;
                    let rms_eps = arg_f32(args, 13)?;
                    let streams = self.read_f32(s_ptr, cols * hidden * HC_STREAMS)?;
                    let mixes = self.read_f32(m_ptr, cols * HC_MIX)?;
                    let scale: [f32; 3] = self
                        .read_f32(sc_ptr, 3)?
                        .try_into()
                        .map_err(|_| BackendError::InvalidCapability("scale len"))?;
                    let base: [f32; HC_MIX] = self
                        .read_f32(b_ptr, HC_MIX)?
                        .try_into()
                        .map_err(|_| BackendError::InvalidCapability("base len"))?;
                    let nw = self.read_f32(nw_ptr, hidden)?;
                    let mut post = vec![0.0_f32; cols * HC_STREAMS];
                    let mut comb = vec![0.0_f32; cols * HC_STREAMS * HC_STREAMS];
                    let mut collapsed = vec![0.0_f32; hidden];
                    let mut normed = vec![0.0_f32; cols * hidden];
                    let row_b = q8_1_row_bytes(hidden)
                        .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                    let mut y = vec![0_u8; cols * row_b];
                    for c in 0..cols {
                        let m: [f32; HC_MIX] = mixes[c * HC_MIX..(c + 1) * HC_MIX]
                            .try_into()
                            .map_err(|_| BackendError::InvalidCapability("mix len"))?;
                        let coeffs = ieee_hc_coefficients(&m, &scale, &base, hc_eps, iters)
                            .map_err(|_| BackendError::InvalidCapability("hc_coeffs"))?;
                        post[c * HC_STREAMS..(c + 1) * HC_STREAMS].copy_from_slice(coeffs.post());
                        for i in 0..HC_STREAMS {
                            comb[c * HC_STREAMS * HC_STREAMS + i * HC_STREAMS
                                ..c * HC_STREAMS * HC_STREAMS + (i + 1) * HC_STREAMS]
                                .copy_from_slice(&coeffs.comb()[i]);
                        }
                        ieee_hc_collapse(
                            &streams[c * hidden * HC_STREAMS..(c + 1) * hidden * HC_STREAMS],
                            coeffs.pre(),
                            &mut collapsed,
                        )
                        .map_err(|_| BackendError::InvalidCapability("hc_collapse"))?;
                        ieee_rms_norm_weighted(
                            &collapsed,
                            &nw,
                            rms_eps,
                            &mut normed[c * hidden..(c + 1) * hidden],
                        )
                        .map_err(|_| BackendError::InvalidCapability("rms_norm_w"))?;
                        quantize_q8_1_row(
                            &normed[c * hidden..(c + 1) * hidden],
                            &mut y[c * row_b..(c + 1) * row_b],
                        )
                        .map_err(|_| BackendError::InvalidCapability("quantize_q8_1_row"))?;
                    }
                    self.write_f32(post_ptr, &post)?;
                    self.write_f32(comb_ptr, &comb)?;
                    self.write_f32(normed_ptr, &normed)?;
                    self.write_bytes(y_ptr, &y)
                }
                "fwe_glm_swiglu_clamp_q8_1" => {
                    let g_ptr = arg_ptr(args, 0)?;
                    let u_ptr = arg_ptr(args, 1)?;
                    let y_ptr = arg_ptr(args, 2)?;
                    let inter = arg_u32(args, 3)? as usize;
                    let cols = arg_u32(args, 4)? as usize;
                    let limit = arg_f32(args, 5)?;
                    let g = self.read_f32(g_ptr, cols * inter)?;
                    let u = self.read_f32(u_ptr, cols * inter)?;
                    let mut act = vec![0.0_f32; inter];
                    let row_b = q8_1_row_bytes(inter)
                        .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                    let mut y = vec![0_u8; cols * row_b];
                    for c in 0..cols {
                        ieee_swiglu_clamp(
                            &g[c * inter..(c + 1) * inter],
                            &u[c * inter..(c + 1) * inter],
                            limit,
                            &mut act,
                        )
                        .map_err(|_| BackendError::InvalidCapability("swiglu"))?;
                        quantize_q8_1_row(&act, &mut y[c * row_b..(c + 1) * row_b])
                            .map_err(|_| BackendError::InvalidCapability("quantize_q8_1_row"))?;
                    }
                    self.write_bytes(y_ptr, &y)
                }
                "fwe_glm_moe_build_tile_buckets" => {
                    let slots_ptr = arg_ptr(args, 0)?;
                    let bp_ptr = arg_ptr(args, 1)?;
                    let te_ptr = arg_ptr(args, 2)?;
                    let ts_ptr = arg_ptr(args, 3)?;
                    let tc_ptr = arg_ptr(args, 4)?;
                    let tt_ptr = arg_ptr(args, 5)?;
                    let n_pairs = arg_u32(args, 6)? as usize;
                    let n_experts = arg_u32(args, 7)? as usize;
                    let max_tiles = arg_u32(args, 8)? as usize;
                    if n_experts > MOE_BUCKET_GPU_MAX_EXPERTS {
                        return Err(BackendError::InvalidCapability(
                            "moe_build_tile_buckets n_experts exceeds GPU limit",
                        ));
                    }
                    let slots = self.read_u32(slots_ptr, n_pairs)?;
                    if slots.iter().any(|&s| (s as usize) >= n_experts) {
                        return Err(BackendError::InvalidCapability(
                            "moe_build_tile_buckets slot out of range",
                        ));
                    }
                    let mut grouped: Vec<Vec<u32>> = vec![Vec::new(); n_experts];
                    for (pair, &s) in slots.iter().enumerate() {
                        grouped[s as usize].push(pair as u32);
                    }
                    let mut bp = Vec::with_capacity(n_pairs);
                    let mut te = Vec::new();
                    let mut ts = Vec::new();
                    let mut tc = Vec::new();
                    for (exp, list) in grouped.iter().enumerate() {
                        for chunk in list.chunks(MOE_TILE_BUCKET_COLS) {
                            let start = bp.len() as u32;
                            bp.extend_from_slice(chunk);
                            te.push(exp as u32);
                            ts.push(start);
                            tc.push(chunk.len() as u32);
                        }
                    }
                    let total = te.len();
                    if total > max_tiles {
                        return Err(BackendError::InvalidCapability(
                            "moe_build_tile_buckets overflowed max_tiles",
                        ));
                    }
                    self.write_u32(bp_ptr, &bp)?;
                    self.write_u32(te_ptr, &te)?;
                    self.write_u32(ts_ptr, &ts)?;
                    self.write_u32(tc_ptr, &tc)?;
                    self.write_u32(tt_ptr, &[total as u32])
                }
                "fwe_glm_dsa_norms_q8_1" => {
                    let q_raw_ptr = arg_ptr(args, 0)?;
                    let q_nw_ptr = arg_ptr(args, 1)?;
                    let q_res_ptr = arg_ptr(args, 2)?;
                    let q_y_ptr = arg_ptr(args, 3)?;
                    let kv_raw_ptr = arg_ptr(args, 4)?;
                    let kv_nw_ptr = arg_ptr(args, 5)?;
                    let lat_cur_ptr = arg_ptr(args, 6)?;
                    let lat_cache_ptr = arg_ptr(args, 7)?;
                    let idx_k_raw_ptr = arg_ptr(args, 8)?;
                    let idx_k_nw_ptr = arg_ptr(args, 9)?;
                    let idx_k_nb_ptr = arg_ptr(args, 10)?;
                    let idx_k_ptr = arg_ptr(args, 11)?;
                    let s_ptr = arg_ptr(args, 12)?;
                    let p_ptr = arg_ptr(args, 13)?;
                    let q_rank = arg_u32(args, 14)? as usize;
                    let latent = arg_u32(args, 15)? as usize;
                    let idx_d = arg_u32(args, 16)? as usize;
                    let max_tok = arg_u32(args, 17)? as usize;
                    let k_cols = arg_u32(args, 18)? as usize;
                    let mla_eps = arg_f32(args, 19)?;
                    let idx_eps = arg_f32(args, 20)?;

                    let q_raw = self.read_f32(q_raw_ptr, k_cols * q_rank)?;
                    let q_nw = self.read_f32(q_nw_ptr, q_rank)?;
                    let mut q_res = vec![0.0_f32; k_cols * q_rank];
                    ieee_mla_rms_norm_mul(&q_raw, &q_nw, q_rank, k_cols, mla_eps, &mut q_res)
                        .map_err(|_| BackendError::InvalidCapability("dsa_q_norm"))?;
                    let row_b = q8_1_row_bytes(q_rank)
                        .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                    let mut q_y = vec![0_u8; k_cols * row_b];
                    for c in 0..k_cols {
                        quantize_q8_1_row(
                            &q_res[c * q_rank..(c + 1) * q_rank],
                            &mut q_y[c * row_b..(c + 1) * row_b],
                        )
                        .map_err(|_| BackendError::InvalidCapability("quantize_q8_1_row"))?;
                    }
                    self.write_f32(q_res_ptr, &q_res)?;
                    self.write_bytes(q_y_ptr, &q_y)?;

                    let kv_raw = self.read_f32(kv_raw_ptr, k_cols * latent)?;
                    let kv_nw = self.read_f32(kv_nw_ptr, latent)?;
                    let mut lat_cur = vec![0.0_f32; k_cols * latent];
                    ieee_mla_rms_norm_mul(&kv_raw, &kv_nw, latent, k_cols, mla_eps, &mut lat_cur)
                        .map_err(|_| BackendError::InvalidCapability("dsa_kv_norm"))?;
                    self.write_f32(lat_cur_ptr, &lat_cur)?;

                    let sids = self.read_u32(s_ptr, k_cols)?;
                    let pos = self.read_u32(p_ptr, k_cols)?;
                    let slots: Vec<DsaColumnSlot> = sids
                        .iter()
                        .zip(pos.iter())
                        .map(|(&slot_id, &position)| DsaColumnSlot {
                            slot_id: slot_id as usize,
                            position: position as usize,
                        })
                        .collect();
                    let mut cache = self.read_u16(lat_cache_ptr, lat_cache_ptr.byte_len() / 2)?;
                    ieee_mla_latent_append_f16(&lat_cur, &slots, latent, max_tok, &mut cache)
                        .map_err(|_| BackendError::InvalidCapability("dsa_latent_append"))?;
                    self.write_u16(lat_cache_ptr, &cache)?;

                    let ik_raw = self.read_f32(idx_k_raw_ptr, k_cols * idx_d)?;
                    let ik_nw = self.read_f32(idx_k_nw_ptr, idx_d)?;
                    let ik_nb = self.read_f32(idx_k_nb_ptr, idx_d)?;
                    let mut ik = vec![0.0_f32; k_cols * idx_d];
                    ieee_indexer_k_norm(&ik_raw, &ik_nw, &ik_nb, idx_d, k_cols, idx_eps, &mut ik)
                        .map_err(|_| BackendError::InvalidCapability("dsa_idx_k_norm"))?;
                    self.write_f32(idx_k_ptr, &ik)
                }
                "fwe_glm_indexer_topk_select_accum" => {
                    let sc_ptr = arg_ptr(args, 0)?;
                    let p_ptr = arg_ptr(args, 1)?;
                    let st_ptr = arg_ptr(args, 2)?;
                    let cnt_ptr = arg_ptr(args, 3)?;
                    let status_ptr = arg_ptr(args, 4)?;
                    let budget = arg_u32(args, 5)? as usize;
                    let mp_stride = arg_u32(args, 6)? as usize;
                    let ms_stride = arg_u32(args, 7)? as usize;
                    let k_cols = arg_u32(args, 8)? as usize;
                    let scores = self.read_f32(sc_ptr, k_cols * mp_stride)?;
                    let pos = self.read_u32(p_ptr, k_cols)?;
                    let mut status = self.read_u32(status_ptr, 2 * k_cols)?;
                    let mut sel_toks = vec![0_u32; k_cols * ms_stride];
                    let mut sel_cnts = vec![0_u32; k_cols];
                    for c in 0..k_cols {
                        let slot = [DsaColumnSlot {
                            slot_id: 0,
                            position: pos[c] as usize,
                        }];
                        let mut one_cnt = [0_u32; 1];
                        let mut one_tie = [0_u32; 1];
                        match ieee_indexer_topk_select(
                            &scores[c * mp_stride..(c + 1) * mp_stride],
                            &slot,
                            budget,
                            mp_stride,
                            ms_stride,
                            &mut sel_toks[c * ms_stride..(c + 1) * ms_stride],
                            &mut one_cnt,
                            &mut one_tie,
                        ) {
                            Ok(()) => {
                                sel_cnts[c] = one_cnt[0];
                                status[k_cols + c] = status[k_cols + c].saturating_add(one_tie[0]);
                            }
                            Err(_) => {
                                if status[c] == 0 {
                                    status[c] = 1;
                                }
                            }
                        }
                    }
                    self.write_u32(st_ptr, &sel_toks)?;
                    self.write_u32(cnt_ptr, &sel_cnts)?;
                    self.write_u32(status_ptr, &status)
                }
                "fwe_glm_gemv_f32_scaled" | "fwe_glm_gemm_f32_scaled_tiled" => {
                    let w_ptr = arg_ptr(args, 0)?;
                    let x_ptr = arg_ptr(args, 1)?;
                    let out_ptr = arg_ptr(args, 2)?;
                    let in_dim = arg_u32(args, 3)? as usize;
                    let out_dim = arg_u32(args, 4)? as usize;
                    let cols = arg_u32(args, 5)? as usize;
                    let scale = arg_f32(args, 6)?;
                    if name == "fwe_glm_gemv_f32_scaled" {
                        self.gemv_f32_scaled_launches += 1;
                        assert_eq!(block[0], 32);
                        assert!(matches!(block[1], 1 | 2 | 4));
                        assert_eq!(block[2], 1);
                        assert_eq!(
                            grid,
                            [ceil_div_u32(out_dim as u32, block[1]), cols as u32, 1]
                        );
                    } else {
                        self.gemm_f32_scaled_tiled_launches += 1;
                        assert_eq!(block, [32, WARPS_PER_BLOCK, 1]);
                        assert_eq!(
                            grid,
                            [
                                ceil_div_u32(out_dim as u32, 16),
                                ceil_div_u32(cols as u32, 8),
                                1
                            ]
                        );
                    }
                    let w = self.read_f32(w_ptr, out_dim * in_dim)?;
                    let x = self.read_f32(x_ptr, cols * in_dim)?;
                    let mut out = vec![0.0_f32; cols * out_dim];
                    ieee_gemv_f32_scaled(&w, &x, in_dim, out_dim, cols, scale, &mut out)
                        .map_err(|_| BackendError::InvalidCapability("gemv_f32_scaled"))?;
                    self.write_f32(out_ptr, &out)
                }
                "fwe_glm_rms_norm_f32" => {
                    let x_ptr = arg_ptr(args, 0)?;
                    let out_ptr = arg_ptr(args, 1)?;
                    let n = arg_u32(args, 2)? as usize;
                    let n_rows = arg_u32(args, 3)? as usize;
                    let eps = arg_f32(args, 4)?;
                    let x = self.read_f32(x_ptr, n_rows * n)?;
                    let mut out = vec![0.0_f32; n_rows * n];
                    for r in 0..n_rows {
                        ieee_rms_norm_unweighted(
                            &x[r * n..(r + 1) * n],
                            eps,
                            &mut out[r * n..(r + 1) * n],
                        )
                        .map_err(|_| BackendError::InvalidCapability("rms_norm"))?;
                    }
                    self.write_f32(out_ptr, &out)
                }
                "fwe_glm_rms_norm_weighted_f32" => {
                    let x_ptr = arg_ptr(args, 0)?;
                    let w_ptr = arg_ptr(args, 1)?;
                    let out_ptr = arg_ptr(args, 2)?;
                    let n = arg_u32(args, 3)? as usize;
                    let n_rows = arg_u32(args, 4)? as usize;
                    let eps = arg_f32(args, 5)?;
                    let x = self.read_f32(x_ptr, n_rows * n)?;
                    let w = self.read_f32(w_ptr, n)?;
                    let mut out = vec![0.0_f32; n_rows * n];
                    for r in 0..n_rows {
                        ieee_rms_norm_weighted(
                            &x[r * n..(r + 1) * n],
                            &w,
                            eps,
                            &mut out[r * n..(r + 1) * n],
                        )
                        .map_err(|_| BackendError::InvalidCapability("rms_norm_w"))?;
                    }
                    self.write_f32(out_ptr, &out)
                }
                "fwe_glm_swiglu_clamp_f32" => {
                    let g_ptr = arg_ptr(args, 0)?;
                    let u_ptr = arg_ptr(args, 1)?;
                    let out_ptr = arg_ptr(args, 2)?;
                    let inter = arg_u32(args, 3)? as usize;
                    let cols = arg_u32(args, 4)? as usize;
                    let limit = arg_f32(args, 5)?;
                    let g = self.read_f32(g_ptr, cols * inter)?;
                    let u = self.read_f32(u_ptr, cols * inter)?;
                    let mut out = vec![0.0_f32; cols * inter];
                    for c in 0..cols {
                        ieee_swiglu_clamp(
                            &g[c * inter..(c + 1) * inter],
                            &u[c * inter..(c + 1) * inter],
                            limit,
                            &mut out[c * inter..(c + 1) * inter],
                        )
                        .map_err(|_| BackendError::InvalidCapability("swiglu"))?;
                    }
                    self.write_f32(out_ptr, &out)
                }
                "fwe_glm_hc_embed_f32" => {
                    let e_ptr = arg_ptr(args, 0)?;
                    let s_ptr = arg_ptr(args, 1)?;
                    let hidden = arg_u32(args, 2)? as usize;
                    let cols = arg_u32(args, 3)? as usize;
                    let emb = self.read_f32(e_ptr, cols * hidden)?;
                    let mut out = vec![0.0_f32; cols * hidden * HC_STREAMS];
                    for c in 0..cols {
                        ieee_hc_embed(
                            &emb[c * hidden..(c + 1) * hidden],
                            &mut out[c * hidden * HC_STREAMS..(c + 1) * hidden * HC_STREAMS],
                        )
                        .map_err(|_| BackendError::InvalidCapability("hc_embed"))?;
                    }
                    self.write_f32(s_ptr, &out)
                }
                "fwe_glm_hc_coefficients_f32" => {
                    let m_ptr = arg_ptr(args, 0)?;
                    let sc_ptr = arg_ptr(args, 1)?;
                    let b_ptr = arg_ptr(args, 2)?;
                    let pre_ptr = arg_ptr(args, 3)?;
                    let post_ptr = arg_ptr(args, 4)?;
                    let comb_ptr = arg_ptr(args, 5)?;
                    let cols = arg_u32(args, 6)? as usize;
                    let hc_eps = arg_f32(args, 7)?;
                    let iters = arg_u32(args, 8)?;
                    let mixes = self.read_f32(m_ptr, cols * HC_MIX)?;
                    let scale_v = self.read_f32(sc_ptr, 3)?;
                    let base_v = self.read_f32(b_ptr, HC_MIX)?;
                    let scale: [f32; 3] = scale_v
                        .try_into()
                        .map_err(|_| BackendError::InvalidCapability("scale len"))?;
                    let base: [f32; HC_MIX] = base_v
                        .try_into()
                        .map_err(|_| BackendError::InvalidCapability("base len"))?;
                    let mut pre = vec![0.0_f32; cols * HC_STREAMS];
                    let mut post = vec![0.0_f32; cols * HC_STREAMS];
                    let mut comb = vec![0.0_f32; cols * HC_STREAMS * HC_STREAMS];
                    for c in 0..cols {
                        let m: [f32; HC_MIX] = mixes[c * HC_MIX..(c + 1) * HC_MIX]
                            .try_into()
                            .map_err(|_| BackendError::InvalidCapability("mix len"))?;
                        let coeffs = ieee_hc_coefficients(&m, &scale, &base, hc_eps, iters)
                            .map_err(|_| BackendError::InvalidCapability("hc_coeffs"))?;
                        pre[c * HC_STREAMS..(c + 1) * HC_STREAMS].copy_from_slice(coeffs.pre());
                        post[c * HC_STREAMS..(c + 1) * HC_STREAMS].copy_from_slice(coeffs.post());
                        for i in 0..HC_STREAMS {
                            comb[c * HC_STREAMS * HC_STREAMS + i * HC_STREAMS
                                ..c * HC_STREAMS * HC_STREAMS + (i + 1) * HC_STREAMS]
                                .copy_from_slice(&coeffs.comb()[i]);
                        }
                    }
                    self.write_f32(pre_ptr, &pre)?;
                    self.write_f32(post_ptr, &post)?;
                    self.write_f32(comb_ptr, &comb)
                }
                "fwe_glm_hc_collapse_f32" => {
                    let s_ptr = arg_ptr(args, 0)?;
                    let p_ptr = arg_ptr(args, 1)?;
                    let out_ptr = arg_ptr(args, 2)?;
                    let hidden = arg_u32(args, 3)? as usize;
                    let cols = arg_u32(args, 4)? as usize;
                    let s = self.read_f32(s_ptr, cols * hidden * HC_STREAMS)?;
                    let pre = self.read_f32(p_ptr, cols * HC_STREAMS)?;
                    let mut out = vec![0.0_f32; cols * hidden];
                    for c in 0..cols {
                        let p: [f32; HC_STREAMS] = pre[c * HC_STREAMS..(c + 1) * HC_STREAMS]
                            .try_into()
                            .map_err(|_| BackendError::InvalidCapability("pre len"))?;
                        ieee_hc_collapse(
                            &s[c * hidden * HC_STREAMS..(c + 1) * hidden * HC_STREAMS],
                            &p,
                            &mut out[c * hidden..(c + 1) * hidden],
                        )
                        .map_err(|_| BackendError::InvalidCapability("hc_collapse"))?;
                    }
                    self.write_f32(out_ptr, &out)
                }
                "fwe_glm_hc_combine_f32" => {
                    let y_ptr = arg_ptr(args, 0)?;
                    let r_ptr = arg_ptr(args, 1)?;
                    let post_ptr = arg_ptr(args, 2)?;
                    let comb_ptr = arg_ptr(args, 3)?;
                    let out_ptr = arg_ptr(args, 4)?;
                    let hidden = arg_u32(args, 5)? as usize;
                    let cols = arg_u32(args, 6)? as usize;
                    let y = self.read_f32(y_ptr, cols * hidden)?;
                    let res = self.read_f32(r_ptr, cols * hidden * HC_STREAMS)?;
                    let post = self.read_f32(post_ptr, cols * HC_STREAMS)?;
                    let comb = self.read_f32(comb_ptr, cols * HC_STREAMS * HC_STREAMS)?;
                    let mut out = vec![0.0_f32; cols * hidden * HC_STREAMS];
                    for c in 0..cols {
                        let p: [f32; HC_STREAMS] = post[c * HC_STREAMS..(c + 1) * HC_STREAMS]
                            .try_into()
                            .map_err(|_| BackendError::InvalidCapability("post len"))?;
                        let mut cb = [[0.0_f32; HC_STREAMS]; HC_STREAMS];
                        for i in 0..HC_STREAMS {
                            cb[i].copy_from_slice(
                                &comb[c * HC_STREAMS * HC_STREAMS + i * HC_STREAMS
                                    ..c * HC_STREAMS * HC_STREAMS + (i + 1) * HC_STREAMS],
                            );
                        }
                        ieee_hc_combine(
                            &y[c * hidden..(c + 1) * hidden],
                            &res[c * hidden * HC_STREAMS..(c + 1) * hidden * HC_STREAMS],
                            &p,
                            &cb,
                            &mut out[c * hidden * HC_STREAMS..(c + 1) * hidden * HC_STREAMS],
                        )
                        .map_err(|_| BackendError::InvalidCapability("hc_combine"))?;
                    }
                    self.write_f32(out_ptr, &out)
                }
                "fwe_glm_hc_combine_rms_norm_q8_1" => {
                    self.hc_combine_rms_norm_launches += 1;
                    let y_ptr = arg_ptr(args, 0)?;
                    let r_ptr = arg_ptr(args, 1)?;
                    let post_ptr = arg_ptr(args, 2)?;
                    let comb_ptr = arg_ptr(args, 3)?;
                    let out_ptr = arg_ptr(args, 4)?;
                    let y_q8_ptr = arg_ptr(args, 5)?;
                    let hidden = arg_u32(args, 6)? as usize;
                    let cols = arg_u32(args, 7)? as usize;
                    let rms_eps = arg_f32(args, 8)?;
                    assert_eq!(block, [32, HC_COMBINE_NORM_WARPS, 1]);
                    assert_eq!(grid, [cols as u32, 1, 1]);
                    assert!(hidden <= HC_COMBINE_NORM_MAX_HIDDEN);
                    let hc_dim = hidden * HC_STREAMS;
                    let y = self.read_f32(y_ptr, cols * hidden)?;
                    let res = self.read_f32(r_ptr, cols * hc_dim)?;
                    let post = self.read_f32(post_ptr, cols * HC_STREAMS)?;
                    let comb = self.read_f32(comb_ptr, cols * HC_STREAMS * HC_STREAMS)?;
                    let mut out = vec![0.0_f32; cols * hc_dim];
                    let row_b = q8_1_row_bytes(hc_dim)
                        .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                    let mut y_q8 = vec![0_u8; cols * row_b];
                    let mut normed = vec![0.0_f32; hc_dim];
                    for c in 0..cols {
                        let p: [f32; HC_STREAMS] = post[c * HC_STREAMS..(c + 1) * HC_STREAMS]
                            .try_into()
                            .map_err(|_| BackendError::InvalidCapability("post len"))?;
                        let mut cb = [[0.0_f32; HC_STREAMS]; HC_STREAMS];
                        for i in 0..HC_STREAMS {
                            cb[i].copy_from_slice(
                                &comb[c * HC_STREAMS * HC_STREAMS + i * HC_STREAMS
                                    ..c * HC_STREAMS * HC_STREAMS + (i + 1) * HC_STREAMS],
                            );
                        }
                        let dst = &mut out[c * hc_dim..(c + 1) * hc_dim];
                        ieee_hc_combine(
                            &y[c * hidden..(c + 1) * hidden],
                            &res[c * hc_dim..(c + 1) * hc_dim],
                            &p,
                            &cb,
                            dst,
                        )
                        .map_err(|_| BackendError::InvalidCapability("hc_combine"))?;
                        ieee_rms_norm_unweighted(dst, rms_eps, &mut normed)
                            .map_err(|_| BackendError::InvalidCapability("rms_norm"))?;
                        quantize_q8_1_row(&normed, &mut y_q8[c * row_b..(c + 1) * row_b])
                            .map_err(|_| BackendError::InvalidCapability("quantize_q8_1_row"))?;
                    }
                    self.write_f32(out_ptr, &out)?;
                    self.write_bytes(y_q8_ptr, &y_q8)
                }
                "fwe_glm_hc_mean_f32" => {
                    let s_ptr = arg_ptr(args, 0)?;
                    let out_ptr = arg_ptr(args, 1)?;
                    let hidden = arg_u32(args, 2)? as usize;
                    let cols = arg_u32(args, 3)? as usize;
                    let s = self.read_f32(s_ptr, cols * hidden * HC_STREAMS)?;
                    let mut out = vec![0.0_f32; cols * hidden];
                    for c in 0..cols {
                        ieee_hc_mean(
                            &s[c * hidden * HC_STREAMS..(c + 1) * hidden * HC_STREAMS],
                            &mut out[c * hidden..(c + 1) * hidden],
                        )
                        .map_err(|_| BackendError::InvalidCapability("hc_mean"))?;
                    }
                    self.write_f32(out_ptr, &out)
                }
                "fwe_glm_router_top_k_f32" => {
                    let l_ptr = arg_ptr(args, 0)?;
                    let b_ptr = arg_ptr(args, 1)?;
                    let oe_ptr = arg_ptr(args, 2)?;
                    let ow_ptr = arg_ptr(args, 3)?;
                    let n_exp = arg_u32(args, 4)? as usize;
                    let top_k = arg_u32(args, 5)? as usize;
                    let cols = arg_u32(args, 6)? as usize;
                    let norm_w = arg_u32(args, 7)? != 0;
                    let scale = arg_f32(args, 8)?;
                    let logits = self.read_f32(l_ptr, cols * n_exp)?;
                    let bias = self.read_f32(b_ptr, n_exp)?;
                    let mut oe = vec![0_u32; cols * top_k];
                    let mut ow = vec![0.0_f32; cols * top_k];
                    for c in 0..cols {
                        ieee_route_top_k(
                            &logits[c * n_exp..(c + 1) * n_exp],
                            &bias,
                            top_k,
                            norm_w,
                            scale,
                            &mut oe[c * top_k..(c + 1) * top_k],
                            &mut ow[c * top_k..(c + 1) * top_k],
                        )
                        .map_err(|_| BackendError::InvalidCapability("route_top_k"))?;
                    }
                    self.write_u32(oe_ptr, &oe)?;
                    self.write_f32(ow_ptr, &ow)
                }
                "fwe_glm_moe_accumulate_with_shared_f32" => {
                    let eo_ptr = arg_ptr(args, 0)?;
                    let w_ptr = arg_ptr(args, 1)?;
                    let sh_ptr = arg_ptr(args, 2)?;
                    let out_ptr = arg_ptr(args, 3)?;
                    let hidden = arg_u32(args, 4)? as usize;
                    let top_k = arg_u32(args, 5)? as usize;
                    let cols = arg_u32(args, 6)? as usize;
                    let eo = self.read_f32(eo_ptr, cols * top_k * hidden)?;
                    let w = self.read_f32(w_ptr, cols * top_k)?;
                    let sh = self.read_f32(sh_ptr, cols * hidden)?;
                    let mut out = vec![0.0_f32; cols * hidden];
                    for c in 0..cols {
                        ieee_moe_accumulate(
                            &eo[c * top_k * hidden..(c + 1) * top_k * hidden],
                            &w[c * top_k..(c + 1) * top_k],
                            Some(&sh[c * hidden..(c + 1) * hidden]),
                            hidden,
                            &mut out[c * hidden..(c + 1) * hidden],
                        )
                        .map_err(|_| BackendError::InvalidCapability("moe_accum"))?;
                    }
                    self.write_f32(out_ptr, &out)
                }
                "fwe_glm_kda_step_batch" | "fwe_glm_kda_step_batch_q8_1" => {
                    let has_q8_1 = name == "fwe_glm_kda_step_batch_q8_1";
                    if has_q8_1 {
                        self.kda_step_batch_q8_1_launches += 1;
                    }
                    let tail_off = usize::from(has_q8_1);
                    let conv_ptr = arg_ptr(args, 0)?;
                    let state_ptr = arg_ptr(args, 1)?;
                    let heads = arg_u32(args, 16 + tail_off)? as usize;
                    let hd = arg_u32(args, 17 + tail_off)? as usize;
                    let count = arg_u32(args, 18 + tail_off)? as usize;
                    assert_eq!(grid, [(count * heads) as u32, 1, 1]);
                    assert_eq!(block, [32, KDA_STEP_WARPS_PER_BLOCK, 1]);
                    let bound = arg_f32(args, 19 + tail_off)?;
                    let eps = arg_f32(args, 20 + tail_off)?;
                    let inner = heads * hd;
                    let conv_slot = 3 * inner * IEEE_KDA_CONV_HISTORY;
                    let state_slot = heads * hd * hd;
                    let num_slots = conv_ptr.byte_len() / (conv_slot * 4);
                    let conv_all = self.read_f32(conv_ptr, num_slots * conv_slot)?;
                    let state_all = self.read_f32(state_ptr, num_slots * state_slot)?;

                    let spec =
                        IeeeKdaSpec::new(heads, hd, GateForm::LowerBoundSigmoid { bound }, eps)
                            .map_err(|_| BackendError::InvalidCapability("kda spec"))?;
                    let mut arena = IeeeKdaArena::new_boxed(spec, num_slots)
                        .map_err(|_| BackendError::InvalidCapability("kda arena"))?;
                    for s in 0..num_slots {
                        arena
                            .restore_slot_snapshot(
                                s,
                                &conv_all[s * conv_slot..(s + 1) * conv_slot],
                                &state_all[s * state_slot..(s + 1) * state_slot],
                            )
                            .map_err(|_| BackendError::InvalidCapability("kda restore"))?;
                    }
                    let q = self.read_f32(arg_ptr(args, 3)?, count * inner)?;
                    let k_in = self.read_f32(arg_ptr(args, 4)?, count * inner)?;
                    let v = self.read_f32(arg_ptr(args, 5)?, count * inner)?;
                    let f = self.read_f32(arg_ptr(args, 6)?, count * inner)?;
                    let beta = self.read_f32(arg_ptr(args, 7)?, count * heads)?;
                    let g = self.read_f32(arg_ptr(args, 8)?, count * inner)?;
                    let qc = self.read_f32(arg_ptr(args, 9)?, KDA_CONV_KERNEL * inner)?;
                    let kc = self.read_f32(arg_ptr(args, 10)?, KDA_CONV_KERNEL * inner)?;
                    let vc = self.read_f32(arg_ptr(args, 11)?, KDA_CONV_KERNEL * inner)?;
                    let dt = self.read_f32(arg_ptr(args, 12)?, inner)?;
                    let a = self.read_f32(arg_ptr(args, 13)?, heads)?;
                    let norm = self.read_f32(arg_ptr(args, 14)?, hd)?;
                    let out_ptr = arg_ptr(args, 15)?;
                    let params = IeeeKdaLayerParams {
                        q_conv_w: &qc,
                        k_conv_w: &kc,
                        v_conv_w: &vc,
                        dt_bias: &dt,
                        ssm_a: &a,
                        norm_w: &norm,
                    };
                    let inputs = IeeeKdaProjectedInputs {
                        q_proj: &q,
                        k_proj: &k_in,
                        v_proj: &v,
                        f_proj: &f,
                        beta_proj: &beta,
                        out_gate_proj: &g,
                    };
                    let mut out = vec![0.0_f32; count * inner];
                    let slots = self.read_u32(arg_ptr(args, 2)?, count)?;
                    arena
                        .step_projected_batch(&slots, &params, &inputs, &mut out)
                        .map_err(|_| BackendError::InvalidCapability("kda step"))?;
                    self.write_f32(conv_ptr, arena.conv_arena())?;
                    self.write_f32(state_ptr, arena.state_arena())?;
                    self.write_f32(out_ptr, &out)?;
                    if has_q8_1 {
                        let y_ptr = arg_ptr(args, 16)?;
                        let row_b = q8_1_row_bytes(inner)
                            .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                        let mut y = vec![0_u8; count * row_b];
                        for c in 0..count {
                            quantize_q8_1_row(
                                &out[c * inner..(c + 1) * inner],
                                &mut y[c * row_b..(c + 1) * row_b],
                            )
                            .map_err(|_| BackendError::InvalidCapability("quantize_q8_1_row"))?;
                        }
                        self.write_bytes(y_ptr, &y)?;
                    }
                    Ok(())
                }
                "fwe_glm_kda_prefill_prep" => {
                    self.kda_prefill_prep_launches += 1;
                    let conv_ptr = arg_ptr(args, 0)?;
                    let slot_id = arg_u32(args, 1)? as usize;
                    let q_ptr = arg_ptr(args, 2)?;
                    let k_ptr = arg_ptr(args, 3)?;
                    let v_ptr = arg_ptr(args, 4)?;
                    let f_ptr = arg_ptr(args, 5)?;
                    let beta_ptr = arg_ptr(args, 6)?;
                    let qcw_ptr = arg_ptr(args, 7)?;
                    let kcw_ptr = arg_ptr(args, 8)?;
                    let vcw_ptr = arg_ptr(args, 9)?;
                    let dt_ptr = arg_ptr(args, 10)?;
                    let a_ptr = arg_ptr(args, 11)?;
                    let q_prep_ptr = arg_ptr(args, 12)?;
                    let k_prep_ptr = arg_ptr(args, 13)?;
                    let v_prep_ptr = arg_ptr(args, 14)?;
                    let decay_prep_ptr = arg_ptr(args, 15)?;
                    let beta_prep_ptr = arg_ptr(args, 16)?;
                    let heads = arg_u32(args, 17)? as usize;
                    let hd = arg_u32(args, 18)? as usize;
                    let n_tokens = arg_u32(args, 19)? as usize;
                    let gate_bound = arg_f32(args, 20)?;
                    assert_eq!(block, [32, KDA_PREFILL_STAGE_WARPS, 1]);
                    assert_eq!(
                        grid,
                        [
                            ceil_div_u32((n_tokens * heads) as u32, KDA_PREFILL_STAGE_WARPS),
                            1,
                            1
                        ]
                    );
                    let inner = heads * hd;
                    let conv_proj_stride = inner * IEEE_KDA_CONV_HISTORY;
                    let conv_slot_len = 3 * conv_proj_stride;
                    let conv_slot = self.read_f32(
                        conv_ptr.slice(slot_id * conv_slot_len * 4, conv_slot_len * 4)?,
                        conv_slot_len,
                    )?;
                    let q_proj = self.read_f32(q_ptr, n_tokens * inner)?;
                    let k_proj = self.read_f32(k_ptr, n_tokens * inner)?;
                    let v_proj = self.read_f32(v_ptr, n_tokens * inner)?;
                    let f_proj = self.read_f32(f_ptr, n_tokens * inner)?;
                    let beta_proj = self.read_f32(beta_ptr, n_tokens * heads)?;
                    let q_conv_w = self.read_f32(qcw_ptr, inner * KDA_CONV_KERNEL)?;
                    let k_conv_w = self.read_f32(kcw_ptr, inner * KDA_CONV_KERNEL)?;
                    let v_conv_w = self.read_f32(vcw_ptr, inner * KDA_CONV_KERNEL)?;
                    let dt_bias = self.read_f32(dt_ptr, inner)?;
                    let ssm_a = self.read_f32(a_ptr, heads)?;

                    let conv_readonly =
                        |conv_all: &[f32], proj: &[f32], w: &[f32], tok: usize, c: usize| -> f32 {
                            let win = &conv_all[c * IEEE_KDA_CONV_HISTORY..];
                            let cw = &w[c * KDA_CONV_KERNEL..];
                            let mut acc = 0.0_f32;
                            for (m, &w_m) in cw.iter().enumerate().take(KDA_CONV_KERNEL) {
                                let pos = tok + m;
                                let tap = if pos < 3 {
                                    win[pos]
                                } else {
                                    proj[(pos - 3) * inner + c]
                                };
                                acc = ieee_add(acc, ieee_mul(tap, w_m));
                            }
                            ieee_silu_f32(acc)
                        };

                    let mut q_prep = vec![0.0_f32; n_tokens * inner];
                    let mut k_prep = vec![0.0_f32; n_tokens * inner];
                    let mut v_prep = vec![0.0_f32; n_tokens * inner];
                    let mut decay_prep = vec![0.0_f32; n_tokens * inner];
                    let mut beta_prep = vec![0.0_f32; n_tokens * heads];
                    let conv_q = &conv_slot[..conv_proj_stride];
                    let conv_k = &conv_slot[conv_proj_stride..2 * conv_proj_stride];
                    let conv_v = &conv_slot[2 * conv_proj_stride..];
                    let mut q_tmp = vec![0.0_f32; hd];
                    let mut k_tmp = vec![0.0_f32; hd];

                    for tok in 0..n_tokens {
                        for h in 0..heads {
                            let h_base = h * hd;
                            let a_h = ssm_a[h];
                            for i in 0..hd {
                                let c = h_base + i;
                                q_tmp[i] = conv_readonly(conv_q, &q_proj, &q_conv_w, tok, c);
                                k_tmp[i] = conv_readonly(conv_k, &k_proj, &k_conv_w, tok, c);
                                v_prep[tok * inner + c] =
                                    conv_readonly(conv_v, &v_proj, &v_conv_w, tok, c);
                                let t =
                                    ieee_mul(ieee_add(f_proj[tok * inner + c], dt_bias[c]), a_h);
                                let g_c = ieee_mul(ieee_sigmoid_f32(-t), gate_bound);
                                decay_prep[tok * inner + c] = ieee_exp_f32(g_c);
                            }
                            let q_inv =
                                ieee_rsqrt_f32(ieee_add(lane32_sum_sq_f32(&q_tmp), KDA_L2_EPS));
                            let k_inv =
                                ieee_rsqrt_f32(ieee_add(lane32_sum_sq_f32(&k_tmp), KDA_L2_EPS));
                            for i in 0..hd {
                                let c = h_base + i;
                                q_prep[tok * inner + c] = ieee_mul(q_tmp[i], q_inv);
                                k_prep[tok * inner + c] = ieee_mul(k_tmp[i], k_inv);
                            }
                            beta_prep[tok * heads + h] =
                                ieee_sigmoid_f32(beta_proj[tok * heads + h]);
                        }
                    }
                    self.write_f32(q_prep_ptr, &q_prep)?;
                    self.write_f32(k_prep_ptr, &k_prep)?;
                    self.write_f32(v_prep_ptr, &v_prep)?;
                    self.write_f32(decay_prep_ptr, &decay_prep)?;
                    self.write_f32(beta_prep_ptr, &beta_prep)
                }
                "fwe_glm_kda_prefill_recurrence" => {
                    self.kda_prefill_recurrence_launches += 1;
                    let conv_ptr = arg_ptr(args, 0)?;
                    let state_ptr = arg_ptr(args, 1)?;
                    let slot_id = arg_u32(args, 2)? as usize;
                    let q_proj_ptr = arg_ptr(args, 3)?;
                    let k_proj_ptr = arg_ptr(args, 4)?;
                    let v_proj_ptr = arg_ptr(args, 5)?;
                    let q_prep_ptr = arg_ptr(args, 6)?;
                    let k_prep_ptr = arg_ptr(args, 7)?;
                    let v_prep_ptr = arg_ptr(args, 8)?;
                    let decay_prep_ptr = arg_ptr(args, 9)?;
                    let beta_prep_ptr = arg_ptr(args, 10)?;
                    let o_out_ptr = arg_ptr(args, 11)?;
                    let heads = arg_u32(args, 12)? as usize;
                    let hd = arg_u32(args, 13)? as usize;
                    let n_tokens = arg_u32(args, 14)? as usize;
                    assert_eq!(block, [32, KDA_PREFILL_STAGE_WARPS, 1]);
                    assert_eq!(grid, [heads as u32, ceil_div_u32(hd as u32, 16), 1]);
                    let inner = heads * hd;
                    let conv_proj_stride = inner * IEEE_KDA_CONV_HISTORY;
                    let conv_slot_len = 3 * conv_proj_stride;
                    let state_slot_len = heads * hd * hd;

                    let conv_slice =
                        conv_ptr.slice(slot_id * conv_slot_len * 4, conv_slot_len * 4)?;
                    let state_slice =
                        state_ptr.slice(slot_id * state_slot_len * 4, state_slot_len * 4)?;
                    let mut conv_slot = self.read_f32(conv_slice, conv_slot_len)?;
                    let mut state_slot = self.read_f32(state_slice, state_slot_len)?;
                    let q_proj = self.read_f32(q_proj_ptr, n_tokens * inner)?;
                    let k_proj = self.read_f32(k_proj_ptr, n_tokens * inner)?;
                    let v_proj = self.read_f32(v_proj_ptr, n_tokens * inner)?;
                    let q_prep = self.read_f32(q_prep_ptr, n_tokens * inner)?;
                    let k_prep = self.read_f32(k_prep_ptr, n_tokens * inner)?;
                    let v_prep = self.read_f32(v_prep_ptr, n_tokens * inner)?;
                    let decay_prep = self.read_f32(decay_prep_ptr, n_tokens * inner)?;
                    let beta_prep = self.read_f32(beta_prep_ptr, n_tokens * heads)?;

                    let update_conv = |conv_all: &mut [f32], proj: &[f32]| {
                        for c in 0..inner {
                            let win = &mut conv_all[c * IEEE_KDA_CONV_HISTORY..];
                            let nh0 = if n_tokens < 3 {
                                win[n_tokens]
                            } else {
                                proj[(n_tokens - 3) * inner + c]
                            };
                            let nh1 = if n_tokens + 1 < 3 {
                                win[n_tokens + 1]
                            } else {
                                proj[(n_tokens - 2) * inner + c]
                            };
                            let nh2 = if n_tokens + 2 < 3 {
                                win[n_tokens + 2]
                            } else {
                                proj[(n_tokens - 1) * inner + c]
                            };
                            win[0] = nh0;
                            win[1] = nh1;
                            win[2] = nh2;
                        }
                    };
                    update_conv(&mut conv_slot[..conv_proj_stride], &q_proj);
                    update_conv(
                        &mut conv_slot[conv_proj_stride..2 * conv_proj_stride],
                        &k_proj,
                    );
                    update_conv(&mut conv_slot[2 * conv_proj_stride..], &v_proj);

                    let q_scale = ieee_rsqrt_f32(hd as f32);
                    let mut o_out = vec![0.0_f32; n_tokens * inner];
                    let mut s_tmp = vec![0.0_f32; hd];
                    for tok in 0..n_tokens {
                        for h in 0..heads {
                            let h_base = h * hd;
                            let tok_head = tok * inner + h_base;
                            let q_h = &q_prep[tok_head..tok_head + hd];
                            let k_h = &k_prep[tok_head..tok_head + hd];
                            let v_h = &v_prep[tok_head..tok_head + hd];
                            let d_h = &decay_prep[tok_head..tok_head + hd];
                            let beta_h = beta_prep[tok * heads + h];
                            let state_head = &mut state_slot[h * hd * hd..(h + 1) * hd * hd];
                            for j in 0..hd {
                                let s_row = &mut state_head[j * hd..(j + 1) * hd];
                                for i in 0..hd {
                                    s_tmp[i] = ieee_mul(s_row[i], d_h[i]);
                                }
                                let dot_k = lane32_dot_f32(&s_tmp, k_h)
                                    .map_err(|_| BackendError::InvalidCapability("kda dot_k"))?;
                                let delta_j = ieee_mul(ieee_sub(v_h[j], dot_k), beta_h);
                                for i in 0..hd {
                                    s_row[i] = ieee_fma(k_h[i], delta_j, s_tmp[i]);
                                }
                                let dot_q = lane32_dot_f32(s_row, q_h)
                                    .map_err(|_| BackendError::InvalidCapability("kda dot_q"))?;
                                o_out[tok_head + j] = ieee_mul(dot_q, q_scale);
                            }
                        }
                    }
                    self.write_f32(conv_slice, &conv_slot)?;
                    self.write_f32(state_slice, &state_slot)?;
                    self.write_f32(o_out_ptr, &o_out)
                }
                "fwe_glm_kda_prefill_out_q8_1" => {
                    self.kda_prefill_out_q8_1_launches += 1;
                    let o_ptr = arg_ptr(args, 0)?;
                    let g_ptr = arg_ptr(args, 1)?;
                    let norm_ptr = arg_ptr(args, 2)?;
                    let gated_ptr = arg_ptr(args, 3)?;
                    let y_ptr = arg_ptr(args, 4)?;
                    let heads = arg_u32(args, 5)? as usize;
                    let hd = arg_u32(args, 6)? as usize;
                    let n_tokens = arg_u32(args, 7)? as usize;
                    let rms_eps = arg_f32(args, 8)?;
                    let write_q8_1 = arg_u32(args, 9)? != 0;
                    assert_eq!(block, [32, KDA_PREFILL_STAGE_WARPS, 1]);
                    assert_eq!(
                        grid,
                        [
                            ceil_div_u32((n_tokens * heads) as u32, KDA_PREFILL_STAGE_WARPS),
                            1,
                            1
                        ]
                    );
                    let inner = heads * hd;
                    let spec = IeeeKdaSpec::new(
                        heads,
                        hd,
                        GateForm::LowerBoundSigmoid { bound: -5.0 },
                        rms_eps,
                    )
                    .map_err(|_| BackendError::InvalidCapability("kda spec"))?;
                    let o_in = self.read_f32(o_ptr, n_tokens * inner)?;
                    let g_in = self.read_f32(g_ptr, n_tokens * inner)?;
                    let norm_w = self.read_f32(norm_ptr, hd)?;
                    let mut gated = vec![0.0_f32; n_tokens * inner];
                    for tok in 0..n_tokens {
                        let off = tok * inner;
                        output_norm_ieee(
                            &spec,
                            &o_in[off..off + inner],
                            &norm_w,
                            &mut gated[off..off + inner],
                        )
                        .map_err(|_| BackendError::InvalidCapability("kda out_norm"))?;
                        output_gate_ieee(
                            &spec,
                            &mut gated[off..off + inner],
                            &g_in[off..off + inner],
                        )
                        .map_err(|_| BackendError::InvalidCapability("kda out_gate"))?;
                    }
                    self.write_f32(gated_ptr, &gated)?;
                    if write_q8_1 && hd.is_multiple_of(32) {
                        let row_b = q8_1_row_bytes(inner)
                            .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                        let mut y = vec![0_u8; n_tokens * row_b];
                        for tok in 0..n_tokens {
                            quantize_q8_1_row(
                                &gated[tok * inner..(tok + 1) * inner],
                                &mut y[tok * row_b..(tok + 1) * row_b],
                            )
                            .map_err(|_| BackendError::InvalidCapability("quantize_q8_1_row"))?;
                        }
                        self.write_bytes(y_ptr, &y)?;
                    }
                    Ok(())
                }
                "fwe_glm_mla_rms_norm_mul" => {
                    let x_ptr = arg_ptr(args, 0)?;
                    let w_ptr = arg_ptr(args, 1)?;
                    let out_ptr = arg_ptr(args, 2)?;
                    let dim = arg_u32(args, 3)? as usize;
                    let k_cols = arg_u32(args, 4)? as usize;
                    let eps = arg_f32(args, 5)?;
                    let x = self.read_f32(x_ptr, k_cols * dim)?;
                    let w = self.read_f32(w_ptr, dim)?;
                    let mut out = vec![0.0_f32; k_cols * dim];
                    ieee_mla_rms_norm_mul(&x, &w, dim, k_cols, eps, &mut out)
                        .map_err(|_| BackendError::InvalidCapability("mla_rms_norm_mul"))?;
                    self.write_f32(out_ptr, &out)
                }
                "fwe_glm_indexer_k_norm" => {
                    let x_ptr = arg_ptr(args, 0)?;
                    let w_ptr = arg_ptr(args, 1)?;
                    let b_ptr = arg_ptr(args, 2)?;
                    let out_ptr = arg_ptr(args, 3)?;
                    let hd = arg_u32(args, 4)? as usize;
                    let k_cols = arg_u32(args, 5)? as usize;
                    let eps = arg_f32(args, 6)?;
                    let x = self.read_f32(x_ptr, k_cols * hd)?;
                    let w = self.read_f32(w_ptr, hd)?;
                    let b = self.read_f32(b_ptr, hd)?;
                    let mut out = vec![0.0_f32; k_cols * hd];
                    ieee_indexer_k_norm(&x, &w, &b, hd, k_cols, eps, &mut out)
                        .map_err(|_| BackendError::InvalidCapability("indexer_k_norm"))?;
                    self.write_f32(out_ptr, &out)
                }
                "fwe_glm_mla_latent_append_f16" => {
                    let in_ptr = arg_ptr(args, 0)?;
                    let s_ptr = arg_ptr(args, 1)?;
                    let p_ptr = arg_ptr(args, 2)?;
                    let cache_ptr = arg_ptr(args, 3)?;
                    let latent = arg_u32(args, 4)? as usize;
                    let max_tok = arg_u32(args, 5)? as usize;
                    let k_cols = arg_u32(args, 6)? as usize;
                    let x = self.read_f32(in_ptr, k_cols * latent)?;
                    let sids = self.read_u32(s_ptr, k_cols)?;
                    let pos = self.read_u32(p_ptr, k_cols)?;
                    let slots: Vec<DsaColumnSlot> = sids
                        .iter()
                        .zip(pos.iter())
                        .map(|(&slot_id, &position)| DsaColumnSlot {
                            slot_id: slot_id as usize,
                            position: position as usize,
                        })
                        .collect();
                    let mut cache = self.read_u16(cache_ptr, cache_ptr.byte_len() / 2)?;
                    ieee_mla_latent_append_f16(&x, &slots, latent, max_tok, &mut cache)
                        .map_err(|_| BackendError::InvalidCapability("mla_latent_append"))?;
                    self.write_u16(cache_ptr, &cache)
                }
                "fwe_glm_indexer_cache_push_and_fold" => {
                    let k_ptr = arg_ptr(args, 0)?;
                    let g_ptr = arg_ptr(args, 1)?;
                    let ape_ptr = arg_ptr(args, 2)?;
                    let s_ptr = arg_ptr(args, 3)?;
                    let p_ptr = arg_ptr(args, 4)?;
                    let open_ptr = arg_ptr(args, 5)?;
                    let pooled_ptr = arg_ptr(args, 6)?;
                    let hd = arg_u32(args, 7)? as usize;
                    let max_pools = arg_u32(args, 8)? as usize;
                    let k_cols = arg_u32(args, 9)? as usize;
                    let keys = self.read_f32(k_ptr, k_cols * hd)?;
                    let gates = self.read_f32(g_ptr, k_cols * hd)?;
                    let ape = self.read_f32(ape_ptr, KPOOL_SIZE * hd)?;
                    let sids = self.read_u32(s_ptr, k_cols)?;
                    let pos = self.read_u32(p_ptr, k_cols)?;
                    let slots: Vec<DsaColumnSlot> = sids
                        .iter()
                        .zip(pos.iter())
                        .map(|(&slot_id, &position)| DsaColumnSlot {
                            slot_id: slot_id as usize,
                            position: position as usize,
                        })
                        .collect();
                    let mut open = self.read_u16(open_ptr, open_ptr.byte_len() / 2)?;
                    let mut pooled = self.read_u16(pooled_ptr, pooled_ptr.byte_len() / 2)?;
                    ieee_indexer_cache_push_and_fold(
                        &keys,
                        &gates,
                        &ape,
                        &slots,
                        hd,
                        max_pools,
                        &mut open,
                        &mut pooled,
                    )
                    .map_err(|_| BackendError::InvalidCapability("indexer_push_fold"))?;
                    self.write_u16(open_ptr, &open)?;
                    self.write_u16(pooled_ptr, &pooled)
                }
                "fwe_glm_indexer_cache_push_and_fold_seq" => {
                    self.indexer_push_seq_launches += 1;
                    let k_ptr = arg_ptr(args, 0)?;
                    let g_ptr = arg_ptr(args, 1)?;
                    let ape_ptr = arg_ptr(args, 2)?;
                    let slot_id = arg_u32(args, 3)? as usize;
                    let start_pos = arg_u32(args, 4)? as usize;
                    let n_tokens = arg_u32(args, 5)? as usize;
                    let open_ptr = arg_ptr(args, 6)?;
                    let pooled_ptr = arg_ptr(args, 7)?;
                    let hd = arg_u32(args, 8)? as usize;
                    let max_pools = arg_u32(args, 9)? as usize;
                    assert_eq!(block, [32, 8, 1]);
                    assert_eq!(grid, [ceil_div_u32(hd as u32, 32), 1, 1]);
                    let keys = self.read_f32(k_ptr, n_tokens * hd)?;
                    let gates = self.read_f32(g_ptr, n_tokens * hd)?;
                    let ape = self.read_f32(ape_ptr, KPOOL_SIZE * hd)?;
                    let mut open = self.read_u16(open_ptr, open_ptr.byte_len() / 2)?;
                    let mut pooled = self.read_u16(pooled_ptr, pooled_ptr.byte_len() / 2)?;
                    for t in 0..n_tokens {
                        let slot = [DsaColumnSlot {
                            slot_id,
                            position: start_pos + t,
                        }];
                        ieee_indexer_cache_push_and_fold(
                            &keys[t * hd..(t + 1) * hd],
                            &gates[t * hd..(t + 1) * hd],
                            &ape,
                            &slot,
                            hd,
                            max_pools,
                            &mut open,
                            &mut pooled,
                        )
                        .map_err(|_| BackendError::InvalidCapability("indexer_push_fold_seq"))?;
                    }
                    self.write_u16(open_ptr, &open)?;
                    self.write_u16(pooled_ptr, &pooled)
                }
                "fwe_glm_indexer_score_pools" | "fwe_glm_indexer_score_pools_x4" => {
                    let q_ptr = arg_ptr(args, 0)?;
                    let w_ptr = arg_ptr(args, 1)?;
                    let pooled_ptr = arg_ptr(args, 2)?;
                    let s_ptr = arg_ptr(args, 3)?;
                    let p_ptr = arg_ptr(args, 4)?;
                    let sc_ptr = arg_ptr(args, 5)?;
                    let heads = arg_u32(args, 6)? as usize;
                    let hd = arg_u32(args, 7)? as usize;
                    let max_pools = arg_u32(args, 8)? as usize;
                    let stride = arg_u32(args, 9)? as usize;
                    let k_cols = arg_u32(args, 10)? as usize;
                    if name == "fwe_glm_indexer_score_pools_x4" {
                        assert_eq!(block, [32, WARPS_PER_BLOCK, 1]);
                        assert_eq!(grid[1], k_cols as u32);
                    }
                    let q = self.read_f32(q_ptr, k_cols * heads * hd)?;
                    let w = self.read_f32(w_ptr, k_cols * heads)?;
                    let pooled = self.read_u16(pooled_ptr, pooled_ptr.byte_len() / 2)?;
                    let sids = self.read_u32(s_ptr, k_cols)?;
                    let pos = self.read_u32(p_ptr, k_cols)?;
                    let slots: Vec<DsaColumnSlot> = sids
                        .iter()
                        .zip(pos.iter())
                        .map(|(&slot_id, &position)| DsaColumnSlot {
                            slot_id: slot_id as usize,
                            position: position as usize,
                        })
                        .collect();
                    let mut scores = vec![0.0_f32; k_cols * stride];
                    ieee_indexer_score_pools(
                        &q,
                        &w,
                        &pooled,
                        &slots,
                        heads,
                        hd,
                        max_pools,
                        stride,
                        &mut scores,
                    )
                    .map_err(|_| BackendError::InvalidCapability("indexer_score"))?;
                    self.write_f32(sc_ptr, &scores)
                }
                "fwe_glm_indexer_topk_select" => {
                    let sc_ptr = arg_ptr(args, 0)?;
                    let p_ptr = arg_ptr(args, 1)?;
                    let st_ptr = arg_ptr(args, 2)?;
                    let cnt_ptr = arg_ptr(args, 3)?;
                    let tie_ptr = arg_ptr(args, 4)?;
                    let err_ptr = arg_ptr(args, 5)?;
                    let budget = arg_u32(args, 6)? as usize;
                    let mp_stride = arg_u32(args, 7)? as usize;
                    let ms_stride = arg_u32(args, 8)? as usize;
                    let k_cols = arg_u32(args, 9)? as usize;
                    let scores = self.read_f32(sc_ptr, k_cols * mp_stride)?;
                    let pos = self.read_u32(p_ptr, k_cols)?;
                    let slots: Vec<DsaColumnSlot> = pos
                        .iter()
                        .map(|&position| DsaColumnSlot {
                            slot_id: 0,
                            position: position as usize,
                        })
                        .collect();
                    let mut sel_toks = vec![0_u32; k_cols * ms_stride];
                    let mut sel_cnts = vec![0_u32; k_cols];
                    let mut ties = vec![0_u32; k_cols];
                    let errs = vec![0_u32; k_cols];
                    ieee_indexer_topk_select(
                        &scores,
                        &slots,
                        budget,
                        mp_stride,
                        ms_stride,
                        &mut sel_toks,
                        &mut sel_cnts,
                        &mut ties,
                    )
                    .map_err(|_| BackendError::InvalidCapability("indexer_topk"))?;
                    self.write_u32(st_ptr, &sel_toks)?;
                    self.write_u32(cnt_ptr, &sel_cnts)?;
                    self.write_u32(tie_ptr, &ties)?;
                    self.write_u32(err_ptr, &errs)
                }
                "fwe_glm_mla_scores_f32" => {
                    self.mla_scores_f32_launches += 1;
                    let q_ptr = arg_ptr(args, 0)?;
                    let cache_ptr = arg_ptr(args, 1)?;
                    let s_ptr = arg_ptr(args, 2)?;
                    let p_ptr = arg_ptr(args, 3)?;
                    let st_ptr = arg_ptr(args, 4)?;
                    let cnt_ptr = arg_ptr(args, 5)?;
                    let scores_ptr = arg_ptr(args, 6)?;
                    let status_ptr = arg_ptr(args, 7)?;
                    let n_heads = arg_u32(args, 8)? as usize;
                    let latent = arg_u32(args, 9)? as usize;
                    let max_tok = arg_u32(args, 10)? as usize;
                    let ms_stride = arg_u32(args, 11)? as usize;
                    let ms_active = arg_u32(args, 12)? as usize;
                    let kq_scale = arg_f32(args, 13)?;
                    let k_cols = arg_u32(args, 14)? as usize;
                    assert_eq!(block, [32, 8, 1]);
                    assert_eq!(
                        grid,
                        [
                            ceil_div_u32(ms_active as u32, 8),
                            ceil_div_u32(n_heads as u32, 8),
                            k_cols as u32
                        ]
                    );
                    let q = self.read_f32(q_ptr, k_cols * n_heads * latent)?;
                    let cache = self.read_u16(cache_ptr, cache_ptr.byte_len() / 2)?;
                    let sids = self.read_u32(s_ptr, k_cols)?;
                    let pos = self.read_u32(p_ptr, k_cols)?;
                    let sel_toks = self.read_u32(st_ptr, k_cols * ms_stride)?;
                    let sel_cnts = self.read_u32(cnt_ptr, k_cols)?;
                    let mut status = self.read_u32(status_ptr, k_cols)?;
                    let mut scores = vec![f32::NEG_INFINITY; k_cols * n_heads * ms_stride];
                    let mut kv_f32 = vec![0.0_f32; latent];
                    for col in 0..k_cols {
                        let slot = sids[col] as usize;
                        let query_pos = pos[col] as usize;
                        let n_sel = sel_cnts[col] as usize;
                        if (n_sel > ms_active || self.inject_mla_sel_overflow) && status[col] == 0 {
                            // Mirrors `GLM_MLA_SEL_OVERFLOW_STATUS` in `glm_mla_indexer.cu`.
                            status[col] = 0xffff_fffe;
                        }
                        let n_lim = n_sel.min(ms_active);
                        let slot_base = slot * max_tok * latent;
                        let sel_list = &sel_toks[col * ms_stride..(col + 1) * ms_stride];
                        for (i, &tok_u32) in sel_list.iter().enumerate().take(n_lim) {
                            let tok = tok_u32 as usize;
                            let valid = tok <= query_pos && tok < max_tok;
                            if valid {
                                let kv_row = &cache[slot_base + tok * latent..][..latent];
                                for (dst, &bits) in kv_f32.iter_mut().zip(kv_row) {
                                    *dst = f16_to_f32(bits);
                                }
                            }
                            for h in 0..n_heads {
                                let sc_off = (col * n_heads + h) * ms_stride + i;
                                scores[sc_off] = if valid {
                                    let q_off = (col * n_heads + h) * latent;
                                    let dot = lane32_dot_f32(&q[q_off..q_off + latent], &kv_f32)
                                        .map_err(|_| {
                                            BackendError::InvalidCapability("mla_scores dot")
                                        })?;
                                    ieee_mul(dot, kq_scale)
                                } else {
                                    f32::NEG_INFINITY
                                };
                            }
                        }
                    }
                    self.write_u32(status_ptr, &status)?;
                    self.write_f32(scores_ptr, &scores)
                }
                "fwe_glm_mla_combine_q8_1" => {
                    self.mla_combine_q8_1_launches += 1;
                    let scores_ptr = arg_ptr(args, 0)?;
                    let cache_ptr = arg_ptr(args, 1)?;
                    let s_ptr = arg_ptr(args, 2)?;
                    let st_ptr = arg_ptr(args, 3)?;
                    let cnt_ptr = arg_ptr(args, 4)?;
                    let out_ptr = arg_ptr(args, 5)?;
                    let y_ptr = arg_ptr(args, 6)?;
                    let n_heads = arg_u32(args, 7)? as usize;
                    let latent = arg_u32(args, 8)? as usize;
                    let max_tok = arg_u32(args, 9)? as usize;
                    let ms_stride = arg_u32(args, 10)? as usize;
                    let ms_active = arg_u32(args, 11)? as usize;
                    let k_cols = arg_u32(args, 12)? as usize;
                    let write_q8_1 = arg_u32(args, 13)? != 0;
                    assert_eq!(block, [32, (latent / 32) as u32, 1]);
                    assert_eq!(grid, [n_heads as u32, k_cols as u32, 1]);
                    let scores = self.read_f32(scores_ptr, k_cols * n_heads * ms_stride)?;
                    let cache = self.read_u16(cache_ptr, cache_ptr.byte_len() / 2)?;
                    let sids = self.read_u32(s_ptr, k_cols)?;
                    let sel_toks = self.read_u32(st_ptr, k_cols * ms_stride)?;
                    let sel_cnts = self.read_u32(cnt_ptr, k_cols)?;
                    let mut out = vec![0.0_f32; k_cols * n_heads * latent];
                    let neg_inf = f32::NEG_INFINITY;
                    let mut acc = vec![0.0_f32; latent];
                    for col in 0..k_cols {
                        let slot = sids[col] as usize;
                        assert!(
                            sel_cnts[col] as usize <= ms_active,
                            "max_sel_active must cover every selected token"
                        );
                        let n_lim = sel_cnts[col] as usize;
                        let slot_base = slot * max_tok * latent;
                        let sel_list = &sel_toks[col * ms_stride..(col + 1) * ms_stride];
                        for h in 0..n_heads {
                            let sc_head = &scores[(col * n_heads + h) * ms_stride..][..ms_stride];
                            acc.fill(0.0_f32);
                            let mut running_max = neg_inf;
                            let mut running_sum = 0.0_f32;
                            for i in 0..n_lim {
                                let s = sc_head[i];
                                if s == neg_inf {
                                    continue;
                                }
                                let tok = sel_list[i] as usize;
                                let kv_row = &cache[slot_base + tok * latent..][..latent];
                                let (ms, vs) = if s > running_max {
                                    let old_max = running_max;
                                    running_max = s;
                                    let ms = ieee_exp_f32(ieee_sub(old_max, running_max));
                                    for a in &mut acc {
                                        *a = ieee_mul(*a, ms);
                                    }
                                    (ms, 1.0_f32)
                                } else {
                                    (1.0_f32, ieee_exp_f32(ieee_sub(s, running_max)))
                                };
                                for (a, &bits) in acc.iter_mut().zip(kv_row) {
                                    *a = ieee_fma(f16_to_f32(bits), vs, *a);
                                }
                                running_sum = ieee_fma(running_sum, ms, vs);
                            }
                            let inv_sum = if running_sum == 0.0_f32 {
                                0.0_f32
                            } else {
                                ieee_rcp_f32(running_sum)
                            };
                            let out_off = (col * n_heads + h) * latent;
                            for (dst, &a) in out[out_off..out_off + latent].iter_mut().zip(&acc) {
                                *dst = ieee_mul(a, inv_sum);
                            }
                        }
                    }
                    self.write_f32(out_ptr, &out)?;
                    if write_q8_1 {
                        let row_b = q8_1_row_bytes(latent)
                            .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                        let rows = k_cols * n_heads;
                        let mut y = vec![0_u8; rows * row_b];
                        for r in 0..rows {
                            quantize_q8_1_row(
                                &out[r * latent..(r + 1) * latent],
                                &mut y[r * row_b..(r + 1) * row_b],
                            )
                            .map_err(|_| BackendError::InvalidCapability("quantize_q8_1_row"))?;
                        }
                        self.write_bytes(y_ptr, &y)?;
                    }
                    Ok(())
                }
                "fwe_glm_mla_attend" | "fwe_glm_mla_attend_cta_q8_1" => {
                    let is_cta = name == "fwe_glm_mla_attend_cta_q8_1";
                    if is_cta {
                        self.mla_attend_cta_q8_1_launches += 1;
                    }
                    let tail = usize::from(is_cta);
                    let q_ptr = arg_ptr(args, 0)?;
                    let cache_ptr = arg_ptr(args, 1)?;
                    let s_ptr = arg_ptr(args, 2)?;
                    let p_ptr = arg_ptr(args, 3)?;
                    let st_ptr = arg_ptr(args, 4)?;
                    let cnt_ptr = arg_ptr(args, 5)?;
                    let out_ptr = arg_ptr(args, 6)?;
                    let n_heads = arg_u32(args, 7 + tail)? as usize;
                    let latent = arg_u32(args, 8 + tail)? as usize;
                    let max_tok = arg_u32(args, 9 + tail)? as usize;
                    let ms_stride = arg_u32(args, 10 + tail)? as usize;
                    let kq_scale = arg_f32(args, 11 + tail)?;
                    let k_cols = arg_u32(args, 12 + tail)? as usize;
                    if is_cta {
                        assert_eq!(block, [32, MLA_CTA_HEADS, 1]);
                        assert_eq!(
                            grid,
                            [
                                ceil_div_u32(n_heads as u32, MLA_CTA_HEADS),
                                k_cols as u32,
                                1
                            ]
                        );
                        assert_eq!(arg_u32(args, 14)?, 1, "runtime always writes Q8_1");
                    }
                    let q = self.read_f32(q_ptr, k_cols * n_heads * latent)?;
                    let cache = self.read_u16(cache_ptr, cache_ptr.byte_len() / 2)?;
                    let sids = self.read_u32(s_ptr, k_cols)?;
                    let pos = self.read_u32(p_ptr, k_cols)?;
                    let slots: Vec<DsaColumnSlot> = sids
                        .iter()
                        .zip(pos.iter())
                        .map(|(&slot_id, &position)| DsaColumnSlot {
                            slot_id: slot_id as usize,
                            position: position as usize,
                        })
                        .collect();
                    let sel_toks = self.read_u32(st_ptr, k_cols * ms_stride)?;
                    let sel_cnts = self.read_u32(cnt_ptr, k_cols)?;
                    let mut out = vec![0.0_f32; k_cols * n_heads * latent];
                    ieee_mla_attend(
                        &q, &cache, &slots, &sel_toks, &sel_cnts, n_heads, latent, max_tok,
                        ms_stride, kq_scale, &mut out,
                    )
                    .map_err(|_| BackendError::InvalidCapability("mla_attend"))?;
                    self.write_f32(out_ptr, &out)?;
                    if is_cta {
                        let row_b = q8_1_row_bytes(latent)
                            .map_err(|_| BackendError::InvalidCapability("q8_1_row_bytes"))?;
                        let rows = k_cols * n_heads;
                        let mut y = vec![0_u8; rows * row_b];
                        for r in 0..rows {
                            quantize_q8_1_row(
                                &out[r * latent..(r + 1) * latent],
                                &mut y[r * row_b..(r + 1) * row_b],
                            )
                            .map_err(|_| BackendError::InvalidCapability("quantize_q8_1_row"))?;
                        }
                        self.write_bytes(arg_ptr(args, 7)?, &y)?;
                    }
                    Ok(())
                }
                other => {
                    let _ = other;
                    Err(BackendError::InvalidCapability("unknown mock GPU kernel"))
                }
            }
        }

        fn synchronize(&self, _stream: StreamHandle) -> Result<(), BackendError> {
            self.sync_count.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    impl GpuDeviceBackend for MockGpuDevice {
        fn target(&self) -> &dyn DeviceTarget {
            &self.target
        }

        fn capabilities(&self) -> &DeviceCapabilities {
            &self.caps
        }

        fn compiler(&self) -> &dyn DeviceCodeCompiler {
            &self.compiler
        }

        fn kernel_prelude(&self) -> &'static str {
            ""
        }

        fn multiprocessor_count(&self) -> u32 {
            self.multiprocessors
        }

        fn upload_readonly_weight(&mut self, bytes: &[u8]) -> Result<DevicePtr, BackendError> {
            let ptr = self.alloc_device(bytes.len())?;
            self.copy_host_to_device(ptr, bytes)?;
            DevicePtr::new_read_only(ptr.raw(), ptr.byte_len())
        }
    }

    fn test_units() -> Result<[KernelUnit; 5], Box<dyn std::error::Error>> {
        Ok([
            KernelUnit::new("glm_mmvq.cu", "// mock")?,
            KernelUnit::new("glm_small.cu", "// mock")?,
            KernelUnit::new("glm_kda.cu", "// mock")?,
            KernelUnit::new("glm_mla_indexer.cu", "// mock")?,
            KernelUnit::new("glm_moe_tile.cu", "// mock")?,
        ])
    }

    fn det_f32(len: usize, seed: u64, lo: f32, hi: f32) -> Box<[f32]> {
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1_u64 << 24) as f32);
            out.push(lo + u * (hi - lo));
        }
        out.into_boxed_slice()
    }

    fn det_q8(
        rows: usize,
        cols: usize,
        seed: u64,
    ) -> Result<Box<[u8]>, Box<dyn std::error::Error>> {
        let vals = det_f32(rows * cols, seed, -0.25, 0.25);
        let blocks_per_row = cols / QK8_0;
        let mut out = vec![0_u8; rows * blocks_per_row * Q8_0_BLOCK_BYTES];
        for b in 0..(rows * blocks_per_row) {
            quantize_q8_0_block(
                &vals[b * QK8_0..(b + 1) * QK8_0],
                &mut out[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES],
            )?;
        }
        Ok(out.into_boxed_slice())
    }

    fn mock_tiny_config_with_experts(
        num_experts: usize,
        experts_per_tok: usize,
    ) -> Result<Glm5Config, Box<dyn std::error::Error>> {
        let hidden = 32usize;
        let mixers = vec![Glm5Mixer::Kda, Glm5Mixer::Kda, Glm5Mixer::Dsa];
        let spec = Glm5Spec::new(hidden, mixers, 1, 0, 1e-6, 1e-6, 10)?;
        let kda = KdaSpec::new(2, 32, GateForm::LowerBoundSigmoid { bound: -5.0 }, 1e-6)?;
        let mla = MlaSpec::new(2, 32, 64, 32, 32, 1e-6)?;
        let indexer = IndexerSpec::new(2, 32, 4, 8, 1e-5)?;
        let ffn = Glm5FfnSpec::new(
            32,
            num_experts,
            experts_per_tok,
            32,
            32,
            2.5,
            vec![7.0; 3],
            vec![7.0; 3],
        )?;
        Ok(Glm5Config::new(
            spec,
            64,
            128,
            false,
            vec![60],
            kda,
            mla,
            indexer,
            ffn,
        )?)
    }

    fn mock_tiny_config() -> Result<Glm5Config, Box<dyn std::error::Error>> {
        mock_tiny_config_with_experts(4, 2)
    }

    struct MockSyntheticWeights {
        config: Glm5Config,
        embed: Box<[f32]>,
        output_norm: Box<[f32]>,
        lm_head: Box<[u8]>,
        attn_norm: Box<[f32]>,
        ffn_norm: Box<[f32]>,
        hc_attn_fn: Box<[u8]>,
        hc_attn: McHyperConnection,
        hc_ffn_fn: Box<[u8]>,
        hc_ffn: McHyperConnection,
        kda_q: Box<[u8]>,
        kda_k: Box<[u8]>,
        kda_v: Box<[u8]>,
        kda_fa: Box<[u8]>,
        kda_fb: Box<[u8]>,
        kda_beta: Box<[u8]>,
        kda_ga: Box<[u8]>,
        kda_gb: Box<[u8]>,
        kda_out: Box<[u8]>,
        kda_conv_q: Box<[f32]>,
        kda_conv_k: Box<[f32]>,
        kda_conv_v: Box<[f32]>,
        kda_dt_bias: Box<[f32]>,
        kda_a: Box<[f32]>,
        kda_norm: Box<[f32]>,
        mla_qa: Box<[u8]>,
        mla_qb: Box<[u8]>,
        mla_kva: Box<[u8]>,
        mla_kb: Box<[u8]>,
        mla_vb: Box<[u8]>,
        mla_out: Box<[u8]>,
        mla_qa_norm: Box<[f32]>,
        mla_kva_norm: Box<[f32]>,
        idx_qb: Box<[u8]>,
        idx_k: Box<[u8]>,
        idx_gate: Box<[u8]>,
        idx_k_norm: Box<[f32]>,
        idx_k_bias: Box<[f32]>,
        idx_proj: Box<[f32]>,
        idx_ape: Box<[f32]>,
        dense_gate: Box<[u8]>,
        dense_up: Box<[u8]>,
        dense_down: Box<[u8]>,
        router_w: Box<[f32]>,
        router_b: Box<[f32]>,
        exp_gate: Box<[u8]>,
        exp_up: Box<[u8]>,
        exp_down: Box<[u8]>,
        sh_gate: Box<[u8]>,
        sh_up: Box<[u8]>,
        sh_down: Box<[u8]>,
        ops: SequentialMatrixOps,
    }

    impl MockSyntheticWeights {
        fn new(config: Glm5Config) -> Result<Self, Box<dyn std::error::Error>> {
            let h = config.hidden();
            let hc_dim = h * HC_STREAMS;
            let inner = config.kda().inner();
            let kd = config.kda().head_dim();
            let heads = config.kda().heads();
            let mla = config.mla();
            let idx = config.indexer();
            let exps = config.num_experts();
            let hc_attn = McHyperConnection::new(
                config.spec(),
                &det_f32(3, 1, 0.05, 0.15),
                &det_f32(HC_MIX, 2, -0.2, 0.2),
            )?;
            let hc_ffn = McHyperConnection::new(
                config.spec(),
                &det_f32(3, 3, 0.05, 0.15),
                &det_f32(HC_MIX, 4, -0.2, 0.2),
            )?;
            Ok(Self {
                embed: det_f32(config.vocab_size() * h, 10, -0.5, 0.5),
                output_norm: det_f32(h, 11, 0.8, 1.2),
                lm_head: det_q8(config.vocab_size(), h, 12)?,
                attn_norm: det_f32(h, 13, 0.8, 1.2),
                ffn_norm: det_f32(h, 14, 0.8, 1.2),
                hc_attn_fn: det_q8(HC_MIX, hc_dim, 15)?,
                hc_attn,
                hc_ffn_fn: det_q8(HC_MIX, hc_dim, 16)?,
                hc_ffn,
                kda_q: det_q8(inner, h, 20)?,
                kda_k: det_q8(inner, h, 21)?,
                kda_v: det_q8(inner, h, 22)?,
                kda_fa: det_q8(kd, h, 23)?,
                kda_fb: det_q8(inner, kd, 24)?,
                kda_beta: det_q8(heads, h, 25)?,
                kda_ga: det_q8(kd, h, 26)?,
                kda_gb: det_q8(inner, kd, 27)?,
                kda_out: det_q8(h, inner, 28)?,
                kda_conv_q: det_f32(KDA_CONV_KERNEL * inner, 29, -0.2, 0.2),
                kda_conv_k: det_f32(KDA_CONV_KERNEL * inner, 30, -0.2, 0.2),
                kda_conv_v: det_f32(KDA_CONV_KERNEL * inner, 31, -0.2, 0.2),
                kda_dt_bias: det_f32(inner, 32, -0.1, 0.1),
                kda_a: det_f32(heads, 33, -1.5, -0.3),
                kda_norm: det_f32(kd, 34, 0.8, 1.2),
                mla_qa: det_q8(mla.q_rank(), h, 40)?,
                mla_qb: det_q8(mla.heads() * mla.key_dim(), mla.q_rank(), 41)?,
                mla_kva: det_q8(mla.latent(), h, 42)?,
                mla_kb: det_q8(mla.heads() * mla.latent(), mla.key_dim(), 43)?,
                mla_vb: det_q8(mla.heads() * mla.value_dim(), mla.latent(), 44)?,
                mla_out: det_q8(h, mla.heads() * mla.value_dim(), 45)?,
                mla_qa_norm: det_f32(mla.q_rank(), 46, 0.8, 1.2),
                mla_kva_norm: det_f32(mla.latent(), 47, 0.8, 1.2),
                idx_qb: det_q8(idx.heads() * idx.head_dim(), mla.q_rank(), 48)?,
                idx_k: det_q8(idx.head_dim(), h, 49)?,
                idx_gate: det_q8(idx.head_dim(), h, 50)?,
                idx_k_norm: det_f32(idx.head_dim(), 51, 0.8, 1.2),
                idx_k_bias: det_f32(idx.head_dim(), 52, -0.05, 0.05),
                idx_proj: det_f32(idx.heads() * h, 53, -0.1, 0.1),
                idx_ape: det_f32(idx.pool() * idx.head_dim(), 54, -0.1, 0.1),
                dense_gate: det_q8(config.dense_ffn(), h, 60)?,
                dense_up: det_q8(config.dense_ffn(), h, 61)?,
                dense_down: det_q8(h, config.dense_ffn(), 62)?,
                router_w: det_f32(exps * h, 70, -0.4, 0.4),
                router_b: det_f32(exps, 71, -0.05, 0.05),
                exp_gate: det_q8(exps * config.expert_ffn(), h, 72)?,
                exp_up: det_q8(exps * config.expert_ffn(), h, 73)?,
                exp_down: det_q8(exps * h, config.expert_ffn(), 74)?,
                sh_gate: det_q8(config.shared_ffn(), h, 75)?,
                sh_up: det_q8(config.shared_ffn(), h, 76)?,
                sh_down: det_q8(h, config.shared_ffn(), 77)?,
                config,
                ops: SequentialMatrixOps,
            })
        }
    }

    fn q8_dot(bytes: &[u8]) -> DotMatrix<'_> {
        DotMatrix::new(DotWeight::Q8_0, bytes)
    }

    impl Glm5WeightProvider for MockSyntheticWeights {
        fn config(&self) -> &Glm5Config {
            &self.config
        }

        fn embed_token(&self, token_id: u32, dst: &mut [f32]) -> Result<(), Glm5RunnerError> {
            let h = self.config.hidden();
            let row = token_id as usize;
            dst.copy_from_slice(&self.embed[row * h..(row + 1) * h]);
            Ok(())
        }

        fn trunk_layer_and_ops(
            &mut self,
            layer: usize,
        ) -> Result<(Glm5TrunkLayerWeights<'_>, &mut dyn Glm5MatrixOps), Glm5RunnerError> {
            let mixer = match self.config.spec().mixers()[layer] {
                Glm5Mixer::Kda => Glm5MixerWeights::Kda(KdaWeights {
                    q: q8_dot(&self.kda_q),
                    k: q8_dot(&self.kda_k),
                    v: q8_dot(&self.kda_v),
                    q_conv: &self.kda_conv_q,
                    k_conv: &self.kda_conv_k,
                    v_conv: &self.kda_conv_v,
                    f_a: q8_dot(&self.kda_fa),
                    f_b: q8_dot(&self.kda_fb),
                    dt_bias: &self.kda_dt_bias,
                    ssm_a: &self.kda_a,
                    beta: q8_dot(&self.kda_beta),
                    g_a: q8_dot(&self.kda_ga),
                    g_b: q8_dot(&self.kda_gb),
                    norm: &self.kda_norm,
                    out: q8_dot(&self.kda_out),
                }),
                Glm5Mixer::Dsa => Glm5MixerWeights::Dsa {
                    mla: MlaWeights {
                        q_a: q8_dot(&self.mla_qa),
                        q_a_norm: &self.mla_qa_norm,
                        q_b: q8_dot(&self.mla_qb),
                        kv_a: q8_dot(&self.mla_kva),
                        kv_a_norm: &self.mla_kva_norm,
                        k_b: q8_dot(&self.mla_kb),
                        v_b: q8_dot(&self.mla_vb),
                        out: q8_dot(&self.mla_out),
                    },
                    indexer: IndexerWeights {
                        q_b: q8_dot(&self.idx_qb),
                        k: q8_dot(&self.idx_k),
                        k_norm: &self.idx_k_norm,
                        k_norm_bias: &self.idx_k_bias,
                        proj: &self.idx_proj,
                        gate: q8_dot(&self.idx_gate),
                        ape: &self.idx_ape,
                    },
                },
            };
            let h = self.config.hidden();
            let ffn = match self.config.spec().ffn(layer) {
                Some(Glm5Ffn::Dense) => Glm5FfnWeights::Dense(SwiGlu::new(
                    q8_dot(&self.dense_gate),
                    q8_dot(&self.dense_up),
                    q8_dot(&self.dense_down),
                    h,
                    self.config.dense_ffn(),
                    7.0,
                )?),
                Some(Glm5Ffn::Moe) => {
                    let router = Glm5Router::new(
                        &self.router_w,
                        &self.router_b,
                        h,
                        self.config.experts_per_tok(),
                        self.config.routed_scale(),
                    )?;
                    let exps = self.config.num_experts();
                    let routed = RoutedExperts::new(
                        ExpertStack::new(DotWeight::Q8_0, &self.exp_gate, exps)?,
                        ExpertStack::new(DotWeight::Q8_0, &self.exp_up, exps)?,
                        ExpertStack::new(DotWeight::Q8_0, &self.exp_down, exps)?,
                        h,
                        self.config.expert_ffn(),
                        7.0,
                    )?;
                    let shared = SwiGlu::new(
                        q8_dot(&self.sh_gate),
                        q8_dot(&self.sh_up),
                        q8_dot(&self.sh_down),
                        h,
                        self.config.shared_ffn(),
                        7.0,
                    )?;
                    Glm5FfnWeights::Moe(Glm5Moe::new(router, routed, shared)?)
                }
                None => return Err(Glm5RunnerError::LayerKindMismatch { layer }),
            };
            Ok((
                Glm5TrunkLayerWeights {
                    hc_attn_fn: q8_dot(&self.hc_attn_fn),
                    hc_attn: self.hc_attn,
                    attn_norm: &self.attn_norm,
                    mixer,
                    hc_ffn_fn: q8_dot(&self.hc_ffn_fn),
                    hc_ffn: self.hc_ffn,
                    ffn_norm: &self.ffn_norm,
                    ffn,
                },
                &mut self.ops,
            ))
        }

        fn output_norm(&self) -> &[f32] {
            &self.output_norm
        }

        fn lm_head_matrix(&self) -> Option<DotMatrix<'_>> {
            Some(q8_dot(&self.lm_head))
        }

        fn project_lm_head(
            &mut self,
            hidden: &[f32],
            xq_scratch: &mut [u8],
            logits_out: &mut [f32],
        ) -> Result<(), Glm5RunnerError> {
            q8_dot(&self.lm_head).mat_vec_with_scratch(hidden, xq_scratch, logits_out)?;
            Ok(())
        }
    }

    /// Bounded 2-slot host bank resolver exercising real eviction and multi-run splitting.
    #[derive(Debug)]
    struct MockBankResolver {
        bank_buf: Arc<Mutex<Vec<u8>>>,
        n_slots: usize,
        slot_stride: usize,
        gate_bytes: Vec<u8>,
        up_bytes: Vec<u8>,
        down_bytes: Vec<u8>,
        gate_exp_len: usize,
        up_exp_len: usize,
        down_exp_len: usize,
        up_off: usize,
        down_off: usize,
        fills: Arc<Mutex<u64>>,
    }

    impl Glm5GpuBankResolver for MockBankResolver {
        fn retain_and_resolve_slots(
            &self,
            _layer: usize,
            expert_ids: &[u32],
            top_k: usize,
            from_col: usize,
            out_slots: &mut [u32],
        ) -> Result<usize, Glm5RunnerError> {
            let n_cols = expert_ids.len() / top_k;
            // Pack as many consecutive columns as fit in `n_slots` unique experts.
            let mut resident: Vec<u32> = Vec::new();
            let mut run = 0usize;
            for c in from_col..n_cols {
                let col_exps = &expert_ids[c * top_k..(c + 1) * top_k];
                let mut next_res = resident.clone();
                for &e in col_exps {
                    if !next_res.contains(&e) {
                        next_res.push(e);
                    }
                }
                if next_res.len() > self.n_slots {
                    break;
                }
                resident = next_res;
                run += 1;
            }
            assert!(run >= 1, "single column experts must fit in bank slots");
            let mut buf = self.bank_buf.lock().unwrap_or_else(|e| e.into_inner());
            for (slot, &exp) in resident.iter().enumerate() {
                let e = exp as usize;
                let base = slot * self.slot_stride;
                buf[base..base + self.gate_exp_len].copy_from_slice(
                    &self.gate_bytes[e * self.gate_exp_len..(e + 1) * self.gate_exp_len],
                );
                buf[base + self.up_off..base + self.up_off + self.up_exp_len].copy_from_slice(
                    &self.up_bytes[e * self.up_exp_len..(e + 1) * self.up_exp_len],
                );
                buf[base + self.down_off..base + self.down_off + self.down_exp_len]
                    .copy_from_slice(
                        &self.down_bytes[e * self.down_exp_len..(e + 1) * self.down_exp_len],
                    );
            }
            *self.fills.lock().unwrap_or_else(|e| e.into_inner()) += 1;
            for r in 0..run {
                let c = from_col + r;
                for k in 0..top_k {
                    let e = expert_ids[c * top_k + k];
                    let slot = resident
                        .iter()
                        .position(|&x| x == e)
                        .ok_or(Glm5RunnerError::InvalidSnapshot)?;
                    out_slots[r * top_k + k] = slot as u32;
                }
            }
            Ok(run)
        }
    }

    struct MockGpuProvider {
        host: MockSyntheticWeights,
        executor: Glm5GpuExecutor<MockGpuDevice>,
    }

    type FillCounter = Arc<Mutex<u64>>;

    impl MockGpuProvider {
        fn build(
            config: Glm5Config,
            max_seq_len: usize,
            initial_slots: usize,
            policy: Glm5GpuPrefillPolicy,
            bank_mapped: bool,
        ) -> Result<(Self, Option<FillCounter>), Box<dyn std::error::Error>> {
            let max_scratch_cols = max_seq_len.clamp(MAX_DECODE_COLUMNS, 64);
            Self::build_with_scratch_cols(
                config,
                max_seq_len,
                initial_slots,
                max_scratch_cols,
                policy,
                bank_mapped,
            )
        }

        fn build_with_scratch_cols(
            config: Glm5Config,
            max_seq_len: usize,
            initial_slots: usize,
            max_scratch_cols: usize,
            policy: Glm5GpuPrefillPolicy,
            bank_mapped: bool,
        ) -> Result<(Self, Option<FillCounter>), Box<dyn std::error::Error>> {
            let host = MockSyntheticWeights::new(config.clone())?;
            let mut dev = MockGpuDevice::new()?;
            let units = test_units()?;
            let kernels = Glm5GpuKernels::compile_and_load(&mut dev, &units)?;

            let up_f32 =
                |dev: &mut MockGpuDevice, v: &[f32]| -> Result<GpuF32Tensor, BackendError> {
                    let mut bytes = Vec::with_capacity(v.len() * 4);
                    for &x in v {
                        bytes.extend_from_slice(&x.to_le_bytes());
                    }
                    Ok(GpuF32Tensor {
                        ptr: dev.upload_readonly_weight(&bytes)?,
                        elems: v.len(),
                    })
                };
            let up_q8 = |dev: &mut MockGpuDevice,
                         b: &[u8],
                         in_dim: usize,
                         out_dim: usize|
             -> Result<GpuQuantMatrix, BackendError> {
                Ok(GpuQuantMatrix {
                    ptr: dev.upload_readonly_weight(b)?,
                    weight: IeeeDotWeight::Q8_0,
                    in_dim,
                    out_dim,
                })
            };

            let h = config.hidden();
            let hc_dim = h * HC_STREAMS;
            let kda = config.kda();
            let mla = config.mla();
            let idx = config.indexer();

            let mut resolver: Option<Box<dyn Glm5GpuBankResolver>> = None;
            let mut fills_counter: Option<Arc<Mutex<u64>>> = None;
            let bank_meta = if bank_mapped {
                let n_slots = 2usize; // Force eviction + multi-run splitting (4 experts, top_k=2).
                let gate_exp_len = host.exp_gate.len() / config.num_experts();
                let up_exp_len = host.exp_up.len() / config.num_experts();
                let down_exp_len = host.exp_down.len() / config.num_experts();
                let up_off = gate_exp_len;
                let down_off = up_off + up_exp_len;
                let slot_stride = down_off + down_exp_len;
                let bank_buf = Arc::new(Mutex::new(vec![0_u8; n_slots * slot_stride]));
                let bank_ptr = dev.register_shared_bank(Arc::clone(&bank_buf))?;
                let fills = Arc::new(Mutex::new(0_u64));
                fills_counter = Some(Arc::clone(&fills));
                resolver = Some(Box::new(MockBankResolver {
                    bank_buf,
                    n_slots,
                    slot_stride,
                    gate_bytes: host.exp_gate.to_vec(),
                    up_bytes: host.exp_up.to_vec(),
                    down_bytes: host.exp_down.to_vec(),
                    gate_exp_len,
                    up_exp_len,
                    down_exp_len,
                    up_off,
                    down_off,
                    fills,
                }));
                Some((
                    bank_ptr,
                    slot_stride as u64,
                    up_off,
                    down_off,
                    n_slots * slot_stride,
                ))
            } else {
                None
            };

            let mut layers = Vec::with_capacity(config.spec().layers());
            for il in 0..config.spec().layers() {
                let mixer = match config.spec().mixers()[il] {
                    Glm5Mixer::Kda => Glm5GpuMixerWeights::Kda(Glm5GpuKdaWeights {
                        q: up_q8(&mut dev, &host.kda_q, h, kda.inner())?,
                        k: up_q8(&mut dev, &host.kda_k, h, kda.inner())?,
                        v: up_q8(&mut dev, &host.kda_v, h, kda.inner())?,
                        q_conv: up_f32(&mut dev, &host.kda_conv_q)?,
                        k_conv: up_f32(&mut dev, &host.kda_conv_k)?,
                        v_conv: up_f32(&mut dev, &host.kda_conv_v)?,
                        f_a: up_q8(&mut dev, &host.kda_fa, h, kda.head_dim())?,
                        f_b: up_q8(&mut dev, &host.kda_fb, kda.head_dim(), kda.inner())?,
                        dt_bias: up_f32(&mut dev, &host.kda_dt_bias)?,
                        ssm_a: up_f32(&mut dev, &host.kda_a)?,
                        beta: up_q8(&mut dev, &host.kda_beta, h, kda.heads())?,
                        g_a: up_q8(&mut dev, &host.kda_ga, h, kda.head_dim())?,
                        g_b: up_q8(&mut dev, &host.kda_gb, kda.head_dim(), kda.inner())?,
                        norm: up_f32(&mut dev, &host.kda_norm)?,
                        out: up_q8(&mut dev, &host.kda_out, kda.inner(), h)?,
                    }),
                    Glm5Mixer::Dsa => {
                        let k_b = up_q8(
                            &mut dev,
                            &host.mla_kb,
                            mla.key_dim(),
                            mla.heads() * mla.latent(),
                        )?;
                        let v_b = up_q8(
                            &mut dev,
                            &host.mla_vb,
                            mla.latent(),
                            mla.heads() * mla.value_dim(),
                        )?;
                        Glm5GpuMixerWeights::Dsa(Glm5GpuDsaWeights {
                            q_a: up_q8(&mut dev, &host.mla_qa, h, mla.q_rank())?,
                            q_a_norm: up_f32(&mut dev, &host.mla_qa_norm)?,
                            q_b: up_q8(
                                &mut dev,
                                &host.mla_qb,
                                mla.q_rank(),
                                mla.heads() * mla.key_dim(),
                            )?,
                            kv_a: up_q8(&mut dev, &host.mla_kva, h, mla.latent())?,
                            kv_a_norm: up_f32(&mut dev, &host.mla_kva_norm)?,
                            k_b_head_stride_bytes: (host.mla_kb.len() / mla.heads()) as u64,
                            k_b,
                            v_b_head_stride_bytes: (host.mla_vb.len() / mla.heads()) as u64,
                            v_b,
                            out: up_q8(&mut dev, &host.mla_out, mla.heads() * mla.value_dim(), h)?,
                            idx_q_b: up_q8(
                                &mut dev,
                                &host.idx_qb,
                                mla.q_rank(),
                                idx.heads() * idx.head_dim(),
                            )?,
                            idx_k: up_q8(&mut dev, &host.idx_k, h, idx.head_dim())?,
                            idx_k_norm: up_f32(&mut dev, &host.idx_k_norm)?,
                            idx_k_norm_bias: up_f32(&mut dev, &host.idx_k_bias)?,
                            idx_gate: up_q8(&mut dev, &host.idx_gate, h, idx.head_dim())?,
                            idx_proj: up_f32(&mut dev, &host.idx_proj)?,
                            idx_ape: up_f32(&mut dev, &host.idx_ape)?,
                        })
                    }
                };
                let ffn = match config.spec().ffn(il) {
                    Some(Glm5Ffn::Dense) => Glm5GpuFfnWeights::Dense(Glm5GpuSwiGlu {
                        gate: up_q8(&mut dev, &host.dense_gate, h, config.dense_ffn())?,
                        up: up_q8(&mut dev, &host.dense_up, h, config.dense_ffn())?,
                        down: up_q8(&mut dev, &host.dense_down, config.dense_ffn(), h)?,
                        limit: 7.0,
                    }),
                    Some(Glm5Ffn::Moe) => {
                        let routed = if let Some((bptr, stride, up_off, down_off, total)) =
                            bank_meta
                        {
                            Glm5GpuMoeWeights::BankMapped {
                                layer: il,
                                gate_base: bptr.slice(0, total)?,
                                up_base: bptr.slice(up_off, total - up_off)?,
                                down_base: bptr.slice(down_off, total - down_off)?,
                                gate_weight: IeeeDotWeight::Q8_0,
                                up_weight: IeeeDotWeight::Q8_0,
                                down_weight: IeeeDotWeight::Q8_0,
                                slot_stride_bytes: stride,
                            }
                        } else {
                            let exps = config.num_experts();
                            Glm5GpuMoeWeights::Contiguous {
                                gate: up_q8(
                                    &mut dev,
                                    &host.exp_gate,
                                    h,
                                    exps * config.expert_ffn(),
                                )?,
                                up: up_q8(&mut dev, &host.exp_up, h, exps * config.expert_ffn())?,
                                down: up_q8(
                                    &mut dev,
                                    &host.exp_down,
                                    config.expert_ffn(),
                                    exps * h,
                                )?,
                                gate_stride_bytes: (host.exp_gate.len() / exps) as u64,
                                up_stride_bytes: (host.exp_up.len() / exps) as u64,
                                down_stride_bytes: (host.exp_down.len() / exps) as u64,
                            }
                        };
                        Glm5GpuFfnWeights::Moe {
                            router_w: up_f32(&mut dev, &host.router_w)?,
                            router_bias: up_f32(&mut dev, &host.router_b)?,
                            routed_scale: config.routed_scale(),
                            exp_limit: 7.0,
                            routed,
                            shared: Glm5GpuSwiGlu {
                                gate: up_q8(&mut dev, &host.sh_gate, h, config.shared_ffn())?,
                                up: up_q8(&mut dev, &host.sh_up, h, config.shared_ffn())?,
                                down: up_q8(&mut dev, &host.sh_down, config.shared_ffn(), h)?,
                                limit: 7.0,
                            },
                        }
                    }
                    None => unreachable!(),
                };
                layers.push(Glm5GpuLayerWeights {
                    hc_attn_fn: up_q8(&mut dev, &host.hc_attn_fn, hc_dim, HC_MIX)?,
                    hc_attn_scale: up_f32(&mut dev, host.hc_attn.scale())?,
                    hc_attn_base: up_f32(&mut dev, host.hc_attn.base())?,
                    attn_norm: up_f32(&mut dev, &host.attn_norm)?,
                    mixer,
                    hc_ffn_fn: up_q8(&mut dev, &host.hc_ffn_fn, hc_dim, HC_MIX)?,
                    hc_ffn_scale: up_f32(&mut dev, host.hc_ffn.scale())?,
                    hc_ffn_base: up_f32(&mut dev, host.hc_ffn.base())?,
                    ffn_norm: up_f32(&mut dev, &host.ffn_norm)?,
                    ffn,
                });
            }

            let weights = Glm5GpuWeights {
                layers,
                output_norm: up_f32(&mut dev, &host.output_norm)?,
                lm_head: up_q8(&mut dev, &host.lm_head, h, config.vocab_size())?,
            };
            let executor = Glm5GpuExecutor::new(
                dev,
                config,
                max_seq_len,
                initial_slots,
                max_scratch_cols,
                policy,
                kernels,
                weights,
                resolver,
            )?;
            Ok((Self { host, executor }, fills_counter))
        }
    }

    impl Glm5WeightProvider for MockGpuProvider {
        fn config(&self) -> &Glm5Config {
            self.host.config()
        }

        fn embed_token(&self, token_id: u32, dst: &mut [f32]) -> Result<(), Glm5RunnerError> {
            self.host.embed_token(token_id, dst)
        }

        fn trunk_layer_and_ops(
            &mut self,
            layer: usize,
        ) -> Result<(Glm5TrunkLayerWeights<'_>, &mut dyn Glm5MatrixOps), Glm5RunnerError> {
            self.host.trunk_layer_and_ops(layer)
        }

        fn output_norm(&self) -> &[f32] {
            self.host.output_norm()
        }

        fn lm_head_matrix(&self) -> Option<DotMatrix<'_>> {
            self.host.lm_head_matrix()
        }

        fn gpu_trunk(&self) -> Option<&dyn Glm5GpuTrunk> {
            Some(&self.executor)
        }

        fn gpu_trunk_mut(&mut self) -> Option<&mut dyn Glm5GpuTrunk> {
            Some(&mut self.executor)
        }

        fn project_lm_head(
            &mut self,
            hidden: &[f32],
            _xq_scratch: &mut [u8],
            logits_out: &mut [f32],
        ) -> Result<(), Glm5RunnerError> {
            self.executor.project_lm_head_gpu(hidden, logits_out)
        }
    }

    #[test]
    fn gpu_executor_matches_ieee_oracle_zero_bits_both_prefill_orders()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = mock_tiny_config()?;
        let prompt: Vec<u32> = (0..12).map(|i| ((i * 5 + 3) % 64) as u32).collect();

        for policy in [
            Glm5GpuPrefillPolicy::default(),
            Glm5GpuPrefillPolicy::IeeeLane32Only,
        ] {
            let (mut gpu_w, _) = MockGpuProvider::build(cfg.clone(), 64, 2, policy, false)?;
            let mut ref_w = MockSyntheticWeights::new(cfg.clone())?;
            let mut runner = Glm5Runner::new_gpu_boxed(cfg.clone(), 64, KvPrecision::F16)?;
            runner.set_stage_digests_enabled(true);
            let mut oracle = Glm5IeeeReferenceRunner::new_boxed(cfg.clone(), 64, 2, policy)?;

            let gpu_pre = runner
                .forward_prefill_chunk(&mut gpu_w, &prompt, true)?
                .ok_or("missing prefill logits")?
                .to_vec();
            let ref_pre = oracle.forward_prefill_slot(&mut ref_w, 0, &prompt, true)?;
            assert_eq!(runner.stage_digests(), oracle.stage_digests());
            assert_eq!(fork_fnv1a64_f32(&gpu_pre), fork_fnv1a64_f32(&ref_pre));

            match policy {
                Glm5GpuPrefillPolicy::IeeeInt8Tile { .. } => {
                    assert!(gpu_w.executor.backend().int8_tile_launches > 0);
                }
                Glm5GpuPrefillPolicy::IeeeLane32Only => {
                    assert_eq!(gpu_w.executor.backend().int8_tile_launches, 0);
                    assert!(gpu_w.executor.backend().mmvq_launches > 0);
                }
            }

            let mut tok = argmax_token(&gpu_pre)?;
            for _ in 0..8 {
                let gl = runner
                    .forward_decode_batch(&mut gpu_w, &mut [], &[tok])?
                    .to_vec();
                let rl = oracle.forward_decode_batch(&mut ref_w, &[0], &[tok], true)?;
                assert_eq!(fork_fnv1a64_f32(&gl), fork_fnv1a64_f32(&rl));
                assert_eq!(runner.stage_digests(), oracle.stage_digests());
                tok = argmax_token(&gl)?;
            }
        }
        Ok(())
    }

    #[test]
    fn executor_refuses_kda_head_dim_wider_than_the_kernels_stage()
    -> Result<(), Box<dyn std::error::Error>> {
        let spec = Glm5Spec::new(
            32,
            vec![Glm5Mixer::Kda, Glm5Mixer::Dsa],
            1,
            0,
            1e-6,
            1e-6,
            10,
        )?;
        let kda = KdaSpec::new(2, 288, GateForm::LowerBoundSigmoid { bound: -5.0 }, 1e-6)?;
        let mla = MlaSpec::new(2, 32, 64, 32, 32, 1e-6)?;
        let indexer = IndexerSpec::new(2, 32, 4, 8, 1e-5)?;
        let ffn = Glm5FfnSpec::new(32, 4, 2, 32, 32, 2.5, vec![7.0; 2], vec![7.0; 2])?;
        let cfg = Glm5Config::new(spec, 64, 128, false, vec![60], kda, mla, indexer, ffn)?;
        let Err(err) = MockGpuProvider::build(cfg, 8, 1, Glm5GpuPrefillPolicy::default(), false)
        else {
            return Err("KDA head_dim 288 must be refused at executor build".into());
        };
        assert!(err.to_string().contains("head_dim <= 256"), "{err}");
        Ok(())
    }

    #[test]
    fn gpu_runner_column_plan_4_streams_and_swap_sequence_zero_bits()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = mock_tiny_config()?;
        let policy = Glm5GpuPrefillPolicy::default();
        let prompts: [Vec<u32>; 4] = [
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            vec![11, 12, 13, 14, 15, 16],
            vec![21, 22, 23, 24, 25, 26, 27],
            vec![31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41],
        ];

        // Solo reference runs.
        let mut ref_w = MockSyntheticWeights::new(cfg.clone())?;
        let mut solo_first = [0_u32; 4];
        let mut solo_step_hashes = [[0_u64; 4]; 6];
        for s in 0..4 {
            let mut oracle = Glm5IeeeReferenceRunner::new_boxed(cfg.clone(), 64, 1, policy)?;
            let pre = oracle.forward_prefill_slot(&mut ref_w, 0, &prompts[s], false)?;
            let mut tok = argmax_token(&pre)?;
            solo_first[s] = tok;
            for step_row in &mut solo_step_hashes {
                let l = oracle.forward_decode_batch(&mut ref_w, &[0], &[tok], false)?;
                step_row[s] = fork_fnv1a64_f32(&l);
                tok = argmax_token(&l)?;
            }
        }

        // Batched 4-stream GPU run using ColumnPlan (`forward_decode_batch`) + O(1) `swap_sequence`.
        let (mut gpu_w, _) = MockGpuProvider::build(cfg.clone(), 64, 4, policy, false)?;
        let mut runner = Glm5Runner::new_gpu_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut parked = [
            runner.new_sequence()?,
            runner.new_sequence()?,
            runner.new_sequence()?,
        ];

        let mut cur_toks = [0_u32; 4];
        let l0 = runner
            .forward_prefill_chunk(&mut gpu_w, &prompts[0], true)?
            .ok_or("slot 0 prefill")?
            .to_vec();
        cur_toks[0] = argmax_token(&l0)?;
        assert_eq!(cur_toks[0], solo_first[0]);

        for s in 1..4 {
            runner.swap_sequence(&mut parked[s - 1])?;
            let ls = runner
                .forward_prefill_chunk(&mut gpu_w, &prompts[s], true)?
                .ok_or("slot prefill")?
                .to_vec();
            cur_toks[s] = argmax_token(&ls)?;
            assert_eq!(cur_toks[s], solo_first[s]);
            runner.swap_sequence(&mut parked[s - 1])?;
        }

        let vocab = cfg.vocab_size();
        for expected_hashes in &solo_step_hashes {
            let batch_logits = runner
                .forward_decode_batch(&mut gpu_w, &mut parked, &cur_toks)?
                .to_vec();
            for (s, cur_tok) in cur_toks.iter_mut().enumerate() {
                let slice = &batch_logits[s * vocab..(s + 1) * vocab];
                assert_eq!(fork_fnv1a64_f32(slice), expected_hashes[s]);
                *cur_tok = argmax_token(slice)?;
            }
        }
        Ok(())
    }

    #[test]
    fn gpu_runner_checkpoints_n_mod_4_verify_batch_and_state_io_roundtrip()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = mock_tiny_config()?;
        let policy = Glm5GpuPrefillPolicy::IeeeLane32Only;
        let (mut gpu_w, _) = MockGpuProvider::build(cfg.clone(), 64, 2, policy, false)?;
        let mut runner = Glm5Runner::new_gpu_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        assert!(runner.supports_checkpoints(&gpu_w));

        // Test every `N mod 4` phase (4, 5, 6, 7).
        for n in 4usize..=7usize {
            runner.reset(&mut gpu_w)?;
            let prefix: Vec<u32> = (0..n).map(|i| ((i * 7 + 2) % 64) as u32).collect();
            let _ = runner.forward_prefill_chunk(&mut gpu_w, &prefix, true)?;
            let ckpt = runner.capture_checkpoint(&gpu_w, None)?;
            assert_eq!(Glm5Runner::checkpoint_position(&ckpt), n);

            let ref_logits = runner
                .forward_decode_batch(&mut gpu_w, &mut [], &[19])?
                .to_vec();
            let _ = runner.forward_decode_batch(&mut gpu_w, &mut [], &[23])?;
            let _ = runner.forward_decode_batch(&mut gpu_w, &mut [], &[29])?;

            runner.restore_checkpoint(&mut gpu_w, &ckpt)?;
            assert_eq!(runner.trunk_position(), n);
            let restored_logits = runner
                .forward_decode_batch(&mut gpu_w, &mut [], &[19])?
                .to_vec();
            assert_eq!(
                fork_fnv1a64_f32(&ref_logits),
                fork_fnv1a64_f32(&restored_logits)
            );
        }

        // Verify `forward_verify_batch` + `restore_trunk` (speculative rollback).
        runner.reset(&mut gpu_w)?;
        let _ = runner.forward_prefill_chunk(&mut gpu_w, &[1, 2, 3, 4, 5], true)?;
        let mut snap = runner.allocate_trunk_snapshot()?;
        runner.forward_verify_batch(&mut gpu_w, &[10, 11, 12], &mut snap)?;
        let verify_col0 = runner.project_logits(&mut gpu_w, 0)?.to_vec();
        let verify_col1 = runner.project_logits(&mut gpu_w, 1)?.to_vec();
        runner.restore_trunk(&mut gpu_w, &snap)?;
        // `snap` captured post-column-0 state (after token 10, so trunk_position == 6).
        assert_eq!(runner.trunk_position(), 6);
        let next_col1 = runner
            .forward_decode_batch(&mut gpu_w, &mut [], &[11])?
            .to_vec();
        assert_eq!(fork_fnv1a64_f32(&next_col1), fork_fnv1a64_f32(&verify_col1));
        assert!(verify_col0.iter().all(|v| v.is_finite()));

        // Verify full `FWES` `write_state` / `read_state` round-trip.
        let mut buf = Vec::new();
        runner.write_state(&gpu_w, None, &mut buf)?;
        let next_ref = runner
            .forward_decode_batch(&mut gpu_w, &mut [], &[37])?
            .to_vec();

        let (mut gpu_w2, _) = MockGpuProvider::build(cfg.clone(), 64, 2, policy, false)?;
        let mut runner2 = Glm5Runner::new_gpu_boxed(cfg, 64, KvPrecision::F16)?;
        runner2.read_state(&mut gpu_w2, &mut Cursor::new(buf))?;
        let next_restored = runner2
            .forward_decode_batch(&mut gpu_w2, &mut [], &[37])?
            .to_vec();
        assert_eq!(
            fork_fnv1a64_f32(&next_ref),
            fork_fnv1a64_f32(&next_restored)
        );
        Ok(())
    }

    #[test]
    fn gpu_executor_bank_mapped_moe_eviction_matches_oracle_zero_bits()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = mock_tiny_config()?;
        let policy = Glm5GpuPrefillPolicy::default();
        let prompt: Vec<u32> = (0..12).map(|i| ((i * 9 + 1) % 64) as u32).collect();

        let (mut gpu_w, fills) = MockGpuProvider::build(cfg.clone(), 64, 2, policy, true)?;
        let mut ref_w = MockSyntheticWeights::new(cfg.clone())?;
        let mut runner = Glm5Runner::new_gpu_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        runner.set_stage_digests_enabled(true);
        let mut oracle = Glm5IeeeReferenceRunner::new_boxed(cfg, 64, 2, policy)?;

        let gp = runner
            .forward_prefill_chunk(&mut gpu_w, &prompt, true)?
            .ok_or("missing prefill logits")?
            .to_vec();
        let rp = oracle.forward_prefill_slot(&mut ref_w, 0, &prompt, true)?;
        assert_eq!(runner.stage_digests(), oracle.stage_digests());
        assert_eq!(fork_fnv1a64_f32(&gp), fork_fnv1a64_f32(&rp));

        let mut tok = argmax_token(&gp)?;
        for _ in 0..6 {
            let gl = runner
                .forward_decode_batch(&mut gpu_w, &mut [], &[tok])?
                .to_vec();
            let rl = oracle.forward_decode_batch(&mut ref_w, &[0], &[tok], false)?;
            assert_eq!(fork_fnv1a64_f32(&gl), fork_fnv1a64_f32(&rl));
            tok = argmax_token(&gl)?;
        }

        let fill_count = *fills
            .ok_or("missing fills counter")?
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        assert!(
            fill_count >= 2,
            "expected multiple bank fills/evictions across 12-token prefill + 6 decode steps, got {fill_count}"
        );
        assert!(gpu_w.executor.backend().sync_count.load(Ordering::Relaxed) >= fill_count);
        Ok(())
    }

    #[test]
    fn gpu_slot_pool_reclaims_mode_guards_and_transactional_arena_growth()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = mock_tiny_config()?;
        let mut runner = Glm5Runner::new_gpu_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        assert_eq!(runner.cache().gpu_slot_id(), 0);

        // Slot IDs are reclaimed on `SeqState<Glm5Cache>` drop.
        let s1 = runner.new_sequence()?;
        let s2 = runner.new_sequence()?;
        assert_eq!(s1.cache().gpu_slot_id(), 1);
        assert_eq!(s2.cache().gpu_slot_id(), 2);
        drop(s1);
        let s_reused = runner.new_sequence()?;
        assert_eq!(s_reused.cache().gpu_slot_id(), 1);
        drop(s2);
        drop(s_reused);

        // Direct `Glm5Cache` snapshot methods reject GPU-authoritative caches.
        let mut snap = runner.allocate_trunk_snapshot()?;
        assert!(matches!(
            crate::cache::LayerCache::capture_trunk_snapshot(runner.cache(), &mut snap),
            Err(Glm5RunnerError::AccelRollbackUnsupported)
        ));
        assert!(matches!(
            runner.cache().capture_prefix_snapshot(),
            Err(Glm5RunnerError::AccelRollbackUnsupported)
        ));

        // GPU runner rejects CPU weights; CPU runner rejects GPU weights.
        let mut cpu_w = MockSyntheticWeights::new(cfg.clone())?;
        assert!(!runner.supports_checkpoints(&cpu_w));
        assert!(matches!(
            runner.forward_prefill_chunk(&mut cpu_w, &[1, 2], true),
            Err(Glm5RunnerError::AccelStateMismatch)
        ));
        assert!(matches!(
            runner.reset(&mut cpu_w),
            Err(Glm5RunnerError::AccelStateMismatch)
        ));

        let (mut gpu_w, _) =
            MockGpuProvider::build(cfg.clone(), 64, 1, Glm5GpuPrefillPolicy::default(), false)?;
        let mut cpu_runner = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        assert!(!cpu_runner.supports_checkpoints(&gpu_w));
        assert!(matches!(
            cpu_runner.forward_prefill_chunk(&mut gpu_w, &[1, 2], true),
            Err(Glm5RunnerError::AccelStateMismatch)
        ));

        // Transactional `ensure_slot`: mid-growth OOM leaves arena capacity and allocation count intact.
        let mut dev = MockGpuDevice::new()?;
        let mut arena = Glm5GpuStateArena::alloc(&mut dev, &cfg, 64, 1)?;
        let allocs_before = dev.allocs.len();
        dev.fail_after_allocs = Some(2); // Fail partway through growing 2 KDA + 1 DSA layers.
        assert!(arena.ensure_slot(&mut dev, 3).is_err());
        assert_eq!(arena.slot_capacity, 1);
        assert_eq!(dev.allocs.len(), allocs_before);

        // Once memory is available, growth succeeds cleanly and frees old buffers.
        dev.fail_after_allocs = None;
        arena.ensure_slot(&mut dev, 3)?;
        assert!(arena.slot_capacity >= 4);
        assert_eq!(dev.allocs.len(), allocs_before);

        // Recycled `GpuSlotPool` slot must NOT leak dirty KDA state when used without `reset()`.
        let (mut gpu_w_recycle, _) =
            MockGpuProvider::build(cfg.clone(), 64, 2, Glm5GpuPrefillPolicy::default(), false)?;
        let mut rec_runner = Glm5Runner::new_gpu_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut dirty_seq = rec_runner.new_sequence()?;
        assert_eq!(dirty_seq.cache().gpu_slot_id(), 1);
        rec_runner.swap_sequence(&mut dirty_seq)?;
        // Advance slot 1 with non-trivial tokens so its GPU KDA conv/state VRAM is non-zero.
        let _ = rec_runner.forward_columns(&mut gpu_w_recycle, &[5, 11, 17, 23, 29])?;
        rec_runner.swap_sequence(&mut dirty_seq)?;
        // Drop without calling `reset()` — returns slot 1 to `GpuSlotPool` with dirty VRAM.
        drop(dirty_seq);

        let mut recycled_seq = rec_runner.new_sequence()?;
        assert_eq!(recycled_seq.cache().gpu_slot_id(), 1);
        rec_runner.swap_sequence(&mut recycled_seq)?;
        // At `seq_len == 0`, `capture_prefix_snapshot_with_weights` returns all-zero KDA & empty DSA.
        let empty_snap = rec_runner.capture_prefix_snapshot_with_weights(&gpu_w_recycle)?;
        assert_eq!(empty_snap.seq_len(), 0);
        for kda in empty_snap.kda_layers() {
            assert!(kda.conv_windows.iter().all(|&v| v == 0.0));
            assert!(kda.recurrent_state.iter().all(|&v| v == 0.0));
        }
        // Advancing the recycled slot via `forward_columns` without `reset()` matches a fresh slot bit-for-bit.
        let test_prompt = [3_u32, 7, 13, 19];
        let recycled_logits = rec_runner
            .forward_columns(&mut gpu_w_recycle, &test_prompt)?
            .to_vec();
        rec_runner.swap_sequence(&mut recycled_seq)?;
        // Fresh slot 0 (never used yet) produces identical bits.
        let fresh_logits = rec_runner
            .forward_columns(&mut gpu_w_recycle, &test_prompt)?
            .to_vec();
        assert_eq!(
            fork_fnv1a64_f32(&recycled_logits),
            fork_fnv1a64_f32(&fresh_logits)
        );
        // Also verify recycled slot starting via `forward_decode_batch` at position 0 clears dirty VRAM.
        drop(recycled_seq);
        let recycled_dec = rec_runner.new_sequence()?;
        assert_eq!(recycled_dec.cache().gpu_slot_id(), 1);
        let vocab = cfg.vocab_size();
        let dec_batch = rec_runner
            .forward_decode_batch(&mut gpu_w_recycle, &mut [recycled_dec], &[2, 9])?
            .to_vec();
        let mut oracle = Glm5IeeeReferenceRunner::new_boxed(
            cfg.clone(),
            64,
            1,
            Glm5GpuPrefillPolicy::default(),
        )?;
        let fresh_tok9 = oracle.forward_decode_batch(&mut cpu_w, &[0], &[9], false)?;
        assert_eq!(
            fork_fnv1a64_f32(&dec_batch[vocab..2 * vocab]),
            fork_fnv1a64_f32(&fresh_tok9)
        );

        // Direct `Glm5GpuTrunk` guards: duplicate `slot_ids` and `pos >= max_seq_len` are rejected.
        let h = cfg.hidden();
        let zeros_emb = vec![0.0_f32; 2 * h];
        let mut z_trunk = vec![0.0_f32; 2 * h];
        let mut z_hc = vec![0.0_f32; 2 * h];
        let mut z_logits = vec![0.0_f32; 2 * vocab];
        let mut z_ties = [(0_u64, 0_u64); 2];
        assert!(matches!(
            gpu_w_recycle.executor.forward_decode_batch_slots(
                &[0, 0],
                &[0, 0],
                &zeros_emb,
                &mut z_trunk,
                &mut z_hc,
                &mut z_logits,
                &mut z_ties,
                None,
            ),
            Err(Glm5RunnerError::InvalidSnapshot)
        ));
        assert!(matches!(
            gpu_w_recycle.executor.forward_decode_batch_slots(
                &[0, 1],
                &[0, 64],
                &zeros_emb,
                &mut z_trunk,
                &mut z_hc,
                &mut z_logits,
                &mut z_ties,
                None,
            ),
            Err(Glm5RunnerError::Cache(CacheError::SequenceFull { .. }))
        ));
        assert!(matches!(
            gpu_w_recycle.executor.forward_prefill_slot(
                0,
                63,
                &zeros_emb,
                &mut z_trunk,
                &mut z_hc[..h],
                None,
                None,
            ),
            Err(Glm5RunnerError::Cache(CacheError::SequenceFull { .. }))
        ));
        Ok(())
    }

    #[test]
    fn gpu_executor_zero_sync_pipeline_counts_h2d_d2h_and_fused_kernels()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = mock_tiny_config()?;
        let prompt: Vec<u32> = (0..12).map(|i| ((i * 5 + 3) % 64) as u32).collect();

        // 1. Default policy (`IeeeInt8Tile` on wide prefill, `multi_gemv` + `head_gemv` +
        //    `moe_gemv_gate_up` on decode) — verify 1 H2D + 1 D2H per pass.
        let (mut gpu_w, _) =
            MockGpuProvider::build(cfg.clone(), 64, 4, Glm5GpuPrefillPolicy::default(), false)?;
        let mut runner = Glm5Runner::new_gpu_boxed(cfg.clone(), 64, KvPrecision::F16)?;

        gpu_w.executor.backend().reset_transfer_counters();
        let pre_logits = runner
            .forward_prefill_chunk(&mut gpu_w, &prompt, true)?
            .ok_or("missing prefill logits")?
            .to_vec();
        assert_eq!(
            gpu_w.executor.backend().h2d_count.load(Ordering::Relaxed),
            1
        );
        assert_eq!(
            gpu_w.executor.backend().d2h_count.load(Ordering::Relaxed),
            1
        );
        assert!(gpu_w.executor.backend().head_int8_tile_launches > 0);
        assert!(gpu_w.executor.backend().moe_int8_tile_launches > 0);
        assert!(gpu_w.executor.backend().kda_prefill_prep_launches > 0);
        assert!(gpu_w.executor.backend().kda_prefill_recurrence_launches > 0);
        assert!(gpu_w.executor.backend().kda_prefill_out_q8_1_launches > 0);
        assert!(gpu_w.executor.backend().mla_scores_f32_launches > 0);
        assert!(gpu_w.executor.backend().mla_combine_q8_1_launches > 0);
        assert!(gpu_w.executor.backend().gemm_f32_scaled_tiled_launches > 0);

        let tok = argmax_token(&pre_logits)?;
        gpu_w.executor.backend().reset_transfer_counters();
        let _ = runner.forward_decode_batch(&mut gpu_w, &mut [], &[tok])?;
        assert_eq!(
            gpu_w.executor.backend().h2d_count.load(Ordering::Relaxed),
            1
        );
        assert_eq!(
            gpu_w.executor.backend().d2h_count.load(Ordering::Relaxed),
            1
        );
        // Tiny config dims (`out_dim <= 64`, `end_last <= 258`) stay below `fill_ctas = 80`
        // and intentionally dispatch adaptive 1-row/warp `gemv`/`multi_gemv` + `gemv_f32_scaled`.
        assert_eq!(gpu_w.executor.backend().gemv_k1_launches, 0);
        assert_eq!(gpu_w.executor.backend().multi_gemv_k1_launches, 0);
        assert!(gpu_w.executor.backend().mmvq_launches > 0);
        assert!(gpu_w.executor.backend().multi_gemv_launches > 0);
        assert!(gpu_w.executor.backend().gemv_f32_scaled_launches > 0);
        assert!(gpu_w.executor.backend().head_gemv_k1_launches > 0);
        assert!(gpu_w.executor.backend().moe_gate_up_swiglu_launches > 0);
        assert!(gpu_w.executor.backend().moe_down_accum_launches > 0);
        assert!(gpu_w.executor.backend().hc_combine_rms_norm_launches > 0);
        assert!(gpu_w.executor.backend().quantize_two_launches > 0);
        assert!(gpu_w.executor.backend().kda_step_batch_q8_1_launches > 0);
        assert!(gpu_w.executor.backend().indexer_push_seq_launches > 0);

        // Single-token `forward_columns` also uses 1 H2D + 1 D2H (no extra `project_lm_head_gpu`
        // bounce).
        gpu_w.executor.backend().reset_transfer_counters();
        let _ = runner.forward_columns(&mut gpu_w, &[tok])?;
        assert_eq!(
            gpu_w.executor.backend().h2d_count.load(Ordering::Relaxed),
            1
        );
        assert_eq!(
            gpu_w.executor.backend().d2h_count.load(Ordering::Relaxed),
            1
        );

        // 2. `IeeeLane32Only` prefill (`k = 12`): 1 H2D + 1 D2H and zero `int8_tile` launches.
        let (mut gpu_l32, _) = MockGpuProvider::build(
            cfg.clone(),
            64,
            2,
            Glm5GpuPrefillPolicy::IeeeLane32Only,
            false,
        )?;
        let mut r_l32 = Glm5Runner::new_gpu_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        gpu_l32.executor.backend().reset_transfer_counters();
        let _ = r_l32.forward_prefill_chunk(&mut gpu_l32, &prompt, true)?;
        assert_eq!(
            gpu_l32.executor.backend().h2d_count.load(Ordering::Relaxed),
            1
        );
        assert_eq!(
            gpu_l32.executor.backend().d2h_count.load(Ordering::Relaxed),
            1
        );
        assert_eq!(gpu_l32.executor.backend().int8_tile_launches, 0);
        assert!(gpu_l32.executor.backend().multi_gemv_launches > 0);
        assert!(gpu_l32.executor.backend().head_gemv_launches > 0);
        assert!(gpu_l32.executor.backend().moe_gate_up_swiglu_launches > 0);
        assert!(gpu_l32.executor.backend().moe_down_accum_launches > 0);

        // 3. Host bucket packer handles > 512 bank slot indices and 64-pair tile splitting cleanly.
        let mut high_slots = vec![1024_u32; 66];
        high_slots.extend_from_slice(&[700, 999, 700]);
        let mut packed = Vec::new();
        let tiles = pack_host_moe_tile_buckets(&high_slots, &mut packed);
        assert_eq!(tiles, 4);
        let mut words = vec![0_u32; packed.len() / 4];
        le_bytes_to_u32_slice(&packed, &mut words)?;
        let n_pairs = high_slots.len();
        assert_eq!(&words[n_pairs..n_pairs + tiles], &[700, 999, 1024, 1024]);
        assert_eq!(&words[n_pairs + tiles..n_pairs + 2 * tiles], &[0, 2, 3, 67]);
        assert_eq!(
            &words[n_pairs + 2 * tiles..n_pairs + 3 * tiles],
            &[2, 1, 64, 2]
        );
        assert_eq!(words[n_pairs + 3 * tiles], 4);

        // 4. Scratch aliasing: all 4 sublayer phases share the same arena base, `y_q8_1_alt` is
        //    distinct from `y_q8_1`, and `estimate_glm5_gpu_scratch_bytes` matches exactly.
        let s = &gpu_w.executor.scratch;
        assert_eq!(s.q_proj.raw(), s.q_absorbed.raw());
        assert_eq!(s.q_proj.raw(), s.ffn_gate.raw());
        assert_eq!(s.q_proj.raw(), s.router_logits.raw());
        assert_eq!(s.kda_o_scratch.raw(), s.f_proj.raw());
        assert_eq!(s.kda_gated.raw(), s.kda_q_prep.raw());
        assert_eq!(s.q_a_raw.raw(), s.mla_scores.raw());
        assert_eq!(s.q_proj.raw() % (SCRATCH_SLICE_ALIGN as u64), 0);
        assert_ne!(s.y_q8_1.raw(), s.y_q8_1_alt.raw());
        assert_eq!(
            estimate_glm5_gpu_scratch_bytes(&cfg, 64, gpu_w.executor.max_scratch_cols())?,
            gpu_w.executor.scratch_device_bytes()
        );
        Ok(())
    }

    #[test]
    fn gpu_executor_moe_int8_tile_occupancy_gate_matches_oracle_zero_bits()
    -> Result<(), Box<dyn std::error::Error>> {
        let policy = Glm5GpuPrefillPolicy::IeeeInt8Tile { min_cols: 16 };

        // Boundary checks on `use_moe_int8_tile`.
        assert!(policy.use_int8_tile(20));
        assert!(!policy.use_moe_int8_tile(20, 16, 2)); // 20 * 2 = 40 < 16 * 4 = 64
        assert!(policy.use_moe_int8_tile(20, 4, 2)); // 20 * 2 = 40 >= 4 * 4 = 16
        assert!(!policy.use_moe_int8_tile(15, 4, 2)); // fails `use_int8_tile(15)`
        assert!(policy.use_moe_int8_tile(16, 4, 2)); // 16 * 2 = 32 >= 16
        assert!(!policy.use_moe_int8_tile(143, 288, 8)); // 1144 < 1152
        assert!(policy.use_moe_int8_tile(144, 288, 8)); // 1152 >= 1152
        assert!(!Glm5GpuPrefillPolicy::IeeeLane32Only.use_moe_int8_tile(512, 4, 2));

        let prompt: Vec<u32> = (0..20).map(|i| ((i * 7 + 5) % 64) as u32).collect();

        // Case 1: 16 experts, top_k = 2, k = 20 -> dense/head use `IeeeInt8Tile`, routed MoE
        // falls back to `IeeeLane32` GEMV (tested for both Contiguous and BankMapped MoE).
        // Case 2: 4 experts, top_k = 2, k = 20 -> both dense/head and routed MoE use
        // `IeeeInt8Tile` (tested for both Contiguous and BankMapped MoE).
        for (n_experts, expect_moe_int8_tile) in [(16usize, false), (4usize, true)] {
            let cfg = mock_tiny_config_with_experts(n_experts, 2)?;
            for bank_mapped in [false, true] {
                let (mut gpu_w, _) =
                    MockGpuProvider::build(cfg.clone(), 64, 2, policy, bank_mapped)?;
                let mut ref_w = MockSyntheticWeights::new(cfg.clone())?;
                let mut runner = Glm5Runner::new_gpu_boxed(cfg.clone(), 64, KvPrecision::F16)?;
                runner.set_stage_digests_enabled(true);
                let mut oracle = Glm5IeeeReferenceRunner::new_boxed(cfg.clone(), 64, 2, policy)?;

                let gpu_pre = runner
                    .forward_prefill_chunk(&mut gpu_w, &prompt, true)?
                    .ok_or("missing prefill logits")?
                    .to_vec();
                let ref_pre = oracle.forward_prefill_slot(&mut ref_w, 0, &prompt, true)?;

                assert_eq!(runner.stage_digests(), oracle.stage_digests());
                assert_eq!(fork_fnv1a64_f32(&gpu_pre), fork_fnv1a64_f32(&ref_pre));
                assert!(
                    gpu_pre
                        .iter()
                        .zip(ref_pre.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "n_experts={n_experts} bank_mapped={bank_mapped}: non-zero bit diff"
                );

                let backend = gpu_w.executor.backend();
                assert!(backend.int8_tile_launches > 0);
                assert!(backend.head_int8_tile_launches > 0);
                if expect_moe_int8_tile {
                    assert!(backend.moe_int8_tile_launches > 0);
                    assert_eq!(backend.moe_gate_up_swiglu_launches, 0);
                    assert_eq!(backend.moe_down_accum_launches, 0);
                    assert_eq!(backend.moe_gemv_gate_up_launches, 0);
                } else {
                    assert_eq!(backend.moe_int8_tile_launches, 0);
                    assert!(backend.moe_gate_up_swiglu_launches > 0);
                    assert!(backend.moe_down_accum_launches > 0);
                }
            }
        }

        // Verify `n_rows >= 64` prefill dispatches `fwe_glm_rms_norm_q8_1_warp` bit-exact.
        let cfg = mock_tiny_config()?;
        let prompt64: Vec<u32> = (0..64).map(|i| ((i * 11 + 3) % 64) as u32).collect();
        let (mut gpu_w, _) =
            MockGpuProvider::build(cfg.clone(), 64, 1, Glm5GpuPrefillPolicy::default(), false)?;
        let mut ref_w = MockSyntheticWeights::new(cfg.clone())?;
        let mut runner = Glm5Runner::new_gpu_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut oracle =
            Glm5IeeeReferenceRunner::new_boxed(cfg, 64, 1, Glm5GpuPrefillPolicy::default())?;
        let gpu_pre = runner
            .forward_prefill_chunk(&mut gpu_w, &prompt64, true)?
            .ok_or("missing 64-col prefill logits")?
            .to_vec();
        let ref_pre = oracle.forward_prefill_slot(&mut ref_w, 0, &prompt64, false)?;
        assert_eq!(fork_fnv1a64_f32(&gpu_pre), fork_fnv1a64_f32(&ref_pre));
        assert!(gpu_w.executor.backend().rms_norm_warp_launches > 0);
        Ok(())
    }

    #[test]
    fn gpu_executor_single_token_prefill_multistrip_mla_k1_gate_and_scratch()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = mock_tiny_config()?;
        let policy = Glm5GpuPrefillPolicy::default();

        // 1. `forward_prefill_slot` with `1` token dispatches `kda_step_batch_q8_1` (0
        //    `kda_prefill_prep` and 0 `indexer_cache_push_and_fold_seq` launches), while `> 1`
        //    tokens dispatches the 3-stage parallel KDA prefill pipeline with 0 differing bits.
        {
            let (mut gpu_w, _) = MockGpuProvider::build(cfg.clone(), 64, 2, policy, false)?;
            let mut ref_w = MockSyntheticWeights::new(cfg.clone())?;
            let mut runner = Glm5Runner::new_gpu_boxed(cfg.clone(), 64, KvPrecision::F16)?;
            let mut oracle = Glm5IeeeReferenceRunner::new_boxed(cfg.clone(), 64, 2, policy)?;

            let gpu_one = runner
                .forward_prefill_chunk(&mut gpu_w, &[7], true)?
                .ok_or("missing 1-token prefill logits")?
                .to_vec();
            let ref_one = oracle.forward_prefill_slot(&mut ref_w, 0, &[7], false)?;
            assert_eq!(fork_fnv1a64_f32(&gpu_one), fork_fnv1a64_f32(&ref_one));
            assert!(
                gpu_one
                    .iter()
                    .zip(ref_one.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            assert!(gpu_w.executor.backend().kda_step_batch_q8_1_launches > 0);
            assert_eq!(gpu_w.executor.backend().kda_prefill_prep_launches, 0);
            assert_eq!(gpu_w.executor.backend().kda_prefill_recurrence_launches, 0);
            assert_eq!(gpu_w.executor.backend().kda_prefill_out_q8_1_launches, 0);
            assert_eq!(gpu_w.executor.backend().indexer_push_seq_launches, 0);
            assert!(gpu_w.executor.backend().gemv_f32_scaled_launches > 0);
            assert_eq!(gpu_w.executor.backend().gemm_f32_scaled_tiled_launches, 0);

            // Follow with a 5-token chunk on the same slot (starting from non-zero state!):
            // must dispatch the 3-stage KDA prefill pipeline and match the oracle bit-for-bit.
            let next5 = [11u32, 17, 23, 29, 31];
            let gpu_next = runner
                .forward_prefill_chunk(&mut gpu_w, &next5, true)?
                .ok_or("missing 5-token continuation logits")?
                .to_vec();
            let ref_next = oracle.forward_prefill_slot(&mut ref_w, 0, &next5, false)?;
            assert_eq!(fork_fnv1a64_f32(&gpu_next), fork_fnv1a64_f32(&ref_next));
            assert!(
                gpu_next
                    .iter()
                    .zip(ref_next.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            assert_eq!(gpu_w.executor.backend().kda_prefill_prep_launches, 2);
            assert_eq!(gpu_w.executor.backend().kda_prefill_recurrence_launches, 2);
            assert_eq!(gpu_w.executor.backend().kda_prefill_out_q8_1_launches, 2);
            assert_eq!(gpu_w.executor.backend().indexer_push_seq_launches, 1);
            assert!(gpu_w.executor.backend().gemm_f32_scaled_tiled_launches > 0);
        }

        // 2. `forward_prefill_slot` with `> 64` tokens (`75` tokens in one chunk,
        //    `max_scratch_cols = 80`) exercises multi-strip (`MLA_PARALLEL_STRIP_COLS = 64`)
        //    `mla_scores_f32` + `mla_combine_q8_1` with 0 differing bits vs reference oracle.
        {
            let prompt75: Vec<u32> = (0..75).map(|i| ((i * 7 + 5) % 64) as u32).collect();
            let (mut gpu_w, _) =
                MockGpuProvider::build_with_scratch_cols(cfg.clone(), 96, 1, 80, policy, false)?;
            let mut ref_w = MockSyntheticWeights::new(cfg.clone())?;
            let mut runner = Glm5Runner::new_gpu_boxed(cfg.clone(), 96, KvPrecision::F16)?;
            let mut oracle = Glm5IeeeReferenceRunner::new_boxed(cfg.clone(), 96, 1, policy)?;

            let gpu_pre = runner
                .forward_prefill_chunk(&mut gpu_w, &prompt75, true)?
                .ok_or("missing 75-token prefill logits")?
                .to_vec();
            let ref_pre = oracle.forward_prefill_slot(&mut ref_w, 0, &prompt75, false)?;
            assert_eq!(fork_fnv1a64_f32(&gpu_pre), fork_fnv1a64_f32(&ref_pre));
            assert!(
                gpu_pre
                    .iter()
                    .zip(ref_pre.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            // 1 DSA layer x ceil_div(75, 64) = 2 strips -> exactly 2 launches each. One head
            // group x 75 columns stays below `fill_ctas = 80`, so the 8-head kernel stays idle.
            assert_eq!(gpu_w.executor.backend().mla_scores_f32_launches, 2);
            assert_eq!(gpu_w.executor.backend().mla_combine_q8_1_launches, 2);
            assert_eq!(gpu_w.executor.backend().mla_attend_cta_q8_1_launches, 0);
        }

        // 2b. A 90-token chunk gives a `1 x 90 >= 80` CTA grid: the 8-head LDS-shared
        //     `mla_attend_cta_q8_1` replaces the 2-stage pair, still with 0 differing bits.
        {
            let prompt90: Vec<u32> = (0..90).map(|i| ((i * 11 + 3) % 64) as u32).collect();
            let (mut gpu_w, _) =
                MockGpuProvider::build_with_scratch_cols(cfg.clone(), 128, 1, 96, policy, false)?;
            let mut ref_w = MockSyntheticWeights::new(cfg.clone())?;
            let mut runner = Glm5Runner::new_gpu_boxed(cfg.clone(), 128, KvPrecision::F16)?;
            let mut oracle = Glm5IeeeReferenceRunner::new_boxed(cfg.clone(), 128, 1, policy)?;
            let gpu_pre = runner
                .forward_prefill_chunk(&mut gpu_w, &prompt90, true)?
                .ok_or("missing 90-token prefill logits")?
                .to_vec();
            let ref_pre = oracle.forward_prefill_slot(&mut ref_w, 0, &prompt90, false)?;
            assert!(
                gpu_pre
                    .iter()
                    .zip(ref_pre.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            assert_eq!(gpu_w.executor.backend().mla_attend_cta_q8_1_launches, 1);
            assert_eq!(gpu_w.executor.backend().mla_scores_f32_launches, 0);
            assert_eq!(gpu_w.executor.backend().mla_combine_q8_1_launches, 0);

            // The following decode step is a 1-column launch and goes back to the 2-stage pair.
            let tok = argmax_token(&gpu_pre)?;
            let gl = runner
                .forward_decode_batch(&mut gpu_w, &mut [], &[tok])?
                .to_vec();
            let rl = oracle.forward_decode_batch(&mut ref_w, &[0], &[tok], false)?;
            assert!(
                gl.iter()
                    .zip(rl.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            assert_eq!(gpu_w.executor.backend().mla_scores_f32_launches, 1);
            assert_eq!(gpu_w.executor.backend().mla_combine_q8_1_launches, 1);
        }

        // 3. Large-`out_dim` (`>= 80 * 8 = 640`) verifies `gemv_k1` and `multi_gemv_k1` fire
        //    when the grid reaches `fill_ctas` (`4 x MOCK_MULTIPROCESSORS = 80`).
        {
            let hidden = 32usize;
            let mixers = vec![Glm5Mixer::Kda, Glm5Mixer::Dsa];
            let spec = Glm5Spec::new(hidden, mixers, 1, 0, 1e-6, 1e-6, 10)?;
            let kda = KdaSpec::new(8, 32, GateForm::LowerBoundSigmoid { bound: -5.0 }, 1e-6)?;
            let mla = MlaSpec::new(8, 32, 64, 32, 32, 1e-6)?;
            let indexer = IndexerSpec::new(2, 32, 4, 8, 1e-5)?;
            let ffn = Glm5FfnSpec::new(32, 4, 2, 32, 32, 2.5, vec![7.0; 2], vec![7.0; 2])?;
            let wide_cfg = Glm5Config::new(spec, 640, 32, false, vec![60], kda, mla, indexer, ffn)?;
            let (mut gpu_w, _) = MockGpuProvider::build(wide_cfg.clone(), 32, 1, policy, false)?;
            let mut ref_w = MockSyntheticWeights::new(wide_cfg.clone())?;
            let mut runner = Glm5Runner::new_gpu_boxed(wide_cfg.clone(), 32, KvPrecision::F16)?;
            let mut oracle = Glm5IeeeReferenceRunner::new_boxed(wide_cfg, 32, 1, policy)?;

            let gl = runner
                .forward_decode_batch(&mut gpu_w, &mut [], &[13])?
                .to_vec();
            let rl = oracle.forward_decode_batch(&mut ref_w, &[0], &[13], false)?;
            assert_eq!(fork_fnv1a64_f32(&gl), fork_fnv1a64_f32(&rl));
            // `lm_head` has `out_dim = 640` (`ceil_div(640, 8) = 80 >= 80`) -> `gemv_k1`,
            // KDA multi-proj has `3*256 + 32 + 8 + 32 = 840` (`ceil_div = 105 >= 80`) -> `multi_gemv_k1`.
            assert!(gpu_w.executor.backend().gemv_k1_launches > 0);
            assert!(gpu_w.executor.backend().multi_gemv_k1_launches > 0);
        }

        // 4. Production `GLM-5.3-Flash` at `max_cols = 2,048`: the KDA phase (with its prefill
        //    stage buffers) fits inside the MoE phase (`kda_end <= moe_end`), and the DSA phase
        //    with aliased pre/post-MLA regions plus strip-sized `mla_scores` is no larger than
        //    its slices laid out back to back without aliasing.
        {
            let prod_cfg = Glm5Config::glm5_3_flash()?;
            let max_seq_len = 131_072usize;
            let max_cols = 2_048usize;
            let layout = ScratchLayout::compute(&prod_cfg, max_seq_len, max_cols)?;
            let kda_end = [
                layout.q_proj,
                layout.k_proj,
                layout.v_proj,
                layout.f_low,
                layout.f_proj,
                layout.beta_proj,
                layout.g_low,
                layout.g_proj,
                layout.kda_gated,
                layout.kda_q_prep,
                layout.kda_k_prep,
                layout.kda_v_prep,
                layout.kda_decay_prep,
                layout.kda_beta_prep,
                layout.kda_o_scratch,
            ]
            .into_iter()
            .map(|s| s.offset + s.bytes)
            .max()
            .unwrap_or(0);
            let dsa_end = [
                layout.q_a_raw,
                layout.q_resid,
                layout.q_heads,
                layout.q_absorbed,
                layout.kv_raw,
                layout.latent_cur,
                layout.idx_q,
                layout.idx_k_raw,
                layout.idx_k,
                layout.idx_gate,
                layout.idx_w,
                layout.pool_scores,
                layout.selected_tokens,
                layout.selected_counts,
                layout.mla_scores,
                layout.mla_attn,
                layout.mla_values,
            ]
            .into_iter()
            .map(|s| s.offset + s.bytes)
            .max()
            .unwrap_or(0);
            let moe_end = layout.shared_down.offset + layout.shared_down.bytes;
            assert!(
                kda_end <= moe_end,
                "production KDA phase ({kda_end}) must fit inside MoE phase ({moe_end})"
            );
            // Every DSA slice except `mla_scores`, laid out back to back without aliasing.
            let mut unaliased_dsa_cur = ArenaCursor::default();
            let mla = prod_cfg.mla();
            let idx = prod_cfg.indexer();
            for elems in [
                max_cols * mla.q_rank(),
                max_cols * mla.q_rank(),
                max_cols * mla.heads() * mla.key_dim(),
                max_cols * mla.heads() * mla.latent(),
                max_cols * mla.latent(),
                max_cols * mla.latent(),
                max_cols * idx.heads() * idx.head_dim(),
                max_cols * idx.head_dim(),
                max_cols * idx.head_dim(),
                max_cols * idx.head_dim(),
                max_cols * idx.heads(),
                max_cols * layout.max_pools_stride,
                max_cols * layout.max_sel_stride,
                max_cols,
                max_cols * mla.heads() * mla.latent(),
                max_cols * mla.heads() * mla.value_dim(),
            ] {
                unaliased_dsa_cur.reserve_f32(elems)?;
            }
            let unaliased_sublayer_arena = unaliased_dsa_cur.total_bytes().max(moe_end);
            assert!(
                dsa_end <= unaliased_dsa_cur.total_bytes(),
                "production DSA phase ({dsa_end}) must not exceed its unaliased slices ({})",
                unaliased_dsa_cur.total_bytes()
            );
            assert!(
                layout.sublayer_arena_bytes <= unaliased_sublayer_arena,
                "production sublayer arena ({}) must not exceed the unaliased layout ({unaliased_sublayer_arena})",
                layout.sublayer_arena_bytes
            );
            assert_eq!(
                estimate_glm5_gpu_scratch_bytes(&prod_cfg, max_seq_len, max_cols)?,
                layout.total_device_bytes
            );
        }

        // 5. Device-class `fill_ctas` scaling: HIP multiplies 2-CU WGPs by 4 (`20 -> 80`), while
        //    CUDA multiplies individual SMs by 1 (`132 -> 132 <= 256` CTAs for `out_dim = 4096`
        //    16-row/CTA K=1 GEMV).
        assert_eq!(fill_ctas_per_multiprocessor(DeviceKind::Hip) * 20, 80);
        assert_eq!(fill_ctas_per_multiprocessor(DeviceKind::Cuda) * 132, 132);
        assert!(ceil_div_u32(4_096, 16) >= fill_ctas_per_multiprocessor(DeviceKind::Cuda) * 132);

        // 6. Deferred `GLM_MLA_SEL_OVERFLOW_STATUS` (`0xffff_fffe`) surfaces the specific launch
        //    bound error without committing partial trunk, mean or tie outputs.
        {
            let cfg = mock_tiny_config()?;
            let (mut gpu_w, _) = MockGpuProvider::build(cfg.clone(), 32, 1, policy, false)?;
            gpu_w.executor.backend_mut().inject_mla_sel_overflow = true;
            let embed = vec![0.125_f32; cfg.hidden()];
            let mut trunk_out = vec![-7.0_f32; cfg.hidden()];
            let mut hc_means = vec![-9.0_f32; cfg.hidden()];
            let mut ties = vec![42_u64; 1];
            let Err(err) = gpu_w.executor.run_trunk_chunk(
                &[0],
                &[0],
                &embed,
                false,
                &mut trunk_out,
                &mut hc_means,
                &mut ties,
                InPassLmHead::None,
                None,
            ) else {
                return Err("MLA selection overflow status must abort commit".into());
            };
            assert!(
                err.to_string()
                    .contains("MLA selection exceeded the launch bound"),
                "unexpected error: {err}"
            );
            assert!(trunk_out.iter().all(|&v| v == -7.0));
            assert!(hc_means.iter().all(|&v| v == -9.0));
            assert_eq!(ties, vec![42]);
        }
        Ok(())
    }
}
