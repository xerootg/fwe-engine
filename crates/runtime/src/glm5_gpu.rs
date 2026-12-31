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
use fwe_core::tensor::MAX_DECODE_COLUMNS;

use crate::cache::CacheError;
use crate::glm5_ieee_ref::Glm5GpuPrefillPolicy;
use crate::glm5_model::{
    Glm5GpuTrunk, Glm5KdaPrefixState, Glm5RunnerError, Glm5TrunkDsaFullUpload, Glm5TrunkKdaCompact,
};
use crate::stage_digest::{StageId, fork_fnv1a64_f32, fork_fnv1a64_update_f32};

const WARPS_PER_BLOCK: u32 = 4;
const ELEM_BLOCK_THREADS: u32 = 256;
const HC_COEFF_BLOCK_THREADS: u32 = 64;

const fn ceil_div_u32(n: u32, d: u32) -> u32 {
    n.saturating_add(d - 1) / d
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
    gemv: [FnHandle; 9],
    int8_tile: [FnHandle; 9],
    moe_gemv: [FnHandle; 9],
    gemv_f32_scaled: FnHandle,
    rms_norm: FnHandle,
    rms_norm_weighted: FnHandle,
    swiglu_clamp: FnHandle,
    hc_embed: FnHandle,
    hc_coefficients: FnHandle,
    hc_collapse: FnHandle,
    hc_combine: FnHandle,
    hc_mean: FnHandle,
    router_top_k: FnHandle,
    moe_accumulate_with_shared: FnHandle,
    kda_step_batch: FnHandle,
    kda_prefill_seq: FnHandle,
    mla_rms_norm_mul: FnHandle,
    indexer_k_norm: FnHandle,
    mla_latent_append_f16: FnHandle,
    indexer_cache_push_and_fold: FnHandle,
    indexer_score_pools: FnHandle,
    indexer_topk_select: FnHandle,
    mla_attend: FnHandle,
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

        Ok(Self {
            quantize_q8_1: dev.function(mmvq_mod, c"fwe_glm_quantize_q8_1")?,
            gemv,
            int8_tile,
            moe_gemv,
            gemv_f32_scaled: dev.function(small_mod, c"fwe_glm_gemv_f32_scaled")?,
            rms_norm: dev.function(small_mod, c"fwe_glm_rms_norm_f32")?,
            rms_norm_weighted: dev.function(small_mod, c"fwe_glm_rms_norm_weighted_f32")?,
            swiglu_clamp: dev.function(small_mod, c"fwe_glm_swiglu_clamp_f32")?,
            hc_embed: dev.function(small_mod, c"fwe_glm_hc_embed_f32")?,
            hc_coefficients: dev.function(small_mod, c"fwe_glm_hc_coefficients_f32")?,
            hc_collapse: dev.function(small_mod, c"fwe_glm_hc_collapse_f32")?,
            hc_combine: dev.function(small_mod, c"fwe_glm_hc_combine_f32")?,
            hc_mean: dev.function(small_mod, c"fwe_glm_hc_mean_f32")?,
            router_top_k: dev.function(small_mod, c"fwe_glm_router_top_k_f32")?,
            moe_accumulate_with_shared: dev
                .function(small_mod, c"fwe_glm_moe_accumulate_with_shared_f32")?,
            kda_step_batch: dev.function(kda_mod, c"fwe_glm_kda_step_batch")?,
            kda_prefill_seq: dev.function(kda_mod, c"fwe_glm_kda_prefill_seq")?,
            mla_rms_norm_mul: dev.function(mla_mod, c"fwe_glm_mla_rms_norm_mul")?,
            indexer_k_norm: dev.function(mla_mod, c"fwe_glm_indexer_k_norm")?,
            mla_latent_append_f16: dev.function(mla_mod, c"fwe_glm_mla_latent_append_f16")?,
            indexer_cache_push_and_fold: dev
                .function(mla_mod, c"fwe_glm_indexer_cache_push_and_fold")?,
            indexer_score_pools: dev.function(mla_mod, c"fwe_glm_indexer_score_pools")?,
            indexer_topk_select: dev.function(mla_mod, c"fwe_glm_indexer_topk_select")?,
            mla_attend: dev.function(mla_mod, c"fwe_glm_mla_attend")?,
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

#[derive(Debug)]
struct Glm5GpuScratch {
    max_cols: usize,
    max_pools_stride: usize,
    max_sel_stride: usize,
    iq2_grid: DevicePtr,
    iq3_grid: DevicePtr,
    mla_head_indices: DevicePtr,
    embed_in: DevicePtr,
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
    // KDA
    q_proj: DevicePtr,
    k_proj: DevicePtr,
    v_proj: DevicePtr,
    f_low: DevicePtr,
    f_proj: DevicePtr,
    beta_proj: DevicePtr,
    g_low: DevicePtr,
    g_proj: DevicePtr,
    kda_gated: DevicePtr,
    // DSA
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
    cut_tied_out: DevicePtr,
    error_out: DevicePtr,
    mla_attn: DevicePtr,
    mla_values: DevicePtr,
    // Dense FFN / MoE
    ffn_gate: DevicePtr,
    ffn_up: DevicePtr,
    ffn_act: DevicePtr,
    router_logits: DevicePtr,
    router_experts: DevicePtr,
    bank_slot_indices: DevicePtr,
    router_weights: DevicePtr,
    moe_gate: DevicePtr,
    moe_up: DevicePtr,
    moe_act: DevicePtr,
    moe_expert_outs: DevicePtr,
    shared_gate: DevicePtr,
    shared_up: DevicePtr,
    shared_act: DevicePtr,
    shared_out: DevicePtr,
    // Metadata & exit
    d_slot_ids: DevicePtr,
    d_positions: DevicePtr,
    d_hc_mean: DevicePtr,
    d_trunk_out: DevicePtr,
    d_logits: DevicePtr,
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
        let max_cols = max_cols.max(MAX_DECODE_COLUMNS);
        let hidden = config.hidden();
        let hc_dim = hidden * HC_STREAMS;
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
        let max_sel_stride = idx.pool_budget() * KPOOL_SIZE + (KPOOL_SIZE - 1);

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

        let mut mla_head_bytes = Vec::with_capacity(max_cols * mla.heads() * 4);
        for _ in 0..max_cols {
            for h in 0..mla.heads() {
                mla_head_bytes.extend_from_slice(&(h as u32).to_le_bytes());
            }
        }
        let mla_head_indices = dev.upload_readonly_weight(&mla_head_bytes)?;

        let alloc_f32 = |dev: &mut B, elems: usize| -> Result<DevicePtr, Glm5RunnerError> {
            let bytes = elems
                .max(1)
                .checked_mul(4)
                .ok_or(CacheError::CapacityOverflow)?;
            Ok(dev.alloc_device(bytes)?)
        };

        let y_q8_bytes = [
            max_cols * q8_1_row_bytes(hc_dim)?,
            max_cols * q8_1_row_bytes(hidden)?,
            max_cols * q8_1_row_bytes(kda.inner())?,
            max_cols * q8_1_row_bytes(kda.head_dim())?,
            max_cols * q8_1_row_bytes(mla.q_rank())?,
            max_cols * mla.heads() * q8_1_row_bytes(mla.key_dim())?,
            max_cols * mla.heads() * q8_1_row_bytes(mla.latent())?,
            max_cols * q8_1_row_bytes(mla.heads() * mla.value_dim())?,
            max_cols * q8_1_row_bytes(dense_inter)?,
            max_cols * top_k * q8_1_row_bytes(exp_inter)?,
            max_cols * q8_1_row_bytes(sh_inter)?,
        ]
        .into_iter()
        .max()
        .unwrap_or(36);

        let host_stage_cap = (max_cols * hidden * 4)
            .max(MAX_DECODE_COLUMNS * vocab * 4)
            .max(max_cols * top_k * 4);

        Ok(Self {
            max_cols,
            max_pools_stride,
            max_sel_stride,
            iq2_grid,
            iq3_grid,
            mla_head_indices,
            embed_in: alloc_f32(dev, max_cols * hidden)?,
            streams_a: alloc_f32(dev, max_cols * hc_dim)?,
            streams_b: alloc_f32(dev, max_cols * hc_dim)?,
            hc_normed: alloc_f32(dev, max_cols * hc_dim)?,
            hc_mixes: alloc_f32(dev, max_cols * HC_MIX)?,
            hc_pre: alloc_f32(dev, max_cols * HC_STREAMS)?,
            hc_post: alloc_f32(dev, max_cols * HC_STREAMS)?,
            hc_comb: alloc_f32(dev, max_cols * HC_STREAMS * HC_STREAMS)?,
            collapsed: alloc_f32(dev, max_cols * hidden)?,
            normed_cols: alloc_f32(dev, max_cols * hidden)?,
            sublayer_cols: alloc_f32(dev, max_cols * hidden)?,
            y_q8_1: dev.alloc_device(y_q8_bytes.max(36))?,
            q_proj: alloc_f32(dev, max_cols * kda.inner())?,
            k_proj: alloc_f32(dev, max_cols * kda.inner())?,
            v_proj: alloc_f32(dev, max_cols * kda.inner())?,
            f_low: alloc_f32(dev, max_cols * kda.head_dim())?,
            f_proj: alloc_f32(dev, max_cols * kda.inner())?,
            beta_proj: alloc_f32(dev, max_cols * kda.heads())?,
            g_low: alloc_f32(dev, max_cols * kda.head_dim())?,
            g_proj: alloc_f32(dev, max_cols * kda.inner())?,
            kda_gated: alloc_f32(dev, max_cols * kda.inner())?,
            q_a_raw: alloc_f32(dev, max_cols * mla.q_rank())?,
            q_resid: alloc_f32(dev, max_cols * mla.q_rank())?,
            q_heads: alloc_f32(dev, max_cols * mla.heads() * mla.key_dim())?,
            q_absorbed: alloc_f32(dev, max_cols * mla.heads() * mla.latent())?,
            kv_raw: alloc_f32(dev, max_cols * mla.latent())?,
            latent_cur: alloc_f32(dev, max_cols * mla.latent())?,
            idx_q: alloc_f32(dev, max_cols * idx.heads() * idx.head_dim())?,
            idx_k_raw: alloc_f32(dev, max_cols * idx.head_dim())?,
            idx_k: alloc_f32(dev, max_cols * idx.head_dim())?,
            idx_gate: alloc_f32(dev, max_cols * idx.head_dim())?,
            idx_w: alloc_f32(dev, max_cols * idx.heads())?,
            pool_scores: alloc_f32(dev, max_cols * max_pools_stride)?,
            selected_tokens: alloc_f32(dev, max_cols * max_sel_stride)?,
            selected_counts: alloc_f32(dev, max_cols)?,
            cut_tied_out: alloc_f32(dev, max_cols)?,
            error_out: alloc_f32(dev, max_cols)?,
            mla_attn: alloc_f32(dev, max_cols * mla.heads() * mla.latent())?,
            mla_values: alloc_f32(dev, max_cols * mla.heads() * mla.value_dim())?,
            ffn_gate: alloc_f32(dev, max_cols * dense_inter)?,
            ffn_up: alloc_f32(dev, max_cols * dense_inter)?,
            ffn_act: alloc_f32(dev, max_cols * dense_inter)?,
            router_logits: alloc_f32(dev, max_cols * n_exp)?,
            router_experts: alloc_f32(dev, max_cols * top_k)?,
            bank_slot_indices: alloc_f32(dev, max_cols * top_k)?,
            router_weights: alloc_f32(dev, max_cols * top_k)?,
            moe_gate: alloc_f32(dev, max_cols * top_k * exp_inter)?,
            moe_up: alloc_f32(dev, max_cols * top_k * exp_inter)?,
            moe_act: alloc_f32(dev, max_cols * top_k * exp_inter)?,
            moe_expert_outs: alloc_f32(dev, max_cols * top_k * hidden)?,
            shared_gate: alloc_f32(dev, max_cols * sh_inter)?,
            shared_up: alloc_f32(dev, max_cols * sh_inter)?,
            shared_act: alloc_f32(dev, max_cols * sh_inter)?,
            shared_out: alloc_f32(dev, max_cols * hidden)?,
            d_slot_ids: alloc_f32(dev, max_cols)?,
            d_positions: alloc_f32(dev, max_cols)?,
            d_hc_mean: alloc_f32(dev, max_cols * hidden)?,
            d_trunk_out: alloc_f32(dev, max_cols * hidden)?,
            d_logits: alloc_f32(dev, MAX_DECODE_COLUMNS * vocab)?,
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
                ceil_div_u32(out_u32, 32),
                ceil_div_u32(to_u32(n_cols)?, 32),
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
            dev.launch(fn_h, grid, [32, 4, 1], 0, args, StreamHandle::DEFAULT)?;
            return Ok(());
        }

        let fn_h = kernels.gemv[w_idx];
        let y_row_bytes = q8_1_row_bytes(mat.in_dim)?;
        let out_col_bytes = mat
            .out_dim
            .checked_mul(4)
            .ok_or(CacheError::CapacityOverflow)?;
        let grid_x = ceil_div_u32(out_u32, WARPS_PER_BLOCK);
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
        let grid = [ceil_div_u32(out_u32, WARPS_PER_BLOCK), to_u32(cols)?, 1];
        dev.launch(
            kernels.gemv_f32_scaled,
            grid,
            [32, WARPS_PER_BLOCK, 1],
            0,
            &[
                KernelArg::DevPtr(weights),
                KernelArg::DevPtr(x),
                KernelArg::DevPtr(out),
                KernelArg::U32(to_u32(in_dim)?),
                KernelArg::U32(out_u32),
                KernelArg::U32(to_u32(cols)?),
                KernelArg::F32(scale),
            ],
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

    /// Executes one chunk (`1..=self.scratch.max_cols`) through all trunk layers.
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

        // Upload embeddings, slot_ids, and positions.
        f32_slice_to_le_bytes(embeddings, &mut self.scratch.host_stage);
        let embed_bytes = k * hidden * 4;
        self.dev.copy_host_to_device(
            self.scratch.embed_in.slice(0, embed_bytes)?,
            &self.scratch.host_stage,
        )?;
        u32_slice_to_le_bytes(slot_ids, &mut self.scratch.host_stage);
        self.dev.copy_host_to_device(
            self.scratch.d_slot_ids.slice(0, k * 4)?,
            &self.scratch.host_stage,
        )?;
        u32_slice_to_le_bytes(positions, &mut self.scratch.host_stage);
        self.dev.copy_host_to_device(
            self.scratch.d_positions.slice(0, k * 4)?,
            &self.scratch.host_stage,
        )?;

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
                KernelArg::DevPtr(self.scratch.embed_in),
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

        let mut kda_idx = 0usize;
        let mut dsa_idx = 0usize;
        let num_layers = spec.layers();

        for il in 0..num_layers {
            let lw = self.weights.layers[il];
            let layer_u16 = u16::try_from(il).map_err(|_| CacheError::CapacityOverflow)?;

            // 2a. hc_attn pre-collapse + attn_norm
            self.dev.launch(
                self.kernels.rms_norm,
                [ceil_div_u32(to_u32(k)?, WARPS_PER_BLOCK), 1, 1],
                [32, WARPS_PER_BLOCK, 1],
                0,
                &[
                    KernelArg::DevPtr(streams_cur),
                    KernelArg::DevPtr(self.scratch.hc_normed),
                    KernelArg::U32(to_u32(hc_dim)?),
                    KernelArg::U32(to_u32(k)?),
                    KernelArg::F32(rms_eps),
                ],
                StreamHandle::DEFAULT,
            )?;
            Self::quantize_q8_1(
                &mut self.dev,
                &self.kernels,
                self.scratch.hc_normed,
                self.scratch.y_q8_1,
                hc_dim,
                k,
            )?;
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
            self.dev.launch(
                self.kernels.hc_coefficients,
                [ceil_div_u32(to_u32(k)?, HC_COEFF_BLOCK_THREADS), 1, 1],
                [HC_COEFF_BLOCK_THREADS, 1, 1],
                0,
                &[
                    KernelArg::DevPtr(self.scratch.hc_mixes),
                    KernelArg::DevPtr(lw.hc_attn_scale.ptr),
                    KernelArg::DevPtr(lw.hc_attn_base.ptr),
                    KernelArg::DevPtr(self.scratch.hc_pre),
                    KernelArg::DevPtr(self.scratch.hc_post),
                    KernelArg::DevPtr(self.scratch.hc_comb),
                    KernelArg::U32(to_u32(k)?),
                    KernelArg::F32(hc_eps),
                    KernelArg::U32(sinkhorn_iters),
                ],
                StreamHandle::DEFAULT,
            )?;
            self.dev.launch(
                self.kernels.hc_collapse,
                [ceil_div_u32(to_u32(k * hidden)?, ELEM_BLOCK_THREADS), 1, 1],
                [ELEM_BLOCK_THREADS, 1, 1],
                0,
                &[
                    KernelArg::DevPtr(streams_cur),
                    KernelArg::DevPtr(self.scratch.hc_pre),
                    KernelArg::DevPtr(self.scratch.collapsed),
                    KernelArg::U32(to_u32(hidden)?),
                    KernelArg::U32(to_u32(k)?),
                ],
                StreamHandle::DEFAULT,
            )?;
            self.dev.launch(
                self.kernels.rms_norm_weighted,
                [ceil_div_u32(to_u32(k)?, WARPS_PER_BLOCK), 1, 1],
                [32, WARPS_PER_BLOCK, 1],
                0,
                &[
                    KernelArg::DevPtr(self.scratch.collapsed),
                    KernelArg::DevPtr(lw.attn_norm.ptr),
                    KernelArg::DevPtr(self.scratch.normed_cols),
                    KernelArg::U32(to_u32(hidden)?),
                    KernelArg::U32(to_u32(k)?),
                    KernelArg::F32(rms_eps),
                ],
                StreamHandle::DEFAULT,
            )?;

            // 2b. Mixer (KDA or DSA)
            match lw.mixer {
                Glm5GpuMixerWeights::Kda(kda_w) => {
                    let inner = kda_cfg.inner();
                    let heads = kda_cfg.heads();
                    let head_dim = kda_cfg.head_dim();
                    Self::quantize_q8_1(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.normed_cols,
                        self.scratch.y_q8_1,
                        hidden,
                        k,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        kda_w.q,
                        self.scratch.y_q8_1,
                        self.scratch.q_proj,
                        k,
                        policy,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        kda_w.k,
                        self.scratch.y_q8_1,
                        self.scratch.k_proj,
                        k,
                        policy,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        kda_w.v,
                        self.scratch.y_q8_1,
                        self.scratch.v_proj,
                        k,
                        policy,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        kda_w.f_a,
                        self.scratch.y_q8_1,
                        self.scratch.f_low,
                        k,
                        policy,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        kda_w.beta,
                        self.scratch.y_q8_1,
                        self.scratch.beta_proj,
                        k,
                        policy,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        kda_w.g_a,
                        self.scratch.y_q8_1,
                        self.scratch.g_low,
                        k,
                        policy,
                    )?;

                    Self::quantize_q8_1(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.f_low,
                        self.scratch.y_q8_1,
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

                    Self::quantize_q8_1(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.g_low,
                        self.scratch.y_q8_1,
                        head_dim,
                        k,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        kda_w.g_b,
                        self.scratch.y_q8_1,
                        self.scratch.g_proj,
                        k,
                        policy,
                    )?;

                    let ka = self.arena.kda_layers[kda_idx];
                    if single_slot_prefill {
                        self.dev.launch(
                            self.kernels.kda_prefill_seq,
                            [ceil_div_u32(to_u32(heads)?, WARPS_PER_BLOCK), 1, 1],
                            [32, WARPS_PER_BLOCK, 1],
                            0,
                            &[
                                KernelArg::DevPtr(ka.conv_arena),
                                KernelArg::DevPtr(ka.state_arena),
                                KernelArg::U32(slot_ids[0]),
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
                    } else {
                        self.dev.launch(
                            self.kernels.kda_step_batch,
                            [ceil_div_u32(to_u32(k * heads)?, WARPS_PER_BLOCK), 1, 1],
                            [32, WARPS_PER_BLOCK, 1],
                            0,
                            &[
                                KernelArg::DevPtr(ka.conv_arena),
                                KernelArg::DevPtr(ka.state_arena),
                                KernelArg::DevPtr(self.scratch.d_slot_ids),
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

                    Self::quantize_q8_1(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.kda_gated,
                        self.scratch.y_q8_1,
                        inner,
                        k,
                    )?;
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

                    Self::quantize_q8_1(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.normed_cols,
                        self.scratch.y_q8_1,
                        hidden,
                        k,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        dsa_w.q_a,
                        self.scratch.y_q8_1,
                        self.scratch.q_a_raw,
                        k,
                        policy,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        dsa_w.kv_a,
                        self.scratch.y_q8_1,
                        self.scratch.kv_raw,
                        k,
                        policy,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        dsa_w.idx_k,
                        self.scratch.y_q8_1,
                        self.scratch.idx_k_raw,
                        k,
                        policy,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        dsa_w.idx_gate,
                        self.scratch.y_q8_1,
                        self.scratch.idx_gate,
                        k,
                        policy,
                    )?;

                    self.dev.launch(
                        self.kernels.mla_rms_norm_mul,
                        [to_u32(k)?, 1, 1],
                        [32, 1, 1],
                        0,
                        &[
                            KernelArg::DevPtr(self.scratch.q_a_raw),
                            KernelArg::DevPtr(dsa_w.q_a_norm.ptr),
                            KernelArg::DevPtr(self.scratch.q_resid),
                            KernelArg::U32(to_u32(q_rank)?),
                            KernelArg::U32(to_u32(k)?),
                            KernelArg::F32(mla_spec.rms_eps()),
                        ],
                        StreamHandle::DEFAULT,
                    )?;
                    self.dev.launch(
                        self.kernels.mla_rms_norm_mul,
                        [to_u32(k)?, 1, 1],
                        [32, 1, 1],
                        0,
                        &[
                            KernelArg::DevPtr(self.scratch.kv_raw),
                            KernelArg::DevPtr(dsa_w.kv_a_norm.ptr),
                            KernelArg::DevPtr(self.scratch.latent_cur),
                            KernelArg::U32(to_u32(latent)?),
                            KernelArg::U32(to_u32(k)?),
                            KernelArg::F32(mla_spec.rms_eps()),
                        ],
                        StreamHandle::DEFAULT,
                    )?;
                    self.dev.launch(
                        self.kernels.indexer_k_norm,
                        [to_u32(k)?, 1, 1],
                        [32, 1, 1],
                        0,
                        &[
                            KernelArg::DevPtr(self.scratch.idx_k_raw),
                            KernelArg::DevPtr(dsa_w.idx_k_norm.ptr),
                            KernelArg::DevPtr(dsa_w.idx_k_norm_bias.ptr),
                            KernelArg::DevPtr(self.scratch.idx_k),
                            KernelArg::U32(to_u32(idx_d)?),
                            KernelArg::U32(to_u32(k)?),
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

                    Self::quantize_q8_1(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.q_resid,
                        self.scratch.y_q8_1,
                        q_rank,
                        k,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        dsa_w.q_b,
                        self.scratch.y_q8_1,
                        self.scratch.q_heads,
                        k,
                        policy,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        dsa_w.idx_q_b,
                        self.scratch.y_q8_1,
                        self.scratch.idx_q,
                        k,
                        policy,
                    )?;

                    // Per-head k_b absorption in one batched moe_gemv launch (`act_per_slot = 1`).
                    Self::quantize_q8_1(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.q_heads,
                        self.scratch.y_q8_1,
                        key_dim,
                        k * mla_heads,
                    )?;
                    Self::launch_moe_gemv(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        dsa_w.k_b.weight,
                        dsa_w.k_b.ptr,
                        self.scratch.mla_head_indices,
                        self.scratch.y_q8_1,
                        self.scratch.q_absorbed,
                        dsa_w.k_b_head_stride_bytes,
                        key_dim,
                        latent,
                        k,
                        mla_heads,
                        true,
                    )?;

                    let da = self.arena.dsa_layers[dsa_idx];
                    // Append F16 MLA latent rows.
                    self.dev.launch(
                        self.kernels.mla_latent_append_f16,
                        [ceil_div_u32(to_u32(latent)?, 32), to_u32(k)?, 1],
                        [32, 1, 1],
                        0,
                        &[
                            KernelArg::DevPtr(self.scratch.latent_cur),
                            KernelArg::DevPtr(self.scratch.d_slot_ids),
                            KernelArg::DevPtr(self.scratch.d_positions),
                            KernelArg::DevPtr(da.latent_cache),
                            KernelArg::U32(to_u32(latent)?),
                            KernelArg::U32(to_u32(self.arena.max_seq_len)?),
                            KernelArg::U32(to_u32(k)?),
                        ],
                        StreamHandle::DEFAULT,
                    )?;

                    // Push & fold k=4 indexer cache.
                    if single_slot_prefill {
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
                                    KernelArg::DevPtr(self.scratch.d_slot_ids.slice(t * 4, 4)?),
                                    KernelArg::DevPtr(self.scratch.d_positions.slice(t * 4, 4)?),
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
                                KernelArg::DevPtr(self.scratch.d_slot_ids),
                                KernelArg::DevPtr(self.scratch.d_positions),
                                KernelArg::DevPtr(da.open_cache),
                                KernelArg::DevPtr(da.pooled_cache),
                                KernelArg::U32(to_u32(idx_d)?),
                                KernelArg::U32(to_u32(self.arena.slot_max_pools)?),
                                KernelArg::U32(to_u32(k)?),
                            ],
                            StreamHandle::DEFAULT,
                        )?;
                    }

                    // Score visible pools when at least one pool is closed.
                    if max_visible_pools > 0 {
                        self.dev.launch(
                            self.kernels.indexer_score_pools,
                            [
                                ceil_div_u32(max_visible_pools, WARPS_PER_BLOCK),
                                to_u32(k)?,
                                1,
                            ],
                            [32, WARPS_PER_BLOCK, 1],
                            0,
                            &[
                                KernelArg::DevPtr(self.scratch.idx_q),
                                KernelArg::DevPtr(self.scratch.idx_w),
                                KernelArg::DevPtr(da.pooled_cache),
                                KernelArg::DevPtr(self.scratch.d_slot_ids),
                                KernelArg::DevPtr(self.scratch.d_positions),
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

                    // Exact 4-bit radix top-M pool selection + open-pool tail.
                    self.dev.launch(
                        self.kernels.indexer_topk_select,
                        [to_u32(k)?, 1, 1],
                        [32, 1, 1],
                        0,
                        &[
                            KernelArg::DevPtr(self.scratch.pool_scores),
                            KernelArg::DevPtr(self.scratch.d_positions),
                            KernelArg::DevPtr(self.scratch.selected_tokens),
                            KernelArg::DevPtr(self.scratch.selected_counts),
                            KernelArg::DevPtr(self.scratch.cut_tied_out),
                            KernelArg::DevPtr(self.scratch.error_out),
                            KernelArg::U32(to_u32(idx_spec.pool_budget())?),
                            KernelArg::U32(to_u32(self.scratch.max_pools_stride)?),
                            KernelArg::U32(to_u32(self.scratch.max_sel_stride)?),
                            KernelArg::U32(to_u32(k)?),
                        ],
                        StreamHandle::DEFAULT,
                    )?;

                    // Check indexer NaN error and accumulate cut ties.
                    self.scratch.host_stage.resize(k * 4, 0);
                    self.dev.copy_device_to_host(
                        self.scratch.error_out.slice(0, k * 4)?,
                        &mut self.scratch.host_stage,
                    )?;
                    le_bytes_to_u32_slice(
                        &self.scratch.host_stage,
                        &mut self.scratch.host_u32_stage[..k],
                    )?;
                    if self.scratch.host_u32_stage[..k].iter().any(|&e| e != 0) {
                        return Err(Glm5RunnerError::Backend(Box::new(
                            BackendError::InvalidCapability(
                                "DSA indexer detected non-finite pool score",
                            ),
                        )));
                    }
                    self.dev.copy_device_to_host(
                        self.scratch.cut_tied_out.slice(0, k * 4)?,
                        &mut self.scratch.host_stage,
                    )?;
                    le_bytes_to_u32_slice(
                        &self.scratch.host_stage,
                        &mut self.scratch.host_u32_stage[..k],
                    )?;
                    for (dst, &tied) in indexer_ties_out
                        .iter_mut()
                        .zip(self.scratch.host_u32_stage[..k].iter())
                    {
                        if tied != 0 {
                            *dst = dst.saturating_add(1);
                        }
                    }

                    // MLA absorbed latent attention.
                    self.dev.launch(
                        self.kernels.mla_attend,
                        [to_u32(mla_heads)?, to_u32(k)?, 1],
                        [32, 1, 1],
                        0,
                        &[
                            KernelArg::DevPtr(self.scratch.q_absorbed),
                            KernelArg::DevPtr(da.latent_cache),
                            KernelArg::DevPtr(self.scratch.d_slot_ids),
                            KernelArg::DevPtr(self.scratch.d_positions),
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
                    dsa_idx += 1;

                    // Per-head v_b projection + o_proj.
                    Self::quantize_q8_1(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.mla_attn,
                        self.scratch.y_q8_1,
                        latent,
                        k * mla_heads,
                    )?;
                    Self::launch_moe_gemv(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        dsa_w.v_b.weight,
                        dsa_w.v_b.ptr,
                        self.scratch.mla_head_indices,
                        self.scratch.y_q8_1,
                        self.scratch.mla_values,
                        dsa_w.v_b_head_stride_bytes,
                        latent,
                        value_dim,
                        k,
                        mla_heads,
                        true,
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

            // 2c. hc_attn post-combine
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

            // 2d. hc_ffn pre-collapse + ffn_norm
            self.dev.launch(
                self.kernels.rms_norm,
                [ceil_div_u32(to_u32(k)?, WARPS_PER_BLOCK), 1, 1],
                [32, WARPS_PER_BLOCK, 1],
                0,
                &[
                    KernelArg::DevPtr(streams_cur),
                    KernelArg::DevPtr(self.scratch.hc_normed),
                    KernelArg::U32(to_u32(hc_dim)?),
                    KernelArg::U32(to_u32(k)?),
                    KernelArg::F32(rms_eps),
                ],
                StreamHandle::DEFAULT,
            )?;
            Self::quantize_q8_1(
                &mut self.dev,
                &self.kernels,
                self.scratch.hc_normed,
                self.scratch.y_q8_1,
                hc_dim,
                k,
            )?;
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
            self.dev.launch(
                self.kernels.hc_coefficients,
                [ceil_div_u32(to_u32(k)?, HC_COEFF_BLOCK_THREADS), 1, 1],
                [HC_COEFF_BLOCK_THREADS, 1, 1],
                0,
                &[
                    KernelArg::DevPtr(self.scratch.hc_mixes),
                    KernelArg::DevPtr(lw.hc_ffn_scale.ptr),
                    KernelArg::DevPtr(lw.hc_ffn_base.ptr),
                    KernelArg::DevPtr(self.scratch.hc_pre),
                    KernelArg::DevPtr(self.scratch.hc_post),
                    KernelArg::DevPtr(self.scratch.hc_comb),
                    KernelArg::U32(to_u32(k)?),
                    KernelArg::F32(hc_eps),
                    KernelArg::U32(sinkhorn_iters),
                ],
                StreamHandle::DEFAULT,
            )?;
            self.dev.launch(
                self.kernels.hc_collapse,
                [ceil_div_u32(to_u32(k * hidden)?, ELEM_BLOCK_THREADS), 1, 1],
                [ELEM_BLOCK_THREADS, 1, 1],
                0,
                &[
                    KernelArg::DevPtr(streams_cur),
                    KernelArg::DevPtr(self.scratch.hc_pre),
                    KernelArg::DevPtr(self.scratch.collapsed),
                    KernelArg::U32(to_u32(hidden)?),
                    KernelArg::U32(to_u32(k)?),
                ],
                StreamHandle::DEFAULT,
            )?;
            self.dev.launch(
                self.kernels.rms_norm_weighted,
                [ceil_div_u32(to_u32(k)?, WARPS_PER_BLOCK), 1, 1],
                [32, WARPS_PER_BLOCK, 1],
                0,
                &[
                    KernelArg::DevPtr(self.scratch.collapsed),
                    KernelArg::DevPtr(lw.ffn_norm.ptr),
                    KernelArg::DevPtr(self.scratch.normed_cols),
                    KernelArg::U32(to_u32(hidden)?),
                    KernelArg::U32(to_u32(k)?),
                    KernelArg::F32(rms_eps),
                ],
                StreamHandle::DEFAULT,
            )?;

            // 2e. FFN (Dense or MoE)
            match (spec.ffn(il), lw.ffn) {
                (Some(Glm5Ffn::Dense), Glm5GpuFfnWeights::Dense(swiglu)) => {
                    let inter = swiglu.gate.out_dim;
                    Self::quantize_q8_1(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.normed_cols,
                        self.scratch.y_q8_1,
                        hidden,
                        k,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        swiglu.gate,
                        self.scratch.y_q8_1,
                        self.scratch.ffn_gate,
                        k,
                        policy,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        swiglu.up,
                        self.scratch.y_q8_1,
                        self.scratch.ffn_up,
                        k,
                        policy,
                    )?;
                    self.dev.launch(
                        self.kernels.swiglu_clamp,
                        [ceil_div_u32(to_u32(inter * k)?, ELEM_BLOCK_THREADS), 1, 1],
                        [ELEM_BLOCK_THREADS, 1, 1],
                        0,
                        &[
                            KernelArg::DevPtr(self.scratch.ffn_gate),
                            KernelArg::DevPtr(self.scratch.ffn_up),
                            KernelArg::DevPtr(self.scratch.ffn_act),
                            KernelArg::U32(to_u32(inter)?),
                            KernelArg::U32(to_u32(k)?),
                            KernelArg::F32(swiglu.limit),
                        ],
                        StreamHandle::DEFAULT,
                    )?;
                    Self::quantize_q8_1(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.ffn_act,
                        self.scratch.y_q8_1,
                        inter,
                        k,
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

                    // Shared expert gate/up reuse the same quantized `normed_cols` as routed gate/up.
                    Self::quantize_q8_1(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.normed_cols,
                        self.scratch.y_q8_1,
                        hidden,
                        k,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        shared.gate,
                        self.scratch.y_q8_1,
                        self.scratch.shared_gate,
                        k,
                        policy,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        shared.up,
                        self.scratch.y_q8_1,
                        self.scratch.shared_up,
                        k,
                        policy,
                    )?;

                    match routed {
                        Glm5GpuMoeWeights::Contiguous {
                            gate,
                            up,
                            down,
                            gate_stride_bytes,
                            up_stride_bytes,
                            down_stride_bytes,
                        } => {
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
                            self.dev.launch(
                                self.kernels.swiglu_clamp,
                                [
                                    ceil_div_u32(
                                        to_u32(exp_inter * k * top_k)?,
                                        ELEM_BLOCK_THREADS,
                                    ),
                                    1,
                                    1,
                                ],
                                [ELEM_BLOCK_THREADS, 1, 1],
                                0,
                                &[
                                    KernelArg::DevPtr(self.scratch.moe_gate),
                                    KernelArg::DevPtr(self.scratch.moe_up),
                                    KernelArg::DevPtr(self.scratch.moe_act),
                                    KernelArg::U32(to_u32(exp_inter)?),
                                    KernelArg::U32(to_u32(k * top_k)?),
                                    KernelArg::F32(exp_limit),
                                ],
                                StreamHandle::DEFAULT,
                            )?;
                            Self::quantize_q8_1(
                                &mut self.dev,
                                &self.kernels,
                                self.scratch.moe_act,
                                self.scratch.y_q8_1,
                                exp_inter,
                                k * top_k,
                            )?;
                            Self::launch_moe_gemv(
                                &mut self.dev,
                                &self.kernels,
                                self.scratch.iq2_grid,
                                self.scratch.iq3_grid,
                                down.weight,
                                down.ptr,
                                self.scratch.router_experts,
                                self.scratch.y_q8_1,
                                self.scratch.moe_expert_outs,
                                down_stride_bytes,
                                exp_inter,
                                hidden,
                                k,
                                top_k,
                                true,
                            )?;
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
                                u32_slice_to_le_bytes(
                                    &self.scratch.host_slots_stage[..run_pairs],
                                    &mut self.scratch.host_stage,
                                );
                                let slot_ptr =
                                    self.scratch.bank_slot_indices.slice(0, run_pairs * 4)?;
                                self.dev
                                    .copy_host_to_device(slot_ptr, &self.scratch.host_stage)?;

                                // Quantize this column run's `normed_cols` (`from_col..from_col+run`).
                                let run_x = self
                                    .scratch
                                    .normed_cols
                                    .slice(from_col * hidden * 4, run * hidden * 4)?;
                                Self::quantize_q8_1(
                                    &mut self.dev,
                                    &self.kernels,
                                    run_x,
                                    self.scratch.y_q8_1,
                                    hidden,
                                    run,
                                )?;
                                Self::launch_moe_gemv(
                                    &mut self.dev,
                                    &self.kernels,
                                    self.scratch.iq2_grid,
                                    self.scratch.iq3_grid,
                                    gate_weight,
                                    gate_base,
                                    slot_ptr,
                                    self.scratch.y_q8_1,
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
                                    self.scratch.y_q8_1,
                                    self.scratch.moe_up,
                                    slot_stride_bytes,
                                    hidden,
                                    exp_inter,
                                    run,
                                    top_k,
                                    false,
                                )?;
                                self.dev.launch(
                                    self.kernels.swiglu_clamp,
                                    [
                                        ceil_div_u32(
                                            to_u32(exp_inter * run_pairs)?,
                                            ELEM_BLOCK_THREADS,
                                        ),
                                        1,
                                        1,
                                    ],
                                    [ELEM_BLOCK_THREADS, 1, 1],
                                    0,
                                    &[
                                        KernelArg::DevPtr(self.scratch.moe_gate),
                                        KernelArg::DevPtr(self.scratch.moe_up),
                                        KernelArg::DevPtr(self.scratch.moe_act),
                                        KernelArg::U32(to_u32(exp_inter)?),
                                        KernelArg::U32(to_u32(run_pairs)?),
                                        KernelArg::F32(exp_limit),
                                    ],
                                    StreamHandle::DEFAULT,
                                )?;
                                Self::quantize_q8_1(
                                    &mut self.dev,
                                    &self.kernels,
                                    self.scratch.moe_act,
                                    self.scratch.y_q8_1,
                                    exp_inter,
                                    run_pairs,
                                )?;
                                let run_out = self
                                    .scratch
                                    .moe_expert_outs
                                    .slice(from_col * top_k * hidden * 4, run_pairs * hidden * 4)?;
                                Self::launch_moe_gemv(
                                    &mut self.dev,
                                    &self.kernels,
                                    self.scratch.iq2_grid,
                                    self.scratch.iq3_grid,
                                    down_weight,
                                    down_base,
                                    slot_ptr,
                                    self.scratch.y_q8_1,
                                    run_out,
                                    slot_stride_bytes,
                                    exp_inter,
                                    hidden,
                                    run,
                                    top_k,
                                    true,
                                )?;
                                from_col += run;
                            }
                        }
                    }

                    // Finish shared expert activation + down projection.
                    self.dev.launch(
                        self.kernels.swiglu_clamp,
                        [
                            ceil_div_u32(to_u32(sh_inter * k)?, ELEM_BLOCK_THREADS),
                            1,
                            1,
                        ],
                        [ELEM_BLOCK_THREADS, 1, 1],
                        0,
                        &[
                            KernelArg::DevPtr(self.scratch.shared_gate),
                            KernelArg::DevPtr(self.scratch.shared_up),
                            KernelArg::DevPtr(self.scratch.shared_act),
                            KernelArg::U32(to_u32(sh_inter)?),
                            KernelArg::U32(to_u32(k)?),
                            KernelArg::F32(shared.limit),
                        ],
                        StreamHandle::DEFAULT,
                    )?;
                    Self::quantize_q8_1(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.shared_act,
                        self.scratch.y_q8_1,
                        sh_inter,
                        k,
                    )?;
                    Self::launch_dense_matmul(
                        &mut self.dev,
                        &self.kernels,
                        self.scratch.iq2_grid,
                        self.scratch.iq3_grid,
                        shared.down,
                        self.scratch.y_q8_1,
                        self.scratch.shared_out,
                        k,
                        policy,
                    )?;

                    // Accumulate routed experts + shared expert.
                    self.dev.launch(
                        self.kernels.moe_accumulate_with_shared,
                        [ceil_div_u32(to_u32(hidden * k)?, ELEM_BLOCK_THREADS), 1, 1],
                        [ELEM_BLOCK_THREADS, 1, 1],
                        0,
                        &[
                            KernelArg::DevPtr(self.scratch.moe_expert_outs),
                            KernelArg::DevPtr(self.scratch.router_weights),
                            KernelArg::DevPtr(self.scratch.shared_out),
                            KernelArg::DevPtr(self.scratch.sublayer_cols),
                            KernelArg::U32(to_u32(hidden)?),
                            KernelArg::U32(to_u32(top_k)?),
                            KernelArg::U32(to_u32(k)?),
                        ],
                        StreamHandle::DEFAULT,
                    )?;
                }
                _ => return Err(Glm5RunnerError::LayerKindMismatch { layer: il }),
            }

            // 2f. hc_ffn post-combine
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
        }

        // 3. Trunk exit: hc_mean + output_norm
        self.dev.launch(
            self.kernels.hc_mean,
            [ceil_div_u32(to_u32(k * hidden)?, ELEM_BLOCK_THREADS), 1, 1],
            [ELEM_BLOCK_THREADS, 1, 1],
            0,
            &[
                KernelArg::DevPtr(streams_cur),
                KernelArg::DevPtr(self.scratch.d_hc_mean),
                KernelArg::U32(to_u32(hidden)?),
                KernelArg::U32(to_u32(k)?),
            ],
            StreamHandle::DEFAULT,
        )?;
        self.dev.launch(
            self.kernels.rms_norm_weighted,
            [ceil_div_u32(to_u32(k)?, WARPS_PER_BLOCK), 1, 1],
            [32, WARPS_PER_BLOCK, 1],
            0,
            &[
                KernelArg::DevPtr(self.scratch.d_hc_mean),
                KernelArg::DevPtr(self.weights.output_norm.ptr),
                KernelArg::DevPtr(self.scratch.d_trunk_out),
                KernelArg::U32(to_u32(hidden)?),
                KernelArg::U32(to_u32(k)?),
                KernelArg::F32(rms_eps),
            ],
            StreamHandle::DEFAULT,
        )?;

        let out_bytes = k * hidden * 4;
        self.scratch.host_stage.resize(out_bytes, 0);
        self.dev.copy_device_to_host(
            self.scratch.d_trunk_out.slice(0, out_bytes)?,
            &mut self.scratch.host_stage,
        )?;
        le_bytes_to_f32_slice(&self.scratch.host_stage, trunk_out)?;

        self.dev.copy_device_to_host(
            self.scratch.d_hc_mean.slice(0, out_bytes)?,
            &mut self.scratch.host_stage,
        )?;
        le_bytes_to_f32_slice(&self.scratch.host_stage, hc_means_out)?;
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
        mut stage_out: Option<&mut Vec<(StageId, u64)>>,
    ) -> Result<(u64, u64), Glm5RunnerError> {
        let hidden = self.config.hidden();
        if !embeddings.len().is_multiple_of(hidden)
            || trunk_out.len() != embeddings.len()
            || last_hc_mean.len() != hidden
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
            let run_res = self.run_trunk_chunk(
                &slot_ids_buf[..chunk],
                &positions_buf[..chunk],
                &embeddings[off * hidden..(off + chunk) * hidden],
                true,
                &mut trunk_out[off * hidden..(off + chunk) * hidden],
                &mut hc_means_buf[..chunk * hidden],
                &mut chunk_ties_buf[..chunk],
                stage_out.as_deref_mut(),
            );
            if run_res.is_ok() {
                for &t in &chunk_ties_buf[..chunk] {
                    total_idx_ties = total_idx_ties.saturating_add(t);
                }
                if off + chunk == n_cols {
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
            stage_out,
        )?;
        for col in 0..k {
            ties_out[col] = (0, idx_ties[col]);
        }

        // Project `lm_head` directly from on-device `d_trunk_out` across all `k` columns.
        let hidden = self.config.hidden();
        let vocab = self.config.vocab_size();
        Self::quantize_q8_1(
            &mut self.dev,
            &self.kernels,
            self.scratch.d_trunk_out,
            self.scratch.y_q8_1,
            hidden,
            k,
        )?;
        Self::launch_dense_matmul(
            &mut self.dev,
            &self.kernels,
            self.scratch.iq2_grid,
            self.scratch.iq3_grid,
            self.weights.lm_head,
            self.scratch.y_q8_1,
            self.scratch.d_logits,
            k,
            self.policy,
        )?;
        let logit_bytes = k * vocab * 4;
        self.scratch.host_stage.resize(logit_bytes, 0);
        self.dev.copy_device_to_host(
            self.scratch.d_logits.slice(0, logit_bytes)?,
            &mut self.scratch.host_stage,
        )?;
        le_bytes_to_f32_slice(&self.scratch.host_stage, logits_out)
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
        self.dev.copy_host_to_device(
            self.scratch.d_trunk_out.slice(0, hidden * 4)?,
            &self.scratch.host_stage,
        )?;
        Self::quantize_q8_1(
            &mut self.dev,
            &self.kernels,
            self.scratch.d_trunk_out,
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
            self.scratch.d_logits,
            1,
            Glm5GpuPrefillPolicy::IeeeLane32Only,
        )?;
        let logit_bytes = vocab * 4;
        self.scratch.host_stage.resize(logit_bytes, 0);
        self.dev.copy_device_to_host(
            self.scratch.d_logits.slice(0, logit_bytes)?,
            &mut self.scratch.host_stage,
        )?;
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
        IeeeKdaArena, IeeeKdaLayerParams, IeeeKdaProjectedInputs, IeeeKdaSpec,
    };
    use fwe_core::ieee_lane32::{quantize_q8_1_row, vec_dot_ieee_lane32};
    use fwe_core::ieee_mla_indexer::{
        DsaColumnSlot, ieee_indexer_cache_push_and_fold, ieee_indexer_k_norm,
        ieee_indexer_score_pools, ieee_indexer_topk_select, ieee_mla_attend,
        ieee_mla_latent_append_f16, ieee_mla_rms_norm_mul,
    };
    use fwe_core::kda::{KdaSpec, KdaWeights};
    use fwe_core::quant::{Q8_0_BLOCK_BYTES, QK8_0, quantize_q8_0_block};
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

    #[derive(Debug)]
    struct MockGpuDevice {
        target: MockTarget,
        caps: DeviceCapabilities,
        compiler: MockCompiler,
        next_addr: u64,
        allocs: BTreeMap<u64, Vec<u8>>,
        shared_bank: Option<(u64, Arc<Mutex<Vec<u8>>>)>,
        modules: Vec<String>,
        fns: Vec<String>,
        sync_count: AtomicU64,
        int8_tile_launches: u64,
        mmvq_launches: u64,
        fail_after_allocs: Option<usize>,
    }

    impl MockGpuDevice {
        fn new() -> Result<Self, BackendError> {
            Ok(Self {
                target: MockTarget,
                caps: DeviceCapabilities::new(
                    DeviceKind::Cuda,
                    "Mock IEEE GPU",
                    MemoryTopology::Discrete,
                    16 * 1024 * 1024 * 1024,
                    500.0,
                    64 * 1024,
                    Vec::new(),
                    vec![QuantType::Q8_0],
                )?,
                compiler: MockCompiler,
                next_addr: 0x1000_0000,
                allocs: BTreeMap::new(),
                shared_bank: None,
                modules: Vec::new(),
                fns: Vec::new(),
                sync_count: AtomicU64::new(0),
                int8_tile_launches: 0,
                mmvq_launches: 0,
                fail_after_allocs: None,
            })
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
            _grid: [u32; 3],
            _block: [u32; 3],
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
                "fwe_glm_gemv_f32_scaled" => {
                    let w_ptr = arg_ptr(args, 0)?;
                    let x_ptr = arg_ptr(args, 1)?;
                    let out_ptr = arg_ptr(args, 2)?;
                    let in_dim = arg_u32(args, 3)? as usize;
                    let out_dim = arg_u32(args, 4)? as usize;
                    let cols = arg_u32(args, 5)? as usize;
                    let scale = arg_f32(args, 6)?;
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
                "fwe_glm_kda_step_batch" | "fwe_glm_kda_prefill_seq" => {
                    let is_prefill = name == "fwe_glm_kda_prefill_seq";
                    let conv_ptr = arg_ptr(args, 0)?;
                    let state_ptr = arg_ptr(args, 1)?;
                    let heads = arg_u32(args, 16)? as usize;
                    let hd = arg_u32(args, 17)? as usize;
                    let count = arg_u32(args, 18)? as usize;
                    let bound = arg_f32(args, 19)?;
                    let eps = arg_f32(args, 20)?;
                    let inner = heads * hd;
                    let conv_slot = 3 * inner * (KDA_CONV_KERNEL - 1);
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
                    if is_prefill {
                        let slot = arg_u32(args, 2)?;
                        arena
                            .prefill_projected_slot(slot, &params, &inputs, count, &mut out)
                            .map_err(|_| BackendError::InvalidCapability("kda prefill"))?;
                    } else {
                        let slots = self.read_u32(arg_ptr(args, 2)?, count)?;
                        arena
                            .step_projected_batch(&slots, &params, &inputs, &mut out)
                            .map_err(|_| BackendError::InvalidCapability("kda step"))?;
                    }
                    self.write_f32(conv_ptr, arena.conv_arena())?;
                    self.write_f32(state_ptr, arena.state_arena())?;
                    self.write_f32(out_ptr, &out)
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
                "fwe_glm_indexer_score_pools" => {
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
                "fwe_glm_mla_attend" => {
                    let q_ptr = arg_ptr(args, 0)?;
                    let cache_ptr = arg_ptr(args, 1)?;
                    let s_ptr = arg_ptr(args, 2)?;
                    let p_ptr = arg_ptr(args, 3)?;
                    let st_ptr = arg_ptr(args, 4)?;
                    let cnt_ptr = arg_ptr(args, 5)?;
                    let out_ptr = arg_ptr(args, 6)?;
                    let n_heads = arg_u32(args, 7)? as usize;
                    let latent = arg_u32(args, 8)? as usize;
                    let max_tok = arg_u32(args, 9)? as usize;
                    let ms_stride = arg_u32(args, 10)? as usize;
                    let kq_scale = arg_f32(args, 11)?;
                    let k_cols = arg_u32(args, 12)? as usize;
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
                    self.write_f32(out_ptr, &out)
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

    fn mock_tiny_config() -> Result<Glm5Config, Box<dyn std::error::Error>> {
        let hidden = 32usize;
        let mixers = vec![Glm5Mixer::Kda, Glm5Mixer::Kda, Glm5Mixer::Dsa];
        let spec = Glm5Spec::new(hidden, mixers, 1, 0, 1e-6, 1e-6, 10)?;
        let kda = KdaSpec::new(2, 32, GateForm::LowerBoundSigmoid { bound: -5.0 }, 1e-6)?;
        let mla = MlaSpec::new(2, 32, 64, 32, 32, 1e-6)?;
        let indexer = IndexerSpec::new(2, 32, 4, 8, 1e-5)?;
        let ffn = Glm5FfnSpec::new(32, 4, 2, 32, 32, 2.5, vec![7.0; 3], vec![7.0; 3])?;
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
                32,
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
            ),
            Err(Glm5RunnerError::Cache(CacheError::SequenceFull { .. }))
        ));
        Ok(())
    }
}
