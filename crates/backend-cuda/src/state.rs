//! Safe Rust RAII VRAM arenas for GPU-resident Qwen3.8 KV caches and Gated DeltaNet state.
//!
//! All device buffers, pinned host staging, kernel module lifetime, and stream synchronization
//! are managed in Rust. Kernels live in `kernels/qwen35_state.cu` (compiled via NVRTC).

use core::ffi::c_void;
use std::sync::Arc;

use fwe_core::attention::{AttentionColumn, KvPrecision};
use fwe_core::backend::BackendError;
use fwe_core::config::{AttentionSpec, LinearAttentionSpec};
use fwe_core::gdn::{GdnDecayConvention, GdnHeadMapping};
use fwe_core::ops::GdnOutputGateAct;
use fwe_core::quant::{Q8_0_BLOCK_BYTES, QK8_0};
use fwe_core::tensor::{ColumnBatch, MAX_BATCH_COLUMNS, MAX_DECODE_COLUMNS};

use crate::nvrtc::STATE_UNIT;
use crate::raii::{CudaBuffer, CudaContext, CudaModule, CudaPinnedBuffer, CudaStream};
use crate::sys::{CuDevicePtr, CuFunction};

/// Maximum per-head dimension supported by the attention and GDN kernels.
const MAX_CUDA_HEAD_DIM: usize = 256;
const WARP_SIZE: usize = 32;

/// Entries per column in the attention column table (`n_pos`, `sel_off`, `score_off`).
const COL_TAB_STRIDE: usize = 3;
/// `sel_off` marking a column that attends its whole causal prefix.
const COL_DENSE: u32 = u32::MAX;
/// Positions per shared-memory tile and threads per block of `fwe_qsa_recur`.
const RECUR_TILE: usize = 128;
const RECUR_THREADS: u32 = 160;

/// Element format tag the attention kernels switch on (`kv_kind`).
const fn kv_kind(precision: KvPrecision) -> u32 {
    match precision {
        KvPrecision::F32 => 0,
        KvPrecision::F16 => 1,
        KvPrecision::Q8_0 => 2,
    }
}

/// Bytes of one 32-element block of one head in a KV cache of `precision`.
const fn kv_block_bytes(precision: KvPrecision) -> usize {
    match precision {
        KvPrecision::F32 => QK8_0 * 4,
        KvPrecision::F16 => QK8_0 * 2,
        KvPrecision::Q8_0 => Q8_0_BLOCK_BYTES,
    }
}

/// Dynamic shared memory of one `fwe_qsa_recur` block: double-buffered `alpha` and `p` tiles plus
/// the raw value blocks of both tiles.
const fn recur_shared_bytes(precision: KvPrecision) -> u32 {
    (2 * RECUR_TILE * 4 * 2 + 2 * RECUR_TILE * kv_block_bytes(precision)) as u32
}

/// Resolved CUDA kernel handles for KV cache append, decode attention, and GDN state updates.
/// Largest recurrent-state slice (`dk * dv * 4` bytes) the tile-fused GDN kernel holds in
/// dynamic shared memory (one block per value head).
const MAX_TILE_STATE_BYTES: usize = 96 * 1024;

pub(crate) struct StateKernels {
    kv_append_f32: CuFunction,
    kv_append_f16: CuFunction,
    kv_append_q8_0: CuFunction,
    qsa_score: CuFunction,
    qsa_prep: CuFunction,
    qsa_recur: CuFunction,
    qsa_indexer_score: CuFunction,
    gdn_conv1d_silu: CuFunction,
    gdn_recurrent_tile: CuFunction,
}

impl std::fmt::Debug for StateKernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StateKernels").finish_non_exhaustive()
    }
}

impl StateKernels {
    pub(crate) fn load(module: &CudaModule) -> Result<Self, BackendError> {
        Ok(Self {
            kv_append_f32: module.get_function(c"fwe_kv_append_f32")?,
            kv_append_f16: module.get_function(c"fwe_kv_append_f16")?,
            kv_append_q8_0: module.get_function(c"fwe_kv_append_q8_0")?,
            qsa_score: module.get_function(c"fwe_qsa_score")?,
            qsa_prep: module.get_function(c"fwe_qsa_prep")?,
            qsa_recur: module.get_function(c"fwe_qsa_recur")?,
            qsa_indexer_score: module.get_function(c"fwe_qsa_indexer_score")?,
            gdn_conv1d_silu: module.get_function(c"fwe_gdn_conv1d_silu")?,
            gdn_recurrent_tile: module.get_function(c"fwe_gdn_recurrent_tile")?,
        })
    }
}

/// Device-resident full-attention KV cache for one transformer layer.
#[derive(Debug)]
pub(crate) struct CudaKvLayer {
    spec: AttentionSpec,
    precision: KvPrecision,
    max_seq_len: usize,
    max_selected_positions: usize,
    seq_len: usize,
    keys: CudaBuffer,
    values: CudaBuffer,
}

/// Device-resident Qwen4 QSA Indexer pooled-key cache (`[max_blocks, head_dim]` f32).
#[derive(Debug)]
pub(crate) struct CudaQsaIndexerLayer {
    max_blocks: usize,
    n_heads: usize,
    head_dim: usize,
    gpu_synced_blocks: usize,
    pooled_k: CudaBuffer,
}

/// Device-resident Gated DeltaNet convolution window, recurrent state, static 1D weights,
/// and optional device-to-device snapshot buffers for lossless MTP rollback.
#[derive(Debug)]
pub(crate) struct CudaGdnLayer {
    spec: LinearAttentionSpec,
    conv_dim: usize,
    conv_window: CudaBuffer,
    recurrent_state: CudaBuffer,
    conv_weight: CudaBuffer,
    a_param: CudaBuffer,
    dt_bias: CudaBuffer,
    norm_weight: CudaBuffer,
    snap_conv: Option<CudaBuffer>,
    snap_recurrent: Option<CudaBuffer>,
    snap_valid: bool,
    a_param_all_non_positive: bool,
}

/// Shared, lazily grown, zero-hot-path-allocation staging buffers for KV and GDN device kernels.
#[derive(Debug, Default)]
pub(crate) struct StateStaging {
    pinned_in: Option<CudaPinnedBuffer>,
    pinned_out: Option<CudaPinnedBuffer>,
    dev_in: Option<CudaBuffer>,
    dev_conv_out: Option<CudaBuffer>,
    dev_out: Option<CudaBuffer>,
    /// Attention scores, `alpha` and `p` (three equal thirds) for one column group.
    dev_attn: Option<CudaBuffer>,
}

/// Owns all GPU-resident KV layers, QSA Indexer layers, GDN layers, and their compiled NVRTC state module.
#[derive(Debug)]
pub(crate) struct CudaStateArena {
    module: Option<CudaModule>,
    kernels: Option<StateKernels>,
    staging: StateStaging,
    kv_layers: Vec<CudaKvLayer>,
    qsa_indexer_layers: Vec<CudaQsaIndexerLayer>,
    gdn_layers: Vec<CudaGdnLayer>,
    tile_shared_ceiling: u32,
}

/// f32 capacities a new layer needs from the shared staging buffers.
#[derive(Debug, Clone, Copy)]
struct StagingNeed {
    in_f32: usize,
    conv_f32: usize,
    out_f32: usize,
    attn_f32: usize,
}

/// Device byte sizes the shared staging buffers must reach for a new layer.
#[derive(Debug, Clone, Copy)]
struct StagingBytes {
    in_bytes: usize,
    conv_bytes: usize,
    out_bytes: usize,
    attn_bytes: usize,
}

impl CudaStateArena {
    pub(crate) fn new() -> Self {
        Self {
            module: None,
            kernels: None,
            staging: StateStaging::default(),
            kv_layers: Vec::new(),
            qsa_indexer_layers: Vec::new(),
            gdn_layers: Vec::new(),
            tile_shared_ceiling: 0,
        }
    }

    fn ensure_module(&mut self, ctx: &Arc<CudaContext>) -> Result<(), BackendError> {
        if self.module.is_some() {
            return Ok(());
        }
        let module = CudaModule::compile_and_load(Arc::clone(ctx), &STATE_UNIT)?;
        let kernels = StateKernels::load(&module)?;
        self.module = Some(module);
        self.kernels = Some(kernels);
        Ok(())
    }

    fn check_staging_and_layer_budget(
        staging: &StateStaging,
        vram_budget: u64,
        vram_allocated: u64,
        need: StagingNeed,
        extra_vram: u64,
    ) -> Result<StagingBytes, BackendError> {
        let in_bytes = need
            .in_f32
            .checked_mul(4)
            .ok_or(BackendError::InvalidCapability(
                "CUDA state staging input overflow",
            ))?;
        let conv_bytes = need
            .conv_f32
            .checked_mul(4)
            .ok_or(BackendError::InvalidCapability(
                "CUDA state staging conv overflow",
            ))?;
        let out_bytes = need
            .out_f32
            .checked_mul(4)
            .ok_or(BackendError::InvalidCapability(
                "CUDA state staging output overflow",
            ))?;
        let attn_bytes = need
            .attn_f32
            .checked_mul(4)
            .ok_or(BackendError::InvalidCapability(
                "CUDA state staging attention overflow",
            ))?;

        let cur_in = staging.dev_in.as_ref().map_or(0, CudaBuffer::byte_len);
        let cur_conv = staging
            .dev_conv_out
            .as_ref()
            .map_or(0, CudaBuffer::byte_len);
        let cur_out = staging.dev_out.as_ref().map_or(0, CudaBuffer::byte_len);
        let cur_attn = staging.dev_attn.as_ref().map_or(0, CudaBuffer::byte_len);

        let delta_vram = (in_bytes.saturating_sub(cur_in) as u64)
            .checked_add(conv_bytes.saturating_sub(cur_conv) as u64)
            .and_then(|v| v.checked_add(out_bytes.saturating_sub(cur_out) as u64))
            .and_then(|v| v.checked_add(attn_bytes.saturating_sub(cur_attn) as u64))
            .ok_or(BackendError::InvalidCapability(
                "CUDA state staging VRAM overflow",
            ))?;
        let total_needed =
            delta_vram
                .checked_add(extra_vram)
                .ok_or(BackendError::InvalidCapability(
                    "CUDA state layer VRAM overflow",
                ))?;
        if total_needed > vram_budget.saturating_sub(vram_allocated) {
            return Err(BackendError::HardwareUnavailable(
                "CUDA state layer exceeds remaining VRAM budget",
            ));
        }
        Ok(StagingBytes {
            in_bytes,
            conv_bytes,
            out_bytes,
            attn_bytes,
        })
    }

    fn grow_staging_f32(
        ctx: &Arc<CudaContext>,
        vram_allocated: &mut u64,
        staging: &mut StateStaging,
        need_in_f32: usize,
        need_out_f32: usize,
        bytes: StagingBytes,
    ) -> Result<(), BackendError> {
        let StagingBytes {
            in_bytes,
            conv_bytes,
            out_bytes,
            attn_bytes,
        } = bytes;
        let cur_in = staging.dev_in.as_ref().map_or(0, CudaBuffer::byte_len);
        let cur_conv = staging
            .dev_conv_out
            .as_ref()
            .map_or(0, CudaBuffer::byte_len);
        let cur_out = staging.dev_out.as_ref().map_or(0, CudaBuffer::byte_len);
        let cur_attn = staging.dev_attn.as_ref().map_or(0, CudaBuffer::byte_len);

        // Allocate all required device and pinned host buffers independently before committing
        // mutations so partial allocation failures leave `staging` and `*vram_allocated` intact.
        let new_dev_in = if in_bytes > cur_in {
            Some(CudaBuffer::alloc(Arc::clone(ctx), in_bytes)?)
        } else {
            None
        };
        let new_pin_in = if staging
            .pinned_in
            .as_ref()
            .is_none_or(|p| p.as_slice().len() < need_in_f32)
        {
            Some(CudaPinnedBuffer::alloc_f32(Arc::clone(ctx), need_in_f32)?)
        } else {
            None
        };
        let new_dev_conv = if conv_bytes > cur_conv {
            Some(CudaBuffer::alloc(Arc::clone(ctx), conv_bytes)?)
        } else {
            None
        };
        let new_dev_out = if out_bytes > cur_out {
            Some(CudaBuffer::alloc(Arc::clone(ctx), out_bytes)?)
        } else {
            None
        };
        let new_dev_attn = if attn_bytes > cur_attn {
            Some(CudaBuffer::alloc(Arc::clone(ctx), attn_bytes)?)
        } else {
            None
        };
        let new_pin_out = if staging
            .pinned_out
            .as_ref()
            .is_none_or(|p| p.as_slice().len() < need_out_f32)
        {
            Some(CudaPinnedBuffer::alloc_f32(Arc::clone(ctx), need_out_f32)?)
        } else {
            None
        };

        if let Some(dev) = new_dev_in {
            *vram_allocated = vram_allocated
                .saturating_sub(cur_in as u64)
                .saturating_add(in_bytes as u64);
            staging.dev_in = Some(dev);
        }
        if let Some(pin) = new_pin_in {
            staging.pinned_in = Some(pin);
        }
        if let Some(dev) = new_dev_conv {
            *vram_allocated = vram_allocated
                .saturating_sub(cur_conv as u64)
                .saturating_add(conv_bytes as u64);
            staging.dev_conv_out = Some(dev);
        }
        if let Some(dev) = new_dev_out {
            *vram_allocated = vram_allocated
                .saturating_sub(cur_out as u64)
                .saturating_add(out_bytes as u64);
            staging.dev_out = Some(dev);
        }
        if let Some(pin) = new_pin_out {
            staging.pinned_out = Some(pin);
        }
        if let Some(dev) = new_dev_attn {
            *vram_allocated = vram_allocated
                .saturating_sub(cur_attn as u64)
                .saturating_add(attn_bytes as u64);
            staging.dev_attn = Some(dev);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn alloc_kv_layer_with_sparse(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &CudaStream,
        vram_budget: u64,
        vram_allocated: &mut u64,
        spec: AttentionSpec,
        max_seq_len: usize,
        precision: KvPrecision,
        max_selected_positions: usize,
    ) -> Result<usize, BackendError> {
        let head_dim = spec.head_dim();
        if max_seq_len == 0 || u32::try_from(max_seq_len).is_err() {
            return Err(BackendError::InvalidCapability(
                "KV max_seq_len must be in 1..=u32::MAX",
            ));
        }
        if max_selected_positions > max_seq_len {
            return Err(BackendError::InvalidCapability(
                "KV max_selected_positions exceeds max_seq_len",
            ));
        }
        if !(WARP_SIZE..=MAX_CUDA_HEAD_DIM).contains(&head_dim)
            || !head_dim.is_multiple_of(WARP_SIZE)
        {
            return Err(BackendError::InvalidCapability(
                "CUDA GQA requires head_dim in 32..=256 and a multiple of 32",
            ));
        }
        let q_heads = spec.num_attention_heads();
        let kv_heads = spec.num_key_value_heads();
        let q_dim = q_heads
            .checked_mul(head_dim)
            .ok_or(BackendError::InvalidCapability("KV q_dim overflow"))?;
        let kv_dim = kv_heads
            .checked_mul(head_dim)
            .ok_or(BackendError::InvalidCapability("KV kv_dim overflow"))?;
        if u32::try_from(q_heads).is_err()
            || u32::try_from(kv_heads).is_err()
            || u32::try_from(kv_dim).is_err()
        {
            return Err(BackendError::InvalidCapability(
                "KV head geometry exceeds u32 kernel launch bounds",
            ));
        }

        let buf_bytes = match precision {
            KvPrecision::F32 => max_seq_len
                .checked_mul(kv_dim)
                .and_then(|v| v.checked_mul(4))
                .ok_or(BackendError::InvalidCapability("KV F32 byte overflow"))?,
            KvPrecision::F16 => max_seq_len
                .checked_mul(kv_dim)
                .and_then(|v| v.checked_mul(2))
                .ok_or(BackendError::InvalidCapability("KV F16 byte overflow"))?,
            KvPrecision::Q8_0 => {
                let blocks_per_token = kv_dim / QK8_0;
                max_seq_len
                    .checked_mul(blocks_per_token)
                    .and_then(|v| v.checked_mul(Q8_0_BLOCK_BYTES))
                    .ok_or(BackendError::InvalidCapability("KV Q8_0 byte overflow"))?
            }
        };
        let total_kv_vram = (buf_bytes as u64)
            .checked_mul(2)
            .ok_or(BackendError::InvalidCapability("KV total VRAM overflow"))?;

        // Input layout in `dev_in` for a step of up to `MAX_BATCH_COLUMNS` columns:
        //   [q (K*q_dim), gate (K*q_dim if gated), k (K*kv_dim), v (K*kv_dim),
        //    col_tab (COL_TAB_STRIDE*K), sel_pos (K*max_selected_positions)].
        // Output: K*q_dim. Attention scratch: scores, alpha and p over one column's worst case
        // (`q_heads * max_seq_len` positions); wider steps are split into column groups.
        let gate_dim = if spec.output_gate() { q_dim } else { 0 };
        let per_col_in_f32 = q_dim
            .checked_add(gate_dim)
            .and_then(|v| v.checked_add(kv_dim))
            .and_then(|v| v.checked_add(kv_dim))
            .and_then(|v| v.checked_add(max_selected_positions))
            .and_then(|v| v.checked_add(COL_TAB_STRIDE))
            .ok_or(BackendError::InvalidCapability("KV staging size overflow"))?;
        let need_in_f32 = per_col_in_f32
            .checked_mul(MAX_BATCH_COLUMNS)
            .ok_or(BackendError::InvalidCapability("KV staging size overflow"))?;
        let need_out_f32 = q_dim
            .checked_mul(MAX_BATCH_COLUMNS)
            .ok_or(BackendError::InvalidCapability("KV staging size overflow"))?;
        let need_attn_f32 = q_heads
            .checked_mul(max_seq_len)
            .and_then(|v| v.checked_mul(3))
            .ok_or(BackendError::InvalidCapability("KV staging size overflow"))?;
        if u32::try_from(need_in_f32).is_err()
            || u32::try_from(need_out_f32).is_err()
            || u32::try_from(need_attn_f32).is_err()
        {
            return Err(BackendError::InvalidCapability(
                "KV staging geometry exceeds u32 kernel table bounds",
            ));
        }

        let bytes = Self::check_staging_and_layer_budget(
            &self.staging,
            vram_budget,
            *vram_allocated,
            StagingNeed {
                in_f32: need_in_f32,
                conv_f32: 0,
                out_f32: need_out_f32,
                attn_f32: need_attn_f32,
            },
            total_kv_vram,
        )?;
        self.ensure_module(ctx)?;
        Self::grow_staging_f32(
            ctx,
            vram_allocated,
            &mut self.staging,
            need_in_f32,
            need_out_f32,
            bytes,
        )?;

        let mut keys = CudaBuffer::alloc(Arc::clone(ctx), buf_bytes)?;
        let mut values = CudaBuffer::alloc(Arc::clone(ctx), buf_bytes)?;
        let zero_res = (|| -> Result<(), BackendError> {
            // SAFETY: `keys` and `values` stay alive and unused until `stream.synchronize()` below.
            unsafe {
                keys.zero_async(stream)?;
                values.zero_async(stream)?;
            }
            Ok(())
        })();
        let sync_res = stream.synchronize();
        zero_res?;
        sync_res?;

        *vram_allocated = vram_allocated.saturating_add(total_kv_vram);
        let idx = self.kv_layers.len();
        self.kv_layers.push(CudaKvLayer {
            spec,
            precision,
            max_seq_len,
            max_selected_positions,
            seq_len: 0,
            keys,
            values,
        });
        Ok(idx)
    }

    /// The device key and value caches of KV layer `idx` (read by the `bench-qsa` reference kernel).
    pub(crate) fn kv_layer_buffers(
        &self,
        idx: usize,
    ) -> Result<(&CudaBuffer, &CudaBuffer), BackendError> {
        self.kv_layers
            .get(idx)
            .map(|l| (&l.keys, &l.values))
            .ok_or(BackendError::InvalidCapability("invalid CudaKvLayerHandle"))
    }

    pub(crate) fn kv_seq_len(&self, idx: usize) -> Result<usize, BackendError> {
        self.kv_layers
            .get(idx)
            .map(|l| l.seq_len)
            .ok_or(BackendError::InvalidCapability("invalid CudaKvLayerHandle"))
    }

    pub(crate) fn kv_rollback_to(
        &mut self,
        idx: usize,
        new_seq_len: usize,
    ) -> Result<(), BackendError> {
        let layer = self
            .kv_layers
            .get_mut(idx)
            .ok_or(BackendError::InvalidCapability("invalid CudaKvLayerHandle"))?;
        if new_seq_len > layer.seq_len {
            return Err(BackendError::InvalidCapability(
                "cannot roll back CUDA KV cache forward past current seq_len",
            ));
        }
        layer.seq_len = new_seq_len;
        Ok(())
    }

    pub(crate) fn kv_reset(&mut self, idx: usize) -> Result<(), BackendError> {
        let layer = self
            .kv_layers
            .get_mut(idx)
            .ok_or(BackendError::InvalidCapability("invalid CudaKvLayerHandle"))?;
        layer.seq_len = 0;
        Ok(())
    }

    /// Appends one token's `(k_normed, v)` into GPU VRAM KV cache without running GQA decode
    /// (used for fast MTP KV prompt synchronization).
    pub(crate) fn kv_append_only(
        &mut self,
        stream: &CudaStream,
        idx: usize,
        k_normed: &[f32],
        v: &[f32],
    ) -> Result<(), BackendError> {
        let layer = self
            .kv_layers
            .get_mut(idx)
            .ok_or(BackendError::InvalidCapability("invalid CudaKvLayerHandle"))?;
        if layer.seq_len >= layer.max_seq_len {
            return Err(BackendError::InvalidCapability("CUDA KV cache is full"));
        }
        let kv_dim = layer.spec.num_key_value_heads() * layer.spec.head_dim();
        if k_normed.len() != kv_dim {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: kv_dim,
                actual: k_normed.len(),
            });
        }
        if v.len() != kv_dim {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: kv_dim,
                actual: v.len(),
            });
        }
        if !k_normed.iter().all(|x| x.is_finite()) || !v.iter().all(|x| x.is_finite()) {
            return Err(BackendError::InvalidCapability(
                "non-finite value passed to CUDA KV append",
            ));
        }
        let module = self
            .module
            .as_ref()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state module not loaded",
            ))?;
        let kernels = self
            .kernels
            .as_ref()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state kernels not loaded",
            ))?;
        let pinned_in =
            self.staging
                .pinned_in
                .as_mut()
                .ok_or(BackendError::HardwareUnavailable(
                    "CUDA state pinned_in missing",
                ))?;
        let dev_in = self
            .staging
            .dev_in
            .as_mut()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state dev_in missing",
            ))?;
        let total_in_f32 = kv_dim * 2;
        if pinned_in.as_slice().len() < total_in_f32 {
            return Err(BackendError::HardwareUnavailable(
                "CUDA state pinned_in under-allocated for KV append",
            ));
        }
        {
            let pin = pinned_in.as_mut_slice();
            pin[0..kv_dim].copy_from_slice(k_normed);
            pin[kv_dim..total_in_f32].copy_from_slice(v);
        }
        let in_bytes = pinned_in.as_bytes(total_in_f32)?;
        let base_in_ptr = dev_in.device_ptr();
        let k_in_ptr = base_in_ptr;
        let v_in_ptr = base_in_ptr + (kv_dim as u64) * 4;

        let run_res = (|| -> Result<(), BackendError> {
            // SAFETY: `pinned_in` remains alive and unmodified until `stream.synchronize()` below.
            unsafe {
                dev_in.copy_from_host_async(in_bytes, stream)?;
            }
            Self::launch_kv_append(
                module,
                kernels,
                layer,
                stream,
                k_in_ptr,
                v_in_ptr,
                layer.seq_len as u32,
                1,
            )
        })();
        let sync_res = stream.synchronize();
        run_res?;
        sync_res?;
        layer.seq_len += 1;
        Ok(())
    }

    /// Enqueues the KV append of `n_tokens` consecutive tokens at `pos` from `k_in_ptr` /
    /// `v_in_ptr` (`[n_tokens][kv_dim]` f32 on the device) into `layer`'s cache.
    #[allow(clippy::too_many_arguments)]
    fn launch_kv_append(
        module: &CudaModule,
        kernels: &StateKernels,
        layer: &mut CudaKvLayer,
        stream: &CudaStream,
        k_in_ptr: CuDevicePtr,
        v_in_ptr: CuDevicePtr,
        pos: u32,
        n_tokens: u32,
    ) -> Result<(), BackendError> {
        let kv_dim = layer.spec.num_key_value_heads() * layer.spec.head_dim();
        let mut keys_ptr = layer.keys.device_ptr();
        let mut values_ptr = layer.values.device_ptr();
        let mut k_in_ptr = k_in_ptr;
        let mut v_in_ptr = v_in_ptr;
        let mut pos_u32 = pos;
        let mut n_tokens_u32 = n_tokens;
        match layer.precision {
            KvPrecision::F32 | KvPrecision::F16 => {
                let mut stride_u32 = kv_dim as u32;
                let func = if layer.precision == KvPrecision::F32 {
                    kernels.kv_append_f32
                } else {
                    kernels.kv_append_f16
                };
                let mut params = param_ptrs!(
                    keys_ptr,
                    values_ptr,
                    k_in_ptr,
                    v_in_ptr,
                    pos_u32,
                    stride_u32,
                    n_tokens_u32
                );
                let threads = 256u32;
                let grid_x = (stride_u32 * n_tokens_u32).div_ceil(threads);
                // SAFETY: `params` matches `fwe_kv_append_{f32,f16}` signature.
                unsafe { module.launch_2d(func, grid_x, threads, 1, stream, &mut params) }
            }
            KvPrecision::Q8_0 => {
                let mut blocks_u32 = (kv_dim / QK8_0) as u32;
                let mut params = param_ptrs!(
                    keys_ptr,
                    values_ptr,
                    k_in_ptr,
                    v_in_ptr,
                    pos_u32,
                    blocks_u32,
                    n_tokens_u32
                );
                // SAFETY: `params` matches `fwe_kv_append_q8_0` signature (1 warp per 32-elem block).
                unsafe {
                    module.launch_2d(
                        kernels.kv_append_q8_0,
                        blocks_u32 * n_tokens_u32,
                        32,
                        1,
                        stream,
                        &mut params,
                    )
                }
            }
        }
    }

    /// Appends every column's `(k_normed, v)` at `seq_len..seq_len + K` and attends each column
    /// over its own positions (the causal prefix through its own token, or its sparse selection)
    /// in one stream pass: one H2D copy, one append launch, the score / prep / recurrence
    /// launches per column group, one D2H copy and one synchronization. `out` receives
    /// `[K][q_heads * head_dim]`.
    pub(crate) fn kv_append_and_gqa_columns(
        &mut self,
        stream: &CudaStream,
        idx: usize,
        columns: &[AttentionColumn<'_>],
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        let layer = self
            .kv_layers
            .get_mut(idx)
            .ok_or(BackendError::InvalidCapability("invalid CudaKvLayerHandle"))?;
        let n_cols = columns.len();
        if n_cols == 0 || n_cols > MAX_BATCH_COLUMNS {
            return Err(BackendError::InvalidCapability(
                "CUDA GQA step needs 1..=MAX_BATCH_COLUMNS columns",
            ));
        }
        if layer.seq_len + n_cols > layer.max_seq_len {
            return Err(BackendError::InvalidCapability("CUDA KV cache is full"));
        }
        let q_heads = layer.spec.num_attention_heads();
        let kv_heads = layer.spec.num_key_value_heads();
        let head_dim = layer.spec.head_dim();
        let q_dim = q_heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let gated = layer.spec.output_gate();
        if out.len() != n_cols * q_dim {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: n_cols * q_dim,
                actual: out.len(),
            });
        }

        let mut n_pos = [0usize; MAX_BATCH_COLUMNS];
        let mut sel_total = 0usize;
        for (c, col) in columns.iter().enumerate() {
            if col.q_normed.len() != q_dim {
                return Err(BackendError::ActivationSliceLengthMismatch {
                    expected: q_dim,
                    actual: col.q_normed.len(),
                });
            }
            if col.k_normed.len() != kv_dim {
                return Err(BackendError::ActivationSliceLengthMismatch {
                    expected: kv_dim,
                    actual: col.k_normed.len(),
                });
            }
            if col.v.len() != kv_dim {
                return Err(BackendError::ActivationSliceLengthMismatch {
                    expected: kv_dim,
                    actual: col.v.len(),
                });
            }
            match (gated, col.gate) {
                (true, Some(g)) if g.len() == q_dim => {}
                (true, Some(g)) => {
                    return Err(BackendError::ActivationSliceLengthMismatch {
                        expected: q_dim,
                        actual: g.len(),
                    });
                }
                (true, None) => {
                    return Err(BackendError::InvalidCapability(
                        "gated attention layer requires gate tensor",
                    ));
                }
                (false, Some(_)) => {
                    return Err(BackendError::InvalidCapability(
                        "ungated attention layer received unexpected gate tensor",
                    ));
                }
                (false, None) => {}
            }
            if !col.q_normed.iter().all(|x| x.is_finite())
                || !col.k_normed.iter().all(|x| x.is_finite())
                || !col.v.iter().all(|x| x.is_finite())
                || col.gate.is_some_and(|g| !g.iter().all(|x| x.is_finite()))
            {
                return Err(BackendError::InvalidCapability(
                    "non-finite value passed to CUDA KV/GQA step",
                ));
            }
            n_pos[c] = match col.selected_positions {
                Some(sel) => {
                    if sel.is_empty() {
                        return Err(BackendError::InvalidCapability(
                            "sparse CUDA GQA requires at least one selected position",
                        ));
                    }
                    if sel.len() > layer.max_selected_positions {
                        return Err(BackendError::InvalidCapability(
                            "sparse CUDA GQA selected_positions exceeds layer capacity",
                        ));
                    }
                    let max_valid_pos = (layer.seq_len + c) as u32;
                    if !sel.windows(2).all(|w| w[0] < w[1]) {
                        return Err(BackendError::InvalidCapability(
                            "sparse CUDA GQA selected_positions must be strictly increasing",
                        ));
                    }
                    if sel[sel.len() - 1] > max_valid_pos {
                        return Err(BackendError::InvalidCapability(
                            "sparse CUDA GQA selected position exceeds appended sequence length",
                        ));
                    }
                    sel_total += sel.len();
                    sel.len()
                }
                None => layer.seq_len + c + 1,
            };
        }

        let module = self
            .module
            .as_ref()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state module not loaded",
            ))?;
        let kernels = self
            .kernels
            .as_ref()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state kernels not loaded",
            ))?;
        let pinned_in =
            self.staging
                .pinned_in
                .as_mut()
                .ok_or(BackendError::HardwareUnavailable(
                    "CUDA state pinned_in missing",
                ))?;
        let pinned_out =
            self.staging
                .pinned_out
                .as_mut()
                .ok_or(BackendError::HardwareUnavailable(
                    "CUDA state pinned_out missing",
                ))?;
        let dev_in = self
            .staging
            .dev_in
            .as_mut()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state dev_in missing",
            ))?;
        let dev_out = self
            .staging
            .dev_out
            .as_mut()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state dev_out missing",
            ))?;
        let dev_attn = self
            .staging
            .dev_attn
            .as_ref()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state dev_attn missing",
            ))?;

        // Pinned input layout (f32 slots; u32 tables are stored as raw bits):
        //   [q: K*q_dim][gate: K*q_dim if gated][k: K*kv_dim][v: K*kv_dim]
        //   [col_tab: COL_TAB_STRIDE*K][sel: every sparse column's positions back to back]
        let gate_dim = if gated { q_dim } else { 0 };
        let gate_off = n_cols * q_dim;
        let k_off = gate_off + n_cols * gate_dim;
        let v_off = k_off + n_cols * kv_dim;
        let tab_off = v_off + n_cols * kv_dim;
        let sel_off = tab_off + COL_TAB_STRIDE * n_cols;
        let total_in_f32 = sel_off + sel_total;
        if pinned_in.as_slice().len() < total_in_f32
            || pinned_out.as_slice().len() < n_cols * q_dim
            || dev_out.byte_len() < n_cols * q_dim * 4
        {
            return Err(BackendError::HardwareUnavailable(
                "CUDA state staging under-allocated for KV step",
            ));
        }
        // Scores, alpha and p each get one third of `dev_attn`; columns are grouped so that a
        // group's `sum(q_heads * n_pos)` fits one third.
        let attn_cap_f32 = dev_attn.byte_len() / (4 * 3);
        if attn_cap_f32 < q_heads * n_pos.iter().take(n_cols).copied().max().unwrap_or(0) {
            return Err(BackendError::HardwareUnavailable(
                "CUDA state dev_attn under-allocated for KV step",
            ));
        }

        // Column groups: (first column, column count, largest n_pos in the group).
        let mut groups = [(0usize, 0usize, 0usize); MAX_BATCH_COLUMNS];
        let mut n_groups = 0usize;
        {
            let pin = pinned_in.as_mut_slice();
            let mut sel_cursor = 0usize;
            let mut group_used = 0usize;
            for (c, col) in columns.iter().enumerate() {
                pin[c * q_dim..(c + 1) * q_dim].copy_from_slice(col.q_normed);
                if let Some(g) = col.gate {
                    pin[gate_off + c * q_dim..gate_off + (c + 1) * q_dim].copy_from_slice(g);
                }
                pin[k_off + c * kv_dim..k_off + (c + 1) * kv_dim].copy_from_slice(col.k_normed);
                pin[v_off + c * kv_dim..v_off + (c + 1) * kv_dim].copy_from_slice(col.v);

                let need = q_heads * n_pos[c];
                if n_groups == 0 || group_used + need > attn_cap_f32 {
                    groups[n_groups] = (c, 0, 0);
                    n_groups += 1;
                    group_used = 0;
                }
                let group = &mut groups[n_groups - 1];
                group.1 += 1;
                group.2 = group.2.max(n_pos[c]);

                let sel_slot = match col.selected_positions {
                    Some(sel) => {
                        for (dst, &pos) in pin
                            [sel_off + sel_cursor..sel_off + sel_cursor + sel.len()]
                            .iter_mut()
                            .zip(sel.iter())
                        {
                            *dst = f32::from_bits(pos);
                        }
                        let slot = sel_cursor as u32;
                        sel_cursor += sel.len();
                        slot
                    }
                    None => COL_DENSE,
                };
                let tab =
                    &mut pin[tab_off + COL_TAB_STRIDE * c..tab_off + COL_TAB_STRIDE * (c + 1)];
                tab[0] = f32::from_bits(n_pos[c] as u32);
                tab[1] = f32::from_bits(sel_slot);
                tab[2] = f32::from_bits(group_used as u32);
                group_used += need;
            }
        }
        let in_bytes = pinned_in.as_bytes(total_in_f32)?;

        let base_in_ptr = dev_in.device_ptr();
        let k_in_ptr = base_in_ptr + (k_off as u64) * 4;
        let v_in_ptr = base_in_ptr + (v_off as u64) * 4;
        let mut sel_ptr: CuDevicePtr = base_in_ptr + (sel_off as u64) * 4;
        let mut keys_ptr = layer.keys.device_ptr();
        let mut values_ptr = layer.values.device_ptr();
        let attn_base = dev_attn.device_ptr();
        let mut scores_ptr = attn_base;
        let mut alpha_ptr = attn_base + (attn_cap_f32 as u64) * 4;
        let mut p_ptr = attn_base + (attn_cap_f32 as u64) * 8;
        let mut q_heads_u32 = q_heads as u32;
        let mut kv_heads_u32 = kv_heads as u32;
        let mut head_dim_u32 = head_dim as u32;
        let mut has_gate_u32 = u32::from(gated);
        let mut kv_kind_u32 = kv_kind(layer.precision);
        let recur_smem = recur_shared_bytes(layer.precision);

        let run_res = (|| -> Result<(), BackendError> {
            // SAFETY: `pinned_in` remains alive and unmodified until `stream.synchronize()` below.
            unsafe {
                dev_in.copy_from_host_async(in_bytes, stream)?;
            }
            Self::launch_kv_append(
                module,
                kernels,
                layer,
                stream,
                k_in_ptr,
                v_in_ptr,
                layer.seq_len as u32,
                n_cols as u32,
            )?;

            for &(first, count, max_n_pos) in &groups[..n_groups] {
                let mut q_ptr = base_in_ptr + ((first * q_dim) as u64) * 4;
                let mut gate_ptr = base_in_ptr + ((gate_off + first * gate_dim) as u64) * 4;
                let mut tab_ptr = base_in_ptr + ((tab_off + COL_TAB_STRIDE * first) as u64) * 4;
                let mut out_ptr = dev_out.device_ptr() + ((first * q_dim) as u64) * 4;
                let mut n_cols_u32 = count as u32;
                let mut max_n_pos_u32 = max_n_pos as u32;

                let mut score_params = param_ptrs!(
                    q_ptr,
                    keys_ptr,
                    sel_ptr,
                    tab_ptr,
                    scores_ptr,
                    n_cols_u32,
                    max_n_pos_u32,
                    q_heads_u32,
                    kv_heads_u32,
                    head_dim_u32,
                    kv_kind_u32
                );
                let score_grid = count
                    .checked_mul(q_heads)
                    .and_then(|v| v.checked_mul(max_n_pos))
                    .map(|v| v.div_ceil(8))
                    .and_then(|v| u32::try_from(v).ok())
                    .filter(|&g| g <= i32::MAX as u32)
                    .ok_or(BackendError::InvalidCapability(
                        "CUDA GQA score grid exceeds 1D launch bounds",
                    ))?;
                // SAFETY: `score_params` matches `fwe_qsa_score` (8 warps per 256-thread block).
                unsafe {
                    module.launch_2d(
                        kernels.qsa_score,
                        score_grid,
                        256,
                        1,
                        stream,
                        &mut score_params,
                    )?;
                }

                let mut prep_params = param_ptrs!(
                    scores_ptr,
                    alpha_ptr,
                    p_ptr,
                    tab_ptr,
                    n_cols_u32,
                    q_heads_u32
                );
                // SAFETY: `prep_params` matches `fwe_qsa_prep` (one 256-thread block per column head).
                unsafe {
                    module.launch_2d(
                        kernels.qsa_prep,
                        n_cols_u32 * q_heads_u32,
                        256,
                        1,
                        stream,
                        &mut prep_params,
                    )?;
                }

                let mut recur_params = param_ptrs!(
                    gate_ptr,
                    values_ptr,
                    alpha_ptr,
                    p_ptr,
                    sel_ptr,
                    tab_ptr,
                    out_ptr,
                    n_cols_u32,
                    q_heads_u32,
                    kv_heads_u32,
                    head_dim_u32,
                    has_gate_u32,
                    kv_kind_u32
                );
                let recur_grid = n_cols_u32 * q_heads_u32 * (head_dim_u32 / WARP_SIZE as u32);
                // SAFETY: `recur_params` matches `fwe_qsa_recur` (RECUR_THREADS per block, dynamic
                // shared memory sized for this precision's value blocks).
                unsafe {
                    module.launch_2d_shared(
                        kernels.qsa_recur,
                        recur_grid,
                        RECUR_THREADS,
                        1,
                        recur_smem,
                        stream,
                        &mut recur_params,
                    )?;
                }
            }

            let out_bytes = pinned_out.as_mut_bytes(n_cols * q_dim)?;
            // SAFETY: `pinned_out` remains alive and unread until `stream.synchronize()` below.
            unsafe {
                dev_out.copy_to_host_async(out_bytes, stream)?;
            }
            Ok(())
        })();
        let sync_res = stream.synchronize();
        run_res?;
        sync_res?;

        let host_out = &pinned_out.as_slice()[..n_cols * q_dim];
        if !host_out.iter().all(|x| x.is_finite()) {
            return Err(BackendError::InvalidCapability(
                "CUDA GQA kernel produced non-finite output",
            ));
        }
        out.copy_from_slice(host_out);
        layer.seq_len += n_cols;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn alloc_gdn_layer(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &CudaStream,
        vram_budget: u64,
        vram_allocated: &mut u64,
        spec: LinearAttentionSpec,
        conv_weight: &[f32],
        a_param: &[f32],
        dt_bias: &[f32],
        norm_weight: &[f32],
        enable_snapshot: bool,
    ) -> Result<usize, BackendError> {
        let nk = spec.num_key_heads();
        let dk = spec.key_head_dim();
        let nv = spec.num_value_heads();
        let dv = spec.value_head_dim();
        let conv_k = spec.conv_kernel_dim();

        if dk == 0
            || dk > MAX_CUDA_HEAD_DIM
            || !(WARP_SIZE..=MAX_CUDA_HEAD_DIM).contains(&dv)
            || !dv.is_multiple_of(WARP_SIZE)
        {
            return Err(BackendError::InvalidCapability(
                "CUDA GDN requires dk in 1..=256 and dv in 32..=256 (multiple of 32)",
            ));
        }
        let key_dim = nk
            .checked_mul(dk)
            .ok_or(BackendError::InvalidCapability("GDN key_dim overflow"))?;
        let val_dim = nv
            .checked_mul(dv)
            .ok_or(BackendError::InvalidCapability("GDN val_dim overflow"))?;
        let conv_dim = key_dim
            .checked_mul(2)
            .and_then(|v| v.checked_add(val_dim))
            .ok_or(BackendError::InvalidCapability("GDN conv_dim overflow"))?;
        if u32::try_from(nk).is_err()
            || u32::try_from(nv).is_err()
            || u32::try_from(conv_k).is_err()
            || u32::try_from(conv_dim).is_err()
        {
            return Err(BackendError::InvalidCapability(
                "GDN geometry exceeds u32 kernel launch bounds",
            ));
        }
        let conv_elems = conv_dim
            .checked_mul(conv_k)
            .ok_or(BackendError::InvalidCapability("GDN conv_window overflow"))?;
        let state_elems = nv
            .checked_mul(dk)
            .and_then(|v| v.checked_mul(dv))
            .ok_or(BackendError::InvalidCapability("GDN state overflow"))?;

        if conv_weight.len() != conv_elems {
            return Err(BackendError::WeightSliceLengthMismatch {
                expected: conv_elems,
                actual: conv_weight.len(),
            });
        }
        if a_param.len() != nv {
            return Err(BackendError::WeightSliceLengthMismatch {
                expected: nv,
                actual: a_param.len(),
            });
        }
        if dt_bias.len() != nv {
            return Err(BackendError::WeightSliceLengthMismatch {
                expected: nv,
                actual: dt_bias.len(),
            });
        }
        if norm_weight.len() != dv {
            return Err(BackendError::WeightSliceLengthMismatch {
                expected: dv,
                actual: norm_weight.len(),
            });
        }
        if !conv_weight.iter().all(|x| x.is_finite())
            || !a_param.iter().all(|x| x.is_finite())
            || !dt_bias.iter().all(|x| x.is_finite())
            || !norm_weight.iter().all(|x| x.is_finite())
        {
            return Err(BackendError::InvalidCapability(
                "non-finite static weight passed to CUDA GDN layer",
            ));
        }

        let conv_bytes = conv_elems
            .checked_mul(4)
            .ok_or(BackendError::InvalidCapability("GDN conv byte overflow"))?;
        let state_bytes = state_elems
            .checked_mul(4)
            .ok_or(BackendError::InvalidCapability("GDN state byte overflow"))?;
        let nv_bytes = nv
            .checked_mul(4)
            .ok_or(BackendError::InvalidCapability("GDN nv byte overflow"))?;
        let dv_bytes = dv
            .checked_mul(4)
            .ok_or(BackendError::InvalidCapability("GDN dv byte overflow"))?;

        let state_multiplier = if enable_snapshot { 2u64 } else { 1u64 };
        let layer_vram = (conv_bytes as u64)
            .checked_mul(1 + state_multiplier)
            .and_then(|v| {
                (state_bytes as u64)
                    .checked_mul(state_multiplier)
                    .and_then(|s| v.checked_add(s))
            })
            .and_then(|v| {
                (nv_bytes as u64)
                    .checked_mul(2)
                    .and_then(|n| v.checked_add(n))
            })
            .and_then(|v| v.checked_add(dv_bytes as u64))
            .ok_or(BackendError::InvalidCapability("GDN layer VRAM overflow"))?;

        // Size device staging for up to `MAX_DECODE_COLUMNS` so fused K-column GDN mixers
        // (`qkv`, `z`, `a`, `b` -> `conv1d + recurrent` -> `ssm_out`) run without host round-trips.
        let per_col_in_f32 = conv_dim
            .checked_add(val_dim)
            .and_then(|v| v.checked_add(nv))
            .and_then(|v| v.checked_add(nv))
            .ok_or(BackendError::InvalidCapability(
                "GDN staging input overflow",
            ))?;
        let need_dev_in_f32 = per_col_in_f32.checked_mul(MAX_DECODE_COLUMNS).ok_or(
            BackendError::InvalidCapability("GDN K-column staging input overflow"),
        )?;
        let need_dev_out_f32 =
            val_dim
                .checked_mul(MAX_DECODE_COLUMNS)
                .ok_or(BackendError::InvalidCapability(
                    "GDN K-column staging output overflow",
                ))?;
        let need_dev_conv_f32 =
            conv_dim
                .checked_mul(MAX_DECODE_COLUMNS)
                .ok_or(BackendError::InvalidCapability(
                    "GDN K-column staging conv overflow",
                ))?;

        let bytes = Self::check_staging_and_layer_budget(
            &self.staging,
            vram_budget,
            *vram_allocated,
            StagingNeed {
                in_f32: need_dev_in_f32,
                conv_f32: need_dev_conv_f32,
                out_f32: need_dev_out_f32,
                attn_f32: 0,
            },
            layer_vram,
        )?;
        self.ensure_module(ctx)?;
        // The tile kernel holds one head's recurrent state in dynamic shared memory: raise the
        // function's ceiling to this layer's exact need (its ~2 KiB of static shared memory plus
        // this ceiling must stay within the device's per-block opt-in limit).
        let tile_state_bytes = dk.checked_mul(dv).and_then(|v| v.checked_mul(4)).ok_or(
            BackendError::InvalidCapability("GDN tile state byte overflow"),
        )?;
        if tile_state_bytes > MAX_TILE_STATE_BYTES {
            return Err(BackendError::InvalidCapability(
                "GDN tile state exceeds fused shared-memory capacity",
            ));
        }
        let need_ceiling = tile_state_bytes as u32;
        if need_ceiling > self.tile_shared_ceiling {
            let module = self
                .module
                .as_ref()
                .ok_or(BackendError::HardwareUnavailable(
                    "CUDA state module not loaded",
                ))?;
            let kernels = self
                .kernels
                .as_ref()
                .ok_or(BackendError::HardwareUnavailable(
                    "CUDA state kernels not loaded",
                ))?;
            module.set_function_max_dynamic_shared(kernels.gdn_recurrent_tile, need_ceiling)?;
            self.tile_shared_ceiling = need_ceiling;
        }
        Self::grow_staging_f32(
            ctx,
            vram_allocated,
            &mut self.staging,
            per_col_in_f32,
            val_dim,
            bytes,
        )?;

        let mut conv_window = CudaBuffer::alloc(Arc::clone(ctx), conv_bytes)?;
        let mut recurrent_state = CudaBuffer::alloc(Arc::clone(ctx), state_bytes)?;
        let mut conv_weight_dev = CudaBuffer::alloc(Arc::clone(ctx), conv_bytes)?;
        let mut a_param_dev = CudaBuffer::alloc(Arc::clone(ctx), nv_bytes)?;
        let mut dt_bias_dev = CudaBuffer::alloc(Arc::clone(ctx), nv_bytes)?;
        let mut norm_weight_dev = CudaBuffer::alloc(Arc::clone(ctx), dv_bytes)?;
        let (mut snap_conv, mut snap_recurrent) = if enable_snapshot {
            (
                Some(CudaBuffer::alloc(Arc::clone(ctx), conv_bytes)?),
                Some(CudaBuffer::alloc(Arc::clone(ctx), state_bytes)?),
            )
        } else {
            (None, None)
        };

        let init_res = (|| -> Result<(), BackendError> {
            // SAFETY: All device buffers and host static weight slices remain alive and unused
            // until `stream.synchronize()` completes below.
            unsafe {
                conv_window.zero_async(stream)?;
                recurrent_state.zero_async(stream)?;
                if let Some(sc) = snap_conv.as_mut() {
                    sc.zero_async(stream)?;
                }
                if let Some(sr) = snap_recurrent.as_mut() {
                    sr.zero_async(stream)?;
                }
                conv_weight_dev.copy_from_host_async(
                    core::slice::from_raw_parts(conv_weight.as_ptr().cast::<u8>(), conv_bytes),
                    stream,
                )?;
                a_param_dev.copy_from_host_async(
                    core::slice::from_raw_parts(a_param.as_ptr().cast::<u8>(), nv_bytes),
                    stream,
                )?;
                dt_bias_dev.copy_from_host_async(
                    core::slice::from_raw_parts(dt_bias.as_ptr().cast::<u8>(), nv_bytes),
                    stream,
                )?;
                norm_weight_dev.copy_from_host_async(
                    core::slice::from_raw_parts(norm_weight.as_ptr().cast::<u8>(), dv_bytes),
                    stream,
                )?;
            }
            Ok(())
        })();
        let sync_res = stream.synchronize();
        init_res?;
        sync_res?;

        let a_param_all_non_positive = a_param.iter().all(|&x| x <= 0.0);
        *vram_allocated = vram_allocated.saturating_add(layer_vram);
        let idx = self.gdn_layers.len();
        self.gdn_layers.push(CudaGdnLayer {
            spec,
            conv_dim,
            conv_window,
            recurrent_state,
            conv_weight: conv_weight_dev,
            a_param: a_param_dev,
            dt_bias: dt_bias_dev,
            norm_weight: norm_weight_dev,
            snap_conv,
            snap_recurrent,
            snap_valid: false,
            a_param_all_non_positive,
        });
        Ok(idx)
    }

    pub(crate) fn gdn_reset(
        &mut self,
        stream: &CudaStream,
        idx: usize,
    ) -> Result<(), BackendError> {
        let layer = self
            .gdn_layers
            .get_mut(idx)
            .ok_or(BackendError::InvalidCapability(
                "invalid CudaGdnLayerHandle",
            ))?;
        layer.snap_valid = false;
        let res = (|| -> Result<(), BackendError> {
            // SAFETY: `layer` buffers remain alive and exclusively borrowed until `stream.synchronize()`.
            unsafe {
                layer.conv_window.zero_async(stream)?;
                layer.recurrent_state.zero_async(stream)?;
            }
            Ok(())
        })();
        let sync_res = stream.synchronize();
        res?;
        sync_res?;
        Ok(())
    }

    pub(crate) fn gdn_capture_snapshot(
        &mut self,
        stream: &CudaStream,
        idx: usize,
    ) -> Result<(), BackendError> {
        let layer = self
            .gdn_layers
            .get_mut(idx)
            .ok_or(BackendError::InvalidCapability(
                "invalid CudaGdnLayerHandle",
            ))?;
        let (Some(snap_conv), Some(snap_rec)) =
            (layer.snap_conv.as_mut(), layer.snap_recurrent.as_mut())
        else {
            return Err(BackendError::InvalidCapability(
                "GDN layer was allocated without GPU snapshot buffers",
            ));
        };
        layer.snap_valid = false;
        let res = (|| -> Result<(), BackendError> {
            // SAFETY: `layer` buffers remain alive and exclusively borrowed until `stream.synchronize()`.
            unsafe {
                snap_conv.copy_from_device_async(&layer.conv_window, stream)?;
                snap_rec.copy_from_device_async(&layer.recurrent_state, stream)?;
            }
            Ok(())
        })();
        let sync_res = stream.synchronize();
        res?;
        sync_res?;
        layer.snap_valid = true;
        Ok(())
    }

    pub(crate) fn gdn_restore_snapshot(
        &mut self,
        stream: &CudaStream,
        idx: usize,
    ) -> Result<(), BackendError> {
        let layer = self
            .gdn_layers
            .get_mut(idx)
            .ok_or(BackendError::InvalidCapability(
                "invalid CudaGdnLayerHandle",
            ))?;
        if !layer.snap_valid {
            return Err(BackendError::InvalidCapability(
                "CUDA GDN snapshot has not been captured",
            ));
        }
        let (Some(snap_conv), Some(snap_rec)) =
            (layer.snap_conv.as_ref(), layer.snap_recurrent.as_ref())
        else {
            return Err(BackendError::InvalidCapability(
                "GDN layer was allocated without GPU snapshot buffers",
            ));
        };
        let res = (|| -> Result<(), BackendError> {
            // SAFETY: `layer` buffers remain alive and exclusively borrowed until `stream.synchronize()`.
            unsafe {
                layer
                    .conv_window
                    .copy_from_device_async(snap_conv, stream)?;
                layer
                    .recurrent_state
                    .copy_from_device_async(snap_rec, stream)?;
            }
            Ok(())
        })();
        let sync_res = stream.synchronize();
        res?;
        sync_res?;
        Ok(())
    }

    /// Zeroes all specified GDN layers on `stream` with a single `stream.synchronize()`.
    pub(crate) fn gdn_reset_batch(
        &mut self,
        stream: &CudaStream,
        indices: &[usize],
    ) -> Result<(), BackendError> {
        for &idx in indices {
            if idx >= self.gdn_layers.len() {
                return Err(BackendError::InvalidCapability(
                    "invalid CudaGdnLayerHandle",
                ));
            }
        }
        let res = (|| -> Result<(), BackendError> {
            for &idx in indices {
                let layer = &mut self.gdn_layers[idx];
                layer.snap_valid = false;
                // SAFETY: `layer` buffers stay alive until `stream.synchronize()` below.
                unsafe {
                    layer.conv_window.zero_async(stream)?;
                    layer.recurrent_state.zero_async(stream)?;
                }
            }
            Ok(())
        })();
        let sync_res = stream.synchronize();
        res?;
        sync_res?;
        Ok(())
    }

    /// Captures D2D snapshots of all specified GDN layers with a single `stream.synchronize()`.
    pub(crate) fn gdn_capture_snapshots_batch(
        &mut self,
        stream: &CudaStream,
        indices: &[usize],
    ) -> Result<(), BackendError> {
        for &idx in indices {
            let layer = self
                .gdn_layers
                .get(idx)
                .ok_or(BackendError::InvalidCapability(
                    "invalid CudaGdnLayerHandle",
                ))?;
            if layer.snap_conv.is_none() || layer.snap_recurrent.is_none() {
                return Err(BackendError::InvalidCapability(
                    "GDN layer was allocated without GPU snapshot buffers",
                ));
            }
        }
        for &idx in indices {
            self.gdn_layers[idx].snap_valid = false;
        }
        let res = (|| -> Result<(), BackendError> {
            for &idx in indices {
                let layer = &mut self.gdn_layers[idx];
                let (Some(snap_conv), Some(snap_rec)) =
                    (layer.snap_conv.as_mut(), layer.snap_recurrent.as_mut())
                else {
                    return Err(BackendError::InvalidCapability(
                        "GDN layer was allocated without GPU snapshot buffers",
                    ));
                };
                // SAFETY: `layer` buffers stay alive until `stream.synchronize()` below.
                unsafe {
                    snap_conv.copy_from_device_async(&layer.conv_window, stream)?;
                    snap_rec.copy_from_device_async(&layer.recurrent_state, stream)?;
                }
            }
            Ok(())
        })();
        let sync_res = stream.synchronize();
        res?;
        sync_res?;
        for &idx in indices {
            self.gdn_layers[idx].snap_valid = true;
        }
        Ok(())
    }

    /// Restores D2D snapshots of all specified GDN layers with a single `stream.synchronize()`.
    pub(crate) fn gdn_restore_snapshots_batch(
        &mut self,
        stream: &CudaStream,
        indices: &[usize],
    ) -> Result<(), BackendError> {
        for &idx in indices {
            let layer = self
                .gdn_layers
                .get(idx)
                .ok_or(BackendError::InvalidCapability(
                    "invalid CudaGdnLayerHandle",
                ))?;
            if !layer.snap_valid {
                return Err(BackendError::InvalidCapability(
                    "CUDA GDN snapshot has not been captured",
                ));
            }
            if layer.snap_conv.is_none() || layer.snap_recurrent.is_none() {
                return Err(BackendError::InvalidCapability(
                    "GDN layer was allocated without GPU snapshot buffers",
                ));
            }
        }
        let res = (|| -> Result<(), BackendError> {
            for &idx in indices {
                let layer = &mut self.gdn_layers[idx];
                let (Some(snap_conv), Some(snap_rec)) =
                    (layer.snap_conv.as_ref(), layer.snap_recurrent.as_ref())
                else {
                    return Err(BackendError::InvalidCapability(
                        "GDN layer was allocated without GPU snapshot buffers",
                    ));
                };
                // SAFETY: `layer` buffers stay alive until `stream.synchronize()` below.
                unsafe {
                    layer
                        .conv_window
                        .copy_from_device_async(snap_conv, stream)?;
                    layer
                        .recurrent_state
                        .copy_from_device_async(snap_rec, stream)?;
                }
            }
            Ok(())
        })();
        let sync_res = stream.synchronize();
        res?;
        sync_res?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gdn_conv_and_recurrent_step(
        &mut self,
        stream: &CudaStream,
        idx: usize,
        mixed_qkv_in: &[f32],
        z: &[f32],
        a: &[f32],
        b: &[f32],
        decay_convention: GdnDecayConvention,
        head_mapping: GdnHeadMapping,
        gate_act: GdnOutputGateAct,
        rms_norm_eps: f32,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        let layer = self
            .gdn_layers
            .get_mut(idx)
            .ok_or(BackendError::InvalidCapability(
                "invalid CudaGdnLayerHandle",
            ))?;
        let nk = layer.spec.num_key_heads();
        let dk = layer.spec.key_head_dim();
        let nv = layer.spec.num_value_heads();
        let dv = layer.spec.value_head_dim();
        let conv_k = layer.spec.conv_kernel_dim();
        let conv_dim = layer.conv_dim;
        let val_dim = nv * dv;

        if mixed_qkv_in.len() != conv_dim {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: conv_dim,
                actual: mixed_qkv_in.len(),
            });
        }
        if z.len() != val_dim {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: val_dim,
                actual: z.len(),
            });
        }
        if a.len() != nv {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: nv,
                actual: a.len(),
            });
        }
        if b.len() != nv {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: nv,
                actual: b.len(),
            });
        }
        if out.len() != val_dim {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: val_dim,
                actual: out.len(),
            });
        }
        if matches!(decay_convention, GdnDecayConvention::NegExpA)
            && !layer.a_param_all_non_positive
        {
            return Err(BackendError::InvalidCapability(
                "NegExpA convention requires all GDN a_param entries <= 0.0",
            ));
        }
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
            return Err(BackendError::InvalidCapability(
                "rms_norm_eps must be finite and positive",
            ));
        }
        if !mixed_qkv_in.iter().all(|x| x.is_finite())
            || !z.iter().all(|x| x.is_finite())
            || !a.iter().all(|x| x.is_finite())
            || !b.iter().all(|x| x.is_finite())
        {
            return Err(BackendError::InvalidCapability(
                "non-finite input passed to CUDA GDN step",
            ));
        }

        let module = self
            .module
            .as_ref()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state module not loaded",
            ))?;
        let kernels = self
            .kernels
            .as_ref()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state kernels not loaded",
            ))?;
        let pinned_in =
            self.staging
                .pinned_in
                .as_mut()
                .ok_or(BackendError::HardwareUnavailable(
                    "CUDA state pinned_in missing",
                ))?;
        let pinned_out =
            self.staging
                .pinned_out
                .as_mut()
                .ok_or(BackendError::HardwareUnavailable(
                    "CUDA state pinned_out missing",
                ))?;
        let dev_in = self
            .staging
            .dev_in
            .as_mut()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state dev_in missing",
            ))?;
        let dev_conv_out =
            self.staging
                .dev_conv_out
                .as_mut()
                .ok_or(BackendError::HardwareUnavailable(
                    "CUDA state dev_conv_out missing",
                ))?;
        let dev_out = self
            .staging
            .dev_out
            .as_mut()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state dev_out missing",
            ))?;

        let z_off = conv_dim;
        let a_off = z_off + val_dim;
        let b_off = a_off + nv;
        let total_in_f32 = b_off + nv;
        if pinned_in.as_slice().len() < total_in_f32 {
            return Err(BackendError::HardwareUnavailable(
                "CUDA state pinned_in under-allocated for GDN step",
            ));
        }
        {
            let pin = pinned_in.as_mut_slice();
            pin[0..conv_dim].copy_from_slice(mixed_qkv_in);
            pin[z_off..z_off + val_dim].copy_from_slice(z);
            pin[a_off..a_off + nv].copy_from_slice(a);
            pin[b_off..b_off + nv].copy_from_slice(b);
        }
        let in_bytes = pinned_in.as_bytes(total_in_f32)?;

        let base_in_ptr = dev_in.device_ptr();
        let mut mixed_in_ptr = base_in_ptr;
        let mut z_ptr = base_in_ptr + (z_off as u64) * 4;
        let mut a_ptr = base_in_ptr + (a_off as u64) * 4;
        let mut b_ptr = base_in_ptr + (b_off as u64) * 4;
        let mut conv_win_ptr = layer.conv_window.device_ptr();
        let mut conv_w_ptr = layer.conv_weight.device_ptr();
        let mut mixed_conv_ptr = dev_conv_out.device_ptr();
        let mut state_ptr = layer.recurrent_state.device_ptr();
        let mut a_param_ptr = layer.a_param.device_ptr();
        let mut dt_bias_ptr = layer.dt_bias.device_ptr();
        let mut norm_w_ptr = layer.norm_weight.device_ptr();
        let mut out_ptr = dev_out.device_ptr();

        let mut conv_dim_u32 = conv_dim as u32;
        let mut conv_k_u32 = conv_k as u32;
        let mut nk_u32 = nk as u32;
        let mut dk_u32 = dk as u32;
        let mut nv_u32 = nv as u32;
        let mut dv_u32 = dv as u32;
        let mut decay_mode_u32: u32 = match decay_convention {
            GdnDecayConvention::LogA => 0,
            GdnDecayConvention::NegExpA => 1,
        };
        let mut head_map_u32: u32 = match head_mapping {
            GdnHeadMapping::Grouped => 0,
            GdnHeadMapping::Cyclic => 1,
        };
        let mut gate_mode_u32: u32 = match gate_act {
            GdnOutputGateAct::Silu => 0,
            GdnOutputGateAct::Sigmoid => 1,
        };
        let mut eps_f32 = rms_norm_eps;

        let run_res = (|| -> Result<(), BackendError> {
            // SAFETY: `pinned_in` stays alive and unmodified until `stream.synchronize()` below.
            unsafe {
                dev_in.copy_from_host_async(in_bytes, stream)?;
            }

            // 1. Causal Conv1d + SiLU into `dev_conv_out` (stays in VRAM, zero PCIe hop).
            let mut conv_params: [*mut c_void; 6] = [
                core::ptr::from_mut(&mut conv_win_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut conv_w_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut mixed_in_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut mixed_conv_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut conv_dim_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut conv_k_u32).cast::<c_void>(),
            ];
            let threads = 256u32;
            let grid_x = conv_dim_u32.div_ceil(threads);
            // SAFETY: `conv_params` matches `fwe_gdn_conv1d_silu` signature.
            unsafe {
                module.launch_2d(
                    kernels.gdn_conv1d_silu,
                    grid_x,
                    threads,
                    1,
                    stream,
                    &mut conv_params,
                )?;
            }

            // 2. Recurrent DeltaNet state update + fused gated RMSNorm on same stream. One
            // tile launch with a single column: strides are unused because every offset is 0.
            let state_bytes = dk.checked_mul(dv).and_then(|v| v.checked_mul(4)).ok_or(
                BackendError::InvalidCapability("GDN tile state byte overflow"),
            )?;
            if state_bytes > MAX_TILE_STATE_BYTES {
                return Err(BackendError::InvalidCapability(
                    "GDN tile state exceeds fused shared-memory capacity",
                ));
            }
            let mut k_cols_u32 = 1u32;
            let mut snap_col_u32 = 1u32;
            let mut zero_stride_u32 = 0u32;
            let mut conv_stride_u32 = conv_dim as u32;
            let mut out_stride_u32 = val_dim as u32;
            let mut snap_state_ptr: CuDevicePtr = 0;
            let shared_bytes_u32 = state_bytes as u32;
            let mut rec_params: [*mut c_void; 25] = [
                core::ptr::from_mut(&mut state_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut mixed_conv_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut conv_stride_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut z_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut zero_stride_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut a_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut zero_stride_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut b_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut zero_stride_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut a_param_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut dt_bias_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut norm_w_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut out_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut out_stride_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut nk_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut dk_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut nv_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut dv_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut decay_mode_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut head_map_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut gate_mode_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut eps_f32).cast::<c_void>(),
                core::ptr::from_mut(&mut k_cols_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut snap_col_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut snap_state_ptr).cast::<c_void>(),
            ];
            // SAFETY: `rec_params` matches `fwe_gdn_recurrent_tile`; `dv_u32` validated in `32..=256`;
            // `shared_bytes_u32` holds one head's state (`dk * dv * 4 <= MAX_TILE_STATE_BYTES`).
            unsafe {
                module.launch_2d_shared(
                    kernels.gdn_recurrent_tile,
                    nv_u32,
                    dv_u32,
                    1,
                    shared_bytes_u32,
                    stream,
                    &mut rec_params,
                )?;
            }

            let out_bytes = pinned_out.as_mut_bytes(val_dim)?;
            // SAFETY: `pinned_out` stays alive and unread until `stream.synchronize()` below.
            unsafe {
                dev_out.copy_to_host_async(out_bytes, stream)?;
            }
            Ok(())
        })();
        let sync_res = stream.synchronize();
        run_res?;
        sync_res?;

        let host_out = &pinned_out.as_slice()[..val_dim];
        if !host_out.iter().all(|x| x.is_finite()) {
            return Err(BackendError::InvalidCapability(
                "CUDA GDN kernel produced non-finite output",
            ));
        }
        out.copy_from_slice(host_out);
        Ok(())
    }

    /// Validates a GDN layer for fused K-column device-resident execution and returns the
    /// `(conv_dim, val_dim, nv, dev_qkv, dev_z, dev_a, dev_b, dev_gdn_out)` device pointers
    /// inside `self.staging` partitioned for `columns`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn prepare_fused_gdn_ptrs(
        &self,
        idx: usize,
        columns: ColumnBatch,
        decay_convention: GdnDecayConvention,
        rms_norm_eps: f32,
        snap_col: Option<usize>,
    ) -> Result<
        (
            usize,
            usize,
            usize,
            CuDevicePtr,
            CuDevicePtr,
            CuDevicePtr,
            CuDevicePtr,
            CuDevicePtr,
        ),
        BackendError,
    > {
        let layer = self
            .gdn_layers
            .get(idx)
            .ok_or(BackendError::InvalidCapability(
                "invalid CudaGdnLayerHandle",
            ))?;
        let k = columns.get();
        if k > MAX_DECODE_COLUMNS {
            return Err(BackendError::InvalidCapability(
                "fused GDN tile column count exceeds MAX_DECODE_COLUMNS",
            ));
        }
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
            return Err(BackendError::InvalidCapability(
                "rms_norm_eps must be finite and positive",
            ));
        }
        if matches!(decay_convention, GdnDecayConvention::NegExpA)
            && !layer.a_param_all_non_positive
        {
            return Err(BackendError::InvalidCapability(
                "NegExpA convention requires all GDN a_param entries <= 0.0",
            ));
        }
        if let Some(sc) = snap_col {
            if sc >= k {
                return Err(BackendError::InvalidCapability(
                    "GDN snapshot column exceeds batch size",
                ));
            }
            if layer.snap_conv.is_none() || layer.snap_recurrent.is_none() {
                return Err(BackendError::InvalidCapability(
                    "GDN layer was allocated without GPU snapshot buffers",
                ));
            }
        }
        let nv = layer.spec.num_value_heads();
        let dv = layer.spec.value_head_dim();
        let val_dim = nv
            .checked_mul(dv)
            .ok_or(BackendError::InvalidCapability("GDN val_dim overflow"))?;
        let conv_dim = layer.conv_dim;
        let dev_in = self
            .staging
            .dev_in
            .as_ref()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state dev_in missing",
            ))?;
        let dev_conv_out =
            self.staging
                .dev_conv_out
                .as_ref()
                .ok_or(BackendError::HardwareUnavailable(
                    "CUDA state dev_conv_out missing",
                ))?;
        let dev_out = self
            .staging
            .dev_out
            .as_ref()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state dev_out missing",
            ))?;
        let conv_col_bytes = conv_dim
            .checked_mul(4)
            .ok_or(BackendError::InvalidCapability("GDN conv_bytes overflow"))?;
        let qkv_bytes = k
            .checked_mul(conv_col_bytes)
            .ok_or(BackendError::InvalidCapability("GDN qkv_bytes overflow"))?;
        let z_bytes = k
            .checked_mul(val_dim)
            .and_then(|v| v.checked_mul(4))
            .ok_or(BackendError::InvalidCapability("GDN z_bytes overflow"))?;
        let a_bytes = k
            .checked_mul(nv)
            .and_then(|v| v.checked_mul(4))
            .ok_or(BackendError::InvalidCapability("GDN a_bytes overflow"))?;
        let total_in_bytes = qkv_bytes
            .checked_add(z_bytes)
            .and_then(|v| v.checked_add(a_bytes))
            .and_then(|v| v.checked_add(a_bytes))
            .ok_or(BackendError::InvalidCapability(
                "GDN total_in_bytes overflow",
            ))?;
        let conv_tile_bytes = conv_col_bytes
            .checked_mul(k)
            .ok_or(BackendError::InvalidCapability("GDN conv_bytes overflow"))?;
        if dev_in.byte_len() < total_in_bytes
            || dev_conv_out.byte_len() < conv_tile_bytes
            || dev_out.byte_len() < z_bytes
        {
            return Err(BackendError::HardwareUnavailable(
                "CUDA state staging under-allocated for fused K-column GDN",
            ));
        }
        let qkv_ptr = dev_in.device_ptr();
        let z_ptr = qkv_ptr
            .checked_add(qkv_bytes as u64)
            .ok_or(BackendError::InvalidCapability("GDN z_ptr overflow"))?;
        let a_ptr = z_ptr
            .checked_add(z_bytes as u64)
            .ok_or(BackendError::InvalidCapability("GDN a_ptr overflow"))?;
        let b_ptr = a_ptr
            .checked_add(a_bytes as u64)
            .ok_or(BackendError::InvalidCapability("GDN b_ptr overflow"))?;
        let out_ptr = dev_out.device_ptr();
        Ok((conv_dim, val_dim, nv, qkv_ptr, z_ptr, a_ptr, b_ptr, out_ptr))
    }

    /// Invalidates the snapshot flag for GDN layer `idx` before enqueuing a new snapshot capture.
    pub(crate) fn gdn_clear_snapshot_valid(&mut self, idx: usize) {
        if let Some(layer) = self.gdn_layers.get_mut(idx) {
            layer.snap_valid = false;
        }
    }

    /// Marks the snapshot flag valid after the stream containing the D2D capture has synchronized.
    pub(crate) fn gdn_mark_snapshot_valid(&mut self, idx: usize) {
        if let Some(layer) = self.gdn_layers.get_mut(idx) {
            layer.snap_valid = true;
        }
    }

    /// Enqueues `columns` sequential Conv1d+SiLU + GDN recurrent steps (and optional D2D snapshot
    /// at `snap_col`) on `stream` reading/writing directly from device pointers with zero syncs.
    ///
    /// # Safety
    /// - `qkv_base`, `z_base`, `a_base`, `b_base`, and `out_base` must be valid, 4-byte-aligned
    ///   device pointers in the active CUDA context.
    /// - For every column `c in 0..k`, the per-column spans `[qkv_base + c * qkv_col_stride * 4 ..
    ///   + conv_dim * 4]`, `[z_base + c * z_col_stride * 4 .. + val_dim * 4]`,
    ///   `[a_base + c * a_col_stride * 4 .. + nv * 4]`, `[b_base + c * b_col_stride * 4 .. + nv * 4]`,
    ///   and `[out_base + c * val_dim * 4 .. + val_dim * 4]` must lie within allocated device memory
    ///   (contiguous or interleaved inside merged projection outputs, as returned by
    ///   `prepare_fused_gdn_ptrs`), and the `out_base` output span must not overlap any input span,
    ///   `self.staging.dev_conv_out`, or the layer's persistent state buffers.
    /// - `self.staging.dev_conv_out` must hold at least `conv_dim * 4` bytes.
    /// - Caller must synchronize `stream` before dropping or reusing any staging or layer buffers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn gdn_enqueue_k_columns(
        &mut self,
        stream: &CudaStream,
        idx: usize,
        columns: ColumnBatch,
        qkv_base: CuDevicePtr,
        qkv_col_stride: usize,
        z_base: CuDevicePtr,
        z_col_stride: usize,
        a_base: CuDevicePtr,
        a_col_stride: usize,
        b_base: CuDevicePtr,
        b_col_stride: usize,
        out_base: CuDevicePtr,
        decay_convention: GdnDecayConvention,
        head_mapping: GdnHeadMapping,
        gate_act: GdnOutputGateAct,
        rms_norm_eps: f32,
        snap_col: Option<usize>,
    ) -> Result<(), BackendError> {
        let k = columns.get();
        if k > MAX_DECODE_COLUMNS {
            return Err(BackendError::InvalidCapability(
                "fused GDN tile column count exceeds MAX_DECODE_COLUMNS",
            ));
        }
        let layer = self
            .gdn_layers
            .get_mut(idx)
            .ok_or(BackendError::InvalidCapability(
                "invalid CudaGdnLayerHandle",
            ))?;
        let module = self
            .module
            .as_ref()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state module not loaded",
            ))?;
        let kernels = self
            .kernels
            .as_ref()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state kernels not loaded",
            ))?;
        let dev_conv_out =
            self.staging
                .dev_conv_out
                .as_ref()
                .ok_or(BackendError::HardwareUnavailable(
                    "CUDA state dev_conv_out missing",
                ))?;

        let nk = layer.spec.num_key_heads();
        let dk = layer.spec.key_head_dim();
        let nv = layer.spec.num_value_heads();
        let dv = layer.spec.value_head_dim();
        let conv_k = layer.spec.conv_kernel_dim();
        let conv_dim = layer.conv_dim;
        let val_dim = nv * dv;

        let mut conv_win_ptr = layer.conv_window.device_ptr();
        let mut conv_w_ptr = layer.conv_weight.device_ptr();
        let mut mixed_conv_ptr = dev_conv_out.device_ptr();
        let mut state_ptr = layer.recurrent_state.device_ptr();
        let mut a_param_ptr = layer.a_param.device_ptr();
        let mut dt_bias_ptr = layer.dt_bias.device_ptr();
        let mut norm_w_ptr = layer.norm_weight.device_ptr();

        let mut conv_dim_u32 = conv_dim as u32;
        let mut conv_k_u32 = conv_k as u32;
        let mut nk_u32 = nk as u32;
        let mut dk_u32 = dk as u32;
        let mut nv_u32 = nv as u32;
        let mut dv_u32 = dv as u32;
        let mut decay_mode_u32: u32 = match decay_convention {
            GdnDecayConvention::LogA => 0,
            GdnDecayConvention::NegExpA => 1,
        };
        let mut head_map_u32: u32 = match head_mapping {
            GdnHeadMapping::Grouped => 0,
            GdnHeadMapping::Cyclic => 1,
        };
        let mut gate_mode_u32: u32 = match gate_act {
            GdnOutputGateAct::Silu => 0,
            GdnOutputGateAct::Sigmoid => 1,
        };
        let mut eps_f32 = rms_norm_eps;
        let conv_threads = 256u32;
        let conv_grid = conv_dim_u32.div_ceil(conv_threads);

        // One conv per column: the causal window advances once per column, so the window
        // snapshot as of column `snap_col` is taken immediately after that column's conv.
        for c in 0..k {
            let mut mixed_in_ptr = qkv_base + ((c * qkv_col_stride) as u64) * 4;
            let mut mixed_conv_col_ptr = mixed_conv_ptr + ((c * conv_dim) as u64) * 4;
            let mut conv_params: [*mut c_void; 6] = [
                core::ptr::from_mut(&mut conv_win_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut conv_w_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut mixed_in_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut mixed_conv_col_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut conv_dim_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut conv_k_u32).cast::<c_void>(),
            ];
            // SAFETY: `conv_params` matches `fwe_gdn_conv1d_silu` signature and stays alive through launch.
            unsafe {
                module.launch_2d(
                    kernels.gdn_conv1d_silu,
                    conv_grid,
                    conv_threads,
                    1,
                    stream,
                    &mut conv_params,
                )?;
            }

            if snap_col == Some(c) {
                let Some(snap_conv) = layer.snap_conv.as_mut() else {
                    return Err(BackendError::InvalidCapability(
                        "GDN layer was allocated without GPU snapshot buffers",
                    ));
                };
                // SAFETY: Caller synchronizes `stream` before dropping or accessing snapshot buffers.
                unsafe {
                    snap_conv.copy_from_device_async(&layer.conv_window, stream)?;
                }
            }
        }

        // One recurrent launch for the whole tile: each block holds its head's state in shared
        // memory and runs the columns in order, so the per-column math matches the sequential
        // per-column kernel bit for bit while the state crosses global memory once per tile.
        let state_bytes = dk.checked_mul(dv).and_then(|v| v.checked_mul(4)).ok_or(
            BackendError::InvalidCapability("GDN tile state byte overflow"),
        )?;
        if state_bytes > MAX_TILE_STATE_BYTES {
            return Err(BackendError::InvalidCapability(
                "GDN tile state exceeds fused shared-memory capacity",
            ));
        }
        let mut k_u32 = k as u32;
        let mut snap_col_u32 = snap_col.unwrap_or(k) as u32;
        let mut conv_stride_u32 = conv_dim as u32;
        let mut z_stride_u32 = z_col_stride as u32;
        let mut a_stride_u32 = a_col_stride as u32;
        let mut b_stride_u32 = b_col_stride as u32;
        let mut out_base = out_base;
        let mut out_stride_u32 = val_dim as u32;
        let mut z_base_ptr = z_base;
        let mut a_base_ptr = a_base;
        let mut b_base_ptr = b_base;
        let mut snap_state_ptr: CuDevicePtr = layer
            .snap_recurrent
            .as_ref()
            .map(CudaBuffer::device_ptr)
            .unwrap_or(0);
        let shared_bytes_u32 = state_bytes as u32;
        let mut rec_params: [*mut c_void; 25] = [
            core::ptr::from_mut(&mut state_ptr).cast::<c_void>(),
            core::ptr::from_mut(&mut mixed_conv_ptr).cast::<c_void>(),
            core::ptr::from_mut(&mut conv_stride_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut z_base_ptr).cast::<c_void>(),
            core::ptr::from_mut(&mut z_stride_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut a_base_ptr).cast::<c_void>(),
            core::ptr::from_mut(&mut a_stride_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut b_base_ptr).cast::<c_void>(),
            core::ptr::from_mut(&mut b_stride_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut a_param_ptr).cast::<c_void>(),
            core::ptr::from_mut(&mut dt_bias_ptr).cast::<c_void>(),
            core::ptr::from_mut(&mut norm_w_ptr).cast::<c_void>(),
            core::ptr::from_mut(&mut out_base).cast::<c_void>(),
            core::ptr::from_mut(&mut out_stride_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut nk_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut dk_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut nv_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut dv_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut decay_mode_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut head_map_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut gate_mode_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut eps_f32).cast::<c_void>(),
            core::ptr::from_mut(&mut k_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut snap_col_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut snap_state_ptr).cast::<c_void>(),
        ];
        // SAFETY: `rec_params` matches `fwe_gdn_recurrent_tile`; `dv_u32` validated in `32..=256`;
        // `shared_bytes_u32` holds one head's state (`dk * dv * 4 <= MAX_TILE_STATE_BYTES`).
        unsafe {
            module.launch_2d_shared(
                kernels.gdn_recurrent_tile,
                nv_u32,
                dv_u32,
                1,
                shared_bytes_u32,
                stream,
                &mut rec_params,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn alloc_qsa_indexer_layer(
        &mut self,
        ctx: &Arc<CudaContext>,
        vram_budget: u64,
        vram_allocated: &mut u64,
        max_blocks: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<usize, BackendError> {
        if max_blocks == 0
            || n_heads == 0
            || head_dim == 0
            || u32::try_from(max_blocks).is_err()
            || u32::try_from(n_heads).is_err()
            || u32::try_from(head_dim).is_err()
        {
            return Err(BackendError::InvalidCapability(
                "QSA indexer geometry must be positive and fit in u32",
            ));
        }
        let q_elems = n_heads
            .checked_mul(head_dim)
            .ok_or(BackendError::InvalidCapability(
                "QSA indexer q_idx overflow",
            ))?;
        let pooled_elems =
            max_blocks
                .checked_mul(head_dim)
                .ok_or(BackendError::InvalidCapability(
                    "QSA indexer pooled_k overflow",
                ))?;
        let pooled_bytes = pooled_elems
            .checked_mul(4)
            .ok_or(BackendError::InvalidCapability(
                "QSA indexer VRAM byte overflow",
            ))?;
        let extra_vram = pooled_bytes as u64;
        // One step scores up to `MAX_BATCH_COLUMNS` indexer queries against every pooled block.
        let need_in_f32 =
            q_elems
                .checked_mul(MAX_BATCH_COLUMNS)
                .ok_or(BackendError::InvalidCapability(
                    "QSA indexer staging overflow",
                ))?;
        let need_out_f32 =
            max_blocks
                .checked_mul(MAX_BATCH_COLUMNS)
                .ok_or(BackendError::InvalidCapability(
                    "QSA indexer staging overflow",
                ))?;
        let bytes = Self::check_staging_and_layer_budget(
            &self.staging,
            vram_budget,
            *vram_allocated,
            StagingNeed {
                in_f32: need_in_f32,
                conv_f32: 0,
                out_f32: need_out_f32,
                attn_f32: 0,
            },
            extra_vram,
        )?;
        self.ensure_module(ctx)?;
        Self::grow_staging_f32(
            ctx,
            vram_allocated,
            &mut self.staging,
            need_in_f32,
            need_out_f32,
            bytes,
        )?;
        let pooled_k = CudaBuffer::alloc(Arc::clone(ctx), pooled_bytes)?;
        *vram_allocated = vram_allocated.saturating_add(extra_vram);
        let idx = self.qsa_indexer_layers.len();
        self.qsa_indexer_layers.push(CudaQsaIndexerLayer {
            max_blocks,
            n_heads,
            head_dim,
            gpu_synced_blocks: 0,
            pooled_k,
        });
        Ok(idx)
    }

    pub(crate) fn qsa_indexer_truncate(
        &mut self,
        idx: usize,
        new_pooled_blocks: usize,
    ) -> Result<(), BackendError> {
        let layer = self
            .qsa_indexer_layers
            .get_mut(idx)
            .ok_or(BackendError::InvalidCapability(
                "invalid CudaQsaIndexerHandle",
            ))?;
        if new_pooled_blocks > layer.max_blocks {
            return Err(BackendError::InvalidCapability(
                "QSA indexer truncate exceeds max_blocks",
            ));
        }
        layer.gpu_synced_blocks = layer.gpu_synced_blocks.min(new_pooled_blocks);
        Ok(())
    }

    pub(crate) fn qsa_indexer_reset(&mut self, idx: usize) -> Result<(), BackendError> {
        let layer = self
            .qsa_indexer_layers
            .get_mut(idx)
            .ok_or(BackendError::InvalidCapability(
                "invalid CudaQsaIndexerHandle",
            ))?;
        layer.gpu_synced_blocks = 0;
        Ok(())
    }

    /// Lazily uploads any unsynced `pooled_k` blocks `[gpu_synced_blocks..g_vis]` and computes
    /// all `g_vis` QSA indexer block scores on GPU into `scores_out[..g_vis]`.
    #[allow(clippy::too_many_arguments)]
    /// Uploads the pooled keys the device has not seen yet, then scores every pooled block
    /// `0..g_vis` against each of the `n_cols` indexer queries in `q_idx` (`[n_cols][n_heads *
    /// head_dim]`) into `scores_out` (`[n_cols][g_vis]`) with one launch and one synchronization.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_indexer_score_columns(
        &mut self,
        stream: &CudaStream,
        idx: usize,
        pooled_k_all: &[f32],
        g_vis: usize,
        n_cols: usize,
        q_idx: &[f32],
        scores_out: &mut [f32],
    ) -> Result<(), BackendError> {
        let layer = self
            .qsa_indexer_layers
            .get_mut(idx)
            .ok_or(BackendError::InvalidCapability(
                "invalid CudaQsaIndexerHandle",
            ))?;
        if g_vis == 0 || g_vis > layer.max_blocks {
            return Err(BackendError::InvalidCapability(
                "QSA indexer g_vis out of range",
            ));
        }
        if n_cols == 0 || n_cols > MAX_BATCH_COLUMNS {
            return Err(BackendError::InvalidCapability(
                "QSA indexer needs 1..=MAX_BATCH_COLUMNS columns",
            ));
        }
        let q_elems = layer.n_heads * layer.head_dim;
        if q_idx.len() != n_cols * q_elems {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: n_cols * q_elems,
                actual: q_idx.len(),
            });
        }
        let need_pooled =
            g_vis
                .checked_mul(layer.head_dim)
                .ok_or(BackendError::InvalidCapability(
                    "QSA pooled_k length overflow",
                ))?;
        if pooled_k_all.len() < need_pooled {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: need_pooled,
                actual: pooled_k_all.len(),
            });
        }
        let n_scores = n_cols * g_vis;
        if scores_out.len() < n_scores {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: n_scores,
                actual: scores_out.len(),
            });
        }
        if !q_idx.iter().all(|v| v.is_finite()) {
            return Err(BackendError::InvalidCapability(
                "non-finite q_idx passed to CUDA QSA indexer",
            ));
        }

        let module = self
            .module
            .as_ref()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state module not loaded",
            ))?;
        let kernels = self
            .kernels
            .as_ref()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state kernels not loaded",
            ))?;
        let pinned_in =
            self.staging
                .pinned_in
                .as_mut()
                .ok_or(BackendError::HardwareUnavailable(
                    "CUDA state pinned_in missing",
                ))?;
        let pinned_out =
            self.staging
                .pinned_out
                .as_mut()
                .ok_or(BackendError::HardwareUnavailable(
                    "CUDA state pinned_out missing",
                ))?;
        let dev_in = self
            .staging
            .dev_in
            .as_mut()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state dev_in missing",
            ))?;
        let dev_out = self
            .staging
            .dev_out
            .as_mut()
            .ok_or(BackendError::HardwareUnavailable(
                "CUDA state dev_out missing",
            ))?;
        if pinned_in.as_slice().len() < q_idx.len()
            || dev_in.byte_len() < q_idx.len() * 4
            || pinned_out.as_slice().len() < n_scores
            || dev_out.byte_len() < n_scores * 4
        {
            return Err(BackendError::HardwareUnavailable(
                "CUDA state staging under-allocated for QSA indexer",
            ));
        }

        // If `g_vis < gpu_synced_blocks` (caller truncated without notifying), clamp conservatively.
        if g_vis < layer.gpu_synced_blocks {
            layer.gpu_synced_blocks = 0;
        }
        let upload_start_block = layer.gpu_synced_blocks;
        let upload_slice =
            &pooled_k_all[upload_start_block * layer.head_dim..g_vis * layer.head_dim];
        if !upload_slice.iter().all(|v| v.is_finite()) {
            return Err(BackendError::InvalidCapability(
                "non-finite pooled_k passed to CUDA QSA indexer",
            ));
        }

        pinned_in.as_mut_slice()[..q_idx.len()].copy_from_slice(q_idx);
        let q_bytes = pinned_in.as_bytes(q_idx.len())?;

        let mut q_ptr = dev_in.device_ptr();
        let mut pooled_ptr = layer.pooled_k.device_ptr();
        let mut scores_ptr = dev_out.device_ptr();
        let mut g_vis_u32 = g_vis as u32;
        let mut n_heads_u32 = layer.n_heads as u32;
        let mut head_dim_u32 = layer.head_dim as u32;
        let mut n_cols_u32 = n_cols as u32;

        let run_res = (|| -> Result<(), BackendError> {
            // SAFETY: `q_bytes` and `upload_slice` remain alive and unmodified until `stream.synchronize()`.
            unsafe {
                dev_in.copy_from_host_async(q_bytes, stream)?;
                if !upload_slice.is_empty() {
                    let dst_byte_off = upload_start_block * layer.head_dim * 4;
                    let src_bytes = core::slice::from_raw_parts(
                        upload_slice.as_ptr().cast::<u8>(),
                        upload_slice.len() * 4,
                    );
                    layer.pooled_k.copy_from_host_at_offset_async(
                        dst_byte_off,
                        src_bytes,
                        stream,
                    )?;
                }
            }
            let mut params = param_ptrs!(
                q_ptr,
                pooled_ptr,
                scores_ptr,
                g_vis_u32,
                n_heads_u32,
                head_dim_u32,
                n_cols_u32
            );
            let grid_x = n_scores
                .div_ceil(8)
                .try_into()
                .ok()
                .filter(|&g: &u32| g <= i32::MAX as u32)
                .ok_or(BackendError::InvalidCapability(
                    "CUDA QSA indexer score grid exceeds 1D launch bounds",
                ))?;
            // SAFETY: `params` matches `fwe_qsa_indexer_score` signature (8 warps per 256-thread block).
            unsafe {
                module.launch_2d(
                    kernels.qsa_indexer_score,
                    grid_x,
                    256,
                    1,
                    stream,
                    &mut params,
                )?;
            }
            let out_bytes = pinned_out.as_mut_bytes(n_scores)?;
            // SAFETY: `pinned_out` stays alive and unread until `stream.synchronize()` below.
            unsafe {
                dev_out.copy_to_host_async(out_bytes, stream)?;
            }
            Ok(())
        })();
        let sync_res = stream.synchronize();
        run_res?;
        sync_res?;

        layer.gpu_synced_blocks = g_vis;
        let host_scores = &pinned_out.as_slice()[..n_scores];
        if !host_scores.iter().all(|v| v.is_finite()) {
            return Err(BackendError::InvalidCapability(
                "CUDA QSA indexer produced non-finite score",
            ));
        }
        scores_out[..n_scores].copy_from_slice(host_scores);
        Ok(())
    }
}
