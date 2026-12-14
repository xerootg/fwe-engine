//! Rust-first CUDA driver facade, RAII VRAM arenas, and warp-parallel K-column kernels.
//!
//! All device initialization, RAII memory arenas, page-locked PCIe staging buffers, streams,
//! and NVRTC PTX module loading live in safe Rust. Device-side CUDA C under `kernels/`
//! contains strictly minimal `extern "C" __global__` compute loops with zero C++ host glue.

#[cfg(all(feature = "cuda", target_os = "linux"))]
mod raii;
#[cfg(all(feature = "cuda", target_os = "linux"))]
mod state;
#[cfg(all(feature = "cuda", target_os = "linux"))]
mod sys;

use fwe_core::attention::KvPrecision;
use fwe_core::backend::{BackendError, DeviceCapabilities};
use fwe_core::config::{AttentionSpec, LinearAttentionSpec};
use fwe_core::gdn::{GdnDecayConvention, GdnHeadMapping};
use fwe_core::ggml_quant::QuantType;
#[cfg(all(feature = "cuda", target_os = "linux"))]
use fwe_core::ggml_quant::{IQ3S_GRID, IQ3XXS_GRID};
use fwe_core::ops::GdnOutputGateAct;
use fwe_core::tensor::{ColumnBatch, DeviceKind, WeightFormat};

#[cfg(all(feature = "cuda", target_os = "linux"))]
use core::ffi::c_void;
#[cfg(all(feature = "cuda", target_os = "linux"))]
use fwe_core::tensor::MAX_DECODE_COLUMNS;
#[cfg(all(feature = "cuda", target_os = "linux"))]
use std::sync::Arc;

#[cfg(all(feature = "cuda", target_os = "linux"))]
use crate::raii::{CudaBuffer, CudaContext, CudaModule, CudaPinnedBuffer, CudaStream};
#[cfg(all(feature = "cuda", target_os = "linux"))]
use crate::state::CudaStateArena;
#[cfg(all(feature = "cuda", target_os = "linux"))]
use crate::sys::{CuDevicePtr, CuFunction};

/// Embedded minimal `.cu` compute loops compiled at runtime via NVRTC for the host GPU arch.
#[cfg(all(feature = "cuda", target_os = "linux"))]
const GEMV_KERNEL_SOURCE: &str = include_str!("../kernels/qwen35_gemv.cu");

/// Compile-time guards coupling `fwe_core::tensor::MAX_DECODE_COLUMNS` to `DISPATCH_K_COL` (`1..=8`)
/// in `.cu` and asserting little-endian host layout for raw `u32`/`f32` DMA byte views.
#[cfg(all(feature = "cuda", target_os = "linux"))]
const _: () = {
    assert!(MAX_DECODE_COLUMNS == 8);
    assert!(cfg!(target_endian = "little"));
};

/// Canonical Qwen3.8-27B staging dimensions used by `CudaBackend::initialize`.
const DEFAULT_MAX_IN_DIM: usize = 17_408;
const DEFAULT_MAX_OUT_DIM: usize = 248_320;
/// Nominal GDDR6 bandwidth and L2 cache defaults when querying a live device without NVML.
#[cfg(all(feature = "cuda", target_os = "linux"))]
const DEFAULT_DEVICE_BANDWIDTH_GBPS: f64 = 168.0;
#[cfg(all(feature = "cuda", target_os = "linux"))]
const DEFAULT_DEVICE_L2_BYTES: usize = 2 * 1024 * 1024;

/// Opaque handle to a quantized weight matrix resident in CUDA device VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CudaMatrixHandle(usize);

impl CudaMatrixHandle {
    #[must_use]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// Opaque handle to a GPU-resident full-attention KV cache layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CudaKvLayerHandle(usize);

impl CudaKvLayerHandle {
    #[must_use]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// Opaque handle to a GPU-resident Gated DeltaNet recurrent + Conv1d state layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CudaGdnLayerHandle(usize);

/// QKV + output-gate projection handles for fused GPU GDN mixer execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaGdnQkvHandles {
    /// Merged `[qkv(conv_dim) | z(val_dim)]` matrix (Qwen4 GGUF layout).
    Merged(CudaMatrixHandle),
    /// Separate `qkv` (`conv_dim`) and `z` (`val_dim`) matrices (Qwen3.8 / unmerged Qwen4).
    Separate {
        qkv: CudaMatrixHandle,
        z: CudaMatrixHandle,
    },
}

/// Beta + alpha projection handles for fused GPU GDN mixer execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaGdnBetaAlphaHandles {
    /// Merged `[beta(nv) | alpha(nv)]` matrix (Qwen4 GGUF layout).
    MergedBetaFirst(CudaMatrixHandle),
    /// Separate `alpha` (`nv`) and `beta` (`nv`) matrices (Qwen3.8 / unmerged Qwen4).
    Separate {
        alpha: CudaMatrixHandle,
        beta: CudaMatrixHandle,
    },
}

/// Generalized device handle bundle supporting both merged and separate GDN projection layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaGeneralLinearMixerHandles {
    pub qkv_z: CudaGdnQkvHandles,
    pub beta_alpha: CudaGdnBetaAlphaHandles,
    pub out: CudaMatrixHandle,
    pub gdn: CudaGdnLayerHandle,
}

/// Bundle of device handles required to execute an entire linear-attention (GDN) mixer layer
/// back-to-back on the GPU with a single H2D/D2H pair and one stream synchronization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaLinearMixerHandles {
    pub qkv: CudaMatrixHandle,
    pub z: CudaMatrixHandle,
    pub alpha: CudaMatrixHandle,
    pub beta: CudaMatrixHandle,
    pub out: CudaMatrixHandle,
    pub gdn: CudaGdnLayerHandle,
}

/// Bundle of device handles required to execute full-attention `q`, `k`, and `v` projections
/// back-to-back on the GPU with a single H2D/D2H pair and one stream synchronization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaFullAttnQkvHandles {
    pub q: CudaMatrixHandle,
    pub k: CudaMatrixHandle,
    pub v: CudaMatrixHandle,
}

impl CudaGdnLayerHandle {
    #[must_use]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// Hardware descriptor for a discrete CUDA device participating in role-split execution.
#[derive(Debug, Clone)]
pub struct CudaDeviceProfile {
    capabilities: DeviceCapabilities,
    compute_capability: (u32, u32),
    pinned_staging_bytes: usize,
}

impl CudaDeviceProfile {
    /// Profile for a 6 GB Ampere (`sm_86`, ~168 GB/s GDDR6) discrete GPU.
    pub fn discrete_ampere_6gb() -> Result<Self, BackendError> {
        let capabilities = DeviceCapabilities::new(
            DeviceKind::Cuda,
            "Discrete Ampere 6 GB GPU (sm_86)",
            6 * 1024 * 1024 * 1024,
            168.0,
            2 * 1024 * 1024,
            vec![WeightFormat::GpuWarpIq4Xs],
        )?;
        Ok(Self {
            capabilities,
            compute_capability: (8, 6),
            pinned_staging_bytes: 64 * 1024 * 1024,
        })
    }

    #[must_use]
    pub const fn capabilities(&self) -> &DeviceCapabilities {
        &self.capabilities
    }

    #[must_use]
    pub const fn compute_capability(&self) -> (u32, u32) {
        self.compute_capability
    }

    #[must_use]
    pub const fn pinned_staging_bytes(&self) -> usize {
        self.pinned_staging_bytes
    }
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[derive(Debug)]
struct UploadedMatrix {
    qtype: QuantType,
    in_dim: usize,
    out_dim: usize,
    buffer: CudaBuffer,
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
struct GemvKernels {
    f32_fn: CuFunction,
    q8_0_fn: CuFunction,
    iq4_nl_fn: CuFunction,
    iq4_xs_fn: CuFunction,
    q2_k_fn: CuFunction,
    q4_k_fn: CuFunction,
    q5_k_fn: CuFunction,
    q6_k_fn: CuFunction,
    iq3_xxs_fn: CuFunction,
    iq3_s_fn: CuFunction,
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
impl std::fmt::Debug for GemvKernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GemvKernels").finish_non_exhaustive()
    }
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[derive(Debug)]
struct LiveCudaState {
    // Declared before buffers/modules so `CudaStream::drop` drains all in-flight DMA/kernels first.
    stream: CudaStream,
    ctx: Arc<CudaContext>,
    module: CudaModule,
    kernels: GemvKernels,
    max_in_dim: usize,
    max_out_dim: usize,
    vram_budget_bytes: u64,
    vram_allocated_bytes: u64,
    pinned_in: CudaPinnedBuffer,
    pinned_out: CudaPinnedBuffer,
    dev_in: CudaBuffer,
    dev_out: CudaBuffer,
    dev_iq3xxs_grid: CudaBuffer,
    dev_iq3s_grid: CudaBuffer,
    matrices: Vec<UploadedMatrix>,
    state: CudaStateArena,
}

/// Safe handle for an initialized CUDA device context and RAII VRAM weight arena.
///
/// Compiles cleanly without the CUDA toolkit when the `cuda` feature is disabled;
/// with `--features cuda` on Linux, dynamically loads `libcuda.so.1` and `libnvrtc.so`,
/// compiles embedded `.cu` kernels for the host GPU's compute capability, and manages
/// all VRAM and pinned staging allocations via `Drop`.
#[derive(Debug)]
pub struct CudaBackend {
    profile: CudaDeviceProfile,
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    live: LiveCudaState,
}

impl CudaBackend {
    /// Returns whether `qtype` has a compiled warp-parallel CUDA K-column kernel.
    #[must_use]
    pub const fn supports_quant(qtype: QuantType) -> bool {
        matches!(
            qtype,
            QuantType::F32
                | QuantType::Q8_0
                | QuantType::Q2K
                | QuantType::Q4K
                | QuantType::Q5K
                | QuantType::Q6K
                | QuantType::Iq3Xxs
                | QuantType::Iq3S
                | QuantType::Iq4Nl
                | QuantType::Iq4Xs
        )
    }

    /// Binds CUDA device 0 using the VRAM budget from `profile` and canonical Qwen3.8 staging dims.
    pub fn initialize(profile: CudaDeviceProfile) -> Result<Self, BackendError> {
        let budget = profile.capabilities().memory_bytes();
        Self::initialize_with_limits(0, budget, DEFAULT_MAX_IN_DIM, DEFAULT_MAX_OUT_DIM)
    }

    /// Initializes CUDA device `device_ordinal` with an explicit VRAM budget and staging limits.
    pub fn initialize_with_limits(
        device_ordinal: usize,
        vram_budget_bytes: u64,
        max_in_dim: usize,
        max_out_dim: usize,
    ) -> Result<Self, BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            if max_in_dim == 0 || max_out_dim == 0 {
                return Err(BackendError::InvalidCapability(
                    "CUDA staging dimensions must be > 0",
                ));
            }
            let ctx = CudaContext::retain(device_ordinal)?;
            let (free_bytes, total_bytes) = ctx.mem_info()?;
            if vram_budget_bytes > free_bytes {
                return Err(BackendError::HardwareUnavailable(
                    "requested CUDA VRAM budget exceeds currently free VRAM",
                ));
            }
            let cc = ctx.compute_capability();
            let stream = CudaStream::new(Arc::clone(&ctx))?;
            let module = CudaModule::compile_and_load(
                Arc::clone(&ctx),
                GEMV_KERNEL_SOURCE,
                "qwen35_gemv.cu",
            )?;
            let kernels = GemvKernels {
                f32_fn: module.get_function(c"fwe_gemv_f32_k_col")?,
                q8_0_fn: module.get_function(c"fwe_gemv_q8_0_k_col")?,
                iq4_nl_fn: module.get_function(c"fwe_gemv_iq4_nl_k_col")?,
                iq4_xs_fn: module.get_function(c"fwe_gemv_iq4_xs_k_col")?,
                q2_k_fn: module.get_function(c"fwe_gemv_q2_k_k_col")?,
                q4_k_fn: module.get_function(c"fwe_gemv_q4_k_k_col")?,
                q5_k_fn: module.get_function(c"fwe_gemv_q5_k_k_col")?,
                q6_k_fn: module.get_function(c"fwe_gemv_q6_k_k_col")?,
                iq3_xxs_fn: module.get_function(c"fwe_gemv_iq3_xxs_k_col")?,
                iq3_s_fn: module.get_function(c"fwe_gemv_iq3_s_k_col")?,
            };

            let in_elems = max_in_dim
                .checked_mul(MAX_DECODE_COLUMNS)
                .ok_or(BackendError::InvalidCapability("CUDA max_in_dim overflow"))?;
            let out_elems = max_out_dim
                .checked_mul(MAX_DECODE_COLUMNS)
                .ok_or(BackendError::InvalidCapability("CUDA max_out_dim overflow"))?;
            let in_bytes = in_elems
                .checked_mul(4)
                .ok_or(BackendError::InvalidCapability("CUDA dev_in byte overflow"))?;
            let out_bytes = out_elems
                .checked_mul(4)
                .ok_or(BackendError::InvalidCapability(
                    "CUDA dev_out byte overflow",
                ))?;
            let iq3xxs_grid_bytes = core::mem::size_of_val(&IQ3XXS_GRID);
            let iq3s_grid_bytes = core::mem::size_of_val(&IQ3S_GRID);
            let staging_vram = (in_bytes as u64)
                .checked_add(out_bytes as u64)
                .and_then(|v| v.checked_add(iq3xxs_grid_bytes as u64))
                .and_then(|v| v.checked_add(iq3s_grid_bytes as u64))
                .ok_or(BackendError::InvalidCapability(
                    "CUDA staging VRAM overflow",
                ))?;
            if staging_vram > vram_budget_bytes {
                return Err(BackendError::InvalidCapability(
                    "CUDA staging buffers exceed configured VRAM budget",
                ));
            }

            let pinned_in = CudaPinnedBuffer::alloc_f32(Arc::clone(&ctx), in_elems)?;
            let pinned_out = CudaPinnedBuffer::alloc_f32(Arc::clone(&ctx), out_elems)?;
            let dev_in = CudaBuffer::alloc(Arc::clone(&ctx), in_bytes)?;
            let dev_out = CudaBuffer::alloc(Arc::clone(&ctx), out_bytes)?;
            let mut dev_iq3xxs_grid = CudaBuffer::alloc(Arc::clone(&ctx), iq3xxs_grid_bytes)?;
            let mut dev_iq3s_grid = CudaBuffer::alloc(Arc::clone(&ctx), iq3s_grid_bytes)?;
            let grid_res = (|| -> Result<(), BackendError> {
                // SAFETY: Static `IQ3XXS_GRID` and `IQ3S_GRID` arrays live for `'static` on
                // little-endian Linux and `stream.synchronize()` completes before returning.
                unsafe {
                    dev_iq3xxs_grid.copy_from_host_async(
                        core::slice::from_raw_parts(
                            IQ3XXS_GRID.as_ptr().cast::<u8>(),
                            iq3xxs_grid_bytes,
                        ),
                        &stream,
                    )?;
                    dev_iq3s_grid.copy_from_host_async(
                        core::slice::from_raw_parts(
                            IQ3S_GRID.as_ptr().cast::<u8>(),
                            iq3s_grid_bytes,
                        ),
                        &stream,
                    )?;
                }
                Ok(())
            })();
            let grid_sync = stream.synchronize();
            grid_res?;
            grid_sync?;

            let capabilities = DeviceCapabilities::new(
                DeviceKind::Cuda,
                format!("{} (sm_{}{})", ctx.device_name(), cc.0, cc.1),
                total_bytes,
                DEFAULT_DEVICE_BANDWIDTH_GBPS,
                DEFAULT_DEVICE_L2_BYTES,
                vec![WeightFormat::GpuWarpIq4Xs],
            )?;
            let profile = CudaDeviceProfile {
                capabilities,
                compute_capability: cc,
                pinned_staging_bytes: in_bytes.saturating_add(out_bytes),
            };
            Ok(Self {
                profile,
                live: LiveCudaState {
                    stream,
                    ctx,
                    module,
                    kernels,
                    max_in_dim,
                    max_out_dim,
                    vram_budget_bytes,
                    vram_allocated_bytes: staging_vram,
                    pinned_in,
                    pinned_out,
                    dev_in,
                    dev_out,
                    dev_iq3xxs_grid,
                    dev_iq3s_grid,
                    matrices: Vec::new(),
                    state: CudaStateArena::new(),
                },
            })
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (device_ordinal, vram_budget_bytes, max_in_dim, max_out_dim);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature (or non-Linux target)",
            ))
        }
    }

    #[must_use]
    pub const fn profile(&self) -> &CudaDeviceProfile {
        &self.profile
    }

    #[must_use]
    pub const fn is_driver_ready(&self) -> bool {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            true
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            false
        }
    }

    /// Bytes currently allocated by this backend in CUDA device VRAM (staging, uploaded weights,
    /// and GPU-resident KV/GDN state arenas).
    #[must_use]
    pub const fn vram_allocated_bytes(&self) -> u64 {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live.vram_allocated_bytes
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            0
        }
    }

    /// Remaining VRAM budget available for uploading additional weight matrices.
    #[must_use]
    pub const fn vram_budget_remaining(&self) -> u64 {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live
                .vram_budget_bytes
                .saturating_sub(self.live.vram_allocated_bytes)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            0
        }
    }

    /// Queries live `(free_bytes, total_bytes)` from the CUDA driver.
    pub fn vram_mem_info(&self) -> Result<(u64, u64), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live.ctx.mem_info()
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Uploads a raw GGML-encoded matrix into VRAM under the backend's VRAM budget.
    pub fn upload_matrix(
        &mut self,
        qtype: QuantType,
        raw_bytes: &[u8],
        in_dim: usize,
        out_dim: usize,
    ) -> Result<CudaMatrixHandle, BackendError> {
        if !Self::supports_quant(qtype) {
            return Err(BackendError::InvalidCapability(
                "GGML quantization format has no CUDA kernel",
            ));
        }
        if out_dim == 0 {
            return Err(BackendError::InvalidCapability(
                "matrix out_dim must be > 0",
            ));
        }
        if u32::try_from(in_dim).is_err() || u32::try_from(out_dim).is_err() {
            return Err(BackendError::InvalidCapability(
                "matrix dimensions exceed CUDA u32 kernel limit",
            ));
        }
        let row_bytes = qtype.row_bytes(in_dim).map_err(|_| {
            BackendError::InvalidCapability("matrix in_dim not aligned to GGML quant block")
        })?;
        let expected_bytes =
            row_bytes
                .checked_mul(out_dim)
                .ok_or(BackendError::InvalidCapability(
                    "matrix byte length overflow",
                ))?;
        if raw_bytes.len() != expected_bytes {
            return Err(BackendError::WeightSliceLengthMismatch {
                expected: expected_bytes,
                actual: raw_bytes.len(),
            });
        }
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            if in_dim > self.live.max_in_dim || out_dim > self.live.max_out_dim {
                return Err(BackendError::InvalidCapability(
                    "matrix exceeds CUDA backend staging dimensions",
                ));
            }
            let bytes_u64 = raw_bytes.len() as u64;
            if bytes_u64 > self.vram_budget_remaining() {
                return Err(BackendError::HardwareUnavailable(
                    "matrix exceeds remaining CUDA VRAM budget",
                ));
            }
            let mut buffer = CudaBuffer::alloc(Arc::clone(&self.live.ctx), raw_bytes.len())?;
            // SAFETY: `raw_bytes` stays alive and unmodified until `self.live.stream.synchronize()`
            // completes immediately below before returning.
            let copy_res = unsafe { buffer.copy_from_host_async(raw_bytes, &self.live.stream) };
            let sync_res = self.live.stream.synchronize();
            copy_res?;
            sync_res?;
            let handle = CudaMatrixHandle(self.live.matrices.len());
            self.live.vram_allocated_bytes =
                self.live.vram_allocated_bytes.saturating_add(bytes_u64);
            self.live.matrices.push(UploadedMatrix {
                qtype,
                in_dim,
                out_dim,
                buffer,
            });
            Ok(handle)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (raw_bytes, in_dim, out_dim);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Enqueues a quantized K-column GEMV kernel on `self.live.stream` without synchronizing.
    ///
    /// # Safety
    /// - `in_ptr` must be a valid, 16-byte-aligned device pointer in `self.live.ctx` covering at
    ///   least `columns.get() * mat.in_dim * 4` bytes (16B alignment is required by vectorized
    ///   `float4` loads in the 256-weight super-block kernels).
    /// - `out_ptr` must be a valid, 4-byte-aligned device pointer in `self.live.ctx` covering at
    ///   least `columns.get() * mat.out_dim * 4` bytes and must not overlap `in_ptr` or the
    ///   uploaded weight buffer for `handle`.
    /// - Caller must synchronize `self.live.stream` before mutating or freeing backing buffers.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    unsafe fn enqueue_gemv_on_stream(
        &self,
        handle: CudaMatrixHandle,
        mut in_ptr: CuDevicePtr,
        mut out_ptr: CuDevicePtr,
        columns: ColumnBatch,
    ) -> Result<(), BackendError> {
        if columns.get() > MAX_DECODE_COLUMNS {
            return Err(BackendError::InvalidCapability(
                "CUDA GEMV tile columns exceed MAX_DECODE_COLUMNS",
            ));
        }
        let Some(mat) = self.live.matrices.get(handle.0) else {
            return Err(BackendError::InvalidCapability("invalid CudaMatrixHandle"));
        };
        let (func, grid_ptr_opt) = match mat.qtype {
            QuantType::F32 => (self.live.kernels.f32_fn, None),
            QuantType::Q8_0 => (self.live.kernels.q8_0_fn, None),
            QuantType::Iq4Nl => (self.live.kernels.iq4_nl_fn, None),
            QuantType::Iq4Xs => (self.live.kernels.iq4_xs_fn, None),
            QuantType::Q2K => (self.live.kernels.q2_k_fn, None),
            QuantType::Q4K => (self.live.kernels.q4_k_fn, None),
            QuantType::Q5K => (self.live.kernels.q5_k_fn, None),
            QuantType::Q6K => (self.live.kernels.q6_k_fn, None),
            QuantType::Iq3Xxs => (
                self.live.kernels.iq3_xxs_fn,
                Some(self.live.dev_iq3xxs_grid.device_ptr()),
            ),
            QuantType::Iq3S => (
                self.live.kernels.iq3_s_fn,
                Some(self.live.dev_iq3s_grid.device_ptr()),
            ),
            _ => {
                return Err(BackendError::InvalidCapability(
                    "GGML quantization format has no CUDA kernel",
                ));
            }
        };
        let mut w_ptr = mat.buffer.device_ptr();
        let mut in_dim_u32 = u32::try_from(mat.in_dim)
            .map_err(|_| BackendError::InvalidCapability("CUDA in_dim exceeds u32"))?;
        let mut out_dim_u32 = u32::try_from(mat.out_dim)
            .map_err(|_| BackendError::InvalidCapability("CUDA out_dim exceeds u32"))?;
        let mut k_u32 = u32::try_from(columns.get())
            .map_err(|_| BackendError::InvalidCapability("CUDA columns exceeds u32"))?;
        const WARPS_PER_BLOCK: u32 = 4;
        let grid_x = out_dim_u32.div_ceil(WARPS_PER_BLOCK);
        if let Some(mut grid_ptr) = grid_ptr_opt {
            let mut params: [*mut c_void; 7] = [
                core::ptr::from_mut(&mut w_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut grid_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut in_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut out_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut in_dim_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut out_dim_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut k_u32).cast::<c_void>(),
            ];
            // SAFETY: `params` matches `fwe_gemv_iq3_{xxs,s}_k_col` signature and stays alive through launch.
            unsafe {
                self.live.module.launch_2d(
                    func,
                    grid_x,
                    32,
                    WARPS_PER_BLOCK,
                    &self.live.stream,
                    &mut params,
                )
            }
        } else {
            let mut params: [*mut c_void; 6] = [
                core::ptr::from_mut(&mut w_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut in_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut out_ptr).cast::<c_void>(),
                core::ptr::from_mut(&mut in_dim_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut out_dim_u32).cast::<c_void>(),
                core::ptr::from_mut(&mut k_u32).cast::<c_void>(),
            ];
            // SAFETY: `params` matches standard `fwe_gemv_*_k_col` signature and stays alive through launch.
            unsafe {
                self.live.module.launch_2d(
                    func,
                    grid_x,
                    32,
                    WARPS_PER_BLOCK,
                    &self.live.stream,
                    &mut params,
                )
            }
        }
    }

    /// Executes a K-column (`1..=MAX_BATCH_COLUMNS`) quantized matrix-vector projection on the GPU
    /// (automatically tiled into `MAX_DECODE_COLUMNS` micro-batches with zero extra staging VRAM).
    pub fn execute_matrix_k_columns(
        &mut self,
        handle: CudaMatrixHandle,
        columns: ColumnBatch,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let Some(mat) = self.live.matrices.get(handle.0) else {
                return Err(BackendError::InvalidCapability("invalid CudaMatrixHandle"));
            };
            let in_dim = mat.in_dim;
            let out_dim = mat.out_dim;
            let k = columns.get();
            let in_elems = k
                .checked_mul(in_dim)
                .ok_or(BackendError::InvalidCapability("CUDA input size overflow"))?;
            let out_elems = k
                .checked_mul(out_dim)
                .ok_or(BackendError::InvalidCapability("CUDA output size overflow"))?;
            if input.len() != in_elems {
                return Err(BackendError::ActivationSliceLengthMismatch {
                    expected: in_elems,
                    actual: input.len(),
                });
            }
            if output.len() != out_elems {
                return Err(BackendError::OutputSliceLengthMismatch {
                    expected: out_elems,
                    actual: output.len(),
                });
            }
            if !input.iter().all(|v| v.is_finite()) {
                return Err(BackendError::InvalidCapability(
                    "non-finite activation passed to CUDA kernel",
                ));
            }

            let in_ptr = self.live.dev_in.device_ptr();
            let out_ptr = self.live.dev_out.device_ptr();
            let mut c0 = 0usize;
            while c0 < k {
                let tile_k = (k - c0).min(MAX_DECODE_COLUMNS);
                let tile_cols = ColumnBatch::new(tile_k)
                    .map_err(|_| BackendError::InvalidCapability("invalid CUDA GEMV tile width"))?;
                let tile_in_elems = tile_k * in_dim;
                let tile_out_elems = tile_k * out_dim;
                let in_slice = &input[c0 * in_dim..(c0 + tile_k) * in_dim];
                self.live.pinned_in.as_mut_slice()[..tile_in_elems].copy_from_slice(in_slice);

                // Ensure `self.live.stream` always drains before returning, even on mid-flight error,
                // so `pinned_in` and `pinned_out` are never mutated or freed while DMA is active.
                let run_result = (|| -> Result<(), BackendError> {
                    let in_bytes = self.live.pinned_in.as_bytes(tile_in_elems)?;
                    // SAFETY: `pinned_in` stays alive and unmodified until `stream.synchronize()` below.
                    unsafe {
                        self.live
                            .dev_in
                            .copy_from_host_async(in_bytes, &self.live.stream)?;
                        self.enqueue_gemv_on_stream(handle, in_ptr, out_ptr, tile_cols)?;
                    }
                    let out_bytes = self.live.pinned_out.as_mut_bytes(tile_out_elems)?;
                    // SAFETY: `pinned_out` stays alive and unread by CPU until `stream.synchronize()` below.
                    unsafe {
                        self.live
                            .dev_out
                            .copy_to_host_async(out_bytes, &self.live.stream)?;
                    }
                    Ok(())
                })();
                let sync_result = self.live.stream.synchronize();
                run_result?;
                sync_result?;

                let host_out = &self.live.pinned_out.as_slice()[..tile_out_elems];
                if !host_out.iter().all(|v| v.is_finite()) {
                    return Err(BackendError::InvalidCapability(
                        "CUDA kernel produced non-finite output",
                    ));
                }
                output[c0 * out_dim..(c0 + tile_k) * out_dim].copy_from_slice(host_out);
                c0 += tile_k;
            }
            Ok(())
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (handle, columns, input, output);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Executes full-attention `q`, `k`, and `v` projections back-to-back on the GPU with one H2D,
    /// one D2H, and one stream sync per `MAX_DECODE_COLUMNS` tile (zero extra VRAM).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_full_attn_qkv_fused(
        &mut self,
        handles: CudaFullAttnQkvHandles,
        columns: ColumnBatch,
        normed_in: &[f32],
        q_out: &mut [f32],
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let get_mat = |h: CudaMatrixHandle| -> Result<&UploadedMatrix, BackendError> {
                self.live
                    .matrices
                    .get(h.0)
                    .ok_or(BackendError::InvalidCapability("invalid CudaMatrixHandle"))
            };
            let m_q = get_mat(handles.q)?;
            let m_k = get_mat(handles.k)?;
            let m_v = get_mat(handles.v)?;
            let hidden = m_q.in_dim;
            let q_dim = m_q.out_dim;
            let k_dim = m_k.out_dim;
            let v_dim = m_v.out_dim;
            if m_k.in_dim != hidden || m_v.in_dim != hidden {
                return Err(BackendError::InvalidCapability(
                    "fused QKV input dimensions do not match",
                ));
            }
            let k = columns.get();
            let in_elems = k
                .checked_mul(hidden)
                .ok_or(BackendError::InvalidCapability("fused QKV input overflow"))?;
            let q_total = k
                .checked_mul(q_dim)
                .ok_or(BackendError::InvalidCapability("fused QKV q overflow"))?;
            let k_total = k
                .checked_mul(k_dim)
                .ok_or(BackendError::InvalidCapability("fused QKV k overflow"))?;
            let v_total = k
                .checked_mul(v_dim)
                .ok_or(BackendError::InvalidCapability("fused QKV v overflow"))?;
            if normed_in.len() != in_elems {
                return Err(BackendError::ActivationSliceLengthMismatch {
                    expected: in_elems,
                    actual: normed_in.len(),
                });
            }
            if q_out.len() != q_total {
                return Err(BackendError::OutputSliceLengthMismatch {
                    expected: q_total,
                    actual: q_out.len(),
                });
            }
            if k_out.len() != k_total {
                return Err(BackendError::OutputSliceLengthMismatch {
                    expected: k_total,
                    actual: k_out.len(),
                });
            }
            if v_out.len() != v_total {
                return Err(BackendError::OutputSliceLengthMismatch {
                    expected: v_total,
                    actual: v_out.len(),
                });
            }
            if !normed_in.iter().all(|v| v.is_finite()) {
                return Err(BackendError::InvalidCapability(
                    "non-finite activation passed to fused CUDA QKV",
                ));
            }

            let per_col_out = q_dim
                .checked_add(k_dim)
                .and_then(|s| s.checked_add(v_dim))
                .ok_or(BackendError::InvalidCapability("fused QKV output overflow"))?;
            let max_tile_k = k.min(MAX_DECODE_COLUMNS);
            let max_tile_in = max_tile_k
                .checked_mul(hidden)
                .ok_or(BackendError::InvalidCapability("fused QKV tile overflow"))?;
            let max_tile_out = max_tile_k
                .checked_mul(per_col_out)
                .ok_or(BackendError::InvalidCapability("fused QKV tile overflow"))?;
            let max_tile_out_bytes = max_tile_out
                .checked_mul(4)
                .ok_or(BackendError::InvalidCapability("fused QKV byte overflow"))?;
            if max_tile_in > self.live.pinned_in.as_slice().len()
                || max_tile_out > self.live.pinned_out.as_slice().len()
                || max_tile_out_bytes > self.live.dev_out.byte_len()
            {
                return Err(BackendError::HardwareUnavailable(
                    "CUDA staging buffers under-allocated for fused QKV",
                ));
            }

            let in_ptr = self.live.dev_in.device_ptr();
            let out_base = self.live.dev_out.device_ptr();
            let mut c0 = 0usize;
            while c0 < k {
                let tile_k = (k - c0).min(MAX_DECODE_COLUMNS);
                let tile_cols = ColumnBatch::new(tile_k)
                    .map_err(|_| BackendError::InvalidCapability("invalid fused QKV tile width"))?;
                let tile_in = tile_k * hidden;
                let tile_q = tile_k * q_dim;
                let tile_k_elems = tile_k * k_dim;
                let tile_v = tile_k * v_dim;
                let tile_out = tile_q + tile_k_elems + tile_v;

                let q_ptr = out_base;
                let k_ptr = q_ptr
                    .checked_add((tile_q as u64) * 4)
                    .ok_or(BackendError::InvalidCapability("fused QKV k_ptr overflow"))?;
                let v_ptr = k_ptr
                    .checked_add((tile_k_elems as u64) * 4)
                    .ok_or(BackendError::InvalidCapability("fused QKV v_ptr overflow"))?;

                self.live.pinned_in.as_mut_slice()[..tile_in]
                    .copy_from_slice(&normed_in[c0 * hidden..(c0 + tile_k) * hidden]);

                let run_res = (|| -> Result<(), BackendError> {
                    let in_bytes = self.live.pinned_in.as_bytes(tile_in)?;
                    // SAFETY: `pinned_in`, `pinned_out`, and `dev_in`/`dev_out` stay alive and
                    // non-overlapping across `[q_ptr, k_ptr, v_ptr]` until `stream.synchronize()`.
                    unsafe {
                        self.live
                            .dev_in
                            .copy_from_host_async(in_bytes, &self.live.stream)?;
                        self.enqueue_gemv_on_stream(handles.q, in_ptr, q_ptr, tile_cols)?;
                        self.enqueue_gemv_on_stream(handles.k, in_ptr, k_ptr, tile_cols)?;
                        self.enqueue_gemv_on_stream(handles.v, in_ptr, v_ptr, tile_cols)?;
                    }
                    let out_bytes = self.live.pinned_out.as_mut_bytes(tile_out)?;
                    // SAFETY: `pinned_out` stays alive and unread until `stream.synchronize()`.
                    unsafe {
                        self.live
                            .dev_out
                            .copy_to_host_async(out_bytes, &self.live.stream)?;
                    }
                    Ok(())
                })();
                let sync_res = self.live.stream.synchronize();
                run_res?;
                sync_res?;

                let host_out = &self.live.pinned_out.as_slice()[..tile_out];
                if !host_out.iter().all(|v| v.is_finite()) {
                    return Err(BackendError::InvalidCapability(
                        "fused CUDA QKV produced non-finite output",
                    ));
                }
                q_out[c0 * q_dim..(c0 + tile_k) * q_dim].copy_from_slice(&host_out[..tile_q]);
                k_out[c0 * k_dim..(c0 + tile_k) * k_dim]
                    .copy_from_slice(&host_out[tile_q..tile_q + tile_k_elems]);
                v_out[c0 * v_dim..(c0 + tile_k) * v_dim]
                    .copy_from_slice(&host_out[tile_q + tile_k_elems..tile_out]);
                c0 += tile_k;
            }
            Ok(())
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (handles, columns, normed_in, q_out, k_out, v_out);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Executes an entire K-column linear-attention (GDN) mixer (`qkv`, `z`, `alpha`, `beta`,
    /// `Conv1d+SiLU`, `GDN recurrent + fused SiLU-gated RMSNorm`, optional D2D snapshot at
    /// `snap_col`, and `ssm_out`) back-to-back on the GPU with one H2D, one D2H, and one sync per
    /// `MAX_DECODE_COLUMNS` tile.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_gdn_mixer_fused(
        &mut self,
        handles: CudaLinearMixerHandles,
        columns: ColumnBatch,
        normed_in: &[f32],
        decay_convention: GdnDecayConvention,
        head_mapping: GdnHeadMapping,
        rms_norm_eps: f32,
        snap_col: Option<usize>,
        mixer_out: &mut [f32],
    ) -> Result<(), BackendError> {
        self.execute_gdn_mixer_fused_with_gate(
            CudaGeneralLinearMixerHandles {
                qkv_z: CudaGdnQkvHandles::Separate {
                    qkv: handles.qkv,
                    z: handles.z,
                },
                beta_alpha: CudaGdnBetaAlphaHandles::Separate {
                    alpha: handles.alpha,
                    beta: handles.beta,
                },
                out: handles.out,
                gdn: handles.gdn,
            },
            columns,
            normed_in,
            decay_convention,
            head_mapping,
            GdnOutputGateAct::Silu,
            rms_norm_eps,
            snap_col,
            mixer_out,
        )
    }

    /// Executes an entire K-column linear-attention (GDN) mixer supporting both merged and
    /// separate projection layouts and configurable output-gate activation (`Silu` or `Sigmoid`).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_gdn_mixer_fused_with_gate(
        &mut self,
        handles: CudaGeneralLinearMixerHandles,
        columns: ColumnBatch,
        normed_in: &[f32],
        decay_convention: GdnDecayConvention,
        head_mapping: GdnHeadMapping,
        gate_act: GdnOutputGateAct,
        rms_norm_eps: f32,
        snap_col: Option<usize>,
        mixer_out: &mut [f32],
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let k = columns.get();
            if let Some(sc) = snap_col
                && sc >= k
            {
                return Err(BackendError::InvalidCapability(
                    "GDN snapshot column exceeds batch size",
                ));
            }
            let first_tile_k = k.min(MAX_DECODE_COLUMNS);
            let first_tile_cols = ColumnBatch::new(first_tile_k)
                .map_err(|_| BackendError::InvalidCapability("invalid fused GDN tile width"))?;
            let first_snap_check = snap_col.map(|_| 0usize);
            let (conv_dim, val_dim, nv, ..) = self.live.state.prepare_fused_gdn_ptrs(
                handles.gdn.0,
                first_tile_cols,
                decay_convention,
                rms_norm_eps,
                first_snap_check,
            )?;
            let get_mat = |h: CudaMatrixHandle| -> Result<&UploadedMatrix, BackendError> {
                self.live
                    .matrices
                    .get(h.0)
                    .ok_or(BackendError::InvalidCapability("invalid CudaMatrixHandle"))
            };
            let m_out = get_mat(handles.out)?;
            let hidden = m_out.out_dim;
            let qkv_merged_dim = conv_dim
                .checked_add(val_dim)
                .ok_or(BackendError::InvalidCapability("GDN qkv+z dim overflow"))?;
            let ba_merged_dim = nv.checked_mul(2).ok_or(BackendError::InvalidCapability(
                "GDN beta+alpha dim overflow",
            ))?;
            let qkv_ok = match handles.qkv_z {
                CudaGdnQkvHandles::Merged(h) => {
                    let m = get_mat(h)?;
                    m.in_dim == hidden && m.out_dim == qkv_merged_dim
                }
                CudaGdnQkvHandles::Separate { qkv, z } => {
                    let mq = get_mat(qkv)?;
                    let mz = get_mat(z)?;
                    mq.in_dim == hidden
                        && mq.out_dim == conv_dim
                        && mz.in_dim == hidden
                        && mz.out_dim == val_dim
                }
            };
            let ba_ok = match handles.beta_alpha {
                CudaGdnBetaAlphaHandles::MergedBetaFirst(h) => {
                    let m = get_mat(h)?;
                    m.in_dim == hidden && m.out_dim == ba_merged_dim
                }
                CudaGdnBetaAlphaHandles::Separate { alpha, beta } => {
                    let ma = get_mat(alpha)?;
                    let mb = get_mat(beta)?;
                    ma.in_dim == hidden
                        && ma.out_dim == nv
                        && mb.in_dim == hidden
                        && mb.out_dim == nv
                }
            };
            if !qkv_ok || !ba_ok || m_out.in_dim != val_dim || hidden == 0 {
                return Err(BackendError::InvalidCapability(
                    "fused GDN mixer matrix dimensions do not match GDN layer spec",
                ));
            }
            let elems = k
                .checked_mul(hidden)
                .ok_or(BackendError::InvalidCapability("fused GDN size overflow"))?;
            if normed_in.len() != elems {
                return Err(BackendError::ActivationSliceLengthMismatch {
                    expected: elems,
                    actual: normed_in.len(),
                });
            }
            if mixer_out.len() != elems {
                return Err(BackendError::OutputSliceLengthMismatch {
                    expected: elems,
                    actual: mixer_out.len(),
                });
            }
            if !normed_in.iter().all(|v| v.is_finite()) {
                return Err(BackendError::InvalidCapability(
                    "non-finite activation passed to fused CUDA GDN mixer",
                ));
            }
            if snap_col.is_some() {
                self.live.state.gdn_clear_snapshot_valid(handles.gdn.0);
            }

            let in_ptr = self.live.dev_in.device_ptr();
            let out_ptr = self.live.dev_out.device_ptr();
            let mut c0 = 0usize;
            while c0 < k {
                let tile_k = (k - c0).min(MAX_DECODE_COLUMNS);
                let tile_cols = ColumnBatch::new(tile_k)
                    .map_err(|_| BackendError::InvalidCapability("invalid fused GDN tile width"))?;
                let tile_snap = snap_col.and_then(|sc| {
                    if sc >= c0 && sc < c0 + tile_k {
                        Some(sc - c0)
                    } else {
                        None
                    }
                });
                let (_, _, _, qkv_ptr, z_ptr, a_ptr, b_ptr, gdn_out_ptr) =
                    self.live.state.prepare_fused_gdn_ptrs(
                        handles.gdn.0,
                        tile_cols,
                        decay_convention,
                        rms_norm_eps,
                        tile_snap,
                    )?;
                let tile_elems = tile_k * hidden;
                self.live.pinned_in.as_mut_slice()[..tile_elems]
                    .copy_from_slice(&normed_in[c0 * hidden..(c0 + tile_k) * hidden]);

                let run_res = (|| -> Result<(), BackendError> {
                    let in_bytes = self.live.pinned_in.as_bytes(tile_elems)?;
                    // SAFETY: `pinned_in`, `pinned_out`, and all staging/layer buffers stay alive and
                    // exclusively borrowed until `self.live.stream.synchronize()` completes below.
                    unsafe {
                        self.live
                            .dev_in
                            .copy_from_host_async(in_bytes, &self.live.stream)?;
                        let (qkv_base, qkv_stride, z_base, z_stride) = match handles.qkv_z {
                            CudaGdnQkvHandles::Merged(h) => {
                                self.enqueue_gemv_on_stream(h, in_ptr, qkv_ptr, tile_cols)?;
                                (
                                    qkv_ptr,
                                    qkv_merged_dim,
                                    qkv_ptr + (conv_dim as u64) * 4,
                                    qkv_merged_dim,
                                )
                            }
                            CudaGdnQkvHandles::Separate { qkv, z } => {
                                self.enqueue_gemv_on_stream(qkv, in_ptr, qkv_ptr, tile_cols)?;
                                self.enqueue_gemv_on_stream(z, in_ptr, z_ptr, tile_cols)?;
                                (qkv_ptr, conv_dim, z_ptr, val_dim)
                            }
                        };
                        let (a_base, a_stride, b_base, b_stride) = match handles.beta_alpha {
                            CudaGdnBetaAlphaHandles::MergedBetaFirst(h) => {
                                self.enqueue_gemv_on_stream(h, in_ptr, a_ptr, tile_cols)?;
                                (a_ptr + (nv as u64) * 4, ba_merged_dim, a_ptr, ba_merged_dim)
                            }
                            CudaGdnBetaAlphaHandles::Separate { alpha, beta } => {
                                self.enqueue_gemv_on_stream(alpha, in_ptr, a_ptr, tile_cols)?;
                                self.enqueue_gemv_on_stream(beta, in_ptr, b_ptr, tile_cols)?;
                                (a_ptr, nv, b_ptr, nv)
                            }
                        };
                        self.live.state.gdn_enqueue_k_columns(
                            &self.live.stream,
                            handles.gdn.0,
                            tile_cols,
                            qkv_base,
                            qkv_stride,
                            z_base,
                            z_stride,
                            a_base,
                            a_stride,
                            b_base,
                            b_stride,
                            gdn_out_ptr,
                            decay_convention,
                            head_mapping,
                            gate_act,
                            rms_norm_eps,
                            tile_snap,
                        )?;
                        self.enqueue_gemv_on_stream(handles.out, gdn_out_ptr, out_ptr, tile_cols)?;
                    }
                    let out_bytes = self.live.pinned_out.as_mut_bytes(tile_elems)?;
                    // SAFETY: `pinned_out` stays alive and unread until `stream.synchronize()` below.
                    unsafe {
                        self.live
                            .dev_out
                            .copy_to_host_async(out_bytes, &self.live.stream)?;
                    }
                    Ok(())
                })();
                let sync_res = self.live.stream.synchronize();
                run_res?;
                sync_res?;

                let host_out = &self.live.pinned_out.as_slice()[..tile_elems];
                if !host_out.iter().all(|v| v.is_finite()) {
                    return Err(BackendError::InvalidCapability(
                        "fused CUDA GDN mixer produced non-finite output",
                    ));
                }
                mixer_out[c0 * hidden..(c0 + tile_k) * hidden].copy_from_slice(host_out);
                c0 += tile_k;
            }
            if snap_col.is_some() {
                self.live.state.gdn_mark_snapshot_valid(handles.gdn.0);
            }
            Ok(())
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (
                handles,
                columns,
                normed_in,
                decay_convention,
                head_mapping,
                gate_act,
                rms_norm_eps,
                snap_col,
                mixer_out,
            );
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Allocates a GPU-resident full-attention KV cache (`F32`, `F16`, or `Q8_0`) under the VRAM budget.
    pub fn alloc_kv_layer(
        &mut self,
        spec: AttentionSpec,
        max_seq_len: usize,
        precision: KvPrecision,
    ) -> Result<CudaKvLayerHandle, BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let idx = self.live.state.alloc_kv_layer(
                &self.live.ctx,
                &self.live.stream,
                self.live.vram_budget_bytes,
                &mut self.live.vram_allocated_bytes,
                spec,
                max_seq_len,
                precision,
            )?;
            Ok(CudaKvLayerHandle(idx))
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (spec, max_seq_len, precision);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Returns the current sequence length of a GPU-resident KV cache layer.
    pub fn kv_layer_seq_len(&self, handle: CudaKvLayerHandle) -> Result<usize, BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live.state.kv_seq_len(handle.0)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = handle;
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Rolls back a GPU-resident KV cache layer cursor to `new_seq_len <= current_seq_len` in O(1).
    pub fn kv_layer_rollback_to(
        &mut self,
        handle: CudaKvLayerHandle,
        new_seq_len: usize,
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live.state.kv_rollback_to(handle.0, new_seq_len)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (handle, new_seq_len);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Resets a GPU-resident KV cache layer cursor to zero without reallocating VRAM.
    pub fn kv_layer_reset(&mut self, handle: CudaKvLayerHandle) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live.state.kv_reset(handle.0)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = handle;
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Appends one token's `(k_normed, v)` into GPU VRAM and runs online Flash-Decoding gated GQA.
    pub fn kv_append_and_gqa_step(
        &mut self,
        handle: CudaKvLayerHandle,
        q_normed: &[f32],
        gate: Option<&[f32]>,
        k_normed: &[f32],
        v: &[f32],
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live.state.kv_append_and_gqa_step(
                &self.live.stream,
                handle.0,
                q_normed,
                gate,
                k_normed,
                v,
                out,
            )
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (handle, q_normed, gate, k_normed, v, out);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Allocates GPU-resident Gated DeltaNet state (`conv_window` + `recurrent_state`) and uploads
    /// its static 1D weights into VRAM under the backend's VRAM budget.
    #[allow(clippy::too_many_arguments)]
    pub fn alloc_gdn_layer(
        &mut self,
        spec: LinearAttentionSpec,
        conv_weight: &[f32],
        a_param: &[f32],
        dt_bias: &[f32],
        norm_weight: &[f32],
        enable_snapshot: bool,
    ) -> Result<CudaGdnLayerHandle, BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let idx = self.live.state.alloc_gdn_layer(
                &self.live.ctx,
                &self.live.stream,
                self.live.vram_budget_bytes,
                &mut self.live.vram_allocated_bytes,
                spec,
                conv_weight,
                a_param,
                dt_bias,
                norm_weight,
                enable_snapshot,
            )?;
            Ok(CudaGdnLayerHandle(idx))
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (
                spec,
                conv_weight,
                a_param,
                dt_bias,
                norm_weight,
                enable_snapshot,
            );
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Zeroes GPU-resident GDN `conv_window` and `recurrent_state` asynchronously on the device.
    pub fn gdn_layer_reset(&mut self, handle: CudaGdnLayerHandle) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live.state.gdn_reset(&self.live.stream, handle.0)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = handle;
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Captures a device-to-device GDDR6 snapshot of a GDN layer for lossless MTP rollback.
    pub fn gdn_layer_capture_snapshot(
        &mut self,
        handle: CudaGdnLayerHandle,
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live
                .state
                .gdn_capture_snapshot(&self.live.stream, handle.0)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = handle;
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Restores a GDN layer's `conv_window` and `recurrent_state` from its GPU snapshot.
    pub fn gdn_layer_restore_snapshot(
        &mut self,
        handle: CudaGdnLayerHandle,
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live
                .state
                .gdn_restore_snapshot(&self.live.stream, handle.0)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = handle;
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Executes causal Conv1d+SiLU, GDN recurrent state update, and fused SiLU-gated RMSNorm
    /// back-to-back on the GPU with zero intermediate host round-trips.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv_and_recurrent_step(
        &mut self,
        handle: CudaGdnLayerHandle,
        mixed_qkv_in: &[f32],
        z: &[f32],
        a: &[f32],
        b: &[f32],
        decay_convention: GdnDecayConvention,
        head_mapping: GdnHeadMapping,
        rms_norm_eps: f32,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        self.gdn_conv_and_recurrent_step_with_gate(
            handle,
            mixed_qkv_in,
            z,
            a,
            b,
            decay_convention,
            head_mapping,
            GdnOutputGateAct::Silu,
            rms_norm_eps,
            out,
        )
    }

    /// Executes causal Conv1d+SiLU, GDN recurrent state update, and fused gated RMSNorm
    /// (`Silu` or `Sigmoid`) back-to-back on the GPU with zero intermediate host round-trips.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv_and_recurrent_step_with_gate(
        &mut self,
        handle: CudaGdnLayerHandle,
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
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live.state.gdn_conv_and_recurrent_step(
                &self.live.stream,
                handle.0,
                mixed_qkv_in,
                z,
                a,
                b,
                decay_convention,
                head_mapping,
                gate_act,
                rms_norm_eps,
                out,
            )
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (
                handle,
                mixed_qkv_in,
                z,
                a,
                b,
                decay_convention,
                head_mapping,
                gate_act,
                rms_norm_eps,
                out,
            );
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ampere_profile_exposes_warp_format() -> Result<(), BackendError> {
        let profile = CudaDeviceProfile::discrete_ampere_6gb()?;
        assert_eq!(profile.capabilities().device(), DeviceKind::Cuda);
        assert_eq!(profile.compute_capability(), (8, 6));
        assert_eq!(
            profile.capabilities().supported_formats(),
            &[WeightFormat::GpuWarpIq4Xs]
        );
        assert!(CudaBackend::supports_quant(QuantType::Q5K));
        assert!(CudaBackend::supports_quant(QuantType::Iq4Xs));
        assert!(CudaBackend::supports_quant(QuantType::Iq3S));
        assert!(CudaBackend::supports_quant(QuantType::Iq3Xxs));
        assert!(CudaBackend::supports_quant(QuantType::Q2K));
        assert!(!CudaBackend::supports_quant(QuantType::Q3K));
        Ok(())
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn initialize_reports_unavailable_without_cuda_feature() -> Result<(), BackendError> {
        let profile = CudaDeviceProfile::discrete_ampere_6gb()?;
        assert!(matches!(
            CudaBackend::initialize(profile),
            Err(BackendError::HardwareUnavailable(_))
        ));
        Ok(())
    }
}
