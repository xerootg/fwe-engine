//! Rust-first CUDA driver facade, RAII VRAM arenas, and warp-parallel K-column kernels.
//!
//! All device initialization, RAII memory arenas, page-locked PCIe staging buffers, streams,
//! and NVRTC PTX module loading live in safe Rust. Device-side CUDA C under `kernels/`
//! contains strictly minimal `extern "C" __global__` compute loops with zero C++ host glue.

/// Builds the `*mut c_void` argument array `cuLaunchKernel` takes from `mut` locals, in order.
#[cfg(all(feature = "cuda", target_os = "linux"))]
macro_rules! param_ptrs {
    ($($v:ident),* $(,)?) => {
        [$(core::ptr::from_mut(&mut $v).cast::<core::ffi::c_void>(),)*]
    };
}

pub mod nvrtc;
pub mod ptx_abi;
pub mod qsa_bench;
#[cfg(all(feature = "cuda", target_os = "linux"))]
mod raii;
#[cfg(all(feature = "cuda", target_os = "linux"))]
mod state;
#[cfg(all(feature = "cuda", target_os = "linux"))]
mod sys;

use core::ffi::CStr;

use fwe_backend_gpu_kernels::{CUDA_PRELUDE, DeviceProbeResults};
#[cfg(all(feature = "cuda", target_os = "linux"))]
use fwe_backend_gpu_kernels::{
    DEVICE_PROBE_ENTRY_POINTS, DEVICE_PROBE_INPUTS, DEVICE_PROBE_UNIT, verify_device_probe_readback,
};
use fwe_core::attention::{AttentionColumn, KvPrecision};
#[cfg(all(feature = "cuda", target_os = "linux"))]
use fwe_core::backend::CompileOptions;
use fwe_core::backend::DevicePtr;
use fwe_core::backend::{
    BackendError, CompiledModule, DeviceAllocator, DeviceCapabilities, DeviceCodeCompiler,
    DeviceTarget, DeviceTransfer, DigestHook, FnHandle, GpuDeviceBackend, HostBuffer, HostKind,
    KernelArg, Launch, MemoryTopology, ModuleHandle, SharedHostRegion, StreamHandle,
};
use fwe_core::config::{AttentionSpec, LinearAttentionSpec};
#[cfg(all(feature = "cuda", target_os = "linux"))]
use fwe_core::digest::{FORK_FNV_BASIS, fork_fnv1a64_bytes};
use fwe_core::gdn::{GdnDecayConvention, GdnHeadMapping};
use fwe_core::ggml_quant::QuantType;
#[cfg(all(feature = "cuda", target_os = "linux"))]
use fwe_core::ggml_quant::{IQ3S_GRID, IQ3XXS_GRID};
#[cfg(all(feature = "cuda", target_os = "linux"))]
use fwe_core::ops::grouped_rms_norm_with_convention;
use fwe_core::ops::{GdnOutputGateAct, RmsNormConvention};
use fwe_core::reference_order::{CudaFloatProfile, ReferenceOrder, RowOrder};
use fwe_core::tensor::{ColumnBatch, DeviceKind, MAX_DECODE_COLUMNS, WeightFormat};

/// Compile-time floating-point reference order implemented by `fwe-backend-cuda` dense GEMV.
pub const REFERENCE_ORDER: ReferenceOrder = ReferenceOrder::CudaMmvq {
    rows: RowOrder::FourWarp,
    float: CudaFloatProfile::CudaFastMath,
};

#[cfg(all(feature = "cuda", target_os = "linux"))]
use core::ffi::c_void;
#[cfg(all(feature = "cuda", target_os = "linux"))]
use std::sync::Arc;

use crate::nvrtc::{ComputeArch, CudaTarget, NvrtcCompiler};
#[cfg(all(feature = "cuda", target_os = "linux"))]
use crate::raii::CudaEvent;
#[cfg(all(feature = "cuda", target_os = "linux"))]
use crate::raii::{
    CudaBuffer, CudaContext, CudaHostAllocation, CudaModule, CudaPinnedBuffer,
    CudaRegisteredRegion, CudaStream,
};
#[cfg(all(feature = "cuda", target_os = "linux"))]
use crate::state::CudaStateArena;
#[cfg(all(feature = "cuda", target_os = "linux"))]
use crate::sys::{CuDevicePtr, CuFunction};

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

/// A recorded device timing event; pairs with `CudaBackend::timing_elapsed_ms`.
#[derive(Debug)]
pub struct CudaTimingEvent {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    event: CudaEvent,
}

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

/// Opaque handle to a GPU-resident Qwen4 QSA Indexer pooled-key cache in VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CudaQsaIndexerHandle(usize);

impl CudaQsaIndexerHandle {
    #[must_use]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// Device matrix handles for Qwen4 Hyper-Connection `down` + `inject` projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaHcDownInjectHandles {
    /// Merged `[down(lr) | inject(hc)]` matrix.
    Merged(CudaMatrixHandle),
    /// Separate `down` (`lr`) and `inject` (`hc`) matrices.
    Separate {
        down: CudaMatrixHandle,
        inject: CudaMatrixHandle,
    },
}

/// Device matrix handles for a Qwen4 MoE shared expert (`gate_inp`, `gate`, `up`, `down`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaSharedExpertHandles {
    pub gate_inp: CudaMatrixHandle,
    pub gate: CudaMatrixHandle,
    pub up: CudaMatrixHandle,
    pub down: CudaMatrixHandle,
}

impl CudaGdnLayerHandle {
    #[must_use]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// GGML quantization types with compiled warp-parallel CUDA K-column GEMV kernels.
pub const CUDA_SUPPORTED_QUANTS: [QuantType; 10] = [
    QuantType::F32,
    QuantType::Q8_0,
    QuantType::Q2K,
    QuantType::Q4K,
    QuantType::Q5K,
    QuantType::Q6K,
    QuantType::Iq3Xxs,
    QuantType::Iq3S,
    QuantType::Iq4Nl,
    QuantType::Iq4Xs,
];

/// Classifies a CUDA device's [`MemoryTopology`] from driver device attributes:
/// - `integrated` (`CU_DEVICE_ATTRIBUTE_INTEGRATED != 0`): [`MemoryTopology::UnifiedFlat`]
/// - non-integrated with `pageable_access` (`CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS != 0`) and
///   `uses_host_page_tables` (`CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES != 0`):
///   coherent chip-to-chip HBM + host RAM sharing host page tables ([`MemoryTopology::TwoTierNuma`])
/// - otherwise (including PCIe discrete GPUs with OS HMM where `uses_host_page_tables == false`):
///   [`MemoryTopology::Discrete`].
#[must_use]
pub const fn classify_cuda_memory_topology(
    integrated: bool,
    pageable_access: bool,
    uses_host_page_tables: bool,
) -> MemoryTopology {
    if integrated {
        MemoryTopology::UnifiedFlat
    } else if pageable_access && uses_host_page_tables {
        MemoryTopology::TwoTierNuma
    } else {
        MemoryTopology::Discrete
    }
}

/// Hardware descriptor for a CUDA device participating in role-split execution.
#[derive(Debug, Clone)]
pub struct CudaDeviceProfile {
    capabilities: DeviceCapabilities,
    target: CudaTarget,
    compute_capability: (u32, u32),
    pinned_staging_bytes: usize,
}

impl CudaDeviceProfile {
    /// Profile for a 6 GB Ampere (`sm_86`, ~168 GB/s GDDR6) discrete GPU.
    pub fn discrete_ampere_6gb() -> Result<Self, BackendError> {
        let arch = ComputeArch::new(8, 6)?;
        let target = CudaTarget::from_arch(arch);
        let capabilities = DeviceCapabilities::new(
            DeviceKind::Cuda,
            "Discrete Ampere 6 GB GPU (sm_86)",
            MemoryTopology::Discrete,
            6 * 1024 * 1024 * 1024,
            168.0,
            2 * 1024 * 1024,
            vec![WeightFormat::GpuWarpIq4Xs],
            CUDA_SUPPORTED_QUANTS.to_vec(),
        )?;
        Ok(Self {
            capabilities,
            target,
            compute_capability: (8, 6),
            pinned_staging_bytes: 64 * 1024 * 1024,
        })
    }

    #[must_use]
    pub const fn capabilities(&self) -> &DeviceCapabilities {
        &self.capabilities
    }

    #[must_use]
    pub const fn target(&self) -> &CudaTarget {
        &self.target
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
    swiglu_mul_fn: CuFunction,
    sigmoid_scale_cols_fn: CuFunction,
    hc_extract_scale_silu_fn: CuFunction,
    hc_gates_mean_alpha_fn: CuFunction,
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
impl std::fmt::Debug for GemvKernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GemvKernels").finish_non_exhaustive()
    }
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[derive(Debug)]
struct LoadedCudaModule {
    raw: CudaModule,
    kernels: std::collections::HashMap<String, Vec<ptx_abi::CudaParamKind>>,
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[derive(Debug)]
struct ResolvedCudaFunction {
    module_index: usize,
    raw: CuFunction,
    param_specs: Vec<ptx_abi::CudaParamSpec>,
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
    next_host_id: u64,
    user_device_buffers: Vec<CudaBuffer>,
    user_host_buffers: Vec<(HostBuffer, CudaHostAllocation)>,
    registered_regions: Vec<CudaRegisteredRegion>,
    user_modules: Vec<LoadedCudaModule>,
    user_functions: Vec<ResolvedCudaFunction>,
    probe: Option<DeviceProbeResults>,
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
    /// Binds CUDA device 0 using the VRAM budget from `profile` and canonical Qwen3.8 staging dims.
    pub fn initialize(profile: CudaDeviceProfile) -> Result<Self, BackendError> {
        let budget = profile.capabilities().memory_bytes();
        Self::initialize_with_limits(0, budget, DEFAULT_MAX_IN_DIM, DEFAULT_MAX_OUT_DIM)
    }

    /// Initializes CUDA device `device_ordinal` for strict `IeeeLane32` execution with minimal
    /// legacy staging and runs [`DEVICE_PROBE_UNIT`] under [`CompileOptions::ieee_lane32`],
    /// refusing any out-of-contract GPU or driver loudly at initialization.
    ///
    /// When `explicit_budget_bytes` is `None`, reserves 90% of currently free VRAM.
    pub fn initialize_ieee_lane32(
        device_ordinal: usize,
        explicit_budget_bytes: Option<u64>,
    ) -> Result<Self, BackendError> {
        if explicit_budget_bytes == Some(0) {
            return Err(BackendError::InvalidCapability(
                "CUDA memory budget must be > 0",
            ));
        }
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let budget = match explicit_budget_bytes {
                Some(b) => b,
                None => {
                    let ctx = CudaContext::retain(device_ordinal)?;
                    let (free_bytes, _) = ctx.mem_info()?;
                    (free_bytes / 10).saturating_mul(9).max(1)
                }
            };
            let mut backend = Self::initialize_with_limits(device_ordinal, budget, 1, 1)?;
            let probe = backend.run_device_probes()?;
            backend.live.probe = Some(probe);
            Ok(backend)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (device_ordinal, explicit_budget_bytes);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature (or non-Linux target)",
            ))
        }
    }

    /// Device arithmetic probe results captured when initialized via [`Self::initialize_ieee_lane32`].
    #[must_use]
    pub fn device_probe(&self) -> Option<&DeviceProbeResults> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live.probe.as_ref()
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = self;
            None
        }
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn run_device_probes(&mut self) -> Result<DeviceProbeResults, BackendError> {
        let compiler = NvrtcCompiler;
        let opts = CompileOptions::ieee_lane32().with_prelude(CUDA_PRELUDE);
        let compiled = compiler.compile(&DEVICE_PROBE_UNIT, self.profile.target().id(), &opts)?;
        let module = self.load_module(&compiled)?;
        let [raw_entry, probe_entry] = DEVICE_PROBE_ENTRY_POINTS;
        let raw_func = self.function(module, raw_entry)?;
        let func = self.function(module, probe_entry)?;

        let mut input_bytes = [0_u8; 32];
        for (dst, word) in input_bytes
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(DEVICE_PROBE_INPUTS)
        {
            *dst = word.to_le_bytes();
        }
        let d_in = self.alloc_device(32)?;
        let d_out = match self.alloc_device(32) {
            Ok(ptr) => ptr,
            Err(err) => {
                let _ = self.free_device(d_in);
                return Err(err);
            }
        };
        let mut out_bytes = [0_u8; 32];
        let run_res = (|| -> Result<(), BackendError> {
            self.copy_host_to_device(d_in, &input_bytes)?;
            self.launch(
                raw_func,
                [1, 1, 1],
                [32, 1, 1],
                0,
                &[KernelArg::DevPtr(d_in), KernelArg::DevPtr(d_out)],
                StreamHandle::DEFAULT,
            )?;
            self.launch(
                func,
                [1, 1, 1],
                [32, 1, 1],
                0,
                &[KernelArg::DevPtr(d_in), KernelArg::DevPtr(d_out)],
                StreamHandle::DEFAULT,
            )?;
            self.synchronize(StreamHandle::DEFAULT)?;
            self.copy_device_to_host(d_out, &mut out_bytes)
        })();
        let free_out = self.free_device(d_out);
        let free_in = self.free_device(d_in);
        run_res?;
        free_out?;
        free_in?;
        verify_device_probe_readback(&out_bytes)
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
            let module = CudaModule::compile_and_load(Arc::clone(&ctx), &nvrtc::GEMV_UNIT)?;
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
                swiglu_mul_fn: module.get_function(c"fwe_swiglu_mul_in_place")?,
                sigmoid_scale_cols_fn: module.get_function(c"fwe_sigmoid_scale_cols_in_place")?,
                hc_extract_scale_silu_fn: module.get_function(c"fwe_hc_extract_and_scale_silu")?,
                hc_gates_mean_alpha_fn: module.get_function(c"fwe_hc_gates_mean_and_alpha")?,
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

            let target = CudaTarget::new(
                ComputeArch::new(cc.0, cc.1)?,
                ctx.warp_size(),
                ctx.shared_bytes_per_block(),
                ctx.unified_memory(),
            )?;
            let topology = ctx.memory_topology();
            let capabilities = DeviceCapabilities::new(
                DeviceKind::Cuda,
                format!("{} (sm_{}{})", ctx.device_name(), cc.0, cc.1),
                topology,
                total_bytes,
                DEFAULT_DEVICE_BANDWIDTH_GBPS,
                DEFAULT_DEVICE_L2_BYTES,
                vec![WeightFormat::GpuWarpIq4Xs],
                CUDA_SUPPORTED_QUANTS.to_vec(),
            )?;
            let profile = CudaDeviceProfile {
                capabilities,
                target,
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
                    next_host_id: 1,
                    user_device_buffers: Vec::new(),
                    user_host_buffers: Vec::new(),
                    registered_regions: Vec::new(),
                    user_modules: Vec::new(),
                    user_functions: Vec::new(),
                    probe: None,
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
    pub const fn target(&self) -> &CudaTarget {
        self.profile.target()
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
        if !self.profile.capabilities().supports_quant(qtype) {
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
        self.execute_matrix_k_columns_impl(handle, columns, input, output, None::<fn()>)
    }

    /// Same as [`Self::execute_matrix_k_columns`], invoking `on_submit` immediately after flushing
    /// the first tile's device work to the GPU and before blocking on stream completion.
    pub fn execute_matrix_k_columns_with_on_submit<F: FnOnce()>(
        &mut self,
        handle: CudaMatrixHandle,
        columns: ColumnBatch,
        input: &[f32],
        output: &mut [f32],
        on_submit: F,
    ) -> Result<(), BackendError> {
        self.execute_matrix_k_columns_impl(handle, columns, input, output, Some(on_submit))
    }

    fn execute_matrix_k_columns_impl<F: FnOnce()>(
        &mut self,
        handle: CudaMatrixHandle,
        columns: ColumnBatch,
        input: &[f32],
        output: &mut [f32],
        on_submit: Option<F>,
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let mut on_submit = on_submit;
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
                let sync_result = match (run_result.is_ok(), on_submit.take()) {
                    (true, Some(cb)) => self.live.stream.flush_run_and_synchronize(cb),
                    _ => self.live.stream.synchronize(),
                };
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
            let _ = (handle, columns, input, output, on_submit);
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

    /// Creates a timing event for `record_timing_event` / `timing_elapsed_ms`.
    pub fn create_timing_event(&self) -> Result<CudaTimingEvent, BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            Ok(CudaTimingEvent {
                event: CudaEvent::new(Arc::clone(&self.live.ctx))?,
            })
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Records a timing event on the engine stream so callers can measure device wall time
    /// of the enqueued work (`timing_elapsed_ms`) without host-side timing.
    pub fn record_timing_event(&self, event: &CudaTimingEvent) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            // SAFETY: the event and the engine stream belong to the same live context.
            unsafe {
                event.event.record(&self.live.stream)?;
            }
            Ok(())
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = event;
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Device milliseconds between two recorded timing events. The engine stream is
    /// synchronized first so both events are guaranteed complete.
    pub fn timing_elapsed_ms(
        &self,
        start: &CudaTimingEvent,
        end: &CudaTimingEvent,
    ) -> Result<f32, BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live.stream.synchronize()?;
            // SAFETY: both events are live and completed on the engine stream.
            unsafe { end.event.elapsed_ms(&start.event) }
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (start, end);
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
        self.alloc_kv_layer_sparse(spec, max_seq_len, precision, 0)
    }

    /// Allocates a GPU-resident full-attention KV cache with optional sparse-selection staging capacity.
    pub fn alloc_kv_layer_sparse(
        &mut self,
        spec: AttentionSpec,
        max_seq_len: usize,
        precision: KvPrecision,
        max_selected_positions: usize,
    ) -> Result<CudaKvLayerHandle, BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let idx = self.live.state.alloc_kv_layer_with_sparse(
                &self.live.ctx,
                &self.live.stream,
                self.live.vram_budget_bytes,
                &mut self.live.vram_allocated_bytes,
                spec,
                max_seq_len,
                precision,
                max_selected_positions,
            )?;
            Ok(CudaKvLayerHandle(idx))
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (spec, max_seq_len, precision, max_selected_positions);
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

    /// Appends one token's `(k_normed, v)` into GPU VRAM without running GQA decode.
    pub fn kv_append_only(
        &mut self,
        handle: CudaKvLayerHandle,
        k_normed: &[f32],
        v: &[f32],
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live
                .state
                .kv_append_only(&self.live.stream, handle.0, k_normed, v)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (handle, k_normed, v);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Appends one token's `(k_normed, v)` into GPU VRAM and attends it over the whole causal
    /// prefix (dense gated GQA).
    pub fn kv_append_and_gqa_step(
        &mut self,
        handle: CudaKvLayerHandle,
        q_normed: &[f32],
        gate: Option<&[f32]>,
        k_normed: &[f32],
        v: &[f32],
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        let column = AttentionColumn {
            q_normed,
            gate,
            k_normed,
            v,
            selected_positions: None,
        };
        self.kv_append_and_gqa_columns(handle, core::slice::from_ref(&column), out)
    }

    /// Appends every column's `(k_normed, v)` into GPU VRAM and attends each column over its own
    /// positions (dense causal prefix or sparse selection) in one stream pass with one
    /// synchronization. `out` is `[columns][q_heads * head_dim]`.
    pub fn kv_append_and_gqa_columns(
        &mut self,
        handle: CudaKvLayerHandle,
        columns: &[AttentionColumn<'_>],
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live
                .state
                .kv_append_and_gqa_columns(&self.live.stream, handle.0, columns, out)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (handle, columns, out);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Allocates GPU-resident QSA Indexer `pooled_k` cache (`[max_blocks, head_dim]` f32).
    pub fn alloc_qsa_indexer_layer(
        &mut self,
        max_blocks: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<CudaQsaIndexerHandle, BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let idx = self.live.state.alloc_qsa_indexer_layer(
                &self.live.ctx,
                self.live.vram_budget_bytes,
                &mut self.live.vram_allocated_bytes,
                max_blocks,
                n_heads,
                head_dim,
            )?;
            Ok(CudaQsaIndexerHandle(idx))
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (max_blocks, n_heads, head_dim);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Truncates a GPU-resident QSA Indexer cache's synced block cursor in O(1).
    pub fn qsa_indexer_truncate(
        &mut self,
        handle: CudaQsaIndexerHandle,
        new_pooled_blocks: usize,
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live
                .state
                .qsa_indexer_truncate(handle.0, new_pooled_blocks)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (handle, new_pooled_blocks);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Resets a GPU-resident QSA Indexer cache's synced block cursor to 0 in O(1).
    pub fn qsa_indexer_reset(&mut self, handle: CudaQsaIndexerHandle) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live.state.qsa_indexer_reset(handle.0)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = handle;
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Lazily uploads unsynced `pooled_k` blocks and scores `g_vis` QSA pooled blocks against each
    /// of `n_cols` indexer queries on the GPU (`q_idx` is `[n_cols][n_heads * head_dim]`,
    /// `scores_out` is `[n_cols][g_vis]`).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexer_score_columns(
        &mut self,
        handle: CudaQsaIndexerHandle,
        pooled_k_all: &[f32],
        g_vis: usize,
        n_cols: usize,
        q_idx: &[f32],
        scores_out: &mut [f32],
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live.state.qsa_indexer_score_columns(
                &self.live.stream,
                handle.0,
                pooled_k_all,
                g_vis,
                n_cols,
                q_idx,
                scores_out,
            )
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (handle, pooled_k_all, g_vis, n_cols, q_idx, scores_out);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Executes two matrices sharing the same input `x` back-to-back on the GPU with one H2D,
    /// one D2H, and one stream sync per `MAX_DECODE_COLUMNS` tile.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_dual_matrix_fused(
        &mut self,
        handle_a: CudaMatrixHandle,
        handle_b: CudaMatrixHandle,
        columns: ColumnBatch,
        input: &[f32],
        out_a: &mut [f32],
        out_b: &mut [f32],
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let get_mat = |h: CudaMatrixHandle| -> Result<&UploadedMatrix, BackendError> {
                self.live
                    .matrices
                    .get(h.0)
                    .ok_or(BackendError::InvalidCapability("invalid CudaMatrixHandle"))
            };
            let m_a = get_mat(handle_a)?;
            let m_b = get_mat(handle_b)?;
            let hidden = m_a.in_dim;
            let a_dim = m_a.out_dim;
            let b_dim = m_b.out_dim;
            if m_b.in_dim != hidden {
                return Err(BackendError::InvalidCapability(
                    "fused dual-matrix input dimensions do not match",
                ));
            }
            let k = columns.get();
            let in_elems = k
                .checked_mul(hidden)
                .ok_or(BackendError::InvalidCapability("fused dual input overflow"))?;
            let a_total = k
                .checked_mul(a_dim)
                .ok_or(BackendError::InvalidCapability("fused dual A overflow"))?;
            let b_total = k
                .checked_mul(b_dim)
                .ok_or(BackendError::InvalidCapability("fused dual B overflow"))?;
            if input.len() != in_elems {
                return Err(BackendError::ActivationSliceLengthMismatch {
                    expected: in_elems,
                    actual: input.len(),
                });
            }
            if out_a.len() != a_total {
                return Err(BackendError::OutputSliceLengthMismatch {
                    expected: a_total,
                    actual: out_a.len(),
                });
            }
            if out_b.len() != b_total {
                return Err(BackendError::OutputSliceLengthMismatch {
                    expected: b_total,
                    actual: out_b.len(),
                });
            }
            if !input.iter().all(|v| v.is_finite()) {
                return Err(BackendError::InvalidCapability(
                    "non-finite activation passed to fused CUDA dual-matrix",
                ));
            }

            let per_col_out = a_dim
                .checked_add(b_dim)
                .ok_or(BackendError::InvalidCapability(
                    "fused dual output overflow",
                ))?;
            let max_tile_k = k.min(MAX_DECODE_COLUMNS);
            let max_tile_in = max_tile_k
                .checked_mul(hidden)
                .ok_or(BackendError::InvalidCapability("fused dual tile overflow"))?;
            let max_tile_out = max_tile_k
                .checked_mul(per_col_out)
                .ok_or(BackendError::InvalidCapability("fused dual tile overflow"))?;
            let max_tile_out_bytes = max_tile_out
                .checked_mul(4)
                .ok_or(BackendError::InvalidCapability("fused dual byte overflow"))?;
            if max_tile_in > self.live.pinned_in.as_slice().len()
                || max_tile_out > self.live.pinned_out.as_slice().len()
                || max_tile_out_bytes > self.live.dev_out.byte_len()
            {
                return Err(BackendError::HardwareUnavailable(
                    "CUDA staging buffers under-allocated for fused dual-matrix",
                ));
            }

            let in_ptr = self.live.dev_in.device_ptr();
            let out_base = self.live.dev_out.device_ptr();
            let mut c0 = 0usize;
            while c0 < k {
                let tile_k = (k - c0).min(MAX_DECODE_COLUMNS);
                let tile_cols = ColumnBatch::new(tile_k).map_err(|_| {
                    BackendError::InvalidCapability("invalid fused dual tile width")
                })?;
                let tile_in = tile_k * hidden;
                let tile_a = tile_k * a_dim;
                let tile_b = tile_k * b_dim;
                let tile_out = tile_a + tile_b;

                let a_ptr = out_base;
                let b_ptr = a_ptr
                    .checked_add((tile_a as u64) * 4)
                    .ok_or(BackendError::InvalidCapability("fused dual b_ptr overflow"))?;

                self.live.pinned_in.as_mut_slice()[..tile_in]
                    .copy_from_slice(&input[c0 * hidden..(c0 + tile_k) * hidden]);

                let run_res = (|| -> Result<(), BackendError> {
                    let in_bytes = self.live.pinned_in.as_bytes(tile_in)?;
                    // SAFETY: `pinned_in`, `pinned_out`, `dev_in`, `dev_out` stay alive and
                    // non-overlapping across `[a_ptr, b_ptr]` until `stream.synchronize()`.
                    unsafe {
                        self.live
                            .dev_in
                            .copy_from_host_async(in_bytes, &self.live.stream)?;
                        self.enqueue_gemv_on_stream(handle_a, in_ptr, a_ptr, tile_cols)?;
                        self.enqueue_gemv_on_stream(handle_b, in_ptr, b_ptr, tile_cols)?;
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
                        "fused CUDA dual-matrix produced non-finite output",
                    ));
                }
                out_a[c0 * a_dim..(c0 + tile_k) * a_dim].copy_from_slice(&host_out[..tile_a]);
                out_b[c0 * b_dim..(c0 + tile_k) * b_dim]
                    .copy_from_slice(&host_out[tile_a..tile_out]);
                c0 += tile_k;
            }
            Ok(())
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (handle_a, handle_b, columns, input, out_a, out_b);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Executes a full Qwen4 MoE shared expert (`sigmoid(gate_inp(x)) * down(silu(gate(x)) * up(x))`)
    /// back-to-back on the GPU with one H2D, one D2H, and one stream sync per tile, accumulating
    /// into `in_out`.
    pub fn execute_qwen4_shared_expert_fused(
        &mut self,
        handles: CudaSharedExpertHandles,
        columns: ColumnBatch,
        input: &[f32],
        in_out: &mut [f32],
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let get_mat = |h: CudaMatrixHandle| -> Result<&UploadedMatrix, BackendError> {
                self.live
                    .matrices
                    .get(h.0)
                    .ok_or(BackendError::InvalidCapability("invalid CudaMatrixHandle"))
            };
            let m_gi = get_mat(handles.gate_inp)?;
            let m_gate = get_mat(handles.gate)?;
            let m_up = get_mat(handles.up)?;
            let m_down = get_mat(handles.down)?;
            let h = m_gate.in_dim;
            let ff = m_gate.out_dim;
            if m_gi.in_dim != h
                || m_gi.out_dim != 1
                || m_up.in_dim != h
                || m_up.out_dim != ff
                || m_down.in_dim != ff
                || m_down.out_dim != h
            {
                return Err(BackendError::InvalidCapability(
                    "fused Qwen4 shared expert matrix dimensions do not match",
                ));
            }
            let k = columns.get();
            let kh = k.checked_mul(h).ok_or(BackendError::InvalidCapability(
                "shared expert k*h overflow",
            ))?;
            if input.len() != kh {
                return Err(BackendError::ActivationSliceLengthMismatch {
                    expected: kh,
                    actual: input.len(),
                });
            }
            if in_out.len() != kh {
                return Err(BackendError::OutputSliceLengthMismatch {
                    expected: kh,
                    actual: in_out.len(),
                });
            }
            if !input.iter().all(|v| v.is_finite()) || !in_out.iter().all(|v| v.is_finite()) {
                return Err(BackendError::InvalidCapability(
                    "non-finite activation or accumulator passed to fused CUDA shared expert",
                ));
            }
            // Device staging inside `dev_out`:
            //   [final_out (tile_k*h) | gate (tile_k*ff) | up (tile_k*ff) | scalar (tile_k)]
            let per_col_dev = h
                .checked_add(ff)
                .and_then(|s| s.checked_add(ff))
                .and_then(|s| s.checked_add(1))
                .ok_or(BackendError::InvalidCapability(
                    "shared expert staging overflow",
                ))?;
            let max_tile_k = k.min(MAX_DECODE_COLUMNS);
            let max_tile_in = max_tile_k
                .checked_mul(h)
                .ok_or(BackendError::InvalidCapability(
                    "shared expert tile overflow",
                ))?;
            let max_tile_dev_bytes = max_tile_k
                .checked_mul(per_col_dev)
                .and_then(|v| v.checked_mul(4))
                .ok_or(BackendError::InvalidCapability(
                    "shared expert byte overflow",
                ))?;
            if max_tile_in > self.live.pinned_in.as_slice().len()
                || max_tile_in > self.live.pinned_out.as_slice().len()
                || max_tile_dev_bytes > self.live.dev_out.byte_len()
            {
                return Err(BackendError::HardwareUnavailable(
                    "CUDA staging buffers under-allocated for fused shared expert",
                ));
            }

            let in_ptr = self.live.dev_in.device_ptr();
            let out_base = self.live.dev_out.device_ptr();
            let mut c0 = 0usize;
            while c0 < k {
                let tile_k = (k - c0).min(MAX_DECODE_COLUMNS);
                let tile_cols = ColumnBatch::new(tile_k).map_err(|_| {
                    BackendError::InvalidCapability("invalid shared expert tile width")
                })?;
                let tile_h = tile_k * h;
                let tile_ff = tile_k * ff;

                let mut final_ptr = out_base;
                let mut gate_ptr = final_ptr.checked_add((tile_h as u64) * 4).ok_or(
                    BackendError::InvalidCapability("shared expert ptr overflow"),
                )?;
                let mut up_ptr = gate_ptr.checked_add((tile_ff as u64) * 4).ok_or(
                    BackendError::InvalidCapability("shared expert ptr overflow"),
                )?;
                let mut scalar_ptr = up_ptr.checked_add((tile_ff as u64) * 4).ok_or(
                    BackendError::InvalidCapability("shared expert ptr overflow"),
                )?;

                self.live.pinned_in.as_mut_slice()[..tile_h]
                    .copy_from_slice(&input[c0 * h..(c0 + tile_k) * h]);

                let mut n_ff_u32 = u32::try_from(tile_ff)
                    .map_err(|_| BackendError::InvalidCapability("shared expert n_ff overflow"))?;
                let mut tile_k_u32 = tile_k as u32;
                let mut h_u32 = h as u32;

                let run_res = (|| -> Result<(), BackendError> {
                    let in_bytes = self.live.pinned_in.as_bytes(tile_h)?;
                    // SAFETY: All device spans in `[final_ptr, gate_ptr, up_ptr, scalar_ptr]` are
                    // non-overlapping inside `dev_out`; host buffers stay alive until sync below.
                    unsafe {
                        self.live
                            .dev_in
                            .copy_from_host_async(in_bytes, &self.live.stream)?;
                        self.enqueue_gemv_on_stream(
                            handles.gate_inp,
                            in_ptr,
                            scalar_ptr,
                            tile_cols,
                        )?;
                        self.enqueue_gemv_on_stream(handles.gate, in_ptr, gate_ptr, tile_cols)?;
                        self.enqueue_gemv_on_stream(handles.up, in_ptr, up_ptr, tile_cols)?;

                        let mut swiglu_params: [*mut c_void; 3] = [
                            core::ptr::from_mut(&mut gate_ptr).cast::<c_void>(),
                            core::ptr::from_mut(&mut up_ptr).cast::<c_void>(),
                            core::ptr::from_mut(&mut n_ff_u32).cast::<c_void>(),
                        ];
                        self.live.module.launch_2d(
                            self.live.kernels.swiglu_mul_fn,
                            n_ff_u32.div_ceil(256),
                            256,
                            1,
                            &self.live.stream,
                            &mut swiglu_params,
                        )?;

                        self.enqueue_gemv_on_stream(handles.down, gate_ptr, final_ptr, tile_cols)?;

                        let mut scale_params: [*mut c_void; 4] = [
                            core::ptr::from_mut(&mut final_ptr).cast::<c_void>(),
                            core::ptr::from_mut(&mut scalar_ptr).cast::<c_void>(),
                            core::ptr::from_mut(&mut tile_k_u32).cast::<c_void>(),
                            core::ptr::from_mut(&mut h_u32).cast::<c_void>(),
                        ];
                        let total_h_u32 = u32::try_from(tile_h).map_err(|_| {
                            BackendError::InvalidCapability("shared expert tile_h overflow")
                        })?;
                        self.live.module.launch_2d(
                            self.live.kernels.sigmoid_scale_cols_fn,
                            total_h_u32.div_ceil(256),
                            256,
                            1,
                            &self.live.stream,
                            &mut scale_params,
                        )?;
                    }
                    let out_bytes = self.live.pinned_out.as_mut_bytes(tile_h)?;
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

                let host_out = &self.live.pinned_out.as_slice()[..tile_h];
                if !host_out.iter().all(|v| v.is_finite()) {
                    return Err(BackendError::InvalidCapability(
                        "fused CUDA shared expert produced non-finite output",
                    ));
                }
                let dst = &mut in_out[c0 * h..(c0 + tile_k) * h];
                if !dst
                    .iter()
                    .zip(host_out.iter())
                    .all(|(&d, &s)| (d + s).is_finite())
                {
                    return Err(BackendError::InvalidCapability(
                        "fused CUDA shared expert accumulation overflowed",
                    ));
                }
                for (d, &s) in dst.iter_mut().zip(host_out.iter()) {
                    *d += s;
                }
                c0 += tile_k;
            }
            Ok(())
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (handles, columns, input, in_out);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Minimum `(max_in_dim, max_out_dim)` arguments for [`Self::initialize_with_limits`] to
    /// stage a full `max_columns` chunk of [`Self::execute_qwen4_hc_mix_fused`] (both merged and
    /// separate `down_inject` layouts).
    ///
    /// [`Self::initialize_with_limits`] multiplies both limits by [`MAX_DECODE_COLUMNS`], so this
    /// returns the ceiling quotients required to hold `max_columns * hc_dim` input floats and
    /// Region A (all columns' `[mixed | alpha]`, padded to 16-byte alignment) plus one tile's
    /// Region B intermediates (`min(max_columns, MAX_DECODE_COLUMNS)`) in `dev_out`.
    #[must_use]
    pub const fn hc_mix_staging_dims(
        hc_dim: usize,
        hc_count: usize,
        low_rank: usize,
        max_columns: usize,
    ) -> Option<(usize, usize)> {
        if hc_count < 2
            || hc_dim == 0
            || !hc_dim.is_multiple_of(hc_count)
            || low_rank == 0
            || max_columns == 0
        {
            return None;
        }
        let h = hc_dim / hc_count;
        let Some(per_col_d2h) = h.checked_add(hc_count) else {
            return None;
        };
        let Some(total_d2h) = max_columns.checked_mul(per_col_d2h) else {
            return None;
        };
        let Some(region_b_off) = total_d2h.checked_next_multiple_of(4) else {
            return None;
        };
        let Some(di_stride) = low_rank.checked_add(hc_count) else {
            return None;
        };
        let Some(per_col_int) = hc_dim.checked_add(hc_count) else {
            return None;
        };
        let Some(per_col_int) = per_col_int.checked_add(di_stride) else {
            return None;
        };
        let Some(per_col_int) = per_col_int.checked_add(low_rank) else {
            return None;
        };
        let max_tile_k = if max_columns < MAX_DECODE_COLUMNS {
            max_columns
        } else {
            MAX_DECODE_COLUMNS
        };
        let Some(region_b_elems) = max_tile_k.checked_mul(per_col_int) else {
            return None;
        };
        let Some(total_out_elems) = region_b_off.checked_add(region_b_elems) else {
            return None;
        };
        let Some(total_in_elems) = max_columns.checked_mul(hc_dim) else {
            return None;
        };
        let mut min_in = total_in_elems.div_ceil(MAX_DECODE_COLUMNS);
        if hc_dim > min_in {
            min_in = hc_dim;
        }
        if low_rank > min_in {
            min_in = low_rank;
        }
        let mut min_out = total_out_elems.div_ceil(MAX_DECODE_COLUMNS);
        if hc_dim > min_out {
            min_out = hc_dim;
        }
        if di_stride > min_out {
            min_out = di_stride;
        }
        Some((min_in, min_out))
    }

    /// Executes Qwen4 Hyper-Connection grouped RMS norm, `down_inject`, `SiLU(down / hc_count)`,
    /// `up`, `hc_apply_gates_and_mean`, and `hc_compute_inject_alpha` across a full chunk with
    /// one stream synchronization.
    ///
    /// Each `MAX_DECODE_COLUMNS` tile is normalized on the host directly into its disjoint slice
    /// of `pinned_in` via `fwe_core::ops::grouped_rms_norm_with_convention` (bit-exact with CPU)
    /// and flushed onto the stream before normalizing the next tile, overlapping host norm work
    /// with GPU execution on multi-tile chunks.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_qwen4_hc_mix_fused(
        &mut self,
        down_inject: CudaHcDownInjectHandles,
        up: CudaMatrixHandle,
        hc_count: usize,
        columns: ColumnBatch,
        streams: &[f32],
        norm_weight: &[f32],
        eps: f32,
        convention: RmsNormConvention,
        mixed_out: &mut [f32],
        alpha_out: &mut [f32],
    ) -> Result<(), BackendError> {
        self.execute_qwen4_hc_mix_fused_impl(
            down_inject,
            up,
            hc_count,
            columns,
            streams,
            norm_weight,
            eps,
            convention,
            mixed_out,
            alpha_out,
            None::<fn()>,
        )
    }

    /// Same as [`Self::execute_qwen4_hc_mix_fused`], invoking `on_submit` immediately after
    /// enqueueing every tile's device work and before blocking on stream completion.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_qwen4_hc_mix_fused_with_on_submit<F: FnOnce()>(
        &mut self,
        down_inject: CudaHcDownInjectHandles,
        up: CudaMatrixHandle,
        hc_count: usize,
        columns: ColumnBatch,
        streams: &[f32],
        norm_weight: &[f32],
        eps: f32,
        convention: RmsNormConvention,
        mixed_out: &mut [f32],
        alpha_out: &mut [f32],
        on_submit: F,
    ) -> Result<(), BackendError> {
        self.execute_qwen4_hc_mix_fused_impl(
            down_inject,
            up,
            hc_count,
            columns,
            streams,
            norm_weight,
            eps,
            convention,
            mixed_out,
            alpha_out,
            Some(on_submit),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_qwen4_hc_mix_fused_impl<F: FnOnce()>(
        &mut self,
        down_inject: CudaHcDownInjectHandles,
        up: CudaMatrixHandle,
        hc_count: usize,
        columns: ColumnBatch,
        streams: &[f32],
        norm_weight: &[f32],
        eps: f32,
        convention: RmsNormConvention,
        mixed_out: &mut [f32],
        alpha_out: &mut [f32],
        on_submit: Option<F>,
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let mut on_submit = on_submit;
            if hc_count < 2 {
                return Err(BackendError::InvalidCapability(
                    "HC count must be >= 2 for fused HC mix",
                ));
            }
            if !eps.is_finite() || eps <= 0.0 {
                return Err(BackendError::InvalidCapability(
                    "fused HC norm eps must be finite and > 0",
                ));
            }
            let get_mat = |h: CudaMatrixHandle| -> Result<&UploadedMatrix, BackendError> {
                self.live
                    .matrices
                    .get(h.0)
                    .ok_or(BackendError::InvalidCapability("invalid CudaMatrixHandle"))
            };
            let m_up = get_mat(up)?;
            let lr = m_up.in_dim;
            let hc_dim = m_up.out_dim;
            if hc_dim == 0 || !hc_dim.is_multiple_of(hc_count) {
                return Err(BackendError::InvalidCapability(
                    "fused HC hc_dim must be a positive multiple of hc_count",
                ));
            }
            if norm_weight.len() != hc_dim {
                return Err(BackendError::WeightSliceLengthMismatch {
                    expected: hc_dim,
                    actual: norm_weight.len(),
                });
            }
            if !norm_weight.iter().all(|v| v.is_finite()) {
                return Err(BackendError::InvalidCapability(
                    "non-finite norm weight passed to fused CUDA HC mix",
                ));
            }
            let h = hc_dim / hc_count;
            match down_inject {
                CudaHcDownInjectHandles::Merged(di) => {
                    let m_di = get_mat(di)?;
                    let expected_out =
                        lr.checked_add(hc_count)
                            .ok_or(BackendError::InvalidCapability(
                                "fused HC merged down_inject overflow",
                            ))?;
                    if m_di.in_dim != hc_dim || m_di.out_dim != expected_out {
                        return Err(BackendError::InvalidCapability(
                            "fused HC merged down_inject dimensions do not match",
                        ));
                    }
                }
                CudaHcDownInjectHandles::Separate { down, inject } => {
                    let m_d = get_mat(down)?;
                    let m_i = get_mat(inject)?;
                    if m_d.in_dim != hc_dim
                        || m_d.out_dim != lr
                        || m_i.in_dim != hc_dim
                        || m_i.out_dim != hc_count
                    {
                        return Err(BackendError::InvalidCapability(
                            "fused HC separate down/inject dimensions do not match",
                        ));
                    }
                }
            }

            let k = columns.get();
            let k_hcdim = k
                .checked_mul(hc_dim)
                .ok_or(BackendError::InvalidCapability(
                    "fused HC k*hc_dim overflow",
                ))?;
            let k_h = k
                .checked_mul(h)
                .ok_or(BackendError::InvalidCapability("fused HC k*h overflow"))?;
            let k_hc = k
                .checked_mul(hc_count)
                .ok_or(BackendError::InvalidCapability("fused HC k*hc overflow"))?;
            if streams.len() != k_hcdim {
                return Err(BackendError::ActivationSliceLengthMismatch {
                    expected: k_hcdim,
                    actual: streams.len(),
                });
            }
            if mixed_out.len() != k_h {
                return Err(BackendError::OutputSliceLengthMismatch {
                    expected: k_h,
                    actual: mixed_out.len(),
                });
            }
            if alpha_out.len() != k_hc {
                return Err(BackendError::OutputSliceLengthMismatch {
                    expected: k_hc,
                    actual: alpha_out.len(),
                });
            }

            // Device staging inside `dev_out` has two disjoint regions:
            //   Region A `[0, total_d2h)`: packed per-tile `[mixed_out (tile_k*h) | alpha_out (tile_k*hc)]`
            //   Region B `[region_b_off, ...)`: one tile's intermediates
            //     `[down_silu (tile_k*lr) | up_out (tile_k*hc_dim) | inject_out (tile_k*hc) | di_raw (tile_k*di_stride)]`
            // Placing `down_silu` first at `region_b_off` (padded to a multiple of 4 elements)
            // keeps the `up` GEMV's `float4` activation input 16-byte aligned unconditionally for
            // every tile width and both merged and separate `down_inject` layouts. All tiles
            // enqueue onto `self.live.stream` in FIFO order, so Region B is reused safely across
            // tiles while Region A keeps every tile's D2H span disjoint until the single
            // chunk-end synchronize.
            let di_stride = match down_inject {
                CudaHcDownInjectHandles::Merged(_) => {
                    lr.checked_add(hc_count)
                        .ok_or(BackendError::InvalidCapability(
                            "fused HC di_stride overflow",
                        ))?
                }
                CudaHcDownInjectHandles::Separate { .. } => lr,
            };
            let per_col_d2h = h
                .checked_add(hc_count)
                .ok_or(BackendError::InvalidCapability("fused HC d2h overflow"))?;
            let per_col_int = hc_dim
                .checked_add(hc_count)
                .and_then(|s| s.checked_add(di_stride))
                .and_then(|s| s.checked_add(lr))
                .ok_or(BackendError::InvalidCapability(
                    "fused HC dev staging overflow",
                ))?;
            let max_tile_k = k.min(MAX_DECODE_COLUMNS);
            let total_d2h = k
                .checked_mul(per_col_d2h)
                .ok_or(BackendError::InvalidCapability(
                    "fused HC d2h chunk overflow",
                ))?;
            let region_b_off =
                total_d2h
                    .checked_next_multiple_of(4)
                    .ok_or(BackendError::InvalidCapability(
                        "fused HC region B alignment overflow",
                    ))?;
            let region_b_elems =
                max_tile_k
                    .checked_mul(per_col_int)
                    .ok_or(BackendError::InvalidCapability(
                        "fused HC int staging overflow",
                    ))?;
            let total_dev_bytes = region_b_off
                .checked_add(region_b_elems)
                .and_then(|v| v.checked_mul(4))
                .ok_or(BackendError::InvalidCapability("fused HC byte overflow"))?;
            let total_in_bytes = k_hcdim
                .checked_mul(4)
                .ok_or(BackendError::InvalidCapability("fused HC in byte overflow"))?;
            if k_hcdim > self.live.pinned_in.as_slice().len()
                || total_in_bytes > self.live.dev_in.byte_len()
                || total_d2h > self.live.pinned_out.as_slice().len()
                || total_dev_bytes > self.live.dev_out.byte_len()
            {
                return Err(BackendError::HardwareUnavailable(
                    "CUDA staging buffers under-allocated for fused HC mix",
                ));
            }

            let in_base = self.live.dev_in.device_ptr();
            let out_base = self.live.dev_out.device_ptr();
            let slot_base = out_base
                .checked_add((region_b_off as u64) * 4)
                .ok_or(BackendError::InvalidCapability("fused HC ptr overflow"))?;
            let mut inv_hc_f32 = 1.0_f32 / (hc_count as f32);
            let mut h_u32 = h as u32;
            let mut lr_u32 = lr as u32;
            let mut hc_u32 = hc_count as u32;
            let mut di_stride_u32 = di_stride as u32;

            let mut run_res: Result<(), BackendError> = Ok(());
            let mut any_enqueued = false;
            let mut c0 = 0usize;
            while c0 < k {
                let tile_k = (k - c0).min(MAX_DECODE_COLUMNS);
                let tile_cols = match ColumnBatch::new(tile_k) {
                    Ok(cols) => cols,
                    Err(_) => {
                        run_res = Err(BackendError::InvalidCapability(
                            "invalid fused HC tile width",
                        ));
                        break;
                    }
                };
                let tile_in_off = c0 * hc_dim;
                let tile_in = tile_k * hc_dim;
                let tile_h = tile_k * h;
                let tile_inj = tile_k * hc_count;
                let tile_d2h_off = c0 * per_col_d2h;
                let tile_d2h = tile_h + tile_inj;
                let tile_lr = tile_k * lr;

                // Normalize this tile directly into its disjoint slice of `pinned_in` while the
                // GPU executes any earlier tiles already flushed onto `self.live.stream`.
                let norm_res = (|| -> Result<(), BackendError> {
                    let dst_tile = self.live.pinned_in.as_mut_slice_at(tile_in_off, tile_in)?;
                    for col in 0..tile_k {
                        let src_col = &streams[(c0 + col) * hc_dim..(c0 + col + 1) * hc_dim];
                        let dst_col = &mut dst_tile[col * hc_dim..(col + 1) * hc_dim];
                        grouped_rms_norm_with_convention(
                            src_col,
                            hc_count,
                            norm_weight,
                            convention,
                            eps,
                            dst_col,
                        )
                        .map_err(|_| {
                            BackendError::InvalidCapability(
                                "non-finite activation passed to fused CUDA HC mix",
                            )
                        })?;
                    }
                    Ok(())
                })();
                if let Err(err) = norm_res {
                    run_res = Err(err);
                    break;
                }

                let tile_res = (|| -> Result<(), BackendError> {
                    let mut tile_in_ptr = in_base
                        .checked_add((tile_in_off as u64) * 4)
                        .ok_or(BackendError::InvalidCapability("fused HC ptr overflow"))?;
                    let mut mixed_ptr = out_base
                        .checked_add((tile_d2h_off as u64) * 4)
                        .ok_or(BackendError::InvalidCapability("fused HC ptr overflow"))?;
                    let mut alpha_ptr = mixed_ptr
                        .checked_add((tile_h as u64) * 4)
                        .ok_or(BackendError::InvalidCapability("fused HC ptr overflow"))?;
                    let mut down_silu_ptr = slot_base;
                    let mut up_ptr = down_silu_ptr
                        .checked_add((tile_lr as u64) * 4)
                        .ok_or(BackendError::InvalidCapability("fused HC ptr overflow"))?;
                    let mut inject_ptr = up_ptr
                        .checked_add((tile_in as u64) * 4)
                        .ok_or(BackendError::InvalidCapability("fused HC ptr overflow"))?;
                    let mut di_raw_ptr = inject_ptr
                        .checked_add((tile_inj as u64) * 4)
                        .ok_or(BackendError::InvalidCapability("fused HC ptr overflow"))?;

                    let mut tile_k_u32 = tile_k as u32;
                    let mut kernel_inject_ptr: CuDevicePtr = match down_inject {
                        CudaHcDownInjectHandles::Merged(_) => inject_ptr,
                        CudaHcDownInjectHandles::Separate { .. } => 0,
                    };
                    let elem_threads_total =
                        u32::try_from(tile_k * lr.max(hc_count)).map_err(|_| {
                            BackendError::InvalidCapability("fused HC elem count overflow")
                        })?;
                    let mix_threads_total =
                        u32::try_from(tile_k * h.max(hc_count)).map_err(|_| {
                            BackendError::InvalidCapability("fused HC mix count overflow")
                        })?;

                    let in_bytes = self.live.pinned_in.as_bytes_at(tile_in_off, tile_in)?;
                    // SAFETY: Each tile uses its own disjoint slice of `pinned_in`/`dev_in` and
                    // Region A (`pinned_out`/`dev_out`), while Region B is reused sequentially on
                    // `self.live.stream`; host buffers remain alive and unaliased until the
                    // unconditional `stream.synchronize()` below.
                    unsafe {
                        self.live.dev_in.copy_from_host_at_offset_async(
                            tile_in_off * 4,
                            in_bytes,
                            &self.live.stream,
                        )?;
                        match down_inject {
                            CudaHcDownInjectHandles::Merged(di) => {
                                self.enqueue_gemv_on_stream(
                                    di,
                                    tile_in_ptr,
                                    di_raw_ptr,
                                    tile_cols,
                                )?;
                            }
                            CudaHcDownInjectHandles::Separate { down, inject } => {
                                self.enqueue_gemv_on_stream(
                                    down,
                                    tile_in_ptr,
                                    di_raw_ptr,
                                    tile_cols,
                                )?;
                                self.enqueue_gemv_on_stream(
                                    inject,
                                    tile_in_ptr,
                                    inject_ptr,
                                    tile_cols,
                                )?;
                            }
                        }
                        let mut act_params: [*mut c_void; 8] = [
                            core::ptr::from_mut(&mut di_raw_ptr).cast::<c_void>(),
                            core::ptr::from_mut(&mut down_silu_ptr).cast::<c_void>(),
                            core::ptr::from_mut(&mut kernel_inject_ptr).cast::<c_void>(),
                            core::ptr::from_mut(&mut tile_k_u32).cast::<c_void>(),
                            core::ptr::from_mut(&mut lr_u32).cast::<c_void>(),
                            core::ptr::from_mut(&mut hc_u32).cast::<c_void>(),
                            core::ptr::from_mut(&mut di_stride_u32).cast::<c_void>(),
                            core::ptr::from_mut(&mut inv_hc_f32).cast::<c_void>(),
                        ];
                        self.live.module.launch_2d(
                            self.live.kernels.hc_extract_scale_silu_fn,
                            elem_threads_total.div_ceil(256),
                            256,
                            1,
                            &self.live.stream,
                            &mut act_params,
                        )?;
                        self.enqueue_gemv_on_stream(up, down_silu_ptr, up_ptr, tile_cols)?;

                        let mut mix_params: [*mut c_void; 8] = [
                            core::ptr::from_mut(&mut tile_in_ptr).cast::<c_void>(),
                            core::ptr::from_mut(&mut up_ptr).cast::<c_void>(),
                            core::ptr::from_mut(&mut inject_ptr).cast::<c_void>(),
                            core::ptr::from_mut(&mut mixed_ptr).cast::<c_void>(),
                            core::ptr::from_mut(&mut alpha_ptr).cast::<c_void>(),
                            core::ptr::from_mut(&mut tile_k_u32).cast::<c_void>(),
                            core::ptr::from_mut(&mut h_u32).cast::<c_void>(),
                            core::ptr::from_mut(&mut hc_u32).cast::<c_void>(),
                        ];
                        self.live.module.launch_2d(
                            self.live.kernels.hc_gates_mean_alpha_fn,
                            mix_threads_total.div_ceil(256),
                            256,
                            1,
                            &self.live.stream,
                            &mut mix_params,
                        )?;
                    }
                    let out_bytes = self
                        .live
                        .pinned_out
                        .as_mut_bytes_at(tile_d2h_off, tile_d2h)?;
                    // SAFETY: `pinned_out[tile_d2h_off..+tile_d2h]` is private to this tile and
                    // stays alive and unread until `stream.synchronize()` below.
                    unsafe {
                        self.live.dev_out.copy_to_host_at_offset_async(
                            tile_d2h_off * 4,
                            out_bytes,
                            &self.live.stream,
                        )?;
                    }
                    Ok(())
                })();
                any_enqueued = true;
                if let Err(err) = tile_res {
                    run_res = Err(err);
                    break;
                }
                c0 += tile_k;
                if c0 < k {
                    // Flush this tile to the GPU immediately so it runs while the host normalizes
                    // the next tile.
                    if let Err(err) = self.live.stream.flush() {
                        run_res = Err(err);
                        break;
                    }
                }
            }

            if any_enqueued {
                let cb = if run_res.is_ok() {
                    on_submit.take()
                } else {
                    None
                };
                let sync_res = match cb {
                    Some(cb) => self.live.stream.flush_run_and_synchronize(cb),
                    None => self.live.stream.synchronize(),
                };
                run_res?;
                sync_res?;
            } else {
                run_res?;
            }

            let host_out = &self.live.pinned_out.as_slice()[..total_d2h];
            if !host_out.iter().all(|v| v.is_finite()) {
                return Err(BackendError::InvalidCapability(
                    "fused CUDA HC mix produced non-finite output",
                ));
            }
            let mut c0 = 0usize;
            while c0 < k {
                let tile_k = (k - c0).min(MAX_DECODE_COLUMNS);
                let tile_h = tile_k * h;
                let tile_inj = tile_k * hc_count;
                let tile_d2h = tile_h + tile_inj;
                let span0 = c0 * per_col_d2h;
                mixed_out[c0 * h..(c0 + tile_k) * h]
                    .copy_from_slice(&host_out[span0..span0 + tile_h]);
                alpha_out[c0 * hc_count..(c0 + tile_k) * hc_count]
                    .copy_from_slice(&host_out[span0 + tile_h..span0 + tile_d2h]);
                c0 += tile_k;
            }
            Ok(())
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (
                down_inject,
                up,
                hc_count,
                columns,
                streams,
                norm_weight,
                eps,
                convention,
                mixed_out,
                alpha_out,
                on_submit,
            );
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

    /// Zeroes all specified GPU-resident GDN layers with a single stream synchronization.
    pub fn gdn_layers_reset_batch(
        &mut self,
        handles: &[CudaGdnLayerHandle],
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let mut idx_buf = [0usize; 64];
            if handles.len() <= idx_buf.len() {
                for (dst, h) in idx_buf.iter_mut().zip(handles.iter()) {
                    *dst = h.0;
                }
                return self
                    .live
                    .state
                    .gdn_reset_batch(&self.live.stream, &idx_buf[..handles.len()]);
            }
            for &h in handles {
                self.live.state.gdn_reset(&self.live.stream, h.0)?;
            }
            Ok(())
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = handles;
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Captures D2D GDDR6 snapshots of all specified GDN layers with a single stream sync.
    pub fn gdn_layers_capture_snapshots_batch(
        &mut self,
        handles: &[CudaGdnLayerHandle],
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let mut idx_buf = [0usize; 64];
            if handles.len() <= idx_buf.len() {
                for (dst, h) in idx_buf.iter_mut().zip(handles.iter()) {
                    *dst = h.0;
                }
                return self
                    .live
                    .state
                    .gdn_capture_snapshots_batch(&self.live.stream, &idx_buf[..handles.len()]);
            }
            for &h in handles {
                self.live
                    .state
                    .gdn_capture_snapshot(&self.live.stream, h.0)?;
            }
            Ok(())
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = handles;
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    /// Restores D2D GDDR6 snapshots of all specified GDN layers with a single stream sync.
    pub fn gdn_layers_restore_snapshots_batch(
        &mut self,
        handles: &[CudaGdnLayerHandle],
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let mut idx_buf = [0usize; 64];
            if handles.len() <= idx_buf.len() {
                for (dst, h) in idx_buf.iter_mut().zip(handles.iter()) {
                    *dst = h.0;
                }
                return self
                    .live
                    .state
                    .gdn_restore_snapshots_batch(&self.live.stream, &idx_buf[..handles.len()]);
            }
            for &h in handles {
                self.live
                    .state
                    .gdn_restore_snapshot(&self.live.stream, h.0)?;
            }
            Ok(())
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = handles;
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

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn validate_live_device_range(&self, ptr: DevicePtr) -> Result<(), BackendError> {
        let start = ptr.raw();
        let len_u64 = u64::try_from(ptr.byte_len())
            .map_err(|_| BackendError::InvalidCapability("device pointer length overflow"))?;
        let end = start
            .checked_add(len_u64)
            .ok_or(BackendError::InvalidCapability(
                "device pointer range overflow",
            ))?;
        // Read-only registered host regions can only match read-only `DevicePtr` handles; a
        // writable `DevicePtr::new(raw, len)` forged over a registered address is rejected.
        let in_device = self
            .live
            .user_device_buffers
            .iter()
            .any(|b| range_contains(b.device_ptr(), b.byte_len(), start, end));
        let in_mapped_host = self
            .live
            .user_host_buffers
            .iter()
            .filter_map(|(_, h)| h.mapped_device_ptr())
            .any(|dp| range_contains(dp.raw(), dp.byte_len(), start, end));
        let in_registered = self
            .live
            .registered_regions
            .iter()
            .any(|r| registered_range_matches(r.device_ptr(), ptr));
        let in_matrices = self
            .live
            .matrices
            .iter()
            .any(|m| range_contains(m.buffer.device_ptr(), m.buffer.byte_len(), start, end));
        if in_device || in_mapped_host || in_registered || in_matrices {
            Ok(())
        } else {
            Err(BackendError::InvalidCapability(
                "device pointer does not belong to a live CUDA allocation",
            ))
        }
    }
}

#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
fn range_contains(base: u64, cap_bytes: usize, start: u64, end: u64) -> bool {
    u64::try_from(cap_bytes)
        .ok()
        .and_then(|c| base.checked_add(c))
        .is_some_and(|limit| start >= base && end <= limit)
}

#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
fn registered_range_matches(reg_ptr: DevicePtr, query_ptr: DevicePtr) -> bool {
    let Ok(len_u64) = u64::try_from(query_ptr.byte_len()) else {
        return false;
    };
    let Some(end) = query_ptr.raw().checked_add(len_u64) else {
        return false;
    };
    query_ptr.is_read_only()
        && range_contains(reg_ptr.raw(), reg_ptr.byte_len(), query_ptr.raw(), end)
}

impl DeviceAllocator for CudaBackend {
    fn alloc_device(&mut self, bytes: usize) -> Result<DevicePtr, BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let bytes_u64 = u64::try_from(bytes)
                .map_err(|_| BackendError::InvalidCapability("CUDA alloc_device size overflow"))?;
            let next_vram = self
                .live
                .vram_allocated_bytes
                .checked_add(bytes_u64)
                .ok_or(BackendError::InvalidCapability(
                    "CUDA VRAM accounting overflow",
                ))?;
            if next_vram > self.live.vram_budget_bytes {
                return Err(BackendError::HardwareUnavailable(
                    "CUDA alloc_device exceeds configured VRAM budget",
                ));
            }
            let buf = CudaBuffer::alloc(Arc::clone(&self.live.ctx), bytes)?;
            let ptr = DevicePtr::new(buf.device_ptr(), buf.byte_len())?;
            self.live.vram_allocated_bytes = next_vram;
            self.live.user_device_buffers.push(buf);
            Ok(ptr)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = bytes;
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    fn alloc_host(&mut self, bytes: usize, kind: HostKind) -> Result<HostBuffer, BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let alloc = CudaHostAllocation::alloc(Arc::clone(&self.live.ctx), bytes, kind)?;
            let id = self.live.next_host_id;
            self.live.next_host_id =
                self.live
                    .next_host_id
                    .checked_add(1)
                    .ok_or(BackendError::InvalidCapability(
                        "CUDA host buffer id overflow",
                    ))?;
            let handle = HostBuffer::new(id, kind, alloc.byte_len(), alloc.mapped_device_ptr())?;
            self.live.user_host_buffers.push((handle, alloc));
            Ok(handle)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (bytes, kind);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    fn register_host(&mut self, region: SharedHostRegion) -> Result<DevicePtr, BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            // Query `as_bytes()` once and validate/register that single `(addr, len)` pair so an
            // interior-mutable `AsRef<[u8]>` implementation cannot switch slices between validation
            // and registration.
            let slice = region.as_bytes();
            let byte_len = slice.len();
            if byte_len == 0 {
                return Err(BackendError::InvalidCapability(
                    "registered host region cannot be empty",
                ));
            }
            let addr = slice.as_ptr() as usize;
            let end = addr
                .checked_add(byte_len)
                .ok_or(BackendError::InvalidCapability(
                    "registered host address range overflow",
                ))?;
            let overlaps = self.live.registered_regions.iter().any(|existing| {
                let ex_start = existing.host_addr();
                let ex_end = ex_start.saturating_add(existing.byte_len());
                addr < ex_end && ex_start < end
            });
            if overlaps {
                return Err(BackendError::InvalidCapability(
                    "host region overlaps an already registered CUDA host mapping",
                ));
            }
            let reg = CudaRegisteredRegion::register_range(
                Arc::clone(&self.live.ctx),
                addr,
                byte_len,
                region,
            )?;
            let ptr = reg.device_ptr();
            self.live.registered_regions.push(reg);
            Ok(ptr)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = region;
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    fn host_slice(&self, buf: HostBuffer) -> Result<&[u8], BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let (_, alloc) = self
                .live
                .user_host_buffers
                .iter()
                .find(|(h, _)| *h == buf)
                .ok_or(BackendError::InvalidCapability(
                    "host_slice called with unknown CUDA HostBuffer",
                ))?;
            self.live.stream.synchronize()?;
            // SAFETY: `self.live.stream.synchronize()` completed any in-flight device accesses,
            // and `&self` prevents concurrent launches or frees while `&[u8]` is borrowed.
            Ok(unsafe { alloc.as_slice() })
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = buf;
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    fn host_slice_mut(&mut self, buf: HostBuffer) -> Result<&mut [u8], BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live.stream.synchronize()?;
            let (_, alloc) = self
                .live
                .user_host_buffers
                .iter_mut()
                .find(|(h, _)| *h == buf)
                .ok_or(BackendError::InvalidCapability(
                    "host_slice_mut called with unknown CUDA HostBuffer",
                ))?;
            // SAFETY: `self.live.stream.synchronize()` completed any in-flight device accesses,
            // and `&mut self` grants exclusive access while `&mut [u8]` is borrowed.
            Ok(unsafe { alloc.as_mut_slice() })
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = buf;
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    fn free_device(&mut self, ptr: DevicePtr) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let pos = (!ptr.is_read_only())
                .then(|| {
                    self.live
                        .user_device_buffers
                        .iter()
                        .position(|b| b.device_ptr() == ptr.raw() && b.byte_len() == ptr.byte_len())
                })
                .flatten()
                .ok_or(BackendError::InvalidCapability(
                    "free_device called with unknown, read-only, or sub-sliced CUDA DevicePtr",
                ))?;
            self.live.stream.synchronize()?;
            let removed = self.live.user_device_buffers.swap_remove(pos);
            self.live.vram_allocated_bytes = self
                .live
                .vram_allocated_bytes
                .saturating_sub(removed.byte_len() as u64);
            Ok(())
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = ptr;
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    fn free_host(&mut self, buf: HostBuffer) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let pos = self
                .live
                .user_host_buffers
                .iter()
                .position(|(h, _)| *h == buf)
                .ok_or(BackendError::InvalidCapability(
                    "free_host called with unknown CUDA HostBuffer",
                ))?;
            self.live.stream.synchronize()?;
            let _ = self.live.user_host_buffers.swap_remove(pos);
            Ok(())
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = buf;
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    fn unregister_host(&mut self, ptr: DevicePtr) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let pos = self
                .live
                .registered_regions
                .iter()
                .position(|r| r.device_ptr() == ptr)
                .ok_or(BackendError::InvalidCapability(
                    "unregister_host called with unknown CUDA registered DevicePtr",
                ))?;
            self.live.stream.synchronize()?;
            let _ = self.live.registered_regions.swap_remove(pos);
            Ok(())
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = ptr;
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }
}

impl Launch for CudaBackend {
    fn load_module(&mut self, module: &CompiledModule) -> Result<ModuleHandle, BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let kernels = ptx_abi::parse_ptx_kernels(module.as_bytes())?;
            let loaded = CudaModule::from_compiled(Arc::clone(&self.live.ctx), module)?;
            let idx = self.live.user_modules.len();
            self.live.user_modules.push(LoadedCudaModule {
                raw: loaded,
                kernels,
            });
            Ok(ModuleHandle::new(idx))
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = module;
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    fn function(&mut self, module: ModuleHandle, name: &CStr) -> Result<FnHandle, BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let name_str = name.to_str().map_err(|_| {
                BackendError::InvalidCapability("CUDA kernel symbol name must be valid UTF-8")
            })?;
            let loaded_mod = self
                .live
                .user_modules
                .get(module.index())
                .ok_or(BackendError::InvalidCapability("invalid CUDA ModuleHandle"))?;
            let param_kinds =
                loaded_mod
                    .kernels
                    .get(name_str)
                    .ok_or(BackendError::InvalidCapability(
                        "CUDA kernel symbol missing from PTX metadata",
                    ))?;
            let raw_fn = loaded_mod.raw.get_function(name)?;
            // SAFETY: `raw_fn` was just resolved from `loaded_mod.raw` and remains live for `self`.
            let param_layout = unsafe { loaded_mod.raw.query_function_params(raw_fn)? };
            if param_layout.len() != param_kinds.len() {
                return Err(BackendError::InvalidCapability(
                    "CUDA driver parameter count disagrees with PTX `.entry` declaration",
                ));
            }
            let param_specs = param_layout
                .into_iter()
                .zip(param_kinds.iter().copied())
                .map(|((offset, size), kind)| ptx_abi::CudaParamSpec::new(offset, size, kind))
                .collect::<Result<Vec<_>, _>>()?;
            let idx = self.live.user_functions.len();
            self.live.user_functions.push(ResolvedCudaFunction {
                module_index: module.index(),
                raw: raw_fn,
                param_specs,
            });
            Ok(FnHandle::new(idx))
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (module, name);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    fn launch(
        &mut self,
        func: FnHandle,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        args: &[KernelArg],
        stream: StreamHandle,
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            if stream != StreamHandle::DEFAULT {
                return Err(BackendError::InvalidCapability("unknown CUDA StreamHandle"));
            }
            for &arg in args {
                if let KernelArg::DevPtr(p) = arg {
                    self.validate_live_device_range(p)?;
                }
            }
            let resolved = self
                .live
                .user_functions
                .get(func.index())
                .ok_or(BackendError::InvalidCapability("invalid CUDA FnHandle"))?;
            let mod_idx = resolved.module_index;
            let raw_fn = resolved.raw;
            let mut packed = ptx_abi::pack_cuda_kernel_args(args, &resolved.param_specs)?;
            let loaded_mod =
                self.live
                    .user_modules
                    .get(mod_idx)
                    .ok_or(BackendError::InvalidCapability(
                        "CUDA module handle out of bounds",
                    ))?;
            // SAFETY: `raw_fn` belongs to live `loaded_mod.raw`, `packed` matches its
            // `cuFuncGetParamInfo` + PTX pointer/access ABI, and every pointer parameter in `args`
            // was required to be a `DevPtr` (or `NullDevPtr`) validated against live allocations
            // with read-only regions barred from writable pointer slots.
            unsafe {
                loaded_mod.raw.launch_3d_packed(
                    raw_fn,
                    grid,
                    block,
                    shared_bytes,
                    &self.live.stream,
                    &mut packed,
                )
            }
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (func, grid, block, shared_bytes, args, stream);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    fn synchronize(&self, stream: StreamHandle) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            if stream != StreamHandle::DEFAULT {
                return Err(BackendError::InvalidCapability("unknown CUDA StreamHandle"));
            }
            self.live.stream.synchronize()
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = stream;
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }
}

impl DigestHook for CudaBackend {
    fn readback_digest(&self, ptr: DevicePtr, bytes: usize) -> Result<u64, BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            if bytes > ptr.byte_len() {
                return Err(BackendError::BufferBoundsExceeded {
                    buffer_len: ptr.byte_len(),
                    offset: 0,
                    len: bytes,
                });
            }
            self.validate_live_device_range(ptr)?;
            if bytes == 0 {
                self.live.stream.synchronize()?;
                return Ok(FORK_FNV_BASIS);
            }
            let mut host_buf = vec![0u8; bytes];
            // SAFETY: `ptr` was validated against live allocations in `self`, and `bytes <= ptr.byte_len()`.
            unsafe {
                self.live
                    .ctx
                    .readback_bytes(ptr.raw(), &mut host_buf, &self.live.stream)?;
            }
            Ok(fork_fnv1a64_bytes(&host_buf))
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (ptr, bytes);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }
}

impl DeviceTransfer for CudaBackend {
    fn copy_host_to_device(&mut self, dst: DevicePtr, src: &[u8]) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            if dst.is_read_only() {
                return Err(BackendError::InvalidCapability(
                    "CUDA copy_host_to_device refuses read-only DevicePtr",
                ));
            }
            if src.len() > dst.byte_len() {
                return Err(BackendError::BufferBoundsExceeded {
                    buffer_len: dst.byte_len(),
                    offset: 0,
                    len: src.len(),
                });
            }
            self.validate_live_device_range(dst)?;
            // SAFETY: `dst` was validated as live and writable in `self`, and `src.len() <= dst.byte_len()`.
            unsafe { self.live.ctx.write_bytes(dst.raw(), src, &self.live.stream) }
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (dst, src);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    fn copy_device_to_host(&self, src: DevicePtr, dst: &mut [u8]) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            if dst.len() > src.byte_len() {
                return Err(BackendError::BufferBoundsExceeded {
                    buffer_len: src.byte_len(),
                    offset: 0,
                    len: dst.len(),
                });
            }
            self.validate_live_device_range(src)?;
            // SAFETY: `src` was validated as live in `self`, and `dst.len() <= src.byte_len()`.
            unsafe {
                self.live
                    .ctx
                    .readback_bytes(src.raw(), dst, &self.live.stream)
            }
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (src, dst);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    fn copy_device_to_device(
        &mut self,
        dst: DevicePtr,
        src: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            if stream != StreamHandle::DEFAULT {
                return Err(BackendError::InvalidCapability("unknown CUDA StreamHandle"));
            }
            if dst.is_read_only() {
                return Err(BackendError::InvalidCapability(
                    "CUDA copy_device_to_device refuses read-only destination DevicePtr",
                ));
            }
            if bytes > dst.byte_len() {
                return Err(BackendError::BufferBoundsExceeded {
                    buffer_len: dst.byte_len(),
                    offset: 0,
                    len: bytes,
                });
            }
            if bytes > src.byte_len() {
                return Err(BackendError::BufferBoundsExceeded {
                    buffer_len: src.byte_len(),
                    offset: 0,
                    len: bytes,
                });
            }
            let bytes_u64 = u64::try_from(bytes)
                .map_err(|_| BackendError::InvalidCapability("CUDA D2D copy length overflow"))?;
            let src_end =
                src.raw()
                    .checked_add(bytes_u64)
                    .ok_or(BackendError::InvalidCapability(
                        "CUDA D2D src range overflow",
                    ))?;
            let dst_end =
                dst.raw()
                    .checked_add(bytes_u64)
                    .ok_or(BackendError::InvalidCapability(
                        "CUDA D2D dst range overflow",
                    ))?;
            if bytes > 0 && src.raw() < dst_end && dst.raw() < src_end {
                return Err(BackendError::InvalidCapability(
                    "CUDA copy_device_to_device refuses overlapping ranges",
                ));
            }
            self.validate_live_device_range(src)?;
            self.validate_live_device_range(dst)?;
            // SAFETY: both ranges are validated as live and non-overlapping, and `dst` is writable.
            unsafe {
                self.live
                    .ctx
                    .copy_d2d_async(dst.raw(), src.raw(), bytes, &self.live.stream)
            }
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (dst, src, bytes, stream);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    fn zero_device(&mut self, dst: DevicePtr, stream: StreamHandle) -> Result<(), BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            if stream != StreamHandle::DEFAULT {
                return Err(BackendError::InvalidCapability("unknown CUDA StreamHandle"));
            }
            if dst.is_read_only() {
                return Err(BackendError::InvalidCapability(
                    "CUDA zero_device refuses read-only DevicePtr",
                ));
            }
            self.validate_live_device_range(dst)?;
            // SAFETY: `dst` was validated as live and writable in `self`.
            unsafe {
                self.live
                    .ctx
                    .zero_bytes_async(dst.raw(), dst.byte_len(), &self.live.stream)
            }
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (dst, stream);
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }
}

impl GpuDeviceBackend for CudaBackend {
    fn target(&self) -> &dyn DeviceTarget {
        self.profile.target()
    }

    fn capabilities(&self) -> &DeviceCapabilities {
        self.profile.capabilities()
    }

    fn compiler(&self) -> &dyn DeviceCodeCompiler {
        static COMPILER: NvrtcCompiler = NvrtcCompiler;
        &COMPILER
    }

    fn kernel_prelude(&self) -> &'static str {
        CUDA_PRELUDE
    }

    fn multiprocessor_count(&self) -> u32 {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.live.ctx.multiprocessor_count()
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            0
        }
    }

    fn upload_readonly_weight(&mut self, bytes: &[u8]) -> Result<DevicePtr, BackendError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let ptr = self.alloc_device(bytes.len())?;
            if let Err(err) = self.copy_host_to_device(ptr, bytes) {
                let _ = self.free_device(ptr);
                return Err(err);
            }
            DevicePtr::new_read_only(ptr.raw(), ptr.byte_len())
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = bytes;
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
        use fwe_core::backend::DeviceTarget;

        let profile = CudaDeviceProfile::discrete_ampere_6gb()?;
        assert_eq!(profile.capabilities().device(), DeviceKind::Cuda);
        assert_eq!(
            profile.capabilities().memory_topology(),
            MemoryTopology::Discrete
        );
        assert_eq!(profile.compute_capability(), (8, 6));
        assert_eq!(profile.target().id(), "compute_86");
        assert_eq!(profile.target().lane_width(), 32);
        assert!(!profile.target().unified_memory());
        assert_eq!(
            profile.capabilities().supported_formats(),
            &[WeightFormat::GpuWarpIq4Xs]
        );
        assert_eq!(
            profile.capabilities().supported_quants(),
            &CUDA_SUPPORTED_QUANTS
        );
        assert!(profile.capabilities().supports_quant(QuantType::Q5K));
        assert!(profile.capabilities().supports_quant(QuantType::Iq4Xs));
        assert!(profile.capabilities().supports_quant(QuantType::Iq3S));
        assert!(profile.capabilities().supports_quant(QuantType::Iq3Xxs));
        assert!(profile.capabilities().supports_quant(QuantType::Q2K));
        assert!(!profile.capabilities().supports_quant(QuantType::Q3K));
        assert!(!profile.capabilities().supports_quant(QuantType::Iq2Xs));
        Ok(())
    }

    #[test]
    fn pack_kernel_args_enforces_abi_layout_and_zeroes_alignment_padding()
    -> Result<(), BackendError> {
        use crate::ptx_abi::{CudaParamKind, CudaParamSpec, pack_cuda_kernel_args};

        let rw_ptr = DevicePtr::new(0x1234_5678_9abc_def0, 64)?;
        let ro_ptr = DevicePtr::new_read_only(0x1234_5678_9abc_def0, 64)?;
        let args = [KernelArg::U32(0x1122_3344), KernelArg::DevPtr(rw_ptr)];
        let specs = [
            CudaParamSpec::new(0, 4, CudaParamKind::Scalar)?,
            CudaParamSpec::new(8, 8, CudaParamKind::Pointer { writable: true })?,
        ];

        let packed = pack_cuda_kernel_args(&args, &specs)?;
        assert_eq!(packed.len(), 16);
        assert_eq!(&packed[0..4], &0x1122_3344u32.to_ne_bytes());
        assert_eq!(&packed[4..8], &[0, 0, 0, 0]);
        assert_eq!(&packed[8..16], &0x1234_5678_9abc_def0u64.to_ne_bytes());

        // Read-only `DevicePtr` or `KernelArg::U64` passed to a writable pointer slot is rejected.
        assert!(
            pack_cuda_kernel_args(&[KernelArg::U32(1), KernelArg::DevPtr(ro_ptr)], &specs).is_err()
        );
        assert!(
            pack_cuda_kernel_args(&[KernelArg::U32(1), KernelArg::U64(ro_ptr.raw())], &specs)
                .is_err()
        );

        // Wrong count, wrong scalar width, or >8-byte aggregate parameter must all be rejected.
        assert!(pack_cuda_kernel_args(&args[..1], &specs).is_err());
        let bad_width = [
            CudaParamSpec::new(0, 8, CudaParamKind::Scalar)?,
            CudaParamSpec::new(8, 8, CudaParamKind::Pointer { writable: false })?,
        ];
        assert!(pack_cuda_kernel_args(&args, &bad_width).is_err());
        let agg = [CudaParamSpec::new(0, 16, CudaParamKind::Aggregate)?];
        assert!(pack_cuda_kernel_args(&[KernelArg::U64(1)], &agg).is_err());
        Ok(())
    }

    #[test]
    fn classify_cuda_memory_topology_distinguishes_integrated_two_tier_numa_and_discrete() {
        assert_eq!(
            classify_cuda_memory_topology(true, false, false),
            MemoryTopology::UnifiedFlat
        );
        assert_eq!(
            classify_cuda_memory_topology(true, true, true),
            MemoryTopology::UnifiedFlat
        );
        assert_eq!(
            classify_cuda_memory_topology(false, true, true),
            MemoryTopology::TwoTierNuma
        );
        // PCIe discrete GPU with HMM (`pageable_access` without hardware host page-table sharing)
        // remains `Discrete`.
        assert_eq!(
            classify_cuda_memory_topology(false, true, false),
            MemoryTopology::Discrete
        );
        assert_eq!(
            classify_cuda_memory_topology(false, false, false),
            MemoryTopology::Discrete
        );
    }

    #[test]
    fn registered_range_matches_enforces_read_only_and_bounds() -> Result<(), BackendError> {
        let reg = DevicePtr::new_read_only(0x7000_0000, 128)?;
        assert!(registered_range_matches(reg, reg));
        assert!(registered_range_matches(reg, reg.slice(16, 48)?));

        // A writable `DevicePtr` forged over a read-only registered region must be rejected.
        let forged_writable = DevicePtr::new(0x7000_0000, 128)?;
        assert!(!registered_range_matches(reg, forged_writable));
        let forged_sub = DevicePtr::new(0x7000_0010, 48)?;
        assert!(!registered_range_matches(reg, forged_sub));

        // Out-of-bounds and wrapping read-only ranges must also be rejected.
        let past_end = DevicePtr::new_read_only(0x7000_0000, 129)?;
        assert!(!registered_range_matches(reg, past_end));
        let shifted = DevicePtr::new_read_only(0x7000_0060, 48)?;
        assert!(!registered_range_matches(reg, shifted));
        let before_start = DevicePtr::new_read_only(0x6fff_fff0, 32)?;
        assert!(!registered_range_matches(reg, before_start));
        assert!(DevicePtr::new_read_only(u64::MAX - 7, 16).is_err());
        assert!(!range_contains(u64::MAX - 7, 16, u64::MAX - 7, u64::MAX));
        Ok(())
    }

    #[test]
    fn hc_mix_staging_dims_cover_full_chunk_and_alignment() {
        // Canonical Qwen4-35B-A3B HC geometry at MAX_BATCH_COLUMNS = 32.
        let dims = CudaBackend::hc_mix_staging_dims(8192, 4, 256, 32);
        assert_eq!(dims, Some((32_768, 16_920)));
        // Decode-only k=1 still covers `upload_matrix` dims (`hc_dim = 8192`).
        assert_eq!(
            CudaBackend::hc_mix_staging_dims(8192, 4, 256, 1),
            Some((8192, 8192))
        );
        // `verify-cuda-state` geometry at k=10 fits comfortably inside (256, 256).
        let small = CudaBackend::hc_mix_staging_dims(64, 4, 32, 10);
        assert_eq!(small, Some((80, 161)));
        // Small geometry at k=1 clamps up to `hc_dim` for `upload_matrix` while padding Region B.
        let unaligned = CudaBackend::hc_mix_staging_dims(32, 2, 8, 1);
        assert_eq!(unaligned, Some((32, 32)));
        // Large `low_rank` > `hc_dim` clamps both `max_in_dim` (for `up`) and `max_out_dim` (for `down_inject`).
        let wide_lr = CudaBackend::hc_mix_staging_dims(32, 2, 128, 1);
        assert_eq!(wide_lr, Some((128, 130)));
        // Invalid geometries return None.
        assert_eq!(CudaBackend::hc_mix_staging_dims(8192, 1, 256, 32), None);
        assert_eq!(CudaBackend::hc_mix_staging_dims(8193, 4, 256, 32), None);
        assert_eq!(CudaBackend::hc_mix_staging_dims(8192, 4, 0, 32), None);
        assert_eq!(CudaBackend::hc_mix_staging_dims(8192, 4, 256, 0), None);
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

#[cfg(all(test, feature = "cuda-device-tests", target_os = "linux"))]
mod device_tests {
    use std::sync::Mutex;

    use fwe_backend_gpu_kernels::{
        CUDA_PRELUDE, DEVICE_PROBE_INPUTS, DEVICE_PROBE_UNIT, GLM_MMVQ_UNIT, REQUIRED_WARP_LANES,
    };
    use fwe_core::backend::{CompileOptions, DeviceCodeCompiler, DeviceTarget};
    use fwe_core::ggml_quant::{IQ2XS_GRID, IQ3XXS_GRID, write_block_scale_headers};
    use fwe_core::ieee_lane32::{
        IeeeDotWeight, Q8_1_BLOCK_BYTES, Q81Block, q8_1_row_bytes, quantize_q8_1_row,
        vec_dot_ieee_lane32,
    };
    use fwe_core::quant::QuantError;

    use super::*;
    use crate::nvrtc::NvrtcCompiler;

    /// Serializes live CUDA device tests on device 0.
    static DEVICE_TEST_LOCK: Mutex<()> = Mutex::new(());

    const TEST_VRAM_BUDGET_BYTES: u64 = 256 * 1024 * 1024;
    const TEST_MAX_STAGING_DIM: usize = 4096;

    #[test]
    fn device_probe_matches_ieee_lane32_contract() -> Result<(), Box<dyn std::error::Error>> {
        let _lock = DEVICE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut cuda = CudaBackend::initialize_with_limits(
            0,
            TEST_VRAM_BUDGET_BYTES,
            TEST_MAX_STAGING_DIM,
            TEST_MAX_STAGING_DIM,
        )?;

        let opts = CompileOptions::ieee_lane32().with_prelude(CUDA_PRELUDE);
        let compiled = NvrtcCompiler.compile(&DEVICE_PROBE_UNIT, cuda.target().id(), &opts)?;
        let module = cuda.load_module(&compiled)?;
        let raw_mad_fn = cuda.function(module, c"fwe_device_probe_raw_mad")?;
        let probe_fn = cuda.function(module, c"fwe_device_probe")?;

        let in_host = cuda.alloc_host(32, HostKind::Mapped)?;
        let out_host = cuda.alloc_host(32, HostKind::Mapped)?;
        let in_ptr = in_host
            .mapped_device_ptr()
            .ok_or(BackendError::InvalidCapability(
                "Mapped CUDA host buffer must provide a DevicePtr",
            ))?;
        let out_ptr = out_host
            .mapped_device_ptr()
            .ok_or(BackendError::InvalidCapability(
                "Mapped CUDA host buffer must provide a DevicePtr",
            ))?;

        let in_bytes: Vec<u8> = DEVICE_PROBE_INPUTS
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        cuda.host_slice_mut(in_host)?.copy_from_slice(&in_bytes);
        cuda.host_slice_mut(out_host)?.fill(0);

        let args = [KernelArg::DevPtr(in_ptr), KernelArg::DevPtr(out_ptr)];
        cuda.launch(
            raw_mad_fn,
            [1, 1, 1],
            [32, 1, 1],
            0,
            &args,
            StreamHandle::DEFAULT,
        )?;
        cuda.launch(
            probe_fn,
            [1, 1, 1],
            [32, 1, 1],
            0,
            &args,
            StreamHandle::DEFAULT,
        )?;
        cuda.synchronize(StreamHandle::DEFAULT)?;

        let readback = cuda.host_slice(out_host)?;
        let words: Vec<u32> = readback
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        assert_eq!(words.len(), 8);

        let a = f32::from_bits(DEVICE_PROBE_INPUTS[0]);
        let b = f32::from_bits(DEVICE_PROBE_INPUTS[1]);
        let c = f32::from_bits(DEVICE_PROBE_INPUTS[2]);
        let sub_in = f32::from_bits(DEVICE_PROBE_INPUTS[3]);
        let min_sub = f32::from_bits(DEVICE_PROBE_INPUTS[4]);
        let dot = DEVICE_PROBE_INPUTS[5]
            .to_le_bytes()
            .into_iter()
            .zip(DEVICE_PROBE_INPUTS[6].to_le_bytes())
            .map(|(x, y)| i32::from(x as i8) * i32::from(y as i8))
            .sum::<i32>()
            + (DEVICE_PROBE_INPUTS[7] as i32);

        assert_eq!(
            words[0],
            (a * b + c).to_bits(),
            "raw multiply-add contracted"
        );
        assert_eq!(
            words[1],
            (a * b + c).to_bits(),
            "guarded multiply-add contracted"
        );
        assert_eq!(
            words[2],
            a.mul_add(b, c).to_bits(),
            "explicit fma did not fuse"
        );
        assert_eq!(words[3], (sub_in * 0.5).to_bits(), "subnormal half flushed");
        assert_eq!(words[4], (min_sub * 1.0).to_bits(), "min subnormal flushed");
        assert_eq!(
            words[5],
            (min_sub + min_sub).to_bits(),
            "subnormal sum flushed"
        );
        assert_eq!(words[6], dot as u32, "fwe_dp4a signed 4-byte dot mismatch");
        assert_eq!(words[7], REQUIRED_WARP_LANES, "warp lane count mismatch");

        cuda.free_host(out_host)?;
        cuda.free_host(in_host)?;
        Ok(())
    }

    #[test]
    fn glm_mmvq_quantize_and_gemv_rows_match_ieee_lane32_bits_across_k_and_batch()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = DEVICE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut cuda = CudaBackend::initialize_with_limits(
            0,
            TEST_VRAM_BUDGET_BYTES,
            TEST_MAX_STAGING_DIM,
            TEST_MAX_STAGING_DIM,
        )?;

        let opts = CompileOptions::ieee_lane32().with_prelude(CUDA_PRELUDE);
        let compiled = NvrtcCompiler.compile(&GLM_MMVQ_UNIT, cuda.target().id(), &opts)?;
        let module = cuda.load_module(&compiled)?;
        let quantize_fn = cuda.function(module, c"fwe_glm_quantize_q8_1")?;
        let q8_0_fn = cuda.function(module, c"fwe_glm_gemv_q8_0_k_col")?;
        let q4_k_fn = cuda.function(module, c"fwe_glm_gemv_q4_k_k_col")?;
        let q5_k_fn = cuda.function(module, c"fwe_glm_gemv_q5_k_k_col")?;
        let q6_k_fn = cuda.function(module, c"fwe_glm_gemv_q6_k_k_col")?;
        let q2_k_fn = cuda.function(module, c"fwe_glm_gemv_q2_k_k_col")?;
        let q3_k_fn = cuda.function(module, c"fwe_glm_gemv_q3_k_k_col")?;
        let iq2_xs_fn = cuda.function(module, c"fwe_glm_gemv_iq2_xs_k_col")?;
        let iq3_xxs_fn = cuda.function(module, c"fwe_glm_gemv_iq3_xxs_k_col")?;
        let iq4_xs_fn = cuda.function(module, c"fwe_glm_gemv_iq4_xs_k_col")?;

        const IN_DIM: usize = 512;
        const OUT_DIM: usize = 7;
        const MAX_K: usize = 8;
        const ROWS_PER_BLOCK: u32 = 4;
        let cases: [(IeeeDotWeight, FnHandle); 9] = [
            (IeeeDotWeight::Q8_0, q8_0_fn),
            (IeeeDotWeight::Q4K, q4_k_fn),
            (IeeeDotWeight::Q5K, q5_k_fn),
            (IeeeDotWeight::Q6K, q6_k_fn),
            (IeeeDotWeight::Q2K, q2_k_fn),
            (IeeeDotWeight::Q3K, q3_k_fn),
            (IeeeDotWeight::Iq2Xs, iq2_xs_fn),
            (IeeeDotWeight::Iq3Xxs, iq3_xxs_fn),
            (IeeeDotWeight::Iq4Xs, iq4_xs_fn),
        ];

        let mut acts = vec![0.0_f32; MAX_K * IN_DIM];
        for c in 0..MAX_K {
            for i in 0..IN_DIM {
                acts[c * IN_DIM + i] = (((i + c * 29) as f32) * 0.037).sin() * 0.5;
            }
        }
        // Exercise the subnormal `2^24` prescale path on block 0 of column 0.
        let min_norm = f32::from_bits(0x0080_0000);
        acts[0..32].fill(0.0);
        acts[0] = min_norm;
        acts[1] = -0.5_f32 * min_norm;
        acts[2] = 0.25_f32 * min_norm;
        acts[3] = f32::from_bits(0x0000_0001);

        let y_row_bytes = q8_1_row_bytes(IN_DIM)?;
        let mut expected_q8_1 = vec![0_u8; MAX_K * y_row_bytes];
        for c in 0..MAX_K {
            quantize_q8_1_row(
                &acts[c * IN_DIM..(c + 1) * IN_DIM],
                &mut expected_q8_1[c * y_row_bytes..(c + 1) * y_row_bytes],
            )?;
        }

        let x_bytes: Vec<u8> = acts.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_host = cuda.alloc_host(x_bytes.len(), HostKind::Mapped)?;
        cuda.host_slice_mut(x_host)?.copy_from_slice(&x_bytes);
        let x_ptr = x_host
            .mapped_device_ptr()
            .ok_or(BackendError::InvalidCapability(
                "Mapped CUDA host buffer must provide a DevicePtr",
            ))?;
        let y_host = cuda.alloc_host(expected_q8_1.len(), HostKind::Mapped)?;
        let y_ptr = y_host
            .mapped_device_ptr()
            .ok_or(BackendError::InvalidCapability(
                "Mapped CUDA host buffer must provide a DevicePtr",
            ))?;

        let nb = (IN_DIM / 32) as u32;
        for &k in &[1_usize, 3, MAX_K] {
            cuda.host_slice_mut(y_host)?.fill(0xa5);
            cuda.launch(
                quantize_fn,
                [(nb * (k as u32)).div_ceil(ROWS_PER_BLOCK), 1, 1],
                [32, ROWS_PER_BLOCK, 1],
                0,
                &[
                    KernelArg::DevPtr(x_ptr),
                    KernelArg::DevPtr(y_ptr),
                    KernelArg::U32(IN_DIM as u32),
                    KernelArg::U32(k as u32),
                ],
                StreamHandle::DEFAULT,
            )?;
            cuda.synchronize(StreamHandle::DEFAULT)?;
            assert_eq!(
                &cuda.host_slice(y_host)?[..k * y_row_bytes],
                &expected_q8_1[..k * y_row_bytes],
                "fwe_glm_quantize_q8_1 differed from quantize_q8_1_row at k={k}"
            );
        }

        // Verify non-finite and binary16-overflow blocks emit deterministic 0x7e00 headers.
        let mut nf_acts = vec![1.0_f32; 96];
        nf_acts[19] = f32::NAN;
        nf_acts[32 + 7] = f32::INFINITY;
        nf_acts[64 + 3] = 1.0e8_f32;
        let nf_in_bytes: Vec<u8> = nf_acts.iter().flat_map(|v| v.to_le_bytes()).collect();
        let nf_in_host = cuda.alloc_host(nf_in_bytes.len(), HostKind::Mapped)?;
        cuda.host_slice_mut(nf_in_host)?
            .copy_from_slice(&nf_in_bytes);
        let nf_in_ptr = nf_in_host
            .mapped_device_ptr()
            .ok_or(BackendError::InvalidCapability(
                "Mapped CUDA host buffer must provide a DevicePtr",
            ))?;
        let nf_out_host = cuda.alloc_host(3 * Q8_1_BLOCK_BYTES, HostKind::Mapped)?;
        cuda.host_slice_mut(nf_out_host)?.fill(0xa5);
        let nf_out_ptr = nf_out_host
            .mapped_device_ptr()
            .ok_or(BackendError::InvalidCapability(
                "Mapped CUDA host buffer must provide a DevicePtr",
            ))?;
        cuda.launch(
            quantize_fn,
            [1, 1, 1],
            [32, 4, 1],
            0,
            &[
                KernelArg::DevPtr(nf_in_ptr),
                KernelArg::DevPtr(nf_out_ptr),
                KernelArg::U32(96),
                KernelArg::U32(1),
            ],
            StreamHandle::DEFAULT,
        )?;
        cuda.synchronize(StreamHandle::DEFAULT)?;
        for blk in cuda
            .host_slice(nf_out_host)?
            .as_chunks::<Q8_1_BLOCK_BYTES>()
            .0
        {
            assert_eq!(&blk[0..4], &[0x00, 0x7e, 0x00, 0x7e]);
            assert_eq!(&blk[4..Q8_1_BLOCK_BYTES], &[0_u8; 32]);
            assert_eq!(Q81Block::from_array(blk), Err(QuantError::NonFiniteInput));
        }
        cuda.free_host(nf_out_host)?;
        cuda.free_host(nf_in_host)?;

        let iq2_grid_bytes: Vec<u8> = IQ2XS_GRID.iter().flat_map(|v| v.to_le_bytes()).collect();
        let iq3_grid_bytes: Vec<u8> = IQ3XXS_GRID.iter().flat_map(|v| v.to_le_bytes()).collect();
        let iq2_grid_host = cuda.alloc_host(iq2_grid_bytes.len(), HostKind::Mapped)?;
        cuda.host_slice_mut(iq2_grid_host)?
            .copy_from_slice(&iq2_grid_bytes);
        let iq2_grid_ptr =
            iq2_grid_host
                .mapped_device_ptr()
                .ok_or(BackendError::InvalidCapability(
                    "Mapped CUDA host buffer must provide a DevicePtr",
                ))?;
        let iq3_grid_host = cuda.alloc_host(iq3_grid_bytes.len(), HostKind::Mapped)?;
        cuda.host_slice_mut(iq3_grid_host)?
            .copy_from_slice(&iq3_grid_bytes);
        let iq3_grid_ptr =
            iq3_grid_host
                .mapped_device_ptr()
                .ok_or(BackendError::InvalidCapability(
                    "Mapped CUDA host buffer must provide a DevicePtr",
                ))?;
        let out_host = cuda.alloc_host(MAX_K * OUT_DIM * 4, HostKind::Mapped)?;
        let out_ptr = out_host
            .mapped_device_ptr()
            .ok_or(BackendError::InvalidCapability(
                "Mapped CUDA host buffer must provide a DevicePtr",
            ))?;

        for (weight, func) in cases {
            let qtype = weight.quant_type();
            let row_bytes = qtype.row_bytes(IN_DIM)?;
            let mut raw = vec![0_u8; OUT_DIM * row_bytes];
            for r in 0..OUT_DIM {
                let row = &mut raw[r * row_bytes..(r + 1) * row_bytes];
                for (idx, b) in row.iter_mut().enumerate() {
                    *b = ((r * 19 + idx * 37 + 7) & 0xff) as u8;
                }
                let scale_f16: u16 = match r % 3 {
                    0 => 0x2c00,
                    1 => 0xac00,
                    _ => 0x0001,
                };
                for sb in row.chunks_exact_mut(qtype.block_bytes()) {
                    write_block_scale_headers(qtype, sb, scale_f16, 0x2800);
                }
            }
            let w_host = cuda.alloc_host(raw.len(), HostKind::Mapped)?;
            cuda.host_slice_mut(w_host)?.copy_from_slice(&raw);
            let w_ptr = w_host
                .mapped_device_ptr()
                .ok_or(BackendError::InvalidCapability(
                    "Mapped CUDA host buffer must provide a DevicePtr",
                ))?;

            let mut single_row_out = [0_u32; OUT_DIM];
            // The runtime launches 1, 2 or 4 rows per block depending on `out_dim`.
            let launches = [1_usize, 3, MAX_K]
                .into_iter()
                .flat_map(|k| [1_u32, 2, ROWS_PER_BLOCK].map(move |rpb| (k, rpb)));
            for (k_idx, (k, rows_per_block)) in launches.enumerate() {
                let out_bytes = k * OUT_DIM * 4;
                let mut args = vec![
                    KernelArg::DevPtr(w_ptr),
                    KernelArg::DevPtr(y_ptr),
                    KernelArg::DevPtr(out_ptr),
                    KernelArg::U32(IN_DIM as u32),
                    KernelArg::U32(OUT_DIM as u32),
                    KernelArg::U32(k as u32),
                ];
                if weight == IeeeDotWeight::Iq2Xs {
                    args.insert(1, KernelArg::DevPtr(iq2_grid_ptr));
                } else if weight == IeeeDotWeight::Iq3Xxs {
                    args.insert(1, KernelArg::DevPtr(iq3_grid_ptr));
                }
                cuda.launch(
                    func,
                    [(OUT_DIM as u32).div_ceil(rows_per_block), 1, 1],
                    [32, rows_per_block, 1],
                    0,
                    &args,
                    StreamHandle::DEFAULT,
                )?;
                cuda.synchronize(StreamHandle::DEFAULT)?;
                let got: Vec<f32> = cuda.host_slice(out_host)?[..out_bytes]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|w| f32::from_le_bytes(*w))
                    .collect();

                for c in 0..k {
                    let y_col = &expected_q8_1[c * y_row_bytes..(c + 1) * y_row_bytes];
                    for r in 0..OUT_DIM {
                        let row_slice = &raw[r * row_bytes..(r + 1) * row_bytes];
                        let expected = vec_dot_ieee_lane32(weight, row_slice, y_col)?;
                        let got_bits = got[c * OUT_DIM + r].to_bits();
                        assert_eq!(
                            got_bits,
                            expected.to_bits(),
                            "{qtype:?} k={k} column {c} row {r}: CUDA device bits differ from IeeeLane32"
                        );
                        if c == 0 {
                            if k_idx == 0 {
                                single_row_out[r] = got_bits;
                            } else {
                                assert_eq!(
                                    got_bits, single_row_out[r],
                                    "{qtype:?} k={k} row {r}: batch composition changed the row bits"
                                );
                            }
                        }
                    }
                }
            }

            let mut swapped_differs = false;
            for r in 0..OUT_DIM {
                let row_slice = &raw[r * row_bytes..(r + 1) * row_bytes];
                let wrong = vec_dot_ieee_lane32(
                    weight,
                    row_slice,
                    &expected_q8_1[y_row_bytes..2 * y_row_bytes],
                )?;
                if wrong.to_bits() != single_row_out[r] {
                    swapped_differs = true;
                }
            }
            assert!(
                swapped_differs,
                "{qtype:?}: swapped-column reference matched everywhere; the gate cannot fail"
            );

            cuda.free_host(w_host)?;
        }

        cuda.free_host(out_host)?;
        cuda.free_host(iq3_grid_host)?;
        cuda.free_host(iq2_grid_host)?;
        cuda.free_host(y_host)?;
        cuda.free_host(x_host)?;
        Ok(())
    }

    #[test]
    fn glm_small_device_kernels_match_ieee_glm5_ops_bit_for_bit()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = DEVICE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut cuda = CudaBackend::initialize_with_limits(
            0,
            TEST_VRAM_BUDGET_BYTES,
            TEST_MAX_STAGING_DIM,
            TEST_MAX_STAGING_DIM,
        )?;
        let target_id = cuda.target().id().to_owned();
        fwe_backend_gpu_kernels::device_suite::verify_glm_small_device_kernels(
            &mut cuda,
            &NvrtcCompiler,
            &target_id,
            CUDA_PRELUDE,
            HostKind::Mapped,
        )?;
        assert!(cuda.live.user_host_buffers.is_empty());
        assert!(cuda.live.registered_regions.is_empty());
        Ok(())
    }

    #[test]
    fn glm_kda_device_kernels_match_ieee_kda_bit_for_bit() -> Result<(), Box<dyn std::error::Error>>
    {
        let _lock = DEVICE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut cuda = CudaBackend::initialize_with_limits(
            0,
            TEST_VRAM_BUDGET_BYTES,
            TEST_MAX_STAGING_DIM,
            TEST_MAX_STAGING_DIM,
        )?;
        let target_id = cuda.target().id().to_owned();
        fwe_backend_gpu_kernels::device_suite::verify_glm_kda_device_kernels(
            &mut cuda,
            &NvrtcCompiler,
            &target_id,
            CUDA_PRELUDE,
            HostKind::Mapped,
        )?;
        assert!(cuda.live.user_host_buffers.is_empty());
        assert!(cuda.live.registered_regions.is_empty());
        Ok(())
    }

    #[test]
    fn glm_mla_indexer_device_kernels_match_ieee_mla_indexer_bit_for_bit()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = DEVICE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut cuda = CudaBackend::initialize_with_limits(
            0,
            TEST_VRAM_BUDGET_BYTES,
            TEST_MAX_STAGING_DIM,
            TEST_MAX_STAGING_DIM,
        )?;
        let target_id = cuda.target().id().to_owned();
        fwe_backend_gpu_kernels::device_suite::verify_glm_mla_indexer_device_kernels(
            &mut cuda,
            &NvrtcCompiler,
            &target_id,
            CUDA_PRELUDE,
            HostKind::Mapped,
        )?;
        assert!(cuda.live.user_host_buffers.is_empty());
        assert!(cuda.live.registered_regions.is_empty());
        Ok(())
    }

    #[test]
    fn glm_moe_and_int8_tile_device_kernels_match_ieee_int8_tile_bit_for_bit()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = DEVICE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut cuda = CudaBackend::initialize_with_limits(
            0,
            TEST_VRAM_BUDGET_BYTES,
            TEST_MAX_STAGING_DIM,
            TEST_MAX_STAGING_DIM,
        )?;
        let target_id = cuda.target().id().to_owned();
        fwe_backend_gpu_kernels::device_suite::verify_glm_moe_and_int8_tile_device_kernels(
            &mut cuda,
            &NvrtcCompiler,
            &target_id,
            CUDA_PRELUDE,
            HostKind::Mapped,
        )?;
        assert!(cuda.live.user_host_buffers.is_empty());
        assert!(cuda.live.registered_regions.is_empty());
        Ok(())
    }
}
