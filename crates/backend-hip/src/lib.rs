//! Rust-first AMD ROCm HIP runtime facade, unified-APU memory arenas, and `hipRTC` compilation.
//!
//! Compiles with zero link-time ROCm dependency; when built on Linux with `--features hip`,
//! dynamically loads `libamdhip64.so.7` and `libhiprtc.so.7`, compiles the shared device `.cu`
//! units in `fwe-backend-gpu-kernels` with `HIP_PRELUDE` and `-ffp-contract=off` for the target
//! wave32 RDNA `gfx*` architecture, and implements `fwe_core::backend`'s hardware contracts.

#[forbid(unsafe_code)]
pub mod code_object;
#[forbid(unsafe_code)]
pub mod device_probe;
pub mod hiprtc;
#[forbid(unsafe_code)]
pub mod memory_plan;
#[cfg(all(feature = "hip", target_os = "linux"))]
mod raii;
#[cfg(all(feature = "hip", target_os = "linux"))]
mod sys;

use core::ffi::CStr;
#[cfg(all(feature = "hip", target_os = "linux"))]
use std::collections::HashMap;
#[cfg(all(feature = "hip", target_os = "linux"))]
use std::io::Read;
#[cfg(all(feature = "hip", target_os = "linux"))]
use std::sync::Arc;
#[cfg(all(feature = "hip", target_os = "linux"))]
use std::time::Instant;

use fwe_backend_gpu_kernels::HIP_PRELUDE;
#[cfg(all(feature = "hip", target_os = "linux"))]
use fwe_backend_gpu_kernels::{DEVICE_PROBE_ENTRY_POINTS, DEVICE_PROBE_UNIT};
#[cfg(all(feature = "hip", target_os = "linux"))]
use fwe_core::backend::CompileOptions;
use fwe_core::backend::{
    BackendError, CompiledModule, DeviceAllocator, DeviceCapabilities, DeviceCodeCompiler,
    DevicePtr, DeviceTarget, DeviceTransfer, DigestHook, FnHandle, GpuDeviceBackend, HostBuffer,
    HostKind, KernelArg, KernelUnit, Launch, MemoryTopology, ModuleHandle, SharedHostRegion,
    StreamHandle,
};
#[cfg(all(feature = "hip", target_os = "linux"))]
use fwe_core::digest::{FORK_FNV_BASIS, fork_fnv1a64_bytes};
use fwe_core::ggml_quant::QuantType;
use fwe_core::reference_order::ReferenceOrder;
use fwe_core::tensor::{DeviceKind, WeightFormat};

/// Compile-time floating-point reference order implemented by `fwe-backend-hip`.
pub const REFERENCE_ORDER: ReferenceOrder = ReferenceOrder::IeeeLane32;

#[cfg(all(feature = "hip", target_os = "linux"))]
use crate::code_object::{
    HipParamSpec, MAX_KERNARG_BYTES, pack_hip_kernel_args_into, parse_code_object_kernels,
};
use crate::hiprtc::{DEFAULT_HIP_SHARED_BYTES, GfxArch, HipTarget, HiprtcCompiler};
pub use crate::memory_plan::{DEFAULT_WEIGHT_ARENA_ALIGN, HipMemoryPlan};
#[cfg(all(feature = "hip", target_os = "linux"))]
use crate::memory_plan::{
    STREAM_BENCH_SEED, TTM_PAGES_LIMIT_SYSFS_PATH, WeightArenaLayout, classify_hip_memory_topology,
    fill_stream_pattern_bytes, parse_ttm_pages_limit_bytes, validate_non_overlapping_host_range,
};
#[cfg(any(test, all(feature = "hip", target_os = "linux")))]
use crate::memory_plan::{range_contains, registered_range_matches, weight_arena_range_matches};
#[cfg(all(feature = "hip", target_os = "linux"))]
use crate::raii::{
    HipBuffer, HipCoarseWeightArena, HipContext, HipHostAllocation, HipModule, HipRegisteredRegion,
    HipStream,
};
#[cfg(all(feature = "hip", target_os = "linux"))]
use crate::sys::{HipFunction, host_page_size_bytes};

/// Native GGML quantization formats compiled in the shared GPU kernel bundle for HIP execution.
pub const HIP_SUPPORTED_QUANTS: [QuantType; 12] = [
    QuantType::F32,
    QuantType::Q8_0,
    QuantType::Q2K,
    QuantType::Q3K,
    QuantType::Q4K,
    QuantType::Q5K,
    QuantType::Q6K,
    QuantType::Iq2Xs,
    QuantType::Iq3Xxs,
    QuantType::Iq3S,
    QuantType::Iq4Nl,
    QuantType::Iq4Xs,
];

/// Median measured 4 GiB coarse-grained weight-arena streaming-read bandwidth from the first
/// on-device measurement window. It is both the bandwidth advertised for a HIP device and the
/// device-test baseline; the device-test gate refuses a read more than five percent below it
/// unless `FWE_HIP_ARENA_BASELINE_GBPS` overrides the baseline for the window being run.
const BASELINE_ARENA_STREAM_GBPS: f64 = 241.40;
#[cfg(all(feature = "hip", target_os = "linux"))]
const MAX_TTM_SYSFS_BYTES: u64 = 64;

const ARENA_STREAM_READ_KERNEL_SOURCE: &str = r#"
struct __align__(16) FweU64x2 {
    u64 lo;
    u64 hi;
};

extern "C" __global__ __launch_bounds__(1024) void fwe_hip_arena_stream_read_u64x2(
    const FweU64x2* __restrict__ src,
    u64* __restrict__ block_xor_out,
    u64 n_vec
) {
    // 1024 threads / 32 lanes per wave = 32 maximum concurrent wave32 waves per workgroup.
    __shared__ u64 warp_partials[32];
    if (blockDim.x == 0u || blockDim.x > 1024u || (blockDim.x & 31u) != 0u ||
        blockDim.y != 1u || blockDim.z != 1u) {
        return;
    }
    const u64 tid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    const u64 stride = (u64)gridDim.x * (u64)blockDim.x;

    u64 acc = 0ull;
    for (u64 i = tid; i < n_vec; i += stride) {
        const FweU64x2 v = src[i];
        acc ^= v.lo ^ (v.hi + 0x9e3779b97f4a7c15ull);
    }

    u32 lo32 = (u32)(acc & 0xffffffffull);
    u32 hi32 = (u32)(acc >> 32);
    lo32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, lo32, 16);
    lo32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, lo32, 8);
    lo32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, lo32, 4);
    lo32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, lo32, 2);
    lo32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, lo32, 1);
    hi32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, hi32, 16);
    hi32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, hi32, 8);
    hi32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, hi32, 4);
    hi32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, hi32, 2);
    hi32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, hi32, 1);

    const u32 lane = threadIdx.x & 31u;
    const u32 warp_id = threadIdx.x >> 5;
    if (lane == 0u) {
        warp_partials[warp_id] = ((u64)hi32 << 32) | (u64)lo32;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        u64 b_acc = 0ull;
        const u32 n_warps = blockDim.x >> 5;
        for (u32 w = 0u; w < n_warps; ++w) {
            b_acc ^= warp_partials[w];
        }
        block_xor_out[blockIdx.x] = b_acc;
    }
}
"#;

/// Embedded wave32 coalesced 128-bit streaming-read kernel unit used to verify coarse-grained
/// weight arenas and read-only registered host mappings.
pub fn arena_stream_read_kernel_unit() -> Result<KernelUnit, BackendError> {
    Ok(KernelUnit::new(
        "fwe_hip_arena_stream_read.cu",
        ARENA_STREAM_READ_KERNEL_SOURCE,
    )?)
}

/// Measured streaming-read bandwidth and 64-bit XOR digest over a coarse-grained HIP weight arena.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HipArenaStreamBench {
    pub bytes: usize,
    pub passes: u32,
    pub median_gbps: f64,
    pub best_gbps: f64,
    pub xor_digest: u64,
    pub order_id: &'static str,
}

/// Hardware capability and target descriptor for a wave32 AMD HIP device.
#[derive(Debug, Clone)]
pub struct HipDeviceProfile {
    capabilities: DeviceCapabilities,
    target: HipTarget,
}

impl HipDeviceProfile {
    /// Profile for a 40-CU RDNA 3.5 APU (`gfx1151`) with 192 GiB unified LPDDR5X memory and a
    /// firmware carve-out (`MemoryTopology::UnifiedWithCarveOut`).
    pub fn unified_rdna35_192gb() -> Result<Self, BackendError> {
        let arch = GfxArch::parse("gfx1151")?;
        let target = HipTarget::from_arch(arch);
        let capabilities = DeviceCapabilities::new(
            DeviceKind::Hip,
            "40-CU RDNA 3.5 APU (gfx1151)",
            MemoryTopology::UnifiedWithCarveOut,
            192 * 1024 * 1024 * 1024,
            BASELINE_ARENA_STREAM_GBPS,
            DEFAULT_HIP_SHARED_BYTES,
            vec![WeightFormat::GpuWarpIq4Xs],
            HIP_SUPPORTED_QUANTS.to_vec(),
        )?;
        Ok(Self {
            capabilities,
            target,
        })
    }

    #[must_use]
    pub const fn capabilities(&self) -> &DeviceCapabilities {
        &self.capabilities
    }

    #[must_use]
    pub const fn target(&self) -> &HipTarget {
        &self.target
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
fn read_sysfs_ttm_pages_limit_bytes(host_page_bytes: u64) -> Result<Option<u64>, BackendError> {
    let file = match std::fs::File::open(TTM_PAGES_LIMIT_SYSFS_PATH) {
        Ok(file) => file,
        // Absent sysfs parameter: the module is not loaded, so there is no ceiling to honor.
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(BackendError::Io {
                context: "opening the ttm.pages_limit sysfs file",
                message: err.to_string(),
            });
        }
    };
    let cap = (MAX_TTM_SYSFS_BYTES as usize) + 1;
    let mut buf = Vec::with_capacity(cap);
    file.take(MAX_TTM_SYSFS_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|err| BackendError::Io {
            context: "reading the ttm.pages_limit sysfs file",
            message: err.to_string(),
        })?;
    if buf.len() > MAX_TTM_SYSFS_BYTES as usize {
        return Err(BackendError::InvalidCapability(
            "ttm.pages_limit sysfs value exceeds the readable size bound",
        ));
    }
    let text = core::str::from_utf8(&buf)
        .map_err(|_| BackendError::InvalidCapability("ttm.pages_limit sysfs value is not UTF-8"))?;
    parse_ttm_pages_limit_bytes(text, host_page_bytes).map(Some)
}

#[cfg(all(feature = "hip", target_os = "linux"))]
/// Returns the rollback's own error when the rollback itself failed, otherwise `err`, so a
/// failed release never silently leaks the accounting it was meant to undo.
fn rollback_error_or(err: BackendError, cleanup: Result<(), BackendError>) -> BackendError {
    match cleanup {
        Ok(()) => err,
        Err(cleanup_err) => cleanup_err,
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
/// Reduces the per-workgroup partial XOR outputs read back from the streaming-read kernel into
/// the full 64-bit digest. `partials.len()` must be a multiple of 8; a trailing sub-8-byte tail
/// is rejected rather than silently dropped from the digest.
fn reduce_partials_xor(partials: &[u8]) -> u64 {
    debug_assert_eq!(
        partials.len() % 8,
        0,
        "streaming-read partials buffer must hold whole 8-byte slots"
    );
    let mut acc = 0_u64;
    for &chunk in partials.as_chunks::<8>().0 {
        acc ^= u64::from_le_bytes(chunk);
    }
    acc
}

#[cfg(any(test, all(feature = "hip", target_os = "linux")))]
fn sorted_ranges_contain<T>(
    sorted: &[T],
    start: u64,
    end: u64,
    range_of: impl Fn(&T) -> (u64, usize),
) -> bool {
    let idx = sorted.partition_point(|item| range_of(item).0 <= start);
    idx > 0 && {
        let (base, cap) = range_of(&sorted[idx - 1]);
        range_contains(base, cap, start, end)
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[derive(Debug)]
struct LoadedHipModule {
    module: HipModule,
    kernel_specs: HashMap<String, Vec<HipParamSpec>>,
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[derive(Debug)]
struct ResolvedHipFunction {
    module_index: usize,
    raw: HipFunction,
    param_specs: Vec<HipParamSpec>,
    kernarg_bytes: usize,
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[derive(Debug)]
struct LiveHipState {
    // Declared first so `HipStream::drop` drains all in-flight work before arenas/buffers/modules
    // release their device allocations and `ctx` releases the primary context last.
    stream: HipStream,
    weight_arena: Option<(HipCoarseWeightArena, WeightArenaLayout)>,
    device_buffers: Vec<HipBuffer>,
    host_buffers: Vec<(HostBuffer, HipHostAllocation)>,
    registered_regions: Vec<HipRegisteredRegion>,
    modules: Vec<LoadedHipModule>,
    functions: Vec<ResolvedHipFunction>,
    probe: Option<device_probe::DeviceProbeResults>,
    stream_bench_fn: Option<FnHandle>,
    next_host_id: u64,
    ctx: Arc<HipContext>,
}

/// Safe handle for an initialized AMD HIP device context, stream, unified/discrete memory plan,
/// and coarse-grained weight arena.
#[derive(Debug)]
pub struct HipBackend {
    profile: HipDeviceProfile,
    memory_plan: HipMemoryPlan,
    #[cfg(all(feature = "hip", target_os = "linux"))]
    live: LiveHipState,
}

impl HipBackend {
    /// Initializes HIP device 0 using the device's currently available pool capacity (bounded by
    /// `ttm.pages_limit` on unified APUs when readable).
    pub fn initialize() -> Result<Self, BackendError> {
        Self::initialize_device(0, None)
    }

    /// Initializes HIP `device_ordinal` with an explicit memory budget (`0 < budget <= available`),
    /// refusing wave64 devices at initialization.
    pub fn initialize_with_budget(
        device_ordinal: usize,
        memory_budget_bytes: u64,
    ) -> Result<Self, BackendError> {
        if memory_budget_bytes == 0 {
            return Err(BackendError::InvalidCapability(
                "HIP memory_budget_bytes must be > 0",
            ));
        }
        Self::initialize_device(device_ordinal, Some(memory_budget_bytes))
    }

    fn initialize_device(
        device_ordinal: usize,
        explicit_budget_bytes: Option<u64>,
    ) -> Result<Self, BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            let host_page_bytes = host_page_size_bytes()?;
            let ctx = HipContext::retain(device_ordinal)?;
            let (free_bytes, total_bytes) = ctx.mem_info()?;
            let topology = classify_hip_memory_topology(ctx.unified_memory());
            let ttm_limit = if ctx.unified_memory() {
                read_sysfs_ttm_pages_limit_bytes(host_page_bytes)?
            } else {
                None
            };
            let memory_plan = HipMemoryPlan::new(
                topology,
                free_bytes,
                total_bytes,
                ttm_limit,
                explicit_budget_bytes,
            )?;
            let stream = HipStream::new(Arc::clone(&ctx))?;
            let target = HipTarget::new(
                ctx.arch().clone(),
                ctx.warp_size(),
                ctx.shared_bytes_per_block(),
                ctx.unified_memory(),
            )?;
            let capabilities = DeviceCapabilities::new(
                DeviceKind::Hip,
                format!("{} ({})", ctx.device_name(), ctx.arch()),
                topology,
                memory_plan.pool_capacity_bytes(),
                BASELINE_ARENA_STREAM_GBPS,
                target.shared_bytes(),
                vec![WeightFormat::GpuWarpIq4Xs],
                HIP_SUPPORTED_QUANTS.to_vec(),
            )?;
            let profile = HipDeviceProfile {
                capabilities,
                target,
            };
            let mut backend = Self {
                profile,
                memory_plan,
                live: LiveHipState {
                    stream,
                    weight_arena: None,
                    device_buffers: Vec::new(),
                    host_buffers: Vec::new(),
                    registered_regions: Vec::new(),
                    modules: Vec::new(),
                    functions: Vec::new(),
                    stream_bench_fn: None,
                    next_host_id: 1,
                    probe: None,
                    ctx,
                },
            };
            let probe = backend.run_device_probes()?;
            backend.live.probe = Some(probe);
            Ok(backend)
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = (device_ordinal, explicit_budget_bytes);
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature (or non-Linux target)",
            ))
        }
    }

    #[must_use]
    pub const fn profile(&self) -> &HipDeviceProfile {
        &self.profile
    }

    /// Authoritative pool capacity, `ttm.pages_limit` ceiling, and live byte accounting.
    #[must_use]
    pub const fn memory_plan(&self) -> &HipMemoryPlan {
        &self.memory_plan
    }

    /// Device profile and arithmetic probe results captured at initialization.
    #[must_use]
    pub fn device_probe(&self) -> Option<&device_probe::DeviceProbeResults> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            self.live.probe.as_ref()
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = self;
            None
        }
    }

    /// Compiles and launches the device probe kernels once and verifies every result against the
    /// host-computed expectation, so an out-of-contract device refuses initialization.
    #[cfg(all(feature = "hip", target_os = "linux"))]
    fn run_device_probes(&mut self) -> Result<device_probe::DeviceProbeResults, BackendError> {
        let compiler = HiprtcCompiler::new();
        let opts = CompileOptions::engine().with_prelude(HIP_PRELUDE);
        let compiled = compiler.compile(&DEVICE_PROBE_UNIT, self.profile.target().id(), &opts)?;
        let module = self.load_module(&compiled)?;
        // The probe module stays registered for the backend's lifetime: it is loaded once at
        // initialization and its ELF residency is a few kilobytes.
        let mut probe_funcs = DEVICE_PROBE_ENTRY_POINTS
            .iter()
            .map(|entry| self.function(module, entry))
            .collect::<Result<Vec<_>, BackendError>>()?;
        let raw_func = probe_funcs.swap_remove(0);
        let func = probe_funcs.swap_remove(0);

        let mut input_bytes = [0_u8; 32];
        for (dst, word) in input_bytes
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(fwe_backend_gpu_kernels::DEVICE_PROBE_INPUTS)
        {
            *dst = word.to_le_bytes();
        }
        let host_inputs = self.alloc_host(32, HostKind::Coherent)?;
        self.host_slice_mut(host_inputs)?
            .copy_from_slice(&input_bytes);
        let in_ptr = host_inputs
            .mapped_device_ptr()
            .ok_or(BackendError::InvalidCapability(
                "HIP device probe inputs require a device-mapped coherent host buffer",
            ))?;
        let d_out = self.alloc_device(32)?;

        let mut out_bytes = [0_u8; 32];
        let read_res = (|| -> Result<(), BackendError> {
            self.launch(
                raw_func,
                [1, 1, 1],
                [32, 1, 1],
                0,
                &[KernelArg::DevPtr(in_ptr), KernelArg::DevPtr(d_out)],
                StreamHandle::DEFAULT,
            )?;
            self.launch(
                func,
                [1, 1, 1],
                [32, 1, 1],
                0,
                &[KernelArg::DevPtr(in_ptr), KernelArg::DevPtr(d_out)],
                StreamHandle::DEFAULT,
            )?;
            self.synchronize(StreamHandle::DEFAULT)?;
            self.copy_device_to_host(d_out, &mut out_bytes)
        })();
        // Cleanup runs in reverse acquisition order; a failed cleanup's own error wins over the
        // probe error, matching the backend's rollback precedence.
        let free_dev_res = self.free_device(d_out);
        let free_host_res = self.free_host(host_inputs);
        let cleanup_res = match free_dev_res {
            Ok(()) => free_host_res,
            Err(err) => Err(rollback_error_or(err, free_host_res)),
        };
        match read_res {
            Ok(()) => {
                cleanup_res?;
                device_probe::verify_probe_readback(&out_bytes)
            }
            Err(read_err) => Err(rollback_error_or(read_err, cleanup_res)),
        }
    }

    /// Driver-reported multiprocessor count (on RDNA 3 / 3.5 targets ROCm reports WGP count, e.g.
    /// `20` WGPs for a `40`-CU APU).
    #[must_use]
    pub fn multiprocessor_count(&self) -> u32 {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            self.live.ctx.multiprocessor_count()
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            0
        }
    }

    /// Streaming-read bench workgroup count: 16 workgroups per driver-reported
    /// multiprocessor-report unit, floored at 40 units so small devices still fill.
    #[cfg(all(feature = "hip", target_os = "linux"))]
    #[must_use]
    fn arena_stream_grid_blocks(&self) -> u32 {
        self.multiprocessor_count().max(40).saturating_mul(16)
    }

    /// Device L2 cache capacity in bytes reported by the HIP runtime.
    #[must_use]
    pub fn l2_cache_bytes(&self) -> usize {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            self.live.ctx.l2_cache_bytes()
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            0
        }
    }

    /// Allocates the single coarse-grained weight arena of `capacity_bytes`, returning its
    /// read-only base [`DevicePtr`].
    ///
    /// On unified APUs (`UnifiedWithCarveOut`), backs the arena with `hipMallocManaged` +
    /// `hipMemAdviseSetCoarseGrain` so subsequent [`Self::alloc_weight_slice`] and
    /// [`Self::alloc_weight_slice_with`] calls populate tensor bytes directly in place without
    /// `hipMemcpy` staging copies. Note that sub-ranges of the arena only become eligible for
    /// kernel launch or readback once populated through [`Self::alloc_weight_slice`] or
    /// [`Self::alloc_weight_slice_with`].
    pub fn init_weight_arena(&mut self, capacity_bytes: usize) -> Result<DevicePtr, BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            if self.live.weight_arena.is_some() {
                return Err(BackendError::InvalidCapability(
                    "HIP coarse-grained weight arena is already initialized",
                ));
            }
            let cap_u64 = u64::try_from(capacity_bytes).map_err(|_| {
                BackendError::InvalidCapability("HIP weight arena capacity_bytes overflow")
            })?;
            self.memory_plan.charge_weight_arena(cap_u64)?;
            let arena =
                match HipCoarseWeightArena::alloc(Arc::clone(&self.live.ctx), capacity_bytes) {
                    Ok(a) => a,
                    Err(err) => {
                        return Err(rollback_error_or(
                            err,
                            self.memory_plan.release_weight_arena(cap_u64),
                        ));
                    }
                };
            debug_assert_eq!(arena.capacity_bytes(), capacity_bytes);
            let base_ptr = arena.base_device_ptr();
            let layout = match WeightArenaLayout::new(base_ptr, arena.is_direct_host_writable()) {
                Ok(l) => l,
                Err(err) => {
                    drop(arena);
                    return Err(rollback_error_or(
                        err,
                        self.memory_plan.release_weight_arena(cap_u64),
                    ));
                }
            };
            self.live.weight_arena = Some((arena, layout));
            Ok(base_ptr)
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = capacity_bytes;
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }

    /// Whether the active coarse-grained weight arena supports direct host writes without
    /// `hipMemcpy` (`Some(true)` on unified APUs, `Some(false)` on discrete GPUs, `None` when no
    /// arena is initialized).
    #[must_use]
    pub fn weight_arena_is_direct_host_writable(&self) -> Option<bool> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            self.live
                .weight_arena
                .as_ref()
                .map(|(arena, _)| arena.is_direct_host_writable())
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            None
        }
    }

    /// Bytes currently bump-allocated inside the active coarse-grained weight arena.
    #[must_use]
    pub fn weight_arena_used_bytes(&self) -> Option<usize> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            self.live
                .weight_arena
                .as_ref()
                .map(|(_, layout)| layout.used_bytes())
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            None
        }
    }

    /// Remaining unallocated bytes inside the active coarse-grained weight arena.
    #[must_use]
    pub fn weight_arena_remaining_bytes(&self) -> Option<usize> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            self.live
                .weight_arena
                .as_ref()
                .map(|(_, layout)| layout.remaining_bytes())
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            None
        }
    }

    /// Bump-allocates a [`DEFAULT_WEIGHT_ARENA_ALIGN`]-aligned slice in the coarse-grained weight
    /// arena, writes `bytes` into it, and returns its read-only [`DevicePtr`].
    pub fn alloc_weight_slice(&mut self, bytes: &[u8]) -> Result<DevicePtr, BackendError> {
        self.alloc_weight_slice_aligned(bytes, DEFAULT_WEIGHT_ARENA_ALIGN)
    }

    /// Bump-allocates an `align`-byte-aligned slice in the coarse-grained weight arena, writes
    /// `bytes` into it, and returns its read-only [`DevicePtr`].
    pub fn alloc_weight_slice_aligned(
        &mut self,
        bytes: &[u8],
        align: usize,
    ) -> Result<DevicePtr, BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            let (arena, layout) =
                self.live
                    .weight_arena
                    .as_mut()
                    .ok_or(BackendError::InvalidCapability(
                        "HIP coarse-grained weight arena has not been initialized",
                    ))?;
            let reservation = layout.reserve(bytes.len(), align)?;
            let slice_ptr = reservation.device_ptr();
            if let Err(err) =
                arena.write_slice(reservation.offset_bytes(), bytes, &self.live.stream)
            {
                return Err(rollback_error_or(err, layout.rollback(reservation)));
            }
            layout.commit_populated(&reservation);
            Ok(slice_ptr)
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = (bytes, align);
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }

    /// Bump-allocates an `align`-byte-aligned slice of `byte_len` bytes in the coarse-grained
    /// weight arena and populates it in place via `init` (zero `hipMemcpy` and zero staging buffer
    /// on unified APUs), rolling back the arena cursor if `init` fails.
    pub fn alloc_weight_slice_with<F>(
        &mut self,
        byte_len: usize,
        align: usize,
        init: F,
    ) -> Result<DevicePtr, BackendError>
    where
        F: FnOnce(&mut [u8]) -> Result<(), BackendError>,
    {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            let (arena, layout) =
                self.live
                    .weight_arena
                    .as_mut()
                    .ok_or(BackendError::InvalidCapability(
                        "HIP coarse-grained weight arena has not been initialized",
                    ))?;
            let reservation = layout.reserve(byte_len, align)?;
            let slice_ptr = reservation.device_ptr();
            if let Err(err) = arena.populate_slice_with(
                reservation.offset_bytes(),
                byte_len,
                &self.live.stream,
                init,
            ) {
                return Err(rollback_error_or(err, layout.rollback(reservation)));
            }
            layout.commit_populated(&reservation);
            Ok(slice_ptr)
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = (byte_len, align, init);
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }

    /// Drains active stream work and resets the coarse-grained weight arena cursor to offset `0`
    /// (invalidating any pre-reset arena [`DevicePtr`] slices). The arena's bytes stay
    /// populate-once: on unified APUs, where coarse-grain coherence does not invalidate
    /// GPU-cached lines on CPU writes, any later allocation over populated bytes is rejected, so
    /// reuse requires freeing the arena and initializing a new one.
    pub fn reset_weight_arena(&mut self) -> Result<(), BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            let (_, layout) =
                self.live
                    .weight_arena
                    .as_mut()
                    .ok_or(BackendError::InvalidCapability(
                        "HIP coarse-grained weight arena has not been initialized",
                    ))?;
            self.live.stream.synchronize()?;
            layout.reset();
            Ok(())
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }

    /// Drains active stream work, unconditionally releases the coarse-grained weight arena, and
    /// returns its bytes to [`Self::memory_plan`].
    pub fn free_weight_arena(&mut self) -> Result<(), BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            let Some((arena, _)) = self.live.weight_arena.take() else {
                return Err(BackendError::InvalidCapability(
                    "HIP coarse-grained weight arena is not active",
                ));
            };
            let sync_res = self.live.stream.synchronize();
            let cap_u64 = arena.capacity_bytes() as u64;
            drop(arena);
            let release_res = self.memory_plan.release_weight_arena(cap_u64);
            match sync_res {
                Ok(()) => release_res,
                Err(err) => Err(rollback_error_or(err, release_res)),
            }
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }

    /// Measures coalesced 128-bit GPU streaming-read bandwidth over a `byte_len` coarse-grained
    /// weight arena populated directly in place (zero `hipMemcpy` on unified APUs) and verifies
    /// that every pass reproduces the exact 64-bit XOR digest.
    ///
    /// Requires no weight arena to be initialized yet. The bench initializes its own `byte_len`
    /// arena for the duration and frees it, with its device partials buffer, before returning —
    /// on success and on error alike.
    pub fn bench_weight_arena_streaming_read(
        &mut self,
        byte_len: usize,
        passes: u32,
    ) -> Result<HipArenaStreamBench, BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            if byte_len == 0 || !byte_len.is_multiple_of(16) {
                return Err(BackendError::InvalidCapability(
                    "bench_weight_arena_streaming_read byte_len must be a positive multiple of 16",
                ));
            }
            if passes == 0 {
                return Err(BackendError::InvalidCapability(
                    "bench_weight_arena_streaming_read passes must be > 0",
                ));
            }
            if self.live.weight_arena.is_some() {
                return Err(BackendError::InvalidCapability(
                    "bench_weight_arena_streaming_read requires weight_arena to be uninitialized",
                ));
            }

            let stream_fn = match self.live.stream_bench_fn {
                Some(f) => f,
                None => {
                    let unit = arena_stream_read_kernel_unit()?;
                    let compiler = HiprtcCompiler::new();
                    let opts = CompileOptions::engine().with_prelude(HIP_PRELUDE);
                    let compiled = compiler.compile(&unit, self.profile.target().id(), &opts)?;
                    let module = self.load_module(&compiled)?;
                    let func = self.function(module, c"fwe_hip_arena_stream_read_u64x2")?;
                    self.live.stream_bench_fn = Some(func);
                    func
                }
            };

            let _ = self.init_weight_arena(byte_len)?;
            let run_result = (|| -> Result<HipArenaStreamBench, BackendError> {
                let mut expected_xor = 0_u64;
                let arena_slice =
                    self.alloc_weight_slice_with(byte_len, DEFAULT_WEIGHT_ARENA_ALIGN, |dst| {
                        expected_xor = fill_stream_pattern_bytes(dst, STREAM_BENCH_SEED)?;
                        Ok(())
                    })?;

                let block_threads: u32 = 256;
                let grid_blocks: u32 = self.arena_stream_grid_blocks();
                let partials_bytes = (grid_blocks as usize) * core::mem::size_of::<u64>();
                let d_partials = self.alloc_device(partials_bytes)?;

                let sweep_res = (|| -> Result<(f64, f64), BackendError> {
                    let n_vec = (byte_len / 16) as u64;
                    let args = [
                        KernelArg::DevPtr(arena_slice),
                        KernelArg::DevPtr(d_partials),
                        KernelArg::U64(n_vec),
                    ];
                    let mut host_partials = vec![0_u8; partials_bytes];
                    let mut run_pass = |backend: &mut Self| -> Result<f64, BackendError> {
                        let t0 = Instant::now();
                        backend.launch(
                            stream_fn,
                            [grid_blocks, 1, 1],
                            [block_threads, 1, 1],
                            0,
                            &args,
                            StreamHandle::DEFAULT,
                        )?;
                        backend.synchronize(StreamHandle::DEFAULT)?;
                        let secs = t0.elapsed().as_secs_f64();
                        if !secs.is_finite() || secs <= 0.0 {
                            return Err(BackendError::HardwareUnavailable(
                                "non-positive elapsed duration during HIP arena streaming read",
                            ));
                        }
                        backend.copy_device_to_host(d_partials, &mut host_partials)?;
                        if reduce_partials_xor(&host_partials) != expected_xor {
                            return Err(BackendError::HardwareUnavailable(
                                "HIP weight arena GPU streaming-read XOR digest mismatch",
                            ));
                        }
                        Ok((byte_len as f64) / (secs * 1e9))
                    };

                    // Warmup pass.
                    let _ = run_pass(self)?;

                    let mut samples = Vec::with_capacity(passes as usize);
                    for _ in 0..passes {
                        samples.push(run_pass(self)?);
                    }
                    samples.sort_by(f64::total_cmp);
                    let median_gbps = samples[samples.len() / 2];
                    let best_gbps = samples[samples.len() - 1];
                    Ok((median_gbps, best_gbps))
                })();

                let free_partials_res = self.free_device(d_partials);
                let (median_gbps, best_gbps) = match sweep_res {
                    Ok(values) => values,
                    Err(err) => return Err(rollback_error_or(err, free_partials_res)),
                };
                free_partials_res?;
                Ok(HipArenaStreamBench {
                    bytes: byte_len,
                    passes,
                    median_gbps,
                    best_gbps,
                    xor_digest: expected_xor,
                    order_id: REFERENCE_ORDER.order_id(),
                })
            })();

            let free_arena_res = self.free_weight_arena();
            let bench = match run_result {
                Ok(bench) => bench,
                Err(err) => return Err(rollback_error_or(err, free_arena_res)),
            };
            free_arena_res?;
            Ok(bench)
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = (byte_len, passes);
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }

    #[cfg(all(feature = "hip", target_os = "linux"))]
    fn validate_live_device_range(&self, ptr: DevicePtr) -> Result<(), BackendError> {
        let start = ptr.raw();
        let len_u64 = u64::try_from(ptr.byte_len())
            .map_err(|_| BackendError::InvalidCapability("HIP device pointer length overflow"))?;
        let end = start
            .checked_add(len_u64)
            .ok_or(BackendError::InvalidCapability(
                "HIP device pointer range overflow",
            ))?;
        // Read-only weight-arena slices are restricted strictly to the populated prefix
        // `[base, base + layout.used_bytes())`, rejecting unallocated tail capacity, post-reset /
        // post-rollback stale slices, and writable `DevicePtr` forgery.
        if ptr.is_read_only()
            && (self
                .live
                .weight_arena
                .as_ref()
                .is_some_and(|(arena, layout)| {
                    weight_arena_range_matches(arena.base_device_ptr(), layout.used_bytes(), ptr)
                })
                || self
                    .live
                    .registered_regions
                    .iter()
                    .any(|r| registered_range_matches(r.device_ptr(), ptr)))
        {
            return Ok(());
        }
        if sorted_ranges_contain(&self.live.device_buffers, start, end, |b| {
            (b.device_ptr(), b.byte_len())
        }) {
            return Ok(());
        }
        if self
            .live
            .host_buffers
            .iter()
            .filter_map(|(_, h)| h.mapped_device_ptr())
            .any(|dp| range_contains(dp.raw(), dp.byte_len(), start, end))
        {
            return Ok(());
        }
        Err(BackendError::InvalidCapability(
            "device pointer does not belong to a live HIP allocation",
        ))
    }

    /// Copies exactly `dst.len()` bytes from a live device allocation into `dst`.
    ///
    /// The single `unsafe` readback site of the backend: the source pointer is validated against
    /// live device allocations, mapped host mappings, the populated weight-arena prefix, and
    /// registered host regions before the FFI call.
    #[cfg(all(feature = "hip", target_os = "linux"))]
    pub fn copy_device_to_host(&self, ptr: DevicePtr, dst: &mut [u8]) -> Result<(), BackendError> {
        if dst.len() > ptr.byte_len() {
            return Err(BackendError::BufferBoundsExceeded {
                buffer_len: ptr.byte_len(),
                offset: 0,
                len: dst.len(),
            });
        }
        self.validate_live_device_range(ptr)?;
        // SAFETY: `ptr` was validated against live allocations in `self`, and `dst.len() <= ptr.byte_len()`.
        unsafe {
            self.live
                .ctx
                .readback_bytes(ptr.raw(), dst, &self.live.stream)?;
        }
        Ok(())
    }
}

impl DeviceAllocator for HipBackend {
    fn alloc_device(&mut self, bytes: usize) -> Result<DevicePtr, BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            let bytes_u64 = u64::try_from(bytes)
                .map_err(|_| BackendError::InvalidCapability("HIP alloc_device size overflow"))?;
            self.memory_plan.charge_device(bytes_u64)?;
            let buf = match HipBuffer::alloc(Arc::clone(&self.live.ctx), bytes) {
                Ok(b) => b,
                Err(err) => {
                    return Err(rollback_error_or(
                        err,
                        self.memory_plan.release_device(bytes_u64),
                    ));
                }
            };
            let ptr = match DevicePtr::new(buf.device_ptr(), buf.byte_len()) {
                Ok(p) => p,
                Err(err) => {
                    drop(buf);
                    return Err(rollback_error_or(
                        err,
                        self.memory_plan.release_device(bytes_u64),
                    ));
                }
            };
            let insert_idx = match self
                .live
                .device_buffers
                .binary_search_by_key(&buf.device_ptr(), HipBuffer::device_ptr)
            {
                Err(idx) => idx,
                Ok(_) => {
                    drop(buf);
                    return Err(rollback_error_or(
                        BackendError::HardwareUnavailable(
                            "hipMalloc returned a duplicate live device pointer",
                        ),
                        self.memory_plan.release_device(bytes_u64),
                    ));
                }
            };
            self.live.device_buffers.insert(insert_idx, buf);
            Ok(ptr)
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = bytes;
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }

    fn alloc_host(&mut self, bytes: usize, kind: HostKind) -> Result<HostBuffer, BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            let bytes_u64 = u64::try_from(bytes)
                .map_err(|_| BackendError::InvalidCapability("HIP alloc_host size overflow"))?;
            self.memory_plan.charge_host_pinned(bytes_u64)?;
            let alloc = match HipHostAllocation::alloc(Arc::clone(&self.live.ctx), bytes, kind) {
                Ok(a) => a,
                Err(err) => {
                    return Err(rollback_error_or(
                        err,
                        self.memory_plan.release_host_pinned(bytes_u64),
                    ));
                }
            };
            let id = self.live.next_host_id;
            let Some(next_id) = self.live.next_host_id.checked_add(1) else {
                drop(alloc);
                return Err(rollback_error_or(
                    BackendError::InvalidCapability("HIP host buffer id overflow"),
                    self.memory_plan.release_host_pinned(bytes_u64),
                ));
            };
            let handle =
                match HostBuffer::new(id, kind, alloc.byte_len(), alloc.mapped_device_ptr()) {
                    Ok(h) => h,
                    Err(err) => {
                        drop(alloc);
                        return Err(rollback_error_or(
                            err,
                            self.memory_plan.release_host_pinned(bytes_u64),
                        ));
                    }
                };
            self.live.next_host_id = next_id;
            self.live.host_buffers.push((handle, alloc));
            Ok(handle)
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = (bytes, kind);
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }

    fn register_host(&mut self, region: SharedHostRegion) -> Result<DevicePtr, BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            let slice = region.as_bytes();
            let byte_len = slice.len();
            let addr = slice.as_ptr() as usize;
            validate_non_overlapping_host_range(
                addr,
                byte_len,
                self.live
                    .registered_regions
                    .iter()
                    .map(|r| (r.host_addr(), r.byte_len())),
            )?;
            let bytes_u64 = u64::try_from(byte_len)
                .map_err(|_| BackendError::InvalidCapability("HIP register_host size overflow"))?;
            self.memory_plan.charge_registered_host(bytes_u64)?;
            let reg = match HipRegisteredRegion::register_range(
                Arc::clone(&self.live.ctx),
                addr,
                byte_len,
                region,
            ) {
                Ok(r) => r,
                Err(err) => {
                    return Err(rollback_error_or(
                        err,
                        self.memory_plan.release_registered_host(bytes_u64),
                    ));
                }
            };
            let ptr = reg.device_ptr();
            self.live.registered_regions.push(reg);
            Ok(ptr)
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = region;
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }

    fn host_slice(&self, buf: HostBuffer) -> Result<&[u8], BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            let (_, alloc) = self
                .live
                .host_buffers
                .iter()
                .find(|(h, _)| *h == buf)
                .ok_or(BackendError::InvalidCapability(
                    "host_slice called with unknown HIP HostBuffer",
                ))?;
            self.live.stream.synchronize()?;
            // SAFETY: `stream.synchronize()` completed any in-flight device accesses, and `&self`
            // prevents concurrent launches or frees while `&[u8]` is borrowed.
            Ok(unsafe { alloc.as_slice() })
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = buf;
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }

    fn host_slice_mut(&mut self, buf: HostBuffer) -> Result<&mut [u8], BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            self.live.stream.synchronize()?;
            let (_, alloc) = self
                .live
                .host_buffers
                .iter_mut()
                .find(|(h, _)| *h == buf)
                .ok_or(BackendError::InvalidCapability(
                    "host_slice_mut called with unknown HIP HostBuffer",
                ))?;
            // SAFETY: `stream.synchronize()` completed any in-flight device accesses, and `&mut self`
            // grants exclusive access while `&mut [u8]` is borrowed.
            Ok(unsafe { alloc.as_mut_slice() })
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = buf;
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }

    fn free_device(&mut self, ptr: DevicePtr) -> Result<(), BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            if ptr.is_read_only() {
                return Err(BackendError::InvalidCapability(
                    "free_device refuses read-only HIP DevicePtr handles",
                ));
            }
            let pos = self
                .live
                .device_buffers
                .binary_search_by_key(&ptr.raw(), HipBuffer::device_ptr)
                .ok()
                .filter(|&idx| self.live.device_buffers[idx].byte_len() == ptr.byte_len())
                .ok_or(BackendError::InvalidCapability(
                    "free_device called with unknown or sub-sliced HIP DevicePtr",
                ))?;
            let sync_res = self.live.stream.synchronize();
            let removed = self.live.device_buffers.remove(pos);
            let release_res = self.memory_plan.release_device(removed.byte_len() as u64);
            match sync_res {
                Ok(()) => release_res,
                Err(err) => Err(rollback_error_or(err, release_res)),
            }
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = ptr;
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }

    fn free_host(&mut self, buf: HostBuffer) -> Result<(), BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            let pos = self
                .live
                .host_buffers
                .iter()
                .position(|(h, _)| *h == buf)
                .ok_or(BackendError::InvalidCapability(
                    "free_host called with unknown HIP HostBuffer",
                ))?;
            let sync_res = self.live.stream.synchronize();
            let (_, removed) = self.live.host_buffers.swap_remove(pos);
            let release_res = self
                .memory_plan
                .release_host_pinned(removed.byte_len() as u64);
            match sync_res {
                Ok(()) => release_res,
                Err(err) => Err(rollback_error_or(err, release_res)),
            }
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = buf;
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }

    fn unregister_host(&mut self, ptr: DevicePtr) -> Result<(), BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            let pos = self
                .live
                .registered_regions
                .iter()
                .position(|r| r.device_ptr() == ptr)
                .ok_or(BackendError::InvalidCapability(
                    "unregister_host called with unknown HIP registered DevicePtr",
                ))?;
            let sync_res = self.live.stream.synchronize();
            let removed = self.live.registered_regions.swap_remove(pos);
            let release_res = self
                .memory_plan
                .release_registered_host(removed.byte_len() as u64);
            match sync_res {
                Ok(()) => release_res,
                Err(err) => Err(rollback_error_or(err, release_res)),
            }
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = ptr;
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }
}

impl Launch for HipBackend {
    fn load_module(&mut self, module: &CompiledModule) -> Result<ModuleHandle, BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            let kernel_specs = parse_code_object_kernels(module.as_bytes())?;
            let loaded = HipModule::from_compiled(Arc::clone(&self.live.ctx), module)?;
            let idx = self.live.modules.len();
            self.live.modules.push(LoadedHipModule {
                module: loaded,
                kernel_specs,
            });
            Ok(ModuleHandle::new(idx))
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = module;
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }

    fn function(&mut self, module: ModuleHandle, name: &CStr) -> Result<FnHandle, BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            let sym = name.to_str().map_err(|_| {
                BackendError::InvalidCapability("HIP kernel function name must be UTF-8")
            })?;
            let loaded = self
                .live
                .modules
                .get(module.index())
                .ok_or(BackendError::InvalidCapability("invalid HIP ModuleHandle"))?;
            let param_specs =
                loaded
                    .kernel_specs
                    .get(sym)
                    .cloned()
                    .ok_or(BackendError::HardwareUnavailable(
                        "HIP kernel symbol missing from AMDGPU code-object metadata",
                    ))?;
            let raw = loaded.module.get_function(name)?;
            let kernarg_bytes = param_specs.iter().map(|s| s.end()).max().unwrap_or(0);
            let idx = self.live.functions.len();
            self.live.functions.push(ResolvedHipFunction {
                module_index: module.index(),
                raw,
                param_specs,
                kernarg_bytes,
            });
            Ok(FnHandle::new(idx))
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = (module, name);
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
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
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            if stream != StreamHandle::DEFAULT {
                return Err(BackendError::InvalidCapability("unknown HIP StreamHandle"));
            }
            for &arg in args {
                if let KernelArg::DevPtr(p) = arg {
                    self.validate_live_device_range(p)?;
                }
            }
            let resolved = self
                .live
                .functions
                .get(func.index())
                .ok_or(BackendError::InvalidCapability("invalid HIP FnHandle"))?;
            let mod_idx = resolved.module_index;
            let raw_fn = resolved.raw;
            let kernarg_bytes = resolved.kernarg_bytes;
            let mut packed = [0u8; MAX_KERNARG_BYTES];
            let written = pack_hip_kernel_args_into(
                args,
                &resolved.param_specs,
                &mut packed[..kernarg_bytes],
            )?;
            let loaded = self
                .live
                .modules
                .get(mod_idx)
                .ok_or(BackendError::InvalidCapability(
                    "HIP module handle out of bounds",
                ))?;
            // SAFETY: `raw_fn` belongs to live `loaded.module`, `packed[..written]` matches its
            // pre-validated AMDHSA kernarg layout, and every `DevPtr` in `args` was validated
            // against live allocations in `self`.
            unsafe {
                loaded.module.launch_3d_packed(
                    raw_fn,
                    grid,
                    block,
                    shared_bytes,
                    &self.live.stream,
                    &mut packed[..written],
                )
            }
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = (func, grid, block, shared_bytes, args, stream);
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }

    fn synchronize(&self, stream: StreamHandle) -> Result<(), BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            if stream != StreamHandle::DEFAULT {
                return Err(BackendError::InvalidCapability("unknown HIP StreamHandle"));
            }
            self.live.stream.synchronize()
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = stream;
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }
}

impl DigestHook for HipBackend {
    fn readback_digest(&self, ptr: DevicePtr, bytes: usize) -> Result<u64, BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            if bytes == 0 {
                self.validate_live_device_range(ptr)?;
                self.live.stream.synchronize()?;
                return Ok(FORK_FNV_BASIS);
            }
            let mut host_buf = vec![0u8; bytes];
            self.copy_device_to_host(ptr, &mut host_buf)?;
            Ok(fork_fnv1a64_bytes(&host_buf))
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = (ptr, bytes);
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }
}

impl DeviceTransfer for HipBackend {
    fn copy_host_to_device(&mut self, dst: DevicePtr, src: &[u8]) -> Result<(), BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            if dst.is_read_only() {
                return Err(BackendError::InvalidCapability(
                    "HIP copy_host_to_device refuses read-only DevicePtr",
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
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = (dst, src);
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }

    fn copy_device_to_host(&self, src: DevicePtr, dst: &mut [u8]) -> Result<(), BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            HipBackend::copy_device_to_host(self, src, dst)
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = (src, dst);
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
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
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            if stream != StreamHandle::DEFAULT {
                return Err(BackendError::InvalidCapability("unknown HIP StreamHandle"));
            }
            if dst.is_read_only() {
                return Err(BackendError::InvalidCapability(
                    "HIP copy_device_to_device refuses read-only destination DevicePtr",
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
                .map_err(|_| BackendError::InvalidCapability("HIP D2D copy length overflow"))?;
            let src_end =
                src.raw()
                    .checked_add(bytes_u64)
                    .ok_or(BackendError::InvalidCapability(
                        "HIP D2D src range overflow",
                    ))?;
            let dst_end =
                dst.raw()
                    .checked_add(bytes_u64)
                    .ok_or(BackendError::InvalidCapability(
                        "HIP D2D dst range overflow",
                    ))?;
            if bytes > 0 && src.raw() < dst_end && dst.raw() < src_end {
                return Err(BackendError::InvalidCapability(
                    "HIP copy_device_to_device refuses overlapping ranges",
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
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = (dst, src, bytes, stream);
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }

    fn zero_device(&mut self, dst: DevicePtr, stream: StreamHandle) -> Result<(), BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            if stream != StreamHandle::DEFAULT {
                return Err(BackendError::InvalidCapability("unknown HIP StreamHandle"));
            }
            if dst.is_read_only() {
                return Err(BackendError::InvalidCapability(
                    "HIP zero_device refuses read-only DevicePtr",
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
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = (dst, stream);
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }
}

impl GpuDeviceBackend for HipBackend {
    fn target(&self) -> &dyn DeviceTarget {
        self.profile.target()
    }

    fn capabilities(&self) -> &DeviceCapabilities {
        self.profile.capabilities()
    }

    fn compiler(&self) -> &dyn DeviceCodeCompiler {
        static COMPILER: HiprtcCompiler = HiprtcCompiler::new();
        &COMPILER
    }

    fn kernel_prelude(&self) -> &'static str {
        HIP_PRELUDE
    }

    fn multiprocessor_count(&self) -> u32 {
        Self::multiprocessor_count(self)
    }

    fn upload_readonly_weight(&mut self, bytes: &[u8]) -> Result<DevicePtr, BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            if self.live.weight_arena.is_some() {
                return self.alloc_weight_slice(bytes);
            }
            let ptr = self.alloc_device(bytes.len())?;
            if let Err(err) = self.copy_host_to_device(ptr, bytes) {
                return Err(rollback_error_or(err, self.free_device(ptr)));
            }
            DevicePtr::new_read_only(ptr.raw(), ptr.byte_len())
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = bytes;
            Err(BackendError::HardwareUnavailable(
                "compiled without `hip` feature",
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use fwe_core::backend::DeviceTarget;

    use super::*;

    #[test]
    fn unified_rdna35_profile_advertises_carve_out_topology_and_quants() -> Result<(), BackendError>
    {
        let profile = HipDeviceProfile::unified_rdna35_192gb()?;
        assert_eq!(profile.capabilities().device(), DeviceKind::Hip);
        assert_eq!(
            profile.capabilities().memory_topology(),
            MemoryTopology::UnifiedWithCarveOut
        );
        assert_eq!(
            profile.capabilities().on_chip_sram_bytes(),
            DEFAULT_HIP_SHARED_BYTES
        );
        assert_eq!(profile.target().id(), "gfx1151");
        assert_eq!(profile.target().lane_width(), 32);
        assert!(profile.target().unified_memory());
        assert_eq!(
            profile.capabilities().supported_formats(),
            &[WeightFormat::GpuWarpIq4Xs]
        );
        assert_eq!(
            profile.capabilities().supported_quants(),
            &HIP_SUPPORTED_QUANTS
        );
        assert!(profile.capabilities().supports_quant(QuantType::Q4K));
        assert!(profile.capabilities().supports_quant(QuantType::Q5K));
        assert!(profile.capabilities().supports_quant(QuantType::Iq4Xs));
        assert_eq!(REFERENCE_ORDER, ReferenceOrder::IeeeLane32);
        assert_eq!(REFERENCE_ORDER.order_id(), "ieee-lane32@v1");

        // Registered read-only mappings and weight-arena slices must refuse writable re-wrapped
        // `DevicePtr` handles and unallocated arena tails.
        let reg_ro = DevicePtr::new_read_only(0x4000, 128)?;
        let forged_rw = DevicePtr::new(0x4000, 64)?;
        let sub_ro = DevicePtr::new_read_only(0x4020, 64)?;
        assert!(registered_range_matches(reg_ro, sub_ro));
        assert!(!registered_range_matches(reg_ro, forged_rw));
        assert!(weight_arena_range_matches(reg_ro, 96, sub_ro));
        assert!(!weight_arena_range_matches(reg_ro, 64, sub_ro));
        assert!(!weight_arena_range_matches(reg_ro, 0, sub_ro));
        assert!(!weight_arena_range_matches(reg_ro, 128, forged_rw));
        assert!(range_contains(0x4000, 128, 0x4020, 0x4060));
        assert!(HipBackend::initialize_with_budget(0, 0).is_err());

        // Verify `O(log N)` binary-search live device buffer range lookup.
        let empty: &[(u64, usize)] = &[];
        assert!(!sorted_ranges_contain(empty, 0x1000, 0x1010, |&r| r));
        let sorted = [(0x1000_u64, 0x100_usize), (0x2000, 0x200), (0x5000, 0x400)];
        assert!(!sorted_ranges_contain(&sorted, 0x0f00, 0x0ff0, |&r| r));
        assert!(sorted_ranges_contain(&sorted, 0x1000, 0x1100, |&r| r));
        assert!(sorted_ranges_contain(&sorted, 0x1040, 0x1080, |&r| r));
        assert!(!sorted_ranges_contain(&sorted, 0x1080, 0x1101, |&r| r));
        assert!(!sorted_ranges_contain(&sorted, 0x1100, 0x1200, |&r| r));
        assert!(sorted_ranges_contain(&sorted, 0x2000, 0x2200, |&r| r));
        assert!(sorted_ranges_contain(&sorted, 0x5100, 0x5400, |&r| r));
        assert!(!sorted_ranges_contain(&sorted, 0x5100, 0x5401, |&r| r));
        Ok(())
    }

    #[cfg(not(feature = "hip"))]
    #[test]
    fn initialize_reports_unavailable_without_hip_feature() {
        assert!(matches!(
            HipBackend::initialize(),
            Err(BackendError::HardwareUnavailable(_))
        ));
    }
}

#[cfg(all(test, feature = "hip-device-tests", target_os = "linux"))]
mod device_tests {
    use std::sync::Mutex;

    use fwe_backend_gpu_kernels::GLM_MMVQ_UNIT;
    use fwe_core::digest::fork_fnv1a64_bytes;
    use fwe_core::ieee_lane32::{
        IeeeDotWeight, Q8_1_BLOCK_BYTES, Q81Block, q8_1_row_bytes, quantize_q8_1_row,
        vec_dot_ieee_lane32,
    };
    use fwe_core::quant::QuantError;
    use fwe_formats::gguf::{GgmlType, ShardedGgufFile};
    use fwe_formats::gguf_writer::{GgufKv, GgufTensorData, write_gguf_file};

    use super::*;
    use crate::memory_plan::{STREAM_BENCH_SEED, fill_stream_pattern_bytes};
    use crate::sys::fs_available_bytes;

    const ONE_GIB: usize = 1024 * 1024 * 1024;
    const FOUR_GIB: usize = 4 * ONE_GIB;
    const MIN_SHM_FREE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
    const EXPECTED_4GIB_XOR_DIGEST: u64 = 0xb6f0_d179_4000_0000;

    /// Process-wide lock serializing multi-GiB GPU tests on device 0 so timed streaming-read
    /// benchmarks never contend with concurrent DMA or kernel sweeps.
    static DEVICE_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn device_test_scratch_dir(
        required_bytes: u64,
    ) -> Result<tempfile::TempDir, Box<dyn std::error::Error>> {
        // The env override deliberately bypasses the `required_bytes` capacity check: a window
        // runner that pins a scratch filesystem has already sized it for the suite.
        if let Ok(dir) = std::env::var("FWE_HIP_TEST_SCRATCH_DIR")
            && !dir.trim().is_empty()
        {
            std::fs::create_dir_all(dir.trim())?;
            return Ok(tempfile::tempdir_in(dir.trim())?);
        }
        let shm = std::path::Path::new("/dev/shm");
        if shm.is_dir() && fs_available_bytes(shm).is_some_and(|free| free >= required_bytes) {
            return Ok(tempfile::tempdir_in(shm)?);
        }
        Ok(tempfile::tempdir()?)
    }

    #[test]
    fn double_register_1gib_readonly_gguf_mmap_gives_identical_digests_and_rejects_invalid()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = DEVICE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hip = HipBackend::initialize()?;
        let mut second_hip = HipBackend::initialize()?;
        let dir = device_test_scratch_dir(MIN_SHM_FREE_BYTES)?;
        let gguf_path = dir.path().join("reg_1gib.gguf");

        let mut payload = vec![0_u8; ONE_GIB];
        let expected_xor = fill_stream_pattern_bytes(&mut payload, STREAM_BENCH_SEED)?;
        assert_eq!(expected_xor, 0x4c08_e502_c000_0000);
        let expected_fnv = fork_fnv1a64_bytes(&payload);

        write_gguf_file(
            &gguf_path,
            &[GgufKv::Str("general.architecture", "glm5-next")],
            &[GgufTensorData {
                name: "blk.0.ffn_up.weight",
                dims: &[(ONE_GIB / 4) as u64],
                ggml_type: GgmlType::F32,
                payload: &payload,
            }],
        )?;
        drop(payload);

        // SAFETY: `gguf_path` is owned exclusively by `dir` and never modified after write.
        let gguf_map = unsafe { ShardedGgufFile::open(&gguf_path)?.into_read_only_map() }?;
        let tensor_loc = gguf_map.tensor_slice("blk.0.ffn_up.weight")?;
        assert_eq!(tensor_loc.byte_len(), ONE_GIB);

        // Compile the wave32 streaming-read kernel once to verify GPU-side reads over the
        // registered read-only GGUF tensor slice across two independent registration cycles.
        let unit = arena_stream_read_kernel_unit()?;
        let compiler = HiprtcCompiler::new();
        let compiled = compiler.compile(
            &unit,
            hip.profile().target().id(),
            &CompileOptions::engine().with_prelude(HIP_PRELUDE),
        )?;
        let module = hip.load_module(&compiled)?;
        let read_fn = hip.function(module, c"fwe_hip_arena_stream_read_u64x2")?;
        let grid_blocks: u32 = hip.arena_stream_grid_blocks();
        let partials_bytes = (grid_blocks as usize) * 8;
        let d_partials = hip.alloc_device(partials_bytes)?;

        // Read-only `DevicePtr` forgery over a writable device buffer must be rejected by `free_device`.
        let ro_view = DevicePtr::new_read_only(d_partials.raw(), d_partials.byte_len())?;
        assert!(hip.free_device(ro_view).is_err());

        let verify_cycle = |backend: &mut HipBackend,
                            peer_backend: &mut HipBackend|
         -> Result<(u64, u64), BackendError> {
            let reg = gguf_map.register_shards(backend)?;
            // Unregister even when a step fails, so a red run's accounting distinguishes a
            // registration leak from a digest mismatch.
            let measured: Result<(u64, u64), BackendError> =
                (|backend: &mut HipBackend, peer_backend: &mut HipBackend| {
                    // 1. Same-handle overlap check fails loudly.
                    assert!(gguf_map.register_shards(backend).is_err());
                    // 2. Peer-handle `hipHostRegister` over an already-mapped KFD range fails loudly
                    //    at the ROCm runtime without falling back to `alloc_device` and rolls back
                    //    byte accounting.
                    assert!(gguf_map.register_shards(peer_backend).is_err());
                    assert_eq!(peer_backend.memory_plan().registered_host_bytes(), 0);
                    assert_eq!(peer_backend.memory_plan().device_bytes(), 0);

                    let tensor_ptr = gguf_map.registered_tensor_ptr(&reg, tensor_loc)?;
                    assert!(tensor_ptr.is_read_only());

                    // Forging a writable `DevicePtr` over the registered GGUF address must be rejected.
                    let forged_rw = DevicePtr::new(tensor_ptr.raw(), 64)?;
                    assert!(
                        backend
                            .launch(
                                read_fn,
                                [1, 1, 1],
                                [256, 1, 1],
                                0,
                                &[
                                    KernelArg::DevPtr(forged_rw),
                                    KernelArg::DevPtr(d_partials),
                                    KernelArg::U64(4),
                                ],
                                StreamHandle::DEFAULT,
                            )
                            .is_err()
                    );

                    backend.launch(
                        read_fn,
                        [grid_blocks, 1, 1],
                        [256, 1, 1],
                        0,
                        &[
                            KernelArg::DevPtr(tensor_ptr),
                            KernelArg::DevPtr(d_partials),
                            KernelArg::U64((ONE_GIB / 16) as u64),
                        ],
                        StreamHandle::DEFAULT,
                    )?;
                    backend.synchronize(StreamHandle::DEFAULT)?;
                    let mut host_partials = vec![0_u8; partials_bytes];
                    backend.copy_device_to_host(d_partials, &mut host_partials)?;
                    let gpu_xor = reduce_partials_xor(&host_partials);

                    let fnv_digest = backend.readback_digest(tensor_ptr, ONE_GIB)?;
                    Ok((gpu_xor, fnv_digest))
                })(backend, peer_backend);
            let unregistered = reg.unregister(backend);
            let (xor, fnv) = match measured {
                Ok(values) => values,
                Err(err) => return Err(rollback_error_or(err, unregistered)),
            };
            unregistered?;
            Ok((xor, fnv))
        };

        let (xor1, fnv1) = verify_cycle(&mut hip, &mut second_hip)?;
        let (xor2, fnv2) = verify_cycle(&mut hip, &mut second_hip)?;
        hip.free_device(d_partials)?;

        assert_eq!(xor1, expected_xor);
        assert_eq!(xor2, expected_xor);
        assert_eq!(fnv1, expected_fnv);
        assert_eq!(fnv2, expected_fnv);
        assert_eq!(hip.memory_plan().registered_host_bytes(), 0);
        Ok(())
    }

    #[test]
    fn coarse_weight_arena_and_explicit_host_kinds_roundtrip_and_stream_4gib()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = DEVICE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hip = HipBackend::initialize()?;
        if hip.profile().target().unified_memory() {
            assert!(hip.l2_cache_bytes() > 0);
        }

        // Verify explicit `HostKind::{Pinned, Coherent, Mapped}` allocations.
        let h_pinned = hip.alloc_host(4096, HostKind::Pinned)?;
        assert!(h_pinned.mapped_device_ptr().is_none());
        hip.host_slice_mut(h_pinned)?[..8]
            .copy_from_slice(&0x0102_0304_0506_0708_u64.to_le_bytes());
        assert_eq!(
            &hip.host_slice(h_pinned)?[..8],
            &0x0102_0304_0506_0708_u64.to_le_bytes()
        );

        let h_coherent = hip.alloc_host(4096, HostKind::Coherent)?;
        let coh_ptr = h_coherent
            .mapped_device_ptr()
            .ok_or("Coherent HostBuffer must carry mapped DevicePtr")?;
        let coh_bytes = [0xa5_u8; 256];
        hip.host_slice_mut(h_coherent)?[..256].copy_from_slice(&coh_bytes);
        assert_eq!(
            hip.readback_digest(coh_ptr, 256)?,
            fork_fnv1a64_bytes(&coh_bytes)
        );

        let h_mapped = hip.alloc_host(4096, HostKind::Mapped)?;
        let map_ptr = h_mapped
            .mapped_device_ptr()
            .ok_or("Mapped HostBuffer must carry mapped DevicePtr")?;
        let map_bytes = [0x3c_u8; 256];
        hip.host_slice_mut(h_mapped)?[..256].copy_from_slice(&map_bytes);
        assert_eq!(
            hip.readback_digest(map_ptr, 256)?,
            fork_fnv1a64_bytes(&map_bytes)
        );

        hip.free_host(h_pinned)?;
        hip.free_host(h_coherent)?;
        hip.free_host(h_mapped)?;
        assert_eq!(hip.memory_plan().host_pinned_bytes(), 0);

        // Verify coarse-grained weight arena bump sub-allocation, unallocated/post-reset rejection,
        // and read-only enforcement.
        let arena_base = hip.init_weight_arena(1024 * 1024)?;
        assert!(hip.init_weight_arena(4096).is_err());
        // Empty arena (`used_bytes == 0`) rejects readback before slices are populated.
        assert!(hip.readback_digest(arena_base.slice(0, 64)?, 64).is_err());
        if hip.profile().target().unified_memory() {
            assert_eq!(hip.weight_arena_is_direct_host_writable(), Some(true));
        }
        let s1 = [0x7e_u8; 300];
        let s2 = [0x19_u8; 512];
        let p1 = hip.alloc_weight_slice(&s1)?;
        let p2 = hip.alloc_weight_slice(&s2)?;
        assert!(p1.is_read_only() && p2.is_read_only());
        assert_eq!(
            (p2.raw() - p1.raw()) as usize,
            DEFAULT_WEIGHT_ARENA_ALIGN * 2
        );
        assert_eq!(hip.readback_digest(p1, s1.len())?, fork_fnv1a64_bytes(&s1));
        assert_eq!(hip.readback_digest(p2, s2.len())?, fork_fnv1a64_bytes(&s2));
        // Unallocated tail past `used_bytes` is rejected.
        assert!(
            hip.readback_digest(arena_base.slice(4096, 64)?, 64)
                .is_err()
        );
        // `reset_weight_arena()` invalidates pre-reset slice `p1`.
        hip.reset_weight_arena()?;
        assert!(hip.readback_digest(p1, s1.len()).is_err());
        // Unified coarse-grain bytes are populate-once, so a post-reset allocation over the
        // populated prefix is rejected instead of serving GPU-stale lines.
        if hip.profile().target().unified_memory() {
            assert!(hip.alloc_weight_slice(&s1).is_err());
        }
        hip.free_weight_arena()?;
        assert_eq!(hip.memory_plan().weight_arena_bytes(), 0);

        // Verify 4 GiB coarse-grained weight arena streaming read and exact XOR digest.
        let bench = hip.bench_weight_arena_streaming_read(FOUR_GIB, 5)?;
        assert_eq!(bench.xor_digest, EXPECTED_4GIB_XOR_DIGEST);
        // The floor presumes the baseline window's device and clocks; other healthy devices or
        // clock states set FWE_HIP_ARENA_BASELINE_GBPS to that window's measured value instead of
        // failing a passing read.
        let baseline_gbps = match std::env::var("FWE_HIP_ARENA_BASELINE_GBPS") {
            Ok(value) => {
                let parsed: f64 = value.trim().parse().map_err(|_| {
                    BackendError::InvalidCapability(
                        "FWE_HIP_ARENA_BASELINE_GBPS must parse as a GB/s number",
                    )
                })?;
                if !parsed.is_finite() || parsed <= 0.0 {
                    return Err(BackendError::InvalidCapability(
                        "FWE_HIP_ARENA_BASELINE_GBPS must be a positive GB/s number",
                    )
                    .into());
                }
                parsed
            }
            Err(_) => BASELINE_ARENA_STREAM_GBPS,
        };
        let bandwidth_floor_gbps = baseline_gbps * 0.95;
        assert!(
            bench.best_gbps >= bandwidth_floor_gbps,
            "GPU streaming bandwidth {:.2} GB/s is more than five percent below the {:.2} GB/s baseline; \
             the floor presumes a quiet GPU inside the process-local test lock, so re-run in a dedicated \
             measurement window before treating this as a device fault",
            bench.best_gbps,
            baseline_gbps
        );
        println!(
            "HIP_WEIGHT_ARENA_STREAM bytes={} passes={} median_gbps={:.2} best_gbps={:.2} baseline_gbps={:.2} pct_of_baseline={:.1} digest={:016x} order_id={}",
            bench.bytes,
            bench.passes,
            bench.median_gbps,
            bench.best_gbps,
            baseline_gbps,
            bench.best_gbps / baseline_gbps * 100.0,
            bench.xor_digest,
            bench.order_id
        );
        Ok(())
    }

    #[test]
    fn glm_mmvq_gemv_rows_match_ieee_lane32_bits_across_k_and_batch()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = DEVICE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hip = HipBackend::initialize()?;

        let compiler = HiprtcCompiler::new();
        let opts = CompileOptions::engine().with_prelude(HIP_PRELUDE);
        let compiled = compiler.compile(&GLM_MMVQ_UNIT, hip.profile().target().id(), &opts)?;
        let module = hip.load_module(&compiled)?;
        let quantize_fn = hip.function(module, c"fwe_glm_quantize_q8_1")?;
        let q8_0_fn = hip.function(module, c"fwe_glm_gemv_q8_0_k_col")?;
        let q4_k_fn = hip.function(module, c"fwe_glm_gemv_q4_k_k_col")?;
        let q5_k_fn = hip.function(module, c"fwe_glm_gemv_q5_k_k_col")?;
        let q6_k_fn = hip.function(module, c"fwe_glm_gemv_q6_k_k_col")?;
        let q2_k_fn = hip.function(module, c"fwe_glm_gemv_q2_k_k_col")?;
        let q3_k_fn = hip.function(module, c"fwe_glm_gemv_q3_k_k_col")?;
        let iq2_xs_fn = hip.function(module, c"fwe_glm_gemv_iq2_xs_k_col")?;
        let iq3_xxs_fn = hip.function(module, c"fwe_glm_gemv_iq3_xxs_k_col")?;
        let iq4_xs_fn = hip.function(module, c"fwe_glm_gemv_iq4_xs_k_col")?;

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
        let mut y_q8_1 = vec![0_u8; MAX_K * y_row_bytes];
        for c in 0..MAX_K {
            quantize_q8_1_row(
                &acts[c * IN_DIM..(c + 1) * IN_DIM],
                &mut y_q8_1[c * y_row_bytes..(c + 1) * y_row_bytes],
            )?;
        }

        let x_bytes: Vec<u8> = acts.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_host = hip.alloc_host(x_bytes.len(), HostKind::Coherent)?;
        hip.host_slice_mut(x_host)?.copy_from_slice(&x_bytes);
        let x_ptr = x_host
            .mapped_device_ptr()
            .ok_or(BackendError::InvalidCapability(
                "Q8_1 quantization inputs require a device-mapped coherent host buffer",
            ))?;
        let y_host = hip.alloc_host(y_q8_1.len(), HostKind::Coherent)?;
        let y_ptr = y_host
            .mapped_device_ptr()
            .ok_or(BackendError::InvalidCapability(
                "GEMV activations require a device-mapped coherent host buffer",
            ))?;

        let nb = (IN_DIM / 32) as u32;
        for &k in &[1_usize, 3, MAX_K] {
            hip.host_slice_mut(y_host)?.fill(0xa5);
            hip.launch(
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
            hip.synchronize(StreamHandle::DEFAULT)?;
            assert_eq!(
                &hip.host_slice(y_host)?[..k * y_row_bytes],
                &y_q8_1[..k * y_row_bytes],
                "fwe_glm_quantize_q8_1 differed from quantize_q8_1_row at k={k}"
            );
        }

        // Verify non-finite and binary16-overflow blocks emit deterministic 0x7e00 headers.
        let mut nf_acts = vec![1.0_f32; 96];
        nf_acts[19] = f32::NAN;
        nf_acts[32 + 7] = f32::INFINITY;
        nf_acts[64 + 3] = 1.0e8_f32;
        let nf_in_bytes: Vec<u8> = nf_acts.iter().flat_map(|v| v.to_le_bytes()).collect();
        let nf_in_host = hip.alloc_host(nf_in_bytes.len(), HostKind::Coherent)?;
        hip.host_slice_mut(nf_in_host)?
            .copy_from_slice(&nf_in_bytes);
        let nf_in_ptr = nf_in_host
            .mapped_device_ptr()
            .ok_or(BackendError::InvalidCapability(
                "Q8_1 non-finite inputs require a device-mapped coherent host buffer",
            ))?;
        let nf_out_host = hip.alloc_host(3 * Q8_1_BLOCK_BYTES, HostKind::Coherent)?;
        hip.host_slice_mut(nf_out_host)?.fill(0xa5);
        let nf_out_ptr = nf_out_host
            .mapped_device_ptr()
            .ok_or(BackendError::InvalidCapability(
                "Q8_1 non-finite outputs require a device-mapped coherent host buffer",
            ))?;
        hip.launch(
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
        hip.synchronize(StreamHandle::DEFAULT)?;
        for blk in hip
            .host_slice(nf_out_host)?
            .as_chunks::<Q8_1_BLOCK_BYTES>()
            .0
        {
            assert_eq!(&blk[0..4], &[0x00, 0x7e, 0x00, 0x7e]);
            assert_eq!(&blk[4..Q8_1_BLOCK_BYTES], &[0_u8; 32]);
            assert_eq!(Q81Block::from_array(blk), Err(QuantError::NonFiniteInput));
        }
        hip.free_host(nf_out_host)?;
        hip.free_host(nf_in_host)?;

        let iq2_grid_bytes: Vec<u8> = fwe_core::ggml_quant::IQ2XS_GRID
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let iq3_grid_bytes: Vec<u8> = fwe_core::ggml_quant::IQ3XXS_GRID
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let iq2_grid_host = hip.alloc_host(iq2_grid_bytes.len(), HostKind::Coherent)?;
        hip.host_slice_mut(iq2_grid_host)?
            .copy_from_slice(&iq2_grid_bytes);
        let iq2_grid_ptr =
            iq2_grid_host
                .mapped_device_ptr()
                .ok_or(BackendError::InvalidCapability(
                    "the IQ2_XS grid requires a device-mapped coherent host buffer",
                ))?;
        let iq3_grid_host = hip.alloc_host(iq3_grid_bytes.len(), HostKind::Coherent)?;
        hip.host_slice_mut(iq3_grid_host)?
            .copy_from_slice(&iq3_grid_bytes);
        let iq3_grid_ptr =
            iq3_grid_host
                .mapped_device_ptr()
                .ok_or(BackendError::InvalidCapability(
                    "the IQ3_XXS grid requires a device-mapped coherent host buffer",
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
                    fwe_core::ggml_quant::write_block_scale_headers(qtype, sb, scale_f16, 0x2800);
                }
            }
            let w_host = hip.alloc_host(raw.len(), HostKind::Coherent)?;
            hip.host_slice_mut(w_host)?.copy_from_slice(&raw);
            let w_ptr = w_host
                .mapped_device_ptr()
                .ok_or(BackendError::InvalidCapability(
                    "GEMV weights require a device-mapped coherent host buffer",
                ))?;
            let d_out = hip.alloc_device(MAX_K * OUT_DIM * 4)?;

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
                    KernelArg::DevPtr(d_out),
                    KernelArg::U32(IN_DIM as u32),
                    KernelArg::U32(OUT_DIM as u32),
                    KernelArg::U32(k as u32),
                ];
                if weight == IeeeDotWeight::Iq2Xs {
                    args.insert(1, KernelArg::DevPtr(iq2_grid_ptr));
                } else if weight == IeeeDotWeight::Iq3Xxs {
                    args.insert(1, KernelArg::DevPtr(iq3_grid_ptr));
                }
                hip.launch(
                    func,
                    [(OUT_DIM as u32).div_ceil(rows_per_block), 1, 1],
                    [32, rows_per_block, 1],
                    0,
                    &args,
                    StreamHandle::DEFAULT,
                )?;
                hip.synchronize(StreamHandle::DEFAULT)?;
                let mut host_out = vec![0_u8; out_bytes];
                hip.copy_device_to_host(d_out, &mut host_out)?;
                let got: Vec<f32> = host_out
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|w| f32::from_le_bytes(*w))
                    .collect();

                for c in 0..k {
                    let y_col = &y_q8_1[c * y_row_bytes..(c + 1) * y_row_bytes];
                    for r in 0..OUT_DIM {
                        let row_slice = &raw[r * row_bytes..(r + 1) * row_bytes];
                        let expected = vec_dot_ieee_lane32(weight, row_slice, y_col)?;
                        let got_bits = got[c * OUT_DIM + r].to_bits();
                        assert_eq!(
                            got_bits,
                            expected.to_bits(),
                            "{qtype:?} k={k} column {c} row {r}: device bits differ from the IeeeLane32 row dot"
                        );
                        // Cross-launch invariance is asserted on column 0; every column's
                        // batched bits already equal its own k-independent host dot above.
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

            // Negative control: comparing against a neighbouring column's activation rows must
            // differ on some row, so the bit-equality gate cannot pass on swapped data.
            let mut swapped_differs = false;
            for r in 0..OUT_DIM {
                let row_slice = &raw[r * row_bytes..(r + 1) * row_bytes];
                let wrong =
                    vec_dot_ieee_lane32(weight, row_slice, &y_q8_1[y_row_bytes..2 * y_row_bytes])?;
                if wrong.to_bits() != single_row_out[r] {
                    swapped_differs = true;
                }
            }
            assert!(
                swapped_differs,
                "{qtype:?}: swapped-column reference matched everywhere; the gate cannot fail"
            );

            hip.free_device(d_out)?;
            hip.free_host(w_host)?;
        }
        hip.free_host(y_host)?;
        hip.free_host(x_host)?;
        hip.free_host(iq2_grid_host)?;
        hip.free_host(iq3_grid_host)?;
        assert_eq!(hip.memory_plan().registered_host_bytes(), 0);
        Ok(())
    }

    #[test]
    fn glm_small_device_kernels_match_ieee_glm5_ops_bit_for_bit()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = DEVICE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hip = HipBackend::initialize()?;
        let compiler = HiprtcCompiler::new();
        let target_id = hip.profile().target().id().to_owned();
        fwe_backend_gpu_kernels::device_suite::verify_glm_small_device_kernels(
            &mut hip,
            &compiler,
            &target_id,
            HIP_PRELUDE,
            HostKind::Coherent,
        )?;
        assert_eq!(hip.memory_plan().host_pinned_bytes(), 0);
        Ok(())
    }

    #[test]
    fn glm_kda_device_kernels_match_ieee_kda_bit_for_bit() -> Result<(), Box<dyn std::error::Error>>
    {
        let _lock = DEVICE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hip = HipBackend::initialize()?;
        let compiler = HiprtcCompiler::new();
        let target_id = hip.profile().target().id().to_owned();
        fwe_backend_gpu_kernels::device_suite::verify_glm_kda_device_kernels(
            &mut hip,
            &compiler,
            &target_id,
            HIP_PRELUDE,
            HostKind::Coherent,
        )?;
        assert_eq!(hip.memory_plan().host_pinned_bytes(), 0);
        Ok(())
    }

    #[test]
    fn glm_mla_indexer_device_kernels_match_ieee_mla_indexer_bit_for_bit()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = DEVICE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hip = HipBackend::initialize()?;
        let compiler = HiprtcCompiler::new();
        let target_id = hip.profile().target().id().to_owned();
        fwe_backend_gpu_kernels::device_suite::verify_glm_mla_indexer_device_kernels(
            &mut hip,
            &compiler,
            &target_id,
            HIP_PRELUDE,
            HostKind::Coherent,
        )?;
        assert_eq!(hip.memory_plan().host_pinned_bytes(), 0);
        Ok(())
    }

    #[test]
    fn glm_moe_and_int8_tile_device_kernels_match_ieee_int8_tile_bit_for_bit()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = DEVICE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hip = HipBackend::initialize()?;
        let compiler = HiprtcCompiler::new();
        let target_id = hip.profile().target().id().to_owned();
        fwe_backend_gpu_kernels::device_suite::verify_glm_moe_and_int8_tile_device_kernels(
            &mut hip,
            &compiler,
            &target_id,
            HIP_PRELUDE,
            HostKind::Coherent,
        )?;
        assert_eq!(hip.memory_plan().host_pinned_bytes(), 0);
        Ok(())
    }
}
