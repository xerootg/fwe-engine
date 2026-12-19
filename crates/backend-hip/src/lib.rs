//! Rust-first AMD ROCm HIP runtime facade, RAII memory arenas, and `hipRTC` compilation.
//!
//! Compiles with zero link-time ROCm dependency; when built on Linux with `--features hip`,
//! dynamically loads `libamdhip64.so.7` and `libhiprtc.so.7`, compiles the shared device `.cu`
//! units in `fwe-backend-gpu-kernels` with `HIP_PRELUDE` and `-ffp-contract=off` for the target
//! wave32 RDNA `gfx*` architecture, and implements `fwe_core::backend`'s hardware contracts.

#[forbid(unsafe_code)]
pub mod code_object;
pub mod hiprtc;
#[cfg(all(feature = "hip", target_os = "linux"))]
mod raii;
#[cfg(all(feature = "hip", target_os = "linux"))]
mod sys;

use core::ffi::CStr;
#[cfg(all(feature = "hip", target_os = "linux"))]
use std::collections::HashMap;
#[cfg(all(feature = "hip", target_os = "linux"))]
use std::sync::Arc;

use fwe_core::backend::{
    BackendError, CompiledModule, DeviceAllocator, DeviceCapabilities, DigestHook, FnHandle,
    HostBuffer, HostKind, KernelArg, Launch, MemoryTopology, ModuleHandle, SharedHostRegion,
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
use crate::code_object::{HipParamSpec, pack_hip_kernel_args, parse_code_object_kernels};
use crate::hiprtc::{GfxArch, HipTarget};
#[cfg(all(feature = "hip", target_os = "linux"))]
use crate::raii::{
    HipBuffer, HipContext, HipHostAllocation, HipModule, HipRegisteredRegion, HipStream,
};
#[cfg(all(feature = "hip", target_os = "linux"))]
use crate::sys::HipFunction;
use fwe_core::backend::DevicePtr;

/// Native GGML quantization formats compiled in the shared GPU kernel bundle for HIP execution.
pub const HIP_SUPPORTED_QUANTS: [QuantType; 10] = [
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

#[cfg(all(feature = "hip", target_os = "linux"))]
const DEFAULT_HIP_BANDWIDTH_GBPS: f64 = 256.0;
#[cfg(all(feature = "hip", target_os = "linux"))]
const DEFAULT_HIP_SRAM_BYTES: usize = 32 * 1024 * 1024;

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
            256.0,
            32 * 1024 * 1024,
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
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[derive(Debug)]
struct LiveHipState {
    // Declared first so `HipStream::drop` drains all in-flight work before buffers/modules drop.
    stream: HipStream,
    ctx: Arc<HipContext>,
    memory_budget_bytes: u64,
    allocated_bytes: u64,
    next_host_id: u64,
    device_buffers: Vec<HipBuffer>,
    host_buffers: Vec<(HostBuffer, HipHostAllocation)>,
    registered_regions: Vec<HipRegisteredRegion>,
    modules: Vec<LoadedHipModule>,
    functions: Vec<ResolvedHipFunction>,
}

/// Safe handle for an initialized AMD HIP device context, stream, and memory allocator.
#[derive(Debug)]
pub struct HipBackend {
    profile: HipDeviceProfile,
    #[cfg(all(feature = "hip", target_os = "linux"))]
    live: LiveHipState,
}

impl HipBackend {
    /// Initializes HIP device 0 using the device's currently available pool capacity.
    pub fn initialize() -> Result<Self, BackendError> {
        Self::initialize_device(0, None)
    }

    /// Initializes HIP `device_ordinal` with an explicit device memory budget (`0 < budget <= free_bytes`),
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
            let ctx = HipContext::retain(device_ordinal)?;
            let (free_bytes, total_bytes) = ctx.mem_info()?;
            if total_bytes == 0 || free_bytes == 0 {
                return Err(BackendError::HardwareUnavailable(
                    "HIP runtime reported zero device memory",
                ));
            }
            let memory_budget_bytes = match explicit_budget_bytes {
                Some(budget) => {
                    if budget > free_bytes {
                        return Err(BackendError::HardwareUnavailable(
                            "requested HIP memory_budget_bytes exceeds available free memory",
                        ));
                    }
                    budget
                }
                None => free_bytes,
            };
            let stream = HipStream::new(Arc::clone(&ctx))?;
            let target = HipTarget::new(
                ctx.arch().clone(),
                ctx.warp_size(),
                ctx.shared_bytes_per_block(),
                ctx.unified_memory(),
            )?;
            let topology = if ctx.unified_memory() {
                MemoryTopology::UnifiedWithCarveOut
            } else {
                MemoryTopology::Discrete
            };
            let capabilities = DeviceCapabilities::new(
                DeviceKind::Hip,
                format!("{} ({})", ctx.device_name(), ctx.arch()),
                topology,
                total_bytes,
                DEFAULT_HIP_BANDWIDTH_GBPS,
                DEFAULT_HIP_SRAM_BYTES,
                vec![WeightFormat::GpuWarpIq4Xs],
                HIP_SUPPORTED_QUANTS.to_vec(),
            )?;
            let profile = HipDeviceProfile {
                capabilities,
                target,
            };
            Ok(Self {
                profile,
                live: LiveHipState {
                    stream,
                    ctx,
                    memory_budget_bytes,
                    allocated_bytes: 0,
                    next_host_id: 1,
                    device_buffers: Vec::new(),
                    host_buffers: Vec::new(),
                    registered_regions: Vec::new(),
                    modules: Vec::new(),
                    functions: Vec::new(),
                },
            })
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
        let in_device = self
            .live
            .device_buffers
            .iter()
            .any(|b| range_contains(b.device_ptr(), b.byte_len(), start, end));
        let in_mapped_host = self
            .live
            .host_buffers
            .iter()
            .filter_map(|(_, h)| h.mapped_device_ptr())
            .any(|dp| range_contains(dp.raw(), dp.byte_len(), start, end));
        // Read-only registered host regions can only match read-only `DevicePtr` handles; a writable
        // `DevicePtr::new(raw, len)` forged over a registered address is rejected.
        let in_registered = self
            .live
            .registered_regions
            .iter()
            .any(|r| registered_range_matches(r.device_ptr(), ptr));
        if in_device || in_mapped_host || in_registered {
            Ok(())
        } else {
            Err(BackendError::InvalidCapability(
                "device pointer does not belong to a live HIP allocation",
            ))
        }
    }
}

#[cfg(any(test, all(feature = "hip", target_os = "linux")))]
fn range_contains(base: u64, cap_bytes: usize, start: u64, end: u64) -> bool {
    u64::try_from(cap_bytes)
        .ok()
        .and_then(|c| base.checked_add(c))
        .is_some_and(|limit| start >= base && end <= limit)
}

#[cfg(any(test, all(feature = "hip", target_os = "linux")))]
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

impl DeviceAllocator for HipBackend {
    fn alloc_device(&mut self, bytes: usize) -> Result<DevicePtr, BackendError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            let bytes_u64 = u64::try_from(bytes)
                .map_err(|_| BackendError::InvalidCapability("HIP alloc_device size overflow"))?;
            let next_used = self.live.allocated_bytes.checked_add(bytes_u64).ok_or(
                BackendError::InvalidCapability("HIP memory accounting overflow"),
            )?;
            if next_used > self.live.memory_budget_bytes {
                return Err(BackendError::HardwareUnavailable(
                    "HIP alloc_device exceeds configured memory budget",
                ));
            }
            let buf = HipBuffer::alloc(Arc::clone(&self.live.ctx), bytes)?;
            let ptr = DevicePtr::new(buf.device_ptr(), buf.byte_len())?;
            self.live.allocated_bytes = next_used;
            self.live.device_buffers.push(buf);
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
            let alloc = HipHostAllocation::alloc(Arc::clone(&self.live.ctx), bytes, kind)?;
            let id = self.live.next_host_id;
            self.live.next_host_id =
                self.live
                    .next_host_id
                    .checked_add(1)
                    .ok_or(BackendError::InvalidCapability(
                        "HIP host buffer id overflow",
                    ))?;
            let handle = HostBuffer::new(id, kind, alloc.byte_len(), alloc.mapped_device_ptr())?;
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
            if byte_len == 0 {
                return Err(BackendError::InvalidCapability(
                    "registered HIP host region cannot be empty",
                ));
            }
            let addr = slice.as_ptr() as usize;
            let end = addr
                .checked_add(byte_len)
                .ok_or(BackendError::InvalidCapability(
                    "registered HIP host address range overflow",
                ))?;
            let overlaps = self.live.registered_regions.iter().any(|existing| {
                let ex_start = existing.host_addr();
                let ex_end = ex_start.saturating_add(existing.byte_len());
                addr < ex_end && ex_start < end
            });
            if overlaps {
                return Err(BackendError::InvalidCapability(
                    "host region overlaps an already registered HIP host mapping",
                ));
            }
            let reg = HipRegisteredRegion::register_range(
                Arc::clone(&self.live.ctx),
                addr,
                byte_len,
                region,
            )?;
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
            let pos = self
                .live
                .device_buffers
                .iter()
                .position(|b| b.device_ptr() == ptr.raw() && b.byte_len() == ptr.byte_len())
                .ok_or(BackendError::InvalidCapability(
                    "free_device called with unknown or sub-sliced HIP DevicePtr",
                ))?;
            self.live.stream.synchronize()?;
            let removed = self.live.device_buffers.swap_remove(pos);
            self.live.allocated_bytes = self
                .live
                .allocated_bytes
                .saturating_sub(removed.byte_len() as u64);
            Ok(())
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
            self.live.stream.synchronize()?;
            let _ = self.live.host_buffers.swap_remove(pos);
            Ok(())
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
            self.live.stream.synchronize()?;
            let _ = self.live.registered_regions.swap_remove(pos);
            Ok(())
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
            let idx = self.live.functions.len();
            self.live.functions.push(ResolvedHipFunction {
                module_index: module.index(),
                raw,
                param_specs,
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
            let mut packed = pack_hip_kernel_args(args, &resolved.param_specs)?;
            let loaded = self
                .live
                .modules
                .get(mod_idx)
                .ok_or(BackendError::InvalidCapability(
                    "HIP module handle out of bounds",
                ))?;
            // SAFETY: `raw_fn` belongs to live `loaded.module`, `packed` matches its AMDHSA kernarg
            // layout, and every `DevPtr` in `args` was validated against live allocations in `self`.
            unsafe {
                loaded.module.launch_3d_packed(
                    raw_fn,
                    grid,
                    block,
                    shared_bytes,
                    &self.live.stream,
                    &mut packed,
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
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = (ptr, bytes);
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

        // Registered read-only mappings must refuse writable re-wrapped `DevicePtr` handles.
        let reg_ro = DevicePtr::new_read_only(0x4000, 128)?;
        let forged_rw = DevicePtr::new(0x4000, 64)?;
        let sub_ro = DevicePtr::new_read_only(0x4020, 64)?;
        assert!(registered_range_matches(reg_ro, sub_ro));
        assert!(!registered_range_matches(reg_ro, forged_rw));
        assert!(HipBackend::initialize_with_budget(0, 0).is_err());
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
