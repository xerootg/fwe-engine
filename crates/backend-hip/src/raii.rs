//! Safe RAII wrappers for HIP primary contexts, device arenas, explicit-coherence host buffers,
//! registered read-only host regions, streams, and `hipRTC` ELF code-object modules.

use core::ffi::{c_char, c_int, c_uint, c_void};
use std::ffi::CStr;
use std::sync::Arc;

use fwe_core::backend::{BackendError, CompiledModule, DevicePtr, HostKind, SharedHostRegion};

use crate::hiprtc::GfxArch;
use crate::sys::{
    HIP_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED, HIP_DEVICE_ATTRIBUTE_INTEGRATED,
    HIP_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, HIP_DEVICE_ATTRIBUTE_WARP_SIZE,
    HIP_DEVICE_PROP_GCN_ARCH_NAME_LEN, HIP_DEVICE_PROP_GCN_ARCH_NAME_OFFSET,
    HIP_DEVICE_PROP_R0600_BYTES, HIP_HOST_MALLOC_COHERENT, HIP_HOST_MALLOC_MAPPED,
    HIP_HOST_MALLOC_NON_COHERENT, HIP_HOST_MALLOC_PORTABLE, HIP_HOST_REGISTER_MAPPED,
    HIP_HOST_REGISTER_PORTABLE, HIP_HOST_REGISTER_READ_ONLY, HIP_LAUNCH_PARAM_BUFFER_POINTER,
    HIP_LAUNCH_PARAM_BUFFER_SIZE, HIP_LAUNCH_PARAM_END, HIP_STREAM_NON_BLOCKING, HIP_SUCCESS,
    HipContext as RawHipContext, HipDevice, HipError, HipFunction, HipModule as RawHipModule,
    HipRuntimeApi, HipStream as RawHipStream,
};

fn check_hip(res: HipError, msg: &'static str) -> Result<(), BackendError> {
    if res == HIP_SUCCESS {
        Ok(())
    } else {
        Err(BackendError::HardwareUnavailable(msg))
    }
}

/// RAII primary HIP context retaining `libamdhip64.so.7` for its lifetime.
#[derive(Debug)]
pub struct HipContext {
    api: Arc<HipRuntimeApi>,
    device: HipDevice,
    ctx: RawHipContext,
    device_name: String,
    arch: GfxArch,
    warp_size: u32,
    shared_bytes_per_block: usize,
    unified_memory: bool,
    host_register_supported: bool,
}

// SAFETY: HIP primary contexts are thread-safe when bound via `hipCtxSetCurrent`.
unsafe impl Send for HipContext {}
unsafe impl Sync for HipContext {}

impl HipContext {
    /// Initializes the HIP runtime, queries wave32 device properties, refuses wave64 devices, and
    /// retains the primary context on `device_ordinal`.
    pub fn retain(device_ordinal: usize) -> Result<Arc<Self>, BackendError> {
        let api = Arc::new(HipRuntimeApi::load()?);
        // SAFETY: `hipInit(0)` initializes the HIP runtime.
        check_hip(unsafe { (api.hip_init)(0) }, "hipInit failed")?;

        let mut count: c_int = 0;
        // SAFETY: valid out pointer.
        check_hip(
            unsafe { (api.hip_get_device_count)(&mut count) },
            "hipGetDeviceCount failed",
        )?;
        let ordinal_i32 = c_int::try_from(device_ordinal)
            .map_err(|_| BackendError::InvalidCapability("HIP device ordinal overflow"))?;
        if count <= 0 || ordinal_i32 >= count {
            return Err(BackendError::HardwareUnavailable(
                "requested HIP device ordinal not found",
            ));
        }

        let mut device: HipDevice = 0;
        // SAFETY: valid out pointer and `ordinal_i32 < count`.
        check_hip(
            unsafe { (api.hip_device_get)(&mut device, ordinal_i32) },
            "hipDeviceGet failed",
        )?;

        let mut name_buf = [0u8; 256];
        // SAFETY: `name_buf` is 256 writable bytes.
        check_hip(
            unsafe {
                (api.hip_device_get_name)(
                    name_buf.as_mut_ptr().cast::<c_char>(),
                    name_buf.len() as c_int,
                    device,
                )
            },
            "hipDeviceGetName failed",
        )?;
        let name_end = name_buf
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(name_buf.len());
        let device_name = String::from_utf8_lossy(&name_buf[..name_end])
            .trim()
            .to_owned();

        // Query `hipDeviceProp_tR0600` (1472 bytes, align 8, with tail slack for future ROCm fields)
        // to read `gcnArchName` at its verified offset 1160.
        #[repr(C, align(8))]
        struct AlignedDevicePropBuf([u8; HIP_DEVICE_PROP_R0600_BYTES + 512]);
        let mut prop_buf = AlignedDevicePropBuf([0u8; HIP_DEVICE_PROP_R0600_BYTES + 512]);
        // SAFETY: `prop_buf` is 8-byte aligned, zeroed, and >= `sizeof(hipDeviceProp_tR0600)` bytes.
        check_hip(
            unsafe {
                (api.hip_get_device_properties)(
                    prop_buf.0.as_mut_ptr().cast::<c_void>(),
                    ordinal_i32,
                )
            },
            "hipGetDevicePropertiesR0600 failed",
        )?;
        let arch_slice = &prop_buf.0[HIP_DEVICE_PROP_GCN_ARCH_NAME_OFFSET
            ..HIP_DEVICE_PROP_GCN_ARCH_NAME_OFFSET + HIP_DEVICE_PROP_GCN_ARCH_NAME_LEN];
        let arch_end = arch_slice
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(arch_slice.len());
        let arch_raw = String::from_utf8_lossy(&arch_slice[..arch_end]);
        let arch = GfxArch::parse(&arch_raw)?;

        let mut warp_raw: c_int = 0;
        let mut shared_raw: c_int = 0;
        let mut integrated_raw: c_int = 0;
        let mut host_reg_raw: c_int = 0;
        // SAFETY: valid out pointers for HIP device attribute queries.
        check_hip(
            unsafe {
                (api.hip_device_get_attribute)(
                    &mut warp_raw,
                    HIP_DEVICE_ATTRIBUTE_WARP_SIZE,
                    device,
                )
            },
            "hipDeviceGetAttribute(warpSize) failed",
        )?;
        check_hip(
            unsafe {
                (api.hip_device_get_attribute)(
                    &mut shared_raw,
                    HIP_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                    device,
                )
            },
            "hipDeviceGetAttribute(maxSharedMemoryPerBlock) failed",
        )?;
        check_hip(
            unsafe {
                (api.hip_device_get_attribute)(
                    &mut integrated_raw,
                    HIP_DEVICE_ATTRIBUTE_INTEGRATED,
                    device,
                )
            },
            "hipDeviceGetAttribute(integrated) failed",
        )?;
        check_hip(
            unsafe {
                (api.hip_device_get_attribute)(
                    &mut host_reg_raw,
                    HIP_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED,
                    device,
                )
            },
            "hipDeviceGetAttribute(hostRegisterSupported) failed",
        )?;
        if warp_raw != 32 {
            return Err(BackendError::InvalidCapability(
                "HIP device warpSize is not 32; wave64 and 16-lane devices are refused",
            ));
        }
        if shared_raw <= 0 {
            return Err(BackendError::HardwareUnavailable(
                "invalid HIP shared memory attribute reported",
            ));
        }

        let mut ctx: RawHipContext = core::ptr::null_mut();
        // SAFETY: retains the device primary context; matched by `hipDevicePrimaryCtxRelease` on Drop.
        check_hip(
            unsafe { (api.hip_device_primary_ctx_retain)(&mut ctx, device) },
            "hipDevicePrimaryCtxRetain failed",
        )?;
        let handle = Arc::new(Self {
            api,
            device,
            ctx,
            device_name,
            arch,
            warp_size: warp_raw as u32,
            shared_bytes_per_block: shared_raw as usize,
            unified_memory: integrated_raw != 0,
            host_register_supported: host_reg_raw != 0,
        });
        handle.make_current()?;
        Ok(handle)
    }

    pub fn make_current(&self) -> Result<(), BackendError> {
        // SAFETY: `self.ctx` is a retained primary context valid for `&self`.
        check_hip(
            unsafe { (self.api.hip_ctx_set_current)(self.ctx) },
            "hipCtxSetCurrent failed",
        )
    }

    #[must_use]
    pub fn api(&self) -> &HipRuntimeApi {
        &self.api
    }

    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    #[must_use]
    pub const fn arch(&self) -> &GfxArch {
        &self.arch
    }

    #[must_use]
    pub const fn warp_size(&self) -> u32 {
        self.warp_size
    }

    #[must_use]
    pub const fn shared_bytes_per_block(&self) -> usize {
        self.shared_bytes_per_block
    }

    #[must_use]
    pub const fn unified_memory(&self) -> bool {
        self.unified_memory
    }

    #[must_use]
    pub const fn host_register_supported(&self) -> bool {
        self.host_register_supported
    }

    /// Queries `(free_bytes, total_bytes)` from the HIP runtime.
    pub fn mem_info(&self) -> Result<(u64, u64), BackendError> {
        self.make_current()?;
        let mut free: usize = 0;
        let mut total: usize = 0;
        // SAFETY: valid out pointers with current HIP context.
        check_hip(
            unsafe { (self.api.hip_mem_get_info)(&mut free, &mut total) },
            "hipMemGetInfo failed",
        )?;
        Ok((free as u64, total as u64))
    }

    /// Synchronously copies `dst.len()` bytes from `src_dev_ptr` into `dst` on `stream`.
    ///
    /// # Safety
    /// `[src_dev_ptr, src_dev_ptr + dst.len())` must belong to a live device or mapped allocation
    /// in `self`.
    pub unsafe fn readback_bytes(
        &self,
        src_dev_ptr: u64,
        dst: &mut [u8],
        stream: &HipStream,
    ) -> Result<(), BackendError> {
        if dst.is_empty() {
            return stream.synchronize();
        }
        let src_raw = usize::try_from(src_dev_ptr)
            .map_err(|_| BackendError::InvalidCapability("HIP device pointer overflow"))?
            as *mut c_void;
        self.make_current()?;
        // SAFETY: caller guarantees `[src_raw, src_raw + dst.len())` is valid device memory, and
        // `dst` stays alive across the immediate `stream.synchronize()` below.
        let copy_res = check_hip(
            unsafe {
                (self.api.hip_memcpy_d_to_h_async)(
                    dst.as_mut_ptr().cast::<c_void>(),
                    src_raw,
                    dst.len(),
                    stream.raw(),
                )
            },
            "hipMemcpyDtoHAsync failed",
        );
        let sync_res = stream.synchronize();
        copy_res?;
        sync_res
    }
}

impl Drop for HipContext {
    fn drop(&mut self) {
        // SAFETY: balances `hipDevicePrimaryCtxRetain` from `HipContext::retain`.
        unsafe {
            let _ = (self.api.hip_device_primary_ctx_release)(self.device);
        }
    }
}

/// RAII non-blocking HIP execution stream (`hipStreamCreateWithFlags` / `hipStreamDestroy`).
#[derive(Debug)]
pub struct HipStream {
    ctx: Arc<HipContext>,
    raw: RawHipStream,
}

// SAFETY: HIP stream handles are thread-safe under bound contexts.
unsafe impl Send for HipStream {}
unsafe impl Sync for HipStream {}

impl HipStream {
    pub fn new(ctx: Arc<HipContext>) -> Result<Self, BackendError> {
        ctx.make_current()?;
        let mut raw: RawHipStream = core::ptr::null_mut();
        // SAFETY: valid out pointer with active HIP context.
        check_hip(
            unsafe { (ctx.api().hip_stream_create_with_flags)(&mut raw, HIP_STREAM_NON_BLOCKING) },
            "hipStreamCreateWithFlags failed",
        )?;
        Ok(Self { ctx, raw })
    }

    #[must_use]
    pub const fn raw(&self) -> RawHipStream {
        self.raw
    }

    pub fn synchronize(&self) -> Result<(), BackendError> {
        self.ctx.make_current()?;
        // SAFETY: `self.raw` is a live HIP stream.
        check_hip(
            unsafe { (self.ctx.api().hip_stream_synchronize)(self.raw) },
            "hipStreamSynchronize failed",
        )
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        // SAFETY: drains in-flight stream work before buffers/modules drop, then destroys once.
        unsafe {
            let _ = (self.ctx.api().hip_stream_synchronize)(self.raw);
            let _ = (self.ctx.api().hip_stream_destroy)(self.raw);
        }
    }
}

/// RAII device memory allocation (`hipMalloc` / `hipFree`).
#[derive(Debug)]
pub struct HipBuffer {
    ctx: Arc<HipContext>,
    ptr: u64,
    byte_len: usize,
}

// SAFETY: Device allocation is uniquely owned by `HipBuffer`.
unsafe impl Send for HipBuffer {}
unsafe impl Sync for HipBuffer {}

impl HipBuffer {
    pub fn alloc(ctx: Arc<HipContext>, byte_len: usize) -> Result<Self, BackendError> {
        if byte_len == 0 {
            return Err(BackendError::InvalidCapability(
                "HIP device allocation byte_len must be > 0",
            ));
        }
        ctx.make_current()?;
        let mut raw: *mut c_void = core::ptr::null_mut();
        // SAFETY: valid out pointer with active HIP context.
        check_hip(
            unsafe { (ctx.api().hip_malloc)(&mut raw, byte_len) },
            "hipMalloc failed",
        )?;
        if raw.is_null() {
            return Err(BackendError::HardwareUnavailable(
                "hipMalloc returned null device pointer",
            ));
        }
        Ok(Self {
            ctx,
            ptr: raw as usize as u64,
            byte_len,
        })
    }

    #[must_use]
    pub const fn device_ptr(&self) -> u64 {
        self.ptr
    }

    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }
}

impl Drop for HipBuffer {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        // SAFETY: `self.ptr` was allocated by `hipMalloc` and is freed once before `self.ctx` drops.
        unsafe {
            let _ = (self.ctx.api().hip_free)(self.ptr as usize as *mut c_void);
        }
    }
}

/// RAII host allocation (`hipHostMalloc` / `hipHostFree`) using explicit coherence flags
/// (never `hipHostMallocDefault`).
#[derive(Debug)]
pub struct HipHostAllocation {
    ctx: Arc<HipContext>,
    ptr: *mut u8,
    byte_len: usize,
    mapped_dev_ptr: Option<DevicePtr>,
}

// SAFETY: Host allocation is uniquely owned by `HipHostAllocation`.
unsafe impl Send for HipHostAllocation {}
unsafe impl Sync for HipHostAllocation {}

impl HipHostAllocation {
    /// Maps [`HostKind`] to explicit `hipHostMalloc` coherence/mapping flags (`hipHostMallocDefault`
    /// is never used).
    #[must_use]
    pub const fn flags_for_kind(kind: HostKind) -> c_uint {
        match kind {
            HostKind::Pinned => HIP_HOST_MALLOC_PORTABLE | HIP_HOST_MALLOC_NON_COHERENT,
            HostKind::Coherent => HIP_HOST_MALLOC_PORTABLE | HIP_HOST_MALLOC_COHERENT,
            HostKind::Mapped => {
                HIP_HOST_MALLOC_PORTABLE | HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_COHERENT
            }
        }
    }

    pub fn alloc(
        ctx: Arc<HipContext>,
        byte_len: usize,
        kind: HostKind,
    ) -> Result<Self, BackendError> {
        if byte_len == 0 {
            return Err(BackendError::InvalidCapability(
                "HIP host allocation byte_len must be > 0",
            ));
        }
        let flags = Self::flags_for_kind(kind);
        ctx.make_current()?;
        let mut raw: *mut c_void = core::ptr::null_mut();
        // SAFETY: valid out pointer with active HIP context and explicit coherence flags.
        check_hip(
            unsafe { (ctx.api().hip_host_malloc)(&mut raw, byte_len, flags) },
            "hipHostMalloc failed",
        )?;
        if raw.is_null() {
            return Err(BackendError::HardwareUnavailable(
                "hipHostMalloc returned null pointer",
            ));
        }
        // SAFETY: `raw` owns `byte_len` writable bytes.
        unsafe {
            core::ptr::write_bytes(raw.cast::<u8>(), 0, byte_len);
        }
        let mapped_dev_ptr = if kind == HostKind::Mapped {
            let mut dptr: *mut c_void = core::ptr::null_mut();
            // SAFETY: `raw` was allocated with `HIP_HOST_MALLOC_MAPPED`.
            let rc = unsafe { (ctx.api().hip_host_get_device_pointer)(&mut dptr, raw, 0) };
            if rc != HIP_SUCCESS || dptr.is_null() {
                // SAFETY: free `raw` on error before returning.
                unsafe {
                    let _ = (ctx.api().hip_host_free)(raw);
                }
                return Err(BackendError::HardwareUnavailable(
                    "hipHostGetDevicePointer failed",
                ));
            }
            match DevicePtr::new(dptr as usize as u64, byte_len) {
                Ok(dp) => Some(dp),
                Err(err) => {
                    // SAFETY: free `raw` before propagating error.
                    unsafe {
                        let _ = (ctx.api().hip_host_free)(raw);
                    }
                    return Err(err);
                }
            }
        } else {
            None
        };
        Ok(Self {
            ctx,
            ptr: raw.cast::<u8>(),
            byte_len,
            mapped_dev_ptr,
        })
    }

    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    #[must_use]
    pub const fn mapped_device_ptr(&self) -> Option<DevicePtr> {
        self.mapped_dev_ptr
    }

    /// Host byte slice of this allocation.
    ///
    /// # Safety
    /// Caller must synchronize any concurrent device accesses on active streams first.
    #[must_use]
    pub unsafe fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is initialized for `self.byte_len` bytes and caller synchronized streams.
        unsafe { core::slice::from_raw_parts(self.ptr, self.byte_len) }
    }

    /// Mutable host byte slice of this allocation.
    ///
    /// # Safety
    /// Caller must synchronize any concurrent device accesses on active streams first.
    #[must_use]
    pub unsafe fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` grants exclusive host access to `self.byte_len` bytes.
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.byte_len) }
    }
}

impl Drop for HipHostAllocation {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        // SAFETY: `self.ptr` was allocated by `hipHostMalloc` and is freed once.
        unsafe {
            let _ = (self.ctx.api().hip_host_free)(self.ptr.cast::<c_void>());
        }
    }
}

/// RAII read-only registered host byte range (`hipHostRegister` / `hipHostUnregister`) keeping its
/// backing [`SharedHostRegion`] alive until unregistered.
pub struct HipRegisteredRegion {
    ctx: Arc<HipContext>,
    host_addr: usize,
    byte_len: usize,
    dev_ptr: DevicePtr,
    _owner: SharedHostRegion,
}

impl core::fmt::Debug for HipRegisteredRegion {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HipRegisteredRegion")
            .field("host_addr", &self.host_addr)
            .field("byte_len", &self.byte_len)
            .field("dev_ptr", &self.dev_ptr)
            .finish()
    }
}

// SAFETY: Holds thread-safe `Arc<HipContext>` and `Send + Sync` `SharedHostRegion`.
unsafe impl Send for HipRegisteredRegion {}
unsafe impl Sync for HipRegisteredRegion {}

impl HipRegisteredRegion {
    pub fn register_range(
        ctx: Arc<HipContext>,
        host_addr: usize,
        byte_len: usize,
        region: SharedHostRegion,
    ) -> Result<Self, BackendError> {
        if host_addr == 0 || byte_len == 0 {
            return Err(BackendError::InvalidCapability(
                "registered HIP host region cannot be null or empty",
            ));
        }
        if !ctx.host_register_supported() {
            return Err(BackendError::HardwareUnavailable(
                "HIP device does not support hipHostRegister",
            ));
        }
        let raw_ptr = host_addr as *mut c_void;
        ctx.make_current()?;
        // SAFETY: `[host_addr, host_addr + byte_len)` is backed by `region`, mapped read-only
        // (`HIP_HOST_REGISTER_READ_ONLY`), and kept alive in `Self` until `hipHostUnregister`.
        check_hip(
            unsafe {
                (ctx.api().hip_host_register)(
                    raw_ptr,
                    byte_len,
                    HIP_HOST_REGISTER_PORTABLE
                        | HIP_HOST_REGISTER_MAPPED
                        | HIP_HOST_REGISTER_READ_ONLY,
                )
            },
            "hipHostRegister failed",
        )?;
        let mut dptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: `raw_ptr` was registered with `HIP_HOST_REGISTER_MAPPED`.
        let rc = unsafe { (ctx.api().hip_host_get_device_pointer)(&mut dptr, raw_ptr, 0) };
        if rc != HIP_SUCCESS || dptr.is_null() {
            // SAFETY: unregister `raw_ptr` before dropping `region`.
            unsafe {
                let _ = (ctx.api().hip_host_unregister)(raw_ptr);
            }
            return Err(BackendError::HardwareUnavailable(
                "hipHostGetDevicePointer on registered region failed",
            ));
        }
        let dev_ptr = match DevicePtr::new_read_only(dptr as usize as u64, byte_len) {
            Ok(dp) => dp,
            Err(err) => {
                // SAFETY: unregister `raw_ptr` before propagating error.
                unsafe {
                    let _ = (ctx.api().hip_host_unregister)(raw_ptr);
                }
                return Err(err);
            }
        };
        Ok(Self {
            ctx,
            host_addr,
            byte_len,
            dev_ptr,
            _owner: region,
        })
    }

    #[must_use]
    pub const fn host_addr(&self) -> usize {
        self.host_addr
    }

    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    #[must_use]
    pub const fn device_ptr(&self) -> DevicePtr {
        self.dev_ptr
    }
}

impl Drop for HipRegisteredRegion {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        // SAFETY: unregisters `host_addr` once BEFORE `self._owner` drops in struct drop order.
        unsafe {
            let _ = (self.ctx.api().hip_host_unregister)(self.host_addr as *mut c_void);
        }
    }
}

/// RAII loaded HIP ELF code-object module (`hipModuleLoadData` / `hipModuleUnload`).
#[derive(Debug)]
pub struct HipModule {
    ctx: Arc<HipContext>,
    raw: RawHipModule,
}

// SAFETY: `hipModule_t` handles are thread-safe under bound contexts.
unsafe impl Send for HipModule {}
unsafe impl Sync for HipModule {}

impl HipModule {
    /// Loads an already-compiled ELF [`CompiledModule`] into `ctx`.
    pub fn from_compiled(
        ctx: Arc<HipContext>,
        compiled: &CompiledModule,
    ) -> Result<Self, BackendError> {
        let bytes = compiled.as_bytes();
        if bytes.len() < 4 || &bytes[..4] != b"\x7fELF" {
            return Err(BackendError::InvalidCapability(
                "HIP module image passed to hipModuleLoadData must be an ELF code object",
            ));
        }
        ctx.make_current()?;
        let mut raw: RawHipModule = core::ptr::null_mut();
        // SAFETY: `bytes` is a validated non-empty ELF code object valid during `hipModuleLoadData`.
        check_hip(
            unsafe { (ctx.api().hip_module_load_data)(&mut raw, bytes.as_ptr().cast::<c_void>()) },
            "hipModuleLoadData failed",
        )?;
        Ok(Self { ctx, raw })
    }

    /// Resolves an `extern "C" __global__` kernel function by name.
    pub fn get_function(&self, name: &CStr) -> Result<HipFunction, BackendError> {
        self.ctx.make_current()?;
        let mut func: HipFunction = core::ptr::null_mut();
        // SAFETY: `self.raw` is a live module and `name` is a NUL-terminated CStr.
        check_hip(
            unsafe { (self.ctx.api().hip_module_get_function)(&mut func, self.raw, name.as_ptr()) },
            "hipModuleGetFunction failed",
        )?;
        Ok(func)
    }

    /// Launches `func` using a flat, length-bounded packed kernarg byte buffer via
    /// `HIP_LAUNCH_PARAM_BUFFER_POINTER` + `HIP_LAUNCH_PARAM_BUFFER_SIZE` + `HIP_LAUNCH_PARAM_END`.
    ///
    /// # Safety
    /// `func` must be a live `hipFunction_t` resolved from `self`, and `arg_bytes` must match
    /// `func`'s AMDHSA kernarg metadata with every embedded device pointer validated against live
    /// allocations.
    pub unsafe fn launch_3d_packed(
        &self,
        func: HipFunction,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        stream: &HipStream,
        arg_bytes: &mut [u8],
    ) -> Result<(), BackendError> {
        if grid.contains(&0) || block.contains(&0) {
            return Err(BackendError::InvalidCapability(
                "HIP kernel launch grid and block dimensions must be non-zero",
            ));
        }
        self.ctx.make_current()?;
        let mut arg_size: usize = arg_bytes.len();
        let buf_ptr: *mut c_void = if arg_size == 0 {
            core::ptr::null_mut()
        } else {
            arg_bytes.as_mut_ptr().cast::<c_void>()
        };
        let mut extra: [*mut c_void; 5] = [
            HIP_LAUNCH_PARAM_BUFFER_POINTER,
            buf_ptr,
            HIP_LAUNCH_PARAM_BUFFER_SIZE,
            core::ptr::from_mut(&mut arg_size).cast::<c_void>(),
            HIP_LAUNCH_PARAM_END,
        ];
        // SAFETY: `extra` passes the initialized `[buf_ptr, buf_ptr + arg_size)` buffer bounded by
        // `HIP_LAUNCH_PARAM_BUFFER_SIZE` and terminated by `HIP_LAUNCH_PARAM_END` (`0x03`).
        check_hip(
            unsafe {
                (self.ctx.api().hip_module_launch_kernel)(
                    func,
                    grid[0] as c_uint,
                    grid[1] as c_uint,
                    grid[2] as c_uint,
                    block[0] as c_uint,
                    block[1] as c_uint,
                    block[2] as c_uint,
                    shared_bytes as c_uint,
                    stream.raw(),
                    core::ptr::null_mut(),
                    extra.as_mut_ptr(),
                )
            },
            "hipModuleLaunchKernel failed",
        )
    }
}

impl Drop for HipModule {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        // SAFETY: `self.raw` is unloaded once before `self.ctx` drops.
        unsafe {
            let _ = (self.ctx.api().hip_module_unload)(self.raw);
        }
    }
}
