//! Safe RAII wrappers for CUDA contexts, VRAM buffers, page-locked host staging,
//! streams, and NVRTC-compiled PTX kernel modules.

use core::ffi::{c_char, c_int, c_uint, c_void};
use std::ffi::CStr;
use std::sync::Arc;

use fwe_core::backend::{
    BackendError, CompileOptions, CompiledModule, DeviceCodeCompiler, DevicePtr, DeviceTarget,
    HostKind, KernelBundle, MemoryTopology, SharedHostRegion,
};

use crate::classify_cuda_memory_topology;
use crate::nvrtc::{ComputeArch, CudaKernelBundle, CudaTarget, KernelUnit, NvrtcCompiler};
use crate::sys::{
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_INTEGRATED, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,
    CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,
    CU_DEVICE_ATTRIBUTE_WARP_SIZE, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    CU_LAUNCH_PARAM_BUFFER_POINTER, CU_LAUNCH_PARAM_BUFFER_SIZE, CU_LAUNCH_PARAM_END,
    CU_MEMHOSTALLOC_DEVICEMAP, CU_MEMHOSTALLOC_PORTABLE, CU_MEMHOSTREGISTER_DEVICEMAP,
    CU_MEMHOSTREGISTER_PORTABLE, CU_MEMHOSTREGISTER_READ_ONLY, CU_STREAM_NON_BLOCKING,
    CUDA_ERROR_INVALID_VALUE, CUDA_ERROR_NOT_READY, CUDA_SUCCESS, CuContext, CuDevice, CuDevicePtr,
    CuEvent, CuFunction, CuModule, CuResult, CuStream, CudaDriverApi,
};

fn check_cu(res: CuResult, msg: &'static str) -> Result<(), BackendError> {
    if res == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(BackendError::HardwareUnavailable(msg))
    }
}

/// RAII primary CUDA context retaining `libcuda.so.1` for its lifetime.
#[derive(Debug)]
pub struct CudaContext {
    api: Arc<CudaDriverApi>,
    device: CuDevice,
    ctx: CuContext,
    device_name: String,
    compute_capability: (u32, u32),
    warp_size: u32,
    multiprocessor_count: u32,
    shared_bytes_per_block: usize,
    memory_topology: MemoryTopology,
    unified_memory: bool,
}

// SAFETY: CUDA primary contexts are thread-safe when bound with `cuCtxSetCurrent`.
unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

impl CudaContext {
    /// Initializes the CUDA driver and retains the primary context on `device_ordinal`.
    pub fn retain(device_ordinal: usize) -> Result<Arc<Self>, BackendError> {
        let api = Arc::new(CudaDriverApi::load()?);
        // SAFETY: `cuInit(0)` initializes the CUDA driver runtime.
        check_cu(unsafe { (api.cu_init)(0) }, "cuInit failed")?;

        let mut count: c_int = 0;
        // SAFETY: `count` is a valid out pointer.
        check_cu(
            unsafe { (api.cu_device_get_count)(&mut count) },
            "cuDeviceGetCount failed",
        )?;
        let ordinal_i32 = c_int::try_from(device_ordinal)
            .map_err(|_| BackendError::InvalidCapability("CUDA device ordinal overflow"))?;
        if count <= 0 || ordinal_i32 >= count {
            return Err(BackendError::HardwareUnavailable(
                "requested CUDA device ordinal not found",
            ));
        }

        let mut device: CuDevice = 0;
        // SAFETY: `device` is a valid out pointer and `ordinal_i32 < count`.
        check_cu(
            unsafe { (api.cu_device_get)(&mut device, ordinal_i32) },
            "cuDeviceGet failed",
        )?;

        let mut name_buf = [0u8; 256];
        // SAFETY: `name_buf` is 256 writable bytes.
        check_cu(
            unsafe {
                (api.cu_device_get_name)(
                    name_buf.as_mut_ptr().cast::<c_char>(),
                    name_buf.len() as c_int,
                    device,
                )
            },
            "cuDeviceGetName failed",
        )?;
        let nul_pos = name_buf
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(name_buf.len());
        let device_name = String::from_utf8_lossy(&name_buf[..nul_pos])
            .trim()
            .to_owned();

        let mut major: c_int = 0;
        let mut minor: c_int = 0;
        // SAFETY: valid out pointers for compute capability query.
        check_cu(
            unsafe {
                (api.cu_device_get_attribute)(
                    &mut major,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    device,
                )
            },
            "cuDeviceGetAttribute(major) failed",
        )?;
        check_cu(
            unsafe {
                (api.cu_device_get_attribute)(
                    &mut minor,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    device,
                )
            },
            "cuDeviceGetAttribute(minor) failed",
        )?;
        if major < 0 || minor < 0 {
            return Err(BackendError::HardwareUnavailable(
                "invalid CUDA compute capability reported",
            ));
        }
        let mut warp_size_raw: c_int = 0;
        let mut multiprocessor_raw: c_int = 0;
        let mut shared_bytes_raw: c_int = 0;
        let mut integrated_raw: c_int = 0;
        let mut pageable_access_raw: c_int = 0;
        let mut uses_host_page_tables_raw: c_int = 0;
        // SAFETY: valid out pointers for device attribute queries.
        check_cu(
            unsafe {
                (api.cu_device_get_attribute)(
                    &mut warp_size_raw,
                    CU_DEVICE_ATTRIBUTE_WARP_SIZE,
                    device,
                )
            },
            "cuDeviceGetAttribute(warp_size) failed",
        )?;
        check_cu(
            unsafe {
                (api.cu_device_get_attribute)(
                    &mut multiprocessor_raw,
                    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    device,
                )
            },
            "cuDeviceGetAttribute(multiprocessor_count) failed",
        )?;
        check_cu(
            unsafe {
                (api.cu_device_get_attribute)(
                    &mut shared_bytes_raw,
                    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                    device,
                )
            },
            "cuDeviceGetAttribute(max_shared_memory_per_block) failed",
        )?;
        check_cu(
            unsafe {
                (api.cu_device_get_attribute)(
                    &mut integrated_raw,
                    CU_DEVICE_ATTRIBUTE_INTEGRATED,
                    device,
                )
            },
            "cuDeviceGetAttribute(integrated) failed",
        )?;
        let pageable_rc = unsafe {
            (api.cu_device_get_attribute)(
                &mut pageable_access_raw,
                CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,
                device,
            )
        };
        if pageable_rc != CUDA_ERROR_INVALID_VALUE {
            check_cu(
                pageable_rc,
                "cuDeviceGetAttribute(pageable_memory_access) failed",
            )?;
        }
        let host_pt_rc = unsafe {
            (api.cu_device_get_attribute)(
                &mut uses_host_page_tables_raw,
                CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,
                device,
            )
        };
        if host_pt_rc != CUDA_ERROR_INVALID_VALUE {
            check_cu(
                host_pt_rc,
                "cuDeviceGetAttribute(pageable_memory_access_uses_host_page_tables) failed",
            )?;
        }
        if warp_size_raw <= 0 || shared_bytes_raw <= 0 || multiprocessor_raw <= 0 {
            return Err(BackendError::HardwareUnavailable(
                "invalid CUDA warp size, shared memory or multiprocessor attribute reported",
            ));
        }

        let memory_topology = classify_cuda_memory_topology(
            integrated_raw != 0,
            pageable_access_raw != 0,
            uses_host_page_tables_raw != 0,
        );
        let unified_memory = matches!(
            memory_topology,
            MemoryTopology::UnifiedFlat
                | MemoryTopology::UnifiedWithCarveOut
                | MemoryTopology::TwoTierNuma
        );

        let mut ctx: CuContext = core::ptr::null_mut();
        // SAFETY: retains the device's primary context; matched by `cuDevicePrimaryCtxRelease` on Drop.
        check_cu(
            unsafe { (api.cu_device_primary_ctx_retain)(&mut ctx, device) },
            "cuDevicePrimaryCtxRetain failed",
        )?;
        let handle = Arc::new(Self {
            api,
            device,
            ctx,
            device_name,
            compute_capability: (major as u32, minor as u32),
            warp_size: warp_size_raw as u32,
            multiprocessor_count: multiprocessor_raw as u32,
            shared_bytes_per_block: shared_bytes_raw as usize,
            memory_topology,
            unified_memory,
        });
        handle.make_current()?;
        Ok(handle)
    }

    pub fn make_current(&self) -> Result<(), BackendError> {
        // SAFETY: `self.ctx` is a retained primary context valid for `&self`.
        check_cu(
            unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent failed",
        )
    }

    #[must_use]
    pub fn api(&self) -> &CudaDriverApi {
        &self.api
    }

    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    #[must_use]
    pub const fn compute_capability(&self) -> (u32, u32) {
        self.compute_capability
    }

    #[must_use]
    pub const fn warp_size(&self) -> u32 {
        self.warp_size
    }

    /// Driver-reported streaming multiprocessor count.
    #[must_use]
    pub const fn multiprocessor_count(&self) -> u32 {
        self.multiprocessor_count
    }

    #[must_use]
    pub const fn shared_bytes_per_block(&self) -> usize {
        self.shared_bytes_per_block
    }

    #[must_use]
    pub const fn memory_topology(&self) -> MemoryTopology {
        self.memory_topology
    }

    #[must_use]
    pub const fn unified_memory(&self) -> bool {
        self.unified_memory
    }

    /// Synchronously copies `dst.len()` bytes from a validated device address `dev_addr` to `dst`
    /// over `stream`.
    ///
    /// # Safety
    /// Caller must ensure `[dev_addr, dev_addr + dst.len())` belongs to a live device, mapped
    /// host, or registered host allocation in this context.
    pub unsafe fn readback_bytes(
        &self,
        dev_addr: CuDevicePtr,
        dst: &mut [u8],
        stream: &CudaStream,
    ) -> Result<(), BackendError> {
        if dst.is_empty() {
            return stream.synchronize();
        }
        self.make_current()?;
        // SAFETY: `dst` is writable for `dst.len()` bytes until `stream.synchronize()` completes,
        // and caller guarantees `[dev_addr, dev_addr + dst.len())` is live in this context.
        check_cu(
            unsafe {
                (self.api.cu_memcpy_d_to_h_async)(
                    dst.as_mut_ptr().cast::<c_void>(),
                    dev_addr,
                    dst.len(),
                    stream.raw(),
                )
            },
            "cuMemcpyDtoHAsync failed",
        )?;
        stream.synchronize()
    }

    /// Synchronously copies `src` into writable device memory `[dev_addr, dev_addr + src.len())`
    /// over `stream`.
    ///
    /// # Safety
    /// Caller must ensure `[dev_addr, dev_addr + src.len())` belongs to a live writable device or
    /// mapped host allocation in this context.
    pub unsafe fn write_bytes(
        &self,
        dev_addr: CuDevicePtr,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<(), BackendError> {
        if src.is_empty() {
            return stream.synchronize();
        }
        self.make_current()?;
        // SAFETY: `src` stays alive until `stream.synchronize()` completes, and caller guarantees
        // `[dev_addr, dev_addr + src.len())` is live writable memory in this context.
        let copy_res = check_cu(
            unsafe {
                (self.api.cu_memcpy_h_to_d_async)(
                    dev_addr,
                    src.as_ptr().cast::<c_void>(),
                    src.len(),
                    stream.raw(),
                )
            },
            "cuMemcpyHtoDAsync failed",
        );
        let sync_res = stream.synchronize();
        copy_res?;
        sync_res
    }

    /// Enqueues an asynchronous device-to-device copy of `bytes` from `src_addr` to `dst_addr`.
    ///
    /// # Safety
    /// Both ranges must belong to live allocations in this context, `dst_addr` must be writable,
    /// and the ranges must not overlap.
    pub unsafe fn copy_d2d_async(
        &self,
        dst_addr: CuDevicePtr,
        src_addr: CuDevicePtr,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<(), BackendError> {
        if bytes == 0 {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: caller guarantees both ranges are live, non-overlapping, and `dst_addr` is writable.
        check_cu(
            unsafe { (self.api.cu_memcpy_d_to_d_async)(dst_addr, src_addr, bytes, stream.raw()) },
            "cuMemcpyDtoDAsync failed",
        )
    }

    /// Enqueues an asynchronous zero-fill of `bytes` at `dst_addr` on `stream`.
    ///
    /// # Safety
    /// `[dst_addr, dst_addr + bytes)` must belong to a live writable allocation in this context.
    pub unsafe fn zero_bytes_async(
        &self,
        dst_addr: CuDevicePtr,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<(), BackendError> {
        if bytes == 0 {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: caller guarantees `[dst_addr, dst_addr + bytes)` is live writable device memory.
        check_cu(
            unsafe { (self.api.cu_memset_d8_async)(dst_addr, 0, bytes, stream.raw()) },
            "cuMemsetD8Async failed",
        )
    }

    /// Returns `(free_bytes, total_bytes)` on the bound CUDA device.
    pub fn mem_info(&self) -> Result<(u64, u64), BackendError> {
        self.make_current()?;
        let mut free: usize = 0;
        let mut total: usize = 0;
        // SAFETY: valid out pointers with current CUDA context bound.
        check_cu(
            unsafe { (self.api.cu_mem_get_info)(&mut free, &mut total) },
            "cuMemGetInfo failed",
        )?;
        Ok((free as u64, total as u64))
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        // SAFETY: Matches `cuDevicePrimaryCtxRetain` called in `retain()`.
        unsafe {
            let _ = (self.api.cu_device_primary_ctx_release)(self.device);
        }
    }
}

/// RAII non-blocking CUDA stream.
#[derive(Debug)]
pub struct CudaStream {
    ctx: Arc<CudaContext>,
    raw: CuStream,
}

// SAFETY: Owned stream handle synchronized under `&mut self` callers.
unsafe impl Send for CudaStream {}

impl CudaStream {
    pub fn new(ctx: Arc<CudaContext>) -> Result<Self, BackendError> {
        ctx.make_current()?;
        let mut raw: CuStream = core::ptr::null_mut();
        // SAFETY: valid out pointer with active CUDA context.
        check_cu(
            unsafe { (ctx.api().cu_stream_create)(&mut raw, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate failed",
        )?;
        Ok(Self { ctx, raw })
    }

    #[must_use]
    pub const fn raw(&self) -> CuStream {
        self.raw
    }

    pub fn synchronize(&self) -> Result<(), BackendError> {
        self.ctx.make_current()?;
        // SAFETY: `self.raw` is a live CUDA stream owned by `self`.
        check_cu(
            unsafe { (self.ctx.api().cu_stream_synchronize)(self.raw) },
            "cuStreamSynchronize failed",
        )
    }

    /// Flushes queued asynchronous work on this stream to the device without blocking.
    pub fn flush(&self) -> Result<(), BackendError> {
        self.ctx.make_current()?;
        // SAFETY: `self.raw` is a live CUDA stream owned by `self`.
        let res = unsafe { (self.ctx.api().cu_stream_query)(self.raw) };
        if res == CUDA_SUCCESS || res == CUDA_ERROR_NOT_READY {
            Ok(())
        } else {
            Err(BackendError::HardwareUnavailable("cuStreamQuery failed"))
        }
    }

    /// Flushes queued asynchronous work to the device, invokes `on_submit` while the GPU runs,
    /// and synchronizes the stream before returning (or unwinding).
    pub fn flush_run_and_synchronize<F: FnOnce()>(&self, on_submit: F) -> Result<(), BackendError> {
        struct UnwindSync<'a>(Option<&'a CudaStream>);
        impl Drop for UnwindSync<'_> {
            fn drop(&mut self) {
                if let Some(s) = self.0 {
                    let _ = s.synchronize();
                }
            }
        }
        let mut guard = UnwindSync(Some(self));
        let flush_res = self.flush();
        on_submit();
        guard.0 = None;
        let sync_res = self.synchronize();
        flush_res?;
        sync_res
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        // Drain all queued DMA/kernels before destroying the stream so subsequent Drop of
        // pinned host buffers or VRAM buffers can never race in-flight GPU transfers.
        // SAFETY: `self.raw` is a live CUDA stream owned by `self`.
        unsafe {
            let _ = (self.ctx.api().cu_stream_synchronize)(self.raw);
            let _ = (self.ctx.api().cu_stream_destroy)(self.raw);
        }
    }
}

/// RAII CUDA event (`cuEventCreate` / `cuEventDestroy_v2`) with default flags, so recorded
/// elapsed time is device wall time in milliseconds.
#[derive(Debug)]
pub struct CudaEvent {
    ctx: Arc<CudaContext>,
    raw: CuEvent,
}

// SAFETY: Owned event handle recorded and read under `&self` callers.
unsafe impl Send for CudaEvent {}

impl CudaEvent {
    pub fn new(ctx: Arc<CudaContext>) -> Result<Self, BackendError> {
        ctx.make_current()?;
        let mut raw: CuEvent = core::ptr::null_mut();
        // SAFETY: valid out pointer with active CUDA context.
        check_cu(
            unsafe { (ctx.api().cu_event_create)(&mut raw, 0) },
            "cuEventCreate failed",
        )?;
        Ok(Self { ctx, raw })
    }

    /// Records the event on `stream` (async: completes when everything earlier on the stream
    /// has completed).
    ///
    /// # Safety
    /// `stream` must be a live stream of `self.ctx`.
    pub unsafe fn record(&self, stream: &CudaStream) -> Result<(), BackendError> {
        self.ctx.make_current()?;
        // SAFETY: `self.raw` is a live event, `stream.raw()` a live stream of the same context.
        check_cu(
            unsafe { (self.ctx.api().cu_event_record)(self.raw, stream.raw()) },
            "cuEventRecord failed",
        )
    }

    /// Device milliseconds between `start`'s completion and `self`'s completion. Both events
    /// must have completed (synchronize the stream first).
    ///
    /// # Safety
    /// Both events are live events of `self.ctx` that have completed.
    pub unsafe fn elapsed_ms(&self, start: &CudaEvent) -> Result<f32, BackendError> {
        self.ctx.make_current()?;
        let mut ms = 0.0_f32;
        // SAFETY: both handles are live completed events of the same context.
        check_cu(
            unsafe { (self.ctx.api().cu_event_elapsed_time)(&mut ms, start.raw, self.raw) },
            "cuEventElapsedTime failed",
        )?;
        Ok(ms)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        // SAFETY: `self.raw` is a live CUDA event owned by `self`.
        unsafe {
            let _ = (self.ctx.api().cu_event_destroy)(self.raw);
        }
    }
}
/// RAII device VRAM allocation (`cuMemAlloc_v2` / `cuMemFree_v2`).
#[derive(Debug)]
pub struct CudaBuffer {
    ctx: Arc<CudaContext>,
    ptr: CuDevicePtr,
    byte_len: usize,
}

// SAFETY: Device pointer is uniquely owned by `CudaBuffer`.
unsafe impl Send for CudaBuffer {}

impl CudaBuffer {
    pub fn alloc(ctx: Arc<CudaContext>, byte_len: usize) -> Result<Self, BackendError> {
        if byte_len == 0 {
            return Err(BackendError::InvalidCapability(
                "CUDA buffer size must be > 0",
            ));
        }
        ctx.make_current()?;
        let mut ptr: CuDevicePtr = 0;
        // SAFETY: valid out pointer with active CUDA context.
        check_cu(
            unsafe { (ctx.api().cu_mem_alloc)(&mut ptr, byte_len) },
            "cuMemAlloc failed (out of VRAM)",
        )?;
        Ok(Self { ctx, ptr, byte_len })
    }

    #[must_use]
    pub const fn device_ptr(&self) -> CuDevicePtr {
        self.ptr
    }

    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Zeroes all bytes in this device buffer asynchronously on `stream`.
    ///
    /// # Safety
    /// The caller must ensure `self` stays alive and is not concurrently accessed on another
    /// stream until `stream` is synchronized (or destroyed via `CudaStream::drop`).
    pub unsafe fn zero_async(&mut self, stream: &CudaStream) -> Result<(), BackendError> {
        if !Arc::ptr_eq(&self.ctx, &stream.ctx) {
            return Err(BackendError::InvalidCapability(
                "CUDA buffer and stream belong to different contexts",
            ));
        }
        self.ctx.make_current()?;
        // SAFETY: `self.ptr` owns `self.byte_len` valid device bytes in the same context as
        // `stream`, and the caller guarantees synchronization before drop or cross-stream access.
        check_cu(
            unsafe {
                (self.ctx.api().cu_memset_d8_async)(self.ptr, 0, self.byte_len, stream.raw())
            },
            "cuMemsetD8Async failed",
        )
    }

    /// Copies all bytes from `src` into `self` asynchronously on `stream` (device-to-device).
    ///
    /// # Safety
    /// The caller must ensure both `self` and `src` stay alive and are not concurrently accessed
    /// on another stream until `stream` is synchronized (or destroyed via `CudaStream::drop`).
    pub unsafe fn copy_from_device_async(
        &mut self,
        src: &Self,
        stream: &CudaStream,
    ) -> Result<(), BackendError> {
        if !Arc::ptr_eq(&self.ctx, &stream.ctx) || !Arc::ptr_eq(&self.ctx, &src.ctx) {
            return Err(BackendError::InvalidCapability(
                "CUDA D2D copy buffers and stream must belong to the same context",
            ));
        }
        if src.byte_len != self.byte_len {
            return Err(BackendError::WeightSliceLengthMismatch {
                expected: self.byte_len,
                actual: src.byte_len,
            });
        }
        self.ctx.make_current()?;
        // SAFETY: Both `self` and `src` are valid device allocations of `self.byte_len` bytes in
        // the same context, Rust borrow rules guarantee non-overlap, and caller synchronizes.
        check_cu(
            unsafe {
                (self.ctx.api().cu_memcpy_d_to_d_async)(
                    self.ptr,
                    src.ptr,
                    self.byte_len,
                    stream.raw(),
                )
            },
            "cuMemcpyDtoDAsync failed",
        )
    }

    /// Enqueues an asynchronous host-to-device DMA transfer on `stream`.
    ///
    /// # Safety
    /// The caller must keep `src`'s backing memory alive and unmodified until `stream` is
    /// synchronized (or destroyed via `CudaStream::drop`).
    pub unsafe fn copy_from_host_async(
        &mut self,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<(), BackendError> {
        if src.len() > self.byte_len {
            return Err(BackendError::WeightSliceLengthMismatch {
                expected: self.byte_len,
                actual: src.len(),
            });
        }
        if src.is_empty() {
            return Ok(());
        }
        self.ctx.make_current()?;
        // SAFETY: Caller guarantees `src` outlives the async transfer on `stream`; length checked above.
        check_cu(
            unsafe {
                (self.ctx.api().cu_memcpy_h_to_d_async)(
                    self.ptr,
                    src.as_ptr().cast::<c_void>(),
                    src.len(),
                    stream.raw(),
                )
            },
            "cuMemcpyHtoDAsync failed",
        )
    }

    /// Enqueues an asynchronous host-to-device DMA transfer into `[dst_byte_offset..+src.len()]`.
    ///
    /// # Safety
    /// The caller must keep `src`'s backing memory alive and unmodified until `stream` is
    /// synchronized (or destroyed via `CudaStream::drop`).
    pub unsafe fn copy_from_host_at_offset_async(
        &mut self,
        dst_byte_offset: usize,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<(), BackendError> {
        let end = dst_byte_offset
            .checked_add(src.len())
            .ok_or(BackendError::InvalidCapability("CUDA H2D offset overflow"))?;
        if end > self.byte_len {
            return Err(BackendError::BufferBoundsExceeded {
                buffer_len: self.byte_len,
                offset: dst_byte_offset,
                len: src.len(),
            });
        }
        if src.is_empty() {
            return Ok(());
        }
        let dst_ptr =
            self.ptr
                .checked_add(dst_byte_offset as u64)
                .ok_or(BackendError::InvalidCapability(
                    "CUDA H2D destination pointer overflow",
                ))?;
        self.ctx.make_current()?;
        // SAFETY: Caller guarantees `src` outlives the async transfer on `stream`; `[dst_byte_offset..end]`
        // is verified within `self.byte_len` above.
        check_cu(
            unsafe {
                (self.ctx.api().cu_memcpy_h_to_d_async)(
                    dst_ptr,
                    src.as_ptr().cast::<c_void>(),
                    src.len(),
                    stream.raw(),
                )
            },
            "cuMemcpyHtoDAsync failed",
        )
    }

    /// Enqueues an asynchronous device-to-host DMA transfer from `[src_byte_offset..+dst.len()]`.
    ///
    /// # Safety
    /// The caller must keep `dst`'s backing memory alive and unaccessed by the CPU until
    /// `stream` is synchronized (or destroyed via `CudaStream::drop`).
    pub unsafe fn copy_to_host_at_offset_async(
        &self,
        src_byte_offset: usize,
        dst: &mut [u8],
        stream: &CudaStream,
    ) -> Result<(), BackendError> {
        let end = src_byte_offset
            .checked_add(dst.len())
            .ok_or(BackendError::InvalidCapability("CUDA D2H offset overflow"))?;
        if end > self.byte_len {
            return Err(BackendError::BufferBoundsExceeded {
                buffer_len: self.byte_len,
                offset: src_byte_offset,
                len: dst.len(),
            });
        }
        if dst.is_empty() {
            return Ok(());
        }
        let src_ptr =
            self.ptr
                .checked_add(src_byte_offset as u64)
                .ok_or(BackendError::InvalidCapability(
                    "CUDA D2H source pointer overflow",
                ))?;
        self.ctx.make_current()?;
        // SAFETY: Caller guarantees `dst` outlives the async transfer on `stream`;
        // `[src_byte_offset..end]` is verified within `self.byte_len` above.
        check_cu(
            unsafe {
                (self.ctx.api().cu_memcpy_d_to_h_async)(
                    dst.as_mut_ptr().cast::<c_void>(),
                    src_ptr,
                    dst.len(),
                    stream.raw(),
                )
            },
            "cuMemcpyDtoHAsync failed",
        )
    }

    /// Enqueues an asynchronous device-to-host DMA transfer on `stream`.
    ///
    /// # Safety
    /// The caller must keep `dst`'s backing memory alive and unaccessed by the CPU until
    /// `stream` is synchronized (or destroyed via `CudaStream::drop`).
    pub unsafe fn copy_to_host_async(
        &self,
        dst: &mut [u8],
        stream: &CudaStream,
    ) -> Result<(), BackendError> {
        if dst.len() > self.byte_len {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: self.byte_len,
                actual: dst.len(),
            });
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.ctx.make_current()?;
        // SAFETY: Caller guarantees `dst` outlives the async transfer on `stream`; length checked above.
        check_cu(
            unsafe {
                (self.ctx.api().cu_memcpy_d_to_h_async)(
                    dst.as_mut_ptr().cast::<c_void>(),
                    self.ptr,
                    dst.len(),
                    stream.raw(),
                )
            },
            "cuMemcpyDtoHAsync failed",
        )
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        // SAFETY: `self.ptr` was allocated by `cuMemAlloc` and is freed once before `self.ctx` drops.
        unsafe {
            let _ = (self.ctx.api().cu_mem_free)(self.ptr);
        }
    }
}

/// RAII page-locked host staging buffer for zero-copy PCIe DMA (`cuMemHostAlloc` / `cuMemFreeHost`).
#[derive(Debug)]
pub struct CudaPinnedBuffer {
    ctx: Arc<CudaContext>,
    ptr: *mut f32,
    len_f32: usize,
}

// SAFETY: Page-locked host buffer is uniquely owned by `CudaPinnedBuffer`.
unsafe impl Send for CudaPinnedBuffer {}

impl CudaPinnedBuffer {
    pub fn alloc_f32(ctx: Arc<CudaContext>, len_f32: usize) -> Result<Self, BackendError> {
        if len_f32 == 0 {
            return Err(BackendError::InvalidCapability(
                "pinned buffer length must be > 0",
            ));
        }
        let byte_len = len_f32.checked_mul(core::mem::size_of::<f32>()).ok_or(
            BackendError::InvalidCapability("pinned buffer byte overflow"),
        )?;
        ctx.make_current()?;
        let mut raw: *mut c_void = core::ptr::null_mut();
        // SAFETY: valid out pointer with active CUDA context.
        check_cu(
            unsafe { (ctx.api().cu_mem_host_alloc)(&mut raw, byte_len, CU_MEMHOSTALLOC_PORTABLE) },
            "cuMemHostAlloc failed",
        )?;
        if raw.is_null() || !(raw as usize).is_multiple_of(core::mem::align_of::<f32>()) {
            // SAFETY: free pointer returned by `cuMemHostAlloc` on alignment failure.
            unsafe {
                if !raw.is_null() {
                    let _ = (ctx.api().cu_mem_free_host)(raw);
                }
            }
            return Err(BackendError::HardwareUnavailable(
                "cuMemHostAlloc returned misaligned pointer",
            ));
        }
        let ptr = raw.cast::<f32>();
        // Zero-initialize so reads never observe uninitialized memory.
        // SAFETY: `ptr` owns `len_f32` writable `f32` slots.
        unsafe {
            core::ptr::write_bytes(ptr, 0, len_f32);
        }
        Ok(Self { ctx, ptr, len_f32 })
    }

    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        // SAFETY: `self.ptr` is initialized and valid for `self.len_f32` `f32` elements.
        unsafe { core::slice::from_raw_parts(self.ptr, self.len_f32) }
    }

    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        // SAFETY: `&mut self` grants exclusive access to `self.len_f32` `f32` elements.
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len_f32) }
    }

    pub fn as_bytes(&self, count_f32: usize) -> Result<&[u8], BackendError> {
        if count_f32 > self.len_f32 {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: self.len_f32,
                actual: count_f32,
            });
        }
        let n = count_f32 * core::mem::size_of::<f32>();
        // SAFETY: `self.ptr` is initialized for at least `n` bytes (`count_f32 <= self.len_f32`).
        Ok(unsafe { core::slice::from_raw_parts(self.ptr.cast::<u8>(), n) })
    }

    pub fn as_mut_bytes(&mut self, count_f32: usize) -> Result<&mut [u8], BackendError> {
        if count_f32 > self.len_f32 {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: self.len_f32,
                actual: count_f32,
            });
        }
        let n = count_f32 * core::mem::size_of::<f32>();
        // SAFETY: `&mut self` grants exclusive access to `n` bytes (`count_f32 <= self.len_f32`).
        Ok(unsafe { core::slice::from_raw_parts_mut(self.ptr.cast::<u8>(), n) })
    }

    /// Mutable `f32` view of `[offset_f32, offset_f32 + count_f32)` within the pinned staging.
    pub fn as_mut_slice_at(
        &mut self,
        offset_f32: usize,
        count_f32: usize,
    ) -> Result<&mut [f32], BackendError> {
        if offset_f32
            .checked_add(count_f32)
            .is_none_or(|end| end > self.len_f32)
        {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: self.len_f32,
                actual: offset_f32.saturating_add(count_f32),
            });
        }
        // SAFETY: `&mut self` grants exclusive access to `[offset_f32, offset_f32 + count_f32)`
        // within `self.len_f32` initialized `f32` elements.
        Ok(unsafe { core::slice::from_raw_parts_mut(self.ptr.add(offset_f32), count_f32) })
    }

    /// Read-only byte view of `[offset_f32, offset_f32 + count_f32)` within the pinned staging.
    pub fn as_bytes_at(&self, offset_f32: usize, count_f32: usize) -> Result<&[u8], BackendError> {
        if offset_f32
            .checked_add(count_f32)
            .is_none_or(|end| end > self.len_f32)
        {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: self.len_f32,
                actual: offset_f32.saturating_add(count_f32),
            });
        }
        let start = offset_f32 * core::mem::size_of::<f32>();
        let n = count_f32 * core::mem::size_of::<f32>();
        // SAFETY: `self.ptr` is initialized for `[offset_f32, offset_f32 + count_f32)` (`end <= self.len_f32`).
        Ok(unsafe { core::slice::from_raw_parts(self.ptr.cast::<u8>().add(start), n) })
    }

    /// Mutable byte view of `[offset_f32, offset_f32 + count_f32)` within the pinned staging.
    pub fn as_mut_bytes_at(
        &mut self,
        offset_f32: usize,
        count_f32: usize,
    ) -> Result<&mut [u8], BackendError> {
        if offset_f32
            .checked_add(count_f32)
            .is_none_or(|end| end > self.len_f32)
        {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: self.len_f32,
                actual: offset_f32.saturating_add(count_f32),
            });
        }
        let start = offset_f32 * core::mem::size_of::<f32>();
        let n = count_f32 * core::mem::size_of::<f32>();
        // SAFETY: `&mut self` grants exclusive access to `[offset_f32, offset_f32 + count_f32)`
        // within `self.len_f32` initialized `f32` elements.
        Ok(unsafe { core::slice::from_raw_parts_mut(self.ptr.cast::<u8>().add(start), n) })
    }
}

impl Drop for CudaPinnedBuffer {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        // SAFETY: `self.ptr` was allocated by `cuMemHostAlloc` and is freed once.
        unsafe {
            let _ = (self.ctx.api().cu_mem_free_host)(self.ptr.cast::<c_void>());
        }
    }
}

/// RAII byte-granular host allocation (`cuMemHostAlloc` / `cuMemFreeHost`) supporting
/// [`HostKind::Pinned`], [`HostKind::Coherent`], and [`HostKind::Mapped`].
#[derive(Debug)]
pub struct CudaHostAllocation {
    ctx: Arc<CudaContext>,
    ptr: *mut u8,
    byte_len: usize,
    mapped_dev_ptr: Option<DevicePtr>,
}

// SAFETY: Host buffer is uniquely owned by `CudaHostAllocation`.
unsafe impl Send for CudaHostAllocation {}
unsafe impl Sync for CudaHostAllocation {}

impl CudaHostAllocation {
    pub fn alloc(
        ctx: Arc<CudaContext>,
        byte_len: usize,
        kind: HostKind,
    ) -> Result<Self, BackendError> {
        if byte_len == 0 {
            return Err(BackendError::InvalidCapability(
                "host allocation byte_len must be > 0",
            ));
        }
        let flags = match kind {
            HostKind::Pinned | HostKind::Coherent => CU_MEMHOSTALLOC_PORTABLE,
            HostKind::Mapped => CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP,
        };
        ctx.make_current()?;
        let mut raw: *mut c_void = core::ptr::null_mut();
        // SAFETY: valid out pointer with active CUDA context.
        check_cu(
            unsafe { (ctx.api().cu_mem_host_alloc)(&mut raw, byte_len, flags) },
            "cuMemHostAlloc failed",
        )?;
        if raw.is_null() {
            return Err(BackendError::HardwareUnavailable(
                "cuMemHostAlloc returned null pointer",
            ));
        }
        // SAFETY: `raw` owns `byte_len` writable bytes.
        unsafe {
            core::ptr::write_bytes(raw.cast::<u8>(), 0, byte_len);
        }
        let mapped_dev_ptr = if kind == HostKind::Mapped {
            let mut dptr: CuDevicePtr = 0;
            // SAFETY: `raw` was allocated with `CU_MEMHOSTALLOC_DEVICEMAP`.
            let rc = unsafe { (ctx.api().cu_mem_host_get_device_pointer)(&mut dptr, raw, 0) };
            if rc != CUDA_SUCCESS {
                // SAFETY: `raw` was allocated by `cuMemHostAlloc` above and has not been wrapped.
                unsafe {
                    let _ = (ctx.api().cu_mem_free_host)(raw);
                }
                return Err(BackendError::HardwareUnavailable(
                    "cuMemHostGetDevicePointer failed",
                ));
            }
            match DevicePtr::new(dptr, byte_len) {
                Ok(dp) => Some(dp),
                Err(err) => {
                    // SAFETY: free `raw` before propagating the validation error.
                    unsafe {
                        let _ = (ctx.api().cu_mem_free_host)(raw);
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
    /// Caller must ensure no asynchronous device kernel or DMA transfer is concurrently writing to
    /// this memory on any active stream.
    #[must_use]
    pub unsafe fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is initialized and valid for `self.byte_len` bytes, and caller
        // synchronized any concurrent device accesses.
        unsafe { core::slice::from_raw_parts(self.ptr, self.byte_len) }
    }

    /// Mutable host byte slice of this allocation.
    ///
    /// # Safety
    /// Caller must ensure no asynchronous device kernel or DMA transfer is concurrently accessing
    /// this memory on any active stream.
    #[must_use]
    pub unsafe fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` grants exclusive host access to `self.byte_len` bytes, and caller
        // synchronized any concurrent device accesses.
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.byte_len) }
    }
}

impl Drop for CudaHostAllocation {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        // SAFETY: `self.ptr` was allocated by `cuMemHostAlloc` and is freed once.
        unsafe {
            let _ = (self.ctx.api().cu_mem_free_host)(self.ptr.cast::<c_void>());
        }
    }
}

/// RAII registered host byte range (`cuMemHostRegister_v2` / `cuMemHostUnregister`) keeping its
/// backing [`SharedHostRegion`] alive until unregistered.
pub struct CudaRegisteredRegion {
    ctx: Arc<CudaContext>,
    host_addr: usize,
    byte_len: usize,
    dev_ptr: DevicePtr,
    _owner: SharedHostRegion,
}

impl core::fmt::Debug for CudaRegisteredRegion {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CudaRegisteredRegion")
            .field("host_addr", &self.host_addr)
            .field("byte_len", &self.byte_len)
            .field("dev_ptr", &self.dev_ptr)
            .finish()
    }
}

// SAFETY: Registered region holds an `Arc<CudaContext>` and `Send + Sync` `SharedHostRegion`.
unsafe impl Send for CudaRegisteredRegion {}
unsafe impl Sync for CudaRegisteredRegion {}

impl CudaRegisteredRegion {
    /// Pins and maps the validated immutable host range `[host_addr, host_addr + byte_len)` owned
    /// by `region` read-only into the device address space without re-querying `region.as_bytes()`.
    pub fn register_range(
        ctx: Arc<CudaContext>,
        host_addr: usize,
        byte_len: usize,
        region: SharedHostRegion,
    ) -> Result<Self, BackendError> {
        if host_addr == 0 || byte_len == 0 {
            return Err(BackendError::InvalidCapability(
                "registered host region cannot be null or empty",
            ));
        }
        let raw_ptr = host_addr as *mut c_void;
        ctx.make_current()?;
        // SAFETY: `[host_addr, host_addr + byte_len)` is backed by `region` (`SharedHostRegion`),
        // mapped read-only in the GPU MMU (`CU_MEMHOSTREGISTER_READ_ONLY`), and kept alive inside
        // `Self` until `cuMemHostUnregister` runs on `Drop`.
        check_cu(
            unsafe {
                (ctx.api().cu_mem_host_register)(
                    raw_ptr,
                    byte_len,
                    CU_MEMHOSTREGISTER_PORTABLE
                        | CU_MEMHOSTREGISTER_DEVICEMAP
                        | CU_MEMHOSTREGISTER_READ_ONLY,
                )
            },
            "cuMemHostRegister failed",
        )?;
        let mut dptr: CuDevicePtr = 0;
        // SAFETY: `raw_ptr` was registered with `CU_MEMHOSTREGISTER_DEVICEMAP`.
        let rc = unsafe { (ctx.api().cu_mem_host_get_device_pointer)(&mut dptr, raw_ptr, 0) };
        if rc != CUDA_SUCCESS {
            // SAFETY: unregister `raw_ptr` before dropping `region`.
            unsafe {
                let _ = (ctx.api().cu_mem_host_unregister)(raw_ptr);
            }
            return Err(BackendError::HardwareUnavailable(
                "cuMemHostGetDevicePointer on registered region failed",
            ));
        }
        let dev_ptr = match DevicePtr::new_read_only(dptr, byte_len) {
            Ok(dp) => dp,
            Err(err) => {
                // SAFETY: unregister `raw_ptr` before propagating error.
                unsafe {
                    let _ = (ctx.api().cu_mem_host_unregister)(raw_ptr);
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

impl Drop for CudaRegisteredRegion {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        // SAFETY: Unregisters `host_addr` once BEFORE `self._owner` drops in struct drop order.
        unsafe {
            let _ = (self.ctx.api().cu_mem_host_unregister)(self.host_addr as *mut c_void);
        }
    }
}

/// RAII loaded CUDA PTX module compiled via NVRTC.
#[derive(Debug)]
pub struct CudaModule {
    ctx: Arc<CudaContext>,
    raw: CuModule,
}

// SAFETY: `CUmodule` handles are thread-safe under bound contexts.
unsafe impl Send for CudaModule {}
unsafe impl Sync for CudaModule {}

impl CudaModule {
    /// Compiles `unit` with [`NvrtcCompiler`] and [`CudaKernelBundle`] for the context's device
    /// and loads the resulting PTX module.
    pub fn compile_and_load(
        ctx: Arc<CudaContext>,
        unit: &KernelUnit,
    ) -> Result<Self, BackendError> {
        let (major, minor) = ctx.compute_capability();
        let target = CudaTarget::new(
            ComputeArch::new(major, minor)?,
            ctx.warp_size(),
            ctx.shared_bytes_per_block(),
            ctx.unified_memory(),
        )?;
        let bundle = CudaKernelBundle;
        let opts = CompileOptions::engine().with_prelude(bundle.prelude(&target));
        let compiled = NvrtcCompiler.compile(unit, target.id(), &opts)?;
        Self::from_compiled(ctx, &compiled)
    }

    /// Loads an already-compiled PTX [`CompiledModule`] into `ctx`.
    pub fn from_compiled(
        ctx: Arc<CudaContext>,
        compiled: &CompiledModule,
    ) -> Result<Self, BackendError> {
        let mut bytes = compiled.as_bytes();
        while bytes.last().copied() == Some(0) {
            bytes = &bytes[..bytes.len() - 1];
        }
        if bytes.is_empty() || bytes.contains(&0) {
            return Err(BackendError::InvalidCapability(
                "PTX buffer passed to cuModuleLoadData is empty or contains an interior NUL byte",
            ));
        }
        let mut nul_terminated = Vec::with_capacity(bytes.len() + 1);
        nul_terminated.extend_from_slice(bytes);
        nul_terminated.push(0);
        Self::load_ptx_bytes(ctx, &nul_terminated)
    }

    fn load_ptx_bytes(ctx: Arc<CudaContext>, nul_ptx: &[u8]) -> Result<Self, BackendError> {
        if nul_ptx.last().copied() != Some(0) {
            return Err(BackendError::InvalidCapability(
                "PTX buffer passed to cuModuleLoadData must be NUL-terminated",
            ));
        }
        ctx.make_current()?;
        let mut raw: CuModule = core::ptr::null_mut();
        // SAFETY: `nul_ptx` is NUL-terminated PTX text valid for the duration of `cuModuleLoadData`.
        check_cu(
            unsafe { (ctx.api().cu_module_load_data)(&mut raw, nul_ptx.as_ptr().cast::<c_void>()) },
            "cuModuleLoadData failed",
        )?;
        Ok(Self { ctx, raw })
    }

    /// Resolves an `extern "C" __global__` kernel function by name.
    pub fn get_function(&self, name: &CStr) -> Result<CuFunction, BackendError> {
        self.ctx.make_current()?;
        let mut func: CuFunction = core::ptr::null_mut();
        // SAFETY: `self.raw` is a live module and `name` is a NUL-terminated CStr.
        check_cu(
            unsafe { (self.ctx.api().cu_module_get_function)(&mut func, self.raw, name.as_ptr()) },
            "cuModuleGetFunction failed",
        )?;
        Ok(func)
    }

    /// Queries `(offset, size)` parameter layout metadata for `func` via `cuFuncGetParamInfo`.
    ///
    /// # Safety
    /// `func` must be a live `CUfunction` resolved from `self`.
    pub unsafe fn query_function_params(
        &self,
        func: CuFunction,
    ) -> Result<Vec<(usize, usize)>, BackendError> {
        const MAX_KERNEL_PARAMS: usize = 256;
        self.ctx.make_current()?;
        let mut layout = Vec::new();
        for idx in 0..MAX_KERNEL_PARAMS {
            let mut offset: usize = 0;
            let mut size: usize = 0;
            // SAFETY: caller guarantees `func` is a live `CUfunction`; both out pointers are valid.
            let rc = unsafe {
                (self.ctx.api().cu_func_get_param_info)(func, idx, &mut offset, &mut size)
            };
            if rc == CUDA_SUCCESS {
                layout.push((offset, size));
            } else if rc == CUDA_ERROR_INVALID_VALUE {
                return Ok(layout);
            } else {
                return Err(BackendError::HardwareUnavailable(
                    "cuFuncGetParamInfo failed",
                ));
            }
        }
        Err(BackendError::InvalidCapability(
            "CUDA kernel parameter count exceeds limit",
        ))
    }

    /// Launches `func` using a flat, length-bounded packed argument byte buffer via
    /// `CU_LAUNCH_PARAM_BUFFER_POINTER` + `CU_LAUNCH_PARAM_BUFFER_SIZE`, so the driver never
    /// dereferences an unbounded `void**` array on the host CPU.
    ///
    /// # Safety
    /// `func` must be a live `CUfunction` resolved from `self`, and `arg_bytes` must match `func`'s
    /// parameter bank layout with every embedded device pointer validated against live allocations.
    pub unsafe fn launch_3d_packed(
        &self,
        func: CuFunction,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        stream: &CudaStream,
        arg_bytes: &mut [u8],
    ) -> Result<(), BackendError> {
        if grid.contains(&0) || block.contains(&0) {
            return Err(BackendError::InvalidCapability(
                "CUDA kernel launch grid and block dimensions must be non-zero",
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
            CU_LAUNCH_PARAM_BUFFER_POINTER,
            buf_ptr,
            CU_LAUNCH_PARAM_BUFFER_SIZE,
            core::ptr::from_mut(&mut arg_size).cast::<c_void>(),
            CU_LAUNCH_PARAM_END,
        ];
        // SAFETY: `extra` passes the exact initialized byte slice `[buf_ptr, buf_ptr + arg_size)`
        // synchronously to `cuLaunchKernel`, bounded by `CU_LAUNCH_PARAM_BUFFER_SIZE`.
        check_cu(
            unsafe {
                (self.ctx.api().cu_launch_kernel)(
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
            "cuLaunchKernel failed",
        )
    }

    /// Launches a 1D grid of `(block_x, block_y, 1)` thread blocks on `stream` with no dynamic
    /// shared memory.
    ///
    /// # Safety
    /// `params` must point to valid kernel argument storage matching `func`'s ABI signature
    /// until `cuLaunchKernel` returns (CUDA driver copies argument values synchronously on launch).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_2d(
        &self,
        func: CuFunction,
        grid_x: u32,
        block_x: u32,
        block_y: u32,
        stream: &CudaStream,
        params: &mut [*mut c_void],
    ) -> Result<(), BackendError> {
        // SAFETY: forwarded from the caller.
        unsafe { self.launch_2d_shared(func, grid_x, block_x, block_y, 0, stream, params) }
    }

    /// Opts `func` into `bytes` of dynamic shared memory per block, past the 48 KiB default
    /// (`cuFuncSetAttribute` with `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`).
    pub fn set_function_max_dynamic_shared(
        &self,
        func: CuFunction,
        bytes: u32,
    ) -> Result<(), BackendError> {
        self.ctx.make_current()?;
        // SAFETY: `func` is a live function of this module's context.
        check_cu(
            unsafe {
                (self.ctx.api().cu_func_set_attribute)(
                    func,
                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    bytes,
                )
            },
            "cuFuncSetAttribute failed",
        )
    }

    /// Launches a 1D grid of `(block_x, block_y, 1)` thread blocks on `stream`, giving each block
    /// `shared_bytes` of dynamic shared memory (the kernel's `extern __shared__` array).
    ///
    /// # Safety
    /// `params` must point to valid kernel argument storage matching `func`'s ABI signature
    /// until `cuLaunchKernel` returns (CUDA driver copies argument values synchronously on launch).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_2d_shared(
        &self,
        func: CuFunction,
        grid_x: u32,
        block_x: u32,
        block_y: u32,
        shared_bytes: u32,
        stream: &CudaStream,
        params: &mut [*mut c_void],
    ) -> Result<(), BackendError> {
        // SAFETY: forwarded from the caller.
        unsafe {
            self.launch_3d(
                func,
                [grid_x, 1, 1],
                [block_x, block_y, 1],
                shared_bytes,
                stream,
                params,
            )
        }
    }

    /// Launches a 3D grid of 3D thread blocks on `stream` with `shared_bytes` of dynamic shared
    /// memory.
    ///
    /// # Safety
    /// `params` must point to valid kernel argument storage matching `func`'s ABI signature
    /// until `cuLaunchKernel` returns.
    pub unsafe fn launch_3d(
        &self,
        func: CuFunction,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        stream: &CudaStream,
        params: &mut [*mut c_void],
    ) -> Result<(), BackendError> {
        if grid.contains(&0) || block.contains(&0) {
            return Err(BackendError::InvalidCapability(
                "CUDA kernel launch grid and block dimensions must be non-zero",
            ));
        }
        self.ctx.make_current()?;
        // SAFETY: caller guarantees `params` match `func`'s kernel signature.
        check_cu(
            unsafe {
                (self.ctx.api().cu_launch_kernel)(
                    func,
                    grid[0] as c_uint,
                    grid[1] as c_uint,
                    grid[2] as c_uint,
                    block[0] as c_uint,
                    block[1] as c_uint,
                    block[2] as c_uint,
                    shared_bytes as c_uint,
                    stream.raw(),
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                )
            },
            "cuLaunchKernel failed",
        )
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        // SAFETY: `self.raw` is unloaded once before `self.ctx` drops.
        unsafe {
            let _ = (self.ctx.api().cu_module_unload)(self.raw);
        }
    }
}
