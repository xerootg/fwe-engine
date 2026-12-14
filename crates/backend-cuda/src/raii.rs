//! Safe RAII wrappers for CUDA contexts, VRAM buffers, page-locked host staging,
//! streams, and NVRTC-compiled PTX kernel modules.

use core::ffi::{c_char, c_int, c_uint, c_void};
use std::ffi::{CStr, CString};
use std::sync::Arc;

use fwe_core::backend::BackendError;

use crate::sys::{
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_MEMHOSTALLOC_PORTABLE, CU_STREAM_NON_BLOCKING, CUDA_SUCCESS, CuContext, CuDevice,
    CuDevicePtr, CuFunction, CuModule, CuResult, CuStream, CudaDriverApi, NVRTC_SUCCESS, NvrtcApi,
    NvrtcProgram,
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
            return Err(BackendError::InvalidCapability(format!(
                "CUDA H2D copy range [{dst_byte_offset}, {end}) exceeds buffer length {}",
                self.byte_len
            )));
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
    /// Compiles CUDA C source with `libnvrtc.so` for the device's compute capability and loads PTX.
    pub fn compile_and_load(
        ctx: Arc<CudaContext>,
        source: &str,
        unit_name: &str,
    ) -> Result<Self, BackendError> {
        let ptx = compile_cu_to_ptx(source, unit_name, ctx.compute_capability())?;
        ctx.make_current()?;
        let mut raw: CuModule = core::ptr::null_mut();
        // SAFETY: `ptx` is NUL-terminated PTX text valid for the duration of `cuModuleLoadData`.
        check_cu(
            unsafe { (ctx.api().cu_module_load_data)(&mut raw, ptx.as_ptr().cast::<c_void>()) },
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

    /// Launches a 1D grid of `(block_x, block_y, 1)` thread blocks on `stream`.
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
        self.ctx.make_current()?;
        // SAFETY: caller guarantees `params` match `func`'s kernel signature.
        check_cu(
            unsafe {
                (self.ctx.api().cu_launch_kernel)(
                    func,
                    grid_x as c_uint,
                    1,
                    1,
                    block_x as c_uint,
                    block_y as c_uint,
                    1,
                    0,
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

fn compile_cu_to_ptx(
    source: &str,
    unit_name: &str,
    compute_cap: (u32, u32),
) -> Result<Vec<u8>, BackendError> {
    let nvrtc = NvrtcApi::load()?;
    let src_c = CString::new(source)
        .map_err(|_| BackendError::InvalidCapability("CUDA kernel source contains NUL byte"))?;
    let name_c = CString::new(unit_name)
        .map_err(|_| BackendError::InvalidCapability("CUDA unit name contains NUL byte"))?;
    let arch_opt = CString::new(format!(
        "--gpu-architecture=compute_{}{}",
        compute_cap.0, compute_cap.1
    ))
    .map_err(|_| BackendError::InvalidCapability("invalid compute arch string"))?;

    let mut prog: NvrtcProgram = core::ptr::null_mut();
    // SAFETY: valid CStrings and out pointer.
    let rc = unsafe {
        (nvrtc.create_program)(
            &mut prog,
            src_c.as_ptr(),
            name_c.as_ptr(),
            0,
            core::ptr::null(),
            core::ptr::null(),
        )
    };
    if rc != NVRTC_SUCCESS {
        return Err(BackendError::HardwareUnavailable(
            "nvrtcCreateProgram failed",
        ));
    }

    struct ProgGuard<'a> {
        nvrtc: &'a NvrtcApi,
        prog: NvrtcProgram,
    }
    impl Drop for ProgGuard<'_> {
        fn drop(&mut self) {
            if !self.prog.is_null() {
                // SAFETY: destroys live `nvrtcProgram` once on scope exit.
                unsafe {
                    let _ = (self.nvrtc.destroy_program)(&mut self.prog);
                }
            }
        }
    }
    let _guard = ProgGuard {
        nvrtc: &nvrtc,
        prog,
    };

    let opts = [arch_opt.as_ptr()];
    // SAFETY: `opts` contains valid NUL-terminated option strings.
    let rc_compile = unsafe { (nvrtc.compile_program)(prog, opts.len() as c_int, opts.as_ptr()) };
    if rc_compile != NVRTC_SUCCESS {
        return Err(BackendError::HardwareUnavailable(
            "NVRTC failed to compile CUDA kernel source",
        ));
    }

    let mut ptx_size: usize = 0;
    // SAFETY: valid out pointer on compiled `prog`.
    if unsafe { (nvrtc.get_ptx_size)(prog, &mut ptx_size) } != NVRTC_SUCCESS || ptx_size == 0 {
        return Err(BackendError::HardwareUnavailable("nvrtcGetPTXSize failed"));
    }
    let mut ptx = vec![0u8; ptx_size];
    // SAFETY: `ptx` has `ptx_size` writable bytes.
    if unsafe { (nvrtc.get_ptx)(prog, ptx.as_mut_ptr().cast::<c_char>()) } != NVRTC_SUCCESS {
        return Err(BackendError::HardwareUnavailable("nvrtcGetPTX failed"));
    }
    if ptx.last().copied() != Some(0) {
        ptx.push(0);
    }
    Ok(ptx)
}
