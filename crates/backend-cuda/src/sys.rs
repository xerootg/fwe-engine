//! Thin dynamic loader for `libcuda.so.1` and `libnvrtc.so` on Linux (zero link-time CUDA deps).
//!
//! All symbol lookups happen once at driver initialization and are owned by RAII handles in
//! `raii.rs`. Non-Linux or non-`cuda` builds never compile this module.

use core::ffi::{c_char, c_int, c_uint, c_void};
use std::ffi::CStr;

use fwe_core::backend::BackendError;

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;

/// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`: raises a function's dynamic
/// shared-memory ceiling past the 48 KiB default.
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_uint = 0;

/// `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`: the largest dynamic
/// shared-memory request a single block can opt into on this device.
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
pub type CuDevicePtr = u64;
pub type NvrtcResult = c_int;
pub type NvrtcProgram = *mut c_void;

pub const CUDA_SUCCESS: CuResult = 0;
pub const CUDA_ERROR_INVALID_VALUE: CuResult = 1;
pub const CUDA_ERROR_NOT_READY: CuResult = 600;
pub const NVRTC_SUCCESS: NvrtcResult = 0;

/// `CU_DEVICE_ATTRIBUTE_*` selectors queried during `CudaContext::retain`.
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
pub const CU_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 10;
pub const CU_DEVICE_ATTRIBUTE_INTEGRATED: c_int = 18;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS: c_int = 88;
pub const CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES: c_int = 100;

/// `CU_STREAM_NON_BLOCKING`.
pub const CU_STREAM_NON_BLOCKING: c_uint = 1;

/// `CU_MEMHOSTALLOC_*` and `CU_MEMHOSTREGISTER_*` flags.
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;
pub const CU_MEMHOSTREGISTER_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTREGISTER_DEVICEMAP: c_uint = 0x02;
pub const CU_MEMHOSTREGISTER_READ_ONLY: c_uint = 0x08;

/// `CU_LAUNCH_PARAM_*` sentinel pointers for bounded packed-buffer `cuLaunchKernel` `extra`.
pub const CU_LAUNCH_PARAM_END: *mut c_void = core::ptr::null_mut();
pub const CU_LAUNCH_PARAM_BUFFER_POINTER: *mut c_void = core::ptr::without_provenance_mut(1);
pub const CU_LAUNCH_PARAM_BUFFER_SIZE: *mut c_void = core::ptr::without_provenance_mut(2);

pub type CuFuncGetParamInfoFn =
    unsafe extern "C" fn(CuFunction, usize, *mut usize, *mut usize) -> CuResult;

const RTLD_NOW: c_int = 0x0002;
const RTLD_LOCAL: c_int = 0x0000;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

/// Resolved `libcuda.so.1` driver API function table.
pub struct CudaDriverApi {
    lib_handle: *mut c_void,
    pub cu_init: unsafe extern "C" fn(c_uint) -> CuResult,
    pub cu_device_get_count: unsafe extern "C" fn(*mut c_int) -> CuResult,
    pub cu_device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    pub cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    pub cu_device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult,
    pub cu_device_primary_ctx_retain: unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult,
    pub cu_device_primary_ctx_release: unsafe extern "C" fn(CuDevice) -> CuResult,
    pub cu_ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult,
    pub cu_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
    pub cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    pub cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    pub cu_mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult,
    pub cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> CuResult,
    pub cu_mem_host_get_device_pointer:
        unsafe extern "C" fn(*mut CuDevicePtr, *mut c_void, c_uint) -> CuResult,
    pub cu_mem_host_register: unsafe extern "C" fn(*mut c_void, usize, c_uint) -> CuResult,
    pub cu_mem_host_unregister: unsafe extern "C" fn(*mut c_void) -> CuResult,
    pub cu_memcpy_h_to_d_async:
        unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult,
    pub cu_memcpy_d_to_h_async:
        unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult,
    pub cu_memcpy_d_to_d_async:
        unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult,
    pub cu_memset_d8_async: unsafe extern "C" fn(CuDevicePtr, u8, usize, CuStream) -> CuResult,
    pub cu_stream_create: unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult,
    pub cu_stream_destroy: unsafe extern "C" fn(CuStream) -> CuResult,
    pub cu_stream_query: unsafe extern "C" fn(CuStream) -> CuResult,
    pub cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> CuResult,
    pub cu_event_create: unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult,
    pub cu_event_destroy: unsafe extern "C" fn(CuEvent) -> CuResult,
    pub cu_event_record: unsafe extern "C" fn(CuEvent, CuStream) -> CuResult,
    pub cu_event_elapsed_time: unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> CuResult,
    pub cu_func_set_attribute: unsafe extern "C" fn(CuFunction, c_uint, c_uint) -> CuResult,
    pub cu_module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    pub cu_module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
    pub cu_module_get_function:
        unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    pub cu_func_get_param_info: CuFuncGetParamInfoFn,
    pub cu_launch_kernel: unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
}

// SAFETY: `CudaDriverApi` holds only immutable resolved function pointers and an opaque dlopen handle.
unsafe impl Send for CudaDriverApi {}
unsafe impl Sync for CudaDriverApi {}

impl std::fmt::Debug for CudaDriverApi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaDriverApi").finish_non_exhaustive()
    }
}

impl Drop for CudaDriverApi {
    fn drop(&mut self) {
        if !self.lib_handle.is_null() {
            // SAFETY: `lib_handle` was returned by `dlopen` and is closed exactly once on Drop.
            unsafe {
                let _ = dlclose(self.lib_handle);
            }
        }
    }
}

/// Resolved `libnvrtc.so` runtime PTX compiler API function table.
pub struct NvrtcApi {
    lib_handle: *mut c_void,
    pub create_program: unsafe extern "C" fn(
        *mut NvrtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> NvrtcResult,
    pub destroy_program: unsafe extern "C" fn(*mut NvrtcProgram) -> NvrtcResult,
    pub compile_program:
        unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> NvrtcResult,
    pub get_ptx_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    pub get_ptx: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
    pub get_program_log_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    pub get_program_log: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
    pub get_error_string: unsafe extern "C" fn(NvrtcResult) -> *const c_char,
    pub version: unsafe extern "C" fn(*mut c_int, *mut c_int) -> NvrtcResult,
    pub get_num_supported_archs: unsafe extern "C" fn(*mut c_int) -> NvrtcResult,
    pub get_supported_archs: unsafe extern "C" fn(*mut c_int) -> NvrtcResult,
}

// SAFETY: `NvrtcApi` holds only immutable resolved function pointers and an opaque dlopen handle.
unsafe impl Send for NvrtcApi {}
unsafe impl Sync for NvrtcApi {}

impl std::fmt::Debug for NvrtcApi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NvrtcApi").finish_non_exhaustive()
    }
}

impl Drop for NvrtcApi {
    fn drop(&mut self) {
        if !self.lib_handle.is_null() {
            // SAFETY: `lib_handle` was returned by `dlopen` and is closed exactly once on Drop.
            unsafe {
                let _ = dlclose(self.lib_handle);
            }
        }
    }
}

/// Helper to load a symbol from a `dlopen` handle.
///
/// # Safety
/// `T` must match the exact C ABI function pointer signature of `sym`.
unsafe fn load_sym<T: Copy>(handle: *mut c_void, sym: &'static CStr) -> Result<T, BackendError> {
    // SAFETY: `handle` is valid and `sym` is a NUL-terminated static CStr.
    let ptr = unsafe { dlsym(handle, sym.as_ptr()) };
    if ptr.is_null() {
        return Err(BackendError::HardwareUnavailable(
            "required CUDA/NVRTC symbol missing from shared library",
        ));
    }
    // SAFETY: Caller guarantees `T` is a C function pointer matching `sym`.
    Ok(unsafe { core::mem::transmute_copy::<*mut c_void, T>(&ptr) })
}

struct DlGuard(*mut c_void);
impl Drop for DlGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was opened with `dlopen` and ownership was not transferred.
            unsafe {
                let _ = dlclose(self.0);
            }
        }
    }
}

impl CudaDriverApi {
    /// Dynamically opens `libcuda.so.1` and resolves all driver entry points.
    pub fn load() -> Result<Self, BackendError> {
        let names: [&CStr; 2] = [c"libcuda.so.1", c"libcuda.so"];
        let mut raw_handle = core::ptr::null_mut();
        for name in names {
            // SAFETY: `name` is a valid static CStr.
            raw_handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if !raw_handle.is_null() {
                break;
            }
        }
        if raw_handle.is_null() {
            return Err(BackendError::HardwareUnavailable(
                "libcuda.so.1 not found on host",
            ));
        }
        let mut guard = DlGuard(raw_handle);

        // SAFETY: Signatures match the official CUDA Driver API (`cuda.h`).
        let api = unsafe {
            Self {
                lib_handle: raw_handle,
                cu_init: load_sym(raw_handle, c"cuInit")?,
                cu_device_get_count: load_sym(raw_handle, c"cuDeviceGetCount")?,
                cu_device_get: load_sym(raw_handle, c"cuDeviceGet")?,
                cu_device_get_name: load_sym(raw_handle, c"cuDeviceGetName")?,
                cu_device_get_attribute: load_sym(raw_handle, c"cuDeviceGetAttribute")?,
                cu_device_primary_ctx_retain: load_sym(raw_handle, c"cuDevicePrimaryCtxRetain")?,
                cu_device_primary_ctx_release: load_sym(
                    raw_handle,
                    c"cuDevicePrimaryCtxRelease_v2",
                )?,
                cu_ctx_set_current: load_sym(raw_handle, c"cuCtxSetCurrent")?,
                cu_mem_get_info: load_sym(raw_handle, c"cuMemGetInfo_v2")?,
                cu_mem_alloc: load_sym(raw_handle, c"cuMemAlloc_v2")?,
                cu_mem_free: load_sym(raw_handle, c"cuMemFree_v2")?,
                cu_mem_host_alloc: load_sym(raw_handle, c"cuMemHostAlloc")?,
                cu_mem_free_host: load_sym(raw_handle, c"cuMemFreeHost")?,
                cu_mem_host_get_device_pointer: load_sym(
                    raw_handle,
                    c"cuMemHostGetDevicePointer_v2",
                )?,
                cu_mem_host_register: load_sym(raw_handle, c"cuMemHostRegister_v2")?,
                cu_mem_host_unregister: load_sym(raw_handle, c"cuMemHostUnregister")?,
                cu_memcpy_h_to_d_async: load_sym(raw_handle, c"cuMemcpyHtoDAsync_v2")?,
                cu_memcpy_d_to_h_async: load_sym(raw_handle, c"cuMemcpyDtoHAsync_v2")?,
                cu_memcpy_d_to_d_async: load_sym(raw_handle, c"cuMemcpyDtoDAsync_v2")?,
                cu_memset_d8_async: load_sym(raw_handle, c"cuMemsetD8Async")?,
                cu_stream_create: load_sym(raw_handle, c"cuStreamCreate")?,
                cu_stream_destroy: load_sym(raw_handle, c"cuStreamDestroy_v2")?,
                cu_stream_query: load_sym(raw_handle, c"cuStreamQuery")?,
                cu_stream_synchronize: load_sym(raw_handle, c"cuStreamSynchronize")?,
                cu_event_create: load_sym(raw_handle, c"cuEventCreate")?,
                cu_event_destroy: load_sym(raw_handle, c"cuEventDestroy_v2")?,
                cu_event_record: load_sym(raw_handle, c"cuEventRecord")?,
                cu_event_elapsed_time: load_sym(raw_handle, c"cuEventElapsedTime")?,
                cu_func_set_attribute: load_sym(raw_handle, c"cuFuncSetAttribute")?,
                cu_module_load_data: load_sym(raw_handle, c"cuModuleLoadData")?,
                cu_module_unload: load_sym(raw_handle, c"cuModuleUnload")?,
                cu_module_get_function: load_sym(raw_handle, c"cuModuleGetFunction")?,
                cu_func_get_param_info: load_sym(raw_handle, c"cuFuncGetParamInfo")?,
                cu_launch_kernel: load_sym(raw_handle, c"cuLaunchKernel")?,
            }
        };
        guard.0 = core::ptr::null_mut();
        Ok(api)
    }
}

impl NvrtcApi {
    /// Dynamically opens `libnvrtc.so` (trying CUDA 13, 12, and unversioned sonames).
    pub fn load() -> Result<Self, BackendError> {
        let names: [&CStr; 4] = [
            c"libnvrtc.so.13",
            c"libnvrtc.so.12",
            c"libnvrtc.so",
            c"/usr/local/cuda/lib64/libnvrtc.so",
        ];
        let mut raw_handle = core::ptr::null_mut();
        for name in names {
            // SAFETY: `name` is a valid static CStr.
            raw_handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if !raw_handle.is_null() {
                break;
            }
        }
        if raw_handle.is_null() {
            return Err(BackendError::HardwareUnavailable(
                "libnvrtc.so not found on host",
            ));
        }
        let mut guard = DlGuard(raw_handle);

        // SAFETY: Signatures match the official NVRTC API (`nvrtc.h`).
        let api = unsafe {
            Self {
                lib_handle: raw_handle,
                create_program: load_sym(raw_handle, c"nvrtcCreateProgram")?,
                destroy_program: load_sym(raw_handle, c"nvrtcDestroyProgram")?,
                compile_program: load_sym(raw_handle, c"nvrtcCompileProgram")?,
                get_ptx_size: load_sym(raw_handle, c"nvrtcGetPTXSize")?,
                get_ptx: load_sym(raw_handle, c"nvrtcGetPTX")?,
                get_program_log_size: load_sym(raw_handle, c"nvrtcGetProgramLogSize")?,
                get_program_log: load_sym(raw_handle, c"nvrtcGetProgramLog")?,
                get_error_string: load_sym(raw_handle, c"nvrtcGetErrorString")?,
                version: load_sym(raw_handle, c"nvrtcVersion")?,
                get_num_supported_archs: load_sym(raw_handle, c"nvrtcGetNumSupportedArchs")?,
                get_supported_archs: load_sym(raw_handle, c"nvrtcGetSupportedArchs")?,
            }
        };
        guard.0 = core::ptr::null_mut();
        Ok(api)
    }
}
