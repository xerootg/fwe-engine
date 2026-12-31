//! Thin dynamic loader for `libamdhip64.so` and `libhiprtc.so` on Linux (zero link-time ROCm deps).
//!
//! All symbol lookups happen once at runtime/compiler initialization and are owned by RAII handles
//! in `raii.rs` and `hiprtc.rs`. Non-Linux or non-`hip` builds never compile this module.
//!
//! Verified against ROCm 10.2.0 (`amdrocm-runtime10.2`):
//! - `/opt/rocm/lib/libamdhip64.so -> libamdhip64.so.7 -> libamdhip64.so.7.17.26434-0000000`
//! - `/opt/rocm/lib/libhiprtc.so -> libhiprtc.so.7 -> libhiprtc.so.7.17.26434-0000000`

use core::ffi::{c_char, c_int, c_uint, c_void};
use std::ffi::CStr;

use crate::memory_plan::MIN_HOST_PAGE_BYTES;

use fwe_core::backend::BackendError;

pub type HipError = c_int;
pub type HipDevice = c_int;
pub type HipContext = *mut c_void;
pub type HipModule = *mut c_void;
pub type HipFunction = *mut c_void;
pub type HipStream = *mut c_void;
pub type HiprtcResult = c_int;
pub type HiprtcProgram = *mut c_void;

pub const HIP_SUCCESS: HipError = 0;
pub const HIPRTC_SUCCESS: HiprtcResult = 0;

/// `hipStreamNonBlocking` (`0x01` in `hip_runtime_api.h`).
pub const HIP_STREAM_NON_BLOCKING: c_uint = 0x01;

/// `hipDeviceAttribute_t` values verified from ROCm 10.2.0 `hip_runtime_api.h`.
pub const HIP_DEVICE_ATTRIBUTE_INTEGRATED: c_int = 16;
pub const HIP_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 19;
pub const HIP_DEVICE_ATTRIBUTE_MANAGED_MEMORY: c_int = 24;
pub const HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 63;
pub const HIP_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 74;
pub const HIP_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 87;
pub const HIP_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED: c_int = 90;

/// Managed-memory attachment and coarse-grained advice constants verified from ROCm 10.2.0
/// `hip_runtime_api.h`.
pub const HIP_MEM_ATTACH_GLOBAL: c_uint = 0x01;
pub const HIP_MEM_ADVISE_SET_COARSE_GRAIN: c_int = 100;

/// `hipHostRegister` flags (`hip_runtime_api.h`).
pub const HIP_HOST_REGISTER_PORTABLE: c_uint = 0x01;
pub const HIP_HOST_REGISTER_MAPPED: c_uint = 0x02;
pub const HIP_HOST_REGISTER_READ_ONLY: c_uint = 0x08;

/// `HIP_LAUNCH_PARAM_*` sentinel pointers for bounded packed-buffer `hipModuleLaunchKernel` `extra`.
/// Note `HIP_LAUNCH_PARAM_END` is `0x03` in `hip_runtime_api.h` (unlike CUDA's `0x00`).
pub const HIP_LAUNCH_PARAM_BUFFER_POINTER: *mut c_void = core::ptr::without_provenance_mut(1);
pub const HIP_LAUNCH_PARAM_BUFFER_SIZE: *mut c_void = core::ptr::without_provenance_mut(2);
pub const HIP_LAUNCH_PARAM_END: *mut c_void = core::ptr::without_provenance_mut(3);

/// Byte layout constants for `hipDeviceProp_tR0600` (`hipGetDevicePropertiesR0600`), verified
/// against ROCm 10.2.0 (`sizeof == 1472`, `offsetof(gcnArchName) == 1160`, `len == 256`).
pub const HIP_DEVICE_PROP_R0600_BYTES: usize = 1472;
pub const HIP_DEVICE_PROP_GCN_ARCH_NAME_OFFSET: usize = 1160;
pub const HIP_DEVICE_PROP_GCN_ARCH_NAME_LEN: usize = 256;

const RTLD_NOW: c_int = 0x0002;
const RTLD_LOCAL: c_int = 0x0000;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

/// Resolved `libamdhip64.so` runtime API function table.
pub struct HipRuntimeApi {
    lib_handle: *mut c_void,
    pub hip_init: unsafe extern "C" fn(c_uint) -> HipError,
    pub hip_get_device_count: unsafe extern "C" fn(*mut c_int) -> HipError,
    pub hip_device_get: unsafe extern "C" fn(*mut HipDevice, c_int) -> HipError,
    pub hip_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, HipDevice) -> HipError,
    pub hip_device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, HipDevice) -> HipError,
    pub hip_get_device_properties: unsafe extern "C" fn(*mut c_void, c_int) -> HipError,
    pub hip_device_primary_ctx_retain: unsafe extern "C" fn(*mut HipContext, HipDevice) -> HipError,
    pub hip_device_primary_ctx_release: unsafe extern "C" fn(HipDevice) -> HipError,
    pub hip_ctx_set_current: unsafe extern "C" fn(HipContext) -> HipError,
    pub hip_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> HipError,
    pub hip_malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> HipError,
    pub hip_malloc_managed: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> HipError,
    pub hip_mem_advise: unsafe extern "C" fn(*const c_void, usize, c_int, c_int) -> HipError,
    pub hip_free: unsafe extern "C" fn(*mut c_void) -> HipError,
    pub hip_host_malloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> HipError,
    pub hip_host_free: unsafe extern "C" fn(*mut c_void) -> HipError,
    pub hip_host_get_device_pointer:
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, c_uint) -> HipError,
    pub hip_host_register: unsafe extern "C" fn(*mut c_void, usize, c_uint) -> HipError,
    pub hip_host_unregister: unsafe extern "C" fn(*mut c_void) -> HipError,
    pub hip_memcpy_h_to_d_async:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, HipStream) -> HipError,
    pub hip_memcpy_d_to_h_async:
        unsafe extern "C" fn(*mut c_void, *mut c_void, usize, HipStream) -> HipError,
    pub hip_memcpy_d_to_d_async:
        unsafe extern "C" fn(*mut c_void, *mut c_void, usize, HipStream) -> HipError,
    pub hip_memset_async: unsafe extern "C" fn(*mut c_void, c_int, usize, HipStream) -> HipError,
    pub hip_stream_create_with_flags: unsafe extern "C" fn(*mut HipStream, c_uint) -> HipError,
    pub hip_stream_destroy: unsafe extern "C" fn(HipStream) -> HipError,
    pub hip_stream_synchronize: unsafe extern "C" fn(HipStream) -> HipError,
    pub hip_module_load_data: unsafe extern "C" fn(*mut HipModule, *const c_void) -> HipError,
    pub hip_module_unload: unsafe extern "C" fn(HipModule) -> HipError,
    pub hip_module_get_function:
        unsafe extern "C" fn(*mut HipFunction, HipModule, *const c_char) -> HipError,
    pub hip_module_launch_kernel: unsafe extern "C" fn(
        HipFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        HipStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> HipError,
}

// SAFETY: `HipRuntimeApi` holds only immutable resolved function pointers and an opaque dlopen handle.
unsafe impl Send for HipRuntimeApi {}
unsafe impl Sync for HipRuntimeApi {}

impl core::fmt::Debug for HipRuntimeApi {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HipRuntimeApi").finish_non_exhaustive()
    }
}

impl Drop for HipRuntimeApi {
    fn drop(&mut self) {
        if !self.lib_handle.is_null() {
            // SAFETY: `lib_handle` was returned by `dlopen` and is closed once on Drop.
            unsafe {
                let _ = dlclose(self.lib_handle);
            }
        }
    }
}

/// Resolved `libhiprtc.so` runtime code-object compiler API function table.
pub struct HiprtcApi {
    lib_handle: *mut c_void,
    pub create_program: unsafe extern "C" fn(
        *mut HiprtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> HiprtcResult,
    pub destroy_program: unsafe extern "C" fn(*mut HiprtcProgram) -> HiprtcResult,
    pub compile_program:
        unsafe extern "C" fn(HiprtcProgram, c_int, *const *const c_char) -> HiprtcResult,
    pub get_code_size: unsafe extern "C" fn(HiprtcProgram, *mut usize) -> HiprtcResult,
    pub get_code: unsafe extern "C" fn(HiprtcProgram, *mut c_char) -> HiprtcResult,
    pub get_program_log_size: unsafe extern "C" fn(HiprtcProgram, *mut usize) -> HiprtcResult,
    pub get_program_log: unsafe extern "C" fn(HiprtcProgram, *mut c_char) -> HiprtcResult,
    pub get_error_string: unsafe extern "C" fn(HiprtcResult) -> *const c_char,
    pub version: unsafe extern "C" fn(*mut c_int, *mut c_int) -> HiprtcResult,
}

// SAFETY: `HiprtcApi` holds only immutable resolved function pointers and an opaque dlopen handle.
unsafe impl Send for HiprtcApi {}
unsafe impl Sync for HiprtcApi {}

impl core::fmt::Debug for HiprtcApi {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HiprtcApi").finish_non_exhaustive()
    }
}

impl Drop for HiprtcApi {
    fn drop(&mut self) {
        if !self.lib_handle.is_null() {
            // SAFETY: `lib_handle` was returned by `dlopen` and is closed once on Drop.
            unsafe {
                let _ = dlclose(self.lib_handle);
            }
        }
    }
}

/// Loads a required symbol from a `dlopen` handle.
///
/// # Safety
/// `T` must match the exact C ABI function pointer signature of `sym`.
unsafe fn load_sym<T: Copy>(handle: *mut c_void, sym: &'static CStr) -> Result<T, BackendError> {
    // SAFETY: `handle` is valid and `sym` is a NUL-terminated static CStr.
    let ptr = unsafe { dlsym(handle, sym.as_ptr()) };
    if ptr.is_null() {
        return Err(BackendError::HardwareUnavailable(
            "required HIP/hipRTC symbol missing from shared library",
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

/// Candidate shared library names for `libamdhip64` (preferring versioned ROCm 7/10 soname `.so.7`).
pub const AMDHIP64_SONAMES: [&CStr; 5] = [
    c"libamdhip64.so.7",
    c"libamdhip64.so",
    c"/opt/rocm/lib/libamdhip64.so.7",
    c"/opt/rocm/core-10.2/lib/libamdhip64.so.7",
    c"/opt/rocm/lib/libamdhip64.so",
];

/// Candidate shared library names for `libhiprtc` (preferring versioned ROCm 7/10 soname `.so.7`).
pub const HIPRTC_SONAMES: [&CStr; 5] = [
    c"libhiprtc.so.7",
    c"libhiprtc.so",
    c"/opt/rocm/lib/libhiprtc.so.7",
    c"/opt/rocm/core-10.2/lib/libhiprtc.so.7",
    c"/opt/rocm/lib/libhiprtc.so",
];

impl HipRuntimeApi {
    /// Dynamically opens `libamdhip64.so.7` (or `libamdhip64.so`) and resolves all runtime entry points.
    pub fn load() -> Result<Self, BackendError> {
        let mut raw_handle = core::ptr::null_mut();
        for name in AMDHIP64_SONAMES {
            // SAFETY: `name` is a valid static CStr.
            raw_handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if !raw_handle.is_null() {
                break;
            }
        }
        if raw_handle.is_null() {
            return Err(BackendError::HardwareUnavailable(
                "libamdhip64.so.7 not found on host",
            ));
        }
        let mut guard = DlGuard(raw_handle);

        // SAFETY: Signatures match ROCm 10.2.0 `hip_runtime_api.h`.
        let api = unsafe {
            Self {
                lib_handle: raw_handle,
                hip_init: load_sym(raw_handle, c"hipInit")?,
                hip_get_device_count: load_sym(raw_handle, c"hipGetDeviceCount")?,
                hip_device_get: load_sym(raw_handle, c"hipDeviceGet")?,
                hip_device_get_name: load_sym(raw_handle, c"hipDeviceGetName")?,
                hip_device_get_attribute: load_sym(raw_handle, c"hipDeviceGetAttribute")?,
                hip_get_device_properties: load_sym(raw_handle, c"hipGetDevicePropertiesR0600")?,
                hip_device_primary_ctx_retain: load_sym(raw_handle, c"hipDevicePrimaryCtxRetain")?,
                hip_device_primary_ctx_release: load_sym(
                    raw_handle,
                    c"hipDevicePrimaryCtxRelease",
                )?,
                hip_ctx_set_current: load_sym(raw_handle, c"hipCtxSetCurrent")?,
                hip_mem_get_info: load_sym(raw_handle, c"hipMemGetInfo")?,
                hip_malloc: load_sym(raw_handle, c"hipMalloc")?,
                hip_malloc_managed: load_sym(raw_handle, c"hipMallocManaged")?,
                hip_mem_advise: load_sym(raw_handle, c"hipMemAdvise")?,
                hip_free: load_sym(raw_handle, c"hipFree")?,
                hip_host_malloc: load_sym(raw_handle, c"hipHostMalloc")?,
                hip_host_free: load_sym(raw_handle, c"hipHostFree")?,
                hip_host_get_device_pointer: load_sym(raw_handle, c"hipHostGetDevicePointer")?,
                hip_host_register: load_sym(raw_handle, c"hipHostRegister")?,
                hip_host_unregister: load_sym(raw_handle, c"hipHostUnregister")?,
                hip_memcpy_h_to_d_async: load_sym(raw_handle, c"hipMemcpyHtoDAsync")?,
                hip_memcpy_d_to_h_async: load_sym(raw_handle, c"hipMemcpyDtoHAsync")?,
                hip_memcpy_d_to_d_async: load_sym(raw_handle, c"hipMemcpyDtoDAsync")?,
                hip_memset_async: load_sym(raw_handle, c"hipMemsetAsync")?,
                hip_stream_create_with_flags: load_sym(raw_handle, c"hipStreamCreateWithFlags")?,
                hip_stream_destroy: load_sym(raw_handle, c"hipStreamDestroy")?,
                hip_stream_synchronize: load_sym(raw_handle, c"hipStreamSynchronize")?,
                hip_module_load_data: load_sym(raw_handle, c"hipModuleLoadData")?,
                hip_module_unload: load_sym(raw_handle, c"hipModuleUnload")?,
                hip_module_get_function: load_sym(raw_handle, c"hipModuleGetFunction")?,
                hip_module_launch_kernel: load_sym(raw_handle, c"hipModuleLaunchKernel")?,
            }
        };
        guard.0 = core::ptr::null_mut();
        Ok(api)
    }
}

impl HiprtcApi {
    /// Dynamically opens `libhiprtc.so.7` (or `libhiprtc.so`) and resolves all compiler entry points.
    pub fn load() -> Result<Self, BackendError> {
        let mut raw_handle = core::ptr::null_mut();
        for name in HIPRTC_SONAMES {
            // SAFETY: `name` is a valid static CStr.
            raw_handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if !raw_handle.is_null() {
                break;
            }
        }
        if raw_handle.is_null() {
            return Err(BackendError::HardwareUnavailable(
                "libhiprtc.so.7 not found on host",
            ));
        }
        let mut guard = DlGuard(raw_handle);

        // SAFETY: Signatures match ROCm 10.2.0 `hiprtc.h`.
        let api = unsafe {
            Self {
                lib_handle: raw_handle,
                create_program: load_sym(raw_handle, c"hiprtcCreateProgram")?,
                destroy_program: load_sym(raw_handle, c"hiprtcDestroyProgram")?,
                compile_program: load_sym(raw_handle, c"hiprtcCompileProgram")?,
                get_code_size: load_sym(raw_handle, c"hiprtcGetCodeSize")?,
                get_code: load_sym(raw_handle, c"hiprtcGetCode")?,
                get_program_log_size: load_sym(raw_handle, c"hiprtcGetProgramLogSize")?,
                get_program_log: load_sym(raw_handle, c"hiprtcGetProgramLog")?,
                get_error_string: load_sym(raw_handle, c"hiprtcGetErrorString")?,
                version: load_sym(raw_handle, c"hiprtcVersion")?,
            }
        };
        guard.0 = core::ptr::null_mut();
        Ok(api)
    }
}

/// Queries the active OS virtual memory page size in bytes (`sysconf(_SC_PAGESIZE)`).
pub fn host_page_size_bytes() -> Result<u64, BackendError> {
    // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions on Unix.
    let raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let Ok(bytes) = u64::try_from(raw) else {
        return Err(BackendError::HardwareUnavailable(
            "sysconf(_SC_PAGESIZE) returned non-positive page size",
        ));
    };
    if bytes < MIN_HOST_PAGE_BYTES || !bytes.is_power_of_two() {
        return Err(BackendError::HardwareUnavailable(
            "sysconf(_SC_PAGESIZE) returned a page size below 4 KiB or not a power of two",
        ));
    }
    Ok(bytes)
}

/// Queries unprivileged available filesystem bytes (`f_bavail * f_frsize`) for `path`.
#[cfg(all(test, feature = "hip-device-tests"))]
pub fn fs_available_bytes(path: &std::path::Path) -> Option<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let c_path = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut st: libc::statvfs = unsafe { core::mem::zeroed() };
    // SAFETY: `c_path` is a valid NUL-terminated path and `st` is writable.
    let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut st) };
    if rc != 0 {
        return None;
    }
    #[allow(clippy::unnecessary_cast)]
    let bavail = st.f_bavail as u64;
    #[allow(clippy::unnecessary_cast)]
    let frsize = st.f_frsize as u64;
    bavail.checked_mul(frsize)
}
