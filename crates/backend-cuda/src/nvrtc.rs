//! Device-code compilation: the kernel units this backend ships and how NVRTC turns them into PTX.
//!
//! Every `.cu` file under `kernels/` is embedded here as a [`KernelUnit`] and compiled at runtime
//! for a virtual architecture (`compute_XY`). The PTX is forward compatible, so when the loaded
//! NVRTC does not know the device's own architecture (an older toolkit on a newer GPU) the compile
//! targets the newest architecture NVRTC supports that is not above the device's, and the driver
//! JIT-compiles that PTX for the device. Compiling needs only `libnvrtc`, never a GPU, which is what
//! `fwe verify-nvrtc` relies on.

use core::ffi::CStr;
use core::fmt;

pub use fwe_core::backend::KernelUnit;
use fwe_core::backend::{
    BackendError, CompileOptions, CompiledModule, DeviceCodeCompiler, DeviceTarget, KernelBundle,
};

/// A CUDA virtual architecture (`compute_XY`), parsed once from a device or an operator string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ComputeArch {
    major: u32,
    minor: u32,
}

impl ComputeArch {
    /// Builds an architecture from a device's compute capability (`major` in `1..=99`, `minor` in
    /// `0..=9`, the range NVRTC's two-or-three-digit `compute_XY` names can spell).
    pub fn new(major: u32, minor: u32) -> Result<Self, BackendError> {
        if !(1..=99).contains(&major) || minor > 9 {
            return Err(BackendError::InvalidCapability(
                "compute capability outside the compute_XY range NVRTC names",
            ));
        }
        Ok(Self { major, minor })
    }

    /// Parses NVRTC's numeric form: the last digit is the minor version, the rest the major
    /// (`86` is 8.6, `121` is 12.1).
    pub fn parse(text: &str) -> Result<Self, BackendError> {
        let text = text.trim();
        if !(2..=3).contains(&text.len()) || !text.bytes().all(|b| b.is_ascii_digit()) {
            return Err(BackendError::InvalidCapability(
                "compute architecture must be two or three digits, like 86 or 121",
            ));
        }
        let number: u32 = text
            .parse()
            .map_err(|_| BackendError::InvalidCapability("compute architecture is not a number"))?;
        Self::from_number(number)
    }

    /// Parses either NVRTC's bare numeric form (`"90"`, `"121"`) or canonical target form
    /// (`"compute_90"`, `"compute_121"`).
    pub fn parse_target(text: &str) -> Result<Self, BackendError> {
        let trimmed = text.trim();
        let digits = trimmed.strip_prefix("compute_").unwrap_or(trimmed);
        Self::parse(digits)
    }

    fn from_number(number: u32) -> Result<Self, BackendError> {
        Self::new(number / 10, number % 10)
    }

    /// `major * 10 + minor`, the form NVRTC lists supported architectures in.
    pub const fn number(self) -> u32 {
        self.major * 10 + self.minor
    }
}

impl fmt::Display for ComputeArch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "compute_{}{}", self.major, self.minor)
    }
}

/// How one kernel unit is compiled.
///
/// [`NvrtcOptions::engine`] is what the backend loads its modules with: no fast math, and NVRTC's
/// default floating-point contraction (`--fmad=true`), the settings `fwe verify-cuda` checks the
/// kernels against `fwe-core` under. [`NvrtcOptions::with_fast_math`] adds `--use_fast_math`
/// (flush-to-zero, approximate division, square root and transcendentals); the engine never uses
/// it, and it exists so `fwe verify-nvrtc` can prove every unit also compiles the way llama.cpp
/// builds its CUDA kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvrtcOptions {
    arch: ComputeArch,
    fast_math: bool,
}

impl NvrtcOptions {
    /// The engine's compile settings for `arch`.
    pub const fn engine(arch: ComputeArch) -> Self {
        Self {
            arch,
            fast_math: false,
        }
    }

    /// The same settings plus `--use_fast_math`.
    pub const fn with_fast_math(self) -> Self {
        Self {
            fast_math: true,
            ..self
        }
    }

    /// Requested architecture (before clamping).
    pub const fn arch(&self) -> ComputeArch {
        self.arch
    }

    /// Whether `--use_fast_math` is passed.
    pub const fn fast_math(&self) -> bool {
        self.fast_math
    }
}

/// Default guaranteed static per-block shared memory floor across CUDA `sm_80+` targets (48 KiB).
pub const DEFAULT_CUDA_SHARED_BYTES: usize = 48 * 1024;
/// Hardware warp lane width on all supported CUDA devices.
pub const CUDA_WARP_LANES: u32 = 32;

/// Concrete CUDA [`DeviceTarget`] descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaTarget {
    arch: ComputeArch,
    id: String,
    lane_width: u32,
    shared_bytes: usize,
    unified_memory: bool,
}

impl CudaTarget {
    /// Constructs a validated CUDA target descriptor from device attributes.
    pub fn new(
        arch: ComputeArch,
        lane_width: u32,
        shared_bytes: usize,
        unified_memory: bool,
    ) -> Result<Self, BackendError> {
        if lane_width == 0 {
            return Err(BackendError::InvalidCapability(
                "CUDA target lane_width must be > 0",
            ));
        }
        if shared_bytes == 0 {
            return Err(BackendError::InvalidCapability(
                "CUDA target shared_bytes must be > 0",
            ));
        }
        Ok(Self {
            arch,
            id: arch.to_string(),
            lane_width,
            shared_bytes,
            unified_memory,
        })
    }

    /// Constructs the baseline discrete CUDA target profile for `arch`.
    #[must_use]
    pub fn from_arch(arch: ComputeArch) -> Self {
        Self {
            arch,
            id: arch.to_string(),
            lane_width: CUDA_WARP_LANES,
            shared_bytes: DEFAULT_CUDA_SHARED_BYTES,
            unified_memory: false,
        }
    }

    #[must_use]
    pub const fn arch(&self) -> ComputeArch {
        self.arch
    }
}

impl DeviceTarget for CudaTarget {
    fn id(&self) -> &str {
        &self.id
    }

    fn lane_width(&self) -> u32 {
        self.lane_width
    }

    fn shared_bytes(&self) -> usize {
        self.shared_bytes
    }

    fn unified_memory(&self) -> bool {
        self.unified_memory
    }
}

/// Warp-striped GEMV K-column kernels for every quantized weight format.
pub(crate) const GEMV_UNIT: KernelUnit =
    KernelUnit::new("qwen35_gemv.cu", include_str!("../kernels/qwen35_gemv.cu"));

/// Attention, KV-cache and GDN state kernels.
pub(crate) const STATE_UNIT: KernelUnit = KernelUnit::new(
    "qwen35_state.cu",
    include_str!("../kernels/qwen35_state.cu"),
);

/// Micro-bench kernels for the QSA decode attention step (`fwe bench-qsa`).
pub(crate) const QSA_BENCH_UNIT: KernelUnit =
    KernelUnit::new("qsa_bench.cu", include_str!("../kernels/qsa_bench.cu"));

/// Every kernel unit the backend can load at runtime.
pub const KERNEL_UNITS: [KernelUnit; 3] = [GEMV_UNIT, STATE_UNIT, QSA_BENCH_UNIT];

/// Every `extern "C" __global__` entry point exported across [`KERNEL_UNITS`].
pub const CUDA_ENTRY_POINTS: [&CStr; 24] = [
    c"fwe_gemv_f32_k_col",
    c"fwe_gemv_q8_0_k_col",
    c"fwe_gemv_iq4_nl_k_col",
    c"fwe_gemv_iq4_xs_k_col",
    c"fwe_gemv_q2_k_k_col",
    c"fwe_gemv_q4_k_k_col",
    c"fwe_gemv_q5_k_k_col",
    c"fwe_gemv_q6_k_k_col",
    c"fwe_gemv_iq3_xxs_k_col",
    c"fwe_gemv_iq3_s_k_col",
    c"fwe_swiglu_mul_in_place",
    c"fwe_sigmoid_scale_cols_in_place",
    c"fwe_hc_extract_and_scale_silu",
    c"fwe_hc_gates_mean_and_alpha",
    c"fwe_kv_append_f32",
    c"fwe_kv_append_f16",
    c"fwe_kv_append_q8_0",
    c"fwe_qsa_score",
    c"fwe_qsa_prep",
    c"fwe_qsa_recur",
    c"fwe_qsa_indexer_score",
    c"fwe_gdn_conv1d_silu",
    c"fwe_gdn_recurrent_step",
    c"fwe_qsa_reference_decode_q8_0",
];

/// Shipped CUDA [`KernelBundle`] covering GEMV, KV/GDN state, and QSA verification kernels.
#[derive(Debug, Clone, Copy, Default)]
pub struct CudaKernelBundle;

impl KernelBundle for CudaKernelBundle {
    fn units(&self) -> &[KernelUnit] {
        &KERNEL_UNITS
    }

    fn entry_points(&self) -> &[&'static CStr] {
        &CUDA_ENTRY_POINTS
    }

    fn prelude(&self, _target: &dyn DeviceTarget) -> &str {
        ""
    }
}

/// NVRTC runtime [`DeviceCodeCompiler`] front-end requiring only `libnvrtc` (no live GPU).
#[derive(Debug, Clone, Copy, Default)]
pub struct NvrtcCompiler;

impl DeviceCodeCompiler for NvrtcCompiler {
    fn targets(&self) -> Result<Vec<String>, BackendError> {
        Ok(supported_archs()?
            .into_iter()
            .map(|arch| arch.to_string())
            .collect())
    }

    fn compile(
        &self,
        unit: &KernelUnit,
        target: &str,
        opts: &CompileOptions,
    ) -> Result<CompiledModule, BackendError> {
        let arch = ComputeArch::parse_target(target)?;
        let nvrtc_opts = if opts.fast_math() {
            NvrtcOptions::engine(arch).with_fast_math()
        } else {
            NvrtcOptions::engine(arch)
        };
        let ptx = compile_source_to_ptx(unit.name(), unit.source(), opts.prelude(), &nvrtc_opts)?;
        CompiledModule::new(unit.name(), ptx.arch().to_string(), ptx.into_bytes())
    }
}

/// PTX text from one successful compile, NUL-terminated for `cuModuleLoadData`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledPtx {
    arch: ComputeArch,
    ptx: Vec<u8>,
}

impl CompiledPtx {
    /// Architecture the PTX was generated for (the requested one, or the clamp below it).
    pub const fn arch(&self) -> ComputeArch {
        self.arch
    }

    /// PTX bytes including the trailing NUL.
    pub fn as_bytes(&self) -> &[u8] {
        &self.ptx
    }

    /// Consumes `self` and returns the NUL-terminated PTX byte buffer.
    pub fn into_bytes(self) -> Vec<u8> {
        self.ptx
    }
}

/// Picks the newest architecture in `supported` that is not above `requested`.
///
/// Every entry of `supported` that does not name a valid architecture is ignored; an empty or
/// all-invalid list reports `oldest_supported: None`.
pub fn clamp_arch(requested: ComputeArch, supported: &[u32]) -> Result<ComputeArch, BackendError> {
    let valid = || {
        supported
            .iter()
            .filter_map(|&n| ComputeArch::from_number(n).ok())
    };
    valid()
        .filter(|arch| *arch <= requested)
        .max()
        .ok_or_else(|| BackendError::UnsupportedComputeArch {
            requested: requested.number(),
            oldest_supported: valid().min().map(ComputeArch::number),
        })
}

/// Version of the loaded `libnvrtc` as `(major, minor)`.
pub fn nvrtc_version() -> Result<(u32, u32), BackendError> {
    imp::nvrtc_version()
}

/// Architectures the loaded `libnvrtc` can target, ascending.
pub fn supported_archs() -> Result<Vec<ComputeArch>, BackendError> {
    imp::supported_archs()
}

/// Compiles `unit` to PTX with the loaded `libnvrtc`. Needs no GPU.
///
/// The requested architecture is clamped with [`clamp_arch`] against what NVRTC supports. A
/// rejected source returns [`BackendError::DeviceCodeCompile`] carrying NVRTC's full program log.
pub fn compile_to_ptx(
    unit: &KernelUnit,
    options: &NvrtcOptions,
) -> Result<CompiledPtx, BackendError> {
    let target = CudaTarget::from_arch(options.arch());
    let prelude = CudaKernelBundle.prelude(&target);
    compile_source_to_ptx(unit.name(), unit.source(), prelude, options)
}

fn compile_source_to_ptx(
    unit_name: &str,
    unit_source: &str,
    prelude: &str,
    options: &NvrtcOptions,
) -> Result<CompiledPtx, BackendError> {
    if prelude.is_empty() {
        imp::compile_to_ptx(unit_name, unit_source, options)
    } else {
        let mut combined = String::with_capacity(prelude.len() + 1 + unit_source.len());
        combined.push_str(prelude);
        if !prelude.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str(unit_source);
        imp::compile_to_ptx(unit_name, &combined, options)
    }
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
mod imp {
    use core::ffi::{CStr, c_char, c_int};
    use std::ffi::CString;

    use fwe_core::backend::BackendError;

    use super::{CompiledPtx, ComputeArch, NvrtcOptions, clamp_arch};
    use crate::sys::{NVRTC_SUCCESS, NvrtcApi, NvrtcProgram, NvrtcResult};

    pub(super) fn nvrtc_version() -> Result<(u32, u32), BackendError> {
        let nvrtc = NvrtcApi::load()?;
        let (mut major, mut minor): (c_int, c_int) = (0, 0);
        // SAFETY: both out pointers are valid for writes.
        if unsafe { (nvrtc.version)(&mut major, &mut minor) } != NVRTC_SUCCESS {
            return Err(BackendError::HardwareUnavailable("nvrtcVersion failed"));
        }
        let major = u32::try_from(major)
            .map_err(|_| BackendError::HardwareUnavailable("nvrtcVersion returned a negative"))?;
        let minor = u32::try_from(minor)
            .map_err(|_| BackendError::HardwareUnavailable("nvrtcVersion returned a negative"))?;
        Ok((major, minor))
    }

    pub(super) fn supported_archs() -> Result<Vec<ComputeArch>, BackendError> {
        let nvrtc = NvrtcApi::load()?;
        let mut numbers = supported_numbers(&nvrtc)?
            .into_iter()
            .filter_map(|n| ComputeArch::from_number(n).ok())
            .collect::<Vec<_>>();
        numbers.sort_unstable();
        Ok(numbers)
    }

    fn supported_numbers(nvrtc: &NvrtcApi) -> Result<Vec<u32>, BackendError> {
        let mut count: c_int = 0;
        // SAFETY: valid out pointer.
        if unsafe { (nvrtc.get_num_supported_archs)(&mut count) } != NVRTC_SUCCESS {
            return Err(BackendError::HardwareUnavailable(
                "nvrtcGetNumSupportedArchs failed",
            ));
        }
        let count = usize::try_from(count).map_err(|_| {
            BackendError::HardwareUnavailable("nvrtcGetNumSupportedArchs returned a negative")
        })?;
        let mut raw: Vec<c_int> = vec![0; count];
        if count > 0 {
            // SAFETY: `raw` holds exactly the `count` ints NVRTC reported it will write.
            if unsafe { (nvrtc.get_supported_archs)(raw.as_mut_ptr()) } != NVRTC_SUCCESS {
                return Err(BackendError::HardwareUnavailable(
                    "nvrtcGetSupportedArchs failed",
                ));
            }
        }
        Ok(raw
            .into_iter()
            .filter_map(|n| u32::try_from(n).ok())
            .collect())
    }

    fn status_text(nvrtc: &NvrtcApi, rc: NvrtcResult) -> String {
        // SAFETY: `nvrtcGetErrorString` returns a static NUL-terminated string (or NULL).
        let ptr = unsafe { (nvrtc.get_error_string)(rc) };
        if ptr.is_null() {
            return format!("NVRTC status {rc}");
        }
        // SAFETY: non-null pointer to a static NUL-terminated string owned by libnvrtc.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    fn program_log(nvrtc: &NvrtcApi, prog: NvrtcProgram) -> String {
        let mut size: usize = 0;
        // SAFETY: valid out pointer on a live program.
        if unsafe { (nvrtc.get_program_log_size)(prog, &mut size) } != NVRTC_SUCCESS || size == 0 {
            return String::new();
        }
        let mut log = vec![0u8; size];
        // SAFETY: `log` has the `size` writable bytes NVRTC reported, including the NUL.
        if unsafe { (nvrtc.get_program_log)(prog, log.as_mut_ptr().cast::<c_char>()) }
            != NVRTC_SUCCESS
        {
            return String::new();
        }
        let end = log.iter().position(|&b| b == 0).unwrap_or(log.len());
        String::from_utf8_lossy(&log[..end]).into_owned()
    }

    struct ProgGuard<'a> {
        nvrtc: &'a NvrtcApi,
        prog: NvrtcProgram,
    }

    impl Drop for ProgGuard<'_> {
        fn drop(&mut self) {
            if !self.prog.is_null() {
                // SAFETY: destroys the live `nvrtcProgram` once on scope exit.
                unsafe {
                    let _ = (self.nvrtc.destroy_program)(&mut self.prog);
                }
            }
        }
    }

    pub(super) fn compile_to_ptx(
        unit_name: &str,
        unit_source: &str,
        options: &NvrtcOptions,
    ) -> Result<CompiledPtx, BackendError> {
        let nvrtc = NvrtcApi::load()?;
        let arch = clamp_arch(options.arch(), &supported_numbers(&nvrtc)?)?;
        let src_c = CString::new(unit_source)
            .map_err(|_| BackendError::InvalidCapability("CUDA kernel source contains NUL byte"))?;
        let name_c = CString::new(unit_name)
            .map_err(|_| BackendError::InvalidCapability("CUDA unit name contains NUL byte"))?;
        let arch_opt = CString::new(format!("--gpu-architecture={arch}"))
            .map_err(|_| BackendError::InvalidCapability("invalid compute arch string"))?;

        let mut prog: NvrtcProgram = core::ptr::null_mut();
        // SAFETY: valid CStrings and out pointer; zero headers.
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
            return Err(BackendError::DeviceCodeCompile {
                unit: unit_name.to_owned(),
                target: arch.to_string(),
                status: status_text(&nvrtc, rc),
                log: String::new(),
            });
        }
        let _guard = ProgGuard {
            nvrtc: &nvrtc,
            prog,
        };

        let mut opts = vec![arch_opt.as_ptr()];
        if options.fast_math() {
            opts.push(c"--use_fast_math".as_ptr());
        }
        let opt_count = c_int::try_from(opts.len())
            .map_err(|_| BackendError::InvalidCapability("too many NVRTC options"))?;
        // SAFETY: `opts` holds valid NUL-terminated option strings that outlive the call.
        let rc = unsafe { (nvrtc.compile_program)(prog, opt_count, opts.as_ptr()) };
        if rc != NVRTC_SUCCESS {
            return Err(BackendError::DeviceCodeCompile {
                unit: unit_name.to_owned(),
                target: arch.to_string(),
                status: status_text(&nvrtc, rc),
                log: program_log(&nvrtc, prog),
            });
        }

        let fetch_failed = |call: &str, rc: NvrtcResult| BackendError::DeviceCodeCompile {
            unit: unit_name.to_owned(),
            target: arch.to_string(),
            status: format!("{call}: {}", status_text(&nvrtc, rc)),
            log: String::new(),
        };
        let mut ptx_size: usize = 0;
        // SAFETY: valid out pointer on a compiled program.
        let rc = unsafe { (nvrtc.get_ptx_size)(prog, &mut ptx_size) };
        if rc != NVRTC_SUCCESS {
            return Err(fetch_failed("nvrtcGetPTXSize", rc));
        }
        if ptx_size == 0 {
            return Err(BackendError::HardwareUnavailable(
                "NVRTC produced empty PTX",
            ));
        }
        let mut ptx = vec![0u8; ptx_size];
        // SAFETY: `ptx` has `ptx_size` writable bytes.
        let rc = unsafe { (nvrtc.get_ptx)(prog, ptx.as_mut_ptr().cast::<c_char>()) };
        if rc != NVRTC_SUCCESS {
            return Err(fetch_failed("nvrtcGetPTX", rc));
        }
        if ptx.last().copied() != Some(0) {
            ptx.push(0);
        }
        Ok(CompiledPtx { arch, ptx })
    }
}

#[cfg(not(all(feature = "cuda", target_os = "linux")))]
mod imp {
    use fwe_core::backend::BackendError;

    use super::{CompiledPtx, ComputeArch, NvrtcOptions};

    const NOT_BUILT: BackendError =
        BackendError::HardwareUnavailable("fwe-backend-cuda built without the `cuda` feature");

    pub(super) fn nvrtc_version() -> Result<(u32, u32), BackendError> {
        Err(NOT_BUILT)
    }

    pub(super) fn supported_archs() -> Result<Vec<ComputeArch>, BackendError> {
        Err(NOT_BUILT)
    }

    pub(super) fn compile_to_ptx(
        _unit_name: &str,
        _unit_source: &str,
        _options: &NvrtcOptions,
    ) -> Result<CompiledPtx, BackendError> {
        Err(NOT_BUILT)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), BackendError>;

    #[test]
    fn parse_splits_last_digit_as_minor() -> TestResult {
        assert_eq!(ComputeArch::parse("86")?, ComputeArch::new(8, 6)?);
        assert_eq!(ComputeArch::parse("121")?, ComputeArch::new(12, 1)?);
        assert_eq!(ComputeArch::parse("121")?.to_string(), "compute_121");
        assert_eq!(ComputeArch::parse("90")?.number(), 90);
        Ok(())
    }

    #[test]
    fn parse_rejects_malformed_text() {
        for bad in ["", "8", "1210", "8x", "-86", "0", "05"] {
            assert!(ComputeArch::parse(bad).is_err(), "{bad:?} must not parse");
        }
    }

    #[test]
    fn ordering_follows_major_then_minor() -> TestResult {
        let p = ComputeArch::parse;
        assert!(p("89")? < p("90")?);
        assert!(p("90")? < p("100")?);
        assert!(p("120")? < p("121")?);
        Ok(())
    }

    #[test]
    fn clamp_keeps_a_supported_arch() -> TestResult {
        let arch = ComputeArch::parse("90")?;
        assert_eq!(clamp_arch(arch, &[75, 80, 86, 90, 100])?, arch);
        Ok(())
    }

    #[test]
    fn clamp_steps_down_to_newest_supported_below() -> TestResult {
        let p = ComputeArch::parse;
        assert_eq!(clamp_arch(p("121")?, &[75, 90, 100, 120])?, p("120")?);
        assert_eq!(clamp_arch(p("87")?, &[86, 75, 90])?, p("86")?);
        assert_eq!(clamp_arch(p("90")?, &[5, 1000, 90])?, p("90")?);
        Ok(())
    }

    #[test]
    fn clamp_rejects_arch_below_every_supported_one() -> TestResult {
        assert_eq!(
            clamp_arch(ComputeArch::parse("70")?, &[75, 80]),
            Err(BackendError::UnsupportedComputeArch {
                requested: 70,
                oldest_supported: Some(75),
            })
        );
        assert_eq!(
            clamp_arch(ComputeArch::parse("90")?, &[]),
            Err(BackendError::UnsupportedComputeArch {
                requested: 90,
                oldest_supported: None,
            })
        );
        Ok(())
    }

    #[test]
    fn engine_options_never_use_fast_math() -> TestResult {
        let arch = ComputeArch::parse("90")?;
        let engine = NvrtcOptions::engine(arch);
        assert!(!engine.fast_math());
        assert!(engine.with_fast_math().fast_math());
        assert_eq!(engine.with_fast_math().arch(), arch);
        Ok(())
    }

    #[test]
    fn cuda_target_and_kernel_bundle_implement_core_contracts() -> TestResult {
        assert_eq!(
            ComputeArch::parse_target("compute_90")?,
            ComputeArch::new(9, 0)?
        );
        assert_eq!(ComputeArch::parse_target("121")?, ComputeArch::new(12, 1)?);
        assert!(ComputeArch::parse_target("compute_").is_err());

        let target = CudaTarget::from_arch(ComputeArch::new(8, 6)?);
        assert_eq!(target.id(), "compute_86");
        assert_eq!(target.lane_width(), 32);
        assert_eq!(target.shared_bytes(), DEFAULT_CUDA_SHARED_BYTES);
        assert!(!target.unified_memory());
        assert!(CudaTarget::new(ComputeArch::new(8, 6)?, 0, 4096, false).is_err());
        assert!(CudaTarget::new(ComputeArch::new(8, 6)?, 32, 0, false).is_err());

        let bundle = CudaKernelBundle;
        assert_eq!(bundle.units().len(), 3);
        let entries = bundle.entry_points();
        assert_eq!(entries.len(), 24);
        for (i, &sym) in entries.iter().enumerate() {
            assert!(!sym.to_bytes().is_empty());
            assert!(
                !entries[..i].contains(&sym),
                "duplicate entry point {sym:?}"
            );
        }
        assert!(bundle.prelude(&target).is_empty());
        Ok(())
    }
}
