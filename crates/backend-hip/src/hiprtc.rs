//! Runtime device-code compilation for AMD RDNA wave32 targets via `libhiprtc.so`.
//!
//! Fixes the exact floating-point and wavefront compile profile required by `IeeeLane32`:
//! `--gpu-architecture=<gfx>`, `-DHIP_ENABLE_WARP_SYNC_BUILTINS=1`, `-ffp-contract=off`,
//! `-fno-gpu-flush-denormals-to-zero`, `-mno-daz-ftz`, and explicit WGP/CU scheduling mode
//! (`-mno-cumode` by default). Needs only `libhiprtc.so.7` and zero live GPU, which `fwe
//! verify-hip-rtc` runs in CI.

use core::ffi::CStr;
use core::fmt;

use fwe_backend_gpu_kernels::{REQUIRED_WARP_LANES as HIP_WAVE32_LANES, SharedGpuKernelBundle};
pub use fwe_core::backend::KernelUnit;
use fwe_core::backend::{
    BackendError, CompileOptions, CompiledModule, DeviceCodeCompiler, DeviceTarget, KernelBundle,
};

/// Default addressable LDS shared memory per workgroup on RDNA 3 / 3.5 targets (64 KiB).
pub const DEFAULT_HIP_SHARED_BYTES: usize = 64 * 1024;

/// Verified wave32 RDNA AMDGPU target ISAs supported by `fwe-backend-hip`.
pub const SUPPORTED_WAVE32_ARCHS: [&str; 10] = [
    "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153",
    "gfx1200", "gfx1201",
];

/// Validated wave32 AMDGPU ISA identifier (for example `"gfx1151"`).
///
/// Strips any trailing `:xnack*` / `:sramecc*` target feature suffixes reported by
/// `hipDeviceProp_t::gcnArchName` and refuses wave64 GCN/CDNA (`gfx8*`, `gfx9*`) targets.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GfxArch(String);

impl GfxArch {
    /// Parses and validates an AMDGPU wave32 ISA identifier.
    pub fn parse(text: &str) -> Result<Self, BackendError> {
        let base = text
            .trim()
            .split(':')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let Some(digits) = base.strip_prefix("gfx") else {
            return Err(BackendError::InvalidCapability(
                "HIP target architecture must start with `gfx` (for example `gfx1151`)",
            ));
        };
        if !(3..=4).contains(&digits.len()) || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(BackendError::InvalidCapability(
                "HIP target architecture must be `gfx` followed by 3 or 4 hex digits",
            ));
        }
        if digits.len() == 3 || digits.starts_with('0') {
            return Err(BackendError::InvalidCapability(
                "pre-RDNA wave64 GCN/CDNA targets (`gfx6*`..`gfx9*`) are unsupported; fwe requires 32-lane wave32 RDNA (`gfx10*`+)",
            ));
        }
        Ok(Self(base))
    }

    /// Canonical target string (for example `"gfx1151"`).
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for GfxArch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Explicit RDNA wavefront scheduling mode passed to `hipRTC` (`-mno-cumode` vs `-mcumode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CuSchedulingMode {
    /// Native RDNA 2-CU Workgroup Processor scheduling (`-mno-cumode`).
    Wgp,
    /// Single-CU compatibility scheduling (`-mcumode`).
    Cu,
}

impl CuSchedulingMode {
    /// Compiler flag passed to `hiprtcCompileProgram`.
    #[must_use]
    pub const fn compiler_flag(self) -> &'static str {
        match self {
            Self::Wgp => "-mno-cumode",
            Self::Cu => "-mcumode",
        }
    }
}

/// Recorded `hipRTC` compile profile enforcing `IeeeLane32` arithmetic rules.
///
/// Fixes `--gpu-architecture=<gfx>`, `-DHIP_ENABLE_WARP_SYNC_BUILTINS=1`, `-ffp-contract=off`
/// (preventing clang's default `fast` contraction), explicit IEEE denormal preservation
/// (`-fno-gpu-flush-denormals-to-zero`, `-mno-daz-ftz`), and explicit [`CuSchedulingMode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HipOptions {
    arch: GfxArch,
    fp_contract_off: bool,
    flush_denormals_to_zero: bool,
    scheduling_mode: CuSchedulingMode,
}

impl HipOptions {
    /// Authoritative `IeeeLane32` compile profile for `arch` (`-ffp-contract=off`, IEEE denormals
    /// preserved, native RDNA WGP scheduling `-mno-cumode`).
    #[must_use]
    pub const fn engine(arch: GfxArch) -> Self {
        Self {
            arch,
            fp_contract_off: true,
            flush_denormals_to_zero: false,
            scheduling_mode: CuSchedulingMode::Wgp,
        }
    }

    /// Selects explicit [`CuSchedulingMode`] (`Wgp` -> `-mno-cumode`, `Cu` -> `-mcumode`).
    #[must_use]
    pub const fn with_scheduling_mode(mut self, mode: CuSchedulingMode) -> Self {
        self.scheduling_mode = mode;
        self
    }

    #[must_use]
    pub const fn arch(&self) -> &GfxArch {
        &self.arch
    }

    #[must_use]
    pub const fn fp_contract_off(&self) -> bool {
        self.fp_contract_off
    }

    #[must_use]
    pub const fn flush_denormals_to_zero(&self) -> bool {
        self.flush_denormals_to_zero
    }

    #[must_use]
    pub const fn scheduling_mode(&self) -> CuSchedulingMode {
        self.scheduling_mode
    }

    /// Exact ordered flag vector passed to `hiprtcCompileProgram`.
    #[must_use]
    pub fn compiler_flags(&self) -> Vec<String> {
        let contract = if self.fp_contract_off {
            "-ffp-contract=off"
        } else {
            "-ffp-contract=on"
        };
        let (gpu_ftz, daz_ftz) = if self.flush_denormals_to_zero {
            ("-fgpu-flush-denormals-to-zero", "-mdaz-ftz")
        } else {
            ("-fno-gpu-flush-denormals-to-zero", "-mno-daz-ftz")
        };
        vec![
            format!("--gpu-architecture={}", self.arch),
            "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1".to_owned(),
            contract.to_owned(),
            gpu_ftz.to_owned(),
            daz_ftz.to_owned(),
            self.scheduling_mode.compiler_flag().to_owned(),
        ]
    }

    /// Verifies that `self` matches the `IeeeLane32` exactness build profile, refusing contraction
    /// or denormal flushing.
    pub fn validate_ieee_lane32_profile(&self) -> Result<(), BackendError> {
        if !self.fp_contract_off {
            return Err(BackendError::InvalidCapability(
                "HIP build profile mismatch: -ffp-contract=off is mandatory",
            ));
        }
        if self.flush_denormals_to_zero {
            return Err(BackendError::InvalidCapability(
                "HIP build profile mismatch: denormal flushing must be disabled",
            ));
        }
        Ok(())
    }
}

impl fmt::Display for HipOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.compiler_flags().join(" "))
    }
}

/// Concrete AMD HIP [`DeviceTarget`] descriptor (32-lane wave32 only).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HipTarget {
    arch: GfxArch,
    lane_width: u32,
    shared_bytes: usize,
    unified_memory: bool,
}

impl HipTarget {
    /// Constructs a validated wave32 HIP target descriptor, refusing wave64 or 16-lane devices.
    pub fn new(
        arch: GfxArch,
        lane_width: u32,
        shared_bytes: usize,
        unified_memory: bool,
    ) -> Result<Self, BackendError> {
        if lane_width != HIP_WAVE32_LANES {
            return Err(BackendError::InvalidCapability(
                "HIP target lane_width must be 32 (wave64 and 16-lane devices are refused)",
            ));
        }
        if shared_bytes == 0 {
            return Err(BackendError::InvalidCapability(
                "HIP target shared_bytes must be > 0",
            ));
        }
        Ok(Self {
            arch,
            lane_width,
            shared_bytes,
            unified_memory,
        })
    }

    /// Baseline wave32 target profile for `arch` (64 KiB LDS, unified APU memory).
    #[must_use]
    pub fn from_arch(arch: GfxArch) -> Self {
        Self {
            arch,
            lane_width: HIP_WAVE32_LANES,
            shared_bytes: DEFAULT_HIP_SHARED_BYTES,
            unified_memory: true,
        }
    }

    #[must_use]
    pub const fn arch(&self) -> &GfxArch {
        &self.arch
    }
}

impl DeviceTarget for HipTarget {
    fn id(&self) -> &str {
        self.arch.as_str()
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

/// Shipped HIP [`KernelBundle`] delegating to [`SharedGpuKernelBundle::hip`].
#[derive(Debug, Clone, Copy, Default)]
pub struct HipKernelBundle;

impl KernelBundle for HipKernelBundle {
    fn units(&self) -> &[KernelUnit] {
        const BUNDLE: SharedGpuKernelBundle = SharedGpuKernelBundle::hip();
        BUNDLE.units()
    }

    fn entry_points(&self) -> &[&'static CStr] {
        const BUNDLE: SharedGpuKernelBundle = SharedGpuKernelBundle::hip();
        BUNDLE.entry_points()
    }

    fn prelude(&self, target: &dyn DeviceTarget) -> &str {
        const BUNDLE: SharedGpuKernelBundle = SharedGpuKernelBundle::hip();
        BUNDLE.prelude(target)
    }
}

/// `hipRTC` runtime [`DeviceCodeCompiler`] front-end requiring only `libhiprtc.so.7` (no GPU).
#[derive(Debug, Clone, Copy, Default)]
pub struct HiprtcCompiler {
    scheduling_mode: Option<CuSchedulingMode>,
}

impl HiprtcCompiler {
    /// Compiler configured with the engine's default `Wgp` (`-mno-cumode`) scheduling mode.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            scheduling_mode: None,
        }
    }

    /// Compiler configured with an explicit [`CuSchedulingMode`].
    #[must_use]
    pub const fn with_scheduling_mode(mode: CuSchedulingMode) -> Self {
        Self {
            scheduling_mode: Some(mode),
        }
    }

    /// Returns the resolved [`HipOptions`] profile for `arch`.
    #[must_use]
    pub fn options_for(&self, arch: GfxArch) -> HipOptions {
        let opts = HipOptions::engine(arch);
        match self.scheduling_mode {
            Some(mode) => opts.with_scheduling_mode(mode),
            None => opts,
        }
    }
}

impl DeviceCodeCompiler for HiprtcCompiler {
    fn targets(&self) -> Result<Vec<String>, BackendError> {
        let _ = hiprtc_version()?;
        Ok(SUPPORTED_WAVE32_ARCHS
            .iter()
            .map(|&s| s.to_owned())
            .collect())
    }

    fn compile(
        &self,
        unit: &KernelUnit,
        target: &str,
        opts: &CompileOptions,
    ) -> Result<CompiledModule, BackendError> {
        if opts.fast_math() {
            return Err(BackendError::InvalidCapability(
                "HIP runtime compilation forbids fast_math; IeeeLane32 requires -ffp-contract=off and IEEE denormals",
            ));
        }
        let arch = GfxArch::parse(target)?;
        let hip_opts = self.options_for(arch);
        hip_opts.validate_ieee_lane32_profile()?;
        let code =
            compile_source_to_code_object(unit.name(), unit.source(), opts.prelude(), &hip_opts)?;
        CompiledModule::new(unit.name(), hip_opts.arch().to_string(), code)
    }
}

/// Version of the loaded `libhiprtc.so.7` reported by `hiprtcVersion`.
pub fn hiprtc_version() -> Result<(u32, u32), BackendError> {
    imp::hiprtc_version()
}

fn compile_source_to_code_object(
    unit_name: &str,
    unit_source: &str,
    prelude: &str,
    options: &HipOptions,
) -> Result<Vec<u8>, BackendError> {
    options.validate_ieee_lane32_profile()?;
    if prelude.is_empty() {
        imp::compile_to_code(unit_name, unit_source, options)
    } else {
        let mut combined = String::with_capacity(prelude.len() + 1 + unit_source.len());
        combined.push_str(prelude);
        if !prelude.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str(unit_source);
        imp::compile_to_code(unit_name, &combined, options)
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
mod imp {
    use core::ffi::{CStr, c_char, c_int};
    use std::ffi::CString;

    use fwe_core::backend::BackendError;

    use super::HipOptions;
    use crate::sys::{HIPRTC_SUCCESS, HiprtcApi, HiprtcProgram, HiprtcResult};

    pub(super) fn hiprtc_version() -> Result<(u32, u32), BackendError> {
        let hiprtc = HiprtcApi::load()?;
        let (mut major, mut minor): (c_int, c_int) = (0, 0);
        // SAFETY: both out pointers are valid for writes.
        if unsafe { (hiprtc.version)(&mut major, &mut minor) } != HIPRTC_SUCCESS {
            return Err(BackendError::HardwareUnavailable("hiprtcVersion failed"));
        }
        let major = u32::try_from(major)
            .map_err(|_| BackendError::HardwareUnavailable("hiprtcVersion returned a negative"))?;
        let minor = u32::try_from(minor)
            .map_err(|_| BackendError::HardwareUnavailable("hiprtcVersion returned a negative"))?;
        Ok((major, minor))
    }

    fn status_text(hiprtc: &HiprtcApi, status: HiprtcResult) -> String {
        // SAFETY: `hiprtcGetErrorString` returns a static NUL-terminated string for any code.
        let ptr = unsafe { (hiprtc.get_error_string)(status) };
        if ptr.is_null() {
            return format!("hiprtcResult({status})");
        }
        // SAFETY: non-null static string from libhiprtc.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    fn program_log(hiprtc: &HiprtcApi, prog: HiprtcProgram) -> String {
        let mut size: usize = 0;
        // SAFETY: valid out pointer on a live `hiprtcProgram`.
        if unsafe { (hiprtc.get_program_log_size)(prog, &mut size) } != HIPRTC_SUCCESS || size <= 1
        {
            return String::new();
        }
        let mut log = vec![0u8; size];
        // SAFETY: `log` has `size` writable bytes reported by `hiprtcGetProgramLogSize`.
        if unsafe { (hiprtc.get_program_log)(prog, log.as_mut_ptr().cast::<c_char>()) }
            != HIPRTC_SUCCESS
        {
            return String::new();
        }
        let end = log.iter().position(|&b| b == 0).unwrap_or(log.len());
        String::from_utf8_lossy(&log[..end]).into_owned()
    }

    struct ProgGuard<'a> {
        hiprtc: &'a HiprtcApi,
        prog: HiprtcProgram,
    }

    impl Drop for ProgGuard<'_> {
        fn drop(&mut self) {
            if !self.prog.is_null() {
                // SAFETY: destroys the live `hiprtcProgram` once on scope exit.
                unsafe {
                    let _ = (self.hiprtc.destroy_program)(&mut self.prog);
                }
            }
        }
    }

    pub(super) fn compile_to_code(
        unit_name: &str,
        unit_source: &str,
        options: &HipOptions,
    ) -> Result<Vec<u8>, BackendError> {
        let hiprtc = HiprtcApi::load()?;
        let src_c = CString::new(unit_source)
            .map_err(|_| BackendError::InvalidCapability("HIP kernel source contains NUL byte"))?;
        let name_c = CString::new(unit_name)
            .map_err(|_| BackendError::InvalidCapability("HIP unit name contains NUL byte"))?;

        let flag_strings = options.compiler_flags();
        let flag_cstrings = flag_strings
            .iter()
            .map(|f| {
                CString::new(f.as_str())
                    .map_err(|_| BackendError::InvalidCapability("invalid hipRTC option string"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let opt_ptrs: Vec<*const c_char> = flag_cstrings.iter().map(|c| c.as_ptr()).collect();
        let opt_count = c_int::try_from(opt_ptrs.len())
            .map_err(|_| BackendError::InvalidCapability("too many hipRTC options"))?;

        let mut prog: HiprtcProgram = core::ptr::null_mut();
        // SAFETY: valid CStrings and out pointer; zero external headers.
        let rc = unsafe {
            (hiprtc.create_program)(
                &mut prog,
                src_c.as_ptr(),
                name_c.as_ptr(),
                0,
                core::ptr::null(),
                core::ptr::null(),
            )
        };
        if rc != HIPRTC_SUCCESS {
            return Err(BackendError::DeviceCodeCompile {
                unit: unit_name.to_owned(),
                target: options.arch().to_string(),
                status: status_text(&hiprtc, rc),
                log: String::new(),
            });
        }
        let _guard = ProgGuard {
            hiprtc: &hiprtc,
            prog,
        };

        // SAFETY: `opt_ptrs` points into `flag_cstrings`, which outlives `compile_program`.
        let rc = unsafe { (hiprtc.compile_program)(prog, opt_count, opt_ptrs.as_ptr()) };
        if rc != HIPRTC_SUCCESS {
            return Err(BackendError::DeviceCodeCompile {
                unit: unit_name.to_owned(),
                target: options.arch().to_string(),
                status: status_text(&hiprtc, rc),
                log: program_log(&hiprtc, prog),
            });
        }

        let fetch_failed = |call: &str, rc: HiprtcResult| BackendError::DeviceCodeCompile {
            unit: unit_name.to_owned(),
            target: options.arch().to_string(),
            status: format!("{call}: {}", status_text(&hiprtc, rc)),
            log: String::new(),
        };
        let mut code_size: usize = 0;
        // SAFETY: valid out pointer on a compiled program.
        let rc = unsafe { (hiprtc.get_code_size)(prog, &mut code_size) };
        if rc != HIPRTC_SUCCESS {
            return Err(fetch_failed("hiprtcGetCodeSize", rc));
        }
        if code_size == 0 {
            return Err(BackendError::HardwareUnavailable(
                "hipRTC produced empty code object",
            ));
        }
        let mut code = vec![0u8; code_size];
        // SAFETY: `code` has `code_size` writable bytes.
        let rc = unsafe { (hiprtc.get_code)(prog, code.as_mut_ptr().cast::<c_char>()) };
        if rc != HIPRTC_SUCCESS {
            return Err(fetch_failed("hiprtcGetCode", rc));
        }
        Ok(code)
    }
}

#[cfg(not(all(feature = "hip", target_os = "linux")))]
mod imp {
    use fwe_core::backend::BackendError;

    use super::HipOptions;

    const NOT_BUILT: BackendError =
        BackendError::HardwareUnavailable("fwe-backend-hip built without the `hip` feature");

    pub(super) fn hiprtc_version() -> Result<(u32, u32), BackendError> {
        Err(NOT_BUILT)
    }

    pub(super) fn compile_to_code(
        _unit_name: &str,
        _unit_source: &str,
        _options: &HipOptions,
    ) -> Result<Vec<u8>, BackendError> {
        Err(NOT_BUILT)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gfx_arch_parses_rdna_targets_strips_feature_suffixes_and_refuses_wave64()
    -> Result<(), BackendError> {
        assert_eq!(GfxArch::parse("gfx1151")?.as_str(), "gfx1151");
        assert_eq!(
            GfxArch::parse("gfx1151:sramecc-:xnack-")?.as_str(),
            "gfx1151"
        );
        assert_eq!(GfxArch::parse("GFX1201")?.as_str(), "gfx1201");

        // CDNA / GCN wave64 targets must be refused at parse time.
        for wave64 in [
            "gfx90a", "gfx942", "gfx950", "gfx900", "gfx803", "gfx701", "gfx600", "gfx0151",
        ] {
            assert!(
                GfxArch::parse(wave64).is_err(),
                "{wave64} wave64 must be refused"
            );
        }
        for bad in ["", "1151", "sm_90", "gfx12", "gfx11510", "gfx11zz"] {
            assert!(GfxArch::parse(bad).is_err(), "{bad} must be rejected");
        }
        Ok(())
    }

    #[test]
    fn hip_options_pin_contraction_denormals_and_scheduling_mode() -> Result<(), BackendError> {
        let arch = GfxArch::parse("gfx1151")?;
        let opts = HipOptions::engine(arch.clone());
        assert!(opts.fp_contract_off());
        assert!(!opts.flush_denormals_to_zero());
        assert_eq!(opts.scheduling_mode(), CuSchedulingMode::Wgp);
        opts.validate_ieee_lane32_profile()?;
        assert_eq!(
            opts.compiler_flags(),
            vec![
                "--gpu-architecture=gfx1151",
                "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1",
                "-ffp-contract=off",
                "-fno-gpu-flush-denormals-to-zero",
                "-mno-daz-ftz",
                "-mno-cumode",
            ]
        );
        let cu_opts = opts.with_scheduling_mode(CuSchedulingMode::Cu);
        assert!(cu_opts.to_string().ends_with("-mcumode"));

        let bad_contract = HipOptions {
            arch: arch.clone(),
            fp_contract_off: false,
            flush_denormals_to_zero: false,
            scheduling_mode: CuSchedulingMode::Wgp,
        };
        assert!(bad_contract.validate_ieee_lane32_profile().is_err());

        let bad_ftz = HipOptions {
            arch,
            fp_contract_off: true,
            flush_denormals_to_zero: true,
            scheduling_mode: CuSchedulingMode::Wgp,
        };
        assert!(bad_ftz.validate_ieee_lane32_profile().is_err());
        Ok(())
    }

    #[test]
    fn hip_target_and_bundle_enforce_wave32_and_refuse_fast_math() -> Result<(), BackendError> {
        use fwe_backend_gpu_kernels::HIP_PRELUDE;
        let arch = GfxArch::parse("gfx1151")?;
        let target = HipTarget::from_arch(arch.clone());
        assert_eq!(target.id(), "gfx1151");
        assert_eq!(target.lane_width(), 32);
        assert_eq!(target.shared_bytes(), DEFAULT_HIP_SHARED_BYTES);
        assert!(target.unified_memory());
        assert!(HipTarget::new(arch.clone(), 64, 65_536, false).is_err());
        assert!(HipTarget::new(arch.clone(), 16, 65_536, true).is_err());
        assert!(HipTarget::new(arch, 32, 0, true).is_err());

        let bundle = HipKernelBundle;
        assert_eq!(bundle.units().len(), 3);
        assert_eq!(bundle.entry_points().len(), 24);
        assert_eq!(bundle.prelude(&target), HIP_PRELUDE);

        let compiler = HiprtcCompiler::new();
        assert!(matches!(
            compiler.compile(
                &bundle.units()[0],
                "gfx1151",
                &CompileOptions::engine().with_fast_math(),
            ),
            Err(BackendError::InvalidCapability(_))
        ));
        Ok(())
    }
}
