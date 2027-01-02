//! Runtime device-code compilation for AMD RDNA wave32 targets via `libhiprtc.so`.
//!
//! Fixes the exact floating-point and wavefront compile profile required by `IeeeLane32`:
//! `--gpu-architecture=<gfx>`, `-DHIP_ENABLE_WARP_SYNC_BUILTINS=1`, `-ffp-contract=off`,
//! `-fno-gpu-flush-denormals-to-zero`, and explicit WGP/CU scheduling mode
//! (`-mno-cumode` by default). Needs only `libhiprtc.so.7` and zero live GPU, which `fwe
//! verify-hip-rtc` runs in CI.

use core::ffi::CStr;
use core::fmt;
use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::BTreeMap;
use std::collections::hash_map::RandomState;
use std::ffi::OsStr;
use std::fs;
use std::hash::{BuildHasher as _, Hasher as _};
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, SystemTime};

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

/// Recorded `hipRTC` compile profile enforcing `IeeeLane32` arithmetic rules by construction.
///
/// Unconditionally fixes `--gpu-architecture=<gfx>`, `-DHIP_ENABLE_WARP_SYNC_BUILTINS=1`,
/// `-ffp-contract=off` (preventing clang's default `fast` contraction),
/// `-fno-gpu-flush-denormals-to-zero` (preserving IEEE binary32 subnormals on AMDGPU without
/// emitting unused-flag warnings), and explicit [`CuSchedulingMode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HipOptions {
    arch: GfxArch,
    scheduling_mode: CuSchedulingMode,
}

impl HipOptions {
    /// Authoritative `IeeeLane32` compile profile for `arch` (`-ffp-contract=off`,
    /// `-fno-gpu-flush-denormals-to-zero`, native RDNA WGP scheduling `-mno-cumode`).
    #[must_use]
    pub const fn engine(arch: GfxArch) -> Self {
        Self {
            arch,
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
    pub const fn scheduling_mode(&self) -> CuSchedulingMode {
        self.scheduling_mode
    }

    /// Exact ordered flag vector passed to `hiprtcCompileProgram`.
    #[must_use]
    pub fn compiler_flags(&self) -> Vec<String> {
        vec![
            format!("--gpu-architecture={}", self.arch),
            "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1".to_owned(),
            "-ffp-contract=off".to_owned(),
            "-fno-gpu-flush-denormals-to-zero".to_owned(),
            self.scheduling_mode.compiler_flag().to_owned(),
        ]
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
        if shared_bytes < DEFAULT_HIP_SHARED_BYTES {
            return Err(BackendError::InvalidCapability(
                "HIP target shared_bytes is below the engine's assumed per-block LDS capacity (DEFAULT_HIP_SHARED_BYTES)",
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
#[derive(Debug, Clone, Copy)]
pub struct HiprtcCompiler {
    scheduling_mode: Option<CuSchedulingMode>,
    disk_cache: bool,
}

impl Default for HiprtcCompiler {
    fn default() -> Self {
        Self::new()
    }
}

impl HiprtcCompiler {
    /// Compiler configured with the engine's default `Wgp` (`-mno-cumode`) scheduling mode. Code
    /// objects are reused from the on-disk ELF cache (`FWE_HIPRTC_CACHE_DIR`) when it is enabled.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            scheduling_mode: None,
            disk_cache: true,
        }
    }

    /// Compiler configured with an explicit [`CuSchedulingMode`].
    #[must_use]
    pub const fn with_scheduling_mode(mode: CuSchedulingMode) -> Self {
        Self {
            scheduling_mode: Some(mode),
            disk_cache: true,
        }
    }

    /// Same compiler, but every `compile` runs hipRTC and neither reads nor writes the disk
    /// cache. Compile gates use this so a pass means the compiler really accepted the source.
    #[must_use]
    pub const fn without_disk_cache(mut self) -> Self {
        self.disk_cache = false;
        self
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
        let code = compile_source_to_code_object(
            unit.name(),
            unit.source(),
            opts.prelude(),
            &hip_opts,
            self.disk_cache,
        )?;
        CompiledModule::new(unit.name(), hip_opts.arch().to_string(), code)
    }
}

const HIPRTC_ELF_CACHE_MAGIC: &[u8] = b"fwe-hiprtc-elf-cache-v2\0";
const HIPRTC_CACHE_FILE_MAGIC: &[u8; 4] = b"FWEH";
const HIPRTC_CACHE_HEADER_BYTES: usize = 4 + 32;
const CACHE_ENTRY_PREFIX: &str = "fwe-hiprtc-v2-";
const CACHE_ENTRY_SUFFIX: &str = ".hsaco";
const CACHE_TEMP_PREFIX: &str = ".fwe-hiprtc-v2.tmp-";
const CACHE_LOCK_FILE_NAME: &str = ".fwe-hiprtc-v2.lock";
const ELF_MAGIC: &[u8; 4] = b"\x7fELF";
const MIN_ELF_BYTES: usize = 64;
/// Upper bound on one cached code object; larger cache files are treated as corrupt.
const MAX_CACHED_ELF_BYTES: u64 = 64 * 1024 * 1024;
const CACHE_SUBDIR_NAME: &str = "fwe-hiprtc";
/// hipRTC appends the value of this variable to every compile's options.
const HIPRTC_OPTIONS_APPEND_ENV: &str = "HIPRTC_COMPILE_OPTIONS_APPEND";
/// File-name prefixes of the libraries that together decide the emitted code: hipRTC itself, its
/// builtin headers, and the comgr compiler the HIP runtime loads on first compile.
const COMPILER_LIBRARY_PREFIXES: [&str; 3] =
    ["libhiprtc.so", "libhiprtc-builtins.so", "libamd_comgr.so"];

static CACHE_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Version of the loaded `libhiprtc.so.7` reported by `hiprtcVersion`.
pub fn hiprtc_version() -> Result<(u32, u32), BackendError> {
    imp::hiprtc_version()
}

fn is_valid_elf_code_object(bytes: &[u8]) -> bool {
    bytes.len() >= MIN_ELF_BYTES && bytes.starts_with(ELF_MAGIC)
}

fn is_valid_key_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn cache_entry_file_name(key_hex: &str) -> String {
    format!("{CACHE_ENTRY_PREFIX}{key_hex}{CACHE_ENTRY_SUFFIX}")
}

fn is_cache_entry_file_name(name: &str) -> bool {
    name.strip_prefix(CACHE_ENTRY_PREFIX)
        .and_then(|rest| rest.strip_suffix(CACHE_ENTRY_SUFFIX))
        .is_some_and(is_valid_key_hex)
}

fn is_cache_temp_file_name(name: &str) -> bool {
    name.starts_with(CACHE_TEMP_PREFIX) && name.ends_with(CACHE_ENTRY_SUFFIX)
}

fn parse_maps_dev(dev_field: &str) -> Option<(u32, u32)> {
    let (maj_hex, min_hex) = dev_field.split_once(':')?;
    if maj_hex.is_empty() || min_hex.is_empty() {
        return None;
    }
    let maj = u32::from_str_radix(maj_hex, 16).ok()?;
    let min = u32::from_str_radix(min_hex, 16).ok()?;
    Some((maj, min))
}

#[cfg(unix)]
fn mapped_file_matches(
    meta: &fs::Metadata,
    mapped_maj: u32,
    mapped_min: u32,
    mapped_ino: u64,
) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    if mapped_ino == 0 || meta.ino() != mapped_ino {
        return false;
    }
    let st_dev = meta.dev() as libc::dev_t;
    let (st_maj, st_min) = (libc::major(st_dev), libc::minor(st_dev));
    // Anonymous-device filesystems (major == 0, such as btrfs subvolumes) report the superblock
    // minor in `/proc/self/maps` and the subvolume minor in `stat(2)`, while sharing the
    // filesystem's inode namespace. Block-backed filesystems (major != 0) match both exactly.
    st_maj == mapped_maj && (mapped_maj == 0 || st_min == mapped_min)
}

#[cfg(not(unix))]
fn mapped_file_matches(
    _meta: &fs::Metadata,
    _mapped_maj: u32,
    _mapped_min: u32,
    mapped_ino: u64,
) -> bool {
    mapped_ino != 0
}

/// Identity of the compiler libraries mapped into this process (from `/proc/self/maps` text), or
/// `None` when hipRTC or comgr is not mapped, or a mapped library was replaced on disk (which
/// disables the disk cache).
///
/// `hiprtcVersion` reports only `major.minor`, so a patch-level ROCm upgrade would otherwise reuse
/// stale code objects. comgr is loaded by the HIP runtime through its own library search, so it
/// is identified from the copy actually mapped, wherever it came from. Every mapped hipRTC,
/// hipRTC-builtins and comgr library contributes its path, canonical path, length, device, inode
/// and modification time after verifying that the on-disk metadata still matches the mapped VMA's
/// device and inode.
fn compiler_identity_from_maps(maps: &str) -> Option<Vec<u8>> {
    let mut libs: BTreeMap<PathBuf, (u32, u32, u64)> = BTreeMap::new();
    for line in maps.lines() {
        let mut fields = line.split_ascii_whitespace();
        let (_range, _perms, _offset) = (fields.next()?, fields.next()?, fields.next()?);
        let Some(dev_field) = fields.next() else {
            continue;
        };
        let Some(ino_field) = fields.next() else {
            continue;
        };
        let Some(path_str) = fields.next() else {
            continue;
        };
        let path = Path::new(path_str);
        if !COMPILER_LIBRARY_PREFIXES
            .iter()
            .any(|prefix| path_file_name_starts_with(path, prefix))
        {
            continue;
        }
        if fields.next().is_some() {
            // `(deleted)` or unexpected suffix: the file on disk is no longer the mapped binary.
            return None;
        }
        let (mapped_maj, mapped_min) = parse_maps_dev(dev_field)?;
        let mapped_ino: u64 = ino_field.parse().ok()?;
        if mapped_ino == 0 {
            return None;
        }
        if let Some(&prev) = libs.get(path) {
            if prev != (mapped_maj, mapped_min, mapped_ino) {
                return None;
            }
        } else {
            libs.insert(path.to_path_buf(), (mapped_maj, mapped_min, mapped_ino));
        }
    }
    for required in [COMPILER_LIBRARY_PREFIXES[0], COMPILER_LIBRARY_PREFIXES[2]] {
        if !libs.keys().any(|p| path_file_name_starts_with(p, required)) {
            return None;
        }
    }

    let mut identity = Vec::new();
    for (path, &(mapped_maj, mapped_min, mapped_ino)) in &libs {
        let path_meta = fs::metadata(path).ok()?;
        if !mapped_file_matches(&path_meta, mapped_maj, mapped_min, mapped_ino) {
            return None;
        }
        let canonical = fs::canonicalize(path).ok()?;
        let meta = fs::metadata(&canonical).ok()?;
        if !mapped_file_matches(&meta, mapped_maj, mapped_min, mapped_ino) {
            return None;
        }
        let modified = meta
            .modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?;
        for field in [
            path.as_os_str().as_encoded_bytes(),
            canonical.as_os_str().as_encoded_bytes(),
        ] {
            identity.extend_from_slice(&(field.len() as u64).to_le_bytes());
            identity.extend_from_slice(field);
        }
        identity.extend_from_slice(&meta.len().to_le_bytes());
        identity.extend_from_slice(&mapped_maj.to_le_bytes());
        identity.extend_from_slice(&mapped_min.to_le_bytes());
        identity.extend_from_slice(&file_inode(&meta).to_le_bytes());
        identity.extend_from_slice(&modified.as_secs().to_le_bytes());
        identity.extend_from_slice(&modified.subsec_nanos().to_le_bytes());
    }
    Some(identity)
}

fn path_file_name_starts_with(path: &Path, prefix: &str) -> bool {
    path.file_name()
        .and_then(OsStr::to_str)
        .is_some_and(|name| name.starts_with(prefix))
}

#[cfg(unix)]
fn file_inode(meta: &fs::Metadata) -> u64 {
    std::os::unix::fs::MetadataExt::ino(meta)
}

#[cfg(not(unix))]
fn file_inode(_meta: &fs::Metadata) -> u64 {
    0
}

/// Source compiled once per process so hipRTC maps the compiler libraries it will use.
const IDENTITY_PROBE_SOURCE: &str = "extern \"C\" __global__ void fwe_hiprtc_identity_probe() {}\n";

/// Compiler identity for this process, computed once: compiles an empty probe unit (which makes
/// the HIP runtime load comgr) and then reads the mapped libraries from `/proc/self/maps`.
fn process_compiler_identity(options: &HipOptions) -> Option<Vec<u8>> {
    static IDENTITY: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    IDENTITY
        .get_or_init(|| {
            imp::compile_to_code(
                "fwe_hiprtc_identity_probe.cu",
                IDENTITY_PROBE_SOURCE,
                options,
            )
            .ok()?;
            compiler_identity_from_maps(&fs::read_to_string("/proc/self/maps").ok()?)
        })
        .clone()
}

fn compute_cache_key_hex(
    hiprtc_ver: (u32, u32),
    compiler_identity: &[u8],
    options_append: Option<&OsStr>,
    options: &HipOptions,
    unit_name: &str,
    prelude: &str,
    unit_source: &str,
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(HIPRTC_ELF_CACHE_MAGIC);
    hasher.update(&hiprtc_ver.0.to_le_bytes());
    hasher.update(&hiprtc_ver.1.to_le_bytes());
    hasher.update(&(compiler_identity.len() as u64).to_le_bytes());
    hasher.update(compiler_identity);
    match options_append {
        None => {
            hasher.update(&[0u8]);
        }
        Some(value) => {
            let value = value.as_encoded_bytes();
            hasher.update(&[1u8]);
            hasher.update(&(value.len() as u64).to_le_bytes());
            hasher.update(value);
        }
    }

    let flags = options.compiler_flags();
    hasher.update(&(flags.len() as u64).to_le_bytes());
    for flag in &flags {
        hasher.update(&(flag.len() as u64).to_le_bytes());
        hasher.update(flag.as_bytes());
    }

    for field in [unit_name, prelude, unit_source] {
        hasher.update(&(field.len() as u64).to_le_bytes());
        hasher.update(field.as_bytes());
    }

    hasher.finalize().to_hex().to_string()
}

fn resolve_cache_dir_from(
    cache_dir_env: Option<&OsStr>,
    xdg_cache_home: Option<&OsStr>,
    home: Option<&OsStr>,
) -> Option<PathBuf> {
    if let Some(val) = cache_dir_env {
        if let Some(s) = val.to_str() {
            let trimmed = s.trim_ascii();
            if trimmed.is_empty()
                || trimmed == "0"
                || trimmed.eq_ignore_ascii_case("off")
                || trimmed.eq_ignore_ascii_case("false")
            {
                return None;
            }
            return Some(PathBuf::from(trimmed));
        }
        return if val.is_empty() {
            None
        } else {
            Some(PathBuf::from(val))
        };
    }

    #[cfg(target_os = "linux")]
    {
        if let Some(xdg) = xdg_cache_home
            && !xdg.is_empty()
        {
            return Some(PathBuf::from(xdg).join(CACHE_SUBDIR_NAME));
        }
        if let Some(home_dir) = home
            && !home_dir.is_empty()
        {
            return Some(
                PathBuf::from(home_dir)
                    .join(".cache")
                    .join(CACHE_SUBDIR_NAME),
            );
        }
        None
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = (xdg_cache_home, home);
        None
    }
}

fn resolve_cache_dir() -> Option<PathBuf> {
    let cache_dir_env = std::env::var_os("FWE_HIPRTC_CACHE_DIR");
    let xdg_cache_home = std::env::var_os("XDG_CACHE_HOME");
    let home = std::env::var_os("HOME");
    resolve_cache_dir_from(
        cache_dir_env.as_deref(),
        xdg_cache_home.as_deref(),
        home.as_deref(),
    )
}

/// Temp files older than this are leftovers of a crashed writer and are removed.
const STALE_TMP_AGE: Duration = Duration::from_secs(3600);
/// Total size of cached code objects kept; the least recently used are removed beyond it.
const MAX_CACHE_DIR_BYTES: u64 = 512 * 1024 * 1024;

/// `true` when `meta` belongs to the current user and no one else can write it.
#[cfg(unix)]
fn private_to_current_user(meta: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    // SAFETY: `geteuid` has no preconditions and cannot fail.
    let euid = unsafe { libc::geteuid() };
    meta.uid() == euid && meta.mode() & 0o022 == 0
}

/// Creates the cache directory with mode `0700` when missing, then accepts it only if it is a
/// directory owned by this user and not writable by group or others. Anyone who can write the
/// cache can make this process load their GPU code, so a shared directory disables the cache.
#[cfg(unix)]
fn open_private_cache_dir(dir: &Path) -> bool {
    use std::os::unix::fs::DirBuilderExt as _;
    if fs::metadata(dir).is_err() {
        let _ = fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir);
    }
    fs::metadata(dir).is_ok_and(|meta| meta.is_dir() && private_to_current_user(&meta))
}

#[cfg(not(unix))]
fn open_private_cache_dir(_dir: &Path) -> bool {
    false
}

#[cfg(unix)]
struct CacheDirLock {
    _file: fs::File,
}

#[cfg(unix)]
impl CacheDirLock {
    fn acquire(cache_dir: &Path) -> Option<Self> {
        use std::os::fd::AsRawFd as _;
        use std::os::unix::fs::OpenOptionsExt as _;
        let lock_path = cache_dir.join(CACHE_LOCK_FILE_NAME);
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(lock_path)
            .ok()?;
        let meta = file.metadata().ok()?;
        if !meta.is_file() || !private_to_current_user(&meta) {
            return None;
        }
        // SAFETY: `file` owns a valid open file descriptor; `flock` releases automatically when
        // `_file` drops.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) } != 0 {
            return None;
        }
        Some(Self { _file: file })
    }
}

#[cfg(not(unix))]
struct CacheDirLock;

#[cfg(not(unix))]
impl CacheDirLock {
    fn acquire(_cache_dir: &Path) -> Option<Self> {
        Some(Self)
    }
}

/// Removes stale cache-owned temporary files and trims cache-owned code objects down to
/// `max_bytes` (oldest modification time first; cache hits refresh it). Unrelated files in a
/// user-configured directory are left untouched. Caller must hold [`CacheDirLock`].
fn prune_cache_dir_unlocked(
    cache_dir: &Path,
    now: SystemTime,
    max_bytes: u64,
    exclude_entry: Option<&Path>,
    exclude_temp: Option<&Path>,
) -> u64 {
    let Ok(entries) = fs::read_dir(cache_dir) else {
        return 0;
    };
    let mut objects: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let modified = meta.modified().unwrap_or(now);
        if is_cache_temp_file_name(name) {
            if exclude_temp.is_some_and(|skip| skip == path) {
                continue;
            }
            if now.duration_since(modified).unwrap_or_default() > STALE_TMP_AGE {
                let _ = fs::remove_file(path);
            }
        } else if is_cache_entry_file_name(name) {
            if exclude_entry.is_some_and(|skip| skip == path) {
                continue;
            }
            objects.push((modified, meta.len(), path));
        }
    }
    let mut total: u64 = objects.iter().map(|(_, len, _)| *len).sum();
    objects.sort();
    for (_, len, path) in objects {
        if total <= max_bytes {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(len);
        }
    }
    total
}

fn prune_cache_dir(cache_dir: &Path, now: SystemTime, max_bytes: u64) {
    let Some(_lock) = CacheDirLock::acquire(cache_dir) else {
        return;
    };
    let _ = prune_cache_dir_unlocked(cache_dir, now, max_bytes, None, None);
}

/// Cache directory ready for use: private to this user and pruned once per process.
fn usable_cache_dir(dir: PathBuf) -> Option<PathBuf> {
    static PRUNED: OnceLock<std::sync::Mutex<Vec<PathBuf>>> = OnceLock::new();
    if !open_private_cache_dir(&dir) {
        return None;
    }
    let pruned = PRUNED.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    if let Ok(mut seen) = pruned.lock()
        && !seen.contains(&dir)
    {
        prune_cache_dir(&dir, SystemTime::now(), MAX_CACHE_DIR_BYTES);
        seen.push(dir.clone());
    }
    Some(dir)
}

fn read_cached_elf(cache_dir: &Path, key_hex: &str) -> Option<Vec<u8>> {
    if !is_valid_key_hex(key_hex) {
        return None;
    }
    let path = cache_dir.join(cache_entry_file_name(key_hex));
    let file = fs::File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    #[cfg(unix)]
    if !private_to_current_user(&meta) {
        return None;
    }
    let max_file_bytes = MAX_CACHED_ELF_BYTES + HIPRTC_CACHE_HEADER_BYTES as u64;
    if !meta.is_file() || meta.len() > max_file_bytes {
        return None;
    }
    let mut raw = Vec::new();
    (&file)
        .take(max_file_bytes + 1)
        .read_to_end(&mut raw)
        .ok()?;
    if raw.len() as u64 > max_file_bytes {
        return None;
    }
    if raw.len() < HIPRTC_CACHE_HEADER_BYTES + MIN_ELF_BYTES
        || !raw.starts_with(HIPRTC_CACHE_FILE_MAGIC)
    {
        return None;
    }
    let stored_digest = &raw[4..HIPRTC_CACHE_HEADER_BYTES];
    let payload = &raw[HIPRTC_CACHE_HEADER_BYTES..];
    if !is_valid_elf_code_object(payload) {
        return None;
    }
    if blake3::hash(payload).as_bytes() != stored_digest {
        return None;
    }
    // Refresh the modification time so pruning removes least recently used entries first.
    let _ = file.set_modified(SystemTime::now());
    Some(payload.to_vec())
}

struct OwnedTempFile {
    path: PathBuf,
    armed: bool,
}

impl OwnedTempFile {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for OwnedTempFile {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn next_temp_nonce(pid: u32, seq: u64) -> u64 {
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u32(pid);
    hasher.write_u64(seq);
    hasher.finish()
}

fn create_exclusive_temp_file(path: &Path) -> std::io::Result<(fs::File, OwnedTempFile)> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    // Return immediately on `open` failure so a colliding path belonging to another writer is
    // never unlinked; `OwnedTempFile` arms cleanup only after `create_new` succeeds.
    let file = options.open(path)?;
    Ok((
        file,
        OwnedTempFile {
            path: path.to_path_buf(),
            armed: true,
        },
    ))
}

fn open_unique_temp_file(
    cache_dir: &Path,
    short_hex: &str,
) -> std::io::Result<(fs::File, OwnedTempFile)> {
    let pid = std::process::id();
    let mut last_err = None;
    for _ in 0..4 {
        let seq = CACHE_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nonce = next_temp_nonce(pid, seq);
        let candidate = cache_dir.join(format!(
            "{CACHE_TEMP_PREFIX}{pid}-{seq}-{nonce:016x}-{short_hex}{CACHE_ENTRY_SUFFIX}"
        ));
        match create_exclusive_temp_file(&candidate) {
            Ok(pair) => return Ok(pair),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                last_err = Some(err);
            }
            Err(err) => return Err(err),
        }
    }
    Err(last_err.unwrap_or_else(|| std::io::Error::from(std::io::ErrorKind::AlreadyExists)))
}

fn write_cached_elf(cache_dir: &Path, key_hex: &str, bytes: &[u8]) {
    write_cached_elf_with_budget(
        cache_dir,
        key_hex,
        bytes,
        SystemTime::now(),
        MAX_CACHE_DIR_BYTES,
    );
}

fn write_cached_elf_with_budget(
    cache_dir: &Path,
    key_hex: &str,
    bytes: &[u8],
    now: SystemTime,
    max_dir_bytes: u64,
) {
    if !is_valid_key_hex(key_hex)
        || !is_valid_elf_code_object(bytes)
        || bytes.len() as u64 > MAX_CACHED_ELF_BYTES
    {
        return;
    }
    let entry_bytes = (HIPRTC_CACHE_HEADER_BYTES as u64).saturating_add(bytes.len() as u64);
    if entry_bytes > max_dir_bytes {
        return;
    }

    let short_hex = key_hex.get(..16).unwrap_or(key_hex);
    let Ok((mut file, mut temp_guard)) = open_unique_temp_file(cache_dir, short_hex) else {
        return;
    };
    let digest = blake3::hash(bytes);
    let write_ok = (|| -> std::io::Result<()> {
        file.write_all(HIPRTC_CACHE_FILE_MAGIC)?;
        file.write_all(digest.as_bytes())?;
        file.write_all(bytes)?;
        file.sync_data()?;
        Ok(())
    })();
    drop(file);
    if write_ok.is_err() {
        return;
    }

    let final_path = cache_dir.join(cache_entry_file_name(key_hex));
    let Some(_lock) = CacheDirLock::acquire(cache_dir) else {
        return;
    };
    let remaining = prune_cache_dir_unlocked(
        cache_dir,
        now,
        max_dir_bytes.saturating_sub(entry_bytes),
        Some(&final_path),
        Some(&temp_guard.path),
    );
    if remaining.saturating_add(entry_bytes) > max_dir_bytes {
        return;
    }
    if fs::rename(&temp_guard.path, &final_path).is_ok() {
        temp_guard.disarm();
    }
}

fn compile_source_to_code_object(
    unit_name: &str,
    unit_source: &str,
    prelude: &str,
    options: &HipOptions,
    disk_cache: bool,
) -> Result<Vec<u8>, BackendError> {
    let cache_dir = if disk_cache {
        resolve_cache_dir()
    } else {
        None
    };
    let cache_slot = cache_dir.and_then(|dir| {
        let dir = usable_cache_dir(dir)?;
        let ver = imp::hiprtc_version().ok()?;
        let identity = process_compiler_identity(options)?;
        let options_append = std::env::var_os(HIPRTC_OPTIONS_APPEND_ENV);
        let key_hex = compute_cache_key_hex(
            ver,
            &identity,
            options_append.as_deref(),
            options,
            unit_name,
            prelude,
            unit_source,
        );
        Some((dir, key_hex))
    });

    if let Some((ref dir, ref key_hex)) = cache_slot
        && let Some(cached) = read_cached_elf(dir, key_hex)
    {
        return Ok(cached);
    }

    let code = if prelude.is_empty() {
        imp::compile_to_code(unit_name, unit_source, options)?
    } else {
        let mut combined = String::with_capacity(prelude.len() + 1 + unit_source.len());
        combined.push_str(prelude);
        if !prelude.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str(unit_source);
        imp::compile_to_code(unit_name, &combined, options)?
    };

    if let Some((ref dir, ref key_hex)) = cache_slot {
        write_cached_elf(dir, key_hex, &code);
    }
    Ok(code)
}

#[cfg(all(feature = "hip", target_os = "linux"))]
mod imp {
    use core::ffi::{CStr, c_char, c_int};
    use std::ffi::CString;
    use std::sync::OnceLock;

    use fwe_core::backend::BackendError;

    use super::HipOptions;
    use crate::sys::{HIPRTC_SUCCESS, HiprtcApi, HiprtcProgram, HiprtcResult};

    /// Process-lifetime `HiprtcApi` handle so `libhiprtc.so` and `libamd_comgr.so` stay mapped
    /// across the identity probe, `/proc/self/maps` inspection, and every subsequent compile.
    fn shared_hiprtc() -> Result<&'static HiprtcApi, BackendError> {
        static API: OnceLock<HiprtcApi> = OnceLock::new();
        if let Some(api) = API.get() {
            return Ok(api);
        }
        let loaded = HiprtcApi::load()?;
        Ok(API.get_or_init(|| loaded))
    }

    pub(super) fn hiprtc_version() -> Result<(u32, u32), BackendError> {
        let hiprtc = shared_hiprtc()?;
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
        let hiprtc = shared_hiprtc()?;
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
                status: status_text(hiprtc, rc),
                log: String::new(),
            });
        }
        let _guard = ProgGuard { hiprtc, prog };

        // SAFETY: `opt_ptrs` points into `flag_cstrings`, which outlives `compile_program`.
        let rc = unsafe { (hiprtc.compile_program)(prog, opt_count, opt_ptrs.as_ptr()) };
        if rc != HIPRTC_SUCCESS {
            return Err(BackendError::DeviceCodeCompile {
                unit: unit_name.to_owned(),
                target: options.arch().to_string(),
                status: status_text(hiprtc, rc),
                log: program_log(hiprtc, prog),
            });
        }

        let fetch_failed = |call: &str, rc: HiprtcResult| BackendError::DeviceCodeCompile {
            unit: unit_name.to_owned(),
            target: options.arch().to_string(),
            status: format!("{call}: {}", status_text(hiprtc, rc)),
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
        let opts = HipOptions::engine(arch);
        assert_eq!(opts.scheduling_mode(), CuSchedulingMode::Wgp);
        assert_eq!(
            opts.compiler_flags(),
            vec![
                "--gpu-architecture=gfx1151",
                "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1",
                "-ffp-contract=off",
                "-fno-gpu-flush-denormals-to-zero",
                "-mno-cumode",
            ]
        );
        let cu_opts = opts.with_scheduling_mode(CuSchedulingMode::Cu);
        assert_eq!(cu_opts.scheduling_mode(), CuSchedulingMode::Cu);
        assert!(cu_opts.to_string().ends_with("-mcumode"));
        Ok(())
    }

    #[test]
    fn hip_target_and_bundle_enforce_wave32_and_refuse_fast_math() -> Result<(), BackendError> {
        use fwe_backend_gpu_kernels::{HIP_PRELUDE, SHARED_ENTRY_POINTS, SHARED_KERNEL_UNITS};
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
        assert_eq!(bundle.units().len(), SHARED_KERNEL_UNITS.len());
        assert_eq!(bundle.entry_points().len(), SHARED_ENTRY_POINTS.len());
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

    #[test]
    fn elf_cache_key_is_deterministic_and_sensitive_to_every_input() -> Result<(), BackendError> {
        let arch1 = GfxArch::parse("gfx1151")?;
        let arch2 = GfxArch::parse("gfx1201")?;
        let opts_wgp = HipOptions::engine(arch1.clone());
        let opts_cu = HipOptions::engine(arch1).with_scheduling_mode(CuSchedulingMode::Cu);
        let opts_arch2 = HipOptions::engine(arch2);
        let id_a: &[u8] = b"compiler-a";
        let key = |ver: (u32, u32),
                   id: &[u8],
                   append: Option<&str>,
                   opts: &HipOptions,
                   unit: &str,
                   prelude: &str,
                   source: &str| {
            compute_cache_key_hex(ver, id, append.map(OsStr::new), opts, unit, prelude, source)
        };

        let base = key(
            (7, 1),
            id_a,
            None,
            &opts_wgp,
            "unit_a",
            "prelude_a",
            "source_a",
        );
        let repeat = key(
            (7, 1),
            id_a,
            None,
            &opts_wgp,
            "unit_a",
            "prelude_a",
            "source_a",
        );
        assert_eq!(base, repeat);
        assert_eq!(base.len(), 64);

        for other in [
            key(
                (8, 1),
                id_a,
                None,
                &opts_wgp,
                "unit_a",
                "prelude_a",
                "source_a",
            ),
            key(
                (7, 2),
                id_a,
                None,
                &opts_wgp,
                "unit_a",
                "prelude_a",
                "source_a",
            ),
            key(
                (7, 1),
                b"compiler-b",
                None,
                &opts_wgp,
                "unit_a",
                "prelude_a",
                "source_a",
            ),
            key(
                (7, 1),
                id_a,
                Some(""),
                &opts_wgp,
                "unit_a",
                "prelude_a",
                "source_a",
            ),
            key(
                (7, 1),
                id_a,
                Some("-O0"),
                &opts_wgp,
                "unit_a",
                "prelude_a",
                "source_a",
            ),
            key(
                (7, 1),
                id_a,
                None,
                &opts_arch2,
                "unit_a",
                "prelude_a",
                "source_a",
            ),
            key(
                (7, 1),
                id_a,
                None,
                &opts_cu,
                "unit_a",
                "prelude_a",
                "source_a",
            ),
            key(
                (7, 1),
                id_a,
                None,
                &opts_wgp,
                "unit_b",
                "prelude_a",
                "source_a",
            ),
            key(
                (7, 1),
                id_a,
                None,
                &opts_wgp,
                "unit_a",
                "prelude_b",
                "source_a",
            ),
            key(
                (7, 1),
                id_a,
                None,
                &opts_wgp,
                "unit_a",
                "prelude_a",
                "source_b",
            ),
            key(
                (7, 1),
                id_a,
                None,
                &opts_wgp,
                "unit_a",
                "prelude_",
                "asource_a",
            ),
        ] {
            assert_ne!(base, other);
        }
        Ok(())
    }

    #[cfg(unix)]
    fn path_dev_ino_fields(path: &Path) -> (u32, u32, u64) {
        use std::os::unix::fs::MetadataExt as _;
        let meta = fs::metadata(path).unwrap_or_else(|_| unreachable!());
        let st_dev = meta.dev() as libc::dev_t;
        let (maj, min) = (libc::major(st_dev), libc::minor(st_dev));
        (maj, min, meta.ino())
    }

    #[cfg(not(unix))]
    fn path_dev_ino_fields(_path: &Path) -> (u32, u32, u64) {
        (8, 1, 12)
    }

    fn fake_maps(libs: &[&Path]) -> String {
        let mut maps = String::from(
            "7f0000000000-7f0000001000 r-xp 00000000 00:00 0 [vdso]\n\
             7f0000001000-7f0000002000 r--p 00000000 08:01 11 /usr/lib/libunrelated.so\n",
        );
        for lib in libs {
            let (maj, min, ino) = path_dev_ino_fields(lib);
            maps.push_str(&format!(
                "7f0000002000-7f0000003000 r-xp 00000000 {maj:02x}:{min:02x} {ino} {}\n",
                lib.display()
            ));
        }
        maps
    }

    #[test]
    fn compiler_identity_tracks_every_compiler_library() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let hiprtc = dir.path().join("libhiprtc.so.7");
        let builtins = dir.path().join("libhiprtc-builtins.so.7");
        let comgr = dir.path().join("libamd_comgr.so.3");
        let unrelated = dir.path().join("libunrelated.so");
        for (path, body) in [
            (&hiprtc, &b"hiprtc"[..]),
            (&builtins, b"builtins"),
            (&comgr, b"comgr"),
            (&unrelated, b"other"),
        ] {
            fs::write(path, body)?;
        }

        assert!(compiler_identity_from_maps("").is_none());
        assert!(
            compiler_identity_from_maps(&fake_maps(&[&comgr])).is_none(),
            "comgr without hipRTC must disable the cache"
        );
        assert!(
            compiler_identity_from_maps(&fake_maps(&[&hiprtc, &builtins])).is_none(),
            "hipRTC before comgr is mapped must disable the cache"
        );
        let (_, _, comgr_ino) = path_dev_ino_fields(&comgr);
        let deleted = format!(
            "{}7f0000004000-7f0000005000 r-xp 00000000 08:01 {comgr_ino} {} (deleted)\n",
            fake_maps(&[&hiprtc, &builtins]),
            comgr.display()
        );
        assert!(
            compiler_identity_from_maps(&deleted).is_none(),
            "a compiler library replaced on disk must disable the cache"
        );

        // Device mismatch between `/proc/self/maps` and `stat` disables the cache.
        let (real_maj, _, _) = path_dev_ino_fields(&comgr);
        let wrong_maj = if real_maj == 8 { 9 } else { 8 };
        let wrong_dev = format!(
            "{}7f0000004000-7f0000005000 r-xp 00000000 {wrong_maj:02x}:01 {comgr_ino} {}\n",
            fake_maps(&[&hiprtc, &builtins]),
            comgr.display()
        );
        assert!(
            compiler_identity_from_maps(&wrong_dev).is_none(),
            "a mapped device mismatch against on-disk metadata must disable the cache"
        );

        // comgr may be loaded from a different directory than hipRTC.
        let other_dir = tempfile::tempdir()?;
        let comgr_elsewhere = other_dir.path().join("libamd_comgr.so.2");
        fs::write(&comgr_elsewhere, b"comgr")?;
        let maps = fake_maps(&[&hiprtc, &builtins, &comgr, &unrelated]);
        let first = compiler_identity_from_maps(&maps).ok_or("identity")?;
        assert_eq!(
            compiler_identity_from_maps(&maps).as_deref(),
            Some(&first[..])
        );
        assert_ne!(
            compiler_identity_from_maps(&fake_maps(&[&hiprtc, &builtins, &comgr_elsewhere])),
            Some(first.clone()),
            "the comgr actually mapped decides the identity"
        );

        fs::write(&unrelated, b"other library, rebuilt")?;
        assert_eq!(
            compiler_identity_from_maps(&maps).as_deref(),
            Some(&first[..])
        );

        for lib in [&comgr, &builtins, &hiprtc] {
            let before = compiler_identity_from_maps(&maps).ok_or("identity")?;
            fs::write(lib, b"upgraded library contents")?;
            let after = compiler_identity_from_maps(&maps).ok_or("identity")?;
            assert_ne!(
                before,
                after,
                "modifying {} must change the compiler identity",
                lib.display()
            );
        }

        // Atomic package-manager replacement swaps the inode under the old path: an already-captured
        // `maps` snapshot must refuse to bind the old in-memory library to the new file's identity.
        #[cfg(unix)]
        {
            let old_maps = fake_maps(&[&hiprtc, &builtins, &comgr]);
            let staged = dir.path().join("libamd_comgr.so.3.new");
            fs::write(&staged, b"atomically replaced comgr")?;
            fs::rename(&staged, &comgr)?;
            assert!(
                compiler_identity_from_maps(&old_maps).is_none(),
                "atomic inode replacement after reading maps must disable caching for that snapshot"
            );
            let new_maps = fake_maps(&[&hiprtc, &builtins, &comgr]);
            assert!(compiler_identity_from_maps(&new_maps).is_some());
        }
        Ok(())
    }

    #[test]
    fn prune_removes_only_cache_owned_stale_temps_and_oldest_objects()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let now = SystemTime::now();
        let set_age = |name: &str, age_secs: u64| -> std::io::Result<()> {
            fs::File::options()
                .write(true)
                .open(dir.path().join(name))?
                .set_modified(now - Duration::from_secs(age_secs))
        };
        let oldest = cache_entry_file_name(&"a".repeat(64));
        let middle = cache_entry_file_name(&"b".repeat(64));
        let newest = cache_entry_file_name(&"c".repeat(64));
        let stale_tmp = format!("{CACHE_TEMP_PREFIX}1-0-stale{CACHE_ENTRY_SUFFIX}");
        let fresh_tmp = format!("{CACHE_TEMP_PREFIX}1-1-fresh{CACHE_ENTRY_SUFFIX}");
        for (name, len, age) in [
            (stale_tmp.as_str(), 10usize, 2 * 3600u64),
            (fresh_tmp.as_str(), 10, 60),
            (oldest.as_str(), 100, 300),
            (middle.as_str(), 100, 200),
            (newest.as_str(), 100, 100),
            ("foreign-tool.hsaco", 500, 500),
            (".tmp-foreign-tool.hsaco", 500, 3 * 3600),
            ("notes.txt", 1000, 400),
        ] {
            fs::write(dir.path().join(name), vec![0u8; len])?;
            set_age(name, age)?;
        }

        prune_cache_dir(dir.path(), now, 250);

        let mut left: Vec<String> = fs::read_dir(dir.path())?
            .map(|e| e.map(|e| e.file_name().to_string_lossy().into_owned()))
            .collect::<Result<_, _>>()?;
        left.retain(|name| name != CACHE_LOCK_FILE_NAME);
        left.sort();
        let mut expected = vec![
            fresh_tmp,
            ".tmp-foreign-tool.hsaco".to_owned(),
            middle,
            newest,
            "foreign-tool.hsaco".to_owned(),
            "notes.txt".to_owned(),
        ];
        expected.sort();
        assert_eq!(left, expected);
        Ok(())
    }

    #[test]
    fn write_enforces_budget_skips_oversized_and_preserves_colliding_temp()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let now = SystemTime::now();
        let mut elf = vec![0u8; 100];
        elf[..4].copy_from_slice(b"\x7fELF");
        let entry_len = (HIPRTC_CACHE_HEADER_BYTES + elf.len()) as u64;

        let k1 = "1".repeat(64);
        let k2 = "2".repeat(64);
        let k3 = "3".repeat(64);
        // Budget holds at most two entries (`2 * entry_len`).
        let budget = 2 * entry_len;

        write_cached_elf_with_budget(dir.path(), &k1, &elf, now, budget);
        fs::File::options()
            .write(true)
            .open(dir.path().join(cache_entry_file_name(&k1)))?
            .set_modified(now - Duration::from_secs(120))?;

        write_cached_elf_with_budget(dir.path(), &k2, &elf, now, budget);
        fs::File::options()
            .write(true)
            .open(dir.path().join(cache_entry_file_name(&k2)))?
            .set_modified(now - Duration::from_secs(60))?;

        // Writing `k3` must evict `k1` so total cached bytes stay within `budget`.
        write_cached_elf_with_budget(dir.path(), &k3, &elf, now, budget);
        assert!(read_cached_elf(dir.path(), &k1).is_none());
        assert!(read_cached_elf(dir.path(), &k2).is_some());
        assert!(read_cached_elf(dir.path(), &k3).is_some());

        // An entry larger than `budget` is skipped without evicting existing entries.
        let mut oversized = vec![0u8; (budget as usize) + 64];
        oversized[..4].copy_from_slice(b"\x7fELF");
        let k_big = "4".repeat(64);
        write_cached_elf_with_budget(dir.path(), &k_big, &oversized, now, budget);
        assert!(read_cached_elf(dir.path(), &k_big).is_none());
        assert!(read_cached_elf(dir.path(), &k2).is_some());
        assert!(read_cached_elf(dir.path(), &k3).is_some());

        // A failed `create_new` on an existing temporary path must never unlink the existing file.
        let colliding_tmp = dir
            .path()
            .join(format!("{CACHE_TEMP_PREFIX}collision{CACHE_ENTRY_SUFFIX}"));
        fs::write(&colliding_tmp, b"other writer in progress")?;
        assert!(create_exclusive_temp_file(&colliding_tmp).is_err());
        assert_eq!(fs::read(&colliding_tmp)?, b"other writer in progress");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn cache_dir_must_be_private_to_the_current_user() -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::PermissionsExt as _;
        let root = tempfile::tempdir()?;
        let created = root.path().join("a/b/hiprtc");
        assert!(open_private_cache_dir(&created));
        assert_eq!(fs::metadata(&created)?.permissions().mode() & 0o777, 0o700);

        fs::set_permissions(&created, fs::Permissions::from_mode(0o777))?;
        assert!(
            !open_private_cache_dir(&created),
            "a world-writable cache directory must disable the cache"
        );

        let file = root.path().join("file");
        fs::write(&file, b"x")?;
        assert!(!open_private_cache_dir(&file));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn cached_entries_writable_by_others_are_ignored() -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir()?;
        let key = "f".repeat(64);
        let mut valid_elf = vec![0u8; 128];
        valid_elf[..4].copy_from_slice(b"\x7fELF");
        write_cached_elf(dir.path(), &key, &valid_elf);
        let path = dir.path().join(cache_entry_file_name(&key));
        assert_eq!(fs::metadata(&path)?.permissions().mode() & 0o777, 0o600);
        assert_eq!(
            read_cached_elf(dir.path(), &key).as_deref(),
            Some(&valid_elf[..])
        );
        fs::set_permissions(&path, fs::Permissions::from_mode(0o666))?;
        assert!(read_cached_elf(dir.path(), &key).is_none());
        Ok(())
    }

    #[test]
    fn elf_cache_round_trip_and_rejects_corrupt_entries() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let arch = GfxArch::parse("gfx1151")?;
        let key = compute_cache_key_hex(
            (7, 0),
            b"compiler",
            None,
            &HipOptions::engine(arch),
            "glm_small",
            "// prelude",
            "// kernel",
        );

        assert!(read_cached_elf(dir.path(), &key).is_none());

        let mut valid_elf = vec![0u8; 128];
        valid_elf[..4].copy_from_slice(b"\x7fELF");
        valid_elf[64] = 0x5a;
        write_cached_elf(dir.path(), &key, &valid_elf);

        let loaded = read_cached_elf(dir.path(), &key);
        assert_eq!(loaded.as_deref(), Some(valid_elf.as_slice()));

        // Flipping a single byte inside the cached ELF body must fail BLAKE3 verification.
        let cached_path = dir.path().join(cache_entry_file_name(&key));
        let mut disk_bytes = fs::read(&cached_path)?;
        let last_idx = disk_bytes.len() - 1;
        disk_bytes[last_idx] ^= 0x01;
        fs::write(&cached_path, &disk_bytes)?;
        assert!(read_cached_elf(dir.path(), &key).is_none());

        // Verify no temporary files linger after atomic rename.
        for entry in fs::read_dir(dir.path())? {
            let name = entry?.file_name();
            let name_str = name.to_string_lossy();
            assert!(
                !is_cache_temp_file_name(&name_str),
                "stale temp file {name_str}"
            );
        }

        // Corrupt non-ELF file must be rejected as a miss.
        let bad_magic_key = "1111111111111111111111111111111111111111111111111111111111111111";
        fs::write(
            dir.path().join(cache_entry_file_name(bad_magic_key)),
            vec![0xaa; 128],
        )?;
        assert!(read_cached_elf(dir.path(), bad_magic_key).is_none());

        // Truncated ELF (< 64 bytes) must be rejected on both write and read.
        let short_key = "2222222222222222222222222222222222222222222222222222222222222222";
        let mut short_elf = vec![0u8; 32];
        short_elf[..4].copy_from_slice(b"\x7fELF");
        write_cached_elf(dir.path(), short_key, &short_elf);
        assert!(!dir.path().join(cache_entry_file_name(short_key)).exists());
        fs::write(
            dir.path().join(cache_entry_file_name(short_key)),
            &short_elf,
        )?;
        assert!(read_cached_elf(dir.path(), short_key).is_none());

        Ok(())
    }

    #[test]
    fn elf_cache_dir_resolution_respects_disable_values_and_fallbacks() {
        for disabled in ["", "   ", "0", " 0 ", "off", "OFF", "Off", "false", "FALSE"] {
            assert_eq!(
                resolve_cache_dir_from(
                    Some(OsStr::new(disabled)),
                    Some(OsStr::new("/tmp/xdg")),
                    Some(OsStr::new("/tmp/home")),
                ),
                None,
                "disable value `{disabled}` must disable cache"
            );
        }

        assert_eq!(
            resolve_cache_dir_from(
                Some(OsStr::new("/tmp/custom-hiprtc-cache")),
                Some(OsStr::new("/tmp/xdg")),
                Some(OsStr::new("/tmp/home")),
            ),
            Some(PathBuf::from("/tmp/custom-hiprtc-cache"))
        );

        #[cfg(target_os = "linux")]
        {
            assert_eq!(
                resolve_cache_dir_from(
                    None,
                    Some(OsStr::new("/tmp/xdg-cache")),
                    Some(OsStr::new("/tmp/home")),
                ),
                Some(PathBuf::from("/tmp/xdg-cache/fwe-hiprtc"))
            );
            assert_eq!(
                resolve_cache_dir_from(None, Some(OsStr::new("")), Some(OsStr::new("/tmp/home")),),
                Some(PathBuf::from("/tmp/home/.cache/fwe-hiprtc"))
            );
            assert_eq!(resolve_cache_dir_from(None, None, None), None);
        }
    }
}
