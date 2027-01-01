//! Cohesive execution backend traits and capability descriptors.

use core::ffi::CStr;
use core::fmt;
use std::sync::Arc;

use crate::ggml_quant::QuantType;
use crate::quant::{Iq4XsBlock, Q8KBlock, QuantError, vec_dot_iq4_xs_q8_k};
use crate::tensor::{ColumnBatch, DeviceKind, MatrixShape, RowRange, WeightFormat};

/// Validated non-empty, reference-counted host byte region (`mmap` or owned buffer) kept alive
/// while registered in a device's address space via [`DeviceAllocator::register_host`].
#[derive(Clone)]
pub struct SharedHostRegion(Arc<dyn AsRef<[u8]> + Send + Sync>);

impl fmt::Debug for SharedHostRegion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedHostRegion")
            .field("byte_len", &self.byte_len())
            .finish()
    }
}

impl SharedHostRegion {
    /// Wraps a non-empty host byte owner (`Vec<u8>`, `Box<[u8]>`, `mmap` wrapper) for safe
    /// registration into a device's address space.
    pub fn new<T>(owner: T) -> Result<Self, BackendError>
    where
        T: AsRef<[u8]> + Send + Sync + 'static,
    {
        if owner.as_ref().is_empty() {
            return Err(BackendError::InvalidCapability(
                "registered host region cannot be empty",
            ));
        }
        Ok(Self(Arc::new(owner)))
    }

    /// Wraps an already reference-counted non-empty host byte owner.
    pub fn from_arc(owner: Arc<dyn AsRef<[u8]> + Send + Sync>) -> Result<Self, BackendError> {
        if AsRef::<[u8]>::as_ref(&*owner).is_empty() {
            return Err(BackendError::InvalidCapability(
                "registered host region cannot be empty",
            ));
        }
        Ok(Self(owner))
    }

    /// Underlying non-empty host byte slice.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        AsRef::<[u8]>::as_ref(&*self.0)
    }

    /// Length in bytes (guaranteed `> 0`).
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.as_bytes().len()
    }
}

/// Host/device physical memory topology governing weight residency, staging, and mapping policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryTopology {
    /// Separate device memory across an interconnect requiring explicit DMA or mapped host staging.
    Discrete,
    /// Single physical memory pool shared coherently by host CPU and accelerator with no fixed
    /// firmware carve-out.
    UnifiedFlat,
    /// Shared physical memory pool partitioned into a fixed firmware device carve-out plus
    /// host-visible pages mappable through the kernel memory manager.
    UnifiedWithCarveOut,
    /// Coherent two-tier NUMA topology pairing host memory and high-bandwidth device memory over a
    /// cache-coherent chip-to-chip link.
    TwoTierNuma,
}

/// Static hardware capability profile used by the placement planner.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceCapabilities {
    device: DeviceKind,
    name: String,
    memory_topology: MemoryTopology,
    memory_bytes: u64,
    sustained_bandwidth_gbps: f64,
    on_chip_sram_bytes: usize,
    supported_formats: Vec<WeightFormat>,
    supported_quants: Vec<QuantType>,
}

impl DeviceCapabilities {
    /// Constructs a validated device capability descriptor advertising memory topology, packed
    /// [`WeightFormat`]s, and native GGML [`QuantType`] execution support.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: DeviceKind,
        name: impl Into<String>,
        memory_topology: MemoryTopology,
        memory_bytes: u64,
        sustained_bandwidth_gbps: f64,
        on_chip_sram_bytes: usize,
        supported_formats: Vec<WeightFormat>,
        supported_quants: Vec<QuantType>,
    ) -> Result<Self, BackendError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(BackendError::InvalidCapability("name must be non-empty"));
        }
        if memory_bytes == 0 {
            return Err(BackendError::InvalidCapability("memory_bytes must be > 0"));
        }
        if !sustained_bandwidth_gbps.is_finite() || sustained_bandwidth_gbps <= 0.0 {
            return Err(BackendError::InvalidCapability(
                "sustained_bandwidth_gbps must be finite and positive",
            ));
        }
        if supported_formats.is_empty() && supported_quants.is_empty() {
            return Err(BackendError::InvalidCapability(
                "device must advertise at least one WeightFormat or QuantType",
            ));
        }
        if supported_formats
            .iter()
            .any(|fmt| !fmt.matches_device(device))
        {
            return Err(BackendError::InvalidCapability(
                "every supported format must match the device kind",
            ));
        }
        for (i, fmt) in supported_formats.iter().enumerate() {
            if supported_formats[..i].contains(fmt) {
                return Err(BackendError::InvalidCapability(
                    "supported_formats contains duplicate entries",
                ));
            }
        }
        for (i, qt) in supported_quants.iter().enumerate() {
            if supported_quants[..i].contains(qt) {
                return Err(BackendError::InvalidCapability(
                    "supported_quants contains duplicate entries",
                ));
            }
        }
        Ok(Self {
            device,
            name,
            memory_topology,
            memory_bytes,
            sustained_bandwidth_gbps,
            on_chip_sram_bytes,
            supported_formats,
            supported_quants,
        })
    }

    #[must_use]
    pub const fn device(&self) -> DeviceKind {
        self.device
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn memory_topology(&self) -> MemoryTopology {
        self.memory_topology
    }

    #[must_use]
    pub const fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    #[must_use]
    pub const fn sustained_bandwidth_gbps(&self) -> f64 {
        self.sustained_bandwidth_gbps
    }

    #[must_use]
    pub const fn on_chip_sram_bytes(&self) -> usize {
        self.on_chip_sram_bytes
    }

    #[must_use]
    pub fn supported_formats(&self) -> &[WeightFormat] {
        &self.supported_formats
    }

    #[must_use]
    pub fn supported_quants(&self) -> &[QuantType] {
        &self.supported_quants
    }

    #[must_use]
    pub fn supports_format(&self, format: WeightFormat) -> bool {
        self.supported_formats.contains(&format)
    }

    #[must_use]
    pub fn supports_quant(&self, qtype: QuantType) -> bool {
        self.supported_quants.contains(&qtype)
    }
}

/// Concrete compute target descriptor (for example `"compute_121"` or `"gfx1151"`).
pub trait DeviceTarget: fmt::Debug + Send + Sync {
    /// Compiler / ISA target identifier.
    fn id(&self) -> &str;

    /// Hardware warp / wavefront / sub-group lane width.
    fn lane_width(&self) -> u32;

    /// Per-block / per-workgroup addressable shared memory capacity in bytes.
    fn shared_bytes(&self) -> usize;

    /// Whether host CPU and device share unified physical memory without PCIe staging.
    fn unified_memory(&self) -> bool;
}

const fn is_blank_ascii(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if !bytes[i].is_ascii_whitespace() {
            return false;
        }
        i += 1;
    }
    true
}

/// Validation failure when constructing a [`KernelUnit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelUnitError(&'static str);

impl KernelUnitError {
    /// Human-readable invariant message.
    #[must_use]
    pub const fn message(self) -> &'static str {
        self.0
    }
}

impl fmt::Display for KernelUnitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for KernelUnitError {}

impl From<KernelUnitError> for BackendError {
    fn from(err: KernelUnitError) -> Self {
        Self::InvalidCapability(err.0)
    }
}

/// One embedded device-kernel translation unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelUnit {
    name: &'static str,
    source: &'static str,
}

impl KernelUnit {
    /// Constructs a validated embedded translation unit, rejecting empty or whitespace-only
    /// `name` or `source` without panicking.
    pub const fn new(name: &'static str, source: &'static str) -> Result<Self, KernelUnitError> {
        if is_blank_ascii(name) {
            return Err(KernelUnitError("kernel unit name must be non-empty"));
        }
        if is_blank_ascii(source) {
            return Err(KernelUnitError("kernel unit source must be non-empty"));
        }
        Ok(Self { name, source })
    }

    /// File name of the unit under `kernels/`, used as the runtime compiler program name.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// Full device C/C++ source text.
    #[must_use]
    pub const fn source(&self) -> &'static str {
        self.source
    }
}

/// Shipped kernel translation units, exported entry points, and target prelude for a backend.
pub trait KernelBundle: fmt::Debug + Send + Sync {
    /// Embedded device translation units owned by this bundle.
    fn units(&self) -> &[KernelUnit];

    /// Extern `"C"` kernel entry points exported across [`Self::units`].
    fn entry_points(&self) -> &[&'static CStr];

    /// Per-target vendor prelude prepended before shared kernel source.
    fn prelude(&self, target: &dyn DeviceTarget) -> &str;
}

/// Vendor-neutral options passed to [`DeviceCodeCompiler::compile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileOptions {
    fast_math: bool,
    fp_contract: bool,
    prelude: String,
}

impl CompileOptions {
    /// Engine compile profile: exact IEEE rounding without fast-math approximations
    /// (`fast_math = false`, `fp_contract = true`), empty prelude.
    #[must_use]
    pub const fn engine() -> Self {
        Self {
            fast_math: false,
            fp_contract: true,
            prelude: String::new(),
        }
    }

    /// Strict `IeeeLane32` compile profile: exact IEEE rounding, subnormals preserved, and
    /// implicit floating-point contraction disabled (`fast_math = false`, `fp_contract = false`),
    /// empty prelude.
    #[must_use]
    pub const fn ieee_lane32() -> Self {
        Self {
            fast_math: false,
            fp_contract: false,
            prelude: String::new(),
        }
    }

    /// Enables approximate fast-math flags for compile-compatibility verification only.
    #[must_use]
    pub fn with_fast_math(mut self) -> Self {
        self.fast_math = true;
        self.fp_contract = true;
        self
    }

    /// Controls whether the device compiler may implicitly contract raw `a * b + c` into FMA.
    #[must_use]
    pub const fn with_fp_contract(mut self, allow: bool) -> Self {
        self.fp_contract = allow;
        self
    }

    /// Prepends `prelude` ahead of the translation unit's source text.
    #[must_use]
    pub fn with_prelude(mut self, prelude: impl Into<String>) -> Self {
        self.prelude = prelude.into();
        self
    }

    #[must_use]
    pub const fn fast_math(&self) -> bool {
        self.fast_math
    }

    #[must_use]
    pub const fn fp_contract(&self) -> bool {
        self.fp_contract
    }

    #[must_use]
    pub fn prelude(&self) -> &str {
        &self.prelude
    }
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self::engine()
    }
}

/// Compiled device module payload (for example PTX or per-gfx code object) ready for [`Launch::load_module`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledModule {
    unit_name: String,
    target: String,
    code: Vec<u8>,
}

impl CompiledModule {
    /// Constructs a validated non-empty compiled module artifact.
    pub fn new(
        unit_name: impl Into<String>,
        target: impl Into<String>,
        code: Vec<u8>,
    ) -> Result<Self, BackendError> {
        let unit_name = unit_name.into();
        if unit_name.trim().is_empty() {
            return Err(BackendError::InvalidCapability(
                "compiled module unit_name must be non-empty",
            ));
        }
        let target = target.into();
        if target.trim().is_empty() {
            return Err(BackendError::InvalidCapability(
                "compiled module target must be non-empty",
            ));
        }
        if code.is_empty() {
            return Err(BackendError::InvalidCapability(
                "compiled module code payload cannot be empty",
            ));
        }
        Ok(Self {
            unit_name,
            target,
            code,
        })
    }

    #[must_use]
    pub fn unit_name(&self) -> &str {
        &self.unit_name
    }

    #[must_use]
    pub fn target(&self) -> &str {
        &self.target
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.code
    }

    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.code
    }
}

/// Runtime device-code compiler contract (NVRTC, hipRTC, SPIR-V toolchain) needing no live GPU.
pub trait DeviceCodeCompiler: fmt::Debug + Send + Sync {
    /// Target architecture identifiers supported by the loaded runtime compiler.
    fn targets(&self) -> Result<Vec<String>, BackendError>;

    /// Compiles `unit` for `target` under `opts`, returning [`BackendError::DeviceCodeCompile`]
    /// with the full compiler diagnostic log on failure.
    fn compile(
        &self,
        unit: &KernelUnit,
        target: &str,
        opts: &CompileOptions,
    ) -> Result<CompiledModule, BackendError>;
}

/// Explicit host-memory coherence and mapping policy for [`DeviceAllocator::alloc_host`].
///
/// `Coherent` is fine-grained: device access observes CPU writes without explicit cache
/// maintenance. `Mapped` guarantees a device address mapping but no automatic coherence — CPU
/// writes reach device reads only through explicit synchronization. Whether `Coherent` also
/// carries a device mapping is backend policy (the HIP backend maps it, the CUDA backend keeps
/// it host-only); `Mapped` always does and `Pinned` never does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HostKind {
    /// Page-locked host staging memory for explicit asynchronous DMA transfers.
    Pinned,
    /// Fine-grained coherent host memory accessible without explicit cache flushes.
    Coherent,
    /// Page-locked host memory mapped directly into the device's virtual address space.
    Mapped,
}

/// Validated non-null, non-empty device virtual address range `[raw, raw + byte_len)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DevicePtr {
    raw: u64,
    byte_len: usize,
    read_only: bool,
}

impl DevicePtr {
    /// Constructs a validated read-write device address descriptor (`raw != 0` and `byte_len > 0`).
    pub fn new(raw: u64, byte_len: usize) -> Result<Self, BackendError> {
        Self::with_access(raw, byte_len, false)
    }

    /// Constructs a validated read-only device address descriptor (`raw != 0` and `byte_len > 0`),
    /// used for immutable host mappings registered via [`DeviceAllocator::register_host`].
    pub fn new_read_only(raw: u64, byte_len: usize) -> Result<Self, BackendError> {
        Self::with_access(raw, byte_len, true)
    }

    fn with_access(raw: u64, byte_len: usize, read_only: bool) -> Result<Self, BackendError> {
        if raw == 0 {
            return Err(BackendError::InvalidCapability(
                "device pointer address must be non-zero",
            ));
        }
        if byte_len == 0 {
            return Err(BackendError::InvalidCapability(
                "device pointer byte_len must be > 0",
            ));
        }
        let len_u64 = u64::try_from(byte_len)
            .map_err(|_| BackendError::InvalidCapability("device pointer byte_len overflow"))?;
        raw.checked_add(len_u64)
            .ok_or(BackendError::InvalidCapability(
                "device pointer address range overflow",
            ))?;
        Ok(Self {
            raw,
            byte_len,
            read_only,
        })
    }

    #[must_use]
    pub const fn raw(self) -> u64 {
        self.raw
    }

    #[must_use]
    pub const fn byte_len(self) -> usize {
        self.byte_len
    }

    /// Whether this device address range is mapped read-only in the device page tables.
    #[must_use]
    pub const fn is_read_only(self) -> bool {
        self.read_only
    }

    /// Derives a validated non-empty sub-range `[offset, offset + len)` within `self`, preserving
    /// its read-only protection bit.
    pub fn slice(self, offset: usize, len: usize) -> Result<Self, BackendError> {
        if len == 0 {
            return Err(BackendError::InvalidCapability(
                "device pointer slice length must be > 0",
            ));
        }
        let end = offset
            .checked_add(len)
            .ok_or(BackendError::InvalidCapability(
                "device pointer slice offset overflow",
            ))?;
        if end > self.byte_len {
            return Err(BackendError::BufferBoundsExceeded {
                buffer_len: self.byte_len,
                offset,
                len,
            });
        }
        let off_u64 = u64::try_from(offset)
            .map_err(|_| BackendError::InvalidCapability("device pointer offset overflow"))?;
        Self::with_access(self.raw + off_u64, len, self.read_only)
    }
}

/// Validated handle to a host allocation owned by a [`DeviceAllocator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HostBuffer {
    id: u64,
    kind: HostKind,
    byte_len: usize,
    mapped_device_ptr: Option<DevicePtr>,
}

impl HostBuffer {
    /// Constructs a validated host buffer handle, requiring a matching [`DevicePtr`] when
    /// `kind == HostKind::Mapped`.
    pub fn new(
        id: u64,
        kind: HostKind,
        byte_len: usize,
        mapped_device_ptr: Option<DevicePtr>,
    ) -> Result<Self, BackendError> {
        if byte_len == 0 {
            return Err(BackendError::InvalidCapability(
                "host buffer byte_len must be > 0",
            ));
        }
        match (kind, mapped_device_ptr) {
            (HostKind::Pinned, Some(_)) => {
                return Err(BackendError::InvalidCapability(
                    "HostKind::Pinned buffer cannot carry a mapped DevicePtr",
                ));
            }
            (HostKind::Pinned, None) | (HostKind::Coherent, None) => {}
            (HostKind::Mapped, None) => {
                return Err(BackendError::InvalidCapability(
                    "HostKind::Mapped buffer requires a mapped DevicePtr",
                ));
            }
            (HostKind::Mapped, Some(ptr)) | (HostKind::Coherent, Some(ptr)) => {
                if ptr.byte_len() != byte_len {
                    return Err(BackendError::InvalidCapability(
                        "mapped DevicePtr byte_len must equal HostBuffer byte_len",
                    ));
                }
            }
        }
        Ok(Self {
            id,
            kind,
            byte_len,
            mapped_device_ptr,
        })
    }

    #[must_use]
    pub const fn id(self) -> u64 {
        self.id
    }

    #[must_use]
    pub const fn kind(self) -> HostKind {
        self.kind
    }

    #[must_use]
    pub const fn byte_len(self) -> usize {
        self.byte_len
    }

    #[must_use]
    pub const fn mapped_device_ptr(self) -> Option<DevicePtr> {
        self.mapped_device_ptr
    }
}

/// Device, pinned/coherent/mapped host, and zero-copy registered host memory allocator contract.
pub trait DeviceAllocator {
    /// Allocates `bytes` of device-resident memory.
    fn alloc_device(&mut self, bytes: usize) -> Result<DevicePtr, BackendError>;

    /// Allocates `bytes` of host memory with explicit [`HostKind`] coherence/mapping semantics.
    fn alloc_host(&mut self, bytes: usize, kind: HostKind) -> Result<HostBuffer, BackendError>;

    /// Pins and maps an existing immutable shared host byte region (`mmap`'d checkpoint or expert
    /// bank) read-only into the device address space, retaining `region` until
    /// [`Self::unregister_host`].
    fn register_host(&mut self, region: SharedHostRegion) -> Result<DevicePtr, BackendError>;

    /// Borrows the host byte slice of `buf` allocated by [`Self::alloc_host`].
    fn host_slice(&self, buf: HostBuffer) -> Result<&[u8], BackendError>;

    /// Mutably borrows the host byte slice of `buf` allocated by [`Self::alloc_host`].
    fn host_slice_mut(&mut self, buf: HostBuffer) -> Result<&mut [u8], BackendError>;

    /// Releases a device allocation previously returned by [`Self::alloc_device`].
    fn free_device(&mut self, ptr: DevicePtr) -> Result<(), BackendError>;

    /// Releases a host allocation previously returned by [`Self::alloc_host`].
    fn free_host(&mut self, buf: HostBuffer) -> Result<(), BackendError>;

    /// Unpins and unmaps a host region previously registered via [`Self::register_host`].
    fn unregister_host(&mut self, ptr: DevicePtr) -> Result<(), BackendError>;
}

/// Opaque handle to a loaded device module inside a [`Launch`] backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModuleHandle(usize);

impl ModuleHandle {
    #[must_use]
    pub const fn new(index: usize) -> Self {
        Self(index)
    }

    #[must_use]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// Opaque handle to a resolved device kernel function inside a [`Launch`] backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FnHandle(usize);

impl FnHandle {
    #[must_use]
    pub const fn new(index: usize) -> Self {
        Self(index)
    }

    #[must_use]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// Opaque handle to an execution stream / queue inside a [`Launch`] backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StreamHandle(usize);

impl StreamHandle {
    /// Primary execution stream created at backend initialization.
    pub const DEFAULT: Self = Self(0);

    #[must_use]
    pub const fn new(index: usize) -> Self {
        Self(index)
    }

    #[must_use]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// Safe typed argument value marshaled by [`Launch::launch`] into a device kernel invocation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KernelArg {
    /// Non-null device buffer pointer validated against the backend's live allocations.
    DevPtr(DevicePtr),
    /// Null device pointer for optional pointer kernel parameters.
    NullDevPtr,
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
}

/// Module loading, function resolution, kernel dispatch, and stream synchronization contract.
pub trait Launch {
    /// Loads a compiled device module into the backend's active context.
    fn load_module(&mut self, module: &CompiledModule) -> Result<ModuleHandle, BackendError>;

    /// Resolves an `extern "C"` kernel function symbol within `module`.
    fn function(&mut self, module: ModuleHandle, name: &CStr) -> Result<FnHandle, BackendError>;

    /// Launches `func` on `stream` with 3D `grid` and `block` dimensions, `shared_bytes` of
    /// dynamic shared memory, and typed `args`.
    fn launch(
        &mut self,
        func: FnHandle,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        args: &[KernelArg],
        stream: StreamHandle,
    ) -> Result<(), BackendError>;

    /// Blocks until all work enqueued on `stream` completes.
    fn synchronize(&self, stream: StreamHandle) -> Result<(), BackendError>;
}

/// Device-to-host readback digest contract using [`crate::digest::FORK_FNV_BASIS`].
pub trait DigestHook {
    /// Reads `bytes` from `ptr` back to host memory and returns its 64-bit FNV-1a digest with
    /// [`crate::digest::FORK_FNV_BASIS`].
    fn readback_digest(&self, ptr: DevicePtr, bytes: usize) -> Result<u64, BackendError>;
}

/// Host<->Device, Device<->Device, and zero-fill transfer contract on a GPU backend.
pub trait DeviceTransfer {
    /// Synchronously copies `src` into writable device range `[dst.raw(), dst.raw() + src.len())`.
    /// Rejects `dst.is_read_only()` and out-of-bounds lengths.
    fn copy_host_to_device(&mut self, dst: DevicePtr, src: &[u8]) -> Result<(), BackendError>;

    /// Synchronously copies `dst.len()` bytes from live device range `src` into `dst`.
    fn copy_device_to_host(&self, src: DevicePtr, dst: &mut [u8]) -> Result<(), BackendError>;

    /// Enqueues an asynchronous device-to-device copy of `bytes` from `src` to writable `dst`
    /// on `stream`. Rejects `dst.is_read_only()`, overlapping ranges, or out-of-bounds lengths.
    fn copy_device_to_device(
        &mut self,
        dst: DevicePtr,
        src: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<(), BackendError>;

    /// Enqueues an asynchronous zero-fill of writable device range `dst` on `stream`.
    /// Rejects `dst.is_read_only()`.
    fn zero_device(&mut self, dst: DevicePtr, stream: StreamHandle) -> Result<(), BackendError>;
}

/// Cohesive vendor-neutral GPU device backend contract shared by CUDA and HIP executors.
pub trait GpuDeviceBackend:
    DeviceAllocator + Launch + DeviceTransfer + DigestHook + fmt::Debug
{
    /// Active compute target descriptor (`compute_XY` or `gfx*`).
    fn target(&self) -> &dyn DeviceTarget;

    /// Static hardware capabilities and memory topology.
    fn capabilities(&self) -> &DeviceCapabilities;

    /// Runtime device-code compiler (`NVRTC` or `hipRTC`).
    fn compiler(&self) -> &dyn DeviceCodeCompiler;

    /// Per-vendor device prelude prepended before shared `.cu` units.
    fn kernel_prelude(&self) -> &'static str;

    /// Driver-reported multiprocessor count: CUDA SMs, or the HIP `multiprocessorCount`
    /// attribute (WGPs on RDNA 3 / 3.5). Launch-shape policies size grids against it.
    fn multiprocessor_count(&self) -> u32;

    /// Allocates and populates a read-only device-accessible weight tensor (`alloc_weight_slice`
    /// on a HIP coarse-grained arena when active; `alloc_device` + `copy_host_to_device`
    /// otherwise).
    fn upload_readonly_weight(&mut self, bytes: &[u8]) -> Result<DevicePtr, BackendError>;
}

/// Borrowed multi-column IQ4_XS x Q8_K row-slice matmul job.
#[derive(Debug)]
pub struct RowSliceJob<'a> {
    pub shape: MatrixShape,
    pub rows: RowRange,
    pub columns: ColumnBatch,
    /// Weight super-blocks covering `rows` (`rows.len() * shape.super_blocks_per_row()`).
    pub weight_blocks: &'a [Iq4XsBlock],
    /// Column-major Q8_K activations (`columns.get() * shape.super_blocks_per_row()`).
    pub activation_blocks: &'a [Q8KBlock],
}

impl RowSliceJob<'_> {
    /// Required output element count (`columns * rows.len()`).
    #[must_use]
    pub const fn output_len(&self) -> usize {
        self.columns.get() * self.rows.len()
    }

    /// Validates weight and activation slice lengths against the job geometry.
    pub fn validate(&self) -> Result<(), BackendError> {
        let sb_per_row = self.shape.super_blocks_per_row();
        let expected_weights = self.rows.len() * sb_per_row;
        if self.weight_blocks.len() != expected_weights {
            return Err(BackendError::WeightSliceLengthMismatch {
                expected: expected_weights,
                actual: self.weight_blocks.len(),
            });
        }
        let expected_acts = self.columns.get() * sb_per_row;
        if self.activation_blocks.len() != expected_acts {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: expected_acts,
                actual: self.activation_blocks.len(),
            });
        }
        Ok(())
    }

    /// Evaluates the authoritative decode-once K-column IQ4_XS x Q8_K reference into `output`.
    pub fn eval_reference(&self, output: &mut [f32]) -> Result<(), BackendError> {
        self.validate()?;
        let out_len = self.output_len();
        if output.len() != out_len {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: out_len,
                actual: output.len(),
            });
        }
        let sb_per_row = self.shape.super_blocks_per_row();
        let row_count = self.rows.len();
        let k = self.columns.get();
        for local_row in 0..row_count {
            let w_start = local_row * sb_per_row;
            let w_row = &self.weight_blocks[w_start..w_start + sb_per_row];
            for col in 0..k {
                let a_start = col * sb_per_row;
                let a_col = &self.activation_blocks[a_start..a_start + sb_per_row];
                output[col * row_count + local_row] = vec_dot_iq4_xs_q8_k(w_row, a_col)?;
            }
        }
        Ok(())
    }
}

/// Backend capable of executing row-sliced K-column quantized matrix multiplications.
///
/// Async-capable backends (FPGA ring, CUDA stream) overlap work between `submit_row_slice`
/// and `finish_row_slice` while host CPU threads compute the complementary row range.
pub trait RowSliceBackend {
    /// Opaque handle returned by `submit_row_slice` and consumed by `finish_row_slice`.
    type Pending;

    /// Returns static capabilities of this backend.
    fn capabilities(&self) -> &DeviceCapabilities;

    /// Submits a row-slice matmul job without allocating on the hot path.
    fn submit_row_slice(&mut self, job: &RowSliceJob<'_>) -> Result<Self::Pending, BackendError>;

    /// Completes a previously submitted job, writing `columns * rows.len()` outputs
    /// in column-major layout (`output[col * rows.len() + local_row]`).
    fn finish_row_slice(
        &mut self,
        pending: Self::Pending,
        output: &mut [f32],
    ) -> Result<(), BackendError>;
}

/// Backend initialization and execution errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendError {
    InvalidCapability(&'static str),
    WeightSliceLengthMismatch {
        expected: usize,
        actual: usize,
    },
    ActivationSliceLengthMismatch {
        expected: usize,
        actual: usize,
    },
    OutputSliceLengthMismatch {
        expected: usize,
        actual: usize,
    },
    /// A copy range `[offset, offset + len)` fell outside a staging buffer of `buffer_len` bytes.
    BufferBoundsExceeded {
        buffer_len: usize,
        offset: usize,
        len: usize,
    },
    HardwareUnavailable(&'static str),
    /// An OS I/O operation failed while servicing a backend request. `context` names the
    /// operation; `message` is the OS error's own text, kept whole so the real cause reaches
    /// the operator.
    Io {
        context: &'static str,
        message: String,
    },
    /// A device probe answered outside the declared order. `probe` names the probe, and
    /// `expected` and `got` are the 32-bit probe words so the operator sees the numbers.
    ProbeMismatch {
        probe: &'static str,
        expected: u32,
        got: u32,
    },
    /// A backend's device-code compiler rejected a kernel unit. `log` is the compiler's own
    /// diagnostic text, kept whole so the failing line and message reach the operator.
    DeviceCodeCompile {
        unit: String,
        target: String,
        status: String,
        log: String,
    },
    /// The device-code compiler supports no virtual architecture at or below the requested one
    /// (numbers are `major * 10 + minor`, the form compilers list them in). `oldest_supported` is
    /// `None` when the compiler listed no architecture at all.
    UnsupportedComputeArch {
        requested: u32,
        oldest_supported: Option<u32>,
    },
    Quant(QuantError),
}

impl From<QuantError> for BackendError {
    fn from(value: QuantError) -> Self {
        Self::Quant(value)
    }
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCapability(msg) => write!(f, "invalid device capability: {msg}"),
            Self::WeightSliceLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "weight block slice length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::ActivationSliceLengthMismatch { expected, actual } => write!(
                f,
                "activation block slice length mismatch: expected {expected}, got {actual}"
            ),
            Self::OutputSliceLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "output slice length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::BufferBoundsExceeded {
                buffer_len,
                offset,
                len,
            } => write!(
                f,
                "buffer bounds exceeded: copy range [{offset}, {}) outside buffer length {buffer_len}",
                offset.saturating_add(*len),
            ),
            Self::HardwareUnavailable(msg) => write!(f, "hardware backend unavailable: {msg}"),
            Self::Io { context, message } => write!(f, "io error while {context}: {message}"),
            Self::ProbeMismatch {
                probe,
                expected,
                got,
            } => write!(
                f,
                "device probe `{probe}` mismatch: expected {expected:#010x}, got {got:#010x}"
            ),
            Self::DeviceCodeCompile {
                unit,
                target,
                status,
                log,
            } => {
                write!(f, "compiling `{unit}` for {target} failed ({status})")?;
                if log.trim().is_empty() {
                    write!(f, " with an empty compiler log")
                } else {
                    write!(f, ":\n{}", log.trim_end())
                }
            }
            Self::UnsupportedComputeArch {
                requested,
                oldest_supported: Some(oldest),
            } => write!(
                f,
                "compute capability {requested} is older than the oldest architecture the \
                 device-code compiler supports ({oldest})"
            ),
            Self::UnsupportedComputeArch {
                requested,
                oldest_supported: None,
            } => write!(
                f,
                "the device-code compiler lists no supported architecture (requested {requested})"
            ),
            Self::Quant(err) => write!(f, "quantization error: {err}"),
        }
    }
}

impl std::error::Error for BackendError {}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use crate::digest::{FORK_FNV_BASIS, fork_fnv1a64_bytes};

    use super::*;

    fn compile_error(log: &str) -> BackendError {
        BackendError::DeviceCodeCompile {
            unit: "k.cu".to_owned(),
            target: "compute_90".to_owned(),
            status: "NVRTC_ERROR_COMPILATION".to_owned(),
            log: log.to_owned(),
        }
    }

    #[test]
    fn device_code_compile_shows_the_compiler_log() {
        assert_eq!(
            compile_error("k.cu(3): error: x is undefined\n\n").to_string(),
            "compiling `k.cu` for compute_90 failed (NVRTC_ERROR_COMPILATION):\n\
             k.cu(3): error: x is undefined"
        );
    }

    #[test]
    fn device_code_compile_says_when_the_log_is_empty() {
        assert_eq!(
            compile_error(" \n").to_string(),
            "compiling `k.cu` for compute_90 failed (NVRTC_ERROR_COMPILATION) with an empty \
             compiler log"
        );
    }

    #[test]
    fn unsupported_arch_names_the_oldest_supported_one() {
        let older = BackendError::UnsupportedComputeArch {
            requested: 70,
            oldest_supported: Some(75),
        };
        assert!(older.to_string().contains("(75)"));
        let none = BackendError::UnsupportedComputeArch {
            requested: 90,
            oldest_supported: None,
        };
        assert!(none.to_string().contains("lists no supported architecture"));
    }

    #[test]
    fn capabilities_advertise_quants_and_reject_empty_or_duplicate_lists()
    -> Result<(), BackendError> {
        for topology in [
            MemoryTopology::Discrete,
            MemoryTopology::UnifiedFlat,
            MemoryTopology::UnifiedWithCarveOut,
            MemoryTopology::TwoTierNuma,
        ] {
            let caps = DeviceCapabilities::new(
                DeviceKind::Cuda,
                "Unified GGUF Device",
                topology,
                16 * 1024 * 1024 * 1024,
                200.0,
                64 * 1024,
                Vec::new(),
                vec![QuantType::Q4K, QuantType::Iq2Xs],
            )?;
            assert_eq!(caps.memory_topology(), topology);
            assert!(caps.supported_formats().is_empty());
            assert!(caps.supports_quant(QuantType::Q4K));
            assert!(caps.supports_quant(QuantType::Iq2Xs));
            assert!(!caps.supports_quant(QuantType::Q8_0));
        }

        // Empty formats AND empty quants rejected.
        assert!(
            DeviceCapabilities::new(
                DeviceKind::Cpu,
                "bad",
                MemoryTopology::UnifiedFlat,
                1024,
                10.0,
                0,
                Vec::new(),
                Vec::new()
            )
            .is_err()
        );
        // Duplicate format or quant rejected.
        assert!(
            DeviceCapabilities::new(
                DeviceKind::Cpu,
                "dup-fmt",
                MemoryTopology::UnifiedFlat,
                1024,
                10.0,
                0,
                vec![WeightFormat::CpuTiledIq4Xs, WeightFormat::CpuTiledIq4Xs],
                Vec::new(),
            )
            .is_err()
        );
        assert!(
            DeviceCapabilities::new(
                DeviceKind::Cpu,
                "dup-qt",
                MemoryTopology::UnifiedFlat,
                1024,
                10.0,
                0,
                Vec::new(),
                vec![QuantType::Q4K, QuantType::Q4K],
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn device_traits_compose_end_to_end_without_unsafe() -> Result<(), BackendError> {
        #[derive(Debug)]
        struct SyntheticTarget;
        impl DeviceTarget for SyntheticTarget {
            fn id(&self) -> &str {
                "synthetic_32"
            }
            fn lane_width(&self) -> u32 {
                32
            }
            fn shared_bytes(&self) -> usize {
                65_536
            }
            fn unified_memory(&self) -> bool {
                true
            }
        }

        const UNIT: KernelUnit = match KernelUnit::new("fill.cu", "extern \"C\" void fill_seq() {}")
        {
            Ok(unit) => unit,
            Err(_) => panic!("valid synthetic kernel unit"),
        };
        const ENTRIES: [&CStr; 1] = [c"fill_seq"];

        #[derive(Debug)]
        struct SyntheticBundle;
        impl KernelBundle for SyntheticBundle {
            fn units(&self) -> &[KernelUnit] {
                core::slice::from_ref(&UNIT)
            }
            fn entry_points(&self) -> &[&'static CStr] {
                &ENTRIES
            }
            fn prelude(&self, target: &dyn DeviceTarget) -> &str {
                if target.lane_width() == 32 {
                    "#define FWE_WARP 32\n"
                } else {
                    ""
                }
            }
        }

        #[derive(Debug)]
        struct SyntheticCompiler;
        impl DeviceCodeCompiler for SyntheticCompiler {
            fn targets(&self) -> Result<Vec<String>, BackendError> {
                Ok(vec!["synthetic_32".to_owned()])
            }
            fn compile(
                &self,
                unit: &KernelUnit,
                target: &str,
                opts: &CompileOptions,
            ) -> Result<CompiledModule, BackendError> {
                if target != "synthetic_32" {
                    return Err(BackendError::DeviceCodeCompile {
                        unit: unit.name().to_owned(),
                        target: target.to_owned(),
                        status: "UNSUPPORTED_TARGET".to_owned(),
                        log: "unknown target".to_owned(),
                    });
                }
                let mut text = String::from(opts.prelude());
                text.push_str(unit.source());
                CompiledModule::new(unit.name(), target, text.into_bytes())
            }
        }

        #[derive(Debug)]
        struct SyntheticDevice {
            next_addr: u64,
            dev_mem: HashMap<u64, Vec<u8>>,
            host_mem: HashMap<u64, (HostBuffer, Vec<u8>)>,
            reg_mem: HashMap<u64, SharedHostRegion>,
            modules: Vec<String>,
            fns: Vec<(usize, String)>,
            caps: DeviceCapabilities,
        }

        impl DeviceAllocator for SyntheticDevice {
            fn alloc_device(&mut self, bytes: usize) -> Result<DevicePtr, BackendError> {
                self.next_addr += 0x10000;
                let ptr = DevicePtr::new(self.next_addr, bytes)?;
                self.dev_mem.insert(ptr.raw(), vec![0u8; bytes]);
                Ok(ptr)
            }

            fn alloc_host(
                &mut self,
                bytes: usize,
                kind: HostKind,
            ) -> Result<HostBuffer, BackendError> {
                self.next_addr += 0x10000;
                let id = self.next_addr;
                let mapped = (kind == HostKind::Mapped)
                    .then(|| DevicePtr::new(id, bytes))
                    .transpose()?;
                let buf = HostBuffer::new(id, kind, bytes, mapped)?;
                self.host_mem.insert(id, (buf, vec![0u8; bytes]));
                Ok(buf)
            }

            fn register_host(
                &mut self,
                region: SharedHostRegion,
            ) -> Result<DevicePtr, BackendError> {
                let len = region.byte_len();
                self.next_addr += 0x10000;
                let ptr = DevicePtr::new_read_only(self.next_addr, len)?;
                self.reg_mem.insert(ptr.raw(), region);
                Ok(ptr)
            }

            fn host_slice(&self, buf: HostBuffer) -> Result<&[u8], BackendError> {
                let (recorded, bytes) = self
                    .host_mem
                    .get(&buf.id())
                    .ok_or(BackendError::InvalidCapability("unknown host buffer"))?;
                if *recorded != buf {
                    return Err(BackendError::InvalidCapability("mismatched host buffer"));
                }
                Ok(bytes.as_slice())
            }

            fn host_slice_mut(&mut self, buf: HostBuffer) -> Result<&mut [u8], BackendError> {
                let (recorded, bytes) = self
                    .host_mem
                    .get_mut(&buf.id())
                    .ok_or(BackendError::InvalidCapability("unknown host buffer"))?;
                if *recorded != buf {
                    return Err(BackendError::InvalidCapability("mismatched host buffer"));
                }
                Ok(bytes.as_mut_slice())
            }

            fn free_device(&mut self, ptr: DevicePtr) -> Result<(), BackendError> {
                self.dev_mem
                    .remove(&ptr.raw())
                    .map(|_| ())
                    .ok_or(BackendError::InvalidCapability("unknown device pointer"))
            }

            fn free_host(&mut self, buf: HostBuffer) -> Result<(), BackendError> {
                self.host_mem
                    .remove(&buf.id())
                    .map(|_| ())
                    .ok_or(BackendError::InvalidCapability("unknown host buffer"))
            }

            fn unregister_host(&mut self, ptr: DevicePtr) -> Result<(), BackendError> {
                self.reg_mem
                    .remove(&ptr.raw())
                    .map(|_| ())
                    .ok_or(BackendError::InvalidCapability("unknown registered region"))
            }
        }

        impl Launch for SyntheticDevice {
            fn load_module(
                &mut self,
                module: &CompiledModule,
            ) -> Result<ModuleHandle, BackendError> {
                let idx = self.modules.len();
                self.modules
                    .push(String::from_utf8_lossy(module.as_bytes()).into_owned());
                Ok(ModuleHandle::new(idx))
            }

            fn function(
                &mut self,
                module: ModuleHandle,
                name: &CStr,
            ) -> Result<FnHandle, BackendError> {
                let src = self
                    .modules
                    .get(module.index())
                    .ok_or(BackendError::InvalidCapability("invalid module handle"))?;
                let sym = name.to_string_lossy().into_owned();
                if !src.contains(&sym) {
                    return Err(BackendError::HardwareUnavailable("symbol not found"));
                }
                let idx = self.fns.len();
                self.fns.push((module.index(), sym));
                Ok(FnHandle::new(idx))
            }

            fn launch(
                &mut self,
                func: FnHandle,
                grid: [u32; 3],
                block: [u32; 3],
                _shared_bytes: u32,
                args: &[KernelArg],
                stream: StreamHandle,
            ) -> Result<(), BackendError> {
                if func.index() >= self.fns.len()
                    || stream != StreamHandle::DEFAULT
                    || grid.contains(&0)
                    || block.contains(&0)
                {
                    return Err(BackendError::InvalidCapability("invalid launch parameters"));
                }
                if let [KernelArg::DevPtr(dst), KernelArg::U32(seed)] = args {
                    let mem = self
                        .dev_mem
                        .get_mut(&dst.raw())
                        .ok_or(BackendError::InvalidCapability("untracked dst pointer"))?;
                    for (i, b) in mem.iter_mut().enumerate() {
                        *b = (seed.wrapping_add(i as u32) & 0xff) as u8;
                    }
                }
                Ok(())
            }

            fn synchronize(&self, stream: StreamHandle) -> Result<(), BackendError> {
                if stream != StreamHandle::DEFAULT {
                    return Err(BackendError::InvalidCapability("unknown stream"));
                }
                Ok(())
            }
        }

        impl DigestHook for SyntheticDevice {
            fn readback_digest(&self, ptr: DevicePtr, bytes: usize) -> Result<u64, BackendError> {
                if bytes > ptr.byte_len() {
                    return Err(BackendError::BufferBoundsExceeded {
                        buffer_len: ptr.byte_len(),
                        offset: 0,
                        len: bytes,
                    });
                }
                if let Some(mem) = self.dev_mem.get(&ptr.raw()) {
                    return Ok(fork_fnv1a64_bytes(&mem[..bytes]));
                }
                if let Some(reg) = self.reg_mem.get(&ptr.raw()) {
                    return Ok(fork_fnv1a64_bytes(&reg.as_bytes()[..bytes]));
                }
                Err(BackendError::InvalidCapability(
                    "unknown pointer for readback",
                ))
            }
        }

        impl DeviceTransfer for SyntheticDevice {
            fn copy_host_to_device(
                &mut self,
                dst: DevicePtr,
                src: &[u8],
            ) -> Result<(), BackendError> {
                if dst.is_read_only() {
                    return Err(BackendError::InvalidCapability(
                        "cannot write to read-only DevicePtr",
                    ));
                }
                if src.len() > dst.byte_len() {
                    return Err(BackendError::BufferBoundsExceeded {
                        buffer_len: dst.byte_len(),
                        offset: 0,
                        len: src.len(),
                    });
                }
                let mem = self
                    .dev_mem
                    .get_mut(&dst.raw())
                    .ok_or(BackendError::InvalidCapability("unknown device pointer"))?;
                mem[..src.len()].copy_from_slice(src);
                Ok(())
            }

            fn copy_device_to_host(
                &self,
                src: DevicePtr,
                dst: &mut [u8],
            ) -> Result<(), BackendError> {
                if dst.len() > src.byte_len() {
                    return Err(BackendError::BufferBoundsExceeded {
                        buffer_len: src.byte_len(),
                        offset: 0,
                        len: dst.len(),
                    });
                }
                if let Some(mem) = self.dev_mem.get(&src.raw()) {
                    dst.copy_from_slice(&mem[..dst.len()]);
                    return Ok(());
                }
                if let Some(reg) = self.reg_mem.get(&src.raw()) {
                    dst.copy_from_slice(&reg.as_bytes()[..dst.len()]);
                    return Ok(());
                }
                Err(BackendError::InvalidCapability("unknown device pointer"))
            }

            fn copy_device_to_device(
                &mut self,
                dst: DevicePtr,
                src: DevicePtr,
                bytes: usize,
                stream: StreamHandle,
            ) -> Result<(), BackendError> {
                if stream != StreamHandle::DEFAULT {
                    return Err(BackendError::InvalidCapability("unknown stream"));
                }
                if dst.is_read_only() {
                    return Err(BackendError::InvalidCapability(
                        "cannot copy into read-only DevicePtr",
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
                let src_end = src.raw().saturating_add(bytes as u64);
                let dst_end = dst.raw().saturating_add(bytes as u64);
                if bytes > 0 && src.raw() < dst_end && dst.raw() < src_end {
                    return Err(BackendError::InvalidCapability(
                        "overlapping device-to-device copy",
                    ));
                }
                let mut tmp = vec![0u8; bytes];
                self.copy_device_to_host(src, &mut tmp)?;
                self.copy_host_to_device(dst, &tmp)
            }

            fn zero_device(
                &mut self,
                dst: DevicePtr,
                stream: StreamHandle,
            ) -> Result<(), BackendError> {
                if stream != StreamHandle::DEFAULT {
                    return Err(BackendError::InvalidCapability("unknown stream"));
                }
                if dst.is_read_only() {
                    return Err(BackendError::InvalidCapability(
                        "cannot zero read-only DevicePtr",
                    ));
                }
                let mem = self
                    .dev_mem
                    .get_mut(&dst.raw())
                    .ok_or(BackendError::InvalidCapability("unknown device pointer"))?;
                mem[..dst.byte_len()].fill(0);
                Ok(())
            }
        }

        impl GpuDeviceBackend for SyntheticDevice {
            fn target(&self) -> &dyn DeviceTarget {
                const TARGET: SyntheticTarget = SyntheticTarget;
                &TARGET
            }

            fn capabilities(&self) -> &DeviceCapabilities {
                &self.caps
            }

            fn compiler(&self) -> &dyn DeviceCodeCompiler {
                const COMPILER: SyntheticCompiler = SyntheticCompiler;
                &COMPILER
            }

            fn kernel_prelude(&self) -> &'static str {
                "#define FWE_WARP 32\n"
            }

            fn multiprocessor_count(&self) -> u32 {
                1
            }

            fn upload_readonly_weight(&mut self, bytes: &[u8]) -> Result<DevicePtr, BackendError> {
                let ptr = self.alloc_device(bytes.len())?;
                self.copy_host_to_device(ptr, bytes)?;
                DevicePtr::new_read_only(ptr.raw(), ptr.byte_len())
            }
        }

        assert!(KernelUnit::new("", "void f() {}").is_err());
        assert!(KernelUnit::new("   ", "void f() {}").is_err());
        assert!(KernelUnit::new("k.cu", "  \n\t ").is_err());
        assert!(DevicePtr::new(0, 16).is_err());
        assert!(DevicePtr::new(0x1000, 0).is_err());
        let sample_ptr = DevicePtr::new(0x1000, 16)?;
        assert!(!sample_ptr.is_read_only());
        assert!(HostBuffer::new(1, HostKind::Mapped, 16, None).is_err());
        assert!(HostBuffer::new(1, HostKind::Pinned, 16, Some(sample_ptr)).is_err());

        let target = SyntheticTarget;
        let bundle = SyntheticBundle;
        let compiler = SyntheticCompiler;
        assert_eq!(compiler.targets()?, vec!["synthetic_32"]);
        let opts = CompileOptions::engine().with_prelude(bundle.prelude(&target));
        assert!(!opts.fast_math());
        assert!(opts.fp_contract());
        assert!(opts.clone().with_fast_math().fast_math());
        assert!(opts.clone().with_fast_math().fp_contract());
        let ieee_opts = CompileOptions::ieee_lane32();
        assert!(!ieee_opts.fast_math());
        assert!(!ieee_opts.fp_contract());
        assert!(ieee_opts.clone().with_fp_contract(true).fp_contract());
        assert!(ieee_opts.with_fast_math().fp_contract());
        let compiled = compiler.compile(&bundle.units()[0], target.id(), &opts)?;

        let mut dev = SyntheticDevice {
            next_addr: 0,
            dev_mem: HashMap::new(),
            host_mem: HashMap::new(),
            reg_mem: HashMap::new(),
            modules: Vec::new(),
            fns: Vec::new(),
            caps: DeviceCapabilities::new(
                DeviceKind::Cuda,
                "Synthetic",
                MemoryTopology::UnifiedFlat,
                1024 * 1024,
                100.0,
                65_536,
                Vec::new(),
                vec![QuantType::Q8_0],
            )?,
        };
        let m = dev.load_module(&compiled)?;
        let f = dev.function(m, bundle.entry_points()[0])?;
        let dptr = dev.alloc_device(32)?;
        let sub = dptr.slice(8, 16)?;
        assert_eq!(sub.raw(), dptr.raw() + 8);
        assert_eq!(sub.byte_len(), 16);

        let dptr2 = dev.alloc_device(32)?;
        dev.copy_host_to_device(dptr2, &[0xAB; 32])?;
        let mut rb = [0u8; 32];
        dev.copy_device_to_host(dptr2, &mut rb)?;
        assert_eq!(rb, [0xAB; 32]);
        dev.copy_device_to_device(dptr, dptr2, 32, StreamHandle::DEFAULT)?;
        dev.copy_device_to_host(dptr, &mut rb)?;
        assert_eq!(rb, [0xAB; 32]);
        assert!(
            dev.copy_device_to_device(dptr, dptr, 16, StreamHandle::DEFAULT)
                .is_err()
        );
        dev.zero_device(dptr2, StreamHandle::DEFAULT)?;
        dev.copy_device_to_host(dptr2, &mut rb)?;
        assert_eq!(rb, [0u8; 32]);
        let ro_w = dev.upload_readonly_weight(&[1, 2, 3, 4])?;
        assert!(ro_w.is_read_only());
        assert!(dev.copy_host_to_device(ro_w, &[5, 6, 7, 8]).is_err());
        assert!(dev.zero_device(ro_w, StreamHandle::DEFAULT).is_err());
        assert_eq!(dev.target().id(), "synthetic_32");
        assert_eq!(dev.capabilities().name(), "Synthetic");
        assert_eq!(dev.kernel_prelude(), "#define FWE_WARP 32\n");
        dev.free_device(dptr2)?;

        dev.launch(
            f,
            [1, 1, 1],
            [32, 1, 1],
            0,
            &[KernelArg::DevPtr(dptr), KernelArg::U32(7)],
            StreamHandle::DEFAULT,
        )?;
        dev.synchronize(StreamHandle::DEFAULT)?;
        let expected: Vec<u8> = (0..32u32).map(|i| ((7 + i) & 0xff) as u8).collect();
        assert_eq!(dev.readback_digest(dptr, 0)?, FORK_FNV_BASIS);
        assert_eq!(
            dev.readback_digest(dptr, 32)?,
            fork_fnv1a64_bytes(&expected)
        );
        assert!(dev.readback_digest(dptr, 33).is_err());

        let h_pinned = dev.alloc_host(64, HostKind::Pinned)?;
        dev.host_slice_mut(h_pinned)?[..4].copy_from_slice(&[1, 2, 3, 4]);
        assert_eq!(&dev.host_slice(h_pinned)?[..4], &[1, 2, 3, 4]);
        let h_mapped = dev.alloc_host(64, HostKind::Mapped)?;
        assert!(h_mapped.mapped_device_ptr().is_some());
        dev.free_host(h_pinned)?;
        assert!(dev.free_host(h_pinned).is_err());
        assert!(dev.host_slice(h_pinned).is_err());
        dev.free_host(h_mapped)?;

        assert!(SharedHostRegion::new(Vec::<u8>::new()).is_err());
        let raw_arc: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(vec![0x5au8; 48]);
        let backing = SharedHostRegion::from_arc(Arc::clone(&raw_arc))?;
        assert_eq!(Arc::strong_count(&raw_arc), 2);
        let reg_ptr = dev.register_host(backing)?;
        assert!(reg_ptr.is_read_only());
        assert!(reg_ptr.slice(8, 16)?.is_read_only());
        assert_eq!(Arc::strong_count(&raw_arc), 2);
        assert_eq!(
            dev.readback_digest(reg_ptr, 48)?,
            fork_fnv1a64_bytes(&[0x5au8; 48])
        );
        dev.unregister_host(reg_ptr)?;
        assert_eq!(Arc::strong_count(&raw_arc), 1);
        assert!(dev.unregister_host(reg_ptr).is_err());

        dev.free_device(dptr)?;
        assert!(dev.free_device(dptr).is_err());
        Ok(())
    }
}
