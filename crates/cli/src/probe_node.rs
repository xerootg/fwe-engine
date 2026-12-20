//! `fwe probe-node`: single-line JSON node capability and memory bandwidth probe.
//!
//! Discovers host CPU architecture, `/proc/meminfo` system memory, virtual memory page size, and
//! accelerator topology across Linux `amdgpu`, Intel `xe`, and NVIDIA drivers (from sysfs, NVML /
//! `nvidia-smi`, and live CUDA or HIP runtimes when compiled in), validates capabilities through
//! [`fwe_core::backend::DeviceCapabilities`], and emits one structured JSON line on stdout.

#![forbid(unsafe_code)]

use std::env;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use fwe_backend_cpu::{CpuBackend, DEFAULT_CPU_THREADS};
use fwe_backend_cuda::{CUDA_SUPPORTED_QUANTS, REFERENCE_ORDER as CUDA_REFERENCE_ORDER};
use fwe_backend_hip::hiprtc::GfxArch;
use fwe_backend_hip::{HIP_SUPPORTED_QUANTS, REFERENCE_ORDER as HIP_REFERENCE_ORDER};
use fwe_core::backend::{
    BackendError, DeviceCapabilities, MemoryTopology, RowSliceBackend, RowSliceJob,
};
#[cfg(any(test, all(target_os = "linux", any(feature = "cuda", feature = "hip"))))]
use fwe_core::backend::{
    CompileOptions, DeviceAllocator, DeviceCodeCompiler, DeviceTarget, FnHandle, KernelArg,
    KernelUnit, Launch, StreamHandle,
};
use fwe_core::ggml_quant::QuantType;
use fwe_core::quant::{Iq4XsBlock, Q8KBlock, QK_K};
use fwe_core::reference_order::ReferenceOrder;
use fwe_core::tensor::{ColumnBatch, DeviceKind, MatrixShape, RowRange, WeightFormat};
use fwe_formats::io::read_bounded;
use serde::{Deserialize, Serialize};

const USAGE: &str = "usage: fwe probe-node [--sysfs-root <dir>] [--proc-meminfo <path>] [--bench-mib <1..4096>] [--no-bench]";

const DEFAULT_SYSFS_ROOT: &str = "/sys";
const DEFAULT_PROC_MEMINFO: &str = "/proc/meminfo";
const DEFAULT_PROC_SMAPS: &str = "/proc/self/smaps";
const ENV_SYSFS_ROOT: &str = "FWE_PROBE_SYSFS_ROOT";

const DEFAULT_BENCH_MIB: u64 = 1024;
const MAX_BENCH_MIB: u64 = 4096;
const MIB: u64 = 1024 * 1024;

const MAX_SYSFS_TEXT_BYTES: u64 = 64 * 1024;
const MAX_MEMINFO_BYTES: u64 = 256 * 1024;
const MAX_SMAPS_PREFIX_BYTES: u64 = 8 * 1024;

const DEFAULT_AMD_LDS_BYTES: u64 = 64 * 1024;
const DEFAULT_INTEL_SLM_BYTES: u64 = 128 * 1024;
const DEFAULT_NVIDIA_SMEM_BYTES: u64 = 48 * 1024;
const DEFAULT_CPU_CACHE_BYTES: usize = 16 * 1024 * 1024;

#[cfg(any(test, all(target_os = "linux", any(feature = "cuda", feature = "hip"))))]
const STREAM_READ_KERNEL_SOURCE: &str = r#"
extern "C" __global__ void fwe_probe_stream_read(
    const uint4* __restrict__ src,
    unsigned long long n_vec,
    unsigned int* __restrict__ sink
) {
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    unsigned long long stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    unsigned int acc = 0u;
    for (unsigned long long i = idx; i < n_vec; i += stride) {
        uint4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    sink[idx] = acc;
}
"#;

/// Probed host CPU architecture identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProbeArch {
    Amd64,
    Arm64,
}

impl ProbeArch {
    /// Detects the compiled host CPU architecture.
    pub fn detect_host() -> Result<Self, ProbeError> {
        match env::consts::ARCH {
            "x86_64" => Ok(Self::Amd64),
            "aarch64" => Ok(Self::Arm64),
            other => Err(ProbeError::UnsupportedArch(other.to_owned())),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Amd64 => "amd64",
            Self::Arm64 => "arm64",
        }
    }
}

/// Accelerator hardware vendor identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProbeVendor {
    Amd,
    Intel,
    Nvidia,
}

impl ProbeVendor {
    #[must_use]
    pub const fn expected_pci_vendor(self) -> &'static str {
        match self {
            Self::Amd => "1002",
            Self::Intel => "8086",
            Self::Nvidia => "10de",
        }
    }

    #[must_use]
    const fn discovery_rank(self) -> u8 {
        match self {
            Self::Nvidia => 0,
            Self::Amd => 1,
            Self::Intel => 2,
        }
    }
}

/// Kernel GPU driver identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProbeDriver {
    Amdgpu,
    Xe,
    Nvidia,
}

/// Wire representation of [`MemoryTopology`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryTopologyWire {
    Discrete,
    UnifiedFlat,
    UnifiedWithCarveOut,
    TwoTierNuma,
}

impl From<MemoryTopology> for MemoryTopologyWire {
    fn from(value: MemoryTopology) -> Self {
        match value {
            MemoryTopology::Discrete => Self::Discrete,
            MemoryTopology::UnifiedFlat => Self::UnifiedFlat,
            MemoryTopology::UnifiedWithCarveOut => Self::UnifiedWithCarveOut,
            MemoryTopology::TwoTierNuma => Self::TwoTierNuma,
        }
    }
}

impl From<MemoryTopologyWire> for MemoryTopology {
    fn from(value: MemoryTopologyWire) -> Self {
        match value {
            MemoryTopologyWire::Discrete => Self::Discrete,
            MemoryTopologyWire::UnifiedFlat => Self::UnifiedFlat,
            MemoryTopologyWire::UnifiedWithCarveOut => Self::UnifiedWithCarveOut,
            MemoryTopologyWire::TwoTierNuma => Self::TwoTierNuma,
        }
    }
}

/// Wire representation of [`WeightFormat`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightFormatWire {
    CpuTiledIq4Xs,
    GpuWarpIq4Xs,
    FpgaBurstIq4Xs,
    FpgaCptcTrellis,
}

impl From<WeightFormat> for WeightFormatWire {
    fn from(value: WeightFormat) -> Self {
        match value {
            WeightFormat::CpuTiledIq4Xs => Self::CpuTiledIq4Xs,
            WeightFormat::GpuWarpIq4Xs => Self::GpuWarpIq4Xs,
            WeightFormat::FpgaBurstIq4Xs => Self::FpgaBurstIq4Xs,
            WeightFormat::FpgaCptcTrellis => Self::FpgaCptcTrellis,
        }
    }
}

impl From<WeightFormatWire> for WeightFormat {
    fn from(value: WeightFormatWire) -> Self {
        match value {
            WeightFormatWire::CpuTiledIq4Xs => Self::CpuTiledIq4Xs,
            WeightFormatWire::GpuWarpIq4Xs => Self::GpuWarpIq4Xs,
            WeightFormatWire::FpgaBurstIq4Xs => Self::FpgaBurstIq4Xs,
            WeightFormatWire::FpgaCptcTrellis => Self::FpgaCptcTrellis,
        }
    }
}

/// Wire representation of [`QuantType`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantTypeWire {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq2Xs,
    Iq3Xxs,
    Iq3S,
    Iq4Nl,
    Iq4Xs,
}

impl From<QuantType> for QuantTypeWire {
    fn from(value: QuantType) -> Self {
        match value {
            QuantType::F32 => Self::F32,
            QuantType::F16 => Self::F16,
            QuantType::Bf16 => Self::Bf16,
            QuantType::Q8_0 => Self::Q8_0,
            QuantType::Q2K => Self::Q2K,
            QuantType::Q3K => Self::Q3K,
            QuantType::Q4K => Self::Q4K,
            QuantType::Q5K => Self::Q5K,
            QuantType::Q6K => Self::Q6K,
            QuantType::Iq2Xs => Self::Iq2Xs,
            QuantType::Iq3Xxs => Self::Iq3Xxs,
            QuantType::Iq3S => Self::Iq3S,
            QuantType::Iq4Nl => Self::Iq4Nl,
            QuantType::Iq4Xs => Self::Iq4Xs,
        }
    }
}

impl From<QuantTypeWire> for QuantType {
    fn from(value: QuantTypeWire) -> Self {
        match value {
            QuantTypeWire::F32 => Self::F32,
            QuantTypeWire::F16 => Self::F16,
            QuantTypeWire::Bf16 => Self::Bf16,
            QuantTypeWire::Q8_0 => Self::Q8_0,
            QuantTypeWire::Q2K => Self::Q2K,
            QuantTypeWire::Q3K => Self::Q3K,
            QuantTypeWire::Q4K => Self::Q4K,
            QuantTypeWire::Q5K => Self::Q5K,
            QuantTypeWire::Q6K => Self::Q6K,
            QuantTypeWire::Iq2Xs => Self::Iq2Xs,
            QuantTypeWire::Iq3Xxs => Self::Iq3Xxs,
            QuantTypeWire::Iq3S => Self::Iq3S,
            QuantTypeWire::Iq4Nl => Self::Iq4Nl,
            QuantTypeWire::Iq4Xs => Self::Iq4Xs,
        }
    }
}

/// Errors returned while discovering, validating, or serializing node probe capabilities.
#[derive(Debug)]
pub enum ProbeError {
    CliUsage(String),
    UnsupportedArch(String),
    Io { path: PathBuf, detail: String },
    InvalidPageSize(u64),
    InvalidMeminfo(String),
    InvalidPciId(String),
    InvalidSysfs(String),
    NoSupportedAccelerator { sysfs_root: PathBuf },
    InvalidReport(String),
    Backend(BackendError),
    Json(serde_json::Error),
}

impl fmt::Display for ProbeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CliUsage(msg) => write!(f, "{msg}"),
            Self::UnsupportedArch(arch) => {
                write!(
                    f,
                    "unsupported CPU architecture `{arch}` (expected x86_64 or aarch64)"
                )
            }
            Self::Io { path, detail } => write!(f, "failed reading `{}`: {detail}", path.display()),
            Self::InvalidPageSize(bytes) => {
                write!(
                    f,
                    "invalid page_size_bytes {bytes} (expected power of two >= 4096)"
                )
            }
            Self::InvalidMeminfo(msg) => write!(f, "invalid /proc/meminfo: {msg}"),
            Self::InvalidPciId(raw) => write!(f, "invalid PCI identifier `{raw}`"),
            Self::InvalidSysfs(msg) => write!(f, "invalid accelerator sysfs layout: {msg}"),
            Self::NoSupportedAccelerator { sysfs_root } => write!(
                f,
                "no `amdgpu`, `xe`, or `nvidia` accelerator discovered under `{}`",
                sysfs_root.display()
            ),
            Self::InvalidReport(msg) => write!(f, "invalid node probe report: {msg}"),
            Self::Backend(err) => write!(f, "backend error: {err}"),
            Self::Json(err) => write!(f, "JSON error: {err}"),
        }
    }
}

impl std::error::Error for ProbeError {}

impl From<BackendError> for ProbeError {
    fn from(value: BackendError) -> Self {
        Self::Backend(value)
    }
}

impl From<serde_json::Error> for ProbeError {
    fn from(value: serde_json::Error) -> Self {
        Self::Json(value)
    }
}

/// Structured one-line JSON report emitted by `fwe probe-node`.
///
/// Mirrors [`DeviceCapabilities`] (`device_name`, `memory_topology`, `memory_bytes`,
/// `gpu_bandwidth_gbps`, `on_chip_sram_bytes`, `supported_formats`, `supported_quants`) alongside
/// host architecture, PCI identity, driver memory pools, OS page size, and canonical
/// [`ReferenceOrder`] identifier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeProbeReport {
    pub arch: ProbeArch,
    pub vendor: ProbeVendor,
    pub driver: ProbeDriver,
    pub pci_id: String,
    pub device_name: String,
    pub order_id: String,
    pub memory_topology: MemoryTopologyWire,
    pub memory_bytes: u64,
    pub system_memory_bytes: u64,
    #[serde(default)]
    pub vram_bytes: Option<u64>,
    #[serde(default)]
    pub gtt_bytes: Option<u64>,
    pub page_size_bytes: u64,
    #[serde(default)]
    pub gpu_bandwidth_gbps: Option<f64>,
    #[serde(default)]
    pub cpu_bandwidth_gbps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_chip_sram_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub supported_formats: Vec<WeightFormatWire>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub supported_quants: Vec<QuantTypeWire>,
    #[serde(default)]
    pub measured_at: Option<String>,
}

/// Host topology facts paired with a [`DeviceCapabilities`] when constructing a [`NodeProbeReport`].
#[derive(Debug, Clone)]
pub struct HostProbeContext {
    pub arch: ProbeArch,
    pub driver: ProbeDriver,
    pub pci_id: String,
    pub order: ReferenceOrder,
    pub system_memory_bytes: u64,
    pub vram_bytes: Option<u64>,
    pub gtt_bytes: Option<u64>,
    pub page_size_bytes: u64,
    pub cpu_capabilities: Option<DeviceCapabilities>,
    pub measured_at: Option<String>,
}

impl NodeProbeReport {
    /// Builds a validated [`NodeProbeReport`] directly from an accelerator [`DeviceCapabilities`]
    /// and [`HostProbeContext`].
    pub fn from_device_capabilities(
        caps: &DeviceCapabilities,
        host: HostProbeContext,
    ) -> Result<Self, ProbeError> {
        let vendor = match (caps.device(), host.driver) {
            (DeviceKind::Cuda, ProbeDriver::Nvidia) => ProbeVendor::Nvidia,
            (DeviceKind::Hip, ProbeDriver::Amdgpu) => ProbeVendor::Amd,
            (other, drv) => {
                return Err(ProbeError::InvalidReport(format!(
                    "DeviceKind {other:?} is incompatible with probe driver {drv:?}"
                )));
            }
        };
        let cpu_bandwidth_gbps = match host.cpu_capabilities.as_ref() {
            Some(cpu_caps) => {
                if cpu_caps.device() != DeviceKind::Cpu {
                    return Err(ProbeError::InvalidReport(
                        "host cpu_capabilities must have DeviceKind::Cpu".to_owned(),
                    ));
                }
                Some(cpu_caps.sustained_bandwidth_gbps())
            }
            None => None,
        };
        let sram_u64 = u64::try_from(caps.on_chip_sram_bytes())
            .map_err(|_| ProbeError::InvalidReport("on_chip_sram_bytes overflow".to_owned()))?;
        let report = Self {
            arch: host.arch,
            vendor,
            driver: host.driver,
            pci_id: host.pci_id,
            device_name: caps.name().to_owned(),
            order_id: host.order.order_id().to_owned(),
            memory_topology: caps.memory_topology().into(),
            memory_bytes: caps.memory_bytes(),
            system_memory_bytes: host.system_memory_bytes,
            vram_bytes: host.vram_bytes,
            gtt_bytes: host.gtt_bytes,
            page_size_bytes: host.page_size_bytes,
            gpu_bandwidth_gbps: Some(caps.sustained_bandwidth_gbps()),
            cpu_bandwidth_gbps,
            on_chip_sram_bytes: Some(sram_u64),
            supported_formats: caps
                .supported_formats()
                .iter()
                .copied()
                .map(WeightFormatWire::from)
                .collect(),
            supported_quants: caps
                .supported_quants()
                .iter()
                .copied()
                .map(QuantTypeWire::from)
                .collect(),
            measured_at: host.measured_at,
        };
        report.validated()
    }

    /// Parses and validates a JSON report emitted by `fwe probe-node`.
    pub fn parse_json(json_text: &str) -> Result<Self, ProbeError> {
        let parsed: Self = serde_json::from_str(json_text.trim())?;
        parsed.validated()
    }

    /// Serializes this validated report as a single compact JSON line (without trailing newline).
    pub fn to_json_line(&self) -> Result<String, ProbeError> {
        Ok(serde_json::to_string(self)?)
    }

    /// Reconstructs the validated accelerator [`DeviceCapabilities`] when a positive GPU bandwidth
    /// measurement is present on a [`DeviceKind::Cuda`] or [`DeviceKind::Hip`] report.
    pub fn to_device_capabilities(&self) -> Result<Option<DeviceCapabilities>, ProbeError> {
        let Some(gpu_bw) = self.gpu_bandwidth_gbps else {
            return Ok(None);
        };
        if gpu_bw <= 0.0 || !gpu_bw.is_finite() {
            return Err(ProbeError::InvalidReport(format!(
                "gpu_bandwidth_gbps must be finite and positive, got {gpu_bw}"
            )));
        }
        let device_kind = match self.vendor {
            ProbeVendor::Nvidia => DeviceKind::Cuda,
            ProbeVendor::Amd => DeviceKind::Hip,
            ProbeVendor::Intel => return Ok(None),
        };
        let sram_usize = usize::try_from(self.on_chip_sram_bytes.unwrap_or(0))
            .map_err(|_| ProbeError::InvalidReport("on_chip_sram_bytes overflow".to_owned()))?;
        let formats: Vec<WeightFormat> = self
            .supported_formats
            .iter()
            .copied()
            .map(WeightFormat::from)
            .collect();
        let quants: Vec<QuantType> = self
            .supported_quants
            .iter()
            .copied()
            .map(QuantType::from)
            .collect();
        let caps = DeviceCapabilities::new(
            device_kind,
            self.device_name.clone(),
            MemoryTopology::from(self.memory_topology),
            self.memory_bytes,
            gpu_bw,
            sram_usize,
            formats,
            quants,
        )?;
        Ok(Some(caps))
    }

    /// Reconstructs the validated host CPU [`DeviceCapabilities`] when a positive CPU bandwidth
    /// measurement is present.
    pub fn to_host_cpu_capabilities(&self) -> Result<Option<DeviceCapabilities>, ProbeError> {
        let Some(cpu_bw) = self.cpu_bandwidth_gbps else {
            return Ok(None);
        };
        if cpu_bw <= 0.0 || !cpu_bw.is_finite() {
            return Err(ProbeError::InvalidReport(format!(
                "cpu_bandwidth_gbps must be finite and positive, got {cpu_bw}"
            )));
        }
        let caps = DeviceCapabilities::new(
            DeviceKind::Cpu,
            format!("Host {} CPU", self.arch.as_str()),
            MemoryTopology::UnifiedFlat,
            self.system_memory_bytes,
            cpu_bw,
            DEFAULT_CPU_CACHE_BYTES,
            vec![WeightFormat::CpuTiledIq4Xs],
            QuantType::ALL.to_vec(),
        )?;
        Ok(Some(caps))
    }

    /// Validates and normalizes all cross-field invariants on this report.
    pub fn validated(mut self) -> Result<Self, ProbeError> {
        validate_page_size(self.page_size_bytes)?;
        if self.system_memory_bytes == 0 {
            return Err(ProbeError::InvalidMeminfo(
                "system_memory_bytes must be > 0".to_owned(),
            ));
        }
        if self.memory_bytes == 0 {
            return Err(ProbeError::InvalidReport(
                "memory_bytes must be > 0".to_owned(),
            ));
        }

        let (v_prefix, normalized_pci) = normalize_pci_id(&self.pci_id, self.vendor)?;
        if v_prefix != self.vendor.expected_pci_vendor() {
            return Err(ProbeError::InvalidPciId(format!(
                "`{}` does not match vendor {:?}",
                self.pci_id, self.vendor
            )));
        }
        self.pci_id = normalized_pci;

        let trimmed_name = self.device_name.trim().to_owned();
        if trimmed_name.is_empty() {
            return Err(ProbeError::InvalidReport(
                "device_name must be non-empty".to_owned(),
            ));
        }
        self.device_name = trimmed_name;

        let parsed_order = ReferenceOrder::parse_id(&self.order_id)
            .map_err(|err| ProbeError::InvalidReport(err.to_string()))?;
        let expected_order = match self.vendor {
            ProbeVendor::Nvidia => CUDA_REFERENCE_ORDER,
            ProbeVendor::Amd => HIP_REFERENCE_ORDER,
            ProbeVendor::Intel => ReferenceOrder::IeeeLane32,
        };
        if parsed_order != expected_order {
            return Err(ProbeError::InvalidReport(format!(
                "vendor {:?} requires reference order `{}`, got `{}`",
                self.vendor,
                expected_order.order_id(),
                parsed_order.order_id()
            )));
        }

        match (self.vendor, self.driver) {
            (ProbeVendor::Amd, ProbeDriver::Amdgpu) => {
                let (Some(vram), Some(gtt)) = (self.vram_bytes, self.gtt_bytes) else {
                    return Err(ProbeError::InvalidReport(
                        "amdgpu probe requires both vram_bytes and gtt_bytes".to_owned(),
                    ));
                };
                if vram == 0 && gtt == 0 {
                    return Err(ProbeError::InvalidReport(
                        "amdgpu probe cannot report zero bytes for both vram_bytes and gtt_bytes"
                            .to_owned(),
                    ));
                }
                match self.memory_topology {
                    MemoryTopologyWire::Discrete => {
                        if vram == 0 {
                            return Err(ProbeError::InvalidReport(
                                "discrete amdgpu probe requires positive vram_bytes".to_owned(),
                            ));
                        }
                        if self.memory_bytes != vram {
                            return Err(ProbeError::InvalidReport(format!(
                                "discrete amdgpu memory_bytes ({}) must equal vram_bytes ({vram})",
                                self.memory_bytes
                            )));
                        }
                    }
                    MemoryTopologyWire::UnifiedWithCarveOut => {
                        let expected_mem = vram.checked_add(gtt).ok_or_else(|| {
                            ProbeError::InvalidReport(
                                "amdgpu vram_bytes + gtt_bytes overflow".to_owned(),
                            )
                        })?;
                        if self.memory_bytes != expected_mem {
                            return Err(ProbeError::InvalidReport(format!(
                                "unified_with_carve_out amdgpu memory_bytes ({}) must equal vram_bytes + gtt_bytes ({expected_mem})",
                                self.memory_bytes
                            )));
                        }
                    }
                    other => {
                        return Err(ProbeError::InvalidReport(format!(
                            "amdgpu probe requires `discrete` or `unified_with_carve_out` memory_topology, got {other:?}"
                        )));
                    }
                }
            }
            (ProbeVendor::Intel, ProbeDriver::Xe) => {
                if self.vram_bytes.is_some() || self.gtt_bytes.is_some() {
                    return Err(ProbeError::InvalidReport(
                        "Intel xe iGPU probe cannot report local vram_bytes or gtt_bytes"
                            .to_owned(),
                    ));
                }
                if self.memory_topology != MemoryTopologyWire::UnifiedFlat {
                    return Err(ProbeError::InvalidReport(
                        "Intel xe iGPU probe requires `unified_flat` memory_topology".to_owned(),
                    ));
                }
                if self.memory_bytes != self.system_memory_bytes {
                    return Err(ProbeError::InvalidReport(format!(
                        "Intel xe iGPU memory_bytes ({}) must equal system_memory_bytes ({})",
                        self.memory_bytes, self.system_memory_bytes
                    )));
                }
            }
            (ProbeVendor::Nvidia, ProbeDriver::Nvidia) => {
                if self.vram_bytes == Some(0) || self.gtt_bytes.is_some() {
                    return Err(ProbeError::InvalidReport(
                        "NVIDIA probe requires positive vram_bytes (or null on unified-memory UMA) and null gtt_bytes"
                            .to_owned(),
                    ));
                }
                match (self.vram_bytes, self.memory_topology) {
                    (None, MemoryTopologyWire::UnifiedFlat) => {
                        if self.memory_bytes != self.system_memory_bytes {
                            return Err(ProbeError::InvalidReport(format!(
                                "unified_flat NVIDIA memory_bytes ({}) must equal system_memory_bytes ({})",
                                self.memory_bytes, self.system_memory_bytes
                            )));
                        }
                    }
                    (None, _) => {
                        return Err(ProbeError::InvalidReport(
                            "NVIDIA probe without dedicated vram_bytes requires `unified_flat` memory_topology"
                                .to_owned(),
                        ));
                    }
                    (Some(_), MemoryTopologyWire::UnifiedFlat) => {
                        return Err(ProbeError::InvalidReport(
                            "NVIDIA `unified_flat` probe cannot report dedicated vram_bytes"
                                .to_owned(),
                        ));
                    }
                    (
                        Some(vram),
                        MemoryTopologyWire::Discrete
                        | MemoryTopologyWire::TwoTierNuma
                        | MemoryTopologyWire::UnifiedWithCarveOut,
                    ) => {
                        if self.memory_bytes != vram {
                            return Err(ProbeError::InvalidReport(format!(
                                "NVIDIA memory_bytes ({}) must equal vram_bytes ({vram})",
                                self.memory_bytes
                            )));
                        }
                    }
                }
            }
            (v, d) => {
                return Err(ProbeError::InvalidReport(format!(
                    "driver {d:?} does not belong to vendor {v:?}"
                )));
            }
        }

        for (i, fmt) in self.supported_formats.iter().enumerate() {
            if self.supported_formats[..i].contains(fmt) {
                return Err(ProbeError::InvalidReport(
                    "supported_formats contains duplicate entries".to_owned(),
                ));
            }
        }
        for (i, qt) in self.supported_quants.iter().enumerate() {
            if self.supported_quants[..i].contains(qt) {
                return Err(ProbeError::InvalidReport(
                    "supported_quants contains duplicate entries".to_owned(),
                ));
            }
        }
        match self.vendor {
            ProbeVendor::Nvidia => {
                if self.supported_formats.is_empty() && self.supported_quants.is_empty() {
                    return Err(ProbeError::InvalidReport(
                        "NVIDIA probe must advertise at least one supported format or quant"
                            .to_owned(),
                    ));
                }
                if self
                    .supported_formats
                    .iter()
                    .any(|f| !WeightFormat::from(*f).matches_device(DeviceKind::Cuda))
                {
                    return Err(ProbeError::InvalidReport(
                        "every NVIDIA supported_format must match DeviceKind::Cuda".to_owned(),
                    ));
                }
            }
            ProbeVendor::Amd => {
                if self.supported_formats.is_empty() && self.supported_quants.is_empty() {
                    return Err(ProbeError::InvalidReport(
                        "AMD probe must advertise at least one supported format or quant"
                            .to_owned(),
                    ));
                }
                if self
                    .supported_formats
                    .iter()
                    .any(|f| !WeightFormat::from(*f).matches_device(DeviceKind::Hip))
                {
                    return Err(ProbeError::InvalidReport(
                        "every AMD supported_format must match DeviceKind::Hip".to_owned(),
                    ));
                }
            }
            ProbeVendor::Intel => {
                if self
                    .supported_formats
                    .iter()
                    .any(|f| !matches!(f, WeightFormatWire::GpuWarpIq4Xs))
                {
                    return Err(ProbeError::InvalidReport(
                        "Intel xe probe cannot advertise CPU or FPGA weight formats".to_owned(),
                    ));
                }
            }
        }

        if let Some(bw) = self.gpu_bandwidth_gbps
            && (!bw.is_finite() || bw <= 0.0)
        {
            return Err(ProbeError::InvalidReport(format!(
                "gpu_bandwidth_gbps must be finite and positive when present, got {bw}"
            )));
        }
        if let Some(bw) = self.cpu_bandwidth_gbps
            && (!bw.is_finite() || bw <= 0.0)
        {
            return Err(ProbeError::InvalidReport(format!(
                "cpu_bandwidth_gbps must be finite and positive when present, got {bw}"
            )));
        }
        if let Some(ts) = self.measured_at.as_deref() {
            validate_rfc3339_utc(ts)?;
        }

        let _ = self.to_device_capabilities()?;
        let _ = self.to_host_cpu_capabilities()?;
        Ok(self)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProbeCliConfig {
    sysfs_root: PathBuf,
    proc_meminfo: PathBuf,
    bench_mib: Option<u64>,
}

fn parse_cli_args(
    args: &[String],
    env_sysfs: Option<PathBuf>,
) -> Result<ProbeCliConfig, ProbeError> {
    let mut sysfs_root = env_sysfs
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| PathBuf::from(DEFAULT_SYSFS_ROOT));
    let mut proc_meminfo = PathBuf::from(DEFAULT_PROC_MEMINFO);
    let mut bench_mib: Option<u64> = Some(DEFAULT_BENCH_MIB);
    let mut explicit_bench_mib = false;
    let mut no_bench = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--sysfs-root" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    ProbeError::CliUsage(format!("--sysfs-root requires a path\n{USAGE}"))
                })?;
                if val.trim().is_empty() {
                    return Err(ProbeError::CliUsage(
                        "--sysfs-root path must be non-empty".to_owned(),
                    ));
                }
                sysfs_root = PathBuf::from(val);
                i += 1;
            }
            "--proc-meminfo" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    ProbeError::CliUsage(format!("--proc-meminfo requires a path\n{USAGE}"))
                })?;
                if val.trim().is_empty() {
                    return Err(ProbeError::CliUsage(
                        "--proc-meminfo path must be non-empty".to_owned(),
                    ));
                }
                proc_meminfo = PathBuf::from(val);
                i += 1;
            }
            "--bench-mib" => {
                i += 1;
                let raw = args.get(i).ok_or_else(|| {
                    ProbeError::CliUsage(format!("--bench-mib requires an integer\n{USAGE}"))
                })?;
                let parsed: u64 = raw.parse().map_err(|_| {
                    ProbeError::CliUsage(format!("invalid --bench-mib `{raw}`\n{USAGE}"))
                })?;
                if !(1..=MAX_BENCH_MIB).contains(&parsed) {
                    return Err(ProbeError::CliUsage(format!(
                        "--bench-mib must be in 1..={MAX_BENCH_MIB}, got {parsed}"
                    )));
                }
                explicit_bench_mib = true;
                bench_mib = Some(parsed);
                i += 1;
            }
            "--no-bench" => {
                no_bench = true;
                i += 1;
            }
            other => {
                return Err(ProbeError::CliUsage(format!(
                    "unknown argument `{other}`\n{USAGE}"
                )));
            }
        }
    }

    if no_bench && explicit_bench_mib {
        return Err(ProbeError::CliUsage(
            "--no-bench and --bench-mib are mutually exclusive".to_owned(),
        ));
    }
    if no_bench {
        bench_mib = None;
    }

    Ok(ProbeCliConfig {
        sysfs_root,
        proc_meminfo,
        bench_mib,
    })
}

fn validate_page_size(page_size: u64) -> Result<(), ProbeError> {
    if page_size < 4096 || !page_size.is_power_of_two() {
        return Err(ProbeError::InvalidPageSize(page_size));
    }
    Ok(())
}

fn parse_smaps_kernel_page_size(smaps_prefix: &str) -> Option<u64> {
    for line in smaps_prefix.lines() {
        if let Some(rest) = line.strip_prefix("KernelPageSize:") {
            let mut parts = rest.split_whitespace();
            let kb: u64 = parts.next()?.parse().ok()?;
            let unit = parts.next()?;
            if unit.eq_ignore_ascii_case("kb") && parts.next().is_none() {
                let bytes = kb.checked_mul(1024)?;
                validate_page_size(bytes).ok()?;
                return Some(bytes);
            }
        }
    }
    None
}

fn detect_host_page_size_bytes(smaps_path: &Path) -> Result<u64, ProbeError> {
    if let Ok(file) = File::open(smaps_path) {
        let mut buf = Vec::with_capacity(MAX_SMAPS_PREFIX_BYTES as usize);
        if file
            .take(MAX_SMAPS_PREFIX_BYTES)
            .read_to_end(&mut buf)
            .is_ok()
        {
            let text = String::from_utf8_lossy(&buf);
            if let Some(bytes) = parse_smaps_kernel_page_size(&text) {
                return Ok(bytes);
            }
        }
    }

    let out = Command::new("getconf")
        .arg("PAGESIZE")
        .output()
        .map_err(|err| ProbeError::Io {
            path: smaps_path.to_path_buf(),
            detail: format!("could not determine OS page size from smaps or getconf: {err}"),
        })?;
    if !out.status.success() {
        return Err(ProbeError::Io {
            path: smaps_path.to_path_buf(),
            detail: format!("getconf PAGESIZE exited with {}", out.status),
        });
    }
    let raw = String::from_utf8_lossy(&out.stdout);
    let parsed: u64 = raw
        .trim()
        .parse()
        .map_err(|_| ProbeError::InvalidPageSize(0))?;
    validate_page_size(parsed)?;
    Ok(parsed)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ParsedMeminfo {
    mem_total_bytes: u64,
    mem_available_bytes: Option<u64>,
}

fn parse_meminfo_kb_line(line: &str, prefix: &str) -> Result<Option<u64>, ProbeError> {
    let Some(rest) = line.strip_prefix(prefix) else {
        return Ok(None);
    };
    let mut parts = rest.split_whitespace();
    let Some(num_str) = parts.next() else {
        return Err(ProbeError::InvalidMeminfo(format!(
            "`{prefix}` missing numeric value"
        )));
    };
    let kb: u64 = num_str.parse().map_err(|_| {
        ProbeError::InvalidMeminfo(format!("`{prefix}` value `{num_str}` is not a valid u64"))
    })?;
    match parts.next() {
        Some(unit) if unit.eq_ignore_ascii_case("kb") && parts.next().is_none() => {
            let bytes = kb.checked_mul(1024).ok_or_else(|| {
                ProbeError::InvalidMeminfo(format!("`{prefix}` byte multiplication overflow"))
            })?;
            Ok(Some(bytes))
        }
        other => Err(ProbeError::InvalidMeminfo(format!(
            "`{prefix}` expected `kB` unit, got {other:?}"
        ))),
    }
}

fn parse_proc_meminfo(text: &str) -> Result<ParsedMeminfo, ProbeError> {
    let mut mem_total: Option<u64> = None;
    let mut mem_avail: Option<u64> = None;
    for line in text.lines() {
        if mem_total.is_none() {
            mem_total = parse_meminfo_kb_line(line, "MemTotal:")?;
        }
        if mem_avail.is_none() {
            mem_avail = parse_meminfo_kb_line(line, "MemAvailable:")?;
        }
    }
    let total = mem_total.ok_or_else(|| {
        ProbeError::InvalidMeminfo("missing `MemTotal:` entry in /proc/meminfo".to_owned())
    })?;
    if total == 0 {
        return Err(ProbeError::InvalidMeminfo(
            "`MemTotal` must be greater than zero".to_owned(),
        ));
    }
    Ok(ParsedMeminfo {
        mem_total_bytes: total,
        mem_available_bytes: mem_avail,
    })
}

fn parse_hex4(raw: &str) -> Option<String> {
    let stripped = raw
        .trim()
        .strip_prefix("0x")
        .or_else(|| raw.trim().strip_prefix("0X"))
        .unwrap_or_else(|| raw.trim());
    if stripped.len() == 4 && stripped.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(stripped.to_ascii_lowercase())
    } else {
        None
    }
}

fn normalize_pci_id(raw: &str, vendor: ProbeVendor) -> Result<(String, String), ProbeError> {
    let trimmed = raw.trim();
    if let Some((v_part, d_part)) = trimmed.split_once(':') {
        let v = parse_hex4(v_part).ok_or_else(|| ProbeError::InvalidPciId(raw.to_owned()))?;
        let d = parse_hex4(d_part).ok_or_else(|| ProbeError::InvalidPciId(raw.to_owned()))?;
        return Ok((v.clone(), format!("{v}:{d}")));
    }
    if vendor == ProbeVendor::Nvidia
        && let Some(hex8) = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
        && hex8.len() == 8
        && hex8.bytes().all(|b| b.is_ascii_hexdigit())
    {
        // NVML `pciDeviceId` packs `(device_id << 16) | vendor_id` as `0x<device4><vendor4>`.
        let d = hex8[..4].to_ascii_lowercase();
        let v = hex8[4..].to_ascii_lowercase();
        return Ok((v.clone(), format!("{v}:{d}")));
    }
    Err(ProbeError::InvalidPciId(raw.to_owned()))
}

fn read_sysfs_string(path: &Path) -> Result<String, ProbeError> {
    let bytes = read_bounded(path, MAX_SYSFS_TEXT_BYTES).map_err(|err| ProbeError::Io {
        path: path.to_path_buf(),
        detail: err.to_string(),
    })?;
    String::from_utf8(bytes).map_err(|err| ProbeError::Io {
        path: path.to_path_buf(),
        detail: format!("invalid UTF-8: {err}"),
    })
}

fn format_unix_secs_rfc3339(epoch_secs: u64) -> String {
    let days = (epoch_secs / 86_400) as i64;
    let rem = epoch_secs % 86_400;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;

    // Howard Hinnant's civil-from-days algorithm (proleptic Gregorian calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    format!("{y:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

const fn is_leap_year(year: u32) -> bool {
    (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400)
}

fn parse_ascii_digits_u32(slice: &str, field: &str, ts: &str) -> Result<u32, ProbeError> {
    if slice.is_empty() || !slice.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ProbeError::InvalidReport(format!(
            "invalid {field} in `{ts}`"
        )));
    }
    slice
        .parse()
        .map_err(|_| ProbeError::InvalidReport(format!("invalid {field} in `{ts}`")))
}

fn validate_rfc3339_utc(ts: &str) -> Result<(), ProbeError> {
    let Some(body) = ts.strip_suffix('Z').or_else(|| ts.strip_suffix('z')) else {
        return Err(ProbeError::InvalidReport(format!(
            "measured_at `{ts}` must be an RFC 3339 UTC timestamp ending in `Z`"
        )));
    };
    let Some((date_part, time_part)) = body.split_once(['T', 't']) else {
        return Err(ProbeError::InvalidReport(format!(
            "measured_at `{ts}` missing `T` separator"
        )));
    };
    if date_part.len() != 10 {
        return Err(ProbeError::InvalidReport(format!(
            "measured_at `{ts}` has invalid date `{date_part}`"
        )));
    }
    let db = date_part.as_bytes();
    if db[4] != b'-' || db[7] != b'-' {
        return Err(ProbeError::InvalidReport(format!(
            "measured_at `{ts}` has malformed date separators"
        )));
    }
    let year = parse_ascii_digits_u32(&date_part[0..4], "year", ts)?;
    let month = parse_ascii_digits_u32(&date_part[5..7], "month", ts)?;
    let day = parse_ascii_digits_u32(&date_part[8..10], "day", ts)?;
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(year) => 29,
        2 => 28,
        _ => {
            return Err(ProbeError::InvalidReport(format!(
                "invalid month `{month}` in `{ts}`"
            )));
        }
    };
    if day == 0 || day > max_day {
        return Err(ProbeError::InvalidReport(format!(
            "invalid day `{day}` for month `{month}` in `{ts}`"
        )));
    }

    let (hms_part, frac_opt) = match time_part.split_once('.') {
        Some((hms, frac)) => (hms, Some(frac)),
        None => (time_part, None),
    };
    if hms_part.len() != 8 {
        return Err(ProbeError::InvalidReport(format!(
            "measured_at `{ts}` has invalid time `{time_part}`"
        )));
    }
    let tb = hms_part.as_bytes();
    if tb[2] != b':' || tb[5] != b':' {
        return Err(ProbeError::InvalidReport(format!(
            "measured_at `{ts}` has malformed time separators"
        )));
    }
    let hour = parse_ascii_digits_u32(&hms_part[0..2], "hour", ts)?;
    let minute = parse_ascii_digits_u32(&hms_part[3..5], "minute", ts)?;
    let second = parse_ascii_digits_u32(&hms_part[6..8], "second", ts)?;
    if hour > 23 || minute > 59 || second > 60 {
        return Err(ProbeError::InvalidReport(format!(
            "time out of bounds in `{ts}`"
        )));
    }
    if let Some(frac) = frac_opt
        && (frac.is_empty() || !frac.bytes().all(|b| b.is_ascii_digit()))
    {
        return Err(ProbeError::InvalidReport(format!(
            "invalid fractional seconds in `{ts}`"
        )));
    }
    Ok(())
}

/// Optional NVIDIA query snapshot (from `nvidia-smi` / NVML).
#[derive(Debug, Clone, PartialEq, Eq)]
struct NvidiaDeviceQuery {
    pci_id: String,
    name: String,
    memory_total_bytes: Option<u64>,
}

/// Target identity hints from sysfs + KFD used to bind the matching HIP device ordinal on
/// multi-AMD hosts (for example, discrete Radeon ahead of a motherboard AM5 iGPU).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HipTargetHint<'a> {
    expected_vram_bytes: u64,
    expected_gtt_bytes: u64,
    system_memory_bytes: u64,
    expected_gfx: Option<&'a str>,
    expected_apu: Option<bool>,
}

#[cfg(any(test, all(feature = "hip", target_os = "linux")))]
fn hip_device_matches_hint(
    target_gfx: &str,
    target_unified: bool,
    hip_total_bytes: u64,
    hint: HipTargetHint<'_>,
) -> bool {
    if let Some(want_gfx) = hint.expected_gfx
        && target_gfx != want_gfx
    {
        return false;
    }
    if let Some(want_apu) = hint.expected_apu
        && target_unified != want_apu
    {
        return false;
    }
    if target_unified {
        if hint.expected_vram_bytes == 0 && hint.expected_gtt_bytes == 0 {
            return true;
        }
        let pools = [
            hint.expected_vram_bytes,
            hint.expected_gtt_bytes,
            hint.expected_vram_bytes
                .checked_add(hint.expected_gtt_bytes)
                .unwrap_or(0),
            hint.system_memory_bytes,
        ];
        return pools
            .into_iter()
            .any(|pool| pool > 0 && hip_total_bytes.abs_diff(pool) <= (pool / 16).max(64 * MIB));
    }
    if hint.expected_vram_bytes == 0 {
        return false;
    }
    let tol = (hint.expected_vram_bytes / 16).max(64 * MIB);
    hip_total_bytes.abs_diff(hint.expected_vram_bytes) <= tol
}

/// Runtime hardware probe hook allowing live GPU runtimes (CUDA/HIP/`nvidia-smi`) in production
/// and deterministic synthetic hardware snapshots in self-contained unit tests.
trait RuntimeAcceleratorProbe {
    fn query_nvidia_smi(&self) -> Vec<NvidiaDeviceQuery>;

    fn probe_live_cuda(
        &self,
        bench_bytes: Option<u64>,
    ) -> Result<Option<(DeviceCapabilities, Option<f64>)>, ProbeError>;

    fn probe_live_hip(
        &self,
        bench_bytes: Option<u64>,
        hint: HipTargetHint<'_>,
    ) -> Result<Option<(DeviceCapabilities, Option<f64>)>, ProbeError>;

    fn now_rfc3339(&self) -> Result<String, ProbeError>;
}

#[derive(Debug, Default)]
struct LiveRuntimeProbe;

fn parse_nvidia_smi_csv_line(line: &str) -> Result<NvidiaDeviceQuery, ProbeError> {
    // Format: `<pci.device_id>, <name (may contain commas)>, <memory.total MiB or [N/A]>`
    let (pci_part, rest) = line.split_once(',').ok_or_else(|| {
        ProbeError::InvalidSysfs(format!("unexpected nvidia-smi CSV output `{line}`"))
    })?;
    let (name_part, mem_part) = rest.rsplit_once(',').ok_or_else(|| {
        ProbeError::InvalidSysfs(format!("unexpected nvidia-smi CSV output `{line}`"))
    })?;
    let (_, pci_id) = normalize_pci_id(pci_part, ProbeVendor::Nvidia)?;
    let name = name_part.trim();
    if name.is_empty() {
        return Err(ProbeError::InvalidSysfs(
            "nvidia-smi reported empty GPU name".to_owned(),
        ));
    }
    let mem_raw = mem_part.trim();
    let mem_unbracketed = mem_raw
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .map(str::trim)
        .unwrap_or(mem_raw);
    let memory_total_bytes = if mem_unbracketed.eq_ignore_ascii_case("N/A")
        || mem_unbracketed.eq_ignore_ascii_case("Not Supported")
    {
        None
    } else {
        let mib_str = mem_raw.strip_suffix("MiB").unwrap_or(mem_raw).trim();
        let mib: u64 = mib_str.parse().map_err(|_| {
            ProbeError::InvalidSysfs(format!(
                "invalid nvidia-smi memory.total `{mem_raw}` (expected MiB integer or [N/A] / [Not Supported])"
            ))
        })?;
        if mib == 0 {
            return Err(ProbeError::InvalidSysfs(
                "nvidia-smi reported 0 MiB total VRAM".to_owned(),
            ));
        }
        Some(mib.checked_mul(MIB).ok_or_else(|| {
            ProbeError::InvalidSysfs("nvidia-smi memory.total byte overflow".to_owned())
        })?)
    };

    Ok(NvidiaDeviceQuery {
        pci_id,
        name: name.to_owned(),
        memory_total_bytes,
    })
}

/// Rounds a positive measured bandwidth in GB/s to 6 decimal places (`1 KB/s` resolution) so
/// Clinger's fast decimal-to-binary path (`m / 1e6` with `m < 2^53`) round-trips bit-identically
/// through `serde_json` without `serde_json/float_roundtrip`.
fn round_measured_gbps(raw_gbps: f64) -> Result<f64, ProbeError> {
    if !raw_gbps.is_finite() || raw_gbps <= 0.0 {
        return Err(ProbeError::InvalidReport(format!(
            "invalid measured streaming bandwidth {raw_gbps}"
        )));
    }
    let scaled = (raw_gbps * 1_000_000.0).round();
    let candidate = if (1.0..9_007_199_254_740_992.0).contains(&scaled) {
        scaled / 1_000_000.0
    } else {
        raw_gbps
    };
    let text = serde_json::to_string(&candidate)?;
    let canonical: f64 = serde_json::from_str(&text)?;
    Ok(canonical)
}

/// Compiles `fwe_probe_stream_read.cu` and loads `fwe_probe_stream_read` once on `backend`.
#[cfg(any(test, all(target_os = "linux", any(feature = "cuda", feature = "hip"))))]
fn compile_and_load_stream_read_fn<B, C>(
    backend: &mut B,
    compiler: &C,
    target: &dyn DeviceTarget,
) -> Result<FnHandle, ProbeError>
where
    B: Launch,
    C: DeviceCodeCompiler,
{
    let unit = KernelUnit::new("fwe_probe_stream_read.cu", STREAM_READ_KERNEL_SOURCE)
        .map_err(BackendError::from)?;
    let compiled = compiler.compile(&unit, target.id(), &CompileOptions::engine())?;
    let module = backend.load_module(&compiled)?;
    let func = backend.function(module, c"fwe_probe_stream_read")?;
    Ok(func)
}

/// Allocates `bench_bytes` + sink buffer for an already-loaded `fwe_probe_stream_read` function,
/// runs warmup + 4 timed passes, frees both buffers, and returns sustained GB/s (`10^9` bytes/s).
#[cfg(any(test, all(target_os = "linux", any(feature = "cuda", feature = "hip"))))]
fn run_stream_read_pass_gbps<B>(
    backend: &mut B,
    func: FnHandle,
    bench_bytes: usize,
) -> Result<f64, ProbeError>
where
    B: DeviceAllocator + Launch,
{
    let aligned_bytes = (bench_bytes & !4095).max(4096);
    let n_vec = (aligned_bytes as u64) / 16;
    let grid_x: u32 = 256;
    let block_x: u32 = 256;
    let sink_bytes = (grid_x as usize) * (block_x as usize) * core::mem::size_of::<u32>();

    let src_ptr = backend.alloc_device(aligned_bytes)?;
    let sink_ptr = match backend.alloc_device(sink_bytes) {
        Ok(ptr) => ptr,
        Err(err) => {
            let _ = backend.free_device(src_ptr);
            return Err(ProbeError::Backend(err));
        }
    };

    let run_bench = (|| -> Result<f64, ProbeError> {
        let args = [
            KernelArg::DevPtr(src_ptr),
            KernelArg::U64(n_vec),
            KernelArg::DevPtr(sink_ptr),
        ];
        // Warmup pass.
        backend.launch(
            func,
            [grid_x, 1, 1],
            [block_x, 1, 1],
            0,
            &args,
            StreamHandle::DEFAULT,
        )?;
        backend.synchronize(StreamHandle::DEFAULT)?;

        let passes: u32 = 4;
        let t0 = Instant::now();
        for _ in 0..passes {
            backend.launch(
                func,
                [grid_x, 1, 1],
                [block_x, 1, 1],
                0,
                &args,
                StreamHandle::DEFAULT,
            )?;
        }
        backend.synchronize(StreamHandle::DEFAULT)?;
        let secs = t0.elapsed().as_secs_f64();
        if secs <= 0.0 || !secs.is_finite() {
            return Err(ProbeError::InvalidReport(
                "non-positive elapsed duration during GPU streaming-read probe".to_owned(),
            ));
        }
        let gbps = round_measured_gbps((aligned_bytes as f64) * f64::from(passes) / (secs * 1e9))?;
        Ok(gbps)
    })();

    let _ = backend.free_device(sink_ptr);
    let _ = backend.free_device(src_ptr);
    run_bench
}

#[cfg(any(test, all(target_os = "linux", any(feature = "cuda", feature = "hip"))))]
fn step_down_gpu_bench<F>(
    want_bench: u64,
    avail_bytes: u64,
    mut try_bench: F,
) -> Result<Option<f64>, ProbeError>
where
    F: FnMut(usize) -> Result<f64, ProbeError>,
{
    let min_bench = 4 * MIB;
    let mut candidate = want_bench.min(avail_bytes / 2).max(min_bench);
    loop {
        let bench_usize = usize::try_from(candidate)
            .map_err(|_| ProbeError::InvalidReport("GPU bench size overflow".to_owned()))?;
        match try_bench(bench_usize) {
            Ok(gbps) => return Ok(Some(gbps)),
            Err(ProbeError::Backend(BackendError::HardwareUnavailable(_))) => {
                if candidate <= min_bench {
                    return Ok(None);
                }
                candidate = (candidate / 2).max(min_bench);
            }
            Err(other) => return Err(other),
        }
    }
}

/// Compiles and loads `fwe_probe_stream_read` once, then steps down only the device allocation
/// size on [`BackendError::HardwareUnavailable`].
#[cfg(any(test, all(target_os = "linux", any(feature = "cuda", feature = "hip"))))]
fn measure_gpu_streaming_read_with_step_down_gbps<B, C>(
    backend: &mut B,
    compiler: &C,
    target: &dyn DeviceTarget,
    want_bench: u64,
    avail_bytes: u64,
) -> Result<Option<f64>, ProbeError>
where
    B: DeviceAllocator + Launch,
    C: DeviceCodeCompiler,
{
    let func = match compile_and_load_stream_read_fn(backend, compiler, target) {
        Ok(f) => f,
        Err(ProbeError::Backend(BackendError::HardwareUnavailable(_))) => return Ok(None),
        Err(other) => return Err(other),
    };
    step_down_gpu_bench(want_bench, avail_bytes, |bench_usize| {
        run_stream_read_pass_gbps(backend, func, bench_usize)
    })
}

impl RuntimeAcceleratorProbe for LiveRuntimeProbe {
    fn query_nvidia_smi(&self) -> Vec<NvidiaDeviceQuery> {
        let Ok(out) = Command::new("nvidia-smi")
            .args([
                "--query-gpu=pci.device_id,name,memory.total",
                "--format=csv,noheader,nounits",
            ])
            .output()
        else {
            return Vec::new();
        };
        if !out.status.success() {
            return Vec::new();
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        stdout
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .filter_map(|line| parse_nvidia_smi_csv_line(line).ok())
            .collect()
    }

    fn probe_live_cuda(
        &self,
        bench_bytes: Option<u64>,
    ) -> Result<Option<(DeviceCapabilities, Option<f64>)>, ProbeError> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            use fwe_backend_cuda::CudaBackend;
            use fwe_backend_cuda::nvrtc::NvrtcCompiler;

            let min_staging = 64 * MIB;
            let gpu = match CudaBackend::initialize_with_limits(0, min_staging, 256, 256) {
                Ok(b) => b,
                Err(BackendError::HardwareUnavailable(_)) => return Ok(None),
                Err(other) => return Err(ProbeError::Backend(other)),
            };
            let base_caps = gpu.profile().capabilities().clone();
            let sram_bytes = gpu.target().shared_bytes();

            let Some(want_bench) = bench_bytes else {
                let caps = DeviceCapabilities::new(
                    DeviceKind::Cuda,
                    base_caps.name(),
                    base_caps.memory_topology(),
                    base_caps.memory_bytes(),
                    base_caps.sustained_bandwidth_gbps(),
                    sram_bytes,
                    base_caps.supported_formats().to_vec(),
                    base_caps.supported_quants().to_vec(),
                )?;
                return Ok(Some((caps, None)));
            };

            let (free_vram, _) = gpu.vram_mem_info()?;
            drop(gpu);
            let max_bench = want_bench.min(free_vram / 2).max(4 * MIB);
            let budget = max_bench.saturating_add(32 * MIB);
            let mut bench_gpu = match CudaBackend::initialize_with_limits(0, budget, 256, 256) {
                Ok(b) => b,
                Err(BackendError::HardwareUnavailable(_)) => {
                    let caps = DeviceCapabilities::new(
                        DeviceKind::Cuda,
                        base_caps.name(),
                        base_caps.memory_topology(),
                        base_caps.memory_bytes(),
                        base_caps.sustained_bandwidth_gbps(),
                        sram_bytes,
                        base_caps.supported_formats().to_vec(),
                        base_caps.supported_quants().to_vec(),
                    )?;
                    return Ok(Some((caps, None)));
                }
                Err(other) => return Err(ProbeError::Backend(other)),
            };
            let target = bench_gpu.target().clone();
            let compiler = NvrtcCompiler;
            let maybe_gbps = measure_gpu_streaming_read_with_step_down_gbps(
                &mut bench_gpu,
                &compiler,
                &target,
                want_bench,
                free_vram,
            )?;
            let bw_for_caps = maybe_gbps.unwrap_or_else(|| base_caps.sustained_bandwidth_gbps());
            let caps = DeviceCapabilities::new(
                DeviceKind::Cuda,
                base_caps.name(),
                base_caps.memory_topology(),
                base_caps.memory_bytes(),
                bw_for_caps,
                sram_bytes,
                base_caps.supported_formats().to_vec(),
                base_caps.supported_quants().to_vec(),
            )?;
            Ok(Some((caps, maybe_gbps)))
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = bench_bytes;
            Ok(None)
        }
    }

    fn probe_live_hip(
        &self,
        bench_bytes: Option<u64>,
        hint: HipTargetHint<'_>,
    ) -> Result<Option<(DeviceCapabilities, Option<f64>)>, ProbeError> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            use fwe_backend_hip::HipBackend;
            use fwe_backend_hip::hiprtc::HiprtcCompiler;

            const MAX_HIP_ORDINALS: usize = 8;
            let mut matched: Option<(usize, HipBackend)> = None;
            let mut saw_invalid_capability: Option<BackendError> = None;

            for ordinal in 0..MAX_HIP_ORDINALS {
                match HipBackend::initialize_with_budget(ordinal, 1) {
                    Ok(candidate) => {
                        let t = candidate.profile().target();
                        let c = candidate.profile().capabilities();
                        if hip_device_matches_hint(
                            t.id(),
                            t.unified_memory(),
                            c.memory_bytes(),
                            hint,
                        ) {
                            matched = Some((ordinal, candidate));
                            break;
                        }
                    }
                    Err(BackendError::InvalidCapability(msg)) => {
                        if saw_invalid_capability.is_none() {
                            saw_invalid_capability = Some(BackendError::InvalidCapability(msg));
                        }
                    }
                    Err(BackendError::HardwareUnavailable(_)) => break,
                    Err(other) => return Err(ProbeError::Backend(other)),
                }
            }

            let Some((ordinal, inspect_hip)) = matched else {
                if hint.expected_gfx.is_none()
                    && let Some(err) = saw_invalid_capability
                {
                    return Err(ProbeError::Backend(err));
                }
                return Ok(None);
            };

            let base_caps = inspect_hip.profile().capabilities().clone();
            let target = inspect_hip.profile().target().clone();
            let sram_bytes = target.shared_bytes();
            drop(inspect_hip);

            let Some(want_bench) = bench_bytes else {
                let caps = DeviceCapabilities::new(
                    DeviceKind::Hip,
                    base_caps.name(),
                    base_caps.memory_topology(),
                    base_caps.memory_bytes(),
                    base_caps.sustained_bandwidth_gbps(),
                    sram_bytes,
                    base_caps.supported_formats().to_vec(),
                    base_caps.supported_quants().to_vec(),
                )?;
                return Ok(Some((caps, None)));
            };

            let (mut hip, avail_for_bench) = if ordinal == 0 {
                match HipBackend::initialize() {
                    Ok(b) => (b, base_caps.memory_bytes()),
                    Err(BackendError::HardwareUnavailable(_)) => {
                        let caps = DeviceCapabilities::new(
                            DeviceKind::Hip,
                            base_caps.name(),
                            base_caps.memory_topology(),
                            base_caps.memory_bytes(),
                            base_caps.sustained_bandwidth_gbps(),
                            sram_bytes,
                            base_caps.supported_formats().to_vec(),
                            base_caps.supported_quants().to_vec(),
                        )?;
                        return Ok(Some((caps, None)));
                    }
                    Err(other) => return Err(ProbeError::Backend(other)),
                }
            } else {
                let min_bench = 4 * MIB;
                let mut candidate_bench =
                    want_bench.min(base_caps.memory_bytes() / 2).max(min_bench);
                let opened = loop {
                    let budget = candidate_bench.saturating_add(min_bench);
                    match HipBackend::initialize_with_budget(ordinal, budget) {
                        Ok(b) => break Some((b, candidate_bench.saturating_mul(2))),
                        Err(BackendError::HardwareUnavailable(_)) => {
                            if candidate_bench <= min_bench {
                                break None;
                            }
                            candidate_bench = (candidate_bench / 2).max(min_bench);
                        }
                        Err(other) => return Err(ProbeError::Backend(other)),
                    }
                };
                let Some(pair) = opened else {
                    let caps = DeviceCapabilities::new(
                        DeviceKind::Hip,
                        base_caps.name(),
                        base_caps.memory_topology(),
                        base_caps.memory_bytes(),
                        base_caps.sustained_bandwidth_gbps(),
                        sram_bytes,
                        base_caps.supported_formats().to_vec(),
                        base_caps.supported_quants().to_vec(),
                    )?;
                    return Ok(Some((caps, None)));
                };
                pair
            };

            let compiler = HiprtcCompiler::new();
            let maybe_gbps = measure_gpu_streaming_read_with_step_down_gbps(
                &mut hip,
                &compiler,
                &target,
                want_bench,
                avail_for_bench,
            )?;
            let bw_for_caps = maybe_gbps.unwrap_or_else(|| base_caps.sustained_bandwidth_gbps());
            let caps = DeviceCapabilities::new(
                DeviceKind::Hip,
                base_caps.name(),
                base_caps.memory_topology(),
                base_caps.memory_bytes(),
                bw_for_caps,
                sram_bytes,
                base_caps.supported_formats().to_vec(),
                base_caps.supported_quants().to_vec(),
            )?;
            Ok(Some((caps, maybe_gbps)))
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = (bench_bytes, hint);
            Ok(None)
        }
    }

    fn now_rfc3339(&self) -> Result<String, ProbeError> {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|err| ProbeError::InvalidReport(format!("system clock before epoch: {err}")))?
            .as_secs();
        Ok(format_unix_secs_rfc3339(secs))
    }
}

/// Measures sustained host CPU streaming weight-read bandwidth in GB/s (`10^9` bytes/s) through
/// [`CpuBackend`] over a cold `bench_bytes` IQ4_XS buffer tiled in 4,096-column slices.
fn measure_cpu_streaming_read_gbps(
    arch: ProbeArch,
    system_memory_bytes: u64,
    mem_available_bytes: Option<u64>,
    requested_bench_bytes: u64,
) -> Result<DeviceCapabilities, ProbeError> {
    let available = mem_available_bytes.unwrap_or(system_memory_bytes);
    let min_bytes = 4 * MIB;
    if available < min_bytes * 2 {
        return Err(ProbeError::InvalidMeminfo(format!(
            "insufficient available memory ({available} bytes) for CPU bandwidth probe"
        )));
    }
    let effective_bytes = requested_bench_bytes.min(available / 4).max(min_bytes);

    let cols = 4096usize;
    let shape_tile = MatrixShape::new(1024, cols)
        .map_err(|err| ProbeError::InvalidReport(format!("invalid probe matrix shape: {err}")))?;
    let sb_per_row = shape_tile.super_blocks_per_row();
    let row_bytes = sb_per_row * core::mem::size_of::<Iq4XsBlock>();
    let target_usize = usize::try_from(effective_bytes)
        .map_err(|_| ProbeError::InvalidReport("CPU bench buffer size overflow".to_owned()))?;
    let total_rows = (target_usize / row_bytes).max(64);
    let tile_rows = total_rows.min(1024);

    let block = Iq4XsBlock::from_parts(0x3800, 0x5a5a, [0x12, 0x34, 0x56, 0x78], [0x5a; 128]);
    let cold_weights = vec![block; total_rows * sb_per_row];
    let mut raw_act = [0.0_f32; QK_K];
    for (idx, val) in raw_act.iter_mut().enumerate() {
        *val = ((idx as f32) - 128.0) * 0.01;
    }
    let act_block = Q8KBlock::quantize(&raw_act)
        .map_err(|err| ProbeError::InvalidReport(format!("Q8_K quantize failed: {err}")))?;
    let acts = vec![act_block; sb_per_row];

    let threads = std::thread::available_parallelism()
        .map(core::num::NonZeroUsize::get)
        .unwrap_or(DEFAULT_CPU_THREADS)
        .clamp(1, 32);
    let mut cpu = CpuBackend::new(
        format!("Host {} CPU", arch.as_str()),
        system_memory_bytes,
        1.0,
        DEFAULT_CPU_CACHE_BYTES,
        tile_rows,
        threads,
    )?;
    let mut out = vec![0.0_f32; tile_rows];
    let col_batch = ColumnBatch::new(1)
        .map_err(|err| ProbeError::InvalidReport(format!("invalid column batch: {err}")))?;

    let sweep_once = |backend: &mut CpuBackend, sink: &mut [f32]| -> Result<usize, ProbeError> {
        let mut row_cursor = 0usize;
        let mut bytes_read = 0usize;
        while row_cursor < total_rows {
            let chunk_rows = (total_rows - row_cursor).min(tile_rows);
            let shape = MatrixShape::new(chunk_rows, cols).map_err(|err| {
                ProbeError::InvalidReport(format!("invalid tile matrix shape: {err}"))
            })?;
            let rows = RowRange::new(0, chunk_rows, chunk_rows)
                .map_err(|err| ProbeError::InvalidReport(format!("invalid row range: {err}")))?;
            let w_start = row_cursor * sb_per_row;
            let w_end = w_start + chunk_rows * sb_per_row;
            let job = RowSliceJob {
                shape,
                rows,
                columns: col_batch,
                weight_blocks: &cold_weights[w_start..w_end],
                activation_blocks: &acts,
            };
            let pending = backend.submit_row_slice(&job)?;
            backend.finish_row_slice(pending, &mut sink[..chunk_rows])?;
            bytes_read += chunk_rows * row_bytes;
            row_cursor += chunk_rows;
        }
        Ok(bytes_read)
    };

    // Warmup sweep.
    let _ = sweep_once(&mut cpu, &mut out)?;

    let passes: u32 = if effective_bytes >= 512 * MIB { 2 } else { 4 };
    let t0 = Instant::now();
    let mut total_bytes_read = 0usize;
    for _ in 0..passes {
        total_bytes_read = total_bytes_read.saturating_add(sweep_once(&mut cpu, &mut out)?);
    }
    let secs = t0.elapsed().as_secs_f64();
    if secs <= 0.0 || !secs.is_finite() {
        return Err(ProbeError::InvalidReport(
            "non-positive elapsed duration during CPU streaming-read probe".to_owned(),
        ));
    }
    let gbps = round_measured_gbps((total_bytes_read as f64) / (secs * 1e9))?;
    let caps = DeviceCapabilities::new(
        DeviceKind::Cpu,
        format!("Host {} CPU", arch.as_str()),
        MemoryTopology::UnifiedFlat,
        system_memory_bytes,
        gbps,
        DEFAULT_CPU_CACHE_BYTES,
        vec![WeightFormat::CpuTiledIq4Xs],
        QuantType::ALL.to_vec(),
    )?;
    Ok(caps)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct KfdTopologySummary {
    gfx_name: Option<String>,
    lds_bytes: Option<u64>,
    is_apu: bool,
}

fn parse_kfd_gfx_target_version(ver: u64) -> Result<Option<GfxArch>, ProbeError> {
    if ver == 0 {
        return Ok(None);
    }
    let major = ver / 10_000;
    let minor = (ver / 100) % 100;
    let stepping = ver % 100;
    if major == 0 || minor > 0xf || stepping > 0xf {
        return Err(ProbeError::InvalidSysfs(format!(
            "malformed KFD gfx_target_version `{ver}`"
        )));
    }
    let candidate = format!("gfx{major}{minor:x}{stepping:x}");
    GfxArch::parse(&candidate)
        .map(Some)
        .map_err(ProbeError::Backend)
}

const fn is_known_rdna_apu_arch(gfx: &str) -> bool {
    matches!(
        gfx.as_bytes(),
        b"gfx1035" | b"gfx1036" | b"gfx1103" | b"gfx1150" | b"gfx1151" | b"gfx1152" | b"gfx1153"
    )
}

fn read_kfd_topology_summary(
    sysfs_root: &Path,
    target_pci_id: &str,
) -> Result<Option<KfdTopologySummary>, ProbeError> {
    let nodes_dir = sysfs_root
        .join("class")
        .join("kfd")
        .join("kfd")
        .join("topology")
        .join("nodes");
    let Ok(entries) = fs::read_dir(&nodes_dir) else {
        return Ok(None);
    };
    let mut node_dirs: Vec<(u32, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else {
            continue;
        };
        if let Ok(idx) = s.parse::<u32>() {
            node_dirs.push((idx, entry.path()));
        }
    }
    node_dirs.sort_by_key(|(idx, _)| *idx);

    struct RawKfdGpuNode {
        device_id: Option<u64>,
        cpu_cores_count: u64,
        mem_banks_count: Option<u64>,
        gfx_ver: u64,
        lds_kb: u64,
    }

    let mut gpu_nodes: Vec<RawKfdGpuNode> = Vec::new();
    for (_idx, dir) in node_dirs {
        let Ok(props) = read_sysfs_string(&dir.join("properties")) else {
            continue;
        };
        let mut simd_count: u64 = 0;
        let mut device_id: Option<u64> = None;
        let mut cpu_cores_count: u64 = 0;
        let mut mem_banks_count: Option<u64> = None;
        let mut gfx_ver: u64 = 0;
        let mut lds_kb: u64 = 0;
        for line in props.lines() {
            let mut parts = line.split_whitespace();
            let (Some(k), Some(v_raw)) = (parts.next(), parts.next()) else {
                continue;
            };
            let Ok(v) = v_raw.parse::<u64>() else {
                continue;
            };
            match k {
                "simd_count" => simd_count = v,
                "device_id" if v > 0 => device_id = Some(v),
                "cpu_cores_count" => cpu_cores_count = v,
                "mem_banks_count" => mem_banks_count = Some(v),
                "gfx_target_version" => gfx_ver = v,
                "lds_size_in_kb" => lds_kb = v,
                _ => {}
            }
        }
        if simd_count == 0 {
            continue;
        }
        gpu_nodes.push(RawKfdGpuNode {
            device_id,
            cpu_cores_count,
            mem_banks_count,
            gfx_ver,
            lds_kb,
        });
    }

    let want_dev_id = target_pci_id
        .split_once(':')
        .and_then(|(_, hex_dev)| u64::from_str_radix(hex_dev, 16).ok());
    let chosen = gpu_nodes
        .iter()
        .find(|n| want_dev_id.is_some() && n.device_id == want_dev_id)
        .or_else(|| {
            (gpu_nodes.len() == 1)
                .then(|| gpu_nodes.first().filter(|n| n.device_id.is_none()))
                .flatten()
        });

    let Some(node) = chosen else {
        return Ok(None);
    };
    let gfx_arch = parse_kfd_gfx_target_version(node.gfx_ver)?;
    let is_apu = node.cpu_cores_count > 0
        || node.mem_banks_count == Some(0)
        || gfx_arch
            .as_ref()
            .is_some_and(|g| is_known_rdna_apu_arch(g.as_str()));
    let lds_bytes = if node.lds_kb > 0 {
        Some(node.lds_kb.checked_mul(1024).ok_or_else(|| {
            ProbeError::InvalidSysfs("KFD lds_size_in_kb byte overflow".to_owned())
        })?)
    } else {
        None
    };
    Ok(Some(KfdTopologySummary {
        gfx_name: gfx_arch.map(|g| g.as_str().to_owned()),
        lds_bytes,
        is_apu,
    }))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SysfsAccelerator {
    vendor: ProbeVendor,
    driver: ProbeDriver,
    pci_id: String,
    dev_dir: PathBuf,
    vram_hint_bytes: u64,
}

fn parse_uevent_driver_and_pci(
    uevent: &str,
    dev_dir: &Path,
) -> Option<(ProbeVendor, ProbeDriver, String)> {
    let mut driver_raw: Option<&str> = None;
    let mut pci_raw: Option<&str> = None;
    for line in uevent.lines() {
        if let Some(d) = line.strip_prefix("DRIVER=") {
            driver_raw = Some(d.trim());
        } else if let Some(p) = line.strip_prefix("PCI_ID=") {
            pci_raw = Some(p.trim());
        }
    }
    let (vendor, driver) = match driver_raw? {
        "amdgpu" => (ProbeVendor::Amd, ProbeDriver::Amdgpu),
        "xe" => (ProbeVendor::Intel, ProbeDriver::Xe),
        "nvidia" => (ProbeVendor::Nvidia, ProbeDriver::Nvidia),
        _ => return None,
    };

    let pci_source = match pci_raw {
        Some(p) => p.to_owned(),
        None => {
            let v = read_sysfs_string(&dev_dir.join("vendor")).ok()?;
            let d = read_sysfs_string(&dev_dir.join("device")).ok()?;
            format!("{}:{}", v.trim(), d.trim())
        }
    };
    Some((vendor, driver, pci_source))
}

fn discover_sysfs_accelerator(sysfs_root: &Path) -> Result<Option<SysfsAccelerator>, ProbeError> {
    let mut candidates: Vec<SysfsAccelerator> = Vec::new();
    let drm_dir = sysfs_root.join("class").join("drm");
    if let Ok(read_dir) = fs::read_dir(&drm_dir) {
        let mut cards: Vec<(u32, PathBuf)> = Vec::new();
        for entry in read_dir {
            let entry = entry.map_err(|err| ProbeError::Io {
                path: drm_dir.clone(),
                detail: err.to_string(),
            })?;
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else {
                continue;
            };
            if let Some(digits) = name.strip_prefix("card")
                && !digits.is_empty()
                && digits.bytes().all(|b| b.is_ascii_digit())
                && let Ok(idx) = digits.parse::<u32>()
            {
                cards.push((idx, entry.path().join("device")));
            }
        }
        cards.sort_by_key(|(idx, _)| *idx);

        for (_idx, dev_dir) in cards {
            let Ok(uevent) = read_sysfs_string(&dev_dir.join("uevent")) else {
                continue;
            };
            let Some((vendor, driver, pci_source)) = parse_uevent_driver_and_pci(&uevent, &dev_dir)
            else {
                continue;
            };
            let (v_prefix, pci_id) = normalize_pci_id(&pci_source, vendor)?;
            if v_prefix != vendor.expected_pci_vendor() {
                return Err(ProbeError::InvalidPciId(format!(
                    "`{pci_source}` does not match driver {driver:?}"
                )));
            }
            let vram_hint_bytes = read_sysfs_string(&dev_dir.join("mem_info_vram_total"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(0);
            candidates.push(SysfsAccelerator {
                vendor,
                driver,
                pci_id,
                dev_dir,
                vram_hint_bytes,
            });
        }
    }

    // Headless NVIDIA nodes (or dual-GPU nodes with an `amdgpu`/`xe` motherboard iGPU at `card0`
    // and a discrete NVIDIA GPU without `nvidia-drm`) expose `DRIVER=nvidia` under `bus/pci/devices`.
    if !candidates.iter().any(|c| c.vendor == ProbeVendor::Nvidia) {
        let pci_devices_dir = sysfs_root.join("bus").join("pci").join("devices");
        if let Ok(read_dir) = fs::read_dir(&pci_devices_dir) {
            let mut slots: Vec<(String, PathBuf)> = Vec::new();
            for entry in read_dir {
                let entry = entry.map_err(|err| ProbeError::Io {
                    path: pci_devices_dir.clone(),
                    detail: err.to_string(),
                })?;
                if let Some(name) = entry.file_name().to_str() {
                    slots.push((name.to_owned(), entry.path()));
                }
            }
            slots.sort_by(|a, b| a.0.cmp(&b.0));

            for (_slot, dev_dir) in slots {
                let Ok(uevent) = read_sysfs_string(&dev_dir.join("uevent")) else {
                    continue;
                };
                let Some((vendor, driver, pci_source)) =
                    parse_uevent_driver_and_pci(&uevent, &dev_dir)
                else {
                    continue;
                };
                if driver != ProbeDriver::Nvidia {
                    continue;
                }
                let (v_prefix, pci_id) = normalize_pci_id(&pci_source, vendor)?;
                if v_prefix != vendor.expected_pci_vendor() {
                    return Err(ProbeError::InvalidPciId(format!(
                        "`{pci_source}` does not match driver {driver:?}"
                    )));
                }
                candidates.push(SysfsAccelerator {
                    vendor,
                    driver,
                    pci_id,
                    dev_dir,
                    vram_hint_bytes: 0,
                });
            }
        }
    }

    // Select by `Nvidia > Amd > Intel` precedence (matching `fwe-operator` node scheduling),
    // preferring larger dedicated `mem_info_vram_total` among multiple `amdgpu` devices (e.g.,
    // discrete Radeon ahead of a motherboard AM5 iGPU) and preserving `cardN` order on ties.
    candidates.sort_by_key(|c| {
        (
            c.vendor.discovery_rank(),
            core::cmp::Reverse(c.vram_hint_bytes),
        )
    });
    Ok(candidates.into_iter().next())
}

fn parse_required_sysfs_u64(dev_dir: &Path, file_name: &str) -> Result<u64, ProbeError> {
    let path = dev_dir.join(file_name);
    let raw = read_sysfs_string(&path).map_err(|_| {
        ProbeError::InvalidSysfs(format!(
            "missing required sysfs attribute `{}`",
            path.display()
        ))
    })?;
    let trimmed = raw.trim();
    trimmed.parse::<u64>().map_err(|err| {
        ProbeError::InvalidSysfs(format!(
            "invalid integer `{trimmed}` in `{}`: {err}",
            path.display()
        ))
    })
}

fn probe_node_with(
    cfg: &ProbeCliConfig,
    arch: ProbeArch,
    page_size_bytes: u64,
    runtime: &dyn RuntimeAcceleratorProbe,
) -> Result<NodeProbeReport, ProbeError> {
    validate_page_size(page_size_bytes)?;
    let meminfo_bytes =
        read_bounded(&cfg.proc_meminfo, MAX_MEMINFO_BYTES).map_err(|err| ProbeError::Io {
            path: cfg.proc_meminfo.clone(),
            detail: err.to_string(),
        })?;
    let meminfo_text = String::from_utf8(meminfo_bytes).map_err(|err| ProbeError::Io {
        path: cfg.proc_meminfo.clone(),
        detail: format!("invalid UTF-8: {err}"),
    })?;
    let meminfo = parse_proc_meminfo(&meminfo_text)?;

    let bench_bytes = match cfg.bench_mib {
        Some(mib) => Some(
            mib.checked_mul(MIB)
                .ok_or_else(|| ProbeError::CliUsage("--bench-mib byte overflow".to_owned()))?,
        ),
        None => None,
    };

    let cpu_caps = match bench_bytes {
        Some(bytes) => Some(measure_cpu_streaming_read_gbps(
            arch,
            meminfo.mem_total_bytes,
            meminfo.mem_available_bytes,
            bytes,
        )?),
        None => None,
    };
    let cpu_bandwidth_gbps = cpu_caps
        .as_ref()
        .map(DeviceCapabilities::sustained_bandwidth_gbps);

    let sysfs_accel = discover_sysfs_accelerator(&cfg.sysfs_root)?;

    match sysfs_accel {
        Some(accel) if accel.driver == ProbeDriver::Amdgpu => {
            let vram = parse_required_sysfs_u64(&accel.dev_dir, "mem_info_vram_total")?;
            let gtt = parse_required_sysfs_u64(&accel.dev_dir, "mem_info_gtt_total")?;
            if vram == 0 && gtt == 0 {
                return Err(ProbeError::InvalidSysfs(
                    "amdgpu reported zero bytes for both mem_info_vram_total and mem_info_gtt_total"
                        .to_owned(),
                ));
            }
            let kfd = read_kfd_topology_summary(&cfg.sysfs_root, &accel.pci_id)?;
            let kfd_is_apu = kfd.as_ref().is_some_and(|k| k.is_apu);
            let hip_hint = HipTargetHint {
                expected_vram_bytes: vram,
                expected_gtt_bytes: gtt,
                system_memory_bytes: meminfo.mem_total_bytes,
                expected_gfx: kfd.as_ref().and_then(|k| k.gfx_name.as_deref()),
                expected_apu: kfd.as_ref().map(|k| k.is_apu),
            };

            if let Some((live_caps, measured_gpu_bw)) =
                runtime.probe_live_hip(bench_bytes, hip_hint)?
            {
                let is_apu = live_caps.memory_topology() == MemoryTopology::UnifiedWithCarveOut
                    || kfd_is_apu;
                if !is_apu && vram == 0 {
                    return Err(ProbeError::InvalidSysfs(
                        "discrete amdgpu reported zero bytes in mem_info_vram_total".to_owned(),
                    ));
                }
                let topology = if is_apu {
                    MemoryTopology::UnifiedWithCarveOut
                } else {
                    MemoryTopology::Discrete
                };
                let memory_bytes = if is_apu {
                    vram.checked_add(gtt).ok_or_else(|| {
                        ProbeError::InvalidSysfs(
                            "amdgpu mem_info_vram_total + mem_info_gtt_total overflow".to_owned(),
                        )
                    })?
                } else {
                    vram
                };
                let normalized_caps = DeviceCapabilities::new(
                    DeviceKind::Hip,
                    live_caps.name(),
                    topology,
                    memory_bytes,
                    live_caps.sustained_bandwidth_gbps(),
                    live_caps.on_chip_sram_bytes(),
                    live_caps.supported_formats().to_vec(),
                    live_caps.supported_quants().to_vec(),
                )?;
                let ts = if measured_gpu_bw.is_some() || cpu_bandwidth_gbps.is_some() {
                    Some(runtime.now_rfc3339()?)
                } else {
                    None
                };
                if measured_gpu_bw.is_some() {
                    return NodeProbeReport::from_device_capabilities(
                        &normalized_caps,
                        HostProbeContext {
                            arch,
                            driver: ProbeDriver::Amdgpu,
                            pci_id: accel.pci_id,
                            order: HIP_REFERENCE_ORDER,
                            system_memory_bytes: meminfo.mem_total_bytes,
                            vram_bytes: Some(vram),
                            gtt_bytes: Some(gtt),
                            page_size_bytes,
                            cpu_capabilities: cpu_caps,
                            measured_at: ts,
                        },
                    );
                }
                let sram_u64 =
                    u64::try_from(normalized_caps.on_chip_sram_bytes()).map_err(|_| {
                        ProbeError::InvalidReport("on_chip_sram_bytes overflow".to_owned())
                    })?;
                return NodeProbeReport {
                    arch,
                    vendor: ProbeVendor::Amd,
                    driver: ProbeDriver::Amdgpu,
                    pci_id: accel.pci_id,
                    device_name: normalized_caps.name().to_owned(),
                    order_id: HIP_REFERENCE_ORDER.order_id().to_owned(),
                    memory_topology: topology.into(),
                    memory_bytes,
                    system_memory_bytes: meminfo.mem_total_bytes,
                    vram_bytes: Some(vram),
                    gtt_bytes: Some(gtt),
                    page_size_bytes,
                    gpu_bandwidth_gbps: None,
                    cpu_bandwidth_gbps,
                    on_chip_sram_bytes: Some(sram_u64),
                    supported_formats: vec![WeightFormatWire::GpuWarpIq4Xs],
                    supported_quants: HIP_SUPPORTED_QUANTS
                        .iter()
                        .copied()
                        .map(QuantTypeWire::from)
                        .collect(),
                    measured_at: ts,
                }
                .validated();
            }

            let is_apu = kfd_is_apu;
            if !is_apu && vram == 0 {
                return Err(ProbeError::InvalidSysfs(
                    "discrete amdgpu reported zero bytes in mem_info_vram_total".to_owned(),
                ));
            }
            let topology = if is_apu {
                MemoryTopology::UnifiedWithCarveOut
            } else {
                MemoryTopology::Discrete
            };
            let memory_bytes = if is_apu {
                vram.checked_add(gtt).ok_or_else(|| {
                    ProbeError::InvalidSysfs(
                        "amdgpu mem_info_vram_total + mem_info_gtt_total overflow".to_owned(),
                    )
                })?
            } else {
                vram
            };
            let device_name = kfd
                .as_ref()
                .and_then(|k| k.gfx_name.clone())
                .unwrap_or_else(|| format!("AMD GPU ({})", accel.pci_id));
            let sram_bytes = kfd
                .as_ref()
                .and_then(|k| k.lds_bytes)
                .unwrap_or(DEFAULT_AMD_LDS_BYTES);
            let measured_at = if cpu_bandwidth_gbps.is_some() {
                Some(runtime.now_rfc3339()?)
            } else {
                None
            };
            NodeProbeReport {
                arch,
                vendor: ProbeVendor::Amd,
                driver: ProbeDriver::Amdgpu,
                pci_id: accel.pci_id,
                device_name,
                order_id: HIP_REFERENCE_ORDER.order_id().to_owned(),
                memory_topology: topology.into(),
                memory_bytes,
                system_memory_bytes: meminfo.mem_total_bytes,
                vram_bytes: Some(vram),
                gtt_bytes: Some(gtt),
                page_size_bytes,
                gpu_bandwidth_gbps: None,
                cpu_bandwidth_gbps,
                on_chip_sram_bytes: Some(sram_bytes),
                supported_formats: vec![WeightFormatWire::GpuWarpIq4Xs],
                supported_quants: HIP_SUPPORTED_QUANTS
                    .iter()
                    .copied()
                    .map(QuantTypeWire::from)
                    .collect(),
                measured_at,
            }
            .validated()
        }
        Some(accel) if accel.driver == ProbeDriver::Xe => {
            if let Ok(entries) = fs::read_dir(&accel.dev_dir) {
                for item in entries.flatten() {
                    if item
                        .file_name()
                        .to_str()
                        .is_some_and(|n| n.starts_with("mem_info_"))
                    {
                        return Err(ProbeError::InvalidSysfs(
                            "unexpected mem_info_* sysfs pool on Intel xe iGPU".to_owned(),
                        ));
                    }
                }
            }
            let label = read_sysfs_string(&accel.dev_dir.join("label"))
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Intel Xe Graphics ({})", accel.pci_id));
            let measured_at = if cpu_bandwidth_gbps.is_some() {
                Some(runtime.now_rfc3339()?)
            } else {
                None
            };
            NodeProbeReport {
                arch,
                vendor: ProbeVendor::Intel,
                driver: ProbeDriver::Xe,
                pci_id: accel.pci_id,
                device_name: label,
                order_id: ReferenceOrder::IeeeLane32.order_id().to_owned(),
                memory_topology: MemoryTopologyWire::UnifiedFlat,
                memory_bytes: meminfo.mem_total_bytes,
                system_memory_bytes: meminfo.mem_total_bytes,
                vram_bytes: None,
                gtt_bytes: None,
                page_size_bytes,
                gpu_bandwidth_gbps: None,
                cpu_bandwidth_gbps,
                on_chip_sram_bytes: Some(DEFAULT_INTEL_SLM_BYTES),
                supported_formats: Vec::new(),
                supported_quants: Vec::new(),
                measured_at,
            }
            .validated()
        }
        Some(accel) => {
            let nv_smi = runtime.query_nvidia_smi();
            build_nvidia_probe_report(
                arch,
                Some(&accel.pci_id),
                page_size_bytes,
                meminfo.mem_total_bytes,
                cpu_caps,
                &nv_smi,
                bench_bytes,
                runtime,
                &cfg.sysfs_root,
            )
        }
        None => {
            let nv_smi = runtime.query_nvidia_smi();
            if nv_smi.is_empty() {
                return Err(ProbeError::NoSupportedAccelerator {
                    sysfs_root: cfg.sysfs_root.clone(),
                });
            }
            build_nvidia_probe_report(
                arch,
                None,
                page_size_bytes,
                meminfo.mem_total_bytes,
                cpu_caps,
                &nv_smi,
                bench_bytes,
                runtime,
                &cfg.sysfs_root,
            )
        }
    }
}

fn nvidia_name_matches_live(live_name: &str, smi_name: &str) -> bool {
    live_name == smi_name
        || live_name
            .strip_prefix(smi_name)
            .is_some_and(|rest| rest.starts_with(" (sm_"))
}

fn select_nvidia_pci_and_query<'a>(
    sysfs_pci_id: Option<&str>,
    nv_smi: &'a [NvidiaDeviceQuery],
    live_caps: Option<&DeviceCapabilities>,
    system_memory_bytes: u64,
) -> (Option<String>, Option<&'a NvidiaDeviceQuery>) {
    if let Some(caps) = live_caps {
        let is_uma = caps.memory_topology() == MemoryTopology::UnifiedFlat;
        let name_matches: Vec<(usize, &'a NvidiaDeviceQuery)> = nv_smi
            .iter()
            .enumerate()
            .filter(|(_, q)| nvidia_name_matches_live(caps.name(), &q.name))
            .collect();
        let pool: Vec<(usize, &'a NvidiaDeviceQuery)> = if !name_matches.is_empty() {
            name_matches
        } else {
            nv_smi
                .iter()
                .enumerate()
                .filter(|(_, q)| match (is_uma, q.memory_total_bytes) {
                    (true, None) => true,
                    (true, Some(mem)) => {
                        let tol_caps = (caps.memory_bytes() / 16).max(64 * MIB);
                        let tol_sys = (system_memory_bytes / 16).max(64 * MIB);
                        mem.abs_diff(caps.memory_bytes()) <= tol_caps
                            || mem.abs_diff(system_memory_bytes) <= tol_sys
                    }
                    (false, Some(mem)) => {
                        let tol = (caps.memory_bytes() / 16).max(64 * MIB);
                        mem.abs_diff(caps.memory_bytes()) <= tol
                    }
                    (false, None) => false,
                })
                .collect()
        };
        let best = pool.into_iter().min_by_key(|(idx, q)| {
            let mem_diff = match (is_uma, q.memory_total_bytes) {
                (true, None) => 0,
                (true, Some(mem)) => mem
                    .abs_diff(caps.memory_bytes())
                    .min(mem.abs_diff(system_memory_bytes)),
                (false, Some(mem)) => mem.abs_diff(caps.memory_bytes()),
                (false, None) => u64::MAX,
            };
            let sysfs_tie = u8::from(Some(q.pci_id.as_str()) != sysfs_pci_id);
            (mem_diff, sysfs_tie, *idx)
        });
        if let Some((_, q)) = best {
            return (Some(q.pci_id.clone()), Some(q));
        }
        let fallback_pci = if nv_smi.len() == 1 {
            Some(nv_smi[0].pci_id.clone())
        } else {
            sysfs_pci_id
                .map(str::to_owned)
                .or_else(|| nv_smi.first().map(|q| q.pci_id.clone()))
        };
        return (fallback_pci, None);
    }

    let best_smi = nv_smi.iter().enumerate().min_by_key(|(idx, q)| {
        let cap = q.memory_total_bytes.unwrap_or(system_memory_bytes);
        let sysfs_tie = u8::from(Some(q.pci_id.as_str()) != sysfs_pci_id);
        (core::cmp::Reverse(cap), sysfs_tie, *idx)
    });
    if let Some((_, q)) = best_smi {
        (Some(q.pci_id.clone()), Some(q))
    } else {
        (sysfs_pci_id.map(str::to_owned), None)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_nvidia_probe_report(
    arch: ProbeArch,
    sysfs_pci_id: Option<&str>,
    page_size_bytes: u64,
    system_memory_bytes: u64,
    cpu_caps: Option<DeviceCapabilities>,
    nv_smi: &[NvidiaDeviceQuery],
    bench_bytes: Option<u64>,
    runtime: &dyn RuntimeAcceleratorProbe,
    sysfs_root: &Path,
) -> Result<NodeProbeReport, ProbeError> {
    let cpu_bandwidth_gbps = cpu_caps
        .as_ref()
        .map(DeviceCapabilities::sustained_bandwidth_gbps);

    let live_cuda = runtime.probe_live_cuda(bench_bytes)?;
    let (maybe_pci_id, selected_smi) = select_nvidia_pci_and_query(
        sysfs_pci_id,
        nv_smi,
        live_cuda.as_ref().map(|(caps, _)| caps),
        system_memory_bytes,
    );
    let Some(pci_id) = maybe_pci_id else {
        return Err(ProbeError::NoSupportedAccelerator {
            sysfs_root: sysfs_root.to_path_buf(),
        });
    };

    if let Some((live_caps, measured_gpu_bw)) = live_cuda {
        let (vram_bytes, normalized_memory_bytes) = match live_caps.memory_topology() {
            MemoryTopology::UnifiedFlat => (None, system_memory_bytes),
            MemoryTopology::Discrete
            | MemoryTopology::UnifiedWithCarveOut
            | MemoryTopology::TwoTierNuma => {
                (Some(live_caps.memory_bytes()), live_caps.memory_bytes())
            }
        };
        let normalized_caps = DeviceCapabilities::new(
            DeviceKind::Cuda,
            live_caps.name(),
            live_caps.memory_topology(),
            normalized_memory_bytes,
            live_caps.sustained_bandwidth_gbps(),
            live_caps.on_chip_sram_bytes(),
            live_caps.supported_formats().to_vec(),
            live_caps.supported_quants().to_vec(),
        )?;
        let ts = if measured_gpu_bw.is_some() || cpu_bandwidth_gbps.is_some() {
            Some(runtime.now_rfc3339()?)
        } else {
            None
        };
        if measured_gpu_bw.is_some() {
            return NodeProbeReport::from_device_capabilities(
                &normalized_caps,
                HostProbeContext {
                    arch,
                    driver: ProbeDriver::Nvidia,
                    pci_id,
                    order: CUDA_REFERENCE_ORDER,
                    system_memory_bytes,
                    vram_bytes,
                    gtt_bytes: None,
                    page_size_bytes,
                    cpu_capabilities: cpu_caps,
                    measured_at: ts,
                },
            );
        }
        let sram_u64 = u64::try_from(normalized_caps.on_chip_sram_bytes())
            .map_err(|_| ProbeError::InvalidReport("on_chip_sram_bytes overflow".to_owned()))?;
        return NodeProbeReport {
            arch,
            vendor: ProbeVendor::Nvidia,
            driver: ProbeDriver::Nvidia,
            pci_id,
            device_name: normalized_caps.name().to_owned(),
            order_id: CUDA_REFERENCE_ORDER.order_id().to_owned(),
            memory_topology: normalized_caps.memory_topology().into(),
            memory_bytes: normalized_memory_bytes,
            system_memory_bytes,
            vram_bytes,
            gtt_bytes: None,
            page_size_bytes,
            gpu_bandwidth_gbps: None,
            cpu_bandwidth_gbps,
            on_chip_sram_bytes: Some(sram_u64),
            supported_formats: vec![WeightFormatWire::GpuWarpIq4Xs],
            supported_quants: CUDA_SUPPORTED_QUANTS
                .iter()
                .copied()
                .map(QuantTypeWire::from)
                .collect(),
            measured_at: ts,
        }
        .validated();
    }

    let Some(q) = selected_smi else {
        return Err(ProbeError::InvalidSysfs(format!(
            "NVIDIA device `{pci_id}` discovered in sysfs, but neither CUDA driver nor `nvidia-smi` could query device memory topology"
        )));
    };
    let (device_name, vram_bytes) = (q.name.clone(), q.memory_total_bytes);
    let (topology, memory_bytes) = match vram_bytes {
        Some(vram) => (MemoryTopologyWire::Discrete, vram),
        None => (MemoryTopologyWire::UnifiedFlat, system_memory_bytes),
    };
    let measured_at = if cpu_bandwidth_gbps.is_some() {
        Some(runtime.now_rfc3339()?)
    } else {
        None
    };

    NodeProbeReport {
        arch,
        vendor: ProbeVendor::Nvidia,
        driver: ProbeDriver::Nvidia,
        pci_id,
        device_name,
        order_id: CUDA_REFERENCE_ORDER.order_id().to_owned(),
        memory_topology: topology,
        memory_bytes,
        system_memory_bytes,
        vram_bytes,
        gtt_bytes: None,
        page_size_bytes,
        gpu_bandwidth_gbps: None,
        cpu_bandwidth_gbps,
        on_chip_sram_bytes: Some(DEFAULT_NVIDIA_SMEM_BYTES),
        supported_formats: vec![WeightFormatWire::GpuWarpIq4Xs],
        supported_quants: CUDA_SUPPORTED_QUANTS
            .iter()
            .copied()
            .map(QuantTypeWire::from)
            .collect(),
        measured_at,
    }
    .validated()
}

/// Entry point for `fwe probe-node`.
pub fn cmd_probe_node(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let env_sysfs = env::var_os(ENV_SYSFS_ROOT).map(PathBuf::from);
    let cfg = parse_cli_args(args, env_sysfs)?;
    let arch = ProbeArch::detect_host()?;
    let page_size_bytes = detect_host_page_size_bytes(Path::new(DEFAULT_PROC_SMAPS))?;
    let report = probe_node_with(&cfg, arch, page_size_bytes, &LiveRuntimeProbe)?;
    let json_line = report.to_json_line()?;
    let _ = NodeProbeReport::parse_json(&json_line)?;
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "{json_line}")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ffi::CStr;
    use fwe_core::backend::{
        CompiledModule, DevicePtr, HostBuffer, HostKind, ModuleHandle, SharedHostRegion,
    };

    fn s_args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[derive(Debug, Default)]
    struct StubRuntimeProbe {
        nv_smi: Vec<NvidiaDeviceQuery>,
        live_cuda: Option<(DeviceCapabilities, Option<f64>)>,
        live_hip: Option<(DeviceCapabilities, Option<f64>)>,
    }

    impl RuntimeAcceleratorProbe for StubRuntimeProbe {
        fn query_nvidia_smi(&self) -> Vec<NvidiaDeviceQuery> {
            self.nv_smi.clone()
        }

        fn probe_live_cuda(
            &self,
            _bench_bytes: Option<u64>,
        ) -> Result<Option<(DeviceCapabilities, Option<f64>)>, ProbeError> {
            Ok(self.live_cuda.clone())
        }

        fn probe_live_hip(
            &self,
            _bench_bytes: Option<u64>,
            hint: HipTargetHint<'_>,
        ) -> Result<Option<(DeviceCapabilities, Option<f64>)>, ProbeError> {
            if let Some((caps, bw)) = &self.live_hip {
                let target_gfx = caps
                    .name()
                    .rsplit_once('(')
                    .and_then(|(_, rest)| rest.strip_suffix(')'))
                    .unwrap_or_else(|| caps.name());
                let unified = caps.memory_topology() == MemoryTopology::UnifiedWithCarveOut;
                if !hip_device_matches_hint(target_gfx, unified, caps.memory_bytes(), hint) {
                    return Ok(None);
                }
                return Ok(Some((caps.clone(), *bw)));
            }
            Ok(None)
        }

        fn now_rfc3339(&self) -> Result<String, ProbeError> {
            Ok("2026-12-19T00:00:00Z".to_owned())
        }
    }

    #[test]
    fn amdgpu_sysfs_and_kfd_probe_skips_bmc_and_roundtrips_device_capabilities()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let sysfs = dir.path().join("sys");
        let meminfo_path = dir.path().join("meminfo");
        fs::write(
            &meminfo_path,
            "MemTotal:       64172032 kB\nMemFree:        59820144 kB\nMemAvailable:   61240320 kB\n",
        )?;

        // card0 is a BMC display adapter (`DRIVER=ast`) and `card1-DP-1` is a connector entry; both are skipped.
        let card0_dev = sysfs.join("class/drm/card0/device");
        fs::create_dir_all(&card0_dev)?;
        fs::write(card0_dev.join("uevent"), "DRIVER=ast\nPCI_ID=1A03:2000\n")?;
        fs::create_dir_all(sysfs.join("class/drm/card1-DP-1"))?;

        let card1_dev = sysfs.join("class/drm/card1/device");
        fs::create_dir_all(&card1_dev)?;
        fs::write(
            card1_dev.join("uevent"),
            "DRIVER=amdgpu\nPCI_CLASS=38000\nPCI_ID=1002:1586\n",
        )?;
        fs::write(card1_dev.join("mem_info_vram_total"), "137438953472\n")?;
        fs::write(card1_dev.join("mem_info_gtt_total"), "33285996544\n")?;

        // KFD node 0 has `gfx_target_version 110501` (`gfx1151`), `lds_size_in_kb 64`, and APU `cpu_cores_count > 0`.
        let kfd_node0 = sysfs.join("class/kfd/kfd/topology/nodes/0");
        fs::create_dir_all(&kfd_node0)?;
        fs::write(
            kfd_node0.join("properties"),
            "cpu_cores_count 32\nsimd_count 80\ngfx_target_version 110501\nlds_size_in_kb 64\n",
        )?;

        let cfg = ProbeCliConfig {
            sysfs_root: sysfs,
            proc_meminfo: meminfo_path,
            bench_mib: Some(4),
        };
        // Live HIP reports only the 128 GiB local VRAM carve-out pool from `hipMemGetInfo`, while
        // `probe_node_with` normalizes `UnifiedWithCarveOut` `memory_bytes` to `vram + gtt` (159 GiB)
        // so live-HIP and sysfs-only paths agree identically.
        let raw_hip_caps = DeviceCapabilities::new(
            DeviceKind::Hip,
            "gfx1151",
            MemoryTopology::UnifiedWithCarveOut,
            137_438_953_472,
            241.5,
            65_536,
            vec![WeightFormat::GpuWarpIq4Xs],
            HIP_SUPPORTED_QUANTS.to_vec(),
        )?;
        let expected_hip_caps = DeviceCapabilities::new(
            DeviceKind::Hip,
            "gfx1151",
            MemoryTopology::UnifiedWithCarveOut,
            170_724_950_016,
            241.5,
            65_536,
            vec![WeightFormat::GpuWarpIq4Xs],
            HIP_SUPPORTED_QUANTS.to_vec(),
        )?;
        let stub = StubRuntimeProbe {
            live_hip: Some((raw_hip_caps, Some(241.5))),
            ..Default::default()
        };
        let report = probe_node_with(&cfg, ProbeArch::Amd64, 4096, &stub)?;
        assert_eq!(report.vendor, ProbeVendor::Amd);
        assert_eq!(report.driver, ProbeDriver::Amdgpu);
        assert_eq!(report.pci_id, "1002:1586");
        assert_eq!(report.device_name, "gfx1151");
        assert_eq!(report.order_id, "ieee-lane32@v1");
        assert_eq!(
            report.memory_topology,
            MemoryTopologyWire::UnifiedWithCarveOut
        );
        assert_eq!(report.memory_bytes, 170_724_950_016);
        assert_eq!(report.vram_bytes, Some(137_438_953_472));
        assert_eq!(report.gtt_bytes, Some(33_285_996_544));
        assert_eq!(report.page_size_bytes, 4096);
        assert!(report.cpu_bandwidth_gbps.is_some_and(|bw| bw > 0.0));

        let json_line = report.to_json_line()?;
        assert!(!json_line.contains('\n'));
        let reparsed = NodeProbeReport::parse_json(&json_line)?;
        assert_eq!(reparsed, report);
        assert_eq!(reparsed.to_device_capabilities()?, Some(expected_hip_caps));
        assert!(reparsed.to_host_cpu_capabilities()?.is_some());

        // Sysfs-only fallback (when live HIP runtime is absent) still resolves `gfx1151` and `UnifiedWithCarveOut` from KFD.
        let sysfs_only_cfg = ProbeCliConfig {
            bench_mib: None,
            ..cfg
        };
        let sysfs_report = probe_node_with(
            &sysfs_only_cfg,
            ProbeArch::Amd64,
            4096,
            &StubRuntimeProbe::default(),
        )?;
        assert_eq!(sysfs_report.device_name, "gfx1151");
        assert_eq!(
            sysfs_report.memory_topology,
            MemoryTopologyWire::UnifiedWithCarveOut
        );
        assert_eq!(sysfs_report.memory_bytes, 170_724_950_016);
        assert_eq!(sysfs_report.gpu_bandwidth_gbps, None);
        assert_eq!(sysfs_report.cpu_bandwidth_gbps, None);
        assert_eq!(sysfs_report.measured_at, None);
        Ok(())
    }

    #[test]
    fn xe_sysfs_probe_enforces_shared_memory_and_rejects_local_mem_info()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let sysfs = dir.path().join("sys");
        let meminfo_path = dir.path().join("meminfo");
        fs::write(
            &meminfo_path,
            "MemTotal:       65536000 kB\nMemAvailable:   60400000 kB\n",
        )?;

        let card0_dev = sysfs.join("class/drm/card0/device");
        fs::create_dir_all(card0_dev.join("tile0/gt0"))?;
        fs::write(
            card0_dev.join("uevent"),
            "DRIVER=xe\nPCI_CLASS=30000\nPCI_ID=8086:7D51\n",
        )?;
        fs::write(card0_dev.join("label"), "Intel Arc Graphics\n")?;

        let cfg = ProbeCliConfig {
            sysfs_root: sysfs,
            proc_meminfo: meminfo_path,
            bench_mib: None,
        };
        let report = probe_node_with(&cfg, ProbeArch::Amd64, 4096, &StubRuntimeProbe::default())?;
        assert_eq!(report.vendor, ProbeVendor::Intel);
        assert_eq!(report.driver, ProbeDriver::Xe);
        assert_eq!(report.pci_id, "8086:7d51");
        assert_eq!(report.device_name, "Intel Arc Graphics");
        assert_eq!(report.order_id, "ieee-lane32@v1");
        assert_eq!(report.memory_topology, MemoryTopologyWire::UnifiedFlat);
        assert_eq!(report.vram_bytes, None);
        assert_eq!(report.gtt_bytes, None);
        assert_eq!(report.system_memory_bytes, 65_536_000 * 1024);

        let json_line = report.to_json_line()?;
        assert_eq!(NodeProbeReport::parse_json(&json_line)?, report);

        // Stray `mem_info_vram_total` on an Intel `xe` iGPU is rejected.
        fs::write(card0_dev.join("mem_info_vram_total"), "1048576\n")?;
        assert!(
            probe_node_with(&cfg, ProbeArch::Amd64, 4096, &StubRuntimeProbe::default()).is_err()
        );
        Ok(())
    }

    #[test]
    fn nvidia_probe_handles_64k_pages_nvml_pci_packing_two_tier_numa_and_uma()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let sysfs = dir.path().join("sys");
        fs::create_dir_all(&sysfs)?;
        let meminfo_path = dir.path().join("meminfo");
        fs::write(
            &meminfo_path,
            "MemTotal:       462422016 kB\nMemAvailable:   448200000 kB\n",
        )?;
        let smaps_path = dir.path().join("smaps");
        fs::write(
            &smaps_path,
            "ffffa0000000-ffffa0010000 r-xp 00000000 00:00 0\nSize:                 64 kB\nKernelPageSize:       64 kB\nMMUPageSize:          64 kB\n",
        )?;
        let page_size = detect_host_page_size_bytes(&smaps_path)?;
        assert_eq!(page_size, 65_536);

        let nv_query = parse_nvidia_smi_csv_line("0x234210DE, NVIDIA Hopper HBM3, 98304")?;
        assert_eq!(nv_query.pci_id, "10de:2342");
        assert_eq!(nv_query.memory_total_bytes, Some(98_304 * MIB));

        let hopper_caps = DeviceCapabilities::new(
            DeviceKind::Cuda,
            "NVIDIA Hopper HBM3 (sm_90)",
            MemoryTopology::TwoTierNuma,
            103_079_215_104,
            3620.0,
            233_472,
            vec![WeightFormat::GpuWarpIq4Xs],
            CUDA_SUPPORTED_QUANTS.to_vec(),
        )?;
        let cfg = ProbeCliConfig {
            sysfs_root: sysfs.clone(),
            proc_meminfo: meminfo_path,
            bench_mib: None,
        };
        let stub = StubRuntimeProbe {
            nv_smi: vec![nv_query],
            live_cuda: Some((hopper_caps.clone(), Some(3620.0))),
            ..Default::default()
        };
        let report = probe_node_with(&cfg, ProbeArch::Arm64, page_size, &stub)?;
        assert_eq!(report.arch, ProbeArch::Arm64);
        assert_eq!(report.vendor, ProbeVendor::Nvidia);
        assert_eq!(report.driver, ProbeDriver::Nvidia);
        assert_eq!(report.pci_id, "10de:2342");
        assert_eq!(report.order_id, "cuda-mmvq-fourwarp-fastmath@028082ef8");
        assert_eq!(report.memory_topology, MemoryTopologyWire::TwoTierNuma);
        assert_eq!(report.vram_bytes, Some(103_079_215_104));
        assert_eq!(report.gtt_bytes, None);
        assert_eq!(report.page_size_bytes, 65_536);

        let json_line = report.to_json_line()?;
        let reparsed = NodeProbeReport::parse_json(&json_line)?;
        assert_eq!(reparsed.to_device_capabilities()?, Some(hopper_caps));

        // Unified-memory NVIDIA SoC (`[N/A]` in `nvidia-smi` + PCI sysfs discovery without `nvidia-drm`),
        // both without live CUDA and with live CUDA reporting a smaller `cuMemGetInfo` pool than `MemTotal`.
        let pci_slot = sysfs.join("bus/pci/devices/0000:01:00.0");
        fs::create_dir_all(&pci_slot)?;
        fs::write(pci_slot.join("uevent"), "DRIVER=nvidia\nPCI_ID=10DE:2E12\n")?;
        let uma_smi = parse_nvidia_smi_csv_line("0x2E1210DE, NVIDIA Blackwell Integrated, [N/A]")?;
        assert_eq!(uma_smi.memory_total_bytes, None);
        let uma_report = probe_node_with(
            &cfg,
            ProbeArch::Arm64,
            4096,
            &StubRuntimeProbe {
                nv_smi: vec![uma_smi.clone()],
                ..Default::default()
            },
        )?;
        assert_eq!(uma_report.pci_id, "10de:2e12");
        assert_eq!(uma_report.vram_bytes, None);
        assert_eq!(uma_report.memory_topology, MemoryTopologyWire::UnifiedFlat);

        let live_uma_caps = DeviceCapabilities::new(
            DeviceKind::Cuda,
            "NVIDIA Blackwell Integrated (sm_121)",
            MemoryTopology::UnifiedFlat,
            450_000_000_000,
            273.0,
            101_376,
            vec![WeightFormat::GpuWarpIq4Xs],
            CUDA_SUPPORTED_QUANTS.to_vec(),
        )?;
        let live_uma_report = probe_node_with(
            &cfg,
            ProbeArch::Arm64,
            4096,
            &StubRuntimeProbe {
                nv_smi: vec![uma_smi],
                live_cuda: Some((live_uma_caps, Some(273.0))),
                ..Default::default()
            },
        )?;
        assert_eq!(live_uma_report.pci_id, "10de:2e12");
        assert_eq!(live_uma_report.vram_bytes, None);
        assert_eq!(
            live_uma_report.memory_topology,
            MemoryTopologyWire::UnifiedFlat
        );
        assert_eq!(
            live_uma_report.memory_bytes,
            live_uma_report.system_memory_bytes
        );
        assert_eq!(live_uma_report.gpu_bandwidth_gbps, Some(273.0));

        // Heterogeneous multi-NVIDIA node: PCI slot 0 is a small 8 GiB display card (`10de:2504`),
        // while PCI slot 1 is a 48 GiB Ada card (`10de:26b9`, CUDA `FASTEST_FIRST` ordinal 0).
        let multi_nv_sysfs = dir.path().join("multi-nv-sys");
        let slot0 = multi_nv_sysfs.join("bus/pci/devices/0000:01:00.0");
        let slot1 = multi_nv_sysfs.join("bus/pci/devices/0000:41:00.0");
        fs::create_dir_all(&slot0)?;
        fs::create_dir_all(&slot1)?;
        fs::write(slot0.join("uevent"), "DRIVER=nvidia\nPCI_ID=10DE:2504\n")?;
        fs::write(slot1.join("uevent"), "DRIVER=nvidia\nPCI_ID=10DE:26B9\n")?;
        let smi_small = parse_nvidia_smi_csv_line("0x250410DE, NVIDIA GeForce RTX 3060, 8192")?;
        let smi_large =
            parse_nvidia_smi_csv_line("0x26B910DE, NVIDIA RTX 6000 Ada Generation, 49152")?;
        let ada_caps = DeviceCapabilities::new(
            DeviceKind::Cuda,
            "NVIDIA RTX 6000 Ada Generation (sm_89)",
            MemoryTopology::Discrete,
            49_152 * MIB,
            880.0,
            102_400,
            vec![WeightFormat::GpuWarpIq4Xs],
            CUDA_SUPPORTED_QUANTS.to_vec(),
        )?;
        let multi_nv_cfg = ProbeCliConfig {
            sysfs_root: multi_nv_sysfs,
            proc_meminfo: cfg.proc_meminfo.clone(),
            bench_mib: None,
        };
        let multi_live_report = probe_node_with(
            &multi_nv_cfg,
            ProbeArch::Amd64,
            4096,
            &StubRuntimeProbe {
                nv_smi: vec![smi_small.clone(), smi_large.clone()],
                live_cuda: Some((ada_caps, Some(880.0))),
                ..Default::default()
            },
        )?;
        assert_eq!(multi_live_report.pci_id, "10de:26b9");
        assert_eq!(
            multi_live_report.device_name,
            "NVIDIA RTX 6000 Ada Generation (sm_89)"
        );
        assert_eq!(multi_live_report.vram_bytes, Some(49_152 * MIB));

        let multi_smi_only_report = probe_node_with(
            &multi_nv_cfg,
            ProbeArch::Amd64,
            4096,
            &StubRuntimeProbe {
                nv_smi: vec![smi_small, smi_large],
                ..Default::default()
            },
        )?;
        assert_eq!(multi_smi_only_report.pci_id, "10de:26b9");
        assert_eq!(
            multi_smi_only_report.device_name,
            "NVIDIA RTX 6000 Ada Generation"
        );
        assert_eq!(multi_smi_only_report.vram_bytes, Some(49_152 * MIB));
        Ok(())
    }

    #[derive(Debug, Default)]
    struct MockGpuBackend {
        next_addr: u64,
        launches: u32,
        loaded_modules: u32,
        max_alloc_bytes: Option<usize>,
    }

    #[derive(Debug)]
    struct MockTarget;

    impl DeviceTarget for MockTarget {
        fn id(&self) -> &str {
            "mock_32"
        }

        fn lane_width(&self) -> u32 {
            32
        }

        fn shared_bytes(&self) -> usize {
            49_152
        }

        fn unified_memory(&self) -> bool {
            false
        }
    }

    #[derive(Debug, Default)]
    struct MockCompiler {
        compiles: std::sync::atomic::AtomicU32,
        unavailable: bool,
    }

    impl DeviceCodeCompiler for MockCompiler {
        fn targets(&self) -> Result<Vec<String>, BackendError> {
            Ok(vec!["mock_32".to_owned()])
        }

        fn compile(
            &self,
            unit: &KernelUnit,
            target: &str,
            _opts: &CompileOptions,
        ) -> Result<CompiledModule, BackendError> {
            if self.unavailable {
                return Err(BackendError::HardwareUnavailable(
                    "libhiprtc.so.7 not found on host",
                ));
            }
            self.compiles
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            CompiledModule::new(unit.name(), target, vec![0x7f, b'E', b'L', b'F'])
        }
    }

    impl DeviceAllocator for MockGpuBackend {
        fn alloc_device(&mut self, bytes: usize) -> Result<DevicePtr, BackendError> {
            if let Some(cap) = self.max_alloc_bytes
                && bytes > cap
            {
                return Err(BackendError::HardwareUnavailable(
                    "exceeds mock free device memory",
                ));
            }
            self.next_addr = self.next_addr.saturating_add(0x10_0000);
            DevicePtr::new(self.next_addr, bytes)
        }

        fn alloc_host(&mut self, bytes: usize, kind: HostKind) -> Result<HostBuffer, BackendError> {
            HostBuffer::new(1, kind, bytes, None)
        }

        fn register_host(&mut self, region: SharedHostRegion) -> Result<DevicePtr, BackendError> {
            DevicePtr::new_read_only(0x20_0000, region.byte_len())
        }

        fn host_slice(&self, _buf: HostBuffer) -> Result<&[u8], BackendError> {
            Err(BackendError::HardwareUnavailable("unused"))
        }

        fn host_slice_mut(&mut self, _buf: HostBuffer) -> Result<&mut [u8], BackendError> {
            Err(BackendError::HardwareUnavailable("unused"))
        }

        fn free_device(&mut self, _ptr: DevicePtr) -> Result<(), BackendError> {
            Ok(())
        }

        fn free_host(&mut self, _buf: HostBuffer) -> Result<(), BackendError> {
            Ok(())
        }

        fn unregister_host(&mut self, _ptr: DevicePtr) -> Result<(), BackendError> {
            Ok(())
        }
    }

    impl Launch for MockGpuBackend {
        fn load_module(&mut self, _module: &CompiledModule) -> Result<ModuleHandle, BackendError> {
            self.loaded_modules += 1;
            Ok(ModuleHandle::new(0))
        }

        fn function(
            &mut self,
            _module: ModuleHandle,
            name: &CStr,
        ) -> Result<FnHandle, BackendError> {
            if name == c"fwe_probe_stream_read" {
                Ok(FnHandle::new(0))
            } else {
                Err(BackendError::InvalidCapability("unexpected kernel symbol"))
            }
        }

        fn launch(
            &mut self,
            _func: FnHandle,
            grid: [u32; 3],
            block: [u32; 3],
            _shared_bytes: u32,
            args: &[KernelArg],
            _stream: StreamHandle,
        ) -> Result<(), BackendError> {
            if args.len() != 3 {
                return Err(BackendError::InvalidCapability("expected 3 kernel args"));
            }
            if !matches!(args[1], KernelArg::U64(_)) {
                return Err(BackendError::InvalidCapability(
                    "expected U64 n_vec kernel arg",
                ));
            }
            let expected_sink_bytes = (grid[0] as usize) * (block[0] as usize) * 4;
            match args[2] {
                KernelArg::DevPtr(ptr) if ptr.byte_len() == expected_sink_bytes => {}
                _ => {
                    return Err(BackendError::InvalidCapability(
                        "sink buffer must hold one u32 per launched thread",
                    ));
                }
            }
            self.launches += 1;
            std::thread::sleep(std::time::Duration::from_micros(50));
            Ok(())
        }

        fn synchronize(&self, _stream: StreamHandle) -> Result<(), BackendError> {
            Ok(())
        }
    }

    #[test]
    fn gpu_streaming_benchmark_and_invariant_guards_reject_malformed_inputs()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut mock_gpu = MockGpuBackend {
            max_alloc_bytes: Some(16 * 1024 * 1024),
            ..Default::default()
        };
        let compiler = MockCompiler::default();
        let gbps = measure_gpu_streaming_read_with_step_down_gbps(
            &mut mock_gpu,
            &compiler,
            &MockTarget,
            128 * MIB,
            512 * MIB,
        )?
        .ok_or("expected stepped-down benchmark measurement")?;
        assert!(gbps.is_finite() && gbps > 0.0);
        // Compiled and loaded once across all step-down allocation retries (128 -> 64 -> 32 -> 16 MiB),
        // then 1 warmup + 4 timed passes.
        assert_eq!(
            compiler.compiles.load(std::sync::atomic::Ordering::Relaxed),
            1
        );
        assert_eq!(mock_gpu.loaded_modules, 1);
        assert_eq!(mock_gpu.launches, 5);

        // Missing `libhiprtc.so.7` (`HardwareUnavailable` on compile) degrades cleanly to `Ok(None)`.
        let missing_rtc = MockCompiler {
            unavailable: true,
            ..Default::default()
        };
        assert_eq!(
            measure_gpu_streaming_read_with_step_down_gbps(
                &mut mock_gpu,
                &missing_rtc,
                &MockTarget,
                16 * MIB,
                512 * MIB,
            )?,
            None
        );

        assert_eq!(format_unix_secs_rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(
            format_unix_secs_rfc3339(1_797_638_400),
            "2026-12-19T00:00:00Z"
        );
        assert!(validate_rfc3339_utc("2026-12-19T00:00:00Z").is_ok());
        assert!(validate_rfc3339_utc("2024-02-29T23:59:59.125Z").is_ok());
        assert!(validate_rfc3339_utc("2026-02-29T00:00:00Z").is_err());
        assert!(validate_rfc3339_utc("2026-12-19T00:00:00+00:00").is_err());
        assert!(validate_rfc3339_utc("+026-+1-+9T+0:+0:+0Z").is_err());
        assert!(validate_rfc3339_utc("2026-+2-19T00:00:00Z").is_err());

        // Regression test for 1-ULP `serde_json` float round-trip without `float_roundtrip`:
        // `0.09401553981525608` (and a dense sweep of arbitrary timings) canonicalizes via
        // `round_measured_gbps` so `to_json_line` -> `parse_json` is always bit-identical.
        let exact_fail_sample = round_measured_gbps(0.094_015_539_815_256_08)?;
        let re_parsed_sample: f64 =
            serde_json::from_str(&serde_json::to_string(&exact_fail_sample)?)?;
        assert_eq!(exact_fail_sample.to_bits(), re_parsed_sample.to_bits());
        for step in 1..2_000_u64 {
            let raw = (step as f64) * std::f64::consts::PI / 33_333.7;
            let rounded = round_measured_gbps(raw)?;
            let roundtripped: f64 = serde_json::from_str(&serde_json::to_string(&rounded)?)?;
            assert_eq!(rounded.to_bits(), roundtripped.to_bits());
        }

        // CLI flag validation.
        assert!(parse_cli_args(&s_args(&["--no-bench", "--bench-mib", "64"]), None).is_err());
        assert!(parse_cli_args(&s_args(&["--bench-mib", "0"]), None).is_err());
        assert!(parse_cli_args(&s_args(&["--bench-mib", "8192"]), None).is_err());
        assert!(parse_cli_args(&s_args(&["--unknown"]), None).is_err());
        let env_cfg = parse_cli_args(&s_args(&["--no-bench"]), Some(PathBuf::from("/host-sys")))?;
        assert_eq!(env_cfg.sysfs_root, PathBuf::from("/host-sys"));
        assert_eq!(env_cfg.bench_mib, None);

        // Non-power-of-two page sizes, cross-vendor PCI IDs, mismatched order IDs, wrong-device formats,
        // duplicate quants, and inconsistent topology/memory invariants fail validation even when unbenched.
        let valid_amd = NodeProbeReport {
            arch: ProbeArch::Amd64,
            vendor: ProbeVendor::Amd,
            driver: ProbeDriver::Amdgpu,
            pci_id: "1002:1586".to_owned(),
            device_name: "gfx1151".to_owned(),
            order_id: "ieee-lane32@v1".to_owned(),
            memory_topology: MemoryTopologyWire::Discrete,
            memory_bytes: 1024,
            system_memory_bytes: 1024,
            vram_bytes: Some(1024),
            gtt_bytes: Some(1024),
            page_size_bytes: 4096,
            gpu_bandwidth_gbps: None,
            cpu_bandwidth_gbps: None,
            on_chip_sram_bytes: None,
            supported_formats: vec![WeightFormatWire::GpuWarpIq4Xs],
            supported_quants: vec![QuantTypeWire::Iq4Xs],
            measured_at: None,
        };
        assert!(valid_amd.clone().validated().is_ok());

        let mut bad_page = valid_amd.clone();
        bad_page.page_size_bytes = 6000;
        assert!(bad_page.validated().is_err());

        let mut wrong_order = valid_amd.clone();
        wrong_order.order_id = "cuda-mmvq-fourwarp-fastmath@028082ef8".to_owned();
        assert!(wrong_order.validated().is_err());

        let mut wrong_fmt_unbenched = valid_amd.clone();
        wrong_fmt_unbenched.supported_formats = vec![WeightFormatWire::CpuTiledIq4Xs];
        assert!(wrong_fmt_unbenched.validated().is_err());

        let mut dup_quants_unbenched = valid_amd.clone();
        dup_quants_unbenched.supported_quants = vec![QuantTypeWire::Iq4Xs, QuantTypeWire::Iq4Xs];
        assert!(dup_quants_unbenched.validated().is_err());

        let mut bad_nv_uma = NodeProbeReport {
            vendor: ProbeVendor::Nvidia,
            driver: ProbeDriver::Nvidia,
            pci_id: "10de:2e12".to_owned(),
            device_name: "NVIDIA Blackwell Integrated".to_owned(),
            order_id: "cuda-mmvq-fourwarp-fastmath@028082ef8".to_owned(),
            memory_topology: MemoryTopologyWire::UnifiedFlat,
            memory_bytes: 1024,
            system_memory_bytes: 1024,
            vram_bytes: Some(1024),
            gtt_bytes: None,
            ..valid_amd
        };
        assert!(bad_nv_uma.clone().validated().is_err());
        bad_nv_uma.vram_bytes = None;
        assert!(bad_nv_uma.validated().is_ok());

        // Comma-containing GPU product names and bracketed `[Not Supported]` UMA sentinels in `nvidia-smi` CSV output parse cleanly.
        let comma_gpu = parse_nvidia_smi_csv_line(
            "0x280310DE, NVIDIA RTX 4000 Ada, Workstation Edition, 20480",
        )?;
        assert_eq!(comma_gpu.pci_id, "10de:2803");
        assert_eq!(comma_gpu.name, "NVIDIA RTX 4000 Ada, Workstation Edition");
        assert_eq!(comma_gpu.memory_total_bytes, Some(20_480 * MIB));

        let bracketed_uma =
            parse_nvidia_smi_csv_line("0x2E1210DE, NVIDIA Blackwell Integrated, [Not Supported]")?;
        assert_eq!(bracketed_uma.pci_id, "10de:2e12");
        assert_eq!(bracketed_uma.memory_total_bytes, None);

        // Unqueried NVIDIA sysfs device (both live CUDA and `nvidia-smi` absent) fails rather than fabricating UMA.
        let dir = tempfile::tempdir()?;
        let nv_sysfs = dir.path().join("nv-sys");
        let nv_slot = nv_sysfs.join("bus/pci/devices/0000:01:00.0");
        fs::create_dir_all(&nv_slot)?;
        fs::write(nv_slot.join("uevent"), "DRIVER=nvidia\nPCI_ID=10DE:2803\n")?;
        let meminfo_path = dir.path().join("meminfo");
        fs::write(
            &meminfo_path,
            "MemTotal:       32768000 kB\nMemAvailable:   28000000 kB\n",
        )?;
        let nv_unqueried_cfg = ProbeCliConfig {
            sysfs_root: nv_sysfs,
            proc_meminfo: meminfo_path.clone(),
            bench_mib: None,
        };
        assert!(
            probe_node_with(
                &nv_unqueried_cfg,
                ProbeArch::Amd64,
                4096,
                &StubRuntimeProbe::default(),
            )
            .is_err()
        );

        // Dual-GPU node with an `xe` or `amdgpu` motherboard iGPU at `card0` alongside a headless
        // discrete NVIDIA GPU in `bus/pci/devices` selects NVIDIA (`Nvidia > Amd > Intel`).
        let dual_sysfs = dir.path().join("dual-sys");
        let dual_igpu = dual_sysfs.join("class/drm/card0/device");
        fs::create_dir_all(&dual_igpu)?;
        fs::write(dual_igpu.join("uevent"), "DRIVER=xe\nPCI_ID=8086:7D51\n")?;
        let dual_nv_pci = dual_sysfs.join("bus/pci/devices/0000:01:00.0");
        fs::create_dir_all(&dual_nv_pci)?;
        fs::write(
            dual_nv_pci.join("uevent"),
            "DRIVER=nvidia\nPCI_ID=10DE:2803\n",
        )?;
        let dual_cfg = ProbeCliConfig {
            sysfs_root: dual_sysfs,
            proc_meminfo: meminfo_path.clone(),
            bench_mib: None,
        };
        let dual_report = probe_node_with(
            &dual_cfg,
            ProbeArch::Amd64,
            4096,
            &StubRuntimeProbe {
                nv_smi: vec![comma_gpu],
                ..Default::default()
            },
        )?;
        assert_eq!(dual_report.vendor, ProbeVendor::Nvidia);
        assert_eq!(dual_report.driver, ProbeDriver::Nvidia);
        assert_eq!(dual_report.pci_id, "10de:2803");
        assert_eq!(
            dual_report.order_id,
            "cuda-mmvq-fourwarp-fastmath@028082ef8"
        );

        // Dual-AMD node (`card0` = 512 MiB AM5 motherboard iGPU `1002:164e` `gfx1036`,
        // `card1` = 16 GiB discrete Radeon `1002:744c` `gfx1100`): selects `card1` (`gfx1100`),
        // correlates KFD `device_id`, and ignores a mismatched iGPU `live_hip` ordinal.
        let dual_amd_sysfs = dir.path().join("dual-amd-sys");
        let igpu_amd = dual_amd_sysfs.join("class/drm/card0/device");
        let dgpu_amd = dual_amd_sysfs.join("class/drm/card1/device");
        fs::create_dir_all(&igpu_amd)?;
        fs::create_dir_all(&dgpu_amd)?;
        fs::write(igpu_amd.join("uevent"), "DRIVER=amdgpu\nPCI_ID=1002:164E\n")?;
        fs::write(igpu_amd.join("mem_info_vram_total"), "536870912\n")?;
        fs::write(igpu_amd.join("mem_info_gtt_total"), "17179869184\n")?;
        fs::write(dgpu_amd.join("uevent"), "DRIVER=amdgpu\nPCI_ID=1002:744C\n")?;
        fs::write(dgpu_amd.join("mem_info_vram_total"), "17179869184\n")?;
        fs::write(dgpu_amd.join("mem_info_gtt_total"), "17179869184\n")?;
        let kfd_igpu = dual_amd_sysfs.join("class/kfd/kfd/topology/nodes/1");
        let kfd_dgpu = dual_amd_sysfs.join("class/kfd/kfd/topology/nodes/2");
        fs::create_dir_all(&kfd_igpu)?;
        fs::create_dir_all(&kfd_dgpu)?;
        fs::write(
            kfd_igpu.join("properties"),
            "cpu_cores_count 0\nsimd_count 4\nmem_banks_count 0\ndevice_id 5710\ngfx_target_version 100306\nlds_size_in_kb 64\n",
        )?;
        fs::write(
            kfd_dgpu.join("properties"),
            "cpu_cores_count 0\nsimd_count 192\nmem_banks_count 1\ndevice_id 29772\ngfx_target_version 110000\nlds_size_in_kb 64\n",
        )?;
        let mismatched_igpu_hip = DeviceCapabilities::new(
            DeviceKind::Hip,
            "AMD Radeon Graphics (gfx1036)",
            MemoryTopology::UnifiedWithCarveOut,
            536_870_912,
            64.0,
            65_536,
            vec![WeightFormat::GpuWarpIq4Xs],
            HIP_SUPPORTED_QUANTS.to_vec(),
        )?;
        let dual_amd_cfg = ProbeCliConfig {
            sysfs_root: dual_amd_sysfs,
            proc_meminfo: meminfo_path.clone(),
            bench_mib: None,
        };
        let dual_amd_report = probe_node_with(
            &dual_amd_cfg,
            ProbeArch::Amd64,
            4096,
            &StubRuntimeProbe {
                live_hip: Some((mismatched_igpu_hip, Some(64.0))),
                ..Default::default()
            },
        )?;
        assert_eq!(dual_amd_report.pci_id, "1002:744c");
        assert_eq!(dual_amd_report.device_name, "gfx1100");
        assert_eq!(
            dual_amd_report.memory_topology,
            MemoryTopologyWire::Discrete
        );
        assert_eq!(dual_amd_report.memory_bytes, 17_179_869_184);
        assert_eq!(dual_amd_report.gpu_bandwidth_gbps, None);

        // If KFD omitted the discrete card's topology node while retaining the iGPU's tagged KFD
        // node (`device_id 5710 != 29772`), KFD does not cross-attribute `gfx1036`/APU onto `1002:744c`.
        fs::remove_dir_all(&kfd_dgpu)?;
        let no_dgpu_kfd_report = probe_node_with(
            &dual_amd_cfg,
            ProbeArch::Amd64,
            4096,
            &StubRuntimeProbe::default(),
        )?;
        assert_eq!(no_dgpu_kfd_report.pci_id, "1002:744c");
        assert_eq!(no_dgpu_kfd_report.device_name, "AMD GPU (1002:744c)");
        assert_eq!(
            no_dgpu_kfd_report.memory_topology,
            MemoryTopologyWire::Discrete
        );
        assert_eq!(no_dgpu_kfd_report.memory_bytes, 17_179_869_184);

        // Discrete `amdgpu` (`!is_apu`, `gfx1100`) where `gtt > vram` reports physical GDDR6 `vram`
        // (16 GiB) as `memory_bytes` rather than `gtt` (64 GiB), and rejects `vram == 0`.
        let disc_amd_sysfs = dir.path().join("disc-amd-sys");
        let disc_card = disc_amd_sysfs.join("class/drm/card0/device");
        fs::create_dir_all(&disc_card)?;
        fs::write(
            disc_card.join("uevent"),
            "DRIVER=amdgpu\nPCI_ID=1002:744C\n",
        )?;
        fs::write(disc_card.join("mem_info_vram_total"), "17179869184\n")?;
        fs::write(disc_card.join("mem_info_gtt_total"), "68719476736\n")?;
        let disc_kfd = disc_amd_sysfs.join("class/kfd/kfd/topology/nodes/1");
        fs::create_dir_all(&disc_kfd)?;
        fs::write(
            disc_kfd.join("properties"),
            "cpu_cores_count 0\nsimd_count 192\nmem_banks_count 1\ngfx_target_version 110000\nlds_size_in_kb 64\n",
        )?;
        let disc_amd_cfg = ProbeCliConfig {
            sysfs_root: disc_amd_sysfs,
            proc_meminfo: meminfo_path.clone(),
            bench_mib: None,
        };
        let disc_report = probe_node_with(
            &disc_amd_cfg,
            ProbeArch::Amd64,
            4096,
            &StubRuntimeProbe::default(),
        )?;
        assert_eq!(disc_report.device_name, "gfx1100");
        assert_eq!(disc_report.memory_topology, MemoryTopologyWire::Discrete);
        assert_eq!(disc_report.memory_bytes, 17_179_869_184);
        assert_eq!(disc_report.vram_bytes, Some(17_179_869_184));
        assert_eq!(disc_report.gtt_bytes, Some(68_719_476_736));

        fs::write(disc_card.join("mem_info_vram_total"), "0\n")?;
        assert!(
            probe_node_with(
                &disc_amd_cfg,
                ProbeArch::Amd64,
                4096,
                &StubRuntimeProbe::default(),
            )
            .is_err()
        );

        // Linux 6.x virtual-CRAT KFD layout (`nodes/0` without `properties`, `nodes/1` CPU-only,
        // `nodes/2` APU GPU with `cpu_cores_count 0` and `mem_banks_count 0`) classifies `UnifiedWithCarveOut`,
        // while pre-RDNA wave64 (`gfx90a` / `90010`) is rejected.
        let kfd_sysfs = dir.path().join("kfd-sys");
        let amd_card = kfd_sysfs.join("class/drm/card0/device");
        fs::create_dir_all(&amd_card)?;
        fs::write(amd_card.join("uevent"), "DRIVER=amdgpu\nPCI_ID=1002:1586\n")?;
        fs::write(amd_card.join("mem_info_vram_total"), "4294967296\n")?;
        fs::write(amd_card.join("mem_info_gtt_total"), "171798691840\n")?;
        fs::create_dir_all(kfd_sysfs.join("class/kfd/kfd/topology/nodes/0"))?;
        let kfd_cpu = kfd_sysfs.join("class/kfd/kfd/topology/nodes/1");
        fs::create_dir_all(&kfd_cpu)?;
        fs::write(
            kfd_cpu.join("properties"),
            "cpu_cores_count 32\nsimd_count 0\n",
        )?;
        let kfd_gpu = kfd_sysfs.join("class/kfd/kfd/topology/nodes/2");
        fs::create_dir_all(&kfd_gpu)?;
        fs::write(
            kfd_gpu.join("properties"),
            "cpu_cores_count 0\nsimd_count 80\nmem_banks_count 0\ngfx_target_version 110501\nlds_size_in_kb 64\n",
        )?;
        let kfd_cfg = ProbeCliConfig {
            sysfs_root: kfd_sysfs,
            proc_meminfo: meminfo_path,
            bench_mib: None,
        };
        let crat_report = probe_node_with(
            &kfd_cfg,
            ProbeArch::Amd64,
            4096,
            &StubRuntimeProbe::default(),
        )?;
        assert_eq!(crat_report.device_name, "gfx1151");
        assert_eq!(
            crat_report.memory_topology,
            MemoryTopologyWire::UnifiedWithCarveOut
        );

        // Live HIP on an APU with 4 GiB carve-out + 160 GiB GTT where ROCm `hipMemGetInfo` reports
        // the 160 GiB GTT pool still matches `hip_device_matches_hint` and normalizes `memory_bytes` to 164 GiB.
        let gtt_pool_hip_caps = DeviceCapabilities::new(
            DeviceKind::Hip,
            "AMD Radeon 8060S (gfx1151)",
            MemoryTopology::UnifiedWithCarveOut,
            171_798_691_840,
            241.5,
            65_536,
            vec![WeightFormat::GpuWarpIq4Xs],
            HIP_SUPPORTED_QUANTS.to_vec(),
        )?;
        let crat_live_report = probe_node_with(
            &kfd_cfg,
            ProbeArch::Amd64,
            4096,
            &StubRuntimeProbe {
                live_hip: Some((gtt_pool_hip_caps, Some(241.5))),
                ..Default::default()
            },
        )?;
        assert_eq!(crat_live_report.device_name, "AMD Radeon 8060S (gfx1151)");
        assert_eq!(crat_live_report.gpu_bandwidth_gbps, Some(241.5));
        assert_eq!(
            crat_live_report.memory_bytes,
            4_294_967_296 + 171_798_691_840
        );

        // Overflowing `vram_bytes + gtt_bytes` (e.g. `u64::MAX` MMIO sentinel) and overflowing
        // KFD `lds_size_in_kb` fail instead of saturating to `u64::MAX`.
        let mut overflow_apu_report = crat_report;
        overflow_apu_report.vram_bytes = Some(u64::MAX);
        overflow_apu_report.gtt_bytes = Some(4096);
        overflow_apu_report.memory_bytes = u64::MAX;
        assert!(overflow_apu_report.validated().is_err());

        fs::write(
            amd_card.join("mem_info_vram_total"),
            format!("{}\n", u64::MAX),
        )?;
        assert!(
            probe_node_with(
                &kfd_cfg,
                ProbeArch::Amd64,
                4096,
                &StubRuntimeProbe::default(),
            )
            .is_err()
        );
        fs::write(amd_card.join("mem_info_vram_total"), "4294967296\n")?;

        fs::write(
            kfd_gpu.join("properties"),
            format!(
                "cpu_cores_count 0\nsimd_count 80\nmem_banks_count 0\ngfx_target_version 110501\nlds_size_in_kb {}\n",
                u64::MAX
            ),
        )?;
        assert!(
            probe_node_with(
                &kfd_cfg,
                ProbeArch::Amd64,
                4096,
                &StubRuntimeProbe::default(),
            )
            .is_err()
        );

        fs::write(
            kfd_gpu.join("properties"),
            "cpu_cores_count 0\nsimd_count 110\nmem_banks_count 1\ngfx_target_version 90010\nlds_size_in_kb 64\n",
        )?;
        assert!(
            probe_node_with(
                &kfd_cfg,
                ProbeArch::Amd64,
                4096,
                &StubRuntimeProbe::default(),
            )
            .is_err()
        );

        // GPU free-memory step-down halves candidate buffer down to free capacity and falls back to `Ok(None)` below 4 MiB.
        let mut tried_sizes = Vec::new();
        let stepped = step_down_gpu_bench(128 * MIB, 512 * MIB, |sz| {
            tried_sizes.push(sz as u64);
            if (sz as u64) > 16 * MIB {
                Err(ProbeError::Backend(BackendError::HardwareUnavailable(
                    "exceeds free carve-out",
                )))
            } else {
                Ok(225.0)
            }
        })?;
        assert_eq!(stepped, Some(225.0));
        assert_eq!(tried_sizes, vec![128 * MIB, 64 * MIB, 32 * MIB, 16 * MIB]);

        let exhausted = step_down_gpu_bench(16 * MIB, 512 * MIB, |_sz| {
            Err(ProbeError::Backend(BackendError::HardwareUnavailable(
                "less than 4 MiB free",
            )))
        })?;
        assert_eq!(exhausted, None);

        Ok(())
    }
}
