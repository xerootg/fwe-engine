//! Full Qwen3.8 (`qwen35`) GGUF mixed-quant weight loader and CPU `Qwen35Weights` provider.
//!
//! Keeps every 2D projection in its compact on-disk GGML quantization format (`IQ4_XS` routed
//! through AVX2+FMA `CpuBackend::execute_iq4_xs_direct`, all other GGML quant types routed
//! through block-streaming `CpuBackend::execute_mixed_quant_k_columns` on the same zero-lock
//! `RowWorkerPool`) with zero hot-path allocations.

use std::fmt;
use std::time::Instant;

use fwe_backend_cpu::CpuBackend;
use fwe_backend_cuda::{
    CudaBackend, CudaFullAttnQkvHandles, CudaGdnLayerHandle, CudaKvLayerHandle,
    CudaLinearMixerHandles, CudaMatrixHandle,
};
use fwe_backend_fpga::{
    BatchActivation, BatchJob, ColumnMajorOut, DDR4_RES_SLOT_BYTES, FPGA_AXI_BEAT_BYTES,
    FPGA_MAX_SUPER_BLOCKS, FPGA_ROWS_PER_GROUP, FpgaBackend, FpgaBatchPending, FpgaBoardProfile,
    FpgaError, FpgaPending, QueuePlanError, UploadedWeightSlice, XdmaError, XdmaJobStats,
    burst_weight_byte_len, chunk_columns,
};
use fwe_core::attention::{KvCacheView, KvPrecision};
use fwe_core::backend::BackendError;
use fwe_core::config::{AttentionSpec, LayerIndex, LayerKind, ModelConfig};
use fwe_core::cptc::{cptc_row_bytes, dequantize_cptc_row, validate_cptc_row};
use fwe_core::gdn::{GdnDecayConvention, GdnHeadMapping, GdnHostStep};
use fwe_core::ggml_quant::{QuantType, dequantize_row};
use fwe_core::ops::RmsNormConvention;
use fwe_core::quant::{IQ4_XS_BLOCK_BYTES, Iq4XsBlock, Q8KBlock, QK_K};
use fwe_core::tensor::{ColumnBatch, MAX_BATCH_COLUMNS};
use fwe_formats::gguf::{GgufError, GgufFile};
use fwe_formats::model_bundle::{ModelBundleError, ModelBundleReader, ModelTensorStorage};
use fwe_runtime::model::{ModelError, ProjectionOp, Qwen35Weights};

use crate::call_trace::{CallPath, CallRecord, CallSpans, CallTrace};
use crate::engine::ComputePlacement;

/// Hard cap on a single 2D matrix tensor payload loaded into host RAM (8 GiB).
const MAX_SINGLE_MATRIX_BYTES: u64 = 8 * 1024 * 1024 * 1024;

#[derive(Debug, Clone)]
enum FpgaSplitTransport {
    Xdma {
        dev_prefix: String,
    },
    #[cfg(test)]
    Simulated {
        has_queue: bool,
    },
}

/// Default share of each dense Qwen3.8 FFN matrix's rows offloaded to the FPGA when
/// `--fpga-dev` is enabled without `--fpga-share`.
pub const DEFAULT_FPGA_SHARE: f64 = 0.08;

/// Default widest column batch sent to the FPGA as one job. Matches the K-column engine's
/// `K_MAX`, so every decode pass up to that width is one FPGA job; wider prefill chunks are
/// tiled into one descriptor-queue batch of jobs no wider than this.
pub const DEFAULT_FPGA_MAX_K: usize = 4;

/// How a model places its IQ4_XS rows on an opened FPGA: the row share per matrix, the
/// widest single-job batch and whether wider prefill chunks are tiled onto the card.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FpgaRowSplit {
    pub(crate) share: f64,
    pub(crate) max_k: usize,
    pub(crate) prefill_tiles: bool,
}

/// Validated configuration for live (or simulated) FPGA FFN row-splitting inside `GgufCpuModel`.
#[derive(Debug, Clone)]
pub struct FpgaSplitConfig {
    transport: FpgaSplitTransport,
    /// Optional explicit PCIe BDF for `BAR4` UltraRAM mapping (`None` resolves via `/sys/class/xdma`).
    pci_bdf: Option<String>,
    /// Explicit row share; `None` lets each model apply its own default.
    row_share: Option<f64>,
    pin_cpu: Option<usize>,
    max_k: usize,
    prefill_tiles: bool,
    /// Stream MoE weights strictly through on-chip `BAR4` UltraRAM (`0` bytes of card DDR4 used).
    sram_only: bool,
}

impl FpgaSplitConfig {
    /// Validates and constructs a live Linux XDMA FPGA split configuration; `row_share`
    /// `None` uses the loaded model's default share.
    pub fn xdma(
        dev_prefix: impl Into<String>,
        row_share: Option<f64>,
    ) -> Result<Self, GgufModelError> {
        let dev_prefix = dev_prefix.into();
        if dev_prefix.trim().is_empty() || dev_prefix.contains('\0') {
            return Err(GgufModelError::InvalidFpgaDevice(dev_prefix));
        }
        if let Some(share) = row_share {
            Self::validate_share(share)?;
        }
        Ok(Self {
            transport: FpgaSplitTransport::Xdma { dev_prefix },
            pci_bdf: None,
            row_share,
            pin_cpu: None,
            max_k: DEFAULT_FPGA_MAX_K,
            prefill_tiles: true,
            sram_only: false,
        })
    }

    #[must_use]
    pub fn with_pci_bdf(mut self, pci_bdf: Option<String>) -> Self {
        self.pci_bdf = pci_bdf;
        self
    }

    #[must_use]
    pub fn xdma_dev_prefix(&self) -> Option<&str> {
        match &self.transport {
            FpgaSplitTransport::Xdma { dev_prefix } => Some(dev_prefix.as_str()),
            #[cfg(test)]
            FpgaSplitTransport::Simulated { .. } => None,
        }
    }

    #[must_use]
    pub fn pci_bdf(&self) -> Option<&str> {
        self.pci_bdf.as_deref()
    }

    /// Validates and constructs an optional `FpgaSplitConfig` from shared CLI flag values.
    /// `prefill_tiles` is `--no-fpga-prefill` negated: whether prefill chunks wider than
    /// `max_k` are tiled onto the card or keep it idle; `sram_only` is `--fpga-sram-only`.
    pub fn from_cli_args(
        dev_prefix: Option<String>,
        row_share: Option<f64>,
        pin_cpu: Option<usize>,
        max_k: Option<usize>,
        prefill_tiles: bool,
        sram_only: bool,
    ) -> Result<Option<Self>, GgufModelError> {
        let Some(dev_prefix) = dev_prefix else {
            if row_share.is_some()
                || pin_cpu.is_some()
                || max_k.is_some()
                || !prefill_tiles
                || sram_only
            {
                return Err(GgufModelError::FpgaOptionsRequireDevice);
            }
            return Ok(None);
        };
        if sram_only && row_share.is_some() {
            return Err(GgufModelError::FpgaSramOnlyConflictsWithShare);
        }
        let mut cfg = Self::xdma(dev_prefix, row_share)?
            .with_pin_cpu(pin_cpu)
            .with_prefill_tiles(prefill_tiles)
            .with_sram_only(sram_only);
        if let Some(mk) = max_k {
            cfg = cfg.with_max_k(mk)?;
        }
        Ok(Some(cfg))
    }

    /// Validates and constructs a simulated FPGA split configuration (for CI/tests without hardware).
    #[cfg(test)]
    pub fn simulated(row_share: f64) -> Result<Self, GgufModelError> {
        Self::validate_share(row_share)?;
        Ok(Self {
            transport: FpgaSplitTransport::Simulated { has_queue: true },
            pci_bdf: None,
            row_share: Some(row_share),
            pin_cpu: None,
            max_k: DEFAULT_FPGA_MAX_K,
            prefill_tiles: true,
            sram_only: false,
        })
    }

    /// Simulates an older single-job bitstream without a descriptor queue (`queue_depth() == None`).
    #[cfg(test)]
    #[must_use]
    pub fn without_simulated_queue(mut self) -> Self {
        if let FpgaSplitTransport::Simulated { has_queue } = &mut self.transport {
            *has_queue = false;
        }
        self
    }

    /// Sets an optional Linux CPU index to pin the dedicated async FPGA worker thread onto
    /// (e.g. an efficiency core outside the host P-core worker pool).
    #[must_use]
    pub const fn with_pin_cpu(mut self, pin_cpu: Option<usize>) -> Self {
        self.pin_cpu = pin_cpu;
        self
    }

    /// Sets the widest column batch (`1..=MAX_BATCH_COLUMNS`) the FPGA runs as one job; wider
    /// batches are tiled into a descriptor-queue batch of jobs no wider than this (or run on
    /// the host alone when prefill tiling is off).
    pub fn with_max_k(mut self, max_k: usize) -> Result<Self, GgufModelError> {
        if max_k == 0 || max_k > MAX_BATCH_COLUMNS {
            return Err(GgufModelError::InvalidFpgaMaxK(max_k));
        }
        self.max_k = max_k;
        Ok(self)
    }

    /// Whether prefill chunks wider than `max_k` are tiled onto the card (`true`, the default)
    /// or leave it idle and run every row on the host.
    #[must_use]
    pub const fn with_prefill_tiles(mut self, on: bool) -> Self {
        self.prefill_tiles = on;
        self
    }

    /// Enables or disables DDR4-free on-chip UltraRAM streaming mode (`--fpga-sram-only`).
    #[must_use]
    pub const fn with_sram_only(mut self, on: bool) -> Self {
        self.sram_only = on;
        self
    }

    #[must_use]
    pub const fn sram_only(&self) -> bool {
        self.sram_only
    }

    #[must_use]
    pub const fn pin_cpu(&self) -> Option<usize> {
        self.pin_cpu
    }

    fn validate_share(row_share: f64) -> Result<(), GgufModelError> {
        if !row_share.is_finite() || row_share <= 0.0 || row_share > 0.9 {
            return Err(GgufModelError::InvalidFpgaShare(row_share));
        }
        Ok(())
    }

    /// The configured row share, or `default` (the loaded model's) when none was given.
    #[must_use]
    pub fn row_share_or(&self, default: f64) -> f64 {
        self.row_share.unwrap_or(default)
    }

    /// Deterministic arithmetic-placement fingerprint of the FPGA split settings
    /// (`row_share`, `max_k`, `prefill_tiles`, and `sram_only`) for on-disk prompt-cache keys.
    #[must_use]
    pub fn placement_fingerprint(&self) -> String {
        let share = match self.row_share {
            Some(s) => format!("{:016x}", s.to_bits()),
            None => "default".to_owned(),
        };
        if self.sram_only {
            format!("{share}:{}:{}:sram", self.max_k, self.prefill_tiles)
        } else {
            format!("{share}:{}:{}", self.max_k, self.prefill_tiles)
        }
    }

    /// Opens the configured device (Kintex UltraScale+ profile) with an async worker sized for
    /// slices of up to `max_rows` rows, its worker pinned to the configured CPU.
    pub(crate) fn open(&self, max_rows: usize) -> Result<FpgaBackend, FpgaError> {
        let profile = FpgaBoardProfile::kintex_ku5p(false).map_err(FpgaError::Backend)?;
        match &self.transport {
            #[cfg(test)]
            FpgaSplitTransport::Simulated { has_queue: true } => FpgaBackend::new_simulated_async(
                profile,
                max_rows,
                fwe_backend_fpga::KCOLUMN_ENGINE_K_MAX,
                self.pin_cpu,
            ),
            #[cfg(test)]
            FpgaSplitTransport::Simulated { has_queue: false } => {
                FpgaBackend::new_simulated_async_without_queue(
                    profile,
                    max_rows,
                    fwe_backend_fpga::KCOLUMN_ENGINE_K_MAX,
                    self.pin_cpu,
                )
            }
            FpgaSplitTransport::Xdma { dev_prefix } => {
                FpgaBackend::open_xdma_with_cpu(dev_prefix, profile, max_rows, self.pin_cpu)
            }
        }
    }

    #[must_use]
    pub const fn max_k(&self) -> usize {
        self.max_k
    }

    #[must_use]
    pub const fn prefill_tiles(&self) -> bool {
        self.prefill_tiles
    }

    /// The placement a model applies to its IQ4_XS matrices, with `default_share` when no
    /// share was given.
    pub(crate) fn row_split(&self, default_share: f64) -> FpgaRowSplit {
        FpgaRowSplit {
            share: self.row_share_or(default_share),
            max_k: self.max_k,
            prefill_tiles: self.prefill_tiles,
        }
    }
}

fn quantize_activations_q8k<'a>(
    backend: &mut CpuBackend,
    input: &[f32],
    in_dim: usize,
    k: usize,
    sb_per_row: usize,
    q8k_scratch: &'a mut [Q8KBlock],
) -> Result<&'a [Q8KBlock], ModelError> {
    backend
        .quantize_q8k_columns(input, in_dim, k, sb_per_row, q8k_scratch)
        .map_err(|e| {
            ModelError::WeightProvider(match e {
                BackendError::OutputSliceLengthMismatch { .. } => {
                    "Q8_K activation scratch under-allocated"
                }
                BackendError::ActivationSliceLengthMismatch { .. } => {
                    "Q8_K activation input length mismatch"
                }
                BackendError::InvalidCapability(msg) => msg,
                _ => "Q8_K activation quantization failed",
            })
        })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatrixEncoding {
    Quant(QuantType),
    CptcTrellis,
}

enum ModelSource<'a> {
    Gguf(&'a mut GgufFile),
    Bundle(&'a ModelBundleReader),
}

impl ModelSource<'_> {
    fn extract_config(&self) -> Result<ModelConfig, GgufModelError> {
        match self {
            Self::Gguf(gguf) => gguf.extract_qwen35_config().map_err(GgufModelError::Gguf),
            Self::Bundle(bundle) => Ok(bundle.model_config().clone()),
        }
    }

    fn has_tensor(&self, name: &str) -> bool {
        match self {
            Self::Gguf(gguf) => gguf.tensor(name).is_some(),
            Self::Bundle(bundle) => bundle.tensor(name).is_some(),
        }
    }

    fn tensor_encoding(&self, name: &str) -> Option<MatrixEncoding> {
        match self {
            Self::Gguf(gguf) => gguf
                .tensor(name)
                .and_then(|t| t.ggml_type().to_core_quant_type().ok())
                .map(MatrixEncoding::Quant),
            Self::Bundle(bundle) => bundle.tensor(name).map(|t| match t.storage() {
                ModelTensorStorage::F32 => MatrixEncoding::Quant(QuantType::F32),
                ModelTensorStorage::Iq4Xs => MatrixEncoding::Quant(QuantType::Iq4Xs),
                ModelTensorStorage::GgmlRaw { qtype } => MatrixEncoding::Quant(qtype),
                ModelTensorStorage::CptcTrellis => MatrixEncoding::CptcTrellis,
            }),
        }
    }

    fn read_tensor_f32(&mut self, name: &str, dims: &[u64]) -> Result<Vec<f32>, GgufModelError> {
        match self {
            Self::Gguf(gguf) => gguf
                .read_tensor_f32(name, dims)
                .map_err(GgufModelError::Gguf),
            Self::Bundle(bundle) => bundle
                .read_tensor_f32(name, dims)
                .map_err(GgufModelError::ModelBundle),
        }
    }

    fn read_matrix_raw(
        &mut self,
        name: &str,
        expected_in: usize,
        expected_out: usize,
    ) -> Result<(MatrixEncoding, Vec<u8>), GgufModelError> {
        match self {
            Self::Gguf(gguf) => {
                let (qtype, dims) = {
                    let info = gguf
                        .tensor(name)
                        .ok_or_else(|| GgufModelError::MissingTensor(name.to_owned()))?;
                    (
                        info.ggml_type()
                            .to_core_quant_type()
                            .map_err(GgufModelError::Gguf)?,
                        info.dims().to_vec(),
                    )
                };
                if dims.len() != 2
                    || dims[0] != expected_in as u64
                    || dims[1] != expected_out as u64
                {
                    return Err(GgufModelError::ShapeMismatch {
                        tensor: name.to_owned(),
                        expected: [expected_in, expected_out],
                        actual: dims,
                    });
                }
                let raw = gguf
                    .read_tensor_bytes(name, MAX_SINGLE_MATRIX_BYTES)
                    .map_err(GgufModelError::Gguf)?;
                Ok((MatrixEncoding::Quant(qtype), raw))
            }
            Self::Bundle(bundle) => read_bundle_matrix_raw(bundle, name, expected_in, expected_out),
        }
    }
}

fn read_bundle_matrix_raw(
    bundle: &ModelBundleReader,
    name: &str,
    expected_in: usize,
    expected_out: usize,
) -> Result<(MatrixEncoding, Vec<u8>), GgufModelError> {
    let info = bundle
        .tensor(name)
        .ok_or_else(|| GgufModelError::MissingTensor(name.to_owned()))?;
    let dims = info.dims();
    if dims.len() != 2 || dims[0] != expected_in as u64 || dims[1] != expected_out as u64 {
        return Err(GgufModelError::ShapeMismatch {
            tensor: name.to_owned(),
            expected: [expected_in, expected_out],
            actual: dims.to_vec(),
        });
    }
    let encoding = match info.storage() {
        ModelTensorStorage::F32 => MatrixEncoding::Quant(QuantType::F32),
        ModelTensorStorage::Iq4Xs => MatrixEncoding::Quant(QuantType::Iq4Xs),
        ModelTensorStorage::GgmlRaw { qtype } => MatrixEncoding::Quant(qtype),
        ModelTensorStorage::CptcTrellis => MatrixEncoding::CptcTrellis,
    };
    let raw = bundle
        .read_tensor_bytes(name, MAX_SINGLE_MATRIX_BYTES)
        .map_err(GgufModelError::ModelBundle)?;
    Ok((encoding, raw))
}

/// Consecutive-span stopwatch that reads the clock only while switched on.
struct Lap(Option<Instant>);

impl Lap {
    fn start(on: bool) -> Self {
        Self(on.then(Instant::now))
    }

    /// Nanoseconds since the previous mark (`0` while off), starting the next span.
    fn next(&mut self) -> u64 {
        self.0.as_mut().map_or(0, |t| {
            let now = Instant::now();
            let d = u64::try_from(now.duration_since(*t).as_nanos()).unwrap_or(u64::MAX);
            *t = now;
            d
        })
    }
}

#[derive(Debug)]
enum LoadedMatrix {
    Iq4Xs {
        blocks: Vec<Iq4XsBlock>,
        in_dim: usize,
        out_dim: usize,
        sb_per_row: usize,
    },
    Iq4XsFpgaSplit {
        /// Full row-major host copy (`[0..out_dim)`); rows `[fpga_rows..out_dim)` run on CPU in
        /// parallel with the FPGA, which takes `k <= fpga_max_k` as one job and wider prefill
        /// chunks as one descriptor-queue batch of column tiles (or sits idle when
        /// `prefill_tiles` is off). On a card fault the CPU computes the card's rows too.
        all_cpu_blocks: Vec<Iq4XsBlock>,
        fpga_slice: UploadedWeightSlice,
        in_dim: usize,
        out_dim: usize,
        fpga_rows: usize,
        fpga_max_k: usize,
        prefill_tiles: bool,
        sb_per_row: usize,
    },
    Mixed {
        qtype: QuantType,
        raw: Vec<u8>,
        in_dim: usize,
        out_dim: usize,
        row_bytes: usize,
    },
    Cptc {
        data: Vec<u8>,
        in_dim: usize,
        out_dim: usize,
        row_bytes: usize,
    },
    Cuda {
        handle: CudaMatrixHandle,
        byte_len: usize,
        in_dim: usize,
        out_dim: usize,
    },
}

impl LoadedMatrix {
    /// Where this matrix computes after load.
    fn placement(&self) -> ComputePlacement {
        match self {
            Self::Cuda { .. } => ComputePlacement::SingleCuda,
            Self::Iq4XsFpgaSplit { .. } => ComputePlacement::Split,
            Self::Iq4Xs { .. } | Self::Mixed { .. } | Self::Cptc { .. } => {
                ComputePlacement::SingleCpu
            }
        }
    }

    fn load(
        source: &mut ModelSource<'_>,
        name: &str,
        expected_in: usize,
        expected_out: usize,
    ) -> Result<Self, GgufModelError> {
        Self::load_placed(source, name, expected_in, expected_out, None, None)
    }

    fn load_with_cuda(
        source: &mut ModelSource<'_>,
        name: &str,
        expected_in: usize,
        expected_out: usize,
        cuda: Option<&mut CudaBackend>,
    ) -> Result<Self, GgufModelError> {
        Self::load_placed(source, name, expected_in, expected_out, cuda, None)
    }

    fn from_raw_cpu(
        name: &str,
        encoding: MatrixEncoding,
        raw: Vec<u8>,
        expected_in: usize,
        expected_out: usize,
    ) -> Result<Self, GgufModelError> {
        match encoding {
            MatrixEncoding::CptcTrellis => {
                let row_bytes = cptc_row_bytes(expected_in)
                    .map_err(|_| GgufModelError::InvalidQuantLayout(name.to_owned()))?;
                let expected_bytes = row_bytes
                    .checked_mul(expected_out)
                    .ok_or_else(|| GgufModelError::InvalidQuantLayout(name.to_owned()))?;
                if raw.len() != expected_bytes {
                    return Err(GgufModelError::InvalidQuantLayout(name.to_owned()));
                }
                // Validate every CPTC row scale & zero AXI padding eagerly at load time.
                for r in 0..expected_out {
                    validate_cptc_row(&raw[r * row_bytes..(r + 1) * row_bytes], expected_in)
                        .map_err(|_| GgufModelError::InvalidQuantLayout(name.to_owned()))?;
                }
                Ok(Self::Cptc {
                    data: raw,
                    in_dim: expected_in,
                    out_dim: expected_out,
                    row_bytes,
                })
            }
            MatrixEncoding::Quant(qtype) => {
                let row_bytes = qtype
                    .row_bytes(expected_in)
                    .map_err(|_| GgufModelError::InvalidQuantLayout(name.to_owned()))?;
                let expected_bytes = row_bytes
                    .checked_mul(expected_out)
                    .ok_or_else(|| GgufModelError::InvalidQuantLayout(name.to_owned()))?;
                if raw.len() != expected_bytes {
                    return Err(GgufModelError::InvalidQuantLayout(name.to_owned()));
                }
                if qtype == QuantType::Iq4Xs {
                    let sb_per_row = expected_in / QK_K;
                    let total_blocks = expected_out
                        .checked_mul(sb_per_row)
                        .ok_or_else(|| GgufModelError::InvalidQuantLayout(name.to_owned()))?;
                    let mut blocks = Vec::with_capacity(total_blocks);
                    for chunk in raw.as_chunks::<IQ4_XS_BLOCK_BYTES>().0 {
                        blocks
                            .push(Iq4XsBlock::from_le_bytes(chunk).map_err(|_| {
                                GgufModelError::InvalidQuantLayout(name.to_owned())
                            })?);
                    }
                    Ok(Self::Iq4Xs {
                        blocks,
                        in_dim: expected_in,
                        out_dim: expected_out,
                        sb_per_row,
                    })
                } else {
                    Ok(Self::Mixed {
                        qtype,
                        raw,
                        in_dim: expected_in,
                        out_dim: expected_out,
                        row_bytes,
                    })
                }
            }
        }
    }

    fn load_placed(
        source: &mut ModelSource<'_>,
        name: &str,
        expected_in: usize,
        expected_out: usize,
        cuda: Option<&mut CudaBackend>,
        fpga: Option<(&mut FpgaBackend, FpgaRowSplit)>,
    ) -> Result<Self, GgufModelError> {
        let (encoding, raw) = source.read_matrix_raw(name, expected_in, expected_out)?;
        let MatrixEncoding::Quant(qtype) = encoding else {
            return Self::from_raw_cpu(name, encoding, raw, expected_in, expected_out);
        };
        let row_bytes = qtype
            .row_bytes(expected_in)
            .map_err(|_| GgufModelError::InvalidQuantLayout(name.to_owned()))?;
        let expected_bytes = row_bytes
            .checked_mul(expected_out)
            .ok_or_else(|| GgufModelError::InvalidQuantLayout(name.to_owned()))?;
        if raw.len() != expected_bytes {
            return Err(GgufModelError::InvalidQuantLayout(name.to_owned()));
        }

        if let Some(gpu) = cuda
            && gpu.profile().capabilities().supports_quant(qtype)
            && (raw.len() as u64) <= gpu.vram_budget_remaining()
        {
            let handle = gpu
                .upload_matrix(qtype, &raw, expected_in, expected_out)
                .map_err(GgufModelError::Backend)?;
            return Ok(Self::Cuda {
                handle,
                byte_len: raw.len(),
                in_dim: expected_in,
                out_dim: expected_out,
            });
        }

        let cpu_mat = Self::from_raw_cpu(name, encoding, raw, expected_in, expected_out)?;
        Self::place_on_fpga(cpu_mat, fpga)
    }

    /// Splits an IQ4_XS host matrix's leading `row_share` rows onto `fpga` (rounded down to
    /// whole row groups, bounded by the result slot and free DDR4); anything else stays as is.
    fn place_on_fpga(
        cpu_mat: Self,
        fpga: Option<(&mut FpgaBackend, FpgaRowSplit)>,
    ) -> Result<Self, GgufModelError> {
        if let Self::Iq4Xs {
            blocks,
            in_dim,
            out_dim,
            sb_per_row,
        } = cpu_mat
        {
            if let Some((fpga_dev, split)) = fpga
                && sb_per_row <= FPGA_MAX_SUPER_BLOCKS
            {
                let max_slot_rows = fpga_dev.max_rows().min(DDR4_RES_SLOT_BYTES / 4);
                let raw_rows =
                    (((out_dim as f64) * split.share).floor() as usize).min(max_slot_rows);
                let fpga_rows = (raw_rows / FPGA_ROWS_PER_GROUP) * FPGA_ROWS_PER_GROUP;
                let res_bytes = fpga_rows
                    .checked_mul(4)
                    .and_then(|b| b.checked_next_multiple_of(FPGA_AXI_BEAT_BYTES));
                if fpga_rows >= FPGA_ROWS_PER_GROUP
                    && fpga_rows < out_dim
                    && res_bytes.is_some_and(|b| b <= DDR4_RES_SLOT_BYTES)
                    && let Ok(ddr_bytes) = burst_weight_byte_len(sb_per_row, fpga_rows)
                    && fpga_dev
                        .ddr4_allocator_mut()
                        .peek_allocate(ddr_bytes as u64)
                        .is_some()
                {
                    let split_idx = fpga_rows * sb_per_row;
                    let fpga_slice = fpga_dev
                        .upload_iq4_xs_slice(&blocks[..split_idx], sb_per_row, fpga_rows)
                        .map_err(GgufModelError::Fpga)?;
                    return Ok(Self::Iq4XsFpgaSplit {
                        all_cpu_blocks: blocks,
                        fpga_slice,
                        in_dim,
                        out_dim,
                        fpga_rows,
                        fpga_max_k: split.max_k,
                        prefill_tiles: split.prefill_tiles && fpga_dev.queue_depth().is_some(),
                        sb_per_row,
                    });
                }
            }
            return Ok(Self::Iq4Xs {
                blocks,
                in_dim,
                out_dim,
                sb_per_row,
            });
        }
        Ok(cpu_mat)
    }

    const fn in_dim(&self) -> usize {
        match self {
            Self::Iq4Xs { in_dim, .. }
            | Self::Iq4XsFpgaSplit { in_dim, .. }
            | Self::Mixed { in_dim, .. }
            | Self::Cptc { in_dim, .. }
            | Self::Cuda { in_dim, .. } => *in_dim,
        }
    }

    const fn out_dim(&self) -> usize {
        match self {
            Self::Iq4Xs { out_dim, .. }
            | Self::Iq4XsFpgaSplit { out_dim, .. }
            | Self::Mixed { out_dim, .. }
            | Self::Cptc { out_dim, .. }
            | Self::Cuda { out_dim, .. } => *out_dim,
        }
    }

    const fn is_fpga_split(&self) -> bool {
        matches!(self, Self::Iq4XsFpgaSplit { .. })
    }

    /// FPGA rows of a split matrix (`0` otherwise).
    const fn fpga_rows(&self) -> usize {
        match self {
            Self::Iq4XsFpgaSplit { fpga_rows, .. } => *fpga_rows,
            _ => 0,
        }
    }

    /// Whether a call on this matrix is traced (the IQ4_XS host and split paths).
    const fn is_traced(&self) -> bool {
        matches!(self, Self::Iq4Xs { .. } | Self::Iq4XsFpgaSplit { .. })
    }

    fn dequantize_row_into(&self, row: usize, dst: &mut [f32]) -> Result<(), ModelError> {
        if row >= self.out_dim() || dst.len() != self.in_dim() {
            return Err(ModelError::WeightProvider(
                "embedding row index or destination slice out of bounds",
            ));
        }
        match self {
            Self::Iq4Xs {
                blocks, sb_per_row, ..
            } => {
                for b in 0..*sb_per_row {
                    blocks[row * *sb_per_row + b]
                        .dequantize_into(&mut dst[b * QK_K..(b + 1) * QK_K])
                        .map_err(|_| {
                            ModelError::WeightProvider("IQ4_XS embedding row dequantization failed")
                        })?;
                }
                Ok(())
            }
            Self::Mixed {
                qtype,
                raw,
                row_bytes,
                ..
            } => {
                let start = row * *row_bytes;
                dequantize_row(*qtype, &raw[start..start + *row_bytes], dst)
                    .map_err(|_| ModelError::WeightProvider("embedding row dequantization failed"))
            }
            Self::Cptc {
                data,
                in_dim,
                row_bytes,
                ..
            } => {
                let start = row * *row_bytes;
                dequantize_cptc_row(&data[start..start + *row_bytes], *in_dim, dst).map_err(|_| {
                    ModelError::WeightProvider("CPTC embedding row dequantization failed")
                })
            }
            Self::Iq4XsFpgaSplit { .. } | Self::Cuda { .. } => Err(ModelError::WeightProvider(
                "embedding table must remain host-resident for row lookup",
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute(
        &self,
        backend: &mut CpuBackend,
        cuda: Option<&mut CudaBackend>,
        fpga: Option<&mut FpgaBackend>,
        fpga_counters: &mut FpgaCounters,
        spans: Option<&mut CallSpans>,
        q8k_scratch: &mut [Q8KBlock],
        split_cpu_scratch: &mut [f32],
        columns: ColumnBatch,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), ModelError> {
        let k = columns.get();
        let in_dim = self.in_dim();
        let out_dim = self.out_dim();
        let expected_in_len = k
            .checked_mul(in_dim)
            .ok_or(ModelError::WeightProvider("input slice size overflow"))?;
        let expected_out_len = k
            .checked_mul(out_dim)
            .ok_or(ModelError::WeightProvider("output slice size overflow"))?;
        if input.len() != expected_in_len || output.len() != expected_out_len {
            return Err(ModelError::WeightProvider(
                "linear projection input/output slice length mismatch",
            ));
        }
        match self {
            Self::Iq4Xs {
                blocks, sb_per_row, ..
            } => {
                let mut lap = Lap::start(spans.is_some());
                let q8_acts =
                    quantize_activations_q8k(backend, input, in_dim, k, *sb_per_row, q8k_scratch)?;
                let quant_ns = lap.next();
                backend
                    .execute_iq4_xs_direct(blocks, q8_acts, *sb_per_row, out_dim, columns, output)
                    .map_err(|_| ModelError::WeightProvider("CPU IQ4_XS execution failed"))?;
                if let Some(s) = spans {
                    *s = CallSpans {
                        quant_ns,
                        cpu_ns: lap.next(),
                        ..CallSpans::default()
                    };
                }
                Ok(())
            }
            Self::Iq4XsFpgaSplit {
                all_cpu_blocks,
                fpga_slice,
                fpga_rows,
                fpga_max_k,
                prefill_tiles,
                sb_per_row,
                ..
            } => {
                let mut lap = Lap::start(spans.is_some());
                let q8_acts =
                    quantize_activations_q8k(backend, input, in_dim, k, *sb_per_row, q8k_scratch)?;
                let quant_ns = lap.next();
                let tiled = k > *fpga_max_k;
                if fpga_counters.faulted || (tiled && !*prefill_tiles) {
                    // Card bypassed after an earlier fault, or prefill tiling switched off:
                    // the card stays untouched and the host takes every row.
                    backend
                        .execute_iq4_xs_direct(
                            all_cpu_blocks,
                            q8_acts,
                            *sb_per_row,
                            out_dim,
                            columns,
                            output,
                        )
                        .map_err(|_| ModelError::WeightProvider("CPU IQ4_XS execution failed"))?;
                    if let Some(s) = spans {
                        *s = CallSpans {
                            quant_ns,
                            cpu_ns: lap.next(),
                            ..CallSpans::default()
                        };
                    }
                    return Ok(());
                }
                let fpga_dev = fpga.ok_or(ModelError::WeightProvider(
                    "FPGA-split matrix scheduled without initialized FPGA backend",
                ))?;
                let cpu_rows = out_dim
                    .checked_sub(*fpga_rows)
                    .filter(|&r| *fpga_rows > 0 && r > 0)
                    .ok_or(ModelError::WeightProvider(
                        "invalid FPGA/CPU split row partition",
                    ))?;
                let split_idx = fpga_rows
                    .checked_mul(*sb_per_row)
                    .filter(|&idx| idx <= all_cpu_blocks.len())
                    .ok_or(ModelError::WeightProvider(
                        "invalid FPGA/CPU split block index",
                    ))?;
                let (fpga_blocks, cpu_blocks) = all_cpu_blocks.split_at(split_idx);
                let cpu_out_len = k
                    .checked_mul(cpu_rows)
                    .ok_or(ModelError::WeightProvider("CPU split output size overflow"))?;
                // K columns stage both row ranges in scratch (`k * out_dim` floats: the CPU
                // rows always, the card's rows only after a fault); one column writes in place.
                if k > 1 && split_cpu_scratch.len() < k * out_dim {
                    return Err(ModelError::WeightProvider(
                        "FPGA-split CPU scratch buffer under-allocated",
                    ));
                }
                // 1. Kick off the FPGA DDR4 slice first on the lock-free async worker so DMA +
                //    fabric overlap 100% with the host P-core worker pool: one job up to
                //    `fpga_max_k` columns, one descriptor batch of column tiles beyond that.
                let submitted = if tiled {
                    submit_column_tiles(fpga_dev, *fpga_slice, q8_acts, k, *sb_per_row, *fpga_max_k)
                        .map(FpgaWork::Tiles)
                } else {
                    fpga_dev
                        .submit_uploaded_slice(*fpga_slice, q8_acts, columns)
                        .map(FpgaWork::Single)
                };
                let submit_ns = lap.next();
                // 2. Run complementary CPU rows concurrently on the worker pool. One column writes
                //    straight into `output[fpga_rows..]`; K columns go through scratch because
                //    each column's CPU rows sit `out_dim` floats apart in `output`.
                let cpu_res = if k == 1 {
                    backend.execute_iq4_xs_direct(
                        cpu_blocks,
                        q8_acts,
                        *sb_per_row,
                        cpu_rows,
                        columns,
                        &mut output[*fpga_rows..],
                    )
                } else {
                    backend.execute_iq4_xs_direct(
                        cpu_blocks,
                        q8_acts,
                        *sb_per_row,
                        cpu_rows,
                        columns,
                        &mut split_cpu_scratch[..cpu_out_len],
                    )
                };
                let cpu_ns = lap.next();
                // 3. Always join the in-flight FPGA work before returning so hardware never stays
                //    busy. The engine's row-major readback is transposed straight into rows
                //    `[0..fpga_rows)` of every output column (stride `out_dim`).
                let fpga_res = match submitted {
                    Ok(FpgaWork::Single(pending)) => {
                        match ColumnMajorOut::strided(output, *fpga_rows, k, out_dim) {
                            Ok(fpga_dst) => fpga_dev.finish_uploaded_slice(pending, fpga_dst),
                            Err(err) => {
                                fpga_dev.abandon_pending(pending);
                                Err(err)
                            }
                        }
                    }
                    Ok(FpgaWork::Tiles(pending)) => finish_column_tiles(
                        fpga_dev,
                        pending,
                        output,
                        *fpga_rows,
                        k,
                        out_dim,
                        *fpga_max_k,
                    ),
                    Err(err) => Err(err),
                };
                let finish_ns = lap.next();
                cpu_res.map_err(|_| ModelError::WeightProvider("CPU split execution failed"))?;
                // 4. A card fault (submit, finish or a job the engine flagged) never fails the
                //    call: the host computes the card's rows with the same kernel, so the output
                //    stays bit-exact, and latches `fpga_counters.faulted` so later calls bypass
                //    the wedged card immediately instead of paying a 2 s timeout on every matmul.
                match fpga_res {
                    Ok(st) => {
                        fpga_counters.stats.saturating_add_assign(st);
                        if tiled {
                            fpga_counters.tiled_calls = fpga_counters.tiled_calls.saturating_add(1);
                        }
                    }
                    Err(err) => {
                        fpga_counters.faults = fpga_counters.faults.saturating_add(1);
                        if !fpga_counters.faulted {
                            fpga_counters.faulted = true;
                            eprintln!(
                                "warning: FPGA split call failed ({err}); bypassing the FPGA card and running all rows on the CPU for the rest of this model's lifetime"
                            );
                        }
                        if k == 1 {
                            backend.execute_iq4_xs_direct(
                                fpga_blocks,
                                q8_acts,
                                *sb_per_row,
                                *fpga_rows,
                                columns,
                                &mut output[..*fpga_rows],
                            )
                        } else {
                            let fallback = &mut split_cpu_scratch[cpu_out_len..k * out_dim];
                            backend
                                .execute_iq4_xs_direct(
                                    fpga_blocks,
                                    q8_acts,
                                    *sb_per_row,
                                    *fpga_rows,
                                    columns,
                                    fallback,
                                )
                                .map(|()| {
                                    for (col, src) in fallback.chunks_exact(*fpga_rows).enumerate()
                                    {
                                        let dst_base = col * out_dim;
                                        output[dst_base..dst_base + *fpga_rows]
                                            .copy_from_slice(src);
                                    }
                                })
                        }
                        .map_err(|_| {
                            ModelError::WeightProvider("CPU fallback for FPGA rows failed")
                        })?;
                    }
                }
                // 5. K columns: place each column's CPU rows `[fpga_rows..out_dim)`.
                if k > 1 {
                    for (col, src) in split_cpu_scratch[..cpu_out_len]
                        .chunks_exact(cpu_rows)
                        .enumerate()
                    {
                        let dst_base = col * out_dim + *fpga_rows;
                        output[dst_base..dst_base + cpu_rows].copy_from_slice(src);
                    }
                }
                if let Some(s) = spans {
                    *s = CallSpans {
                        fpga: true,
                        quant_ns,
                        submit_ns,
                        cpu_ns,
                        finish_ns,
                        place_ns: lap.next(),
                    };
                }
                Ok(())
            }
            Self::Mixed { qtype, raw, .. } => backend
                .execute_mixed_quant_k_columns(*qtype, raw, in_dim, out_dim, columns, input, output)
                .map_err(|_| ModelError::WeightProvider("CPU mixed-quant execution failed")),
            Self::Cptc { data, .. } => backend
                .execute_cptc_k_columns(data, in_dim, out_dim, columns, input, output)
                .map_err(|_| ModelError::WeightProvider("CPU CPTC trellis execution failed")),
            Self::Cuda { handle, .. } => {
                let gpu = cuda.ok_or(ModelError::WeightProvider(
                    "CUDA matrix scheduled without initialized CUDA backend",
                ))?;
                gpu.execute_matrix_k_columns(*handle, columns, input, output)
                    .map_err(|_| ModelError::WeightProvider("CUDA matrix execution failed"))
            }
        }
    }
}

/// Per-model FPGA call counters: the card's telemetry plus host-side bookkeeping the
/// telemetry cannot see.
#[derive(Debug, Default, Clone, Copy)]
pub struct FpgaCounters {
    /// Summed hardware telemetry of every job that completed.
    pub stats: XdmaJobStats,
    /// Calls whose FPGA rows the host recomputed after a card fault (submit, finish or a
    /// flagged job). Every one of them is a wedged or misprogrammed card; zero is normal.
    pub faults: u64,
    /// Calls wider than `fpga_max_k` that ran as one descriptor-queue batch of column tiles.
    pub tiled_calls: u64,
    /// Set on the first card fault so every later call skips FPGA submission and runs all rows
    /// on the host instead of blocking on repeated hardware timeouts.
    pub faulted: bool,
}

/// FPGA work in flight for one split call.
enum FpgaWork {
    Single(FpgaPending),
    Tiles(FpgaBatchPending),
}

/// Column tiles of a `k`-column batch as `(first_column, columns)`, each at most `tile`
/// columns wide, in column order. `tile` of zero is treated as one.
fn column_tiles(k: usize, tile: usize) -> impl Iterator<Item = (usize, usize)> {
    let tile = tile.max(1);
    (0..k)
        .step_by(tile)
        .map(move |start| (start, tile.min(k - start)))
}

/// Columns per job when a `k > max_k` chunk is tiled: bounded by the engine's `K_MAX`, the
/// per-job DDR4 result slot for `n_rows`, and the configured single-job width.
fn tile_columns(fpga_dev: &FpgaBackend, n_rows: usize, max_k: usize) -> Result<usize, FpgaError> {
    Ok(chunk_columns(fpga_dev.job_columns(), n_rows)?
        .min(max_k)
        .max(1))
}

/// Submits a `k`-column activation set against `slice` as one descriptor-queue batch: one
/// job per column tile, every job reading its own `nb`-block columns of `q8_acts` and the
/// same resident weights. Fails (before any DMA) when the bitstream has no queue or the
/// batch would not fit its depth.
fn submit_column_tiles(
    fpga_dev: &mut FpgaBackend,
    slice: UploadedWeightSlice,
    q8_acts: &[Q8KBlock],
    k: usize,
    nb: usize,
    max_k: usize,
) -> Result<FpgaBatchPending, FpgaError> {
    let tile = tile_columns(fpga_dev, slice.rows(), max_k)?;
    let n_tiles = k.div_ceil(tile);
    let Some(depth) = fpga_dev.queue_depth() else {
        return Err(FpgaError::Xdma(XdmaError::QueueUnsupported { q_params: 0 }));
    };
    if n_tiles > depth {
        return Err(FpgaError::Queue(QueuePlanError::TooManyJobs {
            jobs: n_tiles,
            depth,
        }));
    }
    // Two short vectors per tiled call (at most `MAX_BATCH_COLUMNS` entries each); the batch
    // planner below allocates its plan per call as well, and this is the prefill path.
    let mut acts = Vec::with_capacity(n_tiles);
    let mut jobs = Vec::with_capacity(n_tiles);
    for (index, (start, cols)) in column_tiles(k, tile).enumerate() {
        let blocks = q8_acts.get(start * nb..(start + cols) * nb).ok_or(
            FpgaError::ActivationLengthMismatch {
                expected: k * nb,
                actual: q8_acts.len(),
            },
        )?;
        acts.push(BatchActivation::new(blocks, nb)?);
        let columns = ColumnBatch::new(cols).map_err(|_| FpgaError::InvalidJobColumns(cols))?;
        jobs.push(BatchJob::new(slice, index, columns));
    }
    fpga_dev.submit_batch(&acts, &jobs)
}

/// Joins a tiled batch, transposing tile `t`'s results into rows `[0..fpga_rows)` of its
/// columns inside `output` (`k` columns of `out_dim` floats). A bad output view abandons the
/// batch so the engine is idle again.
fn finish_column_tiles(
    fpga_dev: &mut FpgaBackend,
    pending: FpgaBatchPending,
    output: &mut [f32],
    fpga_rows: usize,
    k: usize,
    out_dim: usize,
    max_k: usize,
) -> Result<XdmaJobStats, FpgaError> {
    let tile = match tile_columns(fpga_dev, fpga_rows, max_k) {
        Ok(tile) => tile,
        Err(err) => {
            fpga_dev.abandon_batch(pending);
            return Err(err);
        }
    };
    let mut views = Vec::with_capacity(pending.jobs());
    for (chunk, (_, cols)) in output.chunks_mut(tile * out_dim).zip(column_tiles(k, tile)) {
        match ColumnMajorOut::strided(chunk, fpga_rows, cols, out_dim) {
            Ok(view) => views.push(view),
            Err(err) => {
                fpga_dev.abandon_batch(pending);
                return Err(err);
            }
        }
    }
    if views.len() != pending.jobs() {
        let err = FpgaError::OutputLengthMismatch {
            expected: pending.jobs(),
            actual: views.len(),
        };
        fpga_dev.abandon_batch(pending);
        return Err(err);
    }
    fpga_dev.finish_batch(pending, &mut views)
}

/// One IQ4_XS projection placed exactly as the model loader places it (host-only, or split
/// with the FPGA), so benchmarks replay the model's per-call path on synthetic weights.
#[derive(Debug)]
pub(crate) struct Iq4XsProjection(LoadedMatrix);

impl Iq4XsProjection {
    /// Places `out_dim` rows of `in_dim / QK_K` blocks each, splitting `row_share` of the rows
    /// onto the FPGA when `fpga` is given.
    pub(crate) fn place(
        blocks: Vec<Iq4XsBlock>,
        in_dim: usize,
        out_dim: usize,
        fpga: Option<(&mut FpgaBackend, FpgaRowSplit)>,
    ) -> Result<Self, GgufModelError> {
        let sb_per_row = in_dim / QK_K;
        if !in_dim.is_multiple_of(QK_K) || out_dim.checked_mul(sb_per_row) != Some(blocks.len()) {
            return Err(GgufModelError::InvalidQuantLayout(
                "synthetic IQ4_XS projection".to_owned(),
            ));
        }
        let cpu_mat = LoadedMatrix::Iq4Xs {
            blocks,
            in_dim,
            out_dim,
            sb_per_row,
        };
        LoadedMatrix::place_on_fpga(cpu_mat, fpga).map(Self)
    }

    /// Rows on the FPGA (`0` when the projection stayed on the host).
    #[must_use]
    pub(crate) const fn fpga_rows(&self) -> usize {
        self.0.fpga_rows()
    }

    #[must_use]
    pub(crate) const fn out_dim(&self) -> usize {
        self.0.out_dim()
    }

    /// The model's projection call (`LoadedMatrix::execute`), recording `spans` when given and
    /// accumulating FPGA telemetry and fault-latch state into `fpga_counters`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute(
        &self,
        backend: &mut CpuBackend,
        fpga: Option<&mut FpgaBackend>,
        fpga_counters: &mut FpgaCounters,
        spans: Option<&mut CallSpans>,
        q8k_scratch: &mut [Q8KBlock],
        split_cpu_scratch: &mut [f32],
        columns: ColumnBatch,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), ModelError> {
        self.0.execute(
            backend,
            None,
            fpga,
            fpga_counters,
            spans,
            q8k_scratch,
            split_cpu_scratch,
            columns,
            input,
            output,
        )
    }

    /// Only the FPGA rows of a split projection with the CPU matmul idle: quantize on the `cpu`
    /// pool, submit, finish. `output` holds `fpga_rows` floats per column. Records `spans` when
    /// given.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_fpga_only(
        &self,
        cpu: &mut CpuBackend,
        fpga: &mut FpgaBackend,
        spans: Option<&mut CallSpans>,
        q8k_scratch: &mut [Q8KBlock],
        columns: ColumnBatch,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), ModelError> {
        let LoadedMatrix::Iq4XsFpgaSplit {
            fpga_slice,
            in_dim,
            fpga_rows,
            sb_per_row,
            ..
        } = &self.0
        else {
            return Err(ModelError::WeightProvider(
                "FPGA-only call on a projection without FPGA rows",
            ));
        };
        let k = columns.get();
        if input.len() != k * in_dim || output.len() != k * fpga_rows {
            return Err(ModelError::WeightProvider(
                "FPGA-only input/output slice length mismatch",
            ));
        }
        let mut lap = Lap::start(spans.is_some());
        let q8_acts = quantize_activations_q8k(cpu, input, *in_dim, k, *sb_per_row, q8k_scratch)?;
        let quant_ns = lap.next();
        let pending = fpga
            .submit_uploaded_slice(*fpga_slice, q8_acts, columns)
            .map_err(|_| ModelError::WeightProvider("FPGA submit failed"))?;
        let submit_ns = lap.next();
        let dst = ColumnMajorOut::contiguous(output, *fpga_rows)
            .map_err(|_| ModelError::WeightProvider("FPGA-only output view invalid"))?;
        fpga.finish_uploaded_slice(pending, dst)
            .map_err(|_| ModelError::WeightProvider("FPGA finish failed"))?;
        if let Some(s) = spans {
            *s = CallSpans {
                fpga: true,
                quant_ns,
                submit_ns,
                finish_ns: lap.next(),
                ..CallSpans::default()
            };
        }
        Ok(())
    }
}

/// Configuration for allocating GPU-resident KV caches and GDN recurrent state layers.
#[derive(Debug, Clone, Copy)]
pub struct CudaStateConfig {
    pub max_seq_len: usize,
    pub kv_precision: KvPrecision,
    pub enable_snapshots: bool,
    /// Offloads QSA KV + Indexer caches to CUDA. The per-layer H2D/D2H round-trips can cost
    /// more than host sparse attention at small contexts; `--no-cuda-qsa` keeps them on the CPU.
    pub accel_qsa: bool,
}

#[derive(Debug)]
enum LayerMixerWeights {
    Linear {
        qkv: LoadedMatrix,
        z: LoadedMatrix,
        alpha: LoadedMatrix,
        beta: LoadedMatrix,
        out: LoadedMatrix,
        conv1d: Vec<f32>,
        ssm_a: Vec<f32>,
        dt_bias: Vec<f32>,
        ssm_norm: Vec<f32>,
        cuda_gdn: Option<CudaGdnLayerHandle>,
    },
    Full {
        q: LoadedMatrix,
        k: LoadedMatrix,
        v: LoadedMatrix,
        out: LoadedMatrix,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        cuda_kv: Option<CudaKvLayerHandle>,
    },
}

#[derive(Debug)]
struct TrunkLayerWeights {
    attn_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    mixer: LayerMixerWeights,
    ffn_gate: LoadedMatrix,
    ffn_up: LoadedMatrix,
    ffn_down: LoadedMatrix,
}

#[derive(Debug)]
struct MtpWeights {
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: LoadedMatrix,
    attn_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    q: LoadedMatrix,
    k: LoadedMatrix,
    v: LoadedMatrix,
    out: LoadedMatrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ffn_gate: LoadedMatrix,
    ffn_up: LoadedMatrix,
    ffn_down: LoadedMatrix,
    shared_head_norm: Option<Vec<f32>>,
    shared_head_head: Option<LoadedMatrix>,
}

/// Immutable loaded weight tensors for all Qwen3.8 trunk layers, embeddings, and optional MTP block.
#[derive(Debug)]
struct GgufWeightStore {
    token_embd: LoadedMatrix,
    output_norm: Vec<f32>,
    output_head: Option<LoadedMatrix>,
    layers: Vec<TrunkLayerWeights>,
    mtp: Option<MtpWeights>,
}

impl GgufWeightStore {
    /// Applies `f` to every matrix in the store. A matrix field added to the store,
    /// a mixer variant, or `MtpWeights` must be added here so placement-derived
    /// facts stay complete.
    fn visit_matrices(&self, f: &mut dyn FnMut(&LoadedMatrix)) {
        f(&self.token_embd);
        if let Some(head) = &self.output_head {
            f(head);
        }
        for layer in &self.layers {
            match &layer.mixer {
                LayerMixerWeights::Linear {
                    qkv,
                    z,
                    alpha,
                    beta,
                    out,
                    ..
                } => {
                    f(qkv);
                    f(z);
                    f(alpha);
                    f(beta);
                    f(out);
                }
                LayerMixerWeights::Full { q, k, v, out, .. } => {
                    f(q);
                    f(k);
                    f(v);
                    f(out);
                }
            }
            f(&layer.ffn_gate);
            f(&layer.ffn_up);
            f(&layer.ffn_down);
        }
        if let Some(mtp) = &self.mtp {
            f(&mtp.eh_proj);
            f(&mtp.q);
            f(&mtp.k);
            f(&mtp.v);
            f(&mtp.out);
            f(&mtp.ffn_gate);
            f(&mtp.ffn_up);
            f(&mtp.ffn_down);
            if let Some(head) = &mtp.shared_head_head {
                f(head);
            }
        }
    }
}

/// Zero-allocation decode profiler counters (enabled via `--profile` on `fwe generate`).
#[derive(Debug, Default, Clone, Copy)]
pub struct ModelProfile {
    pub cuda_lm_head_ns: u64,
    pub cuda_lm_head_calls: u64,
    pub cuda_mixer_ns: u64,
    pub cuda_mixer_calls: u64,
    pub cuda_fused_gdn_ns: u64,
    pub cuda_fused_gdn_calls: u64,
    pub cuda_fused_qkv_ns: u64,
    pub cuda_fused_qkv_calls: u64,
    pub cuda_qkv_ns: u64,
    pub cuda_z_ns: u64,
    pub cuda_ab_ns: u64,
    pub cuda_ssm_out_ns: u64,
    pub cuda_attn_q_ns: u64,
    pub cuda_attn_kv_ns: u64,
    pub cuda_attn_o_ns: u64,
    pub cuda_ffn_ns: u64,
    pub cuda_kv_gqa_ns: u64,
    pub cuda_kv_gqa_calls: u64,
    pub cuda_gdn_ns: u64,
    pub cuda_gdn_calls: u64,
    pub cpu_iq4xs_ns: u64,
    pub cpu_iq4xs_calls: u64,
    pub fpga_split_ns: u64,
    pub fpga_split_wait_ns: u64,
    pub fpga_split_calls: u64,
    pub cpu_mixed_ns: u64,
    pub cpu_mixed_calls: u64,
    pub cpu_mixed_scalar_ns: u64,
    pub cpu_mixed_scalar_calls: u64,
    pub cpu_cptc_ns: u64,
    pub cpu_cptc_calls: u64,
}

/// Complete Qwen3.8 GGUF model resident across CPU, optional CUDA VRAM, and optional FPGA DDR4.
#[derive(Debug)]
pub struct GgufCpuModel {
    config: ModelConfig,
    weights: GgufWeightStore,
    backend: CpuBackend,
    cuda: Option<CudaBackend>,
    fpga: Option<FpgaBackend>,
    fpga_counters: FpgaCounters,
    /// Whether prefill chunks wider than the single-job width are tiled onto the card.
    fpga_prefill_tiles: bool,
    profile_enabled: bool,
    profile: ModelProfile,
    q8k_scratch: Vec<Q8KBlock>,
    split_cpu_scratch: Vec<f32>,
    /// Per-call trace of IQ4_XS projections, recorded while profiling is on.
    call_trace: Option<CallTrace>,
}

impl GgufCpuModel {
    /// Where this model's matrix-vector compute lives after load (`docs/spec/
    /// scheduler-signals.md`, arithmetic order): the signals endpoint's
    /// `model.order_id` names the reference order of the backend that holds every
    /// matrix, and the compute is mixed when the matrices span backends.
    pub(crate) fn compute_placement(&self) -> ComputePlacement {
        let mut saw_cuda = false;
        let mut saw_cpu = false;
        let mut split = false;
        self.weights
            .visit_matrices(&mut |matrix| match matrix.placement() {
                ComputePlacement::SingleCuda => saw_cuda = true,
                ComputePlacement::SingleCpu => saw_cpu = true,
                ComputePlacement::SingleGpuIeee { .. } | ComputePlacement::Split => split = true,
            });
        if split || (saw_cuda && saw_cpu) {
            ComputePlacement::Split
        } else if saw_cuda {
            ComputePlacement::SingleCuda
        } else {
            ComputePlacement::SingleCpu
        }
    }

    /// Loads every tensor required by `ModelConfig`, placing `lm_head`, full-attention mixers,
    /// linear-attention mixers, and (when `cuda_state` is provided) GPU-resident KV/GDN state
    /// onto CUDA VRAM in RoleSplit priority order up to `gpu_vram_budget_bytes` (`0` = CPU-only),
    /// and optionally offloading eligible IQ4_XS FFN row slices onto FPGA DDR4 when `fpga_cfg` is provided.
    pub fn from_gguf(
        gguf: &mut GgufFile,
        num_threads: usize,
        gpu_vram_budget_bytes: u64,
        cuda_state: Option<CudaStateConfig>,
        fpga_cfg: Option<&FpgaSplitConfig>,
    ) -> Result<Self, GgufModelError> {
        Self::from_source(
            ModelSource::Gguf(gguf),
            num_threads,
            gpu_vram_budget_bytes,
            cuda_state,
            fpga_cfg,
        )
    }

    /// Loads every tensor required by `ModelConfig` from a pre-packed model bundle,
    /// using parallel positional reads for CPU-resident FFN weights to minimize startup latency.
    pub fn from_model_bundle(
        bundle: &ModelBundleReader,
        num_threads: usize,
        gpu_vram_budget_bytes: u64,
        cuda_state: Option<CudaStateConfig>,
        fpga_cfg: Option<&FpgaSplitConfig>,
    ) -> Result<Self, GgufModelError> {
        Self::from_source(
            ModelSource::Bundle(bundle),
            num_threads,
            gpu_vram_budget_bytes,
            cuda_state,
            fpga_cfg,
        )
    }

    fn from_source(
        mut source: ModelSource<'_>,
        num_threads: usize,
        gpu_vram_budget_bytes: u64,
        cuda_state: Option<CudaStateConfig>,
        fpga_cfg: Option<&FpgaSplitConfig>,
    ) -> Result<Self, GgufModelError> {
        let config = source.extract_config()?;
        if fpga_cfg.is_some_and(FpgaSplitConfig::sram_only) {
            return Err(GgufModelError::FpgaSramOnlyUnsupported);
        }
        let mtp_layers = config.mtp().num_hidden_layers();
        if mtp_layers > 1 {
            return Err(GgufModelError::UnsupportedMtpDepth(mtp_layers));
        }

        let h = config.hidden_size();
        let inter = config.intermediate_size();
        let vocab = config.vocab_size();
        let attn = config.attention();
        let head_dim = attn.head_dim();
        let q_dim = attn
            .num_attention_heads()
            .checked_mul(head_dim)
            .ok_or(GgufModelError::DimensionOverflow)?;
        let q_proj_out = if attn.output_gate() {
            q_dim
                .checked_mul(2)
                .ok_or(GgufModelError::DimensionOverflow)?
        } else {
            q_dim
        };
        let kv_dim = attn
            .num_key_value_heads()
            .checked_mul(head_dim)
            .ok_or(GgufModelError::DimensionOverflow)?;
        let gdn = config.linear_attention();
        let nv = gdn.num_value_heads();
        let dv = gdn.value_head_dim();
        let val_dim = nv
            .checked_mul(dv)
            .ok_or(GgufModelError::DimensionOverflow)?;
        let key_dim = gdn
            .num_key_heads()
            .checked_mul(gdn.key_head_dim())
            .ok_or(GgufModelError::DimensionOverflow)?;
        let conv_dim = key_dim
            .checked_mul(2)
            .and_then(|v| v.checked_add(val_dim))
            .ok_or(GgufModelError::DimensionOverflow)?;
        let conv_k = gdn.conv_kernel_dim();
        let h_twice = h.checked_mul(2).ok_or(GgufModelError::DimensionOverflow)?;

        let qkv_fused_out = q_proj_out
            .checked_add(kv_dim)
            .and_then(|v| v.checked_add(kv_dim))
            .ok_or(GgufModelError::DimensionOverflow)?;
        let max_in_dim = h.max(inter).max(q_dim).max(val_dim).max(h_twice);
        let max_out_dim = vocab.max(inter).max(qkv_fused_out).max(conv_dim).max(h);
        let mut cuda = if gpu_vram_budget_bytes > 0 {
            Some(
                CudaBackend::initialize_with_limits(
                    0,
                    gpu_vram_budget_bytes,
                    max_in_dim,
                    max_out_dim,
                )
                .map_err(GgufModelError::Backend)?,
            )
        } else {
            None
        };

        let mut fpga = if let Some(fcfg) = fpga_cfg {
            let max_fpga_rows = inter.max(h).min(DDR4_RES_SLOT_BYTES / 4);
            let dev = fcfg.open(max_fpga_rows).map_err(GgufModelError::Fpga)?;
            let mut split = fcfg.row_split(DEFAULT_FPGA_SHARE);
            if split.prefill_tiles && dev.queue_depth().is_none() {
                eprintln!(
                    "warning: the FPGA bitstream has no descriptor queue (Q_PARAMS reads 0); prefill tiling is disabled"
                );
                split.prefill_tiles = false;
            }
            Some((dev, split))
        } else {
            None
        };

        let token_embd = LoadedMatrix::load(&mut source, "token_embd.weight", h, vocab)?;
        let output_norm = source.read_tensor_f32("output_norm.weight", &[h as u64])?;
        let output_head = if config.tie_word_embeddings() {
            None
        } else {
            Some(LoadedMatrix::load_with_cuda(
                &mut source,
                "output.weight",
                h,
                vocab,
                cuda.as_mut(),
            )?)
        };

        struct LayerMixerPart {
            attn_norm: Vec<f32>,
            post_attn_norm: Vec<f32>,
            mixer: LayerMixerWeights,
        }
        let mut layer_parts: Vec<Option<LayerMixerPart>> =
            (0..config.num_layers()).map(|_| None).collect();
        for want_full_attn in [true, false] {
            for (il, &kind) in config.layer_kinds().iter().enumerate() {
                if (kind == LayerKind::FullAttention) != want_full_attn {
                    continue;
                }
                let attn_norm =
                    source.read_tensor_f32(&format!("blk.{il}.attn_norm.weight"), &[h as u64])?;
                let post_attn_norm = source.read_tensor_f32(
                    &format!("blk.{il}.post_attention_norm.weight"),
                    &[h as u64],
                )?;

                let mixer = match kind {
                    LayerKind::LinearAttention => {
                        let conv1d = source.read_tensor_f32(
                            &format!("blk.{il}.ssm_conv1d.weight"),
                            &[conv_k as u64, conv_dim as u64],
                        )?;
                        let ssm_a =
                            source.read_tensor_f32(&format!("blk.{il}.ssm_a"), &[nv as u64])?;
                        let dt_bias = source
                            .read_tensor_f32(&format!("blk.{il}.ssm_dt.bias"), &[nv as u64])?;
                        let ssm_norm = source
                            .read_tensor_f32(&format!("blk.{il}.ssm_norm.weight"), &[dv as u64])?;
                        let cuda_gdn = if let (Some(gpu), Some(st)) = (cuda.as_mut(), cuda_state) {
                            match gpu.alloc_gdn_layer(
                                gdn,
                                &conv1d,
                                &ssm_a,
                                &dt_bias,
                                &ssm_norm,
                                st.enable_snapshots,
                            ) {
                                Ok(handle) => Some(handle),
                                Err(
                                    BackendError::HardwareUnavailable(_)
                                    | BackendError::InvalidCapability(_),
                                ) => None,
                                Err(err) => return Err(GgufModelError::Backend(err)),
                            }
                        } else {
                            None
                        };
                        LayerMixerWeights::Linear {
                            out: LoadedMatrix::load_with_cuda(
                                &mut source,
                                &format!("blk.{il}.ssm_out.weight"),
                                val_dim,
                                h,
                                cuda.as_mut(),
                            )?,
                            qkv: LoadedMatrix::load_with_cuda(
                                &mut source,
                                &format!("blk.{il}.attn_qkv.weight"),
                                h,
                                conv_dim,
                                cuda.as_mut(),
                            )?,
                            z: LoadedMatrix::load_with_cuda(
                                &mut source,
                                &format!("blk.{il}.attn_gate.weight"),
                                h,
                                val_dim,
                                cuda.as_mut(),
                            )?,
                            alpha: LoadedMatrix::load_with_cuda(
                                &mut source,
                                &format!("blk.{il}.ssm_alpha.weight"),
                                h,
                                nv,
                                cuda.as_mut(),
                            )?,
                            beta: LoadedMatrix::load_with_cuda(
                                &mut source,
                                &format!("blk.{il}.ssm_beta.weight"),
                                h,
                                nv,
                                cuda.as_mut(),
                            )?,
                            conv1d,
                            ssm_a,
                            dt_bias,
                            ssm_norm,
                            cuda_gdn,
                        }
                    }
                    LayerKind::FullAttention => LayerMixerWeights::Full {
                        q: LoadedMatrix::load_with_cuda(
                            &mut source,
                            &format!("blk.{il}.attn_q.weight"),
                            h,
                            q_proj_out,
                            cuda.as_mut(),
                        )?,
                        k: LoadedMatrix::load_with_cuda(
                            &mut source,
                            &format!("blk.{il}.attn_k.weight"),
                            h,
                            kv_dim,
                            cuda.as_mut(),
                        )?,
                        v: LoadedMatrix::load_with_cuda(
                            &mut source,
                            &format!("blk.{il}.attn_v.weight"),
                            h,
                            kv_dim,
                            cuda.as_mut(),
                        )?,
                        out: LoadedMatrix::load_with_cuda(
                            &mut source,
                            &format!("blk.{il}.attn_output.weight"),
                            q_dim,
                            h,
                            cuda.as_mut(),
                        )?,
                        q_norm: source.read_tensor_f32(
                            &format!("blk.{il}.attn_q_norm.weight"),
                            &[head_dim as u64],
                        )?,
                        k_norm: source.read_tensor_f32(
                            &format!("blk.{il}.attn_k_norm.weight"),
                            &[head_dim as u64],
                        )?,
                        cuda_kv: None,
                    },
                };
                layer_parts[il] = Some(LayerMixerPart {
                    attn_norm,
                    post_attn_norm,
                    mixer,
                });
            }
        }

        let ffn_priority = |enc: Option<MatrixEncoding>| -> u8 {
            match enc {
                Some(MatrixEncoding::Quant(QuantType::Iq4Xs) | MatrixEncoding::CptcTrellis) => 2,
                Some(MatrixEncoding::Quant(q)) if CpuBackend::has_avx2_mixed_kernel(q) => 1,
                _ => 0,
            }
        };

        // Load MTP attention weights (and any scalar-fallback MTP FFN weights lacking AVX2
        // kernels) onto CUDA next so draft passes stay fast.
        let mtp = if mtp_layers == 1 {
            let il = config.num_layers();
            let shared_head_norm_name = format!("blk.{il}.nextn.shared_head_norm.weight");
            let shared_head_norm = if source.has_tensor(&shared_head_norm_name) {
                Some(source.read_tensor_f32(&shared_head_norm_name, &[h as u64])?)
            } else {
                None
            };
            let shared_head_head_name = format!("blk.{il}.nextn.shared_head_head.weight");
            let shared_head_head = if source.has_tensor(&shared_head_head_name) {
                Some(LoadedMatrix::load_with_cuda(
                    &mut source,
                    &shared_head_head_name,
                    h,
                    vocab,
                    cuda.as_mut(),
                )?)
            } else {
                None
            };
            let load_mtp_ffn = |src: &mut ModelSource<'_>,
                                name: &str,
                                in_d: usize,
                                out_d: usize,
                                cuda_opt: Option<&mut CudaBackend>|
             -> Result<LoadedMatrix, GgufModelError> {
                let enc = src.tensor_encoding(name);
                if ffn_priority(enc) == 0 {
                    LoadedMatrix::load_with_cuda(src, name, in_d, out_d, cuda_opt)
                } else {
                    LoadedMatrix::load(src, name, in_d, out_d)
                }
            };
            Some(MtpWeights {
                enorm: source
                    .read_tensor_f32(&format!("blk.{il}.nextn.enorm.weight"), &[h as u64])?,
                hnorm: source
                    .read_tensor_f32(&format!("blk.{il}.nextn.hnorm.weight"), &[h as u64])?,
                eh_proj: LoadedMatrix::load_with_cuda(
                    &mut source,
                    &format!("blk.{il}.nextn.eh_proj.weight"),
                    h_twice,
                    h,
                    cuda.as_mut(),
                )?,
                attn_norm: source
                    .read_tensor_f32(&format!("blk.{il}.attn_norm.weight"), &[h as u64])?,
                post_attn_norm: source.read_tensor_f32(
                    &format!("blk.{il}.post_attention_norm.weight"),
                    &[h as u64],
                )?,
                q: LoadedMatrix::load_with_cuda(
                    &mut source,
                    &format!("blk.{il}.attn_q.weight"),
                    h,
                    q_proj_out,
                    cuda.as_mut(),
                )?,
                k: LoadedMatrix::load_with_cuda(
                    &mut source,
                    &format!("blk.{il}.attn_k.weight"),
                    h,
                    kv_dim,
                    cuda.as_mut(),
                )?,
                v: LoadedMatrix::load_with_cuda(
                    &mut source,
                    &format!("blk.{il}.attn_v.weight"),
                    h,
                    kv_dim,
                    cuda.as_mut(),
                )?,
                out: LoadedMatrix::load_with_cuda(
                    &mut source,
                    &format!("blk.{il}.attn_output.weight"),
                    q_dim,
                    h,
                    cuda.as_mut(),
                )?,
                q_norm: source
                    .read_tensor_f32(&format!("blk.{il}.attn_q_norm.weight"), &[head_dim as u64])?,
                k_norm: source
                    .read_tensor_f32(&format!("blk.{il}.attn_k_norm.weight"), &[head_dim as u64])?,
                ffn_gate: load_mtp_ffn(
                    &mut source,
                    &format!("blk.{il}.ffn_gate.weight"),
                    h,
                    inter,
                    cuda.as_mut(),
                )?,
                ffn_up: load_mtp_ffn(
                    &mut source,
                    &format!("blk.{il}.ffn_up.weight"),
                    h,
                    inter,
                    cuda.as_mut(),
                )?,
                ffn_down: load_mtp_ffn(
                    &mut source,
                    &format!("blk.{il}.ffn_down.weight"),
                    inter,
                    h,
                    cuda.as_mut(),
                )?,
                shared_head_norm,
                shared_head_head,
            })
        } else {
            None
        };

        // Load trunk FFN weights in descending CPU-cost priority:
        //   0 = formats lacking CPU AVX2 kernels (F16 / BF16 / IQ3_S / IQ3_XXS / Q2_K / Q3_K) — placed BEFORE
        //       long-context GPU KV caches so scalar CPU fallbacks never stall decode,
        //   [GPU-resident KV caches allocated here after all 64 mixers, 48 GDN states, MTP, and
        //    priority-0 FFNs are safely resident],
        //   1 = heavier mixed-quant formats (Q6_K / Q5_K / Q4_K / Q8_0 / IQ4_NL),
        //   2 = IQ4_XS / CPTC trellis (fast AVX2 + optional FPGA row-split; loaded in parallel
        //       when streaming from a model bundle).
        let num_layers = config.num_layers();
        let mut ffn_gates: Vec<Option<LoadedMatrix>> = (0..num_layers).map(|_| None).collect();
        let mut ffn_ups: Vec<Option<LoadedMatrix>> = (0..num_layers).map(|_| None).collect();
        let mut ffn_downs: Vec<Option<LoadedMatrix>> = (0..num_layers).map(|_| None).collect();
        for pass_prio in 0u8..=2u8 {
            if pass_prio == 1
                && let (Some(gpu), Some(st)) = (cuda.as_mut(), cuda_state)
            {
                for part in layer_parts.iter_mut().flatten() {
                    if let LayerMixerWeights::Full { cuda_kv, .. } = &mut part.mixer {
                        match gpu.alloc_kv_layer(attn, st.max_seq_len, st.kv_precision) {
                            Ok(handle) => *cuda_kv = Some(handle),
                            Err(
                                BackendError::HardwareUnavailable(_)
                                | BackendError::InvalidCapability(_),
                            ) => break,
                            Err(err) => return Err(GgufModelError::Backend(err)),
                        }
                    }
                }
            }

            // Collect pending FFN tensors for this priority pass.
            let mut batch_specs: Vec<(usize, String, usize, usize, usize)> = Vec::new();
            for il in 0..num_layers {
                let specs = [
                    (format!("blk.{il}.ffn_gate.weight"), h, inter, 0usize),
                    (format!("blk.{il}.ffn_up.weight"), h, inter, 1usize),
                    (format!("blk.{il}.ffn_down.weight"), inter, h, 2usize),
                ];
                for (name, in_d, out_d, slot_id) in specs {
                    let enc = source.tensor_encoding(&name);
                    if ffn_priority(enc) == pass_prio {
                        batch_specs.push((il, name, in_d, out_d, slot_id));
                    }
                }
            }

            // Fast parallel positional load when reading CPU-resident FFN weights from a bundle.
            if pass_prio == 2
                && fpga.is_none()
                && let ModelSource::Bundle(bundle) = source
            {
                let vram_left = cuda.as_ref().map_or(0, CudaBackend::vram_budget_remaining);
                let any_fits_cuda = batch_specs.iter().any(|(_, name, _, _, _)| {
                    bundle.tensor(name).is_some_and(|t| {
                        t.storage() == ModelTensorStorage::Iq4Xs && t.byte_len() <= vram_left
                    })
                });
                if !any_fits_cuda {
                    let load_threads = num_threads.clamp(1, 8).min(batch_specs.len().max(1));
                    let mut results: Vec<Option<Result<LoadedMatrix, GgufModelError>>> =
                        (0..batch_specs.len()).map(|_| None).collect();
                    let chunk_len = batch_specs.len().div_ceil(load_threads).max(1);
                    let specs_ref = &batch_specs;
                    std::thread::scope(|scope| {
                        let mut out_rest = results.as_mut_slice();
                        let mut start_idx = 0usize;
                        while start_idx < specs_ref.len() {
                            let take = chunk_len.min(specs_ref.len() - start_idx);
                            let (out_chunk, next_rest) = out_rest.split_at_mut(take);
                            out_rest = next_rest;
                            let spec_chunk = &specs_ref[start_idx..start_idx + take];
                            scope.spawn(move || {
                                for (dst, (_, name, in_d, out_d, _)) in
                                    out_chunk.iter_mut().zip(spec_chunk.iter())
                                {
                                    *dst = Some(
                                        read_bundle_matrix_raw(bundle, name, *in_d, *out_d)
                                            .and_then(|(enc, raw)| {
                                                LoadedMatrix::from_raw_cpu(
                                                    name, enc, raw, *in_d, *out_d,
                                                )
                                            }),
                                    );
                                }
                            });
                            start_idx += take;
                        }
                    });
                    for ((il, _, _, _, slot_id), res) in batch_specs.into_iter().zip(results) {
                        let mat = res.ok_or(GgufModelError::DimensionOverflow)??;
                        match slot_id {
                            0 => ffn_gates[il] = Some(mat),
                            1 => ffn_ups[il] = Some(mat),
                            _ => ffn_downs[il] = Some(mat),
                        }
                    }
                    continue;
                }
            }

            for (il, name, in_d, out_d, slot_id) in batch_specs {
                let mat = LoadedMatrix::load_placed(
                    &mut source,
                    &name,
                    in_d,
                    out_d,
                    cuda.as_mut(),
                    fpga.as_mut().map(|(d, split)| (d, *split)),
                )?;
                match slot_id {
                    0 => ffn_gates[il] = Some(mat),
                    1 => ffn_ups[il] = Some(mat),
                    _ => ffn_downs[il] = Some(mat),
                }
            }
        }
        let mut layers = Vec::with_capacity(num_layers);
        for il in 0..num_layers {
            let LayerMixerPart {
                attn_norm,
                post_attn_norm,
                mixer,
            } = layer_parts[il]
                .take()
                .ok_or(GgufModelError::DimensionOverflow)?;
            layers.push(TrunkLayerWeights {
                attn_norm,
                post_attn_norm,
                mixer,
                ffn_gate: ffn_gates[il]
                    .take()
                    .ok_or(GgufModelError::DimensionOverflow)?,
                ffn_up: ffn_ups[il]
                    .take()
                    .ok_or(GgufModelError::DimensionOverflow)?,
                ffn_down: ffn_downs[il]
                    .take()
                    .ok_or(GgufModelError::DimensionOverflow)?,
            });
        }

        let max_sb = max_in_dim.div_ceil(QK_K);
        let q8k_len = MAX_BATCH_COLUMNS
            .checked_mul(max_sb)
            .ok_or(GgufModelError::DimensionOverflow)?;
        let q8k_scratch = vec![Q8KBlock::zero(); q8k_len];
        let (fpga_backend, fpga_prefill_tiles) = match fpga {
            Some((dev, split)) => (Some(dev), split.prefill_tiles),
            None => (None, false),
        };
        let split_cpu_scratch = if fpga_backend.is_some() {
            let split_cap = MAX_BATCH_COLUMNS
                .checked_mul(inter.max(h))
                .ok_or(GgufModelError::DimensionOverflow)?;
            vec![0.0_f32; split_cap]
        } else {
            Vec::new()
        };
        let backend = CpuBackend::host_ddr5_profile_with_threads(1, num_threads)
            .map_err(GgufModelError::Backend)?;

        Ok(Self {
            config,
            weights: GgufWeightStore {
                token_embd,
                output_norm,
                output_head,
                layers,
                mtp,
            },
            backend,
            cuda,
            fpga: fpga_backend,
            fpga_counters: FpgaCounters::default(),
            fpga_prefill_tiles,
            profile_enabled: false,
            profile: ModelProfile::default(),
            q8k_scratch,
            split_cpu_scratch,
            call_trace: None,
        })
    }

    /// Starts tracing IQ4_XS projection calls (up to `capacity` records, kept while profiling
    /// is on) and switches on the FPGA backend's per-call latency probe.
    pub fn enable_call_trace(&mut self, capacity: usize) -> Result<(), GgufModelError> {
        if let Some(fpga) = self.fpga.as_mut() {
            fpga.set_call_probe(true).map_err(GgufModelError::Fpga)?;
        }
        self.call_trace = Some(CallTrace::with_capacity(capacity));
        Ok(())
    }

    #[must_use]
    pub(crate) const fn call_trace(&self) -> Option<&CallTrace> {
        self.call_trace.as_ref()
    }

    #[must_use]
    pub fn cuda_target(&self) -> Option<&fwe_backend_cuda::nvrtc::CudaTarget> {
        self.cuda.as_ref().map(CudaBackend::target)
    }

    #[must_use]
    pub fn cuda_vram_allocated_bytes(&self) -> u64 {
        self.cuda
            .as_ref()
            .map_or(0, CudaBackend::vram_allocated_bytes)
    }

    #[must_use]
    pub fn cuda_kv_layers(&self) -> usize {
        self.weights
            .layers
            .iter()
            .filter(|l| {
                matches!(
                    l.mixer,
                    LayerMixerWeights::Full {
                        cuda_kv: Some(_),
                        ..
                    }
                )
            })
            .count()
    }

    #[must_use]
    pub fn cuda_gdn_layers(&self) -> usize {
        self.weights
            .layers
            .iter()
            .filter(|l| {
                matches!(
                    l.mixer,
                    LayerMixerWeights::Linear {
                        cuda_gdn: Some(_),
                        ..
                    }
                )
            })
            .count()
    }

    #[must_use]
    pub fn fpga_ddr4_used_bytes(&self) -> u64 {
        self.fpga.as_ref().map_or(0, FpgaBackend::ddr4_used_bytes)
    }

    #[must_use]
    pub fn fpga_split_matrices(&self) -> usize {
        self.weights
            .layers
            .iter()
            .map(|l| {
                usize::from(l.ffn_gate.is_fpga_split())
                    + usize::from(l.ffn_up.is_fpga_split())
                    + usize::from(l.ffn_down.is_fpga_split())
            })
            .sum()
    }

    #[must_use]
    pub fn fpga_pinned_cpu(&self) -> Option<usize> {
        self.fpga.as_ref().and_then(FpgaBackend::pinned_cpu)
    }

    #[must_use]
    pub fn fpga_poll_mode(&self) -> Option<bool> {
        self.fpga.as_ref().and_then(FpgaBackend::poll_mode)
    }

    #[must_use]
    pub const fn fpga_stats(&self) -> XdmaJobStats {
        self.fpga_counters.stats
    }

    /// FPGA engine jobs issued so far (one weight stream each, up to `job_columns` columns).
    #[cfg(test)]
    #[must_use]
    pub const fn fpga_jobs(&self) -> u64 {
        self.fpga_counters.stats.jobs
    }

    /// Whether prefill chunks wider than `fpga_max_k` are tiled onto the card (`None` without
    /// an FPGA).
    #[must_use]
    pub fn fpga_prefill_tiles(&self) -> Option<bool> {
        self.fpga.is_some().then_some(self.fpga_prefill_tiles)
    }

    /// Split calls whose FPGA rows the host recomputed after a card fault.
    #[must_use]
    pub const fn fpga_faults(&self) -> u64 {
        self.fpga_counters.faults
    }

    /// Whether a card fault has latched the FPGA split into permanent CPU bypass for this model.
    #[cfg(test)]
    #[must_use]
    pub const fn fpga_faulted(&self) -> bool {
        self.fpga_counters.faulted
    }

    /// Split calls wider than `fpga_max_k` that ran as one tiled descriptor-queue batch.
    #[must_use]
    pub const fn fpga_tiled_calls(&self) -> u64 {
        self.fpga_counters.tiled_calls
    }

    /// Columns per FPGA engine job (`K_MAX`), if an FPGA split is active.
    #[must_use]
    pub fn fpga_job_columns(&self) -> Option<usize> {
        self.fpga.as_ref().map(FpgaBackend::job_columns)
    }

    pub fn set_profile_enabled(&mut self, enabled: bool) {
        self.profile_enabled = enabled;
    }

    pub fn reset_profile(&mut self) {
        self.profile = ModelProfile::default();
        if let Some(trace) = self.call_trace.as_mut() {
            trace.clear();
        }
    }

    #[must_use]
    pub const fn profile(&self) -> ModelProfile {
        self.profile
    }

    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    #[must_use]
    pub fn num_threads(&self) -> usize {
        self.backend.num_threads()
    }

    #[must_use]
    pub fn avx2_enabled(&self) -> bool {
        self.backend.avx2_enabled()
    }

    /// Returns `true` if this GGUF loaded a Multi-Token Prediction (MTP) draft layer.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.weights.mtp.is_some()
    }

    /// Total weight bytes resident across host RAM, CUDA VRAM, and FPGA DDR4.
    #[must_use]
    pub fn resident_weight_bytes(&self) -> u64 {
        fn mat_bytes(m: &LoadedMatrix) -> u64 {
            match m {
                LoadedMatrix::Iq4Xs { blocks, .. } => {
                    (blocks.len() as u64) * (IQ4_XS_BLOCK_BYTES as u64)
                }
                LoadedMatrix::Iq4XsFpgaSplit {
                    all_cpu_blocks,
                    fpga_slice,
                    ..
                } => {
                    (all_cpu_blocks.len() as u64) * (IQ4_XS_BLOCK_BYTES as u64)
                        + fpga_slice.byte_len()
                }
                LoadedMatrix::Mixed { raw, .. } => raw.len() as u64,
                LoadedMatrix::Cptc { data, .. } => data.len() as u64,
                LoadedMatrix::Cuda { byte_len, .. } => *byte_len as u64,
            }
        }
        let w = &self.weights;
        let mut total = mat_bytes(&w.token_embd) + (w.output_norm.len() as u64) * 4;
        if let Some(ref head) = w.output_head {
            total += mat_bytes(head);
        }
        for l in &w.layers {
            total += (l.attn_norm.len() as u64 + l.post_attn_norm.len() as u64) * 4;
            total += mat_bytes(&l.ffn_gate) + mat_bytes(&l.ffn_up) + mat_bytes(&l.ffn_down);
            match &l.mixer {
                LayerMixerWeights::Linear {
                    qkv,
                    z,
                    alpha,
                    beta,
                    out,
                    conv1d,
                    ssm_a,
                    dt_bias,
                    ssm_norm,
                    ..
                } => {
                    total += mat_bytes(qkv)
                        + mat_bytes(z)
                        + mat_bytes(alpha)
                        + mat_bytes(beta)
                        + mat_bytes(out)
                        + ((conv1d.len() + ssm_a.len() + dt_bias.len() + ssm_norm.len()) as u64)
                            * 4;
                }
                LayerMixerWeights::Full {
                    q,
                    k,
                    v,
                    out,
                    q_norm,
                    k_norm,
                    ..
                } => {
                    total += mat_bytes(q)
                        + mat_bytes(k)
                        + mat_bytes(v)
                        + mat_bytes(out)
                        + ((q_norm.len() + k_norm.len()) as u64) * 4;
                }
            }
        }
        if let Some(ref m) = w.mtp {
            total += ((m.enorm.len()
                + m.hnorm.len()
                + m.attn_norm.len()
                + m.post_attn_norm.len()
                + m.q_norm.len()
                + m.k_norm.len()
                + m.shared_head_norm.as_ref().map_or(0, Vec::len)) as u64)
                * 4;
            total += mat_bytes(&m.eh_proj)
                + mat_bytes(&m.q)
                + mat_bytes(&m.k)
                + mat_bytes(&m.v)
                + mat_bytes(&m.out)
                + mat_bytes(&m.ffn_gate)
                + mat_bytes(&m.ffn_up)
                + mat_bytes(&m.ffn_down)
                + m.shared_head_head.as_ref().map_or(0, mat_bytes);
        }
        total
    }
}

impl GgufWeightStore {
    fn matrix_for_op(&self, op: ProjectionOp) -> Result<&LoadedMatrix, ModelError> {
        match op {
            ProjectionOp::LinearAttnQkv(l) => match &self.layer(l)?.mixer {
                LayerMixerWeights::Linear { qkv, .. } => Ok(qkv),
                LayerMixerWeights::Full { .. } => Err(ModelError::WeightProvider(
                    "expected linear-attention layer",
                )),
            },
            ProjectionOp::LinearAttnZ(l) => match &self.layer(l)?.mixer {
                LayerMixerWeights::Linear { z, .. } => Ok(z),
                LayerMixerWeights::Full { .. } => Err(ModelError::WeightProvider(
                    "expected linear-attention layer",
                )),
            },
            ProjectionOp::LinearAttnAlpha(l) => match &self.layer(l)?.mixer {
                LayerMixerWeights::Linear { alpha, .. } => Ok(alpha),
                LayerMixerWeights::Full { .. } => Err(ModelError::WeightProvider(
                    "expected linear-attention layer",
                )),
            },
            ProjectionOp::LinearAttnBeta(l) => match &self.layer(l)?.mixer {
                LayerMixerWeights::Linear { beta, .. } => Ok(beta),
                LayerMixerWeights::Full { .. } => Err(ModelError::WeightProvider(
                    "expected linear-attention layer",
                )),
            },
            ProjectionOp::LinearAttnOut(l) => match &self.layer(l)?.mixer {
                LayerMixerWeights::Linear { out, .. } => Ok(out),
                LayerMixerWeights::Full { .. } => Err(ModelError::WeightProvider(
                    "expected linear-attention layer",
                )),
            },
            ProjectionOp::FullAttnQ(l) => match &self.layer(l)?.mixer {
                LayerMixerWeights::Full { q, .. } => Ok(q),
                LayerMixerWeights::Linear { .. } => {
                    Err(ModelError::WeightProvider("expected full-attention layer"))
                }
            },
            ProjectionOp::FullAttnK(l) => match &self.layer(l)?.mixer {
                LayerMixerWeights::Full { k, .. } => Ok(k),
                LayerMixerWeights::Linear { .. } => {
                    Err(ModelError::WeightProvider("expected full-attention layer"))
                }
            },
            ProjectionOp::FullAttnV(l) => match &self.layer(l)?.mixer {
                LayerMixerWeights::Full { v, .. } => Ok(v),
                LayerMixerWeights::Linear { .. } => {
                    Err(ModelError::WeightProvider("expected full-attention layer"))
                }
            },
            ProjectionOp::FullAttnO(l) => match &self.layer(l)?.mixer {
                LayerMixerWeights::Full { out, .. } => Ok(out),
                LayerMixerWeights::Linear { .. } => {
                    Err(ModelError::WeightProvider("expected full-attention layer"))
                }
            },
            ProjectionOp::FfnGate(l) => Ok(&self.layer(l)?.ffn_gate),
            ProjectionOp::FfnUp(l) => Ok(&self.layer(l)?.ffn_up),
            ProjectionOp::FfnDown(l) => Ok(&self.layer(l)?.ffn_down),
            ProjectionOp::OutputHead => Ok(self.output_head.as_ref().unwrap_or(&self.token_embd)),
            ProjectionOp::MtpOutputHead => {
                let mtp = self.mtp()?;
                Ok(mtp
                    .shared_head_head
                    .as_ref()
                    .or(self.output_head.as_ref())
                    .unwrap_or(&self.token_embd))
            }
            ProjectionOp::MtpEhProj => Ok(&self.mtp()?.eh_proj),
            ProjectionOp::MtpAttnQ => Ok(&self.mtp()?.q),
            ProjectionOp::MtpAttnK => Ok(&self.mtp()?.k),
            ProjectionOp::MtpAttnV => Ok(&self.mtp()?.v),
            ProjectionOp::MtpAttnO => Ok(&self.mtp()?.out),
            ProjectionOp::MtpFfnGate => Ok(&self.mtp()?.ffn_gate),
            ProjectionOp::MtpFfnUp => Ok(&self.mtp()?.ffn_up),
            ProjectionOp::MtpFfnDown => Ok(&self.mtp()?.ffn_down),
        }
    }

    fn layer(&self, layer: LayerIndex) -> Result<&TrunkLayerWeights, ModelError> {
        self.layers
            .get(layer.get())
            .ok_or(ModelError::WeightProvider("layer index out of bounds"))
    }

    fn mtp(&self) -> Result<&MtpWeights, ModelError> {
        self.mtp
            .as_ref()
            .ok_or(ModelError::WeightProvider("MTP weights not present"))
    }
}

impl Qwen35Weights for GgufCpuModel {
    fn norm_convention(&self) -> RmsNormConvention {
        RmsNormConvention::Effective
    }

    fn gdn_decay_convention(&self) -> GdnDecayConvention {
        GdnDecayConvention::NegExpA
    }

    fn gdn_head_mapping(&self) -> GdnHeadMapping {
        GdnHeadMapping::Cyclic
    }

    fn embed_token(&mut self, token_id: u32, out: &mut [f32]) -> Result<(), ModelError> {
        self.weights
            .token_embd
            .dequantize_row_into(token_id as usize, out)
    }

    fn project_linear(
        &mut self,
        op: ProjectionOp,
        columns: ColumnBatch,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), ModelError> {
        let t0 = self.profile_enabled.then(Instant::now);
        let mat = self.weights.matrix_for_op(op)?;
        let mut spans = CallSpans::default();
        mat.execute(
            &mut self.backend,
            self.cuda.as_mut(),
            self.fpga.as_mut(),
            &mut self.fpga_counters,
            self.profile_enabled.then_some(&mut spans),
            &mut self.q8k_scratch,
            &mut self.split_cpu_scratch,
            columns,
            input,
            output,
        )?;
        if let Some(start) = t0 {
            let dt = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.profile.fpga_split_wait_ns = self
                .profile
                .fpga_split_wait_ns
                .saturating_add(spans.finish_ns);
            if let Some(trace) = self.call_trace.as_mut()
                && mat.is_traced()
            {
                trace.push(CallRecord {
                    op,
                    path: if spans.fpga {
                        CallPath::Split
                    } else {
                        CallPath::Cpu
                    },
                    columns: columns.get(),
                    in_dim: mat.in_dim(),
                    out_dim: mat.out_dim(),
                    fpga_rows: if spans.fpga { mat.fpga_rows() } else { 0 },
                    total_ns: dt,
                    spans,
                    fpga: if spans.fpga {
                        self.fpga.as_ref().and_then(FpgaBackend::last_call_timing)
                    } else {
                        None
                    },
                });
            }
            match mat {
                LoadedMatrix::Cuda { .. } => {
                    if matches!(op, ProjectionOp::OutputHead | ProjectionOp::MtpOutputHead) {
                        self.profile.cuda_lm_head_ns =
                            self.profile.cuda_lm_head_ns.saturating_add(dt);
                        self.profile.cuda_lm_head_calls =
                            self.profile.cuda_lm_head_calls.saturating_add(1);
                    } else {
                        self.profile.cuda_mixer_ns = self.profile.cuda_mixer_ns.saturating_add(dt);
                        self.profile.cuda_mixer_calls =
                            self.profile.cuda_mixer_calls.saturating_add(1);
                        match op {
                            ProjectionOp::LinearAttnQkv(_) => {
                                self.profile.cuda_qkv_ns =
                                    self.profile.cuda_qkv_ns.saturating_add(dt);
                            }
                            ProjectionOp::LinearAttnZ(_) => {
                                self.profile.cuda_z_ns = self.profile.cuda_z_ns.saturating_add(dt);
                            }
                            ProjectionOp::LinearAttnAlpha(_) | ProjectionOp::LinearAttnBeta(_) => {
                                self.profile.cuda_ab_ns =
                                    self.profile.cuda_ab_ns.saturating_add(dt);
                            }
                            ProjectionOp::LinearAttnOut(_) => {
                                self.profile.cuda_ssm_out_ns =
                                    self.profile.cuda_ssm_out_ns.saturating_add(dt);
                            }
                            ProjectionOp::FullAttnQ(_) | ProjectionOp::MtpAttnQ => {
                                self.profile.cuda_attn_q_ns =
                                    self.profile.cuda_attn_q_ns.saturating_add(dt);
                            }
                            ProjectionOp::FullAttnK(_)
                            | ProjectionOp::FullAttnV(_)
                            | ProjectionOp::MtpAttnK
                            | ProjectionOp::MtpAttnV => {
                                self.profile.cuda_attn_kv_ns =
                                    self.profile.cuda_attn_kv_ns.saturating_add(dt);
                            }
                            ProjectionOp::FullAttnO(_)
                            | ProjectionOp::MtpAttnO
                            | ProjectionOp::MtpEhProj => {
                                self.profile.cuda_attn_o_ns =
                                    self.profile.cuda_attn_o_ns.saturating_add(dt);
                            }
                            ProjectionOp::FfnGate(_)
                            | ProjectionOp::FfnUp(_)
                            | ProjectionOp::FfnDown(_)
                            | ProjectionOp::MtpFfnGate
                            | ProjectionOp::MtpFfnUp
                            | ProjectionOp::MtpFfnDown => {
                                self.profile.cuda_ffn_ns =
                                    self.profile.cuda_ffn_ns.saturating_add(dt);
                            }
                            ProjectionOp::OutputHead | ProjectionOp::MtpOutputHead => {}
                        }
                    }
                }
                LoadedMatrix::Iq4Xs { .. } => {
                    self.profile.cpu_iq4xs_ns = self.profile.cpu_iq4xs_ns.saturating_add(dt);
                    self.profile.cpu_iq4xs_calls = self.profile.cpu_iq4xs_calls.saturating_add(1);
                }
                LoadedMatrix::Iq4XsFpgaSplit { .. } => {
                    if spans.fpga {
                        self.profile.fpga_split_ns = self.profile.fpga_split_ns.saturating_add(dt);
                        self.profile.fpga_split_calls =
                            self.profile.fpga_split_calls.saturating_add(1);
                    } else {
                        self.profile.cpu_iq4xs_ns = self.profile.cpu_iq4xs_ns.saturating_add(dt);
                        self.profile.cpu_iq4xs_calls =
                            self.profile.cpu_iq4xs_calls.saturating_add(1);
                    }
                }
                LoadedMatrix::Mixed { qtype, .. } => {
                    if self.backend.uses_avx2_for_mixed(*qtype) {
                        self.profile.cpu_mixed_ns = self.profile.cpu_mixed_ns.saturating_add(dt);
                        self.profile.cpu_mixed_calls =
                            self.profile.cpu_mixed_calls.saturating_add(1);
                    } else {
                        self.profile.cpu_mixed_scalar_ns =
                            self.profile.cpu_mixed_scalar_ns.saturating_add(dt);
                        self.profile.cpu_mixed_scalar_calls =
                            self.profile.cpu_mixed_scalar_calls.saturating_add(1);
                    }
                }
                LoadedMatrix::Cptc { .. } => {
                    self.profile.cpu_cptc_ns = self.profile.cpu_cptc_ns.saturating_add(dt);
                    self.profile.cpu_cptc_calls = self.profile.cpu_cptc_calls.saturating_add(1);
                }
            }
        }
        Ok(())
    }

    fn attn_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError> {
        Ok(&self.weights.layer(layer)?.attn_norm)
    }

    fn post_attn_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError> {
        Ok(&self.weights.layer(layer)?.post_attn_norm)
    }

    fn q_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError> {
        match &self.weights.layer(layer)?.mixer {
            LayerMixerWeights::Full { q_norm, .. } => Ok(q_norm),
            LayerMixerWeights::Linear { .. } => Err(ModelError::WeightProvider(
                "q_norm requested on linear layer",
            )),
        }
    }

    fn k_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError> {
        match &self.weights.layer(layer)?.mixer {
            LayerMixerWeights::Full { k_norm, .. } => Ok(k_norm),
            LayerMixerWeights::Linear { .. } => Err(ModelError::WeightProvider(
                "k_norm requested on linear layer",
            )),
        }
    }

    fn gdn_conv_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError> {
        match &self.weights.layer(layer)?.mixer {
            LayerMixerWeights::Linear { conv1d, .. } => Ok(conv1d),
            LayerMixerWeights::Full { .. } => Err(ModelError::WeightProvider(
                "conv1d requested on full-attn layer",
            )),
        }
    }

    fn gdn_a_param(&self, layer: LayerIndex) -> Result<&[f32], ModelError> {
        match &self.weights.layer(layer)?.mixer {
            LayerMixerWeights::Linear { ssm_a, .. } => Ok(ssm_a),
            LayerMixerWeights::Full { .. } => Err(ModelError::WeightProvider(
                "ssm_a requested on full-attn layer",
            )),
        }
    }

    fn gdn_dt_bias(&self, layer: LayerIndex) -> Result<&[f32], ModelError> {
        match &self.weights.layer(layer)?.mixer {
            LayerMixerWeights::Linear { dt_bias, .. } => Ok(dt_bias),
            LayerMixerWeights::Full { .. } => Err(ModelError::WeightProvider(
                "dt_bias requested on full-attn layer",
            )),
        }
    }

    fn gdn_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError> {
        match &self.weights.layer(layer)?.mixer {
            LayerMixerWeights::Linear { ssm_norm, .. } => Ok(ssm_norm),
            LayerMixerWeights::Full { .. } => Err(ModelError::WeightProvider(
                "ssm_norm requested on full-attn layer",
            )),
        }
    }

    fn output_norm_weight(&self) -> Result<&[f32], ModelError> {
        Ok(&self.weights.output_norm)
    }

    fn mtp_enorm_weight(&self) -> Result<&[f32], ModelError> {
        Ok(&self.weights.mtp()?.enorm)
    }

    fn mtp_hnorm_weight(&self) -> Result<&[f32], ModelError> {
        Ok(&self.weights.mtp()?.hnorm)
    }

    fn mtp_attn_norm_weight(&self) -> Result<&[f32], ModelError> {
        Ok(&self.weights.mtp()?.attn_norm)
    }

    fn mtp_post_attn_norm_weight(&self) -> Result<&[f32], ModelError> {
        Ok(&self.weights.mtp()?.post_attn_norm)
    }

    fn mtp_q_norm_weight(&self) -> Result<&[f32], ModelError> {
        Ok(&self.weights.mtp()?.q_norm)
    }

    fn mtp_k_norm_weight(&self) -> Result<&[f32], ModelError> {
        Ok(&self.weights.mtp()?.k_norm)
    }

    fn mtp_shared_head_norm_weight(&self) -> Result<&[f32], ModelError> {
        let mtp = self.weights.mtp()?;
        Ok(mtp
            .shared_head_norm
            .as_deref()
            .unwrap_or(&self.weights.output_norm))
    }

    fn try_accel_linear_mixer(
        &mut self,
        layer: LayerIndex,
        columns: ColumnBatch,
        normed_in: &[f32],
        decay_convention: GdnDecayConvention,
        head_mapping: GdnHeadMapping,
        rms_norm_eps: f32,
        snap_col: Option<usize>,
        mixer_out: &mut [f32],
    ) -> Result<bool, ModelError> {
        let handles = match &self.weights.layer(layer)?.mixer {
            LayerMixerWeights::Linear {
                qkv: LoadedMatrix::Cuda { handle: qkv, .. },
                z: LoadedMatrix::Cuda { handle: z, .. },
                alpha: LoadedMatrix::Cuda { handle: alpha, .. },
                beta: LoadedMatrix::Cuda { handle: beta, .. },
                out: LoadedMatrix::Cuda { handle: out, .. },
                cuda_gdn: Some(gdn),
                ..
            } => CudaLinearMixerHandles {
                qkv: *qkv,
                z: *z,
                alpha: *alpha,
                beta: *beta,
                out: *out,
                gdn: *gdn,
            },
            _ => return Ok(false),
        };
        let t0 = self.profile_enabled.then(Instant::now);
        let gpu = self.cuda.as_mut().ok_or(ModelError::WeightProvider(
            "fused CUDA GDN mixer requested without initialized CUDA backend",
        ))?;
        gpu.execute_gdn_mixer_fused(
            handles,
            columns,
            normed_in,
            decay_convention,
            head_mapping,
            rms_norm_eps,
            snap_col,
            mixer_out,
        )
        .map_err(|_| ModelError::WeightProvider("fused CUDA GDN mixer execution failed"))?;
        if let Some(start) = t0 {
            let dt = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.profile.cuda_fused_gdn_ns = self.profile.cuda_fused_gdn_ns.saturating_add(dt);
            self.profile.cuda_fused_gdn_calls = self.profile.cuda_fused_gdn_calls.saturating_add(1);
        }
        Ok(true)
    }

    fn try_accel_full_attn_qkv(
        &mut self,
        layer: LayerIndex,
        columns: ColumnBatch,
        normed_in: &[f32],
        q_out: &mut [f32],
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<bool, ModelError> {
        let handles = match &self.weights.layer(layer)?.mixer {
            LayerMixerWeights::Full {
                q: LoadedMatrix::Cuda { handle: q, .. },
                k: LoadedMatrix::Cuda { handle: k, .. },
                v: LoadedMatrix::Cuda { handle: v, .. },
                ..
            } => CudaFullAttnQkvHandles {
                q: *q,
                k: *k,
                v: *v,
            },
            _ => return Ok(false),
        };
        let t0 = self.profile_enabled.then(Instant::now);
        let gpu = self.cuda.as_mut().ok_or(ModelError::WeightProvider(
            "fused CUDA QKV requested without initialized CUDA backend",
        ))?;
        gpu.execute_full_attn_qkv_fused(handles, columns, normed_in, q_out, k_out, v_out)
            .map_err(|_| ModelError::WeightProvider("fused CUDA QKV execution failed"))?;
        if let Some(start) = t0 {
            let dt = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.profile.cuda_fused_qkv_ns = self.profile.cuda_fused_qkv_ns.saturating_add(dt);
            self.profile.cuda_fused_qkv_calls = self.profile.cuda_fused_qkv_calls.saturating_add(1);
        }
        Ok(true)
    }

    fn try_host_gqa_decode(
        &mut self,
        spec: AttentionSpec,
        q_normed: &[f32],
        gate: Option<&[f32]>,
        kv_view: KvCacheView<'_>,
        out: &mut [f32],
    ) -> Result<bool, ModelError> {
        if !self.backend.supports_gqa_decode(spec, kv_view.precision()) {
            return Ok(false);
        }
        self.backend
            .execute_gqa_decode_step(spec, q_normed, gate, kv_view, out)
            .map_err(|_| ModelError::WeightProvider("host AVX2 GQA decode failed"))?;
        Ok(true)
    }

    fn try_accel_gqa_step(
        &mut self,
        layer: LayerIndex,
        q_normed: &[f32],
        gate: Option<&[f32]>,
        k_normed: &[f32],
        v: &[f32],
        out: &mut [f32],
    ) -> Result<bool, ModelError> {
        let handle = match &self.weights.layer(layer)?.mixer {
            LayerMixerWeights::Full { cuda_kv, .. } => *cuda_kv,
            LayerMixerWeights::Linear { .. } => None,
        };
        let Some(handle) = handle else {
            return Ok(false);
        };
        let t0 = self.profile_enabled.then(Instant::now);
        let gpu = self.cuda.as_mut().ok_or(ModelError::WeightProvider(
            "CUDA KV layer handle present without initialized CUDA backend",
        ))?;
        gpu.kv_append_and_gqa_step(handle, q_normed, gate, k_normed, v, out)
            .map_err(|_| ModelError::WeightProvider("CUDA KV append + GQA step failed"))?;
        if let Some(start) = t0 {
            let dt = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.profile.cuda_kv_gqa_ns = self.profile.cuda_kv_gqa_ns.saturating_add(dt);
            self.profile.cuda_kv_gqa_calls = self.profile.cuda_kv_gqa_calls.saturating_add(1);
        }
        Ok(true)
    }

    fn try_host_gdn_columns(
        &mut self,
        layer: LayerIndex,
        step: GdnHostStep<'_>,
    ) -> Result<bool, ModelError> {
        let (conv1d, ssm_a, dt_bias, ssm_norm) = match &self.weights.layer(layer)?.mixer {
            LayerMixerWeights::Linear {
                cuda_gdn: Some(_), ..
            } => return Ok(false),
            LayerMixerWeights::Linear {
                conv1d,
                ssm_a,
                dt_bias,
                ssm_norm,
                cuda_gdn: None,
                ..
            } => (
                conv1d.as_slice(),
                ssm_a.as_slice(),
                dt_bias.as_slice(),
                ssm_norm.as_slice(),
            ),
            LayerMixerWeights::Full { .. } => {
                return Err(ModelError::WeightProvider(
                    "GDN host step requested on full-attn layer",
                ));
            }
        };
        let mut job = step.into_job(conv1d, ssm_a, dt_bias, ssm_norm);
        self.backend.execute_gdn_columns(&mut job)?;
        Ok(true)
    }

    fn try_accel_gdn_step(
        &mut self,
        layer: LayerIndex,
        mixed_qkv_in: &[f32],
        z: &[f32],
        a: &[f32],
        b: &[f32],
        decay_convention: GdnDecayConvention,
        head_mapping: GdnHeadMapping,
        rms_norm_eps: f32,
        out: &mut [f32],
    ) -> Result<bool, ModelError> {
        let handle = match &self.weights.layer(layer)?.mixer {
            LayerMixerWeights::Linear { cuda_gdn, .. } => *cuda_gdn,
            LayerMixerWeights::Full { .. } => None,
        };
        let Some(handle) = handle else {
            return Ok(false);
        };
        let t0 = self.profile_enabled.then(Instant::now);
        let gpu = self.cuda.as_mut().ok_or(ModelError::WeightProvider(
            "CUDA GDN layer handle present without initialized CUDA backend",
        ))?;
        gpu.gdn_conv_and_recurrent_step(
            handle,
            mixed_qkv_in,
            z,
            a,
            b,
            decay_convention,
            head_mapping,
            rms_norm_eps,
            out,
        )
        .map_err(|_| ModelError::WeightProvider("CUDA GDN conv + recurrent step failed"))?;
        if let Some(start) = t0 {
            let dt = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.profile.cuda_gdn_ns = self.profile.cuda_gdn_ns.saturating_add(dt);
            self.profile.cuda_gdn_calls = self.profile.cuda_gdn_calls.saturating_add(1);
        }
        Ok(true)
    }

    fn capture_accel_gdn_snapshot(&mut self, layer: LayerIndex) -> Result<(), ModelError> {
        let handle = match &self.weights.layer(layer)?.mixer {
            LayerMixerWeights::Linear { cuda_gdn, .. } => *cuda_gdn,
            LayerMixerWeights::Full { .. } => None,
        };
        if let Some(handle) = handle {
            let gpu = self.cuda.as_mut().ok_or(ModelError::WeightProvider(
                "CUDA GDN snapshot requested without initialized CUDA backend",
            ))?;
            gpu.gdn_layer_capture_snapshot(handle)
                .map_err(|_| ModelError::WeightProvider("CUDA GDN snapshot capture failed"))?;
        }
        Ok(())
    }

    fn restore_accel_trunk_snapshot(&mut self, new_seq_len: usize) -> Result<(), ModelError> {
        let Some(gpu) = self.cuda.as_mut() else {
            return Ok(());
        };
        // Pre-validate every GPU KV layer cursor before mutating any device state.
        for layer in &self.weights.layers {
            if let LayerMixerWeights::Full {
                cuda_kv: Some(handle),
                ..
            } = &layer.mixer
            {
                let cur = gpu
                    .kv_layer_seq_len(*handle)
                    .map_err(|_| ModelError::WeightProvider("CUDA KV seq_len query failed"))?;
                if new_seq_len > cur {
                    return Err(ModelError::WeightProvider(
                        "CUDA KV rollback target exceeds current GPU sequence length",
                    ));
                }
            }
        }
        for layer in &self.weights.layers {
            match &layer.mixer {
                LayerMixerWeights::Full {
                    cuda_kv: Some(handle),
                    ..
                } => {
                    gpu.kv_layer_rollback_to(*handle, new_seq_len)
                        .map_err(|_| ModelError::WeightProvider("CUDA KV rollback failed"))?;
                }
                LayerMixerWeights::Linear {
                    cuda_gdn: Some(handle),
                    ..
                } => {
                    gpu.gdn_layer_restore_snapshot(*handle).map_err(|_| {
                        ModelError::WeightProvider("CUDA GDN snapshot restore failed")
                    })?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn reset_accel_state(&mut self) -> Result<(), ModelError> {
        let Some(gpu) = self.cuda.as_mut() else {
            return Ok(());
        };
        for layer in &self.weights.layers {
            match &layer.mixer {
                LayerMixerWeights::Full {
                    cuda_kv: Some(handle),
                    ..
                } => {
                    gpu.kv_layer_reset(*handle)
                        .map_err(|_| ModelError::WeightProvider("CUDA KV reset failed"))?;
                }
                LayerMixerWeights::Linear {
                    cuda_gdn: Some(handle),
                    ..
                } => {
                    gpu.gdn_layer_reset(*handle)
                        .map_err(|_| ModelError::WeightProvider("CUDA GDN reset failed"))?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn has_accel_state(&self) -> bool {
        self.cuda.is_some()
            && self.weights.layers.iter().any(|layer| match &layer.mixer {
                LayerMixerWeights::Full { cuda_kv, .. } => cuda_kv.is_some(),
                LayerMixerWeights::Linear { cuda_gdn, .. } => cuda_gdn.is_some(),
            })
    }
}

/// Errors encountered while loading a `GgufCpuModel`.
#[derive(Debug)]
pub enum GgufModelError {
    Gguf(GgufError),
    ModelBundle(ModelBundleError),
    Backend(BackendError),
    Fpga(FpgaError),
    InvalidFpgaDevice(String),
    InvalidFpgaShare(f64),
    InvalidFpgaMaxK(usize),
    FpgaOptionsRequireDevice,
    FpgaSramOnlyConflictsWithShare,
    FpgaSramOnlyUnsupported,
    DimensionOverflow,
    UnsupportedMtpDepth(usize),
    MissingTensor(String),
    ShapeMismatch {
        tensor: String,
        expected: [usize; 2],
        actual: Vec<u64>,
    },
    InvalidQuantLayout(String),
}

impl fmt::Display for GgufModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(err) => write!(f, "{err}"),
            Self::ModelBundle(err) => write!(f, "model bundle error: {err}"),
            Self::Backend(err) => write!(f, "backend init error: {err}"),
            Self::Fpga(err) => write!(f, "FPGA backend error: {err}"),
            Self::InvalidFpgaDevice(dev) => {
                write!(
                    f,
                    "invalid --fpga-dev `{dev}` (must be non-empty without NUL)"
                )
            }
            Self::InvalidFpgaShare(share) => write!(
                f,
                "invalid --fpga-share `{share}` (must be finite and in (0.0, 0.9])"
            ),
            Self::InvalidFpgaMaxK(max_k) => write!(
                f,
                "invalid --fpga-max-k `{max_k}` (must be in 1..={MAX_BATCH_COLUMNS})"
            ),
            Self::FpgaOptionsRequireDevice => write!(
                f,
                "`--fpga-share`, `--fpga-cpu`, `--fpga-max-k`, `--no-fpga-prefill`, and `--fpga-sram-only` require `--fpga-dev <prefix>`"
            ),
            Self::FpgaSramOnlyConflictsWithShare => write!(
                f,
                "`--fpga-sram-only` skips card DDR4 entirely and cannot be combined with `--fpga-share`"
            ),
            Self::FpgaSramOnlyUnsupported => write!(
                f,
                "`--fpga-sram-only` requires `qwen3next` BAR4 UltraRAM streaming (`--nvme-p2p`)"
            ),
            Self::DimensionOverflow => write!(f, "model dimension arithmetic overflow"),
            Self::UnsupportedMtpDepth(count) => {
                write!(f, "unsupported MTP layer count {count} (supported: 0 or 1)")
            }
            Self::MissingTensor(name) => write!(f, "missing required Qwen3.8 tensor `{name}`"),
            Self::ShapeMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "tensor `{tensor}` shape mismatch: expected {:?}, got {:?}",
                expected, actual
            ),
            Self::InvalidQuantLayout(name) => {
                write!(f, "invalid quantized byte layout for tensor `{name}`")
            }
        }
    }
}

impl std::error::Error for GgufModelError {}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::Write;
    use std::path::Path;

    use fwe_core::attention::KvPrecision;
    use fwe_core::quant::Q8_0_BLOCK_BYTES;
    use fwe_formats::gguf::{GGUF_MAGIC, GGUF_VERSION};
    use fwe_formats::tokenizer::BpeTokenizer;
    use fwe_runtime::model::{Qwen35Runner, argmax_token};
    use fwe_runtime::runner::{DraftHead, ModelRunner};

    use super::*;

    fn write_gguf_string(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        write_gguf_string(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
        write_gguf_string(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        write_gguf_string(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_string(buf, v);
    }

    fn push_kv_i32_arr(buf: &mut Vec<u8>, k: &str, vals: &[i32]) {
        write_gguf_string(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn push_kv_str_arr(buf: &mut Vec<u8>, k: &str, vals: &[String]) {
        write_gguf_string(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            write_gguf_string(buf, s);
        }
    }

    fn make_f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn make_iq4xs_matrix(in_dim: usize, out_dim: usize, seed: usize) -> Vec<u8> {
        let sb = in_dim / QK_K;
        let mut out = Vec::with_capacity(out_dim * sb * IQ4_XS_BLOCK_BYTES);
        for r in 0..out_dim {
            for b in 0..sb {
                let mut qs = [0u8; 128];
                for (i, byte) in qs.iter_mut().enumerate() {
                    let lo = ((r * 7 + b * 11 + i * 3 + seed) & 0x0f) as u8;
                    let hi = ((r * 5 + b * 13 + i * 7 + seed + 1) & 0x0f) as u8;
                    *byte = lo | (hi << 4);
                }
                let blk = Iq4XsBlock::from_parts(0x2800, 0x55aa, [0x12, 0x34, 0x56, 0x78], qs);
                out.extend_from_slice(&blk.to_le_bytes());
            }
        }
        out
    }

    fn make_q8_0_matrix(in_dim: usize, out_dim: usize, seed: usize) -> Vec<u8> {
        let nb = in_dim / 32;
        let mut out = Vec::with_capacity(out_dim * nb * Q8_0_BLOCK_BYTES);
        for r in 0..out_dim {
            for b in 0..nb {
                // d = 2^-10 (~0.000977)
                out.extend_from_slice(&0x1400u16.to_le_bytes());
                for i in 0..32 {
                    let q = (((r * 13 + b * 7 + i * 5 + seed) % 25) as i8) - 12;
                    out.push(q as u8);
                }
            }
        }
        out
    }

    fn make_q4_k_matrix(in_dim: usize, out_dim: usize, seed: usize) -> Vec<u8> {
        let sb = in_dim / QK_K;
        let mut out = Vec::with_capacity(out_dim * sb * 144);
        for r in 0..out_dim {
            for b in 0..sb {
                let mut blk = [0u8; 144];
                blk[0..2].copy_from_slice(&0x1800u16.to_le_bytes());
                blk[2..4].copy_from_slice(&0x1400u16.to_le_bytes());
                for (i, byte) in blk[4..16].iter_mut().enumerate() {
                    *byte = ((i + r + b + seed) & 0x3f) as u8;
                }
                for (i, byte) in blk[16..144].iter_mut().enumerate() {
                    *byte = ((i * 7 + r + seed) & 0xff) as u8;
                }
                out.extend_from_slice(&blk);
            }
        }
        out
    }

    pub(crate) fn write_tiny_qwen35_gguf(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
        // Tiny valid Qwen3.8 geometry: 4 trunk layers (3 GDN + 1 FullAttn) + 1 MTP layer.
        let h = 256usize;
        let inter = 256usize;
        let vocab = 256usize;
        let q_heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 32usize;
        let q_dim = q_heads * head_dim; // 128
        let kv_dim = kv_heads * head_dim; // 64
        let conv_k = 4usize;
        let nk = 2usize;
        let dk = 16usize;
        let nv = 4usize;
        let dv = 16usize;
        let val_dim = nv * dv; // 64
        let conv_dim = nk * dk * 2 + val_dim; // 128

        // Build full 256-entry GPT-2 byte-level vocabulary so BpeTokenizer loads cleanly.
        let mut vocab_strings = Vec::with_capacity(vocab);
        let mut is_direct = [false; 256];
        for b in 0x21u8..=0x7eu8 {
            is_direct[usize::from(b)] = true;
        }
        for b in 0xa1u8..=0xacu8 {
            is_direct[usize::from(b)] = true;
        }
        for b in 0xaeu8..=0xffu8 {
            is_direct[usize::from(b)] = true;
        }
        let mut extra = 0u32;
        for (b, &direct) in is_direct.iter().enumerate() {
            let ch = if direct {
                char::from(b as u8)
            } else {
                let c = char::from_u32(256 + extra).ok_or("unicode scalar")?;
                extra += 1;
                c
            };
            vocab_strings.push(ch.to_string());
        }
        let token_types = vec![1i32; vocab];

        let mut kv_buf = Vec::new();
        let mut kv_count = 0u64;
        macro_rules! kv {
            ($call:expr) => {{
                $call;
                kv_count += 1;
            }};
        }
        kv!(push_kv_str(&mut kv_buf, "general.architecture", "qwen35"));
        kv!(push_kv_u32(&mut kv_buf, "qwen35.block_count", 5));
        kv!(push_kv_u32(&mut kv_buf, "qwen35.nextn_predict_layers", 1));
        kv!(push_kv_u32(&mut kv_buf, "qwen35.context_length", 128));
        kv!(push_kv_u32(
            &mut kv_buf,
            "qwen35.embedding_length",
            h as u32
        ));
        kv!(push_kv_u32(
            &mut kv_buf,
            "qwen35.feed_forward_length",
            inter as u32
        ));
        kv!(push_kv_u32(
            &mut kv_buf,
            "qwen35.attention.head_count",
            q_heads as u32
        ));
        kv!(push_kv_u32(
            &mut kv_buf,
            "qwen35.attention.head_count_kv",
            kv_heads as u32
        ));
        kv!(push_kv_u32(
            &mut kv_buf,
            "qwen35.attention.key_length",
            head_dim as u32
        ));
        kv!(push_kv_u32(
            &mut kv_buf,
            "qwen35.attention.value_length",
            head_dim as u32
        ));
        kv!(push_kv_f32(
            &mut kv_buf,
            "qwen35.attention.layer_norm_rms_epsilon",
            1e-6
        ));
        kv!(push_kv_f32(&mut kv_buf, "qwen35.rope.freq_base", 10_000.0));
        kv!(push_kv_u32(&mut kv_buf, "qwen35.rope.dimension_count", 8));
        kv!(push_kv_i32_arr(
            &mut kv_buf,
            "qwen35.rope.dimension_sections",
            &[2, 1, 1, 0]
        ));
        kv!(push_kv_u32(
            &mut kv_buf,
            "qwen35.ssm.conv_kernel",
            conv_k as u32
        ));
        kv!(push_kv_u32(&mut kv_buf, "qwen35.ssm.state_size", dk as u32));
        kv!(push_kv_u32(
            &mut kv_buf,
            "qwen35.ssm.group_count",
            nk as u32
        ));
        kv!(push_kv_u32(
            &mut kv_buf,
            "qwen35.ssm.time_step_rank",
            nv as u32
        ));
        kv!(push_kv_u32(
            &mut kv_buf,
            "qwen35.ssm.inner_size",
            val_dim as u32
        ));
        kv!(push_kv_u32(
            &mut kv_buf,
            "qwen35.full_attention_interval",
            4
        ));
        kv!(push_kv_str(&mut kv_buf, "tokenizer.ggml.pre", "qwen35"));
        kv!(push_kv_str_arr(
            &mut kv_buf,
            "tokenizer.ggml.tokens",
            &vocab_strings
        ));
        kv!(push_kv_str_arr(&mut kv_buf, "tokenizer.ggml.merges", &[]));
        kv!(push_kv_i32_arr(
            &mut kv_buf,
            "tokenizer.ggml.token_type",
            &token_types
        ));
        kv!(push_kv_u32(&mut kv_buf, "tokenizer.ggml.eos_token_id", 0));

        let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let unit_h = make_f32_bytes(&vec![1.0_f32; h]);
        let unit_head = make_f32_bytes(&vec![1.0_f32; head_dim]);
        let unit_dv = make_f32_bytes(&vec![1.0_f32; dv]);
        let mut conv_w = vec![0.0_f32; conv_k * conv_dim];
        for ch in 0..conv_dim {
            conv_w[ch * conv_k + (conv_k - 1)] = 0.8;
        }
        let conv_bytes = make_f32_bytes(&conv_w);
        let ssm_a_bytes = make_f32_bytes(&vec![-0.5_f32; nv]);
        let dt_bias_bytes = make_f32_bytes(&vec![0.05_f32; nv]);

        tensors.push((
            "token_embd.weight".to_owned(),
            vec![h as u64, vocab as u64],
            8,
            make_q8_0_matrix(h, vocab, 1),
        ));
        tensors.push((
            "output_norm.weight".to_owned(),
            vec![h as u64],
            0,
            unit_h.clone(),
        ));
        tensors.push((
            "output.weight".to_owned(),
            vec![h as u64, vocab as u64],
            12,
            make_q4_k_matrix(h, vocab, 2),
        ));

        for il in 0..4usize {
            tensors.push((
                format!("blk.{il}.attn_norm.weight"),
                vec![h as u64],
                0,
                unit_h.clone(),
            ));
            tensors.push((
                format!("blk.{il}.post_attention_norm.weight"),
                vec![h as u64],
                0,
                unit_h.clone(),
            ));
            if il < 3 {
                tensors.push((
                    format!("blk.{il}.attn_qkv.weight"),
                    vec![h as u64, conv_dim as u64],
                    23,
                    make_iq4xs_matrix(h, conv_dim, 10 + il),
                ));
                tensors.push((
                    format!("blk.{il}.attn_gate.weight"),
                    vec![h as u64, val_dim as u64],
                    23,
                    make_iq4xs_matrix(h, val_dim, 20 + il),
                ));
                tensors.push((
                    format!("blk.{il}.ssm_alpha.weight"),
                    vec![h as u64, nv as u64],
                    8,
                    make_q8_0_matrix(h, nv, 30 + il),
                ));
                tensors.push((
                    format!("blk.{il}.ssm_beta.weight"),
                    vec![h as u64, nv as u64],
                    8,
                    make_q8_0_matrix(h, nv, 40 + il),
                ));
                tensors.push((
                    format!("blk.{il}.ssm_out.weight"),
                    vec![val_dim as u64, h as u64],
                    8,
                    make_q8_0_matrix(val_dim, h, 50 + il),
                ));
                tensors.push((
                    format!("blk.{il}.ssm_conv1d.weight"),
                    vec![conv_k as u64, conv_dim as u64],
                    0,
                    conv_bytes.clone(),
                ));
                tensors.push((
                    format!("blk.{il}.ssm_a"),
                    vec![nv as u64],
                    0,
                    ssm_a_bytes.clone(),
                ));
                tensors.push((
                    format!("blk.{il}.ssm_dt.bias"),
                    vec![nv as u64],
                    0,
                    dt_bias_bytes.clone(),
                ));
                tensors.push((
                    format!("blk.{il}.ssm_norm.weight"),
                    vec![dv as u64],
                    0,
                    unit_dv.clone(),
                ));
            } else {
                tensors.push((
                    format!("blk.{il}.attn_q.weight"),
                    vec![h as u64, (q_dim * 2) as u64],
                    12,
                    make_q4_k_matrix(h, q_dim * 2, 60),
                ));
                tensors.push((
                    format!("blk.{il}.attn_k.weight"),
                    vec![h as u64, kv_dim as u64],
                    8,
                    make_q8_0_matrix(h, kv_dim, 61),
                ));
                tensors.push((
                    format!("blk.{il}.attn_v.weight"),
                    vec![h as u64, kv_dim as u64],
                    8,
                    make_q8_0_matrix(h, kv_dim, 62),
                ));
                tensors.push((
                    format!("blk.{il}.attn_output.weight"),
                    vec![q_dim as u64, h as u64],
                    8,
                    make_q8_0_matrix(q_dim, h, 63),
                ));
                tensors.push((
                    format!("blk.{il}.attn_q_norm.weight"),
                    vec![head_dim as u64],
                    0,
                    unit_head.clone(),
                ));
                tensors.push((
                    format!("blk.{il}.attn_k_norm.weight"),
                    vec![head_dim as u64],
                    0,
                    unit_head.clone(),
                ));
            }
            tensors.push((
                format!("blk.{il}.ffn_gate.weight"),
                vec![h as u64, inter as u64],
                23,
                make_iq4xs_matrix(h, inter, 70 + il),
            ));
            tensors.push((
                format!("blk.{il}.ffn_up.weight"),
                vec![h as u64, inter as u64],
                23,
                make_iq4xs_matrix(h, inter, 80 + il),
            ));
            tensors.push((
                format!("blk.{il}.ffn_down.weight"),
                vec![inter as u64, h as u64],
                23,
                make_iq4xs_matrix(inter, h, 90 + il),
            ));
        }

        // MTP layer (blk.4)
        let il = 4usize;
        tensors.push((
            format!("blk.{il}.nextn.enorm.weight"),
            vec![h as u64],
            0,
            unit_h.clone(),
        ));
        tensors.push((
            format!("blk.{il}.nextn.hnorm.weight"),
            vec![h as u64],
            0,
            unit_h.clone(),
        ));
        tensors.push((
            format!("blk.{il}.nextn.eh_proj.weight"),
            vec![(h * 2) as u64, h as u64],
            12,
            make_q4_k_matrix(h * 2, h, 100),
        ));
        tensors.push((
            format!("blk.{il}.nextn.shared_head_norm.weight"),
            vec![h as u64],
            0,
            unit_h.clone(),
        ));
        tensors.push((
            format!("blk.{il}.attn_norm.weight"),
            vec![h as u64],
            0,
            unit_h.clone(),
        ));
        tensors.push((
            format!("blk.{il}.post_attention_norm.weight"),
            vec![h as u64],
            0,
            unit_h,
        ));
        tensors.push((
            format!("blk.{il}.attn_q.weight"),
            vec![h as u64, (q_dim * 2) as u64],
            12,
            make_q4_k_matrix(h, q_dim * 2, 101),
        ));
        tensors.push((
            format!("blk.{il}.attn_k.weight"),
            vec![h as u64, kv_dim as u64],
            8,
            make_q8_0_matrix(h, kv_dim, 102),
        ));
        tensors.push((
            format!("blk.{il}.attn_v.weight"),
            vec![h as u64, kv_dim as u64],
            8,
            make_q8_0_matrix(h, kv_dim, 103),
        ));
        tensors.push((
            format!("blk.{il}.attn_output.weight"),
            vec![q_dim as u64, h as u64],
            8,
            make_q8_0_matrix(q_dim, h, 104),
        ));
        tensors.push((
            format!("blk.{il}.attn_q_norm.weight"),
            vec![head_dim as u64],
            0,
            unit_head.clone(),
        ));
        tensors.push((
            format!("blk.{il}.attn_k_norm.weight"),
            vec![head_dim as u64],
            0,
            unit_head,
        ));
        tensors.push((
            format!("blk.{il}.ffn_gate.weight"),
            vec![h as u64, inter as u64],
            23,
            make_iq4xs_matrix(h, inter, 105),
        ));
        tensors.push((
            format!("blk.{il}.ffn_up.weight"),
            vec![h as u64, inter as u64],
            23,
            make_iq4xs_matrix(h, inter, 106),
        ));
        tensors.push((
            format!("blk.{il}.ffn_down.weight"),
            vec![inter as u64, h as u64],
            23,
            make_iq4xs_matrix(inter, h, 107),
        ));

        let mut file_buf = Vec::new();
        file_buf.extend_from_slice(&GGUF_MAGIC);
        file_buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        file_buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        file_buf.extend_from_slice(&kv_count.to_le_bytes());
        file_buf.extend_from_slice(&kv_buf);

        let mut rel_offset = 0u64;
        for (name, dims, gtype, payload) in &tensors {
            write_gguf_string(&mut file_buf, name);
            file_buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                file_buf.extend_from_slice(&d.to_le_bytes());
            }
            file_buf.extend_from_slice(&gtype.to_le_bytes());
            file_buf.extend_from_slice(&rel_offset.to_le_bytes());
            let padded = (payload.len() as u64).div_ceil(32) * 32;
            rel_offset += padded;
        }
        while file_buf.len() % 32 != 0 {
            file_buf.push(0);
        }
        for (_, _, _, payload) in &tensors {
            file_buf.extend_from_slice(payload);
            while file_buf.len() % 32 != 0 {
                file_buf.push(0);
            }
        }

        let mut f = std::fs::File::create(path)?;
        f.write_all(&file_buf)?;
        Ok(())
    }

    #[test]
    fn mixed_quant_gguf_loads_tokenizes_and_generates_bit_identically_across_k()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let gguf_path = dir.path().join("tiny_qwen35.gguf");
        write_tiny_qwen35_gguf(&gguf_path)?;

        let mut gguf = GgufFile::open(&gguf_path)?;
        let tokenizer = BpeTokenizer::from_gguf(&mut gguf)?;
        let mut model = GgufCpuModel::from_gguf(&mut gguf, 4, 0, None, None)?;
        let cfg = model.config().clone();
        let vocab = cfg.vocab_size();

        let prompt_ids = tokenizer.encode("Hi!", true);
        assert_eq!(prompt_ids.len(), 3);

        // Compare K=3 batched prefill vs sequential K=1x3 under F32 KV cache: bit-identical.
        let mut r_seq = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let mut seq_logits = Vec::new();
        for &tok in &prompt_ids {
            seq_logits.extend_from_slice(r_seq.forward_columns(&mut model, &[tok])?);
        }
        let mut r_batch = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let batch_logits = r_batch
            .forward_all_column_logits(&mut model, &prompt_ids)?
            .to_vec();
        for (i, (&a, &b)) in seq_logits.iter().zip(batch_logits.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "K=3 vs K=1 logit mismatch at {i}");
        }

        // Exercise zero-copy MTP draft step on real GGUF weights.
        let next_tok = argmax_token(&batch_logits[2 * vocab..3 * vocab])?;
        let mtp_logits = r_batch
            .forward_mtp_draft_from_trunk_col(&mut model, next_tok, 2, 2)?
            .to_vec();
        let draft_tok = argmax_token(&mtp_logits)?;
        assert!((draft_tok as usize) < vocab);

        // Exercise F16 and Q8_0 KV caches end-to-end on the same mixed-quant GGUF.
        for prec in [KvPrecision::F16, KvPrecision::Q8_0] {
            let mut r = Qwen35Runner::new_boxed(cfg.clone(), 32, prec)?;
            let logits = r.forward_columns(&mut model, &prompt_ids)?;
            let tok = argmax_token(logits)?;
            assert!((tok as usize) < vocab);
        }

        // Exercise FPGA FFN row-splitting (simulated) on the exact same GGUF: bit-identical logits!
        let fpga_cfg = FpgaSplitConfig::simulated(0.25)?;
        let mut gguf_fpga = GgufFile::open(&gguf_path)?;
        let mut fpga_model = GgufCpuModel::from_gguf(&mut gguf_fpga, 4, 0, None, Some(&fpga_cfg))?;
        assert!(fpga_model.fpga_split_matrices() > 0);
        assert!(fpga_model.fpga_ddr4_used_bytes() > 0);
        let mut r_fpga = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let fpga_logits = r_fpga
            .forward_all_column_logits(&mut fpga_model, &prompt_ids)?
            .to_vec();
        assert!(fpga_model.fpga_jobs() > 0);
        for (i, (&a, &b)) in batch_logits.iter().zip(fpga_logits.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "FPGA-split K=3 GGUF logit mismatch at {i}: cpu={a} vs fpga={b}"
            );
        }

        // Also exercise the zero-copy K=1 FPGA-split path sequentially against CPU-only K=1.
        let mut r_fpga_k1 = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let mut fpga_k1_logits = Vec::new();
        for &tok in &prompt_ids {
            fpga_k1_logits.extend_from_slice(r_fpga_k1.forward_columns(&mut fpga_model, &[tok])?);
        }
        for (i, (&a, &b)) in seq_logits.iter().zip(fpga_k1_logits.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "FPGA-split K=1 GGUF logit mismatch at {i}: cpu={a} vs fpga={b}"
            );
        }

        // `max_k = 2`: a K=3 chunk is wider than one job, so it runs as one tiled batch of two
        // jobs per split matrix (tile width 2), bit-identical to the host.
        let tiles_cfg = FpgaSplitConfig::simulated(0.25)?.with_max_k(2)?;
        let mut gguf_tiles = GgufFile::open(&gguf_path)?;
        let mut tiles_model =
            GgufCpuModel::from_gguf(&mut gguf_tiles, 4, 0, None, Some(&tiles_cfg))?;
        assert_eq!(tiles_model.fpga_prefill_tiles(), Some(true));
        let mut r_tiles = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let tiles_logits = r_tiles
            .forward_all_column_logits(&mut tiles_model, &prompt_ids)?
            .to_vec();
        let split_matrices = tiles_model.fpga_split_matrices() as u64;
        assert_eq!(tiles_model.fpga_tiled_calls(), split_matrices);
        assert_eq!(tiles_model.fpga_jobs(), 2 * split_matrices);
        assert_eq!(tiles_model.fpga_faults(), 0);
        assert_eq!(tiles_logits.len(), batch_logits.len());
        for (i, (&a, &b)) in batch_logits.iter().zip(tiles_logits.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "FPGA tiled K=3 logit mismatch at {i}: cpu={a} vs tiles={b}"
            );
        }

        // `--no-fpga-prefill`: the same K=3 chunk runs 100% on the CPU (zero FPGA jobs) and
        // stays bit-identical, while K=1 decode still uses the async FPGA.
        let bypass_cfg = FpgaSplitConfig::simulated(0.25)?
            .with_max_k(2)?
            .with_prefill_tiles(false);
        let mut gguf_bypass = GgufFile::open(&gguf_path)?;
        let mut bypass_model =
            GgufCpuModel::from_gguf(&mut gguf_bypass, 4, 0, None, Some(&bypass_cfg))?;
        assert_eq!(bypass_model.fpga_prefill_tiles(), Some(false));
        let mut r_bypass = Qwen35Runner::new_boxed(cfg, 32, KvPrecision::F32)?;
        let bypass_logits = r_bypass
            .forward_all_column_logits(&mut bypass_model, &prompt_ids)?
            .to_vec();
        assert_eq!(
            bypass_model.fpga_jobs(),
            0,
            "K=3 batch should leave the FPGA idle with prefill tiles off"
        );
        for (i, (&a, &b)) in batch_logits.iter().zip(bypass_logits.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "FPGA bypass K=3 logit mismatch at {i}: cpu={a} vs bypass={b}"
            );
        }
        let _ = r_bypass.forward_columns(&mut bypass_model, &[prompt_ids[0]])?;
        assert!(
            bypass_model.fpga_jobs() > 0,
            "K=1 decode should still use async FPGA with prefill tiles off"
        );

        // Exercise full runnable model bundle packing & parallel loading (lossless + CPTC FFN).
        let lossless_dir = dir.path().join("bundle_lossless");
        let mut gguf_pack = GgufFile::open(&gguf_path)?;
        let _manifest = fwe_formats::model_bundle::pack_qwen35_model_bundle(
            &mut gguf_pack,
            &tokenizer,
            "MiniQwen",
            &lossless_dir,
            false,
            4,
        )?;
        // Repacking into an existing bundle directory must fail before modifying any files.
        assert!(matches!(
            fwe_formats::model_bundle::pack_qwen35_model_bundle(
                &mut gguf_pack,
                &tokenizer,
                "MiniQwen",
                &lossless_dir,
                true,
                4,
            ),
            Err(fwe_formats::model_bundle::ModelBundleError::OutputAlreadyExists(_))
        ));
        // Pre-existing staging file (`weights.bin.tmp`) must also be rejected untouched.
        let blocked_dir = dir.path().join("bundle_blocked_tmp");
        std::fs::create_dir_all(&blocked_dir)?;
        let stray_tmp = blocked_dir.join("weights.bin.tmp");
        std::fs::write(&stray_tmp, b"sentinel")?;
        assert!(matches!(
            fwe_formats::model_bundle::pack_qwen35_model_bundle(
                &mut gguf_pack,
                &tokenizer,
                "MiniQwen",
                &blocked_dir,
                false,
                4,
            ),
            Err(fwe_formats::model_bundle::ModelBundleError::OutputAlreadyExists(_))
        ));
        assert_eq!(std::fs::read(&stray_tmp)?, b"sentinel");
        let reader = ModelBundleReader::open(&lossless_dir)?;
        let bundle_tok = reader.load_tokenizer()?;
        assert_eq!(bundle_tok.encode("Hi!", true), prompt_ids);
        let mut bundle_model = GgufCpuModel::from_model_bundle(&reader, 4, 0, None, None)?;
        let mut r_bundle =
            Qwen35Runner::new_boxed(bundle_model.config().clone(), 32, KvPrecision::F32)?;
        let bundle_logits = r_bundle
            .forward_all_column_logits(&mut bundle_model, &prompt_ids)?
            .to_vec();
        for (i, (&a, &b)) in batch_logits.iter().zip(bundle_logits.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "lossless model bundle K=3 logit mismatch at {i}: gguf={a} vs bundle={b}"
            );
        }

        // Pack with `--cptc-ffn` (2-bit CPTC 8-state trellis FFN compression) and verify end-to-end
        // execution is bit-identical across K=3 vs K=1 and uses strictly less weight memory.
        let cptc_dir = dir.path().join("bundle_cptc");
        let mut gguf_cptc = GgufFile::open(&gguf_path)?;
        let _cptc_manifest = fwe_formats::model_bundle::pack_qwen35_model_bundle(
            &mut gguf_cptc,
            &tokenizer,
            "MiniQwen-CPTC",
            &cptc_dir,
            true,
            4,
        )?;
        let cptc_reader = ModelBundleReader::open(&cptc_dir)?;
        let mut cptc_model = GgufCpuModel::from_model_bundle(&cptc_reader, 4, 0, None, None)?;
        assert!(
            cptc_model.resident_weight_bytes() < bundle_model.resident_weight_bytes(),
            "CPTC FFN bundle should use less weight memory than IQ4_XS bundle"
        );
        let mut r_cptc_k1 =
            Qwen35Runner::new_boxed(cptc_model.config().clone(), 32, KvPrecision::F32)?;
        let mut cptc_seq = Vec::new();
        for &tok_id in &prompt_ids {
            cptc_seq.extend_from_slice(r_cptc_k1.forward_columns(&mut cptc_model, &[tok_id])?);
        }
        let mut r_cptc_k3 =
            Qwen35Runner::new_boxed(cptc_model.config().clone(), 32, KvPrecision::F32)?;
        let cptc_batch = r_cptc_k3
            .forward_all_column_logits(&mut cptc_model, &prompt_ids)?
            .to_vec();
        for (i, (&a, &b)) in cptc_seq.iter().zip(cptc_batch.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "CPTC bundle K=3 vs K=1 logit mismatch at {i}: k1={a} vs k3={b}"
            );
        }
        Ok(())
    }

    #[test]
    fn compute_placement_reports_where_the_matrices_compute()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let gguf_path = dir.path().join("placement_tiny.gguf");
        write_tiny_qwen35_gguf(&gguf_path)?;

        // Budget 0 and no FPGA: every matrix stays on the host CPU.
        let mut gguf = GgufFile::open(&gguf_path)?;
        let cpu_model = GgufCpuModel::from_gguf(&mut gguf, 4, 0, None, None)?;
        assert!(matches!(
            cpu_model.compute_placement(),
            ComputePlacement::SingleCpu
        ));

        // A simulated FPGA row split makes the compute span CPU and FPGA.
        let fpga_cfg = FpgaSplitConfig::simulated(0.25)?;
        let mut gguf_fpga = GgufFile::open(&gguf_path)?;
        let fpga_model = GgufCpuModel::from_gguf(&mut gguf_fpga, 4, 0, None, Some(&fpga_cfg))?;
        assert!(fpga_model.fpga_split_matrices() > 0);
        assert!(matches!(
            fpga_model.compute_placement(),
            ComputePlacement::Split
        ));
        Ok(())
    }
    /// `out_dim` rows of `in_dim / QK_K` distinct IQ4_XS blocks.
    fn synthetic_iq4xs_blocks(in_dim: usize, out_dim: usize) -> Vec<Iq4XsBlock> {
        (0..out_dim * (in_dim / QK_K))
            .map(|i| {
                let mut qs = [0u8; 128];
                for (j, q) in qs.iter_mut().enumerate() {
                    *q = ((i * 7 + j * 13) & 0xff) as u8;
                }
                Iq4XsBlock::from_parts(0x3000, (i & 0xffff) as u16, [i as u8, 3, 5, 7], qs)
            })
            .collect()
    }

    /// `k` columns of `in_dim` activations, every column different.
    fn synthetic_columns(k: usize, in_dim: usize) -> Vec<f32> {
        (0..k * in_dim)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.02)
            .collect()
    }

    /// Every row of `k` columns on the host: the reference the split paths must match bit for bit.
    fn host_reference(
        cpu: &mut CpuBackend,
        blocks: &[Iq4XsBlock],
        in_dim: usize,
        out_dim: usize,
        k: usize,
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let host = Iq4XsProjection::place(blocks.to_vec(), in_dim, out_dim, None)?;
        assert_eq!(host.fpga_rows(), 0);
        let input = synthetic_columns(k, in_dim);
        let mut q8k = vec![Q8KBlock::zero(); k * (in_dim / QK_K)];
        let mut scratch = vec![0.0_f32; k * out_dim];
        let mut want = vec![0.0_f32; k * out_dim];
        let mut spans = CallSpans::default();
        let mut counters = FpgaCounters::default();
        host.execute(
            cpu,
            None,
            &mut counters,
            Some(&mut spans),
            &mut q8k,
            &mut scratch,
            ColumnBatch::new(k)?,
            &input,
            &mut want,
        )?;
        assert!(!spans.fpga);
        assert_eq!(counters.stats.jobs, 0);
        Ok(want)
    }

    fn assert_bit_exact(want: &[f32], got: &[f32], what: &str) {
        assert_eq!(want.len(), got.len(), "{what}: length");
        for (i, (a, b)) in want.iter().zip(got).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{what}: mismatch at {i}: {a} vs {b}"
            );
        }
    }

    const SPLIT_QUARTER: FpgaRowSplit = FpgaRowSplit {
        share: 0.25,
        max_k: 4,
        prefill_tiles: true,
    };

    #[test]
    fn column_tiles_cover_k_in_order_with_at_most_tile_columns() {
        let tiles = |k: usize| column_tiles(k, 4).collect::<Vec<_>>();
        assert_eq!(tiles(1), vec![(0, 1)]);
        assert_eq!(tiles(4), vec![(0, 4)]);
        assert_eq!(tiles(5), vec![(0, 4), (4, 1)]);
        assert_eq!(tiles(32), (0..8).map(|t| (4 * t, 4)).collect::<Vec<_>>());
        let t37 = tiles(37);
        assert_eq!(t37.len(), 10);
        assert_eq!(t37[9], (36, 1));
        for k in [1, 4, 5, 32, 37] {
            let mut next = 0;
            for (start, cols) in tiles(k) {
                assert_eq!(start, next, "k={k}: tiles are contiguous and in order");
                assert!((1..=4).contains(&cols), "k={k}: tile width {cols}");
                next += cols;
            }
            assert_eq!(next, k, "k={k}: tiles cover every column once");
        }
        assert_eq!(column_tiles(0, 4).count(), 0);
        // A zero tile width degrades to one column per tile instead of panicking.
        assert_eq!(
            column_tiles(3, 0).collect::<Vec<_>>(),
            vec![(0, 1), (1, 1), (2, 1)]
        );
    }

    #[test]
    fn tiled_prefill_matches_the_host_bit_for_bit_in_one_batch_per_matrix()
    -> Result<(), Box<dyn std::error::Error>> {
        let (in_dim, out_dim) = (2 * QK_K, 64usize);
        let sb = in_dim / QK_K;
        let blocks = synthetic_iq4xs_blocks(in_dim, out_dim);
        let mut cpu = CpuBackend::host_ddr5_profile_with_threads(1, 2)?;
        let profile = FpgaBoardProfile::kintex_ku5p(false)?;
        let mut fpga = FpgaBackend::new_simulated_async(profile, out_dim, 4, None)?;
        let split = Iq4XsProjection::place(
            blocks.clone(),
            in_dim,
            out_dim,
            Some((&mut fpga, SPLIT_QUARTER)),
        )?;
        let rows = split.fpga_rows();
        assert!(rows > 0 && rows < out_dim);

        // k = 4 is the single-job decode path; 5 and 32 are tiled (2 and 8 jobs, one batch).
        for (k, jobs, tiled) in [(4usize, 1u64, 0u64), (5, 2, 1), (32, 8, 1)] {
            let want = host_reference(&mut cpu, &blocks, in_dim, out_dim, k)?;
            let input = synthetic_columns(k, in_dim);
            let mut q8k = vec![Q8KBlock::zero(); k * sb];
            let mut scratch = vec![0.0_f32; k * out_dim];
            let mut got = vec![0.0_f32; k * out_dim];
            let mut spans = CallSpans::default();
            let mut counters = FpgaCounters::default();
            split.execute(
                &mut cpu,
                Some(&mut fpga),
                &mut counters,
                Some(&mut spans),
                &mut q8k,
                &mut scratch,
                ColumnBatch::new(k)?,
                &input,
                &mut got,
            )?;
            assert!(spans.fpga, "k={k}");
            assert_eq!(counters.stats.jobs, jobs, "k={k}: engine jobs");
            assert_eq!(counters.tiled_calls, tiled, "k={k}: tiled calls");
            assert_eq!(counters.faults, 0, "k={k}: faults");
            assert_eq!(
                counters.stats.rows_written,
                (rows * k) as u64,
                "k={k}: results"
            );
            assert_bit_exact(&want, &got, &format!("k={k} split vs host"));
        }
        Ok(())
    }

    #[test]
    fn tiled_results_scatter_into_their_own_columns() -> Result<(), Box<dyn std::error::Error>> {
        // Tile width 2 over k = 5: tiles (0,2) (2,2) (4,1). Each column's FPGA rows must land in
        // that column, which the host reference pins down because every column differs.
        let (in_dim, out_dim, k) = (QK_K, 32usize, 5usize);
        let sb = in_dim / QK_K;
        let blocks = synthetic_iq4xs_blocks(in_dim, out_dim);
        let mut cpu = CpuBackend::host_ddr5_profile_with_threads(1, 2)?;
        let want = host_reference(&mut cpu, &blocks, in_dim, out_dim, k)?;
        let profile = FpgaBoardProfile::kintex_ku5p(false)?;
        let mut fpga = FpgaBackend::new_simulated_async(profile, out_dim, 4, None)?;
        let split = Iq4XsProjection::place(
            blocks,
            in_dim,
            out_dim,
            Some((
                &mut fpga,
                FpgaRowSplit {
                    max_k: 2,
                    ..SPLIT_QUARTER
                },
            )),
        )?;
        let rows = split.fpga_rows();
        let input = synthetic_columns(k, in_dim);
        let mut q8k = vec![Q8KBlock::zero(); k * sb];
        let mut scratch = vec![0.0_f32; k * out_dim];
        // Poison the output so an unwritten result would show.
        let mut got = vec![f32::NAN; k * out_dim];
        let mut counters = FpgaCounters::default();
        split.execute(
            &mut cpu,
            Some(&mut fpga),
            &mut counters,
            None,
            &mut q8k,
            &mut scratch,
            ColumnBatch::new(k)?,
            &input,
            &mut got,
        )?;
        assert_eq!(counters.stats.jobs, 3);
        assert_eq!(counters.tiled_calls, 1);
        assert_bit_exact(&want, &got, "k=5 tile width 2");
        // The column-swapped reference differs, so the comparison above is not vacuous.
        let mut swapped = want.clone();
        swapped[..out_dim].copy_from_slice(&want[out_dim..2 * out_dim]);
        assert!(
            swapped[..rows]
                .iter()
                .zip(&got[..rows])
                .any(|(a, b)| a.to_bits() != b.to_bits())
        );
        Ok(())
    }

    #[test]
    fn card_fault_falls_back_to_the_host_rows_and_latches_bypass_for_later_calls()
    -> Result<(), Box<dyn std::error::Error>> {
        let (in_dim, out_dim) = (2 * QK_K, 64usize);
        let sb = in_dim / QK_K;
        let blocks = synthetic_iq4xs_blocks(in_dim, out_dim);
        let mut cpu = CpuBackend::host_ddr5_profile_with_threads(1, 2)?;
        let profile = FpgaBoardProfile::kintex_ku5p(false)?;
        let mut placed_on = FpgaBackend::new_simulated_async(profile.clone(), out_dim, 4, None)?;
        let split = Iq4XsProjection::place(
            blocks.clone(),
            in_dim,
            out_dim,
            Some((&mut placed_on, SPLIT_QUARTER)),
        )?;
        // A card that never saw the upload: every job it is given faults, in both the
        // single-job (k = 1 in place, k = 2 through scratch) and the tiled (k = 5) path.
        let mut faulty = FpgaBackend::new_simulated_async(profile.clone(), out_dim, 4, None)?;
        for k in [1usize, 2, 5] {
            let want = host_reference(&mut cpu, &blocks, in_dim, out_dim, k)?;
            let input = synthetic_columns(k, in_dim);
            let mut q8k = vec![Q8KBlock::zero(); k * sb];
            let mut scratch = vec![0.0_f32; k * out_dim];
            let mut got = vec![f32::NAN; k * out_dim];
            let mut spans = CallSpans::default();
            let mut counters = FpgaCounters::default();
            split.execute(
                &mut cpu,
                Some(&mut faulty),
                &mut counters,
                Some(&mut spans),
                &mut q8k,
                &mut scratch,
                ColumnBatch::new(k)?,
                &input,
                &mut got,
            )?;
            assert!(
                spans.fpga,
                "k={k}: the card was attempted on the first call"
            );
            assert!(counters.faulted, "k={k}: first fault latches bypass");
            assert_eq!(counters.faults, 1, "k={k}: one fault counted");
            assert_eq!(counters.stats.jobs, 0, "k={k}: no job completed");
            assert_eq!(
                counters.tiled_calls, 0,
                "k={k}: faulted batch did not complete"
            );
            assert_bit_exact(&want, &got, &format!("k={k} fault fallback vs host"));

            // Calling again with the same `FpgaCounters` never reaches the card — neither on
            // the faulty backend (would increment `faults`) nor on `placed_on` (would run jobs).
            let mut got_second = vec![f32::NAN; k * out_dim];
            let mut spans_second = CallSpans::default();
            split.execute(
                &mut cpu,
                Some(&mut faulty),
                &mut counters,
                Some(&mut spans_second),
                &mut q8k,
                &mut scratch,
                ColumnBatch::new(k)?,
                &input,
                &mut got_second,
            )?;
            assert!(
                !spans_second.fpga,
                "k={k}: second call bypassed the faulty card"
            );
            assert_eq!(counters.faults, 1, "k={k}: no second fault");
            assert_eq!(counters.stats.jobs, 0, "k={k}: no jobs issued");
            assert_bit_exact(&want, &got_second, &format!("k={k} second call on faulty"));

            let mut got_healthy_bypassed = vec![f32::NAN; k * out_dim];
            let mut spans_third = CallSpans::default();
            split.execute(
                &mut cpu,
                Some(&mut placed_on),
                &mut counters,
                Some(&mut spans_third),
                &mut q8k,
                &mut scratch,
                ColumnBatch::new(k)?,
                &input,
                &mut got_healthy_bypassed,
            )?;
            assert!(
                !spans_third.fpga,
                "k={k}: latched bypass never submits even to a live uploaded card"
            );
            assert_eq!(counters.stats.jobs, 0, "k={k}: placed_on stayed untouched");
            assert_eq!(counters.faults, 1);
            assert_bit_exact(
                &want,
                &got_healthy_bypassed,
                &format!("k={k} latched bypass vs host"),
            );
        }

        // With fresh counters, the healthy card still works afterwards.
        let k = 5;
        let want = host_reference(&mut cpu, &blocks, in_dim, out_dim, k)?;
        let input = synthetic_columns(k, in_dim);
        let mut q8k = vec![Q8KBlock::zero(); k * sb];
        let mut scratch = vec![0.0_f32; k * out_dim];
        let mut got = vec![0.0_f32; k * out_dim];
        let mut counters = FpgaCounters::default();
        split.execute(
            &mut cpu,
            Some(&mut placed_on),
            &mut counters,
            None,
            &mut q8k,
            &mut scratch,
            ColumnBatch::new(k)?,
            &input,
            &mut got,
        )?;
        assert!(!counters.faulted);
        assert_eq!((counters.faults, counters.stats.jobs), (0, 2));
        assert_bit_exact(&want, &got, "healthy card with fresh counters");

        // End-to-end model check: across 12 split FFN matrices and two forward calls (prefill +
        // decode), a wedged card faults once on matrix 0 and every later matrix/token bypasses it.
        let dir = tempfile::tempdir()?;
        let gguf_path = dir.path().join("tiny_fault_latch.gguf");
        write_tiny_qwen35_gguf(&gguf_path)?;
        let mut gguf_cpu = GgufFile::open(&gguf_path)?;
        let tok = BpeTokenizer::from_gguf(&mut gguf_cpu)?;
        let prompt_ids = tok.encode("Hi!", true);
        let mut cpu_model = GgufCpuModel::from_gguf(&mut gguf_cpu, 2, 0, None, None)?;
        let cfg = cpu_model.config().clone();
        let mut r_cpu = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let want_prefill = r_cpu
            .forward_all_column_logits(&mut cpu_model, &prompt_ids)?
            .to_vec();
        let want_decode = r_cpu
            .forward_columns(&mut cpu_model, &[prompt_ids[0]])?
            .to_vec();

        let fpga_cfg = FpgaSplitConfig::simulated(0.25)?.with_max_k(2)?;
        let mut gguf_fpga = GgufFile::open(&gguf_path)?;
        let mut fpga_model = GgufCpuModel::from_gguf(&mut gguf_fpga, 2, 0, None, Some(&fpga_cfg))?;
        let n_split = fpga_model.fpga_split_matrices();
        assert!(n_split >= 4);
        // Swap in a fresh device that lacks the uploaded slices so any submission faults.
        fpga_model.fpga = Some(FpgaBackend::new_simulated_async(profile, 512, 4, None)?);
        fpga_model.set_profile_enabled(true);
        let mut r_fpga = Qwen35Runner::new_boxed(cfg, 32, KvPrecision::F32)?;
        let got_prefill = r_fpga
            .forward_all_column_logits(&mut fpga_model, &prompt_ids)?
            .to_vec();
        assert!(fpga_model.fpga_faulted());
        assert_eq!(
            fpga_model.fpga_faults(),
            1,
            "only the first matrix reached the card"
        );
        assert_eq!(fpga_model.fpga_jobs(), 0);
        assert_eq!(fpga_model.profile().fpga_split_calls, 1);
        assert_bit_exact(
            &want_prefill,
            &got_prefill,
            "model prefill after first fault",
        );

        let got_decode = r_fpga
            .forward_columns(&mut fpga_model, &[prompt_ids[0]])?
            .to_vec();
        assert_eq!(
            fpga_model.fpga_faults(),
            1,
            "second forward call never reached the faulted card"
        );
        assert_eq!(fpga_model.profile().fpga_split_calls, 1);
        assert_bit_exact(
            &want_decode,
            &got_decode,
            "model decode bypassed after fault",
        );
        Ok(())
    }

    #[test]
    fn prefill_tiles_off_keeps_the_card_idle_for_wide_chunks()
    -> Result<(), Box<dyn std::error::Error>> {
        let (in_dim, out_dim) = (QK_K, 32usize);
        let sb = in_dim / QK_K;
        let blocks = synthetic_iq4xs_blocks(in_dim, out_dim);
        let mut cpu = CpuBackend::host_ddr5_profile_with_threads(1, 2)?;
        let profile = FpgaBoardProfile::kintex_ku5p(false)?;
        let mut fpga = FpgaBackend::new_simulated_async(profile, out_dim, 4, None)?;
        let split = Iq4XsProjection::place(
            blocks.clone(),
            in_dim,
            out_dim,
            Some((
                &mut fpga,
                FpgaRowSplit {
                    prefill_tiles: false,
                    ..SPLIT_QUARTER
                },
            )),
        )?;
        for (k, on_card) in [(5usize, false), (2, true)] {
            let want = host_reference(&mut cpu, &blocks, in_dim, out_dim, k)?;
            let input = synthetic_columns(k, in_dim);
            let mut q8k = vec![Q8KBlock::zero(); k * sb];
            let mut scratch = vec![0.0_f32; k * out_dim];
            let mut got = vec![0.0_f32; k * out_dim];
            let mut spans = CallSpans::default();
            let mut counters = FpgaCounters::default();
            split.execute(
                &mut cpu,
                Some(&mut fpga),
                &mut counters,
                Some(&mut spans),
                &mut q8k,
                &mut scratch,
                ColumnBatch::new(k)?,
                &input,
                &mut got,
            )?;
            assert_eq!(spans.fpga, on_card, "k={k}");
            assert_eq!(counters.stats.jobs, u64::from(on_card), "k={k}");
            assert_eq!(counters.tiled_calls, 0, "k={k}");
            assert_bit_exact(&want, &got, &format!("k={k} prefill tiles off"));
        }
        Ok(())
    }

    #[test]
    fn no_fpga_prefill_flag_requires_a_device() -> Result<(), Box<dyn std::error::Error>> {
        assert!(matches!(
            FpgaSplitConfig::from_cli_args(None, None, None, None, false, false),
            Err(GgufModelError::FpgaOptionsRequireDevice)
        ));
        assert!(matches!(
            FpgaSplitConfig::from_cli_args(None, None, None, None, true, true),
            Err(GgufModelError::FpgaOptionsRequireDevice)
        ));
        assert!(matches!(
            FpgaSplitConfig::from_cli_args(
                Some("/dev/xdma0".to_owned()),
                Some(0.1),
                None,
                None,
                true,
                true,
            ),
            Err(GgufModelError::FpgaSramOnlyConflictsWithShare)
        ));
        let sram_cfg = FpgaSplitConfig::from_cli_args(
            Some("/dev/xdma0".to_owned()),
            None,
            Some(16),
            Some(4),
            true,
            true,
        )?
        .ok_or("sram config expected")?;
        assert!(sram_cfg.sram_only());
        assert_eq!(sram_cfg.pin_cpu(), Some(16));
        assert_eq!(sram_cfg.max_k(), 4);
        assert!(FpgaSplitConfig::from_cli_args(None, None, None, None, true, false)?.is_none());
        let cfg = FpgaSplitConfig::from_cli_args(
            Some("/dev/xdma0".to_owned()),
            Some(0.12),
            None,
            Some(2),
            false,
            false,
        )?
        .ok_or("device given, config expected")?;
        assert!(!cfg.prefill_tiles());
        assert_eq!(
            cfg.row_split(DEFAULT_FPGA_SHARE),
            FpgaRowSplit {
                share: 0.12,
                max_k: 2,
                prefill_tiles: false,
            }
        );
        let default_cfg = FpgaSplitConfig::xdma("/dev/xdma0", None)?;
        assert!(default_cfg.prefill_tiles());
        assert_eq!(
            default_cfg.row_split(DEFAULT_FPGA_SHARE).share,
            DEFAULT_FPGA_SHARE
        );
        Ok(())
    }

    #[test]
    fn iq4_xs_projection_split_and_fpga_only_match_the_host_rows()
    -> Result<(), Box<dyn std::error::Error>> {
        let (in_dim, out_dim, k) = (2 * QK_K, 64usize, 2usize);
        let sb = in_dim / QK_K;
        let blocks = synthetic_iq4xs_blocks(in_dim, out_dim);
        let input = synthetic_columns(k, in_dim);
        let cols = ColumnBatch::new(k)?;
        let mut cpu = CpuBackend::host_ddr5_profile_with_threads(1, 2)?;
        let mut q8k = vec![Q8KBlock::zero(); k * sb];
        let mut scratch = vec![0.0_f32; k * out_dim];

        let host = Iq4XsProjection::place(blocks.clone(), in_dim, out_dim, None)?;
        let want = host_reference(&mut cpu, &blocks, in_dim, out_dim, k)?;
        let mut spans = CallSpans::default();

        let profile = FpgaBoardProfile::kintex_ku5p(false)?;
        let mut fpga = FpgaBackend::new_simulated_async(profile, out_dim, 4, None)?;
        let split =
            Iq4XsProjection::place(blocks, in_dim, out_dim, Some((&mut fpga, SPLIT_QUARTER)))?;
        let rows = split.fpga_rows();
        assert!(rows > 0 && rows < out_dim);

        let mut got = vec![0.0_f32; k * out_dim];
        let mut counters = FpgaCounters::default();
        split.execute(
            &mut cpu,
            Some(&mut fpga),
            &mut counters,
            Some(&mut spans),
            &mut q8k,
            &mut scratch,
            cols,
            &input,
            &mut got,
        )?;
        assert!(spans.fpga);
        assert!(
            want.iter()
                .zip(&got)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );

        let mut fpga_out = vec![0.0_f32; k * rows];
        split.execute_fpga_only(
            &mut cpu,
            &mut fpga,
            Some(&mut spans),
            &mut q8k,
            cols,
            &input,
            &mut fpga_out,
        )?;
        assert!(spans.fpga);
        for c in 0..k {
            for r in 0..rows {
                assert_eq!(
                    fpga_out[c * rows + r].to_bits(),
                    want[c * out_dim + r].to_bits()
                );
            }
        }
        assert!(
            host.execute_fpga_only(
                &mut cpu,
                &mut fpga,
                None,
                &mut q8k,
                cols,
                &input,
                &mut fpga_out
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn tiled_prefill_narrows_tile_width_when_slice_rows_exceed_four_column_result_slot()
    -> Result<(), Box<dyn std::error::Error>> {
        // 20,888 FPGA rows fit the 256 KiB per-job result slot up to K = 3 (250,656 B), not K = 4
        // (334,208 B). Both the single-job path (k = 4) and the tiled queue path (k = 5, 10) must
        // narrow jobs to 3 columns rather than rejecting the batch as a card fault.
        let (in_dim, out_dim) = (QK_K, 24_576usize);
        let sb = in_dim / QK_K;
        let blocks = synthetic_iq4xs_blocks(in_dim, out_dim);
        let mut cpu = CpuBackend::host_ddr5_profile_with_threads(1, 2)?;
        let profile = FpgaBoardProfile::kintex_ku5p(false)?;
        let mut fpga = FpgaBackend::new_simulated_async(profile, out_dim, 4, None)?;
        let split = Iq4XsProjection::place(
            blocks.clone(),
            in_dim,
            out_dim,
            Some((
                &mut fpga,
                FpgaRowSplit {
                    share: 0.85,
                    max_k: 4,
                    prefill_tiles: true,
                },
            )),
        )?;
        let rows = split.fpga_rows();
        assert_eq!(rows, 20_888);
        assert_eq!(chunk_columns(4, rows)?, 3);

        for (k, jobs, tiled) in [(4usize, 2u64, 0u64), (5, 2, 1), (10, 4, 1)] {
            let want = host_reference(&mut cpu, &blocks, in_dim, out_dim, k)?;
            let input = synthetic_columns(k, in_dim);
            let mut q8k = vec![Q8KBlock::zero(); k * sb];
            let mut scratch = vec![0.0_f32; k * out_dim];
            let mut got = vec![f32::NAN; k * out_dim];
            let mut counters = FpgaCounters::default();
            split.execute(
                &mut cpu,
                Some(&mut fpga),
                &mut counters,
                None,
                &mut q8k,
                &mut scratch,
                ColumnBatch::new(k)?,
                &input,
                &mut got,
            )?;
            assert_eq!(counters.faults, 0, "k={k}: zero faults");
            assert_eq!(counters.stats.jobs, jobs, "k={k}: narrowed to 3-col jobs");
            assert_eq!(counters.tiled_calls, tiled, "k={k}: tiled calls");
            assert_bit_exact(&want, &got, &format!("k={k} large-row split vs host"));
        }
        Ok(())
    }

    #[test]
    fn bitstream_without_queue_disables_prefill_tiles_at_load_and_reports_off()
    -> Result<(), Box<dyn std::error::Error>> {
        // 1. Direct projection placement against a queue-less bitstream forces `prefill_tiles`
        //    off even when requested, so wide calls run on the CPU with zero faults while narrow
        //    calls still use the single-job CSR path.
        let (in_dim, out_dim) = (QK_K, 32usize);
        let sb = in_dim / QK_K;
        let blocks = synthetic_iq4xs_blocks(in_dim, out_dim);
        let mut cpu = CpuBackend::host_ddr5_profile_with_threads(1, 2)?;
        let profile = FpgaBoardProfile::kintex_ku5p(false)?;
        let mut fpga = FpgaBackend::new_simulated_async_without_queue(profile, out_dim, 4, None)?;
        assert_eq!(fpga.queue_depth(), None);
        let split = Iq4XsProjection::place(
            blocks.clone(),
            in_dim,
            out_dim,
            Some((
                &mut fpga,
                FpgaRowSplit {
                    max_k: 2,
                    prefill_tiles: true,
                    ..SPLIT_QUARTER
                },
            )),
        )?;
        for (k, on_card) in [(5usize, false), (2, true)] {
            let want = host_reference(&mut cpu, &blocks, in_dim, out_dim, k)?;
            let input = synthetic_columns(k, in_dim);
            let mut q8k = vec![Q8KBlock::zero(); k * sb];
            let mut scratch = vec![0.0_f32; k * out_dim];
            let mut got = vec![f32::NAN; k * out_dim];
            let mut spans = CallSpans::default();
            let mut counters = FpgaCounters::default();
            split.execute(
                &mut cpu,
                Some(&mut fpga),
                &mut counters,
                Some(&mut spans),
                &mut q8k,
                &mut scratch,
                ColumnBatch::new(k)?,
                &input,
                &mut got,
            )?;
            assert_eq!(spans.fpga, on_card, "k={k}");
            assert!(!counters.faulted, "k={k}");
            assert_eq!(counters.faults, 0, "k={k}: zero faults");
            assert_eq!(counters.tiled_calls, 0, "k={k}: zero tiled calls");
            assert_eq!(counters.stats.jobs, u64::from(on_card), "k={k}");
            assert_bit_exact(&want, &got, &format!("k={k} queue-less projection"));
        }

        // 2. Full `GgufCpuModel` load with `prefill_tiles = true` on a queue-less bitstream
        //    switches prefill tiling off at load (`fpga_prefill_tiles() == Some(false)`), runs
        //    K=3 > max_k=2 prefill on the CPU with zero faults, and still offloads K=1 decode.
        let dir = tempfile::tempdir()?;
        let gguf_path = dir.path().join("tiny_queueless.gguf");
        write_tiny_qwen35_gguf(&gguf_path)?;
        let mut gguf_cpu = GgufFile::open(&gguf_path)?;
        let tok = BpeTokenizer::from_gguf(&mut gguf_cpu)?;
        let prompt_ids = tok.encode("Hi!", true);
        assert_eq!(prompt_ids.len(), 3);
        let mut cpu_model = GgufCpuModel::from_gguf(&mut gguf_cpu, 2, 0, None, None)?;
        let cfg = cpu_model.config().clone();
        let mut r_cpu = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let want_prefill = r_cpu
            .forward_all_column_logits(&mut cpu_model, &prompt_ids)?
            .to_vec();
        let want_decode = r_cpu
            .forward_columns(&mut cpu_model, &[prompt_ids[0]])?
            .to_vec();

        let queueless_cfg = FpgaSplitConfig::simulated(0.25)?
            .with_max_k(2)?
            .without_simulated_queue();
        assert!(queueless_cfg.prefill_tiles());
        let mut gguf_fpga = GgufFile::open(&gguf_path)?;
        let mut model = GgufCpuModel::from_gguf(&mut gguf_fpga, 2, 0, None, Some(&queueless_cfg))?;
        assert_eq!(model.fpga_prefill_tiles(), Some(false));

        let mut r_fpga = Qwen35Runner::new_boxed(cfg, 32, KvPrecision::F32)?;
        let got_prefill = r_fpga
            .forward_all_column_logits(&mut model, &prompt_ids)?
            .to_vec();
        assert_eq!(model.fpga_faults(), 0);
        assert!(!model.fpga_faulted());
        assert_eq!(model.fpga_tiled_calls(), 0);
        assert_eq!(model.fpga_jobs(), 0);
        assert_bit_exact(&want_prefill, &got_prefill, "queue-less K=3 prefill");

        let got_decode = r_fpga
            .forward_columns(&mut model, &[prompt_ids[0]])?
            .to_vec();
        assert_eq!(model.fpga_faults(), 0);
        assert!(
            model.fpga_jobs() > 0,
            "K=1 decode still runs on the single-job engine"
        );
        assert_bit_exact(&want_decode, &got_decode, "queue-less K=1 decode");
        Ok(())
    }
}
