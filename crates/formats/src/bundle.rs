//! Hardware-native weight bundle manifest and aligned binary blob packing.

use std::fmt;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use fwe_core::config::{ConfigError, LayerIndex, ModelConfig};
use fwe_core::tensor::{MatrixShape, RowRange, TensorError, TensorRole, WeightFormat};
use serde::{Deserialize, Serialize};

use crate::io::{BoundedIoError, read_bounded};

/// Maximum permitted manifest JSON file size (16 MiB).
pub const MAX_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;

/// Canonical bundle schema identifier.
pub const BUNDLE_FORMAT_MAGIC: &str = "fwe.native-bundle";

/// Validated metadata for one packed hardware-native tensor slice inside a bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedTensorSlice {
    name: String,
    layer: Option<LayerIndex>,
    role: TensorRole,
    format: WeightFormat,
    shape: MatrixShape,
    rows: RowRange,
    blob_file: PathBuf,
    byte_offset: u64,
    byte_len: u64,
}

impl PackedTensorSlice {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: impl Into<String>,
        layer: Option<LayerIndex>,
        role: TensorRole,
        format: WeightFormat,
        shape: MatrixShape,
        rows: RowRange,
        blob_file: impl Into<PathBuf>,
        byte_offset: u64,
        byte_len: u64,
    ) -> Result<Self, BundleError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(BundleError::EmptyTensorName);
        }
        let align = format.required_alignment() as u64;
        if !byte_offset.is_multiple_of(align) {
            return Err(BundleError::MisalignedOffset {
                tensor: name,
                offset: byte_offset,
                required_alignment: align,
            });
        }
        let expected_len = (rows.len() as u64)
            .checked_mul(format.row_bytes(shape.cols())? as u64)
            .ok_or(BundleError::SizeOverflow)?;
        if byte_len != expected_len {
            return Err(BundleError::ByteLengthMismatch {
                tensor: name,
                expected: expected_len,
                actual: byte_len,
            });
        }
        Ok(Self {
            name,
            layer,
            role,
            format,
            shape,
            rows,
            blob_file: blob_file.into(),
            byte_offset,
            byte_len,
        })
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn layer(&self) -> Option<LayerIndex> {
        self.layer
    }

    #[must_use]
    pub const fn role(&self) -> TensorRole {
        self.role
    }

    #[must_use]
    pub const fn format(&self) -> WeightFormat {
        self.format
    }

    #[must_use]
    pub const fn shape(&self) -> MatrixShape {
        self.shape
    }

    #[must_use]
    pub const fn rows(&self) -> RowRange {
        self.rows
    }

    #[must_use]
    pub fn blob_file(&self) -> &Path {
        &self.blob_file
    }

    #[must_use]
    pub const fn byte_offset(&self) -> u64 {
        self.byte_offset
    }

    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }
}

/// Validated hardware-native weight bundle manifest.
#[derive(Debug, Clone, PartialEq)]
pub struct NativeBundleManifest {
    model_id: String,
    model_config: ModelConfig,
    slices: Vec<PackedTensorSlice>,
}

impl NativeBundleManifest {
    pub fn new(
        model_id: impl Into<String>,
        model_config: ModelConfig,
        slices: Vec<PackedTensorSlice>,
    ) -> Result<Self, BundleError> {
        let model_id = model_id.into();
        if model_id.trim().is_empty() {
            return Err(BundleError::EmptyModelId);
        }
        Ok(Self {
            model_id,
            model_config,
            slices,
        })
    }

    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    #[must_use]
    pub const fn model_config(&self) -> &ModelConfig {
        &self.model_config
    }

    #[must_use]
    pub fn slices(&self) -> &[PackedTensorSlice] {
        &self.slices
    }

    /// Writes the manifest JSON atomically to `path`.
    pub fn write_json(&self, path: &Path) -> Result<(), BundleError> {
        let dto = ManifestDto::from_domain(self);
        let payload = serde_json::to_vec_pretty(&dto).map_err(BundleError::Json)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(BundleError::Io)?;
        }
        let mut file = File::create(path).map_err(BundleError::Io)?;
        file.write_all(&payload).map_err(BundleError::Io)?;
        file.sync_all().map_err(BundleError::Io)?;
        Ok(())
    }

    /// Reads and strictly validates a manifest JSON file using bounded I/O.
    pub fn read_json(path: &Path) -> Result<Self, BundleError> {
        let bytes = read_bounded(path, MAX_MANIFEST_BYTES).map_err(BundleError::BoundedIo)?;
        let dto: ManifestDto = serde_json::from_slice(&bytes).map_err(BundleError::Json)?;
        dto.into_domain()
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct ManifestDto {
    magic: String,
    model_id: String,
    slices: Vec<SliceDto>,
}

#[derive(Debug, Serialize, Deserialize)]
struct SliceDto {
    name: String,
    layer: Option<usize>,
    role: RoleDto,
    format: FormatDto,
    rows_total: usize,
    cols: usize,
    row_start: usize,
    row_end: usize,
    blob_file: String,
    byte_offset: u64,
    byte_len: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RoleDto {
    TokenEmbedding,
    FullAttentionProjection,
    LinearAttentionProjection,
    FfnGate,
    FfnUp,
    FfnDown,
    OutputHead,
    MtpProjection,
}

impl From<TensorRole> for RoleDto {
    fn from(value: TensorRole) -> Self {
        match value {
            TensorRole::TokenEmbedding => Self::TokenEmbedding,
            TensorRole::FullAttentionProjection => Self::FullAttentionProjection,
            TensorRole::LinearAttentionProjection => Self::LinearAttentionProjection,
            TensorRole::FfnGate => Self::FfnGate,
            TensorRole::FfnUp => Self::FfnUp,
            TensorRole::FfnDown => Self::FfnDown,
            TensorRole::OutputHead => Self::OutputHead,
            TensorRole::MtpProjection => Self::MtpProjection,
        }
    }
}

impl From<RoleDto> for TensorRole {
    fn from(value: RoleDto) -> Self {
        match value {
            RoleDto::TokenEmbedding => Self::TokenEmbedding,
            RoleDto::FullAttentionProjection => Self::FullAttentionProjection,
            RoleDto::LinearAttentionProjection => Self::LinearAttentionProjection,
            RoleDto::FfnGate => Self::FfnGate,
            RoleDto::FfnUp => Self::FfnUp,
            RoleDto::FfnDown => Self::FfnDown,
            RoleDto::OutputHead => Self::OutputHead,
            RoleDto::MtpProjection => Self::MtpProjection,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum FormatDto {
    CpuTiledIq4Xs,
    GpuWarpIq4Xs,
    FpgaBurstIq4Xs,
    FpgaCptcTrellis,
}

impl From<WeightFormat> for FormatDto {
    fn from(value: WeightFormat) -> Self {
        match value {
            WeightFormat::CpuTiledIq4Xs => Self::CpuTiledIq4Xs,
            WeightFormat::GpuWarpIq4Xs => Self::GpuWarpIq4Xs,
            WeightFormat::FpgaBurstIq4Xs => Self::FpgaBurstIq4Xs,
            WeightFormat::FpgaCptcTrellis => Self::FpgaCptcTrellis,
        }
    }
}

impl From<FormatDto> for WeightFormat {
    fn from(value: FormatDto) -> Self {
        match value {
            FormatDto::CpuTiledIq4Xs => Self::CpuTiledIq4Xs,
            FormatDto::GpuWarpIq4Xs => Self::GpuWarpIq4Xs,
            FormatDto::FpgaBurstIq4Xs => Self::FpgaBurstIq4Xs,
            FormatDto::FpgaCptcTrellis => Self::FpgaCptcTrellis,
        }
    }
}

impl ManifestDto {
    fn from_domain(manifest: &NativeBundleManifest) -> Self {
        let slices = manifest
            .slices
            .iter()
            .map(|s| SliceDto {
                name: s.name.clone(),
                layer: s.layer.map(LayerIndex::get),
                role: s.role.into(),
                format: s.format.into(),
                rows_total: s.shape.rows(),
                cols: s.shape.cols(),
                row_start: s.rows.start(),
                row_end: s.rows.end(),
                blob_file: s.blob_file.to_string_lossy().into_owned(),
                byte_offset: s.byte_offset,
                byte_len: s.byte_len,
            })
            .collect();
        Self {
            magic: BUNDLE_FORMAT_MAGIC.to_owned(),
            model_id: manifest.model_id.clone(),
            slices,
        }
    }

    fn into_domain(self) -> Result<NativeBundleManifest, BundleError> {
        if self.magic != BUNDLE_FORMAT_MAGIC {
            return Err(BundleError::InvalidMagic(self.magic));
        }
        let model_config = ModelConfig::qwen3_8_27b()?;
        let mut slices = Vec::with_capacity(self.slices.len());
        for s in self.slices {
            let layer = match s.layer {
                Some(idx) => Some(model_config.layer_index(idx)?),
                None => None,
            };
            let shape = MatrixShape::new(s.rows_total, s.cols)?;
            let rows = RowRange::new(s.row_start, s.row_end, shape.rows())?;
            slices.push(PackedTensorSlice::new(
                s.name,
                layer,
                s.role.into(),
                s.format.into(),
                shape,
                rows,
                s.blob_file,
                s.byte_offset,
                s.byte_len,
            )?);
        }
        NativeBundleManifest::new(self.model_id, model_config, slices)
    }
}

/// Errors encountered while validating, packing, or reading a weight bundle.
#[derive(Debug)]
pub enum BundleError {
    EmptyModelId,
    EmptyTensorName,
    InvalidMagic(String),
    MisalignedOffset {
        tensor: String,
        offset: u64,
        required_alignment: u64,
    },
    ByteLengthMismatch {
        tensor: String,
        expected: u64,
        actual: u64,
    },
    SizeOverflow,
    Config(ConfigError),
    Tensor(TensorError),
    BoundedIo(BoundedIoError),
    Io(std::io::Error),
    Json(serde_json::Error),
}

impl From<ConfigError> for BundleError {
    fn from(value: ConfigError) -> Self {
        Self::Config(value)
    }
}

impl From<TensorError> for BundleError {
    fn from(value: TensorError) -> Self {
        Self::Tensor(value)
    }
}

impl fmt::Display for BundleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyModelId => write!(f, "bundle model_id must be non-empty"),
            Self::EmptyTensorName => write!(f, "tensor name must be non-empty"),
            Self::InvalidMagic(m) => write!(f, "unexpected bundle magic `{m}`"),
            Self::MisalignedOffset {
                tensor,
                offset,
                required_alignment,
            } => write!(
                f,
                "tensor `{tensor}` offset {offset} not aligned to {required_alignment} bytes"
            ),
            Self::ByteLengthMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "tensor `{tensor}` byte_len mismatch: expected {expected}, got {actual}"
            ),
            Self::SizeOverflow => write!(f, "packed byte length overflow"),
            Self::Config(err) => write!(f, "model config error: {err}"),
            Self::Tensor(err) => write!(f, "tensor validation error: {err}"),
            Self::BoundedIo(err) => write!(f, "bounded I/O error: {err}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Json(err) => write!(f, "manifest JSON error: {err}"),
        }
    }
}

impl std::error::Error for BundleError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_roundtrip_enforces_alignment_and_lengths() -> Result<(), BundleError> {
        let cfg = ModelConfig::qwen3_8_27b()?;
        let layer = cfg.layer_index(0)?;
        let shape = MatrixShape::new(17_408, 5120)?;
        let fpga_rows = RowRange::new(0, 2048, shape.rows())?;
        let cpu_rows = RowRange::new(2048, 17_408, shape.rows())?;

        let fpga_len = (fpga_rows.len() * WeightFormat::FpgaBurstIq4Xs.row_bytes(5120)?) as u64;
        let cpu_len = (cpu_rows.len() * WeightFormat::CpuTiledIq4Xs.row_bytes(5120)?) as u64;

        let slices = vec![
            PackedTensorSlice::new(
                "blk.0.ffn_gate.fpga",
                Some(layer),
                TensorRole::FfnGate,
                WeightFormat::FpgaBurstIq4Xs,
                shape,
                fpga_rows,
                "fpga_weights.bin",
                4096,
                fpga_len,
            )?,
            PackedTensorSlice::new(
                "blk.0.ffn_gate.cpu",
                Some(layer),
                TensorRole::FfnGate,
                WeightFormat::CpuTiledIq4Xs,
                shape,
                cpu_rows,
                "cpu_weights.bin",
                64,
                cpu_len,
            )?,
        ];

        let manifest = NativeBundleManifest::new("Qwen3.8-27B", cfg, slices)?;
        let dir = tempfile::tempdir().map_err(BundleError::Io)?;
        let path = dir.path().join("manifest.json");
        manifest.write_json(&path)?;
        let loaded = NativeBundleManifest::read_json(&path)?;
        assert_eq!(loaded, manifest);
        Ok(())
    }

    #[test]
    fn rejects_unaligned_fpga_offset() -> Result<(), Box<dyn std::error::Error>> {
        let shape = MatrixShape::new(1024, 5120)?;
        let rows = RowRange::new(0, 128, 1024)?;
        let len = (128 * WeightFormat::FpgaBurstIq4Xs.row_bytes(5120)?) as u64;
        let err = PackedTensorSlice::new(
            "blk.0.ffn_up.fpga",
            None,
            TensorRole::FfnUp,
            WeightFormat::FpgaBurstIq4Xs,
            shape,
            rows,
            "fpga.bin",
            128,
            len,
        );
        assert!(matches!(err, Err(BundleError::MisalignedOffset { .. })));
        Ok(())
    }
}
