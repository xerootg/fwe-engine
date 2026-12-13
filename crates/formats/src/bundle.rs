//! Hardware-native weight bundle manifest and aligned binary blob metadata.

use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use fwe_core::config::{
    AttentionSpec, ConfigError, LayerIndex, LayerKind, LinearAttentionSpec, ModelConfig, MtpSpec,
    RopeSpec,
};
use fwe_core::quant::{IQ4_XS_BLOCK_BYTES, Iq4XsBlock, QuantError};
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
        let blob_file = blob_file.into();
        validate_relative_blob_name(&blob_file)?;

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
            blob_file,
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

    /// Reads an IQ4_XS-backed packed slice from `bundle_dir` into validated `Iq4XsBlock`s.
    pub fn read_iq4_xs_blocks(&self, bundle_dir: &Path) -> Result<Vec<Iq4XsBlock>, BundleError> {
        match self.format {
            WeightFormat::CpuTiledIq4Xs
            | WeightFormat::GpuWarpIq4Xs
            | WeightFormat::FpgaBurstIq4Xs => {}
            WeightFormat::FpgaCptcTrellis => {
                return Err(BundleError::IncompatibleSliceFormat {
                    tensor: self.name.clone(),
                    format: self.format,
                });
            }
        }
        let path = bundle_dir.join(&self.blob_file);
        let mut file = File::open(&path).map_err(BundleError::Io)?;
        let file_len = file.metadata().map_err(BundleError::Io)?.len();
        let end = self
            .byte_offset
            .checked_add(self.byte_len)
            .ok_or(BundleError::SizeOverflow)?;
        if end > file_len {
            return Err(BundleError::BlobTooShort {
                blob: self.blob_file.clone(),
                required_end: end,
                actual_len: file_len,
            });
        }
        let mut raw = vec![0u8; self.byte_len as usize];
        file.seek(SeekFrom::Start(self.byte_offset))
            .map_err(BundleError::Io)?;
        file.read_exact(&mut raw).map_err(BundleError::Io)?;

        let (chunks, remainder) = raw.as_chunks::<IQ4_XS_BLOCK_BYTES>();
        if !remainder.is_empty() {
            return Err(BundleError::ByteLengthMismatch {
                tensor: self.name.clone(),
                expected: (chunks.len() * IQ4_XS_BLOCK_BYTES) as u64,
                actual: self.byte_len,
            });
        }
        let mut blocks = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            blocks.push(Iq4XsBlock::from_le_bytes(chunk)?);
        }
        Ok(blocks)
    }
}

fn validate_relative_blob_name(path: &Path) -> Result<(), BundleError> {
    if path.as_os_str().is_empty() || path.is_absolute() {
        return Err(BundleError::InvalidBlobPath(path.to_path_buf()));
    }
    for comp in path.components() {
        if !matches!(comp, std::path::Component::Normal(_)) {
            return Err(BundleError::InvalidBlobPath(path.to_path_buf()));
        }
    }
    Ok(())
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

    /// Writes the manifest JSON to `path` and flushes to disk.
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
    model_config: ModelConfigDto,
    slices: Vec<SliceDto>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ModelConfigDto {
    hidden_size: usize,
    intermediate_size: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    tie_word_embeddings: bool,
    eos_token_id: u32,
    layer_kinds: Vec<LayerKindDto>,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    attn_output_gate: bool,
    linear_conv_kernel_dim: usize,
    linear_num_key_heads: usize,
    linear_key_head_dim: usize,
    linear_num_value_heads: usize,
    linear_value_head_dim: usize,
    rope_theta: f64,
    rotary_dim: usize,
    rope_interleaved: bool,
    mrope_section: [usize; 3],
    mtp_num_hidden_layers: usize,
    mtp_dedicated_embeddings: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum LayerKindDto {
    LinearAttention,
    FullAttention,
}

impl From<LayerKind> for LayerKindDto {
    fn from(value: LayerKind) -> Self {
        match value {
            LayerKind::LinearAttention => Self::LinearAttention,
            LayerKind::FullAttention => Self::FullAttention,
        }
    }
}

impl From<LayerKindDto> for LayerKind {
    fn from(value: LayerKindDto) -> Self {
        match value {
            LayerKindDto::LinearAttention => Self::LinearAttention,
            LayerKindDto::FullAttention => Self::FullAttention,
        }
    }
}

impl ModelConfigDto {
    fn from_domain(cfg: &ModelConfig) -> Self {
        let attn = cfg.attention();
        let lin = cfg.linear_attention();
        let rope = cfg.rope();
        let mtp = cfg.mtp();
        Self {
            hidden_size: cfg.hidden_size(),
            intermediate_size: cfg.intermediate_size(),
            vocab_size: cfg.vocab_size(),
            max_position_embeddings: cfg.max_position_embeddings(),
            rms_norm_eps: cfg.rms_norm_eps(),
            tie_word_embeddings: cfg.tie_word_embeddings(),
            eos_token_id: cfg.eos_token_id(),
            layer_kinds: cfg.layer_kinds().iter().copied().map(Into::into).collect(),
            num_attention_heads: attn.num_attention_heads(),
            num_key_value_heads: attn.num_key_value_heads(),
            head_dim: attn.head_dim(),
            attn_output_gate: attn.output_gate(),
            linear_conv_kernel_dim: lin.conv_kernel_dim(),
            linear_num_key_heads: lin.num_key_heads(),
            linear_key_head_dim: lin.key_head_dim(),
            linear_num_value_heads: lin.num_value_heads(),
            linear_value_head_dim: lin.value_head_dim(),
            rope_theta: rope.theta(),
            rotary_dim: rope.rotary_dim(),
            rope_interleaved: rope.interleaved(),
            mrope_section: rope.mrope_section(),
            mtp_num_hidden_layers: mtp.num_hidden_layers(),
            mtp_dedicated_embeddings: mtp.dedicated_embeddings(),
        }
    }

    fn into_domain(self) -> Result<ModelConfig, ConfigError> {
        let attention = AttentionSpec::new(
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.attn_output_gate,
        )?;
        let linear_attention = LinearAttentionSpec::new(
            self.linear_conv_kernel_dim,
            self.linear_num_key_heads,
            self.linear_key_head_dim,
            self.linear_num_value_heads,
            self.linear_value_head_dim,
        )?;
        let rope = RopeSpec::new(
            self.rope_theta,
            self.rotary_dim,
            self.head_dim,
            self.rope_interleaved,
            self.mrope_section,
        )?;
        let mtp = MtpSpec::new(self.mtp_num_hidden_layers, self.mtp_dedicated_embeddings);
        let layer_kinds = self.layer_kinds.into_iter().map(Into::into).collect();
        ModelConfig::new(
            self.hidden_size,
            self.intermediate_size,
            self.vocab_size,
            self.max_position_embeddings,
            self.rms_norm_eps,
            self.tie_word_embeddings,
            self.eos_token_id,
            layer_kinds,
            attention,
            linear_attention,
            rope,
            mtp,
        )
    }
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
            model_config: ModelConfigDto::from_domain(&manifest.model_config),
            slices,
        }
    }

    fn into_domain(self) -> Result<NativeBundleManifest, BundleError> {
        if self.magic != BUNDLE_FORMAT_MAGIC {
            return Err(BundleError::InvalidMagic(self.magic));
        }
        let model_config = self.model_config.into_domain()?;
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
    InvalidBlobPath(PathBuf),
    IncompatibleSliceFormat {
        tensor: String,
        format: WeightFormat,
    },
    BlobTooShort {
        blob: PathBuf,
        required_end: u64,
        actual_len: u64,
    },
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
    Quant(QuantError),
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

impl From<QuantError> for BundleError {
    fn from(value: QuantError) -> Self {
        Self::Quant(value)
    }
}

impl fmt::Display for BundleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyModelId => write!(f, "bundle model_id must be non-empty"),
            Self::EmptyTensorName => write!(f, "tensor name must be non-empty"),
            Self::InvalidMagic(m) => write!(f, "unexpected bundle magic `{m}`"),
            Self::InvalidBlobPath(p) => {
                write!(
                    f,
                    "blob path `{}` must be a clean relative path",
                    p.display()
                )
            }
            Self::IncompatibleSliceFormat { tensor, format } => write!(
                f,
                "tensor `{tensor}` format {format:?} cannot be read as IQ4_XS blocks"
            ),
            Self::BlobTooShort {
                blob,
                required_end,
                actual_len,
            } => write!(
                f,
                "blob `{}` length ({actual_len}) shorter than slice end ({required_end})",
                blob.display()
            ),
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
            Self::Quant(err) => write!(f, "quantization error: {err}"),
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
    fn manifest_roundtrip_preserves_custom_model_config_and_alignment() -> Result<(), BundleError> {
        let attention = AttentionSpec::new(4, 2, 64, true)?;
        let linear = LinearAttentionSpec::new(4, 2, 32, 4, 32)?;
        let rope = RopeSpec::new(1_000_000.0, 16, 64, true, [3, 3, 2])?;
        let cfg = ModelConfig::new(
            256,
            512,
            1024,
            2048,
            1e-6,
            false,
            2,
            vec![
                LayerKind::LinearAttention,
                LayerKind::LinearAttention,
                LayerKind::LinearAttention,
                LayerKind::FullAttention,
            ],
            attention,
            linear,
            rope,
            MtpSpec::new(1, false),
        )?;
        let layer = cfg.layer_index(0)?;
        let shape = MatrixShape::new(512, 256)?;
        let fpga_rows = RowRange::new(0, 64, shape.rows())?;
        let cpu_rows = RowRange::new(64, 512, shape.rows())?;

        let fpga_len = (fpga_rows.len() * WeightFormat::FpgaBurstIq4Xs.row_bytes(256)?) as u64;
        let cpu_len = (cpu_rows.len() * WeightFormat::CpuTiledIq4Xs.row_bytes(256)?) as u64;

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

        let manifest = NativeBundleManifest::new("MiniQwen", cfg, slices)?;
        let dir = tempfile::tempdir().map_err(BundleError::Io)?;
        let path = dir.path().join("manifest.json");
        manifest.write_json(&path)?;
        let loaded = NativeBundleManifest::read_json(&path)?;
        assert_eq!(loaded, manifest);
        Ok(())
    }

    #[test]
    fn rejects_unaligned_offset_and_traversal_blob_path() -> Result<(), Box<dyn std::error::Error>>
    {
        let shape = MatrixShape::new(1024, 5120)?;
        let rows = RowRange::new(0, 128, 1024)?;
        let len = (128 * WeightFormat::FpgaBurstIq4Xs.row_bytes(5120)?) as u64;
        assert!(matches!(
            PackedTensorSlice::new(
                "blk.0.ffn_up.fpga",
                None,
                TensorRole::FfnUp,
                WeightFormat::FpgaBurstIq4Xs,
                shape,
                rows,
                "fpga.bin",
                128,
                len,
            ),
            Err(BundleError::MisalignedOffset { .. })
        ));
        assert!(matches!(
            PackedTensorSlice::new(
                "blk.0.ffn_up.fpga",
                None,
                TensorRole::FfnUp,
                WeightFormat::FpgaBurstIq4Xs,
                shape,
                rows,
                "../escape.bin",
                4096,
                len,
            ),
            Err(BundleError::InvalidBlobPath(_))
        ));
        Ok(())
    }
}
