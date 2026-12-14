//! Hardware-native weight bundle manifest and aligned binary blob metadata.

use std::collections::{HashMap, HashSet};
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

/// Default maximum slice byte size read into memory by `read_iq4_xs_blocks` (512 MiB).
pub const DEFAULT_MAX_SLICE_READ_BYTES: u64 = 512 * 1024 * 1024;

/// Canonical bundle schema identifier.
pub const BUNDLE_FORMAT_MAGIC: &str = "fwe.native-bundle";

/// Streaming block chunk size (256 IQ4_XS blocks = 34,816 bytes) for 1x-RAM slice reads.
const BLOCK_READ_CHUNK_COUNT: usize = 256;

/// Validated metadata for one packed hardware-native tensor slice inside a bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedTensorSlice {
    name: String,
    layer: Option<LayerIndex>,
    role: TensorRole,
    format: WeightFormat,
    shape: MatrixShape,
    rows: RowRange,
    blob_file: String,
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
        let blob_path = blob_file.into();
        let blob_file = validate_relative_blob_name(&blob_path)?;

        if rows.end() > shape.rows() {
            return Err(BundleError::Tensor(TensorError::InvalidRowRange {
                start: rows.start(),
                end: rows.end(),
                total_rows: shape.rows(),
            }));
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
        byte_offset
            .checked_add(byte_len)
            .ok_or(BundleError::SizeOverflow)?;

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
        Path::new(&self.blob_file)
    }

    #[must_use]
    pub const fn byte_offset(&self) -> u64 {
        self.byte_offset
    }

    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }

    /// Streams an IQ4_XS-backed packed slice from `bundle_dir` into validated `Iq4XsBlock`s
    /// using a fixed chunk buffer (1x peak RAM) bounded by `max_bytes`.
    pub fn read_iq4_xs_blocks(
        &self,
        bundle_dir: &Path,
        max_bytes: u64,
    ) -> Result<Vec<Iq4XsBlock>, BundleError> {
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
        if self.byte_len > max_bytes {
            return Err(BundleError::SliceExceedsReadCap {
                tensor: self.name.clone(),
                byte_len: self.byte_len,
                limit: max_bytes,
            });
        }
        if !self.byte_len.is_multiple_of(IQ4_XS_BLOCK_BYTES as u64) {
            return Err(BundleError::ByteLengthMismatch {
                tensor: self.name.clone(),
                expected: (self.byte_len / IQ4_XS_BLOCK_BYTES as u64) * IQ4_XS_BLOCK_BYTES as u64,
                actual: self.byte_len,
            });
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
                blob: PathBuf::from(&self.blob_file),
                required_end: end,
                actual_len: file_len,
            });
        }

        let total_blocks = usize::try_from(self.byte_len / (IQ4_XS_BLOCK_BYTES as u64))
            .map_err(|_| BundleError::SizeOverflow)?;
        file.seek(SeekFrom::Start(self.byte_offset))
            .map_err(BundleError::Io)?;

        let mut blocks = Vec::with_capacity(total_blocks);
        let mut buf = vec![0u8; BLOCK_READ_CHUNK_COUNT * IQ4_XS_BLOCK_BYTES];
        let mut remaining_blocks = total_blocks;
        while remaining_blocks > 0 {
            let take_blocks = remaining_blocks.min(BLOCK_READ_CHUNK_COUNT);
            let byte_count = take_blocks * IQ4_XS_BLOCK_BYTES;
            file.read_exact(&mut buf[..byte_count])
                .map_err(BundleError::Io)?;
            let (chunks, _) = buf[..byte_count].as_chunks::<IQ4_XS_BLOCK_BYTES>();
            for chunk in chunks {
                blocks.push(Iq4XsBlock::from_le_bytes(chunk)?);
            }
            remaining_blocks -= take_blocks;
        }
        Ok(blocks)
    }

    /// Reads the raw packed bytes of this slice from `bundle_dir`, strictly bounded by `max_bytes`.
    pub fn read_raw_bytes(
        &self,
        bundle_dir: &Path,
        max_bytes: u64,
    ) -> Result<Vec<u8>, BundleError> {
        if self.byte_len > max_bytes {
            return Err(BundleError::SliceExceedsReadCap {
                tensor: self.name.clone(),
                byte_len: self.byte_len,
                limit: max_bytes,
            });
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
                blob: PathBuf::from(&self.blob_file),
                required_end: end,
                actual_len: file_len,
            });
        }
        let len = usize::try_from(self.byte_len).map_err(|_| BundleError::SizeOverflow)?;
        file.seek(SeekFrom::Start(self.byte_offset))
            .map_err(BundleError::Io)?;
        let mut buf = vec![0u8; len];
        file.read_exact(&mut buf).map_err(BundleError::Io)?;
        Ok(buf)
    }
}

pub(crate) fn validate_relative_blob_name(path: &Path) -> Result<String, BundleError> {
    if path.as_os_str().is_empty() || path.is_absolute() {
        return Err(BundleError::InvalidBlobPath(path.to_path_buf()));
    }
    for comp in path.components() {
        if !matches!(comp, std::path::Component::Normal(_)) {
            return Err(BundleError::InvalidBlobPath(path.to_path_buf()));
        }
    }
    let utf8 = path
        .to_str()
        .ok_or_else(|| BundleError::InvalidBlobPath(path.to_path_buf()))?;
    Ok(utf8.to_owned())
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

        let mut seen_names: HashSet<&str> = HashSet::with_capacity(slices.len());
        let mut per_blob_ranges: HashMap<&str, Vec<(u64, u64, &str)>> = HashMap::new();
        for s in &slices {
            if !seen_names.insert(s.name.as_str()) {
                return Err(BundleError::DuplicateSliceName(s.name.clone()));
            }
            if let Some(layer) = s.layer {
                model_config.layer_index(layer.get())?;
            }
            let end = s
                .byte_offset
                .checked_add(s.byte_len)
                .ok_or(BundleError::SizeOverflow)?;
            per_blob_ranges
                .entry(s.blob_file.as_str())
                .or_default()
                .push((s.byte_offset, end, s.name.as_str()));
        }

        for (blob, mut ranges) in per_blob_ranges {
            ranges.sort_unstable_by_key(|&(start, _, _)| start);
            for win in ranges.windows(2) {
                let (_, prev_end, prev_name) = win[0];
                let (next_start, _, next_name) = win[1];
                if next_start < prev_end {
                    return Err(BundleError::OverlappingBlobSlices {
                        blob: PathBuf::from(blob),
                        first: prev_name.to_owned(),
                        second: next_name.to_owned(),
                    });
                }
            }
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

    /// Atomically writes the manifest JSON to `path` via a sibling temporary file + rename.
    pub fn write_json(&self, path: &Path) -> Result<(), BundleError> {
        let dto = ManifestDto::from_domain(self);
        let payload = serde_json::to_vec_pretty(&dto).map_err(BundleError::Json)?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(BundleError::Io)?;
        }
        let mut tmp_os = path.as_os_str().to_os_string();
        tmp_os.push(".tmp");
        let tmp_path = PathBuf::from(tmp_os);

        let write_result = (|| -> Result<(), std::io::Error> {
            let mut file = File::create(&tmp_path)?;
            file.write_all(&payload)?;
            file.sync_all()?;
            drop(file);
            fs::rename(&tmp_path, path)?;
            Ok(())
        })();
        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(BundleError::Io(err));
        }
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
#[serde(deny_unknown_fields)]
struct ManifestDto {
    magic: String,
    model_id: String,
    model_config: ModelConfigDto,
    slices: Vec<SliceDto>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ModelConfigDto {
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
    pub(crate) fn from_domain(cfg: &ModelConfig) -> Self {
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

    pub(crate) fn into_domain(self) -> Result<ModelConfig, ConfigError> {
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
#[serde(deny_unknown_fields)]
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
                blob_file: s.blob_file.clone(),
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
    DuplicateSliceName(String),
    OverlappingBlobSlices {
        blob: PathBuf,
        first: String,
        second: String,
    },
    InvalidMagic(String),
    InvalidBlobPath(PathBuf),
    IncompatibleSliceFormat {
        tensor: String,
        format: WeightFormat,
    },
    SliceExceedsReadCap {
        tensor: String,
        byte_len: u64,
        limit: u64,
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
            Self::DuplicateSliceName(name) => write!(f, "duplicate slice name `{name}`"),
            Self::OverlappingBlobSlices {
                blob,
                first,
                second,
            } => write!(
                f,
                "overlapping slices `{first}` and `{second}` in blob `{}`",
                blob.display()
            ),
            Self::InvalidMagic(m) => write!(f, "unexpected bundle magic `{m}`"),
            Self::InvalidBlobPath(p) => {
                write!(
                    f,
                    "blob path `{}` must be a clean UTF-8 relative path",
                    p.display()
                )
            }
            Self::IncompatibleSliceFormat { tensor, format } => write!(
                f,
                "tensor `{tensor}` format {format:?} cannot be read as IQ4_XS blocks"
            ),
            Self::SliceExceedsReadCap {
                tensor,
                byte_len,
                limit,
            } => write!(
                f,
                "tensor `{tensor}` size ({byte_len} bytes) exceeds read cap ({limit} bytes)"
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

    fn mini_config() -> Result<ModelConfig, ConfigError> {
        let attention = AttentionSpec::new(4, 2, 64, true)?;
        let linear = LinearAttentionSpec::new(4, 2, 32, 4, 32)?;
        let rope = RopeSpec::new(1_000_000.0, 16, 64, true, [3, 3, 2])?;
        ModelConfig::new(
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
        )
    }

    #[test]
    fn manifest_roundtrip_preserves_custom_model_config_and_alignment() -> Result<(), BundleError> {
        let cfg = mini_config()?;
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
    fn rejects_duplicate_names_overlaps_bad_paths_and_unknown_json_fields()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = mini_config()?;
        let shape = MatrixShape::new(512, 256)?;
        let rows_a = RowRange::new(0, 64, 512)?;
        let rows_b = RowRange::new(64, 128, 512)?;
        let len = (64 * WeightFormat::FpgaBurstIq4Xs.row_bytes(256)?) as u64;

        // Misaligned offset & path traversal
        assert!(matches!(
            PackedTensorSlice::new(
                "t",
                None,
                TensorRole::FfnUp,
                WeightFormat::FpgaBurstIq4Xs,
                shape,
                rows_a,
                "fpga.bin",
                128,
                len,
            ),
            Err(BundleError::MisalignedOffset { .. })
        ));
        assert!(matches!(
            PackedTensorSlice::new(
                "t",
                None,
                TensorRole::FfnUp,
                WeightFormat::FpgaBurstIq4Xs,
                shape,
                rows_a,
                "../escape.bin",
                4096,
                len,
            ),
            Err(BundleError::InvalidBlobPath(_))
        ));

        // Overlapping offsets in the same blob
        let s1 = PackedTensorSlice::new(
            "s1",
            None,
            TensorRole::FfnGate,
            WeightFormat::FpgaBurstIq4Xs,
            shape,
            rows_a,
            "fpga.bin",
            0,
            len,
        )?;
        let s2 = PackedTensorSlice::new(
            "s2",
            None,
            TensorRole::FfnUp,
            WeightFormat::FpgaBurstIq4Xs,
            shape,
            rows_b,
            "fpga.bin",
            4096, // overlaps [0..8704)
            len,
        )?;
        assert!(matches!(
            NativeBundleManifest::new("MiniQwen", cfg.clone(), vec![s1.clone(), s2]),
            Err(BundleError::OverlappingBlobSlices { .. })
        ));

        // Duplicate slice names
        let s1_dup = PackedTensorSlice::new(
            "s1",
            None,
            TensorRole::FfnUp,
            WeightFormat::FpgaBurstIq4Xs,
            shape,
            rows_b,
            "fpga.bin",
            16_384,
            len,
        )?;
        assert!(matches!(
            NativeBundleManifest::new("MiniQwen", cfg, vec![s1, s1_dup]),
            Err(BundleError::DuplicateSliceName(_))
        ));

        // Unknown JSON field rejected by deny_unknown_fields
        let dir = tempfile::tempdir()?;
        let bad_json = dir.path().join("bad_manifest.json");
        std::fs::write(
            &bad_json,
            r#"{"magic":"fwe.native-bundle","model_id":"x","unknown_field":1,"slices":[]}"#,
        )?;
        assert!(matches!(
            NativeBundleManifest::read_json(&bad_json),
            Err(BundleError::Json(_))
        ));
        Ok(())
    }
}
