//! Bounded GGUF v3 reader and Qwen3.8 (`qwen35`) metadata extractor.
//!
//! Only the header, metadata KV table, and tensor directory are parsed into memory under
//! strict cumulative size caps; tensor payloads remain on disk and are streamed on demand.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
#[cfg(target_os = "linux")]
use std::num::NonZeroUsize;
#[cfg(target_os = "linux")]
use std::ops::Range;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(not(unix))]
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use fwe_core::backend::{BackendError, DeviceAllocator, DevicePtr, SharedHostRegion};
use fwe_core::config::{
    AttentionSpec, ConfigError, LayerKind, LinearAttentionSpec, ModelConfig, MtpSpec,
    Qwen3NextConfig, RopeSpec,
};
use fwe_core::ggml_quant::{QuantType, dequantize_row};
use fwe_core::glm5::{Glm5Config, Glm5Error, Glm5FfnSpec, Glm5Mixer, Glm5Spec, HC_STREAMS};
use fwe_core::glm5_indexer::IndexerSpec;
use fwe_core::glm5_mla::MlaSpec;
use fwe_core::glm5_vision::{Glm5VisionConfig, Glm5VisionError};
use fwe_core::glm5_vision_tower::Glm5VisionTowerError;
use fwe_core::kda::{GateForm, KDA_CONV_KERNEL, KdaSpec};
use fwe_core::quant::{IQ4_XS_BLOCK_BYTES, QK_K};
use fwe_core::qwen4::{
    HyperConnectionSpec, MoeSpec, PleSpec, QsaIndexerSpec, Qwen4Config, Qwen4Error,
};

/// GGUF v3 magic bytes (`"GGUF"`).
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
/// Supported GGUF container format version.
pub const GGUF_VERSION: u32 = 3;
/// Default GGUF data alignment when `general.alignment` is omitted.
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

/// Hard cap on metadata KV entries to prevent malformed-file OOM.
pub const MAX_KV_COUNT: u64 = 65_536;
/// Hard cap on tensor entries in one GGUF file.
pub const MAX_TENSOR_COUNT: u64 = 65_536;
/// Hard cap on a single metadata or tensor name string (1 MiB).
pub const MAX_STRING_BYTES: u64 = 1024 * 1024;
/// Hard cap on cumulative materialized metadata bytes across the entire header (64 MiB).
pub const MAX_TOTAL_METADATA_BYTES: u64 = 64 * 1024 * 1024;
/// Hard cap on cumulative materialized metadata value nodes across the entire header.
pub const MAX_TOTAL_METADATA_ITEMS: u64 = 262_144;
/// Hard cap on scalar array elements materialized in memory; larger arrays (e.g. vocab)
/// are skipped while preserving their length and element type.
pub const MAX_MATERIALIZED_ARRAY_LEN: u64 = 4096;
/// Hard cap on skipped array elements to reject corrupt files.
pub const MAX_SKIPPED_ARRAY_LEN: u64 = 16 * 1024 * 1024;
/// Maximum nested array depth permitted in GGUF metadata.
pub const MAX_ARRAY_DEPTH: u8 = 4;
/// Maximum tensor rank supported by GGUF.
pub const MAX_TENSOR_DIMS: u32 = 4;
/// Maximum transformer layers accepted when extracting `ModelConfig` or `Qwen4Config`.
pub const MAX_MODEL_LAYERS: usize = 4096;
/// Maximum number of GGUF shards permitted in one sharded checkpoint.
pub const MAX_GGUF_SHARDS: usize = 256;

/// GGML tensor storage type identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I8,
    I16,
    I32,
    I64,
    F64,
    Iq1M,
    Bf16,
}

impl GgmlType {
    /// Decodes a raw GGUF `ggml_type` u32 discriminant.
    pub fn from_u32(raw: u32) -> Result<Self, GgufError> {
        match raw {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            15 => Ok(Self::Q8K),
            16 => Ok(Self::Iq2Xxs),
            17 => Ok(Self::Iq2Xs),
            18 => Ok(Self::Iq3Xxs),
            19 => Ok(Self::Iq1S),
            20 => Ok(Self::Iq4Nl),
            21 => Ok(Self::Iq3S),
            22 => Ok(Self::Iq2S),
            23 => Ok(Self::Iq4Xs),
            24 => Ok(Self::I8),
            25 => Ok(Self::I16),
            26 => Ok(Self::I32),
            27 => Ok(Self::I64),
            28 => Ok(Self::F64),
            29 => Ok(Self::Iq1M),
            30 => Ok(Self::Bf16),
            other => Err(GgufError::UnsupportedGgmlType(other)),
        }
    }

    /// The GGUF `ggml_type` u32 discriminant of this type; inverse of [`Self::from_u32`].
    #[must_use]
    pub const fn raw(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq3Xxs => 18,
            Self::Iq1S => 19,
            Self::Iq4Nl => 20,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::Iq4Xs => 23,
            Self::I8 => 24,
            Self::I16 => 25,
            Self::I32 => 26,
            Self::I64 => 27,
            Self::F64 => 28,
            Self::Iq1M => 29,
            Self::Bf16 => 30,
        }
    }

    /// Returns `(elements_per_block, bytes_per_block)` for this GGML type.
    #[must_use]
    pub const fn block_layout(self) -> (u64, u64) {
        match self {
            Self::F32 | Self::I32 => (1, 4),
            Self::F16 | Self::Bf16 | Self::I16 => (1, 2),
            Self::I8 => (1, 1),
            Self::I64 | Self::F64 => (1, 8),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q8K => (256, 292),
            Self::Iq2Xxs => (256, 66),
            Self::Iq2Xs => (256, 74),
            Self::Iq3Xxs => (256, 98),
            Self::Iq1S => (256, 50),
            Self::Iq4Nl => (32, 18),
            Self::Iq3S => (256, 110),
            Self::Iq2S => (256, 82),
            Self::Iq4Xs => (QK_K as u64, IQ4_XS_BLOCK_BYTES as u64),
            Self::Iq1M => (256, 56),
        }
    }

    /// Computes exact encoded byte length for a tensor with GGML dimensions `dims` (`ne0` innermost).
    pub fn tensor_byte_len(self, dims: &[u64]) -> Result<u64, GgufError> {
        let Some(&ne0) = dims.first() else {
            return Err(GgufError::InvalidTensorDims);
        };
        if ne0 == 0 {
            return Err(GgufError::InvalidTensorDims);
        }
        let (block_elems, block_bytes) = self.block_layout();
        if !ne0.is_multiple_of(block_elems) {
            return Err(GgufError::UnalignedTensorInnerDim { ne0, block_elems });
        }
        let row_bytes = (ne0 / block_elems)
            .checked_mul(block_bytes)
            .ok_or(GgufError::SizeOverflow)?;
        let mut outer_rows: u64 = 1;
        for &d in &dims[1..] {
            if d == 0 {
                return Err(GgufError::InvalidTensorDims);
            }
            outer_rows = outer_rows.checked_mul(d).ok_or(GgufError::SizeOverflow)?;
        }
        row_bytes
            .checked_mul(outer_rows)
            .ok_or(GgufError::SizeOverflow)
    }

    /// Maps this GGUF `GgmlType` to a supported `fwe_core::ggml_quant::QuantType`.
    pub fn to_core_quant_type(self) -> Result<QuantType, GgufError> {
        match self {
            Self::F32 => Ok(QuantType::F32),
            Self::F16 => Ok(QuantType::F16),
            Self::Bf16 => Ok(QuantType::Bf16),
            Self::Q8_0 => Ok(QuantType::Q8_0),
            Self::Q2K => Ok(QuantType::Q2K),
            Self::Q3K => Ok(QuantType::Q3K),
            Self::Q4K => Ok(QuantType::Q4K),
            Self::Q5K => Ok(QuantType::Q5K),
            Self::Q6K => Ok(QuantType::Q6K),
            Self::Iq2Xs => Ok(QuantType::Iq2Xs),
            Self::Iq3Xxs => Ok(QuantType::Iq3Xxs),
            Self::Iq4Nl => Ok(QuantType::Iq4Nl),
            Self::Iq3S => Ok(QuantType::Iq3S),
            Self::Iq4Xs => Ok(QuantType::Iq4Xs),
            other => Err(GgufError::UnsupportedQuantForInference(other)),
        }
    }
}

/// Parsed GGUF metadata value (large arrays are summarized by element type and count).
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<GgufValue>),
    SkippedArray {
        elem_type: u32,
        len: u64,
        byte_offset: u64,
    },
}

impl GgufValue {
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(u64::from(v)),
            Self::I8(v) if v >= 0 => Some(v as u64),
            Self::U16(v) => Some(u64::from(v)),
            Self::I16(v) if v >= 0 => Some(v as u64),
            Self::U32(v) => Some(u64::from(v)),
            Self::U64(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F32(v) => Some(f64::from(v)),
            Self::F64(v) => Some(v),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[must_use]
    pub fn array_len(&self) -> Option<u64> {
        match self {
            Self::Array(items) => Some(items.len() as u64),
            Self::SkippedArray { len, .. } => Some(*len),
            _ => None,
        }
    }
}

/// Validated tensor directory entry from a GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    data_rel_offset: u64,
    byte_len: u64,
}

impl GgufTensorInfo {
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// GGML dimensions `(ne0, ne1, ...)` with inner/contiguous dimension `ne0` first.
    #[must_use]
    pub fn dims(&self) -> &[u64] {
        &self.dims
    }

    #[must_use]
    pub const fn ggml_type(&self) -> GgmlType {
        self.ggml_type
    }

    #[must_use]
    pub const fn data_rel_offset(&self) -> u64 {
        self.data_rel_offset
    }

    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }
}

struct MetadataBudget {
    bytes_used: u64,
    items_used: u64,
    file_len: u64,
}

impl MetadataBudget {
    const fn new(file_len: u64) -> Self {
        Self {
            bytes_used: 0,
            items_used: 0,
            file_len,
        }
    }

    fn charge_bytes(&mut self, bytes: u64) -> Result<(), GgufError> {
        self.bytes_used = self
            .bytes_used
            .checked_add(bytes)
            .ok_or(GgufError::SizeOverflow)?;
        if self.bytes_used > MAX_TOTAL_METADATA_BYTES {
            return Err(GgufError::LimitExceeded {
                field: "total_metadata_bytes",
                actual: self.bytes_used,
                limit: MAX_TOTAL_METADATA_BYTES,
            });
        }
        Ok(())
    }

    fn charge_items(&mut self, count: u64) -> Result<(), GgufError> {
        self.items_used = self
            .items_used
            .checked_add(count)
            .ok_or(GgufError::SizeOverflow)?;
        if self.items_used > MAX_TOTAL_METADATA_ITEMS {
            return Err(GgufError::LimitExceeded {
                field: "total_metadata_items",
                actual: self.items_used,
                limit: MAX_TOTAL_METADATA_ITEMS,
            });
        }
        Ok(())
    }
}

/// Open GGUF v3 file handle with validated metadata and tensor directory.
#[derive(Debug)]
pub struct GgufFile {
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: Mutex<File>,
    file_len: u64,
    alignment: u64,
    data_offset: u64,
    metadata: HashMap<String, GgufValue>,
    tensors: Vec<GgufTensorInfo>,
    tensor_index: HashMap<String, usize>,
}

impl GgufFile {
    /// Opens and parses a GGUF v3 file header, metadata table, and tensor directory.
    pub fn open(path: &Path) -> Result<Self, GgufError> {
        let file = File::open(path).map_err(GgufError::Io)?;
        let file_len = file.metadata().map_err(GgufError::Io)?.len();
        let mut reader = BufReader::new(file);
        let mut budget = MetadataBudget::new(file_len);

        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic).map_err(GgufError::Io)?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::InvalidMagic(magic));
        }

        let version = read_u32(&mut reader)?;
        if version != GGUF_VERSION {
            return Err(GgufError::UnsupportedVersion(version));
        }

        let tensor_count = read_u64(&mut reader)?;
        if tensor_count > MAX_TENSOR_COUNT {
            return Err(GgufError::LimitExceeded {
                field: "tensor_count",
                actual: tensor_count,
                limit: MAX_TENSOR_COUNT,
            });
        }

        let kv_count = read_u64(&mut reader)?;
        if kv_count > MAX_KV_COUNT {
            return Err(GgufError::LimitExceeded {
                field: "kv_count",
                actual: kv_count,
                limit: MAX_KV_COUNT,
            });
        }

        // Cap pre-allocation against remaining file bytes to prevent crafted header OOM.
        let remaining_after_hdr = file_len.saturating_sub(24);
        let kv_cap = kv_count.min(remaining_after_hdr / 12) as usize;
        let mut metadata = HashMap::with_capacity(kv_cap);
        for _ in 0..kv_count {
            let key = read_string(&mut reader, &mut budget)?;
            let val_type = read_u32(&mut reader)?;
            let value = read_value(&mut reader, val_type, 0, &mut budget)?;
            if metadata.insert(key.clone(), value).is_some() {
                return Err(GgufError::DuplicateMetadataKey(key));
            }
        }

        let alignment = match metadata.get("general.alignment") {
            None => GGUF_DEFAULT_ALIGNMENT,
            Some(v) => match v.as_u64() {
                Some(a) if a > 0 && a.is_power_of_two() => a,
                Some(a) => return Err(GgufError::InvalidAlignment(a)),
                None => return Err(GgufError::InvalidMetadataValue("general.alignment")),
            },
        };

        let pos_before_tensors = reader.stream_position().map_err(GgufError::Io)?;
        let remaining_for_tensors = file_len.saturating_sub(pos_before_tensors);
        let tensor_cap = tensor_count.min(remaining_for_tensors / 24) as usize;
        let mut raw_tensors = Vec::with_capacity(tensor_cap);
        for _ in 0..tensor_count {
            let name = read_string(&mut reader, &mut budget)?;
            let n_dims = read_u32(&mut reader)?;
            if n_dims == 0 || n_dims > MAX_TENSOR_DIMS {
                return Err(GgufError::InvalidTensorDims);
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(read_u64(&mut reader)?);
            }
            let ggml_type = GgmlType::from_u32(read_u32(&mut reader)?)?;
            let data_rel_offset = read_u64(&mut reader)?;
            if !data_rel_offset.is_multiple_of(alignment) {
                return Err(GgufError::UnalignedTensorOffset {
                    tensor: name,
                    offset: data_rel_offset,
                    alignment,
                });
            }
            let byte_len = ggml_type.tensor_byte_len(&dims)?;
            raw_tensors.push(GgufTensorInfo {
                name,
                dims,
                ggml_type,
                data_rel_offset,
                byte_len,
            });
        }

        let header_end = reader.stream_position().map_err(GgufError::Io)?;
        let data_offset = align_up(header_end, alignment).ok_or(GgufError::SizeOverflow)?;
        if data_offset > file_len {
            return Err(GgufError::TensorOutOfBounds {
                tensor: "<data_section>".to_owned(),
                end: data_offset,
                file_len,
            });
        }

        let mut tensor_index = HashMap::with_capacity(raw_tensors.len());
        for (idx, t) in raw_tensors.iter().enumerate() {
            let end = data_offset
                .checked_add(t.data_rel_offset)
                .and_then(|s| s.checked_add(t.byte_len))
                .ok_or(GgufError::SizeOverflow)?;
            if end > file_len {
                return Err(GgufError::TensorOutOfBounds {
                    tensor: t.name.clone(),
                    end,
                    file_len,
                });
            }
            if tensor_index.insert(t.name.clone(), idx).is_some() {
                return Err(GgufError::DuplicateTensorName(t.name.clone()));
            }
        }

        let file = reader.into_inner();
        Ok(Self {
            #[cfg(unix)]
            file,
            #[cfg(not(unix))]
            file: Mutex::new(file),
            file_len,
            alignment,
            data_offset,
            metadata,
            tensors: raw_tensors,
            tensor_index,
        })
    }

    /// Returns the validated GGUF `general.architecture` metadata string.
    pub fn architecture(&self) -> Result<&str, GgufError> {
        read_architecture_meta(&self.metadata)
    }

    #[must_use]
    pub const fn file_len(&self) -> u64 {
        self.file_len
    }

    #[must_use]
    pub const fn alignment(&self) -> u64 {
        self.alignment
    }

    #[must_use]
    pub const fn data_offset(&self) -> u64 {
        self.data_offset
    }

    #[must_use]
    pub fn metadata(&self) -> &HashMap<String, GgufValue> {
        &self.metadata
    }

    #[must_use]
    pub fn tensors(&self) -> &[GgufTensorInfo] {
        &self.tensors
    }

    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensor_index.get(name).map(|&idx| &self.tensors[idx])
    }

    /// Reads an exact sub-range `[rel_byte_offset .. rel_byte_offset + dst.len())` of a tensor
    /// directly from disk into caller-owned `dst` (zero intermediate full-tensor allocation).
    pub fn read_tensor_slice(
        &mut self,
        tensor_name: &str,
        rel_byte_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), GgufError> {
        self.read_tensor_slice_at(tensor_name, rel_byte_offset, dst)
    }

    /// Absolute file offset of `[rel_byte_offset .. rel_byte_offset + slice_len)` inside
    /// `tensor_name`, rejecting ranges past the tensor's end.
    fn tensor_slice_abs_offset(
        &self,
        tensor_name: &str,
        rel_byte_offset: u64,
        slice_len: u64,
    ) -> Result<u64, GgufError> {
        let info = self
            .tensor(tensor_name)
            .ok_or_else(|| GgufError::MissingTensor(tensor_name.to_owned()))?;
        let rel_end = rel_byte_offset
            .checked_add(slice_len)
            .ok_or(GgufError::SizeOverflow)?;
        if rel_end > info.byte_len {
            return Err(GgufError::SliceOutOfBounds {
                tensor: tensor_name.to_owned(),
                requested_end: rel_end,
                tensor_bytes: info.byte_len,
            });
        }
        self.data_offset
            .checked_add(info.data_rel_offset)
            .and_then(|v| v.checked_add(rel_byte_offset))
            .ok_or(GgufError::SizeOverflow)
    }

    /// Tells the kernel that `[rel_byte_offset .. rel_byte_offset + len)` of `tensor_name` will
    /// be read soon (`posix_fadvise(POSIX_FADV_WILLNEED)`), so several upcoming `pread`s of a
    /// cold file queue on the device together instead of one at a time. Validates the range on
    /// every platform like a read; the hint itself is issued on Linux and is advisory only:
    /// a filesystem that declines it does not fail this call. A zero-length range is a no-op
    /// (to `posix_fadvise` a zero length would mean "to end of file").
    pub fn advise_tensor_slice_willneed(
        &self,
        tensor_name: &str,
        rel_byte_offset: u64,
        len: u64,
    ) -> Result<(), GgufError> {
        self.advise_tensor_slice(tensor_name, rel_byte_offset, len, PageAdvice::WillNeed)
    }

    /// Tells the kernel that the pages of `[rel_byte_offset .. rel_byte_offset + len)` of
    /// `tensor_name`, which a read brought into the page cache, are not needed again
    /// (`posix_fadvise(POSIX_FADV_DONTNEED)`), so a check that read a few records leaves them
    /// out of the cache. Validated like a read; the hint is advisory and never fails the caller.
    /// Pages that lie inside the range are dropped whole; a page the range only partly covers
    /// stays.
    pub fn advise_tensor_slice_dontneed(
        &self,
        tensor_name: &str,
        rel_byte_offset: u64,
        len: u64,
    ) -> Result<(), GgufError> {
        self.advise_tensor_slice(tensor_name, rel_byte_offset, len, PageAdvice::NotNeeded)
    }

    fn advise_tensor_slice(
        &self,
        tensor_name: &str,
        rel_byte_offset: u64,
        len: u64,
        advice: PageAdvice,
    ) -> Result<(), GgufError> {
        let abs_offset = self.tensor_slice_abs_offset(tensor_name, rel_byte_offset, len)?;
        if len == 0 {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            let advice = match advice {
                PageAdvice::WillNeed => libc::POSIX_FADV_WILLNEED,
                PageAdvice::NotNeeded => libc::POSIX_FADV_DONTNEED,
            };
            let offset = libc::off_t::try_from(abs_offset).map_err(|_| GgufError::SizeOverflow)?;
            let len = libc::off_t::try_from(len).map_err(|_| GgufError::SizeOverflow)?;
            // SAFETY: `posix_fadvise` only reads its scalar arguments; the descriptor belongs to
            // the open `File` borrowed through `self` for the duration of the call. The return
            // value is deliberately ignored: the hint must never fail the read that follows.
            unsafe {
                libc::posix_fadvise(self.file.as_raw_fd(), offset, len, advice);
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (abs_offset, advice);
        }
        Ok(())
    }

    /// Tells the kernel how the file is about to be read (`posix_fadvise` over the whole file):
    /// [`ReadPattern::Random`] turns readahead off, so a few small sampling reads bring in only
    /// the pages they touch; [`ReadPattern::Normal`] restores the default readahead for the
    /// loads that follow. Advisory only, issued on Linux; never fails the caller.
    pub fn advise_read_pattern(&self, pattern: ReadPattern) {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            // SAFETY: `posix_fadvise` only reads its scalar arguments; the descriptor belongs to
            // the open `File` borrowed through `self` for the duration of the call. The return
            // value is deliberately ignored: the hint is advisory.
            unsafe {
                libc::posix_fadvise(self.file.as_raw_fd(), 0, 0, pattern.fadvise_flag());
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = pattern;
        }
    }

    /// Tells the kernel that every page touching `[rel_byte_offset .. rel_byte_offset + len)` of
    /// `tensor_name` is not needed again (`posix_fadvise(POSIX_FADV_DONTNEED)`). Unlike
    /// [`Self::advise_tensor_slice_dontneed`], which drops only the pages a range covers whole,
    /// the range is widened outward to `page_bytes` boundaries (clamped to the file), so a read
    /// smaller than a page leaves nothing behind. The window is validated like a read; the hint
    /// is advisory and never fails the caller. `page_bytes` must be a power of two.
    pub fn advise_tensor_pages_dontneed(
        &self,
        tensor_name: &str,
        rel_byte_offset: u64,
        len: u64,
        page_bytes: u64,
    ) -> Result<(), GgufError> {
        let abs_offset = self.tensor_slice_abs_offset(tensor_name, rel_byte_offset, len)?;
        if len == 0 {
            return Ok(());
        }
        let (start, end) = page_span(abs_offset, len, page_bytes, self.file_len)?;
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            let offset = libc::off_t::try_from(start).map_err(|_| GgufError::SizeOverflow)?;
            let span = libc::off_t::try_from(end - start).map_err(|_| GgufError::SizeOverflow)?;
            // SAFETY: as in `advise_read_pattern`.
            unsafe {
                libc::posix_fadvise(
                    self.file.as_raw_fd(),
                    offset,
                    span,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (start, end);
        }
        Ok(())
    }

    /// Thread-safe, zero-seek positional read of `[rel_byte_offset .. rel_byte_offset + dst.len())`
    /// directly from disk via `pread` on Unix (ideal for parallel loading and lazy Engram lookups).
    pub fn read_tensor_slice_at(
        &self,
        tensor_name: &str,
        rel_byte_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), GgufError> {
        let abs_offset =
            self.tensor_slice_abs_offset(tensor_name, rel_byte_offset, dst.len() as u64)?;
        #[cfg(unix)]
        {
            self.file
                .read_exact_at(dst, abs_offset)
                .map_err(GgufError::Io)?;
        }
        #[cfg(not(unix))]
        {
            let mut f = self
                .file
                .lock()
                .map_err(|_| GgufError::Io(std::io::Error::other("GGUF file mutex poisoned")))?;
            f.seek(SeekFrom::Start(abs_offset)).map_err(GgufError::Io)?;
            f.read_exact(dst).map_err(GgufError::Io)?;
        }
        Ok(())
    }

    /// Reads an entire tensor's raw encoded bytes under an explicit `max_bytes` cap.
    pub fn read_tensor_bytes(
        &mut self,
        tensor_name: &str,
        max_bytes: u64,
    ) -> Result<Vec<u8>, GgufError> {
        let byte_len = self
            .tensor(tensor_name)
            .ok_or_else(|| GgufError::MissingTensor(tensor_name.to_owned()))?
            .byte_len;
        if byte_len > max_bytes {
            return Err(GgufError::LimitExceeded {
                field: "tensor_bytes",
                actual: byte_len,
                limit: max_bytes,
            });
        }
        let len_usize = usize::try_from(byte_len).map_err(|_| GgufError::SizeOverflow)?;
        let mut buf = vec![0u8; len_usize];
        self.read_tensor_slice(tensor_name, 0, &mut buf)?;
        Ok(buf)
    }

    /// Reads and dequantizes a dense tensor into `Vec<f32>`, verifying exact rank and dimensions.
    pub fn read_tensor_f32(
        &mut self,
        tensor_name: &str,
        expected_dims: &[u64],
    ) -> Result<Vec<f32>, GgufError> {
        let (qtype, dims, byte_len) = {
            let info = self
                .tensor(tensor_name)
                .ok_or_else(|| GgufError::MissingTensor(tensor_name.to_owned()))?;
            (
                info.ggml_type.to_core_quant_type()?,
                info.dims.clone(),
                info.byte_len,
            )
        };
        if dims.as_slice() != expected_dims || dims.is_empty() {
            return Err(GgufError::TensorShapeMismatch {
                tensor: tensor_name.to_owned(),
                expected: expected_dims.to_vec(),
                actual: dims,
            });
        }
        let mut total_elems: usize = 1;
        for &d in &dims {
            let d_usize = usize::try_from(d).map_err(|_| GgufError::SizeOverflow)?;
            total_elems = total_elems
                .checked_mul(d_usize)
                .ok_or(GgufError::SizeOverflow)?;
        }
        let max_bytes = (total_elems as u64)
            .checked_mul(4)
            .ok_or(GgufError::SizeOverflow)?;
        if byte_len > max_bytes {
            return Err(GgufError::LimitExceeded {
                field: "dense_tensor_bytes",
                actual: byte_len,
                limit: max_bytes,
            });
        }
        let raw = self.read_tensor_bytes(tensor_name, max_bytes)?;
        let ne0 = usize::try_from(dims[0]).map_err(|_| GgufError::SizeOverflow)?;
        let row_bytes = qtype
            .row_bytes(ne0)
            .map_err(|_| GgufError::InvalidTensorDims)?;
        let rows = total_elems / ne0;
        let mut out = vec![0.0_f32; total_elems];
        for r in 0..rows {
            dequantize_row(
                qtype,
                &raw[r * row_bytes..(r + 1) * row_bytes],
                &mut out[r * ne0..(r + 1) * ne0],
            )
            .map_err(|_| GgufError::InvalidTensorDims)?;
        }
        Ok(out)
    }

    /// Reads a metadata string array (including large arrays skipped during `open`) under explicit caps.
    pub fn read_string_array(
        &mut self,
        key: &'static str,
        max_entries: usize,
        max_total_bytes: usize,
    ) -> Result<Vec<String>, GgufError> {
        let entry = self
            .metadata
            .get(key)
            .ok_or(GgufError::MissingMetadata(key))?;
        match entry {
            GgufValue::Array(items) => {
                if items.len() > max_entries {
                    return Err(GgufError::LimitExceeded {
                        field: key,
                        actual: items.len() as u64,
                        limit: max_entries as u64,
                    });
                }
                let mut total_bytes: usize = 0;
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let s = item.as_str().ok_or(GgufError::InvalidMetadataValue(key))?;
                    total_bytes = total_bytes
                        .checked_add(s.len())
                        .ok_or(GgufError::SizeOverflow)?;
                    if total_bytes > max_total_bytes {
                        return Err(GgufError::LimitExceeded {
                            field: key,
                            actual: total_bytes as u64,
                            limit: max_total_bytes as u64,
                        });
                    }
                    out.push(s.to_owned());
                }
                Ok(out)
            }
            GgufValue::SkippedArray {
                elem_type: 8,
                len,
                byte_offset,
            } => {
                let count = usize::try_from(*len).map_err(|_| GgufError::SizeOverflow)?;
                if count > max_entries {
                    return Err(GgufError::LimitExceeded {
                        field: key,
                        actual: *len,
                        limit: max_entries as u64,
                    });
                }
                let offset = *byte_offset;
                #[cfg(unix)]
                let mut reader = {
                    self.file
                        .seek(SeekFrom::Start(offset))
                        .map_err(GgufError::Io)?;
                    BufReader::new(&self.file)
                };
                #[cfg(not(unix))]
                let mut guard = self.file.lock().map_err(|_| {
                    GgufError::Io(std::io::Error::other("GGUF file mutex poisoned"))
                })?;
                #[cfg(not(unix))]
                let mut reader = {
                    guard.seek(SeekFrom::Start(offset)).map_err(GgufError::Io)?;
                    BufReader::new(&*guard)
                };
                let mut out = Vec::with_capacity(count);
                let mut total_bytes: usize = 0;
                for _ in 0..count {
                    let str_len = read_u64(&mut reader)?;
                    if str_len > MAX_STRING_BYTES {
                        return Err(GgufError::LimitExceeded {
                            field: "string_len",
                            actual: str_len,
                            limit: MAX_STRING_BYTES,
                        });
                    }
                    let str_len_usize =
                        usize::try_from(str_len).map_err(|_| GgufError::SizeOverflow)?;
                    total_bytes = total_bytes
                        .checked_add(str_len_usize)
                        .ok_or(GgufError::SizeOverflow)?;
                    if total_bytes > max_total_bytes {
                        return Err(GgufError::LimitExceeded {
                            field: key,
                            actual: total_bytes as u64,
                            limit: max_total_bytes as u64,
                        });
                    }
                    let mut buf = vec![0u8; str_len_usize];
                    reader.read_exact(&mut buf).map_err(GgufError::Io)?;
                    let s = String::from_utf8(buf).map_err(|_| GgufError::InvalidUtf8)?;
                    out.push(s);
                }
                Ok(out)
            }
            _ => Err(GgufError::InvalidMetadataValue(key)),
        }
    }

    /// Reads an optional metadata `i32` array (including large skipped arrays) under `max_entries`.
    pub fn read_i32_array(
        &mut self,
        key: &'static str,
        max_entries: usize,
    ) -> Result<Option<Vec<i32>>, GgufError> {
        let Some(entry) = self.metadata.get(key) else {
            return Ok(None);
        };
        match entry {
            GgufValue::Array(items) => {
                if items.len() > max_entries {
                    return Err(GgufError::LimitExceeded {
                        field: key,
                        actual: items.len() as u64,
                        limit: max_entries as u64,
                    });
                }
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let v = match *item {
                        GgufValue::I32(v) => v,
                        GgufValue::U32(v) => {
                            i32::try_from(v).map_err(|_| GgufError::InvalidMetadataValue(key))?
                        }
                        _ => return Err(GgufError::InvalidMetadataValue(key)),
                    };
                    out.push(v);
                }
                Ok(Some(out))
            }
            GgufValue::SkippedArray {
                elem_type: elem_type @ (4 | 5),
                len,
                byte_offset,
            } => {
                let count = usize::try_from(*len).map_err(|_| GgufError::SizeOverflow)?;
                if count > max_entries {
                    return Err(GgufError::LimitExceeded {
                        field: key,
                        actual: *len,
                        limit: max_entries as u64,
                    });
                }
                let et = *elem_type;
                let offset = *byte_offset;
                #[cfg(unix)]
                let mut reader = {
                    self.file
                        .seek(SeekFrom::Start(offset))
                        .map_err(GgufError::Io)?;
                    BufReader::new(&self.file)
                };
                #[cfg(not(unix))]
                let mut guard = self.file.lock().map_err(|_| {
                    GgufError::Io(std::io::Error::other("GGUF file mutex poisoned"))
                })?;
                #[cfg(not(unix))]
                let mut reader = {
                    guard.seek(SeekFrom::Start(offset)).map_err(GgufError::Io)?;
                    BufReader::new(&*guard)
                };
                let mut out = Vec::with_capacity(count);
                for _ in 0..count {
                    let raw = read_u32(&mut reader)?;
                    let v = if et == 5 {
                        raw as i32
                    } else {
                        i32::try_from(raw).map_err(|_| GgufError::InvalidMetadataValue(key))?
                    };
                    out.push(v);
                }
                Ok(Some(out))
            }
            _ => Err(GgufError::InvalidMetadataValue(key)),
        }
    }

    /// Extracts a validated Qwen3.8 (`qwen35`) `ModelConfig` from GGUF metadata and tensor shapes.
    pub fn extract_qwen35_config(&self) -> Result<ModelConfig, GgufError> {
        extract_qwen35_config_from(&self.metadata, |name| self.tensor(name))
    }

    /// Extracts a validated Qwen3-Next MoE (`qwen3next`) `Qwen3NextConfig` from this GGUF.
    pub fn extract_qwen3next_config(&self) -> Result<Qwen3NextConfig, GgufError> {
        extract_qwen3next_config_from(&self.metadata, |name| self.tensor(name))
    }

    /// Extracts a validated Qwen4 MoE (`qwen4exp`) `Qwen4Config` from this single-file GGUF.
    pub fn extract_qwen4_config(&self) -> Result<Qwen4Config, GgufError> {
        extract_qwen4_config_from(&self.metadata, |name| self.tensor(name))
    }

    /// Extracts a validated GLM-5.3-Flash (`glm5-next`) `Glm5Config` from this single-file GGUF.
    pub fn extract_glm5_config(&self) -> Result<Glm5Config, GgufError> {
        extract_glm5_config_from(&self.metadata, |name| self.tensor(name))
    }

    /// Extracts a validated `glm5v` multimodal projector (`clip` architecture) specification
    /// from this single-file GGUF: vision configuration plus the full validated tensor
    /// directory.
    pub fn extract_glm5v_mmproj_spec(&self) -> Result<Glm5MmprojSpec, GgufError> {
        // A single shard of a split projector is refused the same way the sharded path refuses
        // it: its tensor set and recorded offsets describe only part of the projector.
        if let Some(count) = self.opt_present_u64("split.count")?
            && count != 1
        {
            return Err(GgufError::LimitExceeded {
                field: "split.count",
                actual: count,
                limit: 1,
            });
        }
        extract_glm5v_mmproj_from(&self.metadata, |name| self.tensor(name))
    }

    fn opt_present_u64(&self, key: &'static str) -> Result<Option<u64>, GgufError> {
        meta_opt_u64(&self.metadata, key)
    }
}

/// Byte ranges of mapped shard pages are advised cold at this alignment so the advice stays
/// page-aligned on every supported OS page size (4 KiB x86 and 64 KiB aarch64).
#[cfg(target_os = "linux")]
const RELEASE_PAGE_ALIGN: NonZeroUsize = match NonZeroUsize::new(64 * 1024) {
    Some(align) => align,
    None => unreachable!(),
};

/// Window of a `map_len`-byte mapping to advise cold for the byte range `range`: both ends move
/// outward to multiples of `align`, and the end stops at the end of the mapping. An empty range,
/// or one that starts at or past the mapping's end, has no window (`0..0`).
#[cfg(target_os = "linux")]
fn cold_window(range: Range<usize>, map_len: usize, align: NonZeroUsize) -> Range<usize> {
    let align = align.get();
    let end = range.end.min(map_len);
    if end <= range.start {
        return 0..0;
    }
    range.start - (range.start % align)..end.next_multiple_of(align).min(map_len)
}

static NEXT_GGUF_MAP_ID: AtomicU64 = AtomicU64::new(1);

/// Non-Unix bounded fallback cap per shard when OS virtual memory mapping is unavailable (2 GiB).
#[cfg(not(unix))]
const MAX_FALLBACK_SHARD_MAP_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Read-only mapping of a single GGUF shard file (`PROT_READ, MAP_PRIVATE` on Unix).
///
/// On Linux the shard's file descriptor is retained for the mapping's lifetime so page-cache
/// advice (`advise_cold`) can address the file directly.
struct GgufShardMap {
    #[cfg(unix)]
    ptr: core::ptr::NonNull<u8>,
    #[cfg(unix)]
    len: usize,
    #[cfg(target_os = "linux")]
    file: File,
    #[cfg(not(unix))]
    bytes: Box<[u8]>,
}

/// How a file is about to be read, for [`GgufFile::advise_read_pattern`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadPattern {
    /// A few scattered reads: no readahead.
    Random,
    /// The kernel's default readahead.
    Normal,
}

impl ReadPattern {
    #[cfg(target_os = "linux")]
    fn fadvise_flag(self) -> libc::c_int {
        match self {
            Self::Random => libc::POSIX_FADV_RANDOM,
            Self::Normal => libc::POSIX_FADV_NORMAL,
        }
    }
}

/// The byte range `[start, end)` of whole `page_bytes` pages enclosing
/// `[offset, offset + len)`, clamped to `file_len`. `page_bytes` must be a power of two.
pub fn page_span(
    offset: u64,
    len: u64,
    page_bytes: u64,
    file_len: u64,
) -> Result<(u64, u64), GgufError> {
    if !page_bytes.is_power_of_two() {
        return Err(GgufError::SizeOverflow);
    }
    let end = offset.checked_add(len).ok_or(GgufError::SizeOverflow)?;
    let start = offset & !(page_bytes - 1);
    let end = end
        .checked_add(page_bytes - 1)
        .map(|v| v & !(page_bytes - 1))
        .ok_or(GgufError::SizeOverflow)?
        .min(file_len.max(end));
    Ok((start, end))
}

/// What the kernel is told about the pages of a tensor byte range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PageAdvice {
    WillNeed,
    NotNeeded,
}

// SAFETY: `GgufShardMap` represents an immutable `PROT_READ, MAP_PRIVATE` file mapping with no
// interior mutability, so sharing `&GgufShardMap` across threads and moving `GgufShardMap` across
// threads is safe.
#[cfg(unix)]
unsafe impl Send for GgufShardMap {}
#[cfg(unix)]
unsafe impl Sync for GgufShardMap {}

impl fmt::Debug for GgufShardMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GgufShardMap")
            .field("len", &self.as_bytes().len())
            .finish()
    }
}

impl GgufShardMap {
    /// # Safety
    ///
    /// The backing GGUF shard file on disk must not be concurrently modified or truncated while
    /// the returned `GgufShardMap` remains alive.
    unsafe fn from_gguf_file(gguf: GgufFile) -> Result<Self, GgufError> {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;

            let len = usize::try_from(gguf.file_len).map_err(|_| GgufError::SizeOverflow)?;
            if len > isize::MAX as usize {
                return Err(GgufError::SizeOverflow);
            }
            let current_len = gguf.file.metadata().map_err(GgufError::Io)?.len();
            if current_len < gguf.file_len {
                return Err(GgufError::TensorOutOfBounds {
                    tensor: "<truncated_shard>".to_owned(),
                    end: gguf.file_len,
                    file_len: current_len,
                });
            }
            if len == 0 {
                return Ok(Self {
                    ptr: core::ptr::NonNull::dangling(),
                    len: 0,
                    #[cfg(target_os = "linux")]
                    file: gguf.file,
                });
            }
            // SAFETY: `gguf.file` is a valid open descriptor of at least `len` bytes,
            // `1 <= len <= isize::MAX as usize`, offset `0` is page-aligned on every OS page size
            // (including 64 KiB pages), and `PROT_READ | MAP_PRIVATE` creates a read-only mapping.
            let raw = unsafe {
                libc::mmap(
                    core::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE,
                    gguf.file.as_raw_fd(),
                    0,
                )
            };
            if raw == libc::MAP_FAILED {
                return Err(GgufError::Io(std::io::Error::last_os_error()));
            }
            let ptr = core::ptr::NonNull::new(raw.cast::<u8>()).ok_or_else(|| {
                // SAFETY: `raw != MAP_FAILED` would only be null on a broken libc, so no valid
                // mapping exists to unmap.
                GgufError::Io(std::io::Error::other("mmap returned null pointer"))
            })?;
            Ok(Self {
                ptr,
                len,
                #[cfg(target_os = "linux")]
                file: gguf.file,
            })
        }
        #[cfg(not(unix))]
        {
            if gguf.file_len > MAX_FALLBACK_SHARD_MAP_BYTES {
                return Err(GgufError::LimitExceeded {
                    field: "shard_map_bytes",
                    actual: gguf.file_len,
                    limit: MAX_FALLBACK_SHARD_MAP_BYTES,
                });
            }
            let len = usize::try_from(gguf.file_len).map_err(|_| GgufError::SizeOverflow)?;
            if len > isize::MAX as usize {
                return Err(GgufError::SizeOverflow);
            }
            let mut guard = gguf
                .file
                .lock()
                .map_err(|_| GgufError::Io(std::io::Error::other("GGUF file mutex poisoned")))?;
            let current_len = guard.metadata().map_err(GgufError::Io)?.len();
            if current_len < gguf.file_len {
                return Err(GgufError::TensorOutOfBounds {
                    tensor: "<truncated_shard>".to_owned(),
                    end: gguf.file_len,
                    file_len: current_len,
                });
            }
            guard.seek(SeekFrom::Start(0)).map_err(GgufError::Io)?;
            let mut buf = vec![0u8; len];
            guard.read_exact(&mut buf).map_err(GgufError::Io)?;
            drop(guard);
            Ok(Self {
                bytes: buf.into_boxed_slice(),
            })
        }
    }

    /// Advises the OS that the clean page-cache pages backing `[start .. end)` inside this shard's
    /// mapping are no longer part of the hot working set.
    ///
    /// The range is expanded outward to 64 KiB boundaries (`cold_window`) and marked cold with
    /// `madvise(MADV_COLD)`; when that is unavailable, the clean pages are dropped from the page
    /// cache with `posix_fadvise(POSIX_FADV_DONTNEED)` on the retained file descriptor. Purely a
    /// caching hint: the mapping stays valid and every later read re-faults the identical on-disk
    /// bytes. Issued on Linux, where `MADV_COLD` exists; on any other system the call does nothing.
    fn advise_cold(&self, start: usize, end: usize) -> Result<(), GgufError> {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;

            let window = cold_window(start..end, self.len, RELEASE_PAGE_ALIGN);
            if window.is_empty() {
                return Ok(());
            }
            let start_aligned = window.start;
            let end_aligned = window.end;
            // SAFETY: `self.ptr` is a live `PROT_READ, MAP_PRIVATE` mapping of `self.len` bytes,
            // `start_aligned` is a multiple of 64 KiB (hence page-aligned) and
            // `end_aligned <= self.len`.
            let addr = unsafe { self.ptr.as_ptr().add(start_aligned) };
            // SAFETY: `addr` is page-aligned and inside the live mapping of `self.len` bytes.
            let advised = unsafe {
                libc::madvise(
                    addr.cast::<libc::c_void>(),
                    end_aligned - start_aligned,
                    libc::MADV_COLD,
                )
            };
            if advised == 0 {
                return Ok(());
            }
            let off = libc::off_t::try_from(start_aligned).map_err(|_| GgufError::SizeOverflow)?;
            let flen = libc::off_t::try_from(end_aligned - start_aligned)
                .map_err(|_| GgufError::SizeOverflow)?;
            // SAFETY: `fd` is a valid open descriptor and `[off .. off + flen)` lies within the
            // file (the mapping covers the whole file from offset zero).
            let dropped = unsafe {
                libc::posix_fadvise(self.file.as_raw_fd(), off, flen, libc::POSIX_FADV_DONTNEED)
            };
            if dropped == 0 {
                return Ok(());
            }
            // `posix_fadvise` returns its error number directly without setting `errno`.
            Err(GgufError::Io(std::io::Error::from_raw_os_error(dropped)))
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (start, end);
            Ok(())
        }
    }

    /// Full read-only byte view of the mapped GGUF shard.
    #[must_use]
    fn as_bytes(&self) -> &[u8] {
        #[cfg(unix)]
        {
            if self.len == 0 {
                &[]
            } else {
                // SAFETY: `self.ptr` points to a live `PROT_READ, MAP_PRIVATE` mapping of
                // `self.len` bytes (`self.len <= isize::MAX as usize`) valid until `Drop`, and
                // `from_gguf_file`'s caller guaranteed the underlying file is immutable while mapped.
                unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
            }
        }
        #[cfg(not(unix))]
        {
            &self.bytes
        }
    }
}

impl AsRef<[u8]> for GgufShardMap {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

#[cfg(unix)]
impl Drop for GgufShardMap {
    fn drop(&mut self) {
        if self.len > 0 {
            // SAFETY: `self.ptr` and `self.len` came from a successful `libc::mmap` in
            // `GgufShardMap::from_gguf_file`.
            unsafe {
                let _ = libc::munmap(self.ptr.as_ptr().cast::<libc::c_void>(), self.len);
            }
        }
    }
}

/// Validated, provenance-stamped handle to one tensor's byte range inside a [`ShardedGgufMap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MappedTensorSlice {
    map_id: u64,
    shard_idx: usize,
    start: usize,
    end: usize,
    ggml_type: GgmlType,
}

impl MappedTensorSlice {
    #[must_use]
    pub const fn shard_index(self) -> usize {
        self.shard_idx
    }

    #[must_use]
    pub const fn byte_offset(self) -> usize {
        self.start
    }

    #[must_use]
    pub const fn ggml_type(self) -> GgmlType {
        self.ggml_type
    }

    #[must_use]
    pub const fn byte_len(self) -> usize {
        self.end - self.start
    }
}

/// Provenance-stamped, move-only set of read-only [`DevicePtr`] registrations covering every shard
/// of a [`ShardedGgufMap`] in a [`DeviceAllocator`]'s address space.
///
/// Dropping without calling [`unregister`](Self::unregister) leaves the host registrations and
/// their memory-plan charges pinned for the allocator's lifetime — `unregister` is the only
/// release path, so keep the value alive until every consumer of its pointers is done.
#[derive(Debug)]
pub struct RegisteredGgufShards {
    map_id: u64,
    shard_ptrs: Vec<DevicePtr>,
}

impl RegisteredGgufShards {
    /// Registered read-only [`DevicePtr`] for each mapped shard in shard order.
    #[must_use]
    pub fn shard_ptrs(&self) -> &[DevicePtr] {
        &self.shard_ptrs
    }

    /// Unregisters every shard from `allocator` in reverse registration order.
    pub fn unregister<A: DeviceAllocator>(self, allocator: &mut A) -> Result<(), BackendError> {
        match unregister_shard_ptrs(allocator, self.shard_ptrs.into_iter().rev()) {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

/// Unregisters shard pointers in order, continuing past failures, and returns the first
/// unregister error so a leaked registration is never reported as success.
fn unregister_shard_ptrs<A: DeviceAllocator, I: IntoIterator<Item = DevicePtr>>(
    allocator: &mut A,
    ptrs: I,
) -> Option<BackendError> {
    let mut first_err = None;
    for ptr in ptrs {
        if let Err(err) = allocator.unregister_host(ptr)
            && first_err.is_none()
        {
            first_err = Some(err);
        }
    }
    first_err
}

/// Zero-copy read-only virtual memory mapping across all shards of a [`ShardedGgufFile`].
///
/// Tensor payloads remain backed directly by the OS page cache (`MAP_PRIVATE, PROT_READ`) with
/// zero duplication into anonymous heap allocations, enabling 188+ GiB multi-shard checkpoints to
/// execute in place from NVMe when host free RAM is smaller than the total checkpoint size.
#[derive(Debug)]
pub struct ShardedGgufMap {
    map_id: u64,
    shards: Vec<Arc<GgufShardMap>>,
    tensors: Vec<GgufTensorInfo>,
    /// Maps tensor name -> `(MappedTensorSlice, unified_tensor_index)`.
    tensor_map: HashMap<String, (MappedTensorSlice, usize)>,
    mapped_bytes: u64,
}

impl ShardedGgufMap {
    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    #[must_use]
    pub const fn mapped_bytes(&self) -> u64 {
        self.mapped_bytes
    }

    #[must_use]
    pub fn tensors(&self) -> &[GgufTensorInfo] {
        &self.tensors
    }

    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensor_map
            .get(name)
            .map(|&(_, idx)| &self.tensors[idx])
    }

    /// Resolves a validated [`MappedTensorSlice`] handle for `name` in O(1) setup time so hot
    /// inference loops can borrow tensor bytes via [`Self::bytes`] without hash lookups.
    pub fn tensor_slice(&self, name: &str) -> Result<MappedTensorSlice, GgufError> {
        self.tensor_map
            .get(name)
            .map(|&(loc, _)| loc)
            .ok_or_else(|| GgufError::MissingTensor(name.to_owned()))
    }

    /// Borrows the raw encoded bytes for `slice` in O(1) without hash lookup or heap allocation.
    pub fn bytes(&self, slice: MappedTensorSlice) -> Result<&[u8], GgufError> {
        if slice.map_id != self.map_id {
            return Err(GgufError::ForeignTensorSlice);
        }
        let shard = self
            .shards
            .get(slice.shard_idx)
            .ok_or(GgufError::ForeignTensorSlice)?;
        shard
            .as_bytes()
            .get(slice.start..slice.end)
            .ok_or(GgufError::ForeignTensorSlice)
    }

    /// Borrows the raw encoded bytes for `name` directly from its mapped shard.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], GgufError> {
        let loc = self.tensor_slice(name)?;
        self.bytes(loc)
    }

    /// Wraps mapped shard `shard_idx` as a reference-counted [`SharedHostRegion`] suitable for
    /// zero-copy [`DeviceAllocator::register_host`] pinning without copying bytes.
    pub fn shard_region(&self, shard_idx: usize) -> Result<SharedHostRegion, BackendError> {
        let shard = self
            .shards
            .get(shard_idx)
            .ok_or(BackendError::InvalidCapability(
                "GGUF shard index out of bounds",
            ))?;
        let cloned: Arc<GgufShardMap> = Arc::clone(shard);
        let dyn_owner: Arc<dyn AsRef<[u8]> + Send + Sync> = cloned;
        SharedHostRegion::from_arc(dyn_owner)
    }

    /// Registers every mapped shard read-only into `allocator` via [`DeviceAllocator::register_host`].
    ///
    /// Fails loudly without fallback if any shard region resolution or registration fails, or a
    /// registration returns a writable / size-mismatched [`DevicePtr`], unregistering the
    /// rejected shard and any earlier shards before returning; the rollback continues past an
    /// unregister failure so no registration is silently abandoned, and its first error is
    /// reported in place of the original error.
    pub fn register_shards<A: DeviceAllocator>(
        &self,
        allocator: &mut A,
    ) -> Result<RegisteredGgufShards, BackendError> {
        let mut shard_ptrs = Vec::with_capacity(self.shards.len());
        for (idx, shard) in self.shards.iter().enumerate() {
            let expected_len = shard.as_bytes().len();
            let region = match self.shard_region(idx) {
                Ok(region) => region,
                Err(err) => {
                    return Err(unregister_shard_ptrs(
                        allocator,
                        core::mem::take(&mut shard_ptrs).into_iter().rev(),
                    )
                    .unwrap_or(err));
                }
            };
            let (rejected_ptr, reported) = match allocator.register_host(region) {
                Ok(ptr) if ptr.is_read_only() && ptr.byte_len() == expected_len => {
                    shard_ptrs.push(ptr);
                    continue;
                }
                Ok(ptr) => (
                    Some(ptr),
                    BackendError::InvalidCapability(
                        "register_host on GGUF shard must return a read-only DevicePtr of exact shard length",
                    ),
                ),
                Err(err) => (None, err),
            };
            return Err(unregister_shard_ptrs(
                allocator,
                rejected_ptr
                    .into_iter()
                    .chain(core::mem::take(&mut shard_ptrs).into_iter().rev()),
            )
            .unwrap_or(reported));
        }
        Ok(RegisteredGgufShards {
            map_id: self.map_id,
            shard_ptrs,
        })
    }

    /// Resolves a read-only sub-sliced [`DevicePtr`] for `slice` within `registered`, rejecting
    /// handles from any other [`ShardedGgufMap`]. `registered` must have been produced against
    /// the same allocator instance it is resolved through: a registration from another allocator
    /// resolves here but fails later at launch or readback with that allocator's
    /// unknown-allocation error.
    pub fn registered_tensor_ptr(
        &self,
        registered: &RegisteredGgufShards,
        slice: MappedTensorSlice,
    ) -> Result<DevicePtr, BackendError> {
        if registered.map_id != self.map_id || slice.map_id != self.map_id {
            return Err(BackendError::InvalidCapability(
                "foreign MappedTensorSlice or RegisteredGgufShards passed to ShardedGgufMap",
            ));
        }
        let shard_ptr =
            *registered
                .shard_ptrs
                .get(slice.shard_idx)
                .ok_or(BackendError::InvalidCapability(
                    "registered GGUF shard index out of bounds",
                ))?;
        shard_ptr.slice(slice.start, slice.byte_len())
    }

    /// Advises the OS that the clean page-cache pages backing `slices` are no longer part of the
    /// hot working set: each slice's byte range is expanded outward to 64 KiB boundaries and
    /// marked cold (`madvise(MADV_COLD)`), falling back to `posix_fadvise(POSIX_FADV_DONTNEED)`
    /// when `madvise` is unavailable. Purely a caching hint — the mapping stays valid and every
    /// later read observes the identical on-disk bytes — so results are unaffected either way.
    /// Every slice's provenance is checked on every platform; the advice itself is issued on
    /// Linux only.
    pub fn advise_cold_ranges(&self, slices: &[MappedTensorSlice]) -> Result<(), GgufError> {
        for slice in slices {
            if slice.map_id != self.map_id {
                return Err(GgufError::ForeignTensorSlice);
            }
            let shard = self
                .shards
                .get(slice.shard_idx)
                .ok_or(GgufError::ForeignTensorSlice)?;
            shard.advise_cold(slice.start, slice.end)?;
        }
        Ok(())
    }
}

/// Unified single-file or multi-shard GGUF v3 checkpoint reader (`*-00001-of-0000N.gguf`).
///
/// Metadata is served from shard 0, while tensor directory lookup and positional reads
/// (`read_tensor_slice_at`) route transparently to the owning shard without copying.
#[derive(Debug)]
pub struct ShardedGgufFile {
    shards: Vec<GgufFile>,
    tensors: Vec<GgufTensorInfo>,
    /// Maps tensor name -> `(shard_index, index_in_unified_tensors)`.
    tensor_map: HashMap<String, (usize, usize)>,
}

impl ShardedGgufFile {
    /// Opens a single `.gguf` file or automatically discovers and validates all sibling shards
    /// when `split.count > 1`.
    pub fn open(path: &Path) -> Result<Self, GgufError> {
        let initial = GgufFile::open(path)?;
        let split_count_opt = initial.opt_present_u64("split.count")?;
        let split_count = match split_count_opt {
            None => 1usize,
            Some(0) => return Err(GgufError::InvalidMetadataValue("split.count")),
            Some(n) if n > MAX_GGUF_SHARDS as u64 => {
                return Err(GgufError::LimitExceeded {
                    field: "split.count",
                    actual: n,
                    limit: MAX_GGUF_SHARDS as u64,
                });
            }
            Some(n) => n as usize,
        };

        let shards = if split_count == 1 {
            vec![initial]
        } else {
            let initial_no = initial
                .opt_present_u64("split.no")?
                .ok_or(GgufError::MissingMetadata("split.no"))?;
            let (prefix, file_shard_1based, file_total) = parse_shard_filename(path)?;
            if file_total != split_count {
                return Err(GgufError::InvalidShard {
                    path: path.to_path_buf(),
                    reason: "filename shard count does not match split.count metadata",
                });
            }
            if initial_no.checked_add(1) != Some(file_shard_1based as u64) {
                return Err(GgufError::InvalidShard {
                    path: path.to_path_buf(),
                    reason: "filename shard index does not match split.no metadata",
                });
            }
            let parent = path.parent().unwrap_or_else(|| Path::new(""));
            let mut initial_opt = Some(initial);
            let mut opened = Vec::with_capacity(split_count);
            for idx in 0..split_count {
                let shard = if idx == initial_no as usize {
                    initial_opt.take().ok_or_else(|| GgufError::InvalidShard {
                        path: path.to_path_buf(),
                        reason: "duplicate initial shard index",
                    })?
                } else {
                    let shard_name = format!("{prefix}-{:05}-of-{:05}.gguf", idx + 1, split_count);
                    let shard_path = parent.join(shard_name);
                    let s = GgufFile::open(&shard_path)?;
                    if s.opt_present_u64("split.count")? != Some(split_count as u64) {
                        return Err(GgufError::InvalidShard {
                            path: shard_path,
                            reason: "sibling shard split.count mismatch",
                        });
                    }
                    if s.opt_present_u64("split.no")? != Some(idx as u64) {
                        return Err(GgufError::InvalidShard {
                            path: shard_path,
                            reason: "sibling shard split.no mismatch",
                        });
                    }
                    s
                };
                opened.push(shard);
            }
            opened
        };

        let total_tensors: usize = shards
            .iter()
            .try_fold(0usize, |acc, s| acc.checked_add(s.tensors().len()))
            .ok_or(GgufError::SizeOverflow)?;
        for shard in &shards {
            if let Some(expected_total) = shard.opt_present_u64("split.tensors.count")?
                && expected_total != total_tensors as u64
            {
                return Err(GgufError::InvalidShard {
                    path: path.to_path_buf(),
                    reason: "total tensor count across shards does not match split.tensors.count",
                });
            }
        }

        let mut tensors = Vec::with_capacity(total_tensors);
        let mut tensor_map = HashMap::with_capacity(total_tensors);
        for (shard_idx, shard) in shards.iter().enumerate() {
            for info in shard.tensors() {
                let unified_idx = tensors.len();
                if tensor_map
                    .insert(info.name().to_owned(), (shard_idx, unified_idx))
                    .is_some()
                {
                    return Err(GgufError::DuplicateTensorName(info.name().to_owned()));
                }
                tensors.push(info.clone());
            }
        }

        Ok(Self {
            shards,
            tensors,
            tensor_map,
        })
    }

    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Unwraps a single-file `ShardedGgufFile` into its underlying `GgufFile` without re-opening
    /// or re-parsing disk headers, returning `Err(self)` when the checkpoint spans multiple shards.
    pub fn into_single_shard(mut self) -> Result<GgufFile, Self> {
        if self.shards.len() == 1 {
            Ok(self.shards.remove(0))
        } else {
            Err(self)
        }
    }

    /// Reads a metadata string array from shard 0 under explicit entry and byte caps.
    pub fn read_string_array(
        &mut self,
        key: &'static str,
        max_entries: usize,
        max_total_bytes: usize,
    ) -> Result<Vec<String>, GgufError> {
        self.shards[0].read_string_array(key, max_entries, max_total_bytes)
    }

    /// Reads an optional metadata `i32` array from shard 0 under `max_entries`.
    pub fn read_i32_array(
        &mut self,
        key: &'static str,
        max_entries: usize,
    ) -> Result<Option<Vec<i32>>, GgufError> {
        self.shards[0].read_i32_array(key, max_entries)
    }

    #[must_use]
    pub fn metadata(&self) -> &HashMap<String, GgufValue> {
        self.shards[0].metadata()
    }

    /// Returns the validated GGUF `general.architecture` metadata string from shard 0.
    pub fn architecture(&self) -> Result<&str, GgufError> {
        self.shards[0].architecture()
    }

    #[must_use]
    pub fn tensors(&self) -> &[GgufTensorInfo] {
        &self.tensors
    }

    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensor_map
            .get(name)
            .map(|&(_, idx)| &self.tensors[idx])
    }

    #[must_use]
    pub fn tensor_shard_index(&self, name: &str) -> Option<usize> {
        self.tensor_map.get(name).map(|&(shard_idx, _)| shard_idx)
    }

    /// Thread-safe, zero-seek positional read routed to the shard owning `tensor_name`.
    pub fn read_tensor_slice_at(
        &self,
        tensor_name: &str,
        rel_byte_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), GgufError> {
        self.owning_shard(tensor_name)?
            .read_tensor_slice_at(tensor_name, rel_byte_offset, dst)
    }

    /// Read-ahead hint for a tensor byte range, routed to the shard owning `tensor_name`
    /// (`GgufFile::advise_tensor_slice_willneed`).
    pub fn advise_tensor_slice_willneed(
        &self,
        tensor_name: &str,
        rel_byte_offset: u64,
        len: u64,
    ) -> Result<(), GgufError> {
        self.owning_shard(tensor_name)?
            .advise_tensor_slice_willneed(tensor_name, rel_byte_offset, len)
    }

    /// Read-pattern advice for every shard (`GgufFile::advise_read_pattern`).
    pub fn advise_read_pattern(&self, pattern: ReadPattern) {
        for shard in &self.shards {
            shard.advise_read_pattern(pattern);
        }
    }

    /// Page-widened drop advice for a tensor byte range, routed to the shard owning
    /// `tensor_name` (`GgufFile::advise_tensor_pages_dontneed`).
    pub fn advise_tensor_pages_dontneed(
        &self,
        tensor_name: &str,
        rel_byte_offset: u64,
        len: u64,
        page_bytes: u64,
    ) -> Result<(), GgufError> {
        self.owning_shard(tensor_name)?
            .advise_tensor_pages_dontneed(tensor_name, rel_byte_offset, len, page_bytes)
    }

    /// Tells the kernel the pages of a tensor byte range that a read brought into the page
    /// cache are not needed again (`GgufFile::advise_tensor_slice_dontneed`).
    pub fn advise_tensor_slice_dontneed(
        &self,
        tensor_name: &str,
        rel_byte_offset: u64,
        len: u64,
    ) -> Result<(), GgufError> {
        self.owning_shard(tensor_name)?
            .advise_tensor_slice_dontneed(tensor_name, rel_byte_offset, len)
    }

    fn owning_shard(&self, tensor_name: &str) -> Result<&GgufFile, GgufError> {
        let &(shard_idx, _) = self
            .tensor_map
            .get(tensor_name)
            .ok_or_else(|| GgufError::MissingTensor(tensor_name.to_owned()))?;
        Ok(&self.shards[shard_idx])
    }

    /// Reads an exact tensor byte range into `dst`.
    pub fn read_tensor_slice(
        &mut self,
        tensor_name: &str,
        rel_byte_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), GgufError> {
        self.read_tensor_slice_at(tensor_name, rel_byte_offset, dst)
    }

    /// Reads an entire tensor's raw encoded bytes under an explicit `max_bytes` cap.
    pub fn read_tensor_bytes(
        &mut self,
        tensor_name: &str,
        max_bytes: u64,
    ) -> Result<Vec<u8>, GgufError> {
        let &(shard_idx, _) = self
            .tensor_map
            .get(tensor_name)
            .ok_or_else(|| GgufError::MissingTensor(tensor_name.to_owned()))?;
        self.shards[shard_idx].read_tensor_bytes(tensor_name, max_bytes)
    }

    /// Reads and dequantizes a dense tensor into `Vec<f32>`.
    pub fn read_tensor_f32(
        &mut self,
        tensor_name: &str,
        expected_dims: &[u64],
    ) -> Result<Vec<f32>, GgufError> {
        let &(shard_idx, _) = self
            .tensor_map
            .get(tensor_name)
            .ok_or_else(|| GgufError::MissingTensor(tensor_name.to_owned()))?;
        self.shards[shard_idx].read_tensor_f32(tensor_name, expected_dims)
    }

    /// Extracts a validated Qwen3.8 (`qwen35`) `ModelConfig` across all shards.
    pub fn extract_qwen35_config(&self) -> Result<ModelConfig, GgufError> {
        extract_qwen35_config_from(self.metadata(), |name| self.tensor(name))
    }

    /// Extracts a validated Qwen3-Next MoE (`qwen3next`) `Qwen3NextConfig` across all shards.
    pub fn extract_qwen3next_config(&self) -> Result<Qwen3NextConfig, GgufError> {
        extract_qwen3next_config_from(self.metadata(), |name| self.tensor(name))
    }

    /// Extracts a validated Qwen4 MoE (`qwen4exp`) `Qwen4Config` across all shards.
    pub fn extract_qwen4_config(&self) -> Result<Qwen4Config, GgufError> {
        extract_qwen4_config_from(self.metadata(), |name| self.tensor(name))
    }

    /// Converts all shards into read-only virtual memory mappings ([`ShardedGgufMap`]), validating
    /// every tensor's byte range against its owning shard mapping. On Linux each shard's open file
    /// descriptor is retained for page-cache advice for the mapping's lifetime.
    ///
    /// # Safety
    ///
    /// Because Unix file-backed `mmap` (`PROT_READ | MAP_PRIVATE`) exposes clean OS page-cache
    /// pages directly as `&[u8]` slices, the caller must guarantee that none of the backing shard
    /// files on disk are concurrently modified or truncated by this process or any external
    /// process while the returned [`ShardedGgufMap`] remains alive.
    pub unsafe fn into_read_only_map(mut self) -> Result<ShardedGgufMap, GgufError> {
        let map_id = NEXT_GGUF_MAP_ID.fetch_add(1, Ordering::Relaxed);
        let mut data_offsets = Vec::with_capacity(self.shards.len());
        let mut mapped_bytes: u64 = 0;
        for shard in &self.shards {
            mapped_bytes = mapped_bytes
                .checked_add(shard.file_len())
                .ok_or(GgufError::SizeOverflow)?;
            data_offsets.push(shard.data_offset());
        }
        let mut mapped_shards = Vec::with_capacity(self.shards.len());
        for shard in core::mem::take(&mut self.shards) {
            // SAFETY: Upheld by caller of `into_read_only_map`.
            mapped_shards.push(Arc::new(unsafe { GgufShardMap::from_gguf_file(shard) }?));
        }

        let mut resolved_map = HashMap::with_capacity(self.tensor_map.len());
        for (name, (shard_idx, unified_idx)) in self.tensor_map {
            let info = self
                .tensors
                .get(unified_idx)
                .ok_or(GgufError::SizeOverflow)?;
            let data_offset = *data_offsets.get(shard_idx).ok_or(GgufError::SizeOverflow)?;
            let abs_start_u64 = data_offset
                .checked_add(info.data_rel_offset())
                .ok_or(GgufError::SizeOverflow)?;
            let abs_end_u64 = abs_start_u64
                .checked_add(info.byte_len())
                .ok_or(GgufError::SizeOverflow)?;
            let start = usize::try_from(abs_start_u64).map_err(|_| GgufError::SizeOverflow)?;
            let end = usize::try_from(abs_end_u64).map_err(|_| GgufError::SizeOverflow)?;
            let shard_len = mapped_shards
                .get(shard_idx)
                .ok_or(GgufError::SizeOverflow)?
                .as_bytes()
                .len();
            if start > end || end > shard_len {
                return Err(GgufError::TensorOutOfBounds {
                    tensor: name,
                    end: abs_end_u64,
                    file_len: shard_len as u64,
                });
            }
            let slice = MappedTensorSlice {
                map_id,
                shard_idx,
                start,
                end,
                ggml_type: info.ggml_type(),
            };
            resolved_map.insert(name, (slice, unified_idx));
        }

        Ok(ShardedGgufMap {
            map_id,
            shards: mapped_shards,
            tensors: self.tensors,
            tensor_map: resolved_map,
            mapped_bytes,
        })
    }

    /// Extracts a validated GLM-5.3-Flash (`glm5-next`) `Glm5Config` across all shards.
    pub fn extract_glm5_config(&self) -> Result<Glm5Config, GgufError> {
        extract_glm5_config_from(self.metadata(), |name| self.tensor(name))
    }

    /// Extracts a validated `glm5v` multimodal projector (`clip` architecture) specification
    /// from this GGUF: vision configuration plus the full validated tensor directory. A
    /// projector split across several shard files is refused: its tensors would carry no shard
    /// identity, so their recorded payload offsets would be ambiguous.
    pub fn extract_glm5v_mmproj_spec(&self) -> Result<Glm5MmprojSpec, GgufError> {
        if self.shards.len() != 1 {
            return Err(GgufError::LimitExceeded {
                field: "split.count",
                actual: self.shards.len() as u64,
                limit: 1,
            });
        }
        extract_glm5v_mmproj_from(self.metadata(), |name| self.tensor(name))
    }
}

fn parse_shard_filename(path: &Path) -> Result<(String, usize, usize), GgufError> {
    let fname =
        path.file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| GgufError::InvalidShard {
                path: path.to_path_buf(),
                reason: "non-UTF8 or missing shard filename",
            })?;
    let stem = fname
        .strip_suffix(".gguf")
        .ok_or_else(|| GgufError::InvalidShard {
            path: path.to_path_buf(),
            reason: "sharded GGUF filename must end with .gguf",
        })?;
    // Canonical suffix: `-NNNNN-of-MMMMM` (15 ASCII bytes).
    if stem.len() <= 15 {
        return Err(GgufError::InvalidShard {
            path: path.to_path_buf(),
            reason: "sharded GGUF filename must end with -NNNNN-of-MMMMM.gguf",
        });
    }
    let split_at = stem.len() - 15;
    if !stem.is_char_boundary(split_at) {
        return Err(GgufError::InvalidShard {
            path: path.to_path_buf(),
            reason: "sharded GGUF filename must end with -NNNNN-of-MMMMM.gguf",
        });
    }
    let (prefix, suffix) = stem.split_at(split_at);
    let bytes = suffix.as_bytes();
    if bytes[0] != b'-' || &bytes[6..10] != b"-of-" {
        return Err(GgufError::InvalidShard {
            path: path.to_path_buf(),
            reason: "sharded GGUF filename must end with -NNNNN-of-MMMMM.gguf",
        });
    }
    let idx_str = &suffix[1..6];
    let tot_str = &suffix[10..15];
    if !idx_str.bytes().all(|b| b.is_ascii_digit()) || !tot_str.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(GgufError::InvalidShard {
            path: path.to_path_buf(),
            reason: "shard index and total must be 5 ASCII digits",
        });
    }
    let idx: usize = idx_str.parse().map_err(|_| GgufError::InvalidShard {
        path: path.to_path_buf(),
        reason: "invalid shard index",
    })?;
    let total: usize = tot_str.parse().map_err(|_| GgufError::InvalidShard {
        path: path.to_path_buf(),
        reason: "invalid shard count",
    })?;
    if idx == 0 || total == 0 || idx > total {
        return Err(GgufError::InvalidShard {
            path: path.to_path_buf(),
            reason: "shard index must be in 1..=total",
        });
    }
    Ok((prefix.to_owned(), idx, total))
}

fn read_mrope_section_from(
    metadata: &HashMap<String, GgufValue>,
    key: &'static str,
    rotary_dim: usize,
) -> Result<[usize; 3], GgufError> {
    match metadata.get(key) {
        Some(GgufValue::Array(items)) => {
            let valid_len = items.len() == 3 || (items.len() == 4 && items[3].as_u64() == Some(0));
            if !valid_len {
                return Err(GgufError::InvalidMetadataValue(key));
            }
            let parse = |idx: usize| -> Result<usize, GgufError> {
                let raw = items[idx]
                    .as_u64()
                    .ok_or(GgufError::InvalidMetadataValue(key))?;
                usize::try_from(raw).map_err(|_| GgufError::InvalidMetadataValue(key))
            };
            Ok([parse(0)?, parse(1)?, parse(2)?])
        }
        Some(_) => Err(GgufError::InvalidMetadataValue(key)),
        None => Ok([rotary_dim / 2, 0, 0]),
    }
}

fn meta_req_usize(
    metadata: &HashMap<String, GgufValue>,
    key: &'static str,
) -> Result<usize, GgufError> {
    let v = metadata
        .get(key)
        .ok_or(GgufError::MissingMetadata(key))?
        .as_u64()
        .ok_or(GgufError::InvalidMetadataValue(key))?;
    usize::try_from(v).map_err(|_| GgufError::InvalidMetadataValue(key))
}

fn meta_req_u64(
    metadata: &HashMap<String, GgufValue>,
    key: &'static str,
) -> Result<u64, GgufError> {
    metadata
        .get(key)
        .ok_or(GgufError::MissingMetadata(key))?
        .as_u64()
        .ok_or(GgufError::InvalidMetadataValue(key))
}

fn meta_opt_u64(
    metadata: &HashMap<String, GgufValue>,
    key: &'static str,
) -> Result<Option<u64>, GgufError> {
    match metadata.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or(GgufError::InvalidMetadataValue(key)),
    }
}

fn meta_req_uniform_usize(
    metadata: &HashMap<String, GgufValue>,
    key: &'static str,
) -> Result<usize, GgufError> {
    match metadata.get(key).ok_or(GgufError::MissingMetadata(key))? {
        GgufValue::Array(items) => {
            if items.is_empty() {
                return Err(GgufError::InvalidMetadataValue(key));
            }
            let first = items[0]
                .as_u64()
                .ok_or(GgufError::InvalidMetadataValue(key))?;
            for item in &items[1..] {
                if item.as_u64() != Some(first) {
                    return Err(GgufError::InvalidMetadataValue(key));
                }
            }
            usize::try_from(first).map_err(|_| GgufError::InvalidMetadataValue(key))
        }
        other => {
            let v = other.as_u64().ok_or(GgufError::InvalidMetadataValue(key))?;
            usize::try_from(v).map_err(|_| GgufError::InvalidMetadataValue(key))
        }
    }
}

fn meta_req_uniform_usize_or_arr(
    metadata: &HashMap<String, GgufValue>,
    key: &'static str,
    expected_len: usize,
) -> Result<usize, GgufError> {
    match metadata.get(key).ok_or(GgufError::MissingMetadata(key))? {
        GgufValue::Array(items) => {
            if items.is_empty() || items.len() != expected_len {
                return Err(GgufError::InvalidMetadataValue(key));
            }
            let first = items[0]
                .as_u64()
                .ok_or(GgufError::InvalidMetadataValue(key))?;
            for item in &items[1..] {
                if item.as_u64() != Some(first) {
                    return Err(GgufError::InvalidMetadataValue(key));
                }
            }
            usize::try_from(first).map_err(|_| GgufError::InvalidMetadataValue(key))
        }
        other => {
            let v = other.as_u64().ok_or(GgufError::InvalidMetadataValue(key))?;
            usize::try_from(v).map_err(|_| GgufError::InvalidMetadataValue(key))
        }
    }
}

fn meta_req_u64_array(
    metadata: &HashMap<String, GgufValue>,
    key: &'static str,
) -> Result<Vec<u64>, GgufError> {
    let GgufValue::Array(items) = metadata.get(key).ok_or(GgufError::MissingMetadata(key))? else {
        return Err(GgufError::InvalidMetadataValue(key));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(item.as_u64().ok_or(GgufError::InvalidMetadataValue(key))?);
    }
    Ok(out)
}

fn meta_opt_bool_array(
    metadata: &HashMap<String, GgufValue>,
    key: &'static str,
) -> Result<Option<Vec<bool>>, GgufError> {
    let Some(entry) = metadata.get(key) else {
        return Ok(None);
    };
    let GgufValue::Array(items) = entry else {
        return Err(GgufError::InvalidMetadataValue(key));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match *item {
            GgufValue::Bool(b) => out.push(b),
            _ => return Err(GgufError::InvalidMetadataValue(key)),
        }
    }
    Ok(Some(out))
}

fn meta_opt_usize(
    metadata: &HashMap<String, GgufValue>,
    key: &'static str,
) -> Result<Option<usize>, GgufError> {
    match meta_opt_u64(metadata, key)? {
        None => Ok(None),
        Some(v) => usize::try_from(v)
            .map(Some)
            .map_err(|_| GgufError::InvalidMetadataValue(key)),
    }
}

fn meta_req_f64(
    metadata: &HashMap<String, GgufValue>,
    key: &'static str,
) -> Result<f64, GgufError> {
    metadata
        .get(key)
        .ok_or(GgufError::MissingMetadata(key))?
        .as_f64()
        .ok_or(GgufError::InvalidMetadataValue(key))
}

fn read_architecture_meta(metadata: &HashMap<String, GgufValue>) -> Result<&str, GgufError> {
    match metadata.get("general.architecture") {
        None => Err(GgufError::MissingMetadata("general.architecture")),
        Some(val) => val
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or(GgufError::InvalidMetadataValue("general.architecture")),
    }
}

fn extract_qwen35_config_from<'a>(
    metadata: &HashMap<String, GgufValue>,
    lookup_tensor: impl Fn(&str) -> Option<&'a GgufTensorInfo>,
) -> Result<ModelConfig, GgufError> {
    let arch = read_architecture_meta(metadata)?;
    if arch != "qwen35" {
        return Err(GgufError::UnsupportedArchitecture(arch.to_owned()));
    }

    let block_count = meta_req_usize(metadata, "qwen35.block_count")?;
    if block_count > MAX_MODEL_LAYERS {
        return Err(GgufError::LimitExceeded {
            field: "qwen35.block_count",
            actual: block_count as u64,
            limit: MAX_MODEL_LAYERS as u64,
        });
    }
    let mtp_layers = meta_opt_usize(metadata, "qwen35.nextn_predict_layers")?.unwrap_or(0);
    if mtp_layers >= block_count {
        return Err(GgufError::InvalidMetadataValue(
            "qwen35.nextn_predict_layers >= qwen35.block_count",
        ));
    }
    let trunk_layers = block_count - mtp_layers;

    let hidden_size = meta_req_usize(metadata, "qwen35.embedding_length")?;
    let intermediate_size = meta_req_usize(metadata, "qwen35.feed_forward_length")?;
    let max_pos = meta_req_usize(metadata, "qwen35.context_length")?;
    let q_heads = meta_req_usize(metadata, "qwen35.attention.head_count")?;
    let kv_heads = meta_req_usize(metadata, "qwen35.attention.head_count_kv")?;
    let head_dim = meta_req_usize(metadata, "qwen35.attention.key_length")?;
    if let Some(val_dim) = meta_opt_usize(metadata, "qwen35.attention.value_length")?
        && val_dim != head_dim
    {
        return Err(GgufError::InvalidMetadataValue(
            "qwen35.attention.value_length != qwen35.attention.key_length",
        ));
    }
    let rms_norm_eps = meta_req_f64(metadata, "qwen35.attention.layer_norm_rms_epsilon")? as f32;

    let rope_theta = meta_req_f64(metadata, "qwen35.rope.freq_base")?;
    let rotary_dim = meta_req_usize(metadata, "qwen35.rope.dimension_count")?;
    let mrope_section =
        read_mrope_section_from(metadata, "qwen35.rope.dimension_sections", rotary_dim)?;

    let conv_kernel = meta_req_usize(metadata, "qwen35.ssm.conv_kernel")?;
    let state_size = meta_req_usize(metadata, "qwen35.ssm.state_size")?;
    let group_count = meta_req_usize(metadata, "qwen35.ssm.group_count")?;
    let dt_rank = meta_req_usize(metadata, "qwen35.ssm.time_step_rank")?;
    let value_head_dim = match meta_opt_usize(metadata, "qwen35.ssm.inner_size")? {
        Some(inner_size) => {
            if dt_rank == 0 || inner_size == 0 || !inner_size.is_multiple_of(dt_rank) {
                return Err(GgufError::InvalidMetadataValue("qwen35.ssm.inner_size"));
            }
            inner_size / dt_rank
        }
        None => state_size,
    };

    let full_attn_interval =
        meta_opt_usize(metadata, "qwen35.full_attention_interval")?.unwrap_or(4);
    if full_attn_interval == 0 {
        return Err(GgufError::InvalidMetadataValue(
            "qwen35.full_attention_interval must be > 0",
        ));
    }

    let mut layer_kinds = Vec::with_capacity(trunk_layers);
    for i in 0..trunk_layers {
        if (i + 1).is_multiple_of(full_attn_interval) {
            layer_kinds.push(LayerKind::FullAttention);
        } else {
            layer_kinds.push(LayerKind::LinearAttention);
        }
    }

    let vocab_u64 = match meta_opt_u64(metadata, "qwen35.vocab_size")? {
        Some(v) if v > 0 => v,
        Some(_) => return Err(GgufError::InvalidMetadataValue("qwen35.vocab_size")),
        None => lookup_tensor("output.weight")
            .and_then(|t| t.dims().get(1).copied())
            .or_else(|| lookup_tensor("token_embd.weight").and_then(|t| t.dims().get(1).copied()))
            .or_else(|| {
                metadata
                    .get("tokenizer.ggml.tokens")
                    .and_then(GgufValue::array_len)
                    .filter(|&n| n > 0)
            })
            .ok_or(GgufError::MissingMetadata("vocab_size"))?,
    };
    let vocab_size =
        usize::try_from(vocab_u64).map_err(|_| GgufError::InvalidMetadataValue("vocab_size"))?;

    let eos_u64 = meta_opt_u64(metadata, "tokenizer.ggml.eos_token_id")?.unwrap_or(0);
    let eos_u32 = u32::try_from(eos_u64)
        .map_err(|_| GgufError::InvalidMetadataValue("tokenizer.ggml.eos_token_id"))?;

    let tie_word_embeddings = lookup_tensor("output.weight").is_none();

    let attention = AttentionSpec::new(q_heads, kv_heads, head_dim, true)?;
    let linear_attention = LinearAttentionSpec::new(
        conv_kernel,
        group_count,
        state_size,
        dt_rank,
        value_head_dim,
    )?;
    let rope = RopeSpec::new(rope_theta, rotary_dim, head_dim, true, mrope_section)?;
    let mtp = MtpSpec::new(mtp_layers, false);

    Ok(ModelConfig::new(
        hidden_size,
        intermediate_size,
        vocab_size,
        max_pos,
        rms_norm_eps,
        tie_word_embeddings,
        eos_u32,
        layer_kinds,
        attention,
        linear_attention,
        rope,
        mtp,
    )?)
}

fn extract_qwen3next_config_from<'a>(
    metadata: &HashMap<String, GgufValue>,
    lookup_tensor: impl Fn(&str) -> Option<&'a GgufTensorInfo>,
) -> Result<Qwen3NextConfig, GgufError> {
    let arch = read_architecture_meta(metadata)?;
    if arch != "qwen3next" {
        return Err(GgufError::UnsupportedArchitecture(arch.to_owned()));
    }

    let block_count = meta_req_usize(metadata, "qwen3next.block_count")?;
    if block_count > MAX_MODEL_LAYERS {
        return Err(GgufError::LimitExceeded {
            field: "qwen3next.block_count",
            actual: block_count as u64,
            limit: MAX_MODEL_LAYERS as u64,
        });
    }
    let mtp_layers = meta_opt_usize(metadata, "qwen3next.nextn_predict_layers")?.unwrap_or(0);
    if mtp_layers >= block_count {
        return Err(GgufError::InvalidMetadataValue(
            "qwen3next.nextn_predict_layers >= qwen3next.block_count",
        ));
    }
    let trunk_layers = block_count - mtp_layers;

    let hidden_size = meta_req_usize(metadata, "qwen3next.embedding_length")?;
    let ff_fallback = meta_opt_usize(metadata, "qwen3next.feed_forward_length")?.unwrap_or(0);
    let num_experts = meta_req_usize(metadata, "qwen3next.expert_count")?;
    let num_experts_per_tok = meta_req_usize(metadata, "qwen3next.expert_used_count")?;
    if num_experts == 0 || num_experts_per_tok == 0 || num_experts_per_tok > num_experts {
        return Err(GgufError::InvalidMetadataValue(
            "qwen3next.expert_used_count",
        ));
    }
    let moe_intermediate_size =
        match meta_opt_usize(metadata, "qwen3next.expert_feed_forward_length")? {
            Some(v) if v > 0 => v,
            _ => {
                if ff_fallback == 0 || !ff_fallback.is_multiple_of(num_experts_per_tok) {
                    return Err(GgufError::MissingMetadata(
                        "qwen3next.expert_feed_forward_length",
                    ));
                }
                ff_fallback / num_experts_per_tok
            }
        };
    let shared_expert_intermediate_size =
        match meta_opt_usize(metadata, "qwen3next.expert_shared_feed_forward_length")? {
            Some(v) if v > 0 => v,
            _ => moe_intermediate_size,
        };

    let max_pos = meta_req_usize(metadata, "qwen3next.context_length")?;
    let q_heads = meta_req_usize(metadata, "qwen3next.attention.head_count")?;
    let kv_heads = meta_req_usize(metadata, "qwen3next.attention.head_count_kv")?;
    let head_dim = meta_req_usize(metadata, "qwen3next.attention.key_length")?;
    if let Some(val_dim) = meta_opt_usize(metadata, "qwen3next.attention.value_length")?
        && val_dim != head_dim
    {
        return Err(GgufError::InvalidMetadataValue(
            "qwen3next.attention.value_length != qwen3next.attention.key_length",
        ));
    }
    let rms_norm_eps = meta_req_f64(metadata, "qwen3next.attention.layer_norm_rms_epsilon")? as f32;

    let rope_theta = meta_req_f64(metadata, "qwen3next.rope.freq_base")?;
    let rotary_dim = meta_req_usize(metadata, "qwen3next.rope.dimension_count")?;
    if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || rotary_dim > head_dim {
        return Err(GgufError::InvalidMetadataValue(
            "qwen3next.rope.dimension_count",
        ));
    }

    let conv_kernel = meta_req_usize(metadata, "qwen3next.ssm.conv_kernel")?;
    let state_size = meta_req_usize(metadata, "qwen3next.ssm.state_size")?;
    let group_count = meta_req_usize(metadata, "qwen3next.ssm.group_count")?;
    let dt_rank = meta_req_usize(metadata, "qwen3next.ssm.time_step_rank")?;
    let value_head_dim = match meta_opt_usize(metadata, "qwen3next.ssm.inner_size")? {
        Some(inner_size) => {
            if dt_rank == 0 || inner_size == 0 || !inner_size.is_multiple_of(dt_rank) {
                return Err(GgufError::InvalidMetadataValue("qwen3next.ssm.inner_size"));
            }
            inner_size / dt_rank
        }
        None => state_size,
    };

    let full_attn_interval =
        meta_opt_usize(metadata, "qwen3next.full_attention_interval")?.unwrap_or(4);
    if full_attn_interval == 0 {
        return Err(GgufError::InvalidMetadataValue(
            "qwen3next.full_attention_interval must be > 0",
        ));
    }

    let mut layer_kinds = Vec::with_capacity(trunk_layers);
    for i in 0..trunk_layers {
        if (i + 1).is_multiple_of(full_attn_interval) {
            layer_kinds.push(LayerKind::FullAttention);
        } else {
            layer_kinds.push(LayerKind::LinearAttention);
        }
    }

    let vocab_u64 = match meta_opt_u64(metadata, "qwen3next.vocab_size")? {
        Some(v) if v > 0 => v,
        Some(_) => return Err(GgufError::InvalidMetadataValue("qwen3next.vocab_size")),
        None => lookup_tensor("output.weight")
            .and_then(|t| t.dims().get(1).copied())
            .or_else(|| lookup_tensor("token_embd.weight").and_then(|t| t.dims().get(1).copied()))
            .or_else(|| {
                metadata
                    .get("tokenizer.ggml.tokens")
                    .and_then(GgufValue::array_len)
                    .filter(|&n| n > 0)
            })
            .ok_or(GgufError::MissingMetadata("vocab_size"))?,
    };
    let vocab_size =
        usize::try_from(vocab_u64).map_err(|_| GgufError::InvalidMetadataValue("vocab_size"))?;

    let eos_u64 = meta_opt_u64(metadata, "tokenizer.ggml.eos_token_id")?.unwrap_or(0);
    let eos_u32 = u32::try_from(eos_u64)
        .map_err(|_| GgufError::InvalidMetadataValue("tokenizer.ggml.eos_token_id"))?;

    let tie_word_embeddings = lookup_tensor("output.weight").is_none();

    let attention = AttentionSpec::new(q_heads, kv_heads, head_dim, true)?;
    let linear_attention = LinearAttentionSpec::new(
        conv_kernel,
        group_count,
        state_size,
        dt_rank,
        value_head_dim,
    )?;
    let rope = RopeSpec::new(
        rope_theta,
        rotary_dim,
        head_dim,
        false,
        [rotary_dim / 2, 0, 0],
    )?;
    let mtp = MtpSpec::new(mtp_layers, false);
    let trunk = ModelConfig::new(
        hidden_size,
        shared_expert_intermediate_size.max(moe_intermediate_size),
        vocab_size,
        max_pos,
        rms_norm_eps,
        tie_word_embeddings,
        eos_u32,
        layer_kinds,
        attention,
        linear_attention,
        rope,
        mtp,
    )?;

    Ok(Qwen3NextConfig::new(
        trunk,
        num_experts,
        num_experts_per_tok,
        moe_intermediate_size,
        shared_expert_intermediate_size,
    )?)
}

fn extract_qwen4_config_from<'a>(
    metadata: &HashMap<String, GgufValue>,
    lookup_tensor: impl Fn(&str) -> Option<&'a GgufTensorInfo>,
) -> Result<Qwen4Config, GgufError> {
    let arch = read_architecture_meta(metadata)?;
    if arch != "qwen4exp" {
        return Err(GgufError::UnsupportedArchitecture(arch.to_owned()));
    }

    let block_count = meta_req_usize(metadata, "qwen4exp.block_count")?;
    if block_count > MAX_MODEL_LAYERS {
        return Err(GgufError::LimitExceeded {
            field: "qwen4exp.block_count",
            actual: block_count as u64,
            limit: MAX_MODEL_LAYERS as u64,
        });
    }
    let mtp_layers = meta_opt_u64(metadata, "qwen4exp.nextn_predict_layers")?
        .map(|v| {
            usize::try_from(v)
                .map_err(|_| GgufError::InvalidMetadataValue("qwen4exp.nextn_predict_layers"))
        })
        .transpose()?
        .unwrap_or(0);
    if mtp_layers >= block_count {
        return Err(GgufError::InvalidMetadataValue(
            "qwen4exp.nextn_predict_layers >= qwen4exp.block_count",
        ));
    }
    let trunk_layers = block_count - mtp_layers;

    let hidden_size = meta_req_usize(metadata, "qwen4exp.embedding_length")?;
    let max_pos = meta_req_usize(metadata, "qwen4exp.context_length")?;
    let rms_norm_eps = metadata
        .get("qwen4exp.attention.layer_norm_rms_epsilon")
        .ok_or(GgufError::MissingMetadata(
            "qwen4exp.attention.layer_norm_rms_epsilon",
        ))?
        .as_f64()
        .ok_or(GgufError::InvalidMetadataValue(
            "qwen4exp.attention.layer_norm_rms_epsilon",
        ))? as f32;

    let q_heads = meta_req_usize(metadata, "qwen4exp.attention.head_count")?;
    let kv_heads = meta_req_usize(metadata, "qwen4exp.attention.head_count_kv")?;
    let head_dim = meta_req_usize(metadata, "qwen4exp.attention.key_length")?;
    if let Some(val_dim_u64) = meta_opt_u64(metadata, "qwen4exp.attention.value_length")?
        && val_dim_u64 != head_dim as u64
    {
        return Err(GgufError::InvalidMetadataValue(
            "qwen4exp.attention.value_length",
        ));
    }

    let rotary_dim = meta_req_usize(metadata, "qwen4exp.rope.dimension_count")?;
    let rope_theta = metadata
        .get("qwen4exp.rope.freq_base")
        .ok_or(GgufError::MissingMetadata("qwen4exp.rope.freq_base"))?
        .as_f64()
        .ok_or(GgufError::InvalidMetadataValue("qwen4exp.rope.freq_base"))?;
    let mrope_section =
        read_mrope_section_from(metadata, "qwen4exp.rope.dimension_sections", rotary_dim)?;

    let layer_kinds =
        if let Some(rec) = meta_opt_bool_array(metadata, "qwen4exp.attention.recurrent_layers")? {
            if rec.len() != block_count && rec.len() != trunk_layers {
                return Err(GgufError::InvalidMetadataValue(
                    "qwen4exp.attention.recurrent_layers",
                ));
            }
            rec.iter()
                .take(trunk_layers)
                .map(|&is_rec| {
                    if is_rec {
                        LayerKind::LinearAttention
                    } else {
                        LayerKind::FullAttention
                    }
                })
                .collect::<Vec<_>>()
        } else {
            let interval = meta_opt_u64(metadata, "qwen4exp.full_attention_interval")?
                .map(|v| {
                    usize::try_from(v).map_err(|_| {
                        GgufError::InvalidMetadataValue("qwen4exp.full_attention_interval")
                    })
                })
                .transpose()?
                .unwrap_or(4);
            if interval == 0 {
                return Err(GgufError::InvalidMetadataValue(
                    "qwen4exp.full_attention_interval",
                ));
            }
            (0..trunk_layers)
                .map(|i| {
                    if (i + 1).is_multiple_of(interval) {
                        LayerKind::FullAttention
                    } else {
                        LayerKind::LinearAttention
                    }
                })
                .collect()
        };

    let conv_kernel = meta_req_usize(metadata, "qwen4exp.ssm.conv_kernel")?;
    let state_size = meta_req_usize(metadata, "qwen4exp.ssm.state_size")?;
    let group_count = meta_req_usize(metadata, "qwen4exp.ssm.group_count")?;
    let dt_rank = meta_req_usize(metadata, "qwen4exp.ssm.time_step_rank")?;
    let inner_size = meta_req_usize(metadata, "qwen4exp.ssm.inner_size")?;
    if dt_rank == 0 || !inner_size.is_multiple_of(dt_rank) {
        return Err(GgufError::InvalidMetadataValue("qwen4exp.ssm.inner_size"));
    }
    let value_head_dim = inner_size / dt_rank;

    let hc_count = meta_req_usize(metadata, "qwen4exp.hyper_connection.count")?;
    let hc_lowrank = meta_req_usize(metadata, "qwen4exp.hyper_connection.low_rank")?;

    let idx_heads = meta_req_usize(metadata, "qwen4exp.attention.indexer.head_count")?;
    let idx_head_dim = meta_req_usize(metadata, "qwen4exp.attention.indexer.key_length")?;
    let idx_budget = meta_req_usize(metadata, "qwen4exp.attention.indexer.top_k")?;
    let compress_ratios = meta_req_u64_array(metadata, "qwen4exp.attention.compress_ratios")?;
    if compress_ratios.len() != block_count && compress_ratios.len() != trunk_layers {
        return Err(GgufError::InvalidMetadataValue(
            "qwen4exp.attention.compress_ratios",
        ));
    }
    let mut common_compress_ratio: Option<usize> = None;
    for (idx, &kind) in layer_kinds.iter().enumerate() {
        let ratio = usize::try_from(compress_ratios[idx])
            .map_err(|_| GgufError::InvalidMetadataValue("qwen4exp.attention.compress_ratios"))?;
        match kind {
            LayerKind::LinearAttention => {
                if ratio != 0 {
                    return Err(GgufError::InvalidMetadataValue(
                        "qwen4exp.attention.compress_ratios",
                    ));
                }
            }
            LayerKind::FullAttention => {
                if ratio < 2 {
                    return Err(GgufError::InvalidMetadataValue(
                        "qwen4exp.attention.compress_ratios",
                    ));
                }
                if let Some(prev) = common_compress_ratio {
                    if prev != ratio {
                        return Err(GgufError::InvalidMetadataValue(
                            "qwen4exp.attention.compress_ratios",
                        ));
                    }
                } else {
                    common_compress_ratio = Some(ratio);
                }
            }
        }
    }
    let compress_ratio = common_compress_ratio.ok_or(GgufError::InvalidMetadataValue(
        "qwen4exp.attention.compress_ratios",
    ))?;

    let num_experts = meta_req_usize(metadata, "qwen4exp.expert_count")?;
    let experts_per_tok = meta_req_uniform_usize(metadata, "qwen4exp.expert_used_count")?;
    let expert_ffn = meta_req_uniform_usize(metadata, "qwen4exp.expert_feed_forward_length")?;
    let shared_ffn = meta_req_usize(metadata, "qwen4exp.expert_shared_feed_forward_length")?;

    let vocab_u64 = match meta_opt_u64(metadata, "qwen4exp.vocab_size")? {
        Some(v) if v > 0 => v,
        Some(_) => return Err(GgufError::InvalidMetadataValue("qwen4exp.vocab_size")),
        None => lookup_tensor("output.weight")
            .and_then(|t| t.dims().get(1).copied())
            .or_else(|| lookup_tensor("token_embd.weight").and_then(|t| t.dims().get(1).copied()))
            .or_else(|| {
                metadata
                    .get("tokenizer.ggml.tokens")
                    .and_then(GgufValue::array_len)
                    .filter(|&n| n > 0)
            })
            .ok_or(GgufError::MissingMetadata("vocab_size"))?,
    };
    let vocab_size =
        usize::try_from(vocab_u64).map_err(|_| GgufError::InvalidMetadataValue("vocab_size"))?;

    let eos_u64 = meta_opt_u64(metadata, "tokenizer.ggml.eos_token_id")?.unwrap_or(0);
    let eos_u32 = u32::try_from(eos_u64)
        .map_err(|_| GgufError::InvalidMetadataValue("tokenizer.ggml.eos_token_id"))?;
    let tie_word_embeddings = lookup_tensor("output.weight").is_none();

    let ple = if metadata.contains_key("qwen4exp.ple.layers") {
        let layers = meta_req_u64_array(metadata, "qwen4exp.ple.layers")?;
        if layers.len() != 1 {
            return Err(GgufError::InvalidMetadataValue("qwen4exp.ple.layers"));
        }
        let ple_layer = usize::try_from(layers[0])
            .map_err(|_| GgufError::InvalidMetadataValue("qwen4exp.ple.layers"))?;
        let ngram_size = meta_req_usize(metadata, "qwen4exp.ple.ngram_size")?;
        let heads_per_ngram = meta_req_usize(metadata, "qwen4exp.ple.heads_per_ngram")?;
        let ple_head_dim = meta_req_usize(metadata, "qwen4exp.embedding_length_per_layer_input")?;
        let ple_conv_kernel = meta_req_usize(metadata, "qwen4exp.ple.conv_kernel")?;
        let ple_eos = u32::try_from(
            meta_opt_u64(metadata, "qwen4exp.ple.eos_token_id")?
                .ok_or(GgufError::MissingMetadata("qwen4exp.ple.eos_token_id"))?,
        )
        .map_err(|_| GgufError::InvalidMetadataValue("qwen4exp.ple.eos_token_id"))?;
        let ple_img = match meta_opt_u64(metadata, "qwen4exp.ple.image_token_id")? {
            Some(v) => u32::try_from(v)
                .map_err(|_| GgufError::InvalidMetadataValue("qwen4exp.ple.image_token_id"))?,
            None => ple_eos,
        };
        let mults = meta_req_u64_array(metadata, "qwen4exp.ple.layer_multipliers")?;
        let offsets = meta_req_u64_array(metadata, "qwen4exp.ple.head_offsets")?;
        let sizes = meta_req_u64_array(metadata, "qwen4exp.ple.head_vocab_sizes")?;
        let ple_spec = PleSpec::new(
            ple_layer,
            trunk_layers,
            hidden_size,
            vocab_size,
            ngram_size,
            heads_per_ngram,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos,
            ple_img,
            mults,
            offsets,
            sizes,
        )?;
        if let Some(ple_tensor) = lookup_tensor("per_layer_token_embd.weight") {
            let dims = ple_tensor.dims();
            if dims.len() != 2
                || dims[0] != ple_head_dim as u64
                || dims[1] < ple_spec.min_table_rows()
            {
                return Err(GgufError::TensorShapeMismatch {
                    tensor: "per_layer_token_embd.weight".to_owned(),
                    expected: vec![ple_head_dim as u64, ple_spec.min_table_rows()],
                    actual: dims.to_vec(),
                });
            }
        }
        Some(ple_spec)
    } else {
        None
    };

    let hc = HyperConnectionSpec::new(hc_count, hc_lowrank)?;
    let attention = AttentionSpec::new(q_heads, kv_heads, head_dim, true)?;
    let indexer = QsaIndexerSpec::new(idx_heads, 1, idx_head_dim, compress_ratio, idx_budget)?;
    let linear_attention = LinearAttentionSpec::new(
        conv_kernel,
        group_count,
        state_size,
        dt_rank,
        value_head_dim,
    )?;
    let moe = MoeSpec::new(num_experts, experts_per_tok, expert_ffn, shared_ffn)?;
    let rope = RopeSpec::new(rope_theta, rotary_dim, head_dim, true, mrope_section)?;
    let mtp = MtpSpec::new(mtp_layers, false);

    Ok(Qwen4Config::new(
        hidden_size,
        vocab_size,
        max_pos,
        rms_norm_eps,
        tie_word_embeddings,
        eos_u32,
        layer_kinds,
        hc,
        attention,
        indexer,
        linear_attention,
        moe,
        rope,
        ple,
        mtp,
    )?)
}

fn meta_opt_bool(
    metadata: &HashMap<String, GgufValue>,
    key: &'static str,
) -> Result<Option<bool>, GgufError> {
    match metadata.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or(GgufError::InvalidMetadataValue(key)),
    }
}

fn meta_opt_f32_or_array(
    metadata: &HashMap<String, GgufValue>,
    key: &'static str,
    expected_len: usize,
) -> Result<Option<Vec<f32>>, GgufError> {
    let Some(entry) = metadata.get(key) else {
        return Ok(None);
    };
    match entry {
        GgufValue::Array(items) => {
            if items.len() != expected_len {
                return Err(GgufError::InvalidMetadataValue(key));
            }
            let mut out = Vec::with_capacity(expected_len);
            for item in items {
                let v = item.as_f64().ok_or(GgufError::InvalidMetadataValue(key))? as f32;
                out.push(v);
            }
            Ok(Some(out))
        }
        scalar => {
            let v = scalar
                .as_f64()
                .ok_or(GgufError::InvalidMetadataValue(key))? as f32;
            Ok(Some(vec![v; expected_len]))
        }
    }
}

fn extract_glm5_config_from<'a>(
    metadata: &HashMap<String, GgufValue>,
    lookup_tensor: impl Fn(&str) -> Option<&'a GgufTensorInfo>,
) -> Result<Glm5Config, GgufError> {
    let arch = read_architecture_meta(metadata)?;
    if arch != "glm5-next" {
        return Err(GgufError::UnsupportedArchitecture(arch.to_owned()));
    }

    let block_count = meta_req_usize(metadata, "glm5-next.block_count")?;
    if block_count == 0 {
        return Err(GgufError::InvalidMetadataValue("glm5-next.block_count"));
    }
    if block_count > MAX_MODEL_LAYERS {
        return Err(GgufError::LimitExceeded {
            field: "glm5-next.block_count",
            actual: block_count as u64,
            limit: MAX_MODEL_LAYERS as u64,
        });
    }
    let nextn_layers = meta_opt_usize(metadata, "glm5-next.nextn_predict_layers")?.unwrap_or(0);
    if nextn_layers >= block_count || nextn_layers > 1 {
        return Err(GgufError::InvalidMetadataValue(
            "glm5-next.nextn_predict_layers",
        ));
    }
    let trunk_layers = block_count - nextn_layers;

    let hidden = meta_req_usize(metadata, "glm5-next.embedding_length")?;
    let context_length = meta_req_usize(metadata, "glm5-next.context_length")?;
    let dense_ffn =
        meta_req_uniform_usize_or_arr(metadata, "glm5-next.feed_forward_length", block_count)?;
    let heads =
        meta_req_uniform_usize_or_arr(metadata, "glm5-next.attention.head_count", block_count)?;
    let rms_eps = meta_req_f64(metadata, "glm5-next.attention.layer_norm_rms_epsilon")? as f32;
    let norm_eps = meta_req_f64(metadata, "glm5-next.attention.layer_norm_epsilon")? as f32;

    let head_count_kv = meta_req_u64_array(metadata, "glm5-next.attention.head_count_kv")?;
    let valid_kv_len = head_count_kv.len() == block_count
        || (nextn_layers == 0 && head_count_kv.len() == trunk_layers);
    if !valid_kv_len {
        return Err(GgufError::InvalidMetadataValue(
            "glm5-next.attention.head_count_kv",
        ));
    }
    let mut mixers = Vec::with_capacity(trunk_layers);
    for &kv in &head_count_kv[..trunk_layers] {
        match kv {
            0 => mixers.push(Glm5Mixer::Kda),
            1 => mixers.push(Glm5Mixer::Dsa),
            _ => {
                return Err(GgufError::InvalidMetadataValue(
                    "glm5-next.attention.head_count_kv",
                ));
            }
        }
    }
    if nextn_layers == 1 && head_count_kv[trunk_layers] != 1 {
        return Err(GgufError::InvalidMetadataValue(
            "glm5-next.attention.head_count_kv",
        ));
    }

    if meta_req_usize(metadata, "glm5-next.rope.dimension_count")? != 0 {
        return Err(GgufError::InvalidMetadataValue(
            "glm5-next.rope.dimension_count",
        ));
    }

    let q_rank = meta_req_usize(metadata, "glm5-next.attention.q_lora_rank")?;
    let latent = meta_req_usize(metadata, "glm5-next.attention.kv_lora_rank")?;
    if let Some(k_len) = meta_opt_usize(metadata, "glm5-next.attention.key_length")?
        && k_len != latent
    {
        return Err(GgufError::InvalidMetadataValue(
            "glm5-next.attention.key_length",
        ));
    }
    if let Some(v_len) = meta_opt_usize(metadata, "glm5-next.attention.value_length")?
        && v_len != latent
    {
        return Err(GgufError::InvalidMetadataValue(
            "glm5-next.attention.value_length",
        ));
    }
    let key_dim_mla = meta_req_usize(metadata, "glm5-next.attention.key_length_mla")?;
    let val_dim_mla = meta_req_usize(metadata, "glm5-next.attention.value_length_mla")?;

    let conv_kernel = meta_req_usize(metadata, "glm5-next.ssm.conv_kernel")?;
    if conv_kernel != KDA_CONV_KERNEL {
        return Err(GgufError::InvalidMetadataValue("glm5-next.ssm.conv_kernel"));
    }
    let kda_head_dim = meta_req_usize(metadata, "glm5-next.kda.head_dim")?;
    let kda_gate_bound = meta_req_f64(metadata, "glm5-next.kda.gate_lower_bound")? as f32;

    let idx_heads = meta_req_usize(metadata, "glm5-next.attention.indexer.head_count")?;
    let idx_head_dim = meta_req_usize(metadata, "glm5-next.attention.indexer.key_length")?;
    let idx_top_k = meta_req_usize(metadata, "glm5-next.attention.indexer.top_k")?;
    let idx_kpool = meta_req_usize(metadata, "glm5-next.attention.indexer.kpool")?;
    if meta_opt_bool(metadata, "glm5-next.attention.indexer.kpool_select_tail")? == Some(false) {
        return Err(GgufError::InvalidMetadataValue(
            "glm5-next.attention.indexer.kpool_select_tail",
        ));
    }
    if let Some(entry) = metadata.get("glm5-next.attention.indexer.types") {
        let is_full_val = |v: &GgufValue| v.as_bool() == Some(true) || v.as_u64() == Some(1);
        match entry {
            GgufValue::Array(items) => {
                if items.len() != trunk_layers || !items.iter().all(is_full_val) {
                    return Err(GgufError::InvalidMetadataValue(
                        "glm5-next.attention.indexer.types",
                    ));
                }
            }
            scalar => {
                if !is_full_val(scalar) {
                    return Err(GgufError::InvalidMetadataValue(
                        "glm5-next.attention.indexer.types",
                    ));
                }
            }
        }
    }

    let hc_count = meta_req_usize(metadata, "glm5-next.hyper_connection.count")?;
    if hc_count != HC_STREAMS {
        return Err(GgufError::InvalidMetadataValue(
            "glm5-next.hyper_connection.count",
        ));
    }
    let sinkhorn_iters_usize =
        meta_req_usize(metadata, "glm5-next.hyper_connection.sinkhorn_iterations")?;
    let sinkhorn_iterations = u32::try_from(sinkhorn_iters_usize).map_err(|_| {
        GgufError::InvalidMetadataValue("glm5-next.hyper_connection.sinkhorn_iterations")
    })?;
    let hc_eps = meta_req_f64(metadata, "glm5-next.hyper_connection.epsilon")? as f32;

    let dense_lead = meta_opt_usize(metadata, "glm5-next.leading_dense_block_count")?.unwrap_or(0);
    let num_experts = meta_req_usize(metadata, "glm5-next.expert_count")?;
    let experts_per_tok =
        meta_req_uniform_usize_or_arr(metadata, "glm5-next.expert_used_count", block_count)?;
    let group_count = meta_opt_usize(metadata, "glm5-next.expert_group_count")?.unwrap_or(1);
    if group_count > 1 {
        return Err(GgufError::InvalidMetadataValue(
            "glm5-next.expert_group_count",
        ));
    }
    let group_used = meta_opt_usize(metadata, "glm5-next.expert_group_used_count")?.unwrap_or(1);
    if group_used > 1 || (group_count == 1 && group_used == 0) {
        return Err(GgufError::InvalidMetadataValue(
            "glm5-next.expert_group_used_count",
        ));
    }
    let gating_func = meta_opt_u64(metadata, "glm5-next.expert_gating_func")?.unwrap_or(2);
    if gating_func != 0 && gating_func != 2 {
        return Err(GgufError::InvalidMetadataValue(
            "glm5-next.expert_gating_func",
        ));
    }
    if meta_opt_bool(metadata, "glm5-next.expert_weights_norm")? != Some(true) {
        return Err(GgufError::InvalidMetadataValue(
            "glm5-next.expert_weights_norm",
        ));
    }
    let routed_scale = meta_req_f64(metadata, "glm5-next.expert_weights_scale")? as f32;
    let expert_ffn = meta_req_uniform_usize_or_arr(
        metadata,
        "glm5-next.expert_feed_forward_length",
        block_count,
    )?;
    let shared_count = meta_req_usize(metadata, "glm5-next.expert_shared_count")?;
    if shared_count != 1 {
        return Err(GgufError::InvalidMetadataValue(
            "glm5-next.expert_shared_count",
        ));
    }
    let expected_shared_ffn = expert_ffn
        .checked_mul(shared_count)
        .ok_or(GgufError::SizeOverflow)?;
    if let Some(shared_ffn_meta) =
        meta_opt_usize(metadata, "glm5-next.expert_shared_feed_forward_length")?
        && shared_ffn_meta != expected_shared_ffn
    {
        return Err(GgufError::InvalidMetadataValue(
            "glm5-next.expert_shared_feed_forward_length",
        ));
    }

    let swiglu_clamp_exp =
        meta_opt_f32_or_array(metadata, "glm5-next.swiglu_clamp_exp", block_count)?
            .ok_or(GgufError::MissingMetadata("glm5-next.swiglu_clamp_exp"))?;
    let swiglu_clamp_shexp =
        match meta_opt_f32_or_array(metadata, "glm5-next.swiglu_clamp_shexp", block_count)? {
            Some(v) => v,
            None => swiglu_clamp_exp.clone(),
        };

    let vocab_u64 = match meta_opt_u64(metadata, "glm5-next.vocab_size")? {
        Some(v) if v > 0 => v,
        Some(_) => return Err(GgufError::InvalidMetadataValue("glm5-next.vocab_size")),
        None => lookup_tensor("output.weight")
            .and_then(|t| t.dims().get(1).copied())
            .or_else(|| lookup_tensor("token_embd.weight").and_then(|t| t.dims().get(1).copied()))
            .or_else(|| {
                metadata
                    .get("tokenizer.ggml.tokens")
                    .and_then(GgufValue::array_len)
                    .filter(|&n| n > 0)
            })
            .ok_or(GgufError::MissingMetadata("vocab_size"))?,
    };
    let vocab_size =
        usize::try_from(vocab_u64).map_err(|_| GgufError::InvalidMetadataValue("vocab_size"))?;

    for tensor_name in ["token_embd.weight", "output.weight"] {
        if let Some(info) = lookup_tensor(tensor_name)
            && info.dims() != [hidden as u64, vocab_size as u64]
        {
            return Err(GgufError::TensorShapeMismatch {
                tensor: tensor_name.to_owned(),
                expected: vec![hidden as u64, vocab_size as u64],
                actual: info.dims().to_vec(),
            });
        }
    }

    let tie_word_embeddings = lookup_tensor("output.weight").is_none();

    let mut eos_token_ids = Vec::with_capacity(3);
    for key in [
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.eot_token_id",
        "tokenizer.ggml.eom_token_id",
    ] {
        if let Some(raw) = meta_opt_u64(metadata, key)? {
            let id = u32::try_from(raw).map_err(|_| GgufError::InvalidMetadataValue(key))?;
            if !eos_token_ids.contains(&id) {
                eos_token_ids.push(id);
            }
        }
    }
    if eos_token_ids.is_empty() {
        return Err(GgufError::MissingMetadata("tokenizer.ggml.eos_token_id"));
    }

    let spec = Glm5Spec::new(
        hidden,
        mixers,
        dense_lead,
        nextn_layers,
        rms_eps,
        hc_eps,
        sinkhorn_iterations,
    )?;
    let kda = KdaSpec::new(
        heads,
        kda_head_dim,
        GateForm::LowerBoundSigmoid {
            bound: kda_gate_bound,
        },
        rms_eps,
    )
    .map_err(Glm5Error::from)?;
    let mla = MlaSpec::new(heads, q_rank, latent, key_dim_mla, val_dim_mla, rms_eps)
        .map_err(Glm5Error::from)?;
    let indexer = IndexerSpec::new(idx_heads, idx_head_dim, idx_kpool, idx_top_k, norm_eps)
        .map_err(Glm5Error::from)?;
    let ffn = Glm5FfnSpec::new(
        dense_ffn,
        num_experts,
        experts_per_tok,
        expert_ffn,
        expected_shared_ffn,
        routed_scale,
        swiglu_clamp_exp,
        swiglu_clamp_shexp,
    )?;

    Ok(Glm5Config::new(
        spec,
        vocab_size,
        context_length,
        tie_word_embeddings,
        eos_token_ids,
        kda,
        mla,
        indexer,
        ffn,
    )?)
}

/// One validated tensor of a `glm5v` multimodal projector checkpoint: exact GGML dimensions,
/// storage type, and where its payload sits inside the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MmprojTensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    data_rel_offset: u64,
    byte_len: u64,
}

impl MmprojTensor {
    /// Tensor name in the GGUF directory.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// GGML dimensions `(ne0, ne1, ...)` with the innermost dimension first.
    pub fn dims(&self) -> &[u64] {
        &self.dims
    }

    /// Storage type; a projector checkpoint carries only `F32` and `Bf16` tensors.
    pub const fn ggml_type(&self) -> GgmlType {
        self.ggml_type
    }

    /// Byte offset of the payload relative to the file's data section.
    pub const fn data_rel_offset(&self) -> u64 {
        self.data_rel_offset
    }

    /// Encoded payload length in bytes.
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }
}

/// The tensors of one vision transformer block, in pipeline order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Glm5MmprojBlock {
    ln1: MmprojTensor,
    attn_qkv: MmprojTensor,
    attn_qkv_bias: MmprojTensor,
    attn_q_norm: MmprojTensor,
    attn_k_norm: MmprojTensor,
    attn_out: MmprojTensor,
    attn_out_bias: MmprojTensor,
    ln2: MmprojTensor,
    ffn_gate: MmprojTensor,
    ffn_gate_bias: MmprojTensor,
    ffn_up: MmprojTensor,
    ffn_up_bias: MmprojTensor,
    ffn_down: MmprojTensor,
    ffn_down_bias: MmprojTensor,
}

impl Glm5MmprojBlock {
    pub const fn ln1(&self) -> &MmprojTensor {
        &self.ln1
    }
    pub const fn attn_qkv(&self) -> &MmprojTensor {
        &self.attn_qkv
    }
    pub const fn attn_qkv_bias(&self) -> &MmprojTensor {
        &self.attn_qkv_bias
    }
    pub const fn attn_q_norm(&self) -> &MmprojTensor {
        &self.attn_q_norm
    }
    pub const fn attn_k_norm(&self) -> &MmprojTensor {
        &self.attn_k_norm
    }
    pub const fn attn_out(&self) -> &MmprojTensor {
        &self.attn_out
    }
    pub const fn attn_out_bias(&self) -> &MmprojTensor {
        &self.attn_out_bias
    }
    pub const fn ln2(&self) -> &MmprojTensor {
        &self.ln2
    }
    pub const fn ffn_gate(&self) -> &MmprojTensor {
        &self.ffn_gate
    }
    pub const fn ffn_gate_bias(&self) -> &MmprojTensor {
        &self.ffn_gate_bias
    }
    pub const fn ffn_up(&self) -> &MmprojTensor {
        &self.ffn_up
    }
    pub const fn ffn_up_bias(&self) -> &MmprojTensor {
        &self.ffn_up_bias
    }
    pub const fn ffn_down(&self) -> &MmprojTensor {
        &self.ffn_down
    }
    pub const fn ffn_down_bias(&self) -> &MmprojTensor {
        &self.ffn_down_bias
    }
}

/// The validated tensor directory and configuration of a `glm5v` (`clip` architecture)
/// multimodal projector checkpoint.
///
/// Every required tensor is checked against the exact GGML dimensions the vision tower and the
/// patch merger consume, and every storage type must be `F32` or `Bf16`.
#[derive(Debug, Clone, PartialEq)]
pub struct Glm5MmprojSpec {
    vision: Glm5VisionConfig,
    patch_embd: MmprojTensor,
    patch_embd_alt: MmprojTensor,
    patch_embd_bias: MmprojTensor,
    blocks: Vec<Glm5MmprojBlock>,
    post_ln: MmprojTensor,
    patch_merger: MmprojTensor,
    patch_merger_bias: MmprojTensor,
    fc: MmprojTensor,
    post_norm: MmprojTensor,
    post_norm_bias: MmprojTensor,
    gate: MmprojTensor,
    up: MmprojTensor,
    down: MmprojTensor,
}

impl Glm5MmprojSpec {
    /// Validated vision-tower configuration, including the token budget and normalization
    /// constants the preprocessor needs.
    pub const fn vision_config(&self) -> &Glm5VisionConfig {
        &self.vision
    }

    /// Embedding width of the text model this projector feeds; pair it only with a text model
    /// whose hidden width matches ([`Self::require_text_compatibility`]).
    pub const fn text_embedding_dim(&self) -> u32 {
        self.vision.projection_dim()
    }

    /// Refuses a pairing with a text model whose embedding width differs from the projector
    /// output.
    pub fn require_text_compatibility(&self, text: &Glm5Config) -> Result<(), GgufError> {
        if usize::try_from(self.text_embedding_dim())
            .map(|dim| dim == text.spec().hidden())
            .unwrap_or(false)
        {
            Ok(())
        } else {
            Err(GgufError::ProjectorTextMismatch {
                projector_dim: u64::from(self.text_embedding_dim()),
                text_hidden: text.spec().hidden(),
            })
        }
    }

    /// Patch embedding of the first temporal frame, dims `[patch, patch, 3, n_embd]`.
    pub const fn patch_embd(&self) -> &MmprojTensor {
        &self.patch_embd
    }

    /// Patch embedding of the second temporal frame, dims `[patch, patch, 3, n_embd]`.
    pub const fn patch_embd_alt(&self) -> &MmprojTensor {
        &self.patch_embd_alt
    }

    /// Patch embedding bias, dims `[n_embd]`.
    pub const fn patch_embd_bias(&self) -> &MmprojTensor {
        &self.patch_embd_bias
    }

    /// The vision transformer blocks, in order.
    pub fn blocks(&self) -> &[Glm5MmprojBlock] {
        &self.blocks
    }

    /// Final vision RMSNorm, dims `[n_embd]`.
    pub const fn post_ln(&self) -> &MmprojTensor {
        &self.post_ln
    }

    /// Spatial-merge convolution, dims `[merge, merge, n_embd, proj_dim]`.
    pub const fn patch_merger(&self) -> &MmprojTensor {
        &self.patch_merger
    }

    /// Spatial-merge convolution bias, dims `[proj_dim]`.
    pub const fn patch_merger_bias(&self) -> &MmprojTensor {
        &self.patch_merger_bias
    }

    /// Merger input projection, dims `[proj_dim, proj_dim]`.
    pub const fn fc(&self) -> &MmprojTensor {
        &self.fc
    }

    /// Merger layer norm weight and bias, dims `[proj_dim]`.
    pub const fn post_norm(&self) -> &MmprojTensor {
        &self.post_norm
    }

    /// Merger layer norm bias, dims `[proj_dim]`.
    pub const fn post_norm_bias(&self) -> &MmprojTensor {
        &self.post_norm_bias
    }

    /// Merger gated-FFN gate projection, dims `[proj_dim, merger_ffn]`.
    pub const fn gate(&self) -> &MmprojTensor {
        &self.gate
    }

    /// Merger gated-FFN up projection, dims `[proj_dim, merger_ffn]`.
    pub const fn up(&self) -> &MmprojTensor {
        &self.up
    }

    /// Merger down projection, dims `[merger_ffn, proj_dim]`.
    pub const fn down(&self) -> &MmprojTensor {
        &self.down
    }
}

fn extract_glm5v_mmproj_from<'a>(
    metadata: &HashMap<String, GgufValue>,
    lookup_tensor: impl Fn(&str) -> Option<&'a GgufTensorInfo>,
) -> Result<Glm5MmprojSpec, GgufError> {
    let arch = read_architecture_meta(metadata)?;
    if arch != "clip" {
        return Err(GgufError::UnsupportedArchitecture(arch.to_owned()));
    }
    match metadata.get("clip.has_vision_encoder") {
        Some(v) if v.as_bool() == Some(true) => {}
        Some(_) => return Err(GgufError::InvalidMetadataValue("clip.has_vision_encoder")),
        None => return Err(GgufError::MissingMetadata("clip.has_vision_encoder")),
    }
    match metadata
        .get("clip.projector_type")
        .and_then(GgufValue::as_str)
    {
        Some("glm5v") => {}
        Some(other) => return Err(GgufError::UnsupportedProjectorType(other.to_owned())),
        None => return Err(GgufError::MissingMetadata("clip.projector_type")),
    }

    let meta_u32 = |key: &'static str| -> Result<u32, GgufError> {
        u32::try_from(meta_req_u64(metadata, key)?)
            .map_err(|_| GgufError::InvalidMetadataValue(key))
    };
    let embedding_length = meta_u32("clip.vision.embedding_length")?;
    let head_count = meta_u32("clip.vision.attention.head_count")?;
    let feed_forward_length = meta_u32("clip.vision.feed_forward_length")?;
    let block_count = meta_u32("clip.vision.block_count")?;
    let projection_dim = meta_u32("clip.vision.projection_dim")?;
    let image_size = meta_u32("clip.vision.image_size")?;
    let patch_size = meta_u32("clip.vision.patch_size")?;
    let spatial_merge_size = match meta_opt_u64(metadata, "clip.vision.spatial_merge_size")? {
        Some(v) => u32::try_from(v)
            .map_err(|_| GgufError::InvalidMetadataValue("clip.vision.spatial_merge_size"))?,
        None => 2,
    };
    let image_min_pixels = meta_req_u64(metadata, "clip.vision.image_min_pixels")?;
    let image_max_pixels = meta_req_u64(metadata, "clip.vision.image_max_pixels")?;
    let layer_norm_eps = meta_req_f64(metadata, "clip.vision.attention.layer_norm_epsilon")? as f32;
    let swiglu_clamp = meta_req_f64(metadata, "clip.vision.swiglu_clamp")? as f32;
    // The reference server picks the tower and projector FFN activation from these flags and
    // applies the clamped SwiGLU only under `clip.use_silu`; `clip.use_gelu` (GEGLU) or neither
    // flag (quick GELU) would run a different activation than the one this spec describes.
    if meta_opt_bool(metadata, "clip.use_gelu")? == Some(true) {
        return Err(GgufError::InvalidMetadataValue("clip.use_gelu"));
    }
    match meta_opt_bool(metadata, "clip.use_silu")? {
        Some(true) => {}
        Some(false) => return Err(GgufError::InvalidMetadataValue("clip.use_silu")),
        None => return Err(GgufError::MissingMetadata("clip.use_silu")),
    }

    let mean_key = "clip.vision.image_mean";
    let std_key = "clip.vision.image_std";
    let read_channels = |key: &'static str| -> Result<[f32; 3], GgufError> {
        let GgufValue::Array(items) = metadata.get(key).ok_or(GgufError::MissingMetadata(key))?
        else {
            return Err(GgufError::InvalidMetadataValue(key));
        };
        if items.len() < 3 {
            return Err(GgufError::InvalidMetadataValue(key));
        }
        let mut out = [0.0f32; 3];
        for (slot, item) in out.iter_mut().zip(items) {
            *slot = item.as_f64().ok_or(GgufError::InvalidMetadataValue(key))? as f32;
        }
        Ok(out)
    };
    let image_mean = read_channels(mean_key)?;
    let image_std = read_channels(std_key)?;

    // The merger FFN width exists only in the tensor shapes; read it from mm.gate.weight.
    let gate_info = lookup_tensor("mm.gate.weight")
        .ok_or_else(|| GgufError::MissingTensor("mm.gate.weight".to_owned()))?;
    if gate_info.dims().len() != 2 {
        return Err(GgufError::TensorShapeMismatch {
            tensor: "mm.gate.weight".to_owned(),
            expected: vec![u64::from(projection_dim), 0],
            actual: gate_info.dims().to_vec(),
        });
    }
    let merger_ffn_length =
        u32::try_from(gate_info.dims()[1]).map_err(|_| GgufError::InvalidTensorDims)?;
    if merger_ffn_length == 0 {
        return Err(GgufError::InvalidTensorDims);
    }

    let vision = Glm5VisionConfig::new(
        patch_size,
        spatial_merge_size,
        image_size,
        embedding_length,
        feed_forward_length,
        block_count,
        head_count,
        projection_dim,
        merger_ffn_length,
        image_min_pixels,
        image_max_pixels,
        swiglu_clamp,
        layer_norm_eps,
        // The 2D axial vision RoPE base is a fixed property of the glm5v tower.
        10_000.0,
        image_mean,
        image_std,
    )
    .map_err(GgufError::Vision)?;

    if usize::try_from(block_count)
        .map(|n| n > MAX_MODEL_LAYERS)
        .unwrap_or(true)
    {
        return Err(GgufError::LimitExceeded {
            field: "clip.vision.block_count",
            actual: u64::from(block_count),
            limit: MAX_MODEL_LAYERS as u64,
        });
    }

    let require = |name: &str, expected: &[u64]| -> Result<MmprojTensor, GgufError> {
        require_mmproj_tensor(&lookup_tensor, name, expected)
    };
    let n = u64::from(embedding_length);
    let f = u64::from(feed_forward_length);
    let hd = u64::from(vision.head_dim());
    let p = u64::from(projection_dim);
    let mf = u64::from(merger_ffn_length);
    let ps = u64::from(patch_size);
    let msz = u64::from(spatial_merge_size);

    let patch_embd = require("v.patch_embd.weight", &[ps, ps, 3, n])?;
    let patch_embd_alt = require("v.patch_embd.weight.1", &[ps, ps, 3, n])?;
    let patch_embd_bias = require("v.patch_embd.bias", &[n])?;
    let mut blocks = Vec::with_capacity(block_count as usize);
    for il in 0..block_count {
        let name = |suffix: &str| format!("v.blk.{il}.{suffix}");
        blocks.push(Glm5MmprojBlock {
            ln1: require(&name("ln1.weight"), &[n])?,
            attn_qkv: require(&name("attn_qkv.weight"), &[n, 3 * n])?,
            attn_qkv_bias: require(&name("attn_qkv.bias"), &[3 * n])?,
            attn_q_norm: require(&name("attn_q_norm.weight"), &[hd])?,
            attn_k_norm: require(&name("attn_k_norm.weight"), &[hd])?,
            attn_out: require(&name("attn_out.weight"), &[n, n])?,
            attn_out_bias: require(&name("attn_out.bias"), &[n])?,
            ln2: require(&name("ln2.weight"), &[n])?,
            ffn_gate: require(&name("ffn_gate.weight"), &[n, f])?,
            ffn_gate_bias: require(&name("ffn_gate.bias"), &[f])?,
            ffn_up: require(&name("ffn_up.weight"), &[n, f])?,
            ffn_up_bias: require(&name("ffn_up.bias"), &[f])?,
            ffn_down: require(&name("ffn_down.weight"), &[f, n])?,
            ffn_down_bias: require(&name("ffn_down.bias"), &[n])?,
        });
    }
    let post_ln = require("v.post_ln.weight", &[n])?;
    let patch_merger = require("mm.patch_merger.weight", &[msz, msz, n, p])?;
    let patch_merger_bias = require("mm.patch_merger.bias", &[p])?;
    let fc = require("mm.model.fc.weight", &[p, p])?;
    let post_norm = require("mm.post_norm.weight", &[p])?;
    let post_norm_bias = require("mm.post_norm.bias", &[p])?;
    let gate = require("mm.gate.weight", &[p, mf])?;
    let up = require("mm.up.weight", &[p, mf])?;
    let down = require("mm.down.weight", &[mf, p])?;

    Ok(Glm5MmprojSpec {
        vision,
        patch_embd,
        patch_embd_alt,
        patch_embd_bias,
        blocks,
        post_ln,
        patch_merger,
        patch_merger_bias,
        fc,
        post_norm,
        post_norm_bias,
        gate,
        up,
        down,
    })
}

/// Looks a tensor up, requires its exact GGML dimensions, and refuses any storage type beyond
/// the dense `F32`/`Bf16` pair a projector checkpoint carries.
fn require_mmproj_tensor<'a>(
    lookup_tensor: impl Fn(&str) -> Option<&'a GgufTensorInfo>,
    name: &str,
    expected: &[u64],
) -> Result<MmprojTensor, GgufError> {
    let info = lookup_tensor(name).ok_or_else(|| GgufError::MissingTensor(name.to_owned()))?;
    if info.dims() != expected {
        return Err(GgufError::TensorShapeMismatch {
            tensor: name.to_owned(),
            expected: expected.to_vec(),
            actual: info.dims().to_vec(),
        });
    }
    if !matches!(info.ggml_type(), GgmlType::F32 | GgmlType::Bf16) {
        return Err(GgufError::UnsupportedQuantForInference(info.ggml_type()));
    }
    Ok(MmprojTensor {
        name: name.to_owned(),
        dims: info.dims().to_vec(),
        ggml_type: info.ggml_type(),
        data_rel_offset: info.data_rel_offset(),
        byte_len: info.byte_len(),
    })
}

fn align_up(offset: u64, alignment: u64) -> Option<u64> {
    let rem = offset % alignment;
    if rem == 0 {
        Some(offset)
    } else {
        offset.checked_add(alignment - rem)
    }
}

fn read_u8(r: &mut impl Read) -> Result<u8, GgufError> {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf).map_err(GgufError::Io)?;
    Ok(buf[0])
}

fn read_u16(r: &mut impl Read) -> Result<u16, GgufError> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf).map_err(GgufError::Io)?;
    Ok(u16::from_le_bytes(buf))
}

fn read_u32(r: &mut impl Read) -> Result<u32, GgufError> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).map_err(GgufError::Io)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64(r: &mut impl Read) -> Result<u64, GgufError> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf).map_err(GgufError::Io)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_string<R: Read + Seek>(
    r: &mut R,
    budget: &mut MetadataBudget,
) -> Result<String, GgufError> {
    let len = read_u64(r)?;
    if len > MAX_STRING_BYTES {
        return Err(GgufError::LimitExceeded {
            field: "string_len",
            actual: len,
            limit: MAX_STRING_BYTES,
        });
    }
    let pos = r.stream_position().map_err(GgufError::Io)?;
    let end = pos.checked_add(len).ok_or(GgufError::SizeOverflow)?;
    if end > budget.file_len {
        return Err(GgufError::TruncatedMetadata);
    }
    budget.charge_bytes(len)?;
    let len_usize = usize::try_from(len).map_err(|_| GgufError::SizeOverflow)?;
    let mut buf = vec![0u8; len_usize];
    r.read_exact(&mut buf).map_err(GgufError::Io)?;
    String::from_utf8(buf).map_err(|_| GgufError::InvalidUtf8)
}

fn fixed_scalar_size(val_type: u32) -> Option<u64> {
    match val_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn validate_value_type(val_type: u32) -> Result<(), GgufError> {
    if val_type <= 12 {
        Ok(())
    } else {
        Err(GgufError::UnsupportedValueType(val_type))
    }
}

fn seek_forward_bounded<R: Seek>(r: &mut R, delta: u64, file_len: u64) -> Result<(), GgufError> {
    let pos = r.stream_position().map_err(GgufError::Io)?;
    let target = pos.checked_add(delta).ok_or(GgufError::SizeOverflow)?;
    if target > file_len {
        return Err(GgufError::TruncatedMetadata);
    }
    let delta_i64 = i64::try_from(delta).map_err(|_| GgufError::SizeOverflow)?;
    r.seek(SeekFrom::Current(delta_i64))
        .map_err(GgufError::Io)?;
    Ok(())
}

fn read_value<R: Read + Seek>(
    r: &mut R,
    val_type: u32,
    depth: u8,
    budget: &mut MetadataBudget,
) -> Result<GgufValue, GgufError> {
    if depth > MAX_ARRAY_DEPTH {
        return Err(GgufError::NestedArrayTooDeep);
    }
    validate_value_type(val_type)?;
    budget.charge_items(1)?;
    match val_type {
        0 => Ok(GgufValue::U8(read_u8(r)?)),
        1 => Ok(GgufValue::I8(read_u8(r)? as i8)),
        2 => Ok(GgufValue::U16(read_u16(r)?)),
        3 => Ok(GgufValue::I16(read_u16(r)? as i16)),
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_u32(r)? as i32)),
        6 => Ok(GgufValue::F32(f32::from_bits(read_u32(r)?))),
        7 => match read_u8(r)? {
            0 => Ok(GgufValue::Bool(false)),
            1 => Ok(GgufValue::Bool(true)),
            _ => Err(GgufError::InvalidMetadataValue("bool")),
        },
        8 => Ok(GgufValue::String(read_string(r, budget)?)),
        9 => {
            let elem_type = read_u32(r)?;
            validate_value_type(elem_type)?;
            let count = read_u64(r)?;
            if count > MAX_SKIPPED_ARRAY_LEN {
                return Err(GgufError::LimitExceeded {
                    field: "array_len",
                    actual: count,
                    limit: MAX_SKIPPED_ARRAY_LEN,
                });
            }
            if count > MAX_MATERIALIZED_ARRAY_LEN {
                let byte_offset = r.stream_position().map_err(GgufError::Io)?;
                skip_array_elements(r, elem_type, count, depth + 1, budget.file_len)?;
                Ok(GgufValue::SkippedArray {
                    elem_type,
                    len: count,
                    byte_offset,
                })
            } else {
                let pos = r.stream_position().map_err(GgufError::Io)?;
                let min_elem_bytes = fixed_scalar_size(elem_type).unwrap_or(1);
                let remaining = budget.file_len.saturating_sub(pos);
                let cap = count.min(remaining / min_elem_bytes) as usize;
                let mut items = Vec::with_capacity(cap);
                for _ in 0..count {
                    items.push(read_value(r, elem_type, depth + 1, budget)?);
                }
                Ok(GgufValue::Array(items))
            }
        }
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_u64(r)? as i64)),
        12 => Ok(GgufValue::F64(f64::from_bits(read_u64(r)?))),
        other => Err(GgufError::UnsupportedValueType(other)),
    }
}

fn skip_array_elements<R: Read + Seek>(
    r: &mut R,
    elem_type: u32,
    count: u64,
    depth: u8,
    file_len: u64,
) -> Result<(), GgufError> {
    if depth > MAX_ARRAY_DEPTH {
        return Err(GgufError::NestedArrayTooDeep);
    }
    validate_value_type(elem_type)?;
    if let Some(elem_size) = fixed_scalar_size(elem_type) {
        let skip_bytes = count
            .checked_mul(elem_size)
            .ok_or(GgufError::SizeOverflow)?;
        seek_forward_bounded(r, skip_bytes, file_len)?;
        return Ok(());
    }
    if elem_type == 8 {
        for _ in 0..count {
            let len = read_u64(r)?;
            if len > MAX_STRING_BYTES {
                return Err(GgufError::LimitExceeded {
                    field: "skipped_string_len",
                    actual: len,
                    limit: MAX_STRING_BYTES,
                });
            }
            seek_forward_bounded(r, len, file_len)?;
        }
        return Ok(());
    }
    // Nested array (`elem_type == 9`): skip recursively without materializing into RAM.
    for _ in 0..count {
        let inner_type = read_u32(r)?;
        validate_value_type(inner_type)?;
        let inner_count = read_u64(r)?;
        if inner_count > MAX_SKIPPED_ARRAY_LEN {
            return Err(GgufError::LimitExceeded {
                field: "nested_array_len",
                actual: inner_count,
                limit: MAX_SKIPPED_ARRAY_LEN,
            });
        }
        skip_array_elements(r, inner_type, inner_count, depth + 1, file_len)?;
    }
    Ok(())
}

/// Errors encountered while reading or validating a GGUF file.
#[derive(Debug)]
pub enum GgufError {
    Io(std::io::Error),
    InvalidMagic([u8; 4]),
    UnsupportedVersion(u32),
    UnsupportedValueType(u32),
    UnsupportedGgmlType(u32),
    UnsupportedQuantForInference(GgmlType),
    UnsupportedArchitecture(String),
    TensorShapeMismatch {
        tensor: String,
        expected: Vec<u64>,
        actual: Vec<u64>,
    },
    InvalidAlignment(u64),
    InvalidTensorDims,
    UnalignedTensorInnerDim {
        ne0: u64,
        block_elems: u64,
    },
    UnalignedTensorOffset {
        tensor: String,
        offset: u64,
        alignment: u64,
    },
    InvalidUtf8,
    TruncatedMetadata,
    NestedArrayTooDeep,
    SizeOverflow,
    LimitExceeded {
        field: &'static str,
        actual: u64,
        limit: u64,
    },
    DuplicateMetadataKey(String),
    /// A tensor payload handed to the writer does not have the byte length its type and dims need.
    TensorPayloadLen {
        tensor: String,
        expected: u64,
        actual: u64,
    },
    DuplicateTensorName(String),
    MissingTensor(String),
    MissingMetadata(&'static str),
    InvalidMetadataValue(&'static str),
    TensorOutOfBounds {
        tensor: String,
        end: u64,
        file_len: u64,
    },
    SliceOutOfBounds {
        tensor: String,
        requested_end: u64,
        tensor_bytes: u64,
    },
    InvalidShard {
        path: PathBuf,
        reason: &'static str,
    },
    ForeignTensorSlice,
    Config(ConfigError),
    Qwen4(Qwen4Error),
    Glm5(Glm5Error),
    Vision(Glm5VisionError),
    /// A multimodal projector names a projector type this engine does not carry.
    UnsupportedProjectorType(String),
    /// A projector's output width differs from the paired text model's embedding width.
    ProjectorTextMismatch {
        projector_dim: u64,
        text_hidden: usize,
    },
    /// A projector's tensors do not form a valid vision tower.
    VisionTower(Glm5VisionTowerError),
}

impl From<ConfigError> for GgufError {
    fn from(value: ConfigError) -> Self {
        Self::Config(value)
    }
}

impl From<Qwen4Error> for GgufError {
    fn from(value: Qwen4Error) -> Self {
        Self::Qwen4(value)
    }
}

impl From<Glm5Error> for GgufError {
    fn from(value: Glm5Error) -> Self {
        Self::Glm5(value)
    }
}

impl From<Glm5VisionError> for GgufError {
    fn from(value: Glm5VisionError) -> Self {
        Self::Vision(value)
    }
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "GGUF I/O error: {err}"),
            Self::TensorPayloadLen {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "tensor `{tensor}` payload is {actual} bytes, its type and dims need {expected}"
            ),
            Self::InvalidMagic(m) => write!(f, "invalid GGUF magic: {m:?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported GGUF version: {v}"),
            Self::UnsupportedValueType(t) => write!(f, "unsupported GGUF value type: {t}"),
            Self::UnsupportedGgmlType(t) => write!(f, "unsupported GGML tensor type: {t}"),
            Self::UnsupportedQuantForInference(t) => {
                write!(f, "GGML type {t:?} is not yet supported for CPU inference")
            }
            Self::UnsupportedArchitecture(a) => write!(f, "unsupported architecture `{a}`"),
            Self::TensorShapeMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "tensor `{tensor}` shape mismatch: expected {expected:?}, got {actual:?}"
            ),
            Self::InvalidAlignment(a) => write!(f, "invalid GGUF alignment: {a}"),
            Self::InvalidTensorDims => write!(f, "invalid tensor dimensions"),
            Self::UnalignedTensorInnerDim { ne0, block_elems } => write!(
                f,
                "tensor inner dim {ne0} not a multiple of block size {block_elems}"
            ),
            Self::UnalignedTensorOffset {
                tensor,
                offset,
                alignment,
            } => write!(
                f,
                "tensor `{tensor}` offset {offset} not aligned to {alignment} bytes"
            ),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 in GGUF string"),
            Self::TruncatedMetadata => write!(f, "GGUF metadata truncated past end of file"),
            Self::NestedArrayTooDeep => write!(f, "nested GGUF array exceeds depth limit"),
            Self::SizeOverflow => write!(f, "GGUF byte size arithmetic overflow"),
            Self::LimitExceeded {
                field,
                actual,
                limit,
            } => write!(f, "GGUF field `{field}` ({actual}) exceeds cap ({limit})"),
            Self::DuplicateMetadataKey(k) => write!(f, "duplicate GGUF metadata key `{k}`"),
            Self::DuplicateTensorName(name) => write!(f, "duplicate tensor `{name}`"),
            Self::MissingTensor(name) => write!(f, "missing tensor `{name}`"),
            Self::MissingMetadata(key) => write!(f, "missing required GGUF metadata `{key}`"),
            Self::InvalidMetadataValue(key) => write!(f, "invalid GGUF metadata `{key}`"),
            Self::TensorOutOfBounds {
                tensor,
                end,
                file_len,
            } => write!(
                f,
                "tensor `{tensor}` end ({end}) exceeds file length ({file_len})"
            ),
            Self::SliceOutOfBounds {
                tensor,
                requested_end,
                tensor_bytes,
            } => write!(
                f,
                "slice end ({requested_end}) exceeds tensor `{tensor}` size ({tensor_bytes})"
            ),
            Self::InvalidShard { path, reason } => {
                write!(f, "invalid GGUF shard `{}`: {reason}", path.display())
            }
            Self::ForeignTensorSlice => {
                f.write_str("mapped tensor slice handle does not belong to this GGUF map")
            }
            Self::Config(err) => write!(f, "model config error: {err}"),
            Self::Qwen4(err) => write!(f, "Qwen4 config error: {err}"),
            Self::Glm5(err) => write!(f, "GLM-5.3-Flash config error: {err}"),
            Self::Vision(err) => write!(f, "vision config error: {err}"),
            Self::UnsupportedProjectorType(t) => {
                write!(f, "unsupported multimodal projector type `{t}`")
            }
            Self::ProjectorTextMismatch {
                projector_dim,
                text_hidden,
            } => write!(
                f,
                "projector output width {projector_dim} does not match the text model's \
                 embedding width {text_hidden}"
            ),
            Self::VisionTower(e) => write!(f, "vision tower: {e}"),
        }
    }
}

impl From<Glm5VisionTowerError> for GgufError {
    fn from(value: Glm5VisionTowerError) -> Self {
        Self::VisionTower(value)
    }
}

impl std::error::Error for GgufError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_writer::{GgufKv, GgufTensorData, write_gguf_file};
    use fwe_core::quant::IQ4_XS_BLOCK_BYTES;

    #[test]
    fn parses_synthetic_qwen35_gguf_and_streams_tensor_slice()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("qwen35.gguf");

        let mut payload = vec![0u8; 4 * IQ4_XS_BLOCK_BYTES];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let kvs = [
            GgufKv::Str("general.architecture", "qwen35"),
            GgufKv::U32("qwen35.block_count", 5),
            GgufKv::U32("qwen35.nextn_predict_layers", 1),
            GgufKv::U32("qwen35.embedding_length", 256),
            GgufKv::U32("qwen35.feed_forward_length", 512),
            GgufKv::U32("qwen35.context_length", 4096),
            GgufKv::U32("qwen35.attention.head_count", 4),
            GgufKv::U32("qwen35.attention.head_count_kv", 2),
            GgufKv::U32("qwen35.attention.key_length", 64),
            GgufKv::U32("qwen35.attention.value_length", 64),
            GgufKv::F32("qwen35.attention.layer_norm_rms_epsilon", 1e-6),
            GgufKv::F32("qwen35.rope.freq_base", 10_000_000.0),
            GgufKv::U32("qwen35.rope.dimension_count", 16),
            GgufKv::U32Array("qwen35.rope.dimension_sections", &[3, 3, 2, 0]),
            GgufKv::U32("qwen35.ssm.conv_kernel", 4),
            GgufKv::U32("qwen35.ssm.state_size", 32),
            GgufKv::U32("qwen35.ssm.group_count", 2),
            GgufKv::U32("qwen35.ssm.time_step_rank", 4),
            GgufKv::U32("qwen35.ssm.inner_size", 128),
            GgufKv::U32("qwen35.full_attention_interval", 4),
            GgufKv::U32("tokenizer.ggml.eos_token_id", 2),
        ];
        let emb_payload = vec![0u8; 256 * 16 * 4];
        let tensors = [
            GgufTensorData {
                name: "token_embd.weight",
                dims: &[256, 16],
                ggml_type: GgmlType::F32,
                payload: &emb_payload,
            },
            GgufTensorData {
                name: "blk.0.ffn_gate.weight",
                dims: &[256, 4],
                ggml_type: GgmlType::Iq4Xs,
                payload: &payload,
            },
        ];
        write_gguf_file(&path, &kvs, &tensors)?;

        let mut gguf = GgufFile::open(&path)?;
        let cfg = gguf.extract_qwen35_config()?;
        assert_eq!(cfg.num_layers(), 4);
        assert_eq!(cfg.linear_attention_layer_count(), 3);
        assert_eq!(cfg.full_attention_layer_count(), 1);
        assert_eq!(cfg.mtp().num_hidden_layers(), 1);
        assert_eq!(cfg.vocab_size(), 16);

        let mut row2 = vec![0u8; IQ4_XS_BLOCK_BYTES];
        gguf.read_tensor_slice(
            "blk.0.ffn_gate.weight",
            (2 * IQ4_XS_BLOCK_BYTES) as u64,
            &mut row2,
        )?;
        assert_eq!(
            row2.as_slice(),
            &payload[2 * IQ4_XS_BLOCK_BYTES..3 * IQ4_XS_BLOCK_BYTES]
        );
        Ok(())
    }

    #[test]
    fn rejects_bad_magic_truncated_tensor_and_truncated_skipped_array()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;

        // 1. Bad magic
        let bad_path = dir.path().join("bad.gguf");
        std::fs::write(&bad_path, b"NOPE\x03\x00\x00\x00")?;
        assert!(matches!(
            GgufFile::open(&bad_path),
            Err(GgufError::InvalidMagic(_))
        ));

        // 2. Truncated tensor payload
        let trunc_path = dir.path().join("trunc.gguf");
        let full_payload = vec![0u8; 4 * IQ4_XS_BLOCK_BYTES];
        write_gguf_file(
            &trunc_path,
            &[GgufKv::Str("general.architecture", "qwen35")],
            &[GgufTensorData {
                name: "blk.0.ffn_gate.weight",
                dims: &[256, 4],
                ggml_type: GgmlType::Iq4Xs,
                payload: &full_payload,
            }],
        )?;
        let bytes = std::fs::read(&trunc_path)?;
        std::fs::write(&trunc_path, &bytes[..bytes.len() - 64])?;
        assert!(matches!(
            GgufFile::open(&trunc_path),
            Err(GgufError::TensorOutOfBounds { .. })
        ));

        // 3. Truncated skipped array (claims 5000 u32s but file ends immediately)
        let skip_path = dir.path().join("trunc_skip.gguf");
        let mut raw = Vec::new();
        raw.extend_from_slice(&GGUF_MAGIC);
        raw.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
        raw.extend_from_slice(&1u64.to_le_bytes()); // 1 kv
        raw.extend_from_slice(&3u64.to_le_bytes());
        raw.extend_from_slice(b"arr");
        raw.extend_from_slice(&9u32.to_le_bytes()); // array
        raw.extend_from_slice(&4u32.to_le_bytes()); // u32
        raw.extend_from_slice(&5000u64.to_le_bytes()); // > MAX_MATERIALIZED_ARRAY_LEN, no data
        std::fs::write(&skip_path, &raw)?;
        assert!(matches!(
            GgufFile::open(&skip_path),
            Err(GgufError::TruncatedMetadata)
        ));

        // 4. Duplicate KV key rejected
        let dup_path = dir.path().join("dup.gguf");
        let mut dup = Vec::new();
        dup.extend_from_slice(&GGUF_MAGIC);
        dup.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        dup.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
        dup.extend_from_slice(&2u64.to_le_bytes()); // 2 kvs
        for v in [1u32, 2] {
            dup.extend_from_slice(&1u64.to_le_bytes());
            dup.push(b'k');
            dup.extend_from_slice(&4u32.to_le_bytes()); // u32
            dup.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&dup_path, &dup)?;
        assert!(matches!(
            GgufFile::open(&dup_path),
            Err(GgufError::DuplicateMetadataKey(_))
        ));

        // 5. Oversized block_count rejected without OOM
        let big_layers_path = dir.path().join("big_layers.gguf");
        write_gguf_file(
            &big_layers_path,
            &[
                GgufKv::Str("general.architecture", "qwen35"),
                GgufKv::U32("qwen35.block_count", u32::MAX),
            ],
            &[],
        )?;
        let gguf = GgufFile::open(&big_layers_path)?;
        assert!(matches!(
            gguf.extract_qwen35_config(),
            Err(GgufError::LimitExceeded {
                field: "qwen35.block_count",
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn streams_large_skipped_string_and_i32_arrays_on_demand()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("skipped_arrays.gguf");
        let n: u64 = MAX_MATERIALIZED_ARRAY_LEN + 32;

        let mut raw = Vec::new();
        raw.extend_from_slice(&GGUF_MAGIC);
        raw.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
        raw.extend_from_slice(&2u64.to_le_bytes()); // 2 kvs

        // 1. Large string array
        let k1 = "tokenizer.ggml.tokens";
        raw.extend_from_slice(&(k1.len() as u64).to_le_bytes());
        raw.extend_from_slice(k1.as_bytes());
        raw.extend_from_slice(&9u32.to_le_bytes()); // array
        raw.extend_from_slice(&8u32.to_le_bytes()); // string
        raw.extend_from_slice(&n.to_le_bytes());
        for i in 0..n {
            let s = format!("t{i}");
            raw.extend_from_slice(&(s.len() as u64).to_le_bytes());
            raw.extend_from_slice(s.as_bytes());
        }

        // 2. Large i32 array
        let k2 = "tokenizer.ggml.token_type";
        raw.extend_from_slice(&(k2.len() as u64).to_le_bytes());
        raw.extend_from_slice(k2.as_bytes());
        raw.extend_from_slice(&9u32.to_le_bytes()); // array
        raw.extend_from_slice(&5u32.to_le_bytes()); // i32
        raw.extend_from_slice(&n.to_le_bytes());
        for i in 0..n {
            raw.extend_from_slice(&((i % 5) as i32).to_le_bytes());
        }

        std::fs::write(&path, &raw)?;
        let mut gguf = GgufFile::open(&path)?;
        assert!(matches!(
            gguf.metadata().get(k1),
            Some(GgufValue::SkippedArray { elem_type: 8, len, .. }) if *len == n
        ));

        let toks = gguf.read_string_array(k1, (n as usize) + 1, 1024 * 1024)?;
        assert_eq!(toks.len(), n as usize);
        assert_eq!(toks[0], "t0");
        assert_eq!(toks[(n - 1) as usize], format!("t{}", n - 1));

        let types = gguf
            .read_i32_array(k2, (n as usize) + 1)?
            .ok_or("missing token_type")?;
        assert_eq!(types.len(), n as usize);
        assert_eq!(types[7], 2);

        // Enforces caller entry cap.
        assert!(matches!(
            gguf.read_string_array(k1, 16, 1024 * 1024),
            Err(GgufError::LimitExceeded { .. })
        ));
        Ok(())
    }

    #[test]
    fn opens_two_shard_qwen4_gguf_extracts_config_and_reads_engram_slice()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let s1 = dir.path().join("qwen4-00001-of-00002.gguf");
        let s2 = dir.path().join("qwen4-00002-of-00002.gguf");

        let embd_payload = vec![0u8; 4 * 16 * 4]; // [16, 4] F32
        let mut ple_payload = Vec::with_capacity(4 * 40 * 4);
        for row in 0..40u32 {
            for col in 0..4u32 {
                ple_payload.extend_from_slice(&((row * 10 + col) as f32).to_le_bytes());
            }
        }

        write_gguf_file(
            &s1,
            &[
                GgufKv::Str("general.architecture", "qwen4exp"),
                GgufKv::U32("split.no", 0),
                GgufKv::U32("split.count", 2),
                GgufKv::U32("split.tensors.count", 2),
                GgufKv::U32("qwen4exp.block_count", 5),
                GgufKv::U32("qwen4exp.nextn_predict_layers", 1),
                GgufKv::U32("qwen4exp.embedding_length", 16),
                GgufKv::U32("qwen4exp.context_length", 65536),
                GgufKv::F32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6),
                GgufKv::U32("qwen4exp.attention.head_count", 4),
                GgufKv::U32("qwen4exp.attention.head_count_kv", 2),
                GgufKv::U32("qwen4exp.attention.key_length", 16),
                GgufKv::U32("qwen4exp.attention.value_length", 16),
                GgufKv::U32("qwen4exp.rope.dimension_count", 8),
                GgufKv::F32("qwen4exp.rope.freq_base", 10_000_000.0),
                GgufKv::U32Array("qwen4exp.rope.dimension_sections", &[2, 1, 1, 0]),
                GgufKv::BoolArray(
                    "qwen4exp.attention.recurrent_layers",
                    &[true, true, true, false, false],
                ),
                GgufKv::U32("qwen4exp.ssm.conv_kernel", 4),
                GgufKv::U32("qwen4exp.ssm.state_size", 8),
                GgufKv::U32("qwen4exp.ssm.group_count", 2),
                GgufKv::U32("qwen4exp.ssm.time_step_rank", 4),
                GgufKv::U32("qwen4exp.ssm.inner_size", 32),
                GgufKv::U32("qwen4exp.hyper_connection.count", 4),
                GgufKv::U32("qwen4exp.hyper_connection.low_rank", 8),
                GgufKv::U32("qwen4exp.attention.indexer.head_count", 2),
                GgufKv::U32("qwen4exp.attention.indexer.key_length", 16),
                GgufKv::U32("qwen4exp.attention.indexer.top_k", 16),
                GgufKv::U32Array("qwen4exp.attention.compress_ratios", &[0, 0, 0, 4, 4]),
                GgufKv::U32("qwen4exp.expert_count", 8),
                GgufKv::U32("qwen4exp.expert_used_count", 2),
                GgufKv::U32("qwen4exp.expert_feed_forward_length", 16),
                GgufKv::U32("qwen4exp.expert_shared_feed_forward_length", 16),
                GgufKv::U32Array("qwen4exp.ple.layers", &[1]),
                GgufKv::U32("qwen4exp.ple.ngram_size", 3),
                GgufKv::U32("qwen4exp.ple.heads_per_ngram", 2),
                GgufKv::U32("qwen4exp.embedding_length_per_layer_input", 4),
                GgufKv::U32("qwen4exp.ple.conv_kernel", 4),
                GgufKv::U32("qwen4exp.ple.eos_token_id", 2),
                GgufKv::U64Array("qwen4exp.ple.layer_multipliers", &[3, 5, 7]),
                GgufKv::U64Array("qwen4exp.ple.head_offsets", &[0, 7, 16, 27]),
                GgufKv::U64Array("qwen4exp.ple.head_vocab_sizes", &[7, 9, 11, 13]),
                GgufKv::U32("tokenizer.ggml.eos_token_id", 2),
            ],
            &[GgufTensorData {
                name: "token_embd.weight",
                dims: &[16, 4],
                ggml_type: GgmlType::F32,
                payload: &embd_payload,
            }],
        )?;

        write_gguf_file(
            &s2,
            &[
                GgufKv::U32("split.no", 1),
                GgufKv::U32("split.count", 2),
                GgufKv::U32("split.tensors.count", 2),
            ],
            &[GgufTensorData {
                name: "per_layer_token_embd.weight",
                dims: &[4, 40],
                ggml_type: GgmlType::F32,
                payload: &ple_payload,
            }],
        )?;

        // Opening via either shard 1 or shard 2 yields the same unified view.
        let sharded = ShardedGgufFile::open(&s2)?;
        assert_eq!(sharded.shard_count(), 2);
        assert_eq!(sharded.tensors().len(), 2);
        assert_eq!(sharded.tensor_shard_index("token_embd.weight"), Some(0));
        assert_eq!(
            sharded.tensor_shard_index("per_layer_token_embd.weight"),
            Some(1)
        );
        let cfg = sharded.extract_qwen4_config()?;
        assert_eq!(cfg.num_layers(), 4);
        assert_eq!(cfg.mtp().num_hidden_layers(), 1);
        assert_eq!(cfg.linear_attention_layer_count(), 3);
        assert_eq!(cfg.full_attention_layer_count(), 1);
        assert_eq!(cfg.moe().num_experts(), 8);
        assert_eq!(cfg.moe().experts_per_tok(), 2);
        let ple = cfg.ple().ok_or("missing ple")?;
        assert_eq!(ple.layer_index(), 1);
        assert_eq!(ple.min_table_rows(), 40);

        // Positional zero-seek read of row 17 from shard 2's PLE table.
        let mut row17 = [0u8; 16];
        sharded.read_tensor_slice_at("per_layer_token_embd.weight", 17 * 16, &mut row17)?;
        let vals: Vec<f32> = row17
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(vals, vec![170.0, 171.0, 172.0, 173.0]);

        // Read-ahead hints validate the range like a read does.
        sharded.advise_tensor_slice_willneed("per_layer_token_embd.weight", 17 * 16, 16)?;
        sharded.advise_tensor_slice_willneed("per_layer_token_embd.weight", 39 * 16, 16)?;
        // A zero-length hint is a no-op (never "to end of file") but is still range-checked.
        sharded.advise_tensor_slice_willneed("per_layer_token_embd.weight", 40 * 16, 0)?;
        assert!(matches!(
            sharded.advise_tensor_slice_willneed("per_layer_token_embd.weight", 40 * 16 + 1, 0),
            Err(GgufError::SliceOutOfBounds { .. })
        ));
        assert!(matches!(
            sharded.advise_tensor_slice_willneed("per_layer_token_embd.weight", 40 * 16, 16),
            Err(GgufError::SliceOutOfBounds { .. })
        ));
        assert!(matches!(
            sharded.advise_tensor_slice_willneed("missing.weight", 0, 16),
            Err(GgufError::MissingTensor(_))
        ));
        Ok(())
    }

    fn write_test_glm5_gguf(
        path: &Path,
        overrides: &[(&'static str, GgufValue)],
        omitted: &[&'static str],
        out_dims: &[u64],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut meta: Vec<(&'static str, GgufValue)> = vec![
            (
                "general.architecture",
                GgufValue::String("glm5-next".into()),
            ),
            ("glm5-next.block_count", GgufValue::U32(5)),
            ("glm5-next.nextn_predict_layers", GgufValue::U32(1)),
            ("glm5-next.context_length", GgufValue::U32(1_048_576)),
            ("glm5-next.embedding_length", GgufValue::U32(64)),
            ("glm5-next.feed_forward_length", GgufValue::U32(128)),
            ("glm5-next.attention.head_count", GgufValue::U32(2)),
            (
                "glm5-next.attention.layer_norm_rms_epsilon",
                GgufValue::F32(1e-5),
            ),
            (
                "glm5-next.attention.layer_norm_epsilon",
                GgufValue::F32(1e-6),
            ),
            (
                "glm5-next.attention.head_count_kv",
                GgufValue::Array(vec![
                    GgufValue::U32(0),
                    GgufValue::U32(0),
                    GgufValue::U32(0),
                    GgufValue::U32(1),
                    GgufValue::U32(1),
                ]),
            ),
            ("glm5-next.rope.dimension_count", GgufValue::U32(0)),
            ("glm5-next.attention.q_lora_rank", GgufValue::U32(32)),
            ("glm5-next.attention.kv_lora_rank", GgufValue::U32(64)),
            ("glm5-next.attention.key_length", GgufValue::U32(64)),
            ("glm5-next.attention.value_length", GgufValue::U32(64)),
            ("glm5-next.attention.key_length_mla", GgufValue::U32(32)),
            ("glm5-next.attention.value_length_mla", GgufValue::U32(32)),
            ("glm5-next.ssm.conv_kernel", GgufValue::U32(4)),
            ("glm5-next.kda.head_dim", GgufValue::U32(32)),
            ("glm5-next.kda.gate_lower_bound", GgufValue::F32(-5.0)),
            ("glm5-next.attention.indexer.head_count", GgufValue::U32(4)),
            ("glm5-next.attention.indexer.key_length", GgufValue::U32(16)),
            ("glm5-next.attention.indexer.top_k", GgufValue::U32(16)),
            ("glm5-next.attention.indexer.kpool", GgufValue::U32(4)),
            ("glm5-next.hyper_connection.count", GgufValue::U32(4)),
            (
                "glm5-next.hyper_connection.sinkhorn_iterations",
                GgufValue::U32(20),
            ),
            ("glm5-next.hyper_connection.epsilon", GgufValue::F32(1e-6)),
            ("glm5-next.leading_dense_block_count", GgufValue::U32(3)),
            ("glm5-next.expert_count", GgufValue::U32(8)),
            ("glm5-next.expert_used_count", GgufValue::U32(2)),
            ("glm5-next.expert_group_count", GgufValue::U32(1)),
            ("glm5-next.expert_group_used_count", GgufValue::U32(1)),
            ("glm5-next.expert_gating_func", GgufValue::U32(2)),
            ("glm5-next.expert_weights_norm", GgufValue::Bool(true)),
            ("glm5-next.expert_weights_scale", GgufValue::F32(2.5)),
            ("glm5-next.expert_feed_forward_length", GgufValue::U32(64)),
            ("glm5-next.expert_shared_count", GgufValue::U32(1)),
            (
                "glm5-next.expert_shared_feed_forward_length",
                GgufValue::U32(64),
            ),
            ("glm5-next.swiglu_clamp_exp", GgufValue::F32(10.0)),
            ("glm5-next.vocab_size", GgufValue::U32(300)),
            ("tokenizer.ggml.eos_token_id", GgufValue::U32(280)),
            ("tokenizer.ggml.eot_token_id", GgufValue::U32(287)),
            ("tokenizer.ggml.eom_token_id", GgufValue::U32(289)),
        ];
        meta.retain(|(ek, _)| !omitted.contains(ek));
        for (k, v) in overrides {
            if let Some(slot) = meta.iter_mut().find(|(ek, _)| ek == k) {
                slot.1 = v.clone();
            } else {
                meta.push((k, v.clone()));
            }
        }

        let mut u32_arrays: Vec<Vec<u32>> = Vec::new();
        for (_, v) in &meta {
            if let GgufValue::Array(items) = v {
                u32_arrays.push(
                    items
                        .iter()
                        .filter_map(GgufValue::as_u64)
                        .map(|x| x as u32)
                        .collect(),
                );
            }
        }
        let mut u32_idx = 0usize;
        let mut kvs: Vec<GgufKv<'_>> = Vec::with_capacity(meta.len());
        for (k, v) in &meta {
            let kv = match v {
                GgufValue::String(s) => GgufKv::Str(k, s.as_str()),
                GgufValue::U32(x) => GgufKv::U32(k, *x),
                GgufValue::F32(x) => GgufKv::F32(k, *x),
                GgufValue::Bool(b) => GgufKv::Bool(k, *b),
                GgufValue::Array(_) => {
                    let slice = &u32_arrays[u32_idx];
                    u32_idx += 1;
                    GgufKv::U32Array(k, slice)
                }
                other => return Err(format!("unsupported test kv {other:?}").into()),
            };
            kvs.push(kv);
        }

        let embd_bytes = vec![0u8; (64 * 300 * 4) as usize];
        let out_elems: u64 = out_dims.iter().product();
        let out_bytes = vec![0u8; (out_elems * 4) as usize];
        let tensors = [
            GgufTensorData {
                name: "token_embd.weight",
                dims: &[64, 300],
                ggml_type: GgmlType::F32,
                payload: &embd_bytes,
            },
            GgufTensorData {
                name: "output.weight",
                dims: out_dims,
                ggml_type: GgmlType::F32,
                payload: &out_bytes,
            },
        ];
        write_gguf_file(path, &kvs, &tensors)?;
        Ok(())
    }

    #[test]
    fn extracts_glm5_config_and_rejects_invalid_metadata() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let ok_path = dir.path().join("glm5_ok.gguf");
        write_test_glm5_gguf(&ok_path, &[], &[], &[64, 300])?;

        let cfg = GgufFile::open(&ok_path)?.extract_glm5_config()?;
        let sharded_cfg = ShardedGgufFile::open(&ok_path)?.extract_glm5_config()?;
        assert_eq!(cfg, sharded_cfg);

        // Scalar `Bool(true)` and exact `trunk_layers` array for `indexer.types` are both valid.
        for (suffix, val) in [
            ("scalar", GgufValue::Bool(true)),
            (
                "arr",
                GgufValue::Array(vec![
                    GgufValue::U32(1),
                    GgufValue::U32(1),
                    GgufValue::U32(1),
                    GgufValue::U32(1),
                ]),
            ),
        ] {
            let p = dir.path().join(format!("glm5_idx_{suffix}.gguf"));
            write_test_glm5_gguf(
                &p,
                &[("glm5-next.attention.indexer.types", val)],
                &[],
                &[64, 300],
            )?;
            assert_eq!(GgufFile::open(&p)?.extract_glm5_config()?, cfg);
        }
        assert_eq!(cfg.hidden(), 64);
        assert_eq!(cfg.vocab_size(), 300);
        assert_eq!(cfg.context_length(), 1_048_576);
        assert!(!cfg.tie_word_embeddings());
        assert_eq!(cfg.bos_token_id(), None);
        assert_eq!(cfg.eos_token_ids(), &[280, 287, 289]);
        assert_eq!(cfg.cache_precision(), fwe_core::attention::KvPrecision::F16);
        assert_eq!(cfg.spec().layers(), 4);
        assert_eq!(cfg.spec().nextn_layers(), 1);
        assert_eq!(cfg.kda_layer_count(), 3);
        assert_eq!(cfg.dsa_layer_count(), 1);
        assert_eq!(cfg.swiglu_clamp_exp(4), Some(10.0));
        // Missing `swiglu_clamp_shexp` falls back to `swiglu_clamp_exp`.
        assert_eq!(cfg.swiglu_clamp_shexp(0), Some(10.0));

        let bad_cases: &[(&str, GgufValue)] = &[
            (
                "glm5-next.attention.indexer.kpool_select_tail",
                GgufValue::Bool(false),
            ),
            ("glm5-next.rope.dimension_count", GgufValue::U32(64)),
            ("glm5-next.hyper_connection.count", GgufValue::U32(2)),
            ("glm5-next.ssm.conv_kernel", GgufValue::U32(3)),
            (
                "glm5-next.attention.indexer.types",
                GgufValue::Array(vec![
                    GgufValue::U32(1),
                    GgufValue::U32(1),
                    GgufValue::U32(1),
                    GgufValue::U32(0),
                ]),
            ),
            ("glm5-next.attention.indexer.types", GgufValue::Bool(false)),
            (
                "glm5-next.attention.indexer.types",
                GgufValue::Array(vec![
                    GgufValue::U32(1),
                    GgufValue::U32(1),
                    GgufValue::U32(1),
                    GgufValue::U32(1),
                    GgufValue::U32(1),
                ]),
            ),
            (
                "glm5-next.feed_forward_length",
                GgufValue::Array(vec![GgufValue::U32(128), GgufValue::U32(128)]),
            ),
            (
                "glm5-next.attention.head_count",
                GgufValue::Array(vec![GgufValue::U32(2), GgufValue::U32(2)]),
            ),
            (
                "glm5-next.expert_used_count",
                GgufValue::Array(vec![GgufValue::U32(2), GgufValue::U32(2)]),
            ),
            (
                "glm5-next.expert_feed_forward_length",
                GgufValue::Array(vec![GgufValue::U32(64), GgufValue::U32(64)]),
            ),
            ("glm5-next.expert_gating_func", GgufValue::U32(1)),
            ("glm5-next.expert_weights_norm", GgufValue::Bool(false)),
            ("glm5-next.expert_group_count", GgufValue::U32(2)),
            ("glm5-next.expert_shared_count", GgufValue::U32(2)),
            ("glm5-next.nextn_predict_layers", GgufValue::U32(2)),
            (
                "glm5-next.attention.head_count_kv",
                GgufValue::Array(vec![
                    GgufValue::U32(0),
                    GgufValue::U32(0),
                    GgufValue::U32(0),
                    GgufValue::U32(1),
                    GgufValue::U32(0),
                ]),
            ),
            ("tokenizer.ggml.eot_token_id", GgufValue::U32(300)),
        ];

        for (idx, (key, val)) in bad_cases.iter().enumerate() {
            let p = dir.path().join(format!("glm5_bad_{idx}.gguf"));
            write_test_glm5_gguf(&p, &[(key, val.clone())], &[], &[64, 300])?;
            assert!(
                GgufFile::open(&p)?.extract_glm5_config().is_err(),
                "expected rejection for `{key}` = {val:?}"
            );
        }

        for (idx, missing_key) in [
            "glm5-next.rope.dimension_count",
            "glm5-next.attention.layer_norm_epsilon",
        ]
        .iter()
        .enumerate()
        {
            let p = dir.path().join(format!("glm5_missing_{idx}.gguf"));
            write_test_glm5_gguf(&p, &[], &[missing_key], &[64, 300])?;
            assert!(
                GgufFile::open(&p)?.extract_glm5_config().is_err(),
                "expected rejection when `{missing_key}` is omitted"
            );
        }

        let zero_blocks = dir.path().join("glm5_zero_blocks.gguf");
        write_test_glm5_gguf(
            &zero_blocks,
            &[("glm5-next.block_count", GgufValue::U32(0))],
            &[],
            &[64, 300],
        )?;
        assert!(matches!(
            GgufFile::open(&zero_blocks)?.extract_glm5_config(),
            Err(GgufError::InvalidMetadataValue("glm5-next.block_count"))
        ));

        let over_blocks = dir.path().join("glm5_over_blocks.gguf");
        write_test_glm5_gguf(
            &over_blocks,
            &[(
                "glm5-next.block_count",
                GgufValue::U32((MAX_MODEL_LAYERS + 1) as u32),
            )],
            &[],
            &[64, 300],
        )?;
        assert!(matches!(
            GgufFile::open(&over_blocks)?.extract_glm5_config(),
            Err(GgufError::LimitExceeded {
                field: "glm5-next.block_count",
                ..
            })
        ));

        let no_eos_path = dir.path().join("glm5_no_eos.gguf");
        write_test_glm5_gguf(
            &no_eos_path,
            &[],
            &[
                "tokenizer.ggml.eos_token_id",
                "tokenizer.ggml.eot_token_id",
                "tokenizer.ggml.eom_token_id",
            ],
            &[64, 300],
        )?;
        assert!(matches!(
            GgufFile::open(&no_eos_path)?.extract_glm5_config(),
            Err(GgufError::MissingMetadata("tokenizer.ggml.eos_token_id"))
        ));

        let shape_bad = dir.path().join("glm5_bad_shape.gguf");
        write_test_glm5_gguf(&shape_bad, &[], &[], &[64, 299])?;
        assert!(matches!(
            GgufFile::open(&shape_bad)?.extract_glm5_config(),
            Err(GgufError::TensorShapeMismatch { .. })
        ));
        Ok(())
    }

    #[test]
    fn sharded_gguf_read_only_map_slices_tensors_zero_copy_and_checks_provenance()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let shard1 = dir.path().join("mapped-00001-of-00002.gguf");
        let shard2 = dir.path().join("mapped-00002-of-00002.gguf");
        let other = dir.path().join("other.gguf");

        let t1_bytes: Vec<u8> = (0u8..64).collect();
        let t2_bytes: Vec<u8> = (100u8..168).collect();
        write_gguf_file(
            &shard1,
            &[
                GgufKv::Str("general.architecture", "glm5-next"),
                GgufKv::U32("split.no", 0),
                GgufKv::U32("split.count", 2),
                GgufKv::U32("split.tensors.count", 2),
            ],
            &[GgufTensorData {
                name: "blk.0.attn_norm.weight",
                dims: &[16],
                ggml_type: GgmlType::F32,
                payload: &t1_bytes,
            }],
        )?;
        write_gguf_file(
            &shard2,
            &[
                GgufKv::Str("general.architecture", "glm5-next"),
                GgufKv::U32("split.no", 1),
                GgufKv::U32("split.count", 2),
                GgufKv::U32("split.tensors.count", 2),
            ],
            &[GgufTensorData {
                name: "blk.0.attn_q.weight",
                dims: &[64, 1],
                ggml_type: GgmlType::Q8_0,
                payload: &t2_bytes,
            }],
        )?;
        write_gguf_file(
            &other,
            &[GgufKv::Str("general.architecture", "glm5-next")],
            &[GgufTensorData {
                name: "blk.0.attn_norm.weight",
                dims: &[16],
                ggml_type: GgmlType::F32,
                payload: &t1_bytes,
            }],
        )?;

        let sharded = ShardedGgufFile::open(&shard1)?;
        // SAFETY: `shard1` and `shard2` live in a private `tempdir` and are never modified after
        // creation.
        let map = unsafe { sharded.into_read_only_map() }?;
        assert_eq!(map.shard_count(), 2);
        assert!(map.mapped_bytes() > (t1_bytes.len() + t2_bytes.len()) as u64);

        let loc1 = map.tensor_slice("blk.0.attn_norm.weight")?;
        assert_eq!(loc1.ggml_type(), GgmlType::F32);
        assert_eq!(loc1.byte_len(), 64);
        assert_eq!(map.bytes(loc1)?, t1_bytes.as_slice());

        let loc2 = map.tensor_slice("blk.0.attn_q.weight")?;
        assert_eq!(loc2.ggml_type(), GgmlType::Q8_0);
        assert_eq!(loc2.byte_len(), 68);
        assert_eq!(
            map.tensor_bytes("blk.0.attn_q.weight")?,
            t2_bytes.as_slice()
        );
        assert!(matches!(
            map.tensor_slice("missing.weight"),
            Err(GgufError::MissingTensor(_))
        ));

        // Provenance check rejects handles obtained from a distinct `ShardedGgufMap`.
        // SAFETY: `other` lives in the private `tempdir` and is never modified after creation.
        let other_map = unsafe { ShardedGgufFile::open(&other)?.into_read_only_map() }?;
        let foreign_loc = other_map.tensor_slice("blk.0.attn_norm.weight")?;
        assert!(matches!(
            map.bytes(foreign_loc),
            Err(GgufError::ForeignTensorSlice)
        ));

        // Truncating a shard after `GgufFile::open` and before `into_read_only_map` fails loudly.
        let trunc_path = dir.path().join("trunc.gguf");
        std::fs::copy(&other, &trunc_path)?;
        let opened = ShardedGgufFile::open(&trunc_path)?;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&trunc_path)?
            .set_len(16)?;
        // SAFETY: Truncation completed and closed before calling `into_read_only_map`, which
        // rejects the truncated file before mapping.
        assert!(matches!(
            unsafe { opened.into_read_only_map() },
            Err(GgufError::TensorOutOfBounds { .. })
        ));
        Ok(())
    }

    #[test]
    fn mapped_shard_page_release_advise_keeps_bytes_readable_and_checks_provenance()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("release.gguf");

        // Span several 64 KiB alignment windows so the outward expansion is exercised.
        let elems = 4 * 16384 + 7;
        let payload: Vec<u8> = (0..elems * 4).map(|i| (i % 251) as u8).collect();
        write_gguf_file(
            &path,
            &[GgufKv::Str("general.architecture", "glm5-next")],
            &[GgufTensorData {
                name: "blk.0.attn_norm.weight",
                dims: &[elems as u64],
                ggml_type: GgmlType::F32,
                payload: &payload,
            }],
        )?;

        let sharded = ShardedGgufFile::open(&path)?;
        // SAFETY: `path` lives in a private `tempdir` and is never modified after creation.
        let map = unsafe { sharded.into_read_only_map() }?;
        let slice = map.tensor_slice("blk.0.attn_norm.weight")?;
        map.advise_cold_ranges(&[slice])?;
        assert_eq!(map.bytes(slice)?, payload.as_slice());

        // Provenance check rejects handles obtained from a distinct `ShardedGgufMap`.
        let other_path = dir.path().join("other_release.gguf");
        write_gguf_file(
            &other_path,
            &[GgufKv::Str("general.architecture", "glm5-next")],
            &[GgufTensorData {
                name: "blk.0.attn_norm.weight",
                dims: &[elems as u64],
                ggml_type: GgmlType::F32,
                payload: &payload,
            }],
        )?;
        let other_sharded = ShardedGgufFile::open(&other_path)?;
        // SAFETY: `other_path` lives in the private `tempdir` and is never modified after creation.
        let other_map = unsafe { other_sharded.into_read_only_map() }?;
        let foreign_slice = other_map.tensor_slice("blk.0.attn_norm.weight")?;
        assert!(matches!(
            map.advise_cold_ranges(&[foreign_slice]),
            Err(GgufError::ForeignTensorSlice)
        ));
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn alignment(bytes: usize) -> Result<NonZeroUsize, Box<dyn std::error::Error>> {
        NonZeroUsize::new(bytes).ok_or_else(|| format!("test alignment {bytes} is zero").into())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cold_window_rounds_a_range_outward_to_alignment_boundaries()
    -> Result<(), Box<dyn std::error::Error>> {
        let align = alignment(64 * 1024)?;
        let map_len = 5 * 64 * 1024;
        // Starts and ends on 64 KiB boundaries: the window is the range itself.
        assert_eq!(
            cold_window(64 * 1024..3 * 64 * 1024, map_len, align),
            64 * 1024..3 * 64 * 1024
        );
        // Inside one block: the window is that block.
        assert_eq!(
            cold_window(64 * 1024 + 100..64 * 1024 + 200, map_len, align),
            64 * 1024..2 * 64 * 1024
        );
        // Straddling two blocks: the window covers both.
        assert_eq!(
            cold_window(2 * 64 * 1024 - 100..2 * 64 * 1024 + 100, map_len, align),
            64 * 1024..3 * 64 * 1024
        );
        // Any non-zero alignment works the same way.
        assert_eq!(
            cold_window(1_234..5_678, 10_000, alignment(1_000)?),
            1_000..6_000
        );
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cold_window_of_an_empty_range_is_empty() -> Result<(), Box<dyn std::error::Error>> {
        let align = alignment(4)?;
        assert_eq!(cold_window(4_096..4_096, 8_192, align), 0..0);
        // An inverted range.
        let inverted = std::ops::Range {
            start: 8_192,
            end: 4_096,
        };
        assert_eq!(cold_window(inverted, 8_192, align), 0..0);
        // An empty mapping, and a range that starts at the mapping's end.
        assert_eq!(cold_window(0..16, 0, align), 0..0);
        assert_eq!(cold_window(8_192..8_208, 8_192, align), 0..0);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cold_window_of_the_last_bytes_ends_at_the_mapping_end()
    -> Result<(), Box<dyn std::error::Error>> {
        let align = alignment(64 * 1024)?;
        // The last tensor of a file whose length is not a multiple of the alignment.
        let map_len = 3 * 64 * 1024 + 1_000;
        assert_eq!(
            cold_window(3 * 64 * 1024 + 100..map_len, map_len, align),
            3 * 64 * 1024..map_len
        );
        // A range that overruns the mapping is clipped to it.
        assert_eq!(
            cold_window(3 * 64 * 1024..map_len + 5_000, map_len, align),
            3 * 64 * 1024..map_len
        );
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cold_window_with_an_alignment_larger_than_the_mapping_is_the_whole_mapping()
    -> Result<(), Box<dyn std::error::Error>> {
        let align = alignment(64 * 1024)?;
        assert_eq!(cold_window(100..200, 1_000, align), 0..1_000);
        assert_eq!(cold_window(0..1, 1, align), 0..1);
        Ok(())
    }

    #[test]
    fn sharded_gguf_map_registers_shards_resolves_read_only_slices_and_rolls_back_loudly()
    -> Result<(), Box<dyn std::error::Error>> {
        use fwe_core::backend::{HostBuffer, HostKind};

        struct MockRegisterAllocator {
            next_base: u64,
            fail_on_call: Option<usize>,
            calls: usize,
            alloc_device_calls: usize,
            live_registered: Vec<(DevicePtr, SharedHostRegion)>,
        }

        impl DeviceAllocator for MockRegisterAllocator {
            fn alloc_device(&mut self, _bytes: usize) -> Result<DevicePtr, BackendError> {
                self.alloc_device_calls += 1;
                Err(BackendError::HardwareUnavailable(
                    "alloc_device fallback must never be called by register_shards",
                ))
            }

            fn alloc_host(
                &mut self,
                _bytes: usize,
                _kind: HostKind,
            ) -> Result<HostBuffer, BackendError> {
                Err(BackendError::HardwareUnavailable("unused"))
            }

            fn register_host(
                &mut self,
                region: SharedHostRegion,
            ) -> Result<DevicePtr, BackendError> {
                let call_idx = self.calls;
                self.calls += 1;
                if self.fail_on_call == Some(call_idx) {
                    return Err(BackendError::HardwareUnavailable(
                        "simulated hipHostRegister failure",
                    ));
                }
                let base = self.next_base;
                self.next_base += 0x10_0000;
                let ptr = DevicePtr::new_read_only(base, region.byte_len())?;
                self.live_registered.push((ptr, region));
                Ok(ptr)
            }

            fn host_slice(&self, _buf: HostBuffer) -> Result<&[u8], BackendError> {
                Err(BackendError::HardwareUnavailable("unused"))
            }

            fn host_slice_mut(&mut self, _buf: HostBuffer) -> Result<&mut [u8], BackendError> {
                Err(BackendError::HardwareUnavailable("unused"))
            }

            fn free_device(&mut self, _ptr: DevicePtr) -> Result<(), BackendError> {
                Err(BackendError::HardwareUnavailable("unused"))
            }

            fn free_host(&mut self, _buf: HostBuffer) -> Result<(), BackendError> {
                Err(BackendError::HardwareUnavailable("unused"))
            }

            fn unregister_host(&mut self, ptr: DevicePtr) -> Result<(), BackendError> {
                let pos = self
                    .live_registered
                    .iter()
                    .position(|(p, _)| *p == ptr)
                    .ok_or(BackendError::InvalidCapability(
                        "unknown registered pointer",
                    ))?;
                let _ = self.live_registered.swap_remove(pos);
                Ok(())
            }
        }

        let dir = tempfile::tempdir()?;
        let shard1 = dir.path().join("reg-00001-of-00002.gguf");
        let shard2 = dir.path().join("reg-00002-of-00002.gguf");
        let other = dir.path().join("other-reg.gguf");
        let t1_bytes = [0x11_u8; 64];
        let t2_bytes = [0x22_u8; 68];

        write_gguf_file(
            &shard1,
            &[
                GgufKv::Str("general.architecture", "glm5-next"),
                GgufKv::U32("split.no", 0),
                GgufKv::U32("split.count", 2),
                GgufKv::U32("split.tensors.count", 2),
            ],
            &[GgufTensorData {
                name: "blk.0.attn_norm.weight",
                dims: &[16],
                ggml_type: GgmlType::F32,
                payload: &t1_bytes,
            }],
        )?;
        write_gguf_file(
            &shard2,
            &[
                GgufKv::Str("general.architecture", "glm5-next"),
                GgufKv::U32("split.no", 1),
                GgufKv::U32("split.count", 2),
                GgufKv::U32("split.tensors.count", 2),
            ],
            &[GgufTensorData {
                name: "blk.0.attn_q.weight",
                dims: &[64, 1],
                ggml_type: GgmlType::Q8_0,
                payload: &t2_bytes,
            }],
        )?;
        write_gguf_file(
            &other,
            &[GgufKv::Str("general.architecture", "glm5-next")],
            &[GgufTensorData {
                name: "blk.0.attn_norm.weight",
                dims: &[16],
                ggml_type: GgmlType::F32,
                payload: &t1_bytes,
            }],
        )?;

        // SAFETY: Private `tempdir` files are immutable for the duration of the test.
        let map = unsafe { ShardedGgufFile::open(&shard1)?.into_read_only_map() }?;
        let other_map = unsafe { ShardedGgufFile::open(&other)?.into_read_only_map() }?;

        // Loud failure on shard 1 rolls back shard 0 and never invokes `alloc_device`.
        let mut failing_alloc = MockRegisterAllocator {
            next_base: 0x1000_0000,
            fail_on_call: Some(1),
            calls: 0,
            alloc_device_calls: 0,
            live_registered: Vec::new(),
        };
        assert!(matches!(
            map.register_shards(&mut failing_alloc),
            Err(BackendError::HardwareUnavailable(_))
        ));
        assert_eq!(failing_alloc.live_registered.len(), 0);
        assert_eq!(failing_alloc.alloc_device_calls, 0);

        // Two full register -> resolve -> unregister cycles yield consistent read-only sub-slices.
        let mut alloc = MockRegisterAllocator {
            next_base: 0x2000_0000,
            fail_on_call: None,
            calls: 0,
            alloc_device_calls: 0,
            live_registered: Vec::new(),
        };
        let loc1 = map.tensor_slice("blk.0.attn_norm.weight")?;
        let loc2 = map.tensor_slice("blk.0.attn_q.weight")?;
        assert_eq!(loc1.shard_index(), 0);
        assert_eq!(loc2.shard_index(), 1);

        let reg_first = map.register_shards(&mut alloc)?;
        assert_eq!(alloc.live_registered.len(), 2);
        let ptr1_a = map.registered_tensor_ptr(&reg_first, loc1)?;
        let ptr2_a = map.registered_tensor_ptr(&reg_first, loc2)?;
        assert!(ptr1_a.is_read_only());
        assert!(ptr2_a.is_read_only());
        assert_eq!(ptr1_a.byte_len(), t1_bytes.len());
        assert_eq!(ptr2_a.byte_len(), t2_bytes.len());
        assert_eq!(
            ptr1_a.raw(),
            reg_first.shard_ptrs()[0].raw() + loc1.byte_offset() as u64
        );
        assert_eq!(
            ptr2_a.raw(),
            reg_first.shard_ptrs()[1].raw() + loc2.byte_offset() as u64
        );

        // Foreign handles are rejected.
        let foreign_loc = other_map.tensor_slice("blk.0.attn_norm.weight")?;
        assert!(map.registered_tensor_ptr(&reg_first, foreign_loc).is_err());
        assert!(
            other_map
                .registered_tensor_ptr(&reg_first, foreign_loc)
                .is_err()
        );

        reg_first.unregister(&mut alloc)?;
        assert_eq!(alloc.live_registered.len(), 0);

        let reg_second = map.register_shards(&mut alloc)?;
        let ptr1_b = map.registered_tensor_ptr(&reg_second, loc1)?;
        let ptr2_b = map.registered_tensor_ptr(&reg_second, loc2)?;
        assert_eq!(ptr1_b.byte_len(), ptr1_a.byte_len());
        assert_eq!(ptr2_b.byte_len(), ptr2_a.byte_len());
        assert!(ptr1_b.is_read_only() && ptr2_b.is_read_only());
        reg_second.unregister(&mut alloc)?;
        assert_eq!(alloc.live_registered.len(), 0);
        assert_eq!(alloc.alloc_device_calls, 0);
        Ok(())
    }

    #[test]
    fn glm5v_mmproj_extraction_rejects_foreign_metadata_before_tensors()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let write = |name: &str, kvs: &[GgufKv<'_>]| -> Result<std::path::PathBuf, GgufError> {
            let path = dir.path().join(name);
            write_gguf_file(&path, kvs, &[])?;
            Ok(path)
        };
        let clip = || -> Vec<GgufKv<'static>> {
            vec![
                GgufKv::Str("general.architecture", "clip"),
                GgufKv::Bool("clip.has_vision_encoder", true),
                GgufKv::Str("clip.projector_type", "mlp"),
            ]
        };

        let err = GgufFile::open(&write(
            "text_arch.gguf",
            &[GgufKv::Str("general.architecture", "glm5-next")],
        )?)?
        .extract_glm5v_mmproj_spec();
        assert!(matches!(
            err,
            Err(GgufError::UnsupportedArchitecture(arch)) if arch == "glm5-next"
        ));

        let err = GgufFile::open(&write(
            "no_vision_flag.gguf",
            &[GgufKv::Str("general.architecture", "clip")],
        )?)?
        .extract_glm5v_mmproj_spec();
        assert!(matches!(
            err,
            Err(GgufError::MissingMetadata("clip.has_vision_encoder"))
        ));

        let err = GgufFile::open(&write(
            "audio_only.gguf",
            &[
                GgufKv::Str("general.architecture", "clip"),
                GgufKv::Bool("clip.has_vision_encoder", false),
            ],
        )?)?
        .extract_glm5v_mmproj_spec();
        assert!(matches!(
            err,
            Err(GgufError::InvalidMetadataValue("clip.has_vision_encoder"))
        ));

        let err = GgufFile::open(&write("wrong_proj.gguf", &clip())?)?.extract_glm5v_mmproj_spec();
        assert!(matches!(
            err,
            Err(GgufError::UnsupportedProjectorType(projector)) if projector == "mlp"
        ));

        // Without the projector-type key the extraction refuses too.
        let err = GgufFile::open(&write(
            "no_proj.gguf",
            &[
                GgufKv::Str("general.architecture", "clip"),
                GgufKv::Bool("clip.has_vision_encoder", true),
            ],
        )?)?
        .extract_glm5v_mmproj_spec();
        assert!(matches!(
            err,
            Err(GgufError::MissingMetadata("clip.projector_type"))
        ));
        Ok(())
    }
}

#[cfg(test)]
mod page_span_tests {
    use super::page_span;

    #[test]
    fn page_span_widens_to_whole_pages_and_clamps_to_the_file() -> Result<(), super::GgufError> {
        // A 4 KiB window inside one 64 KiB page covers that whole page.
        assert_eq!(page_span(4097, 4096, 65_536, 1 << 20)?, (0, 65_536));
        // A window straddling a page boundary covers both pages.
        assert_eq!(page_span(70_000, 4096, 4096, 1 << 20)?, (69_632, 77_824));
        // The last page stops at the end of the file.
        assert_eq!(page_span(0, 10, 65_536, 100)?, (0, 100));
        // A page size that is not a power of two is refused.
        assert!(page_span(0, 10, 3000, 100).is_err());
        Ok(())
    }
}
