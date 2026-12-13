//! Bounded GGUF v3 reader and Qwen3.8 (`qwen35`) metadata extractor.
//!
//! Only the header, metadata KV table, and tensor directory are parsed into memory under
//! strict size caps; tensor payloads remain on disk and are streamed on demand.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use fwe_core::config::{
    AttentionSpec, ConfigError, LayerKind, LinearAttentionSpec, ModelConfig, MtpSpec, RopeSpec,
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
/// Hard cap on scalar array elements materialized in memory; larger arrays (e.g. vocab)
/// are skipped while preserving their length and element type.
pub const MAX_MATERIALIZED_ARRAY_LEN: u64 = 4096;
/// Hard cap on skipped array elements to reject corrupt files.
pub const MAX_SKIPPED_ARRAY_LEN: u64 = 16 * 1024 * 1024;
/// Maximum tensor rank supported by GGUF.
pub const MAX_TENSOR_DIMS: u32 = 4;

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
            Self::Iq4Xs => (256, 136),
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
    SkippedArray { elem_type: u32, len: u64 },
}

impl GgufValue {
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(u64::from(v)),
            Self::U16(v) => Some(u64::from(v)),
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

/// Open GGUF v3 file handle with validated metadata and tensor directory.
#[derive(Debug)]
pub struct GgufFile {
    file: File,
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

        let mut metadata = HashMap::with_capacity(kv_count as usize);
        for _ in 0..kv_count {
            let key = read_string(&mut reader)?;
            let val_type = read_u32(&mut reader)?;
            let value = read_value(&mut reader, val_type, 0)?;
            metadata.insert(key, value);
        }

        let alignment = match metadata
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
        {
            Some(0) => return Err(GgufError::InvalidAlignment(0)),
            Some(a) if !a.is_power_of_two() => return Err(GgufError::InvalidAlignment(a)),
            Some(a) => a,
            None => GGUF_DEFAULT_ALIGNMENT,
        };

        let mut raw_tensors = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = read_string(&mut reader)?;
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
            file,
            file_len,
            alignment,
            data_offset,
            metadata,
            tensors: raw_tensors,
            tensor_index,
        })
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
        let info = self
            .tensor(tensor_name)
            .ok_or_else(|| GgufError::MissingTensor(tensor_name.to_owned()))?;
        let slice_len = dst.len() as u64;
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
        let abs_offset = self
            .data_offset
            .checked_add(info.data_rel_offset)
            .and_then(|v| v.checked_add(rel_byte_offset))
            .ok_or(GgufError::SizeOverflow)?;
        self.file
            .seek(SeekFrom::Start(abs_offset))
            .map_err(GgufError::Io)?;
        self.file.read_exact(dst).map_err(GgufError::Io)?;
        Ok(())
    }

    /// Extracts a validated Qwen3.8 (`qwen35`) `ModelConfig` from GGUF metadata and tensor shapes.
    pub fn extract_qwen35_config(&self) -> Result<ModelConfig, GgufError> {
        let arch = self
            .metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .ok_or(GgufError::MissingMetadata("general.architecture"))?;
        if arch != "qwen35" {
            return Err(GgufError::UnsupportedArchitecture(arch.to_owned()));
        }

        let block_count = self.req_usize("qwen35.block_count")?;
        let mtp_layers = self
            .metadata
            .get("qwen35.nextn_predict_layers")
            .and_then(GgufValue::as_u64)
            .unwrap_or(0) as usize;
        if mtp_layers >= block_count {
            return Err(GgufError::InvalidMetadataValue(
                "qwen35.nextn_predict_layers >= qwen35.block_count",
            ));
        }
        let trunk_layers = block_count - mtp_layers;

        let hidden_size = self.req_usize("qwen35.embedding_length")?;
        let intermediate_size = self.req_usize("qwen35.feed_forward_length")?;
        let max_pos = self.req_usize("qwen35.context_length")?;
        let q_heads = self.req_usize("qwen35.attention.head_count")?;
        let kv_heads = self.req_usize("qwen35.attention.head_count_kv")?;
        let head_dim = self.req_usize("qwen35.attention.key_length")?;
        let rms_norm_eps = self.req_f64("qwen35.attention.layer_norm_rms_epsilon")? as f32;

        let rope_theta = self.req_f64("qwen35.rope.freq_base")?;
        let rotary_dim = self.req_usize("qwen35.rope.dimension_count")?;
        let mrope_section = self.read_mrope_section(rotary_dim)?;

        let conv_kernel = self.req_usize("qwen35.ssm.conv_kernel")?;
        let state_size = self.req_usize("qwen35.ssm.state_size")?;
        let group_count = self.req_usize("qwen35.ssm.group_count")?;
        let dt_rank = self.req_usize("qwen35.ssm.time_step_rank")?;

        let full_attn_interval = self
            .metadata
            .get("qwen35.full_attention_interval")
            .and_then(GgufValue::as_u64)
            .unwrap_or(4) as usize;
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

        // Resolve vocab_size from `tokenizer.ggml.tokens` or `output.weight` / `token_embd.weight`.
        let vocab_size = self
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(GgufValue::array_len)
            .or_else(|| {
                self.tensor("output.weight")
                    .and_then(|t| t.dims().get(1).copied())
            })
            .or_else(|| {
                self.tensor("token_embd.weight")
                    .and_then(|t| t.dims().get(1).copied())
            })
            .ok_or(GgufError::MissingMetadata("vocab_size"))? as usize;

        let eos_token_id = self
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(GgufValue::as_u64)
            .unwrap_or(0);
        let eos_u32 = u32::try_from(eos_token_id)
            .map_err(|_| GgufError::InvalidMetadataValue("tokenizer.ggml.eos_token_id"))?;

        let tie_word_embeddings = self.tensor("output.weight").is_none();

        let attention = AttentionSpec::new(q_heads, kv_heads, head_dim, true)?;
        let linear_attention =
            LinearAttentionSpec::new(conv_kernel, group_count, state_size, dt_rank, state_size)?;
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

    fn req_usize(&self, key: &'static str) -> Result<usize, GgufError> {
        let v = self
            .metadata
            .get(key)
            .and_then(GgufValue::as_u64)
            .ok_or(GgufError::MissingMetadata(key))?;
        usize::try_from(v).map_err(|_| GgufError::InvalidMetadataValue(key))
    }

    fn req_f64(&self, key: &'static str) -> Result<f64, GgufError> {
        self.metadata
            .get(key)
            .and_then(GgufValue::as_f64)
            .ok_or(GgufError::MissingMetadata(key))
    }

    fn read_mrope_section(&self, rotary_dim: usize) -> Result<[usize; 3], GgufError> {
        match self.metadata.get("qwen35.rope.dimension_sections") {
            Some(GgufValue::Array(items)) if items.len() >= 3 => {
                let s0 = items[0].as_u64().ok_or(GgufError::InvalidMetadataValue(
                    "qwen35.rope.dimension_sections",
                ))? as usize;
                let s1 = items[1].as_u64().ok_or(GgufError::InvalidMetadataValue(
                    "qwen35.rope.dimension_sections",
                ))? as usize;
                let s2 = items[2].as_u64().ok_or(GgufError::InvalidMetadataValue(
                    "qwen35.rope.dimension_sections",
                ))? as usize;
                Ok([s0, s1, s2])
            }
            Some(_) => Err(GgufError::InvalidMetadataValue(
                "qwen35.rope.dimension_sections",
            )),
            None => Ok([rotary_dim / 2, 0, 0]),
        }
    }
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

fn read_string(r: &mut impl Read) -> Result<String, GgufError> {
    let len = read_u64(r)?;
    if len > MAX_STRING_BYTES {
        return Err(GgufError::LimitExceeded {
            field: "string_len",
            actual: len,
            limit: MAX_STRING_BYTES,
        });
    }
    let mut buf = vec![0u8; len as usize];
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

fn read_value<R: Read + Seek>(r: &mut R, val_type: u32, depth: u8) -> Result<GgufValue, GgufError> {
    if depth > 4 {
        return Err(GgufError::NestedArrayTooDeep);
    }
    match val_type {
        0 => Ok(GgufValue::U8(read_u8(r)?)),
        1 => Ok(GgufValue::I8(read_u8(r)? as i8)),
        2 => Ok(GgufValue::U16(read_u16(r)?)),
        3 => Ok(GgufValue::I16(read_u16(r)? as i16)),
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_u32(r)? as i32)),
        6 => Ok(GgufValue::F32(f32::from_bits(read_u32(r)?))),
        7 => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufValue::String(read_string(r)?)),
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            if count > MAX_SKIPPED_ARRAY_LEN {
                return Err(GgufError::LimitExceeded {
                    field: "array_len",
                    actual: count,
                    limit: MAX_SKIPPED_ARRAY_LEN,
                });
            }
            if count > MAX_MATERIALIZED_ARRAY_LEN {
                skip_array_elements(r, elem_type, count, depth + 1)?;
                Ok(GgufValue::SkippedArray {
                    elem_type,
                    len: count,
                })
            } else {
                let mut items = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    items.push(read_value(r, elem_type, depth + 1)?);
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
) -> Result<(), GgufError> {
    if let Some(elem_size) = fixed_scalar_size(elem_type) {
        let skip_bytes = count
            .checked_mul(elem_size)
            .ok_or(GgufError::SizeOverflow)?;
        let skip_i64 = i64::try_from(skip_bytes).map_err(|_| GgufError::SizeOverflow)?;
        r.seek(SeekFrom::Current(skip_i64)).map_err(GgufError::Io)?;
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
            let skip_i64 = i64::try_from(len).map_err(|_| GgufError::SizeOverflow)?;
            r.seek(SeekFrom::Current(skip_i64)).map_err(GgufError::Io)?;
        }
        return Ok(());
    }
    for _ in 0..count {
        let _ = read_value(r, elem_type, depth)?;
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
    UnsupportedArchitecture(String),
    InvalidAlignment(u64),
    InvalidTensorDims,
    UnalignedTensorInnerDim {
        ne0: u64,
        block_elems: u64,
    },
    InvalidUtf8,
    NestedArrayTooDeep,
    SizeOverflow,
    LimitExceeded {
        field: &'static str,
        actual: u64,
        limit: u64,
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
    Config(ConfigError),
}

impl From<ConfigError> for GgufError {
    fn from(value: ConfigError) -> Self {
        Self::Config(value)
    }
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "GGUF I/O error: {err}"),
            Self::InvalidMagic(m) => write!(f, "invalid GGUF magic: {m:?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported GGUF version: {v}"),
            Self::UnsupportedValueType(t) => write!(f, "unsupported GGUF value type: {t}"),
            Self::UnsupportedGgmlType(t) => write!(f, "unsupported GGML tensor type: {t}"),
            Self::UnsupportedArchitecture(a) => write!(f, "unsupported architecture `{a}`"),
            Self::InvalidAlignment(a) => write!(f, "invalid GGUF alignment: {a}"),
            Self::InvalidTensorDims => write!(f, "invalid tensor dimensions"),
            Self::UnalignedTensorInnerDim { ne0, block_elems } => write!(
                f,
                "tensor inner dim {ne0} not a multiple of block size {block_elems}"
            ),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 in GGUF string"),
            Self::NestedArrayTooDeep => write!(f, "nested GGUF array exceeds depth limit"),
            Self::SizeOverflow => write!(f, "GGUF byte size arithmetic overflow"),
            Self::LimitExceeded {
                field,
                actual,
                limit,
            } => write!(f, "GGUF field `{field}` ({actual}) exceeds cap ({limit})"),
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
            Self::Config(err) => write!(f, "model config error: {err}"),
        }
    }
}

impl std::error::Error for GgufError {}

#[cfg(test)]
pub(crate) mod test_helpers {
    use std::io::Write;
    use std::path::Path;

    use super::{GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION, align_up};

    pub struct SyntheticTensor<'a> {
        pub name: &'a str,
        pub dims: &'a [u64],
        pub ggml_type: u32,
        pub payload: &'a [u8],
    }

    pub enum SyntheticKv<'a> {
        U32(&'a str, u32),
        F32(&'a str, f32),
        Str(&'a str, &'a str),
        U32Array(&'a str, &'a [u32]),
    }

    pub fn write_synthetic_gguf(
        path: &Path,
        kvs: &[SyntheticKv<'_>],
        tensors: &[SyntheticTensor<'_>],
    ) -> std::io::Result<()> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

        for kv in kvs {
            match *kv {
                SyntheticKv::U32(k, v) => {
                    write_str(&mut buf, k);
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                SyntheticKv::F32(k, v) => {
                    write_str(&mut buf, k);
                    buf.extend_from_slice(&6u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_bits().to_le_bytes());
                }
                SyntheticKv::Str(k, v) => {
                    write_str(&mut buf, k);
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    write_str(&mut buf, v);
                }
                SyntheticKv::U32Array(k, vals) => {
                    write_str(&mut buf, k);
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
                    for &v in vals {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }

        let mut rel_offsets = Vec::with_capacity(tensors.len());
        let mut cursor = 0u64;
        for t in tensors {
            let aligned = align_up(cursor, GGUF_DEFAULT_ALIGNMENT).unwrap_or(cursor);
            rel_offsets.push(aligned);
            cursor = aligned + t.payload.len() as u64;
        }

        for (t, &rel_off) in tensors.iter().zip(rel_offsets.iter()) {
            write_str(&mut buf, t.name);
            buf.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in t.dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&t.ggml_type.to_le_bytes());
            buf.extend_from_slice(&rel_off.to_le_bytes());
        }

        let data_start = align_up(buf.len() as u64, GGUF_DEFAULT_ALIGNMENT).unwrap_or(0) as usize;
        buf.resize(data_start, 0);

        for (t, &rel_off) in tensors.iter().zip(rel_offsets.iter()) {
            let target = data_start + rel_off as usize;
            if buf.len() < target {
                buf.resize(target, 0);
            }
            buf.extend_from_slice(t.payload);
        }

        let mut file = std::fs::File::create(path)?;
        file.write_all(&buf)?;
        file.sync_all()
    }

    fn write_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::test_helpers::{SyntheticKv, SyntheticTensor, write_synthetic_gguf};
    use super::*;
    use fwe_core::quant::IQ4_XS_BLOCK_BYTES;

    #[test]
    fn parses_synthetic_qwen35_gguf_and_streams_tensor_slice()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("qwen35.gguf");

        // 4 rows x 256 cols IQ4_XS tensor (4 * 136 bytes)
        let mut payload = vec![0u8; 4 * IQ4_XS_BLOCK_BYTES];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let kvs = [
            SyntheticKv::Str("general.architecture", "qwen35"),
            SyntheticKv::U32("qwen35.block_count", 5), // 4 trunk + 1 MTP
            SyntheticKv::U32("qwen35.nextn_predict_layers", 1),
            SyntheticKv::U32("qwen35.embedding_length", 256),
            SyntheticKv::U32("qwen35.feed_forward_length", 512),
            SyntheticKv::U32("qwen35.context_length", 4096),
            SyntheticKv::U32("qwen35.attention.head_count", 4),
            SyntheticKv::U32("qwen35.attention.head_count_kv", 2),
            SyntheticKv::U32("qwen35.attention.key_length", 64),
            SyntheticKv::F32("qwen35.attention.layer_norm_rms_epsilon", 1e-6),
            SyntheticKv::F32("qwen35.rope.freq_base", 10_000_000.0),
            SyntheticKv::U32("qwen35.rope.dimension_count", 16),
            SyntheticKv::U32Array("qwen35.rope.dimension_sections", &[3, 3, 2, 0]),
            SyntheticKv::U32("qwen35.ssm.conv_kernel", 4),
            SyntheticKv::U32("qwen35.ssm.state_size", 32),
            SyntheticKv::U32("qwen35.ssm.group_count", 2),
            SyntheticKv::U32("qwen35.ssm.time_step_rank", 4),
            SyntheticKv::U32("qwen35.full_attention_interval", 4),
            SyntheticKv::U32("tokenizer.ggml.eos_token_id", 2),
        ];
        let emb_payload = vec![0u8; 256 * 16 * 4]; // vocab 16, f32
        let tensors = [
            SyntheticTensor {
                name: "token_embd.weight",
                dims: &[256, 16],
                ggml_type: 0,
                payload: &emb_payload,
            },
            SyntheticTensor {
                name: "blk.0.ffn_gate.weight",
                dims: &[256, 4],
                ggml_type: 23,
                payload: &payload,
            },
        ];
        write_synthetic_gguf(&path, &kvs, &tensors)?;

        let mut gguf = GgufFile::open(&path)?;
        let cfg = gguf.extract_qwen35_config()?;
        assert_eq!(cfg.num_layers(), 4);
        assert_eq!(cfg.linear_attention_layer_count(), 3);
        assert_eq!(cfg.full_attention_layer_count(), 1);
        assert_eq!(cfg.mtp().num_hidden_layers(), 1);
        assert_eq!(cfg.vocab_size(), 16);

        // Stream row 2 only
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
    fn rejects_bad_magic_and_truncated_tensor() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let bad_path = dir.path().join("bad.gguf");
        std::fs::write(&bad_path, b"NOPE\x03\x00\x00\x00")?;
        assert!(matches!(
            GgufFile::open(&bad_path),
            Err(GgufError::InvalidMagic(_))
        ));
        Ok(())
    }
}
