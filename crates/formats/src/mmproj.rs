//! A `glm5v` multimodal projector loaded into memory: the validated [`Glm5MmprojSpec`] plus every
//! tensor decoded from its little-endian payload and checked once against the vision tower's
//! shapes, so [`LoadedGlm5Mmproj::tower_weights`] cannot fail.
//!
//! Decoding is bounded: no tensor may exceed [`MAX_MMPROJ_TENSOR_BYTES`] and the projector as a
//! whole may not exceed [`MAX_MMPROJ_TOTAL_BYTES`], both checked before anything is allocated,
//! and every buffer is reserved fallibly, so a hostile or corrupt file yields an error rather
//! than an allocation failure.

use std::io;
use std::path::Path;

use fwe_core::glm5::Glm5Config;
use fwe_core::glm5_vision::Glm5VisionConfig;
use fwe_core::glm5_vision_tower::{
    Glm5VisionTowerTensors, Glm5VisionTowerWeights, OwnedGlm5VisionTower, OwnedVisionMatrix,
    OwnedVisionVector, VisionTensorData,
};

use crate::gguf::{GgmlType, GgufError, GgufFile, Glm5MmprojSpec, MmprojTensor};

/// Largest payload one projector tensor may have (512 MiB). The real checkpoint's largest matrix
/// is 80 MiB as `Bf16` (160 MiB as `F32`).
pub const MAX_MMPROJ_TENSOR_BYTES: u64 = 512 * 1024 * 1024;

/// Largest total payload a projector may decode (4 GiB). The real checkpoint is about 564 MB.
pub const MAX_MMPROJ_TOTAL_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// A `glm5v` projector with every tensor resident and validated.
#[derive(Debug, Clone)]
pub struct LoadedGlm5Mmproj {
    spec: Glm5MmprojSpec,
    tower: OwnedGlm5VisionTower,
}

impl LoadedGlm5Mmproj {
    /// Opens a single-file projector GGUF and loads it ([`Self::from_gguf`]).
    pub fn open(path: &Path) -> Result<Self, GgufError> {
        Self::from_gguf(&GgufFile::open(path)?)
    }

    /// Extracts the projector specification from `gguf`, reads every tensor's exact payload,
    /// decodes it (`F32` to `f32`, `Bf16` to its bit patterns) and validates the vision tower
    /// shapes.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, GgufError> {
        let spec = gguf.extract_glm5v_mmproj_spec()?;
        let mut reader = TensorReader::new(gguf);
        let mut blocks = Vec::with_capacity(spec.blocks().len());
        for b in spec.blocks() {
            blocks.push(fwe_core::glm5_vision_tower::Glm5VisionBlock {
                ln1: reader.vector(b.ln1())?,
                attn_qkv: reader.matrix(b.attn_qkv())?,
                attn_qkv_bias: reader.vector(b.attn_qkv_bias())?,
                attn_q_norm: reader.vector(b.attn_q_norm())?,
                attn_k_norm: reader.vector(b.attn_k_norm())?,
                attn_out: reader.matrix(b.attn_out())?,
                attn_out_bias: reader.vector(b.attn_out_bias())?,
                ln2: reader.vector(b.ln2())?,
                ffn_gate: reader.matrix(b.ffn_gate())?,
                ffn_gate_bias: reader.vector(b.ffn_gate_bias())?,
                ffn_up: reader.matrix(b.ffn_up())?,
                ffn_up_bias: reader.vector(b.ffn_up_bias())?,
                ffn_down: reader.matrix(b.ffn_down())?,
                ffn_down_bias: reader.vector(b.ffn_down_bias())?,
            });
        }
        let tensors = Glm5VisionTowerTensors {
            patch_embd: reader.matrix(spec.patch_embd())?,
            patch_embd_alt: reader.matrix(spec.patch_embd_alt())?,
            patch_embd_bias: reader.vector(spec.patch_embd_bias())?,
            blocks,
            post_ln: reader.vector(spec.post_ln())?,
            patch_merger: reader.matrix(spec.patch_merger())?,
            patch_merger_bias: reader.vector(spec.patch_merger_bias())?,
            fc: reader.matrix(spec.fc())?,
            post_norm: reader.vector(spec.post_norm())?,
            post_norm_bias: reader.vector(spec.post_norm_bias())?,
            mm_gate: reader.matrix(spec.gate())?,
            mm_up: reader.matrix(spec.up())?,
            mm_down: reader.matrix(spec.down())?,
        };
        let tower = OwnedGlm5VisionTower::new(spec.vision_config().clone(), tensors)?;
        Ok(Self { spec, tower })
    }

    /// The validated projector specification (metadata and tensor directory).
    #[must_use]
    pub const fn spec(&self) -> &Glm5MmprojSpec {
        &self.spec
    }

    /// The vision configuration, including the preprocessor's pixel budget.
    #[must_use]
    pub const fn vision_config(&self) -> &Glm5VisionConfig {
        self.spec.vision_config()
    }

    /// Refuses a text model whose embedding width differs from the projector output.
    pub fn require_text_compatibility(&self, text: &Glm5Config) -> Result<(), GgufError> {
        self.spec.require_text_compatibility(text)
    }

    /// Borrowed tower weights; validated at load, so this cannot fail.
    #[must_use]
    pub fn tower_weights(&self) -> Glm5VisionTowerWeights<'_> {
        self.tower.weights()
    }
}

/// `(rows, cols)` of a projector matrix: the outermost GGML dimension is the output features,
/// the inner ones (innermost first) flatten into each row.
fn matrix_shape(t: &MmprojTensor) -> Result<(usize, usize), GgufError> {
    let (&rows, inner) = t.dims().split_last().ok_or(GgufError::InvalidTensorDims)?;
    if inner.is_empty() {
        return Err(GgufError::InvalidTensorDims);
    }
    let mut cols = 1usize;
    for &d in inner {
        cols = cols
            .checked_mul(usize::try_from(d).map_err(|_| GgufError::SizeOverflow)?)
            .ok_or(GgufError::SizeOverflow)?;
    }
    Ok((
        usize::try_from(rows).map_err(|_| GgufError::SizeOverflow)?,
        cols,
    ))
}

/// Reads and decodes projector tensors against the per-tensor and cumulative payload limits,
/// reusing one raw byte buffer for every tensor.
struct TensorReader<'g> {
    gguf: &'g GgufFile,
    budget: PayloadBudget,
    raw: Vec<u8>,
}

impl<'g> TensorReader<'g> {
    const fn new(gguf: &'g GgufFile) -> Self {
        Self {
            gguf,
            budget: PayloadBudget::new(MAX_MMPROJ_TENSOR_BYTES, MAX_MMPROJ_TOTAL_BYTES),
            raw: Vec::new(),
        }
    }

    fn matrix(&mut self, t: &MmprojTensor) -> Result<OwnedVisionMatrix, GgufError> {
        let (rows, cols) = matrix_shape(t)?;
        Ok(OwnedVisionMatrix::new(rows, cols, self.read(t)?)?)
    }

    fn vector(&mut self, t: &MmprojTensor) -> Result<OwnedVisionVector, GgufError> {
        if t.dims().len() != 1 {
            return Err(GgufError::InvalidTensorDims);
        }
        Ok(OwnedVisionVector::new(self.read(t)?)?)
    }

    /// Reads and decodes one tensor's payload (`F32` to `f32`, `Bf16` to its bit patterns).
    fn read(&mut self, t: &MmprojTensor) -> Result<VisionTensorData, GgufError> {
        let ggml_type = t.ggml_type();
        if !matches!(ggml_type, GgmlType::F32 | GgmlType::Bf16) {
            return Err(GgufError::UnsupportedQuantForInference(ggml_type));
        }
        self.budget.charge(t.byte_len())?;
        let len = usize::try_from(t.byte_len()).map_err(|_| GgufError::SizeOverflow)?;
        self.raw.clear();
        try_reserve(&mut self.raw, len)?;
        self.raw.resize(len, 0);
        self.gguf.read_tensor_slice_at(t.name(), 0, &mut self.raw)?;
        if ggml_type == GgmlType::F32 {
            let (chunks, rest) = self.raw.as_chunks::<4>();
            if !rest.is_empty() {
                return Err(GgufError::InvalidTensorDims);
            }
            let mut values = Vec::new();
            try_reserve(&mut values, chunks.len())?;
            values.extend(chunks.iter().map(|&c| f32::from_le_bytes(c)));
            Ok(VisionTensorData::F32(values.into_boxed_slice()))
        } else {
            let (chunks, rest) = self.raw.as_chunks::<2>();
            if !rest.is_empty() {
                return Err(GgufError::InvalidTensorDims);
            }
            let mut values = Vec::new();
            try_reserve(&mut values, chunks.len())?;
            values.extend(chunks.iter().map(|&c| u16::from_le_bytes(c)));
            Ok(VisionTensorData::Bf16(values.into_boxed_slice()))
        }
    }
}

/// Reserves exactly `additional` more elements, reporting an allocation failure as an
/// out-of-memory I/O error instead of aborting.
fn try_reserve<T>(buf: &mut Vec<T>, additional: usize) -> Result<(), GgufError> {
    buf.try_reserve_exact(additional).map_err(|_| {
        GgufError::Io(io::Error::new(
            io::ErrorKind::OutOfMemory,
            "cannot allocate a projector tensor buffer",
        ))
    })
}

/// Tracks decoded projector bytes against a per-tensor and a cumulative limit.
#[derive(Debug, Clone, Copy)]
struct PayloadBudget {
    per_tensor: u64,
    total: u64,
    used: u64,
}

impl PayloadBudget {
    const fn new(per_tensor: u64, total: u64) -> Self {
        Self {
            per_tensor,
            total,
            used: 0,
        }
    }

    /// Accounts for one tensor of `bytes`, refusing it before anything is allocated when it is
    /// larger than the per-tensor limit or would take the total past the cumulative limit.
    fn charge(&mut self, bytes: u64) -> Result<(), GgufError> {
        if bytes > self.per_tensor {
            return Err(GgufError::LimitExceeded {
                field: "mmproj_tensor_bytes",
                actual: bytes,
                limit: self.per_tensor,
            });
        }
        let used = self
            .used
            .checked_add(bytes)
            .ok_or(GgufError::SizeOverflow)?;
        if used > self.total {
            return Err(GgufError::LimitExceeded {
                field: "mmproj_total_bytes",
                actual: used,
                limit: self.total,
            });
        }
        self.used = used;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tensor_over_the_per_tensor_limit_is_refused() {
        let mut budget = PayloadBudget::new(MAX_MMPROJ_TENSOR_BYTES, MAX_MMPROJ_TOTAL_BYTES);
        assert!(budget.charge(MAX_MMPROJ_TENSOR_BYTES).is_ok());
        assert!(matches!(
            budget.charge(MAX_MMPROJ_TENSOR_BYTES + 1),
            Err(GgufError::LimitExceeded {
                field: "mmproj_tensor_bytes",
                actual,
                limit: MAX_MMPROJ_TENSOR_BYTES,
            }) if actual == MAX_MMPROJ_TENSOR_BYTES + 1
        ));
        // A refused tensor is not counted.
        assert_eq!(budget.used, MAX_MMPROJ_TENSOR_BYTES);
    }

    #[test]
    fn the_cumulative_limit_admits_exactly_its_total() {
        let mut budget = PayloadBudget::new(MAX_MMPROJ_TENSOR_BYTES, MAX_MMPROJ_TOTAL_BYTES);
        let whole = MAX_MMPROJ_TOTAL_BYTES / MAX_MMPROJ_TENSOR_BYTES;
        assert_eq!(whole, 8);
        for _ in 0..whole {
            assert!(budget.charge(MAX_MMPROJ_TENSOR_BYTES).is_ok());
        }
        assert_eq!(budget.used, MAX_MMPROJ_TOTAL_BYTES);
        assert!(matches!(
            budget.charge(1),
            Err(GgufError::LimitExceeded {
                field: "mmproj_total_bytes",
                actual,
                limit: MAX_MMPROJ_TOTAL_BYTES,
            }) if actual == MAX_MMPROJ_TOTAL_BYTES + 1
        ));
        assert!(budget.charge(0).is_ok());
        let mut near_max = PayloadBudget::new(u64::MAX, u64::MAX);
        assert!(near_max.charge(u64::MAX).is_ok());
        assert!(matches!(near_max.charge(1), Err(GgufError::SizeOverflow)));
    }

    #[test]
    fn the_limits_cover_the_real_checkpoint() {
        // Largest matrix: 80 MiB as Bf16, 160 MiB as F32; whole checkpoint about 564 MB.
        const _: () = assert!(160 * 1024 * 1024 <= MAX_MMPROJ_TENSOR_BYTES);
        const _: () = assert!(564_000_000 <= MAX_MMPROJ_TOTAL_BYTES);
    }
}
