//! A `glm5v` multimodal projector loaded into memory: the validated [`Glm5MmprojSpec`] plus every
//! tensor decoded from its little-endian payload and checked once against the vision tower's
//! shapes, so [`LoadedGlm5Mmproj::tower_weights`] cannot fail.

use std::path::Path;

use fwe_core::glm5::Glm5Config;
use fwe_core::glm5_vision::Glm5VisionConfig;
use fwe_core::glm5_vision_tower::{
    Glm5VisionTowerTensors, Glm5VisionTowerWeights, OwnedGlm5VisionTower, OwnedVisionMatrix,
    OwnedVisionVector, VisionTensorData,
};

use crate::gguf::{GgmlType, GgufError, GgufFile, Glm5MmprojSpec, MmprojTensor};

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
        let matrix = |t: &MmprojTensor| -> Result<OwnedVisionMatrix, GgufError> {
            let (rows, cols) = matrix_shape(t)?;
            Ok(OwnedVisionMatrix::new(rows, cols, read_tensor(gguf, t)?)?)
        };
        let vector = |t: &MmprojTensor| -> Result<OwnedVisionVector, GgufError> {
            if t.dims().len() != 1 {
                return Err(GgufError::InvalidTensorDims);
            }
            Ok(OwnedVisionVector::new(read_tensor(gguf, t)?)?)
        };
        let mut blocks = Vec::with_capacity(spec.blocks().len());
        for b in spec.blocks() {
            blocks.push(fwe_core::glm5_vision_tower::Glm5VisionBlock {
                ln1: vector(b.ln1())?,
                attn_qkv: matrix(b.attn_qkv())?,
                attn_qkv_bias: vector(b.attn_qkv_bias())?,
                attn_q_norm: vector(b.attn_q_norm())?,
                attn_k_norm: vector(b.attn_k_norm())?,
                attn_out: matrix(b.attn_out())?,
                attn_out_bias: vector(b.attn_out_bias())?,
                ln2: vector(b.ln2())?,
                ffn_gate: matrix(b.ffn_gate())?,
                ffn_gate_bias: vector(b.ffn_gate_bias())?,
                ffn_up: matrix(b.ffn_up())?,
                ffn_up_bias: vector(b.ffn_up_bias())?,
                ffn_down: matrix(b.ffn_down())?,
                ffn_down_bias: vector(b.ffn_down_bias())?,
            });
        }
        let tensors = Glm5VisionTowerTensors {
            patch_embd: matrix(spec.patch_embd())?,
            patch_embd_alt: matrix(spec.patch_embd_alt())?,
            patch_embd_bias: vector(spec.patch_embd_bias())?,
            blocks,
            post_ln: vector(spec.post_ln())?,
            patch_merger: matrix(spec.patch_merger())?,
            patch_merger_bias: vector(spec.patch_merger_bias())?,
            fc: matrix(spec.fc())?,
            post_norm: vector(spec.post_norm())?,
            post_norm_bias: vector(spec.post_norm_bias())?,
            mm_gate: matrix(spec.gate())?,
            mm_up: matrix(spec.up())?,
            mm_down: matrix(spec.down())?,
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

/// Reads and decodes one tensor's payload.
fn read_tensor(gguf: &GgufFile, t: &MmprojTensor) -> Result<VisionTensorData, GgufError> {
    let len = usize::try_from(t.byte_len()).map_err(|_| GgufError::SizeOverflow)?;
    let mut raw = vec![0u8; len];
    gguf.read_tensor_slice_at(t.name(), 0, &mut raw)?;
    match t.ggml_type() {
        GgmlType::F32 => {
            let (chunks, rest) = raw.as_chunks::<4>();
            if !rest.is_empty() {
                return Err(GgufError::InvalidTensorDims);
            }
            Ok(VisionTensorData::F32(
                chunks.iter().map(|&c| f32::from_le_bytes(c)).collect(),
            ))
        }
        GgmlType::Bf16 => {
            let (chunks, rest) = raw.as_chunks::<2>();
            if !rest.is_empty() {
                return Err(GgufError::InvalidTensorDims);
            }
            Ok(VisionTensorData::Bf16(
                chunks.iter().map(|&c| u16::from_le_bytes(c)).collect(),
            ))
        }
        other => Err(GgufError::UnsupportedQuantForInference(other)),
    }
}
