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
    weights_digest: [u8; 32],
}

impl LoadedGlm5Mmproj {
    /// Opens a single-file projector GGUF and loads it ([`Self::from_gguf`]).
    pub fn open(path: &Path) -> Result<Self, GgufError> {
        Self::from_gguf(&GgufFile::open(path)?)
    }

    /// Extracts the projector specification from `gguf`, checks every tensor against the
    /// per-tensor and cumulative payload limits before allocating any tensor buffer, reads and
    /// decodes each payload (`F32` to `f32`, `Bf16` to its bit patterns), validates the vision
    /// tower shapes, and computes the deterministic [`Self::weights_digest`].
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, GgufError> {
        let spec = gguf.extract_glm5v_mmproj_spec()?;
        check_spec_payload_budget(
            &spec,
            PayloadBudget::new(MAX_MMPROJ_TENSOR_BYTES, MAX_MMPROJ_TOTAL_BYTES),
        )?;
        let mut reader = TensorReader::new(gguf);
        let mut hasher = blake3::Hasher::new();
        hash_vision_config(&mut hasher, spec.vision_config());
        let patch_embd = reader.matrix_hashed(spec.patch_embd(), &mut hasher)?;
        let patch_embd_alt = reader.matrix_hashed(spec.patch_embd_alt(), &mut hasher)?;
        let patch_embd_bias = reader.vector_hashed(spec.patch_embd_bias(), &mut hasher)?;
        let mut blocks = Vec::with_capacity(spec.blocks().len());
        for b in spec.blocks() {
            blocks.push(fwe_core::glm5_vision_tower::Glm5VisionBlock {
                ln1: reader.vector_hashed(b.ln1(), &mut hasher)?,
                attn_qkv: reader.matrix_hashed(b.attn_qkv(), &mut hasher)?,
                attn_qkv_bias: reader.vector_hashed(b.attn_qkv_bias(), &mut hasher)?,
                attn_q_norm: reader.vector_hashed(b.attn_q_norm(), &mut hasher)?,
                attn_k_norm: reader.vector_hashed(b.attn_k_norm(), &mut hasher)?,
                attn_out: reader.matrix_hashed(b.attn_out(), &mut hasher)?,
                attn_out_bias: reader.vector_hashed(b.attn_out_bias(), &mut hasher)?,
                ln2: reader.vector_hashed(b.ln2(), &mut hasher)?,
                ffn_gate: reader.matrix_hashed(b.ffn_gate(), &mut hasher)?,
                ffn_gate_bias: reader.vector_hashed(b.ffn_gate_bias(), &mut hasher)?,
                ffn_up: reader.matrix_hashed(b.ffn_up(), &mut hasher)?,
                ffn_up_bias: reader.vector_hashed(b.ffn_up_bias(), &mut hasher)?,
                ffn_down: reader.matrix_hashed(b.ffn_down(), &mut hasher)?,
                ffn_down_bias: reader.vector_hashed(b.ffn_down_bias(), &mut hasher)?,
            });
        }
        let tensors = Glm5VisionTowerTensors {
            patch_embd,
            patch_embd_alt,
            patch_embd_bias,
            blocks,
            post_ln: reader.vector_hashed(spec.post_ln(), &mut hasher)?,
            patch_merger: reader.matrix_hashed(spec.patch_merger(), &mut hasher)?,
            patch_merger_bias: reader.vector_hashed(spec.patch_merger_bias(), &mut hasher)?,
            fc: reader.matrix_hashed(spec.fc(), &mut hasher)?,
            post_norm: reader.vector_hashed(spec.post_norm(), &mut hasher)?,
            post_norm_bias: reader.vector_hashed(spec.post_norm_bias(), &mut hasher)?,
            mm_gate: reader.matrix_hashed(spec.gate(), &mut hasher)?,
            mm_up: reader.matrix_hashed(spec.up(), &mut hasher)?,
            mm_down: reader.matrix_hashed(spec.down(), &mut hasher)?,
        };
        let tower = OwnedGlm5VisionTower::new(spec.vision_config().clone(), tensors)?;
        let weights_digest = *hasher.finalize().as_bytes();
        Ok(Self {
            spec,
            tower,
            weights_digest,
        })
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

    /// Deterministic BLAKE3 digest over the projector's [`Glm5VisionConfig`] hyperparameters and
    /// every tensor in canonical order (name, dimensions, storage type tag, and decoded payload
    /// bits), computed once at load.
    #[must_use]
    pub const fn weights_digest(&self) -> [u8; 32] {
        self.weights_digest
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

/// Charges every tensor of `spec` against `budget` before any tensor payload is read or allocated.
fn check_spec_payload_budget(
    spec: &Glm5MmprojSpec,
    mut budget: PayloadBudget,
) -> Result<(), GgufError> {
    let mut charge = |t: &MmprojTensor| budget.charge(t.byte_len());
    charge(spec.patch_embd())?;
    charge(spec.patch_embd_alt())?;
    charge(spec.patch_embd_bias())?;
    for b in spec.blocks() {
        charge(b.ln1())?;
        charge(b.attn_qkv())?;
        charge(b.attn_qkv_bias())?;
        charge(b.attn_q_norm())?;
        charge(b.attn_k_norm())?;
        charge(b.attn_out())?;
        charge(b.attn_out_bias())?;
        charge(b.ln2())?;
        charge(b.ffn_gate())?;
        charge(b.ffn_gate_bias())?;
        charge(b.ffn_up())?;
        charge(b.ffn_up_bias())?;
        charge(b.ffn_down())?;
        charge(b.ffn_down_bias())?;
    }
    charge(spec.post_ln())?;
    charge(spec.patch_merger())?;
    charge(spec.patch_merger_bias())?;
    charge(spec.fc())?;
    charge(spec.post_norm())?;
    charge(spec.post_norm_bias())?;
    charge(spec.gate())?;
    charge(spec.up())?;
    charge(spec.down())?;
    Ok(())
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

/// Folds the projector's vision hyperparameters into `hasher` in canonical field order.
fn hash_vision_config(hasher: &mut blake3::Hasher, cfg: &Glm5VisionConfig) {
    hasher.update(b"fwe.glm5v.mmproj.v1\0");
    hasher.update(&cfg.patch_size().to_le_bytes());
    hasher.update(&cfg.spatial_merge_size().to_le_bytes());
    hasher.update(&cfg.image_size().to_le_bytes());
    hasher.update(&cfg.embedding_length().to_le_bytes());
    hasher.update(&cfg.feed_forward_length().to_le_bytes());
    hasher.update(&cfg.block_count().to_le_bytes());
    hasher.update(&cfg.head_count().to_le_bytes());
    hasher.update(&cfg.projection_dim().to_le_bytes());
    hasher.update(&cfg.merger_ffn_length().to_le_bytes());
    hasher.update(&cfg.model_min_pixels().to_le_bytes());
    hasher.update(&cfg.model_max_pixels().to_le_bytes());
    hasher.update(&cfg.swiglu_clamp().to_bits().to_le_bytes());
    hasher.update(&cfg.layer_norm_eps().to_bits().to_le_bytes());
    hasher.update(&cfg.rope_theta().to_bits().to_le_bytes());
    for v in cfg.image_mean() {
        hasher.update(&v.to_bits().to_le_bytes());
    }
    for v in cfg.image_std() {
        hasher.update(&v.to_bits().to_le_bytes());
    }
}

/// Folds one tensor's metadata and decoded payload bits into `hasher`.
fn hash_tensor_payload(hasher: &mut blake3::Hasher, t: &MmprojTensor, data: &VisionTensorData) {
    hasher.update(&(t.name().len() as u64).to_le_bytes());
    hasher.update(t.name().as_bytes());
    hasher.update(&(t.dims().len() as u64).to_le_bytes());
    for &d in t.dims() {
        hasher.update(&d.to_le_bytes());
    }
    match data {
        VisionTensorData::F32(values) => {
            hasher.update(b"f32\0");
            hasher.update(&(values.len() as u64).to_le_bytes());
            for &v in values {
                hasher.update(&v.to_bits().to_le_bytes());
            }
        }
        VisionTensorData::Bf16(values) => {
            hasher.update(b"bf16");
            hasher.update(&(values.len() as u64).to_le_bytes());
            for &bits in values {
                hasher.update(&bits.to_le_bytes());
            }
        }
    }
}

/// Reads and decodes projector tensors after [`check_spec_payload_budget`] has validated the
/// per-tensor and cumulative payload limits, reusing one raw byte buffer across tensors.
struct TensorReader<'g> {
    gguf: &'g GgufFile,
    raw: Vec<u8>,
}

impl<'g> TensorReader<'g> {
    const fn new(gguf: &'g GgufFile) -> Self {
        Self {
            gguf,
            raw: Vec::new(),
        }
    }

    fn matrix_hashed(
        &mut self,
        t: &MmprojTensor,
        hasher: &mut blake3::Hasher,
    ) -> Result<OwnedVisionMatrix, GgufError> {
        let (rows, cols) = matrix_shape(t)?;
        let data = self.read(t)?;
        hash_tensor_payload(hasher, t, &data);
        Ok(OwnedVisionMatrix::new(rows, cols, data)?)
    }

    fn vector_hashed(
        &mut self,
        t: &MmprojTensor,
        hasher: &mut blake3::Hasher,
    ) -> Result<OwnedVisionVector, GgufError> {
        if t.dims().len() != 1 {
            return Err(GgufError::InvalidTensorDims);
        }
        let data = self.read(t)?;
        hash_tensor_payload(hasher, t, &data);
        Ok(OwnedVisionVector::new(data)?)
    }

    /// Reads and decodes one tensor's payload (`F32` to `f32`, `Bf16` to its bit patterns).
    fn read(&mut self, t: &MmprojTensor) -> Result<VisionTensorData, GgufError> {
        let ggml_type = t.ggml_type();
        if !matches!(ggml_type, GgmlType::F32 | GgmlType::Bf16) {
            return Err(GgufError::UnsupportedQuantForInference(ggml_type));
        }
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

    #[test]
    fn loader_enforces_per_tensor_and_cumulative_payload_limits()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::gguf_writer::{GgufKv, GgufTensorData, write_gguf_file, write_sparse_gguf_file};

        let dir = tempfile::tempdir()?;
        let build_specs = |n: u64, f: u64, blocks: u32, p: u64, mf: u64| {
            let ps = 2u64;
            let msz = 2u64;
            let hd = n / 2;
            let mut specs: Vec<(String, Vec<u64>, GgmlType)> = vec![
                (
                    "v.patch_embd.weight".into(),
                    vec![ps, ps, 3, n],
                    GgmlType::F32,
                ),
                (
                    "v.patch_embd.weight.1".into(),
                    vec![ps, ps, 3, n],
                    GgmlType::Bf16,
                ),
                ("v.patch_embd.bias".into(), vec![n], GgmlType::F32),
            ];
            for il in 0..blocks {
                let b = |s: &str| format!("v.blk.{il}.{s}");
                specs.extend([
                    (b("ln1.weight"), vec![n], GgmlType::F32),
                    (b("attn_qkv.weight"), vec![n, 3 * n], GgmlType::Bf16),
                    (b("attn_qkv.bias"), vec![3 * n], GgmlType::F32),
                    (b("attn_q_norm.weight"), vec![hd], GgmlType::F32),
                    (b("attn_k_norm.weight"), vec![hd], GgmlType::F32),
                    (b("attn_out.weight"), vec![n, n], GgmlType::Bf16),
                    (b("attn_out.bias"), vec![n], GgmlType::F32),
                    (b("ln2.weight"), vec![n], GgmlType::F32),
                    (b("ffn_gate.weight"), vec![n, f], GgmlType::F32),
                    (b("ffn_gate.bias"), vec![f], GgmlType::F32),
                    (b("ffn_up.weight"), vec![n, f], GgmlType::F32),
                    (b("ffn_up.bias"), vec![f], GgmlType::F32),
                    (b("ffn_down.weight"), vec![f, n], GgmlType::F32),
                    (b("ffn_down.bias"), vec![n], GgmlType::F32),
                ]);
            }
            specs.extend([
                ("v.post_ln.weight".into(), vec![n], GgmlType::F32),
                (
                    "mm.patch_merger.weight".into(),
                    vec![msz, msz, n, p],
                    GgmlType::F32,
                ),
                ("mm.patch_merger.bias".into(), vec![p], GgmlType::F32),
                ("mm.model.fc.weight".into(), vec![p, p], GgmlType::Bf16),
                ("mm.post_norm.weight".into(), vec![p], GgmlType::F32),
                ("mm.post_norm.bias".into(), vec![p], GgmlType::F32),
                ("mm.gate.weight".into(), vec![p, mf], GgmlType::F32),
                ("mm.up.weight".into(), vec![p, mf], GgmlType::F32),
                ("mm.down.weight".into(), vec![mf, p], GgmlType::F32),
            ]);
            specs
        };
        let kvs_for = |n: u32, f: u32, blocks: u32, p: u32| {
            vec![
                GgufKv::Str("general.architecture", "clip"),
                GgufKv::Bool("clip.has_vision_encoder", true),
                GgufKv::Str("clip.projector_type", "glm5v"),
                GgufKv::Bool("clip.use_silu", true),
                GgufKv::U32("clip.vision.embedding_length", n),
                GgufKv::U32("clip.vision.attention.head_count", 2),
                GgufKv::U32("clip.vision.feed_forward_length", f),
                GgufKv::U32("clip.vision.block_count", blocks),
                GgufKv::U32("clip.vision.projection_dim", p),
                GgufKv::U32("clip.vision.image_size", 16),
                GgufKv::U32("clip.vision.patch_size", 2),
                GgufKv::U32("clip.vision.spatial_merge_size", 2),
                GgufKv::U32("clip.vision.image_min_pixels", 16),
                GgufKv::U32("clip.vision.image_max_pixels", 4096),
                GgufKv::F32("clip.vision.attention.layer_norm_epsilon", 1e-6),
                GgufKv::F32("clip.vision.swiglu_clamp", 10.0),
                GgufKv::F32Array("clip.vision.image_mean", &[0.5, 0.5, 0.5]),
                GgufKv::F32Array("clip.vision.image_std", &[0.5, 0.5, 0.5]),
            ]
        };

        // 1) One tensor over `MAX_MMPROJ_TENSOR_BYTES` (`4096 * 32769 * 4 = 512 MiB + 16 KiB`),
        // while the whole projector stays under `MAX_MMPROJ_TOTAL_BYTES`: refused with
        // `mmproj_tensor_bytes` through `LoadedGlm5Mmproj::open`.
        let over_tensor_path = dir.path().join("over_tensor.gguf");
        let over_tensor_specs = build_specs(8, 8, 1, 4096, 32_769);
        let borrowed: Vec<(&str, &[u64], GgmlType)> = over_tensor_specs
            .iter()
            .map(|(name, dims, ty)| (name.as_str(), dims.as_slice(), *ty))
            .collect();
        write_sparse_gguf_file(&over_tensor_path, &kvs_for(8, 8, 1, 4096), &borrowed)?;
        let want_tensor_bytes = 4096_u64 * 32_769 * 4;
        assert!(want_tensor_bytes > MAX_MMPROJ_TENSOR_BYTES);
        assert!(want_tensor_bytes * 3 < MAX_MMPROJ_TOTAL_BYTES);
        assert!(matches!(
            LoadedGlm5Mmproj::open(&over_tensor_path),
            Err(GgufError::LimitExceeded {
                field: "mmproj_tensor_bytes",
                actual,
                limit: MAX_MMPROJ_TENSOR_BYTES,
            }) if actual == want_tensor_bytes
        ));

        // 2) Every tensor within `MAX_MMPROJ_TENSOR_BYTES` (`2048 * 32768 * 4 = 256 MiB`), while 6
        // blocks' three FFN matrices sum past `MAX_MMPROJ_TOTAL_BYTES` (`18 * 256 MiB = 4.5 GiB`):
        // refused with `mmproj_total_bytes` up front before any tensor is read.
        let over_total_path = dir.path().join("over_total.gguf");
        let over_total_specs = build_specs(2048, 32_768, 6, 8, 8);
        let borrowed_total: Vec<(&str, &[u64], GgmlType)> = over_total_specs
            .iter()
            .map(|(name, dims, ty)| (name.as_str(), dims.as_slice(), *ty))
            .collect();
        write_sparse_gguf_file(
            &over_total_path,
            &kvs_for(2048, 32_768, 6, 8),
            &borrowed_total,
        )?;
        let over_total_spec = GgufFile::open(&over_total_path)?.extract_glm5v_mmproj_spec()?;
        assert!(matches!(
            check_spec_payload_budget(
                &over_total_spec,
                PayloadBudget::new(MAX_MMPROJ_TENSOR_BYTES, MAX_MMPROJ_TOTAL_BYTES),
            ),
            Err(GgufError::LimitExceeded {
                field: "mmproj_total_bytes",
                actual,
                limit: MAX_MMPROJ_TOTAL_BYTES,
            }) if actual > MAX_MMPROJ_TOTAL_BYTES
        ));
        assert!(matches!(
            LoadedGlm5Mmproj::open(&over_total_path),
            Err(GgufError::LimitExceeded {
                field: "mmproj_total_bytes",
                actual,
                limit: MAX_MMPROJ_TOTAL_BYTES,
            }) if actual > MAX_MMPROJ_TOTAL_BYTES
        ));

        // 3) Compact projector within both limits loads cleanly.
        let ok_path = dir.path().join("ok.gguf");
        let ok_specs = build_specs(8, 8, 1, 8, 8);
        let payloads: Vec<Vec<u8>> = ok_specs
            .iter()
            .map(
                |(_, dims, ty)| -> Result<Vec<u8>, Box<dyn std::error::Error>> {
                    Ok(vec![0u8; usize::try_from(ty.tensor_byte_len(dims)?)?])
                },
            )
            .collect::<Result<_, _>>()?;
        let data: Vec<GgufTensorData<'_>> = ok_specs
            .iter()
            .zip(&payloads)
            .map(|((name, dims, ty), payload)| GgufTensorData {
                name: name.as_str(),
                dims: dims.as_slice(),
                ggml_type: *ty,
                payload: payload.as_slice(),
            })
            .collect();
        write_gguf_file(&ok_path, &kvs_for(8, 8, 1, 8), &data)?;
        let loaded = LoadedGlm5Mmproj::open(&ok_path)?;
        assert_eq!(loaded.vision_config().block_count(), 1);
        let loaded_again = LoadedGlm5Mmproj::open(&ok_path)?;
        assert_eq!(loaded.weights_digest(), loaded_again.weights_digest());

        // Flipping one weight byte or one hyperparameter changes `weights_digest()`.
        let mut mutated_payloads = payloads.clone();
        mutated_payloads[0][0] = 0x3f;
        let mutated_data: Vec<GgufTensorData<'_>> = ok_specs
            .iter()
            .zip(&mutated_payloads)
            .map(|((name, dims, ty), payload)| GgufTensorData {
                name: name.as_str(),
                dims: dims.as_slice(),
                ggml_type: *ty,
                payload: payload.as_slice(),
            })
            .collect();
        let mutated_weight_path = dir.path().join("mutated_weight.gguf");
        write_gguf_file(&mutated_weight_path, &kvs_for(8, 8, 1, 8), &mutated_data)?;
        let mutated_weight = LoadedGlm5Mmproj::open(&mutated_weight_path)?;
        assert_ne!(mutated_weight.weights_digest(), loaded.weights_digest());

        // Flipping a 1-D vector byte (bias and layer norm) must also change `weights_digest()`.
        for vector_name in ["v.patch_embd.bias", "v.blk.0.ln1.weight"] {
            let idx = ok_specs
                .iter()
                .position(|(name, _, _)| name == vector_name)
                .ok_or("missing expected 1-D vector tensor")?;
            let mut mutated_vec_payloads = payloads.clone();
            mutated_vec_payloads[idx][0] = 0x3f;
            let mutated_vec_data: Vec<GgufTensorData<'_>> = ok_specs
                .iter()
                .zip(&mutated_vec_payloads)
                .map(|((name, dims, ty), payload)| GgufTensorData {
                    name: name.as_str(),
                    dims: dims.as_slice(),
                    ggml_type: *ty,
                    payload: payload.as_slice(),
                })
                .collect();
            let mutated_vec_path = dir.path().join(format!("mutated_{vector_name}.gguf"));
            write_gguf_file(&mutated_vec_path, &kvs_for(8, 8, 1, 8), &mutated_vec_data)?;
            let mutated_vec = LoadedGlm5Mmproj::open(&mutated_vec_path)?;
            assert_ne!(
                mutated_vec.weights_digest(),
                loaded.weights_digest(),
                "flipping 1-D vector `{vector_name}` must change weights_digest"
            );
        }

        // Overwrite `swiglu_clamp` to verify hyperparameters enter `weights_digest()`.
        let mut kvs_clamp = kvs_for(8, 8, 1, 8);
        if let Some(entry) = kvs_clamp
            .iter_mut()
            .find(|kv| matches!(kv, GgufKv::F32("clip.vision.swiglu_clamp", _)))
        {
            *entry = GgufKv::F32("clip.vision.swiglu_clamp", 12.0);
        }
        let mutated_cfg_path = dir.path().join("mutated_cfg.gguf");
        write_gguf_file(&mutated_cfg_path, &kvs_clamp, &data)?;
        let mutated_cfg = LoadedGlm5Mmproj::open(&mutated_cfg_path)?;
        assert_ne!(mutated_cfg.weights_digest(), loaded.weights_digest());
        Ok(())
    }
}
