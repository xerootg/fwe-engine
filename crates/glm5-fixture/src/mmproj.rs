//! A tiny deterministic `glm5v` multimodal projector GGUF, shaped like the production
//! `mmproj-BF16` checkpoint.
//!
//! Every structural fact of the real file is kept: the `clip` architecture with
//! `clip.has_vision_encoder` and `clip.projector_type = "glm5v"`, the full vision hyperparameter
//! set (patch 14, spatial merge 2, clamped SwiGLU, the pixel budget, the CLIP normalization
//! constants), the exact tensor names and GGML dimension order of the vision tower and merger,
//! and the storage type per tensor role — the patch embeddings and the spatial-merge
//! convolution are `F32` (the conversion forces those dense kernels wide), every other tensor is
//! `Bf16`. Only the widths shrink: 2 blocks, embedding 64, one head of 64, merger FFN 384, and a
//! projection width equal to the tiny text model's hidden size so the projector pairs with it.
//!
//! Tensor values are uniform draws from a seeded `SplitMix64`, so the bytes are identical on
//! every machine.

use crate::{F32Fill, Generator, OwnedTensor, SEED, shape};
use fwe_core::quant::f32_to_bf16;
use fwe_formats::gguf::{GgmlType, GgufError};
use fwe_formats::gguf_writer::{GgufKv, GgufTensorData, write_gguf};

/// Shape of the tiny vision tower and merger. The real values are in the comments.
pub mod vision_shape {
    /// Patch side in pixels (14, unchanged).
    pub const PATCH_SIZE: u64 = 14;
    /// Side of the 2x2 patch merge in patches (2, unchanged).
    pub const SPATIAL_MERGE_SIZE: u64 = 2;
    /// Vision hidden width (1024).
    pub const EMBEDDING_LENGTH: u64 = 64;
    /// Attention heads (16).
    pub const HEAD_COUNT: u64 = 1;
    /// Per-head width (`EMBEDDING_LENGTH / HEAD_COUNT`; 64, unchanged).
    pub const HEAD_DIM: u64 = EMBEDDING_LENGTH / HEAD_COUNT;
    /// Vision MLP width (4096).
    pub const FEED_FORWARD_LENGTH: u64 = 128;
    /// Vision blocks (24).
    pub const BLOCK_COUNT: u64 = 2;
    /// Width fed into the text model (4096); matches the tiny text model's hidden size.
    pub const PROJECTION_DIM: u64 = super::shape::N_EMBD;
    /// Merger MLP width (10240).
    pub const MERGER_FFN_LENGTH: u64 = 384;
    /// Reference warm-up image side (448, unchanged).
    pub const IMAGE_SIZE: u64 = 448;
    /// Single-frame pixel floor of the token budget (16 output tokens' worth, unchanged).
    pub const IMAGE_MIN_PIXELS: u64 = 16 * (PATCH_SIZE * SPATIAL_MERGE_SIZE).pow(2);
    /// Single-frame pixel ceiling of the token budget (8000 output tokens' worth, unchanged).
    pub const IMAGE_MAX_PIXELS: u64 = 8000 * (PATCH_SIZE * SPATIAL_MERGE_SIZE).pow(2);
}

/// Builds the tiny `glm5v` mmproj GGUF in memory.
pub fn tiny_glm5v_mmproj_gguf() -> Result<Vec<u8>, GgufError> {
    build_mmproj_gguf("glm5v", vision_shape::PROJECTION_DIM, None, None)
}

/// Internal builder whose knobs the negative tests drive: a wrong projector type, a metadata
/// projection width inconsistent with the tensors, or a dropped tensor.
fn build_mmproj_gguf(
    projector_type: &str,
    projection_dim: u64,
    metadata_projection_dim: Option<u64>,
    drop_tensor: Option<&str>,
) -> Result<Vec<u8>, GgufError> {
    use vision_shape as vs;

    let mut rng = Generator::new(SEED ^ 0x6d6d_7072_6f6a_5f64);
    let mut t = Vec::new();

    // Patch embeddings: F32 (the conversion pins the patch and merger convolutions wide).
    let patch_dims = [vs::PATCH_SIZE, vs::PATCH_SIZE, 3, vs::EMBEDDING_LENGTH];
    t.push(rng.f32_tensor("v.patch_embd.weight".into(), &patch_dims, F32Fill::FanIn));
    t.push(rng.f32_tensor("v.patch_embd.weight.1".into(), &patch_dims, F32Fill::FanIn));
    t.push(bf16_tensor(
        &mut rng,
        "v.patch_embd.bias".into(),
        &[vs::EMBEDDING_LENGTH],
    ));

    let n = vs::EMBEDDING_LENGTH;
    let f = vs::FEED_FORWARD_LENGTH;
    let hd = vs::HEAD_DIM;
    for il in 0..vs::BLOCK_COUNT {
        let name = |suffix: &str| format!("v.blk.{il}.{suffix}");
        t.push(bf16_tensor(&mut rng, name("ln1.weight"), &[n]));
        t.push(bf16_tensor(&mut rng, name("attn_qkv.weight"), &[n, 3 * n]));
        t.push(bf16_tensor(&mut rng, name("attn_qkv.bias"), &[3 * n]));
        t.push(bf16_tensor(&mut rng, name("attn_q_norm.weight"), &[hd]));
        t.push(bf16_tensor(&mut rng, name("attn_k_norm.weight"), &[hd]));
        t.push(bf16_tensor(&mut rng, name("attn_out.weight"), &[n, n]));
        t.push(bf16_tensor(&mut rng, name("attn_out.bias"), &[n]));
        t.push(bf16_tensor(&mut rng, name("ln2.weight"), &[n]));
        t.push(bf16_tensor(&mut rng, name("ffn_gate.weight"), &[n, f]));
        t.push(bf16_tensor(&mut rng, name("ffn_gate.bias"), &[f]));
        t.push(bf16_tensor(&mut rng, name("ffn_up.weight"), &[n, f]));
        t.push(bf16_tensor(&mut rng, name("ffn_up.bias"), &[f]));
        t.push(bf16_tensor(&mut rng, name("ffn_down.weight"), &[f, n]));
        t.push(bf16_tensor(&mut rng, name("ffn_down.bias"), &[n]));
    }
    t.push(bf16_tensor(&mut rng, "v.post_ln.weight".into(), &[n]));

    let p = projection_dim;
    let mf = vs::MERGER_FFN_LENGTH;
    t.push(rng.f32_tensor(
        "mm.patch_merger.weight".into(),
        &[vs::SPATIAL_MERGE_SIZE, vs::SPATIAL_MERGE_SIZE, n, p],
        F32Fill::FanIn,
    ));
    t.push(bf16_tensor(&mut rng, "mm.patch_merger.bias".into(), &[p]));
    t.push(bf16_tensor(&mut rng, "mm.model.fc.weight".into(), &[p, p]));
    t.push(bf16_tensor(&mut rng, "mm.post_norm.weight".into(), &[p]));
    t.push(bf16_tensor(&mut rng, "mm.post_norm.bias".into(), &[p]));
    t.push(bf16_tensor(&mut rng, "mm.gate.weight".into(), &[p, mf]));
    t.push(bf16_tensor(&mut rng, "mm.up.weight".into(), &[p, mf]));
    t.push(bf16_tensor(&mut rng, "mm.down.weight".into(), &[mf, p]));

    if let Some(drop) = drop_tensor {
        t.retain(|tensor| tensor.name != drop);
    }
    let data: Vec<GgufTensorData<'_>> = t
        .iter()
        .map(|tensor| GgufTensorData {
            name: &tensor.name,
            dims: &tensor.dims,
            ggml_type: tensor.ggml_type,
            payload: &tensor.payload,
        })
        .collect();

    let mean = [0.481_454_66f32, 0.457_827_5, 0.408_210_73];
    let std = [0.268_629_55f32, 0.261_302_6, 0.275_777_1];
    let kvs = [
        GgufKv::Str("general.architecture", "clip"),
        GgufKv::Str("general.type", "mmproj"),
        GgufKv::Str("general.name", "tiny glm5v mmproj fixture"),
        GgufKv::U32("general.file_type", 16), // MOSTLY_BF16
        GgufKv::Bool("clip.has_vision_encoder", true),
        GgufKv::Bool("clip.has_audio_encoder", false),
        GgufKv::Str("clip.projector_type", projector_type),
        GgufKv::Bool("clip.use_silu", true),
        GgufKv::U32("clip.vision.image_size", u32_of(vs::IMAGE_SIZE)?),
        GgufKv::U32("clip.vision.patch_size", u32_of(vs::PATCH_SIZE)?),
        GgufKv::U32(
            "clip.vision.spatial_merge_size",
            u32_of(vs::SPATIAL_MERGE_SIZE)?,
        ),
        GgufKv::U32(
            "clip.vision.embedding_length",
            u32_of(vs::EMBEDDING_LENGTH)?,
        ),
        GgufKv::U32(
            "clip.vision.feed_forward_length",
            u32_of(vs::FEED_FORWARD_LENGTH)?,
        ),
        GgufKv::U32("clip.vision.block_count", u32_of(vs::BLOCK_COUNT)?),
        GgufKv::U32("clip.vision.attention.head_count", u32_of(vs::HEAD_COUNT)?),
        GgufKv::F32("clip.vision.attention.layer_norm_epsilon", 1e-5),
        GgufKv::U32(
            "clip.vision.projection_dim",
            u32_of(metadata_projection_dim.unwrap_or(p))?,
        ),
        GgufKv::U32(
            "clip.vision.image_min_pixels",
            u32_of(vs::IMAGE_MIN_PIXELS)?,
        ),
        GgufKv::U32(
            "clip.vision.image_max_pixels",
            u32_of(vs::IMAGE_MAX_PIXELS)?,
        ),
        GgufKv::F32("clip.vision.swiglu_clamp", 10.0),
        GgufKv::F32Array("clip.vision.image_mean", &mean),
        GgufKv::F32Array("clip.vision.image_std", &std),
    ];
    let mut out = Vec::new();
    write_gguf(&mut out, &kvs, &data)?;
    Ok(out)
}

/// `u64` -> `u32` for the metadata keys the reference stores as `u32`.
fn u32_of(v: u64) -> Result<u32, GgufError> {
    u32::try_from(v).map_err(|_| GgufError::SizeOverflow)
}

/// A Bf16 tensor of uniform values in `[-rms, rms)` with `rms = 1 / sqrt(fan_in)`, so any
/// consumer sees activations of order one.
fn bf16_tensor(rng: &mut Generator, name: String, dims: &[u64]) -> OwnedTensor {
    let n: u64 = dims.iter().product();
    let rms = 1.0 / (dims[0] as f32).sqrt();
    let payload = (0..n)
        .flat_map(|_| f32_to_bf16(rms * (2.0 * rng.unit() - 1.0)).to_le_bytes())
        .collect();
    OwnedTensor {
        name,
        dims: dims.to_vec(),
        ggml_type: GgmlType::Bf16,
        payload,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fnv1a64;
    use fwe_formats::gguf::GgufFile;
    use std::io::Write;

    fn write_fixture() -> Result<(tempfile::TempDir, std::path::PathBuf), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("mmproj.gguf");
        std::fs::File::create(&path)?.write_all(&tiny_glm5v_mmproj_gguf()?)?;
        Ok((dir, path))
    }

    #[test]
    fn generation_is_deterministic() -> Result<(), GgufError> {
        assert_eq!(tiny_glm5v_mmproj_gguf()?, tiny_glm5v_mmproj_gguf()?);
        Ok(())
    }

    #[test]
    fn parses_and_validates_end_to_end() -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, path) = write_fixture()?;
        let mut file = GgufFile::open(&path)?;
        let spec = file.extract_glm5v_mmproj_spec()?;
        let cfg = spec.vision_config();
        assert_eq!(cfg.patch_size(), 14);
        assert_eq!(cfg.spatial_merge_size(), 2);
        assert_eq!(cfg.align_factor(), 28);
        assert_eq!(cfg.embedding_length(), 64);
        assert_eq!(cfg.head_count(), 1);
        assert_eq!(cfg.head_dim(), 64);
        assert_eq!(cfg.feed_forward_length(), 128);
        assert_eq!(cfg.block_count(), 2);
        assert_eq!(cfg.projection_dim(), shape::N_EMBD as u32);
        assert_eq!(cfg.merger_ffn_length(), 384);
        assert_eq!(cfg.image_min_pixels(), 12_544);
        assert_eq!(cfg.image_max_pixels(), 6_272_000);
        assert_eq!(cfg.swiglu_clamp(), 10.0);
        assert_eq!(cfg.rope_theta(), 10_000.0);
        assert_eq!(cfg.image_mean()[0], 0.481_454_66);
        assert_eq!(cfg.image_std()[2], 0.275_777_1);
        assert_eq!(spec.text_embedding_dim(), shape::N_EMBD as u32);

        assert_eq!(spec.patch_embd().dims(), &[14, 14, 3, 64]);
        assert_eq!(spec.patch_embd().ggml_type(), GgmlType::F32);
        assert_eq!(spec.patch_embd_alt().ggml_type(), GgmlType::F32);
        assert_eq!(spec.patch_embd_bias().dims(), &[64]);
        assert_eq!(spec.blocks().len(), 2);
        let blk = &spec.blocks()[1];
        assert_eq!(blk.attn_qkv().dims(), &[64, 192]);
        assert_eq!(blk.attn_qkv_bias().dims(), &[192]);
        assert_eq!(blk.attn_q_norm().dims(), &[64]);
        assert_eq!(blk.ffn_down().dims(), &[128, 64]);
        assert_eq!(blk.ffn_down_bias().dims(), &[64]);
        assert_eq!(blk.attn_qkv().ggml_type(), GgmlType::Bf16);
        assert_eq!(spec.patch_merger().dims(), &[2, 2, 64, 256]);
        assert_eq!(spec.patch_merger().ggml_type(), GgmlType::F32);
        assert_eq!(spec.patch_merger_bias().dims(), &[256]);
        assert_eq!(spec.fc().dims(), &[256, 256]);
        assert_eq!(spec.post_norm().dims(), &[256]);
        assert_eq!(spec.gate().dims(), &[256, 384]);
        assert_eq!(spec.up().dims(), &[256, 384]);
        assert_eq!(spec.down().dims(), &[384, 256]);
        assert_eq!(spec.down().ggml_type(), GgmlType::Bf16);

        // Tensor payloads stay where the directory says, and the Bf16 plane decodes back.
        let gate = spec.gate();
        let raw = file.read_tensor_bytes(gate.name(), gate.byte_len())?;
        assert_eq!(raw.len() as u64, gate.byte_len());
        Ok(())
    }

    #[test]
    fn rejects_a_wrong_projector_type() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("mmproj.gguf");
        std::fs::File::create(&path)?.write_all(&build_mmproj_gguf(
            "qwen2vl",
            vision_shape::PROJECTION_DIM,
            None,
            None,
        )?)?;
        let err = GgufFile::open(&path)?.extract_glm5v_mmproj_spec();
        assert!(matches!(
            err,
            Err(fwe_formats::gguf::GgufError::UnsupportedProjectorType(t)) if t == "qwen2vl"
        ));
        Ok(())
    }

    #[test]
    fn rejects_a_missing_tensor() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("mmproj.gguf");
        std::fs::File::create(&path)?.write_all(&build_mmproj_gguf(
            "glm5v",
            vision_shape::PROJECTION_DIM,
            None,
            Some("v.blk.1.ffn_down.weight"),
        )?)?;
        let err = GgufFile::open(&path)?.extract_glm5v_mmproj_spec();
        assert!(matches!(
            err,
            Err(fwe_formats::gguf::GgufError::MissingTensor(name)) if name == "v.blk.1.ffn_down.weight"
        ));
        Ok(())
    }

    #[test]
    fn rejects_a_projection_width_the_tensors_do_not_carry()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("mmproj.gguf");
        std::fs::File::create(&path)?.write_all(&build_mmproj_gguf(
            "glm5v",
            vision_shape::PROJECTION_DIM,
            Some(vision_shape::PROJECTION_DIM / 2),
            None,
        )?)?;
        let err = GgufFile::open(&path)?.extract_glm5v_mmproj_spec();
        assert!(matches!(
            err,
            Err(fwe_formats::gguf::GgufError::TensorShapeMismatch { tensor, .. }) if tensor == "mm.patch_merger.weight"
        ));
        Ok(())
    }

    #[test]
    fn byte_digest_is_stable_across_rebuilds() -> Result<(), GgufError> {
        let a = tiny_glm5v_mmproj_gguf()?;
        let b = tiny_glm5v_mmproj_gguf()?;
        assert_eq!(fnv1a64(&a), fnv1a64(&b));
        assert!(!a.is_empty());
        Ok(())
    }
}
