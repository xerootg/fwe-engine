//! A tiny deterministic `glm5v` multimodal projector GGUF, shaped like the production
//! `mmproj-BF16` checkpoint.
//!
//! Every structural fact of the real file is kept: the `clip` architecture with
//! `clip.has_vision_encoder` and `clip.projector_type = "glm5v"`, the full vision hyperparameter
//! set (patch 14, spatial merge 2, clamped SwiGLU, the pixel budget, the CLIP normalization
//! constants), the exact tensor names and GGML dimension order of the vision tower and merger,
//! and the storage type per tensor role — the patch embeddings and the spatial-merge
//! convolution are `F32` (the conversion forces those dense kernels wide), every vector (norm
//! weights and biases) is `F32` as the conversion writes every one-dimensional tensor, and every
//! other matrix is `Bf16`. The reference CPU backend has no `F32 + Bf16` add or multiply, so a
//! `Bf16` vector would not even run there. Only the widths shrink: 2 blocks, embedding 64, one
//! head of 64, merger FFN 384, and a projection width equal to the tiny text model's hidden size
//! so the projector pairs with it.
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

/// [`crate::fnv1a64`] of the bytes [`tiny_glm5v_mmproj_gguf`] returns. The image golds are only
/// valid for these bytes.
pub const TINY_MMPROJ_FORK_FNV: u64 = 0xd689_c905_eb50_a984;

/// One image gold: the fork's `mtmd` embeddings of [`synthetic_rgb`]`(width, height)` through
/// [`tiny_glm5v_mmproj_gguf`] (`tools/glm5-ref/mmprojdump.cpp`, aarch64 CPU build at
/// [`crate::FORK_COMMIT`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageGold {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Embedding rows (`<|image|>` placeholders) the image becomes.
    pub tokens: usize,
    /// [`crate::fnv1a64`] of the embeddings' little-endian `f32` bytes.
    pub fnv: u64,
}

/// The fork's embeddings of three synthetic images: the pixel floor, a wide image and a tall one
/// (both resized up to the floor's pixel count, with black canvas padding). Generated with an
/// `aarch64-linux-gnu` build linked to glibc 2.44 (CORE-MATH correctly rounded `erff`; the tiny
/// projector's `1 / sqrt(256)` post-norm scale keeps `gelu_erf` inputs near zero, so glibc 2.39
/// produces the same digests).
pub const IMAGE_GOLDS: [ImageGold; 3] = [
    ImageGold {
        width: 28,
        height: 28,
        tokens: 16,
        fnv: 0x31e9_0b71_21f2_ebfa,
    },
    ImageGold {
        width: 60,
        height: 40,
        tokens: 20,
        fnv: 0x9833_7126_e57a_71a5,
    },
    ImageGold {
        width: 56,
        height: 84,
        tokens: 20,
        fnv: 0x4f6e_35f0_bcca_85dd,
    },
];

/// Packed RGB bytes of the synthetic test image: pixel `(x, y)`, channel `c` is
/// `(37 x + 101 y + 67 c + (x y) mod 251) mod 256`.
#[must_use]
pub fn synthetic_rgb(width: u32, height: u32) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
    for y in 0..height {
        for x in 0..width {
            for c in 0..3 {
                rgb.push(((x * 37 + y * 101 + c * 67 + (x * y) % 251) & 255) as u8);
            }
        }
    }
    rgb
}

/// Builds the tiny `glm5v` mmproj GGUF in memory.
pub fn tiny_glm5v_mmproj_gguf() -> Result<Vec<u8>, GgufError> {
    Ok(build_mmproj(&MmprojOverrides::default())?.1)
}

/// Knobs the negative tests drive: each field breaks one invariant of an otherwise
/// well-formed tiny projector file.
#[derive(Debug, Clone, Copy)]
struct MmprojOverrides {
    /// `clip.projector_type` (the valid file carries `"glm5v"`).
    projector_type: &'static str,
    /// Width the merger tensors and the metadata both carry (the valid file carries
    /// [`vision_shape::PROJECTION_DIM`]).
    projection_dim: Option<u64>,
    /// Metadata `clip.vision.projection_dim` written inconsistent with the tensors.
    metadata_projection_dim: Option<u64>,
    /// One tensor to drop from the directory.
    drop_tensor: Option<&'static str>,
    /// Storage type forced onto one named tensor, e.g. a quantized one.
    tensor_type_override: Option<(&'static str, GgmlType)>,
    /// Tensor whose two dims are swapped: same element count, wrong shape.
    transposed_tensor: Option<&'static str>,
    /// Element count of `clip.vision.image_mean` (the valid file carries 3).
    image_mean_len: Option<usize>,
    /// Metadata `clip.vision.block_count` override.
    block_count: Option<u64>,
    /// `clip.use_silu` (the valid file carries `Some(true)`).
    use_silu: Option<bool>,
    /// `clip.use_gelu` (the valid file omits this key).
    use_gelu: Option<bool>,
}

impl Default for MmprojOverrides {
    fn default() -> Self {
        Self {
            projector_type: "glm5v",
            projection_dim: None,
            metadata_projection_dim: None,
            drop_tensor: None,
            tensor_type_override: None,
            transposed_tensor: None,
            image_mean_len: None,
            block_count: None,
            use_silu: Some(true),
            use_gelu: None,
        }
    }
}

/// Builds the tiny projector as its tensor list plus the serialized GGUF, so tests can check
/// payloads against the directory's recorded offsets.
fn build_mmproj(overrides: &MmprojOverrides) -> Result<(Vec<OwnedTensor>, Vec<u8>), GgufError> {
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

    let p = overrides
        .projection_dim
        .unwrap_or(vision_shape::PROJECTION_DIM);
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

    if let Some(drop) = overrides.drop_tensor {
        t.retain(|tensor| tensor.name != drop);
    }
    if let Some((name, ggml_type)) = overrides.tensor_type_override {
        let tensor = t
            .iter_mut()
            .find(|tensor| tensor.name == name)
            .ok_or(GgufError::MissingTensor(name.to_owned()))?;
        tensor.ggml_type = ggml_type;
        tensor.payload = vec![0u8; ggml_type.tensor_byte_len(&tensor.dims)? as usize];
    }
    if let Some(name) = overrides.transposed_tensor {
        let tensor = t
            .iter_mut()
            .find(|tensor| tensor.name == name)
            .ok_or(GgufError::MissingTensor(name.to_owned()))?;
        tensor.dims.swap(0, 1);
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

    let std = [0.268_629_55f32, 0.261_302_6, 0.275_777_1];
    let mut mean = vec![0.481_454_66f32, 0.457_827_5, 0.408_210_73];
    mean.resize(overrides.image_mean_len.unwrap_or(3), 0.25);
    let mut kvs = vec![
        GgufKv::Str("general.architecture", "clip"),
        GgufKv::Str("general.type", "mmproj"),
        GgufKv::Str("general.name", "tiny glm5v mmproj fixture"),
        GgufKv::U32("general.file_type", 32), // LLAMA_FTYPE_MOSTLY_BF16
        GgufKv::Bool("clip.has_vision_encoder", true),
        GgufKv::Bool("clip.has_audio_encoder", false),
        GgufKv::Str("clip.projector_type", overrides.projector_type),
    ];
    if let Some(use_silu) = overrides.use_silu {
        kvs.push(GgufKv::Bool("clip.use_silu", use_silu));
    }
    if let Some(use_gelu) = overrides.use_gelu {
        kvs.push(GgufKv::Bool("clip.use_gelu", use_gelu));
    }
    kvs.extend([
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
        GgufKv::U32(
            "clip.vision.block_count",
            u32_of(overrides.block_count.unwrap_or(vs::BLOCK_COUNT))?,
        ),
        GgufKv::U32("clip.vision.attention.head_count", u32_of(vs::HEAD_COUNT)?),
        GgufKv::F32("clip.vision.attention.layer_norm_epsilon", 1e-5),
        GgufKv::U32(
            "clip.vision.projection_dim",
            u32_of(overrides.metadata_projection_dim.unwrap_or(p))?,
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
    ]);
    let mut out = Vec::new();
    write_gguf(&mut out, &kvs, &data)?;
    Ok((t, out))
}

/// `u64` -> `u32` for the metadata keys the reference stores as `u32`.
fn u32_of(v: u64) -> Result<u32, GgufError> {
    u32::try_from(v).map_err(|_| GgufError::SizeOverflow)
}

/// A tensor of uniform values in `[-rms, rms)` with `rms = 1 / sqrt(fan_in)`, so any consumer
/// sees activations of order one. Matrices are stored `Bf16`; vectors (one dimension) are stored
/// `F32`, as the conversion writes every one-dimensional tensor.
fn bf16_tensor(rng: &mut Generator, name: String, dims: &[u64]) -> OwnedTensor {
    let n: u64 = dims.iter().product();
    let rms = 1.0 / (dims[0] as f32).sqrt();
    let vector = dims.len() == 1;
    let payload = (0..n)
        .flat_map(|_| {
            let v = rms * (2.0 * rng.unit() - 1.0);
            if vector {
                v.to_le_bytes().to_vec()
            } else {
                f32_to_bf16(v).to_le_bytes().to_vec()
            }
        })
        .collect();
    OwnedTensor {
        name,
        dims: dims.to_vec(),
        ggml_type: if vector {
            GgmlType::F32
        } else {
            GgmlType::Bf16
        },
        payload,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fnv1a64;
    use fwe_core::quant::bf16_to_f32;
    use fwe_formats::gguf::{GgufError, GgufFile, MAX_MODEL_LAYERS, ShardedGgufFile};
    use std::io::Write;

    fn write_fixture() -> Result<(tempfile::TempDir, std::path::PathBuf), Box<dyn std::error::Error>>
    {
        write_bytes("mmproj.gguf", &tiny_glm5v_mmproj_gguf()?)
    }

    fn write_bytes(
        name: &str,
        bytes: &[u8],
    ) -> Result<(tempfile::TempDir, std::path::PathBuf), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join(name);
        std::fs::File::create(&path)?.write_all(bytes)?;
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
        // The checkpoint carries 8000 tokens' worth of pixels; the active budget the
        // preprocessor enforces starts at the reference server's 46*46-token default.
        assert_eq!(cfg.model_min_pixels(), 12_544);
        assert_eq!(cfg.model_max_pixels(), 6_272_000);
        assert_eq!(cfg.image_min_pixels(), 12_544);
        assert_eq!(cfg.image_max_pixels(), 1_658_944);
        assert_eq!(cfg.swiglu_clamp(), 10.0);
        assert_eq!(cfg.rope_theta(), 10_000.0);
        assert_eq!(cfg.image_mean()[0], 0.481_454_66);
        assert_eq!(cfg.image_std()[2], 0.275_777_1);
        assert_eq!(spec.text_embedding_dim(), shape::N_EMBD as u32);

        assert_eq!(spec.patch_embd().dims(), &[14, 14, 3, 64]);
        assert_eq!(spec.patch_embd().ggml_type(), GgmlType::F32);
        assert_eq!(spec.patch_embd_alt().ggml_type(), GgmlType::F32);
        assert_eq!(spec.patch_embd_bias().dims(), &[64]);
        assert_eq!(spec.patch_embd_bias().ggml_type(), GgmlType::F32);
        assert_eq!(spec.blocks().len(), 2);
        let blk = &spec.blocks()[1];
        assert_eq!(blk.attn_qkv().dims(), &[64, 192]);
        assert_eq!(blk.attn_qkv_bias().dims(), &[192]);
        assert_eq!(blk.attn_q_norm().dims(), &[64]);
        assert_eq!(blk.ffn_down().dims(), &[128, 64]);
        assert_eq!(blk.ffn_down_bias().dims(), &[64]);
        assert_eq!(blk.attn_qkv().ggml_type(), GgmlType::Bf16);
        assert_eq!(blk.attn_qkv_bias().ggml_type(), GgmlType::F32);
        assert_eq!(blk.attn_q_norm().ggml_type(), GgmlType::F32);
        assert_eq!(blk.ln1().ggml_type(), GgmlType::F32);
        assert_eq!(spec.patch_merger().dims(), &[2, 2, 64, 256]);
        assert_eq!(spec.patch_merger().ggml_type(), GgmlType::F32);
        assert_eq!(spec.patch_merger_bias().dims(), &[256]);
        assert_eq!(spec.fc().dims(), &[256, 256]);
        assert_eq!(spec.post_norm().dims(), &[256]);
        assert_eq!(spec.post_norm().ggml_type(), GgmlType::F32);
        assert_eq!(spec.post_norm_bias().ggml_type(), GgmlType::F32);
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
    fn tensor_payloads_sit_where_the_directory_records() -> Result<(), Box<dyn std::error::Error>> {
        let (tensors, bytes) = build_mmproj(&MmprojOverrides::default())?;
        let (_dir, path) = write_bytes("mmproj.gguf", &bytes)?;
        let file = GgufFile::open(&path)?;
        let spec = file.extract_glm5v_mmproj_spec()?;
        let data_offset = file.data_offset();
        // Several tensors from different parts of the directory, none of them the first.
        for tensor in [
            spec.patch_embd_alt(),
            spec.blocks()[1].attn_qkv(),
            spec.blocks()[0].ffn_down(),
            spec.down(),
        ] {
            let built = tensors
                .iter()
                .find(|t| t.name == tensor.name())
                .ok_or_else(|| GgufError::MissingTensor(tensor.name().to_owned()))?;
            let start = usize::try_from(data_offset + tensor.data_rel_offset())
                .map_err(|_| GgufError::SizeOverflow)?;
            let end =
                start + usize::try_from(tensor.byte_len()).map_err(|_| GgufError::SizeOverflow)?;
            assert_eq!(
                &bytes[start..end],
                built.payload.as_slice(),
                "{} payload bytes at data_offset + data_rel_offset",
                tensor.name()
            );
            if tensor.ggml_type() == GgmlType::Bf16 {
                let first = u16::from_le_bytes([bytes[start], bytes[start + 1]]);
                let expected = u16::from_le_bytes([built.payload[0], built.payload[1]]);
                assert_eq!(
                    bf16_to_f32(first),
                    bf16_to_f32(expected),
                    "{} decodes to the built value",
                    tensor.name()
                );
                assert!(bf16_to_f32(first).is_finite());
            }
        }
        Ok(())
    }

    #[test]
    fn text_compatibility_pairs_matching_widths_and_refuses_mismatched()
    -> Result<(), Box<dyn std::error::Error>> {
        let text_dir = tempfile::tempdir()?;
        let text_path = text_dir.path().join("text.gguf");
        std::fs::File::create(&text_path)?.write_all(&crate::tiny_glm5_gguf()?)?;
        let text = GgufFile::open(&text_path)?.extract_glm5_config()?;

        let (_dir, path) = write_fixture()?;
        let spec = GgufFile::open(&path)?.extract_glm5v_mmproj_spec()?;
        // The tiny projector's output width is the tiny text model's hidden width.
        spec.require_text_compatibility(&text)?;

        // A valid projector whose merger feeds a narrower text model is refused.
        let (mismatch_dir, mismatch_path) = write_bytes(
            "mmproj-narrow.gguf",
            &build_mmproj(&MmprojOverrides {
                projection_dim: Some(vision_shape::PROJECTION_DIM / 2),
                ..MmprojOverrides::default()
            })?
            .1,
        )?;
        let narrow = GgufFile::open(&mismatch_path)?.extract_glm5v_mmproj_spec()?;
        assert_eq!(narrow.text_embedding_dim() as u64, shape::N_EMBD / 2);
        assert!(matches!(
            narrow.require_text_compatibility(&text),
            Err(GgufError::ProjectorTextMismatch { .. })
        ));
        drop(mismatch_dir);
        Ok(())
    }

    #[test]
    fn rejects_a_wrong_projector_type() -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, path) = write_bytes(
            "mmproj.gguf",
            &build_mmproj(&MmprojOverrides {
                projector_type: "qwen2vl",
                ..MmprojOverrides::default()
            })?
            .1,
        )?;
        let err = GgufFile::open(&path)?.extract_glm5v_mmproj_spec();
        assert!(matches!(
            err,
            Err(GgufError::UnsupportedProjectorType(t)) if t == "qwen2vl"
        ));
        Ok(())
    }

    #[test]
    fn rejects_a_missing_tensor() -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, path) = write_bytes(
            "mmproj.gguf",
            &build_mmproj(&MmprojOverrides {
                drop_tensor: Some("v.blk.1.ffn_down.weight"),
                ..MmprojOverrides::default()
            })?
            .1,
        )?;
        let err = GgufFile::open(&path)?.extract_glm5v_mmproj_spec();
        assert!(matches!(
            err,
            Err(GgufError::MissingTensor(name)) if name == "v.blk.1.ffn_down.weight"
        ));
        Ok(())
    }

    #[test]
    fn rejects_a_projection_width_the_tensors_do_not_carry()
    -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, path) = write_bytes(
            "mmproj.gguf",
            &build_mmproj(&MmprojOverrides {
                metadata_projection_dim: Some(vision_shape::PROJECTION_DIM / 2),
                ..MmprojOverrides::default()
            })?
            .1,
        )?;
        let err = GgufFile::open(&path)?.extract_glm5v_mmproj_spec();
        assert!(matches!(
            err,
            Err(GgufError::TensorShapeMismatch { tensor, .. }) if tensor == "mm.patch_merger.weight"
        ));
        Ok(())
    }

    #[test]
    fn rejects_quantized_and_half_tensors() -> Result<(), Box<dyn std::error::Error>> {
        for ggml_type in [GgmlType::Q8_0, GgmlType::F16] {
            let (_dir, path) = write_bytes(
                "mmproj.gguf",
                &build_mmproj(&MmprojOverrides {
                    tensor_type_override: Some(("v.blk.0.ln1.weight", ggml_type)),
                    ..MmprojOverrides::default()
                })?
                .1,
            )?;
            let err = GgufFile::open(&path)?.extract_glm5v_mmproj_spec();
            assert!(
                matches!(
                    err,
                    Err(GgufError::UnsupportedQuantForInference(t)) if t == ggml_type
                ),
                "{ggml_type:?}: {err:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn rejects_a_transposed_tensor_with_the_same_element_count()
    -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, path) = write_bytes(
            "mmproj.gguf",
            &build_mmproj(&MmprojOverrides {
                transposed_tensor: Some("v.blk.0.attn_qkv.weight"),
                ..MmprojOverrides::default()
            })?
            .1,
        )?;
        let err = GgufFile::open(&path)?.extract_glm5v_mmproj_spec();
        assert!(
            matches!(
                &err,
                Err(GgufError::TensorShapeMismatch {
                    tensor,
                    expected,
                    actual,
                }) if tensor == "v.blk.0.attn_qkv.weight"
                    && expected == &vec![64, 192]
                    && actual == &vec![192, 64]
            ),
            "{err:?}"
        );
        Ok(())
    }

    #[test]
    fn refuses_short_image_mean_and_reads_the_first_three_of_a_long_one()
    -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, path) = write_bytes(
            "mmproj.gguf",
            &build_mmproj(&MmprojOverrides {
                image_mean_len: Some(2),
                ..MmprojOverrides::default()
            })?
            .1,
        )?;
        let err = GgufFile::open(&path)?.extract_glm5v_mmproj_spec();
        assert!(
            matches!(err, Err(GgufError::InvalidMetadataValue(_))),
            "{err:?}"
        );

        // Four entries are well-formed: the first three are the channel constants.
        let (_dir, path) = write_bytes(
            "mmproj.gguf",
            &build_mmproj(&MmprojOverrides {
                image_mean_len: Some(4),
                ..MmprojOverrides::default()
            })?
            .1,
        )?;
        let spec = GgufFile::open(&path)?.extract_glm5v_mmproj_spec()?;
        assert_eq!(spec.vision_config().image_mean()[0], 0.481_454_66);
        Ok(())
    }

    #[test]
    fn refuses_a_block_count_over_the_model_layer_cap() -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, path) = write_bytes(
            "mmproj.gguf",
            &build_mmproj(&MmprojOverrides {
                block_count: Some(MAX_MODEL_LAYERS as u64 + 1),
                ..MmprojOverrides::default()
            })?
            .1,
        )?;
        let err = GgufFile::open(&path)?.extract_glm5v_mmproj_spec();
        assert!(
            matches!(
                err,
                Err(GgufError::LimitExceeded { field, actual, limit })
                    if field == "clip.vision.block_count"
                        && actual == MAX_MODEL_LAYERS as u64 + 1
                        && limit == MAX_MODEL_LAYERS as u64
            ),
            "{err:?}"
        );
        // Exactly at the cap passes the layer-count check and fails later, on the first
        // block tensor the tiny fixture does not carry.
        let (_dir, path) = write_bytes(
            "mmproj.gguf",
            &build_mmproj(&MmprojOverrides {
                block_count: Some(MAX_MODEL_LAYERS as u64),
                ..MmprojOverrides::default()
            })?
            .1,
        )?;
        let at_cap = GgufFile::open(&path)?.extract_glm5v_mmproj_spec();
        assert!(
            matches!(&at_cap, Err(GgufError::MissingTensor(name)) if name.starts_with("v.blk.")),
            "{at_cap:?}"
        );
        Ok(())
    }

    #[test]
    fn refuses_activations_other_than_clamped_swiglu() -> Result<(), Box<dyn std::error::Error>> {
        // Explicit `clip.use_gelu = false` alongside `clip.use_silu = true` is valid too.
        let (_dir, valid_path) = write_bytes(
            "mmproj.gguf",
            &build_mmproj(&MmprojOverrides {
                use_silu: Some(true),
                use_gelu: Some(false),
                ..MmprojOverrides::default()
            })?
            .1,
        )?;
        GgufFile::open(&valid_path)?.extract_glm5v_mmproj_spec()?;

        // Missing `clip.use_silu` (quick GELU default) is refused with `MissingMetadata`.
        let (_dir, missing_path) = write_bytes(
            "mmproj.gguf",
            &build_mmproj(&MmprojOverrides {
                use_silu: None,
                use_gelu: None,
                ..MmprojOverrides::default()
            })?
            .1,
        )?;
        let missing_err = GgufFile::open(&missing_path)?.extract_glm5v_mmproj_spec();
        assert!(
            matches!(
                missing_err,
                Err(GgufError::MissingMetadata("clip.use_silu"))
            ),
            "{missing_err:?}"
        );

        // Quick GELU (`use_silu = false`), GEGLU (`use_gelu = true`), and both flags set all
        // select an activation other than the clamped SwiGLU the spec describes.
        for (use_silu, use_gelu, key) in [
            (Some(false), Some(false), "clip.use_silu"),
            (Some(false), None, "clip.use_silu"),
            (Some(false), Some(true), "clip.use_gelu"),
            (None, Some(true), "clip.use_gelu"),
            (Some(true), Some(true), "clip.use_gelu"),
        ] {
            let (_dir, path) = write_bytes(
                "mmproj.gguf",
                &build_mmproj(&MmprojOverrides {
                    use_silu,
                    use_gelu,
                    ..MmprojOverrides::default()
                })?
                .1,
            )?;
            let err = GgufFile::open(&path)?.extract_glm5v_mmproj_spec();
            assert!(
                matches!(err, Err(GgufError::InvalidMetadataValue(k)) if k == key),
                "use_silu={use_silu:?} use_gelu={use_gelu:?}: {err:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn refuses_a_mmproj_split_across_shards() -> Result<(), Box<dyn std::error::Error>> {
        // Two minimal shard files carrying one tensor each: the shard refusal fires before any
        // projector metadata is read.
        let shard_kvs = |no: u32| -> Vec<GgufKv<'_>> {
            vec![
                GgufKv::Str("general.architecture", "clip"),
                GgufKv::U32("split.no", no),
                GgufKv::U32("split.count", 2),
                GgufKv::U32("split.tensors.count", 2),
            ]
        };
        let (tensors, _bytes) = build_mmproj(&MmprojOverrides::default())?;
        let dir = tempfile::tempdir()?;
        for (no, name) in [
            (0u32, "mmproj-00001-of-00002.gguf"),
            (1, "mmproj-00002-of-00002.gguf"),
        ] {
            let tensor = &tensors[no as usize];
            let data = [GgufTensorData {
                name: &tensor.name,
                dims: &tensor.dims,
                ggml_type: tensor.ggml_type,
                payload: &tensor.payload,
            }];
            let mut out = Vec::new();
            write_gguf(&mut out, &shard_kvs(no), &data)?;
            std::fs::File::create(dir.path().join(name))?.write_all(&out)?;
        }
        let err = ShardedGgufFile::open(&dir.path().join("mmproj-00001-of-00002.gguf"))?
            .extract_glm5v_mmproj_spec();
        assert!(
            matches!(
                &err,
                Err(GgufError::LimitExceeded { field, actual, limit })
                    if *field == "split.count" && *actual == 2 && *limit == 1
            ),
            "{err:?}"
        );
        // Opening one shard directly as a single file is refused the same way.
        let single = GgufFile::open(&dir.path().join("mmproj-00001-of-00002.gguf"))?
            .extract_glm5v_mmproj_spec();
        assert!(
            matches!(
                &single,
                Err(GgufError::LimitExceeded { field, actual, limit })
                    if *field == "split.count" && *actual == 2 && *limit == 1
            ),
            "{single:?}"
        );
        Ok(())
    }

    #[test]
    fn byte_digest_is_pinned_to_the_golds() -> Result<(), GgufError> {
        let a = tiny_glm5v_mmproj_gguf()?;
        let b = tiny_glm5v_mmproj_gguf()?;
        assert_eq!(fnv1a64(&a), TINY_MMPROJ_FORK_FNV);
        assert_eq!(fnv1a64(&b), TINY_MMPROJ_FORK_FNV);
        Ok(())
    }

    #[test]
    fn synthetic_rgb_follows_its_formula() {
        let rgb = synthetic_rgb(3, 2);
        assert_eq!(rgb.len(), 18);
        // (x, y) = (2, 1), channel 2: 74 + 101 + 134 + 2 = 311 = 55 mod 256.
        assert_eq!(rgb[(3 + 2) * 3 + 2], 55);
        assert_eq!(&rgb[..3], &[0, 67, 134]);
    }
}
