//! The vision tower on the tiny `glm5v` projector against the fork's `mtmd` embeddings.

use std::error::Error;

use fwe_core::glm5_vision::RgbImage;
use fwe_core::glm5_vision_tower::{
    Glm5VisionScratch, SequentialVisionOps, VisionAttnPrecision, encode_glm5_image,
};
use fwe_formats::gguf::GgufFile;
use fwe_formats::mmproj::LoadedGlm5Mmproj;
use fwe_glm5_fixture::mmproj::{IMAGE_GOLDS, synthetic_rgb, tiny_glm5v_mmproj_gguf};
use fwe_glm5_fixture::{fnv1a64, tiny_glm5_gguf};

type TestResult = Result<(), Box<dyn Error>>;

fn load_mmproj() -> Result<LoadedGlm5Mmproj, Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("mmproj.gguf");
    std::fs::write(&path, tiny_glm5v_mmproj_gguf()?)?;
    Ok(LoadedGlm5Mmproj::open(&path)?)
}

fn le_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn tiny_projector_matches_the_fork_embeddings_bit_for_bit() -> TestResult {
    let mmproj = load_mmproj()?;
    let weights = mmproj.tower_weights();
    let mut ops = SequentialVisionOps::new();
    let mut scratch = Glm5VisionScratch::new();
    for gold in IMAGE_GOLDS {
        let img = RgbImage::new(
            gold.width,
            gold.height,
            synthetic_rgb(gold.width, gold.height),
        )?;
        let out = encode_glm5_image(
            &weights,
            &img,
            VisionAttnPrecision::F16Kv,
            &mut ops,
            &mut scratch,
        )?;
        let hidden = mmproj.vision_config().projection_dim() as usize;
        assert_eq!(out.len(), gold.tokens * hidden, "{gold:?}");
        assert_eq!(fnv1a64(&le_bytes(&out)), gold.fnv, "{gold:?}");
        // F32 keys and values are not what the fork's projector runs.
        let wide = encode_glm5_image(
            &weights,
            &img,
            VisionAttnPrecision::F32,
            &mut ops,
            &mut scratch,
        )?;
        assert_ne!(fnv1a64(&le_bytes(&wide)), gold.fnv, "{gold:?}");
    }
    Ok(())
}

#[test]
fn tiny_projector_pairs_with_the_tiny_text_model() -> TestResult {
    let mmproj = load_mmproj()?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("tiny.gguf");
    std::fs::write(&path, tiny_glm5_gguf()?)?;
    let text = GgufFile::open(&path)?.extract_glm5_config()?;
    mmproj.require_text_compatibility(&text)?;
    assert_eq!(
        mmproj.vision_config().projection_dim() as usize,
        text.hidden()
    );
    assert_eq!(mmproj.spec().vision_config(), mmproj.vision_config());
    assert_eq!(
        mmproj.tower_weights().config(),
        mmproj.vision_config(),
        "the tower is validated against the file's own configuration"
    );
    Ok(())
}
