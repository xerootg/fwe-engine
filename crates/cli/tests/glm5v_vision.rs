//! The `glm5v` vision tower on the CPU backend's worker pool gives the single-threaded
//! reference's bits, on the tiny projector, at any thread count.

use std::error::Error;

use fwe_backend_cpu::{CpuBackend, CpuVisionOps};
use fwe_core::glm5_vision::RgbImage;
use fwe_core::glm5_vision_tower::{
    Glm5VisionScratch, SequentialVisionOps, VisionAttnPrecision, encode_glm5_image,
};
use fwe_formats::mmproj::LoadedGlm5Mmproj;
use fwe_glm5_fixture::fnv1a64;
use fwe_glm5_fixture::mmproj::{IMAGE_GOLDS, synthetic_rgb, tiny_glm5v_mmproj_gguf};

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn cpu_vision_ops_match_sequential_bits_on_the_tiny_projector() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("mmproj.gguf");
    std::fs::write(&path, tiny_glm5v_mmproj_gguf()?)?;
    let mmproj = LoadedGlm5Mmproj::open(&path)?;
    let weights = mmproj.tower_weights();
    for gold in IMAGE_GOLDS {
        let img = RgbImage::new(
            gold.width,
            gold.height,
            synthetic_rgb(gold.width, gold.height),
        )?;
        for precision in [VisionAttnPrecision::F16Kv, VisionAttnPrecision::F32] {
            let want = encode_glm5_image(
                &weights,
                &img,
                precision,
                &mut SequentialVisionOps::new(),
                &mut Glm5VisionScratch::new(),
            )?;
            for threads in [1, 4] {
                let mut backend = CpuBackend::host_ddr5_profile_with_threads(64, threads)?;
                let got = encode_glm5_image(
                    &weights,
                    &img,
                    precision,
                    &mut CpuVisionOps::new(&mut backend),
                    &mut Glm5VisionScratch::new(),
                )?;
                assert_eq!(
                    bits(&got),
                    bits(&want),
                    "{gold:?} {precision:?} {threads} threads"
                );
            }
            if precision == VisionAttnPrecision::F16Kv {
                let bytes: Vec<u8> = want.iter().flat_map(|v| v.to_le_bytes()).collect();
                assert_eq!(fnv1a64(&bytes), gold.fnv, "{gold:?}");
            }
        }
    }
    Ok(())
}
