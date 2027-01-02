//! The `glm5v` vision tower on the CPU backend's worker pool gives the single-threaded
//! reference's bits, on the tiny projector, at any thread count, and `fwe generate` wires
//! `--mmproj` + `--image` end-to-end into `Glm5Runner`.

use std::error::Error;
use std::process::Command;

use fwe_backend_cpu::{CpuBackend, CpuVisionOps};
use fwe_core::glm5_vision::RgbImage;
use fwe_core::glm5_vision_tower::{
    Glm5VisionScratch, SequentialVisionOps, VisionAttnPrecision, encode_glm5_image,
};
use fwe_formats::mmproj::LoadedGlm5Mmproj;
use fwe_glm5_fixture::mmproj::{IMAGE_GOLDS, synthetic_rgb, tiny_glm5v_mmproj_gguf};
use fwe_glm5_fixture::{fnv1a64, tiny_glm5_gguf};

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// Minimal pure-Rust uncompressed PNG encoder for deterministic 24-bit RGB test fixtures.
fn encode_rgb_png(width: u32, height: u32, rgb: &[u8]) -> Result<Vec<u8>, Box<dyn Error>> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or("image dimensions overflow")?;
    if rgb.len() != expected {
        return Err(format!("expected {expected} RGB bytes, got {}", rgb.len()).into());
    }
    let crc32 = |chunk_type: &[u8; 4], data: &[u8]| -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in chunk_type.iter().chain(data.iter()) {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    };
    let push_chunk = |out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]| {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(chunk_type);
        out.extend_from_slice(data);
        out.extend_from_slice(&crc32(chunk_type, data).to_be_bytes());
    };

    let mut raw = Vec::with_capacity((height as usize) * (1 + (width as usize) * 3));
    let row_bytes = (width as usize) * 3;
    for y in 0..height as usize {
        raw.push(0); // filter = None
        raw.extend_from_slice(&rgb[y * row_bytes..(y + 1) * row_bytes]);
    }
    let mut zlib = Vec::with_capacity(raw.len() + 32);
    zlib.extend_from_slice(&[0x78, 0x01]);
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in &raw {
        s1 = (s1 + u32::from(b)) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    let mut offset = 0usize;
    while offset < raw.len() {
        let block_len = (raw.len() - offset).min(65_535);
        let is_final = u8::from(offset + block_len == raw.len());
        zlib.push(is_final);
        let len_u16 = block_len as u16;
        zlib.extend_from_slice(&len_u16.to_le_bytes());
        zlib.extend_from_slice(&(!len_u16).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + block_len]);
        offset += block_len;
    }
    zlib.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &zlib);
    push_chunk(&mut png, b"IEND", &[]);
    Ok(png)
}

fn solid_pattern_rgb(width: u32, height: u32, variant: u8) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
    for y in 0..height {
        for x in 0..width {
            if variant == 0 {
                rgb.push(((x * 9 + y * 3) & 0xFF) as u8);
                rgb.push(((x * 2 + y * 11) & 0xFF) as u8);
                rgb.push(40);
            } else {
                let checker = (((x / 4) + (y / 4)) & 1) as u8;
                let hi = if checker == 0 { 240 } else { 15 };
                let lo = 255 - hi;
                rgb.push(lo);
                rgb.push(hi);
                rgb.push(hi);
            }
        }
    }
    rgb
}

fn parse_logits_chain(stderr: &str) -> Option<String> {
    for line in stderr.lines() {
        if !line.starts_with("LOGITS_FNV_SUMMARY ") {
            continue;
        }
        if let Some(idx) = line.find("chain=") {
            let rest = &line[idx + "chain=".len()..];
            let hex = rest.split_whitespace().next()?;
            return Some(hex.to_owned());
        }
    }
    None
}

fn parse_prompt_token_count(stderr: &str) -> Option<usize> {
    for line in stderr.lines() {
        if let Some(idx) = line.find("prompt_tokens=") {
            let rest = &line[idx + "prompt_tokens=".len()..];
            let num = rest
                .split(|c: char| !c.is_ascii_digit())
                .next()
                .unwrap_or("");
            if let Ok(parsed) = num.parse::<usize>() {
                return Some(parsed);
            }
        }
    }
    None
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

#[test]
fn fwe_generate_mmproj_images_end_to_end_and_cli_validation() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let model_path = dir.path().join("tiny_glm5.gguf");
    let mmproj_path = dir.path().join("tiny_mmproj.gguf");
    let img_a_path = dir.path().join("img_a.png");
    let img_b_path = dir.path().join("img_b.png");

    std::fs::write(&model_path, tiny_glm5_gguf()?)?;
    std::fs::write(&mmproj_path, tiny_glm5v_mmproj_gguf()?)?;
    std::fs::write(
        &img_a_path,
        encode_rgb_png(28, 28, &solid_pattern_rgb(28, 28, 0))?,
    )?;
    std::fs::write(
        &img_b_path,
        encode_rgb_png(28, 28, &solid_pattern_rgb(28, 28, 1))?,
    )?;

    let bin = env!("CARGO_BIN_EXE_fwe");
    let run_cli = |args: &[&str]| -> Result<(bool, String, String), Box<dyn Error>> {
        let output = Command::new(bin).args(args).output()?;
        Ok((
            output.status.success(),
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        ))
    };

    let model_s = model_path.to_str().ok_or("utf8 model path")?;
    let mmproj_s = mmproj_path.to_str().ok_or("utf8 mmproj path")?;
    let img_a_s = img_a_path.to_str().ok_or("utf8 img_a path")?;
    let img_b_s = img_b_path.to_str().ok_or("utf8 img_b path")?;

    // 1. Explicit `<|begin_of_image|><|image|><|end_of_image|>` marker with Image A vs Image B:
    //    same image twice is bit-identical; two distinct 28x28 images produce distinct logits.
    let explicit_prompt = concat!(
        "<|",
        "begin_of_image",
        "|><|",
        "image",
        "|><|",
        "end_of_image",
        "|>hello"
    );
    let (ok_a1, _out_a1, err_a1) = run_cli(&[
        "generate",
        model_s,
        "--mmproj",
        mmproj_s,
        "--image",
        img_a_s,
        "--prompt",
        explicit_prompt,
        "--max-tokens",
        "4",
        "--max-seq-len",
        "128",
        "--threads",
        "2",
        "--ignore-eos",
        "--logits-fnv",
        "--print-ids",
    ])?;
    assert!(ok_a1, "generate image A failed:\n{err_a1}");
    let chain_a1 = parse_logits_chain(&err_a1).ok_or("missing chain_fnv1a64 for A1")?;
    let prompt_n_a1 = parse_prompt_token_count(&err_a1).ok_or("missing prompt_tokens for A1")?;
    assert!(
        prompt_n_a1 >= 18,
        "expected >= 18 expanded tokens, got {prompt_n_a1}"
    );

    let (ok_a2, _out_a2, err_a2) = run_cli(&[
        "generate",
        model_s,
        "--mmproj",
        mmproj_s,
        "--image",
        img_a_s,
        "--image-min-tokens",
        "16",
        "--image-max-tokens",
        "16",
        "--prompt",
        explicit_prompt,
        "--max-tokens",
        "4",
        "--max-seq-len",
        "128",
        "--threads",
        "2",
        "--ignore-eos",
        "--logits-fnv",
    ])?;
    assert!(ok_a2, "generate image A repeat failed:\n{err_a2}");
    let chain_a2 = parse_logits_chain(&err_a2).ok_or("missing chain_fnv1a64 for A2")?;
    assert_eq!(
        chain_a1, chain_a2,
        "same image must produce bit-identical logits"
    );

    let (ok_b, _out_b, err_b) = run_cli(&[
        "generate",
        model_s,
        "--mmproj",
        mmproj_s,
        "--image",
        img_b_s,
        "--prompt",
        explicit_prompt,
        "--max-tokens",
        "4",
        "--max-seq-len",
        "128",
        "--threads",
        "2",
        "--ignore-eos",
        "--logits-fnv",
    ])?;
    assert!(ok_b, "generate image B failed:\n{err_b}");
    let chain_b = parse_logits_chain(&err_b).ok_or("missing chain_fnv1a64 for B")?;
    let prompt_n_b = parse_prompt_token_count(&err_b).ok_or("missing prompt_tokens for B")?;
    assert_eq!(
        prompt_n_a1, prompt_n_b,
        "identical 28x28 dimensions expand to identical token count"
    );
    assert_ne!(
        chain_a1, chain_b,
        "distinct 28x28 images must produce distinct logits"
    );

    // 2. Marker-less `--prompt "hello"` prepends `[<|begin_of_image|>, <|image|>*16, <|end_of_image|>]`
    //    and yields the exact same logits chain as the explicit-marker prompt.
    let (ok_prep, _out_prep, err_prep) = run_cli(&[
        "generate",
        model_s,
        "--mmproj",
        mmproj_s,
        "--image",
        img_a_s,
        "--prompt",
        "hello",
        "--max-tokens",
        "4",
        "--max-seq-len",
        "128",
        "--threads",
        "2",
        "--ignore-eos",
        "--logits-fnv",
    ])?;
    assert!(ok_prep, "marker-less prepend generate failed:\n{err_prep}");
    let chain_prep = parse_logits_chain(&err_prep).ok_or("missing chain_fnv1a64 for prepend")?;
    assert_eq!(
        chain_prep, chain_a1,
        "marker-less prompt prepending must match explicit image wrapper bit-for-bit"
    );

    // 3. Multi-image (`--image A --image B`) with two explicit markers succeeds and expands both.
    let two_img_prompt = concat!(
        "<|",
        "begin_of_image",
        "|><|",
        "image",
        "|><|",
        "end_of_image",
        "|>",
        "<|",
        "begin_of_image",
        "|><|",
        "image",
        "|><|",
        "end_of_image",
        "|>hi"
    );
    let (ok_two, _out_two, err_two) = run_cli(&[
        "generate",
        model_s,
        "--mmproj",
        mmproj_s,
        "--image",
        img_a_s,
        "--image",
        img_b_s,
        "--prompt",
        two_img_prompt,
        "--max-tokens",
        "3",
        "--max-seq-len",
        "128",
        "--threads",
        "2",
        "--ignore-eos",
        "--logits-fnv",
    ])?;
    assert!(ok_two, "two-image generate failed:\n{err_two}");
    let prompt_n_two = parse_prompt_token_count(&err_two).ok_or("missing prompt_tokens for two")?;
    assert!(
        prompt_n_two >= 36,
        "two 28x28 images must expand to at least 36 prompt tokens, got {prompt_n_two}"
    );

    // 4. Error cases: `--image` without `--mmproj`, `--image-min-tokens` without `--mmproj`,
    //    mismatched marker count, and passing mmproj checkpoint as standalone `--model`.
    let (ok_no_mmproj, _, err_no_mmproj) = run_cli(&[
        "generate",
        model_s,
        "--image",
        img_a_s,
        "--prompt",
        "hello",
        "--max-tokens",
        "2",
    ])?;
    assert!(!ok_no_mmproj);
    assert!(
        err_no_mmproj.contains("--image requires --mmproj"),
        "unexpected stderr:\n{err_no_mmproj}"
    );

    let (ok_budget_no_mmproj, _, err_budget_no_mmproj) = run_cli(&[
        "generate",
        model_s,
        "--image-min-tokens",
        "16",
        "--prompt",
        "hello",
        "--max-tokens",
        "2",
    ])?;
    assert!(!ok_budget_no_mmproj);
    assert!(
        err_budget_no_mmproj.contains("require --mmproj"),
        "unexpected stderr:\n{err_budget_no_mmproj}"
    );

    let (ok_mismatch, _, err_mismatch) = run_cli(&[
        "generate",
        model_s,
        "--mmproj",
        mmproj_s,
        "--image",
        img_a_s,
        "--prompt",
        two_img_prompt,
        "--max-tokens",
        "2",
        "--max-seq-len",
        "128",
    ])?;
    assert!(!ok_mismatch);
    assert!(
        err_mismatch.contains("marker") || err_mismatch.contains("placeholder"),
        "expected marker mismatch error, got:\n{err_mismatch}"
    );

    let (ok_mmproj_as_model, _, err_mmproj_as_model) = run_cli(&[
        "generate",
        mmproj_s,
        "--prompt",
        "hello",
        "--max-tokens",
        "2",
    ])?;
    assert!(!ok_mmproj_as_model);
    assert!(
        err_mmproj_as_model
            .contains("pass the text model GGUF to --model and the projector GGUF to --mmproj"),
        "unexpected mmproj-as-model stderr:\n{err_mmproj_as_model}"
    );

    Ok(())
}
