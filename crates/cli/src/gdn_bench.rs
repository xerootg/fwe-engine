//! `fwe bench-gdn-mixer`: times the fused CUDA GDN mixer on real Qwen4-35B-A3B layer shapes
//! across column counts, so per-call and per-tile cost plus an output digest are measurable
//! without a full-model run.

use std::time::Instant;

use fwe_backend_cuda::{
    CudaBackend, CudaGdnBetaAlphaHandles, CudaGdnLayerHandle, CudaGdnQkvHandles,
    CudaGeneralLinearMixerHandles, CudaMatrixHandle,
};
use fwe_core::config::LinearAttentionSpec;
use fwe_core::digest::fork_fnv1a64_f32;
use fwe_core::gdn::{GdnDecayConvention, GdnHeadMapping};
use fwe_core::ggml_quant::QuantType;
use fwe_core::ops::GdnOutputGateAct;
use fwe_core::qwen4::Qwen4Config;
use fwe_core::tensor::{ColumnBatch, MAX_BATCH_COLUMNS, MAX_DECODE_COLUMNS};

const USAGE: &str = "usage: fwe bench-gdn-mixer [--device 0] [--ks 1,8,16,32] \
                     [--iters 200] [--warmup 40]";

/// Qwen4-35B-A3B GDN geometry and weight shapes, matching the production loader.
const HIDDEN: usize = 2048;
const CONV_KERNEL_DIM: usize = 4;
const NUM_KEY_HEADS: usize = 16;
const KEY_HEAD_DIM: usize = 128;
const NUM_VALUE_HEADS: usize = 32;
const VALUE_HEAD_DIM: usize = 128;

struct Args {
    device: usize,
    ks: Vec<usize>,
    iters: usize,
    warmup: usize,
    events: bool,
}

fn parse_list(v: &str) -> Result<Vec<usize>, String> {
    v.split(',')
        .map(|s| {
            s.trim()
                .parse::<usize>()
                .map_err(|_| format!("bad list item `{s}`"))
        })
        .collect()
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut a = Args {
        device: 0,
        ks: vec![1, 8, 16, 32],
        iters: 200,
        warmup: 40,
        events: false,
    };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if flag == "--events" {
            a.events = true;
            i += 1;
            continue;
        }
        let value = args
            .get(i + 1)
            .ok_or_else(|| format!("missing value for `{flag}` ({USAGE})"))?;
        match flag {
            "--device" => a.device = value.parse().map_err(|_| format!("bad `{flag}`"))?,
            "--ks" => a.ks = parse_list(value)?,
            "--iters" => a.iters = value.parse().map_err(|_| format!("bad `{flag}`"))?,
            "--warmup" => a.warmup = value.parse().map_err(|_| format!("bad `{flag}`"))?,
            other => return Err(format!("unknown flag `{other}` ({USAGE})")),
        }
        i += 2;
    }
    if a.iters == 0 || a.warmup == 0 || a.ks.is_empty() {
        return Err(format!(
            "`--iters` and `--warmup` must be non-zero and `--ks` non-empty ({USAGE})"
        ));
    }
    if let Some(&k) = a.ks.iter().find(|&&k| k == 0 || k > MAX_BATCH_COLUMNS) {
        return Err(format!(
            "column count {k} is outside 1..={MAX_BATCH_COLUMNS} ({USAGE})"
        ));
    }
    Ok(a)
}

/// Deterministic xorshift32 source for synthetic weight payloads and activations.
struct XorShift(u32);

impl XorShift {
    fn step(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    fn next_byte(&mut self) -> u8 {
        (self.step() & 0xff) as u8
    }

    fn next_activation(&mut self) -> f32 {
        ((self.step() & 0xffff) as f32 / 32768.0 - 1.0) * 0.01
    }
}

/// Builds raw Q8_0 payload bytes for one matrix: xorshift quantized bytes with a valid f16
/// scale of 0.5 in every 32-element block.
fn synth_q8_0(
    in_dim: usize,
    out_dim: usize,
    seed: u32,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let row_bytes = QuantType::Q8_0
        .row_bytes(in_dim)
        .map_err(|e| format!("q8_0 row_bytes({in_dim}): {e:?}"))?;
    let block_bytes = QuantType::Q8_0.block_bytes();
    let mut raw = vec![0u8; out_dim * row_bytes];
    let mut fill = XorShift(seed);
    for row in raw.chunks_exact_mut(row_bytes) {
        for block in row.chunks_exact_mut(block_bytes) {
            for b in &mut block[2..] {
                *b = fill.next_byte();
            }
            block[0..2].copy_from_slice(&0x2c00u16.to_le_bytes());
        }
    }
    Ok(raw)
}

struct LayerWeights {
    qkv: CudaMatrixHandle,
    z: CudaMatrixHandle,
    alpha: CudaMatrixHandle,
    beta: CudaMatrixHandle,
    out: CudaMatrixHandle,
    gdn: CudaGdnLayerHandle,
}

/// Uploads one production-shaped Qwen4 GDN layer: separate `qkv`/gate and `beta`/`alpha`
/// projections in Q8_0, all from deterministic synthetic payloads.
fn upload_layer(
    gpu: &mut CudaBackend,
    seed: u32,
) -> Result<LayerWeights, Box<dyn std::error::Error>> {
    let key_dim = NUM_KEY_HEADS * KEY_HEAD_DIM;
    let val_dim = NUM_VALUE_HEADS * VALUE_HEAD_DIM;
    let conv_dim = key_dim * 2 + val_dim;
    let spec = LinearAttentionSpec::new(
        CONV_KERNEL_DIM,
        NUM_KEY_HEADS,
        KEY_HEAD_DIM,
        NUM_VALUE_HEADS,
        VALUE_HEAD_DIM,
    )?;
    let mut fill = XorShift(seed ^ 0x66);
    let conv_weight: Vec<f32> = (0..conv_dim * CONV_KERNEL_DIM)
        .map(|_| 0.25_f32 + 0.01 * fill.next_activation())
        .collect();
    let a_param: Vec<f32> = (0..NUM_VALUE_HEADS).map(|_| -0.5_f32).collect();
    let dt_bias: Vec<f32> = (0..NUM_VALUE_HEADS).map(|_| 0.1_f32).collect();
    let norm_weight = vec![1.0_f32; VALUE_HEAD_DIM];
    let gdn = gpu.alloc_gdn_layer(spec, &conv_weight, &a_param, &dt_bias, &norm_weight, true)?;
    let upload = |gpu: &mut CudaBackend,
                  in_dim: usize,
                  out_dim: usize,
                  seed: u32|
     -> Result<CudaMatrixHandle, Box<dyn std::error::Error>> {
        let raw = synth_q8_0(in_dim, out_dim, seed)?;
        Ok(gpu.upload_matrix(QuantType::Q8_0, &raw, in_dim, out_dim)?)
    };
    Ok(LayerWeights {
        qkv: upload(gpu, HIDDEN, conv_dim, seed ^ 0x11)?,
        z: upload(gpu, HIDDEN, val_dim, seed ^ 0x22)?,
        alpha: upload(gpu, HIDDEN, NUM_VALUE_HEADS, seed ^ 0x33)?,
        beta: upload(gpu, HIDDEN, NUM_VALUE_HEADS, seed ^ 0x44)?,
        out: upload(gpu, val_dim, HIDDEN, seed ^ 0x55)?,
        gdn,
    })
}

/// Median and 90th-percentile milliseconds of the non-empty timed calls.
fn summarize_ms(samples_ms: &mut [f64]) -> (f64, f64) {
    assert!(!samples_ms.is_empty());
    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let median = samples_ms[samples_ms.len() / 2];
    let p90 = samples_ms[samples_ms.len() * 9 / 10];
    (median, p90)
}

pub fn cmd_bench_gdn_mixer(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let a = parse_args(args)?;
    let eps = Qwen4Config::qwen4_35b_a3b()?.rms_norm_eps();
    let mut gpu = CudaBackend::initialize_with_limits(
        a.device,
        1024 * 1024 * 1024,
        NUM_VALUE_HEADS * VALUE_HEAD_DIM,
        (NUM_KEY_HEADS * KEY_HEAD_DIM) * 2 + NUM_VALUE_HEADS * VALUE_HEAD_DIM,
    )?;
    println!(
        "bench-gdn-mixer on {} (Qwen4-35B-A3B GDN layer: qkv {}x{}, gate {}x{}, \
         alpha/beta {}x{}, out {}x{}, Q8_0, Sigmoid gate, NegExpA, Cyclic heads)",
        gpu.profile().capabilities().name(),
        HIDDEN,
        (NUM_KEY_HEADS * KEY_HEAD_DIM) * 2 + NUM_VALUE_HEADS * VALUE_HEAD_DIM,
        HIDDEN,
        NUM_VALUE_HEADS * VALUE_HEAD_DIM,
        HIDDEN,
        NUM_VALUE_HEADS,
        NUM_VALUE_HEADS * VALUE_HEAD_DIM,
        HIDDEN,
    );
    let layer = upload_layer(&mut gpu, 0x9e37_79b9)?;
    if a.events {
        println!(
            "   k tiles |   ms/call (median)   p90 | ms/dev (median)   p90 |  ms/tile* | out digest fnv1a64"
        );
        println!(
            "          |                                 | (*device time per tile) |           |"
        );
    } else {
        println!("   k tiles |   ms/call (median)   p90 |  ms/tile | out digest fnv1a64");
    }
    for &k in &a.ks {
        let cols = ColumnBatch::new(k)?;
        let elems = k * HIDDEN;
        let mut acts = vec![0.0_f32; elems];
        let mut fill = XorShift(0x1234_5678 ^ k as u32);
        for v in &mut acts {
            *v = fill.next_activation();
        }
        let mut out = vec![0.0_f32; elems];
        let mut sample = |gpu: &mut CudaBackend| -> Result<(), Box<dyn std::error::Error>> {
            gpu.execute_gdn_mixer_fused_with_gate(
                CudaGeneralLinearMixerHandles {
                    qkv_z: CudaGdnQkvHandles::Separate {
                        qkv: layer.qkv,
                        z: layer.z,
                    },
                    beta_alpha: CudaGdnBetaAlphaHandles::Separate {
                        alpha: layer.alpha,
                        beta: layer.beta,
                    },
                    out: layer.out,
                    gdn: layer.gdn,
                },
                cols,
                &acts,
                GdnDecayConvention::NegExpA,
                GdnHeadMapping::Cyclic,
                GdnOutputGateAct::Sigmoid,
                eps,
                None,
                &mut out,
            )?;
            Ok(())
        };
        for _ in 0..a.warmup {
            sample(&mut gpu)?;
        }
        gpu.gdn_layer_reset(layer.gdn)?;
        let mut timings = Vec::with_capacity(a.iters);
        let mut device_timings = Vec::with_capacity(a.iters);
        let ev_start = a.events.then(|| gpu.create_timing_event()).transpose()?;
        let ev_end = a.events.then(|| gpu.create_timing_event()).transpose()?;
        for _ in 0..a.iters {
            let start = Instant::now();
            if let Some(s) = &ev_start {
                gpu.record_timing_event(s)?;
            }
            sample(&mut gpu)?;
            if let Some(e) = &ev_end {
                gpu.record_timing_event(e)?;
            }
            timings.push(start.elapsed().as_secs_f64() * 1000.0);
            if let (Some(s), Some(e)) = (&ev_start, &ev_end) {
                device_timings.push(gpu.timing_elapsed_ms(s, e)? as f64);
            }
        }
        // The digest covers the timed calls on one freshly reset state, so it is
        // comparable only across identical `--ks`/`--iters`/`--warmup` flags.
        let digest = fork_fnv1a64_f32(&out);
        let (median, p90) = summarize_ms(&mut timings);
        let tiles = k.div_ceil(MAX_DECODE_COLUMNS);
        if a.events {
            let (dev_median, dev_p90) = summarize_ms(&mut device_timings);
            println!(
                "{k:>4} {tiles:>5} | {median:>10.3} {p90:>8.3} | {dev_median:>10.3} {dev_p90:>8.3} | {tile_ms:>8.3} | {digest:016x}",
                tile_ms = dev_median / tiles as f64,
            );
        } else {
            println!(
                "{k:>4} {tiles:>5} | {median:>10.3} {p90:>8.3} | {tile_ms:>8.3} | {digest:016x}",
                tile_ms = median / tiles as f64,
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_shapes_match_the_canonical_qwen4_spec() -> Result<(), Box<dyn std::error::Error>> {
        let config = Qwen4Config::qwen4_35b_a3b()?;
        assert_eq!(config.hidden_size(), HIDDEN);
        assert!(config.rms_norm_eps().is_finite() && config.rms_norm_eps() > 0.0);
        let lin = config.linear_attention();
        assert_eq!(lin.conv_kernel_dim(), CONV_KERNEL_DIM);
        assert_eq!(lin.num_key_heads(), NUM_KEY_HEADS);
        assert_eq!(lin.key_head_dim(), KEY_HEAD_DIM);
        assert_eq!(lin.num_value_heads(), NUM_VALUE_HEADS);
        assert_eq!(lin.value_head_dim(), VALUE_HEAD_DIM);
        assert_eq!(
            lin.num_key_heads() * lin.key_head_dim() * 2
                + lin.num_value_heads() * lin.value_head_dim(),
            (NUM_KEY_HEADS * KEY_HEAD_DIM) * 2 + NUM_VALUE_HEADS * VALUE_HEAD_DIM
        );
        assert_eq!(
            lin.num_value_heads() * lin.value_head_dim(),
            NUM_VALUE_HEADS * VALUE_HEAD_DIM
        );
        Ok(())
    }

    #[test]
    fn defaults_and_flags_parse_and_validate() -> Result<(), Box<dyn std::error::Error>> {
        let a = parse_args(&[])?;
        assert_eq!(a.ks, vec![1, 8, 16, 32]);
        assert_eq!((a.iters, a.warmup, a.device), (200, 40, 0));
        let a = parse_args(&[
            "--ks".to_owned(),
            "2,16".to_owned(),
            "--iters".to_owned(),
            "5".to_owned(),
            "--warmup".to_owned(),
            "1".to_owned(),
            "--device".to_owned(),
            "1".to_owned(),
        ])?;
        assert_eq!(a.ks, vec![2, 16]);
        assert_eq!((a.iters, a.warmup, a.device), (5, 1, 1));
        assert!(parse_args(&["--ks".to_owned(), "0".to_owned()]).is_err());
        assert!(parse_args(&["--ks".to_owned(), "33".to_owned()]).is_err());
        assert!(parse_args(&["--iters".to_owned(), "0".to_owned()]).is_err());
        assert!(parse_args(&["--warmup".to_owned(), "0".to_owned()]).is_err());
        assert!(parse_args(&["--nope".to_owned(), "1".to_owned()]).is_err());
        assert!(parse_args(&["--ks".to_owned()]).is_err());
        Ok(())
    }

    #[test]
    fn q8_0_payloads_have_block_scales_and_fixed_length() -> Result<(), Box<dyn std::error::Error>>
    {
        let raw = synth_q8_0(64, 3, 7)?;
        let row_bytes = QuantType::Q8_0
            .row_bytes(64)
            .map_err(|e| format!("q8_0 row_bytes(64): {e:?}"))?;
        let block_bytes = QuantType::Q8_0.block_bytes();
        assert_eq!(raw.len(), 3 * row_bytes);
        for row in raw.chunks_exact(row_bytes) {
            for block in row.chunks_exact(block_bytes) {
                assert_eq!(&block[0..2], &0x2c00u16.to_le_bytes());
            }
        }
        assert_eq!(synth_q8_0(64, 3, 7)?, synth_q8_0(64, 3, 7)?);
        assert_ne!(synth_q8_0(64, 3, 7)?, synth_q8_0(64, 3, 8)?);
        Ok(())
    }

    #[test]
    fn digest_tracks_output_bits() {
        let a = [0.5_f32, -1.25, 3.0];
        let b = [0.5_f32, -1.25, 3.5];
        assert_eq!(fork_fnv1a64_f32(&a), fork_fnv1a64_f32(&a));
        assert_ne!(fork_fnv1a64_f32(&a), fork_fnv1a64_f32(&b));
    }

    #[test]
    fn percentiles_pick_median_and_p90_of_sorted_samples() {
        let mut samples = vec![3.0, 1.0, 2.0, 5.0, 4.0];
        let (median, p90) = summarize_ms(&mut samples);
        assert_eq!((median, p90), (3.0, 5.0));
    }
}
