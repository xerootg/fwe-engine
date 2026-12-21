//! `fwe bench-hc-mix`: times one Qwen4-35B-A3B hyper-connection mix — the host-side
//! per-column RMS norms plus the fused CUDA mix — across column counts, reporting the
//! host/GPU split and an output digest. `--merged` times the merged down_inject variant;
//! which layout production takes depends on whether the checkpoint ships the merged
//! tensor. Production runs the FFN-sublayer mix at k <= MAX_DECODE_COLUMNS through the
//! worker-pool prewake submit hook, so the plain fused wall times slightly overstate
//! small-k decode latency (device times are unaffected).

use std::time::Instant;

use fwe_backend_cuda::{CudaBackend, CudaHcDownInjectHandles, CudaMatrixHandle};
use fwe_core::digest::fork_fnv1a64_f32;
use fwe_core::ggml_quant::QuantType;
use fwe_core::ops::{RmsNormConvention, grouped_rms_norm_with_convention};
use fwe_core::qwen4::Qwen4Config;
use fwe_core::tensor::{ColumnBatch, MAX_BATCH_COLUMNS, MAX_DECODE_COLUMNS};

use crate::bench_support::{XorShift, summarize_ms, synth_q8_0};

const USAGE: &str = "usage: fwe bench-hc-mix [--device 0] [--ks 1,8,16,32] \
                     [--iters 200] [--warmup 40] [--events] [--merged]";

/// Qwen4-35B-A3B hyper-connection geometry, matching the production loader.
const HIDDEN: usize = 2048;
const HC_DIM: usize = 8192;
const HC_COUNT: usize = 4;
const LOW_RANK: usize = 256;

struct Args {
    device: usize,
    ks: Vec<usize>,
    iters: usize,
    warmup: usize,
    events: bool,
    merged: bool,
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
        merged: false,
    };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if flag == "--events" {
            a.events = true;
            i += 1;
            continue;
        }
        if flag == "--merged" {
            a.merged = true;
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

struct HcWeights {
    down_inject: CudaHcDownInjectHandles,
    up: CudaMatrixHandle,
    norm_weight: Vec<f32>,
}

/// Uploads one production-shaped HC sublayer: separate down (hc_dim -> low rank) and inject
/// (hc_dim -> hc_count) projections plus up (low rank -> hc_dim), all Q8_0, with the
/// per-channel norm weight.
fn upload_hc_weights(
    gpu: &mut CudaBackend,
    seed: u32,
    merged: bool,
) -> Result<HcWeights, Box<dyn std::error::Error>> {
    let upload = |gpu: &mut CudaBackend,
                  in_dim: usize,
                  out_dim: usize,
                  seed: u32|
     -> Result<CudaMatrixHandle, Box<dyn std::error::Error>> {
        let raw = synth_q8_0(in_dim, out_dim, seed)?;
        Ok(gpu.upload_matrix(QuantType::Q8_0, &raw, in_dim, out_dim)?)
    };
    let mut fill = XorShift::new(seed ^ 0x77);
    let norm_weight: Vec<f32> = (0..HC_DIM)
        .map(|_| 1.0 + 0.01 * fill.next_activation())
        .collect();
    let down_inject = if merged {
        CudaHcDownInjectHandles::Merged(upload(gpu, HC_DIM, LOW_RANK + HC_COUNT, seed ^ 0x11)?)
    } else {
        CudaHcDownInjectHandles::Separate {
            down: upload(gpu, HC_DIM, LOW_RANK, seed ^ 0x11)?,
            inject: upload(gpu, HC_DIM, HC_COUNT, seed ^ 0x22)?,
        }
    };
    Ok(HcWeights {
        down_inject,
        up: upload(gpu, LOW_RANK, HC_DIM, seed ^ 0x33)?,
        norm_weight,
    })
}

pub fn cmd_bench_hc_mix(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let a = parse_args(args)?;
    let config = Qwen4Config::qwen4_35b_a3b()?;
    let eps = config.rms_norm_eps();
    let hc_count = config.hyper_connection().count();
    // `dev_out` must hold one full-width slot per tile (MAX_DECODE_COLUMNS * per-column
    // span) now that the whole chunk is processed in one pass, matching the model loader's
    // hc_fused_out sizing.
    let mut gpu = CudaBackend::initialize_with_limits(
        a.device,
        1024 * 1024 * 1024,
        MAX_BATCH_COLUMNS * HC_DIM,
        MAX_BATCH_COLUMNS * (HC_DIM + HC_COUNT + HC_DIM + HC_COUNT + LOW_RANK),
    )?;
    println!(
        "bench-hc-mix on {} (Qwen4-35B-A3B HC sublayer: streams {}x{}, down {}x{}, \
         inject {}x{}, up {}x{}, Q8_0, norm convention Effective)",
        gpu.profile().capabilities().name(),
        HC_COUNT,
        HC_DIM,
        HC_DIM,
        LOW_RANK,
        HC_DIM,
        HC_COUNT,
        LOW_RANK,
        HC_DIM,
    );
    let weights = upload_hc_weights(&mut gpu, 0x9e37_79b9, a.merged)?;
    if a.events {
        println!(
            "   k tiles |  ms/norms (host) |  ms/fused (median)   p90 |  ms/dev fused | out digest fnv1a64"
        );
    } else {
        println!("   k tiles |  ms/norms (host) |  ms/fused (median)   p90 | out digest fnv1a64");
    }
    for &k in &a.ks {
        let cols = ColumnBatch::new(k)?;
        let streams_len = k * HC_DIM;
        let mut streams = vec![0.0_f32; streams_len];
        let mut fill = XorShift::new(0x1234_5678 ^ k as u32);
        for v in &mut streams {
            *v = fill.next_activation();
        }
        let mut normed = vec![0.0_f32; streams_len];
        let mut mixed = vec![0.0_f32; k * HIDDEN];
        let mut alpha = vec![0.0_f32; k * HC_COUNT];

        let norm_columns = |normed: &mut [f32]| -> Result<(), Box<dyn std::error::Error>> {
            for col in 0..k {
                grouped_rms_norm_with_convention(
                    &streams[col * HC_DIM..(col + 1) * HC_DIM],
                    hc_count,
                    &weights.norm_weight,
                    RmsNormConvention::Effective,
                    eps,
                    &mut normed[col * HC_DIM..(col + 1) * HC_DIM],
                )?;
            }
            Ok(())
        };
        let fused = |gpu: &mut CudaBackend,
                     normed: &[f32],
                     mixed: &mut [f32],
                     alpha: &mut [f32]|
         -> Result<(), Box<dyn std::error::Error>> {
            gpu.execute_qwen4_hc_mix_fused(
                weights.down_inject,
                weights.up,
                hc_count,
                cols,
                normed,
                mixed,
                alpha,
            )?;
            Ok(())
        };

        for _ in 0..a.warmup {
            norm_columns(&mut normed)?;
            fused(&mut gpu, &normed, &mut mixed, &mut alpha)?;
        }
        let mut norms_ms = Vec::with_capacity(a.iters);
        let mut fused_ms = Vec::with_capacity(a.iters);
        let mut device_ms = Vec::with_capacity(a.iters);
        let ev_start = a.events.then(|| gpu.create_timing_event()).transpose()?;
        let ev_end = a.events.then(|| gpu.create_timing_event()).transpose()?;
        for _ in 0..a.iters {
            let start = Instant::now();
            norm_columns(&mut normed)?;
            let norms_elapsed = start.elapsed().as_secs_f64() * 1000.0;
            norms_ms.push(norms_elapsed);
            if let Some(s) = &ev_start {
                gpu.record_timing_event(s)?;
            }
            let fused_start = Instant::now();
            fused(&mut gpu, &normed, &mut mixed, &mut alpha)?;
            let fused_elapsed = fused_start.elapsed().as_secs_f64() * 1000.0;
            fused_ms.push(fused_elapsed);
            if let Some(e) = &ev_end {
                gpu.record_timing_event(e)?;
            }
            if let (Some(s), Some(e)) = (&ev_start, &ev_end) {
                device_ms.push(gpu.timing_elapsed_ms(s, e)? as f64);
            }
        }
        let digest = fork_fnv1a64_f32(&mixed);
        let (norm_median, _) = summarize_ms(&mut norms_ms);
        let (fused_median, fused_p90) = summarize_ms(&mut fused_ms);
        let tiles = k.div_ceil(MAX_DECODE_COLUMNS);
        if a.events {
            let (dev_median, _) = summarize_ms(&mut device_ms);
            println!(
                "{k:>4} {tiles:>5} | {norm_median:>16.3} | {fused_median:>18.3} {fused_p90:>7.3} | {dev_median:>13.3} | {digest:016x}",
            );
        } else {
            println!(
                "{k:>4} {tiles:>5} | {norm_median:>16.3} | {fused_median:>18.3} {fused_p90:>7.3} | {digest:016x}",
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hc_shapes_match_the_canonical_qwen4_spec() -> Result<(), Box<dyn std::error::Error>> {
        let config = Qwen4Config::qwen4_35b_a3b()?;
        assert_eq!(config.hidden_size(), HIDDEN);
        assert_eq!(config.hyper_connection().count(), HC_COUNT);
        assert_eq!(config.hyper_connection().low_rank(), LOW_RANK);
        assert_eq!(config.hc_dim(), HC_DIM);
        Ok(())
    }

    #[test]
    fn defaults_and_flags_parse_and_validate() -> Result<(), Box<dyn std::error::Error>> {
        let a = parse_args(&[])?;
        assert_eq!(a.ks, vec![1, 8, 16, 32]);
        assert_eq!((a.iters, a.warmup, a.device, a.events), (200, 40, 0, false));
        let a = parse_args(&[
            "--ks".to_owned(),
            "2,16".to_owned(),
            "--iters".to_owned(),
            "5".to_owned(),
            "--warmup".to_owned(),
            "1".to_owned(),
            "--device".to_owned(),
            "1".to_owned(),
            "--events".to_owned(),
            "--merged".to_owned(),
        ])?;
        assert_eq!(a.ks, vec![2, 16]);
        assert_eq!(
            (a.iters, a.warmup, a.device, a.events, a.merged),
            (5, 1, 1, true, true)
        );
        assert!(parse_args(&["--ks".to_owned(), "0".to_owned()]).is_err());
        assert!(parse_args(&["--ks".to_owned(), "33".to_owned()]).is_err());
        assert!(parse_args(&["--iters".to_owned(), "0".to_owned()]).is_err());
        assert!(parse_args(&["--warmup".to_owned(), "0".to_owned()]).is_err());
        assert!(parse_args(&["--ks".to_owned()]).is_err());
        assert!(parse_args(&["--nope".to_owned(), "1".to_owned()]).is_err());
        Ok(())
    }
}
