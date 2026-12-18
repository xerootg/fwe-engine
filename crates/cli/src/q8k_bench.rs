//! `fwe bench-q8k`: times Q8_K activation quantization per input width and column count on a
//! one-thread backend (the calling thread alone) against the `--threads` worker pool, and checks
//! the two produce bit-identical blocks.

use std::time::Instant;

use fwe_backend_cpu::{CpuBackend, DEFAULT_CPU_THREADS};
use fwe_core::quant::{Q8KBlock, QK_K};

const USAGE: &str = "usage: fwe bench-q8k [--threads N] [--widths 5120,17408] [--k 1,2] \
                     [--iters N] [--warmup N]";

struct Args {
    threads: usize,
    widths: Vec<usize>,
    ks: Vec<usize>,
    iters: usize,
    warmup: usize,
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

fn parse_args(args: &[String]) -> Result<Args, Box<dyn std::error::Error>> {
    let mut a = Args {
        threads: DEFAULT_CPU_THREADS,
        widths: vec![5120, 17408],
        ks: vec![1, 2],
        iters: 2000,
        warmup: 200,
    };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let value = args
            .get(i + 1)
            .ok_or_else(|| format!("missing value for `{flag}` ({USAGE})"))?;
        match flag {
            "--threads" => a.threads = value.parse()?,
            "--widths" => a.widths = parse_list(value)?,
            "--k" => a.ks = parse_list(value)?,
            "--iters" => a.iters = value.parse()?,
            "--warmup" => a.warmup = value.parse()?,
            other => return Err(format!("unknown flag `{other}` ({USAGE})").into()),
        }
        i += 2;
    }
    if a.iters == 0 || a.widths.is_empty() || a.ks.is_empty() {
        return Err(format!("`--iters`, `--widths` and `--k` must be non-empty ({USAGE})").into());
    }
    if let Some(&w) = a
        .widths
        .iter()
        .find(|&&w| w == 0 || !w.is_multiple_of(QK_K))
    {
        return Err(format!("width {w} is not a positive multiple of {QK_K}").into());
    }
    if a.ks.contains(&0) {
        return Err("`--k` entries must be >= 1".into());
    }
    Ok(a)
}

/// Median and 90th-percentile microseconds of `iters` timed calls after `warmup` untimed ones.
fn time_quantize(
    cpu: &mut CpuBackend,
    input: &[f32],
    width: usize,
    k: usize,
    scratch: &mut [Q8KBlock],
    a: &Args,
) -> Result<(f64, f64), Box<dyn std::error::Error>> {
    let sb = width / QK_K;
    let mut samples = Vec::with_capacity(a.iters);
    for iter in 0..a.warmup + a.iters {
        let t0 = Instant::now();
        cpu.quantize_q8k_columns(input, width, k, sb, scratch)?;
        if iter >= a.warmup {
            samples.push(t0.elapsed().as_nanos() as f64 / 1e3);
        }
    }
    samples.sort_by(f64::total_cmp);
    Ok((samples[samples.len() / 2], samples[samples.len() * 9 / 10]))
}

pub(crate) fn cmd_bench_q8k(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let a = parse_args(args)?;
    let mut serial = CpuBackend::host_ddr5_profile_with_threads(1, 1)?;
    let mut pooled = CpuBackend::host_ddr5_profile_with_threads(1, a.threads)?;
    let max_len = a
        .widths
        .iter()
        .max()
        .copied()
        .unwrap_or(QK_K)
        .checked_mul(a.ks.iter().max().copied().unwrap_or(1))
        .ok_or("--widths x --k overflows")?;
    let input: Vec<f32> = (0..max_len)
        .map(|i| (((i.wrapping_mul(2_654_435_761)) % 20_011) as f32 - 10_005.0) * 1.0e-3)
        .collect();
    let mut want = vec![Q8KBlock::zero(); max_len / QK_K];
    let mut got = vec![Q8KBlock::zero(); max_len / QK_K];
    println!(
        "bench-q8k: serial = calling thread alone, pooled = {} threads, {} iters (+{} warmup)",
        pooled.num_threads(),
        a.iters,
        a.warmup
    );
    println!("width,k,blocks,serial_p50_us,serial_p90_us,pooled_p50_us,pooled_p90_us,speedup_p50");
    for &width in &a.widths {
        for &k in &a.ks {
            let x = &input[..k * width];
            let (s50, s90) = time_quantize(&mut serial, x, width, k, &mut want, &a)?;
            let (p50, p90) = time_quantize(&mut pooled, x, width, k, &mut got, &a)?;
            let n = k * width / QK_K;
            if want[..n] != got[..n] {
                return Err(
                    format!("pooled blocks differ from serial at width {width} k {k}").into(),
                );
            }
            println!(
                "{width},{k},{n},{s50:.2},{s90:.2},{p50:.2},{p90:.2},{:.2}",
                s50 / p50
            );
        }
    }
    Ok(())
}
