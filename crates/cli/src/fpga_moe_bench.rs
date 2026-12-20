//! `fwe bench-fpga-moe`: one Qwen4-35B-A3B routed-expert layer's gate+up+SwiGLU, all rows on
//! the CPU against the CPU+FPGA row split ([`MoeFpgaSplit`], the model's own code), per share
//! and column count. Every split result is checked bit for bit against the CPU-only result, so
//! a run on hardware is also the split's exactness check.
//!
//! Shapes: hidden 2048 (`NB = 8`), 256 experts, top-8, expert intermediate 512, separate gate
//! and up tensors (synthetic IQ4_XS, fixed seed). Column `c` of a `k`-column call routes to
//! eight consecutive experts of a pool of `U` (the pool moves through all 256 experts across
//! iterations, and each timed pass uses its own pool, so weights stream from DRAM as in
//! decode). Reported per (share, k): CPU-only time, split time, the calling thread's wait in
//! finish, the FPGA batch alone (CPU idle), and the CPU rows alone.

use std::time::Instant;

use fwe_backend_cpu::{CpuBackend, DEFAULT_CPU_THREADS, MoeExpertMatrix};
use fwe_backend_fpga::{FpgaBackend, FpgaBoardProfile, KCOLUMN_ENGINE_K_MAX};
use fwe_core::quant::{Iq4XsBlock, Q8KBlock, QK_K};

use crate::fpga_call_bench::{Rng, parse_list};
use crate::qwen4_fpga::{ExpertRows, MoeFpgaPlacement, MoeFpgaSplit, moe_fpga_rows};

const USAGE: &str = "usage: fwe bench-fpga-moe [--dev /dev/xdma0 | --sim] [--threads N] [--fpga-cpu N] \
                     [--shares 0.06,0.11,0.18] [--k 1,2,4] [--unique N] [--iters N] [--warmup N]";

const HIDDEN: usize = 2048;
const FF: usize = 512;
const EXPERTS: usize = 256;
const TOP_K: usize = 8;

struct Args {
    dev: Option<String>,
    threads: usize,
    fpga_cpu: Option<usize>,
    shares: Vec<f64>,
    ks: Vec<usize>,
    /// Unique experts per call; `None` = 8 + 5 per extra column (13 at K=2).
    unique: Option<usize>,
    iters: usize,
    warmup: usize,
}

fn parse_args(args: &[String]) -> Result<Args, Box<dyn std::error::Error>> {
    let mut a = Args {
        dev: Some("/dev/xdma0".to_owned()),
        threads: DEFAULT_CPU_THREADS,
        fpga_cpu: None,
        shares: vec![0.06, 0.08, 0.11, 0.14, 0.18],
        ks: vec![1, 2, 4],
        unique: None,
        iters: 200,
        warmup: 20,
    };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if flag == "--sim" {
            a.dev = None;
            i += 1;
            continue;
        }
        let value = args
            .get(i + 1)
            .ok_or_else(|| format!("missing value for `{flag}` ({USAGE})"))?;
        match flag {
            "--dev" => a.dev = Some(value.clone()),
            "--threads" => a.threads = value.parse()?,
            "--fpga-cpu" => a.fpga_cpu = Some(value.parse()?),
            "--shares" => a.shares = parse_list(value)?,
            "--k" => a.ks = parse_list(value)?,
            "--unique" => a.unique = Some(value.parse()?),
            "--iters" => a.iters = value.parse()?,
            "--warmup" => a.warmup = value.parse()?,
            other => return Err(format!("unknown flag `{other}` ({USAGE})").into()),
        }
        i += 2;
    }
    if a.threads == 0 || a.iters == 0 {
        return Err("`--threads` and `--iters` must be >= 1".into());
    }
    if a.ks.iter().any(|&k| k == 0 || k > KCOLUMN_ENGINE_K_MAX) {
        return Err(format!("`--k` entries must be in 1..={KCOLUMN_ENGINE_K_MAX}").into());
    }
    Ok(a)
}

/// Unique experts of a `k`-column call: `unique` if given (clamped to `8..=8k`), else 8 plus
/// 5 per extra column.
fn unique_for(k: usize, unique: Option<usize>) -> usize {
    unique
        .unwrap_or(TOP_K + 5 * (k - 1))
        .clamp(TOP_K, TOP_K * k)
}

/// Routing and its expert groups for one call.
struct Routing {
    unique: Vec<usize>,
    offsets: Vec<usize>,
    slots: Vec<usize>,
    /// Token column of each CSR slot (`slot / TOP_K`), the gate/up activation map.
    cols: Vec<u32>,
}

impl Routing {
    /// Column `c` takes experts `pool[s_c..s_c + 8]` with `s_c` spread over `0..=u - 8`, so
    /// the union is the whole pool of `u` experts starting at `base`.
    fn new(k: usize, u: usize, base: usize) -> Self {
        let mut indices = Vec::with_capacity(k * TOP_K);
        for c in 0..k {
            let start = if k == 1 {
                0
            } else {
                (c * (u - TOP_K) + (k - 1) / 2) / (k - 1)
            };
            indices.extend((start..start + TOP_K).map(|j| (base + j) % EXPERTS));
        }
        let mut unique: Vec<usize> = Vec::with_capacity(u);
        let mut offsets = vec![0usize];
        let mut slots = Vec::with_capacity(indices.len());
        let mut cols = Vec::with_capacity(indices.len());
        for j in 0..u {
            let exp = (base + j) % EXPERTS;
            slots.extend(
                indices
                    .iter()
                    .enumerate()
                    .filter(|&(_, &e)| e == exp)
                    .map(|(s, _)| s),
            );
            cols.extend(
                indices
                    .iter()
                    .enumerate()
                    .filter(|&(_, &e)| e == exp)
                    .map(|(s, _)| (s / TOP_K) as u32),
            );
            unique.push(exp);
            offsets.push(slots.len());
        }
        Self {
            unique,
            offsets,
            slots,
            cols,
        }
    }
}

fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

#[derive(Default)]
struct Samples {
    cpu: Vec<f64>,
    split: Vec<f64>,
    wait: Vec<f64>,
    fpga: Vec<f64>,
    cpu_rows: Vec<f64>,
}

pub fn cmd_bench_fpga_moe(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let a = parse_args(args)?;
    let sb = HIDDEN / QK_K;
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let gate: Vec<Iq4XsBlock> = rng.iq4_xs_blocks(EXPERTS * FF * sb);
    let up: Vec<Iq4XsBlock> = rng.iq4_xs_blocks(EXPERTS * FF * sb);
    let gate_m = MoeExpertMatrix::Iq4Xs {
        blocks: &gate,
        sb_per_row: sb,
    };
    let up_m = MoeExpertMatrix::Iq4Xs {
        blocks: &up,
        sb_per_row: sb,
    };
    let mut cpu = CpuBackend::host_ddr5_profile_with_threads(FF, a.threads)?;
    let k_max = a.ks.iter().copied().max().unwrap_or(1);
    let mut x = vec![0.0_f32; k_max * HIDDEN];

    println!(
        "bench-fpga-moe: {} transport, {} CPU threads, {EXPERTS} experts x {FF} rows x NB {sb}, top-{TOP_K}, {} iters ({} warmup)",
        if a.dev.is_some() { "XDMA" } else { "simulated" },
        a.threads,
        a.iters,
        a.warmup
    );
    println!(
        "{:>5} {:>4} {:>2} {:>3} {:>9} {:>9} {:>9} {:>9} {:>9} {:>8} {:>6}",
        "share",
        "rows",
        "k",
        "U",
        "cpu us",
        "split us",
        "wait us",
        "fpga us",
        "cpurow us",
        "saving",
        "bits"
    );
    for &share in &a.shares {
        let rows = moe_fpga_rows(FF, share);
        let profile = FpgaBoardProfile::kintex_ku5p(false)?;
        let max_rows = (2 * rows).max(4);
        let dev = match &a.dev {
            Some(d) => FpgaBackend::open_xdma_with_cpu(d, profile, max_rows, a.fpga_cpu)?,
            None => FpgaBackend::new_simulated_async(
                profile,
                max_rows,
                KCOLUMN_ENGINE_K_MAX,
                a.fpga_cpu,
            )?,
        };
        let mut split = MoeFpgaSplit::new(dev, share, FF, 1, k_max, TOP_K * k_max)?;
        let placed = split.place_layer(
            0,
            EXPERTS,
            ExpertRows {
                blocks: &gate,
                sb_per_row: sb,
                expert_rows: FF,
                row_offset: 0,
            },
            ExpertRows {
                blocks: &up,
                sb_per_row: sb,
                expert_rows: FF,
                row_offset: 0,
            },
        )?;
        if placed != MoeFpgaPlacement::Placed {
            return Err(format!("share {share}: one layer does not fit in card DDR4").into());
        }
        for &k in &a.ks {
            let u = unique_for(k, a.unique);
            let total_slots = k * TOP_K;
            let mut want = vec![0.0_f32; total_slots * FF];
            let mut got = vec![0.0_f32; total_slots * FF];
            let mut s = Samples::default();
            let mut exact = true;
            for iter in 0..a.warmup + a.iters {
                // Four disjoint expert pools per iteration (split, CPU-only, FPGA alone, CPU
                // rows alone), so no timed pass reads weights an earlier pass left in cache.
                let pool = |p: usize| Routing::new(k, u, ((4 * iter + p) * u) % EXPERTS);
                let (r_split, r_cpu, r_fpga, r_rows) = (pool(0), pool(1), pool(2), pool(3));
                rng.fill(&mut x[..k * HIDDEN]);
                let x_q8k = x[..k * HIDDEN]
                    .as_chunks::<{ QK_K }>()
                    .0
                    .iter()
                    .map(|c| Q8KBlock::quantize(c))
                    .collect::<Result<Vec<_>, _>>()?;
                let run_cpu = |cpu: &mut CpuBackend,
                               r: &Routing,
                               first_row: usize,
                               out: &mut [f32]|
                 -> Result<(), Box<dyn std::error::Error>> {
                    cpu.execute_moe_batch_gate_up_swiglu(
                        gate_m,
                        FF,
                        0,
                        up_m,
                        FF,
                        0,
                        HIDDEN,
                        FF,
                        first_row,
                        EXPERTS,
                        k,
                        TOP_K,
                        &r.unique,
                        &r.offsets,
                        &r.slots,
                        &r.cols,
                        &x[..k * HIDDEN],
                        Some(&x_q8k),
                        out,
                    )?;
                    Ok(())
                };

                let t0 = Instant::now();
                let pending = split.submit(0, &x_q8k, k, &r_split.unique)?;
                run_cpu(&mut cpu, &r_split, rows, &mut got)?;
                let t1 = Instant::now();
                split.finish(
                    pending,
                    k,
                    &r_split.offsets,
                    &r_split.slots,
                    TOP_K,
                    FF,
                    &mut got,
                )?;
                let t2 = Instant::now();
                run_cpu(&mut cpu, &r_split, 0, &mut want)?;
                exact &= want
                    .iter()
                    .zip(&got)
                    .all(|(w, g)| w.to_bits() == g.to_bits());

                let t3 = Instant::now();
                run_cpu(&mut cpu, &r_cpu, 0, &mut want)?;
                let t4 = Instant::now();
                let pending = split.submit(0, &x_q8k, k, &r_fpga.unique)?;
                split.finish(
                    pending,
                    k,
                    &r_fpga.offsets,
                    &r_fpga.slots,
                    TOP_K,
                    FF,
                    &mut got,
                )?;
                let t5 = Instant::now();
                run_cpu(&mut cpu, &r_rows, rows, &mut got)?;
                let t6 = Instant::now();
                if iter >= a.warmup {
                    let us = |d: std::time::Duration| d.as_secs_f64() * 1e6;
                    s.split.push(us(t2 - t0));
                    s.wait.push(us(t2 - t1));
                    s.cpu.push(us(t4 - t3));
                    s.fpga.push(us(t5 - t4));
                    s.cpu_rows.push(us(t6 - t5));
                }
            }
            let (cpu_us, split_us) = (median(&mut s.cpu), median(&mut s.split));
            println!(
                "{share:>5.3} {rows:>4} {k:>2} {u:>3} {cpu_us:>9.1} {split_us:>9.1} {:>9.1} {:>9.1} {:>9.1} {:>7.1}% {:>6}",
                median(&mut s.wait),
                median(&mut s.fpga),
                median(&mut s.cpu_rows),
                (1.0 - split_us / cpu_us) * 100.0,
                if exact { "exact" } else { "DIFF" },
            );
            if !exact {
                return Err(format!(
                    "share {share} k={k}: split results differ from the CPU-only results"
                )
                .into());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routing_covers_the_pool_with_eight_distinct_experts_per_column() {
        for k in 1..=4 {
            for u in TOP_K..=TOP_K * k {
                let r = Routing::new(k, u, 250);
                assert_eq!(r.unique.len(), u);
                assert_eq!(r.slots.len(), k * TOP_K);
                for g in 0..u {
                    assert!(
                        r.offsets[g + 1] > r.offsets[g],
                        "k={k} u={u} expert {g} unused"
                    );
                    let cols: Vec<usize> = r.slots[r.offsets[g]..r.offsets[g + 1]]
                        .iter()
                        .map(|s| s / TOP_K)
                        .collect();
                    assert!(
                        cols.windows(2).all(|w| w[0] < w[1]),
                        "duplicate in a column"
                    );
                }
            }
        }
    }
}
