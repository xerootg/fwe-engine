//! `fwe bench-fpga-queue`: Qwen4-35B-A3B routed-expert shaped work on the FPGA, one call per
//! job (`execute_uploaded_slice`) against one descriptor-queue batch (`execute_batch`).
//!
//! Shapes come from `docs/spec/qwen4-35b-a3b/config.json`: hidden 2048 (`NB = 8`), expert
//! intermediate 512 (`NB = 2` into down), eight experts per token. Per token (`K` columns):
//! - gate+up: 16 jobs of 512 x NB 8, all reading the same FFN input (one activation set, so the
//!   batch loads it once and the per-call path reuses the engine's resident copy);
//! - down: 8 jobs of 2048 x NB 2, each reading its own expert's intermediate activation.
//!
//! Weights are synthetic (fixed seed). The batch results must match the per-call results bit
//! for bit; GB/s is weight bytes over wall time.

use std::time::Instant;

use fwe_backend_fpga::{
    BatchActivation, BatchJob, FpgaBackend, FpgaBoardProfile, UploadedWeightSlice,
};
use fwe_core::quant::{Q8KBlock, QK_K};
use fwe_core::tensor::ColumnBatch;

use crate::fpga_call_bench::Rng;

const USAGE: &str = "usage: fwe bench-fpga-queue [--dev /dev/xdma0 | --sim] [--fpga-cpu N] [--iters N] [--warmup N]";

const HIDDEN: usize = 2048;
const EXPERT_INTER: usize = 512;
const EXPERTS_PER_TOKEN: usize = 8;

struct Args {
    dev: Option<String>,
    fpga_cpu: Option<usize>,
    iters: usize,
    warmup: usize,
}

fn parse_args(args: &[String]) -> Result<Args, Box<dyn std::error::Error>> {
    let mut a = Args {
        dev: Some("/dev/xdma0".to_owned()),
        fpga_cpu: None,
        iters: 200,
        warmup: 10,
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
            "--fpga-cpu" => a.fpga_cpu = Some(value.parse()?),
            "--iters" => a.iters = value.parse()?,
            "--warmup" => a.warmup = value.parse()?,
            _ => return Err(format!("unknown flag `{flag}` ({USAGE})").into()),
        }
        i += 2;
    }
    if a.iters == 0 {
        return Err("--iters must be at least 1".into());
    }
    Ok(a)
}

/// One benchmarked batch shape.
struct Scenario {
    name: String,
    slices: Vec<UploadedWeightSlice>,
    /// Activation set per job (indices into `acts`).
    act_of: Vec<usize>,
    acts: Vec<(Vec<Q8KBlock>, usize)>,
    k: usize,
}

impl Scenario {
    fn weight_bytes(&self) -> u64 {
        self.slices.iter().map(UploadedWeightSlice::byte_len).sum()
    }

    fn outputs(&self) -> Vec<Vec<f32>> {
        self.slices
            .iter()
            .map(|s| vec![0.0_f32; s.rows() * self.k])
            .collect()
    }

    /// One `execute_uploaded_slice` per job, in batch order.
    fn run_calls(
        &self,
        fpga: &mut FpgaBackend,
        outs: &mut [Vec<f32>],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let cols = ColumnBatch::new(self.k)?;
        for ((slice, &a), out) in self.slices.iter().zip(&self.act_of).zip(outs.iter_mut()) {
            let (blocks, nb) = &self.acts[a];
            debug_assert_eq!(*nb, slice.super_blocks_per_row());
            fpga.execute_uploaded_slice(*slice, &blocks[..self.k * nb], cols, out)?;
        }
        Ok(())
    }

    fn run_batch(
        &self,
        fpga: &mut FpgaBackend,
        outs: &mut [Vec<f32>],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let cols = ColumnBatch::new(self.k)?;
        let acts = self
            .acts
            .iter()
            .map(|(b, nb)| BatchActivation::new(&b[..self.k * nb], *nb))
            .collect::<Result<Vec<_>, _>>()?;
        let jobs: Vec<BatchJob> = self
            .slices
            .iter()
            .zip(&self.act_of)
            .map(|(s, &a)| BatchJob::new(*s, a, cols))
            .collect();
        let mut views: Vec<&mut [f32]> = outs.iter_mut().map(Vec::as_mut_slice).collect();
        fpga.execute_batch(&acts, &jobs, &mut views)?;
        Ok(())
    }
}

fn activation(
    rng: &mut Rng,
    nb: usize,
    k: usize,
) -> Result<Vec<Q8KBlock>, Box<dyn std::error::Error>> {
    let mut raw = [0.0_f32; QK_K];
    let mut out = Vec::with_capacity(nb * k);
    for _ in 0..nb * k {
        rng.fill(&mut raw);
        out.push(Q8KBlock::quantize(&raw)?);
    }
    Ok(out)
}

fn median_us(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

pub fn cmd_bench_fpga_queue(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let a = parse_args(args)?;
    let profile = FpgaBoardProfile::kintex_ku5p(false)?;
    let mut fpga = match &a.dev {
        Some(dev) => FpgaBackend::open_xdma_with_cpu(dev, profile, HIDDEN, a.fpga_cpu)?,
        None => FpgaBackend::new_simulated_async(profile, HIDDEN, 4, a.fpga_cpu)?,
    };
    let Some(depth) = fpga.queue_depth() else {
        return Err("the FPGA bitstream has no descriptor queue (Q_PARAMS reads 0)".into());
    };
    let k_max = fpga.job_columns();
    let mut rng = Rng::new(0x9E37_79B9_7F4A_7C15);

    let nb_in = HIDDEN / QK_K;
    let nb_mid = EXPERT_INTER / QK_K;
    let mut gate_up = Vec::with_capacity(2 * EXPERTS_PER_TOKEN);
    for _ in 0..2 * EXPERTS_PER_TOKEN {
        let w = rng.iq4_xs_blocks(EXPERT_INTER * nb_in);
        gate_up.push(fpga.upload_iq4_xs_slice(&w, nb_in, EXPERT_INTER)?);
    }
    let mut down = Vec::with_capacity(EXPERTS_PER_TOKEN);
    for _ in 0..EXPERTS_PER_TOKEN {
        let w = rng.iq4_xs_blocks(HIDDEN * nb_mid);
        down.push(fpga.upload_iq4_xs_slice(&w, nb_mid, HIDDEN)?);
    }

    let mut scenarios = Vec::new();
    for k in [1, k_max.min(4)]
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>()
    {
        scenarios.push(Scenario {
            name: format!("gate+up 16x {EXPERT_INTER}x{nb_in} shared K={k}"),
            slices: gate_up.clone(),
            act_of: vec![0; gate_up.len()],
            acts: vec![(activation(&mut rng, nb_in, k)?, nb_in)],
            k,
        });
        let mut acts = Vec::with_capacity(down.len());
        for _ in 0..down.len() {
            acts.push((activation(&mut rng, nb_mid, k)?, nb_mid));
        }
        scenarios.push(Scenario {
            name: format!("down 8x {HIDDEN}x{nb_mid} own K={k}"),
            slices: down.clone(),
            act_of: (0..down.len()).collect(),
            acts,
            k,
        });
        // A whole token's routed experts as one batch (down's activations would come from
        // gate/up on the host in the model; here they are fixed, so this measures the engine
        // side of a fused 24-job batch).
        let mut fused = scenarios[scenarios.len() - 2].acts.clone();
        fused.extend(scenarios[scenarios.len() - 1].acts.iter().cloned());
        let mut slices = gate_up.clone();
        slices.extend(&down);
        let mut act_of = vec![0; gate_up.len()];
        act_of.extend(1..=down.len());
        scenarios.push(Scenario {
            name: format!("token 24 jobs K={k}"),
            slices,
            act_of,
            acts: fused,
            k,
        });
    }

    println!(
        "bench-fpga-queue: {} transport, queue depth {depth}, K_MAX {k_max}, {} iters ({} warmup)",
        if a.dev.is_some() { "XDMA" } else { "simulated" },
        a.iters,
        a.warmup
    );
    println!(
        "{:<34} {:>5} {:>10} {:>10} {:>9} {:>9} {:>9} {:>8}",
        "batch", "jobs", "calls us", "batch us", "calls GB/s", "batch GB/s", "jobs/s", "speedup"
    );
    for s in &scenarios {
        let mut by_call = s.outputs();
        let mut by_batch = s.outputs();
        let mut t_calls = Vec::with_capacity(a.iters);
        let mut t_batch = Vec::with_capacity(a.iters);
        for iter in 0..a.warmup + a.iters {
            let t0 = Instant::now();
            s.run_calls(&mut fpga, &mut by_call)?;
            let t1 = Instant::now();
            s.run_batch(&mut fpga, &mut by_batch)?;
            let t2 = Instant::now();
            if iter >= a.warmup {
                t_calls.push((t1 - t0).as_secs_f64() * 1e6);
                t_batch.push((t2 - t1).as_secs_f64() * 1e6);
            }
            if iter == 0 {
                let same = by_call
                    .iter()
                    .flatten()
                    .zip(by_batch.iter().flatten())
                    .all(|(x, y)| x.to_bits() == y.to_bits());
                if !same {
                    return Err(
                        format!("{}: batch results differ from per-call results", s.name).into(),
                    );
                }
            }
        }
        let calls = median_us(&mut t_calls);
        let batch = median_us(&mut t_batch);
        let gb = s.weight_bytes() as f64 / 1e3;
        println!(
            "{:<34} {:>5} {:>10.1} {:>10.1} {:>9.2} {:>9.2} {:>9.0} {:>7.2}x",
            s.name,
            s.slices.len(),
            calls,
            batch,
            gb / calls,
            gb / batch,
            s.slices.len() as f64 / batch * 1e6,
            calls / batch
        );
    }
    Ok(())
}
