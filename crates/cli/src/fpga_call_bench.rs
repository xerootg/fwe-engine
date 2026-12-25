//! `fwe bench-fpga-calls`: replays the Qwen3.8 FFN projection calls (gate, up, down) through
//! the model's own placement and split path on synthetic IQ4_XS weights, and records the
//! per-call trace for three paths per share: all rows on the CPU, the CPU+FPGA split, and the
//! FPGA rows alone with the CPU idle.
//!
//! Gate and up read the same activation (as in the model, so `up` reuses the engine's
//! resident activation region); down reads a fresh one. Each pass runs the three projections
//! back to back, and every iteration draws new activations.

use std::path::PathBuf;
use std::time::Instant;

use fwe_backend_cpu::{CpuBackend, DEFAULT_CPU_THREADS};
use fwe_backend_fpga::{FpgaBackend, FpgaBoardProfile};
use fwe_core::config::ModelConfig;
use fwe_core::quant::{Iq4XsBlock, Q8KBlock, QK_K};
use fwe_core::splitmix64::SplitMix64;
use fwe_core::tensor::ColumnBatch;
use fwe_runtime::model::ProjectionOp;

use crate::call_trace::{self, CallPath, CallRecord, CallSpans, CallTrace};
use crate::gguf_model::{DEFAULT_FPGA_MAX_K, FpgaCounters, FpgaRowSplit, Iq4XsProjection};

const USAGE: &str = "usage: fwe bench-fpga-calls [--dev /dev/xdma0] [--threads N] [--fpga-cpu N] \
                     [--shares 0.05,0.11] [--k 1,2] [--iters N] [--warmup N] [--probe on|off] [--out-dir DIR]";

/// Timestamps one traced split call takes with the probe on: the caller's call timer (2),
/// `execute`'s span stopwatch (6), the worker producer's submit and finish marks (3 + 3), the
/// worker thread's pop/done marks (2) and the XDMA device's per-job phase marks (4 + 2).
const SPLIT_CALL_PROBES: usize = 22;
/// Of those, the timestamps taken on the calling (CPU critical path) thread.
const SPLIT_CALL_CALLER_PROBES: usize = 14;
/// Timestamps of a traced all-CPU call: call timer (2) and span stopwatch (3).
const CPU_CALL_PROBES: usize = 5;

/// Median cost in ns of one `Instant::now()`, from back-to-back pairs.
fn probe_cost_ns() -> u64 {
    const PAIRS: usize = 200_001;
    let mut deltas: Vec<u64> = (0..PAIRS)
        .map(|_| {
            let a = Instant::now();
            let b = Instant::now();
            u64::try_from(b.duration_since(a).as_nanos()).unwrap_or(u64::MAX)
        })
        .collect();
    deltas.sort_unstable();
    deltas[PAIRS / 2]
}

/// Deterministic SplitMix64 stream for synthetic weights and activations.
pub(crate) struct Rng(SplitMix64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(SplitMix64::new(seed))
    }

    fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
    }

    /// Uniform in `[-1, 1)`.
    fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }

    pub(crate) fn fill(&mut self, dst: &mut [f32]) {
        for v in dst {
            *v = self.unit();
        }
    }

    pub(crate) fn iq4_xs_blocks(&mut self, count: usize) -> Vec<Iq4XsBlock> {
        (0..count)
            .map(|_| {
                let mut qs = [0u8; 128];
                for chunk in qs.as_chunks_mut::<8>().0 {
                    *chunk = self.next_u64().to_le_bytes();
                }
                let r = self.next_u64();
                Iq4XsBlock::from_parts(
                    0x2400 | (r & 0x00ff) as u16,
                    (r >> 8) as u16,
                    ((r >> 24) as u32).to_le_bytes(),
                    qs,
                )
            })
            .collect()
    }
}

struct Args {
    dev: String,
    threads: usize,
    fpga_cpu: Option<usize>,
    shares: Vec<f64>,
    ks: Vec<usize>,
    iters: usize,
    warmup: usize,
    /// Record spans and the FPGA call timeline (`false` keeps only the per-call total).
    probe: bool,
    out_dir: Option<PathBuf>,
}

pub(crate) fn parse_list<T: std::str::FromStr>(v: &str) -> Result<Vec<T>, String> {
    v.split(',')
        .map(|s| {
            s.trim()
                .parse::<T>()
                .map_err(|_| format!("bad list item `{s}`"))
        })
        .collect()
}

fn parse_args(args: &[String]) -> Result<Args, Box<dyn std::error::Error>> {
    let mut a = Args {
        dev: "/dev/xdma0".to_owned(),
        threads: DEFAULT_CPU_THREADS,
        fpga_cpu: None,
        shares: vec![0.05, 0.11, 0.15, 0.20],
        ks: vec![2],
        iters: 100,
        warmup: 5,
        probe: true,
        out_dir: None,
    };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let value = args
            .get(i + 1)
            .ok_or_else(|| format!("missing value for `{flag}` ({USAGE})"))?;
        match flag {
            "--dev" => a.dev = value.clone(),
            "--threads" => a.threads = value.parse()?,
            "--fpga-cpu" => a.fpga_cpu = Some(value.parse()?),
            "--shares" => a.shares = parse_list(value)?,
            "--k" => a.ks = parse_list(value)?,
            "--iters" => a.iters = value.parse()?,
            "--warmup" => a.warmup = value.parse()?,
            "--out-dir" => a.out_dir = Some(PathBuf::from(value)),
            "--probe" => {
                a.probe = match value.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(format!("`--probe` takes on|off ({USAGE})").into()),
                }
            }
            other => return Err(format!("unknown flag `{other}` ({USAGE})").into()),
        }
        i += 2;
    }
    if a.threads == 0 || a.iters == 0 {
        return Err("`--threads` and `--iters` must be >= 1".into());
    }
    if a.shares
        .iter()
        .any(|s| !(s.is_finite() && *s > 0.0 && *s < 0.9))
    {
        return Err("`--shares` entries must be in (0, 0.9)".into());
    }
    if a.ks.iter().any(|&k| k == 0 || k > DEFAULT_FPGA_MAX_K) {
        return Err(format!("`--k` entries must be in 1..={DEFAULT_FPGA_MAX_K}").into());
    }
    Ok(a)
}

/// One FFN projection shape of the model.
struct Shape {
    op: ProjectionOp,
    in_dim: usize,
    out_dim: usize,
    /// Reads the FFN input (`true`, gate/up) or the intermediate activation (`false`, down).
    reads_hidden: bool,
}

pub(crate) fn cmd_bench_fpga_calls(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let a = parse_args(args)?;
    let cfg = ModelConfig::qwen3_8_27b()?;
    let (h, inter) = (cfg.hidden_size(), cfg.intermediate_size());
    let l0 = cfg.layer_index(0)?;
    let shapes = [
        Shape {
            op: ProjectionOp::FfnGate(l0),
            in_dim: h,
            out_dim: inter,
            reads_hidden: true,
        },
        Shape {
            op: ProjectionOp::FfnUp(l0),
            in_dim: h,
            out_dim: inter,
            reads_hidden: true,
        },
        Shape {
            op: ProjectionOp::FfnDown(l0),
            in_dim: inter,
            out_dim: h,
            reads_hidden: false,
        },
    ];
    let max_k = a.ks.iter().copied().max().unwrap_or(1);
    let mut rng = Rng::new(0x9E37_79B9_7F4A_7C15);
    let weights: Vec<Vec<Iq4XsBlock>> = shapes
        .iter()
        .map(|s| rng.iq4_xs_blocks(s.out_dim * (s.in_dim / QK_K)))
        .collect();
    let host: Vec<Iq4XsProjection> = shapes
        .iter()
        .zip(&weights)
        .map(|(s, w)| Iq4XsProjection::place(w.clone(), s.in_dim, s.out_dim, None))
        .collect::<Result<_, _>>()?;

    let mut cpu = CpuBackend::host_ddr5_profile_with_threads(1, a.threads)?;
    let mut q8k = vec![Q8KBlock::zero(); max_k * inter.max(h) / QK_K];
    let mut split_scratch = vec![0.0_f32; max_k * inter.max(h)];
    let mut x_hidden = vec![0.0_f32; max_k * h];
    let mut x_inter = vec![0.0_f32; max_k * inter];
    let mut out = vec![0.0_f32; max_k * inter.max(h)];
    let calls_per_share = a.iters * a.ks.len() * shapes.len() * 3;
    println!(
        "bench-fpga-calls: Qwen3.8 FFN gate/up {inter}x{h}, down {h}x{inter} IQ4_XS, threads={}, \
         fpga_cpu={:?}, K={:?}, {} iters (+{} warmup) per share, probe={}",
        cpu.num_threads(),
        a.fpga_cpu,
        a.ks,
        a.iters,
        a.warmup,
        if a.probe { "on" } else { "off" },
    );
    let probe_ns = probe_cost_ns();
    println!(
        "probe cost: {probe_ns} ns median per timestamp; a traced split call takes \
         {SPLIT_CALL_PROBES} ({SPLIT_CALL_CALLER_PROBES} on the calling thread, ~{:.2} us), \
         an all-CPU call {CPU_CALL_PROBES} (~{:.2} us)",
        (SPLIT_CALL_CALLER_PROBES as u64 * probe_ns) as f64 / 1e3,
        (CPU_CALL_PROBES as u64 * probe_ns) as f64 / 1e3,
    );

    for &share in &a.shares {
        let max_rows = (inter as f64 * share).ceil() as usize;
        let profile = FpgaBoardProfile::kintex_ku5p(false)?;
        let mut fpga = FpgaBackend::open_xdma_with_cpu(&a.dev, profile, max_rows, a.fpga_cpu)?;
        let mut split = Vec::with_capacity(shapes.len());
        for (s, w) in shapes.iter().zip(&weights) {
            split.push(Iq4XsProjection::place(
                w.clone(),
                s.in_dim,
                s.out_dim,
                Some((
                    &mut fpga,
                    FpgaRowSplit {
                        share,
                        max_k: DEFAULT_FPGA_MAX_K,
                        prefill_tiles: true,
                    },
                )),
            )?);
        }
        if split.iter().any(|p| p.fpga_rows() == 0) {
            return Err(format!("share {share} placed no FPGA rows on some projection").into());
        }
        fpga.set_call_probe(a.probe)?;
        let mut trace = CallTrace::with_capacity(calls_per_share);
        let mut host_counters = FpgaCounters::default();
        let mut split_counters = FpgaCounters::default();

        for iter in 0..a.warmup + a.iters {
            let keep = iter >= a.warmup;
            for &k in &a.ks {
                let cols = ColumnBatch::new(k)?;
                for path in [CallPath::Cpu, CallPath::Split, CallPath::FpgaOnly] {
                    rng.fill(&mut x_hidden[..k * h]);
                    rng.fill(&mut x_inter[..k * inter]);
                    for (idx, s) in shapes.iter().enumerate() {
                        let input = if s.reads_hidden {
                            &x_hidden[..k * h]
                        } else {
                            &x_inter[..k * inter]
                        };
                        let mut spans = CallSpans::default();
                        let probe = if a.probe { Some(&mut spans) } else { None };
                        let t0 = Instant::now();
                        let fpga_rows = match path {
                            CallPath::Cpu => {
                                host[idx].execute(
                                    &mut cpu,
                                    None,
                                    &mut host_counters,
                                    probe,
                                    &mut q8k,
                                    &mut split_scratch,
                                    cols,
                                    input,
                                    &mut out[..k * s.out_dim],
                                )?;
                                0
                            }
                            CallPath::Split => execute_bench_split_call(
                                &split[idx],
                                &mut cpu,
                                &mut fpga,
                                &mut split_counters,
                                probe,
                                &mut q8k,
                                &mut split_scratch,
                                cols,
                                input,
                                &mut out[..k * s.out_dim],
                                share,
                            )?,
                            CallPath::FpgaOnly => {
                                let rows = split[idx].fpga_rows();
                                split[idx].execute_fpga_only(
                                    &mut cpu,
                                    &mut fpga,
                                    probe,
                                    &mut q8k,
                                    cols,
                                    input,
                                    &mut out[..k * rows],
                                )?;
                                rows
                            }
                        };
                        let total_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                        if keep {
                            trace.push(CallRecord {
                                op: s.op,
                                path,
                                columns: k,
                                in_dim: s.in_dim,
                                out_dim: split[idx].out_dim(),
                                fpga_rows,
                                total_ns,
                                spans,
                                fpga: if spans.fpga {
                                    fpga.last_call_timing()
                                } else {
                                    None
                                },
                            });
                        }
                    }
                }
            }
        }

        println!();
        println!(
            "== share {share}: FPGA rows gate/up {} of {inter}, down {} of {h} ({} split FPGA jobs, {} faults)",
            split[0].fpga_rows(),
            split[2].fpga_rows(),
            split_counters.stats.jobs,
            split_counters.faults,
        );
        print!("{}", call_trace::summarize(trace.records(), None));
        if let Some(dir) = &a.out_dir {
            // `f64` Display is the shortest exact round-trip form, so distinct shares never
            // collide on one file the way a fixed precision would.
            let path = dir.join(format!("bench-calls-share-{share}.csv"));
            trace.write_csv(&path)?;
            println!("wrote {}", path.display());
        }
    }
    Ok(())
}

/// Runs one `CallPath::Split` projection for `bench-fpga-calls` and rejects any card fault so
/// CPU fallback rows can never be timed and reported as a split FPGA call.
#[allow(clippy::too_many_arguments)]
fn execute_bench_split_call(
    proj: &Iq4XsProjection,
    cpu: &mut CpuBackend,
    fpga: &mut FpgaBackend,
    counters: &mut FpgaCounters,
    probe: Option<&mut CallSpans>,
    q8k: &mut [Q8KBlock],
    split_scratch: &mut [f32],
    cols: ColumnBatch,
    input: &[f32],
    output: &mut [f32],
    share: f64,
) -> Result<usize, Box<dyn std::error::Error>> {
    proj.execute(
        cpu,
        Some(fpga),
        counters,
        probe,
        q8k,
        split_scratch,
        cols,
        input,
        output,
    )?;
    if counters.faults > 0 || counters.faulted {
        return Err(format!(
            "FPGA fault during bench-fpga-calls at share {share}, K={} (faults={}): refusing to record CPU fallback as Split",
            cols.get(),
            counters.faults,
        )
        .into());
    }
    Ok(proj.fpga_rows())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_bench_call_fails_immediately_on_fpga_fault() -> Result<(), Box<dyn std::error::Error>>
    {
        let (in_dim, out_dim, k) = (QK_K, 64usize, 2usize);
        let sb = in_dim / QK_K;
        let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);
        let blocks = rng.iq4_xs_blocks(out_dim * sb);
        let mut cpu = CpuBackend::host_ddr5_profile_with_threads(1, 2)?;
        let profile = FpgaBoardProfile::kintex_ku5p(false)?;
        let mut placed_on = FpgaBackend::new_simulated_async(profile.clone(), out_dim, 4, None)?;
        let split = Iq4XsProjection::place(
            blocks,
            in_dim,
            out_dim,
            Some((
                &mut placed_on,
                FpgaRowSplit {
                    share: 0.25,
                    max_k: DEFAULT_FPGA_MAX_K,
                    prefill_tiles: true,
                },
            )),
        )?;
        assert!(split.fpga_rows() > 0);

        let mut input = vec![0.0_f32; k * in_dim];
        rng.fill(&mut input);
        let mut q8k = vec![Q8KBlock::zero(); k * sb];
        let mut scratch = vec![0.0_f32; k * out_dim];
        let mut out = vec![0.0_f32; k * out_dim];
        let cols = ColumnBatch::new(k)?;

        // Healthy card succeeds with zero faults.
        let mut ok_counters = FpgaCounters::default();
        let rows = execute_bench_split_call(
            &split,
            &mut cpu,
            &mut placed_on,
            &mut ok_counters,
            None,
            &mut q8k,
            &mut scratch,
            cols,
            &input,
            &mut out,
            0.25,
        )?;
        assert_eq!(rows, split.fpga_rows());
        assert_eq!(ok_counters.faults, 0);
        assert_eq!(ok_counters.stats.jobs, 1);

        // Unuploaded / faulted card causes `LoadedMatrix::execute` to fall back to CPU, which
        // `execute_bench_split_call` must surface as a benchmark failure instead of timing it.
        let mut faulty = FpgaBackend::new_simulated_async(profile, out_dim, 4, None)?;
        let mut bad_counters = FpgaCounters::default();
        let Err(err) = execute_bench_split_call(
            &split,
            &mut cpu,
            &mut faulty,
            &mut bad_counters,
            None,
            &mut q8k,
            &mut scratch,
            cols,
            &input,
            &mut out,
            0.25,
        ) else {
            return Err("faulted Split call must fail the benchmark".into());
        };
        assert!(
            err.to_string()
                .contains("FPGA fault during bench-fpga-calls")
        );
        assert_eq!(bad_counters.faults, 1);
        assert!(bad_counters.faulted);
        Ok(())
    }
}
