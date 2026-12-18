//! Opt-in per-call trace of IQ4_XS projection calls (`fwe generate --call-trace <csv>` and
//! `fwe bench-fpga-calls`).
//!
//! Every traced call keeps one fixed-size [`CallRecord`] in a buffer sized up front, so
//! tracing never allocates on the decode path; calls past the capacity are counted as
//! dropped. Each record holds the producer-side spans `LoadedMatrix::execute` measured
//! (activation quantization, FPGA submit, CPU share, FPGA finish, K-column placement) and,
//! for FPGA-split calls, the backend's [`FpgaCallTiming`].

use std::fmt::Write as _;
use std::io::{self, Write as _};
use std::path::Path;

use fwe_backend_fpga::FpgaCallTiming;
use fwe_runtime::model::ProjectionOp;

/// How a traced call was executed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum CallPath {
    /// All rows on the CPU.
    Cpu,
    /// FPGA rows `[0..fpga_rows)` concurrently with CPU rows `[fpga_rows..out_dim)`.
    Split,
    /// Only the FPGA rows, with the CPU idle (`fwe bench-fpga-calls`).
    FpgaOnly,
}

impl CallPath {
    const fn label(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Split => "split",
            Self::FpgaOnly => "fpga",
        }
    }
}

/// Producer-side spans of one IQ4_XS projection call, filled by `LoadedMatrix::execute`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CallSpans {
    /// Set when FPGA rows took part in the call.
    pub(crate) fpga: bool,
    /// Q8_K activation quantization.
    pub(crate) quant_ns: u64,
    /// FPGA submit (activation copy + descriptor push).
    pub(crate) submit_ns: u64,
    /// CPU rows (the CPU share on a split call, every row otherwise).
    pub(crate) cpu_ns: u64,
    /// FPGA finish after the CPU share (wait for completion + transpose into the columns).
    pub(crate) finish_ns: u64,
    /// Placing the CPU rows of K > 1 columns from scratch into the output.
    pub(crate) place_ns: u64,
}

/// One traced projection call.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallRecord {
    pub(crate) op: ProjectionOp,
    pub(crate) path: CallPath,
    pub(crate) columns: usize,
    pub(crate) in_dim: usize,
    pub(crate) out_dim: usize,
    pub(crate) fpga_rows: usize,
    pub(crate) total_ns: u64,
    pub(crate) spans: CallSpans,
    pub(crate) fpga: Option<FpgaCallTiming>,
}

impl CallRecord {
    /// Rows the CPU computed in this call (`0` on the FPGA-only path, where the CPU is idle).
    const fn cpu_rows(&self) -> usize {
        match self.path {
            CallPath::FpgaOnly => 0,
            CallPath::Cpu | CallPath::Split => self.out_dim.saturating_sub(self.fpga_rows),
        }
    }
}

/// Short name and layer of a projection.
#[must_use]
pub(crate) fn op_name(op: ProjectionOp) -> (&'static str, Option<usize>) {
    match op {
        ProjectionOp::FullAttnQ(l) => ("attn_q", Some(l.get())),
        ProjectionOp::FullAttnK(l) => ("attn_k", Some(l.get())),
        ProjectionOp::FullAttnV(l) => ("attn_v", Some(l.get())),
        ProjectionOp::FullAttnO(l) => ("attn_o", Some(l.get())),
        ProjectionOp::LinearAttnQkv(l) => ("gdn_qkv", Some(l.get())),
        ProjectionOp::LinearAttnZ(l) => ("gdn_z", Some(l.get())),
        ProjectionOp::LinearAttnAlpha(l) => ("gdn_alpha", Some(l.get())),
        ProjectionOp::LinearAttnBeta(l) => ("gdn_beta", Some(l.get())),
        ProjectionOp::LinearAttnOut(l) => ("gdn_out", Some(l.get())),
        ProjectionOp::FfnGate(l) => ("ffn_gate", Some(l.get())),
        ProjectionOp::FfnUp(l) => ("ffn_up", Some(l.get())),
        ProjectionOp::FfnDown(l) => ("ffn_down", Some(l.get())),
        ProjectionOp::OutputHead => ("lm_head", None),
        ProjectionOp::MtpEhProj => ("mtp_eh_proj", None),
        ProjectionOp::MtpAttnQ => ("mtp_attn_q", None),
        ProjectionOp::MtpAttnK => ("mtp_attn_k", None),
        ProjectionOp::MtpAttnV => ("mtp_attn_v", None),
        ProjectionOp::MtpAttnO => ("mtp_attn_o", None),
        ProjectionOp::MtpFfnGate => ("mtp_ffn_gate", None),
        ProjectionOp::MtpFfnUp => ("mtp_ffn_up", None),
        ProjectionOp::MtpFfnDown => ("mtp_ffn_down", None),
        ProjectionOp::MtpOutputHead => ("mtp_lm_head", None),
    }
}

/// Fixed-capacity call record buffer.
#[derive(Debug)]
pub(crate) struct CallTrace {
    records: Vec<CallRecord>,
    dropped: u64,
}

impl CallTrace {
    /// Reserves room for `capacity` records up front.
    #[must_use]
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            records: Vec::with_capacity(capacity),
            dropped: 0,
        }
    }

    /// Keeps `record` if there is room left, never growing the buffer.
    pub(crate) fn push(&mut self, record: CallRecord) {
        if self.records.len() < self.records.capacity() {
            self.records.push(record);
        } else {
            self.dropped = self.dropped.saturating_add(1);
        }
    }

    pub(crate) fn clear(&mut self) {
        self.records.clear();
        self.dropped = 0;
    }

    #[must_use]
    pub(crate) fn records(&self) -> &[CallRecord] {
        &self.records
    }

    #[must_use]
    pub(crate) const fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Writes every record as one CSV row (nanoseconds and bytes, empty FPGA columns on CPU
    /// calls).
    pub(crate) fn write_csv(&self, path: &Path) -> io::Result<()> {
        let mut out = io::BufWriter::new(std::fs::File::create(path)?);
        writeln!(
            out,
            "op,layer,path,k,in_dim,out_dim,fpga_rows,cpu_rows,total_ns,quant_ns,submit_ns,cpu_ns,\
             finish_ns,place_ns,stage_copy_ns,push_ns,woke_parked,wake_ns,worker_ns,jobs,\
             act_stage_ns,h2c_ns,h2c_bytes,program_ns,done_seen_ns,engine_ns,poll_overshoot_ns,\
             polls,c2h_ns,c2h_bytes,ready_before_finish_ns,wait_ns,scatter_ns,latency_ns"
        )?;
        for r in &self.records {
            let (name, layer) = op_name(r.op);
            let s = r.spans;
            write!(
                out,
                "{name},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                layer.map_or_else(String::new, |l| l.to_string()),
                r.path.label(),
                r.columns,
                r.in_dim,
                r.out_dim,
                r.fpga_rows,
                r.cpu_rows(),
                r.total_ns,
                s.quant_ns,
                s.submit_ns,
                s.cpu_ns,
                s.finish_ns,
                s.place_ns,
            )?;
            match r.fpga {
                Some(t) => {
                    let p = t.phases;
                    writeln!(
                        out,
                        ",{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                        t.stage_copy_ns,
                        t.push_ns,
                        u8::from(t.woke_parked),
                        t.wake_ns,
                        t.worker_ns,
                        p.jobs,
                        p.stage_ns,
                        p.h2c_ns,
                        p.h2c_bytes,
                        p.program_ns,
                        p.done_seen_ns,
                        p.engine_ns,
                        p.poll_overshoot_ns(),
                        p.polls,
                        p.c2h_ns,
                        p.c2h_bytes,
                        t.ready_before_finish_ns,
                        t.wait_ns,
                        t.scatter_ns,
                        t.latency_ns,
                    )?;
                }
                None => writeln!(out, "{}", ",".repeat(20))?,
            }
        }
        out.flush()
    }
}

/// One measured quantity of a call, in the summary table's units.
struct Stage {
    name: &'static str,
    /// `true` when the value is a duration in ns shown as microseconds.
    is_time: bool,
    get: fn(&CallRecord) -> Option<u64>,
}

const STAGES: &[Stage] = &[
    Stage {
        name: "total call",
        is_time: true,
        get: |r| Some(r.total_ns),
    },
    Stage {
        name: "act quantize",
        is_time: true,
        get: |r| Some(r.spans.quant_ns),
    },
    Stage {
        name: "fpga submit",
        is_time: true,
        get: |r| r.spans.fpga.then_some(r.spans.submit_ns),
    },
    Stage {
        name: "cpu rows",
        is_time: true,
        get: |r| Some(r.spans.cpu_ns),
    },
    Stage {
        name: "fpga finish (wait+scatter)",
        is_time: true,
        get: |r| r.spans.fpga.then_some(r.spans.finish_ns),
    },
    Stage {
        name: "place cpu cols",
        is_time: true,
        get: |r| r.spans.fpga.then_some(r.spans.place_ns),
    },
    Stage {
        name: " producer stage+copy",
        is_time: true,
        get: |r| r.fpga.map(|t| t.stage_copy_ns),
    },
    Stage {
        name: " ring push+unpark",
        is_time: true,
        get: |r| r.fpga.map(|t| t.push_ns),
    },
    Stage {
        name: " worker wake (push->pop)",
        is_time: true,
        get: |r| r.fpga.map(|t| t.wake_ns),
    },
    Stage {
        name: " act pack+compare",
        is_time: true,
        get: |r| r.fpga.map(|t| t.phases.stage_ns),
    },
    Stage {
        name: " act H2C",
        is_time: true,
        get: |r| r.fpga.map(|t| t.phases.h2c_ns),
    },
    Stage {
        name: " act H2C bytes",
        is_time: false,
        get: |r| r.fpga.map(|t| t.phases.h2c_bytes),
    },
    Stage {
        name: " regs+START",
        is_time: true,
        get: |r| r.fpga.map(|t| t.phases.program_ns),
    },
    Stage {
        name: " engine (CYC_TOTAL)",
        is_time: true,
        get: |r| r.fpga.map(|t| t.phases.engine_ns),
    },
    Stage {
        name: " START->DONE seen",
        is_time: true,
        get: |r| r.fpga.map(|t| t.phases.done_seen_ns),
    },
    Stage {
        name: " poll overshoot",
        is_time: true,
        get: |r| r.fpga.map(|t| t.phases.poll_overshoot_ns()),
    },
    Stage {
        name: " BAR0 polls",
        is_time: false,
        get: |r| r.fpga.map(|t| t.phases.polls),
    },
    Stage {
        name: " result C2H",
        is_time: true,
        get: |r| r.fpga.map(|t| t.phases.c2h_ns),
    },
    Stage {
        name: " result C2H bytes",
        is_time: false,
        get: |r| r.fpga.map(|t| t.phases.c2h_bytes),
    },
    Stage {
        name: " worker total",
        is_time: true,
        get: |r| r.fpga.map(|t| t.worker_ns),
    },
    Stage {
        name: " fpga latency (submit->done)",
        is_time: true,
        get: |r| r.fpga.map(|t| t.latency_ns),
    },
    Stage {
        name: " results ready before finish",
        is_time: true,
        get: |r| r.fpga.map(|t| t.ready_before_finish_ns),
    },
    Stage {
        name: " producer wait",
        is_time: true,
        get: |r| r.fpga.map(|t| t.wait_ns),
    },
    Stage {
        name: " transpose",
        is_time: true,
        get: |r| r.fpga.map(|t| t.scatter_ns),
    },
];

/// Nearest-rank percentile `q` (`0.0..=1.0`) of an ascending slice.
#[must_use]
pub(crate) fn percentile(sorted: &[u64], q: f64) -> Option<u64> {
    if sorted.is_empty() {
        return None;
    }
    let rank = ((q * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
    Some(sorted[rank - 1])
}

/// Groups records by `(op name, path, K)` and renders a median/p99 table per stage, plus the
/// call mix per decode step when `steps` is given.
#[must_use]
pub(crate) fn summarize(records: &[CallRecord], steps: Option<usize>) -> String {
    let mut keys: Vec<(&'static str, CallPath, usize)> = records
        .iter()
        .map(|r| (op_name(r.op).0, r.path, r.columns))
        .collect();
    keys.sort_unstable();
    keys.dedup();

    let mut text = String::new();
    let _ = writeln!(
        text,
        "Call trace: {} calls; per stage median/p99 (us unless noted)",
        records.len()
    );
    let _ = write!(text, "{:<30}", "group");
    for (name, path, k) in &keys {
        let _ = write!(text, " | {:>21}", format!("{name} {} K={k}", path.label()));
    }
    let _ = writeln!(text);
    let group_of = |key: &(&'static str, CallPath, usize)| -> Vec<&CallRecord> {
        records
            .iter()
            .filter(|r| (op_name(r.op).0, r.path, r.columns) == *key)
            .collect()
    };
    let groups: Vec<Vec<&CallRecord>> = keys.iter().map(group_of).collect();

    let mut row = |label: String, cells: Vec<String>| {
        let _ = write!(text, "{label:<30}");
        for c in cells {
            let _ = write!(text, " | {c:>21}");
        }
        let _ = writeln!(text);
    };
    row(
        "calls".to_owned(),
        groups.iter().map(|g| g.len().to_string()).collect(),
    );
    if let Some(steps) = steps.filter(|&s| s > 0) {
        row(
            "calls/step".to_owned(),
            groups
                .iter()
                .map(|g| format!("{:.2}", g.len() as f64 / steps as f64))
                .collect(),
        );
    }
    row(
        "rows fpga/cpu".to_owned(),
        groups
            .iter()
            .map(|g| {
                g.first()
                    .map_or_else(String::new, |r| format!("{}/{}", r.fpga_rows, r.cpu_rows()))
            })
            .collect(),
    );
    for stage in STAGES {
        let cells: Vec<String> = groups
            .iter()
            .map(|g| {
                let mut v: Vec<u64> = g.iter().filter_map(|r| (stage.get)(r)).collect();
                v.sort_unstable();
                match (percentile(&v, 0.5), percentile(&v, 0.99)) {
                    (Some(m), Some(p)) if stage.is_time => {
                        format!("{:.1}/{:.1}", m as f64 / 1e3, p as f64 / 1e3)
                    }
                    (Some(m), Some(p)) => format!("{m}/{p}"),
                    _ => "-".to_owned(),
                }
            })
            .collect();
        if cells.iter().any(|c| c != "-") {
            row(stage.name.to_owned(), cells);
        }
    }
    let woke: usize = records
        .iter()
        .filter(|r| r.fpga.is_some_and(|t| t.woke_parked))
        .count();
    let probed = records.iter().filter(|r| r.fpga.is_some()).count();
    if probed > 0 {
        let _ = writeln!(
            text,
            "worker was parked on {woke}/{probed} FPGA calls (needed an unpark)"
        );
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_is_nearest_rank() {
        let v: Vec<u64> = (1..=100).collect();
        assert_eq!(percentile(&v, 0.5), Some(50));
        assert_eq!(percentile(&v, 0.99), Some(99));
        assert_eq!(percentile(&v, 1.0), Some(100));
        assert_eq!(percentile(&[7], 0.99), Some(7));
        assert_eq!(percentile(&[], 0.5), None);
    }

    #[test]
    fn trace_never_grows_past_its_capacity() {
        let rec = CallRecord {
            op: ProjectionOp::OutputHead,
            path: CallPath::Cpu,
            columns: 1,
            in_dim: 256,
            out_dim: 8,
            fpga_rows: 0,
            total_ns: 1,
            spans: CallSpans::default(),
            fpga: None,
        };
        let mut t = CallTrace::with_capacity(2);
        for _ in 0..5 {
            t.push(rec);
        }
        assert_eq!(t.records().len(), 2);
        assert_eq!(t.dropped(), 3);
        let text = summarize(t.records(), Some(2));
        assert!(text.contains("lm_head cpu K=1"));
        t.clear();
        assert!(t.records().is_empty());
        assert_eq!(t.dropped(), 0);
    }
}
