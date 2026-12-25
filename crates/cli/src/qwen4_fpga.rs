//! Qwen4 routed MoE experts split between the CPU and the FPGA descriptor queue.
//!
//! The leading `rows` gate rows and `rows` up rows of every IQ4_XS trunk expert live in card
//! DDR4 as one slice per (layer, expert): gate rows `[0..rows)` then up rows `[0..rows)`, so one
//! queue job yields both halves SwiGLU needs. For a decode call of `k <= max_k` columns the
//! model submits one batch per layer (one job per unique routed expert, all reading the same
//! Q8_K activation set), runs the CPU kernel over rows `[rows..ff)` meanwhile, then merges the
//! FPGA rows with the kernel's own SwiGLU expression. The CPU keeps every expert's full
//! weights, so wider prefill batches and layers that did not fit stay CPU-only.
//!
//! Each job computes all `k` columns even when only some of them routed to its expert: the
//! weight stream dominates, and results of columns that did not route there are ignored.

use std::time::Instant;

use fwe_backend_cpu::moe_swiglu_merge_rows;
use fwe_backend_fpga::{
    BatchActivation, BatchJob, ColumnMajorOut, FPGA_MAX_SUPER_BLOCKS, FPGA_ROWS_PER_GROUP,
    FpgaBackend, FpgaBatchPending, FpgaError, UploadedWeightSlice, XdmaJobStats,
    burst_weight_byte_len,
};
use fwe_core::backend::BackendError;
use fwe_core::quant::{Iq4XsBlock, Q8KBlock};
use fwe_core::tensor::ColumnBatch;

/// Default share of each expert's gate/up rows placed on the FPGA when `--fpga-dev` is given
/// without `--fpga-share`.
pub const DEFAULT_MOE_FPGA_SHARE: f64 = 0.06;

/// Gate/up rows per expert slice for `share` of `ff` intermediate rows (whole row groups).
#[must_use]
pub fn moe_fpga_rows(ff: usize, share: f64) -> usize {
    let raw = ((ff as f64) * share).floor() as usize;
    (raw / FPGA_ROWS_PER_GROUP) * FPGA_ROWS_PER_GROUP
}

/// One expert tensor's rows as the CPU holds them: `expert_rows` rows of `sb_per_row` blocks per
/// expert, back to back; this projection starts `row_offset` rows into each expert.
#[derive(Debug, Clone, Copy)]
pub struct ExpertRows<'a> {
    pub blocks: &'a [Iq4XsBlock],
    pub sb_per_row: usize,
    pub expert_rows: usize,
    pub row_offset: usize,
}

impl ExpertRows<'_> {
    fn rows(&self, expert: usize, rows: usize) -> Option<&[Iq4XsBlock]> {
        let first = expert
            .checked_mul(self.expert_rows)?
            .checked_add(self.row_offset)?;
        let start = first.checked_mul(self.sb_per_row)?;
        let end = start.checked_add(rows.checked_mul(self.sb_per_row)?)?;
        self.blocks.get(start..end)
    }
}

/// Counters of the FPGA share of routed MoE work.
#[derive(Debug, Clone, Copy, Default)]
pub struct MoeFpgaStats {
    /// Batches submitted (one per placed layer per decode call).
    pub batches: u64,
    /// Jobs submitted (one per unique routed expert).
    pub jobs: u64,
    /// Calling-thread time in submit, finish and merge.
    pub total_ns: u64,
    /// Calling-thread time in finish: waiting for the FPGA after the CPU rows were done, plus
    /// the result transpose.
    pub wait_ns: u64,
    /// Summed engine counters.
    pub xdma: XdmaJobStats,
}

/// Why a layer could not be placed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeFpgaPlacement {
    Placed,
    /// The layer's slices do not fit in the DDR4 left; the layer stays CPU-only.
    OutOfDdr4,
}

/// The FPGA device plus every placed layer's per-expert gate/up slices.
#[derive(Debug)]
pub struct MoeFpgaSplit {
    dev: FpgaBackend,
    rows: usize,
    max_k: usize,
    layers: Vec<Option<Vec<UploadedWeightSlice>>>,
    /// Job `j`'s column-major results (`k * 2 * rows` floats) at `j * job_stride`.
    gate_up_out: Vec<f32>,
    job_stride: usize,
    /// Most unique experts one batch takes: the preallocated jobs, capped at the queue depth.
    jobs_cap: usize,
    jobs: Vec<BatchJob>,
    staging: Vec<Iq4XsBlock>,
    stats: MoeFpgaStats,
    /// Set by the first failed submit or finish; from then on no call takes the split path.
    faulted: bool,
    #[cfg(test)]
    inject: Option<InjectedFault>,
}

/// Test-only failure injected into the next submit or finish.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InjectedFault {
    /// The next submit fails before anything reaches the device.
    Submit,
    /// The next finish completes the device batch, writes NaN into rows `[0..rows)` of the
    /// slots it would merge, then fails (as a timeout after a partial merge would look).
    Finish,
}

#[cfg(test)]
fn injected_error() -> FpgaError {
    FpgaError::Backend(BackendError::InvalidCapability("injected MoE FPGA fault"))
}

/// Errors raised while setting up the split.
#[derive(Debug)]
pub enum MoeFpgaError {
    Fpga(FpgaError),
    /// The bitstream has no descriptor queue.
    QueueUnsupported,
    /// The share rounds to no row group, or to every row.
    ShareOutOfRange {
        share: f64,
        ff: usize,
    },
    /// An expert tensor's geometry cannot be streamed or does not match the model.
    InvalidExperts(&'static str),
}

impl std::fmt::Display for MoeFpgaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fpga(err) => write!(f, "FPGA error: {err}"),
            Self::QueueUnsupported => write!(
                f,
                "the FPGA bitstream has no descriptor queue (Q_PARAMS reads 0); the Qwen4 expert split needs it"
            ),
            Self::ShareOutOfRange { share, ff } => write!(
                f,
                "FPGA share {share} of {ff} expert rows rounds to no whole group of {FPGA_ROWS_PER_GROUP} rows, or to all of them"
            ),
            Self::InvalidExperts(what) => write!(f, "FPGA expert split: {what}"),
        }
    }
}

impl std::error::Error for MoeFpgaError {}

impl From<FpgaError> for MoeFpgaError {
    fn from(err: FpgaError) -> Self {
        Self::Fpga(err)
    }
}

impl MoeFpgaSplit {
    /// Wraps `dev` for `num_layers` trunk layers of `ff` intermediate rows, `share` of which
    /// (rounded down to whole row groups) go to the FPGA, for calls of up to `max_k` columns
    /// (capped at the engine's columns per job, `max_jobs` unique experts per call).
    pub fn new(
        dev: FpgaBackend,
        share: f64,
        ff: usize,
        num_layers: usize,
        max_k: usize,
        max_jobs: usize,
    ) -> Result<Self, MoeFpgaError> {
        let depth = dev.queue_depth().ok_or(MoeFpgaError::QueueUnsupported)?;
        let rows = moe_fpga_rows(ff, share);
        if rows == 0 || rows >= ff || 2 * rows > dev.max_rows() {
            return Err(MoeFpgaError::ShareOutOfRange { share, ff });
        }
        let max_k = max_k.min(dev.job_columns());
        let max_jobs = max_jobs.min(depth);
        let job_stride = max_k * 2 * rows;
        Ok(Self {
            dev,
            rows,
            max_k,
            layers: vec![None; num_layers],
            gate_up_out: vec![0.0; max_jobs * job_stride],
            job_stride,
            jobs_cap: max_jobs,
            jobs: Vec::with_capacity(max_jobs),
            staging: Vec::new(),
            stats: MoeFpgaStats::default(),
            faulted: false,
            #[cfg(test)]
            inject: None,
        })
    }

    /// Gate (and up) rows per expert on the FPGA.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Widest call routed through the FPGA.
    #[must_use]
    pub const fn max_k(&self) -> usize {
        self.max_k
    }

    /// Whether a `k`-column call on `layer` takes the split path. False for every call once
    /// the device has faulted.
    #[must_use]
    pub fn handles(&self, layer: usize, k: usize) -> bool {
        !self.faulted && k <= self.max_k && self.layers.get(layer).is_some_and(Option::is_some)
    }

    /// Whether one batch takes `unique_experts` jobs; wider calls run on the CPU.
    #[must_use]
    pub const fn takes_experts(&self, unique_experts: usize) -> bool {
        unique_experts > 0 && unique_experts <= self.jobs_cap
    }

    /// Whether a submit or finish has failed; the split is then off for good.
    #[must_use]
    pub const fn faulted(&self) -> bool {
        self.faulted
    }

    /// Makes the next submit or finish fail as `fault` describes.
    #[cfg(test)]
    pub const fn inject_fault(&mut self, fault: InjectedFault) {
        self.inject = Some(fault);
    }

    /// Lowers the unique experts one batch takes, as a shallower queue would.
    #[cfg(test)]
    pub fn cap_jobs(&mut self, jobs: usize) {
        self.jobs_cap = self.jobs_cap.min(jobs);
    }

    #[must_use]
    pub fn placed_layers(&self) -> usize {
        self.layers.iter().filter(|l| l.is_some()).count()
    }

    #[must_use]
    pub const fn ddr4_used_bytes(&self) -> u64 {
        self.dev.ddr4_used_bytes()
    }

    #[must_use]
    pub fn pinned_cpu(&self) -> Option<usize> {
        self.dev.pinned_cpu()
    }

    #[must_use]
    pub const fn stats(&self) -> MoeFpgaStats {
        self.stats
    }

    pub fn reset_stats(&mut self) {
        self.stats = MoeFpgaStats::default();
    }

    /// Uploads the leading gate and up rows of all `num_experts` experts of `layer`. Leaves the
    /// layer CPU-only (and uploads nothing) when its slices do not all fit in the DDR4 left.
    pub fn place_layer(
        &mut self,
        layer: usize,
        num_experts: usize,
        gate: ExpertRows<'_>,
        up: ExpertRows<'_>,
    ) -> Result<MoeFpgaPlacement, MoeFpgaError> {
        let sb = gate.sb_per_row;
        if layer >= self.layers.len() {
            return Err(MoeFpgaError::InvalidExperts("layer index out of range"));
        }
        if up.sb_per_row != sb || sb == 0 || sb > FPGA_MAX_SUPER_BLOCKS {
            return Err(MoeFpgaError::InvalidExperts(
                "gate and up rows must share a streamable super-block count",
            ));
        }
        if gate.expert_rows < gate.row_offset + self.rows
            || up.expert_rows < up.row_offset + self.rows
        {
            return Err(MoeFpgaError::InvalidExperts(
                "expert height is below the FPGA rows",
            ));
        }
        let slice_rows = 2 * self.rows;
        let slice_bytes = burst_weight_byte_len(sb, slice_rows)
            .map_err(|e| MoeFpgaError::Fpga(FpgaError::Format(e)))?
            as u64;
        let aligned = slice_bytes.next_multiple_of(fwe_backend_fpga::FPGA_DDR4_ALIGNMENT);
        let layer_bytes = aligned * num_experts as u64;
        if self
            .dev
            .ddr4_allocator_mut()
            .peek_allocate(layer_bytes)
            .is_none()
        {
            return Ok(MoeFpgaPlacement::OutOfDdr4);
        }
        let mut slices = Vec::with_capacity(num_experts);
        for expert in 0..num_experts {
            let (Some(g), Some(u)) = (gate.rows(expert, self.rows), up.rows(expert, self.rows))
            else {
                return Err(MoeFpgaError::InvalidExperts(
                    "expert rows out of range of the tensor",
                ));
            };
            self.staging.clear();
            self.staging.extend_from_slice(g);
            self.staging.extend_from_slice(u);
            slices.push(
                self.dev
                    .upload_iq4_xs_slice(&self.staging, sb, slice_rows)?,
            );
        }
        self.layers[layer] = Some(slices);
        Ok(MoeFpgaPlacement::Placed)
    }

    /// Submits one batch for `layer`: every expert in `unique_experts` against the `k` columns
    /// of `x_q8k` (`sb_per_row` blocks each). The caller runs the CPU rows `[rows..ff)` and then
    /// calls [`Self::finish`]. An error marks the split faulted.
    pub fn submit(
        &mut self,
        layer: usize,
        x_q8k: &[Q8KBlock],
        k: usize,
        unique_experts: &[usize],
    ) -> Result<FpgaBatchPending, FpgaError> {
        let res = self.submit_batch(layer, x_q8k, k, unique_experts);
        self.faulted |= res.is_err();
        res
    }

    fn submit_batch(
        &mut self,
        layer: usize,
        x_q8k: &[Q8KBlock],
        k: usize,
        unique_experts: &[usize],
    ) -> Result<FpgaBatchPending, FpgaError> {
        #[cfg(test)]
        if self.inject == Some(InjectedFault::Submit) {
            self.inject = None;
            return Err(injected_error());
        }
        let t = Instant::now();
        let slices = self
            .layers
            .get(layer)
            .and_then(Option::as_ref)
            .ok_or(FpgaError::Backend(BackendError::InvalidCapability(
                "MoE FPGA batch for a layer without slices",
            )))?;
        if k == 0 || k > self.max_k || !self.takes_experts(unique_experts.len()) {
            return Err(FpgaError::Backend(BackendError::InvalidCapability(
                "MoE FPGA batch shape exceeds the preallocated jobs",
            )));
        }
        let nb = slices[0].super_blocks_per_row();
        let columns = ColumnBatch::new(k).map_err(|_| {
            FpgaError::Backend(BackendError::InvalidCapability(
                "MoE FPGA batch column count out of range",
            ))
        })?;
        let acts = [BatchActivation::new(
            x_q8k.get(..k * nb).ok_or(FpgaError::Backend(
                BackendError::ActivationSliceLengthMismatch {
                    expected: k * nb,
                    actual: x_q8k.len(),
                },
            ))?,
            nb,
        )?];
        self.jobs.clear();
        for &exp in unique_experts {
            let slice =
                *slices
                    .get(exp)
                    .ok_or(FpgaError::Backend(BackendError::InvalidCapability(
                        "MoE FPGA expert index out of range",
                    )))?;
            self.jobs.push(BatchJob::new(slice, 0, columns));
        }
        let pending = self.dev.submit_batch(&acts, &self.jobs);
        self.stats.total_ns = self
            .stats
            .total_ns
            .saturating_add(t.elapsed().as_nanos() as u64);
        pending
    }

    /// Completes `pending` and writes intermediate rows `[0..rows)` of every slot: group `g`
    /// (expert `unique_experts[g]`, slots `group_slots[group_offsets[g]..group_offsets[g + 1]]`)
    /// reads job `g`'s results, slot `s` its column `s / top_k`. An error marks the split
    /// faulted and may leave rows `[0..rows)` of any slot partly written.
    #[allow(clippy::too_many_arguments)]
    pub fn finish(
        &mut self,
        pending: FpgaBatchPending,
        k: usize,
        group_offsets: &[usize],
        group_slots: &[usize],
        top_k: usize,
        ff: usize,
        hidden_out: &mut [f32],
    ) -> Result<(), FpgaError> {
        let res = self.finish_batch(
            pending,
            k,
            group_offsets,
            group_slots,
            top_k,
            ff,
            hidden_out,
        );
        self.faulted |= res.is_err();
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_batch(
        &mut self,
        pending: FpgaBatchPending,
        k: usize,
        group_offsets: &[usize],
        group_slots: &[usize],
        top_k: usize,
        ff: usize,
        hidden_out: &mut [f32],
    ) -> Result<(), FpgaError> {
        let t = Instant::now();
        let n_jobs = pending.jobs();
        let col_rows = 2 * self.rows;
        let used = k * col_rows;
        let mut views = Vec::with_capacity(n_jobs);
        for chunk in self.gate_up_out.chunks_mut(self.job_stride).take(n_jobs) {
            views.push(ColumnMajorOut::contiguous(&mut chunk[..used], col_rows)?);
        }
        let finished = self.dev.finish_batch(pending, &mut views);
        drop(views);
        let waited = t.elapsed().as_nanos() as u64;
        let st = finished?;
        #[cfg(test)]
        if self.inject == Some(InjectedFault::Finish) {
            self.inject = None;
            for &slot in group_slots {
                if let Some(row) = hidden_out.get_mut(slot * ff..slot * ff + self.rows) {
                    row.fill(f32::NAN);
                }
            }
            return Err(injected_error());
        }
        self.stats.xdma.saturating_add_assign(st);
        if group_offsets.len() != n_jobs + 1 {
            return Err(FpgaError::OutputLengthMismatch {
                expected: n_jobs + 1,
                actual: group_offsets.len(),
            });
        }
        for g in 0..n_jobs {
            let slots = group_slots
                .get(group_offsets[g]..group_offsets[g + 1])
                .ok_or(FpgaError::Backend(BackendError::InvalidCapability(
                    "MoE FPGA group offsets out of range",
                )))?;
            let out = &self.gate_up_out[g * self.job_stride..g * self.job_stride + used];
            moe_swiglu_merge_rows(out, self.rows, k, slots, top_k, ff, hidden_out)
                .map_err(FpgaError::Backend)?;
        }
        self.stats.batches += 1;
        self.stats.jobs += n_jobs as u64;
        self.stats.wait_ns = self.stats.wait_ns.saturating_add(waited);
        self.stats.total_ns = self
            .stats
            .total_ns
            .saturating_add(t.elapsed().as_nanos() as u64);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_backend_fpga::{FpgaBoardProfile, KCOLUMN_ENGINE_K_MAX};

    use crate::fpga_call_bench::Rng;

    #[test]
    fn placement_stops_when_card_ddr4_runs_out() -> Result<(), Box<dyn std::error::Error>> {
        let (ff, sb, experts, rows) = (64usize, 1usize, 3usize, 16usize);
        let profile = FpgaBoardProfile::kintex_ku5p(false)?;
        let mut dev =
            FpgaBackend::new_simulated_async(profile, 2 * rows, KCOLUMN_ENGINE_K_MAX, None)?;
        let slice = (2 * rows * sb * fwe_core::quant::IQ4_XS_BLOCK_BYTES) as u64;
        let layer = slice.next_multiple_of(4096) * experts as u64;
        let free = dev.ddr4_allocator_mut().remaining_bytes();
        // Page-aligned remainder that holds one and a half layers.
        let keep = (layer + layer / 2).next_multiple_of(4096);
        dev.ddr4_allocator_mut()
            .allocate((free - keep) / 4096 * 4096)
            .ok_or("pre-allocation failed")?;
        let mut split = MoeFpgaSplit::new(dev, 0.25, ff, 3, 4, 8)?;
        let w = Rng::new(9).iq4_xs_blocks(experts * ff * sb);
        let view = ExpertRows {
            blocks: &w,
            sb_per_row: sb,
            expert_rows: ff,
            row_offset: 0,
        };
        assert_eq!(
            split.place_layer(0, experts, view, view)?,
            MoeFpgaPlacement::Placed
        );
        assert_eq!(
            split.place_layer(1, experts, view, view)?,
            MoeFpgaPlacement::OutOfDdr4
        );
        assert_eq!(split.placed_layers(), 1);
        assert!(split.handles(0, 4));
        assert!(!split.handles(0, 5));
        assert!(!split.handles(1, 1));
        Ok(())
    }

    #[test]
    fn rows_round_down_to_whole_groups() {
        assert_eq!(moe_fpga_rows(512, 0.11), 56);
        assert_eq!(moe_fpga_rows(512, 0.18), 92);
        assert_eq!(moe_fpga_rows(512, 0.005), 0);
        assert_eq!(moe_fpga_rows(64, 0.25), 16);
    }
}
