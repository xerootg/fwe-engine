//! M3 descriptor queue: many small jobs per engine start (fpga-weight-engine
//! `docs/m3-pipelined-engine.md`).
//!
//! The host writes one staging region into DDR4 (`Q_COUNT` 32-byte descriptors, then the
//! packed activation sets the batch loads), points `Q_BASE`/`Q_COUNT` at it and writes
//! `Q_CTRL.START`. The engine fetches every descriptor with one read, runs the jobs back to back
//! (the next job's reads go out while the current one drains), writes each job's row-major
//! results to its own 4 KiB-aligned region of the result arena and one completion record per
//! job. `Q_STATUS` counts finished jobs, so the host polls one register per batch.
//!
//! Activation sets: the engine has two activation halves (`ACT_SEL`). A job either loads its
//! set into a half (`LOAD`, copied from the staging region) or reuses the half as the last
//! load into it left it (resident). The engine refuses a resident job whose half holds fewer
//! super-blocks or columns than it reads ([`QueuePlan`] never emits one). It does not track
//! which data a half holds, so the planner here does: every job names its activation set, and
//! a job is resident only when its half was last loaded from the same set with at least its
//! columns. Different jobs of one set may use fewer super-blocks (`NB <= ACT_NB`) or columns.
//!
//! The queue path and the single-job CSR path share the halves. After any batch the
//! single-job path's activation cache is no longer valid (the device invalidates it).

use fwe_core::quant::{Iq4XsBlock, Q8KBlock, QK_K, vec_dot_iq4_xs_q8_k};
use fwe_core::tensor::ColumnBatch;

use crate::FpgaError;
use crate::UploadedWeightSlice;
use crate::format::{
    FPGA_AXI_BEAT_BYTES, FPGA_MAX_SUPER_BLOCKS, FPGA_ROWS_PER_GROUP, FormatError,
    activation_blob_len, pack_q8_k_activation_region,
};
use crate::job::{ColumnMajorOut, EngineJob};
use crate::xdma::{XdmaError, XdmaJobStats};

/// Queue registers (byte offsets from the engine bank, next to [`crate::xdma::reg`]).
pub mod qreg {
    pub const Q_BASE: usize = 0x080;
    pub const Q_COUNT: usize = 0x084;
    pub const Q_CTRL: usize = 0x088;
    pub const Q_STATUS: usize = 0x08C;
    pub const Q_PARAMS: usize = 0x090;
    pub const Q_ERRS: usize = 0x094;
    /// Completion record `i` is the word at `RECORDS + 4 * i`.
    pub const RECORDS: usize = 0x1000;
}

/// `Q_CTRL` bit that starts a batch.
pub const Q_CTRL_START: u32 = 1;
/// `Q_STATUS[0]`: a batch is running.
pub const Q_STATUS_BUSY: u32 = 1 << 0;
/// `Q_STATUS[1]`: the last batch finished.
pub const Q_STATUS_DONE: u32 = 1 << 1;
/// `Q_STATUS[2]`: some record of the last batch has error bits.
pub const Q_STATUS_ERR: u32 = 1 << 2;
/// `Q_STATUS[3]`: the batch was refused (`Q_BASE`/`Q_COUNT`) or its descriptor fetch failed;
/// no job ran.
pub const Q_STATUS_FETCH_ERR: u32 = 1 << 3;
/// `Q_STATUS[31:16]`: records written so far.
pub const Q_STATUS_DONE_SHIFT: u32 = 16;

/// Descriptor format version the engine reports in `Q_PARAMS[23:16]` and this host writes.
pub const QUEUE_DESC_VERSION: u32 = 1;
/// Bytes per descriptor (eight little-endian words).
pub const QUEUE_DESC_BYTES: usize = 32;

/// DDR4 staging region of a batch: descriptors, then the packed activation sets it loads.
pub const DDR4_QUEUE_STAGE: u64 = 0x7EF0_0000;
/// Bytes of [`DDR4_QUEUE_STAGE`].
pub const DDR4_QUEUE_STAGE_BYTES: usize = 0x40_0000;
/// DDR4 result arena of a batch: job `i`'s results at its 4 KiB-aligned offset.
pub const DDR4_QUEUE_RES: u64 = DDR4_QUEUE_STAGE + DDR4_QUEUE_STAGE_BYTES as u64;
/// Bytes of [`DDR4_QUEUE_RES`] (up to the single-job activation slot).
pub const DDR4_QUEUE_RES_BYTES: usize = 0xC0_0000;

const _: () = assert!(DDR4_QUEUE_RES + DDR4_QUEUE_RES_BYTES as u64 == crate::xdma::DDR4_ACT_SLOT);
const _: () = assert!(DDR4_QUEUE_STAGE == crate::xdma::DDR4_WEIGHT_REGION_END);

/// Jobs per batch the simulated transports accept (the M3 bitstream's `QDEPTH`).
pub(crate) const SIMULATED_QUEUE_DEPTH: usize = 512;

/// The engine takes result regions on 4 KiB boundaries.
const RES_ALIGN: usize = 4096;

/// Queue capability from `Q_PARAMS` (`[15:0]` depth, `[23:16]` descriptor version).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueueParams {
    depth: usize,
}

impl QueueParams {
    /// `None` on a bitstream without the queue (the register reads 0) or with a descriptor
    /// format this host does not write.
    #[must_use]
    pub const fn from_register(value: u32) -> Option<Self> {
        let depth = (value & 0xffff) as usize;
        if depth == 0 || (value >> 16) & 0xff != QUEUE_DESC_VERSION {
            return None;
        }
        Some(Self { depth })
    }

    /// Jobs one batch may hold.
    #[must_use]
    pub const fn depth(&self) -> usize {
        self.depth
    }
}

/// One completion record: `[31:16]` the job's sequence, `[7:2]` its error bits in `STATUS`
/// order (`[6]` cfg, `[5]` axi, `[4]` internal, `[3]` align, `[2]` special), `[1]` done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueueRecord(pub u32);

impl QueueRecord {
    #[must_use]
    pub const fn seq(self) -> u16 {
        (self.0 >> 16) as u16
    }

    #[must_use]
    pub const fn done(self) -> bool {
        self.0 & 2 != 0
    }

    #[must_use]
    pub const fn error_bits(self) -> u32 {
        (self.0 >> 2) & 0x3f
    }
}

/// One activation set of a batch: `columns` columns of `nb` Q8_K blocks, back to back.
#[derive(Debug, Clone, Copy)]
pub struct BatchActivation<'a> {
    blocks: &'a [Q8KBlock],
    nb: usize,
}

impl<'a> BatchActivation<'a> {
    pub fn new(blocks: &'a [Q8KBlock], nb: usize) -> Result<Self, FpgaError> {
        if nb == 0 || nb > FPGA_MAX_SUPER_BLOCKS {
            return Err(FpgaError::Format(FormatError::InvalidSuperBlockCount {
                nb,
            }));
        }
        if blocks.is_empty() || !blocks.len().is_multiple_of(nb) {
            return Err(FpgaError::Format(FormatError::InputBlockCountMismatch {
                expected: nb,
                actual: blocks.len(),
            }));
        }
        Ok(Self { blocks, nb })
    }

    #[must_use]
    pub const fn super_blocks_per_column(&self) -> usize {
        self.nb
    }

    #[must_use]
    pub const fn columns(&self) -> usize {
        self.blocks.len() / self.nb
    }
}

/// One job of a batch: `columns` columns of activation set `activation` against `slice`. The
/// job reads the first `slice.super_blocks_per_row()` blocks of each of the set's first
/// `columns` columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchJob {
    slice: UploadedWeightSlice,
    activation: usize,
    columns: usize,
}

impl BatchJob {
    #[must_use]
    pub const fn new(slice: UploadedWeightSlice, activation: usize, columns: ColumnBatch) -> Self {
        Self {
            slice,
            activation,
            columns: columns.get(),
        }
    }

    #[must_use]
    pub const fn slice(&self) -> UploadedWeightSlice {
        self.slice
    }

    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }
}

/// Why a batch cannot be planned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueuePlanError {
    Empty,
    TooManyJobs {
        jobs: usize,
        depth: usize,
    },
    UnknownActivation {
        job: usize,
        activation: usize,
    },
    /// The job reads more super-blocks or columns than its activation set has.
    ActivationTooSmall {
        job: usize,
    },
    StageOverflow {
        bytes: usize,
    },
    ResultOverflow {
        bytes: usize,
    },
}

impl core::fmt::Display for QueuePlanError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Empty => write!(f, "FPGA queue batch has no jobs"),
            Self::TooManyJobs { jobs, depth } => {
                write!(
                    f,
                    "FPGA queue batch of {jobs} jobs exceeds the queue depth {depth}"
                )
            }
            Self::UnknownActivation { job, activation } => {
                write!(
                    f,
                    "FPGA queue job {job} names activation set {activation}, which the batch lacks"
                )
            }
            Self::ActivationTooSmall { job } => write!(
                f,
                "FPGA queue job {job} reads more super-blocks or columns than its activation set has"
            ),
            Self::StageOverflow { bytes } => write!(
                f,
                "FPGA queue staging needs {bytes} bytes, region holds {DDR4_QUEUE_STAGE_BYTES}"
            ),
            Self::ResultOverflow { bytes } => write!(
                f,
                "FPGA queue results need {bytes} bytes, arena holds {DDR4_QUEUE_RES_BYTES}"
            ),
        }
    }
}

/// One encoded descriptor (field widths as the engine reads them).
///
/// Words: `w0` W_BASE, `w1` W_LEN, `w2` ACT_BASE, `w3` RES_BASE, `w4` NB `[7:0]` | ACT_NB
/// `[15:8]` | K `[23:16]` | ACT_SEL `[24]` | LOAD `[25]` (`[31:26]` zero), `w5` GROUPS `[15:0]`
/// (`[31:16]` zero), `w6` JOB_SEQ `[15:0]`, `w7` reserved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QueueDescriptor {
    pub(crate) w_base: u32,
    pub(crate) w_len: u32,
    pub(crate) act_base: u32,
    pub(crate) res_base: u32,
    pub(crate) nb: u8,
    pub(crate) act_nb: u8,
    pub(crate) k: u8,
    pub(crate) sel: bool,
    pub(crate) load: bool,
    pub(crate) groups: u16,
    pub(crate) seq: u16,
}

impl QueueDescriptor {
    pub(crate) fn encode(&self) -> [u8; QUEUE_DESC_BYTES] {
        let w4 = u32::from(self.nb)
            | (u32::from(self.act_nb) << 8)
            | (u32::from(self.k) << 16)
            | (u32::from(self.sel) << 24)
            | (u32::from(self.load) << 25);
        let words = [
            self.w_base,
            self.w_len,
            self.act_base,
            self.res_base,
            w4,
            u32::from(self.groups),
            u32::from(self.seq),
            0,
        ];
        let mut out = [0u8; QUEUE_DESC_BYTES];
        for (dst, w) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *dst = w.to_le_bytes();
        }
        out
    }

    /// Decodes a descriptor the way the engine does; `None` when reserved bits are set (the
    /// engine refuses such a job with an ERR_CFG record).
    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        let word = |i: usize| {
            u32::from_le_bytes([
                bytes[4 * i],
                bytes[4 * i + 1],
                bytes[4 * i + 2],
                bytes[4 * i + 3],
            ])
        };
        let (w4, w5) = (word(4), word(5));
        if w4 >> 26 != 0 || w5 >> 16 != 0 {
            return None;
        }
        Some(Self {
            w_base: word(0),
            w_len: word(1),
            act_base: word(2),
            res_base: word(3),
            nb: w4 as u8,
            act_nb: (w4 >> 8) as u8,
            k: (w4 >> 16) as u8,
            sel: w4 & (1 << 24) != 0,
            load: w4 & (1 << 25) != 0,
            groups: w5 as u16,
            seq: word(6) as u16,
        })
    }
}

/// Where one planned job's results sit and what it computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlannedJob {
    pub(crate) rows: usize,
    pub(crate) columns: usize,
    /// Byte offset of the job's row-major results inside the result arena.
    pub(crate) res_offset: usize,
    pub(crate) seq: u16,
    pub(crate) load: bool,
}

/// A batch laid out for the engine: the staging bytes are written by [`QueuePlan::build`] into
/// the caller's buffer; this keeps what the readback and the checks need.
#[derive(Debug, Clone, Default)]
pub(crate) struct QueuePlan {
    pub(crate) jobs: Vec<PlannedJob>,
    /// Bytes of staging (descriptors and activation sets) to write at [`DDR4_QUEUE_STAGE`].
    pub(crate) stage_len: usize,
    /// Bytes of the result arena to read back from [`DDR4_QUEUE_RES`].
    pub(crate) res_len: usize,
    /// Sum of `rows * K` (the engine's `ROWS_WR` for the batch).
    pub(crate) results: u64,
    /// Sum of weight beats (the engine's `BEATS_W` for the batch).
    pub(crate) weight_beats: u64,
    pub(crate) act_loads: u64,
}

impl QueuePlan {
    /// Validates `jobs` against the engine's per-job rules and the queue regions, assigns
    /// activation halves (a set already in a half with enough columns is reused, otherwise it
    /// loads into the half the previous job does not read), and writes the staging bytes into
    /// `stage`. Sequences run `seq_base, seq_base + 1, ...` (wrapping, 16 bits).
    pub(crate) fn build(
        acts: &[BatchActivation<'_>],
        jobs: &[BatchJob],
        job_columns: usize,
        depth: usize,
        seq_base: u16,
        stage: &mut [u8],
    ) -> Result<Self, FpgaError> {
        if jobs.is_empty() {
            return Err(FpgaError::Queue(QueuePlanError::Empty));
        }
        if jobs.len() > depth {
            return Err(FpgaError::Queue(QueuePlanError::TooManyJobs {
                jobs: jobs.len(),
                depth,
            }));
        }

        // Staging: descriptors, then every activation set at a beat-aligned offset.
        let mut act_offsets = Vec::with_capacity(acts.len());
        let mut cursor = jobs.len() * QUEUE_DESC_BYTES;
        for act in acts {
            act_offsets.push(cursor);
            let len = activation_blob_len(act.nb)? * act.columns();
            cursor = (cursor + len).next_multiple_of(FPGA_AXI_BEAT_BYTES);
        }
        let stage_len = cursor;
        if stage_len > DDR4_QUEUE_STAGE_BYTES || stage_len > stage.len() {
            return Err(FpgaError::Queue(QueuePlanError::StageOverflow {
                bytes: stage_len,
            }));
        }

        let mut plan = Self {
            jobs: Vec::with_capacity(jobs.len()),
            stage_len,
            ..Self::default()
        };
        // (activation set, columns loaded) per half.
        let mut halves: [Option<(usize, usize)>; 2] = [None, None];
        let mut prev_sel = 1usize;
        let mut res_cursor = 0usize;
        for (index, job) in jobs.iter().enumerate() {
            let act = acts.get(job.activation).ok_or(FpgaError::Queue(
                QueuePlanError::UnknownActivation {
                    job: index,
                    activation: job.activation,
                },
            ))?;
            let slice = job.slice;
            let nb = slice.super_blocks_per_row();
            if nb > act.nb || job.columns > act.columns() {
                return Err(FpgaError::Queue(QueuePlanError::ActivationTooSmall {
                    job: index,
                }));
            }
            let engine_job = EngineJob::new(
                slice.ddr_base(),
                slice.byte_len(),
                nb,
                slice.rows(),
                job.columns,
                job_columns,
            )?;

            let resident = halves.iter().position(
                |h| matches!(h, Some((a, k)) if *a == job.activation && *k >= job.columns),
            );
            let (sel, load) = match resident {
                Some(sel) => (sel, false),
                None => {
                    let sel = halves
                        .iter()
                        .position(Option::is_none)
                        .unwrap_or(prev_sel ^ 1);
                    halves[sel] = Some((job.activation, job.columns));
                    (sel, true)
                }
            };
            prev_sel = sel;

            let res_bytes = engine_job.result_read_bytes();
            let res_offset = res_cursor;
            res_cursor = (res_cursor + res_bytes).next_multiple_of(RES_ALIGN);
            if res_cursor > DDR4_QUEUE_RES_BYTES {
                return Err(FpgaError::Queue(QueuePlanError::ResultOverflow {
                    bytes: res_cursor,
                }));
            }

            let seq = seq_base.wrapping_add(index as u16);
            let desc = QueueDescriptor {
                w_base: slice.ddr_base() as u32,
                w_len: slice.byte_len() as u32,
                act_base: (DDR4_QUEUE_STAGE + act_offsets[job.activation] as u64) as u32,
                res_base: (DDR4_QUEUE_RES + res_offset as u64) as u32,
                nb: nb as u8,
                act_nb: act.nb as u8,
                k: job.columns as u8,
                sel: sel == 1,
                load,
                groups: (slice.rows() / FPGA_ROWS_PER_GROUP) as u16,
                seq,
            };
            let at = index * QUEUE_DESC_BYTES;
            stage[at..at + QUEUE_DESC_BYTES].copy_from_slice(&desc.encode());

            plan.results += engine_job.result_count() as u64;
            plan.weight_beats += u64::from(engine_job.weight_beats());
            plan.act_loads += u64::from(load);
            plan.jobs.push(PlannedJob {
                rows: slice.rows(),
                columns: job.columns,
                res_offset,
                seq,
                load,
            });
        }
        plan.res_len = res_cursor;
        // The engine's BEATS_W and ROWS_WR are 32-bit batch counters. They cannot wrap here: the 12 MiB
        // result arena holds at most 3 Mi results, and a weight row streams at most 128 * 136 / 32 = 544
        // beats, so a batch that fits the arena streams under 1.8 G beats (the test below checks one).

        for (act, &offset) in acts.iter().zip(&act_offsets) {
            pack_q8_k_activation_region(act.blocks, act.nb, &mut stage[offset..])?;
        }
        Ok(plan)
    }

    /// Transposes every job's row-major results (from the result arena `raw`) into its
    /// column-major output view.
    pub(crate) fn scatter(
        &self,
        raw: &[u8],
        outputs: &mut [ColumnMajorOut<'_>],
    ) -> Result<(), FpgaError> {
        if outputs.len() != self.jobs.len() {
            return Err(FpgaError::OutputLengthMismatch {
                expected: self.jobs.len(),
                actual: outputs.len(),
            });
        }
        if raw.len() < self.res_len {
            return Err(FpgaError::Format(FormatError::InputByteLengthMismatch {
                expected: self.res_len,
                actual: raw.len(),
            }));
        }
        for (job, out) in self.jobs.iter().zip(outputs.iter_mut()) {
            out.check_shape(job.rows, job.columns)?;
        }
        for (job, out) in self.jobs.iter().zip(outputs.iter_mut()) {
            let bytes = &raw[job.res_offset..job.res_offset + job.rows * job.columns * 4];
            out.scatter_row_major(bytes, job.columns);
        }
        Ok(())
    }
}

/// In-process model of a batch for the simulated transports. It runs the batch from the
/// staging bytes exactly as the engine reads them (descriptor decode, the engine's refusal
/// rules for resident halves, activation blobs unpacked from the staged region) and writes
/// row-major results into `raw` (the result arena), so a wrong descriptor or half assignment
/// fails here as it would on hardware.
pub(crate) fn simulate_queue(
    slices: &[(UploadedWeightSlice, Vec<Iq4XsBlock>)],
    stage: &[u8],
    count: usize,
    raw: &mut [u8],
) -> Result<XdmaJobStats, FpgaError> {
    let mut halves: [Option<(usize, usize, Vec<Q8KBlock>)>; 2] = [None, None];
    let mut stats = XdmaJobStats::default();
    for index in 0..count {
        let at = index * QUEUE_DESC_BYTES;
        let fault = |bits: u32| {
            FpgaError::Xdma(XdmaError::QueueJobFault {
                index,
                record: (bits << 2) | 2,
            })
        };
        let desc = QueueDescriptor::decode(&stage[at..at + QUEUE_DESC_BYTES]).ok_or(fault(0x10))?;
        let nb = usize::from(desc.nb);
        let k = usize::from(desc.k);
        let rows = usize::from(desc.groups) * FPGA_ROWS_PER_GROUP;
        let half = usize::from(desc.sel);
        let (_, weights) = slices
            .iter()
            .find(|(h, _)| {
                h.ddr_base() == u64::from(desc.w_base)
                    && h.byte_len() == u64::from(desc.w_len)
                    && h.super_blocks_per_row() == nb
                    && h.rows() == rows
            })
            .ok_or(fault(0x10))?;
        if desc.load {
            let act_nb = usize::from(desc.act_nb);
            if act_nb < nb {
                return Err(fault(0x10));
            }
            let blob = activation_blob_len(act_nb)?;
            let base = (u64::from(desc.act_base) - DDR4_QUEUE_STAGE) as usize;
            let mut blocks = Vec::with_capacity(k * act_nb);
            for c in 0..k {
                let col = stage
                    .get(base + c * blob..base + (c + 1) * blob)
                    .ok_or(fault(0x10))?;
                for j in 0..act_nb {
                    let mut qs = [0i8; QK_K];
                    for (q, &b) in qs.iter_mut().zip(&col[j * QK_K..(j + 1) * QK_K]) {
                        *q = b as i8;
                    }
                    let s = QK_K * act_nb + 4 * j;
                    let d = f32::from_le_bytes([col[s], col[s + 1], col[s + 2], col[s + 3]]);
                    blocks.push(Q8KBlock::from_parts(d, qs).map_err(FormatError::Quant)?);
                }
            }
            halves[half] = Some((act_nb, k, blocks));
            stats.act_loads += 1;
        }
        let Some((act_nb, loaded_k, blocks)) = &halves[half] else {
            return Err(fault(0x10));
        };
        if *act_nb < nb || *loaded_k < k {
            return Err(fault(0x10));
        }
        let res = (u64::from(desc.res_base) - DDR4_QUEUE_RES) as usize;
        for (r, w_row) in weights.chunks_exact(nb).enumerate() {
            for c in 0..k {
                let a = &blocks[c * act_nb..c * act_nb + nb];
                let v = vec_dot_iq4_xs_q8_k(w_row, a).map_err(FormatError::Quant)?;
                let o = res + (r * k + c) * 4;
                raw[o..o + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        stats.jobs += 1;
        stats.rows_written += (rows * k) as u64;
        stats.beats_written += u64::from(desc.w_len) / FPGA_AXI_BEAT_BYTES as u64;
    }
    stats.polls = 1;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::burst_weight_byte_len;

    fn slice(ddr_base: u64, rows: usize, nb: usize) -> UploadedWeightSlice {
        UploadedWeightSlice {
            ddr_base,
            byte_len: burst_weight_byte_len(nb, rows).unwrap_or(0) as u64,
            rows,
            super_blocks_per_row: nb,
        }
    }

    fn act_blocks(n: usize) -> Vec<Q8KBlock> {
        vec![Q8KBlock::zero(); n]
    }

    fn k(n: usize) -> ColumnBatch {
        ColumnBatch::new(n).unwrap_or_else(|_| unreachable!())
    }

    #[test]
    fn descriptor_words_match_the_engine_layout() {
        let d = QueueDescriptor {
            w_base: 0x1234_5000,
            w_len: 0x0001_1000,
            act_base: 0x7EF0_0400,
            res_base: 0x7F30_2000,
            nb: 8,
            act_nb: 20,
            k: 3,
            sel: true,
            load: true,
            groups: 0x0201,
            seq: 0xBEEF,
        };
        let bytes = d.encode();
        let word = |i: usize| {
            u32::from_le_bytes([
                bytes[4 * i],
                bytes[4 * i + 1],
                bytes[4 * i + 2],
                bytes[4 * i + 3],
            ])
        };
        assert_eq!(word(0), 0x1234_5000);
        assert_eq!(word(1), 0x0001_1000);
        assert_eq!(word(2), 0x7EF0_0400);
        assert_eq!(word(3), 0x7F30_2000);
        assert_eq!(word(4), 8 | (20 << 8) | (3 << 16) | (1 << 24) | (1 << 25));
        assert_eq!(word(5), 0x0201);
        assert_eq!(word(6), 0xBEEF);
        assert_eq!(word(7), 0);
        assert_eq!(QueueDescriptor::decode(&bytes), Some(d));

        // Reserved bits make the engine refuse the job; decode mirrors that.
        let mut bad = bytes;
        bad[19] |= 0x04; // w4 bit 26
        assert_eq!(QueueDescriptor::decode(&bad), None);
        let mut bad = bytes;
        bad[22] = 1; // w5 bit 16
        assert_eq!(QueueDescriptor::decode(&bad), None);
    }

    #[test]
    fn params_and_records_decode() {
        assert_eq!(QueueParams::from_register(0), None);
        assert_eq!(QueueParams::from_register(0x0002_0200), None);
        assert_eq!(
            QueueParams::from_register(0x0001_0200).map(|p| p.depth()),
            Some(512)
        );
        let r = QueueRecord(0x1234_0042);
        assert_eq!(r.seq(), 0x1234);
        assert!(r.done());
        assert_eq!(r.error_bits(), 0x10);
    }

    #[test]
    fn plan_assigns_halves_offsets_and_rejects_bad_batches() -> Result<(), FpgaError> {
        let a = act_blocks(2 * 8);
        let b = act_blocks(8);
        let c = act_blocks(8);
        let acts = [
            BatchActivation::new(&a, 8)?,
            BatchActivation::new(&b, 8)?,
            BatchActivation::new(&c, 8)?,
        ];
        let s = slice(0, 2048, 8);
        let jobs = [
            BatchJob::new(s, 0, k(1)), // load A into half 0
            BatchJob::new(s, 1, k(1)), // load B into half 1
            BatchJob::new(s, 2, k(1)), // load C: not into half 1, which the previous job reads
            BatchJob::new(s, 2, k(1)), // resident C
            BatchJob::new(s, 1, k(1)), // resident B
            BatchJob::new(s, 0, k(2)), // load A (2 columns) into the half job 4 does not read
        ];
        let mut stage = vec![0u8; DDR4_QUEUE_STAGE_BYTES];
        let plan = QueuePlan::build(&acts, &jobs, 4, 512, 0xFFFE, &mut stage)?;
        let descs: Vec<QueueDescriptor> = (0..jobs.len())
            .filter_map(|i| QueueDescriptor::decode(&stage[i * 32..i * 32 + 32]))
            .collect();
        let sel_load: Vec<(bool, bool)> = descs.iter().map(|d| (d.sel, d.load)).collect();
        assert_eq!(
            sel_load,
            [
                (false, true),
                (true, true),
                (false, true),
                (false, false),
                (true, false),
                (false, true)
            ]
        );
        assert_eq!(plan.act_loads, 4);
        let seqs: Vec<u16> = descs.iter().map(|d| d.seq).collect();
        assert_eq!(seqs, [0xFFFE, 0xFFFF, 0, 1, 2, 3]);
        // Activation sets follow the descriptors, beat-aligned; results are 4 KiB apart.
        let blob = activation_blob_len(8)? as u32;
        let base = DDR4_QUEUE_STAGE as u32 + 6 * 32;
        assert_eq!(descs[0].act_base, base);
        assert_eq!(descs[1].act_base, base + 2 * blob);
        assert_eq!(descs[2].act_base, base + 3 * blob);
        for (i, d) in descs.iter().enumerate() {
            assert_eq!(d.res_base, DDR4_QUEUE_RES as u32 + (i as u32) * 8192);
            assert_eq!(d.groups, 512);
        }
        assert_eq!(plan.res_len, 5 * 8192 + 16384);
        assert_eq!(plan.results, 7 * 2048);

        let mut bad = |jobs: &[BatchJob], depth: usize| {
            QueuePlan::build(&acts, jobs, 4, depth, 0, &mut stage).map(|_| ())
        };
        assert!(matches!(
            bad(&[], 512),
            Err(FpgaError::Queue(QueuePlanError::Empty))
        ));
        assert!(matches!(
            bad(&jobs, 5),
            Err(FpgaError::Queue(QueuePlanError::TooManyJobs {
                jobs: 6,
                depth: 5
            }))
        ));
        assert!(matches!(
            bad(&[BatchJob::new(s, 3, k(1))], 512),
            Err(FpgaError::Queue(QueuePlanError::UnknownActivation {
                job: 0,
                activation: 3
            }))
        ));
        assert!(matches!(
            bad(&[BatchJob::new(s, 1, k(2))], 512),
            Err(FpgaError::Queue(QueuePlanError::ActivationTooSmall {
                job: 0
            }))
        ));
        assert!(matches!(
            bad(&[BatchJob::new(slice(0, 4, 9), 0, k(1))], 512),
            Err(FpgaError::Queue(QueuePlanError::ActivationTooSmall {
                job: 0
            }))
        ));
        // More than K_MAX columns per job is the engine's rule (EngineJob).
        assert!(matches!(
            QueuePlan::build(&acts, &[BatchJob::new(s, 0, k(2))], 1, 512, 0, &mut stage),
            Err(FpgaError::Xdma(XdmaError::JobColumnsOutOfRange { .. }))
        ));
        // 12 MiB of results at most: 2048 rows x 4 columns is 32 KiB per job.
        let wide = act_blocks(4 * 8);
        let wide_acts = [BatchActivation::new(&wide, 8)?];
        let many = vec![BatchJob::new(s, 0, k(4)); 385];
        assert!(matches!(
            QueuePlan::build(&wide_acts, &many, 4, 512, 0, &mut stage),
            Err(FpgaError::Queue(QueuePlanError::ResultOverflow { .. }))
        ));
        assert!(QueuePlan::build(&wide_acts, &many[..384], 4, 512, 0, &mut stage).is_ok());
        // 40 jobs of 65,536 x NB 128 (10 MiB of results) stay inside the 32-bit counters.
        let big_act = act_blocks(128);
        let big_acts = [BatchActivation::new(&big_act, 128)?];
        let big = vec![BatchJob::new(slice(0, 65_536, 128), 0, k(1)); 40];
        let plan = QueuePlan::build(&big_acts, &big, 4, 512, 0, &mut stage)?;
        assert!(plan.weight_beats < u64::from(u32::MAX));
        Ok(())
    }
}
