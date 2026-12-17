//! `FWE1` K-column engine job: validated geometry, the BAR0 register write sequence, and the
//! row-major result layout.
//!
//! One job streams one weight slice from DDR4 once and computes `K` activation columns against
//! it (`K = 1..=K_MAX`, K_MAX read from `PARAMS2[7:0]`; a bitstream without the K-column engine
//! reads `PARAMS2 = 0` and runs `K = 1` only). The host contract:
//! - Column `c`'s activation blob sits at `ACT_BASE + c * activation_blob_len(nb)`; `LOAD_ACT`
//!   copies all `K` blobs into the engine's per-column activation buffers.
//! - Results are row-major: row `r`, column `c` at float index `r * K + c` from `RES_BASE`, and
//!   `ROWS_WR` counts results (`rows * K`).
//! - The `K` register is sticky across jobs and processes and is latched at `START`, so the host
//!   writes it before every job, outside the configuration shadow cache: another process may
//!   have changed it since this one last wrote it. On a bitstream without the register the write
//!   is ignored.

use fwe_core::quant::{Iq4XsBlock, Q8KBlock, vec_dot_iq4_xs_q8_k};

use crate::FpgaError;
use crate::format::{FPGA_AXI_BEAT_BYTES, FPGA_ROWS_PER_GROUP, FormatError, activation_blob_len};
use crate::xdma::{
    ActSlot, CTRL_START_LOAD_ACT, CTRL_START_REUSE_ACT, DDR4_ACT_BASE, DDR4_ACT_SLOT_BYTES,
    DDR4_RES_SLOT, DDR4_RES_SLOT_BYTES, DDR4_WEIGHT_REGION_END, XdmaError, XdmaJobStats, reg,
};

/// Host-side ceiling on columns per job: the most `FPGA_MAX_SUPER_BLOCKS` activation blobs one
/// DDR4 activation staging slot holds. The engine's own `K_MAX` is usually lower.
pub const FPGA_MAX_JOB_COLUMNS: usize = DDR4_ACT_SLOT_BYTES / crate::FPGA_ACT_BLOB_MAX_BYTES;

/// `K_MAX` of the Kintex K-column engine bitstream; simulated transports model this engine.
pub const KCOLUMN_ENGINE_K_MAX: usize = 4;

// That engine's widest activation region (K_MAX blobs at NB = 128, 133,120 bytes) must fit.
const _: () = assert!(KCOLUMN_ENGINE_K_MAX <= FPGA_MAX_JOB_COLUMNS);

/// Columns per job the engine accepts, from the `PARAMS2` register value.
///
/// `PARAMS2[7:0]` is `K_MAX`; `0` (a bitstream without the K-column engine) means one column.
/// Values above `FPGA_MAX_JOB_COLUMNS` are capped there because the host activation slot could
/// not stage more blobs.
#[must_use]
pub const fn job_columns_from_params2(params2: u32) -> usize {
    let k_max = (params2 & 0xff) as usize;
    if k_max == 0 {
        1
    } else if k_max > FPGA_MAX_JOB_COLUMNS {
        FPGA_MAX_JOB_COLUMNS
    } else {
        k_max
    }
}

/// Widest job (in columns) that fits both the engine (`job_columns`) and the DDR4 result slot
/// for an `n_rows` slice. `k` columns are then issued as `ceil(k / width)` jobs.
pub fn chunk_columns(job_columns: usize, n_rows: usize) -> Result<usize, XdmaError> {
    if n_rows == 0 {
        return Err(XdmaError::Format(FormatError::ZeroRows));
    }
    // `n_rows * width * 4` bytes; the slot is a whole number of AXI beats, so any float count
    // that fits also fits after rounding up to the next beat.
    let by_slot = DDR4_RES_SLOT_BYTES / 4 / n_rows;
    if by_slot == 0 {
        return Err(XdmaError::ResultExceedsSlot {
            rows: n_rows,
            max_bytes: DDR4_RES_SLOT_BYTES,
        });
    }
    Ok(job_columns.clamp(1, FPGA_MAX_JOB_COLUMNS).min(by_slot))
}

/// Validated geometry of one K-column engine job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineJob {
    w_base: u32,
    w_len: u32,
    nb: u32,
    groups: u32,
    columns: u32,
    n_rows: usize,
}

impl EngineJob {
    /// Checks a job against the engine's region and size rules (the `CHK3` checks of the
    /// engine, which would otherwise end the job with an error bit instead of results).
    pub fn new(
        weight_ddr_base: u64,
        weight_bytes: u64,
        nb: usize,
        n_rows: usize,
        columns: usize,
        job_columns: usize,
    ) -> Result<Self, XdmaError> {
        let bad_weights = || XdmaError::InvalidDdrAddress {
            addr: weight_ddr_base,
            len: usize::try_from(weight_bytes).unwrap_or(usize::MAX),
        };
        let expected_w_len = crate::format::burst_weight_byte_len(nb, n_rows)? as u64;
        if weight_bytes != expected_w_len
            || !weight_ddr_base.is_multiple_of(FPGA_AXI_BEAT_BYTES as u64)
        {
            return Err(bad_weights());
        }
        let w_end = weight_ddr_base
            .checked_add(weight_bytes)
            .ok_or_else(bad_weights)?;
        if w_end > DDR4_WEIGHT_REGION_END {
            return Err(bad_weights());
        }
        if columns == 0 || columns > job_columns.min(FPGA_MAX_JOB_COLUMNS) {
            return Err(XdmaError::JobColumnsOutOfRange {
                columns,
                job_columns,
            });
        }
        let act_bytes = activation_blob_len(nb)?
            .checked_mul(columns)
            .ok_or(FormatError::SizeOverflow)?;
        if act_bytes > DDR4_ACT_SLOT_BYTES {
            return Err(XdmaError::InvalidDdrAddress {
                addr: DDR4_ACT_BASE,
                len: act_bytes,
            });
        }
        let result_bytes = n_rows
            .checked_mul(columns)
            .and_then(|f| f.checked_mul(4))
            .and_then(|b| b.checked_next_multiple_of(FPGA_AXI_BEAT_BYTES))
            .ok_or(XdmaError::ResultExceedsSlot {
                rows: n_rows,
                max_bytes: DDR4_RES_SLOT_BYTES,
            })?;
        if result_bytes > DDR4_RES_SLOT_BYTES {
            return Err(XdmaError::ResultExceedsSlot {
                rows: n_rows,
                max_bytes: DDR4_RES_SLOT_BYTES,
            });
        }
        Ok(Self {
            w_base: u32::try_from(weight_ddr_base).map_err(|_| bad_weights())?,
            w_len: u32::try_from(weight_bytes).map_err(|_| bad_weights())?,
            nb: u32::try_from(nb).map_err(|_| FormatError::SizeOverflow)?,
            groups: u32::try_from(n_rows / FPGA_ROWS_PER_GROUP)
                .map_err(|_| FormatError::SizeOverflow)?,
            columns: u32::try_from(columns).map_err(|_| FormatError::SizeOverflow)?,
            n_rows,
        })
    }

    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns as usize
    }

    #[must_use]
    pub const fn super_blocks_per_row(&self) -> usize {
        self.nb as usize
    }

    /// Results the engine writes and counts in `ROWS_WR` (`rows * K`).
    #[must_use]
    pub const fn result_count(&self) -> usize {
        self.n_rows * self.columns as usize
    }

    /// Bytes to read back from the result slot (results rounded up to whole AXI beats).
    #[must_use]
    pub const fn result_read_bytes(&self) -> usize {
        (self.result_count() * 4).next_multiple_of(FPGA_AXI_BEAT_BYTES)
    }

    /// Weight beats the engine streams (`BEATS_W`), independent of `K`.
    #[must_use]
    pub const fn weight_beats(&self) -> u32 {
        self.w_len / FPGA_AXI_BEAT_BYTES as u32
    }
}

/// Sink for 32-bit engine register writes (byte offsets relative to the engine bank).
pub trait EngineRegisters {
    fn write_engine_reg(&mut self, reg_offset: usize, value: u32);
}

/// Number of 32-bit registers in the configuration window `0x000..0x040`.
const SHADOW_REGS: usize = 0x40 / 4;

/// Last values written to the job configuration registers, so unchanged ones are not rewritten
/// over PCIe. `K` is deliberately not shadowed (see the module docs).
#[derive(Debug, Clone, Default)]
pub struct RegisterShadow {
    values: [u32; SHADOW_REGS],
    valid: bool,
}

impl RegisterShadow {
    /// Forgets every cached value so the next job rewrites the whole configuration.
    pub const fn invalidate(&mut self) {
        self.valid = false;
    }

    fn write<R: EngineRegisters>(&mut self, regs: &mut R, reg_offset: usize, value: u32) {
        let slot = reg_offset / 4;
        if self.valid && self.values[slot] == value {
            return;
        }
        regs.write_engine_reg(reg_offset, value);
        self.values[slot] = value;
    }
}

/// Writes `job`'s configuration (reading activation buffer `act`, whose staging slot is the
/// `LOAD_ACT` source), its `K`, the sequence number and `START` (with `LOAD_ACT` when
/// `load_act`). The caller has already staged the activation region and result slot.
pub fn program_job<R: EngineRegisters>(
    regs: &mut R,
    shadow: &mut RegisterShadow,
    job: &EngineJob,
    act: ActSlot,
    seq: u32,
    load_act: bool,
) {
    shadow.write(regs, reg::W_BASE, job.w_base);
    shadow.write(regs, reg::W_LEN, job.w_len);
    shadow.write(regs, reg::NB, job.nb);
    shadow.write(regs, reg::GROUPS, job.groups);
    shadow.write(regs, reg::ACT_SEL, act.act_sel());
    // Staging slots sit below the 2 GiB result slot, so the address fits the 32-bit register.
    shadow.write(regs, reg::ACT_BASE, act.ddr_base() as u32);
    shadow.write(regs, reg::ACT_NB, job.nb);
    shadow.write(regs, reg::RES_BASE, DDR4_RES_SLOT as u32);
    shadow.valid = true;
    regs.write_engine_reg(reg::K, job.columns);
    regs.write_engine_reg(reg::JOB_SEQ, seq);
    regs.write_engine_reg(
        reg::CTRL,
        if load_act {
            CTRL_START_LOAD_ACT
        } else {
            CTRL_START_REUSE_ACT
        },
    );
}

/// Byte alignment of each job's readback inside a batch's host result buffer, so every C2H
/// transfer lands on a page boundary.
const READBACK_JOB_ALIGN: usize = 4096;

/// How a `columns`-wide batch over an `n_rows` slice splits into engine jobs, and where each
/// job's row-major readback sits in the host result buffer.
///
/// Jobs are `width = chunk_columns(job_columns, n_rows)` columns wide (the last may be
/// narrower). Job `i` covers columns `[i * width, min(columns, (i + 1) * width))` and its
/// results (`rows * job_columns` floats, row-major as the engine writes them) start at byte
/// `i * job_stride`, a page-aligned stride that holds a full-width job read back in whole AXI
/// beats. The submit side (which runs the jobs) and the finish side (which transposes the
/// readback into the caller's columns) both derive the layout from this one type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BatchLayout {
    n_rows: usize,
    columns: usize,
    width: usize,
    job_stride: usize,
}

impl BatchLayout {
    pub(crate) fn new(
        job_columns: usize,
        n_rows: usize,
        columns: usize,
    ) -> Result<Self, XdmaError> {
        let width = chunk_columns(job_columns, n_rows)?;
        if columns == 0 {
            return Err(XdmaError::JobColumnsOutOfRange {
                columns,
                job_columns,
            });
        }
        let job_stride = n_rows
            .checked_mul(width)
            .and_then(|f| f.checked_mul(4))
            .and_then(|b| b.checked_next_multiple_of(READBACK_JOB_ALIGN))
            .ok_or(FormatError::SizeOverflow)?;
        Ok(Self {
            n_rows,
            columns,
            width,
            job_stride,
        })
    }

    /// Host result buffer bytes that hold the readback of any batch of up to `max_columns`
    /// columns over up to `max_rows` rows: every job's stride is at most its own results plus
    /// one alignment page, and the last job's stride may cover columns the batch does not
    /// have (at most `FPGA_MAX_JOB_COLUMNS - 1` of them).
    pub(crate) fn readback_capacity(max_rows: usize, max_columns: usize) -> Option<usize> {
        let floats = max_columns
            .checked_add(FPGA_MAX_JOB_COLUMNS)?
            .checked_mul(max_rows)?;
        floats
            .checked_mul(4)?
            .checked_add(max_columns.checked_mul(READBACK_JOB_ALIGN)?)
    }

    #[must_use]
    pub(crate) const fn n_rows(&self) -> usize {
        self.n_rows
    }

    #[must_use]
    pub(crate) const fn columns(&self) -> usize {
        self.columns
    }

    /// Engine jobs the batch runs as.
    #[must_use]
    pub(crate) const fn jobs(&self) -> usize {
        self.columns.div_ceil(self.width)
    }

    /// Bytes of host result buffer the batch's readback occupies.
    #[must_use]
    pub(crate) const fn readback_bytes(&self) -> usize {
        self.jobs() * self.job_stride
    }

    /// `(first_column, job_columns, readback_offset)` of job `index`.
    const fn job(&self, index: usize) -> (usize, usize, usize) {
        let first = index * self.width;
        let cols = if self.columns - first < self.width {
            self.columns - first
        } else {
            self.width
        };
        (first, cols, index * self.job_stride)
    }
}

/// Caller-owned column-major destination for one batch: column `c` of `rows` results occupies
/// `data[c * stride .. c * stride + rows]`. A stride above `rows` lets the FPGA rows of a
/// row-split projection land directly in their final place inside the full output columns.
#[derive(Debug)]
pub struct ColumnMajorOut<'a> {
    data: &'a mut [f32],
    rows: usize,
    columns: usize,
    stride: usize,
}

impl<'a> ColumnMajorOut<'a> {
    /// `columns` columns of `rows` results, `stride` floats apart, inside `data`.
    pub fn strided(
        data: &'a mut [f32],
        rows: usize,
        columns: usize,
        stride: usize,
    ) -> Result<Self, FpgaError> {
        let needed = columns
            .checked_sub(1)
            .and_then(|c| c.checked_mul(stride))
            .and_then(|o| o.checked_add(rows));
        match needed {
            Some(needed) if rows > 0 && stride >= rows && needed <= data.len() => Ok(Self {
                data,
                rows,
                columns,
                stride,
            }),
            _ => Err(FpgaError::InvalidOutputView {
                rows,
                columns,
                stride,
                len: data.len(),
            }),
        }
    }

    /// Densely packed columns of `rows` results (`data.len()` must be a multiple of `rows`).
    pub fn contiguous(data: &'a mut [f32], rows: usize) -> Result<Self, FpgaError> {
        if rows == 0 || !data.len().is_multiple_of(rows) {
            return Err(FpgaError::InvalidOutputView {
                rows,
                columns: 0,
                stride: rows,
                len: data.len(),
            });
        }
        let columns = data.len() / rows;
        Self::strided(data, rows, columns, rows)
    }

    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// Results this view holds (`rows * columns`).
    #[must_use]
    pub const fn result_count(&self) -> usize {
        self.rows * self.columns
    }

    /// Fails with `OutputLengthMismatch` unless the view is exactly `rows x columns`.
    pub(crate) const fn check_shape(&self, rows: usize, columns: usize) -> Result<(), FpgaError> {
        if self.rows == rows && self.columns == columns {
            Ok(())
        } else {
            Err(FpgaError::OutputLengthMismatch {
                expected: rows * columns,
                actual: self.result_count(),
            })
        }
    }

    /// Copies densely packed column-major `values` (`rows * columns`) into the view.
    pub(crate) fn copy_from_contiguous(&mut self, values: &[f32]) -> Result<(), FpgaError> {
        if values.len() != self.result_count() {
            return Err(FpgaError::OutputLengthMismatch {
                expected: self.result_count(),
                actual: values.len(),
            });
        }
        for (c, src) in values.chunks_exact(self.rows).enumerate() {
            let at = c * self.stride;
            self.data[at..at + self.rows].copy_from_slice(src);
        }
        Ok(())
    }
}

/// Transposes a batch's row-major readback (`raw`, laid out by `layout`) straight into the
/// caller's column-major destination: job `i`'s row `r`, column `c` (little-endian `f32` at
/// `offset_i + (r * job_columns_i + c) * 4`) lands at `out[(first_i + c) * stride + r]`.
pub(crate) fn scatter_batch(
    layout: &BatchLayout,
    raw: &[u8],
    out: &mut ColumnMajorOut<'_>,
) -> Result<(), FpgaError> {
    out.check_shape(layout.n_rows, layout.columns)?;
    if raw.len() < layout.readback_bytes() {
        return Err(FpgaError::Format(FormatError::InputByteLengthMismatch {
            expected: layout.readback_bytes(),
            actual: raw.len(),
        }));
    }
    let n_rows = layout.n_rows;
    let stride = out.stride;
    for index in 0..layout.jobs() {
        let (first, cols, offset) = layout.job(index);
        let (floats, _) = raw[offset..offset + n_rows * cols * 4].as_chunks::<4>();
        let dst = &mut out.data[first * stride..];
        for (r, row) in floats.chunks_exact(cols).enumerate() {
            for (c, bytes) in row.iter().enumerate() {
                dst[c * stride + r] = f32::from_le_bytes(*bytes);
            }
        }
    }
    Ok(())
}

/// Runs a batch (`act_blocks`, `layout.columns() * nb` blocks) as `layout.jobs()` engine jobs,
/// each reading its row-major results back into its own region of `raw`, and sums the job
/// counters.
///
/// `run_job(job_acts, job_raw)` executes one job; `job_raw` is that job's readback region.
pub(crate) fn run_column_chunks<F>(
    layout: &BatchLayout,
    nb: usize,
    act_blocks: &[Q8KBlock],
    raw: &mut [u8],
    mut run_job: F,
) -> Result<XdmaJobStats, FpgaError>
where
    F: FnMut(&[Q8KBlock], &mut [u8]) -> Result<XdmaJobStats, FpgaError>,
{
    let expected_acts = layout
        .columns
        .checked_mul(nb)
        .ok_or(FormatError::SizeOverflow)?;
    if nb == 0 || act_blocks.len() != expected_acts {
        return Err(FpgaError::Format(FormatError::InputBlockCountMismatch {
            expected: expected_acts,
            actual: act_blocks.len(),
        }));
    }
    if raw.len() < layout.readback_bytes() {
        return Err(FpgaError::OutputLengthMismatch {
            expected: layout.readback_bytes(),
            actual: raw.len(),
        });
    }
    let mut total = XdmaJobStats::default();
    for index in 0..layout.jobs() {
        let (first, cols, offset) = layout.job(index);
        let acts = &act_blocks[first * nb..(first + cols) * nb];
        let job_raw = &mut raw[offset..offset + layout.job_stride];
        total.saturating_add_assign(run_job(acts, job_raw)?);
    }
    Ok(total)
}

/// In-process model of one engine job for the simulated transports: computes every
/// `(row, column)` with the reference `vec_dot_iq4_xs_q8_k` (the engine's bit-exact order) and
/// writes the results row-major into `raw` exactly as the engine writes them to DDR4, so the
/// readback goes through the same `scatter_batch` as the hardware path.
pub(crate) fn simulate_job(
    weight_blocks: &[Iq4XsBlock],
    nb: usize,
    n_rows: usize,
    act_blocks: &[Q8KBlock],
    job_columns: usize,
    raw: &mut [u8],
) -> Result<XdmaJobStats, FpgaError> {
    let weight_bytes = crate::format::burst_weight_byte_len(nb, n_rows)? as u64;
    if weight_blocks.len() != n_rows * nb || nb == 0 || !act_blocks.len().is_multiple_of(nb) {
        return Err(FpgaError::Format(FormatError::InputBlockCountMismatch {
            expected: n_rows * nb,
            actual: weight_blocks.len(),
        }));
    }
    let job = EngineJob::new(
        0,
        weight_bytes,
        nb,
        n_rows,
        act_blocks.len() / nb,
        job_columns,
    )?;
    if raw.len() < job.result_read_bytes() {
        return Err(FpgaError::OutputLengthMismatch {
            expected: job.result_read_bytes(),
            actual: raw.len(),
        });
    }
    let k = job.columns();
    for (r, w_row) in weight_blocks.chunks_exact(nb).enumerate() {
        for (c, a_col) in act_blocks.chunks_exact(nb).enumerate() {
            let v = vec_dot_iq4_xs_q8_k(w_row, a_col).map_err(FormatError::Quant)?;
            let at = (r * k + c) * 4;
            raw[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    Ok(XdmaJobStats {
        jobs: 1,
        cycles: 0,
        beats_written: u64::from(job.weight_beats()),
        rows_written: job.result_count() as u64,
        act_loads: 1,
        polls: 1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct RegisterLog {
        writes: Vec<(usize, u32)>,
    }

    impl EngineRegisters for RegisterLog {
        fn write_engine_reg(&mut self, reg_offset: usize, value: u32) {
            self.writes.push((reg_offset, value));
        }
    }

    impl RegisterLog {
        fn take(&mut self) -> Vec<(usize, u32)> {
            core::mem::take(&mut self.writes)
        }
    }

    fn job(columns: usize) -> Result<EngineJob, XdmaError> {
        let nb = 20;
        let rows = 64;
        EngineJob::new(
            0x1000,
            crate::format::burst_weight_byte_len(nb, rows)? as u64,
            nb,
            rows,
            columns,
            4,
        )
    }

    #[test]
    fn params2_decodes_k_max_and_treats_zero_as_one_column() {
        assert_eq!(job_columns_from_params2(0), 1);
        assert_eq!(job_columns_from_params2(4), 4);
        assert_eq!(job_columns_from_params2(0xdead_0004), 4);
        assert_eq!(job_columns_from_params2(0xff), FPGA_MAX_JOB_COLUMNS);
    }

    #[test]
    fn chunk_width_is_bounded_by_engine_and_result_slot() -> Result<(), XdmaError> {
        assert_eq!(chunk_columns(4, 2264)?, 4);
        assert_eq!(chunk_columns(1, 2264)?, 1);
        // 65,536 result floats per slot: 20,000 rows fit three columns, 65,536 rows fit one.
        assert_eq!(chunk_columns(4, 20_000)?, 3);
        assert_eq!(chunk_columns(4, 65_536)?, 1);
        assert!(matches!(
            chunk_columns(4, 65_540),
            Err(XdmaError::ResultExceedsSlot { .. })
        ));
        assert!(chunk_columns(4, 0).is_err());
        Ok(())
    }

    #[test]
    fn engine_job_rejects_k_outside_engine_range_and_oversized_results() -> Result<(), XdmaError> {
        assert_eq!(job(4)?.result_count(), 256);
        assert_eq!(job(3)?.result_read_bytes(), 768);
        assert!(matches!(
            job(0),
            Err(XdmaError::JobColumnsOutOfRange { columns: 0, .. })
        ));
        assert!(matches!(
            job(5),
            Err(XdmaError::JobColumnsOutOfRange { columns: 5, .. })
        ));
        let rows = 32_768;
        let w_len = crate::format::burst_weight_byte_len(1, rows)? as u64;
        assert!(EngineJob::new(0, w_len, 1, rows, 2, 4).is_ok());
        assert!(matches!(
            EngineJob::new(0, w_len, 1, rows, 3, 4),
            Err(XdmaError::ResultExceedsSlot { .. })
        ));
        Ok(())
    }

    #[test]
    fn k_is_written_before_every_start_even_when_config_is_cached() -> Result<(), XdmaError> {
        let mut regs = RegisterLog::default();
        let mut shadow = RegisterShadow::default();

        program_job(&mut regs, &mut shadow, &job(4)?, ACT0, 7, true);
        let first = regs.take();
        assert_eq!(first.len(), 11);
        assert_eq!(
            &first[8..],
            &[
                (reg::K, 4),
                (reg::JOB_SEQ, 7),
                (reg::CTRL, CTRL_START_LOAD_ACT)
            ]
        );

        // Same geometry and K: the shadow skips the configuration, never K.
        program_job(&mut regs, &mut shadow, &job(4)?, ACT0, 8, false);
        assert_eq!(
            regs.take(),
            vec![
                (reg::K, 4),
                (reg::JOB_SEQ, 8),
                (reg::CTRL, CTRL_START_REUSE_ACT)
            ]
        );

        // K = 1 is written explicitly too (a killed process may have left K > 1).
        program_job(&mut regs, &mut shadow, &job(1)?, ACT0, 9, true);
        assert_eq!(
            regs.take(),
            vec![
                (reg::K, 1),
                (reg::JOB_SEQ, 9),
                (reg::CTRL, CTRL_START_LOAD_ACT)
            ]
        );

        shadow.invalidate();
        program_job(&mut regs, &mut shadow, &job(2)?, ACT0, 10, false);
        let full = regs.take();
        assert_eq!(full.len(), 11);
        assert_eq!(full[8], (reg::K, 2));
        Ok(())
    }

    const ACT0: ActSlot = ActSlot::ALL[0];

    #[test]
    fn switching_activation_slot_rewrites_only_act_sel_and_act_base() -> Result<(), XdmaError> {
        let mut regs = RegisterLog::default();
        let mut shadow = RegisterShadow::default();
        let [a0, a1] = ActSlot::ALL;
        assert_eq!((a0.act_sel(), a0.ddr_base()), (0, DDR4_ACT_BASE));
        assert_eq!(
            (a1.act_sel(), a1.ddr_base()),
            (1, DDR4_ACT_BASE + DDR4_ACT_SLOT_BYTES as u64)
        );
        // Slot 1's staging region ends exactly where the result slot starts (no overlap).
        assert_eq!(a1.ddr_base() + DDR4_ACT_SLOT_BYTES as u64, DDR4_RES_SLOT);

        program_job(&mut regs, &mut shadow, &job(4)?, a0, 1, true);
        let first = regs.take();
        assert!(first.contains(&(reg::ACT_SEL, 0)));
        assert!(first.contains(&(reg::ACT_BASE, DDR4_ACT_BASE as u32)));

        program_job(&mut regs, &mut shadow, &job(4)?, a1, 2, true);
        assert_eq!(
            regs.take(),
            vec![
                (reg::ACT_SEL, 1),
                (reg::ACT_BASE, a1.ddr_base() as u32),
                (reg::K, 4),
                (reg::JOB_SEQ, 2),
                (reg::CTRL, CTRL_START_LOAD_ACT)
            ]
        );
        program_job(&mut regs, &mut shadow, &job(4)?, a0, 3, false);
        assert_eq!(
            regs.take(),
            vec![
                (reg::ACT_SEL, 0),
                (reg::ACT_BASE, DDR4_ACT_BASE as u32),
                (reg::K, 4),
                (reg::JOB_SEQ, 3),
                (reg::CTRL, CTRL_START_REUSE_ACT)
            ]
        );
        // The widest engine job's region fits one staging slot.
        let widest = crate::format::activation_blob_len(crate::FPGA_MAX_SUPER_BLOCKS)?
            * KCOLUMN_ENGINE_K_MAX;
        assert!(widest <= DDR4_ACT_SLOT_BYTES);
        Ok(())
    }

    #[test]
    fn batch_readback_scatters_into_strided_columns() -> Result<(), FpgaError> {
        let rows = 5;
        let stride = 9;
        for job_columns in 1..=4usize {
            for k in 1..=7usize {
                let layout = BatchLayout::new(job_columns, rows, k)?;
                assert_eq!(layout.jobs(), k.div_ceil(job_columns));
                let cap =
                    BatchLayout::readback_capacity(rows, 7).ok_or(FormatError::SizeOverflow)?;
                assert!(layout.readback_bytes() <= cap);
                let mut raw = vec![0u8; layout.readback_bytes()];
                for index in 0..layout.jobs() {
                    let (first, cols, offset) = layout.job(index);
                    assert_eq!(offset % READBACK_JOB_ALIGN, 0);
                    for r in 0..rows {
                        for c in 0..cols {
                            let v = (r * 10 + first + c) as f32;
                            let at = offset + (r * cols + c) * 4;
                            raw[at..at + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                }
                let mut data = vec![f32::NAN; (k - 1) * stride + rows + 2];
                let mut out = ColumnMajorOut::strided(&mut data, rows, k, stride)?;
                scatter_batch(&layout, &raw, &mut out)?;
                for (i, v) in data.iter().enumerate() {
                    let (c, r) = (i / stride, i % stride);
                    if c < k && r < rows {
                        assert_eq!(v.to_bits(), ((r * 10 + c) as f32).to_bits());
                    } else {
                        // Gaps between columns and the tail are never written.
                        assert!(v.is_nan());
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn output_views_reject_shapes_that_do_not_fit() -> Result<(), FpgaError> {
        let mut data = vec![0.0_f32; 20];
        assert!(ColumnMajorOut::strided(&mut data, 5, 3, 7).is_ok());
        assert!(ColumnMajorOut::strided(&mut data, 5, 3, 8).is_err());
        assert!(ColumnMajorOut::strided(&mut data, 5, 2, 4).is_err());
        assert!(ColumnMajorOut::strided(&mut data, 0, 1, 1).is_err());
        assert!(ColumnMajorOut::strided(&mut data, 5, 0, 5).is_err());
        assert_eq!(ColumnMajorOut::contiguous(&mut data, 5)?.columns(), 4);
        assert!(ColumnMajorOut::contiguous(&mut data, 6).is_err());
        let view = ColumnMajorOut::contiguous(&mut data, 4)?;
        assert!(view.check_shape(4, 5).is_ok());
        assert!(matches!(
            view.check_shape(5, 4),
            Err(FpgaError::OutputLengthMismatch {
                expected: 20,
                actual: 20
            })
        ));
        let layout = BatchLayout::new(4, 4, 5)?;
        let mut short = ColumnMajorOut::contiguous(&mut data, 4)?;
        assert!(scatter_batch(&layout, &[0u8; 64], &mut short).is_err());
        Ok(())
    }
}
