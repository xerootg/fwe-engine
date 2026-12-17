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
    CTRL_START_LOAD_ACT, CTRL_START_REUSE_ACT, DDR4_ACT_SLOT, DDR4_ACT_SLOT_BYTES, DDR4_RES_SLOT,
    DDR4_RES_SLOT_BYTES, DDR4_WEIGHT_REGION_END, XdmaError, XdmaJobStats, reg,
};

/// Host-side ceiling on columns per job: the most `FPGA_MAX_SUPER_BLOCKS` activation blobs the
/// fixed DDR4 activation slot holds. The engine's own `K_MAX` is usually lower.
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
                addr: DDR4_ACT_SLOT,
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

/// Writes `job`'s configuration, its `K`, the sequence number and `START` (with `LOAD_ACT` when
/// `load_act`). The caller has already staged the activation region and result slot.
pub fn program_job<R: EngineRegisters>(
    regs: &mut R,
    shadow: &mut RegisterShadow,
    job: &EngineJob,
    seq: u32,
    load_act: bool,
) {
    shadow.write(regs, reg::W_BASE, job.w_base);
    shadow.write(regs, reg::W_LEN, job.w_len);
    shadow.write(regs, reg::NB, job.nb);
    shadow.write(regs, reg::GROUPS, job.groups);
    shadow.write(regs, reg::ACT_SEL, 0);
    shadow.write(regs, reg::ACT_BASE, DDR4_ACT_SLOT as u32);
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

/// Copies a job's row-major results (`raw[(r * K + c) * 4..]`, little-endian `f32`) into the
/// column-major `out[c * rows + r]` layout the backend returns.
pub fn scatter_row_major_results(
    raw: &[u8],
    n_rows: usize,
    columns: usize,
    out: &mut [f32],
) -> Result<(), XdmaError> {
    let count = n_rows
        .checked_mul(columns)
        .ok_or(FormatError::SizeOverflow)?;
    if out.len() != count {
        return Err(XdmaError::OutputLengthMismatch {
            expected: count,
            actual: out.len(),
        });
    }
    let raw_len = count.checked_mul(4).ok_or(FormatError::SizeOverflow)?;
    let Some(raw) = raw.get(..raw_len) else {
        return Err(XdmaError::Format(FormatError::InputByteLengthMismatch {
            expected: raw_len,
            actual: raw.len(),
        }));
    };
    let (floats, _) = raw.as_chunks::<4>();
    for (r, row) in floats.chunks_exact(columns).enumerate() {
        for (c, bytes) in row.iter().enumerate() {
            out[c * n_rows + r] = f32::from_le_bytes(*bytes);
        }
    }
    Ok(())
}

/// Runs `k` activation columns (`act_blocks`, `k * nb` blocks) against one `n_rows` slice as
/// `ceil(k / width)` engine jobs of up to `width = chunk_columns(job_columns, n_rows)` columns,
/// writing column-major results into `out[c * n_rows + r]` and summing the job counters.
///
/// `run_job(columns_acts, columns_out)` executes one job; `columns_out` is the contiguous
/// column-major block for those columns.
pub(crate) fn run_column_chunks<F>(
    job_columns: usize,
    nb: usize,
    n_rows: usize,
    act_blocks: &[Q8KBlock],
    out: &mut [f32],
    mut run_job: F,
) -> Result<XdmaJobStats, FpgaError>
where
    F: FnMut(&[Q8KBlock], &mut [f32]) -> Result<XdmaJobStats, FpgaError>,
{
    if nb == 0 || act_blocks.is_empty() || !act_blocks.len().is_multiple_of(nb) {
        return Err(FpgaError::Format(FormatError::InputBlockCountMismatch {
            expected: nb,
            actual: act_blocks.len(),
        }));
    }
    let k = act_blocks.len() / nb;
    let expected_out = k.checked_mul(n_rows).ok_or(FormatError::SizeOverflow)?;
    if out.len() != expected_out {
        return Err(FpgaError::OutputLengthMismatch {
            expected: expected_out,
            actual: out.len(),
        });
    }
    let width = chunk_columns(job_columns, n_rows)?;
    let mut total = XdmaJobStats::default();
    for (acts, dst) in act_blocks
        .chunks(width * nb)
        .zip(out.chunks_mut(width * n_rows))
    {
        total.saturating_add_assign(run_job(acts, dst)?);
    }
    Ok(total)
}

/// In-process model of one engine job for the simulated transports: computes every
/// `(row, column)` with the reference `vec_dot_iq4_xs_q8_k` (the engine's bit-exact order),
/// lays the results out row-major as the engine writes them to DDR4, and reads them back
/// through `scatter_row_major_results` exactly like the hardware path.
pub(crate) fn simulate_job(
    weight_blocks: &[Iq4XsBlock],
    nb: usize,
    n_rows: usize,
    act_blocks: &[Q8KBlock],
    job_columns: usize,
    out: &mut [f32],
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
    let k = job.columns();
    let mut raw = vec![0u8; job.result_read_bytes()];
    for (r, w_row) in weight_blocks.chunks_exact(nb).enumerate() {
        for (c, a_col) in act_blocks.chunks_exact(nb).enumerate() {
            let v = vec_dot_iq4_xs_q8_k(w_row, a_col).map_err(FormatError::Quant)?;
            let at = (r * k + c) * 4;
            raw[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    scatter_row_major_results(&raw, n_rows, k, out)?;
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

        program_job(&mut regs, &mut shadow, &job(4)?, 7, true);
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
        program_job(&mut regs, &mut shadow, &job(4)?, 8, false);
        assert_eq!(
            regs.take(),
            vec![
                (reg::K, 4),
                (reg::JOB_SEQ, 8),
                (reg::CTRL, CTRL_START_REUSE_ACT)
            ]
        );

        // K = 1 is written explicitly too (a killed process may have left K > 1).
        program_job(&mut regs, &mut shadow, &job(1)?, 9, true);
        assert_eq!(
            regs.take(),
            vec![
                (reg::K, 1),
                (reg::JOB_SEQ, 9),
                (reg::CTRL, CTRL_START_LOAD_ACT)
            ]
        );

        shadow.invalidate();
        program_job(&mut regs, &mut shadow, &job(2)?, 10, false);
        let full = regs.take();
        assert_eq!(full.len(), 11);
        assert_eq!(full[8], (reg::K, 2));
        Ok(())
    }

    #[test]
    fn row_major_results_transpose_to_column_major() -> Result<(), XdmaError> {
        let rows = 5;
        for k in 1..=4usize {
            let mut raw = vec![0u8; rows * k * 4 + 32];
            for r in 0..rows {
                for c in 0..k {
                    let v = (r * 10 + c) as f32;
                    raw[(r * k + c) * 4..(r * k + c + 1) * 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            let mut out = vec![f32::NAN; rows * k];
            scatter_row_major_results(&raw, rows, k, &mut out)?;
            for c in 0..k {
                for r in 0..rows {
                    assert_eq!(out[c * rows + r].to_bits(), ((r * 10 + c) as f32).to_bits());
                }
            }
        }
        let mut short = vec![0.0_f32; 3];
        assert!(scatter_row_major_results(&[0u8; 64], 2, 2, &mut short).is_err());
        let mut out = vec![0.0_f32; 8];
        assert!(scatter_row_major_results(&[0u8; 16], 4, 2, &mut out).is_err());
        Ok(())
    }
}
