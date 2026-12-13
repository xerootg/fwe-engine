//! Zero-allocation heterogeneous row-split matmul scheduler.

use core::fmt;

use fwe_core::backend::{BackendError, RowSliceBackend, RowSliceJob};
use fwe_core::quant::{Iq4XsBlock, Q8KBlock};
use fwe_core::tensor::{ColumnBatch, MatrixShape, RowRange};

use crate::arena::DecodeArena;

/// Executes a K-column matmul split across an asynchronous FPGA backend and host CPU backend.
///
/// The FPGA slice is submitted first so DDR4/fabric work overlaps with CPU P-core execution,
/// then both outputs are merged into column-major order with zero hot-path allocations.
#[derive(Debug, Default)]
pub struct SplitMatMulScheduler;

impl SplitMatMulScheduler {
    #[allow(clippy::too_many_arguments)]
    pub fn execute_split<C, F>(
        cpu: &mut C,
        fpga: &mut F,
        arena: &mut DecodeArena,
        shape: MatrixShape,
        fpga_rows: RowRange,
        cpu_rows: RowRange,
        columns: ColumnBatch,
        fpga_weights: &[Iq4XsBlock],
        cpu_weights: &[Iq4XsBlock],
        activations: &[Q8KBlock],
        output: &mut [f32],
    ) -> Result<(), ScheduleError>
    where
        C: RowSliceBackend,
        F: RowSliceBackend,
    {
        validate_split_args(shape, fpga_rows, cpu_rows, columns, output.len())?;
        let k = columns.get();
        let fpga_out_len = k * fpga_rows.len();
        let cpu_out_len = k * cpu_rows.len();
        let (fpga_buf, cpu_buf, _) = arena
            .split_buffers(fpga_out_len, cpu_out_len, k * shape.rows())
            .ok_or(ScheduleError::ArenaTooSmall)?;

        run_split_with_buffers(
            cpu,
            fpga,
            shape,
            fpga_rows,
            cpu_rows,
            columns,
            fpga_weights,
            cpu_weights,
            activations,
            fpga_buf,
            cpu_buf,
            output,
        )
    }

    /// Variant reading pre-quantized Q8_K activations directly from `arena.activation_q8_mut()`
    /// via disjoint field borrows (zero hot-path allocations).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_split_from_arena<C, F>(
        cpu: &mut C,
        fpga: &mut F,
        arena: &mut DecodeArena,
        shape: MatrixShape,
        fpga_rows: RowRange,
        cpu_rows: RowRange,
        columns: ColumnBatch,
        fpga_weights: &[Iq4XsBlock],
        cpu_weights: &[Iq4XsBlock],
        output: &mut [f32],
    ) -> Result<(), ScheduleError>
    where
        C: RowSliceBackend,
        F: RowSliceBackend,
    {
        validate_split_args(shape, fpga_rows, cpu_rows, columns, output.len())?;
        let k = columns.get();
        let act_len = k * shape.super_blocks_per_row();
        let fpga_out_len = k * fpga_rows.len();
        let cpu_out_len = k * cpu_rows.len();
        let (activations, fpga_buf, cpu_buf) = arena
            .split_buffers_with_activations(act_len, fpga_out_len, cpu_out_len)
            .ok_or(ScheduleError::ArenaTooSmall)?;

        run_split_with_buffers(
            cpu,
            fpga,
            shape,
            fpga_rows,
            cpu_rows,
            columns,
            fpga_weights,
            cpu_weights,
            activations,
            fpga_buf,
            cpu_buf,
            output,
        )
    }
}

fn validate_split_args(
    shape: MatrixShape,
    fpga_rows: RowRange,
    cpu_rows: RowRange,
    columns: ColumnBatch,
    output_len: usize,
) -> Result<(), ScheduleError> {
    if fpga_rows.start() != 0
        || cpu_rows.start() != fpga_rows.end()
        || cpu_rows.end() != shape.rows()
    {
        return Err(ScheduleError::DiscontiguousSplit);
    }
    let expected_out = columns.get() * shape.rows();
    if output_len != expected_out {
        return Err(ScheduleError::OutputLengthMismatch {
            expected: expected_out,
            actual: output_len,
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_split_with_buffers<C, F>(
    cpu: &mut C,
    fpga: &mut F,
    shape: MatrixShape,
    fpga_rows: RowRange,
    cpu_rows: RowRange,
    columns: ColumnBatch,
    fpga_weights: &[Iq4XsBlock],
    cpu_weights: &[Iq4XsBlock],
    activations: &[Q8KBlock],
    fpga_buf: &mut [f32],
    cpu_buf: &mut [f32],
    output: &mut [f32],
) -> Result<(), ScheduleError>
where
    C: RowSliceBackend,
    F: RowSliceBackend,
{
    let k = columns.get();
    let total_rows = shape.rows();

    // 1. Kick off FPGA first so hardware work runs concurrently with host CPU.
    let fpga_job = RowSliceJob {
        shape,
        rows: fpga_rows,
        columns,
        weight_blocks: fpga_weights,
        activation_blocks: activations,
    };
    let fpga_pending = fpga.submit_row_slice(&fpga_job)?;

    // 2. Run host CPU slice while FPGA computes.
    let cpu_job = RowSliceJob {
        shape,
        rows: cpu_rows,
        columns,
        weight_blocks: cpu_weights,
        activation_blocks: activations,
    };
    let cpu_pending = cpu.submit_row_slice(&cpu_job)?;
    cpu.finish_row_slice(cpu_pending, cpu_buf)?;

    // 3. Join FPGA completion.
    fpga.finish_row_slice(fpga_pending, fpga_buf)?;

    // 4. Scatter-free column-major merge into caller's pre-allocated output slice.
    let fpga_n = fpga_rows.len();
    let cpu_n = cpu_rows.len();
    for col in 0..k {
        let dst_base = col * total_rows;
        let f_base = col * fpga_n;
        let c_base = col * cpu_n;
        output[dst_base..dst_base + fpga_n].copy_from_slice(&fpga_buf[f_base..f_base + fpga_n]);
        output[dst_base + fpga_n..dst_base + total_rows]
            .copy_from_slice(&cpu_buf[c_base..c_base + cpu_n]);
    }

    Ok(())
}

/// Heterogeneous scheduling errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduleError {
    DiscontiguousSplit,
    OutputLengthMismatch { expected: usize, actual: usize },
    ArenaTooSmall,
    Backend(BackendError),
}

impl From<BackendError> for ScheduleError {
    fn from(value: BackendError) -> Self {
        Self::Backend(value)
    }
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DiscontiguousSplit => {
                write!(
                    f,
                    "FPGA and CPU row ranges must partition [0..rows) contiguously"
                )
            }
            Self::OutputLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "output length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::ArenaTooSmall => write!(f, "pre-allocated decode arena is too small for job"),
            Self::Backend(err) => write!(f, "backend error: {err}"),
        }
    }
}

impl std::error::Error for ScheduleError {}
