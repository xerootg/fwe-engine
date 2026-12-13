//! Pre-allocated heap-boxed scratch arena for zero-allocation decode execution.

use fwe_core::config::ModelConfig;
use fwe_core::quant::{Q8KBlock, QK_K};
use fwe_core::tensor::MAX_DECODE_COLUMNS;

/// Pre-allocated activation and split-output scratch buffers owned by the runtime.
///
/// Always allocated on the heap (`Box<DecodeArena>`) at startup so debug builds never
/// blow thread stacks and hot decode iterations allocate zero bytes.
#[derive(Debug)]
pub struct DecodeArena {
    max_columns: usize,
    max_rows: usize,
    activation_q8: Vec<Q8KBlock>,
    fpga_output: Vec<f32>,
    cpu_output: Vec<f32>,
    merged_output: Vec<f32>,
}

impl DecodeArena {
    /// Allocates a heap-boxed scratch arena sized once for the entire model.
    #[must_use]
    pub fn new_boxed(model: &ModelConfig) -> Box<Self> {
        let max_cols = model.hidden_size().max(model.intermediate_size());
        let max_rows = model.hidden_size().max(model.intermediate_size());
        let max_super_blocks = max_cols.div_ceil(QK_K);
        let max_elems = MAX_DECODE_COLUMNS * max_rows;
        Box::new(Self {
            max_columns: MAX_DECODE_COLUMNS,
            max_rows,
            activation_q8: vec![Q8KBlock::zero(); MAX_DECODE_COLUMNS * max_super_blocks],
            fpga_output: vec![0.0_f32; max_elems],
            cpu_output: vec![0.0_f32; max_elems],
            merged_output: vec![0.0_f32; max_elems],
        })
    }

    #[must_use]
    pub const fn max_columns(&self) -> usize {
        self.max_columns
    }

    #[must_use]
    pub const fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// Borrows mutable scratch slices for one split-row K-column matmul without allocating.
    pub fn split_buffers(
        &mut self,
        fpga_len: usize,
        cpu_len: usize,
        total_len: usize,
    ) -> Option<(&mut [f32], &mut [f32], &mut [f32])> {
        if fpga_len > self.fpga_output.len()
            || cpu_len > self.cpu_output.len()
            || total_len > self.merged_output.len()
        {
            return None;
        }
        Some((
            &mut self.fpga_output[..fpga_len],
            &mut self.cpu_output[..cpu_len],
            &mut self.merged_output[..total_len],
        ))
    }

    #[must_use]
    pub fn activation_q8_mut(&mut self) -> &mut [Q8KBlock] {
        &mut self.activation_q8
    }

    /// Returns disjoint borrows of pre-quantized `activation_q8` alongside mutable FPGA/CPU
    /// output buffers so `SplitMatMulScheduler` runs with zero hot-path allocations.
    pub fn split_buffers_with_activations(
        &mut self,
        act_len: usize,
        fpga_len: usize,
        cpu_len: usize,
    ) -> Option<(&[Q8KBlock], &mut [f32], &mut [f32])> {
        if act_len > self.activation_q8.len()
            || fpga_len > self.fpga_output.len()
            || cpu_len > self.cpu_output.len()
        {
            return None;
        }
        Some((
            &self.activation_q8[..act_len],
            &mut self.fpga_output[..fpga_len],
            &mut self.cpu_output[..cpu_len],
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_allocates_on_heap_safely_in_debug_mode() -> Result<(), Box<dyn std::error::Error>> {
        let model = ModelConfig::qwen3_8_27b()?;
        let mut arena = DecodeArena::new_boxed(&model);
        assert_eq!(arena.max_columns(), MAX_DECODE_COLUMNS);
        assert_eq!(arena.max_rows(), model.intermediate_size());
        let (f, c, m) = arena
            .split_buffers(1024, 4096, 5120)
            .ok_or("expected arena slice")?;
        assert_eq!(f.len(), 1024);
        assert_eq!(c.len(), 4096);
        assert_eq!(m.len(), 5120);
        Ok(())
    }
}
