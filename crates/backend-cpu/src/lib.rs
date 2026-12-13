//! Host CPU backend executing K-column IQ4_XS x Q8_K row slices.
//!
//! Owns the CPU-tiled weight layout and matches `fwe_core::quant::vec_dot_iq4_xs_q8_k`
//! bit-for-bit across single-column and multi-column (MTP / n-gram) passes.

use fwe_core::backend::{BackendError, DeviceCapabilities, RowSliceBackend, RowSliceJob};
use fwe_core::tensor::{DeviceKind, MAX_DECODE_COLUMNS, WeightFormat};

/// Pending completion token for `CpuBackend`.
#[derive(Debug, Clone, Copy)]
pub struct CpuPending {
    output_len: usize,
}

/// Zero-allocation host CPU matmul backend with pre-allocated output scratch.
#[derive(Debug)]
pub struct CpuBackend {
    capabilities: DeviceCapabilities,
    scratch: Vec<f32>,
}

impl CpuBackend {
    /// Creates a host CPU backend sized once for `max_rows` and up to `MAX_DECODE_COLUMNS`.
    pub fn new(
        name: impl Into<String>,
        memory_bytes: u64,
        sustained_bandwidth_gbps: f64,
        l3_cache_bytes: usize,
        max_rows: usize,
    ) -> Result<Self, BackendError> {
        let capabilities = DeviceCapabilities::new(
            DeviceKind::Cpu,
            name,
            memory_bytes,
            sustained_bandwidth_gbps,
            l3_cache_bytes,
            vec![WeightFormat::CpuTiledIq4Xs],
        )?;
        Ok(Self {
            capabilities,
            scratch: vec![0.0_f32; max_rows.saturating_mul(MAX_DECODE_COLUMNS)],
        })
    }

    /// Static capabilities for the standard workstation host profile (no scratch allocation).
    pub fn host_ddr5_capabilities() -> Result<DeviceCapabilities, BackendError> {
        DeviceCapabilities::new(
            DeviceKind::Cpu,
            "Host CPU (AVX2/AVX-VNNI DDR5)",
            32 * 1024 * 1024 * 1024,
            70.0,
            25 * 1024 * 1024,
            vec![WeightFormat::CpuTiledIq4Xs],
        )
    }

    /// Standard workstation host profile (dual-channel DDR5, 8 P-core saturation).
    pub fn host_ddr5_profile(max_rows: usize) -> Result<Self, BackendError> {
        let capabilities = Self::host_ddr5_capabilities()?;
        Ok(Self {
            capabilities,
            scratch: vec![0.0_f32; max_rows.saturating_mul(MAX_DECODE_COLUMNS)],
        })
    }
}

impl RowSliceBackend for CpuBackend {
    type Pending = CpuPending;

    fn capabilities(&self) -> &DeviceCapabilities {
        &self.capabilities
    }

    fn submit_row_slice(&mut self, job: &RowSliceJob<'_>) -> Result<Self::Pending, BackendError> {
        let output_len = job.output_len();
        if output_len > self.scratch.len() {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: self.scratch.len(),
                actual: output_len,
            });
        }
        job.eval_reference(&mut self.scratch[..output_len])?;
        Ok(CpuPending { output_len })
    }

    fn finish_row_slice(
        &mut self,
        pending: Self::Pending,
        output: &mut [f32],
    ) -> Result<(), BackendError> {
        if output.len() != pending.output_len {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: pending.output_len,
                actual: output.len(),
            });
        }
        output.copy_from_slice(&self.scratch[..pending.output_len]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_core::quant::{Iq4XsBlock, Q8KBlock, QK_K, vec_dot_iq4_xs_q8_k};
    use fwe_core::tensor::{ColumnBatch, MatrixShape, RowRange};

    #[test]
    fn cpu_backend_matches_core_reference_across_k_columns()
    -> Result<(), Box<dyn std::error::Error>> {
        let shape = MatrixShape::new(4, 512)?;
        let rows = RowRange::new(0, 4, 4)?;
        let cols = ColumnBatch::new(3)?;

        let mut weights = Vec::new();
        for r in 0..4 {
            for sb in 0..2 {
                let mut qs = [0u8; 128];
                for (i, b) in qs.iter_mut().enumerate() {
                    *b = (((i + r * 5 + sb * 13) & 0x0f) as u8)
                        | ((((i * 3 + r + sb) & 0x0f) as u8) << 4);
                }
                weights.push(Iq4XsBlock::from_parts(
                    0x3c00,
                    0xaaaa,
                    [0x21, 0x32, 0x10, 0x43],
                    qs,
                ));
            }
        }

        let mut acts = Vec::new();
        for c in 0..3 {
            for sb in 0..2 {
                let mut f = [0.0_f32; QK_K];
                for (i, v) in f.iter_mut().enumerate() {
                    *v = (((i + c * 17 + sb * 7) as f32) - 100.0) * 0.02;
                }
                acts.push(Q8KBlock::quantize(&f)?);
            }
        }

        let mut backend = CpuBackend::host_ddr5_profile(16)?;
        let job = RowSliceJob {
            shape,
            rows,
            columns: cols,
            weight_blocks: &weights,
            activation_blocks: &acts,
        };
        let pending = backend.submit_row_slice(&job)?;
        let mut out = vec![0.0_f32; 12];
        backend.finish_row_slice(pending, &mut out)?;

        for col in 0..3 {
            for row in 0..4 {
                let expected = vec_dot_iq4_xs_q8_k(
                    &weights[row * 2..(row + 1) * 2],
                    &acts[col * 2..(col + 1) * 2],
                )?;
                assert_eq!(out[col * 4 + row].to_bits(), expected.to_bits());
            }
        }
        Ok(())
    }
}
