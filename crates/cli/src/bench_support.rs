//! Shared helpers for the `fwe bench-*` commands: deterministic payload and activation
//! synthesis plus nearest-rank percentile timing.

use fwe_core::ggml_quant::QuantType;

/// Deterministic xorshift32 source for synthetic weight payloads and activations.
pub struct XorShift(pub u32);

impl XorShift {
    pub fn new(seed: u32) -> Self {
        Self(seed)
    }

    fn step(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    pub fn next_byte(&mut self) -> u8 {
        (self.step() & 0xff) as u8
    }

    pub fn next_activation(&mut self) -> f32 {
        ((self.step() & 0xffff) as f32 / 32768.0 - 1.0) * 0.01
    }
}

/// Builds raw Q8_0 payload bytes for one matrix: xorshift quantized bytes with a valid f16
/// scale of 0.5 in every 32-element block.
pub fn synth_q8_0(
    in_dim: usize,
    out_dim: usize,
    seed: u32,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let row_bytes = QuantType::Q8_0
        .row_bytes(in_dim)
        .map_err(|e| format!("q8_0 row_bytes({in_dim}): {e:?}"))?;
    let block_bytes = QuantType::Q8_0.block_bytes();
    let mut raw = vec![0u8; out_dim * row_bytes];
    let mut fill = XorShift::new(seed);
    for row in raw.chunks_exact_mut(row_bytes) {
        for block in row.chunks_exact_mut(block_bytes) {
            for b in &mut block[2..] {
                *b = fill.next_byte();
            }
            block[0..2].copy_from_slice(&0x2c00u16.to_le_bytes());
        }
    }
    Ok(raw)
}

/// Median and 90th-percentile milliseconds of the non-empty timed calls.
pub fn summarize_ms(samples_ms: &mut [f64]) -> (f64, f64) {
    assert!(!samples_ms.is_empty());
    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let median = samples_ms[samples_ms.len() / 2];
    let p90 = samples_ms[samples_ms.len() * 9 / 10];
    (median, p90)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_payloads_have_block_scales_and_fixed_length() -> Result<(), Box<dyn std::error::Error>>
    {
        let raw = synth_q8_0(64, 3, 7)?;
        let row_bytes = QuantType::Q8_0.row_bytes(64)?;
        let block_bytes = QuantType::Q8_0.block_bytes();
        assert_eq!(raw.len(), 3 * row_bytes);
        for row in raw.chunks_exact(row_bytes) {
            for block in row.chunks_exact(block_bytes) {
                assert_eq!(&block[0..2], &0x2c00u16.to_le_bytes());
            }
        }
        assert_eq!(synth_q8_0(64, 3, 7)?, synth_q8_0(64, 3, 7)?);
        assert_ne!(synth_q8_0(64, 3, 7)?, synth_q8_0(64, 3, 8)?);
        Ok(())
    }

    #[test]
    fn percentiles_pick_median_and_p90_of_sorted_samples() {
        let mut samples = vec![3.0, 1.0, 2.0, 5.0, 4.0];
        let (median, p90) = summarize_ms(&mut samples);
        assert_eq!((median, p90), (3.0, 5.0));
    }
}
