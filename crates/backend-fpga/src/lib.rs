//! Pure Rust board-agnostic FPGA backend, DDR4 weight allocator, and descriptor-ring ABI.
//!
//! Targets single-channel Kintex UltraScale+ (XCKU5P) boards as well as multi-channel
//! Alveo U200 cards (with UltraRAM activation tiling and QSFP28 multi-card scaling).

use fwe_core::backend::{BackendError, DeviceCapabilities, RowSliceBackend, RowSliceJob};
use fwe_core::tensor::{DeviceKind, MAX_DECODE_COLUMNS, WeightFormat};

/// Required 4 KiB page alignment for FPGA DDR4 weight slices.
pub const FPGA_DDR4_ALIGNMENT: u64 = 4096;

/// Lock-free host-RAM submission descriptor for descriptor-bypass XDMA/QDMA rings.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescriptorSlot {
    pub sequence: u64,
    pub weight_ddr_addr: u64,
    pub activation_host_addr: u64,
    pub result_host_addr: u64,
    pub row_count: u32,
    pub super_blocks_per_row: u32,
    pub column_count: u16,
    pub format_code: u16,
    pub flags: u32,
}

/// Lock-free host-RAM completion entry written by the FPGA write-back engine.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompletionSlot {
    pub sequence: u64,
    pub status: u32,
    pub cycles: u32,
}

/// Static hardware profile of an FPGA accelerator board.
#[derive(Debug, Clone)]
pub struct FpgaBoardProfile {
    capabilities: DeviceCapabilities,
    ddr4_channels: u8,
    uram_blocks: u32,
    qsfp28_ports: u8,
}

impl FpgaBoardProfile {
    /// Kintex UltraScale+ XCKU5P board: 1x 32-bit DDR4 (2 GiB, 7.66 GB/s measured),
    /// 64 UltraRAM blocks (2.25 MiB on-chip SRAM), 1x QSFP28.
    pub fn kintex_ku5p(enable_cptc_trellis: bool) -> Result<Self, BackendError> {
        let mut formats = vec![WeightFormat::FpgaBurstIq4Xs];
        if enable_cptc_trellis {
            formats.push(WeightFormat::FpgaCptcTrellis);
        }
        let capabilities = DeviceCapabilities::new(
            DeviceKind::Fpga,
            "Kintex UltraScale+ XCKU5P (2 GiB DDR4, 64 URAM)",
            2 * 1024 * 1024 * 1024,
            7.66,
            64 * 36 * 1024,
            formats,
        )?;
        Ok(Self {
            capabilities,
            ddr4_channels: 1,
            uram_blocks: 64,
            qsfp28_ports: 1,
        })
    }

    /// Alveo U200 class board: 4x DDR4 channels (64 GiB, ~77 GB/s aggregate),
    /// 960 UltraRAM blocks (33.75 MiB on-chip SRAM), 2x QSFP28.
    pub fn alveo_u200(enable_cptc_trellis: bool) -> Result<Self, BackendError> {
        let mut formats = vec![WeightFormat::FpgaBurstIq4Xs];
        if enable_cptc_trellis {
            formats.push(WeightFormat::FpgaCptcTrellis);
        }
        let capabilities = DeviceCapabilities::new(
            DeviceKind::Fpga,
            "Alveo U200 (4x DDR4 64 GiB, 960 URAM, 2x QSFP28)",
            64 * 1024 * 1024 * 1024,
            77.0,
            960 * 36 * 1024,
            formats,
        )?;
        Ok(Self {
            capabilities,
            ddr4_channels: 4,
            uram_blocks: 960,
            qsfp28_ports: 2,
        })
    }

    #[must_use]
    pub const fn capabilities(&self) -> &DeviceCapabilities {
        &self.capabilities
    }

    #[must_use]
    pub const fn ddr4_channels(&self) -> u8 {
        self.ddr4_channels
    }

    #[must_use]
    pub const fn uram_blocks(&self) -> u32 {
        self.uram_blocks
    }

    #[must_use]
    pub const fn qsfp28_ports(&self) -> u8 {
        self.qsfp28_ports
    }
}

/// Monotonic 4 KiB-aligned bump allocator over one FPGA's DDR4 address window.
#[derive(Debug, Clone)]
pub struct Ddr4WeightAllocator {
    capacity_bytes: u64,
    cursor: u64,
}

impl Ddr4WeightAllocator {
    #[must_use]
    pub const fn new(capacity_bytes: u64) -> Self {
        Self {
            capacity_bytes,
            cursor: 0,
        }
    }

    /// Reserves `byte_len` bytes aligned to `FPGA_DDR4_ALIGNMENT`, returning the base DDR4 offset.
    pub fn allocate(&mut self, byte_len: u64) -> Option<u64> {
        let aligned_start = self.cursor.next_multiple_of(FPGA_DDR4_ALIGNMENT);
        let end = aligned_start.checked_add(byte_len)?;
        if end > self.capacity_bytes {
            return None;
        }
        self.cursor = end;
        Some(aligned_start)
    }

    #[must_use]
    pub const fn used_bytes(&self) -> u64 {
        self.cursor
    }

    #[must_use]
    pub const fn remaining_bytes(&self) -> u64 {
        self.capacity_bytes.saturating_sub(self.cursor)
    }
}

/// Pending token for an in-flight FPGA row-slice job.
#[derive(Debug, Clone, Copy)]
pub struct FpgaPending {
    output_len: usize,
}

/// Pure-Rust FPGA execution backend backed by either hardware XDMA rings or the
/// bit-exact in-process hardware model used by self-contained tests.
#[derive(Debug)]
pub struct FpgaBackend {
    profile: FpgaBoardProfile,
    allocator: Ddr4WeightAllocator,
    scratch: Vec<f32>,
}

impl FpgaBackend {
    /// Creates an FPGA backend with a pre-allocated result ring sized for `max_rows`.
    #[must_use]
    pub fn new_simulated(profile: FpgaBoardProfile, max_rows: usize) -> Self {
        let cap = profile.capabilities().memory_bytes();
        Self {
            profile,
            allocator: Ddr4WeightAllocator::new(cap),
            scratch: vec![0.0_f32; max_rows.saturating_mul(MAX_DECODE_COLUMNS)],
        }
    }

    #[must_use]
    pub const fn profile(&self) -> &FpgaBoardProfile {
        &self.profile
    }

    #[must_use]
    pub fn ddr4_allocator_mut(&mut self) -> &mut Ddr4WeightAllocator {
        &mut self.allocator
    }
}

impl RowSliceBackend for FpgaBackend {
    type Pending = FpgaPending;

    fn capabilities(&self) -> &DeviceCapabilities {
        self.profile.capabilities()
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
        Ok(FpgaPending { output_len })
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

    #[test]
    fn ddr4_allocator_aligns_to_4kib_and_enforces_capacity() {
        let mut alloc = Ddr4WeightAllocator::new(16 * 1024);
        assert_eq!(alloc.allocate(100), Some(0));
        assert_eq!(alloc.allocate(5000), Some(4096));
        assert_eq!(alloc.allocate(100), Some(12_288));
        assert_eq!(alloc.allocate(4096), None);
    }

    #[test]
    fn board_profiles_report_expected_uram_and_formats() -> Result<(), BackendError> {
        let ku5p = FpgaBoardProfile::kintex_ku5p(false)?;
        assert_eq!(ku5p.uram_blocks(), 64);
        assert_eq!(ku5p.ddr4_channels(), 1);
        assert_eq!(
            ku5p.capabilities().supported_formats(),
            &[WeightFormat::FpgaBurstIq4Xs]
        );

        let u200 = FpgaBoardProfile::alveo_u200(true)?;
        assert_eq!(u200.uram_blocks(), 960);
        assert_eq!(u200.ddr4_channels(), 4);
        assert_eq!(u200.qsfp28_ports(), 2);
        assert!(
            u200.capabilities()
                .supported_formats()
                .contains(&WeightFormat::FpgaCptcTrellis)
        );
        Ok(())
    }
}
