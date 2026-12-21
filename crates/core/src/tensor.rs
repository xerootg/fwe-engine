//! Hardware-native weight format identifiers, device kinds, and validated matrix slices.

use core::fmt;
use core::num::NonZeroUsize;

use crate::quant::{IQ4_XS_BLOCK_BYTES, QK_K};

/// Maximum column width supported natively by decode-once, speculative, and FPGA K-column kernels.
pub const MAX_DECODE_COLUMNS: usize = 8;

/// Maximum column batch width supported for prompt prefill (tiled in `MAX_DECODE_COLUMNS`
/// micro-panels per weight row so DDR5 weight reads are amortized across 64 tokens with zero
/// register spills or extra GPU staging VRAM). 64 also doubles the mean routed-expert group
/// size of a MoE prefill chunk, which is what pushes the grouped kernels to their
/// decode-once plateau.
pub const MAX_BATCH_COLUMNS: usize = 64;

/// Target execution device class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    Cpu,
    Cuda,
    Hip,
    Fpga,
}

impl DeviceKind {
    /// Returns `true` when this device class represents a GPU backend (`Cuda` or `Hip`).
    #[must_use]
    pub const fn is_gpu(self) -> bool {
        match self {
            Self::Cuda | Self::Hip => true,
            Self::Cpu | Self::Fpga => false,
        }
    }
}

/// Hardware-native packed weight format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeightFormat {
    /// Cache-line-aligned, SIMD-tiled IQ4_XS for AVX2 / AVX-VNNI decode-once CPU kernels.
    CpuTiledIq4Xs,
    /// 128-byte coalesced, warp-striped 4-bit layout for Ampere Tensor Core execution.
    GpuWarpIq4Xs,
    /// DDR4-burst-aligned IQ4_XS layout for FPGA AXI read masters.
    FpgaBurstIq4Xs,
    /// Dense 2–3 bit CPTC trellis weights decoded at line rate in FPGA fabric.
    FpgaCptcTrellis,
}

impl WeightFormat {
    /// Returns `true` when `device` belongs to the hardware class that natively executes this
    /// packed format.
    #[must_use]
    pub const fn matches_device(self, device: DeviceKind) -> bool {
        match (self, device) {
            (Self::CpuTiledIq4Xs, DeviceKind::Cpu) => true,
            (Self::CpuTiledIq4Xs, DeviceKind::Cuda | DeviceKind::Hip | DeviceKind::Fpga) => false,
            (Self::GpuWarpIq4Xs, DeviceKind::Cuda | DeviceKind::Hip) => true,
            (Self::GpuWarpIq4Xs, DeviceKind::Cpu | DeviceKind::Fpga) => false,
            (Self::FpgaBurstIq4Xs | Self::FpgaCptcTrellis, DeviceKind::Fpga) => true,
            (
                Self::FpgaBurstIq4Xs | Self::FpgaCptcTrellis,
                DeviceKind::Cpu | DeviceKind::Cuda | DeviceKind::Hip,
            ) => false,
        }
    }

    /// Required byte alignment for mapped weight blobs in this format.
    #[must_use]
    pub const fn required_alignment(self) -> usize {
        match self {
            Self::CpuTiledIq4Xs => 64,
            Self::GpuWarpIq4Xs => 128,
            Self::FpgaBurstIq4Xs | Self::FpgaCptcTrellis => 4096,
        }
    }

    /// Exact byte length of one encoded row with `cols` elements, if fixed-width.
    pub fn row_bytes(self, cols: usize) -> Result<usize, TensorError> {
        if cols == 0 || !cols.is_multiple_of(QK_K) {
            return Err(TensorError::UnalignedDimension {
                cols,
                required_multiple: QK_K,
            });
        }
        let super_blocks = cols / QK_K;
        match self {
            Self::CpuTiledIq4Xs | Self::GpuWarpIq4Xs | Self::FpgaBurstIq4Xs => {
                Ok(super_blocks * IQ4_XS_BLOCK_BYTES)
            }
            // 2 bits/weight payload plus per-row 4-byte f32 scale; rounded to 32-byte AXI beat.
            Self::FpgaCptcTrellis => {
                let raw = (cols / 4) + 4;
                Ok(raw.next_multiple_of(32))
            }
        }
    }
}

/// Functional role of a weight tensor in the Qwen3.8 transformer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorRole {
    TokenEmbedding,
    FullAttentionProjection,
    LinearAttentionProjection,
    FfnGate,
    FfnUp,
    FfnDown,
    OutputHead,
    MtpProjection,
}

/// Validated two-dimensional matrix dimensions `(rows, cols)` where `cols` is super-block aligned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MatrixShape {
    rows: NonZeroUsize,
    cols: NonZeroUsize,
}

impl MatrixShape {
    /// Creates a validated matrix shape whose inner dimension `cols` is a positive multiple of `QK_K`.
    pub fn new(rows: usize, cols: usize) -> Result<Self, TensorError> {
        let rows = NonZeroUsize::new(rows).ok_or(TensorError::ZeroDimension("rows"))?;
        let cols = NonZeroUsize::new(cols).ok_or(TensorError::ZeroDimension("cols"))?;
        if !cols.get().is_multiple_of(QK_K) {
            return Err(TensorError::UnalignedDimension {
                cols: cols.get(),
                required_multiple: QK_K,
            });
        }
        Ok(Self { rows, cols })
    }

    #[must_use]
    pub const fn rows(self) -> usize {
        self.rows.get()
    }

    #[must_use]
    pub const fn cols(self) -> usize {
        self.cols.get()
    }

    #[must_use]
    pub const fn super_blocks_per_row(self) -> usize {
        self.cols.get() / QK_K
    }
}

/// Validated half-open row slice `[start, end)` within a matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowRange {
    start: usize,
    end: usize,
}

impl RowRange {
    /// Constructs a validated non-empty row range inside `total_rows`.
    pub fn new(start: usize, end: usize, total_rows: usize) -> Result<Self, TensorError> {
        if start >= end || end > total_rows {
            return Err(TensorError::InvalidRowRange {
                start,
                end,
                total_rows,
            });
        }
        Ok(Self { start, end })
    }

    #[must_use]
    pub const fn start(self) -> usize {
        self.start
    }

    #[must_use]
    pub const fn end(self) -> usize {
        self.end
    }

    #[must_use]
    pub const fn len(self) -> usize {
        self.end - self.start
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.start == self.end
    }
}

/// Validated column batch count (`1..=MAX_BATCH_COLUMNS`), covering decode, MTP, and prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ColumnBatch(usize);

impl ColumnBatch {
    /// Validates a column batch width `k` in `1..=MAX_BATCH_COLUMNS`.
    pub fn new(columns: usize) -> Result<Self, TensorError> {
        if columns == 0 || columns > MAX_BATCH_COLUMNS {
            return Err(TensorError::InvalidColumnBatch {
                columns,
                max: MAX_BATCH_COLUMNS,
            });
        }
        Ok(Self(columns))
    }

    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Tensor validation errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    ZeroDimension(&'static str),
    UnalignedDimension {
        cols: usize,
        required_multiple: usize,
    },
    InvalidRowRange {
        start: usize,
        end: usize,
        total_rows: usize,
    },
    InvalidColumnBatch {
        columns: usize,
        max: usize,
    },
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension(name) => write!(f, "tensor dimension `{name}` must be non-zero"),
            Self::UnalignedDimension {
                cols,
                required_multiple,
            } => write!(
                f,
                "inner dimension {cols} must be a multiple of {required_multiple}"
            ),
            Self::InvalidRowRange {
                start,
                end,
                total_rows,
            } => write!(
                f,
                "invalid row range [{start}..{end}) for matrix with {total_rows} rows"
            ),
            Self::InvalidColumnBatch { columns, max } => {
                write!(f, "column batch {columns} outside valid range 1..={max}")
            }
        }
    }
}

impl std::error::Error for TensorError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_format_row_bytes_match_spec() -> Result<(), TensorError> {
        assert_eq!(WeightFormat::CpuTiledIq4Xs.row_bytes(5120)?, 20 * 136);
        assert_eq!(WeightFormat::FpgaBurstIq4Xs.row_bytes(17_408)?, 68 * 136);
        assert_eq!(
            WeightFormat::FpgaCptcTrellis.row_bytes(5120)?,
            (5120 / 4 + 4_usize).next_multiple_of(32)
        );
        Ok(())
    }

    #[test]
    fn column_batch_bounds_enforced() {
        assert!(ColumnBatch::new(0).is_err());
        assert!(ColumnBatch::new(1).is_ok());
        assert!(ColumnBatch::new(MAX_DECODE_COLUMNS).is_ok());
        assert!(ColumnBatch::new(MAX_BATCH_COLUMNS).is_ok());
        assert!(ColumnBatch::new(MAX_BATCH_COLUMNS + 1).is_err());
    }
}
