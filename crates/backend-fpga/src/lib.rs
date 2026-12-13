//! Pure Rust board-agnostic FPGA backend, DDR4 weight allocator, XDMA BAR0 transport,
//! and lock-free host submission/completion rings.
//!
//! Targets single-channel Kintex UltraScale+ (XCKU5P) boards as well as multi-channel
//! Alveo U200 cards (with UltraRAM activation tiling and QSFP28 multi-card scaling).

pub mod format;
pub mod ring;
pub mod xdma;

use core::fmt;

use fwe_core::backend::{BackendError, DeviceCapabilities, RowSliceBackend, RowSliceJob};
use fwe_core::quant::{Iq4XsBlock, Q8KBlock};
use fwe_core::tensor::{ColumnBatch, DeviceKind, MAX_DECODE_COLUMNS, WeightFormat};

pub use format::{
    FPGA_ACT_BLOB_MAX_BYTES, FPGA_AXI_BEAT_BYTES, FPGA_GROUP_SUPER_BLOCK_BYTES,
    FPGA_MAX_SUPER_BLOCKS, FPGA_ROWS_PER_GROUP, FormatError, activation_blob_len,
    burst_weight_byte_len, pack_q8_k_activation_blob, repack_iq4_xs_burst_4row,
    unpack_iq4_xs_burst_4row,
};
pub use ring::{
    CompletionSlot, DescriptorSlot, HostRingPair, RingConsumer, RingError, RingProducer, spsc_ring,
};
pub use xdma::{
    AlignedBuffer, BAR0_ENGINE_BASE, BAR0_MAP_BYTES, DDR4_ACT_SLOT, DDR4_RES_SLOT,
    DDR4_RES_SLOT_BYTES, DDR4_WEIGHT_REGION_END, ENGINE_CLOCK_HZ, ENGINE_ID_FWE1, XdmaDevice,
    XdmaError, XdmaInFlight, XdmaJobStats,
};

/// Required 4 KiB page alignment for FPGA DDR4 weight slices.
pub const FPGA_DDR4_ALIGNMENT: u64 = 4096;

/// Handle to one 4-row-burst IQ4_XS weight slice uploaded into FPGA DDR4.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UploadedWeightSlice {
    ddr_base: u64,
    byte_len: u64,
    rows: usize,
    super_blocks_per_row: usize,
}

impl UploadedWeightSlice {
    #[must_use]
    pub const fn ddr_base(&self) -> u64 {
        self.ddr_base
    }

    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }

    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub const fn super_blocks_per_row(&self) -> usize {
        self.super_blocks_per_row
    }
}

/// Errors returned by `FpgaBackend` hardware management and execution APIs.
#[derive(Debug)]
pub enum FpgaError {
    Ddr4OutOfMemory {
        requested_bytes: u64,
        remaining_bytes: u64,
    },
    SliceExceedsScratch {
        slice_rows: usize,
        max_rows: usize,
    },
    ResultExceedsSlot {
        rows: usize,
        max_bytes: usize,
    },
    OutputLengthMismatch {
        expected: usize,
        actual: usize,
    },
    ActivationLengthMismatch {
        expected: usize,
        actual: usize,
    },
    Format(FormatError),
    Xdma(XdmaError),
    Backend(BackendError),
}

impl From<FormatError> for FpgaError {
    fn from(value: FormatError) -> Self {
        Self::Format(value)
    }
}

impl From<XdmaError> for FpgaError {
    fn from(value: XdmaError) -> Self {
        Self::Xdma(value)
    }
}

impl From<BackendError> for FpgaError {
    fn from(value: BackendError) -> Self {
        Self::Backend(value)
    }
}

impl fmt::Display for FpgaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ddr4OutOfMemory {
                requested_bytes,
                remaining_bytes,
            } => write!(
                f,
                "FPGA DDR4 weight region out of memory: need {requested_bytes} bytes, {remaining_bytes} remaining"
            ),
            Self::SliceExceedsScratch {
                slice_rows,
                max_rows,
            } => write!(
                f,
                "uploaded slice rows ({slice_rows}) exceed backend max_rows ({max_rows})"
            ),
            Self::ResultExceedsSlot { rows, max_bytes } => write!(
                f,
                "{rows} rows exceed FPGA DDR4 result slot capacity ({max_bytes} bytes)"
            ),
            Self::OutputLengthMismatch { expected, actual } => write!(
                f,
                "output length mismatch: expected {expected}, got {actual}"
            ),
            Self::ActivationLengthMismatch { expected, actual } => write!(
                f,
                "activation block count mismatch: expected {expected}, got {actual}"
            ),
            Self::Format(err) => write!(f, "FPGA format error: {err}"),
            Self::Xdma(err) => write!(f, "FPGA XDMA error: {err}"),
            Self::Backend(err) => write!(f, "FPGA backend error: {err}"),
        }
    }
}

impl std::error::Error for FpgaError {}

/// Static hardware profile of an FPGA accelerator board.
#[derive(Debug, Clone)]
pub struct FpgaBoardProfile {
    capabilities: DeviceCapabilities,
    ddr4_channels: u8,
    uram_blocks: u32,
    qsfp28_ports: u8,
    weight_region_bytes: u64,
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
            weight_region_bytes: DDR4_WEIGHT_REGION_END,
        })
    }

    /// Alveo U200 class board: 4x DDR4 channels (64 GiB, ~77 GB/s aggregate),
    /// 960 UltraRAM blocks (33.75 MiB on-chip SRAM), 2x QSFP28.
    pub fn alveo_u200(enable_cptc_trellis: bool) -> Result<Self, BackendError> {
        let mut formats = vec![WeightFormat::FpgaBurstIq4Xs];
        if enable_cptc_trellis {
            formats.push(WeightFormat::FpgaCptcTrellis);
        }
        let mem_bytes = 64u64 * 1024 * 1024 * 1024;
        let capabilities = DeviceCapabilities::new(
            DeviceKind::Fpga,
            "Alveo U200 (4x DDR4 64 GiB, 960 URAM, 2x QSFP28)",
            mem_bytes,
            77.0,
            960 * 36 * 1024,
            formats,
        )?;
        Ok(Self {
            capabilities,
            ddr4_channels: 4,
            uram_blocks: 960,
            qsfp28_ports: 2,
            // Reserve the top 1 MiB for activation/result staging slots.
            weight_region_bytes: mem_bytes - (1024 * 1024),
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

    #[must_use]
    pub const fn weight_region_bytes(&self) -> u64 {
        self.weight_region_bytes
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

    /// Computes the next 4 KiB-aligned allocation `(start, end)` without advancing the cursor.
    #[must_use]
    pub fn peek_allocate(&self, byte_len: u64) -> Option<(u64, u64)> {
        let aligned_start = self.cursor.checked_next_multiple_of(FPGA_DDR4_ALIGNMENT)?;
        let end = aligned_start.checked_add(byte_len)?;
        if end > self.capacity_bytes {
            return None;
        }
        Some((aligned_start, end))
    }

    /// Reserves `byte_len` bytes aligned to `FPGA_DDR4_ALIGNMENT`, returning the base DDR4 offset.
    pub fn allocate(&mut self, byte_len: u64) -> Option<u64> {
        let (aligned_start, end) = self.peek_allocate(byte_len)?;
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

/// Move-only pending token for an in-flight FPGA row-slice job.
#[derive(Debug)]
pub struct FpgaPending {
    output_len: usize,
    mode: PendingMode,
}

#[derive(Debug)]
enum PendingMode {
    Simulated {
        stats: Option<XdmaJobStats>,
    },
    Hardware {
        last_inflight: XdmaInFlight,
        completed_cols: usize,
        rows: usize,
        prior_stats: XdmaJobStats,
    },
}

#[derive(Debug)]
enum FpgaTransport {
    Simulated {
        /// Repacked slices retained in memory so `execute_uploaded_slice` works in tests.
        slices: Vec<(UploadedWeightSlice, Vec<Iq4XsBlock>)>,
    },
    Xdma {
        device: Box<XdmaDevice>,
        upload_staging: Option<AlignedBuffer>,
    },
}

/// Pure-Rust FPGA execution backend backed by either live Linux XDMA hardware or the
/// bit-exact in-process hardware model used by self-contained tests.
#[derive(Debug)]
pub struct FpgaBackend {
    profile: FpgaBoardProfile,
    allocator: Ddr4WeightAllocator,
    max_rows: usize,
    scratch: Vec<f32>,
    transport: FpgaTransport,
    bound_slice: Option<UploadedWeightSlice>,
    last_stats: Option<XdmaJobStats>,
}

impl FpgaBackend {
    /// Creates a simulated FPGA backend with a pre-allocated result buffer sized for `max_rows`.
    #[must_use]
    pub fn new_simulated(profile: FpgaBoardProfile, max_rows: usize) -> Self {
        let cap = profile.weight_region_bytes();
        Self {
            profile,
            allocator: Ddr4WeightAllocator::new(cap),
            max_rows,
            scratch: vec![0.0_f32; max_rows.saturating_mul(MAX_DECODE_COLUMNS)],
            transport: FpgaTransport::Simulated { slices: Vec::new() },
            bound_slice: None,
            last_stats: None,
        }
    }

    /// Opens a live Linux XDMA FPGA board (e.g. `dev_prefix = "/dev/xdma0"`).
    ///
    /// Caps the DDR4 weight allocator to the `FWE1` weight window (`DDR4_WEIGHT_REGION_END`)
    /// so weight uploads can never overlap the fixed activation or result slots.
    pub fn open_xdma(
        dev_prefix: &str,
        profile: FpgaBoardProfile,
        max_rows: usize,
    ) -> Result<Self, FpgaError> {
        let device = XdmaDevice::open(dev_prefix)?;
        let cap = profile.weight_region_bytes().min(DDR4_WEIGHT_REGION_END);
        Ok(Self {
            profile,
            allocator: Ddr4WeightAllocator::new(cap),
            max_rows,
            scratch: vec![0.0_f32; max_rows.saturating_mul(MAX_DECODE_COLUMNS)],
            transport: FpgaTransport::Xdma {
                device: Box::new(device),
                upload_staging: None,
            },
            bound_slice: None,
            last_stats: None,
        })
    }

    #[must_use]
    pub const fn profile(&self) -> &FpgaBoardProfile {
        &self.profile
    }

    #[must_use]
    pub const fn is_hardware(&self) -> bool {
        matches!(self.transport, FpgaTransport::Xdma { .. })
    }

    /// Returns `/sys/module/xdma/parameters/poll_mode` when backed by live XDMA hardware.
    #[must_use]
    pub const fn poll_mode(&self) -> Option<bool> {
        match &self.transport {
            FpgaTransport::Simulated { .. } => None,
            FpgaTransport::Xdma { device, .. } => device.poll_mode(),
        }
    }

    /// Returns hardware counters recorded by the most recently completed job.
    #[must_use]
    pub const fn last_job_stats(&self) -> Option<XdmaJobStats> {
        self.last_stats
    }

    #[must_use]
    pub fn ddr4_allocator_mut(&mut self) -> &mut Ddr4WeightAllocator {
        &mut self.allocator
    }

    #[must_use]
    pub const fn ddr4_used_bytes(&self) -> u64 {
        self.allocator.used_bytes()
    }

    /// Binds a pre-uploaded DDR4 slice for subsequent `RowSliceBackend` calls on live hardware.
    pub fn bind_uploaded_slice(&mut self, slice: UploadedWeightSlice) -> Result<(), FpgaError> {
        if slice.rows > self.max_rows {
            return Err(FpgaError::SliceExceedsScratch {
                slice_rows: slice.rows,
                max_rows: self.max_rows,
            });
        }
        self.bound_slice = Some(slice);
        Ok(())
    }

    /// Repacks a row-major IQ4_XS slice into 4-row burst order and uploads it into FPGA DDR4.
    pub fn upload_iq4_xs_slice(
        &mut self,
        weight_blocks: &[Iq4XsBlock],
        nb: usize,
        n_rows: usize,
    ) -> Result<UploadedWeightSlice, FpgaError> {
        if n_rows > self.max_rows {
            return Err(FpgaError::SliceExceedsScratch {
                slice_rows: n_rows,
                max_rows: self.max_rows,
            });
        }
        let result_bytes = (n_rows * 4).next_multiple_of(FPGA_AXI_BEAT_BYTES);
        if result_bytes > DDR4_RES_SLOT_BYTES {
            return Err(FpgaError::ResultExceedsSlot {
                rows: n_rows,
                max_bytes: DDR4_RES_SLOT_BYTES,
            });
        }
        let byte_len = burst_weight_byte_len(nb, n_rows)?;
        let byte_len_u64 = byte_len as u64;
        let expected_blocks = n_rows.checked_mul(nb).ok_or(FormatError::SizeOverflow)?;
        if weight_blocks.len() != expected_blocks {
            return Err(FpgaError::Format(FormatError::InputBlockCountMismatch {
                expected: expected_blocks,
                actual: weight_blocks.len(),
            }));
        }

        // Validate and stage bytes before committing the DDR4 allocation cursor.
        match &mut self.transport {
            FpgaTransport::Simulated { slices } => {
                let mut tmp = vec![0u8; byte_len];
                repack_iq4_xs_burst_4row(weight_blocks, nb, n_rows, &mut tmp)?;
                let roundtripped = unpack_iq4_xs_burst_4row(&tmp, nb, n_rows)?;
                let ddr_base =
                    self.allocator
                        .allocate(byte_len_u64)
                        .ok_or(FpgaError::Ddr4OutOfMemory {
                            requested_bytes: byte_len_u64,
                            remaining_bytes: self.allocator.remaining_bytes(),
                        })?;
                let handle = UploadedWeightSlice {
                    ddr_base,
                    byte_len: byte_len_u64,
                    rows: n_rows,
                    super_blocks_per_row: nb,
                };
                slices.push((handle, roundtripped));
                Ok(handle)
            }
            FpgaTransport::Xdma {
                device,
                upload_staging,
            } => {
                let need_realloc = match upload_staging {
                    Some(buf) => buf.len() < byte_len,
                    None => true,
                };
                if need_realloc {
                    *upload_staging = Some(AlignedBuffer::new_zeroed(byte_len)?);
                }
                let staging = upload_staging
                    .as_mut()
                    .ok_or(XdmaError::AllocationFailed { bytes: byte_len })?;
                repack_iq4_xs_burst_4row(weight_blocks, nb, n_rows, staging.as_mut_slice())?;

                let (ddr_base, _) = self.allocator.peek_allocate(byte_len_u64).ok_or(
                    FpgaError::Ddr4OutOfMemory {
                        requested_bytes: byte_len_u64,
                        remaining_bytes: self.allocator.remaining_bytes(),
                    },
                )?;
                device.write_ddr4(ddr_base, &staging.as_slice()[..byte_len])?;
                let committed_base =
                    self.allocator
                        .allocate(byte_len_u64)
                        .ok_or(FpgaError::Ddr4OutOfMemory {
                            requested_bytes: byte_len_u64,
                            remaining_bytes: self.allocator.remaining_bytes(),
                        })?;
                debug_assert_eq!(committed_base, ddr_base);
                Ok(UploadedWeightSlice {
                    ddr_base: committed_base,
                    byte_len: byte_len_u64,
                    rows: n_rows,
                    super_blocks_per_row: nb,
                })
            }
        }
    }

    /// Submits a non-blocking K-column (`1..=8`) job against a previously uploaded DDR4 slice.
    ///
    /// Returns immediately once the final column is launched on hardware so host CPU threads can
    /// compute complementary rows concurrently before calling `finish_uploaded_slice`.
    pub fn submit_uploaded_slice(
        &mut self,
        slice: UploadedWeightSlice,
        activation_blocks: &[Q8KBlock],
        columns: ColumnBatch,
    ) -> Result<FpgaPending, FpgaError> {
        let k = columns.get();
        let nb = slice.super_blocks_per_row;
        let expected_acts = k * nb;
        if activation_blocks.len() != expected_acts {
            return Err(FpgaError::ActivationLengthMismatch {
                expected: expected_acts,
                actual: activation_blocks.len(),
            });
        }
        let output_len = k * slice.rows;
        if output_len > self.scratch.len() {
            return Err(FpgaError::SliceExceedsScratch {
                slice_rows: slice.rows,
                max_rows: self.max_rows,
            });
        }

        match &mut self.transport {
            FpgaTransport::Simulated { slices } => {
                let (_, blocks) = slices.iter().find(|(h, _)| *h == slice).ok_or(
                    BackendError::HardwareUnavailable(
                        "uploaded weight slice handle not found in simulated FPGA",
                    ),
                )?;
                let shape =
                    fwe_core::tensor::MatrixShape::new(slice.rows, nb * fwe_core::quant::QK_K)
                        .map_err(|_| {
                            BackendError::InvalidCapability("uploaded slice geometry invalid")
                        })?;
                let rows =
                    fwe_core::tensor::RowRange::new(0, slice.rows, slice.rows).map_err(|_| {
                        BackendError::InvalidCapability("uploaded slice row range invalid")
                    })?;
                let job = RowSliceJob {
                    shape,
                    rows,
                    columns,
                    weight_blocks: blocks,
                    activation_blocks,
                };
                job.eval_reference(&mut self.scratch[..output_len])?;
                let stats = XdmaJobStats {
                    cycles: 0,
                    beats_written: (slice.byte_len / FPGA_AXI_BEAT_BYTES as u64) * (k as u64),
                    rows_written: (slice.rows as u64) * (k as u64),
                    act_loads: k as u32,
                    polls: k as u64,
                };
                Ok(FpgaPending {
                    output_len,
                    mode: PendingMode::Simulated { stats: Some(stats) },
                })
            }
            FpgaTransport::Xdma { device, .. } => {
                let mut prior_stats = XdmaJobStats::default();
                for col in 0..(k - 1) {
                    let act_col = &activation_blocks[col * nb..(col + 1) * nb];
                    let inflight = device.start_single_column_job(
                        slice.ddr_base,
                        slice.byte_len,
                        nb,
                        slice.rows,
                        act_col,
                    )?;
                    let dst_col = &mut self.scratch[col * slice.rows..(col + 1) * slice.rows];
                    let st = device.finish_single_column_job(inflight, dst_col)?;
                    prior_stats.cycles += st.cycles;
                    prior_stats.beats_written += st.beats_written;
                    prior_stats.rows_written += st.rows_written;
                    prior_stats.act_loads += st.act_loads;
                    prior_stats.polls += st.polls;
                }
                let last_col = k - 1;
                let act_last = &activation_blocks[last_col * nb..(last_col + 1) * nb];
                let last_inflight = device.start_single_column_job(
                    slice.ddr_base,
                    slice.byte_len,
                    nb,
                    slice.rows,
                    act_last,
                )?;
                Ok(FpgaPending {
                    output_len,
                    mode: PendingMode::Hardware {
                        last_inflight,
                        completed_cols: last_col,
                        rows: slice.rows,
                        prior_stats,
                    },
                })
            }
        }
    }

    /// Completes a pending job started by `submit_uploaded_slice`, writing column-major `f32`
    /// results into `output` and returning hardware telemetry counters.
    pub fn finish_uploaded_slice(
        &mut self,
        pending: FpgaPending,
        output: &mut [f32],
    ) -> Result<XdmaJobStats, FpgaError> {
        if output.len() != pending.output_len {
            return Err(FpgaError::OutputLengthMismatch {
                expected: pending.output_len,
                actual: output.len(),
            });
        }
        match pending.mode {
            PendingMode::Simulated { stats } => {
                if pending.output_len > self.scratch.len() {
                    return Err(FpgaError::OutputLengthMismatch {
                        expected: self.scratch.len(),
                        actual: pending.output_len,
                    });
                }
                output.copy_from_slice(&self.scratch[..pending.output_len]);
                let st = stats.unwrap_or_default();
                self.last_stats = Some(st);
                Ok(st)
            }
            PendingMode::Hardware {
                last_inflight,
                completed_cols,
                rows,
                mut prior_stats,
            } => {
                let FpgaTransport::Xdma { device, .. } = &mut self.transport else {
                    return Err(FpgaError::Backend(BackendError::HardwareUnavailable(
                        "pending hardware token given to simulated FPGA backend",
                    )));
                };
                let prefix_len =
                    completed_cols
                        .checked_mul(rows)
                        .ok_or(FpgaError::OutputLengthMismatch {
                            expected: self.scratch.len(),
                            actual: pending.output_len,
                        })?;
                if prefix_len > self.scratch.len() || prefix_len > output.len() {
                    return Err(FpgaError::OutputLengthMismatch {
                        expected: self.scratch.len(),
                        actual: prefix_len,
                    });
                }
                let st =
                    device.finish_single_column_job(last_inflight, &mut output[prefix_len..])?;
                if prefix_len > 0 {
                    output[..prefix_len].copy_from_slice(&self.scratch[..prefix_len]);
                }
                prior_stats.cycles += st.cycles;
                prior_stats.beats_written += st.beats_written;
                prior_stats.rows_written += st.rows_written;
                prior_stats.act_loads += st.act_loads;
                prior_stats.polls += st.polls;
                self.last_stats = Some(prior_stats);
                Ok(prior_stats)
            }
        }
    }

    /// Executes `columns` (`1..=8`) against a previously uploaded DDR4 slice synchronously.
    ///
    /// Output layout is column-major: `output[col * slice.rows() + local_row]`.
    pub fn execute_uploaded_slice(
        &mut self,
        slice: UploadedWeightSlice,
        activation_blocks: &[Q8KBlock],
        columns: ColumnBatch,
        output: &mut [f32],
    ) -> Result<XdmaJobStats, FpgaError> {
        let pending = self.submit_uploaded_slice(slice, activation_blocks, columns)?;
        self.finish_uploaded_slice(pending, output)
    }
}

impl RowSliceBackend for FpgaBackend {
    type Pending = FpgaPending;

    fn capabilities(&self) -> &DeviceCapabilities {
        self.profile.capabilities()
    }

    fn submit_row_slice(&mut self, job: &RowSliceJob<'_>) -> Result<Self::Pending, BackendError> {
        job.validate()?;
        let output_len = job.output_len();
        if output_len > self.scratch.len() {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: self.scratch.len(),
                actual: output_len,
            });
        }

        match &mut self.transport {
            FpgaTransport::Simulated { .. } => {
                job.eval_reference(&mut self.scratch[..output_len])?;
                Ok(FpgaPending {
                    output_len,
                    mode: PendingMode::Simulated { stats: None },
                })
            }
            FpgaTransport::Xdma { device, .. } => {
                let slice = self.bound_slice.ok_or(BackendError::HardwareUnavailable(
                    "hardware FPGA requires a bound uploaded DDR4 slice before submit_row_slice",
                ))?;
                let nb = job.shape.super_blocks_per_row();
                let n_rows = job.rows.len();
                if slice.rows != n_rows || slice.super_blocks_per_row != nb {
                    return Err(BackendError::WeightSliceLengthMismatch {
                        expected: slice.rows * slice.super_blocks_per_row,
                        actual: n_rows * nb,
                    });
                }

                let k = job.columns.get();
                let mut prior_stats = XdmaJobStats::default();
                // For K > 1 on single-column FWE1 hardware, execute leading columns 0..(K-1)
                // into `self.scratch` and launch the final column asynchronously so it overlaps
                // with the host CPU slice.
                for col in 0..(k - 1) {
                    let act_col = &job.activation_blocks[col * nb..(col + 1) * nb];
                    let inflight = device
                        .start_single_column_job(
                            slice.ddr_base,
                            slice.byte_len,
                            nb,
                            n_rows,
                            act_col,
                        )
                        .map_err(|_| {
                            BackendError::HardwareUnavailable(
                                "FPGA XDMA start_single_column_job failed",
                            )
                        })?;
                    let dst_col = &mut self.scratch[col * n_rows..(col + 1) * n_rows];
                    let st = device
                        .finish_single_column_job(inflight, dst_col)
                        .map_err(|_| {
                            BackendError::HardwareUnavailable(
                                "FPGA XDMA finish_single_column_job failed",
                            )
                        })?;
                    prior_stats.cycles += st.cycles;
                    prior_stats.beats_written += st.beats_written;
                    prior_stats.rows_written += st.rows_written;
                    prior_stats.act_loads += st.act_loads;
                    prior_stats.polls += st.polls;
                }

                let last_col = k - 1;
                let act_last = &job.activation_blocks[last_col * nb..(last_col + 1) * nb];
                let last_inflight = device
                    .start_single_column_job(slice.ddr_base, slice.byte_len, nb, n_rows, act_last)
                    .map_err(|_| {
                        BackendError::HardwareUnavailable(
                            "FPGA XDMA start_single_column_job failed",
                        )
                    })?;

                Ok(FpgaPending {
                    output_len,
                    mode: PendingMode::Hardware {
                        last_inflight,
                        completed_cols: last_col,
                        rows: n_rows,
                        prior_stats,
                    },
                })
            }
        }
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

        match pending.mode {
            PendingMode::Simulated { .. } => {
                if pending.output_len > self.scratch.len() {
                    return Err(BackendError::OutputSliceLengthMismatch {
                        expected: self.scratch.len(),
                        actual: pending.output_len,
                    });
                }
                output.copy_from_slice(&self.scratch[..pending.output_len]);
                Ok(())
            }
            PendingMode::Hardware {
                last_inflight,
                completed_cols,
                rows,
                mut prior_stats,
            } => {
                let FpgaTransport::Xdma { device, .. } = &mut self.transport else {
                    return Err(BackendError::HardwareUnavailable(
                        "pending hardware token given to simulated FPGA backend",
                    ));
                };
                let prefix_len = completed_cols.checked_mul(rows).ok_or(
                    BackendError::OutputSliceLengthMismatch {
                        expected: self.scratch.len(),
                        actual: pending.output_len,
                    },
                )?;
                if prefix_len > self.scratch.len() || prefix_len > output.len() {
                    return Err(BackendError::OutputSliceLengthMismatch {
                        expected: self.scratch.len(),
                        actual: prefix_len,
                    });
                }
                let st = device
                    .finish_single_column_job(last_inflight, &mut output[prefix_len..])
                    .map_err(|_| {
                        BackendError::HardwareUnavailable(
                            "FPGA XDMA finish_single_column_job failed",
                        )
                    })?;
                if prefix_len > 0 {
                    output[..prefix_len].copy_from_slice(&self.scratch[..prefix_len]);
                }
                prior_stats.cycles += st.cycles;
                prior_stats.beats_written += st.beats_written;
                prior_stats.rows_written += st.rows_written;
                prior_stats.act_loads += st.act_loads;
                prior_stats.polls += st.polls;
                self.last_stats = Some(prior_stats);
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_core::quant::{QK_K, vec_dot_iq4_xs_q8_k};

    #[test]
    fn ddr4_allocator_aligns_to_4kib_and_enforces_capacity_and_overflow() {
        let mut alloc = Ddr4WeightAllocator::new(16 * 1024);
        assert_eq!(alloc.allocate(100), Some(0));
        assert_eq!(alloc.allocate(5000), Some(4096));
        assert_eq!(alloc.allocate(100), Some(12_288));
        assert_eq!(alloc.allocate(4096), None);

        // Near u64::MAX must return None rather than wrapping aligned_start to 0.
        let mut huge = Ddr4WeightAllocator::new(u64::MAX);
        assert_eq!(huge.allocate(u64::MAX - 100), Some(0));
        assert_eq!(huge.allocate(1), None);
    }

    #[test]
    fn board_profiles_report_expected_uram_formats_and_weight_region() -> Result<(), BackendError> {
        let ku5p = FpgaBoardProfile::kintex_ku5p(false)?;
        assert_eq!(ku5p.uram_blocks(), 64);
        assert_eq!(ku5p.ddr4_channels(), 1);
        assert_eq!(ku5p.weight_region_bytes(), DDR4_WEIGHT_REGION_END);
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

    #[test]
    fn simulated_upload_and_execute_is_bit_exact_through_burst_repack()
    -> Result<(), Box<dyn std::error::Error>> {
        let n_rows = 16usize;
        let nb = 4usize;
        let cols = ColumnBatch::new(3)?;

        let mut weights = Vec::with_capacity(n_rows * nb);
        for r in 0..n_rows {
            for b in 0..nb {
                let mut qs = [0u8; 128];
                for (i, byte) in qs.iter_mut().enumerate() {
                    let lo = ((r * 7 + b * 11 + i * 3) & 0x0f) as u8;
                    let hi = ((r * 13 + b * 5 + i * 9 + 1) & 0x0f) as u8;
                    *byte = lo | (hi << 4);
                }
                weights.push(Iq4XsBlock::from_parts(
                    0x3800,
                    0x5a5a,
                    [0x12, 0x34, 0x56, 0x78],
                    qs,
                ));
            }
        }

        let mut acts = Vec::with_capacity(cols.get() * nb);
        for c in 0..cols.get() {
            for b in 0..nb {
                let mut raw = [0.0_f32; QK_K];
                for (i, v) in raw.iter_mut().enumerate() {
                    *v = (((i + c * 29 + b * 17) as f32) - 120.0) * 0.015;
                }
                acts.push(Q8KBlock::quantize(&raw)?);
            }
        }

        let mut fpga = FpgaBackend::new_simulated(FpgaBoardProfile::kintex_ku5p(false)?, n_rows);
        let handle = fpga.upload_iq4_xs_slice(&weights, nb, n_rows)?;
        assert_eq!(handle.ddr_base(), 0);
        assert_eq!(handle.rows(), n_rows);
        assert_eq!(handle.super_blocks_per_row(), nb);

        let mut out = vec![0.0_f32; cols.get() * n_rows];
        let stats = fpga.execute_uploaded_slice(handle, &acts, cols, &mut out)?;
        assert_eq!(stats.rows_written, (cols.get() * n_rows) as u64);

        for c in 0..cols.get() {
            let a_col = &acts[c * nb..(c + 1) * nb];
            for r in 0..n_rows {
                let w_row = &weights[r * nb..(r + 1) * nb];
                let expected = vec_dot_iq4_xs_q8_k(w_row, a_col)?;
                let actual = out[c * n_rows + r];
                assert_eq!(expected.to_bits(), actual.to_bits());
            }
        }
        Ok(())
    }
}
