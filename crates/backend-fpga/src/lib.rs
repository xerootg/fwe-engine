//! Pure Rust board-agnostic FPGA backend, DDR4 weight allocator, XDMA BAR0 transport,
//! and lock-free host submission/completion rings.
//!
//! Targets single-channel Kintex UltraScale+ (XCKU5P) boards as well as multi-channel
//! Alveo U200 cards (with UltraRAM activation tiling and QSFP28 multi-card scaling).

pub mod format;
pub mod job;
pub mod probe;
pub mod queue;
pub mod ring;
pub mod uram_bar;
mod worker;
pub mod xdma;

use core::fmt;

use fwe_core::backend::{
    BackendError, DeviceCapabilities, MemoryTopology, RowSliceBackend, RowSliceJob,
};
use fwe_core::ggml_quant::QuantType;
use fwe_core::quant::{Iq4XsBlock, Q8KBlock};
use fwe_core::tensor::{ColumnBatch, DeviceKind, MAX_BATCH_COLUMNS, WeightFormat};

use crate::job::{BatchLayout, run_column_chunks, scatter_batch, simulate_job};
pub use crate::worker::pin_current_thread_to_cpu;
use crate::worker::{AsyncFpgaWorker, WorkerExecutor};

pub use format::{
    FPGA_ACT_BLOB_MAX_BYTES, FPGA_AXI_BEAT_BYTES, FPGA_GROUP_SUPER_BLOCK_BYTES,
    FPGA_MAX_SUPER_BLOCKS, FPGA_ROWS_PER_GROUP, FormatError, activation_blob_len,
    burst_weight_byte_len, pack_q8_k_activation_blob, pack_q8_k_activation_region,
    repack_iq4_xs_burst_4row, unpack_iq4_xs_burst_4row,
};
pub use job::{
    ColumnMajorOut, EngineJob, FPGA_MAX_JOB_COLUMNS, KCOLUMN_ENGINE_K_MAX, chunk_columns,
    job_columns_from_params2,
};
pub use probe::{FpgaCallTiming, JobPhaseTimes};
pub use queue::{
    BatchActivation, BatchJob, DDR4_QUEUE_RES, DDR4_QUEUE_RES_BYTES, DDR4_QUEUE_STAGE,
    DDR4_QUEUE_STAGE_BYTES, QueueParams, QueuePlanError, QueueRecord,
};
pub use ring::{
    CompletionSlot, DescriptorSlot, HostRingPair, RingConsumer, RingError, RingProducer, spsc_ring,
};
pub use uram_bar::{
    BAR0_QSFP_BASE, Ddr4ResidentExpert, EngineWeightSlice, FpgaCardId, QSFP_CORE_ID_MAGIC,
    REM_BRIDGE_CAP_MAGIC, URAM_AXI_BASE, URAM_DUAL_RES_HALF_BYTES, URAM_DUAL_STAGE_HALF_BYTES,
    URAM_REMOTE_RES_BAR4_OFFSET, URAM_REMOTE_STAGE_BAR4_OFFSET, URAM_RES_BAR4_OFFSET,
    URAM_RES_BYTES, URAM_STAGE_BAR4_OFFSET, URAM_STAGE_BYTES, URAM_STREAM_WEIGHT_BYTES,
    URAM_TOTAL_BYTES, UramBarEngine, UramBarError, UramBarStats, resolve_xdma_pci_bdf,
    uram_kib_from_params2,
};
pub use xdma::{
    AlignedBuffer, BAR0_ENGINE_BASE, BAR0_MAP_BYTES, DDR4_ACT_SLOT, DDR4_ACT_SLOT_BYTES,
    DDR4_RES_SLOT, DDR4_RES_SLOT_BYTES, DDR4_WEIGHT_REGION_END, ENGINE_CLOCK_HZ, ENGINE_ID_FWE1,
    XdmaDevice, XdmaError, XdmaInFlight, XdmaJobStats,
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
    InvalidOutputView {
        rows: usize,
        columns: usize,
        stride: usize,
        len: usize,
    },
    ActivationLengthMismatch {
        expected: usize,
        actual: usize,
    },
    InvalidCpuAffinity {
        cpu: usize,
        source: std::io::Error,
    },
    WorkerSpawnFailed {
        source: std::io::Error,
    },
    WorkerDisconnected,
    WorkerRingFull,
    WorkerPanicked,
    WorkerSequenceMismatch {
        expected: u64,
        actual: u64,
    },
    InvalidJobColumns(usize),
    /// The batch cannot be laid out for the descriptor queue.
    Queue(QueuePlanError),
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
            Self::InvalidOutputView {
                rows,
                columns,
                stride,
                len,
            } => write!(
                f,
                "{columns} output columns of {rows} rows at stride {stride} do not fit {len} floats"
            ),
            Self::ActivationLengthMismatch { expected, actual } => write!(
                f,
                "activation block count mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidCpuAffinity { cpu, source } => {
                write!(f, "failed to pin FPGA worker thread to CPU {cpu}: {source}")
            }
            Self::WorkerSpawnFailed { source } => {
                write!(f, "failed to spawn async FPGA worker thread: {source}")
            }
            Self::WorkerDisconnected => write!(f, "async FPGA worker thread disconnected"),
            Self::WorkerRingFull => write!(f, "async FPGA worker submission ring is full"),
            Self::WorkerPanicked => write!(f, "async FPGA worker thread panicked"),
            Self::WorkerSequenceMismatch { expected, actual } => write!(
                f,
                "async FPGA worker sequence mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidJobColumns(k) => write!(
                f,
                "simulated FPGA columns per job {k} outside 1..={FPGA_MAX_JOB_COLUMNS}"
            ),
            Self::Queue(err) => write!(f, "{err}"),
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
            MemoryTopology::Discrete,
            2 * 1024 * 1024 * 1024,
            7.66,
            64 * 36 * 1024,
            formats,
            vec![QuantType::Iq4Xs],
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
            MemoryTopology::Discrete,
            mem_bytes,
            77.0,
            960 * 36 * 1024,
            formats,
            vec![QuantType::Iq4Xs],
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
    rows: usize,
    columns: usize,
    mode: PendingMode,
}

impl FpgaPending {
    /// Rows of each result column (the slice's rows).
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Result columns (`K`).
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }
}

#[derive(Debug)]
enum PendingMode {
    /// Engine-modelled batch whose row-major readback sits in the backend's `readback` buffer.
    Simulated {
        stats: XdmaJobStats,
        layout: BatchLayout,
    },
    /// `RowSliceBackend` reference evaluation (densely packed column-major values).
    Reference {
        values: Vec<f32>,
    },
    AsyncWorker {
        seq: u64,
    },
}

#[derive(Debug)]
enum FpgaTransport {
    Simulated {
        /// Repacked slices retained in memory so `execute_uploaded_slice` works in tests.
        slices: Vec<(UploadedWeightSlice, Vec<Iq4XsBlock>)>,
        /// Columns per simulated engine job (the `K_MAX` a bitstream would report).
        job_columns: usize,
        /// Whether the simulated bitstream exposes a descriptor queue (`Q_PARAMS != 0`).
        has_queue: bool,
    },
    AsyncWorker(Box<AsyncFpgaWorker>),
}

/// Pure-Rust FPGA execution backend backed by either live Linux XDMA hardware or the
/// bit-exact in-process hardware model used by self-contained tests.
#[derive(Debug)]
pub struct FpgaBackend {
    profile: FpgaBoardProfile,
    allocator: Ddr4WeightAllocator,
    max_rows: usize,
    /// Simulated transport's row-major readback buffer (`BatchLayout` regions, as C2H fills it
    /// on hardware); empty for the async worker, which owns its own.
    readback: Vec<u8>,
    transport: FpgaTransport,
    bound_slice: Option<UploadedWeightSlice>,
    last_stats: Option<XdmaJobStats>,
}

impl FpgaBackend {
    /// Creates a simulated FPGA backend with a pre-allocated result buffer sized for `max_rows`,
    /// modelling an engine that computes up to `job_columns` columns per job.
    pub fn new_simulated(
        profile: FpgaBoardProfile,
        max_rows: usize,
        job_columns: usize,
    ) -> Result<Self, FpgaError> {
        let job_columns = validate_job_columns(job_columns)?;
        let cap = profile.weight_region_bytes();
        let readback_cap = BatchLayout::readback_capacity(max_rows, MAX_BATCH_COLUMNS)
            .ok_or(FpgaError::Format(FormatError::SizeOverflow))?;
        Ok(Self {
            profile,
            allocator: Ddr4WeightAllocator::new(cap),
            max_rows,
            readback: vec![0u8; readback_cap],
            transport: FpgaTransport::Simulated {
                slices: Vec::new(),
                job_columns,
                has_queue: true,
            },
            bound_slice: None,
            last_stats: None,
        })
    }

    /// Creates a simulated FPGA backend driven by the dedicated lock-free SPSC worker thread,
    /// exercising the exact same cross-thread ring protocol and column chunking as live XDMA
    /// hardware with an engine of `job_columns` columns per job.
    pub fn new_simulated_async(
        profile: FpgaBoardProfile,
        max_rows: usize,
        job_columns: usize,
        pin_cpu: Option<usize>,
    ) -> Result<Self, FpgaError> {
        Self::new_simulated_async_with_queue(profile, max_rows, job_columns, pin_cpu, true)
    }

    /// Creates a simulated async FPGA backend modelling an older single-job bitstream without
    /// a descriptor queue (`queue_depth() == None`, `Q_PARAMS == 0`).
    pub fn new_simulated_async_without_queue(
        profile: FpgaBoardProfile,
        max_rows: usize,
        job_columns: usize,
        pin_cpu: Option<usize>,
    ) -> Result<Self, FpgaError> {
        Self::new_simulated_async_with_queue(profile, max_rows, job_columns, pin_cpu, false)
    }

    fn new_simulated_async_with_queue(
        profile: FpgaBoardProfile,
        max_rows: usize,
        job_columns: usize,
        pin_cpu: Option<usize>,
        has_queue: bool,
    ) -> Result<Self, FpgaError> {
        let job_columns = validate_job_columns(job_columns)?;
        let cap = profile.weight_region_bytes();
        let worker = AsyncFpgaWorker::spawn(
            WorkerExecutor::Simulated {
                slices: Vec::new(),
                job_columns,
                has_queue,
            },
            max_rows,
            pin_cpu,
        )?;
        Ok(Self {
            profile,
            allocator: Ddr4WeightAllocator::new(cap),
            max_rows,
            readback: Vec::new(),
            transport: FpgaTransport::AsyncWorker(Box::new(worker)),
            bound_slice: None,
            last_stats: None,
        })
    }

    /// Opens a live Linux XDMA FPGA board (e.g. `dev_prefix = "/dev/xdma0"`) driven by a
    /// dedicated lock-free async worker thread.
    pub fn open_xdma(
        dev_prefix: &str,
        profile: FpgaBoardProfile,
        max_rows: usize,
    ) -> Result<Self, FpgaError> {
        Self::open_xdma_with_cpu(dev_prefix, profile, max_rows, None)
    }

    /// Opens a live Linux XDMA FPGA board driven by a dedicated lock-free async worker thread
    /// optionally pinned to `pin_cpu` (e.g. an E-core outside the P-core CPU worker pool).
    ///
    /// Caps the DDR4 weight allocator to the `FWE1` weight window (`DDR4_WEIGHT_REGION_END`)
    /// so weight uploads can never overlap the fixed activation or result slots.
    pub fn open_xdma_with_cpu(
        dev_prefix: &str,
        profile: FpgaBoardProfile,
        max_rows: usize,
        pin_cpu: Option<usize>,
    ) -> Result<Self, FpgaError> {
        let device = XdmaDevice::open(dev_prefix)?;
        let cap = profile.weight_region_bytes().min(DDR4_WEIGHT_REGION_END);
        let worker = AsyncFpgaWorker::spawn(
            WorkerExecutor::Xdma {
                device: Box::new(device),
            },
            max_rows,
            pin_cpu,
        )?;
        Ok(Self {
            profile,
            allocator: Ddr4WeightAllocator::new(cap),
            max_rows,
            readback: Vec::new(),
            transport: FpgaTransport::AsyncWorker(Box::new(worker)),
            bound_slice: None,
            last_stats: None,
        })
    }

    #[must_use]
    pub const fn profile(&self) -> &FpgaBoardProfile {
        &self.profile
    }

    #[must_use]
    pub const fn max_rows(&self) -> usize {
        self.max_rows
    }

    #[must_use]
    pub fn is_hardware(&self) -> bool {
        match &self.transport {
            FpgaTransport::Simulated { .. } => false,
            FpgaTransport::AsyncWorker(worker) => worker.is_hardware(),
        }
    }

    /// Columns one engine job computes at most (`K_MAX`); wider batches run as several jobs.
    #[must_use]
    pub fn job_columns(&self) -> usize {
        match &self.transport {
            FpgaTransport::Simulated { job_columns, .. } => *job_columns,
            FpgaTransport::AsyncWorker(worker) => worker.job_columns(),
        }
    }

    /// Returns `true` when jobs execute asynchronously on the dedicated SPSC ring worker thread.
    #[must_use]
    pub const fn is_async_worker(&self) -> bool {
        matches!(self.transport, FpgaTransport::AsyncWorker(_))
    }

    /// Returns the Linux CPU index the async FPGA worker thread is pinned to, if any.
    #[must_use]
    pub fn pinned_cpu(&self) -> Option<usize> {
        match &self.transport {
            FpgaTransport::Simulated { .. } => None,
            FpgaTransport::AsyncWorker(worker) => worker.pinned_cpu(),
        }
    }

    /// Returns `/sys/module/xdma/parameters/poll_mode` when backed by live XDMA hardware.
    #[must_use]
    pub fn poll_mode(&self) -> Option<bool> {
        match &self.transport {
            FpgaTransport::Simulated { .. } => None,
            FpgaTransport::AsyncWorker(worker) => worker.poll_mode(),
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
        let result_bytes = n_rows
            .checked_mul(4)
            .and_then(|b| b.checked_next_multiple_of(FPGA_AXI_BEAT_BYTES))
            .ok_or(FpgaError::ResultExceedsSlot {
                rows: n_rows,
                max_bytes: DDR4_RES_SLOT_BYTES,
            })?;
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
            FpgaTransport::Simulated { slices, .. } => {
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
            FpgaTransport::AsyncWorker(worker) => {
                let (ddr_base, _) = self.allocator.peek_allocate(byte_len_u64).ok_or(
                    FpgaError::Ddr4OutOfMemory {
                        requested_bytes: byte_len_u64,
                        remaining_bytes: self.allocator.remaining_bytes(),
                    },
                )?;
                let handle = worker.upload_iq4_xs_slice(ddr_base, weight_blocks, nb, n_rows)?;
                let committed_base =
                    self.allocator
                        .allocate(byte_len_u64)
                        .ok_or(FpgaError::Ddr4OutOfMemory {
                            requested_bytes: byte_len_u64,
                            remaining_bytes: self.allocator.remaining_bytes(),
                        })?;
                debug_assert_eq!(committed_base, ddr_base);
                Ok(handle)
            }
        }
    }

    /// Submits a non-blocking K-column (`1..=MAX_BATCH_COLUMNS`) job against a previously uploaded DDR4 slice.
    ///
    /// On the async worker transport, enqueues one descriptor onto the lock-free SPSC ring and
    /// returns immediately so host CPU threads can compute complementary rows concurrently before
    /// calling `finish_uploaded_slice`.
    pub fn submit_uploaded_slice(
        &mut self,
        slice: UploadedWeightSlice,
        activation_blocks: &[Q8KBlock],
        columns: ColumnBatch,
    ) -> Result<FpgaPending, FpgaError> {
        let k = columns.get();
        let nb = slice.super_blocks_per_row;
        let expected_acts = k
            .checked_mul(nb)
            .ok_or(FpgaError::Format(FormatError::SizeOverflow))?;
        if activation_blocks.len() != expected_acts {
            return Err(FpgaError::ActivationLengthMismatch {
                expected: expected_acts,
                actual: activation_blocks.len(),
            });
        }
        if slice.rows > self.max_rows {
            return Err(FpgaError::SliceExceedsScratch {
                slice_rows: slice.rows,
                max_rows: self.max_rows,
            });
        }
        match &mut self.transport {
            FpgaTransport::Simulated {
                slices,
                job_columns,
                ..
            } => {
                let job_columns = *job_columns;
                let layout = BatchLayout::new(job_columns, slice.rows, k)?;
                if layout.readback_bytes() > self.readback.len() {
                    return Err(FpgaError::SliceExceedsScratch {
                        slice_rows: slice.rows,
                        max_rows: self.max_rows,
                    });
                }
                let (_, blocks) = slices.iter().find(|(h, _)| *h == slice).ok_or(
                    BackendError::HardwareUnavailable(
                        "uploaded weight slice handle not found in simulated FPGA",
                    ),
                )?;
                let stats = run_column_chunks(
                    &layout,
                    nb,
                    activation_blocks,
                    &mut self.readback,
                    |acts, raw| simulate_job(blocks, nb, slice.rows, acts, job_columns, raw),
                )?;
                Ok(FpgaPending {
                    rows: slice.rows,
                    columns: k,
                    mode: PendingMode::Simulated { stats, layout },
                })
            }
            FpgaTransport::AsyncWorker(worker) => {
                let seq = worker.submit_compute(slice, activation_blocks, columns)?;
                Ok(FpgaPending {
                    rows: slice.rows,
                    columns: k,
                    mode: PendingMode::AsyncWorker { seq },
                })
            }
        }
    }

    /// Completes a pending job started by `submit_uploaded_slice`, transposing the engine's
    /// row-major results straight into `output` (`slice.rows()` rows by `K` columns, at the
    /// view's column stride) and returning hardware telemetry counters.
    pub fn finish_uploaded_slice(
        &mut self,
        pending: FpgaPending,
        mut output: ColumnMajorOut<'_>,
    ) -> Result<XdmaJobStats, FpgaError> {
        match pending.mode {
            PendingMode::Simulated { stats, layout } => {
                scatter_batch(&layout, &self.readback, &mut output)?;
                self.last_stats = Some(stats);
                Ok(stats)
            }
            PendingMode::Reference { values } => {
                output.check_shape(pending.rows, pending.columns)?;
                output.copy_from_contiguous(&values)?;
                Ok(XdmaJobStats::default())
            }
            PendingMode::AsyncWorker { seq } => {
                let FpgaTransport::AsyncWorker(worker) = &mut self.transport else {
                    return Err(FpgaError::Backend(BackendError::HardwareUnavailable(
                        "pending async worker token given to synchronous FPGA backend",
                    )));
                };
                // Delegate sequence matching first, then output shape validation (and
                // matched-job draining on mismatch) so a stale `FpgaPending` never drains an
                // unrelated active in-flight job.
                let stats = worker.finish_compute(seq, &mut output)?;
                self.last_stats = Some(stats);
                Ok(stats)
            }
        }
    }

    /// Turns the per-call latency probe on or off. Only the async worker transport records
    /// timelines; the simulated transport accepts the switch and records nothing.
    pub fn set_call_probe(&mut self, on: bool) -> Result<(), FpgaError> {
        match &mut self.transport {
            FpgaTransport::Simulated { .. } => Ok(()),
            FpgaTransport::AsyncWorker(worker) => worker.set_probe(on),
        }
    }

    /// Timeline of the last probed call that finished cleanly (`None` while the probe is off,
    /// on the simulated transport, or before the first probed call).
    #[must_use]
    pub fn last_call_timing(&self) -> Option<FpgaCallTiming> {
        match &self.transport {
            FpgaTransport::Simulated { .. } => None,
            FpgaTransport::AsyncWorker(worker) => worker.last_timing(),
        }
    }

    /// Drops a pending job without reading its results; a live job still in flight is drained
    /// so the engine is idle again.
    pub fn abandon_pending(&mut self, pending: FpgaPending) {
        if let (PendingMode::AsyncWorker { seq }, FpgaTransport::AsyncWorker(worker)) =
            (pending.mode, &mut self.transport)
        {
            worker.abandon(seq);
        }
    }

    /// Executes `columns` (`1..=MAX_BATCH_COLUMNS`) against a previously uploaded DDR4 slice synchronously.
    ///
    /// Output layout is column-major: `output[col * slice.rows() + local_row]`.
    pub fn execute_uploaded_slice(
        &mut self,
        slice: UploadedWeightSlice,
        activation_blocks: &[Q8KBlock],
        columns: ColumnBatch,
        output: &mut [f32],
    ) -> Result<XdmaJobStats, FpgaError> {
        let output = ColumnMajorOut::contiguous(output, slice.rows)?;
        let pending = self.submit_uploaded_slice(slice, activation_blocks, columns)?;
        self.finish_uploaded_slice(pending, output)
    }
}

/// A descriptor-queue batch submitted by [`FpgaBackend::submit_batch`].
#[derive(Debug)]
pub struct FpgaBatchPending {
    jobs: usize,
    mode: BatchPendingMode,
}

impl FpgaBatchPending {
    /// Jobs in the batch (one output view each at finish).
    #[must_use]
    pub const fn jobs(&self) -> usize {
        self.jobs
    }
}

#[derive(Debug)]
enum BatchPendingMode {
    Simulated {
        plan: queue::QueuePlan,
        results: Vec<u8>,
        stats: XdmaJobStats,
    },
    AsyncWorker {
        seq: u64,
    },
}

impl FpgaBackend {
    /// Jobs one descriptor-queue batch may hold; `None` when the bitstream has no queue (the
    /// batch API then fails with `XdmaError::QueueUnsupported`, the per-slice API still works).
    #[must_use]
    pub fn queue_depth(&self) -> Option<usize> {
        match &self.transport {
            FpgaTransport::Simulated { has_queue, .. } => {
                has_queue.then_some(queue::SIMULATED_QUEUE_DEPTH)
            }
            FpgaTransport::AsyncWorker(worker) => worker.queue_depth(),
        }
    }

    /// Submits a batch of jobs that the engine runs back to back from its descriptor queue:
    /// one staging transfer, one start, one status poll loop and one result transfer for the
    /// whole batch. Job `i` multiplies `jobs[i].slice()` by the first `jobs[i].columns()`
    /// columns of activation set `acts[jobs[i].activation]`; jobs naming the same set reuse
    /// the engine's resident copy instead of reloading it.
    pub fn submit_batch(
        &mut self,
        acts: &[BatchActivation<'_>],
        jobs: &[BatchJob],
    ) -> Result<FpgaBatchPending, FpgaError> {
        match &mut self.transport {
            FpgaTransport::Simulated {
                slices,
                job_columns,
                has_queue,
            } => {
                if !*has_queue {
                    return Err(FpgaError::Xdma(XdmaError::QueueUnsupported { q_params: 0 }));
                }
                let mut stage = vec![0u8; DDR4_QUEUE_STAGE_BYTES];
                let plan = queue::QueuePlan::build(
                    acts,
                    jobs,
                    *job_columns,
                    queue::SIMULATED_QUEUE_DEPTH,
                    1,
                    &mut stage,
                )?;
                let mut results = vec![0u8; plan.res_len];
                let stats = queue::simulate_queue(slices, &stage, plan.jobs.len(), &mut results)?;
                Ok(FpgaBatchPending {
                    jobs: jobs.len(),
                    mode: BatchPendingMode::Simulated {
                        plan,
                        results,
                        stats,
                    },
                })
            }
            FpgaTransport::AsyncWorker(worker) => {
                let seq = worker.submit_batch(acts, jobs)?;
                Ok(FpgaBatchPending {
                    jobs: jobs.len(),
                    mode: BatchPendingMode::AsyncWorker { seq },
                })
            }
        }
    }

    /// Completes a batch, transposing job `i`'s results into `outputs[i]` (its slice's rows by
    /// its columns), and returns the batch's summed counters.
    pub fn finish_batch(
        &mut self,
        pending: FpgaBatchPending,
        outputs: &mut [ColumnMajorOut<'_>],
    ) -> Result<XdmaJobStats, FpgaError> {
        let stats = match pending.mode {
            BatchPendingMode::Simulated {
                plan,
                results,
                stats,
            } => {
                plan.scatter(&results, outputs)?;
                stats
            }
            BatchPendingMode::AsyncWorker { seq } => {
                let FpgaTransport::AsyncWorker(worker) = &mut self.transport else {
                    return Err(FpgaError::Backend(BackendError::HardwareUnavailable(
                        "pending async worker batch given to synchronous FPGA backend",
                    )));
                };
                worker.finish_batch(seq, outputs)?
            }
        };
        self.last_stats = Some(stats);
        Ok(stats)
    }

    /// Drops a batch without reading its results; a live batch still in flight is drained so
    /// the engine is idle again (the batch counterpart of [`Self::abandon_pending`]).
    pub fn abandon_batch(&mut self, pending: FpgaBatchPending) {
        if let (BatchPendingMode::AsyncWorker { seq }, FpgaTransport::AsyncWorker(worker)) =
            (pending.mode, &mut self.transport)
        {
            worker.abandon(seq);
        }
    }

    /// Runs a batch synchronously; `outputs[i]` is job `i`'s column-major result
    /// (`columns * rows` floats, `output[col * rows + row]`).
    pub fn execute_batch(
        &mut self,
        acts: &[BatchActivation<'_>],
        jobs: &[BatchJob],
        outputs: &mut [&mut [f32]],
    ) -> Result<XdmaJobStats, FpgaError> {
        if outputs.len() != jobs.len() {
            return Err(FpgaError::OutputLengthMismatch {
                expected: jobs.len(),
                actual: outputs.len(),
            });
        }
        let mut views = Vec::with_capacity(jobs.len());
        for (out, job) in outputs.iter_mut().zip(jobs) {
            views.push(ColumnMajorOut::contiguous(out, job.slice().rows())?);
        }
        let pending = self.submit_batch(acts, jobs)?;
        self.finish_batch(pending, &mut views)
    }
}

fn validate_job_columns(job_columns: usize) -> Result<usize, FpgaError> {
    if job_columns == 0 || job_columns > FPGA_MAX_JOB_COLUMNS {
        return Err(FpgaError::InvalidJobColumns(job_columns));
    }
    Ok(job_columns)
}

impl RowSliceBackend for FpgaBackend {
    type Pending = FpgaPending;

    fn capabilities(&self) -> &DeviceCapabilities {
        self.profile.capabilities()
    }

    fn submit_row_slice(&mut self, job: &RowSliceJob<'_>) -> Result<Self::Pending, BackendError> {
        job.validate()?;

        match &mut self.transport {
            FpgaTransport::Simulated { .. } => {
                let mut values = vec![0.0_f32; job.output_len()];
                job.eval_reference(&mut values)?;
                Ok(FpgaPending {
                    rows: job.rows.len(),
                    columns: job.columns.get(),
                    mode: PendingMode::Reference { values },
                })
            }
            FpgaTransport::AsyncWorker(_) => {
                let slice = self.bound_slice.ok_or(BackendError::HardwareUnavailable(
                    "async FPGA requires a bound uploaded DDR4 slice before submit_row_slice",
                ))?;
                let nb = job.shape.super_blocks_per_row();
                let n_rows = job.rows.len();
                if slice.rows != n_rows || slice.super_blocks_per_row != nb {
                    return Err(BackendError::WeightSliceLengthMismatch {
                        expected: slice.rows * slice.super_blocks_per_row,
                        actual: n_rows * nb,
                    });
                }
                self.submit_uploaded_slice(slice, job.activation_blocks, job.columns)
                    .map_err(|_| {
                        BackendError::HardwareUnavailable("FPGA async submit_uploaded_slice failed")
                    })
            }
        }
    }

    fn finish_row_slice(
        &mut self,
        pending: Self::Pending,
        output: &mut [f32],
    ) -> Result<(), BackendError> {
        let expected = pending.rows * pending.columns;
        if output.len() != expected {
            self.abandon_pending(pending);
            return Err(BackendError::OutputSliceLengthMismatch {
                expected,
                actual: output.len(),
            });
        }
        ColumnMajorOut::contiguous(output, pending.rows)
            .and_then(|out| self.finish_uploaded_slice(pending, out))
            .map(|_| ())
            .map_err(|err| match err {
                FpgaError::OutputLengthMismatch { expected, actual } => {
                    BackendError::OutputSliceLengthMismatch { expected, actual }
                }
                FpgaError::Backend(be) => be,
                _ => BackendError::HardwareUnavailable("FPGA async finish_uploaded_slice failed"),
            })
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
        assert_eq!(ku5p.capabilities().supported_quants(), &[QuantType::Iq4Xs]);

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

        let mut fpga =
            FpgaBackend::new_simulated(FpgaBoardProfile::kintex_ku5p(false)?, n_rows, 4)?;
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

    fn synthetic_slice(
        n_rows: usize,
        nb: usize,
        k: usize,
    ) -> Result<(Vec<Iq4XsBlock>, Vec<Q8KBlock>), Box<dyn std::error::Error>> {
        let mut weights = Vec::with_capacity(n_rows * nb);
        for r in 0..n_rows {
            for b in 0..nb {
                let mut qs = [0u8; 128];
                for (i, byte) in qs.iter_mut().enumerate() {
                    let lo = ((r * 3 + b * 7 + i * 5) & 0x0f) as u8;
                    let hi = ((r * 9 + b * 11 + i * 3 + 4) & 0x0f) as u8;
                    *byte = lo | (hi << 4);
                }
                weights.push(Iq4XsBlock::from_parts(
                    [0x3800, 0xb400, 0x2c00][r % 3],
                    ((r * 131 + b * 17) & 0xffff) as u16,
                    [r as u8, b as u8, 0x5a, 0xa5],
                    qs,
                ));
            }
        }
        let mut acts = Vec::with_capacity(k * nb);
        for c in 0..k {
            for b in 0..nb {
                let mut raw = [0.0_f32; QK_K];
                for (i, v) in raw.iter_mut().enumerate() {
                    *v = (((i * 3 + c * 41 + b * 13) % 251) as f32 - 125.0) * 0.011;
                }
                acts.push(Q8KBlock::quantize(&raw)?);
            }
        }
        Ok((weights, acts))
    }

    #[test]
    fn k_column_jobs_chunk_by_engine_width_and_stay_bit_exact()
    -> Result<(), Box<dyn std::error::Error>> {
        let n_rows = 12usize;
        let nb = 3usize;
        let (weights, acts) = synthetic_slice(n_rows, nb, 8)?;
        let beats_per_job = (burst_weight_byte_len(nb, n_rows)? / FPGA_AXI_BEAT_BYTES) as u64;
        for job_columns in 1..=4usize {
            let profile = FpgaBoardProfile::kintex_ku5p(false)?;
            let mut sync = FpgaBackend::new_simulated(profile.clone(), n_rows, job_columns)?;
            let mut asynch = FpgaBackend::new_simulated_async(profile, n_rows, job_columns, None)?;
            assert_eq!(sync.job_columns(), job_columns);
            assert_eq!(asynch.job_columns(), job_columns);
            let h_sync = sync.upload_iq4_xs_slice(&weights, nb, n_rows)?;
            let h_async = asynch.upload_iq4_xs_slice(&weights, nb, n_rows)?;
            for k in 1..=8usize {
                let cols = ColumnBatch::new(k)?;
                let mut out_sync = vec![f32::NAN; k * n_rows];
                let mut out_async = vec![f32::NAN; k * n_rows];
                let st_sync =
                    sync.execute_uploaded_slice(h_sync, &acts[..k * nb], cols, &mut out_sync)?;
                let st_async = asynch.execute_uploaded_slice(
                    h_async,
                    &acts[..k * nb],
                    cols,
                    &mut out_async,
                )?;
                let jobs = k.div_ceil(job_columns) as u64;
                for st in [st_sync, st_async] {
                    assert_eq!(st.jobs, jobs, "K_MAX={job_columns} k={k}");
                    assert_eq!(st.rows_written, (k * n_rows) as u64);
                    assert_eq!(st.beats_written, jobs * beats_per_job);
                }
                for c in 0..k {
                    let a_col = &acts[c * nb..(c + 1) * nb];
                    for r in 0..n_rows {
                        let expected = vec_dot_iq4_xs_q8_k(&weights[r * nb..(r + 1) * nb], a_col)?;
                        assert_eq!(expected.to_bits(), out_sync[c * n_rows + r].to_bits());
                        assert_eq!(expected.to_bits(), out_async[c * n_rows + r].to_bits());
                    }
                }
            }
        }
        assert!(matches!(
            FpgaBackend::new_simulated(FpgaBoardProfile::kintex_ku5p(false)?, n_rows, 0),
            Err(FpgaError::InvalidJobColumns(0))
        ));
        assert!(matches!(
            FpgaBackend::new_simulated_async(
                FpgaBoardProfile::kintex_ku5p(false)?,
                n_rows,
                FPGA_MAX_JOB_COLUMNS + 1,
                None
            ),
            Err(FpgaError::InvalidJobColumns(_))
        ));
        Ok(())
    }

    #[test]
    fn async_worker_matches_reference_across_k_recovers_abandoned_pending_and_validates_cpu()
    -> Result<(), Box<dyn std::error::Error>> {
        let n_rows = 16usize;
        let nb = 4usize;

        let mut weights = Vec::with_capacity(n_rows * nb);
        for r in 0..n_rows {
            for b in 0..nb {
                let mut qs = [0u8; 128];
                for (i, byte) in qs.iter_mut().enumerate() {
                    let lo = ((r * 5 + b * 13 + i * 7) & 0x0f) as u8;
                    let hi = ((r * 11 + b * 3 + i * 5 + 2) & 0x0f) as u8;
                    *byte = lo | (hi << 4);
                }
                weights.push(Iq4XsBlock::from_parts(
                    0x3800,
                    0xa5a5,
                    [0x21, 0x43, 0x65, 0x87],
                    qs,
                ));
            }
        }

        let mut acts = Vec::with_capacity(8 * nb);
        for c in 0..8usize {
            for b in 0..nb {
                let mut raw = [0.0_f32; QK_K];
                for (i, v) in raw.iter_mut().enumerate() {
                    *v = (((i + c * 19 + b * 23) as f32) - 110.0) * 0.012;
                }
                acts.push(Q8KBlock::quantize(&raw)?);
            }
        }

        // Invalid CPU index must fail cleanly during worker startup without hanging.
        let bad_pin = FpgaBackend::new_simulated_async(
            FpgaBoardProfile::kintex_ku5p(false)?,
            n_rows,
            4,
            Some(9999),
        );
        assert!(matches!(
            bad_pin,
            Err(FpgaError::InvalidCpuAffinity { cpu: 9999, .. })
        ));

        let mut fpga = FpgaBackend::new_simulated_async(
            FpgaBoardProfile::kintex_ku5p(false)?,
            n_rows,
            4,
            None,
        )?;
        assert!(fpga.is_async_worker());
        assert!(!fpga.is_hardware());
        let handle = fpga.upload_iq4_xs_slice(&weights, nb, n_rows)?;

        // Verify K=1, K=2, K=3, K=8 bit-exactness across the lock-free SPSC ring.
        for k in [1usize, 2, 3, 8] {
            let cols = ColumnBatch::new(k)?;
            let mut out = vec![0.0_f32; k * n_rows];
            let stats = fpga.execute_uploaded_slice(handle, &acts[..k * nb], cols, &mut out)?;
            assert_eq!(stats.rows_written, (k * n_rows) as u64);
            for c in 0..k {
                let a_col = &acts[c * nb..(c + 1) * nb];
                for r in 0..n_rows {
                    let expected = vec_dot_iq4_xs_q8_k(&weights[r * nb..(r + 1) * nb], a_col)?;
                    assert_eq!(expected.to_bits(), out[c * n_rows + r].to_bits());
                }
            }
        }

        // Stale `FpgaPending` (even with a wrong output shape) must fail with
        // `WorkerSequenceMismatch` WITHOUT draining or clobbering an active in-flight job.
        let stale_p1 = fpga.submit_uploaded_slice(handle, &acts[..nb], ColumnBatch::new(1)?)?;
        let live_p2 = fpga.submit_uploaded_slice(handle, &acts[..2 * nb], ColumnBatch::new(2)?)?;
        let mut wrong_len = vec![0.0_f32; 3 * n_rows];
        assert!(matches!(
            fpga.finish_uploaded_slice(
                stale_p1,
                ColumnMajorOut::contiguous(&mut wrong_len, n_rows)?
            ),
            Err(FpgaError::WorkerSequenceMismatch { .. })
        ));
        let mut live_out = vec![0.0_f32; 2 * n_rows];
        // Strided destination: the two columns land `n_rows + 3` floats apart.
        let stride = n_rows + 3;
        let mut live_strided = vec![f32::NAN; stride + n_rows];
        fpga.finish_uploaded_slice(
            live_p2,
            ColumnMajorOut::strided(&mut live_strided, n_rows, 2, stride)?,
        )?;
        for c in 0..2 {
            live_out[c * n_rows..(c + 1) * n_rows]
                .copy_from_slice(&live_strided[c * stride..c * stride + n_rows]);
        }
        assert!(live_strided[n_rows..stride].iter().all(|v| v.is_nan()));
        for c in 0..2 {
            let a_col = &acts[c * nb..(c + 1) * nb];
            for r in 0..n_rows {
                let expected = vec_dot_iq4_xs_q8_k(&weights[r * nb..(r + 1) * nb], a_col)?;
                assert_eq!(expected.to_bits(), live_out[c * n_rows + r].to_bits());
            }
        }

        // Matched `FpgaPending` with a mismatched output shape drains cleanly so subsequent jobs succeed.
        let bad_out_p = fpga.submit_uploaded_slice(handle, &acts[..nb], ColumnBatch::new(1)?)?;
        let mut short_out = vec![0.0_f32; n_rows - 1];
        assert!(matches!(
            fpga.finish_uploaded_slice(bad_out_p, ColumnMajorOut::contiguous(&mut short_out, n_rows - 1)?),
            Err(FpgaError::OutputLengthMismatch { expected, actual })
                if expected == n_rows && actual == n_rows - 1
        ));

        // Unknown slice handle propagates worker error cleanly without poisoning subsequent jobs.
        let bogus_handle = UploadedWeightSlice {
            ddr_base: 0x10_0000,
            byte_len: handle.byte_len(),
            rows: n_rows,
            super_blocks_per_row: nb,
        };
        let mut out1 = vec![0.0_f32; n_rows];
        assert!(
            fpga.execute_uploaded_slice(bogus_handle, &acts[..nb], ColumnBatch::new(1)?, &mut out1)
                .is_err()
        );

        // Worker remains healthy and bit-exact after error + abandoned job.
        fpga.execute_uploaded_slice(handle, &acts[..nb], ColumnBatch::new(1)?, &mut out1)?;
        for r in 0..n_rows {
            let expected = vec_dot_iq4_xs_q8_k(&weights[r * nb..(r + 1) * nb], &acts[..nb])?;
            assert_eq!(expected.to_bits(), out1[r].to_bits());
        }
        Ok(())
    }

    #[test]
    fn call_probe_records_one_timeline_per_finished_call_only_while_on()
    -> Result<(), Box<dyn std::error::Error>> {
        let (n_rows, nb, k) = (8usize, 2usize, 2usize);
        let (weights, acts) = synthetic_slice(n_rows, nb, k)?;
        let profile = FpgaBoardProfile::kintex_ku5p(false)?;
        let mut fpga = FpgaBackend::new_simulated_async(profile, n_rows, 4, None)?;
        let slice = fpga.upload_iq4_xs_slice(&weights, nb, n_rows)?;
        let cols = ColumnBatch::new(k)?;
        let mut out = vec![0.0_f32; k * n_rows];

        fpga.execute_uploaded_slice(slice, &acts, cols, &mut out)?;
        assert_eq!(fpga.last_call_timing(), None);

        fpga.set_call_probe(true)?;
        fpga.execute_uploaded_slice(slice, &acts, cols, &mut out)?;
        let t = fpga
            .last_call_timing()
            .ok_or("probed call left no timeline")?;
        assert!(t.latency_ns >= t.worker_ns);
        // The simulated executor runs no XDMA jobs, so no host job phases are recorded.
        assert_eq!(t.phases, JobPhaseTimes::default());

        // A pending call that is abandoned leaves no timeline behind.
        let pending = fpga.submit_uploaded_slice(slice, &acts, cols)?;
        assert_eq!(fpga.last_call_timing(), None);
        fpga.abandon_pending(pending);
        assert_eq!(fpga.last_call_timing(), None);

        fpga.set_call_probe(false)?;
        fpga.execute_uploaded_slice(slice, &acts, cols, &mut out)?;
        assert_eq!(fpga.last_call_timing(), None);
        Ok(())
    }

    /// Batches through both simulated transports: two activation sets, jobs of different
    /// shapes, `NB` below the set's, resident reuse and a reload when a later job needs more
    /// columns than its half holds. Every result is bit-exact against the reference dot.
    #[test]
    fn queue_batches_are_bit_exact_and_reuse_resident_activation_sets()
    -> Result<(), Box<dyn std::error::Error>> {
        // (rows, nb, activation set, columns)
        let shapes = [
            (16, 8, 0, 1),
            (32, 8, 0, 1),
            (8, 5, 1, 2),
            (16, 6, 0, 3),
            (4, 8, 0, 2),
            (12, 4, 1, 1),
        ];
        let (_, set_a) = synthetic_slice(4, 8, 3)?;
        let (_, set_b) = synthetic_slice(4, 5, 2)?;
        let acts = [
            BatchActivation::new(&set_a, 8)?,
            BatchActivation::new(&set_b, 5)?,
        ];
        let sets: [(&[Q8KBlock], usize); 2] = [(&set_a, 8), (&set_b, 5)];

        for asynchronous in [false, true] {
            let profile = FpgaBoardProfile::kintex_ku5p(false)?;
            let mut fpga = if asynchronous {
                FpgaBackend::new_simulated_async(profile, 64, 4, None)?
            } else {
                FpgaBackend::new_simulated(profile, 64, 4)?
            };
            assert_eq!(fpga.queue_depth(), Some(512));
            let mut weights = Vec::new();
            let mut jobs = Vec::new();
            for &(rows, nb, set, k) in &shapes {
                let (w, _) = synthetic_slice(rows, nb, 1)?;
                let slice = fpga.upload_iq4_xs_slice(&w, nb, rows)?;
                jobs.push(BatchJob::new(slice, set, ColumnBatch::new(k)?));
                weights.push(w);
            }
            let mut outs: Vec<Vec<f32>> =
                shapes.iter().map(|s| vec![f32::NAN; s.0 * s.3]).collect();
            let mut views: Vec<&mut [f32]> = outs.iter_mut().map(Vec::as_mut_slice).collect();
            let stats = fpga.execute_batch(&acts, &jobs, &mut views)?;
            assert_eq!(stats.jobs, shapes.len() as u64);
            // Loads: A (1 column), B, A again with 3 columns; the rest are resident.
            assert_eq!(stats.act_loads, 3);
            let results: usize = shapes.iter().map(|s| s.0 * s.3).sum();
            assert_eq!(stats.rows_written, results as u64);

            for (((rows, nb, set, k), w), out) in shapes.iter().zip(&weights).zip(&outs) {
                let (blocks, set_nb) = sets[*set];
                for c in 0..*k {
                    let a = &blocks[c * set_nb..c * set_nb + nb];
                    for r in 0..*rows {
                        let expected = vec_dot_iq4_xs_q8_k(&w[r * nb..(r + 1) * nb], a)?;
                        assert_eq!(expected.to_bits(), out[c * rows + r].to_bits());
                    }
                }
            }

            // The single-job path still works after a batch.
            let mut out = vec![0.0_f32; 16];
            fpga.execute_uploaded_slice(
                jobs[0].slice(),
                &set_a[..8],
                ColumnBatch::new(1)?,
                &mut out,
            )?;
            assert_eq!(out, outs[0]);

            // A malformed batch fails before anything runs and leaves the backend usable.
            let bad = [BatchJob::new(jobs[0].slice(), 2, ColumnBatch::new(1)?)];
            let mut one = vec![0.0_f32; 16];
            assert!(matches!(
                fpga.execute_batch(&acts, &bad, &mut [one.as_mut_slice()]),
                Err(FpgaError::Queue(QueuePlanError::UnknownActivation {
                    job: 0,
                    activation: 2
                }))
            ));
            fpga.execute_batch(&acts, &jobs[..1], &mut [one.as_mut_slice()])?;
            assert_eq!(one, outs[0]);
        }
        Ok(())
    }
}
