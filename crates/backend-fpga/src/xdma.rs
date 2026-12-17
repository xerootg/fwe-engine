//! Pure-Rust Linux XDMA BAR0 MMIO and `pread`/`pwrite` transport for the `FWE1` FPGA engine.
//!
//! Safety and driver constraints:
//! - Control registers live at BAR0 offset `0x6000` (`mmap` of `<dev>_user`, 32 KiB).
//! - Host-to-card (H2C) and card-to-host (C2H) DDR4 transfers MUST use synchronous POSIX
//!   `pwrite`/`pread` syscalls directly, NEVER vectored `readv`/`preadv`/`writev`/`pwritev`,
//!   because the Linux XDMA driver's `read_iter` returns `-EIOCBQUEUED` on synchronous I/O.
//! - DMA bounce buffers are 4 KiB page-aligned for clean scatter-gather page mapping.

use core::fmt;
use std::time::Duration;

use fwe_core::quant::Q8KBlock;

use crate::format::{FormatError, pack_q8_k_activation_region};
use crate::job::EngineJob;

/// Expected 32-bit hardware engine identifier (`"FWE1"` in big-endian ASCII).
pub const ENGINE_ID_FWE1: u32 = 0x4657_4531;

/// FPGA engine clock frequency in Hz (333.25 MHz on the Kintex UltraScale+ XCKU5P build).
pub const ENGINE_CLOCK_HZ: f64 = 333.25e6;

/// BAR0 byte offset of the weight-engine register bank.
pub const BAR0_ENGINE_BASE: usize = 0x6000;

/// Mapped BAR0 user register window length in bytes (32 KiB).
pub const BAR0_MAP_BYTES: usize = 32_768;

/// Exclusive upper bound of the Kintex DDR4 weight region (bytes `[0 .. 0x7FF0_0000)`).
pub const DDR4_WEIGHT_REGION_END: u64 = 0x7FF0_0000;

/// DDR4 byte address of activation staging slot 0 (a job's `K` blobs back to back); slot `s`
/// starts at `DDR4_ACT_BASE + s * DDR4_ACT_SLOT_BYTES`.
pub const DDR4_ACT_BASE: u64 = 0x7FF0_0000;

/// Capacity of one activation staging slot in bytes (256 KiB; the widest region, `K = 4` at
/// `NB = 128`, is 133,120 bytes).
pub const DDR4_ACT_SLOT_BYTES: usize = 0x40000;

/// Activation buffers the engine keeps resident (`ACT_SEL` halves), each with its own DDR4
/// staging slot.
pub const ACT_SLOTS: usize = 2;

// The staging slots sit back to back between the weight region and the result slot.
const _: () = assert!(DDR4_WEIGHT_REGION_END == DDR4_ACT_BASE);
const _: () = assert!(DDR4_ACT_BASE + (ACT_SLOTS * DDR4_ACT_SLOT_BYTES) as u64 == DDR4_RES_SLOT);

/// One of the engine's resident activation buffers (the `ACT_SEL` value a job selects) and the
/// DDR4 staging slot the host uploads its region into before a `LOAD_ACT` job.
///
/// The engine tracks per buffer how many columns and super-blocks the last `LOAD_ACT` copied
/// (`h_k` / `h_nb`), and refuses (`ERR_CFG`) a job without `LOAD_ACT` that would read beyond
/// them. The host only ever reuses a buffer whose exact region it loaded, so that check never
/// fires.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActSlot(u8);

impl ActSlot {
    /// Every slot, in `ACT_SEL` order.
    pub const ALL: [Self; ACT_SLOTS] = [Self(0), Self(1)];

    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Value of the `ACT_SEL` register selecting this buffer.
    #[must_use]
    pub const fn act_sel(self) -> u32 {
        self.0 as u32
    }

    /// DDR4 byte address of this buffer's staging slot.
    #[must_use]
    pub const fn ddr_base(self) -> u64 {
        DDR4_ACT_BASE + (self.0 as u64) * (DDR4_ACT_SLOT_BYTES as u64)
    }
}

/// Fixed DDR4 byte address of the output result slot.
pub const DDR4_RES_SLOT: u64 = 0x7FF8_0000;

/// Result slot capacity in bytes (256 KiB = 65,536 `f32` results, `rows * K` per job).
pub const DDR4_RES_SLOT_BYTES: usize = 0x40000;

/// Default job completion timeout before flagging a hung FPGA engine.
pub const DEFAULT_JOB_TIMEOUT: Duration = Duration::from_secs(2);

/// BAR0 engine register byte offsets relative to `BAR0_ENGINE_BASE`.
pub mod reg {
    pub const ID: usize = 0x000;
    pub const CTRL: usize = 0x008;
    pub const STATUS: usize = 0x00C;
    pub const W_BASE: usize = 0x010;
    pub const W_LEN: usize = 0x014;
    pub const NB: usize = 0x018;
    pub const GROUPS: usize = 0x01C;
    pub const ACT_SEL: usize = 0x020;
    pub const ACT_BASE: usize = 0x024;
    pub const ACT_NB: usize = 0x028;
    pub const RES_BASE: usize = 0x02C;
    pub const JOB_SEQ: usize = 0x030;
    /// Columns per job (`1..=K_MAX`), sticky across jobs, latched at `START`.
    pub const K: usize = 0x038;
    /// Read-only engine parameters; `[7:0]` is `K_MAX` (`0` on single-column bitstreams).
    pub const PARAMS2: usize = 0x03C;
    pub const CYC_TOTAL: usize = 0x040;
    pub const BEATS_W: usize = 0x04C;
    pub const ROWS_WR: usize = 0x060;
}

/// `STATUS` register bit flags.
pub const STATUS_BUSY: u32 = 1 << 0;
pub const STATUS_DONE: u32 = 1 << 1;
pub const STATUS_ERR_SHIFT: u32 = 2;
pub const STATUS_ERR_MASK: u32 = 0x3f;
pub const STATUS_SEQ_SHIFT: u32 = 16;

/// `CTRL` register command values.
pub const CTRL_START_REUSE_ACT: u32 = 1;
pub const CTRL_START_LOAD_ACT: u32 = 3;

/// Returns `true` when `status` reports an idle completed job matching `expected_seq`.
#[must_use]
pub const fn status_is_job_done(status: u32, expected_seq: u32) -> bool {
    (status & STATUS_DONE) != 0
        && (status & STATUS_BUSY) == 0
        && (status >> STATUS_SEQ_SHIFT) == (expected_seq & 0xffff)
}

/// Extracts the 6-bit engine error field from `STATUS` (`0` means clean completion).
#[must_use]
pub const fn status_error_bits(status: u32) -> u32 {
    (status >> STATUS_ERR_SHIFT) & STATUS_ERR_MASK
}

/// Per-job hardware telemetry read from BAR0 counters after completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct XdmaJobStats {
    /// Engine jobs issued (one weight stream each).
    pub jobs: u64,
    pub cycles: u64,
    pub beats_written: u64,
    pub rows_written: u64,
    pub act_loads: u64,
    pub polls: u64,
}

impl XdmaJobStats {
    /// Converts `cycles` into nanoseconds using `ENGINE_CLOCK_HZ`.
    #[must_use]
    pub fn engine_time_ns(&self) -> f64 {
        (self.cycles as f64 / ENGINE_CLOCK_HZ) * 1e9
    }

    /// Accumulates `other` into `self` using saturating arithmetic so long sessions never wrap.
    pub fn saturating_add_assign(&mut self, other: Self) {
        self.jobs = self.jobs.saturating_add(other.jobs);
        self.cycles = self.cycles.saturating_add(other.cycles);
        self.beats_written = self.beats_written.saturating_add(other.beats_written);
        self.rows_written = self.rows_written.saturating_add(other.rows_written);
        self.act_loads = self.act_loads.saturating_add(other.act_loads);
        self.polls = self.polls.saturating_add(other.polls);
    }
}

/// Move-only token representing one K-column job executing on the `FWE1` FPGA engine.
#[derive(Debug, PartialEq, Eq)]
pub struct XdmaInFlight {
    seq: u32,
    job: EngineJob,
    act_slot: ActSlot,
    act_loaded: bool,
}

impl XdmaInFlight {
    #[must_use]
    pub const fn seq(&self) -> u32 {
        self.seq
    }

    #[must_use]
    pub const fn job(&self) -> &EngineJob {
        &self.job
    }

    /// Activation buffer the job reads.
    #[must_use]
    pub const fn act_slot(&self) -> ActSlot {
        self.act_slot
    }

    /// `true` when the job started with `LOAD_ACT` (its region was uploaded first).
    #[must_use]
    pub const fn act_loaded(&self) -> bool {
        self.act_loaded
    }
}

/// Hardware XDMA transport and protocol errors.
#[derive(Debug)]
pub enum XdmaError {
    UnsupportedPlatform,
    InvalidDevicePrefix(&'static str),
    OpenFailed {
        path: String,
        source: std::io::Error,
    },
    MmapFailed {
        path: String,
        source: std::io::Error,
    },
    AllocationFailed {
        bytes: usize,
    },
    UnexpectedEngineId {
        expected: u32,
        actual: u32,
    },
    EngineBusy {
        status: u32,
    },
    InvalidDdrAddress {
        addr: u64,
        len: usize,
    },
    ResultExceedsSlot {
        rows: usize,
        max_bytes: usize,
    },
    DmaTransferFailed {
        direction: &'static str,
        addr: u64,
        len: usize,
        source: std::io::Error,
    },
    ShortDmaTransfer {
        direction: &'static str,
        addr: u64,
        expected: usize,
        actual: usize,
    },
    JobTimeout {
        seq: u32,
        status: u32,
    },
    EngineFault {
        seq: u32,
        status: u32,
        error_bits: u32,
        rows_written: u32,
        expected_rows: u32,
        beats_written: u32,
        expected_beats: u32,
    },
    OutputLengthMismatch {
        expected: usize,
        actual: usize,
    },
    SequenceMismatch {
        expected: u32,
        actual: u32,
    },
    JobColumnsOutOfRange {
        columns: usize,
        job_columns: usize,
    },
    Format(FormatError),
}

impl From<FormatError> for XdmaError {
    fn from(value: FormatError) -> Self {
        Self::Format(value)
    }
}

impl fmt::Display for XdmaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedPlatform => {
                write!(
                    f,
                    "XDMA hardware transport is only supported on 64-bit Linux"
                )
            }
            Self::InvalidDevicePrefix(msg) => write!(f, "invalid XDMA device prefix: {msg}"),
            Self::OpenFailed { path, source } => {
                write!(f, "failed to open XDMA device node `{path}`: {source}")
            }
            Self::MmapFailed { path, source } => {
                write!(f, "failed to mmap BAR0 register node `{path}`: {source}")
            }
            Self::AllocationFailed { bytes } => {
                write!(f, "failed to allocate {bytes}-byte page-aligned DMA buffer")
            }
            Self::UnexpectedEngineId { expected, actual } => write!(
                f,
                "unexpected FPGA engine ID: expected 0x{expected:08x}, got 0x{actual:08x}"
            ),
            Self::EngineBusy { status } => {
                write!(f, "FPGA engine is busy (STATUS 0x{status:08x})")
            }
            Self::InvalidDdrAddress { addr, len } => {
                write!(f, "invalid FPGA DDR4 address 0x{addr:x} (len {len})")
            }
            Self::ResultExceedsSlot { rows, max_bytes } => write!(
                f,
                "{rows} result rows exceed FPGA DDR4 result slot capacity ({max_bytes} bytes)"
            ),
            Self::DmaTransferFailed {
                direction,
                addr,
                len,
                source,
            } => write!(
                f,
                "XDMA {direction} transfer of {len} bytes at 0x{addr:x} failed: {source}"
            ),
            Self::ShortDmaTransfer {
                direction,
                addr,
                expected,
                actual,
            } => write!(
                f,
                "short XDMA {direction} transfer at 0x{addr:x}: expected {expected} bytes, got {actual}"
            ),
            Self::JobTimeout { seq, status } => write!(
                f,
                "FPGA job seq {seq} timed out (STATUS 0x{status:08x}); engine may need bitstream reload"
            ),
            Self::EngineFault {
                seq,
                status,
                error_bits,
                rows_written,
                expected_rows,
                beats_written,
                expected_beats,
            } => write!(
                f,
                "FPGA job seq {seq} fault: STATUS 0x{status:08x} (err 0x{error_bits:02x}), \
                 ROWS_WR {rows_written} (expected {expected_rows}), \
                 BEATS_W {beats_written} (expected {expected_beats})"
            ),
            Self::OutputLengthMismatch { expected, actual } => write!(
                f,
                "output length mismatch: expected {expected}, got {actual}"
            ),
            Self::SequenceMismatch { expected, actual } => write!(
                f,
                "in-flight FPGA sequence mismatch: expected {expected}, got {actual}"
            ),
            Self::JobColumnsOutOfRange {
                columns,
                job_columns,
            } => write!(
                f,
                "{columns} columns per FPGA job outside the engine's 1..={job_columns}"
            ),
            Self::Format(err) => write!(f, "FPGA format error: {err}"),
        }
    }
}

impl std::error::Error for XdmaError {}

/// Page-aligned (4 KiB) owned host DMA bounce buffer.
pub struct AlignedBuffer {
    ptr: core::ptr::NonNull<u8>,
    len: usize,
    layout: std::alloc::Layout,
}

// SAFETY: `AlignedBuffer` owns its heap allocation exclusively with no shared aliasing.
unsafe impl Send for AlignedBuffer {}

impl fmt::Debug for AlignedBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedBuffer")
            .field("len", &self.len)
            .field("align", &self.layout.align())
            .finish()
    }
}

impl AlignedBuffer {
    /// Allocates a zeroed 4 KiB-aligned buffer of at least `min_bytes` capacity.
    pub fn new_zeroed(min_bytes: usize) -> Result<Self, XdmaError> {
        let len = min_bytes
            .max(4096)
            .checked_next_multiple_of(4096)
            .ok_or(XdmaError::AllocationFailed { bytes: min_bytes })?;
        let layout = std::alloc::Layout::from_size_align(len, 4096)
            .map_err(|_| XdmaError::AllocationFailed { bytes: len })?;
        // SAFETY: `layout.size() >= 4096` (non-zero) and alignment is a valid power of two.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = core::ptr::NonNull::new(raw).ok_or(XdmaError::AllocationFailed { bytes: len })?;
        Ok(Self { ptr, len, layout })
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` points to `self.len` initialized, owned bytes for the lifetime of `self`.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` points to `self.len` initialized, exclusively owned bytes.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `std::alloc::alloc_zeroed(self.layout)`.
        unsafe {
            std::alloc::dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

/// Geometry of a packed activation region: `columns` blobs of `nb` super-blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RegionKey {
    nb: usize,
    columns: usize,
}

/// Host mirror of one engine activation buffer.
#[derive(Debug)]
struct ResidentRegion {
    bytes: AlignedBuffer,
    key: RegionKey,
    len: usize,
    /// Set only once a job that loaded `bytes[..len]` finished clean.
    trusted: bool,
}

/// What a job must do to have its activation region in an engine buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StagedActivation {
    /// The buffer already holds exactly this region: start without `LOAD_ACT`.
    Resident(ActSlot),
    /// Upload [`ActivationCache::region`]`(slot)` to `slot.ddr_base()` and start with
    /// `LOAD_ACT`.
    Load(ActSlot),
}

/// Host mirror of the packed activation regions the engine holds in its `ACT_SLOTS` buffers.
///
/// The engine keeps both buffers across jobs, so a job whose packed region matches a buffer's
/// last *successfully* loaded one (same `NB` and `K`, every byte of every column equal) starts
/// on that buffer without `LOAD_ACT` and skips the H2C transfer. Projections that share an
/// input (FFN gate and up, or the chunks of a batch wider than `K_MAX`) therefore load it once
/// as long as at most `ACT_SLOTS` distinct regions alternate. A miss loads into an untrusted
/// buffer if there is one, else into the least recently used.
///
/// Protocol: [`stage`](Self::stage) packs the next region; on `Load(slot)` the caller DMAs
/// [`region`](Self::region)`(slot)` and starts with `LOAD_ACT`, then calls
/// [`commit`](Self::commit)`(slot)` only once the job finished clean. Any fault or timeout calls
/// [`invalidate`](Self::invalidate): the engine's copies are then unknown (it records a load at
/// accept time, before the copy can fail). Between `stage` and `commit` the loading buffer
/// counts as empty, so a failed load always reloads.
#[derive(Debug)]
pub(crate) struct ActivationCache {
    slots: [ResidentRegion; ACT_SLOTS],
    scratch: AlignedBuffer,
    /// Index of the slot used most recently (hit or load).
    mru: usize,
}

impl ActivationCache {
    /// Allocates the mirrors and the packing scratch with room for `region_bytes` each.
    pub(crate) fn new(region_bytes: usize) -> Result<Self, XdmaError> {
        let empty = || -> Result<ResidentRegion, XdmaError> {
            Ok(ResidentRegion {
                bytes: AlignedBuffer::new_zeroed(region_bytes)?,
                key: RegionKey { nb: 0, columns: 0 },
                len: 0,
                trusted: false,
            })
        };
        Ok(Self {
            slots: [empty()?, empty()?],
            scratch: AlignedBuffer::new_zeroed(region_bytes)?,
            mru: 0,
        })
    }

    /// Packs `act_blocks` (`K` columns of `nb` blocks) and decides which buffer the job uses.
    pub(crate) fn stage(
        &mut self,
        act_blocks: &[Q8KBlock],
        nb: usize,
    ) -> Result<StagedActivation, XdmaError> {
        let len = pack_q8_k_activation_region(act_blocks, nb, self.scratch.as_mut_slice())?;
        let key = RegionKey {
            nb,
            columns: act_blocks.len() / nb,
        };
        let packed = &self.scratch.as_slice()[..len];
        if let Some(hit) = self.slots.iter().position(|slot| {
            slot.trusted && slot.key == key && slot.bytes.as_slice()[..slot.len] == *packed
        }) {
            self.mru = hit;
            return Ok(StagedActivation::Resident(ActSlot::ALL[hit]));
        }
        let victim = self
            .slots
            .iter()
            .position(|slot| !slot.trusted)
            .unwrap_or((self.mru + 1) % ACT_SLOTS);
        let slot = &mut self.slots[victim];
        core::mem::swap(&mut slot.bytes, &mut self.scratch);
        slot.key = key;
        slot.len = len;
        slot.trusted = false;
        self.mru = victim;
        Ok(StagedActivation::Load(ActSlot::ALL[victim]))
    }

    /// The region staged into `slot` by the last `stage` call that returned `Load(slot)`.
    #[must_use]
    pub(crate) fn region(&self, slot: ActSlot) -> &[u8] {
        let region = &self.slots[slot.index()];
        &region.bytes.as_slice()[..region.len]
    }

    /// Records that the engine finished a clean job after loading `slot`'s staged region.
    pub(crate) const fn commit(&mut self, slot: ActSlot) {
        self.slots[slot.index()].trusted = true;
    }

    /// Forgets every engine copy so the next `stage` reloads unconditionally.
    pub(crate) fn invalidate(&mut self) {
        for slot in &mut self.slots {
            slot.trusted = false;
        }
    }

    /// Slots whose region the engine is known to hold.
    #[must_use]
    pub(crate) fn trusted_slots(&self) -> usize {
        self.slots.iter().filter(|slot| slot.trusted).count()
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod linux_impl {
    use super::*;
    use core::ffi::{c_char, c_int, c_void};
    use core::ptr::NonNull;
    use std::ffi::CString;
    use std::time::Instant;

    use crate::job::{EngineRegisters, RegisterShadow, job_columns_from_params2, program_job};

    // Linux x86_64 / aarch64 POSIX constants.
    const O_RDONLY: c_int = 0x0;
    const O_WRONLY: c_int = 0x1;
    const O_RDWR: c_int = 0x2;
    const O_CLOEXEC: c_int = 0x80000;
    const O_SYNC: c_int = 0x10_1000;
    const PROT_READ: c_int = 0x1;
    const PROT_WRITE: c_int = 0x2;
    const MAP_SHARED: c_int = 0x1;

    /// Maximum single `pread`/`pwrite` transfer chunk (1 GiB, below `i32::MAX` kernel limit).
    const MAX_DMA_CHUNK: usize = 0x4000_0000;

    /// Bounce buffer capacity for one job's activation region (one DDR4 activation slot).
    const ACT_BOUNCE_BYTES: usize = DDR4_ACT_SLOT_BYTES;

    unsafe extern "C" {
        fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
        fn close(fd: c_int) -> c_int;
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
        fn pread(fd: c_int, buf: *mut c_void, count: usize, offset: i64) -> isize;
        fn pwrite(fd: c_int, buf: *const c_void, count: usize, offset: i64) -> isize;
    }

    fn open_node(path: &str, flags: c_int) -> Result<c_int, XdmaError> {
        let c_path = CString::new(path)
            .map_err(|_| XdmaError::InvalidDevicePrefix("device path contains NUL byte"))?;
        // SAFETY: `c_path` is a valid NUL-terminated string; `flags` does not include `O_CREAT`.
        let fd = unsafe { open(c_path.as_ptr(), flags) };
        if fd < 0 {
            return Err(XdmaError::OpenFailed {
                path: path.to_owned(),
                source: std::io::Error::last_os_error(),
            });
        }
        Ok(fd)
    }

    fn read_poll_mode_sysfs() -> Option<bool> {
        let text = std::fs::read_to_string("/sys/module/xdma/parameters/poll_mode").ok()?;
        match text.trim() {
            "1" | "Y" | "y" => Some(true),
            "0" | "N" | "n" => Some(false),
            _ => None,
        }
    }

    fn write_ddr4_fd(h2c_fd: c_int, mut ddr_addr: u64, mut data: &[u8]) -> Result<(), XdmaError> {
        let end = ddr_addr
            .checked_add(data.len() as u64)
            .ok_or(XdmaError::InvalidDdrAddress {
                addr: ddr_addr,
                len: data.len(),
            })?;
        if end > i64::MAX as u64 {
            return Err(XdmaError::InvalidDdrAddress {
                addr: ddr_addr,
                len: data.len(),
            });
        }
        while !data.is_empty() {
            let chunk = data.len().min(MAX_DMA_CHUNK);
            // SAFETY: `h2c_fd` is a valid XDMA H2C fd; `data` is readable for `chunk` bytes.
            // Uses raw `pwrite` directly (never `pwritev`) to avoid XDMA `read_iter` issues.
            let rc = unsafe {
                pwrite(
                    h2c_fd,
                    data.as_ptr().cast::<c_void>(),
                    chunk,
                    ddr_addr as i64,
                )
            };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(XdmaError::DmaTransferFailed {
                    direction: "H2C",
                    addr: ddr_addr,
                    len: chunk,
                    source: err,
                });
            }
            let written = rc as usize;
            if written != chunk {
                return Err(XdmaError::ShortDmaTransfer {
                    direction: "H2C",
                    addr: ddr_addr,
                    expected: chunk,
                    actual: written,
                });
            }
            ddr_addr += written as u64;
            data = &data[written..];
        }
        Ok(())
    }

    fn read_ddr4_fd(c2h_fd: c_int, mut ddr_addr: u64, mut dst: &mut [u8]) -> Result<(), XdmaError> {
        let end = ddr_addr
            .checked_add(dst.len() as u64)
            .ok_or(XdmaError::InvalidDdrAddress {
                addr: ddr_addr,
                len: dst.len(),
            })?;
        if end > i64::MAX as u64 {
            return Err(XdmaError::InvalidDdrAddress {
                addr: ddr_addr,
                len: dst.len(),
            });
        }
        while !dst.is_empty() {
            let chunk = dst.len().min(MAX_DMA_CHUNK);
            // SAFETY: `c2h_fd` is a valid XDMA C2H fd; `dst` is writable for `chunk` bytes.
            // Uses raw `pread` directly (never `preadv`) to avoid XDMA `read_iter` panic.
            let rc = unsafe {
                pread(
                    c2h_fd,
                    dst.as_mut_ptr().cast::<c_void>(),
                    chunk,
                    ddr_addr as i64,
                )
            };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(XdmaError::DmaTransferFailed {
                    direction: "C2H",
                    addr: ddr_addr,
                    len: chunk,
                    source: err,
                });
            }
            let read = rc as usize;
            if read != chunk {
                return Err(XdmaError::ShortDmaTransfer {
                    direction: "C2H",
                    addr: ddr_addr,
                    expected: chunk,
                    actual: read,
                });
            }
            ddr_addr += read as u64;
            dst = &mut dst[read..];
        }
        Ok(())
    }

    /// RAII handle owning one `FWE1` XDMA device (`_user` BAR0 mmap + `_h2c_0` + `_c2h_0`).
    pub struct XdmaDevice {
        user_fd: c_int,
        h2c_fd: c_int,
        c2h_fd: c_int,
        bar0: NonNull<u32>,
        seq: u32,
        job_columns: usize,
        shadow: RegisterShadow,
        in_flight: Option<u32>,
        poll_mode: Option<bool>,
        timeout: Duration,
        act_cache: ActivationCache,
    }

    // SAFETY: `XdmaDevice` exclusively owns its BAR0 mmap, file descriptors, and DMA buffers.
    unsafe impl Send for XdmaDevice {}

    impl fmt::Debug for XdmaDevice {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("XdmaDevice")
                .field("seq", &self.seq)
                .field("job_columns", &self.job_columns)
                .field("in_flight", &self.in_flight)
                .field("poll_mode", &self.poll_mode)
                .field("act_trusted_slots", &self.act_cache.trusted_slots())
                .finish()
        }
    }

    impl Drop for XdmaDevice {
        fn drop(&mut self) {
            // Leave `K = 1` for hosts that never write it (it is sticky across processes).
            if self.ensure_idle().is_ok() {
                self.write_reg(reg::K, 1);
            }
            // SAFETY: `bar0` was returned by `mmap(..., BAR0_MAP_BYTES, ...)` in `open`.
            unsafe {
                let _ = munmap(self.bar0.as_ptr().cast::<c_void>(), BAR0_MAP_BYTES);
                let _ = close(self.c2h_fd);
                let _ = close(self.h2c_fd);
                let _ = close(self.user_fd);
            }
        }
    }

    impl XdmaDevice {
        /// Opens `<dev_prefix>_{user,h2c_0,c2h_0}`, maps BAR0, and verifies `FWE1` engine ID & idle status.
        pub fn open(dev_prefix: &str) -> Result<Self, XdmaError> {
            if dev_prefix.trim().is_empty() {
                return Err(XdmaError::InvalidDevicePrefix("prefix must be non-empty"));
            }
            if dev_prefix.contains('\0') {
                return Err(XdmaError::InvalidDevicePrefix(
                    "prefix must not contain NUL",
                ));
            }
            let user_path = format!("{dev_prefix}_user");
            let h2c_path = format!("{dev_prefix}_h2c_0");
            let c2h_path = format!("{dev_prefix}_c2h_0");

            // Allocate host DMA bounce buffers before opening device nodes so OOM never leaks fds/mmap.
            let act_cache = ActivationCache::new(ACT_BOUNCE_BYTES)?;
            let poll_mode = read_poll_mode_sysfs();

            let user_fd = open_node(&user_path, O_RDWR | O_SYNC | O_CLOEXEC)?;
            let h2c_fd = match open_node(&h2c_path, O_WRONLY | O_CLOEXEC) {
                Ok(fd) => fd,
                Err(err) => {
                    // SAFETY: `user_fd` was opened above and is not closed elsewhere.
                    unsafe {
                        let _ = close(user_fd);
                    }
                    return Err(err);
                }
            };
            let c2h_fd = match open_node(&c2h_path, O_RDONLY | O_CLOEXEC) {
                Ok(fd) => fd,
                Err(err) => {
                    // SAFETY: Both fds were opened above and are not closed elsewhere.
                    unsafe {
                        let _ = close(h2c_fd);
                        let _ = close(user_fd);
                    }
                    return Err(err);
                }
            };

            // SAFETY: `user_fd` is a valid XDMA BAR0 character device opened `O_RDWR | O_SYNC`.
            let mapped = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    BAR0_MAP_BYTES,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    user_fd,
                    0,
                )
            };
            let map_failed = usize::MAX as *mut c_void;
            if mapped == map_failed || mapped.is_null() {
                let source = std::io::Error::last_os_error();
                // SAFETY: All three fds were opened above and are not closed elsewhere.
                unsafe {
                    let _ = close(c2h_fd);
                    let _ = close(h2c_fd);
                    let _ = close(user_fd);
                }
                return Err(XdmaError::MmapFailed {
                    path: user_path,
                    source,
                });
            }
            let Some(bar0) = NonNull::new(mapped.cast::<u32>()) else {
                // SAFETY: Non-null already checked; unreachable fallback closes resources cleanly.
                unsafe {
                    let _ = munmap(mapped, BAR0_MAP_BYTES);
                    let _ = close(c2h_fd);
                    let _ = close(h2c_fd);
                    let _ = close(user_fd);
                }
                return Err(XdmaError::MmapFailed {
                    path: user_path,
                    source: std::io::Error::other("mmap returned null"),
                });
            };

            let mut dev = Self {
                user_fd,
                h2c_fd,
                c2h_fd,
                bar0,
                seq: 1,
                job_columns: 1,
                shadow: RegisterShadow::default(),
                in_flight: None,
                poll_mode,
                timeout: DEFAULT_JOB_TIMEOUT,
                act_cache,
            };

            let id = dev.read_reg(reg::ID);
            if id != ENGINE_ID_FWE1 {
                return Err(XdmaError::UnexpectedEngineId {
                    expected: ENGINE_ID_FWE1,
                    actual: id,
                });
            }
            let st = dev.read_reg(reg::STATUS);
            if (st & STATUS_BUSY) != 0 {
                return Err(XdmaError::EngineBusy { status: st });
            }
            // Start past any stale DONE sequence left by an earlier process.
            dev.seq = (st >> STATUS_SEQ_SHIFT).wrapping_add(1);
            dev.job_columns = job_columns_from_params2(dev.read_reg(reg::PARAMS2));
            Ok(dev)
        }

        /// Columns one job computes at most (`K_MAX` from `PARAMS2`; `1` on single-column
        /// bitstreams).
        #[must_use]
        pub const fn job_columns(&self) -> usize {
            self.job_columns
        }

        /// Returns `/sys/module/xdma/parameters/poll_mode` if readable.
        #[must_use]
        pub const fn poll_mode(&self) -> Option<bool> {
            self.poll_mode
        }

        /// Reads a 32-bit BAR0 engine register at byte offset `reg_offset` from `BAR0_ENGINE_BASE`.
        #[must_use]
        fn read_reg(&self, reg_offset: usize) -> u32 {
            debug_assert!(reg_offset.is_multiple_of(4));
            debug_assert!(BAR0_ENGINE_BASE + reg_offset + 4 <= BAR0_MAP_BYTES);
            let word_idx = (BAR0_ENGINE_BASE + reg_offset) / 4;
            // SAFETY: Private helper only called with `reg::*` constants, all 4-byte aligned
            // and strictly within `BAR0_ENGINE_BASE..BAR0_MAP_BYTES`.
            unsafe { core::ptr::read_volatile(self.bar0.as_ptr().add(word_idx)) }
        }

        /// Writes a 32-bit BAR0 engine register at byte offset `reg_offset` from `BAR0_ENGINE_BASE`.
        fn write_reg(&mut self, reg_offset: usize, value: u32) {
            debug_assert!(reg_offset.is_multiple_of(4));
            debug_assert!(BAR0_ENGINE_BASE + reg_offset + 4 <= BAR0_MAP_BYTES);
            let word_idx = (BAR0_ENGINE_BASE + reg_offset) / 4;
            // SAFETY: Private helper only called with `reg::*` constants, all 4-byte aligned
            // and strictly within `BAR0_ENGINE_BASE..BAR0_MAP_BYTES`; `&mut self` serializes writes.
            unsafe {
                core::ptr::write_volatile(self.bar0.as_ptr().add(word_idx), value);
            }
        }

        /// Writes `data` to FPGA DDR4 at byte offset `ddr_addr` via synchronous `pwrite`.
        ///
        /// Callers transferring hot buffers should pass 4 KiB-aligned memory (`AlignedBuffer`).
        pub fn write_ddr4(&self, ddr_addr: u64, data: &[u8]) -> Result<(), XdmaError> {
            write_ddr4_fd(self.h2c_fd, ddr_addr, data)
        }

        /// Reads `dst.len()` bytes from FPGA DDR4 at byte offset `ddr_addr` via synchronous `pread`.
        pub fn read_ddr4(&self, ddr_addr: u64, dst: &mut [u8]) -> Result<(), XdmaError> {
            read_ddr4_fd(self.c2h_fd, ddr_addr, dst)
        }

        /// Drains any previously abandoned in-flight job so the engine is idle before reconfiguring.
        fn ensure_idle(&mut self) -> Result<(), XdmaError> {
            if let Some(prev_seq) = self.in_flight {
                // Unknown completion status of the abandoned job: force full activation & register reload.
                self.act_cache.invalidate();
                self.shadow.invalidate();
                let start = Instant::now();
                loop {
                    let st = self.read_reg(reg::STATUS);
                    if (st & STATUS_BUSY) == 0 {
                        self.in_flight = None;
                        self.seq = (st >> STATUS_SEQ_SHIFT).wrapping_add(1);
                        break;
                    }
                    if start.elapsed() > self.timeout {
                        return Err(XdmaError::JobTimeout {
                            seq: prev_seq,
                            status: st,
                        });
                    }
                    core::hint::spin_loop();
                }
            }
            let st = self.read_reg(reg::STATUS);
            if (st & STATUS_BUSY) != 0 {
                return Err(XdmaError::EngineBusy { status: st });
            }
            Ok(())
        }

        /// Starts a non-blocking K-column IQ4_XS x Q8_K job against a pre-uploaded DDR4 slice.
        ///
        /// `act_blocks` holds the job's columns back to back (`columns * nb` blocks,
        /// `1 <= columns <= job_columns()`). The packed activation region is compared against
        /// the region the engine last loaded successfully; when every byte of all `columns`
        /// blobs matches, the H2C transfer is skipped and the job starts without `LOAD_ACT`.
        pub fn start_job(
            &mut self,
            weight_ddr_base: u64,
            weight_bytes: u64,
            nb: usize,
            n_rows: usize,
            act_blocks: &[Q8KBlock],
        ) -> Result<XdmaInFlight, XdmaError> {
            if nb == 0 || !act_blocks.len().is_multiple_of(nb) {
                return Err(XdmaError::Format(FormatError::InputBlockCountMismatch {
                    expected: nb,
                    actual: act_blocks.len(),
                }));
            }
            let job = EngineJob::new(
                weight_ddr_base,
                weight_bytes,
                nb,
                n_rows,
                act_blocks.len() / nb,
                self.job_columns,
            )?;
            self.ensure_idle()?;

            let (act_slot, need_load) = match self.act_cache.stage(act_blocks, nb)? {
                StagedActivation::Resident(slot) => (slot, false),
                StagedActivation::Load(slot) => {
                    // The cache trusts the slot only once `finish_job` commits a clean load.
                    write_ddr4_fd(self.h2c_fd, slot.ddr_base(), self.act_cache.region(slot))?;
                    (slot, true)
                }
            };

            let seq = self.seq;
            let mut shadow = core::mem::take(&mut self.shadow);
            program_job(self, &mut shadow, &job, act_slot, seq, need_load);
            self.shadow = shadow;
            self.in_flight = Some(seq);

            Ok(XdmaInFlight {
                seq,
                job,
                act_slot,
                act_loaded: need_load,
            })
        }

        /// Drains any in-flight hardware job without reading result rows (used on error paths).
        pub fn drain_in_flight(&mut self) -> Result<(), XdmaError> {
            self.ensure_idle()
        }

        /// Polls BAR0 `STATUS` until `inflight` finishes, validates its counters, and reads the
        /// job's row-major results (`rows * columns` little-endian `f32`, row `r` column `c` at
        /// float `r * columns + c`, padded to whole AXI beats) straight into `raw` with one C2H
        /// transfer. `raw` should be page-aligned and must hold `job().result_read_bytes()`.
        pub fn finish_job(
            &mut self,
            inflight: XdmaInFlight,
            raw: &mut [u8],
        ) -> Result<XdmaJobStats, XdmaError> {
            let job = inflight.job;
            let nbytes = job.result_read_bytes();
            if raw.len() < nbytes {
                return Err(XdmaError::OutputLengthMismatch {
                    expected: nbytes,
                    actual: raw.len(),
                });
            }
            if let Some(active_seq) = self.in_flight {
                if active_seq != inflight.seq {
                    return Err(XdmaError::SequenceMismatch {
                        expected: active_seq,
                        actual: inflight.seq,
                    });
                }
            } else {
                return Err(XdmaError::SequenceMismatch {
                    expected: self.seq,
                    actual: inflight.seq,
                });
            }
            let expected_results =
                u32::try_from(job.result_count()).map_err(|_| XdmaError::ResultExceedsSlot {
                    rows: job.n_rows(),
                    max_bytes: DDR4_RES_SLOT_BYTES,
                })?;

            let start = Instant::now();
            let mut polls = 0u64;
            let status = loop {
                let st = self.read_reg(reg::STATUS);
                polls += 1;
                if status_is_job_done(st, inflight.seq) {
                    break st;
                }
                if start.elapsed() > self.timeout {
                    self.act_cache.invalidate();
                    self.shadow.invalidate();
                    return Err(XdmaError::JobTimeout {
                        seq: inflight.seq,
                        status: st,
                    });
                }
                // Back off briefly (~1 us) between non-posted PCIe BAR0 reads so polling does
                // not saturate the root complex while the GPU and CPU are active.
                for _ in 0..32 {
                    core::hint::spin_loop();
                }
            };

            self.in_flight = None;
            let error_bits = status_error_bits(status);
            let cycles = self.read_reg(reg::CYC_TOTAL);
            let rows_written = self.read_reg(reg::ROWS_WR);
            let beats_written = self.read_reg(reg::BEATS_W);
            self.seq = self.seq.wrapping_add(1);

            if error_bits != 0
                || rows_written != expected_results
                || beats_written != job.weight_beats()
            {
                self.act_cache.invalidate();
                self.shadow.invalidate();
                return Err(XdmaError::EngineFault {
                    seq: inflight.seq,
                    status,
                    error_bits,
                    rows_written,
                    expected_rows: expected_results,
                    beats_written,
                    expected_beats: job.weight_beats(),
                });
            }

            if inflight.act_loaded {
                self.act_cache.commit(inflight.act_slot);
            }

            read_ddr4_fd(self.c2h_fd, DDR4_RES_SLOT, &mut raw[..nbytes])?;

            Ok(XdmaJobStats {
                jobs: 1,
                cycles: u64::from(cycles),
                beats_written: u64::from(beats_written),
                rows_written: u64::from(rows_written),
                act_loads: u64::from(inflight.act_loaded),
                polls,
            })
        }
    }

    impl EngineRegisters for XdmaDevice {
        fn write_engine_reg(&mut self, reg_offset: usize, value: u32) {
            self.write_reg(reg_offset, value);
        }
    }
}

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
mod linux_impl {
    use super::*;

    /// Non-Linux stub so `fwe-backend-fpga` compiles cleanly on all host targets.
    #[derive(Debug)]
    pub struct XdmaDevice;

    impl XdmaDevice {
        pub fn open(_dev_prefix: &str) -> Result<Self, XdmaError> {
            Err(XdmaError::UnsupportedPlatform)
        }

        #[must_use]
        pub const fn poll_mode(&self) -> Option<bool> {
            None
        }

        pub fn write_ddr4(&self, _ddr_addr: u64, _data: &[u8]) -> Result<(), XdmaError> {
            Err(XdmaError::UnsupportedPlatform)
        }

        pub fn read_ddr4(&self, _ddr_addr: u64, _dst: &mut [u8]) -> Result<(), XdmaError> {
            Err(XdmaError::UnsupportedPlatform)
        }

        #[must_use]
        pub const fn job_columns(&self) -> usize {
            1
        }

        pub fn start_job(
            &mut self,
            _weight_ddr_base: u64,
            _weight_bytes: u64,
            _nb: usize,
            _n_rows: usize,
            _act_blocks: &[Q8KBlock],
        ) -> Result<XdmaInFlight, XdmaError> {
            Err(XdmaError::UnsupportedPlatform)
        }

        pub fn drain_in_flight(&mut self) -> Result<(), XdmaError> {
            Err(XdmaError::UnsupportedPlatform)
        }

        pub fn finish_job(
            &mut self,
            _inflight: XdmaInFlight,
            _raw: &mut [u8],
        ) -> Result<XdmaJobStats, XdmaError> {
            Err(XdmaError::UnsupportedPlatform)
        }
    }
}

pub use linux_impl::XdmaDevice;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::FPGA_ACT_BLOB_MAX_BYTES;

    #[test]
    fn status_helpers_decode_done_busy_seq_and_errors() {
        let seq = 0x1234u32;
        let done_clean = (seq << STATUS_SEQ_SHIFT) | STATUS_DONE;
        assert!(status_is_job_done(done_clean, seq));
        assert_eq!(status_error_bits(done_clean), 0);

        let still_busy = done_clean | STATUS_BUSY;
        assert!(!status_is_job_done(still_busy, seq));

        let wrong_seq = ((seq + 1) << STATUS_SEQ_SHIFT) | STATUS_DONE;
        assert!(!status_is_job_done(wrong_seq, seq));

        let with_err = done_clean | (0x15 << STATUS_ERR_SHIFT);
        assert!(status_is_job_done(with_err, seq));
        assert_eq!(status_error_bits(with_err), 0x15);
    }

    #[test]
    fn aligned_buffer_is_4kib_aligned_zeroed_and_rejects_overflow() -> Result<(), XdmaError> {
        let buf = AlignedBuffer::new_zeroed(100)?;
        assert_eq!(buf.len(), 4096);
        assert_eq!((buf.as_slice().as_ptr() as usize) % 4096, 0);
        assert!(buf.as_slice().iter().all(|&b| b == 0));

        let big = AlignedBuffer::new_zeroed(FPGA_ACT_BLOB_MAX_BYTES)?;
        assert_eq!(big.len(), 36_864);
        assert_eq!((big.as_slice().as_ptr() as usize) % 4096, 0);

        assert!(matches!(
            AlignedBuffer::new_zeroed(usize::MAX),
            Err(XdmaError::AllocationFailed { .. })
        ));
        Ok(())
    }

    /// `nb` activation blocks per column; column `c` is filled with `values[c]`.
    fn columns(nb: usize, values: &[f32]) -> Result<Vec<Q8KBlock>, XdmaError> {
        let mut blocks = Vec::with_capacity(nb * values.len());
        for &v in values {
            let block =
                Q8KBlock::quantize(&[v; fwe_core::quant::QK_K]).map_err(FormatError::Quant)?;
            blocks.extend(core::iter::repeat_n(block, nb));
        }
        Ok(blocks)
    }

    /// Stages `blocks` and, for a load, checks the staged bytes and commits it like a clean job.
    fn stage_commit(
        cache: &mut ActivationCache,
        blocks: &[Q8KBlock],
        nb: usize,
    ) -> Result<StagedActivation, XdmaError> {
        let staged = cache.stage(blocks, nb)?;
        if let StagedActivation::Load(slot) = staged {
            let mut packed = vec![0u8; DDR4_ACT_SLOT_BYTES];
            let len = pack_q8_k_activation_region(blocks, nb, &mut packed)?;
            assert_eq!(cache.region(slot), &packed[..len]);
            cache.commit(slot);
        }
        Ok(staged)
    }

    #[test]
    fn activation_cache_reloads_unless_the_whole_packed_region_matches() -> Result<(), XdmaError> {
        use StagedActivation::{Load, Resident};
        let [s0, s1] = ActSlot::ALL;
        let nb = 20;
        let mut cache = ActivationCache::new(DDR4_ACT_SLOT_BYTES)?;
        let k3 = columns(nb, &[1.0, 2.0, 3.0])?;

        // First job loads; until a clean finish commits it, a repeat still reloads (into the
        // same, still untrusted, slot).
        assert_eq!(cache.stage(&k3, nb)?, Load(s0));
        assert_eq!(cache.stage(&k3, nb)?, Load(s0));
        cache.commit(s0);

        // Same packed region: no reload.
        assert_eq!(cache.stage(&k3, nb)?, Resident(s0));
        assert_eq!(
            cache.stage(&columns(nb, &[1.0, 2.0, 3.0])?, nb)?,
            Resident(s0)
        );

        // Same K and length, only column c > 0 changed: a different region, loaded into the
        // empty slot; both stay resident.
        let k3_col2 = columns(nb, &[1.0, 2.0, 5.0])?;
        assert_eq!(stage_commit(&mut cache, &k3_col2, nb)?, Load(s1));
        assert_eq!(cache.stage(&k3, nb)?, Resident(s0));
        assert_eq!(cache.stage(&k3_col2, nb)?, Resident(s1));

        // Different K whose columns are a prefix of a loaded region: reload, evicting the
        // least recently used slot (s0: s1 was used last).
        let k2_prefix = columns(nb, &[1.0, 2.0])?;
        assert_eq!(stage_commit(&mut cache, &k2_prefix, nb)?, Load(s0));
        assert_eq!(cache.stage(&k2_prefix, nb)?, Resident(s0));
        assert_eq!(cache.stage(&k3_col2, nb)?, Resident(s1));
        assert_eq!(stage_commit(&mut cache, &k3, nb)?, Load(s0));
        assert_eq!(cache.trusted_slots(), 2);

        // A fault or timeout forgets both copies.
        cache.invalidate();
        assert_eq!(cache.trusted_slots(), 0);
        assert_eq!(cache.stage(&k3, nb)?, Load(s0));
        assert_eq!(cache.stage(&k3_col2, nb)?, Load(s0));
        Ok(())
    }

    #[test]
    fn activation_cache_alternating_inputs_hit_both_slots_and_evict_lru() -> Result<(), XdmaError> {
        use StagedActivation::{Load, Resident};
        let [s0, s1] = ActSlot::ALL;
        let nb = 4;
        let mut cache = ActivationCache::new(DDR4_ACT_SLOT_BYTES)?;
        let x = columns(nb, &[0.5])?;
        let h = columns(nb, &[-0.25])?;
        let y = columns(nb, &[0.75])?;

        // gate(x), up(x), down(h), then gate/up of x again: x loads once.
        assert_eq!(stage_commit(&mut cache, &x, nb)?, Load(s0));
        assert_eq!(stage_commit(&mut cache, &x, nb)?, Resident(s0));
        assert_eq!(stage_commit(&mut cache, &h, nb)?, Load(s1));
        assert_eq!(stage_commit(&mut cache, &x, nb)?, Resident(s0));
        assert_eq!(stage_commit(&mut cache, &h, nb)?, Resident(s1));

        // A third region evicts the least recently used one (x, s0), then x evicts h.
        assert_eq!(stage_commit(&mut cache, &y, nb)?, Load(s0));
        assert_eq!(stage_commit(&mut cache, &h, nb)?, Resident(s1));
        assert_eq!(stage_commit(&mut cache, &x, nb)?, Load(s0));
        assert_eq!(stage_commit(&mut cache, &y, nb)?, Load(s1));
        assert_eq!(stage_commit(&mut cache, &x, nb)?, Resident(s0));

        // An uncommitted load (fault before the clean finish) is never reused, and it is the
        // slot the next miss loads into.
        let z = columns(nb, &[2.0])?;
        assert_eq!(cache.stage(&z, nb)?, Load(s1));
        assert_eq!(cache.stage(&z, nb)?, Load(s1));
        assert_eq!(cache.stage(&x, nb)?, Resident(s0));
        assert_eq!(cache.stage(&h, nb)?, Load(s1));

        // Same bytes under a different geometry never match: one column of 2 * nb blocks is
        // not two columns of nb blocks.
        let two = columns(nb, &[1.0, 1.0])?;
        let one_wide = columns(2 * nb, &[1.0])?;
        let mut cache = ActivationCache::new(DDR4_ACT_SLOT_BYTES)?;
        assert_eq!(stage_commit(&mut cache, &two, nb)?, Load(s0));
        assert_eq!(stage_commit(&mut cache, &one_wide, 2 * nb)?, Load(s1));
        Ok(())
    }

    #[test]
    fn open_rejects_empty_or_missing_device_gracefully() {
        assert!(matches!(
            XdmaDevice::open(""),
            Err(XdmaError::InvalidDevicePrefix(_) | XdmaError::UnsupportedPlatform)
        ));
        assert!(matches!(
            XdmaDevice::open("/dev/nonexistent_fwe_xdma99"),
            Err(XdmaError::OpenFailed { .. } | XdmaError::UnsupportedPlatform)
        ));
    }
}
