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

use crate::format::{FPGA_AXI_BEAT_BYTES, FPGA_ROWS_PER_GROUP, FormatError};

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

/// Fixed DDR4 byte address of the activation upload slot.
pub const DDR4_ACT_SLOT: u64 = 0x7FF0_0000;

/// Fixed DDR4 byte address of the output result slot.
pub const DDR4_RES_SLOT: u64 = 0x7FF8_0000;

/// Result slot capacity in bytes (256 KiB = 65,536 `f32` row outputs).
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
        self.cycles = self.cycles.saturating_add(other.cycles);
        self.beats_written = self.beats_written.saturating_add(other.beats_written);
        self.rows_written = self.rows_written.saturating_add(other.rows_written);
        self.act_loads = self.act_loads.saturating_add(other.act_loads);
        self.polls = self.polls.saturating_add(other.polls);
    }
}

/// Move-only token representing one single-column job executing on the `FWE1` FPGA engine.
#[derive(Debug, PartialEq, Eq)]
pub struct XdmaInFlight {
    seq: u32,
    n_rows: usize,
    expected_beats: u32,
    act_loaded: bool,
    pending_act_len: Option<usize>,
}

impl XdmaInFlight {
    #[must_use]
    pub const fn seq(&self) -> u32 {
        self.seq
    }

    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    #[must_use]
    pub const fn expected_beats(&self) -> u32 {
        self.expected_beats
    }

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

    use crate::format::{burst_weight_byte_len, pack_q8_k_activation_blob};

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

    /// Number of 32-bit registers covered by the BAR0 shadow cache (`0x000..0x040`).
    const SHADOW_REGS: usize = 0x40 / 4;

    /// Bounce buffer capacity for activation blobs (64 KiB, comfortably above `FPGA_ACT_BLOB_MAX_BYTES`).
    const ACT_BOUNCE_BYTES: usize = 65_536;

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
        shadow: [u32; SHADOW_REGS],
        shadow_valid: bool,
        in_flight: Option<u32>,
        poll_mode: Option<bool>,
        timeout: Duration,
        act_cached: AlignedBuffer,
        act_scratch: AlignedBuffer,
        act_cached_len: usize,
        res_bounce: AlignedBuffer,
    }

    // SAFETY: `XdmaDevice` exclusively owns its BAR0 mmap, file descriptors, and DMA buffers.
    unsafe impl Send for XdmaDevice {}

    impl fmt::Debug for XdmaDevice {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("XdmaDevice")
                .field("seq", &self.seq)
                .field("in_flight", &self.in_flight)
                .field("poll_mode", &self.poll_mode)
                .field("act_cached_len", &self.act_cached_len)
                .finish()
        }
    }

    impl Drop for XdmaDevice {
        fn drop(&mut self) {
            if self.in_flight.is_some() {
                let _ = self.ensure_idle();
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
            let act_cached = AlignedBuffer::new_zeroed(ACT_BOUNCE_BYTES)?;
            let act_scratch = AlignedBuffer::new_zeroed(ACT_BOUNCE_BYTES)?;
            let res_bounce = AlignedBuffer::new_zeroed(DDR4_RES_SLOT_BYTES)?;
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
                shadow: [0; SHADOW_REGS],
                shadow_valid: false,
                in_flight: None,
                poll_mode,
                timeout: DEFAULT_JOB_TIMEOUT,
                act_cached,
                act_scratch,
                act_cached_len: 0,
                res_bounce,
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
            Ok(dev)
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

        fn write_cfg_shadowed(&mut self, reg_offset: usize, value: u32) {
            let slot = reg_offset / 4;
            if self.shadow_valid && self.shadow[slot] == value {
                return;
            }
            self.write_reg(reg_offset, value);
            self.shadow[slot] = value;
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
                self.act_cached_len = 0;
                self.shadow_valid = false;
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

        /// Starts a non-blocking single-column IQ4_XS x Q8_K job against a pre-uploaded DDR4 slice.
        ///
        /// Skips the H2C activation transfer and sets `CTRL = 1` when the activation blob matches
        /// what is already resident in the engine's on-chip activation buffer.
        pub fn start_single_column_job(
            &mut self,
            weight_ddr_base: u64,
            weight_bytes: u64,
            nb: usize,
            n_rows: usize,
            act_blocks: &[Q8KBlock],
        ) -> Result<XdmaInFlight, XdmaError> {
            let expected_w_len = burst_weight_byte_len(nb, n_rows)? as u64;
            if weight_bytes != expected_w_len
                || !weight_ddr_base.is_multiple_of(FPGA_AXI_BEAT_BYTES as u64)
            {
                return Err(XdmaError::InvalidDdrAddress {
                    addr: weight_ddr_base,
                    len: weight_bytes as usize,
                });
            }
            let w_end =
                weight_ddr_base
                    .checked_add(weight_bytes)
                    .ok_or(XdmaError::InvalidDdrAddress {
                        addr: weight_ddr_base,
                        len: weight_bytes as usize,
                    })?;
            if w_end > DDR4_WEIGHT_REGION_END {
                return Err(XdmaError::InvalidDdrAddress {
                    addr: weight_ddr_base,
                    len: weight_bytes as usize,
                });
            }
            if act_blocks.len() != nb {
                return Err(XdmaError::Format(FormatError::InputBlockCountMismatch {
                    expected: nb,
                    actual: act_blocks.len(),
                }));
            }
            let result_bytes = n_rows
                .checked_mul(4)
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
            let w_base_u32 =
                u32::try_from(weight_ddr_base).map_err(|_| XdmaError::InvalidDdrAddress {
                    addr: weight_ddr_base,
                    len: weight_bytes as usize,
                })?;
            let w_len_u32 =
                u32::try_from(weight_bytes).map_err(|_| XdmaError::InvalidDdrAddress {
                    addr: weight_ddr_base,
                    len: weight_bytes as usize,
                })?;
            let expected_beats = u32::try_from(weight_bytes / (FPGA_AXI_BEAT_BYTES as u64))
                .map_err(|_| XdmaError::InvalidDdrAddress {
                    addr: weight_ddr_base,
                    len: weight_bytes as usize,
                })?;

            self.ensure_idle()?;

            let blob_len = pack_q8_k_activation_blob(act_blocks, self.act_scratch.as_mut_slice())?;
            let need_load = blob_len != self.act_cached_len
                || self.act_scratch.as_slice()[..blob_len]
                    != self.act_cached.as_slice()[..blob_len];
            let pending_act_len = if need_load {
                self.act_cached_len = 0;
                self.write_ddr4(DDR4_ACT_SLOT, &self.act_scratch.as_slice()[..blob_len])?;
                core::mem::swap(&mut self.act_cached, &mut self.act_scratch);
                // Commit `act_cached_len` only after `finish_single_column_job` verifies clean URAM load.
                Some(blob_len)
            } else {
                None
            };

            self.write_cfg_shadowed(reg::W_BASE, w_base_u32);
            self.write_cfg_shadowed(reg::W_LEN, w_len_u32);
            self.write_cfg_shadowed(reg::NB, nb as u32);
            self.write_cfg_shadowed(reg::GROUPS, (n_rows / FPGA_ROWS_PER_GROUP) as u32);
            self.write_cfg_shadowed(reg::ACT_SEL, 0);
            self.write_cfg_shadowed(reg::ACT_BASE, DDR4_ACT_SLOT as u32);
            self.write_cfg_shadowed(reg::ACT_NB, nb as u32);
            self.write_cfg_shadowed(reg::RES_BASE, DDR4_RES_SLOT as u32);
            self.shadow_valid = true;

            let seq = self.seq;
            self.write_reg(reg::JOB_SEQ, seq);
            self.write_reg(
                reg::CTRL,
                if need_load {
                    CTRL_START_LOAD_ACT
                } else {
                    CTRL_START_REUSE_ACT
                },
            );
            self.in_flight = Some(seq);

            Ok(XdmaInFlight {
                seq,
                n_rows,
                expected_beats,
                act_loaded: need_load,
                pending_act_len,
            })
        }

        /// Drains any in-flight hardware job without reading result rows (used on error paths).
        pub fn drain_in_flight(&mut self) -> Result<(), XdmaError> {
            self.ensure_idle()
        }

        /// Polls BAR0 `STATUS` until `inflight` finishes, validates counters, and copies `f32` outputs.
        pub fn finish_single_column_job(
            &mut self,
            inflight: XdmaInFlight,
            out: &mut [f32],
        ) -> Result<XdmaJobStats, XdmaError> {
            if out.len() != inflight.n_rows {
                return Err(XdmaError::OutputLengthMismatch {
                    expected: inflight.n_rows,
                    actual: out.len(),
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
            let expected_rows_u32 =
                u32::try_from(inflight.n_rows).map_err(|_| XdmaError::ResultExceedsSlot {
                    rows: inflight.n_rows,
                    max_bytes: DDR4_RES_SLOT_BYTES,
                })?;
            let nbytes = inflight
                .n_rows
                .checked_mul(4)
                .and_then(|b| b.checked_next_multiple_of(FPGA_AXI_BEAT_BYTES))
                .ok_or(XdmaError::ResultExceedsSlot {
                    rows: inflight.n_rows,
                    max_bytes: DDR4_RES_SLOT_BYTES,
                })?;
            if nbytes > self.res_bounce.len() {
                return Err(XdmaError::ResultExceedsSlot {
                    rows: inflight.n_rows,
                    max_bytes: self.res_bounce.len(),
                });
            }

            let start = Instant::now();
            let mut polls = 0u64;
            let status = loop {
                let st = self.read_reg(reg::STATUS);
                polls += 1;
                if status_is_job_done(st, inflight.seq) {
                    break st;
                }
                if start.elapsed() > self.timeout {
                    self.act_cached_len = 0;
                    self.shadow_valid = false;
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
                || rows_written != expected_rows_u32
                || beats_written != inflight.expected_beats
            {
                self.act_cached_len = 0;
                self.shadow_valid = false;
                return Err(XdmaError::EngineFault {
                    seq: inflight.seq,
                    status,
                    error_bits,
                    rows_written,
                    expected_rows: expected_rows_u32,
                    beats_written,
                    expected_beats: inflight.expected_beats,
                });
            }

            if let Some(blob_len) = inflight.pending_act_len {
                self.act_cached_len = blob_len;
            }

            read_ddr4_fd(
                self.c2h_fd,
                DDR4_RES_SLOT,
                &mut self.res_bounce.as_mut_slice()[..nbytes],
            )?;

            let raw = &self.res_bounce.as_slice()[..inflight.n_rows * 4];
            for (dst, &chunk) in out.iter_mut().zip(raw.as_chunks::<4>().0.iter()) {
                *dst = f32::from_le_bytes(chunk);
            }

            Ok(XdmaJobStats {
                cycles: u64::from(cycles),
                beats_written: u64::from(beats_written),
                rows_written: u64::from(rows_written),
                act_loads: u64::from(inflight.act_loaded),
                polls,
            })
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

        pub fn start_single_column_job(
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

        pub fn finish_single_column_job(
            &mut self,
            _inflight: XdmaInFlight,
            _out: &mut [f32],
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
