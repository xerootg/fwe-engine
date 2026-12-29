//! `BAR4` Dual-Port UltraRAM (`2.00 MiB`, `64 x URAM288`) queue executor and `2 GiB` DDR4
//! hot-expert cache driver for the `FWE1` shell.
//!
//! Hardware memory map (`p2p_uram_bar_build.tcl`):
//! - `BAR0` (`32 KiB`, `<xdma>_user`): `FWE1` CSRs + `RECORDS` at `0x6000..0x7FFF`;
//!   `PARAMS2[31:16]` reports `URAM_KIB` (`2048` KiB = `2.00 MiB`).
//! - `BAR4` (`2.00 MiB`, `/sys/bus/pci/devices/<bdf>/resource4_wc` Write-Combining with
//!   `resource4` fallback): wired to **Port A** of `fwe_uram_0` (`0x00_0000..0x1F_FFFF`), visible
//!   to `fwe_0/m_axi` on **Port B** at `0x8000_0000..0x801F_FFFF` with zero MIG/DDR4 contention:
//!     * `0x00_0000..0x19_8000` (`1,632 KiB`, engine `0x8000_0000..0x8019_7FFF`): streamed
//!       4-row-burst `IQ4_XS` expert window (e.g. NVMe Peer-to-Peer target).
//!     * `0x19_8000..0x1C_0000` (`160 KiB`, engine `0x8019_8000..0x801B_FFFF`): descriptor queue
//!       + packed `Q8_K` activation staging (`URAM_STAGE_BAR4_OFFSET`), written via `BAR4` MMIO.
//!     * `0x1C_0000..0x20_0000` (`256 KiB`, engine `0x801C_0000..0x801F_FFFF`): 4 KiB-aligned
//!       row-major `f32` result arena (`URAM_RES_BAR4_OFFSET`), read back in one 256-bit XDMA
//!       `C2H` DMA burst (`pread` on `<xdma>_c2h_0`).
//! - `DDR4` (`0x0000_0000..0x7EF0_0000`, `~1.983 GiB`): read-only resident hot-expert cache
//!   populated once at load time via `<xdma>_h2c_0`.

use core::fmt;

use fwe_core::quant::{Iq4XsBlock, Q8KBlock};

use crate::format::{FormatError, burst_weight_byte_len};

/// Engine AXI base address of Port B of the `2.00 MiB` UltraRAM slave.
pub const URAM_AXI_BASE: u32 = 0x8000_0000;
/// Total byte capacity of the Dual-Port UltraRAM (`64 x URAM288 = 2.00 MiB`).
pub const URAM_TOTAL_BYTES: usize = 0x0020_0000;
/// Exclusive upper bound of the streamed weight window inside UltraRAM (`1,632 KiB` = `408 x 4 KiB`,
/// large enough for an entire 3-matrix `Qwen3-Next-80B-A3B` `IQ4_XS` expert record).
pub const URAM_STREAM_WEIGHT_BYTES: usize = 0x0019_8000;
/// `BAR4` byte offset of the descriptor + `Q8_K` activation staging region (`160 KiB`).
pub const URAM_STAGE_BAR4_OFFSET: usize = 0x0019_8000;
/// Capacity of the UltraRAM descriptor + activation staging region (`160 KiB`).
pub const URAM_STAGE_BYTES: usize = 0x0002_8000;
/// `BAR4` byte offset of the 4 KiB-aligned float result arena (`256 KiB`).
pub const URAM_RES_BAR4_OFFSET: usize = 0x001C_0000;
/// Capacity of the UltraRAM float result arena (`256 KiB`).
pub const URAM_RES_BYTES: usize = 0x0004_0000;

const RES_ALIGN: usize = 4096;

/// Extracts the UltraRAM size in KiB advertised by `PARAMS2[31:16]` (`0` on bitstreams without
/// `BAR4` UltraRAM).
#[must_use]
pub const fn uram_kib_from_params2(params2: u32) -> usize {
    (params2 >> 16) as usize
}

/// Validated 32-bit engine address slice (either in `[0, DDR4_WEIGHT_REGION_END)` or in
/// `[URAM_AXI_BASE, URAM_AXI_BASE + URAM_STREAM_WEIGHT_BYTES)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineWeightSlice {
    axi_base: u32,
    byte_len: u32,
    rows: usize,
    sb_per_row: usize,
}

impl EngineWeightSlice {
    /// Constructs a validated slice inside the UltraRAM streamed weight window (`bar4_offset` in
    /// `[0, URAM_STREAM_WEIGHT_BYTES)`).
    pub fn in_uram(
        bar4_offset: usize,
        rows: usize,
        sb_per_row: usize,
    ) -> Result<Self, UramBarError> {
        let byte_len = burst_weight_byte_len(sb_per_row, rows).map_err(UramBarError::Format)?;
        if !bar4_offset.is_multiple_of(RES_ALIGN)
            || bar4_offset
                .checked_add(byte_len)
                .is_none_or(|end| end > URAM_STREAM_WEIGHT_BYTES)
        {
            return Err(UramBarError::InvalidWeightRegion {
                axi_base: URAM_AXI_BASE
                    .saturating_add(u32::try_from(bar4_offset).unwrap_or(u32::MAX)),
                byte_len,
            });
        }
        Ok(Self {
            axi_base: URAM_AXI_BASE + bar4_offset as u32,
            byte_len: byte_len as u32,
            rows,
            sb_per_row,
        })
    }

    #[must_use]
    pub const fn axi_base(self) -> u32 {
        self.axi_base
    }

    #[must_use]
    pub const fn byte_len(self) -> u32 {
        self.byte_len
    }

    #[must_use]
    pub const fn rows(self) -> usize {
        self.rows
    }

    #[must_use]
    pub const fn sb_per_row(self) -> usize {
        self.sb_per_row
    }
}

/// Resident 3-matrix MoE expert uploaded into the card's `2 GiB` DDR4.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ddr4ResidentExpert {
    pub gate: EngineWeightSlice,
    pub up: EngineWeightSlice,
    pub down: EngineWeightSlice,
}

/// Errors produced by [`UramBarEngine`].
#[derive(Debug)]
pub enum UramBarError {
    UnsupportedPlatform,
    Io {
        context: &'static str,
        source: std::io::Error,
    },
    UnexpectedEngineId(u32),
    EngineBusy {
        status: u32,
        q_status: u32,
    },
    MissingUramCapability {
        found_kib: usize,
        required_kib: usize,
    },
    MissingQueueCapability(u32),
    InvalidBar4Resource(String),
    InvalidWeightRegion {
        axi_base: u32,
        byte_len: usize,
    },
    InvalidBatchGeometry(&'static str),
    StageOverflow(usize),
    ResultOverflow(usize),
    QueueFault {
        q_status: u32,
        status: u32,
        q_errs: u32,
    },
    QueueRecordFault {
        job_index: usize,
        record: u32,
    },
    QueueCountMismatch {
        q_status: u32,
        rows_written: u32,
        expected_rows: u64,
        beats_written: u32,
        expected_beats: u64,
    },
    QueueTimeout {
        q_status: u32,
    },
    Format(FormatError),
}

impl fmt::Display for UramBarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedPlatform => {
                write!(f, "BAR4 UltraRAM transport requires 64-bit Linux")
            }
            Self::Io { context, source } => write!(f, "{context}: {source}"),
            Self::UnexpectedEngineId(id) => {
                write!(f, "unexpected BAR0 engine ID 0x{id:08x} (want FWE1)")
            }
            Self::EngineBusy { status, q_status } => write!(
                f,
                "FPGA engine is busy (STATUS=0x{status:08x}, Q_STATUS=0x{q_status:08x})"
            ),
            Self::MissingUramCapability {
                found_kib,
                required_kib,
            } => write!(
                f,
                "FPGA bitstream reports {found_kib} KiB UltraRAM in PARAMS2 (need >= {required_kib} KiB)"
            ),
            Self::MissingQueueCapability(raw) => {
                write!(
                    f,
                    "FPGA bitstream lacks hardware descriptor queue (Q_PARAMS=0x{raw:08x})"
                )
            }
            Self::InvalidBar4Resource(msg) => write!(f, "invalid PCIe BAR4 resource: {msg}"),
            Self::InvalidWeightRegion { axi_base, byte_len } => write!(
                f,
                "invalid engine weight slice at 0x{axi_base:08x} ({byte_len} bytes)"
            ),
            Self::InvalidBatchGeometry(why) => write!(f, "invalid UltraRAM batch geometry: {why}"),
            Self::StageOverflow(bytes) => {
                write!(
                    f,
                    "UltraRAM staging overflow ({bytes} > {URAM_STAGE_BYTES} bytes)"
                )
            }
            Self::ResultOverflow(bytes) => {
                write!(
                    f,
                    "UltraRAM result overflow ({bytes} > {URAM_RES_BYTES} bytes)"
                )
            }
            Self::QueueFault {
                q_status,
                status,
                q_errs,
            } => write!(
                f,
                "FPGA queue batch fault: Q_STATUS=0x{q_status:08x} STATUS=0x{status:08x} Q_ERRS=0x{q_errs:08x}"
            ),
            Self::QueueRecordFault { job_index, record } => write!(
                f,
                "FPGA queue job {job_index} faulted: record=0x{record:0x}"
            ),
            Self::QueueCountMismatch {
                q_status,
                rows_written,
                expected_rows,
                beats_written,
                expected_beats,
            } => write!(
                f,
                "FPGA queue counter mismatch (Q_STATUS=0x{q_status:08x}): ROWS_WR={rows_written} (want {expected_rows}), BEATS_W={beats_written} (want {expected_beats})"
            ),
            Self::QueueTimeout { q_status } => {
                write!(f, "FPGA queue batch timed out: Q_STATUS=0x{q_status:08x}")
            }
            Self::Format(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for UramBarError {}

/// Cumulative hardware execution telemetry for [`UramBarEngine`].
#[derive(Debug, Clone, Copy, Default)]
pub struct UramBarStats {
    pub batches: u64,
    pub jobs: u64,
    pub ddr4_expert_hits: u64,
    pub uram_p2p_experts: u64,
    pub engine_cycles: u64,
    pub host_ns: u64,
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
#[inline]
fn flush_wc_buffers() {
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `sfence` is a standard baseline x86-64 instruction that drains WC fill buffers.
    unsafe {
        core::arch::x86_64::_mm_sfence();
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `dsb sy` drains Normal Non-Cacheable / Write-Combining gather buffers on AArch64.
    unsafe {
        core::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
}

/// Writes `bytes` (`4`-byte aligned length) to `base_ptr + bar4_offset` (`base_ptr` `>= 8`-byte
/// aligned, `bar4_offset` `4`-byte aligned within `window_len`), issuing a leading 32-bit write
/// whenever `bar4_offset % 8 == 4` so every subsequent 64-bit `write_volatile` is strictly
/// 8-byte aligned on all architectures, followed by a WC buffer drain and a non-posted 32-bit
/// `read_volatile` of the final word.
#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
fn write_aligned_mmio_window(
    base_ptr: *mut u8,
    window_len: usize,
    bar4_offset: usize,
    bytes: &[u8],
) -> Result<(), UramBarError> {
    if bytes.is_empty() {
        return Ok(());
    }
    if !bar4_offset.is_multiple_of(4)
        || !bytes.len().is_multiple_of(4)
        || bar4_offset
            .checked_add(bytes.len())
            .is_none_or(|end| end > window_len)
    {
        return Err(UramBarError::InvalidBatchGeometry(
            "BAR4 write must be 4-byte aligned and fit within 2 MiB",
        ));
    }
    debug_assert!((base_ptr as usize).is_multiple_of(8));

    let mut cur_off = bar4_offset;
    let mut rest = bytes;
    // SAFETY: `base_ptr` is `>= 8`-byte aligned and `bar4_offset + bytes.len() <= window_len`.
    // Leading `cur_off % 8 == 4` is handled via 4-byte `u32` `write_volatile`, guaranteeing
    // `base_ptr.add(cur_off)` is 8-byte aligned before casting to `*mut u64`.
    unsafe {
        if !cur_off.is_multiple_of(8) {
            let lead = u32::from_le_bytes([rest[0], rest[1], rest[2], rest[3]]);
            core::ptr::write_volatile(base_ptr.add(cur_off).cast::<u32>(), lead);
            cur_off += 4;
            rest = &rest[4..];
        }
        debug_assert!(cur_off.is_multiple_of(8));
        let (qwords, rem) = rest.as_chunks::<8>();
        let dst64 = base_ptr.add(cur_off).cast::<u64>();
        for (i, qw) in qwords.iter().enumerate() {
            core::ptr::write_volatile(dst64.add(i), u64::from_le_bytes(*qw));
        }
        if rem.len() == 4 {
            let tail_off = cur_off + qwords.len() * 8;
            let tail = u32::from_le_bytes([rem[0], rem[1], rem[2], rem[3]]);
            core::ptr::write_volatile(base_ptr.add(tail_off).cast::<u32>(), tail);
        }
        flush_wc_buffers();
        let last_word_off = bar4_offset + bytes.len() - 4;
        let _ = core::ptr::read_volatile(base_ptr.add(last_word_off).cast::<u32>());
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }
    Ok(())
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod linux {
    use super::*;
    use std::fs::{File, OpenOptions};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::FileExt;
    use std::path::Path;
    use std::sync::atomic::{Ordering, fence};
    use std::time::{Duration, Instant};

    use crate::FPGA_DDR4_ALIGNMENT;
    use crate::format::{
        FPGA_AXI_BEAT_BYTES, FPGA_MAX_SUPER_BLOCKS, FPGA_ROWS_PER_GROUP, activation_blob_len,
        pack_q8_k_activation_region, repack_iq4_xs_burst_4row,
    };
    use crate::job::job_columns_from_params2;
    use crate::queue::{
        Q_CTRL_START, Q_STATUS_BUSY, Q_STATUS_DONE, Q_STATUS_DONE_SHIFT, Q_STATUS_ERR,
        Q_STATUS_FETCH_ERR, QUEUE_DESC_BYTES, QUEUE_ERR_STRAY, QUEUE_TIMEOUT_FLOOR_BYTES_PER_SEC,
        QUEUE_TIMEOUT_PER_JOB, QueueDescriptor, QueueParams, QueueRecord, qreg,
    };
    use crate::xdma::{
        AlignedBuffer, BAR0_ENGINE_BASE, BAR0_MAP_BYTES, CTRL_CLEAR, DDR4_WEIGHT_REGION_END,
        ENGINE_ID_FWE1, STATUS_BUSY, STATUS_SEQ_SHIFT, reg, status_error_bits,
    };

    const DEFAULT_BATCH_TIMEOUT: Duration = Duration::from_secs(2);

    unsafe extern "C" {
        fn mmap(
            addr: *mut core::ffi::c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut core::ffi::c_void;
        fn munmap(addr: *mut core::ffi::c_void, length: usize) -> i32;
    }

    const PROT_READ: i32 = 0x1;
    const PROT_WRITE: i32 = 0x2;
    const MAP_SHARED: i32 = 0x01;
    const MAP_FAILED_ADDR: isize = -1;

    struct MmapWindow {
        ptr: *mut u8,
        len: usize,
    }

    // SAFETY: `UramBarEngine` requires `&mut self` for all MMIO/BAR4 mutations.
    unsafe impl Send for MmapWindow {}

    impl MmapWindow {
        fn map_rw(file: &File, len: usize, context: &'static str) -> Result<Self, UramBarError> {
            // SAFETY: Valid open file descriptor and non-zero mapping size checked by caller.
            let raw = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    len,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if (raw as isize) == MAP_FAILED_ADDR || raw.is_null() {
                return Err(UramBarError::Io {
                    context,
                    source: std::io::Error::last_os_error(),
                });
            }
            Ok(Self {
                ptr: raw.cast::<u8>(),
                len,
            })
        }
    }

    impl Drop for MmapWindow {
        fn drop(&mut self) {
            if !self.ptr.is_null() && self.len > 0 {
                // SAFETY: `ptr` and `len` came from a successful `mmap`.
                unsafe {
                    let _ = munmap(self.ptr.cast::<core::ffi::c_void>(), self.len);
                }
            }
        }
    }

    /// `BAR0` + `BAR4` (`resource4_wc` Write-Combining MMIO staging) + Port-B `C2H` Dual-Port
    /// UltraRAM engine handle.
    pub struct UramBarEngine {
        bar0: MmapWindow,
        bar4: MmapWindow,
        bar4_is_wc: bool,
        h2c: File,
        c2h: File,
        pci_bdf: String,
        bar4_bus_addr: u64,
        queue_depth: usize,
        job_columns: usize,
        ddr4_cursor: u64,
        seq_next: u16,
        poisoned_in_flight: bool,
        stage_scratch: Vec<u8>,
        res_scratch: AlignedBuffer,
        repack_scratch: Vec<u8>,
        stats: UramBarStats,
    }

    impl fmt::Debug for UramBarEngine {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("UramBarEngine")
                .field("pci_bdf", &self.pci_bdf)
                .field("bar4_bus_addr", &format_args!("0x{:x}", self.bar4_bus_addr))
                .field("bar4_is_wc", &self.bar4_is_wc)
                .field("queue_depth", &self.queue_depth)
                .field("job_columns", &self.job_columns)
                .field("ddr4_used_bytes", &self.ddr4_cursor)
                .field("stats", &self.stats)
                .finish()
        }
    }

    impl UramBarEngine {
        /// Opens `<xdma_prefix>_user` (`BAR0`), `<xdma_prefix>_h2c_0` (load-time DDR4 upload),
        /// `<xdma_prefix>_c2h_0` (256-bit burst result readback from UltraRAM Port B), and
        /// `/sys/bus/pci/devices/<pci_bdf>/resource4_wc` (falling back to `resource4` only if
        /// Write-Combining sysfs is unavailable).
        ///
        /// Note on Linux x86 PAT: `resource4_wc` MUST be mapped without a pre-existing `UC-`
        /// mapping on `[bar4_bus_addr, bar4_bus_addr + 2M)`, otherwise `track_pfn_remap` rejects
        /// the `WC` request with `-EINVAL`. Because WC/NC mappings never cache reads on x86-64 or
        /// AArch64, `_mm_sfence()`/`dsb sy` followed by `read_volatile` on the single `BAR4`
        /// mapping both drains WC fill buffers and issues a non-posted PCIe `MRd` fence.
        pub fn open(xdma_prefix: &str, pci_bdf: &str) -> Result<Self, UramBarError> {
            let user_path = format!("{xdma_prefix}_user");
            let h2c_path = format!("{xdma_prefix}_h2c_0");
            let c2h_path = format!("{xdma_prefix}_c2h_0");
            let bar0_file = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&user_path)
                .map_err(|source| UramBarError::Io {
                    context: "open XDMA BAR0 (_user)",
                    source,
                })?;
            let h2c = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&h2c_path)
                .map_err(|source| UramBarError::Io {
                    context: "open XDMA H2C (_h2c_0)",
                    source,
                })?;
            let c2h = OpenOptions::new()
                .read(true)
                .open(&c2h_path)
                .map_err(|source| UramBarError::Io {
                    context: "open XDMA C2H (_c2h_0)",
                    source,
                })?;
            let bar0 = MmapWindow::map_rw(&bar0_file, BAR0_MAP_BYTES, "mmap BAR0")?;

            let (bar4_bus_addr, bar4_len) = parse_bar4_sysfs(pci_bdf)?;
            if bar4_len < URAM_TOTAL_BYTES {
                return Err(UramBarError::InvalidBar4Resource(format!(
                    "BAR4 size {bar4_len} < {URAM_TOTAL_BYTES}"
                )));
            }

            let res4_wc_path = format!("/sys/bus/pci/devices/{pci_bdf}/resource4_wc");
            let (bar4, bar4_is_wc) = match OpenOptions::new()
                .read(true)
                .write(true)
                .open(Path::new(&res4_wc_path))
                .ok()
                .and_then(|f| MmapWindow::map_rw(&f, URAM_TOTAL_BYTES, "mmap PCI BAR4 (WC)").ok())
            {
                Some(wc) => (wc, true),
                None => {
                    let res4_path = format!("/sys/bus/pci/devices/{pci_bdf}/resource4");
                    let bar4_file = OpenOptions::new()
                        .read(true)
                        .write(true)
                        .open(Path::new(&res4_path))
                        .map_err(|source| UramBarError::Io {
                            context: "open sysfs PCI BAR4 (resource4)",
                            source,
                        })?;
                    let uc =
                        MmapWindow::map_rw(&bar4_file, URAM_TOTAL_BYTES, "mmap PCI BAR4 (UC)")?;
                    (uc, false)
                }
            };

            let res_scratch =
                AlignedBuffer::new_zeroed(URAM_RES_BYTES).map_err(|_| UramBarError::Io {
                    context: "allocate 4 KiB-aligned UltraRAM C2H result buffer",
                    source: std::io::Error::new(
                        std::io::ErrorKind::OutOfMemory,
                        "AlignedBuffer::new_zeroed failed",
                    ),
                })?;

            let mut eng = Self {
                bar0,
                bar4,
                bar4_is_wc,
                h2c,
                c2h,
                pci_bdf: pci_bdf.to_owned(),
                bar4_bus_addr,
                queue_depth: 0,
                job_columns: 1,
                ddr4_cursor: 0,
                seq_next: 1,
                poisoned_in_flight: false,
                stage_scratch: vec![0u8; URAM_STAGE_BYTES],
                res_scratch,
                repack_scratch: Vec::new(),
                stats: UramBarStats::default(),
            };

            let id = eng.read_reg(reg::ID);
            if id != ENGINE_ID_FWE1 {
                return Err(UramBarError::UnexpectedEngineId(id));
            }
            let st = eng.read_reg(reg::STATUS);
            let qs = eng.read_reg(qreg::Q_STATUS);
            if (st & STATUS_BUSY) != 0 || (qs & Q_STATUS_BUSY) != 0 {
                return Err(UramBarError::EngineBusy {
                    status: st,
                    q_status: qs,
                });
            }
            eng.seq_next = ((st >> STATUS_SEQ_SHIFT) as u16).wrapping_add(1);

            let params2 = eng.read_reg(reg::PARAMS2);
            let uram_kib = uram_kib_from_params2(params2);
            let required_kib = URAM_TOTAL_BYTES / 1024;
            if uram_kib < required_kib {
                return Err(UramBarError::MissingUramCapability {
                    found_kib: uram_kib,
                    required_kib,
                });
            }
            let q_params_raw = eng.read_reg(qreg::Q_PARAMS);
            let q_params = QueueParams::from_register(q_params_raw)
                .ok_or(UramBarError::MissingQueueCapability(q_params_raw))?;
            eng.queue_depth = q_params.depth();
            eng.job_columns = job_columns_from_params2(params2);
            Ok(eng)
        }

        #[must_use]
        pub fn pci_bdf(&self) -> &str {
            &self.pci_bdf
        }

        /// Physical PCIe bus address of `BAR4` (Port A of the `2.00 MiB` UltraRAM).
        #[must_use]
        pub const fn bar4_bus_addr(&self) -> u64 {
            self.bar4_bus_addr
        }

        /// Returns `true` when `BAR4` was mapped Write-Combining (`resource4_wc`).
        #[must_use]
        pub const fn bar4_write_combining(&self) -> bool {
            self.bar4_is_wc
        }

        #[must_use]
        pub const fn queue_depth(&self) -> usize {
            self.queue_depth
        }

        #[must_use]
        pub const fn job_columns(&self) -> usize {
            self.job_columns
        }

        #[must_use]
        pub const fn ddr4_used_bytes(&self) -> u64 {
            self.ddr4_cursor
        }

        #[must_use]
        pub const fn stats(&self) -> UramBarStats {
            self.stats
        }

        pub fn reset_stats(&mut self) {
            self.stats = UramBarStats::default();
        }

        pub fn increment_ddr4_expert_hits(&mut self, hits: u64) {
            self.stats.ddr4_expert_hits = self.stats.ddr4_expert_hits.saturating_add(hits);
        }

        pub fn increment_uram_p2p_experts(&mut self, streamed: u64) {
            self.stats.uram_p2p_experts = self.stats.uram_p2p_experts.saturating_add(streamed);
        }

        /// Issues a non-posted volatile `MRd` read of the 32-bit word at `word_offset` inside
        /// `BAR4` (`0..URAM_TOTAL_BYTES`) to flush any upstream PCIe root-port posted `MWr`
        /// buffers after a Peer-to-Peer NVMe transfer reports CQ completion.
        pub fn fence_bar4_p2p_landing(&self, word_offset: usize) -> Result<u32, UramBarError> {
            if !word_offset.is_multiple_of(4)
                || word_offset
                    .checked_add(4)
                    .is_none_or(|end| end > self.bar4.len)
            {
                return Err(UramBarError::InvalidBatchGeometry(
                    "BAR4 P2P fence offset out of 2 MiB range or unaligned",
                ));
            }
            flush_wc_buffers();
            // SAFETY: `word_offset + 4 <= self.bar4.len` and 4-byte aligned verified above.
            let word =
                unsafe { core::ptr::read_volatile(self.bar4.ptr.add(word_offset).cast::<u32>()) };
            fence(Ordering::SeqCst);
            Ok(word)
        }

        #[inline]
        fn read_reg(&self, offset: usize) -> u32 {
            debug_assert!(BAR0_ENGINE_BASE + offset + 4 <= self.bar0.len);
            // SAFETY: `offset` is word-aligned within `BAR0_MAP_BYTES`.
            unsafe {
                core::ptr::read_volatile(self.bar0.ptr.add(BAR0_ENGINE_BASE + offset).cast::<u32>())
            }
        }

        #[inline]
        fn write_reg(&mut self, offset: usize, val: u32) {
            debug_assert!(BAR0_ENGINE_BASE + offset + 4 <= self.bar0.len);
            // SAFETY: `offset` is word-aligned within `BAR0_MAP_BYTES`.
            unsafe {
                core::ptr::write_volatile(
                    self.bar0.ptr.add(BAR0_ENGINE_BASE + offset).cast::<u32>(),
                    val,
                );
            }
        }

        fn ensure_idle(&mut self) -> Result<(), UramBarError> {
            if self.poisoned_in_flight {
                let deadline = Instant::now() + DEFAULT_BATCH_TIMEOUT;
                loop {
                    let st = self.read_reg(reg::STATUS);
                    let qs = self.read_reg(qreg::Q_STATUS);
                    if (st & STATUS_BUSY) == 0 && (qs & Q_STATUS_BUSY) == 0 {
                        self.poisoned_in_flight = false;
                        self.seq_next = ((st >> STATUS_SEQ_SHIFT) as u16).wrapping_add(1);
                        break;
                    }
                    if Instant::now() >= deadline {
                        return Err(UramBarError::EngineBusy {
                            status: st,
                            q_status: qs,
                        });
                    }
                    core::hint::spin_loop();
                }
            }
            let st = self.read_reg(reg::STATUS);
            let qs = self.read_reg(qreg::Q_STATUS);
            if (st & STATUS_BUSY) != 0 || (qs & Q_STATUS_BUSY) != 0 {
                return Err(UramBarError::EngineBusy {
                    status: st,
                    q_status: qs,
                });
            }
            Ok(())
        }

        /// Writes `bytes` into `BAR4` at `bar4_offset` (`4`-byte aligned, streaming through Write-
        /// Combining `resource4_wc` when available) and enforces PCIe posted-write completion via
        /// a WC buffer drain + one non-posted `MRd` readback of the final word.
        pub fn write_bar4_fenced(
            &mut self,
            bar4_offset: usize,
            bytes: &[u8],
        ) -> Result<(), UramBarError> {
            self.ensure_idle()?;
            write_aligned_mmio_window(self.bar4.ptr, self.bar4.len, bar4_offset, bytes)
        }

        /// Uploads one 3-matrix `IQ4_XS` expert (`gate`, `up`, `down`) into the card's `2 GiB`
        /// DDR4 read-only hot-expert region (`0x0000_0000..0x7EF0_0000`), returning `Ok(None)`
        /// when insufficient DDR4 capacity remains.
        #[allow(clippy::too_many_arguments)]
        pub fn try_upload_ddr4_expert(
            &mut self,
            gate_blocks: &[Iq4XsBlock],
            up_blocks: &[Iq4XsBlock],
            down_blocks: &[Iq4XsBlock],
            hidden: usize,
            inter: usize,
        ) -> Result<Option<Ddr4ResidentExpert>, UramBarError> {
            let nb_gu = hidden / 256;
            let nb_dn = inter / 256;
            let len_gu = burst_weight_byte_len(nb_gu, inter).map_err(UramBarError::Format)?;
            let len_dn = burst_weight_byte_len(nb_dn, hidden).map_err(UramBarError::Format)?;
            let stride_gu = (len_gu as u64).next_multiple_of(FPGA_DDR4_ALIGNMENT);
            let stride_dn = (len_dn as u64).next_multiple_of(FPGA_DDR4_ALIGNMENT);
            let total_need = stride_gu.saturating_mul(2).saturating_add(stride_dn);
            if self.ddr4_cursor.saturating_add(total_need) > DDR4_WEIGHT_REGION_END {
                return Ok(None);
            }

            let gate_slice =
                self.repack_and_pwrite_ddr4(gate_blocks, nb_gu, inter, len_gu, stride_gu)?;
            let up_slice =
                self.repack_and_pwrite_ddr4(up_blocks, nb_gu, inter, len_gu, stride_gu)?;
            let down_slice =
                self.repack_and_pwrite_ddr4(down_blocks, nb_dn, hidden, len_dn, stride_dn)?;
            Ok(Some(Ddr4ResidentExpert {
                gate: gate_slice,
                up: up_slice,
                down: down_slice,
            }))
        }

        /// Uploads an already-burst-repacked 3-matrix expert record (`gate || up || down`) into
        /// the card's `2 GiB` DDR4, returning `Ok(None)` when DDR4 is full.
        pub fn try_upload_prepacked_ddr4_expert(
            &mut self,
            burst_record: &[u8],
            hidden: usize,
            inter: usize,
        ) -> Result<Option<Ddr4ResidentExpert>, UramBarError> {
            let nb_gu = hidden / 256;
            let nb_dn = inter / 256;
            let len_gu = burst_weight_byte_len(nb_gu, inter).map_err(UramBarError::Format)?;
            let len_dn = burst_weight_byte_len(nb_dn, hidden).map_err(UramBarError::Format)?;
            if burst_record.len() < 2 * len_gu + len_dn {
                return Err(UramBarError::InvalidBatchGeometry(
                    "prepacked burst record shorter than gate+up+down",
                ));
            }
            let stride_gu = (len_gu as u64).next_multiple_of(FPGA_DDR4_ALIGNMENT);
            let stride_dn = (len_dn as u64).next_multiple_of(FPGA_DDR4_ALIGNMENT);
            let total_need = stride_gu.saturating_mul(2).saturating_add(stride_dn);
            if self.ddr4_cursor.saturating_add(total_need) > DDR4_WEIGHT_REGION_END {
                return Ok(None);
            }
            let gate = self.pwrite_raw_ddr4(&burst_record[..len_gu], nb_gu, inter, stride_gu)?;
            let up =
                self.pwrite_raw_ddr4(&burst_record[len_gu..2 * len_gu], nb_gu, inter, stride_gu)?;
            let down = self.pwrite_raw_ddr4(
                &burst_record[2 * len_gu..2 * len_gu + len_dn],
                nb_dn,
                hidden,
                stride_dn,
            )?;
            Ok(Some(Ddr4ResidentExpert { gate, up, down }))
        }

        fn repack_and_pwrite_ddr4(
            &mut self,
            blocks: &[Iq4XsBlock],
            nb: usize,
            rows: usize,
            byte_len: usize,
            aligned_stride: u64,
        ) -> Result<EngineWeightSlice, UramBarError> {
            let aligned_len = usize::try_from(aligned_stride).unwrap_or(byte_len);
            self.repack_scratch.clear();
            self.repack_scratch.resize(aligned_len, 0);
            repack_iq4_xs_burst_4row(blocks, nb, rows, &mut self.repack_scratch[..byte_len])
                .map_err(UramBarError::Format)?;
            let base = self.ddr4_cursor;
            self.h2c
                .write_all_at(&self.repack_scratch[..aligned_len], base)
                .map_err(|source| UramBarError::Io {
                    context: "pwrite expert to XDMA H2C DDR4",
                    source,
                })?;
            self.ddr4_cursor += aligned_stride;
            Ok(EngineWeightSlice {
                axi_base: base as u32,
                byte_len: byte_len as u32,
                rows,
                sb_per_row: nb,
            })
        }

        fn pwrite_raw_ddr4(
            &mut self,
            raw_burst: &[u8],
            nb: usize,
            rows: usize,
            aligned_stride: u64,
        ) -> Result<EngineWeightSlice, UramBarError> {
            let byte_len = raw_burst.len();
            let aligned_len = usize::try_from(aligned_stride).unwrap_or(byte_len);
            self.repack_scratch.clear();
            self.repack_scratch.resize(aligned_len, 0);
            self.repack_scratch[..byte_len].copy_from_slice(raw_burst);
            let base = self.ddr4_cursor;
            self.h2c
                .write_all_at(&self.repack_scratch[..aligned_len], base)
                .map_err(|source| UramBarError::Io {
                    context: "pwrite prepacked expert to XDMA H2C DDR4",
                    source,
                })?;
            self.ddr4_cursor += aligned_stride;
            Ok(EngineWeightSlice {
                axi_base: base as u32,
                byte_len: byte_len as u32,
                rows,
                sb_per_row: nb,
            })
        }

        /// Executes a batch of single-column (`K = 1`) matrix-vector slices sharing one `Q8_K`
        /// activation vector (or one distinct `Q8_K` activation vector per job when `per_job_act`
        /// is `true`), staging descriptors and activations via `BAR4` Write-Combining MMIO,
        /// driving the hardware descriptor queue via `BAR0`, and reading row-major `f32` results
        /// back from UltraRAM Port B in one 256-bit XDMA `C2H` burst.
        pub fn execute_k1_slices(
            &mut self,
            slices: &[EngineWeightSlice],
            act_blocks: &[Q8KBlock],
            nb: usize,
            per_job_act: bool,
            results_out: &mut [f32],
        ) -> Result<(), UramBarError> {
            let t0 = Instant::now();
            if slices.is_empty() {
                return Ok(());
            }
            if slices.len() > self.queue_depth {
                return Err(UramBarError::InvalidBatchGeometry(
                    "slice count exceeds FPGA queue_depth",
                ));
            }
            if nb == 0 || nb > FPGA_MAX_SUPER_BLOCKS {
                return Err(UramBarError::Format(FormatError::InvalidSuperBlockCount {
                    nb,
                }));
            }
            let expected_act_blocks = if per_job_act {
                slices.len().saturating_mul(nb)
            } else {
                nb
            };
            if act_blocks.len() < expected_act_blocks {
                return Err(UramBarError::InvalidBatchGeometry(
                    "act_blocks shorter than required super-blocks",
                ));
            }
            let total_out_floats: usize = slices.iter().map(|s| s.rows).sum();
            if results_out.len() != total_out_floats {
                return Err(UramBarError::InvalidBatchGeometry(
                    "results_out length does not equal sum of slice rows",
                ));
            }

            // Refuse to overwrite `URAM_STAGE_BAR4_OFFSET` if an earlier batch is still busy.
            self.ensure_idle()?;

            let desc_bytes = slices.len() * QUEUE_DESC_BYTES;
            let blob_len = activation_blob_len(nb).map_err(UramBarError::Format)?;
            let n_blobs = if per_job_act { slices.len() } else { 1 };
            let act_start = desc_bytes.next_multiple_of(FPGA_AXI_BEAT_BYTES);
            let stage_len = (act_start + n_blobs * blob_len).next_multiple_of(FPGA_AXI_BEAT_BYTES);
            if stage_len > URAM_STAGE_BYTES {
                return Err(UramBarError::StageOverflow(stage_len));
            }

            // Pack activation blob(s) into `stage_scratch`.
            for b in 0..n_blobs {
                let src = &act_blocks[b * nb..(b + 1) * nb];
                let dst_off = act_start + b * blob_len;
                pack_q8_k_activation_region(
                    src,
                    nb,
                    &mut self.stage_scratch[dst_off..dst_off + blob_len],
                )
                .map_err(UramBarError::Format)?;
            }

            let stage_axi_base = URAM_AXI_BASE + URAM_STAGE_BAR4_OFFSET as u32;
            let res_axi_base = URAM_AXI_BASE + URAM_RES_BAR4_OFFSET as u32;
            let mut res_offsets = Vec::with_capacity(slices.len());
            let mut res_cursor = 0usize;
            let mut res_readback_end = 0usize;
            let mut expected_weight_bytes = 0u64;
            let seq_base = self.seq_next;

            for (i, slice) in slices.iter().enumerate() {
                if slice.sb_per_row != nb || !slice.rows.is_multiple_of(FPGA_ROWS_PER_GROUP) {
                    return Err(UramBarError::InvalidBatchGeometry(
                        "slice super-block count or 4-row alignment mismatch",
                    ));
                }
                let w_end = u64::from(slice.axi_base) + u64::from(slice.byte_len);
                let in_ddr4 = w_end <= DDR4_WEIGHT_REGION_END;
                let in_uram = slice.axi_base >= URAM_AXI_BASE
                    && w_end <= u64::from(URAM_AXI_BASE) + URAM_STREAM_WEIGHT_BYTES as u64;
                if !in_ddr4 && !in_uram {
                    return Err(UramBarError::InvalidWeightRegion {
                        axi_base: slice.axi_base,
                        byte_len: slice.byte_len as usize,
                    });
                }
                expected_weight_bytes += u64::from(slice.byte_len);

                let res_bytes = (slice.rows * 4).next_multiple_of(FPGA_AXI_BEAT_BYTES);
                let res_off = res_cursor;
                res_readback_end = res_off + res_bytes;
                res_cursor = (res_cursor + res_bytes).next_multiple_of(RES_ALIGN);
                if res_cursor > URAM_RES_BYTES {
                    return Err(UramBarError::ResultOverflow(res_cursor));
                }
                res_offsets.push(res_off);

                let (act_off, load, sel) = if per_job_act {
                    (act_start + i * blob_len, true, (i & 1) == 1)
                } else {
                    (act_start, i == 0, false)
                };
                let desc = QueueDescriptor {
                    w_base: slice.axi_base,
                    w_len: slice.byte_len,
                    act_base: stage_axi_base + act_off as u32,
                    res_base: res_axi_base + res_off as u32,
                    nb: nb as u8,
                    act_nb: nb as u8,
                    k: 1,
                    sel,
                    load,
                    groups: (slice.rows / FPGA_ROWS_PER_GROUP) as u16,
                    seq: seq_base.wrapping_add(i as u16),
                };
                self.stage_scratch[i * QUEUE_DESC_BYTES..(i + 1) * QUEUE_DESC_BYTES]
                    .copy_from_slice(&desc.encode());
            }

            // Copy descriptors + packed Q8_K activations to BAR4 UltraRAM with WC burst + MRd fence.
            write_aligned_mmio_window(
                self.bar4.ptr,
                self.bar4.len,
                URAM_STAGE_BAR4_OFFSET,
                &self.stage_scratch[..stage_len],
            )?;

            // Check for any stray AXI response accumulated while idle BEFORE `CTRL_CLEAR` wipes it,
            // then issue `CTRL_CLEAR` to reset sticky `DONE`, record count, `e_stray`, and
            // `h_poison[0..1]` prior to `Q_CTRL_START`.
            let idle_status = self.read_reg(reg::STATUS);
            if (status_error_bits(idle_status) & QUEUE_ERR_STRAY) != 0 {
                let q_status = self.read_reg(qreg::Q_STATUS);
                let q_errs = self.read_reg(qreg::Q_ERRS);
                self.write_reg(reg::CTRL, CTRL_CLEAR);
                return Err(UramBarError::QueueFault {
                    q_status,
                    status: idle_status,
                    q_errs,
                });
            }
            self.write_reg(reg::CTRL, CTRL_CLEAR);

            // Launch hardware descriptor queue from UltraRAM.
            self.write_reg(qreg::Q_BASE, stage_axi_base);
            self.write_reg(qreg::Q_COUNT, slices.len() as u32);
            self.write_reg(qreg::Q_CTRL, Q_CTRL_START);

            let stream_secs = (expected_weight_bytes + stage_len as u64 + res_readback_end as u64)
                as f64
                / QUEUE_TIMEOUT_FLOOR_BYTES_PER_SEC;
            let batch_timeout = DEFAULT_BATCH_TIMEOUT
                + Duration::from_secs_f64(stream_secs)
                + QUEUE_TIMEOUT_PER_JOB.saturating_mul(slices.len() as u32);
            let deadline = Instant::now() + batch_timeout;
            let q_status = loop {
                let qs = self.read_reg(qreg::Q_STATUS);
                if (qs & Q_STATUS_DONE) != 0 && (qs & Q_STATUS_BUSY) == 0 {
                    break qs;
                }
                if Instant::now() >= deadline {
                    self.poisoned_in_flight = true;
                    return Err(UramBarError::QueueTimeout { q_status: qs });
                }
                core::hint::spin_loop();
            };

            let status = self.read_reg(reg::STATUS);
            self.seq_next = ((status >> STATUS_SEQ_SHIFT) as u16).wrapping_add(1);
            let q_errs = self.read_reg(qreg::Q_ERRS);
            let n_done = (q_status >> Q_STATUS_DONE_SHIFT) as usize;
            if (q_status & Q_STATUS_FETCH_ERR) != 0 {
                return Err(UramBarError::QueueFault {
                    q_status,
                    status,
                    q_errs,
                });
            }
            for i in 0..n_done.min(slices.len()) {
                let rec = QueueRecord(self.read_reg(qreg::RECORDS + 4 * i));
                if !rec.done()
                    || rec.error_bits() != 0
                    || rec.seq() != seq_base.wrapping_add(i as u16)
                {
                    return Err(UramBarError::QueueRecordFault {
                        job_index: i,
                        record: rec.0,
                    });
                }
            }
            if (q_status & Q_STATUS_ERR) != 0
                || n_done != slices.len()
                || status_error_bits(status) != 0
                || ((q_errs >> 2) & 0x3f) != 0
            {
                return Err(UramBarError::QueueFault {
                    q_status,
                    status,
                    q_errs,
                });
            }

            let rows_written = self.read_reg(reg::ROWS_WR);
            let beats_written = self.read_reg(reg::BEATS_W);
            let expected_rows = total_out_floats as u64;
            let expected_beats = expected_weight_bytes / (FPGA_AXI_BEAT_BYTES as u64);
            if u64::from(rows_written) != expected_rows
                || u64::from(beats_written) != expected_beats
            {
                return Err(UramBarError::QueueCountMismatch {
                    q_status,
                    rows_written,
                    expected_rows,
                    beats_written,
                    expected_beats,
                });
            }

            // Read row-major f32 results from UltraRAM Port B (`res_axi_base`) in one 256-bit
            // XDMA C2H DMA burst instead of thousands of 4-byte uncached PCIe MRd round-trips.
            self.c2h
                .read_exact_at(
                    &mut self.res_scratch.as_mut_slice()[..res_readback_end],
                    u64::from(res_axi_base),
                )
                .map_err(|source| UramBarError::Io {
                    context: "pread batch results from XDMA C2H UltraRAM Port B",
                    source,
                })?;
            let res_buf = self.res_scratch.as_slice();
            let mut out_cursor = 0usize;
            for (slice, &res_off) in slices.iter().zip(&res_offsets) {
                let raw_words = &res_buf[res_off..res_off + slice.rows * 4];
                for (r, chunk) in raw_words.as_chunks::<4>().0.iter().enumerate() {
                    results_out[out_cursor + r] = f32::from_le_bytes(*chunk);
                }
                out_cursor += slice.rows;
            }

            let cyc = u64::from(self.read_reg(reg::CYC_TOTAL));
            self.stats.batches += 1;
            self.stats.jobs += slices.len() as u64;
            self.stats.engine_cycles += cyc;
            self.stats.host_ns += t0.elapsed().as_nanos() as u64;
            Ok(())
        }
    }

    fn parse_bar4_sysfs(pci_bdf: &str) -> Result<(u64, usize), UramBarError> {
        let path = format!("/sys/bus/pci/devices/{pci_bdf}/resource");
        let text = std::fs::read_to_string(&path).map_err(|source| UramBarError::Io {
            context: "read sysfs PCI resource table",
            source,
        })?;
        let line = text.lines().nth(4).ok_or_else(|| {
            UramBarError::InvalidBar4Resource(format!("missing BAR4 row in {path}"))
        })?;
        let mut parts = line.split_whitespace();
        let start_s = parts
            .next()
            .ok_or_else(|| UramBarError::InvalidBar4Resource(line.to_owned()))?;
        let end_s = parts
            .next()
            .ok_or_else(|| UramBarError::InvalidBar4Resource(line.to_owned()))?;
        let flags_s = parts
            .next()
            .ok_or_else(|| UramBarError::InvalidBar4Resource(line.to_owned()))?;
        let parse_hex = |s: &str| {
            u64::from_str_radix(s.trim_start_matches("0x"), 16)
                .map_err(|_| UramBarError::InvalidBar4Resource(line.to_owned()))
        };
        let start = parse_hex(start_s)?;
        let end = parse_hex(end_s)?;
        let flags = parse_hex(flags_s)?;
        if start == 0 || end <= start || (flags & 0x200) == 0 {
            return Err(UramBarError::InvalidBar4Resource(format!(
                "BAR4 unassigned on {pci_bdf}: `{line}`"
            )));
        }
        let len = usize::try_from(end - start + 1)
            .map_err(|_| UramBarError::InvalidBar4Resource(line.to_owned()))?;
        Ok((start, len))
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub use linux::UramBarEngine;

/// Resolves the PCIe BDF (e.g. `"0000:01:00.0"`) of `<xdma_prefix>` (e.g. `"/dev/xdma0"`) via
/// `/sys/class/xdma/<name>_user/device`.
pub fn resolve_xdma_pci_bdf(xdma_prefix: &str) -> Result<String, UramBarError> {
    let base = std::path::Path::new(xdma_prefix)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            UramBarError::InvalidBar4Resource(format!("invalid XDMA prefix `{xdma_prefix}`"))
        })?;
    let sys_link = format!("/sys/class/xdma/{base}_user/device");
    let target = std::fs::read_link(&sys_link).map_err(|source| UramBarError::Io {
        context: "read /sys/class/xdma/*_user/device symlink",
        source,
    })?;
    let bdf = target
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| UramBarError::InvalidBar4Resource(sys_link.clone()))?;
    Ok(bdf.to_owned())
}

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
#[derive(Debug)]
pub struct UramBarEngine(core::convert::Infallible);

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
impl UramBarEngine {
    pub fn open(_xdma_prefix: &str, _pci_bdf: &str) -> Result<Self, UramBarError> {
        Err(UramBarError::UnsupportedPlatform)
    }

    #[must_use]
    pub fn pci_bdf(&self) -> &str {
        match self.0 {}
    }

    #[must_use]
    pub const fn bar4_bus_addr(&self) -> u64 {
        match self.0 {}
    }

    #[must_use]
    pub const fn bar4_write_combining(&self) -> bool {
        match self.0 {}
    }

    #[must_use]
    pub const fn queue_depth(&self) -> usize {
        match self.0 {}
    }

    #[must_use]
    pub const fn job_columns(&self) -> usize {
        match self.0 {}
    }

    #[must_use]
    pub const fn ddr4_used_bytes(&self) -> u64 {
        match self.0 {}
    }

    #[must_use]
    pub const fn stats(&self) -> UramBarStats {
        match self.0 {}
    }

    pub fn reset_stats(&mut self) {
        match self.0 {}
    }

    pub fn increment_ddr4_expert_hits(&mut self, _hits: u64) {
        match self.0 {}
    }

    pub fn increment_uram_p2p_experts(&mut self, _streamed: u64) {
        match self.0 {}
    }

    pub fn fence_bar4_p2p_landing(&self, _word_offset: usize) -> Result<u32, UramBarError> {
        match self.0 {}
    }

    pub fn write_bar4_fenced(
        &mut self,
        _bar4_offset: usize,
        _bytes: &[u8],
    ) -> Result<(), UramBarError> {
        match self.0 {}
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_upload_ddr4_expert(
        &mut self,
        _gate_blocks: &[Iq4XsBlock],
        _up_blocks: &[Iq4XsBlock],
        _down_blocks: &[Iq4XsBlock],
        _hidden: usize,
        _inter: usize,
    ) -> Result<Option<Ddr4ResidentExpert>, UramBarError> {
        match self.0 {}
    }

    pub fn try_upload_prepacked_ddr4_expert(
        &mut self,
        _burst_record: &[u8],
        _hidden: usize,
        _inter: usize,
    ) -> Result<Option<Ddr4ResidentExpert>, UramBarError> {
        match self.0 {}
    }

    pub fn execute_k1_slices(
        &mut self,
        _slices: &[EngineWeightSlice],
        _act_blocks: &[Q8KBlock],
        _nb: usize,
        _per_job_act: bool,
        _results_out: &mut [f32],
    ) -> Result<(), UramBarError> {
        match self.0 {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params2_decodes_uram_kib() {
        assert_eq!(uram_kib_from_params2(0x0000_0004), 0);
        assert_eq!(uram_kib_from_params2(0x0800_0004), 2048);
    }

    #[test]
    fn uram_slice_fits_three_544kib_expert_matrices() -> Result<(), UramBarError> {
        let gate = EngineWeightSlice::in_uram(0x00_0000, 512, 8)?;
        let up = EngineWeightSlice::in_uram(0x08_8000, 512, 8)?;
        let down = EngineWeightSlice::in_uram(0x11_0000, 2048, 2)?;
        assert_eq!(gate.axi_base(), 0x8000_0000);
        assert_eq!(up.axi_base(), 0x8008_8000);
        assert_eq!(down.axi_base(), 0x8011_0000);
        assert_eq!(down.byte_len(), 557_056);
        // Overflowing into the staging region at 0x19_8000 is rejected.
        assert!(EngineWeightSlice::in_uram(0x11_1000, 2048, 2).is_err());
        Ok(())
    }

    #[test]
    fn aligned_mmio_window_handles_4byte_odd_offsets_without_misaligned_u64()
    -> Result<(), UramBarError> {
        let mut backing = vec![0u64; 32];
        let win_len = backing.len() * 8;
        let base_ptr = backing.as_mut_ptr().cast::<u8>();

        for offset in [0usize, 4, 8, 12, 28] {
            for len in [0usize, 4, 8, 12, 16, 20, 24] {
                backing.fill(0);
                let payload: Vec<u8> = (0..len)
                    .map(|k| ((k * 37 + offset + 3) & 0xff) as u8)
                    .collect();
                write_aligned_mmio_window(base_ptr, win_len, offset, &payload)?;
                // SAFETY: `backing` is live for `win_len` bytes.
                let view = unsafe { core::slice::from_raw_parts(base_ptr, win_len) };
                assert_eq!(&view[offset..offset + len], payload.as_slice());
                assert!(view[..offset].iter().all(|&b| b == 0));
                assert!(view[offset + len..].iter().all(|&b| b == 0));
            }
        }
        assert!(write_aligned_mmio_window(base_ptr, win_len, 2, &[1, 2, 3, 4]).is_err());
        assert!(write_aligned_mmio_window(base_ptr, win_len, 4, &[1, 2, 3]).is_err());
        assert!(write_aligned_mmio_window(base_ptr, win_len, win_len - 4, &[0; 8]).is_err());
        Ok(())
    }
}
