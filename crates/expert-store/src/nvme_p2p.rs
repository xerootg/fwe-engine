//! Hardened read-only userspace NVMe Peer-to-Peer (`NVMe -> FPGA BAR4 UltraRAM`) and
//! [`RecordSource`](crate::file::RecordSource) controller for 64-bit Linux with `intel_iommu=off`.
//!
//! Safety & hardware invariants:
//! - Targets an explicit PCIe BDF (e.g. `"0000:02:00.0"`), refuses any device with active mounts
//!   in `/proc/mounts`, active swap in `/proc/swaps`, or device-mapper/RAID `holders` in sysfs,
//!   optionally verifies the Identify Controller Model Number contains a caller-supplied
//!   `expected_model_substr`, and verifies `/sys/kernel/iommu_groups` is empty (`intel_iommu=off`)
//!   before issuing any I/O command.
//! - Read-only by construction: `NVME_IO_OPC_READ` (`0x02`) is the **only** I/O opcode defined
//!   or submitted anywhere in this module. Every register wait and CQ poll enforces a strict 2 s
//!   wall-clock deadline, drains all in-flight completions on status errors, and permanently
//!   poisons a queue if any completion times out or returns an unexpected CID.
//! - Allocates one mlocked `2 MiB` hugepage (`MAP_HUGETLB`) for Admin SQ/CQ, I/O `QID=1` (host
//!   `StoreBank` reads), I/O `QID=2` (direct PCIe Peer-to-Peer reads into FPGA `BAR4` Port A of
//!   the `2.00 MiB` UltraRAM), PRP lists (always fetched from host DRAM), and a `1,864 KiB`
//!   host staging buffer.
//! - `Drop` deletes I/O queues, performs a clean NVMe normal shutdown (`CC.SHN = 0b01`), disables
//!   `CC.EN = 0` and waits for `CSTS.RDY == 0`, clears PCI Command `Bus Master Enable` (leaking
//!   the hugepage rather than returning an active DMA target to the kernel if both `CSTS.RDY == 0`
//!   and clearing `Bus Master Enable` fail), unmaps `BAR0` + hugepage, and rebinds `nvme.ko`.

use core::fmt;

use fwe_formats::expert_store::{StoreError, StoreLayout};

/// Required GPT partition label holding the row-major `K3XS` expert store.
pub const PARTLABEL_K3XS: &str = "fwe-k3xs";
/// Required GPT partition label holding the 4-row-interleaved `FBXS` FPGA burst expert store.
pub const PARTLABEL_FPGA_BURST: &str = "fwe-fpga-burst";

/// Cumulative telemetry for [`NvmeP2pController`].
#[derive(Debug, Clone, Copy, Default)]
pub struct NvmeP2pStats {
    pub host_records: u64,
    pub host_bytes: u64,
    pub host_ns: u64,
    pub p2p_experts: u64,
    pub p2p_bytes: u64,
    pub p2p_ns: u64,
}

/// Errors raised by [`NvmeP2pController`].
#[derive(Debug)]
pub enum NvmeP2pError {
    UnsupportedPlatform,
    InvalidBdf(String),
    DeviceHasActiveMounts {
        bdf: String,
        mount_line: String,
    },
    IommuEnabled,
    ModelMismatch {
        bdf: String,
        found: String,
        expected: String,
    },
    DoorbellStrideOutOfRange {
        dstrd: usize,
        db_stride: usize,
    },
    UnsupportedLbaBytes(usize),
    Io {
        context: &'static str,
        source: std::io::Error,
    },
    Timeout(&'static str),
    QueuePoisoned(&'static str),
    UnexpectedCid {
        context: &'static str,
        cid: u16,
    },
    NvmeStatus {
        context: &'static str,
        status: u16,
    },
    PagemapFault(&'static str),
    GptMissingPartition(&'static str),
    GptPartitionOutOfBounds {
        label: &'static str,
        last_lba: u64,
        nsze: u64,
    },
    Store(StoreError),
}

impl fmt::Display for NvmeP2pError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedPlatform => {
                write!(f, "userspace NVMe P2P requires 64-bit Linux")
            }
            Self::InvalidBdf(bdf) => write!(f, "invalid PCIe BDF `{bdf}`"),
            Self::DeviceHasActiveMounts { bdf, mount_line } => write!(
                f,
                "refusing to unbind NVMe {bdf}: active mount/swap/holder `{mount_line}`"
            ),
            Self::IommuEnabled => write!(
                f,
                "userspace physical-PRP NVMe P2P requires `intel_iommu=off` (/sys/kernel/iommu_groups non-empty)"
            ),
            Self::ModelMismatch {
                bdf,
                found,
                expected,
            } => write!(
                f,
                "NVMe {bdf} model `{found}` does not match required `{expected}`"
            ),
            Self::DoorbellStrideOutOfRange { dstrd, db_stride } => write!(
                f,
                "NVMe CAP.DSTRD={dstrd} (stride {db_stride} B) exceeds mapped BAR0 doorbell window"
            ),
            Self::UnsupportedLbaBytes(bytes) => {
                write!(f, "unsupported NVMe logical block size {bytes} B")
            }
            Self::Io { context, source } => write!(f, "{context}: {source}"),
            Self::Timeout(what) => write!(f, "NVMe timeout waiting for {what}"),
            Self::QueuePoisoned(what) => {
                write!(
                    f,
                    "NVMe queue permanently poisoned after earlier timeout/desync ({what})"
                )
            }
            Self::UnexpectedCid { context, cid } => {
                write!(
                    f,
                    "NVMe queue completion CID desync ({context}): unexpected cid={cid}"
                )
            }
            Self::NvmeStatus { context, status } => {
                write!(f, "NVMe command failed ({context}): status=0x{status:04x}")
            }
            Self::PagemapFault(why) => write!(f, "hugepage physical address lookup failed: {why}"),
            Self::GptMissingPartition(label) => {
                write!(f, "GPT partition `{label}` not found on scratch NVMe")
            }
            Self::GptPartitionOutOfBounds {
                label,
                last_lba,
                nsze,
            } => write!(
                f,
                "GPT partition `{label}` ends at LBA {last_lba} outside namespace capacity {nsze} LBAs"
            ),
            Self::Store(err) => write!(f, "NVMe partition store validation failed: {err}"),
        }
    }
}

impl std::error::Error for NvmeP2pError {}

#[cfg(any(test, target_pointer_width = "64"))]
const BAR0_MAP_BYTES: usize = 0x4000;
#[cfg(target_pointer_width = "64")]
const PAGE_4K: usize = 4096;
#[cfg(target_pointer_width = "64")]
const QUEUE_DEPTH: u16 = 64;
#[cfg(target_pointer_width = "64")]
const PRP_SLOTS: usize = 16;

#[cfg(any(test, target_pointer_width = "64"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GptPartition {
    first_lba: u64,
    last_lba: u64,
}

#[cfg(any(test, target_pointer_width = "64"))]
impl GptPartition {
    fn byte_capacity(self, lba_bytes: usize) -> Result<u64, NvmeP2pError> {
        let lba_u64 =
            u64::try_from(lba_bytes).map_err(|_| NvmeP2pError::Store(StoreError::SizeOverflow))?;
        self.last_lba
            .checked_sub(self.first_lba)
            .and_then(|span| span.checked_add(1))
            .and_then(|blocks| blocks.checked_mul(lba_u64))
            .ok_or(NvmeP2pError::Store(StoreError::SizeOverflow))
    }
}

#[cfg(any(test, target_pointer_width = "64"))]
const fn doorbell_window_fits_bar0(db_stride: usize) -> bool {
    doorbell_window_fits_queues(db_stride, 2)
}

#[cfg(any(test, target_pointer_width = "64"))]
const fn doorbell_window_fits_queues(db_stride: usize, max_qid: u16) -> bool {
    let doorbells = 2 * (max_qid as usize + 1);
    match db_stride.checked_mul(doorbells) {
        Some(span) => match 0x1000usize.checked_add(span) {
            Some(end) => end <= BAR0_MAP_BYTES,
            None => false,
        },
        None => false,
    }
}

#[cfg(any(test, target_pointer_width = "64"))]
fn parse_gpt_partitions(
    gpt_buf: &[u8],
    lba_bytes: usize,
    nsze: u64,
) -> Result<(GptPartition, GptPartition), NvmeP2pError> {
    if lba_bytes == 0
        || gpt_buf.len() < 3 * lba_bytes
        || &gpt_buf[lba_bytes..lba_bytes + 8] != b"EFI PART"
    {
        return Err(NvmeP2pError::GptMissingPartition("EFI PART header"));
    }
    let hdr = &gpt_buf[lba_bytes..2 * lba_bytes];
    let entries_lba = u64::from_le_bytes([
        hdr[72], hdr[73], hdr[74], hdr[75], hdr[76], hdr[77], hdr[78], hdr[79],
    ]);
    let num_entries = u32::from_le_bytes([hdr[80], hdr[81], hdr[82], hdr[83]]) as usize;
    let entry_size = u32::from_le_bytes([hdr[84], hdr[85], hdr[86], hdr[87]]) as usize;
    if entry_size < 128 {
        return Err(NvmeP2pError::GptMissingPartition("invalid GPT entry_size"));
    }
    let entries_start = usize::try_from(entries_lba)
        .ok()
        .and_then(|l| l.checked_mul(lba_bytes))
        .ok_or(NvmeP2pError::GptMissingPartition(
            "GPT entries LBA overflow",
        ))?;

    let mut k3xs = None;
    let mut fbxs = None;
    for idx in 0..num_entries {
        let Some(off) = idx
            .checked_mul(entry_size)
            .and_then(|d| entries_start.checked_add(d))
        else {
            break;
        };
        let Some(ent) = gpt_buf.get(off..off + 128) else {
            break;
        };
        if ent[0..16].iter().all(|&b| b == 0) {
            continue;
        }
        let first_lba = u64::from_le_bytes([
            ent[32], ent[33], ent[34], ent[35], ent[36], ent[37], ent[38], ent[39],
        ]);
        let last_lba = u64::from_le_bytes([
            ent[40], ent[41], ent[42], ent[43], ent[44], ent[45], ent[46], ent[47],
        ]);
        if first_lba == 0 || last_lba < first_lba {
            continue;
        }
        let mut utf16 = Vec::with_capacity(36);
        for pair in ent[56..128].as_chunks::<2>().0 {
            let u = u16::from_le_bytes(*pair);
            if u == 0 {
                break;
            }
            utf16.push(u);
        }
        let name = String::from_utf16_lossy(&utf16);
        if name == PARTLABEL_K3XS {
            if last_lba >= nsze {
                return Err(NvmeP2pError::GptPartitionOutOfBounds {
                    label: PARTLABEL_K3XS,
                    last_lba,
                    nsze,
                });
            }
            let part = GptPartition {
                first_lba,
                last_lba,
            };
            let _ = part.byte_capacity(lba_bytes)?;
            k3xs = Some(part);
        } else if name == PARTLABEL_FPGA_BURST {
            if last_lba >= nsze {
                return Err(NvmeP2pError::GptPartitionOutOfBounds {
                    label: PARTLABEL_FPGA_BURST,
                    last_lba,
                    nsze,
                });
            }
            let part = GptPartition {
                first_lba,
                last_lba,
            };
            let _ = part.byte_capacity(lba_bytes)?;
            fbxs = Some(part);
        }
    }
    Ok((
        k3xs.ok_or(NvmeP2pError::GptMissingPartition(PARTLABEL_K3XS))?,
        fbxs.ok_or(NvmeP2pError::GptMissingPartition(PARTLABEL_FPGA_BURST))?,
    ))
}

#[cfg(target_pointer_width = "64")]
mod linux64 {
    use super::*;
    use std::fs::{File, OpenOptions};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::FileExt;
    use std::path::Path;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Mutex, PoisonError};
    use std::time::{Duration, Instant};

    use crate::error::Error as ExpertStoreIoError;
    use crate::file::RecordSource;
    use fwe_formats::expert_store::{
        FPGA_BURST_STORE_MAGIC, STORE_ALIGN, STORE_HEADER_BYTES, STORE_MAGIC,
        first_layout_difference,
    };

    const HUGEPAGE_BYTES: usize = 2 * 1024 * 1024;
    const MAX_IO_BYTES_DEFAULT: usize = 128 * 1024;
    const IO_TIMEOUT: Duration = Duration::from_secs(2);

    // Hugepage layout (2 MiB total):
    const OFF_ASQ: usize = 0x00_0000; // 4 KiB
    const OFF_ACQ: usize = 0x00_1000; // 4 KiB
    const OFF_IOSQ1: usize = 0x00_2000; // 4 KiB (Host reads)
    const OFF_IOCQ1: usize = 0x00_3000; // 4 KiB
    const OFF_IOSQ2: usize = 0x00_4000; // 4 KiB (FPGA BAR4 P2P reads)
    const OFF_IOCQ2: usize = 0x00_5000; // 4 KiB
    const OFF_SCRATCH: usize = 0x00_6000; // 32 KiB (Identify + GPT LBA 0..34)
    const OFF_PRP_Q1: usize = 0x00_E000; // 16 * 4 KiB = 64 KiB
    const OFF_PRP_Q2: usize = 0x01_E000; // 16 * 4 KiB = 64 KiB
    const OFF_STAGE_BUF: usize = 0x02_E000;
    const STAGE_BUF_BYTES: usize = HUGEPAGE_BYTES - OFF_STAGE_BUF; // 1,864 KiB (1,908,736 B > 1,671,168 B)

    // NVMe BAR0 register offsets:
    const REG_CAP: usize = 0x0000;
    const REG_INTMS: usize = 0x000C;
    const REG_CC: usize = 0x0014;
    const REG_CSTS: usize = 0x001C;
    const REG_AQA: usize = 0x0024;
    const REG_ASQ: usize = 0x0028;
    const REG_ACQ: usize = 0x0030;

    // NVMe Admin opcodes:
    const ADMIN_DELETE_IO_SQ: u8 = 0x00;
    const ADMIN_CREATE_IO_SQ: u8 = 0x01;
    const ADMIN_DELETE_IO_CQ: u8 = 0x04;
    const ADMIN_CREATE_IO_CQ: u8 = 0x05;
    const ADMIN_IDENTIFY: u8 = 0x06;
    const ADMIN_SET_FEATURES: u8 = 0x09;

    // ONLY I/O opcode in this entire driver (read-only by construction):
    const NVME_IO_OPC_READ: u8 = 0x02;

    pub(super) struct RawMmap {
        pub(super) ptr: *mut u8,
        pub(super) len: usize,
    }

    // SAFETY: Access to `BAR0` doorbells and hugepage queues is partitioned across disjoint
    // queue state structs protected by per-queue `Mutex`es.
    unsafe impl Send for RawMmap {}
    unsafe impl Sync for RawMmap {}

    impl RawMmap {
        fn map_bar0(file: &File) -> Result<Self, NvmeP2pError> {
            // SAFETY: Valid sysfs `resource0` fd and `BAR0_MAP_BYTES` size.
            let raw = unsafe {
                libc::mmap(
                    core::ptr::null_mut(),
                    BAR0_MAP_BYTES,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if raw == libc::MAP_FAILED || raw.is_null() {
                return Err(NvmeP2pError::Io {
                    context: "mmap NVMe BAR0 (resource0)",
                    source: std::io::Error::last_os_error(),
                });
            }
            Ok(Self {
                ptr: raw.cast::<u8>(),
                len: BAR0_MAP_BYTES,
            })
        }

        fn map_hugepage_2m() -> Result<(Self, u64), NvmeP2pError> {
            // SAFETY: Anonymous 2 MiB hugetlb mapping, populated and locked in RAM.
            let raw = unsafe {
                libc::mmap(
                    core::ptr::null_mut(),
                    HUGEPAGE_BYTES,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE
                        | libc::MAP_ANONYMOUS
                        | libc::MAP_HUGETLB
                        | libc::MAP_POPULATE,
                    -1,
                    0,
                )
            };
            if raw == libc::MAP_FAILED || raw.is_null() {
                return Err(NvmeP2pError::Io {
                    context: "mmap 2 MiB hugepage (check vm.nr_hugepages >= 1)",
                    source: std::io::Error::last_os_error(),
                });
            }
            let win = Self {
                ptr: raw.cast::<u8>(),
                len: HUGEPAGE_BYTES,
            };
            // Fault and lock the 2 MiB page before reading `/proc/self/pagemap`.
            // SAFETY: `win.ptr` is valid for `HUGEPAGE_BYTES`.
            unsafe {
                core::ptr::write_bytes(win.ptr, 0, HUGEPAGE_BYTES);
                if libc::mlock(win.ptr.cast::<libc::c_void>(), HUGEPAGE_BYTES) != 0 {
                    return Err(NvmeP2pError::Io {
                        context: "mlock 2 MiB hugepage",
                        source: std::io::Error::last_os_error(),
                    });
                }
            }
            let phys = lookup_physical_addr(win.ptr as usize)?;
            if !phys.is_multiple_of(HUGEPAGE_BYTES as u64) {
                for p in 1..(HUGEPAGE_BYTES / PAGE_4K) {
                    let sub_pa = lookup_physical_addr((win.ptr as usize) + p * PAGE_4K)?;
                    if sub_pa != phys + (p * PAGE_4K) as u64 {
                        return Err(NvmeP2pError::PagemapFault(
                            "2 MiB allocation is not physically contiguous",
                        ));
                    }
                }
            }
            Ok((win, phys))
        }

        fn leak(&mut self) {
            self.ptr = core::ptr::null_mut();
            self.len = 0;
        }
    }

    impl Drop for RawMmap {
        fn drop(&mut self) {
            if !self.ptr.is_null() && self.len > 0 {
                // SAFETY: `ptr` and `len` came from `libc::mmap`.
                unsafe {
                    let _ = libc::munmap(self.ptr.cast::<libc::c_void>(), self.len);
                }
            }
        }
    }

    fn lookup_physical_addr(vaddr: usize) -> Result<u64, NvmeP2pError> {
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no memory preconditions.
        let page_sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page_sz <= 0 {
            return Err(NvmeP2pError::PagemapFault("invalid _SC_PAGESIZE"));
        }
        let page_sz = page_sz as usize;
        let vpn = vaddr / page_sz;
        let pagemap = File::open("/proc/self/pagemap").map_err(|source| NvmeP2pError::Io {
            context: "open /proc/self/pagemap (requires root / CAP_SYS_ADMIN)",
            source,
        })?;
        let mut entry_bytes = [0u8; 8];
        pagemap
            .read_exact_at(&mut entry_bytes, (vpn * 8) as u64)
            .map_err(|source| NvmeP2pError::Io {
                context: "read /proc/self/pagemap",
                source,
            })?;
        let entry = u64::from_le_bytes(entry_bytes);
        if (entry & (1u64 << 63)) == 0 {
            return Err(NvmeP2pError::PagemapFault("page not present in RAM"));
        }
        let pfn = entry & ((1u64 << 55) - 1);
        if pfn == 0 {
            return Err(NvmeP2pError::PagemapFault(
                "PFN reads 0 (requires root / CAP_SYS_ADMIN)",
            ));
        }
        Ok(pfn * (page_sz as u64) + ((vaddr % page_sz) as u64))
    }

    pub(super) struct NvmeQueue {
        pub(super) sq_off: usize,
        pub(super) cq_off: usize,
        pub(super) prp_off: usize,
        pub(super) sq_tail: u16,
        pub(super) cq_head: u16,
        pub(super) cq_phase: u16,
        pub(super) next_cid: u16,
        pub(super) sq_db_off: usize,
        pub(super) cq_db_off: usize,
        pub(super) poisoned: bool,
    }

    impl NvmeQueue {
        pub(super) fn new(
            qid: u16,
            sq_off: usize,
            cq_off: usize,
            prp_off: usize,
            db_stride: usize,
        ) -> Self {
            Self {
                sq_off,
                cq_off,
                prp_off,
                sq_tail: 0,
                cq_head: 0,
                cq_phase: 1,
                next_cid: 1,
                sq_db_off: 0x1000 + (2 * usize::from(qid)) * db_stride,
                cq_db_off: 0x1000 + (2 * usize::from(qid) + 1) * db_stride,
                poisoned: false,
            }
        }

        pub(super) fn alloc_cid(&mut self) -> u16 {
            let c = self.next_cid;
            self.next_cid = self.next_cid.wrapping_add(1).max(1);
            c
        }

        pub(super) fn push_sqe(&mut self, huge: &RawMmap, sqe: &[u8; 64]) {
            let slot_off = self.sq_off + usize::from(self.sq_tail) * 64;
            debug_assert!(slot_off + 64 <= huge.len);
            // SAFETY: `sq_off + 64 * 64 <= huge.len` and exclusive queue mutex held.
            unsafe {
                core::ptr::copy_nonoverlapping(sqe.as_ptr(), huge.ptr.add(slot_off), 64);
            }
            self.sq_tail = (self.sq_tail + 1) % QUEUE_DEPTH;
        }

        pub(super) fn ring_sq_doorbell(&self, bar0: &RawMmap) {
            debug_assert!(self.sq_db_off + 4 <= bar0.len);
            std::sync::atomic::fence(Ordering::SeqCst);
            // SAFETY: `init_after_unbind` validated `0x1000 + 6 * db_stride <= BAR0_MAP_BYTES`.
            unsafe {
                core::ptr::write_volatile(
                    bar0.ptr.add(self.sq_db_off).cast::<u32>(),
                    u32::from(self.sq_tail),
                );
            }
        }

        /// Polls one CQE within `timeout`, returning `(cid, status_code)` without failing early
        /// on non-zero `status_code` so multi-command bursts can drain all remaining completions.
        /// Any timeout permanently poisons the queue so stale completions cannot desynchronize
        /// subsequent submissions.
        pub(super) fn poll_one_cqe_raw(
            &mut self,
            bar0: &RawMmap,
            huge: &RawMmap,
            timeout: Duration,
            context: &'static str,
        ) -> Result<(u16, u16), NvmeP2pError> {
            let deadline = Instant::now() + timeout;
            let cqe_off = self.cq_off + usize::from(self.cq_head) * 16;
            debug_assert!(cqe_off + 16 <= huge.len);
            debug_assert!(self.cq_db_off + 4 <= bar0.len);
            loop {
                // SAFETY: `cqe_off + 16 <= huge.len`, volatile u16 read of `status_phase`.
                let status_phase =
                    unsafe { core::ptr::read_volatile(huge.ptr.add(cqe_off + 14).cast::<u16>()) };
                if (status_phase & 1) == self.cq_phase {
                    std::sync::atomic::fence(Ordering::Acquire);
                    // SAFETY: `cqe_off + 14 <= huge.len`, 2-byte aligned `cid` field.
                    let cid = unsafe {
                        core::ptr::read_volatile(huge.ptr.add(cqe_off + 12).cast::<u16>())
                    };
                    self.cq_head += 1;
                    if self.cq_head == QUEUE_DEPTH {
                        self.cq_head = 0;
                        self.cq_phase ^= 1;
                    }
                    // SAFETY: `init_after_unbind` validated `0x1000 + 6 * db_stride <= bar0.len`.
                    unsafe {
                        core::ptr::write_volatile(
                            bar0.ptr.add(self.cq_db_off).cast::<u32>(),
                            u32::from(self.cq_head),
                        );
                    }
                    return Ok((cid, status_phase >> 1));
                }
                if Instant::now() >= deadline {
                    self.poisoned = true;
                    return Err(NvmeP2pError::Timeout(context));
                }
                core::hint::spin_loop();
            }
        }

        pub(super) fn reap_batch(
            &mut self,
            bar0: &RawMmap,
            huge: &RawMmap,
            expected_cids: &[u16],
            timeout: Duration,
            context: &'static str,
        ) -> Result<(), NvmeP2pError> {
            debug_assert!(expected_cids.len() <= PRP_SLOTS);
            let mut seen = [false; PRP_SLOTS];
            let mut first_status_err: Option<NvmeP2pError> = None;
            for _ in 0..expected_cids.len() {
                let (cid, sc) = self.poll_one_cqe_raw(bar0, huge, timeout, context)?;
                let mut matched = false;
                for (idx, &want) in expected_cids.iter().enumerate() {
                    if want == cid && !seen[idx] {
                        seen[idx] = true;
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    self.poisoned = true;
                    return Err(NvmeP2pError::UnexpectedCid { context, cid });
                }
                if sc != 0 && first_status_err.is_none() {
                    first_status_err = Some(NvmeP2pError::NvmeStatus {
                        context,
                        status: sc,
                    });
                }
            }
            if let Some(err) = first_status_err {
                return Err(err);
            }
            Ok(())
        }

        fn submit_single_and_wait(
            &mut self,
            bar0: &RawMmap,
            huge: &RawMmap,
            cid: u16,
            sqe: &[u8; 64],
            context: &'static str,
        ) -> Result<(), NvmeP2pError> {
            if self.poisoned {
                return Err(NvmeP2pError::QueuePoisoned(context));
            }
            self.push_sqe(huge, sqe);
            self.ring_sq_doorbell(bar0);
            self.reap_batch(bar0, huge, &[cid], IO_TIMEOUT, context)
        }
    }

    const MAX_EXTRA_HOST_QUEUES: u16 = 3;

    struct ExtraHostQueue {
        qid: u16,
        huge: RawMmap,
        huge_phys: u64,
        queue: Mutex<NvmeQueue>,
    }

    /// Userspace NVMe controller owning an unbound PCIe NVMe endpoint with multi-queue host I/O
    /// (`QID=1` plus up to three extra mlocked hugepage queues `QID=3..=5` for parallel
    /// `StoreBank` [`RecordSource`] fills) and dedicated `QID=2` for zero-copy Peer-to-Peer
    /// `BAR4` UltraRAM expert streaming.
    pub struct NvmeP2pController {
        bdf: String,
        model_name: String,
        bar0: RawMmap,
        huge: RawMmap,
        huge_phys: u64,
        lba_bytes: usize,
        max_transfer_bytes: usize,
        k3xs_part: GptPartition,
        fbxs_part: GptPartition,
        k3xs_layout: StoreLayout,
        fbxs_layout: StoreLayout,
        admin_q: Mutex<NvmeQueue>,
        host_q1: Mutex<NvmeQueue>,
        extra_host_queues: Vec<ExtraHostQueue>,
        host_rr: AtomicUsize,
        p2p_q2: Mutex<NvmeQueue>,
        host_records: AtomicU64,
        host_bytes: AtomicU64,
        host_ns: AtomicU64,
        p2p_experts: AtomicU64,
        p2p_bytes: AtomicU64,
        p2p_ns: AtomicU64,
    }

    impl fmt::Debug for NvmeP2pController {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("NvmeP2pController")
                .field("bdf", &self.bdf)
                .field("model", &self.model_name)
                .field("lba_bytes", &self.lba_bytes)
                .field("max_transfer_bytes", &self.max_transfer_bytes)
                .field("host_queues", &self.host_queue_count())
                .field("stats", &self.stats())
                .finish()
        }
    }

    impl NvmeP2pController {
        /// Verifies `pci_bdf` (e.g. `"0000:02:00.0"`), refuses active mounts/swaps/holders,
        /// unbinds `nvme.ko`, brings up Admin + I/O `QID=1` + `QID=2` over one mlocked `2 MiB`
        /// hugepage, optionally verifies Identify Controller matches `expected_model_substr`, and
        /// validates the `fwe-k3xs` and `fwe-fpga-burst` GPT stores.
        pub fn open(
            pci_bdf: &str,
            expected_model_substr: Option<&str>,
        ) -> Result<Self, NvmeP2pError> {
            validate_pci_bdf_syntax(pci_bdf)?;
            verify_iommu_off()?;
            verify_no_mounts_and_precheck_model(pci_bdf, expected_model_substr)?;

            // Unbind from kernel `nvme` driver if currently bound.
            let driver_link = format!("/sys/bus/pci/devices/{pci_bdf}/driver");
            if Path::new(&driver_link).exists() {
                std::fs::write("/sys/bus/pci/drivers/nvme/unbind", pci_bdf).map_err(|source| {
                    NvmeP2pError::Io {
                        context: "unbind scratch NVMe from kernel nvme driver",
                        source,
                    }
                })?;
            }

            // Ensure Bus Master (bit 2) + Memory Space (bit 1) are enabled and INTx (bit 10) is masked.
            if let Err(err) = configure_pci_command(pci_bdf) {
                let _ = std::fs::write("/sys/bus/pci/drivers/nvme/bind", pci_bdf);
                return Err(err);
            }

            let init_res = Self::init_after_unbind(pci_bdf, expected_model_substr);
            if init_res.is_err() {
                let _ = std::fs::write("/sys/bus/pci/drivers/nvme/bind", pci_bdf);
                let _ = Command::new("udevadm")
                    .args(["settle", "--timeout=5"])
                    .status();
            }
            init_res
        }

        fn init_after_unbind(
            pci_bdf: &str,
            expected_model_substr: Option<&str>,
        ) -> Result<Self, NvmeP2pError> {
            let res0_path = format!("/sys/bus/pci/devices/{pci_bdf}/resource0");
            let res0 = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&res0_path)
                .map_err(|source| NvmeP2pError::Io {
                    context: "open NVMe sysfs resource0",
                    source,
                })?;
            let bar0 = RawMmap::map_bar0(&res0)?;
            let (mut huge, huge_phys) = RawMmap::map_hugepage_2m()?;

            let cap = read_reg64(&bar0, REG_CAP);
            let dstrd = ((cap >> 32) & 0xF) as usize;
            let db_stride = 4usize << dstrd;
            if !doorbell_window_fits_bar0(db_stride) {
                return Err(NvmeP2pError::DoorbellStrideOutOfRange { dstrd, db_stride });
            }
            let mpsmin = ((cap >> 48) & 0xF) as usize;
            if mpsmin != 0 {
                return Err(NvmeP2pError::UnsupportedLbaBytes(4096 << mpsmin));
            }

            // Mask controller interrupt vectors and reset (`CC.EN = 0` -> wait `CSTS.RDY == 0`).
            write_reg32(&bar0, REG_INTMS, 0xFFFF_FFFF);
            let cc_old = read_reg32(&bar0, REG_CC);
            if (cc_old & 1) != 0 {
                write_reg32(&bar0, REG_CC, 0);
            }
            wait_csts_rdy(&bar0, false, "NVMe controller disable (CSTS.RDY=0)")?;
            write_reg32(&bar0, REG_INTMS, 0xFFFF_FFFF);

            // Program AQA, ASQ, ACQ and enable (`CC.IOCQES=4, IOSQES=6, MPS=0, CSS=0, EN=1`).
            let aqa = (u32::from(QUEUE_DEPTH - 1) << 16) | u32::from(QUEUE_DEPTH - 1);
            write_reg32(&bar0, REG_AQA, aqa);
            write_reg64(&bar0, REG_ASQ, huge_phys + OFF_ASQ as u64);
            write_reg64(&bar0, REG_ACQ, huge_phys + OFF_ACQ as u64);
            let cc_en = (4u32 << 20) | (6u32 << 16) | 1u32;
            write_reg32(&bar0, REG_CC, cc_en);

            // Once `CC.EN = 1` has been written, the controller may initiate DMA to `huge_phys`.
            // If any subsequent step fails, disarm DMA (`CC.EN = 0` -> `CSTS.RDY == 0` + clear
            // PCI Bus Master Enable; leak `huge` if both fail) before `huge` is unmapped.
            struct ResetOnDrop<'a> {
                bdf: &'a str,
                bar0: &'a RawMmap,
                huge: &'a mut RawMmap,
                armed: bool,
            }
            impl Drop for ResetOnDrop<'_> {
                fn drop(&mut self) {
                    if self.armed {
                        let _ =
                            disarm_controller_before_huge_munmap(self.bdf, self.bar0, self.huge);
                    }
                }
            }
            let mut disarm_guard = ResetOnDrop {
                bdf: pci_bdf,
                bar0: &bar0,
                huge: &mut huge,
                armed: true,
            };

            wait_csts_rdy(
                disarm_guard.bar0,
                true,
                "NVMe controller enable (CSTS.RDY=1)",
            )?;
            write_reg32(disarm_guard.bar0, REG_INTMS, 0xFFFF_FFFF);

            let mut admin = NvmeQueue::new(0, OFF_ASQ, OFF_ACQ, 0, db_stride);

            // 1. Identify Controller (CNS = 1) -> optional model substring + MDTS.
            submit_admin_identify(
                &mut admin,
                disarm_guard.bar0,
                disarm_guard.huge,
                huge_phys + OFF_SCRATCH as u64,
                1,
                0,
            )?;
            // SAFETY: `OFF_SCRATCH + PAGE_4K <= HUGEPAGE_BYTES` and Admin Identify completed.
            let ctrl_bytes = unsafe {
                core::slice::from_raw_parts(disarm_guard.huge.ptr.add(OFF_SCRATCH), PAGE_4K)
            };
            let model_name = String::from_utf8_lossy(&ctrl_bytes[24..64])
                .trim()
                .to_owned();
            if let Some(want) = expected_model_substr
                && !model_name.contains(want)
            {
                return Err(NvmeP2pError::ModelMismatch {
                    bdf: pci_bdf.to_owned(),
                    found: model_name,
                    expected: want.to_owned(),
                });
            }
            let mdts = ctrl_bytes[77];
            let max_transfer_bytes = if mdts == 0 {
                MAX_IO_BYTES_DEFAULT
            } else {
                (PAGE_4K << usize::from(mdts.min(8))).min(MAX_IO_BYTES_DEFAULT)
            };

            // 2. Identify Namespace 1 (CNS = 0, NSID = 1) -> NSZE + logical block size.
            // SAFETY: `OFF_SCRATCH + PAGE_4K <= HUGEPAGE_BYTES`.
            unsafe {
                core::ptr::write_bytes(disarm_guard.huge.ptr.add(OFF_SCRATCH), 0, PAGE_4K);
            }
            submit_admin_identify(
                &mut admin,
                disarm_guard.bar0,
                disarm_guard.huge,
                huge_phys + OFF_SCRATCH as u64,
                0,
                1,
            )?;
            // SAFETY: `OFF_SCRATCH + PAGE_4K <= HUGEPAGE_BYTES` and Admin Identify completed.
            let ns_bytes = unsafe {
                core::slice::from_raw_parts(disarm_guard.huge.ptr.add(OFF_SCRATCH), PAGE_4K)
            };
            let nsze = u64::from_le_bytes([
                ns_bytes[0],
                ns_bytes[1],
                ns_bytes[2],
                ns_bytes[3],
                ns_bytes[4],
                ns_bytes[5],
                ns_bytes[6],
                ns_bytes[7],
            ]);
            let flbas = usize::from(ns_bytes[26] & 0x0F);
            let lbaf_off = 128 + flbas * 4;
            let lbads = ns_bytes[lbaf_off + 2];
            if !(9..=12).contains(&lbads) {
                return Err(NvmeP2pError::UnsupportedLbaBytes(1usize << lbads));
            }
            let lba_bytes = 1usize << lbads;

            // 3. Request up to 5 I/O SQs and 5 I/O CQs (QID=1,3,4,5 host + QID=2 P2P), best-effort.
            let _ = submit_admin_set_num_queues(
                &mut admin,
                disarm_guard.bar0,
                disarm_guard.huge,
                2 + MAX_EXTRA_HOST_QUEUES,
            );

            // 4. Create I/O CQ 1 + SQ 1 (host reads) and I/O CQ 2 + SQ 2 (BAR4 P2P reads).
            submit_admin_create_io_cq(
                &mut admin,
                disarm_guard.bar0,
                disarm_guard.huge,
                1,
                QUEUE_DEPTH,
                huge_phys + OFF_IOCQ1 as u64,
            )?;
            submit_admin_create_io_sq(
                &mut admin,
                disarm_guard.bar0,
                disarm_guard.huge,
                1,
                1,
                QUEUE_DEPTH,
                huge_phys + OFF_IOSQ1 as u64,
            )?;
            submit_admin_create_io_cq(
                &mut admin,
                disarm_guard.bar0,
                disarm_guard.huge,
                2,
                QUEUE_DEPTH,
                huge_phys + OFF_IOCQ2 as u64,
            )?;
            submit_admin_create_io_sq(
                &mut admin,
                disarm_guard.bar0,
                disarm_guard.huge,
                2,
                2,
                QUEUE_DEPTH,
                huge_phys + OFF_IOSQ2 as u64,
            )?;

            let mut host_q1 = NvmeQueue::new(1, OFF_IOSQ1, OFF_IOCQ1, OFF_PRP_Q1, db_stride);
            let p2p_q2 = NvmeQueue::new(2, OFF_IOSQ2, OFF_IOCQ2, OFF_PRP_Q2, db_stride);

            // 5. Read GPT LBA 0..34 (34 * lba_bytes up to 32 KiB) via QID=1.
            let gpt_read_bytes = (34 * lba_bytes).min(32 * 1024);
            read_lba_span_pipelined(
                &mut host_q1,
                disarm_guard.bar0,
                disarm_guard.huge,
                huge_phys,
                0,
                gpt_read_bytes,
                huge_phys + OFF_SCRATCH as u64,
                lba_bytes,
                max_transfer_bytes,
                "read GPT header and partition table",
            )?;
            // SAFETY: `OFF_SCRATCH + gpt_read_bytes <= HUGEPAGE_BYTES` and `host_q1` read finished.
            let gpt_buf = unsafe {
                core::slice::from_raw_parts(disarm_guard.huge.ptr.add(OFF_SCRATCH), gpt_read_bytes)
            };
            let (k3xs_part, fbxs_part) = parse_gpt_partitions(gpt_buf, lba_bytes, nsze)?;

            // 6. Read and validate both `fwe-k3xs` (`K3XS`) and `fwe-fpga-burst` (`FBXS`) layouts.
            let k3xs_layout = read_partition_store_layout(
                &mut host_q1,
                disarm_guard.bar0,
                disarm_guard.huge,
                huge_phys,
                k3xs_part,
                STORE_MAGIC,
                lba_bytes,
                max_transfer_bytes,
            )?;
            let fbxs_layout = read_partition_store_layout(
                &mut host_q1,
                disarm_guard.bar0,
                disarm_guard.huge,
                huge_phys,
                fbxs_part,
                FPGA_BURST_STORE_MAGIC,
                lba_bytes,
                max_transfer_bytes,
            )?;
            first_layout_difference(&k3xs_layout, &fbxs_layout).map_err(NvmeP2pError::Store)?;

            // 7. Best-effort bring up extra independent host I/O queues (`QID=3..=5`), each with
            //    its own mlocked 2 MiB hugepage so multi-threaded `StoreBank` fills issue parallel
            //    NVMe bursts and parallel copies without contending on `QID=1`.
            let mut extra_host_queues = Vec::with_capacity(usize::from(MAX_EXTRA_HOST_QUEUES));
            for idx in 0..MAX_EXTRA_HOST_QUEUES {
                let qid = 3 + idx;
                if !doorbell_window_fits_queues(db_stride, qid) {
                    break;
                }
                let Ok((ex_huge, ex_phys)) = RawMmap::map_hugepage_2m() else {
                    break;
                };
                if submit_admin_create_io_cq(
                    &mut admin,
                    disarm_guard.bar0,
                    disarm_guard.huge,
                    qid,
                    QUEUE_DEPTH,
                    ex_phys + OFF_IOCQ1 as u64,
                )
                .is_err()
                {
                    break;
                }
                if submit_admin_create_io_sq(
                    &mut admin,
                    disarm_guard.bar0,
                    disarm_guard.huge,
                    qid,
                    qid,
                    QUEUE_DEPTH,
                    ex_phys + OFF_IOSQ1 as u64,
                )
                .is_err()
                {
                    let _ = submit_admin_delete_io_queue(
                        &mut admin,
                        disarm_guard.bar0,
                        disarm_guard.huge,
                        ADMIN_DELETE_IO_CQ,
                        qid,
                    );
                    break;
                }
                let q = NvmeQueue::new(qid, OFF_IOSQ1, OFF_IOCQ1, OFF_PRP_Q1, db_stride);
                extra_host_queues.push(ExtraHostQueue {
                    qid,
                    huge: ex_huge,
                    huge_phys: ex_phys,
                    queue: Mutex::new(q),
                });
            }

            disarm_guard.armed = false;
            drop(disarm_guard);

            Ok(Self {
                bdf: pci_bdf.to_owned(),
                model_name,
                bar0,
                huge,
                huge_phys,
                lba_bytes,
                max_transfer_bytes,
                k3xs_part,
                fbxs_part,
                k3xs_layout,
                fbxs_layout,
                admin_q: Mutex::new(admin),
                host_q1: Mutex::new(host_q1),
                extra_host_queues,
                host_rr: AtomicUsize::new(0),
                p2p_q2: Mutex::new(p2p_q2),
                host_records: AtomicU64::new(0),
                host_bytes: AtomicU64::new(0),
                host_ns: AtomicU64::new(0),
                p2p_experts: AtomicU64::new(0),
                p2p_bytes: AtomicU64::new(0),
                p2p_ns: AtomicU64::new(0),
            })
        }

        #[must_use]
        pub fn pci_bdf(&self) -> &str {
            &self.bdf
        }

        #[must_use]
        pub fn model_name(&self) -> &str {
            &self.model_name
        }

        /// Number of active parallel host `StoreBank` I/O queues (`1..=4`).
        #[must_use]
        pub fn host_queue_count(&self) -> usize {
            1 + self.extra_host_queues.len()
        }

        #[must_use]
        pub const fn lba_bytes(&self) -> usize {
            self.lba_bytes
        }

        #[must_use]
        pub const fn k3xs_layout(&self) -> &StoreLayout {
            &self.k3xs_layout
        }

        #[must_use]
        pub const fn fbxs_layout(&self) -> &StoreLayout {
            &self.fbxs_layout
        }

        #[must_use]
        pub fn stats(&self) -> NvmeP2pStats {
            NvmeP2pStats {
                host_records: self.host_records.load(Ordering::Relaxed),
                host_bytes: self.host_bytes.load(Ordering::Relaxed),
                host_ns: self.host_ns.load(Ordering::Relaxed),
                p2p_experts: self.p2p_experts.load(Ordering::Relaxed),
                p2p_bytes: self.p2p_bytes.load(Ordering::Relaxed),
                p2p_ns: self.p2p_ns.load(Ordering::Relaxed),
            }
        }

        pub fn reset_stats(&self) {
            self.host_records.store(0, Ordering::Relaxed);
            self.host_bytes.store(0, Ordering::Relaxed);
            self.host_ns.store(0, Ordering::Relaxed);
            self.p2p_experts.store(0, Ordering::Relaxed);
            self.p2p_bytes.store(0, Ordering::Relaxed);
            self.p2p_ns.store(0, Ordering::Relaxed);
        }

        /// Reads one prepacked `FBXS` burst expert record into caller-owned host `dst` via `QID=1`
        /// (used once at model load time to populate the FPGA's `2 GiB` DDR4 resident hot-expert
        /// cache directly from `"fwe-fpga-burst"` without CPU repacking).
        pub fn read_fbxs_record_to_host(
            &self,
            layer: u32,
            expert: u32,
            dst: &mut [u8],
        ) -> Result<(), NvmeP2pError> {
            let rec = self
                .fbxs_layout
                .record(layer, expert)
                .map_err(NvmeP2pError::Store)?;
            let len = usize::try_from(rec.bytes())
                .map_err(|_| NvmeP2pError::Store(StoreError::SizeOverflow))?;
            if dst.len() != len || len > STAGE_BUF_BYTES {
                return Err(NvmeP2pError::Store(StoreError::BadRequest {
                    layer,
                    expert,
                }));
            }
            let start_lba = self.fbxs_part.first_lba + rec.offset() / (self.lba_bytes as u64);
            let mut q1 = self.host_q1.lock().unwrap_or_else(PoisonError::into_inner);
            read_lba_span_pipelined(
                &mut q1,
                &self.bar0,
                &self.huge,
                self.huge_phys,
                start_lba,
                len,
                self.huge_phys + OFF_STAGE_BUF as u64,
                self.lba_bytes,
                self.max_transfer_bytes,
                "NVMe QID=1 FBXS host read",
            )?;
            // SAFETY: `OFF_STAGE_BUF + len <= HUGEPAGE_BYTES` and `q1` lock is held.
            let staged =
                unsafe { core::slice::from_raw_parts(self.huge.ptr.add(OFF_STAGE_BUF), len) };
            dst.copy_from_slice(staged);
            Ok(())
        }

        /// Streams expert `(layer, expert)` from the `"fwe-fpga-burst"` (`FBXS`) GPT partition
        /// **directly Peer-to-Peer (`NVMe -> bar4_bus_addr + bar4_offset`)** into Port A of the
        /// FPGA's `BAR4` Dual-Port UltraRAM on `QID=2` with zero host DDR5 payload traffic.
        /// Validates `bar4_offset + len <= bar4_window_bytes` and returns the bytes transferred.
        pub fn stream_expert_to_bar4(
            &self,
            layer: u32,
            expert: u32,
            bar4_bus_addr: u64,
            bar4_offset: usize,
            bar4_window_bytes: usize,
        ) -> Result<usize, NvmeP2pError> {
            let rec = self
                .fbxs_layout
                .record(layer, expert)
                .map_err(NvmeP2pError::Store)?;
            let len = usize::try_from(rec.bytes())
                .map_err(|_| NvmeP2pError::Store(StoreError::SizeOverflow))?;
            self.stream_expert_span_to_bar4(
                layer,
                expert,
                0,
                len,
                bar4_bus_addr,
                bar4_offset,
                bar4_window_bytes,
                true,
            )
        }

        /// Streams an LBA- and 4 KiB-aligned sub-span `[record_byte_offset .. record_byte_offset +
        /// span_bytes)` of expert `(layer, expert)` from `"fwe-fpga-burst"` directly Peer-to-Peer
        /// into `bar4_bus_addr + bar4_offset` on `QID=2`, enabling sub-expert matrix pipelining
        /// across dual-port UltraRAM and `100G` optical forwarding.
        #[allow(clippy::too_many_arguments)]
        pub fn stream_expert_span_to_bar4(
            &self,
            layer: u32,
            expert: u32,
            record_byte_offset: usize,
            span_bytes: usize,
            bar4_bus_addr: u64,
            bar4_offset: usize,
            bar4_window_bytes: usize,
            count_expert: bool,
        ) -> Result<usize, NvmeP2pError> {
            let t0 = Instant::now();
            let rec = self
                .fbxs_layout
                .record(layer, expert)
                .map_err(NvmeP2pError::Store)?;
            let rec_len = usize::try_from(rec.bytes())
                .map_err(|_| NvmeP2pError::Store(StoreError::SizeOverflow))?;
            if span_bytes == 0
                || !record_byte_offset.is_multiple_of(self.lba_bytes)
                || !span_bytes.is_multiple_of(self.lba_bytes)
                || record_byte_offset
                    .checked_add(span_bytes)
                    .is_none_or(|end| end > rec_len)
                || !bar4_offset.is_multiple_of(PAGE_4K)
                || bar4_offset
                    .checked_add(span_bytes)
                    .is_none_or(|end| end > bar4_window_bytes)
            {
                return Err(NvmeP2pError::Store(StoreError::BadRequest {
                    layer,
                    expert,
                }));
            }
            let start_lba = self.fbxs_part.first_lba
                + (rec.offset() + record_byte_offset as u64) / (self.lba_bytes as u64);
            let dst_bus = bar4_bus_addr + (bar4_offset as u64);
            {
                let mut q2 = self.p2p_q2.lock().unwrap_or_else(PoisonError::into_inner);
                read_lba_span_pipelined(
                    &mut q2,
                    &self.bar0,
                    &self.huge,
                    self.huge_phys,
                    start_lba,
                    span_bytes,
                    dst_bus,
                    self.lba_bytes,
                    self.max_transfer_bytes,
                    "NVMe QID=2 -> FPGA BAR4 UltraRAM P2P read",
                )?;
            }
            let elapsed_ns = t0.elapsed().as_nanos() as u64;
            if count_expert {
                self.p2p_experts.fetch_add(1, Ordering::Relaxed);
            }
            self.p2p_bytes
                .fetch_add(span_bytes as u64, Ordering::Relaxed);
            self.p2p_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
            Ok(span_bytes)
        }

        fn read_host_lba_span(&self, start_lba: u64, dst: &mut [u8]) -> Result<u64, NvmeP2pError> {
            let len = dst.len();
            let n_host = 1 + self.extra_host_queues.len();
            let start_slot = self.host_rr.fetch_add(1, Ordering::Relaxed) % n_host;

            for step in 0..n_host {
                let slot = (start_slot + step) % n_host;
                if slot == 0 {
                    if let Ok(mut q1) = self.host_q1.try_lock() {
                        let t0 = Instant::now();
                        read_lba_span_pipelined(
                            &mut q1,
                            &self.bar0,
                            &self.huge,
                            self.huge_phys,
                            start_lba,
                            len,
                            self.huge_phys + OFF_STAGE_BUF as u64,
                            self.lba_bytes,
                            self.max_transfer_bytes,
                            "NVMe host K3XS RecordSource read",
                        )?;
                        // SAFETY: `OFF_STAGE_BUF + len <= HUGEPAGE_BYTES` and `q1` lock is held.
                        let staged = unsafe {
                            core::slice::from_raw_parts(self.huge.ptr.add(OFF_STAGE_BUF), len)
                        };
                        dst.copy_from_slice(staged);
                        return Ok(t0.elapsed().as_nanos() as u64);
                    }
                } else {
                    let ex = &self.extra_host_queues[slot - 1];
                    if let Ok(mut qx) = ex.queue.try_lock() {
                        let t0 = Instant::now();
                        read_lba_span_pipelined(
                            &mut qx,
                            &self.bar0,
                            &ex.huge,
                            ex.huge_phys,
                            start_lba,
                            len,
                            ex.huge_phys + OFF_STAGE_BUF as u64,
                            self.lba_bytes,
                            self.max_transfer_bytes,
                            "NVMe host K3XS RecordSource read",
                        )?;
                        // SAFETY: `OFF_STAGE_BUF + len <= HUGEPAGE_BYTES` and `qx` lock is held.
                        let staged = unsafe {
                            core::slice::from_raw_parts(ex.huge.ptr.add(OFF_STAGE_BUF), len)
                        };
                        dst.copy_from_slice(staged);
                        return Ok(t0.elapsed().as_nanos() as u64);
                    }
                }
            }

            if start_slot == 0 {
                let mut q1 = self.host_q1.lock().unwrap_or_else(PoisonError::into_inner);
                let t0 = Instant::now();
                read_lba_span_pipelined(
                    &mut q1,
                    &self.bar0,
                    &self.huge,
                    self.huge_phys,
                    start_lba,
                    len,
                    self.huge_phys + OFF_STAGE_BUF as u64,
                    self.lba_bytes,
                    self.max_transfer_bytes,
                    "NVMe host K3XS RecordSource read",
                )?;
                // SAFETY: `OFF_STAGE_BUF + len <= HUGEPAGE_BYTES` and `q1` lock is held.
                let staged =
                    unsafe { core::slice::from_raw_parts(self.huge.ptr.add(OFF_STAGE_BUF), len) };
                dst.copy_from_slice(staged);
                Ok(t0.elapsed().as_nanos() as u64)
            } else {
                let ex = &self.extra_host_queues[start_slot - 1];
                let mut qx = ex.queue.lock().unwrap_or_else(PoisonError::into_inner);
                let t0 = Instant::now();
                read_lba_span_pipelined(
                    &mut qx,
                    &self.bar0,
                    &ex.huge,
                    ex.huge_phys,
                    start_lba,
                    len,
                    ex.huge_phys + OFF_STAGE_BUF as u64,
                    self.lba_bytes,
                    self.max_transfer_bytes,
                    "NVMe host K3XS RecordSource read",
                )?;
                // SAFETY: `OFF_STAGE_BUF + len <= HUGEPAGE_BYTES` and `qx` lock is held.
                let staged =
                    unsafe { core::slice::from_raw_parts(ex.huge.ptr.add(OFF_STAGE_BUF), len) };
                dst.copy_from_slice(staged);
                Ok(t0.elapsed().as_nanos() as u64)
            }
        }
    }

    impl RecordSource for NvmeP2pController {
        fn read_record(
            &self,
            layer: u32,
            expert: u32,
            dst: &mut [u8],
        ) -> Result<(), ExpertStoreIoError> {
            let rec = self.k3xs_layout.record(layer, expert)?;
            let len = usize::try_from(rec.bytes())?;
            if dst.len() != len || len > STAGE_BUF_BYTES {
                return Err(ExpertStoreIoError::Store(StoreError::BadRequest {
                    layer,
                    expert,
                }));
            }
            let start_lba = self.k3xs_part.first_lba + rec.offset() / (self.lba_bytes as u64);
            let active_ns = self
                .read_host_lba_span(start_lba, dst)
                .map_err(|err| ExpertStoreIoError::Io(std::io::Error::other(err.to_string())))?;
            self.host_records.fetch_add(1, Ordering::Relaxed);
            self.host_bytes.fetch_add(len as u64, Ordering::Relaxed);
            self.host_ns.fetch_add(active_ns, Ordering::Relaxed);
            Ok(())
        }
    }

    impl Drop for NvmeP2pController {
        fn drop(&mut self) {
            // 1. Delete I/O SQs and CQs cleanly via Admin Queue if no I/O queue was poisoned.
            let q1_poisoned = self.host_q1.lock().map(|q| q.poisoned).unwrap_or(true);
            let q2_poisoned = self.p2p_q2.lock().map(|q| q.poisoned).unwrap_or(true);
            let extra_poisoned = self
                .extra_host_queues
                .iter()
                .any(|ex| ex.queue.lock().map(|q| q.poisoned).unwrap_or(true));
            if !q1_poisoned
                && !q2_poisoned
                && !extra_poisoned
                && let Ok(mut admin) = self.admin_q.lock()
            {
                for ex in self.extra_host_queues.iter().rev() {
                    let _ = submit_admin_delete_io_queue(
                        &mut admin,
                        &self.bar0,
                        &self.huge,
                        ADMIN_DELETE_IO_SQ,
                        ex.qid,
                    );
                    let _ = submit_admin_delete_io_queue(
                        &mut admin,
                        &self.bar0,
                        &self.huge,
                        ADMIN_DELETE_IO_CQ,
                        ex.qid,
                    );
                }
                let _ = submit_admin_delete_io_queue(
                    &mut admin,
                    &self.bar0,
                    &self.huge,
                    ADMIN_DELETE_IO_SQ,
                    2,
                );
                let _ = submit_admin_delete_io_queue(
                    &mut admin,
                    &self.bar0,
                    &self.huge,
                    ADMIN_DELETE_IO_CQ,
                    2,
                );
                let _ = submit_admin_delete_io_queue(
                    &mut admin,
                    &self.bar0,
                    &self.huge,
                    ADMIN_DELETE_IO_SQ,
                    1,
                );
                let _ = submit_admin_delete_io_queue(
                    &mut admin,
                    &self.bar0,
                    &self.huge,
                    ADMIN_DELETE_IO_CQ,
                    1,
                );
            }

            // 2. Normal shutdown notification (`CC.SHN = 0b01`), wait up to 2 s for `CSTS.SHST == 0b10`.
            let cc = read_reg32(&self.bar0, REG_CC);
            write_reg32(&self.bar0, REG_CC, (cc & !(0b11 << 14)) | (0b01 << 14));
            let deadline = Instant::now() + IO_TIMEOUT;
            while Instant::now() < deadline {
                let csts = read_reg32(&self.bar0, REG_CSTS);
                if ((csts >> 2) & 0b11) == 0b10 {
                    break;
                }
                core::hint::spin_loop();
            }

            // 3. Disable `CC.EN = 0`, wait for `CSTS.RDY == 0`, and clear PCI Bus Master Enable
            //    BEFORE any hugepage is unmapped (leaking every hugepage if hardware cannot be fenced).
            let safe_to_rebind =
                disarm_controller_before_huge_munmap(&self.bdf, &self.bar0, &mut self.huge);
            if !safe_to_rebind {
                for ex in &mut self.extra_host_queues {
                    ex.huge.leak();
                }
            }

            // 4. Unmap BAR0 before rebinding `nvme.ko` so the kernel driver owns BAR0 cleanly.
            if !self.bar0.ptr.is_null() && self.bar0.len > 0 {
                // SAFETY: `self.bar0` was mapped once and we clear `ptr` so `RawMmap::drop` does not unmap twice.
                unsafe {
                    let _ = libc::munmap(self.bar0.ptr.cast::<libc::c_void>(), self.bar0.len);
                }
                self.bar0.leak();
            }
            if safe_to_rebind {
                let _ = std::fs::write("/sys/bus/pci/drivers/nvme/bind", &self.bdf);
                let _ = Command::new("udevadm")
                    .args(["settle", "--timeout=5"])
                    .status();
            }
        }
    }

    /// Writes `CC = 0`, waits for `CSTS.RDY == 0`, and clears PCI Command `Bus Master Enable`
    /// (`bit 2`) with readback confirmation. If `CSTS.RDY == 0` times out AND clearing `Bus Master
    /// Enable` fails, leaks `huge` so physical RAM targeted by active DMA under `intel_iommu=off`
    /// is never returned to the kernel hugetlb pool.
    fn disarm_controller_before_huge_munmap(bdf: &str, bar0: &RawMmap, huge: &mut RawMmap) -> bool {
        write_reg32(bar0, REG_CC, 0);
        let rdy_zero = wait_csts_rdy(bar0, false, "NVMe controller disable (CSTS.RDY=0)").is_ok();
        let bme_cleared = clear_pci_bus_master(bdf).is_ok();
        if !rdy_zero && !bme_cleared {
            huge.leak();
            return false;
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn read_lba_span_pipelined(
        q: &mut NvmeQueue,
        bar0: &RawMmap,
        huge: &RawMmap,
        huge_phys: u64,
        start_lba: u64,
        total_bytes: usize,
        dst_phys_base: u64,
        lba_bytes: usize,
        max_transfer_bytes: usize,
        context: &'static str,
    ) -> Result<(), NvmeP2pError> {
        if q.poisoned {
            return Err(NvmeP2pError::QueuePoisoned(context));
        }
        if total_bytes == 0 {
            return Ok(());
        }
        if !total_bytes.is_multiple_of(lba_bytes) || !dst_phys_base.is_multiple_of(PAGE_4K as u64) {
            return Err(NvmeP2pError::PagemapFault(
                "NVMe transfer length or destination physical base is not aligned",
            ));
        }
        let chunk_cap = max_transfer_bytes.min(128 * 1024);
        let mut offset = 0usize;
        let mut cids = [0u16; PRP_SLOTS];
        while offset < total_bytes {
            let mut in_flight = 0usize;
            while offset < total_bytes && in_flight < PRP_SLOTS {
                let xfer = (total_bytes - offset).min(chunk_cap);
                let nlb_minus_1 = u32::try_from(xfer / lba_bytes - 1)
                    .map_err(|_| NvmeP2pError::UnsupportedLbaBytes(lba_bytes))?;
                let cmd_lba = start_lba + (offset / lba_bytes) as u64;
                let cmd_dst_pa = dst_phys_base + offset as u64;
                let prp1 = cmd_dst_pa;
                let n_pages = xfer.div_ceil(PAGE_4K);
                let prp2 = if n_pages <= 1 {
                    0
                } else if n_pages == 2 {
                    cmd_dst_pa + PAGE_4K as u64
                } else {
                    let prp_list_off = q.prp_off + in_flight * PAGE_4K;
                    // SAFETY: `prp_list_off + (n_pages - 1) * 8 <= prp_list_off + 4096` (since xfer <= 128 KiB -> <= 32 pages).
                    unsafe {
                        let list_ptr = huge.ptr.add(prp_list_off).cast::<u64>();
                        for p in 1..n_pages {
                            core::ptr::write_volatile(
                                list_ptr.add(p - 1),
                                (cmd_dst_pa + (p * PAGE_4K) as u64).to_le(),
                            );
                        }
                    }
                    huge_phys + prp_list_off as u64
                };

                let cid = q.alloc_cid();
                cids[in_flight] = cid;
                let mut sqe = [0u8; 64];
                sqe[0] = NVME_IO_OPC_READ;
                sqe[2..4].copy_from_slice(&cid.to_le_bytes());
                sqe[4..8].copy_from_slice(&1u32.to_le_bytes()); // NSID = 1
                sqe[24..32].copy_from_slice(&prp1.to_le_bytes());
                sqe[32..40].copy_from_slice(&prp2.to_le_bytes());
                sqe[40..48].copy_from_slice(&cmd_lba.to_le_bytes());
                sqe[48..52].copy_from_slice(&nlb_minus_1.to_le_bytes());

                q.push_sqe(huge, &sqe);
                offset += xfer;
                in_flight += 1;
            }
            // Ring doorbell once for the whole pipelined burst, then drain every completion.
            q.ring_sq_doorbell(bar0);
            q.reap_batch(bar0, huge, &cids[..in_flight], IO_TIMEOUT, context)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn read_partition_store_layout(
        q1: &mut NvmeQueue,
        bar0: &RawMmap,
        huge: &RawMmap,
        huge_phys: u64,
        part: GptPartition,
        expected_magic: [u8; 4],
        lba_bytes: usize,
        max_transfer_bytes: usize,
    ) -> Result<StoreLayout, NvmeP2pError> {
        let block = usize::try_from(STORE_ALIGN).unwrap_or(PAGE_4K);
        read_lba_span_pipelined(
            q1,
            bar0,
            huge,
            huge_phys,
            part.first_lba,
            block,
            huge_phys + OFF_STAGE_BUF as u64,
            lba_bytes,
            max_transfer_bytes,
            "read partition store header",
        )?;
        // SAFETY: `OFF_STAGE_BUF + STORE_HEADER_BYTES <= HUGEPAGE_BYTES`.
        let header_slice =
            unsafe { core::slice::from_raw_parts(huge.ptr.add(OFF_STAGE_BUF), STORE_HEADER_BYTES) };
        let head_len = StoreLayout::head_len_with_magic(header_slice, expected_magic)
            .map_err(NvmeP2pError::Store)?;
        if head_len > STAGE_BUF_BYTES {
            return Err(NvmeP2pError::Store(StoreError::SizeOverflow));
        }
        read_lba_span_pipelined(
            q1,
            bar0,
            huge,
            huge_phys,
            part.first_lba,
            head_len,
            huge_phys + OFF_STAGE_BUF as u64,
            lba_bytes,
            max_transfer_bytes,
            "read partition store index",
        )?;
        // SAFETY: `OFF_STAGE_BUF + head_len <= HUGEPAGE_BYTES`.
        let head_slice =
            unsafe { core::slice::from_raw_parts(huge.ptr.add(OFF_STAGE_BUF), head_len) };
        let cap_bytes = part.byte_capacity(lba_bytes)?;
        StoreLayout::from_head_with_magic(head_slice, expected_magic, cap_bytes, true)
            .map_err(NvmeP2pError::Store)
    }

    fn submit_admin_identify(
        admin: &mut NvmeQueue,
        bar0: &RawMmap,
        huge: &RawMmap,
        dst_pa: u64,
        cns: u32,
        nsid: u32,
    ) -> Result<(), NvmeP2pError> {
        let cid = admin.alloc_cid();
        let mut sqe = [0u8; 64];
        sqe[0] = ADMIN_IDENTIFY;
        sqe[2..4].copy_from_slice(&cid.to_le_bytes());
        sqe[4..8].copy_from_slice(&nsid.to_le_bytes());
        sqe[24..32].copy_from_slice(&dst_pa.to_le_bytes());
        sqe[40..44].copy_from_slice(&cns.to_le_bytes());
        admin.submit_single_and_wait(bar0, huge, cid, &sqe, "Admin Identify")
    }

    fn submit_admin_set_num_queues(
        admin: &mut NvmeQueue,
        bar0: &RawMmap,
        huge: &RawMmap,
        queues: u16,
    ) -> Result<(), NvmeP2pError> {
        let cid = admin.alloc_cid();
        let mut sqe = [0u8; 64];
        sqe[0] = ADMIN_SET_FEATURES;
        sqe[2..4].copy_from_slice(&cid.to_le_bytes());
        sqe[40..44].copy_from_slice(&0x07u32.to_le_bytes());
        let q_m1 = u32::from(queues.saturating_sub(1));
        let cdw11 = (q_m1 << 16) | q_m1;
        sqe[44..48].copy_from_slice(&cdw11.to_le_bytes());
        admin.submit_single_and_wait(bar0, huge, cid, &sqe, "Admin Set Features (Num Queues)")
    }

    fn submit_admin_create_io_cq(
        admin: &mut NvmeQueue,
        bar0: &RawMmap,
        huge: &RawMmap,
        qid: u16,
        depth: u16,
        cq_pa: u64,
    ) -> Result<(), NvmeP2pError> {
        let cid = admin.alloc_cid();
        let mut sqe = [0u8; 64];
        sqe[0] = ADMIN_CREATE_IO_CQ;
        sqe[2..4].copy_from_slice(&cid.to_le_bytes());
        sqe[24..32].copy_from_slice(&cq_pa.to_le_bytes());
        let cdw10 = (u32::from(depth - 1) << 16) | u32::from(qid);
        sqe[40..44].copy_from_slice(&cdw10.to_le_bytes());
        // PC = 1 (Physically Contiguous), IEN = 0 (polling, no interrupts).
        sqe[44..48].copy_from_slice(&1u32.to_le_bytes());
        admin.submit_single_and_wait(bar0, huge, cid, &sqe, "Admin Create I/O CQ")
    }

    fn submit_admin_create_io_sq(
        admin: &mut NvmeQueue,
        bar0: &RawMmap,
        huge: &RawMmap,
        sqid: u16,
        cqid: u16,
        depth: u16,
        sq_pa: u64,
    ) -> Result<(), NvmeP2pError> {
        let cid = admin.alloc_cid();
        let mut sqe = [0u8; 64];
        sqe[0] = ADMIN_CREATE_IO_SQ;
        sqe[2..4].copy_from_slice(&cid.to_le_bytes());
        sqe[24..32].copy_from_slice(&sq_pa.to_le_bytes());
        let cdw10 = (u32::from(depth - 1) << 16) | u32::from(sqid);
        let cdw11 = (u32::from(cqid) << 16) | 1u32; // PC = 1
        sqe[40..44].copy_from_slice(&cdw10.to_le_bytes());
        sqe[44..48].copy_from_slice(&cdw11.to_le_bytes());
        admin.submit_single_and_wait(bar0, huge, cid, &sqe, "Admin Create I/O SQ")
    }

    fn submit_admin_delete_io_queue(
        admin: &mut NvmeQueue,
        bar0: &RawMmap,
        huge: &RawMmap,
        opcode: u8,
        qid: u16,
    ) -> Result<(), NvmeP2pError> {
        let cid = admin.alloc_cid();
        let mut sqe = [0u8; 64];
        sqe[0] = opcode;
        sqe[2..4].copy_from_slice(&cid.to_le_bytes());
        sqe[40..44].copy_from_slice(&u32::from(qid).to_le_bytes());
        admin.submit_single_and_wait(bar0, huge, cid, &sqe, "Admin Delete I/O Queue")
    }

    fn validate_pci_bdf_syntax(bdf: &str) -> Result<(), NvmeP2pError> {
        if bdf.len() != 12
            || !bdf
                .bytes()
                .all(|b| b.is_ascii_hexdigit() || b == b':' || b == b'.')
        {
            return Err(NvmeP2pError::InvalidBdf(bdf.to_owned()));
        }
        let sys_dir = format!("/sys/bus/pci/devices/{bdf}");
        if !Path::new(&sys_dir).is_dir() {
            return Err(NvmeP2pError::InvalidBdf(bdf.to_owned()));
        }
        Ok(())
    }

    fn verify_iommu_off() -> Result<(), NvmeP2pError> {
        if let Ok(mut entries) = std::fs::read_dir("/sys/kernel/iommu_groups")
            && entries.next().is_some()
        {
            return Err(NvmeP2pError::IommuEnabled);
        }
        Ok(())
    }

    fn check_active_dev_table(
        table_text: &str,
        bdf: &str,
        dev_prefix: &str,
    ) -> Result<(), NvmeP2pError> {
        for line in table_text.lines() {
            let first = line.split_whitespace().next().unwrap_or("");
            if first == dev_prefix
                || first
                    .strip_prefix(dev_prefix)
                    .is_some_and(|rest| rest.starts_with('n'))
            {
                return Err(NvmeP2pError::DeviceHasActiveMounts {
                    bdf: bdf.to_owned(),
                    mount_line: line.to_owned(),
                });
            }
        }
        Ok(())
    }

    fn check_holders_dir(bdf: &str, holders_dir: &Path) -> Result<(), NvmeP2pError> {
        if let Ok(mut entries) = std::fs::read_dir(holders_dir)
            && let Some(Ok(holder)) = entries.next()
        {
            return Err(NvmeP2pError::DeviceHasActiveMounts {
                bdf: bdf.to_owned(),
                mount_line: format!(
                    "block holder `{}` in {}",
                    holder.file_name().to_string_lossy(),
                    holders_dir.display()
                ),
            });
        }
        Ok(())
    }

    fn verify_no_mounts_and_precheck_model(
        bdf: &str,
        expected_model_substr: Option<&str>,
    ) -> Result<(), NvmeP2pError> {
        let nvme_dir = format!("/sys/bus/pci/devices/{bdf}/nvme");
        if let Ok(entries) = std::fs::read_dir(&nvme_dir) {
            let mounts =
                std::fs::read_to_string("/proc/mounts").map_err(|source| NvmeP2pError::Io {
                    context: "read /proc/mounts",
                    source,
                })?;
            let swaps = if Path::new("/proc/swaps").exists() {
                std::fs::read_to_string("/proc/swaps").map_err(|source| NvmeP2pError::Io {
                    context: "read /proc/swaps",
                    source,
                })?
            } else {
                String::new()
            };
            for entry in entries.flatten() {
                let ctrl_name = entry.file_name();
                let Some(ctrl_str) = ctrl_name.to_str() else {
                    continue;
                };
                let dev_prefix = format!("/dev/{ctrl_str}");
                check_active_dev_table(&mounts, bdf, &dev_prefix)?;
                check_active_dev_table(&swaps, bdf, &dev_prefix)?;

                // Check namespace & partition `holders/` (dm-crypt, LVM, mdraid, bcache).
                if let Ok(ctrl_children) = std::fs::read_dir(entry.path()) {
                    for ns_ent in ctrl_children.flatten() {
                        let ns_name = ns_ent.file_name();
                        if !ns_name.to_string_lossy().starts_with(ctrl_str) {
                            continue;
                        }
                        check_holders_dir(bdf, &ns_ent.path().join("holders"))?;
                        if let Ok(ns_children) = std::fs::read_dir(ns_ent.path()) {
                            for part_ent in ns_children.flatten() {
                                if part_ent.file_name().to_string_lossy().starts_with(ctrl_str) {
                                    check_holders_dir(bdf, &part_ent.path().join("holders"))?;
                                }
                            }
                        }
                    }
                }

                if let Some(want) = expected_model_substr {
                    let model_path = entry.path().join("model");
                    if let Ok(model_raw) = std::fs::read_to_string(&model_path) {
                        let found = model_raw.trim().to_owned();
                        if !found.contains(want) {
                            return Err(NvmeP2pError::ModelMismatch {
                                bdf: bdf.to_owned(),
                                found,
                                expected: want.to_owned(),
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn configure_pci_command(bdf: &str) -> Result<(), NvmeP2pError> {
        let cfg_path = format!("/sys/bus/pci/devices/{bdf}/config");
        let cfg = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&cfg_path)
            .map_err(|source| NvmeP2pError::Io {
                context: "open PCI config space",
                source,
            })?;
        let mut cmd_bytes = [0u8; 2];
        cfg.read_exact_at(&mut cmd_bytes, 4)
            .map_err(|source| NvmeP2pError::Io {
                context: "read PCI Command register",
                source,
            })?;
        let cmd = (u16::from_le_bytes(cmd_bytes) | (1 << 1) | (1 << 2)) | (1 << 10);
        cfg.write_all_at(&cmd.to_le_bytes(), 4)
            .map_err(|source| NvmeP2pError::Io {
                context: "write PCI Command register (BME+MSE+INTxDisable)",
                source,
            })?;
        Ok(())
    }

    fn clear_pci_bus_master(bdf: &str) -> Result<(), NvmeP2pError> {
        let cfg_path = format!("/sys/bus/pci/devices/{bdf}/config");
        let cfg = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&cfg_path)
            .map_err(|source| NvmeP2pError::Io {
                context: "open PCI config space to clear BME",
                source,
            })?;
        let mut cmd_bytes = [0u8; 2];
        cfg.read_exact_at(&mut cmd_bytes, 4)
            .map_err(|source| NvmeP2pError::Io {
                context: "read PCI Command register to clear BME",
                source,
            })?;
        let cleared = u16::from_le_bytes(cmd_bytes) & !(1u16 << 2);
        cfg.write_all_at(&cleared.to_le_bytes(), 4)
            .map_err(|source| NvmeP2pError::Io {
                context: "write PCI Command register (clear BME)",
                source,
            })?;
        let mut verify_bytes = [0u8; 2];
        cfg.read_exact_at(&mut verify_bytes, 4)
            .map_err(|source| NvmeP2pError::Io {
                context: "readback PCI Command register after clearing BME",
                source,
            })?;
        if (u16::from_le_bytes(verify_bytes) & (1u16 << 2)) != 0 {
            return Err(NvmeP2pError::Io {
                context: "PCI Bus Master Enable bit remained set after clear",
                source: std::io::Error::other("BME bit stuck"),
            });
        }
        Ok(())
    }

    fn wait_csts_rdy(
        bar0: &RawMmap,
        want_rdy: bool,
        what: &'static str,
    ) -> Result<(), NvmeP2pError> {
        let deadline = Instant::now() + IO_TIMEOUT;
        loop {
            let csts = read_reg32(bar0, REG_CSTS);
            if ((csts & 1) != 0) == want_rdy {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(NvmeP2pError::Timeout(what));
            }
            std::thread::sleep(Duration::from_micros(100));
        }
    }

    #[inline]
    fn read_reg32(bar0: &RawMmap, offset: usize) -> u32 {
        debug_assert!(offset + 4 <= bar0.len);
        // SAFETY: `offset + 4 <= bar0.len` and 4-byte aligned NVMe BAR0 register offset.
        unsafe { core::ptr::read_volatile(bar0.ptr.add(offset).cast::<u32>()) }
    }

    #[inline]
    fn write_reg32(bar0: &RawMmap, offset: usize, val: u32) {
        debug_assert!(offset + 4 <= bar0.len);
        // SAFETY: `offset + 4 <= bar0.len` and 4-byte aligned NVMe BAR0 register offset.
        unsafe {
            core::ptr::write_volatile(bar0.ptr.add(offset).cast::<u32>(), val);
        }
    }

    #[inline]
    fn read_reg64(bar0: &RawMmap, offset: usize) -> u64 {
        debug_assert!(offset + 8 <= bar0.len);
        // SAFETY: Split 32-bit volatile reads within `bar0.len`.
        unsafe {
            let lo = u64::from(core::ptr::read_volatile(bar0.ptr.add(offset).cast::<u32>()));
            let hi = u64::from(core::ptr::read_volatile(
                bar0.ptr.add(offset + 4).cast::<u32>(),
            ));
            lo | (hi << 32)
        }
    }

    #[inline]
    fn write_reg64(bar0: &RawMmap, offset: usize, val: u64) {
        debug_assert!(offset + 8 <= bar0.len);
        // SAFETY: Split 32-bit volatile writes within `bar0.len` (required by NVMe MMIO hosts).
        unsafe {
            core::ptr::write_volatile(bar0.ptr.add(offset).cast::<u32>(), val as u32);
            core::ptr::write_volatile(bar0.ptr.add(offset + 4).cast::<u32>(), (val >> 32) as u32);
        }
    }
}

#[cfg(target_pointer_width = "64")]
pub use linux64::NvmeP2pController;

#[cfg(not(target_pointer_width = "64"))]
#[derive(Debug)]
pub struct NvmeP2pController(core::convert::Infallible);

#[cfg(not(target_pointer_width = "64"))]
impl NvmeP2pController {
    pub fn open(
        _pci_bdf: &str,
        _expected_model_substr: Option<&str>,
    ) -> Result<Self, NvmeP2pError> {
        Err(NvmeP2pError::UnsupportedPlatform)
    }

    #[must_use]
    pub fn pci_bdf(&self) -> &str {
        match self.0 {}
    }

    #[must_use]
    pub fn model_name(&self) -> &str {
        match self.0 {}
    }

    #[must_use]
    pub fn host_queue_count(&self) -> usize {
        match self.0 {}
    }

    #[must_use]
    pub const fn k3xs_layout(&self) -> &StoreLayout {
        match self.0 {}
    }

    #[must_use]
    pub const fn lba_bytes(&self) -> usize {
        match self.0 {}
    }

    #[must_use]
    pub const fn fbxs_layout(&self) -> &StoreLayout {
        match self.0 {}
    }

    #[must_use]
    pub fn stats(&self) -> NvmeP2pStats {
        match self.0 {}
    }

    pub fn reset_stats(&self) {
        match self.0 {}
    }

    pub fn read_fbxs_record_to_host(
        &self,
        _layer: u32,
        _expert: u32,
        _dst: &mut [u8],
    ) -> Result<(), NvmeP2pError> {
        match self.0 {}
    }

    pub fn stream_expert_to_bar4(
        &self,
        _layer: u32,
        _expert: u32,
        _bar4_bus_addr: u64,
        _bar4_offset: usize,
        _bar4_window_bytes: usize,
    ) -> Result<usize, NvmeP2pError> {
        match self.0 {}
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stream_expert_span_to_bar4(
        &self,
        _layer: u32,
        _expert: u32,
        _record_byte_offset: usize,
        _span_bytes: usize,
        _bar4_bus_addr: u64,
        _bar4_offset: usize,
        _bar4_window_bytes: usize,
        _count_expert: bool,
    ) -> Result<usize, NvmeP2pError> {
        match self.0 {}
    }
}

#[cfg(not(target_pointer_width = "64"))]
impl crate::file::RecordSource for NvmeP2pController {
    fn read_record(
        &self,
        _layer: u32,
        _expert: u32,
        _dst: &mut [u8],
    ) -> Result<(), crate::error::Error> {
        match self.0 {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doorbell_window_rejects_oversized_dstrd() {
        for dstrd in 0..=8 {
            assert!(doorbell_window_fits_bar0(4usize << dstrd));
        }
        // At dstrd = 9 (`db_stride = 2048`), `0x1000 + 6 * 2048 = 0x4000 == BAR0_MAP_BYTES`.
        assert!(doorbell_window_fits_bar0(4usize << 9));
        for dstrd in 10..=15 {
            assert!(!doorbell_window_fits_bar0(4usize << dstrd));
        }
    }

    #[test]
    fn gpt_partition_byte_capacity_checks_overflow_and_nsze() {
        let huge_part = GptPartition {
            first_lba: 1,
            last_lba: u64::MAX,
        };
        assert!(huge_part.byte_capacity(512).is_err());

        let mut gpt = vec![0u8; 4 * 512];
        gpt[512..520].copy_from_slice(b"EFI PART");
        gpt[512 + 72..512 + 80].copy_from_slice(&2u64.to_le_bytes()); // entries_lba = 2
        gpt[512 + 80..512 + 84].copy_from_slice(&2u32.to_le_bytes()); // num_entries = 2
        gpt[512 + 84..512 + 88].copy_from_slice(&128u32.to_le_bytes()); // entry_size = 128

        let write_ent = |buf: &mut [u8], first: u64, last: u64, label: &str| {
            buf[0] = 1;
            buf[32..40].copy_from_slice(&first.to_le_bytes());
            buf[40..48].copy_from_slice(&last.to_le_bytes());
            for (i, u) in label.encode_utf16().enumerate() {
                buf[56 + 2 * i..58 + 2 * i].copy_from_slice(&u.to_le_bytes());
            }
        };
        write_ent(&mut gpt[1024..1152], 2048, 4095, PARTLABEL_K3XS);
        write_ent(&mut gpt[1152..1280], 4096, 8191, PARTLABEL_FPGA_BURST);

        assert!(parse_gpt_partitions(&gpt, 512, 8192).is_ok());
        assert!(matches!(
            parse_gpt_partitions(&gpt, 512, 8191),
            Err(NvmeP2pError::GptPartitionOutOfBounds {
                label: PARTLABEL_FPGA_BURST,
                last_lba: 8191,
                nsze: 8191
            })
        ));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn nvme_queue_drains_mid_burst_errors_and_poisons_on_timeout_or_bad_cid() {
        use std::time::Duration;

        let mut bar0_backing = vec![0u64; BAR0_MAP_BYTES / 8];
        let mut huge_backing = vec![0u64; (64 * 1024) / 8];
        let bar0 = linux64::RawMmap {
            ptr: bar0_backing.as_mut_ptr().cast::<u8>(),
            len: BAR0_MAP_BYTES,
        };
        let huge = linux64::RawMmap {
            ptr: huge_backing.as_mut_ptr().cast::<u8>(),
            len: 64 * 1024,
        };

        let write_cqe = |cq_off: usize, slot: usize, cid: u16, sc: u16, phase: u16| unsafe {
            let p = huge.ptr.add(cq_off + slot * 16);
            core::ptr::write_volatile(p.add(12).cast::<u16>(), cid);
            core::ptr::write_volatile(p.add(14).cast::<u16>(), (sc << 1) | (phase & 1));
        };

        // 1. Mid-burst error at slot 0 still reaps slots 1 and 2 before returning `NvmeStatus`.
        let mut q = linux64::NvmeQueue::new(1, 0x2000, 0x3000, 0x4000, 4);
        write_cqe(0x3000, 0, 10, 0x0281, 1);
        write_cqe(0x3000, 1, 11, 0, 1);
        write_cqe(0x3000, 2, 12, 0, 1);
        let res = q.reap_batch(
            &bar0,
            &huge,
            &[10, 11, 12],
            Duration::from_millis(20),
            "test-burst",
        );
        assert!(matches!(
            res,
            Err(NvmeP2pError::NvmeStatus { status: 0x0281, .. })
        ));
        assert_eq!(q.cq_head, 3);
        assert!(!q.poisoned);

        // 2. Unexpected CID poisons the queue permanently.
        write_cqe(0x3000, 3, 999, 0, 1);
        let bad_cid = q.reap_batch(
            &bar0,
            &huge,
            &[13],
            Duration::from_millis(20),
            "test-bad-cid",
        );
        assert!(matches!(
            bad_cid,
            Err(NvmeP2pError::UnexpectedCid { cid: 999, .. })
        ));
        assert!(q.poisoned);

        // 3. Timeout poisons a fresh queue permanently.
        let mut q_to = linux64::NvmeQueue::new(2, 0x4000, 0x5000, 0x6000, 4);
        let to_res = q_to.reap_batch(&bar0, &huge, &[1], Duration::from_millis(2), "test-timeout");
        assert!(matches!(to_res, Err(NvmeP2pError::Timeout(_))));
        assert!(q_to.poisoned);

        // Prevent `RawMmap::drop` from calling `munmap` on Vec-owned memory.
        core::mem::forget(bar0);
        core::mem::forget(huge);
    }
}
