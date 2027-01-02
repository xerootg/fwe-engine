//! `BAR4` Dual-Port UltraRAM (`2.00 MiB`, `64 x URAM288`) queue executor, `2 GiB` local DDR4
//! hot-expert cache driver, and `100G` QSFP28 remote-worker pool bridge (`M9`) for the `FWE1`
//! shell.
//!
//! Hardware memory map (`p2p_uram_bar_build.tcl` and `m7_qsfp_100g_build.tcl`):
//! - `BAR0` (`32 KiB`, `<xdma>_user`):
//!   - `0x5000..0x5FFF`: `fwe_qsfp_0` (`CORE_ID = "QSFP"`, `103.125 Gbps` 4-lane GTY Quad 227 link
//!     and `M9` hardware-retried Remote Worker Bridge `REM_CAP = 0x5242_0001`).
//!   - `0x6000..0x7FFF`: local `FWE1` CSRs and `RECORDS`; `PARAMS2[31:16]` reports `URAM_KIB`
//!     (`2048` KiB = `2.00 MiB`).
//! - `BAR4` (`2.00 MiB`, `/sys/bus/pci/devices/<bdf>/resource4_wc` Write-Combining with
//!   `resource4` fallback): wired to **Port A** of `fwe_uram_0` (`0x00_0000..0x1F_FFFF`), visible
//!   to `fwe_0/m_axi` and `fwe_qsfp_0/m_axi` on **Port B** at `0x8000_0000..0x801F_FFFF` with zero
//!   MIG/DDR4 contention:
//!   - `0x00_0000..0x19_8000` (`1,632 KiB`, engine `0x8000_0000..0x8019_7FFF`): streamed
//!     4-row-burst `IQ4_XS` expert window (e.g. NVMe Peer-to-Peer target).
//!   - `0x19_8000..0x1C_0000` (`160 KiB`, engine `0x8019_8000..0x801B_FFFF`): descriptor queue
//!     and packed `Q8_K` activation staging (`URAM_STAGE_BAR4_OFFSET`), written via `BAR4` MMIO.
//!     In dual-card `100G` mode, `[0x19_8000..0x1A_C000)` (`80 KiB`) stages Card #0 (local) and
//!     `[0x1A_C000..0x1C_0000)` (`80 KiB`) mirrors Card #1 (remote peer) before a single `100G`
//!     `REMOTE_AXI_WRITE` DMA bursts it into Card #1's `0x8019_8000`.
//!   - `0x1C_0000..0x20_0000` (`256 KiB`, engine `0x801C_0000..0x801F_FFFF`): 4 KiB-aligned
//!     row-major `f32` result arena (`URAM_RES_BAR4_OFFSET`). In dual-card `100G` mode,
//!     `[0x1C_0000..0x1E_0000)` (`128 KiB`) holds Card #0 results and `[0x1E_0000..0x20_0000)`
//!     (`128 KiB`) receives Card #1 results over `100G` `REMOTE_AXI_READ` DMA.
//! - `DDR4` (`0x0000_0000..0x7EF0_0000`, `~1.983 GiB` per card = `~3.966 GiB` across a 2-card
//!   `100G` pool): read-only resident hot-expert cache populated once at load time (`H2C` direct
//!   on Card #0; `H2C -> 0x7EF0_0000 -> 100G REMOTE_AXI_WRITE -> Card #1 DDR4` on Card #1).

use core::fmt;

use fwe_core::quant::{Iq4XsBlock, Q8KBlock};

use crate::format::{FormatError, burst_weight_byte_len};
// Only the stage encoder uses these; it is compiled where its callers are (Linux 64-bit) and in
// tests.
#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
use crate::format::{
    FPGA_AXI_BEAT_BYTES, FPGA_MAX_SUPER_BLOCKS, FPGA_ROWS_PER_GROUP, activation_blob_len,
    pack_q8_k_activation_region,
};
#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
use crate::queue::{QUEUE_DESC_BYTES, QueueDescriptor};
#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
use crate::xdma::DDR4_WEIGHT_REGION_END;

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
/// Per-card staging capacity when `URAM_STAGE_BYTES` is partitioned across local + remote cards (`80 KiB`).
pub const URAM_DUAL_STAGE_HALF_BYTES: usize = URAM_STAGE_BYTES / 2;
/// `BAR4` byte offset of the remote-peer staging mirror (`0x1A_C000`).
pub const URAM_REMOTE_STAGE_BAR4_OFFSET: usize =
    URAM_STAGE_BAR4_OFFSET + URAM_DUAL_STAGE_HALF_BYTES;
/// `BAR4` byte offset of the 4 KiB-aligned float result arena (`256 KiB`).
pub const URAM_RES_BAR4_OFFSET: usize = 0x001C_0000;
/// Capacity of the UltraRAM float result arena (`256 KiB`).
pub const URAM_RES_BYTES: usize = 0x0004_0000;
/// Per-card result arena capacity in dual-card `100G` mode (`128 KiB`).
pub const URAM_DUAL_RES_HALF_BYTES: usize = URAM_RES_BYTES / 2;
/// `BAR4` byte offset of the remote-peer result mirror on Card #0 (`0x1E_0000`).
pub const URAM_REMOTE_RES_BAR4_OFFSET: usize = URAM_RES_BAR4_OFFSET + URAM_DUAL_RES_HALF_BYTES;

/// `BAR0` byte offset of the `fwe_qsfp_0` `100G` QSFP28 + Remote Worker Bridge CSR bank.
pub const BAR0_QSFP_BASE: usize = 0x5000;
/// Expected 32-bit `fwe_qsfp_0` core magic (`"QSFP"`).
pub const QSFP_CORE_ID_MAGIC: u32 = 0x5153_4650;
/// Expected 32-bit `M9` Remote Worker Bridge capability magic (`"RB\x00\x01"`).
pub const REM_BRIDGE_CAP_MAGIC: u32 = 0x5242_0001;

const RES_ALIGN: usize = 4096;

/// Physical FPGA card in a single-card or `100G` QSFP28 two-card pool that owns a resident DDR4 or
/// UltraRAM weight slice.
///
/// Embedded inside [`EngineWeightSlice`] so a slice uploaded to `RemotePeer` DDR4 can never be
/// dispatched to `Local`'s descriptor queue (or vice versa).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FpgaCardId {
    /// PCIe-attached master card (`BAR0` + `BAR4` + XDMA `H2C`/`C2H`).
    Local,
    /// Off-PCIe remote worker card attached to [`Self::Local`] over the `103.125 Gbps` QSFP28 link.
    RemotePeer,
}

/// Extracts the UltraRAM size in KiB advertised by `PARAMS2[31:16]` (`0` on bitstreams without
/// `BAR4` UltraRAM).
#[must_use]
pub const fn uram_kib_from_params2(params2: u32) -> usize {
    (params2 >> 16) as usize
}

/// Validated 32-bit engine address slice (either in `[0, DDR4_WEIGHT_REGION_END)` or in
/// `[URAM_AXI_BASE, URAM_AXI_BASE + URAM_STREAM_WEIGHT_BYTES)`) tagged with its owning
/// [`FpgaCardId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineWeightSlice {
    card: FpgaCardId,
    axi_base: u32,
    byte_len: u32,
    rows: usize,
    sb_per_row: usize,
}

impl EngineWeightSlice {
    /// Constructs a validated slice inside the local PCIe card's UltraRAM streamed weight window
    /// (`bar4_offset` in `[0, URAM_STREAM_WEIGHT_BYTES)`).
    pub fn in_uram(
        bar4_offset: usize,
        rows: usize,
        sb_per_row: usize,
    ) -> Result<Self, UramBarError> {
        Self::in_card_uram(FpgaCardId::Local, bar4_offset, rows, sb_per_row)
    }

    /// Constructs a validated slice inside the `100G`-attached remote peer card's UltraRAM
    /// streamed weight window (`uram_offset` in `[0, URAM_STREAM_WEIGHT_BYTES)`).
    pub fn in_remote_uram(
        uram_offset: usize,
        rows: usize,
        sb_per_row: usize,
    ) -> Result<Self, UramBarError> {
        Self::in_card_uram(FpgaCardId::RemotePeer, uram_offset, rows, sb_per_row)
    }

    fn in_card_uram(
        card: FpgaCardId,
        uram_offset: usize,
        rows: usize,
        sb_per_row: usize,
    ) -> Result<Self, UramBarError> {
        let byte_len = burst_weight_byte_len(sb_per_row, rows).map_err(UramBarError::Format)?;
        if !uram_offset.is_multiple_of(RES_ALIGN)
            || uram_offset
                .checked_add(byte_len)
                .is_none_or(|end| end > URAM_STREAM_WEIGHT_BYTES)
        {
            return Err(UramBarError::InvalidWeightRegion {
                axi_base: URAM_AXI_BASE
                    .saturating_add(u32::try_from(uram_offset).unwrap_or(u32::MAX)),
                byte_len,
            });
        }
        Ok(Self {
            card,
            axi_base: URAM_AXI_BASE + uram_offset as u32,
            byte_len: byte_len as u32,
            rows,
            sb_per_row,
        })
    }

    #[must_use]
    pub const fn card(self) -> FpgaCardId {
        self.card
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

/// Resident 3-matrix MoE expert uploaded into either the local card's or the `100G` remote peer
/// card's `2 GiB` DDR4.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ddr4ResidentExpert {
    pub gate: EngineWeightSlice,
    pub up: EngineWeightSlice,
    pub down: EngineWeightSlice,
}

impl Ddr4ResidentExpert {
    /// Returns the physical FPGA card that holds all three matrices of this resident expert.
    #[must_use]
    pub const fn card(&self) -> FpgaCardId {
        self.gate.card()
    }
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
    StageOverflow {
        needed: usize,
        capacity: usize,
    },
    ResultOverflow {
        needed: usize,
        capacity: usize,
    },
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
    RemotePeerUnavailable,
    RemoteBridgeFault {
        op: &'static str,
        rem_status: u32,
        link_status: u32,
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
            Self::StageOverflow { needed, capacity } => {
                write!(f, "UltraRAM staging overflow ({needed} > {capacity} bytes)")
            }
            Self::ResultOverflow { needed, capacity } => {
                write!(f, "UltraRAM result overflow ({needed} > {capacity} bytes)")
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
                "FPGA queue job {job_index} faulted: record=0x{record:08x}"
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
            Self::RemotePeerUnavailable => {
                write!(f, "100G QSFP28 remote peer FPGA card is not linked")
            }
            Self::RemoteBridgeFault {
                op,
                rem_status,
                link_status,
            } => write!(
                f,
                "100G QSFP28 remote bridge fault during {op}: REM_STATUS=0x{rem_status:08x} LINK_STATUS=0x{link_status:08x}"
            ),
            Self::Format(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for UramBarError {}

/// Cumulative hardware execution telemetry for [`UramBarEngine`] (covering both local Card #0
/// and, when linked over `100G` QSFP28, remote peer Card #1).
#[derive(Debug, Clone, Copy, Default)]
pub struct UramBarStats {
    pub batches: u64,
    pub jobs: u64,
    pub ddr4_expert_hits: u64,
    pub uram_p2p_experts: u64,
    pub remote_uram_p2p_experts: u64,
    pub engine_cycles: u64,
    pub host_ns: u64,
    pub remote_batches: u64,
    pub remote_jobs: u64,
    pub remote_ddr4_expert_hits: u64,
    pub remote_engine_cycles: u64,
    pub remote_retries: u64,
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
#[derive(Debug)]
struct EncodedStagePlan {
    columns: usize,
    stage_len: usize,
    res_readback_end: usize,
    expected_weight_bytes: u64,
    total_out_floats: usize,
    res_offsets: Vec<usize>,
}

/// Validates and encodes a `K`-column (`1..=max_columns`) descriptor + `Q8_K` activation batch
/// for `expected_card` into `stage_buf[..stage_cap]`, targeting engine `stage_axi_base`
/// (`0x8019_8000`) and `res_axi_base` (`0x801C_0000`) within `res_cap` bytes.
#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
#[allow(clippy::too_many_arguments)]
fn encode_stage_buffer(
    expected_card: FpgaCardId,
    slices: &[EngineWeightSlice],
    act_blocks: &[Q8KBlock],
    nb: usize,
    columns: usize,
    max_columns: usize,
    per_job_act: bool,
    queue_depth: usize,
    seq_base: u16,
    stage_axi_base: u32,
    stage_cap: usize,
    res_axi_base: u32,
    res_cap: usize,
    results_len: usize,
    stage_buf: &mut [u8],
) -> Result<EncodedStagePlan, UramBarError> {
    if columns == 0 || columns > max_columns || columns > usize::from(u8::MAX) {
        return Err(UramBarError::InvalidBatchGeometry(
            "column count outside supported FPGA K-column range",
        ));
    }
    if slices.len() > queue_depth {
        return Err(UramBarError::InvalidBatchGeometry(
            "slice count exceeds FPGA queue_depth",
        ));
    }
    if nb == 0 || nb > FPGA_MAX_SUPER_BLOCKS {
        return Err(UramBarError::Format(FormatError::InvalidSuperBlockCount {
            nb,
        }));
    }
    let blocks_per_set = columns.saturating_mul(nb);
    let expected_act_blocks = if per_job_act {
        slices.len().saturating_mul(blocks_per_set)
    } else {
        blocks_per_set
    };
    if act_blocks.len() < expected_act_blocks {
        return Err(UramBarError::InvalidBatchGeometry(
            "act_blocks shorter than required super-blocks",
        ));
    }
    let total_out_floats: usize = slices.iter().map(|s| s.rows.saturating_mul(columns)).sum();
    if results_len != total_out_floats {
        return Err(UramBarError::InvalidBatchGeometry(
            "results_out length does not equal sum of slice rows * columns",
        ));
    }

    let desc_bytes = slices.len() * QUEUE_DESC_BYTES;
    let single_blob_len = activation_blob_len(nb).map_err(UramBarError::Format)?;
    let set_blob_len = single_blob_len
        .checked_mul(columns)
        .ok_or(UramBarError::Format(FormatError::SizeOverflow))?;
    let n_blobs = if per_job_act { slices.len() } else { 1 };
    let act_start = desc_bytes.next_multiple_of(FPGA_AXI_BEAT_BYTES);
    let stage_len = (act_start + n_blobs * set_blob_len).next_multiple_of(FPGA_AXI_BEAT_BYTES);
    let eff_stage_cap = stage_cap.min(stage_buf.len());
    if stage_len > eff_stage_cap {
        return Err(UramBarError::StageOverflow {
            needed: stage_len,
            capacity: eff_stage_cap,
        });
    }

    stage_buf[desc_bytes..act_start].fill(0);
    let used_end = act_start + n_blobs * set_blob_len;
    stage_buf[used_end..stage_len].fill(0);

    for b in 0..n_blobs {
        let src = &act_blocks[b * blocks_per_set..(b + 1) * blocks_per_set];
        let dst_off = act_start + b * set_blob_len;
        pack_q8_k_activation_region(src, nb, &mut stage_buf[dst_off..dst_off + set_blob_len])
            .map_err(UramBarError::Format)?;
    }

    let mut res_offsets = Vec::with_capacity(slices.len());
    let mut res_cursor = 0usize;
    let mut res_readback_end = 0usize;
    let mut expected_weight_bytes = 0u64;

    for (i, slice) in slices.iter().enumerate() {
        if slice.card != expected_card {
            return Err(UramBarError::InvalidBatchGeometry(
                "weight slice FpgaCardId does not match target FPGA card queue",
            ));
        }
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

        let res_bytes = (slice.rows * columns * 4).next_multiple_of(FPGA_AXI_BEAT_BYTES);
        let res_off = res_cursor;
        res_readback_end = res_off + res_bytes;
        res_cursor = (res_cursor + res_bytes).next_multiple_of(RES_ALIGN);
        if res_cursor > res_cap {
            return Err(UramBarError::ResultOverflow {
                needed: res_cursor,
                capacity: res_cap,
            });
        }
        res_offsets.push(res_off);

        let (act_off, load, sel) = if per_job_act {
            (act_start + i * set_blob_len, true, (i & 1) == 1)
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
            k: columns as u8,
            sel,
            load,
            groups: (slice.rows / FPGA_ROWS_PER_GROUP) as u16,
            seq: seq_base.wrapping_add(i as u16),
        };
        stage_buf[i * QUEUE_DESC_BYTES..(i + 1) * QUEUE_DESC_BYTES].copy_from_slice(&desc.encode());
    }

    Ok(EncodedStagePlan {
        columns,
        stage_len,
        res_readback_end,
        expected_weight_bytes,
        total_out_floats,
        res_offsets,
    })
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn encode_k1_stage_buffer(
    expected_card: FpgaCardId,
    slices: &[EngineWeightSlice],
    act_blocks: &[Q8KBlock],
    nb: usize,
    per_job_act: bool,
    queue_depth: usize,
    seq_base: u16,
    stage_axi_base: u32,
    stage_cap: usize,
    res_axi_base: u32,
    res_cap: usize,
    results_len: usize,
    stage_buf: &mut [u8],
) -> Result<EncodedStagePlan, UramBarError> {
    encode_stage_buffer(
        expected_card,
        slices,
        act_blocks,
        nb,
        1,
        1,
        per_job_act,
        queue_depth,
        seq_base,
        stage_axi_base,
        stage_cap,
        res_axi_base,
        res_cap,
        results_len,
        stage_buf,
    )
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
    use crate::format::repack_iq4_xs_burst_4row;
    use crate::job::job_columns_from_params2;
    use crate::queue::{
        Q_CTRL_START, Q_STATUS_BUSY, Q_STATUS_DONE, Q_STATUS_DONE_SHIFT, Q_STATUS_ERR,
        Q_STATUS_FETCH_ERR, QUEUE_ERR_STRAY, QUEUE_TIMEOUT_FLOOR_BYTES_PER_SEC,
        QUEUE_TIMEOUT_PER_JOB, QueueParams, QueueRecord, qreg,
    };
    use crate::xdma::{
        AlignedBuffer, BAR0_ENGINE_BASE, BAR0_MAP_BYTES, CTRL_CLEAR, ENGINE_ID_FWE1, STATUS_BUSY,
        STATUS_SEQ_SHIFT, reg, status_error_bits,
    };

    const DEFAULT_BATCH_TIMEOUT: Duration = Duration::from_secs(2);
    const DEFAULT_REMOTE_RPC_TIMEOUT: Duration = Duration::from_millis(500);

    /// Card #0 DDR4 bounce window (`4 MiB` right above `DDR4_WEIGHT_REGION_END = 0x7EF0_0000`)
    /// used at load time to stream `H2C -> Card #0 DDR4 -> 100G REMOTE_AXI_WRITE -> Card #1 DDR4`.
    const REMOTE_UPLOAD_STAGE_DDR4_ADDR: u64 = DDR4_WEIGHT_REGION_END;
    const REMOTE_UPLOAD_STAGE_DDR4_BYTES: usize = 0x0040_0000;

    mod qsfp_reg {
        pub const CORE_ID: usize = 0x000;
        pub const CTRL: usize = 0x004;
        pub const LINK_STATUS: usize = 0x008;
        pub const LANE_MAP: usize = 0x010;
        pub const REM_CAP: usize = 0x058;
        pub const REM_LOC_ADDR: usize = 0x05C;
        pub const REM_REM_ADDR: usize = 0x060;
        pub const REM_BYTE_LEN: usize = 0x064;
        pub const REM_AXIL_WDATA: usize = 0x068;
        pub const REM_AXIL_RDATA: usize = 0x06C;
        pub const REM_CTRL: usize = 0x070;
        pub const REM_STATUS: usize = 0x074;
    }

    const QSFP_CTRL_RUN_FROZEN_POL: u32 = 0x0002_0005;
    const QSFP_CTRL_GT_RESET: u32 = 0x0002_000D;
    const QSFP_CTRL_MOD_RESET_LOW: u32 = 0x0002_0007;
    const QSFP_LINK_UP_MASK: u32 = 0x03FF_F00F;
    const QSFP_LINK_MOD_PRSN_L_BIT: u32 = 1 << 26;
    /// `LANE_MAP[31:16]` carries the peer card's `MIG_STATUS` as seen over the link.
    const QSFP_REMOTE_MIG_SHIFT: u32 = 16;
    const QSFP_REMOTE_MIG_MASK: u32 = 0xFF01;
    /// Peer DDR4 calibrated (`MIG_STATUS = 0xA501`).
    const QSFP_REMOTE_MIG_CALIBRATED: u32 = 0xA501;

    const REM_CTRL_START: u32 = 1 << 31;
    const REM_OP_AXI_WRITE: u32 = 1;
    const REM_OP_AXI_READ: u32 = 2;
    const REM_OP_AXIL_READ: u32 = 3;
    const REM_OP_AXIL_WRITE: u32 = 4;
    const REM_OP_ABORT_CLR: u32 = 7;

    const REM_STATUS_BUSY: u32 = 1 << 0;
    const REM_STATUS_DONE: u32 = 1 << 1;
    const REM_STATUS_ERR_MASK: u32 = 0x3C;

    /// `op` labels of [`UramBarError::RemoteBridgeFault`]: which bridge step was refused or
    /// failed.
    mod bridge_op {
        pub const ABORT_CLR_DRAIN: &str = "REM_OP_ABORT_CLR_DRAIN";
        pub const AXIL_READ: &str = "REMOTE_AXIL_READ";
        pub const AXIL_WRITE: &str = "REMOTE_AXIL_WRITE";
        pub const AXI_WRITE: &str = "REMOTE_AXI_WRITE";
        pub const AXI_READ: &str = "REMOTE_AXI_READ";
        pub const LOCAL_BUFFER_REUSE: &str = "LOCAL_BUFFER_REUSE";
    }

    #[derive(Debug)]
    struct RemotePeerState {
        queue_depth: usize,
        job_columns: usize,
        ddr4_cursor: u64,
        seq_next: u16,
        poisoned_in_flight: bool,
    }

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

    /// 32-bit register access to `BAR0`, by byte offset from the start of the BAR.
    ///
    /// [`UramBarEngine`] owns every queue and bridge transition (in-flight poisoning, abort and
    /// drain, refusal of buffer reuse) and reaches the card's registers only through this trait,
    /// so those transitions run unchanged against the mapped BAR and against a scripted
    /// register bank.
    pub trait Bar0Registers {
        fn read_word(&self, bar0_offset: usize) -> u32;
        fn write_word(&mut self, bar0_offset: usize, val: u32);
    }

    /// `BAR0` of the XDMA `_user` device, mapped read-write.
    pub struct MappedBar0(MmapWindow);

    impl fmt::Debug for MappedBar0 {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("MappedBar0")
                .field("len", &self.0.len)
                .finish()
        }
    }

    impl Bar0Registers for MappedBar0 {
        #[inline]
        fn read_word(&self, bar0_offset: usize) -> u32 {
            debug_assert!(bar0_offset.is_multiple_of(4) && bar0_offset + 4 <= self.0.len);
            // SAFETY: `bar0_offset` is word-aligned within the `BAR0_MAP_BYTES` mapping.
            unsafe { core::ptr::read_volatile(self.0.ptr.add(bar0_offset).cast::<u32>()) }
        }

        #[inline]
        fn write_word(&mut self, bar0_offset: usize, val: u32) {
            debug_assert!(bar0_offset.is_multiple_of(4) && bar0_offset + 4 <= self.0.len);
            // SAFETY: `bar0_offset` is word-aligned within the `BAR0_MAP_BYTES` mapping.
            unsafe {
                core::ptr::write_volatile(self.0.ptr.add(bar0_offset).cast::<u32>(), val);
            }
        }
    }

    /// `BAR0` + `BAR4` (`resource4_wc` Write-Combining MMIO staging) + Port-B `C2H` Dual-Port
    /// UltraRAM engine handle, with automatic discovery and pooling of an `M9` `100G` QSFP28
    /// remote peer FPGA card when linked.
    pub struct UramBarEngine<R: Bar0Registers = MappedBar0> {
        bar0: R,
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
        bridge_poisoned_in_flight: bool,
        remote_peer: Option<RemotePeerState>,
        stage_scratch: Vec<u8>,
        remote_stage_scratch: Vec<u8>,
        res_scratch: AlignedBuffer,
        remote_res_scratch: AlignedBuffer,
        repack_scratch: Vec<u8>,
        stats: UramBarStats,
    }

    impl<R: Bar0Registers> fmt::Debug for UramBarEngine<R> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("UramBarEngine")
                .field("pci_bdf", &self.pci_bdf)
                .field("bar4_bus_addr", &format_args!("0x{:x}", self.bar4_bus_addr))
                .field("bar4_is_wc", &self.bar4_is_wc)
                .field("queue_depth", &self.queue_depth)
                .field("job_columns", &self.job_columns)
                .field("ddr4_used_bytes", &self.ddr4_cursor)
                .field("remote_peer", &self.remote_peer)
                .field("stats", &self.stats)
                .finish()
        }
    }

    impl<R: Bar0Registers> Drop for UramBarEngine<R> {
        fn drop(&mut self) {
            if self.bridge_poisoned_in_flight {
                let _ = self.abort_and_drain_remote_bridge();
            }
            if self.poisoned_in_flight {
                let _ = self.ensure_idle();
            }
            if self
                .remote_peer
                .as_ref()
                .is_some_and(|p| p.poisoned_in_flight)
            {
                let _ = self.ensure_remote_idle();
            }
        }
    }

    impl UramBarEngine {
        /// Opens `<xdma_prefix>_user` (`BAR0`), `<xdma_prefix>_h2c_0` (load-time DDR4 upload),
        /// `<xdma_prefix>_c2h_0` (256-bit burst result readback from UltraRAM Port B), and
        /// `/sys/bus/pci/devices/<pci_bdf>/resource4_wc` (falling back to `resource4` only if
        /// Write-Combining sysfs is unavailable), then probes `BAR0 + 0x5000` for a linked `100G`
        /// QSFP28 remote peer FPGA card.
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
            let bar0 = MappedBar0(MmapWindow::map_rw(&bar0_file, BAR0_MAP_BYTES, "mmap BAR0")?);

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

            Self::bring_up(bar0, bar4, bar4_is_wc, h2c, c2h, pci_bdf, bar4_bus_addr)
        }
    }

    impl<R: Bar0Registers> UramBarEngine<R> {
        /// Builds the handle over already-opened card resources, checks that `BAR0` holds an
        /// idle `FWE1` engine with the UltraRAM and descriptor-queue capabilities, and probes
        /// for a linked remote peer. Every handle is made here, so no handle exists whose
        /// engine was not seen idle and whose bridge was not checked for a transfer still in
        /// flight.
        fn bring_up(
            bar0: R,
            bar4: MmapWindow,
            bar4_is_wc: bool,
            h2c: File,
            c2h: File,
            pci_bdf: &str,
            bar4_bus_addr: u64,
        ) -> Result<Self, UramBarError> {
            let res_scratch =
                AlignedBuffer::new_zeroed(URAM_RES_BYTES).map_err(|_| UramBarError::Io {
                    context: "allocate 4 KiB-aligned UltraRAM C2H result buffer",
                    source: std::io::Error::new(
                        std::io::ErrorKind::OutOfMemory,
                        "AlignedBuffer::new_zeroed failed",
                    ),
                })?;
            let remote_res_scratch =
                AlignedBuffer::new_zeroed(URAM_DUAL_RES_HALF_BYTES).map_err(|_| {
                    UramBarError::Io {
                        context: "allocate 4 KiB-aligned remote peer UltraRAM C2H result buffer",
                        source: std::io::Error::new(
                            std::io::ErrorKind::OutOfMemory,
                            "AlignedBuffer::new_zeroed failed",
                        ),
                    }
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
                bridge_poisoned_in_flight: false,
                remote_peer: None,
                stage_scratch: vec![0u8; URAM_STAGE_BYTES],
                remote_stage_scratch: vec![0u8; URAM_DUAL_STAGE_HALF_BYTES],
                res_scratch,
                remote_res_scratch,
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

            eng.try_discover_remote_peer();
            Ok(eng)
        }

        /// Probes `BAR0 + 0x5000` for an `M9` `100G` QSFP28 remote worker bridge and linked peer
        /// `FWE1` card. When the link is not yet `0xA3FF_FFFF`, first pulses `gt_reset_all`
        /// without dropping optical `RESET_L` so the GTY RX Async Gearbox aligns onto already-lit
        /// CWDM4 light without disturbing the peer; only falls back to a full SFF-8679 `RESET_L`
        /// reboot (followed by post-boot `gt_reset_all` RX gearbox alignment) if TX squelch is
        /// latched.
        fn try_discover_remote_peer(&mut self) {
            if self.read_qsfp_reg(qsfp_reg::CORE_ID) != QSFP_CORE_ID_MAGIC
                || self.read_qsfp_reg(qsfp_reg::REM_CAP) != REM_BRIDGE_CAP_MAGIC
            {
                return;
            }
            // A bridge transfer left running by a previous process may still touch local BAR4
            // staging/result buffers. Record it before any link-dependent early return, so
            // `ensure_idle` and `Drop` drain it even when no peer is attached.
            if (self.read_qsfp_reg(qsfp_reg::REM_STATUS) & REM_STATUS_BUSY) != 0 {
                self.bridge_poisoned_in_flight = true;
            }
            let mut link_st = self.read_qsfp_reg(qsfp_reg::LINK_STATUS);
            let mod_present = (link_st & QSFP_LINK_MOD_PRSN_L_BIT) == 0;
            if !mod_present {
                return;
            }
            let mut rem_mig = (self.read_qsfp_reg(qsfp_reg::LANE_MAP) >> QSFP_REMOTE_MIG_SHIFT)
                & QSFP_REMOTE_MIG_MASK;
            if (link_st & QSFP_LINK_UP_MASK) != QSFP_LINK_UP_MASK
                || rem_mig != QSFP_REMOTE_MIG_CALIBRATED
            {
                // Phase 1: non-disruptive GTY RX Async Gearbox re-sync onto already-lit CWDM4
                // optical light (never drops RESET_L unless lasers are actually squelched).
                for _ in 0..4 {
                    self.write_qsfp_reg(qsfp_reg::CTRL, QSFP_CTRL_GT_RESET);
                    std::thread::sleep(Duration::from_millis(25));
                    self.write_qsfp_reg(qsfp_reg::CTRL, QSFP_CTRL_RUN_FROZEN_POL);
                    let poll_until = Instant::now() + Duration::from_millis(250);
                    while Instant::now() < poll_until {
                        link_st = self.read_qsfp_reg(qsfp_reg::LINK_STATUS);
                        rem_mig = (self.read_qsfp_reg(qsfp_reg::LANE_MAP) >> QSFP_REMOTE_MIG_SHIFT)
                            & QSFP_REMOTE_MIG_MASK;
                        if (link_st & QSFP_LINK_UP_MASK) == QSFP_LINK_UP_MASK
                            && rem_mig == QSFP_REMOTE_MIG_CALIBRATED
                        {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    if (link_st & QSFP_LINK_UP_MASK) == QSFP_LINK_UP_MASK
                        && rem_mig == QSFP_REMOTE_MIG_CALIBRATED
                    {
                        break;
                    }
                }
            }
            if (link_st & QSFP_LINK_UP_MASK) != QSFP_LINK_UP_MASK
                || rem_mig != QSFP_REMOTE_MIG_CALIBRATED
            {
                // Phase 2 fallback: full SFF-8679 optical transceiver reboot (gt_reset_all BEFORE
                // RESET_L to clear latched TX squelch), followed by post-boot GTY RX gearbox sync.
                self.write_qsfp_reg(qsfp_reg::CTRL, QSFP_CTRL_GT_RESET);
                std::thread::sleep(Duration::from_millis(50));
                self.write_qsfp_reg(qsfp_reg::CTRL, QSFP_CTRL_RUN_FROZEN_POL);
                std::thread::sleep(Duration::from_millis(200));
                self.write_qsfp_reg(qsfp_reg::CTRL, QSFP_CTRL_MOD_RESET_LOW);
                std::thread::sleep(Duration::from_millis(60));
                self.write_qsfp_reg(qsfp_reg::CTRL, QSFP_CTRL_RUN_FROZEN_POL);
                std::thread::sleep(Duration::from_millis(2800));

                for _ in 0..4 {
                    link_st = self.read_qsfp_reg(qsfp_reg::LINK_STATUS);
                    rem_mig = (self.read_qsfp_reg(qsfp_reg::LANE_MAP) >> QSFP_REMOTE_MIG_SHIFT)
                        & QSFP_REMOTE_MIG_MASK;
                    if (link_st & QSFP_LINK_UP_MASK) == QSFP_LINK_UP_MASK
                        && rem_mig == QSFP_REMOTE_MIG_CALIBRATED
                    {
                        break;
                    }
                    self.write_qsfp_reg(qsfp_reg::CTRL, QSFP_CTRL_GT_RESET);
                    std::thread::sleep(Duration::from_millis(25));
                    self.write_qsfp_reg(qsfp_reg::CTRL, QSFP_CTRL_RUN_FROZEN_POL);
                    let poll_until = Instant::now() + Duration::from_millis(250);
                    while Instant::now() < poll_until {
                        link_st = self.read_qsfp_reg(qsfp_reg::LINK_STATUS);
                        rem_mig = (self.read_qsfp_reg(qsfp_reg::LANE_MAP) >> QSFP_REMOTE_MIG_SHIFT)
                            & QSFP_REMOTE_MIG_MASK;
                        if (link_st & QSFP_LINK_UP_MASK) == QSFP_LINK_UP_MASK
                            && rem_mig == QSFP_REMOTE_MIG_CALIBRATED
                        {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(20));
                    }
                }
            }

            link_st = self.read_qsfp_reg(qsfp_reg::LINK_STATUS);
            let lane_map = self.read_qsfp_reg(qsfp_reg::LANE_MAP);
            let rem_mig = (lane_map >> QSFP_REMOTE_MIG_SHIFT) & QSFP_REMOTE_MIG_MASK;
            if (link_st & QSFP_LINK_UP_MASK) != QSFP_LINK_UP_MASK
                || rem_mig != QSFP_REMOTE_MIG_CALIBRATED
            {
                return;
            }

            if self.abort_and_drain_remote_bridge().is_err() {
                return;
            }
            let Ok(rem_id) = self.remote_read_engine_reg(reg::ID) else {
                return;
            };
            if rem_id != ENGINE_ID_FWE1 {
                return;
            }
            let (Ok(rem_st), Ok(rem_qs), Ok(rem_p2), Ok(rem_qp_raw)) = (
                self.remote_read_engine_reg(reg::STATUS),
                self.remote_read_engine_reg(qreg::Q_STATUS),
                self.remote_read_engine_reg(reg::PARAMS2),
                self.remote_read_engine_reg(qreg::Q_PARAMS),
            ) else {
                return;
            };
            if (rem_st & STATUS_BUSY) != 0 || (rem_qs & Q_STATUS_BUSY) != 0 {
                return;
            }
            let required_kib = URAM_TOTAL_BYTES / 1024;
            if uram_kib_from_params2(rem_p2) < required_kib {
                return;
            }
            let Some(rem_qp) = QueueParams::from_register(rem_qp_raw) else {
                return;
            };
            self.remote_peer = Some(RemotePeerState {
                queue_depth: rem_qp.depth(),
                job_columns: job_columns_from_params2(rem_p2),
                ddr4_cursor: 0,
                seq_next: ((rem_st >> STATUS_SEQ_SHIFT) as u16).wrapping_add(1),
                poisoned_in_flight: false,
            });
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

        /// Returns `true` when an off-PCIe `100G` QSFP28 remote peer FPGA card is linked and
        /// calibrated (`LINK_STATUS` all 4 lanes up + remote `MIG_STATUS = 0xA501` + `FWE1` ready).
        #[must_use]
        pub const fn has_remote_peer(&self) -> bool {
            self.remote_peer.is_some()
        }

        /// Number of pooled FPGA cards driven by this handle (`2` when `100G` remote peer is
        /// linked, `1` otherwise).
        #[must_use]
        pub const fn card_count(&self) -> usize {
            if self.remote_peer.is_some() { 2 } else { 1 }
        }

        /// Returns `(link_status, lane_map)` from `BAR0 + 0x5008/0x5010` when the `fwe_qsfp_0`
        /// core is present on the bitstream.
        #[must_use]
        pub fn qsfp_link_status(&self) -> Option<(u32, u32)> {
            (self.read_qsfp_reg(qsfp_reg::CORE_ID) == QSFP_CORE_ID_MAGIC).then(|| {
                (
                    self.read_qsfp_reg(qsfp_reg::LINK_STATUS),
                    self.read_qsfp_reg(qsfp_reg::LANE_MAP),
                )
            })
        }

        #[must_use]
        pub const fn queue_depth(&self) -> usize {
            self.queue_depth
        }

        #[must_use]
        pub const fn remote_queue_depth(&self) -> Option<usize> {
            match &self.remote_peer {
                Some(p) => Some(p.queue_depth),
                None => None,
            }
        }

        #[must_use]
        pub const fn job_columns(&self) -> usize {
            self.job_columns
        }

        #[must_use]
        pub const fn remote_job_columns(&self) -> Option<usize> {
            match &self.remote_peer {
                Some(p) => Some(p.job_columns),
                None => None,
            }
        }

        #[must_use]
        pub const fn ddr4_used_bytes(&self) -> u64 {
            self.ddr4_cursor
        }

        #[must_use]
        pub const fn remote_ddr4_used_bytes(&self) -> u64 {
            match &self.remote_peer {
                Some(p) => p.ddr4_cursor,
                None => 0,
            }
        }

        /// Aggregate DDR4 weight bytes resident across all pooled FPGA cards (up to `~4 GiB` on a
        /// 2-card `100G` pool).
        #[must_use]
        pub const fn total_pool_ddr4_used_bytes(&self) -> u64 {
            self.ddr4_cursor
                .saturating_add(self.remote_ddr4_used_bytes())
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

        pub fn increment_remote_ddr4_expert_hits(&mut self, hits: u64) {
            self.stats.remote_ddr4_expert_hits =
                self.stats.remote_ddr4_expert_hits.saturating_add(hits);
        }

        pub fn increment_uram_p2p_experts(&mut self, streamed: u64) {
            self.stats.uram_p2p_experts = self.stats.uram_p2p_experts.saturating_add(streamed);
        }

        pub fn increment_remote_uram_p2p_experts(&mut self, streamed: u64) {
            self.stats.remote_uram_p2p_experts =
                self.stats.remote_uram_p2p_experts.saturating_add(streamed);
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
            self.bar0.read_word(BAR0_ENGINE_BASE + offset)
        }

        #[inline]
        fn write_reg(&mut self, offset: usize, val: u32) {
            self.bar0.write_word(BAR0_ENGINE_BASE + offset, val);
        }

        #[inline]
        fn read_qsfp_reg(&self, offset: usize) -> u32 {
            self.bar0.read_word(BAR0_QSFP_BASE + offset)
        }

        #[inline]
        fn write_qsfp_reg(&mut self, offset: usize, val: u32) {
            self.bar0.write_word(BAR0_QSFP_BASE + offset, val);
        }

        fn abort_and_drain_remote_bridge(&mut self) -> Result<(), UramBarError> {
            self.write_qsfp_reg(qsfp_reg::REM_CTRL, REM_OP_ABORT_CLR);
            let deadline = Instant::now() + Duration::from_millis(20);
            loop {
                let st = self.read_qsfp_reg(qsfp_reg::REM_STATUS);
                if (st & REM_STATUS_BUSY) == 0 {
                    self.bridge_poisoned_in_flight = false;
                    return Ok(());
                }
                if Instant::now() >= deadline {
                    // The bridge may still be moving data through local BAR4 staging/result
                    // mirrors. Keep it poisoned so buffer reuse checks and `Drop` keep draining it,
                    // including when discovery found it busy and left `remote_peer` unset.
                    self.bridge_poisoned_in_flight = true;
                    let link_status = self.read_qsfp_reg(qsfp_reg::LINK_STATUS);
                    return Err(UramBarError::RemoteBridgeFault {
                        op: bridge_op::ABORT_CLR_DRAIN,
                        rem_status: st,
                        link_status,
                    });
                }
                core::hint::spin_loop();
            }
        }

        fn ensure_remote_bridge_idle(
            &mut self,
            op_label: &'static str,
        ) -> Result<(), UramBarError> {
            let st = self.read_qsfp_reg(qsfp_reg::REM_STATUS);
            if !self.bridge_poisoned_in_flight && (st & REM_STATUS_BUSY) == 0 {
                return Ok(());
            }
            self.abort_and_drain_remote_bridge().map_err(|_| {
                let link_status = self.read_qsfp_reg(qsfp_reg::LINK_STATUS);
                UramBarError::RemoteBridgeFault {
                    op: op_label,
                    rem_status: self.read_qsfp_reg(qsfp_reg::REM_STATUS),
                    link_status,
                }
            })
        }

        fn wait_remote_bridge_cmd(
            &mut self,
            op_label: &'static str,
            timeout: Duration,
        ) -> Result<u32, UramBarError> {
            let deadline = Instant::now() + timeout;
            loop {
                let st = self.read_qsfp_reg(qsfp_reg::REM_STATUS);
                if (st & REM_STATUS_BUSY) == 0 {
                    self.bridge_poisoned_in_flight = false;
                    let retries = u64::from((st >> 8) & 0xFF);
                    self.stats.remote_retries = self.stats.remote_retries.saturating_add(retries);
                    if (st & REM_STATUS_DONE) != 0 && (st & REM_STATUS_ERR_MASK) == 0 {
                        return Ok(st);
                    }
                    let link_status = self.read_qsfp_reg(qsfp_reg::LINK_STATUS);
                    return Err(UramBarError::RemoteBridgeFault {
                        op: op_label,
                        rem_status: st,
                        link_status,
                    });
                }
                if Instant::now() >= deadline {
                    let link_status = self.read_qsfp_reg(qsfp_reg::LINK_STATUS);
                    let _ = self.abort_and_drain_remote_bridge();
                    return Err(UramBarError::RemoteBridgeFault {
                        op: op_label,
                        rem_status: st,
                        link_status,
                    });
                }
                core::hint::spin_loop();
            }
        }

        fn remote_read_engine_reg(&mut self, engine_offset: usize) -> Result<u32, UramBarError> {
            self.ensure_remote_bridge_idle(bridge_op::AXIL_READ)?;
            let addr = (BAR0_ENGINE_BASE + engine_offset) as u32;
            self.write_qsfp_reg(qsfp_reg::REM_REM_ADDR, addr);
            self.bridge_poisoned_in_flight = true;
            self.write_qsfp_reg(qsfp_reg::REM_CTRL, REM_CTRL_START | REM_OP_AXIL_READ);
            self.wait_remote_bridge_cmd(bridge_op::AXIL_READ, DEFAULT_REMOTE_RPC_TIMEOUT)?;
            Ok(self.read_qsfp_reg(qsfp_reg::REM_AXIL_RDATA))
        }

        fn remote_write_engine_reg(
            &mut self,
            engine_offset: usize,
            val: u32,
        ) -> Result<(), UramBarError> {
            self.ensure_remote_bridge_idle(bridge_op::AXIL_WRITE)?;
            let addr = (BAR0_ENGINE_BASE + engine_offset) as u32;
            self.write_qsfp_reg(qsfp_reg::REM_REM_ADDR, addr);
            self.write_qsfp_reg(qsfp_reg::REM_AXIL_WDATA, val);
            self.bridge_poisoned_in_flight = true;
            self.write_qsfp_reg(qsfp_reg::REM_CTRL, REM_CTRL_START | REM_OP_AXIL_WRITE);
            self.wait_remote_bridge_cmd(bridge_op::AXIL_WRITE, DEFAULT_REMOTE_RPC_TIMEOUT)?;
            Ok(())
        }

        fn remote_axi_write(
            &mut self,
            local_axi_addr: u32,
            remote_axi_addr: u32,
            byte_len: u32,
        ) -> Result<(), UramBarError> {
            if byte_len == 0 {
                return Ok(());
            }
            self.ensure_remote_bridge_idle(bridge_op::AXI_WRITE)?;
            self.write_qsfp_reg(qsfp_reg::REM_LOC_ADDR, local_axi_addr);
            self.write_qsfp_reg(qsfp_reg::REM_REM_ADDR, remote_axi_addr);
            self.write_qsfp_reg(qsfp_reg::REM_BYTE_LEN, byte_len);
            self.bridge_poisoned_in_flight = true;
            self.write_qsfp_reg(qsfp_reg::REM_CTRL, REM_CTRL_START | REM_OP_AXI_WRITE);
            self.wait_remote_bridge_cmd(bridge_op::AXI_WRITE, DEFAULT_BATCH_TIMEOUT)?;
            Ok(())
        }

        fn remote_axi_read(
            &mut self,
            local_axi_addr: u32,
            remote_axi_addr: u32,
            byte_len: u32,
        ) -> Result<(), UramBarError> {
            if byte_len == 0 {
                return Ok(());
            }
            self.ensure_remote_bridge_idle(bridge_op::AXI_READ)?;
            self.write_qsfp_reg(qsfp_reg::REM_LOC_ADDR, local_axi_addr);
            self.write_qsfp_reg(qsfp_reg::REM_REM_ADDR, remote_axi_addr);
            self.write_qsfp_reg(qsfp_reg::REM_BYTE_LEN, byte_len);
            self.bridge_poisoned_in_flight = true;
            self.write_qsfp_reg(qsfp_reg::REM_CTRL, REM_CTRL_START | REM_OP_AXI_READ);
            self.wait_remote_bridge_cmd(bridge_op::AXI_READ, DEFAULT_BATCH_TIMEOUT)?;
            Ok(())
        }

        /// Forwards `byte_len` (`32`-byte aligned, `<= URAM_STREAM_WEIGHT_BYTES`) from Card #0's
        /// `BAR4` UltraRAM (`0x8000_0000`) across the `100G` fiber into Card #1's UltraRAM
        /// (`0x8000_0000`) with zero DDR4/MIG traffic on either card.
        pub fn forward_bar4_uram_to_remote(&mut self, byte_len: usize) -> Result<(), UramBarError> {
            if self.remote_peer.is_none() {
                return Err(UramBarError::RemotePeerUnavailable);
            }
            if byte_len == 0 {
                return Ok(());
            }
            self.ensure_idle()?;
            self.ensure_remote_idle()?;
            self.start_forward_bar4_uram_span_to_remote(0, 0, byte_len)?;
            self.finish_forward_bar4_uram_to_remote()
        }

        /// Launches an asynchronous `100G` hardware DMA (`REM_OP_AXI_WRITE`) forwarding
        /// `[local_uram_offset .. local_uram_offset + byte_len)` from Card #0's UltraRAM Port B
        /// (`0x8000_0000`) into Card #1's UltraRAM (`0x8000_0000 + remote_uram_offset`), returning
        /// immediately so the host can concurrently stream the next matrix into a disjoint `BAR4`
        /// Port A range from NVMe Peer-to-Peer.
        pub fn start_forward_bar4_uram_span_to_remote(
            &mut self,
            local_uram_offset: usize,
            remote_uram_offset: usize,
            byte_len: usize,
        ) -> Result<(), UramBarError> {
            if self.remote_peer.is_none() {
                return Err(UramBarError::RemotePeerUnavailable);
            }
            if byte_len == 0
                || !local_uram_offset.is_multiple_of(FPGA_AXI_BEAT_BYTES)
                || !remote_uram_offset.is_multiple_of(FPGA_AXI_BEAT_BYTES)
                || !byte_len.is_multiple_of(FPGA_AXI_BEAT_BYTES)
                || local_uram_offset
                    .checked_add(byte_len)
                    .is_none_or(|end| end > URAM_STREAM_WEIGHT_BYTES)
                || remote_uram_offset
                    .checked_add(byte_len)
                    .is_none_or(|end| end > URAM_STREAM_WEIGHT_BYTES)
            {
                return Err(UramBarError::InvalidBatchGeometry(
                    "remote URAM span must be non-empty, 32-byte aligned, and within URAM_STREAM_WEIGHT_BYTES",
                ));
            }
            self.ensure_remote_bridge_idle(bridge_op::AXI_WRITE)?;
            self.write_qsfp_reg(
                qsfp_reg::REM_LOC_ADDR,
                URAM_AXI_BASE + local_uram_offset as u32,
            );
            self.write_qsfp_reg(
                qsfp_reg::REM_REM_ADDR,
                URAM_AXI_BASE + remote_uram_offset as u32,
            );
            self.write_qsfp_reg(qsfp_reg::REM_BYTE_LEN, byte_len as u32);
            self.bridge_poisoned_in_flight = true;
            self.write_qsfp_reg(qsfp_reg::REM_CTRL, REM_CTRL_START | REM_OP_AXI_WRITE);
            Ok(())
        }

        /// Waits for an in-flight `start_forward_bar4_uram_span_to_remote` transfer to complete.
        pub fn finish_forward_bar4_uram_to_remote(&mut self) -> Result<(), UramBarError> {
            if !self.bridge_poisoned_in_flight {
                return Ok(());
            }
            self.wait_remote_bridge_cmd(bridge_op::AXI_WRITE, DEFAULT_BATCH_TIMEOUT)?;
            Ok(())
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
            if self.bridge_poisoned_in_flight
                || (self.remote_peer.is_some()
                    && (self.read_qsfp_reg(qsfp_reg::REM_STATUS) & REM_STATUS_BUSY) != 0)
            {
                self.ensure_remote_bridge_idle(bridge_op::LOCAL_BUFFER_REUSE)?;
            }
            Ok(())
        }

        fn ensure_remote_idle(&mut self) -> Result<(), UramBarError> {
            let poisoned = self
                .remote_peer
                .as_ref()
                .ok_or(UramBarError::RemotePeerUnavailable)?
                .poisoned_in_flight;
            if poisoned {
                let deadline = Instant::now() + DEFAULT_BATCH_TIMEOUT;
                loop {
                    let st = self.remote_read_engine_reg(reg::STATUS)?;
                    let qs = self.remote_read_engine_reg(qreg::Q_STATUS)?;
                    if (st & STATUS_BUSY) == 0 && (qs & Q_STATUS_BUSY) == 0 {
                        if let Some(peer) = self.remote_peer.as_mut() {
                            peer.poisoned_in_flight = false;
                            peer.seq_next = ((st >> STATUS_SEQ_SHIFT) as u16).wrapping_add(1);
                        }
                        break;
                    }
                    if Instant::now() >= deadline {
                        return Err(UramBarError::EngineBusy {
                            status: st,
                            q_status: qs,
                        });
                    }
                    std::thread::sleep(Duration::from_micros(10));
                }
            }
            let st = self.remote_read_engine_reg(reg::STATUS)?;
            let qs = self.remote_read_engine_reg(qreg::Q_STATUS)?;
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

        /// Uploads one 3-matrix `IQ4_XS` expert (`gate`, `up`, `down`) into local Card #0's `2 GiB`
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

        /// Uploads one 3-matrix `IQ4_XS` expert (`gate`, `up`, `down`) into the `100G`-attached
        /// remote peer Card #1's `2 GiB` DDR4 (`0x0000_0000..0x7EF0_0000`), returning `Ok(None)`
        /// when no remote peer is linked or when Card #1's DDR4 is full.
        #[allow(clippy::too_many_arguments)]
        pub fn try_upload_remote_ddr4_expert(
            &mut self,
            gate_blocks: &[Iq4XsBlock],
            up_blocks: &[Iq4XsBlock],
            down_blocks: &[Iq4XsBlock],
            hidden: usize,
            inter: usize,
        ) -> Result<Option<Ddr4ResidentExpert>, UramBarError> {
            let Some(rem_cursor) = self.remote_peer.as_ref().map(|p| p.ddr4_cursor) else {
                return Ok(None);
            };
            let nb_gu = hidden / 256;
            let nb_dn = inter / 256;
            let len_gu = burst_weight_byte_len(nb_gu, inter).map_err(UramBarError::Format)?;
            let len_dn = burst_weight_byte_len(nb_dn, hidden).map_err(UramBarError::Format)?;
            let stride_gu = (len_gu as u64).next_multiple_of(FPGA_DDR4_ALIGNMENT);
            let stride_dn = (len_dn as u64).next_multiple_of(FPGA_DDR4_ALIGNMENT);
            let total_need = stride_gu.saturating_mul(2).saturating_add(stride_dn);
            if rem_cursor.saturating_add(total_need) > DDR4_WEIGHT_REGION_END {
                return Ok(None);
            }

            let gate_slice =
                self.repack_and_upload_remote_ddr4(gate_blocks, nb_gu, inter, len_gu, stride_gu)?;
            let up_slice =
                self.repack_and_upload_remote_ddr4(up_blocks, nb_gu, inter, len_gu, stride_gu)?;
            let down_slice =
                self.repack_and_upload_remote_ddr4(down_blocks, nb_dn, hidden, len_dn, stride_dn)?;
            Ok(Some(Ddr4ResidentExpert {
                gate: gate_slice,
                up: up_slice,
                down: down_slice,
            }))
        }

        /// Uploads one single `IQ4_XS` matrix slice into local Card #0's DDR4 (`verify-fpga` /
        /// microbench helper).
        pub fn try_upload_ddr4_slice(
            &mut self,
            blocks: &[Iq4XsBlock],
            nb: usize,
            rows: usize,
        ) -> Result<Option<EngineWeightSlice>, UramBarError> {
            let len = burst_weight_byte_len(nb, rows).map_err(UramBarError::Format)?;
            let stride = (len as u64).next_multiple_of(FPGA_DDR4_ALIGNMENT);
            if self.ddr4_cursor.saturating_add(stride) > DDR4_WEIGHT_REGION_END {
                return Ok(None);
            }
            self.repack_and_pwrite_ddr4(blocks, nb, rows, len, stride)
                .map(Some)
        }

        /// Uploads one single `IQ4_XS` matrix slice into `100G` remote peer Card #1's DDR4.
        pub fn try_upload_remote_ddr4_slice(
            &mut self,
            blocks: &[Iq4XsBlock],
            nb: usize,
            rows: usize,
        ) -> Result<Option<EngineWeightSlice>, UramBarError> {
            let Some(rem_cursor) = self.remote_peer.as_ref().map(|p| p.ddr4_cursor) else {
                return Ok(None);
            };
            let len = burst_weight_byte_len(nb, rows).map_err(UramBarError::Format)?;
            let stride = (len as u64).next_multiple_of(FPGA_DDR4_ALIGNMENT);
            if rem_cursor.saturating_add(stride) > DDR4_WEIGHT_REGION_END {
                return Ok(None);
            }
            self.repack_and_upload_remote_ddr4(blocks, nb, rows, len, stride)
                .map(Some)
        }

        /// Uploads an already-burst-repacked 3-matrix expert record (`gate || up || down`) into
        /// local Card #0's `2 GiB` DDR4, returning `Ok(None)` when DDR4 is full.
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

        /// Uploads an already-burst-repacked 3-matrix expert record (`gate || up || down`) into
        /// `100G` remote peer Card #1's `2 GiB` DDR4, returning `Ok(None)` when no peer is linked
        /// or when Card #1's DDR4 is full.
        pub fn try_upload_remote_prepacked_ddr4_expert(
            &mut self,
            burst_record: &[u8],
            hidden: usize,
            inter: usize,
        ) -> Result<Option<Ddr4ResidentExpert>, UramBarError> {
            let Some(rem_cursor) = self.remote_peer.as_ref().map(|p| p.ddr4_cursor) else {
                return Ok(None);
            };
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
            if rem_cursor.saturating_add(total_need) > DDR4_WEIGHT_REGION_END {
                return Ok(None);
            }
            let gate =
                self.upload_raw_remote_ddr4(&burst_record[..len_gu], nb_gu, inter, stride_gu)?;
            let up = self.upload_raw_remote_ddr4(
                &burst_record[len_gu..2 * len_gu],
                nb_gu,
                inter,
                stride_gu,
            )?;
            let down = self.upload_raw_remote_ddr4(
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
                card: FpgaCardId::Local,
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
                card: FpgaCardId::Local,
                axi_base: base as u32,
                byte_len: byte_len as u32,
                rows,
                sb_per_row: nb,
            })
        }

        fn repack_and_upload_remote_ddr4(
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
            self.bounce_scratch_to_remote_ddr4(nb, rows, byte_len, aligned_stride)
        }

        fn upload_raw_remote_ddr4(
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
            self.bounce_scratch_to_remote_ddr4(nb, rows, byte_len, aligned_stride)
        }

        fn bounce_scratch_to_remote_ddr4(
            &mut self,
            nb: usize,
            rows: usize,
            byte_len: usize,
            aligned_stride: u64,
        ) -> Result<EngineWeightSlice, UramBarError> {
            let aligned_len = usize::try_from(aligned_stride).unwrap_or(byte_len);
            let rem_base = self
                .remote_peer
                .as_ref()
                .ok_or(UramBarError::RemotePeerUnavailable)?
                .ddr4_cursor;
            let mut off = 0usize;
            while off < aligned_len {
                self.ensure_remote_bridge_idle(bridge_op::AXI_WRITE)?;
                let chunk = (aligned_len - off).min(REMOTE_UPLOAD_STAGE_DDR4_BYTES);
                self.h2c
                    .write_all_at(
                        &self.repack_scratch[off..off + chunk],
                        REMOTE_UPLOAD_STAGE_DDR4_ADDR,
                    )
                    .map_err(|source| UramBarError::Io {
                        context: "pwrite remote bounce chunk to Card #0 DDR4",
                        source,
                    })?;
                self.remote_axi_write(
                    REMOTE_UPLOAD_STAGE_DDR4_ADDR as u32,
                    (rem_base + off as u64) as u32,
                    chunk as u32,
                )?;
                off += chunk;
            }
            if let Some(peer) = self.remote_peer.as_mut() {
                peer.ddr4_cursor += aligned_stride;
            }
            Ok(EngineWeightSlice {
                card: FpgaCardId::RemotePeer,
                axi_base: rem_base as u32,
                byte_len: byte_len as u32,
                rows,
                sb_per_row: nb,
            })
        }

        /// Executes a batch of single-column (`K = 1`) matrix-vector slices on local Card #0.
        pub fn execute_k1_slices(
            &mut self,
            slices: &[EngineWeightSlice],
            act_blocks: &[Q8KBlock],
            nb: usize,
            per_job_act: bool,
            results_out: &mut [f32],
        ) -> Result<(), UramBarError> {
            self.execute_slices(slices, act_blocks, nb, 1, per_job_act, results_out)
        }

        /// Executes a batch of `columns` (`1..=job_columns`) matrix-vector slices on local Card #0,
        /// writing row-major `rows * columns` floats (`row * columns + col`) per slice.
        pub fn execute_slices(
            &mut self,
            slices: &[EngineWeightSlice],
            act_blocks: &[Q8KBlock],
            nb: usize,
            columns: usize,
            per_job_act: bool,
            results_out: &mut [f32],
        ) -> Result<(), UramBarError> {
            let t0 = Instant::now();
            if slices.is_empty() {
                if !results_out.is_empty() {
                    return Err(UramBarError::InvalidBatchGeometry(
                        "results_out non-empty when slices is empty",
                    ));
                }
                return Ok(());
            }
            self.ensure_idle()?;

            let stage_axi_base = URAM_AXI_BASE + URAM_STAGE_BAR4_OFFSET as u32;
            let res_axi_base = URAM_AXI_BASE + URAM_RES_BAR4_OFFSET as u32;
            let seq_base = self.seq_next;
            let plan = encode_stage_buffer(
                FpgaCardId::Local,
                slices,
                act_blocks,
                nb,
                columns,
                self.job_columns,
                per_job_act,
                self.queue_depth,
                seq_base,
                stage_axi_base,
                URAM_STAGE_BYTES,
                res_axi_base,
                URAM_RES_BYTES,
                results_out.len(),
                &mut self.stage_scratch,
            )?;

            write_aligned_mmio_window(
                self.bar4.ptr,
                self.bar4.len,
                URAM_STAGE_BAR4_OFFSET,
                &self.stage_scratch[..plan.stage_len],
            )?;

            self.launch_local_queue(stage_axi_base, slices.len())?;
            let cyc =
                self.complete_local_queue(slices, seq_base, &plan, res_axi_base, results_out)?;

            self.stats.batches += 1;
            self.stats.jobs += slices.len() as u64;
            self.stats.engine_cycles += cyc;
            self.stats.host_ns += t0.elapsed().as_nanos() as u64;
            Ok(())
        }

        /// Executes `K = 1` matrix-vector slices concurrently across **both** local Card #0
        /// (`local_slices`) and `100G`-attached remote peer Card #1 (`remote_slices`), overlapping
        /// Card #0's DDR4/URAM stream with Card #1's DDR4/URAM stream across the `103.125 Gbps`
        /// optical link and verifying full `QueueRecord`, `Q_STATUS`, `ROWS_WR`, and `BEATS_W`
        /// integrity on both cards.
        #[allow(clippy::too_many_arguments)]
        pub fn execute_dual_k1_slices(
            &mut self,
            local_slices: &[EngineWeightSlice],
            local_act_blocks: &[Q8KBlock],
            remote_slices: &[EngineWeightSlice],
            remote_act_blocks: &[Q8KBlock],
            nb: usize,
            per_job_act: bool,
            local_results_out: &mut [f32],
            remote_results_out: &mut [f32],
        ) -> Result<(), UramBarError> {
            self.execute_dual_slices(
                local_slices,
                local_act_blocks,
                1,
                remote_slices,
                remote_act_blocks,
                1,
                nb,
                per_job_act,
                local_results_out,
                remote_results_out,
            )
        }

        /// Executes `local_columns`-wide slices on Card #0 (`1..=job_columns`) concurrently with
        /// `remote_columns`-wide slices on `100G`-attached Card #1 (`1..=remote_job_columns`),
        /// writing row-major `rows * columns` floats (`row * columns + col`) per slice.
        #[allow(clippy::too_many_arguments)]
        pub fn execute_dual_slices(
            &mut self,
            local_slices: &[EngineWeightSlice],
            local_act_blocks: &[Q8KBlock],
            local_columns: usize,
            remote_slices: &[EngineWeightSlice],
            remote_act_blocks: &[Q8KBlock],
            remote_columns: usize,
            nb: usize,
            per_job_act: bool,
            local_results_out: &mut [f32],
            remote_results_out: &mut [f32],
        ) -> Result<(), UramBarError> {
            if local_slices.is_empty() && !local_results_out.is_empty() {
                return Err(UramBarError::InvalidBatchGeometry(
                    "local_results_out non-empty when local_slices is empty",
                ));
            }
            if remote_slices.is_empty() {
                if !remote_results_out.is_empty() {
                    return Err(UramBarError::InvalidBatchGeometry(
                        "remote_results_out non-empty when remote_slices is empty",
                    ));
                }
                return self.execute_slices(
                    local_slices,
                    local_act_blocks,
                    nb,
                    local_columns,
                    per_job_act,
                    local_results_out,
                );
            }

            let t0 = Instant::now();
            // Always drain local engine + 100G bridge even when `local_slices` is empty, because
            // remote batches stage descriptors/activations and receive results via local BAR4
            // mirror halves that overlap a single-card batch's full staging/result arenas.
            self.ensure_idle()?;
            self.ensure_remote_idle()?;
            let (rem_q_depth, rem_k_max, rem_seq_base) = {
                let peer = self
                    .remote_peer
                    .as_ref()
                    .ok_or(UramBarError::RemotePeerUnavailable)?;
                (peer.queue_depth, peer.job_columns, peer.seq_next)
            };

            let engine_stage_axi = URAM_AXI_BASE + URAM_STAGE_BAR4_OFFSET as u32;
            let engine_res_axi = URAM_AXI_BASE + URAM_RES_BAR4_OFFSET as u32;
            let mirror_stage_axi = URAM_AXI_BASE + URAM_REMOTE_STAGE_BAR4_OFFSET as u32;
            let mirror_res_axi = URAM_AXI_BASE + URAM_REMOTE_RES_BAR4_OFFSET as u32;

            let loc_seq_base = self.seq_next;
            let loc_plan = if !local_slices.is_empty() {
                let p = encode_stage_buffer(
                    FpgaCardId::Local,
                    local_slices,
                    local_act_blocks,
                    nb,
                    local_columns,
                    self.job_columns,
                    per_job_act,
                    self.queue_depth,
                    loc_seq_base,
                    engine_stage_axi,
                    URAM_DUAL_STAGE_HALF_BYTES,
                    engine_res_axi,
                    URAM_DUAL_RES_HALF_BYTES,
                    local_results_out.len(),
                    &mut self.stage_scratch[..URAM_DUAL_STAGE_HALF_BYTES],
                )?;
                write_aligned_mmio_window(
                    self.bar4.ptr,
                    self.bar4.len,
                    URAM_STAGE_BAR4_OFFSET,
                    &self.stage_scratch[..p.stage_len],
                )?;
                Some(p)
            } else {
                None
            };

            let rem_plan = encode_stage_buffer(
                FpgaCardId::RemotePeer,
                remote_slices,
                remote_act_blocks,
                nb,
                remote_columns,
                rem_k_max,
                per_job_act,
                rem_q_depth,
                rem_seq_base,
                engine_stage_axi,
                URAM_DUAL_STAGE_HALF_BYTES,
                engine_res_axi,
                URAM_DUAL_RES_HALF_BYTES,
                remote_results_out.len(),
                &mut self.remote_stage_scratch,
            )?;
            write_aligned_mmio_window(
                self.bar4.ptr,
                self.bar4.len,
                URAM_REMOTE_STAGE_BAR4_OFFSET,
                &self.remote_stage_scratch[..rem_plan.stage_len],
            )?;

            // 1. Launch Card #0 local queue FIRST so Card #0 DDR4 starts streaming immediately
            //    while Card #1's ~2.4 KiB stage packet crosses the 100G fiber from UltraRAM!
            if loc_plan.is_some() {
                self.launch_local_queue(engine_stage_axi, local_slices.len())?;
            }

            // 2. DMA Card #1 stage mirror (`0x801A_C000 -> 100G -> Card #1 0x8019_8000`) and
            //    launch Card #1's hardware queue in parallel!
            let remote_launch_res: Result<(), UramBarError> = (|| {
                self.remote_axi_write(
                    mirror_stage_axi,
                    engine_stage_axi,
                    rem_plan.stage_len as u32,
                )?;
                let rem_idle_st = self.remote_read_engine_reg(reg::STATUS)?;
                if (status_error_bits(rem_idle_st) & QUEUE_ERR_STRAY) != 0 {
                    let q_status = self.remote_read_engine_reg(qreg::Q_STATUS)?;
                    let q_errs = self.remote_read_engine_reg(qreg::Q_ERRS)?;
                    let _ = self.remote_write_engine_reg(reg::CTRL, CTRL_CLEAR);
                    return Err(UramBarError::QueueFault {
                        q_status,
                        status: rem_idle_st,
                        q_errs,
                    });
                }
                self.remote_write_engine_reg(reg::CTRL, CTRL_CLEAR)?;
                self.remote_write_engine_reg(qreg::Q_BASE, engine_stage_axi)?;
                self.remote_write_engine_reg(qreg::Q_COUNT, remote_slices.len() as u32)?;
                // Mark remote queue in-flight BEFORE sending Q_CTRL_START so even if the return
                // ACK times out after Card #1 already started executing, ensure_remote_idle / Drop
                // drains Card #1 and resynchronizes peer.seq_next.
                if let Some(peer) = self.remote_peer.as_mut() {
                    peer.poisoned_in_flight = true;
                }
                self.remote_write_engine_reg(qreg::Q_CTRL, Q_CTRL_START)?;
                Ok(())
            })();

            remote_launch_res?;

            // 3. Complete Card #0 local queue first (zero fiber traffic while Card #1 runs!).
            let mut loc_cyc = 0u64;
            if let Some(lp) = &loc_plan {
                loc_cyc = self.complete_local_queue(
                    local_slices,
                    loc_seq_base,
                    lp,
                    engine_res_axi,
                    local_results_out,
                )?;
            }

            // 4. Complete Card #1 remote queue, DMA results (`Card #1 0x801C_0000 -> 100G ->
            //    Card #0 0x801E_0000`), and C2H burst readback!
            let rem_cyc = self.complete_remote_queue(
                remote_slices,
                rem_seq_base,
                &rem_plan,
                engine_res_axi,
                mirror_res_axi,
                remote_results_out,
            )?;

            if !local_slices.is_empty() {
                self.stats.batches += 1;
                self.stats.jobs += local_slices.len() as u64;
                self.stats.engine_cycles += loc_cyc;
            }
            self.stats.remote_batches += 1;
            self.stats.remote_jobs += remote_slices.len() as u64;
            self.stats.remote_engine_cycles += rem_cyc;
            self.stats.host_ns += t0.elapsed().as_nanos() as u64;
            Ok(())
        }

        fn launch_local_queue(
            &mut self,
            stage_axi_base: u32,
            n_slices: usize,
        ) -> Result<(), UramBarError> {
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
            self.write_reg(qreg::Q_BASE, stage_axi_base);
            self.write_reg(qreg::Q_COUNT, n_slices as u32);
            self.poisoned_in_flight = true;
            self.write_reg(qreg::Q_CTRL, Q_CTRL_START);
            Ok(())
        }

        fn complete_local_queue(
            &mut self,
            slices: &[EngineWeightSlice],
            seq_base: u16,
            plan: &EncodedStagePlan,
            res_axi_base: u32,
            results_out: &mut [f32],
        ) -> Result<u64, UramBarError> {
            let stream_secs = (plan.expected_weight_bytes
                + plan.stage_len as u64
                + plan.res_readback_end as u64) as f64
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
            self.poisoned_in_flight = false;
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
            let expected_rows = plan.total_out_floats as u64;
            let expected_beats = plan.expected_weight_bytes / (FPGA_AXI_BEAT_BYTES as u64);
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

            self.c2h
                .read_exact_at(
                    &mut self.res_scratch.as_mut_slice()[..plan.res_readback_end],
                    u64::from(res_axi_base),
                )
                .map_err(|source| UramBarError::Io {
                    context: "pread batch results from XDMA C2H UltraRAM Port B",
                    source,
                })?;
            let res_buf = self.res_scratch.as_slice();
            let mut out_cursor = 0usize;
            for (slice, &res_off) in slices.iter().zip(&plan.res_offsets) {
                let n_floats = slice.rows * plan.columns;
                let raw_words = &res_buf[res_off..res_off + n_floats * 4];
                for (r, chunk) in raw_words.as_chunks::<4>().0.iter().enumerate() {
                    results_out[out_cursor + r] = f32::from_le_bytes(*chunk);
                }
                out_cursor += n_floats;
            }

            Ok(u64::from(self.read_reg(reg::CYC_TOTAL)))
        }

        fn complete_remote_queue(
            &mut self,
            slices: &[EngineWeightSlice],
            seq_base: u16,
            plan: &EncodedStagePlan,
            remote_res_axi: u32,
            local_mirror_res_axi: u32,
            results_out: &mut [f32],
        ) -> Result<u64, UramBarError> {
            let stream_secs = (plan.expected_weight_bytes
                + plan.stage_len as u64
                + plan.res_readback_end as u64) as f64
                / QUEUE_TIMEOUT_FLOOR_BYTES_PER_SEC;
            let batch_timeout = DEFAULT_BATCH_TIMEOUT
                + Duration::from_secs_f64(stream_secs)
                + QUEUE_TIMEOUT_PER_JOB.saturating_mul(slices.len() as u32);
            let deadline = Instant::now() + batch_timeout;
            let q_status = loop {
                let qs = match self.remote_read_engine_reg(qreg::Q_STATUS) {
                    Ok(v) => v,
                    Err(err) => {
                        if let Some(peer) = self.remote_peer.as_mut() {
                            peer.poisoned_in_flight = true;
                        }
                        return Err(err);
                    }
                };
                if (qs & Q_STATUS_DONE) != 0 && (qs & Q_STATUS_BUSY) == 0 {
                    break qs;
                }
                if Instant::now() >= deadline {
                    if let Some(peer) = self.remote_peer.as_mut() {
                        peer.poisoned_in_flight = true;
                    }
                    return Err(UramBarError::QueueTimeout { q_status: qs });
                }
                for _ in 0..32 {
                    core::hint::spin_loop();
                }
            };

            let status = self.remote_read_engine_reg(reg::STATUS)?;
            if let Some(peer) = self.remote_peer.as_mut() {
                peer.seq_next = ((status >> STATUS_SEQ_SHIFT) as u16).wrapping_add(1);
                peer.poisoned_in_flight = false;
            }
            let q_errs = self.remote_read_engine_reg(qreg::Q_ERRS)?;
            let n_done = (q_status >> Q_STATUS_DONE_SHIFT) as usize;
            if (q_status & Q_STATUS_FETCH_ERR) != 0 {
                return Err(UramBarError::QueueFault {
                    q_status,
                    status,
                    q_errs,
                });
            }
            for i in 0..n_done.min(slices.len()) {
                let rec = QueueRecord(self.remote_read_engine_reg(qreg::RECORDS + 4 * i)?);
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

            let rows_written = self.remote_read_engine_reg(reg::ROWS_WR)?;
            let beats_written = self.remote_read_engine_reg(reg::BEATS_W)?;
            let expected_rows = plan.total_out_floats as u64;
            let expected_beats = plan.expected_weight_bytes / (FPGA_AXI_BEAT_BYTES as u64);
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

            // Pull Card #1's float result arena (`0x801C_0000`) across the 100G fiber into
            // Card #0's mirror half (`0x801E_0000`) and read back via XDMA C2H!
            self.remote_axi_read(
                local_mirror_res_axi,
                remote_res_axi,
                plan.res_readback_end as u32,
            )?;
            self.c2h
                .read_exact_at(
                    &mut self.remote_res_scratch.as_mut_slice()[..plan.res_readback_end],
                    u64::from(local_mirror_res_axi),
                )
                .map_err(|source| UramBarError::Io {
                    context: "pread remote peer results from XDMA C2H UltraRAM Port B",
                    source,
                })?;
            let res_buf = self.remote_res_scratch.as_slice();
            let mut out_cursor = 0usize;
            for (slice, &res_off) in slices.iter().zip(&plan.res_offsets) {
                let n_floats = slice.rows * plan.columns;
                let raw_words = &res_buf[res_off..res_off + n_floats * 4];
                for (r, chunk) in raw_words.as_chunks::<4>().0.iter().enumerate() {
                    results_out[out_cursor + r] = f32::from_le_bytes(*chunk);
                }
                out_cursor += n_floats;
            }

            Ok(u64::from(self.remote_read_engine_reg(reg::CYC_TOTAL)?))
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

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::cell::RefCell;
        use std::collections::HashMap;
        use std::rc::Rc;

        use crate::queue::QUEUE_DESC_VERSION;

        type TestResult = Result<(), Box<dyn std::error::Error>>;

        const QUEUE_DEPTH: u32 = 512;
        const K_MAX: u32 = 4;
        const PATTERN: [u8; 4] = [0x5A, 0xC3, 0x96, 0x0F];
        const PATTERN_WORD: u32 = u32::from_le_bytes(PATTERN);

        /// `REM_STATUS.BUSY` of the scripted remote worker bridge.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        enum Busy {
            Clear,
            /// Busy for this many more `REM_STATUS` reads, then clear.
            ClearsAfterReads(u32),
            /// Busy until the script changes.
            Stuck,
        }

        /// A card as `BAR0` shows it: plain register words, plus a remote worker bridge whose
        /// `BUSY` bit follows a script and whose `REM_OP_AXIL_READ` serves the peer card's words.
        #[derive(Debug)]
        struct ScriptedCard {
            words: HashMap<usize, u32>,
            peer_words: HashMap<u32, u32>,
            busy: Busy,
            /// `BUSY` once a `REM_CTRL_START` is written; `Clear` completes the command at once.
            busy_after_start: Busy,
            /// `BUSY` once a `REM_OP_ABORT_CLR` is written; `None` leaves the bridge as it was.
            busy_after_abort: Option<Busy>,
            /// A command has been started, so an idle `REM_STATUS` reads `DONE`.
            command_started: bool,
            writes: Vec<(usize, u32)>,
        }

        impl ScriptedCard {
            /// The words of an idle `FWE1` engine with the UltraRAM and queue capabilities.
            fn engine_words() -> [(usize, u32); 3] {
                let params2 = (((URAM_TOTAL_BYTES / 1024) as u32) << 16) | K_MAX;
                let q_params = (QUEUE_DESC_VERSION << 16) | QUEUE_DEPTH;
                [
                    (reg::ID, ENGINE_ID_FWE1),
                    (reg::PARAMS2, params2),
                    (qreg::Q_PARAMS, q_params),
                ]
            }

            /// One idle card whose bridge is idle and whose link to an idle, calibrated peer
            /// card is up.
            fn linked_pair() -> Self {
                let mut words = HashMap::new();
                let mut peer_words = HashMap::new();
                for (offset, val) in Self::engine_words() {
                    words.insert(BAR0_ENGINE_BASE + offset, val);
                    peer_words.insert((BAR0_ENGINE_BASE + offset) as u32, val);
                }
                for (offset, val) in [
                    (qsfp_reg::CORE_ID, QSFP_CORE_ID_MAGIC),
                    (qsfp_reg::REM_CAP, REM_BRIDGE_CAP_MAGIC),
                    (qsfp_reg::LINK_STATUS, QSFP_LINK_UP_MASK),
                    (
                        qsfp_reg::LANE_MAP,
                        QSFP_REMOTE_MIG_CALIBRATED << QSFP_REMOTE_MIG_SHIFT,
                    ),
                ] {
                    words.insert(BAR0_QSFP_BASE + offset, val);
                }
                Self {
                    words,
                    peer_words,
                    busy: Busy::Clear,
                    busy_after_start: Busy::Clear,
                    busy_after_abort: None,
                    command_started: false,
                    writes: Vec::new(),
                }
            }

            fn set_link_status(&mut self, link_status: u32) {
                self.words
                    .insert(BAR0_QSFP_BASE + qsfp_reg::LINK_STATUS, link_status);
            }

            fn word(&self, bar0_offset: usize) -> u32 {
                self.words.get(&bar0_offset).copied().unwrap_or(0)
            }

            fn read_rem_status(&mut self) -> u32 {
                let busy = match self.busy {
                    Busy::Clear => false,
                    Busy::Stuck => true,
                    Busy::ClearsAfterReads(0) => {
                        self.busy = Busy::Clear;
                        false
                    }
                    Busy::ClearsAfterReads(n) => {
                        self.busy = Busy::ClearsAfterReads(n - 1);
                        true
                    }
                };
                if busy {
                    REM_STATUS_BUSY
                } else if self.command_started {
                    REM_STATUS_DONE
                } else {
                    0
                }
            }

            fn write_rem_ctrl(&mut self, val: u32) {
                if (val & REM_CTRL_START) != 0 {
                    // A busy bridge ignores START.
                    if self.busy != Busy::Clear {
                        return;
                    }
                    self.command_started = true;
                    self.busy = self.busy_after_start;
                    if (val & !REM_CTRL_START) == REM_OP_AXIL_READ {
                        let addr = self.word(BAR0_QSFP_BASE + qsfp_reg::REM_REM_ADDR);
                        let data = self.peer_words.get(&addr).copied().unwrap_or(0);
                        self.words
                            .insert(BAR0_QSFP_BASE + qsfp_reg::REM_AXIL_RDATA, data);
                    }
                } else if val == REM_OP_ABORT_CLR {
                    // An abort clears DONE whether or not it stops the transfer.
                    self.command_started = false;
                    if let Some(busy) = self.busy_after_abort {
                        self.busy = busy;
                    }
                }
            }

            fn rem_ctrl_writes(&self) -> Vec<u32> {
                self.writes
                    .iter()
                    .filter(|(offset, _)| *offset == BAR0_QSFP_BASE + qsfp_reg::REM_CTRL)
                    .map(|&(_, val)| val)
                    .collect()
            }

            fn aborts(&self) -> usize {
                self.rem_ctrl_writes()
                    .iter()
                    .filter(|&&val| val == REM_OP_ABORT_CLR)
                    .count()
            }

            fn starts(&self) -> usize {
                self.rem_ctrl_writes()
                    .iter()
                    .filter(|&&val| (val & REM_CTRL_START) != 0)
                    .count()
            }

            fn qsfp_ctrl_writes(&self) -> usize {
                self.writes
                    .iter()
                    .filter(|(offset, _)| *offset == BAR0_QSFP_BASE + qsfp_reg::CTRL)
                    .count()
            }
        }

        /// A [`ScriptedCard`] shared between the engine under test and the test itself.
        type SharedCard = Rc<RefCell<ScriptedCard>>;

        /// [`Bar0Registers`] over a [`SharedCard`].
        struct ScriptedBar0(SharedCard);

        impl Bar0Registers for ScriptedBar0 {
            fn read_word(&self, bar0_offset: usize) -> u32 {
                let mut card = self.0.borrow_mut();
                if bar0_offset == BAR0_QSFP_BASE + qsfp_reg::REM_STATUS {
                    card.read_rem_status()
                } else {
                    card.word(bar0_offset)
                }
            }

            fn write_word(&mut self, bar0_offset: usize, val: u32) {
                let mut card = self.0.borrow_mut();
                card.writes.push((bar0_offset, val));
                if bar0_offset == BAR0_QSFP_BASE + qsfp_reg::REM_CTRL {
                    card.write_rem_ctrl(val);
                } else {
                    card.words.insert(bar0_offset, val);
                }
            }
        }

        type ScriptedEngine = UramBarEngine<ScriptedBar0>;

        /// Brings an engine up over `card`, a zeroed file-backed `BAR4`, and empty files for the
        /// DMA channels. Also returns a second handle to the H2C file, which shows whether
        /// anything was written toward DDR4.
        fn bring_up_with_h2c(
            card: ScriptedCard,
        ) -> Result<(SharedCard, ScriptedEngine, File), Box<dyn std::error::Error>> {
            let bar4_file = tempfile::tempfile()?;
            bar4_file.set_len(URAM_TOTAL_BYTES as u64)?;
            let bar4 = MmapWindow::map_rw(&bar4_file, URAM_TOTAL_BYTES, "mmap file-backed BAR4")?;
            let h2c = tempfile::tempfile()?;
            let h2c_view = h2c.try_clone()?;
            let card = Rc::new(RefCell::new(card));
            let engine = UramBarEngine::bring_up(
                ScriptedBar0(Rc::clone(&card)),
                bar4,
                false,
                h2c,
                tempfile::tempfile()?,
                "0000:00:00.0",
                0,
            )?;
            Ok((card, engine, h2c_view))
        }

        fn bring_up(
            card: ScriptedCard,
        ) -> Result<(SharedCard, ScriptedEngine), Box<dyn std::error::Error>> {
            let (card, engine, _) = bring_up_with_h2c(card)?;
            Ok((card, engine))
        }

        fn refuses_bar4_reuse(engine: &mut ScriptedEngine, bar4_offset: usize) -> bool {
            matches!(
                engine.write_bar4_fenced(bar4_offset, &PATTERN),
                Err(UramBarError::RemoteBridgeFault {
                    op: bridge_op::LOCAL_BUFFER_REUSE,
                    rem_status,
                    ..
                }) if (rem_status & REM_STATUS_BUSY) != 0
            )
        }

        #[test]
        fn bar4_reuse_is_refused_until_a_drain_sees_the_bridge_idle() -> TestResult {
            // A transfer is running on the bridge at bring-up and ignores the abort.
            let mut card = ScriptedCard::linked_pair();
            card.busy = Busy::Stuck;
            let (card, mut engine) = bring_up(card)?;
            assert!(!engine.has_remote_peer());
            assert_eq!(card.borrow().aborts(), 1);

            for drains in [2, 3] {
                assert!(refuses_bar4_reuse(&mut engine, 0));
                assert_eq!(engine.fence_bar4_p2p_landing(0)?, 0);
                assert_eq!(card.borrow().aborts(), drains);
            }

            // The next abort takes effect a few status reads later.
            card.borrow_mut().busy_after_abort = Some(Busy::ClearsAfterReads(3));
            engine.write_bar4_fenced(0, &PATTERN)?;
            assert_eq!(engine.fence_bar4_p2p_landing(0)?, PATTERN_WORD);
            assert_eq!(card.borrow().aborts(), 4);

            // A drained bridge is not aborted again.
            engine.write_bar4_fenced(4, &PATTERN)?;
            assert_eq!(engine.fence_bar4_p2p_landing(4)?, PATTERN_WORD);
            assert_eq!(card.borrow().aborts(), 4);
            Ok(())
        }

        /// A bridge found busy at bring-up, on a card whose link never comes up, attaches no
        /// peer and is not aborted by discovery, yet still blocks `BAR4` reuse until drained.
        fn busy_bridge_without_link_blocks_bar4_reuse(
            link_status: u32,
        ) -> Result<SharedCard, Box<dyn std::error::Error>> {
            let mut card = ScriptedCard::linked_pair();
            card.set_link_status(link_status);
            card.busy = Busy::Stuck;
            let (card, mut engine) = bring_up(card)?;
            assert!(!engine.has_remote_peer());
            assert_eq!(engine.card_count(), 1);
            assert_eq!(card.borrow().aborts(), 0);

            assert!(refuses_bar4_reuse(&mut engine, 0));
            assert_eq!(engine.fence_bar4_p2p_landing(0)?, 0);
            assert_eq!(card.borrow().aborts(), 1);

            card.borrow_mut().busy_after_abort = Some(Busy::Clear);
            engine.write_bar4_fenced(0, &PATTERN)?;
            assert_eq!(engine.fence_bar4_p2p_landing(0)?, PATTERN_WORD);
            assert!(!engine.has_remote_peer());
            Ok(card)
        }

        #[test]
        fn busy_bridge_with_module_absent_blocks_bar4_reuse() -> TestResult {
            let card = busy_bridge_without_link_blocks_bar4_reuse(QSFP_LINK_MOD_PRSN_L_BIT)?;
            // No module: discovery leaves the transceiver controls alone.
            assert_eq!(card.borrow().qsfp_ctrl_writes(), 0);
            Ok(())
        }

        #[test]
        fn busy_bridge_with_link_down_blocks_bar4_reuse() -> TestResult {
            let card = busy_bridge_without_link_blocks_bar4_reuse(0)?;
            // Module present, lanes down: discovery tried to bring the link up first.
            assert!(card.borrow().qsfp_ctrl_writes() > 0);
            Ok(())
        }

        #[test]
        fn lost_start_acknowledge_blocks_remote_and_local_work_until_drained() -> TestResult {
            let (card, mut engine, h2c) = bring_up_with_h2c(ScriptedCard::linked_pair())?;
            assert!(engine.has_remote_peer());
            assert_eq!(engine.remote_queue_depth(), Some(QUEUE_DEPTH as usize));
            engine.write_bar4_fenced(URAM_STAGE_BAR4_OFFSET, &PATTERN)?;
            engine.write_bar4_fenced(URAM_REMOTE_STAGE_BAR4_OFFSET, &PATTERN)?;

            // The bridge takes the next START and never reports back; aborts are ignored too.
            // The command that times out sends one abort.
            card.borrow_mut().busy_after_start = Busy::Stuck;
            let aborts = card.borrow().aborts();
            assert!(matches!(
                engine.forward_bar4_uram_to_remote(FPGA_AXI_BEAT_BYTES),
                Err(UramBarError::RemoteBridgeFault {
                    op: bridge_op::AXIL_READ,
                    rem_status,
                    ..
                }) if (rem_status & REM_STATUS_BUSY) != 0
            ));
            assert_eq!(card.borrow().aborts(), aborts + 1);
            let starts = card.borrow().starts();

            // The next remote operations are refused: an upload before it writes its bounce
            // chunk toward DDR4, a BAR4 forward as reuse of the local buffer.
            let matrix_len = burst_weight_byte_len(1, 256)?;
            let record = vec![0u8; 3 * matrix_len];
            assert!(matches!(
                engine.try_upload_remote_prepacked_ddr4_expert(&record, 256, 256),
                Err(UramBarError::RemoteBridgeFault {
                    op: bridge_op::AXI_WRITE,
                    ..
                })
            ));
            assert_eq!(h2c.metadata()?.len(), 0);
            assert!(matches!(
                engine.forward_bar4_uram_to_remote(FPGA_AXI_BEAT_BYTES),
                Err(UramBarError::RemoteBridgeFault {
                    op: bridge_op::LOCAL_BUFFER_REUSE,
                    ..
                })
            ));

            // The next local batch, and a remote-only batch that would stage through the local
            // BAR4 mirror, are refused before they touch BAR4.
            let acts = vec![Q8KBlock::from_parts(0.25, [1; 256])?; 8];
            let mut results = vec![0f32; 512];
            let local = EngineWeightSlice::in_uram(0, 512, 8)?;
            assert!(matches!(
                engine.execute_k1_slices(&[local], &acts, 8, false, &mut results),
                Err(UramBarError::RemoteBridgeFault {
                    op: bridge_op::LOCAL_BUFFER_REUSE,
                    ..
                })
            ));
            let remote = EngineWeightSlice::in_remote_uram(0, 512, 8)?;
            assert!(matches!(
                engine.execute_dual_k1_slices(
                    &[],
                    &[],
                    &[remote],
                    &acts,
                    8,
                    false,
                    &mut [],
                    &mut results,
                ),
                Err(UramBarError::RemoteBridgeFault {
                    op: bridge_op::LOCAL_BUFFER_REUSE,
                    ..
                })
            ));
            assert_eq!(card.borrow().starts(), starts);
            assert_eq!(
                engine.fence_bar4_p2p_landing(URAM_STAGE_BAR4_OFFSET)?,
                PATTERN_WORD
            );
            assert_eq!(
                engine.fence_bar4_p2p_landing(URAM_REMOTE_STAGE_BAR4_OFFSET)?,
                PATTERN_WORD
            );

            // Once an abort clears BUSY the same remote operation runs.
            {
                let mut card = card.borrow_mut();
                card.busy_after_abort = Some(Busy::Clear);
                card.busy_after_start = Busy::Clear;
            }
            engine.forward_bar4_uram_to_remote(FPGA_AXI_BEAT_BYTES)?;
            let card = card.borrow();
            assert_eq!(
                card.rem_ctrl_writes().last().copied(),
                Some(REM_CTRL_START | REM_OP_AXI_WRITE)
            );
            assert_eq!(
                card.word(BAR0_QSFP_BASE + qsfp_reg::REM_BYTE_LEN),
                FPGA_AXI_BEAT_BYTES as u32
            );
            Ok(())
        }

        #[test]
        fn start_lost_during_discovery_blocks_bar4_reuse_without_a_peer() -> TestResult {
            // The first command discovery sends is taken and never reported back.
            let mut card = ScriptedCard::linked_pair();
            card.busy_after_start = Busy::Stuck;
            let (card, mut engine) = bring_up(card)?;
            assert!(!engine.has_remote_peer());
            assert_eq!(card.borrow().starts(), 1);

            // With no peer attached, only the in-flight record stands between the running
            // transfer and BAR4.
            assert!(refuses_bar4_reuse(&mut engine, 0));
            assert_eq!(engine.fence_bar4_p2p_landing(0)?, 0);

            let aborts = card.borrow().aborts();
            drop(engine);
            assert_eq!(card.borrow().aborts(), aborts + 1);
            Ok(())
        }

        #[test]
        fn abort_that_times_out_keeps_the_bridge_poisoned_after_busy_clears() -> TestResult {
            let (card, mut engine) = bring_up(ScriptedCard::linked_pair())?;
            assert!(engine.has_remote_peer());
            let aborts = card.borrow().aborts();

            // BUSY rises with no command of this handle in flight, and ignores the abort.
            card.borrow_mut().busy = Busy::Stuck;
            assert!(refuses_bar4_reuse(&mut engine, 0));
            assert_eq!(card.borrow().aborts(), aborts + 1);

            // The transfer then ends by itself. The abort that timed out left the bridge
            // poisoned, so it is aborted once more before reuse, and never again after.
            card.borrow_mut().busy = Busy::Clear;
            engine.write_bar4_fenced(0, &PATTERN)?;
            assert_eq!(engine.fence_bar4_p2p_landing(0)?, PATTERN_WORD);
            assert_eq!(card.borrow().aborts(), aborts + 2);
            engine.write_bar4_fenced(4, &PATTERN)?;
            drop(engine);
            assert_eq!(card.borrow().aborts(), aborts + 2);
            Ok(())
        }

        #[test]
        fn drop_aborts_a_poisoned_bridge() -> TestResult {
            let mut card = ScriptedCard::linked_pair();
            card.set_link_status(QSFP_LINK_MOD_PRSN_L_BIT);
            card.busy = Busy::Stuck;
            let (card, engine) = bring_up(card)?;
            assert!(card.borrow().rem_ctrl_writes().is_empty());
            drop(engine);
            assert_eq!(card.borrow().rem_ctrl_writes(), [REM_OP_ABORT_CLR]);
            Ok(())
        }

        #[test]
        fn drop_of_an_idle_engine_writes_no_register() -> TestResult {
            let (card, engine) = bring_up(ScriptedCard::linked_pair())?;
            let writes = card.borrow().writes.len();
            drop(engine);
            assert_eq!(card.borrow().writes.len(), writes);
            Ok(())
        }

        #[test]
        fn dual_batch_without_slices_rejects_result_buffers() -> TestResult {
            let (card, mut engine) = bring_up(ScriptedCard::linked_pair())?;
            let writes = card.borrow().writes.len();
            let mut results = [0f32; 4];
            assert!(matches!(
                engine.execute_dual_k1_slices(&[], &[], &[], &[], 8, false, &mut results, &mut []),
                Err(UramBarError::InvalidBatchGeometry(_))
            ));
            assert!(matches!(
                engine.execute_dual_k1_slices(&[], &[], &[], &[], 8, false, &mut [], &mut results),
                Err(UramBarError::InvalidBatchGeometry(_))
            ));
            engine.execute_dual_k1_slices(&[], &[], &[], &[], 8, false, &mut [], &mut [])?;
            assert_eq!(card.borrow().writes.len(), writes);
            Ok(())
        }

        #[test]
        fn async_uram_span_forward_validates_bounds_and_drains_poisoned_bridge() -> TestResult {
            let (card, mut engine) = bring_up(ScriptedCard::linked_pair())?;

            // Zero-length, misaligned, or out-of-window spans are rejected before any BAR0 write.
            let writes_before = card.borrow().writes.len();
            assert!(matches!(
                engine.start_forward_bar4_uram_span_to_remote(0, 0, 0),
                Err(UramBarError::InvalidBatchGeometry(_))
            ));
            assert!(matches!(
                engine.start_forward_bar4_uram_span_to_remote(16, 0, 64),
                Err(UramBarError::InvalidBatchGeometry(_))
            ));
            assert!(matches!(
                engine.start_forward_bar4_uram_span_to_remote(0, 16, 64),
                Err(UramBarError::InvalidBatchGeometry(_))
            ));
            assert!(matches!(
                engine.start_forward_bar4_uram_span_to_remote(0, 0, 48),
                Err(UramBarError::InvalidBatchGeometry(_))
            ));
            assert!(matches!(
                engine.start_forward_bar4_uram_span_to_remote(0, 0, URAM_STREAM_WEIGHT_BYTES + 32),
                Err(UramBarError::InvalidBatchGeometry(_))
            ));
            assert_eq!(card.borrow().writes.len(), writes_before);

            // Valid span kick sets `bridge_poisoned_in_flight`, and `finish_forward_bar4_uram_to_remote`
            // clears it cleanly once `REM_STATUS_DONE` is observed.
            engine.start_forward_bar4_uram_span_to_remote(0x8_8000, 0x8_8000, 0x8_8000)?;
            engine.finish_forward_bar4_uram_to_remote()?;
            // Second `finish` when idle is a no-op.
            let writes_after = card.borrow().writes.len();
            engine.finish_forward_bar4_uram_to_remote()?;
            assert_eq!(card.borrow().writes.len(), writes_after);

            // If an async span forward is left stuck in-flight, `write_bar4_fenced` refuses buffer
            // reuse until `abort_and_drain_remote_bridge` drains the bridge, and `Drop` aborts if
            // still stuck.
            card.borrow_mut().busy_after_start = Busy::Stuck;
            engine.start_forward_bar4_uram_span_to_remote(0, 0, 64)?;
            assert!(refuses_bar4_reuse(&mut engine, 0));
            let aborts = card.borrow().aborts();
            drop(engine);
            assert_eq!(card.borrow().aborts(), aborts + 1);
            Ok(())
        }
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
    pub const fn has_remote_peer(&self) -> bool {
        match self.0 {}
    }

    #[must_use]
    pub const fn card_count(&self) -> usize {
        match self.0 {}
    }

    #[must_use]
    pub fn qsfp_link_status(&self) -> Option<(u32, u32)> {
        match self.0 {}
    }

    #[must_use]
    pub const fn queue_depth(&self) -> usize {
        match self.0 {}
    }

    #[must_use]
    pub const fn remote_queue_depth(&self) -> Option<usize> {
        match self.0 {}
    }

    #[must_use]
    pub const fn job_columns(&self) -> usize {
        match self.0 {}
    }

    #[must_use]
    pub const fn remote_job_columns(&self) -> Option<usize> {
        match self.0 {}
    }

    #[must_use]
    pub const fn ddr4_used_bytes(&self) -> u64 {
        match self.0 {}
    }

    #[must_use]
    pub const fn remote_ddr4_used_bytes(&self) -> u64 {
        match self.0 {}
    }

    #[must_use]
    pub const fn total_pool_ddr4_used_bytes(&self) -> u64 {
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

    pub fn increment_remote_ddr4_expert_hits(&mut self, _hits: u64) {
        match self.0 {}
    }

    pub fn increment_uram_p2p_experts(&mut self, _streamed: u64) {
        match self.0 {}
    }

    pub fn increment_remote_uram_p2p_experts(&mut self, _streamed: u64) {
        match self.0 {}
    }

    pub fn fence_bar4_p2p_landing(&self, _word_offset: usize) -> Result<u32, UramBarError> {
        match self.0 {}
    }

    pub fn forward_bar4_uram_to_remote(&mut self, _byte_len: usize) -> Result<(), UramBarError> {
        match self.0 {}
    }

    pub fn start_forward_bar4_uram_span_to_remote(
        &mut self,
        _local_uram_offset: usize,
        _remote_uram_offset: usize,
        _byte_len: usize,
    ) -> Result<(), UramBarError> {
        match self.0 {}
    }

    pub fn finish_forward_bar4_uram_to_remote(&mut self) -> Result<(), UramBarError> {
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

    #[allow(clippy::too_many_arguments)]
    pub fn try_upload_remote_ddr4_expert(
        &mut self,
        _gate_blocks: &[Iq4XsBlock],
        _up_blocks: &[Iq4XsBlock],
        _down_blocks: &[Iq4XsBlock],
        _hidden: usize,
        _inter: usize,
    ) -> Result<Option<Ddr4ResidentExpert>, UramBarError> {
        match self.0 {}
    }

    pub fn try_upload_ddr4_slice(
        &mut self,
        _blocks: &[Iq4XsBlock],
        _nb: usize,
        _rows: usize,
    ) -> Result<Option<EngineWeightSlice>, UramBarError> {
        match self.0 {}
    }

    pub fn try_upload_remote_ddr4_slice(
        &mut self,
        _blocks: &[Iq4XsBlock],
        _nb: usize,
        _rows: usize,
    ) -> Result<Option<EngineWeightSlice>, UramBarError> {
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

    pub fn try_upload_remote_prepacked_ddr4_expert(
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

    pub fn execute_slices(
        &mut self,
        _slices: &[EngineWeightSlice],
        _act_blocks: &[Q8KBlock],
        _nb: usize,
        _columns: usize,
        _per_job_act: bool,
        _results_out: &mut [f32],
    ) -> Result<(), UramBarError> {
        match self.0 {}
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_dual_k1_slices(
        &mut self,
        _local_slices: &[EngineWeightSlice],
        _local_act_blocks: &[Q8KBlock],
        _remote_slices: &[EngineWeightSlice],
        _remote_act_blocks: &[Q8KBlock],
        _nb: usize,
        _per_job_act: bool,
        _local_results_out: &mut [f32],
        _remote_results_out: &mut [f32],
    ) -> Result<(), UramBarError> {
        match self.0 {}
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_dual_slices(
        &mut self,
        _local_slices: &[EngineWeightSlice],
        _local_act_blocks: &[Q8KBlock],
        _local_columns: usize,
        _remote_slices: &[EngineWeightSlice],
        _remote_act_blocks: &[Q8KBlock],
        _remote_columns: usize,
        _nb: usize,
        _per_job_act: bool,
        _local_results_out: &mut [f32],
        _remote_results_out: &mut [f32],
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
    fn uram_slice_fits_three_544kib_expert_matrices_per_card() -> Result<(), UramBarError> {
        let gate = EngineWeightSlice::in_uram(0x00_0000, 512, 8)?;
        let up = EngineWeightSlice::in_uram(0x08_8000, 512, 8)?;
        let down = EngineWeightSlice::in_uram(0x11_0000, 2048, 2)?;
        assert_eq!(gate.card(), FpgaCardId::Local);
        assert_eq!(gate.axi_base(), 0x8000_0000);
        assert_eq!(up.axi_base(), 0x8008_8000);
        assert_eq!(down.axi_base(), 0x8011_0000);
        assert_eq!(down.byte_len(), 557_056);

        let rgate = EngineWeightSlice::in_remote_uram(0x00_0000, 512, 8)?;
        assert_eq!(rgate.card(), FpgaCardId::RemotePeer);
        assert_eq!(rgate.axi_base(), 0x8000_0000);

        // Overflowing into the staging region at 0x19_8000 is rejected on both cards.
        assert!(EngineWeightSlice::in_uram(0x11_1000, 2048, 2).is_err());
        assert!(EngineWeightSlice::in_remote_uram(0x11_1000, 2048, 2).is_err());
        Ok(())
    }

    #[test]
    fn dual_card_stage_encoder_enforces_card_firewall_and_partition_bounds()
    -> Result<(), Box<dyn std::error::Error>> {
        // Dual-card BAR4 partition invariants: zero overlap between stream, local/remote stage,
        // and local/remote result arenas.
        assert_eq!(
            URAM_STAGE_BAR4_OFFSET + URAM_DUAL_STAGE_HALF_BYTES,
            URAM_REMOTE_STAGE_BAR4_OFFSET
        );
        assert_eq!(
            URAM_REMOTE_STAGE_BAR4_OFFSET + URAM_DUAL_STAGE_HALF_BYTES,
            URAM_RES_BAR4_OFFSET
        );
        assert_eq!(
            URAM_RES_BAR4_OFFSET + URAM_DUAL_RES_HALF_BYTES,
            URAM_REMOTE_RES_BAR4_OFFSET
        );
        assert_eq!(
            URAM_REMOTE_RES_BAR4_OFFSET + URAM_DUAL_RES_HALF_BYTES,
            URAM_TOTAL_BYTES
        );
        assert!(URAM_REMOTE_STAGE_BAR4_OFFSET.is_multiple_of(RES_ALIGN));
        assert!(URAM_REMOTE_RES_BAR4_OFFSET.is_multiple_of(RES_ALIGN));

        let loc_gate = EngineWeightSlice::in_uram(0x00_0000, 512, 8)?;
        let loc_up = EngineWeightSlice::in_uram(0x08_8000, 512, 8)?;
        let rem_gate = EngineWeightSlice::in_remote_uram(0x00_0000, 512, 8)?;
        let rem_up = EngineWeightSlice::in_remote_uram(0x08_8000, 512, 8)?;

        let zero_q8 = Q8KBlock::from_parts(0.25, [1; 256])?;
        let acts = vec![zero_q8; 8];
        let mut loc_stage = vec![0u8; URAM_DUAL_STAGE_HALF_BYTES];
        let mut rem_stage = vec![0u8; URAM_DUAL_STAGE_HALF_BYTES];

        let stage_axi = URAM_AXI_BASE + URAM_STAGE_BAR4_OFFSET as u32;
        let res_axi = URAM_AXI_BASE + URAM_RES_BAR4_OFFSET as u32;

        let loc_plan = encode_k1_stage_buffer(
            FpgaCardId::Local,
            &[loc_gate, loc_up],
            &acts,
            8,
            false,
            512,
            10,
            stage_axi,
            URAM_DUAL_STAGE_HALF_BYTES,
            res_axi,
            URAM_DUAL_RES_HALF_BYTES,
            1024,
            &mut loc_stage,
        )?;
        let rem_plan = encode_k1_stage_buffer(
            FpgaCardId::RemotePeer,
            &[rem_gate, rem_up],
            &acts,
            8,
            false,
            512,
            20,
            stage_axi,
            URAM_DUAL_STAGE_HALF_BYTES,
            res_axi,
            URAM_DUAL_RES_HALF_BYTES,
            1024,
            &mut rem_stage,
        )?;
        assert_eq!(loc_plan.stage_len, rem_plan.stage_len);
        assert_eq!(loc_plan.res_offsets, vec![0, 4096]);
        assert_eq!(loc_plan.res_readback_end, 4096 + 2048);

        // Passing a RemotePeer weight slice to the Local queue encoder (or vice versa) MUST fail.
        let cross_err = encode_k1_stage_buffer(
            FpgaCardId::Local,
            &[loc_gate, rem_up],
            &acts,
            8,
            false,
            512,
            10,
            stage_axi,
            URAM_DUAL_STAGE_HALF_BYTES,
            res_axi,
            URAM_DUAL_RES_HALF_BYTES,
            1024,
            &mut loc_stage,
        );
        assert!(matches!(
            cross_err,
            Err(UramBarError::InvalidBatchGeometry(_))
        ));

        // Multi-column (`K = 1..=4`) encoding fits inside the 80 KiB dual-card stage halves and
        // 128 KiB dual-card result halves for both 2-slice `gate+up` (`512` rows each) and
        // 1-slice `down` (`2048` rows), and rejects `columns == 0` or `columns > max_columns`.
        let loc_down = EngineWeightSlice::in_uram(0x11_0000, 2048, 2)?;
        let acts_4col_gu = vec![zero_q8; 4 * 8];
        let acts_4col_dn = vec![zero_q8; 4 * 2];
        for k_cols in 1..=4 {
            let gu_plan = encode_stage_buffer(
                FpgaCardId::Local,
                &[loc_gate, loc_up],
                &acts_4col_gu[..k_cols * 8],
                8,
                k_cols,
                4,
                false,
                512,
                30,
                stage_axi,
                URAM_DUAL_STAGE_HALF_BYTES,
                res_axi,
                URAM_DUAL_RES_HALF_BYTES,
                2 * 512 * k_cols,
                &mut loc_stage,
            )?;
            assert_eq!(gu_plan.columns, k_cols);
            assert_eq!(gu_plan.total_out_floats, 1024 * k_cols);

            let dn_plan = encode_stage_buffer(
                FpgaCardId::Local,
                &[loc_down],
                &acts_4col_dn[..k_cols * 2],
                2,
                k_cols,
                4,
                false,
                512,
                40,
                stage_axi,
                URAM_DUAL_STAGE_HALF_BYTES,
                res_axi,
                URAM_DUAL_RES_HALF_BYTES,
                2048 * k_cols,
                &mut loc_stage,
            )?;
            assert_eq!(dn_plan.columns, k_cols);
            assert_eq!(dn_plan.total_out_floats, 2048 * k_cols);
        }
        assert!(
            encode_stage_buffer(
                FpgaCardId::Local,
                &[loc_gate],
                &acts_4col_gu,
                8,
                0,
                4,
                false,
                512,
                30,
                stage_axi,
                URAM_DUAL_STAGE_HALF_BYTES,
                res_axi,
                URAM_DUAL_RES_HALF_BYTES,
                0,
                &mut loc_stage,
            )
            .is_err()
        );
        assert!(
            encode_stage_buffer(
                FpgaCardId::Local,
                &[loc_gate],
                &[zero_q8; 5 * 8],
                8,
                5,
                4,
                false,
                512,
                30,
                stage_axi,
                URAM_DUAL_STAGE_HALF_BYTES,
                res_axi,
                URAM_DUAL_RES_HALF_BYTES,
                512 * 5,
                &mut loc_stage,
            )
            .is_err()
        );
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
