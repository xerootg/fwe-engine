//! The one error type of the crate.

use std::error;
use std::fmt;
use std::io;

use fwe_core::expert_bank::{BankError, SnapshotRestoreError};
use fwe_formats::expert_store::StoreError;

/// A failure of the expert store: an operating-system call, the store file, the expert bank,
/// the region, or a read that did not land.
#[derive(Debug)]
pub enum Error {
    /// An operating-system call failed.
    Io(io::Error),
    /// The store file is not a valid K3XS v1 store, or holds no such record.
    Store(StoreError),
    /// The expert bank refused a routing or a layout.
    Bank(BankError),
    /// The kernel refuses to serve this file with direct I/O (`EINVAL`, `EOPNOTSUPP`, `ENOTTY`
    /// or `EPERM`: see `file::DIRECT_REFUSALS`), at the open, at a read of its head, or at a
    /// record. `record_bytes` is the size of the record it refused, or `None` when none was
    /// being read. A failing disk is not a refusal: that stays [`Io`](Self::Io), or
    /// [`Read`](Self::Read) on a record.
    DirectIoRefused {
        record_bytes: Option<u64>,
        source: io::Error,
    },
    /// A record read returned fewer bytes than the record holds.
    ShortRead { expected: usize, got: usize },
    /// A direct read's destination does not start on a page boundary.
    UnalignedDestination { address: usize, page: usize },
    /// An alignment is not a power of two.
    BadAlignment { alignment: usize },
    /// A region planned for one page size was asked for on a system with another.
    RegionPage { planned: usize, system: usize },
    /// A cached group's slot stride is not a multiple of the page size, so its slots would not
    /// all start on pages.
    SlotStrideOffPage { stride: u64, page: usize },
    /// The region has no such slot.
    NoSuchSlot { group: usize, slot: u32 },
    /// A routing's experts do not match the store's.
    ExpertCount { routing: u32, store: u32 },
    /// The kernel reported a page size this crate cannot align to.
    BadPageSize(usize),
    /// The region's pages could not be made resident.
    Populate(io::Error),
    /// The region's pages could not be locked.
    MemoryLock(io::Error),
    /// The lookup does not describe the bank now: a slot it names is not where the bank holds
    /// that expert any more.
    StaleLookup { layer: u32, expert: u32, slot: u32 },
    /// A read worker panicked while reading a record.
    WorkerPanicked,
    /// One record did not land; `source` says why.
    Read {
        layer: u32,
        expert: u32,
        source: Box<Error>,
    },
    /// A size does not fit this target.
    SizeOverflow,
    /// The bank refused to take a snapshot's state.
    SnapshotRestore(SnapshotRestoreError),
    /// A valve floor above every slot of a group is not a floor.
    ValveFloorOutOfRange { floor_pct: u8 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "{err}"),
            Self::Store(err) => write!(f, "{err}"),
            Self::Bank(err) => write!(f, "{err}"),
            Self::DirectIoRefused {
                record_bytes,
                source,
            } => match record_bytes {
                Some(bytes) => write!(
                    f,
                    "the system refuses to read records of {bytes} bytes of this file with direct I/O: {source}"
                ),
                None => write!(
                    f,
                    "the system refuses to serve this file with direct I/O: {source}"
                ),
            },
            Self::ShortRead { expected, got } => {
                write!(f, "a record read returned {got} of {expected} bytes")
            }
            Self::UnalignedDestination { address, page } => write!(
                f,
                "a direct read needs a destination on a {page}-byte page boundary; this one is at address {address:#x}"
            ),
            Self::BadAlignment { alignment } => {
                write!(f, "an alignment of {alignment} bytes is not a power of two")
            }
            Self::RegionPage { planned, system } => write!(
                f,
                "a region planned for {planned}-byte pages cannot be allocated on {system}-byte pages"
            ),
            Self::SlotStrideOffPage { stride, page } => write!(
                f,
                "a slot stride of {stride} bytes is not a multiple of the page size of {page} bytes"
            ),
            Self::NoSuchSlot { group, slot } => {
                write!(f, "bank region: group {group} has no slot {slot}")
            }
            Self::ExpertCount { routing, store } => write!(
                f,
                "the routing has {routing} experts per layer, the store {store}"
            ),
            Self::BadPageSize(page) => {
                write!(
                    f,
                    "the kernel's page size of {page} bytes is not a power of two"
                )
            }
            Self::Populate(err) => write!(f, "populating the region's pages failed: {err}"),
            Self::MemoryLock(err) => write!(f, "locking the region's pages failed: {err}"),
            Self::StaleLookup {
                layer,
                expert,
                slot,
            } => write!(
                f,
                "the lookup puts layer {layer} expert {expert} in slot {slot}, where the bank no longer holds it"
            ),
            Self::WorkerPanicked => f.write_str("a read worker panicked"),
            Self::Read {
                layer,
                expert,
                source,
            } => write!(f, "layer {layer} expert {expert}: {source}"),
            Self::SizeOverflow => f.write_str("expert store size overflow"),
            Self::SnapshotRestore(err) => write!(f, "the bank refused the snapshot: {err}"),
            Self::ValveFloorOutOfRange { floor_pct } => write!(
                f,
                "the valve floor of {floor_pct} percent of a group's slots is out of range"
            ),
        }
    }
}

impl error::Error for Error {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Io(err) | Self::Populate(err) | Self::MemoryLock(err) => Some(err),
            Self::DirectIoRefused { source, .. } => Some(source),
            Self::Store(err) => Some(err),
            Self::Bank(err) => Some(err),
            Self::SnapshotRestore(err) => Some(err),
            Self::Read { source, .. } => Some(source.as_ref()),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<StoreError> for Error {
    fn from(err: StoreError) -> Self {
        match err {
            // One transparent wrapper for every operating-system failure, wherever it comes from.
            StoreError::Io(err) => Self::Io(err),
            other => Self::Store(other),
        }
    }
}

impl From<std::num::TryFromIntError> for Error {
    fn from(_: std::num::TryFromIntError) -> Self {
        Self::SizeOverflow
    }
}

impl From<BankError> for Error {
    fn from(err: BankError) -> Self {
        Self::Bank(err)
    }
}

impl From<SnapshotRestoreError> for Error {
    fn from(err: SnapshotRestoreError) -> Self {
        Self::SnapshotRestore(err)
    }
}
