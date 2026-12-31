//! The store file: opened read-only, read a whole record at a time.

use std::fs::{File, OpenOptions};
use std::io::{self, ErrorKind};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;

use fwe_formats::expert_store::{STORE_ALIGN, StoreError, StoreLayout, store_file_capacity};

use crate::aligned::{AlignedBytes, PageSize, page_size};
use crate::error::Error;

/// How a [`StoreFile`]'s reads reach the storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoMode {
    /// Through the page cache.
    Buffered,
    /// Past the page cache (`O_DIRECT`): a record goes from the storage to its destination
    /// without a copy through the page cache, and the latency paid is the storage's. The
    /// destination has to start on a page boundary, and the system has to serve the file's
    /// records this way, which [`StoreFile::open`] finds out before it returns.
    Direct,
}

impl IoMode {
    /// Whether `dst` can receive a record read in this mode: a direct read needs a destination
    /// that starts on a page boundary.
    pub(crate) fn check_destination(self, dst: &[u8], page: PageSize) -> Result<(), Error> {
        let address = dst.as_ptr().addr();
        if self == Self::Direct && !address.is_multiple_of(page.bytes()) {
            return Err(Error::UnalignedDestination {
                address,
                page: page.bytes(),
            });
        }
        Ok(())
    }
}

/// Tells the kernel that the pages of `[offset, offset + len)` of an open store file, which a
/// read brought into the page cache, are not needed again (`posix_fadvise(POSIX_FADV_DONTNEED)`),
/// so a check that read a few records leaves them out of the cache. The hint is advisory and
/// never fails the caller; nothing happens for an empty range.
pub fn release_pages(file: &File, offset: u64, len: u64) -> Result<(), Error> {
    use std::os::fd::AsRawFd;

    let offset = libc::off_t::try_from(offset).map_err(|_| Error::SizeOverflow)?;
    let len = libc::off_t::try_from(len).map_err(|_| Error::SizeOverflow)?;
    if len == 0 {
        return Ok(());
    }
    // SAFETY: `posix_fadvise` only reads its scalar arguments; the descriptor belongs to the
    // open `File` borrowed for the duration of the call. The return value is deliberately
    // ignored: the hint must never fail the check that precedes it.
    unsafe {
        libc::posix_fadvise(file.as_raw_fd(), offset, len, libc::POSIX_FADV_DONTNEED);
    }
    Ok(())
}

/// An open, validated K3XS v1 store file, read a whole record at a time.
///
/// A short read, an I/O error or a record past the end of the file is an error; nothing partial
/// is ever returned as a record.
#[derive(Debug)]
pub struct StoreFile {
    file: File,
    layout: StoreLayout,
    page: PageSize,
    mode: IoMode,
}

impl StoreFile {
    /// Opens the store at `path` read-only and validates its header and index against the
    /// file's length.
    ///
    /// With [`IoMode::Direct`] the file is opened with `O_DIRECT`, and one record of every record
    /// size the store holds is read to prove the system serves them this way. The kernel's
    /// refusals ([`DIRECT_REFUSALS`]) at the open, at a read of the head or at that probe read
    /// are [`Error::DirectIoRefused`]; any other error, a failing disk's included, is the error
    /// it is. Whether to open again through the page cache is the caller's decision and never
    /// made here.
    pub fn open(path: &Path, mode: IoMode) -> Result<Self, Error> {
        Self::open_on_pages(path, mode, page_size()?)
    }

    fn open_on_pages(path: &Path, mode: IoMode, page: PageSize) -> Result<Self, Error> {
        let mut options = OpenOptions::new();
        options.read(true);
        if mode == IoMode::Direct {
            options.custom_flags(libc::O_DIRECT);
        }
        let file = match options.open(path) {
            Ok(file) => file,
            // A system without direct I/O for this file refuses the open itself.
            Err(err) if mode == IoMode::Direct && is_direct_refusal(&err) => {
                // A directory is refused the same way: say what it is.
                return Err(match std::fs::metadata(path) {
                    Ok(what) if what.is_dir() => Error::Io(ErrorKind::IsADirectory.into()),
                    _ => Error::DirectIoRefused {
                        record_bytes: None,
                        source: err,
                    },
                });
            }
            Err(err) => return Err(Error::Io(err)),
        };
        let layout = head_layout(&file, page, mode)?;
        let store = Self {
            file,
            layout,
            page,
            mode,
        };
        if mode == IoMode::Direct {
            store.probe()?;
        }
        Ok(store)
    }

    /// The store's validated layout.
    #[must_use]
    pub fn layout(&self) -> &StoreLayout {
        &self.layout
    }

    /// How the file's reads reach the storage.
    #[must_use]
    pub const fn mode(&self) -> IoMode {
        self.mode
    }

    /// Checks whether the open descriptor's current byte capacity still matches the validated
    /// layout (exact byte equality for a regular file, or partition capacity at least
    /// `layout().total_bytes()` for a raw block device).
    pub fn capacity_still_matches(&self) -> Result<bool, Error> {
        let (capacity_bytes, is_block_device) = store_file_capacity(&self.file)?;
        Ok(self
            .layout
            .capacity_matches(capacity_bytes, is_block_device))
    }

    /// Reads expert `expert`'s whole record (payload and padding) of MoE layer `layer` into
    /// `dst`, which must be exactly the record's size, and with direct I/O must start on a page
    /// boundary. The store has to hold the record, and the file has to hold all of it.
    pub fn read_record(&self, layer: u32, expert: u32, dst: &mut [u8]) -> Result<(), Error> {
        let record = self.layout.record(layer, expert)?;
        if u64::try_from(dst.len())? != record.bytes() {
            return Err(Error::Store(StoreError::BadRequest { layer, expert }));
        }
        self.mode.check_destination(dst, self.page)?;
        read_whole(&self.file, dst, record.offset())
    }

    /// Reads one record of every record size the store holds, into page-aligned memory: what
    /// every later direct read asks of the system.
    fn probe(&self) -> Result<(), Error> {
        let mut probed: Vec<u64> = Vec::new();
        for layer in self.layout.layers() {
            let record = self.layout.record(layer.layer(), 0)?;
            if probed.contains(&record.bytes()) {
                continue;
            }
            let mut dst =
                AlignedBytes::zeroed(usize::try_from(record.bytes())?, self.page.bytes())?;
            if let Err(err) = read_whole(&self.file, &mut dst, record.offset()) {
                return Err(match refusal(Some(record.bytes()), err) {
                    refused @ Error::DirectIoRefused { .. } => refused,
                    other => Error::Read {
                        layer: layer.layer(),
                        expert: 0,
                        source: Box::new(other),
                    },
                });
            }
            probed.push(record.bytes());
        }
        Ok(())
    }
}

/// The store's validated layout, from the head of `file`.
///
/// A direct descriptor reads whole 4 KiB units into page-aligned memory and nothing else, so
/// the head goes block by block: the first block holds the header, which says how long the head
/// is, and the head is a whole number of blocks.
fn head_layout(file: &File, page: PageSize, mode: IoMode) -> Result<StoreLayout, Error> {
    if mode == IoMode::Buffered {
        return Ok(StoreLayout::read_from(file)?);
    }
    let (file_len, is_block) = store_file_capacity(file)?;
    let block = usize::try_from(STORE_ALIGN)?;
    let mut first = AlignedBytes::zeroed(block, page.bytes())?;
    read_whole(file, &mut first, 0).map_err(|err| refusal(None, err))?;
    let head_len = StoreLayout::head_len(&first)?;
    let mut head = AlignedBytes::zeroed(head_len, page.bytes())?;
    read_whole(file, &mut head, 0).map_err(|err| refusal(None, err))?;
    Ok(StoreLayout::from_head_for_capacity(
        &head, file_len, is_block,
    )?)
}

/// The kernel's refusals of direct I/O: `O_DIRECT` not offered (`EOPNOTSUPP`, `ENOTTY` on
/// some filesystems) or not allowed (`EPERM`), or a read that is not whole blocks or not
/// block-aligned (`EINVAL`). Nothing else is a refusal: a failing disk's `EIO` is an error of
/// the disk, and a caller that would fall back to the page cache on a refusal must not do so
/// on it.
pub const DIRECT_REFUSALS: [libc::c_int; 4] =
    [libc::EINVAL, libc::EOPNOTSUPP, libc::ENOTTY, libc::EPERM];

fn is_direct_refusal(err: &io::Error) -> bool {
    err.raw_os_error()
        .is_some_and(|errno| DIRECT_REFUSALS.contains(&errno))
}

/// An error of a file open for direct I/O, with a refusal named as one. The system can serve
/// the open and still refuse a read; a caller that falls back to the page cache has to see
/// that as [`Error::DirectIoRefused`] and not as an error of the file. `record_bytes` names
/// the record that was being read, if one was. Every other outcome is returned as it is.
fn refusal(record_bytes: Option<u64>, err: Error) -> Error {
    match err {
        Error::Io(io) if is_direct_refusal(&io) => Error::DirectIoRefused {
            record_bytes,
            source: io,
        },
        other => other,
    }
}

/// Reads `dst.len()` bytes of `file` at `offset`, whole. A read that stops early, at the end of
/// the file or anywhere else, is [`Error::ShortRead`]; it never passes for a record.
fn read_whole(file: &File, dst: &mut [u8], offset: u64) -> Result<(), Error> {
    let mut got = 0usize;
    while got < dst.len() {
        let at = offset
            .checked_add(u64::try_from(got)?)
            .ok_or(Error::SizeOverflow)?;
        match file.read_at(&mut dst[got..], at) {
            Ok(0) => {
                return Err(Error::ShortRead {
                    expected: dst.len(),
                    got,
                });
            }
            Ok(n) => got += n,
            Err(err) if err.kind() == ErrorKind::Interrupted => {}
            Err(err) => return Err(Error::Io(err)),
        }
    }
    Ok(())
}

/// Where a bank's records come from. The store file is one; anything that can fail on demand
/// is another, so a read that fails is tested without waiting for a storage to fail.
pub trait RecordSource: Send + Sync {
    /// Reads expert `expert`'s whole record of MoE layer `layer` into `dst`, filling all of it.
    fn read_record(&self, layer: u32, expert: u32, dst: &mut [u8]) -> Result<(), Error>;
}

impl RecordSource for StoreFile {
    fn read_record(&self, layer: u32, expert: u32, dst: &mut [u8]) -> Result<(), Error> {
        StoreFile::read_record(self, layer, expert, dst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_formats::model_bundle::MODEL_BUNDLE_ALIGNMENT;

    type TestResult = Result<(), Error>;

    #[test]
    fn kernel_refusals_are_named_and_a_failing_disk_is_not() -> TestResult {
        // The list is written out here, so that a shortened `DIRECT_REFUSALS` cannot pass.
        for errno in [libc::EINVAL, libc::EOPNOTSUPP, libc::ENOTTY, libc::EPERM] {
            let refused = refusal(None, Error::Io(io::Error::from_raw_os_error(errno)));
            assert!(
                matches!(
                    refused,
                    Error::DirectIoRefused {
                        record_bytes: None,
                        ..
                    }
                ),
                "errno {errno}"
            );
            let refused = refusal(Some(8192), Error::Io(io::Error::from_raw_os_error(errno)));
            assert!(
                matches!(
                    refused,
                    Error::DirectIoRefused {
                        record_bytes: Some(8192),
                        ..
                    }
                ),
                "errno {errno}"
            );
        }
        // A failing disk is not a refusal, at the head or on a record: a caller must not
        // fall back to it.
        let broken = Error::Io(io::Error::from_raw_os_error(libc::EIO));
        assert!(matches!(
            &broken,
            Error::Io(err) if err.raw_os_error() == Some(libc::EIO)
        ));
        assert!(matches!(
            refusal(None, broken),
            Error::Io(ref err) if err.raw_os_error() == Some(libc::EIO)
        ));
        let broken = Error::Io(io::Error::from_raw_os_error(libc::EIO));
        assert!(matches!(
            refusal(Some(8192), broken),
            Error::Io(ref err) if err.raw_os_error() == Some(libc::EIO)
        ));
        // Nor is anything else that is not one of the four.
        let short = refusal(
            None,
            Error::ShortRead {
                expected: 4096,
                got: 0,
            },
        );
        assert!(
            matches!(
                short,
                Error::ShortRead {
                    expected: 4096,
                    got: 0
                }
            ),
            "{short:?}"
        );
        let other = refusal(None, Error::Io(ErrorKind::Other.into()));
        assert!(
            matches!(&other, Error::Io(err) if err.kind() == ErrorKind::Other),
            "{other:?}"
        );
        Ok(())
    }

    #[test]
    fn a_direct_destination_has_to_start_on_a_page() -> TestResult {
        let page = PageSize::from_bytes(usize::try_from(MODEL_BUNDLE_ALIGNMENT)?)?;
        let buffer = AlignedBytes::zeroed(2 * page.bytes(), page.bytes())?;
        assert!(
            IoMode::Direct
                .check_destination(&buffer[..8192], page)
                .is_ok()
        );
        // Two 4 KiB pages that straddle a 64 KiB boundary of the buffer.
        let straddling = &buffer[61_440..61_440 + 8192];
        let checked = IoMode::Direct.check_destination(straddling, page);
        assert!(
            matches!(checked, Err(Error::UnalignedDestination { .. })),
            "{checked:?}"
        );
        if let Err(Error::UnalignedDestination {
            address,
            page: need,
        }) = checked
        {
            assert_eq!(
                (address, need),
                (buffer.as_ptr().addr() + 61_440, page.bytes())
            );
        }
        // The whole 64 KiB block it lies in, and the same bytes through the page cache, are
        // fine.
        assert!(
            IoMode::Direct
                .check_destination(&buffer[..page.bytes()], page)
                .is_ok()
        );
        assert!(IoMode::Buffered.check_destination(straddling, page).is_ok());
        Ok(())
    }
}
