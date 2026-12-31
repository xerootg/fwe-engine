//! Page size and page-granular memory: the one place the crate asks the kernel how large a
//! page is, and the one place it maps anonymous memory.

use std::fmt;
use std::io;
use std::num::NonZeroUsize;
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::OnceLock;

use crate::error::Error;

/// The byte count of one memory page, as the running kernel reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PageSize(NonZeroUsize);

/// The page size of the running kernel. Every alignment the crate needs a page for comes
/// through here; it is never a constant, because a 64 KiB page kernel is a supported target.
pub fn page_size() -> Result<PageSize, Error> {
    static PAGE: OnceLock<usize> = OnceLock::new();
    if let Some(&page) = PAGE.get() {
        return Ok(PageSize(
            NonZeroUsize::new(page).ok_or(Error::BadPageSize(page))?,
        ));
    }
    // SAFETY: `sysconf` reads one system limit and has no preconditions.
    let reported = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if reported <= 0 {
        return Err(Error::Io(io::Error::last_os_error()));
    }
    let page = usize::try_from(reported).map_err(|_| Error::SizeOverflow)?;
    if !page.is_power_of_two() {
        return Err(Error::BadPageSize(page));
    }
    let _ = PAGE.set(page);
    Ok(PageSize(
        NonZeroUsize::new(page).ok_or(Error::BadPageSize(page))?,
    ))
}

impl PageSize {
    /// A page size to align a test to, checked the way the kernel's report is.
    #[cfg(test)]
    pub(crate) fn from_bytes(page: usize) -> Result<Self, Error> {
        if !page.is_power_of_two() {
            return Err(Error::BadPageSize(page));
        }
        Ok(Self(
            NonZeroUsize::new(page).ok_or(Error::BadPageSize(page))?,
        ))
    }

    /// Bytes in one page.
    #[must_use]
    pub const fn bytes(self) -> usize {
        self.0.get()
    }
}

/// Anonymous memory that starts on an `alignment` boundary, is zero when new and has its pages
/// resident, so no page fault waits for its first use.
pub struct AlignedBytes {
    ptr: NonNull<u8>,
    len: usize,
    /// The whole mapping: it starts at `ptr` and is a multiple of the page size long.
    map_len: usize,
    alignment: usize,
}

impl fmt::Debug for AlignedBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedBytes")
            .field("len", &self.len)
            .field("alignment", &self.alignment)
            .finish_non_exhaustive()
    }
}

impl AlignedBytes {
    /// `len` zero bytes, the first at a multiple of `alignment`. `alignment` must be a power of
    /// two; below the page size the page size is used. The pages are populated before this
    /// returns, so an allocation that cannot be resident fails here.
    pub fn zeroed(len: usize, alignment: usize) -> Result<Self, Error> {
        if !alignment.is_power_of_two() {
            return Err(Error::BadAlignment { alignment });
        }
        let page = page_size()?.bytes();
        let alignment = alignment.max(page);
        if len == 0 {
            return Ok(Self {
                ptr: NonNull::dangling(),
                len,
                map_len: 0,
                alignment,
            });
        }
        let map_len = len
            .checked_next_multiple_of(page)
            .ok_or(Error::SizeOverflow)?;
        let (ptr, map_len) = map_anonymous(map_len, alignment, page)?;
        let memory = Self {
            ptr,
            len,
            map_len,
            alignment,
        };
        populate(&memory, page)?;
        Ok(memory)
    }

    /// Keeps the pages out of swap. Fails here, at the memory, when the system will not lock
    /// them; the caller never checks for that itself.
    pub(crate) fn lock(&mut self) -> Result<(), Error> {
        if self.map_len == 0 {
            return Ok(());
        }
        // SAFETY: the range is this allocation's whole mapping.
        if unsafe { libc::mlock(self.ptr.as_ptr().cast(), self.map_len) } != 0 {
            return Err(Error::MemoryLock(io::Error::last_os_error()));
        }
        Ok(())
    }

    /// Base raw pointer to the anonymous mapping.
    #[must_use]
    pub(crate) const fn raw_ptr(&self) -> NonNull<u8> {
        self.ptr
    }

    /// Logical byte length of the allocation.
    #[must_use]
    pub(crate) const fn byte_len(&self) -> usize {
        self.len
    }
}

/// Maps `map_len` bytes (a multiple of `page`) at an address that is a multiple of `alignment`.
/// Up to the page size the mapping is aligned by itself; beyond it the mapping over-reserves
/// and the edges are released.
fn map_anonymous(
    map_len: usize,
    alignment: usize,
    page: usize,
) -> Result<(NonNull<u8>, usize), Error> {
    let reserve = if alignment > page {
        map_len.checked_add(alignment).ok_or(Error::SizeOverflow)?
    } else {
        map_len
    };
    // SAFETY: a null address with these flags only reserves private anonymous memory, of a
    // non-zero length.
    let raw = unsafe {
        libc::mmap(
            ptr::null_mut(),
            reserve,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if raw == libc::MAP_FAILED {
        return Err(Error::Io(io::Error::last_os_error()));
    }
    let non_null = || Error::Io(io::Error::other("mmap returned a null address"));
    let raw = NonNull::new(raw.cast::<u8>()).ok_or_else(non_null)?;
    if alignment <= page {
        return Ok((raw, map_len));
    }
    let start = raw.as_ptr().addr();
    let aligned = start
        .checked_next_multiple_of(alignment)
        .ok_or(Error::SizeOverflow)?;
    let head = aligned - start;
    let tail = reserve - head - map_len;
    let aligned = NonZeroUsize::new(aligned)
        .ok_or_else(|| Error::Io(io::Error::other("mmap returned address zero")))?;
    let aligned = raw.with_addr(aligned);
    // SAFETY: the head and the tail lie inside the mapping made above and are released unread.
    let released = unsafe {
        (head == 0 || libc::munmap(raw.as_ptr().cast(), head) == 0)
            && (tail == 0 || libc::munmap(aligned.as_ptr().add(map_len).cast(), tail) == 0)
    };
    if !released {
        let err = Error::Io(io::Error::last_os_error());
        // SAFETY: releasing the whole reservation that is still mapped.
        unsafe { libc::munmap(raw.as_ptr().cast(), reserve) };
        return Err(err);
    }
    Ok((aligned, map_len))
}

/// Makes every page of the mapping resident and writable, zero.
fn populate(memory: &AlignedBytes, page: usize) -> Result<(), Error> {
    if memory.map_len == 0 {
        return Ok(());
    }
    // SAFETY: the range is the whole of a private anonymous mapping just made, page-aligned and
    // a multiple of the page size long.
    if unsafe {
        libc::madvise(
            memory.ptr.as_ptr().cast(),
            memory.map_len,
            libc::MADV_POPULATE_WRITE,
        )
    } == 0
    {
        return Ok(());
    }
    let err = io::Error::last_os_error();
    if err.kind() != io::ErrorKind::InvalidInput {
        return Err(Error::Populate(err));
    }
    // A kernel without the advice: write every page once.
    for offset in (0..memory.map_len).step_by(page) {
        // SAFETY: each address is inside the mapping.
        unsafe { memory.ptr.as_ptr().add(offset).write_volatile(0) };
    }
    Ok(())
}

impl Drop for AlignedBytes {
    fn drop(&mut self) {
        if self.map_len != 0 {
            // SAFETY: the range is the mapping this allocation made, released once here.
            unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.map_len) };
        }
    }
}

// SAFETY: the memory is owned by this value alone and carries no references.
unsafe impl Send for AlignedBytes {}
// SAFETY: access to the bytes goes through the shared and mutable slice traits, which borrow
// the value the usual way.
unsafe impl Sync for AlignedBytes {}

impl std::ops::Deref for AlignedBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: `len` bytes from `ptr` are inside the mapping (or nothing, for no bytes), and
        // a shared borrow of this value is the only way here.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl std::ops::DerefMut for AlignedBytes {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above, under the one mutable borrow.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Error>;

    #[test]
    fn a_lock_the_system_will_not_give_fails_at_the_allocation() -> TestResult {
        // SAFETY: `getrlimit` only writes the structure.
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut limit) } != 0 {
            return Err(Error::Io(io::Error::last_os_error()));
        }
        // One byte more than this process may lock. Unbounded, or more than a GiB: nothing to
        // ask for that is refused.
        let Some(cap) = limit.rlim_cur.checked_sub(1).filter(|&cap| cap <= 1 << 30) else {
            return Ok(());
        };
        let page = page_size()?;
        let asked = usize::try_from(cap)? + page.bytes();
        // Resident already: the refusal is the lock's and not the memory's.
        let mut memory = AlignedBytes::zeroed(asked, page.bytes())?;
        let refused = memory.lock();
        assert!(
            matches!(
                &refused,
                Err(Error::MemoryLock(err)) if matches!(
                    err.kind(),
                    io::ErrorKind::OutOfMemory | io::ErrorKind::PermissionDenied
                )
            ),
            "{refused:?}"
        );
        // A lock inside the limit is given.
        let mut small = AlignedBytes::zeroed(page.bytes(), page.bytes())?;
        small.lock()?;
        Ok(())
    }
}
