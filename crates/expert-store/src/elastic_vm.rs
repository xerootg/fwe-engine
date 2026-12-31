//! Operating-system virtual-memory elastic storage: page-granular `PROT_NONE` reservations
//! committed to physical pages on demand and released on shrink, plus the host-memory
//! probes an admission policy needs (`/proc/meminfo` availability and the process's own
//! resident set).
//!
//! The slices here implement [`fwe_core::elastic::ElasticSlice`], so a cache can swap its
//! backing between the eager heap allocator, the portable [`fwe_core::elastic::ElasticHeapAllocator`],
//! and this virtual allocator without touching its element indices. The page size comes
//! from [`crate::page_size`] — the one place in the workspace that asks the kernel.

use std::io::Read;
use std::ptr::{self, NonNull};

use fwe_core::elastic::{ElasticAllocError, ElasticSlice};
use fwe_core::rope::MropePosition;

use crate::aligned::page_size;

/// The slice [`VirtualElasticAllocator`] hands out on Unix: `capacity` elements of
/// address space reserved as one anonymous mapping with no access rights, so a large
/// reservation costs no resident memory. [`ElasticSlice::commit_to`] makes pages
/// readable/writable (and faults them in), [`ElasticSlice::shrink_to`] drops their
/// contents (`MADV_DONTNEED`) and takes the rights back.
///
/// The base address never moves and every element index below `capacity` is stable for
/// the slice's lifetime. Pages the kernel has not committed read as zero once committed
/// (anonymous memory), which is exactly `T::default()` for every element type this
/// workspace stores (`u8`, `u16`, `f32`, `bool`, and the `#[repr(C)]` all-zero
/// `MropePosition::text(0)`).
#[cfg(unix)]
pub struct VirtualElasticSlice<T: Copy + Default + 'static> {
    /// The reservation's base. Never moves; null (dangling) only when `map_len == 0`.
    ptr: NonNull<T>,
    /// Logical element ceiling (`map_len / size_of::<T>()` after page rounding may exceed
    /// this by at most one page's worth of elements).
    capacity: usize,
    /// Whole mapping length in bytes: `capacity * size_of::<T>()` rounded up to pages.
    map_len: usize,
    page: usize,
    /// Bytes currently readable/writable, a page multiple.
    committed_page_bytes: usize,
    /// Logical committed element count (`<= capacity`), what `as_slice` reports.
    committed_len: usize,
}

#[cfg(unix)]
impl<T: Copy + Default + 'static> core::fmt::Debug for VirtualElasticSlice<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("VirtualElasticSlice")
            .field("capacity", &self.capacity)
            .field("committed_len", &self.committed_len)
            .field("committed_page_bytes", &self.committed_page_bytes)
            .field("map_len", &self.map_len)
            .finish_non_exhaustive()
    }
}

#[cfg(unix)]
impl<T: Copy + Default + 'static> VirtualElasticSlice<T> {
    /// Reserves `capacity` elements of anonymous address space without committing any
    /// page (unless `initial_committed > 0`), then commits `initial_committed`.
    fn reserve(capacity: usize, initial_committed: usize) -> Result<Self, ElasticAllocError> {
        let page = page_size()
            .map_err(|err| ElasticAllocError::CommitFailed(err.to_string()))?
            .bytes();
        if initial_committed > capacity {
            return Err(ElasticAllocError::OutOfRange {
                target: initial_committed,
                capacity,
            });
        }
        let elem = core::mem::size_of::<T>();
        let byte_cap = capacity
            .checked_mul(elem)
            .ok_or(ElasticAllocError::CapacityOverflow)?;
        let map_len = Self::checked_next_multiple(byte_cap, page)?;
        let (ptr, map_len) = if map_len == 0 {
            (NonNull::dangling(), 0)
        } else {
            Self::map_prot_none(map_len, page)?
        };
        let mut slice = Self {
            ptr,
            capacity,
            map_len,
            page,
            committed_page_bytes: 0,
            committed_len: 0,
        };
        if initial_committed > 0 {
            slice.commit_to(initial_committed)?;
        }
        Ok(slice)
    }

    /// Maps `map_len` bytes (a page multiple) with no access rights at a page-aligned
    /// address (the page size exceeds every stored element type's alignment).
    fn map_prot_none(
        map_len: usize,
        page: usize,
    ) -> Result<(NonNull<T>, usize), ElasticAllocError> {
        debug_assert!(core::mem::align_of::<T>() <= page);
        #[cfg(target_os = "linux")]
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
        #[cfg(not(target_os = "linux"))]
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
        // SAFETY: a null address with these flags only reserves private anonymous memory,
        // of the non-zero page-multiple length `map_len`.
        let raw = unsafe { libc::mmap(ptr::null_mut(), map_len, libc::PROT_NONE, flags, -1, 0) };
        if raw == libc::MAP_FAILED {
            return Err(ElasticAllocError::CommitFailed(
                std::io::Error::last_os_error().to_string(),
            ));
        }
        let Some(non_null) = NonNull::new(raw.cast::<T>()) else {
            return Err(ElasticAllocError::CommitFailed(
                "mmap returned a null address".to_owned(),
            ));
        };
        Ok((non_null, map_len))
    }

    fn checked_next_multiple(value: usize, multiple: usize) -> Result<usize, ElasticAllocError> {
        value
            .checked_next_multiple_of(multiple)
            .ok_or(ElasticAllocError::CapacityOverflow)
    }

    /// Zeroes `tail_bytes` starting at `from_bytes` inside the committed pages, so a
    /// re-commit observes clean zeroes in the sub-page span a shrink gave up (released
    /// whole pages come back from the kernel as zero).
    ///
    /// # Safety
    /// `from_bytes + tail_bytes` must lie inside the currently committed
    /// (readable/writable) pages.
    unsafe fn zero_tail(&mut self, from_bytes: usize, tail_bytes: usize) {
        // SAFETY: the caller guarantees the range is inside committed writable pages that
        // this value exclusively owns, and `T`'s zero pattern is a valid `T`.
        unsafe {
            ptr::write_bytes(
                self.ptr.cast::<u8>().as_ptr().add(from_bytes),
                0,
                tail_bytes,
            )
        };
    }
}

// SAFETY: the mapping is owned by this value alone and carries no references; access goes
// through the shared and mutable slice traits, which borrow the value the usual way.
#[cfg(unix)]
unsafe impl<T: Copy + Default + 'static> Send for VirtualElasticSlice<T> {}
// SAFETY: as for `Send`: the raw range is only ever reached through a borrow of the value.
#[cfg(unix)]
unsafe impl<T: Copy + Default + 'static> Sync for VirtualElasticSlice<T> {}

#[cfg(unix)]
impl<T: Copy + Default + 'static> ElasticSlice<T> for VirtualElasticSlice<T> {
    fn capacity(&self) -> usize {
        self.capacity
    }

    fn committed_len(&self) -> usize {
        self.committed_len
    }

    fn committed_bytes(&self) -> usize {
        self.committed_page_bytes
    }

    fn reserved_bytes(&self) -> usize {
        self.map_len
    }

    fn as_slice(&self) -> &[T] {
        if self.committed_len == 0 {
            return &[];
        }
        // SAFETY: `committed_len <= capacity` elements start at the reservation base, and
        // the bytes they occupy are inside the committed readable pages.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.committed_len) }
    }

    fn as_mut_slice(&mut self) -> &mut [T] {
        if self.committed_len == 0 {
            return &mut [];
        }
        // SAFETY: as `as_slice`, with the one exclusive borrow of `self` as the proof the
        // aliasing rules hold.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.committed_len) }
    }

    fn commit_to(&mut self, min_elems: usize) -> Result<(), ElasticAllocError> {
        if min_elems <= self.committed_len {
            return Ok(());
        }
        if min_elems > self.capacity {
            return Err(ElasticAllocError::OutOfRange {
                target: min_elems,
                capacity: self.capacity,
            });
        }
        let elem = core::mem::size_of::<T>();
        let needed = min_elems
            .checked_mul(elem)
            .ok_or(ElasticAllocError::CapacityOverflow)?;
        let new_page_bytes = Self::checked_next_multiple(needed, self.page)?.min(self.map_len);
        if new_page_bytes > self.committed_page_bytes {
            let grow = new_page_bytes - self.committed_page_bytes;
            // SAFETY: the range starts at `committed_page_bytes` (a page multiple) inside
            // this value's own mapping of `map_len` bytes and is page-granular.
            let prot = unsafe {
                libc::mprotect(
                    self.ptr
                        .cast::<u8>()
                        .as_ptr()
                        .add(self.committed_page_bytes)
                        .cast(),
                    grow,
                    libc::PROT_READ | libc::PROT_WRITE,
                )
            };
            if prot != 0 {
                return Err(ElasticAllocError::CommitFailed(
                    std::io::Error::last_os_error().to_string(),
                ));
            }
            // Fault every newly committed page in now rather than lazily mid-kernel:
            // one zeroing byte per page, which is also the element type's zero value.
            for offset in (self.committed_page_bytes..new_page_bytes).step_by(self.page) {
                // SAFETY: the address is inside the freshly protected writable pages.
                unsafe { self.ptr.cast::<u8>().as_ptr().add(offset).write_volatile(0) };
            }
            self.committed_page_bytes = new_page_bytes;
        }
        self.committed_len = min_elems;
        Ok(())
    }

    fn shrink_to(&mut self, keep_elems: usize) -> Result<(), ElasticAllocError> {
        if keep_elems > self.committed_len {
            return Err(ElasticAllocError::OutOfRange {
                target: keep_elems,
                capacity: self.committed_len,
            });
        }
        let elem = core::mem::size_of::<T>();
        let keep_bytes = keep_elems.saturating_mul(elem);
        let keep_page_bytes =
            Self::checked_next_multiple(keep_bytes, self.page)?.min(self.committed_page_bytes);
        // Zero the sub-page tail first, while its pages are still writable: the released
        // whole pages return as zero from the kernel, this tail must be zeroed by hand.
        if keep_bytes < keep_page_bytes {
            // SAFETY: the tail lies inside the currently committed writable pages.
            unsafe { self.zero_tail(keep_bytes, keep_page_bytes - keep_bytes) };
        }
        if keep_page_bytes < self.committed_page_bytes {
            let release = self.committed_page_bytes - keep_page_bytes;
            // SAFETY: the range starts at `keep_page_bytes` (a page multiple) inside this
            // value's own mapping and is page-granular; dropping the contents first is
            // what makes the later re-commit observe clean zeroes.
            let advised = unsafe {
                libc::madvise(
                    self.ptr.cast::<u8>().as_ptr().add(keep_page_bytes).cast(),
                    release,
                    libc::MADV_DONTNEED,
                )
            };
            if advised != 0 {
                return Err(ElasticAllocError::CommitFailed(
                    std::io::Error::last_os_error().to_string(),
                ));
            }
            // SAFETY: the same range, taking the access rights back so a stray write
            // outside the committed length faults instead of corrupting the reservation.
            let prot = unsafe {
                libc::mprotect(
                    self.ptr.cast::<u8>().as_ptr().add(keep_page_bytes).cast(),
                    release,
                    libc::PROT_NONE,
                )
            };
            if prot != 0 {
                return Err(ElasticAllocError::CommitFailed(
                    std::io::Error::last_os_error().to_string(),
                ));
            }
            self.committed_page_bytes = keep_page_bytes;
        }
        self.committed_len = keep_elems;
        Ok(())
    }

    fn clone_box(&self) -> Result<Box<dyn ElasticSlice<T>>, ElasticAllocError> {
        let mut copy = Self::reserve(self.capacity, 0)?;
        if self.committed_len > 0 {
            copy.commit_to(self.committed_len)?;
            copy.as_mut_slice()
                .copy_from_slice(&self.as_slice()[..self.committed_len]);
        }
        Ok(Box::new(copy))
    }
}

#[cfg(unix)]
impl<T: Copy + Default + 'static> Drop for VirtualElasticSlice<T> {
    fn drop(&mut self) {
        if self.map_len != 0 {
            // SAFETY: the range is the mapping this reservation made, released once here.
            unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.map_len) };
        }
    }
}

/// Reserves virtual address space and commits physical pages on demand
/// (Unix), falling back to the portable [`fwe_core::elastic::ElasticHeapAllocator`]
/// elsewhere.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VirtualElasticAllocator;

#[cfg(not(unix))]
impl fwe_core::elastic::ElasticAllocator for VirtualElasticAllocator {
    fn alloc_u8(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<u8>>, ElasticAllocError> {
        fwe_core::elastic::ElasticHeapAllocator.alloc_u8(capacity, initial_committed)
    }

    fn alloc_u16(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<u16>>, ElasticAllocError> {
        fwe_core::elastic::ElasticHeapAllocator.alloc_u16(capacity, initial_committed)
    }

    fn alloc_f32(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<f32>>, ElasticAllocError> {
        fwe_core::elastic::ElasticHeapAllocator.alloc_f32(capacity, initial_committed)
    }

    fn alloc_bool(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<bool>>, ElasticAllocError> {
        fwe_core::elastic::ElasticHeapAllocator.alloc_bool(capacity, initial_committed)
    }

    fn alloc_mrope(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<MropePosition>>, ElasticAllocError> {
        fwe_core::elastic::ElasticHeapAllocator.alloc_mrope(capacity, initial_committed)
    }
}

#[cfg(unix)]
impl fwe_core::elastic::ElasticAllocator for VirtualElasticAllocator {
    fn alloc_u8(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<u8>>, ElasticAllocError> {
        Ok(Box::new(VirtualElasticSlice::<u8>::reserve(
            capacity,
            initial_committed,
        )?))
    }

    fn alloc_u16(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<u16>>, ElasticAllocError> {
        Ok(Box::new(VirtualElasticSlice::<u16>::reserve(
            capacity,
            initial_committed,
        )?))
    }

    fn alloc_f32(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<f32>>, ElasticAllocError> {
        Ok(Box::new(VirtualElasticSlice::<f32>::reserve(
            capacity,
            initial_committed,
        )?))
    }

    fn alloc_bool(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<bool>>, ElasticAllocError> {
        Ok(Box::new(VirtualElasticSlice::<bool>::reserve(
            capacity,
            initial_committed,
        )?))
    }

    fn alloc_mrope(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<MropePosition>>, ElasticAllocError> {
        Ok(Box::new(VirtualElasticSlice::<MropePosition>::reserve(
            capacity,
            initial_committed,
        )?))
    }
}

/// Parses `MemAvailable: <n> kB` out of a `/proc/meminfo`-shaped text, returning the byte
/// count. `None` when the field is absent, malformed, or its kilobyte count overflows
/// `u64`.
pub fn parse_proc_mem_available_bytes(meminfo: &str) -> Option<u64> {
    let line = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:").map(str::trim_start))?;
    let mut fields = line.split_whitespace();
    let kilobytes: u64 = fields.next()?.parse().ok()?;
    if fields.next()? != "kB" {
        return None;
    }
    kilobytes.checked_mul(1024)
}

/// The host's `MemAvailable` in bytes: reads at most the first 4096 bytes of
/// `/proc/meminfo` into a stack buffer (the field sits near the top of the file) and
/// parses it. `None` off Linux or on any read failure.
pub fn host_mem_available_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let mut buf = [0_u8; 4096];
        let mut file = std::fs::File::open("/proc/meminfo").ok()?;
        let mut filled = 0_usize;
        while filled < buf.len() {
            let read = file.read(&mut buf[filled..]).ok()?;
            if read == 0 {
                break;
            }
            filled += read;
        }
        let text = core::str::from_utf8(&buf[..filled]).ok()?;
        parse_proc_mem_available_bytes(text)
    }
    #[cfg(not(target_os = "linux"))]
    None
}

/// The calling process's resident set size in bytes: the second field of
/// `/proc/self/statm` (resident pages) times the page size. `None` off Linux or on any
/// read or parse failure.
pub fn process_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let mut buf = [0_u8; 256];
        let mut file = std::fs::File::open("/proc/self/statm").ok()?;
        let mut filled = 0_usize;
        while filled < buf.len() {
            let read = file.read(&mut buf[filled..]).ok()?;
            if read == 0 {
                break;
            }
            filled += read;
        }
        let text = core::str::from_utf8(&buf[..filled]).ok()?;
        let resident_pages: u64 = text.split_whitespace().nth(1)?.parse().ok()?;
        let page = u64::try_from(page_size().ok()?.bytes()).ok()?;
        resident_pages.checked_mul(page)
    }
    #[cfg(not(target_os = "linux"))]
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_core::elastic::ElasticAllocator;

    type R = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn mem_available_parser_reads_the_field_in_bytes() {
        let meminfo = "MemTotal:       16384000 kB\n\
                       MemFree:         1024000 kB\n\
                       MemAvailable:    8192000 kB\n\
                       Buffers:          204800 kB\n";
        assert_eq!(
            parse_proc_mem_available_bytes(meminfo),
            Some(8_192_000 * 1024)
        );
        assert_eq!(parse_proc_mem_available_bytes("MemTotal: 1 kB\n"), None);
        assert_eq!(parse_proc_mem_available_bytes(""), None);
        assert_eq!(
            parse_proc_mem_available_bytes("MemAvailable: abc kB\n"),
            None
        );
        assert_eq!(
            parse_proc_mem_available_bytes("MemAvailable: 8192000 MB\n"),
            None
        );
        assert_eq!(
            parse_proc_mem_available_bytes("MemAvailable: 18446744073709551615 kB\n"),
            None,
            "kilobyte count overflowing a u64 of bytes is refused"
        );
    }

    #[cfg(unix)]
    #[test]
    fn reservation_costs_no_resident_memory_until_committed() -> R {
        // Sibling tests in this binary share the process's resident set, so every
        // comparison below is against the LOWEST reading so far (their frees can only
        // lower it) and the margins leave them room to allocate.
        let mut rss_floor = process_rss_bytes().ok_or("process_rss_bytes unavailable")?;
        let mut slices: Vec<Box<dyn ElasticSlice<u8>>> = Vec::new();
        for _ in 0..8 {
            slices.push(VirtualElasticAllocator.alloc_u8(128 * 1024 * 1024, 0)?);
        }
        rss_floor = rss_floor.min(process_rss_bytes().ok_or("process_rss_bytes unavailable")?);
        // One gibibyte of reserved address space must not touch anywhere near its size;
        // a page-table-scale slop covers the mappings themselves.
        assert!(
            process_rss_bytes()
                .ok_or("process_rss_bytes unavailable")?
                .saturating_sub(rss_floor)
                < 32 * 1024 * 1024,
            "reserving 1 GiB of virtual space must not commit it"
        );

        // Committing faults pages in proportionally (32 MiB per slice).
        for slice in &mut slices {
            slice.commit_to(32 * 1024 * 1024)?;
        }
        let rss_committed = process_rss_bytes().ok_or("process_rss_bytes unavailable")?;
        assert!(
            rss_committed >= rss_floor + 128 * 1024 * 1024,
            "committing 256 MiB across slices must raise RSS proportionally (delta {})",
            rss_committed - rss_floor
        );

        // The base address never moves across commit and shrink.
        let first_base = slices[0].as_slice().as_ptr();
        slices[0].commit_to(64 * 1024 * 1024)?;
        slices[0].shrink_to(1024 * 1024)?;
        assert_eq!(slices[0].as_slice().as_ptr(), first_base);

        // Shrinking hands the released pages back.
        let rss_after_shrink = process_rss_bytes().ok_or("process_rss_bytes unavailable")?;
        for slice in &mut slices {
            slice.shrink_to(0)?;
            assert_eq!(slice.committed_bytes(), 0);
        }
        let rss_released = process_rss_bytes().ok_or("process_rss_bytes unavailable")?;
        assert!(
            rss_released < rss_after_shrink,
            "shrinking all slices must return resident pages"
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn recommitted_pages_read_zero_and_keep_the_base_address() -> R {
        let mut slice = VirtualElasticAllocator.alloc_u16(1 << 20, 0)?;
        slice.commit_to(4096)?;
        slice.as_mut_slice()[100] = 0xBEEF;
        let base = slice.as_slice().as_ptr();
        slice.shrink_to(16)?;
        slice.commit_to(4096)?;
        assert_eq!(slice.as_slice().as_ptr(), base);
        assert_eq!(
            slice.as_slice()[100],
            0,
            "re-committed page comes back zero"
        );
        assert_eq!(
            slice.as_slice()[..16],
            [0_u16; 16],
            "retained tail is zeroed"
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn sub_page_tail_zeroes_on_shrink_and_recommit() -> R {
        let page = page_size()?.bytes();
        let elems_per_page = page / core::mem::size_of::<u16>();
        let mut slice = VirtualElasticAllocator.alloc_u16(elems_per_page, 0)?;
        slice.commit_to(elems_per_page)?;
        for (i, slot) in slice.as_mut_slice().iter_mut().enumerate() {
            *slot = u16::try_from(i & 0xFFFF)?;
        }
        let keep = elems_per_page / 2;
        slice.shrink_to(keep)?;
        slice.commit_to(elems_per_page)?;
        assert!(
            slice.as_slice()[keep..].iter().all(|&v| v == 0),
            "the sub-page tail between keep_elems and the page boundary must be zeroed"
        );
        assert!(slice.as_slice()[..keep].iter().any(|&v| v != 0));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn commit_refuses_above_capacity_without_mutating() -> R {
        let mut slice = VirtualElasticAllocator.alloc_f32(16, 0)?;
        assert_eq!(
            slice.commit_to(17),
            Err(ElasticAllocError::OutOfRange {
                target: 17,
                capacity: 16
            })
        );
        assert_eq!(slice.committed_len(), 0);
        assert_eq!(
            slice.shrink_to(1),
            Err(ElasticAllocError::OutOfRange {
                target: 1,
                capacity: 0
            })
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn mrope_positions_and_bools_commit_as_zero_patterns() -> R {
        let mut pos = VirtualElasticAllocator.alloc_mrope(1024, 0)?;
        pos.commit_to(1024)?;
        assert!(pos.as_slice().iter().all(|p| *p == MropePosition::text(0)));
        let mut flags = VirtualElasticAllocator.alloc_bool(1024, 0)?;
        flags.commit_to(1024)?;
        assert!(flags.as_slice().iter().all(|b| !*b));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn zero_capacity_reservation_maps_nothing() -> R {
        let slice = VirtualElasticAllocator.alloc_u8(0, 0)?;
        assert_eq!(slice.capacity(), 0);
        assert_eq!(slice.reserved_bytes(), 0);
        assert_eq!(slice.committed_bytes(), 0);
        Ok(())
    }

    #[test]
    fn host_and_process_probes_report_when_available() {
        // On Linux both probes must answer; elsewhere both must decline cleanly.
        let host = host_mem_available_bytes();
        let rss = process_rss_bytes();
        #[cfg(target_os = "linux")]
        {
            assert!(
                host.is_some_and(|v| v > 0),
                "host_mem_available_bytes: {host:?}"
            );
            assert!(rss.is_some_and(|v| v > 0), "process_rss_bytes: {rss:?}");
        }
        #[cfg(not(target_os = "linux"))]
        {
            assert_eq!(host, None);
            assert_eq!(rss, None);
        }
    }
}
