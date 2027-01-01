//! The bank region: one page-aligned host allocation holding every group's slots at the byte
//! stride the bank geometry plans them.
//!
//! The region is memory and nothing else. Which slot holds whose record, and whether that
//! record landed, is the expert bank's (`fwe_core::expert_bank`): a slot is written only by
//! the read of the fill the bank planned into it, and read only for an expert the bank says is
//! resident. The slot past each group's last one, which the geometry keeps free for kernels
//! that read beyond the last expert, is not a slot here and stays zero. The memory valve
//! gives the pages of released slots back to the kernel and takes them back on re-arm
//! ([`BankRegion::drop_slot_pages`], [`BankRegion::take_slot_pages`]); which slots are
//! released is the bank's decision.

use std::io;
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::Arc;

use fwe_core::backend::{BackendError, SharedHostRegion};
use fwe_core::expert_bank::BankGeometry;

use crate::aligned::{AlignedBytes, PageSize, page_size};
use crate::error::Error;

/// One group's slots inside a bank region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupRegion {
    offset: usize,
    stride: usize,
    record_bytes: usize,
    n_slots: u32,
    first_slot: usize,
}

impl GroupRegion {
    /// Byte offset of slot 0 in the region.
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Bytes between two slots.
    #[must_use]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    /// Bytes of the record a slot holds; the rest of its stride stays zero.
    #[must_use]
    pub const fn record_bytes(&self) -> usize {
        self.record_bytes
    }

    /// Slots of the group; zero when the group is uncached, which then takes no bytes.
    #[must_use]
    pub const fn n_slots(&self) -> u32 {
        self.n_slots
    }

    /// Position of slot 0 among all the slots of the region.
    #[must_use]
    pub const fn first_slot(&self) -> usize {
        self.first_slot
    }
}

/// Where the groups of a bank geometry sit in one region.
///
/// A cached group's slots must all start on pages, so its slot stride must be a multiple of the
/// page size. Each cached group starts on its own stride's largest power-of-two divisor as
/// well, so a group on 2 MiB slots starts on 2 MiB. An uncached group has no slot to align: it
/// takes no bytes, moves no offset and raises no alignment, whatever its records are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionLayout {
    page: PageSize,
    alignment: usize,
    bytes: usize,
    groups: Vec<GroupRegion>,
}

impl RegionLayout {
    /// Places the groups of `geometry` in one region aligned for pages of `page`.
    pub fn plan(geometry: &BankGeometry, page: PageSize) -> Result<Self, Error> {
        let page_bytes = page.bytes();
        let mut offset = 0usize;
        let mut alignment = page_bytes;
        let mut first_slot = 0usize;
        let mut groups = Vec::with_capacity(geometry.groups().len());
        for group in geometry.groups() {
            let stride = usize::try_from(group.slot_stride())?;
            let record_bytes = usize::try_from(group.record_bytes())?;
            let region_bytes = usize::try_from(group.region_bytes())?;
            if group.is_cached() && !stride.is_multiple_of(page_bytes) {
                return Err(Error::SlotStrideOffPage {
                    stride: group.slot_stride(),
                    page: page_bytes,
                });
            }
            // A cached group starts on its own stride and on the page, and may raise the
            // region's alignment up to its stride. An uncached group has no slot to align.
            if group.is_cached() {
                let unit = alignment_unit(stride).max(page_bytes);
                alignment = alignment.max(unit);
                offset = round_up(offset, unit)?;
            }
            groups.push(GroupRegion {
                offset,
                stride,
                record_bytes,
                n_slots: group.n_slots(),
                first_slot,
            });
            first_slot += usize::try_from(group.n_slots())?;
            offset = offset
                .checked_add(region_bytes)
                .ok_or(Error::SizeOverflow)?;
        }
        let bytes = round_up(offset, page_bytes)?;
        Ok(Self {
            page,
            alignment,
            bytes,
            groups,
        })
    }

    /// The page size the region is planned for; it has to be the system's.
    #[must_use]
    pub const fn page(&self) -> PageSize {
        self.page
    }

    /// Boundary the region's first byte has to start on.
    #[must_use]
    pub const fn alignment(&self) -> usize {
        self.alignment
    }

    /// Bytes of the whole region.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// The groups' places, in the geometry's order.
    #[must_use]
    pub fn groups(&self) -> &[GroupRegion] {
        &self.groups
    }

    /// Slots of the whole region, all groups together.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.groups
            .last()
            .map_or(0, |g| g.first_slot + g.n_slots as usize)
    }
}

/// The largest power of two that divides `n`: every multiple of `n` starts on it.
fn alignment_unit(n: usize) -> usize {
    if n == 0 { 1 } else { 1 << n.trailing_zeros() }
}

fn round_up(value: usize, unit: usize) -> Result<usize, Error> {
    value
        .checked_next_multiple_of(unit)
        .ok_or(Error::SizeOverflow)
}

/// Whether the pages of a region stay out of swap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MemoryLock {
    /// Resident, and free to be paged out.
    #[default]
    Unlocked,
    /// Resident and locked. The allocation fails when the system will not lock them.
    Locked,
}

/// Reference-counted pin keeping a [`BankRegion`]'s anonymous mapping alive while registered in a
/// GPU device address space via [`fwe_core::backend::DeviceAllocator::register_host`].
struct BankRegionPin(Arc<AlignedBytes>);

impl AsRef<[u8]> for BankRegionPin {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

/// One page-aligned host allocation holding every group's slots.
#[derive(Debug, Clone)]
pub struct BankRegion {
    memory: Arc<AlignedBytes>,
    layout: RegionLayout,
    /// Whether the pages are kept out of swap: a page drop has to unlock first and a page
    /// take has to lock again.
    locked: MemoryLock,
}

impl BankRegion {
    /// Maps the region `layout` plans and makes its pages resident; with [`MemoryLock::Locked`]
    /// it also keeps them out of swap, and fails here when the system will not lock them.
    /// Validated at the allocation: the layout must be planned for this system's page size and
    /// aligned to a power of two.
    pub fn allocate(layout: &RegionLayout, lock: MemoryLock) -> Result<Self, Error> {
        let page = page_size()?;
        if layout.page != page {
            return Err(Error::RegionPage {
                planned: layout.page.bytes(),
                system: page.bytes(),
            });
        }
        if !layout.alignment.is_power_of_two() {
            return Err(Error::BadAlignment {
                alignment: layout.alignment,
            });
        }
        let mut memory = AlignedBytes::zeroed(layout.bytes, layout.alignment)?;
        if lock == MemoryLock::Locked {
            memory.lock()?;
        }
        Ok(Self {
            memory: Arc::new(memory),
            layout: layout.clone(),
            locked: lock,
        })
    }

    /// The layout the region was allocated for.
    #[must_use]
    pub fn layout(&self) -> &RegionLayout {
        &self.layout
    }

    /// Whether the region's pages are kept out of swap.
    #[must_use]
    pub const fn memory_lock(&self) -> MemoryLock {
        self.locked
    }

    /// The inward whole-page byte range `[a, b)` of the contiguous slots
    /// `first_slot..=last_slot` of `group`. [`RegionLayout::plan`] requires every cached
    /// group's slot stride to be a multiple of the system page size, and rounding inward
    /// guarantees `madvise` only ever touches whole pages wholly contained in the slot run.
    fn slot_page_range(
        &self,
        group: usize,
        first_slot: u32,
        last_slot: u32,
    ) -> Result<(usize, usize), Error> {
        let missing = || Error::NoSuchSlot {
            group,
            slot: first_slot,
        };
        let plan = self
            .layout
            .groups
            .get(group)
            .filter(|g| first_slot <= last_slot && last_slot < g.n_slots)
            .ok_or_else(missing)?;
        let page = self.layout.page.bytes();
        let lo = plan
            .offset
            .checked_add(first_slot as usize * plan.stride)
            .ok_or(Error::SizeOverflow)?;
        let hi = plan
            .offset
            .checked_add((last_slot as usize + 1) * plan.stride)
            .ok_or(Error::SizeOverflow)?;
        let a = lo.next_multiple_of(page);
        let b = hi / page * page;
        Ok((a, b))
    }

    /// Gives the whole pages of the contiguous slots `first_slot..=last_slot` of `group` back
    /// to the kernel, and returns the byte count given back. Zero whole pages inside the run
    /// gives zero. The mapping stays: the released slots become misses the bank refills.
    ///
    /// Takes a shared reference on purpose: the callers hold the bank's lock and have already
    /// parked every slot in `first_slot..=last_slot`, so no resident-slot borrow
    /// ([`Self::slot`]), fill write ([`Self::slot_ptr_mut`]), or active coherent GPU kernel
    /// reads `[a, b)` (`SharedHostRegion::as_bytes` is inspected only during one-time device
    /// registration to obtain `(addr, len)`).
    pub fn drop_slot_pages(
        &self,
        group: usize,
        first_slot: u32,
        last_slot: u32,
    ) -> Result<u64, Error> {
        let (a, b) = self.slot_page_range(group, first_slot, last_slot)?;
        if b <= a {
            return Ok(0);
        }
        let ptr = self.memory.raw_ptr().as_ptr();
        // SAFETY: `[a, b)` is page-aligned inside the anonymous mapping `memory` owns, and
        // every slot covering `[a, b)` is parked (disjoint from all resident `&[u8]` slot
        // slices and in-flight reads).
        if self.locked == MemoryLock::Locked
            && unsafe { libc::munlock(ptr.add(a).cast(), b - a) } != 0
        {
            // `MADV_DONTNEED` is refused on a locked range, so the unlock is not optional.
            return Err(Error::Io(io::Error::last_os_error()));
        }
        // SAFETY: `[a, b)` is page-aligned inside the unlocked range of the live mapping and
        // belongs exclusively to parked slots with no live resident slice or active kernel read.
        if unsafe { libc::madvise(ptr.add(a).cast(), b - a, libc::MADV_DONTNEED) } != 0 {
            let err = io::Error::last_os_error();
            if self.locked == MemoryLock::Locked {
                // SAFETY: best effort to restore the region's lock policy on `[a, b)` inside
                // the live mapping after a failed `MADV_DONTNEED`.
                unsafe { lock_range_onfault(ptr.add(a).cast(), b - a) };
            }
            return Err(Error::Io(err));
        }
        Ok(u64::try_from(b - a)?)
    }

    /// Re-arms the whole pages of the contiguous parked slots `first_slot..=last_slot` of
    /// `group`, restoring the region's lock policy (`MLOCK_ONFAULT` with `mlock` fallback)
    /// when the region is locked so pages lock as subsequent fills fault them in rather than
    /// populating eagerly under the bank lock. Best effort: a lock the system refuses leaves
    /// the pages pageable, and the valve keeps serving.
    ///
    /// Takes a shared reference so callers can run it outside the bank mutex while the
    /// claimed slots remain parked in the bank (disjoint from all resident slots and fills).
    pub fn take_slot_pages(
        &self,
        group: usize,
        first_slot: u32,
        last_slot: u32,
    ) -> Result<(), Error> {
        let (a, b) = self.slot_page_range(group, first_slot, last_slot)?;
        if b <= a || self.locked != MemoryLock::Locked {
            return Ok(());
        }
        let ptr = self.memory.raw_ptr().as_ptr();
        // SAFETY: `[a, b)` is page-aligned inside the live mapping `memory` owns and covers
        // only parked slots claimed for re-arming.
        unsafe { lock_range_onfault(ptr.add(a).cast(), b - a) };
        Ok(())
    }

    /// Creates a [`SharedHostRegion`] retaining the underlying `Arc<AlignedBytes>` mapping for
    /// one-time registration via [`fwe_core::backend::DeviceAllocator::register_host`].
    ///
    /// Subsequent [`crate::StoreBank::fill`] writes go through raw slot pointers
    /// ([`Self::slot_ptr_mut`]) while GPU streams are synchronized before any eviction/fill.
    pub fn shared_host_pin(&self) -> Result<SharedHostRegion, BackendError> {
        SharedHostRegion::new(BankRegionPin(Arc::clone(&self.memory)))
    }

    /// The bytes of slot `slot` of group `group`: the record the slot holds, and none of the
    /// rest of its stride.
    pub fn slot(&self, group: usize, slot: u32) -> Result<&[u8], Error> {
        Ok(&self.memory[self.locate(group, slot)?])
    }

    /// Raw destination pointer and byte length for slot `slot` of group `group`, avoiding any
    /// overlapping `&mut [u8]` reference to the full region while a [`SharedHostRegion`] pin is
    /// registered with a GPU backend.
    pub fn slot_ptr_mut(&mut self, group: usize, slot: u32) -> Result<(NonNull<u8>, usize), Error> {
        let range = self.locate(group, slot)?;
        // SAFETY: `locate` verified `range.start <= range.end <= self.memory.byte_len()`, so
        // `raw_ptr + range.start` stays within the live `mmap` allocation.
        let ptr =
            unsafe { NonNull::new_unchecked(self.memory.raw_ptr().as_ptr().add(range.start)) };
        Ok((ptr, range.len()))
    }

    /// The bytes of slot `slot` of group `group`, to read a record into.
    ///
    /// Requires exclusive ownership of the backing allocation (no active GPU [`SharedHostRegion`]
    /// pin); when registered with a device backend, fills write via [`Self::slot_ptr_mut`].
    pub fn slot_mut(&mut self, group: usize, slot: u32) -> Result<&mut [u8], Error> {
        let range = self.locate(group, slot)?;
        let memory = Arc::get_mut(&mut self.memory).ok_or_else(|| {
            Error::Io(std::io::Error::other(
                "bank region is shared with an active device pin; use slot_ptr_mut",
            ))
        })?;
        Ok(&mut memory[range])
    }

    /// Where the record of slot `slot` of group `group` lies in the region.
    fn locate(&self, group: usize, slot: u32) -> Result<Range<usize>, Error> {
        let missing = || Error::NoSuchSlot { group, slot };
        let plan = self
            .layout
            .groups
            .get(group)
            .filter(|g| slot < g.n_slots)
            .ok_or_else(missing)?;
        let start = plan
            .offset
            .checked_add(usize::try_from(slot)? * plan.stride)
            .ok_or(Error::SizeOverflow)?;
        let end = start
            .checked_add(plan.record_bytes)
            .ok_or(Error::SizeOverflow)?;
        // The record has to lie inside the allocation.
        if end > self.memory.byte_len() {
            return Err(missing());
        }
        Ok(start..end)
    }
}

/// Locks `[addr, addr + len)` with `MLOCK_ONFAULT` on Linux so re-armed slots lock as fills
/// fault them in without eagerly populating zero pages; falls back to `mlock` when the
/// running kernel rejects `mlock2`.
///
/// # Safety
/// `[addr, addr + len)` must lie within a live mapping owned by the caller.
unsafe fn lock_range_onfault(addr: *const libc::c_void, len: usize) {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: caller guarantees `[addr, addr + len)` lies inside a live mapping.
        if unsafe { libc::mlock2(addr, len, libc::MLOCK_ONFAULT) } == 0 {
            return;
        }
        let raw = io::Error::last_os_error().raw_os_error();
        if !matches!(raw, Some(libc::ENOSYS | libc::EINVAL)) {
            return;
        }
    }
    // SAFETY: caller guarantees `[addr, addr + len)` lies inside a live mapping.
    unsafe {
        libc::mlock(addr, len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_core::expert_bank::{BankGroupLayout, Routing};
    use fwe_formats::model_bundle::MODEL_BUNDLE_ALIGNMENT;

    type TestResult = Result<(), Error>;

    const MIB: u64 = 1 << 20;

    /// The largest base page size of the supported targets, as a page.
    fn page_64k() -> Result<PageSize, Error> {
        PageSize::from_bytes(usize::try_from(MODEL_BUNDLE_ALIGNMENT)?)
    }

    fn plan(
        budget: u64,
        slot_align: u64,
        page: PageSize,
        layouts: Vec<BankGroupLayout>,
    ) -> Result<RegionLayout, Error> {
        let geometry = BankGeometry::plan(budget, slot_align, Routing::new(4, 8, 2)?, layouts)?;
        RegionLayout::plan(&geometry, page)
    }

    #[test]
    fn groups_start_on_their_own_stride_and_on_the_page_at_64_kib() -> TestResult {
        let page = page_64k()?;
        let first = BankGroupLayout::new(vec![0, 1], 2 * MIB + 8160, 2 * MIB + 8192)?;
        let empty = BankGroupLayout::new(vec![2], 4080, 4096)?;
        let last = BankGroupLayout::new(vec![3], 6 * MIB + 8160, 6 * MIB + 8192)?;
        let layout = plan(72 * MIB, 2 * MIB, page, vec![first, empty, last])?;
        let groups = layout.groups();
        assert_eq!(layout.page(), page);
        assert_eq!(layout.alignment(), usize::try_from(8 * MIB)?);
        assert_eq!(layout.slots(), 10);
        assert_eq!(
            groups.iter().map(|g| g.n_slots()).collect::<Vec<_>>(),
            [6, 0, 4]
        );

        // The first group: six slots of a 4 MiB stride, the seventh free past the end.
        assert_eq!(groups[0].offset(), 0);
        assert_eq!(groups[0].stride(), usize::try_from(4 * MIB)?);
        assert_eq!(groups[0].record_bytes(), usize::try_from(2 * MIB + 8192)?);
        assert_eq!(groups[0].first_slot(), 0);

        // The empty group takes no bytes and shifts nothing.
        assert_eq!(groups[1].n_slots(), 0);
        assert_eq!(groups[1].offset(), usize::try_from(7 * 4 * MIB)?);
        assert_eq!(groups[1].first_slot(), 6);

        // The last group starts on its own 8 MiB stride: 28 MiB rounds up to 32 MiB.
        assert_eq!(groups[2].offset(), usize::try_from(32 * MIB)?);
        assert_eq!(groups[2].first_slot(), 6);
        assert_eq!(layout.bytes(), usize::try_from(32 * MIB + 5 * 8 * MIB)?);
        assert_eq!(layout.bytes() % page.bytes(), 0);

        // A record of two 4 KiB pages inside a slot, at every slot of every group: it starts on
        // a 64 KiB page, so it never straddles two of them.
        for group in layout.groups() {
            for slot in 0..group.n_slots() {
                let start = group.offset() + slot as usize * group.stride();
                assert!(start.is_multiple_of(page.bytes()), "{start}");
            }
        }
        Ok(())
    }

    #[test]
    fn an_uncached_group_takes_no_bytes_moves_no_offset_and_raises_no_alignment() -> TestResult {
        // Slots of 64 KiB. The first and last groups hold small records and get three slots each
        // out of a 4 MiB budget; the middle group's records are 4 MiB, its share fits fewer slots
        // than a token selects, so it is uncached. If an uncached group still aligned, its
        // stride would start the last group at 4 MiB and make that the region's alignment.
        let small = BankGroupLayout::new((0..40).collect(), 8160, 8192)?;
        let huge = BankGroupLayout::new(vec![80], 4_194_204, 4_194_304)?;
        let rest = BankGroupLayout::new((40..80).collect(), 8160, 8192)?;
        let geometry = BankGeometry::plan(
            4 << 20,
            65_536,
            Routing::new(81, 8, 2)?,
            vec![small, huge, rest],
        )?;
        assert_eq!(
            geometry
                .groups()
                .iter()
                .map(|g| g.n_slots())
                .collect::<Vec<_>>(),
            [3, 0, 3]
        );
        assert_eq!(geometry.groups()[1].slot_stride(), 4 << 20);

        let layout = RegionLayout::plan(&geometry, page_size()?)?;
        let groups = layout.groups();
        assert_eq!(groups[0].offset(), 0);
        assert_eq!(
            groups[1].offset(),
            4 * 65_536,
            "the uncached group takes no bytes"
        );
        assert_eq!(
            groups[2].offset(),
            4 * 65_536,
            "and moves nothing: the last group starts where the first ended"
        );
        assert_eq!(groups[2].offset() % 65_536, 0, "on its own stride");
        assert_eq!(layout.bytes(), 8 * 65_536);
        assert_eq!(layout.alignment(), 65_536, "and raises no alignment");
        assert_eq!(layout.slots(), 6);
        Ok(())
    }

    #[test]
    fn a_slot_stride_off_the_page_is_refused() -> TestResult {
        let page = page_64k()?;
        let small = BankGroupLayout::new(vec![0, 1, 2, 3], 4080, 4096)?;
        // A record of one 4 KiB page, at a 4 KiB slot alignment: its stride is off the page.
        let refused = plan(1 << 20, 4096, page, vec![small.clone()]);
        assert!(
            matches!(
                &refused,
                Err(Error::SlotStrideOffPage { stride, page: need })
                    if *stride == 4096 && *need == page.bytes()
            ),
            "{refused:?}"
        );
        // Aligned up to the page it passes.
        let aligned = plan(
            1 << 24,
            u64::try_from(page.bytes())?,
            page,
            vec![small.clone()],
        )?;
        assert_eq!(aligned.groups()[0].stride(), page.bytes());
        assert!(aligned.groups()[0].n_slots() > 0);
        // On 4 KiB pages the small stride is a multiple of the page already.
        let page_4k = PageSize::from_bytes(4096)?;
        let layout = plan(1 << 20, 4096, page_4k, vec![small])?;
        assert_eq!(layout.groups()[0].stride(), 4096);
        assert_eq!(layout.alignment(), page_4k.bytes());
        Ok(())
    }

    #[test]
    fn a_region_planned_for_another_page_size_is_refused() -> TestResult {
        let system = page_size()?;
        let other = PageSize::from_bytes(system.bytes() * 2)?;
        let geometry = BankGeometry::plan(
            1 << 20,
            u64::try_from(other.bytes())?,
            Routing::new(2, 8, 2)?,
            vec![BankGroupLayout::new(vec![0, 1], 4080, 4096)?],
        )?;
        let layout = RegionLayout::plan(&geometry, other)?;
        let refused = BankRegion::allocate(&layout, MemoryLock::Unlocked);
        assert!(
            matches!(
                &refused,
                Err(Error::RegionPage { planned, system: actual })
                    if *planned == other.bytes() && *actual == system.bytes()
            ),
            "{refused:?}"
        );
        Ok(())
    }

    #[test]
    fn an_empty_region_allocates_nothing_and_has_no_slot() -> TestResult {
        let page = page_size()?;
        let geometry = BankGeometry::plan(
            0,
            u64::try_from(page.bytes())?,
            Routing::new(2, 8, 2)?,
            vec![BankGroupLayout::new(vec![0, 1], 4080, 4096)?],
        )?;
        assert!(!geometry.groups()[0].is_cached());
        let layout = RegionLayout::plan(&geometry, page)?;
        assert_eq!(layout.bytes(), 0);
        assert_eq!(layout.slots(), 0);
        let mut region = BankRegion::allocate(&layout, MemoryLock::Unlocked)?;
        assert_eq!(region.layout(), &layout);
        assert!(matches!(
            region.slot(0, 0),
            Err(Error::NoSuchSlot { group: 0, slot: 0 })
        ));
        assert!(matches!(
            region.slot_mut(0, 0),
            Err(Error::NoSuchSlot { group: 0, slot: 0 })
        ));
        Ok(())
    }

    #[test]
    fn a_slot_holds_its_record_at_its_stride_and_nothing_else() -> TestResult {
        // A record of 8 KiB in slots of 64 KiB, so that a slot is more than its record.
        let page = page_size()?;
        let slot_align = u64::try_from(page.bytes().max(65_536))?;
        let geometry = BankGeometry::plan(
            slot_align * 4,
            slot_align,
            Routing::new(1, 8, 2)?,
            vec![BankGroupLayout::new(vec![0], 8160, 8192)?],
        )?;
        let layout = RegionLayout::plan(&geometry, page)?;
        let mut region = BankRegion::allocate(&layout, MemoryLock::Unlocked)?;
        let stride = usize::try_from(slot_align)?;
        assert_eq!(layout.slots(), 3);

        // Written through one slot, read back from it alone.
        region.slot_mut(0, 1)?.fill(7);
        assert!(region.slot(0, 1)? == [7u8; 8192]);
        assert!(region.slot(0, 0)? == [0u8; 8192]);
        assert!(region.slot(0, 2)? == [0u8; 8192]);

        // The neighbours, the rest of the stride and the free slot past the end stay zero.
        for (slot, bytes) in region.memory.chunks(stride).enumerate() {
            let expected = u8::from(slot == 1) * 7;
            assert!(
                bytes[..8192].iter().all(|&byte| byte == expected),
                "slot {slot}"
            );
            assert!(bytes[8192..].iter().all(|&byte| byte == 0), "slot {slot}");
        }

        // The slot past the end is nobody's, and neither is another group's.
        assert!(matches!(
            region.slot(0, 3),
            Err(Error::NoSuchSlot { group: 0, slot: 3 })
        ));
        assert!(matches!(
            region.slot_mut(1, 0),
            Err(Error::NoSuchSlot { group: 1, slot: 0 })
        ));
        Ok(())
    }

    #[test]
    fn locked_region_drop_unlocks_vma_and_take_restores_vm_locked() -> TestResult {
        let page = page_size()?;
        let stride = u64::try_from(page.bytes())?;
        let geometry = BankGeometry::plan(
            stride * 3,
            stride,
            Routing::new(1, 4, 2)?,
            vec![BankGroupLayout::new(vec![0], stride, stride)?],
        )?;
        let layout = RegionLayout::plan(&geometry, page)?;
        let region = match BankRegion::allocate(&layout, MemoryLock::Locked) {
            Ok(r) => r,
            Err(Error::MemoryLock(_)) => return Ok(()),
            Err(err) => return Err(err),
        };
        let slot0 = region.memory.raw_ptr().as_ptr();
        let len = page.bytes();
        // Linux refuses `MADV_DONTNEED` with `EINVAL` on a `VM_LOCKED` range.
        // SAFETY: `[slot0, slot0 + len)` is slot 0 inside `region`'s live mapping.
        let rc_initial = unsafe { libc::madvise(slot0.cast(), len, libc::MADV_DONTNEED) };
        assert_eq!(
            rc_initial, -1,
            "initial locked slot must refuse MADV_DONTNEED"
        );
        assert_eq!(
            io::Error::last_os_error().raw_os_error(),
            Some(libc::EINVAL)
        );

        // Dropping slot 0 unlocks its VMA and releases its page.
        assert_eq!(region.drop_slot_pages(0, 0, 0)?, stride);
        // SAFETY: slot 0 is now unlocked; `MADV_DONTNEED` on an unlocked range succeeds.
        let rc_unlocked = unsafe { libc::madvise(slot0.cast(), len, libc::MADV_DONTNEED) };
        assert_eq!(
            rc_unlocked, 0,
            "dropped slot must be unlocked before take_slot_pages"
        );

        // Re-taking slot 0 restores `VM_LOCKED` (`MLOCK_ONFAULT`), so `MADV_DONTNEED` without
        // `munlock` is refused with `EINVAL` again (a no-op `take_slot_pages` leaves it `0`).
        region.take_slot_pages(0, 0, 0)?;
        // SAFETY: `[slot0, slot0 + len)` is slot 0 inside `region`'s live mapping.
        let rc_retaken = unsafe { libc::madvise(slot0.cast(), len, libc::MADV_DONTNEED) };
        assert_eq!(
            rc_retaken, -1,
            "take_slot_pages must re-lock the slot VMA so MADV_DONTNEED is refused again"
        );
        assert_eq!(
            io::Error::last_os_error().raw_os_error(),
            Some(libc::EINVAL)
        );
        Ok(())
    }
}
