//! The bank region: one page-aligned host allocation holding every group's slots at the byte
//! stride the bank geometry plans, and the record each slot holds once a whole one landed in
//! it.
//!
//! A slot is filled only after a whole record landed in it. [`BankRegion::record`] hands out a
//! slot's bytes only then. The slot past each group's last one, which the geometry keeps free
//! for kernels that read beyond the last expert, is not a slot here and stays zero.

use std::ptr::NonNull;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};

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
/// page size. Each group starts on its own stride's largest power-of-two divisor as well, so a
/// group on 2 MiB slots starts on 2 MiB; an uncached group takes no bytes and shifts nothing.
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
            let unit = alignment_unit(stride).max(page_bytes);
            alignment = alignment.max(unit);
            offset = round_up(offset, unit)?;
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

/// The write target of one slot read, and the right to mark that slot landed.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SlotWrite {
    pub ptr: NonNull<u8>,
    pub len: usize,
    pub filled: usize,
}

/// One page-aligned host allocation holding every group's slots.
///
/// A slot counts as filled only once a whole record landed in it: nothing reads a slot's bytes
/// before that, and [`BankRegion::record`] gives none.
#[derive(Debug)]
pub struct BankRegion {
    /// The owner of the memory. Its own accessors stay unused: every access to the region's
    /// bytes goes through `base`.
    memory: AlignedBytes,
    base: NonNull<u8>,
    layout: RegionLayout,
    /// One per slot over all groups, in the groups' order.
    filled: Box<[AtomicBool]>,
}

// SAFETY: the base pointer is only followed by the region's own methods. A read comes after
// the slot's filled flag was seen set, which synchronises it with the writer that set it, and
// nothing writes a filled slot; a write target is handed out through a shared reference, but
// only the bank that owns the region may use it, while it holds the region alone.
unsafe impl Sync for BankRegion {}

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
        // SAFETY: the base is taken once, from the only mutable borrow of fresh memory. Every
        // later access to the region's bytes goes through it and through nothing else.
        let base = NonNull::from(memory.as_mut_slice()).cast::<u8>();
        let filled = (0..layout.slots())
            .map(|_| AtomicBool::new(false))
            .collect();
        Ok(Self {
            memory,
            base,
            layout: layout.clone(),
            filled,
        })
    }

    /// The layout the region was allocated for.
    #[must_use]
    pub fn layout(&self) -> &RegionLayout {
        &self.layout
    }

    /// Slot `slot` of group `group`: the group's plan, the slot's index among all the slots,
    /// and where its bytes start in the region.
    fn locate(&self, group: usize, slot: u32) -> Result<(&GroupRegion, usize, usize), Error> {
        let missing = || Error::NoSuchSlot { group, slot };
        let plan = self
            .layout
            .groups
            .get(group)
            .filter(|g| slot < g.n_slots)
            .ok_or_else(missing)?;
        let slot = usize::try_from(slot).map_err(|_| Error::SizeOverflow)?;
        let start = plan
            .offset
            .checked_add(slot * plan.stride)
            .ok_or(Error::SizeOverflow)?;
        // The slot's record has to lie inside the mapping, which makes every later access
        // through the base pointer in bounds.
        if start
            .checked_add(plan.record_bytes)
            .is_none_or(|end| end > self.memory.len())
        {
            return Err(missing());
        }
        Ok((plan, plan.first_slot + slot, start))
    }

    /// Whether a whole record has landed in slot `slot` of group `group`.
    pub fn is_filled(&self, group: usize, slot: u32) -> Result<bool, Error> {
        let (_, filled, _) = self.locate(group, slot)?;
        Ok(self.filled[filled].load(Ordering::Acquire))
    }

    /// The record in slot `slot` of group `group`, or `None` until a whole record landed in it.
    /// The bytes may be read until the next lookup of the bank that owns the region.
    pub fn record(&self, group: usize, slot: u32) -> Result<Option<&[u8]>, Error> {
        let (plan, filled, start) = self.locate(group, slot)?;
        if !self.filled[filled].load(Ordering::Acquire) {
            return Ok(None);
        }
        // SAFETY: `record_bytes` from `start` lie inside the region (the stride carries them),
        // and the slot was marked filled after its whole record was written, which this load
        // synchronises with. Nothing writes a filled slot.
        Ok(Some(unsafe {
            slice::from_raw_parts(self.base.as_ptr().add(start), plan.record_bytes)
        }))
    }

    /// Where a record read into slot `slot` of group `group` lands. From here on the slot does
    /// not count as filled, whatever it held: the read may overwrite any part of it.
    pub(crate) fn write_target(&self, group: usize, slot: u32) -> Result<SlotWrite, Error> {
        let (plan, filled, start) = self.locate(group, slot)?;
        self.filled[filled].store(false, Ordering::Release);
        // SAFETY: the slot's record bytes, inside the region.
        let ptr = unsafe { NonNull::new_unchecked(self.base.as_ptr().add(start)) };
        Ok(SlotWrite {
            ptr,
            len: plan.record_bytes,
            filled,
        })
    }

    /// Marks slot `slot` of group `group` unfilled: the bank gave it to another expert, so the
    /// record in it is nobody's any more.
    pub(crate) fn unfill(&self, group: usize, slot: u32) -> Result<(), Error> {
        let (_, filled, _) = self.locate(group, slot)?;
        self.filled[filled].store(false, Ordering::Release);
        Ok(())
    }

    /// Marks slot number `filled` (a write target's) filled: its whole record landed.
    pub(crate) fn land(&self, filled: usize) {
        self.filled[filled].store(true, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aligned::page_size;
    use fwe_core::expert_bank::{BankGroupLayout, Routing};
    use fwe_formats::expert_store::STORE_ALIGN;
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
    fn a_slot_stride_off_the_page_is_refused() -> TestResult {
        let page = page_64k()?;
        let small = BankGroupLayout::new(vec![0, 1, 2, 3], 4080, 4096)?;
        // A record of one 4 KiB page, at a 4 KiB slot alignment: its stride is off the page.
        let refused = plan(1 << 20, 4096, page, vec![small.clone()]);
        assert!(
            matches!(&refused, Err(Error::SlotStrideOffPage { stride, page: need }) if *stride == 4096 && *need == page.bytes()),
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
        let page_4k = PageSize::from_bytes(usize::try_from(STORE_ALIGN)?)?;
        let layout = plan(1 << 20, 4096, page_4k, vec![small])?;
        assert_eq!(layout.groups()[0].stride(), usize::try_from(STORE_ALIGN)?);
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
            matches!(&refused, Err(Error::RegionPage { planned, system: actual }) if *planned == other.bytes() && *actual == system.bytes()),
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
        let region = BankRegion::allocate(&layout, MemoryLock::Unlocked)?;
        assert_eq!(region.layout(), &layout);
        assert!(matches!(
            region.is_filled(0, 0),
            Err(Error::NoSuchSlot { group: 0, slot: 0 })
        ));
        assert!(matches!(
            region.record(0, 0),
            Err(Error::NoSuchSlot { group: 0, slot: 0 })
        ));
        Ok(())
    }

    #[test]
    fn a_slot_is_filled_only_once_its_read_lands() -> TestResult {
        let page = page_size()?;
        let stride = u64::try_from(page.bytes())?.max(8192);
        let geometry = BankGeometry::plan(
            stride * 4,
            stride,
            Routing::new(1, 4, 2)?,
            vec![BankGroupLayout::new(vec![0], 8160, 8192)?],
        )?;
        let layout = RegionLayout::plan(&geometry, page)?;
        let region = BankRegion::allocate(&layout, MemoryLock::Locked)?;
        assert_eq!(layout.slots(), 3);
        assert!(!region.is_filled(0, 0)?);
        assert_eq!(region.record(0, 0)?, None);

        let write = region.write_target(0, 0)?;
        assert_eq!(write.len, 8192);
        // SAFETY: the target is the slot's own record bytes in the region, held alone here.
        unsafe { slice::from_raw_parts_mut(write.ptr.as_ptr(), write.len) }.fill(7);
        assert_eq!(region.record(0, 0)?, None, "bytes in a slot do not fill it");
        assert!(!region.is_filled(0, 0)?);
        region.land(write.filled);
        assert_eq!(region.record(0, 0)?, Some(&[7u8; 8192][..]));
        assert_eq!(region.record(0, 1)?, None, "the next slot is untouched");

        // The slot past the end is nobody's.
        assert!(matches!(
            region.write_target(0, 3),
            Err(Error::NoSuchSlot { group: 0, slot: 3 })
        ));
        assert!(matches!(
            region.write_target(1, 0),
            Err(Error::NoSuchSlot { group: 1, slot: 0 })
        ));

        // Given away, the slot is nobody's until a read lands in it again.
        region.unfill(0, 0)?;
        assert_eq!(region.record(0, 0)?, None);
        let again = region.write_target(0, 0)?;
        region.land(again.filled);
        assert_eq!(region.record(0, 0)?, Some(&[7u8; 8192][..]));

        // Filled now: a second read into it takes that away the moment the slot is that
        // read's target, before a byte is written, and gives it back only when the read lands.
        let third = region.write_target(0, 0)?;
        assert!(
            !region.is_filled(0, 0)?,
            "a filled slot stops reading as filled once a read targets it"
        );
        assert_eq!(region.record(0, 0)?, None);
        // SAFETY: the target is the slot's own record bytes in the region, held alone here.
        let bytes = unsafe { slice::from_raw_parts_mut(third.ptr.as_ptr(), third.len) };
        bytes[..4].fill(9);
        assert_eq!(
            region.record(0, 0)?,
            None,
            "a half-written record does not read as filled"
        );
        region.land(third.filled);
        let mut landed = [7u8; 8192];
        landed[..4].fill(9);
        assert_eq!(region.record(0, 0)?, Some(&landed[..]));
        Ok(())
    }
}
