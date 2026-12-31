//! The store's bank: [`fwe_core::expert_bank::ExpertBank`] decides which slot holds which
//! record and says when a record is resident, [`BankRegion`] holds the records, and the reads
//! that land them go through `ReadPool`.
//!
//! Two steps serve a routing. A [`StoreBank::lookup`] applies the selection to the bank the way
//! [`ExpertBank::select`] does and says what came out: the selected experts whose records are
//! resident ([`Resident`]), and those that must be read before anything uses them
//! ([`Miss`]), each with the slot it lands in and where its record sits in the store file. A
//! [`StoreBank::fill`] reads the misses that have a slot. Every record is handed to the core
//! bank the moment its read completes ([`ExpertBank::land`]), and a read that fails voids its
//! assignment ([`ExpertBank::void`]). The store's bank keeps no state of its own.

use std::num::NonZeroUsize;
use std::sync::{Mutex, PoisonError};

use fwe_core::expert_bank::{
    BankError, BankGeometry, BankGroupLayout, BankSnapshot, ChangedGroupLayers, EvictionPolicy,
    ExpertBank, Fill, PlannedRestore, Routing, RoutingKind,
};
use fwe_formats::expert_store::{ExpertMatrix, StoreLayout, StorePart};

use crate::aligned::page_size;
use crate::error::Error;
use crate::file::RecordSource;
use crate::pool::{FillSink, ReadJob, ReadPool};
use crate::region::{BankRegion, MemoryLock, RegionLayout};

/// The bank groups of a store: the layers whose records share one layout share one group, the
/// groups in the order of their first layer. One layout is the same three parts — their ggml
/// types and their byte sizes, gate included or absent — and the same record size, so two
/// layers whose byte sums coincide but whose per-matrix types differ never share a group.
pub fn groups_of(layout: &StoreLayout) -> Result<Vec<BankGroupLayout>, Error> {
    /// One group's record shape: the three parts' types and byte sizes, and the record size.
    type RecordShape = (Option<StorePart>, Option<StorePart>, Option<StorePart>, u64);
    let mut groups: Vec<(RecordShape, Vec<u32>)> = Vec::new();
    for layer in layout.layers() {
        let shape: RecordShape = (
            layer.part(ExpertMatrix::Gate),
            layer.part(ExpertMatrix::Up),
            layer.part(ExpertMatrix::Down),
            layer.record_size(),
        );
        match groups.iter_mut().find(|(known, _)| *known == shape) {
            Some((_, layers)) => layers.push(layer.layer()),
            None => groups.push((shape, vec![layer.layer()])),
        }
    }
    groups
        .into_iter()
        .map(|((gate, up, down, record), layers)| {
            let payload = gate.map_or(0, |part| part.bytes())
                + up.map_or(0, |part| part.bytes())
                + down.map_or(0, |part| part.bytes());
            Ok(BankGroupLayout::new(layers, payload, record)?)
        })
        .collect()
}

/// A selected expert whose record is resident.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Resident {
    pub expert: u32,
    pub slot: u32,
}

/// A selected expert whose record must be read before anything uses it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Miss {
    pub expert: u32,
    /// The bank slot the record lands in, or `None` when the expert holds no assignment: its
    /// layer's group is uncached, or no plan gave it a slot yet. The record then lands outside
    /// the bank, and `offset` says where it comes from.
    pub slot: Option<u32>,
    /// Byte offset of the record in the store file.
    pub offset: u64,
}

/// What one lookup found, filled in place: sized once for a layer's experts, so that a lookup
/// allocates nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lookup {
    layer: u32,
    resident: Vec<Resident>,
    misses: Vec<Miss>,
}

impl Lookup {
    /// Room for every expert of a layer, among residents and misses.
    #[must_use]
    pub fn with_capacity(n_expert: u32) -> Self {
        Self {
            layer: 0,
            resident: Vec::with_capacity(n_expert as usize),
            misses: Vec::with_capacity(n_expert as usize),
        }
    }

    /// The layer the lookup selected from.
    #[must_use]
    pub const fn layer(&self) -> u32 {
        self.layer
    }

    /// The selected experts whose records are in their slots.
    #[must_use]
    pub fn resident(&self) -> &[Resident] {
        &self.resident
    }

    /// The selected experts that must be read before anything uses them.
    #[must_use]
    pub fn misses(&self) -> &[Miss] {
        &self.misses
    }

    /// How many distinct experts the lookup selected.
    #[must_use]
    pub fn selected(&self) -> usize {
        self.resident.len() + self.misses.len()
    }

    fn start(&mut self, layer: u32) {
        self.layer = layer;
        self.resident.clear();
        self.misses.clear();
    }
}

/// What a fill read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Filled {
    /// Records read into their slots; when the fill returned `Ok`, all of them landed.
    pub read: usize,
    /// Misses that hold a slot but had landed since the lookup, so were not read again.
    pub skipped: usize,
}

/// The store's bank: the core bank's decisions and its landing state, the region their records
/// live in, and the reads that land them.
#[derive(Debug)]
pub struct StoreBank {
    bank: ExpertBank,
    geometry: BankGeometry,
    layout: StoreLayout,
    region: BankRegion,
    pool: ReadPool,
    /// Per model layer: the group its slots belong to, or `None` for a layer the store lacks.
    group_of_layer: Vec<Option<usize>>,
    /// Scratch of the steps, sized for one layer's experts: the distinct ids of a lookup, the
    /// reads of a fill and the fills they read.
    distinct: Vec<u32>,
    jobs: Vec<ReadJob>,
    fills: Vec<Fill>,
}

impl StoreBank {
    /// A bank over the store `layout`, sized by `budget_bytes`: the layers whose records share
    /// a layout share one group of slots of `slot_align` bytes, and every slot starts on a page
    /// (so the stride has to be a multiple of the page size). `routing` has to select among the
    /// store's experts. `threads` threads read a fill at once. The region's pages are made
    /// resident, and locked when `lock` says so.
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        layout: &StoreLayout,
        routing: Routing,
        budget_bytes: u64,
        slot_align: u64,
        policy: EvictionPolicy,
        lock: MemoryLock,
        threads: NonZeroUsize,
    ) -> Result<Self, Error> {
        if routing.n_expert() != layout.n_expert() {
            return Err(Error::ExpertCount {
                routing: routing.n_expert(),
                store: layout.n_expert(),
            });
        }
        let geometry = BankGeometry::plan(budget_bytes, slot_align, routing, groups_of(layout)?)?;
        let region_layout = RegionLayout::plan(&geometry, page_size()?)?;
        let mut group_of_layer = vec![None; routing.n_layer() as usize];
        for (group, plan) in geometry.groups().iter().enumerate() {
            for &layer in plan.layers() {
                let entry = group_of_layer
                    .get_mut(layer as usize)
                    .ok_or(Error::Bank(BankError::LayerOutOfRange(layer)))?;
                *entry = Some(group);
            }
        }
        let region = BankRegion::allocate(&region_layout, lock)?;
        let pool = ReadPool::new(threads)?;
        let n_expert = routing.n_expert() as usize;
        Ok(Self {
            bank: ExpertBank::new(&geometry, policy),
            geometry,
            layout: layout.clone(),
            region,
            pool,
            group_of_layer,
            distinct: Vec::with_capacity(n_expert),
            jobs: Vec::with_capacity(n_expert),
            fills: Vec::with_capacity(n_expert),
        })
    }

    /// The store's validated layout.
    #[must_use]
    pub fn layout(&self) -> &StoreLayout {
        &self.layout
    }

    /// The sized groups of the bank.
    #[must_use]
    pub fn geometry(&self) -> &BankGeometry {
        &self.geometry
    }

    /// The core bank, for asking what it assigned to which slot and what is resident.
    #[must_use]
    pub fn expert_bank(&self) -> &ExpertBank {
        &self.bank
    }

    /// Records whose slots the bank gave to other experts since it was opened, every group.
    #[must_use]
    pub fn evictions(&self) -> u64 {
        self.bank.evicted()
    }

    /// The region the records live in.
    #[must_use]
    pub fn region(&self) -> &BankRegion {
        &self.region
    }

    /// The record of `expert` of `layer` as the bank holds it, or `None` while the expert is
    /// not resident.
    pub fn record(&self, layer: u32, expert: u32) -> Result<Option<&[u8]>, Error> {
        let Some(slot) = self.bank.resident_slot(layer, expert)? else {
            return Ok(None);
        };
        Ok(Some(self.region.slot(self.group_of(layer)?, slot)?))
    }

    /// Applies the experts `ids` that `layer` selected on the path `kind`, the way the core
    /// bank does, and says what the selection found. A miss names the slot the bank assigned to
    /// the expert when it holds one, which every miss of a decode path does and a miss of a
    /// lookup that only looked the bank up may; a miss of an expert that holds no assignment
    /// lands outside the bank, with its record's offset.
    pub fn lookup(
        &mut self,
        lookup: &mut Lookup,
        layer: u32,
        kind: RoutingKind,
        ids: &[u32],
    ) -> Result<(), Error> {
        let Self {
            bank,
            layout,
            distinct,
            ..
        } = self;
        bank.select(layer, kind, ids)?;
        lookup.start(layer);
        distinct.clear();
        distinct.extend_from_slice(ids);
        distinct.sort_unstable();
        distinct.dedup();
        for &expert in distinct.iter() {
            let offset = layout.record(layer, expert)?.offset();
            let slot = match bank.resident_slot(layer, expert)? {
                Some(slot) => {
                    lookup.resident.push(Resident { expert, slot });
                    continue;
                }
                None => bank.assigned_slot(layer, expert)?,
            };
            lookup.misses.push(Miss {
                expert,
                slot,
                offset,
            });
        }
        Ok(())
    }

    /// Reads every miss of `lookup` that has a slot and has not landed, into that slot. Each
    /// record is landed in the core bank as its read completes. A read that fails is an error
    /// naming the record of the first failed read; its assignment is voided, so its slot is
    /// free again, and the other reads of the same fill land as they may. A lookup whose slots
    /// the bank gave away since is refused and reads nothing. Returns what it read.
    pub fn fill(&mut self, source: &dyn RecordSource, lookup: &Lookup) -> Result<Filled, Error> {
        let layer = lookup.layer();
        let group = self.group_of(layer)?;
        let Self {
            bank,
            region,
            pool,
            layout,
            jobs,
            fills,
            ..
        } = self;
        fills.clear();
        let mut filled = Filled::default();
        for miss in lookup.misses() {
            let Some(slot) = miss.slot else {
                continue;
            };
            // The lookup has to describe the bank now: its slot is where the expert is
            // assigned, and its offset is where the record is.
            let current = bank.assigned_slot(layer, miss.expert)? == Some(slot)
                && layout.record(layer, miss.expert)?.offset() == miss.offset;
            if !current {
                return Err(Error::StaleLookup {
                    layer,
                    expert: miss.expert,
                    slot,
                });
            }
            // A record that landed since the lookup (a fill tried again) is not read twice.
            if bank.resident_slot(layer, miss.expert)?.is_some() {
                filled.skipped += 1;
                continue;
            }
            fills.push(Fill {
                expert: miss.expert,
                slot,
            });
        }
        filled.read = fills.len();
        let failure = Failure::default();
        read_fills(
            ReadPlan {
                bank,
                group,
                layer,
                fills,
            },
            region,
            pool,
            source,
            jobs,
            &failure,
        )?;
        // Every read that did not land voids its assignment: the expert is not resident and
        // the slot is free again.
        for fill in fills.iter() {
            if bank.resident_slot(layer, fill.expert)? != Some(fill.slot) {
                bank.void(layer, fill)?;
            }
        }
        match failure.take() {
            Some((job, source)) => Err(Error::Read {
                layer,
                expert: fills[job].expert,
                source: Box::new(source),
            }),
            None => Ok(filled),
        }
    }

    fn group_of(&self, layer: u32) -> Result<usize, Error> {
        self.group_of_layer
            .get(layer as usize)
            .copied()
            .flatten()
            .ok_or(Error::Bank(BankError::UnknownLayer(layer)))
    }

    /// Slots across every group that hold a landed record right now.
    #[must_use]
    pub fn resident_records(&self) -> u64 {
        self.bank.resident_records()
    }

    /// Host bytes the memory valve could still free from the bank, down to `floor_pct` of
    /// every group's slots: an upper bound, since protected and busy slots are counted too.
    pub fn releasable_bytes(&self, floor_pct: u8) -> Result<u64, Error> {
        Ok(self.bank.releasable_bytes(&self.geometry, floor_pct)?)
    }

    /// Slots the memory valve has released and not re-armed yet.
    #[must_use]
    pub fn parked_slots(&self) -> u64 {
        self.bank.parked_slots()
    }

    /// Slots of `layer`'s group a plan can hand out right now: the group's slots minus the
    /// ones the valve parked.
    pub fn usable_slots(&self, layer: u32) -> Result<usize, Error> {
        Ok(self.bank.usable_slots(layer)?)
    }

    /// Keeps every released slot behind the resident records in its group's recency list, so
    /// victim selection never reaches one.
    pub fn pin_parked_to_tail(&mut self) {
        self.bank.pin_parked_to_tail();
    }

    /// Releases the least recently used resident slots of every group until `want_bytes` are
    /// freed, down to `floor_pct` of every group's slots, and gives the whole pages of the
    /// contiguous released runs back to the kernel. A released record is dropped whole, not
    /// evicted: it becomes a miss the bank refills from the store.
    pub fn valve_release(
        &mut self,
        want_bytes: u64,
        floor_pct: u8,
    ) -> Result<ValveReleaseReport, Error> {
        let released = self
            .bank
            .release_slots(&self.geometry, want_bytes, floor_pct)?;
        let mut report = ValveReleaseReport {
            slots_released: 0,
            freed_bytes: 0,
            dropped_bytes: 0,
        };
        for (group, victims) in released {
            let stride = self.geometry.groups()[group].slot_stride();
            report.slots_released += victims.len();
            report.freed_bytes = report
                .freed_bytes
                .saturating_add(u64::try_from(victims.len())?.saturating_mul(stride));
            for (first, last) in contiguous_runs(&victims) {
                match self.region.drop_slot_pages(group, first, last) {
                    Ok(dropped) => report.dropped_bytes += dropped,
                    Err(err) => {
                        eprintln!(
                            "expert store: memory valve: dropping pages of group {group} slots {first}-{last} failed: {err}"
                        );
                    }
                }
            }
        }
        Ok(report)
    }

    /// Claims parked slots for re-arming (at most `max_slots` across all groups and at most
    /// `budget_bytes` worth, most recently released first) while keeping them parked, and
    /// returns a [`ClaimedRearm`] token carrying the claimed slots and a cloned [`BankRegion`]
    /// handle so [`ClaimedRearm::take_pages`] can restore their page lock outside the caller's
    /// bank mutex before [`Self::finish_valve_rearm`] unparks them.
    pub fn begin_valve_rearm(
        &mut self,
        budget_bytes: u64,
        max_slots: usize,
    ) -> Result<ClaimedRearm, Error> {
        let slots = self
            .bank
            .begin_rearm_slots(&self.geometry, budget_bytes, max_slots)?;
        Ok(ClaimedRearm {
            slots,
            region: self.region.clone(),
        })
    }

    /// Unparks and demotes to the head of each group's recency list the slots inside
    /// `claimed` after [`ClaimedRearm::take_pages`] completes.
    pub fn finish_valve_rearm(&mut self, claimed: ClaimedRearm) -> Result<ValveRearmReport, Error> {
        let ClaimedRearm { slots, region } = claimed;
        drop(region);
        self.bank.finish_rearm_slots(&self.geometry, &slots)?;
        let mut report = ValveRearmReport {
            slots_rearmed: 0,
            rearmed_bytes: 0,
        };
        for (group, group_slots) in &slots {
            let stride = self.geometry.groups()[*group].slot_stride();
            report.slots_rearmed += group_slots.len();
            report.rearmed_bytes = report
                .rearmed_bytes
                .saturating_add(u64::try_from(group_slots.len())?.saturating_mul(stride));
        }
        Ok(report)
    }

    /// Rolls back [`Self::begin_valve_rearm`], returning claimed slots to `released_order`
    /// still parked if [`ClaimedRearm::take_pages`] fails.
    pub fn abort_valve_rearm(&mut self, claimed: ClaimedRearm) -> Result<(), Error> {
        let ClaimedRearm { slots, region } = claimed;
        drop(region);
        Ok(self.bank.abort_rearm_slots(&self.geometry, &slots)?)
    }

    /// Re-arms parked slots, at most `max_slots` of them and at most `budget_bytes` worth
    /// (the most recently released first), and restores the page lock on the contiguous runs
    /// before unparking them.
    pub fn valve_rearm(
        &mut self,
        budget_bytes: u64,
        max_slots: usize,
    ) -> Result<ValveRearmReport, Error> {
        let claimed = self.begin_valve_rearm(budget_bytes, max_slots)?;
        if claimed.is_empty() {
            return Ok(ValveRearmReport {
                slots_rearmed: 0,
                rearmed_bytes: 0,
            });
        }
        if let Err(err) = claimed.take_pages() {
            let _ = self.abort_valve_rearm(claimed);
            return Err(err);
        }
        self.finish_valve_rearm(claimed)
    }

    /// What the bank holds that a snapshot can carry: every landed resident record of every
    /// group, in each group's recency order, keyed by the global logical key
    /// `model_layer * n_expert + expert`, for the store this bank was opened on.
    pub fn capture_snapshot(&self) -> Result<BankSnapshot, Error> {
        Ok(self
            .bank
            .capture_snapshot(&self.geometry, self.layout.total_bytes())?)
    }

    /// Takes `snapshot`'s state: the bank plans which slot holds which record (starting
    /// cold), then every planned record is read from `source` into its slot in batches of at
    /// most [`RESTORE_BATCH`] and landed as its read completes. If any read fails, the bank
    /// is left cold — zero assigned or resident slots remain — because a slot placed whose
    /// record did not land would be served as an expert.
    pub fn restore_snapshot(
        &mut self,
        source: &dyn RecordSource,
        snapshot: &BankSnapshot,
    ) -> Result<RestoredSnapshot, Error> {
        const RESTORE_BATCH: usize = 1024;
        let plan =
            self.bank
                .plan_snapshot_restore(&self.geometry, self.layout.total_bytes(), snapshot)?;
        let record_bytes: Vec<u64> = self
            .geometry
            .groups()
            .iter()
            .map(|group| group.record_bytes())
            .collect();
        let failure = Failure::default();
        let Self {
            bank,
            region,
            pool,
            jobs,
            ..
        } = self;
        let (mut records, mut bytes) = (0usize, 0u64);
        for (gi, planned) in plan.groups.iter().enumerate() {
            if planned.is_empty() {
                continue;
            }
            let record = record_bytes[gi];
            for start in (0..planned.len()).step_by(RESTORE_BATCH) {
                let end = (start + RESTORE_BATCH).min(planned.len());
                let slice = &planned[start..end];
                if let Err(err) = build_group_jobs(
                    region,
                    gi,
                    slice.len(),
                    |idx| {
                        let item = &slice[idx];
                        (
                            item.layer,
                            Fill {
                                expert: item.expert,
                                slot: item.slot,
                            },
                        )
                    },
                    jobs,
                ) {
                    bank.reset_cold();
                    return Err(err);
                }
                pool.run(
                    source,
                    jobs,
                    &RestoreLanding {
                        bank,
                        planned: slice,
                        failure: &failure,
                    },
                );
                if let Some((job, err)) = failure.take() {
                    bank.reset_cold();
                    return Err(Error::Read {
                        layer: slice[job].layer,
                        expert: slice[job].expert,
                        source: Box::new(err),
                    });
                }
            }
            records = records.saturating_add(planned.len());
            bytes = bytes.saturating_add(record.saturating_mul(planned.len() as u64));
        }
        Ok(RestoredSnapshot {
            records,
            bytes,
            changed_groups: plan.changed_groups,
        })
    }
}

/// What a snapshot restore landed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoredSnapshot {
    /// Records read into their slots; all of them landed when the restore returned `Ok`.
    pub records: usize,
    /// Bytes the records weigh.
    pub bytes: u64,
    /// Groups whose layer count changed between the save and the restore.
    pub changed_groups: Vec<ChangedGroupLayers>,
}

/// What a valve release released: slots taken out of the cache, the slot bytes that freed,
/// and the bytes actually given back to the kernel (whole pages only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValveReleaseReport {
    pub slots_released: usize,
    pub freed_bytes: u64,
    pub dropped_bytes: u64,
}

/// Parked slots claimed by [`StoreBank::begin_valve_rearm`] whose page locks can be restored
/// outside the bank mutex before [`StoreBank::finish_valve_rearm`] unparks them.
#[derive(Debug)]
pub struct ClaimedRearm {
    slots: Vec<(usize, Vec<u32>)>,
    region: BankRegion,
}

impl ClaimedRearm {
    /// Whether no parked slots fit the re-arm budget.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Re-locks the contiguous slot runs claimed for re-arming without holding a bank mutex.
    pub fn take_pages(&self) -> Result<(), Error> {
        for (group, slots) in &self.slots {
            for (first, last) in contiguous_runs(slots) {
                self.region.take_slot_pages(*group, first, last)?;
            }
        }
        Ok(())
    }
}

/// What a valve re-arm brought back: slots unparked and the slot bytes they weigh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValveRearmReport {
    pub slots_rearmed: usize,
    pub rearmed_bytes: u64,
}

/// Coalesces an ascending slot list into contiguous inclusive runs.
fn contiguous_runs(slots: &[u32]) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &slot in slots {
        match runs.last_mut() {
            Some((_, last)) if *last + 1 == slot => *last = slot,
            _ => runs.push((slot, slot)),
        }
    }
    runs
}

/// What a restore's reads report back: a record that landed fills its slot, a read that
/// failed is kept.
struct RestoreLanding<'a> {
    bank: &'a ExpertBank,
    planned: &'a [PlannedRestore],
    failure: &'a Failure,
}

impl FillSink for RestoreLanding<'_> {
    fn report(&self, job: usize, result: Result<(), Error>) {
        let item = &self.planned[job];
        let fill = Fill {
            expert: item.expert,
            slot: item.slot,
        };
        match result {
            Ok(()) => {
                if let Err(err) = self.bank.land(item.layer, &fill) {
                    self.failure.keep(job, err.into());
                }
            }
            Err(err) => self.failure.keep(job, err),
        }
    }
}

/// What one fill reads: the fills of a layer, the group their slots belong to, and the bank
/// they land in.
#[derive(Debug)]
pub(crate) struct ReadPlan<'a> {
    pub(crate) bank: &'a ExpertBank,
    pub(crate) group: usize,
    pub(crate) layer: u32,
    pub(crate) fills: &'a [Fill],
}

/// The failed read of a fill, if one came: the job it came from, the lowest one first.
#[derive(Debug, Default)]
pub(crate) struct Failure(Mutex<Option<(usize, Error)>>);

impl Failure {
    fn keep(&self, job: usize, err: Error) {
        let mut first = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if first.as_ref().is_none_or(|&(seen, _)| job < seen) {
            *first = Some((job, err));
        }
    }

    pub(crate) fn take(&self) -> Option<(usize, Error)> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).take()
    }
}

/// What a fill's reads report back: a record that landed fills its slot, a read that failed is
/// kept.
struct Landing<'a> {
    bank: &'a ExpertBank,
    layer: u32,
    fills: &'a [Fill],
    failure: &'a Failure,
}

impl FillSink for Landing<'_> {
    fn report(&self, job: usize, result: Result<(), Error>) {
        match result {
            Ok(()) => {
                if let Err(err) = self.bank.land(self.layer, &self.fills[job]) {
                    self.failure.keep(job, err.into());
                }
            }
            Err(err) => self.failure.keep(job, err),
        }
    }
}

/// Builds `count` non-overlapping [`ReadJob`]s into `jobs` for slots of `group` inside
/// `region`. Every item comes from one group's plan (where no slot is assigned twice), and
/// the caller holds `region` exclusively until `pool.run` finishes all reads into it.
fn build_group_jobs(
    region: &mut BankRegion,
    group: usize,
    count: usize,
    mut at: impl FnMut(usize) -> (u32, Fill),
    jobs: &mut Vec<ReadJob>,
) -> Result<(), Error> {
    jobs.clear();
    for idx in 0..count {
        let (layer, fill) = at(idx);
        let (ptr, len) = region.slot_ptr_mut(group, fill.slot)?;
        // SAFETY: the job's destination is this slot alone inside `region`, which the caller
        // holds exclusively until `pool.run` returns (after every read into it has ended).
        // Every item comes from one group's plan, and the bank gives no slot twice in a plan,
        // so no two jobs overlap.
        jobs.push(unsafe { ReadJob::new(layer, fill.expert, ptr, len) });
    }
    Ok(())
}

/// Reads every fill's record from `source` into its slot and lands it in the bank as its read
/// completes. Nothing is left in flight when this returns.
pub(crate) fn read_fills(
    read: ReadPlan<'_>,
    region: &mut BankRegion,
    pool: &mut ReadPool,
    source: &dyn RecordSource,
    jobs: &mut Vec<ReadJob>,
    failure: &Failure,
) -> Result<(), Error> {
    build_group_jobs(
        region,
        read.group,
        read.fills.len(),
        |idx| (read.layer, read.fills[idx]),
        jobs,
    )?;
    pool.run(
        source,
        jobs,
        &Landing {
            bank: read.bank,
            layer: read.layer,
            fills: read.fills,
            failure,
        },
    );
    Ok(())
}
