//! The store's bank: [`fwe_core::expert_bank::ExpertBank`] decides which slot holds which
//! record, [`BankRegion`] holds the records, and the reads that land them go through
//! [`ReadPool`].
//!
//! Two steps serve a routing. A [`StoreBank::lookup`] applies the selection to the bank the way
//! [`ExpertBank::select`] does and says what came out: the selected experts whose records are
//! in their slots ([`Resident`]), and those that must be read before anything uses them
//! ([`Miss`]), each with the slot it lands in and where its record sits in the store file. A
//! [`StoreBank::fill`] reads every miss that has a slot.
//!
//! A slot counts as filled only once a whole record landed in it. The bank assigns a slot to an
//! expert when it plans, before anything was read into it, so the store's bank keeps that
//! distinction itself. A planned slot stops being filled the moment the bank gives it to
//! another expert; a slot the bank assigned but no read landed in is a miss again at the next
//! lookup; and only a [`Resident`] has bytes to read.

use std::num::NonZeroUsize;
use std::sync::{Mutex, PoisonError};

use fwe_core::expert_bank::{
    BankError, BankGeometry, BankGroupLayout, EvictionPolicy, ExpertBank, Routing, RoutingKind,
    Selection,
};
use fwe_formats::expert_store::StoreLayout;

use crate::aligned::page_size;
use crate::error::Error;
use crate::file::RecordSource;
use crate::pool::{FillSink, ReadJob, ReadPool};
use crate::region::{BankRegion, MemoryLock, RegionLayout};

/// The bank groups of a store: the layers whose records share one layout (the same payload and
/// the same record size) share one group, the groups in the order of their first layer.
pub fn groups_of(layout: &StoreLayout) -> Result<Vec<BankGroupLayout>, Error> {
    let mut groups: Vec<(u64, u64, Vec<u32>)> = Vec::new();
    for layer in layout.layers() {
        let payload = layer.payload_bytes();
        let record = layer.record_size();
        match groups
            .iter_mut()
            .find(|(p, r, _)| *p == payload && *r == record)
        {
            Some((_, _, layers)) => layers.push(layer.layer()),
            None => groups.push((payload, record, vec![layer.layer()])),
        }
    }
    groups
        .into_iter()
        .map(|(payload, record, layers)| Ok(BankGroupLayout::new(layers, payload, record)?))
        .collect()
}

/// A selected expert whose record is in its slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Resident {
    pub expert: u32,
    pub slot: u32,
}

/// A selected expert whose record must be read before anything uses it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Miss {
    pub expert: u32,
    /// The bank slot the record lands in, or `None` when the lookup only looked the bank up or
    /// the layer's group is uncached: the record then lands outside the bank, and `offset` says
    /// where it comes from.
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

/// The store's bank: the core bank's decisions, the region their records live in, and the reads
/// that land them.
#[derive(Debug)]
pub struct StoreBank {
    bank: ExpertBank,
    geometry: BankGeometry,
    region: BankRegion,
    pool: ReadPool,
    layout: StoreLayout,
    /// Per model layer: the group its slots belong to, or `None` for a layer the store lacks.
    group_of_layer: Vec<Option<usize>>,
    /// Scratch of the steps, sized for one layer's experts: the distinct ids of a lookup, the
    /// jobs of a fill and the flags they land.
    distinct: Vec<u32>,
    jobs: Vec<ReadJob>,
    targets: Vec<usize>,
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
            region,
            pool,
            layout: layout.clone(),
            group_of_layer,
            distinct: Vec::with_capacity(n_expert),
            jobs: Vec::with_capacity(n_expert),
            targets: Vec::with_capacity(n_expert),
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

    /// The core bank, for asking what it assigned to which slot.
    #[must_use]
    pub fn expert_bank(&self) -> &ExpertBank {
        &self.bank
    }

    /// The region the records live in.
    #[must_use]
    pub fn region(&self) -> &BankRegion {
        &self.region
    }

    /// The record in slot `slot` of `layer`, or `None` until a whole record landed in it.
    pub fn record(&self, layer: u32, slot: u32) -> Result<Option<&[u8]>, Error> {
        self.region.record(self.group_of(layer)?, slot)
    }

    /// Applies the experts `ids` that `layer` selected on the path `kind`, the way the core
    /// bank does, and says what the selection found. Every miss of a decode path has a slot and
    /// a [`StoreBank::fill`] reads it; a lookup that only looked the bank up, or a layer whose
    /// group is uncached, leaves every miss outside the bank, with its record's offset.
    pub fn lookup(
        &mut self,
        lookup: &mut Lookup,
        layer: u32,
        kind: RoutingKind,
        ids: &[u32],
    ) -> Result<(), Error> {
        let group = self.group_of(layer)?;
        let Self {
            bank,
            region,
            layout,
            distinct,
            ..
        } = self;
        let selection = bank.select(layer, kind, ids)?;
        // A planned fill gives its slot to another expert: the record in it is nobody's now.
        if let Selection::Planned(plan) = &selection {
            for fill in plan.fills {
                region.unfill(group, fill.slot)?;
            }
        }
        lookup.start(layer);
        distinct.clear();
        distinct.extend_from_slice(ids);
        distinct.sort_unstable();
        distinct.dedup();
        for &expert in distinct.iter() {
            let offset = layout.record(layer, expert)?.offset();
            let slot = bank.resident_slot(layer, expert)?;
            match slot {
                Some(slot) if region.is_filled(group, slot)? => {
                    lookup.resident.push(Resident { expert, slot });
                }
                Some(slot) => lookup.misses.push(Miss {
                    expert,
                    slot: Some(slot),
                    offset,
                }),
                None => lookup.misses.push(Miss {
                    expert,
                    slot: None,
                    offset,
                }),
            }
        }
        Ok(())
    }

    /// Reads every miss of `lookup` that has a slot, into that slot. A read that fails is an
    /// error naming the record of the first failed job, and its slot stays unfilled; the other
    /// reads of the same fill land as they may. A lookup whose slots the bank gave away since
    /// is refused and reads nothing.
    pub fn fill(&mut self, source: &dyn RecordSource, lookup: &Lookup) -> Result<(), Error> {
        let layer = lookup.layer();
        let group = self.group_of(layer)?;
        let Self {
            bank,
            region,
            layout,
            pool,
            jobs,
            targets,
            ..
        } = self;
        jobs.clear();
        targets.clear();
        for miss in lookup.misses() {
            let Some(slot) = miss.slot else {
                continue;
            };
            let still_there = bank.resident_slot(layer, miss.expert)? == Some(slot)
                && layout.record(layer, miss.expert)?.offset() == miss.offset;
            if !still_there {
                return Err(Error::StaleLookup {
                    layer,
                    expert: miss.expert,
                    slot,
                });
            }
            let target = region.write_target(group, slot)?;
            targets.push(target.filled);
            // SAFETY: the target is a slot of this bank's region, which this call holds alone,
            // and `run` returns only once every read into it has ended.
            jobs.push(unsafe { ReadJob::new(layer, miss.expert, target.ptr, target.len) });
        }
        let failure = Failure::default();
        let landing = Landing {
            region,
            targets,
            failure: &failure,
        };
        pool.run(source, jobs, &landing);
        match failure.take() {
            Some((job, source)) => Err(Error::Read {
                layer,
                expert: jobs[job].expert(),
                source: Box::new(source),
            }),
            None => Ok(()),
        }
    }

    fn group_of(&self, layer: u32) -> Result<usize, Error> {
        self.group_of_layer
            .get(layer as usize)
            .copied()
            .flatten()
            .ok_or(Error::Bank(BankError::UnknownLayer(layer)))
    }
}

/// The failure of a fill, if one came: the job it came from, the lowest one first.
#[derive(Debug, Default)]
struct Failure(Mutex<Option<(usize, Error)>>);

impl Failure {
    fn keep(&self, job: usize, err: Error) {
        let mut first = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if first.as_ref().is_none_or(|&(seen, _)| job < seen) {
            *first = Some((job, err));
        }
    }

    fn take(&self) -> Option<(usize, Error)> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).take()
    }
}

/// What a fill's reads report back: a landed record fills its slot, a failed one is kept.
struct Landing<'a> {
    region: &'a BankRegion,
    targets: &'a [usize],
    failure: &'a Failure,
}

impl FillSink for Landing<'_> {
    fn report(&self, job: usize, result: Result<(), Error>) {
        match result {
            Ok(()) => self.region.land(self.targets[job]),
            Err(err) => self.failure.keep(job, err),
        }
    }
}
