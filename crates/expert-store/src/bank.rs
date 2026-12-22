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
use std::ptr::NonNull;
use std::sync::{Mutex, PoisonError};

use fwe_core::expert_bank::{
    BankError, BankGeometry, BankGroupLayout, EvictionPolicy, ExpertBank, Fill, Routing,
    RoutingKind,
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
    jobs.clear();
    for fill in read.fills {
        let slot = region.slot_mut(read.group, fill.slot)?;
        let len = slot.len();
        // SAFETY: the job's destination is this slot alone, a part of the region this call
        // holds alone until the pool returns, which is only after every read into it ended.
        // The fills are one plan's, and the bank gives no slot twice in a plan, so no two jobs
        // overlap.
        jobs.push(unsafe {
            ReadJob::new(
                read.layer,
                fill.expert,
                NonNull::from(slot).cast::<u8>(),
                len,
            )
        });
    }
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
