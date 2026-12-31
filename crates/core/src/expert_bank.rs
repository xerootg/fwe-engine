//! The expert bank: a fixed set of host slots that hold routed-expert records read from the
//! expert store, and the policy that decides which record each slot holds.
//!
//! The bank is the fork's MoE cache (`src/llama-moe-cache.cpp`, `moe_cache_lru` and the group
//! sizing in `llama_moe_cache::impl`), ported so its decisions are the same slot for slot:
//!
//! - **Groups.** Layers whose records share one layout share one group of slots, and a key is a
//!   `(layer, expert)` pair. The byte budget is split among the groups by their share of the
//!   model's expert bytes, so every group caches the same fraction of its experts.
//! - **Slots.** Byte stride: a slot is the record rounded up to the slot alignment (4 KiB pages,
//!   or 2 MiB when the bank sits on huge pages), never padded further to a quant block size.
//!   A cached group of `n` slots (`n > 0`) takes `stride * (n + 1)` bytes: one slot past the end
//!   stays free for kernels that read beyond the last expert. A group whose budget share fits
//!   fewer than `n_used` slots gets `n_slots == 0` (uncached) and takes zero region bytes.
//! - **Recency.** Every group keeps its slots in one list, least recently used first. A hit moves
//!   its slot to the tail; a planned slot goes to the tail.
//! - **Landing.** A plan gives a miss a slot, and the expert is resident there only once its
//!   record landed ([`ExpertBank::land`]). Until then the slot is the expert's to be read into: a
//!   later plan that selects the expert reads it into the same slot again, and no other expert
//!   takes the slot. A read that fails voids the assignment ([`ExpertBank::void`]): the slot is
//!   free again and is the next one a plan uses.
//! - **Eviction.** [`EvictionPolicy::Lru`] takes the head, and a hit buys a resident expert up to
//!   `second_chance` reprieves (spent one at a time at the head: the count drops and the slot
//!   moves to the tail). [`EvictionPolicy::Lfu`] takes the eligible slot with the lowest decayed
//!   use frequency, ties going to the least recently used. Frequencies grow by `2^(t / h)` per
//!   planned use and are rescaled by `2^(-t / h)` whenever the clock `t` (unique ids planned since
//!   the last rescale) reaches the half-life `h`. Under LFU the fork's second-chance counter is
//!   kept but never read by the victim search, so LFU has no second-chance parameter here. Every
//!   slot the bank gives to another expert's record is counted ([`ExpertBank::evictions`]).
//! - **Protection.** The experts selected in the last four distinct cached layers looked up may
//!   still be read by the accelerator, so LFU never evicts them ([`ExpertBank::select`]). A
//!   consumer that applies its plan before it plans again ([`RoutingKind::Applied`]) protects
//!   nothing, and no plan of its own is refused once it fits the group's slots.
//! - **Scan resistance.** A plan with `promote == false` (a prefill batch) into a full group
//!   leaves the hits where they are and parks its fills at the head, so a long prompt does not
//!   evict the working set of the generation that follows.
//!
//! Plans reuse buffers sized at construction; planning allocates nothing. The snapshot
//! restore's [`ExpertBank::plan_snapshot_restore`] is the exception: it runs once at startup
//! and allocates for the plan it hands back.
//!
//! The one operation that decides is [`ExpertBank::select`], which applies a selection the way
//! the fork's cache does for the path that made it (protect, then plan or look up), so the order
//! the protection window depends on cannot be skipped. Beside it stand the two transitions of a
//! planned fill, [`ExpertBank::land`] and [`ExpertBank::void`], and the queries.
//!
//! Not part of the bank here, because the fork drives them from outside the planner and the
//! store's I/O and memory work owns them: slots a speculative read holds busy (and the
//! prediction plans and reclaims that make them), the prefill lookahead's plans with a skipped
//! layer, experts a remote tier takes out of a plan, the accelerator-memory tier's exchanges,
//! the self-prefetch's untraced early plan of a layer's own experts, the switch that makes
//! every prefill fill promote, and the protection-window moves of prediction lookups. The
//! memory valve's slot arithmetic is here ([`ExpertBank::release_slots`],
//! [`ExpertBank::rearm_slots`]); giving the released pages back to the kernel is the store
//! region's. Slots always use byte stride; the fork's block-padded stride (byte stride off)
//! is not offered.

use core::fmt;
use core::num::NonZeroU32;
use core::sync::atomic::{AtomicBool, Ordering};

const NIL: u32 = u32::MAX;

/// How many distinct layers the protection window covers.
pub const PROTECTED_LAYERS: usize = 4;

/// Victim choice of a group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvictionPolicy {
    /// Least recently used; each hit earns up to `second_chance` reprieves at the head.
    Lru { second_chance: u8 },
    /// Least frequently used with exponential decay; `half_life` counts planned unique ids.
    Lfu { half_life: NonZeroU32 },
}

/// The routing the bank serves: layer ids are below `n_layer`, expert ids below `n_expert`, and
/// one token selects `n_used` experts per layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Routing {
    n_layer: u32,
    n_expert: u32,
    n_used: u32,
}

impl Routing {
    /// Every `(layer, expert)` key must fit below `u32::MAX`, the bank's empty marker.
    pub fn new(n_layer: u32, n_expert: u32, n_used: u32) -> Result<Self, BankError> {
        let keys = u64::from(n_layer) * u64::from(n_expert);
        if n_layer == 0
            || n_expert == 0
            || n_used == 0
            || n_used > n_expert
            || keys >= u64::from(NIL)
        {
            return Err(BankError::BadRouting {
                n_layer,
                n_expert,
                n_used,
            });
        }
        Ok(Self {
            n_layer,
            n_expert,
            n_used,
        })
    }

    #[must_use]
    pub const fn n_layer(&self) -> u32 {
        self.n_layer
    }

    #[must_use]
    pub const fn n_expert(&self) -> u32 {
        self.n_expert
    }

    #[must_use]
    pub const fn n_used(&self) -> u32 {
        self.n_used
    }
}

/// The record layout of one group: its layers and the bytes of one expert.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BankGroupLayout {
    layers: Vec<u32>,
    payload_bytes: u64,
    record_bytes: u64,
}

impl BankGroupLayout {
    /// `payload_bytes` is the expert's tensor bytes (what the model holds), `record_bytes` the
    /// store record that carries them (payload plus the store's own padding).
    pub fn new(layers: Vec<u32>, payload_bytes: u64, record_bytes: u64) -> Result<Self, BankError> {
        if layers.is_empty() {
            return Err(BankError::EmptyGroup);
        }
        if payload_bytes == 0 || record_bytes < payload_bytes {
            return Err(BankError::BadRecord {
                payload_bytes,
                record_bytes,
            });
        }
        Ok(Self {
            layers,
            payload_bytes,
            record_bytes,
        })
    }

    #[must_use]
    pub fn layers(&self) -> &[u32] {
        &self.layers
    }

    /// The expert's tensor bytes.
    #[must_use]
    pub const fn payload_bytes(&self) -> u64 {
        self.payload_bytes
    }

    /// The store record that carries an expert's bytes.
    #[must_use]
    pub const fn record_bytes(&self) -> u64 {
        self.record_bytes
    }
}

/// One group as sized by [`BankGeometry::plan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupGeometry {
    layers: Vec<u32>,
    record_bytes: u64,
    slot_stride: u64,
    budget_bytes: u64,
    n_slots: u32,
}

impl GroupGeometry {
    #[must_use]
    pub fn layers(&self) -> &[u32] {
        &self.layers
    }

    #[must_use]
    pub const fn record_bytes(&self) -> u64 {
        self.record_bytes
    }

    /// Bytes between two slots.
    #[must_use]
    pub const fn slot_stride(&self) -> u64 {
        self.slot_stride
    }

    /// The group's share of the bank budget.
    #[must_use]
    pub const fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    #[must_use]
    pub const fn n_slots(&self) -> u32 {
        self.n_slots
    }

    /// Whether the group holds bank slots (`n_slots > 0`).
    #[must_use]
    pub const fn is_cached(&self) -> bool {
        self.n_slots > 0
    }

    /// Bytes the group's region takes: zero when uncached (`n_slots == 0`), otherwise its
    /// slots plus the one free slot past the end.
    #[must_use]
    pub const fn region_bytes(&self) -> u64 {
        if self.n_slots == 0 {
            0
        } else {
            self.slot_stride * (self.n_slots as u64 + 1)
        }
    }
}

/// The sized groups of a bank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BankGeometry {
    routing: Routing,
    groups: Vec<GroupGeometry>,
}

impl BankGeometry {
    /// Splits `budget_bytes` among `layouts` by their share of the expert bytes and gives each
    /// group as many slots as fit, at most one per `(layer, expert)`.
    ///
    /// `slot_align` must be a power of two. A group whose budget share fits fewer slots than the
    /// `n_used` experts one token selects in a layer cannot serve a token from the bank and gets
    /// `n_slots == 0` (uncached), matching the fork's group sizing.
    pub fn plan(
        budget_bytes: u64,
        slot_align: u64,
        routing: Routing,
        layouts: Vec<BankGroupLayout>,
    ) -> Result<Self, BankError> {
        if !slot_align.is_power_of_two() {
            return Err(BankError::BadAlignment(slot_align));
        }
        let (n_expert, n_used) = (routing.n_expert, routing.n_used);
        let mut seen: Vec<u32> = Vec::new();
        for layout in &layouts {
            for &layer in &layout.layers {
                if layer >= routing.n_layer {
                    return Err(BankError::LayerOutOfRange(layer));
                }
                if seen.contains(&layer) {
                    return Err(BankError::LayerInTwoGroups(layer));
                }
                seen.push(layer);
            }
        }
        let host_bytes = |layout: &BankGroupLayout| -> Result<u64, BankError> {
            u64::try_from(layout.layers.len())
                .ok()
                .and_then(|n| n.checked_mul(u64::from(n_expert)))
                .and_then(|n| n.checked_mul(layout.payload_bytes))
                .ok_or(BankError::SizeOverflow)
        };
        let mut total: u64 = 0;
        for layout in &layouts {
            total = total
                .checked_add(host_bytes(layout)?)
                .ok_or(BankError::SizeOverflow)?;
        }
        let mut groups = Vec::with_capacity(layouts.len());
        for layout in layouts {
            // The fork's arithmetic: (size_t) ((double) size * group bytes / all bytes).
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            #[allow(clippy::cast_sign_loss)]
            let budget = (budget_bytes as f64 * host_bytes(&layout)? as f64 / total as f64) as u64;
            let slot_stride = layout
                .record_bytes
                .checked_next_multiple_of(slot_align)
                .ok_or(BankError::SizeOverflow)?;
            let max_slots = u64::try_from(layout.layers.len())
                .ok()
                .and_then(|n| n.checked_mul(u64::from(n_expert)))
                .ok_or(BankError::SizeOverflow)?;
            // n slots fit when stride * (n + 1) <= budget; the stride is a multiple of the
            // alignment, so the region needs no rounding of its own.
            let fit = (budget / slot_stride).saturating_sub(1).min(max_slots);
            let fit = u32::try_from(fit).map_err(|_| BankError::SizeOverflow)?;
            let n_slots = if fit < n_used { 0 } else { fit };
            groups.push(GroupGeometry {
                layers: layout.layers,
                record_bytes: layout.record_bytes,
                slot_stride,
                budget_bytes: budget,
                n_slots,
            });
        }
        Ok(Self { routing, groups })
    }

    #[must_use]
    pub fn groups(&self) -> &[GroupGeometry] {
        &self.groups
    }

    #[must_use]
    pub const fn routing(&self) -> Routing {
        self.routing
    }
}

/// A miss given a slot: the caller reads `expert`'s record into `slot` and lands the fill with
/// [`ExpertBank::land`], or voids it with [`ExpertBank::void`] when the read fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fill {
    pub expert: u32,
    pub slot: u32,
}

/// The outcome of one plan, borrowed from the bank until the next plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FillPlan<'a> {
    /// Distinct experts the ids selected.
    pub selected: usize,
    /// Of those, already resident.
    pub hits: usize,
    /// Slot assignments of the misses, in ascending expert order: resident once landed.
    pub fills: &'a [Fill],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BankError {
    EmptyGroup,
    BadRecord {
        payload_bytes: u64,
        record_bytes: u64,
    },
    BadAlignment(u64),
    BadRouting {
        n_layer: u32,
        n_expert: u32,
        n_used: u32,
    },
    LayerOutOfRange(u32),
    LayerInTwoGroups(u32),
    SizeOverflow,
    /// The layer belongs to no group of the bank.
    UnknownLayer(u32),
    ExpertOutOfRange {
        layer: u32,
        expert: u32,
    },
    /// More distinct experts than the layer's group has slots.
    TooManyExperts {
        layer: u32,
        selected: usize,
        n_slots: u32,
    },
    /// LFU found fewer evictable slots than misses: every other slot is protected.
    NoEvictableSlot {
        layer: u32,
    },
    /// A fill no longer names the expert's assignment: the bank gave its slot away, or never
    /// gave it.
    StaleFill {
        layer: u32,
        expert: u32,
        slot: u32,
    },
    /// A fill's record already landed in its slot: its assignment cannot be voided.
    FillLanded {
        layer: u32,
        expert: u32,
        slot: u32,
    },
    /// The geometry is not the one this bank was built from.
    GeometryMismatch,
}

impl fmt::Display for BankError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGroup => write!(f, "expert bank: a group has no layers"),
            Self::BadRecord {
                payload_bytes,
                record_bytes,
            } => write!(
                f,
                "expert bank: record of {record_bytes} bytes cannot carry {payload_bytes} payload bytes"
            ),
            Self::BadAlignment(a) => {
                write!(f, "expert bank: slot alignment {a} is not a power of two")
            }
            Self::BadRouting {
                n_layer,
                n_expert,
                n_used,
            } => write!(
                f,
                "expert bank: {n_used} of {n_expert} experts per token in {n_layer} layers is not a routing"
            ),
            Self::LayerOutOfRange(l) => write!(f, "expert bank: layer {l} is out of range"),
            Self::LayerInTwoGroups(l) => write!(f, "expert bank: layer {l} is in two groups"),
            Self::SizeOverflow => write!(f, "expert bank: size overflow"),
            Self::UnknownLayer(l) => write!(f, "expert bank: layer {l} is in no group"),
            Self::ExpertOutOfRange { layer, expert } => {
                write!(
                    f,
                    "expert bank: layer {layer} selects expert {expert}, out of range"
                )
            }
            Self::TooManyExperts {
                layer,
                selected,
                n_slots,
            } => write!(
                f,
                "expert bank: layer {layer} selects {selected} experts, its group has {n_slots} slots"
            ),
            Self::NoEvictableSlot { layer } => write!(
                f,
                "expert bank: layer {layer} needs more slots than are evictable (the rest are protected)"
            ),
            Self::StaleFill {
                layer,
                expert,
                slot,
            } => write!(
                f,
                "expert bank: layer {layer} expert {expert} is no longer assigned to slot {slot}"
            ),
            Self::FillLanded {
                layer,
                expert,
                slot,
            } => write!(
                f,
                "expert bank: layer {layer} expert {expert} already landed in slot {slot}"
            ),
            Self::GeometryMismatch => {
                f.write_str("expert bank: the geometry is not the one this bank was built from")
            }
        }
    }
}

impl std::error::Error for BankError {}

/// One resident expert of a snapshot: the global logical key
/// `model_layer * n_expert + expert` (never a group-local layer index, so a snapshot outlives
/// a change of group membership) and how many uses the bank had counted for the expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotEntry {
    key: i32,
    uses: u16,
}

impl SnapshotEntry {
    #[must_use]
    pub const fn new(key: i32, uses: u16) -> Self {
        Self { key, uses }
    }

    /// The global logical key `model_layer * n_expert + expert`.
    #[must_use]
    pub const fn key(&self) -> i32 {
        self.key
    }

    /// The bank's use count for the expert.
    #[must_use]
    pub const fn uses(&self) -> u16 {
        self.uses
    }
}

/// One group of a snapshot: its layer count when the snapshot was taken, the record size its
/// layers shared, and the resident entries in recency order, least recent first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupSnapshot {
    n_layers: u32,
    record_bytes: u64,
    entries: Vec<SnapshotEntry>,
}

impl GroupSnapshot {
    #[must_use]
    pub const fn new(n_layers: u32, record_bytes: u64, entries: Vec<SnapshotEntry>) -> Self {
        Self {
            n_layers,
            record_bytes,
            entries,
        }
    }

    /// How many layers the group had when the snapshot was taken.
    #[must_use]
    pub const fn n_layers(&self) -> u32 {
        self.n_layers
    }

    /// The record size the group's layers shared.
    #[must_use]
    pub const fn record_bytes(&self) -> u64 {
        self.record_bytes
    }

    /// The resident entries, least recently used first.
    #[must_use]
    pub fn entries(&self) -> &[SnapshotEntry] {
        &self.entries
    }
}

/// A bank's resident state as a snapshot carries it: the store it was taken for, the routing
/// it was sized under, and one [`GroupSnapshot`] per group in group order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BankSnapshot {
    store_bytes: u64,
    n_expert: u32,
    n_layer: u32,
    groups: Vec<GroupSnapshot>,
}

impl BankSnapshot {
    #[must_use]
    pub const fn new(
        store_bytes: u64,
        n_expert: u32,
        n_layer: u32,
        groups: Vec<GroupSnapshot>,
    ) -> Self {
        Self {
            store_bytes,
            n_expert,
            n_layer,
            groups,
        }
    }

    /// Size of the store the snapshot was taken for.
    #[must_use]
    pub const fn store_bytes(&self) -> u64 {
        self.store_bytes
    }

    /// Experts per layer.
    #[must_use]
    pub const fn n_expert(&self) -> u32 {
        self.n_expert
    }

    /// Layer count of the routing the bank was sized under.
    #[must_use]
    pub const fn n_layer(&self) -> u32 {
        self.n_layer
    }

    /// One snapshot per group, in group order.
    #[must_use]
    pub fn groups(&self) -> &[GroupSnapshot] {
        &self.groups
    }

    /// Entries of every group together.
    #[must_use]
    pub fn total_entries(&self) -> usize {
        self.groups.iter().map(|g| g.entries.len()).sum()
    }
}

/// Whether a snapshot's group can go back into a live group: only the record size must match.
/// A group's layer count may differ between the save and the restore, for instance when a
/// draft layer joins or leaves the group; such a group's entries are filtered by the live
/// membership, and the layers that left say so in [`ChangedGroupLayers`].
#[must_use]
pub const fn snapshot_group_ok(saved_record_bytes: u64, live_record_bytes: u64) -> bool {
    saved_record_bytes == live_record_bytes
}

/// Where a snapshot entry's key sits in a live bank: the `(model layer, expert)` it names,
/// when the key is in range and the layer belongs to `group` of the live bank. `layer_group`
/// maps every model layer to the group its slots belong to, or `None` for a layer the bank
/// does not cache.
#[must_use]
pub fn snapshot_entry_ok(
    key: i32,
    n_expert: u32,
    layer_group: &[Option<usize>],
    group: usize,
) -> Option<(u32, u32)> {
    if key < 0 || n_expert == 0 {
        return None;
    }
    let key = key as u64;
    let il = key / u64::from(n_expert);
    if il >= layer_group.len() as u64 {
        return None;
    }
    if layer_group[il as usize] != Some(group) {
        return None;
    }
    let expert = (key % u64::from(n_expert)) as u32;
    Some((il as u32, expert))
}

/// Why a bank refused to take a snapshot's state. Every refusal is found before the bank
/// changes, so a refused restore leaves the bank exactly as it was.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotRestoreError {
    /// The snapshot was taken for a store of another size.
    StoreBytesMismatch { saved: u64, live: u64 },
    /// The snapshot names another count of experts per layer.
    ExpertCountMismatch { saved: u32, live: u32 },
    /// The snapshot names another layer count.
    LayerCountMismatch { saved: u32, live: u32 },
    /// The snapshot holds another count of groups.
    GroupCountMismatch { saved: usize, live: usize },
    /// A group's record size changed between the save and the restore.
    GroupRecordBytesMismatch { group: usize, saved: u64, live: u64 },
    /// The geometry is not the one this bank was built from.
    GeometryMismatch,
}

impl fmt::Display for SnapshotRestoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StoreBytesMismatch { saved, live } => write!(
                f,
                "the snapshot was taken for a store of {saved} bytes, this one is {live}"
            ),
            Self::ExpertCountMismatch { saved, live } => write!(
                f,
                "the snapshot holds {saved} experts per layer, this bank serves {live}"
            ),
            Self::LayerCountMismatch { saved, live } => write!(
                f,
                "the snapshot covers {saved} layers, this bank serves {live}"
            ),
            Self::GroupCountMismatch { saved, live } => {
                write!(f, "the snapshot holds {saved} groups, this bank has {live}")
            }
            Self::GroupRecordBytesMismatch { group, saved, live } => write!(
                f,
                "group {group}: the snapshot's records are {saved} bytes, this bank's are {live}"
            ),
            Self::GeometryMismatch => {
                write!(f, "the geometry is not the one this bank was built from")
            }
        }
    }
}

impl std::error::Error for SnapshotRestoreError {}

/// One restored record: the `(model layer, expert)` whose record the caller must read into
/// `slot` and land with [`ExpertBank::land`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedRestore {
    pub layer: u32,
    pub expert: u32,
    pub slot: u32,
}

/// A group whose layer count changed between the save and the restore: the entries of the
/// layers that left were dropped, the layers that joined hold nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChangedGroupLayers {
    pub group: usize,
    pub saved_layers: u32,
    pub live_layers: usize,
}

/// What a restore plans: per group, the records to read into their slots, and the groups
/// whose layer count changed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotRestorePlan {
    pub groups: Vec<Vec<PlannedRestore>>,
    pub changed_groups: Vec<ChangedGroupLayers>,
}

/// The experts of the last [`PROTECTED_LAYERS`] distinct layers looked up.
#[derive(Debug)]
struct ProtectedWindow {
    layers: [u32; PROTECTED_LAYERS],
    experts: [Vec<u32>; PROTECTED_LAYERS],
    next: usize,
}

impl ProtectedWindow {
    fn new(n_expert: usize) -> Self {
        Self {
            layers: [NIL; PROTECTED_LAYERS],
            experts: core::array::from_fn(|_| Vec::with_capacity(n_expert)),
            next: 0,
        }
    }

    /// A layer already in the window keeps its place and gains the new experts; a new layer
    /// replaces the oldest entry.
    fn protect(&mut self, layer: u32, ids: &[u32]) {
        let pos = match self.layers.iter().position(|&l| l == layer) {
            Some(pos) => pos,
            None => {
                let pos = self.next;
                self.layers[pos] = layer;
                self.experts[pos].clear();
                self.next = (self.next + 1) % PROTECTED_LAYERS;
                pos
            }
        };
        for &id in ids {
            if !self.experts[pos].contains(&id) {
                self.experts[pos].push(id);
            }
        }
    }

    /// Whether `(layer, expert)` is protected while `planning` is planned.
    fn holds(&self, layer: u32, expert: u32, planning: u32) -> bool {
        layer != planning
            && self
                .layers
                .iter()
                .zip(&self.experts)
                .any(|(&l, experts)| l == layer && experts.contains(&expert))
    }
}

/// One group's slots and their recency list.
#[derive(Debug)]
struct GroupBank {
    layers: Vec<u32>,
    n_slots: u32,
    /// `[n_slots]` local layer * n_expert + expert assigned to the slot, or NIL when the slot
    /// is free.
    key_of: Vec<u32>,
    /// `[n_slots]` whether the slot holds the whole record of the expert assigned to it. A plan
    /// assigns; `land` makes the expert resident. Shared, because the threads that read a plan's
    /// records land each one as it completes.
    landed: Vec<AtomicBool>,
    /// `[layers * n_expert]` slot of each key, or NIL.
    slot_of: Vec<u32>,
    prev: Vec<u32>,
    next: Vec<u32>,
    head: u32,
    tail: u32,
    /// Slots that hold an assignment; the group is full when this is `n_slots`.
    n_filled: u32,
    /// Records whose slots the group gave to other experts since the bank was made.
    evictions: u64,
    /// `[n_slots]` reprieves left (LRU with second chance).
    chance: Vec<u8>,
    /// `[layers * n_expert]` decayed use frequency (LFU).
    frequency: Vec<f64>,
    clock: u64,
    /// `[layers * n_expert]` use counts the snapshot round-trips, so a restored bank saves
    /// back what it read in.
    uses: Vec<u16>,
    /// `[n_slots]` whether the memory valve released the slot: its record is gone, its pages
    /// may be dropped, and no plan takes it as a victim or gives it to a miss until it is
    /// re-armed.
    parked: Vec<bool>,
    /// Parked slots of the group.
    n_parked: u32,
    /// Parked slots in release order, most recent last: re-arming pops from the end, so the
    /// most recently released slots come back first.
    released_order: Vec<u32>,
    /// `[n_slots]` whether the group's latest [`RoutingKind::Applied`] selection handed the
    /// slot out for the run currently being consumed: [`ExpertBank::release_slots`] skips it
    /// until the group's next planning selection replaces the active run.
    retained: Vec<bool>,
    /// Slots currently marked in `retained`, so clearing the active run is `O(selected)`.
    retained_list: Vec<u32>,
}

impl GroupBank {
    fn new(geometry: &GroupGeometry, n_expert: u32, lfu: bool) -> Self {
        let n = geometry.n_slots;
        let keys = if n == 0 {
            0
        } else {
            geometry.layers.len() * n_expert as usize
        };
        Self {
            layers: geometry.layers.clone(),
            n_slots: n,
            key_of: vec![NIL; n as usize],
            landed: (0..n).map(|_| AtomicBool::new(false)).collect(),
            slot_of: vec![NIL; keys],
            prev: (0..n).map(|s| if s == 0 { NIL } else { s - 1 }).collect(),
            next: (0..n)
                .map(|s| if s + 1 < n { s + 1 } else { NIL })
                .collect(),
            head: if n == 0 { NIL } else { 0 },
            tail: if n == 0 { NIL } else { n - 1 },
            n_filled: 0,
            evictions: 0,
            chance: vec![0; n as usize],
            frequency: vec![0.0; if lfu { keys } else { 0 }],
            clock: 0,
            uses: vec![0; keys],
            parked: vec![false; n as usize],
            n_parked: 0,
            released_order: Vec::new(),
            retained: vec![false; n as usize],
            retained_list: Vec::with_capacity(n as usize),
        }
    }

    /// Clears the slots pinned by the group's previous [`RoutingKind::Applied`] run.
    fn clear_retained(&mut self) {
        for s in self.retained_list.drain(..) {
            self.retained[s as usize] = false;
        }
    }

    /// Moves slot `s` to the tail (most recently used).
    fn touch(&mut self, s: u32) {
        if s == self.tail {
            return;
        }
        let (p, n) = (self.prev[s as usize], self.next[s as usize]);
        if p == NIL {
            self.head = n;
        } else {
            self.next[p as usize] = n;
        }
        self.prev[n as usize] = p;
        self.prev[s as usize] = self.tail;
        self.next[s as usize] = NIL;
        self.next[self.tail as usize] = s;
        self.tail = s;
    }

    /// Moves slot `s` to the head (next to be evicted) without a reprieve.
    fn demote(&mut self, s: u32) {
        self.chance[s as usize] = 0;
        if s == self.head {
            return;
        }
        let (p, n) = (self.prev[s as usize], self.next[s as usize]);
        self.next[p as usize] = n;
        if n == NIL {
            self.tail = p;
        } else {
            self.prev[n as usize] = p;
        }
        self.prev[s as usize] = NIL;
        self.next[s as usize] = self.head;
        self.prev[self.head as usize] = s;
        self.head = s;
    }

    fn count_frequency(&mut self, local: usize, n_expert: usize, uniq: &[u32], half_life: u32) {
        self.clock += uniq.len() as u64;
        let half = f64::from(half_life);
        if self.clock >= u64::from(half_life) {
            #[allow(clippy::cast_precision_loss)]
            let factor = (-(self.clock as f64) / half).exp2();
            for f in &mut self.frequency {
                *f *= factor;
            }
            self.clock = 0;
        }
        #[allow(clippy::cast_precision_loss)]
        let weight = (self.clock as f64 / half).exp2();
        for &e in uniq {
            self.frequency[local * n_expert + e as usize] += weight;
        }
    }
}

/// The bank: its groups, the protection window and the planning scratch.
#[derive(Debug)]
pub struct ExpertBank {
    n_expert: u32,
    n_used: u32,
    policy: EvictionPolicy,
    groups: Vec<GroupBank>,
    /// `[n_layer]` (group, local layer) of each layer, or NIL.
    layer_of: Vec<(u32, u32)>,
    window: ProtectedWindow,
    seen: Vec<u32>,
    seen_gen: u32,
    uniq: Vec<u32>,
    fills: Vec<Fill>,
}

impl ExpertBank {
    /// An empty bank: every slot free, every frequency zero.
    #[must_use]
    pub fn new(geometry: &BankGeometry, policy: EvictionPolicy) -> Self {
        let n_expert = geometry.routing.n_expert;
        let lfu = matches!(policy, EvictionPolicy::Lfu { .. });
        let mut layer_of = vec![(NIL, NIL); geometry.routing.n_layer as usize];
        for (gi, g) in geometry.groups.iter().enumerate() {
            for (li, &layer) in g.layers.iter().enumerate() {
                layer_of[layer as usize] = (gi as u32, li as u32);
            }
        }
        Self {
            n_expert,
            n_used: geometry.routing.n_used,
            policy,
            groups: geometry
                .groups
                .iter()
                .map(|g| GroupBank::new(g, n_expert, lfu))
                .collect(),
            layer_of,
            window: ProtectedWindow::new(n_expert as usize),
            seen: vec![0; n_expert as usize],
            seen_gen: 0,
            uniq: Vec::with_capacity(n_expert as usize),
            fills: Vec::with_capacity(n_expert as usize),
        }
    }

    #[must_use]
    pub const fn policy(&self) -> EvictionPolicy {
        self.policy
    }

    fn locate(&self, layer: u32) -> Result<(usize, usize), BankError> {
        match self.layer_of.get(layer as usize) {
            Some(&(g, l)) if g != NIL => Ok((g as usize, l as usize)),
            _ => Err(BankError::UnknownLayer(layer)),
        }
    }

    /// Starts a new dedup generation: `seen[e] == seen_gen` marks `e` as selected by the
    /// current call.
    fn next_generation(&mut self) {
        self.seen_gen = self.seen_gen.wrapping_add(1);
        if self.seen_gen == 0 {
            self.seen.fill(0);
            self.seen_gen = 1;
        }
    }

    fn check_ids(&self, layer: u32, ids: &[u32]) -> Result<(), BankError> {
        match ids.iter().find(|&&e| e >= self.n_expert) {
            Some(&expert) => Err(BankError::ExpertOutOfRange { layer, expert }),
            None => Ok(()),
        }
    }

    fn count_distinct(&mut self, ids: &[u32]) -> usize {
        self.next_generation();
        let mut selected = 0;
        for &e in ids {
            if self.seen[e as usize] != self.seen_gen {
                self.seen[e as usize] = self.seen_gen;
                selected += 1;
            }
        }
        selected
    }

    /// Records whose slots group `group` gave to other experts since the bank was made, or
    /// `None` for a group the bank lacks.
    #[must_use]
    pub fn evictions(&self, group: usize) -> Option<u64> {
        self.groups.get(group).map(|group| group.evictions)
    }

    /// Records whose slots the bank gave to other experts since it was made, every group.
    #[must_use]
    pub fn evicted(&self) -> u64 {
        self.groups.iter().map(|group| group.evictions).sum()
    }

    /// Slots across every group that hold a landed record right now: a planned slot whose
    /// record has not landed is not resident and is not counted.
    #[must_use]
    pub fn resident_records(&self) -> u64 {
        self.groups
            .iter()
            .map(|group| {
                u64::try_from(
                    group
                        .key_of
                        .iter()
                        .zip(&group.landed)
                        .filter(|(key, landed)| **key != NIL && landed.load(Ordering::Acquire))
                        .count(),
                )
                .unwrap_or(u64::MAX)
            })
            .sum()
    }

    /// Puts the bank back the way [`ExpertBank::new`] made it: every slot free and in its
    /// place in the recency list, every use count, frequency and reprieve zero, the
    /// protection window empty, and the eviction counts forgotten with the rest, so a restore
    /// that fails starts the cache cold with its counters at zero.
    pub fn reset_cold(&mut self) {
        for group in &mut self.groups {
            group.key_of.fill(NIL);
            for landed in &group.landed {
                landed.store(false, Ordering::Relaxed);
            }
            group.slot_of.fill(NIL);
            let n = group.n_slots;
            for s in 0..n {
                group.prev[s as usize] = if s == 0 { NIL } else { s - 1 };
                group.next[s as usize] = if s + 1 < n { s + 1 } else { NIL };
            }
            group.head = if n == 0 { NIL } else { 0 };
            group.tail = if n == 0 { NIL } else { n - 1 };
            group.n_filled = 0;
            group.evictions = 0;
            group.chance.fill(0);
            group.frequency.fill(0.0);
            group.clock = 0;
            group.uses.fill(0);
            group.parked.fill(false);
            group.n_parked = 0;
            group.released_order.clear();
            group.clear_retained();
        }
        self.window = ProtectedWindow::new(self.n_expert as usize);
    }

    /// What the bank holds that a snapshot can carry: every landed resident record of every
    /// group, in each group's recency order (least recent first), keyed by the global logical
    /// key `model_layer * n_expert + expert`. An unlanded planned slot is never captured.
    /// `geometry` has to be the one the bank was built from; `store_bytes` is the store's
    /// size, which a restore matches before it looks at anything else.
    ///
    /// The one failure is a global key that no longer fits the signed `i32` a snapshot
    /// carries: a routing whose `n_layer * n_expert` grew past it cannot be snapshotted.
    pub fn capture_snapshot(
        &self,
        geometry: &BankGeometry,
        store_bytes: u64,
    ) -> Result<BankSnapshot, BankError> {
        if geometry.groups().len() != self.groups.len() {
            return Err(BankError::GeometryMismatch);
        }
        let n_expert = u64::from(self.n_expert);
        let n_layer = u32::try_from(self.layer_of.len()).map_err(|_| BankError::SizeOverflow)?;
        let mut groups = Vec::with_capacity(self.groups.len());
        for (g, geom) in self.groups.iter().zip(geometry.groups()) {
            let mut entries = Vec::new();
            let mut s = g.head;
            while s != NIL {
                let local_key = g.key_of[s as usize];
                if local_key != NIL && g.landed[s as usize].load(Ordering::Acquire) {
                    let (local_layer, expert) =
                        (local_key / self.n_expert, local_key % self.n_expert);
                    let model_layer = g.layers[local_layer as usize];
                    let global = u64::from(model_layer) * n_expert + u64::from(expert);
                    let key = i32::try_from(global).map_err(|_| BankError::SizeOverflow)?;
                    entries.push(SnapshotEntry::new(key, g.uses[local_key as usize]));
                }
                s = g.next[s as usize];
            }
            let n_layers = u32::try_from(g.layers.len()).map_err(|_| BankError::SizeOverflow)?;
            groups.push(GroupSnapshot::new(n_layers, geom.record_bytes(), entries));
        }
        Ok(BankSnapshot::new(
            store_bytes,
            self.n_expert,
            n_layer,
            groups,
        ))
    }

    /// Plans taking `snapshot`'s state: the bank starts cold, then each kept entry takes a
    /// slot of its group, unlanded — the record the plan names is read into the slot and
    /// landed with [`ExpertBank::land`] before anything serves the expert from it. Entries
    /// whose key is out of range, names a layer that left the group, or repeats an earlier
    /// entry's `(layer, expert)` are dropped; when more entries survive than the group has
    /// slots, the oldest are dropped so the most recent ones stay. The restored recency list
    /// puts the empty slots first, so the next miss fills an empty slot instead of evicting a
    /// warm restored expert.
    ///
    /// Every refusal above is found before the bank changes; once the checks pass the bank is
    /// reset cold and replanned, so a plan that returns leaves the bank holding exactly the
    /// snapshot's kept entries, all unlanded.
    pub fn plan_snapshot_restore(
        &mut self,
        geometry: &BankGeometry,
        store_bytes: u64,
        snapshot: &BankSnapshot,
    ) -> Result<SnapshotRestorePlan, SnapshotRestoreError> {
        if geometry.groups().len() != self.groups.len() {
            return Err(SnapshotRestoreError::GeometryMismatch);
        }
        if snapshot.store_bytes() != store_bytes {
            return Err(SnapshotRestoreError::StoreBytesMismatch {
                saved: snapshot.store_bytes(),
                live: store_bytes,
            });
        }
        if snapshot.n_expert() != self.n_expert {
            return Err(SnapshotRestoreError::ExpertCountMismatch {
                saved: snapshot.n_expert(),
                live: self.n_expert,
            });
        }
        let live_n_layer = u32::try_from(self.layer_of.len()).map_err(|_| {
            SnapshotRestoreError::LayerCountMismatch {
                saved: snapshot.n_layer(),
                live: u32::MAX,
            }
        })?;
        if snapshot.n_layer() != live_n_layer {
            return Err(SnapshotRestoreError::LayerCountMismatch {
                saved: snapshot.n_layer(),
                live: live_n_layer,
            });
        }
        if snapshot.groups().len() != self.groups.len() {
            return Err(SnapshotRestoreError::GroupCountMismatch {
                saved: snapshot.groups().len(),
                live: self.groups.len(),
            });
        }
        for (gi, (saved, live)) in snapshot.groups().iter().zip(geometry.groups()).enumerate() {
            if !snapshot_group_ok(saved.record_bytes(), live.record_bytes()) {
                return Err(SnapshotRestoreError::GroupRecordBytesMismatch {
                    group: gi,
                    saved: saved.record_bytes(),
                    live: live.record_bytes(),
                });
            }
        }
        // Every model layer and the group its slots belong to.
        let layer_group: Vec<Option<usize>> = self
            .layer_of
            .iter()
            .map(|&(g, _)| (g != NIL).then_some(g as usize))
            .collect();
        self.reset_cold();
        let n_expert = self.n_expert as usize;
        let mut groups = Vec::with_capacity(snapshot.groups().len());
        let mut changed_groups = Vec::new();
        for (gi, saved) in snapshot.groups().iter().enumerate() {
            let live_layers = geometry.groups()[gi].layers().len();
            if saved.n_layers() as usize != live_layers {
                changed_groups.push(ChangedGroupLayers {
                    group: gi,
                    saved_layers: saved.n_layers(),
                    live_layers,
                });
            }
            let n_slots = self.groups[gi].n_slots;
            if n_slots == 0 {
                groups.push(Vec::new());
                continue;
            }
            // Kept entries in snapshot recency order: (model layer, local layer, expert, uses).
            let mut kept: Vec<(u32, u32, u32, u16)> = Vec::new();
            let mut taken = vec![false; live_layers * n_expert];
            for entry in saved.entries() {
                let Some((model_layer, expert)) =
                    snapshot_entry_ok(entry.key(), self.n_expert, &layer_group, gi)
                else {
                    continue;
                };
                let (_, local_layer) = self.layer_of[model_layer as usize];
                let local_key = local_layer * self.n_expert + expert;
                if taken[local_key as usize] {
                    continue;
                }
                taken[local_key as usize] = true;
                kept.push((model_layer, local_layer, expert, entry.uses()));
            }
            if kept.is_empty() {
                groups.push(Vec::new());
                continue;
            }
            if kept.len() > n_slots as usize {
                kept.drain(..kept.len() - n_slots as usize);
            }
            let group = &mut self.groups[gi];
            let mut plan = Vec::with_capacity(kept.len());
            for (i, &(model_layer, local_layer, expert, uses)) in kept.iter().enumerate() {
                let slot = i as u32;
                let local_key = local_layer * self.n_expert + expert;
                group.key_of[slot as usize] = local_key;
                group.slot_of[local_key as usize] = slot;
                group.uses[local_key as usize] = uses;
                group.landed[slot as usize].store(false, Ordering::Relaxed);
                plan.push(PlannedRestore {
                    layer: model_layer,
                    expert,
                    slot,
                });
            }
            group.n_filled = kept.len() as u32;
            // The recency list: empty slots first — they are taken before anything is
            // evicted — then the filled slots in snapshot recency order, least recent at the
            // head, most recent at the tail.
            let mut order: Vec<u32> = (kept.len() as u32..n_slots).collect();
            order.extend(0..kept.len() as u32);
            group.head = order[0];
            group.tail = order[order.len() - 1];
            for (i, &s) in order.iter().enumerate() {
                group.prev[s as usize] = if i == 0 { NIL } else { order[i - 1] };
                group.next[s as usize] = if i + 1 == order.len() {
                    NIL
                } else {
                    order[i + 1]
                };
            }
            groups.push(plan);
        }
        Ok(SnapshotRestorePlan {
            groups,
            changed_groups,
        })
    }

    /// Whether `layer`'s group holds bank slots (`n_slots > 0`).
    pub fn is_layer_cached(&self, layer: u32) -> Result<bool, BankError> {
        let (g, _) = self.locate(layer)?;
        Ok(self.groups[g].n_slots > 0)
    }

    /// Records that the accelerator may read `layer`'s selected `ids` from their slots until
    /// four other cached layers have been looked up. Uncached layers hold no bank slots and never
    /// enter the protection window.
    fn protect(&mut self, layer: u32, ids: &[u32]) -> Result<(), BankError> {
        let (g, _) = self.locate(layer)?;
        self.check_ids(layer, ids)?;
        if self.groups[g].n_slots > 0 {
            self.window.protect(layer, ids);
        }
        Ok(())
    }

    /// The slot holding the landed record of `(layer, expert)`, if the expert is resident. A
    /// slot a plan assigned whose record did not land is not resident ([`ExpertBank::assigned_slot`]
    /// names it). Always `Ok(None)` for an uncached group.
    pub fn resident_slot(&self, layer: u32, expert: u32) -> Result<Option<u32>, BankError> {
        let (g, local) = self.locate(layer)?;
        self.check_ids(layer, &[expert])?;
        let Some(s) = self.assigned(g, local, expert) else {
            return Ok(None);
        };
        Ok(self.groups[g].landed[s as usize]
            .load(Ordering::Acquire)
            .then_some(s))
    }

    /// The slot the bank assigned to `expert` of `layer`, landed or not: `None` while the
    /// expert has no slot.
    pub fn assigned_slot(&self, layer: u32, expert: u32) -> Result<Option<u32>, BankError> {
        let (g, local) = self.locate(layer)?;
        self.check_ids(layer, &[expert])?;
        Ok(self.assigned(g, local, expert))
    }

    fn assigned(&self, g: usize, local: usize, expert: u32) -> Option<u32> {
        let group = &self.groups[g];
        if group.n_slots == 0 {
            return None;
        }
        let s = group.slot_of[local * self.n_expert as usize + expert as usize];
        (s != NIL).then_some(s)
    }

    /// Marks the record of a planned fill landed: from now on the expert is resident in the
    /// fill's slot, until the bank evicts it. The fill has to be the expert's current
    /// assignment, else [`BankError::StaleFill`]. Landing a fill twice changes nothing the
    /// second time.
    ///
    /// Takes a shared reference: the threads that read a plan's records land each one as it
    /// completes, while the owner of the bank waits for them.
    pub fn land(&self, layer: u32, fill: &Fill) -> Result<(), BankError> {
        let (g, slot, _) = self.locate_fill(layer, fill)?;
        self.groups[g].landed[slot].store(true, Ordering::Release);
        Ok(())
    }

    /// Voids the assignment of a planned fill whose read failed: the expert is not resident,
    /// the slot is free again, and it is the next one a plan uses. The fill has to be the
    /// expert's current assignment ([`BankError::StaleFill`]) whose record did not land
    /// ([`BankError::FillLanded`]).
    pub fn void(&mut self, layer: u32, fill: &Fill) -> Result<(), BankError> {
        let (g, slot, key) = self.locate_fill(layer, fill)?;
        let group = &mut self.groups[g];
        if group.landed[slot].load(Ordering::Relaxed) {
            return Err(BankError::FillLanded {
                layer,
                expert: fill.expert,
                slot: fill.slot,
            });
        }
        if group.retained[slot] {
            group.retained[slot] = false;
            group.retained_list.retain(|&s| s != fill.slot);
        }
        group.landed[slot].store(false, Ordering::Relaxed);
        group.key_of[slot] = NIL;
        group.slot_of[key] = NIL;
        group.n_filled -= 1;
        group.demote(fill.slot);
        Ok(())
    }

    /// The group, the slot index and the key a fill names, if its slot is the expert's current
    /// assignment.
    fn locate_fill(&self, layer: u32, fill: &Fill) -> Result<(usize, usize, usize), BankError> {
        let (g, local) = self.locate(layer)?;
        self.check_ids(layer, &[fill.expert])?;
        let stale = || BankError::StaleFill {
            layer,
            expert: fill.expert,
            slot: fill.slot,
        };
        let slot = usize::try_from(fill.slot).map_err(|_| stale())?;
        let group = &self.groups[g];
        let key = local * self.n_expert as usize + fill.expert as usize;
        // Below n_layer * n_expert, which Routing keeps below u32::MAX.
        #[allow(clippy::cast_possible_truncation)]
        if slot >= group.n_slots as usize || group.key_of[slot] != key as u32 {
            return Err(stale());
        }
        Ok((g, slot, key))
    }

    /// Gives every expert `ids` select in `layer` a slot. Hits are promoted (unless this is a
    /// scan, see the module docs); misses get a slot from the policy and are returned as fills,
    /// which the caller reads and lands before anything uses the slots. `protect` says whether
    /// the protection window keeps the other layers' experts out of the victim search. Every
    /// error is found before the bank changes, except a search that finds no victim after the
    /// up-front checks passed, which the checks make unreachable and which is reported rather
    /// than assumed.
    fn plan(
        &mut self,
        layer: u32,
        ids: &[u32],
        promote: bool,
        protect: bool,
    ) -> Result<FillPlan<'_>, BankError> {
        self.plan_with_retain(layer, ids, promote, protect, false)
    }

    fn plan_with_retain(
        &mut self,
        layer: u32,
        ids: &[u32],
        promote: bool,
        protect: bool,
        retain_run: bool,
    ) -> Result<FillPlan<'_>, BankError> {
        let (gi, local) = self.locate(layer)?;
        self.check_ids(layer, ids)?;
        let n_expert = self.n_expert as usize;
        let base = local * n_expert;

        self.next_generation();
        let gen_ = self.seen_gen;
        self.uniq.clear();
        for &e in ids {
            if self.seen[e as usize] != gen_ {
                self.seen[e as usize] = gen_;
                self.uniq.push(e);
            }
        }
        self.fills.clear();
        let g = &mut self.groups[gi];
        if g.n_slots == 0 || self.uniq.len() > g.n_slots as usize {
            return Err(BankError::TooManyExperts {
                layer,
                selected: self.uniq.len(),
                n_slots: g.n_slots,
            });
        }
        // Scan resistance only once the group is full: while it fills, any fill is as good.
        let scan = !promote && g.n_filled >= g.n_slots;
        let seen = &self.seen;
        let window = &self.window;
        let n_expert_u32 = self.n_expert;
        let eligible = |g: &GroupBank, s: u32| -> bool {
            // A parked slot holds no record and is never a victim: the valve released it.
            if g.parked[s as usize] {
                return false;
            }
            let key = g.key_of[s as usize];
            if key == NIL {
                return true;
            }
            let (kl, ke) = (key / n_expert_u32, key % n_expert_u32);
            let key_layer = g.layers[kl as usize];
            // A slot this plan selected is never a victim, whoever's it is; another layer's
            // record is one unless the window keeps it and this plan is one the window is for.
            (!protect || !window.holds(key_layer, ke, layer))
                && !(key_layer == layer && seen[ke as usize] == gen_)
        };

        if let (EvictionPolicy::Lfu { half_life }, false) = (self.policy, scan) {
            let mut needed = self
                .uniq
                .iter()
                .filter(|&&e| g.slot_of[base + e as usize] == NIL)
                .count();
            let mut s = g.head;
            while s != NIL && needed > 0 {
                if eligible(g, s) {
                    needed -= 1;
                }
                s = g.next[s as usize];
            }
            if needed > 0 {
                return Err(BankError::NoEvictableSlot { layer });
            }
            g.count_frequency(local, n_expert, &self.uniq, half_life.get());
        }

        // The group's previous `Applied` run has been consumed before this plan mutates
        // assignments; clear its valve-release pin now that the up-front checks passed.
        g.clear_retained();

        let chance_max = match self.policy {
            EvictionPolicy::Lru { second_chance } => second_chance,
            EvictionPolicy::Lfu { .. } => 0,
        };
        let mut hits = 0;
        for &e in &self.uniq {
            let s = g.slot_of[base + e as usize];
            if s != NIL && g.landed[s as usize].load(Ordering::Relaxed) {
                if !scan {
                    g.touch(s);
                    if g.chance[s as usize] < chance_max {
                        g.chance[s as usize] += 1;
                    }
                }
                hits += 1;
            }
        }
        // Misses in ascending expert order usually land in consecutive slots.
        self.uniq.sort_unstable();
        for &e in &self.uniq {
            // Below n_layer * n_expert, which Routing keeps below u32::MAX.
            #[allow(clippy::cast_possible_truncation)]
            let key = (base + e as usize) as u32;
            let assigned = g.slot_of[base + e as usize];
            if assigned != NIL && g.landed[assigned as usize].load(Ordering::Relaxed) {
                continue;
            }
            // An expert whose record did not land yet reads into the slot it was assigned;
            // every other miss takes a slot from the policy.
            let s = if assigned != NIL {
                assigned
            } else {
                match (self.policy, scan) {
                    (EvictionPolicy::Lfu { .. }, false) => {
                        let mut victim = NIL;
                        let mut least = 0.0;
                        let mut c = g.head;
                        while c != NIL {
                            if eligible(g, c) {
                                let key = g.key_of[c as usize];
                                let score = if key == NIL {
                                    -1.0
                                } else {
                                    g.frequency[key as usize]
                                };
                                if victim == NIL || score < least {
                                    victim = c;
                                    least = score;
                                    if key == NIL {
                                        break;
                                    }
                                }
                            }
                            c = g.next[c as usize];
                        }
                        victim
                    }
                    _ if scan || chance_max > 0 => {
                        // Never evict an expert this plan selected, including a miss placed earlier
                        // in this loop. A resident with a reprieve left spends it and moves to the
                        // tail; the counts only fall, so the search ends. A parked slot is never
                        // a victim: the valve released it and holds it at the tail.
                        let mut s = g.head;
                        while s != NIL {
                            if g.parked[s as usize] {
                                s = g.next[s as usize];
                                continue;
                            }
                            let key = g.key_of[s as usize];
                            if key != NIL
                                && g.layers[(key / n_expert_u32) as usize] == layer
                                && self.seen[(key % n_expert_u32) as usize] == gen_
                            {
                                s = g.next[s as usize];
                                continue;
                            }
                            if !scan && key != NIL && g.chance[s as usize] > 0 {
                                g.chance[s as usize] -= 1;
                                let after = g.next[s as usize];
                                g.touch(s);
                                s = if after == NIL { g.head } else { after };
                                continue;
                            }
                            break;
                        }
                        s
                    }
                    // Plain LRU: the head, unless the valve parked it — then the first slot
                    // behind the parked run at the head.
                    _ => {
                        let mut s = g.head;
                        while s != NIL && g.parked[s as usize] {
                            s = g.next[s as usize];
                        }
                        s
                    }
                }
            };
            if s == NIL {
                return Err(BankError::NoEvictableSlot { layer });
            }
            let old = g.key_of[s as usize];
            if old != key {
                if old == NIL {
                    g.n_filled += 1;
                } else {
                    g.slot_of[old as usize] = NIL;
                    g.evictions += 1;
                }
                g.key_of[s as usize] = key;
                g.slot_of[base + e as usize] = s;
            }
            // Whatever the slot held, it is not this expert's record until that lands.
            g.landed[s as usize].store(false, Ordering::Relaxed);
            g.chance[s as usize] = 0;
            g.touch(s);
            self.fills.push(Fill { expert: e, slot: s });
        }
        if scan {
            // A prefill fill into a full group is one-shot: parked at the head, the next fill
            // evicts it before the generation's working set.
            for f in &self.fills {
                g.demote(f.slot);
            }
        }
        if retain_run {
            for &e in &self.uniq {
                let s = g.slot_of[base + e as usize];
                if s != NIL && !g.retained[s as usize] {
                    g.retained[s as usize] = true;
                    g.retained_list.push(s);
                }
            }
        }
        Ok(FillPlan {
            selected: self.uniq.len(),
            hits,
            fills: &self.fills,
        })
    }
}

/// What a recorded expert selection did in the fork's cache, by the path that selected it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutingKind {
    /// One token's decode lookup.
    Decode,
    /// The union of several decode columns (speculation or a small batch).
    DecodeColumns,
    /// A prompt batch read through the prefill bank: resident records are used where they
    /// are, misses go to landing slots outside the bank, so the bank does not change.
    PromptBank,
    /// A prompt batch staged outside the bank (the set of used experts, no multiplicity).
    PromptStaged,
    /// A selection of a consumer that applies its plan before it plans again. Cross-layer
    /// victim search is unconstrained — since nothing reads a plan's slots once the group's
    /// next plan is made, a plan of no more distinct experts than the group's usable slots
    /// ([`ExpertBank::usable_slots`], the slots the memory valve has not parked) always lands
    /// under LFU as under LRU — while the selected slots stay pinned against
    /// [`ExpertBank::release_slots`] until the group's next plan replaces them, so a
    /// concurrent memory-valve release never drops an active run's experts. Recency and use
    /// counts move as they do for a decode plan.
    Applied,
}

/// The effect of one selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Selection<'a> {
    /// The bank planned the selection into slots of a cached group: the hits are resident, the
    /// fills once landed.
    Planned(FillPlan<'a>),
    /// The selection only looked the bank up.
    Looked { selected: usize, hits: usize },
    /// The layer's group is uncached (`n_slots == 0`); no slots or protection-window entries
    /// were touched, and every distinct expert in `ids` must be served outside the bank.
    Uncached { selected: usize },
}

impl ExpertBank {
    /// Applies the experts `ids` that `layer` selected on the path `kind`, the way the fork's
    /// cache does: decode lookups protect their layer and plan (promoting unless the batch is
    /// larger than 32 tokens' worth of selections); a prefill-bank batch protects its layer
    /// and only looks up; a staged batch only looks up. When `layer` belongs to an uncached
    /// (`0`-slot) group, validates `ids` and returns [`Selection::Uncached`] without disturbing
    /// cached groups or the protection window.
    pub fn select(
        &mut self,
        layer: u32,
        kind: RoutingKind,
        ids: &[u32],
    ) -> Result<Selection<'_>, BankError> {
        let (g, _) = self.locate(layer)?;
        if self.groups[g].n_slots == 0 {
            self.check_ids(layer, ids)?;
            let selected = self.count_distinct(ids);
            return Ok(Selection::Uncached { selected });
        }
        match kind {
            RoutingKind::Decode | RoutingKind::DecodeColumns => {
                self.protect(layer, ids)?;
                let promote = ids.len() <= 32 * self.n_used as usize;
                self.plan(layer, ids, promote, true).map(Selection::Planned)
            }
            RoutingKind::Applied => {
                let promote = ids.len() <= 32 * self.n_used as usize;
                self.plan_with_retain(layer, ids, promote, false, true)
                    .map(Selection::Planned)
            }
            RoutingKind::PromptBank => {
                self.protect(layer, ids)?;
                self.look_up(layer, ids)
            }
            RoutingKind::PromptStaged => self.look_up(layer, ids),
        }
    }

    fn look_up(&mut self, layer: u32, ids: &[u32]) -> Result<Selection<'_>, BankError> {
        let (g, local) = self.locate(layer)?;
        self.check_ids(layer, ids)?;
        if self.groups[g].n_slots == 0 {
            let selected = self.count_distinct(ids);
            return Ok(Selection::Uncached { selected });
        }
        self.next_generation();
        let base = local * self.n_expert as usize;
        let (mut selected, mut hits) = (0, 0);
        for &e in ids {
            if self.seen[e as usize] != self.seen_gen {
                self.seen[e as usize] = self.seen_gen;
                selected += 1;
                let group = &self.groups[g];
                let slot = group.slot_of[base + e as usize];
                hits +=
                    usize::from(slot != NIL && group.landed[slot as usize].load(Ordering::Acquire));
            }
        }
        Ok(Selection::Looked { selected, hits })
    }
}

/// Slots of a group the valve keeps out of release: the `floor_pct` share of the group's
/// slots, and never fewer than the `n_used` records one token selects.
fn valve_keep_min(n_slots: u32, n_used: u32, floor_pct: u8) -> usize {
    (n_slots as usize * usize::from(floor_pct) / 100)
        .max(n_used as usize)
        .min(n_slots as usize)
}

impl ExpertBank {
    /// Host bytes the valve could still free
    /// from every group, down to the floor: an upper
    /// bound, since protected and busy slots are counted too.
    ///
    /// `geometry` has to be the one the bank was built from.
    pub fn releasable_bytes(
        &self,
        geometry: &BankGeometry,
        floor_pct: u8,
    ) -> Result<u64, BankError> {
        if geometry.groups().len() != self.groups.len() {
            return Err(BankError::GeometryMismatch);
        }
        let mut total = 0_u64;
        for (group, geom) in self.groups.iter().zip(geometry.groups()) {
            let keep_min = valve_keep_min(group.n_slots, self.n_used, floor_pct);
            let active = (group.n_slots as usize).saturating_sub(group.n_parked as usize);
            total = total.saturating_add(
                u64::try_from(active.saturating_sub(keep_min))
                    .unwrap_or(u64::MAX)
                    .saturating_mul(geom.slot_stride()),
            );
        }
        Ok(total)
    }

    /// Releases the least recently used resident slots of every group until `want_bytes` are
    /// freed, one batch. Every released slot is parked (its assignment cleared, its record
    /// gone), moved to the tail of its group's recency list, and pushed onto the group's
    /// release order. Returns the released slots per group, ascending within a group, so the
    /// caller can coalesce contiguous runs for the page drop. `geometry` has to be the one
    /// the bank was built from.
    pub fn release_slots(
        &mut self,
        geometry: &BankGeometry,
        want_bytes: u64,
        floor_pct: u8,
    ) -> Result<Vec<(usize, Vec<u32>)>, BankError> {
        if geometry.groups().len() != self.groups.len() {
            return Err(BankError::GeometryMismatch);
        }
        let n_expert = self.n_expert;
        let n_used = self.n_used;
        let mut freed = 0_u64;
        let mut released = Vec::new();
        for (gi, group) in self.groups.iter_mut().enumerate() {
            if freed >= want_bytes || group.n_slots == 0 {
                continue;
            }
            let keep_min = valve_keep_min(group.n_slots, n_used, floor_pct);
            // Victim scan first, without touching the recency list: the floor counts the
            // victims of this batch separately from the slots parked before it.
            let mut victims: Vec<u32> = Vec::new();
            let mut s = group.head;
            while s != NIL
                && freed < want_bytes
                && (group.n_slots as usize) - (group.n_parked as usize) - victims.len() > keep_min
            {
                if !group.parked[s as usize] && !group.retained[s as usize] {
                    let key = group.key_of[s as usize];
                    // Any layer's entry in the protection window keeps its slots: the
                    // accelerator may still be reading them.
                    let protected = key != NIL && {
                        let (local_layer, expert) = (key / n_expert, key % n_expert);
                        self.window
                            .holds(group.layers[local_layer as usize], expert, NIL)
                    };
                    if !protected {
                        victims.push(s);
                        freed = freed.saturating_add(geometry.groups()[gi].slot_stride());
                    }
                }
                s = group.next[s as usize];
            }
            if victims.is_empty() {
                continue;
            }
            // Parking is not an eviction: the record is dropped whole, never given away.
            for s in &victims {
                let key = group.key_of[*s as usize];
                if key != NIL {
                    group.slot_of[key as usize] = NIL;
                    group.key_of[*s as usize] = NIL;
                    group.landed[*s as usize].store(false, Ordering::Release);
                    group.n_filled -= 1;
                }
                group.parked[*s as usize] = true;
                group.n_parked += 1;
                group.chance[*s as usize] = 0;
                group.touch(*s);
                group.released_order.push(*s);
            }
            victims.sort_unstable();
            released.push((gi, victims));
        }
        Ok(released)
    }

    /// Moves every parked slot to the tail of its group's recency list, so released slots
    /// stay behind the records fills touch and victim selection never reaches them.
    pub fn pin_parked_to_tail(&mut self) {
        for group in &mut self.groups {
            for index in 0..group.released_order.len() {
                let s = group.released_order[index];
                group.touch(s);
            }
        }
    }

    /// Claims parked slots for re-arming, at most `max_slots` of them across every group and
    /// at most `budget_bytes` worth, popping each group's release order from the end (most
    /// recently released first) while leaving `parked` set so no plan, fill, snapshot or
    /// second re-arm touches them while their pages are taken outside the bank lock.
    ///
    /// Pair with [`ExpertBank::finish_rearm_slots`] once the page take succeeds (or
    /// [`ExpertBank::abort_rearm_slots`] if the page take fails). Returns the claimed slots
    /// per group, ascending within a group, so the caller can coalesce contiguous runs.
    pub fn begin_rearm_slots(
        &mut self,
        geometry: &BankGeometry,
        budget_bytes: u64,
        max_slots: usize,
    ) -> Result<Vec<(usize, Vec<u32>)>, BankError> {
        if geometry.groups().len() != self.groups.len() {
            return Err(BankError::GeometryMismatch);
        }
        let mut rearmed_bytes = 0_u64;
        let mut total_taken = 0usize;
        let mut rearmed = Vec::new();
        for (gi, group) in self.groups.iter_mut().enumerate() {
            let stride = geometry.groups()[gi].slot_stride();
            let mut taken: Vec<u32> = Vec::new();
            while total_taken < max_slots
                && let Some(&s) = group.released_order.last()
                && rearmed_bytes.saturating_add(stride) <= budget_bytes
            {
                group.released_order.pop();
                taken.push(s);
                total_taken += 1;
                rearmed_bytes = rearmed_bytes.saturating_add(stride);
            }
            taken.sort_unstable();
            if !taken.is_empty() {
                rearmed.push((gi, taken));
            }
        }
        Ok(rearmed)
    }

    /// Unparks and demotes to the head of each group's recency list the slots previously
    /// claimed by [`ExpertBank::begin_rearm_slots`], so the next misses fill them before any
    /// resident record is evicted.
    pub fn finish_rearm_slots(
        &mut self,
        geometry: &BankGeometry,
        taken: &[(usize, Vec<u32>)],
    ) -> Result<(), BankError> {
        if geometry.groups().len() != self.groups.len() {
            return Err(BankError::GeometryMismatch);
        }
        for (gi, slots) in taken {
            let group = self
                .groups
                .get_mut(*gi)
                .ok_or(BankError::GeometryMismatch)?;
            for &s in slots {
                if s >= group.n_slots {
                    return Err(BankError::GeometryMismatch);
                }
                if group.parked[s as usize] {
                    group.parked[s as usize] = false;
                    group.n_parked -= 1;
                    group.demote(s);
                }
            }
        }
        Ok(())
    }

    /// Returns slots claimed by [`ExpertBank::begin_rearm_slots`] back to their group's
    /// release order still parked when a page take fails before [`ExpertBank::finish_rearm_slots`].
    pub fn abort_rearm_slots(
        &mut self,
        geometry: &BankGeometry,
        taken: &[(usize, Vec<u32>)],
    ) -> Result<(), BankError> {
        if geometry.groups().len() != self.groups.len() {
            return Err(BankError::GeometryMismatch);
        }
        for (gi, slots) in taken {
            let group = self
                .groups
                .get_mut(*gi)
                .ok_or(BankError::GeometryMismatch)?;
            for &s in slots {
                if s >= group.n_slots {
                    return Err(BankError::GeometryMismatch);
                }
                if group.parked[s as usize] && !group.released_order.contains(&s) {
                    group.released_order.push(s);
                }
            }
        }
        Ok(())
    }

    /// Re-arms parked slots in one step, at most `max_slots` of them and at most
    /// `budget_bytes` worth, popping each group's release order from the end (the most
    /// recently released come back first). Every re-armed slot is unparked and demoted to the
    /// head of its group's recency list, so the next misses fill it before any resident record
    /// is evicted. Returns the re-armed slots per group, ascending within a group.
    pub fn rearm_slots(
        &mut self,
        geometry: &BankGeometry,
        budget_bytes: u64,
        max_slots: usize,
    ) -> Result<Vec<(usize, Vec<u32>)>, BankError> {
        let taken = self.begin_rearm_slots(geometry, budget_bytes, max_slots)?;
        self.finish_rearm_slots(geometry, &taken)?;
        Ok(taken)
    }

    /// Parked slots across every group.
    #[must_use]
    pub fn parked_slots(&self) -> u64 {
        self.groups
            .iter()
            .map(|group| u64::from(group.n_parked))
            .sum()
    }

    /// Slots of `layer`'s group a plan can hand out right now: the group's slots minus the
    /// ones the valve parked. A plan of no more distinct experts than this always lands.
    pub fn usable_slots(&self, layer: u32) -> Result<usize, BankError> {
        let (g, _) = self.locate(layer)?;
        let group = &self.groups[g];
        Ok(group.n_slots as usize - group.n_parked as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::splitmix64::SplitMix64;

    type TestResult = Result<(), BankError>;

    const LFU: EvictionPolicy = EvictionPolicy::Lfu {
        half_life: NonZeroU32::MIN.saturating_add(63),
    };

    /// One group of `layers` 0.. with `n_slots` slots of 8 experts each.
    fn bank(layers: u32, n_slots: u32, policy: EvictionPolicy) -> Result<ExpertBank, BankError> {
        let layout = BankGroupLayout::new((0..layers).collect(), 4096, 4096)?;
        let budget = 4096 * (u64::from(n_slots) + 1);
        let geometry = BankGeometry::plan(budget, 4096, Routing::new(layers, 8, 2)?, vec![layout])?;
        assert_eq!(geometry.groups()[0].n_slots(), n_slots);
        Ok(ExpertBank::new(&geometry, policy))
    }

    /// Plans and lands, as a caller does that read the planned records; gives the fills.
    fn plan_landed(
        b: &mut ExpertBank,
        layer: u32,
        ids: &[u32],
        promote: bool,
    ) -> Result<Vec<Fill>, BankError> {
        let fills = b.plan(layer, ids, promote, true)?.fills.to_vec();
        for fill in &fills {
            b.land(layer, fill)?;
        }
        Ok(fills)
    }

    /// Applies a selection and lands what it planned, as a caller does that read the records.
    fn select_read(
        b: &mut ExpertBank,
        layer: u32,
        kind: RoutingKind,
        ids: &[u32],
    ) -> Result<(), BankError> {
        let fills = match b.select(layer, kind, ids)? {
            Selection::Planned(plan) => plan.fills.to_vec(),
            _ => Vec::new(),
        };
        for fill in &fills {
            b.land(layer, fill)?;
        }
        Ok(())
    }

    /// Applies a selection, lands what it planned and gives the fills.
    fn select_landed(
        b: &mut ExpertBank,
        layer: u32,
        kind: RoutingKind,
        ids: &[u32],
    ) -> Result<Vec<Fill>, BankError> {
        let fills = match b.select(layer, kind, ids)? {
            Selection::Planned(plan) => plan.fills.to_vec(),
            _ => Vec::new(),
        };
        for fill in &fills {
            b.land(layer, fill)?;
        }
        Ok(fills)
    }

    /// The slot map and the key map are inverse, and the recency list holds every slot once.
    fn check_invariants(b: &ExpertBank) {
        for g in &b.groups {
            for (s, &key) in g.key_of.iter().enumerate() {
                if key != NIL {
                    assert_eq!(g.slot_of[key as usize], s as u32);
                }
                if g.landed[s].load(Ordering::Relaxed) {
                    assert_ne!(key, NIL, "a free slot holds no record");
                }
            }
            for (key, &s) in g.slot_of.iter().enumerate() {
                if s != NIL {
                    assert_eq!(g.key_of[s as usize], key as u32);
                }
            }
            let mut order = Vec::new();
            let mut s = g.head;
            while s != NIL {
                order.push(s);
                s = g.next[s as usize];
            }
            if g.n_slots == 0 {
                assert_eq!(g.head, NIL);
                assert_eq!(g.tail, NIL);
                assert!(g.slot_of.is_empty());
                assert!(g.frequency.is_empty());
            } else {
                assert_eq!(order.last().copied(), Some(g.tail));
            }
            order.sort_unstable();
            assert_eq!(order, (0..g.n_slots).collect::<Vec<_>>());
            let filled = g.key_of.iter().filter(|&&k| k != NIL).count();
            assert_eq!(filled, g.n_filled as usize);
            let parked = g.parked.iter().filter(|&&p| p).count();
            assert_eq!(parked, g.n_parked as usize);
            for (s, &is_parked) in g.parked.iter().enumerate() {
                if is_parked {
                    assert_eq!(g.key_of[s], NIL, "a parked slot holds no key");
                    assert!(!g.retained[s], "a parked slot cannot be retained");
                }
            }
            let retained_true = g.retained.iter().filter(|&&r| r).count();
            assert_eq!(retained_true, g.retained_list.len());
            for &s in &g.retained_list {
                assert!(g.retained[s as usize]);
                assert_ne!(g.key_of[s as usize], NIL);
            }
        }
    }

    #[test]
    fn random_plans_keep_the_maps_consistent_and_the_selection_resident() -> TestResult {
        for policy in [
            LFU,
            EvictionPolicy::Lru { second_chance: 3 },
            EvictionPolicy::Lru { second_chance: 0 },
        ] {
            let mut b = bank(4, 20, policy)?;
            let mut rng = SplitMix64::new(7);
            let mut planned = 0;
            for step in 0..3000 {
                let layer = step % 4;
                let n = 1 + rng.below(if step % 97 == 0 { 40 } else { 4 });
                let ids: Vec<u32> = (0..n).map(|_| rng.below(8)).collect();
                let promote = step % 97 != 0;
                b.protect(layer, &ids)?;
                let before: Vec<Option<u32>> = (0..8)
                    .map(|e| b.resident_slot(layer, e))
                    .collect::<Result<_, _>>()?;
                let snapshot = |b: &ExpertBank| {
                    let g = &b.groups[0];
                    (
                        g.key_of.clone(),
                        g.next.clone(),
                        g.frequency.clone(),
                        g.clock,
                    )
                };
                let unchanged = snapshot(&b);
                let plan = match b.plan(layer, &ids, promote, true) {
                    Err(BankError::NoEvictableSlot { .. }) => {
                        // Only LFU protects, and a refused plan leaves the bank as it was.
                        assert_eq!(policy, LFU);
                        assert!(snapshot(&b) == unchanged);
                        continue;
                    }
                    other => other?,
                };
                planned += 1;
                let (selected, hits) = (plan.selected, plan.hits);
                let fills = plan.fills.to_vec();
                for fill in &fills {
                    b.land(layer, fill)?;
                }
                assert_eq!(hits + fills.len(), selected);
                for f in &fills {
                    assert_eq!(before[f.expert as usize], None, "a fill is a miss");
                }
                assert!(fills.windows(2).all(|w| w[0].expert < w[1].expert));
                for &e in &ids {
                    assert!(b.resident_slot(layer, e)?.is_some());
                }
                check_invariants(&b);
            }
            assert!(planned > 2500, "{policy:?} planned {planned} of 3000");
        }
        Ok(())
    }

    #[test]
    fn a_plan_applied_before_the_next_one_lands_where_a_decode_plan_is_refused() -> TestResult {
        // Under LFU, one group of four layers with two slots, two experts a token.
        let mut b = bank(4, 2, LFU)?;
        // Layer 1 holds both slots, and the window keeps them.
        select_read(&mut b, 1, RoutingKind::Decode, &[0, 1])?;
        assert_eq!(
            b.select(2, RoutingKind::Decode, &[2, 3]),
            Err(BankError::NoEvictableSlot { layer: 2 })
        );
        // The consumer that applies its plan before it plans again needs no protection: the
        // same selection lands, taking the slots the window kept.
        let fills = select_landed(&mut b, 2, RoutingKind::Applied, &[2, 3])?;
        assert_eq!(
            fills,
            [Fill { expert: 2, slot: 0 }, Fill { expert: 3, slot: 1 }]
        );
        assert_eq!(b.resident_slot(2, 2)?, Some(0));
        assert_eq!(b.resident_slot(2, 3)?, Some(1));
        assert_eq!(b.resident_slot(1, 0)?, None);
        check_invariants(&b);
        // It protected nothing. (The refused decode plan above protected its own layer before
        // it was refused, as a decode plan does, so this starts with another bank.) A decode
        // plan on another layer takes the slots it filled.
        let mut b = bank(4, 2, LFU)?;
        let fills = select_landed(&mut b, 2, RoutingKind::Applied, &[2, 3])?;
        assert_eq!(fills.len(), 2);
        let fills = select_landed(&mut b, 3, RoutingKind::Decode, &[4, 5])?;
        assert_eq!(fills.len(), 2);
        assert_eq!(b.resident_slot(2, 2)?, None);
        check_invariants(&b);

        // Under LRU the window plays no part: both kinds decide the same.
        for chance in [0, 1] {
            let lru = EvictionPolicy::Lru {
                second_chance: chance,
            };
            let (mut applied, mut decode) = (bank(4, 2, lru)?, bank(4, 2, lru)?);
            for step in 0..24 {
                let layer = (step % 4) as u32;
                let ids = [step as u32 % 8, (step * 5 + 3) as u32 % 8];
                let ids = if ids[0] == ids[1] {
                    [ids[0], (ids[0] + 1) % 8]
                } else {
                    ids
                };
                let (mut a, mut d) = (Vec::new(), Vec::new());
                if let Selection::Planned(plan) =
                    applied.select(layer, RoutingKind::Applied, &ids)?
                {
                    a.extend_from_slice(plan.fills);
                }
                if let Selection::Planned(plan) = decode.select(layer, RoutingKind::Decode, &ids)? {
                    d.extend_from_slice(plan.fills);
                }
                assert_eq!(a, d, "step {step}, second chance {chance}");
                for fill in a {
                    applied.land(layer, &fill)?;
                    decode.land(layer, &fill)?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn random_plans_applied_before_the_next_one_always_land_and_leave_their_experts_resident()
    -> TestResult {
        const EXPERTS: u32 = 8;
        const LAYERS: u32 = 3;
        let lru = |chance| EvictionPolicy::Lru {
            second_chance: chance,
        };
        for policy in [LFU, lru(0), lru(3)] {
            // From the two slots a token needs to a slot for every record of the group.
            for n_slots in 2..=EXPERTS * LAYERS {
                for seed in 0_u64..16 {
                    let mut rng = SplitMix64::new(seed * 7919 + u64::from(n_slots));
                    let mut b = bank(LAYERS, n_slots, policy)?;
                    for _ in 0..120 {
                        // Now and then another layer is looked up the way the fork looks a
                        // prompt batch up: its resident experts join the window.
                        if rng.below(3) == 0 {
                            let other = rng.below(LAYERS);
                            let kept = [rng.below(EXPERTS), rng.below(EXPERTS)];
                            select_read(&mut b, other, RoutingKind::PromptBank, &kept)?;
                        }
                        let layer = rng.below(LAYERS);
                        let wanted = 2 + rng.below(n_slots.min(5) - 1);
                        let mut ids: Vec<u32> = (0..wanted).map(|_| rng.below(EXPERTS)).collect();
                        ids.sort_unstable();
                        ids.dedup();
                        // Never a refusal, whatever the window holds.
                        select_landed(&mut b, layer, RoutingKind::Applied, &ids)?;
                        // Every requested expert is resident after the fill, in the slot the
                        // plan said.
                        for &expert in &ids {
                            assert!(b.resident_slot(layer, expert)?.is_some());
                        }
                        check_invariants(&b);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn lfu_never_evicts_the_protected_experts_of_other_layers() -> TestResult {
        let mut b = bank(5, 10, LFU)?;
        let mut rng = SplitMix64::new(11);
        for step in 0..2000u32 {
            let layer = step % 5;
            let ids: Vec<u32> = (0..2).map(|_| rng.below(8)).collect();
            b.protect(layer, &ids)?;
            let window: Vec<(u32, u32)> = (0..PROTECTED_LAYERS)
                .flat_map(|i| {
                    let l = b.window.layers[i];
                    b.window.experts[i].iter().map(move |&e| (l, e))
                })
                .filter(|&(l, _)| l != layer)
                .collect();
            let held: Vec<(u32, u32, u32)> = window
                .iter()
                .filter_map(|&(l, e)| b.resident_slot(l, e).ok().flatten().map(|s| (l, e, s)))
                .collect();
            match b.plan(layer, &ids, true, true) {
                Ok(plan) => {
                    let fills = plan.fills.to_vec();
                    for fill in &fills {
                        b.land(layer, fill)?;
                    }
                }
                Err(BankError::NoEvictableSlot { .. }) => {}
                Err(e) => return Err(e),
            }
            for (l, e, s) in held {
                assert_eq!(b.resident_slot(l, e)?, Some(s));
            }
        }
        Ok(())
    }

    #[test]
    fn a_prompt_batch_through_the_prefill_bank_protects_its_layer() -> TestResult {
        for (kind, kept) in [
            (RoutingKind::PromptBank, true),
            (RoutingKind::PromptStaged, false),
        ] {
            let mut b = bank(6, 4, LFU)?;
            select_read(&mut b, 1, RoutingKind::Decode, &[0, 1])?;
            // Four other layers' prompt lookups move layer 1 out of the protection window.
            for layer in 2..6 {
                b.select(layer, RoutingKind::PromptBank, &[7])?;
            }
            // Layer 1's prompt batch finds both residents; on the bank path it protects them.
            let looked = b.select(1, kind, &[0, 1, 1])?;
            assert_eq!(
                looked,
                Selection::Looked {
                    selected: 2,
                    hits: 2
                }
            );
            // Three misses, two free slots: only an unprotected layer-1 expert makes room.
            let planned = b.select(0, RoutingKind::Decode, &[0, 1, 2]);
            if kept {
                assert_eq!(planned.err(), Some(BankError::NoEvictableSlot { layer: 0 }));
            } else {
                assert!(planned.is_ok());
            }
        }
        Ok(())
    }

    #[test]
    fn decode_batches_beyond_32_tokens_take_the_scan_path() -> TestResult {
        // 32 tokens of 2 selections promote; one more selection is a prefill scan.
        for (n_ids, parked) in [(64, false), (65, true)] {
            let mut b = bank(1, 4, EvictionPolicy::Lru { second_chance: 0 })?;
            select_read(&mut b, 0, RoutingKind::Decode, &[0, 1, 2, 3])?;
            let mut ids = vec![4; n_ids];
            ids[0] = 3;
            select_read(&mut b, 0, RoutingKind::DecodeColumns, &ids)?;
            let slot = b.resident_slot(0, 4)?;
            assert_eq!(slot == Some(b.groups[0].head), parked, "{n_ids} ids");
        }
        Ok(())
    }

    #[test]
    fn lfu_keeps_the_frequent_expert_and_evicts_the_rare_one() -> TestResult {
        let mut b = bank(1, 2, LFU)?;
        for _ in 0..5 {
            plan_landed(&mut b, 0, &[0], true)?;
        }
        plan_landed(&mut b, 0, &[1], true)?;
        // Expert 1 is the most recent, expert 0 the most frequent: LFU evicts 1.
        let fills = plan_landed(&mut b, 0, &[2], true)?;
        assert_eq!(b.resident_slot(0, 0)?, Some(0));
        assert_eq!(b.resident_slot(0, 1)?, None);
        assert_eq!(fills, [Fill { expert: 2, slot: 1 }]);
        Ok(())
    }

    #[test]
    fn a_group_counts_the_records_whose_slots_it_gives_away() -> TestResult {
        let mut b = bank(2, 2, EvictionPolicy::Lru { second_chance: 0 })?;
        assert_eq!(
            (b.evictions(0), b.evictions(1), b.evicted()),
            (Some(0), None, 0)
        );
        // Free slots are taken; no record is given away.
        plan_landed(&mut b, 0, &[0], true)?;
        plan_landed(&mut b, 0, &[1], true)?;
        assert_eq!(b.evictions(0), Some(0));
        // Both slots hold a record, so each further fill gives one away.
        plan_landed(&mut b, 0, &[2], true)?;
        plan_landed(&mut b, 1, &[3], true)?;
        assert_eq!(
            (b.evictions(0), b.evictions(1), b.evicted()),
            (Some(2), None, 2)
        );
        Ok(())
    }

    #[test]
    fn a_second_chance_spares_a_hit_expert_at_the_head() -> TestResult {
        for (chance, survivor) in [(1, Some(0)), (0, None)] {
            let mut b = bank(
                1,
                2,
                EvictionPolicy::Lru {
                    second_chance: chance,
                },
            )?;
            plan_landed(&mut b, 0, &[0], true)?;
            plan_landed(&mut b, 0, &[0], true)?; // a hit earns expert 0 a reprieve when chances are on
            plan_landed(&mut b, 0, &[1], true)?; // recency: 0 at the head, 1 at the tail
            plan_landed(&mut b, 0, &[2], true)?;
            assert_eq!(b.resident_slot(0, 0)?, survivor);
        }
        Ok(())
    }

    #[test]
    fn a_scan_into_a_full_group_parks_its_fills_at_the_head() -> TestResult {
        let mut b = bank(1, 4, EvictionPolicy::Lru { second_chance: 0 })?;
        plan_landed(&mut b, 0, &[0, 1, 2, 3], true)?;
        // Full: a prefill batch fills expert 4 and parks it, its hit (expert 3) keeps its place.
        let scan = plan_landed(&mut b, 0, &[3, 4], false)?;
        assert_eq!(scan, [Fill { expert: 4, slot: 0 }]);
        assert_eq!(b.groups[0].head, 0);
        // The next decode miss takes the parked slot, not the generation's working set.
        let next = plan_landed(&mut b, 0, &[5], true)?;
        assert_eq!(next, [Fill { expert: 5, slot: 0 }]);
        for e in 1..4 {
            assert!(b.resident_slot(0, e)?.is_some());
        }
        Ok(())
    }

    #[test]
    fn a_scan_into_a_filling_group_is_an_ordinary_fill() -> TestResult {
        let mut b = bank(1, 4, EvictionPolicy::Lru { second_chance: 0 })?;
        plan_landed(&mut b, 0, &[0, 1], false)?;
        assert_eq!(b.groups[0].tail, 1);
        Ok(())
    }

    #[test]
    fn the_production_q2_bank_gets_the_slots_the_fork_logs() -> TestResult {
        // GLM-5.3-Flash UD-Q2_K_XL: three record layouts, a 78000 MiB bank on 2 MiB pages.
        let mut main: Vec<u32> = (3..=10).collect();
        main.extend(13..=43);
        let layouts = vec![
            BankGroupLayout::new(main, 8_060_928, 8_060_928)?,
            BankGroupLayout::new(vec![11], 10_878_976, 10_878_976)?,
            BankGroupLayout::new(vec![12, 44], 9_306_112, 9_306_112)?,
        ];
        let g = BankGeometry::plan(78_000 << 20, 2 << 20, Routing::new(46, 288, 8)?, layouts)?;
        let got: Vec<(u64, u32)> = g
            .groups()
            .iter()
            .map(|g| (g.slot_stride(), g.n_slots()))
            .collect();
        assert_eq!(
            got,
            [(8_388_608, 8912), (12_582_912, 204), (10_485_760, 421)]
        );
        Ok(())
    }

    #[test]
    fn plans_reject_what_the_bank_cannot_hold() -> TestResult {
        let mut b = bank(2, 3, LFU)?;
        assert_eq!(
            b.plan(2, &[0], true, true).err(),
            Some(BankError::UnknownLayer(2))
        );
        assert_eq!(
            b.plan(0, &[8], true, true).err(),
            Some(BankError::ExpertOutOfRange {
                layer: 0,
                expert: 8
            })
        );
        assert_eq!(
            b.plan(0, &[0, 1, 2, 3], true, true).err(),
            Some(BankError::TooManyExperts {
                layer: 0,
                selected: 4,
                n_slots: 3
            })
        );
        // Layer 1's three experts fill the group and stay protected while layer 0 plans.
        b.protect(1, &[0, 1, 2])?;
        b.plan(1, &[0, 1, 2], true, true)?;
        b.protect(0, &[5])?;
        assert_eq!(
            b.plan(0, &[5], true, true).err(),
            Some(BankError::NoEvictableSlot { layer: 0 })
        );
        check_invariants(&b);
        Ok(())
    }

    #[test]
    fn geometry_rejects_bad_layouts() -> TestResult {
        let l = |layers: Vec<u32>| BankGroupLayout::new(layers, 4096, 4096);
        let r = Routing::new(4, 8, 2)?;
        assert_eq!(
            BankGeometry::plan(1 << 20, 4096, r, vec![l(vec![4])?]).err(),
            Some(BankError::LayerOutOfRange(4))
        );
        for (n_layer, n_expert, n_used) in [
            (0, 8, 2),
            (4, 0, 1),
            (4, 8, 0),
            (4, 8, 9),
            (1 << 16, 1 << 16, 8),
        ] {
            assert_eq!(
                Routing::new(n_layer, n_expert, n_used).err(),
                Some(BankError::BadRouting {
                    n_layer,
                    n_expert,
                    n_used
                })
            );
        }
        assert_eq!(
            BankGeometry::plan(1 << 20, 3000, r, vec![l(vec![0])?]).err(),
            Some(BankError::BadAlignment(3000))
        );
        assert_eq!(
            BankGeometry::plan(1 << 20, 4096, r, vec![l(vec![0, 1])?, l(vec![1])?]).err(),
            Some(BankError::LayerInTwoGroups(1))
        );
        // A group whose budget fits fewer than `n_used` slots becomes uncached (`0` slots, `0` region bytes).
        let uncached = BankGeometry::plan(4096 * 2, 4096, r, vec![l(vec![0])?])?;
        assert_eq!(uncached.groups()[0].n_slots(), 0);
        assert!(!uncached.groups()[0].is_cached());
        assert_eq!(uncached.groups()[0].region_bytes(), 0);
        // Once at least `n_used` slots fit (`stride * (2 + 1)`), the group is cached.
        let cached = BankGeometry::plan(4096 * 3, 4096, r, vec![l(vec![0])?])?;
        assert_eq!(cached.groups()[0].n_slots(), 2);
        assert!(cached.groups()[0].is_cached());
        assert_eq!(cached.groups()[0].region_bytes(), 4096 * 3);
        assert_eq!(
            BankGroupLayout::new(vec![0], 4097, 4096).err(),
            Some(BankError::BadRecord {
                payload_bytes: 4097,
                record_bytes: 4096
            })
        );
        // Never more slots than keys.
        let g = BankGeometry::plan(1 << 30, 4096, r, vec![l(vec![0])?])?;
        assert_eq!(g.groups()[0].n_slots(), 8);
        Ok(())
    }

    #[test]
    fn uncached_groups_allocate_zero_region_and_serve_without_disturbing_cached_groups()
    -> TestResult {
        // Mixed 3-group model at a 2048 MiB budget: the 39-layer and 2-layer groups fit >= 8
        // slots, while layer 11's single-layer group fits only 4 (< n_used = 8) -> 0 slots.
        let mut main_layers: Vec<u32> = (3..=10).collect();
        main_layers.extend(13..=43);
        let mk_layouts = || -> Result<Vec<BankGroupLayout>, BankError> {
            Ok(vec![
                BankGroupLayout::new(main_layers.clone(), 8_060_928, 8_060_928)?,
                BankGroupLayout::new(vec![11], 10_878_976, 10_878_976)?,
                BankGroupLayout::new(vec![12, 44], 9_306_112, 9_306_112)?,
            ])
        };

        let runtime_geom = BankGeometry::plan(
            2048 << 20,
            2 << 20,
            Routing::new(46, 288, 8)?,
            mk_layouts()?,
        )?;
        let runtime_slots: Vec<(u32, bool, u64)> = runtime_geom
            .groups()
            .iter()
            .map(|g| (g.n_slots(), g.is_cached(), g.region_bytes()))
            .collect();
        assert_eq!(
            runtime_slots,
            [
                (233, true, 8_388_608 * 234),
                (0, false, 0),
                (10, true, 10_485_760 * 11),
            ]
        );

        // Placement-planner mode (`n_used == 1`): the 4-slot group stays cached (`4 >= 1`),
        // and a 0-byte budget produces `[0, 0, 0]` cleanly in one multi-group call.
        let place_geom = BankGeometry::plan(
            2048 << 20,
            2 << 20,
            Routing::new(46, 288, 1)?,
            mk_layouts()?,
        )?;
        let place_slots: Vec<u32> = place_geom
            .groups()
            .iter()
            .map(GroupGeometry::n_slots)
            .collect();
        assert_eq!(place_slots, [233, 4, 10]);

        let zero_geom = BankGeometry::plan(0, 2 << 20, Routing::new(46, 288, 8)?, mk_layouts()?)?;
        assert!(
            zero_geom
                .groups()
                .iter()
                .all(|g| g.n_slots() == 0 && g.region_bytes() == 0)
        );

        // Build a compact mixed bank (`n_used == 4`): group 0 (layers 0..5) gets 5 slots, while
        // group 1 (layers 5..9) fits only 3 (< `n_used`) -> 0 slots (uncached).
        let mixed_layouts = vec![
            BankGroupLayout::new((0..5).collect(), 4096, 4096)?,
            BankGroupLayout::new((5..9).collect(), 65_536, 65_536)?,
        ];
        // Total payload = 5 * 8 * 4096 + 4 * 8 * 65_536 = 163_840 + 2_097_152 = 2_260_992.
        // At 3/20 budget (339_149 B): group 0 gets 24_576 B (`24_576 / 4096 - 1 = 5 >= 4` slots),
        // group 1 gets 314_572 B (`314_572 / 65_536 - 1 = 3 < 4` -> 0 slots).
        let mixed_geom = BankGeometry::plan(339_149, 4096, Routing::new(9, 8, 4)?, mixed_layouts)?;
        assert_eq!(mixed_geom.groups()[0].n_slots(), 5);
        assert_eq!(mixed_geom.groups()[1].n_slots(), 0);
        assert_eq!(mixed_geom.groups()[1].region_bytes(), 0);

        let mut b = ExpertBank::new(&mixed_geom, LFU);
        assert_eq!(b.is_layer_cached(0), Ok(true));
        assert_eq!(b.is_layer_cached(5), Ok(false));
        assert_eq!(b.is_layer_cached(9), Err(BankError::UnknownLayer(9)));
        assert_eq!(b.resident_slot(5, 0), Ok(None));
        assert_eq!(
            b.resident_slot(5, 8),
            Err(BankError::ExpertOutOfRange {
                layer: 5,
                expert: 8
            })
        );

        // Fill and protect 4 of the 5 slots of group 0 across cached layers 2 and 3.
        select_read(&mut b, 2, RoutingKind::Decode, &[0, 1])?;
        select_read(&mut b, 3, RoutingKind::Decode, &[2, 3])?;

        // Run every `RoutingKind` across four distinct uncached layers `5..9` (enough distinct
        // layers to overwrite the entire `PROTECTED_LAYERS == 4` ring if uncached layers ever
        // entered it): each returns `Selection::Uncached` and leaves `ProtectedWindow` untouched.
        assert_eq!(
            b.select(5, RoutingKind::Decode, &[3, 1, 3])?,
            Selection::Uncached { selected: 2 }
        );
        assert_eq!(
            b.select(6, RoutingKind::DecodeColumns, &[0, 1, 2, 3, 4, 5, 6, 7])?,
            Selection::Uncached { selected: 8 }
        );
        assert_eq!(
            b.select(7, RoutingKind::PromptBank, &[2, 2, 6])?,
            Selection::Uncached { selected: 2 }
        );
        assert_eq!(
            b.select(8, RoutingKind::PromptStaged, &[])?,
            Selection::Uncached { selected: 0 }
        );
        assert_eq!(
            b.select(5, RoutingKind::Decode, &[8]),
            Err(BankError::ExpertOutOfRange {
                layer: 5,
                expert: 8
            })
        );

        // Layers 2 and 3 still occupy 4 of the 5 slots of group 0 and remain protected in the
        // 4-layer window, leaving only 1 evictable slot when layer 0 requests 2 misses.
        assert_eq!(
            b.select(0, RoutingKind::Decode, &[6, 7]),
            Err(BankError::NoEvictableSlot { layer: 0 })
        );
        check_invariants(&b);
        Ok(())
    }

    type WideResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn a_planned_slot_is_resident_only_once_its_record_lands() -> WideResult {
        let mut b = bank(1, 4, EvictionPolicy::Lru { second_chance: 0 })?;
        let planned = b.select(0, RoutingKind::Decode, &[0, 1, 2, 3])?;
        let Selection::Planned(plan) = &planned else {
            return Err("a decode selection of a cached group is planned".into());
        };
        let fills = plan.fills.to_vec();
        assert_eq!(plan.hits, 0);
        // Planned, not landed: every expert has a slot and none is resident.
        for fill in &fills {
            assert_eq!(b.assigned_slot(0, fill.expert)?, Some(fill.slot));
            assert_eq!(b.resident_slot(0, fill.expert)?, None);
        }
        assert_eq!(
            b.select(0, RoutingKind::PromptBank, &[0, 1, 2, 3])?,
            Selection::Looked {
                selected: 4,
                hits: 0
            }
        );
        // A plan that selects one of them again reads it into the same slot, and nothing else.
        assert_eq!(
            b.select(0, RoutingKind::Decode, &[0])?,
            Selection::Planned(FillPlan {
                selected: 1,
                hits: 0,
                fills: &[fills[0]]
            })
        );
        // One record lands: that expert is resident, in that slot, and only that one.
        b.land(0, &fills[1])?;
        assert_eq!(b.resident_slot(0, 1)?, Some(fills[1].slot));
        assert_eq!(b.resident_slot(0, 0)?, None);
        check_invariants(&b);
        // A hit on the landed one, a re-read of the other into its own slot.
        assert_eq!(
            b.select(0, RoutingKind::Decode, &[0, 1])?,
            Selection::Planned(FillPlan {
                selected: 2,
                hits: 1,
                fills: &[fills[0]]
            })
        );
        // Landing again changes nothing.
        b.land(0, &fills[1])?;
        assert_eq!(b.resident_slot(0, 1)?, Some(fills[1].slot));

        // A fill that is not the expert's assignment is refused: another expert's slot, a slot
        // the group does not have, an expert the routing does not have.
        let slot = fills[1].slot;
        assert_eq!(
            b.land(0, &Fill { expert: 2, slot }).err(),
            Some(BankError::StaleFill {
                layer: 0,
                expert: 2,
                slot
            })
        );
        assert_eq!(
            b.land(0, &Fill { expert: 0, slot: 4 }).err(),
            Some(BankError::StaleFill {
                layer: 0,
                expert: 0,
                slot: 4
            })
        );
        assert_eq!(
            b.land(0, &Fill { expert: 8, slot: 0 }).err(),
            Some(BankError::ExpertOutOfRange {
                layer: 0,
                expert: 8
            })
        );
        // A landed record is not voided.
        assert_eq!(
            b.void(0, &fills[1]).err(),
            Some(BankError::FillLanded {
                layer: 0,
                expert: 1,
                slot
            })
        );
        check_invariants(&b);
        Ok(())
    }

    #[test]
    fn a_failed_read_voids_the_assignment_and_frees_the_slot_first() -> TestResult {
        for policy in [
            EvictionPolicy::Lru { second_chance: 0 },
            EvictionPolicy::Lru { second_chance: 3 },
            LFU,
        ] {
            let mut b = bank(1, 3, policy)?;
            let kept = plan_landed(&mut b, 0, &[0, 1], true)?
                .iter()
                .map(|f| (f.expert, f.slot))
                .collect::<Vec<_>>();
            assert_eq!(b.groups[0].n_filled, 2);

            // Expert 2's read fails: its slot was free before and is free again.
            let failed = b.plan(0, &[2], true, true)?.fills.to_vec();
            assert_eq!(failed.len(), 1);
            let free = failed[0].slot;
            b.void(0, &failed[0])?;
            assert_eq!(
                (b.assigned_slot(0, 2)?, b.resident_slot(0, 2)?),
                (None, None)
            );
            assert_eq!(b.groups[0].n_filled, 2);
            assert_eq!(b.groups[0].key_of[free as usize], NIL);
            assert_eq!(b.groups[0].head, free, "a freed slot is the next one used");
            check_invariants(&b);
            // Voiding twice is refused.
            assert_eq!(
                b.void(0, &failed[0]).err(),
                Some(BankError::StaleFill {
                    layer: 0,
                    expert: 2,
                    slot: free
                })
            );
            // The freed slot is the next one used: expert 3 lands in it, experts 0 and 1 keep
            // theirs.
            let next = plan_landed(&mut b, 0, &[3], true)?;
            assert_eq!(
                next,
                [Fill {
                    expert: 3,
                    slot: free
                }]
            );
            for (expert, slot) in &kept {
                assert_eq!(b.resident_slot(0, *expert)?, Some(*slot));
            }
            assert_eq!(b.resident_slot(0, 3)?, Some(free));

            // An eviction whose read fails gives the slot back empty, not to the expert it
            // evicted.
            let evicting = b.plan(0, &[4, 5, 6], true, true)?.fills.to_vec();
            assert_eq!(evicting.len(), 3);
            let refused = evicting[1];
            b.void(0, &refused)?;
            assert_eq!(b.resident_slot(0, refused.expert)?, None);
            assert_eq!(b.assigned_slot(0, refused.expert)?, None);
            for expert in 0..4u32 {
                assert_eq!(b.resident_slot(0, expert)?, None);
            }
            assert_eq!(b.groups[0].n_filled, 2);
            check_invariants(&b);
            // The other two land, and the expert that failed lands in the freed slot when it is
            // selected again.
            b.land(0, &evicting[0])?;
            b.land(0, &evicting[2])?;
            let again = plan_landed(&mut b, 0, &[refused.expert], true)?;
            assert_eq!(again, [refused]);
        }
        Ok(())
    }

    #[test]
    fn lookups_count_only_landed_records() -> TestResult {
        let mut b = bank(1, 4, LFU)?;
        b.select(0, RoutingKind::Decode, &[0, 1])?;
        assert_eq!(
            b.select(0, RoutingKind::PromptBank, &[0, 1])?,
            Selection::Looked {
                selected: 2,
                hits: 0
            }
        );
        plan_landed(&mut b, 0, &[0, 1], true)?;
        assert_eq!(
            b.select(0, RoutingKind::PromptBank, &[0, 1])?,
            Selection::Looked {
                selected: 2,
                hits: 2
            }
        );
        assert_eq!(
            b.select(0, RoutingKind::PromptStaged, &[])?,
            Selection::Looked {
                selected: 0,
                hits: 0
            }
        );
        Ok(())
    }

    const LRU0: EvictionPolicy = EvictionPolicy::Lru { second_chance: 0 };
    const STORE_BYTES: u64 = 1 << 20;

    /// One group of `layers` layers with 8 experts each and `n_slots` slots of 4096-byte
    /// records, and the geometry it was built from.
    fn bank_and_geometry(
        layers: u32,
        n_slots: u32,
    ) -> Result<(ExpertBank, BankGeometry), BankError> {
        let layout = BankGroupLayout::new((0..layers).collect(), 4096, 4096)?;
        let budget = 4096 * (u64::from(n_slots) + 1);
        let geometry = BankGeometry::plan(budget, 4096, Routing::new(layers, 8, 2)?, vec![layout])?;
        assert_eq!(geometry.groups()[0].n_slots(), n_slots);
        Ok((ExpertBank::new(&geometry, LRU0), geometry))
    }

    /// Captures `b`'s state against its own geometry.
    fn capture(b: &ExpertBank, geometry: &BankGeometry) -> Result<BankSnapshot, BankError> {
        b.capture_snapshot(geometry, STORE_BYTES)
    }

    /// The `(model layer, expert)` pairs of a snapshot's first group, in recency order.
    fn entries_of(snapshot: &BankSnapshot) -> Vec<(i32, u16)> {
        snapshot.groups()[0]
            .entries()
            .iter()
            .map(|entry| (entry.key(), entry.uses()))
            .collect()
    }

    /// A snapshot of one group, its entries the `(key, uses)` pairs given.
    fn one_group_snapshot(
        n_layers: u32,
        record_bytes: u64,
        entries: &[(i32, u16)],
    ) -> BankSnapshot {
        BankSnapshot::new(
            STORE_BYTES,
            8,
            n_layers,
            vec![GroupSnapshot::new(
                n_layers,
                record_bytes,
                entries
                    .iter()
                    .map(|&(key, uses)| SnapshotEntry::new(key, uses))
                    .collect(),
            )],
        )
    }

    #[test]
    fn a_snapshot_group_is_ok_when_its_record_bytes_match_and_an_entry_sits_in_its_own_group()
    -> TestResult {
        // Only the record size must match; the layer counts may differ.
        assert!(snapshot_group_ok(4096, 4096));
        assert!(!snapshot_group_ok(4096, 8192));

        // A live bank of two groups: group 0 holds layers 0..45, group 1 the draft layer 45
        // alone (a draft layer that joined the store).
        let mut layer_group = vec![Some(0); 45];
        layer_group.push(Some(1));
        // The draft layer's entries belong to group 1 only.
        assert_eq!(
            snapshot_entry_ok(45 * 8 + 3, 8, &layer_group, 1),
            Some((45, 3))
        );
        assert_eq!(snapshot_entry_ok(45 * 8 + 3, 8, &layer_group, 0), None);
        // And the trunk's entries never cross into the draft group.
        assert_eq!(
            snapshot_entry_ok(4 * 8 + 7, 8, &layer_group, 0),
            Some((4, 7))
        );
        assert_eq!(snapshot_entry_ok(4 * 8 + 7, 8, &layer_group, 1), None);

        let none: [Option<usize>; 3] = [None, None, None];
        // A negative key, a key one past the last layer, and a key that is i32::MAX are all
        // outside the bank.
        assert_eq!(snapshot_entry_ok(-1, 8, &layer_group, 0), None);
        assert_eq!(snapshot_entry_ok(46 * 8, 8, &layer_group, 0), None);
        assert_eq!(snapshot_entry_ok(i32::MAX, 8, &layer_group, 0), None);
        // A bank without experts per layer cannot place anything.
        assert_eq!(snapshot_entry_ok(0, 0, &layer_group, 0), None);
        assert_eq!(snapshot_entry_ok(0, 8, &none, 0), None);
        Ok(())
    }

    #[test]
    fn a_capture_carries_only_landed_residents_in_recency_order_and_round_trips() -> WideResult {
        let (mut b, geometry) = bank_and_geometry(2, 4)?;
        assert_eq!(capture(&b, &geometry)?.total_entries(), 0);
        // Planned, not landed: a capture never carries an unlanded planned slot.
        b.plan(0, &[0, 1], true, true)?;
        assert_eq!(entries_of(&capture(&b, &geometry)?), []);
        for fill in b.plan(0, &[0, 1], true, true)?.fills.to_vec() {
            b.land(0, &fill)?;
        }
        for fill in b.plan(1, &[3, 2], true, true)?.fills.to_vec() {
            b.land(1, &fill)?;
        }
        // Recency, least recent first: layer 0's pair, then layer 1's.
        let saved = capture(&b, &geometry)?;
        let keys: Vec<i32> = saved.groups()[0]
            .entries()
            .iter()
            .map(|entry| entry.key())
            .collect();
        assert_eq!(keys, [0, 1, 10, 11]);
        assert_eq!(saved.total_entries(), 4);
        assert_eq!(
            (saved.store_bytes(), saved.n_expert(), saved.n_layer()),
            (STORE_BYTES, 8, 2)
        );

        // Restoring into a fresh bank of the same shape gives the same capture back, uses
        // included, once the records land.
        let uses: Vec<(i32, u16)> = keys
            .iter()
            .enumerate()
            .map(|(i, &key)| (key, u16::try_from(100 + i).unwrap_or(u16::MAX)))
            .collect();
        let snapshot = one_group_snapshot(2, 4096, &uses);
        let (mut restored, geometry) = bank_and_geometry(2, 4)?;
        let plan = restored.plan_snapshot_restore(&geometry, STORE_BYTES, &snapshot)?;
        let planned: Vec<(u32, u32, u32)> = plan.groups[0]
            .iter()
            .map(|restore| (restore.layer, restore.expert, restore.slot))
            .collect();
        assert_eq!(planned, [(0, 0, 0), (0, 1, 1), (1, 2, 2), (1, 3, 3)]);
        assert_eq!(plan.changed_groups, &[]);
        // Planned, not landed: nothing is resident yet.
        assert_eq!(restored.resident_records(), 0);
        assert_eq!(entries_of(&capture(&restored, &geometry)?), []);
        for restore in &plan.groups[0] {
            restored.land(
                restore.layer,
                &Fill {
                    expert: restore.expert,
                    slot: restore.slot,
                },
            )?;
        }
        assert_eq!(restored.resident_records(), 4);
        assert_eq!(entries_of(&capture(&restored, &geometry)?), uses);
        check_invariants(&restored);
        Ok(())
    }

    #[test]
    fn a_restore_into_a_smaller_bank_keeps_the_most_recent_entries() -> WideResult {
        let (mut b, geometry) = bank_and_geometry(1, 5)?;
        for expert in 0..5u32 {
            let fills = b.plan(0, &[expert], true, true)?.fills.to_vec();
            for fill in &fills {
                b.land(0, fill)?;
            }
        }
        let saved = capture(&b, &geometry)?;
        assert_eq!(saved.total_entries(), 5);
        // Three slots: the two least recent experts (0 and 1) are dropped.
        let (mut small, geometry) = bank_and_geometry(1, 3)?;
        let plan = small.plan_snapshot_restore(&geometry, STORE_BYTES, &saved)?;
        assert_eq!(plan.groups[0].len(), 3);
        for restore in &plan.groups[0] {
            small.land(
                restore.layer,
                &Fill {
                    expert: restore.expert,
                    slot: restore.slot,
                },
            )?;
        }
        let keys: Vec<i32> = capture(&small, &geometry)?.groups()[0]
            .entries()
            .iter()
            .map(|entry| entry.key())
            .collect();
        assert_eq!(keys, [2, 3, 4], "the most recent three survive");
        check_invariants(&small);
        Ok(())
    }

    #[test]
    fn a_restore_into_a_larger_bank_fills_empty_slots_before_it_evicts() -> WideResult {
        let (mut b, geometry) = bank_and_geometry(1, 3)?;
        for expert in 0..3u32 {
            let fills = b.plan(0, &[expert], true, true)?.fills.to_vec();
            for fill in &fills {
                b.land(0, fill)?;
            }
        }
        let saved = capture(&b, &geometry)?;
        let (mut wide, geometry) = bank_and_geometry(1, 5)?;
        let plan = wide.plan_snapshot_restore(&geometry, STORE_BYTES, &saved)?;
        for restore in &plan.groups[0] {
            wide.land(
                restore.layer,
                &Fill {
                    expert: restore.expert,
                    slot: restore.slot,
                },
            )?;
        }
        // The first miss after a restore takes an empty slot: no restored expert is evicted.
        let fills = wide.plan(0, &[3], true, true)?.fills.to_vec();
        for fill in &fills {
            wide.land(0, fill)?;
        }
        assert_eq!(wide.evictions(0), Some(0));
        for expert in 0..4u32 {
            assert!(
                wide.resident_slot(0, expert)?.is_some(),
                "expert {expert} is still resident"
            );
        }
        check_invariants(&wide);
        Ok(())
    }

    #[test]
    fn a_restore_drops_repeated_entries_and_keeps_the_first() -> WideResult {
        let snapshot = one_group_snapshot(
            1,
            4096,
            &[
                (0, 7),
                (1, 9),
                (0, 3), // a repeat of layer 0 expert 0: dropped, the first stays
            ],
        );
        let (mut b, geometry) = bank_and_geometry(1, 4)?;
        let plan = b.plan_snapshot_restore(&geometry, STORE_BYTES, &snapshot)?;
        assert_eq!(plan.groups[0].len(), 2);
        for restore in &plan.groups[0] {
            b.land(
                restore.layer,
                &Fill {
                    expert: restore.expert,
                    slot: restore.slot,
                },
            )?;
        }
        let saved = capture(&b, &geometry)?;
        let keys: Vec<i32> = saved.groups()[0]
            .entries()
            .iter()
            .map(|entry| entry.key())
            .collect();
        assert_eq!(keys, [0, 1]);
        // The first occurrence's uses won.
        let uses: Vec<u16> = saved.groups()[0]
            .entries()
            .iter()
            .map(|entry| entry.uses())
            .collect();
        assert_eq!(uses, [7, 9]);
        check_invariants(&b);
        Ok(())
    }

    #[test]
    fn a_restore_refuses_a_mismatch_without_touching_the_bank() -> WideResult {
        let (mut b, geometry) = bank_and_geometry(1, 3)?;
        for expert in 0..3u32 {
            let fills = b.plan(0, &[expert], true, true)?.fills.to_vec();
            for fill in &fills {
                b.land(0, fill)?;
            }
        }
        let before = capture(&b, &geometry)?;

        let mut refuses =
            |snapshot: &BankSnapshot| b.plan_snapshot_restore(&geometry, STORE_BYTES, snapshot);
        // A store of another size.
        let other_store = BankSnapshot::new(
            STORE_BYTES + 1,
            before.n_expert(),
            before.n_layer(),
            before.groups().to_vec(),
        );
        assert_eq!(
            refuses(&other_store),
            Err(SnapshotRestoreError::StoreBytesMismatch {
                saved: STORE_BYTES + 1,
                live: STORE_BYTES
            })
        );
        // Another count of experts, layers, or groups.
        for (n_expert, n_layer, n_groups) in [(9, 1, 1), (8, 2, 1), (8, 1, 2)] {
            let groups = (0..n_groups)
                .map(|_| GroupSnapshot::new(1, 4096, Vec::new()))
                .collect();
            let other = BankSnapshot::new(STORE_BYTES, n_expert, n_layer, groups);
            let err = refuses(&other).err().ok_or("a refusal was expected")?;
            assert!(
                matches!(
                    err,
                    SnapshotRestoreError::ExpertCountMismatch { .. }
                        | SnapshotRestoreError::LayerCountMismatch { .. }
                        | SnapshotRestoreError::GroupCountMismatch { .. }
                ),
                "{err}"
            );
        }
        // A group whose records weigh another size.
        let other_record = one_group_snapshot(1, 8192, &[(0, 1)]);
        assert_eq!(
            refuses(&other_record),
            Err(SnapshotRestoreError::GroupRecordBytesMismatch {
                group: 0,
                saved: 8192,
                live: 4096
            })
        );
        // A geometry the bank was not built from: two groups where the bank has one.
        let other_geometry = BankGeometry::plan(
            4096 * 7,
            4096,
            Routing::new(2, 8, 2)?,
            vec![
                BankGroupLayout::new(vec![0], 4096, 4096)?,
                BankGroupLayout::new(vec![1], 4096, 4096)?,
            ],
        )?;
        assert_eq!(
            b.plan_snapshot_restore(&other_geometry, STORE_BYTES, &before),
            Err(SnapshotRestoreError::GeometryMismatch)
        );
        // Every refusal left the bank exactly as it was.
        assert_eq!(capture(&b, &geometry)?, before);
        check_invariants(&b);
        Ok(())
    }

    const FLOOR_ALL: u8 = 100;

    #[test]
    fn releasable_bytes_counts_whole_slots_down_to_the_floor() -> TestResult {
        let (b, geometry) = bank_and_geometry(2, 10)?;
        let stride = geometry.groups()[0].slot_stride();
        // Nothing parked: the floor of a 10-slot group is five slots at 50%, and never fewer
        // than the two records one token selects.
        assert_eq!(b.releasable_bytes(&geometry, 50)?, 5 * stride);
        assert_eq!(b.releasable_bytes(&geometry, 0)?, 8 * stride);
        assert_eq!(b.releasable_bytes(&geometry, FLOOR_ALL)?, 0);
        // A tiny group never counts below one token's experts.
        let (small, geometry) = bank_and_geometry(1, 2)?;
        assert_eq!(
            small.releasable_bytes(&geometry, 0)?,
            0,
            "the floor is n_used"
        );
        // Parked slots are not releasable again.
        let (mut b, geometry) = bank_and_geometry(2, 10)?;
        b.release_slots(&geometry, u64::MAX, 50)?;
        assert_eq!(b.releasable_bytes(&geometry, 50)?, 0);
        // The geometry the bank was not built from is refused.
        let other = BankGeometry::plan(
            4096 * 7,
            4096,
            Routing::new(2, 8, 2)?,
            vec![
                BankGroupLayout::new(vec![0], 4096, 4096)?,
                BankGroupLayout::new(vec![1], 4096, 4096)?,
            ],
        )?;
        assert_eq!(
            b.releasable_bytes(&other, 50),
            Err(BankError::GeometryMismatch)
        );
        Ok(())
    }

    #[test]
    fn a_release_parks_the_least_recent_slots_past_the_floor() -> TestResult {
        let (mut b, geometry) = bank_and_geometry(2, 10)?;
        for expert in 0..8u32 {
            plan_landed(&mut b, 0, &[expert], true)?;
        }
        let evictions = b.evictions(0);
        // The floor of 50% keeps five of ten slots active; the release takes the five least
        // recent, free slots included (the two never-filled slots lead the list).
        let released = b.release_slots(&geometry, u64::MAX, 50)?;
        assert_eq!(released, [(0, vec![0, 1, 2, 8, 9])]);
        assert_eq!(b.parked_slots(), 5);
        assert_eq!(b.groups[0].n_parked, 5);
        for slot in [0usize, 1, 2, 8, 9] {
            assert!(b.groups[0].parked[slot], "slot {slot} is parked");
            assert_eq!(b.groups[0].key_of[slot], NIL, "slot {slot} holds nothing");
            assert!(!b.groups[0].landed[slot].load(Ordering::Relaxed));
        }
        // Parking is not an eviction: the records were dropped whole, not given away.
        assert_eq!(b.evictions(0), evictions);
        assert_eq!(b.evictions(0), Some(0));
        assert_eq!(
            b.resident_records(),
            5,
            "experts 3, 4, 5, 6, 7 keep their slots"
        );
        // The parked slots sit at the tail of the recency list, in release order.
        assert_eq!(b.groups[0].tail, 2);
        check_invariants(&b);
        // A second release has nothing left to take past the floor.
        assert_eq!(b.release_slots(&geometry, u64::MAX, 50)?, []);
        Ok(())
    }

    #[test]
    fn a_release_never_takes_a_protected_or_parked_slot() -> TestResult {
        // Six layers, fourteen slots: every layer's two experts land without an eviction.
        let (mut b, geometry) = bank_and_geometry(6, 14)?;
        for layer in 0..6u32 {
            select_read(&mut b, layer, RoutingKind::Decode, &[layer, layer + 1])?;
        }
        // The window keeps the last four distinct cached layers looked up: 2, 3, 4, 5. The
        // release takes layers 0 and 1's slots and the two free ones past them, and never
        // reaches the protected layers.
        let released = b.release_slots(&geometry, u64::MAX, 0)?;
        assert_eq!(released, [(0, vec![0, 1, 2, 3, 12, 13])]);
        for layer in [2_u32, 3, 4, 5] {
            for expert in [layer, layer + 1] {
                assert!(
                    b.resident_slot(layer, expert)?.is_some(),
                    "layer {layer} expert {expert} survives"
                );
            }
        }
        check_invariants(&b);

        // A parked slot is never a victim, whoever walks the list.
        let (mut b, geometry) = bank_and_geometry(2, 10)?;
        for expert in 0..8u32 {
            plan_landed(&mut b, 0, &[expert], true)?;
        }
        b.release_slots(&geometry, 5 * 4096, 0)?;
        assert_eq!(b.parked_slots(), 5);
        // Misses take the head, which is never a parked slot, whatever they evict.
        for step in 0..8u32 {
            let fills = plan_landed(&mut b, 0, &[step], true)?;
            for fill in &fills {
                assert!(
                    !b.groups[0].parked[fill.slot as usize],
                    "step {step}: a parked slot was given to a miss"
                );
            }
            check_invariants(&b);
        }
        Ok(())
    }

    #[test]
    fn a_capture_carries_no_parked_slot_and_a_cold_reset_unparks_every_slot() -> TestResult {
        let (mut b, geometry) = bank_and_geometry(1, 6)?;
        for expert in 0..6u32 {
            plan_landed(&mut b, 0, &[expert], true)?;
        }
        assert_eq!(capture(&b, &geometry)?.total_entries(), 6);
        b.release_slots(&geometry, 4 * 4096, 0)?;
        let saved = capture(&b, &geometry)?;
        assert_eq!(saved.total_entries(), 2, "the parked slots are not carried");
        let keys: Vec<i32> = saved.groups()[0]
            .entries()
            .iter()
            .map(|entry| entry.key())
            .collect();
        assert_eq!(keys, [4, 5], "the most recent two survive");
        // A cold reset puts every slot back, parked slots included.
        b.reset_cold();
        assert_eq!(b.parked_slots(), 0);
        assert!(b.groups[0].released_order.is_empty());
        check_invariants(&b);
        Ok(())
    }

    #[test]
    fn a_rearm_pops_release_order_backwards_and_demotes_to_the_head() -> TestResult {
        let (mut b, geometry) = bank_and_geometry(2, 10)?;
        for expert in 0..8u32 {
            plan_landed(&mut b, 0, &[expert], true)?;
        }
        // Two releases: the first parks the two free slots and slot 0, the second slots 1
        // and 2 (the release order keeps the walk order).
        b.release_slots(&geometry, 3 * 4096, 0)?;
        b.release_slots(&geometry, 2 * 4096, 0)?;
        assert_eq!(b.groups[0].released_order, [8, 9, 0, 1, 2]);
        // One slot re-armed: the most recently released one, demoted to the head.
        let rearmed = b.rearm_slots(&geometry, u64::MAX, 1)?;
        assert_eq!(rearmed, [(0, vec![2])]);
        assert_eq!(b.parked_slots(), 4);
        assert_eq!(b.groups[0].released_order, [8, 9, 0, 1]);
        assert_eq!(b.groups[0].head, 2, "the re-armed slot leads the list");
        check_invariants(&b);
        // The next miss fills the re-armed slot before any resident record is evicted.
        let fills = plan_landed(&mut b, 0, &[0], true)?;
        assert_eq!(fills, [Fill { expert: 0, slot: 2 }]);
        assert_eq!(
            b.evictions(0),
            Some(0),
            "a free slot was filled, none evicted"
        );
        check_invariants(&b);
        // The byte budget re-arms only what fits, and the rest comes back in order.
        let stride = geometry.groups()[0].slot_stride();
        let rearmed = b.rearm_slots(&geometry, stride * 2, 8)?;
        assert_eq!(rearmed, [(0, vec![0, 1])], "the budget holds two slots");
        assert_eq!(b.parked_slots(), 2);
        // Nothing re-arms past the budget, and an empty budget re-arms nothing.
        assert_eq!(b.rearm_slots(&geometry, stride - 1, 8)?, []);
        assert_eq!(b.parked_slots(), 2);
        let rearmed = b.rearm_slots(&geometry, u64::MAX, 8)?;
        assert_eq!(rearmed, [(0, vec![8, 9])]);
        assert_eq!(b.parked_slots(), 0);
        check_invariants(&b);
        Ok(())
    }

    #[test]
    fn pinning_keeps_parked_slots_behind_the_records_fills_touch() -> TestResult {
        let (mut b, geometry) = bank_and_geometry(1, 8)?;
        for expert in 0..8u32 {
            plan_landed(&mut b, 0, &[expert], true)?;
        }
        b.release_slots(&geometry, 4 * 4096, 0)?;
        // Fills move their slots past the parked ones; a pin pushes the parked back behind.
        plan_landed(&mut b, 0, &[0], true)?;
        plan_landed(&mut b, 0, &[1], true)?;
        assert_ne!(b.groups[0].tail, 3);
        b.pin_parked_to_tail();
        assert_eq!(b.groups[0].tail, 3, "the last parked slot is at the tail");
        // The pinned order follows the release order.
        let mut order = Vec::new();
        let mut s = b.groups[0].head;
        while s != NIL {
            order.push(s);
            s = b.groups[0].next[s as usize];
        }
        assert_eq!(&order[order.len() - 4..], &[0, 1, 2, 3]);
        check_invariants(&b);

        // Across multiple groups, `max_slots` bounds the total re-armed count, not per-group.
        let two_layouts = vec![
            BankGroupLayout::new(vec![0], 4096, 4096)?,
            BankGroupLayout::new(vec![1], 8192, 8192)?,
        ];
        let two_geom = BankGeometry::plan(
            4096 * 7 + 8192 * 7,
            4096,
            Routing::new(2, 8, 2)?,
            two_layouts,
        )?;
        let mut two = ExpertBank::new(&two_geom, EvictionPolicy::Lru { second_chance: 0 });
        two.release_slots(&two_geom, u64::MAX, 0)?;
        let parked_before = two.parked_slots();
        assert!(parked_before >= 6);
        let rearmed_two = two.rearm_slots(&two_geom, u64::MAX, 5)?;
        let count_two: usize = rearmed_two.iter().map(|(_, slots)| slots.len()).sum();
        assert_eq!(count_two, 5, "max_slots caps total slots across all groups");
        assert_eq!(two.parked_slots(), parked_before - 5);
        check_invariants(&two);
        Ok(())
    }

    #[test]
    fn an_applied_selection_keeps_its_slots_out_of_valve_release_until_the_next_plan() -> TestResult
    {
        // Two layers sharing a 6-slot group (8 experts per layer, 2 experts per token).
        let (mut b, geometry) = bank_and_geometry(2, 6)?;
        // An Applied run of all 6 distinct experts fills every slot of the group.
        select_read(&mut b, 0, RoutingKind::Applied, &[0, 1, 2, 3, 4, 5])?;
        // A concurrent valve release while the run is still active must not touch any of its
        // 6 slots, even with a 0% floor.
        assert_eq!(b.release_slots(&geometry, u64::MAX, 0)?, []);
        assert_eq!(b.parked_slots(), 0);
        for expert in 0..6u32 {
            assert!(
                b.resident_slot(0, expert)?.is_some(),
                "expert {expert} of the active Applied run stays resident"
            );
        }
        check_invariants(&b);

        // Once the next Applied plan runs (selecting 2 experts on layer 1), the previous run's
        // pin is replaced: the 4 slots outside layer 1's active run are now releasable.
        select_read(&mut b, 1, RoutingKind::Applied, &[0, 1])?;
        let released = b.release_slots(&geometry, u64::MAX, 0)?;
        assert_eq!(released.len(), 1);
        assert_eq!(released[0].1.len(), 4);
        assert!(b.resident_slot(1, 0)?.is_some());
        assert!(b.resident_slot(1, 1)?.is_some());
        check_invariants(&b);

        // Scan-resistant prefill (`ids.len() > 32 * n_used`, `promote == false`) into a full
        // group demotes its new fills to `head` — right where `release_slots` begins walking —
        // yet `release_slots` must still skip every slot of that active prefill run.
        let (mut scan_bank, scan_geom) = bank_and_geometry(2, 8)?;
        select_read(
            &mut scan_bank,
            0,
            RoutingKind::Applied,
            &[0, 1, 2, 3, 4, 5, 6, 7],
        )?;
        let mut big_prefill = Vec::with_capacity(66);
        for step in 0..66usize {
            big_prefill.push((step % 4) as u32);
        }
        assert!(big_prefill.len() > 32 * 2);
        select_read(&mut scan_bank, 1, RoutingKind::Applied, &big_prefill)?;
        // Layer 1's 4 fills were demoted to `head`, but `release_slots` skips them and only
        // releases layer 0's 4 unretained slots behind them.
        let released = scan_bank.release_slots(&scan_geom, u64::MAX, 0)?;
        assert_eq!(released.len(), 1);
        assert_eq!(released[0].1.len(), 4);
        for expert in 0..4u32 {
            assert!(
                scan_bank.resident_slot(1, expert)?.is_some(),
                "scan-demoted prefill expert {expert} stays resident across valve release"
            );
        }
        check_invariants(&scan_bank);
        Ok(())
    }

    #[test]
    fn lfu_and_second_chance_lru_never_hand_a_parked_slot_to_a_miss_and_usable_slots_tracks_parking()
    -> TestResult {
        // 1. LFU: fill all 6 slots so every unparked slot has `key_of != NIL` and
        //    `frequency > 0`, then park 2 slots (whose `key_of` becomes `NIL`, which would
        //    score `-1.0` if `eligible` ignored `parked`).
        let layout = BankGroupLayout::new(vec![0, 1], 4096, 4096)?;
        let geometry = BankGeometry::plan(4096 * 7, 4096, Routing::new(2, 8, 2)?, vec![layout])?;
        let mut lfu = ExpertBank::new(&geometry, LFU);
        assert_eq!(lfu.usable_slots(0)?, 6);
        select_read(&mut lfu, 0, RoutingKind::Applied, &[0, 1, 2, 3, 4, 5])?;
        select_read(&mut lfu, 1, RoutingKind::Applied, &[0, 1])?;
        let released = lfu.release_slots(&geometry, 2 * 4096, 0)?;
        let parked_lfu = released[0].1.clone();
        assert_eq!(parked_lfu.len(), 2);
        assert_eq!(lfu.usable_slots(0)?, 4);
        assert_eq!(lfu.usable_slots(1)?, 4);
        for (kind, layer) in [(RoutingKind::Decode, 0_u32), (RoutingKind::Applied, 1_u32)] {
            let fills = select_landed(&mut lfu, layer, kind, &[6, 7])?;
            assert!(!fills.is_empty());
            for fill in &fills {
                assert!(
                    !parked_lfu.contains(&fill.slot),
                    "{kind:?} under LFU handed parked slot {} to a miss",
                    fill.slot
                );
            }
            check_invariants(&lfu);
        }

        // Two-phase re-arm (`begin_rearm_slots` / `abort_rearm_slots` / `finish_rearm_slots`)
        // keeps claimed slots parked until `finish_rearm_slots` commits them.
        let claimed = lfu.begin_rearm_slots(&geometry, 4096, 1)?;
        assert_eq!(claimed.len(), 1);
        assert_eq!(
            lfu.usable_slots(0)?,
            4,
            "claimed slots stay parked during unlocked page take"
        );
        lfu.abort_rearm_slots(&geometry, &claimed)?;
        assert_eq!(lfu.usable_slots(0)?, 4);
        let claimed = lfu.begin_rearm_slots(&geometry, 4096, 1)?;
        lfu.finish_rearm_slots(&geometry, &claimed)?;
        assert_eq!(lfu.usable_slots(0)?, 5);
        lfu.rearm_slots(&geometry, u64::MAX, 8)?;
        assert_eq!(lfu.usable_slots(0)?, 6);
        check_invariants(&lfu);

        // 2. LRU with second chance: fill all 6 slots, park 2 slots, then hit the 4 unparked
        //    residents so each earns a reprieve AND moves past the parked slots — leaving the
        //    2 parked slots at `head`, where the second-chance victim scan starts and wraps.
        let mut sc = ExpertBank::new(&geometry, EvictionPolicy::Lru { second_chance: 2 });
        select_read(&mut sc, 0, RoutingKind::Applied, &[0, 1, 2, 3, 4, 5])?;
        select_read(&mut sc, 1, RoutingKind::Applied, &[0, 1])?;
        let released_sc = sc.release_slots(&geometry, 2 * 4096, 0)?;
        let parked_sc = released_sc[0].1.clone();
        assert_eq!(parked_sc.len(), 2);
        // Hit every resident expert still in the bank so they move to the tail with `chance > 0`
        // and push the 2 parked slots to `head`.
        for layer in [0_u32, 1] {
            for expert in 0..6u32 {
                if sc.resident_slot(layer, expert)?.is_some() {
                    select_read(&mut sc, layer, RoutingKind::Applied, &[expert])?;
                }
            }
        }
        assert!(
            parked_sc.contains(&sc.groups[0].head),
            "parked slots now lead the recency list"
        );
        let fills = select_landed(&mut sc, 0, RoutingKind::Applied, &[6, 7])?;
        assert_eq!(fills.len(), 2);
        for fill in &fills {
            assert!(
                !parked_sc.contains(&fill.slot),
                "second-chance LRU handed parked slot {} to a miss",
                fill.slot
            );
        }
        assert_eq!(sc.usable_slots(0)?, 4);
        check_invariants(&sc);
        Ok(())
    }
}
