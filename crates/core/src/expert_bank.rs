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
//! Plans reuse buffers sized at construction; planning allocates nothing.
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
//! slots the memory valve parks, the self-prefetch's untraced early plan of a layer's own
//! experts, the switch that makes every prefill fill promote, and the protection-window moves of
//! prediction lookups. Slots always use byte stride; the fork's block-padded stride
//! (byte stride off) is not offered.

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
        }
    }
}

impl std::error::Error for BankError {}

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
                        // tail; the counts only fall, so the search ends.
                        let mut s = g.head;
                        while s != NIL {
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
                    _ => g.head,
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
    /// A selection of a consumer that applies its plan before it plans again. The plan protects
    /// nothing, since nothing reads a plan's slots once the next plan is made, and its victim
    /// search may take any slot outside the plan: under LFU as under LRU, a plan of no more
    /// distinct experts than the group has slots always lands. Recency and use counts move as
    /// they do for a decode plan.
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
                self.plan(layer, ids, promote, false)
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

#[cfg(test)]
mod tests {
    use super::*;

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

    struct Lcg(u64);
    impl Lcg {
        fn below(&mut self, n: u32) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 33) % u64::from(n)) as u32
        }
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
            let mut rng = Lcg(7);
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
                    let mut rng = Lcg(seed * 7919 + u64::from(n_slots));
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
        let mut rng = Lcg(11);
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
}
