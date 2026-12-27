//! Expert-routing traces as the fork's MoE cache appends them (`LLAMA_EXPERT_STORE_TRACE`).
//!
//! A trace is a sequence of records, each little-endian `i32`: `layer`, `n_ids`, `kind`, then
//! `n_ids` expert ids. `kind` is 0 for one decode token, 1 for several decode columns, 2 for a
//! prompt batch through the prefill bank (every token's selections, with multiplicity) and 3
//! for a staged prompt batch (the set of used experts). The file is opened for append, so a
//! server restart can cut a record short; [`TraceReader`] then skips ahead to the next whole
//! record and counts the bytes it skipped.
//!
//! A position holds a whole record when its header is plausible (layer and kind in range, a
//! count within `max_ids` that is positive unless the kind is a staged batch, the payload inside the file), every id is below
//! `n_expert`, and what follows is the end of the file, a cut header (fewer than twelve bytes)
//! or another plausible header. The successor check keeps a torn payload from swallowing the
//! next record's header as ids. After a torn record the reader resumes four bytes on and
//! advances four bytes at a time to the next whole record. Near a tear the boundary can be
//! ambiguous; the skipped byte count bounds the ids that can be miscounted.

use core::fmt;

use fwe_core::expert_bank::{BankError, ExpertBank, Fill, RoutingKind, Selection};

const HEADER_BYTES: usize = 12;

/// The ranges a plausible record stays in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceLimits {
    /// Layers are below this.
    pub n_layer: u32,
    /// Expert ids are below this.
    pub n_expert: u32,
    /// A record carries at most this many ids.
    pub max_ids: u32,
}

/// One whole record, borrowing its ids from the trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoutingRecord<'a> {
    pub layer: u32,
    pub kind: RoutingKind,
    ids_le: &'a [u8],
}

impl RoutingRecord<'_> {
    /// The expert ids, in recorded order.
    pub fn ids(&self) -> impl ExactSizeIterator<Item = u32> + '_ {
        self.ids_le
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
    }

    #[must_use]
    pub const fn n_ids(&self) -> usize {
        self.ids_le.len() / 4
    }
}

/// Reads the whole records of a trace in order, skipping torn ones.
#[derive(Debug)]
pub struct TraceReader<'a> {
    data: &'a [u8],
    limits: TraceLimits,
    off: usize,
    gaps: u64,
    gap_bytes: u64,
}

/// What a finished read skipped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceDamage {
    /// Torn records resynchronised over.
    pub gaps: u64,
    /// Bytes skipped at those gaps.
    pub gap_bytes: u64,
    /// Bytes after the last whole record too short to hold a header.
    pub trailing_bytes: u64,
}

impl<'a> TraceReader<'a> {
    #[must_use]
    pub const fn new(data: &'a [u8], limits: TraceLimits) -> Self {
        Self {
            data,
            limits,
            off: 0,
            gaps: 0,
            gap_bytes: 0,
        }
    }

    /// What the reader has skipped so far; final once [`Iterator::next`] returned `None`.
    #[must_use]
    pub const fn damage(&self) -> TraceDamage {
        TraceDamage {
            gaps: self.gaps,
            gap_bytes: self.gap_bytes,
            trailing_bytes: (self.data.len() - self.off) as u64,
        }
    }

    fn i32_at(&self, o: usize) -> i32 {
        let b = &self.data[o..o + 4];
        i32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }

    /// Layer, id count and kind of a plausible header at `o`, payload bounds not checked.
    fn header_fields(&self, o: usize) -> Option<(u32, usize, RoutingKind)> {
        if self.data.len() - o < HEADER_BYTES {
            return None;
        }
        let layer = u32::try_from(self.i32_at(o))
            .ok()
            .filter(|&l| l < self.limits.n_layer)?;
        let n_ids = u32::try_from(self.i32_at(o + 4))
            .ok()
            .filter(|&k| k <= self.limits.max_ids)?;
        let kind = match self.i32_at(o + 8) {
            0 => RoutingKind::Decode,
            1 => RoutingKind::DecodeColumns,
            2 => RoutingKind::PromptBank,
            3 => RoutingKind::PromptStaged,
            _ => return None,
        };
        // Only a staged batch can select nothing (its set of used experts was empty).
        if n_ids == 0 && kind != RoutingKind::PromptStaged {
            return None;
        }
        Some((layer, n_ids as usize, kind))
    }

    /// The whole record at `o` and where it ends.
    fn record_at(&self, o: usize) -> Option<(RoutingRecord<'a>, usize)> {
        let (layer, n_ids, kind) = self.header_fields(o)?;
        let start = o + HEADER_BYTES;
        let end = n_ids.checked_mul(4)?.checked_add(start)?;
        if end > self.data.len() {
            return None;
        }
        let successor_ok =
            self.data.len() - end < HEADER_BYTES || self.header_fields(end).is_some();
        if !successor_ok {
            return None;
        }
        let ids_le = &self.data[start..end];
        let ids_ok = ids_le
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .all(|x| u32::try_from(x).is_ok_and(|x| x < self.limits.n_expert));
        ids_ok.then_some((
            RoutingRecord {
                layer,
                kind,
                ids_le,
            },
            end,
        ))
    }
}

impl<'a> Iterator for TraceReader<'a> {
    type Item = RoutingRecord<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.data.len() - self.off < HEADER_BYTES {
            return None;
        }
        if let Some((record, end)) = self.record_at(self.off) {
            self.off = end;
            return Some(record);
        }
        self.gaps += 1;
        let mut o = self.off + 4;
        while self.data.len().saturating_sub(o) >= HEADER_BYTES {
            if let Some((record, end)) = self.record_at(o) {
                self.gap_bytes += (o - self.off) as u64;
                self.off = end;
                return Some(record);
            }
            o += 4;
        }
        let o = o.min(self.data.len());
        self.gap_bytes += (o - self.off) as u64;
        self.off = o;
        None
    }
}

/// Totals of a trace replayed through an [`ExpertBank`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReplayReport {
    /// Records per [`RoutingKind`], in declaration order.
    pub records: [u64; 4],
    /// Distinct experts the decode records selected, summed over records.
    pub decode_selected: u64,
    /// Of those, resident when planned.
    pub decode_hits: u64,
    /// Records read in by the decode plans.
    pub decode_fills: u64,
    /// Distinct experts the prompt records selected, summed over records.
    pub prompt_selected: u64,
    /// Of those, resident.
    pub prompt_hits: u64,
    /// FNV-1a 64 over every record's effect, see [`replay`].
    pub digest: u64,
}

impl ReplayReport {
    /// Decode hits over decode selections, the hit rate the fork's cache logs.
    #[must_use]
    pub fn decode_hit_rate(&self) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let rate = self.decode_hits as f64 / self.decode_selected.max(1) as f64;
        rate
    }
}

const FNV_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv_u32(mut h: u64, v: u32) -> u64 {
    for b in v.to_le_bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(FNV_PRIME);
    }
    h
}

/// How a replay selects what a trace recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Consumer {
    /// The recorded kinds, with the protection they give.
    Recorded,
    /// A consumer that applies its plan before it plans again: every decode record is planned
    /// as [`RoutingKind::Applied`], which protects nothing, and a prompt record is only looked
    /// up.
    Synchronous,
}

/// A record the bank refused, by its index among the whole records read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayError {
    pub record: u64,
    pub source: BankError,
}

impl fmt::Display for ReplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "trace record {}: {}", self.record, self.source)
    }
}

impl std::error::Error for ReplayError {}

/// Replays every whole record of `reader` through `bank` ([`ExpertBank::select`]).
///
/// The digest folds, per record, little-endian `u32`s: layer, kind (0 to 3), then for a plan
/// the hit count, the fill count and each fill's expert and slot; for a lookup the selected
/// and hit counts; for an uncached group (`0` slots) `u32::MAX` and the selected count. Two
/// banks that make the same decisions give the same digest. Every fill is landed before the
/// next record is read, as the fork's cache reads it before it goes on.
pub fn replay(
    reader: &mut TraceReader<'_>,
    bank: &mut ExpertBank,
) -> Result<ReplayReport, ReplayError> {
    replay_as(reader, bank, Consumer::Recorded)
}

/// Replays every whole record of `reader` through `bank` as `consumer` selects it
/// ([`replay`] for [`Consumer::Recorded`]). The digest folds each record by the kind it was
/// recorded as, so two consumers' digests differ only where their decisions do.
pub fn replay_as(
    reader: &mut TraceReader<'_>,
    bank: &mut ExpertBank,
    consumer: Consumer,
) -> Result<ReplayReport, ReplayError> {
    let mut report = ReplayReport {
        digest: FNV_BASIS,
        ..ReplayReport::default()
    };
    let mut ids: Vec<u32> = Vec::new();
    let mut fills: Vec<Fill> = Vec::new();
    for record in reader {
        ids.clear();
        fills.clear();
        ids.extend(record.ids());
        // A trace records four kinds; the fifth is never read from one.
        let kind_index = match record.kind {
            RoutingKind::Decode => 0,
            RoutingKind::DecodeColumns => 1,
            RoutingKind::PromptBank => 2,
            RoutingKind::PromptStaged => 3,
            RoutingKind::Applied => continue,
        };
        report.records[kind_index as usize] += 1;
        let mut h = fnv_u32(fnv_u32(report.digest, record.layer), kind_index);
        // The record just counted, numbered from zero.
        let index = report.records.iter().sum::<u64>() - 1;
        let kind = match (consumer, record.kind) {
            (Consumer::Recorded, recorded) => recorded,
            (Consumer::Synchronous, RoutingKind::Decode | RoutingKind::DecodeColumns) => {
                RoutingKind::Applied
            }
            (Consumer::Synchronous, RoutingKind::PromptBank | RoutingKind::PromptStaged) => {
                RoutingKind::PromptStaged
            }
            (Consumer::Synchronous, RoutingKind::Applied) => RoutingKind::Applied,
        };
        let selection = bank
            .select(record.layer, kind, &ids)
            .map_err(|source| ReplayError {
                record: index,
                source,
            })?;
        match selection {
            Selection::Planned(plan) => {
                report.decode_selected += plan.selected as u64;
                report.decode_hits += plan.hits as u64;
                report.decode_fills += plan.fills.len() as u64;
                h = fnv_u32(h, u32::try_from(plan.hits).unwrap_or(u32::MAX));
                h = fnv_u32(h, u32::try_from(plan.fills.len()).unwrap_or(u32::MAX));
                for f in plan.fills {
                    h = fnv_u32(fnv_u32(h, f.expert), f.slot);
                }
                fills.extend_from_slice(plan.fills);
            }
            Selection::Looked { selected, hits } => {
                report.prompt_selected += selected as u64;
                report.prompt_hits += hits as u64;
                h = fnv_u32(h, u32::try_from(selected).unwrap_or(u32::MAX));
                h = fnv_u32(h, u32::try_from(hits).unwrap_or(u32::MAX));
            }
            Selection::Uncached { selected } => {
                match record.kind {
                    RoutingKind::Decode | RoutingKind::DecodeColumns | RoutingKind::Applied => {
                        report.decode_selected += selected as u64;
                    }
                    RoutingKind::PromptBank | RoutingKind::PromptStaged => {
                        report.prompt_selected += selected as u64;
                    }
                }
                h = fnv_u32(
                    fnv_u32(h, u32::MAX),
                    u32::try_from(selected).unwrap_or(u32::MAX),
                );
            }
        }
        // The fork's cache reads every fill before it is looked up again; so does the replay.
        for fill in &fills {
            bank.land(record.layer, fill)
                .map_err(|source| ReplayError {
                    record: index,
                    source,
                })?;
        }
        report.digest = h;
    }
    Ok(report)
}
