//! Byte-bounded RAM prompt cache parking whole conversations between slots.
//!
//! When a slot must give up its resident conversation to serve an unrelated prompt (or a
//! bigger slot takes the conversation over), the conversation's full engine state and its
//! sequence checkpoints are parked here as a byte stream. A later request whose prompt
//! extends or partially matches a parked entry restores that state instead of paying a cold
//! prefill. Entries are matched strictly as whole-entry prefixes, or through their
//! checkpoints' partial prefixes; the cache never advertises itself (the scheduler signals
//! still describe resident slot state only) and never touches an idle slot.

use std::collections::VecDeque;
use std::num::NonZeroUsize;

use super::checkpoint::{CheckpointPayload, SeqCheckpointRing};
use super::prompt_cache_disk::{ClaimedEntry, PromptCacheDisk};
use super::vision::{ImageSpan, PromptKey, prefix_matches_with_spans};

/// The `--cache-ram` limit: disabled, bounded to a byte count, or unbounded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PromptCacheLimit {
    Disabled,
    Bounded(NonZeroUsize),
    Unlimited,
}

impl PromptCacheLimit {
    /// Whether parked entries are kept at all.
    pub(super) const fn is_enabled(self) -> bool {
        !matches!(self, Self::Disabled)
    }

    /// The byte cap of a `Bounded` limit.
    pub(super) const fn bound(self) -> Option<usize> {
        match self {
            Self::Disabled | Self::Unlimited => None,
            Self::Bounded(cap) => Some(cap.get()),
        }
    }
}

/// Owned components yielded by [`PromptCacheEntry::into_parts`].
pub(super) type PromptCacheParts<C> = (
    Box<[u32]>,
    Box<[ImageSpan]>,
    Box<[u8]>,
    SeqCheckpointRing<C>,
);

/// One parked conversation: its committed tokens, image spans, the serialized engine state, the
/// conversation's checkpoints, and the heap bytes the entry occupies.
#[derive(Debug, Clone)]
pub(super) struct PromptCacheEntry<C>
where
    C: Clone + CheckpointPayload,
{
    /// The conversation's committed tokens at parking (`len >= 1`).
    tokens: Box<[u32]>,
    /// The conversation's committed image spans at parking.
    image_spans: Box<[ImageSpan]>,
    /// The conversation's serialized engine state.
    state_bytes: Box<[u8]>,
    /// The conversation's sequence checkpoints, ready to rebind on restore.
    checkpoints: SeqCheckpointRing<C>,
    /// `state_bytes.len() + checkpoints.allocated_bytes() + tokens.len() * 4 + image_spans bytes`.
    entry_bytes: usize,
}

impl<C: Clone + CheckpointPayload> PromptCacheEntry<C> {
    pub(super) fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub(super) fn image_spans(&self) -> &[ImageSpan] {
        &self.image_spans
    }

    pub(super) fn into_parts(self) -> PromptCacheParts<C> {
        (
            self.tokens,
            self.image_spans,
            self.state_bytes,
            self.checkpoints,
        )
    }

    /// The longest strict-prefix match of `(prompt, prompt_spans)` against this entry: the whole
    /// entry when the prompt continues it (at least one prompt token left to evaluate), otherwise
    /// the entry's best matching checkpoint.
    pub(super) fn reusable_for_prompt(&self, prompt: &[u32], prompt_spans: &[ImageSpan]) -> usize {
        if self.tokens.len() < prompt.len()
            && prefix_matches_with_spans(&self.tokens, &self.image_spans, prompt, prompt_spans)
        {
            self.tokens.len()
        } else {
            self.checkpoints
                .best_for_prompt(prompt, prompt_spans)
                .map_or(0, |c| c.token_count())
        }
    }
}

/// The RAM prompt cache: oldest-first, byte-bounded, prefix-coherent.
#[derive(Debug, Clone)]
pub(super) struct PromptCache<C>
where
    C: Clone + CheckpointPayload,
{
    limit: PromptCacheLimit,
    entries: VecDeque<PromptCacheEntry<C>>,
    total_bytes: usize,
}

impl<C: Clone + CheckpointPayload> PromptCache<C> {
    pub(super) fn new(limit: PromptCacheLimit) -> Self {
        Self {
            limit,
            entries: VecDeque::new(),
            total_bytes: 0,
        }
    }

    pub(super) const fn is_enabled(&self) -> bool {
        self.limit.is_enabled()
    }

    /// Whether an entry of `entry_bytes` can fit inside the configured `--cache-ram` cap
    /// (`false` when disabled or when `Bounded(cap)` is smaller than `entry_bytes` on its own,
    /// avoiding allocating and serializing an oversized state buffer only to discard it).
    pub(super) const fn can_fit(&self, entry_bytes: usize) -> bool {
        match self.limit {
            PromptCacheLimit::Disabled => false,
            PromptCacheLimit::Unlimited => true,
            PromptCacheLimit::Bounded(cap) => entry_bytes <= cap.get(),
        }
    }

    /// Parked entry count.
    pub(super) fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Parked entry count (test view).
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Removes and returns the newest parked entry (the caller owns its bytes now), or
    /// `None` when the cache is empty.
    pub(super) fn pop_newest(&mut self) -> Option<PromptCacheEntry<C>> {
        let entry = self.entries.pop_back()?;
        self.total_bytes = self.total_bytes.saturating_sub(entry.entry_bytes);
        Some(entry)
    }

    /// Total heap bytes parked (test view).
    #[cfg(test)]
    pub(super) const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Corrupts one parked entry's serialized state (test hook for the cold-fallback path).
    #[cfg(test)]
    pub(super) fn corrupt_state_bytes(&mut self, idx: usize) {
        let entry = &mut self.entries[idx];
        if let Some(first) = entry.state_bytes.first_mut() {
            *first = first.wrapping_add(1);
        }
    }

    /// Accounted heap bytes of parked entry `idx` (test view).
    #[cfg(test)]
    pub(super) fn entry_bytes(&self, idx: usize) -> Option<usize> {
        self.entries.get(idx).map(|entry| entry.entry_bytes)
    }

    /// Replaces one parked entry's serialized state bytes in tests (e.g. with a valid stream
    /// omitted `last_trunk_hidden` to exercise MTP restore guards).
    #[cfg(test)]
    pub(super) fn replace_state_bytes(&mut self, idx: usize, state_bytes: Box<[u8]>) {
        if let Some(entry) = self.entries.get_mut(idx) {
            self.total_bytes = self.total_bytes.saturating_sub(entry.entry_bytes);
            entry.entry_bytes = state_bytes
                .len()
                .saturating_add(entry.checkpoints.allocated_bytes())
                .saturating_add(entry.tokens.len() * 4)
                .saturating_add(core::mem::size_of_val(&*entry.image_spans));
            entry.state_bytes = state_bytes;
            self.total_bytes = self.total_bytes.saturating_add(entry.entry_bytes);
        }
    }

    /// Whether any parked entry already starts with `(tokens, spans)` (the new entry would be a
    /// strict prefix of a parked one with identical image spans, so parking it adds nothing).
    pub(super) fn has_prompt(&self, tokens: &[u32], spans: &[ImageSpan]) -> bool {
        self.entries.iter().any(|entry| {
            prefix_matches_with_spans(tokens, spans, &entry.tokens, &entry.image_spans)
        })
    }

    /// Removes every parked entry whose tokens and image spans the new conversation extends
    /// (the new entry supersedes them).
    pub(super) fn erase_prefixes(&mut self, tokens: &[u32], spans: &[ImageSpan]) {
        let before = self.entries.len();
        self.entries.retain(|entry| {
            !prefix_matches_with_spans(&entry.tokens, &entry.image_spans, tokens, spans)
        });
        if self.entries.len() != before {
            self.recount_bytes();
        }
    }

    fn recount_bytes(&mut self) {
        self.total_bytes = self
            .entries
            .iter()
            .map(|entry| entry.entry_bytes)
            .fold(0usize, usize::saturating_add);
    }

    /// The best parked entry for `prompt` versus what the slot already holds, plus the
    /// running best `(reusable, f_keep)` the scan leaves behind, so the disk tier can
    /// compete against the RAM winner: scans oldest-to-newest, skips entries larger than
    /// the slot's context, requires a strict prefix match with at least a quarter of the
    /// entry kept (`f_keep`, so large parked prompts are not trashed for a few tokens),
    /// and picks an entry only when it beats both the slot's current `f_keep` and its
    /// reusable token count.
    pub(super) fn find_better_and_best(
        &self,
        prompt: &[u32],
        prompt_spans: &[ImageSpan],
        slot_n_ctx: usize,
        slot_reusable: usize,
        slot_f_keep: f32,
    ) -> (Option<usize>, usize, f32) {
        let mut best_reusable = slot_reusable;
        let mut best_f_keep = slot_f_keep;
        let mut best_idx = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            if entry.tokens.len() > slot_n_ctx {
                continue;
            }
            let reusable = entry.reusable_for_prompt(prompt, prompt_spans);
            if reusable == 0 {
                continue;
            }
            let f_keep = reusable as f32 / entry.tokens.len() as f32;
            if f_keep < 0.25 {
                continue;
            }
            if f_keep >= best_f_keep && reusable > best_reusable {
                best_reusable = reusable;
                best_f_keep = f_keep;
                best_idx = Some(idx);
            }
        }
        (best_idx, best_reusable, best_f_keep)
    }

    /// Removes and returns the entry at `idx` (the caller owns its bytes now), or `None`
    /// when the index is stale.
    pub(super) fn take(&mut self, idx: usize) -> Option<PromptCacheEntry<C>> {
        let entry = self.entries.remove(idx)?;
        self.total_bytes = self.total_bytes.saturating_sub(entry.entry_bytes);
        Some(entry)
    }

    /// Parks `entry`: refuses when disabled, empty, already covered by a parked entry, or —
    /// under a bound — too large for the cap on its own (existing entries are never evicted
    /// to make room for an entry that could not fit afterwards anyway). Otherwise replaces
    /// the entries the new one supersedes, evicts oldest-first until it fits — handing every
    /// evicted entry to `spill` (the disk tier) instead of dropping it — and appends it.
    pub(super) fn save(
        &mut self,
        entry: PromptCacheEntry<C>,
        spill: &mut dyn FnMut(PromptCacheEntry<C>),
    ) -> bool {
        if !self.limit.is_enabled()
            || entry.tokens.is_empty()
            || self.has_prompt(&entry.tokens, &entry.image_spans)
        {
            return false;
        }
        if let Some(cap) = self.limit.bound()
            && entry.entry_bytes > cap
        {
            return false;
        }
        self.erase_prefixes(&entry.tokens, &entry.image_spans);
        if let Some(cap) = self.limit.bound() {
            while !self.entries.is_empty()
                && self.total_bytes.saturating_add(entry.entry_bytes) > cap
            {
                if let Some(evicted) = self.take(0) {
                    spill(evicted);
                }
            }
        }
        self.total_bytes = self.total_bytes.saturating_add(entry.entry_bytes);
        self.entries.push_back(entry);
        true
    }
}

impl<C: Clone + CheckpointPayload> PromptCacheEntry<C> {
    /// Builds an entry from its parts, computing the heap accounting once.
    pub(super) fn new(
        tokens: &[u32],
        image_spans: &[ImageSpan],
        state_bytes: Box<[u8]>,
        checkpoints: SeqCheckpointRing<C>,
    ) -> Self {
        let entry_bytes = state_bytes
            .len()
            .saturating_add(checkpoints.allocated_bytes())
            .saturating_add(tokens.len() * 4)
            .saturating_add(image_spans.len().saturating_mul(size_of::<ImageSpan>()));
        Self {
            tokens: tokens.to_vec().into_boxed_slice(),
            image_spans: image_spans.to_vec().into_boxed_slice(),
            state_bytes,
            checkpoints,
            entry_bytes,
        }
    }
}

/// Scores what a slot's resident state offers `(prompt, prompt_spans)`: its whole committed
/// prefix when `prompt` continues it (leaving at least one token to evaluate), its best
/// matching checkpoint otherwise, or `(0, -1.0)` when the slot has no reusable state so any
/// valid parked entry wins tie-breaks deterministically.
pub(super) fn slot_prefix_score(
    reusable: bool,
    resident_tokens: &[u32],
    resident_spans: &[ImageSpan],
    best_checkpoint_tokens: Option<usize>,
    prompt: &[u32],
    prompt_spans: &[ImageSpan],
) -> (usize, f32) {
    if !reusable || resident_tokens.is_empty() {
        (0, -1.0_f32)
    } else if resident_tokens.len() < prompt.len()
        && prefix_matches_with_spans(resident_tokens, resident_spans, prompt, prompt_spans)
    {
        (resident_tokens.len(), 1.0_f32)
    } else if let Some(reusable_ckpt) = best_checkpoint_tokens {
        (
            reusable_ckpt,
            reusable_ckpt as f32 / resident_tokens.len() as f32,
        )
    } else {
        (0, 0.0_f32)
    }
}

/// A cached entry selected across the RAM and disk prompt-cache tiers.
pub(super) enum TwoTierChoice<C>
where
    C: Clone + CheckpointPayload,
{
    Ram(PromptCacheEntry<C>),
    Disk(ClaimedEntry),
}

impl<C: Clone + CheckpointPayload> TwoTierChoice<C> {
    pub(super) fn tokens(&self) -> &[u32] {
        match self {
            Self::Ram(entry) => entry.tokens(),
            Self::Disk(entry) => entry.tokens(),
        }
    }

    pub(super) fn image_spans(&self) -> &[ImageSpan] {
        match self {
            Self::Ram(entry) => entry.image_spans(),
            Self::Disk(entry) => entry.image_spans(),
        }
    }
}

/// Selects and removes/claims the best cached entry across `ram` and `disk` that beats
/// `(slot_reusable, slot_f_keep)`. The RAM tier scans oldest-first; the disk tier competes
/// against the RAM winner under the same rule (`max_checkpoints` bounding which serialized
/// checkpoints are usable on restore) and is claimed before touching RAM so a superior disk
/// entry leaves the RAM candidate cached.
pub(super) fn claim_best_two_tier<C>(
    ram: &mut PromptCache<C>,
    disk: Option<&PromptCacheDisk>,
    key: PromptKey<'_>,
    slot_n_ctx: usize,
    max_checkpoints: usize,
    slot_reusable: usize,
    slot_f_keep: f32,
) -> Option<TwoTierChoice<C>>
where
    C: Clone + CheckpointPayload,
{
    let (ram_idx, best_reusable, best_f_keep) = ram.find_better_and_best(
        key.tokens,
        key.image_spans,
        slot_n_ctx,
        slot_reusable,
        slot_f_keep,
    );
    if let Some(claimed) = disk.and_then(|tier| {
        tier.claim_better(
            key.tokens,
            key.image_spans,
            slot_n_ctx,
            max_checkpoints,
            best_reusable,
            best_f_keep,
        )
    }) {
        return Some(TwoTierChoice::Disk(claimed));
    }
    ram_idx
        .and_then(|idx| ram.take(idx))
        .map(TwoTierChoice::Ram)
}

#[cfg(test)]
mod tests;
