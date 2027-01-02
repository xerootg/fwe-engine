//! Conversation-local ring of sequence checkpoints for partial prompt-prefix reuse.
//!
//! Each prefill chunk boundary can capture a checkpoint of the conversation's engine state at
//! that exact token count. A later request whose prompt shares only a prefix with a resident
//! conversation (an edited turn, a retried request) restores the longest checkpointed prefix
//! instead of paying for the whole prompt again. The ring holds the newest
//! `max_checkpoints` entries, keeps at least `min_step` tokens between entries, and looks a
//! prompt up strictly: at least one prompt token must remain to evaluate, so a prompt equal
//! to a checkpoint's tokens reuses an earlier entry rather than all of its tokens.

use super::vision::{ImageSpan, image_spans_compatible_up_to, spans_before};

/// One captured checkpoint: the exact prompt/committed tokens and image spans at capture, the
/// conversation's admission id, and the architecture's opaque engine checkpoint.
#[derive(Debug, Clone)]
pub(super) struct SeqCheckpointEntry<T>
where
    T: Clone,
{
    /// Exact token count `N >= 1` the checkpoint captured.
    token_count: usize,
    /// The `N` prompt/committed tokens at capture.
    tokens: Box<[u32]>,
    /// Image spans starting strictly before `token_count`.
    image_spans: Box<[ImageSpan]>,
    /// The conversation's `last_admitted` at capture.
    task_id: u64,
    payload: T,
}

impl<T: Clone> SeqCheckpointEntry<T> {
    pub(super) fn token_count(&self) -> usize {
        self.token_count
    }

    pub(super) fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub(super) fn image_spans(&self) -> &[ImageSpan] {
        &self.image_spans
    }

    pub(super) fn payload(&self) -> &T {
        &self.payload
    }
}

/// Heap accounting for a checkpoint payload: the model-backed engine reports its copied
/// buffers, the fake engine's marker payload reports none.
pub(super) trait CheckpointPayload {
    fn checkpoint_bytes(&self) -> usize;
}

impl CheckpointPayload for crate::engine::EngineCheckpoint {
    fn checkpoint_bytes(&self) -> usize {
        self.allocated_bytes()
    }
}

impl CheckpointPayload for usize {
    fn checkpoint_bytes(&self) -> usize {
        0
    }
}

/// Bounded, strictly ascending ring of checkpoints for one conversation, generic over the
/// engine's checkpoint payload so the model-backed slot and the fake engine share it.
#[derive(Debug, Clone)]
pub(super) struct SeqCheckpointRing<T>
where
    T: Clone,
{
    max_checkpoints: usize,
    entries: Vec<SeqCheckpointEntry<T>>,
    /// Strictly ascending `token_count` of the entries, kept in step with `entries`.
    lengths: Vec<usize>,
}

impl<T: Clone> SeqCheckpointRing<T> {
    /// A ring holding at most `max_checkpoints` entries (`0` disables checkpoints).
    pub(super) fn new(max_checkpoints: usize) -> Self {
        Self {
            max_checkpoints,
            entries: Vec::new(),
            lengths: Vec::new(),
        }
    }

    #[cfg(test)]
    pub(super) fn max_checkpoints(&self) -> usize {
        self.max_checkpoints
    }

    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The cached strictly ascending token counts, borrowable into a scheduler snapshot with
    /// zero allocation.
    pub(super) fn lengths(&self) -> &[usize] {
        &self.lengths
    }

    /// The newest entry's captured tokens, or an empty slice.
    pub(super) fn newest_tokens(&self) -> &[u32] {
        self.entries
            .last()
            .map_or(&[], |entry| entry.tokens.as_ref())
    }

    /// The newest entry's captured image spans, or an empty slice.
    pub(super) fn newest_image_spans(&self) -> &[ImageSpan] {
        self.entries
            .last()
            .map_or(&[], |entry| entry.image_spans.as_ref())
    }

    /// The newest entry's token count.
    pub(super) fn last_token_count(&self) -> Option<usize> {
        self.entries.last().map(|entry| entry.token_count)
    }

    /// Iterates the ring oldest-first as `(token_count, tokens, payload)` triples (the disk
    /// tier's serialization order).
    pub(super) fn iter_entries(&self) -> impl Iterator<Item = (usize, &[u32], &T)> {
        self.entries
            .iter()
            .map(|entry| (entry.token_count, entry.tokens.as_ref(), &entry.payload))
    }

    /// Whether an intermediate chunk boundary at `n_tokens` should capture: checkpoints are
    /// enabled, the boundary has tokens, and the first capture or one at least `min_step`
    /// past the newest.
    pub(super) fn should_capture_intermediate(&self, n_tokens: usize, min_step: usize) -> bool {
        self.max_checkpoints > 0
            && n_tokens > 0
            && (self.is_empty() || n_tokens >= self.last_token_count().unwrap_or(0) + min_step)
    }

    /// Inserts a checkpoint at `token_count`, compacting the ring first.
    ///
    /// No-op when checkpoints are disabled, the boundary has no tokens, or the token slice
    /// does not match the count. With `min_step > 0` the compaction walk (newest to oldest)
    /// keeps an entry when it belongs to the same task, is the oldest, or sits close enough
    /// to the incoming checkpoint or to the previously kept entry; every other entry is
    /// dropped so kept checkpoints stay at least `min_step` apart. An entry at exactly
    /// `token_count` is superseded, the oldest is evicted while the ring is full, and the new
    /// entry lands keeping the strictly ascending token-count order.
    pub(super) fn insert(
        &mut self,
        token_count: usize,
        tokens: &[u32],
        image_spans: &[ImageSpan],
        task_id: u64,
        min_step: usize,
        payload: T,
    ) {
        if self.max_checkpoints == 0 || token_count == 0 || tokens.len() != token_count {
            return;
        }
        if min_step > 0 {
            let mut next = token_count;
            let mut drop_at: Vec<usize> = Vec::new();
            for idx in (0..self.entries.len()).rev() {
                let cur = &self.entries[idx];
                let keep = cur.task_id == task_id
                    || idx == 0
                    || cur.token_count.saturating_add(min_step) >= token_count
                    || cur.token_count.saturating_add(min_step) <= next;
                if keep {
                    next = cur.token_count;
                } else {
                    drop_at.push(idx);
                }
            }
            for idx in drop_at {
                self.entries.remove(idx);
            }
        }
        self.entries
            .retain(|entry| entry.token_count != token_count);
        while self.entries.len() >= self.max_checkpoints {
            self.entries.remove(0);
        }
        let pos = self
            .entries
            .partition_point(|entry| entry.token_count < token_count);
        self.entries.insert(
            pos,
            SeqCheckpointEntry {
                token_count,
                tokens: tokens.to_vec().into_boxed_slice(),
                image_spans: spans_before(image_spans, token_count),
                task_id,
                payload,
            },
        );
        self.refresh_lengths();
    }

    /// The newest entry whose tokens and image spans are a strict prefix of `prompt_tokens`
    /// and `prompt_spans`: at least one prompt token must remain to evaluate, so a checkpoint at
    /// exactly `prompt_tokens.len()` never matches and an earlier one is reused instead.
    pub(super) fn best_for_prompt(
        &self,
        prompt_tokens: &[u32],
        prompt_spans: &[ImageSpan],
    ) -> Option<&SeqCheckpointEntry<T>> {
        let max_reuse = prompt_tokens.len().saturating_sub(1);
        self.entries.iter().rev().find(|entry| {
            entry.token_count <= max_reuse
                && prompt_tokens[..entry.token_count] == *entry.tokens
                && image_spans_compatible_up_to(&entry.image_spans, prompt_spans, entry.token_count)
        })
    }

    /// Drops every checkpoint past `n_past` (one at exactly `n_past` stays, so a second
    /// branch from the same checkpoint also hits it).
    pub(super) fn truncate_to(&mut self, n_past: usize) {
        self.entries.retain(|entry| entry.token_count <= n_past);
        self.refresh_lengths();
    }

    /// Clears every checkpoint.
    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.lengths.clear();
    }

    /// Rebinds every entry's payload through `rebind` (in ring order), keeping the captured
    /// tokens and counts; any failure aborts before any entry is replaced.
    pub(super) fn try_map_payloads<E>(
        &mut self,
        mut rebind: impl FnMut(&T) -> Result<T, E>,
    ) -> Result<(), E> {
        let mut rebound = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            rebound.push(rebind(&entry.payload)?);
        }
        for (entry, payload) in self.entries.iter_mut().zip(rebound) {
            entry.payload = payload;
        }
        Ok(())
    }

    /// Heap bytes the ring's copies occupy: every entry's token array, image-span table, plus
    /// its payload.
    pub(super) fn allocated_bytes(&self) -> usize
    where
        T: CheckpointPayload,
    {
        self.entries
            .iter()
            .map(|entry| {
                core::mem::size_of_val(&*entry.tokens)
                    .saturating_add(core::mem::size_of_val(&*entry.image_spans))
                    .saturating_add(entry.payload.checkpoint_bytes())
            })
            .sum()
    }

    fn refresh_lengths(&mut self) {
        self.lengths.clear();
        self.lengths
            .extend(self.entries.iter().map(|e| e.token_count));
    }
}

#[cfg(test)]
mod tests;
