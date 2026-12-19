//! One conversation's resident state, held apart from the runner that advances it.
//!
//! A runner owns the weights' scratch arenas and advances exactly one bound [`SeqState`] at a
//! time. Everything a conversation needs to continue bit-identically after another conversation
//! ran on the same runner lives here: the layer caches (KV rows, recurrent and convolution
//! state, indexer rows, MTP draft KV), the final hidden columns of the last trunk pass (the MTP
//! head and speculative verification read them on the next step), and the hidden state of the
//! last MTP draft step (chained drafting reads it). Swapping the bound state is a pointer swap:
//! no row is copied and no arithmetic changes, so a conversation's tokens and logits are the
//! same whether it ran alone or interleaved with others.
//!
//! Accelerator-resident state is not part of a [`SeqState`]; a runner whose layers hold device
//! state refuses to swap.

use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_FAMILY: AtomicU64 = AtomicU64::new(1);

/// Identity of the runner shape a [`SeqState`] was allocated for.
///
/// A runner stamps every state it allocates with its family and only binds states of that
/// family, so a cache sized for one configuration can never be bound to another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeqFamily(u64);

impl SeqFamily {
    /// A family no existing runner shares.
    #[must_use]
    pub fn unique() -> Self {
        Self(NEXT_FAMILY.fetch_add(1, Ordering::Relaxed))
    }
}

/// Final hidden columns of the most recent trunk pass over this conversation.
///
/// Columns `0..cols()` are valid and hold absolute positions `start_pos()..start_pos() + cols()`.
#[derive(Debug)]
pub struct TrunkHidden {
    values: Box<[f32]>,
    width: usize,
    start_pos: usize,
    cols: usize,
}

impl TrunkHidden {
    fn new(width: usize, max_cols: usize) -> Option<Self> {
        let len = width.checked_mul(max_cols)?;
        Some(Self {
            values: vec![0.0_f32; len].into_boxed_slice(),
            width,
            start_pos: 0,
            cols: 0,
        })
    }

    /// Number of valid columns (zero before the first pass or after an invalidation).
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Absolute position of column 0.
    #[must_use]
    pub const fn start_pos(&self) -> usize {
        self.start_pos
    }

    /// Width of one column in `f32` values.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Hidden column `col`, or `None` when `col` is not valid.
    #[must_use]
    pub fn col(&self, col: usize) -> Option<&[f32]> {
        if col >= self.cols {
            return None;
        }
        let start = col.checked_mul(self.width)?;
        self.values.get(start..start.checked_add(self.width)?)
    }

    /// The whole column buffer, valid or not (column-major, `width` values per column).
    #[must_use]
    pub fn buffer(&self) -> &[f32] {
        &self.values
    }

    /// The whole column buffer for a pass to write into before [`Self::set_valid`].
    pub fn buffer_mut(&mut self) -> &mut [f32] {
        &mut self.values
    }

    /// Marks columns `0..cols` valid at absolute positions starting at `start_pos`.
    ///
    /// `cols` is clamped to the buffer's capacity.
    pub fn set_valid(&mut self, start_pos: usize, cols: usize) {
        let capacity = self.values.len().checked_div(self.width).unwrap_or(0);
        self.start_pos = start_pos;
        self.cols = cols.min(capacity);
    }

    /// Keeps at most the first `cols` columns valid.
    pub fn truncate(&mut self, cols: usize) {
        self.cols = self.cols.min(cols);
    }

    /// Invalidates every column.
    pub fn clear(&mut self) {
        self.start_pos = 0;
        self.cols = 0;
    }
}

/// Hidden state emitted by the most recent MTP draft step over this conversation.
#[derive(Debug)]
pub struct DraftHidden {
    values: Box<[f32]>,
    pos: Option<usize>,
}

impl DraftHidden {
    fn new(width: usize) -> Self {
        Self {
            values: vec![0.0_f32; width].into_boxed_slice(),
            pos: None,
        }
    }

    /// Position the draft step ran at, or `None` when the hidden state is not valid.
    #[must_use]
    pub const fn pos(&self) -> Option<usize> {
        self.pos
    }

    /// The hidden state, valid or not.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// The hidden state for a draft step to write into before [`Self::set_valid`].
    pub fn values_mut(&mut self) -> &mut [f32] {
        &mut self.values
    }

    /// Marks the hidden state valid for a draft step at `pos`.
    pub fn set_valid(&mut self, pos: usize) {
        self.pos = Some(pos);
    }

    /// Invalidates the hidden state.
    pub fn clear(&mut self) {
        self.pos = None;
    }
}

/// One conversation's resident state for a runner whose layer caches are `C`.
#[derive(Debug)]
pub struct SeqState<C> {
    family: SeqFamily,
    cache: Box<C>,
    trunk: TrunkHidden,
    draft: DraftHidden,
}

impl<C> SeqState<C> {
    /// Wraps `cache` with empty hidden buffers: `trunk_width * max_trunk_cols` values for the
    /// trunk columns and `draft_width` for the draft step. Returns `None` on size overflow.
    #[must_use]
    pub fn new(
        family: SeqFamily,
        cache: Box<C>,
        trunk_width: usize,
        max_trunk_cols: usize,
        draft_width: usize,
    ) -> Option<Box<Self>> {
        Some(Box::new(Self {
            family,
            cache,
            trunk: TrunkHidden::new(trunk_width, max_trunk_cols)?,
            draft: DraftHidden::new(draft_width),
        }))
    }

    /// The runner family this state was allocated for.
    #[must_use]
    pub const fn family(&self) -> SeqFamily {
        self.family
    }

    #[must_use]
    pub fn cache(&self) -> &C {
        &self.cache
    }

    pub fn cache_mut(&mut self) -> &mut C {
        &mut self.cache
    }

    #[must_use]
    pub const fn trunk(&self) -> &TrunkHidden {
        &self.trunk
    }

    pub fn trunk_mut(&mut self) -> &mut TrunkHidden {
        &mut self.trunk
    }

    #[must_use]
    pub const fn draft(&self) -> &DraftHidden {
        &self.draft
    }

    pub fn draft_mut(&mut self) -> &mut DraftHidden {
        &mut self.draft
    }

    /// Borrows the cache and both hidden buffers at once.
    pub fn parts_mut(&mut self) -> (&mut C, &mut TrunkHidden, &mut DraftHidden) {
        (&mut self.cache, &mut self.trunk, &mut self.draft)
    }

    /// Invalidates both hidden buffers (the cache is untouched).
    pub fn clear_hidden(&mut self) {
        self.trunk.clear();
        self.draft.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trunk_columns_are_valid_only_after_a_pass() -> Result<(), &'static str> {
        let mut seq =
            SeqState::new(SeqFamily::unique(), Box::new(()), 3, 2, 3).ok_or("size overflow")?;
        assert!(seq.trunk().col(0).is_none());
        seq.trunk_mut().buffer_mut()[3..6].copy_from_slice(&[1.0, 2.0, 3.0]);
        seq.trunk_mut().set_valid(7, 2);
        assert_eq!(seq.trunk().col(1), Some(&[1.0_f32, 2.0, 3.0][..]));
        assert_eq!(seq.trunk().start_pos(), 7);
        assert!(seq.trunk().col(2).is_none());
        seq.trunk_mut().truncate(1);
        assert!(seq.trunk().col(1).is_none());
        seq.trunk_mut().set_valid(0, 99);
        assert_eq!(seq.trunk().cols(), 2, "valid columns clamp to capacity");
        seq.clear_hidden();
        assert_eq!(seq.trunk().cols(), 0);
        Ok(())
    }

    #[test]
    fn draft_hidden_tracks_its_position() -> Result<(), &'static str> {
        let mut seq =
            SeqState::new(SeqFamily::unique(), Box::new(()), 1, 1, 2).ok_or("size overflow")?;
        assert_eq!(seq.draft().pos(), None);
        seq.draft_mut().values_mut().copy_from_slice(&[4.0, 5.0]);
        seq.draft_mut().set_valid(11);
        assert_eq!(seq.draft().pos(), Some(11));
        assert_eq!(seq.draft().values(), &[4.0, 5.0]);
        seq.draft_mut().clear();
        assert_eq!(seq.draft().pos(), None);
        Ok(())
    }

    #[test]
    fn families_are_distinct() {
        assert_ne!(SeqFamily::unique(), SeqFamily::unique());
    }
}
