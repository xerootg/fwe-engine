//! Model-neutral trunk execution and speculative draft-head contracts.
//!
//! Each architecture owns its configuration and weight-provider trait (`Self::Weights`), while
//! exposing one uniform sequence-binding, prefill, decode, logit-projection, and snapshot-rollback
//! surface through [`ModelRunner`] and (when the architecture includes a Multi-Token Prediction
//! head) [`DraftHead`].

use core::fmt;

use fwe_core::tensor::MAX_DECODE_COLUMNS;

use crate::cache::LayerCache;
use crate::seq_state::SeqState;

/// One conversation's single-token decode column inside a [`ColumnPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnEntry {
    seq_id: usize,
    token_id: u32,
}

impl ColumnEntry {
    /// Creates a decode column advancing conversation `seq_id` by `token_id`.
    #[must_use]
    pub const fn new(seq_id: usize, token_id: u32) -> Self {
        Self { seq_id, token_id }
    }

    /// Conversation index (`0..capacity`) advanced by this column.
    #[must_use]
    pub const fn seq_id(self) -> usize {
        self.seq_id
    }

    /// Input token id fed to this conversation's trunk on this decode step.
    #[must_use]
    pub const fn token_id(self) -> u32 {
        self.token_id
    }
}

/// Validation failure constructing a [`ColumnPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnPlanError {
    /// A decode batch requires at least one column.
    Empty,
    /// Column count exceeds [`MAX_DECODE_COLUMNS`].
    TooManyColumns { actual: usize, max: usize },
    /// Two columns name the same conversation `seq_id` (a multi-conversation decode batch
    /// advances each participating sequence by exactly one token).
    DuplicateSeqId { seq_id: usize },
}

impl fmt::Display for ColumnPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("decode column plan must contain at least one column"),
            Self::TooManyColumns { actual, max } => {
                write!(f, "decode column count {actual} exceeds maximum {max}")
            }
            Self::DuplicateSeqId { seq_id } => {
                write!(
                    f,
                    "decode column plan repeats conversation {seq_id}; each sequence advances at most one token per decode batch"
                )
            }
        }
    }
}

impl std::error::Error for ColumnPlanError {}

/// Validated, zero-allocation plan for one equal-sequence (`1` token per conversation) decode
/// forward pass across `1..=MAX_DECODE_COLUMNS` distinct conversations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnPlan {
    entries: [ColumnEntry; MAX_DECODE_COLUMNS],
    tokens: [u32; MAX_DECODE_COLUMNS],
    len: usize,
}

impl ColumnPlan {
    /// Validates `1 <= entries.len() <= MAX_DECODE_COLUMNS` and pairwise-distinct `seq_id`s,
    /// storing the packed token array inline for zero-allocation dispatch.
    pub fn new(entries: &[ColumnEntry]) -> Result<Self, ColumnPlanError> {
        let len = entries.len();
        if len == 0 {
            return Err(ColumnPlanError::Empty);
        }
        if len > MAX_DECODE_COLUMNS {
            return Err(ColumnPlanError::TooManyColumns {
                actual: len,
                max: MAX_DECODE_COLUMNS,
            });
        }
        let mut stored = [ColumnEntry::new(0, 0); MAX_DECODE_COLUMNS];
        let mut tokens = [0u32; MAX_DECODE_COLUMNS];
        for (i, &entry) in entries.iter().enumerate() {
            for prev in &entries[..i] {
                if prev.seq_id == entry.seq_id {
                    return Err(ColumnPlanError::DuplicateSeqId {
                        seq_id: entry.seq_id,
                    });
                }
            }
            stored[i] = entry;
            tokens[i] = entry.token_id;
        }
        Ok(Self {
            entries: stored,
            tokens,
            len,
        })
    }

    /// Number of decode columns (`1..=MAX_DECODE_COLUMNS`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Always `false` for a constructed [`ColumnPlan`] (`len() >= 1`).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Column entries in batch order (`0..len()`).
    #[must_use]
    pub fn entries(&self) -> &[ColumnEntry] {
        &self.entries[..self.len]
    }

    /// Input token ids in batch order (`0..len()`).
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens[..self.len]
    }

    /// Leading column (`entries()[0]`), bound as the runner's primary sequence.
    #[must_use]
    pub const fn head(&self) -> ColumnEntry {
        self.entries[0]
    }

    /// Trailing columns (`entries()[1..len()]`), passed as `other_seqs` to
    /// [`ModelRunner::forward_decode_batch`].
    #[must_use]
    pub fn tail(&self) -> &[ColumnEntry] {
        &self.entries[1..self.len]
    }
}

/// Stateful, zero-hot-path-allocation trunk runner for one model family.
///
/// Implementations own scratch arenas sized for a single active [`SeqState<Self::Cache>`] and
/// switch conversations by pointer swap ([`Self::swap_sequence`]). State-transition methods
/// (`swap_sequence`, `reset`, `forward_decode_batch`, `forward_verify_batch`, `restore_trunk`)
/// carry mandatory family, poison, and snapshot provenance checks and therefore provide no
/// default bodies.
pub trait ModelRunner {
    /// Host-resident per-sequence layer cache stack.
    type Cache: LayerCache;

    /// Architecture-specific weight and accelerator-hook provider (`?Sized` so trait-object
    /// providers such as `dyn Qwen35Weights` and `dyn Qwen4WeightProvider` work directly).
    type Weights: ?Sized;

    /// Runner error type.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Allocates an empty conversation state compatible with [`Self::swap_sequence`].
    fn new_sequence(&self) -> Result<Box<SeqState<Self::Cache>>, Self::Error>;

    /// Binds `seq` into this runner and writes the previously bound conversation into `*seq`
    /// without copying layer buffers.
    ///
    /// Fails without mutating either state if accelerator-resident state prevents swapping or if
    /// `seq` belongs to a runner of another [`crate::seq_state::SeqFamily`].
    fn swap_sequence(&mut self, seq: &mut Box<SeqState<Self::Cache>>) -> Result<(), Self::Error>;

    /// Pre-allocates an uncaptured reusable rollback snapshot paired with the currently bound
    /// conversation cache.
    fn allocate_trunk_snapshot(
        &self,
    ) -> Result<Box<<Self::Cache as LayerCache>::Snapshot>, Self::Error>;

    /// Resets both host sequence caches and any accelerator-resident layer state on `weights` for
    /// a fresh conversation.
    fn reset(&mut self, weights: &mut Self::Weights) -> Result<(), Self::Error>;

    /// Number of trunk tokens currently committed in the bound conversation.
    fn trunk_position(&self) -> usize;

    /// Exact per-token byte cost of one conversation across every KV-carrying layer
    /// (trunk full attention, indexer histories, and the MTP draft layer).
    fn kv_bytes_per_cell(&self) -> usize;

    /// Bytes physically backing the bound conversation's KV-carrying layers right now.
    fn committed_kv_bytes(&self) -> usize;

    /// Commits physical backing for at least `target_cells` cells of the bound
    /// conversation's KV-carrying layers. Idempotent below the committed length.
    fn reserve_kv_cells(&mut self, target_cells: usize) -> Result<(), Self::Error>;

    /// Releases backing past `keep_cells` cells, never discarding the bound
    /// conversation's active resident tokens.
    fn shrink_kv_cells(&mut self, keep_cells: usize) -> Result<(), Self::Error>;

    /// Maximum prompt columns accepted by [`Self::forward_prefill_chunk`] in a single call.
    fn max_prefill_columns(&self) -> usize {
        fwe_core::tensor::MAX_BATCH_COLUMNS
    }

    /// Cumulative `(router_ties, indexer_cut_ties)` observed across top-k selections on this
    /// runner (`(0, 0)` for architectures without sparse routing/indexing tie counters).
    fn selection_ties(&self) -> (u64, u64) {
        (0, 0)
    }

    /// Saved trunk hidden state for column `col` of the most recent trunk pass, or `None` before
    /// a pass, after `reset`, when poisoned, or when `col` is out of bounds.
    fn trunk_hidden_col(&self, col: usize) -> Option<&[f32]>;

    /// Advances the trunk by `tokens` (`1..=MAX_BATCH_COLUMNS`) and returns `[vocab_size]` logits
    /// for the final column (`tokens.len() - 1`).
    fn forward_columns(
        &mut self,
        weights: &mut Self::Weights,
        tokens: &[u32],
    ) -> Result<&[f32], Self::Error>;

    /// Advances the trunk by `tokens` (`1..=MAX_BATCH_COLUMNS`), projecting `[vocab_size]` logits
    /// for the final column only when `compute_last_logits` is `true`.
    fn forward_prefill_chunk(
        &mut self,
        weights: &mut Self::Weights,
        tokens: &[u32],
        compute_last_logits: bool,
    ) -> Result<Option<&[f32]>, Self::Error>;

    /// Projects `[vocab_size]` logits for saved trunk column `trunk_col` of the most recent trunk
    /// pass without advancing or mutating any layer cache.
    fn project_logits(
        &mut self,
        weights: &mut Self::Weights,
        trunk_col: usize,
    ) -> Result<&[f32], Self::Error>;

    /// Advances `tokens.len()` (`1..=MAX_DECODE_COLUMNS`) distinct conversations by one decode
    /// token each in a single batched trunk and output-head pass, returning column-major
    /// `[tokens.len() * vocab_size]` logits (`col * vocab_size .. (col + 1) * vocab_size`).
    ///
    /// Column `0` advances the runner's currently bound sequence (`tokens[0]`); columns
    /// `1..tokens.len()` advance `other_seqs[0..tokens.len() - 1]` (`tokens[1..]`). Every
    /// participating sequence must belong to this runner's [`crate::seq_state::SeqFamily`], be
    /// healthy, and have capacity for one token; runners holding single-conversation accelerator
    /// state reject `tokens.len() > 1` without mutating any sequence.
    fn forward_decode_batch(
        &mut self,
        weights: &mut Self::Weights,
        other_seqs: &mut [Box<SeqState<Self::Cache>>],
        tokens: &[u32],
    ) -> Result<&[f32], Self::Error>;

    /// Advances a speculative verification batch `tokens` (`2..=MAX_DECODE_COLUMNS`,
    /// `[cur_tok, drafts..]`) while capturing the post-column-0 rollback snapshot into `snap_col0`
    /// so [`Self::restore_trunk`] can rewind rejected draft tokens in place. Subsequent
    /// [`Self::project_logits`] calls inspect columns `0..tokens.len()`.
    fn forward_verify_batch(
        &mut self,
        weights: &mut Self::Weights,
        tokens: &[u32],
        snap_col0: &mut <Self::Cache as LayerCache>::Snapshot,
    ) -> Result<(), Self::Error>;

    /// Atomically restores host and accelerator-resident trunk state to `snapshot`.
    fn restore_trunk(
        &mut self,
        weights: &mut Self::Weights,
        snapshot: &<Self::Cache as LayerCache>::Snapshot,
    ) -> Result<(), Self::Error>;

    /// Compact sequence checkpoint captured at one exact trunk position, paired with this
    /// runner's cache identity so a foreign checkpoint is rejected on restore. Full-attention
    /// KV and draft-KV stay in the slot's cache and are rewound on restore; only the
    /// non-rewindable recurrent/convolution state is copied.
    type Checkpoint: Send + Sync + core::fmt::Debug + 'static;

    /// Whether this runner can capture sequence checkpoints: `false` when the weights or the
    /// runner hold single-conversation state on an accelerator (device state cannot be rewound
    /// around a checkpoint), `true` when the sequence state is host-resident.
    fn supports_checkpoints(&self, weights: &Self::Weights) -> bool;

    /// Captures a checkpoint at the bound conversation's current trunk position `N >= 1`.
    ///
    /// `last_trunk_col` names a saved trunk column that should be carried in the checkpoint
    /// as `N - 1`'s hidden state (so the next MTP sync or draft continues seamlessly after a
    /// restore); a column that does not name absolute position `N - 1` is ignored.
    fn capture_checkpoint(
        &self,
        weights: &Self::Weights,
        last_trunk_col: Option<usize>,
    ) -> Result<Self::Checkpoint, Self::Error>;

    /// Restores a checkpoint captured by this runner's cache: rewinds the in-place KV and
    /// draft cursors to the checkpoint's positions and restores the copied sequence state.
    fn restore_checkpoint(
        &mut self,
        weights: &mut Self::Weights,
        checkpoint: &Self::Checkpoint,
    ) -> Result<(), Self::Error>;

    /// The trunk position `N` the checkpoint captured.
    fn checkpoint_position(checkpoint: &Self::Checkpoint) -> usize;

    /// Heap bytes the checkpoint's copied state occupies.
    fn checkpoint_allocated_bytes(checkpoint: &Self::Checkpoint) -> usize;

    /// Exact byte count [`Self::write_state`] emits for the bound conversation's full
    /// sequence state, refusing an empty conversation (`trunk_position() == 0`).
    fn state_serialized_bytes(
        &self,
        weights: &Self::Weights,
        last_trunk_col: Option<usize>,
    ) -> Result<usize, Self::Error>;

    /// Streams the bound conversation's full sequence state (every layer cache, hidden
    /// column, MTP draft state, and architecture-specific counters) to `dst` in the
    /// architecture's self-describing little-endian format, refusing an empty conversation
    /// and returning the total byte count.
    fn write_state(
        &self,
        weights: &Self::Weights,
        last_trunk_col: Option<usize>,
        dst: &mut dyn std::io::Write,
    ) -> Result<usize, Self::Error>;

    /// Restores a full sequence state from `src` into the bound conversation, validating the
    /// header and sequence bounds against this runner's own configuration before allocating
    /// payload buffers or mutating the bound conversation, and returning the restored token
    /// count. A header or bounds failure leaves the bound conversation untouched; a payload
    /// or trailer failure after mutation started resets the bound conversation clean.
    fn read_state(
        &mut self,
        weights: &mut Self::Weights,
        src: &mut dyn std::io::Read,
    ) -> Result<usize, Self::Error>;

    /// Rebinds `checkpoint` (captured by this runner shape, possibly on a different cache)
    /// onto the currently bound cache: validates its geometry and positions against this
    /// runner and returns a checkpoint carrying this cache's identity and current write-epoch
    /// stamps. Essential when a parked conversation and its checkpoints return into a
    /// different slot before a divergent turn restores one of them.
    fn rebind_checkpoint(
        &self,
        weights: &Self::Weights,
        checkpoint: &Self::Checkpoint,
    ) -> Result<Self::Checkpoint, Self::Error>;

    /// Exact byte count [`Self::write_checkpoint`] emits for `checkpoint`.
    fn checkpoint_serialized_bytes(
        &self,
        weights: &Self::Weights,
        checkpoint: &Self::Checkpoint,
    ) -> Result<usize, Self::Error>;

    /// Streams `checkpoint`'s copied state to `dst` in the architecture's self-describing
    /// little-endian format and returns the total byte count.
    fn write_checkpoint(
        &self,
        weights: &Self::Weights,
        checkpoint: &Self::Checkpoint,
        dst: &mut dyn std::io::Write,
    ) -> Result<usize, Self::Error>;

    /// Reads a checkpoint from `src`, validating the header against this runner's own
    /// configuration and binding it to the currently bound cache's identity and write-epoch
    /// stamps (the checkpoint's position must not exceed the bound position).
    fn read_checkpoint(
        &self,
        weights: &Self::Weights,
        src: &mut dyn std::io::Read,
    ) -> Result<Self::Checkpoint, Self::Error>;
}

/// Optional Multi-Token Prediction (MTP) draft-head contract for a [`ModelRunner`].
pub trait DraftHead: ModelRunner {
    /// Current MTP draft cache sequence length, or `None` when MTP is not configured.
    fn mtp_position(&self) -> Option<usize>;

    /// Runs one MTP draft step from saved trunk column `trunk_col` and `draft_token` at `pos`,
    /// returning `[vocab_size]` next-draft logits.
    fn forward_mtp_draft_from_trunk_col(
        &mut self,
        weights: &mut Self::Weights,
        draft_token: u32,
        trunk_col: usize,
        pos: u32,
    ) -> Result<&[f32], Self::Error>;

    /// Chains a subsequent MTP draft step from the previous draft step's hidden state and
    /// `draft_token` at `pos`, returning `[vocab_size]` next-draft logits.
    fn forward_mtp_draft_from_mtp_hidden(
        &mut self,
        weights: &mut Self::Weights,
        draft_token: u32,
        pos: u32,
    ) -> Result<&[f32], Self::Error>;

    /// Appends one MTP KV/indexer entry from saved trunk column `trunk_col` and `next_token` at
    /// `pos` without projecting draft vocabulary logits.
    fn sync_mtp_kv_from_trunk_col(
        &mut self,
        weights: &mut Self::Weights,
        next_token: u32,
        trunk_col: usize,
        pos: u32,
    ) -> Result<(), Self::Error>;

    /// Rewinds both host and accelerator-resident MTP draft caches to `new_seq_len`.
    fn rollback_mtp_to(
        &mut self,
        weights: &mut Self::Weights,
        new_seq_len: usize,
    ) -> Result<(), Self::Error>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn column_plan_enforces_bounds_and_unique_sequences() -> Result<(), Box<dyn std::error::Error>>
    {
        assert_eq!(ColumnPlan::new(&[]), Err(ColumnPlanError::Empty));
        assert_eq!(
            ColumnPlanError::Empty.to_string(),
            "decode column plan must contain at least one column"
        );

        let too_many: Vec<ColumnEntry> = (0..=MAX_DECODE_COLUMNS)
            .map(|i| ColumnEntry::new(i, i as u32 + 10))
            .collect();
        assert_eq!(
            ColumnPlan::new(&too_many),
            Err(ColumnPlanError::TooManyColumns {
                actual: MAX_DECODE_COLUMNS + 1,
                max: MAX_DECODE_COLUMNS,
            })
        );

        assert_eq!(
            ColumnPlan::new(&[
                ColumnEntry::new(3, 100),
                ColumnEntry::new(1, 200),
                ColumnEntry::new(3, 300),
            ]),
            Err(ColumnPlanError::DuplicateSeqId { seq_id: 3 })
        );

        let single = ColumnPlan::new(&[ColumnEntry::new(4, 42)])?;
        assert!(!single.is_empty());
        assert_eq!(single.len(), 1);
        assert_eq!(single.head(), ColumnEntry::new(4, 42));
        assert!(single.tail().is_empty());
        assert_eq!(single.entries(), &[ColumnEntry::new(4, 42)]);
        assert_eq!(single.tokens(), &[42]);

        let max_entries: Vec<ColumnEntry> = (0..MAX_DECODE_COLUMNS)
            .map(|i| ColumnEntry::new(i * 2 + 1, (i as u32) * 7 + 5))
            .collect();
        let full = ColumnPlan::new(&max_entries)?;
        assert_eq!(full.len(), MAX_DECODE_COLUMNS);
        assert_eq!(full.head(), max_entries[0]);
        assert_eq!(full.tail(), &max_entries[1..]);
        assert_eq!(full.entries(), max_entries.as_slice());
        let want_tokens: Vec<u32> = max_entries.iter().map(|e| e.token_id()).collect();
        assert_eq!(full.tokens(), want_tokens.as_slice());
        Ok(())
    }
}
