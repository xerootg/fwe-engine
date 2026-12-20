//! Model-neutral trunk execution and speculative draft-head contracts.
//!
//! Each architecture owns its configuration and weight-provider trait (`Self::Weights`), while
//! exposing one uniform sequence-binding, prefill, decode, logit-projection, and snapshot-rollback
//! surface through [`ModelRunner`] and (when the architecture includes a Multi-Token Prediction
//! head) [`DraftHead`].

use crate::cache::LayerCache;
use crate::seq_state::SeqState;

/// Stateful, zero-hot-path-allocation trunk runner for one model family.
///
/// Implementations own scratch arenas sized for a single active [`SeqState<Self::Cache>`] and
/// switch conversations by pointer swap ([`Self::swap_sequence`]). State-transition methods
/// (`swap_sequence`, `reset`, `forward_verify_batch`, `restore_trunk`) carry mandatory family,
/// poison, and snapshot provenance checks and therefore provide no default bodies.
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
}

/// Optional Multi-Token Prediction (MTP) draft-head contract for a [`ModelRunner`].
pub trait DraftHead: ModelRunner {
    /// Current MTP draft cache sequence length, or `None` when MTP is not configured.
    fn mtp_position(&self) -> Option<usize>;

    /// Cumulative `(router_ties, indexer_cut_ties)` observed across MTP draft-head top-k selections
    /// on this runner (`(0, 0)` for architectures without sparse MTP routing/indexing).
    fn mtp_selection_ties(&self) -> (u64, u64) {
        (0, 0)
    }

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
