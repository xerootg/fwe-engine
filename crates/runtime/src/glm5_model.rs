//! Hybrid GLM-5.3-Flash (`glm5_next` / GGUF `glm5-next`) trunk runner, per-sequence layer cache,
//! snapshot/restore contracts, and opt-in stage digests.
//!
//! Orchestrates all trunk blocks in the reference fork's CPU rounding order with zero hot-path
//! heap allocations:
//! - 4-stream Manifold-Constrained Hyper-Connections (`hc_embed` x4 at entry, Sinkhorn-20 mixing
//!   before attention and before FFN, `hc_mean` + `output_norm` at trunk exit)
//! - Kimi Delta Attention (`KdaState`: `[128]` per-head lower-bound sigmoid forget gate, `k = 4`
//!   causal depthwise convolution + SiLU, L2 norm, recurrent delta rule, gated RMSNorm)
//! - DeepSeek Sparse Attention (`MlaSpec` absorbed latent attention over 256-padded F16 latent
//!   views + `IndexerSpec` / `KpoolIndexerCache` `k = 4` softmax-pooled F16 keys and open-pool tail)
//! - Leading dense clamped-SwiGLU FFNs followed by 288-expert top-8 sigmoid-routed MoE + shared expert
//! - Reusable zero-allocation [`Glm5TrunkSnapshot`] rollback ([`LayerCache`] / [`ModelRunner`])
//!   plus self-contained [`Glm5PrefixSnapshot`] cold-cache recovery across all `N mod 4` pool phases

use core::fmt;
use core::num::NonZeroUsize;
use core::sync::atomic::{AtomicU64, Ordering};

use fwe_core::attention::KvPrecision;
use fwe_core::backend::BackendError;
use fwe_core::ggml_dot::{DotMatrix, max_activation_scratch_bytes};
use fwe_core::ggml_ops::{OpError, rms_norm};
use fwe_core::glm5::{
    Glm5Config, Glm5Error, Glm5Ffn, Glm5Mixer, HC_MIX, HC_STREAMS, HcCoefficients,
    McHyperConnection,
};
use fwe_core::glm5_ffn::{FfnError, Glm5FfnScratch, Glm5Moe, SwiGlu};
use fwe_core::glm5_indexer::{IndexerError, IndexerSpec, IndexerWeights, KpoolIndexerCache};
use fwe_core::glm5_mla::{
    FA_TILE, MlaAttendScratch, MlaError, MlaProjectScratch, MlaWeights, latent_to_cache,
};
use fwe_core::kda::{KDA_CONV_KERNEL, KdaError, KdaState, KdaWeights};
use fwe_core::quant::{QuantError, f32_to_f16};
use fwe_core::tensor::{MAX_BATCH_COLUMNS, MAX_DECODE_COLUMNS};

use crate::cache::{CacheError, LayerCache};
use crate::runner::{DraftHead, ModelRunner};
use crate::seq_state::{SeqFamily, SeqState};
use crate::stage_digest::{StageDigest, StageId, fork_fnv1a64_f32, fork_fnv1a64_update_f32};

static NEXT_GLM5_CACHE_ID: AtomicU64 = AtomicU64::new(1);

/// Reference fork KV view alignment (`cparams.n_ctx = GGML_PAD(n_ctx, 256)` and
/// `llama_kv_cache::get_n_kv_stream` `pad = 256`).
pub const GLM5_KV_PAD: usize = 256;

/// Maximum prompt `ubatch` columns processed in a single trunk pass (`opdump` single-batch prompt
/// width up to `2048`), enabling tiled CPU flash attention (`n >= 64`) on long prompts while
/// keeping `< 64`-column chunks bit-identical to single-token decode.
pub const GLM5_MAX_UBATCH_COLUMNS: usize = 2048;

/// Mutable matrix-vector dispatch hook separated from immutable layer-weight borrows so zero-lock
/// worker pools (`&mut CpuBackend`) can parallelize output rows without interior locks.
pub trait Glm5MatrixOps {
    /// Executes `matrix * x -> out` using `xq_scratch` for activation quantization.
    ///
    /// Multi-threaded CPU providers parallelize across independent output rows without altering
    /// per-row NEON reduction order, propagating worker/backend errors directly.
    fn dot_mat_vec(
        &mut self,
        matrix: DotMatrix<'_>,
        x: &[f32],
        xq_scratch: &mut [u8],
        out: &mut [f32],
    ) -> Result<(), BackendError>;
}

/// Single-threaded reference [`Glm5MatrixOps`] executing [`DotMatrix::mat_vec_with_scratch`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SequentialMatrixOps;

impl Glm5MatrixOps for SequentialMatrixOps {
    fn dot_mat_vec(
        &mut self,
        matrix: DotMatrix<'_>,
        x: &[f32],
        xq_scratch: &mut [u8],
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        Ok(matrix.mat_vec_with_scratch(x, xq_scratch, out)?)
    }
}

/// Borrowed mixer weights for one trunk layer (`KDA` or `DSA` = `MLA` + `Indexer`).
#[derive(Debug, Clone, Copy)]
pub enum Glm5MixerWeights<'a> {
    Kda(KdaWeights<'a>),
    Dsa {
        mla: MlaWeights<'a>,
        indexer: IndexerWeights<'a>,
    },
}

/// Borrowed FFN weights for one trunk layer (`Dense` SwiGLU or `Moe` routed + shared).
#[derive(Debug, Clone, Copy)]
pub enum Glm5FfnWeights<'a> {
    Dense(SwiGlu<'a>),
    Moe(Glm5Moe<'a>),
}

/// Borrowed weights for one GLM-5.3-Flash trunk block (`0..config.spec().layers()`).
#[derive(Debug, Clone, Copy)]
pub struct Glm5TrunkLayerWeights<'a> {
    pub hc_attn_fn: DotMatrix<'a>,
    pub hc_attn: McHyperConnection,
    pub attn_norm: &'a [f32],
    pub mixer: Glm5MixerWeights<'a>,
    pub hc_ffn_fn: DotMatrix<'a>,
    pub hc_ffn: McHyperConnection,
    pub ffn_norm: &'a [f32],
    pub ffn: Glm5FfnWeights<'a>,
}

/// Borrowed weights for the GLM-5.3-Flash NextN (`blk.{n_layer}`) Multi-Token Prediction block
/// (`SPEC.md` §10 / reference fork `graph_mtp`).
#[derive(Debug, Clone, Copy)]
pub struct Glm5NextnWeights<'a> {
    pub enorm: &'a [f32],
    pub hnorm: &'a [f32],
    pub eh_proj: DotMatrix<'a>,
    pub attn_norm: &'a [f32],
    pub mla: MlaWeights<'a>,
    pub indexer: IndexerWeights<'a>,
    pub ffn_norm: &'a [f32],
    pub moe: Glm5Moe<'a>,
    pub shared_head_norm: &'a [f32],
}

/// Zero-allocation inspection view of the intermediate `graph_mtp` tensors from the most recent
/// committed [`DraftHead::forward_mtp_draft_from_trunk_col`] or
/// [`DraftHead::forward_mtp_draft_from_mtp_hidden`] call on [`Glm5Runner`].
#[derive(Debug, Clone, Copy)]
pub struct Glm5MtpStageView<'a> {
    pub tok_embd: &'a [f32],
    pub enorm: &'a [f32],
    pub hnorm: &'a [f32],
    pub eh_proj: &'a [f32],
    pub attn_norm: &'a [f32],
    pub attn_out: &'a [f32],
    pub ffn_inp: &'a [f32],
    pub ffn_norm: &'a [f32],
    pub ffn_out: &'a [f32],
    pub post_ffn: &'a [f32],
    pub h_nextn: &'a [f32],
    pub logits: &'a [f32],
}

/// Weight and row-projection provider for [`Glm5Runner`].
pub trait Glm5WeightProvider {
    /// Model configuration validated at load time.
    fn config(&self) -> &Glm5Config;

    /// Execution thread count forwarded to `MlaSpec::attend`'s `>= 512`-cell split-KV decode path.
    fn threads(&self) -> NonZeroUsize {
        NonZeroUsize::MIN
    }

    /// Writes the dequantized `[hidden]` token embedding row for `token_id` into `dst`.
    fn embed_token(&self, token_id: u32, dst: &mut [f32]) -> Result<(), Glm5RunnerError>;

    /// Writes the dequantized `[hidden]` NextN token embedding row (`nextn.embed_tokens`, falling
    /// back to `token_embd`) for `token_id` into `dst`.
    fn embed_mtp_token(&self, token_id: u32, dst: &mut [f32]) -> Result<(), Glm5RunnerError> {
        self.embed_token(token_id, dst)
    }

    /// Splits `self` into borrowed weights for trunk layer `layer` (`0..config.spec().layers()`)
    /// and a mutable [`Glm5MatrixOps`] handle for zero-lock row-parallel projections.
    fn trunk_layer_and_ops(
        &mut self,
        layer: usize,
    ) -> Result<(Glm5TrunkLayerWeights<'_>, &mut dyn Glm5MatrixOps), Glm5RunnerError>;

    /// Splits `self` into borrowed weights for the NextN (`blk.{n_layer}`) draft block and a
    /// mutable [`Glm5MatrixOps`] handle for zero-lock row-parallel projections.
    fn nextn_layer_and_ops(
        &mut self,
    ) -> Result<(Glm5NextnWeights<'_>, &mut dyn Glm5MatrixOps), Glm5RunnerError> {
        Err(Glm5RunnerError::MtpNotConfigured)
    }

    /// Trunk final RMSNorm weight (`output_norm.weight`, `[hidden]`).
    fn output_norm(&self) -> &[f32];

    /// Projects `[hidden]` post-`output_norm` hidden state into `[vocab_size]` `logits_out`.
    fn project_lm_head(
        &mut self,
        hidden: &[f32],
        xq_scratch: &mut [u8],
        logits_out: &mut [f32],
    ) -> Result<(), Glm5RunnerError>;

    /// Projects `[hidden]` post-`shared_head_norm` NextN hidden state (`nextn.shared_head_head`,
    /// falling back to `output`) into `[vocab_size]` `logits_out`.
    fn project_mtp_lm_head(
        &mut self,
        hidden: &[f32],
        xq_scratch: &mut [u8],
        logits_out: &mut [f32],
    ) -> Result<(), Glm5RunnerError> {
        self.project_lm_head(hidden, xq_scratch, logits_out)
    }

    /// True when device-resident state prevents pointer-swapping [`SeqState`] across conversations.
    fn has_accel_state(&self) -> bool {
        false
    }

    /// Resets any device-resident state on conversation reset.
    fn reset_accel_state(&mut self) -> Result<(), Glm5RunnerError> {
        Ok(())
    }
}

/// Errors produced by [`Glm5Cache`] and [`Glm5Runner`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Glm5RunnerError {
    Cache(CacheError),
    Backend(Box<BackendError>),
    Glm5(Glm5Error),
    Kda(KdaError),
    Mla(MlaError),
    Indexer(IndexerError),
    Ffn(FfnError),
    Quant(QuantError),
    Op(OpError),
    UnsupportedKvPrecision { got: KvPrecision },
    EmptyTokenBatch,
    BatchTooLarge { got: usize, max: usize },
    VerifyBatchOutOfRange { got: usize, max: usize },
    TokenOutOfVocabulary { token_id: u32, vocab_size: usize },
    LayerOutOfRange { layer: usize, num_layers: usize },
    LayerKindMismatch { layer: usize },
    InvalidTrunkColumn { col: usize, valid_cols: usize },
    SequenceFamilyMismatch,
    SequenceSwapUnsupportedWithAccelState,
    AccelRollbackUnsupported,
    AccelStateMismatch,
    ConfigMismatch,
    CachePoisoned,
    InvalidSnapshot,
    MtpNotConfigured,
    MtpPositionMismatch { expected: usize, actual: usize },
    MtpHiddenUnavailable,
}

impl fmt::Display for Glm5RunnerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cache(e) => write!(f, "{e}"),
            Self::Backend(e) => write!(f, "{e}"),
            Self::Glm5(e) => write!(f, "{e}"),
            Self::Kda(e) => write!(f, "{e}"),
            Self::Mla(e) => write!(f, "{e}"),
            Self::Indexer(e) => write!(f, "{e}"),
            Self::Ffn(e) => write!(f, "{e}"),
            Self::Quant(e) => write!(f, "{e}"),
            Self::Op(e) => write!(f, "{e}"),
            Self::UnsupportedKvPrecision { got } => write!(
                f,
                "GLM-5.3-Flash requires F16 MLA/indexer caches, got {got:?}"
            ),
            Self::EmptyTokenBatch => f.write_str("token batch must be non-empty"),
            Self::BatchTooLarge { got, max } => {
                write!(f, "token batch length {got} exceeds runner capacity {max}")
            }
            Self::VerifyBatchOutOfRange { got, max } => {
                write!(f, "speculative verify batch length {got} outside 2..={max}")
            }
            Self::TokenOutOfVocabulary {
                token_id,
                vocab_size,
            } => write!(
                f,
                "token ID {token_id} out of range for vocabulary size {vocab_size}"
            ),
            Self::LayerOutOfRange { layer, num_layers } => {
                write!(
                    f,
                    "layer index {layer} out of range for {num_layers} layers"
                )
            }
            Self::LayerKindMismatch { layer } => {
                write!(
                    f,
                    "weight provider returned mismatched mixer/FFN kind at layer {layer}"
                )
            }
            Self::InvalidTrunkColumn { col, valid_cols } => write!(
                f,
                "requested trunk column {col} outside valid columns 0..{valid_cols}"
            ),
            Self::SequenceFamilyMismatch => {
                f.write_str("SeqState belongs to a different Glm5Runner family")
            }
            Self::SequenceSwapUnsupportedWithAccelState => {
                f.write_str("cannot swap SeqState while accelerator holds layer state")
            }
            Self::AccelRollbackUnsupported => f.write_str(
                "cannot roll back or restore non-empty snapshot while accelerator holds layer state",
            ),
            Self::AccelStateMismatch => {
                f.write_str("cannot switch between host and accelerator layer state mid-sequence")
            }
            Self::ConfigMismatch => {
                f.write_str("weight provider Glm5Config does not match Glm5Runner config")
            }
            Self::CachePoisoned => {
                f.write_str("Glm5Cache is poisoned by a prior mid-pass error; call reset()")
            }
            Self::InvalidSnapshot => {
                f.write_str("snapshot is uncaptured, stale, or mismatched with cache geometry")
            }
            Self::MtpNotConfigured => f.write_str("NextN draft block is not configured"),
            Self::MtpPositionMismatch { expected, actual } => write!(
                f,
                "NextN draft position mismatch: expected {expected}, got {actual}"
            ),
            Self::MtpHiddenUnavailable => {
                f.write_str("NextN draft hidden state is unavailable for chained step or seed")
            }
        }
    }
}

impl std::error::Error for Glm5RunnerError {}

impl From<CacheError> for Glm5RunnerError {
    fn from(e: CacheError) -> Self {
        Self::Cache(e)
    }
}

impl From<BackendError> for Glm5RunnerError {
    fn from(e: BackendError) -> Self {
        match e {
            BackendError::Quant(q) => Self::Quant(q),
            other => Self::Backend(Box::new(other)),
        }
    }
}

impl From<Glm5Error> for Glm5RunnerError {
    fn from(e: Glm5Error) -> Self {
        Self::Glm5(e)
    }
}

impl From<KdaError> for Glm5RunnerError {
    fn from(e: KdaError) -> Self {
        Self::Kda(e)
    }
}

impl From<MlaError> for Glm5RunnerError {
    fn from(e: MlaError) -> Self {
        Self::Mla(e)
    }
}

impl From<IndexerError> for Glm5RunnerError {
    fn from(e: IndexerError) -> Self {
        Self::Indexer(e)
    }
}

impl From<FfnError> for Glm5RunnerError {
    fn from(e: FfnError) -> Self {
        Self::Ffn(e)
    }
}

impl From<QuantError> for Glm5RunnerError {
    fn from(e: QuantError) -> Self {
        Self::Quant(e)
    }
}

impl From<OpError> for Glm5RunnerError {
    fn from(e: OpError) -> Self {
        Self::Op(e)
    }
}

/// Pre-allocated F16 MLA compressed-latent cache (`[padded_cells][latent]`) padded to multiples
/// of [`GLM5_KV_PAD`] (`256`) so `MlaSpec::attend` sees the exact `n_kv` cell count of the fork.
#[derive(Debug, Clone)]
pub struct MlaLatentBuffer {
    latent: usize,
    max_seq_len: usize,
    padded_cap: usize,
    seq_len: usize,
    data: Box<[u16]>,
}

fn checked_alloc_elems<T>(elems: Option<usize>) -> Result<usize, CacheError> {
    elems
        .filter(|&n| {
            n.checked_mul(core::mem::size_of::<T>())
                .is_some_and(|b| isize::try_from(b).is_ok())
        })
        .ok_or(CacheError::CapacityOverflow)
}

impl MlaLatentBuffer {
    /// Allocates a zeroed F16 latent buffer for `max_seq_len` tokens (padded up to [`GLM5_KV_PAD`]).
    pub fn new(latent: usize, max_seq_len: usize) -> Result<Self, Glm5RunnerError> {
        if max_seq_len == 0 {
            return Err(CacheError::ZeroMaxSeqLen.into());
        }
        if latent == 0 {
            return Err(Glm5Error::ZeroSize("MLA latent width").into());
        }
        let padded_cap = max_seq_len
            .checked_next_multiple_of(GLM5_KV_PAD)
            .ok_or(CacheError::CapacityOverflow)?;
        let elems = checked_alloc_elems::<u16>(padded_cap.checked_mul(latent))?;
        Ok(Self {
            latent,
            max_seq_len,
            padded_cap,
            seq_len: 0,
            data: vec![0_u16; elems].into_boxed_slice(),
        })
    }

    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    #[must_use]
    pub const fn latent(&self) -> usize {
        self.latent
    }

    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        core::mem::size_of_val(&*self.data)
    }

    /// Number of cells in the fork's `n_kv` padded attention view for the current `seq_len`.
    #[must_use]
    pub fn padded_cells(&self) -> usize {
        self.seq_len
            .max(1)
            .next_multiple_of(GLM5_KV_PAD)
            .min(self.padded_cap)
    }

    /// Active `[seq_len * latent]` F16 latent rows.
    #[must_use]
    pub fn active_rows(&self) -> &[u16] {
        &self.data[..self.seq_len * self.latent]
    }

    /// Fork-compatible `[padded_cells() * latent]` F16 view (unused trailing cells are `0`).
    #[must_use]
    pub fn padded_view(&self) -> &[u16] {
        &self.data[..self.padded_cells() * self.latent]
    }

    /// Converts and appends one `[latent]` `f32` row as F16.
    pub fn push_latent(&mut self, latent_row: &[f32]) -> Result<(), Glm5RunnerError> {
        if self.seq_len >= self.max_seq_len {
            return Err(CacheError::SequenceFull {
                max_seq_len: self.max_seq_len,
            }
            .into());
        }
        let start = self.seq_len * self.latent;
        latent_to_cache(latent_row, &mut self.data[start..start + self.latent])?;
        self.seq_len += 1;
        Ok(())
    }

    /// Rewinds `seq_len` to `new_seq_len <= self.seq_len`, zeroing discarded rows so trailing
    /// padding cells in [`Self::padded_view`] remain `0`.
    pub fn rollback_to(&mut self, new_seq_len: usize) -> Result<(), Glm5RunnerError> {
        if new_seq_len > self.seq_len {
            return Err(CacheError::InvalidRollback {
                target: new_seq_len,
                current: self.seq_len,
            }
            .into());
        }
        if new_seq_len < self.seq_len {
            self.data[new_seq_len * self.latent..self.seq_len * self.latent].fill(0);
            self.seq_len = new_seq_len;
        }
        Ok(())
    }

    /// Replaces active rows with `rows` (`[new_seq_len * latent]`), zeroing any previously used
    /// rows beyond `new_seq_len`.
    pub fn restore_rows(
        &mut self,
        rows: &[u16],
        new_seq_len: usize,
    ) -> Result<(), Glm5RunnerError> {
        if new_seq_len > self.max_seq_len {
            return Err(CacheError::SequenceFull {
                max_seq_len: self.max_seq_len,
            }
            .into());
        }
        let needed = new_seq_len
            .checked_mul(self.latent)
            .ok_or(CacheError::CapacityOverflow)?;
        if rows.len() != needed {
            return Err(Glm5RunnerError::InvalidSnapshot);
        }
        self.data[..needed].copy_from_slice(rows);
        if new_seq_len < self.seq_len {
            self.data[needed..self.seq_len * self.latent].fill(0);
        }
        self.seq_len = new_seq_len;
        Ok(())
    }

    /// Resets `seq_len` to zero and zeroes previously written rows.
    pub fn reset(&mut self) {
        self.data[..self.seq_len * self.latent].fill(0);
        self.seq_len = 0;
    }
}

/// Per-layer state slot in [`Glm5Cache`].
#[derive(Debug, Clone)]
pub enum Glm5LayerSlot {
    Kda(Box<KdaState>),
    Dsa {
        mla: MlaLatentBuffer,
        indexer: Box<KpoolIndexerCache>,
    },
}

#[derive(Debug, Clone)]
struct KdaSavedState {
    conv_windows: Box<[f32]>,
    recurrent_state: Box<[f32]>,
}

#[derive(Debug, Clone)]
struct DsaSavedIndexerTail {
    open_rows: Box<[u16]>,
    open_u16_len: usize,
    tail_count: usize,
    pooled_count: usize,
    pooled_keys: Box<[u16]>,
}

/// Pre-allocated reusable rollback snapshot paired with a [`Glm5Cache`] ([`LayerCache::Snapshot`]).
///
/// Captures every KDA layer's `S` and 3-wide `q/k/v` conv windows, every DSA layer's open-pool
/// F16 key/gate rows, `tail_count`, `pooled_count`, and closed-pool F16 keys, plus the exact
/// `seq_len` (`N`) and optional saved column-0 post-norm hidden state for speculative verify.
#[derive(Debug, Clone)]
pub struct Glm5TrunkSnapshot {
    cache_id: u64,
    generation: Option<u64>,
    seq_len: usize,
    first_token: Option<u32>,
    mtp_seq_len: Option<usize>,
    router_ties: u64,
    indexer_cut_ties: u64,
    mtp_router_ties: u64,
    mtp_indexer_cut_ties: u64,
    saved_col0_pos: Option<usize>,
    saved_col0_hidden: Box<[f32]>,
    saved_col0_hc_mean: Box<[f32]>,
    kda_layers: Vec<KdaSavedState>,
    dsa_layers: Vec<DsaSavedIndexerTail>,
}

impl Glm5TrunkSnapshot {
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.generation.is_some()
    }

    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[must_use]
    pub const fn mtp_seq_len(&self) -> Option<usize> {
        self.mtp_seq_len
    }
}

/// Self-contained cold-cache prefix checkpoint at exact token boundary `N` (`SPEC.md` §12).
///
/// Owns every KDA layer's `S` and 3-wide `q/k/v` conv windows, every DSA layer's `[N][latent]`
/// F16 latent rows, open-pool F16 key/gate rows (`0..tail_count`), closed-pool F16 keys
/// (`0..N / pool`), `tail_count` (`N % pool`), and `seq_len = N`, allowing bit-exact recovery
/// into a freshly reset or newly allocated [`Glm5Runner`].
#[derive(Debug, Clone, PartialEq)]
pub struct Glm5PrefixSnapshot {
    seq_len: usize,
    mixers: Box<[Glm5Mixer]>,
    kda_layers: Vec<Glm5KdaPrefixState>,
    dsa_layers: Vec<Glm5DsaPrefixState>,
}

/// Cold-cache KDA layer state captured inside a [`Glm5PrefixSnapshot`].
#[derive(Debug, Clone, PartialEq)]
pub struct Glm5KdaPrefixState {
    pub conv_windows: Box<[f32]>,
    pub recurrent_state: Box<[f32]>,
}

/// Cold-cache DSA layer state captured inside a [`Glm5PrefixSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Glm5DsaPrefixState {
    pub latent_rows: Box<[u16]>,
    pub open_rows: Box<[u16]>,
    pub pooled_keys: Box<[u16]>,
    pub tail_count: usize,
}

impl Glm5PrefixSnapshot {
    /// Validates every KDA and DSA buffer against `config` at exact token boundary `seq_len`
    /// (`SPEC.md` §12) and constructs a self-contained [`Glm5PrefixSnapshot`].
    pub fn new(
        config: &Glm5Config,
        seq_len: usize,
        kda_layers: Vec<Glm5KdaPrefixState>,
        dsa_layers: Vec<Glm5DsaPrefixState>,
    ) -> Result<Self, Glm5RunnerError> {
        if seq_len > config.context_length() {
            return Err(CacheError::ExceedsModelContext {
                requested: seq_len,
                max_position_embeddings: config.context_length(),
            }
            .into());
        }
        let snap = Self {
            seq_len,
            mixers: config.spec().mixers().to_vec().into_boxed_slice(),
            kda_layers,
            dsa_layers,
        };
        snap.validate_against_config(config, config.context_length())?;
        Ok(snap)
    }

    fn validate_against_config(
        &self,
        config: &Glm5Config,
        max_seq_len: usize,
    ) -> Result<(), Glm5RunnerError> {
        if self.seq_len > max_seq_len {
            return Err(CacheError::SequenceFull { max_seq_len }.into());
        }
        if self.mixers.as_ref() != config.spec().mixers()
            || self.kda_layers.len() != config.kda_layer_count()
            || self.dsa_layers.len() != config.dsa_layer_count()
        {
            return Err(Glm5RunnerError::InvalidSnapshot);
        }

        let kda_spec = config.kda();
        let expected_conv_len = 3usize
            .checked_mul(KDA_CONV_KERNEL - 1)
            .and_then(|n| n.checked_mul(kda_spec.inner()))
            .ok_or(CacheError::CapacityOverflow)?;
        let expected_rec_len = kda_spec
            .heads()
            .checked_mul(kda_spec.head_dim())
            .and_then(|n| n.checked_mul(kda_spec.head_dim()))
            .ok_or(CacheError::CapacityOverflow)?;
        let w_len = KDA_CONV_KERNEL - 1;
        let unwritten_taps = w_len.saturating_sub(self.seq_len);
        for saved in &self.kda_layers {
            if saved.conv_windows.len() != expected_conv_len
                || saved.recurrent_state.len() != expected_rec_len
                || !saved.conv_windows.iter().all(|v| v.is_finite())
                || !saved.recurrent_state.iter().all(|v| v.is_finite())
            {
                return Err(Glm5RunnerError::InvalidSnapshot);
            }
            if self.seq_len == 0 && saved.recurrent_state.iter().any(|v| v.to_bits() != 0) {
                return Err(Glm5RunnerError::InvalidSnapshot);
            }
            if unwritten_taps > 0
                && saved
                    .conv_windows
                    .chunks_exact(w_len)
                    .any(|win| win[..unwritten_taps].iter().any(|v| v.to_bits() != 0))
            {
                return Err(Glm5RunnerError::InvalidSnapshot);
            }
        }

        let idx_spec = config.indexer();
        let pool = idx_spec.pool();
        let d_idx = idx_spec.head_dim();
        let latent = config.mla().latent();
        let expected_pools = self.seq_len / pool;
        let expected_tail = self.seq_len % pool;
        let expected_latent_len = self
            .seq_len
            .checked_mul(latent)
            .ok_or(CacheError::CapacityOverflow)?;
        let expected_open_len = expected_tail
            .checked_mul(2 * d_idx)
            .ok_or(CacheError::CapacityOverflow)?;
        let expected_pooled_len = expected_pools
            .checked_mul(d_idx)
            .ok_or(CacheError::CapacityOverflow)?;

        let f16_finite = |s: &[u16]| s.iter().all(|&h| (h & 0x7c00) != 0x7c00);
        for dsa in &self.dsa_layers {
            if dsa.tail_count != expected_tail
                || dsa.latent_rows.len() != expected_latent_len
                || dsa.open_rows.len() != expected_open_len
                || dsa.pooled_keys.len() != expected_pooled_len
                || !f16_finite(&dsa.latent_rows)
                || !f16_finite(&dsa.open_rows)
                || !f16_finite(&dsa.pooled_keys)
            {
                return Err(Glm5RunnerError::InvalidSnapshot);
            }
        }
        Ok(())
    }

    /// Exact token count `N` captured by this checkpoint.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Per-layer mixer schedule of the model that produced this checkpoint.
    #[must_use]
    pub fn mixers(&self) -> &[Glm5Mixer] {
        &self.mixers
    }

    #[must_use]
    pub fn kda_layers(&self) -> &[Glm5KdaPrefixState] {
        &self.kda_layers
    }

    #[must_use]
    pub fn dsa_layers(&self) -> &[Glm5DsaPrefixState] {
        &self.dsa_layers
    }
}

/// Heap-boxed per-sequence layer cache stack for GLM-5.3-Flash (`34` KDA + `11` DSA + optional
/// NextN draft DSA).
#[derive(Debug)]
pub struct Glm5Cache {
    cache_id: u64,
    generation: u64,
    config: Glm5Config,
    max_seq_len: usize,
    seq_len: usize,
    first_token: Option<u32>,
    router_ties: u64,
    indexer_cut_ties: u64,
    mtp_router_ties: u64,
    mtp_indexer_cut_ties: u64,
    poisoned: bool,
    last_hc_mean: Box<[f32]>,
    has_last_hc_mean: bool,
    layers: Vec<Glm5LayerSlot>,
    mtp_mla: Option<MlaLatentBuffer>,
    mtp_indexer: Option<Box<KpoolIndexerCache>>,
    /// Full `[max_seq_len + 1][2 * idx_head_dim]` F16 key+gate history for the single NextN MTP
    /// indexer (including cell `0`'s `(prompt[0], h = 0)` seed) so [`LayerCache::rollback_mtp_to`]
    /// can rewind across closed pool boundaries in O(1).
    mtp_indexer_history: Option<Box<[u16]>>,
}

impl Glm5Cache {
    /// Pre-allocates all trunk (and optional NextN) layer states on the heap for up to
    /// `max_seq_len` tokens. Requires `kv_precision == KvPrecision::F16`.
    pub fn new_boxed(
        config: Glm5Config,
        max_seq_len: usize,
        kv_precision: KvPrecision,
    ) -> Result<Box<Self>, Glm5RunnerError> {
        if kv_precision != KvPrecision::F16 {
            return Err(Glm5RunnerError::UnsupportedKvPrecision { got: kv_precision });
        }
        if max_seq_len == 0 {
            return Err(CacheError::ZeroMaxSeqLen.into());
        }
        if max_seq_len > config.context_length() {
            return Err(CacheError::ExceedsModelContext {
                requested: max_seq_len,
                max_position_embeddings: config.context_length(),
            }
            .into());
        }
        let nextn = config.spec().nextn_layers();
        if nextn > 1 {
            return Err(CacheError::UnsupportedMtpDepth { count: nextn }.into());
        }

        let num_layers = checked_alloc_elems::<Glm5LayerSlot>(Some(config.spec().layers()))?;
        let hidden_len = checked_alloc_elems::<f32>(Some(config.hidden()))?;
        let mut layers = Vec::with_capacity(num_layers);
        let idx_spec = config.indexer();
        let mla_spec = config.mla();
        let kda_spec = config.kda();
        for &mixer in config.spec().mixers() {
            match mixer {
                Glm5Mixer::Kda => {
                    layers.push(Glm5LayerSlot::Kda(KdaState::new_boxed(kda_spec)));
                }
                Glm5Mixer::Dsa => {
                    let mla = MlaLatentBuffer::new(mla_spec.latent(), max_seq_len)?;
                    let indexer =
                        Box::new(KpoolIndexerCache::with_capacity(&idx_spec, max_seq_len)?);
                    layers.push(Glm5LayerSlot::Dsa { mla, indexer });
                }
            }
        }

        let (mtp_mla, mtp_indexer, mtp_indexer_history) = if nextn == 1 {
            let mtp_max_cells = max_seq_len
                .checked_add(1)
                .ok_or(CacheError::CapacityOverflow)?;
            let hist_len = checked_alloc_elems::<u16>(
                mtp_max_cells
                    .checked_mul(2)
                    .and_then(|n| n.checked_mul(idx_spec.head_dim())),
            )?;
            (
                Some(MlaLatentBuffer::new(mla_spec.latent(), mtp_max_cells)?),
                Some(Box::new(KpoolIndexerCache::with_capacity(
                    &idx_spec,
                    mtp_max_cells,
                )?)),
                Some(vec![0_u16; hist_len].into_boxed_slice()),
            )
        } else {
            (None, None, None)
        };

        let last_hc_mean = vec![0.0_f32; hidden_len].into_boxed_slice();
        Ok(Box::new(Self {
            cache_id: NEXT_GLM5_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            generation: 0,
            config,
            max_seq_len,
            seq_len: 0,
            first_token: None,
            router_ties: 0,
            indexer_cut_ties: 0,
            mtp_router_ties: 0,
            mtp_indexer_cut_ties: 0,
            poisoned: false,
            last_hc_mean,
            has_last_hc_mean: false,
            layers,
            mtp_mla,
            mtp_indexer,
            mtp_indexer_history,
        }))
    }

    #[must_use]
    pub const fn config(&self) -> &Glm5Config {
        &self.config
    }

    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    #[must_use]
    pub const fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    #[must_use]
    pub fn layers(&self) -> &[Glm5LayerSlot] {
        &self.layers
    }

    /// Captures a self-contained [`Glm5PrefixSnapshot`] at the current token boundary `seq_len`.
    pub fn capture_prefix_snapshot(&self) -> Result<Glm5PrefixSnapshot, Glm5RunnerError> {
        if self.poisoned {
            return Err(Glm5RunnerError::CachePoisoned);
        }
        let mut kda_layers = Vec::with_capacity(self.config.kda_layer_count());
        let mut dsa_layers = Vec::with_capacity(self.config.dsa_layer_count());
        let pool = self.config.indexer().pool();

        for slot in &self.layers {
            match slot {
                Glm5LayerSlot::Kda(kda) => {
                    let mut conv_windows = vec![0.0_f32; kda.total_conv_len()].into_boxed_slice();
                    let mut recurrent_state =
                        vec![0.0_f32; kda.recurrent_state().len()].into_boxed_slice();
                    kda.write_snapshot(&mut conv_windows, &mut recurrent_state)?;
                    kda_layers.push(Glm5KdaPrefixState {
                        conv_windows,
                        recurrent_state,
                    });
                }
                Glm5LayerSlot::Dsa { mla, indexer } => {
                    if mla.seq_len() != self.seq_len || indexer.tokens() != self.seq_len {
                        return Err(Glm5RunnerError::InvalidSnapshot);
                    }
                    let tail_count = indexer.open_len();
                    if tail_count != self.seq_len % pool || indexer.pools() != self.seq_len / pool {
                        return Err(Glm5RunnerError::InvalidSnapshot);
                    }
                    dsa_layers.push(Glm5DsaPrefixState {
                        latent_rows: mla.active_rows().to_vec().into_boxed_slice(),
                        open_rows: indexer.open_raw().to_vec().into_boxed_slice(),
                        pooled_keys: indexer.pooled_raw().to_vec().into_boxed_slice(),
                        tail_count,
                    });
                }
            }
        }

        let snap = Glm5PrefixSnapshot {
            seq_len: self.seq_len,
            mixers: self.config.spec().mixers().to_vec().into_boxed_slice(),
            kda_layers,
            dsa_layers,
        };
        snap.validate_against_config(&self.config, self.max_seq_len)?;
        Ok(snap)
    }

    fn validate_prefix_snapshot(
        &self,
        snapshot: &Glm5PrefixSnapshot,
    ) -> Result<(), Glm5RunnerError> {
        snapshot.validate_against_config(&self.config, self.max_seq_len)
    }

    /// Atomically validates and restores a [`Glm5PrefixSnapshot`] into this cache (even after
    /// `reset()` or on a fresh [`Glm5Cache`] of the same configuration).
    pub fn restore_prefix_snapshot(
        &mut self,
        snapshot: &Glm5PrefixSnapshot,
    ) -> Result<(), Glm5RunnerError> {
        self.validate_prefix_snapshot(snapshot)?;

        let idx_spec = self.config.indexer();
        let d_idx = idx_spec.head_dim();

        // Commit atomically across all layers.
        let mut kda_i = 0usize;
        let mut dsa_i = 0usize;
        for slot in &mut self.layers {
            match slot {
                Glm5LayerSlot::Kda(kda) => {
                    let saved = &snapshot.kda_layers[kda_i];
                    kda.restore_snapshot(&saved.conv_windows, &saved.recurrent_state)?;
                    kda_i += 1;
                }
                Glm5LayerSlot::Dsa { mla, indexer } => {
                    let dsa = &snapshot.dsa_layers[dsa_i];
                    mla.restore_rows(&dsa.latent_rows, snapshot.seq_len)?;
                    indexer.restore_raw(&idx_spec, &dsa.open_rows, &dsa.pooled_keys)?;
                    dsa_i += 1;
                }
            }
        }
        if let (Some(mtp_mla), Some(mtp_idx)) = (&mut self.mtp_mla, &mut self.mtp_indexer) {
            let prev_mtp = mtp_mla.seq_len();
            mtp_mla.reset();
            mtp_idx.reset();
            if let Some(hist) = &mut self.mtp_indexer_history {
                hist[..prev_mtp * 2 * d_idx].fill(0);
            }
        }
        self.last_hc_mean.fill(0.0);
        self.has_last_hc_mean = false;
        self.first_token = None;
        self.router_ties = 0;
        self.indexer_cut_ties = 0;
        self.mtp_router_ties = 0;
        self.mtp_indexer_cut_ties = 0;
        self.seq_len = snapshot.seq_len;
        self.poisoned = false;
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    fn rewind_mtp_in_place(&mut self, new_seq_len: usize) -> Result<bool, Glm5RunnerError> {
        if self.poisoned {
            return Err(Glm5RunnerError::CachePoisoned);
        }
        let (Some(mla), Some(idx), Some(hist)) = (
            self.mtp_mla.as_mut(),
            self.mtp_indexer.as_mut(),
            self.mtp_indexer_history.as_mut(),
        ) else {
            return Err(Glm5RunnerError::MtpNotConfigured);
        };
        if mla.seq_len() != idx.tokens() {
            self.poisoned = true;
            return Err(Glm5RunnerError::CachePoisoned);
        }
        let prev_len = mla.seq_len();
        if new_seq_len > prev_len {
            return Err(CacheError::InvalidRollback {
                target: new_seq_len,
                current: prev_len,
            }
            .into());
        }
        if new_seq_len == prev_len {
            return Ok(false);
        }
        let idx_spec = self.config.indexer();
        let pool = idx_spec.pool();
        let d = idx_spec.head_dim();
        let keep_pools = new_seq_len / pool;
        let tail_start = keep_pools * pool;
        let open_slice = &hist[tail_start * 2 * d..new_seq_len * 2 * d];
        idx.rewind_to(&idx_spec, keep_pools, open_slice)?;
        if let Err(err) = mla.rollback_to(new_seq_len) {
            self.poisoned = true;
            return Err(err);
        }
        hist[new_seq_len * 2 * d..prev_len * 2 * d].fill(0);
        Ok(true)
    }

    fn snapshot_matches_geometry(&self, snap: &Glm5TrunkSnapshot) -> bool {
        if snap.cache_id != self.cache_id
            || snap.mtp_seq_len.is_some() != self.mtp_mla.is_some()
            || snap.saved_col0_hidden.len() != self.config.hidden()
            || snap.saved_col0_hc_mean.len() != self.config.hidden()
            || snap.kda_layers.len() != self.config.kda_layer_count()
            || snap.dsa_layers.len() != self.config.dsa_layer_count()
        {
            return false;
        }
        let d_idx = self.config.indexer().head_dim();
        let pool = self.config.indexer().pool();
        let max_pools = self.max_seq_len / pool;
        let open_cap = pool * 2 * d_idx;
        let pooled_cap = max_pools * d_idx;

        let mut kda_i = 0usize;
        let mut dsa_i = 0usize;
        for slot in &self.layers {
            match slot {
                Glm5LayerSlot::Kda(kda) => {
                    let saved = &snap.kda_layers[kda_i];
                    if saved.conv_windows.len() != kda.total_conv_len()
                        || saved.recurrent_state.len() != kda.recurrent_state().len()
                    {
                        return false;
                    }
                    kda_i += 1;
                }
                Glm5LayerSlot::Dsa { .. } => {
                    let saved = &snap.dsa_layers[dsa_i];
                    if saved.open_rows.len() != open_cap || saved.pooled_keys.len() != pooled_cap {
                        return false;
                    }
                    dsa_i += 1;
                }
            }
        }
        true
    }
}

impl LayerCache for Glm5Cache {
    type Snapshot = Glm5TrunkSnapshot;
    type Error = Glm5RunnerError;

    fn reset(&mut self) {
        self.seq_len = 0;
        self.first_token = None;
        self.router_ties = 0;
        self.indexer_cut_ties = 0;
        self.mtp_router_ties = 0;
        self.mtp_indexer_cut_ties = 0;
        self.poisoned = false;
        self.last_hc_mean.fill(0.0);
        self.has_last_hc_mean = false;
        self.generation = self.generation.wrapping_add(1);
        for slot in &mut self.layers {
            match slot {
                Glm5LayerSlot::Kda(kda) => kda.reset(),
                Glm5LayerSlot::Dsa { mla, indexer } => {
                    mla.reset();
                    indexer.reset();
                }
            }
        }
        let prev_mtp = self.mtp_mla.as_ref().map_or(0, MlaLatentBuffer::seq_len);
        if let Some(mla) = &mut self.mtp_mla {
            mla.reset();
        }
        if let Some(idx) = &mut self.mtp_indexer {
            idx.reset();
        }
        if let Some(hist) = &mut self.mtp_indexer_history {
            let d = self.config.indexer().head_dim();
            hist[..prev_mtp * 2 * d].fill(0);
        }
    }

    fn rollback_mtp_to(&mut self, new_seq_len: usize) -> Result<(), Self::Error> {
        if self.rewind_mtp_in_place(new_seq_len)? {
            self.generation = self.generation.wrapping_add(1);
        }
        Ok(())
    }

    fn mtp_seq_len(&self) -> Option<usize> {
        self.mtp_mla.as_ref().map(MlaLatentBuffer::seq_len)
    }

    fn allocate_trunk_snapshot(&self) -> Result<Box<Self::Snapshot>, Self::Error> {
        let mut kda_layers = Vec::with_capacity(self.config.kda_layer_count());
        let mut dsa_layers = Vec::with_capacity(self.config.dsa_layer_count());
        let d_idx = self.config.indexer().head_dim();
        let pool = self.config.indexer().pool();
        let open_cap =
            checked_alloc_elems::<u16>(pool.checked_mul(2).and_then(|n| n.checked_mul(d_idx)))?;
        let pooled_cap = checked_alloc_elems::<u16>((self.max_seq_len / pool).checked_mul(d_idx))?;

        for slot in &self.layers {
            match slot {
                Glm5LayerSlot::Kda(kda) => {
                    kda_layers.push(KdaSavedState {
                        conv_windows: vec![0.0_f32; kda.total_conv_len()].into_boxed_slice(),
                        recurrent_state: vec![0.0_f32; kda.recurrent_state().len()]
                            .into_boxed_slice(),
                    });
                }
                Glm5LayerSlot::Dsa { .. } => {
                    dsa_layers.push(DsaSavedIndexerTail {
                        open_rows: vec![0_u16; open_cap].into_boxed_slice(),
                        open_u16_len: 0,
                        tail_count: 0,
                        pooled_count: 0,
                        pooled_keys: vec![0_u16; pooled_cap].into_boxed_slice(),
                    });
                }
            }
        }

        Ok(Box::new(Glm5TrunkSnapshot {
            cache_id: self.cache_id,
            generation: None,
            seq_len: 0,
            first_token: None,
            mtp_seq_len: self.mtp_mla.as_ref().map(|_| 0),
            router_ties: 0,
            indexer_cut_ties: 0,
            mtp_router_ties: 0,
            mtp_indexer_cut_ties: 0,
            saved_col0_pos: None,
            saved_col0_hidden: vec![0.0_f32; self.config.hidden()].into_boxed_slice(),
            saved_col0_hc_mean: vec![0.0_f32; self.config.hidden()].into_boxed_slice(),
            kda_layers,
            dsa_layers,
        }))
    }

    fn capture_trunk_snapshot(&self, snapshot: &mut Self::Snapshot) -> Result<(), Self::Error> {
        if self.poisoned {
            return Err(Glm5RunnerError::CachePoisoned);
        }
        if !self.snapshot_matches_geometry(snapshot) {
            return Err(Glm5RunnerError::InvalidSnapshot);
        }
        if let (Some(mtp_mla), Some(mtp_idx)) = (&self.mtp_mla, &self.mtp_indexer)
            && mtp_mla.seq_len() != mtp_idx.tokens()
        {
            return Err(Glm5RunnerError::InvalidSnapshot);
        }
        let pool = self.config.indexer().pool();
        for slot in &self.layers {
            if let Glm5LayerSlot::Dsa { mla, indexer } = slot
                && (mla.seq_len() != self.seq_len
                    || indexer.tokens() != self.seq_len
                    || indexer.open_len() != self.seq_len % pool
                    || indexer.pools() != self.seq_len / pool)
            {
                return Err(Glm5RunnerError::InvalidSnapshot);
            }
        }

        let mut kda_i = 0usize;
        let mut dsa_i = 0usize;
        for slot in &self.layers {
            match slot {
                Glm5LayerSlot::Kda(kda) => {
                    let dst = &mut snapshot.kda_layers[kda_i];
                    kda.write_snapshot(&mut dst.conv_windows, &mut dst.recurrent_state)?;
                    kda_i += 1;
                }
                Glm5LayerSlot::Dsa { indexer, .. } => {
                    let dst = &mut snapshot.dsa_layers[dsa_i];
                    let open = indexer.open_raw();
                    let pooled = indexer.pooled_raw();
                    dst.open_rows[..open.len()].copy_from_slice(open);
                    dst.open_u16_len = open.len();
                    dst.tail_count = indexer.open_len();
                    dst.pooled_keys[..pooled.len()].copy_from_slice(pooled);
                    dst.pooled_count = indexer.pools();
                    dsa_i += 1;
                }
            }
        }

        snapshot.seq_len = self.seq_len;
        snapshot.first_token = self.first_token;
        snapshot.mtp_seq_len = self.mtp_seq_len();
        snapshot.router_ties = self.router_ties;
        snapshot.indexer_cut_ties = self.indexer_cut_ties;
        snapshot.mtp_router_ties = self.mtp_router_ties;
        snapshot.mtp_indexer_cut_ties = self.mtp_indexer_cut_ties;
        snapshot.saved_col0_pos = None;
        snapshot.generation = Some(self.generation);
        Ok(())
    }

    fn restore_trunk(&mut self, snapshot: &Self::Snapshot) -> Result<(), Self::Error> {
        if self.poisoned {
            return Err(Glm5RunnerError::CachePoisoned);
        }
        if snapshot.generation != Some(self.generation) || !self.snapshot_matches_geometry(snapshot)
        {
            return Err(Glm5RunnerError::InvalidSnapshot);
        }
        if snapshot.seq_len > self.seq_len {
            return Err(CacheError::InvalidRollback {
                target: snapshot.seq_len,
                current: self.seq_len,
            }
            .into());
        }
        if let (Some(mtp_mla), Some(mtp_idx)) = (&self.mtp_mla, &self.mtp_indexer)
            && mtp_mla.seq_len() != mtp_idx.tokens()
        {
            self.poisoned = true;
            return Err(Glm5RunnerError::CachePoisoned);
        }
        if let (Some(target_mtp), Some(mtp_mla)) = (snapshot.mtp_seq_len, self.mtp_mla.as_ref())
            && target_mtp > mtp_mla.seq_len()
        {
            return Err(CacheError::InvalidRollback {
                target: target_mtp,
                current: mtp_mla.seq_len(),
            }
            .into());
        }

        let idx_spec = self.config.indexer();
        let pool = idx_spec.pool();
        let d_idx = idx_spec.head_dim();
        let expected_pools = snapshot.seq_len / pool;
        let expected_tail = snapshot.seq_len % pool;

        for (dsa_i, saved) in snapshot.dsa_layers.iter().enumerate() {
            let _ = dsa_i;
            if saved.tail_count != expected_tail
                || saved.pooled_count != expected_pools
                || saved.open_u16_len != expected_tail * 2 * d_idx
            {
                return Err(Glm5RunnerError::InvalidSnapshot);
            }
        }
        for slot in &self.layers {
            if let Glm5LayerSlot::Dsa { mla, .. } = slot
                && snapshot.seq_len > mla.seq_len()
            {
                return Err(CacheError::InvalidRollback {
                    target: snapshot.seq_len,
                    current: mla.seq_len(),
                }
                .into());
            }
        }

        let mut kda_i = 0usize;
        let mut dsa_i = 0usize;
        for slot in &mut self.layers {
            match slot {
                Glm5LayerSlot::Kda(kda) => {
                    let saved = &snapshot.kda_layers[kda_i];
                    kda.restore_snapshot(&saved.conv_windows, &saved.recurrent_state)?;
                    kda_i += 1;
                }
                Glm5LayerSlot::Dsa { mla, indexer } => {
                    let saved = &snapshot.dsa_layers[dsa_i];
                    mla.rollback_to(snapshot.seq_len)?;
                    indexer.restore_raw(
                        &idx_spec,
                        &saved.open_rows[..saved.open_u16_len],
                        &saved.pooled_keys[..saved.pooled_count * d_idx],
                    )?;
                    dsa_i += 1;
                }
            }
        }
        if let Some(target_mtp) = snapshot.mtp_seq_len {
            let _ = self.rewind_mtp_in_place(target_mtp)?;
        }
        if snapshot.saved_col0_pos.is_some() {
            self.last_hc_mean
                .copy_from_slice(&snapshot.saved_col0_hc_mean);
            self.has_last_hc_mean = true;
        } else {
            self.last_hc_mean.fill(0.0);
            self.has_last_hc_mean = false;
        }
        self.seq_len = snapshot.seq_len;
        self.first_token = if snapshot.seq_len == 0 {
            None
        } else {
            snapshot.first_token
        };
        self.router_ties = snapshot.router_ties;
        self.indexer_cut_ties = snapshot.indexer_cut_ties;
        self.mtp_router_ties = snapshot.mtp_router_ties;
        self.mtp_indexer_cut_ties = snapshot.mtp_indexer_cut_ties;
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    fn allocated_bytes(&self) -> usize {
        let mut total = core::mem::size_of_val(&*self.last_hc_mean);
        for slot in &self.layers {
            let b = match slot {
                Glm5LayerSlot::Kda(kda) => kda.allocated_bytes(),
                Glm5LayerSlot::Dsa { mla, indexer } => mla
                    .allocated_bytes()
                    .saturating_add(indexer.allocated_bytes()),
            };
            total = total.saturating_add(b);
        }
        if let Some(mla) = &self.mtp_mla {
            total = total.saturating_add(mla.allocated_bytes());
        }
        if let Some(idx) = &self.mtp_indexer {
            total = total.saturating_add(idx.allocated_bytes());
        }
        if let Some(hist) = &self.mtp_indexer_history {
            total = total.saturating_add(core::mem::size_of_val(&**hist));
        }
        total
    }
}

#[derive(Debug)]
struct IndexerRunnerScratch {
    raw_key: Box<[f32]>,
    q: Box<[f32]>,
    key: Box<[f32]>,
    gate: Box<[f32]>,
    weights: Box<[f32]>,
    pooled_tmp: Box<[f32]>,
    pool_logits_probs: Box<[f32]>,
    score_key: Box<[f32]>,
    scores: Box<[f32]>,
    pool_indices: Box<[usize]>,
}

impl IndexerRunnerScratch {
    fn new(spec: &IndexerSpec, max_seq_len: usize) -> Result<Self, Glm5RunnerError> {
        let d = checked_alloc_elems::<f32>(Some(spec.head_dim()))?;
        let heads = checked_alloc_elems::<f32>(Some(spec.heads()))?;
        let q_len = checked_alloc_elems::<f32>(heads.checked_mul(d))?;
        let max_pools = checked_alloc_elems::<usize>((max_seq_len / spec.pool()).checked_add(1))?;
        let _ = checked_alloc_elems::<f32>(Some(max_pools))?;
        let probs_len = checked_alloc_elems::<f32>(spec.pool().checked_mul(2))?;
        Ok(Self {
            raw_key: vec![0.0; d].into_boxed_slice(),
            q: vec![0.0; q_len].into_boxed_slice(),
            key: vec![0.0; d].into_boxed_slice(),
            gate: vec![0.0; d].into_boxed_slice(),
            weights: vec![0.0; heads].into_boxed_slice(),
            pooled_tmp: vec![0.0; d].into_boxed_slice(),
            pool_logits_probs: vec![0.0; probs_len].into_boxed_slice(),
            score_key: vec![0.0; d].into_boxed_slice(),
            scores: vec![0.0; max_pools].into_boxed_slice(),
            pool_indices: vec![0; max_pools].into_boxed_slice(),
        })
    }

    fn allocated_bytes(&self) -> usize {
        core::mem::size_of_val(&*self.raw_key)
            + core::mem::size_of_val(&*self.q)
            + core::mem::size_of_val(&*self.key)
            + core::mem::size_of_val(&*self.gate)
            + core::mem::size_of_val(&*self.weights)
            + core::mem::size_of_val(&*self.pooled_tmp)
            + core::mem::size_of_val(&*self.pool_logits_probs)
            + core::mem::size_of_val(&*self.score_key)
            + core::mem::size_of_val(&*self.scores)
            + core::mem::size_of_val(&*self.pool_indices)
    }
}

#[derive(Debug)]
struct Glm5Scratch {
    xq: Box<[u8]>,
    embed_row: Box<[f32]>,
    streams: Box<[f32]>,
    streams_next: Box<[f32]>,
    hc_normed: Box<[f32]>,
    hc_mixes: [f32; HC_MIX],
    hc_coeffs: Vec<HcCoefficients>,
    collapsed: Box<[f32]>,
    normed_cols: Box<[f32]>,
    sublayer_cols: Box<[f32]>,
    trunk_out_cols: Box<[f32]>,
    mtp_zero_h: Box<[f32]>,
    mtp_eh_concat: Box<[f32]>,
    mtp_inp_sa: Box<[f32]>,
    mtp_ffn_inp: Box<[f32]>,
    mtp_post_ffn: Box<[f32]>,
    mtp_h_nextn: Box<[f32]>,
    q_resid: Box<[f32]>,
    mla_latent: Box<[f32]>,
    mla_queries: Box<[f32]>,
    mla_attn: Box<[f32]>,
    mla_values: Box<[f32]>,
    attends: Box<[bool]>,
    mla_proj: MlaProjectScratch,
    mla_attend: MlaAttendScratch,
    idx: IndexerRunnerScratch,
    ffn: Glm5FfnScratch,
    logits: Box<[f32]>,
}

impl Glm5Scratch {
    fn new(
        config: &Glm5Config,
        max_seq_len: usize,
        max_batch_cols: usize,
    ) -> Result<Self, Glm5RunnerError> {
        let hidden = checked_alloc_elems::<f32>(Some(config.hidden()))?;
        let two_hidden = checked_alloc_elems::<f32>(hidden.checked_mul(2))?;
        let hc_dim = checked_alloc_elems::<f32>(hidden.checked_mul(HC_STREAMS))?;
        let streams_len = checked_alloc_elems::<f32>(max_batch_cols.checked_mul(hc_dim))?;
        let cols_hidden = checked_alloc_elems::<f32>(max_batch_cols.checked_mul(hidden))?;
        let mla = config.mla();
        let q_row = checked_alloc_elems::<f32>(mla.heads().checked_mul(mla.latent()))?;
        let mla_batch_len = checked_alloc_elems::<f32>(max_batch_cols.checked_mul(q_row))?;
        let mla_val_len = checked_alloc_elems::<f32>(mla.heads().checked_mul(mla.value_dim()))?;
        let max_cells = if config.spec().nextn_layers() > 0 {
            max_seq_len
                .checked_add(1)
                .ok_or(CacheError::CapacityOverflow)?
        } else {
            max_seq_len
        };
        let padded_cells_cap = max_seq_len
            .checked_next_multiple_of(GLM5_KV_PAD)
            .ok_or(CacheError::CapacityOverflow)?;
        let mtp_padded_cap = max_cells
            .checked_next_multiple_of(GLM5_KV_PAD)
            .ok_or(CacheError::CapacityOverflow)?;
        let attends_len = checked_alloc_elems::<bool>(
            max_batch_cols
                .checked_mul(padded_cells_cap)
                .map(|n| n.max(mtp_padded_cap)),
        )?;
        let _ = checked_alloc_elems::<HcCoefficients>(Some(max_batch_cols))?;
        let vocab_len = checked_alloc_elems::<f32>(Some(config.vocab_size()))?;
        let q_rank_len = checked_alloc_elems::<f32>(Some(mla.q_rank()))?;
        let latent_len = checked_alloc_elems::<f32>(Some(mla.latent()))?;
        let _ = checked_alloc_elems::<f32>(mla.heads().checked_mul(mla.key_dim()))?;
        let num_experts = checked_alloc_elems::<usize>(Some(config.num_experts()))?;
        let _ = checked_alloc_elems::<f32>(Some(num_experts))?;
        let top_k = checked_alloc_elems::<usize>(Some(config.experts_per_tok()))?;
        let _ = checked_alloc_elems::<f32>(Some(top_k))?;

        let max_inter = checked_alloc_elems::<f32>(Some(
            config
                .dense_ffn()
                .max(config.expert_ffn())
                .max(config.shared_ffn()),
        ))?;
        let max_proj_cols = hc_dim
            .max(max_inter)
            .max(config.kda().inner())
            .max(mla_val_len)
            .max(mla.latent())
            .max(mla.q_rank())
            .max(mla.key_dim())
            .max(two_hidden);
        let xq_bytes = checked_alloc_elems::<u8>(max_activation_scratch_bytes(max_proj_cols))?;

        Ok(Self {
            xq: vec![0_u8; xq_bytes].into_boxed_slice(),
            embed_row: vec![0.0; hidden].into_boxed_slice(),
            streams: vec![0.0; streams_len].into_boxed_slice(),
            streams_next: vec![0.0; streams_len].into_boxed_slice(),
            hc_normed: vec![0.0; hc_dim].into_boxed_slice(),
            hc_mixes: [0.0; HC_MIX],
            hc_coeffs: Vec::with_capacity(max_batch_cols),
            collapsed: vec![0.0; hidden].into_boxed_slice(),
            normed_cols: vec![0.0; cols_hidden].into_boxed_slice(),
            sublayer_cols: vec![0.0; cols_hidden].into_boxed_slice(),
            trunk_out_cols: vec![0.0; cols_hidden].into_boxed_slice(),
            mtp_zero_h: vec![0.0; hidden].into_boxed_slice(),
            mtp_eh_concat: vec![0.0; two_hidden].into_boxed_slice(),
            mtp_inp_sa: vec![0.0; hidden].into_boxed_slice(),
            mtp_ffn_inp: vec![0.0; hidden].into_boxed_slice(),
            mtp_post_ffn: vec![0.0; hidden].into_boxed_slice(),
            mtp_h_nextn: vec![0.0; hidden].into_boxed_slice(),
            q_resid: vec![0.0; q_rank_len].into_boxed_slice(),
            mla_latent: vec![0.0; latent_len].into_boxed_slice(),
            mla_queries: vec![0.0; mla_batch_len].into_boxed_slice(),
            mla_attn: vec![0.0; mla_batch_len].into_boxed_slice(),
            mla_values: vec![0.0; mla_val_len].into_boxed_slice(),
            attends: vec![false; attends_len].into_boxed_slice(),
            mla_proj: MlaProjectScratch::new(&mla),
            mla_attend: MlaAttendScratch::new(&mla),
            idx: IndexerRunnerScratch::new(&config.indexer(), max_cells)?,
            ffn: Glm5FfnScratch::new(hidden, max_inter, num_experts, top_k),
            logits: vec![0.0; vocab_len].into_boxed_slice(),
        })
    }

    fn allocated_bytes(&self) -> usize {
        core::mem::size_of_val(&*self.xq)
            + core::mem::size_of_val(&*self.embed_row)
            + core::mem::size_of_val(&*self.streams)
            + core::mem::size_of_val(&*self.streams_next)
            + core::mem::size_of_val(&*self.hc_normed)
            + self.hc_coeffs.capacity() * core::mem::size_of::<HcCoefficients>()
            + core::mem::size_of_val(&*self.collapsed)
            + core::mem::size_of_val(&*self.normed_cols)
            + core::mem::size_of_val(&*self.sublayer_cols)
            + core::mem::size_of_val(&*self.trunk_out_cols)
            + core::mem::size_of_val(&*self.mtp_zero_h)
            + core::mem::size_of_val(&*self.mtp_eh_concat)
            + core::mem::size_of_val(&*self.mtp_inp_sa)
            + core::mem::size_of_val(&*self.mtp_ffn_inp)
            + core::mem::size_of_val(&*self.mtp_post_ffn)
            + core::mem::size_of_val(&*self.mtp_h_nextn)
            + core::mem::size_of_val(&*self.q_resid)
            + core::mem::size_of_val(&*self.mla_latent)
            + core::mem::size_of_val(&*self.mla_queries)
            + core::mem::size_of_val(&*self.mla_attn)
            + core::mem::size_of_val(&*self.mla_values)
            + core::mem::size_of_val(&*self.attends)
            + self.mla_proj.allocated_bytes()
            + self.mla_attend.allocated_bytes()
            + self.idx.allocated_bytes()
            + self.ffn.allocated_bytes()
            + core::mem::size_of_val(&*self.logits)
    }
}

/// Stateful, zero-hot-path-allocation trunk and NextN MTP runner for GLM-5.3-Flash (`glm5-next`).
#[derive(Debug)]
pub struct Glm5Runner {
    config: Glm5Config,
    max_seq_len: usize,
    max_batch_cols: usize,
    family: SeqFamily,
    seq: Box<SeqState<Glm5Cache>>,
    scratch: Box<Glm5Scratch>,
    accel_state_latched: bool,
    has_last_mtp_stages: bool,
    stage_digests_enabled: bool,
    stage_digests: Vec<(StageId, u64)>,
}

fn record_or_update_stage(
    stages: &mut Vec<(StageId, u64)>,
    cursor: &mut usize,
    id: StageId,
    values: &[f32],
) {
    if let Some((_, digest)) = stages.get_mut(*cursor) {
        *digest = fork_fnv1a64_update_f32(*digest, values);
    } else {
        stages.push((id, fork_fnv1a64_f32(values)));
    }
    *cursor += 1;
}

impl Glm5Runner {
    /// Pre-allocates a heap-boxed [`Glm5Runner`] and initial bound [`SeqState<Glm5Cache>`] for up
    /// to `max_seq_len` tokens. Requires `kv_precision == KvPrecision::F16`.
    pub fn new_boxed(
        config: Glm5Config,
        max_seq_len: usize,
        kv_precision: KvPrecision,
    ) -> Result<Box<Self>, Glm5RunnerError> {
        let cache = Glm5Cache::new_boxed(config.clone(), max_seq_len, kv_precision)?;
        let max_batch_cols = max_seq_len.clamp(MAX_BATCH_COLUMNS, GLM5_MAX_UBATCH_COLUMNS);
        let scratch = Box::new(Glm5Scratch::new(&config, max_seq_len, max_batch_cols)?);
        let stage_cap = checked_alloc_elems::<(StageId, u64)>(
            config
                .spec()
                .layers()
                .checked_mul(2)
                .and_then(|n| n.checked_add(3)),
        )?;
        let family = SeqFamily::unique();
        let hidden = config.hidden();
        let seq = SeqState::new(family, cache, hidden, max_batch_cols, hidden)
            .ok_or(CacheError::CapacityOverflow)?;
        Ok(Box::new(Self {
            config,
            max_seq_len,
            max_batch_cols,
            family,
            seq,
            scratch,
            accel_state_latched: false,
            has_last_mtp_stages: false,
            stage_digests_enabled: false,
            stage_digests: Vec::with_capacity(stage_cap),
        }))
    }

    #[must_use]
    pub const fn config(&self) -> &Glm5Config {
        &self.config
    }

    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Maximum tokens accepted in one [`ModelRunner::forward_prefill_chunk`] /
    /// [`ModelRunner::forward_columns`] call (`32..=2048`).
    #[must_use]
    pub const fn max_batch_columns(&self) -> usize {
        self.max_batch_cols
    }

    #[must_use]
    pub fn cache(&self) -> &Glm5Cache {
        self.seq.cache()
    }

    /// Count of committed trunk MoE router columns on the bound sequence where two chosen experts
    /// tied or the `top_k`-th chosen expert tied a rejected expert at the cut.
    #[must_use]
    pub fn router_ties(&self) -> u64 {
        self.seq.cache().router_ties
    }

    /// Count of committed over-budget trunk DSA indexer queries on the bound sequence whose budget
    /// cut fell on equal pool scores.
    #[must_use]
    pub fn indexer_cut_ties(&self) -> u64 {
        self.seq.cache().indexer_cut_ties
    }

    /// Count of NextN draft-head MoE router columns on the bound sequence that observed a tie.
    #[must_use]
    pub fn mtp_router_ties(&self) -> u64 {
        self.seq.cache().mtp_router_ties
    }

    /// Count of NextN draft-head over-budget DSA indexer queries on the bound sequence whose
    /// budget cut fell on equal pool scores.
    #[must_use]
    pub fn mtp_indexer_cut_ties(&self) -> u64 {
        self.seq.cache().mtp_indexer_cut_ties
    }

    /// Cumulative `(mtp_router_ties, mtp_indexer_cut_ties)` observed on the NextN draft head.
    #[must_use]
    pub fn mtp_selection_ties(&self) -> (u64, u64) {
        (self.mtp_router_ties(), self.mtp_indexer_cut_ties())
    }

    /// Intermediate `graph_mtp` tensors from the most recent committed `forward_mtp_draft_*` call
    /// on this runner, or `None` when cleared by any intervening trunk pass, KV sync, rollback,
    /// restore, sequence swap, or reset.
    #[must_use]
    pub fn last_mtp_stages(&self) -> Option<Glm5MtpStageView<'_>> {
        if !self.has_last_mtp_stages
            || self.seq.cache().is_poisoned()
            || self.seq.draft().pos().is_none()
        {
            return None;
        }
        let hidden = self.config.hidden();
        Some(Glm5MtpStageView {
            tok_embd: &self.scratch.embed_row[..hidden],
            enorm: &self.scratch.mtp_eh_concat[..hidden],
            hnorm: &self.scratch.mtp_eh_concat[hidden..2 * hidden],
            eh_proj: &self.scratch.mtp_inp_sa[..hidden],
            attn_norm: &self.scratch.normed_cols[hidden..2 * hidden],
            attn_out: &self.scratch.sublayer_cols[..hidden],
            ffn_inp: &self.scratch.mtp_ffn_inp[..hidden],
            ffn_norm: &self.scratch.normed_cols[..hidden],
            ffn_out: &self.scratch.collapsed[..hidden],
            post_ffn: &self.scratch.mtp_post_ffn[..hidden],
            h_nextn: self.seq.draft().values(),
            logits: &self.scratch.logits,
        })
    }

    pub fn reset_tie_counts(&mut self) {
        let cache = self.seq.cache_mut();
        cache.router_ties = 0;
        cache.indexer_cut_ties = 0;
        cache.mtp_router_ties = 0;
        cache.mtp_indexer_cut_ties = 0;
    }

    /// Total heap bytes allocated across the bound [`SeqState<Glm5Cache>`] and runner scratch.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        self.seq
            .allocated_bytes()
            .saturating_add(self.scratch.allocated_bytes())
            .saturating_add(
                self.stage_digests
                    .capacity()
                    .saturating_mul(core::mem::size_of::<(StageId, u64)>()),
            )
    }

    /// Pre-`output_norm` collapsed 4-stream mean (`hc_head` in the fork, `[hidden]`) for the final
    /// column of the most recent trunk pass, or `None` when no valid trunk pass is active.
    #[must_use]
    pub fn last_hc_mean(&self) -> Option<&[f32]> {
        if self.seq.cache().is_poisoned()
            || !self.seq.cache().has_last_hc_mean
            || self.seq.trunk().cols() == 0
        {
            None
        } else {
            Some(&self.seq.cache().last_hc_mean)
        }
    }

    /// Captures a self-contained [`Glm5PrefixSnapshot`] of the currently bound conversation at
    /// `self.trunk_position()`.
    pub fn capture_prefix_snapshot(&self) -> Result<Glm5PrefixSnapshot, Glm5RunnerError> {
        if self.accel_state_latched && self.trunk_position() > 0 {
            return Err(Glm5RunnerError::AccelRollbackUnsupported);
        }
        self.seq.cache().capture_prefix_snapshot()
    }

    /// Restores a self-contained [`Glm5PrefixSnapshot`] into the currently bound conversation.
    pub fn restore_prefix_snapshot<W: Glm5WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        snapshot: &Glm5PrefixSnapshot,
    ) -> Result<(), Glm5RunnerError> {
        self.has_last_mtp_stages = false;
        self.stage_digests.clear();
        if weights.config() != &self.config {
            return Err(Glm5RunnerError::ConfigMismatch);
        }
        if (self.accel_state_latched || weights.has_accel_state()) && snapshot.seq_len > 0 {
            return Err(Glm5RunnerError::AccelRollbackUnsupported);
        }
        self.seq.cache().validate_prefix_snapshot(snapshot)?;
        if weights.has_accel_state() {
            self.accel_state_latched = true;
        }
        if let Err(err) = weights.reset_accel_state() {
            self.seq.cache_mut().poisoned = true;
            self.seq.cache_mut().has_last_hc_mean = false;
            self.seq.trunk_mut().clear();
            self.seq.draft_mut().clear();
            return Err(err);
        }
        self.accel_state_latched = false;
        self.seq.cache_mut().restore_prefix_snapshot(snapshot)?;
        self.seq.trunk_mut().clear();
        self.seq.draft_mut().clear();
        Ok(())
    }

    fn validate_pass_inputs<W: Glm5WeightProvider + ?Sized>(
        &self,
        weights: &W,
        tokens: &[u32],
        max_cols: usize,
    ) -> Result<(), Glm5RunnerError> {
        if weights.config() != &self.config {
            return Err(Glm5RunnerError::ConfigMismatch);
        }
        if self.seq.cache().is_poisoned() {
            return Err(Glm5RunnerError::CachePoisoned);
        }
        if tokens.is_empty() {
            return Err(Glm5RunnerError::EmptyTokenBatch);
        }
        if tokens.len() > max_cols {
            return Err(Glm5RunnerError::BatchTooLarge {
                got: tokens.len(),
                max: max_cols,
            });
        }
        let end_pos = self
            .seq
            .cache()
            .seq_len()
            .checked_add(tokens.len())
            .ok_or(CacheError::CapacityOverflow)?;
        if end_pos > self.max_seq_len {
            return Err(CacheError::SequenceFull {
                max_seq_len: self.max_seq_len,
            }
            .into());
        }
        let vocab_size = self.config.vocab_size();
        for &tok in tokens {
            if (tok as usize) >= vocab_size {
                return Err(Glm5RunnerError::TokenOutOfVocabulary {
                    token_id: tok,
                    vocab_size,
                });
            }
        }
        if weights.output_norm().len() != self.config.hidden() {
            return Err(Glm5Error::Length {
                what: "output_norm.weight",
                expected: self.config.hidden(),
                actual: weights.output_norm().len(),
            }
            .into());
        }
        Ok(())
    }

    /// Runs `tokens` (`1..=self.max_batch_cols`) through all trunk layers, writing each column's
    /// post-`hc_mean` + post-`output_norm` hidden vector (`result_norm` / `h_nextn`) into
    /// `scratch.trunk_out_cols[dst_col_offset * hidden..(dst_col_offset + tokens.len()) * hidden]`
    /// and advancing `cache.seq_len`.
    fn advance_trunk_batch<W: Glm5WeightProvider + ?Sized>(
        config: &Glm5Config,
        cache: &mut Glm5Cache,
        scratch: &mut Glm5Scratch,
        weights: &mut W,
        tokens: &[u32],
        dst_col_offset: usize,
        mut stage_out: Option<&mut Vec<(StageId, u64)>>,
    ) -> Result<(), Glm5RunnerError> {
        let k = tokens.len();
        let hidden = config.hidden();
        let hc_dim = hidden * HC_STREAMS;
        let spec = config.spec();
        let start_pos = cache.seq_len;
        let mut stage_cursor = 0usize;
        let num_layers = spec.layers();
        let mla_spec = config.mla();
        let idx_spec = config.indexer();
        let q_row = mla_spec.heads() * mla_spec.latent();
        let num_threads = weights.threads();

        // Any error during embedding or trunk block execution poisons `cache` so multi-column or
        // multi-step verify callers never observe partially advanced layer state as healthy.
        let step_result = (|| -> Result<(), Glm5RunnerError> {
            // 1. Token embedding lookup + 4-stream replication (`inp_embd` -> `hc_init`).
            for (col, &tok) in tokens.iter().enumerate() {
                weights.embed_token(tok, &mut scratch.embed_row)?;
                spec.hc_embed(
                    &scratch.embed_row,
                    &mut scratch.streams[col * hc_dim..(col + 1) * hc_dim],
                )?;
            }
            if let Some(stages) = stage_out.as_deref_mut() {
                record_or_update_stage(
                    stages,
                    &mut stage_cursor,
                    StageId::Embed,
                    &scratch.streams[..k * hc_dim],
                );
            }

            // 2. Trunk blocks `0..spec.layers()`.
            for (il, layer_slot) in cache.layers.iter_mut().enumerate().take(num_layers) {
                let (lw, ops) = weights.trunk_layer_and_ops(il)?;
                if lw.attn_norm.len() != hidden || lw.ffn_norm.len() != hidden {
                    return Err(Glm5Error::Length {
                        what: "layer norm weight",
                        expected: hidden,
                        actual: if lw.attn_norm.len() != hidden {
                            lw.attn_norm.len()
                        } else {
                            lw.ffn_norm.len()
                        },
                    }
                    .into());
                }

                // 2a. `hc_attn` pre-collapse + `attn_norm`.
                scratch.hc_coeffs.clear();
                for col in 0..k {
                    let res_col = &scratch.streams[col * hc_dim..(col + 1) * hc_dim];
                    spec.hc_normalize(res_col, &mut scratch.hc_normed)?;
                    ops.dot_mat_vec(
                        lw.hc_attn_fn,
                        &scratch.hc_normed,
                        &mut scratch.xq,
                        &mut scratch.hc_mixes,
                    )?;
                    let coeffs = lw.hc_attn.coefficients(&scratch.hc_mixes);
                    coeffs.collapse(res_col, &mut scratch.collapsed)?;
                    scratch.hc_coeffs.push(coeffs);

                    let normed = &mut scratch.normed_cols[col * hidden..(col + 1) * hidden];
                    rms_norm(&scratch.collapsed, spec.rms_eps(), normed)?;
                    for (v, &w) in normed.iter_mut().zip(lw.attn_norm) {
                        *v *= w;
                    }
                }

                // 2b. Token mixer (`KDA` or `DSA`).
                match (layer_slot, lw.mixer) {
                    (Glm5LayerSlot::Kda(kda_state), Glm5MixerWeights::Kda(kda_w)) => {
                        for col in 0..k {
                            let x = &scratch.normed_cols[col * hidden..(col + 1) * hidden];
                            let y = &mut scratch.sublayer_cols[col * hidden..(col + 1) * hidden];
                            kda_state.forward_with_ops::<_, Glm5RunnerError, _>(
                                &kda_w,
                                x,
                                &mut scratch.xq,
                                y,
                                |m, xin, xq, dst| ops.dot_mat_vec(m, xin, xq, dst),
                            )?;
                        }
                    }
                    (
                        Glm5LayerSlot::Dsa { mla, indexer },
                        Glm5MixerWeights::Dsa {
                            mla: mla_w,
                            indexer: idx_w,
                        },
                    ) => {
                        if k < FA_TILE {
                            // For `< 64` columns (`MAX_BATCH_COLUMNS = 32`, partial speculative
                            // replay, and single-token decode), step each query column at `n == 1`
                            // over its exact causal `padded_view()` so `K`-column prefill and
                            // partial verify replay are bit-identical to 1-token decode across
                            // the `>= 512`-cell split-KV threshold at every thread count.
                            for col in 0..k {
                                let pos = start_pos + col;
                                let x = &scratch.normed_cols[col * hidden..(col + 1) * hidden];
                                let q_col =
                                    &mut scratch.mla_queries[col * q_row..(col + 1) * q_row];
                                mla_spec.project_into_with_ops::<_, Glm5RunnerError, _>(
                                    &mla_w,
                                    x,
                                    &mut scratch.xq,
                                    &mut scratch.mla_proj,
                                    &mut scratch.q_resid,
                                    q_col,
                                    &mut scratch.mla_latent,
                                    |m, xin, xq, dst| ops.dot_mat_vec(m, xin, xq, dst),
                                )?;
                                mla.push_latent(&scratch.mla_latent)?;

                                idx_spec.project_into_with_ops::<_, Glm5RunnerError, _>(
                                    &idx_w,
                                    x,
                                    &scratch.q_resid,
                                    &mut scratch.xq,
                                    &mut scratch.idx.raw_key,
                                    &mut scratch.idx.q,
                                    &mut scratch.idx.key,
                                    &mut scratch.idx.gate,
                                    &mut scratch.idx.weights,
                                    |m, xin, xq, dst| ops.dot_mat_vec(m, xin, xq, dst),
                                )?;
                                indexer.push_with_scratch(
                                    &idx_spec,
                                    &idx_w,
                                    &scratch.idx.key,
                                    &scratch.idx.gate,
                                    &mut scratch.idx.pool_logits_probs,
                                    &mut scratch.idx.pooled_tmp,
                                )?;

                                let visible = idx_spec.visible_pools(pos);
                                idx_spec.scores_with_scratch(
                                    indexer,
                                    pos,
                                    &scratch.idx.q,
                                    &scratch.idx.weights,
                                    &mut scratch.idx.score_key,
                                    &mut scratch.idx.scores[..visible],
                                )?;
                                let col_n_kv = mla.padded_cells();
                                let attends_row = &mut scratch.attends[..col_n_kv];
                                let cut_tied = idx_spec.select_and_mark(
                                    indexer,
                                    pos,
                                    &scratch.idx.scores[..visible],
                                    &mut scratch.idx.pool_indices,
                                    attends_row,
                                )?;
                                if cut_tied {
                                    cache.indexer_cut_ties =
                                        cache.indexer_cut_ties.saturating_add(1);
                                }

                                let attn_col =
                                    &mut scratch.mla_attn[col * q_row..(col + 1) * q_row];
                                mla_spec.attend_with_scratch(
                                    q_col,
                                    mla.padded_view(),
                                    attends_row,
                                    num_threads,
                                    &mut scratch.mla_attend,
                                    attn_col,
                                )?;
                                let y =
                                    &mut scratch.sublayer_cols[col * hidden..(col + 1) * hidden];
                                mla_spec.output_with_ops::<_, Glm5RunnerError, _>(
                                    &mla_w,
                                    attn_col,
                                    &mut scratch.xq,
                                    &mut scratch.mla_values,
                                    y,
                                    |m, xin, xq, dst| ops.dot_mat_vec(m, xin, xq, dst),
                                )?;
                            }
                        } else {
                            let end_pos = start_pos + k;
                            let n_kv = end_pos.max(1).next_multiple_of(GLM5_KV_PAD);
                            for col in 0..k {
                                let pos = start_pos + col;
                                let x = &scratch.normed_cols[col * hidden..(col + 1) * hidden];
                                mla_spec.project_into_with_ops::<_, Glm5RunnerError, _>(
                                    &mla_w,
                                    x,
                                    &mut scratch.xq,
                                    &mut scratch.mla_proj,
                                    &mut scratch.q_resid,
                                    &mut scratch.mla_queries[col * q_row..(col + 1) * q_row],
                                    &mut scratch.mla_latent,
                                    |m, xin, xq, dst| ops.dot_mat_vec(m, xin, xq, dst),
                                )?;
                                mla.push_latent(&scratch.mla_latent)?;

                                idx_spec.project_into_with_ops::<_, Glm5RunnerError, _>(
                                    &idx_w,
                                    x,
                                    &scratch.q_resid,
                                    &mut scratch.xq,
                                    &mut scratch.idx.raw_key,
                                    &mut scratch.idx.q,
                                    &mut scratch.idx.key,
                                    &mut scratch.idx.gate,
                                    &mut scratch.idx.weights,
                                    |m, xin, xq, dst| ops.dot_mat_vec(m, xin, xq, dst),
                                )?;
                                indexer.push_with_scratch(
                                    &idx_spec,
                                    &idx_w,
                                    &scratch.idx.key,
                                    &scratch.idx.gate,
                                    &mut scratch.idx.pool_logits_probs,
                                    &mut scratch.idx.pooled_tmp,
                                )?;

                                let visible = idx_spec.visible_pools(pos);
                                idx_spec.scores_with_scratch(
                                    indexer,
                                    pos,
                                    &scratch.idx.q,
                                    &scratch.idx.weights,
                                    &mut scratch.idx.score_key,
                                    &mut scratch.idx.scores[..visible],
                                )?;
                                let attends_row =
                                    &mut scratch.attends[col * n_kv..(col + 1) * n_kv];
                                let cut_tied = idx_spec.select_and_mark(
                                    indexer,
                                    pos,
                                    &scratch.idx.scores[..visible],
                                    &mut scratch.idx.pool_indices,
                                    attends_row,
                                )?;
                                if cut_tied {
                                    cache.indexer_cut_ties =
                                        cache.indexer_cut_ties.saturating_add(1);
                                }
                            }

                            mla_spec.attend_with_scratch(
                                &scratch.mla_queries[..k * q_row],
                                mla.padded_view(),
                                &scratch.attends[..k * n_kv],
                                num_threads,
                                &mut scratch.mla_attend,
                                &mut scratch.mla_attn[..k * q_row],
                            )?;

                            for col in 0..k {
                                let attn_col = &scratch.mla_attn[col * q_row..(col + 1) * q_row];
                                let y =
                                    &mut scratch.sublayer_cols[col * hidden..(col + 1) * hidden];
                                mla_spec.output_with_ops::<_, Glm5RunnerError, _>(
                                    &mla_w,
                                    attn_col,
                                    &mut scratch.xq,
                                    &mut scratch.mla_values,
                                    y,
                                    |m, xin, xq, dst| ops.dot_mat_vec(m, xin, xq, dst),
                                )?;
                            }
                        }
                    }
                    _ => return Err(Glm5RunnerError::LayerKindMismatch { layer: il }),
                }

                // 2c. `hc_attn` post-combine.
                for (col, coeff) in scratch.hc_coeffs.iter().enumerate().take(k) {
                    let res_col = &scratch.streams[col * hc_dim..(col + 1) * hc_dim];
                    let y = &scratch.sublayer_cols[col * hidden..(col + 1) * hidden];
                    coeff.combine(
                        y,
                        res_col,
                        &mut scratch.streams_next[col * hc_dim..(col + 1) * hc_dim],
                    )?;
                }
                core::mem::swap(&mut scratch.streams, &mut scratch.streams_next);
                let layer_u16 = u16::try_from(il).map_err(|_| CacheError::CapacityOverflow)?;
                if let Some(stages) = stage_out.as_deref_mut() {
                    record_or_update_stage(
                        stages,
                        &mut stage_cursor,
                        StageId::LayerAttn { layer: layer_u16 },
                        &scratch.streams[..k * hc_dim],
                    );
                }

                // 2d. `hc_ffn` pre-collapse + `ffn_norm`.
                scratch.hc_coeffs.clear();
                for col in 0..k {
                    let res_col = &scratch.streams[col * hc_dim..(col + 1) * hc_dim];
                    spec.hc_normalize(res_col, &mut scratch.hc_normed)?;
                    ops.dot_mat_vec(
                        lw.hc_ffn_fn,
                        &scratch.hc_normed,
                        &mut scratch.xq,
                        &mut scratch.hc_mixes,
                    )?;
                    let coeffs = lw.hc_ffn.coefficients(&scratch.hc_mixes);
                    coeffs.collapse(res_col, &mut scratch.collapsed)?;
                    scratch.hc_coeffs.push(coeffs);

                    let normed = &mut scratch.normed_cols[col * hidden..(col + 1) * hidden];
                    rms_norm(&scratch.collapsed, spec.rms_eps(), normed)?;
                    for (v, &w) in normed.iter_mut().zip(lw.ffn_norm) {
                        *v *= w;
                    }
                }

                // 2e. FFN (`Dense` or `Moe`).
                match (spec.ffn(il), lw.ffn) {
                    (Some(Glm5Ffn::Dense), Glm5FfnWeights::Dense(swiglu)) => {
                        if swiglu.hidden() != hidden {
                            return Err(Glm5Error::Length {
                                what: "dense FFN hidden size",
                                expected: hidden,
                                actual: swiglu.hidden(),
                            }
                            .into());
                        }
                        if swiglu.inter() != config.dense_ffn() {
                            return Err(Glm5Error::Length {
                                what: "dense FFN intermediate size",
                                expected: config.dense_ffn(),
                                actual: swiglu.inter(),
                            }
                            .into());
                        }
                        for col in 0..k {
                            let x = &scratch.normed_cols[col * hidden..(col + 1) * hidden];
                            let y = &mut scratch.sublayer_cols[col * hidden..(col + 1) * hidden];
                            swiglu.forward_with_scratch::<_, Glm5RunnerError, _>(
                                x,
                                &mut scratch.xq,
                                &mut scratch.ffn,
                                y,
                                |m, xin, xq, dst| ops.dot_mat_vec(m, xin, xq, dst),
                            )?;
                        }
                    }
                    (Some(Glm5Ffn::Moe), Glm5FfnWeights::Moe(moe)) => {
                        if moe.hidden() != hidden {
                            return Err(Glm5Error::Length {
                                what: "MoE FFN hidden size",
                                expected: hidden,
                                actual: moe.hidden(),
                            }
                            .into());
                        }
                        if moe.num_experts() != config.num_experts() {
                            return Err(Glm5Error::Length {
                                what: "MoE routed expert count",
                                expected: config.num_experts(),
                                actual: moe.num_experts(),
                            }
                            .into());
                        }
                        if moe.experts_per_tok() != config.experts_per_tok() {
                            return Err(Glm5Error::Length {
                                what: "MoE active experts per token",
                                expected: config.experts_per_tok(),
                                actual: moe.experts_per_tok(),
                            }
                            .into());
                        }
                        if moe.expert_inter() != config.expert_ffn() {
                            return Err(Glm5Error::Length {
                                what: "MoE routed expert intermediate size",
                                expected: config.expert_ffn(),
                                actual: moe.expert_inter(),
                            }
                            .into());
                        }
                        if moe.shared_inter() != config.shared_ffn() {
                            return Err(Glm5Error::Length {
                                what: "MoE shared expert intermediate size",
                                expected: config.shared_ffn(),
                                actual: moe.shared_inter(),
                            }
                            .into());
                        }
                        for col in 0..k {
                            let x = &scratch.normed_cols[col * hidden..(col + 1) * hidden];
                            let y = &mut scratch.sublayer_cols[col * hidden..(col + 1) * hidden];
                            let tied = moe.forward_with_ops::<_, Glm5RunnerError, _>(
                                x,
                                &mut scratch.xq,
                                &mut scratch.ffn,
                                y,
                                |m, xin, xq, dst| ops.dot_mat_vec(m, xin, xq, dst),
                            )?;
                            if tied {
                                cache.router_ties = cache.router_ties.saturating_add(1);
                            }
                        }
                    }
                    _ => return Err(Glm5RunnerError::LayerKindMismatch { layer: il }),
                }

                // 2f. `hc_ffn` post-combine.
                for (col, coeff) in scratch.hc_coeffs.iter().enumerate().take(k) {
                    let res_col = &scratch.streams[col * hc_dim..(col + 1) * hc_dim];
                    let y = &scratch.sublayer_cols[col * hidden..(col + 1) * hidden];
                    coeff.combine(
                        y,
                        res_col,
                        &mut scratch.streams_next[col * hc_dim..(col + 1) * hc_dim],
                    )?;
                }
                core::mem::swap(&mut scratch.streams, &mut scratch.streams_next);
                if let Some(stages) = stage_out.as_deref_mut() {
                    record_or_update_stage(
                        stages,
                        &mut stage_cursor,
                        StageId::LayerFfn { layer: layer_u16 },
                        &scratch.streams[..k * hc_dim],
                    );
                }
            }

            // 3. Trunk exit: 4-stream mean (`hc_head`) -> `output_norm` (`result_norm` / `h_nextn`).
            let out_norm_w = weights.output_norm();
            for col in 0..k {
                spec.hc_mean(
                    &scratch.streams[col * hc_dim..(col + 1) * hc_dim],
                    &mut scratch.collapsed,
                )?;
                if col + 1 == k {
                    cache.last_hc_mean.copy_from_slice(&scratch.collapsed);
                    cache.has_last_hc_mean = true;
                }
                let dst_col = dst_col_offset + col;
                let dst = &mut scratch.trunk_out_cols[dst_col * hidden..(dst_col + 1) * hidden];
                rms_norm(&scratch.collapsed, spec.rms_eps(), dst)?;
                for (d, &w) in dst.iter_mut().zip(out_norm_w) {
                    *d *= w;
                }
            }

            if start_pos == 0 {
                cache.first_token = Some(tokens[0]);
            }
            cache.seq_len = start_pos + k;
            Ok(())
        })();

        if let Err(err) = step_result {
            cache.poisoned = true;
            cache.has_last_hc_mean = false;
            if let Some(stages) = stage_out {
                stages.clear();
            }
            return Err(err);
        }
        Ok(())
    }
}

impl StageDigest for Glm5Runner {
    fn set_stage_digests_enabled(&mut self, enabled: bool) {
        self.stage_digests_enabled = enabled;
        if !enabled {
            self.stage_digests.clear();
        }
    }

    fn stage_digests_enabled(&self) -> bool {
        self.stage_digests_enabled
    }

    fn clear_stage_digests(&mut self) {
        self.stage_digests.clear();
    }

    fn stage_digests(&self) -> &[(StageId, u64)] {
        if self.stage_digests_enabled {
            &self.stage_digests
        } else {
            &[]
        }
    }
}

impl ModelRunner for Glm5Runner {
    type Cache = Glm5Cache;
    type Weights = dyn Glm5WeightProvider;
    type Error = Glm5RunnerError;

    fn new_sequence(&self) -> Result<Box<SeqState<Self::Cache>>, Self::Error> {
        let cache = Glm5Cache::new_boxed(
            self.config.clone(),
            self.max_seq_len,
            self.config.cache_precision(),
        )?;
        let hidden = self.config.hidden();
        SeqState::new(self.family, cache, hidden, self.max_batch_cols, hidden)
            .ok_or_else(|| CacheError::CapacityOverflow.into())
    }

    fn swap_sequence(&mut self, seq: &mut Box<SeqState<Self::Cache>>) -> Result<(), Self::Error> {
        if self.accel_state_latched {
            return Err(Glm5RunnerError::SequenceSwapUnsupportedWithAccelState);
        }
        if seq.family() != self.family {
            return Err(Glm5RunnerError::SequenceFamilyMismatch);
        }
        core::mem::swap(&mut self.seq, seq);
        self.has_last_mtp_stages = false;
        self.stage_digests.clear();
        Ok(())
    }

    fn allocate_trunk_snapshot(&self) -> Result<Box<Glm5TrunkSnapshot>, Self::Error> {
        self.seq.cache().allocate_trunk_snapshot()
    }

    fn reset(&mut self, weights: &mut Self::Weights) -> Result<(), Self::Error> {
        self.has_last_mtp_stages = false;
        self.stage_digests.clear();
        if weights.config() != &self.config {
            return Err(Glm5RunnerError::ConfigMismatch);
        }
        if weights.has_accel_state() {
            self.accel_state_latched = true;
        }
        if let Err(err) = weights.reset_accel_state() {
            self.seq.cache_mut().poisoned = true;
            self.seq.cache_mut().has_last_hc_mean = false;
            self.seq.trunk_mut().clear();
            self.seq.draft_mut().clear();
            return Err(err);
        }
        self.accel_state_latched = false;
        self.seq.cache_mut().reset();
        self.seq.trunk_mut().clear();
        self.seq.draft_mut().clear();
        Ok(())
    }

    fn trunk_position(&self) -> usize {
        self.seq.cache().seq_len()
    }

    fn max_prefill_columns(&self) -> usize {
        self.max_batch_cols
    }

    fn selection_ties(&self) -> (u64, u64) {
        (self.router_ties(), self.indexer_cut_ties())
    }

    fn trunk_hidden_col(&self, col: usize) -> Option<&[f32]> {
        if self.seq.cache().is_poisoned() {
            return None;
        }
        self.seq.trunk().col(col)
    }

    fn forward_columns(
        &mut self,
        weights: &mut Self::Weights,
        tokens: &[u32],
    ) -> Result<&[f32], Self::Error> {
        match self.forward_prefill_chunk(weights, tokens, true)? {
            Some(logits) => Ok(logits),
            None => Err(Glm5RunnerError::EmptyTokenBatch),
        }
    }

    fn forward_prefill_chunk(
        &mut self,
        weights: &mut Self::Weights,
        tokens: &[u32],
        compute_last_logits: bool,
    ) -> Result<Option<&[f32]>, Self::Error> {
        self.stage_digests.clear();
        self.validate_pass_inputs(weights, tokens, self.max_batch_cols)?;
        let start_pos = self.seq.cache().seq_len();
        let use_accel = weights.has_accel_state();
        if (use_accel && start_pos > 0 && !self.accel_state_latched)
            || (!use_accel && self.accel_state_latched)
        {
            return Err(Glm5RunnerError::AccelStateMismatch);
        }
        if use_accel {
            self.accel_state_latched = true;
        }
        let k = tokens.len();
        let hidden = self.config.hidden();
        self.has_last_mtp_stages = false;
        self.seq.trunk_mut().clear();
        self.seq.draft_mut().clear();

        {
            let seq = &mut *self.seq;
            let stage_opt = if self.stage_digests_enabled {
                Some(&mut self.stage_digests)
            } else {
                None
            };
            Self::advance_trunk_batch(
                &self.config,
                seq.cache_mut(),
                &mut self.scratch,
                weights,
                tokens,
                0,
                stage_opt,
            )?;
            seq.trunk_mut().buffer_mut()[..k * hidden]
                .copy_from_slice(&self.scratch.trunk_out_cols[..k * hidden]);
            seq.trunk_mut().set_valid(start_pos, k);
        }

        if !compute_last_logits {
            return Ok(None);
        }

        let last_col = &self.seq.trunk().buffer()[(k - 1) * hidden..k * hidden];
        if let Err(err) =
            weights.project_lm_head(last_col, &mut self.scratch.xq, &mut self.scratch.logits)
        {
            self.seq.cache_mut().poisoned = true;
            self.seq.cache_mut().has_last_hc_mean = false;
            self.seq.trunk_mut().clear();
            self.seq.draft_mut().clear();
            self.stage_digests.clear();
            return Err(err);
        }
        if self.stage_digests_enabled {
            self.stage_digests
                .push((StageId::FinalNorm, fork_fnv1a64_f32(last_col)));
            self.stage_digests
                .push((StageId::Logits, fork_fnv1a64_f32(&self.scratch.logits)));
        }
        Ok(Some(&self.scratch.logits))
    }

    fn project_logits(
        &mut self,
        weights: &mut Self::Weights,
        trunk_col: usize,
    ) -> Result<&[f32], Self::Error> {
        self.has_last_mtp_stages = false;
        self.stage_digests.clear();
        if weights.config() != &self.config {
            return Err(Glm5RunnerError::ConfigMismatch);
        }
        if self.seq.cache().is_poisoned() {
            return Err(Glm5RunnerError::CachePoisoned);
        }
        let valid_cols = self.seq.trunk().cols();
        let Some(col_hidden) = self.seq.trunk().col(trunk_col) else {
            return Err(Glm5RunnerError::InvalidTrunkColumn {
                col: trunk_col,
                valid_cols,
            });
        };
        weights.project_lm_head(col_hidden, &mut self.scratch.xq, &mut self.scratch.logits)?;
        if self.stage_digests_enabled {
            self.stage_digests
                .push((StageId::FinalNorm, fork_fnv1a64_f32(col_hidden)));
            self.stage_digests
                .push((StageId::Logits, fork_fnv1a64_f32(&self.scratch.logits)));
        }
        Ok(&self.scratch.logits)
    }

    fn forward_verify_batch(
        &mut self,
        weights: &mut Self::Weights,
        tokens: &[u32],
        snap_col0: &mut Glm5TrunkSnapshot,
    ) -> Result<(), Self::Error> {
        self.stage_digests.clear();
        let max_verify = MAX_DECODE_COLUMNS.min(self.max_batch_cols);
        if tokens.len() < 2 || tokens.len() > max_verify {
            return Err(Glm5RunnerError::VerifyBatchOutOfRange {
                got: tokens.len(),
                max: max_verify,
            });
        }
        self.validate_pass_inputs(weights, tokens, max_verify)?;
        if self.accel_state_latched || weights.has_accel_state() {
            return Err(Glm5RunnerError::AccelRollbackUnsupported);
        }
        if !self.seq.cache().snapshot_matches_geometry(snap_col0) {
            return Err(Glm5RunnerError::InvalidSnapshot);
        }

        let k = tokens.len();
        let hidden = self.config.hidden();
        let start_pos = self.seq.cache().seq_len();
        snap_col0.generation = None;
        snap_col0.saved_col0_pos = None;
        self.has_last_mtp_stages = false;
        self.seq.trunk_mut().clear();
        self.seq.draft_mut().clear();

        // `exact_verify`: advance one token per step (`n == 1`) so every verified column uses the
        // exact single-token decode attention path (including `split_kv` past 512 cells), and
        // capture `snap_col0` immediately after column 0.
        for (col, &tok) in tokens.iter().enumerate() {
            let stage_opt = if self.stage_digests_enabled {
                Some(&mut self.stage_digests)
            } else {
                None
            };
            let step_res = Self::advance_trunk_batch(
                &self.config,
                self.seq.cache_mut(),
                &mut self.scratch,
                weights,
                core::slice::from_ref(&tok),
                col,
                stage_opt,
            );
            if let Err(err) = step_res {
                self.seq.cache_mut().poisoned = true;
                self.seq.cache_mut().has_last_hc_mean = false;
                self.seq.trunk_mut().clear();
                self.seq.draft_mut().clear();
                snap_col0.generation = None;
                snap_col0.saved_col0_pos = None;
                self.stage_digests.clear();
                return Err(err);
            }
            if col == 0 {
                if let Err(err) = self.seq.cache().capture_trunk_snapshot(snap_col0) {
                    self.seq.cache_mut().poisoned = true;
                    self.seq.cache_mut().has_last_hc_mean = false;
                    self.seq.trunk_mut().clear();
                    self.seq.draft_mut().clear();
                    snap_col0.generation = None;
                    snap_col0.saved_col0_pos = None;
                    self.stage_digests.clear();
                    return Err(err);
                }
                snap_col0
                    .saved_col0_hidden
                    .copy_from_slice(&self.scratch.trunk_out_cols[..hidden]);
                snap_col0
                    .saved_col0_hc_mean
                    .copy_from_slice(&self.seq.cache().last_hc_mean);
                snap_col0.saved_col0_pos = Some(start_pos);
            }
        }

        self.seq.trunk_mut().buffer_mut()[..k * hidden]
            .copy_from_slice(&self.scratch.trunk_out_cols[..k * hidden]);
        self.seq.trunk_mut().set_valid(start_pos, k);
        Ok(())
    }

    fn restore_trunk(
        &mut self,
        weights: &mut Self::Weights,
        snapshot: &Glm5TrunkSnapshot,
    ) -> Result<(), Self::Error> {
        self.has_last_mtp_stages = false;
        self.stage_digests.clear();
        if weights.config() != &self.config {
            return Err(Glm5RunnerError::ConfigMismatch);
        }
        if self.accel_state_latched || weights.has_accel_state() {
            return Err(Glm5RunnerError::AccelRollbackUnsupported);
        }
        self.seq.cache_mut().restore_trunk(snapshot)?;
        if let Some(pos0) = snapshot.saved_col0_pos {
            let hidden = self.config.hidden();
            self.seq.trunk_mut().buffer_mut()[..hidden]
                .copy_from_slice(&snapshot.saved_col0_hidden);
            self.seq.trunk_mut().set_valid(pos0, 1);
        } else {
            self.seq.trunk_mut().clear();
        }
        self.has_last_mtp_stages = false;
        self.seq.draft_mut().clear();
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
enum Glm5MtpHiddenSource {
    TrunkCol(usize),
    LastDraftHidden,
}

impl Glm5Runner {
    fn validate_mtp_call<W: Glm5WeightProvider + ?Sized>(
        &mut self,
        weights: &W,
        source: Glm5MtpHiddenSource,
        token_id: u32,
        pos: u32,
    ) -> Result<(usize, usize), Glm5RunnerError> {
        if weights.config() != &self.config {
            return Err(Glm5RunnerError::ConfigMismatch);
        }
        if self.config.spec().nextn_layers() == 0 {
            return Err(Glm5RunnerError::MtpNotConfigured);
        }
        if self.seq.cache().is_poisoned() {
            return Err(Glm5RunnerError::CachePoisoned);
        }
        if (token_id as usize) >= self.config.vocab_size() {
            return Err(Glm5RunnerError::TokenOutOfVocabulary {
                token_id,
                vocab_size: self.config.vocab_size(),
            });
        }
        let (Some(mla), Some(idx)) = (
            self.seq.cache().mtp_mla.as_ref(),
            self.seq.cache().mtp_indexer.as_ref(),
        ) else {
            return Err(Glm5RunnerError::MtpNotConfigured);
        };
        let raw_cells = mla.seq_len();
        if raw_cells != idx.tokens() || raw_cells == 1 {
            self.seq.cache_mut().poisoned = true;
            return Err(Glm5RunnerError::CachePoisoned);
        }
        let logical_pos = raw_cells.saturating_sub(1);
        if logical_pos >= self.max_seq_len {
            return Err(CacheError::SequenceFull {
                max_seq_len: self.max_seq_len,
            }
            .into());
        }
        match source {
            Glm5MtpHiddenSource::TrunkCol(trunk_col) => {
                let valid_cols = self.seq.trunk().cols();
                if trunk_col >= valid_cols {
                    return Err(Glm5RunnerError::InvalidTrunkColumn {
                        col: trunk_col,
                        valid_cols,
                    });
                }
                let abs_pos = self
                    .seq
                    .trunk()
                    .start_pos()
                    .checked_add(trunk_col)
                    .ok_or(CacheError::CapacityOverflow)?;
                if abs_pos != logical_pos {
                    return Err(Glm5RunnerError::MtpPositionMismatch {
                        expected: logical_pos,
                        actual: abs_pos,
                    });
                }
                if raw_cells == 0 && self.seq.cache().first_token.is_none() {
                    return Err(Glm5RunnerError::MtpHiddenUnavailable);
                }
            }
            Glm5MtpHiddenSource::LastDraftHidden => {
                let prev_pos = self
                    .seq
                    .draft()
                    .pos()
                    .ok_or(Glm5RunnerError::MtpHiddenUnavailable)?;
                let next_pos = prev_pos
                    .checked_add(1)
                    .ok_or(CacheError::CapacityOverflow)?;
                if next_pos != logical_pos {
                    return Err(Glm5RunnerError::MtpPositionMismatch {
                        expected: logical_pos,
                        actual: next_pos,
                    });
                }
            }
        }
        let caller_pos = usize::try_from(pos).map_err(|_| CacheError::CapacityOverflow)?;
        if caller_pos != logical_pos {
            return Err(Glm5RunnerError::MtpPositionMismatch {
                expected: logical_pos,
                actual: caller_pos,
            });
        }
        Ok((raw_cells, logical_pos))
    }

    fn validate_nextn_weights(
        config: &Glm5Config,
        nw: &Glm5NextnWeights<'_>,
    ) -> Result<(), Glm5RunnerError> {
        let hidden = config.hidden();
        for (what, slice) in [
            ("nextn.enorm.weight", nw.enorm),
            ("nextn.hnorm.weight", nw.hnorm),
            ("blk.nextn.attn_norm.weight", nw.attn_norm),
            ("blk.nextn.ffn_norm.weight", nw.ffn_norm),
            ("nextn.shared_head_norm.weight", nw.shared_head_norm),
        ] {
            if slice.len() != hidden {
                return Err(Glm5Error::Length {
                    what,
                    expected: hidden,
                    actual: slice.len(),
                }
                .into());
            }
        }
        nw.eh_proj.check_shape(hidden, 2 * hidden)?;
        Ok(())
    }

    /// Evaluates one cell (`cell = mtp_mla.seq_len()`) of the NextN (`graph_mtp`) block with
    /// `(token_id, h_prev)`:
    /// 1. `e_norm = rms_norm(embed_mtp(token_id)) * enorm`
    /// 2. `h_norm = rms_norm(h_prev) * hnorm`
    /// 3. `inp_sa = eh_proj @ concat(e_norm, h_norm)`
    /// 4. `attn_in = rms_norm(inp_sa) * attn_norm` -> MLA latent + k-pool indexer push
    /// 5. When `compute_output` is `true`: sparse indexer top-512 + `n == 1` MLA attend + `v_b`/out
    ///    -> plain residual `ffn_inp = attn_out + inp_sa` -> `rms_norm(ffn_inp) * ffn_norm` ->
    ///    MoE + shared expert -> plain residual `post_ffn = ffn_out + ffn_inp` ->
    ///    `h_nextn = rms_norm(post_ffn) * shared_head_norm`.
    fn step_nextn_cell<W: Glm5WeightProvider + ?Sized>(
        config: &Glm5Config,
        cache: &mut Glm5Cache,
        scratch: &mut Glm5Scratch,
        weights: &mut W,
        token_id: u32,
        use_staged_h: bool,
        compute_output: bool,
    ) -> Result<(), Glm5RunnerError> {
        let hidden = config.hidden();
        let spec = config.spec();
        let mla_spec = config.mla();
        let idx_spec = config.indexer();
        let d_idx = idx_spec.head_dim();
        let q_row = mla_spec.heads() * mla_spec.latent();
        let num_threads = weights.threads();

        weights.embed_mtp_token(token_id, &mut scratch.embed_row[..hidden])?;
        let (nw, ops) = weights.nextn_layer_and_ops()?;
        Self::validate_nextn_weights(config, &nw)?;

        let (e_norm, h_norm) = scratch.mtp_eh_concat[..2 * hidden].split_at_mut(hidden);
        rms_norm(&scratch.embed_row[..hidden], spec.rms_eps(), e_norm)?;
        for (v, &w) in e_norm.iter_mut().zip(nw.enorm) {
            *v *= w;
        }
        let h_input = if use_staged_h {
            &scratch.mtp_h_nextn[..hidden]
        } else {
            &scratch.mtp_zero_h[..hidden]
        };
        rms_norm(h_input, spec.rms_eps(), h_norm)?;
        for (v, &w) in h_norm.iter_mut().zip(nw.hnorm) {
            *v *= w;
        }

        ops.dot_mat_vec(
            nw.eh_proj,
            &scratch.mtp_eh_concat[..2 * hidden],
            &mut scratch.xq,
            &mut scratch.mtp_inp_sa[..hidden],
        )?;

        // Store `mtp_attn_norm` in `normed_cols[hidden..2 * hidden]` (capacity >= 32 * hidden) so
        // `normed_cols[0..hidden]` remains free for `mtp_ffn_norm` and both remain inspectable via
        // `last_mtp_stages()`.
        let attn_in = &mut scratch.normed_cols[hidden..2 * hidden];
        rms_norm(&scratch.mtp_inp_sa[..hidden], spec.rms_eps(), attn_in)?;
        for (v, &w) in attn_in.iter_mut().zip(nw.attn_norm) {
            *v *= w;
        }

        let (Some(mtp_mla), Some(mtp_idx), Some(mtp_hist)) = (
            cache.mtp_mla.as_mut(),
            cache.mtp_indexer.as_mut(),
            cache.mtp_indexer_history.as_mut(),
        ) else {
            return Err(Glm5RunnerError::MtpNotConfigured);
        };
        let cell = mtp_mla.seq_len();
        let q_col = &mut scratch.mla_queries[..q_row];
        mla_spec.project_into_with_ops::<_, Glm5RunnerError, _>(
            &nw.mla,
            attn_in,
            &mut scratch.xq,
            &mut scratch.mla_proj,
            &mut scratch.q_resid,
            q_col,
            &mut scratch.mla_latent,
            |m, xin, xq, dst| ops.dot_mat_vec(m, xin, xq, dst),
        )?;
        mtp_mla.push_latent(&scratch.mla_latent)?;

        idx_spec.project_into_with_ops::<_, Glm5RunnerError, _>(
            &nw.indexer,
            attn_in,
            &scratch.q_resid,
            &mut scratch.xq,
            &mut scratch.idx.raw_key,
            &mut scratch.idx.q,
            &mut scratch.idx.key,
            &mut scratch.idx.gate,
            &mut scratch.idx.weights,
            |m, xin, xq, dst| ops.dot_mat_vec(m, xin, xq, dst),
        )?;
        let hist_row = &mut mtp_hist[cell * 2 * d_idx..(cell + 1) * 2 * d_idx];
        for (dst, &v) in hist_row[..d_idx].iter_mut().zip(&scratch.idx.key) {
            *dst = f32_to_f16(v);
        }
        for (dst, &v) in hist_row[d_idx..].iter_mut().zip(&scratch.idx.gate) {
            *dst = f32_to_f16(v);
        }
        mtp_idx.push_with_scratch(
            &idx_spec,
            &nw.indexer,
            &scratch.idx.key,
            &scratch.idx.gate,
            &mut scratch.idx.pool_logits_probs,
            &mut scratch.idx.pooled_tmp,
        )?;

        if !compute_output {
            return Ok(());
        }

        let visible = idx_spec.visible_pools(cell);
        idx_spec.scores_with_scratch(
            mtp_idx,
            cell,
            &scratch.idx.q,
            &scratch.idx.weights,
            &mut scratch.idx.score_key,
            &mut scratch.idx.scores[..visible],
        )?;
        let col_n_kv = mtp_mla.padded_cells();
        let attends_row = &mut scratch.attends[..col_n_kv];
        let cut_tied = idx_spec.select_and_mark(
            mtp_idx,
            cell,
            &scratch.idx.scores[..visible],
            &mut scratch.idx.pool_indices,
            attends_row,
        )?;
        if cut_tied {
            cache.mtp_indexer_cut_ties = cache.mtp_indexer_cut_ties.saturating_add(1);
        }

        let attn_col = &mut scratch.mla_attn[..q_row];
        mla_spec.attend_with_scratch(
            q_col,
            mtp_mla.padded_view(),
            attends_row,
            num_threads,
            &mut scratch.mla_attend,
            attn_col,
        )?;
        let attn_out = &mut scratch.sublayer_cols[..hidden];
        mla_spec.output_with_ops::<_, Glm5RunnerError, _>(
            &nw.mla,
            attn_col,
            &mut scratch.xq,
            &mut scratch.mla_values,
            attn_out,
            |m, xin, xq, dst| ops.dot_mat_vec(m, xin, xq, dst),
        )?;

        for ((dst, &a), &sa) in scratch.mtp_ffn_inp[..hidden]
            .iter_mut()
            .zip(attn_out.iter())
            .zip(scratch.mtp_inp_sa[..hidden].iter())
        {
            *dst = a + sa;
        }

        let ffn_in = &mut scratch.normed_cols[..hidden];
        rms_norm(&scratch.mtp_ffn_inp[..hidden], spec.rms_eps(), ffn_in)?;
        for (v, &w) in ffn_in.iter_mut().zip(nw.ffn_norm) {
            *v *= w;
        }

        let router_tied = nw.moe.forward_with_ops::<_, Glm5RunnerError, _>(
            ffn_in,
            &mut scratch.xq,
            &mut scratch.ffn,
            &mut scratch.collapsed[..hidden],
            |m, xin, xq, dst| ops.dot_mat_vec(m, xin, xq, dst),
        )?;
        if router_tied {
            cache.mtp_router_ties = cache.mtp_router_ties.saturating_add(1);
        }

        for ((dst, &ffn_y), &ffn_x) in scratch.mtp_post_ffn[..hidden]
            .iter_mut()
            .zip(scratch.collapsed[..hidden].iter())
            .zip(scratch.mtp_ffn_inp[..hidden].iter())
        {
            *dst = ffn_y + ffn_x;
        }

        rms_norm(
            &scratch.mtp_post_ffn[..hidden],
            spec.rms_eps(),
            &mut scratch.mtp_h_nextn[..hidden],
        )?;
        for (v, &w) in scratch.mtp_h_nextn[..hidden]
            .iter_mut()
            .zip(nw.shared_head_norm)
        {
            *v *= w;
        }
        Ok(())
    }

    fn execute_mtp_step<W: Glm5WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        source: Glm5MtpHiddenSource,
        token_id: u32,
        pos: u32,
        compute_logits: bool,
    ) -> Result<(), Glm5RunnerError> {
        self.has_last_mtp_stages = false;
        self.stage_digests.clear();
        let (prev_raw_cells, logical_pos) =
            self.validate_mtp_call(weights, source, token_id, pos)?;
        let use_accel = weights.has_accel_state();
        if use_accel != self.accel_state_latched {
            return Err(Glm5RunnerError::AccelStateMismatch);
        }
        let prev_router_ties = self.seq.cache().mtp_router_ties;
        let prev_idx_ties = self.seq.cache().mtp_indexer_cut_ties;
        let hidden = self.config.hidden();

        let step_res = (|| -> Result<(), Glm5RunnerError> {
            let seq = &mut *self.seq;
            if prev_raw_cells == 0 {
                let first_tok = seq
                    .cache()
                    .first_token
                    .ok_or(Glm5RunnerError::MtpHiddenUnavailable)?;
                Self::step_nextn_cell(
                    &self.config,
                    seq.cache_mut(),
                    &mut self.scratch,
                    weights,
                    first_tok,
                    false,
                    false,
                )?;
            }
            {
                let h_prev: &[f32] = match source {
                    Glm5MtpHiddenSource::TrunkCol(col) => {
                        seq.trunk()
                            .col(col)
                            .ok_or(Glm5RunnerError::InvalidTrunkColumn {
                                col,
                                valid_cols: seq.trunk().cols(),
                            })?
                    }
                    Glm5MtpHiddenSource::LastDraftHidden => {
                        if seq.draft().pos().is_none() {
                            return Err(Glm5RunnerError::MtpHiddenUnavailable);
                        }
                        seq.draft().values()
                    }
                };
                self.scratch.mtp_h_nextn[..hidden].copy_from_slice(&h_prev[..hidden]);
            }
            Self::step_nextn_cell(
                &self.config,
                seq.cache_mut(),
                &mut self.scratch,
                weights,
                token_id,
                true,
                compute_logits,
            )?;
            if compute_logits {
                weights.project_mtp_lm_head(
                    &self.scratch.mtp_h_nextn[..hidden],
                    &mut self.scratch.xq,
                    &mut self.scratch.logits,
                )?;
                let draft = seq.draft_mut();
                draft.values_mut()[..hidden].copy_from_slice(&self.scratch.mtp_h_nextn[..hidden]);
                draft.set_valid(logical_pos);
            } else {
                seq.draft_mut().clear();
            }
            Ok(())
        })();

        if let Err(err) = step_res {
            let cache = self.seq.cache_mut();
            cache.mtp_router_ties = prev_router_ties;
            cache.mtp_indexer_cut_ties = prev_idx_ties;
            if cache.rewind_mtp_in_place(prev_raw_cells).is_err() {
                cache.poisoned = true;
            }
            self.seq.draft_mut().clear();
            self.stage_digests.clear();
            return Err(err);
        }

        if compute_logits {
            self.has_last_mtp_stages = true;
            if self.stage_digests_enabled {
                self.stage_digests
                    .push((StageId::MtpLogits, fork_fnv1a64_f32(&self.scratch.logits)));
            }
        }
        Ok(())
    }
}

impl DraftHead for Glm5Runner {
    fn mtp_position(&self) -> Option<usize> {
        self.seq
            .cache()
            .mtp_seq_len()
            .map(|raw| raw.saturating_sub(1))
    }

    fn mtp_selection_ties(&self) -> (u64, u64) {
        Glm5Runner::mtp_selection_ties(self)
    }

    fn forward_mtp_draft_from_trunk_col(
        &mut self,
        weights: &mut Self::Weights,
        draft_token: u32,
        trunk_col: usize,
        pos: u32,
    ) -> Result<&[f32], Self::Error> {
        self.execute_mtp_step(
            weights,
            Glm5MtpHiddenSource::TrunkCol(trunk_col),
            draft_token,
            pos,
            true,
        )?;
        Ok(&self.scratch.logits)
    }

    fn forward_mtp_draft_from_mtp_hidden(
        &mut self,
        weights: &mut Self::Weights,
        draft_token: u32,
        pos: u32,
    ) -> Result<&[f32], Self::Error> {
        self.execute_mtp_step(
            weights,
            Glm5MtpHiddenSource::LastDraftHidden,
            draft_token,
            pos,
            true,
        )?;
        Ok(&self.scratch.logits)
    }

    fn sync_mtp_kv_from_trunk_col(
        &mut self,
        weights: &mut Self::Weights,
        next_token: u32,
        trunk_col: usize,
        pos: u32,
    ) -> Result<(), Self::Error> {
        self.execute_mtp_step(
            weights,
            Glm5MtpHiddenSource::TrunkCol(trunk_col),
            next_token,
            pos,
            false,
        )
    }

    fn rollback_mtp_to(
        &mut self,
        weights: &mut Self::Weights,
        new_seq_len: usize,
    ) -> Result<(), Self::Error> {
        self.has_last_mtp_stages = false;
        self.stage_digests.clear();
        if weights.config() != &self.config {
            return Err(Glm5RunnerError::ConfigMismatch);
        }
        if self.config.spec().nextn_layers() == 0 {
            return Err(Glm5RunnerError::MtpNotConfigured);
        }
        if self.accel_state_latched || weights.has_accel_state() {
            return Err(Glm5RunnerError::AccelRollbackUnsupported);
        }
        if self.seq.cache().is_poisoned() {
            return Err(Glm5RunnerError::CachePoisoned);
        }
        let (Some(mla), Some(idx)) = (
            self.seq.cache().mtp_mla.as_ref(),
            self.seq.cache().mtp_indexer.as_ref(),
        ) else {
            return Err(Glm5RunnerError::MtpNotConfigured);
        };
        let raw_cells = mla.seq_len();
        if raw_cells != idx.tokens() || raw_cells == 1 {
            self.seq.cache_mut().poisoned = true;
            return Err(Glm5RunnerError::CachePoisoned);
        }
        let cur_logical = raw_cells.saturating_sub(1);
        if new_seq_len > cur_logical {
            return Err(CacheError::InvalidRollback {
                target: new_seq_len,
                current: cur_logical,
            }
            .into());
        }
        let target_raw = if new_seq_len == 0 {
            0
        } else {
            new_seq_len
                .checked_add(1)
                .ok_or(CacheError::CapacityOverflow)?
        };
        self.seq.cache_mut().rollback_mtp_to(target_raw)?;
        self.seq.draft_mut().clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_core::ggml_dot::DotWeight;
    use fwe_core::glm5::{Glm5FfnSpec, Glm5Spec};
    use fwe_core::glm5_ffn::{ExpertStack, Glm5Router, RoutedExperts};
    use fwe_core::kda::{GateForm, KDA_CONV_KERNEL, KdaSpec};
    use fwe_core::quant::{Q8_0_BLOCK_BYTES, QK8_0, quantize_q8_0_block};

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn make_q8_matrix(rows: usize, cols: usize, seed: u64) -> Result<Box<[u8]>, QuantError> {
        let blocks_per_row = cols / QK8_0;
        let mut out = vec![0_u8; rows * blocks_per_row * Q8_0_BLOCK_BYTES];
        let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut block = [0.0_f32; QK8_0];
        let scale = 1.0 / (cols as f32).sqrt();
        for b in 0..(rows * blocks_per_row) {
            for val in &mut block {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let unit = ((state >> 40) as f32) / ((1_u32 << 24) as f32) - 0.5;
                *val = unit * scale;
            }
            quantize_q8_0_block(
                &block,
                &mut out[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES],
            )?;
        }
        Ok(out.into_boxed_slice())
    }

    fn make_f32_vec(len: usize, seed: u64, lo: f32, hi: f32) -> Box<[f32]> {
        let mut state = seed ^ 0xd1b5_4a32_d192_ed03;
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let t = ((state >> 40) as f32) / ((1_u32 << 24) as f32);
            v.push(lo + (hi - lo) * t);
        }
        v.into_boxed_slice()
    }

    fn tiny_test_config(
        num_layers: usize,
        dense_lead: usize,
        nextn: usize,
    ) -> Result<Glm5Config, Box<dyn std::error::Error>> {
        let hidden = 64usize;
        let mixers: Vec<Glm5Mixer> = (0..num_layers)
            .map(|il| {
                if il % 4 != 3 {
                    Glm5Mixer::Kda
                } else {
                    Glm5Mixer::Dsa
                }
            })
            .collect();
        let spec = Glm5Spec::new(hidden, mixers, dense_lead, nextn, 1e-6, 1e-6, 20)?;
        let kda = KdaSpec::new(2, 32, GateForm::LowerBoundSigmoid { bound: -5.0 }, 1e-6)?;
        let mla = fwe_core::glm5_mla::MlaSpec::new(2, 32, 64, 32, 32, 1e-6)?;
        let indexer = IndexerSpec::new(4, 32, 4, 16, 1e-5)?;
        let ffn = Glm5FfnSpec::new(
            128,
            4,
            2,
            64,
            64,
            2.5,
            vec![7.0; num_layers + nextn],
            vec![7.0; num_layers + nextn],
        )?;
        Ok(Glm5Config::new(
            spec,
            64,
            512,
            false,
            vec![60, 61],
            kda,
            mla,
            indexer,
            ffn,
        )?)
    }

    struct DenseOverride {
        gate: Box<[u8]>,
        up: Box<[u8]>,
        down: Box<[u8]>,
        inter: usize,
    }

    #[derive(Default)]
    struct TestMatrixOps {
        fail_next: Option<BackendError>,
    }

    impl Glm5MatrixOps for TestMatrixOps {
        fn dot_mat_vec(
            &mut self,
            matrix: DotMatrix<'_>,
            x: &[f32],
            xq_scratch: &mut [u8],
            out: &mut [f32],
        ) -> Result<(), BackendError> {
            if let Some(err) = self.fail_next.clone() {
                return Err(err);
            }
            SequentialMatrixOps.dot_mat_vec(matrix, x, xq_scratch, out)
        }
    }

    struct SyntheticGlm5Weights {
        config: Glm5Config,
        threads: NonZeroUsize,
        ops: TestMatrixOps,
        accel_state: bool,
        fail_on_reset_accel: bool,
        reset_accel_calls: usize,
        fail_on_embed_token: Option<u32>,
        fail_on_lm_head: bool,
        fail_on_layer: Option<usize>,
        override_dense_ffn: Option<DenseOverride>,
        embed: Box<[f32]>,
        output_norm: Box<[f32]>,
        lm_head: Box<[u8]>,
        attn_norm: Box<[f32]>,
        ffn_norm: Box<[f32]>,
        hc_attn_fn: Box<[u8]>,
        hc_attn: McHyperConnection,
        hc_ffn_fn: Box<[u8]>,
        hc_ffn: McHyperConnection,
        // KDA template
        kda_q: Box<[u8]>,
        kda_k: Box<[u8]>,
        kda_v: Box<[u8]>,
        kda_fa: Box<[u8]>,
        kda_fb: Box<[u8]>,
        kda_beta: Box<[u8]>,
        kda_ga: Box<[u8]>,
        kda_gb: Box<[u8]>,
        kda_out: Box<[u8]>,
        kda_conv_q: Box<[f32]>,
        kda_conv_k: Box<[f32]>,
        kda_conv_v: Box<[f32]>,
        kda_dt_bias: Box<[f32]>,
        kda_a: Box<[f32]>,
        kda_norm: Box<[f32]>,
        // DSA template
        mla_qa: Box<[u8]>,
        mla_qb: Box<[u8]>,
        mla_kva: Box<[u8]>,
        mla_kb: Box<[u8]>,
        mla_vb: Box<[u8]>,
        mla_out: Box<[u8]>,
        mla_qa_norm: Box<[f32]>,
        mla_kva_norm: Box<[f32]>,
        idx_qb: Box<[u8]>,
        idx_k: Box<[u8]>,
        idx_gate: Box<[u8]>,
        idx_k_norm: Box<[f32]>,
        idx_k_bias: Box<[f32]>,
        idx_proj: Box<[f32]>,
        idx_ape: Box<[f32]>,
        // Dense FFN template
        dense_gate: Box<[u8]>,
        dense_up: Box<[u8]>,
        dense_down: Box<[u8]>,
        // MoE FFN template
        router_w: Box<[f32]>,
        router_b: Box<[f32]>,
        exp_gate: Box<[u8]>,
        exp_up: Box<[u8]>,
        exp_down: Box<[u8]>,
        sh_gate: Box<[u8]>,
        sh_up: Box<[u8]>,
        sh_down: Box<[u8]>,
        // NextN template
        nextn_enorm: Box<[f32]>,
        nextn_hnorm: Box<[f32]>,
        nextn_eh_proj: Box<[u8]>,
        nextn_shared_head_norm: Box<[f32]>,
    }

    impl SyntheticGlm5Weights {
        fn new(config: Glm5Config) -> Result<Self, Box<dyn std::error::Error>> {
            let h = config.hidden();
            let hc_dim = h * HC_STREAMS;
            let inner = config.kda().inner();
            let kd = config.kda().head_dim();
            let heads = config.kda().heads();
            let mla = config.mla();
            let idx = config.indexer();
            let exps = config.num_experts();

            let hc_scale = make_f32_vec(3, 1, 0.05, 0.15);
            let hc_base = make_f32_vec(HC_MIX, 2, -0.2, 0.2);
            let hc_attn = McHyperConnection::new(config.spec(), &hc_scale, &hc_base)?;
            let hc_ffn = McHyperConnection::new(
                config.spec(),
                &make_f32_vec(3, 3, 0.05, 0.15),
                &make_f32_vec(HC_MIX, 4, -0.2, 0.2),
            )?;

            Ok(Self {
                embed: make_f32_vec(config.vocab_size() * h, 10, -0.5, 0.5),
                output_norm: make_f32_vec(h, 11, 0.8, 1.2),
                lm_head: make_q8_matrix(config.vocab_size(), h, 12)?,
                attn_norm: make_f32_vec(h, 13, 0.8, 1.2),
                ffn_norm: make_f32_vec(h, 14, 0.8, 1.2),
                hc_attn_fn: make_q8_matrix(HC_MIX, hc_dim, 15)?,
                hc_attn,
                hc_ffn_fn: make_q8_matrix(HC_MIX, hc_dim, 16)?,
                hc_ffn,
                kda_q: make_q8_matrix(inner, h, 20)?,
                kda_k: make_q8_matrix(inner, h, 21)?,
                kda_v: make_q8_matrix(inner, h, 22)?,
                kda_fa: make_q8_matrix(kd, h, 23)?,
                kda_fb: make_q8_matrix(inner, kd, 24)?,
                kda_beta: make_q8_matrix(heads, h, 25)?,
                kda_ga: make_q8_matrix(kd, h, 26)?,
                kda_gb: make_q8_matrix(inner, kd, 27)?,
                kda_out: make_q8_matrix(h, inner, 28)?,
                kda_conv_q: make_f32_vec(KDA_CONV_KERNEL * inner, 29, -0.2, 0.2),
                kda_conv_k: make_f32_vec(KDA_CONV_KERNEL * inner, 30, -0.2, 0.2),
                kda_conv_v: make_f32_vec(KDA_CONV_KERNEL * inner, 31, -0.2, 0.2),
                kda_dt_bias: make_f32_vec(inner, 32, -0.1, 0.1),
                kda_a: make_f32_vec(heads, 33, -1.5, -0.3),
                kda_norm: make_f32_vec(kd, 34, 0.8, 1.2),
                mla_qa: make_q8_matrix(mla.q_rank(), h, 40)?,
                mla_qb: make_q8_matrix(mla.heads() * mla.key_dim(), mla.q_rank(), 41)?,
                mla_kva: make_q8_matrix(mla.latent(), h, 42)?,
                mla_kb: make_q8_matrix(mla.heads() * mla.latent(), mla.key_dim(), 43)?,
                mla_vb: make_q8_matrix(mla.heads() * mla.value_dim(), mla.latent(), 44)?,
                mla_out: make_q8_matrix(h, mla.heads() * mla.value_dim(), 45)?,
                mla_qa_norm: make_f32_vec(mla.q_rank(), 46, 0.8, 1.2),
                mla_kva_norm: make_f32_vec(mla.latent(), 47, 0.8, 1.2),
                idx_qb: make_q8_matrix(idx.heads() * idx.head_dim(), mla.q_rank(), 48)?,
                idx_k: make_q8_matrix(idx.head_dim(), h, 49)?,
                idx_gate: make_q8_matrix(idx.head_dim(), h, 50)?,
                idx_k_norm: make_f32_vec(idx.head_dim(), 51, 0.8, 1.2),
                idx_k_bias: make_f32_vec(idx.head_dim(), 52, -0.05, 0.05),
                idx_proj: make_f32_vec(idx.heads() * h, 53, -0.1, 0.1),
                idx_ape: make_f32_vec(idx.pool() * idx.head_dim(), 54, -0.1, 0.1),
                dense_gate: make_q8_matrix(config.dense_ffn(), h, 60)?,
                dense_up: make_q8_matrix(config.dense_ffn(), h, 61)?,
                dense_down: make_q8_matrix(h, config.dense_ffn(), 62)?,
                router_w: make_f32_vec(exps * h, 70, -0.2, 0.2),
                router_b: make_f32_vec(exps, 71, -0.05, 0.05),
                exp_gate: make_q8_matrix(exps * config.expert_ffn(), h, 72)?,
                exp_up: make_q8_matrix(exps * config.expert_ffn(), h, 73)?,
                exp_down: make_q8_matrix(exps * h, config.expert_ffn(), 74)?,
                sh_gate: make_q8_matrix(config.shared_ffn(), h, 75)?,
                sh_up: make_q8_matrix(config.shared_ffn(), h, 76)?,
                sh_down: make_q8_matrix(h, config.shared_ffn(), 77)?,
                nextn_enorm: make_f32_vec(h, 80, 0.8, 1.2),
                nextn_hnorm: make_f32_vec(h, 81, 0.8, 1.2),
                nextn_eh_proj: make_q8_matrix(h, 2 * h, 82)?,
                nextn_shared_head_norm: make_f32_vec(h, 83, 0.8, 1.2),
                config,
                threads: NonZeroUsize::MIN,
                ops: TestMatrixOps::default(),
                accel_state: false,
                fail_on_reset_accel: false,
                reset_accel_calls: 0,
                fail_on_embed_token: None,
                fail_on_lm_head: false,
                fail_on_layer: None,
                override_dense_ffn: None,
            })
        }
    }

    fn q8(bytes: &[u8]) -> DotMatrix<'_> {
        DotMatrix::new(DotWeight::Q8_0, bytes)
    }

    impl Glm5WeightProvider for SyntheticGlm5Weights {
        fn config(&self) -> &Glm5Config {
            &self.config
        }

        fn threads(&self) -> NonZeroUsize {
            self.threads
        }

        fn embed_token(&self, token_id: u32, dst: &mut [f32]) -> Result<(), Glm5RunnerError> {
            if self.fail_on_embed_token == Some(token_id) {
                return Err(Glm5RunnerError::ConfigMismatch);
            }
            let vocab = self.config.vocab_size();
            let row = token_id as usize;
            if row >= vocab {
                return Err(Glm5RunnerError::TokenOutOfVocabulary {
                    token_id,
                    vocab_size: vocab,
                });
            }
            let h = self.config.hidden();
            dst.copy_from_slice(&self.embed[row * h..(row + 1) * h]);
            Ok(())
        }

        fn trunk_layer_and_ops(
            &mut self,
            layer: usize,
        ) -> Result<(Glm5TrunkLayerWeights<'_>, &mut dyn Glm5MatrixOps), Glm5RunnerError> {
            let num_layers = self.config.spec().layers();
            if layer >= num_layers {
                return Err(Glm5RunnerError::LayerOutOfRange { layer, num_layers });
            }
            if self.fail_on_layer == Some(layer) {
                return Err(Glm5RunnerError::LayerKindMismatch { layer });
            }
            let mixer = match self.config.spec().mixers()[layer] {
                Glm5Mixer::Kda => Glm5MixerWeights::Kda(KdaWeights {
                    q: q8(&self.kda_q),
                    k: q8(&self.kda_k),
                    v: q8(&self.kda_v),
                    q_conv: &self.kda_conv_q,
                    k_conv: &self.kda_conv_k,
                    v_conv: &self.kda_conv_v,
                    f_a: q8(&self.kda_fa),
                    f_b: q8(&self.kda_fb),
                    dt_bias: &self.kda_dt_bias,
                    ssm_a: &self.kda_a,
                    beta: q8(&self.kda_beta),
                    g_a: q8(&self.kda_ga),
                    g_b: q8(&self.kda_gb),
                    norm: &self.kda_norm,
                    out: q8(&self.kda_out),
                }),
                Glm5Mixer::Dsa => Glm5MixerWeights::Dsa {
                    mla: MlaWeights {
                        q_a: q8(&self.mla_qa),
                        q_a_norm: &self.mla_qa_norm,
                        q_b: q8(&self.mla_qb),
                        kv_a: q8(&self.mla_kva),
                        kv_a_norm: &self.mla_kva_norm,
                        k_b: q8(&self.mla_kb),
                        v_b: q8(&self.mla_vb),
                        out: q8(&self.mla_out),
                    },
                    indexer: IndexerWeights {
                        q_b: q8(&self.idx_qb),
                        k: q8(&self.idx_k),
                        k_norm: &self.idx_k_norm,
                        k_norm_bias: &self.idx_k_bias,
                        proj: &self.idx_proj,
                        gate: q8(&self.idx_gate),
                        ape: &self.idx_ape,
                    },
                },
            };

            let h = self.config.hidden();
            let clamp_sh = self
                .config
                .swiglu_clamp_shexp(layer)
                .ok_or(Glm5RunnerError::LayerOutOfRange { layer, num_layers })?;
            let ffn = match self.config.spec().ffn(layer) {
                Some(Glm5Ffn::Dense) => {
                    if let Some(ref ov) = self.override_dense_ffn {
                        Glm5FfnWeights::Dense(SwiGlu::new(
                            q8(&ov.gate),
                            q8(&ov.up),
                            q8(&ov.down),
                            h,
                            ov.inter,
                            clamp_sh,
                        )?)
                    } else {
                        Glm5FfnWeights::Dense(SwiGlu::new(
                            q8(&self.dense_gate),
                            q8(&self.dense_up),
                            q8(&self.dense_down),
                            h,
                            self.config.dense_ffn(),
                            clamp_sh,
                        )?)
                    }
                }
                Some(Glm5Ffn::Moe) => {
                    let clamp_exp = self
                        .config
                        .swiglu_clamp_exp(layer)
                        .ok_or(Glm5RunnerError::LayerOutOfRange { layer, num_layers })?;
                    let router = Glm5Router::new(
                        &self.router_w,
                        &self.router_b,
                        h,
                        self.config.experts_per_tok(),
                        self.config.routed_scale(),
                    )?;
                    let exps = self.config.num_experts();
                    let routed = RoutedExperts::new(
                        ExpertStack::new(DotWeight::Q8_0, &self.exp_gate, exps)?,
                        ExpertStack::new(DotWeight::Q8_0, &self.exp_up, exps)?,
                        ExpertStack::new(DotWeight::Q8_0, &self.exp_down, exps)?,
                        h,
                        self.config.expert_ffn(),
                        clamp_exp,
                    )?;
                    let shared = SwiGlu::new(
                        q8(&self.sh_gate),
                        q8(&self.sh_up),
                        q8(&self.sh_down),
                        h,
                        self.config.shared_ffn(),
                        clamp_sh,
                    )?;
                    Glm5FfnWeights::Moe(Glm5Moe::new(router, routed, shared)?)
                }
                None => return Err(Glm5RunnerError::LayerOutOfRange { layer, num_layers }),
            };

            Ok((
                Glm5TrunkLayerWeights {
                    hc_attn_fn: q8(&self.hc_attn_fn),
                    hc_attn: self.hc_attn,
                    attn_norm: &self.attn_norm,
                    mixer,
                    hc_ffn_fn: q8(&self.hc_ffn_fn),
                    hc_ffn: self.hc_ffn,
                    ffn_norm: &self.ffn_norm,
                    ffn,
                },
                &mut self.ops,
            ))
        }

        fn output_norm(&self) -> &[f32] {
            &self.output_norm
        }

        fn nextn_layer_and_ops(
            &mut self,
        ) -> Result<(Glm5NextnWeights<'_>, &mut dyn Glm5MatrixOps), Glm5RunnerError> {
            if self.config.spec().nextn_layers() == 0 {
                return Err(Glm5RunnerError::MtpNotConfigured);
            }
            let il = self.config.spec().layers();
            if self.fail_on_layer == Some(il) {
                return Err(Glm5RunnerError::LayerKindMismatch { layer: il });
            }
            let h = self.config.hidden();
            let exps = self.config.num_experts();
            let clamp_exp = self
                .config
                .swiglu_clamp_exp(il)
                .ok_or(Glm5RunnerError::MtpNotConfigured)?;
            let clamp_sh = self
                .config
                .swiglu_clamp_shexp(il)
                .ok_or(Glm5RunnerError::MtpNotConfigured)?;
            let router = Glm5Router::new(
                &self.router_w,
                &self.router_b,
                h,
                self.config.experts_per_tok(),
                self.config.routed_scale(),
            )?;
            let routed = RoutedExperts::new(
                ExpertStack::new(DotWeight::Q8_0, &self.exp_gate, exps)?,
                ExpertStack::new(DotWeight::Q8_0, &self.exp_up, exps)?,
                ExpertStack::new(DotWeight::Q8_0, &self.exp_down, exps)?,
                h,
                self.config.expert_ffn(),
                clamp_exp,
            )?;
            let shared = SwiGlu::new(
                q8(&self.sh_gate),
                q8(&self.sh_up),
                q8(&self.sh_down),
                h,
                self.config.shared_ffn(),
                clamp_sh,
            )?;
            let moe = Glm5Moe::new(router, routed, shared)?;
            Ok((
                Glm5NextnWeights {
                    enorm: &self.nextn_enorm,
                    hnorm: &self.nextn_hnorm,
                    eh_proj: q8(&self.nextn_eh_proj),
                    attn_norm: &self.attn_norm,
                    mla: MlaWeights {
                        q_a: q8(&self.mla_qa),
                        q_a_norm: &self.mla_qa_norm,
                        q_b: q8(&self.mla_qb),
                        kv_a: q8(&self.mla_kva),
                        kv_a_norm: &self.mla_kva_norm,
                        k_b: q8(&self.mla_kb),
                        v_b: q8(&self.mla_vb),
                        out: q8(&self.mla_out),
                    },
                    indexer: IndexerWeights {
                        q_b: q8(&self.idx_qb),
                        k: q8(&self.idx_k),
                        k_norm: &self.idx_k_norm,
                        k_norm_bias: &self.idx_k_bias,
                        proj: &self.idx_proj,
                        gate: q8(&self.idx_gate),
                        ape: &self.idx_ape,
                    },
                    ffn_norm: &self.ffn_norm,
                    moe,
                    shared_head_norm: &self.nextn_shared_head_norm,
                },
                &mut self.ops,
            ))
        }

        fn project_lm_head(
            &mut self,
            hidden: &[f32],
            xq_scratch: &mut [u8],
            logits_out: &mut [f32],
        ) -> Result<(), Glm5RunnerError> {
            if self.fail_on_lm_head {
                return Err(Glm5RunnerError::ConfigMismatch);
            }
            q8(&self.lm_head).mat_vec_with_scratch(hidden, xq_scratch, logits_out)?;
            Ok(())
        }

        fn has_accel_state(&self) -> bool {
            self.accel_state
        }

        fn reset_accel_state(&mut self) -> Result<(), Glm5RunnerError> {
            self.reset_accel_calls += 1;
            if self.fail_on_reset_accel {
                return Err(Glm5RunnerError::ConfigMismatch);
            }
            Ok(())
        }
    }

    #[test]
    fn glm5_production_cache_and_runner_fit_small_thread_stack() -> TestResult {
        let handle = std::thread::Builder::new()
            .name("glm5-small-stack".to_owned())
            .stack_size(2 * 1024 * 1024)
            .spawn(|| -> Result<(), String> {
                // Full 45+1-layer production shapes (`[64, 128, 128]` KDA recurrent matrices x 34
                // + 11 DSA caches + NextN + `hidden = 4096, vocab = 154_880` runner scratch) must
                // allocate purely on the heap without touching stack.
                let prod_cfg = Glm5Config::glm5_3_flash().map_err(|e| e.to_string())?;
                {
                    let prod_cache = Glm5Cache::new_boxed(prod_cfg.clone(), 64, KvPrecision::F16)
                        .map_err(|e| e.to_string())?;
                    let _prod_snap = prod_cache
                        .allocate_trunk_snapshot()
                        .map_err(|e| e.to_string())?;
                    assert!(prod_cache.allocated_bytes() > 130 * 1024 * 1024);
                }
                {
                    let prod_runner = Glm5Runner::new_boxed(prod_cfg, 64, KvPrecision::F16)
                        .map_err(|e| e.to_string())?;
                    assert!(prod_runner.allocated_bytes() > 140 * 1024 * 1024);
                }

                // Also execute a full 45-layer `Glm5Runner` forward, verify batch, and rollback
                // on the same 2 MiB thread stack.
                let cfg = tiny_test_config(45, 3, 1).map_err(|e| e.to_string())?;
                let mut weights =
                    SyntheticGlm5Weights::new(cfg.clone()).map_err(|e| e.to_string())?;
                let mut runner =
                    Glm5Runner::new_boxed(cfg, 64, KvPrecision::F16).map_err(|e| e.to_string())?;
                let _ = runner
                    .forward_columns(&mut weights, &[1, 2, 3, 4])
                    .map_err(|e| e.to_string())?;
                let mut snap = runner
                    .allocate_trunk_snapshot()
                    .map_err(|e| e.to_string())?;
                runner
                    .forward_verify_batch(&mut weights, &[5, 6, 7], &mut snap)
                    .map_err(|e| e.to_string())?;
                runner
                    .restore_trunk(&mut weights, &snap)
                    .map_err(|e| e.to_string())?;
                assert_eq!(runner.trunk_position(), 5);
                Ok(())
            })?;
        match handle.join() {
            Ok(res) => res.map_err(|e| e.into()),
            Err(_) => Err("2 MiB stack thread panicked".into()),
        }
    }

    #[test]
    fn glm5_seq_state_interleaving_matches_solo_and_enforces_family_and_accel_guards() -> TestResult
    {
        let cfg = tiny_test_config(8, 2, 1)?;
        let mut weights = SyntheticGlm5Weights::new(cfg.clone())?;

        // Solo conversation A (`[1, 3, 5, 7, 9]` then `[11]` then `[13]`).
        let mut solo_a = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let a_p = solo_a
            .forward_columns(&mut weights, &[1, 3, 5, 7, 9])?
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        let a_d1 = solo_a
            .forward_columns(&mut weights, &[11])?
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        let a_d2 = solo_a
            .forward_columns(&mut weights, &[13])?
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();

        // Solo conversation B (`[2, 4, 6, 8]` then `[10]` then `[12]`).
        let mut solo_b = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let b_p = solo_b
            .forward_columns(&mut weights, &[2, 4, 6, 8])?
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        let b_d1 = solo_b
            .forward_columns(&mut weights, &[10])?
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        let b_d2 = solo_b
            .forward_columns(&mut weights, &[12])?
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();

        // Foreign family `SeqState` must be rejected without mutating either state.
        let mut foreign_seq = solo_b.new_sequence()?;

        // Interleave A and B on a single runner by pointer-swapping `SeqState`.
        let mut shared = Glm5Runner::new_boxed(cfg, 64, KvPrecision::F16)?;
        assert_eq!(
            shared.swap_sequence(&mut foreign_seq),
            Err(Glm5RunnerError::SequenceFamilyMismatch)
        );
        let mut parked_b = shared.new_sequence()?;

        let got_ap = shared
            .forward_columns(&mut weights, &[1, 3, 5, 7, 9])?
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        assert_eq!(got_ap, a_p);

        shared.swap_sequence(&mut parked_b)?;
        assert_eq!(shared.trunk_position(), 0);
        let got_bp = shared
            .forward_columns(&mut weights, &[2, 4, 6, 8])?
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        assert_eq!(got_bp, b_p);

        shared.swap_sequence(&mut parked_b)?;
        assert_eq!(shared.trunk_position(), 5);
        let got_ad1 = shared
            .forward_columns(&mut weights, &[11])?
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        assert_eq!(got_ad1, a_d1);

        shared.swap_sequence(&mut parked_b)?;
        assert_eq!(shared.trunk_position(), 4);
        let got_bd1 = shared
            .forward_columns(&mut weights, &[10])?
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        assert_eq!(got_bd1, b_d1);

        shared.swap_sequence(&mut parked_b)?;
        let got_ad2 = shared
            .forward_columns(&mut weights, &[13])?
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        assert_eq!(got_ad2, a_d2);

        shared.swap_sequence(&mut parked_b)?;
        let got_bd2 = shared
            .forward_columns(&mut weights, &[12])?
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        assert_eq!(got_bd2, b_d2);

        // Accelerator-latched runner refuses mid-sequence host->accel transition (`start_pos > 0`),
        // latches on `start_pos == 0`, blocks `capture_prefix_snapshot` and `swap_sequence` while
        // latched, blocks mid-sequence accel->host transition, and unlatches cleanly on `reset()`
        // even while `weights.accel_state` remains `true`.
        weights.accel_state = true;
        assert_eq!(
            shared.forward_columns(&mut weights, &[14]),
            Err(Glm5RunnerError::AccelStateMismatch)
        );
        shared.reset(&mut weights)?;
        let mut empty_seq = shared.new_sequence()?;
        shared.swap_sequence(&mut empty_seq)?;
        let _ = shared.forward_columns(&mut weights, &[14])?;
        assert_eq!(
            shared.capture_prefix_snapshot(),
            Err(Glm5RunnerError::AccelRollbackUnsupported)
        );
        assert_eq!(
            shared.swap_sequence(&mut parked_b),
            Err(Glm5RunnerError::SequenceSwapUnsupportedWithAccelState)
        );
        weights.accel_state = false;
        assert_eq!(
            shared.forward_columns(&mut weights, &[15]),
            Err(Glm5RunnerError::AccelStateMismatch)
        );
        weights.accel_state = true;
        shared.reset(&mut weights)?;
        shared.swap_sequence(&mut parked_b)?;
        // `parked_b` has `seq_len > 0` on host only, so running with `accel_state == true` fails.
        assert_eq!(
            shared.forward_columns(&mut weights, &[15]),
            Err(Glm5RunnerError::AccelStateMismatch)
        );
        Ok(())
    }

    #[test]
    fn glm5_stage_digests_use_fork_basis_without_reallocation_and_clear_on_transitions()
    -> TestResult {
        let cfg = tiny_test_config(4, 1, 1)?;
        let num_layers = cfg.spec().layers();
        let mut weights = SyntheticGlm5Weights::new(cfg.clone())?;
        let mut runner = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let preallocated_cap = runner.stage_digests.capacity();
        assert!(!runner.stage_digests_enabled());

        let _ = runner.forward_columns(&mut weights, &[3])?;
        assert!(runner.stage_digests().is_empty());

        runner.reset(&mut weights)?;
        runner.set_stage_digests_enabled(true);
        let logits = runner.forward_columns(&mut weights, &[3])?.to_vec();
        let stages = runner.stage_digests().to_vec();
        assert_eq!(stages.len(), 2 * num_layers + 3);
        assert_eq!(stages[0].0, StageId::Embed);
        for l in 0..num_layers {
            assert_eq!(
                stages[1 + 2 * l].0,
                StageId::LayerAttn {
                    layer: u16::try_from(l)?
                }
            );
            assert_eq!(
                stages[2 + 2 * l].0,
                StageId::LayerFfn {
                    layer: u16::try_from(l)?
                }
            );
        }
        let col0_hidden = runner
            .trunk_hidden_col(0)
            .ok_or("missing trunk hidden col 0")?;
        assert_eq!(
            stages[2 * num_layers + 1],
            (StageId::FinalNorm, fork_fnv1a64_f32(col0_hidden))
        );
        assert_eq!(
            stages[2 * num_layers + 2],
            (StageId::Logits, fork_fnv1a64_f32(&logits))
        );
        assert_eq!(runner.stage_digests.capacity(), preallocated_cap);

        // Prefill without logits omits FinalNorm + Logits; project_logits records both.
        assert!(
            runner
                .forward_prefill_chunk(&mut weights, &[5, 7], false)?
                .is_none()
        );
        let prefill_stages = runner.stage_digests().to_vec();
        assert_eq!(prefill_stages.len(), 2 * num_layers + 1);
        let col1_logits = runner.project_logits(&mut weights, 1)?.to_vec();
        let proj_stages = runner.stage_digests();
        assert_eq!(proj_stages.len(), 2);
        assert_eq!(proj_stages[0].0, StageId::FinalNorm);
        assert_eq!(
            proj_stages[1],
            (StageId::Logits, fork_fnv1a64_f32(&col1_logits))
        );
        assert_eq!(runner.stage_digests.capacity(), preallocated_cap);

        // `forward_verify_batch` streaming digests match `forward_prefill_chunk(..., false)` bit-for-bit!
        let mut verify_runner = Glm5Runner::new_boxed(cfg, 64, KvPrecision::F16)?;
        verify_runner.set_stage_digests_enabled(true);
        let _ = verify_runner.forward_columns(&mut weights, &[3])?;
        let mut snap = verify_runner.allocate_trunk_snapshot()?;
        verify_runner.forward_verify_batch(&mut weights, &[5, 7], &mut snap)?;
        assert_eq!(verify_runner.stage_digests(), prefill_stages.as_slice());
        assert_eq!(verify_runner.stage_digests.capacity(), preallocated_cap);
        verify_runner.restore_trunk(&mut weights, &snap)?;
        assert!(verify_runner.stage_digests().is_empty());

        // Error and transition paths poison/clear digests cleanly.
        let prefix = runner.capture_prefix_snapshot()?;
        weights.fail_on_lm_head = true;
        assert!(runner.forward_columns(&mut weights, &[9]).is_err());
        assert!(runner.cache().is_poisoned());
        assert!(runner.last_hc_mean().is_none());
        assert!(runner.stage_digests().is_empty());
        weights.fail_on_lm_head = false;
        runner.restore_prefix_snapshot(&mut weights, &prefix)?;
        assert!(!runner.cache().is_poisoned());

        let _ = runner.forward_columns(&mut weights, &[9])?;
        assert!(!runner.stage_digests().is_empty());
        runner.restore_prefix_snapshot(&mut weights, &prefix)?;
        assert!(runner.stage_digests().is_empty());

        let _ = runner.forward_columns(&mut weights, &[9])?;
        assert!(!runner.stage_digests().is_empty());
        weights.fail_on_layer = Some(2);
        assert!(runner.forward_columns(&mut weights, &[10]).is_err());
        assert!(runner.cache().is_poisoned());
        assert!(runner.stage_digests().is_empty());
        weights.fail_on_layer = None;
        runner.reset(&mut weights)?;
        assert!(!runner.cache().is_poisoned());

        let _ = runner.forward_columns(&mut weights, &[4])?;
        assert!(!runner.stage_digests().is_empty());
        let mut seq_b = runner.new_sequence()?;
        runner.swap_sequence(&mut seq_b)?;
        assert!(runner.stage_digests().is_empty());

        let _ = runner.forward_columns(&mut weights, &[4])?;
        assert!(!runner.stage_digests().is_empty());
        runner.set_stage_digests_enabled(false);
        assert!(runner.stage_digests().is_empty());
        Ok(())
    }

    #[test]
    fn glm5_cache_validates_kv_precision_bounds_mtp_rewind_and_poison() -> TestResult {
        let cfg = tiny_test_config(4, 1, 1)?;
        assert_eq!(
            Glm5Cache::new_boxed(cfg.clone(), 32, KvPrecision::F32).err(),
            Some(Glm5RunnerError::UnsupportedKvPrecision {
                got: KvPrecision::F32
            })
        );
        assert_eq!(
            Glm5Cache::new_boxed(cfg.clone(), 32, KvPrecision::Q8_0).err(),
            Some(Glm5RunnerError::UnsupportedKvPrecision {
                got: KvPrecision::Q8_0
            })
        );
        assert_eq!(
            Glm5Cache::new_boxed(cfg.clone(), 0, KvPrecision::F16).err(),
            Some(Glm5RunnerError::Cache(CacheError::ZeroMaxSeqLen))
        );
        assert_eq!(
            MlaLatentBuffer::new(512, usize::MAX / 1024).err(),
            Some(Glm5RunnerError::Cache(CacheError::CapacityOverflow))
        );
        assert_eq!(
            Glm5Cache::new_boxed(cfg.clone(), cfg.context_length() + 1, KvPrecision::F16).err(),
            Some(Glm5RunnerError::Cache(CacheError::ExceedsModelContext {
                requested: cfg.context_length() + 1,
                max_position_embeddings: cfg.context_length(),
            }))
        );

        // Exercise MTP MLA + indexer + history rewind across pool boundaries (7 -> 5 -> 2 -> 0).
        let mut cache = Glm5Cache::new_boxed(cfg.clone(), 32, KvPrecision::F16)?;
        let weights = SyntheticGlm5Weights::new(cfg.clone())?;
        let idx_spec = cfg.indexer();
        let d = idx_spec.head_dim();
        let latent = cfg.mla().latent();
        let idx_w = IndexerWeights {
            q_b: q8(&weights.idx_qb),
            k: q8(&weights.idx_k),
            k_norm: &weights.idx_k_norm,
            k_norm_bias: &weights.idx_k_bias,
            proj: &weights.idx_proj,
            gate: q8(&weights.idx_gate),
            ape: &weights.idx_ape,
        };
        let mut probs_scratch = vec![0.0_f32; 2 * idx_spec.pool()];
        let mut pooled_tmp = vec![0.0_f32; d];
        for t in 0..7usize {
            let lat = vec![0.05 * (t as f32 + 1.0); latent];
            let key = vec![0.1 * (t as f32 + 1.0); d];
            let gate = vec![0.02 * (t as f32); d];
            let mla = cache.mtp_mla.as_mut().ok_or("missing mtp_mla")?;
            let idx = cache.mtp_indexer.as_mut().ok_or("missing mtp_indexer")?;
            let hist = cache
                .mtp_indexer_history
                .as_mut()
                .ok_or("missing mtp_indexer_history")?;
            mla.push_latent(&lat)?;
            // Record F16 key+gate row in `mtp_indexer_history` just as the NextN DraftHead will.
            for (dst, &v) in hist[t * 2 * d..t * 2 * d + d].iter_mut().zip(&key) {
                *dst = fwe_core::quant::f32_to_f16(v);
            }
            for (dst, &v) in hist[t * 2 * d + d..(t + 1) * 2 * d].iter_mut().zip(&gate) {
                *dst = fwe_core::quant::f32_to_f16(v);
            }
            let _ = idx.push_with_scratch(
                &idx_spec,
                &idx_w,
                &key,
                &gate,
                &mut probs_scratch,
                &mut pooled_tmp,
            )?;
        }
        assert_eq!(cache.mtp_seq_len(), Some(7));

        let mut snap_before_rewind = cache.allocate_trunk_snapshot()?;
        cache.capture_trunk_snapshot(&mut snap_before_rewind)?;

        cache.rollback_mtp_to(5)?;
        assert_eq!(cache.mtp_seq_len(), Some(5));
        assert_eq!(
            cache
                .mtp_indexer
                .as_ref()
                .map(|i| (i.pools(), i.open_len())),
            Some((1, 1))
        );
        // `rollback_mtp_to` invalidated snapshots captured before the rewind.
        assert_eq!(
            cache.restore_trunk(&snap_before_rewind),
            Err(Glm5RunnerError::InvalidSnapshot)
        );

        cache.rollback_mtp_to(2)?;
        assert_eq!(cache.mtp_seq_len(), Some(2));
        assert_eq!(
            cache
                .mtp_indexer
                .as_ref()
                .map(|i| (i.pools(), i.open_len())),
            Some((0, 2))
        );
        cache.rollback_mtp_to(0)?;
        assert_eq!(cache.mtp_seq_len(), Some(0));
        Ok(())
    }

    #[test]
    fn glm5_runner_guards_hc_mean_verify_poison_ffn_shape_and_accel_rollback() -> TestResult {
        let cfg = tiny_test_config(4, 1, 1)?;
        let mut weights = SyntheticGlm5Weights::new(cfg.clone())?;
        let mut runner = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;

        // 1. `last_hc_mean` stays per-sequence across `swap_sequence` and restores column 0 after
        //    `forward_verify_batch` + `restore_trunk`.
        let _ = runner.forward_columns(&mut weights, &[1, 2])?;
        let a_hc_mean = runner.last_hc_mean().ok_or("missing A hc_mean")?.to_vec();
        let mut seq_b = runner.new_sequence()?;
        runner.swap_sequence(&mut seq_b)?;
        assert!(runner.last_hc_mean().is_none());
        let _ = runner.forward_columns(&mut weights, &[7, 8, 9])?;
        let b_hc_mean = runner.last_hc_mean().ok_or("missing B hc_mean")?.to_vec();
        assert_ne!(a_hc_mean, b_hc_mean);
        runner.swap_sequence(&mut seq_b)?;
        assert_eq!(runner.last_hc_mean(), Some(a_hc_mean.as_slice()));

        // Capture column 0's solo `hc_mean` at position 2 (`token 3`), then run verify `[3, 4, 5]`
        // and roll back rejected drafts `4, 5`.
        let mut solo_col0 = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let _ = solo_col0.forward_columns(&mut weights, &[1, 2])?;
        let _ = solo_col0.forward_columns(&mut weights, &[3])?;
        let want_col0_hc_mean = solo_col0
            .last_hc_mean()
            .ok_or("missing solo col0 hc_mean")?
            .to_vec();

        let mut snap = runner.allocate_trunk_snapshot()?;
        runner.forward_verify_batch(&mut weights, &[3, 4, 5], &mut snap)?;
        assert_ne!(runner.last_hc_mean(), Some(want_col0_hc_mean.as_slice()));
        runner.restore_trunk(&mut weights, &snap)?;
        assert_eq!(runner.trunk_position(), 3);
        assert_eq!(runner.last_hc_mean(), Some(want_col0_hc_mean.as_slice()));

        // 2. Mid-verify `embed_token` failure on column 1 poisons cache and invalidates `snap`.
        weights.fail_on_embed_token = Some(13);
        assert!(
            runner
                .forward_verify_batch(&mut weights, &[12, 13], &mut snap)
                .is_err()
        );
        assert!(runner.cache().is_poisoned());
        assert!(!snap.is_valid());
        assert!(runner.last_hc_mean().is_none());
        weights.fail_on_embed_token = None;
        runner.reset(&mut weights)?;

        // 3. Oversized dense FFN returned by provider fails cleanly without panicking.
        let h = cfg.hidden();
        let big_inter = cfg.dense_ffn() * 2;
        weights.override_dense_ffn = Some(DenseOverride {
            gate: make_q8_matrix(big_inter, h, 90)?,
            up: make_q8_matrix(big_inter, h, 91)?,
            down: make_q8_matrix(h, big_inter, 92)?,
            inter: big_inter,
        });
        assert!(matches!(
            runner.forward_columns(&mut weights, &[1]),
            Err(Glm5RunnerError::Glm5(Glm5Error::Length { .. }))
        ));
        assert!(runner.cache().is_poisoned());
        weights.override_dense_ffn = None;
        runner.reset(&mut weights)?;

        // 4. Accelerator-latched state blocks `restore_trunk` and non-empty `restore_prefix_snapshot`,
        //    and invalid snapshots are rejected BEFORE calling `reset_accel_state()`.
        let _ = runner.forward_columns(&mut weights, &[1, 2, 3, 4])?;
        let valid_prefix = runner.capture_prefix_snapshot()?;
        let mut corrupted_private = valid_prefix.clone();
        corrupted_private.seq_len = 3;
        let resets_before = weights.reset_accel_calls;
        assert_eq!(
            runner.restore_prefix_snapshot(&mut weights, &corrupted_private),
            Err(Glm5RunnerError::InvalidSnapshot)
        );
        assert_eq!(weights.reset_accel_calls, resets_before);

        // Mismatched mixer schedule with identical KDA/DSA counts is also rejected before reset.
        let mut swapped_mixers = valid_prefix.clone();
        swapped_mixers.mixers = vec![
            Glm5Mixer::Dsa,
            Glm5Mixer::Kda,
            Glm5Mixer::Kda,
            Glm5Mixer::Kda,
        ]
        .into_boxed_slice();
        assert_eq!(
            runner.restore_prefix_snapshot(&mut weights, &swapped_mixers),
            Err(Glm5RunnerError::InvalidSnapshot)
        );
        assert_eq!(weights.reset_accel_calls, resets_before);

        // Non-zero KDA state at `seq_len == 0` (or unwritten leading conv taps at `seq_len < 3`)
        // and non-finite F16 values in DSA snapshot buffers are rejected before reset.
        runner.reset(&mut weights)?;
        let zero_prefix = runner.capture_prefix_snapshot()?;
        let mut dirty_zero = zero_prefix.clone();
        dirty_zero.kda_layers[0].recurrent_state[0] = 0.25;
        assert_eq!(
            Glm5PrefixSnapshot::new(&cfg, 0, dirty_zero.kda_layers, dirty_zero.dsa_layers,),
            Err(Glm5RunnerError::InvalidSnapshot)
        );
        let _ = runner.forward_columns(&mut weights, &[1])?;
        let one_prefix = runner.capture_prefix_snapshot()?;
        let mut dirty_conv = one_prefix.clone();
        // At `seq_len == 1`, taps 0 and 1 of each 3-tap window are unwritten and must be +0.0.
        dirty_conv.kda_layers[0].conv_windows[1] = 0.5;
        assert_eq!(
            Glm5PrefixSnapshot::new(&cfg, 1, dirty_conv.kda_layers, dirty_conv.dsa_layers,),
            Err(Glm5RunnerError::InvalidSnapshot)
        );
        let mut nan_f16_dsa = valid_prefix.clone();
        nan_f16_dsa.dsa_layers[0].latent_rows[0] = 0x7e00;
        assert_eq!(
            Glm5PrefixSnapshot::new(
                &cfg,
                valid_prefix.seq_len(),
                nan_f16_dsa.kda_layers,
                nan_f16_dsa.dsa_layers,
            ),
            Err(Glm5RunnerError::InvalidSnapshot)
        );

        // `forward_verify_batch`, `restore_trunk`, and non-empty `restore_prefix_snapshot` all
        // refuse accelerator-resident state before mutating host caches; failed `reset_accel_state`
        // latches `accel_state_latched` so `swap_sequence` cannot bypass unreset device state.
        runner.cache().capture_trunk_snapshot(&mut snap)?;
        weights.accel_state = true;
        assert_eq!(
            runner.forward_verify_batch(&mut weights, &[5, 6], &mut snap),
            Err(Glm5RunnerError::AccelRollbackUnsupported)
        );
        assert_eq!(
            runner.restore_trunk(&mut weights, &snap),
            Err(Glm5RunnerError::AccelRollbackUnsupported)
        );
        assert_eq!(
            runner.restore_prefix_snapshot(&mut weights, &valid_prefix),
            Err(Glm5RunnerError::AccelRollbackUnsupported)
        );

        let mut fresh_runner = Glm5Runner::new_boxed(cfg, 64, KvPrecision::F16)?;
        let mut other_seq = fresh_runner.new_sequence()?;
        weights.fail_on_reset_accel = true;
        assert!(fresh_runner.reset(&mut weights).is_err());
        assert!(fresh_runner.cache().is_poisoned());
        assert_eq!(
            fresh_runner.swap_sequence(&mut other_seq),
            Err(Glm5RunnerError::SequenceSwapUnsupportedWithAccelState)
        );
        Ok(())
    }

    #[test]
    fn glm5_k_column_prefill_and_partial_verify_replay_match_single_token_past_split_kv_512()
    -> TestResult {
        // Cross `seq_len = 256 -> 257` (`n_kv = 256 -> 512`, activating multi-threaded `split_kv`
        // at 4 threads) and verify both `K = 7` chunked prefill and partial speculative verify
        // replay (`forward_verify_batch` -> `restore_trunk` -> `forward_prefill_chunk(replay)`)
        // remain bit-for-bit identical to 1-token-at-a-time decode.
        let cfg = tiny_test_config(4, 1, 1)?;
        let mut weights = SyntheticGlm5Weights::new(cfg.clone())?;
        weights.threads = NonZeroUsize::new(4).ok_or("nonzero")?;

        let prefix_250: Vec<u32> = (0..250_u32)
            .map(|i| (i * 7 + 3) % (cfg.vocab_size() as u32))
            .collect();
        let crossing_21: Vec<u32> = (250..271_u32)
            .map(|i| (i * 11 + 5) % (cfg.vocab_size() as u32))
            .collect();

        let mut base = Glm5Runner::new_boxed(cfg.clone(), 300, KvPrecision::F16)?;
        // Fast-forward first 250 tokens in one tiled batch (`250 >= 64`), then capture a common
        // starting checkpoint right below the 256->512 KV padding/split boundary.
        let _ = base.forward_prefill_chunk(&mut weights, &prefix_250, false)?;
        let start_snap = base.capture_prefix_snapshot()?;

        // 1. Reference: 1-token-at-a-time across positions `250..271` (`seq_len = 251..=271`).
        let mut single = Glm5Runner::new_boxed(cfg.clone(), 300, KvPrecision::F16)?;
        single.restore_prefix_snapshot(&mut weights, &start_snap)?;
        let mut single_logits = Vec::new();
        for (i, &tok) in crossing_21.iter().enumerate() {
            let out =
                single.forward_prefill_chunk(&mut weights, &[tok], i + 1 == crossing_21.len())?;
            if let Some(l) = out {
                single_logits = l.iter().map(|v| v.to_bits()).collect();
            }
        }
        let single_end_snap = single.capture_prefix_snapshot()?;

        // 2. `K = 7` multi-column prefill across `250..271` (`250..257` crosses `n_kv = 256 -> 512`
        //    mid-chunk!).
        let mut chunked = Glm5Runner::new_boxed(cfg.clone(), 300, KvPrecision::F16)?;
        chunked.restore_prefix_snapshot(&mut weights, &start_snap)?;
        let chunks: Vec<&[u32]> = crossing_21.chunks(7).collect();
        let mut chunked_logits = Vec::new();
        for (ci, chunk) in chunks.iter().enumerate() {
            let out = chunked.forward_prefill_chunk(&mut weights, chunk, ci + 1 == chunks.len())?;
            if let Some(l) = out {
                chunked_logits = l.iter().map(|v| v.to_bits()).collect();
            }
        }
        assert_eq!(chunked_logits, single_logits);
        assert_eq!(chunked.capture_prefix_snapshot()?, single_end_snap);

        // 3. Partial speculative verify replay at `seq_len > 256` (`n_kv = 512`, `threads = 4`):
        //    advance to `267` (`crossing_21[..17]`), run `forward_verify_batch` on
        //    `[tok_17, tok_18, tok_19, bad_draft]`, reject `bad_draft`, `restore_trunk` to post-`tok_17`,
        //    replay `[tok_18, tok_19]` via `forward_prefill_chunk(..., false)`, and decode `tok_20`.
        let mut spec_runner = Glm5Runner::new_boxed(cfg, 300, KvPrecision::F16)?;
        spec_runner.restore_prefix_snapshot(&mut weights, &start_snap)?;
        let _ = spec_runner.forward_prefill_chunk(&mut weights, &crossing_21[..17], false)?;
        let mut verify_snap = spec_runner.allocate_trunk_snapshot()?;
        let verify_batch = [
            crossing_21[17],
            crossing_21[18],
            crossing_21[19],
            (crossing_21[20] + 1) % (weights.config().vocab_size() as u32),
        ];
        spec_runner.forward_verify_batch(&mut weights, &verify_batch, &mut verify_snap)?;
        spec_runner.restore_trunk(&mut weights, &verify_snap)?;
        let _ = spec_runner.forward_prefill_chunk(&mut weights, &crossing_21[18..20], false)?;
        let spec_logits: Vec<u32> = spec_runner
            .forward_columns(&mut weights, &[crossing_21[20]])?
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(spec_logits, single_logits);
        assert_eq!(spec_runner.capture_prefix_snapshot()?, single_end_snap);
        Ok(())
    }

    #[test]
    fn glm5_backend_error_propagates_and_tie_counters_survive_verify_rollback_swap_and_reset()
    -> TestResult {
        // 4 layers (3 KDA + 1 DSA), `dense_lead = 0` so all 4 layers are MoE (`num_experts = 4`,
        // `experts_per_tok = 2`). Zeroing `router_w`/`router_b` forces a deterministic router tie
        // on every MoE layer (`4` per token), and zeroing `idx_qb` forces an indexer cut tie on
        // the DSA layer whenever `seq_len > top_k` (`seq_len > 16`).
        let cfg = tiny_test_config(4, 0, 0)?;
        let mut weights = SyntheticGlm5Weights::new(cfg.clone())?;
        weights.router_w.fill(0.0);
        weights.router_b.fill(0.0);
        weights.idx_qb.fill(0);

        // 1. Worker/backend failure from `Glm5MatrixOps::dot_mat_vec` surfaces directly as
        // `Glm5RunnerError::Backend` without fabricating a `QuantError`, and poisons the sequence.
        let mut err_runner = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        weights.ops.fail_next = Some(BackendError::HardwareUnavailable(
            "CPU worker thread panicked",
        ));
        let err = err_runner.forward_columns(&mut weights, &[3]);
        assert_eq!(
            err,
            Err(Glm5RunnerError::Backend(Box::new(
                BackendError::HardwareUnavailable("CPU worker thread panicked")
            )))
        );
        assert!(err_runner.cache().is_poisoned());
        weights.ops.fail_next = None;

        // 2. Compare 1-token-at-a-time tie counts across 24 tokens (`seq_len = 1..=24`, so steps
        // `20..=24` have `>= 5` visible 4-token pools `> top_k / pool = 4` with non-zero
        // `indexer_cut_ties`) against speculative `forward_verify_batch` + `restore_trunk` +
        // partial `forward_prefill_chunk` replay.
        let tokens: Vec<u32> = (0..24_u32).map(|i| (i * 5 + 1) % 64).collect();
        let mut ref_runner = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        for &tok in &tokens {
            let _ = ref_runner.forward_columns(&mut weights, &[tok])?;
        }
        let expected_ties = ref_runner.selection_ties();
        assert_eq!(expected_ties, (24 * 4, 5));

        let mut spec_runner = Glm5Runner::new_boxed(cfg, 64, KvPrecision::F16)?;
        let _ = spec_runner.forward_prefill_chunk(&mut weights, &tokens[..19], false)?;
        assert_eq!(spec_runner.selection_ties(), (19 * 4, 0));

        // Verify batch `[tok19, tok20, tok21, bad_draft_a, bad_draft_b]` advances ties through all
        // 5 columns (`seq_len = 20..=24`), then `restore_trunk` rewinds cleanly to post-`tok19`
        // (`seq_len = 20`, ties `(20 * 4, 1)`), and replaying `[tok20, tok21]` + decoding
        // `[tok22, tok23]` lands on the exact non-speculative tie counts without double-counting.
        let mut verify_snap = spec_runner.allocate_trunk_snapshot()?;
        let verify_batch = [tokens[19], tokens[20], tokens[21], 62, 63];
        spec_runner.forward_verify_batch(&mut weights, &verify_batch, &mut verify_snap)?;
        assert_eq!(spec_runner.selection_ties(), (24 * 4, 5));

        spec_runner.restore_trunk(&mut weights, &verify_snap)?;
        assert_eq!(spec_runner.trunk_position(), 20);
        assert_eq!(spec_runner.selection_ties(), (20 * 4, 1));

        let _ = spec_runner.forward_prefill_chunk(&mut weights, &tokens[20..22], false)?;
        let _ = spec_runner.forward_columns(&mut weights, &[tokens[22]])?;
        let _ = spec_runner.forward_columns(&mut weights, &[tokens[23]])?;
        assert_eq!(spec_runner.trunk_position(), 24);
        assert_eq!(spec_runner.selection_ties(), expected_ties);

        // 3. `swap_sequence` swaps per-conversation tie counters, and `reset` clears them to zero.
        let mut fresh_seq = spec_runner.new_sequence()?;
        spec_runner.swap_sequence(&mut fresh_seq)?;
        assert_eq!(spec_runner.selection_ties(), (0, 0));
        spec_runner.swap_sequence(&mut fresh_seq)?;
        assert_eq!(spec_runner.selection_ties(), expected_ties);

        spec_runner.reset(&mut weights)?;
        assert_eq!(spec_runner.selection_ties(), (0, 0));
        Ok(())
    }

    #[test]
    fn glm5_draft_head_seeds_pos0_chains_rewinds_and_preserves_transactional_invariants()
    -> TestResult {
        // 1. Trunk-only configuration (`nextn == 0`) rejects all `DraftHead` calls cleanly.
        let cfg_no_mtp = tiny_test_config(4, 1, 0)?;
        let mut w_no_mtp = SyntheticGlm5Weights::new(cfg_no_mtp.clone())?;
        let mut r_no_mtp = Glm5Runner::new_boxed(cfg_no_mtp, 16, KvPrecision::F16)?;
        assert_eq!(r_no_mtp.mtp_position(), None);
        let _ = r_no_mtp.forward_columns(&mut w_no_mtp, &[3, 4])?;
        assert_eq!(
            r_no_mtp.sync_mtp_kv_from_trunk_col(&mut w_no_mtp, 4, 0, 0),
            Err(Glm5RunnerError::MtpNotConfigured)
        );
        assert_eq!(
            r_no_mtp.forward_mtp_draft_from_trunk_col(&mut w_no_mtp, 5, 1, 1),
            Err(Glm5RunnerError::MtpNotConfigured)
        );
        assert_eq!(
            r_no_mtp.forward_mtp_draft_from_mtp_hidden(&mut w_no_mtp, 6, 2),
            Err(Glm5RunnerError::MtpNotConfigured)
        );
        assert_eq!(
            r_no_mtp.rollback_mtp_to(&mut w_no_mtp, 0),
            Err(Glm5RunnerError::MtpNotConfigured)
        );

        // 2. Single-token prompt auto-seeds cell 0 `(prompt[0], h = 0)`, chains across the 4-token
        //    pool boundary (`raw_cells` 0 -> 2 -> 3 -> 4), and rewinds bit-identically to both `1`
        //    and `0`.
        let cfg = tiny_test_config(4, 1, 1)?;
        let mut weights = SyntheticGlm5Weights::new(cfg.clone())?;
        let mut runner = Glm5Runner::new_boxed(cfg.clone(), 8, KvPrecision::F16)?;
        runner.set_stage_digests_enabled(true);
        let stage_cap = runner.stage_digests.capacity();
        assert_eq!(runner.mtp_position(), Some(0));
        assert_eq!(
            runner.forward_mtp_draft_from_mtp_hidden(&mut weights, 2, 0),
            Err(Glm5RunnerError::MtpHiddenUnavailable)
        );

        let _ = runner.forward_columns(&mut weights, &[11])?;
        assert_eq!(runner.mtp_position(), Some(0));
        assert_eq!(runner.cache().mtp_seq_len(), Some(0));

        // Mid-pass failure on `pos == 0` (after cell 0 seeded, during `project_lm_head`) rolls
        // back raw cells from 2 back to 0 without poisoning the cache.
        weights.fail_on_lm_head = true;
        assert_eq!(
            runner.forward_mtp_draft_from_trunk_col(&mut weights, 12, 0, 0),
            Err(Glm5RunnerError::ConfigMismatch)
        );
        weights.fail_on_lm_head = false;
        assert!(!runner.cache().is_poisoned());
        assert_eq!(runner.mtp_position(), Some(0));
        assert_eq!(runner.cache().mtp_seq_len(), Some(0));
        assert!(runner.last_mtp_stages().is_none());
        assert!(runner.stage_digests().is_empty());

        let d0_logits: Vec<u32> = runner
            .forward_mtp_draft_from_trunk_col(&mut weights, 12, 0, 0)?
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(runner.mtp_position(), Some(1));
        assert_eq!(runner.cache().mtp_seq_len(), Some(2));
        assert!(runner.last_mtp_stages().is_some());
        assert_eq!(runner.stage_digests().len(), 1);
        assert_eq!(runner.stage_digests()[0].0, StageId::MtpLogits);
        assert_eq!(runner.stage_digests.capacity(), stage_cap);

        let d1_logits: Vec<u32> = runner
            .forward_mtp_draft_from_mtp_hidden(&mut weights, 13, 1)?
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let _d2_logits: Vec<u32> = runner
            .forward_mtp_draft_from_mtp_hidden(&mut weights, 14, 2)?
            .iter()
            .map(|v| v.to_bits())
            .collect();
        // `raw_cells == 4` closed pool 0 in `mtp_indexer`.
        assert_eq!(runner.mtp_position(), Some(3));
        assert_eq!(runner.cache().mtp_seq_len(), Some(4));

        // Rewind across closed pool boundary `3 -> 1` (`raw_cells 4 -> 2`), commit `[12]` on trunk,
        // and verify next MTP draft at `pos == 1` matches a clean runner that never chained!
        runner.rollback_mtp_to(&mut weights, 1)?;
        assert_eq!(runner.mtp_position(), Some(1));
        assert_eq!(runner.cache().mtp_seq_len(), Some(2));
        assert!(runner.last_mtp_stages().is_none());
        assert!(runner.stage_digests().is_empty());
        assert_eq!(
            runner.forward_mtp_draft_from_mtp_hidden(&mut weights, 13, 1),
            Err(Glm5RunnerError::MtpHiddenUnavailable)
        );

        // Rewind all the way to `0` (`raw_cells -> 0`) and confirm re-seeding `(11, 0)` reproduces
        // `d0_logits` and `d1_logits` bit-for-bit.
        runner.rollback_mtp_to(&mut weights, 0)?;
        assert_eq!(runner.mtp_position(), Some(0));
        assert_eq!(runner.cache().mtp_seq_len(), Some(0));
        let d0_again: Vec<u32> = runner
            .forward_mtp_draft_from_trunk_col(&mut weights, 12, 0, 0)?
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let d1_again: Vec<u32> = runner
            .forward_mtp_draft_from_mtp_hidden(&mut weights, 13, 1)?
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(d0_again, d0_logits);
        assert_eq!(d1_again, d1_logits);

        // 3. Batched 5-token prefill + `sync_mtp_kv_from_trunk_col` equals 1-token-at-a-time trunk
        //    + `sync_mtp_kv_from_trunk_col`, and reaches `mtp_position == max_seq_len == 8`
        //    (`raw_cells == 9`) before rejecting `pos == 8` with `SequenceFull`.
        let prompt8 = [5_u32, 9, 14, 19, 23, 27, 31, 35];
        let mut batched = Glm5Runner::new_boxed(cfg.clone(), 8, KvPrecision::F16)?;
        let _ = batched.forward_prefill_chunk(&mut weights, &prompt8[..5], true)?;
        for c in 0..4usize {
            batched.sync_mtp_kv_from_trunk_col(&mut weights, prompt8[c + 1], c, c as u32)?;
        }
        let batched_d4: Vec<u32> = batched
            .forward_mtp_draft_from_trunk_col(&mut weights, prompt8[5], 4, 4)?
            .iter()
            .map(|v| v.to_bits())
            .collect();

        let mut single = Glm5Runner::new_boxed(cfg.clone(), 8, KvPrecision::F16)?;
        let _ = single.forward_columns(&mut weights, &[prompt8[0]])?;
        for pos in 0..4usize {
            single.sync_mtp_kv_from_trunk_col(&mut weights, prompt8[pos + 1], 0, pos as u32)?;
            let _ = single.forward_columns(&mut weights, &[prompt8[pos + 1]])?;
        }
        let single_d4: Vec<u32> = single
            .forward_mtp_draft_from_trunk_col(&mut weights, prompt8[5], 0, 4)?
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(batched_d4, single_d4);

        // Advance `single` to full 8-token context (`pos = 5, 6, 7`), verifying `pos = 7` succeeds
        // (`mtp_position == 8`, `raw_cells == 9`) and `pos = 8` returns `SequenceFull`.
        let _ = single.forward_columns(&mut weights, &[prompt8[5]])?;
        single.sync_mtp_kv_from_trunk_col(&mut weights, prompt8[6], 0, 5)?;
        let _ = single.forward_columns(&mut weights, &[prompt8[6]])?;
        single.sync_mtp_kv_from_trunk_col(&mut weights, prompt8[7], 0, 6)?;
        let _ = single.forward_columns(&mut weights, &[prompt8[7]])?;
        let _ = single.forward_mtp_draft_from_trunk_col(&mut weights, 40, 0, 7)?;
        assert_eq!(single.mtp_position(), Some(8));
        assert_eq!(single.cache().mtp_seq_len(), Some(9));
        assert_eq!(
            single.forward_mtp_draft_from_mtp_hidden(&mut weights, 41, 8),
            Err(Glm5RunnerError::Cache(CacheError::SequenceFull {
                max_seq_len: 8
            }))
        );

        // 4. Two interleaved conversations swapped mid-MTP-chain via `swap_sequence` preserve
        //    `SeqState::draft` (`h_nextn`), `mtp_mla`, and `mtp_indexer` bit-identically to solo
        //    execution, while clearing runner-local `last_mtp_stages`.
        let mut inter = Glm5Runner::new_boxed(cfg, 8, KvPrecision::F16)?;
        let mut parked_b = inter.new_sequence()?;
        let _ = inter.forward_columns(&mut weights, &[11])?;
        let inter_a_d0: Vec<u32> = inter
            .forward_mtp_draft_from_trunk_col(&mut weights, 12, 0, 0)?
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(inter_a_d0, d0_logits);

        // Swap to conversation B right in the middle of A's chained MTP draft!
        inter.swap_sequence(&mut parked_b)?;
        assert!(inter.last_mtp_stages().is_none());
        let _ = inter.forward_prefill_chunk(&mut weights, &prompt8[..5], true)?;
        for c in 0..4usize {
            inter.sync_mtp_kv_from_trunk_col(&mut weights, prompt8[c + 1], c, c as u32)?;
        }
        let inter_b_d4: Vec<u32> = inter
            .forward_mtp_draft_from_trunk_col(&mut weights, prompt8[5], 4, 4)?
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(inter_b_d4, batched_d4);

        // Swap back to conversation A and continue chaining `d1` from A's saved `DraftHidden`.
        inter.swap_sequence(&mut parked_b)?;
        assert!(inter.last_mtp_stages().is_none());
        let inter_a_d1: Vec<u32> = inter
            .forward_mtp_draft_from_mtp_hidden(&mut weights, 13, 1)?
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(inter_a_d1, d1_logits);
        Ok(())
    }
}
