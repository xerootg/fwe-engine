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
use std::sync::{Arc, Mutex, PoisonError};

use fwe_core::attention::KvPrecision;
use fwe_core::backend::BackendError;
use fwe_core::elastic::{ElasticAllocator, ElasticSlice};
use fwe_core::ggml_dot::{DotMatrix, max_activation_scratch_bytes};
use fwe_core::ggml_ops::{OpError, rms_norm};
use fwe_core::glm5::{
    GLM5_IMAGE_TOKEN_ID, Glm5Config, Glm5Error, Glm5Ffn, Glm5Mixer, HC_MIX, HC_STREAMS,
    HcCoefficients, McHyperConnection,
};
use fwe_core::glm5_ffn::{FfnError, Glm5FfnScratch, Glm5Moe, SwiGlu};
use fwe_core::glm5_indexer::{IndexerError, IndexerSpec, IndexerWeights, KpoolIndexerCache};
use fwe_core::glm5_mla::{
    FA_TILE, MlaAttendScratch, MlaError, MlaProjectScratch, MlaWeights, latent_to_cache,
};
use fwe_core::kda::{KDA_CONV_KERNEL, KdaError, KdaState, KdaWeights};
use fwe_core::quant::QuantError;
use fwe_core::tensor::{MAX_BATCH_COLUMNS, MAX_DECODE_COLUMNS};

use crate::cache::{CacheError, LayerCache, PrefixEpochRuns};
use crate::glm5_ieee_ref::Glm5GpuPrefillPolicy;
use crate::runner::ModelRunner;
use crate::seq_state::{SeqFamily, SeqState};
use crate::stage_digest::{StageDigest, StageId, fork_fnv1a64_f32, fork_fnv1a64_update_f32};
use crate::state_io::{self, HashingReader, HashingWriter, StateIoError};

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

/// Borrowed KDA compact state view passed into [`Glm5GpuTrunk::upload_slot_compact_state`] and
/// [`Glm5GpuTrunk::upload_slot_full_state`].
#[derive(Debug, Clone, Copy)]
pub struct Glm5TrunkKdaCompact<'a> {
    pub conv_windows: &'a [f32],
    pub recurrent_state: &'a [f32],
}

/// Borrowed DSA full state view passed into [`Glm5GpuTrunk::upload_slot_full_state`].
#[derive(Debug, Clone, Copy)]
pub struct Glm5TrunkDsaFullUpload<'a> {
    pub latent_rows: &'a [u16],
    pub open_rows: &'a [u16],
    pub pooled_keys: &'a [u16],
    pub tail_count: usize,
}

/// Multi-slot device-resident GLM-5.3-Flash accelerator hook shared by CUDA and HIP (`IeeeLane32`
/// + `IeeeInt8Tile`).
pub trait Glm5GpuTrunk {
    /// Active prefill tiling policy (`IeeeInt8Tile` vs `IeeeLane32Only`).
    fn prefill_policy(&self) -> Glm5GpuPrefillPolicy;

    /// Ensures the device state arena can hold `slot_id + 1` concurrent conversations.
    fn ensure_slot(&mut self, slot_id: u32) -> Result<(), Glm5RunnerError>;

    /// Zeroes `slot_id`'s KDA (`conv`, `S`) and DSA (`latent`, `open`, `pooled`) device buffers.
    fn reset_slot(&mut self, slot_id: u32) -> Result<(), Glm5RunnerError>;

    /// Runs multi-token prefill on `slot_id` starting at `start_pos` from host-embedded
    /// `embeddings` (`[tokens * hidden]`), writing post-`output_norm` hidden states into
    /// `trunk_out` and the final column's pre-norm `hc_mean` into `last_hc_mean`.
    ///
    /// When `last_logits_out` is `Some`, projects the final column's `lm_head` logits directly on
    /// device under `IeeeLane32Only` and downloads them in the same readback.
    #[allow(clippy::too_many_arguments)]
    fn forward_prefill_slot(
        &mut self,
        slot_id: u32,
        start_pos: usize,
        embeddings: &[f32],
        trunk_out: &mut [f32],
        last_hc_mean: &mut [f32],
        last_logits_out: Option<&mut [f32]>,
        stage_out: Option<&mut Vec<(StageId, u64)>>,
    ) -> Result<(u64, u64), Glm5RunnerError>;

    /// Runs 1-token batched decode across `k = slot_ids.len()` (`1..=8`) distinct `slot_ids` at
    /// `positions[0..k]` AND projects `lm_head` on GPU in ONE batched pass.
    #[allow(clippy::too_many_arguments)]
    fn forward_decode_batch_slots(
        &mut self,
        slot_ids: &[u32],
        positions: &[u32],
        embeddings: &[f32],
        trunk_outs: &mut [f32],
        hc_means: &mut [f32],
        logits_out: &mut [f32],
        ties_out: &mut [(u64, u64)],
        stage_out: Option<&mut Vec<(StageId, u64)>>,
    ) -> Result<(), Glm5RunnerError>;

    /// Projects `[hidden]` post-`output_norm` state on GPU into `[vocab_size]` `logits_out`.
    fn project_lm_head_gpu(
        &mut self,
        hidden: &[f32],
        logits_out: &mut [f32],
    ) -> Result<(), Glm5RunnerError>;

    /// Downloads `slot_id`'s compact checkpointable state (KDA `conv + S` and DSA `open_rows` +
    /// `pooled_keys`), leaving MLA latent rows resident on GPU.
    #[allow(clippy::type_complexity)]
    fn download_slot_compact_state(
        &self,
        slot_id: u32,
        seq_len: usize,
        kda_out: &mut Vec<Glm5KdaPrefixState>,
        dsa_out: &mut Vec<(Box<[u16]>, Box<[u16]>, usize)>,
    ) -> Result<(), Glm5RunnerError>;

    /// Uploads compact checkpoint state (KDA `conv + S` and DSA `open_rows` + `pooled_keys`)
    /// into `slot_id` on GPU.
    fn upload_slot_compact_state(
        &mut self,
        slot_id: u32,
        new_seq_len: usize,
        kda_in: &[Glm5TrunkKdaCompact<'_>],
        dsa_in: &[(&[u16], &[u16], usize)],
    ) -> Result<(), Glm5RunnerError>;

    /// Downloads full slot state (including `[seq_len * latent]` F16 MLA latent rows) for
    /// `write_state` (`StateIo`) and cold-cache prefix snapshots.
    #[allow(clippy::type_complexity)]
    fn download_slot_full_state(
        &self,
        slot_id: u32,
        seq_len: usize,
        kda_out: &mut Vec<Glm5KdaPrefixState>,
        dsa_out: &mut Vec<(Box<[u16]>, Box<[u16]>, Box<[u16]>, usize)>,
    ) -> Result<(), Glm5RunnerError>;

    /// Uploads full slot state (including `[seq_len * latent]` F16 MLA latent rows) into
    /// `slot_id` on GPU.
    fn upload_slot_full_state(
        &mut self,
        slot_id: u32,
        seq_len: usize,
        kda_in: &[Glm5TrunkKdaCompact<'_>],
        dsa_in: &[Glm5TrunkDsaFullUpload<'_>],
    ) -> Result<(), Glm5RunnerError>;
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

    /// Splits `self` into borrowed weights for trunk layer `layer` (`0..config.spec().layers()`)
    /// and a mutable [`Glm5MatrixOps`] handle for zero-lock row-parallel projections.
    fn trunk_layer_and_ops(
        &mut self,
        layer: usize,
    ) -> Result<(Glm5TrunkLayerWeights<'_>, &mut dyn Glm5MatrixOps), Glm5RunnerError>;

    /// Trunk final RMSNorm weight (`output_norm.weight`, `[hidden]`).
    fn output_norm(&self) -> &[f32];

    /// Optional raw `lm_head` matrix view used by the pure-Rust `IeeeLane32` reference oracle.
    fn lm_head_matrix(&self) -> Option<DotMatrix<'_>> {
        None
    }

    /// Optional multi-slot GPU trunk executor (`CUDA` or `HIP` `IeeeLane32` + `IeeeInt8Tile`).
    fn gpu_trunk(&self) -> Option<&dyn Glm5GpuTrunk> {
        None
    }

    /// Mutable handle to the optional multi-slot GPU trunk executor.
    fn gpu_trunk_mut(&mut self) -> Option<&mut dyn Glm5GpuTrunk> {
        None
    }

    /// Caching hint delivered after trunk layer `layer`'s weights were last read in a trunk
    /// pass: a streaming provider may advise the OS that the layer's mapped weight pages are no
    /// longer hot. A single-column step and a multi-column prefill chunk are one pass; speculative
    /// verify runs one pass per column, so the hint arrives several times per step for the same
    /// layer. It is purely advisory and idempotent — every later read observes identical bytes —
    /// so generation results are unaffected whether this is implemented or not; the default does
    /// nothing.
    fn release_layer_weights(&mut self, layer: usize) -> Result<(), Glm5RunnerError> {
        let _ = layer;
        Ok(())
    }

    /// Projects `[hidden]` post-`output_norm` hidden state into `[vocab_size]` `logits_out`.
    fn project_lm_head(
        &mut self,
        hidden: &[f32],
        xq_scratch: &mut [u8],
        logits_out: &mut [f32],
    ) -> Result<(), Glm5RunnerError>;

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
    UnsupportedKvPrecision {
        got: KvPrecision,
    },
    EmptyTokenBatch,
    BatchTooLarge {
        got: usize,
        max: usize,
    },
    DecodeBatchSequenceMismatch {
        seqs: usize,
        tokens: usize,
    },
    VerifyBatchOutOfRange {
        got: usize,
        max: usize,
    },
    TokenOutOfVocabulary {
        token_id: u32,
        vocab_size: usize,
    },
    LayerOutOfRange {
        layer: usize,
        num_layers: usize,
    },
    LayerKindMismatch {
        layer: usize,
    },
    InvalidTrunkColumn {
        col: usize,
        valid_cols: usize,
    },
    SequenceFamilyMismatch,
    SequenceSwapUnsupportedWithAccelState,
    AccelRollbackUnsupported,
    AccelStateMismatch,
    ConfigMismatch,
    CachePoisoned,
    InvalidSnapshot,
    MtpNotConfigured,
    /// A sequence checkpoint's position no longer carries the write epoch it was captured
    /// with (the cache was reset, or the position was overwritten and rewound since).
    CheckpointStale,
    /// A sequence checkpoint cannot be captured: the runner or the weights hold
    /// single-conversation state on an accelerator.
    CheckpointUnsupported,
    /// A sequence checkpoint needs a captured sequence length of at least one token.
    CheckpointEmpty,
    /// A streamed sequence state or checkpoint failed a header, framing, or geometry check
    /// against this runner's configuration.
    StateFormat(&'static str),
    /// Advising the OS to release a trunk layer's mapped weight pages failed.
    WeightRelease {
        layer: usize,
        reason: String,
    },
    /// The image placeholders seen (`actual_tokens`) do not match the image embedding rows
    /// available (`expected_tokens`).
    ImageTokenCountMismatch {
        expected_tokens: usize,
        actual_tokens: usize,
    },
    /// Image embeddings are not a whole number of `hidden`-wide rows, or their width differs
    /// from the text model's.
    ImageEmbeddingShape {
        hidden: usize,
        len: usize,
    },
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
            Self::DecodeBatchSequenceMismatch { seqs, tokens } => write!(
                f,
                "decode batch sequence count {seqs} does not match token count {tokens}"
            ),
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
            Self::CheckpointStale => {
                f.write_str("sequence checkpoint no longer matches the cache's write epochs")
            }
            Self::CheckpointUnsupported => f.write_str(
                "sequence checkpoints are unavailable while accelerator-resident state holds one conversation",
            ),
            Self::CheckpointEmpty => {
                f.write_str("a sequence checkpoint needs a sequence length of at least 1")
            }
            Self::StateFormat(what) => {
                write!(f, "streamed sequence state rejected: {what}")
            }
            Self::WeightRelease { layer, reason } => {
                write!(f, "releasing trunk layer {layer} weight pages failed: {reason}")
            }
            Self::ImageTokenCountMismatch {
                expected_tokens,
                actual_tokens,
            } => write!(
                f,
                "{actual_tokens} image placeholder tokens for {expected_tokens} image embedding rows"
            ),
            Self::ImageEmbeddingShape { hidden, len } => write!(
                f,
                "image embeddings of {len} values are not whole rows of the model's hidden width {hidden}"
            ),
        }
    }
}

impl std::error::Error for Glm5RunnerError {}

impl From<StateIoError> for Glm5RunnerError {
    fn from(err: StateIoError) -> Self {
        Self::Cache(CacheError::Stream(err.to_string()))
    }
}

impl From<std::io::Error> for Glm5RunnerError {
    fn from(err: std::io::Error) -> Self {
        Self::Cache(CacheError::Stream(err.to_string()))
    }
}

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
///
/// The backing is elastic: an allocator decides whether the whole padded capacity is
/// committed up front (the eager default) or committed per padded window through
/// [`Self::reserve_tokens`]. Uncommitted cells read as zero, which is exactly what the
/// fork-compatible padded view requires.
#[derive(Debug)]
pub struct MlaLatentBuffer {
    latent: usize,
    max_seq_len: usize,
    padded_cap: usize,
    seq_len: usize,
    data: Box<dyn ElasticSlice<u16>>,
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
        Self::with_allocator(latent, max_seq_len, &fwe_core::elastic::EagerHeapAllocator)
    }

    /// Allocates the latent buffer over `allocator`'s backing: the whole padded capacity is
    /// reserved, the allocator decides how much is committed now.
    pub fn with_allocator(
        latent: usize,
        max_seq_len: usize,
        allocator: &dyn ElasticAllocator,
    ) -> Result<Self, Glm5RunnerError> {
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
            data: allocator.alloc_u16(elems, 0).map_err(CacheError::Elastic)?,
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
        self.data.committed_bytes()
    }

    /// Exact per-token F16 byte cost of the latent cache (`2 * latent`; the padding to
    /// [`GLM5_KV_PAD`] is the fork's cell granularity, not extra bytes per token).
    #[must_use]
    pub fn bytes_per_token(&self) -> usize {
        self.latent * 2
    }

    /// Number of cells in the fork's `n_kv` padded attention view for the current `seq_len`.
    #[must_use]
    pub fn padded_cells(&self) -> usize {
        self.seq_len
            .max(1)
            .next_multiple_of(GLM5_KV_PAD)
            .min(self.padded_cap)
    }

    /// Commits the fork-compatible padded extent for `target_tokens` tokens: zero tokens
    /// commit nothing, any positive count commits at least one [`GLM5_KV_PAD`] window
    /// (clamped to `max_seq_len` and the padded capacity), so `attend` can read the whole
    /// padded view.
    pub fn reserve_tokens(&mut self, target_tokens: usize) -> Result<(), CacheError> {
        let cells = if target_tokens == 0 {
            0
        } else {
            target_tokens
                .min(self.max_seq_len)
                .max(1)
                .next_multiple_of(GLM5_KV_PAD)
                .min(self.padded_cap)
        };
        self.data
            .commit_to(cells.saturating_mul(self.latent))
            .map_err(CacheError::Elastic)
    }

    /// Releases backing past `keep_tokens`' padded extent, never discarding the active
    /// resident rows.
    pub fn shrink_tokens(&mut self, keep_tokens: usize) -> Result<(), CacheError> {
        let cells = if keep_tokens == 0 && self.seq_len == 0 {
            0
        } else {
            keep_tokens
                .max(self.seq_len)
                .min(self.max_seq_len)
                .max(1)
                .next_multiple_of(GLM5_KV_PAD)
                .min(self.padded_cap)
        };
        self.data
            .shrink_to(cells.saturating_mul(self.latent))
            .map_err(CacheError::Elastic)
    }

    /// Active `[seq_len * latent]` F16 latent rows.
    #[must_use]
    pub fn active_rows(&self) -> &[u16] {
        &self.data.as_slice()[..self.seq_len * self.latent]
    }

    /// Fork-compatible `[padded_cells() * latent]` F16 view (unused trailing cells are `0`).
    #[must_use]
    pub fn padded_view(&self) -> &[u16] {
        &self.data.as_slice()[..self.padded_cells() * self.latent]
    }

    /// Converts and appends one `[latent]` `f32` row as F16.
    pub fn push_latent(&mut self, latent_row: &[f32]) -> Result<(), Glm5RunnerError> {
        if self.seq_len >= self.max_seq_len {
            return Err(CacheError::SequenceFull {
                max_seq_len: self.max_seq_len,
            }
            .into());
        }
        // Auto-commit: the padded window the row lands in exists before the write.
        self.reserve_tokens(self.seq_len + 1)
            .map_err(Glm5RunnerError::Cache)?;
        let start = self.seq_len * self.latent;
        let data = self.data.as_mut_slice();
        latent_to_cache(latent_row, &mut data[start..start + self.latent])?;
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
            let data = self.data.as_mut_slice();
            data[new_seq_len * self.latent..self.seq_len * self.latent].fill(0);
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
        // Auto-commit: the restored window's backing exists before the copy.
        self.reserve_tokens(new_seq_len)
            .map_err(Glm5RunnerError::Cache)?;
        let data = self.data.as_mut_slice();
        data[..needed].copy_from_slice(rows);
        if new_seq_len < self.seq_len {
            data[needed..self.seq_len * self.latent].fill(0);
        }
        self.seq_len = new_seq_len;
        Ok(())
    }

    /// Resets `seq_len` to zero and zeroes previously written rows.
    pub fn reset(&mut self) {
        self.data.as_mut_slice()[..self.seq_len * self.latent].fill(0);
        self.seq_len = 0;
    }
}

/// Per-layer state slot in [`Glm5Cache`].
#[derive(Debug)]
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
    mtp_seq_len: Option<usize>,
    router_ties: u64,
    indexer_cut_ties: u64,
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

/// One DSA indexer's streamed open-pool key/gate rows, closed-pool keys, and open-pool tail count.
#[derive(Debug)]
struct DsaIndexerTail {
    open_rows: Box<[u16]>,
    pooled_keys: Box<[u16]>,
    tail_count: usize,
}

/// One DSA layer's full streamed state at an exact token boundary: MLA latent rows, open-pool
/// key/gate rows, and closed-pool keys.
#[derive(Debug)]
struct Glm5DsaFullState {
    latent_rows: Box<[u16]>,
    open_rows: Box<[u16]>,
    pooled_keys: Box<[u16]>,
}

/// One DSA layer's compact indexer state inside a [`Glm5Checkpoint`], sized to the exact
/// checkpoint boundary (`open_rows` holds `tail_count` rows and `pooled_keys` holds `N / pool`).
#[derive(Debug, Clone)]
pub(crate) struct DsaCheckpointIndexer {
    open_rows: Box<[u16]>,
    pooled_keys: Box<[u16]>,
    tail_count: usize,
}

/// The copied post-`output_norm` hidden and `hc_mean` pair of position `N - 1`.
#[derive(Debug)]
pub(crate) struct SavedGlm5Hidden {
    pub(crate) hidden: Box<[f32]>,
    pub(crate) hc_mean: Box<[f32]>,
}

/// The copied state of a [`Glm5Checkpoint`], restored into a [`Glm5Cache`] as one unit.
struct Glm5CheckpointState<'a> {
    n: usize,
    kda_layers: &'a [KdaSavedState],
    dsa_layers: &'a [DsaCheckpointIndexer],
    mtp_seq_len: Option<usize>,
    trunk_stamp: (u64, u64),
    mtp_stamp: Option<(u64, u64)>,
    router_ties: u64,
    indexer_cut_ties: u64,
    hc_mean: Option<&'a [f32]>,
}

/// Immutable copied state arrays of a [`Glm5Checkpoint`], shared behind an [`Arc`](std::sync::Arc)
/// so rebinding a checkpoint onto another slot's cache clones the `Arc` rather than copying the
/// KDA or DSA indexer arrays.
#[derive(Debug)]
struct Glm5CheckpointData {
    seq_len: usize,
    mtp_seq_len: Option<usize>,
    router_ties: u64,
    indexer_cut_ties: u64,
    kda_layers: Vec<KdaSavedState>,
    dsa_layers: Vec<DsaCheckpointIndexer>,
    saved_hidden: Option<SavedGlm5Hidden>,
}

/// [`ModelRunner::Checkpoint`] of a `Glm5Runner` conversation at one exact sequence length.
///
/// DSA layers' MLA latent rows stay in the slot's [`Glm5Cache`] and are rewound to the
/// checkpoint's boundary on restore; the KDA layers' recurrent state and conv windows and the
/// DSA layers' compact indexer state are copied, together with the cache identity, write-epoch
/// stamps, tie counters, and the optional `(post-norm hidden, hc_mean)` pair of position
/// `N - 1`. The cache identity and write-epoch stamps stay outside the `Arc` because every
/// rebinding gives them fresh values.
#[derive(Clone, Debug)]
pub struct Glm5Checkpoint {
    data: std::sync::Arc<Glm5CheckpointData>,
    cache_id: u64,
    trunk_stamp: (u64, u64),
    mtp_stamp: Option<(u64, u64)>,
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

/// Reclaiming free-list allocator for multi-slot [`Glm5GpuTrunk`] device arena slot IDs.
#[derive(Debug)]
struct GpuSlotPool {
    free: Vec<u32>,
    next: u32,
}

impl GpuSlotPool {
    const fn new() -> Self {
        Self {
            free: Vec::new(),
            next: 0,
        }
    }

    fn alloc(&mut self) -> Result<u32, Glm5RunnerError> {
        if let Some(slot) = self.free.pop() {
            return Ok(slot);
        }
        let slot = self.next;
        self.next = self
            .next
            .checked_add(1)
            .ok_or(CacheError::CapacityOverflow)?;
        Ok(slot)
    }

    fn release(&mut self, slot: u32) {
        self.free.push(slot);
    }
}

/// Heap-boxed per-sequence layer cache stack for GLM-5.3-Flash (`34` KDA + `11` DSA + optional
/// NextN draft DSA).
#[derive(Debug)]
pub struct Glm5Cache {
    cache_id: u64,
    generation: u64,
    gpu_slot_id: u32,
    gpu_authoritative: bool,
    gpu_slot_pool: Option<Arc<Mutex<GpuSlotPool>>>,
    config: Glm5Config,
    max_seq_len: usize,
    seq_len: usize,
    router_ties: u64,
    indexer_cut_ties: u64,
    poisoned: bool,
    last_hc_mean: Box<[f32]>,
    has_last_hc_mean: bool,
    layers: Vec<Glm5LayerSlot>,
    mtp_mla: Option<MlaLatentBuffer>,
    mtp_indexer: Option<Box<KpoolIndexerCache>>,
    /// Full `[max_seq_len][2 * idx_head_dim]` F16 key+gate history for the single NextN MTP
    /// indexer so [`LayerCache::rollback_mtp_to`] can rewind across closed pool boundaries in O(1).
    mtp_indexer_history: Option<Box<dyn ElasticSlice<u16>>>,
    /// Write epochs of the trunk sequence, stamping sequence checkpoints.
    trunk_epochs: PrefixEpochRuns,
    /// Write epochs of the NextN MTP draft cursor.
    mtp_epochs: PrefixEpochRuns,
}

impl Glm5Cache {
    /// Pre-allocates all trunk (and optional NextN) layer states on the heap for up to
    /// `max_seq_len` tokens. Requires `kv_precision == KvPrecision::F16`.
    pub fn new_boxed(
        config: Glm5Config,
        max_seq_len: usize,
        kv_precision: KvPrecision,
    ) -> Result<Box<Self>, Glm5RunnerError> {
        Self::new_boxed_with_allocator(
            config,
            max_seq_len,
            kv_precision,
            &fwe_core::elastic::EagerHeapAllocator,
        )
    }

    /// Pre-allocates all trunk (and optional NextN) layer states over `allocator`'s
    /// backing: the eager allocator commits every layer's whole `max_seq_len` span up
    /// front, elastic allocators start empty and grow through
    /// [`LayerCache::reserve_kv_cells`]. Requires `kv_precision == KvPrecision::F16`.
    pub fn new_boxed_with_allocator(
        config: Glm5Config,
        max_seq_len: usize,
        kv_precision: KvPrecision,
        allocator: &dyn ElasticAllocator,
    ) -> Result<Box<Self>, Glm5RunnerError> {
        Self::new_boxed_inner(config, max_seq_len, kv_precision, allocator, 0, false, None)
    }

    /// Allocates a lightweight GPU-authoritative [`Glm5Cache`] bound to `gpu_slot_id`, avoiding
    /// redundant host MLA/KDA arena allocations when the live state resides in a [`Glm5GpuTrunk`].
    pub fn new_gpu_boxed(
        config: Glm5Config,
        max_seq_len: usize,
        kv_precision: KvPrecision,
        gpu_slot_id: u32,
    ) -> Result<Box<Self>, Glm5RunnerError> {
        Self::new_gpu_boxed_with_pool(config, max_seq_len, kv_precision, gpu_slot_id, None)
    }

    fn new_gpu_boxed_with_pool(
        config: Glm5Config,
        max_seq_len: usize,
        kv_precision: KvPrecision,
        gpu_slot_id: u32,
        gpu_slot_pool: Option<Arc<Mutex<GpuSlotPool>>>,
    ) -> Result<Box<Self>, Glm5RunnerError> {
        Self::new_boxed_inner(
            config,
            max_seq_len,
            kv_precision,
            &fwe_core::elastic::EagerHeapAllocator,
            gpu_slot_id,
            true,
            gpu_slot_pool,
        )
    }

    fn new_boxed_inner(
        config: Glm5Config,
        max_seq_len: usize,
        kv_precision: KvPrecision,
        allocator: &dyn ElasticAllocator,
        gpu_slot_id: u32,
        gpu_authoritative: bool,
        gpu_slot_pool: Option<Arc<Mutex<GpuSlotPool>>>,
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

        let hidden_len = checked_alloc_elems::<f32>(Some(config.hidden()))?;
        let idx_spec = config.indexer();
        let mla_spec = config.mla();
        let kda_spec = config.kda();
        let layers = if gpu_authoritative {
            Vec::new()
        } else {
            let num_layers = checked_alloc_elems::<Glm5LayerSlot>(Some(config.spec().layers()))?;
            let mut layers = Vec::with_capacity(num_layers);
            for &mixer in config.spec().mixers() {
                match mixer {
                    Glm5Mixer::Kda => {
                        layers.push(Glm5LayerSlot::Kda(KdaState::new_boxed(kda_spec)));
                    }
                    Glm5Mixer::Dsa => {
                        let mla = MlaLatentBuffer::with_allocator(
                            mla_spec.latent(),
                            max_seq_len,
                            allocator,
                        )?;
                        let indexer = Box::new(KpoolIndexerCache::with_allocator(
                            &idx_spec,
                            max_seq_len,
                            allocator,
                        )?);
                        layers.push(Glm5LayerSlot::Dsa { mla, indexer });
                    }
                }
            }
            layers
        };

        let (mtp_mla, mtp_indexer, mtp_indexer_history) = if nextn == 1 && !gpu_authoritative {
            let hist_len = checked_alloc_elems::<u16>(
                max_seq_len
                    .checked_mul(2)
                    .and_then(|n| n.checked_mul(idx_spec.head_dim())),
            )?;
            (
                Some(MlaLatentBuffer::with_allocator(
                    mla_spec.latent(),
                    max_seq_len,
                    allocator,
                )?),
                Some(Box::new(KpoolIndexerCache::with_allocator(
                    &idx_spec,
                    max_seq_len,
                    allocator,
                )?)),
                Some(
                    allocator
                        .alloc_u16(hist_len, 0)
                        .map_err(CacheError::Elastic)?,
                ),
            )
        } else {
            (None, None, None)
        };

        let last_hc_mean = vec![0.0_f32; hidden_len].into_boxed_slice();
        Ok(Box::new(Self {
            cache_id: NEXT_GLM5_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            generation: 0,
            gpu_slot_id,
            gpu_authoritative,
            gpu_slot_pool,
            config,
            max_seq_len,
            seq_len: 0,
            router_ties: 0,
            indexer_cut_ties: 0,
            poisoned: false,
            last_hc_mean,
            has_last_hc_mean: false,
            layers,
            mtp_mla,
            mtp_indexer,
            mtp_indexer_history,
            trunk_epochs: PrefixEpochRuns::new(),
            mtp_epochs: PrefixEpochRuns::new(),
        }))
    }

    /// Assigned GPU state arena slot index for multi-slot [`Glm5GpuTrunk`] execution.
    #[must_use]
    pub const fn gpu_slot_id(&self) -> u32 {
        self.gpu_slot_id
    }

    /// True when authoritative live layer state resides in a [`Glm5GpuTrunk`] rather than host
    /// `self.layers`.
    #[must_use]
    pub const fn is_gpu_authoritative(&self) -> bool {
        self.gpu_authoritative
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

    /// Bytes physically backing the KV-carrying layers right now (the fixed KDA
    /// recurrent state is not counted).
    #[must_use]
    pub fn committed_kv_bytes(&self) -> usize {
        let mut total = 0_usize;
        for slot in &self.layers {
            if let Glm5LayerSlot::Dsa { mla, indexer } = slot {
                total = total
                    .saturating_add(mla.allocated_bytes())
                    .saturating_add(indexer.committed_bytes());
            }
        }
        if let Some(mla) = &self.mtp_mla {
            total = total.saturating_add(mla.allocated_bytes());
        }
        if let Some(idx) = &self.mtp_indexer {
            total = total.saturating_add(idx.committed_bytes());
        }
        if let Some(hist) = &self.mtp_indexer_history {
            total = total.saturating_add(hist.committed_bytes());
        }
        total
    }

    /// Captures a self-contained [`Glm5PrefixSnapshot`] at the current token boundary `seq_len`.
    pub fn capture_prefix_snapshot(&self) -> Result<Glm5PrefixSnapshot, Glm5RunnerError> {
        if self.poisoned {
            return Err(Glm5RunnerError::CachePoisoned);
        }
        if self.gpu_authoritative {
            return Err(Glm5RunnerError::AccelRollbackUnsupported);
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
        self.poisoned = true;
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
                hist.as_mut_slice()[..prev_mtp * 2 * d_idx].fill(0);
            }
        }
        self.last_hc_mean.fill(0.0);
        self.has_last_hc_mean = false;
        self.router_ties = 0;
        self.indexer_cut_ties = 0;
        self.seq_len = snapshot.seq_len;
        self.trunk_epochs.reset();
        if snapshot.seq_len > 0 {
            self.trunk_epochs.record_advance(snapshot.seq_len);
        }
        self.mtp_epochs.reset();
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
        let open_slice = &hist.as_slice()[tail_start * 2 * d..new_seq_len * 2 * d];
        idx.rewind_to(&idx_spec, keep_pools, open_slice)?;
        if let Err(err) = mla.rollback_to(new_seq_len) {
            self.poisoned = true;
            return Err(err);
        }
        hist.as_mut_slice()[new_seq_len * 2 * d..prev_len * 2 * d].fill(0);
        self.mtp_epochs.record_rewind(new_seq_len);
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
        let kda_spec = self.config.kda();
        let expected_conv = 3usize
            .checked_mul(KDA_CONV_KERNEL - 1)
            .and_then(|n| n.checked_mul(kda_spec.inner()))
            .unwrap_or(usize::MAX);
        let expected_rec = kda_spec
            .heads()
            .checked_mul(kda_spec.head_dim())
            .and_then(|n| n.checked_mul(kda_spec.head_dim()))
            .unwrap_or(usize::MAX);

        for saved in &snap.kda_layers {
            if saved.conv_windows.len() != expected_conv
                || saved.recurrent_state.len() != expected_rec
            {
                return false;
            }
        }
        for saved in &snap.dsa_layers {
            if saved.open_rows.len() != open_cap || saved.pooled_keys.len() != pooled_cap {
                return false;
            }
        }
        true
    }

    /// The `(reset_epoch, write_epoch)` stamp of trunk position `pos`.
    fn trunk_stamp_at(&self, pos: usize) -> Option<(u64, u64)> {
        self.trunk_epochs.stamp_at(pos)
    }

    /// The `(reset_epoch, write_epoch)` stamp of MTP draft position `pos`.
    fn mtp_stamp_at(&self, pos: usize) -> Option<(u64, u64)> {
        self.mtp_epochs.stamp_at(pos)
    }

    /// Validates and restores a sequence checkpoint: rewinds every DSA layer's MLA latent
    /// cursor to `n` in place, restores every KDA layer and the compact DSA indexer state
    /// from the checkpoint's copies, rewinds the NextN draft cursor, and restores the tie
    /// counters and the post-`hc_mean` hidden state.
    fn restore_checkpoint_state(
        &mut self,
        state: Glm5CheckpointState<'_>,
    ) -> Result<(), Glm5RunnerError> {
        let Glm5CheckpointState {
            n,
            kda_layers,
            dsa_layers,
            mtp_seq_len,
            trunk_stamp,
            mtp_stamp,
            router_ties,
            indexer_cut_ties,
            hc_mean,
        } = state;
        if self.poisoned {
            return Err(Glm5RunnerError::CachePoisoned);
        }
        if !self.trunk_epochs.matches_stamp(n, trunk_stamp) {
            return Err(Glm5RunnerError::CheckpointStale);
        }
        if mtp_seq_len.is_some() != self.mtp_mla.is_some()
            || kda_layers.len() != self.config.kda_layer_count()
            || dsa_layers.len() != self.config.dsa_layer_count()
        {
            return Err(Glm5RunnerError::InvalidSnapshot);
        }
        if let Some(m) = mtp_seq_len {
            let Some(stamp) = mtp_stamp else {
                return Err(Glm5RunnerError::CheckpointStale);
            };
            if !self.mtp_epochs.matches_stamp(m, stamp) {
                return Err(Glm5RunnerError::CheckpointStale);
            }
        }
        if n > self.seq_len {
            return Err(CacheError::InvalidRollback {
                target: n,
                current: self.seq_len,
            }
            .into());
        }
        let idx_spec = self.config.indexer();
        let pool = idx_spec.pool();
        let d_idx = idx_spec.head_dim();
        let expected_tail = n % pool;
        let expected_pools = n / pool;
        let kda_spec = self.config.kda();
        let expected_conv_len = 3usize
            .checked_mul(KDA_CONV_KERNEL - 1)
            .and_then(|n| n.checked_mul(kda_spec.inner()))
            .ok_or(CacheError::CapacityOverflow)?;
        let expected_rec_len = kda_spec
            .heads()
            .checked_mul(kda_spec.head_dim())
            .and_then(|n| n.checked_mul(kda_spec.head_dim()))
            .ok_or(CacheError::CapacityOverflow)?;
        for kda in kda_layers {
            if kda.conv_windows.len() != expected_conv_len
                || kda.recurrent_state.len() != expected_rec_len
            {
                return Err(Glm5RunnerError::InvalidSnapshot);
            }
        }
        for dsa in dsa_layers {
            if dsa.tail_count != expected_tail
                || dsa.open_rows.len() != expected_tail * 2 * d_idx
                || dsa.pooled_keys.len() != expected_pools * d_idx
            {
                return Err(Glm5RunnerError::InvalidSnapshot);
            }
        }
        for slot in &self.layers {
            if let Glm5LayerSlot::Dsa { mla, .. } = slot
                && n > mla.seq_len()
            {
                return Err(CacheError::InvalidRollback {
                    target: n,
                    current: mla.seq_len(),
                }
                .into());
            }
        }

        if let Some(m) = mtp_seq_len {
            let _ = self.rewind_mtp_in_place(m)?;
        }
        self.poisoned = true;
        let mut kda_i = 0usize;
        let mut dsa_i = 0usize;
        for slot in &mut self.layers {
            match slot {
                Glm5LayerSlot::Kda(kda) => {
                    let saved = &kda_layers[kda_i];
                    kda.restore_snapshot(&saved.conv_windows, &saved.recurrent_state)?;
                    kda_i += 1;
                }
                Glm5LayerSlot::Dsa { mla, indexer } => {
                    let saved = &dsa_layers[dsa_i];
                    mla.rollback_to(n)?;
                    indexer.restore_raw(&idx_spec, &saved.open_rows, &saved.pooled_keys)?;
                    dsa_i += 1;
                }
            }
        }
        match hc_mean {
            Some(mean) => {
                self.last_hc_mean.copy_from_slice(mean);
                self.has_last_hc_mean = true;
            }
            None => {
                self.last_hc_mean.fill(0.0);
                self.has_last_hc_mean = false;
            }
        }
        self.seq_len = n;
        self.router_ties = router_ties;
        self.indexer_cut_ties = indexer_cut_ties;
        self.trunk_epochs.record_rewind(n);
        self.generation = self.generation.wrapping_add(1);
        self.poisoned = false;
        Ok(())
    }
}

impl LayerCache for Glm5Cache {
    type Snapshot = Glm5TrunkSnapshot;
    type Error = Glm5RunnerError;

    fn reset(&mut self) {
        self.seq_len = 0;
        self.router_ties = 0;
        self.indexer_cut_ties = 0;
        self.poisoned = false;
        self.last_hc_mean.fill(0.0);
        self.has_last_hc_mean = false;
        self.generation = self.generation.wrapping_add(1);
        self.trunk_epochs.reset();
        self.mtp_epochs.reset();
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
            hist.as_mut_slice()[..prev_mtp * 2 * d].fill(0);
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

        let kda_spec = self.config.kda();
        let kda_conv_len = checked_alloc_elems::<f32>(
            3usize
                .checked_mul(KDA_CONV_KERNEL - 1)
                .and_then(|n| n.checked_mul(kda_spec.inner())),
        )?;
        let kda_rec_len = checked_alloc_elems::<f32>(
            kda_spec
                .heads()
                .checked_mul(kda_spec.head_dim())
                .and_then(|n| n.checked_mul(kda_spec.head_dim())),
        )?;
        for &mixer in self.config.spec().mixers() {
            match mixer {
                Glm5Mixer::Kda => {
                    kda_layers.push(KdaSavedState {
                        conv_windows: vec![0.0_f32; kda_conv_len].into_boxed_slice(),
                        recurrent_state: vec![0.0_f32; kda_rec_len].into_boxed_slice(),
                    });
                }
                Glm5Mixer::Dsa => {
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
            mtp_seq_len: self.mtp_mla.as_ref().map(|_| 0),
            router_ties: 0,
            indexer_cut_ties: 0,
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
        if self.gpu_authoritative {
            return Err(Glm5RunnerError::AccelRollbackUnsupported);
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
        snapshot.mtp_seq_len = self.mtp_seq_len();
        snapshot.router_ties = self.router_ties;
        snapshot.indexer_cut_ties = self.indexer_cut_ties;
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
        self.router_ties = snapshot.router_ties;
        self.indexer_cut_ties = snapshot.indexer_cut_ties;
        self.trunk_epochs.record_rewind(snapshot.seq_len);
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
            total = total.saturating_add(hist.committed_bytes());
        }
        total
    }

    fn committed_kv_bytes(&self) -> usize {
        Glm5Cache::committed_kv_bytes(self)
    }

    fn kv_bytes_per_cell(&self) -> usize {
        let idx_spec = self.config.indexer();
        let mut per_cell = 0_usize;
        for slot in &self.layers {
            if let Glm5LayerSlot::Dsa { mla, indexer } = slot {
                per_cell = per_cell
                    .saturating_add(mla.bytes_per_token())
                    .saturating_add(indexer.bytes_per_token());
            }
        }
        if self.mtp_mla.is_some() {
            let mtp_mla_bytes = self
                .mtp_mla
                .as_ref()
                .map_or(0, MlaLatentBuffer::bytes_per_token);
            let mtp_hist_bytes = idx_spec
                .head_dim()
                .checked_mul(2)
                .and_then(|n| n.checked_mul(2))
                .unwrap_or(usize::MAX);
            per_cell = per_cell
                .saturating_add(mtp_mla_bytes)
                .saturating_add(mtp_hist_bytes)
                .saturating_add(
                    idx_spec
                        .head_dim()
                        .saturating_mul(2)
                        .div_ceil(idx_spec.pool()),
                );
        }
        per_cell
    }

    fn reserve_kv_cells(&mut self, target_cells: usize) -> Result<(), Self::Error> {
        if self.gpu_authoritative {
            if target_cells > self.max_seq_len {
                return Err(CacheError::SequenceFull {
                    max_seq_len: self.max_seq_len,
                }
                .into());
            }
            return Ok(());
        }
        for slot in &mut self.layers {
            if let Glm5LayerSlot::Dsa { mla, indexer } = slot {
                mla.reserve_tokens(target_cells)
                    .map_err(Glm5RunnerError::Cache)?;
                indexer.reserve_tokens(target_cells)?;
            }
        }
        if let Some(mla) = &mut self.mtp_mla {
            mla.reserve_tokens(target_cells)
                .map_err(Glm5RunnerError::Cache)?;
        }
        if let Some(idx) = &mut self.mtp_indexer {
            idx.reserve_tokens(target_cells)?;
        }
        if let Some(hist) = &mut self.mtp_indexer_history {
            let d = self.config.indexer().head_dim();
            hist.commit_to(target_cells.saturating_mul(2 * d))
                .map_err(CacheError::Elastic)?;
        }
        Ok(())
    }

    fn shrink_kv_cells(&mut self, keep_cells: usize) -> Result<(), Self::Error> {
        // Every `shrink_tokens` clamps to its owner's active length, so resident tokens
        // are never discarded.
        for slot in &mut self.layers {
            if let Glm5LayerSlot::Dsa { mla, indexer } = slot {
                mla.shrink_tokens(keep_cells)
                    .map_err(Glm5RunnerError::Cache)?;
                indexer.shrink_tokens(keep_cells)?;
            }
        }
        if let Some(mla) = &mut self.mtp_mla {
            mla.shrink_tokens(keep_cells)
                .map_err(Glm5RunnerError::Cache)?;
        }
        if let Some(idx) = &mut self.mtp_indexer {
            idx.shrink_tokens(keep_cells)?;
        }
        if let Some(hist) = &mut self.mtp_indexer_history {
            let d = self.config.indexer().head_dim();
            let mtp_active = self.mtp_mla.as_ref().map_or(0, MlaLatentBuffer::seq_len);
            let keep = keep_cells.max(mtp_active);
            hist.shrink_to(keep.saturating_mul(2 * d))
                .map_err(CacheError::Elastic)?;
        }
        Ok(())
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
    q_resid: Box<[f32]>,
    mla_latent: Box<[f32]>,
    mla_queries: Box<[f32]>,
    mla_attn: Box<[f32]>,
    mla_values: Box<[f32]>,
    attends: Box<dyn ElasticSlice<bool>>,
    mla_proj: MlaProjectScratch,
    mla_attend: MlaAttendScratch,
    idx: IndexerRunnerScratch,
    ffn: Glm5FfnScratch,
    logits: Box<[f32]>,
    batch_logits: Box<[f32]>,
}

impl Glm5Scratch {
    fn new_with_allocator(
        config: &Glm5Config,
        max_seq_len: usize,
        max_batch_cols: usize,
        allocator: &dyn ElasticAllocator,
    ) -> Result<Self, Glm5RunnerError> {
        let hidden = checked_alloc_elems::<f32>(Some(config.hidden()))?;
        let hc_dim = checked_alloc_elems::<f32>(hidden.checked_mul(HC_STREAMS))?;
        let streams_len = checked_alloc_elems::<f32>(max_batch_cols.checked_mul(hc_dim))?;
        let cols_hidden = checked_alloc_elems::<f32>(max_batch_cols.checked_mul(hidden))?;
        let mla = config.mla();
        let q_row = checked_alloc_elems::<f32>(mla.heads().checked_mul(mla.latent()))?;
        let mla_batch_len = checked_alloc_elems::<f32>(max_batch_cols.checked_mul(q_row))?;
        let mla_val_len = checked_alloc_elems::<f32>(mla.heads().checked_mul(mla.value_dim()))?;
        let padded_cells_cap = max_seq_len
            .checked_next_multiple_of(GLM5_KV_PAD)
            .ok_or(CacheError::CapacityOverflow)?;
        let attends_len =
            checked_alloc_elems::<bool>(max_batch_cols.checked_mul(padded_cells_cap))?;
        let _ = checked_alloc_elems::<HcCoefficients>(Some(max_batch_cols))?;
        let vocab_len = checked_alloc_elems::<f32>(Some(config.vocab_size()))?;
        let batch_logits_len =
            checked_alloc_elems::<f32>(MAX_DECODE_COLUMNS.checked_mul(vocab_len))?;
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
            .max(hidden.saturating_mul(2));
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
            q_resid: vec![0.0; q_rank_len].into_boxed_slice(),
            mla_latent: vec![0.0; latent_len].into_boxed_slice(),
            mla_queries: vec![0.0; mla_batch_len].into_boxed_slice(),
            mla_attn: vec![0.0; mla_batch_len].into_boxed_slice(),
            mla_values: vec![0.0; mla_val_len].into_boxed_slice(),
            attends: allocator
                .alloc_bool(attends_len, 0)
                .map_err(CacheError::Elastic)?,
            mla_proj: MlaProjectScratch::new(&mla),
            mla_attend: MlaAttendScratch::new(&mla),
            idx: IndexerRunnerScratch::new(&config.indexer(), max_seq_len)?,
            ffn: Glm5FfnScratch::with_columns(
                hidden,
                max_inter,
                num_experts,
                top_k,
                max_batch_cols,
            ),
            logits: vec![0.0; vocab_len].into_boxed_slice(),
            batch_logits: vec![0.0; batch_logits_len].into_boxed_slice(),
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
            + core::mem::size_of_val(&*self.q_resid)
            + core::mem::size_of_val(&*self.mla_latent)
            + core::mem::size_of_val(&*self.mla_queries)
            + core::mem::size_of_val(&*self.mla_attn)
            + core::mem::size_of_val(&*self.mla_values)
            + self.attends.committed_bytes()
            + self.mla_proj.allocated_bytes()
            + self.mla_attend.allocated_bytes()
            + self.idx.allocated_bytes()
            + self.ffn.allocated_bytes()
            + core::mem::size_of_val(&*self.logits)
            + core::mem::size_of_val(&*self.batch_logits)
    }
}

impl Drop for Glm5Cache {
    fn drop(&mut self) {
        if self.gpu_authoritative
            && let Some(pool) = self.gpu_slot_pool.take()
        {
            pool.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .release(self.gpu_slot_id);
        }
    }
}

/// Projected image embeddings waiting to replace `<|image|>` placeholder tokens during prefill,
/// consumed one `[hidden]` row per placeholder, in order, across prefill chunks.
///
/// The cursor has no rewind of its own: `Clone` it to save its progress next to a
/// rollback point or a [`Glm5PrefixSnapshot`] ([`Glm5Runner::restore_prefix_snapshot`]), and
/// restore the clone together with the sequence state.
#[derive(Debug, Clone)]
pub struct ImageEmbeddingCursor<'a> {
    embeddings: &'a [f32],
    hidden: usize,
    image_token_id: u32,
    consumed: usize,
}

impl<'a> ImageEmbeddingCursor<'a> {
    /// Rows of `hidden` values replacing `image_token_id`. `embeddings` must hold whole rows.
    pub fn new(
        embeddings: &'a [f32],
        hidden: usize,
        image_token_id: u32,
    ) -> Result<Self, Glm5RunnerError> {
        if hidden == 0 || !embeddings.len().is_multiple_of(hidden) {
            return Err(Glm5RunnerError::ImageEmbeddingShape {
                hidden,
                len: embeddings.len(),
            });
        }
        Ok(Self {
            embeddings,
            hidden,
            image_token_id,
            consumed: 0,
        })
    }

    /// [`Self::new`] with GLM-5.3-Flash's `<|image|>` ([`GLM5_IMAGE_TOKEN_ID`]).
    pub fn for_glm5(embeddings: &'a [f32], hidden: usize) -> Result<Self, Glm5RunnerError> {
        Self::new(embeddings, hidden, GLM5_IMAGE_TOKEN_ID)
    }

    /// Width of one embedding row.
    #[must_use]
    pub const fn hidden(&self) -> usize {
        self.hidden
    }

    /// The placeholder token the rows replace.
    #[must_use]
    pub const fn image_token_id(&self) -> u32 {
        self.image_token_id
    }

    /// Rows in total.
    #[must_use]
    pub const fn total_tokens(&self) -> usize {
        self.embeddings.len() / self.hidden
    }

    /// Rows already placed by successful prefill chunks.
    #[must_use]
    pub const fn consumed_tokens(&self) -> usize {
        self.consumed
    }

    /// Rows still waiting for placeholders.
    #[must_use]
    pub const fn remaining_tokens(&self) -> usize {
        self.total_tokens() - self.consumed
    }

    /// `true` once every row has been placed.
    #[must_use]
    pub const fn is_exhausted(&self) -> bool {
        self.remaining_tokens() == 0
    }

    /// Advances the cursor past the image placeholders already resident in a reused prompt
    /// prefix `cached_tokens`.
    ///
    /// Returns the number of skipped placeholder rows on success. If `cached_tokens` contains
    /// more placeholders than remain in the cursor, returns
    /// [`Glm5RunnerError::ImageTokenCountMismatch`] without advancing `self.consumed`.
    pub fn skip_cached_tokens(&mut self, cached_tokens: &[u32]) -> Result<usize, Glm5RunnerError> {
        let need = cached_tokens
            .iter()
            .filter(|&&tok| tok == self.image_token_id)
            .count();
        if need > self.remaining_tokens() {
            return Err(Glm5RunnerError::ImageTokenCountMismatch {
                expected_tokens: self.total_tokens(),
                actual_tokens: self.consumed + need,
            });
        }
        self.consumed += need;
        Ok(need)
    }

    /// Fails with [`Glm5RunnerError::ImageTokenCountMismatch`] while rows remain, so a caller can
    /// check that a prompt's placeholders used every image row.
    pub fn require_exhausted(&self) -> Result<(), Glm5RunnerError> {
        if self.is_exhausted() {
            Ok(())
        } else {
            Err(Glm5RunnerError::ImageTokenCountMismatch {
                expected_tokens: self.total_tokens(),
                actual_tokens: self.consumed,
            })
        }
    }

    /// The rows not yet placed and the placeholder id, for one pass.
    fn pending(&self) -> ImageRows<'a> {
        ImageRows {
            rows: &self.embeddings[self.consumed * self.hidden..],
            token: self.image_token_id,
        }
    }
}

/// The image rows one prefill pass may place: `rows` start at the next unplaced row.
#[derive(Debug, Clone, Copy)]
struct ImageRows<'a> {
    rows: &'a [f32],
    token: u32,
}

/// The columns of one trunk pass: their tokens and, for a multimodal prefill, the image rows
/// that replace the placeholder tokens.
#[derive(Debug, Clone, Copy)]
struct PassColumns<'a> {
    tokens: &'a [u32],
    images: Option<ImageRows<'a>>,
}

/// Writes column `tok`'s input embedding into `dst`: the next image row when `tok` is the
/// image placeholder (advancing `placed`), the token embedding otherwise.
///
/// Running out of rows is a defence-in-depth guard only: the public entry point counts the
/// placeholders against the remaining rows before the pass, so this cannot fire from there. If
/// it ever does, the numbers are within the pass (rows handed to this pass, placeholders seen so
/// far in it) and the trunk pass fails like any other mid-pass error, poisoning the cache.
fn embed_column<W: Glm5WeightProvider + ?Sized>(
    weights: &W,
    tok: u32,
    images: Option<ImageRows<'_>>,
    placed: &mut usize,
    dst: &mut [f32],
) -> Result<(), Glm5RunnerError> {
    match images {
        Some(img) if tok == img.token => {
            let hidden = dst.len();
            let start = *placed * hidden;
            let row = img.rows.get(start..start + hidden).ok_or(
                Glm5RunnerError::ImageTokenCountMismatch {
                    expected_tokens: img.rows.len() / hidden.max(1),
                    actual_tokens: *placed + 1,
                },
            )?;
            dst.copy_from_slice(row);
            *placed += 1;
            Ok(())
        }
        _ => weights.embed_token(tok, dst),
    }
}

/// Stateful, zero-hot-path-allocation trunk runner for GLM-5.3-Flash (`glm5-next`).
#[derive(Debug)]
pub struct Glm5Runner {
    config: Glm5Config,
    max_seq_len: usize,
    max_batch_cols: usize,
    family: SeqFamily,
    allocator: std::sync::Arc<dyn ElasticAllocator>,
    seq: Box<SeqState<Glm5Cache>>,
    scratch: Box<Glm5Scratch>,
    gpu_mode: bool,
    gpu_slot_pool: Option<Arc<Mutex<GpuSlotPool>>>,
    accel_state_latched: bool,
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
        Self::new_boxed_with_allocator(
            config,
            max_seq_len,
            kv_precision,
            std::sync::Arc::new(fwe_core::elastic::EagerHeapAllocator),
        )
    }

    /// Pre-allocates the runner over `allocator`'s backing: the bound sequence and every
    /// sequence created for later conversations ([`ModelRunner::new_sequence`]) use it.
    pub fn new_boxed_with_allocator(
        config: Glm5Config,
        max_seq_len: usize,
        kv_precision: KvPrecision,
        allocator: std::sync::Arc<dyn ElasticAllocator>,
    ) -> Result<Box<Self>, Glm5RunnerError> {
        Self::new_boxed_inner(config, max_seq_len, kv_precision, allocator, false)
    }

    /// Pre-allocates a heap-boxed [`Glm5Runner`] for multi-slot [`Glm5GpuTrunk`] execution where
    /// live KDA and DSA arenas reside on the GPU, avoiding redundant host KV allocations.
    pub fn new_gpu_boxed(
        config: Glm5Config,
        max_seq_len: usize,
        kv_precision: KvPrecision,
    ) -> Result<Box<Self>, Glm5RunnerError> {
        Self::new_boxed_inner(
            config,
            max_seq_len,
            kv_precision,
            std::sync::Arc::new(fwe_core::elastic::EagerHeapAllocator),
            true,
        )
    }

    fn new_boxed_inner(
        config: Glm5Config,
        max_seq_len: usize,
        kv_precision: KvPrecision,
        allocator: std::sync::Arc<dyn ElasticAllocator>,
        gpu_mode: bool,
    ) -> Result<Box<Self>, Glm5RunnerError> {
        let (gpu_slot_pool, cache) = if gpu_mode {
            let pool = Arc::new(Mutex::new(GpuSlotPool::new()));
            let slot0 = pool
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .alloc()?;
            let cache = Glm5Cache::new_gpu_boxed_with_pool(
                config.clone(),
                max_seq_len,
                kv_precision,
                slot0,
                Some(Arc::clone(&pool)),
            )?;
            (Some(pool), cache)
        } else {
            (
                None,
                Glm5Cache::new_boxed_with_allocator(
                    config.clone(),
                    max_seq_len,
                    kv_precision,
                    &*allocator,
                )?,
            )
        };
        let max_batch_cols = max_seq_len.clamp(MAX_BATCH_COLUMNS, GLM5_MAX_UBATCH_COLUMNS);
        let scratch = Box::new(Glm5Scratch::new_with_allocator(
            &config,
            max_seq_len,
            max_batch_cols,
            &*allocator,
        )?);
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
            allocator,
            seq,
            scratch,
            gpu_mode,
            gpu_slot_pool,
            accel_state_latched: false,
            stage_digests_enabled: false,
            stage_digests: Vec::with_capacity(stage_cap),
        }))
    }

    fn validate_gpu_mode<W: Glm5WeightProvider + ?Sized>(
        &self,
        weights: &W,
    ) -> Result<(), Glm5RunnerError> {
        if self.gpu_mode != weights.gpu_trunk().is_some()
            || self.seq.cache().is_gpu_authoritative() != self.gpu_mode
        {
            return Err(Glm5RunnerError::AccelStateMismatch);
        }
        Ok(())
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

    /// Count of committed MoE router columns on the bound sequence where two chosen experts tied
    /// or the `top_k`-th chosen expert tied a rejected expert at the cut.
    #[must_use]
    pub fn router_ties(&self) -> u64 {
        self.seq.cache().router_ties
    }

    /// Count of committed over-budget DSA indexer queries on the bound sequence whose budget cut
    /// fell on equal pool scores.
    #[must_use]
    pub fn indexer_cut_ties(&self) -> u64 {
        self.seq.cache().indexer_cut_ties
    }

    pub fn reset_tie_counts(&mut self) {
        let cache = self.seq.cache_mut();
        cache.router_ties = 0;
        cache.indexer_cut_ties = 0;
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
        if self.seq.cache().is_gpu_authoritative() {
            return Err(Glm5RunnerError::AccelRollbackUnsupported);
        }
        self.seq.cache().capture_prefix_snapshot()
    }

    /// Captures a self-contained [`Glm5PrefixSnapshot`] of the currently bound conversation,
    /// downloading full slot state from `weights.gpu_trunk()` when running on GPU.
    pub fn capture_prefix_snapshot_with_weights<W: Glm5WeightProvider + ?Sized>(
        &self,
        weights: &W,
    ) -> Result<Glm5PrefixSnapshot, Glm5RunnerError> {
        if weights.config() != &self.config {
            return Err(Glm5RunnerError::ConfigMismatch);
        }
        if self.gpu_mode != weights.gpu_trunk().is_some()
            || self.seq.cache().is_gpu_authoritative() != self.gpu_mode
        {
            return Err(Glm5RunnerError::AccelStateMismatch);
        }
        if let Some(gpu) = weights.gpu_trunk() {
            let cache = self.seq.cache();
            if cache.is_poisoned() {
                return Err(Glm5RunnerError::CachePoisoned);
            }
            let mut kda_layers = Vec::new();
            let mut dsa_raw = Vec::new();
            gpu.download_slot_full_state(
                cache.gpu_slot_id(),
                cache.seq_len(),
                &mut kda_layers,
                &mut dsa_raw,
            )?;
            let dsa_layers = dsa_raw
                .into_iter()
                .map(
                    |(latent_rows, open_rows, pooled_keys, tail_count)| Glm5DsaPrefixState {
                        latent_rows,
                        open_rows,
                        pooled_keys,
                        tail_count,
                    },
                )
                .collect();
            return Glm5PrefixSnapshot::new(&self.config, cache.seq_len(), kda_layers, dsa_layers);
        }
        self.capture_prefix_snapshot()
    }

    /// Restores a self-contained [`Glm5PrefixSnapshot`] into the currently bound conversation.
    pub fn restore_prefix_snapshot<W: Glm5WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        snapshot: &Glm5PrefixSnapshot,
    ) -> Result<(), Glm5RunnerError> {
        self.stage_digests.clear();
        if weights.config() != &self.config {
            return Err(Glm5RunnerError::ConfigMismatch);
        }
        if self.gpu_mode != weights.gpu_trunk().is_some()
            || self.seq.cache().is_gpu_authoritative() != self.gpu_mode
        {
            return Err(Glm5RunnerError::AccelStateMismatch);
        }
        if weights.gpu_trunk().is_some() {
            self.seq.cache().validate_prefix_snapshot(snapshot)?;
            let slot_id = self.seq.cache().gpu_slot_id();
            let kda_in: Vec<Glm5TrunkKdaCompact<'_>> = snapshot
                .kda_layers
                .iter()
                .map(|k| Glm5TrunkKdaCompact {
                    conv_windows: &k.conv_windows,
                    recurrent_state: &k.recurrent_state,
                })
                .collect();
            let dsa_in: Vec<Glm5TrunkDsaFullUpload<'_>> = snapshot
                .dsa_layers
                .iter()
                .map(|d| Glm5TrunkDsaFullUpload {
                    latent_rows: &d.latent_rows,
                    open_rows: &d.open_rows,
                    pooled_keys: &d.pooled_keys,
                    tail_count: d.tail_count,
                })
                .collect();
            if let Some(gpu) = weights.gpu_trunk_mut()
                && let Err(err) =
                    gpu.upload_slot_full_state(slot_id, snapshot.seq_len, &kda_in, &dsa_in)
            {
                self.seq.cache_mut().poisoned = true;
                self.seq.cache_mut().has_last_hc_mean = false;
                self.seq.trunk_mut().clear();
                self.seq.draft_mut().clear();
                return Err(err);
            }
            self.seq.cache_mut().restore_prefix_snapshot(snapshot)?;
            self.seq.trunk_mut().clear();
            self.seq.draft_mut().clear();
            return Ok(());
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

    /// [`ModelRunner::forward_prefill_chunk`] with image placeholders: every token equal to
    /// `images.image_token_id()` takes the next `[hidden]` row of `images` as its input embedding
    /// instead of a token embedding, on the CPU path and on a GPU trunk alike. The placeholder id
    /// itself is accepted even when it lies outside the vocabulary.
    ///
    /// The image rows are checked before the pass touches the sequence: the rows' width must be
    /// the model's hidden width and the chunk may not hold more placeholders than rows remain
    /// ([`Glm5RunnerError::ImageTokenCountMismatch`], which leaves the sequence usable; like any
    /// rejected pass it clears the previous pass's stage digests). `images` advances past the
    /// placed rows only when the chunk succeeds, so a prompt may be split into chunks anywhere,
    /// including inside an image's placeholder run; a pass that fails midway poisons the cache
    /// and leaves `images` where it was.
    pub fn forward_prefill_chunk_with_images<W: Glm5WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        tokens: &[u32],
        images: &mut ImageEmbeddingCursor<'_>,
        compute_last_logits: bool,
    ) -> Result<Option<&[f32]>, Glm5RunnerError> {
        self.stage_digests.clear();
        if images.hidden() != self.config.hidden() {
            return Err(Glm5RunnerError::ImageEmbeddingShape {
                hidden: self.config.hidden(),
                len: images.embeddings.len(),
            });
        }
        let need = tokens
            .iter()
            .filter(|&&t| t == images.image_token_id())
            .count();
        if need > images.remaining_tokens() {
            return Err(Glm5RunnerError::ImageTokenCountMismatch {
                expected_tokens: images.total_tokens(),
                actual_tokens: images.consumed_tokens() + need,
            });
        }
        let rows = images.pending();
        self.prefill_chunk_inner(weights, tokens, Some(rows), compute_last_logits)?;
        images.consumed += need;
        if compute_last_logits {
            Ok(Some(&self.scratch.logits))
        } else {
            Ok(None)
        }
    }

    /// The prefill pass behind [`ModelRunner::forward_prefill_chunk`] and
    /// [`Self::forward_prefill_chunk_with_images`]: `images`, when given, supplies the rows that
    /// replace its placeholder token (validated by the caller).
    fn prefill_chunk_inner<W: Glm5WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        tokens: &[u32],
        images: Option<ImageRows<'_>>,
        compute_last_logits: bool,
    ) -> Result<Option<&[f32]>, Glm5RunnerError> {
        self.stage_digests.clear();
        self.validate_pass_inputs(
            weights,
            tokens,
            self.max_batch_cols,
            images.map(|i| i.token),
        )?;
        self.validate_gpu_mode(weights)?;
        let start_pos = self.seq.cache().seq_len();
        let k = tokens.len();
        let hidden = self.config.hidden();

        if weights.gpu_trunk().is_some() {
            self.seq.trunk_mut().clear();
            self.seq.draft_mut().clear();
            let mut placed = 0usize;
            for (col, &tok) in tokens.iter().enumerate() {
                embed_column(
                    &*weights,
                    tok,
                    images,
                    &mut placed,
                    &mut self.scratch.normed_cols[col * hidden..(col + 1) * hidden],
                )?;
            }
            let slot_id = self.seq.cache().gpu_slot_id();
            let stage_opt = if self.stage_digests_enabled {
                Some(&mut self.stage_digests)
            } else {
                None
            };
            let logits_opt = if compute_last_logits {
                Some(self.scratch.logits.as_mut())
            } else {
                None
            };
            let run_res = if let Some(gpu) = weights.gpu_trunk_mut() {
                gpu.forward_prefill_slot(
                    slot_id,
                    start_pos,
                    &self.scratch.normed_cols[..k * hidden],
                    &mut self.scratch.trunk_out_cols[..k * hidden],
                    &mut self.seq.cache_mut().last_hc_mean,
                    logits_opt,
                    stage_opt,
                )
            } else {
                return Err(Glm5RunnerError::AccelStateMismatch);
            };
            let (router_ties, idx_ties) = match run_res {
                Ok(ties) => ties,
                Err(err) => {
                    self.seq.cache_mut().poisoned = true;
                    self.seq.cache_mut().has_last_hc_mean = false;
                    self.seq.trunk_mut().clear();
                    self.seq.draft_mut().clear();
                    self.stage_digests.clear();
                    return Err(err);
                }
            };
            {
                let cache = self.seq.cache_mut();
                cache.seq_len = start_pos + k;
                cache.has_last_hc_mean = true;
                cache.router_ties = cache.router_ties.saturating_add(router_ties);
                cache.indexer_cut_ties = cache.indexer_cut_ties.saturating_add(idx_ties);
                cache.trunk_epochs.record_advance(cache.seq_len);
            }
            self.seq.trunk_mut().buffer_mut()[..k * hidden]
                .copy_from_slice(&self.scratch.trunk_out_cols[..k * hidden]);
            self.seq.trunk_mut().set_valid(start_pos, k);

            if !compute_last_logits {
                return Ok(None);
            }
            let last_col = &self.seq.trunk().buffer()[(k - 1) * hidden..k * hidden];
            if self.stage_digests_enabled {
                self.stage_digests
                    .push((StageId::FinalNorm, fork_fnv1a64_f32(last_col)));
                self.stage_digests
                    .push((StageId::Logits, fork_fnv1a64_f32(&self.scratch.logits)));
            }
            return Ok(Some(&self.scratch.logits));
        }

        let use_accel = weights.has_accel_state();
        if (use_accel && start_pos > 0 && !self.accel_state_latched)
            || (!use_accel && self.accel_state_latched)
        {
            return Err(Glm5RunnerError::AccelStateMismatch);
        }
        if use_accel {
            self.accel_state_latched = true;
        }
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
                PassColumns { tokens, images },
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

    fn validate_pass_inputs<W: Glm5WeightProvider + ?Sized>(
        &self,
        weights: &W,
        tokens: &[u32],
        max_cols: usize,
        image_token: Option<u32>,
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
            if Some(tok) != image_token && (tok as usize) >= vocab_size {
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
        columns: PassColumns<'_>,
        dst_col_offset: usize,
        mut stage_out: Option<&mut Vec<(StageId, u64)>>,
    ) -> Result<(), Glm5RunnerError> {
        let PassColumns { tokens, images } = columns;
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
            let mut placed = 0usize;
            for (col, &tok) in tokens.iter().enumerate() {
                embed_column(weights, tok, images, &mut placed, &mut scratch.embed_row)?;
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
                                // Auto-commit: the marks' backing exists before they are written.
                                scratch
                                    .attends
                                    .commit_to(col_n_kv)
                                    .map_err(CacheError::Elastic)?;
                                let attends_row = &mut scratch.attends.as_mut_slice()[..col_n_kv];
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
                            // Auto-commit: the whole batch's marks' backing exists before
                            // any of it is written.
                            scratch
                                .attends
                                .commit_to(k * n_kv)
                                .map_err(CacheError::Elastic)?;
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
                                let attends_row = &mut scratch.attends.as_mut_slice()
                                    [col * n_kv..(col + 1) * n_kv];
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
                                &scratch.attends.as_slice()[..k * n_kv],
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
                        // Every column is routed first. The experts then come from the stacks, or
                        // from a source, which makes a run of columns resident before the run
                        // is applied; the runner only sees one call.
                        let tied = moe.forward_columns_with_ops::<_, Glm5RunnerError, _>(
                            &scratch.normed_cols[..k * hidden],
                            k,
                            &mut scratch.xq,
                            &mut scratch.ffn,
                            &mut scratch.sublayer_cols[..k * hidden],
                            |m, xin, xq, dst| ops.dot_mat_vec(m, xin, xq, dst),
                        )?;
                        cache.router_ties = cache
                            .router_ties
                            .saturating_add(u64::try_from(tied).unwrap_or(u64::MAX));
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
                weights.release_layer_weights(il)?;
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

            cache.seq_len = start_pos + k;
            cache.trunk_epochs.record_advance(cache.seq_len);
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
        let cache = if self.gpu_mode {
            let pool = self
                .gpu_slot_pool
                .as_ref()
                .ok_or(Glm5RunnerError::AccelStateMismatch)?;
            let slot_id = pool
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .alloc()?;
            Glm5Cache::new_gpu_boxed_with_pool(
                self.config.clone(),
                self.max_seq_len,
                self.config.cache_precision(),
                slot_id,
                Some(Arc::clone(pool)),
            )?
        } else {
            Glm5Cache::new_boxed_with_allocator(
                self.config.clone(),
                self.max_seq_len,
                self.config.cache_precision(),
                &*self.allocator,
            )?
        };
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
        self.stage_digests.clear();
        Ok(())
    }

    fn kv_bytes_per_cell(&self) -> usize {
        self.seq.cache().kv_bytes_per_cell()
    }

    fn committed_kv_bytes(&self) -> usize {
        self.seq.cache().committed_kv_bytes()
    }

    fn reserve_kv_cells(&mut self, target_cells: usize) -> Result<(), Self::Error> {
        self.seq.cache_mut().reserve_kv_cells(target_cells)
    }

    fn shrink_kv_cells(&mut self, keep_cells: usize) -> Result<(), Self::Error> {
        self.seq.cache_mut().shrink_kv_cells(keep_cells)
    }

    fn allocate_trunk_snapshot(&self) -> Result<Box<Glm5TrunkSnapshot>, Self::Error> {
        self.seq.cache().allocate_trunk_snapshot()
    }

    fn reset(&mut self, weights: &mut Self::Weights) -> Result<(), Self::Error> {
        self.stage_digests.clear();
        if weights.config() != &self.config {
            return Err(Glm5RunnerError::ConfigMismatch);
        }
        self.validate_gpu_mode(weights)?;
        if weights.gpu_trunk().is_some() {
            let slot_id = self.seq.cache().gpu_slot_id();
            if let Some(gpu) = weights.gpu_trunk_mut()
                && let Err(err) = gpu.reset_slot(slot_id)
            {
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
            return Ok(());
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
        self.prefill_chunk_inner(weights, tokens, None, compute_last_logits)
    }

    fn project_logits(
        &mut self,
        weights: &mut Self::Weights,
        trunk_col: usize,
    ) -> Result<&[f32], Self::Error> {
        self.stage_digests.clear();
        if weights.config() != &self.config {
            return Err(Glm5RunnerError::ConfigMismatch);
        }
        self.validate_gpu_mode(weights)?;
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
        if let Some(gpu) = weights.gpu_trunk_mut() {
            gpu.project_lm_head_gpu(col_hidden, &mut self.scratch.logits)?;
        } else {
            weights.project_lm_head(col_hidden, &mut self.scratch.xq, &mut self.scratch.logits)?;
        }
        if self.stage_digests_enabled {
            self.stage_digests
                .push((StageId::FinalNorm, fork_fnv1a64_f32(col_hidden)));
            self.stage_digests
                .push((StageId::Logits, fork_fnv1a64_f32(&self.scratch.logits)));
        }
        Ok(&self.scratch.logits)
    }

    fn forward_decode_batch(
        &mut self,
        weights: &mut Self::Weights,
        other_seqs: &mut [Box<SeqState<Self::Cache>>],
        tokens: &[u32],
    ) -> Result<&[f32], Self::Error> {
        self.stage_digests.clear();
        if weights.config() != &self.config {
            return Err(Glm5RunnerError::ConfigMismatch);
        }
        if tokens.is_empty() {
            return Err(Glm5RunnerError::EmptyTokenBatch);
        }
        let max_decode = MAX_DECODE_COLUMNS.min(self.max_batch_cols);
        let k = tokens.len();
        if k > max_decode {
            return Err(Glm5RunnerError::BatchTooLarge {
                got: k,
                max: max_decode,
            });
        }
        if other_seqs.len().checked_add(1) != Some(k) {
            return Err(Glm5RunnerError::DecodeBatchSequenceMismatch {
                seqs: other_seqs.len().saturating_add(1),
                tokens: k,
            });
        }
        self.validate_gpu_mode(weights)?;

        if weights.gpu_trunk().is_some() {
            let vocab_size = self.config.vocab_size();
            let hidden = self.config.hidden();
            let mut slot_ids = [0_u32; MAX_DECODE_COLUMNS];
            let mut positions = [0_u32; MAX_DECODE_COLUMNS];
            for (col, &tok) in tokens.iter().enumerate() {
                let seq_ref: &SeqState<Glm5Cache> = if col == 0 {
                    &self.seq
                } else {
                    &other_seqs[col - 1]
                };
                if seq_ref.family() != self.family {
                    return Err(Glm5RunnerError::SequenceFamilyMismatch);
                }
                if seq_ref.cache().is_gpu_authoritative() != self.gpu_mode {
                    return Err(Glm5RunnerError::AccelStateMismatch);
                }
                if seq_ref.cache().is_poisoned() {
                    return Err(Glm5RunnerError::CachePoisoned);
                }
                let pos = seq_ref.cache().seq_len();
                let end_pos = pos.checked_add(1).ok_or(CacheError::CapacityOverflow)?;
                if end_pos > self.max_seq_len {
                    return Err(CacheError::SequenceFull {
                        max_seq_len: self.max_seq_len,
                    }
                    .into());
                }
                if (tok as usize) >= vocab_size {
                    return Err(Glm5RunnerError::TokenOutOfVocabulary {
                        token_id: tok,
                        vocab_size,
                    });
                }
                let sid = seq_ref.cache().gpu_slot_id();
                if slot_ids[..col].contains(&sid) {
                    return Err(Glm5RunnerError::InvalidSnapshot);
                }
                slot_ids[col] = sid;
                positions[col] = u32::try_from(pos).map_err(|_| CacheError::CapacityOverflow)?;
            }

            for (col, &tok) in tokens.iter().enumerate() {
                weights.embed_token(
                    tok,
                    &mut self.scratch.normed_cols[col * hidden..(col + 1) * hidden],
                )?;
            }
            let mut ties = [(0_u64, 0_u64); MAX_DECODE_COLUMNS];
            let stage_opt = if self.stage_digests_enabled && k == 1 {
                Some(&mut self.stage_digests)
            } else {
                None
            };
            let run_res = if let Some(gpu) = weights.gpu_trunk_mut() {
                gpu.forward_decode_batch_slots(
                    &slot_ids[..k],
                    &positions[..k],
                    &self.scratch.normed_cols[..k * hidden],
                    &mut self.scratch.trunk_out_cols[..k * hidden],
                    &mut self.scratch.sublayer_cols[..k * hidden],
                    &mut self.scratch.batch_logits[..k * vocab_size],
                    &mut ties[..k],
                    stage_opt,
                )
            } else {
                return Err(Glm5RunnerError::AccelStateMismatch);
            };
            if let Err(err) = run_res {
                self.seq.cache_mut().poisoned = true;
                self.seq.cache_mut().has_last_hc_mean = false;
                self.seq.trunk_mut().clear();
                self.seq.draft_mut().clear();
                for seq in other_seqs.iter_mut() {
                    seq.cache_mut().poisoned = true;
                    seq.cache_mut().has_last_hc_mean = false;
                    seq.trunk_mut().clear();
                    seq.draft_mut().clear();
                }
                self.stage_digests.clear();
                return Err(err);
            }
            for col in 0..k {
                let seq_mut: &mut SeqState<Glm5Cache> = if col == 0 {
                    &mut self.seq
                } else {
                    &mut other_seqs[col - 1]
                };
                let old_pos = seq_mut.cache().seq_len();
                let (rt, it) = ties[col];
                {
                    let cache = seq_mut.cache_mut();
                    cache.seq_len = old_pos + 1;
                    cache.last_hc_mean.copy_from_slice(
                        &self.scratch.sublayer_cols[col * hidden..(col + 1) * hidden],
                    );
                    cache.has_last_hc_mean = true;
                    cache.router_ties = cache.router_ties.saturating_add(rt);
                    cache.indexer_cut_ties = cache.indexer_cut_ties.saturating_add(it);
                    cache.trunk_epochs.record_advance(cache.seq_len);
                }
                seq_mut.trunk_mut().buffer_mut()[..hidden].copy_from_slice(
                    &self.scratch.trunk_out_cols[col * hidden..(col + 1) * hidden],
                );
                seq_mut.trunk_mut().set_valid(old_pos, 1);
                seq_mut.draft_mut().clear();
            }
            if k == 1 && self.stage_digests_enabled {
                self.stage_digests.push((
                    StageId::FinalNorm,
                    fork_fnv1a64_f32(&self.scratch.trunk_out_cols[..hidden]),
                ));
                self.stage_digests.push((
                    StageId::Logits,
                    fork_fnv1a64_f32(&self.scratch.batch_logits[..vocab_size]),
                ));
            }
            return Ok(&self.scratch.batch_logits[..k * vocab_size]);
        }

        if k == 1 {
            return self.forward_columns(weights, tokens);
        }
        if self.accel_state_latched || weights.has_accel_state() {
            return Err(Glm5RunnerError::SequenceSwapUnsupportedWithAccelState);
        }
        if weights.output_norm().len() != self.config.hidden() {
            return Err(Glm5Error::Length {
                what: "output_norm.weight",
                expected: self.config.hidden(),
                actual: weights.output_norm().len(),
            }
            .into());
        }
        let vocab_size = self.config.vocab_size();
        for (col, &tok) in tokens.iter().enumerate() {
            let seq_ref: &SeqState<Glm5Cache> = if col == 0 {
                &self.seq
            } else {
                &other_seqs[col - 1]
            };
            if seq_ref.family() != self.family {
                return Err(Glm5RunnerError::SequenceFamilyMismatch);
            }
            if seq_ref.cache().is_poisoned() {
                return Err(Glm5RunnerError::CachePoisoned);
            }
            let end_pos = seq_ref
                .cache()
                .seq_len()
                .checked_add(1)
                .ok_or(CacheError::CapacityOverflow)?;
            if end_pos > self.max_seq_len {
                return Err(CacheError::SequenceFull {
                    max_seq_len: self.max_seq_len,
                }
                .into());
            }
            if (tok as usize) >= vocab_size {
                return Err(Glm5RunnerError::TokenOutOfVocabulary {
                    token_id: tok,
                    vocab_size,
                });
            }
        }

        struct RestoreSeqGuard<'a> {
            runner: &'a mut Glm5Runner,
            other: &'a mut Box<SeqState<Glm5Cache>>,
        }

        impl Drop for RestoreSeqGuard<'_> {
            fn drop(&mut self) {
                core::mem::swap(&mut self.runner.seq, self.other);
            }
        }

        let poison_all = |bound: &mut SeqState<Glm5Cache>,
                          others: &mut [Box<SeqState<Glm5Cache>>]| {
            bound.cache_mut().poisoned = true;
            bound.cache_mut().has_last_hc_mean = false;
            bound.trunk_mut().clear();
            bound.draft_mut().clear();
            for seq in others.iter_mut() {
                seq.cache_mut().poisoned = true;
                seq.cache_mut().has_last_hc_mean = false;
                seq.trunk_mut().clear();
                seq.draft_mut().clear();
            }
        };

        if let Err(err) = self.forward_columns(weights, &tokens[..1]) {
            poison_all(&mut self.seq, other_seqs);
            self.stage_digests.clear();
            return Err(err);
        }
        self.scratch.batch_logits[..vocab_size].copy_from_slice(&self.scratch.logits);

        for (idx, &tok) in tokens[1..].iter().enumerate() {
            let col = idx + 1;
            let step_res = {
                core::mem::swap(&mut self.seq, &mut other_seqs[idx]);
                let guard = RestoreSeqGuard {
                    runner: self,
                    other: &mut other_seqs[idx],
                };
                let res = guard
                    .runner
                    .forward_columns(&mut *weights, core::slice::from_ref(&tok))
                    .map(|_| ());
                if res.is_ok() {
                    guard.runner.scratch.batch_logits[col * vocab_size..(col + 1) * vocab_size]
                        .copy_from_slice(&guard.runner.scratch.logits);
                }
                res
            };
            if let Err(err) = step_res {
                poison_all(&mut self.seq, other_seqs);
                self.stage_digests.clear();
                return Err(err);
            }
        }
        self.stage_digests.clear();
        Ok(&self.scratch.batch_logits[..k * vocab_size])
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
        self.validate_pass_inputs(weights, tokens, max_verify, None)?;
        self.validate_gpu_mode(weights)?;
        if weights.gpu_trunk().is_none() && (self.accel_state_latched || weights.has_accel_state())
        {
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
        self.seq.trunk_mut().clear();
        self.seq.draft_mut().clear();

        if weights.gpu_trunk().is_some() {
            // Embed all tokens up front before mutating GPU slot state so any embedding failure
            // leaves the conversation clean and unpoisoned.
            for (col, &tok) in tokens.iter().enumerate() {
                weights.embed_token(
                    tok,
                    &mut self.scratch.normed_cols[col * hidden..(col + 1) * hidden],
                )?;
            }
            let slot_id = self.seq.cache().gpu_slot_id();
            for col in 0..k {
                let stage_opt = if self.stage_digests_enabled {
                    Some(&mut self.stage_digests)
                } else {
                    None
                };
                let step_res = if let Some(gpu) = weights.gpu_trunk_mut() {
                    gpu.forward_prefill_slot(
                        slot_id,
                        start_pos + col,
                        &self.scratch.normed_cols[col * hidden..(col + 1) * hidden],
                        &mut self.scratch.trunk_out_cols[col * hidden..(col + 1) * hidden],
                        &mut self.seq.cache_mut().last_hc_mean,
                        None,
                        stage_opt,
                    )
                } else {
                    return Err(Glm5RunnerError::AccelStateMismatch);
                };
                let (rt, it) = match step_res {
                    Ok(ties) => ties,
                    Err(err) => {
                        self.seq.cache_mut().poisoned = true;
                        self.seq.cache_mut().has_last_hc_mean = false;
                        self.seq.trunk_mut().clear();
                        self.seq.draft_mut().clear();
                        snap_col0.generation = None;
                        snap_col0.saved_col0_pos = None;
                        self.stage_digests.clear();
                        return Err(err);
                    }
                };
                {
                    let cache = self.seq.cache_mut();
                    cache.seq_len = start_pos + col + 1;
                    cache.has_last_hc_mean = true;
                    cache.router_ties = cache.router_ties.saturating_add(rt);
                    cache.indexer_cut_ties = cache.indexer_cut_ties.saturating_add(it);
                    cache.trunk_epochs.record_advance(cache.seq_len);
                }
                if col == 0 {
                    let mut kda_dl = Vec::new();
                    let mut dsa_dl = Vec::new();
                    let dl_res = if let Some(gpu) = weights.gpu_trunk() {
                        gpu.download_slot_compact_state(
                            slot_id,
                            start_pos + 1,
                            &mut kda_dl,
                            &mut dsa_dl,
                        )
                    } else {
                        return Err(Glm5RunnerError::AccelStateMismatch);
                    };
                    if let Err(err) = dl_res {
                        self.seq.cache_mut().poisoned = true;
                        self.seq.cache_mut().has_last_hc_mean = false;
                        self.seq.trunk_mut().clear();
                        self.seq.draft_mut().clear();
                        snap_col0.generation = None;
                        snap_col0.saved_col0_pos = None;
                        self.stage_digests.clear();
                        return Err(err);
                    }
                    for (dst, src) in snap_col0.kda_layers.iter_mut().zip(kda_dl.iter()) {
                        dst.conv_windows.copy_from_slice(&src.conv_windows);
                        dst.recurrent_state.copy_from_slice(&src.recurrent_state);
                    }
                    let d_idx = self.config.indexer().head_dim();
                    for (dst, (open, pooled, tail)) in
                        snap_col0.dsa_layers.iter_mut().zip(dsa_dl.iter())
                    {
                        dst.open_rows[..open.len()].copy_from_slice(open);
                        dst.open_u16_len = open.len();
                        dst.tail_count = *tail;
                        dst.pooled_keys[..pooled.len()].copy_from_slice(pooled);
                        dst.pooled_count = pooled.len() / d_idx;
                    }
                    snap_col0.seq_len = start_pos + 1;
                    snap_col0.mtp_seq_len = self.seq.cache().mtp_seq_len();
                    snap_col0.router_ties = self.seq.cache().router_ties;
                    snap_col0.indexer_cut_ties = self.seq.cache().indexer_cut_ties;
                    snap_col0.generation = Some(self.seq.cache().generation);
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
            return Ok(());
        }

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
                PassColumns {
                    tokens: core::slice::from_ref(&tok),
                    images: None,
                },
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
        self.stage_digests.clear();
        if weights.config() != &self.config {
            return Err(Glm5RunnerError::ConfigMismatch);
        }
        self.validate_gpu_mode(weights)?;
        if weights.gpu_trunk().is_none() && (self.accel_state_latched || weights.has_accel_state())
        {
            return Err(Glm5RunnerError::AccelRollbackUnsupported);
        }
        if weights.gpu_trunk().is_some() {
            let slot_id = self.seq.cache().gpu_slot_id();
            let d_idx = self.config.indexer().head_dim();
            self.seq.cache_mut().restore_trunk(snapshot)?;
            let kda_in: Vec<Glm5TrunkKdaCompact<'_>> = snapshot
                .kda_layers
                .iter()
                .map(|k| Glm5TrunkKdaCompact {
                    conv_windows: &k.conv_windows,
                    recurrent_state: &k.recurrent_state,
                })
                .collect();
            let dsa_in: Vec<(&[u16], &[u16], usize)> = snapshot
                .dsa_layers
                .iter()
                .map(|d| {
                    (
                        &d.open_rows[..d.open_u16_len],
                        &d.pooled_keys[..d.pooled_count * d_idx],
                        d.tail_count,
                    )
                })
                .collect();
            if let Some(gpu) = weights.gpu_trunk_mut()
                && let Err(err) =
                    gpu.upload_slot_compact_state(slot_id, snapshot.seq_len, &kda_in, &dsa_in)
            {
                self.seq.cache_mut().poisoned = true;
                self.seq.trunk_mut().clear();
                self.seq.draft_mut().clear();
                return Err(err);
            }
            if let Some(pos0) = snapshot.saved_col0_pos {
                let hidden = self.config.hidden();
                self.seq.trunk_mut().buffer_mut()[..hidden]
                    .copy_from_slice(&snapshot.saved_col0_hidden);
                self.seq.trunk_mut().set_valid(pos0, 1);
            } else {
                self.seq.trunk_mut().clear();
            }
            self.seq.draft_mut().clear();
            return Ok(());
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
        self.seq.draft_mut().clear();
        Ok(())
    }

    type Checkpoint = Glm5Checkpoint;

    fn supports_checkpoints(&self, weights: &Self::Weights) -> bool {
        if self.gpu_mode != weights.gpu_trunk().is_some()
            || self.seq.cache().is_gpu_authoritative() != self.gpu_mode
        {
            return false;
        }
        weights.gpu_trunk().is_some() || (!self.accel_state_latched && !weights.has_accel_state())
    }

    fn capture_checkpoint(
        &self,
        weights: &Self::Weights,
        last_trunk_col: Option<usize>,
    ) -> Result<Self::Checkpoint, Self::Error> {
        self.validate_gpu_mode(weights)?;
        let cache = self.seq.cache();
        if cache.poisoned {
            return Err(Glm5RunnerError::CachePoisoned);
        }
        if !self.supports_checkpoints(weights) {
            return Err(Glm5RunnerError::CheckpointUnsupported);
        }
        let n = cache.seq_len;
        if n == 0 {
            return Err(Glm5RunnerError::CheckpointEmpty);
        }
        let pool = cache.config.indexer().pool();
        for slot in &cache.layers {
            if let Glm5LayerSlot::Dsa { mla, indexer } = slot
                && (mla.seq_len() != n
                    || indexer.tokens() != n
                    || indexer.open_len() != n % pool
                    || indexer.pools() != n / pool)
            {
                return Err(Glm5RunnerError::InvalidSnapshot);
            }
        }
        let trunk_stamp = cache
            .trunk_stamp_at(n)
            .ok_or(Glm5RunnerError::InvalidSnapshot)?;
        let mtp_seq_len = cache.mtp_seq_len();
        let mtp_stamp = match mtp_seq_len {
            Some(m) => Some(
                cache
                    .mtp_stamp_at(m)
                    .ok_or(Glm5RunnerError::InvalidSnapshot)?,
            ),
            None => None,
        };
        let mut kda_layers = Vec::with_capacity(cache.config.kda_layer_count());
        let mut dsa_layers = Vec::with_capacity(cache.config.dsa_layer_count());
        if let Some(gpu) = weights.gpu_trunk() {
            let mut kda_dl = Vec::new();
            let mut dsa_dl = Vec::new();
            gpu.download_slot_compact_state(cache.gpu_slot_id(), n, &mut kda_dl, &mut dsa_dl)?;
            for k in kda_dl {
                kda_layers.push(KdaSavedState {
                    conv_windows: k.conv_windows,
                    recurrent_state: k.recurrent_state,
                });
            }
            for (open_rows, pooled_keys, tail_count) in dsa_dl {
                dsa_layers.push(DsaCheckpointIndexer {
                    open_rows,
                    pooled_keys,
                    tail_count,
                });
            }
        } else {
            for slot in &cache.layers {
                match slot {
                    Glm5LayerSlot::Kda(kda) => {
                        let mut conv_windows =
                            vec![0.0_f32; kda.total_conv_len()].into_boxed_slice();
                        let mut recurrent_state =
                            vec![0.0_f32; kda.recurrent_state().len()].into_boxed_slice();
                        kda.write_snapshot(&mut conv_windows, &mut recurrent_state)?;
                        kda_layers.push(KdaSavedState {
                            conv_windows,
                            recurrent_state,
                        });
                    }
                    Glm5LayerSlot::Dsa { indexer, .. } => {
                        dsa_layers.push(DsaCheckpointIndexer {
                            open_rows: indexer.open_raw().to_vec().into_boxed_slice(),
                            pooled_keys: indexer.pooled_raw().to_vec().into_boxed_slice(),
                            tail_count: indexer.open_len(),
                        });
                    }
                }
            }
        }
        let mut saved_hidden = None;
        if let Some(col) = last_trunk_col
            && self.seq.trunk().start_pos().checked_add(col) == Some(n - 1)
            && let Some(hidden) = self.seq.trunk().col(col)
            && cache.has_last_hc_mean
        {
            saved_hidden = Some(SavedGlm5Hidden {
                hidden: hidden.to_vec().into_boxed_slice(),
                hc_mean: cache.last_hc_mean.clone(),
            });
        }
        Ok(Glm5Checkpoint {
            data: std::sync::Arc::new(Glm5CheckpointData {
                seq_len: n,
                mtp_seq_len,
                router_ties: cache.router_ties,
                indexer_cut_ties: cache.indexer_cut_ties,
                kda_layers,
                dsa_layers,
                saved_hidden,
            }),
            cache_id: cache.cache_id,
            trunk_stamp,
            mtp_stamp,
        })
    }

    fn restore_checkpoint(
        &mut self,
        weights: &mut Self::Weights,
        checkpoint: &Self::Checkpoint,
    ) -> Result<(), Self::Error> {
        self.stage_digests.clear();
        if weights.config() != &self.config {
            return Err(Glm5RunnerError::ConfigMismatch);
        }
        self.validate_gpu_mode(weights)?;
        if !self.supports_checkpoints(weights) {
            return Err(Glm5RunnerError::CheckpointUnsupported);
        }
        if self.seq.cache().cache_id != checkpoint.cache_id {
            return Err(Glm5RunnerError::InvalidSnapshot);
        }
        let hidden = self.config.hidden();
        if let Some(saved) = &checkpoint.data.saved_hidden
            && (saved.hidden.len() != hidden || saved.hc_mean.len() != hidden)
        {
            return Err(Glm5RunnerError::InvalidSnapshot);
        }
        let slot_id = self.seq.cache().gpu_slot_id();
        self.seq
            .cache_mut()
            .restore_checkpoint_state(Glm5CheckpointState {
                n: checkpoint.data.seq_len,
                kda_layers: &checkpoint.data.kda_layers,
                dsa_layers: &checkpoint.data.dsa_layers,
                mtp_seq_len: checkpoint.data.mtp_seq_len,
                trunk_stamp: checkpoint.trunk_stamp,
                mtp_stamp: checkpoint.mtp_stamp,
                router_ties: checkpoint.data.router_ties,
                indexer_cut_ties: checkpoint.data.indexer_cut_ties,
                hc_mean: checkpoint
                    .data
                    .saved_hidden
                    .as_ref()
                    .map(|saved| &*saved.hc_mean),
            })?;
        if let Some(gpu) = weights.gpu_trunk_mut() {
            let kda_in: Vec<Glm5TrunkKdaCompact<'_>> = checkpoint
                .data
                .kda_layers
                .iter()
                .map(|k| Glm5TrunkKdaCompact {
                    conv_windows: &k.conv_windows,
                    recurrent_state: &k.recurrent_state,
                })
                .collect();
            let dsa_in: Vec<(&[u16], &[u16], usize)> = checkpoint
                .data
                .dsa_layers
                .iter()
                .map(|d| (&*d.open_rows, &*d.pooled_keys, d.tail_count))
                .collect();
            if let Err(err) =
                gpu.upload_slot_compact_state(slot_id, checkpoint.data.seq_len, &kda_in, &dsa_in)
            {
                self.seq.cache_mut().poisoned = true;
                self.seq.trunk_mut().clear();
                self.seq.draft_mut().clear();
                return Err(err);
            }
        }
        self.seq.draft_mut().clear();
        if let Some(saved) = &checkpoint.data.saved_hidden {
            self.seq.trunk_mut().buffer_mut()[..hidden].copy_from_slice(&saved.hidden);
            self.seq
                .trunk_mut()
                .set_valid(checkpoint.data.seq_len - 1, 1);
        } else {
            self.seq.trunk_mut().clear();
        }
        Ok(())
    }

    fn checkpoint_position(checkpoint: &Self::Checkpoint) -> usize {
        checkpoint.data.seq_len
    }

    fn checkpoint_allocated_bytes(checkpoint: &Self::Checkpoint) -> usize {
        let mut bytes = 0usize;
        for saved in &checkpoint.data.kda_layers {
            bytes = bytes
                .saturating_add(core::mem::size_of_val(&*saved.conv_windows))
                .saturating_add(core::mem::size_of_val(&*saved.recurrent_state));
        }
        for saved in &checkpoint.data.dsa_layers {
            bytes = bytes
                .saturating_add(core::mem::size_of_val(&*saved.open_rows))
                .saturating_add(core::mem::size_of_val(&*saved.pooled_keys));
        }
        if let Some(saved) = &checkpoint.data.saved_hidden {
            bytes = bytes
                .saturating_add(core::mem::size_of_val(&*saved.hidden))
                .saturating_add(core::mem::size_of_val(&*saved.hc_mean));
        }
        bytes
    }

    fn state_serialized_bytes(
        &self,
        weights: &Self::Weights,
        last_trunk_col: Option<usize>,
    ) -> Result<usize, Self::Error> {
        let mut sink = state_io::CountingSink::new();
        self.write_state(weights, last_trunk_col, &mut sink)?;
        Ok(sink.count())
    }

    fn write_state(
        &self,
        weights: &Self::Weights,
        last_trunk_col: Option<usize>,
        dst: &mut dyn std::io::Write,
    ) -> Result<usize, Self::Error> {
        self.validate_gpu_mode(weights)?;
        if !self.supports_checkpoints(weights) {
            return Err(Glm5RunnerError::CheckpointUnsupported);
        }
        let cache = self.seq.cache();
        if cache.poisoned {
            return Err(Glm5RunnerError::CachePoisoned);
        }
        if cache.seq_len == 0 {
            return Err(Glm5RunnerError::CheckpointEmpty);
        }
        let mut w = HashingWriter::new(dst);
        self.write_config_stream(&mut w, state_io::STATE_MAGIC)?;
        self.write_state_body(weights, &mut w, last_trunk_col)?;
        w.finish_trailer()?;
        Ok(w.total_bytes())
    }

    fn read_state(
        &mut self,
        weights: &mut Self::Weights,
        src: &mut dyn std::io::Read,
    ) -> Result<usize, Self::Error> {
        self.validate_gpu_mode(weights)?;
        if !self.supports_checkpoints(weights) {
            return Err(Glm5RunnerError::CheckpointUnsupported);
        }
        let mut r = HashingReader::new(src);
        let mut mutated = false;
        if let Err(err) = self.read_state_body(weights, &mut r, &mut mutated) {
            if mutated {
                // No half-written state may survive: reset the bound conversation clean.
                let _ = self.reset(weights);
            }
            return Err(err);
        }
        Ok(self.seq.cache().seq_len)
    }

    fn rebind_checkpoint(
        &self,
        weights: &Self::Weights,
        checkpoint: &Self::Checkpoint,
    ) -> Result<Self::Checkpoint, Self::Error> {
        if !self.supports_checkpoints(weights) {
            return Err(Glm5RunnerError::CheckpointUnsupported);
        }
        let cache = self.seq.cache();
        if cache.poisoned {
            return Err(Glm5RunnerError::CachePoisoned);
        }
        let n = checkpoint.data.seq_len;
        if n == 0 || n > cache.seq_len {
            return Err(Glm5RunnerError::StateFormat(
                "checkpoint position is outside the bound conversation",
            ));
        }
        if checkpoint.data.mtp_seq_len.is_some() != cache.mtp_mla.is_some() {
            return Err(Glm5RunnerError::StateFormat(
                "checkpoint MTP presence does not match the bound conversation",
            ));
        }
        if let Some(m) = checkpoint.data.mtp_seq_len
            && m > cache.mtp_seq_len().unwrap_or_default()
        {
            return Err(Glm5RunnerError::StateFormat(
                "checkpoint MTP position is outside the bound conversation",
            ));
        }
        Self::validate_checkpoint_geometry(&self.config, &checkpoint.data)?;
        let trunk_stamp = cache.trunk_stamp_at(n).ok_or(Glm5RunnerError::StateFormat(
            "the bound conversation has no write epoch at the checkpoint position",
        ))?;
        let mtp_stamp = match checkpoint.data.mtp_seq_len {
            Some(m) => Some(cache.mtp_stamp_at(m).ok_or(Glm5RunnerError::StateFormat(
                "the bound conversation has no MTP write epoch at the checkpoint position",
            ))?),
            None => None,
        };
        Ok(Glm5Checkpoint {
            data: std::sync::Arc::clone(&checkpoint.data),
            cache_id: cache.cache_id,
            trunk_stamp,
            mtp_stamp,
        })
    }

    fn checkpoint_serialized_bytes(
        &self,
        weights: &Self::Weights,
        checkpoint: &Self::Checkpoint,
    ) -> Result<usize, Self::Error> {
        let mut sink = state_io::CountingSink::new();
        self.write_checkpoint(weights, checkpoint, &mut sink)?;
        Ok(sink.count())
    }

    fn write_checkpoint(
        &self,
        weights: &Self::Weights,
        checkpoint: &Self::Checkpoint,
        dst: &mut dyn std::io::Write,
    ) -> Result<usize, Self::Error> {
        if !self.supports_checkpoints(weights) {
            return Err(Glm5RunnerError::CheckpointUnsupported);
        }
        let mut w = HashingWriter::new(dst);
        self.write_config_stream(&mut w, state_io::CHECKPOINT_MAGIC)?;
        let data = &checkpoint.data;
        state_io::write_len_u64(&mut w, data.seq_len)?;
        match data.mtp_seq_len {
            Some(m) => {
                w.byte(1)?;
                state_io::write_len_u64(&mut w, m)?;
            }
            None => w.byte(0)?,
        }
        w.u64(data.router_ties)?;
        w.u64(data.indexer_cut_ties)?;
        match &data.saved_hidden {
            Some(saved) => {
                w.byte(1)?;
                state_io::write_len_u32(&mut w, saved.hidden.len())?;
                w.f32_slice(&saved.hidden)?;
                state_io::write_len_u32(&mut w, saved.hc_mean.len())?;
                w.f32_slice(&saved.hc_mean)?;
            }
            None => w.byte(0)?,
        }
        // Trunk layers stream in mixer schedule order (KDA and DSA interleaved), matching
        // the reader and the full state stream.
        let mut kda_iter = data.kda_layers.iter();
        let mut dsa_iter = data.dsa_layers.iter();
        for mixer in self.config.spec().mixers() {
            match mixer {
                Glm5Mixer::Kda => {
                    let saved = kda_iter.next().ok_or(Glm5RunnerError::InvalidSnapshot)?;
                    state_io::write_len_u32(&mut w, saved.conv_windows.len())?;
                    w.f32_slice(&saved.conv_windows)?;
                    state_io::write_len_u32(&mut w, saved.recurrent_state.len())?;
                    w.f32_slice(&saved.recurrent_state)?;
                }
                Glm5Mixer::Dsa => {
                    let saved = dsa_iter.next().ok_or(Glm5RunnerError::InvalidSnapshot)?;
                    state_io::write_len_u32(&mut w, saved.open_rows.len())?;
                    w.u16_slice(&saved.open_rows)?;
                    state_io::write_len_u32(&mut w, saved.pooled_keys.len())?;
                    w.u16_slice(&saved.pooled_keys)?;
                    state_io::write_len_u32(&mut w, saved.tail_count)?;
                }
            }
        }
        w.finish_trailer()?;
        Ok(w.total_bytes())
    }

    fn read_checkpoint(
        &self,
        weights: &Self::Weights,
        src: &mut dyn std::io::Read,
    ) -> Result<Self::Checkpoint, Self::Error> {
        if !self.supports_checkpoints(weights) {
            return Err(Glm5RunnerError::CheckpointUnsupported);
        }
        let mut r = HashingReader::new(src);
        self.validate_config_stream(&mut r, state_io::CHECKPOINT_MAGIC)?;
        let n = state_io::read_len_u64(&mut r)?;
        if n == 0 {
            return Err(Glm5RunnerError::StateFormat(
                "checkpoint position must be at least one token",
            ));
        }
        let mtp_seq_len = match r.byte()? {
            0 => None,
            1 => Some(state_io::read_len_u64(&mut r)?),
            _ => {
                return Err(Glm5RunnerError::StateFormat(
                    "checkpoint MTP flag must be 0 or 1",
                ));
            }
        };
        let router_ties = r.u64()?;
        let indexer_cut_ties = r.u64()?;
        let saved_hidden = match r.byte()? {
            0 => None,
            1 => {
                let hidden_len = state_io::read_len_u32(&mut r)?;
                if hidden_len != self.config.hidden() {
                    return Err(Glm5RunnerError::StateFormat(
                        "checkpoint hidden width does not match this runner",
                    ));
                }
                let mut hidden = vec![0.0_f32; hidden_len].into_boxed_slice();
                r.f32_slice_finite(&mut hidden)?;
                let hc_mean_len = state_io::read_len_u32(&mut r)?;
                if hc_mean_len != hidden_len {
                    return Err(Glm5RunnerError::StateFormat(
                        "checkpoint hc_mean width does not match this runner",
                    ));
                }
                let mut hc_mean = vec![0.0_f32; hc_mean_len].into_boxed_slice();
                r.f32_slice_finite(&mut hc_mean)?;
                Some(SavedGlm5Hidden { hidden, hc_mean })
            }
            _ => {
                return Err(Glm5RunnerError::StateFormat(
                    "checkpoint hidden flag must be 0 or 1",
                ));
            }
        };
        let mut kda_layers = Vec::new();
        let mut dsa_layers = Vec::new();
        for mixer in self.config.spec().mixers() {
            match mixer {
                Glm5Mixer::Kda => kda_layers.push(Self::read_kda_layer(&mut r, &self.config, n)?),
                Glm5Mixer::Dsa => {
                    let tail = Self::read_dsa_indexer_tail(&mut r, &self.config, n)?;
                    dsa_layers.push(DsaCheckpointIndexer {
                        open_rows: tail.open_rows,
                        pooled_keys: tail.pooled_keys,
                        tail_count: tail.tail_count,
                    });
                }
            }
        }
        r.finish_trailer()?;
        let data = Glm5CheckpointData {
            seq_len: n,
            mtp_seq_len,
            router_ties,
            indexer_cut_ties,
            kda_layers,
            dsa_layers,
            saved_hidden,
        };
        Self::validate_checkpoint_geometry(&self.config, &data)?;
        let cache = self.seq.cache();
        if cache.poisoned {
            return Err(Glm5RunnerError::CachePoisoned);
        }
        if n == 0 || n > cache.seq_len {
            return Err(Glm5RunnerError::StateFormat(
                "checkpoint position is outside the bound conversation",
            ));
        }
        if mtp_seq_len.is_some() != cache.mtp_mla.is_some() {
            return Err(Glm5RunnerError::StateFormat(
                "checkpoint MTP presence does not match the bound conversation",
            ));
        }
        if let Some(m) = mtp_seq_len
            && m > cache.mtp_seq_len().unwrap_or_default()
        {
            return Err(Glm5RunnerError::StateFormat(
                "checkpoint MTP position is outside the bound conversation",
            ));
        }
        let trunk_stamp = cache.trunk_stamp_at(n).ok_or(Glm5RunnerError::StateFormat(
            "the bound conversation has no write epoch at the checkpoint position",
        ))?;
        let mtp_stamp = match mtp_seq_len {
            Some(m) => Some(cache.mtp_stamp_at(m).ok_or(Glm5RunnerError::StateFormat(
                "the bound conversation has no MTP write epoch at the checkpoint position",
            ))?),
            None => None,
        };
        Ok(Glm5Checkpoint {
            data: std::sync::Arc::new(data),
            cache_id: cache.cache_id,
            trunk_stamp,
            mtp_stamp,
        })
    }
}

impl Glm5Runner {
    /// Writes the stream's opening magic, version, architecture tag, and this runner's
    /// configuration geometry (a reader validates every field against its own config).
    fn write_config_stream(
        &self,
        w: &mut HashingWriter<'_>,
        magic: [u8; 4],
    ) -> std::io::Result<()> {
        w.bytes(&magic[..])?;
        w.u32(state_io::FORMAT_VERSION)?;
        w.u32(state_io::ARCH_GLM5)?;
        let config = &self.config;
        state_io::write_len_u32(w, config.spec().layers())?;
        for &mixer in config.spec().mixers() {
            w.byte(state_io::mixer_tag(mixer))?;
        }
        let kda = config.kda();
        state_io::write_len_u32(w, kda.heads())?;
        state_io::write_len_u32(w, kda.head_dim())?;
        state_io::write_len_u32(w, kda.inner())?;
        state_io::write_len_u32(w, config.mla().latent())?;
        let idx = config.indexer();
        state_io::write_len_u32(w, idx.pool())?;
        state_io::write_len_u32(w, idx.head_dim())?;
        state_io::write_len_u32(w, config.hidden())?;
        state_io::write_len_u32(w, config.vocab_size())?;
        w.byte(u8::from(config.spec().nextn_layers() == 1))?;
        w.byte(state_io::precision_tag(config.cache_precision()))?;
        Ok(())
    }

    /// Validates the stream header (magic, version, architecture, and every configuration
    /// field) against this runner's own configuration before any payload byte is read.
    fn validate_config_stream(
        &self,
        r: &mut HashingReader<'_>,
        expected_magic: [u8; 4],
    ) -> Result<(), Glm5RunnerError> {
        let mut magic = [0_u8; 4];
        r.read_into(&mut magic)?;
        if magic != expected_magic {
            return Err(Glm5RunnerError::StateFormat(
                "stream magic does not match the expected stream kind",
            ));
        }
        let version = r.u32()?;
        if version != state_io::FORMAT_VERSION {
            return Err(Glm5RunnerError::StateFormat(
                "stream format version does not match this build",
            ));
        }
        let arch = r.u32()?;
        if arch != state_io::ARCH_GLM5 {
            return Err(Glm5RunnerError::StateFormat(
                "stream architecture does not match this runner",
            ));
        }
        let config = &self.config;
        let expect_len = |r: &mut HashingReader<'_>,
                          expected: usize,
                          what: &'static str|
         -> Result<(), Glm5RunnerError> {
            let got = state_io::read_len_u32(r)?;
            if got != expected {
                return Err(Glm5RunnerError::StateFormat(what));
            }
            Ok(())
        };
        expect_len(
            r,
            config.spec().layers(),
            "stream layer count does not match this runner",
        )?;
        for &mixer in config.spec().mixers() {
            let tag = r.byte()?;
            if state_io::mixer_from_tag(tag) != Some(mixer) {
                return Err(Glm5RunnerError::StateFormat(
                    "stream mixer schedule does not match this runner",
                ));
            }
        }
        let kda = config.kda();
        expect_len(
            r,
            kda.heads(),
            "stream KDA head count does not match this runner",
        )?;
        expect_len(
            r,
            kda.head_dim(),
            "stream KDA head dimension does not match this runner",
        )?;
        expect_len(
            r,
            kda.inner(),
            "stream KDA inner width does not match this runner",
        )?;
        expect_len(
            r,
            config.mla().latent(),
            "stream MLA latent width does not match this runner",
        )?;
        let idx = config.indexer();
        expect_len(
            r,
            idx.pool(),
            "stream indexer pool size does not match this runner",
        )?;
        expect_len(
            r,
            idx.head_dim(),
            "stream indexer head dimension does not match this runner",
        )?;
        expect_len(
            r,
            config.hidden(),
            "stream hidden size does not match this runner",
        )?;
        expect_len(
            r,
            config.vocab_size(),
            "stream vocabulary size does not match this runner",
        )?;
        let nextn = r.byte()?;
        if nextn != u8::from(config.spec().nextn_layers() == 1) {
            return Err(Glm5RunnerError::StateFormat(
                "stream MTP presence does not match this runner",
            ));
        }
        let precision = r.byte()?;
        if state_io::precision_from_tag(precision) != Some(config.cache_precision()) {
            return Err(Glm5RunnerError::StateFormat(
                "stream KV precision does not match this runner",
            ));
        }
        Ok(())
    }

    /// Writes the bound conversation's full state payload after the header.
    fn write_state_body(
        &self,
        weights: &dyn Glm5WeightProvider,
        w: &mut HashingWriter<'_>,
        last_trunk_col: Option<usize>,
    ) -> Result<(), Glm5RunnerError> {
        let cache = self.seq.cache();
        let n = cache.seq_len;
        state_io::write_len_u64(w, n)?;
        match cache.mtp_seq_len() {
            Some(m) => {
                w.byte(1)?;
                state_io::write_len_u64(w, m)?;
            }
            None => w.byte(0)?,
        }
        w.u64(cache.router_ties)?;
        w.u64(cache.indexer_cut_ties)?;
        if cache.has_last_hc_mean {
            w.byte(1)?;
            w.f32_slice(&cache.last_hc_mean)?;
        } else {
            w.byte(0)?;
        }
        let saved_hidden = last_trunk_col
            .and_then(|col| {
                if self.seq.trunk().start_pos().checked_add(col) == Some(n - 1) {
                    self.seq.trunk().col(col)
                } else {
                    None
                }
            })
            .map(<[f32]>::to_vec);
        match &saved_hidden {
            Some(hidden) => {
                w.byte(1)?;
                state_io::write_len_u32(w, hidden.len())?;
                w.f32_slice(hidden)?;
            }
            None => w.byte(0)?,
        }
        if let Some(gpu) = weights.gpu_trunk() {
            let mut kda_dl = Vec::new();
            let mut dsa_dl = Vec::new();
            gpu.download_slot_full_state(cache.gpu_slot_id(), n, &mut kda_dl, &mut dsa_dl)?;
            let mut kda_iter = kda_dl.iter();
            let mut dsa_iter = dsa_dl.iter();
            for mixer in self.config.spec().mixers() {
                match mixer {
                    Glm5Mixer::Kda => {
                        let k = kda_iter.next().ok_or(Glm5RunnerError::InvalidSnapshot)?;
                        state_io::write_len_u32(w, k.conv_windows.len())?;
                        w.f32_slice(&k.conv_windows)?;
                        state_io::write_len_u32(w, k.recurrent_state.len())?;
                        w.f32_slice(&k.recurrent_state)?;
                    }
                    Glm5Mixer::Dsa => {
                        let (latent, open, pooled, tail) =
                            dsa_iter.next().ok_or(Glm5RunnerError::InvalidSnapshot)?;
                        state_io::write_len_u32(w, latent.len())?;
                        w.u16_slice(latent)?;
                        state_io::write_len_u32(w, open.len())?;
                        w.u16_slice(open)?;
                        state_io::write_len_u32(w, pooled.len())?;
                        w.u16_slice(pooled)?;
                        state_io::write_len_u32(w, *tail)?;
                    }
                }
            }
        } else {
            for slot in &cache.layers {
                match slot {
                    Glm5LayerSlot::Kda(kda) => {
                        let mut conv_windows =
                            vec![0.0_f32; kda.total_conv_len()].into_boxed_slice();
                        let mut recurrent_state =
                            vec![0.0_f32; kda.recurrent_state().len()].into_boxed_slice();
                        kda.write_snapshot(&mut conv_windows, &mut recurrent_state)?;
                        state_io::write_len_u32(w, conv_windows.len())?;
                        w.f32_slice(&conv_windows)?;
                        state_io::write_len_u32(w, recurrent_state.len())?;
                        w.f32_slice(&recurrent_state)?;
                    }
                    Glm5LayerSlot::Dsa { mla, indexer } => {
                        state_io::write_len_u32(w, mla.active_rows().len())?;
                        w.u16_slice(mla.active_rows())?;
                        state_io::write_len_u32(w, indexer.open_raw().len())?;
                        w.u16_slice(indexer.open_raw())?;
                        state_io::write_len_u32(w, indexer.pooled_raw().len())?;
                        w.u16_slice(indexer.pooled_raw())?;
                        state_io::write_len_u32(w, indexer.open_len())?;
                    }
                }
            }
        }
        if let (Some(mtp_mla), Some(mtp_indexer), Some(history)) = (
            &cache.mtp_mla,
            &cache.mtp_indexer,
            &cache.mtp_indexer_history,
        ) {
            let d_idx = self.config.indexer().head_dim();
            let m = mtp_mla.seq_len();
            state_io::write_len_u32(w, mtp_mla.active_rows().len())?;
            w.u16_slice(mtp_mla.active_rows())?;
            state_io::write_len_u32(w, mtp_indexer.open_raw().len())?;
            w.u16_slice(mtp_indexer.open_raw())?;
            state_io::write_len_u32(w, mtp_indexer.pooled_raw().len())?;
            w.u16_slice(mtp_indexer.pooled_raw())?;
            state_io::write_len_u32(w, mtp_indexer.open_len())?;
            let written = m * 2 * d_idx;
            state_io::write_len_u32(w, written)?;
            w.u16_slice(&history.as_slice()[..written])?;
        }
        Ok(())
    }

    /// Reads and commits a full state payload into the bound conversation. Every buffer and
    /// the trailer checksum are validated before `*mutated` flips true, so any framing,
    /// bounds, finiteness, or checksum failure leaves the bound conversation untouched.
    fn read_state_body(
        &mut self,
        weights: &mut dyn Glm5WeightProvider,
        r: &mut HashingReader<'_>,
        mutated: &mut bool,
    ) -> Result<(), Glm5RunnerError> {
        let f16_finite = |s: &[u16]| s.iter().all(|&h| (h & 0x7c00) != 0x7c00);
        self.validate_config_stream(r, state_io::STATE_MAGIC)?;
        let n = state_io::read_len_u64(r)?;
        if n == 0 || n > self.max_seq_len {
            return Err(Glm5RunnerError::StateFormat(
                "stream sequence length is outside this runner's context window",
            ));
        }
        let mtp_seq_len = match r.byte()? {
            0 => None,
            1 => {
                let m = state_io::read_len_u64(r)?;
                if m > n {
                    return Err(Glm5RunnerError::StateFormat(
                        "stream MTP position exceeds the sequence length",
                    ));
                }
                Some(m)
            }
            _ => {
                return Err(Glm5RunnerError::StateFormat(
                    "stream MTP flag must be 0 or 1",
                ));
            }
        };
        if mtp_seq_len.is_some() != self.seq.cache().mtp_mla.is_some() {
            return Err(Glm5RunnerError::StateFormat(
                "stream MTP presence does not match this runner",
            ));
        }
        let router_ties = r.u64()?;
        let indexer_cut_ties = r.u64()?;
        let hidden = self.config.hidden();
        let hc_mean = match r.byte()? {
            0 => None,
            1 => {
                let mut values = vec![0.0_f32; hidden].into_boxed_slice();
                r.f32_slice_finite(&mut values)?;
                Some(values)
            }
            _ => {
                return Err(Glm5RunnerError::StateFormat(
                    "stream hc-mean flag must be 0 or 1",
                ));
            }
        };
        let last_trunk_hidden = match r.byte()? {
            0 => None,
            1 => {
                let len = state_io::read_len_u32(r)?;
                if len != hidden {
                    return Err(Glm5RunnerError::StateFormat(
                        "stream hidden width does not match this runner",
                    ));
                }
                let mut values = vec![0.0_f32; len].into_boxed_slice();
                r.f32_slice_finite(&mut values)?;
                Some(values)
            }
            _ => {
                return Err(Glm5RunnerError::StateFormat(
                    "stream hidden flag must be 0 or 1",
                ));
            }
        };
        let (kda_layers, dsa_layers) = Self::read_trunk_layers(r, &self.config, n)?;
        let mtp_state = if self.seq.cache().mtp_mla.is_some() {
            let m = mtp_seq_len.unwrap_or_default();
            let d_idx = self.config.indexer().head_dim();
            let latent_len = state_io::read_len_u32(r)?;
            let expected_latent = m * self.config.mla().latent();
            if latent_len != expected_latent {
                return Err(Glm5RunnerError::StateFormat(
                    "stream MTP latent length does not match this runner",
                ));
            }
            let mut latent_rows = vec![0_u16; latent_len].into_boxed_slice();
            r.u16_slice(&mut latent_rows)?;
            if !f16_finite(&latent_rows) {
                return Err(Glm5RunnerError::StateFormat(
                    "non-finite f16 in MTP latent stream",
                ));
            }
            let tail = Self::read_dsa_indexer_tail(r, &self.config, m)?;
            let open_rows = tail.open_rows;
            let pooled_keys = tail.pooled_keys;
            let hist_len = state_io::read_len_u32(r)?;
            if hist_len != m * 2 * d_idx {
                return Err(Glm5RunnerError::StateFormat(
                    "stream MTP indexer history length does not match this runner",
                ));
            }
            let mut history_data = vec![0_u16; hist_len].into_boxed_slice();
            r.u16_slice(&mut history_data)?;
            if !f16_finite(&history_data) {
                return Err(Glm5RunnerError::StateFormat(
                    "non-finite f16 in MTP indexer history stream",
                ));
            }
            Some((latent_rows, open_rows, pooled_keys, history_data))
        } else {
            None
        };
        r.finish_trailer()?;
        // Payload and trailer verified: commit atomically.
        *mutated = true;
        self.seq.cache_mut().poisoned = true;
        let idx_spec = self.config.indexer();
        if let Some(gpu) = weights.gpu_trunk_mut() {
            let slot_id = self.seq.cache().gpu_slot_id();
            let pool = idx_spec.pool();
            let kda_in: Vec<Glm5TrunkKdaCompact<'_>> = kda_layers
                .iter()
                .map(|k| Glm5TrunkKdaCompact {
                    conv_windows: &k.conv_windows,
                    recurrent_state: &k.recurrent_state,
                })
                .collect();
            let dsa_in: Vec<Glm5TrunkDsaFullUpload<'_>> = dsa_layers
                .iter()
                .map(|d| Glm5TrunkDsaFullUpload {
                    latent_rows: &d.latent_rows,
                    open_rows: &d.open_rows,
                    pooled_keys: &d.pooled_keys,
                    tail_count: n % pool,
                })
                .collect();
            gpu.upload_slot_full_state(slot_id, n, &kda_in, &dsa_in)?;
        } else {
            let mut kda_i = 0usize;
            let mut dsa_i = 0usize;
            for slot in &mut self.seq.cache_mut().layers {
                match slot {
                    Glm5LayerSlot::Kda(kda) => {
                        let saved = &kda_layers[kda_i];
                        kda.restore_snapshot(&saved.conv_windows, &saved.recurrent_state)?;
                        kda_i += 1;
                    }
                    Glm5LayerSlot::Dsa { mla, indexer } => {
                        let saved = &dsa_layers[dsa_i];
                        mla.restore_rows(&saved.latent_rows, n)?;
                        indexer.restore_raw(&idx_spec, &saved.open_rows, &saved.pooled_keys)?;
                        dsa_i += 1;
                    }
                }
            }
        }
        let cache = self.seq.cache_mut();
        if let (Some(mtp_mla), Some(mtp_indexer), Some(history), Some(mtp)) = (
            cache.mtp_mla.as_mut(),
            cache.mtp_indexer.as_mut(),
            cache.mtp_indexer_history.as_mut(),
            &mtp_state,
        ) {
            let (latent_rows, open_rows, pooled_keys, history_data) = mtp;
            mtp_mla.restore_rows(latent_rows, mtp_seq_len.unwrap_or_default())?;
            mtp_indexer
                .restore_raw(&idx_spec, open_rows, pooled_keys)
                .map_err(Glm5RunnerError::Indexer)?;
            let d_idx = self.config.indexer().head_dim();
            let m = mtp_seq_len.unwrap_or_default();
            // Auto-commit: the restored history span's backing exists before the copy.
            history
                .commit_to(m * 2 * d_idx)
                .map_err(CacheError::Elastic)?;
            history.as_mut_slice()[..m * 2 * d_idx].copy_from_slice(history_data);
            history.as_mut_slice()[m * 2 * d_idx..].fill(0);
        }
        cache.seq_len = n;
        cache.router_ties = router_ties;
        cache.indexer_cut_ties = indexer_cut_ties;
        match hc_mean {
            Some(values) => {
                cache.last_hc_mean.copy_from_slice(&values);
                cache.has_last_hc_mean = true;
            }
            None => {
                cache.last_hc_mean.fill(0.0);
                cache.has_last_hc_mean = false;
            }
        }
        cache.trunk_epochs.reset();
        cache.trunk_epochs.record_advance(n);
        cache.mtp_epochs.reset();
        if let Some(m) = mtp_seq_len
            && m > 0
        {
            cache.mtp_epochs.record_advance(m);
        }
        cache.poisoned = false;
        cache.generation = cache.generation.wrapping_add(1);
        self.stage_digests.clear();
        self.accel_state_latched = false;
        self.seq.draft_mut().clear();
        if let Some(saved) = last_trunk_hidden {
            self.seq.trunk_mut().buffer_mut()[..hidden].copy_from_slice(&saved);
            self.seq.trunk_mut().set_valid(n - 1, 1);
        } else {
            self.seq.trunk_mut().clear();
        }
        Ok(())
    }

    /// Reads one KDA layer's `(conv_windows, recurrent_state)` pair, validating lengths,
    /// finiteness, and unwritten conv-tap zeroes at boundary `n` before returning.
    fn read_kda_layer(
        r: &mut HashingReader<'_>,
        config: &Glm5Config,
        n: usize,
    ) -> Result<KdaSavedState, Glm5RunnerError> {
        let kda_spec = config.kda();
        let w_len = KDA_CONV_KERNEL - 1;
        let expected_conv = 3usize
            .checked_mul(w_len)
            .and_then(|v| v.checked_mul(kda_spec.inner()))
            .ok_or(CacheError::CapacityOverflow)?;
        let expected_rec = kda_spec
            .heads()
            .checked_mul(kda_spec.head_dim())
            .and_then(|v| v.checked_mul(kda_spec.head_dim()))
            .ok_or(CacheError::CapacityOverflow)?;
        let conv_len = state_io::read_len_u32(r)?;
        if conv_len != expected_conv {
            return Err(Glm5RunnerError::StateFormat(
                "stream KDA conv-window length does not match this runner",
            ));
        }
        let mut conv_windows = vec![0.0_f32; conv_len].into_boxed_slice();
        r.f32_slice_finite(&mut conv_windows)?;
        let unwritten = w_len.saturating_sub(n);
        if unwritten > 0
            && conv_windows
                .chunks_exact(w_len)
                .any(|win| win[..unwritten].iter().any(|v| v.to_bits() != 0))
        {
            return Err(Glm5RunnerError::StateFormat(
                "stream KDA conv window carries non-zero unwritten taps",
            ));
        }
        let rec_len = state_io::read_len_u32(r)?;
        if rec_len != expected_rec {
            return Err(Glm5RunnerError::StateFormat(
                "stream KDA recurrent-state length does not match this runner",
            ));
        }
        let mut recurrent_state = vec![0.0_f32; rec_len].into_boxed_slice();
        r.f32_slice_finite(&mut recurrent_state)?;
        Ok(KdaSavedState {
            conv_windows,
            recurrent_state,
        })
    }

    /// Reads every trunk layer's state in mixer schedule order (KDA and DSA interleaved the
    /// way the cache stacks them), for the full state stream.
    fn read_trunk_layers(
        r: &mut HashingReader<'_>,
        config: &Glm5Config,
        n: usize,
    ) -> Result<(Vec<KdaSavedState>, Vec<Glm5DsaFullState>), Glm5RunnerError> {
        let mut kda_layers = Vec::new();
        let mut dsa_layers = Vec::new();
        for mixer in config.spec().mixers() {
            match mixer {
                Glm5Mixer::Kda => kda_layers.push(Self::read_kda_layer(r, config, n)?),
                Glm5Mixer::Dsa => {
                    let latent_len = state_io::read_len_u32(r)?;
                    let expected_latent = n
                        .checked_mul(config.mla().latent())
                        .ok_or(CacheError::CapacityOverflow)?;
                    if latent_len != expected_latent {
                        return Err(Glm5RunnerError::StateFormat(
                            "stream MLA latent length does not match this runner",
                        ));
                    }
                    let mut latent_rows = vec![0_u16; latent_len].into_boxed_slice();
                    r.u16_slice(&mut latent_rows)?;
                    if !latent_rows.iter().all(|&h| (h & 0x7c00) != 0x7c00) {
                        return Err(Glm5RunnerError::StateFormat(
                            "non-finite f16 in MLA latent stream",
                        ));
                    }
                    let tail = Self::read_dsa_indexer_tail(r, config, n)?;
                    dsa_layers.push(Glm5DsaFullState {
                        latent_rows,
                        open_rows: tail.open_rows,
                        pooled_keys: tail.pooled_keys,
                    });
                }
            }
        }
        Ok((kda_layers, dsa_layers))
    }

    /// Reads one DSA indexer's open-pool rows, pooled keys, and tail count at boundary `n`.
    fn read_dsa_indexer_tail(
        r: &mut HashingReader<'_>,
        config: &Glm5Config,
        n: usize,
    ) -> Result<DsaIndexerTail, Glm5RunnerError> {
        let idx_spec = config.indexer();
        let pool = idx_spec.pool();
        let d_idx = idx_spec.head_dim();
        let open_len = state_io::read_len_u32(r)?;
        let expected_open = (n % pool)
            .checked_mul(2 * d_idx)
            .ok_or(CacheError::CapacityOverflow)?;
        if open_len != expected_open {
            return Err(Glm5RunnerError::StateFormat(
                "stream indexer open-pool length does not match this runner",
            ));
        }
        let mut open_rows = vec![0_u16; open_len].into_boxed_slice();
        r.u16_slice(&mut open_rows)?;
        if !open_rows.iter().all(|&h| (h & 0x7c00) != 0x7c00) {
            return Err(Glm5RunnerError::StateFormat(
                "non-finite f16 in indexer open-pool stream",
            ));
        }
        let pooled_len = state_io::read_len_u32(r)?;
        let expected_pooled = (n / pool)
            .checked_mul(d_idx)
            .ok_or(CacheError::CapacityOverflow)?;
        if pooled_len != expected_pooled {
            return Err(Glm5RunnerError::StateFormat(
                "stream indexer pooled-key length does not match this runner",
            ));
        }
        let mut pooled_keys = vec![0_u16; pooled_len].into_boxed_slice();
        r.u16_slice(&mut pooled_keys)?;
        if !pooled_keys.iter().all(|&h| (h & 0x7c00) != 0x7c00) {
            return Err(Glm5RunnerError::StateFormat(
                "non-finite f16 in indexer pooled-key stream",
            ));
        }
        let tail_count = state_io::read_len_u32(r)?;
        if tail_count != n % pool {
            return Err(Glm5RunnerError::StateFormat(
                "stream indexer tail count does not match the sequence length",
            ));
        }
        Ok(DsaIndexerTail {
            open_rows,
            pooled_keys,
            tail_count,
        })
    }

    /// Validates a checkpoint payload's geometry against `config`.
    fn validate_checkpoint_geometry(
        config: &Glm5Config,
        data: &Glm5CheckpointData,
    ) -> Result<(), Glm5RunnerError> {
        if data.seq_len == 0 {
            return Err(Glm5RunnerError::StateFormat(
                "checkpoint position must be at least one token",
            ));
        }
        if data.kda_layers.len() != config.kda_layer_count()
            || data.dsa_layers.len() != config.dsa_layer_count()
        {
            return Err(Glm5RunnerError::StateFormat(
                "checkpoint layer counts do not match this runner",
            ));
        }
        let kda_spec = config.kda();
        let expected_conv = 3usize
            .checked_mul(KDA_CONV_KERNEL - 1)
            .and_then(|n| n.checked_mul(kda_spec.inner()))
            .ok_or(CacheError::CapacityOverflow)?;
        let expected_rec = kda_spec
            .heads()
            .checked_mul(kda_spec.head_dim())
            .and_then(|n| n.checked_mul(kda_spec.head_dim()))
            .ok_or(CacheError::CapacityOverflow)?;
        for saved in &data.kda_layers {
            if saved.conv_windows.len() != expected_conv
                || saved.recurrent_state.len() != expected_rec
            {
                return Err(Glm5RunnerError::StateFormat(
                    "checkpoint KDA geometry does not match this runner",
                ));
            }
        }
        let d_idx = config.indexer().head_dim();
        let pool = config.indexer().pool();
        for saved in &data.dsa_layers {
            if saved.open_rows.len() != (data.seq_len % pool) * 2 * d_idx
                || saved.pooled_keys.len() != (data.seq_len / pool) * d_idx
                || saved.tail_count != data.seq_len % pool
            {
                return Err(Glm5RunnerError::StateFormat(
                    "checkpoint DSA indexer geometry does not match this runner",
                ));
            }
        }
        if let Some(saved) = &data.saved_hidden
            && (saved.hidden.len() != config.hidden() || saved.hc_mean.len() != config.hidden())
        {
            return Err(Glm5RunnerError::StateFormat(
                "checkpoint hidden width does not match this runner",
            ));
        }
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
    use fwe_core::splitmix64::SplitMix64;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn make_q8_matrix(rows: usize, cols: usize, seed: u64) -> Result<Box<[u8]>, QuantError> {
        let blocks_per_row = cols / QK8_0;
        let mut out = vec![0_u8; rows * blocks_per_row * Q8_0_BLOCK_BYTES];
        let mut rng = SplitMix64::new(seed ^ 0x9e37_79b9_7f4a_7c15);
        let mut block = [0.0_f32; QK8_0];
        let scale = 1.0 / (cols as f32).sqrt();
        for b in 0..(rows * blocks_per_row) {
            for val in &mut block {
                let unit = ((rng.next_u64() >> 40) as f32) / ((1_u32 << 24) as f32) - 0.5;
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
        let mut rng = SplitMix64::new(seed ^ 0xd1b5_4a32_d192_ed03);
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            let t = ((rng.next_u64() >> 40) as f32) / ((1_u32 << 24) as f32);
            v.push(lo + (hi - lo) * t);
        }
        v.into_boxed_slice()
    }

    pub(super) fn tiny_test_config(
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

    /// One access to a trunk layer's weights, in call order.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum WeightEvent {
        /// [`Glm5WeightProvider::trunk_layer_and_ops`] handed out the layer's weights.
        Read(usize),
        /// [`Glm5WeightProvider::release_layer_weights`] was called for the layer.
        Release(usize),
    }

    pub(super) struct SyntheticGlm5Weights {
        config: Glm5Config,
        threads: NonZeroUsize,
        ops: TestMatrixOps,
        pub(super) accel_state: bool,
        fail_on_reset_accel: bool,
        reset_accel_calls: usize,
        fail_on_embed_token: Option<u32>,
        fail_on_lm_head: bool,
        fail_on_layer: Option<usize>,
        override_dense_ffn: Option<DenseOverride>,
        weight_events: Vec<WeightEvent>,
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
    }

    impl SyntheticGlm5Weights {
        pub(super) fn new(config: Glm5Config) -> Result<Self, Box<dyn std::error::Error>> {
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
                weight_events: Vec::new(),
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
            self.weight_events.push(WeightEvent::Read(layer));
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

        fn release_layer_weights(&mut self, layer: usize) -> Result<(), Glm5RunnerError> {
            self.weight_events.push(WeightEvent::Release(layer));
            Ok(())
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
    fn elastic_backing_matches_eager_bit_for_bit_across_the_sequence_lifecycle()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_test_config(4, 2, 0)?;
        let mut eager_w = SyntheticGlm5Weights::new(cfg.clone())?;
        let mut elastic_w = SyntheticGlm5Weights::new(cfg.clone())?;
        let mut eager = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut elastic = Glm5Runner::new_boxed_with_allocator(
            cfg,
            64,
            KvPrecision::F16,
            std::sync::Arc::new(fwe_core::elastic::ElasticHeapAllocator),
        )?;
        assert_eq!(elastic.committed_kv_bytes(), 0);
        assert!(elastic.kv_bytes_per_cell() > 0);

        let tokens = [5_u32, 9, 2, 11, 14, 7, 3, 19, 21];
        let mut eager_logits = Vec::new();
        let mut elastic_logits = Vec::new();
        for (i, &tok) in tokens.iter().enumerate() {
            let e = eager.forward_columns(&mut eager_w, &[tok])?.to_vec();
            let l = elastic.forward_columns(&mut elastic_w, &[tok])?.to_vec();
            if i % 3 == 2 {
                eager_logits.extend_from_slice(&e);
                elastic_logits.extend_from_slice(&l);
            }
        }
        assert_eq!(eager_logits, elastic_logits);
        assert!(elastic.committed_kv_bytes() > 0);

        elastic.reserve_kv_cells(64)?;
        let reserved = elastic.committed_kv_bytes();
        // Shrinking to `0` while `tokens.len() == 9` must clamp `MlaLatentBuffer` and
        // `KpoolIndexerCache` to the active cursor so subsequent decode steps remain valid.
        elastic.shrink_kv_cells(0)?;
        assert!(elastic.committed_kv_bytes() > 0);
        assert!(elastic.committed_kv_bytes() < reserved);

        let mut eager_tail = Vec::new();
        let mut elastic_tail = Vec::new();
        for &tok in &[8_u32, 13, 4] {
            eager_tail.extend_from_slice(eager.forward_columns(&mut eager_w, &[tok])?);
            elastic_tail.extend_from_slice(elastic.forward_columns(&mut elastic_w, &[tok])?);
        }
        assert_eq!(eager_tail, elastic_tail);

        elastic.reset(&mut elastic_w)?;
        elastic.shrink_kv_cells(0)?;
        assert_eq!(elastic.committed_kv_bytes(), 0);

        // With MTP enabled (`num_nextn_predict_layers = 1`), `kv_bytes_per_cell()` must
        // match `committed_kv_bytes() / GLM5_KV_PAD` exactly at the `GLM5_KV_PAD` boundary
        // (including `mtp_indexer_history`), and `shrink_kv_cells(0)` past `GLM5_KV_PAD`
        // active tokens (`261 > 256`) must clamp both `MlaLatentBuffer` (`512` padded cells,
        // not `256`) and `mtp_indexer_history` (`261` rows) to the live cursor.
        let cfg_mtp = tiny_test_config(4, 2, 1)?;
        let mut mtp_cache = Glm5Cache::new_boxed_with_allocator(
            cfg_mtp.clone(),
            2 * GLM5_KV_PAD,
            KvPrecision::F16,
            &fwe_core::elastic::ElasticHeapAllocator,
        )?;
        assert_eq!(mtp_cache.committed_kv_bytes(), 0);
        mtp_cache.reserve_kv_cells(GLM5_KV_PAD)?;
        assert_eq!(
            mtp_cache.committed_kv_bytes(),
            GLM5_KV_PAD * mtp_cache.kv_bytes_per_cell(),
            "Glm5 kv_bytes_per_cell must account for trunk DSA + MTP MLA, indexer, and NextN history"
        );
        let d = cfg_mtp.indexer().head_dim();
        let latent = cfg_mtp.mla().latent();
        let active_mtp = GLM5_KV_PAD + 5;
        for t in 0..active_mtp {
            let lat = vec![0.05 * ((t % 17) as f32 + 1.0); latent];
            mtp_cache
                .mtp_mla
                .as_mut()
                .ok_or("missing mtp_mla")?
                .push_latent(&lat)?;
            let hist = mtp_cache
                .mtp_indexer_history
                .as_mut()
                .ok_or("missing mtp_indexer_history")?;
            hist.commit_to((t + 1) * 2 * d)?;
            hist.as_mut_slice()[t * 2 * d..(t + 1) * 2 * d].fill(7);
        }
        mtp_cache.shrink_kv_cells(0)?;
        assert_eq!(
            mtp_cache
                .mtp_indexer_history
                .as_ref()
                .ok_or("missing mtp_indexer_history")?
                .committed_len(),
            active_mtp * 2 * d,
            "shrink_kv_cells(0) must clamp NextN history to active mtp_mla seq_len"
        );
        assert_eq!(
            mtp_cache
                .mtp_mla
                .as_ref()
                .ok_or("missing mtp_mla")?
                .active_rows()
                .len(),
            active_mtp * latent,
            "shrink_kv_cells(0) past GLM5_KV_PAD must clamp MlaLatentBuffer above 256 cells"
        );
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
            hist.commit_to((t + 1) * 2 * d).map_err(|e| e.to_string())?;
            let hist_rows = hist.as_mut_slice();
            for (dst, &v) in hist_rows[t * 2 * d..t * 2 * d + d].iter_mut().zip(&key) {
                *dst = fwe_core::quant::f32_to_f16(v);
            }
            for (dst, &v) in hist_rows[t * 2 * d + d..(t + 1) * 2 * d]
                .iter_mut()
                .zip(&gate)
            {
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
    fn glm5_release_layer_weights_hint_follows_each_trunk_pass_in_layer_order() -> TestResult {
        // 4 layers (3 KDA + 1 DSA), `dense_lead = 1` so layer 0 is dense and the rest are MoE. A
        // trunk pass reads every layer once, in order, and delivers the release hint right after
        // that layer's read. A single-column step and a multi-column prefill chunk are one pass
        // each; a speculative verify batch runs one pass per column.
        let cfg = tiny_test_config(4, 1, 0)?;
        let num_layers = cfg.spec().layers();
        let mut weights = SyntheticGlm5Weights::new(cfg.clone())?;
        let mut runner = Glm5Runner::new_boxed(cfg, 64, KvPrecision::F16)?;
        let passes = |count: usize| -> Vec<WeightEvent> {
            (0..count)
                .flat_map(|_| {
                    (0..num_layers)
                        .flat_map(|layer| [WeightEvent::Read(layer), WeightEvent::Release(layer)])
                })
                .collect()
        };

        let _ = runner.forward_columns(&mut weights, &[3])?;
        assert_eq!(weights.weight_events, passes(1), "single-column step");

        weights.weight_events.clear();
        let _ = runner.forward_prefill_chunk(&mut weights, &[5, 6, 7], false)?;
        assert_eq!(
            weights.weight_events,
            passes(1),
            "multi-column prefill chunk"
        );

        weights.weight_events.clear();
        let mut snapshot = runner.allocate_trunk_snapshot()?;
        runner.forward_verify_batch(&mut weights, &[9, 10, 11, 12], &mut snapshot)?;
        assert_eq!(
            weights.weight_events,
            passes(4),
            "speculative verify batch runs one pass per column"
        );
        Ok(())
    }

    #[test]
    fn glm5_forward_decode_batch_matches_solo_at_mixed_depths_and_guards() -> TestResult {
        let cfg = tiny_test_config(4, 1, 0)?;
        let vocab = cfg.vocab_size();
        let prompts: &[&[u32]] = &[&[1, 3], &[2, 4, 6, 8, 10], &[5, 7, 9]];
        let step = [11u32, 12, 13];

        let mut solo_logits: Vec<Vec<f32>> = Vec::with_capacity(3);
        for (s, &prompt) in prompts.iter().enumerate() {
            let mut w = SyntheticGlm5Weights::new(cfg.clone())?;
            let mut r = Glm5Runner::new_boxed(cfg.clone(), 32, KvPrecision::F16)?;
            let _ = r.forward_prefill_chunk(&mut w, prompt, false)?;
            solo_logits.push(r.forward_columns(&mut w, &[step[s]])?.to_vec());
        }

        let mut weights = SyntheticGlm5Weights::new(cfg.clone())?;
        let mut runner = Glm5Runner::new_boxed(cfg.clone(), 32, KvPrecision::F16)?;
        let mut others = [runner.new_sequence()?, runner.new_sequence()?];
        let _ = runner.forward_prefill_chunk(&mut weights, prompts[0], false)?;
        for s in 1..3 {
            runner.swap_sequence(&mut others[s - 1])?;
            let _ = runner.forward_prefill_chunk(&mut weights, prompts[s], false)?;
            runner.swap_sequence(&mut others[s - 1])?;
        }

        let out = runner
            .forward_decode_batch(&mut weights, &mut others, &step)?
            .to_vec();
        assert_eq!(out.len(), 3 * vocab);
        for (s, want) in solo_logits.iter().enumerate() {
            let got = &out[s * vocab..(s + 1) * vocab];
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "GLM5 seq={s} idx={i}");
            }
        }
        assert_eq!(runner.trunk_position(), prompts[0].len() + 1);
        assert_eq!(others[0].cache().seq_len(), prompts[1].len() + 1);
        assert_eq!(others[1].cache().seq_len(), prompts[2].len() + 1);

        assert_eq!(
            runner
                .forward_decode_batch(&mut weights, &mut [], &[4])?
                .len(),
            vocab
        );
        assert_eq!(
            runner.forward_decode_batch(&mut weights, &mut [], &[]),
            Err(Glm5RunnerError::EmptyTokenBatch)
        );
        assert_eq!(
            runner.forward_decode_batch(&mut weights, &mut others[..1], &[1, 2, 3]),
            Err(Glm5RunnerError::DecodeBatchSequenceMismatch { seqs: 2, tokens: 3 })
        );
        let other_runner = Glm5Runner::new_boxed(cfg, 32, KvPrecision::F16)?;
        let mut foreign = [other_runner.new_sequence()?];
        assert_eq!(
            runner.forward_decode_batch(&mut weights, &mut foreign, &[1, 2]),
            Err(Glm5RunnerError::SequenceFamilyMismatch)
        );
        weights.accel_state = true;
        assert_eq!(
            runner.forward_decode_batch(&mut weights, &mut others[..1], &[1, 2]),
            Err(Glm5RunnerError::SequenceSwapUnsupportedWithAccelState)
        );
        weights.accel_state = false;

        let mut bystander = runner.new_sequence()?;
        weights.fail_on_embed_token = Some(29);
        assert!(
            runner
                .forward_decode_batch(&mut weights, &mut others, &[14, 15, 29])
                .is_err()
        );
        assert!(
            runner.cache().is_poisoned(),
            "primary column 0 must be poisoned when column 2 fails"
        );
        assert!(
            others[0].cache().is_poisoned(),
            "already-advanced non-primary column 1 must be poisoned when column 2 fails"
        );
        assert!(others[1].cache().is_poisoned());
        assert!(!bystander.cache().is_poisoned());
        runner.swap_sequence(&mut bystander)?;
        assert!(!runner.cache().is_poisoned());
        assert!(bystander.cache().is_poisoned());
        Ok(())
    }
}

#[cfg(test)]
mod checkpoint_tests {
    use super::tests::{SyntheticGlm5Weights, tiny_test_config};
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn greedy_argmax(logits: &[f32]) -> Result<u32, Box<dyn std::error::Error>> {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if !v.is_finite() {
                return Err(format!("non-finite logit at {i}").into());
            }
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        Ok(u32::try_from(best_idx)?)
    }

    /// Prefills `prompt` in `chunk_len`-token chunks and greedily decodes `decode_count`
    /// tokens, returning the decoded ids.
    fn run_prompt_and_decode(
        runner: &mut Glm5Runner,
        weights: &mut SyntheticGlm5Weights,
        prompt: &[u32],
        chunk_len: usize,
        decode_count: usize,
    ) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        let mut ids = Vec::with_capacity(decode_count);
        let mut logits: Vec<f32> = Vec::new();
        for (ci, chunk) in prompt.chunks(chunk_len).enumerate() {
            let is_last = (ci + 1) * chunk_len >= prompt.len();
            if let Some(l) = runner
                .forward_prefill_chunk(weights, chunk, is_last)?
                .map(<[f32]>::to_vec)
            {
                logits = l;
            }
        }
        let mut cur = greedy_argmax(&logits)?;
        for _ in 0..decode_count {
            ids.push(cur);
            logits = runner.forward_columns(weights, &[cur])?.to_vec();
            cur = greedy_argmax(&logits)?;
        }
        Ok(ids)
    }

    #[test]
    fn glm5_checkpoint_restore_across_pool_boundaries_matches_cold_run() -> TestResult {
        let cfg = tiny_test_config(12, 2, 0)?;
        let prompt: Vec<u32> = (0..40u32).map(|i| (i * 7 + 3) % 60).collect();

        // Uninterrupted cold run across several 4-token DSA pool boundaries.
        let mut weights = SyntheticGlm5Weights::new(cfg.clone())?;
        let mut cold = Glm5Runner::new_boxed(cfg.clone(), 128, KvPrecision::F16)?;
        let want_ids = run_prompt_and_decode(&mut cold, &mut weights, &prompt, 7, 8)?;

        // Checkpointed run: prefill 35 tokens (phase 35 % 4 = 3) in ragged chunks, capture,
        // diverge past several pool closures, restore, then decode.
        let mut weights2 = SyntheticGlm5Weights::new(cfg.clone())?;
        let mut ckpt_runner = Glm5Runner::new_boxed(cfg.clone(), 128, KvPrecision::F16)?;
        let n = 35usize;
        let mut logits: Vec<f32> = Vec::new();
        for chunk in prompt[..n].chunks(11) {
            if let Some(l) = ckpt_runner
                .forward_prefill_chunk(&mut weights2, chunk, false)?
                .map(<[f32]>::to_vec)
            {
                logits = l;
            }
        }
        let _ = logits;
        assert_eq!(ckpt_runner.trunk_position(), n);
        assert!(ckpt_runner.supports_checkpoints(&weights2));
        let checkpoint = ckpt_runner.capture_checkpoint(&weights2, Some(1))?;
        assert_eq!(Glm5Runner::checkpoint_position(&checkpoint), n);
        // The DSA indexer state is compact: sized to the exact boundary, not the cache cap.
        assert!(Glm5Runner::checkpoint_allocated_bytes(&checkpoint) > 0);
        let dsa_pooled_bytes: usize = checkpoint
            .data
            .dsa_layers
            .iter()
            .map(|d| core::mem::size_of_val(&*d.pooled_keys))
            .sum();
        let d_idx = cfg.indexer().head_dim();
        let dsa_layers = cfg.dsa_layer_count();
        assert_eq!(
            dsa_pooled_bytes,
            (n / 4) * d_idx * 2 * dsa_layers,
            "pooled keys are sized to N / pool, not max_seq_len / pool"
        );

        let junk: Vec<u32> = [1u32, 2, 3, 4, 5].to_vec();
        let _ = ckpt_runner.forward_columns(&mut weights2, &junk)?;
        assert_eq!(ckpt_runner.trunk_position(), n + 5);
        ckpt_runner.restore_checkpoint(&mut weights2, &checkpoint)?;
        assert_eq!(ckpt_runner.trunk_position(), n);
        assert!(
            ckpt_runner.trunk_hidden_col(0).is_some(),
            "the restored hidden column continues the checkpoint's last position"
        );
        let got_ids = run_prompt_and_decode(&mut ckpt_runner, &mut weights2, &prompt[n..], 11, 8)?;
        assert_eq!(
            got_ids, want_ids,
            "restored ids match the uninterrupted run"
        );
        Ok(())
    }

    #[test]
    fn glm5_checkpoint_rejects_empty_and_accelerated_state() -> TestResult {
        let cfg = tiny_test_config(8, 2, 0)?;
        let mut weights = SyntheticGlm5Weights::new(cfg.clone())?;
        let mut runner = Glm5Runner::new_boxed(cfg, 64, KvPrecision::F16)?;
        assert!(matches!(
            runner.capture_checkpoint(&weights, None),
            Err(Glm5RunnerError::CheckpointEmpty)
        ));
        let _ = runner.forward_columns(&mut weights, &[3])?;
        weights.accel_state = true;
        assert!(!runner.supports_checkpoints(&weights));
        assert!(matches!(
            runner.capture_checkpoint(&weights, None),
            Err(Glm5RunnerError::CheckpointUnsupported)
        ));
        weights.accel_state = false;
        let checkpoint = runner.capture_checkpoint(&weights, None)?;
        assert!(checkpoint.data.saved_hidden.is_none(), "no column named");
        weights.accel_state = true;
        assert!(matches!(
            runner.restore_checkpoint(&mut weights, &checkpoint),
            Err(Glm5RunnerError::CheckpointUnsupported)
        ));
        weights.accel_state = false;

        // `router_ties`, `indexer_cut_ties`, and `last_hc_mean` round-trip across capture/restore,
        // and both `restore_checkpoint` and `restore_trunk` invalidate checkpoints above a rewritten
        // rewind point.
        runner.seq.cache_mut().router_ties = 17;
        runner.seq.cache_mut().indexer_cut_ties = 9;
        let expected_hc_mean = runner.cache().last_hc_mean.clone();
        assert!(runner.cache().has_last_hc_mean);
        let ckpt_with_hidden = runner.capture_checkpoint(&weights, Some(0))?;
        let _ = runner.forward_columns(&mut weights, &[4, 5])?; // seq_len = 3
        runner.seq.cache_mut().router_ties = 99;
        runner.seq.cache_mut().indexer_cut_ties = 88;
        let ckpt_at_3 = runner.capture_checkpoint(&weights, None)?;
        runner.restore_checkpoint(&mut weights, &ckpt_with_hidden)?;
        assert_eq!(runner.trunk_position(), 1);
        assert_eq!(runner.selection_ties(), (17, 9));
        assert!(runner.cache().has_last_hc_mean);
        assert_eq!(runner.cache().last_hc_mean, expected_hc_mean);

        // Rewriting past position 1 invalidates `ckpt_at_3`; rewinding via `restore_trunk` and
        // rewriting also invalidates a checkpoint captured above the `restore_trunk` target.
        let _ = runner.forward_columns(&mut weights, &[21, 22])?; // seq_len = 3 (new epoch)
        assert_eq!(
            runner.restore_checkpoint(&mut weights, &ckpt_at_3),
            Err(Glm5RunnerError::CheckpointStale)
        );
        let mut snap = runner.allocate_trunk_snapshot()?;
        runner.forward_verify_batch(&mut weights, &[23, 24, 25], &mut snap)?; // snap = 4, seq = 6
        let ckpt_at_6 = runner.capture_checkpoint(&weights, None)?;
        runner.restore_trunk(&mut weights, &snap)?; // rewind 6 -> 4
        let _ = runner.forward_columns(&mut weights, &[26, 27])?; // rewrite 4 -> 6
        assert_eq!(
            runner.restore_checkpoint(&mut weights, &ckpt_at_6),
            Err(Glm5RunnerError::CheckpointStale)
        );
        runner.restore_checkpoint(&mut weights, &checkpoint)?;
        assert_eq!(runner.trunk_position(), 1);
        assert!(!runner.cache().has_last_hc_mean);

        // `restore_prefix_snapshot` overwrites `0..snapshot.seq_len` from external state: it must
        // invalidate checkpoints captured before the overwrite (even at `N <= snapshot.seq_len`)
        // AND stamp `1..=snapshot.seq_len` on a reset cache so new checkpoints capture cleanly.
        let _ = runner.forward_columns(&mut weights, &[6, 7, 8])?;
        let pre_overwrite_ckpt = runner.capture_checkpoint(&weights, None)?;
        assert_eq!(Glm5Runner::checkpoint_position(&pre_overwrite_ckpt), 4);

        let mut alt_runner = Glm5Runner::new_boxed(weights.config().clone(), 64, KvPrecision::F16)?;
        let _ = alt_runner.forward_columns(&mut weights, &[11, 12, 13, 14, 15])?;
        let prefix_snap = alt_runner.cache().capture_prefix_snapshot()?;

        runner
            .seq
            .cache_mut()
            .restore_prefix_snapshot(&prefix_snap)?;
        assert_eq!(
            runner.restore_checkpoint(&mut weights, &pre_overwrite_ckpt),
            Err(Glm5RunnerError::CheckpointStale),
            "restore_prefix_snapshot must invalidate checkpoints over overwritten prefix rows"
        );
        runner.reset(&mut weights)?;
        runner
            .seq
            .cache_mut()
            .restore_prefix_snapshot(&prefix_snap)?;
        let post_snap_ckpt = runner.capture_checkpoint(&weights, None)?;
        assert_eq!(Glm5Runner::checkpoint_position(&post_snap_ckpt), 5);
        let _ = runner.forward_columns(&mut weights, &[16, 17])?;
        runner.restore_checkpoint(&mut weights, &post_snap_ckpt)?;
        assert_eq!(runner.trunk_position(), 5);

        // NextN (`nextn = 1`) MTP rewind via `rollback_mtp_to` also invalidates a checkpoint
        // captured over discarded draft rows when MTP re-advances at unchanged trunk position.
        let cfg_mtp = tiny_test_config(8, 2, 1)?;
        let mut w_mtp = SyntheticGlm5Weights::new(cfg_mtp.clone())?;
        let mut r_mtp = Glm5Runner::new_boxed(cfg_mtp.clone(), 64, KvPrecision::F16)?;
        let _ = r_mtp.forward_columns(&mut w_mtp, &[3, 4, 5])?;
        let d_idx = cfg_mtp.indexer().head_dim();
        let latent = cfg_mtp.mla().latent();
        for _ in 0..2 {
            let cache = r_mtp.seq.cache_mut();
            cache
                .mtp_mla
                .as_mut()
                .ok_or("missing mtp_mla")?
                .push_latent(&vec![0.1_f32; latent])?;
            let idx = cache.mtp_indexer.as_mut().ok_or("missing mtp_indexer")?;
            let cur = idx.open_len();
            let mut open = idx.open_raw().to_vec();
            open.extend_from_slice(&vec![0_u16; 2 * d_idx]);
            let _ = cur;
            idx.restore_raw(&cfg_mtp.indexer(), &open, &[])?;
            cache.mtp_epochs.record_advance(idx.tokens());
        }
        let ckpt_mtp2 = r_mtp.capture_checkpoint(&w_mtp, None)?;
        r_mtp.seq.cache_mut().rollback_mtp_to(1)?;
        {
            let cache = r_mtp.seq.cache_mut();
            cache
                .mtp_mla
                .as_mut()
                .ok_or("missing mtp_mla")?
                .push_latent(&vec![0.2_f32; latent])?;
            let idx = cache.mtp_indexer.as_mut().ok_or("missing mtp_indexer")?;
            let mut open = idx.open_raw().to_vec();
            open.extend_from_slice(&vec![1_u16; 2 * d_idx]);
            idx.restore_raw(&cfg_mtp.indexer(), &open, &[])?;
            cache.mtp_epochs.record_advance(idx.tokens());
        }
        assert_eq!(
            r_mtp.restore_checkpoint(&mut w_mtp, &ckpt_mtp2),
            Err(Glm5RunnerError::CheckpointStale)
        );
        Ok(())
    }
}

#[cfg(test)]
mod state_stream_tests {
    //! Streamed sequence-state serialization for the GLM-5.3-Flash runner: KDA + DSA +
    //! NextN framing, every k-pool phase of `N mod pool`, the compact checkpoint path, and
    //! the corruption guards.

    use std::io::Cursor;

    use super::tests::{SyntheticGlm5Weights, tiny_test_config};
    use super::*;
    use crate::runner::ModelRunner;
    use crate::stage_digest::StageDigest;
    use crate::state_io::test_support::{find_u64, fnv1a64};

    type TestResult = Result<(), Box<dyn std::error::Error>>;
    type GreedyRun = Result<(Vec<u32>, Vec<(StageId, u64)>), Box<dyn std::error::Error>>;

    fn greedy_run(
        runner: &mut Glm5Runner,
        weights: &mut SyntheticGlm5Weights,
        first_logits: &[f32],
        count: usize,
        vocab: usize,
    ) -> GreedyRun {
        runner.set_stage_digests_enabled(true);
        let mut tokens = Vec::with_capacity(count);
        let mut next = crate::model::argmax_token(first_logits)?.min((vocab - 1) as u32);
        for _ in 0..count {
            let logits = runner.forward_columns(weights, &[next])?.to_vec();
            tokens.push(next);
            next = crate::model::argmax_token(&logits)?.min((vocab - 1) as u32);
        }
        let digests = runner.stage_digests().to_vec();
        runner.set_stage_digests_enabled(false);
        Ok((tokens, digests))
    }

    /// Full-state AND compact-checkpoint round-trips into fresh runners at every `N mod pool`
    /// phase (`N in {5, 6, 7, 8}`), generating 64 greedy tokens and asserting bit-exact token
    /// IDs, stage digests, `saved_hidden`/`hc_mean` preservation, and `N - 1` credit-mismatch
    /// divergence through the serialized form.
    fn round_trip(n: usize) -> TestResult {
        let cfg = tiny_test_config(8, 2, 1)?;
        let vocab = cfg.vocab_size();
        let pool = cfg.indexer().pool();
        assert_eq!(pool, 4, "the tiny fixture pools 4 tokens per block");
        let full_tokens: Vec<u32> = (0..(n + 4) as u32).map(|i| (i * 5 % 40) + 1).collect();
        let prompt = &full_tokens[..n];
        let next_prompt_tok = full_tokens[n];

        let mut writer = Glm5Runner::new_boxed(cfg.clone(), 128, KvPrecision::F16)?;
        let mut w = SyntheticGlm5Weights::new(cfg.clone())?;
        let _ = writer.forward_columns(&mut w, prompt)?;

        // Seed non-zero tie counters and non-empty NextN MTP MLA + indexer + indexer-history
        // rows (`0..n - 1`) so full-state and checkpoint round-trips exercise `router_ties`,
        // `indexer_cut_ties`, and `mtp_indexer_history` restoration and rewind end to end.
        let seed_mtp_to = |runner: &mut Glm5Runner, m: usize| -> TestResult {
            let idx_spec = cfg.indexer();
            let d = idx_spec.head_dim();
            let pool = idx_spec.pool();
            let latent = cfg.mla().latent();
            let cache = runner.seq.cache_mut();
            let cur_m = cache.mtp_mla.as_ref().ok_or("mtp_mla")?.seq_len();
            for t in cur_m..m {
                let lat = vec![0.05 * (t as f32 + 1.0); latent];
                cache.mtp_mla.as_mut().ok_or("mtp_mla")?.push_latent(&lat)?;
            }
            let hist = cache
                .mtp_indexer_history
                .as_mut()
                .ok_or("mtp_indexer_history")?;
            hist.commit_to(m * 2 * d).map_err(|e| e.to_string())?;
            {
                let hist_rows = hist.as_mut_slice();
                for t in 0..m {
                    for j in 0..(2 * d) {
                        let v = 0.03 * (((t * 5 + j + 1) % 31 + 1) as f32);
                        hist_rows[t * 2 * d + j] = fwe_core::quant::f32_to_f16(v);
                    }
                }
            }
            let closed_pools = m / pool;
            let tail_start = closed_pools * pool;
            let open_rows = hist.as_slice()[tail_start * 2 * d..m * 2 * d].to_vec();
            let pooled_keys: Vec<u16> = (0..closed_pools * d)
                .map(|i| fwe_core::quant::f32_to_f16(0.04 * ((i % 23 + 1) as f32)))
                .collect();
            cache
                .mtp_indexer
                .as_mut()
                .ok_or("mtp_indexer")?
                .restore_raw(&idx_spec, &open_rows, &pooled_keys)?;
            if m > cur_m {
                cache.mtp_epochs.record_advance(m);
            }
            Ok(())
        };
        seed_mtp_to(&mut writer, n - 1)?;
        writer.seq.cache_mut().router_ties = 13 + n as u64;
        writer.seq.cache_mut().indexer_cut_ties = 29 + n as u64;
        let expected_mtp_hist = writer
            .cache()
            .mtp_indexer_history
            .as_ref()
            .ok_or("writer mtp_indexer_history")?
            .as_slice()[..(n - 1) * 2 * cfg.indexer().head_dim()]
            .to_vec();
        let expected_mtp_open = writer
            .cache()
            .mtp_indexer
            .as_ref()
            .ok_or("writer mtp_indexer")?
            .open_raw()
            .to_vec();

        let ties = (writer.router_ties(), writer.indexer_cut_ties());
        let checkpoint_at_n = writer.capture_checkpoint(&w, Some(n - 1))?;
        assert!(
            checkpoint_at_n.data.saved_hidden.is_some(),
            "checkpoint at {n} carries saved_hidden + hc_mean"
        );
        let mut stream = Vec::new();
        writer.write_state(&w, Some(n - 1), &mut stream)?;
        assert_eq!(&stream[..4], &state_io::STATE_MAGIC);

        // Uninterrupted reference: feed `next_prompt_tok` at position `n`, then generate 64
        // greedy tokens.
        let mut cold = Glm5Runner::new_boxed(cfg.clone(), 128, KvPrecision::F16)?;
        let mut wc = SyntheticGlm5Weights::new(cfg.clone())?;
        let _ = cold.forward_columns(&mut wc, prompt)?;
        let cold_logits = cold.forward_columns(&mut wc, &[next_prompt_tok])?.to_vec();
        let (cold_tokens, cold_digests) = greedy_run(&mut cold, &mut wc, &cold_logits, 64, vocab)?;

        // 1. Full serialized state into a brand-new runner: byte-identical re-serialization,
        //    MTP history & tie-counter fidelity, 64-token greedy parity, and deliberate
        //    `N - 1` credit-mismatch divergence.
        let mut reader = Glm5Runner::new_boxed(cfg.clone(), 128, KvPrecision::F16)?;
        let mut r = SyntheticGlm5Weights::new(cfg.clone())?;
        assert_eq!(reader.read_state(&mut r, &mut Cursor::new(&stream))?, n);
        assert!(
            reader.trunk_hidden_col(0).is_some(),
            "last trunk hidden restores at col 0"
        );
        assert!(reader.cache().has_last_hc_mean);
        assert_eq!(
            (reader.router_ties(), reader.indexer_cut_ties()),
            ties,
            "the tie counters ride the stream"
        );
        assert_eq!(
            &reader
                .cache()
                .mtp_indexer_history
                .as_ref()
                .ok_or("reader mtp_indexer_history")?
                .as_slice()[..expected_mtp_hist.len()],
            expected_mtp_hist.as_slice(),
            "MTP indexer history must be restored at n={n}"
        );
        let mut rewritten = Vec::new();
        reader.write_state(&r, Some(0), &mut rewritten)?;
        assert_eq!(
            stream, rewritten,
            "the state re-serializes identically at n={n}"
        );

        let hot_logits = reader.forward_columns(&mut r, &[next_prompt_tok])?.to_vec();
        let (hot_tokens, hot_digests) = greedy_run(&mut reader, &mut r, &hot_logits, 64, vocab)?;
        assert_eq!(
            hot_tokens, cold_tokens,
            "restored 64-token greedy decode matches at n={n}"
        );
        assert_eq!(
            hot_digests, cold_digests,
            "restored stage digests match at n={n}"
        );

        // Deliberate `N - 1` credit mismatch through the serialized state: re-feeding
        // `prompt[n - 1]` onto the restored `n`-token state must diverge.
        let mut miscredited = Glm5Runner::new_boxed(cfg.clone(), 128, KvPrecision::F16)?;
        let mut wm = SyntheticGlm5Weights::new(cfg.clone())?;
        assert_eq!(
            miscredited.read_state(&mut wm, &mut Cursor::new(&stream))?,
            n
        );
        let _ = miscredited.forward_columns(&mut wm, &[prompt[n - 1]])?;
        let bad_logits = miscredited
            .forward_columns(&mut wm, &[next_prompt_tok])?
            .to_vec();
        let (bad_tokens, bad_digests) =
            greedy_run(&mut miscredited, &mut wm, &bad_logits, 64, vocab)?;
        assert!(
            bad_tokens != cold_tokens || bad_digests != cold_digests,
            "re-feeding token N - 1 onto restored N-token state must diverge at n={n}"
        );

        // 2. Divergent longer state (`n + 3`, with MTP also advanced across a pool boundary to
        //    `n + 2`) + serialized compact checkpoint at `n` (`FWEC`), both streamed into a
        //    brand-new runner: restores back to `n` (rebuilding MTP open pool from restored
        //    `mtp_indexer_history`) and generates the same 64 tokens bit-for-bit.
        let _ = writer.forward_columns(&mut w, &[37, 38, 39])?;
        seed_mtp_to(&mut writer, n + 2)?;
        writer.seq.cache_mut().router_ties = 999;
        assert_eq!(writer.trunk_position(), n + 3);
        let mut divergent_state_stream = Vec::new();
        writer.write_state(&w, Some(2), &mut divergent_state_stream)?;
        let mut ckpt_stream = Vec::new();
        let ckpt_bytes = writer.checkpoint_serialized_bytes(&w, &checkpoint_at_n)?;
        let ckpt_written = writer.write_checkpoint(&w, &checkpoint_at_n, &mut ckpt_stream)?;
        assert_eq!(ckpt_bytes, ckpt_written);
        assert_eq!(&ckpt_stream[..4], &state_io::CHECKPOINT_MAGIC);
        assert!(
            ckpt_stream.len() < divergent_state_stream.len(),
            "the compact checkpoint omits MLA latent KV rows"
        );

        let mut ckpt_reader = Glm5Runner::new_boxed(cfg.clone(), 128, KvPrecision::F16)?;
        let mut wr = SyntheticGlm5Weights::new(cfg.clone())?;
        assert_eq!(
            ckpt_reader.read_state(&mut wr, &mut Cursor::new(&divergent_state_stream))?,
            n + 3
        );
        assert_eq!(ckpt_reader.router_ties(), 999);
        let restored_ckpt = ckpt_reader.read_checkpoint(&wr, &mut Cursor::new(&ckpt_stream))?;
        assert_eq!(Glm5Runner::checkpoint_position(&restored_ckpt), n);
        ckpt_reader.restore_checkpoint(&mut wr, &restored_ckpt)?;
        assert_eq!(ckpt_reader.trunk_position(), n);
        assert_eq!(
            (ckpt_reader.router_ties(), ckpt_reader.indexer_cut_ties()),
            ties
        );
        assert_eq!(ckpt_reader.cache().mtp_seq_len(), Some(n - 1));
        assert_eq!(
            ckpt_reader
                .cache()
                .mtp_indexer
                .as_ref()
                .ok_or("ckpt_reader mtp_indexer")?
                .open_raw(),
            expected_mtp_open.as_slice(),
            "MTP rewind on restored state must rebuild the exact open pool from mtp_indexer_history"
        );
        assert!(ckpt_reader.trunk_hidden_col(0).is_some());
        let ckpt_logits = ckpt_reader
            .forward_columns(&mut wr, &[next_prompt_tok])?
            .to_vec();
        let (ckpt_tokens, ckpt_digests) =
            greedy_run(&mut ckpt_reader, &mut wr, &ckpt_logits, 64, vocab)?;
        assert_eq!(
            ckpt_tokens, cold_tokens,
            "serialized checkpoint restore 64-token decode matches at n={n}"
        );
        assert_eq!(
            ckpt_digests, cold_digests,
            "serialized checkpoint restore digests match at n={n}"
        );
        Ok(())
    }

    #[test]
    fn glm5_state_round_trip_matches_at_every_k_pool_phase() -> TestResult {
        for n in [5usize, 6, 7, 8] {
            round_trip(n)?;
        }
        Ok(())
    }

    /// A checkpoint one token shorter restores a diverging continuation: restoring at `N`
    /// and at `N - 1` must produce different greedy continuations, so a wrong credit of one
    /// token cannot pass unnoticed.
    #[test]
    fn glm5_state_off_by_one_credit_diverges() -> TestResult {
        let cfg = tiny_test_config(8, 2, 1)?;
        let vocab = cfg.vocab_size();
        let prompt: Vec<u32> = (0..8u32).map(|i| (i * 5 % 40) + 1).collect();
        let mut writer = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut w = SyntheticGlm5Weights::new(cfg.clone())?;
        let first_logits = writer.forward_columns(&mut w, &prompt)?.to_vec();

        let mut short_prompt: Vec<u32> = prompt[..prompt.len() - 1].to_vec();
        let short_last = (prompt[prompt.len() - 1] % 40) + 1;
        short_prompt.push(short_last.min(39) + 1);
        let mut short = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut ws = SyntheticGlm5Weights::new(cfg.clone())?;
        let short_logits = short.forward_columns(&mut ws, &short_prompt)?.to_vec();

        let (full_tokens, _) = greedy_run(&mut writer, &mut w, &first_logits, 8, vocab)?;
        let (short_tokens, _) = greedy_run(&mut short, &mut ws, &short_logits, 8, vocab)?;
        assert_ne!(
            full_tokens, short_tokens,
            "a one-token credit difference must diverge"
        );
        Ok(())
    }

    #[test]
    fn glm5_state_guards_reject_corruption_and_reset_cleanly() -> TestResult {
        let cfg = tiny_test_config(8, 2, 1)?;
        let mut writer = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut w = SyntheticGlm5Weights::new(cfg.clone())?;
        let prompt: Vec<u32> = (0..6u32).map(|i| (i * 5 % 40) + 1).collect();
        let _ = writer.forward_columns(&mut w, &prompt)?;
        let mut stream = Vec::new();
        writer.write_state(&w, None, &mut stream)?;

        let seal = |mut stream: Vec<u8>| {
            let payload_end = stream.len() - 20;
            let checksum = fnv1a64(&stream[..payload_end]);
            stream[payload_end + 12..payload_end + 20].copy_from_slice(&checksum.to_le_bytes());
            stream
        };

        // All stream validation runs before committing into `self.seq`, so every bad stream
        // leaves the bound conversation untouched at its pre-existing position.
        for cut in [10usize, stream.len() / 2] {
            let mut reader = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
            let mut r = SyntheticGlm5Weights::new(cfg.clone())?;
            let _ = reader.forward_columns(&mut r, &[9])?;
            assert!(
                reader
                    .read_state(&mut r, &mut Cursor::new(&stream[..cut]))
                    .is_err()
            );
            assert_eq!(
                reader.cache().seq_len(),
                1,
                "cut at {cut} leaves pre-existing conversation untouched"
            );
            assert!(!reader.cache().is_poisoned());
        }
        let mut flipped = stream.clone();
        let mid = flipped.len() * 3 / 4;
        flipped[mid] ^= 0x04;
        let mut reader = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut r = SyntheticGlm5Weights::new(cfg.clone())?;
        let _ = reader.forward_columns(&mut r, &[9])?;
        assert!(
            reader
                .read_state(&mut r, &mut Cursor::new(&flipped))
                .is_err()
        );
        assert_eq!(reader.cache().seq_len(), 1);

        // Non-finite f16 (`0x7c00`) in the DSA/MTP tail with a resealed trailer is rejected.
        let mut nan_f16_stream = stream.clone();
        // Layer 3 and layer 7 are DSA layers (late in the payload): overwrite a u16 half near
        // the end of layer 7's MLA latent rows with f16 +Inf (`0x7c00`) and reseal.
        let f16_offset = nan_f16_stream.len() - 20 - 48;
        nan_f16_stream[f16_offset..f16_offset + 2].copy_from_slice(&0x7c00_u16.to_le_bytes());
        let nan_f16_stream = seal(nan_f16_stream);
        let mut reader = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut r = SyntheticGlm5Weights::new(cfg.clone())?;
        let _ = reader.forward_columns(&mut r, &[9])?;
        assert!(
            reader
                .read_state(&mut r, &mut Cursor::new(&nan_f16_stream))
                .is_err(),
            "non-finite f16 in state payload must be rejected"
        );
        assert_eq!(reader.cache().seq_len(), 1);

        // Zero or oversized sequence lengths and cross-kind magics (`FWEC` vs `FWES`) fail
        // without touching the bound conversation.
        let seq_len_offset = find_u64(&stream, prompt.len() as u64).ok_or("seq_len offset")?;
        for bad_len in [0_u64, 65_u64] {
            let mut bad = stream.clone();
            bad[seq_len_offset..seq_len_offset + 8].copy_from_slice(&bad_len.to_le_bytes());
            let bad = seal(bad);
            let mut reader = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
            let mut r = SyntheticGlm5Weights::new(cfg.clone())?;
            let _ = reader.forward_columns(&mut r, &[9, 10])?;
            assert!(reader.read_state(&mut r, &mut Cursor::new(&bad)).is_err());
            assert_eq!(reader.cache().seq_len(), 2);
        }
        let ckpt = writer.capture_checkpoint(&w, Some(prompt.len() - 1))?;
        assert!(ckpt.data.saved_hidden.is_some());
        let mut ckpt_stream = Vec::new();
        writer.write_checkpoint(&w, &ckpt, &mut ckpt_stream)?;
        assert_eq!(&ckpt_stream[..4], &state_io::CHECKPOINT_MAGIC);
        assert!(
            reader
                .read_state(&mut r, &mut Cursor::new(&ckpt_stream))
                .is_err()
        );
        assert!(
            reader
                .read_checkpoint(&r, &mut Cursor::new(&stream))
                .is_err()
        );
        // Resealed magic-only swaps (`FWEC` on a valid `FWES` body into `read_state`, and
        // `FWES` on a valid `FWEC` body into `read_checkpoint`) pin `validate_config_stream`'s
        // expected-magic check directly.
        let mut state_with_ckpt_magic = stream.clone();
        state_with_ckpt_magic[..4].copy_from_slice(&state_io::CHECKPOINT_MAGIC);
        let state_with_ckpt_magic = seal(state_with_ckpt_magic);
        assert!(matches!(
            reader.read_state(&mut r, &mut Cursor::new(&state_with_ckpt_magic)),
            Err(Glm5RunnerError::StateFormat(msg)) if msg.contains("magic")
        ));
        let mut writer_ready = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut wr_ready = SyntheticGlm5Weights::new(cfg.clone())?;
        let _ = writer_ready.forward_columns(&mut wr_ready, &prompt)?;
        let mut ckpt_with_state_magic = ckpt_stream.clone();
        ckpt_with_state_magic[..4].copy_from_slice(&state_io::STATE_MAGIC);
        let ckpt_with_state_magic = seal(ckpt_with_state_magic);
        assert!(matches!(
            writer_ready.read_checkpoint(&wr_ready, &mut Cursor::new(&ckpt_with_state_magic)),
            Err(Glm5RunnerError::StateFormat(msg)) if msg.contains("magic")
        ));

        // `read_checkpoint` must enforce `finish_trailer()` (checksum and trailing bytes)
        // and the `hc_mean` length prefix when `saved_hidden` is present.
        let mut bad_ckpt_crc = ckpt_stream.clone();
        if let Some(last) = bad_ckpt_crc.last_mut() {
            *last ^= 0x01;
        }
        assert!(
            writer_ready
                .read_checkpoint(&wr_ready, &mut Cursor::new(&bad_ckpt_crc))
                .is_err()
        );
        let mut trailing_ckpt = ckpt_stream.clone();
        trailing_ckpt.push(0);
        assert!(
            writer_ready
                .read_checkpoint(&wr_ready, &mut Cursor::new(&trailing_ckpt))
                .is_err()
        );
        // Locate `saved_hidden` in `ckpt_stream`: after `n: u64`, `mtp_flag: u8` (`1` + `m: u64`
        // here `m == 0`), `router_ties: u64`, `indexer_cut_ties: u64`, `saved_hidden_flag == 1`,
        // `hidden_len: u32`, `hidden_len * 4` float bytes, then `hc_mean_len: u32`.
        let ckpt_n_off = find_u64(&ckpt_stream, prompt.len() as u64).ok_or("ckpt n offset")?;
        assert_eq!(ckpt_stream[ckpt_n_off + 8], 1, "mtp flag");
        let saved_flag_off = ckpt_n_off + 8 + 1 + 8 + 8 + 8;
        assert_eq!(ckpt_stream[saved_flag_off], 1, "saved_hidden flag");
        let hidden = cfg.hidden();
        let hc_mean_len_off = saved_flag_off + 1 + 4 + hidden * 4;
        assert_eq!(
            u32::from_le_bytes(
                ckpt_stream[hc_mean_len_off..hc_mean_len_off + 4]
                    .try_into()
                    .map_err(|_| "slice")?
            ) as usize,
            hidden
        );
        let mut bad_hc_len = ckpt_stream.clone();
        bad_hc_len[hc_mean_len_off..hc_mean_len_off + 4]
            .copy_from_slice(&((hidden as u32) ^ 1).to_le_bytes());
        let bad_hc_len = seal(bad_hc_len);
        assert!(matches!(
            writer_ready.read_checkpoint(&wr_ready, &mut Cursor::new(&bad_hc_len)),
            Err(Glm5RunnerError::StateFormat(msg)) if msg.contains("hc_mean width")
        ));

        // Non-zero unwritten KDA conv tap (`n = 1`, where 2 leading taps of the 3-tap window
        // must be 0.0) with a resealed trailer is rejected.
        {
            let mut w1 = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
            let mut ww1 = SyntheticGlm5Weights::new(cfg.clone())?;
            let _ = w1.forward_columns(&mut ww1, &[3])?;
            let mut s1 = Vec::new();
            w1.write_state(&ww1, None, &mut s1)?;
            let conv_len_bytes =
                u32::try_from(3 * (KDA_CONV_KERNEL - 1) * cfg.kda().inner())?.to_le_bytes();
            let pos = s1
                .windows(4)
                .position(|win| win == conv_len_bytes)
                .ok_or("first KDA conv_len")?;
            // First f32 immediately after `conv_len` is tap 0 (unwritten at `n = 1`).
            s1[pos + 4..pos + 8].copy_from_slice(&1.0_f32.to_le_bytes());
            let s1 = seal(s1);
            assert!(
                reader.read_state(&mut r, &mut Cursor::new(&s1)).is_err(),
                "non-zero unwritten KDA conv tap must be rejected"
            );
        }

        // Accelerator-resident state refuses all stream I/O.
        let mut accel = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut wa = SyntheticGlm5Weights::new(cfg.clone())?;
        wa.accel_state = true;
        assert!(accel.state_serialized_bytes(&wa, None).is_err());
        let mut sink = Vec::new();
        assert!(accel.write_state(&wa, None, &mut sink).is_err());
        assert!(accel.read_state(&mut wa, &mut Cursor::new(vec![])).is_err());
        Ok(())
    }

    /// Image rows unlike any token embedding: a ramp scaled per row.
    fn image_rows(n: usize, hidden: usize) -> Vec<f32> {
        (0..n * hidden)
            .map(|i| ((i % hidden) as f32 - 20.0) * 0.03 * (1.0 + (i / hidden) as f32))
            .collect()
    }

    /// Prefills `tokens` in chunks of `chunk`, the last chunk with logits.
    fn prefill_with_images<W: Glm5WeightProvider + ?Sized>(
        runner: &mut Glm5Runner,
        weights: &mut W,
        tokens: &[u32],
        images: &mut ImageEmbeddingCursor<'_>,
        chunk: usize,
    ) -> Result<Vec<f32>, Glm5RunnerError> {
        let mut logits = Vec::new();
        let n_chunks = tokens.len().div_ceil(chunk);
        for (i, part) in tokens.chunks(chunk).enumerate() {
            let last = i + 1 == n_chunks;
            if let Some(l) =
                runner.forward_prefill_chunk_with_images(weights, part, images, last)?
            {
                logits = l.to_vec();
            }
        }
        Ok(logits)
    }

    #[test]
    fn image_cursor_counts_rows_and_checks_its_shape() -> TestResult {
        let rows = image_rows(3, 8);
        let mut cursor = ImageEmbeddingCursor::for_glm5(&rows, 8)?;
        assert_eq!(cursor.image_token_id(), GLM5_IMAGE_TOKEN_ID);
        assert_eq!(cursor.hidden(), 8);
        assert_eq!(
            (
                cursor.total_tokens(),
                cursor.consumed_tokens(),
                cursor.remaining_tokens()
            ),
            (3, 0, 3)
        );
        assert!(!cursor.is_exhausted());
        assert!(matches!(
            cursor.require_exhausted(),
            Err(Glm5RunnerError::ImageTokenCountMismatch {
                expected_tokens: 3,
                actual_tokens: 0
            })
        ));
        cursor.consumed = 3;
        assert!(cursor.is_exhausted());
        assert_eq!(cursor.remaining_tokens(), 0);
        cursor.require_exhausted()?;
        assert!(ImageEmbeddingCursor::new(&[], 8, 7)?.is_exhausted());
        assert!(matches!(
            ImageEmbeddingCursor::new(&rows[..7], 8, 7),
            Err(Glm5RunnerError::ImageEmbeddingShape { hidden: 8, len: 7 })
        ));
        assert!(matches!(
            ImageEmbeddingCursor::new(&rows, 0, 7),
            Err(Glm5RunnerError::ImageEmbeddingShape { hidden: 0, .. })
        ));
        Ok(())
    }

    #[test]
    fn image_cursor_skip_cached_tokens_resumes_prefix_and_rejects_overflow_atomically() -> TestResult
    {
        let cfg = tiny_test_config(4, 1, 0)?;
        let hidden = cfg.hidden();
        let img = GLM5_IMAGE_TOKEN_ID;
        // Two images (3 rows + 2 rows) separated by text tokens.
        let tokens = [1, 2, img, img, img, 3, 4, img, img, 5];
        let rows = image_rows(5, hidden);
        let mut weights = SyntheticGlm5Weights::new(cfg.clone())?;

        // Cold reference over the full prompt.
        let mut cold = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut cold_cursor = ImageEmbeddingCursor::for_glm5(&rows, hidden)?;
        let want = prefill_with_images(&mut cold, &mut weights, &tokens, &mut cold_cursor, 10)?;
        cold_cursor.require_exhausted()?;

        // Cached prefix covering the first image plus the first row of the second image (4 image
        // rows skipped), then resuming the remaining suffix with a fresh cursor.
        let split = 8; // [1, 2, img, img, img, 3, 4, img]
        let mut resumed = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut prefix_cursor = ImageEmbeddingCursor::for_glm5(&rows, hidden)?;
        prefill_with_images(
            &mut resumed,
            &mut weights,
            &tokens[..split],
            &mut prefix_cursor,
            4,
        )?;
        assert_eq!(prefix_cursor.consumed_tokens(), 4);

        let mut suffix_cursor = ImageEmbeddingCursor::for_glm5(&rows, hidden)?;
        let skipped = suffix_cursor.skip_cached_tokens(&tokens[..split])?;
        assert_eq!(skipped, 4);
        assert_eq!(suffix_cursor.consumed_tokens(), 4);
        assert_eq!(suffix_cursor.remaining_tokens(), 1);
        let got = prefill_with_images(
            &mut resumed,
            &mut weights,
            &tokens[split..],
            &mut suffix_cursor,
            2,
        )?;
        suffix_cursor.require_exhausted()?;
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // Overflow rejection must leave `consumed_tokens()` untouched.
        let mut overflow_cursor = ImageEmbeddingCursor::for_glm5(&rows, hidden)?;
        assert_eq!(overflow_cursor.skip_cached_tokens(&tokens[..5])?, 3);
        assert_eq!(overflow_cursor.consumed_tokens(), 3);
        let too_many = [img, img, img];
        let err = overflow_cursor.skip_cached_tokens(&too_many);
        assert!(matches!(
            err,
            Err(Glm5RunnerError::ImageTokenCountMismatch {
                expected_tokens: 5,
                actual_tokens: 6,
            })
        ));
        assert_eq!(
            overflow_cursor.consumed_tokens(),
            3,
            "failed skip_cached_tokens must not mutate consumed"
        );
        Ok(())
    }

    #[test]
    fn image_prefill_is_chunk_invariant_and_rejects_without_poisoning() -> TestResult {
        let cfg = tiny_test_config(4, 1, 0)?;
        let hidden = cfg.hidden();
        let img = GLM5_IMAGE_TOKEN_ID;
        // Two images of three and two rows between text tokens; chunks of three split both runs.
        let tokens = [1, 2, img, img, img, 3, 4, img, img, 5];
        let rows = image_rows(5, hidden);
        let mut weights = SyntheticGlm5Weights::new(cfg.clone())?;

        let mut whole = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut cursor = ImageEmbeddingCursor::for_glm5(&rows, hidden)?;
        let want =
            prefill_with_images(&mut whole, &mut weights, &tokens, &mut cursor, tokens.len())?;
        cursor.require_exhausted()?;
        assert_eq!(want.len(), cfg.vocab_size());

        let mut chunked = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut cursor = ImageEmbeddingCursor::for_glm5(&rows, hidden)?;
        let got = prefill_with_images(&mut chunked, &mut weights, &tokens, &mut cursor, 3)?;
        cursor.require_exhausted()?;
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(chunked.seq.cache().seq_len(), tokens.len());

        // Other rows give other logits, so the rows really are the placeholders' inputs.
        let other: Vec<f32> = rows.iter().map(|v| -v).collect();
        let mut flipped = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut cursor = ImageEmbeddingCursor::for_glm5(&other, hidden)?;
        let changed = prefill_with_images(&mut flipped, &mut weights, &tokens, &mut cursor, 4)?;
        assert_ne!(changed, want);

        // Too many placeholders: refused before any state changes, cursor untouched.
        let mut runner = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut cursor = ImageEmbeddingCursor::for_glm5(&rows, hidden)?;
        runner.forward_prefill_chunk_with_images(&mut weights, &tokens[..4], &mut cursor, false)?;
        assert_eq!(cursor.consumed_tokens(), 2);
        let err = runner.forward_prefill_chunk_with_images(
            &mut weights,
            &[img, img, img, img],
            &mut cursor,
            false,
        );
        assert!(matches!(
            err,
            Err(Glm5RunnerError::ImageTokenCountMismatch {
                expected_tokens: 5,
                actual_tokens: 6
            })
        ));
        assert_eq!(cursor.consumed_tokens(), 2);
        assert_eq!(runner.seq.cache().seq_len(), 4);
        assert!(!runner.seq.cache().poisoned);
        // The sequence carries on to the same result as the uninterrupted one.
        let resumed = prefill_with_images(&mut runner, &mut weights, &tokens[4..], &mut cursor, 6)?;
        cursor.require_exhausted()?;
        assert_eq!(resumed, want);

        // Rows of the wrong width are refused the same way.
        let narrow = image_rows(2, hidden / 2);
        let mut runner = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut cursor = ImageEmbeddingCursor::for_glm5(&narrow, hidden / 2)?;
        assert!(matches!(
            runner.forward_prefill_chunk_with_images(&mut weights, &[1, img], &mut cursor, false),
            Err(Glm5RunnerError::ImageEmbeddingShape { .. })
        ));
        assert_eq!(runner.seq.cache().seq_len(), 0);
        // Outside the image path the placeholder is an ordinary out-of-vocabulary token.
        assert!(
            runner
                .forward_prefill_chunk(&mut weights, &[1, img], false)
                .is_err()
        );
        Ok(())
    }

    /// A GPU trunk stand-in whose state is a running digest of every embedding column it was
    /// given; its outputs are functions of that digest.
    struct DigestTrunk {
        digest: u64,
        columns: Vec<Vec<f32>>,
        /// Prefill passes run so far.
        calls: usize,
        /// The prefill pass (counted from 1) that fails instead of running.
        fail_on_call: Option<usize>,
    }

    impl DigestTrunk {
        fn new(fail_on_call: Option<usize>) -> Self {
            Self {
                digest: fwe_core::digest::FORK_FNV_BASIS,
                columns: Vec::new(),
                calls: 0,
                fail_on_call,
            }
        }
    }

    impl Glm5GpuTrunk for DigestTrunk {
        fn prefill_policy(&self) -> Glm5GpuPrefillPolicy {
            Glm5GpuPrefillPolicy::IeeeLane32Only
        }

        fn ensure_slot(&mut self, _slot_id: u32) -> Result<(), Glm5RunnerError> {
            Ok(())
        }

        fn reset_slot(&mut self, _slot_id: u32) -> Result<(), Glm5RunnerError> {
            self.digest = fwe_core::digest::FORK_FNV_BASIS;
            self.columns.clear();
            Ok(())
        }

        fn forward_prefill_slot(
            &mut self,
            _slot_id: u32,
            _start_pos: usize,
            embeddings: &[f32],
            trunk_out: &mut [f32],
            last_hc_mean: &mut [f32],
            last_logits_out: Option<&mut [f32]>,
            _stage_out: Option<&mut Vec<(StageId, u64)>>,
        ) -> Result<(u64, u64), Glm5RunnerError> {
            self.calls += 1;
            if self.fail_on_call == Some(self.calls) {
                return Err(Glm5RunnerError::ConfigMismatch);
            }
            let hidden = last_hc_mean.len().max(1);
            for (col, out) in embeddings
                .chunks_exact(hidden)
                .zip(trunk_out.chunks_exact_mut(hidden))
            {
                self.digest = fork_fnv1a64_update_f32(self.digest, col);
                self.columns.push(col.to_vec());
                out.fill((self.digest >> 40) as f32);
            }
            last_hc_mean.fill(0.0);
            if let Some(logits) = last_logits_out {
                for (i, l) in logits.iter_mut().enumerate() {
                    *l = ((self.digest >> (i % 40)) & 0xffff) as f32;
                }
            }
            Ok((0, 0))
        }

        fn forward_decode_batch_slots(
            &mut self,
            _slot_ids: &[u32],
            _positions: &[u32],
            _embeddings: &[f32],
            _trunk_outs: &mut [f32],
            _hc_means: &mut [f32],
            _logits_out: &mut [f32],
            _ties_out: &mut [(u64, u64)],
            _stage_out: Option<&mut Vec<(StageId, u64)>>,
        ) -> Result<(), Glm5RunnerError> {
            Err(Glm5RunnerError::ConfigMismatch)
        }

        fn project_lm_head_gpu(
            &mut self,
            _hidden: &[f32],
            _logits_out: &mut [f32],
        ) -> Result<(), Glm5RunnerError> {
            Err(Glm5RunnerError::ConfigMismatch)
        }

        fn download_slot_compact_state(
            &self,
            _slot_id: u32,
            _seq_len: usize,
            _kda_out: &mut Vec<Glm5KdaPrefixState>,
            _dsa_out: &mut Vec<(Box<[u16]>, Box<[u16]>, usize)>,
        ) -> Result<(), Glm5RunnerError> {
            Err(Glm5RunnerError::ConfigMismatch)
        }

        fn upload_slot_compact_state(
            &mut self,
            _slot_id: u32,
            _new_seq_len: usize,
            _kda_in: &[Glm5TrunkKdaCompact<'_>],
            _dsa_in: &[(&[u16], &[u16], usize)],
        ) -> Result<(), Glm5RunnerError> {
            Err(Glm5RunnerError::ConfigMismatch)
        }

        fn download_slot_full_state(
            &self,
            _slot_id: u32,
            _seq_len: usize,
            _kda_out: &mut Vec<Glm5KdaPrefixState>,
            _dsa_out: &mut Vec<(Box<[u16]>, Box<[u16]>, Box<[u16]>, usize)>,
        ) -> Result<(), Glm5RunnerError> {
            Err(Glm5RunnerError::ConfigMismatch)
        }

        fn upload_slot_full_state(
            &mut self,
            _slot_id: u32,
            _seq_len: usize,
            _kda_in: &[Glm5TrunkKdaCompact<'_>],
            _dsa_in: &[Glm5TrunkDsaFullUpload<'_>],
        ) -> Result<(), Glm5RunnerError> {
            Err(Glm5RunnerError::ConfigMismatch)
        }
    }

    /// [`SyntheticGlm5Weights`] with a [`DigestTrunk`].
    struct DigestTrunkWeights {
        inner: SyntheticGlm5Weights,
        trunk: DigestTrunk,
    }

    impl Glm5WeightProvider for DigestTrunkWeights {
        fn config(&self) -> &Glm5Config {
            self.inner.config()
        }

        fn embed_token(&self, token_id: u32, dst: &mut [f32]) -> Result<(), Glm5RunnerError> {
            self.inner.embed_token(token_id, dst)
        }

        fn trunk_layer_and_ops(
            &mut self,
            layer: usize,
        ) -> Result<(Glm5TrunkLayerWeights<'_>, &mut dyn Glm5MatrixOps), Glm5RunnerError> {
            self.inner.trunk_layer_and_ops(layer)
        }

        fn output_norm(&self) -> &[f32] {
            self.inner.output_norm()
        }

        fn gpu_trunk(&self) -> Option<&dyn Glm5GpuTrunk> {
            Some(&self.trunk)
        }

        fn gpu_trunk_mut(&mut self) -> Option<&mut dyn Glm5GpuTrunk> {
            Some(&mut self.trunk)
        }

        fn project_lm_head(
            &mut self,
            hidden: &[f32],
            xq_scratch: &mut [u8],
            logits_out: &mut [f32],
        ) -> Result<(), Glm5RunnerError> {
            self.inner.project_lm_head(hidden, xq_scratch, logits_out)
        }

        fn has_accel_state(&self) -> bool {
            true
        }
    }

    #[test]
    fn image_prefill_on_a_gpu_trunk_places_rows_and_is_chunk_invariant() -> TestResult {
        let cfg = tiny_test_config(4, 1, 0)?;
        let hidden = cfg.hidden();
        let img = GLM5_IMAGE_TOKEN_ID;
        let tokens = [7, img, img, img, 8, img, img, 9];
        let rows = image_rows(5, hidden);
        let run = |chunk: usize| -> Result<(Vec<f32>, DigestTrunk), Box<dyn std::error::Error>> {
            let mut weights = DigestTrunkWeights {
                inner: SyntheticGlm5Weights::new(cfg.clone())?,
                trunk: DigestTrunk::new(None),
            };
            let mut runner = Glm5Runner::new_gpu_boxed(cfg.clone(), 64, KvPrecision::F16)?;
            let mut cursor = ImageEmbeddingCursor::for_glm5(&rows, hidden)?;
            let logits =
                prefill_with_images(&mut runner, &mut weights, &tokens, &mut cursor, chunk)?;
            cursor.require_exhausted()?;
            Ok((logits, weights.trunk))
        };
        let (want, whole) = run(tokens.len())?;
        let (got, chunked) = run(3)?;
        assert_eq!(got, want);
        assert_eq!(chunked.digest, whole.digest);
        assert_eq!(whole.columns.len(), tokens.len());
        // Placeholder columns carry the image rows in order; the others the token embeddings.
        let weights = SyntheticGlm5Weights::new(cfg.clone())?;
        let mut row = 0;
        for (col, &tok) in whole.columns.iter().zip(&tokens) {
            if tok == img {
                assert_eq!(col[..], rows[row * hidden..(row + 1) * hidden]);
                row += 1;
            } else {
                let mut embedded = vec![0.0_f32; hidden];
                weights.embed_token(tok, &mut embedded)?;
                assert_eq!(*col, embedded);
            }
        }
        assert_eq!(row, 5);
        Ok(())
    }

    #[test]
    fn image_prefill_failing_midway_poisons_the_cache_and_keeps_the_cursor() -> TestResult {
        let cfg = tiny_test_config(4, 1, 0)?;
        let hidden = cfg.hidden();
        let img = GLM5_IMAGE_TOKEN_ID;
        let rows = image_rows(4, hidden);
        let mut weights = DigestTrunkWeights {
            inner: SyntheticGlm5Weights::new(cfg.clone())?,
            trunk: DigestTrunk::new(Some(2)),
        };
        let mut runner = Glm5Runner::new_gpu_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut cursor = ImageEmbeddingCursor::for_glm5(&rows, hidden)?;
        runner.forward_prefill_chunk_with_images(
            &mut weights,
            &[7, img, img],
            &mut cursor,
            false,
        )?;
        assert_eq!(cursor.consumed_tokens(), 2);
        assert_eq!(runner.seq.cache().seq_len(), 3);

        // The second pass passes every pre-check, then the trunk fails inside it.
        let second = [img, 8, img];
        assert!(matches!(
            runner.forward_prefill_chunk_with_images(&mut weights, &second, &mut cursor, true),
            Err(Glm5RunnerError::ConfigMismatch)
        ));
        assert_eq!(weights.trunk.calls, 2);
        assert_eq!(
            cursor.consumed_tokens(),
            2,
            "cursor advanced by a failed pass"
        );
        assert_eq!(runner.seq.cache().seq_len(), 3);
        assert!(runner.seq.cache().poisoned);

        // A retry is refused as poisoned and still does not move the cursor or reach the trunk.
        assert!(matches!(
            runner.forward_prefill_chunk_with_images(&mut weights, &second, &mut cursor, true),
            Err(Glm5RunnerError::CachePoisoned)
        ));
        assert_eq!(weights.trunk.calls, 2);
        assert_eq!(cursor.consumed_tokens(), 2);
        assert_eq!(runner.seq.cache().seq_len(), 3);
        Ok(())
    }

    #[test]
    fn image_prefill_follows_a_custom_placeholder_id() -> TestResult {
        let cfg = tiny_test_config(4, 1, 0)?;
        let hidden = cfg.hidden();
        let custom = 6_u32;
        assert_ne!(custom, GLM5_IMAGE_TOKEN_ID);
        assert!((custom as usize) < cfg.vocab_size());
        let glm5 = GLM5_IMAGE_TOKEN_ID;
        let rows = image_rows(3, hidden);
        let mut weights = SyntheticGlm5Weights::new(cfg.clone())?;

        // The same prompt spelled with the default placeholder is the reference.
        let mut reference = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut cursor = ImageEmbeddingCursor::for_glm5(&rows, hidden)?;
        let want = prefill_with_images(
            &mut reference,
            &mut weights,
            &[1, glm5, glm5, 2, glm5, 3],
            &mut cursor,
            6,
        )?;

        let tokens = [1, custom, custom, 2, custom, 3];
        let mut runner = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut cursor = ImageEmbeddingCursor::new(&rows, hidden, custom)?;
        assert_eq!(cursor.image_token_id(), custom);
        let got = prefill_with_images(&mut runner, &mut weights, &tokens, &mut cursor, 4)?;
        cursor.require_exhausted()?;
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        // With other rows the custom placeholders change the logits: they are scattered, not
        // embedded as token 6.
        let other: Vec<f32> = rows.iter().map(|v| -v).collect();
        let mut flipped = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        let mut cursor = ImageEmbeddingCursor::new(&other, hidden, custom)?;
        assert_ne!(
            prefill_with_images(&mut flipped, &mut weights, &tokens, &mut cursor, 6)?,
            want
        );

        // Placeholders are counted by the cursor's id: three against two rows is refused before
        // the pass, without poisoning, clearing any previous pass's stage digests, and the default
        // id is no placeholder here.
        let mut runner = Glm5Runner::new_boxed(cfg.clone(), 64, KvPrecision::F16)?;
        runner.set_stage_digests_enabled(true);
        runner.forward_prefill_chunk(&mut weights, &[1], false)?;
        assert!(!runner.stage_digests().is_empty());
        let mut narrow = ImageEmbeddingCursor::new(&rows[..hidden - 1], hidden - 1, custom)?;
        assert!(matches!(
            runner.forward_prefill_chunk_with_images(&mut weights, &[1], &mut narrow, false),
            Err(Glm5RunnerError::ImageEmbeddingShape { .. })
        ));
        assert!(runner.stage_digests().is_empty());
        runner.forward_prefill_chunk(&mut weights, &[2], false)?;
        assert!(!runner.stage_digests().is_empty());
        let mut cursor = ImageEmbeddingCursor::new(&rows[..2 * hidden], hidden, custom)?;
        assert!(matches!(
            runner.forward_prefill_chunk_with_images(
                &mut weights,
                &[custom, custom, custom],
                &mut cursor,
                false
            ),
            Err(Glm5RunnerError::ImageTokenCountMismatch {
                expected_tokens: 2,
                actual_tokens: 3
            })
        ));
        assert!(runner.stage_digests().is_empty());
        assert_eq!(cursor.consumed_tokens(), 0);
        assert_eq!(runner.seq.cache().seq_len(), 2);
        assert!(!runner.seq.cache().poisoned);
        assert!(
            runner
                .forward_prefill_chunk_with_images(&mut weights, &[1, glm5], &mut cursor, false)
                .is_err()
        );
        assert_eq!(cursor.consumed_tokens(), 0);
        assert_eq!(runner.seq.cache().seq_len(), 2);
        runner.forward_prefill_chunk_with_images(
            &mut weights,
            &[custom, custom],
            &mut cursor,
            false,
        )?;
        assert!(cursor.is_exhausted());
        assert_eq!(runner.seq.cache().seq_len(), 4);
        Ok(())
    }
}
