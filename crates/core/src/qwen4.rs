//! Validated Qwen4 MoE (`qwen4_moe_text` / GGUF `qwen4exp`) configuration and core math.
//!
//! Implements the exact Qwen4-35B-A3B deltas on top of Qwen3.8 (`qwen3_5_text`):
//! - Multi-stream GatedResidual Hyper-Connections (`hc_count = 4`, `hc_lowrank = 256`)
//! - Per-Layer N-gram Embedding (PLE / Engram) hashing, signed-sqrt gating, and dilated Conv1d
//! - Qwen Sparse Attention (QSA) block-compressed indexer cache and top-k selection
//! - Softmax-before-top-k MoE routing with probability renormalization
//!
//! Zero external dependencies, zero I/O, zero `unsafe`, and zero hot-path heap allocations.

use core::cmp::Ordering;
use core::fmt;
use core::num::NonZeroUsize;

use crate::config::{
    AttentionSpec, ConfigError, LayerKind, LinearAttentionSpec, MtpSpec, RopeSpec,
};
use crate::elastic::{EagerHeapAllocator, ElasticAllocError, ElasticAllocator, ElasticSlice};
use crate::ops::{
    MathError, RmsNormConvention, grouped_rms_norm_with_convention, rms_norm_with_convention,
    sigmoid, silu,
};
use crate::rope::{MropePosition, RopeError, RopeTable};
use crate::splitmix64::{GAMMA, mix};

/// Minimum probability sum floor when renormalizing MoE top-k router weights (`2^-14`, F16 min normal).
pub const MOE_NORM_EPS_F32: f32 = 1.0 / 16_384.0;

/// Minimum magnitude clamp inside PLE signed-sqrt gate (`sqrt(max(|s|, 1e-6))`).
pub const PLE_GATE_SQRT_EPS_F64: f64 = 1e-6;

/// Validated GatedResidual Hyper-Connections specification (`hc_count`, `hc_lowrank`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HyperConnectionSpec {
    count: NonZeroUsize,
    low_rank: NonZeroUsize,
}

impl HyperConnectionSpec {
    /// Constructs a validated Hyper-Connection specification (`count >= 2`, `low_rank >= 1`).
    pub fn new(count: usize, low_rank: usize) -> Result<Self, Qwen4Error> {
        let count = NonZeroUsize::new(count)
            .filter(|c| c.get() >= 2)
            .ok_or(Qwen4Error::InvalidHyperConnectionCount(count))?;
        let low_rank =
            NonZeroUsize::new(low_rank).ok_or(Qwen4Error::ZeroDimension("hc_lowrank"))?;
        Ok(Self { count, low_rank })
    }

    #[must_use]
    pub const fn count(self) -> usize {
        self.count.get()
    }

    #[must_use]
    pub const fn low_rank(self) -> usize {
        self.low_rank.get()
    }
}

/// Validated Qwen Sparse Attention (QSA) indexer specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaIndexerSpec {
    num_heads: NonZeroUsize,
    kv_heads: NonZeroUsize,
    head_dim: NonZeroUsize,
    compress_ratio: NonZeroUsize,
    budget: NonZeroUsize,
}

impl QsaIndexerSpec {
    /// Constructs a validated QSA indexer specification.
    pub fn new(
        num_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        compress_ratio: usize,
        budget: usize,
    ) -> Result<Self, Qwen4Error> {
        let num_heads =
            NonZeroUsize::new(num_heads).ok_or(Qwen4Error::ZeroDimension("indexer_n_heads"))?;
        let kv_heads =
            NonZeroUsize::new(kv_heads).ok_or(Qwen4Error::ZeroDimension("indexer_kv_heads"))?;
        if kv_heads.get() != 1 {
            return Err(Qwen4Error::UnsupportedIndexerKvHeads(kv_heads.get()));
        }
        let head_dim =
            NonZeroUsize::new(head_dim).ok_or(Qwen4Error::ZeroDimension("indexer_head_dim"))?;
        let compress_ratio = NonZeroUsize::new(compress_ratio)
            .filter(|r| r.get() >= 2)
            .ok_or(Qwen4Error::InvalidIndexerCompression {
                compress_ratio,
                budget,
            })?;
        let budget = NonZeroUsize::new(budget)
            .filter(|b| {
                b.get() >= compress_ratio.get() && b.get().is_multiple_of(compress_ratio.get())
            })
            .ok_or(Qwen4Error::InvalidIndexerCompression {
                compress_ratio: compress_ratio.get(),
                budget,
            })?;
        if budget.get().checked_add(compress_ratio.get() - 1).is_none()
            || num_heads.get().checked_mul(head_dim.get()).is_none()
        {
            return Err(Qwen4Error::CapacityOverflow);
        }
        Ok(Self {
            num_heads,
            kv_heads,
            head_dim,
            compress_ratio,
            budget,
        })
    }

    #[must_use]
    pub const fn num_heads(self) -> usize {
        self.num_heads.get()
    }

    #[must_use]
    pub const fn kv_heads(self) -> usize {
        self.kv_heads.get()
    }

    #[must_use]
    pub const fn head_dim(self) -> usize {
        self.head_dim.get()
    }

    #[must_use]
    pub const fn compress_ratio(self) -> usize {
        self.compress_ratio.get()
    }

    #[must_use]
    pub const fn budget(self) -> usize {
        self.budget.get()
    }

    /// Maximum number of compressed blocks selected (`budget / compress_ratio`).
    #[must_use]
    pub const fn group_budget(self) -> usize {
        self.budget.get() / self.compress_ratio.get()
    }

    /// Maximum number of KV positions attended in one step (`budget + (compress_ratio - 1)`).
    #[must_use]
    pub const fn max_selected_positions(self) -> usize {
        self.budget.get() + (self.compress_ratio.get() - 1)
    }
}

/// Validated Per-Layer N-gram Embedding (PLE / Engram) specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleSpec {
    layer_index: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    head_dim: usize,
    conv_kernel: usize,
    eos_token_id: u32,
    image_token_id: u32,
    layer_multipliers: Vec<u64>,
    head_offsets: Vec<u64>,
    head_vocab_sizes: Vec<u64>,
}

impl PleSpec {
    /// Constructs a validated PLE specification for a single 0-based layer index.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        layer_index: usize,
        num_layers: usize,
        hidden_size: usize,
        vocab_size: usize,
        ngram_size: usize,
        heads_per_ngram: usize,
        head_dim: usize,
        conv_kernel: usize,
        eos_token_id: u32,
        image_token_id: u32,
        layer_multipliers: Vec<u64>,
        head_offsets: Vec<u64>,
        head_vocab_sizes: Vec<u64>,
    ) -> Result<Self, Qwen4Error> {
        if layer_index >= num_layers {
            return Err(Qwen4Error::PleLayerOutOfRange {
                layer_index,
                num_layers,
            });
        }
        if ngram_size < 2 {
            return Err(Qwen4Error::InvalidPleNgramSize(ngram_size));
        }
        if heads_per_ngram == 0 {
            return Err(Qwen4Error::ZeroDimension("heads_per_ngram"));
        }
        if head_dim == 0 {
            return Err(Qwen4Error::ZeroDimension("ple_head_dim"));
        }
        if conv_kernel == 0 {
            return Err(Qwen4Error::ZeroDimension("ple_conv_kernel"));
        }
        if (conv_kernel - 1).checked_mul(ngram_size).is_none() {
            return Err(Qwen4Error::CapacityOverflow);
        }
        let num_heads = (ngram_size - 1)
            .checked_mul(heads_per_ngram)
            .ok_or(Qwen4Error::CapacityOverflow)?;
        let embed_dim = num_heads
            .checked_mul(head_dim)
            .ok_or(Qwen4Error::CapacityOverflow)?;
        if embed_dim != hidden_size {
            return Err(Qwen4Error::PleEmbedDimMismatch {
                embed_dim,
                hidden_size,
            });
        }
        if (eos_token_id as usize) >= vocab_size || (image_token_id as usize) >= vocab_size {
            return Err(Qwen4Error::InvalidPleMetadata(
                "token_id out of vocab range",
            ));
        }
        if layer_multipliers.len() != ngram_size {
            return Err(Qwen4Error::InvalidPleMetadata(
                "layer_multipliers length != ngram_size",
            ));
        }
        if head_offsets.len() != num_heads || head_vocab_sizes.len() != num_heads {
            return Err(Qwen4Error::InvalidPleMetadata(
                "head_offsets/head_vocab_sizes length != (ngram_size - 1) * heads_per_ngram",
            ));
        }
        for (&off, &sz) in head_offsets.iter().zip(head_vocab_sizes.iter()) {
            if sz == 0 {
                return Err(Qwen4Error::InvalidPleMetadata("zero head_vocab_size"));
            }
            if off.checked_add(sz).is_none() {
                return Err(Qwen4Error::CapacityOverflow);
            }
        }
        Ok(Self {
            layer_index,
            ngram_size,
            heads_per_ngram,
            head_dim,
            conv_kernel,
            eos_token_id,
            image_token_id,
            layer_multipliers,
            head_offsets,
            head_vocab_sizes,
        })
    }

    #[must_use]
    pub const fn layer_index(&self) -> usize {
        self.layer_index
    }

    #[must_use]
    pub const fn ngram_size(&self) -> usize {
        self.ngram_size
    }

    #[must_use]
    pub const fn heads_per_ngram(&self) -> usize {
        self.heads_per_ngram
    }

    #[must_use]
    pub const fn num_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    #[must_use]
    pub const fn conv_kernel(&self) -> usize {
        self.conv_kernel
    }

    /// Dilated causal depthwise Conv1d history length: `(conv_kernel - 1) * ngram_size`.
    #[must_use]
    pub const fn conv_state_len(&self) -> usize {
        (self.conv_kernel - 1) * self.ngram_size
    }

    #[must_use]
    pub const fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    #[must_use]
    pub const fn image_token_id(&self) -> u32 {
        self.image_token_id
    }

    #[must_use]
    pub fn layer_multipliers(&self) -> &[u64] {
        &self.layer_multipliers
    }

    #[must_use]
    pub fn head_offsets(&self) -> &[u64] {
        &self.head_offsets
    }

    #[must_use]
    pub fn head_vocab_sizes(&self) -> &[u64] {
        &self.head_vocab_sizes
    }

    /// Minimum required row count in `per_layer_token_embd.weight`.
    #[must_use]
    pub fn min_table_rows(&self) -> u64 {
        self.head_offsets
            .iter()
            .zip(self.head_vocab_sizes.iter())
            .map(|(&off, &sz)| off.saturating_add(sz))
            .max()
            .unwrap_or(0)
    }
}

/// Validated Mixture-of-Experts FFN specification (`num_experts`, `experts_per_tok`, intermediate dims).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeSpec {
    num_experts: NonZeroUsize,
    experts_per_tok: NonZeroUsize,
    expert_intermediate_size: NonZeroUsize,
    shared_expert_intermediate_size: NonZeroUsize,
}

impl MoeSpec {
    /// Constructs a validated MoE FFN specification.
    pub fn new(
        num_experts: usize,
        experts_per_tok: usize,
        expert_intermediate_size: usize,
        shared_expert_intermediate_size: usize,
    ) -> Result<Self, Qwen4Error> {
        let num_experts =
            NonZeroUsize::new(num_experts).ok_or(Qwen4Error::ZeroDimension("num_experts"))?;
        let experts_per_tok = NonZeroUsize::new(experts_per_tok)
            .ok_or(Qwen4Error::ZeroDimension("num_experts_per_tok"))?;
        if experts_per_tok.get() > num_experts.get() {
            return Err(Qwen4Error::InvalidMoeTopK {
                top_k: experts_per_tok.get(),
                num_experts: num_experts.get(),
            });
        }
        let expert_intermediate_size = NonZeroUsize::new(expert_intermediate_size)
            .ok_or(Qwen4Error::ZeroDimension("moe_intermediate_size"))?;
        let shared_expert_intermediate_size = NonZeroUsize::new(shared_expert_intermediate_size)
            .ok_or(Qwen4Error::ZeroDimension("shared_expert_intermediate_size"))?;
        Ok(Self {
            num_experts,
            experts_per_tok,
            expert_intermediate_size,
            shared_expert_intermediate_size,
        })
    }

    #[must_use]
    pub const fn num_experts(self) -> usize {
        self.num_experts.get()
    }

    #[must_use]
    pub const fn experts_per_tok(self) -> usize {
        self.experts_per_tok.get()
    }

    #[must_use]
    pub const fn expert_intermediate_size(self) -> usize {
        self.expert_intermediate_size.get()
    }

    #[must_use]
    pub const fn shared_expert_intermediate_size(self) -> usize {
        self.shared_expert_intermediate_size.get()
    }
}

/// Canonical validated Qwen4 MoE (`qwen4_moe_text` / GGUF `qwen4exp`) architecture configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Config {
    hidden_size: NonZeroUsize,
    vocab_size: NonZeroUsize,
    max_position_embeddings: NonZeroUsize,
    rms_norm_eps: f32,
    tie_word_embeddings: bool,
    eos_token_id: u32,
    layer_kinds: Vec<LayerKind>,
    hyper_connection: HyperConnectionSpec,
    attention: AttentionSpec,
    indexer: QsaIndexerSpec,
    linear_attention: LinearAttentionSpec,
    moe: MoeSpec,
    rope: RopeSpec,
    ple: Option<PleSpec>,
    mtp: MtpSpec,
}

impl Qwen4Config {
    /// Constructs a validated `Qwen4Config`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hidden_size: usize,
        vocab_size: usize,
        max_position_embeddings: usize,
        rms_norm_eps: f32,
        tie_word_embeddings: bool,
        eos_token_id: u32,
        layer_kinds: Vec<LayerKind>,
        hyper_connection: HyperConnectionSpec,
        attention: AttentionSpec,
        indexer: QsaIndexerSpec,
        linear_attention: LinearAttentionSpec,
        moe: MoeSpec,
        rope: RopeSpec,
        ple: Option<PleSpec>,
        mtp: MtpSpec,
    ) -> Result<Self, Qwen4Error> {
        let hidden_size =
            NonZeroUsize::new(hidden_size).ok_or(Qwen4Error::ZeroDimension("hidden_size"))?;
        let vocab_size =
            NonZeroUsize::new(vocab_size).ok_or(Qwen4Error::ZeroDimension("vocab_size"))?;
        let max_position_embeddings = NonZeroUsize::new(max_position_embeddings)
            .ok_or(Qwen4Error::ZeroDimension("max_position_embeddings"))?;
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
            return Err(Qwen4Error::Config(ConfigError::InvalidRmsNormEps));
        }
        if layer_kinds.is_empty() {
            return Err(Qwen4Error::Config(ConfigError::EmptyLayerSchedule));
        }
        if (eos_token_id as usize) >= vocab_size.get() {
            return Err(Qwen4Error::Config(ConfigError::InvalidTokenId {
                token_id: eos_token_id,
                vocab_size: vocab_size.get(),
            }));
        }
        if rope.rotary_dim() > attention.head_dim() {
            return Err(Qwen4Error::Config(ConfigError::InvalidRotaryDim {
                rotary_dim: rope.rotary_dim(),
                head_dim: attention.head_dim(),
            }));
        }
        if rope.rotary_dim() > indexer.head_dim() {
            return Err(Qwen4Error::Config(ConfigError::InvalidRotaryDim {
                rotary_dim: rope.rotary_dim(),
                head_dim: indexer.head_dim(),
            }));
        }
        if hidden_size
            .get()
            .checked_mul(hyper_connection.count())
            .is_none()
        {
            return Err(Qwen4Error::CapacityOverflow);
        }
        if let Some(ref ple_spec) = ple {
            if ple_spec.layer_index() >= layer_kinds.len() {
                return Err(Qwen4Error::PleLayerOutOfRange {
                    layer_index: ple_spec.layer_index(),
                    num_layers: layer_kinds.len(),
                });
            }
            if ple_spec.num_heads() * ple_spec.head_dim() != hidden_size.get() {
                return Err(Qwen4Error::PleEmbedDimMismatch {
                    embed_dim: ple_spec.num_heads() * ple_spec.head_dim(),
                    hidden_size: hidden_size.get(),
                });
            }
            if (ple_spec.eos_token_id() as usize) >= vocab_size.get()
                || (ple_spec.image_token_id() as usize) >= vocab_size.get()
            {
                return Err(Qwen4Error::InvalidPleMetadata(
                    "PLE token_id out of model vocab range",
                ));
            }
        }
        Ok(Self {
            hidden_size,
            vocab_size,
            max_position_embeddings,
            rms_norm_eps,
            tie_word_embeddings,
            eos_token_id,
            layer_kinds,
            hyper_connection,
            attention,
            indexer,
            linear_attention,
            moe,
            rope,
            ple,
            mtp,
        })
    }

    /// Canonical configuration for `Qwen/Qwen4-35B-A3B` (`qwen4_moe_text` / GGUF `qwen4exp`).
    ///
    /// Matches `docs/spec/qwen4-35b-a3b/config.json` (40 trunk layers = 30 GDN + 10 QSA,
    /// `hc_count=4`, `hc_lowrank=256`, 256 experts top-8, layer-1 PLE Engram, 1 MTP layer).
    pub fn qwen4_35b_a3b() -> Result<Self, Qwen4Error> {
        let mut layer_kinds = Vec::with_capacity(40);
        for idx in 0..40 {
            if (idx + 1) % 4 == 0 {
                layer_kinds.push(LayerKind::FullAttention);
            } else {
                layer_kinds.push(LayerKind::LinearAttention);
            }
        }
        let hc = HyperConnectionSpec::new(4, 256)?;
        let attention = AttentionSpec::new(16, 2, 256, true)?;
        let indexer = QsaIndexerSpec::new(4, 1, 128, 4, 2048)?;
        let linear_attention = LinearAttentionSpec::new(4, 16, 128, 32, 128)?;
        let moe = MoeSpec::new(256, 8, 512, 512)?;
        let rope = RopeSpec::new(10_000_000.0, 64, attention.head_dim(), true, [11, 11, 10])?;
        let head_vocab_sizes: Vec<u64> = vec![
            10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
            10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
            10_000_303, 10_000_339,
        ];
        let mut head_offsets = Vec::with_capacity(head_vocab_sizes.len());
        let mut acc = 0u64;
        for &sz in &head_vocab_sizes {
            head_offsets.push(acc);
            acc += sz;
        }
        // Reference deterministic SplitMix64 multipliers for ple_idx = 0 (overridden by GGUF metadata on load).
        let layer_multipliers = ple_reference_multipliers(0, 0, 3, 248_320);
        let ple = PleSpec::new(
            1,
            40,
            2048,
            248_320,
            3,
            8,
            128,
            4,
            248_044,
            248_056,
            layer_multipliers,
            head_offsets,
            head_vocab_sizes,
        )?;
        let mtp = MtpSpec::new(1, false);
        Self::new(
            2048,
            248_320,
            1_048_576,
            1e-6,
            false,
            248_044,
            layer_kinds,
            hc,
            attention,
            indexer,
            linear_attention,
            moe,
            rope,
            Some(ple),
            mtp,
        )
    }

    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.hidden_size.get()
    }

    #[must_use]
    pub const fn hc_dim(&self) -> usize {
        self.hidden_size.get() * self.hyper_connection.count()
    }

    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size.get()
    }

    #[must_use]
    pub const fn max_position_embeddings(&self) -> usize {
        self.max_position_embeddings.get()
    }

    #[must_use]
    pub const fn rms_norm_eps(&self) -> f32 {
        self.rms_norm_eps
    }

    #[must_use]
    pub const fn tie_word_embeddings(&self) -> bool {
        self.tie_word_embeddings
    }

    #[must_use]
    pub const fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.layer_kinds.len()
    }

    #[must_use]
    pub fn layer_kinds(&self) -> &[LayerKind] {
        &self.layer_kinds
    }

    #[must_use]
    pub fn linear_attention_layer_count(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|&&k| k == LayerKind::LinearAttention)
            .count()
    }

    #[must_use]
    pub fn full_attention_layer_count(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|&&k| k == LayerKind::FullAttention)
            .count()
    }

    #[must_use]
    pub const fn hyper_connection(&self) -> HyperConnectionSpec {
        self.hyper_connection
    }

    #[must_use]
    pub const fn attention(&self) -> AttentionSpec {
        self.attention
    }

    #[must_use]
    pub const fn indexer(&self) -> QsaIndexerSpec {
        self.indexer
    }

    #[must_use]
    pub const fn linear_attention(&self) -> LinearAttentionSpec {
        self.linear_attention
    }

    #[must_use]
    pub const fn moe(&self) -> MoeSpec {
        self.moe
    }

    #[must_use]
    pub const fn rope(&self) -> RopeSpec {
        self.rope
    }

    #[must_use]
    pub fn ple(&self) -> Option<&PleSpec> {
        self.ple.as_ref()
    }

    #[must_use]
    pub const fn mtp(&self) -> MtpSpec {
        self.mtp
    }
}

/// Computes HF's SplitMix64 reference multipliers for a PLE layer (`seed`, `ple_idx`, `ngram_size`).
#[must_use]
pub fn ple_reference_multipliers(
    seed: u64,
    ple_idx: u64,
    ngram_size: usize,
    vocab_size: usize,
) -> Vec<u64> {
    const PRIME_1: u64 = 10_007;
    let half_bound = (((i64::MAX as u64) / (vocab_size.max(1) as u64)) / 2).max(1);
    let mut out = Vec::with_capacity(ngram_size);
    for j in 0..ngram_size {
        // Matches HF `_build_layer_multipliers`: adds GAMMA*(j+1) then `_splitmix64` adds GAMMA again.
        let z = seed
            .wrapping_add(PRIME_1.wrapping_mul(ple_idx))
            .wrapping_add(GAMMA.wrapping_mul((j as u64) + 2));
        out.push(2u64.wrapping_mul(mix(z) % half_bound).wrapping_add(1));
    }
    out
}

/// Replicates a single token embedding `[hidden_size]` across `hc_count` residual streams
/// into `streams_out` (`[hc_count * hidden_size]`).
pub fn hc_init_streams(
    embedding: &[f32],
    hc_count: usize,
    streams_out: &mut [f32],
) -> Result<(), Qwen4Error> {
    if embedding.is_empty() {
        return Err(Qwen4Error::ZeroDimension("hidden_size"));
    }
    if hc_count < 2 {
        return Err(Qwen4Error::InvalidHyperConnectionCount(hc_count));
    }
    let expected = embedding
        .len()
        .checked_mul(hc_count)
        .ok_or(Qwen4Error::CapacityOverflow)?;
    if streams_out.len() != expected {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "streams_out",
            expected,
            actual: streams_out.len(),
        });
    }
    if !embedding.iter().all(|v| v.is_finite()) {
        return Err(Qwen4Error::Math(MathError::NonFiniteValue));
    }
    let h = embedding.len();
    for s in 0..hc_count {
        streams_out[s * h..(s + 1) * h].copy_from_slice(embedding);
    }
    Ok(())
}

/// Applies `SiLU(x / hc_count)` in-place to the low-rank Hyper-Connection projection output.
pub fn hc_scale_and_silu_in_place(down_out: &mut [f32], hc_count: usize) -> Result<(), Qwen4Error> {
    if hc_count < 2 {
        return Err(Qwen4Error::InvalidHyperConnectionCount(hc_count));
    }
    let inv_hc = 1.0_f32 / (hc_count as f32);
    for &v in down_out.iter() {
        if !v.is_finite() {
            return Err(Qwen4Error::Math(MathError::NonFiniteValue));
        }
    }
    for v in down_out.iter_mut() {
        *v = silu(*v * inv_hc);
    }
    Ok(())
}

/// Computes the stream-mean gated residual input:
/// `mixed_out[d] = (1 / hc_count) * sum_{s=0..hc_count} sigmoid(up_out[s, d]) * normed_streams[s, d]`.
pub fn hc_apply_gates_and_mean(
    normed_streams: &[f32],
    up_out: &[f32],
    hc_count: usize,
    mixed_out: &mut [f32],
) -> Result<(), Qwen4Error> {
    if hc_count < 2 {
        return Err(Qwen4Error::InvalidHyperConnectionCount(hc_count));
    }
    let h = mixed_out.len();
    if h == 0 {
        return Err(Qwen4Error::ZeroDimension("hidden_size"));
    }
    let expected = h
        .checked_mul(hc_count)
        .ok_or(Qwen4Error::CapacityOverflow)?;
    if normed_streams.len() != expected {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "normed_streams",
            expected,
            actual: normed_streams.len(),
        });
    }
    if up_out.len() != expected {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "up_out",
            expected,
            actual: up_out.len(),
        });
    }
    let inv_hc = 1.0_f64 / (hc_count as f64);
    for (d, dst) in mixed_out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for s in 0..hc_count {
            let r = normed_streams[s * h + d];
            let u = up_out[s * h + d];
            if !r.is_finite() || !u.is_finite() {
                return Err(Qwen4Error::Math(MathError::NonFiniteValue));
            }
            acc += f64::from(sigmoid(u)) * f64::from(r);
        }
        let val = (acc * inv_hc) as f32;
        if !val.is_finite() {
            return Err(Qwen4Error::Math(MathError::NonFiniteValue));
        }
        *dst = val;
    }
    Ok(())
}

/// Computes per-stream Hyper-Connection injection scales `alpha[s] = 2 * sigmoid(inject_out[s] / hc_count)`.
pub fn hc_compute_inject_alpha(
    inject_out: &[f32],
    hc_count: usize,
    alpha_out: &mut [f32],
) -> Result<(), Qwen4Error> {
    if hc_count < 2 {
        return Err(Qwen4Error::InvalidHyperConnectionCount(hc_count));
    }
    if inject_out.len() != hc_count {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "inject_out",
            expected: hc_count,
            actual: inject_out.len(),
        });
    }
    if alpha_out.len() != hc_count {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "alpha_out",
            expected: hc_count,
            actual: alpha_out.len(),
        });
    }
    let inv_hc = 1.0_f32 / (hc_count as f32);
    for (&x, dst) in inject_out.iter().zip(alpha_out.iter_mut()) {
        if !x.is_finite() {
            return Err(Qwen4Error::Math(MathError::NonFiniteValue));
        }
        *dst = 2.0_f32 * sigmoid(x * inv_hc);
    }
    Ok(())
}

/// Checks the `hc_combine_in_place` operands (`alpha.len() >= 2` streams of `sublayer_out.len()`
/// elements, all finite) and returns the hidden size `h`.
///
/// Shared by the reference kernel below and by backend builds of the same loop, so the operand
/// contract has one owner.
pub fn hc_combine_check(
    streams: &[f32],
    alpha: &[f32],
    sublayer_out: &[f32],
) -> Result<usize, Qwen4Error> {
    let hc_count = alpha.len();
    let h = sublayer_out.len();
    if hc_count < 2 {
        return Err(Qwen4Error::InvalidHyperConnectionCount(hc_count));
    }
    if h == 0 {
        return Err(Qwen4Error::ZeroDimension("hidden_size"));
    }
    let expected = h
        .checked_mul(hc_count)
        .ok_or(Qwen4Error::CapacityOverflow)?;
    if streams.len() != expected {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "streams",
            expected,
            actual: streams.len(),
        });
    }
    if !alpha.iter().all(|v| v.is_finite())
        || !sublayer_out.iter().all(|v| v.is_finite())
        || !streams.iter().all(|v| v.is_finite())
    {
        return Err(Qwen4Error::Math(MathError::NonFiniteValue));
    }
    Ok(h)
}

/// Adds scaled sublayer output `alpha[s] * sublayer_out` into each Hyper-Connection stream `s`.
///
/// Validates finiteness of all inputs and outputs before mutating `streams`.
pub fn hc_combine_in_place(
    streams: &mut [f32],
    alpha: &[f32],
    sublayer_out: &[f32],
) -> Result<(), Qwen4Error> {
    let h = hc_combine_check(streams, alpha, sublayer_out)?;
    // Validate no overflow before mutating streams.
    for (s, &a) in alpha.iter().enumerate() {
        let base = s * h;
        for d in 0..h {
            let next = a.mul_add(sublayer_out[d], streams[base + d]);
            if !next.is_finite() {
                return Err(Qwen4Error::Math(MathError::NonFiniteValue));
            }
        }
    }
    for (s, &a) in alpha.iter().enumerate() {
        let base = s * h;
        for d in 0..h {
            streams[base + d] = a.mul_add(sublayer_out[d], streams[base + d]);
        }
    }
    Ok(())
}

/// Heap-allocated recurrent state for a Qwen4 PLE / Engram layer.
#[derive(Debug, Clone)]
pub struct PleState {
    ngram_size: usize,
    conv_kernel: usize,
    hc_dim: usize,
    eos_token_id: u32,
    /// Previous `ngram_size - 1` tokens in most-recent-first order (`[tok[t-1], tok[t-2], ...]`).
    prev_tokens: Box<[u32]>,
    /// Dilated depthwise Conv1d history `[hc_dim * state_len]` in `[channel, slot]` order,
    /// where `state_len = (conv_kernel - 1) * ngram_size` and slot `0` is oldest (`t - state_len`).
    conv_history: Box<[f32]>,
}

impl PleState {
    /// Allocates zero-initialized PLE state on the heap (`prev_tokens` initialized to `eos_token_id`).
    pub fn new_boxed(spec: &PleSpec, hc_dim: usize) -> Result<Box<Self>, Qwen4Error> {
        if hc_dim == 0 {
            return Err(Qwen4Error::ZeroDimension("hc_dim"));
        }
        let state_len = spec.conv_state_len();
        let hist_elems = hc_dim
            .checked_mul(state_len)
            .ok_or(Qwen4Error::CapacityOverflow)?;
        Ok(Box::new(Self {
            ngram_size: spec.ngram_size(),
            conv_kernel: spec.conv_kernel(),
            hc_dim,
            eos_token_id: spec.eos_token_id(),
            prev_tokens: vec![spec.eos_token_id(); spec.ngram_size() - 1].into_boxed_slice(),
            conv_history: vec![0.0_f32; hist_elems].into_boxed_slice(),
        }))
    }

    /// Resets token context to `[eos_token_id; ngram_size - 1]` and conv history to zeros.
    pub fn reset(&mut self) {
        self.prev_tokens.fill(self.eos_token_id);
        self.conv_history.fill(0.0_f32);
    }

    /// Copies state from `other` (used for atomic speculative/prefix rollback).
    pub fn copy_from(&mut self, other: &Self) -> Result<(), Qwen4Error> {
        if self.ngram_size != other.ngram_size
            || self.conv_kernel != other.conv_kernel
            || self.hc_dim != other.hc_dim
            || self.eos_token_id != other.eos_token_id
        {
            return Err(Qwen4Error::StateMismatch);
        }
        self.prev_tokens.copy_from_slice(&other.prev_tokens);
        self.conv_history.copy_from_slice(&other.conv_history);
        Ok(())
    }

    #[must_use]
    pub fn prev_tokens(&self) -> &[u32] {
        &self.prev_tokens
    }

    #[must_use]
    pub fn conv_history(&self) -> &[f32] {
        &self.conv_history
    }

    /// Total heap bytes backing the n-gram predecessor window and dilated convolution history.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        core::mem::size_of_val(&*self.prev_tokens)
            .saturating_add(core::mem::size_of_val(&*self.conv_history))
    }

    /// Pushes `token_id` as the newest predecessor token (`prev_tokens[0] = token_id`).
    pub fn push_token(&mut self, token_id: u32) {
        if !self.prev_tokens.is_empty() {
            self.prev_tokens
                .copy_within(0..self.prev_tokens.len() - 1, 1);
            self.prev_tokens[0] = token_id;
        }
    }

    /// Restores the n-gram predecessor window and dilated convolution history from streamed
    /// state, validating exact slice lengths and finiteness before mutating any field.
    pub fn restore_raw(
        &mut self,
        prev_tokens: &[u32],
        conv_history: &[f32],
    ) -> Result<(), Qwen4Error> {
        if prev_tokens.len() != self.prev_tokens.len() {
            return Err(Qwen4Error::SliceLengthMismatch {
                name: "ple prev_tokens",
                expected: self.prev_tokens.len(),
                actual: prev_tokens.len(),
            });
        }
        if conv_history.len() != self.conv_history.len() {
            return Err(Qwen4Error::SliceLengthMismatch {
                name: "ple conv_history",
                expected: self.conv_history.len(),
                actual: conv_history.len(),
            });
        }
        if !conv_history.iter().all(|v| v.is_finite()) {
            return Err(Qwen4Error::Math(MathError::NonFiniteValue));
        }
        self.prev_tokens.copy_from_slice(prev_tokens);
        self.conv_history.copy_from_slice(conv_history);
        Ok(())
    }
}

/// Builds the EOS-cut N-gram window `[c_0, c_1, ..., c_{N-1}]` for `token_id` given
/// `prev_tokens = [tok[t-1], tok[t-2], ...]`.
///
/// Matches Qwen4's exact rule: `c_0 = token_id` (even when `token_id == eos_token_id`, it does
/// not cut predecessors); for `s >= 1`, any predecessor `== eos_token_id` cuts `c_s..c_{N-1}`
/// to `eos_token_id`.
pub fn ple_build_ngram_window(
    token_id: u32,
    prev_tokens: &[u32],
    eos_token_id: u32,
    window_out: &mut [u32],
) -> Result<(), Qwen4Error> {
    let expected = prev_tokens
        .len()
        .checked_add(1)
        .ok_or(Qwen4Error::CapacityOverflow)?;
    if expected < 2 {
        return Err(Qwen4Error::InvalidPleNgramSize(expected));
    }
    if window_out.len() != expected {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "window_out",
            expected,
            actual: window_out.len(),
        });
    }
    window_out[0] = token_id;
    let mut cut = false;
    for (idx, &prev) in prev_tokens.iter().enumerate() {
        if prev == eos_token_id {
            cut = true;
        }
        window_out[idx + 1] = if cut { eos_token_id } else { prev };
    }
    Ok(())
}

/// Computes the `ple.num_heads()` table row indices inside `per_layer_token_embd.weight`
/// for one N-gram window (`window.len() == spec.ngram_size()`).
pub fn ple_compute_row_indices(
    spec: &PleSpec,
    window: &[u32],
    rows_out: &mut [u64],
) -> Result<(), Qwen4Error> {
    if window.len() != spec.ngram_size() {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "window",
            expected: spec.ngram_size(),
            actual: window.len(),
        });
    }
    if rows_out.len() != spec.num_heads() {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "rows_out",
            expected: spec.num_heads(),
            actual: rows_out.len(),
        });
    }
    let mults = spec.layer_multipliers();
    let offsets = spec.head_offsets();
    let sizes = spec.head_vocab_sizes();
    let hpn = spec.heads_per_ngram();

    let mut mixed = u64::from(window[0]).wrapping_mul(mults[0]);
    for n in 2..=spec.ngram_size() {
        mixed ^= u64::from(window[n - 1]).wrapping_mul(mults[n - 1]);
        let base_h = (n - 2) * hpn;
        for g in 0..hpn {
            let h = base_h + g;
            rows_out[h] = (mixed % sizes[h]) + offsets[h];
        }
    }
    Ok(())
}

/// Applies PLE per-stream signed-sqrt gating, grouped pre-conv RMSNorm, dilated causal depthwise
/// Conv1d (`dilation = ngram_size`, SiLU activation), and residual injection `R' = R + v + y_conv`.
///
/// Atomic on error: validates all values finite before updating `state.conv_history` or `streams_out`.
#[allow(clippy::too_many_arguments)]
pub fn ple_gate_conv_and_inject(
    streams: &[f32],
    ple_key_normed: &[f32],
    ple_value: &[f32],
    ple_query_normed: &[f32],
    norm_conv_weight: &[f32],
    conv_weight: &[f32],
    hc_count: usize,
    norm_convention: RmsNormConvention,
    eps: f32,
    state: &mut PleState,
    v_scratch: &mut [f32],
    v_norm_scratch: &mut [f32],
    streams_out: &mut [f32],
) -> Result<(), Qwen4Error> {
    if hc_count < 2 {
        return Err(Qwen4Error::InvalidHyperConnectionCount(hc_count));
    }
    let h = ple_value.len();
    if h == 0 {
        return Err(Qwen4Error::ZeroDimension("hidden_size"));
    }
    let hc_dim = h
        .checked_mul(hc_count)
        .ok_or(Qwen4Error::CapacityOverflow)?;
    if state.hc_dim != hc_dim {
        return Err(Qwen4Error::StateMismatch);
    }
    for (name, slice, expected) in [
        ("streams", streams, hc_dim),
        ("ple_key_normed", ple_key_normed, hc_dim),
        ("ple_query_normed", ple_query_normed, hc_dim),
        ("norm_conv_weight", norm_conv_weight, hc_dim),
    ] {
        if slice.len() != expected {
            return Err(Qwen4Error::SliceLengthMismatch {
                name,
                expected,
                actual: slice.len(),
            });
        }
    }
    let conv_expected = hc_dim
        .checked_mul(state.conv_kernel)
        .ok_or(Qwen4Error::CapacityOverflow)?;
    if conv_weight.len() != conv_expected {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "conv_weight",
            expected: conv_expected,
            actual: conv_weight.len(),
        });
    }
    if v_scratch.len() != hc_dim {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "v_scratch",
            expected: hc_dim,
            actual: v_scratch.len(),
        });
    }
    if v_norm_scratch.len() != hc_dim {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "v_norm_scratch",
            expected: hc_dim,
            actual: v_norm_scratch.len(),
        });
    }
    if streams_out.len() != hc_dim {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "streams_out",
            expected: hc_dim,
            actual: streams_out.len(),
        });
    }
    if !streams.iter().all(|v| v.is_finite())
        || !ple_key_normed.iter().all(|v| v.is_finite())
        || !ple_value.iter().all(|v| v.is_finite())
        || !ple_query_normed.iter().all(|v| v.is_finite())
        || !conv_weight.iter().all(|v| v.is_finite())
    {
        return Err(Qwen4Error::Math(MathError::NonFiniteValue));
    }

    // 1. Per-stream signed-sqrt sigmoid gate: g_c = sigmoid(sgn(s_c) * sqrt(max(|s_c|, 1e-6)))
    let inv_sqrt_h = 1.0_f64 / (h as f64).sqrt();
    for c in 0..hc_count {
        let base = c * h;
        let mut dot = 0.0_f64;
        for d in 0..h {
            dot += f64::from(ple_key_normed[base + d]) * f64::from(ple_query_normed[base + d]);
        }
        let s = dot * inv_sqrt_h;
        // Match PyTorch torch.sign / ggml_sgn: sgn(0.0) == 0.0 (Rust's f64::signum returns +1.0).
        let sgn = if s > 0.0 {
            1.0_f64
        } else if s < 0.0 {
            -1.0_f64
        } else {
            0.0_f64
        };
        let gate_in = (sgn * s.abs().max(PLE_GATE_SQRT_EPS_F64).sqrt()) as f32;
        if !gate_in.is_finite() {
            return Err(Qwen4Error::Math(MathError::NonFiniteValue));
        }
        let g = sigmoid(gate_in);
        for d in 0..h {
            let v_val = g * ple_value[d];
            if !v_val.is_finite() {
                return Err(Qwen4Error::Math(MathError::NonFiniteValue));
            }
            v_scratch[base + d] = v_val;
        }
    }

    // 2. Pre-conv grouped RMSNorm across the `hc_count` streams.
    grouped_rms_norm_with_convention(
        v_scratch,
        hc_count,
        norm_conv_weight,
        norm_convention,
        eps,
        v_norm_scratch,
    )?;

    // 3. Dilated causal depthwise Conv1d (dilation = ngram_size) + SiLU + residual add.
    // Stage outputs in `v_scratch` (leaving `v_norm_scratch` intact for history commit) and copy
    // to `streams_out` only after all channels succeed, keeping both state and output atomic.
    let k = state.conv_kernel;
    let d = state.ngram_size;
    let state_len = (k - 1) * d;
    for ch in 0..hc_dim {
        let w = &conv_weight[ch * k..(ch + 1) * k];
        let mut acc = 0.0_f32;
        if state_len > 0 {
            let hist = &state.conv_history[ch * state_len..(ch + 1) * state_len];
            for tap in 0..(k - 1) {
                acc = w[tap].mul_add(hist[tap * d], acc);
            }
        }
        acc = w[k - 1].mul_add(v_norm_scratch[ch], acc);
        let y_conv = silu(acc);
        let out_val = streams[ch] + v_scratch[ch] + y_conv;
        if !acc.is_finite() || !y_conv.is_finite() || !out_val.is_finite() {
            return Err(Qwen4Error::Math(MathError::NonFiniteValue));
        }
        v_scratch[ch] = out_val;
    }
    streams_out.copy_from_slice(v_scratch);

    // 4. Commit conv history slide only after all channels succeeded.
    if state_len > 0 {
        for (hist, &x) in state
            .conv_history
            .chunks_exact_mut(state_len)
            .zip(v_norm_scratch.iter())
        {
            hist.copy_within(1..state_len, 0);
            hist[state_len - 1] = x;
        }
    }
    Ok(())
}

/// Heap-allocated QSA Indexer key cache (raw per-token keys + compressed block-pooled keys).
///
/// The raw keys, pooled block keys, and block positions live on elastic backing: an
/// allocator decides whether the whole `max_seq_len` span is committed up front (the
/// eager default) or committed per token through [`Self::reserve_tokens`]. Newly
/// committed elements read as zero, which is what the pool accumulation and the
/// `MropePosition::text(0)` default require.
#[derive(Debug)]
pub struct QsaIndexerCache {
    spec: QsaIndexerSpec,
    max_seq_len: usize,
    seq_len: usize,
    pooled_blocks: usize,
    /// Raw un-normed, un-rotated keys `[max_seq_len * head_dim]`.
    raw_k: Box<dyn ElasticSlice<f32>>,
    /// Compressed, RMSNorm'd, IMRoPE'd block keys `[max_seq_len / compress_ratio * head_dim]`.
    pooled_k: Box<dyn ElasticSlice<f32>>,
    /// M-RoPE position of the first token (`r*g`) in each started block `[max_seq_len.div_ceil(compress_ratio)]`.
    block_first_pos: Box<dyn ElasticSlice<MropePosition>>,
    /// Reusable head scratch for block mean + norm + RoPE (zero hot-path allocs).
    mean_scratch: Box<[f32]>,
    pooled_scratch: Box<[f32]>,
}

impl QsaIndexerCache {
    /// Allocates QSA indexer storage on the heap for up to `max_seq_len` tokens.
    pub fn new_boxed(spec: QsaIndexerSpec, max_seq_len: usize) -> Result<Box<Self>, Qwen4Error> {
        Self::new_boxed_with_allocator(spec, max_seq_len, &EagerHeapAllocator)
    }

    /// Allocates the QSA indexer storage over `allocator`'s backing for up to
    /// `max_seq_len` tokens: the whole span is reserved, the allocator decides how much
    /// is committed now.
    pub fn new_boxed_with_allocator(
        spec: QsaIndexerSpec,
        max_seq_len: usize,
        allocator: &dyn ElasticAllocator,
    ) -> Result<Box<Self>, Qwen4Error> {
        if max_seq_len == 0 {
            return Err(Qwen4Error::ZeroDimension("max_seq_len"));
        }
        let head_dim = spec.head_dim();
        let max_blocks = max_seq_len / spec.compress_ratio();
        let max_started_blocks = max_seq_len.div_ceil(spec.compress_ratio());
        let raw_elems = max_seq_len
            .checked_mul(head_dim)
            .ok_or(Qwen4Error::CapacityOverflow)?;
        let pooled_elems = max_blocks
            .checked_mul(head_dim)
            .ok_or(Qwen4Error::CapacityOverflow)?;
        let alloc = |err: ElasticAllocError| match err {
            ElasticAllocError::CapacityOverflow => Qwen4Error::CapacityOverflow,
            other => Qwen4Error::Elastic(other),
        };
        Ok(Box::new(Self {
            spec,
            max_seq_len,
            seq_len: 0,
            pooled_blocks: 0,
            raw_k: allocator.alloc_f32(raw_elems, 0).map_err(alloc)?,
            pooled_k: allocator.alloc_f32(pooled_elems, 0).map_err(alloc)?,
            block_first_pos: allocator
                .alloc_mrope(max_started_blocks, 0)
                .map_err(alloc)?,
            mean_scratch: vec![0.0_f32; head_dim].into_boxed_slice(),
            pooled_scratch: vec![0.0_f32; head_dim].into_boxed_slice(),
        }))
    }

    /// Commits raw-key, pooled-key, and block-position storage for at least
    /// `target_tokens` tokens (the pooled span follows the completed blocks of the same
    /// count, plus the started block's position).
    pub fn reserve_tokens(&mut self, target_tokens: usize) -> Result<(), Qwen4Error> {
        if target_tokens > self.max_seq_len {
            return Err(Qwen4Error::IndexerCacheFull {
                max_seq_len: self.max_seq_len,
            });
        }
        let head_dim = self.spec.head_dim();
        let r = self.spec.compress_ratio();
        let raw_elems = target_tokens
            .checked_mul(head_dim)
            .ok_or(Qwen4Error::CapacityOverflow)?;
        let pooled_elems = (target_tokens / r)
            .checked_mul(head_dim)
            .ok_or(Qwen4Error::CapacityOverflow)?;
        let pos_elems = target_tokens.div_ceil(r);
        self.raw_k
            .commit_to(raw_elems)
            .map_err(Qwen4Error::Elastic)?;
        self.pooled_k
            .commit_to(pooled_elems)
            .map_err(Qwen4Error::Elastic)?;
        self.block_first_pos
            .commit_to(pos_elems)
            .map_err(Qwen4Error::Elastic)?;
        Ok(())
    }

    /// Releases storage past `keep_tokens`, never discarding the cache's active tokens.
    pub fn shrink_tokens(&mut self, keep_tokens: usize) -> Result<(), Qwen4Error> {
        let keep = keep_tokens.max(self.seq_len).min(self.max_seq_len);
        let head_dim = self.spec.head_dim();
        let r = self.spec.compress_ratio();
        self.raw_k
            .shrink_to(keep.saturating_mul(head_dim))
            .map_err(Qwen4Error::Elastic)?;
        self.pooled_k
            .shrink_to((keep / r).saturating_mul(head_dim))
            .map_err(Qwen4Error::Elastic)?;
        self.block_first_pos
            .shrink_to(keep.div_ceil(r))
            .map_err(Qwen4Error::Elastic)?;
        Ok(())
    }

    /// Bytes physically backing the raw keys, pooled keys, and block positions right now.
    #[must_use]
    pub fn committed_bytes(&self) -> usize {
        self.raw_k
            .committed_bytes()
            .saturating_add(self.pooled_k.committed_bytes())
            .saturating_add(self.block_first_pos.committed_bytes())
    }

    /// Exact per-token byte cost of the raw keys, pooled keys, and block positions
    /// (`raw_k + pooled_k / r + one position per started block`).
    #[must_use]
    pub fn bytes_per_token(spec: QsaIndexerSpec) -> usize {
        let head_dim = spec.head_dim();
        let r = spec.compress_ratio();
        let raw = head_dim.saturating_mul(core::mem::size_of::<f32>());
        let pooled = raw.div_ceil(r);
        let positions = core::mem::size_of::<MropePosition>().div_ceil(r);
        raw.saturating_add(pooled).saturating_add(positions)
    }

    #[must_use]
    pub const fn spec(&self) -> QsaIndexerSpec {
        self.spec
    }

    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[must_use]
    pub const fn pooled_blocks(&self) -> usize {
        self.pooled_blocks
    }

    /// Total heap bytes reserved by raw keys, pooled block keys, block positions, and
    /// scratch slices.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        self.raw_k
            .reserved_bytes()
            .saturating_add(self.pooled_k.reserved_bytes())
            .saturating_add(self.block_first_pos.reserved_bytes())
            .saturating_add(core::mem::size_of_val(&*self.mean_scratch))
            .saturating_add(core::mem::size_of_val(&*self.pooled_scratch))
    }

    /// Returns the flat `[pooled_blocks * head_dim]` slice of completed pooled indexer keys.
    #[must_use]
    pub fn pooled_k_slice(&self) -> &[f32] {
        &self.pooled_k.as_slice()[..self.pooled_blocks * self.spec.head_dim()]
    }

    /// The `[seq_len * head_dim]` slice of raw per-token indexer keys written so far.
    #[must_use]
    pub fn raw_k_active(&self) -> &[f32] {
        &self.raw_k.as_slice()[..self.seq_len * self.spec.head_dim()]
    }

    /// The first-token M-RoPE position of every block started so far: the `seq_len /
    /// compress_ratio` completed blocks plus, when `seq_len % compress_ratio != 0`, the one
    /// open block whose position `append_raw_k_and_pool` recorded at its first token.
    ///
    /// Closing that open block later reads `block_first_pos[open_block]`, so a state
    /// snapshot must carry all `seq_len.div_ceil(compress_ratio)` positions, not just the
    /// completed ones.
    #[must_use]
    pub fn block_first_pos_active(&self) -> &[MropePosition] {
        &self.block_first_pos.as_slice()[..self.seq_len.div_ceil(self.spec.compress_ratio())]
    }

    /// Restores raw keys, pooled block keys, and block first-positions from streamed state,
    /// validating `seq_len` and every slice length and float before mutating any field.
    ///
    /// `block_first_pos` must carry exactly `seq_len.div_ceil(compress_ratio)` positions: the
    /// completed blocks plus the open block when `seq_len` is not a multiple of
    /// `compress_ratio`, so the next completed block pools with the correct first position.
    pub fn restore_raw(
        &mut self,
        seq_len: usize,
        raw_k: &[f32],
        pooled_k: &[f32],
        block_first_pos: &[MropePosition],
    ) -> Result<(), Qwen4Error> {
        let head_dim = self.spec.head_dim();
        let r = self.spec.compress_ratio();
        if seq_len > self.max_seq_len {
            return Err(Qwen4Error::IndexerCacheFull {
                max_seq_len: self.max_seq_len,
            });
        }
        let expected_raw = seq_len
            .checked_mul(head_dim)
            .ok_or(Qwen4Error::CapacityOverflow)?;
        let expected_pooled = (seq_len / r)
            .checked_mul(head_dim)
            .ok_or(Qwen4Error::CapacityOverflow)?;
        let expected_pos = seq_len.div_ceil(r);
        if raw_k.len() != expected_raw {
            return Err(Qwen4Error::SliceLengthMismatch {
                name: "indexer raw_k",
                expected: expected_raw,
                actual: raw_k.len(),
            });
        }
        if pooled_k.len() != expected_pooled {
            return Err(Qwen4Error::SliceLengthMismatch {
                name: "indexer pooled_k",
                expected: expected_pooled,
                actual: pooled_k.len(),
            });
        }
        if block_first_pos.len() != expected_pos {
            return Err(Qwen4Error::SliceLengthMismatch {
                name: "indexer block_first_pos",
                expected: expected_pos,
                actual: block_first_pos.len(),
            });
        }
        if !raw_k.iter().all(|v| v.is_finite()) || !pooled_k.iter().all(|v| v.is_finite()) {
            return Err(Qwen4Error::Math(MathError::NonFiniteValue));
        }
        // Auto-commit: the restored spans' backing exists before any byte lands in it.
        self.reserve_tokens(seq_len)?;
        self.raw_k.as_mut_slice()[..expected_raw].copy_from_slice(raw_k);
        self.pooled_k.as_mut_slice()[..expected_pooled].copy_from_slice(pooled_k);
        self.block_first_pos.as_mut_slice()[..expected_pos].copy_from_slice(block_first_pos);
        self.seq_len = seq_len;
        self.pooled_blocks = seq_len / r;
        Ok(())
    }

    /// Resets sequence length and pooled block count to 0.
    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.pooled_blocks = 0;
    }

    /// Rolls back the cache to `new_seq_len <= self.seq_len` in O(1).
    pub fn truncate_to(&mut self, new_seq_len: usize) -> Result<(), Qwen4Error> {
        if new_seq_len > self.seq_len {
            return Err(Qwen4Error::InvalidTruncate {
                target: new_seq_len,
                current: self.seq_len,
            });
        }
        self.seq_len = new_seq_len;
        self.pooled_blocks = new_seq_len / self.spec.compress_ratio();
        Ok(())
    }

    /// Appends one raw indexer key (`head_dim` floats) at `position`.
    ///
    /// Whenever a full `compress_ratio`-token block completes, computes
    /// `IMRoPE(RMSNorm(mean(raw_k[4g..4g+r])), pos[4g])` and stores it into `pooled_k[g]`.
    /// Atomic on error: leaves `seq_len` and `pooled_blocks` unchanged on validation failure.
    pub fn append_raw_k_and_pool(
        &mut self,
        raw_k_in: &[f32],
        k_norm_weight: &[f32],
        norm_convention: RmsNormConvention,
        eps: f32,
        rope: &RopeTable,
        position: MropePosition,
    ) -> Result<(), Qwen4Error> {
        let head_dim = self.spec.head_dim();
        let r = self.spec.compress_ratio();
        if self.seq_len >= self.max_seq_len {
            return Err(Qwen4Error::IndexerCacheFull {
                max_seq_len: self.max_seq_len,
            });
        }
        if raw_k_in.len() != head_dim {
            return Err(Qwen4Error::SliceLengthMismatch {
                name: "raw_k_in",
                expected: head_dim,
                actual: raw_k_in.len(),
            });
        }
        if !raw_k_in.iter().all(|v| v.is_finite()) {
            return Err(Qwen4Error::Math(MathError::NonFiniteValue));
        }

        // Auto-commit: the token's raw key and its block's pooled key/position storage
        // exist before any write touches them.
        self.reserve_tokens(self.seq_len + 1)?;

        let pos_idx = self.seq_len;
        let block_idx = pos_idx / r;
        let offset_in_block = pos_idx % r;
        let completes_block = offset_in_block + 1 == r;

        if completes_block {
            let block_start_tok = block_idx * r;
            let inv_r = 1.0_f64 / (r as f64);
            for (d, &rk_d) in raw_k_in.iter().enumerate() {
                let mut sum = 0.0_f64;
                for j in 0..(r - 1) {
                    sum += f64::from(self.raw_k.as_slice()[(block_start_tok + j) * head_dim + d]);
                }
                sum += f64::from(rk_d);
                let mean = (sum * inv_r) as f32;
                if !mean.is_finite() {
                    return Err(Qwen4Error::Math(MathError::NonFiniteValue));
                }
                self.mean_scratch[d] = mean;
            }
            rms_norm_with_convention(
                &self.mean_scratch,
                k_norm_weight,
                norm_convention,
                eps,
                &mut self.pooled_scratch,
            )?;
            let first_pos = if offset_in_block == 0 {
                position
            } else {
                self.block_first_pos.as_slice()[block_idx]
            };
            rope.apply_head_in_place(&mut self.pooled_scratch, first_pos)?;
            if !self.pooled_scratch.iter().all(|v| v.is_finite()) {
                return Err(Qwen4Error::Math(MathError::NonFiniteValue));
            }
            self.pooled_k.as_mut_slice()[block_idx * head_dim..(block_idx + 1) * head_dim]
                .copy_from_slice(&self.pooled_scratch);
            self.pooled_blocks = block_idx + 1;
        } else if offset_in_block == 0 {
            self.block_first_pos.as_mut_slice()[block_idx] = position;
        }

        self.raw_k.as_mut_slice()[pos_idx * head_dim..(pos_idx + 1) * head_dim]
            .copy_from_slice(raw_k_in);
        self.seq_len = pos_idx + 1;
        Ok(())
    }

    /// Selects the visible KV positions for the newest token (`seq_len - 1`) into
    /// `selected_positions_out` in strictly increasing order, returning the number of positions.
    ///
    /// - When `pooled_blocks <= group_budget`: fast-paths to dense causal positions `0..seq_len`.
    /// - Otherwise: scores every complete block `g in 0..pooled_blocks` via
    ///   `(1/sqrt(head_dim)) * sum_{h=0..n_heads} ReLU(dot(q_idx[h], k_pool[g]))`, picks top
    ///   `group_budget` blocks (tie-breaking by lower block index), expands each to `r` positions,
    ///   and appends the `seq_len % r` incomplete tail positions.
    pub fn select_visible_positions(
        &self,
        q_idx: &[f32],
        block_scores_scratch: &mut [f32],
        block_indices_scratch: &mut [usize],
        selected_positions_out: &mut [usize],
    ) -> Result<usize, Qwen4Error> {
        self.select_visible_positions_at(
            self.seq_len,
            q_idx,
            block_scores_scratch,
            block_indices_scratch,
            selected_positions_out,
        )
    }

    /// Selects the visible KV positions for the token at `prefix_len - 1` using only the cache
    /// state that existed when that token was the newest: the first `prefix_len` raw keys and the
    /// pooled blocks completed within them. Pooled blocks and raw keys never change once written,
    /// so the result equals what `select_visible_positions` returned at that length.
    pub fn select_visible_positions_at(
        &self,
        prefix_len: usize,
        q_idx: &[f32],
        block_scores_scratch: &mut [f32],
        block_indices_scratch: &mut [usize],
        selected_positions_out: &mut [usize],
    ) -> Result<usize, Qwen4Error> {
        let head_dim = self.spec.head_dim();
        let n_heads = self.spec.num_heads();
        let r = self.spec.compress_ratio();
        let group_budget = self.spec.group_budget();

        let g_vis = self.pooled_blocks_at(prefix_len)?;
        let expected_q = n_heads * head_dim;
        if q_idx.len() != expected_q {
            return Err(Qwen4Error::SliceLengthMismatch {
                name: "q_idx",
                expected: expected_q,
                actual: q_idx.len(),
            });
        }
        if !q_idx.iter().all(|v| v.is_finite()) {
            return Err(Qwen4Error::Math(MathError::NonFiniteValue));
        }

        let tail_start = g_vis * r;
        let tail_len = prefix_len - tail_start;

        if g_vis <= group_budget {
            let total = prefix_len;
            if selected_positions_out.len() < total {
                return Err(Qwen4Error::SliceLengthMismatch {
                    name: "selected_positions_out",
                    expected: total,
                    actual: selected_positions_out.len(),
                });
            }
            for (i, slot) in selected_positions_out.iter_mut().take(total).enumerate() {
                *slot = i;
            }
            return Ok(total);
        }

        let total = group_budget * r + tail_len;
        if selected_positions_out.len() < total {
            return Err(Qwen4Error::SliceLengthMismatch {
                name: "selected_positions_out",
                expected: total,
                actual: selected_positions_out.len(),
            });
        }
        if block_scores_scratch.len() < g_vis {
            return Err(Qwen4Error::SliceLengthMismatch {
                name: "block_scores_scratch",
                expected: g_vis,
                actual: block_scores_scratch.len(),
            });
        }
        if block_indices_scratch.len() < g_vis {
            return Err(Qwen4Error::SliceLengthMismatch {
                name: "block_indices_scratch",
                expected: g_vis,
                actual: block_indices_scratch.len(),
            });
        }

        let scores = &mut block_scores_scratch[..g_vis];
        score_qsa_indexer_blocks_reference(
            self.spec,
            &self.pooled_k.as_slice()[..g_vis * head_dim],
            g_vis,
            q_idx,
            scores,
        )?;
        self.select_visible_positions_from_scores_at(
            prefix_len,
            scores,
            block_indices_scratch,
            selected_positions_out,
        )
    }

    /// Selects the visible KV positions from precomputed `block_scores[..pooled_blocks]`
    /// (e.g. from GPU `fwe_qsa_indexer_score`) in strictly increasing order.
    pub fn select_visible_positions_from_scores(
        &self,
        block_scores: &[f32],
        block_indices_scratch: &mut [usize],
        selected_positions_out: &mut [usize],
    ) -> Result<usize, Qwen4Error> {
        self.select_visible_positions_from_scores_at(
            self.seq_len,
            block_scores,
            block_indices_scratch,
            selected_positions_out,
        )
    }

    /// `select_visible_positions_from_scores` for the token at `prefix_len - 1`, with
    /// `block_scores[..prefix_len / compress_ratio]` scored against that token's query.
    pub fn select_visible_positions_from_scores_at(
        &self,
        prefix_len: usize,
        block_scores: &[f32],
        block_indices_scratch: &mut [usize],
        selected_positions_out: &mut [usize],
    ) -> Result<usize, Qwen4Error> {
        let r = self.spec.compress_ratio();
        let group_budget = self.spec.group_budget();
        let g_vis = self.pooled_blocks_at(prefix_len)?;
        let tail_start = g_vis * r;
        let tail_len = prefix_len - tail_start;
        if g_vis <= group_budget {
            let total = prefix_len;
            if selected_positions_out.len() < total {
                return Err(Qwen4Error::SliceLengthMismatch {
                    name: "selected_positions_out",
                    expected: total,
                    actual: selected_positions_out.len(),
                });
            }
            for (i, slot) in selected_positions_out.iter_mut().take(total).enumerate() {
                *slot = i;
            }
            return Ok(total);
        }
        if block_scores.len() < g_vis {
            return Err(Qwen4Error::SliceLengthMismatch {
                name: "block_scores",
                expected: g_vis,
                actual: block_scores.len(),
            });
        }
        let scores = &block_scores[..g_vis];
        if !scores.iter().all(|v| v.is_finite()) {
            return Err(Qwen4Error::Math(MathError::NonFiniteValue));
        }
        let total = group_budget * r + tail_len;
        if selected_positions_out.len() < total {
            return Err(Qwen4Error::SliceLengthMismatch {
                name: "selected_positions_out",
                expected: total,
                actual: selected_positions_out.len(),
            });
        }
        if block_indices_scratch.len() < g_vis {
            return Err(Qwen4Error::SliceLengthMismatch {
                name: "block_indices_scratch",
                expected: g_vis,
                actual: block_indices_scratch.len(),
            });
        }
        let indices = &mut block_indices_scratch[..g_vis];
        for (g, slot) in indices.iter_mut().enumerate() {
            *slot = g;
        }
        // Linear-time top-`group_budget` selection (descending score, ascending block index tie-break).
        indices.select_nth_unstable_by(group_budget - 1, |&a, &b| {
            scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b))
        });
        let chosen = &mut indices[..group_budget];
        chosen.sort_unstable();

        let mut cursor = 0usize;
        for &g in chosen.iter() {
            let base = g * r;
            for j in 0..r {
                selected_positions_out[cursor] = base + j;
                cursor += 1;
            }
        }
        for pos in tail_start..prefix_len {
            selected_positions_out[cursor] = pos;
            cursor += 1;
        }
        Ok(cursor)
    }

    /// Whether the token at `prefix_len - 1` attends its whole causal prefix: true while the pooled
    /// blocks complete within the first `prefix_len` tokens fit the group budget, so block
    /// selection is skipped and `select_visible_positions_at` returns `0..prefix_len`.
    pub fn attends_densely_at(&self, prefix_len: usize) -> Result<bool, Qwen4Error> {
        Ok(self.pooled_blocks_at(prefix_len)? <= self.spec.group_budget())
    }

    /// Number of pooled blocks complete within the first `prefix_len` cached tokens.
    pub fn pooled_blocks_at(&self, prefix_len: usize) -> Result<usize, Qwen4Error> {
        if self.seq_len == 0 {
            return Err(Qwen4Error::EmptyIndexerCache);
        }
        if prefix_len == 0 || prefix_len > self.seq_len {
            return Err(Qwen4Error::IndexerPrefixOutOfRange {
                prefix_len,
                seq_len: self.seq_len,
            });
        }
        if prefix_len == self.seq_len {
            Ok(self.pooled_blocks)
        } else {
            Ok(prefix_len / self.spec.compress_ratio())
        }
    }
}

/// Scores `g_vis` pooled QSA indexer key blocks (`pooled_k[..g_vis * spec.head_dim()]`) against
/// one normalized indexer query `q_idx` (`[spec.num_heads() * spec.head_dim()]`) into
/// `scores_out[..g_vis]` using the canonical sequential ReLU-dot reduction order.
pub fn score_qsa_indexer_blocks_reference(
    spec: QsaIndexerSpec,
    pooled_k: &[f32],
    g_vis: usize,
    q_idx: &[f32],
    scores_out: &mut [f32],
) -> Result<(), Qwen4Error> {
    let head_dim = spec.head_dim();
    let n_heads = spec.num_heads();
    let expected_q = n_heads
        .checked_mul(head_dim)
        .ok_or(Qwen4Error::CapacityOverflow)?;
    if q_idx.len() != expected_q {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "q_idx",
            expected: expected_q,
            actual: q_idx.len(),
        });
    }
    if !q_idx.iter().all(|v| v.is_finite()) {
        return Err(Qwen4Error::Math(MathError::NonFiniteValue));
    }
    let req_k = g_vis
        .checked_mul(head_dim)
        .ok_or(Qwen4Error::CapacityOverflow)?;
    if pooled_k.len() < req_k {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "pooled_k",
            expected: req_k,
            actual: pooled_k.len(),
        });
    }
    if scores_out.len() < g_vis {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "block_scores_scratch",
            expected: g_vis,
            actual: scores_out.len(),
        });
    }

    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    for (g, score_slot) in scores_out.iter_mut().take(g_vis).enumerate() {
        let k_vec = &pooled_k[g * head_dim..(g + 1) * head_dim];
        let mut sum = 0.0_f32;
        for h in 0..n_heads {
            let q_vec = &q_idx[h * head_dim..(h + 1) * head_dim];
            let mut dot = 0.0_f32;
            for (&qv, &kv) in q_vec.iter().zip(k_vec.iter()) {
                dot = qv.mul_add(kv, dot);
            }
            if !dot.is_finite() {
                return Err(Qwen4Error::Math(MathError::NonFiniteValue));
            }
            if dot > 0.0 {
                sum += dot;
            }
        }
        let s = sum * scale;
        if !s.is_finite() {
            return Err(Qwen4Error::Math(MathError::NonFiniteValue));
        }
        *score_slot = s;
    }
    Ok(())
}

/// Immutable inputs for scoring one column's QSA indexer query against the first `g_vis` pooled
/// key blocks of a shared `QsaIndexerCache`.
#[derive(Debug, Clone, Copy)]
pub struct QsaIndexerColumn<'a> {
    pub q_idx: &'a [f32],
    pub g_vis: usize,
}

impl QsaIndexerColumn<'static> {
    /// Empty placeholder column for initializing fixed-size stack arrays.
    pub const EMPTY: Self = Self {
        q_idx: &[],
        g_vis: 0,
    };
}

/// Executes canonical reference QSA indexer block scoring across `columns`, writing column `c`'s
/// `g_vis` scores at `scores_out[c * scores_stride .. c * scores_stride + col.g_vis]`.
pub fn execute_qsa_indexer_scores_reference(
    spec: QsaIndexerSpec,
    pooled_k: &[f32],
    columns: &[QsaIndexerColumn<'_>],
    scores_stride: usize,
    scores_out: &mut [f32],
) -> Result<(), Qwen4Error> {
    if columns.is_empty() {
        return Ok(());
    }
    let req_out = (columns.len() - 1)
        .checked_mul(scores_stride)
        .and_then(|v| v.checked_add(columns[columns.len() - 1].g_vis))
        .ok_or(Qwen4Error::CapacityOverflow)?;
    if scores_out.len() < req_out {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "block_scores_scratch",
            expected: req_out,
            actual: scores_out.len(),
        });
    }
    for (c, col) in columns.iter().enumerate() {
        if col.g_vis > scores_stride {
            return Err(Qwen4Error::SliceLengthMismatch {
                name: "scores_stride",
                expected: col.g_vis,
                actual: scores_stride,
            });
        }
        let base = c * scores_stride;
        score_qsa_indexer_blocks_reference(
            spec,
            pooled_k,
            col.g_vis,
            col.q_idx,
            &mut scores_out[base..base + col.g_vis],
        )?;
    }
    Ok(())
}

/// Computes Qwen4 MoE routing: FP32 softmax over all experts, deterministic top-k selection on
/// the rounded FP32 probabilities, and FP32 renormalization with `MOE_NORM_EPS_F32` floor
/// (zero heap allocations).
pub fn moe_route_top_k(
    router_logits: &[f32],
    top_k: usize,
    indices_out: &mut [usize],
    weights_out: &mut [f32],
) -> Result<(), Qwen4Error> {
    let n = router_logits.len();
    if n == 0 {
        return Err(Qwen4Error::ZeroDimension("num_experts"));
    }
    if top_k == 0 || top_k > n {
        return Err(Qwen4Error::InvalidMoeTopK {
            top_k,
            num_experts: n,
        });
    }
    if indices_out.len() != top_k {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "indices_out",
            expected: top_k,
            actual: indices_out.len(),
        });
    }
    if weights_out.len() != top_k {
        return Err(Qwen4Error::SliceLengthMismatch {
            name: "weights_out",
            expected: top_k,
            actual: weights_out.len(),
        });
    }

    let mut max_logit = f32::NEG_INFINITY;
    for &l in router_logits {
        if !l.is_finite() {
            return Err(Qwen4Error::Math(MathError::NonFiniteValue));
        }
        if l > max_logit {
            max_logit = l;
        }
    }

    // Pass 1: FP32 softmax denominator matching PyTorch `F.softmax(logits, dim=-1, dtype=float32)`.
    let mut sum_exp = 0.0_f32;
    for &l in router_logits {
        sum_exp += (l - max_logit).exp();
    }
    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return Err(Qwen4Error::Math(MathError::NonFiniteValue));
    }

    // Pass 2: select top-k directly over the FP32 probabilities (preserving FP32 rounding ties).
    let mut kept = 0usize;
    for (idx, &l) in router_logits.iter().enumerate() {
        let p = (l - max_logit).exp() / sum_exp;
        if !p.is_finite() {
            return Err(Qwen4Error::Math(MathError::NonFiniteValue));
        }
        if kept < top_k {
            let mut pos = kept;
            while pos > 0
                && router_cmp(p, idx, weights_out[pos - 1], indices_out[pos - 1]) == Ordering::Less
            {
                weights_out[pos] = weights_out[pos - 1];
                indices_out[pos] = indices_out[pos - 1];
                pos -= 1;
            }
            weights_out[pos] = p;
            indices_out[pos] = idx;
            kept += 1;
        } else if router_cmp(p, idx, weights_out[top_k - 1], indices_out[top_k - 1])
            == Ordering::Less
        {
            let mut pos = top_k - 1;
            while pos > 0
                && router_cmp(p, idx, weights_out[pos - 1], indices_out[pos - 1]) == Ordering::Less
            {
                weights_out[pos] = weights_out[pos - 1];
                indices_out[pos] = indices_out[pos - 1];
                pos -= 1;
            }
            weights_out[pos] = p;
            indices_out[pos] = idx;
        }
    }

    // Pass 3: renormalize selected FP32 probabilities with F16 min-normal floor.
    let mut top_sum = 0.0_f32;
    for &p in weights_out.iter() {
        top_sum += p;
    }
    let denom = top_sum.max(MOE_NORM_EPS_F32);
    for w in weights_out.iter_mut() {
        let norm_w = *w / denom;
        if !norm_w.is_finite() {
            return Err(Qwen4Error::Math(MathError::NonFiniteValue));
        }
        *w = norm_w;
    }
    Ok(())
}

/// Ordering for top-k selection: higher logit first (treating `+0.0` == `-0.0`), then smaller index.
#[inline]
fn router_cmp(logit_a: f32, idx_a: usize, logit_b: f32, idx_b: usize) -> Ordering {
    let a = if logit_a == 0.0 { 0.0 } else { logit_a };
    let b = if logit_b == 0.0 { 0.0 } else { logit_b };
    b.total_cmp(&a).then_with(|| idx_a.cmp(&idx_b))
}

/// Errors returned by Qwen4 configuration validation and core math routines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Qwen4Error {
    ZeroDimension(&'static str),
    CapacityOverflow,
    /// An elastic backing allocator refused an allocation, commit, or shrink.
    Elastic(ElasticAllocError),
    InvalidHyperConnectionCount(usize),
    UnsupportedIndexerKvHeads(usize),
    InvalidIndexerCompression {
        compress_ratio: usize,
        budget: usize,
    },
    PleLayerOutOfRange {
        layer_index: usize,
        num_layers: usize,
    },
    InvalidPleNgramSize(usize),
    PleEmbedDimMismatch {
        embed_dim: usize,
        hidden_size: usize,
    },
    InvalidPleMetadata(&'static str),
    InvalidMoeTopK {
        top_k: usize,
        num_experts: usize,
    },
    SliceLengthMismatch {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    StateMismatch,
    EmptyIndexerCache,
    IndexerPrefixOutOfRange {
        prefix_len: usize,
        seq_len: usize,
    },
    IndexerCacheFull {
        max_seq_len: usize,
    },
    InvalidTruncate {
        target: usize,
        current: usize,
    },
    Config(ConfigError),
    Math(MathError),
    Rope(RopeError),
}

impl From<ConfigError> for Qwen4Error {
    fn from(value: ConfigError) -> Self {
        Self::Config(value)
    }
}

impl From<MathError> for Qwen4Error {
    fn from(value: MathError) -> Self {
        Self::Math(value)
    }
}

impl From<RopeError> for Qwen4Error {
    fn from(value: RopeError) -> Self {
        Self::Rope(value)
    }
}

impl fmt::Display for Qwen4Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension(name) => write!(f, "Qwen4 dimension `{name}` must be non-zero"),
            Self::CapacityOverflow => write!(f, "Qwen4 size or capacity calculation overflowed"),
            Self::Elastic(err) => write!(f, "elastic indexer backing error: {err}"),
            Self::InvalidHyperConnectionCount(n) => {
                write!(f, "hyper_connection count must be >= 2, got {n}")
            }
            Self::UnsupportedIndexerKvHeads(n) => {
                write!(f, "QSA indexer currently requires kv_heads == 1, got {n}")
            }
            Self::InvalidIndexerCompression {
                compress_ratio,
                budget,
            } => write!(
                f,
                "invalid QSA indexer compression ratio {compress_ratio} for budget {budget}"
            ),
            Self::PleLayerOutOfRange {
                layer_index,
                num_layers,
            } => write!(
                f,
                "PLE layer index {layer_index} out of range for {num_layers} layers"
            ),
            Self::InvalidPleNgramSize(n) => write!(f, "PLE ngram_size must be >= 2, got {n}"),
            Self::PleEmbedDimMismatch {
                embed_dim,
                hidden_size,
            } => write!(
                f,
                "PLE concatenated embed_dim ({embed_dim}) != hidden_size ({hidden_size})"
            ),
            Self::InvalidPleMetadata(reason) => write!(f, "invalid PLE metadata: {reason}"),
            Self::InvalidMoeTopK { top_k, num_experts } => {
                write!(f, "invalid MoE top_k {top_k} for {num_experts} experts")
            }
            Self::SliceLengthMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "Qwen4 slice `{name}` length mismatch: expected {expected}, got {actual}"
            ),
            Self::StateMismatch => write!(f, "Qwen4 state geometry mismatch"),
            Self::EmptyIndexerCache => write!(f, "QSA indexer cache is empty"),
            Self::IndexerPrefixOutOfRange {
                prefix_len,
                seq_len,
            } => write!(
                f,
                "QSA indexer prefix length {prefix_len} outside 1..={seq_len}"
            ),
            Self::IndexerCacheFull { max_seq_len } => {
                write!(f, "QSA indexer cache full at max_seq_len {max_seq_len}")
            }
            Self::InvalidTruncate { target, current } => {
                write!(f, "cannot truncate QSA indexer from {current} to {target}")
            }
            Self::Config(err) => write!(f, "config error: {err}"),
            Self::Math(err) => write!(f, "math error: {err}"),
            Self::Rope(err) => write!(f, "RoPE error: {err}"),
        }
    }
}

impl std::error::Error for Qwen4Error {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::{KvCacheView, gqa_decode_step, sparse_gqa_decode_step};
    use crate::elastic::ElasticHeapAllocator;
    use crate::gdn::{GdnDecayConvention, GdnHeadMapping, GdnLayerState};
    use crate::ops::{GdnOutputGateAct, grouped_rms_norm};

    #[test]
    fn qwen4_35b_a3b_config_matches_spec_geometry() -> Result<(), Qwen4Error> {
        let cfg = Qwen4Config::qwen4_35b_a3b()?;
        assert_eq!(cfg.hidden_size(), 2048);
        assert_eq!(cfg.hc_dim(), 8192);
        assert_eq!(cfg.vocab_size(), 248_320);
        assert_eq!(cfg.max_position_embeddings(), 1_048_576);
        assert_eq!(cfg.num_layers(), 40);
        assert_eq!(cfg.linear_attention_layer_count(), 30);
        assert_eq!(cfg.full_attention_layer_count(), 10);
        assert_eq!(cfg.hyper_connection().count(), 4);
        assert_eq!(cfg.hyper_connection().low_rank(), 256);
        assert_eq!(cfg.attention().num_attention_heads(), 16);
        assert_eq!(cfg.attention().num_key_value_heads(), 2);
        assert_eq!(cfg.attention().head_dim(), 256);
        assert_eq!(cfg.indexer().num_heads(), 4);
        assert_eq!(cfg.indexer().head_dim(), 128);
        assert_eq!(cfg.indexer().compress_ratio(), 4);
        assert_eq!(cfg.indexer().budget(), 2048);
        assert_eq!(cfg.indexer().group_budget(), 512);
        assert_eq!(cfg.moe().num_experts(), 256);
        assert_eq!(cfg.moe().experts_per_tok(), 8);
        assert_eq!(cfg.moe().expert_intermediate_size(), 512);
        let ple = cfg.ple().ok_or(Qwen4Error::InvalidPleMetadata("missing"))?;
        assert_eq!(ple.layer_index(), 1);
        assert_eq!(ple.num_heads(), 16);
        assert_eq!(ple.head_dim(), 128);
        assert_eq!(ple.conv_state_len(), 9);
        assert_eq!(ple.min_table_rows(), 160_003_086);
        assert_eq!(
            ple.layer_multipliers(),
            &[4_788_054_244_585, 5_075_510_189_727, 24_189_832_309_785]
        );
        Ok(())
    }

    #[test]
    fn hyper_connection_init_mix_and_combine_match_reference() -> Result<(), Qwen4Error> {
        let emb = [1.0_f32, -2.0, 3.0, 0.5];
        let mut streams = [0.0_f32; 16];
        hc_init_streams(&emb, 4, &mut streams)?;
        for s in 0..4 {
            assert_eq!(&streams[s * 4..(s + 1) * 4], &emb);
        }

        let norm_w = [1.0_f32; 16];
        let mut normed = [0.0_f32; 16];
        grouped_rms_norm(&streams, 4, &norm_w, 1e-6, &mut normed)?;
        for s in 1..4 {
            assert_eq!(&normed[0..4], &normed[s * 4..(s + 1) * 4]);
        }

        let mut down = [4.0_f32, -4.0];
        hc_scale_and_silu_in_place(&mut down, 4)?;
        assert!((down[0] - silu(1.0)).abs() < 1e-6);
        assert!((down[1] - silu(-1.0)).abs() < 1e-6);

        // Zero up_out -> sigmoid(0) = 0.5 on every stream -> mean == 0.5 * normed[0..4].
        let up = [0.0_f32; 16];
        let mut mixed = [0.0_f32; 4];
        hc_apply_gates_and_mean(&normed, &up, 4, &mut mixed)?;
        for d in 0..4 {
            assert!((mixed[d] - 0.5 * normed[d]).abs() < 1e-6);
        }

        // Zero inject_out -> 2 * sigmoid(0) = 1.0 on every stream.
        let mut alpha = [0.0_f32; 4];
        hc_compute_inject_alpha(&[0.0, 4.0, -4.0, 0.0], 4, &mut alpha)?;
        assert!((alpha[0] - 1.0).abs() < 1e-6);
        assert!((alpha[1] - 2.0 * sigmoid(1.0)).abs() < 1e-6);

        let sub = [0.25_f32, -0.5, 1.0, 2.0];
        let before = streams;
        hc_combine_in_place(&mut streams, &alpha, &sub)?;
        for s in 0..4 {
            for d in 0..4 {
                assert!(
                    (streams[s * 4 + d] - (before[s * 4 + d] + alpha[s] * sub[d])).abs() < 1e-6
                );
            }
        }
        Ok(())
    }

    #[test]
    fn ple_ngram_window_hash_and_dilated_conv1d_match_spec() -> Result<(), Qwen4Error> {
        const EOS: u32 = 248_044;
        // Current token == EOS does NOT cut predecessors.
        let mut win = [0u32; 3];
        ple_build_ngram_window(EOS, &[10, 20], EOS, &mut win)?;
        assert_eq!(win, [EOS, 10, 20]);
        // Predecessor[0] == EOS cuts both slot 1 and slot 2.
        ple_build_ngram_window(42, &[EOS, 20], EOS, &mut win)?;
        assert_eq!(win, [42, EOS, EOS]);
        // Predecessor[1] == EOS cuts only slot 2.
        ple_build_ngram_window(42, &[10, EOS], EOS, &mut win)?;
        assert_eq!(win, [42, 10, EOS]);

        // Test PLE hashing + dilated conv1d (d = 3, K = 4 -> taps at t-9, t-6, t-3, t).
        let spec = PleSpec::new(
            1,
            4,
            8,
            1000,
            3,
            2,
            2,
            4,
            999,
            998,
            vec![3, 5, 7],
            vec![0, 11, 24, 41],
            vec![11, 13, 17, 19],
        )?;
        let mut rows = [0u64; 4];
        ple_compute_row_indices(&spec, &[10, 20, 30], &mut rows)?;
        let m2 = (10u64 * 3) ^ (20u64 * 5);
        let m3 = m2 ^ (30u64 * 7);
        assert_eq!(rows[0], m2 % 11);
        assert_eq!(rows[1], (m2 % 13) + 11);
        assert_eq!(rows[2], (m3 % 17) + 24);
        assert_eq!(rows[3], (m3 % 19) + 41);

        // Dilated Conv1d impulse check: feed impulse at t=0, zero at t=1..9,
        // verify taps fire ONLY at t=0 (w[3]), t=3 (w[2]), t=6 (w[1]), t=9 (w[0]).
        let hc = 2usize;
        let h = 4usize;
        let hc_dim = hc * h;
        let mut state = PleState::new_boxed(&spec, hc_dim)?;
        let zeros = vec![0.0_f32; hc_dim];
        let ones = vec![1.0_f32; hc_dim];
        let mut conv_w = vec![0.0_f32; hc_dim * 4];
        for ch in 0..hc_dim {
            conv_w[ch * 4] = 0.25; // t - 9
            conv_w[ch * 4 + 1] = 0.5; // t - 6
            conv_w[ch * 4 + 2] = 0.75; // t - 3
            conv_w[ch * 4 + 3] = 1.0; // t
        }
        let mut v_scr = vec![0.0_f32; hc_dim];
        let mut vn_scr = vec![0.0_f32; hc_dim];
        let mut out = vec![0.0_f32; hc_dim];

        // With key_normed = 0, s_c = 0 -> sgn(0) = 0 -> sigmoid(0) = 0.5.
        for t in 0..10 {
            let val = if t == 0 { [2.0_f32; 4] } else { [0.0_f32; 4] };
            ple_gate_conv_and_inject(
                &zeros,
                &zeros,
                &val,
                &zeros,
                &ones,
                &conv_w,
                hc,
                RmsNormConvention::Effective,
                1e-6,
                &mut state,
                &mut v_scr,
                &mut vn_scr,
                &mut out,
            )?;
            // At t=0: v = 1.0, normed v = ~1.0, y_conv = silu(1.0), out = 1.0 + silu(1.0).
            // At t=3,6,9: v = 0, normed v = 0, tap fires with 0.75, 0.5, 0.25.
            // At t=1,2,4,5,7,8: no tap fires -> out == 0.0.
            match t {
                0 => assert!((out[0] - (1.0 + silu(1.0))).abs() < 1e-4),
                3 => assert!((out[0] - silu(0.75)).abs() < 1e-4),
                6 => assert!((out[0] - silu(0.5)).abs() < 1e-4),
                9 => assert!((out[0] - silu(0.25)).abs() < 1e-4),
                _ => assert!(
                    out[0].abs() < 1e-6,
                    "unexpected non-zero at t={t}: {}",
                    out[0]
                ),
            }
        }
        Ok(())
    }

    #[test]
    fn qsa_indexer_elastic_backing_matches_eager_bit_for_bit() -> Result<(), Qwen4Error> {
        let idx_spec = QsaIndexerSpec::new(4, 1, 16, 4, 8)?;
        let rope_spec = RopeSpec::new(10_000.0, 8, 16, true, [2, 1, 1])?;
        let rope = RopeTable::from_spec(rope_spec);
        let k_norm_w = [1.0_f32; 16];

        let mut eager = QsaIndexerCache::new_boxed(idx_spec, 40)?;
        let mut elastic =
            QsaIndexerCache::new_boxed_with_allocator(idx_spec, 40, &ElasticHeapAllocator)?;
        // An elastic cache starts with nothing committed.
        assert_eq!(elastic.committed_bytes(), 0);
        assert_eq!(
            elastic.allocated_bytes(),
            eager.allocated_bytes(),
            "reserved spans match"
        );

        // Growth across block/pool boundaries for every `N mod 4`: append tokens one at a
        // time, checking the committed spans grow and the outputs stay bit-identical.
        for t in 0..19_usize {
            let mut raw_k = [0.0_f32; 16];
            raw_k[t % 16] = (t as f32) + 1.0;
            raw_k[8] = ((t * 7) % 13) as f32 - 6.0;
            for cache in [&mut eager, &mut elastic] {
                cache.append_raw_k_and_pool(
                    &raw_k,
                    &k_norm_w,
                    RmsNormConvention::Effective,
                    1e-6,
                    &rope,
                    MropePosition::text(t as u32),
                )?;
            }
            assert_eq!(eager.seq_len(), elastic.seq_len());
            assert_eq!(eager.pooled_blocks(), elastic.pooled_blocks());
            assert_eq!(eager.raw_k_active(), elastic.raw_k_active());
            assert_eq!(eager.pooled_k_slice(), elastic.pooled_k_slice());
            assert_eq!(
                eager.block_first_pos_active(),
                elastic.block_first_pos_active()
            );
            assert!(elastic.committed_bytes() > 0);
        }

        // Shrink (with the matching cursor rewind) releases backing and re-grow observes
        // clean zeroes; outputs stay identical.
        elastic.shrink_tokens(8)?;
        elastic.truncate_to(8)?;
        elastic.reserve_tokens(19)?;
        for t in 8..19_usize {
            let mut raw_k = [0.0_f32; 16];
            raw_k[t % 16] = (t as f32) + 1.0;
            raw_k[8] = ((t * 7) % 13) as f32 - 6.0;
            elastic.append_raw_k_and_pool(
                &raw_k,
                &k_norm_w,
                RmsNormConvention::Effective,
                1e-6,
                &rope,
                MropePosition::text(t as u32),
            )?;
        }
        assert_eq!(eager.raw_k_active(), elastic.raw_k_active());
        assert_eq!(eager.pooled_k_slice(), elastic.pooled_k_slice());
        Ok(())
    }

    #[test]
    fn qsa_indexer_pools_selects_top_blocks_and_matches_dense_gqa() -> Result<(), Qwen4Error> {
        // Small geometry: 4 indexer heads, head_dim=16, compress_ratio=4, budget=8 (group_budget=2).
        let idx_spec = QsaIndexerSpec::new(4, 1, 16, 4, 8)?;
        let rope_spec = RopeSpec::new(10_000.0, 8, 16, true, [2, 1, 1])?;
        let rope = RopeTable::from_spec(rope_spec);
        let k_norm_w = [1.0_f32; 16];

        let mut cache = QsaIndexerCache::new_boxed(idx_spec, 32)?;
        // Append 14 tokens: 3 complete blocks (0..4, 4..8, 8..12) + 2 tail tokens (12, 13).
        // Make block 0 and block 2 point along +e_8 (non-rotary dim) and block 1 along -e_8.
        for t in 0..14 {
            let mut raw_k = [0.0_f32; 16];
            raw_k[8] = if (4..8).contains(&t) {
                -5.0
            } else if t < 4 {
                3.0
            } else {
                6.0
            };
            raw_k[9] = 1.0;
            cache.append_raw_k_and_pool(
                &raw_k,
                &k_norm_w,
                RmsNormConvention::Effective,
                1e-6,
                &rope,
                MropePosition::text(t as u32),
            )?;
        }
        assert_eq!(cache.seq_len(), 14);
        assert_eq!(cache.pooled_blocks(), 3);

        // Query pointing along +e_8 selects blocks 0 and 2 (skipping negative block 1) + tail 12,13.
        let mut q_idx = [0.0_f32; 4 * 16];
        for h in 0..4 {
            q_idx[h * 16 + 8] = 1.0;
        }
        let mut b_scores = [0.0_f32; 8];
        let mut b_indices = [0usize; 8];
        let mut selected = [0usize; 16];
        let n_sel =
            cache.select_visible_positions(&q_idx, &mut b_scores, &mut b_indices, &mut selected)?;
        assert_eq!(&selected[..n_sel], &[0, 1, 2, 3, 8, 9, 10, 11, 12, 13]);

        // Truncate to 8 tokens (2 complete blocks <= group_budget=2): dense fast-path 0..8.
        cache.truncate_to(8)?;
        let n_dense =
            cache.select_visible_positions(&q_idx, &mut b_scores, &mut b_indices, &mut selected)?;
        assert_eq!(&selected[..n_dense], &[0, 1, 2, 3, 4, 5, 6, 7]);

        // Verify sparse_gqa_decode_step over 0..8 is bit-identical to dense gqa_decode_step.
        let attn_spec = AttentionSpec::new(4, 2, 8, true)?;
        let keys: Vec<f32> = (0..8 * 2 * 8)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.2)
            .collect();
        let vals: Vec<f32> = (0..8 * 2 * 8)
            .map(|i| ((i % 5) as f32 - 2.0) * 0.3)
            .collect();
        let query: Vec<f32> = (0..4 * 8).map(|i| ((i % 9) as f32 - 4.0) * 0.1).collect();
        let gate: Vec<f32> = (0..4 * 8).map(|i| (i as f32) * 0.05).collect();
        let kv =
            KvCacheView::new(attn_spec, &keys, &vals, 8).map_err(|_| Qwen4Error::StateMismatch)?;
        let mut dense_out = [0.0_f32; 32];
        let mut sparse_out = [0.0_f32; 32];
        let mut sc = [0.0_f32; 8];
        gqa_decode_step(attn_spec, &query, Some(&gate), kv, &mut sc, &mut dense_out)
            .map_err(|_| Qwen4Error::StateMismatch)?;
        sparse_gqa_decode_step(
            attn_spec,
            &query,
            Some(&gate),
            kv,
            &selected[..n_dense],
            &mut sc,
            &mut sparse_out,
        )
        .map_err(|_| Qwen4Error::StateMismatch)?;
        for (a, b) in dense_out.iter().zip(sparse_out.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        Ok(())
    }

    #[test]
    fn moe_router_softmax_top_k_renormalizes_and_breaks_ties_deterministically()
    -> Result<(), Qwen4Error> {
        let logits = [1.0_f32, 3.0, 2.0, 3.0, -5.0, 0.0];
        let mut idx = [0usize; 3];
        let mut w = [0.0_f32; 3];
        moe_route_top_k(&logits, 3, &mut idx, &mut w)?;
        // Tie at 3.0 breaks toward lower expert index (1 before 3), then 2.
        assert_eq!(idx, [1, 3, 2]);
        assert!((w[0] - w[1]).abs() < 1e-6);
        assert!(w[1] > w[2]);
        let sum: f32 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);

        // Verify GDN sigmoid gate differs from SiLU gate for Qwen4 linear attention.
        let lin_spec = LinearAttentionSpec::new(4, 2, 4, 4, 4)?;
        let mut gdn_silu =
            GdnLayerState::new_boxed(lin_spec).map_err(|_| Qwen4Error::StateMismatch)?;
        let mut gdn_sig =
            GdnLayerState::new_boxed(lin_spec).map_err(|_| Qwen4Error::StateMismatch)?;
        let qkv = [0.25_f32; 2 * 8 + 16];
        let z = [1.5_f32; 16];
        let a = [0.1_f32; 4];
        let b = [0.2_f32; 4];
        let a_p = [-0.5_f32; 4];
        let dt = [0.0_f32; 4];
        let nw = [1.0_f32; 4];
        let mut out_silu = [0.0_f32; 16];
        let mut out_sig = [0.0_f32; 16];
        gdn_silu
            .recurrent_step_with_gate_act(
                &qkv,
                &z,
                &a,
                &b,
                &a_p,
                &dt,
                GdnDecayConvention::NegExpA,
                GdnHeadMapping::Cyclic,
                GdnOutputGateAct::Silu,
                &nw,
                1e-6,
                &mut out_silu,
            )
            .map_err(|_| Qwen4Error::StateMismatch)?;
        gdn_sig
            .recurrent_step_with_gate_act(
                &qkv,
                &z,
                &a,
                &b,
                &a_p,
                &dt,
                GdnDecayConvention::NegExpA,
                GdnHeadMapping::Cyclic,
                GdnOutputGateAct::Sigmoid,
                &nw,
                1e-6,
                &mut out_sig,
            )
            .map_err(|_| Qwen4Error::StateMismatch)?;
        // Ratio between SiLU(1.5) and Sigmoid(1.5) is exactly 1.5!
        assert!((out_silu[0] / out_sig[0] - 1.5).abs() < 1e-5);

        // Overflow guards on spec constructors & atomic PLE output on channel overflow.
        assert_eq!(
            QsaIndexerSpec::new(1 << 63, 1, 2, 2, 4),
            Err(Qwen4Error::CapacityOverflow)
        );
        assert_eq!(
            QsaIndexerSpec::new(4, 1, 16, 2, usize::MAX - 1)?.max_selected_positions(),
            usize::MAX
        );
        assert_eq!(
            QsaIndexerSpec::new(4, 1, 16, 3, usize::MAX),
            Err(Qwen4Error::CapacityOverflow)
        );
        assert_eq!(
            PleSpec::new(
                0,
                2,
                8,
                16,
                3,
                2,
                2,
                usize::MAX,
                1,
                1,
                vec![1, 3, 5],
                vec![0, 4, 8, 12],
                vec![4, 4, 4, 4]
            ),
            Err(Qwen4Error::CapacityOverflow)
        );
        let tiny_ple = PleSpec::new(0, 2, 2, 16, 2, 1, 2, 1, 1, 1, vec![1, 3], vec![0], vec![8])?;
        let mut tiny_state = PleState::new_boxed(&tiny_ple, 2)?;
        let mut streams_out = [42.0_f32; 2];
        let mut v_scr = [0.0_f32; 2];
        let mut vn_scr = [0.0_f32; 2];
        assert_eq!(
            ple_gate_conv_and_inject(
                &[0.0, f32::MAX],
                &[0.0, 0.0],
                &[f32::MAX],
                &[0.0, 0.0],
                &[1.0, 1.0],
                &[0.0, 0.0],
                2,
                RmsNormConvention::Effective,
                1e-6,
                &mut tiny_state,
                &mut v_scr,
                &mut vn_scr,
                &mut streams_out,
            ),
            Err(Qwen4Error::Math(MathError::NonFiniteValue))
        );
        assert_eq!(streams_out, [42.0_f32; 2]);

        // Qwen4Config::new must revalidate PLE token IDs against the model's vocab_size.
        let oov_ple = PleSpec::new(
            0,
            2,
            16,
            1000,
            2,
            2,
            8,
            1,
            999,
            999,
            vec![1, 3],
            vec![0, 4],
            vec![4, 4],
        )?;
        let bad_cfg = Qwen4Config::new(
            16,
            16,
            64,
            1e-6,
            false,
            1,
            vec![LayerKind::LinearAttention, LayerKind::FullAttention],
            HyperConnectionSpec::new(2, 4)?,
            AttentionSpec::new(2, 1, 16, true)?,
            QsaIndexerSpec::new(2, 1, 16, 2, 4)?,
            LinearAttentionSpec::new(4, 2, 4, 2, 4)?,
            MoeSpec::new(4, 2, 8, 8)?,
            RopeSpec::new(10_000.0, 8, 16, true, [2, 1, 1])?,
            Some(oov_ple),
            MtpSpec::new(0, false),
        );
        assert!(matches!(bad_cfg, Err(Qwen4Error::InvalidPleMetadata(_))));

        // Uneven `max_seq_len % compress_ratio != 0` preserves the trailing partial block's
        // `block_first_pos` across `block_first_pos_active()` and `restore_raw()`, including
        // when restored into a larger-capacity cache that subsequently completes that block.
        let idx_spec = QsaIndexerSpec::new(4, 1, 8, 4, 4)?;
        let rope_spec = RopeSpec::new(10_000.0, 8, 8, true, [2, 1, 1])?;
        let rope = RopeTable::from_spec(rope_spec);
        let norm_w = [1.0_f32; 8];
        let mut small = QsaIndexerCache::new_boxed(idx_spec, 6)?;
        let mut direct_large = QsaIndexerCache::new_boxed(idx_spec, 12)?;
        for t in 0..6usize {
            let mut k = [0.0_f32; 8];
            for (d, slot) in k.iter_mut().enumerate() {
                *slot = ((t * 7 + d + 1) as f32) * 0.125;
            }
            let pos = MropePosition::text((t as u32) * 3 + 5);
            small.append_raw_k_and_pool(
                &k,
                &norm_w,
                RmsNormConvention::Effective,
                1e-6,
                &rope,
                pos,
            )?;
            direct_large.append_raw_k_and_pool(
                &k,
                &norm_w,
                RmsNormConvention::Effective,
                1e-6,
                &rope,
                pos,
            )?;
            if t >= 4 {
                assert_eq!(small.block_first_pos_active().len(), 2);
                assert_eq!(small.block_first_pos_active()[1], MropePosition::text(17));
            }
        }
        let mut restored_same = QsaIndexerCache::new_boxed(idx_spec, 6)?;
        restored_same.restore_raw(
            small.seq_len(),
            small.raw_k_active(),
            small.pooled_k_slice(),
            small.block_first_pos_active(),
        )?;
        assert_eq!(
            restored_same.block_first_pos_active(),
            small.block_first_pos_active()
        );

        let mut restored_large = QsaIndexerCache::new_boxed(idx_spec, 12)?;
        restored_large.restore_raw(
            small.seq_len(),
            small.raw_k_active(),
            small.pooled_k_slice(),
            small.block_first_pos_active(),
        )?;
        for t in 6..8usize {
            let mut k = [0.0_f32; 8];
            for (d, slot) in k.iter_mut().enumerate() {
                *slot = ((t * 7 + d + 1) as f32) * 0.125;
            }
            let pos = MropePosition::text((t as u32) * 3 + 5);
            direct_large.append_raw_k_and_pool(
                &k,
                &norm_w,
                RmsNormConvention::Effective,
                1e-6,
                &rope,
                pos,
            )?;
            restored_large.append_raw_k_and_pool(
                &k,
                &norm_w,
                RmsNormConvention::Effective,
                1e-6,
                &rope,
                pos,
            )?;
        }
        assert_eq!(restored_large.pooled_blocks(), 2);
        assert_eq!(
            restored_large.pooled_k_slice(),
            direct_large.pooled_k_slice(),
            "block 1 completed after cross-capacity restore must pool with token 4's position"
        );

        // Shrinking an elastic QSA indexer below `seq_len` clamps to the active cursor so
        // live raw keys, pooled blocks, and block positions are never discarded.
        let mut elastic_idx =
            QsaIndexerCache::new_boxed_with_allocator(idx_spec, 12, &ElasticHeapAllocator)?;
        elastic_idx.restore_raw(
            restored_large.seq_len(),
            restored_large.raw_k_active(),
            restored_large.pooled_k_slice(),
            restored_large.block_first_pos_active(),
        )?;
        let active_bytes = elastic_idx.committed_bytes();
        elastic_idx.reserve_tokens(12)?;
        assert!(elastic_idx.committed_bytes() > active_bytes);
        elastic_idx.shrink_tokens(0)?;
        assert_eq!(
            elastic_idx.committed_bytes(),
            active_bytes,
            "shrink_tokens(0) must clamp to seq_len instead of unmapping live indexer rows"
        );
        assert_eq!(elastic_idx.pooled_k_slice(), direct_large.pooled_k_slice());
        elastic_idx.append_raw_k_and_pool(
            &[0.25_f32; 8],
            &norm_w,
            RmsNormConvention::Effective,
            1e-6,
            &rope,
            MropePosition::text(40),
        )?;
        assert_eq!(elastic_idx.seq_len(), 9);
        Ok(())
    }
}
