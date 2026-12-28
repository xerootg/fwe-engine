//! Validated Qwen3.8 model configuration and hybrid layer topology.

use core::fmt;
use core::num::NonZeroUsize;

/// Kind of token-mixing block in a hybrid Qwen3.8 transformer layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerKind {
    /// Gated DeltaNet (linear attention with short convolution and recurrent state).
    LinearAttention,
    /// Grouped-query full attention with output gating and partial rotary embeddings.
    FullAttention,
}

/// Validated layer index within a model's layer stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LayerIndex(usize);

impl LayerIndex {
    /// Returns the zero-based layer index.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Full attention geometry for `LayerKind::FullAttention` blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionSpec {
    num_attention_heads: NonZeroUsize,
    num_key_value_heads: NonZeroUsize,
    head_dim: NonZeroUsize,
    output_gate: bool,
}

impl AttentionSpec {
    /// Constructs a validated grouped-query attention specification.
    pub fn new(
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
        output_gate: bool,
    ) -> Result<Self, ConfigError> {
        let q_heads = NonZeroUsize::new(num_attention_heads)
            .ok_or(ConfigError::ZeroDimension("num_attention_heads"))?;
        let kv_heads = NonZeroUsize::new(num_key_value_heads)
            .ok_or(ConfigError::ZeroDimension("num_key_value_heads"))?;
        let head_dim = NonZeroUsize::new(head_dim).ok_or(ConfigError::ZeroDimension("head_dim"))?;
        if !q_heads.get().is_multiple_of(kv_heads.get()) {
            return Err(ConfigError::InvalidGqaRatio {
                query_heads: q_heads.get(),
                kv_heads: kv_heads.get(),
            });
        }
        Ok(Self {
            num_attention_heads: q_heads,
            num_key_value_heads: kv_heads,
            head_dim,
            output_gate,
        })
    }

    #[must_use]
    pub const fn num_attention_heads(self) -> usize {
        self.num_attention_heads.get()
    }

    #[must_use]
    pub const fn num_key_value_heads(self) -> usize {
        self.num_key_value_heads.get()
    }

    #[must_use]
    pub const fn head_dim(self) -> usize {
        self.head_dim.get()
    }

    #[must_use]
    pub const fn output_gate(self) -> bool {
        self.output_gate
    }

    #[must_use]
    pub const fn query_heads_per_kv(self) -> usize {
        self.num_attention_heads.get() / self.num_key_value_heads.get()
    }
}

/// Linear attention (Gated DeltaNet) geometry for `LayerKind::LinearAttention` blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearAttentionSpec {
    conv_kernel_dim: NonZeroUsize,
    num_key_heads: NonZeroUsize,
    key_head_dim: NonZeroUsize,
    num_value_heads: NonZeroUsize,
    value_head_dim: NonZeroUsize,
}

impl LinearAttentionSpec {
    /// Constructs a validated linear-attention specification.
    pub fn new(
        conv_kernel_dim: usize,
        num_key_heads: usize,
        key_head_dim: usize,
        num_value_heads: usize,
        value_head_dim: usize,
    ) -> Result<Self, ConfigError> {
        let conv_kernel_dim = NonZeroUsize::new(conv_kernel_dim)
            .ok_or(ConfigError::ZeroDimension("linear_conv_kernel_dim"))?;
        let num_key_heads = NonZeroUsize::new(num_key_heads)
            .ok_or(ConfigError::ZeroDimension("linear_num_key_heads"))?;
        let key_head_dim = NonZeroUsize::new(key_head_dim)
            .ok_or(ConfigError::ZeroDimension("linear_key_head_dim"))?;
        let num_value_heads = NonZeroUsize::new(num_value_heads)
            .ok_or(ConfigError::ZeroDimension("linear_num_value_heads"))?;
        let value_head_dim = NonZeroUsize::new(value_head_dim)
            .ok_or(ConfigError::ZeroDimension("linear_value_head_dim"))?;
        if !num_value_heads.get().is_multiple_of(num_key_heads.get()) {
            return Err(ConfigError::InvalidLinearHeadRatio {
                value_heads: num_value_heads.get(),
                key_heads: num_key_heads.get(),
            });
        }
        Ok(Self {
            conv_kernel_dim,
            num_key_heads,
            key_head_dim,
            num_value_heads,
            value_head_dim,
        })
    }

    #[must_use]
    pub const fn conv_kernel_dim(self) -> usize {
        self.conv_kernel_dim.get()
    }

    #[must_use]
    pub const fn num_key_heads(self) -> usize {
        self.num_key_heads.get()
    }

    #[must_use]
    pub const fn key_head_dim(self) -> usize {
        self.key_head_dim.get()
    }

    #[must_use]
    pub const fn num_value_heads(self) -> usize {
        self.num_value_heads.get()
    }

    #[must_use]
    pub const fn value_head_dim(self) -> usize {
        self.value_head_dim.get()
    }

    /// Float32 recurrent state bytes per linear-attention layer.
    #[must_use]
    pub const fn recurrent_state_bytes(self) -> usize {
        self.num_value_heads.get()
            * self.key_head_dim.get()
            * self.value_head_dim.get()
            * core::mem::size_of::<f32>()
    }
}

/// Rotary position embedding parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeSpec {
    theta: f64,
    rotary_dim: NonZeroUsize,
    interleaved: bool,
    mrope_section: [usize; 3],
}

impl RopeSpec {
    /// Constructs validated rotary embedding parameters.
    pub fn new(
        theta: f64,
        rotary_dim: usize,
        head_dim: usize,
        interleaved: bool,
        mrope_section: [usize; 3],
    ) -> Result<Self, ConfigError> {
        if !theta.is_finite() || theta <= 0.0 {
            return Err(ConfigError::InvalidRopeTheta);
        }
        let rotary_dim =
            NonZeroUsize::new(rotary_dim).ok_or(ConfigError::ZeroDimension("rotary_dim"))?;
        if rotary_dim.get() > head_dim || !rotary_dim.get().is_multiple_of(2) {
            return Err(ConfigError::InvalidRotaryDim {
                rotary_dim: rotary_dim.get(),
                head_dim,
            });
        }
        let section_sum = mrope_section[0]
            .checked_add(mrope_section[1])
            .and_then(|s| s.checked_add(mrope_section[2]))
            .ok_or(ConfigError::InvalidMropeSection {
                section_sum: usize::MAX,
                expected_pairs: rotary_dim.get() / 2,
            })?;
        if section_sum.checked_mul(2) != Some(rotary_dim.get()) {
            return Err(ConfigError::InvalidMropeSection {
                section_sum,
                expected_pairs: rotary_dim.get() / 2,
            });
        }
        Ok(Self {
            theta,
            rotary_dim,
            interleaved,
            mrope_section,
        })
    }

    #[must_use]
    pub const fn theta(self) -> f64 {
        self.theta
    }

    #[must_use]
    pub const fn rotary_dim(self) -> usize {
        self.rotary_dim.get()
    }

    #[must_use]
    pub const fn interleaved(self) -> bool {
        self.interleaved
    }

    #[must_use]
    pub const fn mrope_section(self) -> [usize; 3] {
        self.mrope_section
    }
}

/// Multi-token prediction (MTP) draft head specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpSpec {
    num_hidden_layers: usize,
    dedicated_embeddings: bool,
}

impl MtpSpec {
    #[must_use]
    pub const fn new(num_hidden_layers: usize, dedicated_embeddings: bool) -> Self {
        Self {
            num_hidden_layers,
            dedicated_embeddings,
        }
    }

    #[must_use]
    pub const fn num_hidden_layers(self) -> usize {
        self.num_hidden_layers
    }

    #[must_use]
    pub const fn dedicated_embeddings(self) -> bool {
        self.dedicated_embeddings
    }
}

/// Canonical validated Qwen3.8 model architecture configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    hidden_size: NonZeroUsize,
    intermediate_size: NonZeroUsize,
    vocab_size: NonZeroUsize,
    max_position_embeddings: NonZeroUsize,
    rms_norm_eps: f32,
    tie_word_embeddings: bool,
    eos_token_id: u32,
    layer_kinds: Vec<LayerKind>,
    attention: AttentionSpec,
    linear_attention: LinearAttentionSpec,
    rope: RopeSpec,
    mtp: MtpSpec,
}

impl ModelConfig {
    /// Constructs a validated `ModelConfig`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hidden_size: usize,
        intermediate_size: usize,
        vocab_size: usize,
        max_position_embeddings: usize,
        rms_norm_eps: f32,
        tie_word_embeddings: bool,
        eos_token_id: u32,
        layer_kinds: Vec<LayerKind>,
        attention: AttentionSpec,
        linear_attention: LinearAttentionSpec,
        rope: RopeSpec,
        mtp: MtpSpec,
    ) -> Result<Self, ConfigError> {
        let hidden_size =
            NonZeroUsize::new(hidden_size).ok_or(ConfigError::ZeroDimension("hidden_size"))?;
        let intermediate_size = NonZeroUsize::new(intermediate_size)
            .ok_or(ConfigError::ZeroDimension("intermediate_size"))?;
        let vocab_size =
            NonZeroUsize::new(vocab_size).ok_or(ConfigError::ZeroDimension("vocab_size"))?;
        let max_position_embeddings = NonZeroUsize::new(max_position_embeddings)
            .ok_or(ConfigError::ZeroDimension("max_position_embeddings"))?;
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
            return Err(ConfigError::InvalidRmsNormEps);
        }
        if layer_kinds.is_empty() {
            return Err(ConfigError::EmptyLayerSchedule);
        }
        if (eos_token_id as usize) >= vocab_size.get() {
            return Err(ConfigError::InvalidTokenId {
                token_id: eos_token_id,
                vocab_size: vocab_size.get(),
            });
        }
        Ok(Self {
            hidden_size,
            intermediate_size,
            vocab_size,
            max_position_embeddings,
            rms_norm_eps,
            tie_word_embeddings,
            eos_token_id,
            layer_kinds,
            attention,
            linear_attention,
            rope,
            mtp,
        })
    }

    /// Canonical configuration for `Qwen/Qwen3.8-27B` (`qwen3_5_text`).
    ///
    /// Matches `docs/spec/qwen3.8-27b/config.json`.
    pub fn qwen3_8_27b() -> Result<Self, ConfigError> {
        let mut layer_kinds = Vec::with_capacity(64);
        for index in 0..64 {
            if (index + 1) % 4 == 0 {
                layer_kinds.push(LayerKind::FullAttention);
            } else {
                layer_kinds.push(LayerKind::LinearAttention);
            }
        }
        let attention = AttentionSpec::new(24, 4, 256, true)?;
        let linear_attention = LinearAttentionSpec::new(4, 16, 128, 48, 128)?;
        let rope = RopeSpec::new(10_000_000.0, 64, attention.head_dim(), true, [11, 11, 10])?;
        let mtp = MtpSpec::new(1, false);
        Self::new(
            5120,
            17_408,
            248_320,
            262_144,
            1e-6,
            false,
            248_044,
            layer_kinds,
            attention,
            linear_attention,
            rope,
            mtp,
        )
    }

    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.hidden_size.get()
    }

    #[must_use]
    pub const fn intermediate_size(&self) -> usize {
        self.intermediate_size.get()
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

    /// Validates and wraps a raw layer index against this model's depth.
    pub fn layer_index(&self, index: usize) -> Result<LayerIndex, ConfigError> {
        if index < self.layer_kinds.len() {
            Ok(LayerIndex(index))
        } else {
            Err(ConfigError::LayerOutOfRange {
                index,
                num_layers: self.layer_kinds.len(),
            })
        }
    }

    #[must_use]
    pub fn layer_kind(&self, index: LayerIndex) -> Option<LayerKind> {
        self.layer_kinds.get(index.get()).copied()
    }

    #[must_use]
    pub fn full_attention_layer_count(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|kind| **kind == LayerKind::FullAttention)
            .count()
    }

    #[must_use]
    pub fn linear_attention_layer_count(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|kind| **kind == LayerKind::LinearAttention)
            .count()
    }

    #[must_use]
    pub const fn attention(&self) -> AttentionSpec {
        self.attention
    }

    #[must_use]
    pub const fn linear_attention(&self) -> LinearAttentionSpec {
        self.linear_attention
    }

    #[must_use]
    pub const fn rope(&self) -> RopeSpec {
        self.rope
    }

    #[must_use]
    pub const fn mtp(&self) -> MtpSpec {
        self.mtp
    }
}

/// Validated Qwen3-Next MoE (`qwen3next`) model architecture configuration.
///
/// Shares the Qwen3.8 (`qwen35`) hybrid Gated DeltaNet + gated-GQA trunk topology while replacing
/// each block's dense SwiGLU FFN with a sparse top-`k` normalized-softmax MoE plus a
/// sigmoid-gated shared expert.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3NextConfig {
    trunk: ModelConfig,
    num_experts: NonZeroUsize,
    num_experts_per_tok: NonZeroUsize,
    moe_intermediate_size: NonZeroUsize,
    shared_expert_intermediate_size: NonZeroUsize,
}

impl Qwen3NextConfig {
    /// Constructs a validated `Qwen3NextConfig`.
    pub fn new(
        trunk: ModelConfig,
        num_experts: usize,
        num_experts_per_tok: usize,
        moe_intermediate_size: usize,
        shared_expert_intermediate_size: usize,
    ) -> Result<Self, ConfigError> {
        let num_experts =
            NonZeroUsize::new(num_experts).ok_or(ConfigError::ZeroDimension("num_experts"))?;
        let num_experts_per_tok = NonZeroUsize::new(num_experts_per_tok)
            .ok_or(ConfigError::ZeroDimension("num_experts_per_tok"))?;
        let moe_intermediate_size = NonZeroUsize::new(moe_intermediate_size)
            .ok_or(ConfigError::ZeroDimension("moe_intermediate_size"))?;
        let shared_expert_intermediate_size = NonZeroUsize::new(shared_expert_intermediate_size)
            .ok_or(ConfigError::ZeroDimension(
                "shared_expert_intermediate_size",
            ))?;
        if num_experts_per_tok.get() > num_experts.get() {
            return Err(ConfigError::InvalidMoeTopK {
                top_k: num_experts_per_tok.get(),
                num_experts: num_experts.get(),
            });
        }
        Ok(Self {
            trunk,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
        })
    }

    /// Canonical configuration for `Qwen/Qwen3-Next-80B-A3B` (`qwen3next`).
    pub fn qwen3_next_80b_a3b() -> Result<Self, ConfigError> {
        let mut layer_kinds = Vec::with_capacity(48);
        for index in 0..48 {
            if (index + 1) % 4 == 0 {
                layer_kinds.push(LayerKind::FullAttention);
            } else {
                layer_kinds.push(LayerKind::LinearAttention);
            }
        }
        let attention = AttentionSpec::new(16, 2, 256, true)?;
        let linear_attention = LinearAttentionSpec::new(4, 16, 128, 32, 128)?;
        let rope = RopeSpec::new(10_000_000.0, 64, attention.head_dim(), false, [32, 0, 0])?;
        let mtp = MtpSpec::new(0, false);
        let trunk = ModelConfig::new(
            2048,
            512,
            151_936,
            262_144,
            1e-6,
            false,
            151_645,
            layer_kinds,
            attention,
            linear_attention,
            rope,
            mtp,
        )?;
        Self::new(trunk, 512, 10, 512, 512)
    }

    #[must_use]
    pub const fn trunk(&self) -> &ModelConfig {
        &self.trunk
    }

    #[must_use]
    pub const fn num_experts(&self) -> usize {
        self.num_experts.get()
    }

    #[must_use]
    pub const fn num_experts_per_tok(&self) -> usize {
        self.num_experts_per_tok.get()
    }

    #[must_use]
    pub const fn moe_intermediate_size(&self) -> usize {
        self.moe_intermediate_size.get()
    }

    #[must_use]
    pub const fn shared_expert_intermediate_size(&self) -> usize {
        self.shared_expert_intermediate_size.get()
    }
}

/// Configuration validation failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    ZeroDimension(&'static str),
    InvalidMoeTopK {
        top_k: usize,
        num_experts: usize,
    },
    InvalidGqaRatio {
        query_heads: usize,
        kv_heads: usize,
    },
    InvalidLinearHeadRatio {
        value_heads: usize,
        key_heads: usize,
    },
    InvalidRopeTheta,
    InvalidRotaryDim {
        rotary_dim: usize,
        head_dim: usize,
    },
    InvalidMropeSection {
        section_sum: usize,
        expected_pairs: usize,
    },
    InvalidRmsNormEps,
    EmptyLayerSchedule,
    InvalidTokenId {
        token_id: u32,
        vocab_size: usize,
    },
    LayerOutOfRange {
        index: usize,
        num_layers: usize,
    },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension(name) => write!(f, "dimension `{name}` must be non-zero"),
            Self::InvalidMoeTopK { top_k, num_experts } => write!(
                f,
                "num_experts_per_tok ({top_k}) cannot exceed num_experts ({num_experts})"
            ),
            Self::InvalidGqaRatio {
                query_heads,
                kv_heads,
            } => write!(
                f,
                "query heads ({query_heads}) must be a multiple of kv heads ({kv_heads})"
            ),
            Self::InvalidLinearHeadRatio {
                value_heads,
                key_heads,
            } => write!(
                f,
                "linear value heads ({value_heads}) must be a multiple of key heads ({key_heads})"
            ),
            Self::InvalidRopeTheta => write!(f, "rope theta must be finite and positive"),
            Self::InvalidRotaryDim {
                rotary_dim,
                head_dim,
            } => write!(
                f,
                "rotary_dim ({rotary_dim}) must be even and <= head_dim ({head_dim})"
            ),
            Self::InvalidMropeSection {
                section_sum,
                expected_pairs,
            } => write!(
                f,
                "mrope_section sum ({section_sum}) must equal rotary_dim / 2 ({expected_pairs})"
            ),
            Self::InvalidRmsNormEps => write!(f, "rms_norm_eps must be finite and positive"),
            Self::EmptyLayerSchedule => write!(f, "layer schedule cannot be empty"),
            Self::InvalidTokenId {
                token_id,
                vocab_size,
            } => write!(f, "token id {token_id} out of vocab range ({vocab_size})"),
            Self::LayerOutOfRange { index, num_layers } => {
                write!(
                    f,
                    "layer index {index} out of range (num_layers={num_layers})"
                )
            }
        }
    }
}

impl std::error::Error for ConfigError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen3_8_27b_matches_spec_geometry() -> Result<(), ConfigError> {
        let cfg = ModelConfig::qwen3_8_27b()?;
        assert_eq!(cfg.num_layers(), 64);
        assert_eq!(cfg.linear_attention_layer_count(), 48);
        assert_eq!(cfg.full_attention_layer_count(), 16);
        assert_eq!(cfg.hidden_size(), 5120);
        assert_eq!(cfg.intermediate_size(), 17_408);
        assert_eq!(cfg.vocab_size(), 248_320);
        assert_eq!(cfg.attention().query_heads_per_kv(), 6);
        assert_eq!(cfg.rope().rotary_dim(), 64);
        assert_eq!(cfg.mtp().num_hidden_layers(), 1);
        assert_eq!(
            cfg.layer_kind(cfg.layer_index(0)?),
            Some(LayerKind::LinearAttention)
        );
        assert_eq!(
            cfg.layer_kind(cfg.layer_index(3)?),
            Some(LayerKind::FullAttention)
        );
        assert_eq!(
            cfg.layer_kind(cfg.layer_index(63)?),
            Some(LayerKind::FullAttention)
        );
        Ok(())
    }

    #[test]
    fn qwen3_next_80b_a3b_matches_spec_geometry() -> Result<(), ConfigError> {
        let cfg = Qwen3NextConfig::qwen3_next_80b_a3b()?;
        assert_eq!(cfg.trunk().num_layers(), 48);
        assert_eq!(cfg.trunk().linear_attention_layer_count(), 36);
        assert_eq!(cfg.trunk().full_attention_layer_count(), 12);
        assert_eq!(cfg.trunk().hidden_size(), 2048);
        assert_eq!(cfg.num_experts(), 512);
        assert_eq!(cfg.num_experts_per_tok(), 10);
        assert_eq!(cfg.moe_intermediate_size(), 512);
        assert_eq!(cfg.shared_expert_intermediate_size(), 512);
        Ok(())
    }

    #[test]
    fn rejects_invalid_gqa_ratio() {
        let err = AttentionSpec::new(25, 4, 256, true);
        assert!(matches!(err, Err(ConfigError::InvalidGqaRatio { .. })));
    }

    #[test]
    fn rejects_mrope_section_overflow() {
        let err = RopeSpec::new(10_000.0, 64, 256, true, [usize::MAX, 1, 0]);
        assert!(matches!(err, Err(ConfigError::InvalidMropeSection { .. })));
        let half_plus_one = (usize::MAX / 2) + 1;
        let err2 = RopeSpec::new(10_000.0, 64, 256, true, [half_plus_one, 32, 0]);
        assert!(matches!(err2, Err(ConfigError::InvalidMropeSection { .. })));
    }
}
