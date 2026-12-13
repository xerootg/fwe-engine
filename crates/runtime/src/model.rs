//! Zero-allocation K-column Qwen3.8 hybrid transformer forward runner and MTP draft path.
//!
//! Decoupled from concrete weight storage (GGUF, packed bundles, CUDA, FPGA) through the
//! cohesive `Qwen35Weights` trait so CPU-only, CPU+FPGA split, and GPU role-split engines
//! execute the exact same forward topology and exactness checks.

use core::fmt;

use fwe_core::attention::{AttentionError, gqa_decode_step, prepare_qkv_step};
use fwe_core::config::{LayerIndex, LayerKind, ModelConfig};
use fwe_core::gdn::{GdnDecayConvention, GdnError};
use fwe_core::ops::{
    MathError, RmsNormConvention, mtp_fuse_inputs, rms_norm_with_convention, swiglu,
};
use fwe_core::rope::{MropePosition, RopeTable};
use fwe_core::tensor::{ColumnBatch, MAX_DECODE_COLUMNS};

use crate::cache::{CacheError, HybridLayerCache, LayerStateSlot};

/// Exhaustive linear projection operation identifier for Qwen3.8 trunk and MTP layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProjectionOp {
    FullAttnQ(LayerIndex),
    FullAttnK(LayerIndex),
    FullAttnV(LayerIndex),
    FullAttnO(LayerIndex),
    LinearAttnQkv(LayerIndex),
    LinearAttnZ(LayerIndex),
    LinearAttnAlpha(LayerIndex),
    LinearAttnBeta(LayerIndex),
    LinearAttnOut(LayerIndex),
    FfnGate(LayerIndex),
    FfnUp(LayerIndex),
    FfnDown(LayerIndex),
    OutputHead,
    MtpEhProj,
    MtpAttnQ,
    MtpAttnK,
    MtpAttnV,
    MtpAttnO,
    MtpFfnGate,
    MtpFfnUp,
    MtpFfnDown,
}

/// Weight and projection provider consumed by `Qwen35Runner`.
///
/// Implementations own device placement (CPU, CUDA, FPGA row splits) and packed weight
/// formats while exposing zero-allocation K-column projections (`input[col * in_dim..]`,
/// `output[col * out_dim..]`).
pub trait Qwen35Weights {
    /// Weight-offset convention for non-gated RMSNorm weights (`Effective` for GGUF/packed,
    /// `ZeroCentered` for raw checkpoints).
    fn norm_convention(&self) -> RmsNormConvention;

    /// Decay storage convention for GDN `a_param` (`NegExpA` for GGUF `ssm_a`, `LogA` for raw).
    fn gdn_decay_convention(&self) -> GdnDecayConvention;

    /// Copies the embedding vector for `token_id` into `out` (`hidden_size`).
    fn embed_token(&mut self, token_id: u32, out: &mut [f32]) -> Result<(), ModelError>;

    /// Executes `output = W * input` across `columns` (`1..=MAX_DECODE_COLUMNS`) stored
    /// column-major (`[col * dim .. (col + 1) * dim]`).
    fn project_linear(
        &mut self,
        op: ProjectionOp,
        columns: ColumnBatch,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), ModelError>;

    fn attn_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError>;
    fn post_attn_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError>;
    fn q_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError>;
    fn k_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError>;
    fn gdn_conv_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError>;
    fn gdn_a_param(&self, layer: LayerIndex) -> Result<&[f32], ModelError>;
    fn gdn_dt_bias(&self, layer: LayerIndex) -> Result<&[f32], ModelError>;
    fn gdn_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError>;
    fn output_norm_weight(&self) -> Result<&[f32], ModelError>;

    fn mtp_enorm_weight(&self) -> Result<&[f32], ModelError>;
    fn mtp_hnorm_weight(&self) -> Result<&[f32], ModelError>;
    fn mtp_attn_norm_weight(&self) -> Result<&[f32], ModelError>;
    fn mtp_post_attn_norm_weight(&self) -> Result<&[f32], ModelError>;
    fn mtp_q_norm_weight(&self) -> Result<&[f32], ModelError>;
    fn mtp_k_norm_weight(&self) -> Result<&[f32], ModelError>;
    fn mtp_shared_head_norm_weight(&self) -> Result<&[f32], ModelError>;
}

/// Pre-allocated heap-boxed activation scratch sized once for `MAX_DECODE_COLUMNS` and `max_seq_len`.
#[derive(Debug)]
struct ForwardScratch {
    hidden: Vec<f32>,
    normed: Vec<f32>,
    mixer_out: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    q_normed: Vec<f32>,
    q_gate: Vec<f32>,
    k_normed: Vec<f32>,
    attn_out: Vec<f32>,
    attn_scores: Vec<f32>,
    gdn_mixed_in: Vec<f32>,
    gdn_mixed_conv: Vec<f32>,
    gdn_z: Vec<f32>,
    gdn_a: Vec<f32>,
    gdn_b: Vec<f32>,
    gdn_out: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_act: Vec<f32>,
    ffn_down: Vec<f32>,
    mtp_fused: Vec<f32>,
    logits: Vec<f32>,
}

impl ForwardScratch {
    fn new_boxed(model: &ModelConfig, max_seq_len: usize) -> Result<Box<Self>, ModelError> {
        let k_max = MAX_DECODE_COLUMNS;
        let hidden = model.hidden_size();
        let inter = model.intermediate_size();
        let attn = model.attention();
        let q_dim = attn.num_attention_heads() * attn.head_dim();
        let q_proj_dim = if attn.output_gate() { q_dim * 2 } else { q_dim };
        let kv_dim = attn.num_key_value_heads() * attn.head_dim();
        let lin = model.linear_attention();
        let key_dim = lin.num_key_heads() * lin.key_head_dim();
        let value_dim = lin.num_value_heads() * lin.value_head_dim();
        let conv_dim = key_dim * 2 + value_dim;
        let nv = lin.num_value_heads();
        let vocab = model.vocab_size();

        let checked = |a: usize, b: usize| a.checked_mul(b).ok_or(ModelError::CapacityOverflow);

        Ok(Box::new(Self {
            hidden: vec![0.0_f32; checked(k_max, hidden)?],
            normed: vec![0.0_f32; checked(k_max, hidden)?],
            mixer_out: vec![0.0_f32; checked(k_max, hidden)?],
            q_proj: vec![0.0_f32; checked(k_max, q_proj_dim)?],
            k_proj: vec![0.0_f32; checked(k_max, kv_dim)?],
            v_proj: vec![0.0_f32; checked(k_max, kv_dim)?],
            q_normed: vec![0.0_f32; q_dim],
            q_gate: vec![0.0_f32; q_dim],
            k_normed: vec![0.0_f32; kv_dim],
            attn_out: vec![0.0_f32; checked(k_max, q_dim)?],
            attn_scores: vec![0.0_f32; max_seq_len],
            gdn_mixed_in: vec![0.0_f32; checked(k_max, conv_dim)?],
            gdn_mixed_conv: vec![0.0_f32; conv_dim],
            gdn_z: vec![0.0_f32; checked(k_max, value_dim)?],
            gdn_a: vec![0.0_f32; checked(k_max, nv)?],
            gdn_b: vec![0.0_f32; checked(k_max, nv)?],
            gdn_out: vec![0.0_f32; checked(k_max, value_dim)?],
            ffn_gate: vec![0.0_f32; checked(k_max, inter)?],
            ffn_up: vec![0.0_f32; checked(k_max, inter)?],
            ffn_act: vec![0.0_f32; checked(k_max, inter)?],
            ffn_down: vec![0.0_f32; checked(k_max, hidden)?],
            mtp_fused: vec![0.0_f32; checked(2, hidden)?],
            logits: vec![0.0_f32; checked(k_max, vocab)?],
        }))
    }
}

/// Stateful, zero-allocation Qwen3.8 hybrid transformer runner.
#[derive(Debug)]
pub struct Qwen35Runner {
    config: ModelConfig,
    rope: RopeTable,
    cache: Box<HybridLayerCache>,
    scratch: Box<ForwardScratch>,
}

impl Qwen35Runner {
    /// Allocates the runner, hybrid KV/GDN cache, and K-column scratch buffers on the heap.
    pub fn new_boxed(config: ModelConfig, max_seq_len: usize) -> Result<Box<Self>, ModelError> {
        let rope = RopeTable::from_spec(config.rope());
        let cache = HybridLayerCache::new_boxed(&config, max_seq_len)?;
        let scratch = ForwardScratch::new_boxed(&config, max_seq_len)?;
        Ok(Box::new(Self {
            config,
            rope,
            cache,
            scratch,
        }))
    }

    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    #[must_use]
    pub fn trunk_position(&self) -> usize {
        self.cache.trunk_position()
    }

    /// Resets KV and GDN state for a new conversation/sequence without reallocating.
    pub fn reset(&mut self) {
        self.cache.reset();
    }

    /// Returns the last trunk pass's final normalized hidden state for column `col` (`0..k`),
    /// suitable as `trunk_hidden` input to `forward_mtp_draft`.
    #[must_use]
    pub fn last_normed_hidden(&self, col: usize) -> Option<&[f32]> {
        let hidden = self.config.hidden_size();
        let start = col.checked_mul(hidden)?;
        let end = start.checked_add(hidden)?;
        self.scratch.normed.get(start..end)
    }

    /// Executes one K-column (`1..=MAX_DECODE_COLUMNS`) trunk forward pass and returns
    /// column-major logits (`tokens.len() * vocab_size`) with zero hot-path heap allocations.
    pub fn forward_columns<W: Qwen35Weights>(
        &mut self,
        weights: &mut W,
        tokens: &[u32],
    ) -> Result<&[f32], ModelError> {
        let cols = ColumnBatch::new(tokens.len()).map_err(|_| ModelError::InvalidColumnCount {
            actual: tokens.len(),
            max: MAX_DECODE_COLUMNS,
        })?;
        let k = cols.get();
        let start_pos = self.cache.trunk_position();
        let end_pos = start_pos
            .checked_add(k)
            .ok_or(ModelError::CapacityOverflow)?;
        if end_pos > self.cache.max_seq_len() {
            return Err(ModelError::Cache(CacheError::SequenceFull {
                max_seq_len: self.cache.max_seq_len(),
            }));
        }
        let vocab_size = self.config.vocab_size();
        for &tok in tokens {
            if (tok as usize) >= vocab_size {
                return Err(ModelError::TokenOutOfRange {
                    token_id: tok,
                    vocab_size,
                });
            }
        }

        let hidden_size = self.config.hidden_size();
        let inter_size = self.config.intermediate_size();
        let eps = self.config.rms_norm_eps();
        let norm_conv = weights.norm_convention();
        let gdn_conv = weights.gdn_decay_convention();
        let attn_spec = self.config.attention();
        let q_dim = attn_spec.num_attention_heads() * attn_spec.head_dim();
        let q_proj_dim = if attn_spec.output_gate() {
            q_dim * 2
        } else {
            q_dim
        };
        let kv_dim = attn_spec.num_key_value_heads() * attn_spec.head_dim();
        let lin_spec = self.config.linear_attention();
        let value_dim = lin_spec.num_value_heads() * lin_spec.value_head_dim();
        let conv_dim = lin_spec.num_key_heads() * lin_spec.key_head_dim() * 2 + value_dim;
        let nv = lin_spec.num_value_heads();

        // 1. Embed all K tokens into scratch.hidden[0..k * hidden_size].
        for (c, &tok) in tokens.iter().enumerate() {
            let dst = &mut self.scratch.hidden[c * hidden_size..(c + 1) * hidden_size];
            weights.embed_token(tok, dst)?;
        }

        // 2. Run all trunk hybrid layers (48 GDN + 16 GQA in Qwen3.8-27B).
        for raw_layer in 0..self.config.num_layers() {
            let layer_idx = self
                .config
                .layer_index(raw_layer)
                .map_err(|_| ModelError::InternalInvariant)?;
            let kind = self
                .config
                .layer_kind(layer_idx)
                .ok_or(ModelError::InternalInvariant)?;

            // Pre-attention RMSNorm across all K columns.
            let attn_norm_w = weights.attn_norm_weight(layer_idx)?;
            for c in 0..k {
                let src = &self.scratch.hidden[c * hidden_size..(c + 1) * hidden_size];
                let dst = &mut self.scratch.normed[c * hidden_size..(c + 1) * hidden_size];
                rms_norm_with_convention(src, attn_norm_w, norm_conv, eps, dst)?;
            }

            let normed_in = &self.scratch.normed[..k * hidden_size];

            match kind {
                LayerKind::LinearAttention => {
                    weights.project_linear(
                        ProjectionOp::LinearAttnQkv(layer_idx),
                        cols,
                        normed_in,
                        &mut self.scratch.gdn_mixed_in[..k * conv_dim],
                    )?;
                    weights.project_linear(
                        ProjectionOp::LinearAttnZ(layer_idx),
                        cols,
                        normed_in,
                        &mut self.scratch.gdn_z[..k * value_dim],
                    )?;
                    weights.project_linear(
                        ProjectionOp::LinearAttnAlpha(layer_idx),
                        cols,
                        normed_in,
                        &mut self.scratch.gdn_a[..k * nv],
                    )?;
                    weights.project_linear(
                        ProjectionOp::LinearAttnBeta(layer_idx),
                        cols,
                        normed_in,
                        &mut self.scratch.gdn_b[..k * nv],
                    )?;

                    let conv_w = weights.gdn_conv_weight(layer_idx)?;
                    let a_param = weights.gdn_a_param(layer_idx)?;
                    let dt_bias = weights.gdn_dt_bias(layer_idx)?;
                    let gdn_norm_w = weights.gdn_norm_weight(layer_idx)?;

                    let Some(LayerStateSlot::LinearAttention(gdn_state)) =
                        self.cache.layer_mut(layer_idx)
                    else {
                        return Err(ModelError::InternalInvariant);
                    };

                    for c in 0..k {
                        let mixed_c = &self.scratch.gdn_mixed_in[c * conv_dim..(c + 1) * conv_dim];
                        gdn_state.causal_conv1d_step_silu(
                            mixed_c,
                            conv_w,
                            &mut self.scratch.gdn_mixed_conv,
                        )?;
                        gdn_state.recurrent_step(
                            &self.scratch.gdn_mixed_conv,
                            &self.scratch.gdn_z[c * value_dim..(c + 1) * value_dim],
                            &self.scratch.gdn_a[c * nv..(c + 1) * nv],
                            &self.scratch.gdn_b[c * nv..(c + 1) * nv],
                            a_param,
                            dt_bias,
                            gdn_conv,
                            gdn_norm_w,
                            eps,
                            &mut self.scratch.gdn_out[c * value_dim..(c + 1) * value_dim],
                        )?;
                    }

                    weights.project_linear(
                        ProjectionOp::LinearAttnOut(layer_idx),
                        cols,
                        &self.scratch.gdn_out[..k * value_dim],
                        &mut self.scratch.mixer_out[..k * hidden_size],
                    )?;
                }
                LayerKind::FullAttention => {
                    weights.project_linear(
                        ProjectionOp::FullAttnQ(layer_idx),
                        cols,
                        normed_in,
                        &mut self.scratch.q_proj[..k * q_proj_dim],
                    )?;
                    weights.project_linear(
                        ProjectionOp::FullAttnK(layer_idx),
                        cols,
                        normed_in,
                        &mut self.scratch.k_proj[..k * kv_dim],
                    )?;
                    weights.project_linear(
                        ProjectionOp::FullAttnV(layer_idx),
                        cols,
                        normed_in,
                        &mut self.scratch.v_proj[..k * kv_dim],
                    )?;

                    let q_norm_w = weights.q_norm_weight(layer_idx)?;
                    let k_norm_w = weights.k_norm_weight(layer_idx)?;
                    let Some(LayerStateSlot::FullAttention(kv_buf)) =
                        self.cache.layer_mut(layer_idx)
                    else {
                        return Err(ModelError::InternalInvariant);
                    };

                    for c in 0..k {
                        let pos_u32 = u32::try_from(start_pos + c)
                            .map_err(|_| ModelError::CapacityOverflow)?;
                        let gate_opt = if attn_spec.output_gate() {
                            Some(self.scratch.q_gate.as_mut_slice())
                        } else {
                            None
                        };
                        prepare_qkv_step(
                            attn_spec,
                            &self.rope,
                            MropePosition::text(pos_u32),
                            &self.scratch.q_proj[c * q_proj_dim..(c + 1) * q_proj_dim],
                            &self.scratch.k_proj[c * kv_dim..(c + 1) * kv_dim],
                            q_norm_w,
                            k_norm_w,
                            norm_conv,
                            eps,
                            &mut self.scratch.q_normed,
                            gate_opt,
                            &mut self.scratch.k_normed,
                        )?;
                        let v_c = &self.scratch.v_proj[c * kv_dim..(c + 1) * kv_dim];
                        kv_buf.append_token(&self.scratch.k_normed, v_c)?;
                        let kv_view = kv_buf.as_view()?;
                        let gate_ref = if attn_spec.output_gate() {
                            Some(self.scratch.q_gate.as_slice())
                        } else {
                            None
                        };
                        gqa_decode_step(
                            attn_spec,
                            &self.scratch.q_normed,
                            gate_ref,
                            kv_view,
                            &mut self.scratch.attn_scores,
                            &mut self.scratch.attn_out[c * q_dim..(c + 1) * q_dim],
                        )?;
                    }

                    weights.project_linear(
                        ProjectionOp::FullAttnO(layer_idx),
                        cols,
                        &self.scratch.attn_out[..k * q_dim],
                        &mut self.scratch.mixer_out[..k * hidden_size],
                    )?;
                }
            }

            // Attention residual add.
            add_in_place(
                &mut self.scratch.hidden[..k * hidden_size],
                &self.scratch.mixer_out[..k * hidden_size],
            );

            // Post-attention RMSNorm across all K columns.
            let post_norm_w = weights.post_attn_norm_weight(layer_idx)?;
            for c in 0..k {
                let src = &self.scratch.hidden[c * hidden_size..(c + 1) * hidden_size];
                let dst = &mut self.scratch.normed[c * hidden_size..(c + 1) * hidden_size];
                rms_norm_with_convention(src, post_norm_w, norm_conv, eps, dst)?;
            }

            // K-column SwiGLU FFN (the hot path split across CPU + FPGA).
            let ffn_in = &self.scratch.normed[..k * hidden_size];
            weights.project_linear(
                ProjectionOp::FfnGate(layer_idx),
                cols,
                ffn_in,
                &mut self.scratch.ffn_gate[..k * inter_size],
            )?;
            weights.project_linear(
                ProjectionOp::FfnUp(layer_idx),
                cols,
                ffn_in,
                &mut self.scratch.ffn_up[..k * inter_size],
            )?;
            swiglu(
                &self.scratch.ffn_gate[..k * inter_size],
                &self.scratch.ffn_up[..k * inter_size],
                &mut self.scratch.ffn_act[..k * inter_size],
            )?;
            weights.project_linear(
                ProjectionOp::FfnDown(layer_idx),
                cols,
                &self.scratch.ffn_act[..k * inter_size],
                &mut self.scratch.ffn_down[..k * hidden_size],
            )?;

            // FFN residual add.
            add_in_place(
                &mut self.scratch.hidden[..k * hidden_size],
                &self.scratch.ffn_down[..k * hidden_size],
            );
        }

        // 3. Final output RMSNorm + OutputHead logits for all K columns.
        let out_norm_w = weights.output_norm_weight()?;
        for c in 0..k {
            let src = &self.scratch.hidden[c * hidden_size..(c + 1) * hidden_size];
            let dst = &mut self.scratch.normed[c * hidden_size..(c + 1) * hidden_size];
            rms_norm_with_convention(src, out_norm_w, norm_conv, eps, dst)?;
        }
        weights.project_linear(
            ProjectionOp::OutputHead,
            cols,
            &self.scratch.normed[..k * hidden_size],
            &mut self.scratch.logits[..k * vocab_size],
        )?;

        self.cache.advance_trunk_position(k)?;
        Ok(&self.scratch.logits[..k * vocab_size])
    }

    /// Runs the single-layer Qwen3.8 MTP draft head for `draft_token` fused with `trunk_hidden`
    /// at sequence position `pos`, returning next-draft logits (`vocab_size`).
    pub fn forward_mtp_draft<W: Qwen35Weights>(
        &mut self,
        weights: &mut W,
        draft_token: u32,
        trunk_hidden: &[f32],
        pos: u32,
    ) -> Result<&[f32], ModelError> {
        if self.config.mtp().num_hidden_layers() == 0 {
            return Err(ModelError::MtpNotConfigured);
        }
        let hidden_size = self.config.hidden_size();
        if trunk_hidden.len() != hidden_size {
            return Err(ModelError::DimensionMismatch {
                expected: hidden_size,
                actual: trunk_hidden.len(),
            });
        }
        let vocab_size = self.config.vocab_size();
        if (draft_token as usize) >= vocab_size {
            return Err(ModelError::TokenOutOfRange {
                token_id: draft_token,
                vocab_size,
            });
        }

        let one_col = ColumnBatch::new(1).map_err(|_| ModelError::InternalInvariant)?;
        let eps = self.config.rms_norm_eps();
        let norm_conv = weights.norm_convention();
        let inter_size = self.config.intermediate_size();
        let attn_spec = self.config.attention();
        let q_dim = attn_spec.num_attention_heads() * attn_spec.head_dim();
        let q_proj_dim = if attn_spec.output_gate() {
            q_dim * 2
        } else {
            q_dim
        };
        let kv_dim = attn_spec.num_key_value_heads() * attn_spec.head_dim();

        // 1. Fuse [rms_norm(embed(draft_token)), rms_norm(trunk_hidden)] -> eh_proj -> hidden.
        weights.embed_token(draft_token, &mut self.scratch.normed[..hidden_size])?;
        let enorm_w = weights.mtp_enorm_weight()?;
        let hnorm_w = weights.mtp_hnorm_weight()?;
        mtp_fuse_inputs(
            &self.scratch.normed[..hidden_size],
            trunk_hidden,
            enorm_w,
            hnorm_w,
            norm_conv,
            eps,
            &mut self.scratch.mtp_fused,
        )?;
        weights.project_linear(
            ProjectionOp::MtpEhProj,
            one_col,
            &self.scratch.mtp_fused,
            &mut self.scratch.hidden[..hidden_size],
        )?;

        // 2. MTP full-attention block (dedicated MTP KV cache).
        let mtp_attn_norm_w = weights.mtp_attn_norm_weight()?;
        rms_norm_with_convention(
            &self.scratch.hidden[..hidden_size],
            mtp_attn_norm_w,
            norm_conv,
            eps,
            &mut self.scratch.normed[..hidden_size],
        )?;
        let normed_in = &self.scratch.normed[..hidden_size];
        weights.project_linear(
            ProjectionOp::MtpAttnQ,
            one_col,
            normed_in,
            &mut self.scratch.q_proj[..q_proj_dim],
        )?;
        weights.project_linear(
            ProjectionOp::MtpAttnK,
            one_col,
            normed_in,
            &mut self.scratch.k_proj[..kv_dim],
        )?;
        weights.project_linear(
            ProjectionOp::MtpAttnV,
            one_col,
            normed_in,
            &mut self.scratch.v_proj[..kv_dim],
        )?;

        let q_norm_w = weights.mtp_q_norm_weight()?;
        let k_norm_w = weights.mtp_k_norm_weight()?;
        let gate_opt = if attn_spec.output_gate() {
            Some(self.scratch.q_gate.as_mut_slice())
        } else {
            None
        };
        prepare_qkv_step(
            attn_spec,
            &self.rope,
            MropePosition::text(pos),
            &self.scratch.q_proj[..q_proj_dim],
            &self.scratch.k_proj[..kv_dim],
            q_norm_w,
            k_norm_w,
            norm_conv,
            eps,
            &mut self.scratch.q_normed,
            gate_opt,
            &mut self.scratch.k_normed,
        )?;

        let mtp_kv = self
            .cache
            .mtp_kv_mut()
            .ok_or(ModelError::MtpNotConfigured)?;
        mtp_kv.append_token(&self.scratch.k_normed, &self.scratch.v_proj[..kv_dim])?;
        let kv_view = mtp_kv.as_view()?;
        let gate_ref = if attn_spec.output_gate() {
            Some(self.scratch.q_gate.as_slice())
        } else {
            None
        };
        gqa_decode_step(
            attn_spec,
            &self.scratch.q_normed,
            gate_ref,
            kv_view,
            &mut self.scratch.attn_scores,
            &mut self.scratch.attn_out[..q_dim],
        )?;
        weights.project_linear(
            ProjectionOp::MtpAttnO,
            one_col,
            &self.scratch.attn_out[..q_dim],
            &mut self.scratch.mixer_out[..hidden_size],
        )?;
        add_in_place(
            &mut self.scratch.hidden[..hidden_size],
            &self.scratch.mixer_out[..hidden_size],
        );

        // 3. MTP SwiGLU FFN.
        let mtp_post_norm_w = weights.mtp_post_attn_norm_weight()?;
        rms_norm_with_convention(
            &self.scratch.hidden[..hidden_size],
            mtp_post_norm_w,
            norm_conv,
            eps,
            &mut self.scratch.normed[..hidden_size],
        )?;
        let ffn_in = &self.scratch.normed[..hidden_size];
        weights.project_linear(
            ProjectionOp::MtpFfnGate,
            one_col,
            ffn_in,
            &mut self.scratch.ffn_gate[..inter_size],
        )?;
        weights.project_linear(
            ProjectionOp::MtpFfnUp,
            one_col,
            ffn_in,
            &mut self.scratch.ffn_up[..inter_size],
        )?;
        swiglu(
            &self.scratch.ffn_gate[..inter_size],
            &self.scratch.ffn_up[..inter_size],
            &mut self.scratch.ffn_act[..inter_size],
        )?;
        weights.project_linear(
            ProjectionOp::MtpFfnDown,
            one_col,
            &self.scratch.ffn_act[..inter_size],
            &mut self.scratch.ffn_down[..hidden_size],
        )?;
        add_in_place(
            &mut self.scratch.hidden[..hidden_size],
            &self.scratch.ffn_down[..hidden_size],
        );

        // 4. Shared head norm + LM head.
        let head_norm_w = weights.mtp_shared_head_norm_weight()?;
        rms_norm_with_convention(
            &self.scratch.hidden[..hidden_size],
            head_norm_w,
            norm_conv,
            eps,
            &mut self.scratch.normed[..hidden_size],
        )?;
        weights.project_linear(
            ProjectionOp::OutputHead,
            one_col,
            &self.scratch.normed[..hidden_size],
            &mut self.scratch.logits[..vocab_size],
        )?;

        Ok(&self.scratch.logits[..vocab_size])
    }

    /// Runs a single greedy decode step for `token`, returning the argmax next token ID.
    pub fn decode_greedy_step<W: Qwen35Weights>(
        &mut self,
        weights: &mut W,
        token: u32,
    ) -> Result<u32, ModelError> {
        let logits = self.forward_columns(weights, &[token])?;
        argmax_token(logits)
    }
}

/// Deterministic greedy token selector (first-maximum tie-break, rejects non-finite logits).
pub fn argmax_token(logits: &[f32]) -> Result<u32, ModelError> {
    if logits.is_empty() {
        return Err(ModelError::EmptyLogits);
    }
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if !val.is_finite() {
            return Err(ModelError::Math(MathError::NonFiniteValue));
        }
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    u32::try_from(best_idx).map_err(|_| ModelError::CapacityOverflow)
}

#[inline]
fn add_in_place(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

/// Errors produced by `Qwen35Runner` and weight providers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelError {
    InvalidColumnCount { actual: usize, max: usize },
    TokenOutOfRange { token_id: u32, vocab_size: usize },
    DimensionMismatch { expected: usize, actual: usize },
    EmptyLogits,
    MtpNotConfigured,
    CapacityOverflow,
    InternalInvariant,
    WeightProvider(&'static str),
    Cache(CacheError),
    Attention(AttentionError),
    Gdn(GdnError),
    Math(MathError),
}

impl From<CacheError> for ModelError {
    fn from(value: CacheError) -> Self {
        Self::Cache(value)
    }
}

impl From<AttentionError> for ModelError {
    fn from(value: AttentionError) -> Self {
        Self::Attention(value)
    }
}

impl From<GdnError> for ModelError {
    fn from(value: GdnError) -> Self {
        Self::Gdn(value)
    }
}

impl From<MathError> for ModelError {
    fn from(value: MathError) -> Self {
        Self::Math(value)
    }
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidColumnCount { actual, max } => {
                write!(
                    f,
                    "token batch length {actual} outside valid range 1..={max}"
                )
            }
            Self::TokenOutOfRange {
                token_id,
                vocab_size,
            } => write!(f, "token_id {token_id} out of vocab range ({vocab_size})"),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::EmptyLogits => write!(f, "logits slice cannot be empty"),
            Self::MtpNotConfigured => write!(f, "MTP draft layer is not configured on this model"),
            Self::CapacityOverflow => write!(f, "model buffer capacity overflow"),
            Self::InternalInvariant => write!(f, "internal runner state invariant violated"),
            Self::WeightProvider(msg) => write!(f, "weight provider error: {msg}"),
            Self::Cache(err) => write!(f, "cache error: {err}"),
            Self::Attention(err) => write!(f, "attention error: {err}"),
            Self::Gdn(err) => write!(f, "GDN error: {err}"),
            Self::Math(err) => write!(f, "math error: {err}"),
        }
    }
}

impl std::error::Error for ModelError {}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_core::config::{AttentionSpec, LinearAttentionSpec, MtpSpec, RopeSpec};

    /// Tiny deterministic synthetic 4-layer (3 GDN + 1 GQA + 1 MTP) model weights for unit tests.
    struct SyntheticWeights {
        unit_hidden: Vec<f32>,
        unit_head: Vec<f32>,
        unit_vhead: Vec<f32>,
        gdn_conv: Vec<f32>,
        gdn_a: Vec<f32>,
        gdn_dt: Vec<f32>,
    }

    impl SyntheticWeights {
        fn new(cfg: &ModelConfig) -> Self {
            let lin = cfg.linear_attention();
            let conv_dim = lin.num_key_heads() * lin.key_head_dim() * 2
                + lin.num_value_heads() * lin.value_head_dim();
            let mut gdn_conv = vec![0.0_f32; conv_dim * lin.conv_kernel_dim()];
            for ch in 0..conv_dim {
                // Non-trivial causal tap weights across all 4 taps.
                let k = lin.conv_kernel_dim();
                gdn_conv[ch * k + (k - 1)] = 0.7;
                if k >= 2 {
                    gdn_conv[ch * k + (k - 2)] = 0.2;
                }
            }
            Self {
                unit_hidden: vec![1.0_f32; cfg.hidden_size()],
                unit_head: vec![1.0_f32; cfg.attention().head_dim()],
                unit_vhead: vec![1.0_f32; lin.value_head_dim()],
                gdn_conv,
                gdn_a: vec![-0.5_f32; lin.num_value_heads()],
                gdn_dt: vec![0.1_f32; lin.num_value_heads()],
            }
        }

        fn deterministic_matmul(
            seed: u32,
            in_dim: usize,
            out_dim: usize,
            columns: ColumnBatch,
            input: &[f32],
            output: &mut [f32],
        ) {
            let k = columns.get();
            for c in 0..k {
                let x = &input[c * in_dim..(c + 1) * in_dim];
                let y = &mut output[c * out_dim..(c + 1) * out_dim];
                for (row, dst) in y.iter_mut().enumerate() {
                    let mut acc = 0.0_f32;
                    for (col, &xv) in x.iter().enumerate() {
                        let h = ((seed
                            .wrapping_mul(2654435761)
                            .wrapping_add((row as u32).wrapping_mul(40503))
                            .wrapping_add((col as u32).wrapping_mul(12289)))
                            >> 16)
                            & 0xff;
                        let w = ((h as f32) - 128.0) * 0.002;
                        acc = w.mul_add(xv, acc);
                    }
                    *dst = acc;
                }
            }
        }
    }

    impl Qwen35Weights for SyntheticWeights {
        fn norm_convention(&self) -> RmsNormConvention {
            RmsNormConvention::Effective
        }

        fn gdn_decay_convention(&self) -> GdnDecayConvention {
            GdnDecayConvention::NegExpA
        }

        fn embed_token(&mut self, token_id: u32, out: &mut [f32]) -> Result<(), ModelError> {
            for (i, dst) in out.iter_mut().enumerate() {
                let phase = ((token_id as usize * 17 + i * 3) % 31) as f32;
                *dst = (phase - 15.0) * 0.05;
            }
            Ok(())
        }

        fn project_linear(
            &mut self,
            op: ProjectionOp,
            columns: ColumnBatch,
            input: &[f32],
            output: &mut [f32],
        ) -> Result<(), ModelError> {
            let k = columns.get();
            let in_dim = input.len() / k;
            let out_dim = output.len() / k;
            let seed = match op {
                ProjectionOp::FullAttnQ(l) => 100 + l.get() as u32,
                ProjectionOp::FullAttnK(l) => 200 + l.get() as u32,
                ProjectionOp::FullAttnV(l) => 300 + l.get() as u32,
                ProjectionOp::FullAttnO(l) => 400 + l.get() as u32,
                ProjectionOp::LinearAttnQkv(l) => 500 + l.get() as u32,
                ProjectionOp::LinearAttnZ(l) => 600 + l.get() as u32,
                ProjectionOp::LinearAttnAlpha(l) => 700 + l.get() as u32,
                ProjectionOp::LinearAttnBeta(l) => 800 + l.get() as u32,
                ProjectionOp::LinearAttnOut(l) => 900 + l.get() as u32,
                ProjectionOp::FfnGate(l) => 1000 + l.get() as u32,
                ProjectionOp::FfnUp(l) => 1100 + l.get() as u32,
                ProjectionOp::FfnDown(l) => 1200 + l.get() as u32,
                ProjectionOp::OutputHead => 1300,
                ProjectionOp::MtpEhProj => 1400,
                ProjectionOp::MtpAttnQ => 1401,
                ProjectionOp::MtpAttnK => 1402,
                ProjectionOp::MtpAttnV => 1403,
                ProjectionOp::MtpAttnO => 1404,
                ProjectionOp::MtpFfnGate => 1405,
                ProjectionOp::MtpFfnUp => 1406,
                ProjectionOp::MtpFfnDown => 1407,
            };
            Self::deterministic_matmul(seed, in_dim, out_dim, columns, input, output);
            Ok(())
        }

        fn attn_norm_weight(&self, _layer: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn post_attn_norm_weight(&self, _layer: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn q_norm_weight(&self, _layer: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.unit_head)
        }
        fn k_norm_weight(&self, _layer: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.unit_head)
        }
        fn gdn_conv_weight(&self, _layer: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.gdn_conv)
        }
        fn gdn_a_param(&self, _layer: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.gdn_a)
        }
        fn gdn_dt_bias(&self, _layer: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.gdn_dt)
        }
        fn gdn_norm_weight(&self, _layer: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.unit_vhead)
        }
        fn output_norm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn mtp_enorm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn mtp_hnorm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn mtp_attn_norm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn mtp_post_attn_norm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn mtp_q_norm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_head)
        }
        fn mtp_k_norm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_head)
        }
        fn mtp_shared_head_norm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
    }

    fn tiny_hybrid_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
        let attention = AttentionSpec::new(4, 2, 16, true)?;
        let linear = LinearAttentionSpec::new(4, 2, 8, 4, 8)?;
        let rope = RopeSpec::new(10_000.0, 8, 16, true, [2, 1, 1])?;
        Ok(ModelConfig::new(
            32,
            64,
            24,
            128,
            1e-6,
            false,
            0,
            vec![
                LayerKind::LinearAttention,
                LayerKind::LinearAttention,
                LayerKind::LinearAttention,
                LayerKind::FullAttention,
            ],
            attention,
            linear,
            rope,
            MtpSpec::new(1, false),
        )?)
    }

    #[test]
    fn batched_k3_forward_is_bit_identical_to_sequential_k1_and_mtp_runs()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = tiny_hybrid_config()?;
        let vocab = cfg.vocab_size();
        let mut weights = SyntheticWeights::new(&cfg);
        let tokens = [3u32, 7, 19];

        // 1. Sequential K=1 x 3
        let mut seq_runner = Qwen35Runner::new_boxed(cfg.clone(), 32)?;
        let mut seq_logits = Vec::with_capacity(tokens.len() * vocab);
        for &tok in &tokens {
            let logits = seq_runner.forward_columns(&mut weights, &[tok])?;
            seq_logits.extend_from_slice(logits);
        }
        assert_eq!(seq_runner.trunk_position(), 3);

        // 2. Single batched K=3 pass
        let mut batch_runner = Qwen35Runner::new_boxed(cfg, 32)?;
        let batch_logits = batch_runner
            .forward_columns(&mut weights, &tokens)?
            .to_vec();
        assert_eq!(batch_runner.trunk_position(), 3);

        for (idx, (&a, &b)) in seq_logits.iter().zip(batch_logits.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "batch invariance mismatch at logit {idx}: seq={a} vs batch={b}"
            );
        }

        // 3. Exercise MTP draft head from last normed hidden state
        let next_tok = argmax_token(&batch_logits[2 * vocab..3 * vocab])?;
        let trunk_h = batch_runner
            .last_normed_hidden(2)
            .ok_or("missing last normed hidden")?
            .to_vec();
        let mtp_logits = batch_runner.forward_mtp_draft(&mut weights, next_tok, &trunk_h, 2)?;
        let draft_tok = argmax_token(mtp_logits)?;
        assert!((draft_tok as usize) < vocab);
        Ok(())
    }

    #[test]
    fn full_qwen3_8_27b_runner_allocates_safely_in_debug_mode()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = ModelConfig::qwen3_8_27b()?;
        let runner = Qwen35Runner::new_boxed(cfg, 64)?;
        assert_eq!(runner.trunk_position(), 0);
        Ok(())
    }
}
