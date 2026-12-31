#![forbid(unsafe_code)]
//! Pure-Rust `IeeeLane32` + `IeeeInt8Tile` reference oracle for GLM-5.3-Flash (`glm5-next`).
//!
//! Executes the full GLM-5.3-Flash trunk and `lm_head` strictly through `fwe-core`'s
//! vendor-neutral IEEE-754 reference modules (`ieee_lane32`, `ieee_glm5_ops`, `ieee_kda`,
//! `ieee_mla_indexer`, `ieee_int8_tile`), providing the authoritative 0-differing-bit oracle for
//! both CUDA (`NVRTC`) and HIP (`hipRTC`) GPU execution under [`Glm5GpuPrefillPolicy`].

use fwe_core::ggml_dot::DotMatrix;
use fwe_core::glm5::{Glm5Config, Glm5Error, Glm5Ffn, Glm5Mixer, HC_MIX, HC_STREAMS};
use fwe_core::glm5_ffn::RoutedExperts;
use fwe_core::ieee_glm5_ops::{
    IeeeOpError, ieee_gemv_f32_scaled, ieee_hc_coefficients, ieee_hc_collapse, ieee_hc_combine,
    ieee_hc_embed, ieee_hc_mean, ieee_hc_normalize, ieee_moe_accumulate, ieee_rms_norm_weighted,
    ieee_route_top_k, ieee_swiglu_clamp,
};
use fwe_core::ieee_int8_tile::{
    MoeActivationMode, MoeWeightLayout, mat_mul_q8_1_ieee_int8_tile, moe_gemv_q8_1_ieee_lane32,
};
use fwe_core::ieee_kda::{
    IeeeKdaArena, IeeeKdaError, IeeeKdaLayerParams, IeeeKdaProjectedInputs, IeeeKdaSpec,
};
use fwe_core::ieee_lane32::{
    IeeeDotWeight, q8_1_row_bytes, quantize_q8_1_row, vec_dot_ieee_lane32,
};
use fwe_core::ieee_mla_indexer::{
    IeeeDsaSlotCache, IeeeMlaIndexerError, KPOOL_SIZE, ieee_indexer_k_norm,
    ieee_indexer_score_pools, ieee_indexer_topk_select, ieee_indexer_weight_scale, ieee_mla_attend,
    ieee_mla_kq_scale, ieee_mla_rms_norm_mul,
};
use fwe_core::reference_order::ReferenceOrder;
use fwe_core::tensor::MAX_DECODE_COLUMNS;

use crate::cache::CacheError;
use crate::glm5_model::{Glm5FfnWeights, Glm5MixerWeights, Glm5RunnerError, Glm5WeightProvider};
use crate::stage_digest::{StageId, fork_fnv1a64_f32};

/// Controls whether wide dense prefill matmuls switch to hardware `INT8 x INT8 -> INT32` matrix
/// tiles (`IeeeInt8Tile`) or stay strictly in `IeeeLane32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Glm5GpuPrefillPolicy {
    /// Uses `IeeeInt8Tile` (`ieee-int8-tile@v1`) for dense 2D quantized matmuls when
    /// `n_cols >= min_cols` and `IeeeLane32` (`ieee-lane32@v1`) otherwise.
    IeeeInt8Tile { min_cols: usize },
    /// Always executes dense 2D quantized matmuls in `IeeeLane32` (`<= 8`-column strips),
    /// guaranteeing strict chunk-size invariance across prefill and decode.
    IeeeLane32Only,
}

impl Default for Glm5GpuPrefillPolicy {
    fn default() -> Self {
        Self::IeeeInt8Tile {
            min_cols: MAX_DECODE_COLUMNS + 1,
        }
    }
}

impl Glm5GpuPrefillPolicy {
    /// True when a dense 2D quantized matmul of `n_cols` columns should run in `IeeeInt8Tile`.
    #[must_use]
    pub const fn use_int8_tile(self, n_cols: usize) -> bool {
        match self {
            Self::IeeeInt8Tile { min_cols } => n_cols >= min_cols,
            Self::IeeeLane32Only => false,
        }
    }

    /// Returns whether routed MoE expert projections (`n_cols * top_k` routed pairs distributed
    /// across `n_experts` experts) dispatch through expert-bucketed `IeeeInt8Tile` matrix-core
    /// tiles rather than `IeeeLane32` per-pair GEMV.
    ///
    /// Requires `self.use_int8_tile(n_cols)` AND an average routed density of at least 4 column
    /// pairs per expert (`n_cols * top_k >= 4 * n_experts`) so 32-column matrix-core tiles are
    /// amortized rather than sparse 1-column tiles on small batches (for example, `n_cols >= 144`
    /// on a 288-expert top-8 model, while still firing at `n_cols >= 16` on 4-expert top-2 test
    /// fixtures).
    #[must_use]
    pub const fn use_moe_int8_tile(self, n_cols: usize, n_experts: usize, top_k: usize) -> bool {
        self.use_int8_tile(n_cols) && n_cols.saturating_mul(top_k) >= n_experts.saturating_mul(4)
    }

    /// Canonical [`ReferenceOrder`] identifying outputs produced under this prefill policy.
    #[must_use]
    pub const fn reference_order(self) -> ReferenceOrder {
        match self {
            Self::IeeeInt8Tile { .. } => ReferenceOrder::IeeeLane32Int8Tile,
            Self::IeeeLane32Only => ReferenceOrder::IeeeLane32,
        }
    }

    /// Whether wide prefill uses `IeeeInt8Tile`.
    #[must_use]
    pub const fn uses_int8_tile_prefill(self) -> bool {
        matches!(self, Self::IeeeInt8Tile { .. })
    }
}

fn map_ieee_op_err(err: IeeeOpError) -> Glm5RunnerError {
    Glm5RunnerError::Backend(Box::new(fwe_core::backend::BackendError::Io {
        context: "executing IeeeLane32 op",
        message: err.to_string(),
    }))
}

fn map_ieee_kda_err(err: IeeeKdaError) -> Glm5RunnerError {
    Glm5RunnerError::Backend(Box::new(fwe_core::backend::BackendError::Io {
        context: "executing IeeeLane32 KDA",
        message: err.to_string(),
    }))
}

fn map_ieee_dsa_err(err: IeeeMlaIndexerError) -> Glm5RunnerError {
    Glm5RunnerError::Backend(Box::new(fwe_core::backend::BackendError::Io {
        context: "executing IeeeLane32 MLA/indexer",
        message: err.to_string(),
    }))
}

fn quantize_rows_q8_1(x: &[f32], in_dim: usize, n_rows: usize) -> Result<Vec<u8>, Glm5RunnerError> {
    let row_bytes = q8_1_row_bytes(in_dim)?;
    let mut out = vec![0_u8; n_rows * row_bytes];
    for r in 0..n_rows {
        quantize_q8_1_row(
            &x[r * in_dim..(r + 1) * in_dim],
            &mut out[r * row_bytes..(r + 1) * row_bytes],
        )?;
    }
    Ok(out)
}

fn dense_matmul_q8_1(
    matrix: DotMatrix<'_>,
    y_q8_1: &[u8],
    in_dim: usize,
    out_dim: usize,
    n_cols: usize,
    policy: Glm5GpuPrefillPolicy,
    out: &mut [f32],
) -> Result<(), Glm5RunnerError> {
    let weight = IeeeDotWeight::try_from(matrix.weight().quant_type())?;
    matrix.check_shape(out_dim, in_dim)?;
    if policy.use_int8_tile(n_cols) {
        mat_mul_q8_1_ieee_int8_tile(weight, matrix.data(), y_q8_1, in_dim, out_dim, n_cols, out)?;
        return Ok(());
    }
    let w_row_bytes = weight.quant_type().row_bytes(in_dim)?;
    let y_row_bytes = q8_1_row_bytes(in_dim)?;
    for col in 0..n_cols {
        let y_col = &y_q8_1[col * y_row_bytes..(col + 1) * y_row_bytes];
        let out_col = &mut out[col * out_dim..(col + 1) * out_dim];
        for (row, dst) in out_col.iter_mut().enumerate() {
            let w_row = &matrix.data()[row * w_row_bytes..(row + 1) * w_row_bytes];
            *dst = vec_dot_ieee_lane32(weight, w_row, y_col)?;
        }
    }
    Ok(())
}

/// Pure-Rust multi-slot `IeeeLane32` + `IeeeInt8Tile` reference executor for GLM-5.3-Flash.
#[derive(Debug)]
pub struct Glm5IeeeReferenceRunner {
    config: Glm5Config,
    max_seq_len: usize,
    num_slots: usize,
    policy: Glm5GpuPrefillPolicy,
    kda_arenas: Vec<IeeeKdaArena>,
    dsa_caches: Vec<IeeeDsaSlotCache>,
    seq_lens: Vec<usize>,
    stage_digests: Vec<(StageId, u64)>,
}

impl Glm5IeeeReferenceRunner {
    /// Allocates a multi-slot pure-Rust IEEE reference runner matching `config`, `max_seq_len`,
    /// `num_slots`, and `policy`.
    pub fn new_boxed(
        config: Glm5Config,
        max_seq_len: usize,
        num_slots: usize,
        policy: Glm5GpuPrefillPolicy,
    ) -> Result<Box<Self>, Glm5RunnerError> {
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
        if num_slots == 0 {
            return Err(CacheError::CapacityOverflow.into());
        }
        let kda_cfg = config.kda();
        let kda_spec = IeeeKdaSpec::new(
            kda_cfg.heads(),
            kda_cfg.head_dim(),
            kda_cfg.gate_form(),
            kda_cfg.rms_eps(),
        )
        .map_err(map_ieee_kda_err)?;
        let mut kda_arenas = Vec::with_capacity(config.kda_layer_count());
        let mut dsa_caches = Vec::with_capacity(config.dsa_layer_count());
        let mla = config.mla();
        let idx = config.indexer();
        for &mixer in config.spec().mixers() {
            match mixer {
                Glm5Mixer::Kda => {
                    kda_arenas.push(
                        *IeeeKdaArena::new_boxed(kda_spec, num_slots).map_err(map_ieee_kda_err)?,
                    );
                }
                Glm5Mixer::Dsa => {
                    let cache = IeeeDsaSlotCache::new(&mla, &idx, num_slots, max_seq_len)
                        .map_err(map_ieee_dsa_err)?;
                    dsa_caches.push(cache);
                }
            }
        }
        Ok(Box::new(Self {
            config,
            max_seq_len,
            num_slots,
            policy,
            kda_arenas,
            dsa_caches,
            seq_lens: vec![0; num_slots],
            stage_digests: Vec::new(),
        }))
    }

    #[must_use]
    pub const fn policy(&self) -> Glm5GpuPrefillPolicy {
        self.policy
    }

    #[must_use]
    pub fn seq_len(&self, slot: usize) -> usize {
        self.seq_lens.get(slot).copied().unwrap_or(0)
    }

    #[must_use]
    pub fn stage_digests(&self) -> &[(StageId, u64)] {
        &self.stage_digests
    }

    /// Resets `slot` back to position 0 across all KDA and DSA layers.
    pub fn reset_slot(&mut self, slot: usize) -> Result<(), Glm5RunnerError> {
        if slot >= self.num_slots {
            return Err(Glm5RunnerError::InvalidSnapshot);
        }
        for arena in &mut self.kda_arenas {
            arena.reset_slot(slot).map_err(map_ieee_kda_err)?;
        }
        for dsa in &mut self.dsa_caches {
            dsa.reset_slot(slot).map_err(map_ieee_dsa_err)?;
        }
        self.seq_lens[slot] = 0;
        self.stage_digests.clear();
        Ok(())
    }

    /// Runs a multi-token prefill chunk on `slot` and returns `[vocab_size]` logits for the final
    /// token in `tokens`.
    pub fn forward_prefill_slot<W: Glm5WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        slot: usize,
        tokens: &[u32],
        record_stages: bool,
    ) -> Result<Vec<f32>, Glm5RunnerError> {
        if weights.config() != &self.config {
            return Err(Glm5RunnerError::ConfigMismatch);
        }
        if tokens.is_empty() {
            return Err(Glm5RunnerError::EmptyTokenBatch);
        }
        if slot >= self.num_slots {
            return Err(Glm5RunnerError::InvalidSnapshot);
        }
        let start_pos = self.seq_lens[slot];
        if start_pos + tokens.len() > self.max_seq_len {
            return Err(CacheError::SequenceFull {
                max_seq_len: self.max_seq_len,
            }
            .into());
        }
        let slot_ids =
            vec![u32::try_from(slot).map_err(|_| CacheError::CapacityOverflow)?; tokens.len()];
        let positions: Vec<u32> = (0..tokens.len())
            .map(|t| u32::try_from(start_pos + t).map_err(|_| CacheError::CapacityOverflow))
            .collect::<Result<_, _>>()?;

        let trunk_out =
            self.forward_trunk_impl(weights, &slot_ids, &positions, tokens, true, record_stages)?;
        self.seq_lens[slot] = start_pos + tokens.len();

        let hidden = self.config.hidden();
        let last_col = &trunk_out[(tokens.len() - 1) * hidden..tokens.len() * hidden];
        let lm_head = weights
            .lm_head_matrix()
            .ok_or(Glm5RunnerError::ConfigMismatch)?;
        let y_q8 = quantize_rows_q8_1(last_col, hidden, 1)?;
        let mut logits = vec![0.0_f32; self.config.vocab_size()];
        dense_matmul_q8_1(
            lm_head,
            &y_q8,
            hidden,
            self.config.vocab_size(),
            1,
            Glm5GpuPrefillPolicy::IeeeLane32Only,
            &mut logits,
        )?;
        if record_stages {
            self.stage_digests
                .push((StageId::FinalNorm, fork_fnv1a64_f32(last_col)));
            self.stage_digests
                .push((StageId::Logits, fork_fnv1a64_f32(&logits)));
        }
        Ok(logits)
    }

    /// Runs a single-token batched decode across pairwise-distinct `slots` and returns
    /// `[slots.len() * vocab_size]` logits.
    pub fn forward_decode_batch<W: Glm5WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        slots: &[usize],
        tokens: &[u32],
        record_stages: bool,
    ) -> Result<Vec<f32>, Glm5RunnerError> {
        if weights.config() != &self.config {
            return Err(Glm5RunnerError::ConfigMismatch);
        }
        if tokens.is_empty() || slots.len() != tokens.len() {
            return Err(Glm5RunnerError::DecodeBatchSequenceMismatch {
                seqs: slots.len(),
                tokens: tokens.len(),
            });
        }
        let mut slot_ids = Vec::with_capacity(slots.len());
        let mut positions = Vec::with_capacity(slots.len());
        for (i, &slot) in slots.iter().enumerate() {
            if slot >= self.num_slots || slots[..i].contains(&slot) {
                return Err(Glm5RunnerError::InvalidSnapshot);
            }
            let pos = self.seq_lens[slot];
            if pos + 1 > self.max_seq_len {
                return Err(CacheError::SequenceFull {
                    max_seq_len: self.max_seq_len,
                }
                .into());
            }
            slot_ids.push(u32::try_from(slot).map_err(|_| CacheError::CapacityOverflow)?);
            positions.push(u32::try_from(pos).map_err(|_| CacheError::CapacityOverflow)?);
        }

        let trunk_out =
            self.forward_trunk_impl(weights, &slot_ids, &positions, tokens, false, record_stages)?;
        for &slot in slots {
            self.seq_lens[slot] += 1;
        }

        let k = tokens.len();
        let hidden = self.config.hidden();
        let vocab = self.config.vocab_size();
        let lm_head = weights
            .lm_head_matrix()
            .ok_or(Glm5RunnerError::ConfigMismatch)?;
        let y_q8 = quantize_rows_q8_1(&trunk_out, hidden, k)?;
        let mut logits = vec![0.0_f32; k * vocab];
        dense_matmul_q8_1(lm_head, &y_q8, hidden, vocab, k, self.policy, &mut logits)?;
        if record_stages {
            self.stage_digests.push((
                StageId::FinalNorm,
                fork_fnv1a64_f32(&trunk_out[(k - 1) * hidden..k * hidden]),
            ));
            self.stage_digests.push((
                StageId::Logits,
                fork_fnv1a64_f32(&logits[(k - 1) * vocab..k * vocab]),
            ));
        }
        Ok(logits)
    }

    fn forward_trunk_impl<W: Glm5WeightProvider + ?Sized>(
        &mut self,
        weights: &mut W,
        slot_ids: &[u32],
        positions: &[u32],
        tokens: &[u32],
        single_slot_prefill: bool,
        record_stages: bool,
    ) -> Result<Vec<f32>, Glm5RunnerError> {
        self.stage_digests.clear();
        let k = tokens.len();
        let hidden = self.config.hidden();
        let hc_dim = hidden * HC_STREAMS;
        let spec = self.config.spec();
        let rms_eps = spec.rms_eps();
        let policy = self.policy;

        let mut streams = vec![0.0_f32; k * hc_dim];
        let mut streams_next = vec![0.0_f32; k * hc_dim];
        let mut embed_row = vec![0.0_f32; hidden];
        for (col, &tok) in tokens.iter().enumerate() {
            weights.embed_token(tok, &mut embed_row)?;
            ieee_hc_embed(&embed_row, &mut streams[col * hc_dim..(col + 1) * hc_dim])
                .map_err(map_ieee_op_err)?;
        }
        if record_stages {
            self.stage_digests
                .push((StageId::Embed, fork_fnv1a64_f32(&streams)));
        }

        let mut kda_idx = 0usize;
        let mut dsa_idx = 0usize;
        let kda_cfg = self.config.kda();
        let mla_spec = self.config.mla();
        let idx_spec = self.config.indexer();
        let max_pools_stride = (self.max_seq_len / KPOOL_SIZE).max(1);
        let max_sel_stride = idx_spec.pool_budget() * KPOOL_SIZE + (KPOOL_SIZE - 1);

        for il in 0..spec.layers() {
            let (lw, _) = weights.trunk_layer_and_ops(il)?;
            let layer_u16 = u16::try_from(il).map_err(|_| CacheError::CapacityOverflow)?;

            // 1. hc_attn pre-collapse + attn_norm
            let mut hc_normed = vec![0.0_f32; k * hc_dim];
            for col in 0..k {
                ieee_hc_normalize(
                    &streams[col * hc_dim..(col + 1) * hc_dim],
                    rms_eps,
                    &mut hc_normed[col * hc_dim..(col + 1) * hc_dim],
                )
                .map_err(map_ieee_op_err)?;
            }
            let hc_y_q8 = quantize_rows_q8_1(&hc_normed, hc_dim, k)?;
            let mut hc_mixes = vec![0.0_f32; k * HC_MIX];
            dense_matmul_q8_1(
                lw.hc_attn_fn,
                &hc_y_q8,
                hc_dim,
                HC_MIX,
                k,
                policy,
                &mut hc_mixes,
            )?;

            let mut hc_coeffs = Vec::with_capacity(k);
            let mut collapsed = vec![0.0_f32; hidden];
            let mut normed_cols = vec![0.0_f32; k * hidden];
            for col in 0..k {
                let mut m_arr = [0.0_f32; HC_MIX];
                m_arr.copy_from_slice(&hc_mixes[col * HC_MIX..(col + 1) * HC_MIX]);
                let coeffs = ieee_hc_coefficients(
                    &m_arr,
                    lw.hc_attn.scale(),
                    lw.hc_attn.base(),
                    lw.hc_attn.eps(),
                    lw.hc_attn.sinkhorn_iterations(),
                )
                .map_err(map_ieee_op_err)?;
                ieee_hc_collapse(
                    &streams[col * hc_dim..(col + 1) * hc_dim],
                    coeffs.pre(),
                    &mut collapsed,
                )
                .map_err(map_ieee_op_err)?;
                ieee_rms_norm_weighted(
                    &collapsed,
                    lw.attn_norm,
                    rms_eps,
                    &mut normed_cols[col * hidden..(col + 1) * hidden],
                )
                .map_err(map_ieee_op_err)?;
                hc_coeffs.push(coeffs);
            }

            // 2. Mixer (KDA or DSA)
            let mut sublayer_cols = vec![0.0_f32; k * hidden];
            match lw.mixer {
                Glm5MixerWeights::Kda(kda_w) => {
                    let inner = kda_cfg.inner();
                    let heads = kda_cfg.heads();
                    let head_dim = kda_cfg.head_dim();
                    let x_q8 = quantize_rows_q8_1(&normed_cols, hidden, k)?;
                    let mut q_proj = vec![0.0_f32; k * inner];
                    let mut k_proj = vec![0.0_f32; k * inner];
                    let mut v_proj = vec![0.0_f32; k * inner];
                    let mut f_low = vec![0.0_f32; k * head_dim];
                    let mut f_proj = vec![0.0_f32; k * inner];
                    let mut beta_proj = vec![0.0_f32; k * heads];
                    let mut g_low = vec![0.0_f32; k * head_dim];
                    let mut g_proj = vec![0.0_f32; k * inner];

                    dense_matmul_q8_1(kda_w.q, &x_q8, hidden, inner, k, policy, &mut q_proj)?;
                    dense_matmul_q8_1(kda_w.k, &x_q8, hidden, inner, k, policy, &mut k_proj)?;
                    dense_matmul_q8_1(kda_w.v, &x_q8, hidden, inner, k, policy, &mut v_proj)?;
                    dense_matmul_q8_1(kda_w.f_a, &x_q8, hidden, head_dim, k, policy, &mut f_low)?;
                    dense_matmul_q8_1(kda_w.beta, &x_q8, hidden, heads, k, policy, &mut beta_proj)?;
                    dense_matmul_q8_1(kda_w.g_a, &x_q8, hidden, head_dim, k, policy, &mut g_low)?;

                    let f_low_q8 = quantize_rows_q8_1(&f_low, head_dim, k)?;
                    dense_matmul_q8_1(
                        kda_w.f_b,
                        &f_low_q8,
                        head_dim,
                        inner,
                        k,
                        policy,
                        &mut f_proj,
                    )?;
                    let g_low_q8 = quantize_rows_q8_1(&g_low, head_dim, k)?;
                    dense_matmul_q8_1(
                        kda_w.g_b,
                        &g_low_q8,
                        head_dim,
                        inner,
                        k,
                        policy,
                        &mut g_proj,
                    )?;

                    let params = IeeeKdaLayerParams {
                        q_conv_w: kda_w.q_conv,
                        k_conv_w: kda_w.k_conv,
                        v_conv_w: kda_w.v_conv,
                        dt_bias: kda_w.dt_bias,
                        ssm_a: kda_w.ssm_a,
                        norm_w: kda_w.norm,
                    };
                    let inputs = IeeeKdaProjectedInputs {
                        q_proj: &q_proj,
                        k_proj: &k_proj,
                        v_proj: &v_proj,
                        f_proj: &f_proj,
                        beta_proj: &beta_proj,
                        out_gate_proj: &g_proj,
                    };
                    let mut gated_out = vec![0.0_f32; k * inner];
                    let arena = &mut self.kda_arenas[kda_idx];
                    if single_slot_prefill {
                        arena
                            .prefill_projected_slot(
                                slot_ids[0],
                                &params,
                                &inputs,
                                k,
                                &mut gated_out,
                            )
                            .map_err(map_ieee_kda_err)?;
                    } else {
                        arena
                            .step_projected_batch(slot_ids, &params, &inputs, &mut gated_out)
                            .map_err(map_ieee_kda_err)?;
                    }
                    kda_idx += 1;

                    let gated_q8 = quantize_rows_q8_1(&gated_out, inner, k)?;
                    dense_matmul_q8_1(
                        kda_w.out,
                        &gated_q8,
                        inner,
                        hidden,
                        k,
                        policy,
                        &mut sublayer_cols,
                    )?;
                }
                Glm5MixerWeights::Dsa {
                    mla: mla_w,
                    indexer: idx_w,
                } => {
                    let q_rank = mla_spec.q_rank();
                    let mla_heads = mla_spec.heads();
                    let key_dim = mla_spec.key_dim();
                    let latent = mla_spec.latent();
                    let value_dim = mla_spec.value_dim();
                    let idx_heads = idx_spec.heads();
                    let idx_d = idx_spec.head_dim();

                    let x_q8 = quantize_rows_q8_1(&normed_cols, hidden, k)?;
                    let mut q_a_raw = vec![0.0_f32; k * q_rank];
                    let mut kv_raw = vec![0.0_f32; k * latent];
                    let mut idx_k_raw = vec![0.0_f32; k * idx_d];
                    let mut idx_gate = vec![0.0_f32; k * idx_d];
                    dense_matmul_q8_1(mla_w.q_a, &x_q8, hidden, q_rank, k, policy, &mut q_a_raw)?;
                    dense_matmul_q8_1(mla_w.kv_a, &x_q8, hidden, latent, k, policy, &mut kv_raw)?;
                    dense_matmul_q8_1(idx_w.k, &x_q8, hidden, idx_d, k, policy, &mut idx_k_raw)?;
                    dense_matmul_q8_1(idx_w.gate, &x_q8, hidden, idx_d, k, policy, &mut idx_gate)?;

                    let mut q_resid = vec![0.0_f32; k * q_rank];
                    ieee_mla_rms_norm_mul(
                        &q_a_raw,
                        mla_w.q_a_norm,
                        q_rank,
                        k,
                        mla_spec.rms_eps(),
                        &mut q_resid,
                    )
                    .map_err(map_ieee_dsa_err)?;

                    let mut latent_cur = vec![0.0_f32; k * latent];
                    ieee_mla_rms_norm_mul(
                        &kv_raw,
                        mla_w.kv_a_norm,
                        latent,
                        k,
                        mla_spec.rms_eps(),
                        &mut latent_cur,
                    )
                    .map_err(map_ieee_dsa_err)?;

                    let mut idx_k = vec![0.0_f32; k * idx_d];
                    ieee_indexer_k_norm(
                        &idx_k_raw,
                        idx_w.k_norm,
                        idx_w.k_norm_bias,
                        idx_d,
                        k,
                        idx_spec.norm_eps(),
                        &mut idx_k,
                    )
                    .map_err(map_ieee_dsa_err)?;

                    let mut idx_w_out = vec![0.0_f32; k * idx_heads];
                    ieee_gemv_f32_scaled(
                        idx_w.proj,
                        &normed_cols,
                        hidden,
                        idx_heads,
                        k,
                        ieee_indexer_weight_scale(&idx_spec),
                        &mut idx_w_out,
                    )
                    .map_err(map_ieee_op_err)?;

                    let q_resid_q8 = quantize_rows_q8_1(&q_resid, q_rank, k)?;
                    let mut q_heads = vec![0.0_f32; k * mla_heads * key_dim];
                    let mut idx_q = vec![0.0_f32; k * idx_heads * idx_d];
                    dense_matmul_q8_1(
                        mla_w.q_b,
                        &q_resid_q8,
                        q_rank,
                        mla_heads * key_dim,
                        k,
                        policy,
                        &mut q_heads,
                    )?;
                    dense_matmul_q8_1(
                        idx_w.q_b,
                        &q_resid_q8,
                        q_rank,
                        idx_heads * idx_d,
                        k,
                        policy,
                        &mut idx_q,
                    )?;

                    // Per-head absorbed query `q_absorbed = k_b * q_heads`.
                    let q_heads_q8 = quantize_rows_q8_1(&q_heads, key_dim, k * mla_heads)?;
                    let kb_weight = IeeeDotWeight::try_from(mla_w.k_b.weight().quant_type())?;
                    let kb_layout =
                        MoeWeightLayout::contiguous_arena(kb_weight, key_dim, latent, mla_heads)?;
                    let mut q_absorbed = vec![0.0_f32; k * mla_heads * latent];
                    if policy.use_int8_tile(k) {
                        let y_row_bytes = q8_1_row_bytes(key_dim)?;
                        let head_w_bytes = kb_layout.matrix_bytes();
                        for col in 0..k {
                            for h in 0..mla_heads {
                                let pair = col * mla_heads + h;
                                mat_mul_q8_1_ieee_int8_tile(
                                    kb_weight,
                                    &mla_w.k_b.data()[h * head_w_bytes..(h + 1) * head_w_bytes],
                                    &q_heads_q8[pair * y_row_bytes..(pair + 1) * y_row_bytes],
                                    key_dim,
                                    latent,
                                    1,
                                    &mut q_absorbed[pair * latent..(pair + 1) * latent],
                                )?;
                            }
                        }
                    } else {
                        let head_slots: Vec<u32> = (0..k)
                            .flat_map(|_| (0..mla_heads).map(|h| h as u32))
                            .collect();
                        moe_gemv_q8_1_ieee_lane32(
                            kb_layout,
                            mla_w.k_b.data(),
                            &head_slots,
                            &q_heads_q8,
                            k,
                            mla_heads,
                            MoeActivationMode::PerRoutedSlot,
                            &mut q_absorbed,
                        )?;
                    }

                    // Update DSA cache (MLA F16 latent + k=4 k-pool indexer).
                    let dsa_cache = &mut self.dsa_caches[dsa_idx];
                    let cols_desc = if single_slot_prefill {
                        let mut cols = Vec::with_capacity(k);
                        let sid = slot_ids[0] as usize;
                        for col in 0..k {
                            let one = dsa_cache
                                .append_columns(
                                    &[sid],
                                    &latent_cur[col * latent..(col + 1) * latent],
                                    &idx_k[col * idx_d..(col + 1) * idx_d],
                                    &idx_gate[col * idx_d..(col + 1) * idx_d],
                                    idx_w.ape,
                                )
                                .map_err(map_ieee_dsa_err)?;
                            cols.extend(one);
                        }
                        cols
                    } else {
                        let sids: Vec<usize> = slot_ids.iter().map(|&s| s as usize).collect();
                        dsa_cache
                            .append_columns(&sids, &latent_cur, &idx_k, &idx_gate, idx_w.ape)
                            .map_err(map_ieee_dsa_err)?
                    };
                    debug_assert!(cols_desc.iter().enumerate().all(|(col, c)| {
                        c.slot_id == slot_ids[col] as usize && c.position == positions[col] as usize
                    }));

                    let mut pool_scores = vec![0.0_f32; k * max_pools_stride];
                    ieee_indexer_score_pools(
                        &idx_q,
                        &idx_w_out,
                        dsa_cache.pooled_cache(),
                        &cols_desc,
                        idx_heads,
                        idx_d,
                        self.max_seq_len / KPOOL_SIZE,
                        max_pools_stride,
                        &mut pool_scores,
                    )
                    .map_err(map_ieee_dsa_err)?;

                    let mut selected_tokens = vec![0_u32; k * max_sel_stride];
                    let mut selected_counts = vec![0_u32; k];
                    let mut cut_tied_out = vec![0_u32; k];
                    ieee_indexer_topk_select(
                        &pool_scores,
                        &cols_desc,
                        idx_spec.pool_budget(),
                        max_pools_stride,
                        max_sel_stride,
                        &mut selected_tokens,
                        &mut selected_counts,
                        &mut cut_tied_out,
                    )
                    .map_err(map_ieee_dsa_err)?;

                    let mut mla_attn = vec![0.0_f32; k * mla_heads * latent];
                    ieee_mla_attend(
                        &q_absorbed,
                        dsa_cache.latent_cache(),
                        &cols_desc,
                        &selected_tokens,
                        &selected_counts,
                        mla_heads,
                        latent,
                        self.max_seq_len,
                        max_sel_stride,
                        ieee_mla_kq_scale(&mla_spec),
                        &mut mla_attn,
                    )
                    .map_err(map_ieee_dsa_err)?;
                    dsa_idx += 1;

                    // Per-head value projection `mla_values = v_b * mla_attn`.
                    let attn_q8 = quantize_rows_q8_1(&mla_attn, latent, k * mla_heads)?;
                    let vb_weight = IeeeDotWeight::try_from(mla_w.v_b.weight().quant_type())?;
                    let vb_layout =
                        MoeWeightLayout::contiguous_arena(vb_weight, latent, value_dim, mla_heads)?;
                    let mut mla_values = vec![0.0_f32; k * mla_heads * value_dim];
                    if policy.use_int8_tile(k) {
                        let y_row_bytes = q8_1_row_bytes(latent)?;
                        let head_w_bytes = vb_layout.matrix_bytes();
                        for col in 0..k {
                            for h in 0..mla_heads {
                                let pair = col * mla_heads + h;
                                mat_mul_q8_1_ieee_int8_tile(
                                    vb_weight,
                                    &mla_w.v_b.data()[h * head_w_bytes..(h + 1) * head_w_bytes],
                                    &attn_q8[pair * y_row_bytes..(pair + 1) * y_row_bytes],
                                    latent,
                                    value_dim,
                                    1,
                                    &mut mla_values[pair * value_dim..(pair + 1) * value_dim],
                                )?;
                            }
                        }
                    } else {
                        let head_slots: Vec<u32> = (0..k)
                            .flat_map(|_| (0..mla_heads).map(|h| h as u32))
                            .collect();
                        moe_gemv_q8_1_ieee_lane32(
                            vb_layout,
                            mla_w.v_b.data(),
                            &head_slots,
                            &attn_q8,
                            k,
                            mla_heads,
                            MoeActivationMode::PerRoutedSlot,
                            &mut mla_values,
                        )?;
                    }

                    let values_q8 = quantize_rows_q8_1(&mla_values, mla_heads * value_dim, k)?;
                    dense_matmul_q8_1(
                        mla_w.out,
                        &values_q8,
                        mla_heads * value_dim,
                        hidden,
                        k,
                        policy,
                        &mut sublayer_cols,
                    )?;
                }
            }

            // 3. hc_attn post-combine
            for (col, coeffs) in hc_coeffs.iter().enumerate() {
                ieee_hc_combine(
                    &sublayer_cols[col * hidden..(col + 1) * hidden],
                    &streams[col * hc_dim..(col + 1) * hc_dim],
                    coeffs.post(),
                    coeffs.comb(),
                    &mut streams_next[col * hc_dim..(col + 1) * hc_dim],
                )
                .map_err(map_ieee_op_err)?;
            }
            core::mem::swap(&mut streams, &mut streams_next);
            if record_stages {
                self.stage_digests.push((
                    StageId::LayerAttn { layer: layer_u16 },
                    fork_fnv1a64_f32(&streams),
                ));
            }

            // 4. hc_ffn pre-collapse + ffn_norm
            for col in 0..k {
                ieee_hc_normalize(
                    &streams[col * hc_dim..(col + 1) * hc_dim],
                    rms_eps,
                    &mut hc_normed[col * hc_dim..(col + 1) * hc_dim],
                )
                .map_err(map_ieee_op_err)?;
            }
            let hc_ffn_y_q8 = quantize_rows_q8_1(&hc_normed, hc_dim, k)?;
            dense_matmul_q8_1(
                lw.hc_ffn_fn,
                &hc_ffn_y_q8,
                hc_dim,
                HC_MIX,
                k,
                policy,
                &mut hc_mixes,
            )?;

            hc_coeffs.clear();
            for col in 0..k {
                let mut m_arr = [0.0_f32; HC_MIX];
                m_arr.copy_from_slice(&hc_mixes[col * HC_MIX..(col + 1) * HC_MIX]);
                let coeffs = ieee_hc_coefficients(
                    &m_arr,
                    lw.hc_ffn.scale(),
                    lw.hc_ffn.base(),
                    lw.hc_ffn.eps(),
                    lw.hc_ffn.sinkhorn_iterations(),
                )
                .map_err(map_ieee_op_err)?;
                ieee_hc_collapse(
                    &streams[col * hc_dim..(col + 1) * hc_dim],
                    coeffs.pre(),
                    &mut collapsed,
                )
                .map_err(map_ieee_op_err)?;
                ieee_rms_norm_weighted(
                    &collapsed,
                    lw.ffn_norm,
                    rms_eps,
                    &mut normed_cols[col * hidden..(col + 1) * hidden],
                )
                .map_err(map_ieee_op_err)?;
                hc_coeffs.push(coeffs);
            }

            // 5. FFN (Dense or MoE)
            match (spec.ffn(il), lw.ffn) {
                (Some(Glm5Ffn::Dense), Glm5FfnWeights::Dense(swiglu)) => {
                    let inter = swiglu.inter();
                    let x_q8 = quantize_rows_q8_1(&normed_cols, hidden, k)?;
                    let mut gate = vec![0.0_f32; k * inter];
                    let mut up = vec![0.0_f32; k * inter];
                    let mut act = vec![0.0_f32; k * inter];
                    dense_matmul_q8_1(swiglu.gate(), &x_q8, hidden, inter, k, policy, &mut gate)?;
                    dense_matmul_q8_1(swiglu.up(), &x_q8, hidden, inter, k, policy, &mut up)?;
                    ieee_swiglu_clamp(&gate, &up, swiglu.limit(), &mut act)
                        .map_err(map_ieee_op_err)?;
                    let act_q8 = quantize_rows_q8_1(&act, inter, k)?;
                    dense_matmul_q8_1(
                        swiglu.down(),
                        &act_q8,
                        inter,
                        hidden,
                        k,
                        policy,
                        &mut sublayer_cols,
                    )?;
                }
                (Some(Glm5Ffn::Moe), Glm5FfnWeights::Moe(moe)) => {
                    let n_exp = moe.num_experts();
                    let top_k = moe.experts_per_tok();
                    let exp_inter = moe.expert_inter();
                    let sh_inter = moe.shared_inter();

                    let mut router_logits = vec![0.0_f32; k * n_exp];
                    ieee_gemv_f32_scaled(
                        moe.router().weight(),
                        &normed_cols,
                        hidden,
                        n_exp,
                        k,
                        1.0_f32,
                        &mut router_logits,
                    )
                    .map_err(map_ieee_op_err)?;

                    let mut chosen_experts = vec![0_u32; k * top_k];
                    let mut chosen_weights = vec![0.0_f32; k * top_k];
                    for col in 0..k {
                        ieee_route_top_k(
                            &router_logits[col * n_exp..(col + 1) * n_exp],
                            moe.router().bias(),
                            top_k,
                            true,
                            moe.router().scale(),
                            &mut chosen_experts[col * top_k..(col + 1) * top_k],
                            &mut chosen_weights[col * top_k..(col + 1) * top_k],
                        )
                        .map_err(map_ieee_op_err)?;
                    }

                    let x_q8 = quantize_rows_q8_1(&normed_cols, hidden, k)?;
                    let shared = moe.shared();
                    let mut sh_gate = vec![0.0_f32; k * sh_inter];
                    let mut sh_up = vec![0.0_f32; k * sh_inter];
                    let mut sh_act = vec![0.0_f32; k * sh_inter];
                    let mut sh_out = vec![0.0_f32; k * hidden];
                    dense_matmul_q8_1(
                        shared.gate(),
                        &x_q8,
                        hidden,
                        sh_inter,
                        k,
                        policy,
                        &mut sh_gate,
                    )?;
                    dense_matmul_q8_1(shared.up(), &x_q8, hidden, sh_inter, k, policy, &mut sh_up)?;
                    ieee_swiglu_clamp(&sh_gate, &sh_up, shared.limit(), &mut sh_act)
                        .map_err(map_ieee_op_err)?;
                    let sh_act_q8 = quantize_rows_q8_1(&sh_act, sh_inter, k)?;
                    dense_matmul_q8_1(
                        shared.down(),
                        &sh_act_q8,
                        sh_inter,
                        hidden,
                        k,
                        policy,
                        &mut sh_out,
                    )?;

                    let mut moe_expert_outs = vec![0.0_f32; k * top_k * hidden];
                    match moe.experts() {
                        RoutedExperts::Stacked {
                            gate,
                            up,
                            down,
                            limit,
                            ..
                        } => {
                            let gw = IeeeDotWeight::try_from(gate.weight().quant_type())?;
                            let uw = IeeeDotWeight::try_from(up.weight().quant_type())?;
                            let dw = IeeeDotWeight::try_from(down.weight().quant_type())?;
                            let g_layout =
                                MoeWeightLayout::contiguous_arena(gw, hidden, exp_inter, n_exp)?;
                            let u_layout =
                                MoeWeightLayout::contiguous_arena(uw, hidden, exp_inter, n_exp)?;
                            let d_layout =
                                MoeWeightLayout::contiguous_arena(dw, exp_inter, hidden, n_exp)?;

                            let mut m_gate = vec![0.0_f32; k * top_k * exp_inter];
                            let mut m_up = vec![0.0_f32; k * top_k * exp_inter];
                            let mut m_act = vec![0.0_f32; k * top_k * exp_inter];
                            if policy.use_moe_int8_tile(k, n_exp, top_k) {
                                let x_row_bytes = q8_1_row_bytes(hidden)?;
                                let g_bytes = g_layout.matrix_bytes();
                                let u_bytes = u_layout.matrix_bytes();
                                let d_bytes = d_layout.matrix_bytes();
                                for col in 0..k {
                                    let x_col_q8 =
                                        &x_q8[col * x_row_bytes..(col + 1) * x_row_bytes];
                                    for slot_i in 0..top_k {
                                        let pair = col * top_k + slot_i;
                                        let eid = chosen_experts[pair] as usize;
                                        mat_mul_q8_1_ieee_int8_tile(
                                            gw,
                                            &gate.data()[eid * g_bytes..(eid + 1) * g_bytes],
                                            x_col_q8,
                                            hidden,
                                            exp_inter,
                                            1,
                                            &mut m_gate[pair * exp_inter..(pair + 1) * exp_inter],
                                        )?;
                                        mat_mul_q8_1_ieee_int8_tile(
                                            uw,
                                            &up.data()[eid * u_bytes..(eid + 1) * u_bytes],
                                            x_col_q8,
                                            hidden,
                                            exp_inter,
                                            1,
                                            &mut m_up[pair * exp_inter..(pair + 1) * exp_inter],
                                        )?;
                                    }
                                }
                                ieee_swiglu_clamp(&m_gate, &m_up, *limit, &mut m_act)
                                    .map_err(map_ieee_op_err)?;
                                let m_act_q8 = quantize_rows_q8_1(&m_act, exp_inter, k * top_k)?;
                                let act_row_bytes = q8_1_row_bytes(exp_inter)?;
                                for pair in 0..k * top_k {
                                    let eid = chosen_experts[pair] as usize;
                                    mat_mul_q8_1_ieee_int8_tile(
                                        dw,
                                        &down.data()[eid * d_bytes..(eid + 1) * d_bytes],
                                        &m_act_q8[pair * act_row_bytes..(pair + 1) * act_row_bytes],
                                        exp_inter,
                                        hidden,
                                        1,
                                        &mut moe_expert_outs[pair * hidden..(pair + 1) * hidden],
                                    )?;
                                }
                            } else {
                                moe_gemv_q8_1_ieee_lane32(
                                    g_layout,
                                    gate.data(),
                                    &chosen_experts,
                                    &x_q8,
                                    k,
                                    top_k,
                                    MoeActivationMode::SharedPerColumn,
                                    &mut m_gate,
                                )?;
                                moe_gemv_q8_1_ieee_lane32(
                                    u_layout,
                                    up.data(),
                                    &chosen_experts,
                                    &x_q8,
                                    k,
                                    top_k,
                                    MoeActivationMode::SharedPerColumn,
                                    &mut m_up,
                                )?;
                                ieee_swiglu_clamp(&m_gate, &m_up, *limit, &mut m_act)
                                    .map_err(map_ieee_op_err)?;
                                let m_act_q8 = quantize_rows_q8_1(&m_act, exp_inter, k * top_k)?;
                                moe_gemv_q8_1_ieee_lane32(
                                    d_layout,
                                    down.data(),
                                    &chosen_experts,
                                    &m_act_q8,
                                    k,
                                    top_k,
                                    MoeActivationMode::PerRoutedSlot,
                                    &mut moe_expert_outs,
                                )?;
                            }
                        }
                        RoutedExperts::Sourced(source) => {
                            let expert_policy = if policy.use_moe_int8_tile(k, n_exp, top_k) {
                                Glm5GpuPrefillPolicy::IeeeInt8Tile { min_cols: 1 }
                            } else {
                                Glm5GpuPrefillPolicy::IeeeLane32Only
                            };
                            let chosen_usize: Vec<usize> =
                                chosen_experts.iter().map(|&e| e as usize).collect();
                            let y_row_bytes = q8_1_row_bytes(hidden)?;
                            let mut from_col = 0usize;
                            while from_col < k {
                                let run = source.retain(&chosen_usize, top_k, from_col)?;
                                for col in from_col..from_col + run {
                                    let x_col_q8 =
                                        &x_q8[col * y_row_bytes..(col + 1) * y_row_bytes];
                                    for slot_i in 0..top_k {
                                        let eid = chosen_usize[col * top_k + slot_i];
                                        let dst = &mut moe_expert_outs[(col * top_k + slot_i)
                                            * hidden
                                            ..(col * top_k + slot_i + 1) * hidden];
                                        let mut inner_err: Option<Glm5RunnerError> = None;
                                        source.expert(eid, &mut |exp| {
                                            let res = (|| -> Result<(), Glm5RunnerError> {
                                                let mut eg = vec![0.0_f32; exp_inter];
                                                let mut eu = vec![0.0_f32; exp_inter];
                                                let mut ea = vec![0.0_f32; exp_inter];
                                                dense_matmul_q8_1(
                                                    exp.gate(),
                                                    x_col_q8,
                                                    hidden,
                                                    exp_inter,
                                                    1,
                                                    expert_policy,
                                                    &mut eg,
                                                )?;
                                                dense_matmul_q8_1(
                                                    exp.up(),
                                                    x_col_q8,
                                                    hidden,
                                                    exp_inter,
                                                    1,
                                                    expert_policy,
                                                    &mut eu,
                                                )?;
                                                ieee_swiglu_clamp(&eg, &eu, exp.limit(), &mut ea)
                                                    .map_err(map_ieee_op_err)?;
                                                let ea_q8 = quantize_rows_q8_1(&ea, exp_inter, 1)?;
                                                dense_matmul_q8_1(
                                                    exp.down(),
                                                    &ea_q8,
                                                    exp_inter,
                                                    hidden,
                                                    1,
                                                    expert_policy,
                                                    dst,
                                                )
                                            })(
                                            );
                                            if let Err(err) = res {
                                                inner_err = Some(err);
                                                false
                                            } else {
                                                true
                                            }
                                        })?;
                                        if let Some(err) = inner_err {
                                            return Err(err);
                                        }
                                    }
                                }
                                from_col += run;
                            }
                        }
                    }

                    for col in 0..k {
                        ieee_moe_accumulate(
                            &moe_expert_outs[col * top_k * hidden..(col + 1) * top_k * hidden],
                            &chosen_weights[col * top_k..(col + 1) * top_k],
                            Some(&sh_out[col * hidden..(col + 1) * hidden]),
                            hidden,
                            &mut sublayer_cols[col * hidden..(col + 1) * hidden],
                        )
                        .map_err(map_ieee_op_err)?;
                    }
                }
                _ => return Err(Glm5RunnerError::LayerKindMismatch { layer: il }),
            }

            // 6. hc_ffn post-combine
            for (col, coeffs) in hc_coeffs.iter().enumerate() {
                ieee_hc_combine(
                    &sublayer_cols[col * hidden..(col + 1) * hidden],
                    &streams[col * hc_dim..(col + 1) * hc_dim],
                    coeffs.post(),
                    coeffs.comb(),
                    &mut streams_next[col * hc_dim..(col + 1) * hc_dim],
                )
                .map_err(map_ieee_op_err)?;
            }
            core::mem::swap(&mut streams, &mut streams_next);
            if record_stages {
                self.stage_digests.push((
                    StageId::LayerFfn { layer: layer_u16 },
                    fork_fnv1a64_f32(&streams),
                ));
            }
        }

        // 7. Final hc_mean + output_norm
        let out_norm_w = weights.output_norm();
        if out_norm_w.len() != hidden {
            return Err(Glm5Error::Length {
                what: "output_norm.weight",
                expected: hidden,
                actual: out_norm_w.len(),
            }
            .into());
        }
        let mut trunk_out = vec![0.0_f32; k * hidden];
        let mut hc_mean = vec![0.0_f32; hidden];
        for col in 0..k {
            ieee_hc_mean(&streams[col * hc_dim..(col + 1) * hc_dim], &mut hc_mean)
                .map_err(map_ieee_op_err)?;
            ieee_rms_norm_weighted(
                &hc_mean,
                out_norm_w,
                rms_eps,
                &mut trunk_out[col * hidden..(col + 1) * hidden],
            )
            .map_err(map_ieee_op_err)?;
        }
        Ok(trunk_out)
    }
}
