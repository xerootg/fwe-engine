//! `IeeeLane32` (`ieee-lane32@v1`) deterministic reference for GLM-5.3-Flash NoPE MLA latent
//! attention and its `k = 4` `k-pool` Lightning Indexer (`docs/spec/glm-5.3-flash/SPEC.md` §7).
//!
//! GLM-5.3-Flash DSA layers carry no rotary position embeddings (`qk_rope_head_dim = 0`):
//! - MLA caches compressed `[latent]` F16 latent rows (`512` in production, `64` in the tiny
//!   fixture) and attends absorbed `[heads][latent]` queries over ascending selected token
//!   indices with score scale `ieee_rsqrt_f32(key_dim)`.
//! - The `k = 4` `k-pool` indexer LayerNorms each key (`indexer.k_norm`), appends `(key, gate)`
//!   as F16 to an open 4-row ring, folds completed 4-token pools with `indexer_compressor_ape`
//!   into F16 pooled keys, scores visible closed pools `0..((pos + 1) / 4)` with 32-lane strided
//!   ReLU-weighted head dots, selects the top `pool_budget = top_k / 4` pools with deterministic
//!   lower-pool-index-wins tie-breaking (canonicalizing `-0.0` to `+0.0`, excluding `-inf`,
//!   rejecting `NaN`), and appends the `0..3` open-pool tail tokens in strictly ascending order.
//!
//! Every floating-point operation uses strictly the `ieee-lane32@v1` primitives from
//! [`crate::ieee_lane32`] (`ieee_add`, `ieee_sub`, `ieee_mul`, `ieee_fma`, `ieee_max`,
//! `ieee_rcp_f32`, `ieee_exp_f32`, `ieee_rsqrt_f32`, `butterfly_reduce_add_32`) and binary16
//! conversions from [`crate::quant`], matching `glm_mla_indexer.cu` bit-for-bit across CPU,
//! NVIDIA CUDA, and AMD HIP wave32.

use core::fmt;

use crate::glm5_indexer::IndexerSpec;
use crate::glm5_mla::MlaSpec;
use crate::ieee_lane32::{
    IEEE_LANE32_LANES, butterfly_reduce_add_32, ieee_add, ieee_exp_f32, ieee_fma, ieee_max,
    ieee_mul, ieee_rcp_f32, ieee_rsqrt_f32, ieee_sub,
};
use crate::quant::{f16_to_f32, f32_to_f16};

/// Tokens per completed indexer pool (`SPEC.md` §7.3).
pub const KPOOL_SIZE: usize = 4;

/// Multiplier for one open-pool token row storing `[key | gate]` concatenated.
pub const INDEXER_OPEN_ROW_FACTOR: usize = 2;

/// One column's target conversation slot and 0-based token position in a multi-slot batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DsaColumnSlot {
    /// Conversation slot index (`0..n_slots`).
    pub slot_id: usize,
    /// 0-based token position within `slot_id` (`n_tokens = position + 1` after append).
    pub position: usize,
}

impl DsaColumnSlot {
    /// Constructs a column descriptor targeting `slot_id` at 0-based `position`.
    #[must_use]
    pub const fn new(slot_id: usize, position: usize) -> Self {
        Self { slot_id, position }
    }
}

/// Errors produced by `IeeeLane32` MLA and `k-pool` indexer reference operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IeeeMlaIndexerError {
    /// A dimension, epsilon, or geometry invariant is violated.
    InvalidSpec(&'static str),
    /// A slice length does not match the expected geometry.
    Length {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    /// A column targets a slot index outside the cache capacity.
    InvalidSlot { slot_id: usize, slots: usize },
    /// A token or pool position exceeds the per-slot buffer capacity.
    PositionOutOfBounds { position: usize, capacity: usize },
    /// A mutating batch repeats the same conversation `slot_id` across two columns.
    DuplicateSlot { slot_id: usize },
    /// A visible pool score is `NaN`, which cannot be ranked deterministically.
    NanScore { col: usize, pool: usize },
    /// A scalar parameter (such as `kq_scale` or `eps`) is not finite.
    NonFiniteInput(&'static str),
}

impl fmt::Display for IeeeMlaIndexerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpec(why) => write!(f, "invalid IEEE MLA/indexer spec: {why}"),
            Self::Length {
                name,
                expected,
                actual,
            } => write!(f, "{name}: expected {expected} elements, got {actual}"),
            Self::InvalidSlot { slot_id, slots } => {
                write!(f, "slot_id {slot_id} out of range for {slots} slots")
            }
            Self::PositionOutOfBounds { position, capacity } => {
                write!(
                    f,
                    "position {position} out of range for capacity {capacity}"
                )
            }
            Self::DuplicateSlot { slot_id } => {
                write!(f, "duplicate slot_id {slot_id} in mutating batch")
            }
            Self::NanScore { col, pool } => {
                write!(f, "column {col} indexer score at pool {pool} is NaN")
            }
            Self::NonFiniteInput(name) => write!(f, "{name} must be finite"),
        }
    }
}

impl std::error::Error for IeeeMlaIndexerError {}

fn check_len<T>(
    name: &'static str,
    slice: &[T],
    expected: usize,
) -> Result<(), IeeeMlaIndexerError> {
    if slice.len() == expected {
        Ok(())
    } else {
        Err(IeeeMlaIndexerError::Length {
            name,
            expected,
            actual: slice.len(),
        })
    }
}

fn check_lane32_width(width: usize, msg: &'static str) -> Result<(), IeeeMlaIndexerError> {
    if width == 0 || !width.is_multiple_of(IEEE_LANE32_LANES) {
        return Err(IeeeMlaIndexerError::InvalidSpec(msg));
    }
    Ok(())
}

fn check_positive_finite(val: f32, name: &'static str) -> Result<(), IeeeMlaIndexerError> {
    if val.is_finite() && val > 0.0_f32 {
        Ok(())
    } else {
        Err(IeeeMlaIndexerError::NonFiniteInput(name))
    }
}

/// Number of completed `k = 4` pools visible to a query at 0-based `position`
/// (`(position + 1) / 4`, overflow-safe).
#[must_use]
pub const fn visible_kpools(position: usize) -> usize {
    (position / KPOOL_SIZE) + (position % KPOOL_SIZE == KPOOL_SIZE - 1) as usize
}

/// `IeeeLane32` MLA attention score scale `1 / sqrt(key_dim)` via [`ieee_rsqrt_f32`].
#[must_use]
pub fn ieee_mla_kq_scale(spec: &MlaSpec) -> f32 {
    ieee_rsqrt_f32(spec.key_dim() as f32)
}

/// `IeeeLane32` indexer head-weight scale `1 / sqrt(head_dim * heads)` via [`ieee_rsqrt_f32`].
#[must_use]
pub fn ieee_indexer_weight_scale(spec: &IndexerSpec) -> f32 {
    ieee_rsqrt_f32((spec.head_dim() * spec.heads()) as f32)
}

/// `IeeeLane32` RMSNorm followed by elementwise weight multiply (`q_a_norm` and `kv_a_norm`),
/// matching `fwe_glm_mla_rms_norm_mul` bit-for-bit.
///
/// `input` and `out` are `[k_cols][dim]`, `weight` is `[dim]`, and `dim` is a positive multiple
/// of `32`.
pub fn ieee_mla_rms_norm_mul(
    input: &[f32],
    weight: &[f32],
    dim: usize,
    k_cols: usize,
    eps: f32,
    out: &mut [f32],
) -> Result<(), IeeeMlaIndexerError> {
    check_lane32_width(dim, "dim must be a positive multiple of 32")?;
    if k_cols == 0 {
        return Err(IeeeMlaIndexerError::InvalidSpec("k_cols must be positive"));
    }
    check_positive_finite(eps, "eps")?;
    let total = k_cols
        .checked_mul(dim)
        .ok_or(IeeeMlaIndexerError::InvalidSpec("k_cols * dim overflows"))?;
    check_len("input", input, total)?;
    check_len("weight", weight, dim)?;
    check_len("out", out, total)?;

    let inv_dim = ieee_rcp_f32(dim as f32);
    for col in 0..k_cols {
        let src = &input[col * dim..(col + 1) * dim];
        let dst = &mut out[col * dim..(col + 1) * dim];

        let mut lane_sq = [0.0_f32; IEEE_LANE32_LANES];
        for (lane, acc) in lane_sq.iter_mut().enumerate() {
            let mut s = 0.0_f32;
            let mut d = lane;
            while d < dim {
                let x = src[d];
                s = ieee_fma(x, x, s);
                d += IEEE_LANE32_LANES;
            }
            *acc = s;
        }
        let sum_sq = butterfly_reduce_add_32(lane_sq);
        let mean_sq = ieee_mul(sum_sq, inv_dim);
        let inv_rms = ieee_rsqrt_f32(ieee_add(mean_sq, eps));

        for d in 0..dim {
            let normed = ieee_mul(src[d], inv_rms);
            dst[d] = ieee_mul(normed, weight[d]);
        }
    }
    Ok(())
}

/// `IeeeLane32` LayerNorm with affine weight and bias (`indexer.k_norm`), matching
/// `fwe_glm_indexer_k_norm` bit-for-bit.
///
/// `input` and `out` are `[k_cols][head_dim]`, `weight` and `bias` are `[head_dim]`, and
/// `head_dim` is a positive multiple of `32`.
pub fn ieee_indexer_k_norm(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    head_dim: usize,
    k_cols: usize,
    eps: f32,
    out: &mut [f32],
) -> Result<(), IeeeMlaIndexerError> {
    check_lane32_width(head_dim, "head_dim must be a positive multiple of 32")?;
    if k_cols == 0 {
        return Err(IeeeMlaIndexerError::InvalidSpec("k_cols must be positive"));
    }
    check_positive_finite(eps, "eps")?;
    let total = k_cols
        .checked_mul(head_dim)
        .ok_or(IeeeMlaIndexerError::InvalidSpec(
            "k_cols * head_dim overflows",
        ))?;
    check_len("input", input, total)?;
    check_len("weight", weight, head_dim)?;
    check_len("bias", bias, head_dim)?;
    check_len("out", out, total)?;

    let inv_dim = ieee_rcp_f32(head_dim as f32);
    for col in 0..k_cols {
        let src = &input[col * head_dim..(col + 1) * head_dim];
        let dst = &mut out[col * head_dim..(col + 1) * head_dim];

        let mut lane_sum = [0.0_f32; IEEE_LANE32_LANES];
        for (lane, acc) in lane_sum.iter_mut().enumerate() {
            let mut s = 0.0_f32;
            let mut d = lane;
            while d < head_dim {
                s = ieee_add(s, src[d]);
                d += IEEE_LANE32_LANES;
            }
            *acc = s;
        }
        let mean = ieee_mul(butterfly_reduce_add_32(lane_sum), inv_dim);

        let mut lane_var = [0.0_f32; IEEE_LANE32_LANES];
        for (lane, acc) in lane_var.iter_mut().enumerate() {
            let mut v = 0.0_f32;
            let mut d = lane;
            while d < head_dim {
                let diff = ieee_sub(src[d], mean);
                v = ieee_fma(diff, diff, v);
                d += IEEE_LANE32_LANES;
            }
            *acc = v;
        }
        let var = ieee_mul(butterfly_reduce_add_32(lane_var), inv_dim);
        let inv_std = ieee_rsqrt_f32(ieee_add(var, eps));

        for d in 0..head_dim {
            let normed = ieee_mul(ieee_sub(src[d], mean), inv_std);
            dst[d] = ieee_add(ieee_mul(normed, weight[d]), bias[d]);
        }
    }
    Ok(())
}

/// Appends `[k_cols][latent]` compressed latents rounded to IEEE binary16 into the multi-slot
/// `latent_cache` (`[n_slots][slot_max_tokens][latent]`), matching
/// `fwe_glm_mla_latent_append_f16` bit-for-bit.
pub fn ieee_mla_latent_append_f16(
    latent_in: &[f32],
    slots: &[DsaColumnSlot],
    latent: usize,
    slot_max_tokens: usize,
    latent_cache: &mut [u16],
) -> Result<(), IeeeMlaIndexerError> {
    check_lane32_width(latent, "latent must be a positive multiple of 32")?;
    if slots.is_empty() || slot_max_tokens == 0 {
        return Err(IeeeMlaIndexerError::InvalidSpec(
            "slots and slot_max_tokens must be positive",
        ));
    }
    let slot_stride = slot_max_tokens
        .checked_mul(latent)
        .ok_or(IeeeMlaIndexerError::InvalidSpec("slot stride overflows"))?;
    if latent_cache.is_empty() || !latent_cache.len().is_multiple_of(slot_stride) {
        return Err(IeeeMlaIndexerError::InvalidSpec(
            "latent_cache length is not a positive multiple of slot_max_tokens * latent",
        ));
    }
    let n_slots = latent_cache.len() / slot_stride;
    let in_expected = slots
        .len()
        .checked_mul(latent)
        .ok_or(IeeeMlaIndexerError::InvalidSpec("latent_in len overflows"))?;
    check_len("latent_in", latent_in, in_expected)?;

    for &col_slot in slots {
        if col_slot.slot_id >= n_slots {
            return Err(IeeeMlaIndexerError::InvalidSlot {
                slot_id: col_slot.slot_id,
                slots: n_slots,
            });
        }
        if col_slot.position >= slot_max_tokens {
            return Err(IeeeMlaIndexerError::PositionOutOfBounds {
                position: col_slot.position,
                capacity: slot_max_tokens,
            });
        }
    }

    for (col, &col_slot) in slots.iter().enumerate() {
        let src = &latent_in[col * latent..(col + 1) * latent];
        let dst_off = col_slot.slot_id * slot_stride + col_slot.position * latent;
        let dst = &mut latent_cache[dst_off..dst_off + latent];
        for (d, &v) in dst.iter_mut().zip(src.iter()) {
            *d = f32_to_f16(v);
        }
    }
    Ok(())
}

/// Appends `[k_cols][head_dim]` indexer keys and gates as F16 into `open_cache`
/// (`[n_slots][4][2 * head_dim]`) and folds any completed `k = 4` pool (`pos % 4 == 3`) with
/// `ape` (`[4][head_dim]`) into `pooled_cache` (`[n_slots][slot_max_pools][head_dim]`), matching
/// `fwe_glm_indexer_cache_push_and_fold` bit-for-bit.
///
/// Columns in a single call must target pairwise-distinct `slot_id`s (as enforced by
/// `ColumnPlan`).
#[allow(clippy::too_many_arguments)]
pub fn ieee_indexer_cache_push_and_fold(
    keys_in: &[f32],
    gates_in: &[f32],
    ape: &[f32],
    slots: &[DsaColumnSlot],
    head_dim: usize,
    slot_max_pools: usize,
    open_cache: &mut [u16],
    pooled_cache: &mut [u16],
) -> Result<(), IeeeMlaIndexerError> {
    check_lane32_width(head_dim, "head_dim must be a positive multiple of 32")?;
    if slots.is_empty() || slot_max_pools == 0 {
        return Err(IeeeMlaIndexerError::InvalidSpec(
            "slots and slot_max_pools must be positive",
        ));
    }
    let open_slot_stride = KPOOL_SIZE
        .checked_mul(INDEXER_OPEN_ROW_FACTOR)
        .and_then(|n| n.checked_mul(head_dim))
        .ok_or(IeeeMlaIndexerError::InvalidSpec(
            "open slot stride overflows",
        ))?;
    let pooled_slot_stride =
        slot_max_pools
            .checked_mul(head_dim)
            .ok_or(IeeeMlaIndexerError::InvalidSpec(
                "pooled slot stride overflows",
            ))?;
    if open_cache.is_empty() || !open_cache.len().is_multiple_of(open_slot_stride) {
        return Err(IeeeMlaIndexerError::InvalidSpec(
            "open_cache length is not a positive multiple of 8 * head_dim",
        ));
    }
    let n_slots = open_cache.len() / open_slot_stride;
    let pooled_expected =
        n_slots
            .checked_mul(pooled_slot_stride)
            .ok_or(IeeeMlaIndexerError::InvalidSpec(
                "pooled_cache len overflows",
            ))?;
    check_len("pooled_cache", pooled_cache, pooled_expected)?;

    let col_expected =
        slots
            .len()
            .checked_mul(head_dim)
            .ok_or(IeeeMlaIndexerError::InvalidSpec(
                "keys_in/gates_in len overflows",
            ))?;
    check_len("keys_in", keys_in, col_expected)?;
    check_len("gates_in", gates_in, col_expected)?;
    check_len("ape", ape, KPOOL_SIZE * head_dim)?;

    for (i, &col_slot) in slots.iter().enumerate() {
        if col_slot.slot_id >= n_slots {
            return Err(IeeeMlaIndexerError::InvalidSlot {
                slot_id: col_slot.slot_id,
                slots: n_slots,
            });
        }
        if visible_kpools(col_slot.position) > slot_max_pools {
            return Err(IeeeMlaIndexerError::PositionOutOfBounds {
                position: col_slot.position / KPOOL_SIZE,
                capacity: slot_max_pools,
            });
        }
        for prev in &slots[..i] {
            if prev.slot_id == col_slot.slot_id {
                return Err(IeeeMlaIndexerError::DuplicateSlot {
                    slot_id: col_slot.slot_id,
                });
            }
        }
    }

    let row_stride = INDEXER_OPEN_ROW_FACTOR * head_dim;
    for (col, &col_slot) in slots.iter().enumerate() {
        let slot_open_base = col_slot.slot_id * open_slot_stride;
        let member = col_slot.position % KPOOL_SIZE;
        let member_base = slot_open_base + member * row_stride;
        let key_src = &keys_in[col * head_dim..(col + 1) * head_dim];
        let gate_src = &gates_in[col * head_dim..(col + 1) * head_dim];

        for c in 0..head_dim {
            let k_f16 = f32_to_f16(key_src[c]);
            let g_f16 = f32_to_f16(gate_src[c]);
            open_cache[member_base + c] = k_f16;
            open_cache[member_base + head_dim + c] = g_f16;

            if member == KPOOL_SIZE - 1 {
                let mut l = [0.0_f32; KPOOL_SIZE];
                for m in 0..KPOOL_SIZE {
                    let gm_u16 = open_cache[slot_open_base + m * row_stride + head_dim + c];
                    l[m] = ieee_add(f16_to_f32(gm_u16), ape[m * head_dim + c]);
                }
                let max_l = ieee_max(ieee_max(l[0], l[1]), ieee_max(l[2], l[3]));
                let mut e = [0.0_f32; KPOOL_SIZE];
                for m in 0..KPOOL_SIZE {
                    e[m] = ieee_exp_f32(ieee_sub(l[m], max_l));
                }
                let sum_e = ieee_add(ieee_add(ieee_add(e[0], e[1]), e[2]), e[3]);
                let inv_sum = ieee_rcp_f32(sum_e);

                let mut acc = 0.0_f32;
                for m in 0..KPOOL_SIZE {
                    let km_u16 = open_cache[slot_open_base + m * row_stride + c];
                    let w_m = ieee_mul(e[m], inv_sum);
                    acc = ieee_fma(w_m, f16_to_f32(km_u16), acc);
                }
                let pool_idx = col_slot.position / KPOOL_SIZE;
                let dst_idx = col_slot.slot_id * pooled_slot_stride + pool_idx * head_dim + c;
                pooled_cache[dst_idx] = f32_to_f16(acc);
            }
        }
    }
    Ok(())
}

/// Scores every completed pool `0..visible_kpools(slots[col].position)` for each column under
/// `IeeeLane32`, matching `fwe_glm_indexer_score_pools` bit-for-bit.
///
/// - `queries`: `[k_cols][heads][head_dim]`
/// - `head_weights`: `[k_cols][heads]` (pre-scaled by [`ieee_indexer_weight_scale`])
/// - `pooled_cache`: `[n_slots][slot_max_pools][head_dim]`
/// - `scores_out`: `[k_cols][max_pools_stride]` (writes entries `0..visible_kpools(pos)` per col)
#[allow(clippy::too_many_arguments)]
pub fn ieee_indexer_score_pools(
    queries: &[f32],
    head_weights: &[f32],
    pooled_cache: &[u16],
    slots: &[DsaColumnSlot],
    heads: usize,
    head_dim: usize,
    slot_max_pools: usize,
    max_pools_stride: usize,
    scores_out: &mut [f32],
) -> Result<(), IeeeMlaIndexerError> {
    check_lane32_width(head_dim, "head_dim must be a positive multiple of 32")?;
    if heads == 0 || slots.is_empty() || slot_max_pools == 0 {
        return Err(IeeeMlaIndexerError::InvalidSpec(
            "heads, slots, and slot_max_pools must be positive",
        ));
    }
    let pooled_slot_stride =
        slot_max_pools
            .checked_mul(head_dim)
            .ok_or(IeeeMlaIndexerError::InvalidSpec(
                "pooled slot stride overflows",
            ))?;
    if pooled_cache.is_empty() || !pooled_cache.len().is_multiple_of(pooled_slot_stride) {
        return Err(IeeeMlaIndexerError::InvalidSpec(
            "pooled_cache length is not a positive multiple of slot_max_pools * head_dim",
        ));
    }
    let n_slots = pooled_cache.len() / pooled_slot_stride;
    let q_col_len = heads
        .checked_mul(head_dim)
        .ok_or(IeeeMlaIndexerError::InvalidSpec(
            "heads * head_dim overflows",
        ))?;
    let q_expected = slots
        .len()
        .checked_mul(q_col_len)
        .ok_or(IeeeMlaIndexerError::InvalidSpec("queries len overflows"))?;
    let w_expected = slots
        .len()
        .checked_mul(heads)
        .ok_or(IeeeMlaIndexerError::InvalidSpec("weights len overflows"))?;
    let s_expected = slots
        .len()
        .checked_mul(max_pools_stride)
        .ok_or(IeeeMlaIndexerError::InvalidSpec("scores len overflows"))?;
    check_len("queries", queries, q_expected)?;
    check_len("head_weights", head_weights, w_expected)?;
    check_len("scores_out", scores_out, s_expected)?;

    for &col_slot in slots {
        if col_slot.slot_id >= n_slots {
            return Err(IeeeMlaIndexerError::InvalidSlot {
                slot_id: col_slot.slot_id,
                slots: n_slots,
            });
        }
        let visible = visible_kpools(col_slot.position);
        if visible > slot_max_pools {
            return Err(IeeeMlaIndexerError::PositionOutOfBounds {
                position: visible,
                capacity: slot_max_pools,
            });
        }
        if visible > max_pools_stride {
            return Err(IeeeMlaIndexerError::PositionOutOfBounds {
                position: visible,
                capacity: max_pools_stride,
            });
        }
    }

    for (col, &col_slot) in slots.iter().enumerate() {
        let visible = visible_kpools(col_slot.position);
        let q_col = &queries[col * q_col_len..(col + 1) * q_col_len];
        let w_col = &head_weights[col * heads..(col + 1) * heads];
        let slot_pooled = &pooled_cache[col_slot.slot_id * pooled_slot_stride..]
            [..slot_pooled_len(visible, head_dim)];
        let score_dst = &mut scores_out[col * max_pools_stride..][..visible];

        for (pool_idx, dst) in score_dst.iter_mut().enumerate() {
            let k_row = &slot_pooled[pool_idx * head_dim..(pool_idx + 1) * head_dim];
            let mut score = 0.0_f32;
            for h in 0..heads {
                let q_h = &q_col[h * head_dim..(h + 1) * head_dim];
                let mut lane_acc = [0.0_f32; IEEE_LANE32_LANES];
                for (lane, acc) in lane_acc.iter_mut().enumerate() {
                    let mut s = 0.0_f32;
                    let mut d = lane;
                    while d < head_dim {
                        s = ieee_fma(q_h[d], f16_to_f32(k_row[d]), s);
                        d += IEEE_LANE32_LANES;
                    }
                    *acc = s;
                }
                let qk = butterfly_reduce_add_32(lane_acc);
                let relu = if qk > 0.0_f32 { qk } else { 0.0_f32 };
                score = ieee_fma(relu, w_col[h], score);
            }
            *dst = ieee_add(score, 0.0_f32);
        }
    }
    Ok(())
}

#[inline]
const fn slot_pooled_len(visible: usize, head_dim: usize) -> usize {
    visible * head_dim
}

/// Maps a non-NaN, non-`-inf` IEEE binary32 score to a strictly order-preserving `u32` key where
/// `-0.0` and `+0.0` share the identical key `0x8000_0000`.
#[inline]
const fn score_to_order_key(bits: u32) -> u32 {
    let canon = if bits == 0x8000_0000 { 0u32 } else { bits };
    if (canon & 0x8000_0000) != 0 {
        !canon
    } else {
        canon ^ 0x8000_0000
    }
}

/// Deterministic top-`pool_budget` pool selection with lower-pool-index-wins tie-breaking,
/// ascending expansion to `4 * g + {0, 1, 2, 3}`, and open-pool tail carry
/// `(visible * 4)..=pos`, matching `fwe_glm_indexer_topk_select` bit-for-bit.
///
/// - Rejects any `NaN` visible pool score with [`IeeeMlaIndexerError::NanScore`] naming the lowest
///   pool index containing `NaN`.
/// - Excludes `-inf` scores (matching [`crate::glm5_indexer::IndexerSpec::select`]).
/// - Canonicalizes `-0.0` and `+0.0` as equal so the earlier pool index wins on ties.
/// - Sets `cut_tied_out[col] = 1` iff the budget cut fell between equal scores, else `0`.
#[allow(clippy::too_many_arguments)]
pub fn ieee_indexer_topk_select(
    scores: &[f32],
    slots: &[DsaColumnSlot],
    pool_budget: usize,
    max_pools_stride: usize,
    max_sel_stride: usize,
    selected_tokens_out: &mut [u32],
    selected_counts_out: &mut [u32],
    cut_tied_out: &mut [u32],
) -> Result<(), IeeeMlaIndexerError> {
    if slots.is_empty() || pool_budget == 0 {
        return Err(IeeeMlaIndexerError::InvalidSpec(
            "slots and pool_budget must be positive",
        ));
    }
    let min_sel_stride = pool_budget
        .checked_mul(KPOOL_SIZE)
        .and_then(|n| n.checked_add(KPOOL_SIZE - 1))
        .ok_or(IeeeMlaIndexerError::InvalidSpec("max_sel_stride overflows"))?;
    if max_sel_stride < min_sel_stride {
        return Err(IeeeMlaIndexerError::InvalidSpec(
            "max_sel_stride must be at least pool_budget * 4 + 3",
        ));
    }
    let s_expected = slots
        .len()
        .checked_mul(max_pools_stride)
        .ok_or(IeeeMlaIndexerError::InvalidSpec("scores len overflows"))?;
    let tok_expected =
        slots
            .len()
            .checked_mul(max_sel_stride)
            .ok_or(IeeeMlaIndexerError::InvalidSpec(
                "selected_tokens_out len overflows",
            ))?;
    check_len("scores", scores, s_expected)?;
    check_len("selected_tokens_out", selected_tokens_out, tok_expected)?;
    check_len("selected_counts_out", selected_counts_out, slots.len())?;
    check_len("cut_tied_out", cut_tied_out, slots.len())?;

    for &col_slot in slots {
        let visible = visible_kpools(col_slot.position);
        if visible > max_pools_stride {
            return Err(IeeeMlaIndexerError::PositionOutOfBounds {
                position: visible,
                capacity: max_pools_stride,
            });
        }
        if u32::try_from(col_slot.position).is_err() {
            return Err(IeeeMlaIndexerError::PositionOutOfBounds {
                position: col_slot.position,
                capacity: u32::MAX as usize,
            });
        }
    }

    for (col, &col_slot) in slots.iter().enumerate() {
        let visible = visible_kpools(col_slot.position);
        let col_scores = &scores[col * max_pools_stride..][..visible];
        let sel_dst = &mut selected_tokens_out[col * max_sel_stride..][..max_sel_stride];

        // Pass 0: NaN detection (lowest pool index wins) and eligible (`> -inf`) count.
        let mut eligible_count = 0usize;
        for (g, &s) in col_scores.iter().enumerate() {
            let u = s.to_bits();
            if (u & 0x7fff_ffff) > 0x7f80_0000 {
                return Err(IeeeMlaIndexerError::NanScore { col, pool: g });
            }
            if u != 0xff80_0000 {
                eligible_count += 1;
            }
        }

        let mut emitted_pools = 0usize;
        let mut cut_tied = 0u32;

        if eligible_count <= pool_budget {
            for (g, &s) in col_scores.iter().enumerate() {
                if s.to_bits() != 0xff80_0000 {
                    let base = emitted_pools * KPOOL_SIZE;
                    let tok0 = (g * KPOOL_SIZE) as u32;
                    for m in 0..KPOOL_SIZE {
                        sel_dst[base + m] = tok0 + m as u32;
                    }
                    emitted_pools += 1;
                }
            }
        } else {
            // Exact 8-pass 4-bit MSB-first radix selection over order-preserving u32 keys.
            let mut prefix = 0u32;
            let mut remaining = pool_budget;
            let mut last_bucket_count = 0usize;

            for pass in 0..8u32 {
                let shift = 28u32 - 4u32 * pass;
                let prefix_mask = if shift == 28u32 {
                    0u32
                } else {
                    !0u32 << (shift + 4u32)
                };
                let mut hist = [0usize; 16];
                for &s in col_scores {
                    let u = s.to_bits();
                    if u == 0xff80_0000 {
                        continue;
                    }
                    let key = score_to_order_key(u);
                    if (key & prefix_mask) == prefix {
                        let b = ((key >> shift) & 0x0f) as usize;
                        hist[b] += 1;
                    }
                }
                for b in (0..16usize).rev() {
                    let cnt = hist[b];
                    if remaining <= cnt {
                        prefix |= (b as u32) << shift;
                        last_bucket_count = cnt;
                        break;
                    }
                    remaining -= cnt;
                }
            }

            let thresh_key = prefix;
            let tie_quota = remaining;
            cut_tied = u32::from(last_bucket_count > tie_quota);

            // Ascending emission pass: guarantees strictly ascending token indices without sorting.
            let mut eq_taken = 0usize;
            for (g, &s) in col_scores.iter().enumerate() {
                let u = s.to_bits();
                if u == 0xff80_0000 {
                    continue;
                }
                let key = score_to_order_key(u);
                let take = if key > thresh_key {
                    true
                } else if key == thresh_key && eq_taken < tie_quota {
                    eq_taken += 1;
                    true
                } else {
                    false
                };
                if take {
                    let base = emitted_pools * KPOOL_SIZE;
                    let tok0 = (g * KPOOL_SIZE) as u32;
                    for m in 0..KPOOL_SIZE {
                        sel_dst[base + m] = tok0 + m as u32;
                    }
                    emitted_pools += 1;
                }
            }
        }

        // Append open-pool tail `(visible * 4)..=(col_slot.position)` (0..=3 tokens).
        let tail_start = visible * KPOOL_SIZE;
        let tail_len = (col_slot.position + 1) - tail_start;
        let tail_out_base = emitted_pools * KPOOL_SIZE;
        for t in 0..tail_len {
            sel_dst[tail_out_base + t] = (tail_start + t) as u32;
        }
        selected_counts_out[col] = (tail_out_base + tail_len) as u32;
        cut_tied_out[col] = cut_tied;
    }

    Ok(())
}

/// Absorbed NoPE MLA latent attention over ascending selected token lists under `IeeeLane32`,
/// matching `fwe_glm_mla_attend` bit-for-bit.
///
/// - `queries`: `[k_cols][n_heads][latent]` (absorbed through `k_b`)
/// - `latent_cache`: `[n_slots][slot_max_tokens][latent]` (F16 keys and values)
/// - `selected_tokens`: `[k_cols][max_sel_stride]` (ascending token indices)
/// - `selected_counts`: `[k_cols]` (`0..=max_sel_stride`)
/// - `out`: `[k_cols][n_heads][latent]` (attention output before `v_b` and `o_proj`)
#[allow(clippy::too_many_arguments)]
pub fn ieee_mla_attend(
    queries: &[f32],
    latent_cache: &[u16],
    slots: &[DsaColumnSlot],
    selected_tokens: &[u32],
    selected_counts: &[u32],
    n_heads: usize,
    latent: usize,
    slot_max_tokens: usize,
    max_sel_stride: usize,
    kq_scale: f32,
    out: &mut [f32],
) -> Result<(), IeeeMlaIndexerError> {
    check_lane32_width(latent, "latent must be a positive multiple of 32")?;
    if n_heads == 0 || slots.is_empty() || slot_max_tokens == 0 || max_sel_stride == 0 {
        return Err(IeeeMlaIndexerError::InvalidSpec(
            "n_heads, slots, slot_max_tokens, and max_sel_stride must be positive",
        ));
    }
    check_positive_finite(kq_scale, "kq_scale")?;

    let slot_stride = slot_max_tokens
        .checked_mul(latent)
        .ok_or(IeeeMlaIndexerError::InvalidSpec("slot stride overflows"))?;
    if latent_cache.is_empty() || !latent_cache.len().is_multiple_of(slot_stride) {
        return Err(IeeeMlaIndexerError::InvalidSpec(
            "latent_cache length is not a positive multiple of slot_max_tokens * latent",
        ));
    }
    let n_slots = latent_cache.len() / slot_stride;

    let q_col_len = n_heads
        .checked_mul(latent)
        .ok_or(IeeeMlaIndexerError::InvalidSpec(
            "n_heads * latent overflows",
        ))?;
    let q_expected = slots
        .len()
        .checked_mul(q_col_len)
        .ok_or(IeeeMlaIndexerError::InvalidSpec("queries len overflows"))?;
    let sel_expected =
        slots
            .len()
            .checked_mul(max_sel_stride)
            .ok_or(IeeeMlaIndexerError::InvalidSpec(
                "selected_tokens len overflows",
            ))?;

    check_len("queries", queries, q_expected)?;
    check_len("out", out, q_expected)?;
    check_len("selected_tokens", selected_tokens, sel_expected)?;
    check_len("selected_counts", selected_counts, slots.len())?;

    for (col, &col_slot) in slots.iter().enumerate() {
        if col_slot.slot_id >= n_slots {
            return Err(IeeeMlaIndexerError::InvalidSlot {
                slot_id: col_slot.slot_id,
                slots: n_slots,
            });
        }
        let n_sel = selected_counts[col] as usize;
        if n_sel > max_sel_stride {
            return Err(IeeeMlaIndexerError::PositionOutOfBounds {
                position: n_sel,
                capacity: max_sel_stride,
            });
        }
        let sel_slice = &selected_tokens[col * max_sel_stride..][..n_sel];
        for &tok_u32 in sel_slice {
            let tok = tok_u32 as usize;
            if tok >= slot_max_tokens {
                return Err(IeeeMlaIndexerError::PositionOutOfBounds {
                    position: tok,
                    capacity: slot_max_tokens,
                });
            }
        }
    }

    let neg_inf = f32::NEG_INFINITY;
    let mut acc = vec![0.0_f32; latent];

    for (col, &col_slot) in slots.iter().enumerate() {
        let query_pos = col_slot.position;
        let slot_base = col_slot.slot_id * slot_stride;
        let n_sel = selected_counts[col] as usize;
        let sel_slice = &selected_tokens[col * max_sel_stride..][..n_sel];

        for head in 0..n_heads {
            let q_off = col * q_col_len + head * latent;
            let q_h = &queries[q_off..q_off + latent];
            let out_h = &mut out[q_off..q_off + latent];

            acc.fill(0.0_f32);
            let mut running_max = neg_inf;
            let mut running_sum = 0.0_f32;

            for &tok_u32 in sel_slice {
                let tok = tok_u32 as usize;
                if tok > query_pos {
                    continue;
                }
                let kv_row = &latent_cache[slot_base + tok * latent..][..latent];

                // 32-lane strided dot product + butterfly reduction.
                let mut lane_dot = [0.0_f32; IEEE_LANE32_LANES];
                for (lane, l_acc) in lane_dot.iter_mut().enumerate() {
                    let mut s = 0.0_f32;
                    let mut d = lane;
                    while d < latent {
                        s = ieee_fma(q_h[d], f16_to_f32(kv_row[d]), s);
                        d += IEEE_LANE32_LANES;
                    }
                    *l_acc = s;
                }
                let dot = butterfly_reduce_add_32(lane_dot);
                let s = ieee_mul(dot, kq_scale);
                if s == neg_inf {
                    continue;
                }

                let (ms, vs) = if s > running_max {
                    let old_max = running_max;
                    running_max = s;
                    let ms = ieee_exp_f32(ieee_sub(old_max, running_max));
                    for a in acc.iter_mut() {
                        *a = ieee_mul(*a, ms);
                    }
                    (ms, 1.0_f32)
                } else {
                    (1.0_f32, ieee_exp_f32(ieee_sub(s, running_max)))
                };
                for (a, &kv_u16) in acc.iter_mut().zip(kv_row.iter()) {
                    *a = ieee_fma(f16_to_f32(kv_u16), vs, *a);
                }
                running_sum = ieee_fma(running_sum, ms, vs);
            }

            let inv_sum = if running_sum == 0.0_f32 {
                0.0_f32
            } else {
                ieee_rcp_f32(running_sum)
            };
            for (dst, &a) in out_h.iter_mut().zip(acc.iter()) {
                *dst = ieee_mul(a, inv_sum);
            }
        }
    }

    Ok(())
}

/// Snapshot of one conversation slot's `IeeeLane32` MLA + `k-pool` indexer cache at exact token
/// boundary `seq_len` (preserving all `seq_len % 4` open-pool rows).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IeeeDsaSlotSnapshot {
    seq_len: usize,
    latent_rows: Vec<u16>,
    open_rows: Vec<u16>,
    pooled_keys: Vec<u16>,
}

impl IeeeDsaSlotSnapshot {
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[must_use]
    pub const fn tail_count(&self) -> usize {
        self.seq_len % KPOOL_SIZE
    }

    #[must_use]
    pub const fn closed_pools(&self) -> usize {
        self.seq_len / KPOOL_SIZE
    }

    #[must_use]
    pub fn latent_rows(&self) -> &[u16] {
        &self.latent_rows
    }

    #[must_use]
    pub fn open_rows(&self) -> &[u16] {
        &self.open_rows
    }

    #[must_use]
    pub fn pooled_keys(&self) -> &[u16] {
        &self.pooled_keys
    }
}

/// Validated multi-slot `IeeeLane32` MLA + `k-pool` indexer cache matching the flat device
/// buffer layouts consumed by `glm_mla_indexer.cu`.
#[derive(Debug, Clone)]
pub struct IeeeDsaSlotCache {
    n_slots: usize,
    slot_max_tokens: usize,
    slot_max_pools: usize,
    latent: usize,
    idx_head_dim: usize,
    seq_lens: Vec<usize>,
    latent_cache: Vec<u16>,
    open_cache: Vec<u16>,
    pooled_cache: Vec<u16>,
}

impl IeeeDsaSlotCache {
    /// Allocates zeroed multi-slot flat caches for `n_slots` independent conversations up to
    /// `slot_max_tokens` tokens each.
    pub fn new(
        mla: &MlaSpec,
        indexer: &IndexerSpec,
        n_slots: usize,
        slot_max_tokens: usize,
    ) -> Result<Self, IeeeMlaIndexerError> {
        if n_slots == 0 || slot_max_tokens == 0 {
            return Err(IeeeMlaIndexerError::InvalidSpec(
                "n_slots and slot_max_tokens must be positive",
            ));
        }
        if indexer.pool() != KPOOL_SIZE {
            return Err(IeeeMlaIndexerError::InvalidSpec(
                "IeeeDsaSlotCache requires k-pool size 4",
            ));
        }
        check_lane32_width(mla.latent(), "MLA latent must be a positive multiple of 32")?;
        check_lane32_width(
            indexer.head_dim(),
            "indexer head_dim must be a positive multiple of 32",
        )?;

        let slot_max_pools = (slot_max_tokens / KPOOL_SIZE).max(1);
        let latent_len = n_slots
            .checked_mul(slot_max_tokens)
            .and_then(|n| n.checked_mul(mla.latent()))
            .ok_or(IeeeMlaIndexerError::InvalidSpec("latent cache overflows"))?;
        let open_len = n_slots
            .checked_mul(KPOOL_SIZE * INDEXER_OPEN_ROW_FACTOR)
            .and_then(|n| n.checked_mul(indexer.head_dim()))
            .ok_or(IeeeMlaIndexerError::InvalidSpec("open cache overflows"))?;
        let pooled_len = n_slots
            .checked_mul(slot_max_pools)
            .and_then(|n| n.checked_mul(indexer.head_dim()))
            .ok_or(IeeeMlaIndexerError::InvalidSpec("pooled cache overflows"))?;

        Ok(Self {
            n_slots,
            slot_max_tokens,
            slot_max_pools,
            latent: mla.latent(),
            idx_head_dim: indexer.head_dim(),
            seq_lens: vec![0usize; n_slots],
            latent_cache: vec![0u16; latent_len],
            open_cache: vec![0u16; open_len],
            pooled_cache: vec![0u16; pooled_len],
        })
    }

    #[must_use]
    pub const fn n_slots(&self) -> usize {
        self.n_slots
    }

    #[must_use]
    pub const fn slot_max_tokens(&self) -> usize {
        self.slot_max_tokens
    }

    #[must_use]
    pub const fn slot_max_pools(&self) -> usize {
        self.slot_max_pools
    }

    #[must_use]
    pub fn seq_len(&self, slot_id: usize) -> Option<usize> {
        self.seq_lens.get(slot_id).copied()
    }

    #[must_use]
    pub fn latent_cache(&self) -> &[u16] {
        &self.latent_cache
    }

    #[must_use]
    pub fn open_cache(&self) -> &[u16] {
        &self.open_cache
    }

    #[must_use]
    pub fn pooled_cache(&self) -> &[u16] {
        &self.pooled_cache
    }

    /// Appends one token per column across distinct `slot_ids` (`ColumnPlan` decode step),
    /// advancing each targeted slot's `seq_len` by `1`.
    pub fn append_columns(
        &mut self,
        slot_ids: &[usize],
        latent_in: &[f32],
        keys_in: &[f32],
        gates_in: &[f32],
        ape: &[f32],
    ) -> Result<Vec<DsaColumnSlot>, IeeeMlaIndexerError> {
        if slot_ids.is_empty() {
            return Err(IeeeMlaIndexerError::InvalidSpec(
                "slot_ids must be non-empty",
            ));
        }
        let mut cols = Vec::with_capacity(slot_ids.len());
        for (i, &slot_id) in slot_ids.iter().enumerate() {
            if slot_id >= self.n_slots {
                return Err(IeeeMlaIndexerError::InvalidSlot {
                    slot_id,
                    slots: self.n_slots,
                });
            }
            if slot_ids[..i].contains(&slot_id) {
                return Err(IeeeMlaIndexerError::DuplicateSlot { slot_id });
            }
            let pos = self.seq_lens[slot_id];
            if pos >= self.slot_max_tokens {
                return Err(IeeeMlaIndexerError::PositionOutOfBounds {
                    position: pos,
                    capacity: self.slot_max_tokens,
                });
            }
            cols.push(DsaColumnSlot::new(slot_id, pos));
        }

        ieee_mla_latent_append_f16(
            latent_in,
            &cols,
            self.latent,
            self.slot_max_tokens,
            &mut self.latent_cache,
        )?;
        ieee_indexer_cache_push_and_fold(
            keys_in,
            gates_in,
            ape,
            &cols,
            self.idx_head_dim,
            self.slot_max_pools,
            &mut self.open_cache,
            &mut self.pooled_cache,
        )?;
        for &col in &cols {
            self.seq_lens[col.slot_id] = col.position + 1;
        }
        Ok(cols)
    }

    /// Captures a bit-exact snapshot of `slot_id` at its current `seq_len` (preserving all
    /// `seq_len % 4` open-pool rows).
    pub fn snapshot_slot(
        &self,
        slot_id: usize,
    ) -> Result<IeeeDsaSlotSnapshot, IeeeMlaIndexerError> {
        if slot_id >= self.n_slots {
            return Err(IeeeMlaIndexerError::InvalidSlot {
                slot_id,
                slots: self.n_slots,
            });
        }
        let seq_len = self.seq_lens[slot_id];
        let tail = seq_len % KPOOL_SIZE;
        let pools = seq_len / KPOOL_SIZE;
        let latent_base = slot_id * self.slot_max_tokens * self.latent;
        let open_base = slot_id * KPOOL_SIZE * INDEXER_OPEN_ROW_FACTOR * self.idx_head_dim;
        let pooled_base = slot_id * self.slot_max_pools * self.idx_head_dim;
        Ok(IeeeDsaSlotSnapshot {
            seq_len,
            latent_rows: self.latent_cache[latent_base..latent_base + seq_len * self.latent]
                .to_vec(),
            open_rows: self.open_cache
                [open_base..open_base + tail * INDEXER_OPEN_ROW_FACTOR * self.idx_head_dim]
                .to_vec(),
            pooled_keys: self.pooled_cache[pooled_base..pooled_base + pools * self.idx_head_dim]
                .to_vec(),
        })
    }

    /// Resets `slot_id` back to sequence length `0`, zeroing its open-pool rows and sequence cursor.
    pub fn reset_slot(&mut self, slot_id: usize) -> Result<(), IeeeMlaIndexerError> {
        let empty = IeeeDsaSlotSnapshot {
            seq_len: 0,
            latent_rows: Vec::new(),
            open_rows: Vec::new(),
            pooled_keys: Vec::new(),
        };
        self.restore_slot(slot_id, &empty)
    }

    /// Restores `slot_id` from a snapshot captured at any `N mod 4` phase.
    pub fn restore_slot(
        &mut self,
        slot_id: usize,
        snap: &IeeeDsaSlotSnapshot,
    ) -> Result<(), IeeeMlaIndexerError> {
        if slot_id >= self.n_slots {
            return Err(IeeeMlaIndexerError::InvalidSlot {
                slot_id,
                slots: self.n_slots,
            });
        }
        if snap.seq_len > self.slot_max_tokens {
            return Err(IeeeMlaIndexerError::PositionOutOfBounds {
                position: snap.seq_len,
                capacity: self.slot_max_tokens,
            });
        }
        let expected_latent = snap.seq_len * self.latent;
        let expected_open = snap.tail_count() * INDEXER_OPEN_ROW_FACTOR * self.idx_head_dim;
        let expected_pooled = snap.closed_pools() * self.idx_head_dim;
        check_len("snapshot.latent_rows", &snap.latent_rows, expected_latent)?;
        check_len("snapshot.open_rows", &snap.open_rows, expected_open)?;
        check_len("snapshot.pooled_keys", &snap.pooled_keys, expected_pooled)?;

        let latent_base = slot_id * self.slot_max_tokens * self.latent;
        let open_stride = KPOOL_SIZE * INDEXER_OPEN_ROW_FACTOR * self.idx_head_dim;
        let open_base = slot_id * open_stride;
        let pooled_stride = self.slot_max_pools * self.idx_head_dim;
        let pooled_base = slot_id * pooled_stride;

        self.latent_cache[latent_base..latent_base + expected_latent]
            .copy_from_slice(&snap.latent_rows);
        self.open_cache[open_base..open_base + open_stride].fill(0);
        self.open_cache[open_base..open_base + expected_open].copy_from_slice(&snap.open_rows);
        self.pooled_cache[pooled_base..pooled_base + expected_pooled]
            .copy_from_slice(&snap.pooled_keys);
        self.seq_lens[slot_id] = snap.seq_len;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use core::num::NonZeroUsize;

    use super::*;
    use crate::ggml_dot::{DotMatrix, DotWeight};
    use crate::glm5_indexer::{IndexerWeights, KpoolIndexerCache};
    use crate::splitmix64::SplitMix64;

    fn det_f32(rng: &mut SplitMix64, scale: f32) -> f32 {
        let u = (rng.next_u64() >> 40) as f32 * (1.0 / 16_777_216.0);
        (2.0 * u - 1.0) * scale
    }

    #[test]
    fn rms_norm_and_k_norm_match_f64_reference_closely() -> Result<(), IeeeMlaIndexerError> {
        let mut rng = SplitMix64::new(0x1122_3344_5566_7788);
        let dim = 128usize;
        let k_cols = 4usize;
        let input: Vec<f32> = (0..k_cols * dim).map(|_| det_f32(&mut rng, 1.5)).collect();
        let weight: Vec<f32> = (0..dim).map(|_| 0.75 + det_f32(&mut rng, 0.25)).collect();
        let bias: Vec<f32> = (0..dim).map(|_| det_f32(&mut rng, 0.1)).collect();
        let eps = 1e-5_f32;

        let mut rms_out = vec![0.0_f32; k_cols * dim];
        ieee_mla_rms_norm_mul(&input, &weight, dim, k_cols, eps, &mut rms_out)?;

        let mut ln_out = vec![0.0_f32; k_cols * dim];
        ieee_indexer_k_norm(&input, &weight, &bias, dim, k_cols, 1e-6_f32, &mut ln_out)?;

        for col in 0..k_cols {
            let x = &input[col * dim..(col + 1) * dim];
            let mean_sq = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / dim as f64;
            let inv_rms = 1.0 / (mean_sq + f64::from(eps)).sqrt();
            for d in 0..dim {
                let want = (f64::from(x[d]) * inv_rms * f64::from(weight[d])) as f32;
                assert!(
                    (rms_out[col * dim + d] - want).abs() < 1e-5,
                    "rms mismatch col={col} d={d}"
                );
            }

            let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / dim as f64;
            let var = x
                .iter()
                .map(|&v| {
                    let df = f64::from(v) - mean;
                    df * df
                })
                .sum::<f64>()
                / dim as f64;
            let inv_std = 1.0 / (var + 1e-6_f64).sqrt();
            for d in 0..dim {
                let want = ((f64::from(x[d]) - mean) * inv_std * f64::from(weight[d])
                    + f64::from(bias[d])) as f32;
                assert!(
                    (ln_out[col * dim + d] - want).abs() < 1e-5,
                    "ln mismatch col={col} d={d}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn topk_select_enforces_lower_index_wins_neg_zero_neg_inf_nan_and_boundaries()
    -> Result<(), IeeeMlaIndexerError> {
        let pool_budget = 2usize;
        let max_pools = 8usize;
        let max_sel = pool_budget * KPOOL_SIZE + (KPOOL_SIZE - 1);
        let mut sel = vec![0u32; max_sel];
        let mut counts = [0u32; 1];
        let mut cut_tied = [0u32; 1];

        // 17 tokens -> 4 closed pools + 1 open-pool tail token (16).
        // Tie between pools 0 and 2 at score 2.0 on the budget cut -> pool 0 wins, cut_tied = 1.
        let mut scores = vec![0.0_f32; max_pools];
        scores[0] = 2.0;
        scores[1] = 3.0;
        scores[2] = 2.0;
        scores[3] = 1.0;
        ieee_indexer_topk_select(
            &scores,
            &[DsaColumnSlot::new(0, 16)],
            pool_budget,
            max_pools,
            max_sel,
            &mut sel,
            &mut counts,
            &mut cut_tied,
        )?;
        assert_eq!(counts[0], 9);
        assert_eq!(cut_tied[0], 1);
        assert_eq!(&sel[..9], &[0, 1, 2, 3, 4, 5, 6, 7, 16]);

        // Equal -0.0 and +0.0 on the cut -> earlier pool 0 wins and cut_tied = 1.
        scores[0] = -0.0;
        scores[1] = 0.0;
        scores[2] = 1.0;
        ieee_indexer_topk_select(
            &scores,
            &[DsaColumnSlot::new(0, 11)],
            pool_budget,
            max_pools,
            max_sel,
            &mut sel,
            &mut counts,
            &mut cut_tied,
        )?;
        assert_eq!(counts[0], 8);
        assert_eq!(cut_tied[0], 1);
        assert_eq!(&sel[..8], &[0, 1, 2, 3, 8, 9, 10, 11]);

        // -inf is excluded; 12 tokens -> tail is empty; only pool 2 selected.
        scores[0] = f32::NEG_INFINITY;
        scores[1] = f32::NEG_INFINITY;
        scores[2] = 1.0;
        ieee_indexer_topk_select(
            &scores,
            &[DsaColumnSlot::new(0, 11)],
            pool_budget,
            max_pools,
            max_sel,
            &mut sel,
            &mut counts,
            &mut cut_tied,
        )?;
        assert_eq!(counts[0], 4);
        assert_eq!(cut_tied[0], 0);
        assert_eq!(&sel[..4], &[8, 9, 10, 11]);

        // NaN score rejected with exact lowest pool index.
        scores[0] = 0.0;
        scores[1] = f32::NAN;
        scores[2] = f32::NAN;
        assert_eq!(
            ieee_indexer_topk_select(
                &scores,
                &[DsaColumnSlot::new(0, 11)],
                pool_budget,
                max_pools,
                max_sel,
                &mut sel,
                &mut counts,
                &mut cut_tied,
            ),
            Err(IeeeMlaIndexerError::NanScore { col: 0, pool: 1 })
        );
        Ok(())
    }

    #[test]
    fn matches_glm5_indexer_and_mla_numerically_across_tiny_and_sparse_lengths()
    -> Result<(), Box<dyn std::error::Error>> {
        let mla_spec = MlaSpec::new(2, 64, 64, 64, 64, 1e-5)?;
        let idx_spec = IndexerSpec::new(16, 32, 4, 32, 1e-6)?;
        let max_tokens = 135usize; // > 4 * top_k (128) + 3
        let mut ieee_cache = IeeeDsaSlotCache::new(&mla_spec, &idx_spec, 1, max_tokens)?;
        let mut cpu_idx_cache = KpoolIndexerCache::new(&idx_spec)?;
        let mut cpu_latent_cache = vec![0u16; max_tokens * mla_spec.latent()];

        let mut rng = SplitMix64::new(0xdead_beef_cafe_1234);
        let ape: Vec<f32> = (0..KPOOL_SIZE * idx_spec.head_dim())
            .map(|_| det_f32(&mut rng, 0.5))
            .collect();
        let dummy = DotMatrix::new(DotWeight::Q8_0, &[]);
        let idx_w = IndexerWeights {
            q_b: dummy,
            k: dummy,
            k_norm: &[],
            k_norm_bias: &[],
            gate: dummy,
            proj: &[],
            ape: &ape,
        };
        let mut pooled_tmp = vec![0.0_f32; idx_spec.head_dim()];

        for t in 0..max_tokens {
            let latent_row: Vec<f32> = (0..mla_spec.latent())
                .map(|_| det_f32(&mut rng, 0.75))
                .collect();
            let key_row: Vec<f32> = (0..idx_spec.head_dim())
                .map(|_| det_f32(&mut rng, 0.75))
                .collect();
            let gate_row: Vec<f32> = (0..idx_spec.head_dim())
                .map(|_| det_f32(&mut rng, 0.75))
                .collect();

            ieee_cache.append_columns(&[0], &latent_row, &key_row, &gate_row, &ape)?;
            crate::glm5_mla::latent_to_cache(
                &latent_row,
                &mut cpu_latent_cache[t * mla_spec.latent()..(t + 1) * mla_spec.latent()],
            )?;
            cpu_idx_cache.push(&idx_spec, &idx_w, &key_row, &gate_row, &mut pooled_tmp)?;
        }

        // Check every boundary length: 1, 3, 4, 5, 31, 32, 33, 128, 129, 130, 131.
        let max_pools_stride = ieee_cache.slot_max_pools();
        let max_sel_stride = idx_spec.top_k() + (KPOOL_SIZE - 1);
        let mut scores_buf = vec![0.0_f32; max_pools_stride];
        let mut sel_tokens = vec![0u32; max_sel_stride];
        let mut sel_counts = [0u32; 1];
        let mut cut_tied = [0u32; 1];
        let mut ieee_out = vec![0.0_f32; mla_spec.heads() * mla_spec.latent()];
        let mut cpu_out = vec![0.0_f32; mla_spec.heads() * mla_spec.latent()];

        for &n_tokens in &[1usize, 3, 4, 5, 31, 32, 33, 128, 129, 130, 131] {
            let pos = n_tokens - 1;
            let visible = visible_kpools(pos);
            let idx_q: Vec<f32> = (0..idx_spec.heads() * idx_spec.head_dim())
                .map(|_| det_f32(&mut rng, 0.5))
                .collect();
            let idx_weights: Vec<f32> = (0..idx_spec.heads())
                .map(|_| det_f32(&mut rng, 0.25) * ieee_indexer_weight_scale(&idx_spec))
                .collect();
            let mla_q: Vec<f32> = (0..mla_spec.heads() * mla_spec.latent())
                .map(|_| det_f32(&mut rng, 0.5))
                .collect();

            let col = [DsaColumnSlot::new(0, pos)];
            ieee_indexer_score_pools(
                &idx_q,
                &idx_weights,
                ieee_cache.pooled_cache(),
                &col,
                idx_spec.heads(),
                idx_spec.head_dim(),
                ieee_cache.slot_max_pools(),
                max_pools_stride,
                &mut scores_buf,
            )?;
            ieee_indexer_topk_select(
                &scores_buf,
                &col,
                idx_spec.pool_budget(),
                max_pools_stride,
                max_sel_stride,
                &mut sel_tokens,
                &mut sel_counts,
                &mut cut_tied,
            )?;
            assert_eq!(cut_tied[0], 0);
            ieee_mla_attend(
                &mla_q,
                ieee_cache.latent_cache(),
                &col,
                &sel_tokens,
                &sel_counts,
                mla_spec.heads(),
                mla_spec.latent(),
                ieee_cache.slot_max_tokens(),
                max_sel_stride,
                ieee_mla_kq_scale(&mla_spec),
                &mut ieee_out,
            )?;

            // Compare against `glm5_indexer.rs` + `glm5_mla.rs` on the same prefix.
            let mut cpu_scores = vec![0.0_f32; visible];
            idx_spec.scores(&cpu_idx_cache, pos, &idx_q, &idx_weights, &mut cpu_scores)?;
            for g in 0..visible {
                assert!(
                    (scores_buf[g] - cpu_scores[g]).abs() < 1e-3,
                    "n_tokens={n_tokens} pool={g}: ieee={} cpu={}",
                    scores_buf[g],
                    cpu_scores[g]
                );
            }
            let cpu_sel = idx_spec.select(&cpu_idx_cache, pos, &cpu_scores)?;
            let cpu_positions: Vec<u32> = cpu_sel.positions().map(|p| p as u32).collect();
            assert_eq!(
                &sel_tokens[..sel_counts[0] as usize],
                cpu_positions.as_slice(),
                "selected tokens drifted at n_tokens={n_tokens}"
            );

            let mut attends = vec![false; n_tokens];
            cpu_sel.mark(&mut attends)?;
            mla_spec.attend(
                &mla_q,
                &cpu_latent_cache[..n_tokens * mla_spec.latent()],
                &attends,
                NonZeroUsize::MIN,
                &mut cpu_out,
            )?;
            for (i, (&a, &b)) in ieee_out.iter().zip(cpu_out.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "MLA attn mismatch n_tokens={n_tokens} idx={i}: ieee={a} cpu={b}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn multi_slot_batch_invariance_and_mod4_checkpoint_restore() -> Result<(), IeeeMlaIndexerError>
    {
        let mla_spec = MlaSpec::new(2, 64, 64, 64, 64, 1e-5)
            .map_err(|_| IeeeMlaIndexerError::InvalidSpec("mla"))?;
        let idx_spec = IndexerSpec::new(16, 32, 4, 32, 1e-6)
            .map_err(|_| IeeeMlaIndexerError::InvalidSpec("idx"))?;
        let n_slots = 4usize;
        let max_tokens = 140usize;
        let mut cache = IeeeDsaSlotCache::new(&mla_spec, &idx_spec, n_slots, max_tokens)?;
        let mut rng = SplitMix64::new(0x55aa_1234_9988_7766);
        let ape: Vec<f32> = (0..KPOOL_SIZE * idx_spec.head_dim())
            .map(|_| det_f32(&mut rng, 0.5))
            .collect();

        // Populate 4 independent slots to mixed lengths covering all N mod 4 phases:
        // [1, 4, 33, 131] (lengths 1%4=1, 4%4=0, 33%4=1, 131%4=3).
        let target_lens = [1usize, 4, 33, 131];
        let mut snaps = Vec::new();
        for (slot, &len) in target_lens.iter().enumerate() {
            for _ in 0..len {
                let lat: Vec<f32> = (0..mla_spec.latent())
                    .map(|_| det_f32(&mut rng, 0.75))
                    .collect();
                let key: Vec<f32> = (0..idx_spec.head_dim())
                    .map(|_| det_f32(&mut rng, 0.75))
                    .collect();
                let gate: Vec<f32> = (0..idx_spec.head_dim())
                    .map(|_| det_f32(&mut rng, 0.75))
                    .collect();
                cache.append_columns(&[slot], &lat, &key, &gate, &ape)?;
            }
            snaps.push(cache.snapshot_slot(slot)?);
        }

        // Advance slot 2 past its snapshot and restore: must recover exact bits.
        let extra_lat = vec![0.25_f32; mla_spec.latent()];
        let extra_key = vec![-0.5_f32; idx_spec.head_dim()];
        let extra_gate = vec![0.125_f32; idx_spec.head_dim()];
        for _ in 0..5 {
            cache.append_columns(&[2], &extra_lat, &extra_key, &extra_gate, &ape)?;
        }
        cache.restore_slot(2, &snaps[2])?;
        assert_eq!(cache.snapshot_slot(2)?, snaps[2]);

        // Compare solo (k=1) vs batched (k=4) across the 4 mixed-length slots.
        let batch_slots: Vec<DsaColumnSlot> = target_lens
            .iter()
            .enumerate()
            .map(|(s, &len)| DsaColumnSlot::new(s, len - 1))
            .collect();
        let max_pools = cache.slot_max_pools();
        let max_sel = idx_spec.top_k() + (KPOOL_SIZE - 1);
        let q_idx_dim = idx_spec.heads() * idx_spec.head_dim();
        let q_mla_dim = mla_spec.heads() * mla_spec.latent();

        let idx_q: Vec<f32> = (0..n_slots * q_idx_dim)
            .map(|_| det_f32(&mut rng, 0.5))
            .collect();
        let idx_w: Vec<f32> = (0..n_slots * idx_spec.heads())
            .map(|_| det_f32(&mut rng, 0.25))
            .collect();
        let mla_q: Vec<f32> = (0..n_slots * q_mla_dim)
            .map(|_| det_f32(&mut rng, 0.5))
            .collect();

        let mut bat_scores = vec![0.0_f32; n_slots * max_pools];
        let mut bat_sel = vec![0u32; n_slots * max_sel];
        let mut bat_counts = vec![0u32; n_slots];
        let mut bat_ties = vec![0u32; n_slots];
        let mut bat_out = vec![0.0_f32; n_slots * q_mla_dim];

        ieee_indexer_score_pools(
            &idx_q,
            &idx_w,
            cache.pooled_cache(),
            &batch_slots,
            idx_spec.heads(),
            idx_spec.head_dim(),
            cache.slot_max_pools(),
            max_pools,
            &mut bat_scores,
        )?;
        ieee_indexer_topk_select(
            &bat_scores,
            &batch_slots,
            idx_spec.pool_budget(),
            max_pools,
            max_sel,
            &mut bat_sel,
            &mut bat_counts,
            &mut bat_ties,
        )?;
        ieee_mla_attend(
            &mla_q,
            cache.latent_cache(),
            &batch_slots,
            &bat_sel,
            &bat_counts,
            mla_spec.heads(),
            mla_spec.latent(),
            cache.slot_max_tokens(),
            max_sel,
            ieee_mla_kq_scale(&mla_spec),
            &mut bat_out,
        )?;

        for col in 0..n_slots {
            let mut solo_scores = vec![0.0_f32; max_pools];
            let mut solo_sel = vec![0u32; max_sel];
            let mut solo_counts = [0u32; 1];
            let mut solo_ties = [0u32; 1];
            let mut solo_out = vec![0.0_f32; q_mla_dim];
            let one = [batch_slots[col]];
            ieee_indexer_score_pools(
                &idx_q[col * q_idx_dim..(col + 1) * q_idx_dim],
                &idx_w[col * idx_spec.heads()..(col + 1) * idx_spec.heads()],
                cache.pooled_cache(),
                &one,
                idx_spec.heads(),
                idx_spec.head_dim(),
                cache.slot_max_pools(),
                max_pools,
                &mut solo_scores,
            )?;
            ieee_indexer_topk_select(
                &solo_scores,
                &one,
                idx_spec.pool_budget(),
                max_pools,
                max_sel,
                &mut solo_sel,
                &mut solo_counts,
                &mut solo_ties,
            )?;
            ieee_mla_attend(
                &mla_q[col * q_mla_dim..(col + 1) * q_mla_dim],
                cache.latent_cache(),
                &one,
                &solo_sel,
                &solo_counts,
                mla_spec.heads(),
                mla_spec.latent(),
                cache.slot_max_tokens(),
                max_sel,
                ieee_mla_kq_scale(&mla_spec),
                &mut solo_out,
            )?;

            assert_eq!(bat_counts[col], solo_counts[0]);
            assert_eq!(bat_ties[col], solo_ties[0]);
            let cnt = solo_counts[0] as usize;
            assert_eq!(
                &bat_sel[col * max_sel..col * max_sel + cnt],
                &solo_sel[..cnt]
            );
            let bat_bits: Vec<u32> = bat_out[col * q_mla_dim..(col + 1) * q_mla_dim]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let solo_bits: Vec<u32> = solo_out.iter().map(|v| v.to_bits()).collect();
            assert_eq!(bat_bits, solo_bits, "batch invariance failed at col={col}");
        }
        Ok(())
    }

    #[test]
    fn indexer_push_and_fold_rejects_positions_past_slot_max_pools()
    -> Result<(), IeeeMlaIndexerError> {
        let head_dim = 32usize;
        let slot_max_pools = 2usize; // closed pools 0..2 (tokens 0..8), plus open tail 8, 9, 10
        let keys = vec![0.25_f32; head_dim];
        let gates = vec![0.5_f32; head_dim];
        let ape = vec![0.0_f32; KPOOL_SIZE * head_dim];
        let mut open = vec![0u16; KPOOL_SIZE * INDEXER_OPEN_ROW_FACTOR * head_dim];
        let mut pooled = vec![0u16; slot_max_pools * head_dim];

        // Last valid open-pool tail position (`4 * slot_max_pools + 2 = 10`) succeeds.
        ieee_indexer_cache_push_and_fold(
            &keys,
            &gates,
            &ape,
            &[DsaColumnSlot::new(0, 4 * slot_max_pools + 2)],
            head_dim,
            slot_max_pools,
            &mut open,
            &mut pooled,
        )?;
        // Closing position past capacity (`4 * slot_max_pools + 3 = 11`) is rejected.
        assert_eq!(
            ieee_indexer_cache_push_and_fold(
                &keys,
                &gates,
                &ape,
                &[DsaColumnSlot::new(0, 4 * slot_max_pools + 3)],
                head_dim,
                slot_max_pools,
                &mut open,
                &mut pooled,
            ),
            Err(IeeeMlaIndexerError::PositionOutOfBounds {
                position: slot_max_pools,
                capacity: slot_max_pools,
            })
        );
        // Non-closing position past capacity (`4 * slot_max_pools + 4 = 12`) is also rejected.
        assert_eq!(
            ieee_indexer_cache_push_and_fold(
                &keys,
                &gates,
                &ape,
                &[DsaColumnSlot::new(0, 4 * slot_max_pools + 4)],
                head_dim,
                slot_max_pools,
                &mut open,
                &mut pooled,
            ),
            Err(IeeeMlaIndexerError::PositionOutOfBounds {
                position: slot_max_pools + 1,
                capacity: slot_max_pools,
            })
        );
        Ok(())
    }
}
