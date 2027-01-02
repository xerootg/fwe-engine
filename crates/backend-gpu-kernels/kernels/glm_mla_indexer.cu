// GLM-5.3-Flash NoPE MLA absorbed latent attention and `k = 4` `k-pool` Lightning Indexer
// kernels in the `IeeeLane32` (`ieee-lane32@v1`) reference order.
//
// Zero external headers: every kernel relies strictly on the portable 32-lane `FWE_*` / `fwe_*`
// vendor prelude (`prelude_cuda.cuh` / `prelude_hip.cuh`) and matches `fwe_core::ieee_mla_indexer`
// bit-for-bit across CPU, NVIDIA CUDA, and AMD HIP wave32.
//
// Entry points:
//   1.  `fwe_glm_mla_rms_norm_mul`                 — RMSNorm + weight multiply (`q_a_norm`, `kv_a_norm`)
//   2.  `fwe_glm_indexer_k_norm`                   — LayerNorm + weight + bias (`indexer.k_norm`)
//   3.  `fwe_glm_mla_latent_append_f16`            — Multi-slot F16 compressed latent cache append
//   4.  `fwe_glm_indexer_cache_push_and_fold`      — Multi-slot open-pool F16 append + `k = 4` APE fold
//   5.  `fwe_glm_indexer_score_pools`              — 32-lane ReLU-weighted head scoring over pooled keys
//   6.  `fwe_glm_indexer_topk_select`              — Exact 4-bit radix top-M + lower-index-wins + tail
//   7.  `fwe_glm_mla_attend`                       — Absorbed NoPE MLA online-softmax attention
//   8.  `fwe_glm_indexer_topk_select_accum`        — Zero-sync top-M select accumulating sticky errors/ties
//   9.  `fwe_glm_dsa_norms_q8_1`                   — Fused q_a norm+Q8_1, kv_a norm+cache, indexer k_norm
//   10. `fwe_glm_indexer_cache_push_and_fold_seq`  — Single-launch sequence open-pool push + APE fold
//   11. `fwe_glm_indexer_score_pools_x4`           — 4-pool/warp ReLU-weighted head scoring
//   12. `fwe_glm_mla_scores_f32`                   — Stage 1 parallel 8x8 LDS MLA score matrix
//   13. `fwe_glm_mla_combine_q8_1`                 — Stage 2 token-batched MLA combine + Q8_1 (decode)
//   14. `fwe_glm_mla_attend_cta_q8_1`              — 8-head LDS-shared MLA attend + Q8_1 (wide launches)

// Sticky per-column DSA status raised by `fwe_glm_mla_scores_f32` when a column selects more
// tokens than the launch covers (`max_sel_active`). Distinct from the indexer's non-finite codes.
#define GLM_MLA_SEL_OVERFLOW_STATUS 0xfffffffeu
// Selected tokens fetched per batch by `fwe_glm_mla_combine_q8_1`.
#define GLM_MLA_COMBINE_BATCH 16u

__device__ __forceinline__ u32 glm_visible_kpools(u32 pos) {
    return (pos >> 2) + (((pos & 3u) == 3u) ? 1u : 0u);
}

__device__ __forceinline__ u32 glm_score_to_order_key(u32 bits) {
    const u32 canon = (bits == 0x80000000u) ? 0u : bits;
    return ((canon & 0x80000000u) != 0u) ? ~canon : (canon ^ 0x80000000u);
}

__device__ __forceinline__ u32 glm_warp_reduce_sum_u32(u32 val) {
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 16);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 8);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 4);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 2);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 1);
    return val;
}

__device__ __forceinline__ u32 glm_warp_reduce_min_u32(u32 val) {
    u32 other = fwe_shfl_xor_sync(FWE_FULL_MASK, val, 16);
    if (other < val) val = other;
    other = fwe_shfl_xor_sync(FWE_FULL_MASK, val, 8);
    if (other < val) val = other;
    other = fwe_shfl_xor_sync(FWE_FULL_MASK, val, 4);
    if (other < val) val = other;
    other = fwe_shfl_xor_sync(FWE_FULL_MASK, val, 2);
    if (other < val) val = other;
    other = fwe_shfl_xor_sync(FWE_FULL_MASK, val, 1);
    if (other < val) val = other;
    return val;
}

// ---------- 1. MLA RMSNorm + weight multiply (`q_a_norm`, `kv_a_norm`) ----------
// Launch: grid = (k_cols, 1, 1), block = (32, 1, 1). `dim` is a positive multiple of 32.
extern "C" __global__ void fwe_glm_mla_rms_norm_mul(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    u32 dim,
    u32 k_cols,
    float eps
) {
    const u32 col = blockIdx.x;
    const u32 lane = threadIdx.x;
    if (col >= k_cols || lane >= FWE_WARP) return;

    const float* src = input + (u64)col * (u64)dim;
    float* dst = output + (u64)col * (u64)dim;

    float lane_sq = 0.0f;
    for (u32 d = lane; d < dim; d += FWE_WARP) {
        const float x = fwe_ldg(src + d);
        lane_sq = fwe_fma_f32(x, x, lane_sq);
    }
    const float sum_sq = fwe_warp_reduce_sum_xor_f32(lane_sq);
    const float inv_dim = fwe_ieee_rcp_f32((float)dim);
    const float mean_sq = fwe_ieee_mul_f32(sum_sq, inv_dim);
    const float inv_rms = fwe_ieee_rsqrt_f32(fwe_ieee_add_f32(mean_sq, eps));

    for (u32 d = lane; d < dim; d += FWE_WARP) {
        const float normed = fwe_ieee_mul_f32(fwe_ldg(src + d), inv_rms);
        dst[d] = fwe_ieee_mul_f32(normed, fwe_ldg(weight + d));
    }
}

// ---------- 2. Indexer key LayerNorm + affine (`indexer.k_norm`) ----------
// Launch: grid = (k_cols, 1, 1), block = (32, 1, 1). `head_dim` is a positive multiple of 32.
extern "C" __global__ void fwe_glm_indexer_k_norm(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    u32 head_dim,
    u32 k_cols,
    float eps
) {
    const u32 col = blockIdx.x;
    const u32 lane = threadIdx.x;
    if (col >= k_cols || lane >= FWE_WARP) return;

    const float* src = input + (u64)col * (u64)head_dim;
    float* dst = output + (u64)col * (u64)head_dim;
    const float inv_dim = fwe_ieee_rcp_f32((float)head_dim);

    float lane_sum = 0.0f;
    for (u32 d = lane; d < head_dim; d += FWE_WARP) {
        lane_sum = fwe_ieee_add_f32(lane_sum, fwe_ldg(src + d));
    }
    const float mean = fwe_ieee_mul_f32(fwe_warp_reduce_sum_xor_f32(lane_sum), inv_dim);

    float lane_var = 0.0f;
    for (u32 d = lane; d < head_dim; d += FWE_WARP) {
        const float diff = fwe_ieee_sub_f32(fwe_ldg(src + d), mean);
        lane_var = fwe_fma_f32(diff, diff, lane_var);
    }
    const float var = fwe_ieee_mul_f32(fwe_warp_reduce_sum_xor_f32(lane_var), inv_dim);
    const float inv_std = fwe_ieee_rsqrt_f32(fwe_ieee_add_f32(var, eps));

    for (u32 d = lane; d < head_dim; d += FWE_WARP) {
        const float normed = fwe_ieee_mul_f32(fwe_ieee_sub_f32(fwe_ldg(src + d), mean), inv_std);
        const float scaled = fwe_ieee_mul_f32(normed, fwe_ldg(weight + d));
        dst[d] = fwe_ieee_add_f32(scaled, fwe_ldg(bias + d));
    }
}

// ---------- 3. Multi-slot MLA F16 latent cache append ----------
// Launch: grid = ((latent + 31) / 32, k_cols, 1), block = (32, 1, 1).
extern "C" __global__ void fwe_glm_mla_latent_append_f16(
    const float* __restrict__ latent_in,
    const u32* __restrict__ slot_ids,
    const u32* __restrict__ positions,
    u16* __restrict__ latent_cache,
    u32 latent,
    u32 slot_max_tokens,
    u32 k_cols
) {
    const u32 col = blockIdx.y;
    const u32 d = blockIdx.x * FWE_WARP + threadIdx.x;
    if (col >= k_cols || d >= latent) return;

    const u32 slot = slot_ids[col];
    const u32 pos = positions[col];
    const float val = fwe_ldg(latent_in + (u64)col * (u64)latent + (u64)d);
    const u64 dst_idx = ((u64)slot * (u64)slot_max_tokens + (u64)pos) * (u64)latent + (u64)d;
    latent_cache[dst_idx] = fwe_f32_to_f16(val);
}

// ---------- 4. Multi-slot k-pool indexer cache push & k = 4 APE softmax fold ----------
// Launch: grid = ((head_dim + 31) / 32, k_cols, 1), block = (32, 1, 1).
// Columns within one launch must target pairwise-distinct `slot_ids`.
extern "C" __global__ void fwe_glm_indexer_cache_push_and_fold(
    const float* __restrict__ keys_in,
    const float* __restrict__ gates_in,
    const float* __restrict__ ape,
    const u32* __restrict__ slot_ids,
    const u32* __restrict__ positions,
    u16* __restrict__ open_cache,
    u16* __restrict__ pooled_cache,
    u32 head_dim,
    u32 slot_max_pools,
    u32 k_cols
) {
    const u32 col = blockIdx.y;
    const u32 c = blockIdx.x * FWE_WARP + threadIdx.x;
    if (col >= k_cols || c >= head_dim) return;

    const u32 slot = slot_ids[col];
    const u32 pos = positions[col];
    const u32 member = pos & 3u;

    const u64 col_off = (u64)col * (u64)head_dim + (u64)c;
    const u16 k_f16 = fwe_f32_to_f16(fwe_ldg(keys_in + col_off));
    const u16 g_f16 = fwe_f32_to_f16(fwe_ldg(gates_in + col_off));

    const u64 row_stride = 2ull * (u64)head_dim;
    const u64 slot_open_base = (u64)slot * 4ull * row_stride;
    const u64 member_base = slot_open_base + (u64)member * row_stride;
    open_cache[member_base + (u64)c] = k_f16;
    open_cache[member_base + (u64)head_dim + (u64)c] = g_f16;

    if (member != 3u) return;

    float l[4];
    #pragma unroll
    for (u32 m = 0u; m < 4u; ++m) {
        const u16 gm_u16 = (m == 3u)
            ? g_f16
            : open_cache[slot_open_base + (u64)m * row_stride + (u64)head_dim + (u64)c];
        const float ape_v = fwe_ldg(ape + (u64)m * (u64)head_dim + (u64)c);
        l[m] = fwe_ieee_add_f32(fwe_f16_to_f32(gm_u16), ape_v);
    }

    const float max_l = fwe_ieee_max_f32(
        fwe_ieee_max_f32(l[0], l[1]),
        fwe_ieee_max_f32(l[2], l[3])
    );

    float e[4];
    #pragma unroll
    for (u32 m = 0u; m < 4u; ++m) {
        e[m] = fwe_ieee_exp_f32(fwe_ieee_sub_f32(l[m], max_l));
    }
    const float sum_e = fwe_ieee_add_f32(
        fwe_ieee_add_f32(fwe_ieee_add_f32(e[0], e[1]), e[2]),
        e[3]
    );
    const float inv_sum = fwe_ieee_rcp_f32(sum_e);

    float acc = 0.0f;
    #pragma unroll
    for (u32 m = 0u; m < 4u; ++m) {
        const u16 km_u16 = (m == 3u)
            ? k_f16
            : open_cache[slot_open_base + (u64)m * row_stride + (u64)c];
        const float w_m = fwe_ieee_mul_f32(e[m], inv_sum);
        acc = fwe_fma_f32(w_m, fwe_f16_to_f32(km_u16), acc);
    }

    const u32 pool_idx = pos >> 2;
    const u64 dst_idx = ((u64)slot * (u64)slot_max_pools + (u64)pool_idx) * (u64)head_dim + (u64)c;
    pooled_cache[dst_idx] = fwe_f32_to_f16(acc);
}

// ---------- 5. k-pool indexer scoring over completed pools ----------
// Launch: grid = ((max_visible_pools + blockDim.y - 1) / blockDim.y, k_cols, 1),
//         block = (32, warps_per_block, 1).
extern "C" __global__ void fwe_glm_indexer_score_pools(
    const float* __restrict__ queries,
    const float* __restrict__ head_weights,
    const u16* __restrict__ pooled_cache,
    const u32* __restrict__ slot_ids,
    const u32* __restrict__ positions,
    float* __restrict__ pool_scores,
    u32 heads,
    u32 head_dim,
    u32 slot_max_pools,
    u32 max_pools_stride,
    u32 k_cols
) {
    const u32 col = blockIdx.y;
    const u32 pool_idx = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 lane = threadIdx.x;
    if (col >= k_cols || lane >= FWE_WARP) return;

    const u32 visible = glm_visible_kpools(positions[col]);
    if (pool_idx >= visible) return;

    const u32 slot = slot_ids[col];
    const u16* k_row = pooled_cache
        + ((u64)slot * (u64)slot_max_pools + (u64)pool_idx) * (u64)head_dim;
    const float* q_col = queries + (u64)col * (u64)heads * (u64)head_dim;
    const float* w_col = head_weights + (u64)col * (u64)heads;

    float k_reg[4];
    const bool fast_reg = (head_dim <= 128u) && ((head_dim & (FWE_WARP - 1u)) == 0u);
    const u32 n_chunks = head_dim / FWE_WARP;
    if (fast_reg) {
        for (u32 j = 0u; j < n_chunks; ++j) {
            k_reg[j] = fwe_f16_to_f32(fwe_ldg(k_row + lane + FWE_WARP * j));
        }
    }

    float score = 0.0f;
    for (u32 h = 0u; h < heads; ++h) {
        const float* q_h = q_col + (u64)h * (u64)head_dim;
        float dot_l = 0.0f;
        if (fast_reg) {
            for (u32 j = 0u; j < n_chunks; ++j) {
                const u32 d = lane + FWE_WARP * j;
                dot_l = fwe_fma_f32(fwe_ldg(q_h + d), k_reg[j], dot_l);
            }
        } else {
            for (u32 d = lane; d < head_dim; d += FWE_WARP) {
                dot_l = fwe_fma_f32(fwe_ldg(q_h + d), fwe_f16_to_f32(fwe_ldg(k_row + d)), dot_l);
            }
        }
        const float qk = fwe_warp_reduce_sum_xor_f32(dot_l);
        const float relu = (qk > 0.0f) ? qk : 0.0f;
        score = fwe_fma_f32(relu, fwe_ldg(w_col + h), score);
    }

    if (lane == 0u) {
        pool_scores[(u64)col * (u64)max_pools_stride + (u64)pool_idx] =
            fwe_ieee_add_f32(score, 0.0f);
    }
}

// ---------- 6. Exact lower-index-wins 4-bit radix top-M pool select + tail carry ----------
// Launch: grid = (k_cols, 1, 1), block = (32, 1, 1). Zero shared memory; supports 1M+ tokens.
// `error_out[col]` is written as `0` on success, or `lowest_nan_pool + 1` if any visible score is
// `NaN`. When `ACCUM_STATUS == true`, `status_accum` holds `2 * k_cols` slots (`[0..k_cols]`
// sticky error code, `[k_cols..2*k_cols]` running `cut_tied` sum across layers).
template <bool ACCUM_STATUS>
__device__ __forceinline__ void glm_indexer_topk_select_impl(
    const float* __restrict__ pool_scores,
    const u32* __restrict__ positions,
    u32* __restrict__ selected_tokens,
    u32* __restrict__ selected_counts,
    u32* __restrict__ cut_tied_out,
    u32* __restrict__ error_out,
    u32* __restrict__ status_accum,
    u32 pool_budget,
    u32 max_pools_stride,
    u32 max_sel_stride,
    u32 k_cols
) {
    const u32 col = blockIdx.x;
    const u32 lane = threadIdx.x;
    if (col >= k_cols || lane >= FWE_WARP) return;

    if (pool_budget == 0u) {
        if (lane == 0u) {
            selected_counts[col] = 0u;
            if constexpr (ACCUM_STATUS) {
                if (status_accum[col] == 0u) status_accum[col] = 0xffffffffu;
            } else {
                cut_tied_out[col] = 0u;
                error_out[col] = 0xffffffffu;
            }
        }
        return;
    }

    const u32 pos = positions[col];
    const u32 visible = glm_visible_kpools(pos);
    const float* scores = pool_scores + (u64)col * (u64)max_pools_stride;
    u32* sel_dst = selected_tokens + (u64)col * (u64)max_sel_stride;
    const u32 lower_lane_mask = (1u << lane) - 1u;

    // Pass 0: NaN scan and eligible (`> -inf`) pool count.
    u32 local_eligible = 0u;
    u32 local_min_nan = 0xffffffffu;
    for (u32 g = lane; g < visible; g += FWE_WARP) {
        const u32 u = fwe_float_as_uint(fwe_ldg(scores + g));
        if ((u & 0x7fffffffu) > 0x7f800000u) {
            if (g < local_min_nan) local_min_nan = g;
        } else if (u != 0xff800000u) {
            local_eligible += 1u;
        }
    }
    const u32 min_nan = glm_warp_reduce_min_u32(local_min_nan);
    if (min_nan != 0xffffffffu) {
        if (lane == 0u) {
            selected_counts[col] = 0u;
            if constexpr (ACCUM_STATUS) {
                if (status_accum[col] == 0u) status_accum[col] = min_nan + 1u;
            } else {
                cut_tied_out[col] = 0u;
                error_out[col] = min_nan + 1u;
            }
        }
        return;
    }
    const u32 eligible_count = glm_warp_reduce_sum_u32(local_eligible);

    u32 emitted_pools = 0u;
    u32 cut_tied = 0u;

    if (eligible_count <= pool_budget) {
        for (u32 base = 0u; base < visible; base += FWE_WARP) {
            const u32 g = base + lane;
            int take = 0;
            if (g < visible) {
                const u32 u = fwe_float_as_uint(fwe_ldg(scores + g));
                take = (u != 0xff800000u) ? 1 : 0;
            }
            const u32 take_mask = (u32)fwe_ballot_sync(FWE_FULL_MASK, take);
            if (take != 0) {
                const u32 out_pool = emitted_pools + fwe_popc32(take_mask & lower_lane_mask);
                const u64 out_base = (u64)out_pool * 4ull;
                const u32 tok0 = g * 4u;
                sel_dst[out_base + 0u] = tok0 + 0u;
                sel_dst[out_base + 1u] = tok0 + 1u;
                sel_dst[out_base + 2u] = tok0 + 2u;
                sel_dst[out_base + 3u] = tok0 + 3u;
            }
            emitted_pools += fwe_popc32(take_mask);
        }
    } else {
        // 8-pass 4-bit MSB-first exact radix threshold finding over order-preserving u32 keys.
        u32 prefix = 0u;
        u32 remaining = pool_budget;
        u32 last_bucket_count = 0u;

        for (u32 pass = 0u; pass < 8u; ++pass) {
            const u32 shift = 28u - 4u * pass;
            const u32 prefix_mask = (shift == 28u) ? 0u : (~0u << (shift + 4u));
            u32 local_hist[16];
            #pragma unroll
            for (u32 b = 0u; b < 16u; ++b) {
                local_hist[b] = 0u;
            }
            for (u32 g = lane; g < visible; g += FWE_WARP) {
                const u32 u = fwe_float_as_uint(fwe_ldg(scores + g));
                if (u == 0xff800000u) continue;
                const u32 key = glm_score_to_order_key(u);
                if ((key & prefix_mask) == prefix) {
                    local_hist[(key >> shift) & 0x0fu] += 1u;
                }
            }
            u32 global_hist[16];
            #pragma unroll
            for (u32 b = 0u; b < 16u; ++b) {
                global_hist[b] = glm_warp_reduce_sum_u32(local_hist[b]);
            }
            for (int b = 15; b >= 0; --b) {
                const u32 cnt = global_hist[b];
                if (remaining <= cnt) {
                    prefix |= ((u32)b << shift);
                    last_bucket_count = cnt;
                    break;
                }
                remaining -= cnt;
            }
        }

        const u32 thresh_key = prefix;
        const u32 tie_quota = remaining;
        cut_tied = (last_bucket_count > tie_quota) ? 1u : 0u;

        // Ascending emission pass: guarantees strictly ascending pool & token indices.
        u32 eq_taken = 0u;
        for (u32 base = 0u; base < visible; base += FWE_WARP) {
            const u32 g = base + lane;
            int is_gt = 0;
            int is_eq = 0;
            if (g < visible) {
                const u32 u = fwe_float_as_uint(fwe_ldg(scores + g));
                if (u != 0xff800000u) {
                    const u32 key = glm_score_to_order_key(u);
                    is_gt = (key > thresh_key) ? 1 : 0;
                    is_eq = (key == thresh_key) ? 1 : 0;
                }
            }
            const u32 eq_mask = (u32)fwe_ballot_sync(FWE_FULL_MASK, is_eq);
            const u32 eq_before = fwe_popc32(eq_mask & lower_lane_mask);
            const int take_eq = (is_eq != 0 && (eq_taken + eq_before < tie_quota)) ? 1 : 0;
            eq_taken += fwe_popc32(eq_mask);

            const int take = (is_gt != 0 || take_eq != 0) ? 1 : 0;
            const u32 take_mask = (u32)fwe_ballot_sync(FWE_FULL_MASK, take);
            if (take != 0) {
                const u32 out_pool = emitted_pools + fwe_popc32(take_mask & lower_lane_mask);
                const u64 out_base = (u64)out_pool * 4ull;
                const u32 tok0 = g * 4u;
                sel_dst[out_base + 0u] = tok0 + 0u;
                sel_dst[out_base + 1u] = tok0 + 1u;
                sel_dst[out_base + 2u] = tok0 + 2u;
                sel_dst[out_base + 3u] = tok0 + 3u;
            }
            emitted_pools += fwe_popc32(take_mask);
        }
    }

    // Open-pool tail `(visible * 4)..=(pos)` (0..=3 tokens).
    const u32 tail_start = visible * 4u;
    const u32 tail_len = (pos + 1u) - tail_start;
    const u32 tail_out_base = emitted_pools * 4u;
    if (lane < tail_len) {
        sel_dst[(u64)tail_out_base + (u64)lane] = tail_start + lane;
    }
    if (lane == 0u) {
        selected_counts[col] = tail_out_base + tail_len;
        if constexpr (ACCUM_STATUS) {
            status_accum[k_cols + col] += cut_tied;
        } else {
            cut_tied_out[col] = cut_tied;
            error_out[col] = 0u;
        }
    }
}

extern "C" __global__ void fwe_glm_indexer_topk_select(
    const float* __restrict__ pool_scores,
    const u32* __restrict__ positions,
    u32* __restrict__ selected_tokens,
    u32* __restrict__ selected_counts,
    u32* __restrict__ cut_tied_out,
    u32* __restrict__ error_out,
    u32 pool_budget,
    u32 max_pools_stride,
    u32 max_sel_stride,
    u32 k_cols
) {
    glm_indexer_topk_select_impl<false>(
        pool_scores,
        positions,
        selected_tokens,
        selected_counts,
        cut_tied_out,
        error_out,
        nullptr,
        pool_budget,
        max_pools_stride,
        max_sel_stride,
        k_cols
    );
}

extern "C" __global__ void fwe_glm_indexer_topk_select_accum(
    const float* __restrict__ pool_scores,
    const u32* __restrict__ positions,
    u32* __restrict__ selected_tokens,
    u32* __restrict__ selected_counts,
    u32* __restrict__ status_accum,
    u32 pool_budget,
    u32 max_pools_stride,
    u32 max_sel_stride,
    u32 k_cols
) {
    glm_indexer_topk_select_impl<true>(
        pool_scores,
        positions,
        selected_tokens,
        selected_counts,
        nullptr,
        nullptr,
        status_accum,
        pool_budget,
        max_pools_stride,
        max_sel_stride,
        k_cols
    );
}

// ---------- 7. Absorbed NoPE MLA latent attention over ascending selected tokens ----------
// Launch: grid = (n_heads, k_cols, 1), block = (32, 1, 1).
// One 32-lane warp computes one `(col, head)` with zero shared memory and a single DRAM read per
// selected latent row when `latent <= 512` (covers both tiny fixture `64` and production `512`).
extern "C" __global__ void fwe_glm_mla_attend(
    const float* __restrict__ queries,
    const u16* __restrict__ latent_cache,
    const u32* __restrict__ slot_ids,
    const u32* __restrict__ query_positions,
    const u32* __restrict__ selected_tokens,
    const u32* __restrict__ selected_counts,
    float* __restrict__ out,
    u32 n_heads,
    u32 latent,
    u32 slot_max_tokens,
    u32 max_sel_stride,
    float kq_scale,
    u32 k_cols
) {
    const u32 head = blockIdx.x;
    const u32 col = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (head >= n_heads || col >= k_cols || lane >= FWE_WARP) return;

    const u32 slot = slot_ids[col];
    const u32 query_pos = query_positions[col];
    const u32 n_sel = selected_counts[col];
    const u32* sel_list = selected_tokens + (u64)col * (u64)max_sel_stride;
    const u64 q_off = ((u64)col * (u64)n_heads + (u64)head) * (u64)latent;
    const float* q_h = queries + q_off;
    float* out_h = out + q_off;
    const u64 slot_base = (u64)slot * (u64)slot_max_tokens * (u64)latent;

    const float neg_inf = fwe_uint_as_float(0xff800000u);
    float running_max = neg_inf;
    float running_sum = 0.0f;

    if (latent <= 512u && ((latent & (FWE_WARP - 1u)) == 0u)) {
        const u32 n_chunks = latent / FWE_WARP;
        float q_reg[16];
        float acc[16];
        float kv_reg[16];
        for (u32 j = 0u; j < n_chunks; ++j) {
            const u32 d = lane + FWE_WARP * j;
            q_reg[j] = fwe_ldg(q_h + d);
            acc[j] = 0.0f;
        }

        for (u32 i = 0u; i < n_sel; ++i) {
            const u32 tok = sel_list[i];
            if (tok > query_pos || tok >= slot_max_tokens) continue;
            const u16* kv_row = latent_cache + slot_base + (u64)tok * (u64)latent;

            float dot_l = 0.0f;
            for (u32 j = 0u; j < n_chunks; ++j) {
                const u32 d = lane + FWE_WARP * j;
                const float kv_v = fwe_f16_to_f32(fwe_ldg(kv_row + d));
                kv_reg[j] = kv_v;
                dot_l = fwe_fma_f32(q_reg[j], kv_v, dot_l);
            }
            const float dot = fwe_warp_reduce_sum_xor_f32(dot_l);
            const float s = fwe_ieee_mul_f32(dot, kq_scale);
            if (s == neg_inf) continue;

            float ms;
            float vs;
            if (s > running_max) {
                const float old_max = running_max;
                running_max = s;
                ms = fwe_ieee_exp_f32(fwe_ieee_sub_f32(old_max, running_max));
                vs = 1.0f;
                for (u32 j = 0u; j < n_chunks; ++j) {
                    acc[j] = fwe_ieee_mul_f32(acc[j], ms);
                }
            } else {
                ms = 1.0f;
                vs = fwe_ieee_exp_f32(fwe_ieee_sub_f32(s, running_max));
            }
            for (u32 j = 0u; j < n_chunks; ++j) {
                acc[j] = fwe_fma_f32(kv_reg[j], vs, acc[j]);
            }
            running_sum = fwe_fma_f32(running_sum, ms, vs);
        }

        const float inv_sum = (running_sum == 0.0f) ? 0.0f : fwe_ieee_rcp_f32(running_sum);
        for (u32 j = 0u; j < n_chunks; ++j) {
            const u32 d = lane + FWE_WARP * j;
            out_h[d] = fwe_ieee_mul_f32(acc[j], inv_sum);
        }
    } else {
        for (u32 d = lane; d < latent; d += FWE_WARP) {
            out_h[d] = 0.0f;
        }
        for (u32 i = 0u; i < n_sel; ++i) {
            const u32 tok = sel_list[i];
            if (tok > query_pos || tok >= slot_max_tokens) continue;
            const u16* kv_row = latent_cache + slot_base + (u64)tok * (u64)latent;

            float dot_l = 0.0f;
            for (u32 d = lane; d < latent; d += FWE_WARP) {
                const float kv_v = fwe_f16_to_f32(fwe_ldg(kv_row + d));
                dot_l = fwe_fma_f32(fwe_ldg(q_h + d), kv_v, dot_l);
            }
            const float dot = fwe_warp_reduce_sum_xor_f32(dot_l);
            const float s = fwe_ieee_mul_f32(dot, kq_scale);
            if (s == neg_inf) continue;

            float ms;
            float vs;
            if (s > running_max) {
                const float old_max = running_max;
                running_max = s;
                ms = fwe_ieee_exp_f32(fwe_ieee_sub_f32(old_max, running_max));
                vs = 1.0f;
                for (u32 d = lane; d < latent; d += FWE_WARP) {
                    out_h[d] = fwe_ieee_mul_f32(out_h[d], ms);
                }
            } else {
                ms = 1.0f;
                vs = fwe_ieee_exp_f32(fwe_ieee_sub_f32(s, running_max));
            }
            for (u32 d = lane; d < latent; d += FWE_WARP) {
                const float kv_v = fwe_f16_to_f32(fwe_ldg(kv_row + d));
                out_h[d] = fwe_fma_f32(kv_v, vs, out_h[d]);
            }
            running_sum = fwe_fma_f32(running_sum, ms, vs);
        }

        const float inv_sum = (running_sum == 0.0f) ? 0.0f : fwe_ieee_rcp_f32(running_sum);
        for (u32 d = lane; d < latent; d += FWE_WARP) {
            out_h[d] = fwe_ieee_mul_f32(out_h[d], inv_sum);
        }
    }
}

// ---------- 8. Fused DSA norms (`q_a_norm + Q8_1`, `kv_a_norm + F16 cache`, `indexer k_norm`) ----------

__device__ __forceinline__ i8 mla_ieee_round_ties_even_i8(float v) {
    const u32 u = fwe_float_as_uint(v);
    const u32 abs_u = u & 0x7fffffffu;
    const bool neg = (u >> 31) != 0u;
    if (abs_u > 0x7f800000u) return 0;
    const int exp = (int)(abs_u >> 23) - 127;
    if (exp < -1) return 0;
    if (exp >= 7) return neg ? (i8)(-127) : (i8)127;
    const u32 mant = (abs_u & 0x007fffffu) | 0x00800000u;
    const u32 shift = (u32)(23 - exp);
    const u32 int_part = (shift == 24u) ? 0u : (mant >> shift);
    const u32 rem = (shift == 24u) ? mant : (mant & ((1u << shift) - 1u));
    const u32 tie = 1u << (shift - 1u);
    const bool round_up = (rem > tie) || ((rem == tie) && ((int_part & 1u) != 0u));
    u32 mag = int_part + (round_up ? 1u : 0u);
    if (mag > 127u) mag = 127u;
    return neg ? (i8)(-(int)mag) : (i8)(int)mag;
}

__device__ __forceinline__ void mla_quantize_q8_1_warp(float v, u8* dst, u32 lane) {
    const bool any_non_finite =
        fwe_ballot_sync(FWE_FULL_MASK, fwe_isfinite_f32(v) ? 0 : 1) != 0ull;

    const float abs_v = fwe_uint_as_float(fwe_float_as_uint(v) & 0x7fffffffu);
    const float amax = fwe_warp_reduce_max_xor_f32(abs_v);
    const float sum = fwe_warp_reduce_sum_xor_f32(v);

    const float inv_127 = fwe_uint_as_float(0x3c010204u);
    const float q0 = fwe_ieee_mul_f32(amax, inv_127);
    const float rem = fwe_fma_f32(-127.0f, q0, amax);
    const float d = fwe_fma_f32(rem, inv_127, q0);
    const u16 d_f16 = fwe_f32_to_f16(d);

    if (any_non_finite || ((d_f16 & 0x7c00u) == 0x7c00u)) {
        if (lane == 0u) {
            dst[0] = 0x00u;
            dst[1] = 0x7eu;
            dst[2] = 0x00u;
            dst[3] = 0x7eu;
        }
        dst[4u + lane] = 0u;
        return;
    }

    const u16 s_f16 = fwe_f32_to_f16(sum);
    if (lane == 0u) {
        dst[0] = (u8)(d_f16 & 0xffu);
        dst[1] = (u8)(d_f16 >> 8);
        dst[2] = (u8)(s_f16 & 0xffu);
        dst[3] = (u8)(s_f16 >> 8);
    }

    i8 q = 0;
    if (d != 0.0f) {
        if (fwe_float_as_uint(d) < 0x00800000u) {
            const float prescale = fwe_uint_as_float(0x4b800000u);
            const float inv_d = fwe_ieee_rcp_f32(fwe_ieee_mul_f32(d, prescale));
            q = mla_ieee_round_ties_even_i8(
                fwe_ieee_mul_f32(fwe_ieee_mul_f32(v, prescale), inv_d)
            );
        } else {
            const float inv_d = fwe_ieee_rcp_f32(d);
            q = mla_ieee_round_ties_even_i8(fwe_ieee_mul_f32(v, inv_d));
        }
    }
    dst[4u + lane] = (u8)q;
}

// Launch: grid = (k_cols, 3, 1), block = (32, 4, 1).
extern "C" __global__ void fwe_glm_dsa_norms_q8_1(
    const float* __restrict__ q_a_raw,
    const float* __restrict__ q_a_norm,
    float* __restrict__ q_resid,
    u8* __restrict__ q_resid_q8_1,
    const float* __restrict__ kv_raw,
    const float* __restrict__ kv_a_norm,
    float* __restrict__ latent_cur,
    u16* __restrict__ latent_cache,
    const float* __restrict__ idx_k_raw,
    const float* __restrict__ idx_k_norm,
    const float* __restrict__ idx_k_norm_bias,
    float* __restrict__ idx_k,
    const u32* __restrict__ slot_ids,
    const u32* __restrict__ positions,
    u32 q_rank,
    u32 latent,
    u32 idx_d,
    u32 slot_max_tokens,
    u32 k_cols,
    float mla_rms_eps,
    float idx_norm_eps
) {
    const u32 col = blockIdx.x;
    const u32 which = blockIdx.y;
    const u32 lane = threadIdx.x;
    const u32 warp = threadIdx.y;
    if (col >= k_cols) return;

    __shared__ float sm_s;

    if (which == 0u) {
        if (q_rank == 0u) return;
        const float* src = q_a_raw + (u64)col * (u64)q_rank;
        if (warp == 0u) {
            float lane_sq = 0.0f;
            for (u32 d = lane; d < q_rank; d += FWE_WARP) {
                const float x = fwe_ldg(src + d);
                lane_sq = fwe_fma_f32(x, x, lane_sq);
            }
            const float sum_sq = fwe_warp_reduce_sum_xor_f32(lane_sq);
            const float inv_dim = fwe_ieee_rcp_f32((float)q_rank);
            const float mean_sq = fwe_ieee_mul_f32(sum_sq, inv_dim);
            const float inv_rms = fwe_ieee_rsqrt_f32(fwe_ieee_add_f32(mean_sq, mla_rms_eps));
            if (lane == 0u) sm_s = inv_rms;
        }
        __syncthreads();

        const float inv_rms = sm_s;
        const u32 nb = q_rank / 32u;
        float* dst = q_resid + (u64)col * (u64)q_rank;
        u8* q_dst = q_resid_q8_1 + (u64)col * (u64)nb * 36ull;
        for (u32 blk = warp; blk < nb; blk += blockDim.y) {
            const u32 d = blk * 32u + lane;
            const float normed = fwe_ieee_mul_f32(fwe_ldg(src + d), inv_rms);
            const float v = fwe_ieee_mul_f32(normed, fwe_ldg(q_a_norm + d));
            dst[d] = v;
            mla_quantize_q8_1_warp(v, q_dst + (u64)blk * 36ull, lane);
        }
    } else if (which == 1u) {
        if (warp != 0u || latent == 0u) return;
        const float* src = kv_raw + (u64)col * (u64)latent;
        float* dst = latent_cur + (u64)col * (u64)latent;

        float lane_sq = 0.0f;
        for (u32 d = lane; d < latent; d += FWE_WARP) {
            const float x = fwe_ldg(src + d);
            lane_sq = fwe_fma_f32(x, x, lane_sq);
        }
        const float sum_sq = fwe_warp_reduce_sum_xor_f32(lane_sq);
        const float inv_dim = fwe_ieee_rcp_f32((float)latent);
        const float mean_sq = fwe_ieee_mul_f32(sum_sq, inv_dim);
        const float inv_rms = fwe_ieee_rsqrt_f32(fwe_ieee_add_f32(mean_sq, mla_rms_eps));

        const u32 slot = slot_ids[col];
        const u32 pos = positions[col];
        const u64 cache_base = ((u64)slot * (u64)slot_max_tokens + (u64)pos) * (u64)latent;
        for (u32 d = lane; d < latent; d += FWE_WARP) {
            const float normed = fwe_ieee_mul_f32(fwe_ldg(src + d), inv_rms);
            const float val = fwe_ieee_mul_f32(normed, fwe_ldg(kv_a_norm + d));
            dst[d] = val;
            latent_cache[cache_base + (u64)d] = fwe_f32_to_f16(val);
        }
    } else if (which == 2u) {
        if (warp != 0u || idx_d == 0u) return;
        const float* src = idx_k_raw + (u64)col * (u64)idx_d;
        float* dst = idx_k + (u64)col * (u64)idx_d;
        const float inv_dim = fwe_ieee_rcp_f32((float)idx_d);

        float lane_sum = 0.0f;
        for (u32 d = lane; d < idx_d; d += FWE_WARP) {
            lane_sum = fwe_ieee_add_f32(lane_sum, fwe_ldg(src + d));
        }
        const float mean = fwe_ieee_mul_f32(fwe_warp_reduce_sum_xor_f32(lane_sum), inv_dim);

        float lane_var = 0.0f;
        for (u32 d = lane; d < idx_d; d += FWE_WARP) {
            const float diff = fwe_ieee_sub_f32(fwe_ldg(src + d), mean);
            lane_var = fwe_fma_f32(diff, diff, lane_var);
        }
        const float var = fwe_ieee_mul_f32(fwe_warp_reduce_sum_xor_f32(lane_var), inv_dim);
        const float inv_std = fwe_ieee_rsqrt_f32(fwe_ieee_add_f32(var, idx_norm_eps));

        for (u32 d = lane; d < idx_d; d += FWE_WARP) {
            const float normed =
                fwe_ieee_mul_f32(fwe_ieee_sub_f32(fwe_ldg(src + d), mean), inv_std);
            const float scaled = fwe_ieee_mul_f32(normed, fwe_ldg(idx_k_norm + d));
            dst[d] = fwe_ieee_add_f32(scaled, fwe_ldg(idx_k_norm_bias + d));
        }
    }
}

// ---------- 10. Single-launch sequence k-pool indexer cache push & k = 4 APE fold ----------

__device__ __forceinline__ u16 glm_indexer_ape_fold_f16(
    const u16 km_u16[4],
    const u16 gm_u16[4],
    const float* __restrict__ ape,
    u32 head_dim,
    u32 c
) {
    float l[4];
    #pragma unroll
    for (u32 m = 0u; m < 4u; ++m) {
        const float ape_v = fwe_ldg(ape + (u64)m * (u64)head_dim + (u64)c);
        l[m] = fwe_ieee_add_f32(fwe_f16_to_f32(gm_u16[m]), ape_v);
    }

    const float max_l = fwe_ieee_max_f32(
        fwe_ieee_max_f32(l[0], l[1]),
        fwe_ieee_max_f32(l[2], l[3])
    );

    float e[4];
    #pragma unroll
    for (u32 m = 0u; m < 4u; ++m) {
        e[m] = fwe_ieee_exp_f32(fwe_ieee_sub_f32(l[m], max_l));
    }
    const float sum_e = fwe_ieee_add_f32(
        fwe_ieee_add_f32(fwe_ieee_add_f32(e[0], e[1]), e[2]),
        e[3]
    );
    const float inv_sum = fwe_ieee_rcp_f32(sum_e);

    float acc = 0.0f;
    #pragma unroll
    for (u32 m = 0u; m < 4u; ++m) {
        const float w_m = fwe_ieee_mul_f32(e[m], inv_sum);
        acc = fwe_fma_f32(w_m, fwe_f16_to_f32(km_u16[m]), acc);
    }
    return fwe_f32_to_f16(acc);
}

// Launch: grid = (ceil_div(head_dim, 32), 1, 1), block = (32, 8, 1).
extern "C" __global__ __launch_bounds__(256) void fwe_glm_indexer_cache_push_and_fold_seq(
    const float* __restrict__ keys_in,
    const float* __restrict__ gates_in,
    const float* __restrict__ ape,
    u32 slot_id,
    u32 start_pos,
    u32 n_tokens,
    u16* __restrict__ open_cache,
    u16* __restrict__ pooled_cache,
    u32 head_dim,
    u32 slot_max_pools
) {
    if (n_tokens == 0u || head_dim == 0u) return;

    const u32 c = blockIdx.x * FWE_WARP + threadIdx.x;
    const u32 warp = threadIdx.y;
    const u32 n_warps = blockDim.y;
    const bool valid_c = (c < head_dim);

    const u32 end_pos = start_pos + n_tokens - 1u;
    const u32 first_pool = start_pos >> 2u;
    const u32 last_pool = end_pos >> 2u;
    const bool last_pool_closed = ((end_pos & 3u) == 3u);

    const u64 row_stride = 2ull * (u64)head_dim;
    const u64 slot_open_base = (u64)slot_id * 4ull * row_stride;
    const u64 slot_pool_base = (u64)slot_id * (u64)slot_max_pools;

    // Step A: Fold `first_pool` if it closes during this sequence, reading any pre-existing
    // members (`pos_m < start_pos`) from `open_cache` before `open_cache` is updated.
    if (warp == 0u && valid_c && ((first_pool < last_pool) || last_pool_closed)) {
        u16 km_u16[4];
        u16 gm_u16[4];
        #pragma unroll
        for (u32 m = 0u; m < 4u; ++m) {
            const u32 pos_m = first_pool * 4u + m;
            if (pos_m < start_pos) {
                const u64 m_base = slot_open_base + (u64)m * row_stride;
                km_u16[m] = open_cache[m_base + (u64)c];
                gm_u16[m] = open_cache[m_base + (u64)head_dim + (u64)c];
            } else {
                const u32 t = pos_m - start_pos;
                const u64 t_off = (u64)t * (u64)head_dim + (u64)c;
                km_u16[m] = fwe_f32_to_f16(fwe_ldg(keys_in + t_off));
                gm_u16[m] = fwe_f32_to_f16(fwe_ldg(gates_in + t_off));
            }
        }
        const u64 dst_idx = (slot_pool_base + (u64)first_pool) * (u64)head_dim + (u64)c;
        pooled_cache[dst_idx] = glm_indexer_ape_fold_f16(km_u16, gm_u16, ape, head_dim, c);
    }
    __syncthreads();

    // Step B: Fold all remaining closed pools `(first_pool + 1)..=last_pool` in parallel.
    if (valid_c) {
        for (u32 g = first_pool + 1u + warp; g <= last_pool; g += n_warps) {
            if ((g < last_pool) || last_pool_closed) {
                u16 km_u16[4];
                u16 gm_u16[4];
                #pragma unroll
                for (u32 m = 0u; m < 4u; ++m) {
                    const u32 t = (g * 4u + m) - start_pos;
                    const u64 t_off = (u64)t * (u64)head_dim + (u64)c;
                    km_u16[m] = fwe_f32_to_f16(fwe_ldg(keys_in + t_off));
                    gm_u16[m] = fwe_f32_to_f16(fwe_ldg(gates_in + t_off));
                }
                const u64 dst_idx = (slot_pool_base + (u64)g) * (u64)head_dim + (u64)c;
                pooled_cache[dst_idx] = glm_indexer_ape_fold_f16(km_u16, gm_u16, ape, head_dim, c);
            }
        }
    }

    // Step C: Update `open_cache` to exact sequential end state (last `min(n_tokens, 4)` tokens).
    if (warp == 0u && valid_c) {
        const u32 t_start = (n_tokens > 4u) ? (n_tokens - 4u) : 0u;
        for (u32 t = t_start; t < n_tokens; ++t) {
            const u32 member = (start_pos + t) & 3u;
            const u64 t_off = (u64)t * (u64)head_dim + (u64)c;
            const u64 member_base = slot_open_base + (u64)member * row_stride;
            open_cache[member_base + (u64)c] = fwe_f32_to_f16(fwe_ldg(keys_in + t_off));
            open_cache[member_base + (u64)head_dim + (u64)c] =
                fwe_f32_to_f16(fwe_ldg(gates_in + t_off));
        }
    }
}

// ---------- 11. 4-pool-per-warp k-pool indexer scoring ----------
// Launch: grid = (ceil_div(max_visible_pools, blockDim.y * 4), k_cols, 1), block = (32, 4, 1).
extern "C" __global__ __launch_bounds__(128) void fwe_glm_indexer_score_pools_x4(
    const float* __restrict__ queries,
    const float* __restrict__ head_weights,
    const u16* __restrict__ pooled_cache,
    const u32* __restrict__ slot_ids,
    const u32* __restrict__ positions,
    float* __restrict__ pool_scores,
    u32 heads,
    u32 head_dim,
    u32 slot_max_pools,
    u32 max_pools_stride,
    u32 k_cols
) {
    const u32 col = blockIdx.y;
    const u32 pool_base = (blockIdx.x * blockDim.y + threadIdx.y) * 4u;
    const u32 lane = threadIdx.x;
    if (col >= k_cols || lane >= FWE_WARP) return;

    const u32 visible = glm_visible_kpools(positions[col]);
    if (pool_base >= visible) return;

    const u32 n_p = ((visible - pool_base) < 4u) ? (visible - pool_base) : 4u;
    const u32 slot = slot_ids[col];
    const u64 slot_pool_base = (u64)slot * (u64)slot_max_pools;
    const float* q_col = queries + (u64)col * (u64)heads * (u64)head_dim;
    const float* w_col = head_weights + (u64)col * (u64)heads;

    const bool fast_reg = (head_dim <= 128u) && ((head_dim & (FWE_WARP - 1u)) == 0u);
    const u32 n_chunks = head_dim / FWE_WARP;
    float score[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (fast_reg) {
        float k_reg[4][4];
        #pragma unroll
        for (u32 p = 0u; p < 4u; ++p) {
            if (p < n_p) {
                const u16* k_row = pooled_cache
                    + (slot_pool_base + (u64)(pool_base + p)) * (u64)head_dim;
                for (u32 j = 0u; j < n_chunks; ++j) {
                    k_reg[p][j] = fwe_f16_to_f32(fwe_ldg(k_row + lane + FWE_WARP * j));
                }
            } else {
                #pragma unroll
                for (u32 j = 0u; j < 4u; ++j) {
                    k_reg[p][j] = 0.0f;
                }
            }
        }

        for (u32 h = 0u; h < heads; ++h) {
            const float* q_h = q_col + (u64)h * (u64)head_dim;
            const float wh = fwe_ldg(w_col + h);
            float qv[4];
            for (u32 j = 0u; j < n_chunks; ++j) {
                qv[j] = fwe_ldg(q_h + lane + FWE_WARP * j);
            }

            float dot_l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (u32 p = 0u; p < 4u; ++p) {
                if (p < n_p) {
                    for (u32 j = 0u; j < n_chunks; ++j) {
                        dot_l[p] = fwe_fma_f32(qv[j], k_reg[p][j], dot_l[p]);
                    }
                }
            }

            #pragma unroll
            for (u32 p = 0u; p < 4u; ++p) {
                if (p < n_p) {
                    const float qk = fwe_warp_reduce_sum_xor_f32(dot_l[p]);
                    const float relu = (qk > 0.0f) ? qk : 0.0f;
                    score[p] = fwe_fma_f32(relu, wh, score[p]);
                }
            }
        }
    } else {
        const u16* k_rows[4];
        #pragma unroll
        for (u32 p = 0u; p < 4u; ++p) {
            k_rows[p] = (p < n_p)
                ? (pooled_cache + (slot_pool_base + (u64)(pool_base + p)) * (u64)head_dim)
                : nullptr;
        }

        for (u32 h = 0u; h < heads; ++h) {
            const float* q_h = q_col + (u64)h * (u64)head_dim;
            const float wh = fwe_ldg(w_col + h);
            float dot_l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (u32 d = lane; d < head_dim; d += FWE_WARP) {
                const float qd = fwe_ldg(q_h + d);
                #pragma unroll
                for (u32 p = 0u; p < 4u; ++p) {
                    if (p < n_p) {
                        dot_l[p] = fwe_fma_f32(
                            qd, fwe_f16_to_f32(fwe_ldg(k_rows[p] + d)), dot_l[p]
                        );
                    }
                }
            }
            #pragma unroll
            for (u32 p = 0u; p < 4u; ++p) {
                if (p < n_p) {
                    const float qk = fwe_warp_reduce_sum_xor_f32(dot_l[p]);
                    const float relu = (qk > 0.0f) ? qk : 0.0f;
                    score[p] = fwe_fma_f32(relu, wh, score[p]);
                }
            }
        }
    }

    if (lane == 0u) {
        float* out_col = pool_scores + (u64)col * (u64)max_pools_stride;
        #pragma unroll
        for (u32 p = 0u; p < 4u; ++p) {
            if (p < n_p) {
                out_col[(u64)(pool_base + p)] = fwe_ieee_add_f32(score[p], 0.0f);
            }
        }
    }
}

// ---------- 12. Stage 1 parallel 8x8 cooperative LDS MLA attention score matrix ----------
// Launch: block = (32, 8, 1),
//         grid  = (ceil_div(max_sel_active, 8), ceil_div(n_heads, 8), k_cols).
extern "C" __global__ __launch_bounds__(256) void fwe_glm_mla_scores_f32(
    const float* __restrict__ queries,
    const u16* __restrict__ latent_cache,
    const u32* __restrict__ slot_ids,
    const u32* __restrict__ query_positions,
    const u32* __restrict__ selected_tokens,
    const u32* __restrict__ selected_counts,
    float* __restrict__ scores_out,
    u32* __restrict__ status_accum,
    u32 n_heads,
    u32 latent,
    u32 slot_max_tokens,
    u32 max_sel_stride,
    u32 max_sel_active,
    float kq_scale,
    u32 k_cols
) {
    if (blockDim.x != FWE_WARP || blockDim.y != 8u || blockDim.z != 1u) return;
    if (latent == 0u || latent > 512u || ((latent & (FWE_WARP - 1u)) != 0u)) return;

    const u32 col = blockIdx.z;
    const u32 cta_head0 = blockIdx.y * 8u;
    const u32 i_base = blockIdx.x * 8u;
    if (col >= k_cols) return;

    const u32 n_sel = selected_counts[col];
    // The grid covers `max_sel_active` tokens per column. A longer selection would silently lose
    // its tail, so raise the sticky per-column DSA status instead (read back once per step).
    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u && threadIdx.y == 0u &&
        n_sel > max_sel_active && status_accum[col] == 0u) {
        status_accum[col] = GLM_MLA_SEL_OVERFLOW_STATUS;
    }
    if (cta_head0 >= n_heads || i_base >= max_sel_active || i_base >= n_sel) return;

    const u32 lane = threadIdx.x;
    const u32 warp = threadIdx.y;
    const u32 head = cta_head0 + warp;
    const u32 tid_lin = warp * FWE_WARP + lane;
    const bool active_head = (head < n_heads);

    const u32 slot = slot_ids[col];
    const u32 query_pos = query_positions[col];
    const u32* sel_list = selected_tokens + (u64)col * (u64)max_sel_stride;
    const u64 slot_base = (u64)slot * (u64)slot_max_tokens * (u64)latent;
    const u32 n_chunks = latent / FWE_WARP;

    __shared__ float sm_kv[8][512];
    __shared__ u32 sm_valid[8];

    #pragma unroll
    for (u32 t = 0u; t < 8u; ++t) {
        const u32 i = i_base + t;
        bool valid = false;
        u32 tok = 0u;
        if (i < n_sel && i < max_sel_active) {
            tok = sel_list[i];
            valid = (tok <= query_pos && tok < slot_max_tokens);
        }
        if (tid_lin == t) {
            sm_valid[t] = valid ? 1u : 0u;
        }
        if (valid) {
            const u16* kv_row = latent_cache + slot_base + (u64)tok * (u64)latent;
            for (u32 d = tid_lin; d < latent; d += 256u) {
                sm_kv[t][d] = fwe_f16_to_f32(fwe_ldg(kv_row + d));
            }
        }
    }
    __syncthreads();

    if (active_head) {
        const u64 q_off = ((u64)col * (u64)n_heads + (u64)head) * (u64)latent;
        const float* q_h = queries + q_off;
        float q_reg[16];
        for (u32 j = 0u; j < n_chunks; ++j) {
            q_reg[j] = fwe_ldg(q_h + lane + FWE_WARP * j);
        }

        const float neg_inf = fwe_uint_as_float(0xff800000u);
        float* scores_head = scores_out
            + ((u64)col * (u64)n_heads + (u64)head) * (u64)max_sel_stride;

        #pragma unroll
        for (u32 t = 0u; t < 8u; ++t) {
            const u32 i = i_base + t;
            if (i >= n_sel || i >= max_sel_active) break;
            float s;
            if (sm_valid[t] == 0u) {
                s = neg_inf;
            } else {
                float dot_l = 0.0f;
                for (u32 j = 0u; j < n_chunks; ++j) {
                    dot_l = fwe_fma_f32(q_reg[j], sm_kv[t][lane + FWE_WARP * j], dot_l);
                }
                const float dot = fwe_warp_reduce_sum_xor_f32(dot_l);
                s = fwe_ieee_mul_f32(dot, kq_scale);
            }
            if (lane == 0u) {
                scores_head[i] = s;
            }
        }
    }
}

// ---------- 13. Stage 2 token-batched MLA online-softmax combine + optional Q8_1 ----------
// One CTA per (head, column), one warp per 32 latent columns. Scores, token ids and latent values
// for 16 selected tokens are fetched before the serial online-softmax update consumes them, so the
// dependent global loads overlap instead of costing one round trip per token.
// Launch: block = (32, latent / 32, 1),
//         grid  = (n_heads, k_cols, 1).
extern "C" __global__ __launch_bounds__(512) void fwe_glm_mla_combine_q8_1(
    const float* __restrict__ scores_in,
    const u16* __restrict__ latent_cache,
    const u32* __restrict__ slot_ids,
    const u32* __restrict__ selected_tokens,
    const u32* __restrict__ selected_counts,
    float* __restrict__ out,
    u8* __restrict__ y_q8_1_out,
    u32 n_heads,
    u32 latent,
    u32 slot_max_tokens,
    u32 max_sel_stride,
    u32 max_sel_active,
    u32 k_cols,
    u32 write_q8_1
) {
    if (latent == 0u || latent > 512u || ((latent & (FWE_WARP - 1u)) != 0u)) return;
    const u32 n_chunks = latent / FWE_WARP;
    if (blockDim.x != FWE_WARP || blockDim.y != n_chunks || blockDim.z != 1u) return;

    const u32 head = blockIdx.x;
    const u32 col = blockIdx.y;
    const u32 w = threadIdx.y;
    const u32 lane = threadIdx.x;
    if (head >= n_heads || col >= k_cols) return;

    const u32 slot = slot_ids[col];
    const u32 n_sel = selected_counts[col];
    const u32 n_lim = (n_sel < max_sel_active) ? n_sel : max_sel_active;
    const u32* sel_list = selected_tokens + (u64)col * (u64)max_sel_stride;
    const float* scores_head = scores_in
        + ((u64)col * (u64)n_heads + (u64)head) * (u64)max_sel_stride;
    const u64 slot_base = (u64)slot * (u64)slot_max_tokens * (u64)latent;

    const u64 q_off = ((u64)col * (u64)n_heads + (u64)head) * (u64)latent;
    float* out_h = out + q_off;

    const u32 d = w * FWE_WARP + lane;
    const u16* kv_col = latent_cache + slot_base + (u64)d;
    const float neg_inf = fwe_uint_as_float(0xff800000u);
    float running_max = neg_inf;
    float running_sum = 0.0f;
    float acc = 0.0f;

    for (u32 i0 = 0u; i0 < n_lim; i0 += GLM_MLA_COMBINE_BATCH) {
        float s_b[GLM_MLA_COMBINE_BATCH];
        u32 tok_b[GLM_MLA_COMBINE_BATCH];
        #pragma unroll
        for (u32 t = 0u; t < GLM_MLA_COMBINE_BATCH; ++t) {
            const u32 i = i0 + t;
            s_b[t] = neg_inf;
            tok_b[t] = 0u;
            if (i < n_lim) {
                s_b[t] = fwe_ldg(scores_head + i);
                tok_b[t] = sel_list[i];
            }
        }
        // `-inf` marks an invalid token (beyond the query position or the slot); its row is never
        // read, exactly as the serial loop skips it.
        float kv_b[GLM_MLA_COMBINE_BATCH];
        #pragma unroll
        for (u32 t = 0u; t < GLM_MLA_COMBINE_BATCH; ++t) {
            kv_b[t] = 0.0f;
            if (s_b[t] != neg_inf) {
                kv_b[t] = fwe_f16_to_f32(fwe_ldg(kv_col + (u64)tok_b[t] * (u64)latent));
            }
        }
        #pragma unroll
        for (u32 t = 0u; t < GLM_MLA_COMBINE_BATCH; ++t) {
            const float s = s_b[t];
            if (s == neg_inf) continue;
            float ms;
            float vs;
            if (s > running_max) {
                const float old_max = running_max;
                running_max = s;
                ms = fwe_ieee_exp_f32(fwe_ieee_sub_f32(old_max, running_max));
                vs = 1.0f;
                acc = fwe_ieee_mul_f32(acc, ms);
            } else {
                ms = 1.0f;
                vs = fwe_ieee_exp_f32(fwe_ieee_sub_f32(s, running_max));
            }
            acc = fwe_fma_f32(kv_b[t], vs, acc);
            running_sum = fwe_fma_f32(running_sum, ms, vs);
        }
    }

    const float inv_sum = (running_sum == 0.0f) ? 0.0f : fwe_ieee_rcp_f32(running_sum);
    const float out_v = fwe_ieee_mul_f32(acc, inv_sum);
    out_h[d] = out_v;
    if (write_q8_1 != 0u && y_q8_1_out != nullptr) {
        const u64 head_blk_base = ((u64)col * (u64)n_heads + (u64)head) * (u64)n_chunks;
        mla_quantize_q8_1_warp(out_v, y_q8_1_out + (head_blk_base + (u64)w) * 36ull, lane);
    }
}

// ---------- 14. 8-head cooperative LDS MLA attention + optional register Q8_1 output ----------
// Wide launches (prefill strips): every selected latent row is staged in LDS once and shared by 8
// heads, so latent traffic does not scale with the head count. Decode (few CTAs) uses the
// token-parallel `fwe_glm_mla_scores_f32` -> `fwe_glm_mla_combine_q8_1` pair instead. Both paths
// run the same per-(head, d) online-softmax sequence, so their outputs are bit-identical.
// Launch: grid = (ceil_div(n_heads, 8), k_cols, 1), block = (32, 8, 1).
extern "C" __global__ __launch_bounds__(256) void fwe_glm_mla_attend_cta_q8_1(
    const float* __restrict__ queries,
    const u16* __restrict__ latent_cache,
    const u32* __restrict__ slot_ids,
    const u32* __restrict__ query_positions,
    const u32* __restrict__ selected_tokens,
    const u32* __restrict__ selected_counts,
    float* __restrict__ out,
    u8* __restrict__ y_q8_1_out,
    u32 n_heads,
    u32 latent,
    u32 slot_max_tokens,
    u32 max_sel_stride,
    float kq_scale,
    u32 k_cols,
    u32 write_q8_1
) {
    if (blockDim.x != FWE_WARP || blockDim.y != 8u || blockDim.z != 1u) return;
    if (latent == 0u || latent > 512u || ((latent & (FWE_WARP - 1u)) != 0u)) return;

    const u32 col = blockIdx.y;
    const u32 cta_head0 = blockIdx.x * 8u;
    if (col >= k_cols || cta_head0 >= n_heads) return;

    const u32 lane = threadIdx.x;
    const u32 warp = threadIdx.y;
    const u32 head = cta_head0 + warp;
    const u32 tid_lin = warp * FWE_WARP + lane;
    const bool active_head = (head < n_heads);

    const u32 slot = slot_ids[col];
    const u32 query_pos = query_positions[col];
    const u32 n_sel = selected_counts[col];
    const u32* sel_list = selected_tokens + (u64)col * (u64)max_sel_stride;
    const u64 slot_base = (u64)slot * (u64)slot_max_tokens * (u64)latent;
    const u32 n_chunks = latent / FWE_WARP;

    const u64 q_off = ((u64)col * (u64)n_heads + (u64)head) * (u64)latent;
    const float* q_h = queries + q_off;
    float* out_h = out + q_off;

    const float neg_inf = fwe_uint_as_float(0xff800000u);
    float running_max = neg_inf;
    float running_sum = 0.0f;
    float q_reg[16];
    float acc[16];

    if (active_head) {
        for (u32 j = 0u; j < n_chunks; ++j) {
            const u32 d = lane + FWE_WARP * j;
            q_reg[j] = fwe_ldg(q_h + d);
            acc[j] = 0.0f;
        }
    }

    __shared__ float sm_kv[4][512];
    __shared__ u32 sm_valid[4];

    for (u32 i_base = 0u; i_base < n_sel; i_base += 4u) {
        #pragma unroll
        for (u32 t = 0u; t < 4u; ++t) {
            const u32 i = i_base + t;
            bool valid = false;
            u32 tok = 0u;
            if (i < n_sel) {
                tok = sel_list[i];
                valid = (tok <= query_pos && tok < slot_max_tokens);
            }
            if (tid_lin == t) {
                sm_valid[t] = valid ? 1u : 0u;
            }
            if (valid) {
                const u16* kv_row = latent_cache + slot_base + (u64)tok * (u64)latent;
                for (u32 d = tid_lin; d < latent; d += 256u) {
                    sm_kv[t][d] = fwe_f16_to_f32(fwe_ldg(kv_row + d));
                }
            }
        }
        __syncthreads();

        if (active_head) {
            #pragma unroll
            for (u32 t = 0u; t < 4u; ++t) {
                if (sm_valid[t] == 0u) continue;
                float kv_reg[16];
                float dot_l = 0.0f;
                for (u32 j = 0u; j < n_chunks; ++j) {
                    const u32 d = lane + FWE_WARP * j;
                    const float kv_v = sm_kv[t][d];
                    kv_reg[j] = kv_v;
                    dot_l = fwe_fma_f32(q_reg[j], kv_v, dot_l);
                }
                const float dot = fwe_warp_reduce_sum_xor_f32(dot_l);
                const float s = fwe_ieee_mul_f32(dot, kq_scale);
                if (s == neg_inf) continue;

                float ms;
                float vs;
                if (s > running_max) {
                    const float old_max = running_max;
                    running_max = s;
                    ms = fwe_ieee_exp_f32(fwe_ieee_sub_f32(old_max, running_max));
                    vs = 1.0f;
                    for (u32 j = 0u; j < n_chunks; ++j) {
                        acc[j] = fwe_ieee_mul_f32(acc[j], ms);
                    }
                } else {
                    ms = 1.0f;
                    vs = fwe_ieee_exp_f32(fwe_ieee_sub_f32(s, running_max));
                }
                for (u32 j = 0u; j < n_chunks; ++j) {
                    acc[j] = fwe_fma_f32(kv_reg[j], vs, acc[j]);
                }
                running_sum = fwe_fma_f32(running_sum, ms, vs);
            }
        }
        __syncthreads();
    }

    if (active_head) {
        const float inv_sum = (running_sum == 0.0f) ? 0.0f : fwe_ieee_rcp_f32(running_sum);
        const bool do_q8_1 = (write_q8_1 != 0u) && (y_q8_1_out != nullptr);
        const u64 head_blk_base = ((u64)col * (u64)n_heads + (u64)head) * (u64)n_chunks;
        for (u32 j = 0u; j < n_chunks; ++j) {
            const u32 d = lane + FWE_WARP * j;
            const float out_v = fwe_ieee_mul_f32(acc[j], inv_sum);
            out_h[d] = out_v;
            if (do_q8_1) {
                mla_quantize_q8_1_warp(
                    out_v,
                    y_q8_1_out + (head_blk_base + (u64)j) * 36ull,
                    lane
                );
            }
        }
    }
}
