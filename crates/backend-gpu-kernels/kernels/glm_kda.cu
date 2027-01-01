// `IeeeLane32` (`ieee-lane32@v1`) Kimi Delta Attention (KDA) shared CUDA/HIP device kernels.
//
// Zero external `#include` dependencies: relies strictly on the prepended vendor prelude
// (`prelude_cuda.cuh` or `prelude_hip.cuh`). Reproduces `fwe_core::ieee_kda` bit-for-bit across
// NVIDIA CUDA (`NVRTC`) and AMD HIP (`hipRTC` wave32):
//   1. Causal `k = 4` depthwise convolution + SiLU on `q`, `k`, `v` (rolling 3-tap history window
//      stored oldest-first, unfused `fwe_ieee_mul_f32` / `fwe_ieee_add_f32` oldest-to-newest).
//   2. Per-channel lower-bound sigmoid forget gate `g = bound * sigmoid(-((f + dt_bias) * ssm_a))`
//      and exponential decay `exp(g)` via `fwe_ieee_exp_f32`.
//   3. Per-head L2 normalization of `q` and `k` (`KDA_L2_EPS = 1e-6f`) via 32-lane xor butterfly
//      sum-of-squares and `fwe_ieee_rsqrt_f32`.
//   4. Value-channel major `[heads][head_dim][head_dim]` recurrent delta rule (`S *= decay`,
//      `delta_j = (v_j - dot(S_j, k)) * beta`, `S_j = fma(k, delta_j, S_j)`,
//      `o_j = dot(S_j, q) * rsqrt(head_dim)`).
//   5. Per-head RMSNorm (`rms_eps`) times `norm_w` gated by `sigmoid(out_gate_proj)`.
//
// Every `(column, head)` (decode) or `head` (prefill) owns one multi-warp CTA
// (`block = (32, blockDim.y, 1)` for `1 <= blockDim.y <= 8`, `__launch_bounds__(256)`). Warp 0
// runs Steps 1-3 and Step 5 in exact lane order, while all `blockDim.y` warps parallelize the
// independent value-channel rows `j = 0..head_dim` of Step 4. During multi-token prefill, when
// `head_dim <= 128` and each warp owns at most 16 rows (`(head_dim + blockDim.y - 1) / blockDim.y
// <= 16`), the recurrent state `S` stays 100% on-chip across the entire token sequence (up to 10
// rows/warp in registers `s_reg` plus up to 6 rows/warp in `24 KiB` shared memory `sm_s_hi` for
// `<= 30 KiB` total LDS per CTA so 2 CTAs co-reside per CU: one global load before `tok = 0` and
// one global store after `tok = n_tokens - 1`). Inactive lanes (`lane >= head_dim` when
// `head_dim < 32`) contribute `+0.0f` to the 32-lane xor butterfly reduction.

#define GLM_KDA_CONV_HISTORY 3u
#define GLM_KDA_CONV_KERNEL 4u
#define GLM_KDA_MAX_HEAD_DIM 256u
#define GLM_KDA_MAX_WARPS 8u
#define GLM_KDA_ONCHIP_MAX_DIM 128u
#define GLM_KDA_REG_MAX_ROWS 10u
#define GLM_KDA_SMEM_MAX_ROWS 6u

__device__ __forceinline__ i8 kda_ieee_round_ties_even_i8(float v) {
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

__device__ __forceinline__ void kda_quantize_q8_1_warp(float v, u8* dst_block, u32 lane) {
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
            dst_block[0] = 0x00u;
            dst_block[1] = 0x7eu;
            dst_block[2] = 0x00u;
            dst_block[3] = 0x7eu;
        }
        dst_block[4u + lane] = 0u;
        return;
    }

    const u16 s_f16 = fwe_f32_to_f16(sum);
    if (lane == 0u) {
        dst_block[0] = (u8)(d_f16 & 0xffu);
        dst_block[1] = (u8)(d_f16 >> 8);
        dst_block[2] = (u8)(s_f16 & 0xffu);
        dst_block[3] = (u8)(s_f16 >> 8);
    }

    i8 q = 0;
    if (d != 0.0f) {
        if (fwe_float_as_uint(d) < 0x00800000u) {
            const float prescale = fwe_uint_as_float(0x4b800000u);
            const float inv_d = fwe_ieee_rcp_f32(fwe_ieee_mul_f32(d, prescale));
            q = kda_ieee_round_ties_even_i8(
                fwe_ieee_mul_f32(fwe_ieee_mul_f32(v, prescale), inv_d)
            );
        } else {
            const float inv_d = fwe_ieee_rcp_f32(d);
            q = kda_ieee_round_ties_even_i8(fwe_ieee_mul_f32(v, inv_d));
        }
    }
    dst_block[4u + lane] = (u8)q;
}

__device__ __forceinline__ float glm_kda_l2_eps() {
    return fwe_uint_as_float(0x358637bdu); // 1e-6f exact IEEE binary32
}

__device__ __forceinline__ float glm_kda_sigmoid(float x) {
    return fwe_ieee_rcp_f32(fwe_ieee_add_f32(1.0f, fwe_ieee_exp_f32(-x)));
}

__device__ __forceinline__ float glm_kda_silu(float x) {
    return fwe_ieee_mul_f32(x, glm_kda_sigmoid(x));
}

__device__ __forceinline__ float glm_kda_conv_silu_channel(
    float* __restrict__ win,
    float x,
    const float* __restrict__ w
) {
    const float h0 = win[0];
    const float h1 = win[1];
    const float h2 = win[2];
    float acc = 0.0f;
    acc = fwe_ieee_add_f32(acc, fwe_ieee_mul_f32(h0, w[0]));
    acc = fwe_ieee_add_f32(acc, fwe_ieee_mul_f32(h1, w[1]));
    acc = fwe_ieee_add_f32(acc, fwe_ieee_mul_f32(h2, w[2]));
    acc = fwe_ieee_add_f32(acc, fwe_ieee_mul_f32(x, w[3]));
    win[0] = h1;
    win[1] = h2;
    win[2] = x;
    return glm_kda_silu(acc);
}

template <u32 CHUNKS>
__device__ __forceinline__ void glm_kda_warp0_prep(
    float* __restrict__ conv_slot,
    const float* __restrict__ q_proj_tok,
    const float* __restrict__ k_proj_tok,
    const float* __restrict__ v_proj_tok,
    const float* __restrict__ f_proj_tok,
    const float* __restrict__ beta_proj_tok,
    const float* __restrict__ q_conv_w,
    const float* __restrict__ k_conv_w,
    const float* __restrict__ v_conv_w,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    u32 head,
    u32 head_dim,
    u32 inner,
    float gate_bound,
    u32 lane,
    float* sm_q,
    float* sm_k,
    float* sm_v,
    float* sm_decay,
    float* sm_scalars
) {
    const u64 conv_proj_stride = (u64)inner * (u64)GLM_KDA_CONV_HISTORY;
    float* conv_q_all = conv_slot;
    float* conv_k_all = conv_slot + conv_proj_stride;
    float* conv_v_all = conv_slot + 2ull * conv_proj_stride;
    const u32 head_base = head * head_dim;
    const float ssm_a_h = ssm_a[head];

    float q_r[CHUNKS];
    float k_r[CHUNKS];
    float q_sq = 0.0f;
    float k_sq = 0.0f;

    // 1. Causal depthwise conv + SiLU on Q, K, V and per-channel exponential decay gate.
    #pragma unroll
    for (u32 r = 0u; r < CHUNKS; ++r) {
        const u32 i = r * FWE_WARP + lane;
        if (i < head_dim) {
            const u32 c = head_base + i;
            const u64 w_off = (u64)c * (u64)GLM_KDA_CONV_KERNEL;
            const u64 h_off = (u64)c * (u64)GLM_KDA_CONV_HISTORY;

            const float qc = glm_kda_conv_silu_channel(
                conv_q_all + h_off, q_proj_tok[c], q_conv_w + w_off
            );
            const float kc = glm_kda_conv_silu_channel(
                conv_k_all + h_off, k_proj_tok[c], k_conv_w + w_off
            );
            const float vc = glm_kda_conv_silu_channel(
                conv_v_all + h_off, v_proj_tok[c], v_conv_w + w_off
            );

            q_r[r] = qc;
            k_r[r] = kc;
            sm_v[i] = vc;
            q_sq = fwe_fma_f32(qc, qc, q_sq);
            k_sq = fwe_fma_f32(kc, kc, k_sq);

            const float t = fwe_ieee_mul_f32(
                fwe_ieee_add_f32(f_proj_tok[c], dt_bias[c]), ssm_a_h
            );
            const float g_c = fwe_ieee_mul_f32(glm_kda_sigmoid(-t), gate_bound);
            sm_decay[i] = fwe_ieee_exp_f32(g_c);
        } else {
            q_r[r] = 0.0f;
            k_r[r] = 0.0f;
        }
    }

    // 2. Per-head L2 normalization on Q and K.
    const float q_sum_sq = fwe_warp_reduce_sum_xor_f32(q_sq);
    const float k_sum_sq = fwe_warp_reduce_sum_xor_f32(k_sq);
    const float l2_eps = glm_kda_l2_eps();
    const float q_inv = fwe_ieee_rsqrt_f32(fwe_ieee_add_f32(q_sum_sq, l2_eps));
    const float k_inv = fwe_ieee_rsqrt_f32(fwe_ieee_add_f32(k_sum_sq, l2_eps));

    #pragma unroll
    for (u32 r = 0u; r < CHUNKS; ++r) {
        const u32 i = r * FWE_WARP + lane;
        if (i < head_dim) {
            sm_q[i] = fwe_ieee_mul_f32(q_r[r], q_inv);
            sm_k[i] = fwe_ieee_mul_f32(k_r[r], k_inv);
        }
    }

    // 3. Per-head beta sigmoid and query scale.
    if (lane == 0u) {
        sm_scalars[0] = glm_kda_sigmoid(beta_proj_tok[head]);
        sm_scalars[1] = fwe_ieee_rsqrt_f32((float)head_dim);
    }
}

template <u32 CHUNKS>
__device__ __forceinline__ void glm_kda_warp0_out(
    const float* __restrict__ out_gate_tok,
    const float* __restrict__ norm_w,
    float* __restrict__ gated_out_tok,
    u8* __restrict__ y_q8_1_tok,
    u32 head,
    u32 head_dim,
    float rms_eps,
    u32 lane,
    const float* sm_o
) {
    float o_r[CHUNKS];
    float o_sq = 0.0f;
    #pragma unroll
    for (u32 rc = 0u; rc < CHUNKS; ++rc) {
        const u32 j = rc * FWE_WARP + lane;
        if (j < head_dim) {
            const float oj = sm_o[j];
            o_r[rc] = oj;
            o_sq = fwe_fma_f32(oj, oj, o_sq);
        } else {
            o_r[rc] = 0.0f;
        }
    }

    // 5. Per-head output RMSNorm + sigmoid output gate (+ optional register Q8_1 quantization).
    const float o_sum_sq = fwe_warp_reduce_sum_xor_f32(o_sq);
    const float inv_d = fwe_ieee_rcp_f32((float)head_dim);
    const float mean = fwe_ieee_mul_f32(o_sum_sq, inv_d);
    const float inv_rms = fwe_ieee_rsqrt_f32(fwe_ieee_add_f32(mean, rms_eps));

    const u32 head_base = head * head_dim;
    const bool do_q8_1 = (y_q8_1_tok != nullptr) && ((head_dim & 31u) == 0u);
    #pragma unroll
    for (u32 r = 0u; r < CHUNKS; ++r) {
        const u32 i = r * FWE_WARP + lane;
        if (i < head_dim) {
            const u32 c = head_base + i;
            const float normed =
                fwe_ieee_mul_f32(fwe_ieee_mul_f32(o_r[r], inv_rms), norm_w[i]);
            const float sig_z = glm_kda_sigmoid(out_gate_tok[c]);
            const float gated_val = fwe_ieee_mul_f32(normed, sig_z);
            gated_out_tok[c] = gated_val;
            if (do_q8_1) {
                kda_quantize_q8_1_warp(
                    gated_val,
                    y_q8_1_tok + (u64)((head_base >> 5u) + r) * 36ull,
                    lane
                );
            }
        }
    }
}

template <u32 CHUNKS>
__device__ __forceinline__ void glm_kda_head_token_step_cta(
    float* __restrict__ conv_slot,
    float* __restrict__ state_head,
    const float* __restrict__ q_proj_tok,
    const float* __restrict__ k_proj_tok,
    const float* __restrict__ v_proj_tok,
    const float* __restrict__ f_proj_tok,
    const float* __restrict__ beta_proj_tok,
    const float* __restrict__ out_gate_tok,
    const float* __restrict__ q_conv_w,
    const float* __restrict__ k_conv_w,
    const float* __restrict__ v_conv_w,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ norm_w,
    float* __restrict__ gated_out_tok,
    u8* __restrict__ y_q8_1_tok,
    u32 head,
    u32 head_dim,
    u32 inner,
    float gate_bound,
    float rms_eps,
    u32 lane,
    u32 warp,
    u32 n_warps,
    float* sm_q,
    float* sm_k,
    float* sm_v,
    float* sm_decay,
    float* sm_o,
    float* sm_scalars
) {
    if (warp == 0u) {
        glm_kda_warp0_prep<CHUNKS>(
            conv_slot,
            q_proj_tok,
            k_proj_tok,
            v_proj_tok,
            f_proj_tok,
            beta_proj_tok,
            q_conv_w,
            k_conv_w,
            v_conv_w,
            dt_bias,
            ssm_a,
            head,
            head_dim,
            inner,
            gate_bound,
            lane,
            sm_q,
            sm_k,
            sm_v,
            sm_decay,
            sm_scalars
        );
    }
    __syncthreads();

    const float beta_h = sm_scalars[0];
    const float q_scale = sm_scalars[1];
    float q_r[CHUNKS];
    float k_r[CHUNKS];
    float decay_r[CHUNKS];
    #pragma unroll
    for (u32 r = 0u; r < CHUNKS; ++r) {
        const u32 i = r * FWE_WARP + lane;
        if (i < head_dim) {
            q_r[r] = sm_q[i];
            k_r[r] = sm_k[i];
            decay_r[r] = sm_decay[i];
        } else {
            q_r[r] = 0.0f;
            k_r[r] = 0.0f;
            decay_r[r] = 0.0f;
        }
    }

    // 4. Value-channel major recurrent delta rule: S[j][0..head_dim] split across all warps.
    for (u32 j = warp; j < head_dim; j += n_warps) {
        const float v_j = sm_v[j];
        float* s_row = state_head + (u64)j * (u64)head_dim;

        float s_tmp[CHUNKS];
        float dot_k_part = 0.0f;
        #pragma unroll
        for (u32 r = 0u; r < CHUNKS; ++r) {
            const u32 i = r * FWE_WARP + lane;
            if (i < head_dim) {
                const float s_val = fwe_ieee_mul_f32(s_row[i], decay_r[r]);
                s_tmp[r] = s_val;
                dot_k_part = fwe_fma_f32(s_val, k_r[r], dot_k_part);
            } else {
                s_tmp[r] = 0.0f;
            }
        }
        const float dot_k = fwe_warp_reduce_sum_xor_f32(dot_k_part);
        const float delta_j = fwe_ieee_mul_f32(fwe_ieee_sub_f32(v_j, dot_k), beta_h);

        float dot_q_part = 0.0f;
        #pragma unroll
        for (u32 r = 0u; r < CHUNKS; ++r) {
            const u32 i = r * FWE_WARP + lane;
            if (i < head_dim) {
                const float s_new = fwe_fma_f32(k_r[r], delta_j, s_tmp[r]);
                s_row[i] = s_new;
                dot_q_part = fwe_fma_f32(s_new, q_r[r], dot_q_part);
            }
        }
        const float dot_q = fwe_warp_reduce_sum_xor_f32(dot_q_part);
        const float o_j = fwe_ieee_mul_f32(dot_q, q_scale);
        if (lane == 0u) {
            sm_o[j] = o_j;
        }
    }
    __syncthreads();

    if (warp == 0u) {
        glm_kda_warp0_out<CHUNKS>(
            out_gate_tok,
            norm_w,
            gated_out_tok,
            y_q8_1_tok,
            head,
            head_dim,
            rms_eps,
            lane,
            sm_o
        );
    }
}

template <u32 CHUNKS>
__device__ __forceinline__ void glm_kda_head_prefill_loop_cta(
    float* __restrict__ conv_slot,
    float* __restrict__ state_head,
    const float* __restrict__ q_proj,
    const float* __restrict__ k_proj,
    const float* __restrict__ v_proj,
    const float* __restrict__ f_proj,
    const float* __restrict__ beta_proj,
    const float* __restrict__ out_gate_proj,
    const float* __restrict__ q_conv_w,
    const float* __restrict__ k_conv_w,
    const float* __restrict__ v_conv_w,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ norm_w,
    float* __restrict__ gated_out,
    u8* __restrict__ y_q8_1_out,
    u32 head,
    u32 heads,
    u32 head_dim,
    u32 inner,
    u32 n_tokens,
    float gate_bound,
    float rms_eps,
    u32 lane,
    u32 warp,
    u32 n_warps,
    float* sm_q,
    float* sm_k,
    float* sm_v,
    float* sm_decay,
    float* sm_o,
    float* sm_scalars,
    float* sm_s_hi
) {
    if constexpr (CHUNKS <= 4u) {
        const u32 rows_per_warp = (head_dim + n_warps - 1u) / n_warps;
        if (rows_per_warp <= (GLM_KDA_REG_MAX_ROWS + GLM_KDA_SMEM_MAX_ROWS)) {
            float s_reg[GLM_KDA_REG_MAX_ROWS][CHUNKS];
            #pragma unroll
            for (u32 r_slot = 0u; r_slot < GLM_KDA_REG_MAX_ROWS; ++r_slot) {
                const u32 j = warp + r_slot * n_warps;
                if (j < head_dim) {
                    const float* s_row = state_head + (u64)j * (u64)head_dim;
                    #pragma unroll
                    for (u32 r = 0u; r < CHUNKS; ++r) {
                        const u32 i = r * FWE_WARP + lane;
                        s_reg[r_slot][r] = (i < head_dim) ? s_row[i] : 0.0f;
                    }
                } else {
                    #pragma unroll
                    for (u32 r = 0u; r < CHUNKS; ++r) {
                        s_reg[r_slot][r] = 0.0f;
                    }
                }
            }
            for (u32 hi_slot = 0u; hi_slot < GLM_KDA_SMEM_MAX_ROWS; ++hi_slot) {
                const u32 j = warp + (GLM_KDA_REG_MAX_ROWS + hi_slot) * n_warps;
                if (j >= head_dim) break;
                const float* s_row = state_head + (u64)j * (u64)head_dim;
                float* sm_row = sm_s_hi + (hi_slot * n_warps + warp) * GLM_KDA_ONCHIP_MAX_DIM;
                #pragma unroll
                for (u32 r = 0u; r < CHUNKS; ++r) {
                    const u32 i = r * FWE_WARP + lane;
                    if (i < head_dim) {
                        sm_row[i] = s_row[i];
                    }
                }
            }

            for (u32 tok = 0u; tok < n_tokens; ++tok) {
                const u64 tok_inner_off = (u64)tok * (u64)inner;
                const u64 tok_heads_off = (u64)tok * (u64)heads;
                if (warp == 0u) {
                    glm_kda_warp0_prep<CHUNKS>(
                        conv_slot,
                        q_proj + tok_inner_off,
                        k_proj + tok_inner_off,
                        v_proj + tok_inner_off,
                        f_proj + tok_inner_off,
                        beta_proj + tok_heads_off,
                        q_conv_w,
                        k_conv_w,
                        v_conv_w,
                        dt_bias,
                        ssm_a,
                        head,
                        head_dim,
                        inner,
                        gate_bound,
                        lane,
                        sm_q,
                        sm_k,
                        sm_v,
                        sm_decay,
                        sm_scalars
                    );
                }
                __syncthreads();

                const float beta_h = sm_scalars[0];
                const float q_scale = sm_scalars[1];
                float q_r[CHUNKS];
                float k_r[CHUNKS];
                float decay_r[CHUNKS];
                #pragma unroll
                for (u32 r = 0u; r < CHUNKS; ++r) {
                    const u32 i = r * FWE_WARP + lane;
                    if (i < head_dim) {
                        q_r[r] = sm_q[i];
                        k_r[r] = sm_k[i];
                        decay_r[r] = sm_decay[i];
                    } else {
                        q_r[r] = 0.0f;
                        k_r[r] = 0.0f;
                        decay_r[r] = 0.0f;
                    }
                }

                #pragma unroll
                for (u32 r_slot = 0u; r_slot < GLM_KDA_REG_MAX_ROWS; ++r_slot) {
                    const u32 j = warp + r_slot * n_warps;
                    if (j >= head_dim) break;
                    const float v_j = sm_v[j];

                    float s_tmp[CHUNKS];
                    float dot_k_part = 0.0f;
                    #pragma unroll
                    for (u32 r = 0u; r < CHUNKS; ++r) {
                        const u32 i = r * FWE_WARP + lane;
                        if (i < head_dim) {
                            const float s_val = fwe_ieee_mul_f32(s_reg[r_slot][r], decay_r[r]);
                            s_tmp[r] = s_val;
                            dot_k_part = fwe_fma_f32(s_val, k_r[r], dot_k_part);
                        } else {
                            s_tmp[r] = 0.0f;
                        }
                    }
                    const float dot_k = fwe_warp_reduce_sum_xor_f32(dot_k_part);
                    const float delta_j =
                        fwe_ieee_mul_f32(fwe_ieee_sub_f32(v_j, dot_k), beta_h);

                    float dot_q_part = 0.0f;
                    #pragma unroll
                    for (u32 r = 0u; r < CHUNKS; ++r) {
                        const u32 i = r * FWE_WARP + lane;
                        if (i < head_dim) {
                            const float s_new = fwe_fma_f32(k_r[r], delta_j, s_tmp[r]);
                            s_reg[r_slot][r] = s_new;
                            dot_q_part = fwe_fma_f32(s_new, q_r[r], dot_q_part);
                        }
                    }
                    const float dot_q = fwe_warp_reduce_sum_xor_f32(dot_q_part);
                    const float o_j = fwe_ieee_mul_f32(dot_q, q_scale);
                    if (lane == 0u) {
                        sm_o[j] = o_j;
                    }
                }

                for (u32 hi_slot = 0u; hi_slot < GLM_KDA_SMEM_MAX_ROWS; ++hi_slot) {
                    const u32 j = warp + (GLM_KDA_REG_MAX_ROWS + hi_slot) * n_warps;
                    if (j >= head_dim) break;
                    const float v_j = sm_v[j];
                    float* sm_row = sm_s_hi + (hi_slot * n_warps + warp) * GLM_KDA_ONCHIP_MAX_DIM;

                    float s_tmp[CHUNKS];
                    float dot_k_part = 0.0f;
                    #pragma unroll
                    for (u32 r = 0u; r < CHUNKS; ++r) {
                        const u32 i = r * FWE_WARP + lane;
                        if (i < head_dim) {
                            const float s_val = fwe_ieee_mul_f32(sm_row[i], decay_r[r]);
                            s_tmp[r] = s_val;
                            dot_k_part = fwe_fma_f32(s_val, k_r[r], dot_k_part);
                        } else {
                            s_tmp[r] = 0.0f;
                        }
                    }
                    const float dot_k = fwe_warp_reduce_sum_xor_f32(dot_k_part);
                    const float delta_j =
                        fwe_ieee_mul_f32(fwe_ieee_sub_f32(v_j, dot_k), beta_h);

                    float dot_q_part = 0.0f;
                    #pragma unroll
                    for (u32 r = 0u; r < CHUNKS; ++r) {
                        const u32 i = r * FWE_WARP + lane;
                        if (i < head_dim) {
                            const float s_new = fwe_fma_f32(k_r[r], delta_j, s_tmp[r]);
                            sm_row[i] = s_new;
                            dot_q_part = fwe_fma_f32(s_new, q_r[r], dot_q_part);
                        }
                    }
                    const float dot_q = fwe_warp_reduce_sum_xor_f32(dot_q_part);
                    const float o_j = fwe_ieee_mul_f32(dot_q, q_scale);
                    if (lane == 0u) {
                        sm_o[j] = o_j;
                    }
                }
                __syncthreads();

                if (warp == 0u) {
                    u8* y_q8_1_tok = (y_q8_1_out != nullptr)
                        ? (y_q8_1_out + (u64)tok * (u64)(inner / 32u) * 36ull)
                        : nullptr;
                    glm_kda_warp0_out<CHUNKS>(
                        out_gate_proj + tok_inner_off,
                        norm_w,
                        gated_out + tok_inner_off,
                        y_q8_1_tok,
                        head,
                        head_dim,
                        rms_eps,
                        lane,
                        sm_o
                    );
                }
                if (tok + 1u < n_tokens) {
                    __syncthreads();
                }
            }

            if (n_tokens > 0u) {
                #pragma unroll
                for (u32 r_slot = 0u; r_slot < GLM_KDA_REG_MAX_ROWS; ++r_slot) {
                    const u32 j = warp + r_slot * n_warps;
                    if (j >= head_dim) break;
                    float* s_row = state_head + (u64)j * (u64)head_dim;
                    #pragma unroll
                    for (u32 r = 0u; r < CHUNKS; ++r) {
                        const u32 i = r * FWE_WARP + lane;
                        if (i < head_dim) {
                            s_row[i] = s_reg[r_slot][r];
                        }
                    }
                }
                for (u32 hi_slot = 0u; hi_slot < GLM_KDA_SMEM_MAX_ROWS; ++hi_slot) {
                    const u32 j = warp + (GLM_KDA_REG_MAX_ROWS + hi_slot) * n_warps;
                    if (j >= head_dim) break;
                    float* s_row = state_head + (u64)j * (u64)head_dim;
                    const float* sm_row =
                        sm_s_hi + (hi_slot * n_warps + warp) * GLM_KDA_ONCHIP_MAX_DIM;
                    #pragma unroll
                    for (u32 r = 0u; r < CHUNKS; ++r) {
                        const u32 i = r * FWE_WARP + lane;
                        if (i < head_dim) {
                            s_row[i] = sm_row[i];
                        }
                    }
                }
            }
            return;
        }
    }

    for (u32 tok = 0u; tok < n_tokens; ++tok) {
        const u64 tok_inner_off = (u64)tok * (u64)inner;
        const u64 tok_heads_off = (u64)tok * (u64)heads;
        u8* y_q8_1_tok = (y_q8_1_out != nullptr)
            ? (y_q8_1_out + (u64)tok * (u64)(inner / 32u) * 36ull)
            : nullptr;
        glm_kda_head_token_step_cta<CHUNKS>(
            conv_slot,
            state_head,
            q_proj + tok_inner_off,
            k_proj + tok_inner_off,
            v_proj + tok_inner_off,
            f_proj + tok_inner_off,
            beta_proj + tok_heads_off,
            out_gate_proj + tok_inner_off,
            q_conv_w,
            k_conv_w,
            v_conv_w,
            dt_bias,
            ssm_a,
            norm_w,
            gated_out + tok_inner_off,
            y_q8_1_tok,
            head,
            head_dim,
            inner,
            gate_bound,
            rms_eps,
            lane,
            warp,
            n_warps,
            sm_q,
            sm_k,
            sm_v,
            sm_decay,
            sm_o,
            sm_scalars
        );
        if (tok + 1u < n_tokens) {
            __syncthreads();
        }
    }
}

#define GLM_KDA_DISPATCH_CHUNKS(HEAD_DIM, FN, ...) \
    do { \
        if ((HEAD_DIM) <= 32u) { \
            FN<1u>(__VA_ARGS__); \
        } else if ((HEAD_DIM) <= 64u) { \
            FN<2u>(__VA_ARGS__); \
        } else if ((HEAD_DIM) <= 128u) { \
            FN<4u>(__VA_ARGS__); \
        } else { \
            FN<8u>(__VA_ARGS__); \
        } \
    } while (0)

// Batched multi-sequence single-token decode (`ColumnPlan`).
//
// Launch: block=(32, warps_per_block, 1) (`1 <= warps_per_block <= 8`, e.g. 8),
//         grid=(k_cols * heads, 1, 1).
// Each CTA owns one `(col, head)` pair (`work_id = blockIdx.x`) and updates state slot
// `slot = slot_ids[col]` in `conv_arena` (`[n_slots][3][inner][3]`) and `state_arena`
// (`[n_slots][heads][head_dim][head_dim]`).
// Precondition (host-enforced): `slot_ids[0..k_cols]` must be pairwise distinct and strictly
// `< n_slots` so concurrent CTAs never race on the same slot state.
extern "C" __global__ __launch_bounds__(256) void fwe_glm_kda_step_batch(
    float* __restrict__ conv_arena,
    float* __restrict__ state_arena,
    const u32* __restrict__ slot_ids,
    const float* __restrict__ q_proj,
    const float* __restrict__ k_proj,
    const float* __restrict__ v_proj,
    const float* __restrict__ f_proj,
    const float* __restrict__ beta_proj,
    const float* __restrict__ out_gate_proj,
    const float* __restrict__ q_conv_w,
    const float* __restrict__ k_conv_w,
    const float* __restrict__ v_conv_w,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ norm_w,
    float* __restrict__ gated_out,
    u32 heads,
    u32 head_dim,
    u32 k_cols,
    float gate_bound,
    float rms_eps
) {
    if (blockDim.x != FWE_WARP || blockDim.y == 0u || blockDim.y > GLM_KDA_MAX_WARPS || blockDim.z != 1u) {
        return;
    }
    const u32 lane = threadIdx.x;
    const u32 warp = threadIdx.y;
    const u32 n_warps = blockDim.y;
    const u32 work_id = blockIdx.x;
    const u64 total_work = (u64)k_cols * (u64)heads;
    if ((u64)work_id >= total_work || heads == 0u || head_dim == 0u || head_dim > GLM_KDA_MAX_HEAD_DIM) {
        return;
    }

    __shared__ float sm_q[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_k[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_v[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_decay[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_o[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_scalars[2];

    const u32 col = work_id / heads;
    const u32 head = work_id - col * heads;
    const u32 slot = slot_ids[col];
    const u32 inner = heads * head_dim;

    const u64 conv_slot_stride = 3ull * (u64)inner * (u64)GLM_KDA_CONV_HISTORY;
    const u64 head_state_stride = (u64)head_dim * (u64)head_dim;
    const u64 state_slot_stride = (u64)heads * head_state_stride;

    float* conv_slot = conv_arena + (u64)slot * conv_slot_stride;
    float* state_head =
        state_arena + (u64)slot * state_slot_stride + (u64)head * head_state_stride;

    const u64 tok_inner_off = (u64)col * (u64)inner;
    const u64 tok_heads_off = (u64)col * (u64)heads;

    GLM_KDA_DISPATCH_CHUNKS(
        head_dim,
        glm_kda_head_token_step_cta,
        conv_slot,
        state_head,
        q_proj + tok_inner_off,
        k_proj + tok_inner_off,
        v_proj + tok_inner_off,
        f_proj + tok_inner_off,
        beta_proj + tok_heads_off,
        out_gate_proj + tok_inner_off,
        q_conv_w,
        k_conv_w,
        v_conv_w,
        dt_bias,
        ssm_a,
        norm_w,
        gated_out + tok_inner_off,
        nullptr,
        head,
        head_dim,
        inner,
        gate_bound,
        rms_eps,
        lane,
        warp,
        n_warps,
        sm_q,
        sm_k,
        sm_v,
        sm_decay,
        sm_o,
        sm_scalars
    );
}

// Batched multi-sequence single-token decode with fused register-level Q8_1 output quantization.
extern "C" __global__ __launch_bounds__(256) void fwe_glm_kda_step_batch_q8_1(
    float* __restrict__ conv_arena,
    float* __restrict__ state_arena,
    const u32* __restrict__ slot_ids,
    const float* __restrict__ q_proj,
    const float* __restrict__ k_proj,
    const float* __restrict__ v_proj,
    const float* __restrict__ f_proj,
    const float* __restrict__ beta_proj,
    const float* __restrict__ out_gate_proj,
    const float* __restrict__ q_conv_w,
    const float* __restrict__ k_conv_w,
    const float* __restrict__ v_conv_w,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ norm_w,
    float* __restrict__ gated_out,
    u8* __restrict__ y_q8_1_out,
    u32 heads,
    u32 head_dim,
    u32 k_cols,
    float gate_bound,
    float rms_eps
) {
    if (blockDim.x != FWE_WARP || blockDim.y == 0u || blockDim.y > GLM_KDA_MAX_WARPS || blockDim.z != 1u) {
        return;
    }
    const u32 lane = threadIdx.x;
    const u32 warp = threadIdx.y;
    const u32 n_warps = blockDim.y;
    const u32 work_id = blockIdx.x;
    const u64 total_work = (u64)k_cols * (u64)heads;
    if ((u64)work_id >= total_work || heads == 0u || head_dim == 0u || head_dim > GLM_KDA_MAX_HEAD_DIM) {
        return;
    }

    __shared__ float sm_q[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_k[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_v[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_decay[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_o[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_scalars[2];

    const u32 col = work_id / heads;
    const u32 head = work_id - col * heads;
    const u32 slot = slot_ids[col];
    const u32 inner = heads * head_dim;

    const u64 conv_slot_stride = 3ull * (u64)inner * (u64)GLM_KDA_CONV_HISTORY;
    const u64 head_state_stride = (u64)head_dim * (u64)head_dim;
    const u64 state_slot_stride = (u64)heads * head_state_stride;

    float* conv_slot = conv_arena + (u64)slot * conv_slot_stride;
    float* state_head =
        state_arena + (u64)slot * state_slot_stride + (u64)head * head_state_stride;

    const u64 tok_inner_off = (u64)col * (u64)inner;
    const u64 tok_heads_off = (u64)col * (u64)heads;
    u8* y_q8_1_tok = (y_q8_1_out != nullptr)
        ? (y_q8_1_out + (u64)col * (u64)(inner / 32u) * 36ull)
        : nullptr;

    GLM_KDA_DISPATCH_CHUNKS(
        head_dim,
        glm_kda_head_token_step_cta,
        conv_slot,
        state_head,
        q_proj + tok_inner_off,
        k_proj + tok_inner_off,
        v_proj + tok_inner_off,
        f_proj + tok_inner_off,
        beta_proj + tok_heads_off,
        out_gate_proj + tok_inner_off,
        q_conv_w,
        k_conv_w,
        v_conv_w,
        dt_bias,
        ssm_a,
        norm_w,
        gated_out + tok_inner_off,
        y_q8_1_tok,
        head,
        head_dim,
        inner,
        gate_bound,
        rms_eps,
        lane,
        warp,
        n_warps,
        sm_q,
        sm_k,
        sm_v,
        sm_decay,
        sm_o,
        sm_scalars
    );
}

// Multi-token sequence prefill on one sequence slot (`slot_id`).
//
// Launch: block=(32, warps_per_block, 1) (`1 <= warps_per_block <= 8`, e.g. 8 for on-chip
//         register + shared-memory `head_dim = 128` state), grid=(heads, 1, 1).
// Each CTA owns one `head` of `slot_id` (`head = blockIdx.x`), advancing its convolution windows
// and recurrent state `S` sequentially across `t = 0..n_tokens` through the exact same arithmetic
// order as `fwe_glm_kda_step_batch`.
extern "C" __global__ __launch_bounds__(256) void fwe_glm_kda_prefill_seq(
    float* __restrict__ conv_arena,
    float* __restrict__ state_arena,
    u32 slot_id,
    const float* __restrict__ q_proj,
    const float* __restrict__ k_proj,
    const float* __restrict__ v_proj,
    const float* __restrict__ f_proj,
    const float* __restrict__ beta_proj,
    const float* __restrict__ out_gate_proj,
    const float* __restrict__ q_conv_w,
    const float* __restrict__ k_conv_w,
    const float* __restrict__ v_conv_w,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ norm_w,
    float* __restrict__ gated_out,
    u32 heads,
    u32 head_dim,
    u32 n_tokens,
    float gate_bound,
    float rms_eps
) {
    if (blockDim.x != FWE_WARP || blockDim.y == 0u || blockDim.y > GLM_KDA_MAX_WARPS || blockDim.z != 1u) {
        return;
    }
    const u32 lane = threadIdx.x;
    const u32 warp = threadIdx.y;
    const u32 n_warps = blockDim.y;
    const u32 head = blockIdx.x;
    if (head >= heads || n_tokens == 0u || head_dim == 0u || head_dim > GLM_KDA_MAX_HEAD_DIM) {
        return;
    }

    __shared__ float sm_s_hi[GLM_KDA_SMEM_MAX_ROWS * GLM_KDA_MAX_WARPS * GLM_KDA_ONCHIP_MAX_DIM];
    __shared__ float sm_q[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_k[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_v[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_decay[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_o[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_scalars[2];

    const u32 inner = heads * head_dim;
    const u64 conv_slot_stride = 3ull * (u64)inner * (u64)GLM_KDA_CONV_HISTORY;
    const u64 head_state_stride = (u64)head_dim * (u64)head_dim;
    const u64 state_slot_stride = (u64)heads * head_state_stride;

    float* conv_slot = conv_arena + (u64)slot_id * conv_slot_stride;
    float* state_head =
        state_arena + (u64)slot_id * state_slot_stride + (u64)head * head_state_stride;

    GLM_KDA_DISPATCH_CHUNKS(
        head_dim,
        glm_kda_head_prefill_loop_cta,
        conv_slot,
        state_head,
        q_proj,
        k_proj,
        v_proj,
        f_proj,
        beta_proj,
        out_gate_proj,
        q_conv_w,
        k_conv_w,
        v_conv_w,
        dt_bias,
        ssm_a,
        norm_w,
        gated_out,
        nullptr,
        head,
        heads,
        head_dim,
        inner,
        n_tokens,
        gate_bound,
        rms_eps,
        lane,
        warp,
        n_warps,
        sm_q,
        sm_k,
        sm_v,
        sm_decay,
        sm_o,
        sm_scalars,
        sm_s_hi
    );
}

// Multi-token sequence prefill on one sequence slot (`slot_id`) with fused Q8_1 output.
extern "C" __global__ __launch_bounds__(256) void fwe_glm_kda_prefill_seq_q8_1(
    float* __restrict__ conv_arena,
    float* __restrict__ state_arena,
    u32 slot_id,
    const float* __restrict__ q_proj,
    const float* __restrict__ k_proj,
    const float* __restrict__ v_proj,
    const float* __restrict__ f_proj,
    const float* __restrict__ beta_proj,
    const float* __restrict__ out_gate_proj,
    const float* __restrict__ q_conv_w,
    const float* __restrict__ k_conv_w,
    const float* __restrict__ v_conv_w,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ norm_w,
    float* __restrict__ gated_out,
    u8* __restrict__ y_q8_1_out,
    u32 heads,
    u32 head_dim,
    u32 n_tokens,
    float gate_bound,
    float rms_eps
) {
    if (blockDim.x != FWE_WARP || blockDim.y == 0u || blockDim.y > GLM_KDA_MAX_WARPS || blockDim.z != 1u) {
        return;
    }
    const u32 lane = threadIdx.x;
    const u32 warp = threadIdx.y;
    const u32 n_warps = blockDim.y;
    const u32 head = blockIdx.x;
    if (head >= heads || n_tokens == 0u || head_dim == 0u || head_dim > GLM_KDA_MAX_HEAD_DIM) {
        return;
    }

    __shared__ float sm_s_hi[GLM_KDA_SMEM_MAX_ROWS * GLM_KDA_MAX_WARPS * GLM_KDA_ONCHIP_MAX_DIM];
    __shared__ float sm_q[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_k[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_v[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_decay[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_o[GLM_KDA_MAX_HEAD_DIM];
    __shared__ float sm_scalars[2];

    const u32 inner = heads * head_dim;
    const u64 conv_slot_stride = 3ull * (u64)inner * (u64)GLM_KDA_CONV_HISTORY;
    const u64 head_state_stride = (u64)head_dim * (u64)head_dim;
    const u64 state_slot_stride = (u64)heads * head_state_stride;

    float* conv_slot = conv_arena + (u64)slot_id * conv_slot_stride;
    float* state_head =
        state_arena + (u64)slot_id * state_slot_stride + (u64)head * head_state_stride;

    GLM_KDA_DISPATCH_CHUNKS(
        head_dim,
        glm_kda_head_prefill_loop_cta,
        conv_slot,
        state_head,
        q_proj,
        k_proj,
        v_proj,
        f_proj,
        beta_proj,
        out_gate_proj,
        q_conv_w,
        k_conv_w,
        v_conv_w,
        dt_bias,
        ssm_a,
        norm_w,
        gated_out,
        y_q8_1_out,
        head,
        heads,
        head_dim,
        inner,
        n_tokens,
        gate_bound,
        rms_eps,
        lane,
        warp,
        n_warps,
        sm_q,
        sm_k,
        sm_v,
        sm_decay,
        sm_o,
        sm_scalars,
        sm_s_hi
    );
}

// ---------- Parallel 3-Stage Single-Slot KDA Prefill (Barrier-Free, 0-Bit Exact) ----------

__device__ __forceinline__ float glm_kda_conv_silu_readonly_channel(
    const float* __restrict__ conv_proj,
    const float* __restrict__ proj,
    const float* __restrict__ w,
    u32 tok,
    u32 c,
    u32 inner
) {
    const float* win = conv_proj + (u64)c * (u64)GLM_KDA_CONV_HISTORY;
    float acc = 0.0f;
    #pragma unroll
    for (u32 m = 0u; m < GLM_KDA_CONV_KERNEL; ++m) {
        const u64 pos = (u64)tok + (u64)m;
        const float tap = (pos < 3ull)
            ? fwe_ldg(win + pos)
            : fwe_ldg(proj + (pos - 3ull) * (u64)inner + (u64)c);
        acc = fwe_ieee_add_f32(acc, fwe_ieee_mul_f32(tap, fwe_ldg(w + m)));
    }
    return glm_kda_silu(acc);
}

__device__ __forceinline__ void glm_kda_update_conv_window_seq(
    float* __restrict__ conv_proj_all,
    const float* __restrict__ proj,
    u32 c,
    u32 inner,
    u32 n_tokens
) {
    float* win = conv_proj_all + (u64)c * (u64)GLM_KDA_CONV_HISTORY;
    const u64 p0 = (u64)n_tokens + 0ull;
    const u64 p1 = (u64)n_tokens + 1ull;
    const u64 p2 = (u64)n_tokens + 2ull;
    const float nh0 = (p0 < 3ull) ? win[p0] : fwe_ldg(proj + (p0 - 3ull) * (u64)inner + (u64)c);
    const float nh1 = (p1 < 3ull) ? win[p1] : fwe_ldg(proj + (p1 - 3ull) * (u64)inner + (u64)c);
    const float nh2 = (p2 < 3ull) ? win[p2] : fwe_ldg(proj + (p2 - 3ull) * (u64)inner + (u64)c);
    win[0] = nh0;
    win[1] = nh1;
    win[2] = nh2;
}

template <u32 CHUNKS>
__device__ __forceinline__ void glm_kda_prefill_prep_warp(
    const float* __restrict__ conv_slot,
    const float* __restrict__ q_proj,
    const float* __restrict__ k_proj,
    const float* __restrict__ v_proj,
    const float* __restrict__ f_proj,
    const float* __restrict__ beta_proj,
    const float* __restrict__ q_conv_w,
    const float* __restrict__ k_conv_w,
    const float* __restrict__ v_conv_w,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ q_prep_out,
    float* __restrict__ k_prep_out,
    float* __restrict__ v_prep_out,
    float* __restrict__ decay_prep_out,
    float* __restrict__ beta_prep_out,
    u32 tok,
    u32 head,
    u32 heads,
    u32 head_dim,
    u32 inner,
    float gate_bound,
    u32 lane
) {
    const u64 conv_proj_stride = (u64)inner * (u64)GLM_KDA_CONV_HISTORY;
    const float* conv_q_all = conv_slot;
    const float* conv_k_all = conv_slot + conv_proj_stride;
    const float* conv_v_all = conv_slot + 2ull * conv_proj_stride;
    const u32 head_base = head * head_dim;
    const u64 tok_inner_off = (u64)tok * (u64)inner;
    const float* f_proj_tok = f_proj + tok_inner_off;
    float* q_prep_tok = q_prep_out + tok_inner_off;
    float* k_prep_tok = k_prep_out + tok_inner_off;
    float* v_prep_tok = v_prep_out + tok_inner_off;
    float* decay_prep_tok = decay_prep_out + tok_inner_off;
    const float ssm_a_h = fwe_ldg(ssm_a + head);

    float q_r[CHUNKS];
    float k_r[CHUNKS];
    float q_sq = 0.0f;
    float k_sq = 0.0f;

    #pragma unroll
    for (u32 r = 0u; r < CHUNKS; ++r) {
        const u32 i = r * FWE_WARP + lane;
        if (i < head_dim) {
            const u32 c = head_base + i;
            const u64 w_off = (u64)c * (u64)GLM_KDA_CONV_KERNEL;

            const float qc = glm_kda_conv_silu_readonly_channel(
                conv_q_all, q_proj, q_conv_w + w_off, tok, c, inner
            );
            const float kc = glm_kda_conv_silu_readonly_channel(
                conv_k_all, k_proj, k_conv_w + w_off, tok, c, inner
            );
            const float vc = glm_kda_conv_silu_readonly_channel(
                conv_v_all, v_proj, v_conv_w + w_off, tok, c, inner
            );

            q_r[r] = qc;
            k_r[r] = kc;
            v_prep_tok[c] = vc;
            q_sq = fwe_fma_f32(qc, qc, q_sq);
            k_sq = fwe_fma_f32(kc, kc, k_sq);

            const float t = fwe_ieee_mul_f32(
                fwe_ieee_add_f32(fwe_ldg(f_proj_tok + c), fwe_ldg(dt_bias + c)), ssm_a_h
            );
            const float g_c = fwe_ieee_mul_f32(glm_kda_sigmoid(-t), gate_bound);
            decay_prep_tok[c] = fwe_ieee_exp_f32(g_c);
        } else {
            q_r[r] = 0.0f;
            k_r[r] = 0.0f;
        }
    }

    const float q_sum_sq = fwe_warp_reduce_sum_xor_f32(q_sq);
    const float k_sum_sq = fwe_warp_reduce_sum_xor_f32(k_sq);
    const float l2_eps = glm_kda_l2_eps();
    const float q_inv = fwe_ieee_rsqrt_f32(fwe_ieee_add_f32(q_sum_sq, l2_eps));
    const float k_inv = fwe_ieee_rsqrt_f32(fwe_ieee_add_f32(k_sum_sq, l2_eps));

    #pragma unroll
    for (u32 r = 0u; r < CHUNKS; ++r) {
        const u32 i = r * FWE_WARP + lane;
        if (i < head_dim) {
            const u32 c = head_base + i;
            q_prep_tok[c] = fwe_ieee_mul_f32(q_r[r], q_inv);
            k_prep_tok[c] = fwe_ieee_mul_f32(k_r[r], k_inv);
        }
    }

    if (lane == 0u) {
        const u64 beta_off = (u64)tok * (u64)heads + (u64)head;
        beta_prep_out[beta_off] = glm_kda_sigmoid(fwe_ldg(beta_proj + beta_off));
    }
}

template <u32 CHUNKS>
__device__ __forceinline__ void glm_kda_prefill_recurrence_warp(
    float* __restrict__ conv_slot,
    float* __restrict__ state_head,
    const float* __restrict__ q_proj,
    const float* __restrict__ k_proj,
    const float* __restrict__ v_proj,
    const float* __restrict__ q_prep,
    const float* __restrict__ k_prep,
    const float* __restrict__ v_prep,
    const float* __restrict__ decay_prep,
    const float* __restrict__ beta_prep,
    float* __restrict__ o_out,
    u32 head,
    u32 heads,
    u32 head_dim,
    u32 inner,
    u32 n_tokens,
    u32 tile_y,
    u32 warp,
    u32 lane
) {
    const u32 head_base = head * head_dim;

    if (tile_y == 0u && warp == 0u) {
        const u64 conv_proj_stride = (u64)inner * (u64)GLM_KDA_CONV_HISTORY;
        float* conv_q_all = conv_slot;
        float* conv_k_all = conv_slot + conv_proj_stride;
        float* conv_v_all = conv_slot + 2ull * conv_proj_stride;
        #pragma unroll
        for (u32 r = 0u; r < CHUNKS; ++r) {
            const u32 i = r * FWE_WARP + lane;
            if (i < head_dim) {
                const u32 c = head_base + i;
                glm_kda_update_conv_window_seq(conv_q_all, q_proj, c, inner, n_tokens);
                glm_kda_update_conv_window_seq(conv_k_all, k_proj, c, inner, n_tokens);
                glm_kda_update_conv_window_seq(conv_v_all, v_proj, c, inner, n_tokens);
            }
        }
    }

    const u32 tile_row0 = tile_y * 16u;
    if (tile_row0 + warp >= head_dim) return;

    float s_reg[4][CHUNKS];
    #pragma unroll
    for (u32 r_slot = 0u; r_slot < 4u; ++r_slot) {
        const u32 j = tile_row0 + warp + 4u * r_slot;
        if (j < head_dim) {
            const float* s_row = state_head + (u64)j * (u64)head_dim;
            #pragma unroll
            for (u32 r = 0u; r < CHUNKS; ++r) {
                const u32 i = r * FWE_WARP + lane;
                s_reg[r_slot][r] = (i < head_dim) ? s_row[i] : 0.0f;
            }
        } else {
            #pragma unroll
            for (u32 r = 0u; r < CHUNKS; ++r) {
                s_reg[r_slot][r] = 0.0f;
            }
        }
    }

    const float q_scale = fwe_ieee_rsqrt_f32((float)head_dim);

    for (u32 tok = 0u; tok < n_tokens; ++tok) {
        const u64 tok_head_off = (u64)tok * (u64)inner + (u64)head_base;
        const float beta_h = fwe_ldg(beta_prep + (u64)tok * (u64)heads + (u64)head);

        float q_r[CHUNKS];
        float k_r[CHUNKS];
        float decay_r[CHUNKS];
        #pragma unroll
        for (u32 r = 0u; r < CHUNKS; ++r) {
            const u32 i = r * FWE_WARP + lane;
            if (i < head_dim) {
                q_r[r] = fwe_ldg(q_prep + tok_head_off + (u64)i);
                k_r[r] = fwe_ldg(k_prep + tok_head_off + (u64)i);
                decay_r[r] = fwe_ldg(decay_prep + tok_head_off + (u64)i);
            } else {
                q_r[r] = 0.0f;
                k_r[r] = 0.0f;
                decay_r[r] = 0.0f;
            }
        }

        #pragma unroll
        for (u32 r_slot = 0u; r_slot < 4u; ++r_slot) {
            const u32 j = tile_row0 + warp + 4u * r_slot;
            if (j >= head_dim) break;
            const float v_j = fwe_ldg(v_prep + tok_head_off + (u64)j);

            float s_tmp[CHUNKS];
            float dot_k_part = 0.0f;
            #pragma unroll
            for (u32 r = 0u; r < CHUNKS; ++r) {
                const u32 i = r * FWE_WARP + lane;
                if (i < head_dim) {
                    const float s_val = fwe_ieee_mul_f32(s_reg[r_slot][r], decay_r[r]);
                    s_tmp[r] = s_val;
                    dot_k_part = fwe_fma_f32(s_val, k_r[r], dot_k_part);
                } else {
                    s_tmp[r] = 0.0f;
                }
            }
            const float dot_k = fwe_warp_reduce_sum_xor_f32(dot_k_part);
            const float delta_j =
                fwe_ieee_mul_f32(fwe_ieee_sub_f32(v_j, dot_k), beta_h);

            float dot_q_part = 0.0f;
            #pragma unroll
            for (u32 r = 0u; r < CHUNKS; ++r) {
                const u32 i = r * FWE_WARP + lane;
                if (i < head_dim) {
                    const float s_new = fwe_fma_f32(k_r[r], delta_j, s_tmp[r]);
                    s_reg[r_slot][r] = s_new;
                    dot_q_part = fwe_fma_f32(s_new, q_r[r], dot_q_part);
                }
            }
            const float dot_q = fwe_warp_reduce_sum_xor_f32(dot_q_part);
            const float o_j = fwe_ieee_mul_f32(dot_q, q_scale);
            if (lane == 0u) {
                o_out[tok_head_off + (u64)j] = o_j;
            }
        }
    }

    #pragma unroll
    for (u32 r_slot = 0u; r_slot < 4u; ++r_slot) {
        const u32 j = tile_row0 + warp + 4u * r_slot;
        if (j >= head_dim) break;
        float* s_row = state_head + (u64)j * (u64)head_dim;
        #pragma unroll
        for (u32 r = 0u; r < CHUNKS; ++r) {
            const u32 i = r * FWE_WARP + lane;
            if (i < head_dim) {
                s_row[i] = s_reg[r_slot][r];
            }
        }
    }
}

// Launch: block = (32, blockDim.y, 1) (1 <= blockDim.y <= 4),
//         grid  = (ceil_div(n_tokens * heads, blockDim.y), 1, 1).
extern "C" __global__ __launch_bounds__(128) void fwe_glm_kda_prefill_prep(
    const float* __restrict__ conv_arena,
    u32 slot_id,
    const float* __restrict__ q_proj,
    const float* __restrict__ k_proj,
    const float* __restrict__ v_proj,
    const float* __restrict__ f_proj,
    const float* __restrict__ beta_proj,
    const float* __restrict__ q_conv_w,
    const float* __restrict__ k_conv_w,
    const float* __restrict__ v_conv_w,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ q_prep_out,
    float* __restrict__ k_prep_out,
    float* __restrict__ v_prep_out,
    float* __restrict__ decay_prep_out,
    float* __restrict__ beta_prep_out,
    u32 heads,
    u32 head_dim,
    u32 n_tokens,
    float gate_bound
) {
    if (blockDim.x != FWE_WARP || blockDim.y == 0u || blockDim.y > 4u || blockDim.z != 1u) {
        return;
    }
    if (heads == 0u || head_dim == 0u || head_dim > GLM_KDA_MAX_HEAD_DIM || n_tokens == 0u) {
        return;
    }
    const u64 work = (u64)blockIdx.x * (u64)blockDim.y + (u64)threadIdx.y;
    if (work >= (u64)n_tokens * (u64)heads) return;

    const u32 tok = (u32)(work / (u64)heads);
    const u32 head = (u32)(work - (u64)tok * (u64)heads);
    const u32 lane = threadIdx.x;
    const u32 inner = heads * head_dim;
    const u64 conv_slot_stride = 3ull * (u64)inner * (u64)GLM_KDA_CONV_HISTORY;
    const float* conv_slot = conv_arena + (u64)slot_id * conv_slot_stride;

    GLM_KDA_DISPATCH_CHUNKS(
        head_dim,
        glm_kda_prefill_prep_warp,
        conv_slot,
        q_proj,
        k_proj,
        v_proj,
        f_proj,
        beta_proj,
        q_conv_w,
        k_conv_w,
        v_conv_w,
        dt_bias,
        ssm_a,
        q_prep_out,
        k_prep_out,
        v_prep_out,
        decay_prep_out,
        beta_prep_out,
        tok,
        head,
        heads,
        head_dim,
        inner,
        gate_bound,
        lane
    );
}

// Launch: block = (32, 4, 1),
//         grid  = (heads, ceil_div(head_dim, 16), 1).
extern "C" __global__ __launch_bounds__(128) void fwe_glm_kda_prefill_recurrence(
    float* __restrict__ conv_arena,
    float* __restrict__ state_arena,
    u32 slot_id,
    const float* __restrict__ q_proj,
    const float* __restrict__ k_proj,
    const float* __restrict__ v_proj,
    const float* __restrict__ q_prep,
    const float* __restrict__ k_prep,
    const float* __restrict__ v_prep,
    const float* __restrict__ decay_prep,
    const float* __restrict__ beta_prep,
    float* __restrict__ o_out,
    u32 heads,
    u32 head_dim,
    u32 n_tokens
) {
    if (blockDim.x != FWE_WARP || blockDim.y != 4u || blockDim.z != 1u) {
        return;
    }
    const u32 head = blockIdx.x;
    if (head >= heads || n_tokens == 0u || head_dim == 0u || head_dim > GLM_KDA_MAX_HEAD_DIM) {
        return;
    }

    const u32 lane = threadIdx.x;
    const u32 warp = threadIdx.y;
    const u32 tile_y = blockIdx.y;
    const u32 inner = heads * head_dim;
    const u64 conv_slot_stride = 3ull * (u64)inner * (u64)GLM_KDA_CONV_HISTORY;
    const u64 head_state_stride = (u64)head_dim * (u64)head_dim;
    const u64 state_slot_stride = (u64)heads * head_state_stride;

    float* conv_slot = conv_arena + (u64)slot_id * conv_slot_stride;
    float* state_head =
        state_arena + (u64)slot_id * state_slot_stride + (u64)head * head_state_stride;

    GLM_KDA_DISPATCH_CHUNKS(
        head_dim,
        glm_kda_prefill_recurrence_warp,
        conv_slot,
        state_head,
        q_proj,
        k_proj,
        v_proj,
        q_prep,
        k_prep,
        v_prep,
        decay_prep,
        beta_prep,
        o_out,
        head,
        heads,
        head_dim,
        inner,
        n_tokens,
        tile_y,
        warp,
        lane
    );
}

// Launch: block = (32, blockDim.y, 1) (1 <= blockDim.y <= 4),
//         grid  = (ceil_div(n_tokens * heads, blockDim.y), 1, 1).
extern "C" __global__ __launch_bounds__(128) void fwe_glm_kda_prefill_out_q8_1(
    const float* __restrict__ o_in,
    const float* __restrict__ out_gate_proj,
    const float* __restrict__ norm_w,
    float* __restrict__ gated_out,
    u8* __restrict__ y_q8_1_out,
    u32 heads,
    u32 head_dim,
    u32 n_tokens,
    float rms_eps,
    u32 write_q8_1
) {
    if (blockDim.x != FWE_WARP || blockDim.y == 0u || blockDim.y > 4u || blockDim.z != 1u) {
        return;
    }
    if (heads == 0u || head_dim == 0u || head_dim > GLM_KDA_MAX_HEAD_DIM || n_tokens == 0u) {
        return;
    }
    const u64 work = (u64)blockIdx.x * (u64)blockDim.y + (u64)threadIdx.y;
    if (work >= (u64)n_tokens * (u64)heads) return;

    const u32 tok = (u32)(work / (u64)heads);
    const u32 head = (u32)(work - (u64)tok * (u64)heads);
    const u32 lane = threadIdx.x;
    const u32 inner = heads * head_dim;
    const u64 tok_inner_off = (u64)tok * (u64)inner;
    const float* o_head = o_in + tok_inner_off + (u64)(head * head_dim);
    u8* y_q8_1_tok = (write_q8_1 != 0u && y_q8_1_out != nullptr)
        ? (y_q8_1_out + (u64)tok * (u64)(inner / 32u) * 36ull)
        : nullptr;

    GLM_KDA_DISPATCH_CHUNKS(
        head_dim,
        glm_kda_warp0_out,
        out_gate_proj + tok_inner_off,
        norm_w,
        gated_out + tok_inner_off,
        y_q8_1_tok,
        head,
        head_dim,
        rms_eps,
        lane,
        o_head
    );
}
