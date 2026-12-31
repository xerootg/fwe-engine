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
// Every `(column, head)` (decode) or `head` (prefill) runs in one 32-lane warp with zero shared
// memory and coalesced single-read / single-write access to `S`. Inactive lanes (`lane >= head_dim`
// when `head_dim < 32`) contribute `+0.0f` to the 32-lane xor butterfly reduction.

#define GLM_KDA_CONV_HISTORY 3u
#define GLM_KDA_CONV_KERNEL 4u
#define GLM_KDA_MAX_HEAD_DIM 256u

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
__device__ __forceinline__ void glm_kda_head_token_step(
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
    u32 head,
    u32 head_dim,
    u32 inner,
    float gate_bound,
    float rms_eps,
    u32 lane
) {
    const u64 conv_proj_stride = (u64)inner * (u64)GLM_KDA_CONV_HISTORY;
    float* conv_q_all = conv_slot;
    float* conv_k_all = conv_slot + conv_proj_stride;
    float* conv_v_all = conv_slot + 2ull * conv_proj_stride;
    const u32 head_base = head * head_dim;
    const float ssm_a_h = ssm_a[head];

    float q_r[CHUNKS];
    float k_r[CHUNKS];
    float v_r[CHUNKS];
    float decay_r[CHUNKS];
    float o_r[CHUNKS];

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
            v_r[r] = vc;
            q_sq = fwe_fma_f32(qc, qc, q_sq);
            k_sq = fwe_fma_f32(kc, kc, k_sq);

            const float t = fwe_ieee_mul_f32(
                fwe_ieee_add_f32(f_proj_tok[c], dt_bias[c]), ssm_a_h
            );
            const float g_c = fwe_ieee_mul_f32(glm_kda_sigmoid(-t), gate_bound);
            decay_r[r] = fwe_ieee_exp_f32(g_c);
        } else {
            q_r[r] = 0.0f;
            k_r[r] = 0.0f;
            v_r[r] = 0.0f;
            decay_r[r] = 0.0f;
        }
        o_r[r] = 0.0f;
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
            q_r[r] = fwe_ieee_mul_f32(q_r[r], q_inv);
            k_r[r] = fwe_ieee_mul_f32(k_r[r], k_inv);
        }
    }

    // 3. Per-head beta sigmoid and query scale.
    const float beta_h = glm_kda_sigmoid(beta_proj_tok[head]);
    const float q_scale = fwe_ieee_rsqrt_f32((float)head_dim);

    // 4. Value-channel major recurrent delta rule: S[j][0..head_dim].
    float o_sq = 0.0f;
    for (u32 rc = 0u; rc < CHUNKS; ++rc) {
        const u32 j_base = rc * FWE_WARP;
        if (j_base >= head_dim) break;
        const u32 j_count = (head_dim - j_base < FWE_WARP) ? (head_dim - j_base) : FWE_WARP;
        for (u32 jl = 0u; jl < j_count; ++jl) {
            const u32 j = j_base + jl;
            const float v_j = fwe_shfl_sync(FWE_FULL_MASK, v_r[rc], (int)jl);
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
            if (lane == jl) {
                o_r[rc] = o_j;
                o_sq = fwe_fma_f32(o_j, o_j, o_sq);
            }
        }
    }

    // 5. Per-head output RMSNorm + sigmoid output gate.
    const float o_sum_sq = fwe_warp_reduce_sum_xor_f32(o_sq);
    const float inv_d = fwe_ieee_rcp_f32((float)head_dim);
    const float mean = fwe_ieee_mul_f32(o_sum_sq, inv_d);
    const float inv_rms = fwe_ieee_rsqrt_f32(fwe_ieee_add_f32(mean, rms_eps));

    #pragma unroll
    for (u32 r = 0u; r < CHUNKS; ++r) {
        const u32 i = r * FWE_WARP + lane;
        if (i < head_dim) {
            const u32 c = head_base + i;
            const float normed = fwe_ieee_mul_f32(fwe_ieee_mul_f32(o_r[r], inv_rms), norm_w[i]);
            const float sig_z = glm_kda_sigmoid(out_gate_tok[c]);
            gated_out_tok[c] = fwe_ieee_mul_f32(normed, sig_z);
        }
    }
}

template <u32 CHUNKS>
__device__ __forceinline__ void glm_kda_head_prefill_loop(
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
    u32 head,
    u32 heads,
    u32 head_dim,
    u32 inner,
    u32 n_tokens,
    float gate_bound,
    float rms_eps,
    u32 lane
) {
    for (u32 tok = 0u; tok < n_tokens; ++tok) {
        const u64 tok_inner_off = (u64)tok * (u64)inner;
        const u64 tok_heads_off = (u64)tok * (u64)heads;
        glm_kda_head_token_step<CHUNKS>(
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
            head,
            head_dim,
            inner,
            gate_bound,
            rms_eps,
            lane
        );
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
// Launch: block=(32, warps_per_block, 1), grid=(ceil(k_cols * heads / warps_per_block), 1, 1).
// Each warp owns one `(col, head)` pair and updates state slot `slot = slot_ids[col]` in
// `conv_arena` (`[n_slots][3][inner][3]`) and `state_arena` (`[n_slots][heads][head_dim][head_dim]`).
// Precondition (host-enforced): `slot_ids[0..k_cols]` must be pairwise distinct and strictly
// `< n_slots` so concurrent warps never race on the same slot state.
extern "C" __global__ void fwe_glm_kda_step_batch(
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
    const u32 lane = threadIdx.x;
    const u32 work_id = blockIdx.x * blockDim.y + threadIdx.y;
    const u64 total_work = (u64)k_cols * (u64)heads;
    if ((u64)work_id >= total_work || heads == 0u || head_dim == 0u || head_dim > GLM_KDA_MAX_HEAD_DIM) {
        return;
    }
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
        glm_kda_head_token_step,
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
        head,
        head_dim,
        inner,
        gate_bound,
        rms_eps,
        lane
    );
}

// Multi-token sequence prefill on one sequence slot (`slot_id`).
//
// Launch: block=(32, warps_per_block, 1), grid=(ceil(heads / warps_per_block), 1, 1).
// Each warp owns one `head` of `slot_id`, advancing its convolution windows and recurrent state
// `S` sequentially across `t = 0..n_tokens` through the exact same per-token path as
// `fwe_glm_kda_step_batch`.
extern "C" __global__ void fwe_glm_kda_prefill_seq(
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
    const u32 lane = threadIdx.x;
    const u32 head = blockIdx.x * blockDim.y + threadIdx.y;
    if (head >= heads || n_tokens == 0u || head_dim == 0u || head_dim > GLM_KDA_MAX_HEAD_DIM) {
        return;
    }
    const u32 inner = heads * head_dim;
    const u64 conv_slot_stride = 3ull * (u64)inner * (u64)GLM_KDA_CONV_HISTORY;
    const u64 head_state_stride = (u64)head_dim * (u64)head_dim;
    const u64 state_slot_stride = (u64)heads * head_state_stride;

    float* conv_slot = conv_arena + (u64)slot_id * conv_slot_stride;
    float* state_head =
        state_arena + (u64)slot_id * state_slot_stride + (u64)head * head_state_stride;

    GLM_KDA_DISPATCH_CHUNKS(
        head_dim,
        glm_kda_head_prefill_loop,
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
        head,
        heads,
        head_dim,
        inner,
        n_tokens,
        gate_bound,
        rms_eps,
        lane
    );
}
