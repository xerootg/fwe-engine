// Shared `IeeeLane32` (`ieee-lane32@v1`) device kernels for GLM-5.3-Flash small operations,
// 4-stream `McHyperConnection` (Sinkhorn), and `Glm5Router` / MoE accumulation.
//
// Zero external `#include` headers and zero raw `+`, `-`, `*`, `/` on `float`: every arithmetic
// site executes strictly through `fwe_ieee_{add,sub,mul,max,rcp,exp,rsqrt}_f32`, `fwe_fma_f32`,
// and 32-lane xor butterfly shuffles so CUDA (`NVRTC`), HIP (`hipRTC`), and host Rust
// (`fwe_core::ieee_glm5_ops`) produce identical IEEE-754 binary32 bits on every element.

static constexpr u32 GLM_HC_STREAMS = 4u;
static constexpr u32 GLM_HC_MIX = 24u;
static constexpr u32 GLM_ROUTER_MAX_EXPERTS = 512u;
static constexpr u32 GLM_ROUTER_MAX_TOP_K = 16u;
static constexpr u32 GLM_ROUTER_SLOTS_PER_LANE = GLM_ROUTER_MAX_EXPERTS / FWE_WARP;

__device__ __forceinline__ float glm_sigmoid_f32(float x) {
    return fwe_ieee_rcp_f32(fwe_ieee_add_f32(1.0f, fwe_ieee_exp_f32(-x)));
}

__device__ __forceinline__ float glm_silu_f32(float x) {
    return fwe_ieee_mul_f32(x, glm_sigmoid_f32(x));
}

__device__ __forceinline__ i8 glm_small_ieee_round_ties_even_i8(float v) {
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

__device__ __forceinline__ void glm_quantize_q8_1_warp(float v, u8* dst_block, u32 lane) {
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
            q = glm_small_ieee_round_ties_even_i8(
                fwe_ieee_mul_f32(fwe_ieee_mul_f32(v, prescale), inv_d)
            );
        } else {
            const float inv_d = fwe_ieee_rcp_f32(d);
            q = glm_small_ieee_round_ties_even_i8(fwe_ieee_mul_f32(v, inv_d));
        }
    }
    dst_block[4u + lane] = (u8)q;
}

__device__ __forceinline__ float glm_sum_squares_row_f32(
    const float* __restrict__ x_row,
    u32 n,
    u32 lane
) {
    float acc = 0.0f;
    for (u32 i = lane; i < n; i += FWE_WARP) {
        const float v = fwe_ldg(x_row + i);
        acc = fwe_fma_f32(v, v, acc);
    }
    return fwe_warp_reduce_sum_xor_f32(acc);
}

// ---------- RMSNorm (unweighted & weighted): one 32-lane warp per row (`n_rows >= 1`) ----------

template <bool WEIGHTED>
__device__ __forceinline__ void glm_rms_norm_impl(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    u32 n,
    u32 n_rows,
    float eps
) {
    const u64 row = (u64)blockIdx.x * (u64)blockDim.y + (u64)threadIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= (u64)n_rows || n == 0u) return;

    const u64 base = row * (u64)n;
    const float* x_row = x + base;
    float* out_row = out + base;

    const float sum_sq = glm_sum_squares_row_f32(x_row, n, lane);
    const float inv_n = fwe_ieee_rcp_f32((float)n);
    const float mean = fwe_ieee_mul_f32(sum_sq, inv_n);
    const float scale = fwe_ieee_rsqrt_f32(fwe_ieee_add_f32(mean, eps));

    for (u32 i = lane; i < n; i += FWE_WARP) {
        float v = fwe_ieee_mul_f32(fwe_ldg(x_row + i), scale);
        if (WEIGHTED) {
            v = fwe_ieee_mul_f32(v, fwe_ldg(weight + i));
        }
        out_row[i] = v;
    }
}

extern "C" __global__ void fwe_glm_rms_norm_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    u32 n,
    u32 n_rows,
    float eps
) {
    glm_rms_norm_impl<false>(x, nullptr, out, n, n_rows, eps);
}

extern "C" __global__ void fwe_glm_rms_norm_weighted_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    u32 n,
    u32 n_rows,
    float eps
) {
    glm_rms_norm_impl<true>(x, weight, out, n, n_rows, eps);
}

// ---------- KDA per-head L2 norm (`x / sqrt(sum(x^2) + eps)`): one warp per row ----------

extern "C" __global__ void fwe_glm_l2_norm_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    u32 n,
    u32 n_rows,
    float eps
) {
    const u64 row = (u64)blockIdx.x * (u64)blockDim.y + (u64)threadIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= (u64)n_rows || n == 0u) return;

    const u64 base = row * (u64)n;
    const float* x_row = x + base;
    float* out_row = out + base;

    const float sum_sq = glm_sum_squares_row_f32(x_row, n, lane);
    const float scale = fwe_ieee_rsqrt_f32(fwe_ieee_add_f32(sum_sq, eps));

    for (u32 i = lane; i < n; i += FWE_WARP) {
        out_row[i] = fwe_ieee_mul_f32(fwe_ldg(x_row + i), scale);
    }
}

// ---------- LayerNorm (plain & affine weight+bias): one 32-lane warp per row ----------

template <bool AFFINE>
__device__ __forceinline__ void glm_layer_norm_impl(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    u32 n,
    u32 n_rows,
    float eps
) {
    const u64 row = (u64)blockIdx.x * (u64)blockDim.y + (u64)threadIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= (u64)n_rows || n == 0u) return;

    const u64 base = row * (u64)n;
    const float* x_row = x + base;
    float* out_row = out + base;

    float lane_sum = 0.0f;
    for (u32 i = lane; i < n; i += FWE_WARP) {
        lane_sum = fwe_ieee_add_f32(lane_sum, fwe_ldg(x_row + i));
    }
    const float sum = fwe_warp_reduce_sum_xor_f32(lane_sum);
    const float inv_n = fwe_ieee_rcp_f32((float)n);
    const float mean = fwe_ieee_mul_f32(sum, inv_n);

    float lane_var = 0.0f;
    for (u32 i = lane; i < n; i += FWE_WARP) {
        const float d = fwe_ieee_sub_f32(fwe_ldg(x_row + i), mean);
        lane_var = fwe_fma_f32(d, d, lane_var);
    }
    const float sum_var = fwe_warp_reduce_sum_xor_f32(lane_var);
    const float var = fwe_ieee_mul_f32(sum_var, inv_n);
    const float scale = fwe_ieee_rsqrt_f32(fwe_ieee_add_f32(var, eps));

    for (u32 i = lane; i < n; i += FWE_WARP) {
        const float d = fwe_ieee_sub_f32(fwe_ldg(x_row + i), mean);
        float v = fwe_ieee_mul_f32(d, scale);
        if (AFFINE) {
            v = fwe_ieee_mul_f32(v, fwe_ldg(weight + i));
            v = fwe_ieee_add_f32(v, fwe_ldg(bias + i));
        }
        out_row[i] = v;
    }
}

extern "C" __global__ void fwe_glm_layer_norm_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    u32 n,
    u32 n_rows,
    float eps
) {
    glm_layer_norm_impl<false>(x, nullptr, nullptr, out, n, n_rows, eps);
}

extern "C" __global__ void fwe_glm_layer_norm_affine_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    u32 n,
    u32 n_rows,
    float eps
) {
    glm_layer_norm_impl<true>(x, weight, bias, out, n, n_rows, eps);
}

// ---------- Elementwise sigmoid, SiLU, and clamped SwiGLU (batched `cols >= 1`) ----------

extern "C" __global__ void fwe_glm_sigmoid_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    u32 n,
    u32 cols
) {
    const u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    const u64 total = (u64)n * (u64)cols;
    if (idx >= total) return;
    out[idx] = glm_sigmoid_f32(fwe_ldg(x + idx));
}

extern "C" __global__ void fwe_glm_silu_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    u32 n,
    u32 cols
) {
    const u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    const u64 total = (u64)n * (u64)cols;
    if (idx >= total) return;
    out[idx] = glm_silu_f32(fwe_ldg(x + idx));
}

extern "C" __global__ void fwe_glm_swiglu_clamp_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    u32 inter,
    u32 cols,
    float limit
) {
    const u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    const u64 total = (u64)inter * (u64)cols;
    if (idx >= total) return;

    const float g_in = fwe_ldg(gate + idx);
    const float u_in = fwe_ldg(up + idx);
    const float neg_limit = -limit;
    const float g = (limit < g_in) ? limit : g_in;
    const float u = (u_in < neg_limit) ? neg_limit : ((limit < u_in) ? limit : u_in);
    out[idx] = fwe_ieee_mul_f32(glm_silu_f32(g), u);
}

// ---------- Row-wise Softmax: one 32-lane warp per row (`n_rows >= 1`) ----------

extern "C" __global__ void fwe_glm_softmax_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    u32 n,
    u32 n_rows
) {
    const u64 row = (u64)blockIdx.x * (u64)blockDim.y + (u64)threadIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= (u64)n_rows || n == 0u) return;

    const u64 base = row * (u64)n;
    const float* x_row = x + base;
    float* out_row = out + base;

    float lane_max = fwe_uint_as_float(0xff800000u);
    for (u32 i = lane; i < n; i += FWE_WARP) {
        lane_max = fwe_ieee_max_f32(lane_max, fwe_ldg(x_row + i));
    }
    const float max_v = fwe_warp_reduce_max_xor_f32(lane_max);

    float lane_sum = 0.0f;
    for (u32 i = lane; i < n; i += FWE_WARP) {
        const float e = fwe_ieee_exp_f32(fwe_ieee_sub_f32(fwe_ldg(x_row + i), max_v));
        out_row[i] = e;
        lane_sum = fwe_ieee_add_f32(lane_sum, e);
    }
    const float sum = fwe_warp_reduce_sum_xor_f32(lane_sum);
    const float inv_sum = fwe_ieee_rcp_f32(sum);

    for (u32 i = lane; i < n; i += FWE_WARP) {
        out_row[i] = fwe_ieee_mul_f32(out_row[i], inv_sum);
    }
}

// ---------- 4-Stream McHyperConnection (embed, Sinkhorn coefficients, collapse, combine, mean) ----------

extern "C" __global__ void fwe_glm_hc_embed_f32(
    const float* __restrict__ embedding,
    float* __restrict__ streams,
    u32 hidden,
    u32 cols
) {
    const u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    const u64 total = (u64)hidden * (u64)cols;
    if (idx >= total) return;

    const u64 col = idx / (u64)hidden;
    const u64 elem = idx - col * (u64)hidden;
    const float v = fwe_ldg(embedding + idx);
    const u64 col_base = col * (u64)GLM_HC_STREAMS * (u64)hidden;
    #pragma unroll
    for (u32 s = 0u; s < GLM_HC_STREAMS; ++s) {
        streams[col_base + (u64)s * (u64)hidden + elem] = v;
    }
}

__device__ __forceinline__ void glm_sinkhorn_norm_cols(
    float (&comb)[GLM_HC_STREAMS][GLM_HC_STREAMS],
    float hc_eps
) {
    #pragma unroll
    for (u32 d = 0u; d < GLM_HC_STREAMS; ++d) {
        float sum = hc_eps;
        #pragma unroll
        for (u32 s = 0u; s < GLM_HC_STREAMS; ++s) {
            sum = fwe_ieee_add_f32(sum, comb[s][d]);
        }
        const float inv = fwe_ieee_rcp_f32(sum);
        #pragma unroll
        for (u32 s = 0u; s < GLM_HC_STREAMS; ++s) {
            comb[s][d] = fwe_ieee_mul_f32(comb[s][d], inv);
        }
    }
}

__device__ __forceinline__ void glm_sinkhorn_norm_rows(
    float (&comb)[GLM_HC_STREAMS][GLM_HC_STREAMS],
    float hc_eps
) {
    #pragma unroll
    for (u32 s = 0u; s < GLM_HC_STREAMS; ++s) {
        float sum = hc_eps;
        #pragma unroll
        for (u32 d = 0u; d < GLM_HC_STREAMS; ++d) {
            sum = fwe_ieee_add_f32(sum, comb[s][d]);
        }
        const float inv = fwe_ieee_rcp_f32(sum);
        #pragma unroll
        for (u32 d = 0u; d < GLM_HC_STREAMS; ++d) {
            comb[s][d] = fwe_ieee_mul_f32(comb[s][d], inv);
        }
    }
}

__device__ __forceinline__ float glm_sinkhorn_warp_norm_cols(
    float val,
    float hc_eps,
    u32 col_d
) {
    const float v0 = fwe_shfl_sync(FWE_FULL_MASK, val, (int)(0u + col_d));
    const float v1 = fwe_shfl_sync(FWE_FULL_MASK, val, (int)(4u + col_d));
    const float v2 = fwe_shfl_sync(FWE_FULL_MASK, val, (int)(8u + col_d));
    const float v3 = fwe_shfl_sync(FWE_FULL_MASK, val, (int)(12u + col_d));
    float sum = hc_eps;
    sum = fwe_ieee_add_f32(sum, v0);
    sum = fwe_ieee_add_f32(sum, v1);
    sum = fwe_ieee_add_f32(sum, v2);
    sum = fwe_ieee_add_f32(sum, v3);
    const float inv = fwe_ieee_rcp_f32(sum);
    return fwe_ieee_mul_f32(val, inv);
}

__device__ __forceinline__ float glm_sinkhorn_warp_norm_rows(
    float val,
    float hc_eps,
    u32 row_base4
) {
    const float v0 = fwe_shfl_sync(FWE_FULL_MASK, val, (int)(row_base4 + 0u));
    const float v1 = fwe_shfl_sync(FWE_FULL_MASK, val, (int)(row_base4 + 1u));
    const float v2 = fwe_shfl_sync(FWE_FULL_MASK, val, (int)(row_base4 + 2u));
    const float v3 = fwe_shfl_sync(FWE_FULL_MASK, val, (int)(row_base4 + 3u));
    float sum = hc_eps;
    sum = fwe_ieee_add_f32(sum, v0);
    sum = fwe_ieee_add_f32(sum, v1);
    sum = fwe_ieee_add_f32(sum, v2);
    sum = fwe_ieee_add_f32(sum, v3);
    const float inv = fwe_ieee_rcp_f32(sum);
    return fwe_ieee_mul_f32(val, inv);
}

// Warp-parallel 4-stream mHC Sinkhorn coefficient computation executed by all 32 lanes of a warp.
// Computes all 24 exponentials in one warp-wide `fwe_ieee_exp_f32`, all 12 reciprocals in one
// warp-wide `fwe_ieee_rcp_f32`, and all 4x4 Sinkhorn column/row normalizations in parallel via
// warp-uniform shuffles, matching `glm_hc_coefficients_col_f32` bit-for-bit.
__device__ __forceinline__ void glm_hc_coefficients_warp_f32(
    const float* __restrict__ m_col,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    float* pre_col,
    float* post_col,
    float* comb_col,
    float hc_eps,
    u32 sinkhorn_iterations,
    u32 lane
) {
    const float s0 = fwe_ldg(scale + 0);
    const float s1 = fwe_ldg(scale + 1);
    const float s2 = fwe_ldg(scale + 2);

    float lane_val = 0.0f;
    if (lane < GLM_HC_STREAMS) {
        lane_val = fwe_ieee_add_f32(
            fwe_ieee_mul_f32(fwe_ldg(m_col + lane), s0),
            fwe_ldg(base + lane)
        );
    } else if (lane < 2u * GLM_HC_STREAMS) {
        lane_val = fwe_ieee_add_f32(
            fwe_ieee_mul_f32(fwe_ldg(m_col + lane), s1),
            fwe_ldg(base + lane)
        );
    } else if (lane < GLM_HC_MIX) {
        lane_val = fwe_fma_f32(fwe_ldg(m_col + lane), s2, fwe_ldg(base + lane));
    }

    const u32 comb_row = (lane >= 8u && lane < GLM_HC_MIX) ? ((lane - 8u) >> 2u) : 0u;
    const u32 row_base = 8u + (comb_row << 2u);
    const float c0 = fwe_shfl_sync(FWE_FULL_MASK, lane_val, (int)(row_base + 0u));
    const float c1 = fwe_shfl_sync(FWE_FULL_MASK, lane_val, (int)(row_base + 1u));
    const float c2 = fwe_shfl_sync(FWE_FULL_MASK, lane_val, (int)(row_base + 2u));
    const float c3 = fwe_shfl_sync(FWE_FULL_MASK, lane_val, (int)(row_base + 3u));

    float max_v = fwe_uint_as_float(0xff800000u);
    max_v = fwe_ieee_max_f32(max_v, c0);
    max_v = fwe_ieee_max_f32(max_v, c1);
    max_v = fwe_ieee_max_f32(max_v, c2);
    max_v = fwe_ieee_max_f32(max_v, c3);

    float exp_arg = 0.0f;
    if (lane < 2u * GLM_HC_STREAMS) {
        exp_arg = -lane_val;
    } else if (lane < GLM_HC_MIX) {
        exp_arg = fwe_ieee_sub_f32(lane_val, max_v);
    }
    const float exp_val = fwe_ieee_exp_f32(exp_arg);

    const float e0 = fwe_shfl_sync(FWE_FULL_MASK, exp_val, (int)(row_base + 0u));
    const float e1 = fwe_shfl_sync(FWE_FULL_MASK, exp_val, (int)(row_base + 1u));
    const float e2 = fwe_shfl_sync(FWE_FULL_MASK, exp_val, (int)(row_base + 2u));
    const float e3 = fwe_shfl_sync(FWE_FULL_MASK, exp_val, (int)(row_base + 3u));

    float rcp_arg = 1.0f;
    if (lane < 2u * GLM_HC_STREAMS) {
        rcp_arg = fwe_ieee_add_f32(1.0f, exp_val);
    } else if (lane < GLM_HC_MIX) {
        float sum = 0.0f;
        sum = fwe_ieee_add_f32(sum, e0);
        sum = fwe_ieee_add_f32(sum, e1);
        sum = fwe_ieee_add_f32(sum, e2);
        sum = fwe_ieee_add_f32(sum, e3);
        rcp_arg = sum;
    }
    const float rcp_val = fwe_ieee_rcp_f32(rcp_arg);

    if (lane < GLM_HC_STREAMS) {
        pre_col[lane] = fwe_ieee_add_f32(rcp_val, hc_eps);
    } else if (lane < 2u * GLM_HC_STREAMS) {
        post_col[lane - GLM_HC_STREAMS] = fwe_ieee_mul_f32(2.0f, rcp_val);
    }
    const float comb_init = fwe_fma_f32(exp_val, rcp_val, hc_eps);

    float val = fwe_shfl_sync(FWE_FULL_MASK, comb_init, (int)(8u + (lane & 15u)));
    const u32 col_d = lane & 3u;
    const u32 row_base4 = lane & 12u;

    val = glm_sinkhorn_warp_norm_cols(val, hc_eps, col_d);
    for (u32 it = 1u; it < sinkhorn_iterations; ++it) {
        val = glm_sinkhorn_warp_norm_rows(val, hc_eps, row_base4);
        val = glm_sinkhorn_warp_norm_cols(val, hc_eps, col_d);
    }

    if (lane < GLM_HC_STREAMS * GLM_HC_STREAMS) {
        comb_col[lane] = val;
    }
}

__device__ __forceinline__ void glm_hc_coefficients_col_f32(
    const float* __restrict__ m_col,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    float* pre_col,
    float* post_col,
    float* comb_col,
    float hc_eps,
    u32 sinkhorn_iterations
) {
    const float s0 = fwe_ldg(scale + 0);
    const float s1 = fwe_ldg(scale + 1);
    const float s2 = fwe_ldg(scale + 2);

    #pragma unroll
    for (u32 i = 0u; i < GLM_HC_STREAMS; ++i) {
        const float aff_pre = fwe_ieee_add_f32(
            fwe_ieee_mul_f32(fwe_ldg(m_col + i), s0),
            fwe_ldg(base + i)
        );
        pre_col[i] = fwe_ieee_add_f32(glm_sigmoid_f32(aff_pre), hc_eps);

        const u32 j = GLM_HC_STREAMS + i;
        const float aff_post = fwe_ieee_add_f32(
            fwe_ieee_mul_f32(fwe_ldg(m_col + j), s1),
            fwe_ldg(base + j)
        );
        post_col[i] = fwe_ieee_mul_f32(2.0f, glm_sigmoid_f32(aff_post));
    }

    float comb[GLM_HC_STREAMS][GLM_HC_STREAMS];
    #pragma unroll
    for (u32 s = 0u; s < GLM_HC_STREAMS; ++s) {
        #pragma unroll
        for (u32 d = 0u; d < GLM_HC_STREAMS; ++d) {
            const u32 idx = 2u * GLM_HC_STREAMS + GLM_HC_STREAMS * s + d;
            comb[s][d] = fwe_fma_f32(fwe_ldg(m_col + idx), s2, fwe_ldg(base + idx));
        }
        float max_v = fwe_uint_as_float(0xff800000u);
        #pragma unroll
        for (u32 d = 0u; d < GLM_HC_STREAMS; ++d) {
            max_v = fwe_ieee_max_f32(max_v, comb[s][d]);
        }
        float sum = 0.0f;
        #pragma unroll
        for (u32 d = 0u; d < GLM_HC_STREAMS; ++d) {
            const float e = fwe_ieee_exp_f32(fwe_ieee_sub_f32(comb[s][d], max_v));
            comb[s][d] = e;
            sum = fwe_ieee_add_f32(sum, e);
        }
        const float inv = fwe_ieee_rcp_f32(sum);
        #pragma unroll
        for (u32 d = 0u; d < GLM_HC_STREAMS; ++d) {
            comb[s][d] = fwe_fma_f32(comb[s][d], inv, hc_eps);
        }
    }

    glm_sinkhorn_norm_cols(comb, hc_eps);
    for (u32 it = 1u; it < sinkhorn_iterations; ++it) {
        glm_sinkhorn_norm_rows(comb, hc_eps);
        glm_sinkhorn_norm_cols(comb, hc_eps);
    }

    #pragma unroll
    for (u32 s = 0u; s < GLM_HC_STREAMS; ++s) {
        #pragma unroll
        for (u32 d = 0u; d < GLM_HC_STREAMS; ++d) {
            comb_col[s * GLM_HC_STREAMS + d] = comb[s][d];
        }
    }
}

extern "C" __global__ void fwe_glm_hc_coefficients_f32(
    const float* __restrict__ mixes,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    u32 cols,
    float hc_eps,
    u32 sinkhorn_iterations
) {
    const u64 col = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    if (col >= (u64)cols || sinkhorn_iterations == 0u) return;

    glm_hc_coefficients_col_f32(
        mixes + col * (u64)GLM_HC_MIX,
        scale,
        base,
        pre_out + col * (u64)GLM_HC_STREAMS,
        post_out + col * (u64)GLM_HC_STREAMS,
        comb_out + col * (u64)(GLM_HC_STREAMS * GLM_HC_STREAMS),
        hc_eps,
        sinkhorn_iterations
    );
}

extern "C" __global__ void fwe_glm_hc_collapse_f32(
    const float* __restrict__ streams,
    const float* __restrict__ pre,
    float* __restrict__ out,
    u32 hidden,
    u32 cols
) {
    const u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    const u64 total = (u64)hidden * (u64)cols;
    if (idx >= total) return;

    const u64 col = idx / (u64)hidden;
    const u64 elem = idx - col * (u64)hidden;
    const float* st_col = streams + col * (u64)GLM_HC_STREAMS * (u64)hidden;
    const float* pre_col = pre + col * (u64)GLM_HC_STREAMS;

    float sum = 0.0f;
    #pragma unroll
    for (u32 s = 0u; s < GLM_HC_STREAMS; ++s) {
        sum = fwe_fma_f32(fwe_ldg(st_col + (u64)s * (u64)hidden + elem), fwe_ldg(pre_col + s), sum);
    }
    out[idx] = sum;
}

extern "C" __global__ void fwe_glm_hc_combine_f32(
    const float* __restrict__ y,
    const float* __restrict__ residual,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    float* __restrict__ out,
    u32 hidden,
    u32 cols
) {
    const u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    const u64 total = (u64)hidden * (u64)cols;
    if (idx >= total) return;

    const u64 col = idx / (u64)hidden;
    const u64 elem = idx - col * (u64)hidden;
    const float yi = fwe_ldg(y + idx);
    const u64 stream_col_base = col * (u64)GLM_HC_STREAMS * (u64)hidden;
    const float* post_col = post + col * (u64)GLM_HC_STREAMS;
    const float* comb_col = comb + col * (u64)(GLM_HC_STREAMS * GLM_HC_STREAMS);

    float r[GLM_HC_STREAMS];
    #pragma unroll
    for (u32 s = 0u; s < GLM_HC_STREAMS; ++s) {
        r[s] = fwe_ldg(residual + stream_col_base + (u64)s * (u64)hidden + elem);
    }

    #pragma unroll
    for (u32 d = 0u; d < GLM_HC_STREAMS; ++d) {
        float sum = fwe_ieee_mul_f32(yi, fwe_ldg(post_col + d));
        #pragma unroll
        for (u32 s = 0u; s < GLM_HC_STREAMS; ++s) {
            sum = fwe_fma_f32(r[s], fwe_ldg(comb_col + s * GLM_HC_STREAMS + d), sum);
        }
        out[stream_col_base + (u64)d * (u64)hidden + elem] = sum;
    }
}

extern "C" __global__ void fwe_glm_hc_mean_f32(
    const float* __restrict__ streams,
    float* __restrict__ out,
    u32 hidden,
    u32 cols
) {
    const u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    const u64 total = (u64)hidden * (u64)cols;
    if (idx >= total) return;

    const u64 col = idx / (u64)hidden;
    const u64 elem = idx - col * (u64)hidden;
    const float* st_col = streams + col * (u64)GLM_HC_STREAMS * (u64)hidden;

    float sum = fwe_ldg(st_col + elem);
    #pragma unroll
    for (u32 s = 1u; s < GLM_HC_STREAMS; ++s) {
        sum = fwe_ieee_add_f32(sum, fwe_ldg(st_col + (u64)s * (u64)hidden + elem));
    }
    out[idx] = fwe_ieee_mul_f32(sum, 0.25f);
}

// ---------- Glm5Router top-k (sigmoid + bias, lower-index-wins, 1 warp per column) ----------

extern "C" __global__ void fwe_glm_router_top_k_f32(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    u32* __restrict__ out_experts,
    float* __restrict__ out_weights,
    u32 n_experts,
    u32 top_k,
    u32 cols,
    u32 norm_weights,
    float scaling_factor
) {
    const u64 col = (u64)blockIdx.x * (u64)blockDim.y + (u64)threadIdx.y;
    const u32 lane = threadIdx.x;
    if (col >= (u64)cols) return;
    if (n_experts == 0u || n_experts > GLM_ROUTER_MAX_EXPERTS) return;
    if (top_k == 0u || top_k > GLM_ROUTER_MAX_TOP_K || top_k > n_experts) return;

    const float* col_logits = logits + col * (u64)n_experts;
    float my_prob[GLM_ROUTER_SLOTS_PER_LANE];
    float my_score[GLM_ROUTER_SLOTS_PER_LANE];
    u32 my_taken_mask = 0u;

    #pragma unroll
    for (u32 step = 0u; step < GLM_ROUTER_SLOTS_PER_LANE; ++step) {
        const u32 e = lane + step * FWE_WARP;
        if (e < n_experts) {
            const float p = glm_sigmoid_f32(fwe_ldg(col_logits + e));
            my_prob[step] = p;
            my_score[step] = fwe_ieee_add_f32(p, fwe_ldg(bias + e));
        } else {
            my_prob[step] = 0.0f;
            my_score[step] = fwe_uint_as_float(0xff800000u);
            my_taken_mask |= (1u << step);
        }
    }

    u32* col_experts = out_experts + col * (u64)top_k;
    float* col_weights = out_weights + col * (u64)top_k;
    float sum_probs = 0.0f;

    for (u32 slot = 0u; slot < top_k; ++slot) {
        float best_s = fwe_uint_as_float(0xff800000u);
        u32 best_id = 0xffffffffu;

        #pragma unroll
        for (u32 step = 0u; step < GLM_ROUTER_SLOTS_PER_LANE; ++step) {
            if ((my_taken_mask & (1u << step)) == 0u) {
                const u32 e = lane + step * FWE_WARP;
                const float s = my_score[step];
                if (best_id == 0xffffffffu || s > best_s || (s == best_s && e < best_id)) {
                    best_s = s;
                    best_id = e;
                }
            }
        }

        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float peer_s = fwe_shfl_xor_sync(FWE_FULL_MASK, best_s, off);
            const u32 peer_id = fwe_shfl_xor_sync(FWE_FULL_MASK, best_id, off);
            if (peer_id != 0xffffffffu &&
                (best_id == 0xffffffffu || peer_s > best_s || (peer_s == best_s && peer_id < best_id))) {
                best_s = peer_s;
                best_id = peer_id;
            }
        }

        const u32 owner_lane = best_id & (FWE_WARP - 1u);
        const u32 owner_step = best_id >> 5u;
        float my_win_p = 0.0f;
        if (lane == owner_lane) {
            my_taken_mask |= (1u << owner_step);
            #pragma unroll
            for (u32 step = 0u; step < GLM_ROUTER_SLOTS_PER_LANE; ++step) {
                if (step == owner_step) {
                    my_win_p = my_prob[step];
                }
            }
        }
        const float win_p = fwe_shfl_sync(FWE_FULL_MASK, my_win_p, (int)owner_lane);
        if (lane == 0u) {
            col_experts[slot] = best_id;
            if (norm_weights != 0u) {
                col_weights[slot] = win_p;
                sum_probs = fwe_ieee_add_f32(sum_probs, win_p);
            } else {
                col_weights[slot] = fwe_ieee_mul_f32(win_p, scaling_factor);
            }
        }
    }

    if (lane == 0u && norm_weights != 0u) {
        const float floor_val = fwe_uint_as_float(0x38800000u); // 2^-14 (ROUTER_SUM_FLOOR)
        const float denom = fwe_ieee_max_f32(sum_probs, floor_val);
        const float inv = fwe_ieee_rcp_f32(denom);
        for (u32 slot = 0u; slot < top_k; ++slot) {
            col_weights[slot] = fwe_ieee_mul_f32(
                fwe_ieee_mul_f32(col_weights[slot], inv),
                scaling_factor
            );
        }
    }
}

// ---------- MoE routed expert accumulation (with optional shared expert, batched `cols >= 1`) ----------

template <bool HAS_SHARED>
__device__ __forceinline__ void glm_moe_accumulate_impl(
    const float* __restrict__ expert_outs,
    const float* __restrict__ weights,
    const float* __restrict__ shared_out,
    float* __restrict__ out,
    u32 hidden,
    u32 top_k,
    u32 cols
) {
    const u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    const u64 total = (u64)hidden * (u64)cols;
    if (idx >= total || top_k == 0u) return;

    const u64 col = idx / (u64)hidden;
    const u64 elem = idx - col * (u64)hidden;
    const float* col_exps = expert_outs + col * (u64)top_k * (u64)hidden;
    const float* col_w = weights + col * (u64)top_k;

    float acc = fwe_ieee_mul_f32(fwe_ldg(col_exps + elem), fwe_ldg(col_w));
    for (u32 slot = 1u; slot < top_k; ++slot) {
        const float v = fwe_ldg(col_exps + (u64)slot * (u64)hidden + elem);
        const float weighted = fwe_ieee_mul_f32(v, fwe_ldg(col_w + slot));
        acc = fwe_ieee_add_f32(acc, weighted);
    }
    if (HAS_SHARED) {
        acc = fwe_ieee_add_f32(acc, fwe_ldg(shared_out + idx));
    }
    out[idx] = acc;
}

extern "C" __global__ void fwe_glm_moe_accumulate_f32(
    const float* __restrict__ expert_outs,
    const float* __restrict__ weights,
    float* __restrict__ out,
    u32 hidden,
    u32 top_k,
    u32 cols
) {
    glm_moe_accumulate_impl<false>(expert_outs, weights, nullptr, out, hidden, top_k, cols);
}

extern "C" __global__ void fwe_glm_moe_accumulate_with_shared_f32(
    const float* __restrict__ expert_outs,
    const float* __restrict__ weights,
    const float* __restrict__ shared_out,
    float* __restrict__ out,
    u32 hidden,
    u32 top_k,
    u32 cols
) {
    glm_moe_accumulate_impl<true>(expert_outs, weights, shared_out, out, hidden, top_k, cols);
}

// ---------- Scaled F32 GEMV (`F32Island` router / indexer projections): 1 warp per `(col, row)` ----------
//
// Launch: blockDim = (32, warps_per_block, 1),
//         gridDim  = (ceil_div(out_dim, warps_per_block), cols, 1).

extern "C" __global__ __launch_bounds__(128) void fwe_glm_gemv_f32_scaled(
    const float* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ out,
    u32 in_dim,
    u32 out_dim,
    u32 cols,
    float scale
) {
    const u64 row = (u64)blockIdx.x * (u64)blockDim.y + (u64)threadIdx.y;
    const u64 col = (u64)blockIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= (u64)out_dim || col >= (u64)cols || in_dim == 0u) return;

    const float* w_row = weights + row * (u64)in_dim;
    const float* x_col = x + col * (u64)in_dim;
    float acc = 0.0f;
    #pragma unroll 8
    for (u32 i = lane; i < in_dim; i += FWE_WARP) {
        acc = fwe_fma_f32(fwe_ldg(w_row + i), fwe_ldg(x_col + i), acc);
    }
    const float sum = fwe_warp_reduce_sum_xor_f32(acc);
    if (lane == 0u) {
        out[col * (u64)out_dim + row] = fwe_ieee_mul_f32(sum, scale);
    }
}

// ---------- Tiled Scaled F32 GEMM (`16 x 8` CTA tile, fast `cols == 1` path) ----------
// Launch: block = (32, 4, 1), grid = (ceil_div(out_dim, 16), ceil_div(cols, 8), 1).

extern "C" __global__ __launch_bounds__(128) void fwe_glm_gemm_f32_scaled_tiled(
    const float* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ out,
    u32 in_dim,
    u32 out_dim,
    u32 cols,
    float scale
) {
    if (blockDim.x != FWE_WARP || blockDim.y != 4u || blockDim.z != 1u) return;
    if (in_dim == 0u || out_dim == 0u || cols == 0u) return;

    const u32 cta_row0 = blockIdx.x * 16u;
    const u32 col0 = blockIdx.y * 8u;
    if (cta_row0 >= out_dim || col0 >= cols) return;

    const u32 lane = threadIdx.x;
    const u32 warp = threadIdx.y;
    const u32 row0 = cta_row0 + warp * 4u;
    const u32 n_c = ((cols - col0) < 8u) ? (cols - col0) : 8u;

    __shared__ float sm_x[8][128];

    if (col0 == 0u && cols == 1u) {
        if (row0 >= out_dim) return;
        const u32 n_r = ((out_dim - row0) < 4u) ? (out_dim - row0) : 4u;
        const float* w0 = weights + (u64)(row0 + 0u) * (u64)in_dim;
        const float* w1 = (n_r > 1u) ? (weights + (u64)(row0 + 1u) * (u64)in_dim) : w0;
        const float* w2 = (n_r > 2u) ? (weights + (u64)(row0 + 2u) * (u64)in_dim) : w0;
        const float* w3 = (n_r > 3u) ? (weights + (u64)(row0 + 3u) * (u64)in_dim) : w0;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 4
        for (u32 i = lane; i < in_dim; i += FWE_WARP) {
            const float xv = fwe_ldg(x + i);
            acc[0] = fwe_fma_f32(fwe_ldg(w0 + i), xv, acc[0]);
            if (n_r > 1u) acc[1] = fwe_fma_f32(fwe_ldg(w1 + i), xv, acc[1]);
            if (n_r > 2u) acc[2] = fwe_fma_f32(fwe_ldg(w2 + i), xv, acc[2]);
            if (n_r > 3u) acc[3] = fwe_fma_f32(fwe_ldg(w3 + i), xv, acc[3]);
        }

        #pragma unroll
        for (u32 r = 0u; r < 4u; ++r) {
            if (r < n_r) {
                const float sum = fwe_warp_reduce_sum_xor_f32(acc[r]);
                if (lane == 0u) {
                    out[(u64)(row0 + r)] = fwe_ieee_mul_f32(sum, scale);
                }
            }
        }
        return;
    }

    const u32 tid = warp * FWE_WARP + lane;
    const bool warp_active = (row0 < out_dim);
    const u32 n_r = warp_active ? (((out_dim - row0) < 4u) ? (out_dim - row0) : 4u) : 0u;

    float acc[4][8];
    #pragma unroll
    for (u32 r = 0u; r < 4u; ++r) {
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    for (u32 base = 0u; base < in_dim; base += 128u) {
        const u32 tile_k = ((in_dim - base) < 128u) ? (in_dim - base) : 128u;
        if (tid < tile_k) {
            for (u32 c = 0u; c < n_c; ++c) {
                sm_x[c][tid] = fwe_ldg(x + (u64)(col0 + c) * (u64)in_dim + (u64)(base + tid));
            }
        }
        __syncthreads();

        if (warp_active) {
            #pragma unroll 4
            for (u32 off = lane; off < tile_k; off += FWE_WARP) {
                const u64 k_idx = (u64)base + (u64)off;
                const float w0 = fwe_ldg(weights + (u64)(row0 + 0u) * (u64)in_dim + k_idx);
                const float w1 = (n_r > 1u)
                    ? fwe_ldg(weights + (u64)(row0 + 1u) * (u64)in_dim + k_idx)
                    : 0.0f;
                const float w2 = (n_r > 2u)
                    ? fwe_ldg(weights + (u64)(row0 + 2u) * (u64)in_dim + k_idx)
                    : 0.0f;
                const float w3 = (n_r > 3u)
                    ? fwe_ldg(weights + (u64)(row0 + 3u) * (u64)in_dim + k_idx)
                    : 0.0f;

                #pragma unroll
                for (u32 c = 0u; c < 8u; ++c) {
                    if (c < n_c) {
                        const float xv = sm_x[c][off];
                        acc[0][c] = fwe_fma_f32(w0, xv, acc[0][c]);
                        if (n_r > 1u) acc[1][c] = fwe_fma_f32(w1, xv, acc[1][c]);
                        if (n_r > 2u) acc[2][c] = fwe_fma_f32(w2, xv, acc[2][c]);
                        if (n_r > 3u) acc[3][c] = fwe_fma_f32(w3, xv, acc[3][c]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (warp_active) {
        #pragma unroll
        for (u32 r = 0u; r < 4u; ++r) {
            if (r < n_r) {
                const u64 row = (u64)(row0 + r);
                #pragma unroll
                for (u32 c = 0u; c < 8u; ++c) {
                    if (c < n_c) {
                        const float sum = fwe_warp_reduce_sum_xor_f32(acc[r][c]);
                        if (lane == 0u) {
                            out[(u64)(col0 + c) * (u64)out_dim + row] =
                                fwe_ieee_mul_f32(sum, scale);
                        }
                    }
                }
            }
        }
    }
}

// ---------- Fused RMSNorm + Q8_1 quantization: 1 CTA of 8 warps per row ----------
// Launch: grid = (n_rows, 1, 1), block = (32, 8, 1). `n` is a positive multiple of 32.

extern "C" __global__ __launch_bounds__(256) void fwe_glm_rms_norm_q8_1(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ normed_out,
    u8* __restrict__ y_q8_1,
    u32 n,
    u32 n_rows,
    float eps,
    u32 has_weight,
    u32 write_normed
) {
    const u64 row = (u64)blockIdx.x;
    const u32 lane = threadIdx.x;
    const u32 warp = threadIdx.y;
    if (row >= (u64)n_rows || n == 0u) return;

    __shared__ float sm_scale;
    const float* x_row = x + row * (u64)n;

    if (warp == 0u) {
        float acc = 0.0f;
        #pragma unroll 16
        for (u32 off = lane; off < n; off += FWE_WARP) {
            const float v = fwe_ldg(x_row + off);
            acc = fwe_fma_f32(v, v, acc);
        }
        const float sum_sq = fwe_warp_reduce_sum_xor_f32(acc);
        const float inv_n = fwe_ieee_rcp_f32((float)n);
        const float mean = fwe_ieee_mul_f32(sum_sq, inv_n);
        const float scale = fwe_ieee_rsqrt_f32(fwe_ieee_add_f32(mean, eps));
        if (lane == 0u) sm_scale = scale;
    }
    __syncthreads();

    const float scale = sm_scale;
    const u32 nb = n / 32u;
    u8* y_row = y_q8_1 + row * (u64)nb * 36ull;
    float* normed_row = (write_normed != 0u) ? (normed_out + row * (u64)n) : nullptr;
    const u32 b_stride = blockDim.y;
    const u32 b_step = 8u * b_stride;
    u32 blk0 = warp;
    for (; blk0 + 7u * b_stride < nb; blk0 += b_step) {
        float v_batch[8];
        #pragma unroll
        for (u32 k = 0u; k < 8u; ++k) {
            const u32 i = (blk0 + k * b_stride) * 32u + lane;
            float v = fwe_ieee_mul_f32(fwe_ldg(x_row + i), scale);
            if (has_weight != 0u) {
                v = fwe_ieee_mul_f32(v, fwe_ldg(weight + i));
            }
            if (write_normed != 0u) {
                normed_row[i] = v;
            }
            v_batch[k] = v;
        }
        #pragma unroll
        for (u32 k = 0u; k < 8u; ++k) {
            glm_quantize_q8_1_warp(
                v_batch[k], y_row + (u64)(blk0 + k * b_stride) * 36ull, lane
            );
        }
    }
    for (u32 blk = blk0; blk < nb; blk += b_stride) {
        const u32 i = blk * 32u + lane;
        float v = fwe_ieee_mul_f32(fwe_ldg(x_row + i), scale);
        if (has_weight != 0u) {
            v = fwe_ieee_mul_f32(v, fwe_ldg(weight + i));
        }
        if (write_normed != 0u) {
            normed_row[i] = v;
        }
        glm_quantize_q8_1_warp(v, y_row + (u64)blk * 36ull, lane);
    }
}

// ---------- Fused mHC Sinkhorn coefficients + stream collapse + RMSNorm + Q8_1 ----------
// Launch: grid = (cols, 1, 1), block = (32, 8, 1), dynamic shared bytes = `hidden * sizeof(float)`.

extern "C" __global__ __launch_bounds__(256) void fwe_glm_hc_pre_norm_q8_1(
    const float* __restrict__ streams_cur,
    const float* __restrict__ mixes,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    const float* __restrict__ norm_weight,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    float* __restrict__ normed_out,
    u8* __restrict__ y_q8_1,
    u32 hidden,
    u32 cols,
    float hc_eps,
    u32 sinkhorn_iterations,
    float rms_eps
) {
    const u64 col = (u64)blockIdx.x;
    const u32 lane = threadIdx.x;
    const u32 warp = threadIdx.y;
    if (col >= (u64)cols || hidden == 0u || sinkhorn_iterations == 0u) return;

    extern __shared__ float sm_collapsed[];
    __shared__ float sm_pre[GLM_HC_STREAMS];
    __shared__ float sm_inv_rms;

    if (warp == 0u) {
        glm_hc_coefficients_warp_f32(
            mixes + col * (u64)GLM_HC_MIX,
            hc_scale,
            hc_base,
            sm_pre,
            post_out + col * (u64)GLM_HC_STREAMS,
            comb_out + col * (u64)(GLM_HC_STREAMS * GLM_HC_STREAMS),
            hc_eps,
            sinkhorn_iterations,
            lane
        );
    }
    __syncthreads();

    const u32 tid = warp * FWE_WARP + lane;
    const u32 stride = blockDim.y * FWE_WARP;
    const float* st_col = streams_cur + col * (u64)GLM_HC_STREAMS * (u64)hidden;
    const float p0 = sm_pre[0];
    const float p1 = sm_pre[1];
    const float p2 = sm_pre[2];
    const float p3 = sm_pre[3];
    #pragma unroll 4
    for (u32 elem = tid; elem < hidden; elem += stride) {
        float sum = 0.0f;
        sum = fwe_fma_f32(fwe_ldg(st_col + 0ull * (u64)hidden + elem), p0, sum);
        sum = fwe_fma_f32(fwe_ldg(st_col + 1ull * (u64)hidden + elem), p1, sum);
        sum = fwe_fma_f32(fwe_ldg(st_col + 2ull * (u64)hidden + elem), p2, sum);
        sum = fwe_fma_f32(fwe_ldg(st_col + 3ull * (u64)hidden + elem), p3, sum);
        sm_collapsed[elem] = sum;
    }
    __syncthreads();

    if (warp == 0u) {
        float acc = 0.0f;
        #pragma unroll 16
        for (u32 i = lane; i < hidden; i += FWE_WARP) {
            const float v = sm_collapsed[i];
            acc = fwe_fma_f32(v, v, acc);
        }
        const float sum_sq = fwe_warp_reduce_sum_xor_f32(acc);
        const float inv_n = fwe_ieee_rcp_f32((float)hidden);
        const float mean = fwe_ieee_mul_f32(sum_sq, inv_n);
        const float inv_rms = fwe_ieee_rsqrt_f32(fwe_ieee_add_f32(mean, rms_eps));
        if (lane == 0u) sm_inv_rms = inv_rms;
    }
    __syncthreads();

    const float inv_rms = sm_inv_rms;
    const u32 nb = hidden / 32u;
    float* out_col = normed_out + col * (u64)hidden;
    u8* y_col = y_q8_1 + col * (u64)nb * 36ull;
    const u32 b_stride = blockDim.y;
    const u32 b_step = 4u * b_stride;
    u32 blk0 = warp;
    for (; blk0 + 3u * b_stride < nb; blk0 += b_step) {
        float v_batch[4];
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            const u32 i = (blk0 + k * b_stride) * 32u + lane;
            const float normed = fwe_ieee_mul_f32(sm_collapsed[i], inv_rms);
            const float v = fwe_ieee_mul_f32(normed, fwe_ldg(norm_weight + i));
            out_col[i] = v;
            v_batch[k] = v;
        }
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            glm_quantize_q8_1_warp(
                v_batch[k], y_col + (u64)(blk0 + k * b_stride) * 36ull, lane
            );
        }
    }
    for (u32 blk = blk0; blk < nb; blk += b_stride) {
        const u32 i = blk * 32u + lane;
        const float normed = fwe_ieee_mul_f32(sm_collapsed[i], inv_rms);
        const float v = fwe_ieee_mul_f32(normed, fwe_ldg(norm_weight + i));
        out_col[i] = v;
        glm_quantize_q8_1_warp(v, y_col + (u64)blk * 36ull, lane);
    }
}

// ---------- Fused Clamped SwiGLU + Q8_1 quantization: 1 warp per 32-element block ----------
// Launch: block = (32, 4, 1), grid = (ceil_div((inter / 32) * cols, 4), 1, 1).

extern "C" __global__ void fwe_glm_swiglu_clamp_q8_1(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    u8* __restrict__ y_q8_1,
    u32 inter,
    u32 cols,
    float limit
) {
    const u32 nb = inter / 32u;
    const u64 total_blocks = (u64)nb * (u64)cols;
    const u64 warp_idx = (u64)blockIdx.x * (u64)blockDim.y + (u64)threadIdx.y;
    const u32 lane = threadIdx.x;
    if (warp_idx >= total_blocks || nb == 0u) return;

    const u64 col = warp_idx / (u64)nb;
    const u64 blk = warp_idx - col * (u64)nb;
    const u64 idx = col * (u64)inter + blk * 32ull + (u64)lane;

    const float g_in = fwe_ldg(gate + idx);
    const float u_in = fwe_ldg(up + idx);
    const float neg_limit = -limit;
    const float g = (limit < g_in) ? limit : g_in;
    const float u = (u_in < neg_limit) ? neg_limit : ((limit < u_in) ? limit : u_in);
    const float v = fwe_ieee_mul_f32(glm_silu_f32(g), u);
    glm_quantize_q8_1_warp(v, y_q8_1 + warp_idx * 36ull, lane);
}

// ---------- 1-Warp-Per-Row Barrier-Free Fused RMSNorm + Q8_1 (prefill `n_rows >= 64`) ----------
// Launch: block = (32, 4, 1), grid = (ceil_div(n_rows, 4), 1, 1). `n` is a positive multiple of 32.

extern "C" __global__ __launch_bounds__(128) void fwe_glm_rms_norm_q8_1_warp(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ normed_out,
    u8* __restrict__ y_q8_1,
    u32 n,
    u32 n_rows,
    float eps,
    u32 has_weight,
    u32 write_normed
) {
    const u64 row = (u64)blockIdx.x * (u64)blockDim.y + (u64)threadIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= (u64)n_rows || n == 0u || lane >= FWE_WARP) return;

    const float* x_row = x + row * (u64)n;
    const float sum_sq = glm_sum_squares_row_f32(x_row, n, lane);
    const float inv_n = fwe_ieee_rcp_f32((float)n);
    const float mean = fwe_ieee_mul_f32(sum_sq, inv_n);
    const float scale = fwe_ieee_rsqrt_f32(fwe_ieee_add_f32(mean, eps));

    const u32 nb = n / 32u;
    u8* y_row = y_q8_1 + row * (u64)nb * 36ull;
    float* normed_row = (write_normed != 0u) ? (normed_out + row * (u64)n) : nullptr;
    for (u32 blk = 0u; blk < nb; ++blk) {
        const u32 i = blk * 32u + lane;
        float v = fwe_ieee_mul_f32(fwe_ldg(x_row + i), scale);
        if (has_weight != 0u) {
            v = fwe_ieee_mul_f32(v, fwe_ldg(weight + i));
        }
        if (write_normed != 0u) {
            normed_row[i] = v;
        }
        glm_quantize_q8_1_warp(v, y_row + (u64)blk * 36ull, lane);
    }
}

// ---------- Fused mHC Combine + Next Sublayer Unweighted RMSNorm + Q8_1 ----------
// Launch: block = (32, 8, 1), grid = (cols, 1, 1). `hidden` is a positive multiple of 32.

extern "C" __global__ __launch_bounds__(256) void fwe_glm_hc_combine_rms_norm_q8_1(
    const float* __restrict__ y,
    const float* __restrict__ residual,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    float* __restrict__ streams_out,
    u8* __restrict__ y_q8_1,
    u32 hidden,
    u32 cols,
    float rms_eps
) {
    const u64 col = (u64)blockIdx.x;
    const u32 lane = threadIdx.x;
    const u32 warp = threadIdx.y;
    if (col >= (u64)cols || hidden == 0u) return;

    __shared__ float sm_scale;

    const u32 tid = warp * FWE_WARP + lane;
    const u32 stride = blockDim.y * FWE_WARP;
    const u32 hc_dim = GLM_HC_STREAMS * hidden;
    const u64 stream_col_base = col * (u64)hc_dim;
    const float* y_col = y + col * (u64)hidden;
    const float* res_col = residual + stream_col_base;
    const float* post_col = post + col * (u64)GLM_HC_STREAMS;
    const float* comb_col = comb + col * (u64)(GLM_HC_STREAMS * GLM_HC_STREAMS);
    float* out_col = streams_out + stream_col_base;

    float p[GLM_HC_STREAMS];
    #pragma unroll
    for (u32 d = 0u; d < GLM_HC_STREAMS; ++d) {
        p[d] = fwe_ldg(post_col + d);
    }
    float cmat[GLM_HC_STREAMS * GLM_HC_STREAMS];
    #pragma unroll
    for (u32 idx = 0u; idx < GLM_HC_STREAMS * GLM_HC_STREAMS; ++idx) {
        cmat[idx] = fwe_ldg(comb_col + idx);
    }

    // Step 1: 4-stream mHC combine into `streams_out`.
    #pragma unroll 4
    for (u32 elem = tid; elem < hidden; elem += stride) {
        const float yi = fwe_ldg(y_col + elem);
        float r[GLM_HC_STREAMS];
        #pragma unroll
        for (u32 s = 0u; s < GLM_HC_STREAMS; ++s) {
            r[s] = fwe_ldg(res_col + (u64)s * (u64)hidden + (u64)elem);
        }
        #pragma unroll
        for (u32 d = 0u; d < GLM_HC_STREAMS; ++d) {
            float sum = fwe_ieee_mul_f32(yi, p[d]);
            #pragma unroll
            for (u32 s = 0u; s < GLM_HC_STREAMS; ++s) {
                sum = fwe_fma_f32(r[s], cmat[s * GLM_HC_STREAMS + d], sum);
            }
            out_col[(u64)d * (u64)hidden + (u64)elem] = sum;
        }
    }
    __syncthreads();

    // Step 2: Unweighted RMSNorm + Q8_1 on `streams_out` (plain loads for intra-CTA coherence).
    if (warp == 0u) {
        float acc = 0.0f;
        #pragma unroll 16
        for (u32 off = lane; off < hc_dim; off += FWE_WARP) {
            const float v = out_col[off];
            acc = fwe_fma_f32(v, v, acc);
        }
        const float sum_sq = fwe_warp_reduce_sum_xor_f32(acc);
        const float inv_n = fwe_ieee_rcp_f32((float)hc_dim);
        const float mean = fwe_ieee_mul_f32(sum_sq, inv_n);
        const float scale = fwe_ieee_rsqrt_f32(fwe_ieee_add_f32(mean, rms_eps));
        if (lane == 0u) sm_scale = scale;
    }
    __syncthreads();

    // Step 3: Q8_1 quantization across all warps in register-pipelined bursts of 8 blocks.
    const float scale = sm_scale;
    const u32 nb = hc_dim / 32u;
    u8* y_row = y_q8_1 + col * (u64)nb * 36ull;
    const u32 b_stride = blockDim.y;
    const u32 b_step = 8u * b_stride;
    u32 blk0 = warp;
    for (; blk0 + 7u * b_stride < nb; blk0 += b_step) {
        float v_batch[8];
        #pragma unroll
        for (u32 k = 0u; k < 8u; ++k) {
            const u32 i = (blk0 + k * b_stride) * 32u + lane;
            v_batch[k] = fwe_ieee_mul_f32(out_col[i], scale);
        }
        #pragma unroll
        for (u32 k = 0u; k < 8u; ++k) {
            glm_quantize_q8_1_warp(
                v_batch[k], y_row + (u64)(blk0 + k * b_stride) * 36ull, lane
            );
        }
    }
    for (u32 blk = blk0; blk < nb; blk += b_stride) {
        const u32 i = blk * 32u + lane;
        const float v = fwe_ieee_mul_f32(out_col[i], scale);
        glm_quantize_q8_1_warp(v, y_row + (u64)blk * 36ull, lane);
    }
}

// ---------- Fused Dual-Tensor Q8_1 Quantization (KDA `f_low` + `g_low`) ----------
// Launch: block = (32, 4, 1), grid = (ceil_div(((dim0 + dim1) / 32) * k, 4), 1, 1).

extern "C" __global__ __launch_bounds__(128) void fwe_glm_quantize_two_q8_1(
    const float* __restrict__ x0,
    u8* __restrict__ y0_q8_1,
    u32 dim0,
    const float* __restrict__ x1,
    u8* __restrict__ y1_q8_1,
    u32 dim1,
    u32 k
) {
    const u32 nb0 = dim0 / 32u;
    const u32 nb1 = dim1 / 32u;
    const u64 tot0 = (u64)nb0 * (u64)k;
    const u64 tot = tot0 + (u64)nb1 * (u64)k;
    const u64 warp_idx = (u64)blockIdx.x * (u64)blockDim.y + (u64)threadIdx.y;
    const u32 lane = threadIdx.x;
    if (warp_idx >= tot || lane >= FWE_WARP) return;

    if (warp_idx < tot0) {
        const u64 col = warp_idx / (u64)nb0;
        const u64 blk = warp_idx - col * (u64)nb0;
        const float v = fwe_ldg(x0 + col * (u64)dim0 + blk * 32ull + (u64)lane);
        glm_quantize_q8_1_warp(v, y0_q8_1 + warp_idx * 36ull, lane);
    } else {
        const u64 w1 = warp_idx - tot0;
        const u64 col = w1 / (u64)nb1;
        const u64 blk = w1 - col * (u64)nb1;
        const float v = fwe_ldg(x1 + col * (u64)dim1 + blk * 32ull + (u64)lane);
        glm_quantize_q8_1_warp(v, y1_q8_1 + w1 * 36ull, lane);
    }
}
