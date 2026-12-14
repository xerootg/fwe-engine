// Minimal NVRTC-clean CUDA kernels for Qwen3.8 full-attention KV cache (F32/F16/Q8_0),
// online Flash-Decoding gated GQA, and Gated DeltaNet (Conv1d + recurrent state + gated RMSNorm).
// Zero C++ host glue and zero external headers: all RAII VRAM management and stream
// synchronization live in safe Rust (`crates/backend-cuda`).

typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __constant__ float F16_MAX_FINITE = 65504.0f;
__device__ __constant__ float Q8_0_MAX_FINITE = 65504.0f * 127.0f;
__device__ __constant__ float QK_L2_NORM_EPS = 1e-6f;

__device__ __forceinline__ float clamp_f32(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float f16_to_f32(u16 bits) {
    u32 sign = ((u32)(bits >> 15)) << 31;
    u32 exp  = (u32)((bits >> 10) & 0x1fu);
    u32 frac = (u32)(bits & 0x03ffu);
    u32 f32_bits;
    if (exp == 0u) {
        if (frac == 0u) {
            f32_bits = sign;
        } else {
            u32 m = frac;
            int e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ffu;
            u32 exp32 = (u32)(e + 127);
            f32_bits = sign | (exp32 << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        if (frac == 0u) {
            f32_bits = sign | (0xffu << 23);
        } else {
            f32_bits = sign | (0xffu << 23) | (frac << 13) | 0x00400000u;
        }
    } else {
        u32 exp32 = exp + (127u - 15u);
        f32_bits = sign | (exp32 << 23) | (frac << 13);
    }
    return __uint_as_float(f32_bits);
}

// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even matching `fwe_core::quant::f32_to_f16`.
__device__ __forceinline__ u16 f32_to_f16(float x) {
    u32 bits = __float_as_uint(x);
    u16 sign = (u16)((bits >> 16) & 0x8000u);
    int exp  = (int)((bits >> 23) & 0xffu);
    u32 frac = bits & 0x007fffffu;

    if (exp == 0xff) {
        if (frac == 0u) {
            return (u16)(sign | 0x7c00u);
        }
        u16 payload = (u16)(frac >> 13);
        if (payload == 0u) payload = 1u;
        return (u16)(sign | 0x7e00u | payload);
    }

    int unbiased = exp - 127;
    if (unbiased > 15) {
        return (u16)(sign | 0x7c00u);
    }
    if (unbiased < -25) {
        return sign;
    }
    if (unbiased < -14) {
        u32 mant = frac | 0x00800000u;
        u32 shift = (u32)(-14 - unbiased) + 13u;
        u32 half = 1u << (shift - 1u);
        u32 rem = mant & ((1u << shift) - 1u);
        u32 rounded = mant >> shift;
        if (rem > half || (rem == half && (rounded & 1u) != 0u)) {
            rounded += 1u;
        }
        return (u16)(sign | (u16)rounded);
    }

    u32 exp16 = (u32)(unbiased + 15);
    u32 rem = frac & 0x1fffu;
    u32 rounded = frac >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (rounded & 1u) != 0u)) {
        rounded += 1u;
        if (rounded == 0x0400u) {
            u32 next_exp = exp16 + 1u;
            if (next_exp >= 31u) {
                return (u16)(sign | 0x7c00u);
            }
            return (u16)(sign | ((u16)next_exp << 10));
        }
    }
    return (u16)(sign | ((u16)exp16 << 10) | (u16)rounded);
}

__device__ __forceinline__ float block_reduce_sum(
    float val,
    u32 tid,
    u32 n_threads,
    float* warp_sums
) {
    val += __shfl_down_sync(0xffffffffu, val, 16);
    val += __shfl_down_sync(0xffffffffu, val, 8);
    val += __shfl_down_sync(0xffffffffu, val, 4);
    val += __shfl_down_sync(0xffffffffu, val, 2);
    val += __shfl_down_sync(0xffffffffu, val, 1);

    u32 lane = tid & 31u;
    u32 warp_id = tid >> 5;
    u32 n_warps = n_threads >> 5;
    if (lane == 0u) {
        warp_sums[warp_id] = val;
    }
    __syncthreads();

    float total = 0.0f;
    if (warp_id == 0u) {
        total = (lane < n_warps) ? warp_sums[lane] : 0.0f;
        total += __shfl_down_sync(0xffffffffu, total, 16);
        total += __shfl_down_sync(0xffffffffu, total, 8);
        total += __shfl_down_sync(0xffffffffu, total, 4);
        total += __shfl_down_sync(0xffffffffu, total, 2);
        total += __shfl_down_sync(0xffffffffu, total, 1);
        if (lane == 0u) {
            warp_sums[0] = total;
        }
    }
    __syncthreads();
    float res = warp_sums[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ double block_reduce_sum_f64(
    double val,
    u32 tid,
    u32 n_threads,
    double* warp_sums
) {
    val += __shfl_down_sync(0xffffffffu, val, 16);
    val += __shfl_down_sync(0xffffffffu, val, 8);
    val += __shfl_down_sync(0xffffffffu, val, 4);
    val += __shfl_down_sync(0xffffffffu, val, 2);
    val += __shfl_down_sync(0xffffffffu, val, 1);

    u32 lane = tid & 31u;
    u32 warp_id = tid >> 5;
    u32 n_warps = n_threads >> 5;
    if (lane == 0u) {
        warp_sums[warp_id] = val;
    }
    __syncthreads();

    double total = 0.0;
    if (warp_id == 0u) {
        total = (lane < n_warps) ? warp_sums[lane] : 0.0;
        total += __shfl_down_sync(0xffffffffu, total, 16);
        total += __shfl_down_sync(0xffffffffu, total, 8);
        total += __shfl_down_sync(0xffffffffu, total, 4);
        total += __shfl_down_sync(0xffffffffu, total, 2);
        total += __shfl_down_sync(0xffffffffu, total, 1);
        if (lane == 0u) {
            warp_sums[0] = total;
        }
    }
    __syncthreads();
    double res = warp_sums[0];
    __syncthreads();
    return res;
}

// ---------- KV cache append kernels (F32 / F16 / Q8_0) ----------

extern "C" __global__ void fwe_kv_append_f32(
    float* __restrict__ keys,
    float* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    u32 pos,
    u32 stride
) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= stride) return;
    u64 dst = (u64)pos * (u64)stride + (u64)idx;
    keys[dst] = k_in[idx];
    values[dst] = v_in[idx];
}

extern "C" __global__ void fwe_kv_append_f16(
    u16* __restrict__ keys,
    u16* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    u32 pos,
    u32 stride
) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= stride) return;
    u64 dst = (u64)pos * (u64)stride + (u64)idx;
    keys[dst] = f32_to_f16(clamp_f32(k_in[idx], -F16_MAX_FINITE, F16_MAX_FINITE));
    values[dst] = f32_to_f16(clamp_f32(v_in[idx], -F16_MAX_FINITE, F16_MAX_FINITE));
}

__device__ __forceinline__ void quantize_q8_0_warp(
    const float* __restrict__ src_block,
    u8* __restrict__ dst_block,
    u32 lane
) {
    float x = clamp_f32(src_block[lane], -Q8_0_MAX_FINITE, Q8_0_MAX_FINITE);
    float amax = fabsf(x);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    if (amax == 0.0f) {
        if (lane == 0u) {
            dst_block[0] = 0u;
            dst_block[1] = 0u;
        }
        dst_block[2u + lane] = 0u;
        return;
    }

    u16 d_f16 = f32_to_f16(amax / 127.0f);
    float d_eff = f16_to_f32(d_f16);
    if (d_eff == 0.0f || !isfinite(d_eff)) {
        if (lane == 0u) {
            dst_block[0] = 0u;
            dst_block[1] = 0u;
        }
        dst_block[2u + lane] = 0u;
        return;
    }
    if (lane == 0u) {
        dst_block[0] = (u8)(d_f16 & 0xffu);
        dst_block[1] = (u8)(d_f16 >> 8);
    }
    int q = (int)rintf(x / d_eff);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    dst_block[2u + lane] = (u8)((i8)q);
}

// Launch with grid=(blocks_per_token, 1, 1), block=(32, 1, 1) where blocks_per_token = stride / 32.
extern "C" __global__ void fwe_kv_append_q8_0(
    u8* __restrict__ keys,
    u8* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    u32 pos,
    u32 blocks_per_token
) {
    u32 b = blockIdx.x;
    u32 lane = threadIdx.x;
    if (b >= blocks_per_token || lane >= 32u) return;
    u64 token_bytes = (u64)blocks_per_token * 34ull;
    u64 off = (u64)pos * token_bytes + (u64)b * 34ull;
    quantize_q8_0_warp(k_in + (u64)b * 32ull, keys + off, lane);
    quantize_q8_0_warp(v_in + (u64)b * 32ull, values + off, lane);
}

// ---------- Online Flash-Decoding GQA kernels (F32 / F16 / Q8_0) ----------

// Launch with grid=(q_heads, 1, 1), block=(head_dim, 1, 1), 32 <= head_dim <= 256, head_dim % 32 == 0.
// When `selected_positions == 0`, attends densely over `0..n_pos`; otherwise attends sparsely
// over `selected_positions[0..n_pos]`.
extern "C" __global__ void fwe_gqa_decode_f32(
    const float* __restrict__ query,
    const float* __restrict__ gate,
    const float* __restrict__ keys,
    const float* __restrict__ values,
    float* __restrict__ output,
    u32 n_pos,
    u32 q_heads,
    u32 kv_heads,
    u32 head_dim,
    u32 has_gate,
    const u32* __restrict__ selected_positions
) {
    u32 qh = blockIdx.x;
    u32 d = threadIdx.x;
    if (qh >= q_heads || d >= head_dim || n_pos == 0u) return;

    __shared__ float warp_sums[8];
    u32 group = q_heads / kv_heads;
    u32 kv_h = qh / group;
    float q_val = query[(u64)qh * (u64)head_dim + (u64)d];
    float scale = 1.0f / sqrtf((float)head_dim);

    float m = -1e38f;
    float l = 0.0f;
    float acc = 0.0f;
    u64 token_stride = (u64)kv_heads * (u64)head_dim;

    for (u32 i = 0u; i < n_pos; ++i) {
        u32 t = (selected_positions != 0) ? selected_positions[i] : i;
        u64 kv_idx = (u64)t * token_stride + (u64)kv_h * (u64)head_dim + (u64)d;
        float k_val = keys[kv_idx];
        float dot = block_reduce_sum(q_val * k_val, d, head_dim, warp_sums);
        float score = dot * scale;
        if (!isfinite(score)) {
            float nan_val = __int_as_float(0x7fc00000);
            l = nan_val;
            acc = nan_val;
        } else {
            float m_new = (i == 0u) ? score : fmaxf(m, score);
            float alpha = (i == 0u) ? 0.0f : expf(m - m_new);
            float p = expf(score - m_new);
            l = l * alpha + p;
            m = m_new;

            float v_val = values[kv_idx];
            acc = acc * alpha + p * v_val;
        }
    }

    float res = acc / l;
    if (has_gate != 0u) {
        float g = gate[(u64)qh * (u64)head_dim + (u64)d];
        res *= 1.0f / (1.0f + expf(-g));
    }
    output[(u64)qh * (u64)head_dim + (u64)d] = res;
}

extern "C" __global__ void fwe_gqa_decode_f16(
    const float* __restrict__ query,
    const float* __restrict__ gate,
    const u16* __restrict__ keys,
    const u16* __restrict__ values,
    float* __restrict__ output,
    u32 n_pos,
    u32 q_heads,
    u32 kv_heads,
    u32 head_dim,
    u32 has_gate,
    const u32* __restrict__ selected_positions
) {
    u32 qh = blockIdx.x;
    u32 d = threadIdx.x;
    if (qh >= q_heads || d >= head_dim || n_pos == 0u) return;

    __shared__ float warp_sums[8];
    u32 group = q_heads / kv_heads;
    u32 kv_h = qh / group;
    float q_val = query[(u64)qh * (u64)head_dim + (u64)d];
    float scale = 1.0f / sqrtf((float)head_dim);

    float m = -1e38f;
    float l = 0.0f;
    float acc = 0.0f;
    u64 token_stride = (u64)kv_heads * (u64)head_dim;

    for (u32 i = 0u; i < n_pos; ++i) {
        u32 t = (selected_positions != 0) ? selected_positions[i] : i;
        u64 kv_idx = (u64)t * token_stride + (u64)kv_h * (u64)head_dim + (u64)d;
        float k_val = f16_to_f32(keys[kv_idx]);
        float dot = block_reduce_sum(q_val * k_val, d, head_dim, warp_sums);
        float score = dot * scale;
        if (!isfinite(score)) {
            float nan_val = __int_as_float(0x7fc00000);
            l = nan_val;
            acc = nan_val;
        } else {
            float m_new = (i == 0u) ? score : fmaxf(m, score);
            float alpha = (i == 0u) ? 0.0f : expf(m - m_new);
            float p = expf(score - m_new);
            l = l * alpha + p;
            m = m_new;

            float v_val = f16_to_f32(values[kv_idx]);
            acc = acc * alpha + p * v_val;
        }
    }

    float res = acc / l;
    if (has_gate != 0u) {
        float g = gate[(u64)qh * (u64)head_dim + (u64)d];
        res *= 1.0f / (1.0f + expf(-g));
    }
    output[(u64)qh * (u64)head_dim + (u64)d] = res;
}

extern "C" __global__ void fwe_gqa_decode_q8_0(
    const float* __restrict__ query,
    const float* __restrict__ gate,
    const u8* __restrict__ keys,
    const u8* __restrict__ values,
    float* __restrict__ output,
    u32 n_pos,
    u32 q_heads,
    u32 kv_heads,
    u32 head_dim,
    u32 has_gate,
    const u32* __restrict__ selected_positions
) {
    u32 qh = blockIdx.x;
    u32 d = threadIdx.x;
    if (qh >= q_heads || d >= head_dim || n_pos == 0u) return;

    __shared__ float warp_sums[8];
    u32 group = q_heads / kv_heads;
    u32 kv_h = qh / group;
    float q_val = query[(u64)qh * (u64)head_dim + (u64)d];
    float scale = 1.0f / sqrtf((float)head_dim);

    u32 blocks_per_head = head_dim >> 5;
    u64 head_bytes = (u64)blocks_per_head * 34ull;
    u64 token_bytes = (u64)kv_heads * head_bytes;
    u32 blk = d >> 5;
    u32 in_blk = d & 31u;

    float m = -1e38f;
    float l = 0.0f;
    float acc = 0.0f;

    for (u32 i = 0u; i < n_pos; ++i) {
        u32 t = (selected_positions != 0) ? selected_positions[i] : i;
        u64 blk_off = (u64)t * token_bytes + (u64)kv_h * head_bytes + (u64)blk * 34ull;
        const u8* kb = keys + blk_off;
        float kd = f16_to_f32((u16)kb[0] | ((u16)kb[1] << 8));
        float k_val = kd * (float)((i8)kb[2u + in_blk]);

        float dot = block_reduce_sum(q_val * k_val, d, head_dim, warp_sums);
        float score = dot * scale;
        if (!isfinite(score)) {
            float nan_val = __int_as_float(0x7fc00000);
            l = nan_val;
            acc = nan_val;
        } else {
            float m_new = (i == 0u) ? score : fmaxf(m, score);
            float alpha = (i == 0u) ? 0.0f : expf(m - m_new);
            float p = expf(score - m_new);
            l = l * alpha + p;
            m = m_new;

            const u8* vb = values + blk_off;
            float vd = f16_to_f32((u16)vb[0] | ((u16)vb[1] << 8));
            float v_val = vd * (float)((i8)vb[2u + in_blk]);
            acc = acc * alpha + p * v_val;
        }
    }

    float res = acc / l;
    if (has_gate != 0u) {
        float g = gate[(u64)qh * (u64)head_dim + (u64)d];
        res *= 1.0f / (1.0f + expf(-g));
    }
    output[(u64)qh * (u64)head_dim + (u64)d] = res;
}

// ---------- Qwen4 QSA Indexer pooled-block scorer ----------
// Scores each pooled block `g in 0..g_vis` as:
//   `(1 / sqrt(head_dim)) * sum_{h=0..n_heads} ReLU(dot(q_idx[h], pooled_k[g]))`.
// Launch with block=(256, 1, 1) (8 warps per block, 1 warp per pooled block), grid=((g_vis+7)/8, 1, 1).
extern "C" __global__ void fwe_qsa_indexer_score(
    const float* __restrict__ q_idx,
    const float* __restrict__ pooled_k,
    float* __restrict__ scores_out,
    u32 g_vis,
    u32 n_heads,
    u32 head_dim
) {
    u32 warp_in_block = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 g = blockIdx.x * 8u + warp_in_block;
    if (g >= g_vis) return;

    const float* kv = pooled_k + (u64)g * (u64)head_dim;
    float sum = 0.0f;
    bool non_finite = false;

    for (u32 h = 0u; h < n_heads; ++h) {
        const float* qv = q_idx + (u64)h * (u64)head_dim;
        float part = 0.0f;
        for (u32 d = lane; d < head_dim; d += 32u) {
            part = fmaf(qv[d], kv[d], part);
        }
        part += __shfl_down_sync(0xffffffffu, part, 16);
        part += __shfl_down_sync(0xffffffffu, part, 8);
        part += __shfl_down_sync(0xffffffffu, part, 4);
        part += __shfl_down_sync(0xffffffffu, part, 2);
        part += __shfl_down_sync(0xffffffffu, part, 1);
        if (lane == 0u) {
            if (!isfinite(part)) {
                non_finite = true;
            } else if (part > 0.0f) {
                sum += part;
            }
        }
    }

    if (lane == 0u) {
        if (non_finite) {
            scores_out[g] = __int_as_float(0x7fc00000);
        } else {
            scores_out[g] = sum * (1.0f / sqrtf((float)head_dim));
        }
    }
}

// ---------- Gated DeltaNet (GDN) Conv1d + Recurrent State + Gated RMSNorm ----------

extern "C" __global__ void fwe_gdn_conv1d_silu(
    float* __restrict__ conv_window,
    const float* __restrict__ conv_weight,
    const float* __restrict__ mixed_in,
    float* __restrict__ mixed_out,
    u32 conv_dim,
    u32 conv_k
) {
    u32 ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim || conv_k == 0u) return;

    u64 base = (u64)ch * (u64)conv_k;
    float* win = conv_window + base;
    const float* w = conv_weight + base;
    float x = mixed_in[ch];

    float acc = 0.0f;
    for (u32 tap = 0u; tap + 1u < conv_k; ++tap) {
        acc = fmaf(w[tap], win[tap + 1u], acc);
    }
    acc = fmaf(w[conv_k - 1u], x, acc);
    mixed_out[ch] = acc / (1.0f + expf(-acc));

    for (u32 tap = 0u; tap + 1u < conv_k; ++tap) {
        win[tap] = win[tap + 1u];
    }
    win[conv_k - 1u] = x;
}

// Launch with grid=(nv, 1, 1), block=(dv, 1, 1), 32 <= dv <= 256, dv % 32 == 0, dk <= 256.
// decay_mode: 0 = LogA (-exp(a_param)), 1 = NegExpA (a_param).
// head_map:   0 = Grouped (vh / (nv / nk)), 1 = Cyclic (vh % nk).
// gate_mode:  0 = Silu (z * sigmoid(z)), 1 = Sigmoid (sigmoid(z)).
extern "C" __global__ void fwe_gdn_recurrent_step(
    float* __restrict__ recurrent_state,
    const float* __restrict__ mixed_conv,
    const float* __restrict__ z,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ a_param,
    const float* __restrict__ dt_bias,
    const float* __restrict__ norm_weight,
    float* __restrict__ output,
    u32 nk,
    u32 dk,
    u32 nv,
    u32 dv,
    u32 decay_mode,
    u32 head_map,
    u32 gate_mode,
    float rms_norm_eps
) {
    u32 vh = blockIdx.x;
    u32 j = threadIdx.x;
    if (vh >= nv || j >= dv || dk == 0u || dk > 256u) return;

    __shared__ float q_s[256];
    __shared__ float k_s[256];
    __shared__ double warp_sums[8];

    u32 group = nv / nk;
    u32 kh = (head_map == 0u) ? (vh / group) : (vh % nk);
    u64 key_dim = (u64)nk * (u64)dk;
    const float* q_raw = mixed_conv + (u64)kh * (u64)dk;
    const float* k_raw = mixed_conv + key_dim + (u64)kh * (u64)dk;
    const float* v_vec = mixed_conv + 2ull * key_dim + (u64)vh * (u64)dv;

    double q_sq_local = 0.0;
    double k_sq_local = 0.0;
    for (u32 i = j; i < dk; i += dv) {
        double qv = (double)q_raw[i];
        double kv = (double)k_raw[i];
        q_sq_local = fma(qv, qv, q_sq_local);
        k_sq_local = fma(kv, kv, k_sq_local);
    }
    float q_inv = (float)(1.0 / sqrt(block_reduce_sum_f64(q_sq_local, j, dv, warp_sums) + (double)QK_L2_NORM_EPS));
    float k_inv = (float)(1.0 / sqrt(block_reduce_sum_f64(k_sq_local, j, dv, warp_sums) + (double)QK_L2_NORM_EPS));
    float q_scale = 1.0f / sqrtf((float)dk);

    for (u32 i = j; i < dk; i += dv) {
        q_s[i] = (q_raw[i] * q_inv) * q_scale;
        k_s[i] = k_raw[i] * k_inv;
    }
    __syncthreads();

    // Discretize (decay, beta) in double precision matching `fwe_core::gdn::discretize_head`.
    double sp_in = (double)a[vh] + (double)dt_bias[vh];
    double sp = (sp_in > 40.0) ? sp_in : ((sp_in < -40.0) ? exp(sp_in) : log1p(exp(sp_in)));
    double g = (sp == 0.0)
        ? 0.0
        : (((decay_mode == 0u) ? -exp((double)a_param[vh]) : (double)a_param[vh]) * sp);
    float decay = (float)exp(g);
    float beta = (float)(1.0 / (1.0 + exp(-(double)b[vh])));

    float* S = recurrent_state + (u64)vh * (u64)dk * (u64)dv;
    float kv_mem = 0.0f;
    for (u32 i = 0u; i < dk; ++i) {
        float s = S[(u64)i * (u64)dv + (u64)j] * decay;
        S[(u64)i * (u64)dv + (u64)j] = s;
        kv_mem = fmaf(s, k_s[i], kv_mem);
    }

    float delta = (v_vec[j] - kv_mem) * beta;
    float out_j = 0.0f;
    for (u32 i = 0u; i < dk; ++i) {
        float s = fmaf(k_s[i], delta, S[(u64)i * (u64)dv + (u64)j]);
        S[(u64)i * (u64)dv + (u64)j] = s;
        out_j = fmaf(s, q_s[i], out_j);
    }

    // Fused gated RMSNorm matching `fwe_core::ops::rms_norm_gated` (SiLU or Sigmoid output gate).
    double out_d = (double)out_j;
    double sum_sq = block_reduce_sum_f64(out_d * out_d, j, dv, warp_sums);
    float inv_rms = (float)(1.0 / sqrt(sum_sq / (double)dv + (double)rms_norm_eps));
    float z_j = z[(u64)vh * (u64)dv + (u64)j];
    float sig_z = 1.0f / (1.0f + expf(-z_j));
    float gate_z = (gate_mode == 0u) ? (z_j * sig_z) : sig_z;
    output[(u64)vh * (u64)dv + (u64)j] = (out_j * inv_rms) * norm_weight[j] * gate_z;
}
