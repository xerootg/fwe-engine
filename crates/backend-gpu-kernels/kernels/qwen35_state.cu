// Minimal portable GPU kernels for Qwen3.8 full-attention KV cache (F32/F16/Q8_0),
// online Flash-Decoding gated GQA, and Gated DeltaNet (Conv1d + recurrent state + gated RMSNorm).
// Zero C++ host glue and zero external headers: vendor prelude is prepended at runtime compile.

__device__ __constant__ float F16_MAX_FINITE = 65504.0f;
__device__ __constant__ float Q8_0_MAX_FINITE = 65504.0f * 127.0f;
__device__ __constant__ float QK_L2_NORM_EPS = 1e-6f;

__device__ __forceinline__ float clamp_f32(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even matching `fwe_core::quant::f32_to_f16`.
__device__ __forceinline__ u16 f32_to_f16(float x) {
    u32 bits = fwe_float_as_uint(x);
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

__device__ __forceinline__ double block_reduce_sum_f64(
    double val,
    u32 tid,
    u32 n_threads,
    double* warp_sums
) {
    val += fwe_shfl_down_sync(FWE_FULL_MASK, val, 16);
    val += fwe_shfl_down_sync(FWE_FULL_MASK, val, 8);
    val += fwe_shfl_down_sync(FWE_FULL_MASK, val, 4);
    val += fwe_shfl_down_sync(FWE_FULL_MASK, val, 2);
    val += fwe_shfl_down_sync(FWE_FULL_MASK, val, 1);

    u32 lane = tid & (FWE_WARP - 1u);
    u32 warp_id = tid / FWE_WARP;
    u32 n_warps = n_threads / FWE_WARP;
    if (lane == 0u) {
        warp_sums[warp_id] = val;
    }
    __syncthreads();

    double total = 0.0;
    if (warp_id == 0u) {
        total = (lane < n_warps) ? warp_sums[lane] : 0.0;
        total += fwe_shfl_down_sync(FWE_FULL_MASK, total, 16);
        total += fwe_shfl_down_sync(FWE_FULL_MASK, total, 8);
        total += fwe_shfl_down_sync(FWE_FULL_MASK, total, 4);
        total += fwe_shfl_down_sync(FWE_FULL_MASK, total, 2);
        total += fwe_shfl_down_sync(FWE_FULL_MASK, total, 1);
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
// Each appends `n_tokens` consecutive tokens at `pos..pos + n_tokens`; `k_in` and `v_in` are
// `[n_tokens][stride]` (or `[n_tokens][blocks_per_token * 32]` for Q8_0).

extern "C" __global__ void fwe_kv_append_f32(
    float* __restrict__ keys,
    float* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    u32 pos,
    u32 stride,
    u32 n_tokens
) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= stride * n_tokens) return;
    u32 tok = idx / stride;
    u32 e = idx - tok * stride;
    u64 dst = (u64)(pos + tok) * (u64)stride + (u64)e;
    keys[dst] = k_in[idx];
    values[dst] = v_in[idx];
}

extern "C" __global__ void fwe_kv_append_f16(
    u16* __restrict__ keys,
    u16* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    u32 pos,
    u32 stride,
    u32 n_tokens
) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= stride * n_tokens) return;
    u32 tok = idx / stride;
    u32 e = idx - tok * stride;
    u64 dst = (u64)(pos + tok) * (u64)stride + (u64)e;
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
    amax = fmaxf(amax, fwe_shfl_xor_sync(FWE_FULL_MASK, amax, 16));
    amax = fmaxf(amax, fwe_shfl_xor_sync(FWE_FULL_MASK, amax, 8));
    amax = fmaxf(amax, fwe_shfl_xor_sync(FWE_FULL_MASK, amax, 4));
    amax = fmaxf(amax, fwe_shfl_xor_sync(FWE_FULL_MASK, amax, 2));
    amax = fmaxf(amax, fwe_shfl_xor_sync(FWE_FULL_MASK, amax, 1));

    if (amax == 0.0f) {
        if (lane == 0u) {
            dst_block[0] = 0u;
            dst_block[1] = 0u;
        }
        dst_block[2u + lane] = 0u;
        return;
    }

    u16 d_f16 = f32_to_f16(amax / 127.0f);
    float d_eff = fwe_f16_to_f32(d_f16);
    if (d_eff == 0.0f || !fwe_isfinite_f32(d_eff)) {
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

// Launch with grid=(n_tokens * blocks_per_token, 1, 1), block=(32, 1, 1) where
// blocks_per_token = stride / 32.
extern "C" __global__ void fwe_kv_append_q8_0(
    u8* __restrict__ keys,
    u8* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    u32 pos,
    u32 blocks_per_token,
    u32 n_tokens
) {
    u32 b = blockIdx.x;
    u32 lane = threadIdx.x;
    if (b >= blocks_per_token * n_tokens || lane >= FWE_WARP) return;
    u32 tok = b / blocks_per_token;
    u32 bb = b - tok * blocks_per_token;
    u64 token_bytes = (u64)blocks_per_token * 34ull;
    u64 off = (u64)(pos + tok) * token_bytes + (u64)bb * 34ull;
    quantize_q8_0_warp(k_in + (u64)b * 32ull, keys + off, lane);
    quantize_q8_0_warp(v_in + (u64)b * 32ull, values + off, lane);
}

// ---------- Decode attention (dense GQA and sparse QSA) over K columns ----------
//
// One step attends `n_cols` query columns against the KV cache in three launches that share a
// column table. Column `c` of the table holds `n_pos` (positions it attends), `sel_off`
// (`COL_DENSE` for the causal prefix `0..n_pos`, else the start of its position list in `sel`) and
// `score_off` (where its `[q_heads][n_pos]` block starts in `scores`, `alpha` and `p`).
//
// 1. `fwe_qsa_score`: one warp per (column, query head, position). The dot product keeps the
//    reduction order of a 32-lane shuffle tree per 32-wide block followed by the same tree over
//    the block partials (zero padding included), so the score equals a block-wide reduction over
//    `head_dim` threads bit for bit.
// 2. `fwe_qsa_prep`: one block per (column, query head) turns the scores into the running maximum
//    (exact, so it can be scanned in parallel), `alpha_i = expf(m_{i-1} - m_i)` and
//    `p_i = expf(s_i - m_i)`.
// 3. `fwe_qsa_recur`: one block per (column, query head, 32-wide block of `head_dim`) runs the
//    online-softmax recurrence `l = l*alpha + p`, `acc = acc*alpha + p*v` in position order from
//    shared-memory tiles that four loader warps fill one tile ahead, then applies the output gate.
//
// `kv_kind` selects the cache element format: 0 = F32, 1 = F16, 2 = Q8_0 (34-byte blocks).

#define KV_KIND_F32 0u
#define KV_KIND_F16 1u
#define KV_KIND_Q8_0 2u
#define COL_TAB_STRIDE 3u
#define COL_DENSE 0xffffffffu

// Bytes of one 32-element block of one head in the KV cache.
__device__ __forceinline__ u32 kv_block_bytes(u32 kv_kind) {
    return kv_kind == KV_KIND_Q8_0 ? 34u : (kv_kind == KV_KIND_F16 ? 64u : 128u);
}

// Element `lane` of the 32-element block whose raw bytes start at `blk`.
__device__ __forceinline__ float kv_block_elem(u32 kv_kind, const u8* blk, u32 lane) {
    if (kv_kind == KV_KIND_Q8_0) {
        float d = fwe_f16_to_f32((u16)blk[0] | ((u16)blk[1] << 8));
        return d * (float)((i8)blk[2u + lane]);
    }
    if (kv_kind == KV_KIND_F16) {
        return fwe_f16_to_f32(((const u16*)blk)[lane]);
    }
    return ((const float*)blk)[lane];
}

// 32-lane shuffle tree; lane 0 holds the sum.
__device__ __forceinline__ float warp_tree_sum(float val) {
    val += fwe_shfl_down_sync(FWE_FULL_MASK, val, 16);
    val += fwe_shfl_down_sync(FWE_FULL_MASK, val, 8);
    val += fwe_shfl_down_sync(FWE_FULL_MASK, val, 4);
    val += fwe_shfl_down_sync(FWE_FULL_MASK, val, 2);
    val += fwe_shfl_down_sync(FWE_FULL_MASK, val, 1);
    return val;
}

// Launch with block=(256, 1, 1), grid=ceil(n_cols * q_heads * max_n_pos / 8), where `max_n_pos`
// is the largest `n_pos` in the column table. `query` is `[n_cols][q_heads * head_dim]`.
extern "C" __global__ void fwe_qsa_score(
    const float* __restrict__ query,
    const u8* __restrict__ keys,
    const u32* __restrict__ sel,
    const u32* __restrict__ col_tab,
    float* __restrict__ scores,
    u32 n_cols,
    u32 max_n_pos,
    u32 q_heads,
    u32 kv_heads,
    u32 head_dim,
    u32 kv_kind
) {
    u32 lane = threadIdx.x & 31u;
    u64 idx64 = (u64)blockIdx.x * 8ull + (u64)(threadIdx.x >> 5);
    u64 per_col = (u64)q_heads * (u64)max_n_pos;
    if (idx64 >= (u64)n_cols * per_col) return;
    u32 c = (u32)(idx64 / per_col);
    u64 rem = idx64 - (u64)c * per_col;
    u32 qh = (u32)(rem / (u64)max_n_pos);
    u32 i = (u32)(rem - (u64)qh * (u64)max_n_pos);
    u32 n_pos = col_tab[c * COL_TAB_STRIDE];
    if (i >= n_pos) return;
    u32 sel_off = col_tab[c * COL_TAB_STRIDE + 1u];
    u32 t = (sel_off == COL_DENSE) ? i : sel[sel_off + i];

    u32 group = q_heads / kv_heads;
    u32 kv_h = qh / group;
    u32 blocks_per_head = head_dim >> 5;
    u32 block_bytes = kv_block_bytes(kv_kind);
    u64 head_bytes = (u64)blocks_per_head * (u64)block_bytes;
    u64 token_bytes = (u64)kv_heads * head_bytes;
    const u8* kh = keys + (u64)t * token_bytes + (u64)kv_h * head_bytes;
    const float* q = query + ((u64)c * (u64)q_heads + (u64)qh) * (u64)head_dim;

    // Stage 1: one shuffle tree per 32-wide block, result on lane 0. Blocks past `head_dim`
    // contribute the zero a block-wide reduction's idle warps would.
    float w[8];
#pragma unroll
    for (u32 b = 0u; b < 8u; ++b) {
        float part = 0.0f;
        if (b < blocks_per_head) {
            float k_val = kv_block_elem(kv_kind, kh + (u64)b * (u64)block_bytes, lane);
            part = q[b * 32u + lane] * k_val;
        }
        w[b] = warp_tree_sum(part);
    }

    if (lane == 0u) {
        // Stage 2: the same tree over the eight partials sitting in lanes 0..7 of a warp whose
        // lanes 8..31 hold zero, written out step by step (`+= lane 16`, `+= lane 8`, ...).
        float t0 = w[0] + 0.0f;
        float t1 = w[1] + 0.0f;
        float t2 = w[2] + 0.0f;
        float t3 = w[3] + 0.0f;
        float t4 = w[4] + 0.0f;
        float t5 = w[5] + 0.0f;
        float t6 = w[6] + 0.0f;
        float t7 = w[7] + 0.0f;
        t0 += 0.0f;
        t1 += 0.0f;
        t2 += 0.0f;
        t3 += 0.0f;
        t4 += 0.0f;
        t5 += 0.0f;
        t6 += 0.0f;
        t7 += 0.0f;
        t0 += t4;
        t1 += t5;
        t2 += t6;
        t3 += t7;
        t0 += t2;
        t1 += t3;
        t0 += t1;
        float scale = 1.0f / sqrtf((float)head_dim);
        u32 score_off = col_tab[c * COL_TAB_STRIDE + 2u];
        scores[(u64)score_off + (u64)qh * (u64)n_pos + (u64)i] = t0 * scale;
    }
}

// Launch with block=(256, 1, 1), grid=(n_cols * q_heads). Each thread owns a contiguous chunk of
// positions; the chunk maxima are scanned in shared memory, then every position's `alpha` and `p`
// follow independently. A non-finite score poisons the whole (column, head) with NaN, which the
// host rejects exactly as it rejects a non-finite result.
extern "C" __global__ void fwe_qsa_prep(
    const float* __restrict__ scores,
    float* __restrict__ alpha_out,
    float* __restrict__ p_out,
    const u32* __restrict__ col_tab,
    u32 n_cols,
    u32 q_heads
) {
    __shared__ float chunk_max[256];
    __shared__ int any_bad;
    u32 tid = threadIdx.x;
    if (blockIdx.x >= n_cols * q_heads) return;
    u32 c = blockIdx.x / q_heads;
    u32 qh = blockIdx.x - c * q_heads;
    u32 n_pos = col_tab[c * COL_TAB_STRIDE];
    if (n_pos == 0u) return;
    u64 base = (u64)col_tab[c * COL_TAB_STRIDE + 2u] + (u64)qh * (u64)n_pos;
    if (tid == 0u) any_bad = 0;
    __syncthreads();

    const float* s = scores + base;
    float* al = alpha_out + base;
    float* pp = p_out + base;

    u32 chunk = (n_pos + 255u) / 256u;
    u32 start = tid * chunk;
    u32 end = start + chunk;
    if (end > n_pos) end = n_pos;

    float local = 0.0f;
    bool have = start < end;
    bool bad = false;
    if (have) {
        local = s[start];
        bad = !fwe_isfinite_f32(local);
        for (u32 i = start + 1u; i < end; ++i) {
            float v = s[i];
            bad = bad || !fwe_isfinite_f32(v);
            local = fmaxf(local, v);
        }
    }
    if (bad) any_bad = 1;
    // -inf is the identity of fmaxf over finite scores (non-finite ones take the NaN path).
    chunk_max[tid] = have ? local : -fwe_int_as_float(0x7f800000);
    __syncthreads();

    // Inclusive Hillis-Steele scan over the chunk maxima.
    for (u32 off = 1u; off < 256u; off <<= 1u) {
        float prev = chunk_max[tid];
        if (tid >= off) prev = fmaxf(prev, chunk_max[tid - off]);
        __syncthreads();
        chunk_max[tid] = prev;
        __syncthreads();
    }

    if (any_bad != 0) {
        float nan_val = fwe_int_as_float(0x7fc00000);
        for (u32 i = start; i < end; ++i) {
            al[i] = nan_val;
            pp[i] = nan_val;
        }
        return;
    }
    if (!have) return;

    float m_prev = (tid == 0u) ? 0.0f : chunk_max[tid - 1u];
    for (u32 i = start; i < end; ++i) {
        float score = s[i];
        float m_new = (i == 0u) ? score : fmaxf(m_prev, score);
        al[i] = (i == 0u) ? 0.0f : expf(m_prev - m_new);
        pp[i] = expf(score - m_new);
        m_prev = m_new;
    }
}

// Recurrence tiling: `RECUR_TILE` positions per shared-memory tile, one compute warp plus four
// loader warps per block. Dynamic shared memory per block, in this order:
//   float alpha[2][RECUR_TILE], float p[2][RECUR_TILE], u16 raw[2][RECUR_TILE * words]
// where `words = kv_block_bytes(kv_kind) / 2` (17 for Q8_0, 32 for F16, 64 for F32).
#define RECUR_TILE 128u
#define RECUR_THREADS 160u

__device__ __forceinline__ void recur_load_tile(
    u32 loader,
    u32 n_loaders,
    u32 base,
    u32 tile,
    const u8* __restrict__ values,
    const float* __restrict__ al,
    const float* __restrict__ pp,
    const u32* __restrict__ sel_col,
    u64 token_bytes,
    u64 blk_base,
    u32 words,
    float* s_alpha,
    float* s_p,
    u16* s_raw
) {
    for (u32 j = loader; j < tile; j += n_loaders) {
        u32 i = base + j;
        s_alpha[j] = al[i];
        s_p[j] = pp[i];
    }
    // 16 threads per position, one u16 word each per pass, so every value block arrives as whole
    // sectors. The selection index is re-read per group (one broadcast load) so loader warps
    // never wait on each other.
    u32 word = loader & 15u;
    u32 slot = loader >> 4;
    u32 slots = n_loaders >> 4;
    for (u32 j = slot; j < tile; j += slots) {
        u32 i = base + j;
        u32 t = (sel_col != 0) ? sel_col[i] : i;
        const u16* vb = (const u16*)(values + (u64)t * token_bytes + blk_base);
        for (u32 w = word; w < words; w += 16u) {
            s_raw[j * words + w] = vb[w];
        }
    }
}

// Launch with block=(RECUR_THREADS, 1, 1), grid=(n_cols * q_heads * head_dim / 32), and the
// dynamic shared memory described above. `gate` and `output` are `[n_cols][q_heads * head_dim]`.
extern "C" __global__ void fwe_qsa_recur(
    const float* __restrict__ gate,
    const u8* __restrict__ values,
    const float* __restrict__ alpha_in,
    const float* __restrict__ p_in,
    const u32* __restrict__ sel,
    const u32* __restrict__ col_tab,
    float* __restrict__ output,
    u32 n_cols,
    u32 q_heads,
    u32 kv_heads,
    u32 head_dim,
    u32 has_gate,
    u32 kv_kind
) {
    extern __shared__ __align__(16) unsigned char recur_smem[];
    float* s_alpha = (float*)recur_smem;
    float* s_p = s_alpha + 2u * RECUR_TILE;
    u16* s_raw = (u16*)(s_p + 2u * RECUR_TILE);

    u32 blocks_per_head = head_dim >> 5;
    u32 per_col = q_heads * blocks_per_head;
    if (blockIdx.x >= n_cols * per_col) return;
    u32 c = blockIdx.x / per_col;
    u32 rem = blockIdx.x - c * per_col;
    u32 qh = rem / blocks_per_head;
    u32 blk = rem - qh * blocks_per_head;
    u32 n_pos = col_tab[c * COL_TAB_STRIDE];
    if (n_pos == 0u) return;
    u32 sel_off = col_tab[c * COL_TAB_STRIDE + 1u];
    const u32* sel_col = (sel_off == COL_DENSE) ? (const u32*)0 : sel + sel_off;
    u64 base_off = (u64)col_tab[c * COL_TAB_STRIDE + 2u] + (u64)qh * (u64)n_pos;

    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 d = blk * 32u + lane;

    u32 group = q_heads / kv_heads;
    u32 kv_h = qh / group;
    u32 block_bytes = kv_block_bytes(kv_kind);
    u32 words = block_bytes >> 1;
    u64 head_bytes = (u64)blocks_per_head * (u64)block_bytes;
    u64 token_bytes = (u64)kv_heads * head_bytes;
    u64 blk_base = (u64)kv_h * head_bytes + (u64)blk * (u64)block_bytes;
    const float* al = alpha_in + base_off;
    const float* pp = p_in + base_off;
    u32 raw_stride = RECUR_TILE * words;

    // Prologue: every thread helps with the first tile.
    u32 first = n_pos < RECUR_TILE ? n_pos : RECUR_TILE;
    recur_load_tile(tid, RECUR_THREADS, 0u, first, values, al, pp, sel_col, token_bytes,
                    blk_base, words, s_alpha, s_p, s_raw);
    __syncthreads();

    float l = 0.0f;
    float acc = 0.0f;
    u32 buf = 0u;
    for (u32 base = 0u; base < n_pos; base += RECUR_TILE) {
        u32 tile = n_pos - base;
        if (tile > RECUR_TILE) tile = RECUR_TILE;
        u32 next_base = base + RECUR_TILE;
        if (warp == 0u) {
            const float* a = s_alpha + buf * RECUR_TILE;
            const float* p = s_p + buf * RECUR_TILE;
            const u8* raw = (const u8*)(s_raw + buf * raw_stride);
            for (u32 j = 0u; j < tile; ++j) {
                float v_val = kv_block_elem(kv_kind, raw + j * block_bytes, lane);
                float alpha = a[j];
                float pj = p[j];
                l = l * alpha + pj;
                acc = acc * alpha + pj * v_val;
            }
        } else if (next_base < n_pos) {
            u32 next_tile = n_pos - next_base;
            if (next_tile > RECUR_TILE) next_tile = RECUR_TILE;
            u32 nb = buf ^ 1u;
            recur_load_tile(tid - 32u, RECUR_THREADS - 32u, next_base, next_tile, values, al, pp,
                            sel_col, token_bytes, blk_base, words, s_alpha + nb * RECUR_TILE,
                            s_p + nb * RECUR_TILE, s_raw + nb * raw_stride);
        }
        __syncthreads();
        buf ^= 1u;
    }

    if (warp != 0u) return;
    u64 out_idx = ((u64)c * (u64)q_heads + (u64)qh) * (u64)head_dim + (u64)d;
    float res = acc / l;
    if (has_gate != 0u) {
        float g = gate[out_idx];
        res *= 1.0f / (1.0f + expf(-g));
    }
    output[out_idx] = res;
}

// ---------- Qwen4 QSA Indexer pooled-block scorer ----------
// Scores each pooled block `g in 0..g_vis` for each of `n_cols` indexer queries as:
//   `(1 / sqrt(head_dim)) * sum_{h=0..n_heads} ReLU(dot(q_idx[c][h], pooled_k[g]))`.
// Launch with block=(256, 1, 1) (8 warps per block, 1 warp per (column, pooled block)),
// grid=ceil(n_cols * g_vis / 8). `q_idx` is `[n_cols][n_heads * head_dim]`, `scores_out` is
// `[n_cols][g_vis]`.
extern "C" __global__ void fwe_qsa_indexer_score(
    const float* __restrict__ q_idx,
    const float* __restrict__ pooled_k,
    float* __restrict__ scores_out,
    u32 g_vis,
    u32 n_heads,
    u32 head_dim,
    u32 n_cols
) {
    u32 warp_in_block = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u64 idx = (u64)blockIdx.x * 8ull + (u64)warp_in_block;
    if (idx >= (u64)n_cols * (u64)g_vis) return;
    u32 c = (u32)(idx / (u64)g_vis);
    u32 g = (u32)(idx - (u64)c * (u64)g_vis);

    const float* kv = pooled_k + (u64)g * (u64)head_dim;
    const float* qc = q_idx + (u64)c * (u64)n_heads * (u64)head_dim;
    float sum = 0.0f;
    bool non_finite = false;

    for (u32 h = 0u; h < n_heads; ++h) {
        const float* qv = qc + (u64)h * (u64)head_dim;
        float part = 0.0f;
        for (u32 d = lane; d < head_dim; d += FWE_WARP) {
            part = fwe_fma_f32(qv[d], kv[d], part);
        }
        part = warp_tree_sum(part);
        if (lane == 0u) {
            if (!fwe_isfinite_f32(part)) {
                non_finite = true;
            } else if (part > 0.0f) {
                sum += part;
            }
        }
    }

    if (lane == 0u) {
        if (non_finite) {
            scores_out[idx] = fwe_int_as_float(0x7fc00000);
        } else {
            scores_out[idx] = sum * (1.0f / sqrtf((float)head_dim));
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
        acc = fwe_fma_f32(w[tap], win[tap + 1u], acc);
    }
    acc = fwe_fma_f32(w[conv_k - 1u], x, acc);
    mixed_out[ch] = acc / (1.0f + expf(-acc));

    for (u32 tap = 0u; tap + 1u < conv_k; ++tap) {
        win[tap] = win[tap + 1u];
    }
    win[conv_k - 1u] = x;
}

// Launch with grid=(nv, 1, 1), block=(dv, 1, 1), 32 <= dv <= 256, dv % 32 == 0, dk <= 256,
// dynamic shared memory = dk * dv * 4 bytes (one value head's recurrent state).
// decay_mode: 0 = LogA (-exp(a_param)), 1 = NegExpA (a_param).
// head_map:   0 = Grouped (vh / (nv / nk)), 1 = Cyclic (vh % nk).
// gate_mode:  0 = Silu (z * sigmoid(z)), 1 = Sigmoid (sigmoid(z)).
// The whole column tile runs inside one launch: the head's state is loaded into shared memory
// once and every column updates it in place, so the per-column math and its order are exactly
// the sequential per-column kernel's while the state crosses global memory once per tile
// instead of once per column. When `snap_col < k_cols` the state as of column `snap_col` is
// also written to `snap_state` (same per-head slice layout as `recurrent_state`).
extern "C" __global__ void fwe_gdn_recurrent_tile(
    float* __restrict__ recurrent_state,
    const float* __restrict__ mixed_conv,
    u32 conv_stride,
    const float* __restrict__ z,
    u32 z_stride,
    const float* __restrict__ a,
    u32 a_stride,
    const float* __restrict__ b,
    u32 b_stride,
    const float* __restrict__ a_param,
    const float* __restrict__ dt_bias,
    const float* __restrict__ norm_weight,
    float* __restrict__ output,
    u32 out_stride,
    u32 nk,
    u32 dk,
    u32 nv,
    u32 dv,
    u32 decay_mode,
    u32 head_map,
    u32 gate_mode,
    float rms_norm_eps,
    u32 k_cols,
    u32 snap_col,
    float* __restrict__ snap_state
) {
    u32 vh = blockIdx.x;
    u32 j = threadIdx.x;
    if (vh >= nv || j >= dv || dk == 0u || dk > 256u) return;

    __shared__ float q_s[256];
    __shared__ float k_s[256];
    __shared__ double warp_sums[8];

    extern __shared__ float tile_s[];

    u32 group = nv / nk;
    u32 kh = (head_map == 0u) ? (vh / group) : (vh % nk);
    u64 key_dim = (u64)nk * (u64)dk;
    u64 state_base = (u64)vh * (u64)dk * (u64)dv;

    for (u32 i = 0u; i < dk; ++i) {
        tile_s[(u64)i * (u64)dv + (u64)j] = recurrent_state[state_base + (u64)i * (u64)dv + (u64)j];
    }
    __syncthreads();

    for (u32 c = 0u; c < k_cols; ++c) {
        const float* mixed_c = mixed_conv + (u64)c * (u64)conv_stride;
        const float* q_raw = mixed_c + (u64)kh * (u64)dk;
        const float* k_raw = mixed_c + key_dim + (u64)kh * (u64)dk;
        const float* v_vec = mixed_c + 2ull * key_dim + (u64)vh * (u64)dv;

        double q_sq_local = 0.0;
        double k_sq_local = 0.0;
        for (u32 i = j; i < dk; i += dv) {
            double qv = (double)q_raw[i];
            double kv = (double)k_raw[i];
            q_sq_local = fwe_fma_f64(qv, qv, q_sq_local);
            k_sq_local = fwe_fma_f64(kv, kv, k_sq_local);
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
        double sp_in = (double)a[(u64)c * (u64)a_stride + (u64)vh] + (double)dt_bias[vh];
        double sp = (sp_in > 40.0) ? sp_in : ((sp_in < -40.0) ? exp(sp_in) : log1p(exp(sp_in)));
        double g = (sp == 0.0)
            ? 0.0
            : (((decay_mode == 0u) ? -exp((double)a_param[vh]) : (double)a_param[vh]) * sp);
        float decay = (float)exp(g);
        float beta = (float)(1.0 / (1.0 + exp(-(double)b[(u64)c * (u64)b_stride + (u64)vh])));

        float kv_mem = 0.0f;
        for (u32 i = 0u; i < dk; ++i) {
            float s = tile_s[(u64)i * (u64)dv + (u64)j] * decay;
            tile_s[(u64)i * (u64)dv + (u64)j] = s;
            kv_mem = fwe_fma_f32(s, k_s[i], kv_mem);
        }

        float delta = (v_vec[j] - kv_mem) * beta;
        float out_j = 0.0f;
        for (u32 i = 0u; i < dk; ++i) {
            float s = fwe_fma_f32(k_s[i], delta, tile_s[(u64)i * (u64)dv + (u64)j]);
            tile_s[(u64)i * (u64)dv + (u64)j] = s;
            out_j = fwe_fma_f32(s, q_s[i], out_j);
        }

        if (c == snap_col) {
            for (u32 i = 0u; i < dk; ++i) {
                snap_state[state_base + (u64)i * (u64)dv + (u64)j] =
                    tile_s[(u64)i * (u64)dv + (u64)j];
            }
        }

        // Fused gated RMSNorm matching `fwe_core::ops::rms_norm_gated` (SiLU or Sigmoid output gate).
        if (vh == 0u) && (j == 0u) {
            printf(
                "DBG c=%u decay=%f beta=%f kv=%f delta=%f out=%f a0=%f b0=%f z0=%f q0=%f k0=%f s00=%f\n",
                c, decay, beta, kv_mem, delta, out_j, a[(u64)c * (u64)a_stride], b[(u64)c * (u64)b_stride], z[(u64)c * (u64)z_stride], q_s[0], k_s[0], tile_s[0]
            );
        }
        double out_d = (double)out_j;
        double sum_sq = block_reduce_sum_f64(out_d * out_d, j, dv, warp_sums);
        float inv_rms = (float)(1.0 / sqrt(sum_sq / (double)dv + (double)rms_norm_eps));
        float z_j = z[(u64)c * (u64)z_stride + (u64)vh * (u64)dv + (u64)j];
        float sig_z = 1.0f / (1.0f + expf(-z_j));
        float gate_z = (gate_mode == 0u) ? (z_j * sig_z) : sig_z;
        output[(u64)c * (u64)out_stride + (u64)vh * (u64)dv + (u64)j] =
            (out_j * inv_rms) * norm_weight[j] * gate_z;
    }

    for (u32 i = 0u; i < dk; ++i) {
        recurrent_state[state_base + (u64)i * (u64)dv + (u64)j] = tile_s[(u64)i * (u64)dv + (u64)j];
    }
}
