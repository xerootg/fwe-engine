// Micro-bench kernels for the Qwen4 QSA sparse-GQA decode step (`fwe bench-qsa`).
//
// `fwe_gqa_decode_q8_0` in `qwen35_state.cu` walks the attended positions in one serial loop per
// query head with a block-wide reduction (three `__syncthreads`) per position. The kernels here
// bound what a parallel design can reach on the same Q8_0 KV layout:
//
// - `fwe_qsa_bench_stub`: the serial loop with the block reduction cut down to one warp-level
//   shuffle tree. Its numbers are wrong (only one eighth of each dot product survives); it exists
//   only to time the serial loop without the barriers.
// - `fwe_qsa_bench_score` / `fwe_qsa_bench_prep` / `fwe_qsa_bench_recur`: the split design.
//   Scoring runs one warp per (query head, position) and keeps the exact reduction order of
//   `block_reduce_sum` (per-32-lane shuffle tree, then `((s0+s4)+(s2+s6))+((s1+s5)+(s3+s7))`
//   over the warp partials, including the additions of zero padding). The prep kernel turns the
//   scores into the running max, `alpha` and `p` per position; the max is exact so these are
//   independent of each other. The recurrence kernel then does only `l = l*alpha + p` and
//   `acc = acc*alpha + p*v` in position order, with no shuffles and no barriers.
//
// Same rules as the other units: zero host glue, zero external headers.

typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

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

// The 32-lane shuffle tree of `block_reduce_sum`; lane 0 holds the result.
__device__ __forceinline__ float warp_tree_sum(float val) {
    val += __shfl_down_sync(0xffffffffu, val, 16);
    val += __shfl_down_sync(0xffffffffu, val, 8);
    val += __shfl_down_sync(0xffffffffu, val, 4);
    val += __shfl_down_sync(0xffffffffu, val, 2);
    val += __shfl_down_sync(0xffffffffu, val, 1);
    return val;
}

// ---------- Stub: the serial loop without the block barriers ----------
// Launch exactly like `fwe_gqa_decode_q8_0`: grid=(q_heads), block=(head_dim).
extern "C" __global__ void fwe_qsa_bench_stub(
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

        float dot = warp_tree_sum(q_val * k_val);
        dot = __shfl_sync(0xffffffffu, dot, 0);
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

// ---------- Split design, kernel 1: scores ----------
// One warp per (query head, position). Launch with block=(256), grid=ceil(q_heads*n_pos/8).
// `scores[qh*n_pos + i] = scale * dot(q[qh], k[sel[i]])` in the exact `block_reduce_sum` order.
extern "C" __global__ void fwe_qsa_bench_score(
    const float* __restrict__ query,
    const u8* __restrict__ keys,
    float* __restrict__ scores,
    u32 n_pos,
    u32 q_heads,
    u32 kv_heads,
    u32 head_dim,
    const u32* __restrict__ selected_positions
) {
    u32 lane = threadIdx.x & 31u;
    u32 idx = blockIdx.x * 8u + (threadIdx.x >> 5);
    u32 total = q_heads * n_pos;
    if (idx >= total) return;
    u32 qh = idx / n_pos;
    u32 i = idx - qh * n_pos;

    u32 group = q_heads / kv_heads;
    u32 kv_h = qh / group;
    u32 blocks_per_head = head_dim >> 5;
    u64 head_bytes = (u64)blocks_per_head * 34ull;
    u64 token_bytes = (u64)kv_heads * head_bytes;
    u32 t = (selected_positions != 0) ? selected_positions[i] : i;
    const u8* kh = keys + (u64)t * token_bytes + (u64)kv_h * head_bytes;
    const float* q = query + (u64)qh * (u64)head_dim;

    // Stage 1 of `block_reduce_sum`: one shuffle tree per 32-wide block, result on lane 0.
    float w[8];
#pragma unroll
    for (u32 b = 0u; b < 8u; ++b) {
        float part = 0.0f;
        if (b < blocks_per_head) {
            const u8* kb = kh + (u64)b * 34ull;
            float kd = f16_to_f32((u16)kb[0] | ((u16)kb[1] << 8));
            float k_val = kd * (float)((i8)kb[2u + lane]);
            part = q[b * 32u + lane] * k_val;
        }
        w[b] = warp_tree_sum(part);
    }

    if (lane == 0u) {
        // Stage 2: lanes 0..7 hold the warp partials, lanes 8..31 hold zero, same tree again.
        float t0 = w[0] + 0.0f;  // += lane 16 (zero)
        float t1 = w[1] + 0.0f;
        float t2 = w[2] + 0.0f;
        float t3 = w[3] + 0.0f;
        float t4 = w[4] + 0.0f;
        float t5 = w[5] + 0.0f;
        float t6 = w[6] + 0.0f;
        float t7 = w[7] + 0.0f;
        t0 += 0.0f;  // += lane 8 (zero)
        t1 += 0.0f;
        t2 += 0.0f;
        t3 += 0.0f;
        t4 += 0.0f;
        t5 += 0.0f;
        t6 += 0.0f;
        t7 += 0.0f;
        t0 += t4;  // += lane 4
        t1 += t5;
        t2 += t6;
        t3 += t7;
        t0 += t2;  // += lane 2
        t1 += t3;
        t0 += t1;  // += lane 1
        float scale = 1.0f / sqrtf((float)head_dim);
        scores[(u64)qh * (u64)n_pos + (u64)i] = t0 * scale;
    }
}

// ---------- Split design, kernel 2: running max, alpha and p ----------
// One block of 256 threads per query head. Each thread owns a contiguous chunk of positions;
// the chunk maxima are scanned in shared memory (max is exact, so the result equals the serial
// `fmaxf` chain), then every position's `alpha = expf(m_prev - m)` and `p = expf(s - m)` is
// computed independently. A non-finite score poisons the head with NaN, as the serial kernel does.
extern "C" __global__ void fwe_qsa_bench_prep(
    const float* __restrict__ scores,
    float* __restrict__ alpha_out,
    float* __restrict__ p_out,
    u32 n_pos,
    u32 q_heads
) {
    __shared__ float chunk_max[256];
    __shared__ int any_bad;
    u32 qh = blockIdx.x;
    u32 tid = threadIdx.x;
    if (qh >= q_heads || n_pos == 0u) return;
    if (tid == 0u) any_bad = 0;
    __syncthreads();

    const float* s = scores + (u64)qh * (u64)n_pos;
    float* al = alpha_out + (u64)qh * (u64)n_pos;
    float* pp = p_out + (u64)qh * (u64)n_pos;

    u32 chunk = (n_pos + 255u) / 256u;
    u32 start = tid * chunk;
    u32 end = start + chunk;
    if (end > n_pos) end = n_pos;

    float local = 0.0f;
    bool have = start < end;
    bool bad = false;
    if (have) {
        local = s[start];
        bad = !isfinite(local);
        for (u32 i = start + 1u; i < end; ++i) {
            float v = s[i];
            bad = bad || !isfinite(v);
            local = fmaxf(local, v);
        }
    }
    if (bad) any_bad = 1;
    // -inf is the exact identity of fmaxf over finite scores (non-finite ones take the NaN path).
    chunk_max[tid] = have ? local : -__int_as_float(0x7f800000);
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
        float nan_val = __int_as_float(0x7fc00000);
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

// ---------- Split design, kernel 3: the recurrence ----------
// One warp per (query head, 32-wide block of head_dim). Launch with block=(32),
// grid=(q_heads * head_dim / 32). No shuffles and no barriers: each lane walks the positions
// in order with the same `l = l*alpha + p` and `acc = acc*alpha + p*v` as the serial kernel.
extern "C" __global__ void fwe_qsa_bench_recur(
    const float* __restrict__ gate,
    const u8* __restrict__ values,
    const float* __restrict__ alpha_in,
    const float* __restrict__ p_in,
    float* __restrict__ output,
    u32 n_pos,
    u32 q_heads,
    u32 kv_heads,
    u32 head_dim,
    u32 has_gate,
    const u32* __restrict__ selected_positions
) {
    u32 blocks_per_head = head_dim >> 5;
    u32 qh = blockIdx.x / blocks_per_head;
    u32 blk = blockIdx.x - qh * blocks_per_head;
    u32 lane = threadIdx.x;
    if (qh >= q_heads || lane >= 32u || n_pos == 0u) return;
    u32 d = blk * 32u + lane;

    u32 group = q_heads / kv_heads;
    u32 kv_h = qh / group;
    u64 head_bytes = (u64)blocks_per_head * 34ull;
    u64 token_bytes = (u64)kv_heads * head_bytes;
    const float* al = alpha_in + (u64)qh * (u64)n_pos;
    const float* pp = p_in + (u64)qh * (u64)n_pos;

    float l = 0.0f;
    float acc = 0.0f;
#pragma unroll 4
    for (u32 i = 0u; i < n_pos; ++i) {
        u32 t = (selected_positions != 0) ? selected_positions[i] : i;
        const u8* vb = values + (u64)t * token_bytes + (u64)kv_h * head_bytes + (u64)blk * 34ull;
        float vd = f16_to_f32((u16)vb[0] | ((u16)vb[1] << 8));
        float v_val = vd * (float)((i8)vb[2u + lane]);
        float alpha = al[i];
        float p = pp[i];
        l = l * alpha + p;
        acc = acc * alpha + p * v_val;
    }

    float res = acc / l;
    if (has_gate != 0u) {
        float g = gate[(u64)qh * (u64)head_dim + (u64)d];
        res *= 1.0f / (1.0f + expf(-g));
    }
    output[(u64)qh * (u64)head_dim + (u64)d] = res;
}

// ---------- Split design, kernel 3 (tiled): the recurrence with staged loads ----------
// Same math and same launch shape as `fwe_qsa_bench_recur`, but the positions are walked in
// tiles of `RECUR_TILE`: the warp first issues every load of a tile (selection, scales, alpha,
// p, and one quantized byte per lane) into shared memory, then runs the serial recurrence from
// shared memory. The serial chain is unchanged (`l = l*alpha + p`, `acc = acc*alpha + p*v` in
// position order); only the memory latency stops being paid once per position.
#define RECUR_TILE 128u

extern "C" __global__ void fwe_qsa_bench_recur_tiled(
    const float* __restrict__ gate,
    const u8* __restrict__ values,
    const float* __restrict__ alpha_in,
    const float* __restrict__ p_in,
    float* __restrict__ output,
    u32 n_pos,
    u32 q_heads,
    u32 kv_heads,
    u32 head_dim,
    u32 has_gate,
    const u32* __restrict__ selected_positions
) {
    __shared__ float s_alpha[RECUR_TILE];
    __shared__ float s_p[RECUR_TILE];
    __shared__ float s_vd[RECUR_TILE];
    __shared__ u32 s_sel[RECUR_TILE];
    __shared__ u8 s_vq[RECUR_TILE * 32u];

    u32 blocks_per_head = head_dim >> 5;
    u32 qh = blockIdx.x / blocks_per_head;
    u32 blk = blockIdx.x - qh * blocks_per_head;
    u32 lane = threadIdx.x;
    if (qh >= q_heads || lane >= 32u || n_pos == 0u) return;
    u32 d = blk * 32u + lane;

    u32 group = q_heads / kv_heads;
    u32 kv_h = qh / group;
    u64 head_bytes = (u64)blocks_per_head * 34ull;
    u64 token_bytes = (u64)kv_heads * head_bytes;
    u64 blk_base = (u64)kv_h * head_bytes + (u64)blk * 34ull;
    const float* al = alpha_in + (u64)qh * (u64)n_pos;
    const float* pp = p_in + (u64)qh * (u64)n_pos;

    float l = 0.0f;
    float acc = 0.0f;
    for (u32 base = 0u; base < n_pos; base += RECUR_TILE) {
        u32 tile = n_pos - base;
        if (tile > RECUR_TILE) tile = RECUR_TILE;

        // Phase 1: selection, alpha, p (coalesced, 4 per lane).
#pragma unroll
        for (u32 k = 0u; k < RECUR_TILE / 32u; ++k) {
            u32 j = k * 32u + lane;
            if (j < tile) {
                u32 i = base + j;
                s_sel[j] = (selected_positions != 0) ? selected_positions[i] : i;
                s_alpha[j] = al[i];
                s_p[j] = pp[i];
            }
        }
        __syncwarp();
        // Phase 2: one quantized byte per lane per position, plus the block scale (4 per lane).
#pragma unroll 16
        for (u32 j = 0u; j < RECUR_TILE; ++j) {
            if (j < tile) {
                const u8* vb = values + (u64)s_sel[j] * token_bytes + blk_base;
                s_vq[j * 32u + lane] = vb[2u + lane];
            }
        }
#pragma unroll
        for (u32 k = 0u; k < RECUR_TILE / 32u; ++k) {
            u32 j = k * 32u + lane;
            if (j < tile) {
                const u8* vb = values + (u64)s_sel[j] * token_bytes + blk_base;
                s_vd[j] = f16_to_f32((u16)vb[0] | ((u16)vb[1] << 8));
            }
        }
        __syncwarp();
        // Phase 3: the serial recurrence from shared memory.
        for (u32 j = 0u; j < tile; ++j) {
            float v_val = s_vd[j] * (float)((i8)s_vq[j * 32u + lane]);
            float alpha = s_alpha[j];
            float p = s_p[j];
            l = l * alpha + p;
            acc = acc * alpha + p * v_val;
        }
        __syncwarp();
    }

    float res = acc / l;
    if (has_gate != 0u) {
        float g = gate[(u64)qh * (u64)head_dim + (u64)d];
        res *= 1.0f / (1.0f + expf(-g));
    }
    output[(u64)qh * (u64)head_dim + (u64)d] = res;
}

// ---------- Split design, kernel 3 (pipelined): loader warps feed one compute warp ----------
// Block of 160 threads per (query head, 32-wide block of head_dim): warp 0 runs the serial
// recurrence on one tile of `RECUR_TILE` positions from shared memory while warps 1..4 fetch
// the next tile into the other buffer (16 threads per position, one u16 each, so every Q8_0
// block comes in as whole sectors). Same math as `fwe_qsa_bench_recur`.
#define PIPE_THREADS 160u
#define PIPE_WORDS 17u

__device__ __forceinline__ void pipe_load_tile(
    u32 loader,
    u32 n_loaders,
    u32 base,
    u32 tile,
    const u8* __restrict__ values,
    const float* __restrict__ al,
    const float* __restrict__ pp,
    const u32* __restrict__ selected_positions,
    u64 token_bytes,
    u64 blk_base,
    float* s_alpha,
    float* s_p,
    u16* s_raw
) {
    for (u32 j = loader; j < tile; j += n_loaders) {
        u32 i = base + j;
        s_alpha[j] = al[i];
        s_p[j] = pp[i];
    }
    // 16 threads per position: words 0..15 from thread `word`, word 16 from thread 0 of the
    // group. The selection index is re-read from global memory (one broadcast load per group)
    // so the loader warps never wait on each other.
    u32 word = loader & 15u;
    u32 slot = loader >> 4;
    u32 slots = n_loaders >> 4;
    for (u32 j = slot; j < tile; j += slots) {
        u32 i = base + j;
        u32 t = (selected_positions != 0) ? selected_positions[i] : i;
        const u16* vb = (const u16*)(values + (u64)t * token_bytes + blk_base);
        s_raw[j * PIPE_WORDS + word] = vb[word];
        if (word == 0u) {
            s_raw[j * PIPE_WORDS + 16u] = vb[16];
        }
    }
}

extern "C" __global__ void fwe_qsa_bench_recur_pipe(
    const float* __restrict__ gate,
    const u8* __restrict__ values,
    const float* __restrict__ alpha_in,
    const float* __restrict__ p_in,
    float* __restrict__ output,
    u32 n_pos,
    u32 q_heads,
    u32 kv_heads,
    u32 head_dim,
    u32 has_gate,
    const u32* __restrict__ selected_positions
) {
    __shared__ float s_alpha[2][RECUR_TILE];
    __shared__ float s_p[2][RECUR_TILE];
    __shared__ __align__(4) u16 s_raw[2][RECUR_TILE * PIPE_WORDS];

    u32 blocks_per_head = head_dim >> 5;
    u32 qh = blockIdx.x / blocks_per_head;
    u32 blk = blockIdx.x - qh * blocks_per_head;
    u32 tid = threadIdx.x;
    if (qh >= q_heads || n_pos == 0u) return;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 d = blk * 32u + lane;

    u32 group = q_heads / kv_heads;
    u32 kv_h = qh / group;
    u64 head_bytes = (u64)blocks_per_head * 34ull;
    u64 token_bytes = (u64)kv_heads * head_bytes;
    u64 blk_base = (u64)kv_h * head_bytes + (u64)blk * 34ull;
    const float* al = alpha_in + (u64)qh * (u64)n_pos;
    const float* pp = p_in + (u64)qh * (u64)n_pos;

    // Prologue: every thread helps with the first tile.
    u32 first = n_pos < RECUR_TILE ? n_pos : RECUR_TILE;
    pipe_load_tile(tid, PIPE_THREADS, 0u, first, values, al, pp, selected_positions,
                   token_bytes, blk_base, s_alpha[0], s_p[0], s_raw[0]);
    __syncthreads();

    float l = 0.0f;
    float acc = 0.0f;
    u32 buf = 0u;
    for (u32 base = 0u; base < n_pos; base += RECUR_TILE) {
        u32 tile = n_pos - base;
        if (tile > RECUR_TILE) tile = RECUR_TILE;
        u32 next_base = base + RECUR_TILE;
        if (warp == 0u) {
            const float* a = s_alpha[buf];
            const float* p = s_p[buf];
            const u8* raw = (const u8*)s_raw[buf];
            for (u32 j = 0u; j < tile; ++j) {
                const u8* vb = raw + j * (PIPE_WORDS * 2u);
                float vd = f16_to_f32((u16)vb[0] | ((u16)vb[1] << 8));
                float v_val = vd * (float)((i8)vb[2u + lane]);
                float alpha = a[j];
                float pj = p[j];
                l = l * alpha + pj;
                acc = acc * alpha + pj * v_val;
            }
        } else if (next_base < n_pos) {
            u32 next_tile = n_pos - next_base;
            if (next_tile > RECUR_TILE) next_tile = RECUR_TILE;
            pipe_load_tile(tid - 32u, PIPE_THREADS - 32u, next_base, next_tile, values, al, pp,
                           selected_positions, token_bytes, blk_base, s_alpha[buf ^ 1u],
                           s_p[buf ^ 1u], s_raw[buf ^ 1u]);
        }
        __syncthreads();
        buf ^= 1u;
    }

    if (warp != 0u) return;
    float res = acc / l;
    if (has_gate != 0u) {
        float g = gate[(u64)qh * (u64)head_dim + (u64)d];
        res *= 1.0f / (1.0f + expf(-g));
    }
    output[(u64)qh * (u64)head_dim + (u64)d] = res;
}
