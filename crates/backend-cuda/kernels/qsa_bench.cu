// Reference kernel for `fwe bench-qsa`: the serial decode attention step the engine's split
// kernels (`fwe_qsa_score` / `fwe_qsa_prep` / `fwe_qsa_recur` in `qwen35_state.cu`) must match
// bit for bit. One block of `head_dim` threads per query head walks the attended positions in
// order with a block-wide reduction per position; it is slow, and it exists only so the bench can
// time the shipped kernels against it and compare their outputs. The engine never loads this unit.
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

// Block-wide sum over `n_threads` (a multiple of 32, at most 256): a shuffle tree per warp, then
// the same tree over the warp partials in warp 0 with the idle lanes holding zero.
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

// Launch with grid=(q_heads, 1, 1), block=(head_dim, 1, 1), 32 <= head_dim <= 256, head_dim % 32 == 0.
// When `selected_positions == 0`, attends densely over `0..n_pos`; otherwise attends sparsely
// over `selected_positions[0..n_pos]`. Q8_0 KV cache (34-byte blocks of 32).
extern "C" __global__ void fwe_qsa_reference_decode_q8_0(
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
