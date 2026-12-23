// Minimal portable warp-parallel K-column (1..=8) GEMV kernels for Qwen3.8.
// Zero C++ host glue, zero external headers, and zero inline vendor ISA assembly:
// vendor prelude (`FWE_WARP`, 64-bit `fwe_lane_mask_t`, shuffles, `fwe_f16_to_f32`, `fwe_ldg`)
// is prepended at runtime compile time.

__device__ __constant__ i8 KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ float iq4nl_lut_lane_init(u32 lane) {
    // Load the 16-entry IQ4_NL table into lanes 0..15 once before the loop so lookups use
    // `fwe_shfl_sync` (1 cycle, zero constant-memory serialization across divergent nibbles).
    return (lane < 16u) ? (float)KVALUES_IQ4NL[lane] : 0.0f;
}

__device__ __forceinline__ float iq4nl_lookup(float lut_lane, u32 nib) {
    return fwe_shfl_sync(FWE_FULL_MASK, lut_lane, (int)nib);
}

__device__ __forceinline__ u16 load_u16_le(const u8* p) {
    return (u16)p[0] | ((u16)p[1] << 8);
}

__device__ __forceinline__ u32 load_u32_le(const u8* p) {
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}

template <int K>
__device__ __forceinline__ void warp_reduce_store(
    float (&acc)[K],
    u32 lane,
    u32 row,
    u32 out_dim,
    float* output
) {
    #pragma unroll
    for (int c = 0; c < K; ++c) {
        float s = acc[c];
        s += fwe_shfl_down_sync(FWE_FULL_MASK, s, 16);
        s += fwe_shfl_down_sync(FWE_FULL_MASK, s, 8);
        s += fwe_shfl_down_sync(FWE_FULL_MASK, s, 4);
        s += fwe_shfl_down_sync(FWE_FULL_MASK, s, 2);
        s += fwe_shfl_down_sync(FWE_FULL_MASK, s, 1);
        if (lane == 0u) {
            output[(u64)c * (u64)out_dim + (u64)row] = s;
        }
    }
}

#define DISPATCH_K_COL(FN, ...) \
    switch (k) { \
        case 1u: FN<1>(__VA_ARGS__); break; \
        case 2u: FN<2>(__VA_ARGS__); break; \
        case 3u: FN<3>(__VA_ARGS__); break; \
        case 4u: FN<4>(__VA_ARGS__); break; \
        case 5u: FN<5>(__VA_ARGS__); break; \
        case 6u: FN<6>(__VA_ARGS__); break; \
        case 7u: FN<7>(__VA_ARGS__); break; \
        case 8u: FN<8>(__VA_ARGS__); break; \
        default: break; \
    }

// ---------- F32 ----------

template <int K>
__device__ __forceinline__ void gemv_f32_impl(
    const u8* __restrict__ weights,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row,
    u32 lane
) {
    const float* row_w = (const float*)(weights + (u64)row * (u64)in_dim * 4ull);
    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 idx = lane; idx < in_dim; idx += FWE_WARP) {
        float w = fwe_ldg(row_w + idx);
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            acc[c] = fwe_fma_f32(w, fwe_ldg(activations + (u64)c * (u64)in_dim + (u64)idx), acc[c]);
        }
    }
    warp_reduce_store<K>(acc, lane, row, out_dim, output);
}

extern "C" __global__ void fwe_gemv_f32_k_col(
    const u8* __restrict__ weights,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 k
) {
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim) return;
    DISPATCH_K_COL(gemv_f32_impl, weights, activations, output, in_dim, out_dim, row, lane);
}

// ---------- Q8_0 ----------

template <int K>
__device__ __forceinline__ void gemv_q8_0_impl(
    const u8* __restrict__ weights,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row,
    u32 lane
) {
    const u32 nb = in_dim / 32u;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 34ull;
    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 b = 0; b < nb; ++b) {
        const u8* blk = row_ptr + (u64)b * 34ull;
        const float d = fwe_f16_to_f32(load_u16_le(blk));
        const float w = d * (float)((i8)fwe_ldg(blk + 2u + lane));
        const u32 idx = b * 32u + lane;
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            acc[c] = fwe_fma_f32(w, fwe_ldg(activations + (u64)c * (u64)in_dim + (u64)idx), acc[c]);
        }
    }
    warp_reduce_store<K>(acc, lane, row, out_dim, output);
}

extern "C" __global__ void fwe_gemv_q8_0_k_col(
    const u8* __restrict__ weights,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 k
) {
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim) return;
    DISPATCH_K_COL(gemv_q8_0_impl, weights, activations, output, in_dim, out_dim, row, lane);
}

// ---------- IQ4_NL ----------

template <int K>
__device__ __forceinline__ void gemv_iq4_nl_impl(
    const u8* __restrict__ weights,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row,
    u32 lane
) {
    const u32 nb = in_dim / 32u;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 18ull;
    const float lut_lane = iq4nl_lut_lane_init(lane);
    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 b = 0; b < nb; ++b) {
        const u8* blk = row_ptr + (u64)b * 18ull;
        const float d = fwe_f16_to_f32(load_u16_le(blk));
        const u8 qbyte = fwe_ldg(blk + 2u + (lane & 15u));
        const u32 nib = (lane < 16u) ? (u32)(qbyte & 0x0fu) : (u32)(qbyte >> 4);
        const float w = d * iq4nl_lookup(lut_lane, nib);
        const u32 idx = b * 32u + lane;
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            acc[c] = fwe_fma_f32(w, fwe_ldg(activations + (u64)c * (u64)in_dim + (u64)idx), acc[c]);
        }
    }
    warp_reduce_store<K>(acc, lane, row, out_dim, output);
}

extern "C" __global__ void fwe_gemv_iq4_nl_k_col(
    const u8* __restrict__ weights,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 k
) {
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim) return;
    DISPATCH_K_COL(gemv_iq4_nl_impl, weights, activations, output, in_dim, out_dim, row, lane);
}

// ---------- IQ4_XS (128B coalesced u32 weight load + float4 activation loads) ----------

template <int K>
__device__ __forceinline__ void gemv_iq4_xs_impl(
    const u8* __restrict__ weights,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row,
    u32 lane
) {
    const u32 nb = in_dim / 256u;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 136ull;
    const u32 ib = lane >> 2;
    const u32 off = (lane & 3u) * 4u;
    const float lut_lane = iq4nl_lut_lane_init(lane);

    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 b = 0; b < nb; ++b) {
        const u8* sb = row_ptr + (u64)b * 136ull;
        const u32 hdr0 = fwe_ldg((const u32*)sb);
        const u32 hdr1 = fwe_ldg((const u32*)(sb + 4u));
        const float d = fwe_f16_to_f32((u16)(hdr0 & 0xffffu));
        const u16 scales_h = (u16)(hdr0 >> 16);
        const u8 sc_byte = (u8)((hdr1 >> ((ib >> 1) * 8u)) & 0xffu);
        const u8 low = ((ib & 1u) == 0u) ? (sc_byte & 0x0fu) : (sc_byte >> 4);
        const u8 high = (u8)((scales_h >> (2u * ib)) & 0x03u);
        const float dl = d * (float)((int)(low | (high << 4)) - 32);

        const u32 q4 = fwe_ldg(((const u32*)(sb + 8u)) + lane);
        const float w_lo0 = dl * iq4nl_lookup(lut_lane, q4 & 0x0fu);
        const float w_hi0 = dl * iq4nl_lookup(lut_lane, (q4 >> 4) & 0x0fu);
        const float w_lo1 = dl * iq4nl_lookup(lut_lane, (q4 >> 8) & 0x0fu);
        const float w_hi1 = dl * iq4nl_lookup(lut_lane, (q4 >> 12) & 0x0fu);
        const float w_lo2 = dl * iq4nl_lookup(lut_lane, (q4 >> 16) & 0x0fu);
        const float w_hi2 = dl * iq4nl_lookup(lut_lane, (q4 >> 20) & 0x0fu);
        const float w_lo3 = dl * iq4nl_lookup(lut_lane, (q4 >> 24) & 0x0fu);
        const float w_hi3 = dl * iq4nl_lookup(lut_lane, (q4 >> 28) & 0x0fu);

        const u32 a_off_lo = b * 256u + ib * 32u + off;
        const u32 a_off_hi = a_off_lo + 16u;
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const float* a_col = activations + (u64)c * (u64)in_dim;
            const float4 alo = fwe_ldg((const float4*)(a_col + a_off_lo));
            const float4 ahi = fwe_ldg((const float4*)(a_col + a_off_hi));
            float s = acc[c];
            s = fwe_fma_f32(w_lo0, alo.x, s);
            s = fwe_fma_f32(w_lo1, alo.y, s);
            s = fwe_fma_f32(w_lo2, alo.z, s);
            s = fwe_fma_f32(w_lo3, alo.w, s);
            s = fwe_fma_f32(w_hi0, ahi.x, s);
            s = fwe_fma_f32(w_hi1, ahi.y, s);
            s = fwe_fma_f32(w_hi2, ahi.z, s);
            s = fwe_fma_f32(w_hi3, ahi.w, s);
            acc[c] = s;
        }
    }
    warp_reduce_store<K>(acc, lane, row, out_dim, output);
}

extern "C" __global__ void fwe_gemv_iq4_xs_k_col(
    const u8* __restrict__ weights,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 k
) {
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim) return;
    DISPATCH_K_COL(gemv_iq4_xs_impl, weights, activations, output, in_dim, out_dim, row, lane);
}

// ---------- Q2_K (84B superblock, 8 elements per lane, 2 float4 loads) ----------

template <int K>
__device__ __forceinline__ void gemv_q2_k_impl(
    const u8* __restrict__ weights,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row,
    u32 lane
) {
    const u32 nb = in_dim / 256u;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 84ull;
    const u32 chunk = lane >> 4;
    const u32 j = (lane >> 2) & 3u;
    const u32 half = (lane >> 1) & 1u;
    const u32 sub = lane & 1u;
    const u32 is = chunk * 8u + j * 2u + half;
    const u32 shift = j * 2u;
    const u32 q_u32_idx = (chunk * 32u + half * 16u + sub * 8u) >> 2;
    const u32 local_off = is * 16u + sub * 8u;

    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 b = 0; b < nb; ++b) {
        const u8* sb = row_ptr + (u64)b * 84ull;
        const u32 dd = fwe_ldg((const u32*)(sb + 80u));
        const float d = fwe_f16_to_f32((u16)(dd & 0xffffu));
        const float dmin = fwe_f16_to_f32((u16)(dd >> 16));
        const u8 sc = fwe_ldg(sb + is);
        const float dl = d * (float)(sc & 0x0fu);
        const float ml = dmin * (float)(sc >> 4);

        const u32* qs32 = (const u32*)(sb + 16u);
        const u32 q0 = fwe_ldg(qs32 + q_u32_idx);
        const u32 q1 = fwe_ldg(qs32 + q_u32_idx + 1u);

        const float w0 = dl * (float)(((q0) >> shift) & 3u) - ml;
        const float w1 = dl * (float)(((q0 >> 8) >> shift) & 3u) - ml;
        const float w2 = dl * (float)(((q0 >> 16) >> shift) & 3u) - ml;
        const float w3 = dl * (float)(((q0 >> 24) >> shift) & 3u) - ml;
        const float w4 = dl * (float)(((q1) >> shift) & 3u) - ml;
        const float w5 = dl * (float)(((q1 >> 8) >> shift) & 3u) - ml;
        const float w6 = dl * (float)(((q1 >> 16) >> shift) & 3u) - ml;
        const float w7 = dl * (float)(((q1 >> 24) >> shift) & 3u) - ml;

        const u32 a_off = b * 256u + local_off;
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const float* a_col = activations + (u64)c * (u64)in_dim;
            const float4 a0 = fwe_ldg((const float4*)(a_col + a_off));
            const float4 a1 = fwe_ldg((const float4*)(a_col + a_off + 4u));
            float s = acc[c];
            s = fwe_fma_f32(w0, a0.x, s);
            s = fwe_fma_f32(w1, a0.y, s);
            s = fwe_fma_f32(w2, a0.z, s);
            s = fwe_fma_f32(w3, a0.w, s);
            s = fwe_fma_f32(w4, a1.x, s);
            s = fwe_fma_f32(w5, a1.y, s);
            s = fwe_fma_f32(w6, a1.z, s);
            s = fwe_fma_f32(w7, a1.w, s);
            acc[c] = s;
        }
    }
    warp_reduce_store<K>(acc, lane, row, out_dim, output);
}

extern "C" __global__ void fwe_gemv_q2_k_k_col(
    const u8* __restrict__ weights,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 k
) {
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim) return;
    DISPATCH_K_COL(gemv_q2_k_impl, weights, activations, output, in_dim, out_dim, row, lane);
}

// ---------- Q4_K (128B coalesced u32 weight load + float4 activation loads) ----------

template <int K>
__device__ __forceinline__ void gemv_q4_k_impl(
    const u8* __restrict__ weights,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row,
    u32 lane
) {
    const u32 nb = in_dim / 256u;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 144ull;
    const u32 chunk = lane >> 3;
    const u32 off = (lane & 7u) * 4u;

    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 b = 0; b < nb; ++b) {
        const u8* sb = row_ptr + (u64)b * 144ull;
        const u32 dd = fwe_ldg((const u32*)sb);
        const float d = fwe_f16_to_f32((u16)(dd & 0xffffu));
        const float dmin = fwe_f16_to_f32((u16)(dd >> 16));
        const u8* scales = sb + 4u;

        u8 sc1, m1_q, sc2, m2_q;
        fwe_get_scale_min_k4((int)(chunk * 2u), scales, &sc1, &m1_q);
        fwe_get_scale_min_k4((int)(chunk * 2u + 1u), scales, &sc2, &m2_q);
        const float d1 = d * (float)sc1;
        const float m1 = dmin * (float)m1_q;
        const float d2 = d * (float)sc2;
        const float m2 = dmin * (float)m2_q;

        const u32 q4 = fwe_ldg(((const u32*)(sb + 16u)) + lane);
        const float w_lo0 = d1 * (float)(q4 & 0x0fu) - m1;
        const float w_hi0 = d2 * (float)((q4 >> 4) & 0x0fu) - m2;
        const float w_lo1 = d1 * (float)((q4 >> 8) & 0x0fu) - m1;
        const float w_hi1 = d2 * (float)((q4 >> 12) & 0x0fu) - m2;
        const float w_lo2 = d1 * (float)((q4 >> 16) & 0x0fu) - m1;
        const float w_hi2 = d2 * (float)((q4 >> 20) & 0x0fu) - m2;
        const float w_lo3 = d1 * (float)((q4 >> 24) & 0x0fu) - m1;
        const float w_hi3 = d2 * (float)((q4 >> 28) & 0x0fu) - m2;

        const u32 a_off_lo = b * 256u + chunk * 64u + off;
        const u32 a_off_hi = a_off_lo + 32u;
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const float* a_col = activations + (u64)c * (u64)in_dim;
            const float4 alo = fwe_ldg((const float4*)(a_col + a_off_lo));
            const float4 ahi = fwe_ldg((const float4*)(a_col + a_off_hi));
            float s = acc[c];
            s = fwe_fma_f32(w_lo0, alo.x, s);
            s = fwe_fma_f32(w_lo1, alo.y, s);
            s = fwe_fma_f32(w_lo2, alo.z, s);
            s = fwe_fma_f32(w_lo3, alo.w, s);
            s = fwe_fma_f32(w_hi0, ahi.x, s);
            s = fwe_fma_f32(w_hi1, ahi.y, s);
            s = fwe_fma_f32(w_hi2, ahi.z, s);
            s = fwe_fma_f32(w_hi3, ahi.w, s);
            acc[c] = s;
        }
    }
    warp_reduce_store<K>(acc, lane, row, out_dim, output);
}

extern "C" __global__ void fwe_gemv_q4_k_k_col(
    const u8* __restrict__ weights,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 k
) {
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim) return;
    DISPATCH_K_COL(gemv_q4_k_impl, weights, activations, output, in_dim, out_dim, row, lane);
}

// ---------- Q5_K (128B coalesced u32 qs + 32B coalesced qh + float4 act loads) ----------

template <int K>
__device__ __forceinline__ void gemv_q5_k_impl(
    const u8* __restrict__ weights,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row,
    u32 lane
) {
    const u32 nb = in_dim / 256u;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 176ull;
    const u32 chunk = lane >> 3;
    const u32 lane_in_chunk = lane & 7u;
    const u32 off = lane_in_chunk * 4u;
    const u32 sh1 = 2u * chunk;
    const u32 sh2 = sh1 + 1u;

    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 b = 0; b < nb; ++b) {
        const u8* sb = row_ptr + (u64)b * 176ull;
        const u32 dd = fwe_ldg((const u32*)sb);
        const float d = fwe_f16_to_f32((u16)(dd & 0xffffu));
        const float dmin = fwe_f16_to_f32((u16)(dd >> 16));
        const u8* scales = sb + 4u;

        u8 sc1, m1_q, sc2, m2_q;
        fwe_get_scale_min_k4((int)(chunk * 2u), scales, &sc1, &m1_q);
        fwe_get_scale_min_k4((int)(chunk * 2u + 1u), scales, &sc2, &m2_q);
        const float d1 = d * (float)sc1;
        const float m1 = dmin * (float)m1_q;
        const float d2 = d * (float)sc2;
        const float m2 = dmin * (float)m2_q;

        const u32 qh4 = fwe_ldg(((const u32*)(sb + 16u)) + lane_in_chunk);
        const u32 q4 = fwe_ldg(((const u32*)(sb + 48u)) + lane);

        const float w_lo0 = d1 * (float)((q4 & 0x0fu) + ((((qh4) >> sh1) & 1u) << 4)) - m1;
        const float w_hi0 = d2 * (float)(((q4 >> 4) & 0x0fu) + ((((qh4) >> sh2) & 1u) << 4)) - m2;
        const float w_lo1 = d1 * (float)(((q4 >> 8) & 0x0fu) + ((((qh4 >> 8) >> sh1) & 1u) << 4)) - m1;
        const float w_hi1 = d2 * (float)(((q4 >> 12) & 0x0fu) + ((((qh4 >> 8) >> sh2) & 1u) << 4)) - m2;
        const float w_lo2 = d1 * (float)(((q4 >> 16) & 0x0fu) + ((((qh4 >> 16) >> sh1) & 1u) << 4)) - m1;
        const float w_hi2 = d2 * (float)(((q4 >> 20) & 0x0fu) + ((((qh4 >> 16) >> sh2) & 1u) << 4)) - m2;
        const float w_lo3 = d1 * (float)(((q4 >> 24) & 0x0fu) + ((((qh4 >> 24) >> sh1) & 1u) << 4)) - m1;
        const float w_hi3 = d2 * (float)(((q4 >> 28) & 0x0fu) + ((((qh4 >> 24) >> sh2) & 1u) << 4)) - m2;

        const u32 a_off_lo = b * 256u + chunk * 64u + off;
        const u32 a_off_hi = a_off_lo + 32u;
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const float* a_col = activations + (u64)c * (u64)in_dim;
            const float4 alo = fwe_ldg((const float4*)(a_col + a_off_lo));
            const float4 ahi = fwe_ldg((const float4*)(a_col + a_off_hi));
            float s = acc[c];
            s = fwe_fma_f32(w_lo0, alo.x, s);
            s = fwe_fma_f32(w_lo1, alo.y, s);
            s = fwe_fma_f32(w_lo2, alo.z, s);
            s = fwe_fma_f32(w_lo3, alo.w, s);
            s = fwe_fma_f32(w_hi0, ahi.x, s);
            s = fwe_fma_f32(w_hi1, ahi.y, s);
            s = fwe_fma_f32(w_hi2, ahi.z, s);
            s = fwe_fma_f32(w_hi3, ahi.w, s);
            acc[c] = s;
        }
    }
    warp_reduce_store<K>(acc, lane, row, out_dim, output);
}

extern "C" __global__ void fwe_gemv_q5_k_k_col(
    const u8* __restrict__ weights,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 k
) {
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim) return;
    DISPATCH_K_COL(gemv_q5_k_impl, weights, activations, output, in_dim, out_dim, row, lane);
}

// ---------- Q6_K ----------

template <int K>
__device__ __forceinline__ void gemv_q6_k_impl(
    const u8* __restrict__ weights,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row,
    u32 lane
) {
    const u32 nb = in_dim / 256u;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 210ull;
    const u32 is = lane >> 4;

    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 b = 0; b < nb; ++b) {
        const u8* sb = row_ptr + (u64)b * 210ull;
        const float d = fwe_f16_to_f32(load_u16_le(sb + 208u));
        const u32 base = b * 256u;

        #pragma unroll
        for (u32 half = 0; half < 2u; ++half) {
            const u8* ql = sb + half * 64u;
            const u8* qh = sb + 128u + half * 32u;
            const i8* sc = (const i8*)(sb + 192u + half * 8u);

            const u8 ql0 = fwe_ldg(ql + lane);
            const u8 ql1 = fwe_ldg(ql + lane + 32u);
            const u8 qh0 = fwe_ldg(qh + lane);

            const int q1 = (int)((ql0 & 0x0fu) | ((qh0 & 3u) << 4)) - 32;
            const int q2 = (int)((ql1 & 0x0fu) | (((qh0 >> 2) & 3u) << 4)) - 32;
            const int q3 = (int)((ql0 >> 4) | (((qh0 >> 4) & 3u) << 4)) - 32;
            const int q4 = (int)((ql1 >> 4) | (((qh0 >> 6) & 3u) << 4)) - 32;

            const float w1 = d * (float)sc[is] * (float)q1;
            const float w2 = d * (float)sc[is + 2u] * (float)q2;
            const float w3 = d * (float)sc[is + 4u] * (float)q3;
            const float w4 = d * (float)sc[is + 6u] * (float)q4;

            const u32 ybase = base + half * 128u + lane;
            #pragma unroll
            for (int c = 0; c < K; ++c) {
                const float* a_col = activations + (u64)c * (u64)in_dim;
                float s = acc[c];
                s = fwe_fma_f32(w1, fwe_ldg(a_col + ybase), s);
                s = fwe_fma_f32(w2, fwe_ldg(a_col + ybase + 32u), s);
                s = fwe_fma_f32(w3, fwe_ldg(a_col + ybase + 64u), s);
                s = fwe_fma_f32(w4, fwe_ldg(a_col + ybase + 96u), s);
                acc[c] = s;
            }
        }
    }
    warp_reduce_store<K>(acc, lane, row, out_dim, output);
}

extern "C" __global__ void fwe_gemv_q6_k_k_col(
    const u8* __restrict__ weights,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 k
) {
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim) return;
    DISPATCH_K_COL(gemv_q6_k_impl, weights, activations, output, in_dim, out_dim, row, lane);
}

// ---------- IQ3_XXS (98B superblock, 8 elements per lane, 2 float4 loads) ----------

template <int K>
__device__ __forceinline__ void gemv_iq3_xxs_impl(
    const u8* __restrict__ weights,
    const u32* __restrict__ iq3xxs_grid,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row,
    u32 lane
) {
    const u32 nb = in_dim / 256u;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 98ull;
    const u32 ib32 = lane >> 2;
    const u32 ll = lane & 3u;
    const u32 local_off = ib32 * 32u + ll * 8u;

    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 b = 0; b < nb; ++b) {
        const u8* sb = row_ptr + (u64)b * 98ull;
        const float d = fwe_f16_to_f32(load_u16_le(sb));
        const u32 aux32 = load_u32_le(sb + 66u + ib32 * 4u);
        const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;

        const u32 idx7 = (aux32 >> (7u * ll)) & 127u;
        const u32 signs = idx7 | (((u32)fwe_popc32(idx7) & 1u) << 7);

        const u32 g1 = fwe_ldg(iq3xxs_grid + fwe_ldg(sb + 2u + ib32 * 8u + 2u * ll));
        const u32 g2 = fwe_ldg(iq3xxs_grid + fwe_ldg(sb + 2u + ib32 * 8u + 2u * ll + 1u));

        const float w0 = db * (float)(g1 & 0xffu) * ((signs & 1u) ? -1.0f : 1.0f);
        const float w1 = db * (float)((g1 >> 8) & 0xffu) * ((signs & 2u) ? -1.0f : 1.0f);
        const float w2 = db * (float)((g1 >> 16) & 0xffu) * ((signs & 4u) ? -1.0f : 1.0f);
        const float w3 = db * (float)((g1 >> 24) & 0xffu) * ((signs & 8u) ? -1.0f : 1.0f);
        const float w4 = db * (float)(g2 & 0xffu) * ((signs & 16u) ? -1.0f : 1.0f);
        const float w5 = db * (float)((g2 >> 8) & 0xffu) * ((signs & 32u) ? -1.0f : 1.0f);
        const float w6 = db * (float)((g2 >> 16) & 0xffu) * ((signs & 64u) ? -1.0f : 1.0f);
        const float w7 = db * (float)((g2 >> 24) & 0xffu) * ((signs & 128u) ? -1.0f : 1.0f);

        const u32 a_off = b * 256u + local_off;
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const float* a_col = activations + (u64)c * (u64)in_dim;
            const float4 a0 = fwe_ldg((const float4*)(a_col + a_off));
            const float4 a1 = fwe_ldg((const float4*)(a_col + a_off + 4u));
            float s = acc[c];
            s = fwe_fma_f32(w0, a0.x, s);
            s = fwe_fma_f32(w1, a0.y, s);
            s = fwe_fma_f32(w2, a0.z, s);
            s = fwe_fma_f32(w3, a0.w, s);
            s = fwe_fma_f32(w4, a1.x, s);
            s = fwe_fma_f32(w5, a1.y, s);
            s = fwe_fma_f32(w6, a1.z, s);
            s = fwe_fma_f32(w7, a1.w, s);
            acc[c] = s;
        }
    }
    warp_reduce_store<K>(acc, lane, row, out_dim, output);
}

extern "C" __global__ void fwe_gemv_iq3_xxs_k_col(
    const u8* __restrict__ weights,
    const u32* __restrict__ iq3xxs_grid,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 k
) {
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim) return;
    DISPATCH_K_COL(
        gemv_iq3_xxs_impl, weights, iq3xxs_grid, activations, output, in_dim, out_dim, row, lane
    );
}

// ---------- IQ3_S (110B superblock, 8 elements per lane, 2 float4 loads) ----------

template <int K>
__device__ __forceinline__ void gemv_iq3_s_impl(
    const u8* __restrict__ weights,
    const u32* __restrict__ iq3s_grid,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row,
    u32 lane
) {
    const u32 nb = in_dim / 256u;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 110ull;
    const u32 ib32 = lane >> 2;
    const u32 ll = lane & 3u;
    const u32 pair = ib32 >> 1;
    const u32 is_hi = ib32 & 1u;
    const u32 local_off = ib32 * 32u + ll * 8u;

    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 b = 0; b < nb; ++b) {
        const u8* sb = row_ptr + (u64)b * 110ull;
        const float d = fwe_f16_to_f32(load_u16_le(sb));
        const u8 sc_byte = fwe_ldg(sb + 106u + pair);
        const u32 sc_nib = is_hi ? (u32)(sc_byte >> 4) : (u32)(sc_byte & 0x0fu);
        const float db = d * (float)(1u + 2u * sc_nib);

        const u32 qh_b = (u32)fwe_ldg(sb + 66u + ib32);
        const u32 idx1 = (u32)fwe_ldg(sb + 2u + ib32 * 8u + 2u * ll) | ((qh_b << (8u - 2u * ll)) & 256u);
        const u32 idx2 = (u32)fwe_ldg(sb + 2u + ib32 * 8u + 2u * ll + 1u) | ((qh_b << (7u - 2u * ll)) & 256u);
        const u32 g1 = fwe_ldg(iq3s_grid + idx1);
        const u32 g2 = fwe_ldg(iq3s_grid + idx2);
        const u32 signs = (u32)fwe_ldg(sb + 74u + ib32 * 4u + ll);

        const float w0 = db * (float)(g1 & 0xffu) * ((signs & 1u) ? -1.0f : 1.0f);
        const float w1 = db * (float)((g1 >> 8) & 0xffu) * ((signs & 2u) ? -1.0f : 1.0f);
        const float w2 = db * (float)((g1 >> 16) & 0xffu) * ((signs & 4u) ? -1.0f : 1.0f);
        const float w3 = db * (float)((g1 >> 24) & 0xffu) * ((signs & 8u) ? -1.0f : 1.0f);
        const float w4 = db * (float)(g2 & 0xffu) * ((signs & 16u) ? -1.0f : 1.0f);
        const float w5 = db * (float)((g2 >> 8) & 0xffu) * ((signs & 32u) ? -1.0f : 1.0f);
        const float w6 = db * (float)((g2 >> 16) & 0xffu) * ((signs & 64u) ? -1.0f : 1.0f);
        const float w7 = db * (float)((g2 >> 24) & 0xffu) * ((signs & 128u) ? -1.0f : 1.0f);

        const u32 a_off = b * 256u + local_off;
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const float* a_col = activations + (u64)c * (u64)in_dim;
            const float4 a0 = fwe_ldg((const float4*)(a_col + a_off));
            const float4 a1 = fwe_ldg((const float4*)(a_col + a_off + 4u));
            float s = acc[c];
            s = fwe_fma_f32(w0, a0.x, s);
            s = fwe_fma_f32(w1, a0.y, s);
            s = fwe_fma_f32(w2, a0.z, s);
            s = fwe_fma_f32(w3, a0.w, s);
            s = fwe_fma_f32(w4, a1.x, s);
            s = fwe_fma_f32(w5, a1.y, s);
            s = fwe_fma_f32(w6, a1.z, s);
            s = fwe_fma_f32(w7, a1.w, s);
            acc[c] = s;
        }
    }
    warp_reduce_store<K>(acc, lane, row, out_dim, output);
}

extern "C" __global__ void fwe_gemv_iq3_s_k_col(
    const u8* __restrict__ weights,
    const u32* __restrict__ iq3s_grid,
    const float* __restrict__ activations,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 k
) {
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim) return;
    DISPATCH_K_COL(
        gemv_iq3_s_impl, weights, iq3s_grid, activations, output, in_dim, out_dim, row, lane
    );
}

// ---------- Fused Qwen4 elementwise helpers (zero extra syncs) ----------

// Computes `gate_io[i] = silu(gate_io[i]) * up[i]` for `i in 0..n`.
extern "C" __global__ void fwe_swiglu_mul_in_place(
    float* __restrict__ gate_io,
    const float* __restrict__ up,
    u32 n
) {
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float g = gate_io[idx];
    const float s = g / (1.0f + expf(-g));
    gate_io[idx] = s * up[idx];
}

// Scales each column `c in 0..k` of `y_io[c * dim + d]` by `sigmoid(col_scalars[c])`.
// Propagates quiet NaN if `col_scalars[col]` is non-finite (`±Inf` or `NaN`).
extern "C" __global__ void fwe_sigmoid_scale_cols_in_place(
    float* __restrict__ y_io,
    const float* __restrict__ col_scalars,
    u32 k,
    u32 dim
) {
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 total = k * dim;
    if (idx >= total) return;
    const u32 col = idx / dim;
    const float c = col_scalars[col];
    if (!fwe_isfinite_f32(c)) {
        y_io[idx] = fwe_int_as_float(0x7fc00000);
        return;
    }
    const float scale = 1.0f / (1.0f + expf(-c));
    y_io[idx] *= scale;
}

// In-place grouped RMS norm of every column's `hc` Hyper-Connection streams, bit for bit
// matching `fwe_core::ops::grouped_rms_norm_with_convention`: one thread owns one
// (column, stream) group and accumulates the sum of squares sequentially in f64 in element
// order, exactly as the CPU reference does, with separately rounded f64 ops throughout.
// Callers must pre-check that every `streams` value and `weight` value is finite, mirroring
// the CPU reference's error behavior.
extern "C" __global__ void fwe_hc_streams_grouped_norm(
    float* __restrict__ streams,
    const float* __restrict__ weight,
    u32 k,
    u32 h,
    u32 hc,
    float eps,
    u32 zero_centered
) {
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k * hc) {
        return;
    }
    const u32 col = idx / hc;
    const u32 g = idx - col * hc;
    const u64 base = (u64)col * (u64)hc * (u64)h + (u64)g * (u64)h;
    double acc = 0.0;
    for (u32 d = 0u; d < h; ++d) {
        const double xd = (double)streams[base + (u64)d];
        acc = fwe_ieee_add_f64(acc, fwe_ieee_mul_f64(xd, xd));
    }
    const double mean_sq = fwe_ieee_div_f64(acc, (double)h);
    const double inv_rms =
        fwe_ieee_div_f64(1.0, sqrt(fwe_ieee_add_f64(mean_sq, (double)eps)));
    const float inv_rms_f32 = (float)inv_rms;
    const float offset = zero_centered ? 1.0f : 0.0f;
    for (u32 d = 0u; d < h; ++d) {
        const u64 off = base + (u64)d;
        const float x = streams[off];
        const float scale = fwe_ieee_add_f32(offset, weight[(u64)g * (u64)h + (u64)d]);
        streams[off] = (float)fwe_ieee_mul_f64(
            fwe_ieee_mul_f64((double)x, (double)inv_rms_f32), (double)scale);
    }
}

// Extracts and activates Hyper-Connection low-rank vectors from `src`:
//   `down_out[c * lr + i] = silu(src[c * src_col_stride + i] * inv_hc)`
// When `inject_out != 0` (merged layout where `src_col_stride == lr + hc`), also copies
//   `inject_out[c * hc + j] = src[c * src_col_stride + lr + j]`.
extern "C" __global__ void fwe_hc_extract_and_scale_silu(
    const float* __restrict__ src,
    float* __restrict__ down_out,
    float* __restrict__ inject_out,
    u32 k,
    u32 lr,
    u32 hc,
    u32 src_col_stride,
    float inv_hc
) {
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 down_total = k * lr;
    if (idx < down_total) {
        const u32 col = idx / lr;
        const u32 i = idx - col * lr;
        const float x = src[(u64)col * (u64)src_col_stride + (u64)i] * inv_hc;
        down_out[idx] = x / (1.0f + expf(-x));
    }
    if (inject_out != 0 && idx < k * hc) {
        const u32 col = idx / hc;
        const u32 j = idx - col * hc;
        inject_out[idx] = src[(u64)col * (u64)src_col_stride + (u64)lr + (u64)j];
    }
}

// Computes Qwen4 Hyper-Connection stream-mean gated input (`mixed_out[c, d]`) in f64
// accumulation matching host `hc_apply_gates_and_mean`, plus per-stream injection scales
// `alpha_out[c, s] = 2 * sigmoid(inject_out[c, s] / hc)` matching `hc_compute_inject_alpha`.
// Propagates quiet NaN on any non-finite input.
extern "C" __global__ void fwe_hc_gates_mean_and_alpha(
    const float* __restrict__ normed_streams,
    const float* __restrict__ up_out,
    const float* __restrict__ inject_out,
    float* __restrict__ mixed_out,
    float* __restrict__ alpha_out,
    u32 k,
    u32 h,
    u32 hc
) {
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 mixed_total = k * h;
    if (idx < mixed_total) {
        const u32 col = idx / h;
        const u32 d = idx - col * h;
        const u64 col_base = (u64)col * (u64)hc * (u64)h;
        double acc = 0.0;
        bool bad = false;
        for (u32 s = 0u; s < hc; ++s) {
            const u64 off = col_base + (u64)s * (u64)h + (u64)d;
            const float r = normed_streams[off];
            const float u = up_out[off];
            if (!fwe_isfinite_f32(r) || !fwe_isfinite_f32(u)) {
                bad = true;
            } else {
                const float sig = 1.0f / (1.0f + expf(-u));
                acc += (double)sig * (double)r;
            }
        }
        mixed_out[idx] = bad ? fwe_int_as_float(0x7fc00000) : (float)(acc / (double)hc);
    }
    if (idx < k * hc) {
        const float x = inject_out[idx];
        if (!fwe_isfinite_f32(x)) {
            alpha_out[idx] = fwe_int_as_float(0x7fc00000);
        } else {
            const float scaled = x * (1.0f / (float)hc);
            alpha_out[idx] = 2.0f / (1.0f + expf(-scaled));
        }
    }
}
