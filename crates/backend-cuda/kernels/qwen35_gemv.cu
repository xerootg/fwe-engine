// Minimal NVRTC-clean warp-parallel K-column (1..=8) GEMV kernels for Qwen3.8.
// Zero C++ host glue and zero external header dependencies: all host lifecycle,
// memory arenas, pinned staging, streams, and PTX loading live in safe Rust.

typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __constant__ i8 KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ u16 load_u16_le(const u8* p) {
    return (u16)p[0] | ((u16)p[1] << 8);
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

__device__ __forceinline__ void get_scale_min_k4(int j, const u8* q, u8* d, u8* m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (q[j + 4] & 0x0fu) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ void warp_reduce_store(
    float* acc,
    u32 k,
    u32 lane,
    u32 row,
    u32 out_dim,
    float* output
) {
    for (u32 c = 0; c < k; ++c) {
        float s = acc[c];
        s += __shfl_down_sync(0xffffffffu, s, 16);
        s += __shfl_down_sync(0xffffffffu, s, 8);
        s += __shfl_down_sync(0xffffffffu, s, 4);
        s += __shfl_down_sync(0xffffffffu, s, 2);
        s += __shfl_down_sync(0xffffffffu, s, 1);
        if (lane == 0u) {
            output[(u64)c * (u64)out_dim + (u64)row] = s;
        }
    }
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
    if (row >= out_dim || k == 0u || k > 8u) return;

    const float* row_w = (const float*)(weights + (u64)row * (u64)in_dim * 4ull);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (u32 idx = lane; idx < in_dim; idx += 32u) {
        float w = row_w[idx];
        for (u32 c = 0; c < k; ++c) {
            acc[c] = fmaf(w, activations[(u64)c * (u64)in_dim + (u64)idx], acc[c]);
        }
    }
    warp_reduce_store(acc, k, lane, row, out_dim, output);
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
    if (row >= out_dim || k == 0u || k > 8u) return;

    const u32 nb = in_dim / 32u;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 34ull;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 b = 0; b < nb; ++b) {
        const u8* blk = row_ptr + (u64)b * 34ull;
        const float d = f16_to_f32(load_u16_le(blk));
        const float w = d * (float)((i8)blk[2u + lane]);
        const u32 idx = b * 32u + lane;
        for (u32 c = 0; c < k; ++c) {
            acc[c] = fmaf(w, activations[(u64)c * (u64)in_dim + (u64)idx], acc[c]);
        }
    }
    warp_reduce_store(acc, k, lane, row, out_dim, output);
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
    if (row >= out_dim || k == 0u || k > 8u) return;

    const u32 nb = in_dim / 32u;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 18ull;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 b = 0; b < nb; ++b) {
        const u8* blk = row_ptr + (u64)b * 18ull;
        const float d = f16_to_f32(load_u16_le(blk));
        const u8 qbyte = blk[2u + (lane & 15u)];
        const u8 nib = (lane < 16u) ? (qbyte & 0x0fu) : (qbyte >> 4);
        const float w = d * (float)KVALUES_IQ4NL[nib];
        const u32 idx = b * 32u + lane;
        for (u32 c = 0; c < k; ++c) {
            acc[c] = fmaf(w, activations[(u64)c * (u64)in_dim + (u64)idx], acc[c]);
        }
    }
    warp_reduce_store(acc, k, lane, row, out_dim, output);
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
    if (row >= out_dim || k == 0u || k > 8u) return;

    const u32 nb = in_dim / 256u;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 136ull;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 b = 0; b < nb; ++b) {
        const u8* sb = row_ptr + (u64)b * 136ull;
        const float d = f16_to_f32(load_u16_le(sb));
        const u16 scales_h = load_u16_le(sb + 2u);
        const u8* scales_l = sb + 4u;
        const u8* qs = sb + 8u;
        const u32 base = b * 256u;

        for (u32 ib = 0; ib < 8u; ++ib) {
            const u8 low = ((ib & 1u) == 0u) ? (scales_l[ib >> 1] & 0x0fu) : (scales_l[ib >> 1] >> 4);
            const u8 high = (u8)((scales_h >> (2u * ib)) & 0x03u);
            const float dl = d * (float)((int)(low | (high << 4)) - 32);
            const u8 qbyte = qs[16u * ib + (lane & 15u)];
            const u8 nib = (lane < 16u) ? (qbyte & 0x0fu) : (qbyte >> 4);
            const float w = dl * (float)KVALUES_IQ4NL[nib];
            const u32 idx = base + ib * 32u + lane;
            for (u32 c = 0; c < k; ++c) {
                acc[c] = fmaf(w, activations[(u64)c * (u64)in_dim + (u64)idx], acc[c]);
            }
        }
    }
    warp_reduce_store(acc, k, lane, row, out_dim, output);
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
    if (row >= out_dim || k == 0u || k > 8u) return;

    const u32 nb = in_dim / 256u;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 144ull;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 b = 0; b < nb; ++b) {
        const u8* sb = row_ptr + (u64)b * 144ull;
        const float d = f16_to_f32(load_u16_le(sb));
        const float dmin = f16_to_f32(load_u16_le(sb + 2u));
        const u8* scales = sb + 4u;
        const u8* qs = sb + 16u;
        const u32 base = b * 256u;

        for (u32 chunk = 0; chunk < 4u; ++chunk) {
            u8 sc1, m1_q, sc2, m2_q;
            get_scale_min_k4((int)(chunk * 2u), scales, &sc1, &m1_q);
            get_scale_min_k4((int)(chunk * 2u + 1u), scales, &sc2, &m2_q);
            const float d1 = d * (float)sc1;
            const float m1 = dmin * (float)m1_q;
            const float d2 = d * (float)sc2;
            const float m2 = dmin * (float)m2_q;

            const u8 qb = qs[chunk * 32u + lane];
            const float w1 = d1 * (float)(qb & 0x0fu) - m1;
            const float w2 = d2 * (float)(qb >> 4) - m2;
            const u32 idx1 = base + chunk * 64u + lane;
            const u32 idx2 = idx1 + 32u;
            for (u32 c = 0; c < k; ++c) {
                const u64 col_base = (u64)c * (u64)in_dim;
                acc[c] = fmaf(w1, activations[col_base + (u64)idx1], acc[c]);
                acc[c] = fmaf(w2, activations[col_base + (u64)idx2], acc[c]);
            }
        }
    }
    warp_reduce_store(acc, k, lane, row, out_dim, output);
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
    if (row >= out_dim || k == 0u || k > 8u) return;

    const u32 nb = in_dim / 256u;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 176ull;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 b = 0; b < nb; ++b) {
        const u8* sb = row_ptr + (u64)b * 176ull;
        const float d = f16_to_f32(load_u16_le(sb));
        const float dmin = f16_to_f32(load_u16_le(sb + 2u));
        const u8* scales = sb + 4u;
        const u8* qh = sb + 16u;
        const u8* qs = sb + 48u;
        const u32 base = b * 256u;
        const u8 qh_lane = qh[lane];

        for (u32 chunk = 0; chunk < 4u; ++chunk) {
            u8 sc1, m1_q, sc2, m2_q;
            get_scale_min_k4((int)(chunk * 2u), scales, &sc1, &m1_q);
            get_scale_min_k4((int)(chunk * 2u + 1u), scales, &sc2, &m2_q);
            const float d1 = d * (float)sc1;
            const float m1 = dmin * (float)m1_q;
            const float d2 = d * (float)sc2;
            const float m2 = dmin * (float)m2_q;

            const u8 ql = qs[chunk * 32u + lane];
            const u8 u1 = (u8)(1u << (2u * chunk));
            const u8 u2 = (u8)(2u << (2u * chunk));
            const float q1 = (float)((ql & 0x0fu) + ((qh_lane & u1) ? 16u : 0u));
            const float q2 = (float)((ql >> 4) + ((qh_lane & u2) ? 16u : 0u));
            const float w1 = d1 * q1 - m1;
            const float w2 = d2 * q2 - m2;
            const u32 idx1 = base + chunk * 64u + lane;
            const u32 idx2 = idx1 + 32u;
            for (u32 c = 0; c < k; ++c) {
                const u64 col_base = (u64)c * (u64)in_dim;
                acc[c] = fmaf(w1, activations[col_base + (u64)idx1], acc[c]);
                acc[c] = fmaf(w2, activations[col_base + (u64)idx2], acc[c]);
            }
        }
    }
    warp_reduce_store(acc, k, lane, row, out_dim, output);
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
    if (row >= out_dim || k == 0u || k > 8u) return;

    const u32 nb = in_dim / 256u;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 210ull;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const u32 is = lane >> 4;

    for (u32 b = 0; b < nb; ++b) {
        const u8* sb = row_ptr + (u64)b * 210ull;
        const float d = f16_to_f32(load_u16_le(sb + 208u));
        const u32 base = b * 256u;

        for (u32 half = 0; half < 2u; ++half) {
            const u8* ql = sb + half * 64u;
            const u8* qh = sb + 128u + half * 32u;
            const i8* sc = (const i8*)(sb + 192u + half * 8u);
            const u8 qhl = qh[lane];
            const u8 ql0 = ql[lane];
            const u8 ql1 = ql[lane + 32u];

            const float w1 = d * (float)sc[is] * (float)((int)((ql0 & 0x0fu) | ((qhl & 3u) << 4)) - 32);
            const float w2 = d * (float)sc[is + 2u] * (float)((int)((ql1 & 0x0fu) | (((qhl >> 2) & 3u) << 4)) - 32);
            const float w3 = d * (float)sc[is + 4u] * (float)((int)((ql0 >> 4) | (((qhl >> 4) & 3u) << 4)) - 32);
            const float w4 = d * (float)sc[is + 6u] * (float)((int)((ql1 >> 4) | (((qhl >> 6) & 3u) << 4)) - 32);

            const u32 hbase = base + half * 128u + lane;
            for (u32 c = 0; c < k; ++c) {
                const u64 col_base = (u64)c * (u64)in_dim;
                acc[c] = fmaf(w1, activations[col_base + (u64)hbase], acc[c]);
                acc[c] = fmaf(w2, activations[col_base + (u64)(hbase + 32u)], acc[c]);
                acc[c] = fmaf(w3, activations[col_base + (u64)(hbase + 64u)], acc[c]);
                acc[c] = fmaf(w4, activations[col_base + (u64)(hbase + 96u)], acc[c]);
            }
        }
    }
    warp_reduce_store(acc, k, lane, row, out_dim, output);
}
