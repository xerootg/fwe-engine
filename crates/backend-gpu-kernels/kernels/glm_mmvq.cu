// Dense GEMV in the `IeeeLane32` reference order over `Q8_1`-encoded activations for Q8_0,
// Q4_K, Q5_K, and Q6_K weights, K output columns 1..=8.
//
// Every lane reproduces its host sequence from `fwe_core::ieee_lane32` exactly: the same
// lane-to-block mapping, the same integer dot products, the same `f16` scale reads, explicit
// `fwe_fma_f32` (single-rounded) and `fwe_ieee_mul_f32` / `fwe_ieee_add_f32` (unfused), and the
// 32-lane xor butterfly `fwe_warp_reduce_sum_xor_f32`. Layouts: `weights` holds `out_dim` rows of
// block-encoded weight bytes; `y_q8_1` holds `k` consecutive rows of `quantize_q8_1_row` output
// (`nb * 36` bytes each, `nb = in_dim / 32`); `output` holds `k * out_dim` f32 results in
// `[column][row]` order.

__device__ __forceinline__ u16 glm_load_u16_le(const u8* p) {
    return (u16)p[0] | ((u16)p[1] << 8);
}

__device__ __forceinline__ float glm_f16_le(const u8* p) {
    return fwe_f16_to_f32(glm_load_u16_le(p));
}

__device__ __forceinline__ void glm_get_scale_min_k4(int j, const u8* q, u8* d, u8* m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (q[j + 4] & 0x0fu) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

template <int K>
__device__ __forceinline__ void glm_store_columns(
    float (&acc)[K],
    u32 lane,
    u32 row,
    u32 out_dim,
    float* output
) {
    #pragma unroll
    for (int c = 0; c < K; ++c) {
        const float s = fwe_warp_reduce_sum_xor_f32(acc[c]);
        if (lane == 0u) {
            output[(u64)c * (u64)out_dim + (u64)row] = s;
        }
    }
}

// ---------- Q8_0: 4 lanes per 32-element block (`sub = lane % 4`, 8 elements per lane) ----------

template <int K>
__device__ __forceinline__ void glm_gemv_q8_0_impl(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row,
    u32 lane
) {
    const u32 nb = in_dim / 32u;
    const u64 y_row_bytes = (u64)nb * 36ull;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 34ull;
    const u32 kbx0 = lane / 4u;
    const u32 sub = lane % 4u;
    const u32 elem_off = 8u * sub;
    const u32 step = 8u;
    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += step) {
        const u8* wb = row_ptr + (u64)kbx * 34ull;
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* yb = y_q8_1 + (u64)c * y_row_bytes + (u64)kbx * 36ull;
            i32 sumi = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const i32 wq = (i32)(i8)fwe_ldg(wb + 2u + elem_off + (u32)k);
                const i32 yq = (i32)(i8)fwe_ldg(yb + 4u + elem_off + (u32)k);
                sumi += wq * yq;
            }
            const float scale =
                fwe_ieee_mul_f32(glm_f16_le(wb), glm_f16_le(yb));
            acc[c] = fwe_fma_f32(scale, (float)sumi, acc[c]);
        }
    }
    glm_store_columns(acc, lane, row, out_dim, output);
}

// ------ Q4_K / Q5_K: 16 lanes per 256-element super-block (`t = lane % 16`, 4 quant groups) ------

template <int K>
__device__ __forceinline__ void glm_gemv_q4_k_impl(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row,
    u32 lane
) {
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 144ull;
    const u32 kbx0 = lane / 16u;
    const u32 t = lane % 16u;
    const u32 q_group = t / 4u;
    const u32 sub = 4u * (t % 4u);
    const u32 step = 2u;
    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += step) {
        const u8* wb = row_ptr + (u64)kbx * 144ull;
        const float d = glm_f16_le(wb);
        const float dmin = glm_f16_le(wb + 2);
        const u8* scales = wb + 4;
        const u8* qs_group = wb + 16u + 32u * q_group;
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* y_base = y_q8_1 + (u64)c * y_row_bytes;
            float sumf_d = 0.0f;
            float sumf_m = 0.0f;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const u32 s = 2u * q_group + (u32)i;
                u8 sc;
                u8 m;
                glm_get_scale_min_k4((int)s, scales, &sc, &m);
                const u8* yb = y_base + (u64)(8u * kbx + s) * 36ull;
                const float d8 = glm_f16_le(yb);
                const u32 shift = 4u * (u32)i;
                i32 dot1 = 0;
                i32 dot2 = 0;
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const u32 pos = 16u * (u32)half + sub + (u32)k;
                        const i32 w_nib = (i32)((qs_group[pos] >> shift) & 0x0fu);
                        const i32 yq = (i32)(i8)fwe_ldg(yb + 4u + pos);
                        dot1 += w_nib * yq;
                        dot2 += yq;
                    }
                }
                const float xd = (float)(dot1 * (i32)sc);
                const float xm = (float)(dot2 * (i32)m);
                sumf_d = fwe_fma_f32(d8, xd, sumf_d);
                sumf_m = fwe_fma_f32(d8, xm, sumf_m);
            }
            const float term_min = fwe_ieee_mul_f32(dmin, sumf_m);
            const float block_val = fwe_fma_f32(d, sumf_d, -term_min);
            acc[c] = fwe_ieee_add_f32(acc[c], block_val);
        }
    }
    glm_store_columns(acc, lane, row, out_dim, output);
}

template <int K>
__device__ __forceinline__ void glm_gemv_q5_k_impl(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row,
    u32 lane
) {
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 176ull;
    const u32 kbx0 = lane / 16u;
    const u32 t = lane % 16u;
    const u32 q_group = t / 4u;
    const u32 sub = 4u * (t % 4u);
    const u32 step = 2u;
    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += step) {
        const u8* wb = row_ptr + (u64)kbx * 176ull;
        const float d = glm_f16_le(wb);
        const float dmin = glm_f16_le(wb + 2);
        const u8* scales = wb + 4;
        const u8* qh = wb + 16;
        const u8* qs_group = wb + 48u + 32u * q_group;
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* y_base = y_q8_1 + (u64)c * y_row_bytes;
            float sumf_d = 0.0f;
            float sumf_m = 0.0f;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const u32 s = 2u * q_group + (u32)i;
                u8 sc;
                u8 m;
                glm_get_scale_min_k4((int)s, scales, &sc, &m);
                const u8* yb = y_base + (u64)(8u * kbx + s) * 36ull;
                const float d8 = glm_f16_le(yb);
                const u32 shift = 4u * (u32)i;
                i32 dot1 = 0;
                i32 dot2 = 0;
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const u32 pos = 16u * (u32)half + sub + (u32)k;
                        const i32 low = (i32)((qs_group[pos] >> shift) & 0x0fu);
                        const i32 high = (i32)(((qh[pos] >> s) & 0x01u) << 4);
                        const i32 yq = (i32)(i8)fwe_ldg(yb + 4u + pos);
                        dot1 += (low | high) * yq;
                        dot2 += yq;
                    }
                }
                const float xd = (float)(dot1 * (i32)sc);
                const float xm = (float)(dot2 * (i32)m);
                sumf_d = fwe_fma_f32(d8, xd, sumf_d);
                sumf_m = fwe_fma_f32(d8, xm, sumf_m);
            }
            const float term_min = fwe_ieee_mul_f32(dmin, sumf_m);
            const float block_val = fwe_fma_f32(d, sumf_d, -term_min);
            acc[c] = fwe_ieee_add_f32(acc[c], block_val);
        }
    }
    glm_store_columns(acc, lane, row, out_dim, output);
}

// ------ Q6_K: 16 lanes per 256-element super-block (`t = lane % 16`, two 128-element halves) ------

template <int K>
__device__ __forceinline__ void glm_gemv_q6_k_impl(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row,
    u32 lane
) {
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 210ull;
    const u32 kbx0 = lane / 16u;
    const u32 t = lane % 16u;
    const u32 half_128 = t / 8u;
    const u32 q_pair = (t % 8u) / 4u;
    const u32 sub8 = 8u * (t % 4u);
    const u32 bq8_offset = 4u * half_128 + q_pair;
    const u32 scale_offset = 8u * half_128 + 2u * q_pair + (sub8 / 16u);
    const u32 step = 2u;
    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += step) {
        const u8* wb = row_ptr + (u64)kbx * 210ull;
        const u8* ql = wb;
        const u8* qh = wb + 128;
        const u8* scales = wb + 192;
        const float d = glm_f16_le(wb + 208);
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* y_base = y_q8_1 + (u64)c * y_row_bytes;
            float sumf = 0.0f;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const i32 sc = (i32)(i8)scales[scale_offset + 4u * (u32)i];
                const u8* yb =
                    y_base + (u64)(8u * kbx + bq8_offset + 2u * (u32)i) * 36ull;
                const float d8 = glm_f16_le(yb);
                const u32 ql_shift = 4u * (u32)i;
                const u32 qh_shift = 2u * (2u * (u32)i + q_pair);
                i32 sumi = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const u32 pos = sub8 + (u32)k;
                    const u32 low =
                        (ql[64u * half_128 + 32u * q_pair + pos] >> ql_shift) & 0x0fu;
                    const u32 high = (qh[32u * half_128 + pos] >> qh_shift) & 0x03u;
                    const i32 wq = (i32)(low | (high << 4)) - 32;
                    const i32 yq = (i32)(i8)fwe_ldg(yb + 4u + pos);
                    sumi += wq * yq;
                }
                sumf = fwe_fma_f32(d8, (float)(sumi * sc), sumf);
            }
            acc[c] = fwe_fma_f32(d, sumf, acc[c]);
        }
    }
    glm_store_columns(acc, lane, row, out_dim, output);
}

#define GLM_DISPATCH_K_COL(FN, ...) \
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

#define GLM_GEMV_ENTRY(NAME, IMPL) \
    extern "C" __global__ void NAME( \
        const u8* __restrict__ weights, \
        const u8* __restrict__ y_q8_1, \
        float* __restrict__ output, \
        u32 in_dim, \
        u32 out_dim, \
        u32 k \
    ) { \
        const u32 row = blockIdx.x * blockDim.y + threadIdx.y; \
        const u32 lane = threadIdx.x; \
        if (row >= out_dim) return; \
        GLM_DISPATCH_K_COL(IMPL, weights, y_q8_1, output, in_dim, out_dim, row, lane); \
    }

GLM_GEMV_ENTRY(fwe_glm_gemv_q8_0_k_col, glm_gemv_q8_0_impl)
GLM_GEMV_ENTRY(fwe_glm_gemv_q4_k_k_col, glm_gemv_q4_k_impl)
GLM_GEMV_ENTRY(fwe_glm_gemv_q5_k_k_col, glm_gemv_q5_k_impl)
GLM_GEMV_ENTRY(fwe_glm_gemv_q6_k_k_col, glm_gemv_q6_k_impl)
