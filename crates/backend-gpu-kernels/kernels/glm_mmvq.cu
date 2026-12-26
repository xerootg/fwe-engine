// Dense GEMV in the `IeeeLane32` reference order over `Q8_1`-encoded activations for all nine
// `IeeeDotWeight` weight types, K output columns 1..=8.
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

__device__ __forceinline__ u32 glm_load_u32_le(const u8* p) {
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}

__device__ __constant__ i8 GLM_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ i8 glm_iq4nl_kvalue(u8 idx) {
    return GLM_KVALUES_IQ4NL[idx];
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
            int sumi = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int wq = (int)(i8)fwe_ldg(wb + 2u + elem_off + (u32)k);
                const int yq = (int)(i8)fwe_ldg(yb + 4u + elem_off + (u32)k);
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

template <int K, u32 ROW_STRIDE, u32 QS_OFF, bool HAS_HIGH>
__device__ __forceinline__ void glm_gemv_q45_k_impl(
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
    const u8* row_ptr = weights + (u64)row * (u64)nb * ROW_STRIDE;
    const u32 kbx0 = lane / 16u;
    const u32 t = lane % 16u;
    const u32 q_group = t / 4u;
    const u32 sub = 4u * (t % 4u);
    const u32 step = 2u;
    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += step) {
        const u8* wb = row_ptr + (u64)kbx * ROW_STRIDE;
        const float d = glm_f16_le(wb);
        const float dmin = glm_f16_le(wb + 2);
        const u8* scales = wb + 4;
        [[maybe_unused]] const u8* qh = wb + 16;
        const u8* qs_group = wb + QS_OFF + 32u * q_group;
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
                fwe_get_scale_min_k4((int)s, scales, &sc, &m);
                const u8* yb = y_base + (u64)(8u * kbx + s) * 36ull;
                const float d8 = glm_f16_le(yb);
                const u32 shift = 4u * (u32)i;
                int dot1 = 0;
                int dot2 = 0;
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const u32 pos = 16u * (u32)half + sub + (u32)k;
                        const int low = (int)((qs_group[pos] >> shift) & 0x0fu);
                        const int high = HAS_HIGH
                            ? (int)(((qh[pos] >> s) & 0x01u) << 4)
                            : 0;
                        const int yq = (int)(i8)fwe_ldg(yb + 4u + pos);
                        dot1 += (low | high) * yq;
                        dot2 += yq;
                    }
                }
                const float xd = (float)(dot1 * (int)sc);
                const float xm = (float)(dot2 * (int)m);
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
                const int sc = (int)(i8)scales[scale_offset + 4u * (u32)i];
                const u8* yb =
                    y_base + (u64)(8u * kbx + bq8_offset + 2u * (u32)i) * 36ull;
                const float d8 = glm_f16_le(yb);
                const u32 ql_shift = 4u * (u32)i;
                const u32 qh_shift = 2u * (2u * (u32)i + q_pair);
                int sumi = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const u32 pos = sub8 + (u32)k;
                    const u32 low =
                        (ql[64u * half_128 + 32u * q_pair + pos] >> ql_shift) & 0x0fu;
                    const u32 high = (qh[32u * half_128 + pos] >> qh_shift) & 0x03u;
                    const int wq = (int)(low | (high << 4)) - 32;
                    const int yq = (int)(i8)fwe_ldg(yb + 4u + pos);
                    sumi += wq * yq;
                }
                sumf = fwe_fma_f32(d8, (float)(sumi * sc), sumf);
            }
            acc[c] = fwe_fma_f32(d, sumf, acc[c]);
        }
    }
    glm_store_columns(acc, lane, row, out_dim, output);
}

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
    glm_gemv_q45_k_impl<K, 144u, 16u, false>(
        weights, y_q8_1, output, in_dim, out_dim, row, lane
    );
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
    glm_gemv_q45_k_impl<K, 176u, 48u, true>(
        weights, y_q8_1, output, in_dim, out_dim, row, lane
    );
}


// ---------- Q2_K: 8 lanes per 256-element super-block (`t = lane % 8`) ----------

template <int K>
__device__ __forceinline__ void glm_gemv_q2_k_impl(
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
    const u8* row_ptr = weights + (u64)row * (u64)nb * 84ull;
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    const u32 half_128 = t / 4u;
    const u32 sub8 = 8u * (t % 4u);
    const u32 sub16 = (t % 4u) / 2u;
    const u32 step = 4u;
    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += step) {
        const u8* wb = row_ptr + (u64)kbx * 84ull;
        const u8* scales = wb;
        const u8* qs_half = wb + 16u + 32u * half_128;
        const float d = glm_f16_le(wb + 80);
        const float dmin = glm_f16_le(wb + 82);
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* y_base = y_q8_1 + (u64)c * y_row_bytes;
            float sumf_d = 0.0f;
            float sumf_m = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const u8* yb = y_base + (u64)(8u * kbx + 4u * half_128 + (u32)j) * 36ull;
                const float d8 = glm_f16_le(yb);
                const u8 sc_byte = scales[8u * half_128 + 2u * (u32)j + sub16];
                const int sc = (int)(sc_byte & 0x0fu);
                const int m = (int)(sc_byte >> 4);
                const u32 shift = 2u * (u32)j;
                int sumi_d = 0;
                int sumi_m = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int wq = (int)((qs_half[sub8 + (u32)k] >> shift) & 0x03u);
                    const int yq = (int)(i8)fwe_ldg(yb + 4u + sub8 + (u32)k);
                    sumi_d += wq * yq;
                    sumi_m += yq;
                }
                sumf_d = fwe_fma_f32(d8, (float)(sumi_d * sc), sumf_d);
                sumf_m = fwe_fma_f32(d8, (float)(sumi_m * m), sumf_m);
            }
            const float term_min = fwe_ieee_mul_f32(dmin, sumf_m);
            const float block_val = fwe_fma_f32(d, sumf_d, -term_min);
            acc[c] = fwe_ieee_add_f32(acc[c], block_val);
        }
    }
    glm_store_columns(acc, lane, row, out_dim, output);
}

// ---------- Q3_K: 8 lanes per 256-element super-block (`t = lane % 8`) ----------

template <int K>
__device__ __forceinline__ void glm_gemv_q3_k_impl(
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
    const u8* row_ptr = weights + (u64)row * (u64)nb * 110ull;
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    const u32 half_128 = t / 4u;
    const u32 sub8 = 8u * (t % 4u);
    const u32 sub16 = (t % 4u) / 2u;
    const u32 step = 4u;
    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += step) {
        const u8* wb = row_ptr + (u64)kbx * 110ull;
        const u8* hm = wb;
        const u8* qs_half = wb + 32u + 32u * half_128;
        const u32 kmask1 = 0x03030303u;
        const u32 kmask2 = 0x0f0f0f0fu;
        const u32 a0 = glm_load_u32_le(wb + 96);
        const u32 a1 = glm_load_u32_le(wb + 100);
        const u32 tmp = glm_load_u32_le(wb + 104);
        const u32 u0 = (a0 & kmask2) | ((tmp & kmask1) << 4);
        const u32 u1 = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const u32 u2 = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        const u32 u3 = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        u8 scales[16];
        #pragma unroll
        for (int b = 0; b < 4; ++b) scales[b] = (u8)(u0 >> (8 * b));
        #pragma unroll
        for (int b = 0; b < 4; ++b) scales[4 + b] = (u8)(u1 >> (8 * b));
        #pragma unroll
        for (int b = 0; b < 4; ++b) scales[8 + b] = (u8)(u2 >> (8 * b));
        #pragma unroll
        for (int b = 0; b < 4; ++b) scales[12 + b] = (u8)(u3 >> (8 * b));
        const float d = glm_f16_le(wb + 108);
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* y_base = y_q8_1 + (u64)c * y_row_bytes;
            float sumf = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const u8* yb = y_base + (u64)(8u * kbx + 4u * half_128 + (u32)j) * 36ull;
                const float d8 = glm_f16_le(yb);
                const int sc = (int)scales[8u * half_128 + 2u * (u32)j + sub16] - 32;
                const u32 shift = 2u * (u32)j;
                const u32 hbit = 4u * half_128 + (u32)j;
                int sumi = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int low = (int)((qs_half[sub8 + (u32)k] >> shift) & 0x03u);
                    const int hsub =
                        ((hm[sub8 + (u32)k] >> hbit) & 0x01u) != 0u ? 0 : 4;
                    const int yq = (int)(i8)fwe_ldg(yb + 4u + sub8 + (u32)k);
                    sumi += (low - hsub) * yq;
                }
                sumf = fwe_fma_f32(d8, (float)(sumi * sc), sumf);
            }
            acc[c] = fwe_fma_f32(d, sumf, acc[c]);
        }
    }
    glm_store_columns(acc, lane, row, out_dim, output);
}

// ---------- IQ2_XS: 8 lanes per 256-element super-block (`t = lane % 8`) ----------

template <int K>
__device__ __forceinline__ void glm_gemv_iq2_xs_impl(
    const u8* __restrict__ weights,
    const u64* __restrict__ iq2_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row,
    u32 lane
) {
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 74ull;
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    const u32 step = 4u;
    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += step) {
        const u8* wb = row_ptr + (u64)kbx * 74ull;
        const float d = glm_f16_le(wb);
        const u8* codes = wb + 2u + 8u * t;
        const u8 sc_byte = wb[66u + t];
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* yb = y_q8_1 + (u64)c * y_row_bytes + (u64)(8u * kbx + t) * 36ull;
            const float d8 = glm_f16_le(yb);
            int sumi0 = 0;
            int sumi1 = 0;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const u16 code =
                    (u16)codes[2 * l] | ((u16)codes[2 * l + 1] << 8);
                const u64 grid = iq2_grid[code & 511u];
                const u8 signs = fwe_iq_signs_parity((u8)(code >> 9));
                int group_sum = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int g = (int)((grid >> (8 * j)) & 0xffu);
                    const int wq = ((signs & (u8)(1u << j)) != 0u) ? -g : g;
                    const int yq = (int)(i8)fwe_ldg(yb + 4u + 8u * (u32)l + (u32)j);
                    group_sum += wq * yq;
                }
                if (l < 2) {
                    sumi0 += group_sum;
                } else {
                    sumi1 += group_sum;
                }
            }
            const int ls0 = 2 * (int)(sc_byte & 0x0fu) + 1;
            const int ls1 = 2 * (int)(sc_byte >> 4) + 1;
            const int isum = ls0 * sumi0 + ls1 * sumi1;
            const float scale = fwe_ieee_mul_f32(fwe_ieee_mul_f32(d, d8), 0.125f);
            acc[c] = fwe_fma_f32(scale, (float)isum, acc[c]);
        }
    }
    glm_store_columns(acc, lane, row, out_dim, output);
}

// ---------- IQ3_XXS: 8 lanes per 256-element super-block (`t = lane % 8`) ----------

template <int K>
__device__ __forceinline__ void glm_gemv_iq3_xxs_impl(
    const u8* __restrict__ weights,
    const u32* __restrict__ iq3_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row,
    u32 lane
) {
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u8* row_ptr = weights + (u64)row * (u64)nb * 98ull;
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    const u32 step = 4u;
    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += step) {
        const u8* wb = row_ptr + (u64)kbx * 98ull;
        const float d = glm_f16_le(wb);
        const u8* qs = wb + 2u + 8u * t;
        const u32 ss_off = 66u + 4u * t;
        const u32 aux32 = glm_load_u32_le(wb + ss_off);
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* yb = y_q8_1 + (u64)c * y_row_bytes + (u64)(8u * kbx + t) * 36ull;
            const float d8 = glm_f16_le(yb);
            int sumi = 0;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const u8 signs = fwe_iq_signs_parity((u8)((aux32 >> (7 * l)) & 127u));
                const u32 grid1 = iq3_grid[qs[2 * l]];
                const u32 grid2 = iq3_grid[qs[2 * l + 1]];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int g1 = (int)((grid1 >> (8 * j)) & 0xffu);
                    const int w1 = ((signs & (u8)(1u << j)) != 0u) ? -g1 : g1;
                    const int g2 = (int)((grid2 >> (8 * j)) & 0xffu);
                    const int w2 = ((signs & (u8)(1u << (j + 4))) != 0u) ? -g2 : g2;
                    const int y1 = (int)(i8)fwe_ldg(yb + 4u + 8u * (u32)l + (u32)j);
                    const int y2 = (int)(i8)fwe_ldg(yb + 4u + 8u * (u32)l + 4u + (u32)j);
                    sumi += w1 * y1 + w2 * y2;
                }
            }
            const int ls = (int)(aux32 >> 28) * 2 + 1;
            const int isum = ls * sumi;
            const float scale = fwe_ieee_mul_f32(fwe_ieee_mul_f32(d, d8), 0.25f);
            acc[c] = fwe_fma_f32(scale, (float)isum, acc[c]);
        }
    }
    glm_store_columns(acc, lane, row, out_dim, output);
}

// ---------- IQ4_XS: 8 lanes per 256-element super-block (`t = lane % 8`) ----------

template <int K>
__device__ __forceinline__ void glm_gemv_iq4_xs_impl(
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
    const u8* row_ptr = weights + (u64)row * (u64)nb * 136ull;
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    const u32 step = 4u;
    float acc[K];
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += step) {
        const u8* wb = row_ptr + (u64)kbx * 136ull;
        const float d = glm_f16_le(wb);
        const u16 scales_h = glm_load_u16_le(wb + 2);
        const u8* scales_l = wb + 4;
        const u8* qs = wb + 8;
        const int low = ((t % 2u) == 0u)
            ? (int)(scales_l[t / 2u] & 0x0fu)
            : (int)(scales_l[t / 2u] >> 4);
        const int high = (int)((scales_h >> (2u * t)) & 0x03u);
        const int sub_scale = (int)((u32)(low | (high << 4))) - 32;
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* yb = y_q8_1 + (u64)c * y_row_bytes + (u64)(8u * kbx + t) * 36ull;
            const float d8 = glm_f16_le(yb);
            int sumi = 0;
            #pragma unroll
            for (int pos = 0; pos < 32; ++pos) {
                const u8 byte = qs[16u * t + (u32)(pos & 15)];
                const u8 idx = (pos < 16) ? (u8)(byte & 0x0fu) : (u8)(byte >> 4);
                const int wq = (int)glm_iq4nl_kvalue(idx);
                const int yq = (int)(i8)fwe_ldg(yb + 4u + (u32)pos);
                sumi += wq * yq;
            }
            const int isum = sub_scale * sumi;
            const float scale = fwe_ieee_mul_f32(d, d8);
            acc[c] = fwe_fma_f32(scale, (float)isum, acc[c]);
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
GLM_GEMV_ENTRY(fwe_glm_gemv_q2_k_k_col, glm_gemv_q2_k_impl)
GLM_GEMV_ENTRY(fwe_glm_gemv_q3_k_k_col, glm_gemv_q3_k_impl)
extern "C" __global__ void fwe_glm_gemv_iq2_xs_k_col(
    const u8* __restrict__ weights,
    const u64* __restrict__ iq2_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 k
) {
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim) return;
    GLM_DISPATCH_K_COL(
        glm_gemv_iq2_xs_impl, weights, iq2_grid, y_q8_1, output, in_dim, out_dim, row, lane
    );
}

extern "C" __global__ void fwe_glm_gemv_iq3_xxs_k_col(
    const u8* __restrict__ weights,
    const u32* __restrict__ iq3_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 k
) {
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim) return;
    GLM_DISPATCH_K_COL(
        glm_gemv_iq3_xxs_impl, weights, iq3_grid, y_q8_1, output, in_dim, out_dim, row, lane
    );
}
GLM_GEMV_ENTRY(fwe_glm_gemv_iq4_xs_k_col, glm_gemv_iq4_xs_impl)
