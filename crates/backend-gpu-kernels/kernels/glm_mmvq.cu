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

__device__ __forceinline__ u8 glm_iq_signs_parity(u8 idx7) {
    const u8 v = idx7 & 0x7fu;
    return v | (u8)((fwe_popc32(v) & 1u) << 7);
}

__device__ __constant__ i8 GLM_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ i8 glm_iq4nl_kvalue(u8 idx) {
    return GLM_KVALUES_IQ4NL[idx];
}

// The IQ2_XS and IQ3_XXS lattice grids, transcribed from the GGML k-quant spec tables
// (`fwe_core::ggml_quant::IQ2XS_GRID` / `IQ3XXS_GRID`).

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
                const u64 grid = GLM_IQ2XS_GRID[code & 511u];
                const u8 signs = glm_iq_signs_parity((u8)(code >> 9));
                int group_sum = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int g = (int)(i8)((grid >> (8 * j)) & 0xffu);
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
                const u8 signs = glm_iq_signs_parity((u8)((aux32 >> (7 * l)) & 127u));
                const u32 grid1 = GLM_IQ3XXS_GRID[qs[2 * l]];
                const u32 grid2 = GLM_IQ3XXS_GRID[qs[2 * l + 1]];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int g1 = (int)(i8)((grid1 >> (8 * j)) & 0xffu);
                    const int w1 = ((signs & (u8)(1u << j)) != 0u) ? -g1 : g1;
                    const int g2 = (int)(i8)((grid2 >> (8 * j)) & 0xffu);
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
GLM_GEMV_ENTRY(fwe_glm_gemv_iq2_xs_k_col, glm_gemv_iq2_xs_impl)
GLM_GEMV_ENTRY(fwe_glm_gemv_iq3_xxs_k_col, glm_gemv_iq3_xxs_impl)
GLM_GEMV_ENTRY(fwe_glm_gemv_iq4_xs_k_col, glm_gemv_iq4_xs_impl)
__device__ __constant__ u64 GLM_IQ2XS_GRID[512] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x080808080819192b,
    0x0808080808192b19, 0x08080808082b0808, 0x08080808082b082b, 0x08080808082b1919,
    0x08080808082b2b08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192b,
    0x0808080819082b19, 0x0808080819190808, 0x080808081919082b, 0x0808080819191919,
    0x0808080819192b08, 0x08080808192b0819, 0x08080808192b1908, 0x080808082b080808,
    0x080808082b08082b, 0x080808082b081919, 0x080808082b082b08, 0x080808082b190819,
    0x080808082b191908, 0x080808082b192b19, 0x080808082b2b0808, 0x0808081908080819,
    0x0808081908081908, 0x080808190808192b, 0x0808081908082b19, 0x0808081908190808,
    0x080808190819082b, 0x0808081908191919, 0x0808081908192b08, 0x0808081908192b2b,
    0x08080819082b0819, 0x08080819082b1908, 0x0808081919080808, 0x080808191908082b,
    0x0808081919081919, 0x0808081919082b08, 0x0808081919190819, 0x0808081919191908,
    0x08080819192b0808, 0x08080819192b2b08, 0x080808192b080819, 0x080808192b081908,
    0x080808192b190808, 0x0808082b08080808, 0x0808082b0808082b, 0x0808082b08081919,
    0x0808082b08082b08, 0x0808082b08190819, 0x0808082b08191908, 0x0808082b082b0808,
    0x0808082b19080819, 0x0808082b19081908, 0x0808082b19190808, 0x0808082b19191919,
    0x0808082b2b080808, 0x0808082b2b082b2b, 0x0808190808080819, 0x0808190808081908,
    0x080819080808192b, 0x0808190808082b19, 0x0808190808190808, 0x080819080819082b,
    0x0808190808191919, 0x0808190808192b08, 0x08081908082b0819, 0x08081908082b1908,
    0x0808190819080808, 0x080819081908082b, 0x0808190819081919, 0x0808190819082b08,
    0x0808190819190819, 0x0808190819191908, 0x080819081919192b, 0x08081908192b0808,
    0x080819082b080819, 0x080819082b081908, 0x080819082b190808, 0x0808191908080808,
    0x080819190808082b, 0x0808191908081919, 0x0808191908082b08, 0x0808191908190819,
    0x0808191908191908, 0x08081919082b0808, 0x0808191919080819, 0x0808191919081908,
    0x0808191919190808, 0x08081919192b0819, 0x080819192b080808, 0x0808192b08080819,
    0x0808192b08081908, 0x0808192b08190808, 0x0808192b082b192b, 0x0808192b19080808,
    0x0808192b1908082b, 0x0808192b2b081908, 0x08082b0808080808, 0x08082b080808082b,
    0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808082b2b, 0x08082b0808190819,
    0x08082b0808191908, 0x08082b08082b0808, 0x08082b08082b1919, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b0819192b08, 0x08082b082b080808,
    0x08082b082b2b0808, 0x08082b082b2b2b2b, 0x08082b1908080819, 0x08082b1908081908,
    0x08082b1908190808, 0x08082b1919080808, 0x08082b192b080819, 0x08082b192b082b19,
    0x08082b2b08080808, 0x08082b2b082b0808, 0x08082b2b082b2b08, 0x08082b2b2b19192b,
    0x08082b2b2b2b0808, 0x0819080808080819, 0x0819080808081908, 0x081908080808192b,
    0x0819080808082b19, 0x0819080808190808, 0x081908080819082b, 0x0819080808191919,
    0x0819080808192b08, 0x08190808082b0819, 0x08190808082b1908, 0x0819080819080808,
    0x081908081908082b, 0x0819080819081919, 0x0819080819082b08, 0x0819080819190819,
    0x0819080819191908, 0x08190808192b0808, 0x08190808192b2b2b, 0x081908082b080819,
    0x081908082b081908, 0x081908082b190808, 0x0819081908080808, 0x081908190808082b,
    0x0819081908081919, 0x0819081908082b08, 0x0819081908190819, 0x0819081908191908,
    0x08190819082b0808, 0x0819081919080819, 0x0819081919081908, 0x0819081919190808,
    0x081908192b080808, 0x081908192b191908, 0x081908192b19192b, 0x0819082b08080819,
    0x0819082b08081908, 0x0819082b0808192b, 0x0819082b08190808, 0x0819082b19080808,
    0x0819082b192b0808, 0x0819190808080808, 0x081919080808082b, 0x0819190808081919,
    0x0819190808082b08, 0x0819190808190819, 0x0819190808191908, 0x08191908082b0808,
    0x0819190819080819, 0x0819190819081908, 0x0819190819082b19, 0x0819190819190808,
    0x08191908192b1908, 0x081919082b080808, 0x0819191908080819, 0x0819191908081908,
    0x0819191908190808, 0x0819191919080808, 0x0819192b08080808, 0x0819192b08191908,
    0x0819192b19082b19, 0x08192b0808080819, 0x08192b0808081908, 0x08192b0808190808,
    0x08192b080819082b, 0x08192b0819080808, 0x08192b0819191908, 0x08192b082b08192b,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b19192b192b, 0x08192b2b19190819,
    0x08192b2b2b2b2b19, 0x082b080808080808, 0x082b08080808082b, 0x082b080808081919,
    0x082b080808082b08, 0x082b080808082b2b, 0x082b080808190819, 0x082b080808191908,
    0x082b0808082b0808, 0x082b080819080819, 0x082b080819081908, 0x082b080819190808,
    0x082b08082b080808, 0x082b08082b2b0808, 0x082b081908080819, 0x082b081908081908,
    0x082b081908190808, 0x082b081919080808, 0x082b081919082b08, 0x082b0819192b1919,
    0x082b082b08080808, 0x082b082b082b082b, 0x082b082b2b080808, 0x082b082b2b2b2b08,
    0x082b190808080819, 0x082b190808081908, 0x082b190808190808, 0x082b1908082b2b19,
    0x082b190819080808, 0x082b191908080808, 0x082b191919080819, 0x082b19191919082b,
    0x082b19192b192b19, 0x082b192b08080819, 0x082b192b08192b2b, 0x082b192b2b2b192b,
    0x082b2b0808080808, 0x082b2b0808082b08, 0x082b2b0808082b2b, 0x082b2b08082b0808,
    0x082b2b0819191919, 0x082b2b082b082b08, 0x082b2b082b2b082b, 0x082b2b19192b2b08,
    0x082b2b192b190808, 0x082b2b2b08082b08, 0x082b2b2b082b0808, 0x082b2b2b2b08082b,
    0x082b2b2b2b082b08, 0x082b2b2b2b082b2b, 0x1908080808080819, 0x1908080808081908,
    0x190808080808192b, 0x1908080808082b19, 0x1908080808190808, 0x190808080819082b,
    0x1908080808191919, 0x1908080808192b08, 0x19080808082b0819, 0x19080808082b1908,
    0x1908080819080808, 0x190808081908082b, 0x1908080819081919, 0x1908080819082b08,
    0x1908080819082b2b, 0x1908080819190819, 0x1908080819191908, 0x19080808192b0808,
    0x19080808192b1919, 0x190808082b080819, 0x190808082b081908, 0x190808082b190808,
    0x1908081908080808, 0x190808190808082b, 0x1908081908081919, 0x1908081908082b08,
    0x1908081908190819, 0x1908081908191908, 0x19080819082b0808, 0x1908081919080819,
    0x1908081919081908, 0x1908081919190808, 0x190808192b080808, 0x190808192b081919,
    0x190808192b2b082b, 0x1908082b08080819, 0x1908082b08081908, 0x1908082b08190808,
    0x1908082b0819082b, 0x1908082b082b2b19, 0x1908082b19080808, 0x1908190808080808,
    0x190819080808082b, 0x1908190808081919, 0x1908190808082b08, 0x1908190808190819,
    0x1908190808191908, 0x1908190808192b19, 0x19081908082b0808, 0x1908190819080819,
    0x1908190819081908, 0x1908190819190808, 0x190819082b080808, 0x190819082b191908,
    0x1908191908080819, 0x1908191908081908, 0x1908191908190808, 0x19081919082b1908,
    0x1908191919080808, 0x190819192b192b2b, 0x1908192b08080808, 0x1908192b08082b2b,
    0x1908192b19081908, 0x1908192b19190808, 0x19082b0808080819, 0x19082b0808081908,
    0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919, 0x19082b0819191908,
    0x19082b08192b082b, 0x19082b1908080808, 0x19082b1908190819, 0x19082b1919081908,
    0x19082b1919190808, 0x19082b19192b2b19, 0x19082b2b08081908, 0x1919080808080808,
    0x191908080808082b, 0x1919080808081919, 0x1919080808082b08, 0x1919080808190819,
    0x1919080808191908, 0x19190808082b0808, 0x19190808082b2b08, 0x1919080819080819,
    0x1919080819081908, 0x1919080819190808, 0x191908082b080808, 0x1919081908080819,
    0x1919081908081908, 0x1919081908190808, 0x1919081908191919, 0x1919081919080808,
    0x191908191908082b, 0x1919082b08080808, 0x1919082b19081908, 0x1919082b2b2b2b2b,
    0x1919190808080819, 0x1919190808081908, 0x1919190808190808, 0x19191908082b0819,
    0x1919190819080808, 0x19191908192b0808, 0x191919082b080819, 0x191919082b2b0819,
    0x1919191908080808, 0x1919191908082b08, 0x191919192b080808, 0x191919192b082b08,
    0x1919192b082b0819, 0x1919192b192b2b08, 0x1919192b2b2b0819, 0x19192b0808080808,
    0x19192b0808191908, 0x19192b0819080819, 0x19192b0819190808, 0x19192b082b192b19,
    0x19192b1908192b2b, 0x19192b1919080808, 0x19192b191908082b, 0x19192b2b2b081919,
    0x192b080808080819, 0x192b080808081908, 0x192b080808190808, 0x192b080819080808,
    0x192b080819191908, 0x192b0808192b082b, 0x192b08082b08192b, 0x192b08082b2b2b19,
    0x192b081908080808, 0x192b082b082b1908, 0x192b082b19082b2b, 0x192b082b2b19082b,
    0x192b190808080808, 0x192b19080819192b, 0x192b191908190808, 0x192b191919080808,
    0x192b191919081919, 0x192b19192b2b1908, 0x192b2b0808080819, 0x192b2b08192b2b2b,
    0x192b2b19082b1919, 0x192b2b2b0808192b, 0x192b2b2b19191908, 0x192b2b2b192b082b,
    0x2b08080808080808, 0x2b0808080808082b, 0x2b08080808081919, 0x2b08080808082b08,
    0x2b08080808190819, 0x2b08080808191908, 0x2b080808082b0808, 0x2b080808082b2b2b,
    0x2b08080819080819, 0x2b08080819081908, 0x2b08080819190808, 0x2b0808082b080808,
    0x2b0808082b08082b, 0x2b0808082b2b2b08, 0x2b0808082b2b2b2b, 0x2b08081908080819,
    0x2b08081908081908, 0x2b0808190808192b, 0x2b08081908190808, 0x2b08081919080808,
    0x2b08081919190819, 0x2b08081919192b19, 0x2b08082b08080808, 0x2b08082b082b0808,
    0x2b08082b2b080808, 0x2b08082b2b08082b, 0x2b08082b2b2b0808, 0x2b08082b2b2b2b08,
    0x2b08190808080819, 0x2b08190808081908, 0x2b08190808190808, 0x2b0819080819082b,
    0x2b08190808191919, 0x2b08190819080808, 0x2b081908192b0808, 0x2b0819082b082b19,
    0x2b08191908080808, 0x2b08191919081908, 0x2b0819192b2b1919, 0x2b08192b08192b08,
    0x2b08192b192b2b2b, 0x2b082b0808080808, 0x2b082b0808082b08, 0x2b082b08082b1919,
    0x2b082b0819192b2b, 0x2b082b082b080808, 0x2b082b082b08082b, 0x2b082b082b2b2b08,
    0x2b082b190808192b, 0x2b082b2b082b082b, 0x2b082b2b2b080808, 0x2b082b2b2b082b08,
    0x2b082b2b2b19192b, 0x2b082b2b2b2b2b08, 0x2b19080808080819, 0x2b19080808081908,
    0x2b19080808190808, 0x2b19080819080808, 0x2b1908081919192b, 0x2b1908082b081908,
    0x2b19081908080808, 0x2b190819082b082b, 0x2b190819192b1908, 0x2b19082b1919192b,
    0x2b19082b2b082b19, 0x2b19190808080808, 0x2b19190808081919, 0x2b19190819081908,
    0x2b19190819190808, 0x2b19190819192b08, 0x2b191919082b2b19, 0x2b1919192b190808,
    0x2b1919192b19082b, 0x2b19192b19080819, 0x2b192b0819190819, 0x2b192b082b2b192b,
    0x2b192b1919082b19, 0x2b192b2b08191919, 0x2b192b2b192b0808, 0x2b2b080808080808,
    0x2b2b08080808082b, 0x2b2b080808082b08, 0x2b2b080808082b2b, 0x2b2b0808082b0808,
    0x2b2b0808082b2b2b, 0x2b2b08082b2b0808, 0x2b2b081919190819, 0x2b2b081919192b19,
    0x2b2b08192b2b192b, 0x2b2b082b08080808, 0x2b2b082b0808082b, 0x2b2b082b08082b08,
    0x2b2b082b082b2b2b, 0x2b2b082b2b080808, 0x2b2b082b2b2b0808, 0x2b2b190819080808,
    0x2b2b19082b191919, 0x2b2b192b192b1919, 0x2b2b192b2b192b08, 0x2b2b2b0808082b2b,
    0x2b2b2b08082b0808, 0x2b2b2b08082b082b, 0x2b2b2b08082b2b08, 0x2b2b2b082b2b0808,
    0x2b2b2b082b2b2b08, 0x2b2b2b1908081908, 0x2b2b2b192b081908, 0x2b2b2b192b08192b,
    0x2b2b2b2b082b2b08, 0x2b2b2b2b082b2b2b, 0x2b2b2b2b2b190819, 0x2b2b2b2b2b2b2b2b,
};
__device__ __constant__ u32 GLM_IQ3XXS_GRID[256] = {
    0x0404_0404, 0x0404_0414, 0x0404_0424, 0x0404_0c0c, 0x0404_0c1c, 0x0404_0c3e, 0x0404_1404, 0x0404_1414,
    0x0404_1c0c, 0x0404_2414, 0x0404_3e1c, 0x0404_3e2c, 0x040c_040c, 0x040c_041c, 0x040c_0c04, 0x040c_0c14,
    0x040c_140c, 0x040c_142c, 0x040c_1c04, 0x040c_1c14, 0x040c_240c, 0x040c_2c24, 0x040c_3e04, 0x0414_0404,
    0x0414_0414, 0x0414_0424, 0x0414_0c0c, 0x0414_1404, 0x0414_1414, 0x0414_1c0c, 0x0414_1c1c, 0x0414_1c3e,
    0x0414_2c0c, 0x0414_2c3e, 0x0414_3e2c, 0x041c_040c, 0x041c_043e, 0x041c_0c04, 0x041c_0c14, 0x041c_142c,
    0x041c_3e04, 0x0424_0c1c, 0x0424_1c3e, 0x0424_2424, 0x0424_2c3e, 0x0424_3e1c, 0x0424_3e2c, 0x042c_040c,
    0x042c_043e, 0x042c_1c14, 0x042c_2c14, 0x0434_1c2c, 0x0434_3424, 0x043e_0c04, 0x043e_0c24, 0x043e_0c34,
    0x043e_241c, 0x043e_340c, 0x0c04_040c, 0x0c04_041c, 0x0c04_0c04, 0x0c04_0c14, 0x0c04_140c, 0x0c04_141c,
    0x0c04_1c04, 0x0c04_1c14, 0x0c04_1c24, 0x0c04_243e, 0x0c04_2c04, 0x0c0c_0404, 0x0c0c_0414, 0x0c0c_0c0c,
    0x0c0c_1404, 0x0c0c_1414, 0x0c14_040c, 0x0c14_041c, 0x0c14_0c04, 0x0c14_0c14, 0x0c14_140c, 0x0c14_1c04,
    0x0c14_3e14, 0x0c1c_0404, 0x0c1c_0414, 0x0c1c_1404, 0x0c1c_1c0c, 0x0c1c_2434, 0x0c1c_3434, 0x0c24_040c,
    0x0c24_042c, 0x0c24_2c04, 0x0c2c_1404, 0x0c2c_1424, 0x0c2c_2434, 0x0c2c_3e0c, 0x0c34_042c, 0x0c3e_1414,
    0x0c3e_2404, 0x1404_0404, 0x1404_0414, 0x1404_0c0c, 0x1404_0c1c, 0x1404_1404, 0x1404_1414, 0x1404_1434,
    0x1404_1c0c, 0x1404_2414, 0x140c_040c, 0x140c_041c, 0x140c_042c, 0x140c_0c04, 0x140c_0c14, 0x140c_140c,
    0x140c_1c04, 0x140c_341c, 0x140c_343e, 0x140c_3e04, 0x1414_0404, 0x1414_0414, 0x1414_0c0c, 0x1414_0c3e,
    0x1414_1404, 0x1414_1414, 0x1414_1c3e, 0x1414_2404, 0x1414_2c2c, 0x141c_040c, 0x141c_0c04, 0x141c_0c24,
    0x141c_3e04, 0x141c_3e24, 0x1424_1c2c, 0x1424_2c1c, 0x142c_041c, 0x142c_143e, 0x142c_240c, 0x142c_3e24,
    0x143e_040c, 0x143e_041c, 0x143e_0c34, 0x143e_242c, 0x1c04_040c, 0x1c04_0c04, 0x1c04_0c14, 0x1c04_140c,
    0x1c04_141c, 0x1c04_2c04, 0x1c04_342c, 0x1c04_3e14, 0x1c0c_0404, 0x1c0c_0414, 0x1c0c_1404, 0x1c0c_1c0c,
    0x1c0c_2424, 0x1c0c_2434, 0x1c14_040c, 0x1c14_041c, 0x1c14_0c04, 0x1c14_142c, 0x1c14_2c14, 0x1c14_3e14,
    0x1c1c_0c0c, 0x1c1c_1c1c, 0x1c24_1c04, 0x1c24_243e, 0x1c24_3e14, 0x1c2c_0404, 0x1c2c_0434, 0x1c2c_1414,
    0x1c2c_2c2c, 0x1c34_0c24, 0x1c34_1c34, 0x1c34_341c, 0x1c3e_1c1c, 0x1c3e_3404, 0x2404_0424, 0x2404_0c3e,
    0x2404_1c2c, 0x2404_1c3e, 0x2404_2c1c, 0x2404_2c3e, 0x240c_3e24, 0x2414_1404, 0x2414_1c3e, 0x2414_2404,
    0x2414_3404, 0x2414_3434, 0x241c_043e, 0x241c_242c, 0x2424_0424, 0x2424_2c0c, 0x2424_3424, 0x242c_142c,
    0x242c_241c, 0x242c_3e04, 0x243e_042c, 0x243e_0c04, 0x243e_0c14, 0x243e_1c04, 0x2c04_0c14, 0x2c04_240c,
    0x2c04_3e04, 0x2c0c_0404, 0x2c0c_0434, 0x2c0c_1434, 0x2c0c_2c2c, 0x2c14_0c24, 0x2c14_1c14, 0x2c14_3e14,
    0x2c1c_0414, 0x2c1c_2c1c, 0x2c24_0c04, 0x2c24_141c, 0x2c24_143e, 0x2c24_3e14, 0x2c2c_0414, 0x2c2c_1c0c,
    0x2c34_2c04, 0x2c3e_1424, 0x2c3e_2414, 0x3404_1424, 0x3404_2424, 0x3404_2434, 0x3404_3424, 0x340c_140c,
    0x340c_340c, 0x3414_0c3e, 0x3414_3424, 0x341c_1c04, 0x341c_1c34, 0x3424_2424, 0x342c_042c, 0x342c_2c14,
    0x3434_1c1c, 0x343e_041c, 0x343e_140c, 0x3e04_041c, 0x3e04_042c, 0x3e04_043e, 0x3e04_0c04, 0x3e04_1c14,
    0x3e04_2c14, 0x3e0c_1434, 0x3e0c_2404, 0x3e14_0c14, 0x3e14_242c, 0x3e14_2c14, 0x3e1c_0404, 0x3e1c_0c2c,
    0x3e1c_1c1c, 0x3e1c_3404, 0x3e24_140c, 0x3e24_240c, 0x3e2c_0404, 0x3e2c_0414, 0x3e2c_1424, 0x3e34_1c04,
};
