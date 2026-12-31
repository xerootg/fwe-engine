// Dense GEMV and on-device `Q8_1` activation quantization in the `IeeeLane32` reference order for
// all nine `IeeeDotWeight` weight types, K output columns 1..=8.
//
// Every lane reproduces its host sequence from `fwe_core::ieee_lane32` bit-for-bit: the same
// lane-to-block mapping, packed 4-byte signed integer dot products (`fwe_dp4a`), the same `f16`
// scale reads, explicit `fwe_fma_f32` (single-rounded) and `fwe_ieee_mul_f32` / `fwe_ieee_add_f32`
// (unfused), and the 32-lane xor butterfly `fwe_warp_reduce_sum_xor_f32`. Layouts: `weights` holds
// `out_dim` rows of block-encoded weight bytes; `y_q8_1` holds `k` consecutive rows of
// `quantize_q8_1_row` output (`nb * 36` bytes each, `nb = in_dim / 32`); `output` holds
// `k * out_dim` f32 results in `[column][row]` order.

__device__ __forceinline__ u16 glm_load_u16_align2(const u8* p) {
#if defined(__CUDACC_RTC__) || defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return fwe_ldg((const u16*)p);
#else
    return (u16)p[0] | ((u16)p[1] << 8);
#endif
}

__device__ __forceinline__ u32 glm_load_u32_align4(const u8* p) {
#if defined(__CUDACC_RTC__) || defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return fwe_ldg((const u32*)p);
#else
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
#endif
}

__device__ __forceinline__ int glm_load_i32_align4(const u8* p) {
    return (int)glm_load_u32_align4(p);
}

__device__ __forceinline__ u32 glm_load_u32_align2(const u8* p) {
    return (u32)glm_load_u16_align2(p) | ((u32)glm_load_u16_align2(p + 2u) << 16);
}

__device__ __forceinline__ float glm_f16_le(const u8* p) {
    return fwe_f16_to_f32(glm_load_u16_align2(p));
}

__device__ __forceinline__ int glm_apply_signs4(u32 g4, u8 s4) {
    const int g0 = (int)(g4 & 0xffu);
    const int g1 = (int)((g4 >> 8) & 0xffu);
    const int g2 = (int)((g4 >> 16) & 0xffu);
    const int g3 = (int)((g4 >> 24) & 0xffu);
    const u32 b0 = (u32)(u8)(((s4 & 1u) != 0u) ? -g0 : g0);
    const u32 b1 = (u32)(u8)(((s4 & 2u) != 0u) ? -g1 : g1);
    const u32 b2 = (u32)(u8)(((s4 & 4u) != 0u) ? -g2 : g2);
    const u32 b3 = (u32)(u8)(((s4 & 8u) != 0u) ? -g3 : g3);
    return (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__device__ __forceinline__ i8 glm_ieee_round_ties_even_i8(float v) {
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

__device__ __constant__ i8 GLM_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ i8 glm_iq4nl_kvalue(u8 idx) {
    return GLM_KVALUES_IQ4NL[idx];
}

// ---------- On-device `Q8_1` activation quantization (`IeeeLane32`) ----------
// Launch geometry: `block = (32, warps_per_block, 1)`,
// `grid = (ceil((in_dim / 32) * k / warps_per_block), 1, 1)`.
// Each 32-lane warp quantizes one 32-element activation block in `[column][block]` order into
// `36` bytes (`f16 d`, `f16 s`, `i8 qs[32]`). If any input element in the block is non-finite or
// `d` overflows binary16, both `d` and `s` are written as canonical quiet NaN (`0x7e00`) and all
// 32 quantized bytes are zeroed so `Q81Block` validation and downstream dots reject it
// deterministically.

extern "C" __global__ void fwe_glm_quantize_q8_1(
    const float* __restrict__ x,
    u8* __restrict__ y_q8_1,
    u32 in_dim,
    u32 k
) {
    const u32 nb = in_dim / 32u;
    const u32 total_blocks = nb * k;
    const u32 warp_idx = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 lane = threadIdx.x;
    if (warp_idx >= total_blocks) return;

    const u32 col = warp_idx / nb;
    const u32 blk = warp_idx % nb;
    const float v = fwe_ldg(x + (u64)col * (u64)in_dim + (u64)blk * 32ull + (u64)lane);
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

    u8* dst = y_q8_1 + ((u64)col * (u64)nb + (u64)blk) * 36ull;
    if (any_non_finite || ((d_f16 & 0x7c00u) == 0x7c00u)) {
        if (lane == 0u) {
            dst[0] = 0x00u;
            dst[1] = 0x7eu;
            dst[2] = 0x00u;
            dst[3] = 0x7eu;
        }
        dst[4u + lane] = 0u;
        return;
    }

    const u16 s_f16 = fwe_f32_to_f16(sum);
    if (lane == 0u) {
        dst[0] = (u8)(d_f16 & 0xffu);
        dst[1] = (u8)(d_f16 >> 8);
        dst[2] = (u8)(s_f16 & 0xffu);
        dst[3] = (u8)(s_f16 >> 8);
    }

    i8 q = 0;
    if (d != 0.0f) {
        if (fwe_float_as_uint(d) < 0x00800000u) {
            const float prescale = fwe_uint_as_float(0x4b800000u);
            const float inv_d = fwe_ieee_rcp_f32(fwe_ieee_mul_f32(d, prescale));
            q = glm_ieee_round_ties_even_i8(
                fwe_ieee_mul_f32(fwe_ieee_mul_f32(v, prescale), inv_d)
            );
        } else {
            const float inv_d = fwe_ieee_rcp_f32(d);
            q = glm_ieee_round_ties_even_i8(fwe_ieee_mul_f32(v, inv_d));
        }
    }
    dst[4u + lane] = (u8)q;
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
        const float dw = glm_f16_le(wb);
        const int w0 = (int)glm_load_u32_align2(wb + 2u + elem_off);
        const int w1 = (int)glm_load_u32_align2(wb + 6u + elem_off);
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* yb = y_q8_1 + (u64)c * y_row_bytes + (u64)kbx * 36ull;
            const int y0 = glm_load_i32_align4(yb + 4u + elem_off);
            const int y1 = glm_load_i32_align4(yb + 8u + elem_off);
            const int sumi = fwe_dp4a(w1, y1, fwe_dp4a(w0, y0, 0));
            const float scale = fwe_ieee_mul_f32(dw, glm_f16_le(yb));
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
        const u32 dm_bits = glm_load_u32_align4(wb);
        const float d = fwe_f16_to_f32((u16)(dm_bits & 0xffffu));
        const float dmin = fwe_f16_to_f32((u16)(dm_bits >> 16));
        const u8* scales = wb + 4;
        const u8* qs_group = wb + QS_OFF + 32u * q_group;
        const u32 qs_h0 = glm_load_u32_align4(qs_group + sub);
        const u32 qs_h1 = glm_load_u32_align4(qs_group + 16u + sub);
        const u32 qh_h0 = HAS_HIGH ? glm_load_u32_align4(wb + 16u + sub) : 0u;
        const u32 qh_h1 = HAS_HIGH ? glm_load_u32_align4(wb + 32u + sub) : 0u;

        int sc[2];
        int mv[2];
        int w0[2];
        int w1[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const u32 s = 2u * q_group + (u32)i;
            u8 sc_u8;
            u8 m_u8;
            fwe_get_scale_min_k4((int)s, scales, &sc_u8, &m_u8);
            sc[i] = (int)sc_u8;
            mv[i] = (int)m_u8;
            const u32 shift = 4u * (u32)i;
            const u32 lo0 = (qs_h0 >> shift) & 0x0f0f0f0fu;
            const u32 lo1 = (qs_h1 >> shift) & 0x0f0f0f0fu;
            const u32 hi0 = HAS_HIGH ? (((qh_h0 >> s) & 0x01010101u) << 4) : 0u;
            const u32 hi1 = HAS_HIGH ? (((qh_h1 >> s) & 0x01010101u) << 4) : 0u;
            w0[i] = (int)(lo0 | hi0);
            w1[i] = (int)(lo1 | hi1);
        }

        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* y_base = y_q8_1 + (u64)c * y_row_bytes;
            float sumf_d = 0.0f;
            float sumf_m = 0.0f;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const u32 s = 2u * q_group + (u32)i;
                const u8* yb = y_base + (u64)(8u * kbx + s) * 36ull;
                const float d8 = glm_f16_le(yb);
                const int y0 = glm_load_i32_align4(yb + 4u + sub);
                const int y1 = glm_load_i32_align4(yb + 20u + sub);
                const int dot1 = fwe_dp4a(w1[i], y1, fwe_dp4a(w0[i], y0, 0));
                const int dot2 = fwe_dp4a(0x01010101, y1, fwe_dp4a(0x01010101, y0, 0));
                const float xd = (float)(dot1 * sc[i]);
                const float xm = (float)(dot2 * mv[i]);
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
        const u8* ql_ptr = wb + 64u * half_128 + 32u * q_pair + sub8;
        const u8* qh_ptr = wb + 128u + 32u * half_128 + sub8;
        const u8* scales = wb + 192;
        const float d = glm_f16_le(wb + 208);

        const u32 ql0 = glm_load_u32_align2(ql_ptr);
        const u32 ql1 = glm_load_u32_align2(ql_ptr + 4u);
        const u32 qh0 = glm_load_u32_align2(qh_ptr);
        const u32 qh1 = glm_load_u32_align2(qh_ptr + 4u);

        int sc[2];
        int w0[2];
        int w1[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            sc[i] = (int)(i8)scales[scale_offset + 4u * (u32)i];
            const u32 ql_shift = 4u * (u32)i;
            const u32 qh_shift = 2u * (2u * (u32)i + q_pair);
            const u32 u0 =
                ((ql0 >> ql_shift) & 0x0f0f0f0fu) | (((qh0 >> qh_shift) & 0x03030303u) << 4);
            const u32 u1 =
                ((ql1 >> ql_shift) & 0x0f0f0f0fu) | (((qh1 >> qh_shift) & 0x03030303u) << 4);
            const u32 neg0 = (~u0) & 0x20202020u;
            const u32 neg1 = (~u1) & 0x20202020u;
            w0[i] = (int)((u0 & 0x1f1f1f1fu) | neg0 | (neg0 << 1) | (neg0 << 2));
            w1[i] = (int)((u1 & 0x1f1f1f1fu) | neg1 | (neg1 << 1) | (neg1 << 2));
        }

        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* y_base = y_q8_1 + (u64)c * y_row_bytes;
            float sumf = 0.0f;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const u8* yb =
                    y_base + (u64)(8u * kbx + bq8_offset + 2u * (u32)i) * 36ull;
                const float d8 = glm_f16_le(yb);
                const int y0 = glm_load_i32_align4(yb + 4u + sub8);
                const int y1 = glm_load_i32_align4(yb + 8u + sub8);
                const int sumi = fwe_dp4a(w1[i], y1, fwe_dp4a(w0[i], y0, 0));
                sumf = fwe_fma_f32(d8, (float)(sumi * sc[i]), sumf);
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
        const u32 q_lo = glm_load_u32_align4(qs_half + sub8);
        const u32 q_hi = glm_load_u32_align4(qs_half + sub8 + 4u);
        const u32 dm_bits = glm_load_u32_align4(wb + 80u);
        const float d = fwe_f16_to_f32((u16)(dm_bits & 0xffffu));
        const float dmin = fwe_f16_to_f32((u16)(dm_bits >> 16));

        int sc[4];
        int mv[4];
        int w0[4];
        int w1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u8 sc_byte = scales[8u * half_128 + 2u * (u32)j + sub16];
            sc[j] = (int)(sc_byte & 0x0fu);
            mv[j] = (int)(sc_byte >> 4);
            const u32 shift = 2u * (u32)j;
            w0[j] = (int)((q_lo >> shift) & 0x03030303u);
            w1[j] = (int)((q_hi >> shift) & 0x03030303u);
        }

        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* y_base = y_q8_1 + (u64)c * y_row_bytes;
            float sumf_d = 0.0f;
            float sumf_m = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const u8* yb = y_base + (u64)(8u * kbx + 4u * half_128 + (u32)j) * 36ull;
                const float d8 = glm_f16_le(yb);
                const int y0 = glm_load_i32_align4(yb + 4u + sub8);
                const int y1 = glm_load_i32_align4(yb + 8u + sub8);
                const int sumi_d = fwe_dp4a(w1[j], y1, fwe_dp4a(w0[j], y0, 0));
                const int sumi_m = fwe_dp4a(0x01010101, y1, fwe_dp4a(0x01010101, y0, 0));
                sumf_d = fwe_fma_f32(d8, (float)(sumi_d * sc[j]), sumf_d);
                sumf_m = fwe_fma_f32(d8, (float)(sumi_m * mv[j]), sumf_m);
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
        const u32 a0 = glm_load_u32_align2(wb + 96);
        const u32 a1 = glm_load_u32_align2(wb + 100);
        const u32 tmp = glm_load_u32_align2(wb + 104);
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

        const u32 hm0 = glm_load_u32_align2(hm + sub8);
        const u32 hm1 = glm_load_u32_align2(hm + sub8 + 4u);
        const u32 qs0 = glm_load_u32_align2(qs_half + sub8);
        const u32 qs1 = glm_load_u32_align2(qs_half + sub8 + 4u);

        int sc[4];
        int w0[4];
        int w1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sc[j] = (int)scales[8u * half_128 + 2u * (u32)j + sub16] - 32;
            const u32 shift = 2u * (u32)j;
            const u32 hbit = 4u * half_128 + (u32)j;
            const u32 lo0 = (qs0 >> shift) & 0x03030303u;
            const u32 lo1 = (qs1 >> shift) & 0x03030303u;
            const u32 neg0 = ((~(hm0 >> hbit)) & 0x01010101u) * 0xfcu;
            const u32 neg1 = ((~(hm1 >> hbit)) & 0x01010101u) * 0xfcu;
            w0[j] = (int)(lo0 | neg0);
            w1[j] = (int)(lo1 | neg1);
        }

        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* y_base = y_q8_1 + (u64)c * y_row_bytes;
            float sumf = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const u8* yb = y_base + (u64)(8u * kbx + 4u * half_128 + (u32)j) * 36ull;
                const float d8 = glm_f16_le(yb);
                const int y0 = glm_load_i32_align4(yb + 4u + sub8);
                const int y1 = glm_load_i32_align4(yb + 8u + sub8);
                const int sumi = fwe_dp4a(w1[j], y1, fwe_dp4a(w0[j], y0, 0));
                sumf = fwe_fma_f32(d8, (float)(sumi * sc[j]), sumf);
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
        const int ls0 = 2 * (int)(sc_byte & 0x0fu) + 1;
        const int ls1 = 2 * (int)(sc_byte >> 4) + 1;

        int w0[4];
        int w1[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const u16 code = glm_load_u16_align2(codes + 2u * (u32)l);
            const u64 grid = fwe_ldg(iq2_grid + (code & 511u));
            const u8 signs = fwe_iq_signs_parity((u8)(code >> 9));
            w0[l] = glm_apply_signs4((u32)(grid & 0xffffffffull), (u8)(signs & 0x0fu));
            w1[l] = glm_apply_signs4((u32)(grid >> 32), (u8)(signs >> 4));
        }

        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* yb = y_q8_1 + (u64)c * y_row_bytes + (u64)(8u * kbx + t) * 36ull;
            const float d8 = glm_f16_le(yb);
            int sumi0 = fwe_dp4a(w0[0], glm_load_i32_align4(yb + 4u), 0);
            sumi0 = fwe_dp4a(w1[0], glm_load_i32_align4(yb + 8u), sumi0);
            sumi0 = fwe_dp4a(w0[1], glm_load_i32_align4(yb + 12u), sumi0);
            sumi0 = fwe_dp4a(w1[1], glm_load_i32_align4(yb + 16u), sumi0);
            int sumi1 = fwe_dp4a(w0[2], glm_load_i32_align4(yb + 20u), 0);
            sumi1 = fwe_dp4a(w1[2], glm_load_i32_align4(yb + 24u), sumi1);
            sumi1 = fwe_dp4a(w0[3], glm_load_i32_align4(yb + 28u), sumi1);
            sumi1 = fwe_dp4a(w1[3], glm_load_i32_align4(yb + 32u), sumi1);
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
        const u32 aux32 = glm_load_u32_align2(wb + 66u + 4u * t);
        const int ls = (int)(aux32 >> 28) * 2 + 1;

        int w0[4];
        int w1[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const u8 signs = fwe_iq_signs_parity((u8)((aux32 >> (7 * l)) & 127u));
            const u32 grid1 = fwe_ldg(iq3_grid + qs[2 * l]);
            const u32 grid2 = fwe_ldg(iq3_grid + qs[2 * l + 1]);
            w0[l] = glm_apply_signs4(grid1, (u8)(signs & 0x0fu));
            w1[l] = glm_apply_signs4(grid2, (u8)(signs >> 4));
        }

        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* yb = y_q8_1 + (u64)c * y_row_bytes + (u64)(8u * kbx + t) * 36ull;
            const float d8 = glm_f16_le(yb);
            int sumi = 0;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int y0 = glm_load_i32_align4(yb + 4u + 8u * (u32)l);
                const int y1 = glm_load_i32_align4(yb + 8u + 8u * (u32)l);
                sumi = fwe_dp4a(w0[l], y0, sumi);
                sumi = fwe_dp4a(w1[l], y1, sumi);
            }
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
        const u32 hdr0 = glm_load_u32_align4(wb);
        const float d = fwe_f16_to_f32((u16)(hdr0 & 0xffffu));
        const u16 scales_h = (u16)(hdr0 >> 16);
        const u8* scales_l = wb + 4;
        const u8* qs_t = wb + 8u + 16u * t;
        const int low = ((t % 2u) == 0u)
            ? (int)(scales_l[t / 2u] & 0x0fu)
            : (int)(scales_l[t / 2u] >> 4);
        const int high = (int)((scales_h >> (2u * t)) & 0x03u);
        const int sub_scale = (int)((u32)(low | (high << 4))) - 32;

        int w_lo[4];
        int w_hi[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const u32 q4 = glm_load_u32_align4(qs_t + 4u * (u32)g);
            const u32 b0 = q4 & 0xffu;
            const u32 b1 = (q4 >> 8) & 0xffu;
            const u32 b2 = (q4 >> 16) & 0xffu;
            const u32 b3 = (q4 >> 24) & 0xffu;
            w_lo[g] = (int)(
                ((u32)(u8)glm_iq4nl_kvalue((u8)(b0 & 0x0fu)))
                | (((u32)(u8)glm_iq4nl_kvalue((u8)(b1 & 0x0fu))) << 8)
                | (((u32)(u8)glm_iq4nl_kvalue((u8)(b2 & 0x0fu))) << 16)
                | (((u32)(u8)glm_iq4nl_kvalue((u8)(b3 & 0x0fu))) << 24)
            );
            w_hi[g] = (int)(
                ((u32)(u8)glm_iq4nl_kvalue((u8)(b0 >> 4)))
                | (((u32)(u8)glm_iq4nl_kvalue((u8)(b1 >> 4))) << 8)
                | (((u32)(u8)glm_iq4nl_kvalue((u8)(b2 >> 4))) << 16)
                | (((u32)(u8)glm_iq4nl_kvalue((u8)(b3 >> 4))) << 24)
            );
        }

        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* yb = y_q8_1 + (u64)c * y_row_bytes + (u64)(8u * kbx + t) * 36ull;
            const float d8 = glm_f16_le(yb);
            int sumi = 0;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int y_lo = glm_load_i32_align4(yb + 4u + 4u * (u32)g);
                const int y_hi = glm_load_i32_align4(yb + 20u + 4u * (u32)g);
                sumi = fwe_dp4a(w_lo[g], y_lo, sumi);
                sumi = fwe_dp4a(w_hi[g], y_hi, sumi);
            }
            const int isum = sub_scale * sumi;
            const float scale = fwe_ieee_mul_f32(d, d8);
            acc[c] = fwe_fma_f32(scale, (float)isum, acc[c]);
        }
    }
    glm_store_columns(acc, lane, row, out_dim, output);
}

#define GLM_RUN_K_COL_POW2(FN, W_PTR, Y_PTR, O_PTR, IN_DIM, OUT_DIM, ROW, LANE, K_VAL) \
    do { \
        if ((K_VAL) >= 1u && (K_VAL) <= 8u) { \
            const u64 _y_row_b = (u64)((IN_DIM) / 32u) * 36ull; \
            u32 _rem = (K_VAL); \
            u32 _off = 0u; \
            while (_rem >= 4u) { \
                FN<4>((W_PTR), (Y_PTR) + (u64)_off * _y_row_b, (O_PTR) + (u64)_off * (u64)(OUT_DIM), (IN_DIM), (OUT_DIM), (ROW), (LANE)); \
                _off += 4u; \
                _rem -= 4u; \
            } \
            if (_rem >= 2u) { \
                FN<2>((W_PTR), (Y_PTR) + (u64)_off * _y_row_b, (O_PTR) + (u64)_off * (u64)(OUT_DIM), (IN_DIM), (OUT_DIM), (ROW), (LANE)); \
                _off += 2u; \
                _rem -= 2u; \
            } \
            if (_rem >= 1u) { \
                FN<1>((W_PTR), (Y_PTR) + (u64)_off * _y_row_b, (O_PTR) + (u64)_off * (u64)(OUT_DIM), (IN_DIM), (OUT_DIM), (ROW), (LANE)); \
            } \
        } \
    } while (0)

#define GLM_RUN_K_COL_GRID_POW2(FN, W_PTR, GRID_PTR, Y_PTR, O_PTR, IN_DIM, OUT_DIM, ROW, LANE, K_VAL) \
    do { \
        if ((K_VAL) >= 1u && (K_VAL) <= 8u) { \
            const u64 _y_row_b = (u64)((IN_DIM) / 32u) * 36ull; \
            u32 _rem = (K_VAL); \
            u32 _off = 0u; \
            while (_rem >= 4u) { \
                FN<4>((W_PTR), (GRID_PTR), (Y_PTR) + (u64)_off * _y_row_b, (O_PTR) + (u64)_off * (u64)(OUT_DIM), (IN_DIM), (OUT_DIM), (ROW), (LANE)); \
                _off += 4u; \
                _rem -= 4u; \
            } \
            if (_rem >= 2u) { \
                FN<2>((W_PTR), (GRID_PTR), (Y_PTR) + (u64)_off * _y_row_b, (O_PTR) + (u64)_off * (u64)(OUT_DIM), (IN_DIM), (OUT_DIM), (ROW), (LANE)); \
                _off += 2u; \
                _rem -= 2u; \
            } \
            if (_rem >= 1u) { \
                FN<1>((W_PTR), (GRID_PTR), (Y_PTR) + (u64)_off * _y_row_b, (O_PTR) + (u64)_off * (u64)(OUT_DIM), (IN_DIM), (OUT_DIM), (ROW), (LANE)); \
            } \
        } \
    } while (0)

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
        GLM_RUN_K_COL_POW2(IMPL, weights, y_q8_1, output, in_dim, out_dim, row, lane, k); \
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
    GLM_RUN_K_COL_GRID_POW2(
        glm_gemv_iq2_xs_impl, weights, iq2_grid, y_q8_1, output, in_dim, out_dim, row, lane, k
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
    GLM_RUN_K_COL_GRID_POW2(
        glm_gemv_iq3_xxs_impl, weights, iq3_grid, y_q8_1, output, in_dim, out_dim, row, lane, k
    );
}
GLM_GEMV_ENTRY(fwe_glm_gemv_iq4_xs_k_col, glm_gemv_iq4_xs_impl)

// ---------- Batched Multi-Projection `IeeeLane32` GEMV (up to 6 matrices, shared input) ----------

#define GLM_MULTI_GEMV_SELECT_MAT() \
    const u32 global_row = blockIdx.x * blockDim.y + threadIdx.y; \
    const u32 lane = threadIdx.x; \
    const u8* w = nullptr; \
    float* o = nullptr; \
    u32 local_row = 0u; \
    u32 out_dim = 0u; \
    if (n_mats >= 1u && global_row < end0) { \
        w = w0; o = o0; local_row = global_row; out_dim = end0; \
    } else if (n_mats >= 2u && global_row < end1) { \
        w = w1; o = o1; local_row = global_row - end0; out_dim = end1 - end0; \
    } else if (n_mats >= 3u && global_row < end2) { \
        w = w2; o = o2; local_row = global_row - end1; out_dim = end2 - end1; \
    } else if (n_mats >= 4u && global_row < end3) { \
        w = w3; o = o3; local_row = global_row - end2; out_dim = end3 - end2; \
    } else if (n_mats >= 5u && global_row < end4) { \
        w = w4; o = o4; local_row = global_row - end3; out_dim = end4 - end3; \
    } else if (n_mats >= 6u && global_row < end5) { \
        w = w5; o = o5; local_row = global_row - end4; out_dim = end5 - end4; \
    } else { \
        return; \
    }

#define GLM_MULTI_GEMV_ENTRY(NAME, IMPL) \
    extern "C" __global__ void NAME( \
        const u8* __restrict__ w0, float* __restrict__ o0, u32 end0, \
        const u8* __restrict__ w1, float* __restrict__ o1, u32 end1, \
        const u8* __restrict__ w2, float* __restrict__ o2, u32 end2, \
        const u8* __restrict__ w3, float* __restrict__ o3, u32 end3, \
        const u8* __restrict__ w4, float* __restrict__ o4, u32 end4, \
        const u8* __restrict__ w5, float* __restrict__ o5, u32 end5, \
        const u8* __restrict__ y_q8_1, \
        u32 n_mats, \
        u32 in_dim, \
        u32 k \
    ) { \
        GLM_MULTI_GEMV_SELECT_MAT() \
        GLM_RUN_K_COL_POW2(IMPL, w, y_q8_1, o, in_dim, out_dim, local_row, lane, k); \
    }

GLM_MULTI_GEMV_ENTRY(fwe_glm_multi_gemv_q8_0_k_col, glm_gemv_q8_0_impl)
GLM_MULTI_GEMV_ENTRY(fwe_glm_multi_gemv_q4_k_k_col, glm_gemv_q4_k_impl)
GLM_MULTI_GEMV_ENTRY(fwe_glm_multi_gemv_q5_k_k_col, glm_gemv_q5_k_impl)
GLM_MULTI_GEMV_ENTRY(fwe_glm_multi_gemv_q6_k_k_col, glm_gemv_q6_k_impl)
GLM_MULTI_GEMV_ENTRY(fwe_glm_multi_gemv_q2_k_k_col, glm_gemv_q2_k_impl)
GLM_MULTI_GEMV_ENTRY(fwe_glm_multi_gemv_q3_k_k_col, glm_gemv_q3_k_impl)

extern "C" __global__ void fwe_glm_multi_gemv_iq2_xs_k_col(
    const u8* __restrict__ w0, float* __restrict__ o0, u32 end0,
    const u8* __restrict__ w1, float* __restrict__ o1, u32 end1,
    const u8* __restrict__ w2, float* __restrict__ o2, u32 end2,
    const u8* __restrict__ w3, float* __restrict__ o3, u32 end3,
    const u8* __restrict__ w4, float* __restrict__ o4, u32 end4,
    const u8* __restrict__ w5, float* __restrict__ o5, u32 end5,
    const u64* __restrict__ iq2_grid,
    const u8* __restrict__ y_q8_1,
    u32 n_mats,
    u32 in_dim,
    u32 k
) {
    GLM_MULTI_GEMV_SELECT_MAT()
    GLM_RUN_K_COL_GRID_POW2(
        glm_gemv_iq2_xs_impl, w, iq2_grid, y_q8_1, o, in_dim, out_dim, local_row, lane, k
    );
}

extern "C" __global__ void fwe_glm_multi_gemv_iq3_xxs_k_col(
    const u8* __restrict__ w0, float* __restrict__ o0, u32 end0,
    const u8* __restrict__ w1, float* __restrict__ o1, u32 end1,
    const u8* __restrict__ w2, float* __restrict__ o2, u32 end2,
    const u8* __restrict__ w3, float* __restrict__ o3, u32 end3,
    const u8* __restrict__ w4, float* __restrict__ o4, u32 end4,
    const u8* __restrict__ w5, float* __restrict__ o5, u32 end5,
    const u32* __restrict__ iq3_grid,
    const u8* __restrict__ y_q8_1,
    u32 n_mats,
    u32 in_dim,
    u32 k
) {
    GLM_MULTI_GEMV_SELECT_MAT()
    GLM_RUN_K_COL_GRID_POW2(
        glm_gemv_iq3_xxs_impl, w, iq3_grid, y_q8_1, o, in_dim, out_dim, local_row, lane, k
    );
}

GLM_MULTI_GEMV_ENTRY(fwe_glm_multi_gemv_iq4_xs_k_col, glm_gemv_iq4_xs_impl)
