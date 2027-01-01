// Shared CUDA/HIP device kernels for:
//   (A) Batch-invariant `IeeeLane32` (`ieee-lane32@v1`) one-warp MoE GEMV, fused gate+up MoE GEMV,
//       fused gate+up+SwiGLU+Q8_1 decode GEMV, fused down+weighted-accum MoE decode GEMV,
//       multi-column per-head MLA GEMV, and multi-row `K = 1` per-head MLA GEMV across all 9
//       `IeeeDotWeight` formats.
//   (B) Universal `IeeeInt8Tile` (`ieee-int8-tile@v1`) v2 hardware `INT8 x INT8 -> INT32`
//       `64x64` (`K_STAGE = 4`, stride-36 `ds_load_b128`) matrix-core prefill GEMM (dense,
//       per-head MLA, and 64-col indirect expert-bucketed MoE) across all 9 `IeeeDotWeight`
//       formats using vendor-neutral `fwe_mma_i32_16x16x32_s8` / `fwe_mma_i32_16x16x16_s8`
//       prelude primitives.

__device__ __forceinline__ const u8* moe_pin_ro_ptr(const u8* p) {
#if defined(__CUDACC_RTC__) || defined(__CUDA_ARCH__)
    u64 g;
    asm("cvta.to.global.u64 %0, %1;" : "=l"(g) : "l"(p));
    const u8* out;
    asm("cvta.global.u64 %0, %1;" : "=l"(out) : "l"(g));
    return out;
#else
    return p;
#endif
}

__device__ __forceinline__ float moe_f16_le(const u8* p) {
    return fwe_f16_to_f32(fwe_load_u16_align2(p));
}

__device__ __forceinline__ u32 moe_load_u32_align4(const u8* p) {
    return fwe_load_u32_align4(p);
}

__device__ __forceinline__ int moe_load_i32_align4(const u8* p) {
    return (int)fwe_load_u32_align4(p);
}

__device__ __forceinline__ void moe_unpack_q45_k_scale_pair_words(
    u32 q_group,
    u32 w0,
    u32 w1,
    u32 w2,
    int (&sc_out)[2],
    int (&m_out)[2]
) {
    if (q_group < 2u) {
        const u32 sh = 16u * q_group;
        sc_out[0] = (int)((w0 >> sh) & 63u);
        sc_out[1] = (int)((w0 >> (sh + 8u)) & 63u);
        m_out[0]  = (int)((w1 >> sh) & 63u);
        m_out[1]  = (int)((w1 >> (sh + 8u)) & 63u);
    } else {
        const u32 sh = 16u * (q_group - 2u);
        sc_out[0] = (int)(((w2 >> sh) & 0x0fu) | (((w0 >> (sh + 6u)) & 0x03u) << 4u));
        sc_out[1] = (int)(((w2 >> (sh + 8u)) & 0x0fu) | (((w0 >> (sh + 14u)) & 0x03u) << 4u));
        m_out[0]  = (int)(((w2 >> (sh + 4u)) & 0x0fu) | (((w1 >> (sh + 6u)) & 0x03u) << 4u));
        m_out[1]  = (int)(((w2 >> (sh + 12u)) & 0x0fu) | (((w1 >> (sh + 14u)) & 0x03u) << 4u));
    }
}

__device__ __forceinline__ void moe_unpack_q45_k_scale_pair(
    u32 q_group,
    const u8* scales_align4,
    int (&sc_out)[2],
    int (&m_out)[2]
) {
    const u32 w0 = fwe_load_u32_align4(scales_align4);
    const u32 w1 = fwe_load_u32_align4(scales_align4 + 4u);
    const u32 w2 = (q_group >= 2u) ? fwe_load_u32_align4(scales_align4 + 8u) : 0u;
    moe_unpack_q45_k_scale_pair_words(q_group, w0, w1, w2, sc_out, m_out);
}

__device__ __forceinline__ void moe_unpack_q3_k_scales(const u8* sc_raw, u8 scales[16]) {
    const u32 kmask1 = 0x03030303u;
    const u32 kmask2 = 0x0f0f0f0fu;
    const u32 a0 = fwe_load_u32_align2(sc_raw);
    const u32 a1 = fwe_load_u32_align2(sc_raw + 4);
    const u32 tmp = fwe_load_u32_align2(sc_raw + 8);
    const u32 u0 = (a0 & kmask2) | ((tmp & kmask1) << 4);
    const u32 u1 = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const u32 u2 = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    const u32 u3 = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    #pragma unroll
    for (int b = 0; b < 4; ++b) scales[b] = (u8)(u0 >> (8 * b));
    #pragma unroll
    for (int b = 0; b < 4; ++b) scales[4 + b] = (u8)(u1 >> (8 * b));
    #pragma unroll
    for (int b = 0; b < 4; ++b) scales[8 + b] = (u8)(u2 >> (8 * b));
    #pragma unroll
    for (int b = 0; b < 4; ++b) scales[12 + b] = (u8)(u3 >> (8 * b));
}

__device__ __forceinline__ i8 moe_ieee_round_ties_even_i8(float v) {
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

__device__ __forceinline__ float moe_swiglu_clamp_f32(float g_in, float u_in, float limit) {
    const float neg_limit = -limit;
    const float g = (limit < g_in) ? limit : g_in;
    const float u = (u_in < neg_limit) ? neg_limit : ((limit < u_in) ? limit : u_in);
    const float neg_g = fwe_uint_as_float(fwe_float_as_uint(g) ^ 0x80000000u);
    const float denom = fwe_ieee_add_f32(1.0f, fwe_ieee_exp_f32(neg_g));
    const float sig = fwe_ieee_rcp_f32(denom);
    const float silu_g = fwe_ieee_mul_f32(g, sig);
    return fwe_ieee_mul_f32(silu_g, u);
}

__device__ __forceinline__ void moe_quantize_q8_1_warp(float v, u8* dst, u32 lane) {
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
            q = moe_ieee_round_ties_even_i8(
                fwe_ieee_mul_f32(fwe_ieee_mul_f32(v, prescale), inv_d)
            );
        } else {
            const float inv_d = fwe_ieee_rcp_f32(d);
            q = moe_ieee_round_ties_even_i8(fwe_ieee_mul_f32(v, inv_d));
        }
    }
    dst[4u + lane] = (u8)q;
}

#define MOE_STAGE_IQ2_GRID() \
    __shared__ u64 sm_iq2_grid[512]; \
    { \
        const u32 _tid = threadIdx.y * blockDim.x + threadIdx.x; \
        const u32 _nth = blockDim.x * blockDim.y; \
        for (u32 _i = _tid; _i < 512u; _i += _nth) { \
            sm_iq2_grid[_i] = fwe_ldg(iq2_grid + _i); \
        } \
        __syncthreads(); \
    }

#define MOE_STAGE_IQ3_GRID() \
    __shared__ u32 sm_iq3_grid[256]; \
    { \
        const u32 _tid = threadIdx.y * blockDim.x + threadIdx.x; \
        const u32 _nth = blockDim.x * blockDim.y; \
        for (u32 _i = _tid; _i < 256u; _i += _nth) { \
            sm_iq3_grid[_i] = fwe_ldg(iq3_grid + _i); \
        } \
        __syncthreads(); \
    }

// ============================================================================================
// (A) Batch-Invariant `IeeeLane32` MoE & Per-Head Decode GEMV Helpers (All 9 Formats)
// ============================================================================================

// ---------- Single-block `K = 1` row accumulators (shared by multi-row K=1 & fused gate+up) ----------

__device__ __forceinline__ float moe_step_q8_0(
    const u8* wb, float d8, int y0, int y1, u32 elem_off, float acc
) {
    const float dw = moe_f16_le(wb);
    const u64 w64 = fwe_load_u64_align2(wb + 2u + elem_off);
    const int w0 = (int)(u32)(w64 & 0xffffffffull);
    const int w1 = (int)(u32)(w64 >> 32u);
    const int sumi = fwe_dp4a(w1, y1, fwe_dp4a(w0, y0, 0));
    const float scale = fwe_ieee_mul_f32(dw, d8);
    return fwe_fma_f32(scale, (float)sumi, acc);
}

template <u32 QS_OFF, bool HAS_HIGH>
__device__ __forceinline__ float moe_step_q45_k(
    const u8* wb,
    u32 q_group,
    u32 sub,
    const float d8[2],
    const int y0[2],
    const int y1[2],
    const int dot2[2],
    float acc
) {
    const u32 dm_bits = moe_load_u32_align4(wb);
    const float d = fwe_f16_to_f32((u16)(dm_bits & 0xffffu));
    const float dmin = fwe_f16_to_f32((u16)(dm_bits >> 16));
    int sc[2];
    int mv[2];
    moe_unpack_q45_k_scale_pair(q_group, wb + 4u, sc, mv);
    const u8* qs_group = wb + QS_OFF + 32u * q_group;
    const u32 q4_h0 = moe_load_u32_align4(qs_group + sub);
    const u32 q4_h1 = moe_load_u32_align4(qs_group + 16u + sub);
    const u32 qh_h0 = HAS_HIGH ? moe_load_u32_align4(wb + 16u + sub) : 0u;
    const u32 qh_h1 = HAS_HIGH ? moe_load_u32_align4(wb + 32u + sub) : 0u;

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const u32 s = 2u * q_group + (u32)i;
        const u32 shift = 4u * (u32)i;
        u32 v0 = (q4_h0 >> shift) & 0x0f0f0f0fu;
        u32 v1 = (q4_h1 >> shift) & 0x0f0f0f0fu;
        if constexpr (HAS_HIGH) {
            v0 |= ((qh_h0 >> s) & 0x01010101u) << 4;
            v1 |= ((qh_h1 >> s) & 0x01010101u) << 4;
        }
        const int dot1 = fwe_dp4a((int)v1, y1[i], fwe_dp4a((int)v0, y0[i], 0));
        sumf_d = fwe_fma_f32(d8[i], (float)(dot1 * sc[i]), sumf_d);
        sumf_m = fwe_fma_f32(d8[i], (float)(dot2[i] * mv[i]), sumf_m);
    }
    const float term_min = fwe_ieee_mul_f32(dmin, sumf_m);
    return fwe_ieee_add_f32(acc, fwe_fma_f32(d, sumf_d, -term_min));
}

__device__ __forceinline__ float moe_step_q6_k(
    const u8* wb,
    u32 half_128,
    u32 q_pair,
    u32 sub8,
    u32 scale_offset,
    const float d8[2],
    const int y0[2],
    const int y1[2],
    float acc
) {
    const u8* ql = wb + 64u * half_128 + 32u * q_pair + sub8;
    const u8* qh = wb + 128u + 32u * half_128 + sub8;
    const u8* scales = wb + 192;
    const float d = moe_f16_le(wb + 208);

    const u64 ql64 = fwe_load_u64_align2(ql);
    const u32 ql0 = (u32)(ql64 & 0xffffffffull);
    const u32 ql1 = (u32)(ql64 >> 32u);
    const u64 qh64 = fwe_load_u64_align2(qh);
    const u32 qh0 = (u32)(qh64 & 0xffffffffull);
    const u32 qh1 = (u32)(qh64 >> 32u);

    float sumf = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = (int)(i8)scales[scale_offset + 4u * (u32)i];
        const u32 ql_shift = 4u * (u32)i;
        const u32 qh_shift = 2u * (2u * (u32)i + q_pair);
        const u32 u0 =
            ((ql0 >> ql_shift) & 0x0f0f0f0fu) | (((qh0 >> qh_shift) & 0x03030303u) << 4);
        const u32 u1 =
            ((ql1 >> ql_shift) & 0x0f0f0f0fu) | (((qh1 >> qh_shift) & 0x03030303u) << 4);
        const u32 neg0 = (~u0) & 0x20202020u;
        const u32 neg1 = (~u1) & 0x20202020u;
        const int w0 = (int)((u0 & 0x1f1f1f1fu) | neg0 | (neg0 << 1) | (neg0 << 2));
        const int w1 = (int)((u1 & 0x1f1f1f1fu) | neg1 | (neg1 << 1) | (neg1 << 2));
        const int sumi = fwe_dp4a(w1, y1[i], fwe_dp4a(w0, y0[i], 0));
        sumf = fwe_fma_f32(d8[i], (float)(sumi * sc), sumf);
    }
    return fwe_fma_f32(d, sumf, acc);
}

__device__ __forceinline__ float moe_step_q2_k(
    const u8* wb,
    u32 half_128,
    u32 sub8,
    u32 sub16,
    const float d8[4],
    const int y0[4],
    const int y1[4],
    const int sumi_m[4],
    float acc
) {
    const u8* scales = wb;
    const u8* qs_half = wb + 16u + 32u * half_128;
    const u32 q_lo = moe_load_u32_align4(qs_half + sub8);
    const u32 q_hi = moe_load_u32_align4(qs_half + sub8 + 4u);
    const u32 dm_bits = moe_load_u32_align4(wb + 80u);
    const float d = fwe_f16_to_f32((u16)(dm_bits & 0xffffu));
    const float dmin = fwe_f16_to_f32((u16)(dm_bits >> 16));

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const u8 sc_byte = scales[8u * half_128 + 2u * (u32)j + sub16];
        const int sc = (int)(sc_byte & 0x0fu);
        const int mv = (int)(sc_byte >> 4);
        const u32 shift = 2u * (u32)j;
        const int w0 = (int)((q_lo >> shift) & 0x03030303u);
        const int w1 = (int)((q_hi >> shift) & 0x03030303u);
        const int sumi_d = fwe_dp4a(w1, y1[j], fwe_dp4a(w0, y0[j], 0));
        sumf_d = fwe_fma_f32(d8[j], (float)(sumi_d * sc), sumf_d);
        sumf_m = fwe_fma_f32(d8[j], (float)(sumi_m[j] * mv), sumf_m);
    }
    const float term_min = fwe_ieee_mul_f32(dmin, sumf_m);
    return fwe_ieee_add_f32(acc, fwe_fma_f32(d, sumf_d, -term_min));
}

__device__ __forceinline__ float moe_step_q3_k(
    const u8* wb,
    u32 half_128,
    u32 sub8,
    u32 sub16,
    const float d8[4],
    const int y0[4],
    const int y1[4],
    float acc
) {
    u8 scales[16];
    moe_unpack_q3_k_scales(wb + 96, scales);
    const float d = moe_f16_le(wb + 108);
    const u64 hm64 = fwe_load_u64_align2(wb + sub8);
    const u32 hm0 = (u32)(hm64 & 0xffffffffull);
    const u32 hm1 = (u32)(hm64 >> 32u);
    const u64 qs64 = fwe_load_u64_align2(wb + 32u + 32u * half_128 + sub8);
    const u32 qs0 = (u32)(qs64 & 0xffffffffull);
    const u32 qs1 = (u32)(qs64 >> 32u);

    float sumf = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int sc = (int)scales[8u * half_128 + 2u * (u32)j + sub16] - 32;
        const u32 shift = 2u * (u32)j;
        const u32 hbit = 4u * half_128 + (u32)j;
        const u32 lo0 = (qs0 >> shift) & 0x03030303u;
        const u32 lo1 = (qs1 >> shift) & 0x03030303u;
        const u32 neg0 = ((~(hm0 >> hbit)) & 0x01010101u) * 0xfcu;
        const u32 neg1 = ((~(hm1 >> hbit)) & 0x01010101u) * 0xfcu;
        const int w0 = (int)(lo0 | neg0);
        const int w1 = (int)(lo1 | neg1);
        const int sumi = fwe_dp4a(w1, y1[j], fwe_dp4a(w0, y0[j], 0));
        sumf = fwe_fma_f32(d8[j], (float)(sumi * sc), sumf);
    }
    return fwe_fma_f32(d, sumf, acc);
}

__device__ __forceinline__ float moe_step_iq2_xs(
    const u8* wb,
    const u64* iq2_grid_sm,
    u32 t,
    float d8,
    const int yv[8],
    float acc
) {
    const float d = moe_f16_le(wb);
    const u64 codes64 = fwe_load_u64_align2(wb + 2u + 8u * t);
    const u8 sc_byte = wb[66u + t];
    const int ls0 = 2 * (int)(sc_byte & 0x0fu) + 1;
    const int ls1 = 2 * (int)(sc_byte >> 4) + 1;

    int sumi0 = 0;
    {
        const u16 c0 = (u16)(codes64 & 0xffffu);
        const u64 g0 = iq2_grid_sm[c0 & 511u];
        const u8 s0 = fwe_iq_signs_parity((u8)(c0 >> 9));
        sumi0 = fwe_dp4a(fwe_apply_signs4((u32)(g0 & 0xffffffffull), (u8)(s0 & 0x0fu)), yv[0], 0);
        sumi0 = fwe_dp4a(fwe_apply_signs4((u32)(g0 >> 32), (u8)(s0 >> 4)), yv[1], sumi0);
        const u16 c1 = (u16)((codes64 >> 16u) & 0xffffu);
        const u64 g1 = iq2_grid_sm[c1 & 511u];
        const u8 s1 = fwe_iq_signs_parity((u8)(c1 >> 9));
        sumi0 = fwe_dp4a(fwe_apply_signs4((u32)(g1 & 0xffffffffull), (u8)(s1 & 0x0fu)), yv[2], sumi0);
        sumi0 = fwe_dp4a(fwe_apply_signs4((u32)(g1 >> 32), (u8)(s1 >> 4)), yv[3], sumi0);
    }
    int sumi1 = 0;
    {
        const u16 c2 = (u16)((codes64 >> 32u) & 0xffffu);
        const u64 g2 = iq2_grid_sm[c2 & 511u];
        const u8 s2 = fwe_iq_signs_parity((u8)(c2 >> 9));
        sumi1 = fwe_dp4a(fwe_apply_signs4((u32)(g2 & 0xffffffffull), (u8)(s2 & 0x0fu)), yv[4], 0);
        sumi1 = fwe_dp4a(fwe_apply_signs4((u32)(g2 >> 32), (u8)(s2 >> 4)), yv[5], sumi1);
        const u16 c3 = (u16)((codes64 >> 48u) & 0xffffu);
        const u64 g3 = iq2_grid_sm[c3 & 511u];
        const u8 s3 = fwe_iq_signs_parity((u8)(c3 >> 9));
        sumi1 = fwe_dp4a(fwe_apply_signs4((u32)(g3 & 0xffffffffull), (u8)(s3 & 0x0fu)), yv[6], sumi1);
        sumi1 = fwe_dp4a(fwe_apply_signs4((u32)(g3 >> 32), (u8)(s3 >> 4)), yv[7], sumi1);
    }
    const int isum = ls0 * sumi0 + ls1 * sumi1;
    const float scale = fwe_ieee_mul_f32(fwe_ieee_mul_f32(d, d8), 0.125f);
    return fwe_fma_f32(scale, (float)isum, acc);
}

__device__ __forceinline__ float moe_step_iq3_xxs(
    const u8* wb,
    const u32* iq3_grid_sm,
    u32 t,
    float d8,
    const int yv[8],
    float acc
) {
    const float d = moe_f16_le(wb);
    const u64 qs64 = fwe_load_u64_align2(wb + 2u + 8u * t);
    const u32 aux32 = fwe_load_u32_align2(wb + 66u + 4u * t);
    const int ls = 2 * (int)(aux32 >> 28) + 1;

    int sumi = 0;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const u8 signs = fwe_iq_signs_parity((u8)((aux32 >> (7 * l)) & 127u));
        const u32 grid1 = iq3_grid_sm[(qs64 >> (16u * (u32)l)) & 0xffu];
        const u32 grid2 = iq3_grid_sm[(qs64 >> (16u * (u32)l + 8u)) & 0xffu];
        sumi = fwe_dp4a(fwe_apply_signs4(grid1, (u8)(signs & 0x0fu)), yv[2 * l], sumi);
        sumi = fwe_dp4a(fwe_apply_signs4(grid2, (u8)(signs >> 4)), yv[2 * l + 1], sumi);
    }
    const int isum = ls * sumi;
    const float scale = fwe_ieee_mul_f32(fwe_ieee_mul_f32(d, d8), 0.25f);
    return fwe_fma_f32(scale, (float)isum, acc);
}

__device__ __forceinline__ float moe_step_iq4_xs(
    const u8* wb,
    u32 t,
    float d8,
    const int y_lo[4],
    const int y_hi[4],
    float acc
) {
    const u32 hdr0 = moe_load_u32_align4(wb);
    const float d = fwe_f16_to_f32((u16)(hdr0 & 0xffffu));
    const u16 scales_h = (u16)(hdr0 >> 16);
    const u8* scales_l = wb + 4;
    const u8* qs_sub = wb + 8u + 16u * t;
    const int low = ((t % 2u) == 0u)
        ? (int)(scales_l[t / 2u] & 0x0fu)
        : (int)(scales_l[t / 2u] >> 4);
    const int high = (int)((scales_h >> (2u * t)) & 0x03u);
    const int sub_scale = (int)((u32)(low | (high << 4))) - 32;

    int sumi = 0;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int w_lo;
        int w_hi;
        fwe_unpack_iq4nl_x8(moe_load_u32_align4(qs_sub + 4u * (u32)g), &w_lo, &w_hi);
        sumi = fwe_dp4a(w_hi, y_hi[g], fwe_dp4a(w_lo, y_lo[g], sumi));
    }
    const int isum = sub_scale * sumi;
    const float scale = fwe_ieee_mul_f32(d, d8);
    return fwe_fma_f32(scale, (float)isum, acc);
}

// ---------- Existing Multi-Column `moe_dot_*_k<K>` (upgraded loads + LDS IQ grids) ----------

template <int K>
__device__ __forceinline__ void moe_dot_q8_0_k(
    const u8* __restrict__ row_ptr,
    const u8* __restrict__ y_base,
    u64 y_col_stride,
    u32 nb,
    u32 lane,
    float (&acc)[K]
) {
    const u32 kbx0 = lane / 4u;
    const u32 elem_off = 8u * (lane % 4u);
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 8u) {
        const u8* wb = row_ptr + (u64)kbx * 34ull;
        const float dw = moe_f16_le(wb);
        const u64 w64 = fwe_load_u64_align2(wb + 2u + elem_off);
        const int w0 = (int)(u32)(w64 & 0xffffffffull);
        const int w1 = (int)(u32)(w64 >> 32u);
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* yb = y_base + (u64)c * y_col_stride + (u64)kbx * 36ull;
            const int y0 = moe_load_i32_align4(yb + 4u + elem_off);
            const int y1 = moe_load_i32_align4(yb + 4u + elem_off + 4u);
            const int sumi = fwe_dp4a(w1, y1, fwe_dp4a(w0, y0, 0));
            const float scale = fwe_ieee_mul_f32(dw, moe_f16_le(yb));
            acc[c] = fwe_fma_f32(scale, (float)sumi, acc[c]);
        }
    }
}

template <int K, u32 BLOCK_BYTES, u32 QS_OFF, bool HAS_HIGH>
__device__ __forceinline__ void moe_dot_q45_k_k(
    const u8* __restrict__ row_ptr,
    const u8* __restrict__ y_base,
    u64 y_col_stride,
    u32 nb,
    u32 lane,
    float (&acc)[K]
) {
    const u32 kbx0 = lane / 16u;
    const u32 t = lane % 16u;
    const u32 q_group = t / 4u;
    const u32 sub = 4u * (t % 4u);
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 2u) {
        const u8* wb = row_ptr + (u64)kbx * BLOCK_BYTES;
        const u32 dm_bits = moe_load_u32_align4(wb);
        const float d = fwe_f16_to_f32((u16)(dm_bits & 0xffffu));
        const float dmin = fwe_f16_to_f32((u16)(dm_bits >> 16));
        const u8* scales = wb + 4;
        const u8* qs_group = wb + QS_OFF + 32u * q_group;
        const u32 q4_h0 = moe_load_u32_align4(qs_group + sub);
        const u32 q4_h1 = moe_load_u32_align4(qs_group + 16u + sub);
        const u32 qh_h0 = HAS_HIGH ? moe_load_u32_align4(wb + 16u + sub) : 0u;
        const u32 qh_h1 = HAS_HIGH ? moe_load_u32_align4(wb + 32u + sub) : 0u;

        int sc[2];
        int mv[2];
        moe_unpack_q45_k_scale_pair(q_group, scales, sc, mv);
        int w0[2];
        int w1[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const u32 s = 2u * q_group + (u32)i;
            const u32 shift = 4u * (u32)i;
            u32 v0 = (q4_h0 >> shift) & 0x0f0f0f0fu;
            u32 v1 = (q4_h1 >> shift) & 0x0f0f0f0fu;
            if constexpr (HAS_HIGH) {
                v0 |= ((qh_h0 >> s) & 0x01010101u) << 4;
                v1 |= ((qh_h1 >> s) & 0x01010101u) << 4;
            }
            w0[i] = (int)v0;
            w1[i] = (int)v1;
        }

        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* y_row = y_base + (u64)c * y_col_stride;
            float sumf_d = 0.0f;
            float sumf_m = 0.0f;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const u32 s = 2u * q_group + (u32)i;
                const u8* yb = y_row + (u64)(8u * kbx + s) * 36ull;
                const float d8 = moe_f16_le(yb);
                const int y0 = moe_load_i32_align4(yb + 4u + sub);
                const int y1 = moe_load_i32_align4(yb + 20u + sub);
                const int dot1 = fwe_dp4a(w1[i], y1, fwe_dp4a(w0[i], y0, 0));
                const int dot2 = fwe_dp4a(0x01010101, y1, fwe_dp4a(0x01010101, y0, 0));
                sumf_d = fwe_fma_f32(d8, (float)(dot1 * sc[i]), sumf_d);
                sumf_m = fwe_fma_f32(d8, (float)(dot2 * mv[i]), sumf_m);
            }
            const float term_min = fwe_ieee_mul_f32(dmin, sumf_m);
            acc[c] = fwe_ieee_add_f32(acc[c], fwe_fma_f32(d, sumf_d, -term_min));
        }
    }
}

template <int K>
__device__ __forceinline__ void moe_dot_q4_k_k(
    const u8* __restrict__ row_ptr,
    const u8* __restrict__ y_base,
    u64 y_col_stride,
    u32 nb,
    u32 lane,
    float (&acc)[K]
) {
    moe_dot_q45_k_k<K, 144u, 16u, false>(row_ptr, y_base, y_col_stride, nb, lane, acc);
}

template <int K>
__device__ __forceinline__ void moe_dot_q5_k_k(
    const u8* __restrict__ row_ptr,
    const u8* __restrict__ y_base,
    u64 y_col_stride,
    u32 nb,
    u32 lane,
    float (&acc)[K]
) {
    moe_dot_q45_k_k<K, 176u, 48u, true>(row_ptr, y_base, y_col_stride, nb, lane, acc);
}

template <int K>
__device__ __forceinline__ void moe_dot_q6_k_k(
    const u8* __restrict__ row_ptr,
    const u8* __restrict__ y_base,
    u64 y_col_stride,
    u32 nb,
    u32 lane,
    float (&acc)[K]
) {
    const u32 kbx0 = lane / 16u;
    const u32 t = lane % 16u;
    const u32 half_128 = t / 8u;
    const u32 q_pair = (t % 8u) / 4u;
    const u32 sub8 = 8u * (t % 4u);
    const u32 bq8_offset = 4u * half_128 + q_pair;
    const u32 scale_offset = 8u * half_128 + 2u * q_pair + (sub8 / 16u);
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 2u) {
        const u8* wb = row_ptr + (u64)kbx * 210ull;
        const u8* ql = wb + 64u * half_128 + 32u * q_pair + sub8;
        const u8* qh = wb + 128u + 32u * half_128 + sub8;
        const u8* scales = wb + 192;
        const float d = moe_f16_le(wb + 208);

        const u64 ql64 = fwe_load_u64_align2(ql);
        const u32 ql0 = (u32)(ql64 & 0xffffffffull);
        const u32 ql1 = (u32)(ql64 >> 32u);
        const u64 qh64 = fwe_load_u64_align2(qh);
        const u32 qh0 = (u32)(qh64 & 0xffffffffull);
        const u32 qh1 = (u32)(qh64 >> 32u);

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
            const u8* y_row = y_base + (u64)c * y_col_stride;
            float sumf = 0.0f;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const u8* yb = y_row + (u64)(8u * kbx + bq8_offset + 2u * (u32)i) * 36ull;
                const float d8 = moe_f16_le(yb);
                const int y0 = moe_load_i32_align4(yb + 4u + sub8);
                const int y1 = moe_load_i32_align4(yb + 4u + sub8 + 4u);
                const int sumi = fwe_dp4a(w1[i], y1, fwe_dp4a(w0[i], y0, 0));
                sumf = fwe_fma_f32(d8, (float)(sumi * sc[i]), sumf);
            }
            acc[c] = fwe_fma_f32(d, sumf, acc[c]);
        }
    }
}

template <int K>
__device__ __forceinline__ void moe_dot_q2_k_k(
    const u8* __restrict__ row_ptr,
    const u8* __restrict__ y_base,
    u64 y_col_stride,
    u32 nb,
    u32 lane,
    float (&acc)[K]
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    const u32 half_128 = t / 4u;
    const u32 sub8 = 8u * (t % 4u);
    const u32 sub16 = (t % 4u) / 2u;
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        const u8* wb = row_ptr + (u64)kbx * 84ull;
        const u8* scales = wb;
        const u8* qs_half = wb + 16u + 32u * half_128;
        const u32 q_lo = moe_load_u32_align4(qs_half + sub8);
        const u32 q_hi = moe_load_u32_align4(qs_half + sub8 + 4u);
        const u32 dm_bits = moe_load_u32_align4(wb + 80u);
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
            const u8* y_row = y_base + (u64)c * y_col_stride;
            float sumf_d = 0.0f;
            float sumf_m = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const u8* yb = y_row + (u64)(8u * kbx + 4u * half_128 + (u32)j) * 36ull;
                const float d8 = moe_f16_le(yb);
                const int y0 = moe_load_i32_align4(yb + 4u + sub8);
                const int y1 = moe_load_i32_align4(yb + 4u + sub8 + 4u);
                const int sumi_d = fwe_dp4a(w1[j], y1, fwe_dp4a(w0[j], y0, 0));
                const int sumi_m = fwe_dp4a(0x01010101, y1, fwe_dp4a(0x01010101, y0, 0));
                sumf_d = fwe_fma_f32(d8, (float)(sumi_d * sc[j]), sumf_d);
                sumf_m = fwe_fma_f32(d8, (float)(sumi_m * mv[j]), sumf_m);
            }
            const float term_min = fwe_ieee_mul_f32(dmin, sumf_m);
            acc[c] = fwe_ieee_add_f32(acc[c], fwe_fma_f32(d, sumf_d, -term_min));
        }
    }
}

template <int K>
__device__ __forceinline__ void moe_dot_q3_k_k(
    const u8* __restrict__ row_ptr,
    const u8* __restrict__ y_base,
    u64 y_col_stride,
    u32 nb,
    u32 lane,
    float (&acc)[K]
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    const u32 half_128 = t / 4u;
    const u32 sub8 = 8u * (t % 4u);
    const u32 sub16 = (t % 4u) / 2u;
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        const u8* wb = row_ptr + (u64)kbx * 110ull;
        u8 scales[16];
        moe_unpack_q3_k_scales(wb + 96, scales);
        const float d = moe_f16_le(wb + 108);

        const u64 hm64 = fwe_load_u64_align2(wb + sub8);
        const u32 hm0 = (u32)(hm64 & 0xffffffffull);
        const u32 hm1 = (u32)(hm64 >> 32u);
        const u64 qs64 = fwe_load_u64_align2(wb + 32u + 32u * half_128 + sub8);
        const u32 qs0 = (u32)(qs64 & 0xffffffffull);
        const u32 qs1 = (u32)(qs64 >> 32u);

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
            const u8* y_row = y_base + (u64)c * y_col_stride;
            float sumf = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const u8* yb = y_row + (u64)(8u * kbx + 4u * half_128 + (u32)j) * 36ull;
                const float d8 = moe_f16_le(yb);
                const int y0 = moe_load_i32_align4(yb + 4u + sub8);
                const int y1 = moe_load_i32_align4(yb + 4u + sub8 + 4u);
                const int sumi = fwe_dp4a(w1[j], y1, fwe_dp4a(w0[j], y0, 0));
                sumf = fwe_fma_f32(d8, (float)(sumi * sc[j]), sumf);
            }
            acc[c] = fwe_fma_f32(d, sumf, acc[c]);
        }
    }
}

template <int K>
__device__ __forceinline__ void moe_dot_iq2_xs_k(
    const u8* __restrict__ row_ptr,
    const u64* iq2_grid_sm,
    const u8* __restrict__ y_base,
    u64 y_col_stride,
    u32 nb,
    u32 lane,
    float (&acc)[K]
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        const u8* wb = row_ptr + (u64)kbx * 74ull;
        const float d = moe_f16_le(wb);
        const u64 codes64 = fwe_load_u64_align2(wb + 2u + 8u * t);
        const u8 sc_byte = wb[66u + t];
        const int ls0 = 2 * (int)(sc_byte & 0x0fu) + 1;
        const int ls1 = 2 * (int)(sc_byte >> 4) + 1;

        int w0[4];
        int w1[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const u16 code = (u16)((codes64 >> (16u * (u32)l)) & 0xffffu);
            const u64 grid = iq2_grid_sm[code & 511u];
            const u8 signs = fwe_iq_signs_parity((u8)(code >> 9));
            w0[l] = fwe_apply_signs4((u32)(grid & 0xffffffffull), (u8)(signs & 0x0fu));
            w1[l] = fwe_apply_signs4((u32)(grid >> 32), (u8)(signs >> 4));
        }

        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* yb = y_base + (u64)c * y_col_stride + (u64)(8u * kbx + t) * 36ull;
            const float d8 = moe_f16_le(yb);
            int sumi0 = fwe_dp4a(w0[0], moe_load_i32_align4(yb + 4u), 0);
            sumi0 = fwe_dp4a(w1[0], moe_load_i32_align4(yb + 8u), sumi0);
            sumi0 = fwe_dp4a(w0[1], moe_load_i32_align4(yb + 12u), sumi0);
            sumi0 = fwe_dp4a(w1[1], moe_load_i32_align4(yb + 16u), sumi0);
            int sumi1 = fwe_dp4a(w0[2], moe_load_i32_align4(yb + 20u), 0);
            sumi1 = fwe_dp4a(w1[2], moe_load_i32_align4(yb + 24u), sumi1);
            sumi1 = fwe_dp4a(w0[3], moe_load_i32_align4(yb + 28u), sumi1);
            sumi1 = fwe_dp4a(w1[3], moe_load_i32_align4(yb + 32u), sumi1);
            const int isum = ls0 * sumi0 + ls1 * sumi1;
            const float scale = fwe_ieee_mul_f32(fwe_ieee_mul_f32(d, d8), 0.125f);
            acc[c] = fwe_fma_f32(scale, (float)isum, acc[c]);
        }
    }
}

template <int K>
__device__ __forceinline__ void moe_dot_iq3_xxs_k(
    const u8* __restrict__ row_ptr,
    const u32* iq3_grid_sm,
    const u8* __restrict__ y_base,
    u64 y_col_stride,
    u32 nb,
    u32 lane,
    float (&acc)[K]
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        const u8* wb = row_ptr + (u64)kbx * 98ull;
        const float d = moe_f16_le(wb);
        const u64 qs64 = fwe_load_u64_align2(wb + 2u + 8u * t);
        const u32 aux32 = fwe_load_u32_align2(wb + 66u + 4u * t);
        const int ls = 2 * (int)(aux32 >> 28) + 1;

        int w0[4];
        int w1[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const u8 signs = fwe_iq_signs_parity((u8)((aux32 >> (7 * l)) & 127u));
            const u32 grid1 = iq3_grid_sm[(qs64 >> (16u * (u32)l)) & 0xffu];
            const u32 grid2 = iq3_grid_sm[(qs64 >> (16u * (u32)l + 8u)) & 0xffu];
            w0[l] = fwe_apply_signs4(grid1, (u8)(signs & 0x0fu));
            w1[l] = fwe_apply_signs4(grid2, (u8)(signs >> 4));
        }

        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* yb = y_base + (u64)c * y_col_stride + (u64)(8u * kbx + t) * 36ull;
            const float d8 = moe_f16_le(yb);
            int sumi = 0;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int y0 = moe_load_i32_align4(yb + 4u + 8u * (u32)l);
                const int y1 = moe_load_i32_align4(yb + 8u + 8u * (u32)l);
                sumi = fwe_dp4a(w1[l], y1, fwe_dp4a(w0[l], y0, sumi));
            }
            const int isum = ls * sumi;
            const float scale = fwe_ieee_mul_f32(fwe_ieee_mul_f32(d, d8), 0.25f);
            acc[c] = fwe_fma_f32(scale, (float)isum, acc[c]);
        }
    }
}

template <int K>
__device__ __forceinline__ void moe_dot_iq4_xs_k(
    const u8* __restrict__ row_ptr,
    const u8* __restrict__ y_base,
    u64 y_col_stride,
    u32 nb,
    u32 lane,
    float (&acc)[K]
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    #pragma unroll
    for (int c = 0; c < K; ++c) acc[c] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        const u8* wb = row_ptr + (u64)kbx * 136ull;
        const u32 hdr0 = moe_load_u32_align4(wb);
        const float d = fwe_f16_to_f32((u16)(hdr0 & 0xffffu));
        const u16 scales_h = (u16)(hdr0 >> 16);
        const u8* scales_l = wb + 4;
        const u8* qs_sub = wb + 8u + 16u * t;
        const int low = ((t % 2u) == 0u)
            ? (int)(scales_l[t / 2u] & 0x0fu)
            : (int)(scales_l[t / 2u] >> 4);
        const int high = (int)((scales_h >> (2u * t)) & 0x03u);
        const int sub_scale = (int)((u32)(low | (high << 4))) - 32;

        int w_lo[4];
        int w_hi[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            fwe_unpack_iq4nl_x8(moe_load_u32_align4(qs_sub + 4u * (u32)g), &w_lo[g], &w_hi[g]);
        }

        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* yb = y_base + (u64)c * y_col_stride + (u64)(8u * kbx + t) * 36ull;
            const float d8 = moe_f16_le(yb);
            int sumi = 0;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int y_lo = moe_load_i32_align4(yb + 4u + 4u * (u32)g);
                const int y_hi = moe_load_i32_align4(yb + 20u + 4u * (u32)g);
                sumi = fwe_dp4a(w_hi[g], y_hi, fwe_dp4a(w_lo[g], y_lo, sumi));
            }
            const int isum = sub_scale * sumi;
            const float scale = fwe_ieee_mul_f32(d, d8);
            acc[c] = fwe_fma_f32(scale, (float)isum, acc[c]);
        }
    }
}

// ---------- Multi-Row `K = 1` Helpers (hoisted `y_q8_1`, shared by down_accum & head_k1) ----------

template <u32 N_ROWS>
__device__ __forceinline__ void moe_dot_q8_0_k1_rows(
    const u8* __restrict__ w_base,
    u64 row_bytes,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    u32 valid_rows,
    float (&acc)[N_ROWS]
) {
    const u32 kbx0 = lane / 4u;
    const u32 elem_off = 8u * (lane % 4u);
    #pragma unroll
    for (u32 r = 0u; r < N_ROWS; ++r) acc[r] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 8u) {
        const u8* yb = y_row + (u64)kbx * 36ull;
        const float d8 = moe_f16_le(yb);
        const int y0 = moe_load_i32_align4(yb + 4u + elem_off);
        const int y1 = moe_load_i32_align4(yb + 8u + elem_off);
        #pragma unroll
        for (u32 r = 0u; r < N_ROWS; ++r) {
            if (r < valid_rows) {
                acc[r] = moe_step_q8_0(
                    w_base + (u64)r * row_bytes + (u64)kbx * 34ull, d8, y0, y1, elem_off, acc[r]
                );
            }
        }
    }
}

template <u32 N_ROWS, u32 BLOCK_BYTES, u32 QS_OFF, bool HAS_HIGH>
__device__ __forceinline__ void moe_dot_q45_k_k1_rows(
    const u8* __restrict__ w_base,
    u64 row_bytes,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    u32 valid_rows,
    float (&acc)[N_ROWS]
) {
    const u32 kbx0 = lane / 16u;
    const u32 t = lane % 16u;
    const u32 q_group = t / 4u;
    const u32 sub = 4u * (t % 4u);
    #pragma unroll
    for (u32 r = 0u; r < N_ROWS; ++r) acc[r] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 2u) {
        float d8[2];
        int y0[2];
        int y1[2];
        int dot2[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const u32 s = 2u * q_group + (u32)i;
            const u8* yb = y_row + (u64)(8u * kbx + s) * 36ull;
            d8[i] = moe_f16_le(yb);
            y0[i] = moe_load_i32_align4(yb + 4u + sub);
            y1[i] = moe_load_i32_align4(yb + 20u + sub);
            dot2[i] = fwe_dp4a(0x01010101, y1[i], fwe_dp4a(0x01010101, y0[i], 0));
        }
        #pragma unroll
        for (u32 r = 0u; r < N_ROWS; ++r) {
            if (r < valid_rows) {
                acc[r] = moe_step_q45_k<QS_OFF, HAS_HIGH>(
                    w_base + (u64)r * row_bytes + (u64)kbx * (u64)BLOCK_BYTES,
                    q_group, sub, d8, y0, y1, dot2, acc[r]
                );
            }
        }
    }
}

template <u32 N_ROWS>
__device__ __forceinline__ void moe_dot_q4_k_k1_rows(
    const u8* __restrict__ w_base,
    u64 row_bytes,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    u32 valid_rows,
    float (&acc)[N_ROWS]
) {
    moe_dot_q45_k_k1_rows<N_ROWS, 144u, 16u, false>(
        w_base, row_bytes, y_row, nb, lane, valid_rows, acc
    );
}

template <u32 N_ROWS>
__device__ __forceinline__ void moe_dot_q5_k_k1_rows(
    const u8* __restrict__ w_base,
    u64 row_bytes,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    u32 valid_rows,
    float (&acc)[N_ROWS]
) {
    moe_dot_q45_k_k1_rows<N_ROWS, 176u, 48u, true>(
        w_base, row_bytes, y_row, nb, lane, valid_rows, acc
    );
}

template <u32 N_ROWS>
__device__ __forceinline__ void moe_dot_q6_k_k1_rows(
    const u8* __restrict__ w_base,
    u64 row_bytes,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    u32 valid_rows,
    float (&acc)[N_ROWS]
) {
    const u32 kbx0 = lane / 16u;
    const u32 t = lane % 16u;
    const u32 half_128 = t / 8u;
    const u32 q_pair = (t % 8u) / 4u;
    const u32 sub8 = 8u * (t % 4u);
    const u32 bq8_offset = 4u * half_128 + q_pair;
    const u32 scale_offset = 8u * half_128 + 2u * q_pair + (sub8 / 16u);
    #pragma unroll
    for (u32 r = 0u; r < N_ROWS; ++r) acc[r] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 2u) {
        float d8[2];
        int y0[2];
        int y1[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const u8* yb = y_row + (u64)(8u * kbx + bq8_offset + 2u * (u32)i) * 36ull;
            d8[i] = moe_f16_le(yb);
            y0[i] = moe_load_i32_align4(yb + 4u + sub8);
            y1[i] = moe_load_i32_align4(yb + 8u + sub8);
        }
        #pragma unroll
        for (u32 r = 0u; r < N_ROWS; ++r) {
            if (r < valid_rows) {
                acc[r] = moe_step_q6_k(
                    w_base + (u64)r * row_bytes + (u64)kbx * 210ull,
                    half_128, q_pair, sub8, scale_offset, d8, y0, y1, acc[r]
                );
            }
        }
    }
}

template <u32 N_ROWS>
__device__ __forceinline__ void moe_dot_q2_k_k1_rows(
    const u8* __restrict__ w_base,
    u64 row_bytes,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    u32 valid_rows,
    float (&acc)[N_ROWS]
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    const u32 half_128 = t / 4u;
    const u32 sub8 = 8u * (t % 4u);
    const u32 sub16 = (t % 4u) / 2u;
    #pragma unroll
    for (u32 r = 0u; r < N_ROWS; ++r) acc[r] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        float d8[4];
        int y0[4];
        int y1[4];
        int sumi_m[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u8* yb = y_row + (u64)(8u * kbx + 4u * half_128 + (u32)j) * 36ull;
            d8[j] = moe_f16_le(yb);
            y0[j] = moe_load_i32_align4(yb + 4u + sub8);
            y1[j] = moe_load_i32_align4(yb + 8u + sub8);
            sumi_m[j] = fwe_dp4a(0x01010101, y1[j], fwe_dp4a(0x01010101, y0[j], 0));
        }
        #pragma unroll
        for (u32 r = 0u; r < N_ROWS; ++r) {
            if (r < valid_rows) {
                acc[r] = moe_step_q2_k(
                    w_base + (u64)r * row_bytes + (u64)kbx * 84ull,
                    half_128, sub8, sub16, d8, y0, y1, sumi_m, acc[r]
                );
            }
        }
    }
}

template <u32 N_ROWS>
__device__ __forceinline__ void moe_dot_q3_k_k1_rows(
    const u8* __restrict__ w_base,
    u64 row_bytes,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    u32 valid_rows,
    float (&acc)[N_ROWS]
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    const u32 half_128 = t / 4u;
    const u32 sub8 = 8u * (t % 4u);
    const u32 sub16 = (t % 4u) / 2u;
    #pragma unroll
    for (u32 r = 0u; r < N_ROWS; ++r) acc[r] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        float d8[4];
        int y0[4];
        int y1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u8* yb = y_row + (u64)(8u * kbx + 4u * half_128 + (u32)j) * 36ull;
            d8[j] = moe_f16_le(yb);
            y0[j] = moe_load_i32_align4(yb + 4u + sub8);
            y1[j] = moe_load_i32_align4(yb + 8u + sub8);
        }
        #pragma unroll
        for (u32 r = 0u; r < N_ROWS; ++r) {
            if (r < valid_rows) {
                acc[r] = moe_step_q3_k(
                    w_base + (u64)r * row_bytes + (u64)kbx * 110ull,
                    half_128, sub8, sub16, d8, y0, y1, acc[r]
                );
            }
        }
    }
}

template <u32 N_ROWS>
__device__ __forceinline__ void moe_dot_iq2_xs_k1_rows(
    const u8* __restrict__ w_base,
    u64 row_bytes,
    const u64* iq2_grid_sm,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    u32 valid_rows,
    float (&acc)[N_ROWS]
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    #pragma unroll
    for (u32 r = 0u; r < N_ROWS; ++r) acc[r] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        const u8* yb = y_row + (u64)(8u * kbx + t) * 36ull;
        const float d8 = moe_f16_le(yb);
        int yv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) yv[i] = moe_load_i32_align4(yb + 4u + 4u * (u32)i);
        #pragma unroll
        for (u32 r = 0u; r < N_ROWS; ++r) {
            if (r < valid_rows) {
                acc[r] = moe_step_iq2_xs(
                    w_base + (u64)r * row_bytes + (u64)kbx * 74ull, iq2_grid_sm, t, d8, yv, acc[r]
                );
            }
        }
    }
}

template <u32 N_ROWS>
__device__ __forceinline__ void moe_dot_iq3_xxs_k1_rows(
    const u8* __restrict__ w_base,
    u64 row_bytes,
    const u32* iq3_grid_sm,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    u32 valid_rows,
    float (&acc)[N_ROWS]
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    #pragma unroll
    for (u32 r = 0u; r < N_ROWS; ++r) acc[r] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        const u8* yb = y_row + (u64)(8u * kbx + t) * 36ull;
        const float d8 = moe_f16_le(yb);
        int yv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) yv[i] = moe_load_i32_align4(yb + 4u + 4u * (u32)i);
        #pragma unroll
        for (u32 r = 0u; r < N_ROWS; ++r) {
            if (r < valid_rows) {
                acc[r] = moe_step_iq3_xxs(
                    w_base + (u64)r * row_bytes + (u64)kbx * 98ull, iq3_grid_sm, t, d8, yv, acc[r]
                );
            }
        }
    }
}

template <u32 N_ROWS>
__device__ __forceinline__ void moe_dot_iq4_xs_k1_rows(
    const u8* __restrict__ w_base,
    u64 row_bytes,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    u32 valid_rows,
    float (&acc)[N_ROWS]
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    #pragma unroll
    for (u32 r = 0u; r < N_ROWS; ++r) acc[r] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        const u8* yb = y_row + (u64)(8u * kbx + t) * 36ull;
        const float d8 = moe_f16_le(yb);
        int y_lo[4];
        int y_hi[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            y_lo[g] = moe_load_i32_align4(yb + 4u + 4u * (u32)g);
            y_hi[g] = moe_load_i32_align4(yb + 20u + 4u * (u32)g);
        }
        #pragma unroll
        for (u32 r = 0u; r < N_ROWS; ++r) {
            if (r < valid_rows) {
                acc[r] = moe_step_iq4_xs(
                    w_base + (u64)r * row_bytes + (u64)kbx * 136ull, t, d8, y_lo, y_hi, acc[r]
                );
            }
        }
    }
}

// ---------- Single-Pass Fused Gate+Up 2-Row Helpers (shared `y_q8_1` load for 4 rows) ----------

__device__ __forceinline__ void moe_dot_q8_0_gate_up_rows2(
    const u8* __restrict__ gw_base,
    const u8* __restrict__ uw_base,
    u64 row_bytes,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    float (&acc_g)[2],
    float (&acc_u)[2]
) {
    const u32 kbx0 = lane / 4u;
    const u32 elem_off = 8u * (lane % 4u);
    acc_g[0] = 0.0f; acc_g[1] = 0.0f;
    acc_u[0] = 0.0f; acc_u[1] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 8u) {
        const u8* yb = y_row + (u64)kbx * 36ull;
        const float d8 = moe_f16_le(yb);
        const int y0 = moe_load_i32_align4(yb + 4u + elem_off);
        const int y1 = moe_load_i32_align4(yb + 8u + elem_off);

        const u64 blk_off = (u64)kbx * 34ull;
        const u8* wb[4] = {
            gw_base + blk_off,
            gw_base + row_bytes + blk_off,
            uw_base + blk_off,
            uw_base + row_bytes + blk_off
        };
        u16 dw_bits[4];
        u64 w64[4];
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            dw_bits[k] = fwe_load_u16_align2(wb[k]);
            w64[k] = fwe_load_u64_align2(wb[k] + 2u + elem_off);
        }

        float* dst[4] = { &acc_g[0], &acc_g[1], &acc_u[0], &acc_u[1] };
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            const float dw = fwe_f16_to_f32(dw_bits[k]);
            const int w0 = (int)(u32)(w64[k] & 0xffffffffull);
            const int w1 = (int)(u32)(w64[k] >> 32u);
            const int sumi = fwe_dp4a(w1, y1, fwe_dp4a(w0, y0, 0));
            const float scale = fwe_ieee_mul_f32(dw, d8);
            *dst[k] = fwe_fma_f32(scale, (float)sumi, *dst[k]);
        }
    }
}

template <u32 BLOCK_BYTES, u32 QS_OFF, bool HAS_HIGH>
__device__ __forceinline__ void moe_dot_q45_k_gate_up_rows2(
    const u8* __restrict__ gw_base,
    const u8* __restrict__ uw_base,
    u64 row_bytes,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    float (&acc_g)[2],
    float (&acc_u)[2]
) {
    const u32 kbx0 = lane / 16u;
    const u32 t = lane % 16u;
    const u32 q_group = t / 4u;
    const u32 sub = 4u * (t % 4u);
    acc_g[0] = 0.0f; acc_g[1] = 0.0f;
    acc_u[0] = 0.0f; acc_u[1] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 2u) {
        float d8[2];
        int y0[2];
        int y1[2];
        int dot2[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const u32 s = 2u * q_group + (u32)i;
            const u8* yb = y_row + (u64)(8u * kbx + s) * 36ull;
            d8[i] = moe_f16_le(yb);
            y0[i] = moe_load_i32_align4(yb + 4u + sub);
            y1[i] = moe_load_i32_align4(yb + 20u + sub);
            dot2[i] = fwe_dp4a(0x01010101, y1[i], fwe_dp4a(0x01010101, y0[i], 0));
        }

        const u64 blk_off = (u64)kbx * (u64)BLOCK_BYTES;
        const u8* wb[4] = {
            gw_base + blk_off,
            gw_base + row_bytes + blk_off,
            uw_base + blk_off,
            uw_base + row_bytes + blk_off
        };
        u32 dm_bits[4];
        u32 sc_w0[4];
        u32 sc_w1[4];
        u32 sc_w2[4];
        u32 q4_h0[4];
        u32 q4_h1[4];
        u32 qh_h0[4];
        u32 qh_h1[4];
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            const u8* qs_group = wb[k] + QS_OFF + 32u * q_group;
            dm_bits[k] = moe_load_u32_align4(wb[k]);
            sc_w0[k] = moe_load_u32_align4(wb[k] + 4u);
            sc_w1[k] = moe_load_u32_align4(wb[k] + 8u);
            sc_w2[k] = (q_group >= 2u) ? moe_load_u32_align4(wb[k] + 12u) : 0u;
            q4_h0[k] = moe_load_u32_align4(qs_group + sub);
            q4_h1[k] = moe_load_u32_align4(qs_group + 16u + sub);
            qh_h0[k] = HAS_HIGH ? moe_load_u32_align4(wb[k] + 16u + sub) : 0u;
            qh_h1[k] = HAS_HIGH ? moe_load_u32_align4(wb[k] + 32u + sub) : 0u;
        }

        float* dst[4] = { &acc_g[0], &acc_g[1], &acc_u[0], &acc_u[1] };
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            const float d = fwe_f16_to_f32((u16)(dm_bits[k] & 0xffffu));
            const float dmin = fwe_f16_to_f32((u16)(dm_bits[k] >> 16));
            int sc[2];
            int mv[2];
            moe_unpack_q45_k_scale_pair_words(q_group, sc_w0[k], sc_w1[k], sc_w2[k], sc, mv);
            float sumf_d = 0.0f;
            float sumf_m = 0.0f;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const u32 s = 2u * q_group + (u32)i;
                const u32 shift = 4u * (u32)i;
                u32 v0 = (q4_h0[k] >> shift) & 0x0f0f0f0fu;
                u32 v1 = (q4_h1[k] >> shift) & 0x0f0f0f0fu;
                if constexpr (HAS_HIGH) {
                    v0 |= ((qh_h0[k] >> s) & 0x01010101u) << 4;
                    v1 |= ((qh_h1[k] >> s) & 0x01010101u) << 4;
                }
                const int dot1 = fwe_dp4a((int)v1, y1[i], fwe_dp4a((int)v0, y0[i], 0));
                sumf_d = fwe_fma_f32(d8[i], (float)(dot1 * sc[i]), sumf_d);
                sumf_m = fwe_fma_f32(d8[i], (float)(dot2[i] * mv[i]), sumf_m);
            }
            const float term_min = fwe_ieee_mul_f32(dmin, sumf_m);
            *dst[k] = fwe_ieee_add_f32(*dst[k], fwe_fma_f32(d, sumf_d, -term_min));
        }
    }
}

__device__ __forceinline__ void moe_dot_q4_k_gate_up_rows2(
    const u8* __restrict__ gw_base,
    const u8* __restrict__ uw_base,
    u64 row_bytes,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    float (&acc_g)[2],
    float (&acc_u)[2]
) {
    moe_dot_q45_k_gate_up_rows2<144u, 16u, false>(
        gw_base, uw_base, row_bytes, y_row, nb, lane, acc_g, acc_u
    );
}

__device__ __forceinline__ void moe_dot_q5_k_gate_up_rows2(
    const u8* __restrict__ gw_base,
    const u8* __restrict__ uw_base,
    u64 row_bytes,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    float (&acc_g)[2],
    float (&acc_u)[2]
) {
    moe_dot_q45_k_gate_up_rows2<176u, 48u, true>(
        gw_base, uw_base, row_bytes, y_row, nb, lane, acc_g, acc_u
    );
}

__device__ __forceinline__ void moe_dot_q6_k_gate_up_rows2(
    const u8* __restrict__ gw_base,
    const u8* __restrict__ uw_base,
    u64 row_bytes,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    float (&acc_g)[2],
    float (&acc_u)[2]
) {
    const u32 kbx0 = lane / 16u;
    const u32 t = lane % 16u;
    const u32 half_128 = t / 8u;
    const u32 q_pair = (t % 8u) / 4u;
    const u32 sub8 = 8u * (t % 4u);
    const u32 bq8_offset = 4u * half_128 + q_pair;
    const u32 scale_offset = 8u * half_128 + 2u * q_pair + (sub8 / 16u);
    acc_g[0] = 0.0f; acc_g[1] = 0.0f;
    acc_u[0] = 0.0f; acc_u[1] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 2u) {
        float d8[2];
        int y0[2];
        int y1[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const u8* yb = y_row + (u64)(8u * kbx + bq8_offset + 2u * (u32)i) * 36ull;
            d8[i] = moe_f16_le(yb);
            y0[i] = moe_load_i32_align4(yb + 4u + sub8);
            y1[i] = moe_load_i32_align4(yb + 8u + sub8);
        }

        const u64 blk_off = (u64)kbx * 210ull;
        const u8* wb[4] = {
            gw_base + blk_off,
            gw_base + row_bytes + blk_off,
            uw_base + blk_off,
            uw_base + row_bytes + blk_off
        };
        u16 d_bits[4];
        u64 ql64[4];
        u64 qh64[4];
        i8 sc0[4];
        i8 sc1[4];
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            d_bits[k] = fwe_load_u16_align2(wb[k] + 208u);
            ql64[k] = fwe_load_u64_align2(wb[k] + 64u * half_128 + 32u * q_pair + sub8);
            qh64[k] = fwe_load_u64_align2(wb[k] + 128u + 32u * half_128 + sub8);
            sc0[k] = (i8)wb[k][192u + scale_offset];
            sc1[k] = (i8)wb[k][192u + scale_offset + 4u];
        }

        float* dst[4] = { &acc_g[0], &acc_g[1], &acc_u[0], &acc_u[1] };
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            const float d = fwe_f16_to_f32(d_bits[k]);
            const u32 ql0 = (u32)(ql64[k] & 0xffffffffull);
            const u32 ql1 = (u32)(ql64[k] >> 32u);
            const u32 qh0 = (u32)(qh64[k] & 0xffffffffull);
            const u32 qh1 = (u32)(qh64[k] >> 32u);
            const int sc_pair[2] = { (int)sc0[k], (int)sc1[k] };

            float sumf = 0.0f;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const u32 ql_shift = 4u * (u32)i;
                const u32 qh_shift = 2u * (2u * (u32)i + q_pair);
                const u32 u0 =
                    ((ql0 >> ql_shift) & 0x0f0f0f0fu) | (((qh0 >> qh_shift) & 0x03030303u) << 4);
                const u32 u1 =
                    ((ql1 >> ql_shift) & 0x0f0f0f0fu) | (((qh1 >> qh_shift) & 0x03030303u) << 4);
                const u32 neg0 = (~u0) & 0x20202020u;
                const u32 neg1 = (~u1) & 0x20202020u;
                const int w0 = (int)((u0 & 0x1f1f1f1fu) | neg0 | (neg0 << 1) | (neg0 << 2));
                const int w1 = (int)((u1 & 0x1f1f1f1fu) | neg1 | (neg1 << 1) | (neg1 << 2));
                const int sumi = fwe_dp4a(w1, y1[i], fwe_dp4a(w0, y0[i], 0));
                sumf = fwe_fma_f32(d8[i], (float)(sumi * sc_pair[i]), sumf);
            }
            *dst[k] = fwe_fma_f32(d, sumf, *dst[k]);
        }
    }
}

__device__ __forceinline__ void moe_dot_q2_k_gate_up_rows2(
    const u8* __restrict__ gw_base,
    const u8* __restrict__ uw_base,
    u64 row_bytes,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    float (&acc_g)[2],
    float (&acc_u)[2]
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    const u32 half_128 = t / 4u;
    const u32 sub8 = 8u * (t % 4u);
    const u32 sub16 = (t % 4u) / 2u;
    acc_g[0] = 0.0f; acc_g[1] = 0.0f;
    acc_u[0] = 0.0f; acc_u[1] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        float d8[4];
        int y0[4];
        int y1[4];
        int sumi_m[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u8* yb = y_row + (u64)(8u * kbx + 4u * half_128 + (u32)j) * 36ull;
            d8[j] = moe_f16_le(yb);
            y0[j] = moe_load_i32_align4(yb + 4u + sub8);
            y1[j] = moe_load_i32_align4(yb + 8u + sub8);
            sumi_m[j] = fwe_dp4a(0x01010101, y1[j], fwe_dp4a(0x01010101, y0[j], 0));
        }

        const u64 blk_off = (u64)kbx * 84ull;
        const u8* wb[4] = {
            gw_base + blk_off,
            gw_base + row_bytes + blk_off,
            uw_base + blk_off,
            uw_base + row_bytes + blk_off
        };
        u32 sc_lo[4];
        u32 sc_hi[4];
        u32 q_lo[4];
        u32 q_hi[4];
        u32 dm_bits[4];
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            const u8* qs_half = wb[k] + 16u + 32u * half_128;
            sc_lo[k] = moe_load_u32_align4(wb[k] + 8u * half_128);
            sc_hi[k] = moe_load_u32_align4(wb[k] + 8u * half_128 + 4u);
            q_lo[k] = moe_load_u32_align4(qs_half + sub8);
            q_hi[k] = moe_load_u32_align4(qs_half + sub8 + 4u);
            dm_bits[k] = moe_load_u32_align4(wb[k] + 80u);
        }

        float* dst[4] = { &acc_g[0], &acc_g[1], &acc_u[0], &acc_u[1] };
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            const float d = fwe_f16_to_f32((u16)(dm_bits[k] & 0xffffu));
            const float dmin = fwe_f16_to_f32((u16)(dm_bits[k] >> 16));
            float sumf_d = 0.0f;
            float sumf_m = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const u32 sc_w = (j < 2) ? sc_lo[k] : sc_hi[k];
                const u32 sc_sh = 16u * (u32)(j & 1) + 8u * sub16;
                const u8 sc_byte = (u8)((sc_w >> sc_sh) & 0xffu);
                const int sc = (int)(sc_byte & 0x0fu);
                const int mv = (int)(sc_byte >> 4);
                const u32 shift = 2u * (u32)j;
                const int w0 = (int)((q_lo[k] >> shift) & 0x03030303u);
                const int w1 = (int)((q_hi[k] >> shift) & 0x03030303u);
                const int sumi_d = fwe_dp4a(w1, y1[j], fwe_dp4a(w0, y0[j], 0));
                sumf_d = fwe_fma_f32(d8[j], (float)(sumi_d * sc), sumf_d);
                sumf_m = fwe_fma_f32(d8[j], (float)(sumi_m[j] * mv), sumf_m);
            }
            const float term_min = fwe_ieee_mul_f32(dmin, sumf_m);
            *dst[k] = fwe_ieee_add_f32(*dst[k], fwe_fma_f32(d, sumf_d, -term_min));
        }
    }
}

__device__ __forceinline__ void moe_dot_q3_k_gate_up_rows2(
    const u8* __restrict__ gw_base,
    const u8* __restrict__ uw_base,
    u64 row_bytes,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    float (&acc_g)[2],
    float (&acc_u)[2]
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    const u32 half_128 = t / 4u;
    const u32 sub8 = 8u * (t % 4u);
    const u32 sub16 = (t % 4u) / 2u;
    acc_g[0] = 0.0f; acc_g[1] = 0.0f;
    acc_u[0] = 0.0f; acc_u[1] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        float d8[4];
        int y0[4];
        int y1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u8* yb = y_row + (u64)(8u * kbx + 4u * half_128 + (u32)j) * 36ull;
            d8[j] = moe_f16_le(yb);
            y0[j] = moe_load_i32_align4(yb + 4u + sub8);
            y1[j] = moe_load_i32_align4(yb + 8u + sub8);
        }

        const u64 blk_off = (u64)kbx * 110ull;
        const u8* wb[4] = {
            gw_base + blk_off,
            gw_base + row_bytes + blk_off,
            uw_base + blk_off,
            uw_base + row_bytes + blk_off
        };
        u32 sc_a0[4];
        u32 sc_a1[4];
        u32 sc_tmp[4];
        u16 d_bits[4];
        u64 hm64[4];
        u64 qs64[4];
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            sc_a0[k] = fwe_load_u32_align2(wb[k] + 96u);
            sc_a1[k] = fwe_load_u32_align2(wb[k] + 100u);
            sc_tmp[k] = fwe_load_u32_align2(wb[k] + 104u);
            d_bits[k] = fwe_load_u16_align2(wb[k] + 108u);
            hm64[k] = fwe_load_u64_align2(wb[k] + sub8);
            qs64[k] = fwe_load_u64_align2(wb[k] + 32u + 32u * half_128 + sub8);
        }

        float* dst[4] = { &acc_g[0], &acc_g[1], &acc_u[0], &acc_u[1] };
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            const u32 kmask1 = 0x03030303u;
            const u32 kmask2 = 0x0f0f0f0fu;
            const u32 u0 = (sc_a0[k] & kmask2) | ((sc_tmp[k] & kmask1) << 4);
            const u32 u1 = (sc_a1[k] & kmask2) | (((sc_tmp[k] >> 2) & kmask1) << 4);
            const u32 u2 = ((sc_a0[k] >> 4) & kmask2) | (((sc_tmp[k] >> 4) & kmask1) << 4);
            const u32 u3 = ((sc_a1[k] >> 4) & kmask2) | (((sc_tmp[k] >> 6) & kmask1) << 4);
            u8 scales[16];
            #pragma unroll
            for (int b = 0; b < 4; ++b) scales[b] = (u8)(u0 >> (8 * b));
            #pragma unroll
            for (int b = 0; b < 4; ++b) scales[4 + b] = (u8)(u1 >> (8 * b));
            #pragma unroll
            for (int b = 0; b < 4; ++b) scales[8 + b] = (u8)(u2 >> (8 * b));
            #pragma unroll
            for (int b = 0; b < 4; ++b) scales[12 + b] = (u8)(u3 >> (8 * b));
            const float d = fwe_f16_to_f32(d_bits[k]);
            const u32 hm0 = (u32)(hm64[k] & 0xffffffffull);
            const u32 hm1 = (u32)(hm64[k] >> 32u);
            const u32 qs0 = (u32)(qs64[k] & 0xffffffffull);
            const u32 qs1 = (u32)(qs64[k] >> 32u);

            float sumf = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int sc = (int)scales[8u * half_128 + 2u * (u32)j + sub16] - 32;
                const u32 shift = 2u * (u32)j;
                const u32 hbit = 4u * half_128 + (u32)j;
                const u32 lo0 = (qs0 >> shift) & 0x03030303u;
                const u32 lo1 = (qs1 >> shift) & 0x03030303u;
                const u32 neg0 = ((~(hm0 >> hbit)) & 0x01010101u) * 0xfcu;
                const u32 neg1 = ((~(hm1 >> hbit)) & 0x01010101u) * 0xfcu;
                const int w0 = (int)(lo0 | neg0);
                const int w1 = (int)(lo1 | neg1);
                const int sumi = fwe_dp4a(w1, y1[j], fwe_dp4a(w0, y0[j], 0));
                sumf = fwe_fma_f32(d8[j], (float)(sumi * sc), sumf);
            }
            *dst[k] = fwe_fma_f32(d, sumf, *dst[k]);
        }
    }
}

__device__ __forceinline__ void moe_dot_iq2_xs_gate_up_rows2(
    const u8* __restrict__ gw_base,
    const u8* __restrict__ uw_base,
    u64 row_bytes,
    const u64* iq2_grid_sm,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    float (&acc_g)[2],
    float (&acc_u)[2]
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    acc_g[0] = 0.0f; acc_g[1] = 0.0f;
    acc_u[0] = 0.0f; acc_u[1] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        const u8* yb = y_row + (u64)(8u * kbx + t) * 36ull;
        const float d8 = moe_f16_le(yb);
        int yv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) yv[i] = moe_load_i32_align4(yb + 4u + 4u * (u32)i);

        const u64 blk_off = (u64)kbx * 74ull;
        const u8* wb[4] = {
            gw_base + blk_off,
            gw_base + row_bytes + blk_off,
            uw_base + blk_off,
            uw_base + row_bytes + blk_off
        };
        u16 d_bits[4];
        u64 codes64[4];
        u8 sc_byte[4];
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            d_bits[k] = fwe_load_u16_align2(wb[k]);
            codes64[k] = fwe_load_u64_align2(wb[k] + 2u + 8u * t);
            sc_byte[k] = wb[k][66u + t];
        }

        float* dst[4] = { &acc_g[0], &acc_g[1], &acc_u[0], &acc_u[1] };
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            const float d = fwe_f16_to_f32(d_bits[k]);
            const int ls0 = 2 * (int)(sc_byte[k] & 0x0fu) + 1;
            const int ls1 = 2 * (int)(sc_byte[k] >> 4) + 1;

            int sumi0 = 0;
            {
                const u16 c0 = (u16)(codes64[k] & 0xffffu);
                const u64 g0 = iq2_grid_sm[c0 & 511u];
                const u8 s0 = fwe_iq_signs_parity((u8)(c0 >> 9));
                sumi0 = fwe_dp4a(fwe_apply_signs4((u32)(g0 & 0xffffffffull), (u8)(s0 & 0x0fu)), yv[0], 0);
                sumi0 = fwe_dp4a(fwe_apply_signs4((u32)(g0 >> 32), (u8)(s0 >> 4)), yv[1], sumi0);
                const u16 c1 = (u16)((codes64[k] >> 16u) & 0xffffu);
                const u64 g1 = iq2_grid_sm[c1 & 511u];
                const u8 s1 = fwe_iq_signs_parity((u8)(c1 >> 9));
                sumi0 = fwe_dp4a(fwe_apply_signs4((u32)(g1 & 0xffffffffull), (u8)(s1 & 0x0fu)), yv[2], sumi0);
                sumi0 = fwe_dp4a(fwe_apply_signs4((u32)(g1 >> 32), (u8)(s1 >> 4)), yv[3], sumi0);
            }
            int sumi1 = 0;
            {
                const u16 c2 = (u16)((codes64[k] >> 32u) & 0xffffu);
                const u64 g2 = iq2_grid_sm[c2 & 511u];
                const u8 s2 = fwe_iq_signs_parity((u8)(c2 >> 9));
                sumi1 = fwe_dp4a(fwe_apply_signs4((u32)(g2 & 0xffffffffull), (u8)(s2 & 0x0fu)), yv[4], 0);
                sumi1 = fwe_dp4a(fwe_apply_signs4((u32)(g2 >> 32), (u8)(s2 >> 4)), yv[5], sumi1);
                const u16 c3 = (u16)((codes64[k] >> 48u) & 0xffffu);
                const u64 g3 = iq2_grid_sm[c3 & 511u];
                const u8 s3 = fwe_iq_signs_parity((u8)(c3 >> 9));
                sumi1 = fwe_dp4a(fwe_apply_signs4((u32)(g3 & 0xffffffffull), (u8)(s3 & 0x0fu)), yv[6], sumi1);
                sumi1 = fwe_dp4a(fwe_apply_signs4((u32)(g3 >> 32), (u8)(s3 >> 4)), yv[7], sumi1);
            }
            const int isum = ls0 * sumi0 + ls1 * sumi1;
            const float scale = fwe_ieee_mul_f32(fwe_ieee_mul_f32(d, d8), 0.125f);
            *dst[k] = fwe_fma_f32(scale, (float)isum, *dst[k]);
        }
    }
}

__device__ __forceinline__ void moe_dot_iq3_xxs_gate_up_rows2(
    const u8* __restrict__ gw_base,
    const u8* __restrict__ uw_base,
    u64 row_bytes,
    const u32* iq3_grid_sm,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    float (&acc_g)[2],
    float (&acc_u)[2]
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    acc_g[0] = 0.0f; acc_g[1] = 0.0f;
    acc_u[0] = 0.0f; acc_u[1] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        const u8* yb = y_row + (u64)(8u * kbx + t) * 36ull;
        const float d8 = moe_f16_le(yb);
        int yv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) yv[i] = moe_load_i32_align4(yb + 4u + 4u * (u32)i);

        const u64 blk_off = (u64)kbx * 98ull;
        const u8* wb[4] = {
            gw_base + blk_off,
            gw_base + row_bytes + blk_off,
            uw_base + blk_off,
            uw_base + row_bytes + blk_off
        };
        u16 d_bits[4];
        u64 qs64[4];
        u32 aux32[4];
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            d_bits[k] = fwe_load_u16_align2(wb[k]);
            qs64[k] = fwe_load_u64_align2(wb[k] + 2u + 8u * t);
            aux32[k] = fwe_load_u32_align2(wb[k] + 66u + 4u * t);
        }

        float* dst[4] = { &acc_g[0], &acc_g[1], &acc_u[0], &acc_u[1] };
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            const float d = fwe_f16_to_f32(d_bits[k]);
            const int ls = 2 * (int)(aux32[k] >> 28) + 1;

            int sumi = 0;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const u8 signs = fwe_iq_signs_parity((u8)((aux32[k] >> (7 * l)) & 127u));
                const u32 grid1 = iq3_grid_sm[(qs64[k] >> (16u * (u32)l)) & 0xffu];
                const u32 grid2 = iq3_grid_sm[(qs64[k] >> (16u * (u32)l + 8u)) & 0xffu];
                sumi = fwe_dp4a(fwe_apply_signs4(grid1, (u8)(signs & 0x0fu)), yv[2 * l], sumi);
                sumi = fwe_dp4a(fwe_apply_signs4(grid2, (u8)(signs >> 4)), yv[2 * l + 1], sumi);
            }
            const int isum = ls * sumi;
            const float scale = fwe_ieee_mul_f32(fwe_ieee_mul_f32(d, d8), 0.25f);
            *dst[k] = fwe_fma_f32(scale, (float)isum, *dst[k]);
        }
    }
}

__device__ __forceinline__ void moe_dot_iq4_xs_gate_up_rows2(
    const u8* __restrict__ gw_base,
    const u8* __restrict__ uw_base,
    u64 row_bytes,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane,
    float (&acc_g)[2],
    float (&acc_u)[2]
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    acc_g[0] = 0.0f; acc_g[1] = 0.0f;
    acc_u[0] = 0.0f; acc_u[1] = 0.0f;

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        const u8* yb = y_row + (u64)(8u * kbx + t) * 36ull;
        const float d8 = moe_f16_le(yb);
        int y_lo[4];
        int y_hi[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            y_lo[g] = moe_load_i32_align4(yb + 4u + 4u * (u32)g);
            y_hi[g] = moe_load_i32_align4(yb + 20u + 4u * (u32)g);
        }

        const u64 blk_off = (u64)kbx * 136ull;
        const u8* wb[4] = {
            gw_base + blk_off,
            gw_base + row_bytes + blk_off,
            uw_base + blk_off,
            uw_base + row_bytes + blk_off
        };
        u32 hdr0[4];
        u32 sc_l32[4];
        u32 q4[4][4];
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            const u8* qs_sub = wb[k] + 8u + 16u * t;
            hdr0[k] = moe_load_u32_align4(wb[k]);
            sc_l32[k] = moe_load_u32_align4(wb[k] + 4u);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                q4[k][g] = moe_load_u32_align4(qs_sub + 4u * (u32)g);
            }
        }

        float* dst[4] = { &acc_g[0], &acc_g[1], &acc_u[0], &acc_u[1] };
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            const float d = fwe_f16_to_f32((u16)(hdr0[k] & 0xffffu));
            const u16 scales_h = (u16)(hdr0[k] >> 16);
            const int low = (int)((sc_l32[k] >> (4u * t)) & 0x0fu);
            const int high = (int)((scales_h >> (2u * t)) & 0x03u);
            const int sub_scale = (int)((u32)(low | (high << 4))) - 32;

            int sumi = 0;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                int w_lo;
                int w_hi;
                fwe_unpack_iq4nl_x8(q4[k][g], &w_lo, &w_hi);
                sumi = fwe_dp4a(w_hi, y_hi[g], fwe_dp4a(w_lo, y_lo[g], sumi));
            }
            const int isum = sub_scale * sumi;
            const float scale = fwe_ieee_mul_f32(d, d8);
            *dst[k] = fwe_fma_f32(scale, (float)isum, *dst[k]);
        }
    }
}

template <int K>
__device__ __forceinline__ void moe_store_strided_cols(
    float (&acc)[K],
    u32 lane,
    u32 row,
    u64 out_col_stride,
    float* __restrict__ out_base
) {
    #pragma unroll
    for (int c = 0; c < K; ++c) {
        const float s = fwe_warp_reduce_sum_xor_f32(acc[c]);
        if (lane == 0u) {
            out_base[(u64)c * out_col_stride + (u64)row] = s;
        }
    }
}

// ---------- (A1) Single-Projection MoE GEMV (9 entry points, 1 row/warp) ----------

#define FWE_MOE_GEMV_ENTRY(NAME, BLOCK_ELEMS, BLOCK_BYTES, DOT_FN) \
    extern "C" __global__ void NAME( \
        const u8* __restrict__ weights, \
        const u32* __restrict__ slot_indices, \
        const u8* __restrict__ y_q8_1, \
        float* __restrict__ output, \
        u64 slot_stride_bytes, \
        u32 in_dim, \
        u32 out_dim, \
        u32 n_cols, \
        u32 top_k, \
        u32 act_per_slot \
    ) { \
        const u32 row = blockIdx.x * blockDim.y + threadIdx.y; \
        const u32 pair = blockIdx.y; \
        const u32 lane = threadIdx.x; \
        if (row >= out_dim || (u64)pair >= (u64)n_cols * (u64)top_k) return; \
        const u32 nb = in_dim / (u32)(BLOCK_ELEMS); \
        const u64 y_row_bytes = (u64)(in_dim / 32u) * 36ull; \
        const u32 slot_idx = slot_indices[pair]; \
        const u32 act_idx = (act_per_slot != 0u) ? pair : (pair / top_k); \
        const u8* w_pinned = moe_pin_ro_ptr(weights); \
        const u8* y_pinned = moe_pin_ro_ptr(y_q8_1); \
        const u8* row_ptr = w_pinned + (u64)slot_idx * slot_stride_bytes \
                          + (u64)row * (u64)nb * (u64)(BLOCK_BYTES); \
        const u8* y_row = y_pinned + (u64)act_idx * y_row_bytes; \
        float acc[1]; \
        DOT_FN<1>(row_ptr, y_row, 0ull, nb, lane, acc); \
        const float s = fwe_warp_reduce_sum_xor_f32(acc[0]); \
        if (lane == 0u) output[(u64)pair * (u64)out_dim + (u64)row] = s; \
    }

FWE_MOE_GEMV_ENTRY(fwe_glm_moe_gemv_q8_0,   32,  34, moe_dot_q8_0_k)
FWE_MOE_GEMV_ENTRY(fwe_glm_moe_gemv_q4_k,  256, 144, moe_dot_q4_k_k)
FWE_MOE_GEMV_ENTRY(fwe_glm_moe_gemv_q5_k,  256, 176, moe_dot_q5_k_k)
FWE_MOE_GEMV_ENTRY(fwe_glm_moe_gemv_q6_k,  256, 210, moe_dot_q6_k_k)
FWE_MOE_GEMV_ENTRY(fwe_glm_moe_gemv_q2_k,  256,  84, moe_dot_q2_k_k)
FWE_MOE_GEMV_ENTRY(fwe_glm_moe_gemv_q3_k,  256, 110, moe_dot_q3_k_k)
FWE_MOE_GEMV_ENTRY(fwe_glm_moe_gemv_iq4_xs, 256, 136, moe_dot_iq4_xs_k)

extern "C" __global__ void fwe_glm_moe_gemv_iq2_xs(
    const u8* __restrict__ weights,
    const u64* __restrict__ iq2_grid,
    const u32* __restrict__ slot_indices,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u64 slot_stride_bytes,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols,
    u32 top_k,
    u32 act_per_slot
) {
    MOE_STAGE_IQ2_GRID()
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 pair = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim || (u64)pair >= (u64)n_cols * (u64)top_k) return;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)(in_dim / 32u) * 36ull;
    const u32 slot_idx = slot_indices[pair];
    const u32 act_idx = (act_per_slot != 0u) ? pair : (pair / top_k);
    const u8* row_ptr = moe_pin_ro_ptr(weights) + (u64)slot_idx * slot_stride_bytes + (u64)row * (u64)nb * 74ull;
    const u8* y_row = moe_pin_ro_ptr(y_q8_1) + (u64)act_idx * y_row_bytes;
    float acc[1];
    moe_dot_iq2_xs_k<1>(row_ptr, sm_iq2_grid, y_row, 0ull, nb, lane, acc);
    const float s = fwe_warp_reduce_sum_xor_f32(acc[0]);
    if (lane == 0u) output[(u64)pair * (u64)out_dim + (u64)row] = s;
}

extern "C" __global__ void fwe_glm_moe_gemv_iq3_xxs(
    const u8* __restrict__ weights,
    const u32* __restrict__ iq3_grid,
    const u32* __restrict__ slot_indices,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u64 slot_stride_bytes,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols,
    u32 top_k,
    u32 act_per_slot
) {
    MOE_STAGE_IQ3_GRID()
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 pair = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim || (u64)pair >= (u64)n_cols * (u64)top_k) return;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)(in_dim / 32u) * 36ull;
    const u32 slot_idx = slot_indices[pair];
    const u32 act_idx = (act_per_slot != 0u) ? pair : (pair / top_k);
    const u8* row_ptr = moe_pin_ro_ptr(weights) + (u64)slot_idx * slot_stride_bytes + (u64)row * (u64)nb * 98ull;
    const u8* y_row = moe_pin_ro_ptr(y_q8_1) + (u64)act_idx * y_row_bytes;
    float acc[1];
    moe_dot_iq3_xxs_k<1>(row_ptr, sm_iq3_grid, y_row, 0ull, nb, lane, acc);
    const float s = fwe_warp_reduce_sum_xor_f32(acc[0]);
    if (lane == 0u) output[(u64)pair * (u64)out_dim + (u64)row] = s;
}

// ---------- (A2) Fused Gate+Up MoE GEMV (9 entry points, grid.z = 2, 1 row/warp) ----------

#define FWE_MOE_GATE_UP_ENTRY(NAME, BLOCK_ELEMS, BLOCK_BYTES, DOT_FN) \
    extern "C" __global__ void NAME( \
        const u8* __restrict__ gate_weights, \
        const u8* __restrict__ up_weights, \
        const u32* __restrict__ slot_indices, \
        const u8* __restrict__ y_q8_1, \
        float* __restrict__ gate_out, \
        float* __restrict__ up_out, \
        u64 gate_stride_bytes, \
        u64 up_stride_bytes, \
        u32 in_dim, \
        u32 out_dim, \
        u32 n_cols, \
        u32 top_k \
    ) { \
        const u32 row = blockIdx.x * blockDim.y + threadIdx.y; \
        const u32 pair = blockIdx.y; \
        const u32 which = blockIdx.z; \
        const u32 lane = threadIdx.x; \
        if (row >= out_dim || (u64)pair >= (u64)n_cols * (u64)top_k || which > 1u || top_k == 0u) return; \
        const u32 nb = in_dim / (u32)(BLOCK_ELEMS); \
        const u64 y_row_bytes = (u64)(in_dim / 32u) * 36ull; \
        const u32 slot_idx = slot_indices[pair]; \
        const u32 act_idx = pair / top_k; \
        const u8* gw_pinned = moe_pin_ro_ptr(gate_weights); \
        const u8* uw_pinned = moe_pin_ro_ptr(up_weights); \
        const u8* y_pinned = moe_pin_ro_ptr(y_q8_1); \
        const u8* w_base = (which == 0u) ? gw_pinned : uw_pinned; \
        const u64 stride_bytes = (which == 0u) ? gate_stride_bytes : up_stride_bytes; \
        float* out_base = (which == 0u) ? gate_out : up_out; \
        const u8* row_ptr = w_base + (u64)slot_idx * stride_bytes \
                          + (u64)row * (u64)nb * (u64)(BLOCK_BYTES); \
        const u8* y_row = y_pinned + (u64)act_idx * y_row_bytes; \
        float acc[1]; \
        DOT_FN<1>(row_ptr, y_row, 0ull, nb, lane, acc); \
        const float s = fwe_warp_reduce_sum_xor_f32(acc[0]); \
        if (lane == 0u) out_base[(u64)pair * (u64)out_dim + (u64)row] = s; \
    }

FWE_MOE_GATE_UP_ENTRY(fwe_glm_moe_gemv_gate_up_q8_0,   32,  34, moe_dot_q8_0_k)
FWE_MOE_GATE_UP_ENTRY(fwe_glm_moe_gemv_gate_up_q4_k,  256, 144, moe_dot_q4_k_k)
FWE_MOE_GATE_UP_ENTRY(fwe_glm_moe_gemv_gate_up_q5_k,  256, 176, moe_dot_q5_k_k)
FWE_MOE_GATE_UP_ENTRY(fwe_glm_moe_gemv_gate_up_q6_k,  256, 210, moe_dot_q6_k_k)
FWE_MOE_GATE_UP_ENTRY(fwe_glm_moe_gemv_gate_up_q2_k,  256,  84, moe_dot_q2_k_k)
FWE_MOE_GATE_UP_ENTRY(fwe_glm_moe_gemv_gate_up_q3_k,  256, 110, moe_dot_q3_k_k)
FWE_MOE_GATE_UP_ENTRY(fwe_glm_moe_gemv_gate_up_iq4_xs, 256, 136, moe_dot_iq4_xs_k)

extern "C" __global__ void fwe_glm_moe_gemv_gate_up_iq2_xs(
    const u8* __restrict__ gate_weights,
    const u8* __restrict__ up_weights,
    const u64* __restrict__ iq2_grid,
    const u32* __restrict__ slot_indices,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ gate_out,
    float* __restrict__ up_out,
    u64 gate_stride_bytes,
    u64 up_stride_bytes,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols,
    u32 top_k
) {
    MOE_STAGE_IQ2_GRID()
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 pair = blockIdx.y;
    const u32 which = blockIdx.z;
    const u32 lane = threadIdx.x;
    if (row >= out_dim || (u64)pair >= (u64)n_cols * (u64)top_k || which > 1u || top_k == 0u) return;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)(in_dim / 32u) * 36ull;
    const u32 slot_idx = slot_indices[pair];
    const u32 act_idx = pair / top_k;
    const u8* gw_pinned = moe_pin_ro_ptr(gate_weights);
    const u8* uw_pinned = moe_pin_ro_ptr(up_weights);
    const u8* y_pinned = moe_pin_ro_ptr(y_q8_1);
    const u8* w_base = (which == 0u) ? gw_pinned : uw_pinned;
    const u64 stride_bytes = (which == 0u) ? gate_stride_bytes : up_stride_bytes;
    float* out_base = (which == 0u) ? gate_out : up_out;
    const u8* row_ptr = w_base + (u64)slot_idx * stride_bytes + (u64)row * (u64)nb * 74ull;
    const u8* y_row = y_pinned + (u64)act_idx * y_row_bytes;
    float acc[1];
    moe_dot_iq2_xs_k<1>(row_ptr, sm_iq2_grid, y_row, 0ull, nb, lane, acc);
    const float s = fwe_warp_reduce_sum_xor_f32(acc[0]);
    if (lane == 0u) out_base[(u64)pair * (u64)out_dim + (u64)row] = s;
}

extern "C" __global__ void fwe_glm_moe_gemv_gate_up_iq3_xxs(
    const u8* __restrict__ gate_weights,
    const u8* __restrict__ up_weights,
    const u32* __restrict__ iq3_grid,
    const u32* __restrict__ slot_indices,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ gate_out,
    float* __restrict__ up_out,
    u64 gate_stride_bytes,
    u64 up_stride_bytes,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols,
    u32 top_k
) {
    MOE_STAGE_IQ3_GRID()
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 pair = blockIdx.y;
    const u32 which = blockIdx.z;
    const u32 lane = threadIdx.x;
    if (row >= out_dim || (u64)pair >= (u64)n_cols * (u64)top_k || which > 1u || top_k == 0u) return;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)(in_dim / 32u) * 36ull;
    const u32 slot_idx = slot_indices[pair];
    const u32 act_idx = pair / top_k;
    const u8* gw_pinned = moe_pin_ro_ptr(gate_weights);
    const u8* uw_pinned = moe_pin_ro_ptr(up_weights);
    const u8* y_pinned = moe_pin_ro_ptr(y_q8_1);
    const u8* w_base = (which == 0u) ? gw_pinned : uw_pinned;
    const u64 stride_bytes = (which == 0u) ? gate_stride_bytes : up_stride_bytes;
    float* out_base = (which == 0u) ? gate_out : up_out;
    const u8* row_ptr = w_base + (u64)slot_idx * stride_bytes + (u64)row * (u64)nb * 98ull;
    const u8* y_row = y_pinned + (u64)act_idx * y_row_bytes;
    float acc[1];
    moe_dot_iq3_xxs_k<1>(row_ptr, sm_iq3_grid, y_row, 0ull, nb, lane, acc);
    const float s = fwe_warp_reduce_sum_xor_f32(acc[0]);
    if (lane == 0u) out_base[(u64)pair * (u64)out_dim + (u64)row] = s;
}

// ---------- (A3) Per-Head Multi-Column MLA `k_b`/`v_b` GEMV (9 entry points, 1 row/warp) ----------
// Launch: grid = (ceil_div(out_dim, WARPS_PER_BLOCK), n_heads, 1),
//         block = (32, WARPS_PER_BLOCK, 1).

#define FWE_HEAD_GEMV_RUN_COLS(Y_PTR, DOT_FN, ...) \
    do { \
        u32 _c_base = 0u; \
        u32 _rem = n_cols; \
        while (_rem >= 4u) { \
            const u8* y_base = (Y_PTR) + ((u64)_c_base * (u64)n_heads + (u64)head) * y_row_bytes; \
            float* out_base = output + ((u64)_c_base * (u64)n_heads + (u64)head) * (u64)out_dim; \
            float acc[4]; \
            DOT_FN<4>(__VA_ARGS__, acc); \
            moe_store_strided_cols(acc, lane, row, out_col_stride, out_base); \
            _c_base += 4u; \
            _rem -= 4u; \
        } \
        if (_rem >= 2u) { \
            const u8* y_base = (Y_PTR) + ((u64)_c_base * (u64)n_heads + (u64)head) * y_row_bytes; \
            float* out_base = output + ((u64)_c_base * (u64)n_heads + (u64)head) * (u64)out_dim; \
            float acc[2]; \
            DOT_FN<2>(__VA_ARGS__, acc); \
            moe_store_strided_cols(acc, lane, row, out_col_stride, out_base); \
            _c_base += 2u; \
            _rem -= 2u; \
        } \
        if (_rem >= 1u) { \
            const u8* y_base = (Y_PTR) + ((u64)_c_base * (u64)n_heads + (u64)head) * y_row_bytes; \
            float* out_base = output + ((u64)_c_base * (u64)n_heads + (u64)head) * (u64)out_dim; \
            float acc[1]; \
            DOT_FN<1>(__VA_ARGS__, acc); \
            moe_store_strided_cols(acc, lane, row, out_col_stride, out_base); \
        } \
    } while (0)

#define FWE_HEAD_GEMV_ENTRY(NAME, BLOCK_ELEMS, BLOCK_BYTES, DOT_FN) \
    extern "C" __global__ void NAME( \
        const u8* __restrict__ weights, \
        const u8* __restrict__ y_q8_1, \
        float* __restrict__ output, \
        u64 head_stride_bytes, \
        u32 in_dim, \
        u32 out_dim, \
        u32 n_cols, \
        u32 n_heads \
    ) { \
        const u32 row = blockIdx.x * blockDim.y + threadIdx.y; \
        const u32 head = blockIdx.y; \
        const u32 lane = threadIdx.x; \
        if (row >= out_dim || head >= n_heads || n_cols == 0u) return; \
        const u32 nb = in_dim / (u32)(BLOCK_ELEMS); \
        const u64 y_row_bytes = (u64)(in_dim / 32u) * 36ull; \
        const u64 y_col_stride = (u64)n_heads * y_row_bytes; \
        const u64 out_col_stride = (u64)n_heads * (u64)out_dim; \
        const u8* y_pinned = moe_pin_ro_ptr(y_q8_1); \
        const u8* row_ptr = moe_pin_ro_ptr(weights) + (u64)head * head_stride_bytes \
                          + (u64)row * (u64)nb * (u64)(BLOCK_BYTES); \
        FWE_HEAD_GEMV_RUN_COLS(y_pinned, DOT_FN, row_ptr, y_base, y_col_stride, nb, lane); \
    }

FWE_HEAD_GEMV_ENTRY(fwe_glm_head_gemv_q8_0,   32,  34, moe_dot_q8_0_k)
FWE_HEAD_GEMV_ENTRY(fwe_glm_head_gemv_q4_k,  256, 144, moe_dot_q4_k_k)
FWE_HEAD_GEMV_ENTRY(fwe_glm_head_gemv_q5_k,  256, 176, moe_dot_q5_k_k)
FWE_HEAD_GEMV_ENTRY(fwe_glm_head_gemv_q6_k,  256, 210, moe_dot_q6_k_k)
FWE_HEAD_GEMV_ENTRY(fwe_glm_head_gemv_q2_k,  256,  84, moe_dot_q2_k_k)
FWE_HEAD_GEMV_ENTRY(fwe_glm_head_gemv_q3_k,  256, 110, moe_dot_q3_k_k)
FWE_HEAD_GEMV_ENTRY(fwe_glm_head_gemv_iq4_xs, 256, 136, moe_dot_iq4_xs_k)

extern "C" __global__ void fwe_glm_head_gemv_iq2_xs(
    const u8* __restrict__ weights,
    const u64* __restrict__ iq2_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u64 head_stride_bytes,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols,
    u32 n_heads
) {
    MOE_STAGE_IQ2_GRID()
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 head = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim || head >= n_heads || n_cols == 0u) return;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)(in_dim / 32u) * 36ull;
    const u64 y_col_stride = (u64)n_heads * y_row_bytes;
    const u64 out_col_stride = (u64)n_heads * (u64)out_dim;
    const u8* row_ptr = moe_pin_ro_ptr(weights) + (u64)head * head_stride_bytes + (u64)row * (u64)nb * 74ull;
    const u8* y_pinned = moe_pin_ro_ptr(y_q8_1);
    FWE_HEAD_GEMV_RUN_COLS(
        y_pinned, moe_dot_iq2_xs_k, row_ptr, sm_iq2_grid, y_base, y_col_stride, nb, lane
    );
}

extern "C" __global__ void fwe_glm_head_gemv_iq3_xxs(
    const u8* __restrict__ weights,
    const u32* __restrict__ iq3_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u64 head_stride_bytes,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols,
    u32 n_heads
) {
    MOE_STAGE_IQ3_GRID()
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 head = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim || head >= n_heads || n_cols == 0u) return;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)(in_dim / 32u) * 36ull;
    const u64 y_col_stride = (u64)n_heads * y_row_bytes;
    const u64 out_col_stride = (u64)n_heads * (u64)out_dim;
    const u8* row_ptr = moe_pin_ro_ptr(weights) + (u64)head * head_stride_bytes + (u64)row * (u64)nb * 98ull;
    const u8* y_pinned = moe_pin_ro_ptr(y_q8_1);
    FWE_HEAD_GEMV_RUN_COLS(
        y_pinned, moe_dot_iq3_xxs_k, row_ptr, sm_iq3_grid, y_base, y_col_stride, nb, lane
    );
}

// ---------- (A4) Fused MoE `gate + up + swiglu_clamp_q8_1` (9 entry points) ----------
// Launch: `block = (32, 16, 1)`, `grid = (out_dim / 32, n_cols * top_k, 1)`.
// `out_dim` must be a multiple of 32. Each CTA owns one `(pair, 32-row block)` across 16 warps
// (`2` gate + `2` up rows per warp) and emits one 36-byte `Q8_1` block directly into `y_out_q8_1`.

__device__ __forceinline__ void moe_gate_up_swiglu_q8_1_finish(
    const float (&acc_g)[2],
    const float (&acc_u)[2],
    u8* __restrict__ y_out_q8_1,
    u32 pair,
    u32 out_dim,
    u32 blk_x,
    u32 warp,
    u32 lane,
    float limit
) {
    __shared__ float sm_act[32];
    #pragma unroll
    for (u32 r = 0u; r < 2u; ++r) {
        const float g_in = fwe_warp_reduce_sum_xor_f32(acc_g[r]);
        const float u_in = fwe_warp_reduce_sum_xor_f32(acc_u[r]);
        if (lane == 0u) {
            sm_act[2u * warp + r] = moe_swiglu_clamp_f32(g_in, u_in, limit);
        }
    }
    __syncthreads();
    if (warp == 0u) {
        const float v = sm_act[lane];
        u8* dst = y_out_q8_1 + ((u64)pair * (u64)(out_dim / 32u) + (u64)blk_x) * 36ull;
        moe_quantize_q8_1_warp(v, dst, lane);
    }
}

#define FWE_MOE_GATE_UP_SWIGLU_ENTRY(NAME, BLOCK_ELEMS, BLOCK_BYTES, DOT_GU_FN) \
    extern "C" __global__ __launch_bounds__(512) void NAME( \
        const u8* __restrict__ gate_weights, \
        const u8* __restrict__ up_weights, \
        const u32* __restrict__ slot_indices, \
        const u8* __restrict__ y_q8_1, \
        u8* __restrict__ y_out_q8_1, \
        u64 gate_stride_bytes, \
        u64 up_stride_bytes, \
        u32 in_dim, \
        u32 out_dim, \
        u32 n_cols, \
        u32 top_k, \
        float limit \
    ) { \
        const u32 pair = blockIdx.y; \
        const u32 row_base = blockIdx.x * 32u; \
        if (blockDim.x != FWE_WARP || blockDim.y != 16u || blockDim.z != 1u) return; \
        if ((u64)pair >= (u64)n_cols * (u64)top_k || row_base + 32u > out_dim || top_k == 0u) return; \
        const u32 warp = threadIdx.y; \
        const u32 lane = threadIdx.x; \
        const u32 nb = in_dim / (u32)(BLOCK_ELEMS); \
        const u64 row_bytes = (u64)nb * (u64)(BLOCK_BYTES); \
        const u64 y_row_bytes = (u64)(in_dim / 32u) * 36ull; \
        const u32 slot_idx = slot_indices[pair]; \
        const u32 act_idx = pair / top_k; \
        const u32 r_base = row_base + 2u * warp; \
        const u8* gw_base = moe_pin_ro_ptr(gate_weights) + (u64)slot_idx * gate_stride_bytes \
                          + (u64)r_base * row_bytes; \
        const u8* uw_base = moe_pin_ro_ptr(up_weights) + (u64)slot_idx * up_stride_bytes \
                          + (u64)r_base * row_bytes; \
        const u8* y_row = moe_pin_ro_ptr(y_q8_1) + (u64)act_idx * y_row_bytes; \
        float acc_g[2]; \
        float acc_u[2]; \
        DOT_GU_FN(gw_base, uw_base, row_bytes, y_row, nb, lane, acc_g, acc_u); \
        moe_gate_up_swiglu_q8_1_finish( \
            acc_g, acc_u, y_out_q8_1, pair, out_dim, blockIdx.x, warp, lane, limit \
        ); \
    }

FWE_MOE_GATE_UP_SWIGLU_ENTRY(fwe_glm_moe_gate_up_swiglu_q8_1_q8_0,   32,  34, moe_dot_q8_0_gate_up_rows2)
FWE_MOE_GATE_UP_SWIGLU_ENTRY(fwe_glm_moe_gate_up_swiglu_q8_1_q4_k,  256, 144, moe_dot_q4_k_gate_up_rows2)
FWE_MOE_GATE_UP_SWIGLU_ENTRY(fwe_glm_moe_gate_up_swiglu_q8_1_q5_k,  256, 176, moe_dot_q5_k_gate_up_rows2)
FWE_MOE_GATE_UP_SWIGLU_ENTRY(fwe_glm_moe_gate_up_swiglu_q8_1_q6_k,  256, 210, moe_dot_q6_k_gate_up_rows2)
FWE_MOE_GATE_UP_SWIGLU_ENTRY(fwe_glm_moe_gate_up_swiglu_q8_1_q2_k,  256,  84, moe_dot_q2_k_gate_up_rows2)
FWE_MOE_GATE_UP_SWIGLU_ENTRY(fwe_glm_moe_gate_up_swiglu_q8_1_q3_k,  256, 110, moe_dot_q3_k_gate_up_rows2)
FWE_MOE_GATE_UP_SWIGLU_ENTRY(fwe_glm_moe_gate_up_swiglu_q8_1_iq4_xs, 256, 136, moe_dot_iq4_xs_gate_up_rows2)

extern "C" __global__ __launch_bounds__(512) void fwe_glm_moe_gate_up_swiglu_q8_1_iq2_xs(
    const u8* __restrict__ gate_weights,
    const u8* __restrict__ up_weights,
    const u64* __restrict__ iq2_grid,
    const u32* __restrict__ slot_indices,
    const u8* __restrict__ y_q8_1,
    u8* __restrict__ y_out_q8_1,
    u64 gate_stride_bytes,
    u64 up_stride_bytes,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols,
    u32 top_k,
    float limit
) {
    const u32 pair = blockIdx.y;
    const u32 row_base = blockIdx.x * 32u;
    if (blockDim.x != FWE_WARP || blockDim.y != 16u || blockDim.z != 1u) return;
    if ((u64)pair >= (u64)n_cols * (u64)top_k || row_base + 32u > out_dim || top_k == 0u) return;
    MOE_STAGE_IQ2_GRID()
    const u32 warp = threadIdx.y;
    const u32 lane = threadIdx.x;
    const u32 nb = in_dim / 256u;
    const u64 row_bytes = (u64)nb * 74ull;
    const u64 y_row_bytes = (u64)(in_dim / 32u) * 36ull;
    const u32 slot_idx = slot_indices[pair];
    const u32 act_idx = pair / top_k;
    const u32 r_base = row_base + 2u * warp;
    const u8* gw_base = moe_pin_ro_ptr(gate_weights) + (u64)slot_idx * gate_stride_bytes
                      + (u64)r_base * row_bytes;
    const u8* uw_base = moe_pin_ro_ptr(up_weights) + (u64)slot_idx * up_stride_bytes
                      + (u64)r_base * row_bytes;
    const u8* y_row = moe_pin_ro_ptr(y_q8_1) + (u64)act_idx * y_row_bytes;
    float acc_g[2];
    float acc_u[2];
    moe_dot_iq2_xs_gate_up_rows2(
        gw_base, uw_base, row_bytes, sm_iq2_grid, y_row, nb, lane, acc_g, acc_u
    );
    moe_gate_up_swiglu_q8_1_finish(
        acc_g, acc_u, y_out_q8_1, pair, out_dim, blockIdx.x, warp, lane, limit
    );
}

extern "C" __global__ __launch_bounds__(512) void fwe_glm_moe_gate_up_swiglu_q8_1_iq3_xxs(
    const u8* __restrict__ gate_weights,
    const u8* __restrict__ up_weights,
    const u32* __restrict__ iq3_grid,
    const u32* __restrict__ slot_indices,
    const u8* __restrict__ y_q8_1,
    u8* __restrict__ y_out_q8_1,
    u64 gate_stride_bytes,
    u64 up_stride_bytes,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols,
    u32 top_k,
    float limit
) {
    const u32 pair = blockIdx.y;
    const u32 row_base = blockIdx.x * 32u;
    if (blockDim.x != FWE_WARP || blockDim.y != 16u || blockDim.z != 1u) return;
    if ((u64)pair >= (u64)n_cols * (u64)top_k || row_base + 32u > out_dim || top_k == 0u) return;
    MOE_STAGE_IQ3_GRID()
    const u32 warp = threadIdx.y;
    const u32 lane = threadIdx.x;
    const u32 nb = in_dim / 256u;
    const u64 row_bytes = (u64)nb * 98ull;
    const u64 y_row_bytes = (u64)(in_dim / 32u) * 36ull;
    const u32 slot_idx = slot_indices[pair];
    const u32 act_idx = pair / top_k;
    const u32 r_base = row_base + 2u * warp;
    const u8* gw_base = moe_pin_ro_ptr(gate_weights) + (u64)slot_idx * gate_stride_bytes
                      + (u64)r_base * row_bytes;
    const u8* uw_base = moe_pin_ro_ptr(up_weights) + (u64)slot_idx * up_stride_bytes
                      + (u64)r_base * row_bytes;
    const u8* y_row = moe_pin_ro_ptr(y_q8_1) + (u64)act_idx * y_row_bytes;
    float acc_g[2];
    float acc_u[2];
    moe_dot_iq3_xxs_gate_up_rows2(
        gw_base, uw_base, row_bytes, sm_iq3_grid, y_row, nb, lane, acc_g, acc_u
    );
    moe_gate_up_swiglu_q8_1_finish(
        acc_g, acc_u, y_out_q8_1, pair, out_dim, blockIdx.x, warp, lane, limit
    );
}

// ---------- (A5) Fused MoE `down + weighted_accum + optional shared_out` (9 entries) ----------
// Launch: `block = (32, 4, 1)`, `grid = (ceil_div(out_dim, 8), n_cols, 1)`, `N_ROWS = 2`.

#define FWE_MOE_DOWN_ACCUM_BODY(BLOCK_ELEMS, BLOCK_BYTES, DOT_CALL) \
    const u32 col = blockIdx.y; \
    const u32 row0 = (blockIdx.x * blockDim.y + threadIdx.y) * 2u; \
    const u32 lane = threadIdx.x; \
    if (col >= n_cols || row0 >= out_dim || top_k == 0u) return; \
    const bool has_r1 = (row0 + 1u) < out_dim; \
    const u32 valid_rows = has_r1 ? 2u : 1u; \
    const u32 nb = in_dim / (u32)(BLOCK_ELEMS); \
    const u64 row_bytes = (u64)nb * (u64)(BLOCK_BYTES); \
    const u64 y_row_bytes = (u64)(in_dim / 32u) * 36ull; \
    const u8* w_pinned = moe_pin_ro_ptr(down_weights); \
    const u8* y_pinned = moe_pin_ro_ptr(y_pair_q8_1); \
    float total0 = 0.0f; \
    float total1 = 0.0f; \
    for (u32 s = 0u; s < top_k; ++s) { \
        const u32 pair = col * top_k + s; \
        const u32 slot_idx = slot_indices[pair]; \
        const u8* w_base = w_pinned + (u64)slot_idx * down_stride_bytes + (u64)row0 * row_bytes; \
        const u8* y_row = y_pinned + (u64)pair * y_row_bytes; \
        float acc[2]; \
        DOT_CALL; \
        const float dot0 = fwe_warp_reduce_sum_xor_f32(acc[0]); \
        const float dot1 = has_r1 ? fwe_warp_reduce_sum_xor_f32(acc[1]) : 0.0f; \
        if (lane == 0u) { \
            const float w_s = fwe_ldg(router_weights + pair); \
            const float wd0 = fwe_ieee_mul_f32(dot0, w_s); \
            total0 = (s == 0u) ? wd0 : fwe_ieee_add_f32(total0, wd0); \
            if (has_r1) { \
                const float wd1 = fwe_ieee_mul_f32(dot1, w_s); \
                total1 = (s == 0u) ? wd1 : fwe_ieee_add_f32(total1, wd1); \
            } \
        } \
    } \
    if (lane == 0u) { \
        const u64 out_off0 = (u64)col * (u64)out_dim + (u64)row0; \
        if (has_shared != 0u) { \
            total0 = fwe_ieee_add_f32(total0, fwe_ldg(shared_out + out_off0)); \
        } \
        output[out_off0] = total0; \
        if (has_r1) { \
            const u64 out_off1 = out_off0 + 1ull; \
            if (has_shared != 0u) { \
                total1 = fwe_ieee_add_f32(total1, fwe_ldg(shared_out + out_off1)); \
            } \
            output[out_off1] = total1; \
        } \
    }

#define FWE_MOE_DOWN_ACCUM_ENTRY(NAME, BLOCK_ELEMS, BLOCK_BYTES, DOT_K1_FN) \
    extern "C" __global__ __launch_bounds__(128) void NAME( \
        const u8* __restrict__ down_weights, \
        const u32* __restrict__ slot_indices, \
        const float* __restrict__ router_weights, \
        const u8* __restrict__ y_pair_q8_1, \
        const float* __restrict__ shared_out, \
        float* __restrict__ output, \
        u64 down_stride_bytes, \
        u32 in_dim, \
        u32 out_dim, \
        u32 n_cols, \
        u32 top_k, \
        u32 has_shared \
    ) { \
        FWE_MOE_DOWN_ACCUM_BODY( \
            BLOCK_ELEMS, BLOCK_BYTES, \
            DOT_K1_FN<2>(w_base, row_bytes, y_row, nb, lane, valid_rows, acc) \
        ) \
    }

FWE_MOE_DOWN_ACCUM_ENTRY(fwe_glm_moe_down_accum_q8_0,   32,  34, moe_dot_q8_0_k1_rows)
FWE_MOE_DOWN_ACCUM_ENTRY(fwe_glm_moe_down_accum_q4_k,  256, 144, moe_dot_q4_k_k1_rows)
FWE_MOE_DOWN_ACCUM_ENTRY(fwe_glm_moe_down_accum_q5_k,  256, 176, moe_dot_q5_k_k1_rows)
FWE_MOE_DOWN_ACCUM_ENTRY(fwe_glm_moe_down_accum_q6_k,  256, 210, moe_dot_q6_k_k1_rows)
FWE_MOE_DOWN_ACCUM_ENTRY(fwe_glm_moe_down_accum_q2_k,  256,  84, moe_dot_q2_k_k1_rows)
FWE_MOE_DOWN_ACCUM_ENTRY(fwe_glm_moe_down_accum_q3_k,  256, 110, moe_dot_q3_k_k1_rows)
FWE_MOE_DOWN_ACCUM_ENTRY(fwe_glm_moe_down_accum_iq4_xs, 256, 136, moe_dot_iq4_xs_k1_rows)

extern "C" __global__ __launch_bounds__(128) void fwe_glm_moe_down_accum_iq2_xs(
    const u8* __restrict__ down_weights,
    const u64* __restrict__ iq2_grid,
    const u32* __restrict__ slot_indices,
    const float* __restrict__ router_weights,
    const u8* __restrict__ y_pair_q8_1,
    const float* __restrict__ shared_out,
    float* __restrict__ output,
    u64 down_stride_bytes,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols,
    u32 top_k,
    u32 has_shared
) {
    MOE_STAGE_IQ2_GRID()
    FWE_MOE_DOWN_ACCUM_BODY(
        256, 74,
        moe_dot_iq2_xs_k1_rows<2>(w_base, row_bytes, sm_iq2_grid, y_row, nb, lane, valid_rows, acc)
    )
}

extern "C" __global__ __launch_bounds__(128) void fwe_glm_moe_down_accum_iq3_xxs(
    const u8* __restrict__ down_weights,
    const u32* __restrict__ iq3_grid,
    const u32* __restrict__ slot_indices,
    const float* __restrict__ router_weights,
    const u8* __restrict__ y_pair_q8_1,
    const float* __restrict__ shared_out,
    float* __restrict__ output,
    u64 down_stride_bytes,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols,
    u32 top_k,
    u32 has_shared
) {
    MOE_STAGE_IQ3_GRID()
    FWE_MOE_DOWN_ACCUM_BODY(
        256, 98,
        moe_dot_iq3_xxs_k1_rows<2>(w_base, row_bytes, sm_iq3_grid, y_row, nb, lane, valid_rows, acc)
    )
}

// ---------- (A6) Multi-Row `K = 1` Per-Head GEMV (9 entry points, N_ROWS = 4) ----------
// Launch: `block = (32, 4, 1)`, `grid = (ceil_div(out_dim, 16), n_heads, 1)`.

__device__ __forceinline__ void moe_head_gemv_k1_store(
    const float (&acc)[4],
    float* __restrict__ output,
    u32 head,
    u32 out_dim,
    u32 row0,
    u32 valid_rows,
    u32 lane
) {
    #pragma unroll
    for (u32 r = 0u; r < 4u; ++r) {
        if (r < valid_rows) {
            const float s = fwe_warp_reduce_sum_xor_f32(acc[r]);
            if (lane == 0u) {
                output[(u64)head * (u64)out_dim + (u64)(row0 + r)] = s;
            }
        }
    }
}

#define FWE_HEAD_GEMV_K1_ENTRY(NAME, BLOCK_ELEMS, BLOCK_BYTES, DOT_K1_FN) \
    extern "C" __global__ __launch_bounds__(128) void NAME( \
        const u8* __restrict__ weights, \
        const u8* __restrict__ y_q8_1, \
        float* __restrict__ output, \
        u64 head_stride_bytes, \
        u32 in_dim, \
        u32 out_dim, \
        u32 n_heads \
    ) { \
        const u32 row0 = (blockIdx.x * blockDim.y + threadIdx.y) * 4u; \
        const u32 head = blockIdx.y; \
        const u32 lane = threadIdx.x; \
        if (row0 >= out_dim || head >= n_heads) return; \
        const u32 valid_rows = (out_dim - row0 < 4u) ? (out_dim - row0) : 4u; \
        const u32 nb = in_dim / (u32)(BLOCK_ELEMS); \
        const u64 row_bytes = (u64)nb * (u64)(BLOCK_BYTES); \
        const u64 y_row_bytes = (u64)(in_dim / 32u) * 36ull; \
        const u8* w_base = moe_pin_ro_ptr(weights) + (u64)head * head_stride_bytes \
                         + (u64)row0 * row_bytes; \
        const u8* y_row = moe_pin_ro_ptr(y_q8_1) + (u64)head * y_row_bytes; \
        float acc[4]; \
        DOT_K1_FN<4>(w_base, row_bytes, y_row, nb, lane, valid_rows, acc); \
        moe_head_gemv_k1_store(acc, output, head, out_dim, row0, valid_rows, lane); \
    }

FWE_HEAD_GEMV_K1_ENTRY(fwe_glm_head_gemv_q8_0_k1,   32,  34, moe_dot_q8_0_k1_rows)
FWE_HEAD_GEMV_K1_ENTRY(fwe_glm_head_gemv_q4_k_k1,  256, 144, moe_dot_q4_k_k1_rows)
FWE_HEAD_GEMV_K1_ENTRY(fwe_glm_head_gemv_q5_k_k1,  256, 176, moe_dot_q5_k_k1_rows)
FWE_HEAD_GEMV_K1_ENTRY(fwe_glm_head_gemv_q6_k_k1,  256, 210, moe_dot_q6_k_k1_rows)
FWE_HEAD_GEMV_K1_ENTRY(fwe_glm_head_gemv_q2_k_k1,  256,  84, moe_dot_q2_k_k1_rows)
FWE_HEAD_GEMV_K1_ENTRY(fwe_glm_head_gemv_q3_k_k1,  256, 110, moe_dot_q3_k_k1_rows)
FWE_HEAD_GEMV_K1_ENTRY(fwe_glm_head_gemv_iq4_xs_k1, 256, 136, moe_dot_iq4_xs_k1_rows)

extern "C" __global__ __launch_bounds__(128) void fwe_glm_head_gemv_iq2_xs_k1(
    const u8* __restrict__ weights,
    const u64* __restrict__ iq2_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u64 head_stride_bytes,
    u32 in_dim,
    u32 out_dim,
    u32 n_heads
) {
    MOE_STAGE_IQ2_GRID()
    const u32 row0 = (blockIdx.x * blockDim.y + threadIdx.y) * 4u;
    const u32 head = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (row0 >= out_dim || head >= n_heads) return;
    const u32 valid_rows = (out_dim - row0 < 4u) ? (out_dim - row0) : 4u;
    const u32 nb = in_dim / 256u;
    const u64 row_bytes = (u64)nb * 74ull;
    const u64 y_row_bytes = (u64)(in_dim / 32u) * 36ull;
    const u8* w_base = moe_pin_ro_ptr(weights) + (u64)head * head_stride_bytes
                     + (u64)row0 * row_bytes;
    const u8* y_row = moe_pin_ro_ptr(y_q8_1) + (u64)head * y_row_bytes;
    float acc[4];
    moe_dot_iq2_xs_k1_rows<4>(w_base, row_bytes, sm_iq2_grid, y_row, nb, lane, valid_rows, acc);
    moe_head_gemv_k1_store(acc, output, head, out_dim, row0, valid_rows, lane);
}

extern "C" __global__ __launch_bounds__(128) void fwe_glm_head_gemv_iq3_xxs_k1(
    const u8* __restrict__ weights,
    const u32* __restrict__ iq3_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u64 head_stride_bytes,
    u32 in_dim,
    u32 out_dim,
    u32 n_heads
) {
    MOE_STAGE_IQ3_GRID()
    const u32 row0 = (blockIdx.x * blockDim.y + threadIdx.y) * 4u;
    const u32 head = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (row0 >= out_dim || head >= n_heads) return;
    const u32 valid_rows = (out_dim - row0 < 4u) ? (out_dim - row0) : 4u;
    const u32 nb = in_dim / 256u;
    const u64 row_bytes = (u64)nb * 98ull;
    const u64 y_row_bytes = (u64)(in_dim / 32u) * 36ull;
    const u8* w_base = moe_pin_ro_ptr(weights) + (u64)head * head_stride_bytes
                     + (u64)row0 * row_bytes;
    const u8* y_row = moe_pin_ro_ptr(y_q8_1) + (u64)head * y_row_bytes;
    float acc[4];
    moe_dot_iq3_xxs_k1_rows<4>(w_base, row_bytes, sm_iq3_grid, y_row, nb, lane, valid_rows, acc);
    moe_head_gemv_k1_store(acc, output, head, out_dim, row0, valid_rows, lane);
}

// ============================================================================================
// (B) Universal `IeeeInt8Tile` (`ieee-int8-tile@v1`) v2 Hardware `INT8 x INT8 -> INT32`
//     `64x64` (`K_STAGE = 4`, `block = (32, 8, 1)`, stride-36 `ds_load_b128`) Prefill GEMM:
//       - Dense: `fwe_glm_int8_tile_*`
//       - Per-Head MLA: `fwe_glm_head_int8_tile_*`
//       - Indirect 64-Col Expert-Bucketed MoE:
//           `fwe_glm_moe_build_tile_buckets` + `fwe_glm_moe_int8_tile_*`
// ============================================================================================

struct TileColMapDense {
    u32 col_cta;
    u32 n_cols;
    __device__ __forceinline__ u32 valid_count() const {
        if (col_cta >= n_cols) return 0u;
        const u32 rem = n_cols - col_cta;
        return (rem < 64u) ? rem : 64u;
    }
    __device__ __forceinline__ bool valid(u32 c_loc) const {
        return (col_cta + c_loc) < n_cols;
    }
    __device__ __forceinline__ u64 act_row(u32 c_loc) const {
        return (u64)(col_cta + c_loc);
    }
    __device__ __forceinline__ u64 out_col(u32 c_loc) const {
        return (u64)(col_cta + c_loc);
    }
};

struct TileColMapHead {
    u32 col_cta;
    u32 n_cols;
    u32 head;
    u32 n_heads;
    __device__ __forceinline__ u32 valid_count() const {
        if (col_cta >= n_cols) return 0u;
        const u32 rem = n_cols - col_cta;
        return (rem < 64u) ? rem : 64u;
    }
    __device__ __forceinline__ bool valid(u32 c_loc) const {
        return (col_cta + c_loc) < n_cols;
    }
    __device__ __forceinline__ u64 act_row(u32 c_loc) const {
        return (u64)(col_cta + c_loc) * (u64)n_heads + (u64)head;
    }
    __device__ __forceinline__ u64 out_col(u32 c_loc) const {
        return (u64)(col_cta + c_loc) * (u64)n_heads + (u64)head;
    }
};

struct TileColMapBucket {
    const u32* sm_act_idx;
    const u32* sm_pairs;
    u32 b_len;
    __device__ __forceinline__ u32 valid_count() const {
        return b_len;
    }
    __device__ __forceinline__ bool valid(u32 c_loc) const {
        return c_loc < b_len;
    }
    __device__ __forceinline__ u64 act_row(u32 c_loc) const {
        return (u64)sm_act_idx[c_loc];
    }
    __device__ __forceinline__ u64 out_col(u32 c_loc) const {
        return (u64)sm_pairs[c_loc];
    }
};

enum TileSumYMode {
    TILE_SUMY_NONE = 0,
    TILE_SUMY_32   = 1,
    TILE_SUMY_HALF = 2
};

template <int SUMY_MODE, typename ColMap>
__device__ __forceinline__ void tile_load_y_q8_1_4subblocks(
    const u8* __restrict__ y_q8_1,
    u64 y_row_bytes,
    ColMap col_map,
    u32 y_block_base,
    u32 ks_count,
    u32 tid_lin,
    int sm_y[64][36],
    float sm_dy[4][64],
    int sm_sumy0[4][64],
    int sm_sumy1[4][64],
    int sm_sumy32[4][64]
) {
    const u32 c_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;
    const bool col_valid = col_map.valid(c_loc);
    const u8* y_col_ptr = col_valid ? (y_q8_1 + col_map.act_row(c_loc) * y_row_bytes) : nullptr;

    #pragma unroll
    for (u32 ks = 0u; ks < 4u; ++ks) {
        int y0 = 0;
        int y1 = 0;
        if (col_valid && ks < ks_count) {
            const u8* yb = y_col_ptr + (u64)(y_block_base + ks) * 36ull;
            y0 = moe_load_i32_align4(yb + 4u + 8u * q_lane);
            y1 = moe_load_i32_align4(yb + 4u + 8u * q_lane + 4u);
            if (q_lane == 0u) {
                sm_dy[ks][c_loc] = moe_f16_le(yb);
            }
        } else if (q_lane == 0u) {
            sm_dy[ks][c_loc] = 0.0f;
        }
        sm_y[c_loc][ks * 8u + 2u * q_lane + 0u] = y0;
        sm_y[c_loc][ks * 8u + 2u * q_lane + 1u] = y1;
        if constexpr (SUMY_MODE != TILE_SUMY_NONE) {
            const int s8 = fwe_dp4a(0x01010101, y1, fwe_dp4a(0x01010101, y0, 0));
            const int s16 = s8 + fwe_shfl_xor_sync(FWE_FULL_MASK, s8, 1);
            if constexpr (SUMY_MODE == TILE_SUMY_32) {
                const int s32 = s16 + fwe_shfl_xor_sync(FWE_FULL_MASK, s16, 2);
                if (q_lane == 0u) {
                    sm_sumy32[ks][c_loc] = s32;
                }
            } else {
                if (q_lane == 0u) {
                    sm_sumy0[ks][c_loc] = s16;
                } else if (q_lane == 2u) {
                    sm_sumy1[ks][c_loc] = s16;
                }
            }
        } else {
            (void)sm_sumy0;
            (void)sm_sumy1;
            (void)sm_sumy32;
        }
    }
}

template <typename ColMap>
__device__ __forceinline__ void tile_store_16x16(
    const float acc[8],
    float* __restrict__ output,
    u32 row_tile,
    u32 wn_off,
    u32 out_dim,
    ColMap col_map,
    u32 lane
) {
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        const u32 r_out = row_tile + fwe_mma_c_row(lane, l);
        const u32 c_loc = wn_off + fwe_mma_c_col(lane, l);
        if (r_out < out_dim && col_map.valid(c_loc)) {
            output[col_map.out_col(c_loc) * (u64)out_dim + (u64)r_out] = acc[l];
        }
    }
}

template <typename ColMap>
__device__ __forceinline__ void tile_store_32x16(
    const float acc[2][8],
    float* __restrict__ output,
    u32 row_cta,
    u32 wm,
    u32 wn,
    u32 out_dim,
    ColMap col_map,
    u32 lane
) {
    if ((wn * 16u) >= col_map.valid_count()) return;
    #pragma unroll
    for (u32 m_sub = 0u; m_sub < 2u; ++m_sub) {
        const u32 r_tile = row_cta + wm * 32u + m_sub * 16u;
        if (r_tile < out_dim) {
            tile_store_16x16(acc[m_sub], output, r_tile, wn * 16u, out_dim, col_map, lane);
        }
    }
}

// ---------- Q8_0 core (`64x64`, `K_STAGE = 4`, static LDS = 20.00 KiB dense / 20.50 KiB MoE) ----------

template <typename ColMap>
__device__ __forceinline__ void tile_q8_0_core(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    ColMap col_map
) {
    alignas(16) __shared__ int sm_w[64][36];
    alignas(16) __shared__ int sm_y[64][36];
    __shared__ float sm_dw[4][64];
    __shared__ float sm_dy[4][64];

    const u32 lane = threadIdx.x;
    const u32 warp_id = threadIdx.y;
    const u32 tid_lin = warp_id * 32u + lane;
    const u32 wm = warp_id / 4u;
    const u32 wn = warp_id % 4u;
    const u32 row_cta = blockIdx.x * 64u;
    const u32 nb = in_dim / 32u;
    const u64 y_row_bytes = (u64)nb * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;
    const u32 r_gl = row_cta + r_loc;
    const bool row_valid = r_gl < out_dim;
    const u8* w_row_ptr = row_valid ? (weights + (u64)r_gl * (u64)nb * 34ull) : nullptr;
    const bool warp_active_n = (wn * 16u) < col_map.valid_count();

    u32 r_off[8];
    u32 c_col[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        r_off[l] = fwe_mma_c_row(lane, l);
        c_col[l] = wn * 16u + fwe_mma_c_col(lane, l);
    }

    float acc[2][8];
    #pragma unroll
    for (u32 m = 0u; m < 2u; ++m) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc[m][l] = 0.0f;
    }

    for (u32 b0 = 0u; b0 < nb; b0 += 4u) {
        const u32 ks_count = (nb - b0 < 4u) ? (nb - b0) : 4u;
        #pragma unroll
        for (u32 ks = 0u; ks < 4u; ++ks) {
            if (row_valid && ks < ks_count) {
                const u8* wb = w_row_ptr + (u64)(b0 + ks) * 34ull;
                const u64 w64 = fwe_load_u64_align2(wb + 2u + 8u * q_lane);
                sm_w[r_loc][ks * 8u + 2u * q_lane + 0u] = (int)(u32)(w64 & 0xffffffffull);
                sm_w[r_loc][ks * 8u + 2u * q_lane + 1u] = (int)(u32)(w64 >> 32u);
                if (q_lane == 0u) sm_dw[ks][r_loc] = moe_f16_le(wb);
            } else {
                sm_w[r_loc][ks * 8u + 2u * q_lane + 0u] = 0;
                sm_w[r_loc][ks * 8u + 2u * q_lane + 1u] = 0;
                if (q_lane == 0u) sm_dw[ks][r_loc] = 0.0f;
            }
        }
        tile_load_y_q8_1_4subblocks<TILE_SUMY_NONE>(
            y_q8_1, y_row_bytes, col_map, b0, ks_count, tid_lin,
            sm_y, sm_dy, nullptr, nullptr, nullptr
        );
        __syncthreads();

        if (warp_active_n) {
            for (u32 ks = 0u; ks < ks_count; ++ks) {
                float d8_reg[8];
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    d8_reg[l] = sm_dy[ks][c_col[l]];
                }
                #pragma unroll
                for (u32 m_sub = 0u; m_sub < 2u; ++m_sub) {
                    const u32 r_tile = wm * 32u + m_sub * 16u;
                    if (row_cta + r_tile < out_dim) {
                        int dots[8];
                        fwe_mma_i32_16x16x32_s8(
                            &sm_w[r_tile][ks * 8u], 36u,
                            &sm_y[wn * 16u][ks * 8u], 36u,
                            dots, lane
                        );
                        #pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            const u32 r = r_tile + r_off[l];
                            const float scale = fwe_ieee_mul_f32(sm_dw[ks][r], d8_reg[l]);
                            acc[m_sub][l] = fwe_fma_f32(scale, (float)dots[l], acc[m_sub][l]);
                        }
                    }
                }
            }
        }
        if (b0 + 4u < nb) __syncthreads();
    }

    tile_store_32x16(acc, output, row_cta, wm, wn, out_dim, col_map, lane);
}

// ---------- Q4_K / Q5_K core (`64x64`, `K_STAGE = 4`, static LDS = 21.00 KiB dense / 21.50 KiB MoE) ----------

template <u32 BLOCK_BYTES, u32 QS_OFF, bool HAS_HIGH, typename ColMap>
__device__ __forceinline__ void tile_q45_k_core(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    ColMap col_map
) {
    alignas(16) __shared__ int sm_w[64][36];
    alignas(16) __shared__ int sm_y[64][36];
    __shared__ float sm_d[64];
    __shared__ float sm_dmin[64];
    __shared__ float sm_dy[4][64];
    __shared__ u8 sm_sc[4][64];
    __shared__ u8 sm_m[4][64];
    __shared__ int sm_sumy32[4][64];

    const u32 lane = threadIdx.x;
    const u32 warp_id = threadIdx.y;
    const u32 tid_lin = warp_id * 32u + lane;
    const u32 wm = warp_id / 4u;
    const u32 wn = warp_id % 4u;
    const u32 row_cta = blockIdx.x * 64u;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;
    const u32 r_gl = row_cta + r_loc;
    const bool warp_active_n = (wn * 16u) < col_map.valid_count();

    u32 r_off[8];
    u32 c_col[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        r_off[l] = fwe_mma_c_row(lane, l);
        c_col[l] = wn * 16u + fwe_mma_c_col(lane, l);
    }

    float acc[2][8];
    #pragma unroll
    for (u32 m = 0u; m < 2u; ++m) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc[m][l] = 0.0f;
    }

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        const u8* wb = (r_gl < out_dim)
            ? (weights + ((u64)r_gl * (u64)nb + (u64)kbx) * (u64)BLOCK_BYTES)
            : nullptr;

        u8 sc_all[8] = {};
        u8 m_all[8] = {};
        if (q_lane == 0u) {
            if (wb != nullptr) {
                const u32 dm_bits = fwe_load_u32_align4(wb);
                sm_d[r_loc] = fwe_f16_to_f32((u16)(dm_bits & 0xffffu));
                sm_dmin[r_loc] = fwe_f16_to_f32((u16)(dm_bits >> 16));
                const u32 w0 = fwe_load_u32_align4(wb + 4u);
                const u32 w1 = fwe_load_u32_align4(wb + 8u);
                const u32 w2 = fwe_load_u32_align4(wb + 12u);
                #pragma unroll
                for (u32 g = 0u; g < 4u; ++g) {
                    int sc_pair[2];
                    int m_pair[2];
                    moe_unpack_q45_k_scale_pair_words(g, w0, w1, w2, sc_pair, m_pair);
                    sc_all[2u * g + 0u] = (u8)sc_pair[0];
                    sc_all[2u * g + 1u] = (u8)sc_pair[1];
                    m_all[2u * g + 0u]  = (u8)m_pair[0];
                    m_all[2u * g + 1u]  = (u8)m_pair[1];
                }
            } else {
                sm_d[r_loc] = 0.0f;
                sm_dmin[r_loc] = 0.0f;
            }
        }
        float sumf_d[2][8];
        float sumf_m[2][8];
        #pragma unroll
        for (u32 m = 0u; m < 2u; ++m) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) { sumf_d[m][l] = 0.0f; sumf_m[m][l] = 0.0f; }
        }

        const u32 qh0_word = (HAS_HIGH && wb != nullptr)
            ? fwe_load_u32_align4(wb + 16u + 8u * q_lane)
            : 0u;
        const u32 qh1_word = (HAS_HIGH && wb != nullptr)
            ? fwe_load_u32_align4(wb + 16u + 8u * q_lane + 4u)
            : 0u;

        #pragma unroll
        for (u32 half = 0u; half < 2u; ++half) {
            if (wb != nullptr) {
                #pragma unroll
                for (u32 qg_loc = 0u; qg_loc < 2u; ++qg_loc) {
                    const u32 q_group = half * 2u + qg_loc;
                    const u8* qs_group = wb + QS_OFF + 32u * q_group;
                    const u32 qs0 = fwe_load_u32_align4(qs_group + 8u * q_lane);
                    const u32 qs1 = fwe_load_u32_align4(qs_group + 8u * q_lane + 4u);
                    #pragma unroll
                    for (u32 p = 0u; p < 2u; ++p) {
                        const u32 ks = 2u * qg_loc + p;
                        const u32 s = half * 4u + ks;
                        const u32 shift = 4u * p;
                        u32 w0 = (qs0 >> shift) & 0x0f0f0f0fu;
                        u32 w1 = (qs1 >> shift) & 0x0f0f0f0fu;
                        if constexpr (HAS_HIGH) {
                            w0 |= ((qh0_word >> s) & 0x01010101u) << 4;
                            w1 |= ((qh1_word >> s) & 0x01010101u) << 4;
                        }
                        sm_w[r_loc][ks * 8u + 2u * q_lane + 0u] = (int)w0;
                        sm_w[r_loc][ks * 8u + 2u * q_lane + 1u] = (int)w1;
                        if (q_lane == 0u) {
                            sm_sc[ks][r_loc] = sc_all[s];
                            sm_m[ks][r_loc] = m_all[s];
                        }
                    }
                }
            } else {
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 0u] = 0;
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 1u] = 0;
                    if (q_lane == 0u) {
                        sm_sc[ks][r_loc] = 0u;
                        sm_m[ks][r_loc] = 0u;
                    }
                }
            }
            tile_load_y_q8_1_4subblocks<TILE_SUMY_32>(
                y_q8_1, y_row_bytes, col_map, 8u * kbx + half * 4u, 4u, tid_lin,
                sm_y, sm_dy, nullptr, nullptr, sm_sumy32
            );
            __syncthreads();

            if (warp_active_n) {
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    float d8_reg[8];
                    int sumy_reg[8];
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        d8_reg[l] = sm_dy[ks][c_col[l]];
                        sumy_reg[l] = sm_sumy32[ks][c_col[l]];
                    }
                    #pragma unroll
                    for (u32 m_sub = 0u; m_sub < 2u; ++m_sub) {
                        const u32 r_tile = wm * 32u + m_sub * 16u;
                        if (row_cta + r_tile < out_dim) {
                            int dots[8];
                            fwe_mma_i32_16x16x32_s8(
                                &sm_w[r_tile][ks * 8u], 36u,
                                &sm_y[wn * 16u][ks * 8u], 36u,
                                dots, lane
                            );
                            #pragma unroll
                            for (int l = 0; l < 8; ++l) {
                                const u32 r = r_tile + r_off[l];
                                sumf_d[m_sub][l] = fwe_fma_f32(
                                    d8_reg[l], (float)(dots[l] * (int)sm_sc[ks][r]), sumf_d[m_sub][l]
                                );
                                sumf_m[m_sub][l] = fwe_fma_f32(
                                    d8_reg[l], (float)(sumy_reg[l] * (int)sm_m[ks][r]), sumf_m[m_sub][l]
                                );
                            }
                        }
                    }
                }
            }
            if (half == 0u) __syncthreads();
        }

        if (warp_active_n) {
            #pragma unroll
            for (u32 m_sub = 0u; m_sub < 2u; ++m_sub) {
                const u32 r_tile = wm * 32u + m_sub * 16u;
                if (row_cta + r_tile < out_dim) {
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        const u32 r = r_tile + r_off[l];
                        const float term_min = fwe_ieee_mul_f32(sm_dmin[r], sumf_m[m_sub][l]);
                        const float block_val = fwe_fma_f32(sm_d[r], sumf_d[m_sub][l], -term_min);
                        acc[m_sub][l] = fwe_ieee_add_f32(acc[m_sub][l], block_val);
                    }
                }
            }
        }
        if (kbx + 1u < nb) __syncthreads();
    }

    tile_store_32x16(acc, output, row_cta, wm, wn, out_dim, col_map, lane);
}

template <typename ColMap>
__device__ __forceinline__ void tile_q4_k_core(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    ColMap col_map
) {
    tile_q45_k_core<144u, 16u, false>(weights, y_q8_1, output, in_dim, out_dim, col_map);
}

template <typename ColMap>
__device__ __forceinline__ void tile_q5_k_core(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    ColMap col_map
) {
    tile_q45_k_core<176u, 48u, true>(weights, y_q8_1, output, in_dim, out_dim, col_map);
}

// ---------- Q2_K core (`64x64`, `K_STAGE = 4`, static LDS = 22.00 KiB dense / 22.50 KiB MoE) ----------

template <typename ColMap>
__device__ __forceinline__ void tile_q2_k_core(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    ColMap col_map
) {
    alignas(16) __shared__ int sm_w[64][36];
    alignas(16) __shared__ int sm_y[64][36];
    __shared__ float sm_d[64];
    __shared__ float sm_dmin[64];
    __shared__ float sm_dy[4][64];
    __shared__ u8 sm_m0[4][64];
    __shared__ u8 sm_m1[4][64];
    __shared__ int sm_sumy0[4][64];
    __shared__ int sm_sumy1[4][64];

    const u32 lane = threadIdx.x;
    const u32 warp_id = threadIdx.y;
    const u32 tid_lin = warp_id * 32u + lane;
    const u32 wm = warp_id / 4u;
    const u32 wn = warp_id % 4u;
    const u32 row_cta = blockIdx.x * 64u;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;
    const u32 sub16 = q_lane / 2u;
    const u32 r_gl = row_cta + r_loc;
    const bool warp_active_n = (wn * 16u) < col_map.valid_count();

    u32 r_off[8];
    u32 c_col[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        r_off[l] = fwe_mma_c_row(lane, l);
        c_col[l] = wn * 16u + fwe_mma_c_col(lane, l);
    }

    float acc[2][8];
    #pragma unroll
    for (u32 m = 0u; m < 2u; ++m) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc[m][l] = 0.0f;
    }

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        const u8* wb = (r_gl < out_dim)
            ? (weights + ((u64)r_gl * (u64)nb + (u64)kbx) * 84ull)
            : nullptr;
        if (q_lane == 0u) {
            if (wb != nullptr) {
                const u32 dm_bits = fwe_load_u32_align4(wb + 80u);
                sm_d[r_loc] = fwe_f16_to_f32((u16)(dm_bits & 0xffffu));
                sm_dmin[r_loc] = fwe_f16_to_f32((u16)(dm_bits >> 16));
            } else {
                sm_d[r_loc] = 0.0f;
                sm_dmin[r_loc] = 0.0f;
            }
        }
        float sumf_d[2][8];
        float sumf_m[2][8];
        #pragma unroll
        for (u32 m = 0u; m < 2u; ++m) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) { sumf_d[m][l] = 0.0f; sumf_m[m][l] = 0.0f; }
        }

        #pragma unroll
        for (u32 half = 0u; half < 2u; ++half) {
            if (wb != nullptr) {
                const u8* qs_half = wb + 16u + 32u * half;
                const u32 qs_lo = fwe_load_u32_align4(qs_half + 8u * q_lane);
                const u32 qs_hi = fwe_load_u32_align4(qs_half + 8u * q_lane + 4u);
                const u32 sc_w0 = fwe_load_u32_align4(wb + 8u * half);
                const u32 sc_w1 = fwe_load_u32_align4(wb + 8u * half + 4u);
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    const u32 shift = 2u * ks;
                    const u32 sc_w = (ks < 2u) ? sc_w0 : sc_w1;
                    const u32 base_sh = 16u * (ks & 1u);
                    const u8 sc_byte = (u8)((sc_w >> (base_sh + 8u * sub16)) & 0xffu);
                    const u32 sc = (u32)(sc_byte & 0x0fu);
                    const u32 q_lo = (qs_lo >> shift) & 0x03030303u;
                    const u32 q_hi = (qs_hi >> shift) & 0x03030303u;
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 0u] = (int)(q_lo * sc);
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 1u] = (int)(q_hi * sc);
                    if (q_lane == 0u) {
                        sm_m0[ks][r_loc] = (u8)(((sc_w >> base_sh) & 0xffu) >> 4);
                        sm_m1[ks][r_loc] = (u8)(((sc_w >> (base_sh + 8u)) & 0xffu) >> 4);
                    }
                }
            } else {
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 0u] = 0;
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 1u] = 0;
                    if (q_lane == 0u) {
                        sm_m0[ks][r_loc] = 0u;
                        sm_m1[ks][r_loc] = 0u;
                    }
                }
            }
            tile_load_y_q8_1_4subblocks<TILE_SUMY_HALF>(
                y_q8_1, y_row_bytes, col_map, 8u * kbx + half * 4u, 4u, tid_lin,
                sm_y, sm_dy, sm_sumy0, sm_sumy1, nullptr
            );
            __syncthreads();

            if (warp_active_n) {
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    float d8_reg[8];
                    int sumy0_reg[8];
                    int sumy1_reg[8];
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        d8_reg[l] = sm_dy[ks][c_col[l]];
                        sumy0_reg[l] = sm_sumy0[ks][c_col[l]];
                        sumy1_reg[l] = sm_sumy1[ks][c_col[l]];
                    }
                    #pragma unroll
                    for (u32 m_sub = 0u; m_sub < 2u; ++m_sub) {
                        const u32 r_tile = wm * 32u + m_sub * 16u;
                        if (row_cta + r_tile < out_dim) {
                            int dots[8];
                            fwe_mma_i32_16x16x32_s8(
                                &sm_w[r_tile][ks * 8u], 36u,
                                &sm_y[wn * 16u][ks * 8u], 36u,
                                dots, lane
                            );
                            #pragma unroll
                            for (int l = 0; l < 8; ++l) {
                                const u32 r = r_tile + r_off[l];
                                const int sum_m = (int)sm_m0[ks][r] * sumy0_reg[l]
                                                + (int)sm_m1[ks][r] * sumy1_reg[l];
                                sumf_d[m_sub][l] = fwe_fma_f32(
                                    d8_reg[l], (float)dots[l], sumf_d[m_sub][l]
                                );
                                sumf_m[m_sub][l] = fwe_fma_f32(
                                    d8_reg[l], (float)sum_m, sumf_m[m_sub][l]
                                );
                            }
                        }
                    }
                }
            }
            if (half == 0u) __syncthreads();
        }

        if (warp_active_n) {
            #pragma unroll
            for (u32 m_sub = 0u; m_sub < 2u; ++m_sub) {
                const u32 r_tile = wm * 32u + m_sub * 16u;
                if (row_cta + r_tile < out_dim) {
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        const u32 r = r_tile + r_off[l];
                        const float term_min = fwe_ieee_mul_f32(sm_dmin[r], sumf_m[m_sub][l]);
                        const float block_val = fwe_fma_f32(sm_d[r], sumf_d[m_sub][l], -term_min);
                        acc[m_sub][l] = fwe_ieee_add_f32(acc[m_sub][l], block_val);
                    }
                }
            }
        }
        if (kbx + 1u < nb) __syncthreads();
    }

    tile_store_32x16(acc, output, row_cta, wm, wn, out_dim, col_map, lane);
}

// ---------- Q3_K core (`64x64`, `K_STAGE = 4`, static LDS = 20.25 KiB dense / 20.75 KiB MoE) ----------

template <typename ColMap>
__device__ __forceinline__ void tile_q3_k_core(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    ColMap col_map
) {
    alignas(16) __shared__ int sm_w[64][36];
    alignas(16) __shared__ int sm_y[64][36];
    __shared__ float sm_d[64];
    __shared__ float sm_dy[4][64];
    __shared__ u8 sm_scales[64][16];

    const u32 lane = threadIdx.x;
    const u32 warp_id = threadIdx.y;
    const u32 tid_lin = warp_id * 32u + lane;
    const u32 wm = warp_id / 4u;
    const u32 wn = warp_id % 4u;
    const u32 row_cta = blockIdx.x * 64u;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;
    const u32 r_gl = row_cta + r_loc;
    const bool warp_active_n = (wn * 16u) < col_map.valid_count();

    u32 r_off[8];
    u32 c_col[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        r_off[l] = fwe_mma_c_row(lane, l);
        c_col[l] = wn * 16u + fwe_mma_c_col(lane, l);
    }

    float acc[2][8];
    #pragma unroll
    for (u32 m = 0u; m < 2u; ++m) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc[m][l] = 0.0f;
    }

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        const u8* wb = (r_gl < out_dim)
            ? (weights + ((u64)r_gl * (u64)nb + (u64)kbx) * 110ull)
            : nullptr;
        if (q_lane == 0u) {
            if (wb != nullptr) {
                sm_d[r_loc] = moe_f16_le(wb + 108);
                moe_unpack_q3_k_scales(wb + 96, sm_scales[r_loc]);
            } else {
                sm_d[r_loc] = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) sm_scales[r_loc][k] = 32u;
            }
        }
        float sumf[2][8];
        #pragma unroll
        for (u32 m = 0u; m < 2u; ++m) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) sumf[m][l] = 0.0f;
        }

        const u64 hm64 = (wb != nullptr) ? fwe_load_u64_align2(wb + 8u * q_lane) : 0ull;
        const u32 hm0 = (u32)(hm64 & 0xffffffffull);
        const u32 hm1 = (u32)(hm64 >> 32u);

        #pragma unroll
        for (u32 half = 0u; half < 2u; ++half) {
            if (wb != nullptr) {
                const u64 qs64 = fwe_load_u64_align2(wb + 32u + 32u * half + 8u * q_lane);
                const u32 qs0 = (u32)(qs64 & 0xffffffffull);
                const u32 qs1 = (u32)(qs64 >> 32u);
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    const u32 s = half * 4u + ks;
                    const u32 shift = 2u * ks;
                    const u32 lo0 = (qs0 >> shift) & 0x03030303u;
                    const u32 lo1 = (qs1 >> shift) & 0x03030303u;
                    const u32 neg0 = ((~(hm0 >> s)) & 0x01010101u) * 0xfcu;
                    const u32 neg1 = ((~(hm1 >> s)) & 0x01010101u) * 0xfcu;
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 0u] = (int)(lo0 | neg0);
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 1u] = (int)(lo1 | neg1);
                }
            } else {
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 0u] = 0;
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 1u] = 0;
                }
            }
            tile_load_y_q8_1_4subblocks<TILE_SUMY_NONE>(
                y_q8_1, y_row_bytes, col_map, 8u * kbx + half * 4u, 4u, tid_lin,
                sm_y, sm_dy, nullptr, nullptr, nullptr
            );
            __syncthreads();

            if (warp_active_n) {
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    const u32 s = half * 4u + ks;
                    float d8_reg[8];
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        d8_reg[l] = sm_dy[ks][c_col[l]];
                    }
                    #pragma unroll
                    for (u32 m_sub = 0u; m_sub < 2u; ++m_sub) {
                        const u32 r_tile = wm * 32u + m_sub * 16u;
                        if (row_cta + r_tile < out_dim) {
                            int dots_lo[8];
                            int dots_hi[8];
                            fwe_mma_i32_16x16x16_s8(
                                &sm_w[r_tile][ks * 8u + 0u], 36u,
                                &sm_y[wn * 16u][ks * 8u + 0u], 36u,
                                dots_lo, lane
                            );
                            fwe_mma_i32_16x16x16_s8(
                                &sm_w[r_tile][ks * 8u + 4u], 36u,
                                &sm_y[wn * 16u][ks * 8u + 4u], 36u,
                                dots_hi, lane
                            );
                            #pragma unroll
                            for (int l = 0; l < 8; ++l) {
                                const u32 r = r_tile + r_off[l];
                                const int sc0 = (int)sm_scales[r][2u * s + 0u] - 32;
                                const int sc1 = (int)sm_scales[r][2u * s + 1u] - 32;
                                const int isum = dots_lo[l] * sc0 + dots_hi[l] * sc1;
                                sumf[m_sub][l] = fwe_fma_f32(
                                    d8_reg[l], (float)isum, sumf[m_sub][l]
                                );
                            }
                        }
                    }
                }
            }
            if (half == 0u) __syncthreads();
        }

        if (warp_active_n) {
            #pragma unroll
            for (u32 m_sub = 0u; m_sub < 2u; ++m_sub) {
                const u32 r_tile = wm * 32u + m_sub * 16u;
                if (row_cta + r_tile < out_dim) {
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        const u32 r = r_tile + r_off[l];
                        acc[m_sub][l] = fwe_fma_f32(sm_d[r], sumf[m_sub][l], acc[m_sub][l]);
                    }
                }
            }
        }
        if (kbx + 1u < nb) __syncthreads();
    }

    tile_store_32x16(acc, output, row_cta, wm, wn, out_dim, col_map, lane);
}

// ---------- Q6_K core (`64x64`, `K_STAGE = 4`, static LDS = 19.75 KiB dense / 20.25 KiB MoE) ----------

template <typename ColMap>
__device__ __forceinline__ void tile_q6_k_core(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    ColMap col_map
) {
    alignas(16) __shared__ int sm_w[64][36];
    alignas(16) __shared__ int sm_y[64][36];
    __shared__ float sm_d[64];
    __shared__ float sm_dy[4][64];
    __shared__ i8 sm_sc0[4][64];
    __shared__ i8 sm_sc1[4][64];

    const u32 lane = threadIdx.x;
    const u32 warp_id = threadIdx.y;
    const u32 tid_lin = warp_id * 32u + lane;
    const u32 wm = warp_id / 4u;
    const u32 wn = warp_id % 4u;
    const u32 row_cta = blockIdx.x * 64u;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;
    const u32 r_gl = row_cta + r_loc;
    const bool warp_active_n = (wn * 16u) < col_map.valid_count();

    u32 r_off[8];
    u32 c_col[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        r_off[l] = fwe_mma_c_row(lane, l);
        c_col[l] = wn * 16u + fwe_mma_c_col(lane, l);
    }

    float acc[2][8];
    #pragma unroll
    for (u32 m = 0u; m < 2u; ++m) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc[m][l] = 0.0f;
    }

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        const u8* wb = (r_gl < out_dim)
            ? (weights + ((u64)r_gl * (u64)nb + (u64)kbx) * 210ull)
            : nullptr;
        if (q_lane == 0u) {
            sm_d[r_loc] = (wb != nullptr) ? moe_f16_le(wb + 208) : 0.0f;
        }
        float sumf[2][8];
        #pragma unroll
        for (u32 m = 0u; m < 2u; ++m) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) sumf[m][l] = 0.0f;
        }

        #pragma unroll
        for (u32 half = 0u; half < 2u; ++half) {
            if (wb != nullptr) {
                const u64 ql64_p0 = fwe_load_u64_align2(wb + 64u * half + 8u * q_lane);
                const u64 ql64_p1 = fwe_load_u64_align2(wb + 64u * half + 32u + 8u * q_lane);
                const u64 qh64 = fwe_load_u64_align2(wb + 128u + 32u * half + 8u * q_lane);
                const u32 ql0_p0 = (u32)(ql64_p0 & 0xffffffffull);
                const u32 ql1_p0 = (u32)(ql64_p0 >> 32u);
                const u32 ql0_p1 = (u32)(ql64_p1 & 0xffffffffull);
                const u32 ql1_p1 = (u32)(ql64_p1 >> 32u);
                const u32 qh0 = (u32)(qh64 & 0xffffffffull);
                const u32 qh1 = (u32)(qh64 >> 32u);
                const u64 sc64 = (q_lane == 0u) ? fwe_load_u64_align2(wb + 192u + 8u * half) : 0ull;
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    const u32 i = ks / 2u;
                    const u32 q_pair = ks % 2u;
                    const u32 ql_shift = 4u * i;
                    const u32 qh_shift = 2u * ks;
                    const u32 ql0 = (q_pair == 0u) ? ql0_p0 : ql0_p1;
                    const u32 ql1 = (q_pair == 0u) ? ql1_p0 : ql1_p1;
                    const u32 u0 =
                        ((ql0 >> ql_shift) & 0x0f0f0f0fu) | (((qh0 >> qh_shift) & 0x03030303u) << 4);
                    const u32 u1 =
                        ((ql1 >> ql_shift) & 0x0f0f0f0fu) | (((qh1 >> qh_shift) & 0x03030303u) << 4);
                    const u32 neg0 = (~u0) & 0x20202020u;
                    const u32 neg1 = (~u1) & 0x20202020u;
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 0u] =
                        (int)((u0 & 0x1f1f1f1fu) | neg0 | (neg0 << 1) | (neg0 << 2));
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 1u] =
                        (int)((u1 & 0x1f1f1f1fu) | neg1 | (neg1 << 1) | (neg1 << 2));
                    if (q_lane == 0u) {
                        sm_sc0[ks][r_loc] = (i8)(u8)((sc64 >> (16u * ks)) & 0xffull);
                        sm_sc1[ks][r_loc] = (i8)(u8)((sc64 >> (16u * ks + 8u)) & 0xffull);
                    }
                }
            } else {
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 0u] = 0;
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 1u] = 0;
                    if (q_lane == 0u) {
                        sm_sc0[ks][r_loc] = 0;
                        sm_sc1[ks][r_loc] = 0;
                    }
                }
            }
            tile_load_y_q8_1_4subblocks<TILE_SUMY_NONE>(
                y_q8_1, y_row_bytes, col_map, 8u * kbx + half * 4u, 4u, tid_lin,
                sm_y, sm_dy, nullptr, nullptr, nullptr
            );
            __syncthreads();

            if (warp_active_n) {
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    float d8_reg[8];
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        d8_reg[l] = sm_dy[ks][c_col[l]];
                    }
                    #pragma unroll
                    for (u32 m_sub = 0u; m_sub < 2u; ++m_sub) {
                        const u32 r_tile = wm * 32u + m_sub * 16u;
                        if (row_cta + r_tile < out_dim) {
                            int dots_lo[8];
                            int dots_hi[8];
                            fwe_mma_i32_16x16x16_s8(
                                &sm_w[r_tile][ks * 8u + 0u], 36u,
                                &sm_y[wn * 16u][ks * 8u + 0u], 36u,
                                dots_lo, lane
                            );
                            fwe_mma_i32_16x16x16_s8(
                                &sm_w[r_tile][ks * 8u + 4u], 36u,
                                &sm_y[wn * 16u][ks * 8u + 4u], 36u,
                                dots_hi, lane
                            );
                            #pragma unroll
                            for (int l = 0; l < 8; ++l) {
                                const u32 r = r_tile + r_off[l];
                                const int isum = dots_lo[l] * (int)sm_sc0[ks][r]
                                               + dots_hi[l] * (int)sm_sc1[ks][r];
                                sumf[m_sub][l] = fwe_fma_f32(
                                    d8_reg[l], (float)isum, sumf[m_sub][l]
                                );
                            }
                        }
                    }
                }
            }
            if (half == 0u) __syncthreads();
        }

        if (warp_active_n) {
            #pragma unroll
            for (u32 m_sub = 0u; m_sub < 2u; ++m_sub) {
                const u32 r_tile = wm * 32u + m_sub * 16u;
                if (row_cta + r_tile < out_dim) {
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        const u32 r = r_tile + r_off[l];
                        acc[m_sub][l] = fwe_fma_f32(sm_d[r], sumf[m_sub][l], acc[m_sub][l]);
                    }
                }
            }
        }
        if (kbx + 1u < nb) __syncthreads();
    }

    tile_store_32x16(acc, output, row_cta, wm, wn, out_dim, col_map, lane);
}

// ---------- IQ2_XS core (`64x64`, `K_STAGE = 4`, static LDS = 23.75 KiB dense / 24.25 KiB MoE) ----------

template <typename ColMap>
__device__ __forceinline__ void tile_iq2_xs_core(
    const u8* __restrict__ weights,
    const u64* __restrict__ iq2_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    ColMap col_map
) {
    alignas(16) __shared__ int sm_w[64][36];
    alignas(16) __shared__ int sm_y[64][36];
    __shared__ u64 sm_iq2_grid[512];
    __shared__ float sm_d[64];
    __shared__ float sm_dy[4][64];
    __shared__ u8 sm_ls0[4][64];
    __shared__ u8 sm_ls1[4][64];

    const u32 lane = threadIdx.x;
    const u32 warp_id = threadIdx.y;
    const u32 tid_lin = warp_id * 32u + lane;
    const u32 wm = warp_id / 4u;
    const u32 wn = warp_id % 4u;
    const u32 row_cta = blockIdx.x * 64u;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;
    const u32 r_gl = row_cta + r_loc;
    const bool warp_active_n = (wn * 16u) < col_map.valid_count();

    u32 r_off[8];
    u32 c_col[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        r_off[l] = fwe_mma_c_row(lane, l);
        c_col[l] = wn * 16u + fwe_mma_c_col(lane, l);
    }

    // Stage 4 KiB IQ2 grid once per CTA before entering the super-block loop.
    sm_iq2_grid[tid_lin] = fwe_ldg(iq2_grid + tid_lin);
    sm_iq2_grid[tid_lin + 256u] = fwe_ldg(iq2_grid + tid_lin + 256u);
    __syncthreads();

    float acc[2][8];
    #pragma unroll
    for (u32 m = 0u; m < 2u; ++m) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc[m][l] = 0.0f;
    }

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        const u8* wb = (r_gl < out_dim)
            ? (weights + ((u64)r_gl * (u64)nb + (u64)kbx) * 74ull)
            : nullptr;
        if (q_lane == 0u) {
            sm_d[r_loc] = (wb != nullptr) ? moe_f16_le(wb) : 0.0f;
        }

        float d_reg[2][8] = {};
        #pragma unroll
        for (u32 half = 0u; half < 2u; ++half) {
            if (wb != nullptr) {
                const u32 sc4 = (q_lane == 0u) ? fwe_load_u32_align2(wb + 66u + 4u * half) : 0u;
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    const u32 s = half * 4u + ks;
                    const u16 code = fwe_load_u16_align2(wb + 2u + 8u * s + 2u * q_lane);
                    const u64 grid = sm_iq2_grid[code & 511u];
                    const u8 signs = fwe_iq_signs_parity((u8)(code >> 9));
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 0u] =
                        fwe_apply_signs4((u32)(grid & 0xffffffffull), (u8)(signs & 0x0fu));
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 1u] =
                        fwe_apply_signs4((u32)(grid >> 32), (u8)(signs >> 4));
                    if (q_lane == 0u) {
                        const u8 sc_byte = (u8)((sc4 >> (8u * ks)) & 0xffu);
                        sm_ls0[ks][r_loc] = (u8)(2u * (u32)(sc_byte & 0x0fu) + 1u);
                        sm_ls1[ks][r_loc] = (u8)(2u * (u32)(sc_byte >> 4) + 1u);
                    }
                }
            } else {
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 0u] = 0;
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 1u] = 0;
                    if (q_lane == 0u) {
                        sm_ls0[ks][r_loc] = 0u;
                        sm_ls1[ks][r_loc] = 0u;
                    }
                }
            }
            tile_load_y_q8_1_4subblocks<TILE_SUMY_NONE>(
                y_q8_1, y_row_bytes, col_map, 8u * kbx + half * 4u, 4u, tid_lin,
                sm_y, sm_dy, nullptr, nullptr, nullptr
            );
            __syncthreads();

            if (warp_active_n) {
                if (half == 0u) {
                    #pragma unroll
                    for (u32 m_sub = 0u; m_sub < 2u; ++m_sub) {
                        const u32 r_tile = wm * 32u + m_sub * 16u;
                        #pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            d_reg[m_sub][l] = sm_d[r_tile + r_off[l]];
                        }
                    }
                }
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    float d8_reg[8];
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        d8_reg[l] = sm_dy[ks][c_col[l]];
                    }
                    #pragma unroll
                    for (u32 m_sub = 0u; m_sub < 2u; ++m_sub) {
                        const u32 r_tile = wm * 32u + m_sub * 16u;
                        if (row_cta + r_tile < out_dim) {
                            int dots_lo[8];
                            int dots_hi[8];
                            fwe_mma_i32_16x16x16_s8(
                                &sm_w[r_tile][ks * 8u + 0u], 36u,
                                &sm_y[wn * 16u][ks * 8u + 0u], 36u,
                                dots_lo, lane
                            );
                            fwe_mma_i32_16x16x16_s8(
                                &sm_w[r_tile][ks * 8u + 4u], 36u,
                                &sm_y[wn * 16u][ks * 8u + 4u], 36u,
                                dots_hi, lane
                            );
                            #pragma unroll
                            for (int l = 0; l < 8; ++l) {
                                const u32 r = r_tile + r_off[l];
                                const int isum = (int)sm_ls0[ks][r] * dots_lo[l]
                                               + (int)sm_ls1[ks][r] * dots_hi[l];
                                const float scale = fwe_ieee_mul_f32(
                                    fwe_ieee_mul_f32(d_reg[m_sub][l], d8_reg[l]), 0.125f
                                );
                                acc[m_sub][l] = fwe_fma_f32(scale, (float)isum, acc[m_sub][l]);
                            }
                        }
                    }
                }
            }
            if (half == 0u) __syncthreads();
        }
        if (kbx + 1u < nb) __syncthreads();
    }

    tile_store_32x16(acc, output, row_cta, wm, wn, out_dim, col_map, lane);
}

// ---------- IQ3_XXS core (`64x64`, `K_STAGE = 4`, static LDS = 20.50 KiB dense / 21.00 KiB MoE) ----------

template <typename ColMap>
__device__ __forceinline__ void tile_iq3_xxs_core(
    const u8* __restrict__ weights,
    const u32* __restrict__ iq3_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    ColMap col_map
) {
    alignas(16) __shared__ int sm_w[64][36];
    alignas(16) __shared__ int sm_y[64][36];
    __shared__ u32 sm_iq3_grid[256];
    __shared__ float sm_d[64];
    __shared__ float sm_dy[4][64];
    __shared__ u8 sm_ls[4][64];

    const u32 lane = threadIdx.x;
    const u32 warp_id = threadIdx.y;
    const u32 tid_lin = warp_id * 32u + lane;
    const u32 wm = warp_id / 4u;
    const u32 wn = warp_id % 4u;
    const u32 row_cta = blockIdx.x * 64u;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;
    const u32 r_gl = row_cta + r_loc;
    const bool warp_active_n = (wn * 16u) < col_map.valid_count();

    u32 r_off[8];
    u32 c_col[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        r_off[l] = fwe_mma_c_row(lane, l);
        c_col[l] = wn * 16u + fwe_mma_c_col(lane, l);
    }

    // Stage 1 KiB IQ3 grid once per CTA before entering the super-block loop.
    sm_iq3_grid[tid_lin] = fwe_ldg(iq3_grid + tid_lin);
    __syncthreads();

    float acc[2][8];
    #pragma unroll
    for (u32 m = 0u; m < 2u; ++m) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc[m][l] = 0.0f;
    }

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        const u8* wb = (r_gl < out_dim)
            ? (weights + ((u64)r_gl * (u64)nb + (u64)kbx) * 98ull)
            : nullptr;
        if (q_lane == 0u) {
            sm_d[r_loc] = (wb != nullptr) ? moe_f16_le(wb) : 0.0f;
        }

        float d_reg[2][8] = {};
        #pragma unroll
        for (u32 half = 0u; half < 2u; ++half) {
            if (wb != nullptr) {
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    const u32 s = half * 4u + ks;
                    const u16 qs16 = fwe_load_u16_align2(wb + 2u + 8u * s + 2u * q_lane);
                    const u32 aux32 = fwe_load_u32_align2(wb + 66u + 4u * s);
                    const u8 signs = fwe_iq_signs_parity((u8)((aux32 >> (7u * q_lane)) & 127u));
                    const u32 grid1 = sm_iq3_grid[qs16 & 0xffu];
                    const u32 grid2 = sm_iq3_grid[qs16 >> 8u];
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 0u] =
                        fwe_apply_signs4(grid1, (u8)(signs & 0x0fu));
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 1u] =
                        fwe_apply_signs4(grid2, (u8)(signs >> 4));
                    if (q_lane == 0u) {
                        sm_ls[ks][r_loc] = (u8)(2u * (aux32 >> 28) + 1u);
                    }
                }
            } else {
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 0u] = 0;
                    sm_w[r_loc][ks * 8u + 2u * q_lane + 1u] = 0;
                    if (q_lane == 0u) sm_ls[ks][r_loc] = 0u;
                }
            }
            tile_load_y_q8_1_4subblocks<TILE_SUMY_NONE>(
                y_q8_1, y_row_bytes, col_map, 8u * kbx + half * 4u, 4u, tid_lin,
                sm_y, sm_dy, nullptr, nullptr, nullptr
            );
            __syncthreads();

            if (warp_active_n) {
                if (half == 0u) {
                    #pragma unroll
                    for (u32 m_sub = 0u; m_sub < 2u; ++m_sub) {
                        const u32 r_tile = wm * 32u + m_sub * 16u;
                        #pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            d_reg[m_sub][l] = sm_d[r_tile + r_off[l]];
                        }
                    }
                }
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    float d8_reg[8];
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        d8_reg[l] = sm_dy[ks][c_col[l]];
                    }
                    #pragma unroll
                    for (u32 m_sub = 0u; m_sub < 2u; ++m_sub) {
                        const u32 r_tile = wm * 32u + m_sub * 16u;
                        if (row_cta + r_tile < out_dim) {
                            int dots[8];
                            fwe_mma_i32_16x16x32_s8(
                                &sm_w[r_tile][ks * 8u], 36u,
                                &sm_y[wn * 16u][ks * 8u], 36u,
                                dots, lane
                            );
                            #pragma unroll
                            for (int l = 0; l < 8; ++l) {
                                const u32 r = r_tile + r_off[l];
                                const int isum = (int)sm_ls[ks][r] * dots[l];
                                const float scale = fwe_ieee_mul_f32(
                                    fwe_ieee_mul_f32(d_reg[m_sub][l], d8_reg[l]), 0.25f
                                );
                                acc[m_sub][l] = fwe_fma_f32(scale, (float)isum, acc[m_sub][l]);
                            }
                        }
                    }
                }
            }
            if (half == 0u) __syncthreads();
        }
        if (kbx + 1u < nb) __syncthreads();
    }

    tile_store_32x16(acc, output, row_cta, wm, wn, out_dim, col_map, lane);
}

// ---------- IQ4_XS core (`64x64`, `K_STAGE = 4`, static LDS = 19.50 KiB dense / 20.00 KiB MoE) ----------

template <typename ColMap>
__device__ __forceinline__ void tile_iq4_xs_core(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    ColMap col_map
) {
    alignas(16) __shared__ int sm_w[64][36];
    alignas(16) __shared__ int sm_y[64][36];
    __shared__ float sm_d[64];
    __shared__ float sm_dy[4][64];
    __shared__ i8 sm_sub_scale[4][64];

    const u32 lane = threadIdx.x;
    const u32 warp_id = threadIdx.y;
    const u32 tid_lin = warp_id * 32u + lane;
    const u32 wm = warp_id / 4u;
    const u32 wn = warp_id % 4u;
    const u32 row_cta = blockIdx.x * 64u;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;
    const u32 r_gl = row_cta + r_loc;
    const bool warp_active_n = (wn * 16u) < col_map.valid_count();

    u32 r_off[8];
    u32 c_col[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        r_off[l] = fwe_mma_c_row(lane, l);
        c_col[l] = wn * 16u + fwe_mma_c_col(lane, l);
    }

    float acc[2][8];
    #pragma unroll
    for (u32 m = 0u; m < 2u; ++m) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc[m][l] = 0.0f;
    }

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        const u8* wb = (r_gl < out_dim)
            ? (weights + ((u64)r_gl * (u64)nb + (u64)kbx) * 136ull)
            : nullptr;
        u16 scales_h = 0u;
        u32 sc_l32 = 0u;
        if (q_lane == 0u) {
            if (wb != nullptr) {
                const u32 hdr0 = fwe_load_u32_align4(wb);
                sm_d[r_loc] = fwe_f16_to_f32((u16)(hdr0 & 0xffffu));
                scales_h = (u16)(hdr0 >> 16);
                sc_l32 = fwe_load_u32_align4(wb + 4u);
            } else {
                sm_d[r_loc] = 0.0f;
            }
        }

        float d_reg[2][8] = {};
        #pragma unroll
        for (u32 half = 0u; half < 2u; ++half) {
            if (wb != nullptr) {
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    const u32 s = half * 4u + ks;
                    const u32 q4 = fwe_load_u32_align4(wb + 8u + 16u * s + 4u * q_lane);
                    int w_lo;
                    int w_hi;
                    fwe_unpack_iq4nl_x8(q4, &w_lo, &w_hi);
                    sm_w[r_loc][ks * 8u + q_lane] = w_lo;
                    sm_w[r_loc][ks * 8u + 4u + q_lane] = w_hi;
                    if (q_lane == 0u) {
                        const int low = (int)((sc_l32 >> (4u * s)) & 0x0fu);
                        const int high = (int)((scales_h >> (2u * s)) & 0x03u);
                        sm_sub_scale[ks][r_loc] = (i8)((int)((u32)(low | (high << 4))) - 32);
                    }
                }
            } else {
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    sm_w[r_loc][ks * 8u + q_lane] = 0;
                    sm_w[r_loc][ks * 8u + 4u + q_lane] = 0;
                    if (q_lane == 0u) sm_sub_scale[ks][r_loc] = 0;
                }
            }
            tile_load_y_q8_1_4subblocks<TILE_SUMY_NONE>(
                y_q8_1, y_row_bytes, col_map, 8u * kbx + half * 4u, 4u, tid_lin,
                sm_y, sm_dy, nullptr, nullptr, nullptr
            );
            __syncthreads();

            if (warp_active_n) {
                if (half == 0u) {
                    #pragma unroll
                    for (u32 m_sub = 0u; m_sub < 2u; ++m_sub) {
                        const u32 r_tile = wm * 32u + m_sub * 16u;
                        #pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            d_reg[m_sub][l] = sm_d[r_tile + r_off[l]];
                        }
                    }
                }
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    float d8_reg[8];
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        d8_reg[l] = sm_dy[ks][c_col[l]];
                    }
                    #pragma unroll
                    for (u32 m_sub = 0u; m_sub < 2u; ++m_sub) {
                        const u32 r_tile = wm * 32u + m_sub * 16u;
                        if (row_cta + r_tile < out_dim) {
                            int dots[8];
                            fwe_mma_i32_16x16x32_s8(
                                &sm_w[r_tile][ks * 8u], 36u,
                                &sm_y[wn * 16u][ks * 8u], 36u,
                                dots, lane
                            );
                            #pragma unroll
                            for (int l = 0; l < 8; ++l) {
                                const u32 r = r_tile + r_off[l];
                                const int isum = (int)sm_sub_scale[ks][r] * dots[l];
                                const float scale = fwe_ieee_mul_f32(d_reg[m_sub][l], d8_reg[l]);
                                acc[m_sub][l] = fwe_fma_f32(scale, (float)isum, acc[m_sub][l]);
                            }
                        }
                    }
                }
            }
            if (half == 0u) __syncthreads();
        }
        if (kbx + 1u < nb) __syncthreads();
    }

    tile_store_32x16(acc, output, row_cta, wm, wn, out_dim, col_map, lane);
}

// ---------- (B1) Dense `IeeeInt8Tile` v2 Prefill GEMM (9 entry points) ----------
// Launch: grid = (ceil_div(out_dim, 64), ceil_div(n_cols, 64), 1), block = (32, 8, 1).

#define FWE_DENSE_TILE_ENTRY(NAME, CORE_FN) \
    extern "C" __global__ __launch_bounds__(256) void NAME( \
        const u8* __restrict__ weights, \
        const u8* __restrict__ y_q8_1, \
        float* __restrict__ output, \
        u32 in_dim, \
        u32 out_dim, \
        u32 n_cols \
    ) { \
        TileColMapDense col_map{blockIdx.y * 64u, n_cols}; \
        CORE_FN(weights, y_q8_1, output, in_dim, out_dim, col_map); \
    }

FWE_DENSE_TILE_ENTRY(fwe_glm_int8_tile_q8_0,   tile_q8_0_core)
FWE_DENSE_TILE_ENTRY(fwe_glm_int8_tile_q4_k,   tile_q4_k_core)
FWE_DENSE_TILE_ENTRY(fwe_glm_int8_tile_q5_k,   tile_q5_k_core)
FWE_DENSE_TILE_ENTRY(fwe_glm_int8_tile_q6_k,   tile_q6_k_core)
FWE_DENSE_TILE_ENTRY(fwe_glm_int8_tile_q2_k,   tile_q2_k_core)
FWE_DENSE_TILE_ENTRY(fwe_glm_int8_tile_q3_k,   tile_q3_k_core)
FWE_DENSE_TILE_ENTRY(fwe_glm_int8_tile_iq4_xs, tile_iq4_xs_core)

extern "C" __global__ __launch_bounds__(256) void fwe_glm_int8_tile_iq2_xs(
    const u8* __restrict__ weights,
    const u64* __restrict__ iq2_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols
) {
    TileColMapDense col_map{blockIdx.y * 64u, n_cols};
    tile_iq2_xs_core(weights, iq2_grid, y_q8_1, output, in_dim, out_dim, col_map);
}

extern "C" __global__ __launch_bounds__(256) void fwe_glm_int8_tile_iq3_xxs(
    const u8* __restrict__ weights,
    const u32* __restrict__ iq3_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols
) {
    TileColMapDense col_map{blockIdx.y * 64u, n_cols};
    tile_iq3_xxs_core(weights, iq3_grid, y_q8_1, output, in_dim, out_dim, col_map);
}

// ---------- (B2) Per-Head MLA `k_b`/`v_b` `IeeeInt8Tile` v2 Prefill GEMM (9 entry points) ----------
// Launch: grid = (ceil_div(out_dim, 64), ceil_div(n_cols, 64), n_heads), block = (32, 8, 1).

#define FWE_HEAD_TILE_ENTRY(NAME, CORE_FN) \
    extern "C" __global__ __launch_bounds__(256) void NAME( \
        const u8* __restrict__ weights, \
        const u8* __restrict__ y_q8_1, \
        float* __restrict__ output, \
        u64 head_stride_bytes, \
        u32 in_dim, \
        u32 out_dim, \
        u32 n_cols, \
        u32 n_heads \
    ) { \
        const u32 head = blockIdx.z; \
        if (head >= n_heads) return; \
        const u8* weights_h = moe_pin_ro_ptr(weights) + (u64)head * head_stride_bytes; \
        TileColMapHead col_map{blockIdx.y * 64u, n_cols, head, n_heads}; \
        CORE_FN(weights_h, moe_pin_ro_ptr(y_q8_1), output, in_dim, out_dim, col_map); \
    }

FWE_HEAD_TILE_ENTRY(fwe_glm_head_int8_tile_q8_0,   tile_q8_0_core)
FWE_HEAD_TILE_ENTRY(fwe_glm_head_int8_tile_q4_k,   tile_q4_k_core)
FWE_HEAD_TILE_ENTRY(fwe_glm_head_int8_tile_q5_k,   tile_q5_k_core)
FWE_HEAD_TILE_ENTRY(fwe_glm_head_int8_tile_q6_k,   tile_q6_k_core)
FWE_HEAD_TILE_ENTRY(fwe_glm_head_int8_tile_q2_k,   tile_q2_k_core)
FWE_HEAD_TILE_ENTRY(fwe_glm_head_int8_tile_q3_k,   tile_q3_k_core)
FWE_HEAD_TILE_ENTRY(fwe_glm_head_int8_tile_iq4_xs, tile_iq4_xs_core)

extern "C" __global__ __launch_bounds__(256) void fwe_glm_head_int8_tile_iq2_xs(
    const u8* __restrict__ weights,
    const u64* __restrict__ iq2_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u64 head_stride_bytes,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols,
    u32 n_heads
) {
    const u32 head = blockIdx.z;
    if (head >= n_heads) return;
    const u8* weights_h = moe_pin_ro_ptr(weights) + (u64)head * head_stride_bytes;
    TileColMapHead col_map{blockIdx.y * 64u, n_cols, head, n_heads};
    tile_iq2_xs_core(weights_h, iq2_grid, moe_pin_ro_ptr(y_q8_1), output, in_dim, out_dim, col_map);
}

extern "C" __global__ __launch_bounds__(256) void fwe_glm_head_int8_tile_iq3_xxs(
    const u8* __restrict__ weights,
    const u32* __restrict__ iq3_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u64 head_stride_bytes,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols,
    u32 n_heads
) {
    const u32 head = blockIdx.z;
    if (head >= n_heads) return;
    const u8* weights_h = moe_pin_ro_ptr(weights) + (u64)head * head_stride_bytes;
    TileColMapHead col_map{blockIdx.y * 64u, n_cols, head, n_heads};
    tile_iq3_xxs_core(weights_h, iq3_grid, moe_pin_ro_ptr(y_q8_1), output, in_dim, out_dim, col_map);
}

// ---------- (B3) Indirect 64-Col Expert-Bucketed MoE `IeeeInt8Tile` v2 Prefill GEMM ----------
// Bucket builder launch: grid = (1, 1, 1), block = (256, 1, 1). Supports `n_experts <= 512`.

extern "C" __global__ __launch_bounds__(256) void fwe_glm_moe_build_tile_buckets(
    const u32* __restrict__ slot_indices,
    u32* __restrict__ bucket_pairs,
    u32* __restrict__ tile_expert,
    u32* __restrict__ tile_start,
    u32* __restrict__ tile_count,
    u32* __restrict__ total_tiles_out,
    u32 n_pairs,
    u32 n_experts,
    u32 max_tiles
) {
    __shared__ u32 sm_counts[512];
    __shared__ u32 sm_offsets[513];
    __shared__ u32 sm_write_offs[512];
    __shared__ u32 sm_tile_offs[513];
    __shared__ u32 sm_warp_pair_totals[8];
    __shared__ u32 sm_warp_tile_totals[8];

    const u32 tid = threadIdx.y * blockDim.x + threadIdx.x;
    const u32 n_threads = blockDim.x * blockDim.y;
    const u32 ne = (n_experts <= 512u) ? n_experts : 512u;

    if (ne == 0u || n_pairs == 0u) {
        if (tid == 0u) *total_tiles_out = 0u;
        return;
    }

    for (u32 e = tid; e < ne; e += n_threads) {
        sm_counts[e] = 0u;
    }
    __syncthreads();

    for (u32 p = tid; p < n_pairs; p += n_threads) {
        const u32 e = slot_indices[p];
        if (e < ne) {
            atomicAdd(&sm_counts[e], 1u);
        }
    }
    __syncthreads();

    if (n_threads == 256u) {
        // Parallel 8-warp prefix sum over `ne <= 512` (2 experts/thread).
        const u32 warp = tid / 32u;
        const u32 lane = tid % 32u;
        const u32 e0 = 2u * tid;
        const u32 e1 = e0 + 1u;
        const u32 c0 = (e0 < ne) ? sm_counts[e0] : 0u;
        const u32 c1 = (e1 < ne) ? sm_counts[e1] : 0u;
        const u32 t0 = (c0 + 63u) / 64u;
        const u32 t1 = (c1 + 63u) / 64u;
        const u32 pc = c0 + c1;
        const u32 pt = t0 + t1;

        u32 scan_c = pc;
        u32 scan_t = pt;
        #pragma unroll
        for (u32 delta = 1u; delta < 32u; delta <<= 1u) {
            const int src = (lane >= delta) ? (int)(lane - delta) : 0;
            const u32 up_c = fwe_shfl_sync(FWE_FULL_MASK, scan_c, src);
            const u32 up_t = fwe_shfl_sync(FWE_FULL_MASK, scan_t, src);
            if (lane >= delta) {
                scan_c += up_c;
                scan_t += up_t;
            }
        }
        const u32 excl_c = scan_c - pc;
        const u32 excl_t = scan_t - pt;
        if (lane == 31u) {
            sm_warp_pair_totals[warp] = scan_c;
            sm_warp_tile_totals[warp] = scan_t;
        }
        __syncthreads();

        if (warp == 0u) {
            const u32 wc = (lane < 8u) ? sm_warp_pair_totals[lane] : 0u;
            const u32 wt = (lane < 8u) ? sm_warp_tile_totals[lane] : 0u;
            u32 wsc = wc;
            u32 wst = wt;
            #pragma unroll
            for (u32 delta = 1u; delta < 8u; delta <<= 1u) {
                const int src = (lane >= delta) ? (int)(lane - delta) : 0;
                const u32 up_c = fwe_shfl_sync(FWE_FULL_MASK, wsc, src);
                const u32 up_t = fwe_shfl_sync(FWE_FULL_MASK, wst, src);
                if (lane >= delta) {
                    wsc += up_c;
                    wst += up_t;
                }
            }
            if (lane < 8u) {
                sm_warp_pair_totals[lane] = wsc - wc;
                sm_warp_tile_totals[lane] = wst - wt;
            }
            if (lane == 7u) {
                sm_offsets[ne] = wsc;
                sm_tile_offs[ne] = wst;
                *total_tiles_out = (wst < max_tiles) ? wst : max_tiles;
            }
        }
        __syncthreads();

        const u32 base_c0 = sm_warp_pair_totals[warp] + excl_c;
        const u32 base_t0 = sm_warp_tile_totals[warp] + excl_t;
        if (e0 < ne) {
            sm_offsets[e0] = base_c0;
            sm_write_offs[e0] = base_c0;
            sm_tile_offs[e0] = base_t0;
        }
        if (e1 < ne) {
            sm_offsets[e1] = base_c0 + c0;
            sm_write_offs[e1] = base_c0 + c0;
            sm_tile_offs[e1] = base_t0 + t0;
        }
    } else {
        if (tid == 0u) {
            u32 pair_off = 0u;
            u32 tile_off = 0u;
            for (u32 e = 0u; e < ne; ++e) {
                const u32 cnt = sm_counts[e];
                sm_offsets[e] = pair_off;
                sm_write_offs[e] = pair_off;
                sm_tile_offs[e] = tile_off;
                pair_off += cnt;
                tile_off += (cnt + 63u) / 64u;
            }
            sm_offsets[ne] = pair_off;
            sm_tile_offs[ne] = tile_off;
            *total_tiles_out = (tile_off < max_tiles) ? tile_off : max_tiles;
        }
    }
    __syncthreads();

    for (u32 e = tid; e < ne; e += n_threads) {
        const u32 cnt = sm_counts[e];
        const u32 base_pair = sm_offsets[e];
        const u32 base_tile = sm_tile_offs[e];
        const u32 n_tiles_e = (cnt + 63u) / 64u;
        for (u32 t = 0u; t < n_tiles_e; ++t) {
            const u32 tile_idx = base_tile + t;
            if (tile_idx < max_tiles) {
                const u32 start = base_pair + t * 64u;
                const u32 rem = cnt - t * 64u;
                tile_expert[tile_idx] = e;
                tile_start[tile_idx] = start;
                tile_count[tile_idx] = (rem < 64u) ? rem : 64u;
            }
        }
    }

    // Parallel scatter into per-expert buckets (columns within a bucket are independent in
    // `tile_*_core`, preserving 0-bit output identity).
    for (u32 p = tid; p < n_pairs; p += n_threads) {
        const u32 e = slot_indices[p];
        if (e < ne) {
            const u32 dst = atomicAdd(&sm_write_offs[e], 1u);
            bucket_pairs[dst] = p;
        }
    }
}

// Indirect MoE tile launch: grid = (ceil_div(out_dim, 64), max_tiles, 1), block = (32, 8, 1).

#define FWE_MOE_TILE_PROLOGUE() \
    const u32 tile_id = blockIdx.y; \
    if (tile_id >= *total_tiles) return; \
    const u32 expert = tile_expert[tile_id]; \
    const u32 b_start = tile_start[tile_id]; \
    const u32 b_len_raw = tile_count[tile_id]; \
    const u32 b_len = (b_len_raw > 64u) ? 64u : b_len_raw; \
    if (b_len == 0u || (act_per_slot == 0u && top_k == 0u)) return; \
    __shared__ u32 sm_pairs[64]; \
    __shared__ u32 sm_act_idx[64]; \
    const u32 tid_lin = threadIdx.y * 32u + threadIdx.x; \
    if (tid_lin < 64u) { \
        if (tid_lin < b_len) { \
            const u32 pair = bucket_pairs[b_start + tid_lin]; \
            sm_pairs[tid_lin] = pair; \
            sm_act_idx[tid_lin] = (act_per_slot != 0u) ? pair : (pair / top_k); \
        } else { \
            sm_pairs[tid_lin] = 0u; \
            sm_act_idx[tid_lin] = 0u; \
        } \
    } \
    __syncthreads(); \
    const u8* weights_e = moe_pin_ro_ptr(weights) + (u64)expert * slot_stride_bytes; \
    const u8* y_pinned = moe_pin_ro_ptr(y_q8_1); \
    TileColMapBucket col_map{sm_act_idx, sm_pairs, b_len};

#define FWE_MOE_TILE_ENTRY(NAME, CORE_FN) \
    extern "C" __global__ __launch_bounds__(256) void NAME( \
        const u8* __restrict__ weights, \
        const u8* __restrict__ y_q8_1, \
        const u32* __restrict__ bucket_pairs, \
        const u32* __restrict__ tile_expert, \
        const u32* __restrict__ tile_start, \
        const u32* __restrict__ tile_count, \
        const u32* __restrict__ total_tiles, \
        float* __restrict__ output, \
        u64 slot_stride_bytes, \
        u32 in_dim, \
        u32 out_dim, \
        u32 top_k, \
        u32 act_per_slot \
    ) { \
        FWE_MOE_TILE_PROLOGUE() \
        CORE_FN(weights_e, y_pinned, output, in_dim, out_dim, col_map); \
    }

FWE_MOE_TILE_ENTRY(fwe_glm_moe_int8_tile_q8_0,   tile_q8_0_core)
FWE_MOE_TILE_ENTRY(fwe_glm_moe_int8_tile_q4_k,   tile_q4_k_core)
FWE_MOE_TILE_ENTRY(fwe_glm_moe_int8_tile_q5_k,   tile_q5_k_core)
FWE_MOE_TILE_ENTRY(fwe_glm_moe_int8_tile_q6_k,   tile_q6_k_core)
FWE_MOE_TILE_ENTRY(fwe_glm_moe_int8_tile_q2_k,   tile_q2_k_core)
FWE_MOE_TILE_ENTRY(fwe_glm_moe_int8_tile_q3_k,   tile_q3_k_core)
FWE_MOE_TILE_ENTRY(fwe_glm_moe_int8_tile_iq4_xs, tile_iq4_xs_core)

extern "C" __global__ __launch_bounds__(256) void fwe_glm_moe_int8_tile_iq2_xs(
    const u8* __restrict__ weights,
    const u64* __restrict__ iq2_grid,
    const u8* __restrict__ y_q8_1,
    const u32* __restrict__ bucket_pairs,
    const u32* __restrict__ tile_expert,
    const u32* __restrict__ tile_start,
    const u32* __restrict__ tile_count,
    const u32* __restrict__ total_tiles,
    float* __restrict__ output,
    u64 slot_stride_bytes,
    u32 in_dim,
    u32 out_dim,
    u32 top_k,
    u32 act_per_slot
) {
    FWE_MOE_TILE_PROLOGUE()
    tile_iq2_xs_core(weights_e, iq2_grid, y_pinned, output, in_dim, out_dim, col_map);
}

extern "C" __global__ __launch_bounds__(256) void fwe_glm_moe_int8_tile_iq3_xxs(
    const u8* __restrict__ weights,
    const u32* __restrict__ iq3_grid,
    const u8* __restrict__ y_q8_1,
    const u32* __restrict__ bucket_pairs,
    const u32* __restrict__ tile_expert,
    const u32* __restrict__ tile_start,
    const u32* __restrict__ tile_count,
    const u32* __restrict__ total_tiles,
    float* __restrict__ output,
    u64 slot_stride_bytes,
    u32 in_dim,
    u32 out_dim,
    u32 top_k,
    u32 act_per_slot
) {
    FWE_MOE_TILE_PROLOGUE()
    tile_iq3_xxs_core(weights_e, iq3_grid, y_pinned, output, in_dim, out_dim, col_map);
}
