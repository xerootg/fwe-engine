// Shared CUDA/HIP device kernels for:
//   (A) Batch-invariant `IeeeLane32` (`ieee-lane32@v1`) one-warp MoE GEMV across all 9
//       `IeeeDotWeight` formats, supporting both contiguous 3D expert arenas
//       (`[in_dim, out_dim, n_experts]`) and `ExpertBank` slot-mapped host regions via
//       `weights + slot_indices[pair] * slot_stride_bytes`.
//   (B) Universal `IeeeInt8Tile` (`ieee-int8-tile@v1`) hardware `INT8 x INT8 -> INT32`
//       matrix-core prefill GEMM across all 9 `IeeeDotWeight` formats using vendor-neutral
//       `fwe_mma_i32_16x16x32_s8` / `fwe_mma_i32_16x16x16_s8` prelude primitives.

__device__ __forceinline__ u16 moe_load_u16_le(const u8* p) {
    return (u16)p[0] | ((u16)p[1] << 8);
}

__device__ __forceinline__ float moe_f16_le(const u8* p) {
    return fwe_f16_to_f32(moe_load_u16_le(p));
}

__device__ __forceinline__ u32 moe_load_u32_le(const u8* p) {
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}

__device__ __forceinline__ int moe_load_i32_le(const u8* p) {
    return (int)moe_load_u32_le(p);
}

__device__ __forceinline__ int moe_pack_i8x4(i8 b0, i8 b1, i8 b2, i8 b3) {
    return (int)((u32)(u8)b0 | ((u32)(u8)b1 << 8) | ((u32)(u8)b2 << 16) | ((u32)(u8)b3 << 24));
}

__device__ __constant__ i8 MOE_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ void moe_unpack_q3_k_scales(const u8* sc_raw, u8 scales[16]) {
    const u32 kmask1 = 0x03030303u;
    const u32 kmask2 = 0x0f0f0f0fu;
    const u32 a0 = moe_load_u32_le(sc_raw);
    const u32 a1 = moe_load_u32_le(sc_raw + 4);
    const u32 tmp = moe_load_u32_le(sc_raw + 8);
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

// ============================================================================================
// (A) Batch-Invariant `IeeeLane32` One-Warp MoE GEMV (All 9 `IeeeDotWeight` Formats)
//
// Launch geometry:
//   blockDim = (32, warps_per_block, 1)
//   gridDim  = (ceil_div(out_dim, warps_per_block), n_cols * top_k, 1)
//
// Each warp computes exactly one `(row, pair)` dot product where `pair = col * top_k + slot`,
// reading `expert_weights = weights + (u64)slot_indices[pair] * slot_stride_bytes` and
// `y_row = y_q8_1 + (u64)((act_per_slot != 0u) ? pair : (pair / top_k)) * y_row_bytes`.
// ============================================================================================

__device__ __forceinline__ float moe_dot_q8_0(
    const u8* __restrict__ row_ptr,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane
) {
    const u32 kbx0 = lane / 4u;
    const u32 elem_off = 8u * (lane % 4u);
    float acc = 0.0f;
    for (u32 kbx = kbx0; kbx < nb; kbx += 8u) {
        const u8* wb = row_ptr + (u64)kbx * 34ull;
        const u8* yb = y_row + (u64)kbx * 36ull;
        const int w0 = moe_load_i32_le(wb + 2u + elem_off);
        const int w1 = moe_load_i32_le(wb + 2u + elem_off + 4u);
        const int y0 = moe_load_i32_le(yb + 4u + elem_off);
        const int y1 = moe_load_i32_le(yb + 4u + elem_off + 4u);
        const int sumi = fwe_dp4a(w1, y1, fwe_dp4a(w0, y0, 0));
        const float scale = fwe_ieee_mul_f32(moe_f16_le(wb), moe_f16_le(yb));
        acc = fwe_fma_f32(scale, (float)sumi, acc);
    }
    return fwe_warp_reduce_sum_xor_f32(acc);
}

template <u32 BLOCK_BYTES, u32 QS_OFF, bool HAS_HIGH>
__device__ __forceinline__ float moe_dot_q45_k(
    const u8* __restrict__ row_ptr,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane
) {
    const u32 kbx0 = lane / 16u;
    const u32 t = lane % 16u;
    const u32 q_group = t / 4u;
    const u32 sub = 4u * (t % 4u);
    float acc = 0.0f;
    for (u32 kbx = kbx0; kbx < nb; kbx += 2u) {
        const u8* wb = row_ptr + (u64)kbx * BLOCK_BYTES;
        const float d = moe_f16_le(wb);
        const float dmin = moe_f16_le(wb + 2);
        const u8* scales = wb + 4;
        [[maybe_unused]] const u8* qh = wb + 16;
        const u8* qs_group = wb + QS_OFF + 32u * q_group;
        const u32 q4_h0 = moe_load_u32_le(qs_group + sub);
        const u32 q4_h1 = moe_load_u32_le(qs_group + 16u + sub);
        [[maybe_unused]] const u32 qh_h0 = HAS_HIGH ? moe_load_u32_le(qh + sub) : 0u;
        [[maybe_unused]] const u32 qh_h1 = HAS_HIGH ? moe_load_u32_le(qh + 16u + sub) : 0u;
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const u32 s = 2u * q_group + (u32)i;
            u8 sc;
            u8 m;
            fwe_get_scale_min_k4((int)s, scales, &sc, &m);
            const u8* yb = y_row + (u64)(8u * kbx + s) * 36ull;
            const float d8 = moe_f16_le(yb);
            const u32 shift = 4u * (u32)i;
            u32 w0 = (q4_h0 >> shift) & 0x0f0f0f0fu;
            u32 w1 = (q4_h1 >> shift) & 0x0f0f0f0fu;
            if constexpr (HAS_HIGH) {
                w0 |= ((qh_h0 >> s) & 0x01010101u) << 4;
                w1 |= ((qh_h1 >> s) & 0x01010101u) << 4;
            }
            const int y0 = moe_load_i32_le(yb + 4u + sub);
            const int y1 = moe_load_i32_le(yb + 20u + sub);
            const int dot1 = fwe_dp4a((int)w1, y1, fwe_dp4a((int)w0, y0, 0));
            const int dot2 = fwe_dp4a(0x01010101, y1, fwe_dp4a(0x01010101, y0, 0));
            sumf_d = fwe_fma_f32(d8, (float)(dot1 * (int)sc), sumf_d);
            sumf_m = fwe_fma_f32(d8, (float)(dot2 * (int)m), sumf_m);
        }
        const float term_min = fwe_ieee_mul_f32(dmin, sumf_m);
        acc = fwe_ieee_add_f32(acc, fwe_fma_f32(d, sumf_d, -term_min));
    }
    return fwe_warp_reduce_sum_xor_f32(acc);
}

__device__ __forceinline__ float moe_dot_q6_k(
    const u8* __restrict__ row_ptr,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane
) {
    const u32 kbx0 = lane / 16u;
    const u32 t = lane % 16u;
    const u32 half_128 = t / 8u;
    const u32 q_pair = (t % 8u) / 4u;
    const u32 sub8 = 8u * (t % 4u);
    const u32 bq8_offset = 4u * half_128 + q_pair;
    const u32 scale_offset = 8u * half_128 + 2u * q_pair + (sub8 / 16u);
    float acc = 0.0f;
    for (u32 kbx = kbx0; kbx < nb; kbx += 2u) {
        const u8* wb = row_ptr + (u64)kbx * 210ull;
        const u8* ql = wb + 64u * half_128 + 32u * q_pair + sub8;
        const u8* qh = wb + 128u + 32u * half_128 + sub8;
        const u8* scales = wb + 192;
        const float d = moe_f16_le(wb + 208);
        float sumf = 0.0f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int sc = (int)(i8)scales[scale_offset + 4u * (u32)i];
            const u8* yb = y_row + (u64)(8u * kbx + bq8_offset + 2u * (u32)i) * 36ull;
            const float d8 = moe_f16_le(yb);
            const u32 ql_shift = 4u * (u32)i;
            const u32 qh_shift = 2u * (2u * (u32)i + q_pair);
            i8 w8[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const u32 low = (ql[k] >> ql_shift) & 0x0fu;
                const u32 high = (qh[k] >> qh_shift) & 0x03u;
                w8[k] = (i8)((int)(low | (high << 4)) - 32);
            }
            const int w0 = moe_pack_i8x4(w8[0], w8[1], w8[2], w8[3]);
            const int w1 = moe_pack_i8x4(w8[4], w8[5], w8[6], w8[7]);
            const int y0 = moe_load_i32_le(yb + 4u + sub8);
            const int y1 = moe_load_i32_le(yb + 4u + sub8 + 4u);
            const int sumi = fwe_dp4a(w1, y1, fwe_dp4a(w0, y0, 0));
            sumf = fwe_fma_f32(d8, (float)(sumi * sc), sumf);
        }
        acc = fwe_fma_f32(d, sumf, acc);
    }
    return fwe_warp_reduce_sum_xor_f32(acc);
}

__device__ __forceinline__ float moe_dot_q2_k(
    const u8* __restrict__ row_ptr,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    const u32 half_128 = t / 4u;
    const u32 sub8 = 8u * (t % 4u);
    const u32 sub16 = (t % 4u) / 2u;
    float acc = 0.0f;
    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        const u8* wb = row_ptr + (u64)kbx * 84ull;
        const u8* scales = wb;
        const u8* qs_half = wb + 16u + 32u * half_128;
        const u32 q_lo = moe_load_u32_le(qs_half + sub8);
        const u32 q_hi = moe_load_u32_le(qs_half + sub8 + 4u);
        const float d = moe_f16_le(wb + 80);
        const float dmin = moe_f16_le(wb + 82);
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u8* yb = y_row + (u64)(8u * kbx + 4u * half_128 + (u32)j) * 36ull;
            const float d8 = moe_f16_le(yb);
            const u8 sc_byte = scales[8u * half_128 + 2u * (u32)j + sub16];
            const int sc = (int)(sc_byte & 0x0fu);
            const int m = (int)(sc_byte >> 4);
            const u32 shift = 2u * (u32)j;
            const int w0 = (int)((q_lo >> shift) & 0x03030303u);
            const int w1 = (int)((q_hi >> shift) & 0x03030303u);
            const int y0 = moe_load_i32_le(yb + 4u + sub8);
            const int y1 = moe_load_i32_le(yb + 4u + sub8 + 4u);
            const int sumi_d = fwe_dp4a(w1, y1, fwe_dp4a(w0, y0, 0));
            const int sumi_m = fwe_dp4a(0x01010101, y1, fwe_dp4a(0x01010101, y0, 0));
            sumf_d = fwe_fma_f32(d8, (float)(sumi_d * sc), sumf_d);
            sumf_m = fwe_fma_f32(d8, (float)(sumi_m * m), sumf_m);
        }
        const float term_min = fwe_ieee_mul_f32(dmin, sumf_m);
        acc = fwe_ieee_add_f32(acc, fwe_fma_f32(d, sumf_d, -term_min));
    }
    return fwe_warp_reduce_sum_xor_f32(acc);
}

__device__ __forceinline__ float moe_dot_q3_k(
    const u8* __restrict__ row_ptr,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    const u32 half_128 = t / 4u;
    const u32 sub8 = 8u * (t % 4u);
    const u32 sub16 = (t % 4u) / 2u;
    float acc = 0.0f;
    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        const u8* wb = row_ptr + (u64)kbx * 110ull;
        const u8* hm = wb + sub8;
        const u8* qs_half = wb + 32u + 32u * half_128 + sub8;
        u8 scales[16];
        moe_unpack_q3_k_scales(wb + 96, scales);
        const float d = moe_f16_le(wb + 108);
        float sumf = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u8* yb = y_row + (u64)(8u * kbx + 4u * half_128 + (u32)j) * 36ull;
            const float d8 = moe_f16_le(yb);
            const int sc = (int)scales[8u * half_128 + 2u * (u32)j + sub16] - 32;
            const u32 shift = 2u * (u32)j;
            const u32 hbit = 4u * half_128 + (u32)j;
            i8 w8[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int low = (int)((qs_half[k] >> shift) & 0x03u);
                const int hsub = ((hm[k] >> hbit) & 0x01u) != 0u ? 0 : 4;
                w8[k] = (i8)(low - hsub);
            }
            const int w0 = moe_pack_i8x4(w8[0], w8[1], w8[2], w8[3]);
            const int w1 = moe_pack_i8x4(w8[4], w8[5], w8[6], w8[7]);
            const int y0 = moe_load_i32_le(yb + 4u + sub8);
            const int y1 = moe_load_i32_le(yb + 4u + sub8 + 4u);
            const int sumi = fwe_dp4a(w1, y1, fwe_dp4a(w0, y0, 0));
            sumf = fwe_fma_f32(d8, (float)(sumi * sc), sumf);
        }
        acc = fwe_fma_f32(d, sumf, acc);
    }
    return fwe_warp_reduce_sum_xor_f32(acc);
}

__device__ __forceinline__ float moe_dot_iq2_xs(
    const u8* __restrict__ row_ptr,
    const u64* __restrict__ iq2_grid,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    float acc = 0.0f;
    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        const u8* wb = row_ptr + (u64)kbx * 74ull;
        const float d = moe_f16_le(wb);
        const u8* codes = wb + 2u + 8u * t;
        const u8 sc_byte = wb[66u + t];
        const u8* yb = y_row + (u64)(8u * kbx + t) * 36ull;
        const float d8 = moe_f16_le(yb);
        int sumi0 = 0;
        int sumi1 = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const u16 code = moe_load_u16_le(codes + 2 * l);
            const u64 grid = iq2_grid[code & 511u];
            const u8 signs = fwe_iq_signs_parity((u8)(code >> 9));
            i8 w8[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const i8 g = (i8)((grid >> (8 * j)) & 0xffu);
                w8[j] = ((signs & (u8)(1u << j)) != 0u) ? (i8)(-g) : g;
            }
            const int w0 = moe_pack_i8x4(w8[0], w8[1], w8[2], w8[3]);
            const int w1 = moe_pack_i8x4(w8[4], w8[5], w8[6], w8[7]);
            const int y0 = moe_load_i32_le(yb + 4u + 8u * (u32)l);
            const int y1 = moe_load_i32_le(yb + 4u + 8u * (u32)l + 4u);
            const int gs = fwe_dp4a(w1, y1, fwe_dp4a(w0, y0, 0));
            if (l < 2) sumi0 += gs;
            else sumi1 += gs;
        }
        const int ls0 = 2 * (int)(sc_byte & 0x0fu) + 1;
        const int ls1 = 2 * (int)(sc_byte >> 4) + 1;
        const int isum = ls0 * sumi0 + ls1 * sumi1;
        const float scale = fwe_ieee_mul_f32(fwe_ieee_mul_f32(d, d8), 0.125f);
        acc = fwe_fma_f32(scale, (float)isum, acc);
    }
    return fwe_warp_reduce_sum_xor_f32(acc);
}

__device__ __forceinline__ float moe_dot_iq3_xxs(
    const u8* __restrict__ row_ptr,
    const u32* __restrict__ iq3_grid,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    float acc = 0.0f;
    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        const u8* wb = row_ptr + (u64)kbx * 98ull;
        const float d = moe_f16_le(wb);
        const u8* qs = wb + 2u + 8u * t;
        const u32 aux32 = moe_load_u32_le(wb + 66u + 4u * t);
        const u8* yb = y_row + (u64)(8u * kbx + t) * 36ull;
        const float d8 = moe_f16_le(yb);
        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const u8 signs = fwe_iq_signs_parity((u8)((aux32 >> (7 * l)) & 127u));
            const u32 grid1 = iq3_grid[qs[2 * l]];
            const u32 grid2 = iq3_grid[qs[2 * l + 1]];
            i8 w8[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const i8 g1 = (i8)((grid1 >> (8 * j)) & 0xffu);
                const i8 g2 = (i8)((grid2 >> (8 * j)) & 0xffu);
                w8[j] = ((signs & (u8)(1u << j)) != 0u) ? (i8)(-g1) : g1;
                w8[4 + j] = ((signs & (u8)(1u << (j + 4))) != 0u) ? (i8)(-g2) : g2;
            }
            const int w0 = moe_pack_i8x4(w8[0], w8[1], w8[2], w8[3]);
            const int w1 = moe_pack_i8x4(w8[4], w8[5], w8[6], w8[7]);
            const int y0 = moe_load_i32_le(yb + 4u + 8u * (u32)l);
            const int y1 = moe_load_i32_le(yb + 4u + 8u * (u32)l + 4u);
            sumi = fwe_dp4a(w1, y1, fwe_dp4a(w0, y0, sumi));
        }
        const int ls = 2 * (int)(aux32 >> 28) + 1;
        const int isum = ls * sumi;
        const float scale = fwe_ieee_mul_f32(fwe_ieee_mul_f32(d, d8), 0.25f);
        acc = fwe_fma_f32(scale, (float)isum, acc);
    }
    return fwe_warp_reduce_sum_xor_f32(acc);
}

__device__ __forceinline__ float moe_dot_iq4_xs(
    const u8* __restrict__ row_ptr,
    const u8* __restrict__ y_row,
    u32 nb,
    u32 lane
) {
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    float acc = 0.0f;
    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        const u8* wb = row_ptr + (u64)kbx * 136ull;
        const float d = moe_f16_le(wb);
        const u16 scales_h = moe_load_u16_le(wb + 2);
        const u8* scales_l = wb + 4;
        const u8* qs_sub = wb + 8u + 16u * t;
        const int low = ((t % 2u) == 0u)
            ? (int)(scales_l[t / 2u] & 0x0fu)
            : (int)(scales_l[t / 2u] >> 4);
        const int high = (int)((scales_h >> (2u * t)) & 0x03u);
        const int sub_scale = (int)((u32)(low | (high << 4))) - 32;
        const u8* yb = y_row + (u64)(8u * kbx + t) * 36ull;
        const float d8 = moe_f16_le(yb);
        int sumi = 0;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int w_lo = moe_pack_i8x4(
                MOE_KVALUES_IQ4NL[qs_sub[4 * g + 0] & 0x0fu],
                MOE_KVALUES_IQ4NL[qs_sub[4 * g + 1] & 0x0fu],
                MOE_KVALUES_IQ4NL[qs_sub[4 * g + 2] & 0x0fu],
                MOE_KVALUES_IQ4NL[qs_sub[4 * g + 3] & 0x0fu]
            );
            const int w_hi = moe_pack_i8x4(
                MOE_KVALUES_IQ4NL[qs_sub[4 * g + 0] >> 4],
                MOE_KVALUES_IQ4NL[qs_sub[4 * g + 1] >> 4],
                MOE_KVALUES_IQ4NL[qs_sub[4 * g + 2] >> 4],
                MOE_KVALUES_IQ4NL[qs_sub[4 * g + 3] >> 4]
            );
            const int y_lo = moe_load_i32_le(yb + 4u + 4u * (u32)g);
            const int y_hi = moe_load_i32_le(yb + 20u + 4u * (u32)g);
            sumi = fwe_dp4a(w_hi, y_hi, fwe_dp4a(w_lo, y_lo, sumi));
        }
        const int isum = sub_scale * sumi;
        const float scale = fwe_ieee_mul_f32(d, d8);
        acc = fwe_fma_f32(scale, (float)isum, acc);
    }
    return fwe_warp_reduce_sum_xor_f32(acc);
}

#define FWE_MOE_GEMV_ENTRY(NAME, BLOCK_ELEMS, BLOCK_BYTES, DOT_CALL) \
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
        const u8* row_ptr = weights + (u64)slot_idx * slot_stride_bytes \
                          + (u64)row * (u64)nb * (u64)(BLOCK_BYTES); \
        const u8* y_row = y_q8_1 + (u64)act_idx * y_row_bytes; \
        const float s = DOT_CALL; \
        if (lane == 0u) output[(u64)pair * (u64)out_dim + (u64)row] = s; \
    }

FWE_MOE_GEMV_ENTRY(fwe_glm_moe_gemv_q8_0,  32,  34, moe_dot_q8_0(row_ptr, y_row, nb, lane))
FWE_MOE_GEMV_ENTRY(fwe_glm_moe_gemv_q4_k, 256, 144, (moe_dot_q45_k<144u, 16u, false>(row_ptr, y_row, nb, lane)))
FWE_MOE_GEMV_ENTRY(fwe_glm_moe_gemv_q5_k, 256, 176, (moe_dot_q45_k<176u, 48u, true>(row_ptr, y_row, nb, lane)))
FWE_MOE_GEMV_ENTRY(fwe_glm_moe_gemv_q6_k, 256, 210, moe_dot_q6_k(row_ptr, y_row, nb, lane))
FWE_MOE_GEMV_ENTRY(fwe_glm_moe_gemv_q2_k, 256,  84, moe_dot_q2_k(row_ptr, y_row, nb, lane))
FWE_MOE_GEMV_ENTRY(fwe_glm_moe_gemv_q3_k, 256, 110, moe_dot_q3_k(row_ptr, y_row, nb, lane))
FWE_MOE_GEMV_ENTRY(fwe_glm_moe_gemv_iq4_xs, 256, 136, moe_dot_iq4_xs(row_ptr, y_row, nb, lane))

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
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 pair = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim || (u64)pair >= (u64)n_cols * (u64)top_k) return;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)(in_dim / 32u) * 36ull;
    const u32 slot_idx = slot_indices[pair];
    const u32 act_idx = (act_per_slot != 0u) ? pair : (pair / top_k);
    const u8* row_ptr = weights + (u64)slot_idx * slot_stride_bytes + (u64)row * (u64)nb * 74ull;
    const u8* y_row = y_q8_1 + (u64)act_idx * y_row_bytes;
    const float s = moe_dot_iq2_xs(row_ptr, iq2_grid, y_row, nb, lane);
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
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 pair = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim || (u64)pair >= (u64)n_cols * (u64)top_k) return;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)(in_dim / 32u) * 36ull;
    const u32 slot_idx = slot_indices[pair];
    const u32 act_idx = (act_per_slot != 0u) ? pair : (pair / top_k);
    const u8* row_ptr = weights + (u64)slot_idx * slot_stride_bytes + (u64)row * (u64)nb * 98ull;
    const u8* y_row = y_q8_1 + (u64)act_idx * y_row_bytes;
    const float s = moe_dot_iq3_xxs(row_ptr, iq3_grid, y_row, nb, lane);
    if (lane == 0u) output[(u64)pair * (u64)out_dim + (u64)row] = s;
}

// ============================================================================================
// (B) Universal `IeeeInt8Tile` (`ieee-int8-tile@v1`) Hardware `INT8 x INT8 -> INT32` Prefill
//     GEMM Across All 9 `IeeeDotWeight` Formats
//
// Launch geometry:
//   blockDim = (32, 4, 1)  (4 warps = 2 x 2 tiles of 16x16 = 32 rows x 32 cols per CTA)
//   gridDim  = (ceil_div(out_dim, 32u), ceil_div(n_cols, 32u), 1)
//
// Handles arbitrary `out_dim >= 1` and `n_cols >= 1` (edge tiles zero-padded in shared memory
// and masked on store). Output layout is column-major `[col * out_dim + row]`.
// ============================================================================================

template <bool NEED_SUMY>
__device__ __forceinline__ void tile_load_y_q8_1_subblock(
    const u8* __restrict__ y_q8_1,
    u64 y_row_bytes,
    u32 col_cta,
    u32 n_cols,
    u32 y_block_idx,
    u32 tid_lin,
    int sm_y[32][9],
    float sm_dy[32],
    int sm_sumy0[32],
    int sm_sumy1[32],
    int sm_sumy32[32]
) {
    const u32 c_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;
    const u32 c_gl = col_cta + c_loc;
    int y0 = 0;
    int y1 = 0;
    if (c_gl < n_cols) {
        const u8* yb = y_q8_1 + (u64)c_gl * y_row_bytes + (u64)y_block_idx * 36ull;
        y0 = moe_load_i32_le(yb + 4u + 8u * q_lane);
        y1 = moe_load_i32_le(yb + 4u + 8u * q_lane + 4u);
        if (q_lane == 0u) {
            sm_dy[c_loc] = moe_f16_le(yb);
        }
    } else if (q_lane == 0u) {
        sm_dy[c_loc] = 0.0f;
    }
    sm_y[c_loc][2u * q_lane + 0u] = y0;
    sm_y[c_loc][2u * q_lane + 1u] = y1;
    if constexpr (NEED_SUMY) {
        const int s8 = fwe_dp4a(0x01010101, y1, fwe_dp4a(0x01010101, y0, 0));
        const int s16 = s8 + fwe_shfl_xor_sync(FWE_FULL_MASK, s8, 1);
        const int s32 = s16 + fwe_shfl_xor_sync(FWE_FULL_MASK, s16, 2);
        if (q_lane == 0u) {
            sm_sumy0[c_loc] = s16;
            sm_sumy32[c_loc] = s32;
        } else if (q_lane == 2u) {
            sm_sumy1[c_loc] = s16;
        }
    } else {
        (void)sm_sumy0;
        (void)sm_sumy1;
        (void)sm_sumy32;
    }
}

__device__ __forceinline__ void tile_store_16x16(
    const float acc[8],
    float* __restrict__ output,
    u32 row_tile,
    u32 col_tile,
    u32 out_dim,
    u32 n_cols,
    u32 lane
) {
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        const u32 r_out = row_tile + fwe_mma_c_row(lane, l);
        const u32 c_out = col_tile + fwe_mma_c_col(lane, l);
        if (r_out < out_dim && c_out < n_cols) {
            output[(u64)c_out * (u64)out_dim + (u64)r_out] = acc[l];
        }
    }
}

// ---------- Q8_0 (`k = 32` full tile) ----------

extern "C" __global__ void fwe_glm_int8_tile_q8_0(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols
) {
    __shared__ int sm_w[32][9];
    __shared__ int sm_y[32][9];
    __shared__ float sm_dw[32];
    __shared__ float sm_dy[32];

    const u32 lane = threadIdx.x;
    const u32 warp_id = threadIdx.y;
    const u32 tid_lin = warp_id * 32u + lane;
    const u32 wm = warp_id / 2u;
    const u32 wn = warp_id % 2u;
    const u32 row_cta = blockIdx.x * 32u;
    const u32 col_cta = blockIdx.y * 32u;
    const u32 nb = in_dim / 32u;
    const u64 y_row_bytes = (u64)nb * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 b = 0u; b < nb; ++b) {
        const u32 r_gl = row_cta + r_loc;
        if (r_gl < out_dim) {
            const u8* wb = weights + ((u64)r_gl * (u64)nb + (u64)b) * 34ull;
            sm_w[r_loc][2u * q_lane + 0u] = moe_load_i32_le(wb + 2u + 8u * q_lane);
            sm_w[r_loc][2u * q_lane + 1u] = moe_load_i32_le(wb + 2u + 8u * q_lane + 4u);
            if (q_lane == 0u) sm_dw[r_loc] = moe_f16_le(wb);
        } else {
            sm_w[r_loc][2u * q_lane + 0u] = 0;
            sm_w[r_loc][2u * q_lane + 1u] = 0;
            if (q_lane == 0u) sm_dw[r_loc] = 0.0f;
        }
        tile_load_y_q8_1_subblock<false>(
            y_q8_1, y_row_bytes, col_cta, n_cols, b, tid_lin, sm_y, sm_dy, nullptr, nullptr, nullptr
        );
        __syncthreads();

        int dots[8];
        fwe_mma_i32_16x16x32_s8(&sm_w[wm * 16u][0], 9u, &sm_y[wn * 16u][0], 9u, dots, lane);
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const u32 r = wm * 16u + fwe_mma_c_row(lane, l);
            const u32 c = wn * 16u + fwe_mma_c_col(lane, l);
            const float scale = fwe_ieee_mul_f32(sm_dw[r], sm_dy[c]);
            acc[l] = fwe_fma_f32(scale, (float)dots[l], acc[l]);
        }
        __syncthreads();
    }

    tile_store_16x16(acc, output, row_cta + wm * 16u, col_cta + wn * 16u, out_dim, n_cols, lane);
}

// ---------- Q4_K / Q5_K (`k = 32` full tile) ----------

template <u32 BLOCK_BYTES, u32 QS_OFF, bool HAS_HIGH>
__device__ __forceinline__ void tile_q45_k_impl(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols
) {
    __shared__ int sm_w[32][9];
    __shared__ int sm_y[32][9];
    __shared__ float sm_d[32];
    __shared__ float sm_dmin[32];
    __shared__ float sm_dy[32];
    __shared__ int sm_sc[32];
    __shared__ int sm_m[32];
    __shared__ int sm_sumy0[32];
    __shared__ int sm_sumy1[32];
    __shared__ int sm_sumy32[32];

    const u32 lane = threadIdx.x;
    const u32 warp_id = threadIdx.y;
    const u32 tid_lin = warp_id * 32u + lane;
    const u32 wm = warp_id / 2u;
    const u32 wn = warp_id % 2u;
    const u32 row_cta = blockIdx.x * 32u;
    const u32 col_cta = blockIdx.y * 32u;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        const u32 r_gl = row_cta + r_loc;
        const u8* wb = (r_gl < out_dim)
            ? (weights + ((u64)r_gl * (u64)nb + (u64)kbx) * (u64)BLOCK_BYTES)
            : nullptr;
        if (q_lane == 0u) {
            if (wb != nullptr) {
                sm_d[r_loc] = moe_f16_le(wb);
                sm_dmin[r_loc] = moe_f16_le(wb + 2);
            } else {
                sm_d[r_loc] = 0.0f;
                sm_dmin[r_loc] = 0.0f;
            }
        }
        float sumf_d[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float sumf_m[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (u32 s = 0u; s < 8u; ++s) {
            if (wb != nullptr) {
                const u32 q_group = s / 2u;
                const u32 shift = 4u * (s % 2u);
                const u8* qs_group = wb + QS_OFF + 32u * q_group;
                u32 w0 = (moe_load_u32_le(qs_group + 8u * q_lane) >> shift) & 0x0f0f0f0fu;
                u32 w1 = (moe_load_u32_le(qs_group + 8u * q_lane + 4u) >> shift) & 0x0f0f0f0fu;
                if constexpr (HAS_HIGH) {
                    const u8* qh = wb + 16u;
                    w0 |= ((moe_load_u32_le(qh + 8u * q_lane) >> s) & 0x01010101u) << 4;
                    w1 |= ((moe_load_u32_le(qh + 8u * q_lane + 4u) >> s) & 0x01010101u) << 4;
                }
                sm_w[r_loc][2u * q_lane + 0u] = (int)w0;
                sm_w[r_loc][2u * q_lane + 1u] = (int)w1;
                if (q_lane == 0u) {
                    u8 sc;
                    u8 m;
                    fwe_get_scale_min_k4((int)s, wb + 4, &sc, &m);
                    sm_sc[r_loc] = (int)sc;
                    sm_m[r_loc] = (int)m;
                }
            } else {
                sm_w[r_loc][2u * q_lane + 0u] = 0;
                sm_w[r_loc][2u * q_lane + 1u] = 0;
                if (q_lane == 0u) {
                    sm_sc[r_loc] = 0;
                    sm_m[r_loc] = 0;
                }
            }
            tile_load_y_q8_1_subblock<true>(
                y_q8_1, y_row_bytes, col_cta, n_cols, 8u * kbx + s, tid_lin,
                sm_y, sm_dy, sm_sumy0, sm_sumy1, sm_sumy32
            );
            __syncthreads();

            int dots[8];
            fwe_mma_i32_16x16x32_s8(&sm_w[wm * 16u][0], 9u, &sm_y[wn * 16u][0], 9u, dots, lane);
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const u32 r = wm * 16u + fwe_mma_c_row(lane, l);
                const u32 c = wn * 16u + fwe_mma_c_col(lane, l);
                const float d8 = sm_dy[c];
                sumf_d[l] = fwe_fma_f32(d8, (float)(dots[l] * sm_sc[r]), sumf_d[l]);
                sumf_m[l] = fwe_fma_f32(d8, (float)(sm_sumy32[c] * sm_m[r]), sumf_m[l]);
            }
            if (s < 7u) __syncthreads();
        }
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const u32 r = wm * 16u + fwe_mma_c_row(lane, l);
            const float term_min = fwe_ieee_mul_f32(sm_dmin[r], sumf_m[l]);
            const float block_val = fwe_fma_f32(sm_d[r], sumf_d[l], -term_min);
            acc[l] = fwe_ieee_add_f32(acc[l], block_val);
        }
        __syncthreads();
    }

    tile_store_16x16(acc, output, row_cta + wm * 16u, col_cta + wn * 16u, out_dim, n_cols, lane);
}

extern "C" __global__ void fwe_glm_int8_tile_q4_k(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols
) {
    tile_q45_k_impl<144u, 16u, false>(weights, y_q8_1, output, in_dim, out_dim, n_cols);
}

extern "C" __global__ void fwe_glm_int8_tile_q5_k(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols
) {
    tile_q45_k_impl<176u, 48u, true>(weights, y_q8_1, output, in_dim, out_dim, n_cols);
}

// ---------- Q2_K (`k = 32` full tile via exact `wq * sc in [0, 45]` i8 pre-scaling) ----------

extern "C" __global__ void fwe_glm_int8_tile_q2_k(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols
) {
    __shared__ int sm_w[32][9];
    __shared__ int sm_y[32][9];
    __shared__ float sm_d[32];
    __shared__ float sm_dmin[32];
    __shared__ float sm_dy[32];
    __shared__ int sm_m0[32];
    __shared__ int sm_m1[32];
    __shared__ int sm_sumy0[32];
    __shared__ int sm_sumy1[32];
    __shared__ int sm_sumy32[32];

    const u32 lane = threadIdx.x;
    const u32 warp_id = threadIdx.y;
    const u32 tid_lin = warp_id * 32u + lane;
    const u32 wm = warp_id / 2u;
    const u32 wn = warp_id % 2u;
    const u32 row_cta = blockIdx.x * 32u;
    const u32 col_cta = blockIdx.y * 32u;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        const u32 r_gl = row_cta + r_loc;
        const u8* wb = (r_gl < out_dim)
            ? (weights + ((u64)r_gl * (u64)nb + (u64)kbx) * 84ull)
            : nullptr;
        if (q_lane == 0u) {
            if (wb != nullptr) {
                sm_d[r_loc] = moe_f16_le(wb + 80);
                sm_dmin[r_loc] = moe_f16_le(wb + 82);
            } else {
                sm_d[r_loc] = 0.0f;
                sm_dmin[r_loc] = 0.0f;
            }
        }
        float sumf_d[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float sumf_m[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (u32 s = 0u; s < 8u; ++s) {
            if (wb != nullptr) {
                const u32 half_128 = s / 4u;
                const u32 j = s % 4u;
                const u32 shift = 2u * j;
                const u8* qs_half = wb + 16u + 32u * half_128;
                const u32 sub16 = q_lane / 2u;
                const u8 sc_byte = wb[2u * s + sub16];
                const u32 sc = (u32)(sc_byte & 0x0fu);
                const u32 q_lo = (moe_load_u32_le(qs_half + 8u * q_lane) >> shift) & 0x03030303u;
                const u32 q_hi = (moe_load_u32_le(qs_half + 8u * q_lane + 4u) >> shift) & 0x03030303u;
                // Each byte of `q_lo`/`q_hi` is in `[0, 3]` and `sc in [0, 15]`, so multiplying
                // the packed word by `sc` produces exact per-byte values in `[0, 45]` with zero
                // inter-byte carry!
                sm_w[r_loc][2u * q_lane + 0u] = (int)(q_lo * sc);
                sm_w[r_loc][2u * q_lane + 1u] = (int)(q_hi * sc);
                if (q_lane == 0u) {
                    sm_m0[r_loc] = (int)(wb[2u * s] >> 4);
                    sm_m1[r_loc] = (int)(wb[2u * s + 1u] >> 4);
                }
            } else {
                sm_w[r_loc][2u * q_lane + 0u] = 0;
                sm_w[r_loc][2u * q_lane + 1u] = 0;
                if (q_lane == 0u) {
                    sm_m0[r_loc] = 0;
                    sm_m1[r_loc] = 0;
                }
            }
            tile_load_y_q8_1_subblock<true>(
                y_q8_1, y_row_bytes, col_cta, n_cols, 8u * kbx + s, tid_lin,
                sm_y, sm_dy, sm_sumy0, sm_sumy1, sm_sumy32
            );
            __syncthreads();

            int dots[8];
            fwe_mma_i32_16x16x32_s8(&sm_w[wm * 16u][0], 9u, &sm_y[wn * 16u][0], 9u, dots, lane);
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const u32 r = wm * 16u + fwe_mma_c_row(lane, l);
                const u32 c = wn * 16u + fwe_mma_c_col(lane, l);
                const float d8 = sm_dy[c];
                const int sum_m = sm_m0[r] * sm_sumy0[c] + sm_m1[r] * sm_sumy1[c];
                sumf_d[l] = fwe_fma_f32(d8, (float)dots[l], sumf_d[l]);
                sumf_m[l] = fwe_fma_f32(d8, (float)sum_m, sumf_m[l]);
            }
            if (s < 7u) __syncthreads();
        }
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const u32 r = wm * 16u + fwe_mma_c_row(lane, l);
            const float term_min = fwe_ieee_mul_f32(sm_dmin[r], sumf_m[l]);
            const float block_val = fwe_fma_f32(sm_d[r], sumf_d[l], -term_min);
            acc[l] = fwe_ieee_add_f32(acc[l], block_val);
        }
        __syncthreads();
    }

    tile_store_16x16(acc, output, row_cta + wm * 16u, col_cta + wn * 16u, out_dim, n_cols, lane);
}

// ---------- Q3_K (`2 x k = 16` sub-tiles) ----------

extern "C" __global__ void fwe_glm_int8_tile_q3_k(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols
) {
    __shared__ int sm_w[32][9];
    __shared__ int sm_y[32][9];
    __shared__ float sm_d[32];
    __shared__ float sm_dy[32];
    __shared__ u8 sm_scales[32][16];

    const u32 lane = threadIdx.x;
    const u32 warp_id = threadIdx.y;
    const u32 tid_lin = warp_id * 32u + lane;
    const u32 wm = warp_id / 2u;
    const u32 wn = warp_id % 2u;
    const u32 row_cta = blockIdx.x * 32u;
    const u32 col_cta = blockIdx.y * 32u;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        const u32 r_gl = row_cta + r_loc;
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
        float sumf[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (u32 s = 0u; s < 8u; ++s) {
            if (wb != nullptr) {
                const u32 half_128 = s / 4u;
                const u32 j = s % 4u;
                const u32 shift = 2u * j;
                const u8* hm = wb + 8u * q_lane;
                const u8* qs = wb + 32u + 32u * half_128 + 8u * q_lane;
                i8 w8[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int low = (int)((qs[k] >> shift) & 0x03u);
                    const int hsub = ((hm[k] >> s) & 0x01u) != 0u ? 0 : 4;
                    w8[k] = (i8)(low - hsub);
                }
                sm_w[r_loc][2u * q_lane + 0u] = moe_pack_i8x4(w8[0], w8[1], w8[2], w8[3]);
                sm_w[r_loc][2u * q_lane + 1u] = moe_pack_i8x4(w8[4], w8[5], w8[6], w8[7]);
            } else {
                sm_w[r_loc][2u * q_lane + 0u] = 0;
                sm_w[r_loc][2u * q_lane + 1u] = 0;
            }
            tile_load_y_q8_1_subblock<false>(
                y_q8_1, y_row_bytes, col_cta, n_cols, 8u * kbx + s, tid_lin,
                sm_y, sm_dy, nullptr, nullptr, nullptr
            );
            __syncthreads();

            int dots_lo[8];
            int dots_hi[8];
            fwe_mma_i32_16x16x16_s8(&sm_w[wm * 16u][0], 9u, &sm_y[wn * 16u][0], 9u, dots_lo, lane);
            fwe_mma_i32_16x16x16_s8(&sm_w[wm * 16u][4], 9u, &sm_y[wn * 16u][4], 9u, dots_hi, lane);
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const u32 r = wm * 16u + fwe_mma_c_row(lane, l);
                const u32 c = wn * 16u + fwe_mma_c_col(lane, l);
                const int sc0 = (int)sm_scales[r][2u * s + 0u] - 32;
                const int sc1 = (int)sm_scales[r][2u * s + 1u] - 32;
                const int isum = dots_lo[l] * sc0 + dots_hi[l] * sc1;
                sumf[l] = fwe_fma_f32(sm_dy[c], (float)isum, sumf[l]);
            }
            if (s < 7u) __syncthreads();
        }
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const u32 r = wm * 16u + fwe_mma_c_row(lane, l);
            acc[l] = fwe_fma_f32(sm_d[r], sumf[l], acc[l]);
        }
        __syncthreads();
    }

    tile_store_16x16(acc, output, row_cta + wm * 16u, col_cta + wn * 16u, out_dim, n_cols, lane);
}

// ---------- Q6_K (`2 x k = 16` sub-tiles) ----------

extern "C" __global__ void fwe_glm_int8_tile_q6_k(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols
) {
    __shared__ int sm_w[32][9];
    __shared__ int sm_y[32][9];
    __shared__ float sm_d[32];
    __shared__ float sm_dy[32];
    __shared__ int sm_sc0[32];
    __shared__ int sm_sc1[32];

    const u32 lane = threadIdx.x;
    const u32 warp_id = threadIdx.y;
    const u32 tid_lin = warp_id * 32u + lane;
    const u32 wm = warp_id / 2u;
    const u32 wn = warp_id % 2u;
    const u32 row_cta = blockIdx.x * 32u;
    const u32 col_cta = blockIdx.y * 32u;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        const u32 r_gl = row_cta + r_loc;
        const u8* wb = (r_gl < out_dim)
            ? (weights + ((u64)r_gl * (u64)nb + (u64)kbx) * 210ull)
            : nullptr;
        if (q_lane == 0u) {
            sm_d[r_loc] = (wb != nullptr) ? moe_f16_le(wb + 208) : 0.0f;
        }
        float sumf[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (u32 s = 0u; s < 8u; ++s) {
            if (wb != nullptr) {
                const u32 half_128 = s / 4u;
                const u32 i = (s % 4u) / 2u;
                const u32 q_pair = s % 2u;
                const u32 ql_shift = 4u * i;
                const u32 qh_shift = 2u * (s % 4u);
                const u8* ql = wb + 64u * half_128 + 32u * q_pair + 8u * q_lane;
                const u8* qh = wb + 128u + 32u * half_128 + 8u * q_lane;
                i8 w8[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const u32 low = (ql[k] >> ql_shift) & 0x0fu;
                    const u32 high = (qh[k] >> qh_shift) & 0x03u;
                    w8[k] = (i8)((int)(low | (high << 4)) - 32);
                }
                sm_w[r_loc][2u * q_lane + 0u] = moe_pack_i8x4(w8[0], w8[1], w8[2], w8[3]);
                sm_w[r_loc][2u * q_lane + 1u] = moe_pack_i8x4(w8[4], w8[5], w8[6], w8[7]);
                if (q_lane == 0u) {
                    sm_sc0[r_loc] = (int)(i8)wb[192u + 2u * s + 0u];
                    sm_sc1[r_loc] = (int)(i8)wb[192u + 2u * s + 1u];
                }
            } else {
                sm_w[r_loc][2u * q_lane + 0u] = 0;
                sm_w[r_loc][2u * q_lane + 1u] = 0;
                if (q_lane == 0u) {
                    sm_sc0[r_loc] = 0;
                    sm_sc1[r_loc] = 0;
                }
            }
            tile_load_y_q8_1_subblock<false>(
                y_q8_1, y_row_bytes, col_cta, n_cols, 8u * kbx + s, tid_lin,
                sm_y, sm_dy, nullptr, nullptr, nullptr
            );
            __syncthreads();

            int dots_lo[8];
            int dots_hi[8];
            fwe_mma_i32_16x16x16_s8(&sm_w[wm * 16u][0], 9u, &sm_y[wn * 16u][0], 9u, dots_lo, lane);
            fwe_mma_i32_16x16x16_s8(&sm_w[wm * 16u][4], 9u, &sm_y[wn * 16u][4], 9u, dots_hi, lane);
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const u32 r = wm * 16u + fwe_mma_c_row(lane, l);
                const u32 c = wn * 16u + fwe_mma_c_col(lane, l);
                const int isum = dots_lo[l] * sm_sc0[r] + dots_hi[l] * sm_sc1[r];
                sumf[l] = fwe_fma_f32(sm_dy[c], (float)isum, sumf[l]);
            }
            if (s < 7u) __syncthreads();
        }
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const u32 r = wm * 16u + fwe_mma_c_row(lane, l);
            acc[l] = fwe_fma_f32(sm_d[r], sumf[l], acc[l]);
        }
        __syncthreads();
    }

    tile_store_16x16(acc, output, row_cta + wm * 16u, col_cta + wn * 16u, out_dim, n_cols, lane);
}

// ---------- IQ2_XS (`2 x k = 16` sub-tiles) ----------

extern "C" __global__ void fwe_glm_int8_tile_iq2_xs(
    const u8* __restrict__ weights,
    const u64* __restrict__ iq2_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols
) {
    __shared__ int sm_w[32][9];
    __shared__ int sm_y[32][9];
    __shared__ float sm_d[32];
    __shared__ float sm_dy[32];
    __shared__ int sm_ls0[32];
    __shared__ int sm_ls1[32];

    const u32 lane = threadIdx.x;
    const u32 warp_id = threadIdx.y;
    const u32 tid_lin = warp_id * 32u + lane;
    const u32 wm = warp_id / 2u;
    const u32 wn = warp_id % 2u;
    const u32 row_cta = blockIdx.x * 32u;
    const u32 col_cta = blockIdx.y * 32u;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        const u32 r_gl = row_cta + r_loc;
        const u8* wb = (r_gl < out_dim)
            ? (weights + ((u64)r_gl * (u64)nb + (u64)kbx) * 74ull)
            : nullptr;
        if (q_lane == 0u) {
            sm_d[r_loc] = (wb != nullptr) ? moe_f16_le(wb) : 0.0f;
        }

        for (u32 s = 0u; s < 8u; ++s) {
            if (wb != nullptr) {
                const u16 code = moe_load_u16_le(wb + 2u + 8u * s + 2u * q_lane);
                const u64 grid = iq2_grid[code & 511u];
                const u8 signs = fwe_iq_signs_parity((u8)(code >> 9));
                i8 w8[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const i8 g = (i8)((grid >> (8 * j)) & 0xffu);
                    w8[j] = ((signs & (u8)(1u << j)) != 0u) ? (i8)(-g) : g;
                }
                sm_w[r_loc][2u * q_lane + 0u] = moe_pack_i8x4(w8[0], w8[1], w8[2], w8[3]);
                sm_w[r_loc][2u * q_lane + 1u] = moe_pack_i8x4(w8[4], w8[5], w8[6], w8[7]);
                if (q_lane == 0u) {
                    const u8 sc_byte = wb[66u + s];
                    sm_ls0[r_loc] = 2 * (int)(sc_byte & 0x0fu) + 1;
                    sm_ls1[r_loc] = 2 * (int)(sc_byte >> 4) + 1;
                }
            } else {
                sm_w[r_loc][2u * q_lane + 0u] = 0;
                sm_w[r_loc][2u * q_lane + 1u] = 0;
                if (q_lane == 0u) {
                    sm_ls0[r_loc] = 0;
                    sm_ls1[r_loc] = 0;
                }
            }
            tile_load_y_q8_1_subblock<false>(
                y_q8_1, y_row_bytes, col_cta, n_cols, 8u * kbx + s, tid_lin,
                sm_y, sm_dy, nullptr, nullptr, nullptr
            );
            __syncthreads();

            int dots_lo[8];
            int dots_hi[8];
            fwe_mma_i32_16x16x16_s8(&sm_w[wm * 16u][0], 9u, &sm_y[wn * 16u][0], 9u, dots_lo, lane);
            fwe_mma_i32_16x16x16_s8(&sm_w[wm * 16u][4], 9u, &sm_y[wn * 16u][4], 9u, dots_hi, lane);
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const u32 r = wm * 16u + fwe_mma_c_row(lane, l);
                const u32 c = wn * 16u + fwe_mma_c_col(lane, l);
                const int isum = sm_ls0[r] * dots_lo[l] + sm_ls1[r] * dots_hi[l];
                const float scale = fwe_ieee_mul_f32(fwe_ieee_mul_f32(sm_d[r], sm_dy[c]), 0.125f);
                acc[l] = fwe_fma_f32(scale, (float)isum, acc[l]);
            }
            __syncthreads();
        }
    }

    tile_store_16x16(acc, output, row_cta + wm * 16u, col_cta + wn * 16u, out_dim, n_cols, lane);
}

// ---------- IQ3_XXS (`k = 32` full tile) ----------

extern "C" __global__ void fwe_glm_int8_tile_iq3_xxs(
    const u8* __restrict__ weights,
    const u32* __restrict__ iq3_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols
) {
    __shared__ int sm_w[32][9];
    __shared__ int sm_y[32][9];
    __shared__ float sm_d[32];
    __shared__ float sm_dy[32];
    __shared__ int sm_ls[32];

    const u32 lane = threadIdx.x;
    const u32 warp_id = threadIdx.y;
    const u32 tid_lin = warp_id * 32u + lane;
    const u32 wm = warp_id / 2u;
    const u32 wn = warp_id % 2u;
    const u32 row_cta = blockIdx.x * 32u;
    const u32 col_cta = blockIdx.y * 32u;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        const u32 r_gl = row_cta + r_loc;
        const u8* wb = (r_gl < out_dim)
            ? (weights + ((u64)r_gl * (u64)nb + (u64)kbx) * 98ull)
            : nullptr;
        if (q_lane == 0u) {
            sm_d[r_loc] = (wb != nullptr) ? moe_f16_le(wb) : 0.0f;
        }

        for (u32 s = 0u; s < 8u; ++s) {
            if (wb != nullptr) {
                const u8* qs = wb + 2u + 8u * s;
                const u32 aux32 = moe_load_u32_le(wb + 66u + 4u * s);
                const u8 signs = fwe_iq_signs_parity((u8)((aux32 >> (7u * q_lane)) & 127u));
                const u32 grid1 = iq3_grid[qs[2u * q_lane]];
                const u32 grid2 = iq3_grid[qs[2u * q_lane + 1u]];
                i8 w8[8];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const i8 g1 = (i8)((grid1 >> (8 * j)) & 0xffu);
                    const i8 g2 = (i8)((grid2 >> (8 * j)) & 0xffu);
                    w8[j] = ((signs & (u8)(1u << j)) != 0u) ? (i8)(-g1) : g1;
                    w8[4 + j] = ((signs & (u8)(1u << (j + 4))) != 0u) ? (i8)(-g2) : g2;
                }
                sm_w[r_loc][2u * q_lane + 0u] = moe_pack_i8x4(w8[0], w8[1], w8[2], w8[3]);
                sm_w[r_loc][2u * q_lane + 1u] = moe_pack_i8x4(w8[4], w8[5], w8[6], w8[7]);
                if (q_lane == 0u) {
                    sm_ls[r_loc] = 2 * (int)(aux32 >> 28) + 1;
                }
            } else {
                sm_w[r_loc][2u * q_lane + 0u] = 0;
                sm_w[r_loc][2u * q_lane + 1u] = 0;
                if (q_lane == 0u) sm_ls[r_loc] = 0;
            }
            tile_load_y_q8_1_subblock<false>(
                y_q8_1, y_row_bytes, col_cta, n_cols, 8u * kbx + s, tid_lin,
                sm_y, sm_dy, nullptr, nullptr, nullptr
            );
            __syncthreads();

            int dots[8];
            fwe_mma_i32_16x16x32_s8(&sm_w[wm * 16u][0], 9u, &sm_y[wn * 16u][0], 9u, dots, lane);
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const u32 r = wm * 16u + fwe_mma_c_row(lane, l);
                const u32 c = wn * 16u + fwe_mma_c_col(lane, l);
                const int isum = sm_ls[r] * dots[l];
                const float scale = fwe_ieee_mul_f32(fwe_ieee_mul_f32(sm_d[r], sm_dy[c]), 0.25f);
                acc[l] = fwe_fma_f32(scale, (float)isum, acc[l]);
            }
            __syncthreads();
        }
    }

    tile_store_16x16(acc, output, row_cta + wm * 16u, col_cta + wn * 16u, out_dim, n_cols, lane);
}

// ---------- IQ4_XS (`k = 32` full tile) ----------

extern "C" __global__ void fwe_glm_int8_tile_iq4_xs(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols
) {
    __shared__ int sm_w[32][9];
    __shared__ int sm_y[32][9];
    __shared__ float sm_d[32];
    __shared__ float sm_dy[32];
    __shared__ int sm_sub_scale[32];

    const u32 lane = threadIdx.x;
    const u32 warp_id = threadIdx.y;
    const u32 tid_lin = warp_id * 32u + lane;
    const u32 wm = warp_id / 2u;
    const u32 wn = warp_id % 2u;
    const u32 row_cta = blockIdx.x * 32u;
    const u32 col_cta = blockIdx.y * 32u;
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        const u32 r_gl = row_cta + r_loc;
        const u8* wb = (r_gl < out_dim)
            ? (weights + ((u64)r_gl * (u64)nb + (u64)kbx) * 136ull)
            : nullptr;
        if (q_lane == 0u) {
            sm_d[r_loc] = (wb != nullptr) ? moe_f16_le(wb) : 0.0f;
        }

        for (u32 s = 0u; s < 8u; ++s) {
            if (wb != nullptr) {
                const u8* qs_sub = wb + 8u + 16u * s;
                const u32 byte_base = (8u * q_lane) & 15u;
                const bool use_hi = (q_lane >= 2u);
                i8 w8[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const u8 b = qs_sub[byte_base + (u32)k];
                    const u8 idx = use_hi ? (u8)(b >> 4) : (u8)(b & 0x0fu);
                    w8[k] = MOE_KVALUES_IQ4NL[idx];
                }
                sm_w[r_loc][2u * q_lane + 0u] = moe_pack_i8x4(w8[0], w8[1], w8[2], w8[3]);
                sm_w[r_loc][2u * q_lane + 1u] = moe_pack_i8x4(w8[4], w8[5], w8[6], w8[7]);
                if (q_lane == 0u) {
                    const u16 scales_h = moe_load_u16_le(wb + 2);
                    const u8* scales_l = wb + 4;
                    const int low = ((s % 2u) == 0u)
                        ? (int)(scales_l[s / 2u] & 0x0fu)
                        : (int)(scales_l[s / 2u] >> 4);
                    const int high = (int)((scales_h >> (2u * s)) & 0x03u);
                    sm_sub_scale[r_loc] = (int)((u32)(low | (high << 4))) - 32;
                }
            } else {
                sm_w[r_loc][2u * q_lane + 0u] = 0;
                sm_w[r_loc][2u * q_lane + 1u] = 0;
                if (q_lane == 0u) sm_sub_scale[r_loc] = 0;
            }
            tile_load_y_q8_1_subblock<false>(
                y_q8_1, y_row_bytes, col_cta, n_cols, 8u * kbx + s, tid_lin,
                sm_y, sm_dy, nullptr, nullptr, nullptr
            );
            __syncthreads();

            int dots[8];
            fwe_mma_i32_16x16x32_s8(&sm_w[wm * 16u][0], 9u, &sm_y[wn * 16u][0], 9u, dots, lane);
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const u32 r = wm * 16u + fwe_mma_c_row(lane, l);
                const u32 c = wn * 16u + fwe_mma_c_col(lane, l);
                const int isum = sm_sub_scale[r] * dots[l];
                const float scale = fwe_ieee_mul_f32(sm_d[r], sm_dy[c]);
                acc[l] = fwe_fma_f32(scale, (float)isum, acc[l]);
            }
            __syncthreads();
        }
    }

    tile_store_16x16(acc, output, row_cta + wm * 16u, col_cta + wn * 16u, out_dim, n_cols, lane);
}
