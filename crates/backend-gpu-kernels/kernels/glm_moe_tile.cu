// Shared CUDA/HIP device kernels for:
//   (A) Batch-invariant `IeeeLane32` (`ieee-lane32@v1`) one-warp MoE GEMV, fused gate+up MoE GEMV,
//       and multi-column per-head MLA GEMV across all 9 `IeeeDotWeight` formats.
//   (B) Universal `IeeeInt8Tile` (`ieee-int8-tile@v1`) hardware `INT8 x INT8 -> INT32`
//       matrix-core prefill GEMM (dense, per-head MLA, and indirect expert-bucketed MoE) across
//       all 9 `IeeeDotWeight` formats using vendor-neutral `fwe_mma_i32_16x16x32_s8` /
//       `fwe_mma_i32_16x16x16_s8` prelude primitives.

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

// Every quantized weight block format (`34, 144, 176, 210, 84, 110, 74, 98, 136` bytes), every
// GGUF tensor (`32`-byte aligned), every `.k3xs` bank sub-tensor offset, every `Q8_1` activation
// block (`36` bytes), and every `f16` / `u16` / `u32` field offset inside those blocks is at least
// `2`-byte aligned. Avoid `ptrtoint` (`(u64)p`) here so AMDGPU's LLVM `AMDGPUAttributor` can prove
// read-only pointer arguments never escape and emit `.actual_access: "read_only"` in the code
// object metadata (required for zero-copy `hipHostRegister` GTT weight shards and `ExpertBank`).
__device__ __forceinline__ u16 moe_load_u16_le(const u8* p) {
#if defined(__CUDACC_RTC__) || defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return fwe_ldg((const u16*)p);
#else
    return (u16)p[0] | ((u16)p[1] << 8);
#endif
}

__device__ __forceinline__ float moe_f16_le(const u8* p) {
    return fwe_f16_to_f32(moe_load_u16_le(p));
}

__device__ __forceinline__ u32 moe_load_u32_le(const u8* p) {
#if defined(__CUDACC_RTC__) || defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return (u32)fwe_ldg((const u16*)p) | ((u32)fwe_ldg((const u16*)(p + 2u)) << 16);
#else
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
#endif
}

__device__ __forceinline__ int moe_load_i32_le(const u8* p) {
    return (int)moe_load_u32_le(p);
}

// Shared-memory little-endian readers (NEVER call `fwe_ldg` / `ld.global.nc` on `__shared__`
// addresses). Every staged weight row is 4-byte aligned via `TileWbRow`, so 4-byte-aligned
// offsets inside a staged block use `moe_smem_u32_le_aligned4`, while 2-byte-aligned offsets
// (`Q8_0` +2, `IQ3_XXS` +66) use `moe_smem_u32_le`.
__device__ __forceinline__ u16 moe_smem_u16_le(const u8* p) {
#if defined(__CUDACC_RTC__) || defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return *(const u16*)p;
#else
    return (u16)p[0] | ((u16)p[1] << 8);
#endif
}

__device__ __forceinline__ float moe_smem_f16_le(const u8* p) {
    return fwe_f16_to_f32(moe_smem_u16_le(p));
}

__device__ __forceinline__ u32 moe_smem_u32_le_aligned4(const u8* p) {
#if defined(__CUDACC_RTC__) || defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return *(const u32*)p;
#else
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
#endif
}

__device__ __forceinline__ u32 moe_smem_u32_le(const u8* p) {
#if defined(__CUDACC_RTC__) || defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const u16* p16 = (const u16*)p;
    return (u32)p16[0] | ((u32)p16[1] << 16);
#else
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
#endif
}

__device__ __forceinline__ void moe_unpack_q3_k_scales_smem(const u8* sc_raw, u8 scales[16]) {
    const u32 kmask1 = 0x03030303u;
    const u32 kmask2 = 0x0f0f0f0fu;
    const u32 a0 = moe_smem_u32_le_aligned4(sc_raw);
    const u32 a1 = moe_smem_u32_le_aligned4(sc_raw + 4);
    const u32 tmp = moe_smem_u32_le_aligned4(sc_raw + 8);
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

template <u32 BLOCK_BYTES>
struct TileWbStride {
    static constexpr u32 VALUE = (((BLOCK_BYTES + 3u) / 4u) | 1u) * 2u;
};

template <u32 STRIDE_U16>
struct alignas(4) TileWbRow {
    u16 data[STRIDE_U16];
};

// Cooperatively stages one super-block per row for all 32 CTA rows from global memory into
// 4-byte-aligned, odd-`u32`-strided shared memory (`sm_wb[32]`), eliminating wave-scattered DRAM
// reads and repeated per-sub-block L2/DRAM re-fetches across `s = 0..7`.
template <u32 BLOCK_BYTES, u32 STRIDE_U16>
__device__ __forceinline__ void tile_stage_weight_blocks(
    const u8* __restrict__ weights,
    u32 row_cta,
    u32 out_dim,
    u32 nb,
    u32 kbx,
    u32 warp_id,
    u32 lane,
    TileWbRow<STRIDE_U16> (&sm_wb)[32]
) {
    static_assert((BLOCK_BYTES & 1u) == 0u, "weight block byte size must be even");
    constexpr u32 N_U16 = BLOCK_BYTES / 2u;
    for (u32 r = warp_id; r < 32u; r += 4u) {
        const u32 r_gl = row_cta + r;
        if (r_gl < out_dim) {
            const u8* wb_g = weights + ((u64)r_gl * (u64)nb + (u64)kbx) * (u64)BLOCK_BYTES;
            for (u32 i = lane; i < N_U16; i += 32u) {
                sm_wb[r].data[i] = moe_load_u16_le(wb_g + 2u * i);
            }
        }
    }
}

__device__ __forceinline__ int moe_pack_i8x4(i8 b0, i8 b1, i8 b2, i8 b3) {
    return (int)((u32)(u8)b0 | ((u32)(u8)b1 << 8) | ((u32)(u8)b2 << 16) | ((u32)(u8)b3 << 24));
}

__device__ __forceinline__ int moe_apply_signs4(u32 g4, u8 s4) {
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
// (A) Batch-Invariant `IeeeLane32` One-Warp MoE GEMV, Fused Gate+Up MoE GEMV, and Multi-Column
//     Per-Head MLA GEMV (All 9 `IeeeDotWeight` Formats)
// ============================================================================================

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
        const int w0 = moe_load_i32_le(wb + 2u + elem_off);
        const int w1 = moe_load_i32_le(wb + 2u + elem_off + 4u);
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* yb = y_base + (u64)c * y_col_stride + (u64)kbx * 36ull;
            const int y0 = moe_load_i32_le(yb + 4u + elem_off);
            const int y1 = moe_load_i32_le(yb + 4u + elem_off + 4u);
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
        const u32 dm_bits = moe_load_u32_le(wb);
        const float d = fwe_f16_to_f32((u16)(dm_bits & 0xffffu));
        const float dmin = fwe_f16_to_f32((u16)(dm_bits >> 16));
        const u8* scales = wb + 4;
        const u8* qs_group = wb + QS_OFF + 32u * q_group;
        const u32 q4_h0 = moe_load_u32_le(qs_group + sub);
        const u32 q4_h1 = moe_load_u32_le(qs_group + 16u + sub);
        const u32 qh_h0 = HAS_HIGH ? moe_load_u32_le(wb + 16u + sub) : 0u;
        const u32 qh_h1 = HAS_HIGH ? moe_load_u32_le(wb + 32u + sub) : 0u;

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
                const int y0 = moe_load_i32_le(yb + 4u + sub);
                const int y1 = moe_load_i32_le(yb + 20u + sub);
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

        const u32 ql0 = moe_load_u32_le(ql);
        const u32 ql1 = moe_load_u32_le(ql + 4u);
        const u32 qh0 = moe_load_u32_le(qh);
        const u32 qh1 = moe_load_u32_le(qh + 4u);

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
                const int y0 = moe_load_i32_le(yb + 4u + sub8);
                const int y1 = moe_load_i32_le(yb + 4u + sub8 + 4u);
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
        const u32 q_lo = moe_load_u32_le(qs_half + sub8);
        const u32 q_hi = moe_load_u32_le(qs_half + sub8 + 4u);
        const u32 dm_bits = moe_load_u32_le(wb + 80u);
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
                const int y0 = moe_load_i32_le(yb + 4u + sub8);
                const int y1 = moe_load_i32_le(yb + 4u + sub8 + 4u);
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
        const u8* hm = wb + sub8;
        const u8* qs_half = wb + 32u + 32u * half_128 + sub8;
        u8 scales[16];
        moe_unpack_q3_k_scales(wb + 96, scales);
        const float d = moe_f16_le(wb + 108);

        const u32 hm0 = moe_load_u32_le(hm);
        const u32 hm1 = moe_load_u32_le(hm + 4u);
        const u32 qs0 = moe_load_u32_le(qs_half);
        const u32 qs1 = moe_load_u32_le(qs_half + 4u);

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
                const int y0 = moe_load_i32_le(yb + 4u + sub8);
                const int y1 = moe_load_i32_le(yb + 4u + sub8 + 4u);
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
    const u64* __restrict__ iq2_grid,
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
        const u8* codes = wb + 2u + 8u * t;
        const u8 sc_byte = wb[66u + t];
        const int ls0 = 2 * (int)(sc_byte & 0x0fu) + 1;
        const int ls1 = 2 * (int)(sc_byte >> 4) + 1;

        int w0[4];
        int w1[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const u16 code = moe_load_u16_le(codes + 2u * (u32)l);
            const u64 grid = fwe_ldg(iq2_grid + (code & 511u));
            const u8 signs = fwe_iq_signs_parity((u8)(code >> 9));
            w0[l] = moe_apply_signs4((u32)(grid & 0xffffffffull), (u8)(signs & 0x0fu));
            w1[l] = moe_apply_signs4((u32)(grid >> 32), (u8)(signs >> 4));
        }

        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* yb = y_base + (u64)c * y_col_stride + (u64)(8u * kbx + t) * 36ull;
            const float d8 = moe_f16_le(yb);
            int sumi0 = fwe_dp4a(w0[0], moe_load_i32_le(yb + 4u), 0);
            sumi0 = fwe_dp4a(w1[0], moe_load_i32_le(yb + 8u), sumi0);
            sumi0 = fwe_dp4a(w0[1], moe_load_i32_le(yb + 12u), sumi0);
            sumi0 = fwe_dp4a(w1[1], moe_load_i32_le(yb + 16u), sumi0);
            int sumi1 = fwe_dp4a(w0[2], moe_load_i32_le(yb + 20u), 0);
            sumi1 = fwe_dp4a(w1[2], moe_load_i32_le(yb + 24u), sumi1);
            sumi1 = fwe_dp4a(w0[3], moe_load_i32_le(yb + 28u), sumi1);
            sumi1 = fwe_dp4a(w1[3], moe_load_i32_le(yb + 32u), sumi1);
            const int isum = ls0 * sumi0 + ls1 * sumi1;
            const float scale = fwe_ieee_mul_f32(fwe_ieee_mul_f32(d, d8), 0.125f);
            acc[c] = fwe_fma_f32(scale, (float)isum, acc[c]);
        }
    }
}

template <int K>
__device__ __forceinline__ void moe_dot_iq3_xxs_k(
    const u8* __restrict__ row_ptr,
    const u32* __restrict__ iq3_grid,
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
        const u8* qs = wb + 2u + 8u * t;
        const u32 aux32 = moe_load_u32_le(wb + 66u + 4u * t);
        const int ls = 2 * (int)(aux32 >> 28) + 1;

        int w0[4];
        int w1[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const u8 signs = fwe_iq_signs_parity((u8)((aux32 >> (7 * l)) & 127u));
            const u32 grid1 = fwe_ldg(iq3_grid + qs[2 * l]);
            const u32 grid2 = fwe_ldg(iq3_grid + qs[2 * l + 1]);
            w0[l] = moe_apply_signs4(grid1, (u8)(signs & 0x0fu));
            w1[l] = moe_apply_signs4(grid2, (u8)(signs >> 4));
        }

        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* yb = y_base + (u64)c * y_col_stride + (u64)(8u * kbx + t) * 36ull;
            const float d8 = moe_f16_le(yb);
            int sumi = 0;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int y0 = moe_load_i32_le(yb + 4u + 8u * (u32)l);
                const int y1 = moe_load_i32_le(yb + 8u + 8u * (u32)l);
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
        const u32 hdr0 = moe_load_u32_le(wb);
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
            const u32 q4 = moe_load_u32_le(qs_sub + 4u * (u32)g);
            const u32 b0 = q4 & 0xffu;
            const u32 b1 = (q4 >> 8) & 0xffu;
            const u32 b2 = (q4 >> 16) & 0xffu;
            const u32 b3 = (q4 >> 24) & 0xffu;
            w_lo[g] = moe_pack_i8x4(
                MOE_KVALUES_IQ4NL[b0 & 0x0fu],
                MOE_KVALUES_IQ4NL[b1 & 0x0fu],
                MOE_KVALUES_IQ4NL[b2 & 0x0fu],
                MOE_KVALUES_IQ4NL[b3 & 0x0fu]
            );
            w_hi[g] = moe_pack_i8x4(
                MOE_KVALUES_IQ4NL[b0 >> 4],
                MOE_KVALUES_IQ4NL[b1 >> 4],
                MOE_KVALUES_IQ4NL[b2 >> 4],
                MOE_KVALUES_IQ4NL[b3 >> 4]
            );
        }

        #pragma unroll
        for (int c = 0; c < K; ++c) {
            const u8* yb = y_base + (u64)c * y_col_stride + (u64)(8u * kbx + t) * 36ull;
            const float d8 = moe_f16_le(yb);
            int sumi = 0;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int y_lo = moe_load_i32_le(yb + 4u + 4u * (u32)g);
                const int y_hi = moe_load_i32_le(yb + 20u + 4u * (u32)g);
                sumi = fwe_dp4a(w_hi[g], y_hi, fwe_dp4a(w_lo[g], y_lo, sumi));
            }
            const int isum = sub_scale * sumi;
            const float scale = fwe_ieee_mul_f32(d, d8);
            acc[c] = fwe_fma_f32(scale, (float)isum, acc[c]);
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

// ---------- (A1) Single-Projection MoE GEMV (9 entry points) ----------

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
    moe_dot_iq2_xs_k<1>(row_ptr, iq2_grid, y_row, 0ull, nb, lane, acc);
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
    moe_dot_iq3_xxs_k<1>(row_ptr, iq3_grid, y_row, 0ull, nb, lane, acc);
    const float s = fwe_warp_reduce_sum_xor_f32(acc[0]);
    if (lane == 0u) output[(u64)pair * (u64)out_dim + (u64)row] = s;
}

// ---------- (A2) Fused Gate+Up MoE GEMV (9 entry points, grid.z = 2) ----------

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
    moe_dot_iq2_xs_k<1>(row_ptr, iq2_grid, y_row, 0ull, nb, lane, acc);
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
    moe_dot_iq3_xxs_k<1>(row_ptr, iq3_grid, y_row, 0ull, nb, lane, acc);
    const float s = fwe_warp_reduce_sum_xor_f32(acc[0]);
    if (lane == 0u) out_base[(u64)pair * (u64)out_dim + (u64)row] = s;
}

// ---------- (A3) Per-Head Multi-Column MLA `k_b`/`v_b` GEMV (9 entry points) ----------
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
        y_pinned, moe_dot_iq2_xs_k, row_ptr, iq2_grid, y_base, y_col_stride, nb, lane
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
        y_pinned, moe_dot_iq3_xxs_k, row_ptr, iq3_grid, y_base, y_col_stride, nb, lane
    );
}

// ============================================================================================
// (B) Universal `IeeeInt8Tile` (`ieee-int8-tile@v1`) Hardware `INT8 x INT8 -> INT32` Prefill
//     GEMM Across All 9 `IeeeDotWeight` Formats:
//       - Dense: `fwe_glm_int8_tile_*`
//       - Per-Head MLA: `fwe_glm_head_int8_tile_*`
//       - Indirect Expert-Bucketed MoE: `fwe_glm_moe_build_tile_buckets` + `fwe_glm_moe_int8_tile_*`
// ============================================================================================

struct TileColMapDense {
    u32 col_cta;
    u32 n_cols;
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

template <bool NEED_SUMY, typename ColMap>
__device__ __forceinline__ void tile_load_y_q8_1_subblock(
    const u8* __restrict__ y_q8_1,
    u64 y_row_bytes,
    ColMap col_map,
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
    int y0 = 0;
    int y1 = 0;
    if (col_map.valid(c_loc)) {
        const u8* yb = y_q8_1 + col_map.act_row(c_loc) * y_row_bytes + (u64)y_block_idx * 36ull;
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

// ---------- Q8_0 core (`k = 32` full tile) ----------

template <typename ColMap>
__device__ __forceinline__ void tile_q8_0_core(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    ColMap col_map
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
    const u32 nb = in_dim / 32u;
    const u64 y_row_bytes = (u64)nb * 36ull;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 b = 0u; b < nb; ++b) {
        // Coalesced per-row warp staging of 34-byte `Q8_0` blocks directly into `sm_dw` / `sm_w`
        // (17 contiguous `u16` loads per row per warp, zero extra barrier or LDS).
        for (u32 r = warp_id; r < 32u; r += 4u) {
            const u32 r_gl = row_cta + r;
            if (r_gl < out_dim) {
                const u8* wb_g = weights + ((u64)r_gl * (u64)nb + (u64)b) * 34ull;
                const u16 h = (lane < 17u) ? moe_load_u16_le(wb_g + 2u * lane) : 0u;
                const u32 src_lo = (lane < 8u) ? (1u + 2u * lane) : 0u;
                const u32 src_hi = (lane < 8u) ? (2u + 2u * lane) : 0u;
                const u32 lo = fwe_shfl_sync(FWE_FULL_MASK, (u32)h, (int)src_lo);
                const u32 hi = fwe_shfl_sync(FWE_FULL_MASK, (u32)h, (int)src_hi);
                if (lane == 0u) sm_dw[r] = fwe_f16_to_f32(h);
                if (lane < 8u) sm_w[r][lane] = (int)(lo | (hi << 16));
            } else {
                if (lane == 0u) sm_dw[r] = 0.0f;
                if (lane < 8u) sm_w[r][lane] = 0;
            }
        }
        tile_load_y_q8_1_subblock<false>(
            y_q8_1, y_row_bytes, col_map, b, tid_lin, sm_y, sm_dy, nullptr, nullptr, nullptr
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

    tile_store_16x16(acc, output, row_cta + wm * 16u, wn * 16u, out_dim, col_map, lane);
}

// ---------- Q4_K / Q5_K core (`k = 32` full tile) ----------

template <u32 BLOCK_BYTES, u32 QS_OFF, bool HAS_HIGH, typename ColMap>
__device__ __forceinline__ void tile_q45_k_core(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    ColMap col_map
) {
    constexpr u32 WB_STRIDE_U16 = TileWbStride<BLOCK_BYTES>::VALUE;
    __shared__ TileWbRow<WB_STRIDE_U16> sm_wb[32];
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
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        tile_stage_weight_blocks<BLOCK_BYTES, WB_STRIDE_U16>(
            weights, row_cta, out_dim, nb, kbx, warp_id, lane, sm_wb
        );
        __syncthreads();

        const u32 r_gl = row_cta + r_loc;
        const u8* wb = (r_gl < out_dim) ? (const u8*)sm_wb[r_loc].data : nullptr;
        if (q_lane == 0u) {
            if (wb != nullptr) {
                const u32 dm_bits = moe_smem_u32_le_aligned4(wb);
                sm_d[r_loc] = fwe_f16_to_f32((u16)(dm_bits & 0xffffu));
                sm_dmin[r_loc] = fwe_f16_to_f32((u16)(dm_bits >> 16));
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
                u32 w0 = (moe_smem_u32_le_aligned4(qs_group + 8u * q_lane) >> shift) & 0x0f0f0f0fu;
                u32 w1 =
                    (moe_smem_u32_le_aligned4(qs_group + 8u * q_lane + 4u) >> shift) & 0x0f0f0f0fu;
                if constexpr (HAS_HIGH) {
                    const u8* qh = wb + 16u;
                    w0 |= ((moe_smem_u32_le_aligned4(qh + 8u * q_lane) >> s) & 0x01010101u) << 4;
                    w1 |= ((moe_smem_u32_le_aligned4(qh + 8u * q_lane + 4u) >> s) & 0x01010101u) << 4;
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
                y_q8_1, y_row_bytes, col_map, 8u * kbx + s, tid_lin,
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

    tile_store_16x16(acc, output, row_cta + wm * 16u, wn * 16u, out_dim, col_map, lane);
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

// ---------- Q2_K core (`k = 32` full tile via exact `wq * sc in [0, 45]` i8 pre-scaling) ----------

template <typename ColMap>
__device__ __forceinline__ void tile_q2_k_core(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    ColMap col_map
) {
    constexpr u32 WB_STRIDE_U16 = TileWbStride<84u>::VALUE;
    __shared__ TileWbRow<WB_STRIDE_U16> sm_wb[32];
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
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        tile_stage_weight_blocks<84u, WB_STRIDE_U16>(
            weights, row_cta, out_dim, nb, kbx, warp_id, lane, sm_wb
        );
        __syncthreads();

        const u32 r_gl = row_cta + r_loc;
        const u8* wb = (r_gl < out_dim) ? (const u8*)sm_wb[r_loc].data : nullptr;
        if (q_lane == 0u) {
            if (wb != nullptr) {
                const u32 dm_bits = moe_smem_u32_le_aligned4(wb + 80u);
                sm_d[r_loc] = fwe_f16_to_f32((u16)(dm_bits & 0xffffu));
                sm_dmin[r_loc] = fwe_f16_to_f32((u16)(dm_bits >> 16));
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
                const u32 q_lo =
                    (moe_smem_u32_le_aligned4(qs_half + 8u * q_lane) >> shift) & 0x03030303u;
                const u32 q_hi =
                    (moe_smem_u32_le_aligned4(qs_half + 8u * q_lane + 4u) >> shift) & 0x03030303u;
                // Each byte of `q_lo`/`q_hi` is in `[0, 3]` and `sc in [0, 15]`, so multiplying
                // the packed word by `sc` produces exact per-byte values in `[0, 45]` with zero
                // inter-byte carry.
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
                y_q8_1, y_row_bytes, col_map, 8u * kbx + s, tid_lin,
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

    tile_store_16x16(acc, output, row_cta + wm * 16u, wn * 16u, out_dim, col_map, lane);
}

// ---------- Q3_K core (`2 x k = 16` sub-tiles) ----------

template <typename ColMap>
__device__ __forceinline__ void tile_q3_k_core(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    ColMap col_map
) {
    constexpr u32 WB_STRIDE_U16 = TileWbStride<110u>::VALUE;
    __shared__ TileWbRow<WB_STRIDE_U16> sm_wb[32];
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
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        tile_stage_weight_blocks<110u, WB_STRIDE_U16>(
            weights, row_cta, out_dim, nb, kbx, warp_id, lane, sm_wb
        );
        __syncthreads();

        const u32 r_gl = row_cta + r_loc;
        const u8* wb = (r_gl < out_dim) ? (const u8*)sm_wb[r_loc].data : nullptr;
        if (q_lane == 0u) {
            if (wb != nullptr) {
                sm_d[r_loc] = moe_smem_f16_le(wb + 108);
                moe_unpack_q3_k_scales_smem(wb + 96, sm_scales[r_loc]);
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
                const u32 hm0 = moe_smem_u32_le_aligned4(hm);
                const u32 hm1 = moe_smem_u32_le_aligned4(hm + 4u);
                const u32 qs0 = moe_smem_u32_le_aligned4(qs);
                const u32 qs1 = moe_smem_u32_le_aligned4(qs + 4u);
                const u32 lo0 = (qs0 >> shift) & 0x03030303u;
                const u32 lo1 = (qs1 >> shift) & 0x03030303u;
                const u32 neg0 = ((~(hm0 >> s)) & 0x01010101u) * 0xfcu;
                const u32 neg1 = ((~(hm1 >> s)) & 0x01010101u) * 0xfcu;
                sm_w[r_loc][2u * q_lane + 0u] = (int)(lo0 | neg0);
                sm_w[r_loc][2u * q_lane + 1u] = (int)(lo1 | neg1);
            } else {
                sm_w[r_loc][2u * q_lane + 0u] = 0;
                sm_w[r_loc][2u * q_lane + 1u] = 0;
            }
            tile_load_y_q8_1_subblock<false>(
                y_q8_1, y_row_bytes, col_map, 8u * kbx + s, tid_lin,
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

    tile_store_16x16(acc, output, row_cta + wm * 16u, wn * 16u, out_dim, col_map, lane);
}

// ---------- Q6_K core (`2 x k = 16` sub-tiles, vectorized bitwise sign-extension) ----------

template <typename ColMap>
__device__ __forceinline__ void tile_q6_k_core(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    ColMap col_map
) {
    constexpr u32 WB_STRIDE_U16 = TileWbStride<210u>::VALUE;
    __shared__ TileWbRow<WB_STRIDE_U16> sm_wb[32];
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
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        tile_stage_weight_blocks<210u, WB_STRIDE_U16>(
            weights, row_cta, out_dim, nb, kbx, warp_id, lane, sm_wb
        );
        __syncthreads();

        const u32 r_gl = row_cta + r_loc;
        const u8* wb = (r_gl < out_dim) ? (const u8*)sm_wb[r_loc].data : nullptr;
        if (q_lane == 0u) {
            sm_d[r_loc] = (wb != nullptr) ? moe_smem_f16_le(wb + 208) : 0.0f;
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
                const u32 ql0 = moe_smem_u32_le_aligned4(ql);
                const u32 ql1 = moe_smem_u32_le_aligned4(ql + 4u);
                const u32 qh0 = moe_smem_u32_le_aligned4(qh);
                const u32 qh1 = moe_smem_u32_le_aligned4(qh + 4u);
                const u32 u0 =
                    ((ql0 >> ql_shift) & 0x0f0f0f0fu) | (((qh0 >> qh_shift) & 0x03030303u) << 4);
                const u32 u1 =
                    ((ql1 >> ql_shift) & 0x0f0f0f0fu) | (((qh1 >> qh_shift) & 0x03030303u) << 4);
                const u32 neg0 = (~u0) & 0x20202020u;
                const u32 neg1 = (~u1) & 0x20202020u;
                sm_w[r_loc][2u * q_lane + 0u] =
                    (int)((u0 & 0x1f1f1f1fu) | neg0 | (neg0 << 1) | (neg0 << 2));
                sm_w[r_loc][2u * q_lane + 1u] =
                    (int)((u1 & 0x1f1f1f1fu) | neg1 | (neg1 << 1) | (neg1 << 2));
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
                y_q8_1, y_row_bytes, col_map, 8u * kbx + s, tid_lin,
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

    tile_store_16x16(acc, output, row_cta + wm * 16u, wn * 16u, out_dim, col_map, lane);
}

// ---------- IQ2_XS core (`2 x k = 16` sub-tiles) ----------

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
    constexpr u32 WB_STRIDE_U16 = TileWbStride<74u>::VALUE;
    __shared__ TileWbRow<WB_STRIDE_U16> sm_wb[32];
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
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        tile_stage_weight_blocks<74u, WB_STRIDE_U16>(
            weights, row_cta, out_dim, nb, kbx, warp_id, lane, sm_wb
        );
        __syncthreads();

        const u32 r_gl = row_cta + r_loc;
        const u8* wb = (r_gl < out_dim) ? (const u8*)sm_wb[r_loc].data : nullptr;
        if (q_lane == 0u) {
            sm_d[r_loc] = (wb != nullptr) ? moe_smem_f16_le(wb) : 0.0f;
        }

        for (u32 s = 0u; s < 8u; ++s) {
            if (wb != nullptr) {
                const u16 code = moe_smem_u16_le(wb + 2u + 8u * s + 2u * q_lane);
                const u64 grid = fwe_ldg(iq2_grid + (code & 511u));
                const u8 signs = fwe_iq_signs_parity((u8)(code >> 9));
                sm_w[r_loc][2u * q_lane + 0u] =
                    moe_apply_signs4((u32)(grid & 0xffffffffull), (u8)(signs & 0x0fu));
                sm_w[r_loc][2u * q_lane + 1u] =
                    moe_apply_signs4((u32)(grid >> 32), (u8)(signs >> 4));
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
                y_q8_1, y_row_bytes, col_map, 8u * kbx + s, tid_lin,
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

    tile_store_16x16(acc, output, row_cta + wm * 16u, wn * 16u, out_dim, col_map, lane);
}

// ---------- IQ3_XXS core (`k = 32` full tile) ----------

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
    constexpr u32 WB_STRIDE_U16 = TileWbStride<98u>::VALUE;
    __shared__ TileWbRow<WB_STRIDE_U16> sm_wb[32];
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
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        tile_stage_weight_blocks<98u, WB_STRIDE_U16>(
            weights, row_cta, out_dim, nb, kbx, warp_id, lane, sm_wb
        );
        __syncthreads();

        const u32 r_gl = row_cta + r_loc;
        const u8* wb = (r_gl < out_dim) ? (const u8*)sm_wb[r_loc].data : nullptr;
        if (q_lane == 0u) {
            sm_d[r_loc] = (wb != nullptr) ? moe_smem_f16_le(wb) : 0.0f;
        }

        for (u32 s = 0u; s < 8u; ++s) {
            if (wb != nullptr) {
                const u8* qs = wb + 2u + 8u * s;
                const u32 aux32 = moe_smem_u32_le(wb + 66u + 4u * s);
                const u8 signs = fwe_iq_signs_parity((u8)((aux32 >> (7u * q_lane)) & 127u));
                const u32 grid1 = fwe_ldg(iq3_grid + qs[2u * q_lane]);
                const u32 grid2 = fwe_ldg(iq3_grid + qs[2u * q_lane + 1u]);
                sm_w[r_loc][2u * q_lane + 0u] = moe_apply_signs4(grid1, (u8)(signs & 0x0fu));
                sm_w[r_loc][2u * q_lane + 1u] = moe_apply_signs4(grid2, (u8)(signs >> 4));
                if (q_lane == 0u) {
                    sm_ls[r_loc] = 2 * (int)(aux32 >> 28) + 1;
                }
            } else {
                sm_w[r_loc][2u * q_lane + 0u] = 0;
                sm_w[r_loc][2u * q_lane + 1u] = 0;
                if (q_lane == 0u) sm_ls[r_loc] = 0;
            }
            tile_load_y_q8_1_subblock<false>(
                y_q8_1, y_row_bytes, col_map, 8u * kbx + s, tid_lin,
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

    tile_store_16x16(acc, output, row_cta + wm * 16u, wn * 16u, out_dim, col_map, lane);
}

// ---------- IQ4_XS core (`k = 32` full tile) ----------

template <typename ColMap>
__device__ __forceinline__ void tile_iq4_xs_core(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    ColMap col_map
) {
    constexpr u32 WB_STRIDE_U16 = TileWbStride<136u>::VALUE;
    __shared__ TileWbRow<WB_STRIDE_U16> sm_wb[32];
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
    const u32 nb = in_dim / 256u;
    const u64 y_row_bytes = (u64)nb * 8ull * 36ull;
    const u32 r_loc = tid_lin / 4u;
    const u32 q_lane = tid_lin % 4u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 kbx = 0u; kbx < nb; ++kbx) {
        tile_stage_weight_blocks<136u, WB_STRIDE_U16>(
            weights, row_cta, out_dim, nb, kbx, warp_id, lane, sm_wb
        );
        __syncthreads();

        const u32 r_gl = row_cta + r_loc;
        const u8* wb = (r_gl < out_dim) ? (const u8*)sm_wb[r_loc].data : nullptr;
        if (q_lane == 0u) {
            sm_d[r_loc] = (wb != nullptr) ? moe_smem_f16_le(wb) : 0.0f;
        }

        for (u32 s = 0u; s < 8u; ++s) {
            if (wb != nullptr) {
                const u8* qs_sub = wb + 8u + 16u * s;
                const u32 byte_base = (8u * q_lane) & 15u;
                const u32 sh = (q_lane >= 2u) ? 4u : 0u;
                const u32 q4_0 = moe_smem_u32_le_aligned4(qs_sub + byte_base);
                const u32 q4_1 = moe_smem_u32_le_aligned4(qs_sub + byte_base + 4u);
                sm_w[r_loc][2u * q_lane + 0u] = moe_pack_i8x4(
                    MOE_KVALUES_IQ4NL[(q4_0 >> sh) & 0x0fu],
                    MOE_KVALUES_IQ4NL[(q4_0 >> (8u + sh)) & 0x0fu],
                    MOE_KVALUES_IQ4NL[(q4_0 >> (16u + sh)) & 0x0fu],
                    MOE_KVALUES_IQ4NL[(q4_0 >> (24u + sh)) & 0x0fu]
                );
                sm_w[r_loc][2u * q_lane + 1u] = moe_pack_i8x4(
                    MOE_KVALUES_IQ4NL[(q4_1 >> sh) & 0x0fu],
                    MOE_KVALUES_IQ4NL[(q4_1 >> (8u + sh)) & 0x0fu],
                    MOE_KVALUES_IQ4NL[(q4_1 >> (16u + sh)) & 0x0fu],
                    MOE_KVALUES_IQ4NL[(q4_1 >> (24u + sh)) & 0x0fu]
                );
                if (q_lane == 0u) {
                    const u16 scales_h = moe_smem_u16_le(wb + 2);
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
                y_q8_1, y_row_bytes, col_map, 8u * kbx + s, tid_lin,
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

    tile_store_16x16(acc, output, row_cta + wm * 16u, wn * 16u, out_dim, col_map, lane);
}

// ---------- (B1) Dense `IeeeInt8Tile` Prefill GEMM (9 entry points) ----------
// Launch: grid = (ceil_div(out_dim, 32), ceil_div(n_cols, 32), 1), block = (32, 4, 1).

#define FWE_DENSE_TILE_ENTRY(NAME, CORE_FN) \
    extern "C" __global__ void NAME( \
        const u8* __restrict__ weights, \
        const u8* __restrict__ y_q8_1, \
        float* __restrict__ output, \
        u32 in_dim, \
        u32 out_dim, \
        u32 n_cols \
    ) { \
        TileColMapDense col_map{blockIdx.y * 32u, n_cols}; \
        CORE_FN(weights, y_q8_1, output, in_dim, out_dim, col_map); \
    }

FWE_DENSE_TILE_ENTRY(fwe_glm_int8_tile_q8_0,   tile_q8_0_core)
FWE_DENSE_TILE_ENTRY(fwe_glm_int8_tile_q4_k,   tile_q4_k_core)
FWE_DENSE_TILE_ENTRY(fwe_glm_int8_tile_q5_k,   tile_q5_k_core)
FWE_DENSE_TILE_ENTRY(fwe_glm_int8_tile_q6_k,   tile_q6_k_core)
FWE_DENSE_TILE_ENTRY(fwe_glm_int8_tile_q2_k,   tile_q2_k_core)
FWE_DENSE_TILE_ENTRY(fwe_glm_int8_tile_q3_k,   tile_q3_k_core)
FWE_DENSE_TILE_ENTRY(fwe_glm_int8_tile_iq4_xs, tile_iq4_xs_core)

extern "C" __global__ void fwe_glm_int8_tile_iq2_xs(
    const u8* __restrict__ weights,
    const u64* __restrict__ iq2_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols
) {
    TileColMapDense col_map{blockIdx.y * 32u, n_cols};
    tile_iq2_xs_core(weights, iq2_grid, y_q8_1, output, in_dim, out_dim, col_map);
}

extern "C" __global__ void fwe_glm_int8_tile_iq3_xxs(
    const u8* __restrict__ weights,
    const u32* __restrict__ iq3_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 n_cols
) {
    TileColMapDense col_map{blockIdx.y * 32u, n_cols};
    tile_iq3_xxs_core(weights, iq3_grid, y_q8_1, output, in_dim, out_dim, col_map);
}

// ---------- (B2) Per-Head MLA `k_b`/`v_b` `IeeeInt8Tile` Prefill GEMM (9 entry points) ----------
// Launch: grid = (ceil_div(out_dim, 32), ceil_div(n_cols, 32), n_heads), block = (32, 4, 1).

#define FWE_HEAD_TILE_ENTRY(NAME, CORE_FN) \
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
        const u32 head = blockIdx.z; \
        if (head >= n_heads) return; \
        const u8* weights_h = moe_pin_ro_ptr(weights) + (u64)head * head_stride_bytes; \
        TileColMapHead col_map{blockIdx.y * 32u, n_cols, head, n_heads}; \
        CORE_FN(weights_h, moe_pin_ro_ptr(y_q8_1), output, in_dim, out_dim, col_map); \
    }

FWE_HEAD_TILE_ENTRY(fwe_glm_head_int8_tile_q8_0,   tile_q8_0_core)
FWE_HEAD_TILE_ENTRY(fwe_glm_head_int8_tile_q4_k,   tile_q4_k_core)
FWE_HEAD_TILE_ENTRY(fwe_glm_head_int8_tile_q5_k,   tile_q5_k_core)
FWE_HEAD_TILE_ENTRY(fwe_glm_head_int8_tile_q6_k,   tile_q6_k_core)
FWE_HEAD_TILE_ENTRY(fwe_glm_head_int8_tile_q2_k,   tile_q2_k_core)
FWE_HEAD_TILE_ENTRY(fwe_glm_head_int8_tile_q3_k,   tile_q3_k_core)
FWE_HEAD_TILE_ENTRY(fwe_glm_head_int8_tile_iq4_xs, tile_iq4_xs_core)

extern "C" __global__ void fwe_glm_head_int8_tile_iq2_xs(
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
    TileColMapHead col_map{blockIdx.y * 32u, n_cols, head, n_heads};
    tile_iq2_xs_core(weights_h, iq2_grid, moe_pin_ro_ptr(y_q8_1), output, in_dim, out_dim, col_map);
}

extern "C" __global__ void fwe_glm_head_int8_tile_iq3_xxs(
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
    TileColMapHead col_map{blockIdx.y * 32u, n_cols, head, n_heads};
    tile_iq3_xxs_core(weights_h, iq3_grid, moe_pin_ro_ptr(y_q8_1), output, in_dim, out_dim, col_map);
}

// ---------- (B3) Indirect Expert-Bucketed MoE `IeeeInt8Tile` Prefill GEMM ----------
// Bucket builder launch: grid = (1, 1, 1), block = (256, 1, 1). Supports `n_experts <= 512`.

extern "C" __global__ void fwe_glm_moe_build_tile_buckets(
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
    __shared__ u32 sm_tile_offs[513];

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

    if (tid == 0u) {
        u32 pair_off = 0u;
        u32 tile_off = 0u;
        for (u32 e = 0u; e < ne; ++e) {
            const u32 cnt = sm_counts[e];
            sm_offsets[e] = pair_off;
            sm_tile_offs[e] = tile_off;
            pair_off += cnt;
            tile_off += (cnt + 31u) / 32u;
        }
        sm_offsets[ne] = pair_off;
        sm_tile_offs[ne] = tile_off;
        *total_tiles_out = (tile_off < max_tiles) ? tile_off : max_tiles;
    }
    __syncthreads();

    for (u32 e = tid; e < ne; e += n_threads) {
        const u32 cnt = sm_counts[e];
        const u32 base_pair = sm_offsets[e];
        const u32 base_tile = sm_tile_offs[e];
        const u32 n_tiles_e = (cnt + 31u) / 32u;
        for (u32 t = 0u; t < n_tiles_e; ++t) {
            const u32 tile_idx = base_tile + t;
            if (tile_idx < max_tiles) {
                const u32 start = base_pair + t * 32u;
                const u32 rem = cnt - t * 32u;
                tile_expert[tile_idx] = e;
                tile_start[tile_idx] = start;
                tile_count[tile_idx] = (rem < 32u) ? rem : 32u;
            }
        }
    }
    __syncthreads();

    // Deterministic ascending `pair` emission per expert bucket.
    if (tid == 0u) {
        for (u32 p = 0u; p < n_pairs; ++p) {
            const u32 e = slot_indices[p];
            if (e < ne) {
                const u32 dst = sm_offsets[e];
                sm_offsets[e] = dst + 1u;
                bucket_pairs[dst] = p;
            }
        }
    }
}

// Indirect MoE tile launch: grid = (ceil_div(out_dim, 32), max_tiles, 1), block = (32, 4, 1).

#define FWE_MOE_TILE_PROLOGUE() \
    const u32 tile_id = blockIdx.y; \
    if (tile_id >= *total_tiles) return; \
    const u32 expert = tile_expert[tile_id]; \
    const u32 b_start = tile_start[tile_id]; \
    const u32 b_len_raw = tile_count[tile_id]; \
    const u32 b_len = (b_len_raw > 32u) ? 32u : b_len_raw; \
    if (b_len == 0u || (act_per_slot == 0u && top_k == 0u)) return; \
    __shared__ u32 sm_pairs[32]; \
    __shared__ u32 sm_act_idx[32]; \
    const u32 tid_lin = threadIdx.y * 32u + threadIdx.x; \
    if (tid_lin < 32u) { \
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
    extern "C" __global__ void NAME( \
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

extern "C" __global__ void fwe_glm_moe_int8_tile_iq2_xs(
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

extern "C" __global__ void fwe_glm_moe_int8_tile_iq3_xxs(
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
