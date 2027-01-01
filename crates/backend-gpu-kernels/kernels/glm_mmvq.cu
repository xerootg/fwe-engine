// Dense GEMV and on-device `Q8_1` activation quantization in the `IeeeLane32` reference order for
// all nine `IeeeDotWeight` weight types, K output columns 1..=8, plus dedicated multi-row `K = 1`
// single-matrix and batched multi-matrix decode kernels.
//
// Every lane reproduces its host sequence from `fwe_core::ieee_lane32` bit-for-bit: the same
// lane-to-block mapping, packed 4-byte signed integer dot products (`fwe_dp4a`), the same `f16`
// scale reads, explicit `fwe_fma_f32` (single-rounded) and `fwe_ieee_mul_f32` / `fwe_ieee_add_f32`
// (unfused), and the 32-lane xor butterfly `fwe_warp_reduce_sum_xor_f32`. Layouts: `weights` holds
// `out_dim` rows of block-encoded weight bytes; `y_q8_1` holds `k` consecutive rows of
// `quantize_q8_1_row` output (`nb * 36` bytes each, `nb = in_dim / 32`); `output` holds
// `k * out_dim` f32 results in `[column][row]` order.

#define FWE_GLM_K1_LAUNCH_BOUNDS __launch_bounds__(128)

__device__ __forceinline__ int glm_load_i32_align4(const u8* p) {
    return (int)fwe_load_u32_align4(p);
}

__device__ __forceinline__ float glm_f16_le(const u8* p) {
    return fwe_f16_to_f32(fwe_load_u16_align2(p));
}

__device__ __forceinline__ void glm_unpack_q45_k_scale_pair_words(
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

__device__ __forceinline__ void glm_unpack_q45_k_scale_pair(
    u32 q_group,
    const u8* scales_align4,
    int (&sc_out)[2],
    int (&m_out)[2]
) {
    const u32 w0 = fwe_load_u32_align4(scales_align4);
    const u32 w1 = fwe_load_u32_align4(scales_align4 + 4u);
    const u32 w2 = (q_group >= 2u) ? fwe_load_u32_align4(scales_align4 + 8u) : 0u;
    glm_unpack_q45_k_scale_pair_words(q_group, w0, w1, w2, sc_out, m_out);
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

template <u32 N_ROWS>
__device__ __forceinline__ void glm_store_rows_k1(
    float (&acc)[N_ROWS],
    u32 lane,
    u32 row0,
    u32 out_dim,
    float* output
) {
    #pragma unroll
    for (u32 r = 0u; r < N_ROWS; ++r) {
        if (row0 + r < out_dim) {
            const float s = fwe_warp_reduce_sum_xor_f32(acc[r]);
            if (lane == 0u) {
                output[(u64)(row0 + r)] = s;
            }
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
        const u64 w64 = fwe_load_u64_align2(wb + 2u + elem_off);
        const int w0 = (int)(u32)(w64 & 0xffffffffull);
        const int w1 = (int)(u32)(w64 >> 32u);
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

template <u32 N_ROWS>
__device__ __forceinline__ void glm_gemv_q8_0_k1_rows(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row0,
    u32 lane
) {
    const u32 nb = in_dim / 32u;
    const u64 row_bytes = (u64)nb * 34ull;
    const u8* row_ptr0 = weights + (u64)row0 * row_bytes;
    const u32 kbx0 = lane / 4u;
    const u32 elem_off = 8u * (lane % 4u);
    float acc[N_ROWS];
    #pragma unroll
    for (u32 r = 0u; r < N_ROWS; ++r) acc[r] = 0.0f;

    if constexpr (N_ROWS > 1u) {
        if (row0 + N_ROWS <= out_dim) {
            for (u32 kbx = kbx0; kbx < nb; kbx += 8u) {
                const u8* yb = y_q8_1 + (u64)kbx * 36ull;
                const float d8 = glm_f16_le(yb);
                const int y0 = glm_load_i32_align4(yb + 4u + elem_off);
                const int y1 = glm_load_i32_align4(yb + 8u + elem_off);
                u16 dw_bits[N_ROWS];
                u64 w64[N_ROWS];
                #pragma unroll
                for (u32 r = 0u; r < N_ROWS; ++r) {
                    const u8* wb = row_ptr0 + (u64)r * row_bytes + (u64)kbx * 34ull;
                    dw_bits[r] = fwe_load_u16_align2(wb);
                    w64[r] = fwe_load_u64_align2(wb + 2u + elem_off);
                }
                #pragma unroll
                for (u32 r = 0u; r < N_ROWS; ++r) {
                    const float dw = fwe_f16_to_f32(dw_bits[r]);
                    const int w0 = (int)(u32)(w64[r] & 0xffffffffull);
                    const int w1 = (int)(u32)(w64[r] >> 32u);
                    const int sumi = fwe_dp4a(w1, y1, fwe_dp4a(w0, y0, 0));
                    const float scale = fwe_ieee_mul_f32(dw, d8);
                    acc[r] = fwe_fma_f32(scale, (float)sumi, acc[r]);
                }
            }
            glm_store_rows_k1<N_ROWS>(acc, lane, row0, out_dim, output);
            return;
        }
    }

    for (u32 kbx = kbx0; kbx < nb; kbx += 8u) {
        const u8* yb = y_q8_1 + (u64)kbx * 36ull;
        const float d8 = glm_f16_le(yb);
        const int y0 = glm_load_i32_align4(yb + 4u + elem_off);
        const int y1 = glm_load_i32_align4(yb + 8u + elem_off);
        #pragma unroll
        for (u32 r = 0u; r < N_ROWS; ++r) {
            if (row0 + r < out_dim) {
                const u8* wb = row_ptr0 + (u64)r * row_bytes + (u64)kbx * 34ull;
                const float dw = glm_f16_le(wb);
                const u64 w64 = fwe_load_u64_align2(wb + 2u + elem_off);
                const int w0 = (int)(u32)(w64 & 0xffffffffull);
                const int w1 = (int)(u32)(w64 >> 32u);
                const int sumi = fwe_dp4a(w1, y1, fwe_dp4a(w0, y0, 0));
                const float scale = fwe_ieee_mul_f32(dw, d8);
                acc[r] = fwe_fma_f32(scale, (float)sumi, acc[r]);
            }
        }
    }
    glm_store_rows_k1<N_ROWS>(acc, lane, row0, out_dim, output);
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
        const u32 dm_bits = fwe_load_u32_align4(wb);
        const float d = fwe_f16_to_f32((u16)(dm_bits & 0xffffu));
        const float dmin = fwe_f16_to_f32((u16)(dm_bits >> 16));
        const u8* scales = wb + 4;
        const u8* qs_group = wb + QS_OFF + 32u * q_group;
        const u32 qs_h0 = fwe_load_u32_align4(qs_group + sub);
        const u32 qs_h1 = fwe_load_u32_align4(qs_group + 16u + sub);
        const u32 qh_h0 = HAS_HIGH ? fwe_load_u32_align4(wb + 16u + sub) : 0u;
        const u32 qh_h1 = HAS_HIGH ? fwe_load_u32_align4(wb + 32u + sub) : 0u;

        int sc[2];
        int mv[2];
        glm_unpack_q45_k_scale_pair(q_group, scales, sc, mv);
        int w0[2];
        int w1[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const u32 s = 2u * q_group + (u32)i;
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

template <u32 N_ROWS, u32 ROW_STRIDE, u32 QS_OFF, bool HAS_HIGH>
__device__ __forceinline__ void glm_gemv_q45_k_k1_rows(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row0,
    u32 lane
) {
    const u32 nb = in_dim / 256u;
    const u64 row_bytes = (u64)nb * (u64)ROW_STRIDE;
    const u8* row_ptr0 = weights + (u64)row0 * row_bytes;
    const u32 kbx0 = lane / 16u;
    const u32 t = lane % 16u;
    const u32 q_group = t / 4u;
    const u32 sub = 4u * (t % 4u);
    float acc[N_ROWS];
    #pragma unroll
    for (u32 r = 0u; r < N_ROWS; ++r) acc[r] = 0.0f;

    if constexpr (N_ROWS > 1u) {
        if (row0 + N_ROWS <= out_dim) {
            for (u32 kbx = kbx0; kbx < nb; kbx += 2u) {
                float d8[2];
                int y0[2];
                int y1[2];
                int dot2[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const u32 s = 2u * q_group + (u32)i;
                    const u8* yb = y_q8_1 + (u64)(8u * kbx + s) * 36ull;
                    d8[i] = glm_f16_le(yb);
                    y0[i] = glm_load_i32_align4(yb + 4u + sub);
                    y1[i] = glm_load_i32_align4(yb + 20u + sub);
                    dot2[i] = fwe_dp4a(0x01010101, y1[i], fwe_dp4a(0x01010101, y0[i], 0));
                }

                u32 dm_bits[N_ROWS];
                u32 sc_w0[N_ROWS];
                u32 sc_w1[N_ROWS];
                u32 sc_w2[N_ROWS];
                u32 qs_h0[N_ROWS];
                u32 qs_h1[N_ROWS];
                u32 qh_h0[N_ROWS];
                u32 qh_h1[N_ROWS];
                #pragma unroll
                for (u32 r = 0u; r < N_ROWS; ++r) {
                    const u8* wb = row_ptr0 + (u64)r * row_bytes + (u64)kbx * (u64)ROW_STRIDE;
                    const u8* qs_group = wb + QS_OFF + 32u * q_group;
                    dm_bits[r] = fwe_load_u32_align4(wb);
                    sc_w0[r] = fwe_load_u32_align4(wb + 4u);
                    sc_w1[r] = fwe_load_u32_align4(wb + 8u);
                    sc_w2[r] = (q_group >= 2u) ? fwe_load_u32_align4(wb + 12u) : 0u;
                    qs_h0[r] = fwe_load_u32_align4(qs_group + sub);
                    qs_h1[r] = fwe_load_u32_align4(qs_group + 16u + sub);
                    qh_h0[r] = HAS_HIGH ? fwe_load_u32_align4(wb + 16u + sub) : 0u;
                    qh_h1[r] = HAS_HIGH ? fwe_load_u32_align4(wb + 32u + sub) : 0u;
                }

                #pragma unroll
                for (u32 r = 0u; r < N_ROWS; ++r) {
                    const float d = fwe_f16_to_f32((u16)(dm_bits[r] & 0xffffu));
                    const float dmin = fwe_f16_to_f32((u16)(dm_bits[r] >> 16));
                    int sc[2];
                    int mv[2];
                    glm_unpack_q45_k_scale_pair_words(
                        q_group, sc_w0[r], sc_w1[r], sc_w2[r], sc, mv
                    );
                    float sumf_d = 0.0f;
                    float sumf_m = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const u32 s = 2u * q_group + (u32)i;
                        const u32 shift = 4u * (u32)i;
                        const u32 lo0 = (qs_h0[r] >> shift) & 0x0f0f0f0fu;
                        const u32 lo1 = (qs_h1[r] >> shift) & 0x0f0f0f0fu;
                        const u32 hi0 = HAS_HIGH ? (((qh_h0[r] >> s) & 0x01010101u) << 4) : 0u;
                        const u32 hi1 = HAS_HIGH ? (((qh_h1[r] >> s) & 0x01010101u) << 4) : 0u;
                        const int w0 = (int)(lo0 | hi0);
                        const int w1 = (int)(lo1 | hi1);
                        const int dot1 = fwe_dp4a(w1, y1[i], fwe_dp4a(w0, y0[i], 0));
                        sumf_d = fwe_fma_f32(d8[i], (float)(dot1 * sc[i]), sumf_d);
                        sumf_m = fwe_fma_f32(d8[i], (float)(dot2[i] * mv[i]), sumf_m);
                    }
                    const float term_min = fwe_ieee_mul_f32(dmin, sumf_m);
                    const float block_val = fwe_fma_f32(d, sumf_d, -term_min);
                    acc[r] = fwe_ieee_add_f32(acc[r], block_val);
                }
            }
            glm_store_rows_k1<N_ROWS>(acc, lane, row0, out_dim, output);
            return;
        }
    }

    for (u32 kbx = kbx0; kbx < nb; kbx += 2u) {
        float d8[2];
        int y0[2];
        int y1[2];
        int dot2[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const u32 s = 2u * q_group + (u32)i;
            const u8* yb = y_q8_1 + (u64)(8u * kbx + s) * 36ull;
            d8[i] = glm_f16_le(yb);
            y0[i] = glm_load_i32_align4(yb + 4u + sub);
            y1[i] = glm_load_i32_align4(yb + 20u + sub);
            dot2[i] = fwe_dp4a(0x01010101, y1[i], fwe_dp4a(0x01010101, y0[i], 0));
        }

        #pragma unroll
        for (u32 r = 0u; r < N_ROWS; ++r) {
            if (row0 + r < out_dim) {
                const u8* wb = row_ptr0 + (u64)r * row_bytes + (u64)kbx * (u64)ROW_STRIDE;
                const u32 dm_bits = fwe_load_u32_align4(wb);
                const float d = fwe_f16_to_f32((u16)(dm_bits & 0xffffu));
                const float dmin = fwe_f16_to_f32((u16)(dm_bits >> 16));
                int sc[2];
                int mv[2];
                glm_unpack_q45_k_scale_pair(q_group, wb + 4u, sc, mv);
                const u8* qs_group = wb + QS_OFF + 32u * q_group;
                const u32 qs_h0 = fwe_load_u32_align4(qs_group + sub);
                const u32 qs_h1 = fwe_load_u32_align4(qs_group + 16u + sub);
                const u32 qh_h0 = HAS_HIGH ? fwe_load_u32_align4(wb + 16u + sub) : 0u;
                const u32 qh_h1 = HAS_HIGH ? fwe_load_u32_align4(wb + 32u + sub) : 0u;

                float sumf_d = 0.0f;
                float sumf_m = 0.0f;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const u32 s = 2u * q_group + (u32)i;
                    const u32 shift = 4u * (u32)i;
                    const u32 lo0 = (qs_h0 >> shift) & 0x0f0f0f0fu;
                    const u32 lo1 = (qs_h1 >> shift) & 0x0f0f0f0fu;
                    const u32 hi0 = HAS_HIGH ? (((qh_h0 >> s) & 0x01010101u) << 4) : 0u;
                    const u32 hi1 = HAS_HIGH ? (((qh_h1 >> s) & 0x01010101u) << 4) : 0u;
                    const int w0 = (int)(lo0 | hi0);
                    const int w1 = (int)(lo1 | hi1);
                    const int dot1 = fwe_dp4a(w1, y1[i], fwe_dp4a(w0, y0[i], 0));
                    sumf_d = fwe_fma_f32(d8[i], (float)(dot1 * sc[i]), sumf_d);
                    sumf_m = fwe_fma_f32(d8[i], (float)(dot2[i] * mv[i]), sumf_m);
                }
                const float term_min = fwe_ieee_mul_f32(dmin, sumf_m);
                const float block_val = fwe_fma_f32(d, sumf_d, -term_min);
                acc[r] = fwe_ieee_add_f32(acc[r], block_val);
            }
        }
    }
    glm_store_rows_k1<N_ROWS>(acc, lane, row0, out_dim, output);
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

        const u64 ql64 = fwe_load_u64_align2(ql_ptr);
        const u32 ql0 = (u32)(ql64 & 0xffffffffull);
        const u32 ql1 = (u32)(ql64 >> 32u);
        const u64 qh64 = fwe_load_u64_align2(qh_ptr);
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

template <u32 N_ROWS>
__device__ __forceinline__ void glm_gemv_q6_k_k1_rows(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row0,
    u32 lane
) {
    const u32 nb = in_dim / 256u;
    const u64 row_bytes = (u64)nb * 210ull;
    const u8* row_ptr0 = weights + (u64)row0 * row_bytes;
    const u32 kbx0 = lane / 16u;
    const u32 t = lane % 16u;
    const u32 half_128 = t / 8u;
    const u32 q_pair = (t % 8u) / 4u;
    const u32 sub8 = 8u * (t % 4u);
    const u32 bq8_offset = 4u * half_128 + q_pair;
    const u32 scale_offset = 8u * half_128 + 2u * q_pair + (sub8 / 16u);
    float acc[N_ROWS];
    #pragma unroll
    for (u32 r = 0u; r < N_ROWS; ++r) acc[r] = 0.0f;

    if constexpr (N_ROWS > 1u) {
        if (row0 + N_ROWS <= out_dim) {
            for (u32 kbx = kbx0; kbx < nb; kbx += 2u) {
                float d8[2];
                int y0[2];
                int y1[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const u8* yb =
                        y_q8_1 + (u64)(8u * kbx + bq8_offset + 2u * (u32)i) * 36ull;
                    d8[i] = glm_f16_le(yb);
                    y0[i] = glm_load_i32_align4(yb + 4u + sub8);
                    y1[i] = glm_load_i32_align4(yb + 8u + sub8);
                }

                u16 d_bits[N_ROWS];
                u64 ql64[N_ROWS];
                u64 qh64[N_ROWS];
                i8 sc0[N_ROWS];
                i8 sc1[N_ROWS];
                #pragma unroll
                for (u32 r = 0u; r < N_ROWS; ++r) {
                    const u8* wb = row_ptr0 + (u64)r * row_bytes + (u64)kbx * 210ull;
                    d_bits[r] = fwe_load_u16_align2(wb + 208u);
                    ql64[r] = fwe_load_u64_align2(wb + 64u * half_128 + 32u * q_pair + sub8);
                    qh64[r] = fwe_load_u64_align2(wb + 128u + 32u * half_128 + sub8);
                    sc0[r] = (i8)wb[192u + scale_offset];
                    sc1[r] = (i8)wb[192u + scale_offset + 4u];
                }

                #pragma unroll
                for (u32 r = 0u; r < N_ROWS; ++r) {
                    const float d = fwe_f16_to_f32(d_bits[r]);
                    const u32 ql0 = (u32)(ql64[r] & 0xffffffffull);
                    const u32 ql1 = (u32)(ql64[r] >> 32u);
                    const u32 qh0 = (u32)(qh64[r] & 0xffffffffull);
                    const u32 qh1 = (u32)(qh64[r] >> 32u);
                    const int sc_pair[2] = { (int)sc0[r], (int)sc1[r] };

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
                    acc[r] = fwe_fma_f32(d, sumf, acc[r]);
                }
            }
            glm_store_rows_k1<N_ROWS>(acc, lane, row0, out_dim, output);
            return;
        }
    }

    for (u32 kbx = kbx0; kbx < nb; kbx += 2u) {
        float d8[2];
        int y0[2];
        int y1[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const u8* yb =
                y_q8_1 + (u64)(8u * kbx + bq8_offset + 2u * (u32)i) * 36ull;
            d8[i] = glm_f16_le(yb);
            y0[i] = glm_load_i32_align4(yb + 4u + sub8);
            y1[i] = glm_load_i32_align4(yb + 8u + sub8);
        }

        #pragma unroll
        for (u32 r = 0u; r < N_ROWS; ++r) {
            if (row0 + r < out_dim) {
                const u8* wb = row_ptr0 + (u64)r * row_bytes + (u64)kbx * 210ull;
                const u8* ql_ptr = wb + 64u * half_128 + 32u * q_pair + sub8;
                const u8* qh_ptr = wb + 128u + 32u * half_128 + sub8;
                const u8* scales = wb + 192;
                const float d = glm_f16_le(wb + 208);

                const u64 ql64 = fwe_load_u64_align2(ql_ptr);
                const u32 ql0 = (u32)(ql64 & 0xffffffffull);
                const u32 ql1 = (u32)(ql64 >> 32u);
                const u64 qh64 = fwe_load_u64_align2(qh_ptr);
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
                acc[r] = fwe_fma_f32(d, sumf, acc[r]);
            }
        }
    }
    glm_store_rows_k1<N_ROWS>(acc, lane, row0, out_dim, output);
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

template <u32 N_ROWS>
__device__ __forceinline__ void glm_gemv_q4_k_k1_rows(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row0,
    u32 lane
) {
    glm_gemv_q45_k_k1_rows<N_ROWS, 144u, 16u, false>(
        weights, y_q8_1, output, in_dim, out_dim, row0, lane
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

template <u32 N_ROWS>
__device__ __forceinline__ void glm_gemv_q5_k_k1_rows(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row0,
    u32 lane
) {
    glm_gemv_q45_k_k1_rows<N_ROWS, 176u, 48u, true>(
        weights, y_q8_1, output, in_dim, out_dim, row0, lane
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
        const u32 q_lo = fwe_load_u32_align4(qs_half + sub8);
        const u32 q_hi = fwe_load_u32_align4(qs_half + sub8 + 4u);
        const u32 dm_bits = fwe_load_u32_align4(wb + 80u);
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

template <u32 N_ROWS>
__device__ __forceinline__ void glm_gemv_q2_k_k1_rows(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row0,
    u32 lane
) {
    const u32 nb = in_dim / 256u;
    const u64 row_bytes = (u64)nb * 84ull;
    const u8* row_ptr0 = weights + (u64)row0 * row_bytes;
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    const u32 half_128 = t / 4u;
    const u32 sub8 = 8u * (t % 4u);
    const u32 sub16 = (t % 4u) / 2u;
    float acc[N_ROWS];
    #pragma unroll
    for (u32 r = 0u; r < N_ROWS; ++r) acc[r] = 0.0f;

    if constexpr (N_ROWS > 1u) {
        if (row0 + N_ROWS <= out_dim) {
            for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
                float d8[4];
                int y0[4];
                int y1[4];
                int sumi_m[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const u8* yb = y_q8_1 + (u64)(8u * kbx + 4u * half_128 + (u32)j) * 36ull;
                    d8[j] = glm_f16_le(yb);
                    y0[j] = glm_load_i32_align4(yb + 4u + sub8);
                    y1[j] = glm_load_i32_align4(yb + 8u + sub8);
                    sumi_m[j] = fwe_dp4a(0x01010101, y1[j], fwe_dp4a(0x01010101, y0[j], 0));
                }

                u32 sc_lo[N_ROWS];
                u32 sc_hi[N_ROWS];
                u32 q_lo[N_ROWS];
                u32 q_hi[N_ROWS];
                u32 dm_bits[N_ROWS];
                #pragma unroll
                for (u32 r = 0u; r < N_ROWS; ++r) {
                    const u8* wb = row_ptr0 + (u64)r * row_bytes + (u64)kbx * 84ull;
                    const u8* qs_half = wb + 16u + 32u * half_128;
                    sc_lo[r] = fwe_load_u32_align4(wb + 8u * half_128);
                    sc_hi[r] = fwe_load_u32_align4(wb + 8u * half_128 + 4u);
                    q_lo[r] = fwe_load_u32_align4(qs_half + sub8);
                    q_hi[r] = fwe_load_u32_align4(qs_half + sub8 + 4u);
                    dm_bits[r] = fwe_load_u32_align4(wb + 80u);
                }

                #pragma unroll
                for (u32 r = 0u; r < N_ROWS; ++r) {
                    const float d = fwe_f16_to_f32((u16)(dm_bits[r] & 0xffffu));
                    const float dmin = fwe_f16_to_f32((u16)(dm_bits[r] >> 16));
                    float sumf_d = 0.0f;
                    float sumf_m = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const u32 sc_w = (j < 2) ? sc_lo[r] : sc_hi[r];
                        const u32 sc_sh = 16u * (u32)(j & 1) + 8u * sub16;
                        const u8 sc_byte = (u8)((sc_w >> sc_sh) & 0xffu);
                        const int sc = (int)(sc_byte & 0x0fu);
                        const int mv = (int)(sc_byte >> 4);
                        const u32 shift = 2u * (u32)j;
                        const int w0 = (int)((q_lo[r] >> shift) & 0x03030303u);
                        const int w1 = (int)((q_hi[r] >> shift) & 0x03030303u);
                        const int sumi_d = fwe_dp4a(w1, y1[j], fwe_dp4a(w0, y0[j], 0));
                        sumf_d = fwe_fma_f32(d8[j], (float)(sumi_d * sc), sumf_d);
                        sumf_m = fwe_fma_f32(d8[j], (float)(sumi_m[j] * mv), sumf_m);
                    }
                    const float term_min = fwe_ieee_mul_f32(dmin, sumf_m);
                    const float block_val = fwe_fma_f32(d, sumf_d, -term_min);
                    acc[r] = fwe_ieee_add_f32(acc[r], block_val);
                }
            }
            glm_store_rows_k1<N_ROWS>(acc, lane, row0, out_dim, output);
            return;
        }
    }

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        float d8[4];
        int y0[4];
        int y1[4];
        int sumi_m[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u8* yb = y_q8_1 + (u64)(8u * kbx + 4u * half_128 + (u32)j) * 36ull;
            d8[j] = glm_f16_le(yb);
            y0[j] = glm_load_i32_align4(yb + 4u + sub8);
            y1[j] = glm_load_i32_align4(yb + 8u + sub8);
            sumi_m[j] = fwe_dp4a(0x01010101, y1[j], fwe_dp4a(0x01010101, y0[j], 0));
        }

        #pragma unroll
        for (u32 r = 0u; r < N_ROWS; ++r) {
            if (row0 + r < out_dim) {
                const u8* wb = row_ptr0 + (u64)r * row_bytes + (u64)kbx * 84ull;
                const u8* scales = wb;
                const u8* qs_half = wb + 16u + 32u * half_128;
                const u32 q_lo = fwe_load_u32_align4(qs_half + sub8);
                const u32 q_hi = fwe_load_u32_align4(qs_half + sub8 + 4u);
                const u32 dm_bits = fwe_load_u32_align4(wb + 80u);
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
                const float block_val = fwe_fma_f32(d, sumf_d, -term_min);
                acc[r] = fwe_ieee_add_f32(acc[r], block_val);
            }
        }
    }
    glm_store_rows_k1<N_ROWS>(acc, lane, row0, out_dim, output);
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
        const u32 a0 = fwe_load_u32_align2(wb + 96);
        const u32 a1 = fwe_load_u32_align2(wb + 100);
        const u32 tmp = fwe_load_u32_align2(wb + 104);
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

        const u64 hm64 = fwe_load_u64_align2(hm + sub8);
        const u32 hm0 = (u32)(hm64 & 0xffffffffull);
        const u32 hm1 = (u32)(hm64 >> 32u);
        const u64 qs64 = fwe_load_u64_align2(qs_half + sub8);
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

template <u32 N_ROWS>
__device__ __forceinline__ void glm_gemv_q3_k_k1_rows(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row0,
    u32 lane
) {
    const u32 nb = in_dim / 256u;
    const u64 row_bytes = (u64)nb * 110ull;
    const u8* row_ptr0 = weights + (u64)row0 * row_bytes;
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    const u32 half_128 = t / 4u;
    const u32 sub8 = 8u * (t % 4u);
    const u32 sub16 = (t % 4u) / 2u;
    float acc[N_ROWS];
    #pragma unroll
    for (u32 r = 0u; r < N_ROWS; ++r) acc[r] = 0.0f;

    if constexpr (N_ROWS > 1u) {
        if (row0 + N_ROWS <= out_dim) {
            for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
                float d8[4];
                int y0[4];
                int y1[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const u8* yb = y_q8_1 + (u64)(8u * kbx + 4u * half_128 + (u32)j) * 36ull;
                    d8[j] = glm_f16_le(yb);
                    y0[j] = glm_load_i32_align4(yb + 4u + sub8);
                    y1[j] = glm_load_i32_align4(yb + 8u + sub8);
                }

                u32 sc_a0[N_ROWS];
                u32 sc_a1[N_ROWS];
                u32 sc_tmp[N_ROWS];
                u16 d_bits[N_ROWS];
                u64 hm64[N_ROWS];
                u64 qs64[N_ROWS];
                #pragma unroll
                for (u32 r = 0u; r < N_ROWS; ++r) {
                    const u8* wb = row_ptr0 + (u64)r * row_bytes + (u64)kbx * 110ull;
                    sc_a0[r] = fwe_load_u32_align2(wb + 96u);
                    sc_a1[r] = fwe_load_u32_align2(wb + 100u);
                    sc_tmp[r] = fwe_load_u32_align2(wb + 104u);
                    d_bits[r] = fwe_load_u16_align2(wb + 108u);
                    hm64[r] = fwe_load_u64_align2(wb + sub8);
                    qs64[r] = fwe_load_u64_align2(wb + 32u + 32u * half_128 + sub8);
                }

                #pragma unroll
                for (u32 r = 0u; r < N_ROWS; ++r) {
                    const u32 kmask1 = 0x03030303u;
                    const u32 kmask2 = 0x0f0f0f0fu;
                    const u32 u0 = (sc_a0[r] & kmask2) | ((sc_tmp[r] & kmask1) << 4);
                    const u32 u1 = (sc_a1[r] & kmask2) | (((sc_tmp[r] >> 2) & kmask1) << 4);
                    const u32 u2 = ((sc_a0[r] >> 4) & kmask2) | (((sc_tmp[r] >> 4) & kmask1) << 4);
                    const u32 u3 = ((sc_a1[r] >> 4) & kmask2) | (((sc_tmp[r] >> 6) & kmask1) << 4);
                    u8 scales[16];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) scales[b] = (u8)(u0 >> (8 * b));
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) scales[4 + b] = (u8)(u1 >> (8 * b));
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) scales[8 + b] = (u8)(u2 >> (8 * b));
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) scales[12 + b] = (u8)(u3 >> (8 * b));
                    const float d = fwe_f16_to_f32(d_bits[r]);

                    const u32 hm0 = (u32)(hm64[r] & 0xffffffffull);
                    const u32 hm1 = (u32)(hm64[r] >> 32u);
                    const u32 qs0 = (u32)(qs64[r] & 0xffffffffull);
                    const u32 qs1 = (u32)(qs64[r] >> 32u);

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
                    acc[r] = fwe_fma_f32(d, sumf, acc[r]);
                }
            }
            glm_store_rows_k1<N_ROWS>(acc, lane, row0, out_dim, output);
            return;
        }
    }

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        float d8[4];
        int y0[4];
        int y1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u8* yb = y_q8_1 + (u64)(8u * kbx + 4u * half_128 + (u32)j) * 36ull;
            d8[j] = glm_f16_le(yb);
            y0[j] = glm_load_i32_align4(yb + 4u + sub8);
            y1[j] = glm_load_i32_align4(yb + 8u + sub8);
        }

        #pragma unroll
        for (u32 r = 0u; r < N_ROWS; ++r) {
            if (row0 + r < out_dim) {
                const u8* wb = row_ptr0 + (u64)r * row_bytes + (u64)kbx * 110ull;
                const u8* hm = wb;
                const u8* qs_half = wb + 32u + 32u * half_128;
                const u32 kmask1 = 0x03030303u;
                const u32 kmask2 = 0x0f0f0f0fu;
                const u32 a0 = fwe_load_u32_align2(wb + 96);
                const u32 a1 = fwe_load_u32_align2(wb + 100);
                const u32 tmp = fwe_load_u32_align2(wb + 104);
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

                const u64 hm64 = fwe_load_u64_align2(hm + sub8);
                const u32 hm0 = (u32)(hm64 & 0xffffffffull);
                const u32 hm1 = (u32)(hm64 >> 32u);
                const u64 qs64 = fwe_load_u64_align2(qs_half + sub8);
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
                acc[r] = fwe_fma_f32(d, sumf, acc[r]);
            }
        }
    }
    glm_store_rows_k1<N_ROWS>(acc, lane, row0, out_dim, output);
}

// ---------- IQ2_XS: 8 lanes per 256-element super-block (`t = lane % 8`) ----------

template <int K>
__device__ __forceinline__ void glm_gemv_iq2_xs_impl(
    const u8* __restrict__ weights,
    const u64* iq2_grid_sm,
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

template <u32 N_ROWS>
__device__ __forceinline__ void glm_gemv_iq2_xs_k1_rows(
    const u8* __restrict__ weights,
    const u64* iq2_grid_sm,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row0,
    u32 lane
) {
    const u32 nb = in_dim / 256u;
    const u64 row_bytes = (u64)nb * 74ull;
    const u8* row_ptr0 = weights + (u64)row0 * row_bytes;
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    float acc[N_ROWS];
    #pragma unroll
    for (u32 r = 0u; r < N_ROWS; ++r) acc[r] = 0.0f;

    if constexpr (N_ROWS > 1u) {
        if (row0 + N_ROWS <= out_dim) {
            for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
                const u8* yb = y_q8_1 + (u64)(8u * kbx + t) * 36ull;
                const float d8 = glm_f16_le(yb);
                const int yv0 = glm_load_i32_align4(yb + 4u);
                const int yv1 = glm_load_i32_align4(yb + 8u);
                const int yv2 = glm_load_i32_align4(yb + 12u);
                const int yv3 = glm_load_i32_align4(yb + 16u);
                const int yv4 = glm_load_i32_align4(yb + 20u);
                const int yv5 = glm_load_i32_align4(yb + 24u);
                const int yv6 = glm_load_i32_align4(yb + 28u);
                const int yv7 = glm_load_i32_align4(yb + 32u);

                u16 d_bits[N_ROWS];
                u64 codes64[N_ROWS];
                u8 sc_byte[N_ROWS];
                #pragma unroll
                for (u32 r = 0u; r < N_ROWS; ++r) {
                    const u8* wb = row_ptr0 + (u64)r * row_bytes + (u64)kbx * 74ull;
                    d_bits[r] = fwe_load_u16_align2(wb);
                    codes64[r] = fwe_load_u64_align2(wb + 2u + 8u * t);
                    sc_byte[r] = wb[66u + t];
                }

                #pragma unroll
                for (u32 r = 0u; r < N_ROWS; ++r) {
                    const float d = fwe_f16_to_f32(d_bits[r]);
                    const int ls0 = 2 * (int)(sc_byte[r] & 0x0fu) + 1;
                    const int ls1 = 2 * (int)(sc_byte[r] >> 4) + 1;

                    int sumi0 = 0;
                    {
                        const u16 c0 = (u16)(codes64[r] & 0xffffu);
                        const u64 g0 = iq2_grid_sm[c0 & 511u];
                        const u8 s0 = fwe_iq_signs_parity((u8)(c0 >> 9));
                        sumi0 = fwe_dp4a(fwe_apply_signs4((u32)(g0 & 0xffffffffull), (u8)(s0 & 0x0fu)), yv0, 0);
                        sumi0 = fwe_dp4a(fwe_apply_signs4((u32)(g0 >> 32), (u8)(s0 >> 4)), yv1, sumi0);
                        const u16 c1 = (u16)((codes64[r] >> 16u) & 0xffffu);
                        const u64 g1 = iq2_grid_sm[c1 & 511u];
                        const u8 s1 = fwe_iq_signs_parity((u8)(c1 >> 9));
                        sumi0 = fwe_dp4a(fwe_apply_signs4((u32)(g1 & 0xffffffffull), (u8)(s1 & 0x0fu)), yv2, sumi0);
                        sumi0 = fwe_dp4a(fwe_apply_signs4((u32)(g1 >> 32), (u8)(s1 >> 4)), yv3, sumi0);
                    }
                    int sumi1 = 0;
                    {
                        const u16 c2 = (u16)((codes64[r] >> 32u) & 0xffffu);
                        const u64 g2 = iq2_grid_sm[c2 & 511u];
                        const u8 s2 = fwe_iq_signs_parity((u8)(c2 >> 9));
                        sumi1 = fwe_dp4a(fwe_apply_signs4((u32)(g2 & 0xffffffffull), (u8)(s2 & 0x0fu)), yv4, 0);
                        sumi1 = fwe_dp4a(fwe_apply_signs4((u32)(g2 >> 32), (u8)(s2 >> 4)), yv5, sumi1);
                        const u16 c3 = (u16)((codes64[r] >> 48u) & 0xffffu);
                        const u64 g3 = iq2_grid_sm[c3 & 511u];
                        const u8 s3 = fwe_iq_signs_parity((u8)(c3 >> 9));
                        sumi1 = fwe_dp4a(fwe_apply_signs4((u32)(g3 & 0xffffffffull), (u8)(s3 & 0x0fu)), yv6, sumi1);
                        sumi1 = fwe_dp4a(fwe_apply_signs4((u32)(g3 >> 32), (u8)(s3 >> 4)), yv7, sumi1);
                    }
                    const int isum = ls0 * sumi0 + ls1 * sumi1;
                    const float scale = fwe_ieee_mul_f32(fwe_ieee_mul_f32(d, d8), 0.125f);
                    acc[r] = fwe_fma_f32(scale, (float)isum, acc[r]);
                }
            }
            glm_store_rows_k1<N_ROWS>(acc, lane, row0, out_dim, output);
            return;
        }
    }

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        const u8* yb = y_q8_1 + (u64)(8u * kbx + t) * 36ull;
        const float d8 = glm_f16_le(yb);
        const int yv0 = glm_load_i32_align4(yb + 4u);
        const int yv1 = glm_load_i32_align4(yb + 8u);
        const int yv2 = glm_load_i32_align4(yb + 12u);
        const int yv3 = glm_load_i32_align4(yb + 16u);
        const int yv4 = glm_load_i32_align4(yb + 20u);
        const int yv5 = glm_load_i32_align4(yb + 24u);
        const int yv6 = glm_load_i32_align4(yb + 28u);
        const int yv7 = glm_load_i32_align4(yb + 32u);

        #pragma unroll
        for (u32 r = 0u; r < N_ROWS; ++r) {
            if (row0 + r < out_dim) {
                const u8* wb = row_ptr0 + (u64)r * row_bytes + (u64)kbx * 74ull;
                const float d = glm_f16_le(wb);
                const u64 codes64 = fwe_load_u64_align2(wb + 2u + 8u * t);
                const u8 sc_byte = wb[66u + t];
                const int ls0 = 2 * (int)(sc_byte & 0x0fu) + 1;
                const int ls1 = 2 * (int)(sc_byte >> 4) + 1;

                int sumi0 = 0;
                {
                    const u16 c0 = (u16)(codes64 & 0xffffu);
                    const u64 g0 = iq2_grid_sm[c0 & 511u];
                    const u8 s0 = fwe_iq_signs_parity((u8)(c0 >> 9));
                    sumi0 = fwe_dp4a(fwe_apply_signs4((u32)(g0 & 0xffffffffull), (u8)(s0 & 0x0fu)), yv0, 0);
                    sumi0 = fwe_dp4a(fwe_apply_signs4((u32)(g0 >> 32), (u8)(s0 >> 4)), yv1, sumi0);
                    const u16 c1 = (u16)((codes64 >> 16u) & 0xffffu);
                    const u64 g1 = iq2_grid_sm[c1 & 511u];
                    const u8 s1 = fwe_iq_signs_parity((u8)(c1 >> 9));
                    sumi0 = fwe_dp4a(fwe_apply_signs4((u32)(g1 & 0xffffffffull), (u8)(s1 & 0x0fu)), yv2, sumi0);
                    sumi0 = fwe_dp4a(fwe_apply_signs4((u32)(g1 >> 32), (u8)(s1 >> 4)), yv3, sumi0);
                }
                int sumi1 = 0;
                {
                    const u16 c2 = (u16)((codes64 >> 32u) & 0xffffu);
                    const u64 g2 = iq2_grid_sm[c2 & 511u];
                    const u8 s2 = fwe_iq_signs_parity((u8)(c2 >> 9));
                    sumi1 = fwe_dp4a(fwe_apply_signs4((u32)(g2 & 0xffffffffull), (u8)(s2 & 0x0fu)), yv4, 0);
                    sumi1 = fwe_dp4a(fwe_apply_signs4((u32)(g2 >> 32), (u8)(s2 >> 4)), yv5, sumi1);
                    const u16 c3 = (u16)((codes64 >> 48u) & 0xffffu);
                    const u64 g3 = iq2_grid_sm[c3 & 511u];
                    const u8 s3 = fwe_iq_signs_parity((u8)(c3 >> 9));
                    sumi1 = fwe_dp4a(fwe_apply_signs4((u32)(g3 & 0xffffffffull), (u8)(s3 & 0x0fu)), yv6, sumi1);
                    sumi1 = fwe_dp4a(fwe_apply_signs4((u32)(g3 >> 32), (u8)(s3 >> 4)), yv7, sumi1);
                }
                const int isum = ls0 * sumi0 + ls1 * sumi1;
                const float scale = fwe_ieee_mul_f32(fwe_ieee_mul_f32(d, d8), 0.125f);
                acc[r] = fwe_fma_f32(scale, (float)isum, acc[r]);
            }
        }
    }
    glm_store_rows_k1<N_ROWS>(acc, lane, row0, out_dim, output);
}

// ---------- IQ3_XXS: 8 lanes per 256-element super-block (`t = lane % 8`) ----------

template <int K>
__device__ __forceinline__ void glm_gemv_iq3_xxs_impl(
    const u8* __restrict__ weights,
    const u32* iq3_grid_sm,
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
        const u64 qs64 = fwe_load_u64_align2(wb + 2u + 8u * t);
        const u32 aux32 = fwe_load_u32_align2(wb + 66u + 4u * t);
        const int ls = (int)(aux32 >> 28) * 2 + 1;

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

template <u32 N_ROWS>
__device__ __forceinline__ void glm_gemv_iq3_xxs_k1_rows(
    const u8* __restrict__ weights,
    const u32* iq3_grid_sm,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row0,
    u32 lane
) {
    const u32 nb = in_dim / 256u;
    const u64 row_bytes = (u64)nb * 98ull;
    const u8* row_ptr0 = weights + (u64)row0 * row_bytes;
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    float acc[N_ROWS];
    #pragma unroll
    for (u32 r = 0u; r < N_ROWS; ++r) acc[r] = 0.0f;

    if constexpr (N_ROWS > 1u) {
        if (row0 + N_ROWS <= out_dim) {
            for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
                const u8* yb = y_q8_1 + (u64)(8u * kbx + t) * 36ull;
                const float d8 = glm_f16_le(yb);
                int yv[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    yv[i] = glm_load_i32_align4(yb + 4u + 4u * (u32)i);
                }

                u16 d_bits[N_ROWS];
                u64 qs64[N_ROWS];
                u32 aux32[N_ROWS];
                #pragma unroll
                for (u32 r = 0u; r < N_ROWS; ++r) {
                    const u8* wb = row_ptr0 + (u64)r * row_bytes + (u64)kbx * 98ull;
                    d_bits[r] = fwe_load_u16_align2(wb);
                    qs64[r] = fwe_load_u64_align2(wb + 2u + 8u * t);
                    aux32[r] = fwe_load_u32_align2(wb + 66u + 4u * t);
                }

                #pragma unroll
                for (u32 r = 0u; r < N_ROWS; ++r) {
                    const float d = fwe_f16_to_f32(d_bits[r]);
                    const int ls = (int)(aux32[r] >> 28) * 2 + 1;

                    int sumi = 0;
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const u8 signs = fwe_iq_signs_parity((u8)((aux32[r] >> (7 * l)) & 127u));
                        const u32 grid1 = iq3_grid_sm[(qs64[r] >> (16u * (u32)l)) & 0xffu];
                        const u32 grid2 = iq3_grid_sm[(qs64[r] >> (16u * (u32)l + 8u)) & 0xffu];
                        sumi = fwe_dp4a(fwe_apply_signs4(grid1, (u8)(signs & 0x0fu)), yv[2 * l], sumi);
                        sumi = fwe_dp4a(fwe_apply_signs4(grid2, (u8)(signs >> 4)), yv[2 * l + 1], sumi);
                    }
                    const int isum = ls * sumi;
                    const float scale = fwe_ieee_mul_f32(fwe_ieee_mul_f32(d, d8), 0.25f);
                    acc[r] = fwe_fma_f32(scale, (float)isum, acc[r]);
                }
            }
            glm_store_rows_k1<N_ROWS>(acc, lane, row0, out_dim, output);
            return;
        }
    }

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        const u8* yb = y_q8_1 + (u64)(8u * kbx + t) * 36ull;
        const float d8 = glm_f16_le(yb);
        int yv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            yv[i] = glm_load_i32_align4(yb + 4u + 4u * (u32)i);
        }

        #pragma unroll
        for (u32 r = 0u; r < N_ROWS; ++r) {
            if (row0 + r < out_dim) {
                const u8* wb = row_ptr0 + (u64)r * row_bytes + (u64)kbx * 98ull;
                const float d = glm_f16_le(wb);
                const u64 qs64 = fwe_load_u64_align2(wb + 2u + 8u * t);
                const u32 aux32 = fwe_load_u32_align2(wb + 66u + 4u * t);
                const int ls = (int)(aux32 >> 28) * 2 + 1;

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
                acc[r] = fwe_fma_f32(scale, (float)isum, acc[r]);
            }
        }
    }
    glm_store_rows_k1<N_ROWS>(acc, lane, row0, out_dim, output);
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
        const u32 hdr0 = fwe_load_u32_align4(wb);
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
            const u32 q4 = fwe_load_u32_align4(qs_t + 4u * (u32)g);
            fwe_unpack_iq4nl_x8(q4, &w_lo[g], &w_hi[g]);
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

template <u32 N_ROWS>
__device__ __forceinline__ void glm_gemv_iq4_xs_k1_rows(
    const u8* __restrict__ weights,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 row0,
    u32 lane
) {
    const u32 nb = in_dim / 256u;
    const u64 row_bytes = (u64)nb * 136ull;
    const u8* row_ptr0 = weights + (u64)row0 * row_bytes;
    const u32 kbx0 = lane / 8u;
    const u32 t = lane % 8u;
    float acc[N_ROWS];
    #pragma unroll
    for (u32 r = 0u; r < N_ROWS; ++r) acc[r] = 0.0f;

    if constexpr (N_ROWS > 1u) {
        if (row0 + N_ROWS <= out_dim) {
            for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
                const u8* yb = y_q8_1 + (u64)(8u * kbx + t) * 36ull;
                const float d8 = glm_f16_le(yb);
                int y_lo[4];
                int y_hi[4];
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    y_lo[g] = glm_load_i32_align4(yb + 4u + 4u * (u32)g);
                    y_hi[g] = glm_load_i32_align4(yb + 20u + 4u * (u32)g);
                }

                u32 hdr0[N_ROWS];
                u32 sc_l32[N_ROWS];
                u32 q4[N_ROWS][4];
                #pragma unroll
                for (u32 r = 0u; r < N_ROWS; ++r) {
                    const u8* wb = row_ptr0 + (u64)r * row_bytes + (u64)kbx * 136ull;
                    const u8* qs_t = wb + 8u + 16u * t;
                    hdr0[r] = fwe_load_u32_align4(wb);
                    sc_l32[r] = fwe_load_u32_align4(wb + 4u);
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        q4[r][g] = fwe_load_u32_align4(qs_t + 4u * (u32)g);
                    }
                }

                #pragma unroll
                for (u32 r = 0u; r < N_ROWS; ++r) {
                    const float d = fwe_f16_to_f32((u16)(hdr0[r] & 0xffffu));
                    const u16 scales_h = (u16)(hdr0[r] >> 16);
                    const int low = (int)((sc_l32[r] >> (4u * t)) & 0x0fu);
                    const int high = (int)((scales_h >> (2u * t)) & 0x03u);
                    const int sub_scale = (int)((u32)(low | (high << 4))) - 32;

                    int sumi = 0;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        int w_lo;
                        int w_hi;
                        fwe_unpack_iq4nl_x8(q4[r][g], &w_lo, &w_hi);
                        sumi = fwe_dp4a(w_lo, y_lo[g], sumi);
                        sumi = fwe_dp4a(w_hi, y_hi[g], sumi);
                    }
                    const int isum = sub_scale * sumi;
                    const float scale = fwe_ieee_mul_f32(d, d8);
                    acc[r] = fwe_fma_f32(scale, (float)isum, acc[r]);
                }
            }
            glm_store_rows_k1<N_ROWS>(acc, lane, row0, out_dim, output);
            return;
        }
    }

    for (u32 kbx = kbx0; kbx < nb; kbx += 4u) {
        const u8* yb = y_q8_1 + (u64)(8u * kbx + t) * 36ull;
        const float d8 = glm_f16_le(yb);
        int y_lo[4];
        int y_hi[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            y_lo[g] = glm_load_i32_align4(yb + 4u + 4u * (u32)g);
            y_hi[g] = glm_load_i32_align4(yb + 20u + 4u * (u32)g);
        }

        #pragma unroll
        for (u32 r = 0u; r < N_ROWS; ++r) {
            if (row0 + r < out_dim) {
                const u8* wb = row_ptr0 + (u64)r * row_bytes + (u64)kbx * 136ull;
                const u32 hdr0 = fwe_load_u32_align4(wb);
                const float d = fwe_f16_to_f32((u16)(hdr0 & 0xffffu));
                const u16 scales_h = (u16)(hdr0 >> 16);
                const u8* scales_l = wb + 4;
                const u8* qs_t = wb + 8u + 16u * t;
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
                    fwe_unpack_iq4nl_x8(fwe_load_u32_align4(qs_t + 4u * (u32)g), &w_lo, &w_hi);
                    sumi = fwe_dp4a(w_lo, y_lo[g], sumi);
                    sumi = fwe_dp4a(w_hi, y_hi[g], sumi);
                }
                const int isum = sub_scale * sumi;
                const float scale = fwe_ieee_mul_f32(d, d8);
                acc[r] = fwe_fma_f32(scale, (float)isum, acc[r]);
            }
        }
    }
    glm_store_rows_k1<N_ROWS>(acc, lane, row0, out_dim, output);
}

// ---------- Existing `*_k_col` Single-Matrix Entries (9 entry points) ----------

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

#define GLM_STAGE_IQ2_GRID() \
    __shared__ u64 sm_iq2_grid[512]; \
    { \
        const u32 _tid = threadIdx.y * blockDim.x + threadIdx.x; \
        const u32 _nth = blockDim.x * blockDim.y; \
        for (u32 _i = _tid; _i < 512u; _i += _nth) { \
            sm_iq2_grid[_i] = fwe_ldg(iq2_grid + _i); \
        } \
        __syncthreads(); \
    }

#define GLM_STAGE_IQ3_GRID() \
    __shared__ u32 sm_iq3_grid[256]; \
    { \
        const u32 _tid = threadIdx.y * blockDim.x + threadIdx.x; \
        const u32 _nth = blockDim.x * blockDim.y; \
        for (u32 _i = _tid; _i < 256u; _i += _nth) { \
            sm_iq3_grid[_i] = fwe_ldg(iq3_grid + _i); \
        } \
        __syncthreads(); \
    }

#define GLM_GEMV_ENTRY(NAME, IMPL) \
    extern "C" __global__ __launch_bounds__(128) void NAME( \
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

extern "C" __global__ __launch_bounds__(128) void fwe_glm_gemv_iq2_xs_k_col(
    const u8* __restrict__ weights,
    const u64* __restrict__ iq2_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 k
) {
    GLM_STAGE_IQ2_GRID()
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim) return;
    GLM_RUN_K_COL_GRID_POW2(
        glm_gemv_iq2_xs_impl, weights, sm_iq2_grid, y_q8_1, output, in_dim, out_dim, row, lane, k
    );
}

extern "C" __global__ __launch_bounds__(128) void fwe_glm_gemv_iq3_xxs_k_col(
    const u8* __restrict__ weights,
    const u32* __restrict__ iq3_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim,
    u32 k
) {
    GLM_STAGE_IQ3_GRID()
    const u32 row = blockIdx.x * blockDim.y + threadIdx.y;
    const u32 lane = threadIdx.x;
    if (row >= out_dim) return;
    GLM_RUN_K_COL_GRID_POW2(
        glm_gemv_iq3_xxs_impl, weights, sm_iq3_grid, y_q8_1, output, in_dim, out_dim, row, lane, k
    );
}

GLM_GEMV_ENTRY(fwe_glm_gemv_iq4_xs_k_col, glm_gemv_iq4_xs_impl)

// ---------- Existing Batched Multi-Projection `*_k_col` Entries (9 entry points) ----------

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
    extern "C" __global__ __launch_bounds__(128) void NAME( \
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

extern "C" __global__ __launch_bounds__(128) void fwe_glm_multi_gemv_iq2_xs_k_col(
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
    GLM_STAGE_IQ2_GRID()
    GLM_MULTI_GEMV_SELECT_MAT()
    GLM_RUN_K_COL_GRID_POW2(
        glm_gemv_iq2_xs_impl, w, sm_iq2_grid, y_q8_1, o, in_dim, out_dim, local_row, lane, k
    );
}

extern "C" __global__ __launch_bounds__(128) void fwe_glm_multi_gemv_iq3_xxs_k_col(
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
    GLM_STAGE_IQ3_GRID()
    GLM_MULTI_GEMV_SELECT_MAT()
    GLM_RUN_K_COL_GRID_POW2(
        glm_gemv_iq3_xxs_impl, w, sm_iq3_grid, y_q8_1, o, in_dim, out_dim, local_row, lane, k
    );
}

GLM_MULTI_GEMV_ENTRY(fwe_glm_multi_gemv_iq4_xs_k_col, glm_gemv_iq4_xs_impl)

// ---------- Dedicated Multi-Row `K = 1` Single-Matrix Entries (9 entry points) ----------
// Launch: `block = (32, 4, 1)`, `grid = (ceil_div(out_dim, blockDim.y * N_ROWS), 1, 1)`.
// `N_ROWS = 2` for `q8_0, q4_k, q5_k, q6_k, q2_k, q3_k`; `N_ROWS = 4` for `iq2_xs, iq3_xxs, iq4_xs`.

#define GLM_GEMV_K1_ENTRY(NAME, IMPL_K1, N_ROWS) \
    extern "C" __global__ FWE_GLM_K1_LAUNCH_BOUNDS void NAME( \
        const u8* __restrict__ weights, \
        const u8* __restrict__ y_q8_1, \
        float* __restrict__ output, \
        u32 in_dim, \
        u32 out_dim \
    ) { \
        const u32 row0 = (blockIdx.x * blockDim.y + threadIdx.y) * (u32)(N_ROWS); \
        const u32 lane = threadIdx.x; \
        if (row0 >= out_dim) return; \
        IMPL_K1<(N_ROWS)>(weights, y_q8_1, output, in_dim, out_dim, row0, lane); \
    }

GLM_GEMV_K1_ENTRY(fwe_glm_gemv_q8_0_k1,   glm_gemv_q8_0_k1_rows,   2)
GLM_GEMV_K1_ENTRY(fwe_glm_gemv_q4_k_k1,   glm_gemv_q4_k_k1_rows,   2)
GLM_GEMV_K1_ENTRY(fwe_glm_gemv_q5_k_k1,   glm_gemv_q5_k_k1_rows,   2)
GLM_GEMV_K1_ENTRY(fwe_glm_gemv_q6_k_k1,   glm_gemv_q6_k_k1_rows,   2)
GLM_GEMV_K1_ENTRY(fwe_glm_gemv_q2_k_k1,   glm_gemv_q2_k_k1_rows,   2)
GLM_GEMV_K1_ENTRY(fwe_glm_gemv_q3_k_k1,   glm_gemv_q3_k_k1_rows,   2)
GLM_GEMV_K1_ENTRY(fwe_glm_gemv_iq4_xs_k1, glm_gemv_iq4_xs_k1_rows, 4)

extern "C" __global__ FWE_GLM_K1_LAUNCH_BOUNDS void fwe_glm_gemv_iq2_xs_k1(
    const u8* __restrict__ weights,
    const u64* __restrict__ iq2_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim
) {
    GLM_STAGE_IQ2_GRID()
    const u32 row0 = (blockIdx.x * blockDim.y + threadIdx.y) * 4u;
    const u32 lane = threadIdx.x;
    if (row0 >= out_dim) return;
    glm_gemv_iq2_xs_k1_rows<4>(weights, sm_iq2_grid, y_q8_1, output, in_dim, out_dim, row0, lane);
}

extern "C" __global__ FWE_GLM_K1_LAUNCH_BOUNDS void fwe_glm_gemv_iq3_xxs_k1(
    const u8* __restrict__ weights,
    const u32* __restrict__ iq3_grid,
    const u8* __restrict__ y_q8_1,
    float* __restrict__ output,
    u32 in_dim,
    u32 out_dim
) {
    GLM_STAGE_IQ3_GRID()
    const u32 row0 = (blockIdx.x * blockDim.y + threadIdx.y) * 4u;
    const u32 lane = threadIdx.x;
    if (row0 >= out_dim) return;
    glm_gemv_iq3_xxs_k1_rows<4>(weights, sm_iq3_grid, y_q8_1, output, in_dim, out_dim, row0, lane);
}

// ---------- Dedicated Multi-Row `K = 1` Multi-Matrix Entries (9 entry points) ----------
// Launch: `block = (32, 4, 1)`, `grid = (ceil_div(total_rows, blockDim.y * N_ROWS), 1, 1)`.

__device__ __forceinline__ bool glm_select_mat_row(
    u32 gr,
    u32 n_mats,
    const u8* w0, float* o0, u32 end0,
    const u8* w1, float* o1, u32 end1,
    const u8* w2, float* o2, u32 end2,
    const u8* w3, float* o3, u32 end3,
    const u8* w4, float* o4, u32 end4,
    const u8* w5, float* o5, u32 end5,
    const u8** w_out,
    float** o_out,
    u32* start_out,
    u32* end_out
) {
    if (n_mats >= 1u && gr < end0) {
        *w_out = w0; *o_out = o0; *start_out = 0u; *end_out = end0; return true;
    } else if (n_mats >= 2u && gr < end1) {
        *w_out = w1; *o_out = o1; *start_out = end0; *end_out = end1; return true;
    } else if (n_mats >= 3u && gr < end2) {
        *w_out = w2; *o_out = o2; *start_out = end1; *end_out = end2; return true;
    } else if (n_mats >= 4u && gr < end3) {
        *w_out = w3; *o_out = o3; *start_out = end2; *end_out = end3; return true;
    } else if (n_mats >= 5u && gr < end4) {
        *w_out = w4; *o_out = o4; *start_out = end3; *end_out = end4; return true;
    } else if (n_mats >= 6u && gr < end5) {
        *w_out = w5; *o_out = o5; *start_out = end4; *end_out = end5; return true;
    }
    return false;
}

__device__ __forceinline__ u32 glm_multi_total_rows(
    u32 n_mats, u32 end0, u32 end1, u32 end2, u32 end3, u32 end4, u32 end5
) {
    if (n_mats >= 6u) return end5;
    if (n_mats == 5u) return end4;
    if (n_mats == 4u) return end3;
    if (n_mats == 3u) return end2;
    if (n_mats == 2u) return end1;
    if (n_mats == 1u) return end0;
    return 0u;
}

#define GLM_MULTI_GEMV_K1_ENTRY(NAME, IMPL_K1, N_ROWS) \
    extern "C" __global__ FWE_GLM_K1_LAUNCH_BOUNDS void NAME( \
        const u8* __restrict__ w0, float* __restrict__ o0, u32 end0, \
        const u8* __restrict__ w1, float* __restrict__ o1, u32 end1, \
        const u8* __restrict__ w2, float* __restrict__ o2, u32 end2, \
        const u8* __restrict__ w3, float* __restrict__ o3, u32 end3, \
        const u8* __restrict__ w4, float* __restrict__ o4, u32 end4, \
        const u8* __restrict__ w5, float* __restrict__ o5, u32 end5, \
        const u8* __restrict__ y_q8_1, \
        u32 n_mats, \
        u32 in_dim \
    ) { \
        const u32 global_row0 = (blockIdx.x * blockDim.y + threadIdx.y) * (u32)(N_ROWS); \
        const u32 lane = threadIdx.x; \
        const u32 total_rows = glm_multi_total_rows(n_mats, end0, end1, end2, end3, end4, end5); \
        if (global_row0 >= total_rows) return; \
        const u8* w_m = nullptr; \
        float* o_m = nullptr; \
        u32 start_m = 0u; \
        u32 end_m = 0u; \
        if (!glm_select_mat_row( \
                global_row0, n_mats, \
                w0, o0, end0, w1, o1, end1, w2, o2, end2, \
                w3, o3, end3, w4, o4, end4, w5, o5, end5, \
                &w_m, &o_m, &start_m, &end_m)) { \
            return; \
        } \
        if (global_row0 + (u32)(N_ROWS) <= end_m || end_m == total_rows) { \
            IMPL_K1<(N_ROWS)>( \
                w_m, y_q8_1, o_m, in_dim, end_m - start_m, global_row0 - start_m, lane \
            ); \
        } else { \
            for (u32 r = 0u; r < (u32)(N_ROWS); ++r) { \
                const u32 gr = global_row0 + r; \
                if (gr >= total_rows) break; \
                const u8* wr = nullptr; \
                float* or_ptr = nullptr; \
                u32 sr = 0u; \
                u32 er = 0u; \
                if (glm_select_mat_row( \
                        gr, n_mats, \
                        w0, o0, end0, w1, o1, end1, w2, o2, end2, \
                        w3, o3, end3, w4, o4, end4, w5, o5, end5, \
                        &wr, &or_ptr, &sr, &er)) { \
                    IMPL_K1<1>(wr, y_q8_1, or_ptr, in_dim, er - sr, gr - sr, lane); \
                } \
            } \
        } \
    }

GLM_MULTI_GEMV_K1_ENTRY(fwe_glm_multi_gemv_q8_0_k1,   glm_gemv_q8_0_k1_rows,   2)
GLM_MULTI_GEMV_K1_ENTRY(fwe_glm_multi_gemv_q4_k_k1,   glm_gemv_q4_k_k1_rows,   2)
GLM_MULTI_GEMV_K1_ENTRY(fwe_glm_multi_gemv_q5_k_k1,   glm_gemv_q5_k_k1_rows,   2)
GLM_MULTI_GEMV_K1_ENTRY(fwe_glm_multi_gemv_q6_k_k1,   glm_gemv_q6_k_k1_rows,   2)
GLM_MULTI_GEMV_K1_ENTRY(fwe_glm_multi_gemv_q2_k_k1,   glm_gemv_q2_k_k1_rows,   2)
GLM_MULTI_GEMV_K1_ENTRY(fwe_glm_multi_gemv_q3_k_k1,   glm_gemv_q3_k_k1_rows,   2)
GLM_MULTI_GEMV_K1_ENTRY(fwe_glm_multi_gemv_iq4_xs_k1, glm_gemv_iq4_xs_k1_rows, 4)

extern "C" __global__ FWE_GLM_K1_LAUNCH_BOUNDS void fwe_glm_multi_gemv_iq2_xs_k1(
    const u8* __restrict__ w0, float* __restrict__ o0, u32 end0,
    const u8* __restrict__ w1, float* __restrict__ o1, u32 end1,
    const u8* __restrict__ w2, float* __restrict__ o2, u32 end2,
    const u8* __restrict__ w3, float* __restrict__ o3, u32 end3,
    const u8* __restrict__ w4, float* __restrict__ o4, u32 end4,
    const u8* __restrict__ w5, float* __restrict__ o5, u32 end5,
    const u64* __restrict__ iq2_grid,
    const u8* __restrict__ y_q8_1,
    u32 n_mats,
    u32 in_dim
) {
    GLM_STAGE_IQ2_GRID()
    const u32 global_row0 = (blockIdx.x * blockDim.y + threadIdx.y) * 4u;
    const u32 lane = threadIdx.x;
    const u32 total_rows = glm_multi_total_rows(n_mats, end0, end1, end2, end3, end4, end5);
    if (global_row0 >= total_rows) return;
    const u8* w_m = nullptr;
    float* o_m = nullptr;
    u32 start_m = 0u;
    u32 end_m = 0u;
    if (!glm_select_mat_row(
            global_row0, n_mats,
            w0, o0, end0, w1, o1, end1, w2, o2, end2,
            w3, o3, end3, w4, o4, end4, w5, o5, end5,
            &w_m, &o_m, &start_m, &end_m)) {
        return;
    }
    if (global_row0 + 4u <= end_m || end_m == total_rows) {
        glm_gemv_iq2_xs_k1_rows<4>(
            w_m, sm_iq2_grid, y_q8_1, o_m, in_dim, end_m - start_m, global_row0 - start_m, lane
        );
    } else {
        for (u32 r = 0u; r < 4u; ++r) {
            const u32 gr = global_row0 + r;
            if (gr >= total_rows) break;
            const u8* wr = nullptr;
            float* or_ptr = nullptr;
            u32 sr = 0u;
            u32 er = 0u;
            if (glm_select_mat_row(
                    gr, n_mats,
                    w0, o0, end0, w1, o1, end1, w2, o2, end2,
                    w3, o3, end3, w4, o4, end4, w5, o5, end5,
                    &wr, &or_ptr, &sr, &er)) {
                glm_gemv_iq2_xs_k1_rows<1>(
                    wr, sm_iq2_grid, y_q8_1, or_ptr, in_dim, er - sr, gr - sr, lane
                );
            }
        }
    }
}

extern "C" __global__ FWE_GLM_K1_LAUNCH_BOUNDS void fwe_glm_multi_gemv_iq3_xxs_k1(
    const u8* __restrict__ w0, float* __restrict__ o0, u32 end0,
    const u8* __restrict__ w1, float* __restrict__ o1, u32 end1,
    const u8* __restrict__ w2, float* __restrict__ o2, u32 end2,
    const u8* __restrict__ w3, float* __restrict__ o3, u32 end3,
    const u8* __restrict__ w4, float* __restrict__ o4, u32 end4,
    const u8* __restrict__ w5, float* __restrict__ o5, u32 end5,
    const u32* __restrict__ iq3_grid,
    const u8* __restrict__ y_q8_1,
    u32 n_mats,
    u32 in_dim
) {
    GLM_STAGE_IQ3_GRID()
    const u32 global_row0 = (blockIdx.x * blockDim.y + threadIdx.y) * 4u;
    const u32 lane = threadIdx.x;
    const u32 total_rows = glm_multi_total_rows(n_mats, end0, end1, end2, end3, end4, end5);
    if (global_row0 >= total_rows) return;
    const u8* w_m = nullptr;
    float* o_m = nullptr;
    u32 start_m = 0u;
    u32 end_m = 0u;
    if (!glm_select_mat_row(
            global_row0, n_mats,
            w0, o0, end0, w1, o1, end1, w2, o2, end2,
            w3, o3, end3, w4, o4, end4, w5, o5, end5,
            &w_m, &o_m, &start_m, &end_m)) {
        return;
    }
    if (global_row0 + 4u <= end_m || end_m == total_rows) {
        glm_gemv_iq3_xxs_k1_rows<4>(
            w_m, sm_iq3_grid, y_q8_1, o_m, in_dim, end_m - start_m, global_row0 - start_m, lane
        );
    } else {
        for (u32 r = 0u; r < 4u; ++r) {
            const u32 gr = global_row0 + r;
            if (gr >= total_rows) break;
            const u8* wr = nullptr;
            float* or_ptr = nullptr;
            u32 sr = 0u;
            u32 er = 0u;
            if (glm_select_mat_row(
                    gr, n_mats,
                    w0, o0, end0, w1, o1, end1, w2, o2, end2,
                    w3, o3, end3, w4, o4, end4, w5, o5, end5,
                    &wr, &or_ptr, &sr, &er)) {
                glm_gemv_iq3_xxs_k1_rows<1>(
                    wr, sm_iq3_grid, y_q8_1, or_ptr, in_dim, er - sr, gr - sr, lane
                );
            }
        }
    }
}
