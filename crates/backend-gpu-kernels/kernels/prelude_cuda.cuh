// Per-vendor device prelude for NVIDIA NVRTC runtime compilation.
// Zero external `#include` dependencies: relies strictly on NVRTC built-in device declarations.

#ifndef FWE_DEVICE_PRELUDE_H
#define FWE_DEVICE_PRELUDE_H

#if !defined(__CUDACC_RTC__) && !defined(__CUDACC__) && !defined(__HIP_DEVICE_COMPILE__) && \
    !defined(__HIPCC__) && !defined(__HIPCC_RTC__) && !defined(__launch_bounds__)
#define __launch_bounds__(...)
#endif

typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define FWE_WARP 32u

typedef unsigned long long fwe_lane_mask_t;
constexpr fwe_lane_mask_t FWE_FULL_MASK = 0xffffffffffffffffull;

template <typename T>
__device__ __forceinline__ T fwe_ldg(const T* p) {
    return __ldg(p);
}

__device__ __forceinline__ u16 fwe_load_u16_align2(const u8* p) {
#if defined(__CUDACC_RTC__) || defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return fwe_ldg((const u16*)p);
#else
    return (u16)p[0] | ((u16)p[1] << 8);
#endif
}

__device__ __forceinline__ u32 fwe_load_u32_align4(const u8* p) {
#if defined(__CUDACC_RTC__) || defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return fwe_ldg((const u32*)p);
#else
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
#endif
}

__device__ __forceinline__ u32 fwe_load_u32_align2(const u8* p) {
#if defined(__CUDACC_RTC__) || defined(__CUDA_ARCH__)
    return (u32)fwe_load_u16_align2(p) | ((u32)fwe_load_u16_align2(p + 2u) << 16);
#else
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
#endif
}

__device__ __forceinline__ u64 fwe_load_u64_align2(const u8* p) {
    return (u64)fwe_load_u32_align2(p) | ((u64)fwe_load_u32_align2(p + 4u) << 32);
}

// Branchless 6-op SWAR byte-wise sign negation: negates byte `k` of `g4` iff `(s4 >> k) & 1`.
__device__ __forceinline__ int fwe_apply_signs4(u32 g4, u8 s4) {
    const u32 t = ((u32)(s4 & 0x0fu) * 0x10204080u) & 0x80808080u;
    const u32 sign_ones = t >> 7u;
    const u32 sign_mask = (t - sign_ones) | t;
    const u32 x = g4 ^ sign_mask;
    return (int)(((x & 0x7f7f7f7fu) + sign_ones) ^ (x & 0x80808080u));
}

static __device__ __constant__ i8 FWE_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// Unpacks 4 packed nibble bytes (`q4`) into 4 low-nibble (`*out_lo`) and 4 high-nibble (`*out_hi`)
// signed `i8` `KVALUES_IQ4NL` values.
__device__ __forceinline__ void fwe_unpack_iq4nl_x8(u32 q4, int* out_lo, int* out_hi) {
    const u32 b0 = q4 & 0xffu;
    const u32 b1 = (q4 >> 8u) & 0xffu;
    const u32 b2 = (q4 >> 16u) & 0xffu;
    const u32 b3 = (q4 >> 24u) & 0xffu;
    *out_lo = (int)(
        ((u32)(u8)FWE_KVALUES_IQ4NL[b0 & 0x0fu])
        | (((u32)(u8)FWE_KVALUES_IQ4NL[b1 & 0x0fu]) << 8u)
        | (((u32)(u8)FWE_KVALUES_IQ4NL[b2 & 0x0fu]) << 16u)
        | (((u32)(u8)FWE_KVALUES_IQ4NL[b3 & 0x0fu]) << 24u)
    );
    *out_hi = (int)(
        ((u32)(u8)FWE_KVALUES_IQ4NL[b0 >> 4u])
        | (((u32)(u8)FWE_KVALUES_IQ4NL[b1 >> 4u]) << 8u)
        | (((u32)(u8)FWE_KVALUES_IQ4NL[b2 >> 4u]) << 16u)
        | (((u32)(u8)FWE_KVALUES_IQ4NL[b3 >> 4u]) << 24u)
    );
}

template <typename T>
__device__ __forceinline__ T fwe_shfl_sync(
    fwe_lane_mask_t mask,
    T val,
    int src_lane,
    int width = (int)FWE_WARP
) {
    return __shfl_sync((unsigned int)mask, val, src_lane, width);
}

template <typename T>
__device__ __forceinline__ T fwe_shfl_down_sync(
    fwe_lane_mask_t mask,
    T val,
    unsigned int delta,
    int width = (int)FWE_WARP
) {
    return __shfl_down_sync((unsigned int)mask, val, delta, width);
}

template <typename T>
__device__ __forceinline__ T fwe_shfl_xor_sync(
    fwe_lane_mask_t mask,
    T val,
    int lane_mask,
    int width = (int)FWE_WARP
) {
    return __shfl_xor_sync((unsigned int)mask, val, lane_mask, width);
}

__device__ __forceinline__ fwe_lane_mask_t fwe_ballot_sync(
    fwe_lane_mask_t mask,
    int predicate
) {
    return (fwe_lane_mask_t)__ballot_sync((unsigned int)mask, predicate);
}

__device__ __forceinline__ float fwe_f16_to_f32(u16 bits) {
#if defined(__CUDACC_RTC__) || defined(__CUDA_ARCH__)
    float res;
    asm("cvt.f32.f16 %0, %1;" : "=f"(res) : "h"(bits));
    return res;
#else
    return (float)__builtin_bit_cast(_Float16, bits);
#endif
}

__device__ __forceinline__ void fwe_get_scale_min_k4(int j, const u8* q, u8* d, u8* m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (q[j + 4] & 0x0fu) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ int fwe_dp4a(int a, int b, int c) {
#if defined(__CUDACC_RTC__) || defined(__CUDA_ARCH__)
    int res;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
#else
    return __dp4a(a, b, c);
#endif
}

__device__ __forceinline__ u32 fwe_popc32(u32 x) {
    return (u32)__popc(x);
}

__device__ __forceinline__ u8 fwe_iq_signs_parity(u8 idx7) {
    const u8 v = idx7 & 0x7fu;
    return v | (u8)((fwe_popc32(v) & 1u) << 7);
}


__device__ __forceinline__ u32 fwe_clz32(u32 x) {
    return (u32)__clz((int)x);
}

__device__ __forceinline__ float fwe_uint_as_float(u32 bits) {
    return __uint_as_float(bits);
}

__device__ __forceinline__ u32 fwe_float_as_uint(float x) {
    return __float_as_uint(x);
}

__device__ __forceinline__ float fwe_int_as_float(int bits) {
    return __int_as_float(bits);
}

__device__ __forceinline__ bool fwe_isfinite_f32(float x) {
    return (fwe_float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}

// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even matching `fwe_core::quant::f32_to_f16`.
__device__ __forceinline__ u16 fwe_f32_to_f16(float x) {
    const u32 bits = fwe_float_as_uint(x);
    const u16 sign = (u16)((bits >> 16) & 0x8000u);
    const int exp = (int)((bits >> 23) & 0xffu);
    const u32 frac = bits & 0x007fffffu;

    if (exp == 0xff) {
        if (frac == 0u) {
            return (u16)(sign | 0x7c00u);
        }
        u16 payload = (u16)(frac >> 13);
        if (payload == 0u) payload = 1u;
        return (u16)(sign | 0x7e00u | payload);
    }

    const int unbiased = exp - 127;
    if (unbiased > 15) {
        return (u16)(sign | 0x7c00u);
    }
    if (unbiased < -25) {
        return sign;
    }
    if (unbiased < -14) {
        const u32 mant = frac | 0x00800000u;
        const u32 shift = (u32)(-14 - unbiased) + 13u;
        const u32 half = 1u << (shift - 1u);
        const u32 rem = mant & ((1u << shift) - 1u);
        u32 rounded = mant >> shift;
        if (rem > half || (rem == half && (rounded & 1u) != 0u)) {
            rounded += 1u;
        }
        return (u16)(sign | (u16)rounded);
    }

    const u32 exp16 = (u32)(unbiased + 15);
    const u32 rem = frac & 0x1fffu;
    u32 rounded = frac >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (rounded & 1u) != 0u)) {
        rounded += 1u;
        if (rounded == 0x0400u) {
            const u32 next_exp = exp16 + 1u;
            if (next_exp >= 31u) {
                return (u16)(sign | 0x7c00u);
            }
            return (u16)(sign | ((u16)next_exp << 10));
        }
    }
    return (u16)(sign | ((u16)exp16 << 10) | (u16)rounded);
}

__device__ __forceinline__ float fwe_fma_f32(float a, float b, float c) {
    return fmaf(a, b, c);
}

__device__ __forceinline__ double fwe_fma_f64(double a, double b, double c) {
    return fma(a, b, c);
}

__device__ __forceinline__ float fwe_ieee_add_f32(float a, float b) {
    return __fadd_rn(a, b);
}

__device__ __forceinline__ float fwe_ieee_sub_f32(float a, float b) {
    return __fsub_rn(a, b);
}

__device__ __forceinline__ float fwe_ieee_mul_f32(float a, float b) {
    return __fmul_rn(a, b);
}

__device__ __forceinline__ float fwe_ieee_max_f32(float a, float b) {
    const u32 ua = fwe_float_as_uint(a);
    const u32 ub = fwe_float_as_uint(b);
    const bool nan_a = (ua & 0x7fffffffu) > 0x7f800000u;
    const bool nan_b = (ub & 0x7fffffffu) > 0x7f800000u;
    if (nan_a) return nan_b ? fwe_uint_as_float(0x7fc00000u) : b;
    if (nan_b) return a;
    if (((ua | ub) & 0x7fffffffu) == 0u) return fwe_uint_as_float(ua & ub);
    return a > b ? a : b;
}

// Source-defined division-free IEEE-754 binary32 reciprocal (`ieee-lane32@v1`).
__device__ __forceinline__ float fwe_ieee_rcp_f32(float x) {
    const u32 u = fwe_float_as_uint(x);
    const u32 sign = u & 0x80000000u;
    const u32 abs_u = u & 0x7fffffffu;
    if (abs_u == 0u) return fwe_uint_as_float(sign | 0x7f800000u);
    if (abs_u > 0x7f800000u) return fwe_uint_as_float(u | 0x00400000u);
    if (abs_u == 0x7f800000u) return fwe_uint_as_float(sign);

    int exp_unbiased;
    u32 frac;
    if (abs_u >= 0x00800000u) {
        exp_unbiased = (int)(abs_u >> 23) - 127;
        frac = abs_u & 0x007fffffu;
    } else {
        const u32 shift = fwe_clz32(abs_u) - 8u;
        const u32 norm = abs_u << shift;
        exp_unbiased = -126 - (int)shift;
        frac = norm & 0x007fffffu;
    }
    if (frac == 0u) {
        const int out_exp = -exp_unbiased;
        if (out_exp >= 128) return fwe_uint_as_float(sign | 0x7f800000u);
        if (out_exp == -127) return fwe_uint_as_float(sign | 0x00400000u);
        return fwe_uint_as_float(sign | ((u32)(out_exp + 127) << 23));
    }

    const float m = fwe_uint_as_float(0x3f800000u | frac);
    const float c0 = fwe_uint_as_float(0x3fb4b4b5u);
    const float c1 = fwe_uint_as_float(0xbef0f0f1u);
    const float y0 = __fmaf_rn(c1, m, c0);
    const float e1 = __fmaf_rn(-m, y0, 1.0f);
    const float y1 = __fmaf_rn(y0, e1, y0);
    const float e2 = __fmaf_rn(-m, y1, 1.0f);
    const float y2 = __fmaf_rn(y1, e2, y1);
    const float e3 = __fmaf_rn(-m, y2, 1.0f);
    const float y3 = __fmaf_rn(y2, e3, y2);

    const float signed_y3 = fwe_uint_as_float(sign | fwe_float_as_uint(y3));
    const int neg_exp = -exp_unbiased;
    const int s1 = neg_exp / 2;
    const int s2 = neg_exp - s1;
    const float scale1 = fwe_uint_as_float((u32)(s1 + 127) << 23);
    const float scale2 = fwe_uint_as_float((u32)(s2 + 127) << 23);
    return fwe_ieee_mul_f32(fwe_ieee_mul_f32(signed_y3, scale1), scale2);
}

// Source-defined Cody-Waite degree-7 Horner `fma` exponential (`ieee-lane32@v1`).
__device__ __forceinline__ float fwe_ieee_exp_f32(float x) {
    const u32 u = fwe_float_as_uint(x);
    const u32 abs_u = u & 0x7fffffffu;
    if (abs_u > 0x7f800000u) return fwe_uint_as_float(u | 0x00400000u);
    if (x >= fwe_uint_as_float(0x42b17218u)) return fwe_uint_as_float(0x7f800000u);
    if (x <= fwe_uint_as_float(0xc2cff1b5u)) return 0.0f;

    const float inv_ln2 = fwe_uint_as_float(0x3fb8aa3bu);
    const float magic   = fwe_uint_as_float(0x4b400000u);
    const float ln2_hi  = fwe_uint_as_float(0x3f317200u);
    const float ln2_lo  = fwe_uint_as_float(0x35bfbe8eu);

    const float kf = fwe_ieee_sub_f32(__fmaf_rn(x, inv_ln2, magic), magic);
    const int k = (int)kf;
    const float r_hi = __fmaf_rn(-kf, ln2_hi, x);
    const float r = __fmaf_rn(-kf, ln2_lo, r_hi);

    float p = fwe_uint_as_float(0x39500d01u);
    p = __fmaf_rn(p, r, fwe_uint_as_float(0x3ab60b61u));
    p = __fmaf_rn(p, r, fwe_uint_as_float(0x3c088889u));
    p = __fmaf_rn(p, r, fwe_uint_as_float(0x3d2aaaabu));
    p = __fmaf_rn(p, r, fwe_uint_as_float(0x3e2aaaabu));
    p = __fmaf_rn(p, r, fwe_uint_as_float(0x3f000000u));
    p = __fmaf_rn(p, r, 1.0f);
    const float poly = __fmaf_rn(p, r, 1.0f);

    const int s1 = k / 2;
    const int s2 = k - s1;
    const float scale1 = fwe_uint_as_float((u32)(s1 + 127) << 23);
    const float scale2 = fwe_uint_as_float((u32)(s2 + 127) << 23);
    return fwe_ieee_mul_f32(fwe_ieee_mul_f32(poly, scale1), scale2);
}

// Source-defined division-free IEEE-754 binary32 reciprocal square root (`ieee-lane32@v1`).
__device__ __forceinline__ float fwe_ieee_rsqrt_f32(float x) {
    const u32 u = fwe_float_as_uint(x);
    const u32 sign = u & 0x80000000u;
    const u32 abs_u = u & 0x7fffffffu;
    if (abs_u == 0u) return fwe_uint_as_float(sign | 0x7f800000u);
    if (abs_u > 0x7f800000u) return fwe_uint_as_float(u | 0x00400000u);
    if (sign != 0u) return fwe_uint_as_float(0x7fc00000u);
    if (abs_u == 0x7f800000u) return 0.0f;

    int exp_unbiased;
    u32 frac;
    if (abs_u >= 0x00800000u) {
        exp_unbiased = (int)(abs_u >> 23) - 127;
        frac = abs_u & 0x007fffffu;
    } else {
        const u32 shift = fwe_clz32(abs_u) - 8u;
        const u32 norm = abs_u << shift;
        exp_unbiased = -126 - (int)shift;
        frac = norm & 0x007fffffu;
    }

    const int odd = exp_unbiased & 1;
    const int k = (exp_unbiased - odd) / 2;
    const float scale = fwe_uint_as_float((u32)(-k + 127) << 23);
    if (odd == 0 && frac == 0u) return scale;

    const float m = fwe_uint_as_float(((u32)(127 + odd) << 23) | frac);
    const float c0 = fwe_uint_as_float(odd == 0 ? 0x3fa41a42u : 0x3f683f68u);
    const float c1 = fwe_uint_as_float(odd == 0 ? 0xbe94f209u : 0xbdce739du);
    float y = __fmaf_rn(c1, m, c0);
    {
        const float yy = fwe_ieee_mul_f32(y, y);
        const float err = __fmaf_rn(-m, yy, 1.0f);
        const float half_y = fwe_ieee_mul_f32(0.5f, y);
        y = __fmaf_rn(half_y, err, y);
    }
    {
        const float yy = fwe_ieee_mul_f32(y, y);
        const float err = __fmaf_rn(-m, yy, 1.0f);
        const float half_y = fwe_ieee_mul_f32(0.5f, y);
        y = __fmaf_rn(half_y, err, y);
    }
    {
        const float yy = fwe_ieee_mul_f32(y, y);
        const float err = __fmaf_rn(-m, yy, 1.0f);
        const float half_y = fwe_ieee_mul_f32(0.5f, y);
        y = __fmaf_rn(half_y, err, y);
    }
    return fwe_ieee_mul_f32(y, scale);
}

__device__ __forceinline__ float fwe_warp_reduce_sum_xor_f32(float val) {
    val = fwe_ieee_add_f32(val, fwe_shfl_xor_sync(FWE_FULL_MASK, val, 16));
    val = fwe_ieee_add_f32(val, fwe_shfl_xor_sync(FWE_FULL_MASK, val, 8));
    val = fwe_ieee_add_f32(val, fwe_shfl_xor_sync(FWE_FULL_MASK, val, 4));
    val = fwe_ieee_add_f32(val, fwe_shfl_xor_sync(FWE_FULL_MASK, val, 2));
    val = fwe_ieee_add_f32(val, fwe_shfl_xor_sync(FWE_FULL_MASK, val, 1));
    return val;
}

__device__ __forceinline__ float fwe_warp_reduce_max_xor_f32(float val) {
    val = fwe_ieee_max_f32(val, fwe_shfl_xor_sync(FWE_FULL_MASK, val, 16));
    val = fwe_ieee_max_f32(val, fwe_shfl_xor_sync(FWE_FULL_MASK, val, 8));
    val = fwe_ieee_max_f32(val, fwe_shfl_xor_sync(FWE_FULL_MASK, val, 4));
    val = fwe_ieee_max_f32(val, fwe_shfl_xor_sync(FWE_FULL_MASK, val, 2));
    val = fwe_ieee_max_f32(val, fwe_shfl_xor_sync(FWE_FULL_MASK, val, 1));
    return val;
}

// Canonical per-lane `(row, col)` output coordinates (`0..15`) for warp-level
// `fwe_mma_i32_16x16x32_s8` and `fwe_mma_i32_16x16x16_s8` (`2 x m16n8k32` Tensor Core layout).
__device__ __forceinline__ u32 fwe_mma_c_row(u32 lane, int l) {
    return (lane / 4u) + (((l & 2) != 0) ? 8u : 0u);
}

__device__ __forceinline__ u32 fwe_mma_c_col(u32 lane, int l) {
    return ((l >= 4) ? 8u : 0u) + 2u * (lane % 4u) + (u32)(l & 1);
}

// Warp-level `16 rows x 16 cols x 32 bytes` signed `INT8 x INT8 -> INT32` matrix multiply:
// `sm_a` holds 16 rows of 8 packed `s8x4` `int32` words (row stride `a_stride_i32 >= 8`);
// `sm_b` holds 16 cols of 8 packed `s8x4` `int32` words (row stride `b_stride_i32 >= 8`).
__device__ __forceinline__ void fwe_mma_i32_16x16x32_s8(
    const int* sm_a,
    u32 a_stride_i32,
    const int* sm_b,
    u32 b_stride_i32,
    int (&out)[8],
    u32 lane
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const u32 gid = lane / 4u;
    const u32 tid = lane % 4u;
    const int a0 = sm_a[(gid + 0u) * a_stride_i32 + tid + 0u];
    const int a1 = sm_a[(gid + 8u) * a_stride_i32 + tid + 0u];
    const int a2 = sm_a[(gid + 0u) * a_stride_i32 + tid + 4u];
    const int a3 = sm_a[(gid + 8u) * a_stride_i32 + tid + 4u];

    const int b0 = sm_b[(gid + 0u) * b_stride_i32 + tid + 0u];
    const int b1 = sm_b[(gid + 0u) * b_stride_i32 + tid + 4u];
    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

    const int b2 = sm_b[(gid + 8u) * b_stride_i32 + tid + 0u];
    const int b3 = sm_b[(gid + 8u) * b_stride_i32 + tid + 4u];
    int d4 = 0, d5 = 0, d6 = 0, d7 = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d4), "+r"(d5), "+r"(d6), "+r"(d7)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));

    out[0] = d0; out[1] = d1; out[2] = d2; out[3] = d3;
    out[4] = d4; out[5] = d5; out[6] = d6; out[7] = d7;
#else
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        const u32 r = fwe_mma_c_row(lane, l);
        const u32 c = fwe_mma_c_col(lane, l);
        const int* ap = sm_a + r * a_stride_i32;
        const int* bp = sm_b + c * b_stride_i32;
        int acc = 0;
        #pragma unroll
        for (u32 k = 0; k < 8u; ++k) {
            acc = fwe_dp4a(ap[k], bp[k], acc);
        }
        out[l] = acc;
    }
#endif
}

// Warp-level `16 rows x 16 cols x 16 bytes` signed `INT8 x INT8 -> INT32` matrix multiply
// (for 16-element sub-scale formats `Q3_K`, `Q6_K`, `IQ2_XS`).
__device__ __forceinline__ void fwe_mma_i32_16x16x16_s8(
    const int* sm_a,
    u32 a_stride_i32,
    const int* sm_b,
    u32 b_stride_i32,
    int (&out)[8],
    u32 lane
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const u32 gid = lane / 4u;
    const u32 tid = lane % 4u;
    const int a0 = sm_a[(gid + 0u) * a_stride_i32 + tid];
    const int a1 = sm_a[(gid + 8u) * a_stride_i32 + tid];
    const int zero = 0;

    const int b0 = sm_b[(gid + 0u) * b_stride_i32 + tid];
    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(zero), "r"(zero), "r"(b0), "r"(zero));

    const int b2 = sm_b[(gid + 8u) * b_stride_i32 + tid];
    int d4 = 0, d5 = 0, d6 = 0, d7 = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d4), "+r"(d5), "+r"(d6), "+r"(d7)
        : "r"(a0), "r"(a1), "r"(zero), "r"(zero), "r"(b2), "r"(zero));

    out[0] = d0; out[1] = d1; out[2] = d2; out[3] = d3;
    out[4] = d4; out[5] = d5; out[6] = d6; out[7] = d7;
#else
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        const u32 r = fwe_mma_c_row(lane, l);
        const u32 c = fwe_mma_c_col(lane, l);
        const int* ap = sm_a + r * a_stride_i32;
        const int* bp = sm_b + c * b_stride_i32;
        int acc = 0;
        #pragma unroll
        for (u32 k = 0; k < 4u; ++k) {
            acc = fwe_dp4a(ap[k], bp[k], acc);
        }
        out[l] = acc;
    }
#endif
}

#endif // FWE_DEVICE_PRELUDE_H
