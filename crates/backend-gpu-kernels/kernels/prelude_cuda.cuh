// Per-vendor device prelude for NVIDIA NVRTC runtime compilation.
// Zero external `#include` dependencies: relies strictly on NVRTC built-in device declarations.

#ifndef FWE_DEVICE_PRELUDE_H
#define FWE_DEVICE_PRELUDE_H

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
    float res;
    asm("cvt.f32.f16 %0, %1;" : "=f"(res) : "h"(bits));
    return res;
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
    return __dp4a(a, b, c);
}

__device__ __forceinline__ u32 fwe_popc32(u32 x) {
    return (u32)__popc(x);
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

__device__ __forceinline__ float fwe_fma_f32(float a, float b, float c) {
    return fmaf(a, b, c);
}

__device__ __forceinline__ double fwe_fma_f64(double a, double b, double c) {
    return fma(a, b, c);
}

__device__ __forceinline__ double fwe_ieee_add_f64(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}

__device__ __forceinline__ double fwe_ieee_mul_f64(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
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

__device__ __forceinline__ float fwe_warp_reduce_sum_xor_f32(float val) {
    val = fwe_ieee_add_f32(val, fwe_shfl_xor_sync(FWE_FULL_MASK, val, 16));
    val = fwe_ieee_add_f32(val, fwe_shfl_xor_sync(FWE_FULL_MASK, val, 8));
    val = fwe_ieee_add_f32(val, fwe_shfl_xor_sync(FWE_FULL_MASK, val, 4));
    val = fwe_ieee_add_f32(val, fwe_shfl_xor_sync(FWE_FULL_MASK, val, 2));
    val = fwe_ieee_add_f32(val, fwe_shfl_xor_sync(FWE_FULL_MASK, val, 1));
    return val;
}

#endif // FWE_DEVICE_PRELUDE_H
