// Per-vendor device prelude for AMD hipRTC runtime compilation (wave32 RDNA 3 / 3.5 / 4).
// Zero external `#include` dependencies: relies strictly on hipRTC built-in device declarations
// compiled with `-DHIP_ENABLE_WARP_SYNC_BUILTINS=1` and `-ffp-contract=off`.

#ifndef FWE_DEVICE_PRELUDE_H
#define FWE_DEVICE_PRELUDE_H

#ifndef HIP_ENABLE_WARP_SYNC_BUILTINS
#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#endif

#ifndef __align__
#define __align__(n) __attribute__((aligned(n)))
#endif

#if !defined(__CUDACC_RTC__) && !defined(__CUDACC__) && !defined(__HIP_DEVICE_COMPILE__) && \
    !defined(__HIPCC__) && !defined(__HIPCC_RTC__) && !defined(__launch_bounds__)
#define __launch_bounds__(...)
#endif

#if defined(__gfx950__) || defined(__gfx942__) || defined(__gfx90a__) || defined(__gfx908__)
#define FWE_AMD_CDNA 1
#endif

#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__) || defined(__gfx1037__)
#define FWE_AMD_RDNA2 1
#endif

#if defined(__GFX11__) && !defined(__gfx1170__) && !defined(__gfx1171__) \
    && !defined(__gfx1150__) && !defined(__gfx1151__) && !defined(__gfx1152__) \
    && !defined(__gfx1153__)
#define FWE_AMD_RDNA3 1
#endif

#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define FWE_AMD_RDNA3_5 1
#endif

#if defined(__GFX12__) || defined(__gfx1170__) || defined(__gfx1171__)
#define FWE_AMD_RDNA4 1
#endif

#if defined(__GFX8__) || defined(__GFX9__) || defined(FWE_AMD_CDNA)
#error "GCN and CDNA wave64 targets are unsupported; fwe requires 32-lane wave32 execution"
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
    return *p;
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
#if defined(__HIP_DEVICE_COMPILE__)
    typedef u32 fwe_u32_a2 __attribute__((aligned(2)));
    return *(const fwe_u32_a2*)p;
#elif defined(__CUDACC_RTC__) || defined(__CUDA_ARCH__)
    return (u32)fwe_load_u16_align2(p) | ((u32)fwe_load_u16_align2(p + 2u) << 16);
#else
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
#endif
}

__device__ __forceinline__ u64 fwe_load_u64_align2(const u8* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    typedef u64 fwe_u64_a2 __attribute__((aligned(2)));
    return *(const fwe_u64_a2*)p;
#else
    return (u64)fwe_load_u32_align2(p) | ((u64)fwe_load_u32_align2(p + 4u) << 32);
#endif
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
#if defined(__HIP_DEVICE_COMPILE__) && (defined(FWE_AMD_RDNA3) || defined(FWE_AMD_RDNA3_5) || defined(FWE_AMD_RDNA4))
    constexpr u32 LUT_LO0 = 0xbfad9881u;
    constexpr u32 LUT_LO1 = 0xf6eaddcfu;
    constexpr u32 LUT_HI0 = 0x26190d01u;
    constexpr u32 LUT_HI1 = 0x71594535u;

    const u32 n_lo = q4 & 0x0f0f0f0fu;
    const u32 s_lo = n_lo & 0x07070707u;
    const u32 lo_a = __builtin_amdgcn_perm(LUT_LO1, LUT_LO0, s_lo);
    const u32 lo_b = __builtin_amdgcn_perm(LUT_HI1, LUT_HI0, s_lo);
    *out_lo = (int)__builtin_amdgcn_perm(
        lo_b, lo_a, 0x03020100u | ((n_lo & 0x08080808u) >> 1u)
    );

    const u32 n_hi = (q4 >> 4u) & 0x0f0f0f0fu;
    const u32 s_hi = n_hi & 0x07070707u;
    const u32 hi_a = __builtin_amdgcn_perm(LUT_LO1, LUT_LO0, s_hi);
    const u32 hi_b = __builtin_amdgcn_perm(LUT_HI1, LUT_HI0, s_hi);
    *out_hi = (int)__builtin_amdgcn_perm(
        hi_b, hi_a, 0x03020100u | ((n_hi & 0x08080808u) >> 1u)
    );
#else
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
#endif
}

template <typename T>
__device__ __forceinline__ T fwe_shfl_sync(
    fwe_lane_mask_t mask,
    T val,
    int src_lane,
    int width = (int)FWE_WARP
) {
    return __shfl_sync(mask, val, src_lane, width);
}

template <typename T>
__device__ __forceinline__ T fwe_shfl_down_sync(
    fwe_lane_mask_t mask,
    T val,
    unsigned int delta,
    int width = (int)FWE_WARP
) {
    return __shfl_down_sync(mask, val, delta, width);
}

template <typename T>
__device__ __forceinline__ T fwe_shfl_xor_sync(
    fwe_lane_mask_t mask,
    T val,
    int lane_mask,
    int width = (int)FWE_WARP
) {
    return __shfl_xor_sync(mask, val, lane_mask, width);
}

__device__ __forceinline__ fwe_lane_mask_t fwe_ballot_sync(
    fwe_lane_mask_t mask,
    int predicate
) {
    return (fwe_lane_mask_t)__ballot_sync(mask, predicate);
}

__device__ __forceinline__ u32 fwe_popc32(u32 x) {
    return (u32)__builtin_popcount(x);
}

__device__ __forceinline__ u8 fwe_iq_signs_parity(u8 idx7) {
    const u8 v = idx7 & 0x7fu;
    return v | (u8)((fwe_popc32(v) & 1u) << 7);
}


__device__ __forceinline__ u32 fwe_clz32(u32 x) {
    return x == 0u ? 32u : (u32)__builtin_clz(x);
}

__device__ __forceinline__ float fwe_uint_as_float(u32 bits) {
    return __builtin_bit_cast(float, bits);
}

__device__ __forceinline__ u32 fwe_float_as_uint(float x) {
    return __builtin_bit_cast(u32, x);
}

__device__ __forceinline__ float fwe_int_as_float(int bits) {
    return __builtin_bit_cast(float, bits);
}

__device__ __forceinline__ float fwe_f16_to_f32(u16 bits) {
    return (float)__builtin_bit_cast(_Float16, bits);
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
#if defined(FWE_AMD_RDNA3) || defined(FWE_AMD_RDNA3_5) || defined(FWE_AMD_RDNA4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(FWE_AMD_RDNA2)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const i8* a8 = (const i8*)&a;
    const i8* b8 = (const i8*)&b;
    return c + (int)a8[0] * (int)b8[0] + (int)a8[1] * (int)b8[1]
             + (int)a8[2] * (int)b8[2] + (int)a8[3] * (int)b8[3];
#endif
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
    return __builtin_fmaf(a, b, c);
}

__device__ __forceinline__ double fwe_fma_f64(double a, double b, double c) {
    return __builtin_fma(a, b, c);
}

#if defined(__clang__)
#define FWE_NO_FP_CONTRACT_ATTR
#define FWE_NO_FP_CONTRACT_STMT _Pragma("clang fp contract(off)")
#elif defined(__GNUC__)
#define FWE_NO_FP_CONTRACT_ATTR __attribute__((optimize("fp-contract=off")))
#define FWE_NO_FP_CONTRACT_STMT
#else
#define FWE_NO_FP_CONTRACT_ATTR
#define FWE_NO_FP_CONTRACT_STMT
#endif

__device__ __forceinline__ FWE_NO_FP_CONTRACT_ATTR float fwe_ieee_add_f32(float a, float b) {
    FWE_NO_FP_CONTRACT_STMT
    return a + b;
}

__device__ __forceinline__ FWE_NO_FP_CONTRACT_ATTR float fwe_ieee_sub_f32(float a, float b) {
    FWE_NO_FP_CONTRACT_STMT
    return a - b;
}

__device__ __forceinline__ FWE_NO_FP_CONTRACT_ATTR float fwe_ieee_mul_f32(float a, float b) {
    FWE_NO_FP_CONTRACT_STMT
    return a * b;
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
    const float y0 = fwe_fma_f32(c1, m, c0);
    const float e1 = fwe_fma_f32(-m, y0, 1.0f);
    const float y1 = fwe_fma_f32(y0, e1, y0);
    const float e2 = fwe_fma_f32(-m, y1, 1.0f);
    const float y2 = fwe_fma_f32(y1, e2, y1);
    const float e3 = fwe_fma_f32(-m, y2, 1.0f);
    const float y3 = fwe_fma_f32(y2, e3, y2);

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

    const float kf = fwe_ieee_sub_f32(fwe_fma_f32(x, inv_ln2, magic), magic);
    const int k = (int)kf;
    const float r_hi = fwe_fma_f32(-kf, ln2_hi, x);
    const float r = fwe_fma_f32(-kf, ln2_lo, r_hi);

    float p = fwe_uint_as_float(0x39500d01u);
    p = fwe_fma_f32(p, r, fwe_uint_as_float(0x3ab60b61u));
    p = fwe_fma_f32(p, r, fwe_uint_as_float(0x3c088889u));
    p = fwe_fma_f32(p, r, fwe_uint_as_float(0x3d2aaaabu));
    p = fwe_fma_f32(p, r, fwe_uint_as_float(0x3e2aaaabu));
    p = fwe_fma_f32(p, r, fwe_uint_as_float(0x3f000000u));
    p = fwe_fma_f32(p, r, 1.0f);
    const float poly = fwe_fma_f32(p, r, 1.0f);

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
    float y = fwe_fma_f32(c1, m, c0);
    {
        const float yy = fwe_ieee_mul_f32(y, y);
        const float err = fwe_fma_f32(-m, yy, 1.0f);
        const float half_y = fwe_ieee_mul_f32(0.5f, y);
        y = fwe_fma_f32(half_y, err, y);
    }
    {
        const float yy = fwe_ieee_mul_f32(y, y);
        const float err = fwe_fma_f32(-m, yy, 1.0f);
        const float half_y = fwe_ieee_mul_f32(0.5f, y);
        y = fwe_fma_f32(half_y, err, y);
    }
    {
        const float yy = fwe_ieee_mul_f32(y, y);
        const float err = fwe_fma_f32(-m, yy, 1.0f);
        const float half_y = fwe_ieee_mul_f32(0.5f, y);
        y = fwe_fma_f32(half_y, err, y);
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

// Canonical per-lane `(row, col)` output coordinates (`0..15`) for wave32
// `fwe_mma_i32_16x16x32_s8` and `fwe_mma_i32_16x16x16_s8` (RDNA 3 / 3.5 / 4 WMMA layouts).
__device__ __forceinline__ u32 fwe_mma_c_row(u32 lane, int l) {
#if defined(FWE_AMD_RDNA4)
    return 8u * (lane / 16u) + (u32)l;
#else
    return 2u * (u32)l + (lane / 16u);
#endif
}

__device__ __forceinline__ u32 fwe_mma_c_col(u32 lane, int l) {
    (void)l;
    return lane % 16u;
}

// Wave32 `16 rows x 16 cols x 32 bytes` signed `INT8 x INT8 -> INT32` matrix multiply:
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
#if defined(FWE_AMD_RDNA4)
    using fwe_i32x2_t = __attribute__((__vector_size__(2 * sizeof(int)))) int;
    using fwe_i32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;
    const u32 idx16 = lane % 16u;
    const u32 hw = lane / 16u;
    const int* ap = sm_a + idx16 * a_stride_i32;
    const int* bp = sm_b + idx16 * b_stride_i32;
    fwe_i32x2_t a0, a1, b0, b1;
    if ((a_stride_i32 & 3u) == 0u) {
        a0 = *(const fwe_i32x2_t*)(ap + 2u * hw);
        a1 = *(const fwe_i32x2_t*)(ap + 4u + 2u * hw);
    } else {
        a0 = fwe_i32x2_t{ ap[2u * hw + 0u], ap[2u * hw + 1u] };
        a1 = fwe_i32x2_t{ ap[4u + 2u * hw + 0u], ap[4u + 2u * hw + 1u] };
    }
    if ((b_stride_i32 & 3u) == 0u) {
        b0 = *(const fwe_i32x2_t*)(bp + 2u * hw);
        b1 = *(const fwe_i32x2_t*)(bp + 4u + 2u * hw);
    } else {
        b0 = fwe_i32x2_t{ bp[2u * hw + 0u], bp[2u * hw + 1u] };
        b1 = fwe_i32x2_t{ bp[4u + 2u * hw + 0u], bp[4u + 2u * hw + 1u] };
    }
    fwe_i32x8_t d = {0, 0, 0, 0, 0, 0, 0, 0};
    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, d, false);
    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, d, false);
    #pragma unroll
    for (int l = 0; l < 8; ++l) out[l] = d[l];
#elif defined(FWE_AMD_RDNA3) || defined(FWE_AMD_RDNA3_5)
    using fwe_i32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
    using fwe_i32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;
    const u32 idx16 = lane % 16u;
    const int* ap = sm_a + idx16 * a_stride_i32;
    const int* bp = sm_b + idx16 * b_stride_i32;
    fwe_i32x4_t a0, a1, b0, b1;
    if ((a_stride_i32 & 3u) == 0u) {
        a0 = *(const fwe_i32x4_t*)(ap + 0);
        a1 = *(const fwe_i32x4_t*)(ap + 4);
    } else {
        a0 = fwe_i32x4_t{ ap[0], ap[1], ap[2], ap[3] };
        a1 = fwe_i32x4_t{ ap[4], ap[5], ap[6], ap[7] };
    }
    if ((b_stride_i32 & 3u) == 0u) {
        b0 = *(const fwe_i32x4_t*)(bp + 0);
        b1 = *(const fwe_i32x4_t*)(bp + 4);
    } else {
        b0 = fwe_i32x4_t{ bp[0], bp[1], bp[2], bp[3] };
        b1 = fwe_i32x4_t{ bp[4], bp[5], bp[6], bp[7] };
    }
    fwe_i32x8_t d = {0, 0, 0, 0, 0, 0, 0, 0};
    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, d, false);
    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, d, false);
    #pragma unroll
    for (int l = 0; l < 8; ++l) out[l] = d[l];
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

// Wave32 `16 rows x 16 cols x 16 bytes` signed `INT8 x INT8 -> INT32` matrix multiply
// (native single WMMA instruction on RDNA 3 / 3.5 / 4 for 16-element sub-scale formats).
__device__ __forceinline__ void fwe_mma_i32_16x16x16_s8(
    const int* sm_a,
    u32 a_stride_i32,
    const int* sm_b,
    u32 b_stride_i32,
    int (&out)[8],
    u32 lane
) {
#if defined(FWE_AMD_RDNA4)
    using fwe_i32x2_t = __attribute__((__vector_size__(2 * sizeof(int)))) int;
    using fwe_i32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;
    const u32 idx16 = lane % 16u;
    const u32 hw = lane / 16u;
    const int* ap = sm_a + idx16 * a_stride_i32;
    const int* bp = sm_b + idx16 * b_stride_i32;
    fwe_i32x2_t a0, b0;
    if ((a_stride_i32 & 3u) == 0u) {
        a0 = *(const fwe_i32x2_t*)(ap + 2u * hw);
    } else {
        a0 = fwe_i32x2_t{ ap[2u * hw + 0u], ap[2u * hw + 1u] };
    }
    if ((b_stride_i32 & 3u) == 0u) {
        b0 = *(const fwe_i32x2_t*)(bp + 2u * hw);
    } else {
        b0 = fwe_i32x2_t{ bp[2u * hw + 0u], bp[2u * hw + 1u] };
    }
    fwe_i32x8_t d = {0, 0, 0, 0, 0, 0, 0, 0};
    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, d, false);
    #pragma unroll
    for (int l = 0; l < 8; ++l) out[l] = d[l];
#elif defined(FWE_AMD_RDNA3) || defined(FWE_AMD_RDNA3_5)
    using fwe_i32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
    using fwe_i32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;
    const u32 idx16 = lane % 16u;
    const int* ap = sm_a + idx16 * a_stride_i32;
    const int* bp = sm_b + idx16 * b_stride_i32;
    fwe_i32x4_t a0, b0;
    if ((a_stride_i32 & 3u) == 0u) {
        a0 = *(const fwe_i32x4_t*)(ap + 0);
    } else {
        a0 = fwe_i32x4_t{ ap[0], ap[1], ap[2], ap[3] };
    }
    if ((b_stride_i32 & 3u) == 0u) {
        b0 = *(const fwe_i32x4_t*)(bp + 0);
    } else {
        b0 = fwe_i32x4_t{ bp[0], bp[1], bp[2], bp[3] };
    }
    fwe_i32x8_t d = {0, 0, 0, 0, 0, 0, 0, 0};
    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, d, false);
    #pragma unroll
    for (int l = 0; l < 8; ++l) out[l] = d[l];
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
