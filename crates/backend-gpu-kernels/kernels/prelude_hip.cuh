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

#if defined(__gfx950__) || defined(__gfx942__) || defined(__gfx90a__) || defined(__gfx908__)
#define FWE_AMD_CDNA 1
#endif

#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__) || defined(__gfx1037__)
#define FWE_AMD_RDNA2 1
#endif

#if defined(__GFX11__) && !defined(__gfx1170__) && !defined(__gfx1171__)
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

__device__ __forceinline__ int fwe_dp4a(int a, int b, int c) {
#if defined(FWE_AMD_RDNA3) || defined(FWE_AMD_RDNA4)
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

__device__ __forceinline__ float fwe_fma_f32(float a, float b, float c) {
    return __builtin_fmaf(a, b, c);
}

__device__ __forceinline__ double fwe_fma_f64(double a, double b, double c) {
    return __builtin_fma(a, b, c);
}

__device__ __forceinline__ float fwe_warp_reduce_sum_xor_f32(float val) {
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 16);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 8);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 4);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 2);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 1);
    return val;
}

#endif // FWE_DEVICE_PRELUDE_H
