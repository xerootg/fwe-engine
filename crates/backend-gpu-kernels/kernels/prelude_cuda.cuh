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

__device__ __forceinline__ int fwe_dp4a(int a, int b, int c) {
    return __dp4a(a, b, c);
}

__device__ __forceinline__ u32 fwe_popc32(u32 x) {
    return (u32)__popc(x);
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

__device__ __forceinline__ float fwe_warp_reduce_sum_xor_f32(float val) {
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 16);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 8);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 4);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 2);
    val += fwe_shfl_xor_sync(FWE_FULL_MASK, val, 1);
    return val;
}

#endif // FWE_DEVICE_PRELUDE_H
