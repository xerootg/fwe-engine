// Runtime and hardware measurement probe for wave32 AMD RDNA 3.5 APUs (`gfx1151`, ROCm 10.2.0).
//
// Subcommands:
//   1. `device-rtc <prelude_hip.cuh>`:
//      Queries `hipGetDeviceProperties` and unified-memory / host-register attributes, measures
//      cold (`AMD_COMGR_CACHE=0`) and warm `hipRTC` runtime compilation of an `IeeeLane32`
//      `Q8_0 x Q8_1` dot kernel under `HIP_PRELUDE` (`-mno-cumode` and `-mcumode`), loads via
//      `hipModuleLoadData`, launches via packed-buffer `hipModuleLaunchKernel`, and asserts
//      bit-for-bit equality against the host `IeeeLane32` reference across 64 rows (K=2048).
//   2. `allocator-bw <prelude_hip.cuh> <shm_dir>`:
//      Verifies 1 GiB read-only file-backed `mmap` double-registration digest invariance and loud
//      invalid-registration failure, sweeps 4 GiB GPU streaming-read bandwidth across `hipMalloc`,
//      explicit `hipHostMalloc` (`CoherentMapped` and `NonCoherentMapped`), `hipHostRegister` over
//      `mmap`, and `hipMallocManaged` (default and `hipMemAdviseSetCoarseGrain`), measures 1 GiB
//      `hipMemcpy` transfer rates, and measures 4-thread physical / 8-thread SMT CPU STREAM read
//      bandwidth pinned to the allowed CPU set.
//   3. `arith-profile <prelude_hip.cuh> <out_dir>`:
//      Exercises SALU and VALU floating-point contraction, IEEE binary32 subnormal preservation,
//      signed `sudot4`, wave32 ballot width, and `fwe_ieee_rcp_f32` / `fwe_ieee_exp_f32` boundary
//      vectors across `hipRTC` default flags, `fwe` engine `HipOptions`, and contraction/FTZ
//      negative controls, writing the compiled ELF code objects for `llvm-objdump -d` inspection.
//   4. `--offline-check <prelude_hip.cuh> <out_dir>`:
//      No-GPU `hipRTC` compilation and ELF code-object emission check for container preflight.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <hip/hip_runtime_api.h>
#include <hip/hiprtc.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint64_t FORK_FNV_BASIS = 1469598103934665603ULL;
constexpr uint64_t FNV_PRIME = 1099511628211ULL;

uint64_t fork_fnv1a64(const void* data, size_t len) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    uint64_t h = FORK_FNV_BASIS;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= FNV_PRIME;
    }
    return h;
}

uint32_t f32_to_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

float bits_to_f32(uint32_t u) {
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

float host_f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t frac = h & 0x03ffu;
    if (exp == 0) {
        if (frac == 0) {
            return bits_to_f32(sign);
        }
        uint32_t m = frac;
        int e = -14;
        while ((m & 0x0400u) == 0) {
            m <<= 1;
            --e;
        }
        m &= 0x03ffu;
        const uint32_t fexp = static_cast<uint32_t>(e + 127) << 23;
        return bits_to_f32(sign | fexp | (m << 13));
    }
    if (exp == 31) {
        return bits_to_f32(sign | 0x7f800000u | (frac << 13));
    }
    return bits_to_f32(sign | ((exp + (127 - 15)) << 23) | (frac << 13));
}

#if defined(__clang__)
#define HOST_NO_CONTRACT_STMT _Pragma("clang fp contract(off)")
#define HOST_NO_CONTRACT_ATTR
#elif defined(__GNUC__)
#define HOST_NO_CONTRACT_STMT
#define HOST_NO_CONTRACT_ATTR __attribute__((optimize("fp-contract=off")))
#else
#define HOST_NO_CONTRACT_STMT
#define HOST_NO_CONTRACT_ATTR
#endif

HOST_NO_CONTRACT_ATTR float host_ieee_add(float a, float b) {
    HOST_NO_CONTRACT_STMT
    return a + b;
}

HOST_NO_CONTRACT_ATTR float host_ieee_sub(float a, float b) {
    HOST_NO_CONTRACT_STMT
    return a - b;
}

HOST_NO_CONTRACT_ATTR float host_ieee_mul(float a, float b) {
    HOST_NO_CONTRACT_STMT
    return a * b;
}

float host_butterfly_reduce_32(const float lanes[32]) {
    float cur[32];
    std::memcpy(cur, lanes, sizeof(cur));
    const int masks[5] = {16, 8, 4, 2, 1};
    for (int m : masks) {
        float next[32];
        for (int i = 0; i < 32; ++i) {
            next[i] = host_ieee_add(cur[i], cur[i ^ m]);
        }
        std::memcpy(cur, next, sizeof(cur));
    }
    return cur[0];
}

float host_ieee_rcp_f32(float x) {
    const uint32_t u = f32_to_bits(x);
    const uint32_t sign = u & 0x80000000u;
    const uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u == 0u) return bits_to_f32(sign | 0x7f800000u);
    if (abs_u > 0x7f800000u) return bits_to_f32(u | 0x00400000u);
    if (abs_u == 0x7f800000u) return bits_to_f32(sign);

    int exp_unbiased = 0;
    uint32_t frac = 0;
    if (abs_u >= 0x00800000u) {
        exp_unbiased = static_cast<int>(abs_u >> 23) - 127;
        frac = abs_u & 0x007fffffu;
    } else {
        const uint32_t shift = static_cast<uint32_t>(__builtin_clz(abs_u)) - 8u;
        const uint32_t norm = abs_u << shift;
        exp_unbiased = -126 - static_cast<int>(shift);
        frac = norm & 0x007fffffu;
    }
    if (frac == 0u) {
        const int out_exp = -exp_unbiased;
        if (out_exp >= 128) return bits_to_f32(sign | 0x7f800000u);
        if (out_exp == -127) return bits_to_f32(sign | 0x00400000u);
        return bits_to_f32(sign | (static_cast<uint32_t>(out_exp + 127) << 23));
    }

    const float m = bits_to_f32(0x3f800000u | frac);
    const float c0 = bits_to_f32(0x3fb4b4b5u);
    const float c1 = bits_to_f32(0xbef0f0f1u);
    const float y0 = std::fma(c1, m, c0);
    const float err1 = std::fma(-m, y0, 1.0f);
    const float y1 = std::fma(y0, err1, y0);
    const float err2 = std::fma(-m, y1, 1.0f);
    const float y2 = std::fma(y1, err2, y1);
    const float err3 = std::fma(-m, y2, 1.0f);
    const float y3 = std::fma(y2, err3, y2);

    const float signed_y3 = bits_to_f32(sign | f32_to_bits(y3));
    const int neg_exp = -exp_unbiased;
    const int s1 = neg_exp / 2;
    const int s2 = neg_exp - s1;
    const float scale1 = bits_to_f32(static_cast<uint32_t>(s1 + 127) << 23);
    const float scale2 = bits_to_f32(static_cast<uint32_t>(s2 + 127) << 23);
    return host_ieee_mul(host_ieee_mul(signed_y3, scale1), scale2);
}

float host_ieee_exp_f32(float x) {
    const uint32_t u = f32_to_bits(x);
    const uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u > 0x7f800000u) return bits_to_f32(u | 0x00400000u);
    if (x >= bits_to_f32(0x42b17218u)) return bits_to_f32(0x7f800000u);
    if (x <= bits_to_f32(0xc2cff1b5u)) return 0.0f;

    const float inv_ln2 = bits_to_f32(0x3fb8aa3bu);
    const float magic = bits_to_f32(0x4b400000u);
    const float ln2_hi = bits_to_f32(0x3f317200u);
    const float ln2_lo = bits_to_f32(0x35bfbe8eu);

    const float kf = host_ieee_sub(std::fma(x, inv_ln2, magic), magic);
    const int k = static_cast<int>(kf);
    const float r_hi = std::fma(-kf, ln2_hi, x);
    const float r = std::fma(-kf, ln2_lo, r_hi);

    float p = bits_to_f32(0x39500d01u);
    p = std::fma(p, r, bits_to_f32(0x3ab60b61u));
    p = std::fma(p, r, bits_to_f32(0x3c088889u));
    p = std::fma(p, r, bits_to_f32(0x3d2aaaabu));
    p = std::fma(p, r, bits_to_f32(0x3e2aaaabu));
    p = std::fma(p, r, bits_to_f32(0x3f000000u));
    p = std::fma(p, r, 1.0f);
    const float poly = std::fma(p, r, 1.0f);

    const int s1 = k / 2;
    const int s2 = k - s1;
    const float scale1 = bits_to_f32(static_cast<uint32_t>(s1 + 127) << 23);
    const float scale2 = bits_to_f32(static_cast<uint32_t>(s2 + 127) << 23);
    return host_ieee_mul(host_ieee_mul(poly, scale1), scale2);
}

void die_hip(hipError_t err, const char* step) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "FATAL HIP error at %s: %s (%d)\n", step, hipGetErrorString(err),
                     static_cast<int>(err));
        std::exit(1);
    }
}

std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "FATAL: unable to read `%s`\n", path.c_str());
        std::exit(1);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void write_binary_file(const std::string& path, const std::vector<char>& bytes) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        std::fprintf(stderr, "FATAL: unable to write `%s`\n", path.c_str());
        std::exit(1);
    }
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

struct HiprtcResultBundle {
    std::vector<char> code;
    std::string log;
    double elapsed_ms = 0.0;
};

HiprtcResultBundle compile_hiprtc_unit(const std::string& unit_name,
                                       const std::string& full_source,
                                       const std::vector<std::string>& flags) {
    hiprtcProgram prog = nullptr;
    hiprtcResult rc =
        hiprtcCreateProgram(&prog, full_source.c_str(), unit_name.c_str(), 0, nullptr, nullptr);
    if (rc != HIPRTC_SUCCESS) {
        std::fprintf(stderr, "FATAL: hiprtcCreateProgram(%s) failed: %s\n", unit_name.c_str(),
                     hiprtcGetErrorString(rc));
        std::exit(1);
    }

    std::vector<const char*> opt_ptrs;
    opt_ptrs.reserve(flags.size());
    for (const auto& f : flags) {
        opt_ptrs.push_back(f.c_str());
    }

    const auto t0 = std::chrono::steady_clock::now();
    const hiprtcResult comp_rc =
        hiprtcCompileProgram(prog, static_cast<int>(opt_ptrs.size()), opt_ptrs.data());
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    size_t log_size = 0;
    std::string log;
    if (hiprtcGetProgramLogSize(prog, &log_size) == HIPRTC_SUCCESS && log_size > 1) {
        log.resize(log_size);
        hiprtcGetProgramLog(prog, log.data());
        while (!log.empty() && log.back() == '\0') {
            log.pop_back();
        }
    }

    if (comp_rc != HIPRTC_SUCCESS) {
        std::fprintf(stderr, "FATAL: hiprtcCompileProgram(%s) failed: %s\nlog:\n%s\n",
                     unit_name.c_str(), hiprtcGetErrorString(comp_rc), log.c_str());
        hiprtcDestroyProgram(&prog);
        std::exit(1);
    }

    size_t code_size = 0;
    rc = hiprtcGetCodeSize(prog, &code_size);
    if (rc != HIPRTC_SUCCESS || code_size == 0) {
        std::fprintf(stderr, "FATAL: hiprtcGetCodeSize(%s) failed\n", unit_name.c_str());
        hiprtcDestroyProgram(&prog);
        std::exit(1);
    }
    std::vector<char> code(code_size);
    rc = hiprtcGetCode(prog, code.data());
    hiprtcDestroyProgram(&prog);
    if (rc != HIPRTC_SUCCESS) {
        std::fprintf(stderr, "FATAL: hiprtcGetCode(%s) failed\n", unit_name.c_str());
        std::exit(1);
    }
    return HiprtcResultBundle{std::move(code), std::move(log), ms};
}

void launch_packed(hipFunction_t fn,
                   uint32_t gx,
                   uint32_t bx,
                   uint32_t shared_bytes,
                   hipStream_t stream,
                   void* args_struct,
                   size_t args_bytes) {
    size_t sz = args_bytes;
    void* extra[5] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER,
        args_struct,
        HIP_LAUNCH_PARAM_BUFFER_SIZE,
        &sz,
        HIP_LAUNCH_PARAM_END,
    };
    die_hip(hipModuleLaunchKernel(fn, gx, 1, 1, bx, 1, 1, shared_bytes, stream, nullptr, extra),
            "hipModuleLaunchKernel");
}

// Device kernel unit compiled via hipRTC (`prelude_hip.cuh` is prepended verbatim).
const char* const FWE_PROBE_KERNEL_UNIT = R"HIP(
// 1-warp-per-row `IeeeLane32` (`ieee-lane32@v1`) `Q8_0 x Q8_1` dot product:
// - `Q8_0` block: 34 bytes `(u16 d_f16, i8 qs[32])`
// - `Q8_1` block: 36 bytes `(u16 d_f16, u16 s_f16, i8 qs[32])` (`qs[i] in -127..=127`)
// - 4 lanes per 32-element block, 8 blocks per wave step (`sub = lane & 3u`,
//   `kbx = (lane >> 2) + 8u * step`, 2 `fwe_dp4a` calls / 8 elements per lane),
//   `scale = fwe_ieee_mul_f32(fwe_f16_to_f32(w.d), fwe_f16_to_f32(y.d))`,
//   `lane_acc = fwe_fma_f32(scale, (float)sumi, lane_acc)`, and 32-lane xor butterfly
//   `fwe_warp_reduce_sum_xor_f32`.
extern "C" __global__ void fwe_probe_q8_0_row_dot(
    const u8* __restrict__ w_bytes,
    const u8* __restrict__ x_bytes,
    float* __restrict__ out,
    u32 n_blocks,
    u32 n_rows
) {
    const u32 row = blockIdx.x;
    const u32 lane = threadIdx.x;
    if (row >= n_rows) return;

    const u64 row_stride = (u64)n_blocks * 34ull;
    const u8* row_w = w_bytes + (u64)row * row_stride;
    const u32 sub = lane & 3u;
    const u32 elem_off = 8u * sub;
    const u32 kbx_step = FWE_WARP / 4u;

    float lane_acc = 0.0f;
    for (u32 kbx = (lane >> 2); kbx < n_blocks; kbx += kbx_step) {
        const u8* wb = row_w + (u64)kbx * 34ull;
        const u8* yb = x_bytes + (u64)kbx * 36ull;

        const u16 wd_bits = (u16)wb[0] | ((u16)wb[1] << 8);
        const u16 yd_bits = (u16)yb[0] | ((u16)yb[1] << 8);
        const float wd = fwe_f16_to_f32(wd_bits);
        const float yd = fwe_f16_to_f32(yd_bits);

        int sumi = 0;
        for (u32 k = 0; k < 2u; ++k) {
            const u32 wo = 2u + elem_off + k * 4u;
            const u32 yo = 4u + elem_off + k * 4u;
            const int wq = (int)((u32)wb[wo] | ((u32)wb[wo + 1u] << 8) |
                                 ((u32)wb[wo + 2u] << 16) | ((u32)wb[wo + 3u] << 24));
            const int yq = (int)((u32)yb[yo] | ((u32)yb[yo + 1u] << 8) |
                                 ((u32)yb[yo + 2u] << 16) | ((u32)yb[yo + 3u] << 24));
            sumi = fwe_dp4a(wq, yq, sumi);
        }

        const float scale = fwe_ieee_mul_f32(wd, yd);
        lane_acc = fwe_fma_f32(scale, (float)sumi, lane_acc);
    }

    const float reduced = fwe_warp_reduce_sum_xor_f32(lane_acc);
    if (lane == 0u) {
        out[row] = reduced;
    }
}

// Standalone kernel for raw `a * b + c` with zero other uses of its inputs, testing both uniform
// scalar-unit (SALU `s_fmac_f32` vs `s_mul_f32`+`s_add_f32`) and per-lane vector-unit (VALU
// `v_fmac_f32`/`v_fma_f32` vs `v_mul_f32`+`v_add_f32`) codegen on RDNA 3.5 (`gfx1151`).
extern "C" __global__ void fwe_probe_raw_mad_only(
    const u32* __restrict__ in_u32,
    const u32* __restrict__ lane_in_u32,
    u32* __restrict__ out_raw_mad,
    u32* __restrict__ out_valu_lanes
) {
    const u32 tid = threadIdx.x;
    if (tid == 0u) {
        const float sa = fwe_uint_as_float(in_u32[0]);
        const float sb = fwe_uint_as_float(in_u32[1]);
        const float sc = fwe_uint_as_float(in_u32[2]);
        out_raw_mad[0] = fwe_float_as_uint(sa * sb + sc);
    }
    const float va = fwe_uint_as_float(lane_in_u32[tid]);
    const float vb = fwe_uint_as_float(lane_in_u32[32u + tid]);
    const float vc = fwe_uint_as_float(lane_in_u32[64u + tid]);
    const float vsub = fwe_uint_as_float(lane_in_u32[96u + tid]);
    out_valu_lanes[tid] = fwe_float_as_uint(va * vb + vc);
    out_valu_lanes[32u + tid] = fwe_float_as_uint(vsub * 0.5f);
}

// Arithmetic and special-function probe kernel:
//   out_u32[0]: filled by `fwe_probe_raw_mad_only` (`a * b + c` in its own kernel without CSE)
//   out_u32[1]: `fwe_ieee_add_f32(fwe_ieee_mul_f32(a, b), c)` (must stay unfused even under fast)
//   out_u32[2]: explicit `fwe_fma_f32(a, b, c)` (must fuse to single-rounded FMA)
//   out_u32[3]: subnormal half-min-normal `sub_in * 0.5f` (0x00400000 under IEEE, 0x00000000 under FTZ)
//   out_u32[4]: minimum binary32 subnormal `min_sub * 1.0f` (0x00000001 under IEEE, 0x00000000 under FTZ)
//   out_u32[5]: subnormal addition `min_sub + min_sub` (0x00000002 under IEEE, 0x00000000 under FTZ)
//   out_u32[6]: signed `fwe_dp4a` edge case (`[-128, 127, -1, 64] . [-128, 127, 127, -64] + (-17)`)
//   out_u32[7]: active wave lane count via `__ballot_sync` popcount across 32 threads
extern "C" __global__ void fwe_probe_arith_profile(
    const u32* __restrict__ in_u32,
    u32* __restrict__ out_u32,
    const u32* __restrict__ fn_inputs,
    u32* __restrict__ fn_rcp_out,
    u32* __restrict__ fn_exp_out,
    u32 n_fn
) {
    const u32 tid = threadIdx.x;
    const fwe_lane_mask_t active = fwe_ballot_sync(FWE_FULL_MASK, 1);

    if (tid == 0u) {
        const float a = fwe_uint_as_float(in_u32[0]);
        const float b = fwe_uint_as_float(in_u32[1]);
        const float c = fwe_uint_as_float(in_u32[2]);
        const float sub_in = fwe_uint_as_float(in_u32[3]);
        const float min_sub = fwe_uint_as_float(in_u32[4]);
        const int dp_a = (int)in_u32[5];
        const int dp_b = (int)in_u32[6];
        const int dp_c = (int)in_u32[7];

        const float guarded_mad = fwe_ieee_add_f32(fwe_ieee_mul_f32(a, b), c);
        const float explicit_fma = fwe_fma_f32(a, b, c);
        const float sub_half = sub_in * 0.5f;
        const float sub_id = min_sub * 1.0f;
        const float sub_sum = min_sub + min_sub;
        const int dp_res = fwe_dp4a(dp_a, dp_b, dp_c);
        const u32 active_lanes =
            fwe_popc32((u32)(active & 0xffffffffull)) + fwe_popc32((u32)(active >> 32));

        out_u32[1] = fwe_float_as_uint(guarded_mad);
        out_u32[2] = fwe_float_as_uint(explicit_fma);
        out_u32[3] = fwe_float_as_uint(sub_half);
        out_u32[4] = fwe_float_as_uint(sub_id);
        out_u32[5] = fwe_float_as_uint(sub_sum);
        out_u32[6] = (u32)dp_res;
        out_u32[7] = active_lanes;
    }

    for (u32 idx = tid; idx < n_fn; idx += FWE_WARP) {
        const float x = fwe_uint_as_float(fn_inputs[idx]);
        fn_rcp_out[idx] = fwe_float_as_uint(fwe_ieee_rcp_f32(x));
        fn_exp_out[idx] = fwe_float_as_uint(fwe_ieee_exp_f32(x));
    }
}

// Coalesced 128-bit streaming read and deterministic fill kernels for allocator bandwidth sweeps.
struct __align__(16) U64x2 {
    u64 lo;
    u64 hi;
};

extern "C" __global__ void fwe_probe_fill_u64x2(
    U64x2* __restrict__ dst,
    u64 n_vec,
    u64 seed
) {
    const u64 tid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    const u64 stride = (u64)gridDim.x * (u64)blockDim.x;
    for (u64 i = tid; i < n_vec; i += stride) {
        const u64 v0 = (i * 0x9e3779b97f4a7c15ull) ^ seed;
        const u64 v1 = ((i + 1ull) * 0xbf58476d1ce4e5b9ull) ^ (seed >> 1);
        dst[i] = U64x2{v0, v1};
    }
}

extern "C" __global__ void fwe_probe_stream_read_u64x2(
    const U64x2* __restrict__ src,
    u64* __restrict__ block_xor_out,
    u64 n_vec
) {
    __shared__ u64 warp_partials[8];
    const u64 tid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    const u64 stride = (u64)gridDim.x * (u64)blockDim.x;

    u64 acc = 0ull;
    for (u64 i = tid; i < n_vec; i += stride) {
        const U64x2 v = src[i];
        acc ^= v.lo ^ (v.hi + 0x9e3779b97f4a7c15ull);
    }

    u32 lo32 = (u32)(acc & 0xffffffffull);
    u32 hi32 = (u32)(acc >> 32);
    lo32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, lo32, 16);
    lo32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, lo32, 8);
    lo32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, lo32, 4);
    lo32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, lo32, 2);
    lo32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, lo32, 1);
    hi32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, hi32, 16);
    hi32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, hi32, 8);
    hi32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, hi32, 4);
    hi32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, hi32, 2);
    hi32 ^= fwe_shfl_xor_sync(FWE_FULL_MASK, hi32, 1);

    const u32 lane = threadIdx.x & 31u;
    const u32 warp_id = threadIdx.x >> 5;
    if (lane == 0u) {
        warp_partials[warp_id] = ((u64)hi32 << 32) | (u64)lo32;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        u64 b_acc = 0ull;
        const u32 n_warps = blockDim.x >> 5;
        for (u32 w = 0u; w < n_warps; ++w) {
            b_acc ^= warp_partials[w];
        }
        block_xor_out[blockIdx.x] = b_acc;
    }
}
)HIP";

std::string strip_arch_base(const char* gcn_arch_name) {
    std::string s(gcn_arch_name);
    const auto colon = s.find(':');
    if (colon != std::string::npos) {
        s.resize(colon);
    }
    return s;
}

std::vector<std::string> engine_hiprtc_flags(const std::string& arch_base, bool cumode) {
    return {
        "--gpu-architecture=" + arch_base,
        "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1",
        "-ffp-contract=off",
        "-fno-gpu-flush-denormals-to-zero",
        cumode ? "-mcumode" : "-mno-cumode",
    };
}

int run_offline_check(const std::string& prelude_path, const std::string& out_dir) {
    int major = 0;
    int minor = 0;
    if (hiprtcVersion(&major, &minor) != HIPRTC_SUCCESS) {
        std::fprintf(stderr, "FATAL: hiprtcVersion failed\n");
        return 1;
    }
    const std::string prelude = read_text_file(prelude_path);
    const std::string source = prelude + "\n" + FWE_PROBE_KERNEL_UNIT;

    const auto engine_wgp =
        compile_hiprtc_unit("fwe_window_probe_wgp.cu", source, engine_hiprtc_flags("gfx1151", false));
    const auto engine_cu =
        compile_hiprtc_unit("fwe_window_probe_cu.cu", source, engine_hiprtc_flags("gfx1151", true));
    const auto bare_default = compile_hiprtc_unit(
        "fwe_window_probe_default.cu", source,
        {"--gpu-architecture=gfx1151", "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1"});
    const auto ftz_neg = compile_hiprtc_unit(
        "fwe_window_probe_ftz.cu", source,
        {"--gpu-architecture=gfx1151", "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1", "-ffp-contract=off",
         "-fgpu-flush-denormals-to-zero", "-mno-cumode"});

    write_binary_file(out_dir + "/probe_engine_wgp.co", engine_wgp.code);
    write_binary_file(out_dir + "/probe_engine_cu.co", engine_cu.code);
    write_binary_file(out_dir + "/probe_default.co", bare_default.code);
    write_binary_file(out_dir + "/probe_ftz.co", ftz_neg.code);

    std::printf(
        "OFFLINE_HIPRTC_OK version=%d.%d wgp_elf=%zu_B(%.1f_ms) cu_elf=%zu_B(%.1f_ms) "
        "default_elf=%zu_B ftz_elf=%zu_B\n",
        major, minor, engine_wgp.code.size(), engine_wgp.elapsed_ms, engine_cu.code.size(),
        engine_cu.elapsed_ms, bare_default.code.size(), ftz_neg.code.size());
    return 0;
}

int run_device_rtc(const std::string& prelude_path) {
    die_hip(hipInit(0), "hipInit");
    int dev_count = 0;
    die_hip(hipGetDeviceCount(&dev_count), "hipGetDeviceCount");
    if (dev_count <= 0) {
        std::fprintf(stderr, "FATAL: hipGetDeviceCount returned %d\n", dev_count);
        return 1;
    }
    die_hip(hipSetDevice(0), "hipSetDevice(0)");

    hipDeviceProp_t prop{};
    die_hip(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties");

    auto query_attr = [](hipDeviceAttribute_t attr) -> int {
        int val = -1;
        if (hipDeviceGetAttribute(&val, attr, 0) != hipSuccess) {
            return -1;
        }
        return val;
    };

    size_t free_b = 0;
    size_t total_b = 0;
    die_hip(hipMemGetInfo(&free_b, &total_b), "hipMemGetInfo");

    int rtc_major = 0;
    int rtc_minor = 0;
    hiprtcVersion(&rtc_major, &rtc_minor);
    int rt_ver = 0;
    int drv_ver = 0;
    die_hip(hipRuntimeGetVersion(&rt_ver), "hipRuntimeGetVersion");
    die_hip(hipDriverGetVersion(&drv_ver), "hipDriverGetVersion");

    std::printf("=== HIP DEVICE PROPERTIES ===\n");
    std::printf("DEVICE_COUNT=%d\n", dev_count);
    std::printf("DEVICE_NAME=%s\n", prop.name);
    std::printf("DEVICE_GCN_ARCH_NAME_RAW=%s\n", prop.gcnArchName);
    const std::string arch_base = strip_arch_base(prop.gcnArchName);
    std::printf("DEVICE_GCN_ARCH_BASE=%s\n", arch_base.c_str());
    std::printf("DEVICE_RUNTIME_VERSION=%d DRIVER_VERSION=%d HIPRTC_VERSION=%d.%d\n", rt_ver,
                drv_ver, rtc_major, rtc_minor);
    std::printf("DEVICE_WARP_SIZE=%d\n", prop.warpSize);
    std::printf("DEVICE_CU_COUNT=%d\n", prop.multiProcessorCount);
    std::printf("DEVICE_MAX_THREADS_PER_BLOCK=%d\n", prop.maxThreadsPerBlock);
    std::printf("DEVICE_SHARED_MEM_PER_BLOCK_BYTES=%zu\n", prop.sharedMemPerBlock);
    std::printf("DEVICE_L2_CACHE_BYTES=%d\n", prop.l2CacheSize);
    std::printf("DEVICE_TOTAL_GLOBAL_MEM_BYTES=%zu (%.2f GiB)\n", prop.totalGlobalMem,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    std::printf("DEVICE_MEM_GET_INFO_FREE_BYTES=%zu (%.2f GiB) TOTAL_BYTES=%zu (%.2f GiB)\n",
                free_b, static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0), total_b,
                static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0));
    std::printf("DEVICE_ATTR_INTEGRATED=%d\n", query_attr(hipDeviceAttributeIntegrated));
    std::printf("DEVICE_ATTR_CAN_MAP_HOST_MEMORY=%d\n",
                query_attr(hipDeviceAttributeCanMapHostMemory));
    std::printf("DEVICE_ATTR_HOST_REGISTER_SUPPORTED=%d\n",
                query_attr(hipDeviceAttributeHostRegisterSupported));
    std::printf("DEVICE_ATTR_MANAGED_MEMORY=%d\n", query_attr(hipDeviceAttributeManagedMemory));
    std::printf("DEVICE_ATTR_CONCURRENT_MANAGED_ACCESS=%d\n",
                query_attr(hipDeviceAttributeConcurrentManagedAccess));
    std::printf("DEVICE_ATTR_PAGEABLE_MEMORY_ACCESS=%d\n",
                query_attr(hipDeviceAttributePageableMemoryAccess));
    std::printf("DEVICE_ATTR_PAGEABLE_USES_HOST_PAGE_TABLES=%d\n",
                query_attr(hipDeviceAttributePageableMemoryAccessUsesHostPageTables));
    std::printf("DEVICE_ATTR_DIRECT_MANAGED_MEM_FROM_HOST=%d\n",
                query_attr(hipDeviceAttributeDirectManagedMemAccessFromHost));
    std::printf("DEVICE_ATTR_FINE_GRAIN_SUPPORT=%d\n",
                query_attr(hipDeviceAttributeFineGrainSupport));

    if (prop.warpSize != 32) {
        std::fprintf(stderr, "FATAL: expected warpSize == 32, got %d\n", prop.warpSize);
        return 1;
    }

    const std::string prelude = read_text_file(prelude_path);
    const std::string source = prelude + "\n" + FWE_PROBE_KERNEL_UNIT;

    setenv("AMD_COMGR_CACHE", "0", 1);
    const auto cold_wgp =
        compile_hiprtc_unit("fwe_rtc_wgp_cold.cu", source, engine_hiprtc_flags(arch_base, false));
    unsetenv("AMD_COMGR_CACHE");
    const auto warm_wgp =
        compile_hiprtc_unit("fwe_rtc_wgp_warm.cu", source, engine_hiprtc_flags(arch_base, false));
    const auto warm_cu =
        compile_hiprtc_unit("fwe_rtc_cu_warm.cu", source, engine_hiprtc_flags(arch_base, true));

    std::printf(
        "HIPRTC_COMPILE arch=%s wgp_cold_ms=%.2f wgp_warm_ms=%.2f wgp_elf_bytes=%zu "
        "cu_warm_ms=%.2f cu_elf_bytes=%zu\n",
        arch_base.c_str(), cold_wgp.elapsed_ms, warm_wgp.elapsed_ms, cold_wgp.code.size(),
        warm_cu.elapsed_ms, warm_cu.code.size());

    constexpr uint32_t N_ROWS = 64;
    constexpr uint32_t N_BLOCKS = 64;
    constexpr size_t W_BLOCK_BYTES = 34;
    constexpr size_t X_BLOCK_BYTES = 36;

    std::vector<uint8_t> h_w(static_cast<size_t>(N_ROWS) * N_BLOCKS * W_BLOCK_BYTES);
    std::vector<uint8_t> h_x(static_cast<size_t>(N_BLOCKS) * X_BLOCK_BYTES);
    std::vector<float> ref_out(N_ROWS, 0.0f);

    uint64_t rng = 0x243f6a8885a308d3ULL;
    auto next_u32 = [&rng]() -> uint32_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return static_cast<uint32_t>((rng * 0x2545f4914f6cdd1dULL) >> 32);
    };

    // Populate `Q8_1` activation blocks (`(u16 d_f16, u16 s_f16, i8 qs[32])`, `qs in -127..=127`).
    for (uint32_t b = 0; b < N_BLOCKS; ++b) {
        uint8_t* yb = h_x.data() + static_cast<size_t>(b) * X_BLOCK_BYTES;
        uint16_t yd_f16 = 0x3000u;
        if (b == 3) {
            yd_f16 = 0x0007u; // f16 subnormal activation scale
        } else {
            const uint16_t exp = static_cast<uint16_t>(9 + (b % 7)) << 10;
            const uint16_t frac = static_cast<uint16_t>(next_u32() & 0x03ffu);
            yd_f16 = exp | frac;
        }
        yb[0] = static_cast<uint8_t>(yd_f16 & 0xffu);
        yb[1] = static_cast<uint8_t>(yd_f16 >> 8);
        yb[2] = 0u;
        yb[3] = 0u;
        for (uint32_t q = 0; q < 32; ++q) {
            // `Q8_1` activations strictly span `-127..=127` (255 levels; `-128` is forbidden).
            const int v_int = static_cast<int>(next_u32() % 255u) - 127;
            yb[4 + q] = static_cast<uint8_t>(static_cast<int8_t>(v_int));
        }
    }

    for (uint32_t r = 0; r < N_ROWS; ++r) {
        for (uint32_t b = 0; b < N_BLOCKS; ++b) {
            uint8_t* wb = h_w.data() + (static_cast<size_t>(r) * N_BLOCKS + b) * W_BLOCK_BYTES;
            uint16_t wd_f16 = 0x3400u;
            if ((r + b) % 19 == 0) {
                wd_f16 = 0x0005u; // f16 subnormal weight scale
            } else {
                const uint16_t sign = ((r ^ b) & 1u) ? 0x8000u : 0x0000u;
                const uint16_t exp = static_cast<uint16_t>(10 + ((r + 3 * b) % 8)) << 10;
                const uint16_t frac = static_cast<uint16_t>(next_u32() & 0x03ffu);
                wd_f16 = sign | exp | frac;
            }
            wb[0] = static_cast<uint8_t>(wd_f16 & 0xffu);
            wb[1] = static_cast<uint8_t>(wd_f16 >> 8);
            for (uint32_t q = 0; q < 32; ++q) {
                const int8_t v =
                    (q == 0 && b == 0)
                        ? static_cast<int8_t>(-128)
                        : static_cast<int8_t>(static_cast<int>(next_u32() & 0xffu) - 128);
                wb[2 + q] = static_cast<uint8_t>(v);
            }
        }

        // Exact `fwe_core::ieee_lane32::lanes_q8_0` 32-lane reference (4 lanes/block, 8 blocks/step).
        float lane_acc[32] = {};
        const uint8_t* row_w = h_w.data() + static_cast<size_t>(r) * N_BLOCKS * W_BLOCK_BYTES;
        for (uint32_t lane = 0; lane < 32; ++lane) {
            const uint32_t kbx0 = lane / 4u;
            const uint32_t sub = lane % 4u;
            const uint32_t elem_off = 8u * sub;
            float sum = 0.0f;
            for (uint32_t kbx = kbx0; kbx < N_BLOCKS; kbx += 8u) {
                const uint8_t* wb = row_w + static_cast<size_t>(kbx) * W_BLOCK_BYTES;
                const uint8_t* yb = h_x.data() + static_cast<size_t>(kbx) * X_BLOCK_BYTES;
                const uint16_t wd_f16 =
                    static_cast<uint16_t>(wb[0]) | (static_cast<uint16_t>(wb[1]) << 8);
                const uint16_t yd_f16 =
                    static_cast<uint16_t>(yb[0]) | (static_cast<uint16_t>(yb[1]) << 8);
                int32_t sumi = 0;
                for (uint32_t k = 0; k < 8u; ++k) {
                    const int32_t wq = static_cast<int32_t>(static_cast<int8_t>(wb[2 + elem_off + k]));
                    const int32_t yq = static_cast<int32_t>(static_cast<int8_t>(yb[4 + elem_off + k]));
                    sumi += wq * yq;
                }
                const float scale = host_ieee_mul(host_f16_to_f32(wd_f16), host_f16_to_f32(yd_f16));
                sum = std::fma(scale, static_cast<float>(sumi), sum);
            }
            lane_acc[lane] = sum;
        }
        ref_out[r] = host_butterfly_reduce_32(lane_acc);
    }

    hipStream_t stream = nullptr;
    die_hip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "hipStreamCreateWithFlags");

    void* d_w = nullptr;
    void* d_x = nullptr;
    void* d_out = nullptr;
    die_hip(hipMalloc(&d_w, h_w.size()), "hipMalloc(d_w)");
    die_hip(hipMalloc(&d_x, h_x.size()), "hipMalloc(d_x)");
    die_hip(hipMalloc(&d_out, N_ROWS * sizeof(float)), "hipMalloc(d_out)");
    die_hip(hipMemcpyAsync(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice, stream),
            "hipMemcpyAsync(d_w)");
    die_hip(hipMemcpyAsync(d_x, h_x.data(), h_x.size(), hipMemcpyHostToDevice, stream),
            "hipMemcpyAsync(d_x)");

    struct __attribute__((packed)) Q8DotArgs {
        uint64_t w_ptr;
        uint64_t x_ptr;
        uint64_t out_ptr;
        uint32_t n_blocks;
        uint32_t n_rows;
    };

    for (const auto& [mode_name, bundle] :
         {std::pair{"wgp(-mno-cumode)", &warm_wgp}, std::pair{"cu(-mcumode)", &warm_cu}}) {
        hipModule_t mod = nullptr;
        die_hip(hipModuleLoadData(&mod, bundle->code.data()), "hipModuleLoadData");
        hipFunction_t fn = nullptr;
        die_hip(hipModuleGetFunction(&fn, mod, "fwe_probe_q8_0_row_dot"), "hipModuleGetFunction");
        die_hip(hipMemsetAsync(d_out, 0, N_ROWS * sizeof(float), stream), "hipMemsetAsync");

        Q8DotArgs args{
            reinterpret_cast<uint64_t>(d_w),
            reinterpret_cast<uint64_t>(d_x),
            reinterpret_cast<uint64_t>(d_out),
            N_BLOCKS,
            N_ROWS,
        };
        launch_packed(fn, N_ROWS, 32, 0, stream, &args, sizeof(args));

        std::vector<float> got(N_ROWS, 0.0f);
        die_hip(
            hipMemcpyAsync(got.data(), d_out, N_ROWS * sizeof(float), hipMemcpyDeviceToHost, stream),
            "hipMemcpyAsync(got)");
        die_hip(hipStreamSynchronize(stream), "hipStreamSynchronize");
        die_hip(hipModuleUnload(mod), "hipModuleUnload");

        uint32_t diff_rows = 0;
        for (uint32_t r = 0; r < N_ROWS; ++r) {
            if (f32_to_bits(got[r]) != f32_to_bits(ref_out[r])) {
                std::fprintf(stderr, "MISMATCH mode=%s row=%u got=0x%08x ref=0x%08x\n", mode_name,
                             r, f32_to_bits(got[r]), f32_to_bits(ref_out[r]));
                ++diff_rows;
            }
        }
        const uint64_t digest = fork_fnv1a64(got.data(), got.size() * sizeof(float));
        std::printf("HIPRTC_Q8_0_VERIFY mode=%s rows=%u blocks=%u diff_rows=%u digest=%016llx\n",
                    mode_name, N_ROWS, N_BLOCKS, diff_rows,
                    static_cast<unsigned long long>(digest));
        if (diff_rows != 0) {
            return 1;
        }
    }

    die_hip(hipFree(d_out), "hipFree(d_out)");
    die_hip(hipFree(d_x), "hipFree(d_x)");
    die_hip(hipFree(d_w), "hipFree(d_w)");
    die_hip(hipStreamDestroy(stream), "hipStreamDestroy");
    std::printf("DEVICE_RTC_STATUS=PASS\n");
    return 0;
}

std::vector<int> parse_cpu_list(const char* csv) {
    cpu_set_t proc_allowed;
    CPU_ZERO(&proc_allowed);
    if (sched_getaffinity(0, sizeof(proc_allowed), &proc_allowed) != 0) {
        std::perror("FATAL: sched_getaffinity(0)");
        std::exit(1);
    }

    std::vector<int> out;
    if (!csv || !*csv) {
        std::fprintf(stderr, "FATAL: empty CPU affinity list\n");
        std::exit(1);
    }
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        const auto first = item.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) {
            continue;
        }
        const auto last = item.find_last_not_of(" \t\r\n");
        item = item.substr(first, last - first + 1);
        const auto dash = item.find('-');
        int lo = -1;
        int hi = -1;
        try {
            if (dash == std::string::npos) {
                lo = std::stoi(item);
                hi = lo;
            } else {
                lo = std::stoi(item.substr(0, dash));
                hi = std::stoi(item.substr(dash + 1));
            }
        } catch (...) {
            std::fprintf(stderr, "FATAL: malformed CPU list token `%s`\n", item.c_str());
            std::exit(1);
        }
        if (lo < 0 || hi < lo || hi >= CPU_SETSIZE) {
            std::fprintf(stderr, "FATAL: CPU range `%s` outside [0, %d)\n", item.c_str(),
                         CPU_SETSIZE);
            std::exit(1);
        }
        for (int c = lo; c <= hi; ++c) {
            if (!CPU_ISSET(c, &proc_allowed)) {
                std::fprintf(
                    stderr,
                    "FATAL: requested CPU %d is outside process allowed affinity mask!\n", c);
                std::exit(1);
            }
            out.push_back(c);
        }
    }
    if (out.empty()) {
        std::fprintf(stderr, "FATAL: parsed 0 CPUs from `%s`\n", csv);
        std::exit(1);
    }
    return out;
}

void pin_current_thread_or_die(int cpu) {
    if (cpu < 0 || cpu >= CPU_SETSIZE) {
        std::fprintf(stderr, "FATAL: invalid CPU id %d for thread pinning\n", cpu);
        std::exit(1);
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    const int rc = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    if (rc != 0) {
        std::fprintf(stderr, "FATAL: pthread_setaffinity_np(cpu=%d) failed: %s (%d)\n", cpu,
                     std::strerror(rc), rc);
        std::exit(1);
    }
}

uint64_t compute_host_u64x2_xor_digest(const void* base, size_t total_bytes) {
    const uint64_t n_vec = static_cast<uint64_t>(total_bytes / 16);
    const auto* src = static_cast<const uint64_t*>(base);
    uint64_t acc = 0;
    for (uint64_t i = 0; i < n_vec; ++i) {
        acc ^= src[2 * i] ^ (src[2 * i + 1] + 0x9e3779b97f4a7c15ULL);
    }
    return acc;
}

struct StreamSweepResult {
    double best_gbps = 0.0;
    double median_gbps = 0.0;
    uint64_t xor_digest = 0;
};

StreamSweepResult measure_gpu_stream_read(hipFunction_t fn_read,
                                          hipStream_t stream,
                                          uint64_t dev_ptr,
                                          size_t total_bytes,
                                          uint32_t grid_blocks,
                                          uint32_t block_threads,
                                          void* d_partials,
                                          std::vector<uint64_t>& h_partials,
                                          int passes) {
    const uint64_t n_vec = static_cast<uint64_t>(total_bytes / 16);
    struct __attribute__((packed)) ReadArgs {
        uint64_t src_ptr;
        uint64_t out_ptr;
        uint64_t n_vec;
    } args{dev_ptr, reinterpret_cast<uint64_t>(d_partials), n_vec};

    launch_packed(fn_read, grid_blocks, block_threads, 0, stream, &args, sizeof(args));
    die_hip(hipStreamSynchronize(stream), "warmup hipStreamSynchronize");

    hipEvent_t ev0 = nullptr;
    hipEvent_t ev1 = nullptr;
    die_hip(hipEventCreate(&ev0), "hipEventCreate(ev0)");
    die_hip(hipEventCreate(&ev1), "hipEventCreate(ev1)");

    std::vector<double> gbps_samples;
    gbps_samples.reserve(static_cast<size_t>(passes));
    for (int p = 0; p < passes; ++p) {
        die_hip(hipEventRecord(ev0, stream), "hipEventRecord(ev0)");
        launch_packed(fn_read, grid_blocks, block_threads, 0, stream, &args, sizeof(args));
        die_hip(hipEventRecord(ev1, stream), "hipEventRecord(ev1)");
        die_hip(hipEventSynchronize(ev1), "hipEventSynchronize(ev1)");
        float ms = 0.0f;
        die_hip(hipEventElapsedTime(&ms, ev0, ev1), "hipEventElapsedTime");
        const double secs = static_cast<double>(ms) * 1e-3;
        gbps_samples.push_back(static_cast<double>(total_bytes) / (secs * 1e9));
    }

    die_hip(hipMemcpyAsync(h_partials.data(), d_partials, grid_blocks * sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream),
            "hipMemcpyAsync(partials)");
    die_hip(hipStreamSynchronize(stream), "hipStreamSynchronize(partials)");
    die_hip(hipEventDestroy(ev1), "hipEventDestroy(ev1)");
    die_hip(hipEventDestroy(ev0), "hipEventDestroy(ev0)");

    uint64_t digest = 0;
    for (uint32_t i = 0; i < grid_blocks; ++i) {
        digest ^= h_partials[i];
    }

    std::sort(gbps_samples.begin(), gbps_samples.end());
    return StreamSweepResult{
        gbps_samples.back(),
        gbps_samples[gbps_samples.size() / 2],
        digest,
    };
}

void fill_host_u64x2_parallel(void* base,
                              size_t total_bytes,
                              uint64_t seed,
                              const std::vector<int>& cpus) {
    if (cpus.empty()) {
        std::fprintf(stderr, "FATAL: fill_host_u64x2_parallel requires non-empty CPU list\n");
        std::exit(1);
    }
    const uint64_t n_vec = static_cast<uint64_t>(total_bytes / 16);
    auto* dst = static_cast<uint64_t*>(base);
    const size_t n_threads = cpus.size();
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (size_t t = 0; t < n_threads; ++t) {
        const int cpu = cpus[t];
        workers.emplace_back([dst, n_vec, seed, t, n_threads, cpu]() {
            pin_current_thread_or_die(cpu);
            const uint64_t chunk = (n_vec + n_threads - 1) / n_threads;
            const uint64_t begin = static_cast<uint64_t>(t) * chunk;
            const uint64_t end = std::min<uint64_t>(n_vec, begin + chunk);
            for (uint64_t i = begin; i < end; ++i) {
                dst[2 * i] = (i * 0x9e3779b97f4a7c15ULL) ^ seed;
                dst[2 * i + 1] = ((i + 1ULL) * 0xbf58476d1ce4e5b9ULL) ^ (seed >> 1);
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
}

StreamSweepResult measure_cpu_stream_read(const void* base,
                                          size_t total_bytes,
                                          const std::vector<int>& cpus,
                                          int passes) {
    if (cpus.empty()) {
        std::fprintf(stderr, "FATAL: measure_cpu_stream_read requires non-empty CPU list\n");
        std::exit(1);
    }
    const uint64_t n_vec = static_cast<uint64_t>(total_bytes / 16);
    const auto* src = static_cast<const uint64_t*>(base);
    const size_t n_threads = cpus.size();

    auto run_once = [&](uint64_t& out_xor) -> double {
        std::vector<uint64_t> partial(n_threads, 0);
        std::atomic<size_t> ready{0};
        std::atomic<bool> go{false};
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (size_t t = 0; t < n_threads; ++t) {
            const int cpu = cpus[t];
            workers.emplace_back([&, t, cpu]() {
                pin_current_thread_or_die(cpu);

                const uint64_t chunk = (n_vec + n_threads - 1) / n_threads;
                const uint64_t begin = static_cast<uint64_t>(t) * chunk;
                const uint64_t end = std::min<uint64_t>(n_vec, begin + chunk);
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) {
                }
                uint64_t acc0 = 0;
                uint64_t acc1 = 0;
                uint64_t i = begin;
                for (; i + 1 < end; i += 2) {
                    const uint64_t a0 = src[2 * i];
                    const uint64_t a1 = src[2 * i + 1];
                    const uint64_t b0 = src[2 * (i + 1)];
                    const uint64_t b1 = src[2 * (i + 1) + 1];
                    acc0 ^= a0 ^ (a1 + 0x9e3779b97f4a7c15ULL);
                    acc1 ^= b0 ^ (b1 + 0x9e3779b97f4a7c15ULL);
                }
                for (; i < end; ++i) {
                    acc0 ^= src[2 * i] ^ (src[2 * i + 1] + 0x9e3779b97f4a7c15ULL);
                }
                partial[t] = acc0 ^ acc1;
            });
        }
        while (ready.load(std::memory_order_acquire) < n_threads) {
        }
        const auto t0 = std::chrono::steady_clock::now();
        go.store(true, std::memory_order_release);
        for (auto& w : workers) {
            w.join();
        }
        const auto t1 = std::chrono::steady_clock::now();
        uint64_t x = 0;
        for (uint64_t p : partial) {
            x ^= p;
        }
        out_xor = x;
        const double secs = std::chrono::duration<double>(t1 - t0).count();
        return static_cast<double>(total_bytes) / (secs * 1e9);
    };

    uint64_t warm_digest = 0;
    (void)run_once(warm_digest);

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(passes));
    uint64_t digest = 0;
    for (int p = 0; p < passes; ++p) {
        samples.push_back(run_once(digest));
    }
    std::sort(samples.begin(), samples.end());
    return StreamSweepResult{samples.back(), samples[samples.size() / 2], digest};
}

int run_allocator_bw(const std::string& prelude_path, const std::string& shm_dir) {
    die_hip(hipInit(0), "hipInit");
    die_hip(hipSetDevice(0), "hipSetDevice(0)");

    hipDeviceProp_t prop{};
    die_hip(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties");
    const std::string arch_base = strip_arch_base(prop.gcnArchName);

    const std::string prelude = read_text_file(prelude_path);
    const std::string source = prelude + "\n" + FWE_PROBE_KERNEL_UNIT;
    const auto compiled =
        compile_hiprtc_unit("fwe_stream_bw.cu", source, engine_hiprtc_flags(arch_base, false));

    hipModule_t mod = nullptr;
    die_hip(hipModuleLoadData(&mod, compiled.code.data()), "hipModuleLoadData");
    hipFunction_t fn_fill = nullptr;
    hipFunction_t fn_read = nullptr;
    die_hip(hipModuleGetFunction(&fn_fill, mod, "fwe_probe_fill_u64x2"),
            "hipModuleGetFunction(fill)");
    die_hip(hipModuleGetFunction(&fn_read, mod, "fwe_probe_stream_read_u64x2"),
            "hipModuleGetFunction(read)");

    hipStream_t stream = nullptr;
    die_hip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "hipStreamCreateWithFlags");

    const uint32_t block_threads = 256;
    const uint32_t grid_blocks = static_cast<uint32_t>(std::max(40, prop.multiProcessorCount) * 16);
    void* d_partials = nullptr;
    die_hip(hipMalloc(&d_partials, grid_blocks * sizeof(uint64_t)), "hipMalloc(d_partials)");
    std::vector<uint64_t> h_partials(grid_blocks, 0);

    const char* phys_env = std::getenv("FWE_PHYSICAL_CPUS");
    const char* log_env = std::getenv("FWE_LOGICAL_CPUS");
    const std::vector<int> phys_cpus = parse_cpu_list(phys_env ? phys_env : "12,13,14,15");
    const std::vector<int> log_cpus =
        parse_cpu_list(log_env ? log_env : "12,13,14,15,28,29,30,31");

    const size_t stream_gib =
        std::getenv("FWE_STREAM_GIB")
            ? static_cast<size_t>(std::stoul(std::getenv("FWE_STREAM_GIB")))
            : 4;
    const size_t stream_bytes = stream_gib * (1024ULL * 1024ULL * 1024ULL);
    const size_t reg_file_bytes = 1024ULL * 1024ULL * 1024ULL;
    constexpr uint64_t PATTERN_SEED = 0x517cc1b727220a95ULL;
    constexpr int PASSES = 5;

    std::printf("=== 1-GIB READ-ONLY FILE MMAP DOUBLE-REGISTER & LOUD-ERROR CHECK ===\n");
    {
        const hipError_t null_rc = hipHostRegister(
            nullptr, 4096,
            hipHostRegisterPortable | hipHostRegisterMapped | hipHostRegisterReadOnly);
        std::printf("BW_REGISTER_NULL_ERR=%d (%s)\n", static_cast<int>(null_rc),
                    hipGetErrorString(null_rc));
        if (null_rc == hipSuccess) {
            std::fprintf(stderr,
                         "FATAL: hipHostRegister(nullptr) unexpectedly returned hipSuccess\n");
            return 1;
        }

        const std::string file_path = shm_dir + "/fwe_reg_probe_1gib.bin";
        struct ScopedProbeFile {
            std::string path;
            int wfd = -1;
            int rfd = -1;
            void* map_ptr = MAP_FAILED;
            size_t map_len = 0;
            bool registered = false;
            ~ScopedProbeFile() {
                if (registered && map_ptr != MAP_FAILED) {
                    (void)hipHostUnregister(map_ptr);
                }
                if (map_ptr != MAP_FAILED) {
                    ::munmap(map_ptr, map_len);
                }
                if (wfd >= 0) {
                    ::close(wfd);
                }
                if (rfd >= 0) {
                    ::close(rfd);
                }
                if (!path.empty()) {
                    ::unlink(path.c_str());
                }
            }
        } probe_file{file_path};

        probe_file.wfd = ::open(file_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
        if (probe_file.wfd < 0) {
            std::perror("open 1 GiB probe file");
            return 1;
        }
        const int falloc_rc =
            ::posix_fallocate(probe_file.wfd, 0, static_cast<off_t>(reg_file_bytes));
        if (falloc_rc != 0) {
            std::fprintf(stderr, "FATAL: posix_fallocate(1 GiB in %s) failed: %s (%d)\n",
                         shm_dir.c_str(), std::strerror(falloc_rc), falloc_rc);
            return 1;
        }
        probe_file.map_len = reg_file_bytes;
        probe_file.map_ptr =
            ::mmap(nullptr, reg_file_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, probe_file.wfd, 0);
        if (probe_file.map_ptr == MAP_FAILED) {
            std::perror("mmap(PROT_READ|PROT_WRITE)");
            return 1;
        }
        fill_host_u64x2_parallel(probe_file.map_ptr, reg_file_bytes, PATTERN_SEED, log_cpus);
        const uint64_t expected_1gib_digest =
            compute_host_u64x2_xor_digest(probe_file.map_ptr, reg_file_bytes);
        if (expected_1gib_digest == 0) {
            std::fprintf(stderr, "FATAL: expected non-zero 1 GiB pattern XOR digest\n");
            return 1;
        }
        ::munmap(probe_file.map_ptr, reg_file_bytes);
        probe_file.map_ptr = MAP_FAILED;
        ::close(probe_file.wfd);
        probe_file.wfd = -1;

        probe_file.rfd = ::open(file_path.c_str(), O_RDONLY);
        if (probe_file.rfd < 0) {
            std::perror("open(O_RDONLY)");
            return 1;
        }
        probe_file.map_ptr =
            ::mmap(nullptr, reg_file_bytes, PROT_READ, MAP_SHARED, probe_file.rfd, 0);
        if (probe_file.map_ptr == MAP_FAILED) {
            std::perror("mmap(PROT_READ)");
            return 1;
        }

        const unsigned int ro_flags =
            hipHostRegisterPortable | hipHostRegisterMapped | hipHostRegisterReadOnly;
        const hipError_t ro_rc1 = hipHostRegister(probe_file.map_ptr, reg_file_bytes, ro_flags);
        std::printf("BW_FILE_MMAP_PROT_READ_REGISTER_RC=%d (%s)\n", static_cast<int>(ro_rc1),
                    hipGetErrorString(ro_rc1));

        bool used_prot_rw_fallback_probe = false;
        if (ro_rc1 != hipSuccess) {
            (void)hipGetLastError();
            ::munmap(probe_file.map_ptr, reg_file_bytes);
            probe_file.map_ptr = ::mmap(nullptr, reg_file_bytes, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE, probe_file.rfd, 0);
            if (probe_file.map_ptr == MAP_FAILED) {
                std::perror("mmap(PROT_READ|PROT_WRITE, MAP_PRIVATE)");
                return 1;
            }
            used_prot_rw_fallback_probe = true;
            die_hip(hipHostRegister(probe_file.map_ptr, reg_file_bytes, ro_flags),
                    "hipHostRegister(MAP_PRIVATE PROT_READ|PROT_WRITE)");
        }
        probe_file.registered = true;

        // Probe duplicate live `hipHostRegister` while already registered: verify loud error (or
        // balance extra unregister if the runtime refcounts).
        const hipError_t dup_rc = hipHostRegister(probe_file.map_ptr, reg_file_bytes, ro_flags);
        std::printf("BW_REGISTER_DUPLICATE_ACTIVE_RC=%d (%s)\n", static_cast<int>(dup_rc),
                    hipGetErrorString(dup_rc));
        if (dup_rc == hipSuccess) {
            die_hip(hipHostUnregister(probe_file.map_ptr), "hipHostUnregister(duplicate_active)");
        } else {
            (void)hipGetLastError();
        }

        void* dptr1 = nullptr;
        die_hip(hipHostGetDevicePointer(&dptr1, probe_file.map_ptr, 0),
                "hipHostGetDevicePointer(pass1)");
        const auto reg_pass1 = measure_gpu_stream_read(
            fn_read, stream, reinterpret_cast<uint64_t>(dptr1), reg_file_bytes, grid_blocks,
            block_threads, d_partials, h_partials, 3);
        die_hip(hipHostUnregister(probe_file.map_ptr), "hipHostUnregister(pass1)");
        probe_file.registered = false;

        die_hip(hipHostRegister(probe_file.map_ptr, reg_file_bytes, ro_flags),
                "hipHostRegister(pass2)");
        probe_file.registered = true;
        void* dptr2 = nullptr;
        die_hip(hipHostGetDevicePointer(&dptr2, probe_file.map_ptr, 0),
                "hipHostGetDevicePointer(pass2)");
        const auto reg_pass2 = measure_gpu_stream_read(
            fn_read, stream, reinterpret_cast<uint64_t>(dptr2), reg_file_bytes, grid_blocks,
            block_threads, d_partials, h_partials, 3);
        die_hip(hipHostUnregister(probe_file.map_ptr), "hipHostUnregister(pass2)");
        probe_file.registered = false;

        std::printf(
            "BW_DOUBLE_REGISTER_1GIB vma_mode=%s host_digest=%016llx digest1=%016llx "
            "digest2=%016llx equal_host=%d median_gbps=%.2f best_gbps=%.2f\n",
            used_prot_rw_fallback_probe ? "MAP_PRIVATE_PROT_RW" : "MAP_SHARED_PROT_READ",
            static_cast<unsigned long long>(expected_1gib_digest),
            static_cast<unsigned long long>(reg_pass1.xor_digest),
            static_cast<unsigned long long>(reg_pass2.xor_digest),
            (reg_pass1.xor_digest == expected_1gib_digest &&
             reg_pass2.xor_digest == expected_1gib_digest)
                ? 1
                : 0,
            reg_pass2.median_gbps, reg_pass2.best_gbps);
        if (reg_pass1.xor_digest != expected_1gib_digest ||
            reg_pass2.xor_digest != expected_1gib_digest) {
            std::fprintf(
                stderr,
                "FATAL: 1 GiB double-register GPU readback did not match expected host digest!\n");
            return 1;
        }
    }

    std::printf("=== %zu-GIB STREAMING-READ BANDWIDTH SWEEP (ALLOCATORS & CPU) ===\n", stream_gib);
    uint64_t reference_xor_digest = 0;
    double hip_malloc_best_gbps = 0.0;

    // 1. hipMalloc (coarse-grained device arena)
    {
        void* d_buf = nullptr;
        die_hip(hipMalloc(&d_buf, stream_bytes), "hipMalloc(stream_bytes)");
        struct __attribute__((packed)) FillArgs {
            uint64_t dst;
            uint64_t n_vec;
            uint64_t seed;
        } fargs{reinterpret_cast<uint64_t>(d_buf), static_cast<uint64_t>(stream_bytes / 16),
                PATTERN_SEED};
        launch_packed(fn_fill, grid_blocks, block_threads, 0, stream, &fargs, sizeof(fargs));
        die_hip(hipStreamSynchronize(stream), "hipStreamSynchronize(fill hipMalloc)");

        const auto res = measure_gpu_stream_read(
            fn_read, stream, reinterpret_cast<uint64_t>(d_buf), stream_bytes, grid_blocks,
            block_threads, d_partials, h_partials, PASSES);
        die_hip(hipFree(d_buf), "hipFree(stream_bytes)");
        reference_xor_digest = res.xor_digest;
        hip_malloc_best_gbps = res.best_gbps;
        std::printf(
            "BW_STREAM allocator=hipMalloc bytes=%zu median_gbps=%.2f best_gbps=%.2f "
            "digest=%016llx\n",
            stream_bytes, res.median_gbps, res.best_gbps,
            static_cast<unsigned long long>(res.xor_digest));
    }

    // 2. hipHostMalloc explicit Coherent vs NonCoherent Mapped
    for (const auto& [label, flags] :
         {std::pair<const char*, unsigned int>{
              "hipHostMalloc_CoherentMapped",
              static_cast<unsigned int>(hipHostMallocPortable | hipHostMallocMapped |
                                        hipHostMallocCoherent)},
          std::pair<const char*, unsigned int>{
              "hipHostMalloc_NonCoherentMapped",
              static_cast<unsigned int>(hipHostMallocPortable | hipHostMallocMapped |
                                        hipHostMallocNonCoherent)}}) {
        void* h_buf = nullptr;
        die_hip(hipHostMalloc(&h_buf, stream_bytes, flags), label);
        void* d_ptr = nullptr;
        die_hip(hipHostGetDevicePointer(&d_ptr, h_buf, 0), "hipHostGetDevicePointer");
        fill_host_u64x2_parallel(h_buf, stream_bytes, PATTERN_SEED, log_cpus);

        const auto res = measure_gpu_stream_read(
            fn_read, stream, reinterpret_cast<uint64_t>(d_ptr), stream_bytes, grid_blocks,
            block_threads, d_partials, h_partials, PASSES);
        die_hip(hipHostFree(h_buf), "hipHostFree");
        std::printf(
            "BW_STREAM allocator=%s bytes=%zu median_gbps=%.2f best_gbps=%.2f vs_hipMalloc_pct=%.1f "
            "digest=%016llx match=%d\n",
            label, stream_bytes, res.median_gbps, res.best_gbps,
            100.0 * res.best_gbps / hip_malloc_best_gbps,
            static_cast<unsigned long long>(res.xor_digest),
            res.xor_digest == reference_xor_digest ? 1 : 0);
        if (res.xor_digest != reference_xor_digest) {
            return 1;
        }
    }

    // 3. hipHostRegister over 4 GiB mmap + CPU STREAM read on the same 4 GiB mapping
    {
        void* m_buf = ::mmap(nullptr, stream_bytes, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m_buf == MAP_FAILED) {
            std::perror("mmap(stream_bytes)");
            return 1;
        }
        fill_host_u64x2_parallel(m_buf, stream_bytes, PATTERN_SEED, log_cpus);

        const unsigned int reg_flags =
            hipHostRegisterPortable | hipHostRegisterMapped | hipHostRegisterReadOnly;
        die_hip(hipHostRegister(m_buf, stream_bytes, reg_flags), "hipHostRegister(4GiB mmap)");
        void* d_ptr = nullptr;
        die_hip(hipHostGetDevicePointer(&d_ptr, m_buf, 0), "hipHostGetDevicePointer(4GiB mmap)");
        const auto gpu_res = measure_gpu_stream_read(
            fn_read, stream, reinterpret_cast<uint64_t>(d_ptr), stream_bytes, grid_blocks,
            block_threads, d_partials, h_partials, PASSES);
        die_hip(hipHostUnregister(m_buf), "hipHostUnregister(4GiB mmap)");

        std::printf(
            "BW_STREAM allocator=hipHostRegister_ReadOnlyMmap bytes=%zu median_gbps=%.2f "
            "best_gbps=%.2f vs_hipMalloc_pct=%.1f digest=%016llx match=%d\n",
            stream_bytes, gpu_res.median_gbps, gpu_res.best_gbps,
            100.0 * gpu_res.best_gbps / hip_malloc_best_gbps,
            static_cast<unsigned long long>(gpu_res.xor_digest),
            gpu_res.xor_digest == reference_xor_digest ? 1 : 0);
        if (gpu_res.xor_digest != reference_xor_digest) {
            ::munmap(m_buf, stream_bytes);
            return 1;
        }

        const auto cpu_phys = measure_cpu_stream_read(m_buf, stream_bytes, phys_cpus, PASSES);
        std::printf(
            "BW_STREAM allocator=CPU_STREAM_%zuT_physical bytes=%zu median_gbps=%.2f best_gbps=%.2f "
            "digest=%016llx match=%d\n",
            phys_cpus.size(), stream_bytes, cpu_phys.median_gbps, cpu_phys.best_gbps,
            static_cast<unsigned long long>(cpu_phys.xor_digest),
            cpu_phys.xor_digest == reference_xor_digest ? 1 : 0);

        const auto cpu_smt = measure_cpu_stream_read(m_buf, stream_bytes, log_cpus, PASSES);
        std::printf(
            "BW_STREAM allocator=CPU_STREAM_%zuT_smt bytes=%zu median_gbps=%.2f best_gbps=%.2f "
            "digest=%016llx match=%d\n",
            log_cpus.size(), stream_bytes, cpu_smt.median_gbps, cpu_smt.best_gbps,
            static_cast<unsigned long long>(cpu_smt.xor_digest),
            cpu_smt.xor_digest == reference_xor_digest ? 1 : 0);

        ::munmap(m_buf, stream_bytes);
        if (cpu_phys.xor_digest != reference_xor_digest ||
            cpu_smt.xor_digest != reference_xor_digest) {
            return 1;
        }
    }

    // 4. hipMallocManaged (default fine-grained, then hipMemAdviseSetCoarseGrain)
    {
        void* u_buf = nullptr;
        const hipError_t m_rc = hipMallocManaged(&u_buf, stream_bytes, hipMemAttachGlobal);
        if (m_rc != hipSuccess) {
            std::printf("BW_STREAM allocator=hipMallocManaged_Default status=UNSUPPORTED err=%d(%s)\n",
                        static_cast<int>(m_rc), hipGetErrorString(m_rc));
        } else {
            fill_host_u64x2_parallel(u_buf, stream_bytes, PATTERN_SEED, log_cpus);
            const auto def_res = measure_gpu_stream_read(
                fn_read, stream, reinterpret_cast<uint64_t>(u_buf), stream_bytes, grid_blocks,
                block_threads, d_partials, h_partials, PASSES);
            std::printf(
                "BW_STREAM allocator=hipMallocManaged_Default bytes=%zu median_gbps=%.2f "
                "best_gbps=%.2f vs_hipMalloc_pct=%.1f digest=%016llx match=%d\n",
                stream_bytes, def_res.median_gbps, def_res.best_gbps,
                100.0 * def_res.best_gbps / hip_malloc_best_gbps,
                static_cast<unsigned long long>(def_res.xor_digest),
                def_res.xor_digest == reference_xor_digest ? 1 : 0);

            const hipError_t adv_rc =
                hipMemAdvise(u_buf, stream_bytes, hipMemAdviseSetCoarseGrain, 0);
            std::printf("BW_MANAGED_ADVISE_COARSE_RC=%d (%s)\n", static_cast<int>(adv_rc),
                        hipGetErrorString(adv_rc));
            if (adv_rc == hipSuccess) {
                const auto coarse_res = measure_gpu_stream_read(
                    fn_read, stream, reinterpret_cast<uint64_t>(u_buf), stream_bytes, grid_blocks,
                    block_threads, d_partials, h_partials, PASSES);
                std::printf(
                    "BW_STREAM allocator=hipMallocManaged_CoarseAdvise bytes=%zu median_gbps=%.2f "
                    "best_gbps=%.2f vs_hipMalloc_pct=%.1f digest=%016llx match=%d\n",
                    stream_bytes, coarse_res.median_gbps, coarse_res.best_gbps,
                    100.0 * coarse_res.best_gbps / hip_malloc_best_gbps,
                    static_cast<unsigned long long>(coarse_res.xor_digest),
                    coarse_res.xor_digest == reference_xor_digest ? 1 : 0);
            }
            die_hip(hipFree(u_buf), "hipFree(hipMallocManaged)");
        }
    }

    // 5. hipMemcpy copy rates
    std::printf("=== HIPMEMCPY TRANSFER RATES ===\n");
    {
        const size_t copy_gib = std::getenv("FWE_MEMCPY_GIB")
                                    ? static_cast<size_t>(std::stoul(std::getenv("FWE_MEMCPY_GIB")))
                                    : 1;
        const size_t copy_bytes = copy_gib * (1024ULL * 1024ULL * 1024ULL);

        auto time_copy = [&](const char* kind_label, auto&& fn_copy) {
            fn_copy();
            die_hip(hipStreamSynchronize(stream), "hipMemcpy warmup sync");
            std::vector<double> samples;
            for (int p = 0; p < 3; ++p) {
                const auto t0 = std::chrono::steady_clock::now();
                fn_copy();
                die_hip(hipStreamSynchronize(stream), "hipMemcpy sync");
                const auto t1 = std::chrono::steady_clock::now();
                const double secs = std::chrono::duration<double>(t1 - t0).count();
                samples.push_back(static_cast<double>(copy_bytes) / (secs * 1e9));
            }
            std::sort(samples.begin(), samples.end());
            std::printf("BW_MEMCPY kind=%s bytes=%zu median_gbps=%.2f best_gbps=%.2f\n", kind_label,
                        copy_bytes, samples[1], samples.back());
        };

        void* d_a = nullptr;
        void* d_b = nullptr;
        die_hip(hipMalloc(&d_a, copy_bytes), "hipMalloc(d_a)");
        die_hip(hipMalloc(&d_b, copy_bytes), "hipMalloc(d_b)");

        void* pageable = ::mmap(nullptr, copy_bytes, PROT_READ | PROT_WRITE,
                                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (pageable == MAP_FAILED) {
            std::perror("mmap(pageable)");
            return 1;
        }
        fill_host_u64x2_parallel(pageable, copy_bytes, PATTERN_SEED, log_cpus);
        time_copy("Pageable_HtoD", [&]() {
            die_hip(hipMemcpyAsync(d_a, pageable, copy_bytes, hipMemcpyHostToDevice, stream),
                    "Pageable_HtoD");
        });
        ::munmap(pageable, copy_bytes);

        void* pinned = nullptr;
        die_hip(
            hipHostMalloc(&pinned, copy_bytes, hipHostMallocPortable | hipHostMallocNonCoherent),
            "hipHostMalloc(pinned)");
        fill_host_u64x2_parallel(pinned, copy_bytes, PATTERN_SEED, log_cpus);
        time_copy("PinnedNonCoherent_HtoD", [&]() {
            die_hip(hipMemcpyAsync(d_a, pinned, copy_bytes, hipMemcpyHostToDevice, stream),
                    "Pinned_HtoD");
        });
        time_copy("Device_DtoH_PinnedNonCoherent", [&]() {
            die_hip(hipMemcpyAsync(pinned, d_a, copy_bytes, hipMemcpyDeviceToHost, stream),
                    "Pinned_DtoH");
        });
        die_hip(hipHostFree(pinned), "hipHostFree(pinned)");

        time_copy("Device_DtoD", [&]() {
            die_hip(hipMemcpyAsync(d_b, d_a, copy_bytes, hipMemcpyDeviceToDevice, stream), "DtoD");
        });

        die_hip(hipFree(d_b), "hipFree(d_b)");
        die_hip(hipFree(d_a), "hipFree(d_a)");
    }

    die_hip(hipFree(d_partials), "hipFree(d_partials)");
    die_hip(hipModuleUnload(mod), "hipModuleUnload");
    die_hip(hipStreamDestroy(stream), "hipStreamDestroy");
    std::printf("ALLOCATOR_BW_STATUS=PASS\n");
    return 0;
}

int run_arith_profile(const std::string& prelude_path, const std::string& out_dir) {
    die_hip(hipInit(0), "hipInit");
    die_hip(hipSetDevice(0), "hipSetDevice(0)");

    hipDeviceProp_t prop{};
    die_hip(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties");
    const std::string arch_base = strip_arch_base(prop.gcnArchName);

    const std::string prelude = read_text_file(prelude_path);
    const std::string source = prelude + "\n" + FWE_PROBE_KERNEL_UNIT;

    const uint32_t h_in[8] = {
        0x3f800001u,
        0x3f800001u,
        0xbf800002u,
        0x00800000u,
        0x00000001u,
        0x40ff7f80u,
        0xc07f7f80u,
        static_cast<uint32_t>(-17),
    };

    const std::vector<uint32_t> fn_in = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x00400000u, 0x007fffffu, 0x00800000u,
        0x3e800000u, 0x3f000000u, 0x3f317218u, 0x3f800000u, 0x3f800001u, 0x40000000u,
        0x40490fdbu, 0x42b17217u, 0x42b17218u, 0x7e800000u, 0x7f7fffffu, 0x7f800000u,
        0xbf800000u, 0xc2cff1b4u, 0xc2cff1b5u, 0xff800000u, 0x7fc00001u,
    };
    const uint32_t n_fn = static_cast<uint32_t>(fn_in.size());

    hipStream_t stream = nullptr;
    die_hip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "hipStreamCreateWithFlags");

    void* d_in = nullptr;
    void* d_lane_in = nullptr;
    void* d_out = nullptr;
    void* d_valu_out = nullptr;
    void* d_fn_in = nullptr;
    void* d_rcp = nullptr;
    void* d_exp = nullptr;
    std::vector<uint32_t> h_lane_in(128, 0);
    for (uint32_t lane = 0; lane < 32; ++lane) {
        h_lane_in[lane] = 0x3f800001u;
        h_lane_in[32 + lane] = 0x3f800001u;
        h_lane_in[64 + lane] = 0xbf800002u;
        h_lane_in[96 + lane] = 0x00800000u;
    }
    die_hip(hipMalloc(&d_in, sizeof(h_in)), "hipMalloc(d_in)");
    die_hip(hipMalloc(&d_lane_in, h_lane_in.size() * sizeof(uint32_t)), "hipMalloc(d_lane_in)");
    die_hip(hipMalloc(&d_out, 8 * sizeof(uint32_t)), "hipMalloc(d_out)");
    die_hip(hipMalloc(&d_valu_out, 64 * sizeof(uint32_t)), "hipMalloc(d_valu_out)");
    die_hip(hipMalloc(&d_fn_in, n_fn * sizeof(uint32_t)), "hipMalloc(d_fn_in)");
    die_hip(hipMalloc(&d_rcp, n_fn * sizeof(uint32_t)), "hipMalloc(d_rcp)");
    die_hip(hipMalloc(&d_exp, n_fn * sizeof(uint32_t)), "hipMalloc(d_exp)");
    die_hip(hipMemcpyAsync(d_in, h_in, sizeof(h_in), hipMemcpyHostToDevice, stream), "HtoD(d_in)");
    die_hip(hipMemcpyAsync(d_lane_in, h_lane_in.data(), h_lane_in.size() * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream),
            "HtoD(d_lane_in)");
    die_hip(hipMemcpyAsync(d_fn_in, fn_in.data(), n_fn * sizeof(uint32_t), hipMemcpyHostToDevice,
                           stream),
            "HtoD(d_fn_in)");

    struct ProfileCase {
        const char* name;
        const char* co_filename;
        std::vector<std::string> flags;
        uint32_t expect_raw_mad;
        uint32_t expect_sub_half;
        bool check_exact_engine;
    };

    const std::vector<ProfileCase> profiles = {
        {
            "hiprtc_default",
            "arith_hiprtc_default.co",
            {"--gpu-architecture=" + arch_base, "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1"},
            0x28800000u,
            0x00400000u,
            false,
        },
        {
            "fwe_engine_hip_options",
            "arith_fwe_engine.co",
            engine_hiprtc_flags(arch_base, false),
            0x00000000u,
            0x00400000u,
            true,
        },
        {
            "neg_control_fast_contract",
            "arith_neg_fast_contract.co",
            {"--gpu-architecture=" + arch_base, "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1",
             "-ffp-contract=fast", "-fno-gpu-flush-denormals-to-zero", "-mno-cumode"},
            0x28800000u,
            0x00400000u,
            false,
        },
        {
            "neg_control_ftz",
            "arith_neg_ftz.co",
            {"--gpu-architecture=" + arch_base, "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1",
             "-ffp-contract=off", "-fgpu-flush-denormals-to-zero", "-mno-cumode"},
            0x00000000u,
            0x00000000u,
            false,
        },
    };

    struct __attribute__((packed)) ArithArgs {
        uint64_t in_ptr;
        uint64_t out_ptr;
        uint64_t fn_in_ptr;
        uint64_t rcp_ptr;
        uint64_t exp_ptr;
        uint32_t n_fn;
    };

    std::printf("=== HIPRTC ARITHMETIC & SPECIAL-FUNCTION PROBES ===\n");
    for (const auto& prof : profiles) {
        const auto bundle = compile_hiprtc_unit(std::string(prof.name) + ".cu", source, prof.flags);
        write_binary_file(out_dir + "/" + prof.co_filename, bundle.code);

        hipModule_t mod = nullptr;
        die_hip(hipModuleLoadData(&mod, bundle.code.data()), "hipModuleLoadData(arith)");
        hipFunction_t fn_raw = nullptr;
        hipFunction_t fn = nullptr;
        die_hip(hipModuleGetFunction(&fn_raw, mod, "fwe_probe_raw_mad_only"),
                "hipModuleGetFunction(raw_mad)");
        die_hip(hipModuleGetFunction(&fn, mod, "fwe_probe_arith_profile"),
                "hipModuleGetFunction(arith)");
        die_hip(hipMemsetAsync(d_out, 0, 8 * sizeof(uint32_t), stream), "hipMemsetAsync(d_out)");
        die_hip(hipMemsetAsync(d_valu_out, 0, 64 * sizeof(uint32_t), stream),
                "hipMemsetAsync(d_valu_out)");

        struct __attribute__((packed)) RawMadArgs {
            uint64_t in_ptr;
            uint64_t lane_in_ptr;
            uint64_t out_ptr;
            uint64_t valu_out_ptr;
        } raw_args{reinterpret_cast<uint64_t>(d_in), reinterpret_cast<uint64_t>(d_lane_in),
                   reinterpret_cast<uint64_t>(d_out), reinterpret_cast<uint64_t>(d_valu_out)};
        launch_packed(fn_raw, 1, 32, 0, stream, &raw_args, sizeof(raw_args));

        ArithArgs args{
            reinterpret_cast<uint64_t>(d_in),
            reinterpret_cast<uint64_t>(d_out),
            reinterpret_cast<uint64_t>(d_fn_in),
            reinterpret_cast<uint64_t>(d_rcp),
            reinterpret_cast<uint64_t>(d_exp),
            n_fn,
        };
        launch_packed(fn, 1, 32, 0, stream, &args, sizeof(args));

        uint32_t got[8] = {};
        uint32_t got_valu[64] = {};
        std::vector<uint32_t> got_rcp(n_fn, 0);
        std::vector<uint32_t> got_exp(n_fn, 0);
        die_hip(hipMemcpyAsync(got, d_out, sizeof(got), hipMemcpyDeviceToHost, stream),
                "DtoH(got)");
        die_hip(hipMemcpyAsync(got_valu, d_valu_out, sizeof(got_valu), hipMemcpyDeviceToHost,
                               stream),
                "DtoH(got_valu)");
        die_hip(hipMemcpyAsync(got_rcp.data(), d_rcp, n_fn * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream),
                "DtoH(rcp)");
        die_hip(hipMemcpyAsync(got_exp.data(), d_exp, n_fn * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream),
                "DtoH(exp)");
        die_hip(hipStreamSynchronize(stream), "hipStreamSynchronize(arith)");
        die_hip(hipModuleUnload(mod), "hipModuleUnload(arith)");

        uint32_t fn_mismatches = 0;
        for (uint32_t i = 0; i < n_fn; ++i) {
            const float x = bits_to_f32(fn_in[i]);
            const uint32_t want_r = f32_to_bits(host_ieee_rcp_f32(x));
            const uint32_t want_e = f32_to_bits(host_ieee_exp_f32(x));
            if (got_rcp[i] != want_r || got_exp[i] != want_e) {
                ++fn_mismatches;
                if (prof.check_exact_engine) {
                    std::fprintf(stderr,
                                 "ARITH SPECIAL_FN MISMATCH idx=%u in=0x%08x rcp=0x%08x(want "
                                 "0x%08x) exp=0x%08x(want 0x%08x)\n",
                                 i, fn_in[i], got_rcp[i], want_r, got_exp[i], want_e);
                }
            }
        }

        const char* contract_state =
            (got[0] == 0x00000000u) ? "OFF(unfused)"
                                    : (got[0] == 0x28800000u ? "ON(fma)" : "OTHER");
        const char* denorm_state =
            (got[3] == 0x00400000u && got[4] == 0x00000001u && got[5] == 0x00000002u)
                ? "IEEE_PRESERVED"
                : ((got[3] == 0u && got[4] == 0u) ? "FLUSHED_TO_ZERO" : "PARTIAL");

        std::printf(
            "ARITH_PROFILE name=%s contract=%s denorm=%s salu_raw_mad=0x%08x valu_raw_mad=0x%08x "
            "guarded_mad=0x%08x explicit_fma=0x%08x salu_sub_half=0x%08x valu_sub_half=0x%08x "
            "sub_id=0x%08x sub_sum=0x%08x sudot4=%d active_lanes=%u special_fn_diff=%u/%u\n",
            prof.name, contract_state, denorm_state, got[0], got_valu[0], got[1], got[2], got[3],
            got_valu[32], got[4], got[5], static_cast<int32_t>(got[6]), got[7], fn_mismatches,
            n_fn);

        if (prof.check_exact_engine) {
            for (uint32_t lane = 0; lane < 32; ++lane) {
                if (got_valu[lane] != 0x00000000u || got_valu[32 + lane] != 0x00400000u) {
                    std::fprintf(stderr,
                                 "FATAL: VALU lane %u failed exactness: mad=0x%08x sub=0x%08x\n",
                                 lane, got_valu[lane], got_valu[32 + lane]);
                    return 1;
                }
            }
            if (got[0] != 0x00000000u || got[1] != 0x00000000u || got[2] != 0x28800000u ||
                got[3] != 0x00400000u || got[4] != 0x00000001u || got[5] != 0x00000002u ||
                static_cast<int32_t>(got[6]) != 28273 || got[7] != 32u || fn_mismatches != 0u) {
                std::fprintf(stderr, "FATAL: fwe_engine_hip_options failed exactness check!\n");
                return 1;
            }
        }
        if (std::strcmp(prof.name, "neg_control_fast_contract") == 0 &&
            (got[0] != prof.expect_raw_mad || got_valu[0] != prof.expect_raw_mad)) {
            std::fprintf(stderr,
                         "FATAL: contraction negative control did not contract "
                         "(salu=0x%08x valu=0x%08x)\n",
                         got[0], got_valu[0]);
            return 1;
        }
        if (std::strcmp(prof.name, "neg_control_ftz") == 0 &&
            (got[3] != prof.expect_sub_half || got_valu[32] != prof.expect_sub_half)) {
            std::fprintf(stderr,
                         "FATAL: FTZ negative control did not flush (salu=0x%08x valu=0x%08x)\n",
                         got[3], got_valu[32]);
            return 1;
        }
    }

    die_hip(hipFree(d_valu_out), "hipFree(d_valu_out)");
    die_hip(hipFree(d_lane_in), "hipFree(d_lane_in)");
    die_hip(hipFree(d_exp), "hipFree(d_exp)");
    die_hip(hipFree(d_rcp), "hipFree(d_rcp)");
    die_hip(hipFree(d_fn_in), "hipFree(d_fn_in)");
    die_hip(hipFree(d_out), "hipFree(d_out)");
    die_hip(hipFree(d_in), "hipFree(d_in)");
    die_hip(hipStreamDestroy(stream), "hipStreamDestroy");
    std::printf("ARITH_PROFILE_STATUS=PASS\n");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage:\n"
                     "  %s --offline-check <prelude_hip.cuh> <out_dir>\n"
                     "  %s device-rtc <prelude_hip.cuh>\n"
                     "  %s allocator-bw <prelude_hip.cuh> <shm_dir>\n"
                     "  %s arith-profile <prelude_hip.cuh> <out_dir>\n",
                     argv[0], argv[0], argv[0], argv[0]);
        return 2;
    }
    const std::string cmd(argv[1]);
    if (cmd == "--offline-check") {
        if (argc != 4) return 2;
        return run_offline_check(argv[2], argv[3]);
    }
    if (cmd == "device-rtc") {
        return run_device_rtc(argv[2]);
    }
    if (cmd == "allocator-bw") {
        if (argc != 4) return 2;
        return run_allocator_bw(argv[2], argv[3]);
    }
    if (cmd == "arith-profile") {
        if (argc != 4) return 2;
        return run_arith_profile(argv[2], argv[3]);
    }
    std::fprintf(stderr, "unknown subcommand `%s`\n", cmd.c_str());
    return 2;
}
