// Device contract probe: executes the exactness-relevant hardware behavior the IeeeLane32 order
// is written against and writes one 32-bit result per probe into `out_u32` (little-endian words
// read back by the host). Word 0 comes from the isolated raw-multiply-add kernel so its
// contraction codegen is observable without common-subexpression elimination against the guarded
// and explicit-fma forms; words 1-7 come from the main probe kernel.
//
//   out_u32[0]: raw `a * b + c` (must stay double-rounded under -ffp-contract=off)
//   out_u32[1]: `fwe_ieee_add_f32(fwe_ieee_mul_f32(a, b), c)` (must stay unfused)
//   out_u32[2]: explicit `fwe_fma_f32(a, b, c)` (must fuse to single-rounded FMA)
//   out_u32[3]: subnormal half-min-normal `sub_in * 0.5f` (0x00400000 under IEEE, 0 under FTZ)
//   out_u32[4]: minimum subnormal `min_sub * 1.0f` (0x00000001 under IEEE, 0 under FTZ)
//   out_u32[5]: subnormal addition `min_sub + min_sub` (0x00000002 under IEEE, 0 under FTZ)
//   out_u32[6]: signed `fwe_dp4a` edge case (`[-128, 127, -1, 64] . [-128, 127, 127, -64] + (-17)`)
//   out_u32[7]: lanes the `fwe_ballot_sync` + popcount machinery reports under the fixed
//               32-thread launch (the wave width itself is refused at target construction)

extern "C" __global__ __launch_bounds__(32) void fwe_device_probe_raw_mad(
    const u32* __restrict__ in_u32,
    u32* __restrict__ out_u32
) {
    if (threadIdx.x == 0u) {
        const float a = fwe_uint_as_float(in_u32[0]);
        const float b = fwe_uint_as_float(in_u32[1]);
        const float c = fwe_uint_as_float(in_u32[2]);
        out_u32[0] = fwe_float_as_uint(a * b + c);
    }
}

extern "C" __global__ __launch_bounds__(32) void fwe_device_probe(
    const u32* __restrict__ in_u32,
    u32* __restrict__ out_u32
) {
    const fwe_lane_mask_t active = fwe_ballot_sync(FWE_FULL_MASK, 1);
    if (threadIdx.x == 0u) {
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
        const float sub_min = min_sub * 1.0f;
        const float sub_sum = min_sub + min_sub;
        const int dot = fwe_dp4a(dp_a, dp_b, dp_c);
        const u32 lanes = fwe_popc32((u32)(active & 0xffffffffull))
            + fwe_popc32((u32)(active >> 32));

        out_u32[1] = fwe_float_as_uint(guarded_mad);
        out_u32[2] = fwe_float_as_uint(explicit_fma);
        out_u32[3] = fwe_float_as_uint(sub_half);
        out_u32[4] = fwe_float_as_uint(sub_min);
        out_u32[5] = fwe_float_as_uint(sub_sum);
        out_u32[6] = (u32)dot;
        out_u32[7] = lanes;
    }
}
