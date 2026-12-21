//! Device profile and arithmetic probes run once at [`crate::HipBackend`] initialization.
//!
//! The probe kernel executes the exactness-relevant hardware behavior the `IeeeLane32` order is
//! written against — unfused multiply-add, single-rounded explicit `fma`, IEEE subnormal
//! preservation, the signed 4-byte dot, and the 32-lane wave — and every result is compared
//! against the same expression computed on the host in Rust's strict floating-point semantics.
//! A device that answers any probe differently is refused at initialization, never adapted to.

use fwe_core::backend::BackendError;

use crate::hiprtc::KernelUnit;

/// Largest per-block shared-memory declaration the GLM-5.3-Flash kernel set launches with.
/// Devices reporting less per block are refused at initialization.
pub const REQUIRED_SHARED_BYTES_PER_BLOCK: usize = 64 * 1024;

/// Inputs fed to the probe kernel: `a`, `b`, `c` for the multiply-add probes (chosen so the
/// single- and double-rounded results differ by exactly the `2^-46` tail), the subnormal
/// operands, and the signed-dot edge case `[-128, 127, -1, 64] . [-128, 127, 127, -64] + (-17)`.
pub const PROBE_INPUTS: [u32; 8] = [
    0x3f80_0001,
    0x3f80_0001,
    0xbf80_0002,
    0x0080_0000,
    0x0000_0001,
    0x40ff_7f80,
    0xc07f_7f80,
    0xffff_ffef,
];

const PROBE_KERNEL_SOURCE: &str = r#"
extern "C" __global__ __launch_bounds__(32) void fwe_hip_device_probe(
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

        const float raw_mad = a * b + c;
        const float guarded_mad = fwe_ieee_add_f32(fwe_ieee_mul_f32(a, b), c);
        const float explicit_fma = fwe_fma_f32(a, b, c);
        const float sub_half = sub_in * 0.5f;
        const float sub_min = min_sub * 1.0f;
        const float sub_sum = min_sub + min_sub;
        const int dot = fwe_dp4a(dp_a, dp_b, dp_c);
        const u32 lanes = fwe_popc32((u32)(active & 0xffffffffull))
            + fwe_popc32((u32)(active >> 32));

        out_u32[0] = fwe_float_as_uint(raw_mad);
        out_u32[1] = fwe_float_as_uint(guarded_mad);
        out_u32[2] = fwe_float_as_uint(explicit_fma);
        out_u32[3] = fwe_float_as_uint(sub_half);
        out_u32[4] = fwe_float_as_uint(sub_min);
        out_u32[5] = fwe_float_as_uint(sub_sum);
        out_u32[6] = (u32)dot;
        out_u32[7] = lanes;
    }
}
"#;

/// Builds the standalone probe kernel unit compiled for the target at initialization and by
/// `fwe verify-hip-rtc` in CI.
pub fn device_probe_kernel_unit() -> Result<KernelUnit, BackendError> {
    Ok(KernelUnit::new(
        "fwe_hip_device_probe.cu",
        PROBE_KERNEL_SOURCE,
    )?)
}

/// Probe results read back from the device, all verified against host-computed expectations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceProbeResults {
    /// `a * b + c` double-rounded: contraction is off, so this must equal the unfused value.
    pub raw_mad_unfused: u32,
    /// `ieee_add(ieee_mul(a, b), c)`: the no-contract-attribute guard result.
    pub guarded_mad: u32,
    /// `fwe_fma_f32(a, b, c)`: single-rounded, the `2^-46` tail preserved.
    pub explicit_fma: u32,
    /// Half the minimum normal: `0x00400000` under IEEE, `0x00000000` under FTZ.
    pub subnormal_half: u32,
    /// The minimum subnormal times one: `0x00000001` under IEEE, `0x00000000` under FTZ.
    pub subnormal_min: u32,
    /// Minimum subnormal plus itself: `0x00000002` under IEEE, `0x00000000` under FTZ.
    pub subnormal_sum: u32,
    /// Signed 4-byte dot edge case, `28273` when `sudot4` behaves.
    pub sudot4_edge: u32,
    /// Active lanes in the wave: `32` on a wave32 device.
    pub wave_lanes: u32,
}

impl DeviceProbeResults {
    /// Verifies a 32-byte readback of the probe kernel's outputs against the same expressions
    /// computed on the host, naming the failed probe in the error.
    pub fn verify(readback: &[u8]) -> Result<Self, BackendError> {
        let words: [u32; 8] = readback
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| {
                BackendError::InvalidCapability(
                    "HIP device probe readback must be 32 bytes of little-endian words",
                )
            })?;
        let results = Self {
            raw_mad_unfused: words[0],
            guarded_mad: words[1],
            explicit_fma: words[2],
            subnormal_half: words[3],
            subnormal_min: words[4],
            subnormal_sum: words[5],
            sudot4_edge: words[6],
            wave_lanes: words[7],
        };
        let (a, b, c) = (
            f32::from_bits(PROBE_INPUTS[0]),
            f32::from_bits(PROBE_INPUTS[1]),
            f32::from_bits(PROBE_INPUTS[2]),
        );
        let sub_in = f32::from_bits(PROBE_INPUTS[3]);
        let min_sub = f32::from_bits(PROBE_INPUTS[4]);
        // The guarded multiply-add must stay unfused, so its expectation is the same host-side
        // unfused expression as the raw one.
        let unfused = (a * b + c).to_bits();
        let dot = PROBE_INPUTS[5]
            .to_le_bytes()
            .into_iter()
            .zip(PROBE_INPUTS[6].to_le_bytes())
            .map(|(x, y)| i32::from(x as i8) * i32::from(y as i8))
            .sum::<i32>()
            + i32::from(PROBE_INPUTS[7] as i8);
        let got = [
            results.raw_mad_unfused,
            results.guarded_mad,
            results.explicit_fma,
            results.subnormal_half,
            results.subnormal_min,
            results.subnormal_sum,
            results.sudot4_edge,
            results.wave_lanes,
        ];
        let want = [
            unfused,
            unfused,
            a.mul_add(b, c).to_bits(),
            (sub_in * 0.5).to_bits(),
            (min_sub * 1.0).to_bits(),
            (min_sub + min_sub).to_bits(),
            dot as u32,
            32,
        ];
        let failed_by = [
            "HIP device probe: raw multiply-add contracted (declared order is unfused)",
            "HIP device probe: guarded ieee multiply-add fused",
            "HIP device probe: explicit fma not single-rounded",
            "HIP device probe: subnormal times one half flushed to zero (FTZ)",
            "HIP device probe: minimum subnormal flushed to zero (FTZ)",
            "HIP device probe: subnormal addition flushed to zero (FTZ)",
            "HIP device probe: signed 4-byte dot edge case wrong (sudot4)",
            "HIP device probe: wave lane count is not 32",
        ];
        for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            if g != w {
                return Err(BackendError::InvalidCapability(failed_by[idx]));
            }
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The readback an in-contract device produces, computed from the same host-side expressions
    /// [`DeviceProbeResults::verify`] checks against.
    fn expected_readback() -> [u8; 32] {
        let (a, b, c) = (
            f32::from_bits(PROBE_INPUTS[0]),
            f32::from_bits(PROBE_INPUTS[1]),
            f32::from_bits(PROBE_INPUTS[2]),
        );
        let sub_in = f32::from_bits(PROBE_INPUTS[3]);
        let min_sub = f32::from_bits(PROBE_INPUTS[4]);
        let dot = PROBE_INPUTS[5]
            .to_le_bytes()
            .into_iter()
            .zip(PROBE_INPUTS[6].to_le_bytes())
            .map(|(x, y)| i32::from(x as i8) * i32::from(y as i8))
            .sum::<i32>()
            + i32::from(PROBE_INPUTS[7] as i8);
        let words = [
            (a * b + c).to_bits(),
            (a * b + c).to_bits(),
            a.mul_add(b, c).to_bits(),
            (sub_in * 0.5).to_bits(),
            (min_sub * 1.0).to_bits(),
            (min_sub + min_sub).to_bits(),
            dot as u32,
            32,
        ];
        let mut readback = [0_u8; 32];
        for (dst, word) in readback.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *dst = word.to_le_bytes();
        }
        readback
    }

    #[test]
    fn host_expectations_match_the_measured_window_values() -> Result<(), BackendError> {
        let results = DeviceProbeResults::verify(&expected_readback())?;
        // Gold values measured on the first on-device probe window.
        assert_eq!(results.raw_mad_unfused, 0x0000_0000);
        assert_eq!(results.guarded_mad, 0x0000_0000);
        assert_eq!(results.explicit_fma, 0x2880_0000);
        assert_eq!(results.subnormal_half, 0x0040_0000);
        assert_eq!(results.subnormal_min, 0x0000_0001);
        assert_eq!(results.subnormal_sum, 0x0000_0002);
        assert_eq!(results.sudot4_edge, 28273);
        assert_eq!(results.wave_lanes, 32);
        Ok(())
    }

    #[test]
    fn verify_refuses_a_contracted_raw_mad() -> Result<(), Box<dyn std::error::Error>> {
        let mut readback = expected_readback();
        readback[0..4].copy_from_slice(&0x2880_0000_u32.to_le_bytes());
        let Some(err) = DeviceProbeResults::verify(&readback).err() else {
            return Err("contracted raw mad was unexpectedly accepted".into());
        };
        assert!(err.to_string().contains("contracted"), "{err}");
        Ok(())
    }

    #[test]
    fn verify_refuses_a_wave64_lane_count() -> Result<(), Box<dyn std::error::Error>> {
        let mut readback = expected_readback();
        readback[28..32].copy_from_slice(&64_u32.to_le_bytes());
        let Some(err) = DeviceProbeResults::verify(&readback).err() else {
            return Err("wave64 lane count was unexpectedly accepted".into());
        };
        assert!(err.to_string().contains("wave lane count"), "{err}");
        Ok(())
    }

    #[test]
    fn verify_refuses_a_truncated_readback() {
        assert!(DeviceProbeResults::verify(&[0_u8; 16]).is_err());
    }
}
