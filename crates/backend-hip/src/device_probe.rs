//! Device profile and arithmetic probes run once at [`crate::HipBackend`] initialization.
//!
//! The probe unit ([`fwe_backend_gpu_kernels::DEVICE_PROBE_UNIT`]) executes the exactness-relevant
//! hardware behavior the `IeeeLane32` order is written against — unfused multiply-add,
//! single-rounded explicit `fma`, IEEE subnormal preservation, the signed 4-byte dot, and the
//! 32-lane wave — and every result is compared against the same expression computed on the host
//! in Rust's strict floating-point semantics. A device that answers any probe differently is
//! refused at initialization, never adapted to.

use fwe_backend_gpu_kernels::{DEVICE_PROBE_INPUTS, REQUIRED_WARP_LANES};

pub use fwe_backend_gpu_kernels::DEVICE_PROBE_UNIT;

pub use fwe_backend_gpu_kernels::DEVICE_PROBE_ENTRY_POINTS;
use fwe_core::backend::BackendError;

/// Verifies a 32-byte readback of the probe kernels' outputs against the same expressions
/// computed on the host, naming the failed probe with its expected and observed words in the
/// error.
pub fn verify_probe_readback(readback: &[u8]) -> Result<DeviceProbeResults, BackendError> {
    if readback.len() != 32 {
        return Err(BackendError::InvalidCapability(
            "HIP device probe readback must be exactly 32 bytes of little-endian words",
        ));
    }
    let words: [u32; 8] = readback
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| {
            BackendError::InvalidCapability(
                "HIP device probe readback must be exactly 32 bytes of little-endian words",
            )
        })?;
    let results = DeviceProbeResults {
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
        f32::from_bits(DEVICE_PROBE_INPUTS[0]),
        f32::from_bits(DEVICE_PROBE_INPUTS[1]),
        f32::from_bits(DEVICE_PROBE_INPUTS[2]),
    );
    let sub_in = f32::from_bits(DEVICE_PROBE_INPUTS[3]);
    let min_sub = f32::from_bits(DEVICE_PROBE_INPUTS[4]);
    // The guarded multiply-add must stay unfused, so its expectation is the same host-side
    // unfused expression as the raw one.
    let unfused = (a * b + c).to_bits();
    let dot = DEVICE_PROBE_INPUTS[5]
        .to_le_bytes()
        .into_iter()
        .zip(DEVICE_PROBE_INPUTS[6].to_le_bytes())
        .map(|(x, y)| i32::from(x as i8) * i32::from(y as i8))
        .sum::<i32>()
        + (DEVICE_PROBE_INPUTS[7] as i32);
    let probes = [
        (
            "raw multiply-add (contraction must be off)",
            results.raw_mad_unfused,
            unfused,
        ),
        (
            "guarded ieee multiply-add (must stay unfused)",
            results.guarded_mad,
            unfused,
        ),
        (
            "explicit fma (must be single-rounded)",
            results.explicit_fma,
            a.mul_add(b, c).to_bits(),
        ),
        (
            "subnormal times one half (IEEE, not FTZ)",
            results.subnormal_half,
            (sub_in * 0.5).to_bits(),
        ),
        (
            "minimum subnormal times one (IEEE, not FTZ)",
            results.subnormal_min,
            (min_sub * 1.0).to_bits(),
        ),
        (
            "minimum subnormal addition (IEEE, not FTZ)",
            results.subnormal_sum,
            (min_sub + min_sub).to_bits(),
        ),
        (
            "signed 4-byte dot edge case (sudot4)",
            results.sudot4_edge,
            dot as u32,
        ),
        ("wave lane count", results.wave_lanes, REQUIRED_WARP_LANES),
    ];
    for (probe, got, expected) in probes {
        if got != expected {
            return Err(BackendError::ProbeMismatch {
                probe,
                expected,
                got,
            });
        }
    }
    Ok(results)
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
    /// Active lanes the ballot machinery reports under the fixed 32-thread launch; the wave
    /// width itself is refused upstream at target construction.
    pub wave_lanes: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The readback an in-contract device produces, computed from the same host-side expressions
    /// [`verify_probe_readback`] checks against.
    fn expected_readback() -> [u8; 32] {
        let (a, b, c) = (
            f32::from_bits(DEVICE_PROBE_INPUTS[0]),
            f32::from_bits(DEVICE_PROBE_INPUTS[1]),
            f32::from_bits(DEVICE_PROBE_INPUTS[2]),
        );
        let sub_in = f32::from_bits(DEVICE_PROBE_INPUTS[3]);
        let min_sub = f32::from_bits(DEVICE_PROBE_INPUTS[4]);
        let dot = DEVICE_PROBE_INPUTS[5]
            .to_le_bytes()
            .into_iter()
            .zip(DEVICE_PROBE_INPUTS[6].to_le_bytes())
            .map(|(x, y)| i32::from(x as i8) * i32::from(y as i8))
            .sum::<i32>()
            + (DEVICE_PROBE_INPUTS[7] as i32);
        let words = [
            (a * b + c).to_bits(),
            (a * b + c).to_bits(),
            a.mul_add(b, c).to_bits(),
            (sub_in * 0.5).to_bits(),
            (min_sub * 1.0).to_bits(),
            (min_sub + min_sub).to_bits(),
            dot as u32,
            REQUIRED_WARP_LANES,
        ];
        let mut readback = [0_u8; 32];
        for (dst, word) in readback.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *dst = word.to_le_bytes();
        }
        readback
    }

    #[test]
    fn host_expectations_match_the_measured_window_values() -> Result<(), BackendError> {
        let results = verify_probe_readback(&expected_readback())?;
        // These are the contract words for the `IeeeLane32` order: unfused `0x00000000`, fused
        // `0x28800000` (the `2^-46` tail preserved), subnormals intact, `sudot4` edge 28273.
        assert_eq!(results.raw_mad_unfused, 0x0000_0000);
        assert_eq!(results.guarded_mad, 0x0000_0000);
        assert_eq!(results.explicit_fma, 0x2880_0000);
        assert_eq!(results.subnormal_half, 0x0040_0000);
        assert_eq!(results.subnormal_min, 0x0000_0001);
        assert_eq!(results.subnormal_sum, 0x0000_0002);
        assert_eq!(results.sudot4_edge, 28273);
        assert_eq!(results.wave_lanes, REQUIRED_WARP_LANES);
        Ok(())
    }

    #[test]
    fn verify_refuses_a_contracted_raw_mad() -> Result<(), Box<dyn std::error::Error>> {
        let mut readback = expected_readback();
        readback[0..4].copy_from_slice(&0x2880_0000_u32.to_le_bytes());
        let Some(err) = verify_probe_readback(&readback).err() else {
            return Err("contracted raw mad was unexpectedly accepted".into());
        };
        assert!(err.to_string().contains("raw multiply-add"), "{err}");
        Ok(())
    }

    #[test]
    fn verify_refuses_a_wave64_lane_count() -> Result<(), Box<dyn std::error::Error>> {
        let mut readback = expected_readback();
        readback[28..32].copy_from_slice(&64_u32.to_le_bytes());
        let Some(err) = verify_probe_readback(&readback).err() else {
            return Err("wave64 lane count was unexpectedly accepted".into());
        };
        assert!(err.to_string().contains("wave lane count"), "{err}");
        Ok(())
    }

    #[test]
    fn verify_refuses_a_truncated_or_overlong_readback() {
        assert!(verify_probe_readback(&[0_u8; 16]).is_err());
        assert!(verify_probe_readback(&[0_u8; 36]).is_err());
    }
}
