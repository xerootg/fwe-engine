//! Device profile and arithmetic probes run once at [`crate::HipBackend`] initialization.
//!
//! The probe unit ([`fwe_backend_gpu_kernels::DEVICE_PROBE_UNIT`]) executes the exactness-relevant
//! hardware behavior the `IeeeLane32` order is written against — unfused multiply-add,
//! single-rounded explicit `fma`, IEEE subnormal preservation, the signed 4-byte dot, and the
//! 32-lane wave — and every result is compared against the same expression computed on the host
//! in Rust's strict floating-point semantics. A device that answers any probe differently is
//! refused at initialization, never adapted to.

pub use fwe_backend_gpu_kernels::{
    DEVICE_PROBE_ENTRY_POINTS, DEVICE_PROBE_UNIT, DeviceProbeResults,
    verify_device_probe_readback as verify_probe_readback,
};

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_backend_gpu_kernels::{DEVICE_PROBE_INPUTS, REQUIRED_WARP_LANES};
    use fwe_core::backend::BackendError;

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
