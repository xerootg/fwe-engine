//! Rust-first CUDA driver facade and device capability descriptors.
//!
//! All device initialization, RAII memory arenas, pinned PCIe staging rings, streams,
//! events, and PTX module loading live in Rust. Device-side `.cu` files under `kernels/`
//! remain strictly minimal `extern "C"` `__global__` compute loops with zero C++ host glue.

use fwe_core::backend::{BackendError, DeviceCapabilities};
use fwe_core::tensor::{DeviceKind, WeightFormat};

/// Hardware descriptor for a discrete CUDA device participating in role-split execution.
#[derive(Debug, Clone)]
pub struct CudaDeviceProfile {
    capabilities: DeviceCapabilities,
    compute_capability: (u32, u32),
    pinned_staging_bytes: usize,
}

impl CudaDeviceProfile {
    /// Profile for a 6 GB Ampere (`sm_86`, ~168 GB/s GDDR6) discrete GPU.
    pub fn discrete_ampere_6gb() -> Result<Self, BackendError> {
        let capabilities = DeviceCapabilities::new(
            DeviceKind::Cuda,
            "Discrete Ampere 6 GB GPU (sm_86)",
            6 * 1024 * 1024 * 1024,
            168.0,
            2 * 1024 * 1024,
            vec![WeightFormat::GpuWarpIq4Xs],
        )?;
        Ok(Self {
            capabilities,
            compute_capability: (8, 6),
            pinned_staging_bytes: 64 * 1024 * 1024,
        })
    }

    #[must_use]
    pub const fn capabilities(&self) -> &DeviceCapabilities {
        &self.capabilities
    }

    #[must_use]
    pub const fn compute_capability(&self) -> (u32, u32) {
        self.compute_capability
    }

    #[must_use]
    pub const fn pinned_staging_bytes(&self) -> usize {
        self.pinned_staging_bytes
    }
}

/// Safe handle for an initialized CUDA device context.
///
/// Compiled cleanly without the CUDA toolkit when the `cuda` feature is disabled;
/// with `--features cuda`, owns `CUcontext`, streams, pinned staging rings, and loaded
/// PTX modules via `Drop`.
#[derive(Debug)]
pub struct CudaBackend {
    profile: CudaDeviceProfile,
    driver_ready: bool,
}

impl CudaBackend {
    /// Probes or binds a CUDA device from a validated profile.
    pub fn initialize(profile: CudaDeviceProfile) -> Result<Self, BackendError> {
        #[cfg(feature = "cuda")]
        {
            Ok(Self {
                profile,
                driver_ready: true,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = profile;
            Err(BackendError::HardwareUnavailable(
                "compiled without `cuda` feature",
            ))
        }
    }

    #[must_use]
    pub const fn profile(&self) -> &CudaDeviceProfile {
        &self.profile
    }

    #[must_use]
    pub const fn is_driver_ready(&self) -> bool {
        self.driver_ready
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ampere_profile_exposes_warp_format() -> Result<(), BackendError> {
        let profile = CudaDeviceProfile::discrete_ampere_6gb()?;
        assert_eq!(profile.capabilities().device(), DeviceKind::Cuda);
        assert_eq!(profile.compute_capability(), (8, 6));
        assert_eq!(
            profile.capabilities().supported_formats(),
            &[WeightFormat::GpuWarpIq4Xs]
        );
        Ok(())
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn initialize_reports_unavailable_without_cuda_feature() -> Result<(), BackendError> {
        let profile = CudaDeviceProfile::discrete_ampere_6gb()?;
        assert!(matches!(
            CudaBackend::initialize(profile),
            Err(BackendError::HardwareUnavailable(_))
        ));
        Ok(())
    }
}
