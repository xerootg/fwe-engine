//! Cohesive execution backend traits and capability descriptors.

use core::fmt;

use crate::quant::{Iq4XsBlock, Q8KBlock, QuantError, vec_dot_iq4_xs_q8_k};
use crate::tensor::{ColumnBatch, DeviceKind, MatrixShape, RowRange, WeightFormat};

/// Static hardware capability profile used by the placement planner.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceCapabilities {
    device: DeviceKind,
    name: String,
    memory_bytes: u64,
    sustained_bandwidth_gbps: f64,
    on_chip_sram_bytes: usize,
    supported_formats: Vec<WeightFormat>,
}

impl DeviceCapabilities {
    /// Constructs a validated device capability descriptor.
    pub fn new(
        device: DeviceKind,
        name: impl Into<String>,
        memory_bytes: u64,
        sustained_bandwidth_gbps: f64,
        on_chip_sram_bytes: usize,
        supported_formats: Vec<WeightFormat>,
    ) -> Result<Self, BackendError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(BackendError::InvalidCapability("name must be non-empty"));
        }
        if memory_bytes == 0 {
            return Err(BackendError::InvalidCapability("memory_bytes must be > 0"));
        }
        if !sustained_bandwidth_gbps.is_finite() || sustained_bandwidth_gbps <= 0.0 {
            return Err(BackendError::InvalidCapability(
                "sustained_bandwidth_gbps must be finite and positive",
            ));
        }
        if supported_formats.is_empty() {
            return Err(BackendError::InvalidCapability(
                "supported_formats cannot be empty",
            ));
        }
        if supported_formats
            .iter()
            .any(|fmt| fmt.native_device() != device)
        {
            return Err(BackendError::InvalidCapability(
                "every supported format must match the device kind",
            ));
        }
        Ok(Self {
            device,
            name,
            memory_bytes,
            sustained_bandwidth_gbps,
            on_chip_sram_bytes,
            supported_formats,
        })
    }

    #[must_use]
    pub const fn device(&self) -> DeviceKind {
        self.device
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    #[must_use]
    pub const fn sustained_bandwidth_gbps(&self) -> f64 {
        self.sustained_bandwidth_gbps
    }

    #[must_use]
    pub const fn on_chip_sram_bytes(&self) -> usize {
        self.on_chip_sram_bytes
    }

    #[must_use]
    pub fn supported_formats(&self) -> &[WeightFormat] {
        &self.supported_formats
    }
}

/// Borrowed multi-column IQ4_XS x Q8_K row-slice matmul job.
#[derive(Debug)]
pub struct RowSliceJob<'a> {
    pub shape: MatrixShape,
    pub rows: RowRange,
    pub columns: ColumnBatch,
    /// Weight super-blocks covering `rows` (`rows.len() * shape.super_blocks_per_row()`).
    pub weight_blocks: &'a [Iq4XsBlock],
    /// Column-major Q8_K activations (`columns.get() * shape.super_blocks_per_row()`).
    pub activation_blocks: &'a [Q8KBlock],
}

impl RowSliceJob<'_> {
    /// Required output element count (`columns * rows.len()`).
    #[must_use]
    pub const fn output_len(&self) -> usize {
        self.columns.get() * self.rows.len()
    }

    /// Validates weight and activation slice lengths against the job geometry.
    pub fn validate(&self) -> Result<(), BackendError> {
        let sb_per_row = self.shape.super_blocks_per_row();
        let expected_weights = self.rows.len() * sb_per_row;
        if self.weight_blocks.len() != expected_weights {
            return Err(BackendError::WeightSliceLengthMismatch {
                expected: expected_weights,
                actual: self.weight_blocks.len(),
            });
        }
        let expected_acts = self.columns.get() * sb_per_row;
        if self.activation_blocks.len() != expected_acts {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: expected_acts,
                actual: self.activation_blocks.len(),
            });
        }
        Ok(())
    }

    /// Evaluates the authoritative decode-once K-column IQ4_XS x Q8_K reference into `output`.
    pub fn eval_reference(&self, output: &mut [f32]) -> Result<(), BackendError> {
        self.validate()?;
        let out_len = self.output_len();
        if output.len() != out_len {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: out_len,
                actual: output.len(),
            });
        }
        let sb_per_row = self.shape.super_blocks_per_row();
        let row_count = self.rows.len();
        let k = self.columns.get();
        for local_row in 0..row_count {
            let w_start = local_row * sb_per_row;
            let w_row = &self.weight_blocks[w_start..w_start + sb_per_row];
            for col in 0..k {
                let a_start = col * sb_per_row;
                let a_col = &self.activation_blocks[a_start..a_start + sb_per_row];
                output[col * row_count + local_row] = vec_dot_iq4_xs_q8_k(w_row, a_col)?;
            }
        }
        Ok(())
    }
}

/// Backend capable of executing row-sliced K-column quantized matrix multiplications.
///
/// Async-capable backends (FPGA ring, CUDA stream) overlap work between `submit_row_slice`
/// and `finish_row_slice` while host CPU threads compute the complementary row range.
pub trait RowSliceBackend {
    /// Opaque handle returned by `submit_row_slice` and consumed by `finish_row_slice`.
    type Pending;

    /// Returns static capabilities of this backend.
    fn capabilities(&self) -> &DeviceCapabilities;

    /// Submits a row-slice matmul job without allocating on the hot path.
    fn submit_row_slice(&mut self, job: &RowSliceJob<'_>) -> Result<Self::Pending, BackendError>;

    /// Completes a previously submitted job, writing `columns * rows.len()` outputs
    /// in column-major layout (`output[col * rows.len() + local_row]`).
    fn finish_row_slice(
        &mut self,
        pending: Self::Pending,
        output: &mut [f32],
    ) -> Result<(), BackendError>;
}

/// Backend initialization and execution errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendError {
    InvalidCapability(&'static str),
    WeightSliceLengthMismatch {
        expected: usize,
        actual: usize,
    },
    ActivationSliceLengthMismatch {
        expected: usize,
        actual: usize,
    },
    OutputSliceLengthMismatch {
        expected: usize,
        actual: usize,
    },
    /// A copy range `[offset, offset + len)` fell outside a staging buffer of `buffer_len` bytes.
    BufferBoundsExceeded {
        buffer_len: usize,
        offset: usize,
        len: usize,
    },
    HardwareUnavailable(&'static str),
    /// A backend's device-code compiler rejected a kernel unit. `log` is the compiler's own
    /// diagnostic text, kept whole so the failing line and message reach the operator.
    DeviceCodeCompile {
        unit: String,
        target: String,
        status: String,
        log: String,
    },
    /// The device-code compiler supports no virtual architecture at or below the requested one
    /// (numbers are `major * 10 + minor`, the form compilers list them in). `oldest_supported` is
    /// `None` when the compiler listed no architecture at all.
    UnsupportedComputeArch {
        requested: u32,
        oldest_supported: Option<u32>,
    },
    Quant(QuantError),
}

impl From<QuantError> for BackendError {
    fn from(value: QuantError) -> Self {
        Self::Quant(value)
    }
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCapability(msg) => write!(f, "invalid device capability: {msg}"),
            Self::WeightSliceLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "weight block slice length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::ActivationSliceLengthMismatch { expected, actual } => write!(
                f,
                "activation block slice length mismatch: expected {expected}, got {actual}"
            ),
            Self::OutputSliceLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "output slice length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::BufferBoundsExceeded {
                buffer_len,
                offset,
                len,
            } => write!(
                f,
                "buffer bounds exceeded: copy range [{offset}, {}) outside buffer length {buffer_len}",
                offset.saturating_add(*len),
            ),
            Self::HardwareUnavailable(msg) => write!(f, "hardware backend unavailable: {msg}"),
            Self::DeviceCodeCompile {
                unit,
                target,
                status,
                log,
            } => {
                write!(f, "compiling `{unit}` for {target} failed ({status})")?;
                if log.trim().is_empty() {
                    write!(f, " with an empty compiler log")
                } else {
                    write!(f, ":\n{}", log.trim_end())
                }
            }
            Self::UnsupportedComputeArch {
                requested,
                oldest_supported: Some(oldest),
            } => write!(
                f,
                "compute capability {requested} is older than the oldest architecture the \
                 device-code compiler supports ({oldest})"
            ),
            Self::UnsupportedComputeArch {
                requested,
                oldest_supported: None,
            } => write!(
                f,
                "the device-code compiler lists no supported architecture (requested {requested})"
            ),
            Self::Quant(err) => write!(f, "quantization error: {err}"),
        }
    }
}

impl std::error::Error for BackendError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn compile_error(log: &str) -> BackendError {
        BackendError::DeviceCodeCompile {
            unit: "k.cu".to_owned(),
            target: "compute_90".to_owned(),
            status: "NVRTC_ERROR_COMPILATION".to_owned(),
            log: log.to_owned(),
        }
    }

    #[test]
    fn device_code_compile_shows_the_compiler_log() {
        assert_eq!(
            compile_error("k.cu(3): error: x is undefined\n\n").to_string(),
            "compiling `k.cu` for compute_90 failed (NVRTC_ERROR_COMPILATION):\n\
             k.cu(3): error: x is undefined"
        );
    }

    #[test]
    fn device_code_compile_says_when_the_log_is_empty() {
        assert_eq!(
            compile_error(" \n").to_string(),
            "compiling `k.cu` for compute_90 failed (NVRTC_ERROR_COMPILATION) with an empty \
             compiler log"
        );
    }

    #[test]
    fn unsupported_arch_names_the_oldest_supported_one() {
        let older = BackendError::UnsupportedComputeArch {
            requested: 70,
            oldest_supported: Some(75),
        };
        assert!(older.to_string().contains("(75)"));
        let none = BackendError::UnsupportedComputeArch {
            requested: 90,
            oldest_supported: None,
        };
        assert!(none.to_string().contains("lists no supported architecture"));
    }
}
