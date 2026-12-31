//! Named floating-point reduction orders and cross-order comparison refusal.
//!
//! Every execution backend declares a single compile-time [`ReferenceOrder`] constant naming the
//! exact `f32` rounding, subnormal policy, special-function definition, and lane reduction tree it
//! reproduces bit-for-bit. Canonical order identifiers appear in digest headers, regression gold
//! tables, checkpoints, and server metadata; comparing outputs produced under two distinct order
//! identifiers is refused via [`ReferenceOrder::require_same_order`].

use core::fmt;

/// Pinned upstream fork commit fixing the `GgmlCpuNeon` and `CudaMmvq` reference specifications.
pub const PINNED_GGML_FORK_REV: &str = "028082ef8";

/// Specification revision tag of [`ReferenceOrder::IeeeLane32`] (`crates/core/src/ieee_lane32.rs`).
pub const IEEE_LANE32_SPEC_REV: &str = "v1";

/// Specification revision tag of [`ReferenceOrder::IeeeInt8Tile`]
/// (`crates/core/src/ieee_int8_tile.rs`).
pub const IEEE_INT8_TILE_SPEC_REV: &str = "v1";

/// Canonical wire identifier for [`ReferenceOrder::GgmlCpuNeon`].
pub const GGML_CPU_NEON_ORDER_ID: &str = "ggml-cpu-neon@028082ef8";

/// Canonical wire identifier for [`ReferenceOrder::CudaMmvq`] dense four-warp GEMV.
pub const CUDA_MMVQ_FOURWARP_ORDER_ID: &str = "cuda-mmvq-fourwarp-fastmath@028082ef8";

/// Canonical wire identifier for [`ReferenceOrder::CudaMmvq`] batch-invariant one-warp MoE GEMV.
pub const CUDA_MMVQ_ONEWARPMOE_ORDER_ID: &str = "cuda-mmvq-onewarpmoe-fastmath@028082ef8";

/// Canonical wire identifier for [`ReferenceOrder::CudaMmvq`] tiled MMQ prefill GEMM.
pub const CUDA_MMVQ_MMQ_ORDER_ID: &str = "cuda-mmvq-mmq-fastmath@028082ef8";

/// Canonical wire identifier for [`ReferenceOrder::IeeeLane32`].
pub const IEEE_LANE32_ORDER_ID: &str = "ieee-lane32@v1";

/// Canonical wire identifier for [`ReferenceOrder::IeeeInt8Tile`].
pub const IEEE_INT8_TILE_ORDER_ID: &str = "ieee-int8-tile@v1";

/// Canonical wire identifier for [`ReferenceOrder::IeeeLane32Int8Tile`].
pub const IEEE_LANE32_INT8_TILE_ORDER_ID: &str = "ieee-lane32+int8-tile@v1";

/// Row-reduction warp geometry within the CUDA `mmvq` / `mmq` kernel family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowOrder {
    /// Four 32-lane warps per output row reduced warp `0..4` then 32-lane xor butterfly.
    FourWarp,
    /// One 32-lane warp per routed token-expert pair for batch-invariant MoE GEMV.
    OneWarpMoe,
    /// Tiled matrix-multiply quantized (`mmq`) prefill accumulation order.
    Mmq,
}

/// Floating-point rounding and special-function profile for CUDA `mmvq` / `mmq` kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CudaFloatProfile {
    /// NVIDIA `-use_fast_math` profile: FTZ subnormal flushing, hardware `MUFU` special-function
    /// tables, and canonical `0x7fffffff` NaN payload.
    CudaFastMath,
}

/// Authoritative floating-point reduction order declared as a compile-time constant per backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReferenceOrder {
    /// ggml's `aarch64` NEON CPU `vec_dot` and `-std=gnu11` contraction order
    /// ([`crate::ggml_dot`], [`crate::ggml_ops`], [`crate::glm5`]).
    GgmlCpuNeon,
    /// NVIDIA CUDA `mmvq` / `mmq` fast-math order with FTZ and `MUFU` special functions.
    CudaMmvq {
        rows: RowOrder,
        float: CudaFloatProfile,
    },
    /// Vendor-neutral IEEE-754 binary32 round-to-nearest-even order ([`crate::ieee_lane32`]):
    /// subnormals preserved, contraction disabled with every fused site written as `fma`,
    /// source-defined `exp` polynomial and Newton reciprocal sequence (no division or hardware
    /// special functions in device kernels), and an explicit 32-lane xor butterfly tree.
    IeeeLane32,
    /// Vendor-neutral IEEE-754 binary32 integer matrix-core prefill order
    /// ([`crate::ieee_int8_tile`]): `Q8_1` activations multiplied against losslessly unpacked `i8`
    /// quantized weights via exact `INT8 x INT8 -> INT32` matrix cores (`16x16x32` / `16x16x16`)
    /// with fixed sequential left-to-right outer `f32` `fma` accumulation and subnormals
    /// preserved.
    IeeeInt8Tile,
    /// Composite vendor-neutral IEEE-754 GPU serving order pairing [`Self::IeeeLane32`] decode
    /// and narrow prefill (`n_cols <= 8`) with [`Self::IeeeInt8Tile`] wide prefill (`n_cols > 8`).
    IeeeLane32Int8Tile,
}

impl ReferenceOrder {
    /// Complete list of defined reference orders.
    pub const ALL: [Self; 7] = [
        Self::GgmlCpuNeon,
        Self::CudaMmvq {
            rows: RowOrder::FourWarp,
            float: CudaFloatProfile::CudaFastMath,
        },
        Self::CudaMmvq {
            rows: RowOrder::OneWarpMoe,
            float: CudaFloatProfile::CudaFastMath,
        },
        Self::CudaMmvq {
            rows: RowOrder::Mmq,
            float: CudaFloatProfile::CudaFastMath,
        },
        Self::IeeeLane32,
        Self::IeeeInt8Tile,
        Self::IeeeLane32Int8Tile,
    ];

    /// Canonical wire and gold-header identifier (`<family>@<revision>`).
    #[must_use]
    pub const fn order_id(self) -> &'static str {
        match self {
            Self::GgmlCpuNeon => GGML_CPU_NEON_ORDER_ID,
            Self::CudaMmvq {
                rows: RowOrder::FourWarp,
                float: CudaFloatProfile::CudaFastMath,
            } => CUDA_MMVQ_FOURWARP_ORDER_ID,
            Self::CudaMmvq {
                rows: RowOrder::OneWarpMoe,
                float: CudaFloatProfile::CudaFastMath,
            } => CUDA_MMVQ_ONEWARPMOE_ORDER_ID,
            Self::CudaMmvq {
                rows: RowOrder::Mmq,
                float: CudaFloatProfile::CudaFastMath,
            } => CUDA_MMVQ_MMQ_ORDER_ID,
            Self::IeeeLane32 => IEEE_LANE32_ORDER_ID,
            Self::IeeeInt8Tile => IEEE_INT8_TILE_ORDER_ID,
            Self::IeeeLane32Int8Tile => IEEE_LANE32_INT8_TILE_ORDER_ID,
        }
    }

    /// Parses a canonical order identifier string into its validated [`ReferenceOrder`].
    pub fn parse_id(id: &str) -> Result<Self, OrderMismatchError> {
        for candidate in Self::ALL {
            if candidate.order_id() == id {
                return Ok(candidate);
            }
        }
        Err(OrderMismatchError::UnknownOrderId(id.to_owned()))
    }

    /// Enforces that `recorded_order_id` matches `self`, refusing cross-order digest or checkpoint
    /// comparisons rather than reporting a numeric bit difference.
    pub fn require_same_order(self, recorded_order_id: &str) -> Result<(), OrderMismatchError> {
        let parsed = Self::parse_id(recorded_order_id)?;
        if parsed == self {
            Ok(())
        } else {
            Err(OrderMismatchError::CrossOrderComparisonRefused {
                expected: self.order_id(),
                actual: parsed.order_id().to_owned(),
            })
        }
    }
}

impl fmt::Display for ReferenceOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.order_id())
    }
}

/// Refusal returned when parsing an unknown order identifier or comparing digests across two
/// distinct [`ReferenceOrder`]s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OrderMismatchError {
    /// An unrecognized or unversioned order identifier was presented.
    UnknownOrderId(String),
    /// A gold file, checkpoint, or digest tagged with `actual` was compared against `expected`.
    CrossOrderComparisonRefused {
        expected: &'static str,
        actual: String,
    },
}

impl fmt::Display for OrderMismatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownOrderId(id) => write!(f, "unknown reference order id `{id}`"),
            Self::CrossOrderComparisonRefused { expected, actual } => write!(
                f,
                "cross-order comparison refused: expected `{expected}`, got `{actual}`"
            ),
        }
    }
}

impl core::error::Error for OrderMismatchError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_order_ids_roundtrip_and_refuse_cross_order_comparisons() {
        for order in ReferenceOrder::ALL {
            let id = order.order_id();
            assert_eq!(ReferenceOrder::parse_id(id), Ok(order));
            assert_eq!(order.to_string(), id);
            assert_eq!(order.require_same_order(id), Ok(()));
        }

        assert_eq!(
            ReferenceOrder::parse_id("ieee-lane32@v0"),
            Err(OrderMismatchError::UnknownOrderId(
                "ieee-lane32@v0".to_owned()
            ))
        );
        assert_eq!(
            ReferenceOrder::parse_id(" ieee-lane32@v1 "),
            Err(OrderMismatchError::UnknownOrderId(
                " ieee-lane32@v1 ".to_owned()
            ))
        );
        assert!(GGML_CPU_NEON_ORDER_ID.ends_with(&format!("@{PINNED_GGML_FORK_REV}")));
        assert!(CUDA_MMVQ_FOURWARP_ORDER_ID.ends_with(&format!("@{PINNED_GGML_FORK_REV}")));
        assert!(CUDA_MMVQ_ONEWARPMOE_ORDER_ID.ends_with(&format!("@{PINNED_GGML_FORK_REV}")));
        assert!(CUDA_MMVQ_MMQ_ORDER_ID.ends_with(&format!("@{PINNED_GGML_FORK_REV}")));
        assert_eq!(
            IEEE_LANE32_ORDER_ID,
            format!("ieee-lane32@{IEEE_LANE32_SPEC_REV}")
        );
        assert_eq!(
            IEEE_INT8_TILE_ORDER_ID,
            format!("ieee-int8-tile@{IEEE_INT8_TILE_SPEC_REV}")
        );
        assert_eq!(
            IEEE_LANE32_INT8_TILE_ORDER_ID,
            format!("ieee-lane32+int8-tile@{IEEE_LANE32_SPEC_REV}")
        );
        assert_eq!(
            ReferenceOrder::IeeeLane32Int8Tile.require_same_order(IEEE_LANE32_ORDER_ID),
            Err(OrderMismatchError::CrossOrderComparisonRefused {
                expected: IEEE_LANE32_INT8_TILE_ORDER_ID,
                actual: IEEE_LANE32_ORDER_ID.to_owned(),
            })
        );
        assert_eq!(
            ReferenceOrder::IeeeInt8Tile.require_same_order(IEEE_LANE32_ORDER_ID),
            Err(OrderMismatchError::CrossOrderComparisonRefused {
                expected: IEEE_INT8_TILE_ORDER_ID,
                actual: IEEE_LANE32_ORDER_ID.to_owned(),
            })
        );
        assert_eq!(
            ReferenceOrder::IeeeLane32.require_same_order(GGML_CPU_NEON_ORDER_ID),
            Err(OrderMismatchError::CrossOrderComparisonRefused {
                expected: IEEE_LANE32_ORDER_ID,
                actual: GGML_CPU_NEON_ORDER_ID.to_owned(),
            })
        );
        assert_eq!(
            ReferenceOrder::IeeeLane32.require_same_order(CUDA_MMVQ_FOURWARP_ORDER_ID),
            Err(OrderMismatchError::CrossOrderComparisonRefused {
                expected: IEEE_LANE32_ORDER_ID,
                actual: CUDA_MMVQ_FOURWARP_ORDER_ID.to_owned(),
            })
        );
    }
}
