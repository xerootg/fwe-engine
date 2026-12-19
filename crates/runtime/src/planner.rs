//! Static placement planner for heterogeneous CPU + GPU + FPGA execution.

use core::fmt;

use fwe_core::backend::DeviceCapabilities;
use fwe_core::config::{LayerIndex, LayerKind, ModelConfig};
use fwe_core::tensor::{DeviceKind, RowRange, TensorError, WeightFormat};

/// High-level placement policy across host CPU, discrete GPU, and FPGA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlacementPolicy {
    /// Keeps full attention, KV cache, linear-attention state, and `lm_head` on GPU,
    /// while splitting every feed-forward matrix across CPU + FPGA proportional to bandwidth.
    RoleSplit,
    /// Assigns whole early layers to CPU + FPGA and late layers to GPU.
    LayerSplit { gpu_tail_layers: usize },
}

/// Hardware inventory available on the target host.
#[derive(Debug, Clone)]
pub struct DeviceInventory {
    cpu: DeviceCapabilities,
    gpu: Option<DeviceCapabilities>,
    fpga: Option<DeviceCapabilities>,
}

impl DeviceInventory {
    pub fn new(
        cpu: DeviceCapabilities,
        gpu: Option<DeviceCapabilities>,
        fpga: Option<DeviceCapabilities>,
    ) -> Result<Self, PlanError> {
        if cpu.device() != DeviceKind::Cpu {
            return Err(PlanError::WrongDeviceKind {
                expected: DeviceKind::Cpu,
                actual: cpu.device(),
            });
        }
        if let Some(ref g) = gpu
            && !g.device().is_gpu()
        {
            return Err(PlanError::ExpectedGpuDevice { actual: g.device() });
        }
        if let Some(ref f) = fpga
            && f.device() != DeviceKind::Fpga
        {
            return Err(PlanError::WrongDeviceKind {
                expected: DeviceKind::Fpga,
                actual: f.device(),
            });
        }
        Ok(Self { cpu, gpu, fpga })
    }

    #[must_use]
    pub const fn cpu(&self) -> &DeviceCapabilities {
        &self.cpu
    }

    #[must_use]
    pub const fn gpu(&self) -> Option<&DeviceCapabilities> {
        self.gpu.as_ref()
    }

    #[must_use]
    pub const fn fpga(&self) -> Option<&DeviceCapabilities> {
        self.fpga.as_ref()
    }
}

/// Row-split plan for one FFN matrix across CPU and (optionally) FPGA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FfnSplitPlan {
    pub cpu_rows: RowRange,
    pub fpga_rows: Option<RowRange>,
    pub fpga_format: Option<WeightFormat>,
}

/// Placement assignment for one transformer layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerPlacement {
    pub index: LayerIndex,
    pub kind: LayerKind,
    pub token_mixer_device: DeviceKind,
    pub ffn_device: DeviceKind,
    pub ffn_gate_up_split: Option<FfnSplitPlan>,
    pub ffn_down_split: Option<FfnSplitPlan>,
}

/// Immutable startup execution plan produced by `PlacementPlanner`.
#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionPlan {
    policy: PlacementPolicy,
    output_head_device: DeviceKind,
    fpga_weight_bytes: u64,
    fpga_row_share: f64,
    layers: Vec<LayerPlacement>,
}

impl ExecutionPlan {
    #[must_use]
    pub const fn policy(&self) -> PlacementPolicy {
        self.policy
    }

    #[must_use]
    pub const fn output_head_device(&self) -> DeviceKind {
        self.output_head_device
    }

    #[must_use]
    pub const fn fpga_weight_bytes(&self) -> u64 {
        self.fpga_weight_bytes
    }

    #[must_use]
    pub const fn fpga_row_share(&self) -> f64 {
        self.fpga_row_share
    }

    #[must_use]
    pub fn layers(&self) -> &[LayerPlacement] {
        &self.layers
    }
}

/// Computes static, bandwidth-proportioned execution plans from model geometry and hardware inventory.
#[derive(Debug, Clone, Copy)]
pub struct PlacementPlanner;

impl PlacementPlanner {
    /// Builds a validated `ExecutionPlan` for `model` on `inventory`.
    pub fn plan(
        model: &ModelConfig,
        inventory: &DeviceInventory,
        policy: PlacementPolicy,
    ) -> Result<ExecutionPlan, PlanError> {
        if !inventory.cpu().supports_format(WeightFormat::CpuTiledIq4Xs) {
            return Err(PlanError::UnsupportedWeightFormat {
                device: DeviceKind::Cpu,
                format: WeightFormat::CpuTiledIq4Xs,
            });
        }
        if let Some(gpu) = inventory.gpu()
            && !gpu.supports_format(WeightFormat::GpuWarpIq4Xs)
        {
            return Err(PlanError::UnsupportedWeightFormat {
                device: gpu.device(),
                format: WeightFormat::GpuWarpIq4Xs,
            });
        }

        let gpu_device = inventory.gpu().map(DeviceCapabilities::device);
        let output_head_device = gpu_device.unwrap_or(DeviceKind::Cpu);

        let (fpga_format, fpga_bw_share, fpga_budget_bytes) = match inventory.fpga() {
            Some(fpga) => {
                let fmt = if fpga.supports_format(WeightFormat::FpgaCptcTrellis) {
                    WeightFormat::FpgaCptcTrellis
                } else if fpga.supports_format(WeightFormat::FpgaBurstIq4Xs) {
                    WeightFormat::FpgaBurstIq4Xs
                } else {
                    return Err(PlanError::UnsupportedWeightFormat {
                        device: DeviceKind::Fpga,
                        format: WeightFormat::FpgaBurstIq4Xs,
                    });
                };
                // Dense 2-bit trellis roughly doubles effective weight bandwidth per GB/s of DDR4.
                let effective_fpga_bw = match fmt {
                    WeightFormat::FpgaCptcTrellis => fpga.sustained_bandwidth_gbps() * 2.0,
                    _ => fpga.sustained_bandwidth_gbps(),
                };
                let cpu_bw = inventory.cpu().sustained_bandwidth_gbps();
                let share = (effective_fpga_bw / (cpu_bw + effective_fpga_bw)).clamp(0.0, 0.85);
                // Keep 128 MiB DDR4 headroom for staging/rings.
                let budget = fpga.memory_bytes().saturating_sub(128 * 1024 * 1024);
                (Some(fmt), share, budget)
            }
            None => (None, 0.0, 0),
        };

        let mut layers = Vec::with_capacity(model.num_layers());
        let mut fpga_used_bytes: u64 = 0;

        let hidden = model.hidden_size();
        let intermediate = model.intermediate_size();

        for raw_idx in 0..model.num_layers() {
            let index = model
                .layer_index(raw_idx)
                .map_err(|_| PlanError::Internal)?;
            let kind = model.layer_kind(index).ok_or(PlanError::Internal)?;

            let (token_mixer_device, ffn_device) = match policy {
                PlacementPolicy::RoleSplit => {
                    let mixer = gpu_device.unwrap_or(DeviceKind::Cpu);
                    (mixer, DeviceKind::Cpu)
                }
                PlacementPolicy::LayerSplit { gpu_tail_layers } => {
                    let cutoff = model.num_layers().saturating_sub(gpu_tail_layers);
                    if let Some(gpu_dev) = gpu_device
                        && raw_idx >= cutoff
                    {
                        (gpu_dev, gpu_dev)
                    } else {
                        (DeviceKind::Cpu, DeviceKind::Cpu)
                    }
                }
            };

            let (ffn_gate_up_split, ffn_down_split) = if ffn_device == DeviceKind::Cpu {
                let gate_up = split_matrix_rows(
                    intermediate,
                    hidden,
                    fpga_format,
                    fpga_bw_share,
                    fpga_budget_bytes,
                    &mut fpga_used_bytes,
                    2, // gate + up share identical geometry
                )?;
                let down = split_matrix_rows(
                    hidden,
                    intermediate,
                    fpga_format,
                    fpga_bw_share,
                    fpga_budget_bytes,
                    &mut fpga_used_bytes,
                    1,
                )?;
                (Some(gate_up), Some(down))
            } else {
                (None, None)
            };

            layers.push(LayerPlacement {
                index,
                kind,
                token_mixer_device,
                ffn_device,
                ffn_gate_up_split,
                ffn_down_split,
            });
        }

        Ok(ExecutionPlan {
            policy,
            output_head_device,
            fpga_weight_bytes: fpga_used_bytes,
            fpga_row_share: fpga_bw_share,
            layers,
        })
    }
}

fn split_matrix_rows(
    total_rows: usize,
    cols: usize,
    fpga_format: Option<WeightFormat>,
    share: f64,
    fpga_budget_bytes: u64,
    fpga_used_bytes: &mut u64,
    matrix_count: u64,
) -> Result<FfnSplitPlan, PlanError> {
    if let Some(fmt) = fpga_format
        && share > 0.0
    {
        // Round FPGA row count to multiples of 64 for aligned burst/tile boundaries.
        let desired = ((total_rows as f64) * share).floor() as usize;
        let fpga_row_count = (desired / 64) * 64;
        if fpga_row_count > 0 && fpga_row_count < total_rows {
            let row_bytes = fmt.row_bytes(cols)? as u64;
            let needed = (fpga_row_count as u64)
                .saturating_mul(row_bytes)
                .saturating_mul(matrix_count);
            if fpga_used_bytes.saturating_add(needed) <= fpga_budget_bytes {
                *fpga_used_bytes = fpga_used_bytes.saturating_add(needed);
                return Ok(FfnSplitPlan {
                    fpga_rows: Some(RowRange::new(0, fpga_row_count, total_rows)?),
                    cpu_rows: RowRange::new(fpga_row_count, total_rows, total_rows)?,
                    fpga_format: Some(fmt),
                });
            }
        }
    }

    Ok(FfnSplitPlan {
        fpga_rows: None,
        cpu_rows: RowRange::new(0, total_rows, total_rows)?,
        fpga_format: None,
    })
}

/// Errors produced by placement planning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanError {
    WrongDeviceKind {
        expected: DeviceKind,
        actual: DeviceKind,
    },
    ExpectedGpuDevice {
        actual: DeviceKind,
    },
    UnsupportedWeightFormat {
        device: DeviceKind,
        format: WeightFormat,
    },
    Tensor(TensorError),
    Internal,
}

impl From<TensorError> for PlanError {
    fn from(value: TensorError) -> Self {
        Self::Tensor(value)
    }
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongDeviceKind { expected, actual } => {
                write!(f, "device slot expects {expected:?}, got {actual:?}")
            }
            Self::ExpectedGpuDevice { actual } => {
                write!(f, "GPU device slot expects Cuda or Hip, got {actual:?}")
            }
            Self::UnsupportedWeightFormat { device, format } => {
                write!(
                    f,
                    "device {device:?} does not advertise required packed format {format:?}"
                )
            }
            Self::Tensor(err) => write!(f, "tensor geometry error: {err}"),
            Self::Internal => write!(f, "internal planner invariant violation"),
        }
    }
}

impl std::error::Error for PlanError {}

#[cfg(test)]
mod tests {
    use fwe_core::ggml_quant::QuantType;

    use super::*;

    #[test]
    fn role_split_places_attention_on_gpu_and_splits_ffn_across_cpu_fpga()
    -> Result<(), Box<dyn std::error::Error>> {
        let model = ModelConfig::qwen3_8_27b()?;
        let cpu = DeviceCapabilities::new(
            DeviceKind::Cpu,
            "Host DDR5 CPU",
            fwe_core::backend::MemoryTopology::UnifiedFlat,
            32 * 1024 * 1024 * 1024,
            70.0,
            25 * 1024 * 1024,
            vec![WeightFormat::CpuTiledIq4Xs],
            QuantType::ALL.to_vec(),
        )?;
        let gpu = DeviceCapabilities::new(
            DeviceKind::Cuda,
            "Discrete 6 GB GPU",
            fwe_core::backend::MemoryTopology::Discrete,
            6 * 1024 * 1024 * 1024,
            168.0,
            2 * 1024 * 1024,
            vec![WeightFormat::GpuWarpIq4Xs],
            vec![QuantType::Q4K, QuantType::Iq4Xs],
        )?;
        let fpga = DeviceCapabilities::new(
            DeviceKind::Fpga,
            "Kintex UltraScale+ KU5P",
            fwe_core::backend::MemoryTopology::Discrete,
            2 * 1024 * 1024 * 1024,
            7.66,
            2_304 * 1024,
            vec![WeightFormat::FpgaBurstIq4Xs],
            vec![QuantType::Iq4Xs],
        )?;
        let inv = DeviceInventory::new(cpu, Some(gpu), Some(fpga))?;
        let plan = PlacementPlanner::plan(&model, &inv, PlacementPolicy::RoleSplit)?;

        assert_eq!(plan.output_head_device(), DeviceKind::Cuda);
        assert_eq!(plan.layers().len(), 64);
        assert!(plan.fpga_weight_bytes() > 0);
        assert!(plan.fpga_weight_bytes() <= 2 * 1024 * 1024 * 1024);
        for layer in plan.layers() {
            assert_eq!(layer.token_mixer_device, DeviceKind::Cuda);
            assert_eq!(layer.ffn_device, DeviceKind::Cpu);
            let split = layer
                .ffn_gate_up_split
                .ok_or("expected split on CPU FFN layer")?;
            let fpga_rows = split
                .fpga_rows
                .ok_or("expected FPGA slice in KU5P budget")?;
            assert_eq!(fpga_rows.start(), 0);
            assert_eq!(split.cpu_rows.start(), fpga_rows.end());
            assert_eq!(split.cpu_rows.end(), model.intermediate_size());
        }

        let cpu_ok = DeviceCapabilities::new(
            DeviceKind::Cpu,
            "Host DDR5 CPU",
            fwe_core::backend::MemoryTopology::UnifiedFlat,
            32 * 1024 * 1024 * 1024,
            70.0,
            25 * 1024 * 1024,
            vec![WeightFormat::CpuTiledIq4Xs],
            QuantType::ALL.to_vec(),
        )?;
        let gguf_only_fpga = DeviceCapabilities::new(
            DeviceKind::Fpga,
            "GGUF-only FPGA",
            fwe_core::backend::MemoryTopology::Discrete,
            2 * 1024 * 1024 * 1024,
            7.66,
            2_304 * 1024,
            Vec::new(),
            vec![QuantType::Iq4Xs],
        )?;
        let inv_bad_fpga = DeviceInventory::new(cpu_ok.clone(), None, Some(gguf_only_fpga))?;
        assert_eq!(
            PlacementPlanner::plan(&model, &inv_bad_fpga, PlacementPolicy::RoleSplit),
            Err(PlanError::UnsupportedWeightFormat {
                device: DeviceKind::Fpga,
                format: WeightFormat::FpgaBurstIq4Xs,
            })
        );
        let gguf_only_gpu = DeviceCapabilities::new(
            DeviceKind::Cuda,
            "GGUF-only GPU",
            fwe_core::backend::MemoryTopology::Discrete,
            6 * 1024 * 1024 * 1024,
            168.0,
            2 * 1024 * 1024,
            Vec::new(),
            vec![QuantType::Q4K],
        )?;
        let inv_bad_gpu = DeviceInventory::new(cpu_ok.clone(), Some(gguf_only_gpu), None)?;
        assert_eq!(
            PlacementPlanner::plan(&model, &inv_bad_gpu, PlacementPolicy::RoleSplit),
            Err(PlanError::UnsupportedWeightFormat {
                device: DeviceKind::Cuda,
                format: WeightFormat::GpuWarpIq4Xs,
            })
        );
        let hip_gpu = DeviceCapabilities::new(
            DeviceKind::Hip,
            "40-CU RDNA 3.5 APU (gfx1151)",
            fwe_core::backend::MemoryTopology::UnifiedWithCarveOut,
            192 * 1024 * 1024 * 1024,
            256.0,
            32 * 1024 * 1024,
            vec![WeightFormat::GpuWarpIq4Xs],
            vec![QuantType::Q4K, QuantType::Iq4Xs],
        )?;
        let inv_hip = DeviceInventory::new(cpu_ok, Some(hip_gpu), None)?;
        let hip_plan = PlacementPlanner::plan(&model, &inv_hip, PlacementPolicy::RoleSplit)?;
        assert_eq!(hip_plan.output_head_device(), DeviceKind::Hip);
        for layer in hip_plan.layers() {
            assert_eq!(layer.token_mixer_device, DeviceKind::Hip);
            assert_eq!(layer.ffn_device, DeviceKind::Cpu);
        }
        Ok(())
    }
}
