//! Full `Qwen3-Next-80B-A3B` (`qwen3next`) GGUF weight loader, host `StoreBank` (`O_DIRECT` +
//! LFU DDR5 cache), `BAR4` Dual-Port `2.00 MiB` UltraRAM + 1-card / 2-card `100G` QSFP28 DDR4
//! hot-expert pool (`~2 GiB` single-card, `~4 GiB` two-card), and userspace NVMe Peer-to-Peer
//! (`0000:02:00.0 -> BAR4 UltraRAM`) `Qwen35Weights` provider.
//!
//! Architecture & exactness invariants:
//! - Reuses [`fwe_runtime::model::Qwen35Runner`] for the 48-layer hybrid trunk (`36` Gated
//!   DeltaNet layers with `GdnDecayConvention::NegExpA`, `GdnHeadMapping::Grouped`, and
//!   `GdnOutputGateAct::Silu`, plus `12` gated-GQA Full-Attention layers with partial RoPE `64/256`).
//! - De-interleaves GGUF `blk.{il}.ssm_ba.weight` (`[hidden, 2 * nv]`, grouped per key-head as
//!   `[b_{2*kh}, b_{2*kh+1}, a_{2*kh}, a_{2*kh+1}]`) once at load time into separate `beta` and
//!   `alpha` matrices so `ProjectionOp::LinearAttnBeta` and `LinearAttnAlpha` execute with zero
//!   per-token shuffling.
//! - Executes each block's sparse MoE (`top-10` of `512` normalized FP32 softmax via
//!   [`fwe_core::qwen4::moe_route_top_k`]) + sigmoid-gated shared expert (`SwiGLU * sigmoid(gate)`)
//!   inside [`Qwen35Weights::try_custom_ffn`], preserving **0-bit difference** (`f32::to_bits`)
//!   across in-RAM GGUF, `StoreBank` (`O_DIRECT`), `UramBarEngine` (`2 GiB` local DDR4 + optional
//!   `2 GiB` `100G` QSFP28 remote peer DDR4 + zero-syscall `BAR4` UltraRAM queue), and concurrent
//!   userspace NVMe `0000:02:00.0 -> BAR4` Peer-to-Peer streaming.

use core::fmt;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Instant;

use fwe_backend_cpu::{CpuBackend, MAX_MOE_BATCH_SLOTS, MoeExpertMatrix};
use fwe_backend_fpga::{
    Ddr4ResidentExpert, EngineWeightSlice, FPGA_ROWS_PER_GROUP, FpgaCardId,
    URAM_STREAM_WEIGHT_BYTES, UramBarEngine, UramBarError, UramBarStats, burst_weight_byte_len,
    resolve_xdma_pci_bdf,
};
use fwe_core::attention::{KvCacheView, KvPrecision};
use fwe_core::backend::BackendError;
use fwe_core::config::{AttentionSpec, LayerIndex, LayerKind, ModelConfig, Qwen3NextConfig};
use fwe_core::expert_bank::{Routing, RoutingKind};
use fwe_core::gdn::{GdnDecayConvention, GdnHeadMapping, GdnHostStep};
use fwe_core::ggml_quant::{QuantType, dequantize_row};
use fwe_core::ops::{RmsNormConvention, sigmoid, silu};
use fwe_core::quant::{IQ4_XS_BLOCK_BYTES, Iq4XsBlock, Q8KBlock, QK_K};
use fwe_core::qwen4::moe_route_top_k;
use fwe_core::tensor::{ColumnBatch, MAX_BATCH_COLUMNS};
use fwe_expert_store::bank::{Lookup, StoreBank, groups_of};
use fwe_expert_store::error::Error as BankStoreError;
use fwe_expert_store::file::{IoMode, RecordSource, StoreFile};
use fwe_expert_store::nvme_p2p::{NvmeP2pController, NvmeP2pError, NvmeP2pStats};
use fwe_expert_store::page_size;
use fwe_expert_store::region::MemoryLock;
use fwe_formats::expert_store::{ExpertMatrix, StoreError, StoreLayer, first_layout_difference};
use fwe_formats::gguf::{GgmlType, GgufError, ShardedGgufFile};
use fwe_runtime::model::{ModelError, ProjectionOp, Qwen35Runner, Qwen35Weights};

use crate::call_trace::CallTrace;
use crate::engine::{ComputePlacement, LoadedModel, RunnerTelemetry};
use crate::gguf_model::FpgaSplitConfig;
use crate::glm5_expert_store::{CheckedExpertStore, ExpertStoreStats};

/// Hard cap on a single 2D matrix or in-RAM 3D expert tensor loaded into host RAM (8 GiB).
const MAX_TENSOR_LOAD_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Errors raised while loading a `qwen3next` checkpoint or opening its expert bank / FPGA / P2P handles.
#[derive(Debug)]
pub enum Qwen3NextError {
    Gguf(GgufError),
    Backend(BackendError),
    Store(StoreError),
    Bank(String),
    Fpga(UramBarError),
    NvmeP2p(NvmeP2pError),
    MissingTensor(String),
    ShapeMismatch {
        tensor: String,
        expected: Vec<u64>,
        actual: Vec<u64>,
    },
    InvalidQuantLayout(String),
    NonFiniteTensor(String),
    UnsupportedMtp,
    DimensionOverflow,
}

impl fmt::Display for Qwen3NextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(err) => write!(f, "GGUF error: {err}"),
            Self::Backend(err) => write!(f, "CPU backend error: {err}"),
            Self::Store(err) => write!(f, "expert store error: {err}"),
            Self::Bank(msg) => write!(f, "{msg}"),
            Self::Fpga(err) => write!(f, "FPGA BAR4 UltraRAM error: {err}"),
            Self::NvmeP2p(err) => write!(f, "NVMe P2P error: {err}"),
            Self::MissingTensor(name) => {
                write!(f, "missing required qwen3next GGUF tensor `{name}`")
            }
            Self::ShapeMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "shape mismatch for qwen3next tensor `{tensor}`: expected {expected:?}, got {actual:?}"
            ),
            Self::InvalidQuantLayout(name) => {
                write!(
                    f,
                    "invalid quantized byte layout for qwen3next tensor `{name}`"
                )
            }
            Self::NonFiniteTensor(name) => {
                write!(f, "non-finite value in qwen3next tensor `{name}`")
            }
            Self::UnsupportedMtp => {
                write!(
                    f,
                    "qwen3next MTP NextN block loading is not enabled in this checkpoint"
                )
            }
            Self::DimensionOverflow => write!(f, "qwen3next dimension arithmetic overflow"),
        }
    }
}

impl std::error::Error for Qwen3NextError {}

#[derive(Debug)]
enum QNextMatrix {
    Iq4Xs {
        blocks: Vec<Iq4XsBlock>,
        in_dim: usize,
        out_dim: usize,
        sb_per_row: usize,
    },
    Mixed {
        qtype: QuantType,
        raw: Vec<u8>,
        in_dim: usize,
        out_dim: usize,
        row_bytes: usize,
    },
}

impl QNextMatrix {
    fn load_2d(
        gguf: &mut ShardedGgufFile,
        name: &str,
        expected_in: usize,
        expected_out: usize,
    ) -> Result<Self, Qwen3NextError> {
        Self::load_matrix(gguf, name, expected_in, expected_out, false)
    }

    fn load_1d_or_row_2d(
        gguf: &mut ShardedGgufFile,
        name: &str,
        expected_in: usize,
    ) -> Result<Self, Qwen3NextError> {
        Self::load_matrix(gguf, name, expected_in, 1, true)
    }

    fn load_matrix(
        gguf: &mut ShardedGgufFile,
        name: &str,
        expected_in: usize,
        expected_out: usize,
        allow_1d: bool,
    ) -> Result<Self, Qwen3NextError> {
        let info = gguf
            .tensor(name)
            .ok_or_else(|| Qwen3NextError::MissingTensor(name.to_owned()))?;
        let qtype = info
            .ggml_type()
            .to_core_quant_type()
            .map_err(Qwen3NextError::Gguf)?;
        let dims = info.dims();
        let shape_ok =
            (dims.len() == 2 && dims[0] == expected_in as u64 && dims[1] == expected_out as u64)
                || (allow_1d && expected_out == 1 && dims == [expected_in as u64]);
        if !shape_ok {
            return Err(Qwen3NextError::ShapeMismatch {
                tensor: name.to_owned(),
                expected: vec![expected_in as u64, expected_out as u64],
                actual: dims.to_vec(),
            });
        }
        let raw = gguf
            .read_tensor_bytes(name, MAX_TENSOR_LOAD_BYTES)
            .map_err(Qwen3NextError::Gguf)?;
        Self::from_raw_rows(name, qtype, raw, expected_in, expected_out)
    }

    fn from_raw_rows(
        name: &str,
        qtype: QuantType,
        raw: Vec<u8>,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Self, Qwen3NextError> {
        let row_bytes = qtype
            .row_bytes(in_dim)
            .map_err(|_| Qwen3NextError::InvalidQuantLayout(name.to_owned()))?;
        let expected_bytes = row_bytes
            .checked_mul(out_dim)
            .ok_or(Qwen3NextError::DimensionOverflow)?;
        if raw.len() != expected_bytes {
            return Err(Qwen3NextError::InvalidQuantLayout(name.to_owned()));
        }
        if qtype == QuantType::Iq4Xs {
            if !in_dim.is_multiple_of(QK_K) {
                return Err(Qwen3NextError::InvalidQuantLayout(name.to_owned()));
            }
            let sb_per_row = in_dim / QK_K;
            let mut blocks = Vec::with_capacity(out_dim * sb_per_row);
            for chunk in raw.as_chunks::<IQ4_XS_BLOCK_BYTES>().0 {
                blocks.push(Iq4XsBlock::from_array(chunk));
            }
            Ok(Self::Iq4Xs {
                blocks,
                in_dim,
                out_dim,
                sb_per_row,
            })
        } else {
            Ok(Self::Mixed {
                qtype,
                raw,
                in_dim,
                out_dim,
                row_bytes,
            })
        }
    }

    /// Loads and de-interleaves `blk.{il}.ssm_ba.weight` (`[h, 2 * nv]`, grouped per key-head
    /// `[b_{0..rep}, a_{0..rep}]`) into separate `(beta, alpha)` matrices (`[h, nv]` each),
    /// or loads separate `ssm_beta.weight` + `ssm_alpha.weight` when present.
    fn load_ssm_ba_split(
        gguf: &mut ShardedGgufFile,
        il: usize,
        h: usize,
        nk: usize,
        nv: usize,
    ) -> Result<(Self, Self), Qwen3NextError> {
        let merged_name = format!("blk.{il}.ssm_ba.weight");
        if let Some(info) = gguf.tensor(&merged_name) {
            let qtype = info
                .ggml_type()
                .to_core_quant_type()
                .map_err(Qwen3NextError::Gguf)?;
            let expected_rows = 2 * nv;
            if info.dims() != [h as u64, expected_rows as u64] {
                return Err(Qwen3NextError::ShapeMismatch {
                    tensor: merged_name,
                    expected: vec![h as u64, expected_rows as u64],
                    actual: info.dims().to_vec(),
                });
            }
            let row_bytes = qtype
                .row_bytes(h)
                .map_err(|_| Qwen3NextError::InvalidQuantLayout(merged_name.clone()))?;
            let raw = gguf
                .read_tensor_bytes(&merged_name, MAX_TENSOR_LOAD_BYTES)
                .map_err(Qwen3NextError::Gguf)?;
            if raw.len() != expected_rows * row_bytes || nk == 0 || !nv.is_multiple_of(nk) {
                return Err(Qwen3NextError::InvalidQuantLayout(merged_name));
            }
            let rep = nv / nk;
            let mut beta_raw = Vec::with_capacity(nv * row_bytes);
            let mut alpha_raw = Vec::with_capacity(nv * row_bytes);
            for kh in 0..nk {
                let group_base = kh * (2 * rep) * row_bytes;
                let beta_end = group_base + rep * row_bytes;
                let alpha_end = beta_end + rep * row_bytes;
                beta_raw.extend_from_slice(&raw[group_base..beta_end]);
                alpha_raw.extend_from_slice(&raw[beta_end..alpha_end]);
            }
            let beta = Self::from_raw_rows(&merged_name, qtype, beta_raw, h, nv)?;
            let alpha = Self::from_raw_rows(&merged_name, qtype, alpha_raw, h, nv)?;
            Ok((beta, alpha))
        } else {
            let beta = Self::load_2d(gguf, &format!("blk.{il}.ssm_beta.weight"), h, nv)?;
            let alpha = Self::load_2d(gguf, &format!("blk.{il}.ssm_alpha.weight"), h, nv)?;
            Ok((beta, alpha))
        }
    }

    fn resident_bytes(&self) -> u64 {
        match self {
            Self::Iq4Xs { blocks, .. } => (blocks.len() * IQ4_XS_BLOCK_BYTES) as u64,
            Self::Mixed { raw, .. } => raw.len() as u64,
        }
    }

    fn dequantize_row_into(&self, row: usize, dst: &mut [f32]) -> Result<(), ModelError> {
        match self {
            Self::Iq4Xs {
                blocks,
                in_dim,
                out_dim,
                sb_per_row,
            } => {
                if row >= *out_dim || dst.len() != *in_dim {
                    return Err(ModelError::WeightProvider(
                        "embedding row index or slice length mismatch",
                    ));
                }
                let start = row * *sb_per_row;
                for (b, blk) in blocks[start..start + *sb_per_row].iter().enumerate() {
                    blk.dequantize_into(&mut dst[b * QK_K..(b + 1) * QK_K])
                        .map_err(|_| {
                            ModelError::WeightProvider("IQ4_XS embedding decode failed")
                        })?;
                }
                Ok(())
            }
            Self::Mixed {
                qtype,
                raw,
                in_dim,
                out_dim,
                row_bytes,
            } => {
                if row >= *out_dim || dst.len() != *in_dim {
                    return Err(ModelError::WeightProvider(
                        "embedding row index or slice length mismatch",
                    ));
                }
                let start = row * *row_bytes;
                dequantize_row(*qtype, &raw[start..start + *row_bytes], dst)
                    .map_err(|_| ModelError::WeightProvider("mixed-quant embedding decode failed"))
            }
        }
    }

    fn execute(
        &self,
        backend: &mut CpuBackend,
        q8k_scratch: &mut [Q8KBlock],
        columns: ColumnBatch,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), ModelError> {
        let k = columns.get();
        match self {
            Self::Iq4Xs {
                blocks,
                in_dim,
                out_dim,
                sb_per_row,
            } => {
                if input.len() != k * *in_dim || output.len() != k * *out_dim {
                    return Err(ModelError::WeightProvider(
                        "IQ4_XS projection input/output length mismatch",
                    ));
                }
                let q8 = backend
                    .quantize_q8k_columns(input, *in_dim, k, *sb_per_row, q8k_scratch)
                    .map_err(|_| ModelError::WeightProvider("Q8_K activation quantize failed"))?;
                backend
                    .execute_iq4_xs_direct(blocks, q8, *sb_per_row, *out_dim, columns, output)
                    .map_err(|_| ModelError::WeightProvider("CPU IQ4_XS execution failed"))
            }
            Self::Mixed {
                qtype,
                raw,
                in_dim,
                out_dim,
                ..
            } => {
                if input.len() != k * *in_dim || output.len() != k * *out_dim {
                    return Err(ModelError::WeightProvider(
                        "mixed-quant projection input/output length mismatch",
                    ));
                }
                backend
                    .execute_mixed_quant_k_columns(
                        *qtype, raw, *in_dim, *out_dim, columns, input, output,
                    )
                    .map_err(|_| ModelError::WeightProvider("CPU mixed-quant execution failed"))
            }
        }
    }
}

fn read_f32_tensor(
    gguf: &mut ShardedGgufFile,
    name: &str,
    expected_dims: &[u64],
) -> Result<Vec<f32>, Qwen3NextError> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| Qwen3NextError::MissingTensor(name.to_owned()))?;
    if info.dims() != expected_dims {
        return Err(Qwen3NextError::ShapeMismatch {
            tensor: name.to_owned(),
            expected: expected_dims.to_vec(),
            actual: info.dims().to_vec(),
        });
    }
    let qtype = info
        .ggml_type()
        .to_core_quant_type()
        .map_err(Qwen3NextError::Gguf)?;
    let raw = gguf
        .read_tensor_bytes(name, MAX_TENSOR_LOAD_BYTES)
        .map_err(Qwen3NextError::Gguf)?;
    let elems: usize = expected_dims
        .iter()
        .copied()
        .try_fold(1usize, |acc, d| {
            usize::try_from(d).ok().and_then(|du| acc.checked_mul(du))
        })
        .ok_or(Qwen3NextError::DimensionOverflow)?;
    let mut out = vec![0.0_f32; elems];
    let row_dim =
        usize::try_from(expected_dims[0]).map_err(|_| Qwen3NextError::DimensionOverflow)?;
    let rows = elems / row_dim.max(1);
    let row_bytes = qtype
        .row_bytes(row_dim)
        .map_err(|_| Qwen3NextError::InvalidQuantLayout(name.to_owned()))?;
    if raw.len() != rows * row_bytes {
        return Err(Qwen3NextError::InvalidQuantLayout(name.to_owned()));
    }
    for r in 0..rows {
        dequantize_row(
            qtype,
            &raw[r * row_bytes..(r + 1) * row_bytes],
            &mut out[r * row_dim..(r + 1) * row_dim],
        )
        .map_err(|_| Qwen3NextError::InvalidQuantLayout(name.to_owned()))?;
    }
    if !out.iter().all(|v| v.is_finite()) {
        return Err(Qwen3NextError::NonFiniteTensor(name.to_owned()));
    }
    Ok(out)
}

#[derive(Debug)]
enum MixerWeights {
    Linear {
        qkv: QNextMatrix,
        z: QNextMatrix,
        alpha: QNextMatrix,
        beta: QNextMatrix,
        out: QNextMatrix,
        conv1d: Vec<f32>,
        ssm_a: Vec<f32>,
        dt_bias: Vec<f32>,
        ssm_norm: Vec<f32>,
    },
    Full {
        q: QNextMatrix,
        k: QNextMatrix,
        v: QNextMatrix,
        out: QNextMatrix,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    },
}

#[derive(Debug)]
struct LayerTrunkWeights {
    attn_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    mixer: MixerWeights,
    router: QNextMatrix,
    shexp_gate_inp: QNextMatrix,
    shexp_gate: QNextMatrix,
    shexp_up: QNextMatrix,
    shexp_down: QNextMatrix,
}

#[derive(Debug)]
enum InRamExpertTensor {
    Iq4Xs {
        blocks: Vec<Iq4XsBlock>,
        sb_per_row: usize,
    },
    Mixed {
        qtype: QuantType,
        raw: Vec<u8>,
        row_bytes: usize,
    },
}

impl InRamExpertTensor {
    fn load_3d(
        gguf: &mut ShardedGgufFile,
        name: &str,
        in_dim: usize,
        out_dim: usize,
        n_expert: usize,
    ) -> Result<Self, Qwen3NextError> {
        let info = gguf
            .tensor(name)
            .ok_or_else(|| Qwen3NextError::MissingTensor(name.to_owned()))?;
        let expected_dims = [in_dim as u64, out_dim as u64, n_expert as u64];
        if info.dims() != expected_dims {
            return Err(Qwen3NextError::ShapeMismatch {
                tensor: name.to_owned(),
                expected: expected_dims.to_vec(),
                actual: info.dims().to_vec(),
            });
        }
        let qtype = info
            .ggml_type()
            .to_core_quant_type()
            .map_err(Qwen3NextError::Gguf)?;
        let row_bytes = qtype
            .row_bytes(in_dim)
            .map_err(|_| Qwen3NextError::InvalidQuantLayout(name.to_owned()))?;
        let total_rows = out_dim
            .checked_mul(n_expert)
            .ok_or(Qwen3NextError::DimensionOverflow)?;
        let expected_bytes = total_rows
            .checked_mul(row_bytes)
            .ok_or(Qwen3NextError::DimensionOverflow)?;
        let raw = gguf
            .read_tensor_bytes(name, MAX_TENSOR_LOAD_BYTES)
            .map_err(Qwen3NextError::Gguf)?;
        if raw.len() != expected_bytes {
            return Err(Qwen3NextError::InvalidQuantLayout(name.to_owned()));
        }
        if qtype == QuantType::Iq4Xs && in_dim.is_multiple_of(QK_K) {
            let sb_per_row = in_dim / QK_K;
            let mut blocks = Vec::with_capacity(total_rows * sb_per_row);
            for chunk in raw.as_chunks::<IQ4_XS_BLOCK_BYTES>().0 {
                blocks.push(Iq4XsBlock::from_array(chunk));
            }
            Ok(Self::Iq4Xs { blocks, sb_per_row })
        } else {
            Ok(Self::Mixed {
                qtype,
                raw,
                row_bytes,
            })
        }
    }

    fn as_moe_matrix(&self) -> MoeExpertMatrix<'_> {
        match self {
            Self::Iq4Xs { blocks, sb_per_row } => MoeExpertMatrix::Iq4Xs {
                blocks,
                sb_per_row: *sb_per_row,
            },
            Self::Mixed {
                qtype,
                raw,
                row_bytes,
            } => MoeExpertMatrix::Mixed {
                qtype: *qtype,
                raw,
                row_bytes: *row_bytes,
            },
        }
    }

    fn is_iq4_xs(&self) -> bool {
        matches!(self, Self::Iq4Xs { .. })
    }

    fn resident_bytes(&self) -> u64 {
        match self {
            Self::Iq4Xs { blocks, .. } => (blocks.len() * IQ4_XS_BLOCK_BYTES) as u64,
            Self::Mixed { raw, .. } => raw.len() as u64,
        }
    }
}

#[derive(Debug)]
struct InRamLayerExperts {
    gate: InRamExpertTensor,
    up: InRamExpertTensor,
    down: InRamExpertTensor,
}

#[derive(Debug)]
enum BankBacking {
    File(StoreFile),
    NvmeP2p(Arc<NvmeP2pController>),
}

impl BankBacking {
    fn as_record_source(&self) -> &dyn RecordSource {
        match self {
            Self::File(file) => file,
            Self::NvmeP2p(ctrl) => ctrl.as_ref(),
        }
    }

    fn mode_label(&self) -> &'static str {
        match self {
            Self::File(file) => match file.mode() {
                IoMode::Direct => "O_DIRECT",
                IoMode::Buffered => "page-cache",
            },
            Self::NvmeP2p(_) => "userspace-NVMe-P2P",
        }
    }

    fn nvme_p2p(&self) -> Option<&Arc<NvmeP2pController>> {
        match self {
            Self::File(_) => None,
            Self::NvmeP2p(ctrl) => Some(ctrl),
        }
    }
}

#[derive(Debug)]
struct FpgaUramOffload {
    engine: UramBarEngine,
    /// `[layer][expert]` DDR4-resident 3-matrix handles (`~1,274` hot experts on 1 card; `~2,548`
    /// hot experts interleaved 50/50 across `Local` + `RemotePeer` on a 2-card `100G` pool).
    ddr4_residents: Vec<Vec<Option<Ddr4ResidentExpert>>>,
    local_ddr4_experts: usize,
    remote_ddr4_experts: usize,
    total_ddr4_experts: usize,
    nvme_p2p: Option<Arc<NvmeP2pController>>,
    uram_gate: Option<EngineWeightSlice>,
    uram_up: Option<EngineWeightSlice>,
    uram_down: Option<EngineWeightSlice>,
    uram_payload_bytes: usize,
    faulted: bool,
    loc_gu_slices: Vec<EngineWeightSlice>,
    rem_gu_slices: Vec<EngineWeightSlice>,
    loc_dn_slices: Vec<EngineWeightSlice>,
    rem_dn_slices: Vec<EngineWeightSlice>,
    loc_gu_out: Vec<f32>,
    rem_gu_out: Vec<f32>,
    loc_hidden_f32: Vec<f32>,
    rem_hidden_f32: Vec<f32>,
    loc_hidden_q8k: Vec<Q8KBlock>,
    rem_hidden_q8k: Vec<Q8KBlock>,
    loc_down_out: Vec<f32>,
    rem_down_out: Vec<f32>,
}

/// Snapshot of `BAR4` UltraRAM + 1-card / 2-card `100G` QSFP28 DDR4 pool capacity and telemetry.
#[derive(Debug, Clone, Copy)]
pub struct Qwen3NextFpgaSummary {
    pub stats: UramBarStats,
    pub card_count: usize,
    pub local_ddr4_experts: usize,
    pub remote_ddr4_experts: usize,
    pub local_ddr4_bytes: u64,
    pub remote_ddr4_bytes: u64,
    pub faulted: bool,
}

impl Qwen3NextFpgaSummary {
    #[must_use]
    pub const fn total_ddr4_experts(&self) -> usize {
        self.local_ddr4_experts + self.remote_ddr4_experts
    }

    #[must_use]
    pub const fn total_ddr4_bytes(&self) -> u64 {
        self.local_ddr4_bytes.saturating_add(self.remote_ddr4_bytes)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FpgaClaimedSlot {
    Ddr4 {
        slot: usize,
        resident: Ddr4ResidentExpert,
    },
    P2pUram {
        slot: usize,
        expert: u32,
        gate: EngineWeightSlice,
        up: EngineWeightSlice,
        down: EngineWeightSlice,
    },
}

impl FpgaClaimedSlot {
    const fn slot(self) -> usize {
        match self {
            Self::Ddr4 { slot, .. } | Self::P2pUram { slot, .. } => slot,
        }
    }

    const fn card(self) -> FpgaCardId {
        match self {
            Self::Ddr4 { resident, .. } => resident.card(),
            Self::P2pUram { gate, .. } => gate.card(),
        }
    }

    const fn slices(self) -> (EngineWeightSlice, EngineWeightSlice, EngineWeightSlice) {
        match self {
            Self::Ddr4 { resident, .. } => (resident.gate, resident.up, resident.down),
            Self::P2pUram { gate, up, down, .. } => (gate, up, down),
        }
    }
}

/// Deterministic checkerboard parity used at load time so every MoE layer splits its resident hot
/// experts 50/50 between `Local` DDR4 and `100G` `RemotePeer` DDR4 while filling both `2 GiB`
/// memory banks evenly.
#[inline]
const fn prefer_remote_ddr4_card(layer: usize, expert: u32) -> bool {
    ((layer + expert as usize) & 1) == 1
}

/// Selects up to one routed expert for `FpgaCardId::Local` (`Ddr4` hit, or `P2pUram` `StoreBank`
/// miss when `uram_p2p_slices` is active) and up to one distinct routed expert for
/// `FpgaCardId::RemotePeer` (`Ddr4` hit).
fn select_dual_card_claimed_slots(
    top_ids: &[usize],
    layer_residents: &[Option<Ddr4ResidentExpert>],
    uram_p2p_slices: Option<(EngineWeightSlice, EngineWeightSlice, EngineWeightSlice)>,
    is_bank_miss: impl Fn(u32) -> bool,
) -> (Option<FpgaClaimedSlot>, Option<FpgaClaimedSlot>) {
    let mut local_claimed: Option<FpgaClaimedSlot> = None;
    let mut remote_claimed: Option<FpgaClaimedSlot> = None;

    for (slot, &exp) in top_ids.iter().enumerate() {
        let Some(res) = layer_residents.get(exp).and_then(|r| *r) else {
            continue;
        };
        match res.card() {
            FpgaCardId::Local if local_claimed.is_none() => {
                local_claimed = Some(FpgaClaimedSlot::Ddr4 {
                    slot,
                    resident: res,
                });
            }
            FpgaCardId::RemotePeer if remote_claimed.is_none() => {
                remote_claimed = Some(FpgaClaimedSlot::Ddr4 {
                    slot,
                    resident: res,
                });
            }
            FpgaCardId::Local | FpgaCardId::RemotePeer => {}
        }
        if local_claimed.is_some() && remote_claimed.is_some() {
            break;
        }
    }

    // When userspace NVMe P2P (`0000:02:00.0 -> BAR4 UltraRAM`) is active and no local DDR4
    // hot-expert hit filled Card #0's slot, divert one actual `StoreBank` MISS straight to `BAR4`
    // Port A on `QID=2` (overlapping seamlessly with Card #1's `100G` remote DDR4 job if any).
    if local_claimed.is_none()
        && let Some((g, u, d)) = uram_p2p_slices
    {
        for (slot, &exp) in top_ids.iter().enumerate() {
            if remote_claimed.is_some_and(|rc| rc.slot() == slot) {
                continue;
            }
            let exp_u32 = exp as u32;
            if is_bank_miss(exp_u32) {
                local_claimed = Some(FpgaClaimedSlot::P2pUram {
                    slot,
                    expert: exp_u32,
                    gate: g,
                    up: u,
                    down: d,
                });
                break;
            }
        }
    }

    debug_assert!(local_claimed.is_none_or(|c| c.card() == FpgaCardId::Local));
    debug_assert!(remote_claimed.is_none_or(|c| c.card() == FpgaCardId::RemotePeer));
    debug_assert!(
        local_claimed
            .zip(remote_claimed)
            .is_none_or(|(l, r)| l.slot() != r.slot())
    );
    (local_claimed, remote_claimed)
}

#[derive(Debug)]
struct BankedExperts {
    backing: BankBacking,
    bank: StoreBank,
    lookup: Lookup,
    group_slots_cap: Vec<u32>,
    slots_summary: Vec<u32>,
    bank_bytes: u64,
    compared: u64,
    runs: u64,
    records_read: u64,
    lookups: u64,
    hits: u64,
    bytes_read: u64,
    is_iq4_xs: bool,
    qtype: QuantType,
    gate_bytes: usize,
    up_bytes: usize,
    down_bytes: usize,
    fpga: Option<FpgaUramOffload>,
    // Pre-allocated staging for up to `MAX_MOE_BATCH_SLOTS` unique experts per sub-run:
    staged_gate_iq4: Vec<Iq4XsBlock>,
    staged_up_iq4: Vec<Iq4XsBlock>,
    staged_down_iq4: Vec<Iq4XsBlock>,
    staged_gate_raw: Vec<u8>,
    staged_up_raw: Vec<u8>,
    staged_down_raw: Vec<u8>,
}

#[derive(Debug)]
enum RoutedExperts {
    InRam(Vec<InRamLayerExperts>),
    Banked(Box<BankedExperts>),
}

/// Per-stage cumulative execution profile for `Qwen3NextGgufModel`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen3NextProfile {
    pub linear_proj_ns: u64,
    pub gdn_ns: u64,
    pub gqa_ns: u64,
    pub moe_router_ns: u64,
    pub moe_routed_ns: u64,
    pub moe_shared_ns: u64,
    pub lm_head_ns: u64,
    pub fpga_wait_ns: u64,
}

/// Reusable pre-allocated MoE execution scratch (`0` heap allocations on the forward path).
#[derive(Debug)]
struct MoeScratch {
    q8k_proj: Vec<Q8KBlock>,
    q8k_moe_in: Vec<Q8KBlock>,
    q8k_moe_hidden: Vec<Q8KBlock>,
    router_logits: Vec<f32>,
    top_ids: Vec<usize>,
    top_weights: Vec<f32>,
    moe_hidden: Vec<f32>,
    slot_down_out: Vec<f32>,
    shexp_gate_buf: Vec<f32>,
    shexp_up_buf: Vec<f32>,
    shexp_hidden_buf: Vec<f32>,
    shexp_down_buf: Vec<f32>,
    shexp_inp_gate: Vec<f32>,
    // CSR grouping scratch:
    unique_experts: Vec<usize>,
    group_offsets: Vec<usize>,
    group_slots: Vec<usize>,
    slot_cols: Vec<u32>,
    slot_ids_u32: Vec<u32>,
    subrun_union_u32: Vec<u32>,
}

#[derive(Debug)]
struct DenseWeights {
    token_embd: QNextMatrix,
    output_norm: Vec<f32>,
    output_head: Option<QNextMatrix>,
    layers: Vec<LayerTrunkWeights>,
}

/// Loaded `Qwen3-Next` (`qwen3next`) hybrid GDN + gated-GQA + sparse MoE model.
#[derive(Debug)]
pub struct Qwen3NextGgufModel {
    config: Qwen3NextConfig,
    backend: CpuBackend,
    resident_dense_bytes: u64,
    dense: DenseWeights,
    routed: RoutedExperts,
    scratch: MoeScratch,
    profile_enabled: bool,
    profile: Qwen3NextProfile,
}

impl Qwen3NextGgufModel {
    /// Loads a `qwen3next` single-file or sharded GGUF with optional `StoreBank` (`--expert-store`
    /// or `--nvme-p2p`) and optional `BAR4` Dual-Port UltraRAM + `2 GiB` DDR4 FPGA engine
    /// (`--fpga-dev`).
    pub(crate) fn load(
        mut gguf: ShardedGgufFile,
        threads: usize,
        expert_store: Option<&CheckedExpertStore>,
        fpga_cfg: Option<&FpgaSplitConfig>,
    ) -> Result<Self, Qwen3NextError> {
        let config = gguf
            .extract_qwen3next_config()
            .map_err(Qwen3NextError::Gguf)?;
        let trunk = config.trunk();
        if trunk.mtp().num_hidden_layers() != 0 {
            return Err(Qwen3NextError::UnsupportedMtp);
        }
        let h = trunk.hidden_size();
        let vocab = trunk.vocab_size();
        let num_layers = trunk.num_layers();
        let n_expert = config.num_experts();
        let top_k = config.num_experts_per_tok();
        if top_k == 0 || top_k > MAX_MOE_BATCH_SLOTS {
            return Err(Qwen3NextError::DimensionOverflow);
        }
        let moe_ff = config.moe_intermediate_size();
        let shexp_ff = config.shared_expert_intermediate_size();

        let attn = trunk.attention();
        let head_dim = attn.head_dim();
        let q_dim = attn.num_attention_heads() * head_dim;
        let q_proj_out = if attn.output_gate() { q_dim * 2 } else { q_dim };
        let kv_dim = attn.num_key_value_heads() * head_dim;

        let gdn = trunk.linear_attention();
        let nk = gdn.num_key_heads();
        let nv = gdn.num_value_heads();
        let dv = gdn.value_head_dim();
        let val_dim = nv * dv;
        let conv_dim = 2 * (nk * gdn.key_head_dim()) + val_dim;
        let conv_k = gdn.conv_kernel_dim();

        let max_rows = vocab
            .max(conv_dim)
            .max(q_proj_out)
            .max(val_dim)
            .max(h)
            .max(moe_ff)
            .max(shexp_ff)
            .max(n_expert);
        let backend = CpuBackend::host_ddr5_profile_with_threads(max_rows, threads.max(1))
            .map_err(Qwen3NextError::Backend)?;

        let token_embd = QNextMatrix::load_2d(&mut gguf, "token_embd.weight", h, vocab)?;
        let output_norm = read_f32_tensor(&mut gguf, "output_norm.weight", &[h as u64])?;
        let output_head = if gguf.tensor("output.weight").is_some() {
            Some(QNextMatrix::load_2d(&mut gguf, "output.weight", h, vocab)?)
        } else {
            None
        };

        let mut resident_dense_bytes = token_embd.resident_bytes()
            + (output_norm.len() * 4) as u64
            + output_head.as_ref().map_or(0, QNextMatrix::resident_bytes);

        let mut layers = Vec::with_capacity(num_layers);
        for (il, &kind) in trunk.layer_kinds().iter().enumerate() {
            let attn_norm = read_f32_tensor(
                &mut gguf,
                &format!("blk.{il}.attn_norm.weight"),
                &[h as u64],
            )?;
            let post_attn_norm = read_f32_tensor(
                &mut gguf,
                &format!("blk.{il}.post_attention_norm.weight"),
                &[h as u64],
            )?;
            let mixer = match kind {
                LayerKind::LinearAttention => {
                    let qkv = QNextMatrix::load_2d(
                        &mut gguf,
                        &format!("blk.{il}.attn_qkv.weight"),
                        h,
                        conv_dim,
                    )?;
                    let z = QNextMatrix::load_2d(
                        &mut gguf,
                        &format!("blk.{il}.attn_gate.weight"),
                        h,
                        val_dim,
                    )?;
                    let (beta, alpha) = QNextMatrix::load_ssm_ba_split(&mut gguf, il, h, nk, nv)?;
                    let out = QNextMatrix::load_2d(
                        &mut gguf,
                        &format!("blk.{il}.ssm_out.weight"),
                        val_dim,
                        h,
                    )?;
                    let conv1d = read_f32_tensor(
                        &mut gguf,
                        &format!("blk.{il}.ssm_conv1d.weight"),
                        &[conv_k as u64, conv_dim as u64],
                    )?;
                    let ssm_a =
                        read_f32_tensor(&mut gguf, &format!("blk.{il}.ssm_a"), &[nv as u64])?;
                    let dt_bias =
                        read_f32_tensor(&mut gguf, &format!("blk.{il}.ssm_dt.bias"), &[nv as u64])?;
                    let ssm_norm = read_f32_tensor(
                        &mut gguf,
                        &format!("blk.{il}.ssm_norm.weight"),
                        &[dv as u64],
                    )?;
                    resident_dense_bytes += qkv.resident_bytes()
                        + z.resident_bytes()
                        + beta.resident_bytes()
                        + alpha.resident_bytes()
                        + out.resident_bytes()
                        + ((conv1d.len() + ssm_a.len() + dt_bias.len() + ssm_norm.len()) * 4)
                            as u64;
                    MixerWeights::Linear {
                        qkv,
                        z,
                        alpha,
                        beta,
                        out,
                        conv1d,
                        ssm_a,
                        dt_bias,
                        ssm_norm,
                    }
                }
                LayerKind::FullAttention => {
                    let q = QNextMatrix::load_2d(
                        &mut gguf,
                        &format!("blk.{il}.attn_q.weight"),
                        h,
                        q_proj_out,
                    )?;
                    let k = QNextMatrix::load_2d(
                        &mut gguf,
                        &format!("blk.{il}.attn_k.weight"),
                        h,
                        kv_dim,
                    )?;
                    let v = QNextMatrix::load_2d(
                        &mut gguf,
                        &format!("blk.{il}.attn_v.weight"),
                        h,
                        kv_dim,
                    )?;
                    let out = QNextMatrix::load_2d(
                        &mut gguf,
                        &format!("blk.{il}.attn_output.weight"),
                        q_dim,
                        h,
                    )?;
                    let q_norm = read_f32_tensor(
                        &mut gguf,
                        &format!("blk.{il}.attn_q_norm.weight"),
                        &[head_dim as u64],
                    )?;
                    let k_norm = read_f32_tensor(
                        &mut gguf,
                        &format!("blk.{il}.attn_k_norm.weight"),
                        &[head_dim as u64],
                    )?;
                    resident_dense_bytes += q.resident_bytes()
                        + k.resident_bytes()
                        + v.resident_bytes()
                        + out.resident_bytes()
                        + ((q_norm.len() + k_norm.len()) * 4) as u64;
                    MixerWeights::Full {
                        q,
                        k,
                        v,
                        out,
                        q_norm,
                        k_norm,
                    }
                }
            };

            let router = QNextMatrix::load_2d(
                &mut gguf,
                &format!("blk.{il}.ffn_gate_inp.weight"),
                h,
                n_expert,
            )?;
            let shexp_gate_inp = QNextMatrix::load_1d_or_row_2d(
                &mut gguf,
                &format!("blk.{il}.ffn_gate_inp_shexp.weight"),
                h,
            )?;
            let shexp_gate = QNextMatrix::load_2d(
                &mut gguf,
                &format!("blk.{il}.ffn_gate_shexp.weight"),
                h,
                shexp_ff,
            )?;
            let shexp_up = QNextMatrix::load_2d(
                &mut gguf,
                &format!("blk.{il}.ffn_up_shexp.weight"),
                h,
                shexp_ff,
            )?;
            let shexp_down = QNextMatrix::load_2d(
                &mut gguf,
                &format!("blk.{il}.ffn_down_shexp.weight"),
                shexp_ff,
                h,
            )?;
            resident_dense_bytes += ((attn_norm.len() + post_attn_norm.len()) * 4) as u64
                + router.resident_bytes()
                + shexp_gate_inp.resident_bytes()
                + shexp_gate.resident_bytes()
                + shexp_up.resident_bytes()
                + shexp_down.resident_bytes();

            layers.push(LayerTrunkWeights {
                attn_norm,
                post_attn_norm,
                mixer,
                router,
                shexp_gate_inp,
                shexp_gate,
                shexp_up,
                shexp_down,
            });
        }

        let routed = match expert_store {
            None => {
                if fpga_cfg.is_some() {
                    return Err(Qwen3NextError::Bank(
                        "`--fpga-dev` on `qwen3next` requires `--expert-store` or `--nvme-p2p`"
                            .to_owned(),
                    ));
                }
                let mut in_ram = Vec::with_capacity(num_layers);
                for il in 0..num_layers {
                    let gate = InRamExpertTensor::load_3d(
                        &mut gguf,
                        &format!("blk.{il}.ffn_gate_exps.weight"),
                        h,
                        moe_ff,
                        n_expert,
                    )?;
                    let up = InRamExpertTensor::load_3d(
                        &mut gguf,
                        &format!("blk.{il}.ffn_up_exps.weight"),
                        h,
                        moe_ff,
                        n_expert,
                    )?;
                    let down = InRamExpertTensor::load_3d(
                        &mut gguf,
                        &format!("blk.{il}.ffn_down_exps.weight"),
                        moe_ff,
                        h,
                        n_expert,
                    )?;
                    resident_dense_bytes +=
                        gate.resident_bytes() + up.resident_bytes() + down.resident_bytes();
                    in_ram.push(InRamLayerExperts { gate, up, down });
                }
                RoutedExperts::InRam(in_ram)
            }
            Some(checked) => {
                let banked =
                    Self::open_banked_experts(&mut gguf, &config, threads, checked, fpga_cfg)?;
                RoutedExperts::Banked(Box::new(banked))
            }
        };

        let max_in_dim = h.max(val_dim).max(q_dim).max(shexp_ff).max(moe_ff);
        let max_proj_sb = max_in_dim.div_ceil(QK_K);
        let zero_q8 =
            Q8KBlock::from_parts(0.0, [0; QK_K]).map_err(|_| Qwen3NextError::DimensionOverflow)?;

        let scratch = MoeScratch {
            q8k_proj: vec![zero_q8; MAX_BATCH_COLUMNS * max_proj_sb],
            q8k_moe_in: vec![zero_q8; MAX_BATCH_COLUMNS * h.div_ceil(QK_K)],
            q8k_moe_hidden: vec![zero_q8; MAX_MOE_BATCH_SLOTS * moe_ff.div_ceil(QK_K)],
            router_logits: vec![0.0; MAX_BATCH_COLUMNS * n_expert],
            top_ids: vec![0; MAX_BATCH_COLUMNS * top_k],
            top_weights: vec![0.0; MAX_BATCH_COLUMNS * top_k],
            moe_hidden: vec![0.0; MAX_MOE_BATCH_SLOTS * moe_ff],
            slot_down_out: vec![0.0; top_k * h],
            shexp_gate_buf: vec![0.0; MAX_BATCH_COLUMNS * shexp_ff],
            shexp_up_buf: vec![0.0; MAX_BATCH_COLUMNS * shexp_ff],
            shexp_hidden_buf: vec![0.0; MAX_BATCH_COLUMNS * shexp_ff],
            shexp_down_buf: vec![0.0; MAX_BATCH_COLUMNS * h],
            shexp_inp_gate: vec![0.0; MAX_BATCH_COLUMNS],
            unique_experts: Vec::with_capacity(MAX_MOE_BATCH_SLOTS),
            group_offsets: Vec::with_capacity(MAX_MOE_BATCH_SLOTS + 1),
            group_slots: Vec::with_capacity(MAX_MOE_BATCH_SLOTS),
            slot_cols: Vec::with_capacity(MAX_MOE_BATCH_SLOTS),
            slot_ids_u32: Vec::with_capacity(MAX_MOE_BATCH_SLOTS),
            subrun_union_u32: Vec::with_capacity(n_expert),
        };

        Ok(Self {
            config,
            backend,
            resident_dense_bytes,
            dense: DenseWeights {
                token_embd,
                output_norm,
                output_head,
                layers,
            },
            routed,
            scratch,
            profile_enabled: false,
            profile: Qwen3NextProfile::default(),
        })
    }

    fn open_banked_experts(
        gguf: &mut ShardedGgufFile,
        config: &Qwen3NextConfig,
        threads: usize,
        checked: &CheckedExpertStore,
        fpga_cfg: Option<&FpgaSplitConfig>,
    ) -> Result<BankedExperts, Qwen3NextError> {
        let num_layers = config.trunk().num_layers();
        let h = config.trunk().hidden_size();
        let moe_ff = config.moe_intermediate_size();
        let n_expert =
            u32::try_from(config.num_experts()).map_err(|_| Qwen3NextError::DimensionOverflow)?;
        let top_k = u32::try_from(config.num_experts_per_tok())
            .map_err(|_| Qwen3NextError::DimensionOverflow)?;

        let (backing, mut compared) = match checked.options().nvme_p2p_bdf() {
            Some(bdf) => {
                let ctrl = NvmeP2pController::open(bdf, checked.options().nvme_p2p_model())
                    .map_err(Qwen3NextError::NvmeP2p)?;
                first_layout_difference(checked.layout(), ctrl.k3xs_layout())
                    .map_err(Qwen3NextError::Store)?;
                first_layout_difference(checked.layout(), ctrl.fbxs_layout())
                    .map_err(Qwen3NextError::Store)?;
                // Verify layer 0 expert 0 on NVMe `QID=1` against the GGUF and advise cold.
                let l0 = checked
                    .layout()
                    .layer(0)
                    .ok_or(Qwen3NextError::Store(StoreError::NoExperts))?;
                let rec_len = usize::try_from(l0.record_size())
                    .map_err(|_| Qwen3NextError::DimensionOverflow)?;
                let mut nvme_rec = vec![0u8; rec_len];
                ctrl.read_record(0, 0, &mut nvme_rec)
                    .map_err(|e| Qwen3NextError::Bank(format!("NVMe QID=1 verify failed: {e}")))?;
                let mut want_gate =
                    vec![
                        0u8;
                        usize::try_from(l0.part(ExpertMatrix::Gate).map_or(0, |p| p.bytes()))
                            .unwrap_or(0)
                    ];
                if !want_gate.is_empty() {
                    gguf.read_tensor_slice_at(
                        &l0.tensor_name(ExpertMatrix::Gate),
                        0,
                        &mut want_gate,
                    )
                    .map_err(Qwen3NextError::Gguf)?;
                    if nvme_rec[..want_gate.len()] != want_gate[..] {
                        return Err(Qwen3NextError::Bank(
                            "NVMe fwe-k3xs partition layer 0 expert 0 does not match GGUF"
                                .to_owned(),
                        ));
                    }
                    let _ = gguf.advise_tensor_slice_dontneed(
                        &l0.tensor_name(ExpertMatrix::Gate),
                        0,
                        want_gate.len() as u64,
                    );
                }
                ctrl.reset_stats();
                (BankBacking::NvmeP2p(Arc::new(ctrl)), 1)
            }
            None => {
                let path = checked.options().path();
                let file = match StoreFile::open(path, IoMode::Direct) {
                    Ok(direct) => direct,
                    Err(BankStoreError::DirectIoRefused { .. }) => {
                        StoreFile::open(path, IoMode::Buffered).map_err(|e| {
                            Qwen3NextError::Bank(format!(
                                "`--expert-store {}`: {e}",
                                path.display()
                            ))
                        })?
                    }
                    Err(err) => {
                        return Err(Qwen3NextError::Bank(format!(
                            "`--expert-store {}`: {err}",
                            path.display()
                        )));
                    }
                };
                if file.layout() != checked.layout() {
                    return Err(Qwen3NextError::Bank(format!(
                        "`--expert-store {}` changed since it was checked",
                        path.display()
                    )));
                }
                (BankBacking::File(file), checked.compared())
            }
        };

        let layout = checked.layout();
        if layout.layers().len() != num_layers {
            return Err(Qwen3NextError::Bank(format!(
                "store holds {} MoE layers, model has {num_layers}",
                layout.layers().len()
            )));
        }
        let first_layer = &layout.layers()[0];
        let gate_part = first_layer.part(ExpertMatrix::Gate).ok_or_else(|| {
            Qwen3NextError::Bank("qwen3next expert store is missing gate matrix".to_owned())
        })?;
        let up_part = first_layer.part(ExpertMatrix::Up).ok_or_else(|| {
            Qwen3NextError::Bank("qwen3next expert store is missing up matrix".to_owned())
        })?;
        let down_part = first_layer.part(ExpertMatrix::Down).ok_or_else(|| {
            Qwen3NextError::Bank("qwen3next expert store is missing down matrix".to_owned())
        })?;
        let ggml_ty = gate_part.ggml_type();
        let qtype = ggml_ty.to_core_quant_type().map_err(Qwen3NextError::Gguf)?;
        for layer in layout.layers() {
            if layer.part(ExpertMatrix::Gate) != Some(gate_part)
                || layer.part(ExpertMatrix::Up) != Some(up_part)
                || layer.part(ExpertMatrix::Down) != Some(down_part)
            {
                return Err(Qwen3NextError::Bank(
                    "qwen3next requires uniform expert matrix geometry across all MoE layers"
                        .to_owned(),
                ));
            }
        }
        let gate_bytes =
            usize::try_from(gate_part.bytes()).map_err(|_| Qwen3NextError::DimensionOverflow)?;
        let up_bytes =
            usize::try_from(up_part.bytes()).map_err(|_| Qwen3NextError::DimensionOverflow)?;
        let down_bytes =
            usize::try_from(down_part.bytes()).map_err(|_| Qwen3NextError::DimensionOverflow)?;
        let is_iq4_xs =
            ggml_ty == GgmlType::Iq4Xs && h.is_multiple_of(QK_K) && moe_ff.is_multiple_of(QK_K);

        let routing = Routing::new(
            u32::try_from(num_layers).map_err(|_| Qwen3NextError::DimensionOverflow)?,
            n_expert,
            top_k,
        )
        .map_err(|e| Qwen3NextError::Bank(e.to_string()))?;
        let page = page_size()
            .and_then(|p| u64::try_from(p.bytes()).map_err(|_| BankStoreError::SizeOverflow))
            .map_err(|e| Qwen3NextError::Bank(e.to_string()))?;
        let groups = groups_of(layout).map_err(|e| Qwen3NextError::Bank(e.to_string()))?;
        let budget = checked
            .options()
            .budget(&groups, n_expert, page)
            .map_err(Qwen3NextError::Bank)?;
        let pool_threads = NonZeroUsize::new(threads.clamp(1, 8)).unwrap_or(NonZeroUsize::MIN);
        let bank = StoreBank::open(
            layout,
            routing,
            budget,
            page,
            checked.options().policy(),
            MemoryLock::Unlocked,
            pool_threads,
        )
        .map_err(|e| Qwen3NextError::Bank(e.to_string()))?;

        let mut group_slots_cap = vec![0u32; num_layers];
        for g in bank.geometry().groups() {
            if g.n_slots() < top_k {
                return Err(Qwen3NextError::Bank(format!(
                    "expert bank gives layers {:?} only {} slots (need >= {top_k} per token; raise `--expert-bank-mib` or `--expert-bank-records`)",
                    g.layers(),
                    g.n_slots()
                )));
            }
            for &l in g.layers() {
                if let Some(slot_ref) = group_slots_cap.get_mut(l as usize) {
                    *slot_ref = g.n_slots();
                }
            }
        }
        let slots_summary: Vec<u32> = bank
            .geometry()
            .groups()
            .iter()
            .map(|g| g.n_slots())
            .collect();
        let bank_bytes = bank.region().layout().bytes() as u64;

        // Optional `BAR4` Dual-Port `2.00 MiB` UltraRAM + `2 GiB` DDR4 hot-expert engine:
        let fpga = if let Some(fcfg) = fpga_cfg {
            if !is_iq4_xs
                || !moe_ff.is_multiple_of(FPGA_ROWS_PER_GROUP)
                || !h.is_multiple_of(FPGA_ROWS_PER_GROUP)
            {
                return Err(Qwen3NextError::Bank(
                    "FPGA BAR4 UltraRAM offload requires 4-row-aligned IQ4_XS MoE experts"
                        .to_owned(),
                ));
            }
            let dev_prefix = fcfg.xdma_dev_prefix().ok_or_else(|| {
                Qwen3NextError::Bank("simulated FPGA not wired for BAR4 UltraRAM".to_owned())
            })?;
            let bdf = match fcfg.pci_bdf() {
                Some(explicit) => explicit.to_owned(),
                None => resolve_xdma_pci_bdf(dev_prefix).map_err(Qwen3NextError::Fpga)?,
            };
            let mut engine = UramBarEngine::open(dev_prefix, &bdf).map_err(Qwen3NextError::Fpga)?;
            let has_remote_peer = engine.has_remote_peer();
            let mut ddr4_residents = vec![vec![None; n_expert as usize]; num_layers];
            let mut local_ddr4_experts = 0usize;
            let mut remote_ddr4_experts = 0usize;
            let mut total_ddr4_experts = 0usize;
            let rec_bytes = usize::try_from(first_layer.record_size())
                .map_err(|_| Qwen3NextError::DimensionOverflow)?;
            let page_align =
                usize::try_from(page).map_err(|_| Qwen3NextError::DimensionOverflow)?;
            let mut rec_buf =
                fwe_expert_store::aligned::AlignedBytes::zeroed(rec_bytes, page_align)
                    .map_err(|e| Qwen3NextError::Bank(e.to_string()))?;
            let mut gate_blks = Vec::new();
            let mut up_blks = Vec::new();
            let mut down_blks = Vec::new();

            // Populate all pooled FPGA DDR4 banks round-robin across MoE layers (`~1,274` experts
            // in `2 GiB` on 1 card; `~2,548` experts in `~4 GiB` interleaved 50/50 across `Local`
            // and `100G` `RemotePeer` when Card #2 is linked) so every layer receives balanced
            // dual-card cache coverage.
            let mut local_full = false;
            let mut remote_full = !has_remote_peer;
            'fill_ddr4: for exp in 0..n_expert {
                for (il, layer_res) in ddr4_residents.iter_mut().enumerate() {
                    if local_full && remote_full {
                        break 'fill_ddr4;
                    }
                    let il_u32 = il as u32;
                    let want_remote = has_remote_peer && prefer_remote_ddr4_card(il, exp);
                    let uploaded = if let Some(p2p) = backing.nvme_p2p() {
                        p2p.read_fbxs_record_to_host(il_u32, exp, &mut rec_buf)
                            .map_err(Qwen3NextError::NvmeP2p)?;
                        if want_remote && !remote_full {
                            match engine
                                .try_upload_remote_prepacked_ddr4_expert(&rec_buf, h, moe_ff)
                                .map_err(Qwen3NextError::Fpga)?
                            {
                                Some(r) => Some(r),
                                None => {
                                    remote_full = true;
                                    if !local_full {
                                        let fallback = engine
                                            .try_upload_prepacked_ddr4_expert(&rec_buf, h, moe_ff)
                                            .map_err(Qwen3NextError::Fpga)?;
                                        if fallback.is_none() {
                                            local_full = true;
                                        }
                                        fallback
                                    } else {
                                        None
                                    }
                                }
                            }
                        } else if !local_full {
                            match engine
                                .try_upload_prepacked_ddr4_expert(&rec_buf, h, moe_ff)
                                .map_err(Qwen3NextError::Fpga)?
                            {
                                Some(r) => Some(r),
                                None => {
                                    local_full = true;
                                    if !remote_full {
                                        let fallback = engine
                                            .try_upload_remote_prepacked_ddr4_expert(
                                                &rec_buf, h, moe_ff,
                                            )
                                            .map_err(Qwen3NextError::Fpga)?;
                                        if fallback.is_none() {
                                            remote_full = true;
                                        }
                                        fallback
                                    } else {
                                        None
                                    }
                                }
                            }
                        } else if !remote_full {
                            let fallback = engine
                                .try_upload_remote_prepacked_ddr4_expert(&rec_buf, h, moe_ff)
                                .map_err(Qwen3NextError::Fpga)?;
                            if fallback.is_none() {
                                remote_full = true;
                            }
                            fallback
                        } else {
                            None
                        }
                    } else {
                        backing
                            .as_record_source()
                            .read_record(il_u32, exp, &mut rec_buf)
                            .map_err(|e| Qwen3NextError::Bank(e.to_string()))?;
                        decode_iq4_slice(&rec_buf[..gate_bytes], &mut gate_blks);
                        decode_iq4_slice(&rec_buf[gate_bytes..gate_bytes + up_bytes], &mut up_blks);
                        decode_iq4_slice(
                            &rec_buf[gate_bytes + up_bytes..gate_bytes + up_bytes + down_bytes],
                            &mut down_blks,
                        );
                        if want_remote && !remote_full {
                            match engine
                                .try_upload_remote_ddr4_expert(
                                    &gate_blks, &up_blks, &down_blks, h, moe_ff,
                                )
                                .map_err(Qwen3NextError::Fpga)?
                            {
                                Some(r) => Some(r),
                                None => {
                                    remote_full = true;
                                    if !local_full {
                                        let fallback = engine
                                            .try_upload_ddr4_expert(
                                                &gate_blks, &up_blks, &down_blks, h, moe_ff,
                                            )
                                            .map_err(Qwen3NextError::Fpga)?;
                                        if fallback.is_none() {
                                            local_full = true;
                                        }
                                        fallback
                                    } else {
                                        None
                                    }
                                }
                            }
                        } else if !local_full {
                            match engine
                                .try_upload_ddr4_expert(&gate_blks, &up_blks, &down_blks, h, moe_ff)
                                .map_err(Qwen3NextError::Fpga)?
                            {
                                Some(r) => Some(r),
                                None => {
                                    local_full = true;
                                    if !remote_full {
                                        let fallback = engine
                                            .try_upload_remote_ddr4_expert(
                                                &gate_blks, &up_blks, &down_blks, h, moe_ff,
                                            )
                                            .map_err(Qwen3NextError::Fpga)?;
                                        if fallback.is_none() {
                                            remote_full = true;
                                        }
                                        fallback
                                    } else {
                                        None
                                    }
                                }
                            }
                        } else if !remote_full {
                            let fallback = engine
                                .try_upload_remote_ddr4_expert(
                                    &gate_blks, &up_blks, &down_blks, h, moe_ff,
                                )
                                .map_err(Qwen3NextError::Fpga)?;
                            if fallback.is_none() {
                                remote_full = true;
                            }
                            fallback
                        } else {
                            None
                        }
                    };
                    let Some(res) = uploaded else {
                        break 'fill_ddr4;
                    };
                    match res.card() {
                        FpgaCardId::Local => local_ddr4_experts += 1,
                        FpgaCardId::RemotePeer => remote_ddr4_experts += 1,
                    }
                    layer_res[exp as usize] = Some(res);
                    total_ddr4_experts += 1;
                }
            }
            if let Some(p2p) = backing.nvme_p2p() {
                p2p.reset_stats();
            }
            compared = compared.max(1);

            let nb_gu = h / QK_K;
            let nb_dn = moe_ff / QK_K;
            let len_gu = burst_weight_byte_len(nb_gu, moe_ff)
                .map_err(|e| Qwen3NextError::Fpga(UramBarError::Format(e)))?;
            let len_dn = burst_weight_byte_len(nb_dn, h)
                .map_err(|e| Qwen3NextError::Fpga(UramBarError::Format(e)))?;
            let uram_payload_bytes = 2 * len_gu + len_dn;
            let (uram_gate, uram_up, uram_down) =
                if uram_payload_bytes <= URAM_STREAM_WEIGHT_BYTES && len_gu.is_multiple_of(4096) {
                    (
                        Some(
                            EngineWeightSlice::in_uram(0, moe_ff, nb_gu)
                                .map_err(Qwen3NextError::Fpga)?,
                        ),
                        Some(
                            EngineWeightSlice::in_uram(len_gu, moe_ff, nb_gu)
                                .map_err(Qwen3NextError::Fpga)?,
                        ),
                        Some(
                            EngineWeightSlice::in_uram(2 * len_gu, h, nb_dn)
                                .map_err(Qwen3NextError::Fpga)?,
                        ),
                    )
                } else {
                    (None, None, None)
                };

            // Each KU5P card (`~10 GB/s` DDR4/UltraRAM) runs up to `1` routed expert (`2` slices
            // in `gate+up`, `1` slice in `down`) per decode layer (`~160 us`), so a 2-card `100G`
            // pool runs up to `2` routed experts concurrently while the host CPU computes the
            // remaining `8` experts.
            const PER_CARD_EXPERTS_PER_STEP: usize = 1;
            if engine.queue_depth() < 2 * PER_CARD_EXPERTS_PER_STEP {
                return Err(Qwen3NextError::Bank(format!(
                    "FPGA descriptor queue depth {} is too small (need >= {})",
                    engine.queue_depth(),
                    2 * PER_CARD_EXPERTS_PER_STEP
                )));
            }
            if let Some(rem_qd) = engine.remote_queue_depth()
                && rem_qd < 2 * PER_CARD_EXPERTS_PER_STEP
            {
                return Err(Qwen3NextError::Bank(format!(
                    "remote 100G FPGA descriptor queue depth {rem_qd} is too small (need >= {})",
                    2 * PER_CARD_EXPERTS_PER_STEP
                )));
            }
            let zero_q8 = Q8KBlock::from_parts(0.0, [0; QK_K])
                .map_err(|_| Qwen3NextError::DimensionOverflow)?;
            Some(FpgaUramOffload {
                engine,
                ddr4_residents,
                local_ddr4_experts,
                remote_ddr4_experts,
                total_ddr4_experts,
                nvme_p2p: backing.nvme_p2p().cloned(),
                uram_gate,
                uram_up,
                uram_down,
                uram_payload_bytes,
                faulted: false,
                loc_gu_slices: Vec::with_capacity(2 * PER_CARD_EXPERTS_PER_STEP),
                rem_gu_slices: Vec::with_capacity(2 * PER_CARD_EXPERTS_PER_STEP),
                loc_dn_slices: Vec::with_capacity(PER_CARD_EXPERTS_PER_STEP),
                rem_dn_slices: Vec::with_capacity(PER_CARD_EXPERTS_PER_STEP),
                loc_gu_out: vec![0.0; 2 * PER_CARD_EXPERTS_PER_STEP * moe_ff],
                rem_gu_out: vec![0.0; 2 * PER_CARD_EXPERTS_PER_STEP * moe_ff],
                loc_hidden_f32: vec![0.0; PER_CARD_EXPERTS_PER_STEP * moe_ff],
                rem_hidden_f32: vec![0.0; PER_CARD_EXPERTS_PER_STEP * moe_ff],
                loc_hidden_q8k: vec![zero_q8; PER_CARD_EXPERTS_PER_STEP * nb_dn],
                rem_hidden_q8k: vec![zero_q8; PER_CARD_EXPERTS_PER_STEP * nb_dn],
                loc_down_out: vec![0.0; PER_CARD_EXPERTS_PER_STEP * h],
                rem_down_out: vec![0.0; PER_CARD_EXPERTS_PER_STEP * h],
            })
        } else {
            None
        };

        let zero_iq4 = Iq4XsBlock::from_parts(0, 0, [0; 4], [0; 128]);
        let (
            staged_gate_iq4,
            staged_up_iq4,
            staged_down_iq4,
            staged_gate_raw,
            staged_up_raw,
            staged_down_raw,
        ) = if is_iq4_xs {
            (
                vec![zero_iq4; MAX_MOE_BATCH_SLOTS * (gate_bytes / IQ4_XS_BLOCK_BYTES)],
                vec![zero_iq4; MAX_MOE_BATCH_SLOTS * (up_bytes / IQ4_XS_BLOCK_BYTES)],
                vec![zero_iq4; MAX_MOE_BATCH_SLOTS * (down_bytes / IQ4_XS_BLOCK_BYTES)],
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        } else {
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![0u8; MAX_MOE_BATCH_SLOTS * gate_bytes],
                vec![0u8; MAX_MOE_BATCH_SLOTS * up_bytes],
                vec![0u8; MAX_MOE_BATCH_SLOTS * down_bytes],
            )
        };

        Ok(BankedExperts {
            backing,
            bank,
            lookup: Lookup::with_capacity(n_expert),
            group_slots_cap,
            slots_summary,
            bank_bytes,
            compared,
            runs: 0,
            records_read: 0,
            lookups: 0,
            hits: 0,
            bytes_read: 0,
            is_iq4_xs,
            qtype,
            gate_bytes,
            up_bytes,
            down_bytes,
            fpga,
            staged_gate_iq4,
            staged_up_iq4,
            staged_down_iq4,
            staged_gate_raw,
            staged_up_raw,
            staged_down_raw,
        })
    }

    #[must_use]
    pub const fn trunk_config(&self) -> &ModelConfig {
        self.config.trunk()
    }

    #[must_use]
    pub fn compute_placement(&self) -> ComputePlacement {
        match &self.routed {
            RoutedExperts::Banked(b) if b.fpga.is_some() => ComputePlacement::Split,
            _ => ComputePlacement::SingleCpu,
        }
    }

    #[must_use]
    pub const fn profile(&self) -> Qwen3NextProfile {
        self.profile
    }

    pub fn set_profile_enabled(&mut self, enabled: bool) {
        self.profile_enabled = enabled;
    }

    pub fn reset_profile(&mut self) {
        self.profile = Qwen3NextProfile::default();
        if let RoutedExperts::Banked(b) = &mut self.routed {
            if let Some(p2p) = b.backing.nvme_p2p() {
                p2p.reset_stats();
            }
            if let Some(fpga) = &mut b.fpga {
                fpga.engine.reset_stats();
            }
        }
    }

    #[must_use]
    pub fn fpga_stats(&self) -> Option<Qwen3NextFpgaSummary> {
        let RoutedExperts::Banked(b) = &self.routed else {
            return None;
        };
        let fpga = b.fpga.as_ref()?;
        Some(Qwen3NextFpgaSummary {
            stats: fpga.engine.stats(),
            card_count: fpga.engine.card_count(),
            local_ddr4_experts: fpga.local_ddr4_experts,
            remote_ddr4_experts: fpga.remote_ddr4_experts,
            local_ddr4_bytes: fpga.engine.ddr4_used_bytes(),
            remote_ddr4_bytes: fpga.engine.remote_ddr4_used_bytes(),
            faulted: fpga.faulted,
        })
    }

    #[must_use]
    pub fn nvme_p2p_info(&self) -> Option<(&str, &str, NvmeP2pStats)> {
        let RoutedExperts::Banked(b) = &self.routed else {
            return None;
        };
        b.backing
            .nvme_p2p()
            .map(|p| (p.pci_bdf(), p.model_name(), p.stats()))
    }

    pub(crate) fn bank_stats(&self) -> Option<ExpertStoreStats> {
        let RoutedExperts::Banked(b) = &self.routed else {
            return None;
        };
        Some(ExpertStoreStats {
            layers: self.config.trunk().num_layers(),
            slots: b.slots_summary.clone(),
            bytes: b.bank_bytes,
            compared: b.compared,
            runs: b.runs,
            records_read: b.records_read,
            evictions: b.bank.evictions(),
            lookups: b.lookups,
            hits: b.hits,
            bytes_read: b.bytes_read,
            resident_records: b.bank.resident_records(),
            snapshot_restored_records: 0,
            snapshot_saves: 0,
            bank_parked_slots: b.bank.parked_slots(),
            valve_releases: 0,
            valve_rearms: 0,
        })
    }
}

impl DenseWeights {
    fn matrix_for_op(&self, op: ProjectionOp) -> Result<(&QNextMatrix, bool), ModelError> {
        let layer_of = |idx: LayerIndex| {
            self.layers
                .get(idx.get())
                .ok_or(ModelError::WeightProvider("layer index out of range"))
        };
        match op {
            ProjectionOp::OutputHead => {
                let m = self.output_head.as_ref().unwrap_or(&self.token_embd);
                Ok((m, true))
            }
            ProjectionOp::LinearAttnQkv(idx) => match &layer_of(idx)?.mixer {
                MixerWeights::Linear { qkv, .. } => Ok((qkv, false)),
                MixerWeights::Full { .. } => Err(ModelError::WeightProvider(
                    "LinearAttnQkv requested on full-attention layer",
                )),
            },
            ProjectionOp::LinearAttnZ(idx) => match &layer_of(idx)?.mixer {
                MixerWeights::Linear { z, .. } => Ok((z, false)),
                MixerWeights::Full { .. } => Err(ModelError::WeightProvider(
                    "LinearAttnZ requested on full-attention layer",
                )),
            },
            ProjectionOp::LinearAttnAlpha(idx) => match &layer_of(idx)?.mixer {
                MixerWeights::Linear { alpha, .. } => Ok((alpha, false)),
                MixerWeights::Full { .. } => Err(ModelError::WeightProvider(
                    "LinearAttnAlpha requested on full-attention layer",
                )),
            },
            ProjectionOp::LinearAttnBeta(idx) => match &layer_of(idx)?.mixer {
                MixerWeights::Linear { beta, .. } => Ok((beta, false)),
                MixerWeights::Full { .. } => Err(ModelError::WeightProvider(
                    "LinearAttnBeta requested on full-attention layer",
                )),
            },
            ProjectionOp::LinearAttnOut(idx) => match &layer_of(idx)?.mixer {
                MixerWeights::Linear { out, .. } => Ok((out, false)),
                MixerWeights::Full { .. } => Err(ModelError::WeightProvider(
                    "LinearAttnOut requested on full-attention layer",
                )),
            },
            ProjectionOp::FullAttnQ(idx) => match &layer_of(idx)?.mixer {
                MixerWeights::Full { q, .. } => Ok((q, false)),
                MixerWeights::Linear { .. } => Err(ModelError::WeightProvider(
                    "FullAttnQ requested on linear-attention layer",
                )),
            },
            ProjectionOp::FullAttnK(idx) => match &layer_of(idx)?.mixer {
                MixerWeights::Full { k, .. } => Ok((k, false)),
                MixerWeights::Linear { .. } => Err(ModelError::WeightProvider(
                    "FullAttnK requested on linear-attention layer",
                )),
            },
            ProjectionOp::FullAttnV(idx) => match &layer_of(idx)?.mixer {
                MixerWeights::Full { v, .. } => Ok((v, false)),
                MixerWeights::Linear { .. } => Err(ModelError::WeightProvider(
                    "FullAttnV requested on linear-attention layer",
                )),
            },
            ProjectionOp::FullAttnO(idx) => match &layer_of(idx)?.mixer {
                MixerWeights::Full { out, .. } => Ok((out, false)),
                MixerWeights::Linear { .. } => Err(ModelError::WeightProvider(
                    "FullAttnO requested on linear-attention layer",
                )),
            },
            ProjectionOp::FfnGate(_)
            | ProjectionOp::FfnUp(_)
            | ProjectionOp::FfnDown(_)
            | ProjectionOp::MtpEhProj
            | ProjectionOp::MtpAttnQ
            | ProjectionOp::MtpAttnK
            | ProjectionOp::MtpAttnV
            | ProjectionOp::MtpAttnO
            | ProjectionOp::MtpFfnGate
            | ProjectionOp::MtpFfnUp
            | ProjectionOp::MtpFfnDown
            | ProjectionOp::MtpOutputHead => Err(ModelError::WeightProvider(
                "dense FFN or MTP projection requested on qwen3next trunk",
            )),
        }
    }
}

fn decode_iq4_slice(raw: &[u8], out: &mut Vec<Iq4XsBlock>) {
    out.clear();
    out.reserve(raw.len() / IQ4_XS_BLOCK_BYTES);
    for chunk in raw.as_chunks::<IQ4_XS_BLOCK_BYTES>().0 {
        out.push(Iq4XsBlock::from_array(chunk));
    }
}

#[allow(clippy::too_many_arguments)]
fn build_csr_groups(
    top_ids: &[usize],
    k: usize,
    top_k: usize,
    unique_out: &mut Vec<usize>,
    offsets_out: &mut Vec<usize>,
    slots_out: &mut Vec<usize>,
    slot_cols_out: &mut Vec<u32>,
    slot_ids_u32_out: &mut Vec<u32>,
) {
    let total_slots = k * top_k;
    unique_out.clear();
    for &exp in &top_ids[..total_slots] {
        if !unique_out.contains(&exp) {
            unique_out.push(exp);
        }
    }
    unique_out.sort_unstable();
    offsets_out.clear();
    slots_out.clear();
    slot_cols_out.clear();
    slot_ids_u32_out.clear();
    offsets_out.push(0);
    for &u in unique_out.iter() {
        for (slot, &exp) in top_ids[..total_slots].iter().enumerate() {
            if exp == u {
                slots_out.push(slot);
                slot_cols_out.push((slot / top_k) as u32);
                slot_ids_u32_out.push(slot as u32);
            }
        }
        offsets_out.push(slots_out.len());
    }
}

fn swiglu_and_quantize_expert(
    gu_out: &[f32],
    moe_ff: usize,
    nb_ff: usize,
    hidden_f32: &mut [f32],
    hidden_q8k: &mut [Q8KBlock],
) -> Result<(), String> {
    let gate_out = &gu_out[..moe_ff];
    let up_out = &gu_out[moe_ff..2 * moe_ff];
    for r in 0..moe_ff {
        let v = silu(gate_out[r]) * up_out[r];
        if !v.is_finite() {
            return Err("non-finite SwiGLU intermediate on FPGA".to_owned());
        }
        hidden_f32[r] = v;
    }
    for sb in 0..nb_ff {
        hidden_q8k[sb] = Q8KBlock::quantize(&hidden_f32[sb * QK_K..(sb + 1) * QK_K])
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn execute_fpga_claimed_slots(
    fpga: &mut FpgaUramOffload,
    il_u32: u32,
    local_claimed: Option<FpgaClaimedSlot>,
    remote_claimed: Option<FpgaClaimedSlot>,
    q8k_in: &[Q8KBlock],
    nb_h: usize,
    nb_ff: usize,
    moe_ff: usize,
    h: usize,
) -> Result<(), String> {
    if local_claimed.is_none() && remote_claimed.is_none() {
        return Ok(());
    }
    let mut local_ddr4_hits = 0u64;
    let mut remote_ddr4_hits = 0u64;
    let mut p2p_streamed = 0u64;

    fpga.loc_gu_slices.clear();
    fpga.loc_dn_slices.clear();
    if let Some(loc) = local_claimed {
        match loc {
            FpgaClaimedSlot::Ddr4 { .. } => local_ddr4_hits = 1,
            FpgaClaimedSlot::P2pUram { expert, .. } => {
                let p2p = fpga
                    .nvme_p2p
                    .as_ref()
                    .ok_or_else(|| "P2P URAM slot claimed without NVMe controller".to_owned())?;
                p2p.stream_expert_to_bar4(
                    il_u32,
                    expert,
                    fpga.engine.bar4_bus_addr(),
                    0,
                    URAM_STREAM_WEIGHT_BYTES,
                )
                .map_err(|e| e.to_string())?;
                if fpga.uram_payload_bytes >= 4 {
                    fpga.engine
                        .fence_bar4_p2p_landing(fpga.uram_payload_bytes - 4)
                        .map_err(|e| e.to_string())?;
                }
                p2p_streamed = 1;
            }
        }
        let (g, u, d) = loc.slices();
        fpga.loc_gu_slices.push(g);
        fpga.loc_gu_slices.push(u);
        fpga.loc_dn_slices.push(d);
    }

    fpga.rem_gu_slices.clear();
    fpga.rem_dn_slices.clear();
    if let Some(rem) = remote_claimed {
        match rem {
            FpgaClaimedSlot::Ddr4 { .. } => remote_ddr4_hits = 1,
            FpgaClaimedSlot::P2pUram { .. } => {
                return Err("remote peer does not accept direct NVMe P2P URAM claims".to_owned());
            }
        }
        let (g, u, d) = rem.slices();
        fpga.rem_gu_slices.push(g);
        fpga.rem_gu_slices.push(u);
        fpga.rem_dn_slices.push(d);
    }

    let loc_act_gu: &[Q8KBlock] = if local_claimed.is_some() {
        &q8k_in[..nb_h]
    } else {
        &[]
    };
    let rem_act_gu: &[Q8KBlock] = if remote_claimed.is_some() {
        &q8k_in[..nb_h]
    } else {
        &[]
    };
    let loc_gu_dst: &mut [f32] = if local_claimed.is_some() {
        &mut fpga.loc_gu_out[..2 * moe_ff]
    } else {
        &mut []
    };
    let rem_gu_dst: &mut [f32] = if remote_claimed.is_some() {
        &mut fpga.rem_gu_out[..2 * moe_ff]
    } else {
        &mut []
    };
    fpga.engine
        .execute_dual_k1_slices(
            &fpga.loc_gu_slices,
            loc_act_gu,
            &fpga.rem_gu_slices,
            rem_act_gu,
            nb_h,
            false,
            loc_gu_dst,
            rem_gu_dst,
        )
        .map_err(|e| e.to_string())?;

    if local_claimed.is_some() {
        swiglu_and_quantize_expert(
            &fpga.loc_gu_out[..2 * moe_ff],
            moe_ff,
            nb_ff,
            &mut fpga.loc_hidden_f32[..moe_ff],
            &mut fpga.loc_hidden_q8k[..nb_ff],
        )?;
    }
    if remote_claimed.is_some() {
        swiglu_and_quantize_expert(
            &fpga.rem_gu_out[..2 * moe_ff],
            moe_ff,
            nb_ff,
            &mut fpga.rem_hidden_f32[..moe_ff],
            &mut fpga.rem_hidden_q8k[..nb_ff],
        )?;
    }

    let loc_act_dn: &[Q8KBlock] = if local_claimed.is_some() {
        &fpga.loc_hidden_q8k[..nb_ff]
    } else {
        &[]
    };
    let rem_act_dn: &[Q8KBlock] = if remote_claimed.is_some() {
        &fpga.rem_hidden_q8k[..nb_ff]
    } else {
        &[]
    };
    let loc_dn_dst: &mut [f32] = if local_claimed.is_some() {
        &mut fpga.loc_down_out[..h]
    } else {
        &mut []
    };
    let rem_dn_dst: &mut [f32] = if remote_claimed.is_some() {
        &mut fpga.rem_down_out[..h]
    } else {
        &mut []
    };
    fpga.engine
        .execute_dual_k1_slices(
            &fpga.loc_dn_slices,
            loc_act_dn,
            &fpga.rem_dn_slices,
            rem_act_dn,
            nb_ff,
            true,
            loc_dn_dst,
            rem_dn_dst,
        )
        .map_err(|e| e.to_string())?;

    if local_ddr4_hits > 0 {
        fpga.engine.increment_ddr4_expert_hits(local_ddr4_hits);
    }
    if remote_ddr4_hits > 0 {
        fpga.engine
            .increment_remote_ddr4_expert_hits(remote_ddr4_hits);
    }
    if p2p_streamed > 0 {
        fpga.engine.increment_uram_p2p_experts(p2p_streamed);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn stage_and_run_cpu_bank_subrun(
    backend: &mut CpuBackend,
    b: &mut BankedExperts,
    scratch: &mut MoeScratch,
    il_u32: u32,
    sub_in_f32: &[f32],
    c0: usize,
    sub_k: usize,
    top_k: usize,
    h: usize,
    moe_ff: usize,
    sub_out: &mut [f32],
) -> Result<(), ModelError> {
    let sub_slots = sub_k * top_k;
    let id_start = c0 * top_k;
    let id_end = (c0 + sub_k) * top_k;
    build_csr_groups(
        &scratch.top_ids[id_start..id_end],
        sub_k,
        top_k,
        &mut scratch.unique_experts,
        &mut scratch.group_offsets,
        &mut scratch.group_slots,
        &mut scratch.slot_cols,
        &mut scratch.slot_ids_u32,
    );
    let u_len = scratch.unique_experts.len();
    scratch.subrun_union_u32.clear();
    for &u in &scratch.unique_experts {
        scratch.subrun_union_u32.push(u as u32);
    }

    b.bank
        .lookup(
            &mut b.lookup,
            il_u32,
            RoutingKind::Applied,
            &scratch.subrun_union_u32,
        )
        .map_err(|_| ModelError::WeightProvider("StoreBank lookup failed"))?;
    let filled = b
        .bank
        .fill(b.backing.as_record_source(), &b.lookup)
        .map_err(|_| ModelError::WeightProvider("StoreBank fill failed"))?;
    b.runs += 1;
    b.records_read += filled.read as u64;
    b.lookups += u64::try_from(b.lookup.selected()).unwrap_or(u64::MAX);
    b.hits += u64::try_from(b.lookup.resident().len()).unwrap_or(u64::MAX);
    let record_bytes = b
        .bank
        .layout()
        .layer(il_u32)
        .map_or(0, StoreLayer::record_size);
    b.bytes_read = b.bytes_read.saturating_add(
        u64::try_from(filled.read)
            .unwrap_or(u64::MAX)
            .saturating_mul(record_bytes),
    );

    // Remap global expert IDs in `unique_experts` to compact `[0..u_len)` staging slots
    // (`slot_ids_u32` already holds the `0..sub_slots` CSR slot indices matching `group_slots`).
    let mut record_slices: Vec<&[u8]> = Vec::with_capacity(u_len);
    for &u in &scratch.unique_experts {
        let rec = b
            .bank
            .record(il_u32, u as u32)
            .map_err(|_| ModelError::WeightProvider("StoreBank record query failed"))?
            .ok_or(ModelError::WeightProvider(
                "StoreBank record missing after fill",
            ))?;
        record_slices.push(rec);
    }
    for (idx, u) in scratch.unique_experts.iter_mut().enumerate() {
        *u = idx;
    }

    let g_bytes = b.gate_bytes;
    let u_bytes = b.up_bytes;
    let d_bytes = b.down_bytes;

    if b.is_iq4_xs {
        let nb_h = h / QK_K;
        let nb_ff = moe_ff / QK_K;
        let g_blks_per_exp = moe_ff * nb_h;
        let d_blks_per_exp = h * nb_ff;

        // Decode `u_len` unique expert records into `Iq4XsBlock` staging in parallel across workers.
        {
            let gate_chunks: &mut [Iq4XsBlock] = &mut b.staged_gate_iq4[..u_len * g_blks_per_exp];
            let mut per_exp_gate: Vec<&mut [Iq4XsBlock]> =
                gate_chunks.chunks_exact_mut(g_blks_per_exp).collect();
            backend
                .for_each_mut(&mut per_exp_gate, &|i, dst| {
                    let src = &record_slices[i][..g_bytes];
                    for (blk_dst, chunk) in
                        dst.iter_mut().zip(src.as_chunks::<IQ4_XS_BLOCK_BYTES>().0)
                    {
                        *blk_dst = Iq4XsBlock::from_array(chunk);
                    }
                })
                .map_err(|_| ModelError::WeightProvider("parallel gate block staging failed"))?;
        }
        {
            let up_chunks: &mut [Iq4XsBlock] = &mut b.staged_up_iq4[..u_len * g_blks_per_exp];
            let mut per_exp_up: Vec<&mut [Iq4XsBlock]> =
                up_chunks.chunks_exact_mut(g_blks_per_exp).collect();
            backend
                .for_each_mut(&mut per_exp_up, &|i, dst| {
                    let src = &record_slices[i][g_bytes..g_bytes + u_bytes];
                    for (blk_dst, chunk) in
                        dst.iter_mut().zip(src.as_chunks::<IQ4_XS_BLOCK_BYTES>().0)
                    {
                        *blk_dst = Iq4XsBlock::from_array(chunk);
                    }
                })
                .map_err(|_| ModelError::WeightProvider("parallel up block staging failed"))?;
        }
        {
            let down_chunks: &mut [Iq4XsBlock] = &mut b.staged_down_iq4[..u_len * d_blks_per_exp];
            let mut per_exp_down: Vec<&mut [Iq4XsBlock]> =
                down_chunks.chunks_exact_mut(d_blks_per_exp).collect();
            backend
                .for_each_mut(&mut per_exp_down, &|i, dst| {
                    let src = &record_slices[i][g_bytes + u_bytes..g_bytes + u_bytes + d_bytes];
                    for (blk_dst, chunk) in
                        dst.iter_mut().zip(src.as_chunks::<IQ4_XS_BLOCK_BYTES>().0)
                    {
                        *blk_dst = Iq4XsBlock::from_array(chunk);
                    }
                })
                .map_err(|_| ModelError::WeightProvider("parallel down block staging failed"))?;
        }

        let gate_mat = MoeExpertMatrix::Iq4Xs {
            blocks: &b.staged_gate_iq4[..u_len * g_blks_per_exp],
            sb_per_row: nb_h,
        };
        let up_mat = MoeExpertMatrix::Iq4Xs {
            blocks: &b.staged_up_iq4[..u_len * g_blks_per_exp],
            sb_per_row: nb_h,
        };
        let down_mat = MoeExpertMatrix::Iq4Xs {
            blocks: &b.staged_down_iq4[..u_len * d_blks_per_exp],
            sb_per_row: nb_ff,
        };

        backend
            .execute_moe_batch_gate_up_swiglu(
                gate_mat,
                moe_ff,
                0,
                up_mat,
                moe_ff,
                0,
                h,
                moe_ff,
                0,
                u_len,
                sub_k,
                top_k,
                &scratch.unique_experts,
                &scratch.group_offsets,
                &scratch.group_slots,
                &scratch.slot_cols,
                sub_in_f32,
                Some(&scratch.q8k_moe_in[c0 * nb_h..(c0 + sub_k) * nb_h]),
                &mut scratch.moe_hidden[..sub_slots * moe_ff],
            )
            .map_err(|_| ModelError::WeightProvider("CPU banked MoE gate+up failed"))?;

        let hid_q8k = backend
            .quantize_q8k_columns(
                &scratch.moe_hidden[..sub_slots * moe_ff],
                moe_ff,
                sub_slots,
                nb_ff,
                &mut scratch.q8k_moe_hidden[..sub_slots * nb_ff],
            )
            .map_err(|_| ModelError::WeightProvider("MoE intermediate Q8_K quantize failed"))?;

        backend
            .execute_moe_batch_down_weighted_sum(
                down_mat,
                moe_ff,
                h,
                u_len,
                sub_k,
                top_k,
                &scratch.unique_experts,
                &scratch.group_offsets,
                &scratch.group_slots,
                &scratch.slot_ids_u32[..sub_slots],
                &scratch.top_weights[id_start..id_end],
                &scratch.moe_hidden[..sub_slots * moe_ff],
                Some(hid_q8k),
                sub_out,
            )
            .map_err(|_| ModelError::WeightProvider("CPU banked MoE down failed"))?;
    } else {
        for (i, rec) in record_slices.iter().enumerate() {
            b.staged_gate_raw[i * g_bytes..(i + 1) * g_bytes].copy_from_slice(&rec[..g_bytes]);
            b.staged_up_raw[i * u_bytes..(i + 1) * u_bytes]
                .copy_from_slice(&rec[g_bytes..g_bytes + u_bytes]);
            b.staged_down_raw[i * d_bytes..(i + 1) * d_bytes]
                .copy_from_slice(&rec[g_bytes + u_bytes..g_bytes + u_bytes + d_bytes]);
        }
        let rb_gu = g_bytes / moe_ff;
        let rb_dn = d_bytes / h;
        let gate_mat = MoeExpertMatrix::Mixed {
            qtype: b.qtype,
            raw: &b.staged_gate_raw[..u_len * g_bytes],
            row_bytes: rb_gu,
        };
        let up_mat = MoeExpertMatrix::Mixed {
            qtype: b.qtype,
            raw: &b.staged_up_raw[..u_len * u_bytes],
            row_bytes: rb_gu,
        };
        let down_mat = MoeExpertMatrix::Mixed {
            qtype: b.qtype,
            raw: &b.staged_down_raw[..u_len * d_bytes],
            row_bytes: rb_dn,
        };

        backend
            .execute_moe_batch_gate_up_swiglu(
                gate_mat,
                moe_ff,
                0,
                up_mat,
                moe_ff,
                0,
                h,
                moe_ff,
                0,
                u_len,
                sub_k,
                top_k,
                &scratch.unique_experts,
                &scratch.group_offsets,
                &scratch.group_slots,
                &scratch.slot_cols,
                sub_in_f32,
                None,
                &mut scratch.moe_hidden[..sub_slots * moe_ff],
            )
            .map_err(|_| ModelError::WeightProvider("CPU banked mixed MoE gate+up failed"))?;

        backend
            .execute_moe_batch_down_weighted_sum(
                down_mat,
                moe_ff,
                h,
                u_len,
                sub_k,
                top_k,
                &scratch.unique_experts,
                &scratch.group_offsets,
                &scratch.group_slots,
                &scratch.slot_ids_u32[..sub_slots],
                &scratch.top_weights[id_start..id_end],
                &scratch.moe_hidden[..sub_slots * moe_ff],
                None,
                sub_out,
            )
            .map_err(|_| ModelError::WeightProvider("CPU banked mixed MoE down failed"))?;
    }
    Ok(())
}

/// Evaluates `K = 1` decode MoE layer concurrently across `UramBarEngine` (up to `1` local DDR4 /
/// NVMe-P2P `BAR4` UltraRAM expert on Card #0 + up to `1` `100G` QSFP28 remote DDR4 expert on
/// Card #1) and `CpuBackend` (`StoreBank`), reducing all `top_k` expert outputs in exact router
/// slot order `0..top_k` for **0-bit difference** against CPU-only execution.
#[allow(clippy::too_many_arguments)]
fn execute_k1_hybrid_fpga_cpu(
    backend: &mut CpuBackend,
    b: &mut BankedExperts,
    scratch: &mut MoeScratch,
    il: usize,
    normed_in: &[f32],
    h: usize,
    moe_ff: usize,
    top_k: usize,
    ffn_out: &mut [f32],
) -> Result<u64, ModelError> {
    let il_u32 = il as u32;
    let nb_h = h / QK_K;
    let nb_ff = moe_ff / QK_K;

    let (local_claimed, remote_claimed) = match b.fpga.as_ref() {
        Some(fpga) if !fpga.faulted => {
            let p2p_slices = fpga
                .nvme_p2p
                .as_ref()
                .and_then(|_| fpga.uram_gate.zip(fpga.uram_up).zip(fpga.uram_down))
                .map(|((g, u), d)| (g, u, d));
            select_dual_card_claimed_slots(
                &scratch.top_ids[..top_k],
                &fpga.ddr4_residents[il],
                p2p_slices,
                |exp_u32| {
                    b.bank
                        .expert_bank()
                        .resident_slot(il_u32, exp_u32)
                        .ok()
                        .flatten()
                        .is_none()
                },
            )
        }
        _ => (None, None),
    };

    if local_claimed.is_none() && remote_claimed.is_none() {
        stage_and_run_cpu_bank_subrun(
            backend, b, scratch, il_u32, normed_in, 0, 1, top_k, h, moe_ff, ffn_out,
        )?;
        return Ok(0);
    }

    // Disjoint split of `b`: `b.fpga` runs in a scoped background thread (driving both Card #0
    // and Card #1 concurrently over `100G` QSFP28 when linked) while `b.bank` + `b.backing` +
    // `backend` run the remaining `top_k - claimed` slots on the host P-cores!
    let BankedExperts {
        backing,
        bank,
        lookup,
        runs,
        records_read,
        lookups,
        hits,
        bytes_read,
        gate_bytes,
        up_bytes,
        down_bytes,
        fpga: fpga_opt,
        staged_gate_iq4,
        staged_up_iq4,
        staged_down_iq4,
        ..
    } = b;
    let Some(fpga) = fpga_opt.as_mut() else {
        return Err(ModelError::InternalInvariant);
    };

    let is_fpga_slot = |s: usize| {
        local_claimed.is_some_and(|c| c.slot() == s)
            || remote_claimed.is_some_and(|c| c.slot() == s)
    };
    let cpu_slots: Vec<usize> = (0..top_k).filter(|&s| !is_fpga_slot(s)).collect();
    let q8k_in_copy = scratch.q8k_moe_in[..nb_h].to_vec();

    let mut fpga_wait_ns = 0u64;
    let fpga_outcome: (Result<(), ModelError>, Result<(), String>) = std::thread::scope(|scope| {
        let fpga_ref = &mut *fpga;
        let q8k_ref = &q8k_in_copy;
        let fpga_handle = scope.spawn(move || {
            execute_fpga_claimed_slots(
                fpga_ref,
                il_u32,
                local_claimed,
                remote_claimed,
                q8k_ref,
                nb_h,
                nb_ff,
                moe_ff,
                h,
            )
        });

        // Concurrently compute all `cpu_slots` on the host P-core worker pool into
        // `scratch.slot_down_out[slot * h .. (slot + 1) * h]`:
        let cpu_res: Result<(), ModelError> = (|| {
            if cpu_slots.is_empty() {
                return Ok(());
            }
            scratch.unique_experts.clear();
            scratch.subrun_union_u32.clear();
            for &s in &cpu_slots {
                let exp = scratch.top_ids[s];
                if !scratch.unique_experts.contains(&exp) {
                    scratch.unique_experts.push(exp);
                }
            }
            scratch.unique_experts.sort_unstable();
            for &u in &scratch.unique_experts {
                scratch.subrun_union_u32.push(u as u32);
            }

            bank.lookup(
                lookup,
                il_u32,
                RoutingKind::Applied,
                &scratch.subrun_union_u32,
            )
            .map_err(|_| ModelError::WeightProvider("StoreBank lookup failed"))?;
            let filled = bank
                .fill(backing.as_record_source(), lookup)
                .map_err(|_| ModelError::WeightProvider("StoreBank fill failed"))?;
            *runs += 1;
            *records_read += filled.read as u64;
            *lookups += u64::try_from(lookup.selected()).unwrap_or(u64::MAX);
            *hits += u64::try_from(lookup.resident().len()).unwrap_or(u64::MAX);
            let record_bytes = bank
                .layout()
                .layer(il_u32)
                .map_or(0, StoreLayer::record_size);
            *bytes_read = bytes_read.saturating_add(
                u64::try_from(filled.read)
                    .unwrap_or(u64::MAX)
                    .saturating_mul(record_bytes),
            );

            let u_len = scratch.unique_experts.len();
            let mut record_slices: Vec<&[u8]> = Vec::with_capacity(u_len);
            for &u in &scratch.unique_experts {
                let rec = bank
                    .record(il_u32, u as u32)
                    .map_err(|_| ModelError::WeightProvider("StoreBank record query failed"))?
                    .ok_or(ModelError::WeightProvider(
                        "StoreBank record missing after fill",
                    ))?;
                record_slices.push(rec);
            }

            let g_blks = moe_ff * nb_h;
            let d_blks = h * nb_ff;
            let g_b = *gate_bytes;
            let u_b = *up_bytes;
            let d_b = *down_bytes;
            {
                let mut per_g: Vec<&mut [Iq4XsBlock]> = staged_gate_iq4[..u_len * g_blks]
                    .chunks_exact_mut(g_blks)
                    .collect();
                backend
                    .for_each_mut(&mut per_g, &|i, dst| {
                        for (bd, ch) in dst
                            .iter_mut()
                            .zip(record_slices[i][..g_b].as_chunks::<IQ4_XS_BLOCK_BYTES>().0)
                        {
                            *bd = Iq4XsBlock::from_array(ch);
                        }
                    })
                    .map_err(|_| ModelError::WeightProvider("CPU gate staging failed"))?;
            }
            {
                let mut per_u: Vec<&mut [Iq4XsBlock]> = staged_up_iq4[..u_len * g_blks]
                    .chunks_exact_mut(g_blks)
                    .collect();
                backend
                    .for_each_mut(&mut per_u, &|i, dst| {
                        for (bd, ch) in dst.iter_mut().zip(
                            record_slices[i][g_b..g_b + u_b]
                                .as_chunks::<IQ4_XS_BLOCK_BYTES>()
                                .0,
                        ) {
                            *bd = Iq4XsBlock::from_array(ch);
                        }
                    })
                    .map_err(|_| ModelError::WeightProvider("CPU up staging failed"))?;
            }
            {
                let mut per_d: Vec<&mut [Iq4XsBlock]> = staged_down_iq4[..u_len * d_blks]
                    .chunks_exact_mut(d_blks)
                    .collect();
                backend
                    .for_each_mut(&mut per_d, &|i, dst| {
                        for (bd, ch) in dst.iter_mut().zip(
                            record_slices[i][g_b + u_b..g_b + u_b + d_b]
                                .as_chunks::<IQ4_XS_BLOCK_BYTES>()
                                .0,
                        ) {
                            *bd = Iq4XsBlock::from_array(ch);
                        }
                    })
                    .map_err(|_| ModelError::WeightProvider("CPU down staging failed"))?;
            }

            let local_indices: Vec<usize> = cpu_slots
                .iter()
                .map(|&s| {
                    scratch
                        .unique_experts
                        .binary_search(&scratch.top_ids[s])
                        .unwrap_or(0)
                })
                .collect();
            let n_cpu = cpu_slots.len();
            backend
                .execute_moe_gate_up_swiglu(
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &staged_gate_iq4[..u_len * g_blks],
                        sb_per_row: nb_h,
                    },
                    moe_ff,
                    0,
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &staged_up_iq4[..u_len * g_blks],
                        sb_per_row: nb_h,
                    },
                    moe_ff,
                    0,
                    h,
                    moe_ff,
                    u_len,
                    &local_indices,
                    normed_in,
                    Some(&q8k_in_copy[..nb_h]),
                    &mut scratch.moe_hidden[..n_cpu * moe_ff],
                )
                .map_err(|_| ModelError::WeightProvider("CPU hybrid gate+up failed"))?;

            let hid_q8 = backend
                .quantize_q8k_columns(
                    &scratch.moe_hidden[..n_cpu * moe_ff],
                    moe_ff,
                    n_cpu,
                    nb_ff,
                    &mut scratch.q8k_moe_hidden[..n_cpu * nb_ff],
                )
                .map_err(|_| ModelError::WeightProvider("CPU hybrid Q8_K quantize failed"))?;

            let one_col = ColumnBatch::new(1).map_err(|_| ModelError::InternalInvariant)?;
            for (ci, &slot) in cpu_slots.iter().enumerate() {
                let loc = local_indices[ci];
                let d_slice = &staged_down_iq4[loc * d_blks..(loc + 1) * d_blks];
                let h_q8 = &hid_q8[ci * nb_ff..(ci + 1) * nb_ff];
                backend
                    .execute_iq4_xs_direct(
                        d_slice,
                        h_q8,
                        nb_ff,
                        h,
                        one_col,
                        &mut scratch.slot_down_out[slot * h..(slot + 1) * h],
                    )
                    .map_err(|_| ModelError::WeightProvider("CPU hybrid down failed"))?;
            }
            Ok(())
        })();

        let t_wait = Instant::now();
        let fpga_joined = fpga_handle
            .join()
            .unwrap_or_else(|_| Err("FPGA scoped thread panicked".to_owned()));
        fpga_wait_ns = t_wait.elapsed().as_nanos() as u64;
        (cpu_res, fpga_joined)
    });

    if let Err(why) = fpga_outcome.1 {
        fpga.faulted = true;
        eprintln!("warning: FPGA BAR4 UltraRAM MoE batch faulted ({why}); latching CPU fallback");
        fpga_outcome.0?;
        stage_and_run_cpu_bank_subrun(
            backend, b, scratch, il_u32, normed_in, 0, 1, top_k, h, moe_ff, ffn_out,
        )?;
        return Ok(fpga_wait_ns);
    }
    fpga_outcome.0?;

    if let Some(loc) = local_claimed {
        let slot = loc.slot();
        scratch.slot_down_out[slot * h..(slot + 1) * h].copy_from_slice(&fpga.loc_down_out[..h]);
    }
    if let Some(rem) = remote_claimed {
        let slot = rem.slot();
        scratch.slot_down_out[slot * h..(slot + 1) * h].copy_from_slice(&fpga.rem_down_out[..h]);
    }
    for (row, dst) in ffn_out.iter_mut().enumerate().take(h) {
        let mut acc = 0.0_f32;
        for slot in 0..top_k {
            acc += scratch.top_weights[slot] * scratch.slot_down_out[slot * h + row];
        }
        if !acc.is_finite() {
            return Err(ModelError::WeightProvider(
                "non-finite MoE down weighted sum",
            ));
        }
        *dst = acc;
    }
    Ok(fpga_wait_ns)
}

impl Qwen35Weights for Qwen3NextGgufModel {
    fn has_accel_state(&self) -> bool {
        false
    }

    fn norm_convention(&self) -> RmsNormConvention {
        RmsNormConvention::Effective
    }

    fn gdn_decay_convention(&self) -> GdnDecayConvention {
        GdnDecayConvention::NegExpA
    }

    fn gdn_head_mapping(&self) -> GdnHeadMapping {
        GdnHeadMapping::Grouped
    }

    fn embed_token(&mut self, token_id: u32, out: &mut [f32]) -> Result<(), ModelError> {
        self.dense
            .token_embd
            .dequantize_row_into(token_id as usize, out)
    }

    fn project_linear(
        &mut self,
        op: ProjectionOp,
        columns: ColumnBatch,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), ModelError> {
        let t0 = self.profile_enabled.then(Instant::now);
        let (mat, is_lm_head) = self.dense.matrix_for_op(op)?;
        mat.execute(
            &mut self.backend,
            &mut self.scratch.q8k_proj,
            columns,
            input,
            output,
        )?;
        if let Some(t) = t0 {
            let dt = t.elapsed().as_nanos() as u64;
            if is_lm_head {
                self.profile.lm_head_ns += dt;
            } else {
                self.profile.linear_proj_ns += dt;
            }
        }
        Ok(())
    }

    fn attn_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError> {
        Ok(&self
            .dense
            .layers
            .get(layer.get())
            .ok_or(ModelError::WeightProvider("layer index out of range"))?
            .attn_norm)
    }

    fn post_attn_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError> {
        Ok(&self
            .dense
            .layers
            .get(layer.get())
            .ok_or(ModelError::WeightProvider("layer index out of range"))?
            .post_attn_norm)
    }

    fn q_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError> {
        match &self
            .dense
            .layers
            .get(layer.get())
            .ok_or(ModelError::WeightProvider("layer index out of range"))?
            .mixer
        {
            MixerWeights::Full { q_norm, .. } => Ok(q_norm),
            MixerWeights::Linear { .. } => Err(ModelError::WeightProvider(
                "q_norm requested on linear-attention layer",
            )),
        }
    }

    fn k_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError> {
        match &self
            .dense
            .layers
            .get(layer.get())
            .ok_or(ModelError::WeightProvider("layer index out of range"))?
            .mixer
        {
            MixerWeights::Full { k_norm, .. } => Ok(k_norm),
            MixerWeights::Linear { .. } => Err(ModelError::WeightProvider(
                "k_norm requested on linear-attention layer",
            )),
        }
    }

    fn gdn_conv_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError> {
        match &self
            .dense
            .layers
            .get(layer.get())
            .ok_or(ModelError::WeightProvider("layer index out of range"))?
            .mixer
        {
            MixerWeights::Linear { conv1d, .. } => Ok(conv1d),
            MixerWeights::Full { .. } => Err(ModelError::WeightProvider(
                "gdn_conv_weight requested on full-attention layer",
            )),
        }
    }

    fn gdn_a_param(&self, layer: LayerIndex) -> Result<&[f32], ModelError> {
        match &self
            .dense
            .layers
            .get(layer.get())
            .ok_or(ModelError::WeightProvider("layer index out of range"))?
            .mixer
        {
            MixerWeights::Linear { ssm_a, .. } => Ok(ssm_a),
            MixerWeights::Full { .. } => Err(ModelError::WeightProvider(
                "gdn_a_param requested on full-attention layer",
            )),
        }
    }

    fn gdn_dt_bias(&self, layer: LayerIndex) -> Result<&[f32], ModelError> {
        match &self
            .dense
            .layers
            .get(layer.get())
            .ok_or(ModelError::WeightProvider("layer index out of range"))?
            .mixer
        {
            MixerWeights::Linear { dt_bias, .. } => Ok(dt_bias),
            MixerWeights::Full { .. } => Err(ModelError::WeightProvider(
                "gdn_dt_bias requested on full-attention layer",
            )),
        }
    }

    fn gdn_norm_weight(&self, layer: LayerIndex) -> Result<&[f32], ModelError> {
        match &self
            .dense
            .layers
            .get(layer.get())
            .ok_or(ModelError::WeightProvider("layer index out of range"))?
            .mixer
        {
            MixerWeights::Linear { ssm_norm, .. } => Ok(ssm_norm),
            MixerWeights::Full { .. } => Err(ModelError::WeightProvider(
                "gdn_norm_weight requested on full-attention layer",
            )),
        }
    }

    fn output_norm_weight(&self) -> Result<&[f32], ModelError> {
        Ok(&self.dense.output_norm)
    }

    fn mtp_enorm_weight(&self) -> Result<&[f32], ModelError> {
        Err(ModelError::MtpNotConfigured)
    }
    fn mtp_hnorm_weight(&self) -> Result<&[f32], ModelError> {
        Err(ModelError::MtpNotConfigured)
    }
    fn mtp_attn_norm_weight(&self) -> Result<&[f32], ModelError> {
        Err(ModelError::MtpNotConfigured)
    }
    fn mtp_post_attn_norm_weight(&self) -> Result<&[f32], ModelError> {
        Err(ModelError::MtpNotConfigured)
    }
    fn mtp_q_norm_weight(&self) -> Result<&[f32], ModelError> {
        Err(ModelError::MtpNotConfigured)
    }
    fn mtp_k_norm_weight(&self) -> Result<&[f32], ModelError> {
        Err(ModelError::MtpNotConfigured)
    }
    fn mtp_shared_head_norm_weight(&self) -> Result<&[f32], ModelError> {
        Err(ModelError::MtpNotConfigured)
    }

    fn try_host_gdn_columns(
        &mut self,
        layer: LayerIndex,
        step: GdnHostStep<'_>,
    ) -> Result<bool, ModelError> {
        let t0 = self.profile_enabled.then(Instant::now);
        let lw = self
            .dense
            .layers
            .get(layer.get())
            .ok_or(ModelError::WeightProvider("layer index out of range"))?;
        let MixerWeights::Linear {
            conv1d,
            ssm_a,
            dt_bias,
            ssm_norm,
            ..
        } = &lw.mixer
        else {
            return Err(ModelError::WeightProvider(
                "GDN step requested on full-attention layer",
            ));
        };
        let mut job = step.into_job(conv1d, ssm_a, dt_bias, ssm_norm);
        self.backend.execute_gdn_columns(&mut job)?;
        if let Some(t) = t0 {
            self.profile.gdn_ns += t.elapsed().as_nanos() as u64;
        }
        Ok(true)
    }

    fn try_host_gqa_decode(
        &mut self,
        spec: AttentionSpec,
        q_normed: &[f32],
        gate: Option<&[f32]>,
        kv_view: KvCacheView<'_>,
        out: &mut [f32],
    ) -> Result<bool, ModelError> {
        if !self.backend.supports_gqa_decode(spec, kv_view.precision()) {
            return Ok(false);
        }
        let t0 = self.profile_enabled.then(Instant::now);
        self.backend
            .execute_gqa_decode_step(spec, q_normed, gate, kv_view, out)
            .map_err(|_| ModelError::WeightProvider("host GQA decode step failed"))?;
        if let Some(t) = t0 {
            self.profile.gqa_ns += t.elapsed().as_nanos() as u64;
        }
        Ok(true)
    }

    fn try_custom_ffn(
        &mut self,
        layer: LayerIndex,
        columns: ColumnBatch,
        normed_in: &[f32],
        ffn_out: &mut [f32],
    ) -> Result<bool, ModelError> {
        let il = layer.get();
        let k = columns.get();
        let h = self.config.trunk().hidden_size();
        let n_exp = self.config.num_experts();
        let top_k = self.config.num_experts_per_tok();
        let moe_ff = self.config.moe_intermediate_size();
        let shexp_ff = self.config.shared_expert_intermediate_size();

        if normed_in.len() != k * h || ffn_out.len() != k * h {
            return Err(ModelError::WeightProvider(
                "custom MoE FFN input/output slice length mismatch",
            ));
        }

        let lw = self
            .dense
            .layers
            .get(il)
            .ok_or(ModelError::WeightProvider("layer index out of range"))?;

        // 1. Router projection + FP32 normalized softmax top-k selection:
        let t_router = self.profile_enabled.then(Instant::now);
        lw.router.execute(
            &mut self.backend,
            &mut self.scratch.q8k_proj,
            columns,
            normed_in,
            &mut self.scratch.router_logits[..k * n_exp],
        )?;
        for c in 0..k {
            moe_route_top_k(
                &self.scratch.router_logits[c * n_exp..(c + 1) * n_exp],
                top_k,
                &mut self.scratch.top_ids[c * top_k..(c + 1) * top_k],
                &mut self.scratch.top_weights[c * top_k..(c + 1) * top_k],
            )
            .map_err(|_| ModelError::WeightProvider("MoE top-k routing failed"))?;
        }
        if let Some(t) = t_router {
            self.profile.moe_router_ns += t.elapsed().as_nanos() as u64;
        }

        // 2. Routed experts (`top_k` of `n_exp`):
        let t_routed = self.profile_enabled.then(Instant::now);
        let max_cols_per_subrun = (MAX_MOE_BATCH_SLOTS / top_k.max(1)).max(1);
        match &mut self.routed {
            RoutedExperts::InRam(all_layers) => {
                let le = all_layers
                    .get(il)
                    .ok_or(ModelError::WeightProvider("layer index out of range"))?;
                let use_q8 = le.gate.is_iq4_xs()
                    && le.up.is_iq4_xs()
                    && le.down.is_iq4_xs()
                    && h.is_multiple_of(QK_K)
                    && moe_ff.is_multiple_of(QK_K);
                let nb_h = h / QK_K;
                let nb_ff = moe_ff / QK_K;
                if use_q8 {
                    self.backend
                        .quantize_q8k_columns(
                            normed_in,
                            h,
                            k,
                            nb_h,
                            &mut self.scratch.q8k_moe_in[..k * nb_h],
                        )
                        .map_err(|_| {
                            ModelError::WeightProvider("MoE input Q8_K quantize failed")
                        })?;
                }

                let mut c0 = 0usize;
                while c0 < k {
                    let sub_k = (k - c0).min(max_cols_per_subrun);
                    let sub_slots = sub_k * top_k;
                    build_csr_groups(
                        &self.scratch.top_ids[c0 * top_k..(c0 + sub_k) * top_k],
                        sub_k,
                        top_k,
                        &mut self.scratch.unique_experts,
                        &mut self.scratch.group_offsets,
                        &mut self.scratch.group_slots,
                        &mut self.scratch.slot_cols,
                        &mut self.scratch.slot_ids_u32,
                    );
                    let q8_in_slice =
                        use_q8.then(|| &self.scratch.q8k_moe_in[c0 * nb_h..(c0 + sub_k) * nb_h]);
                    self.backend
                        .execute_moe_batch_gate_up_swiglu(
                            le.gate.as_moe_matrix(),
                            moe_ff,
                            0,
                            le.up.as_moe_matrix(),
                            moe_ff,
                            0,
                            h,
                            moe_ff,
                            0,
                            n_exp,
                            sub_k,
                            top_k,
                            &self.scratch.unique_experts,
                            &self.scratch.group_offsets,
                            &self.scratch.group_slots,
                            &self.scratch.slot_cols,
                            &normed_in[c0 * h..(c0 + sub_k) * h],
                            q8_in_slice,
                            &mut self.scratch.moe_hidden[..sub_slots * moe_ff],
                        )
                        .map_err(|_| ModelError::WeightProvider("in-RAM MoE gate+up failed"))?;

                    let q8_hid_slice = if use_q8 {
                        Some(
                            self.backend
                                .quantize_q8k_columns(
                                    &self.scratch.moe_hidden[..sub_slots * moe_ff],
                                    moe_ff,
                                    sub_slots,
                                    nb_ff,
                                    &mut self.scratch.q8k_moe_hidden[..sub_slots * nb_ff],
                                )
                                .map_err(|_| {
                                    ModelError::WeightProvider("MoE hidden Q8_K quantize failed")
                                })?,
                        )
                    } else {
                        None
                    };

                    self.backend
                        .execute_moe_batch_down_weighted_sum(
                            le.down.as_moe_matrix(),
                            moe_ff,
                            h,
                            n_exp,
                            sub_k,
                            top_k,
                            &self.scratch.unique_experts,
                            &self.scratch.group_offsets,
                            &self.scratch.group_slots,
                            &self.scratch.slot_ids_u32[..sub_slots],
                            &self.scratch.top_weights[c0 * top_k..(c0 + sub_k) * top_k],
                            &self.scratch.moe_hidden[..sub_slots * moe_ff],
                            q8_hid_slice,
                            &mut ffn_out[c0 * h..(c0 + sub_k) * h],
                        )
                        .map_err(|_| ModelError::WeightProvider("in-RAM MoE down failed"))?;
                    c0 += sub_k;
                }
            }
            RoutedExperts::Banked(b) => {
                let nb_h = h / QK_K;
                if b.is_iq4_xs {
                    self.backend
                        .quantize_q8k_columns(
                            normed_in,
                            h,
                            k,
                            nb_h,
                            &mut self.scratch.q8k_moe_in[..k * nb_h],
                        )
                        .map_err(|_| {
                            ModelError::WeightProvider("MoE input Q8_K quantize failed")
                        })?;
                }
                if k == 1 && b.is_iq4_xs && b.fpga.is_some() {
                    let wait_ns = execute_k1_hybrid_fpga_cpu(
                        &mut self.backend,
                        b,
                        &mut self.scratch,
                        il,
                        normed_in,
                        h,
                        moe_ff,
                        top_k,
                        ffn_out,
                    )?;
                    if self.profile_enabled {
                        self.profile.fpga_wait_ns += wait_ns;
                    }
                } else {
                    let slot_cap = (b.group_slots_cap[il] as usize).max(top_k);
                    let mut c0 = 0usize;
                    while c0 < k {
                        // Greedily pack columns into a sub-run whose union of distinct experts
                        // fits in `slot_cap` and `<= max_cols_per_subrun`.
                        let mut sub_k = 1usize;
                        self.scratch.subrun_union_u32.clear();
                        for &e in &self.scratch.top_ids[c0 * top_k..(c0 + 1) * top_k] {
                            let eu = e as u32;
                            if !self.scratch.subrun_union_u32.contains(&eu) {
                                self.scratch.subrun_union_u32.push(eu);
                            }
                        }
                        while c0 + sub_k < k && sub_k < max_cols_per_subrun {
                            let next_col = c0 + sub_k;
                            let mut added = 0usize;
                            let next_slice =
                                &self.scratch.top_ids[next_col * top_k..(next_col + 1) * top_k];
                            for (idx, &e) in next_slice.iter().enumerate() {
                                let eu = e as u32;
                                if !self.scratch.subrun_union_u32.contains(&eu)
                                    && !next_slice[..idx].contains(&e)
                                {
                                    added += 1;
                                }
                            }
                            if self.scratch.subrun_union_u32.len() + added > slot_cap {
                                break;
                            }
                            for &e in next_slice {
                                let eu = e as u32;
                                if !self.scratch.subrun_union_u32.contains(&eu) {
                                    self.scratch.subrun_union_u32.push(eu);
                                }
                            }
                            sub_k += 1;
                        }

                        stage_and_run_cpu_bank_subrun(
                            &mut self.backend,
                            b,
                            &mut self.scratch,
                            il as u32,
                            &normed_in[c0 * h..(c0 + sub_k) * h],
                            c0,
                            sub_k,
                            top_k,
                            h,
                            moe_ff,
                            &mut ffn_out[c0 * h..(c0 + sub_k) * h],
                        )?;
                        c0 += sub_k;
                    }
                }
            }
        }
        if let Some(t) = t_routed {
            self.profile.moe_routed_ns += t.elapsed().as_nanos() as u64;
        }

        // 3. Sigmoid-gated Shared Expert (`ffn_out += SwiGLU(normed_in) * sigmoid(gate_inp)`):
        let t_shared = self.profile_enabled.then(Instant::now);
        lw.shexp_gate.execute(
            &mut self.backend,
            &mut self.scratch.q8k_proj,
            columns,
            normed_in,
            &mut self.scratch.shexp_gate_buf[..k * shexp_ff],
        )?;
        lw.shexp_up.execute(
            &mut self.backend,
            &mut self.scratch.q8k_proj,
            columns,
            normed_in,
            &mut self.scratch.shexp_up_buf[..k * shexp_ff],
        )?;
        for idx in 0..(k * shexp_ff) {
            let v = silu(self.scratch.shexp_gate_buf[idx]) * self.scratch.shexp_up_buf[idx];
            if !v.is_finite() {
                return Err(ModelError::WeightProvider(
                    "non-finite shared-expert SwiGLU value",
                ));
            }
            self.scratch.shexp_hidden_buf[idx] = v;
        }
        lw.shexp_down.execute(
            &mut self.backend,
            &mut self.scratch.q8k_proj,
            columns,
            &self.scratch.shexp_hidden_buf[..k * shexp_ff],
            &mut self.scratch.shexp_down_buf[..k * h],
        )?;
        lw.shexp_gate_inp.execute(
            &mut self.backend,
            &mut self.scratch.q8k_proj,
            columns,
            normed_in,
            &mut self.scratch.shexp_inp_gate[..k],
        )?;
        for c in 0..k {
            let scale = sigmoid(self.scratch.shexp_inp_gate[c]);
            let dst = &mut ffn_out[c * h..(c + 1) * h];
            let src = &self.scratch.shexp_down_buf[c * h..(c + 1) * h];
            for (d, &s) in dst.iter_mut().zip(src) {
                let sum = *d + (s * scale);
                if !sum.is_finite() {
                    return Err(ModelError::WeightProvider(
                        "non-finite MoE + shared-expert sum",
                    ));
                }
                *d = sum;
            }
        }
        if let Some(t) = t_shared {
            self.profile.moe_shared_ns += t.elapsed().as_nanos() as u64;
        }

        Ok(true)
    }
}

impl LoadedModel<dyn Qwen35Weights> for Qwen3NextGgufModel {
    fn arch_label(&self) -> &'static str {
        "qwen3next"
    }

    fn vocab_size(&self) -> usize {
        self.config.trunk().vocab_size()
    }

    fn eos_token_id(&self) -> u32 {
        self.config.trunk().eos_token_id()
    }

    fn has_mtp(&self) -> bool {
        false
    }

    fn weights_mut(&mut self) -> &mut (dyn Qwen35Weights + 'static) {
        self
    }

    fn weights(&self) -> &(dyn Qwen35Weights + 'static) {
        self
    }

    fn enable_call_trace(&mut self, _capacity: usize) -> Result<(), String> {
        Err("`--call-trace` is not supported for `qwen3next` models".to_owned())
    }

    fn call_trace(&self) -> Option<&CallTrace> {
        None
    }

    fn set_model_profile_enabled(&mut self, enabled: bool) {
        self.set_profile_enabled(enabled);
    }

    fn reset_model_profile(&mut self) {
        self.reset_profile();
    }

    fn realized_placement_fingerprint(&self) -> String {
        let fpga = match &self.routed {
            RoutedExperts::Banked(b) => b.fpga.as_ref().map_or_else(
                || "none".to_owned(),
                |f| {
                    format!(
                        "cards={}:{}+{}:{}+{}:{}",
                        f.engine.card_count(),
                        f.engine.ddr4_used_bytes(),
                        f.engine.remote_ddr4_used_bytes(),
                        f.local_ddr4_experts,
                        f.remote_ddr4_experts,
                        f.nvme_p2p.is_some(),
                    )
                },
            ),
            RoutedExperts::InRam(_) => "none".to_owned(),
        };
        format!("avx2={},fpga={fpga}", self.backend.avx2_enabled())
    }

    fn format_load_summary(
        &self,
        load_secs: f64,
        kv_precision: KvPrecision,
        extra: &str,
    ) -> String {
        let bank_desc = match &self.routed {
            RoutedExperts::InRam(_) => "in-RAM experts".to_owned(),
            RoutedExperts::Banked(b) => {
                let mut s = format!(
                    "bank={:.1} MiB ({} slots, {})",
                    b.bank_bytes as f64 / (1024.0 * 1024.0),
                    b.slots_summary.iter().sum::<u32>(),
                    b.backing.mode_label()
                );
                if let Some(fpga) = &b.fpga {
                    if fpga.engine.has_remote_peer() {
                        s.push_str(&format!(
                            ", fpga_pool=2xKU5P-100G ({}, wc={}) + fpga_ddr4={:.1} MiB ({:.1}+{:.1} MiB, {}={} local+{} remote hot experts, p2p={})",
                            fpga.engine.pci_bdf(),
                            fpga.engine.bar4_write_combining(),
                            fpga.engine.total_pool_ddr4_used_bytes() as f64 / (1024.0 * 1024.0),
                            fpga.engine.ddr4_used_bytes() as f64 / (1024.0 * 1024.0),
                            fpga.engine.remote_ddr4_used_bytes() as f64 / (1024.0 * 1024.0),
                            fpga.total_ddr4_experts,
                            fpga.local_ddr4_experts,
                            fpga.remote_ddr4_experts,
                            fpga.nvme_p2p.is_some()
                        ));
                    } else {
                        s.push_str(&format!(
                            ", fpga_uram=2.0 MiB ({}, wc={}) + fpga_ddr4={:.1} MiB ({} hot experts, p2p={})",
                            fpga.engine.pci_bdf(),
                            fpga.engine.bar4_write_combining(),
                            fpga.engine.ddr4_used_bytes() as f64 / (1024.0 * 1024.0),
                            fpga.total_ddr4_experts,
                            fpga.nvme_p2p.is_some()
                        ));
                    }
                }
                s
            }
        };
        format!(
            "Loaded {:.2} GiB resident dense trunk ({bank_desc}) in {:.2}s (arch=qwen3next, threads={}, avx2={}, kv={:?}, {extra})",
            self.resident_dense_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            load_secs,
            self.backend.num_threads(),
            self.backend.avx2_enabled(),
            kv_precision,
        )
    }

    fn format_accel_summary(&self) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(fpga) = self.fpga_stats() {
            let st = fpga.stats;
            let loc_ms = (st.engine_cycles as f64 / fwe_backend_fpga::ENGINE_CLOCK_HZ) * 1000.0;
            if fpga.card_count >= 2 {
                let rem_ms =
                    (st.remote_engine_cycles as f64 / fwe_backend_fpga::ENGINE_CLOCK_HZ) * 1000.0;
                let tot_hits = st
                    .ddr4_expert_hits
                    .saturating_add(st.remote_ddr4_expert_hits);
                parts.push(format!(
                    "FPGA 100G 2-Card Pool: local={} batches/{} jobs/{} hits ({loc_ms:.2} ms eng), remote={} batches/{} jobs/{} hits ({rem_ms:.2} ms eng, {} retries), total_ddr4_hits={tot_hits} ({:.1} MiB / {}={} local+{} remote resident), {} P2P UltraRAM experts ({:.2} ms host), faulted={}",
                    st.batches,
                    st.jobs,
                    st.ddr4_expert_hits,
                    st.remote_batches,
                    st.remote_jobs,
                    st.remote_ddr4_expert_hits,
                    st.remote_retries,
                    fpga.total_ddr4_bytes() as f64 / (1024.0 * 1024.0),
                    fpga.total_ddr4_experts(),
                    fpga.local_ddr4_experts,
                    fpga.remote_ddr4_experts,
                    st.uram_p2p_experts,
                    st.host_ns as f64 / 1e6,
                    fpga.faulted,
                ));
            } else {
                parts.push(format!(
                    "FPGA BAR4 UltraRAM: {} batches, {} jobs, {} DDR4 hot-expert hits ({:.1} MiB / {} resident), {} P2P UltraRAM experts, {loc_ms:.2} ms engine ({:.2} ms host), faulted={}",
                    st.batches,
                    st.jobs,
                    st.ddr4_expert_hits,
                    fpga.local_ddr4_bytes as f64 / (1024.0 * 1024.0),
                    fpga.local_ddr4_experts,
                    st.uram_p2p_experts,
                    st.host_ns as f64 / 1e6,
                    fpga.faulted,
                ));
            }
        }
        if let Some((bdf, model, p2p)) = self.nvme_p2p_info() {
            let p2p_gbps = if p2p.p2p_ns > 0 {
                (p2p.p2p_bytes as f64) / (p2p.p2p_ns as f64)
            } else {
                0.0
            };
            let host_gbps = if p2p.host_ns > 0 {
                (p2p.host_bytes as f64) / (p2p.host_ns as f64)
            } else {
                0.0
            };
            parts.push(format!(
                "NVMe P2P ({bdf} {model}): QID=2->BAR4 {} experts ({:.1} MiB @ {:.2} GB/s), QID=1->DDR5 {} records ({:.1} MiB @ {:.2} GB/s)",
                p2p.p2p_experts,
                p2p.p2p_bytes as f64 / (1024.0 * 1024.0),
                p2p_gbps,
                p2p.host_records,
                p2p.host_bytes as f64 / (1024.0 * 1024.0),
                host_gbps,
            ));
        }
        (!parts.is_empty()).then(|| parts.join("\n"))
    }

    fn expert_store_stats(&self) -> Option<ExpertStoreStats> {
        self.bank_stats()
    }
}

impl RunnerTelemetry<Qwen3NextGgufModel> for Qwen35Runner {
    fn set_runner_profile_enabled(&mut self, _enabled: bool) {}
    fn reset_runner_profile(&mut self) {}

    fn format_prefill_profile(
        &self,
        model: &Qwen3NextGgufModel,
        prompt_tokens: usize,
        prefill_secs: f64,
    ) -> Option<String> {
        if prompt_tokens == 0 {
            return None;
        }
        let p = model.profile();
        let d = prompt_tokens as f64;
        let ms = |ns: u64| (ns as f64) / 1e6 / d;
        Some(format!(
            "Prefill profile (ms/token over {prompt_tokens} tokens, total {prefill_secs:.2}s): \
             moe_routed={:.2} | linear_proj={:.2} | gdn={:.2} | moe_shared={:.2} | moe_router={:.2} | gqa={:.2} | lm_head={:.2}",
            ms(p.moe_routed_ns),
            ms(p.linear_proj_ns),
            ms(p.gdn_ns),
            ms(p.moe_shared_ns),
            ms(p.moe_router_ns),
            ms(p.gqa_ns),
            ms(p.lm_head_ns),
        ))
    }

    fn format_decode_profile(
        &self,
        model: &Qwen3NextGgufModel,
        decode_steps: usize,
        decode_secs: f64,
    ) -> Option<String> {
        if decode_steps == 0 {
            return None;
        }
        let p = model.profile();
        let d = decode_steps as f64;
        let ms = |ns: u64| (ns as f64) / 1e6 / d;
        let total_ms = (decode_secs * 1000.0) / d;
        let accounted = ms(p.moe_routed_ns)
            + ms(p.linear_proj_ns)
            + ms(p.gdn_ns)
            + ms(p.moe_shared_ns)
            + ms(p.moe_router_ns)
            + ms(p.gqa_ns)
            + ms(p.lm_head_ns);
        Some(format!(
            "Profile (ms/step over {decode_steps} steps, total={total_ms:.2} ms/step):\n  \
             moe_routed={:.2} (fpga_wait={:.2}) | linear_proj={:.2} | gdn={:.2} | moe_shared={:.2} | moe_router={:.2} | gqa={:.2} | lm_head={:.2} | other={:.2}",
            ms(p.moe_routed_ns),
            ms(p.fpga_wait_ns),
            ms(p.linear_proj_ns),
            ms(p.gdn_ns),
            ms(p.moe_shared_ns),
            ms(p.moe_router_ns),
            ms(p.gqa_ns),
            ms(p.lm_head_ns),
            (total_ms - accounted).max(0.0),
        ))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::path::Path;

    use fwe_formats::expert_store::{ExpertSample, StoreLayout, write_store_file};
    use fwe_formats::gguf_writer::{GgufKv, GgufTensorData, write_gguf};

    /// Builds a self-contained `qwen3next` GGUF (`4` layers: `3` GDN + `1` gated-GQA, `h = 256`,
    /// `moe_ff = 256`, `n_expert = 8`, `top_k = 3`, `IQ4_XS` 3D experts + `ssm_ba` grouped rows)
    /// so unit tests exercise `IQ4_XS x Q8_K`, `K3XS`, `FBXS`, `StoreBank`, `K=1` decode, and
    /// `K=8` prefill bit-exactness with zero external files.
    pub(crate) fn write_tiny_qwen3next_gguf(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
        let h = 256usize;
        let moe_ff = 256usize;
        let shexp_ff = 64usize;
        let n_exp = 8usize;
        let top_k = 3usize;
        let vocab = 256usize;
        let n_layers = 4usize;

        // GDN: nk = 2, dk = 32 (key_dim = 64), nv = 4, dv = 32 (val_dim = 128, conv_dim = 256), conv_k = 4
        let nk = 2usize;
        let nv = 4usize;
        let dk = 32usize;
        let dv = 32usize;
        let val_dim = nv * dv;
        let conv_dim = 2 * (nk * dk) + val_dim;
        let conv_k = 4usize;

        // Full attention: q_heads = 4, kv_heads = 2, head_dim = 64 -> q_proj_out = 512, kv_dim = 128
        let q_heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 64usize;
        let q_proj_out = q_heads * head_dim * 2;
        let kv_dim = kv_heads * head_dim;

        let f32_bytes = |n: usize, seed: usize, scale: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 4);
            for i in 0..n {
                let v = ((((i * 17 + seed * 31 + 5) % 97) as f32) - 48.0) * scale;
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };
        let pos_f32_bytes = |n: usize, base: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 4);
            for i in 0..n {
                let v = base + ((i % 13) as f32) * 0.02;
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };
        let iq4_bytes = |rows: usize, in_d: usize, seed: usize| -> Vec<u8> {
            let nb = in_d / QK_K;
            let mut out = Vec::with_capacity(rows * nb * IQ4_XS_BLOCK_BYTES);
            for r in 0..rows {
                for b in 0..nb {
                    let mut qs = [0u8; 128];
                    for (j, slot) in qs.iter_mut().enumerate() {
                        let lo = ((r * 7 + b * 13 + j * 3 + seed) & 0x0F) as u8;
                        let hi = ((r * 11 + b * 5 + j * 9 + seed + 3) & 0x0F) as u8;
                        *slot = lo | (hi << 4);
                    }
                    let blk = Iq4XsBlock::from_parts(0x2C00, 0x5555, [0x88; 4], qs);
                    out.extend_from_slice(&blk.to_le_bytes());
                }
            }
            out
        };

        // Full 256-entry GPT-2 byte-level BPE alphabet required by `BpeTokenizer`.
        let mut vocab_strings = Vec::with_capacity(vocab);
        let mut is_direct = [false; 256];
        for b in 0x21u8..=0x7eu8 {
            is_direct[usize::from(b)] = true;
        }
        for b in 0xa1u8..=0xacu8 {
            is_direct[usize::from(b)] = true;
        }
        for b in 0xaeu8..=0xffu8 {
            is_direct[usize::from(b)] = true;
        }
        let mut extra = 0u32;
        for (b, &direct) in is_direct.iter().enumerate() {
            let ch = if direct {
                char::from(b as u8)
            } else {
                let c = char::from_u32(256 + extra).ok_or("unicode scalar")?;
                extra += 1;
                c
            };
            vocab_strings.push(ch.to_string());
        }
        let tok_strs: Vec<&str> = vocab_strings.iter().map(String::as_str).collect();
        let tok_types: Vec<i32> = vec![1i32; vocab];

        let kvs = vec![
            GgufKv::Str("general.architecture", "qwen3next"),
            GgufKv::Str("general.name", "tiny-qwen3next"),
            GgufKv::U32("qwen3next.block_count", n_layers as u32),
            GgufKv::U32("qwen3next.context_length", 512),
            GgufKv::U32("qwen3next.embedding_length", h as u32),
            GgufKv::U32("qwen3next.feed_forward_length", (moe_ff * top_k) as u32),
            GgufKv::U32("qwen3next.expert_count", n_exp as u32),
            GgufKv::U32("qwen3next.expert_used_count", top_k as u32),
            GgufKv::U32("qwen3next.expert_feed_forward_length", moe_ff as u32),
            GgufKv::U32(
                "qwen3next.expert_shared_feed_forward_length",
                shexp_ff as u32,
            ),
            GgufKv::U32("qwen3next.attention.head_count", q_heads as u32),
            GgufKv::U32("qwen3next.attention.head_count_kv", kv_heads as u32),
            GgufKv::U32("qwen3next.attention.key_length", head_dim as u32),
            GgufKv::U32("qwen3next.attention.value_length", head_dim as u32),
            GgufKv::F32("qwen3next.attention.layer_norm_rms_epsilon", 1e-6),
            GgufKv::F32("qwen3next.rope.freq_base", 10_000_000.0),
            GgufKv::U32("qwen3next.rope.dimension_count", 16),
            GgufKv::U32("qwen3next.ssm.conv_kernel", conv_k as u32),
            GgufKv::U32("qwen3next.ssm.state_size", dk as u32),
            GgufKv::U32("qwen3next.ssm.group_count", nk as u32),
            GgufKv::U32("qwen3next.ssm.time_step_rank", nv as u32),
            GgufKv::U32("qwen3next.ssm.inner_size", val_dim as u32),
            GgufKv::Str("tokenizer.ggml.model", "gpt2"),
            GgufKv::Str("tokenizer.ggml.pre", "qwen2"),
            GgufKv::U32("tokenizer.ggml.eos_token_id", (vocab - 1) as u32),
            GgufKv::StrArray("tokenizer.ggml.tokens", &tok_strs),
            GgufKv::I32Array("tokenizer.ggml.token_type", &tok_types),
            GgufKv::StrArray("tokenizer.ggml.merges", &[]),
        ];

        let mut named_tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();
        named_tensors.push((
            "token_embd.weight".to_owned(),
            vec![h as u64, vocab as u64],
            GgmlType::F32,
            f32_bytes(h * vocab, 1, 0.02),
        ));
        named_tensors.push((
            "output_norm.weight".to_owned(),
            vec![h as u64],
            GgmlType::F32,
            pos_f32_bytes(h, 0.9),
        ));
        named_tensors.push((
            "output.weight".to_owned(),
            vec![h as u64, vocab as u64],
            GgmlType::F32,
            f32_bytes(h * vocab, 2, 0.02),
        ));

        for il in 0..n_layers {
            named_tensors.push((
                format!("blk.{il}.attn_norm.weight"),
                vec![h as u64],
                GgmlType::F32,
                pos_f32_bytes(h, 1.0),
            ));
            named_tensors.push((
                format!("blk.{il}.post_attention_norm.weight"),
                vec![h as u64],
                GgmlType::F32,
                pos_f32_bytes(h, 1.0),
            ));
            if (il + 1) % 4 != 0 {
                named_tensors.push((
                    format!("blk.{il}.attn_qkv.weight"),
                    vec![h as u64, conv_dim as u64],
                    GgmlType::Iq4Xs,
                    iq4_bytes(conv_dim, h, 10 + il),
                ));
                named_tensors.push((
                    format!("blk.{il}.attn_gate.weight"),
                    vec![h as u64, val_dim as u64],
                    GgmlType::Iq4Xs,
                    iq4_bytes(val_dim, h, 20 + il),
                ));
                named_tensors.push((
                    format!("blk.{il}.ssm_ba.weight"),
                    vec![h as u64, (2 * nv) as u64],
                    GgmlType::Iq4Xs,
                    iq4_bytes(2 * nv, h, 30 + il),
                ));
                named_tensors.push((
                    format!("blk.{il}.ssm_conv1d.weight"),
                    vec![conv_k as u64, conv_dim as u64],
                    GgmlType::F32,
                    f32_bytes(conv_k * conv_dim, 40 + il, 0.01),
                ));
                named_tensors.push((
                    format!("blk.{il}.ssm_a"),
                    vec![nv as u64],
                    GgmlType::F32,
                    pos_f32_bytes(nv, -0.8),
                ));
                named_tensors.push((
                    format!("blk.{il}.ssm_dt.bias"),
                    vec![nv as u64],
                    GgmlType::F32,
                    pos_f32_bytes(nv, 0.1),
                ));
                named_tensors.push((
                    format!("blk.{il}.ssm_norm.weight"),
                    vec![dv as u64],
                    GgmlType::F32,
                    pos_f32_bytes(dv, 1.0),
                ));
                named_tensors.push((
                    format!("blk.{il}.ssm_out.weight"),
                    vec![val_dim as u64, h as u64],
                    GgmlType::F32,
                    f32_bytes(val_dim * h, 60 + il, 0.01),
                ));
            } else {
                named_tensors.push((
                    format!("blk.{il}.attn_q.weight"),
                    vec![h as u64, q_proj_out as u64],
                    GgmlType::Iq4Xs,
                    iq4_bytes(q_proj_out, h, 70 + il),
                ));
                named_tensors.push((
                    format!("blk.{il}.attn_k.weight"),
                    vec![h as u64, kv_dim as u64],
                    GgmlType::Iq4Xs,
                    iq4_bytes(kv_dim, h, 80 + il),
                ));
                named_tensors.push((
                    format!("blk.{il}.attn_v.weight"),
                    vec![h as u64, kv_dim as u64],
                    GgmlType::F32,
                    f32_bytes(h * kv_dim, 90 + il, 0.01),
                ));
                named_tensors.push((
                    format!("blk.{il}.attn_output.weight"),
                    vec![(q_heads * head_dim) as u64, h as u64],
                    GgmlType::Iq4Xs,
                    iq4_bytes(h, q_heads * head_dim, 100 + il),
                ));
                named_tensors.push((
                    format!("blk.{il}.attn_q_norm.weight"),
                    vec![head_dim as u64],
                    GgmlType::F32,
                    pos_f32_bytes(head_dim, 1.0),
                ));
                named_tensors.push((
                    format!("blk.{il}.attn_k_norm.weight"),
                    vec![head_dim as u64],
                    GgmlType::F32,
                    pos_f32_bytes(head_dim, 1.0),
                ));
            }

            named_tensors.push((
                format!("blk.{il}.ffn_gate_inp.weight"),
                vec![h as u64, n_exp as u64],
                GgmlType::F32,
                f32_bytes(h * n_exp, 110 + il, 0.02),
            ));
            named_tensors.push((
                format!("blk.{il}.ffn_gate_exps.weight"),
                vec![h as u64, moe_ff as u64, n_exp as u64],
                GgmlType::Iq4Xs,
                iq4_bytes(moe_ff * n_exp, h, 120 + il),
            ));
            named_tensors.push((
                format!("blk.{il}.ffn_up_exps.weight"),
                vec![h as u64, moe_ff as u64, n_exp as u64],
                GgmlType::Iq4Xs,
                iq4_bytes(moe_ff * n_exp, h, 130 + il),
            ));
            named_tensors.push((
                format!("blk.{il}.ffn_down_exps.weight"),
                vec![moe_ff as u64, h as u64, n_exp as u64],
                GgmlType::Iq4Xs,
                iq4_bytes(h * n_exp, moe_ff, 140 + il),
            ));
            named_tensors.push((
                format!("blk.{il}.ffn_gate_inp_shexp.weight"),
                vec![h as u64],
                GgmlType::F32,
                f32_bytes(h, 150 + il, 0.02),
            ));
            named_tensors.push((
                format!("blk.{il}.ffn_gate_shexp.weight"),
                vec![h as u64, shexp_ff as u64],
                GgmlType::F32,
                f32_bytes(h * shexp_ff, 160 + il, 0.01),
            ));
            named_tensors.push((
                format!("blk.{il}.ffn_up_shexp.weight"),
                vec![h as u64, shexp_ff as u64],
                GgmlType::F32,
                f32_bytes(h * shexp_ff, 170 + il, 0.01),
            ));
            named_tensors.push((
                format!("blk.{il}.ffn_down_shexp.weight"),
                vec![shexp_ff as u64, h as u64],
                GgmlType::F32,
                f32_bytes(shexp_ff * h, 180 + il, 0.01),
            ));
        }

        let payloads: Vec<GgufTensorData<'_>> = named_tensors
            .iter()
            .map(|(name, dims, gtype, data)| GgufTensorData {
                name: name.as_str(),
                dims: dims.as_slice(),
                ggml_type: *gtype,
                payload: data.as_slice(),
            })
            .collect();
        let mut f = std::fs::File::create(path)?;
        write_gguf(&mut f, &kvs, &payloads)?;
        Ok(())
    }

    #[test]
    fn qwen3next_store_bank_and_fbxs_burst_store_are_bit_identical_to_in_ram()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let gguf_path = dir.path().join("tiny_qwen3next.gguf");
        write_tiny_qwen3next_gguf(&gguf_path)?;

        // 1. Pack both `K3XS` and `FBXS` stores and verify both against the GGUF.
        let k3xs_path = dir.path().join("tiny.k3xs");
        let fbxs_path = dir.path().join("tiny.fbxs");
        {
            let sharded = ShardedGgufFile::open(&gguf_path)?;
            let layout = StoreLayout::plan(&sharded)?;
            write_store_file(&sharded, &layout, &k3xs_path)?;
            crate::expert_store_cmd::write_fpga_burst_store_file(&sharded, &layout, &fbxs_path)?;
            let rep = crate::expert_store_cmd::verify_fpga_burst_store(
                &fbxs_path,
                &sharded,
                ExpertSample::All,
            )?;
            assert_eq!(rep.layers, 4);
            assert_eq!(rep.records, 32);
        }

        // 2. Run multi-token prefill (`K=6`) + `4` decode tokens on in-RAM GGUF vs tiny `StoreBank`
        //    (`--expert-bank-records 3`, forcing sub-run column splitting and LFU evictions!) and
        //    verify 0-bit logit equality at every step across 1-thread and 4-thread worker pools!
        let prompt_ids = "1,3,5,7,9,11";
        let base_in_ram = crate::run_generate(&[
            gguf_path.display().to_string(),
            "--prompt-ids".to_owned(),
            prompt_ids.to_owned(),
            "--max-tokens".to_owned(),
            "5".to_owned(),
            "--threads".to_owned(),
            "1".to_owned(),
            "--max-seq-len".to_owned(),
            "64".to_owned(),
            "--kv".to_owned(),
            "f32".to_owned(),
            "--ignore-eos".to_owned(),
            "--logits-fnv".to_owned(),
            "--stage-digests".to_owned(),
        ])?;

        for threads in ["1", "4"] {
            let banked = crate::run_generate(&[
                gguf_path.display().to_string(),
                "--prompt-ids".to_owned(),
                prompt_ids.to_owned(),
                "--max-tokens".to_owned(),
                "5".to_owned(),
                "--threads".to_owned(),
                threads.to_owned(),
                "--max-seq-len".to_owned(),
                "64".to_owned(),
                "--kv".to_owned(),
                "f32".to_owned(),
                "--ignore-eos".to_owned(),
                "--logits-fnv".to_owned(),
                "--stage-digests".to_owned(),
                "--expert-store".to_owned(),
                k3xs_path.display().to_string(),
                "--expert-bank-records".to_owned(),
                "3".to_owned(),
            ])?;
            assert_eq!(banked.generated_ids, base_in_ram.generated_ids);
            assert_eq!(banked.logits_fnv_chain, base_in_ram.logits_fnv_chain);
            assert_eq!(banked.stage_digest_lines, base_in_ram.stage_digest_lines);
            let st = banked
                .expert_store
                .ok_or("missing expert_store stats on banked qwen3next run")?;
            assert!(st.records_read > 0);
            assert!(st.evictions > 0);
        }
        Ok(())
    }

    #[test]
    fn qwen3next_rejects_expert_used_count_above_max_moe_batch_slots()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let gguf_path = dir.path().join("oversized_topk.gguf");
        let kvs = vec![
            GgufKv::Str("general.architecture", "qwen3next"),
            GgufKv::Str("general.name", "oversized-topk"),
            GgufKv::U32("qwen3next.block_count", 1),
            GgufKv::U32("qwen3next.context_length", 512),
            GgufKv::U32("qwen3next.embedding_length", 256),
            GgufKv::U32("qwen3next.feed_forward_length", 256),
            GgufKv::U32("qwen3next.expert_count", (MAX_MOE_BATCH_SLOTS + 2) as u32),
            GgufKv::U32(
                "qwen3next.expert_used_count",
                (MAX_MOE_BATCH_SLOTS + 1) as u32,
            ),
            GgufKv::U32("qwen3next.expert_feed_forward_length", 256),
            GgufKv::U32("qwen3next.expert_shared_feed_forward_length", 256),
            GgufKv::U32("qwen3next.attention.head_count", 4),
            GgufKv::U32("qwen3next.attention.head_count_kv", 2),
            GgufKv::U32("qwen3next.attention.key_length", 64),
            GgufKv::U32("qwen3next.attention.value_length", 64),
            GgufKv::F32("qwen3next.attention.layer_norm_rms_epsilon", 1e-6),
            GgufKv::F32("qwen3next.rope.freq_base", 10_000_000.0),
            GgufKv::U32("qwen3next.rope.dimension_count", 16),
            GgufKv::U32("qwen3next.ssm.conv_kernel", 4),
            GgufKv::U32("qwen3next.ssm.state_size", 64),
            GgufKv::U32("qwen3next.ssm.group_count", 2),
            GgufKv::U32("qwen3next.ssm.time_step_rank", 4),
            GgufKv::U32("qwen3next.ssm.inner_size", 256),
            GgufKv::StrArray("tokenizer.ggml.tokens", &["a", "b", "c", "d"]),
            GgufKv::U32("tokenizer.ggml.eos_token_id", 1),
        ];
        {
            let mut f = std::fs::File::create(&gguf_path)?;
            write_gguf(&mut f, &kvs, &[])?;
        }
        let sharded = ShardedGgufFile::open(&gguf_path)?;
        let res = Qwen3NextGgufModel::load(sharded, 1, None, None);
        assert!(matches!(res, Err(Qwen3NextError::DimensionOverflow)));
        Ok(())
    }

    #[test]
    fn dual_card_qsfp_pool_interleaves_experts_and_claims_disjoint_card_slots()
    -> Result<(), Box<dyn std::error::Error>> {
        // 1. Verify checkerboard 50/50 load-time placement across all 48 layers.
        let mut loc_count = 0usize;
        let mut rem_count = 0usize;
        for exp in 0u32..54 {
            for il in 0usize..48 {
                if prefer_remote_ddr4_card(il, exp) {
                    rem_count += 1;
                } else {
                    loc_count += 1;
                }
            }
        }
        assert_eq!(loc_count, rem_count);

        // 2. Construct synthetic `Local` and `RemotePeer` resident handles and verify disjoint
        //    slot claiming across both DDR4 hits and NVMe P2P UltraRAM misses.
        let loc_exp = Ddr4ResidentExpert {
            gate: EngineWeightSlice::in_uram(0x00_0000, 512, 8)?,
            up: EngineWeightSlice::in_uram(0x08_8000, 512, 8)?,
            down: EngineWeightSlice::in_uram(0x11_0000, 2048, 2)?,
        };
        let rem_exp = Ddr4ResidentExpert {
            gate: EngineWeightSlice::in_remote_uram(0x00_0000, 512, 8)?,
            up: EngineWeightSlice::in_remote_uram(0x08_8000, 512, 8)?,
            down: EngineWeightSlice::in_remote_uram(0x11_0000, 2048, 2)?,
        };
        let p2p_slices = (loc_exp.gate, loc_exp.up, loc_exp.down);

        let mut layer_res = vec![None; 16];
        layer_res[2] = Some(loc_exp);
        layer_res[3] = Some(rem_exp);
        layer_res[4] = Some(loc_exp);
        layer_res[5] = Some(rem_exp);

        // Both cards hit in DDR4: claims first Local hit (slot 1 -> exp 2) and first RemotePeer
        // hit (slot 2 -> exp 3), leaving remaining hits (exp 4, exp 5) and misses to CPU.
        let (loc, rem) = select_dual_card_claimed_slots(
            &[9, 2, 3, 4, 5, 11],
            &layer_res,
            Some(p2p_slices),
            |_| true,
        );
        assert_eq!(
            loc,
            Some(FpgaClaimedSlot::Ddr4 {
                slot: 1,
                resident: loc_exp
            })
        );
        assert_eq!(
            rem,
            Some(FpgaClaimedSlot::Ddr4 {
                slot: 2,
                resident: rem_exp
            })
        );

        // RemotePeer hits in DDR4 (slot 0 -> exp 3), Local has NO DDR4 hit, and slot 2 (exp 12)
        // is a StoreBank miss -> Local claims slot 2 via NVMe P2P UltraRAM while RemotePeer runs
        // slot 0 in parallel!
        let (loc_p2p, rem_hit) =
            select_dual_card_claimed_slots(&[3, 8, 12, 14], &layer_res, Some(p2p_slices), |e| {
                e == 12
            });
        assert_eq!(
            loc_p2p,
            Some(FpgaClaimedSlot::P2pUram {
                slot: 2,
                expert: 12,
                gate: p2p_slices.0,
                up: p2p_slices.1,
                down: p2p_slices.2,
            })
        );
        assert_eq!(
            rem_hit,
            Some(FpgaClaimedSlot::Ddr4 {
                slot: 0,
                resident: rem_exp
            })
        );

        // When top_k == 1 and slot 0 is already claimed by RemotePeer, Local P2P never double-claims
        // slot 0.
        let (loc_none, rem_only) =
            select_dual_card_claimed_slots(&[3], &layer_res, Some(p2p_slices), |_| true);
        assert_eq!(loc_none, None);
        assert_eq!(
            rem_only,
            Some(FpgaClaimedSlot::Ddr4 {
                slot: 0,
                resident: rem_exp
            })
        );
        Ok(())
    }
}
