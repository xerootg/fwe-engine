//! Full Qwen4-35B-A3B (`qwen4exp`) multi-shard GGUF weight loader and `Qwen4WeightProvider`.
//!
//! Key memory and hardware properties:
//! - Keeps the 11.52 GiB `per_layer_token_embd.weight` Engram table lazy on NVMe via positional
//!   `pread` (`ShardedGgufFile::read_tensor_slice_at`, zero host RAM allocation), with every row
//!   of a gather announced through `posix_fadvise(WILLNEED)` before the first read.
//! - Keeps 3D MoE expert tensors (`[in_dim, out_dim, num_experts]`) in compact raw GGML quantized
//!   bytes (zero F32 expansion) and dispatches only the active top-k experts through the AVX2+FMA
//!   `CpuBackend` worker pool.
//! - Places non-expert projections (`output.weight`, QSA, GDN, HC, PLE projections, MoE routers,
//!   shared experts, optional MTP) onto CUDA VRAM in RoleSplit priority order up to
//!   `gpu_vram_budget_bytes` (`0` = CPU-only).
//! - Accepts both merged and separate `qwen4exp` GGUF tensor layouts (`hc_*_down_inject` vs
//!   `down`+`inject`, `attn_qkv` vs `q`+`k`+`v`, `attn_qkv_gate` vs `qkv`+`gate`,
//!   `ssm_beta_alpha` vs `beta`+`alpha`, `ffn_gate_up_exps` vs `gate_exps`+`up_exps`).

use std::fmt;

use crate::engine::ComputePlacement;
use crate::gguf_model::{CudaStateConfig, FpgaSplitConfig};
use crate::qwen4_fpga::{
    DEFAULT_MOE_FPGA_SHARE, ExpertRows, MoeFpgaError, MoeFpgaPlacement, MoeFpgaSplit, MoeFpgaStats,
    moe_fpga_rows,
};
use fwe_backend_cpu::{CpuBackend, MAX_MOE_BATCH_SLOTS, MoeExpertMatrix};
use fwe_backend_cuda::{
    CudaBackend, CudaFullAttnQkvHandles, CudaGdnBetaAlphaHandles, CudaGdnLayerHandle,
    CudaGdnQkvHandles, CudaGeneralLinearMixerHandles, CudaHcDownInjectHandles, CudaKvLayerHandle,
    CudaMatrixHandle, CudaQsaIndexerHandle, CudaSharedExpertHandles,
};
use fwe_core::attention::{AttentionColumn, KvCacheView, SparseGqaColumn};
use fwe_core::backend::BackendError;
use fwe_core::config::{AttentionSpec, LayerKind};
use fwe_core::gdn::{GdnDecayConvention, GdnHeadMapping, GdnHostStep};
use fwe_core::ggml_quant::{QuantType, dequantize_row};
use fwe_core::ops::{GdnOutputGateAct, RmsNormConvention, sigmoid, silu};
use fwe_core::quant::{IQ4_XS_BLOCK_BYTES, Iq4XsBlock, Q8KBlock, QK_K};
use fwe_core::qwen4::{QsaIndexerColumn, QsaIndexerSpec, Qwen4Config};
use fwe_core::tensor::{ColumnBatch, MAX_BATCH_COLUMNS, MAX_DECODE_COLUMNS};
use fwe_formats::gguf::{GgufError, ShardedGgufFile};
use fwe_runtime::qwen4_model::{Qwen4RunnerError, Qwen4WeightProvider};

/// Hard cap on a single 2D matrix or 3D expert tensor loaded into host RAM (8 GiB).
const MAX_SINGLE_TENSOR_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Errors raised while loading a `qwen4exp` GGUF checkpoint.
#[derive(Debug)]
pub enum Qwen4GgufError {
    Gguf(GgufError),
    Backend(BackendError),
    MissingTensor(String),
    ShapeMismatch {
        tensor: String,
        expected: Vec<u64>,
        actual: Vec<u64>,
    },
    InvalidQuantLayout(String),
    NonFiniteTensor(String),
    DimensionOverflow,
    Fpga(MoeFpgaError),
    UnsupportedFpgaSramOnly,
}

impl fmt::Display for Qwen4GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(err) => write!(f, "GGUF error: {err}"),
            Self::Backend(err) => write!(f, "backend error: {err}"),
            Self::MissingTensor(name) => write!(f, "missing required Qwen4 GGUF tensor `{name}`"),
            Self::ShapeMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "shape mismatch for Qwen4 tensor `{tensor}`: expected {expected:?}, got {actual:?}"
            ),
            Self::InvalidQuantLayout(name) => {
                write!(f, "invalid quantized byte layout for Qwen4 tensor `{name}`")
            }
            Self::NonFiniteTensor(name) => {
                write!(f, "non-finite value in Qwen4 tensor `{name}`")
            }
            Self::DimensionOverflow => write!(f, "Qwen4 dimension arithmetic overflow"),
            Self::Fpga(err) => write!(f, "{err}"),
            Self::UnsupportedFpgaSramOnly => write!(
                f,
                "`--fpga-sram-only` requires `qwen3next` BAR4 UltraRAM streaming (`--nvme-p2p`)"
            ),
        }
    }
}

impl std::error::Error for Qwen4GgufError {}

#[derive(Debug)]
enum Q4Matrix {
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
    Cuda {
        handle: CudaMatrixHandle,
        byte_len: usize,
        in_dim: usize,
        out_dim: usize,
    },
}

impl Q4Matrix {
    fn load_2d(
        gguf: &mut ShardedGgufFile,
        name: &str,
        expected_in: usize,
        expected_out: usize,
        cuda: Option<&mut CudaBackend>,
    ) -> Result<Self, Qwen4GgufError> {
        Self::load_matrix(gguf, name, expected_in, expected_out, false, cuda)
    }

    fn load_1d_or_row_2d(
        gguf: &mut ShardedGgufFile,
        name: &str,
        expected_in: usize,
        cuda: Option<&mut CudaBackend>,
    ) -> Result<Self, Qwen4GgufError> {
        Self::load_matrix(gguf, name, expected_in, 1, true, cuda)
    }

    fn load_matrix(
        gguf: &mut ShardedGgufFile,
        name: &str,
        expected_in: usize,
        expected_out: usize,
        allow_1d: bool,
        cuda: Option<&mut CudaBackend>,
    ) -> Result<Self, Qwen4GgufError> {
        let (qtype, dims) = {
            let info = gguf
                .tensor(name)
                .ok_or_else(|| Qwen4GgufError::MissingTensor(name.to_owned()))?;
            (
                info.ggml_type()
                    .to_core_quant_type()
                    .map_err(Qwen4GgufError::Gguf)?,
                info.dims().to_vec(),
            )
        };
        let shape_ok =
            (dims.len() == 2 && dims[0] == expected_in as u64 && dims[1] == expected_out as u64)
                || (allow_1d && expected_out == 1 && dims == [expected_in as u64]);
        if !shape_ok {
            return Err(Qwen4GgufError::ShapeMismatch {
                tensor: name.to_owned(),
                expected: vec![expected_in as u64, expected_out as u64],
                actual: dims,
            });
        }
        let row_bytes = qtype
            .row_bytes(expected_in)
            .map_err(|_| Qwen4GgufError::InvalidQuantLayout(name.to_owned()))?;
        let expected_bytes = row_bytes
            .checked_mul(expected_out)
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let raw = gguf
            .read_tensor_bytes(name, MAX_SINGLE_TENSOR_BYTES)
            .map_err(Qwen4GgufError::Gguf)?;
        if raw.len() != expected_bytes {
            return Err(Qwen4GgufError::InvalidQuantLayout(name.to_owned()));
        }

        // Keep IQ4_XS matrices host-resident on CPU: the CPU/FPGA IQ4_XS path quantizes
        // activations to 8-bit Q8_K, whereas CUDA's IQ4_XS GEMV uses unquantized F32
        // activations (an algorithm difference beyond FP32 reduction order). Other supported
        // formats use F32 activations on both CPU and CUDA (matching `gguf_model.rs`, with
        // standard ULP-level warp vs AVX2 reduction-order differences across devices).
        if let Some(gpu) = cuda
            && qtype != QuantType::Iq4Xs
            && gpu.profile().capabilities().supports_quant(qtype)
            && (raw.len() as u64) <= gpu.vram_budget_remaining()
        {
            let handle = gpu
                .upload_matrix(qtype, &raw, expected_in, expected_out)
                .map_err(Qwen4GgufError::Backend)?;
            return Ok(Self::Cuda {
                handle,
                byte_len: raw.len(),
                in_dim: expected_in,
                out_dim: expected_out,
            });
        }

        if qtype == QuantType::Iq4Xs {
            let sb_per_row = expected_in / QK_K;
            let total_blocks = expected_out
                .checked_mul(sb_per_row)
                .ok_or(Qwen4GgufError::DimensionOverflow)?;
            let mut blocks = Vec::with_capacity(total_blocks);
            for chunk in raw.as_chunks::<IQ4_XS_BLOCK_BYTES>().0 {
                blocks.push(
                    Iq4XsBlock::from_le_bytes(chunk)
                        .map_err(|_| Qwen4GgufError::InvalidQuantLayout(name.to_owned()))?,
                );
            }
            if blocks.len() != total_blocks {
                return Err(Qwen4GgufError::InvalidQuantLayout(name.to_owned()));
            }
            Ok(Self::Iq4Xs {
                blocks,
                in_dim: expected_in,
                out_dim: expected_out,
                sb_per_row,
            })
        } else {
            Ok(Self::Mixed {
                qtype,
                raw,
                in_dim: expected_in,
                out_dim: expected_out,
                row_bytes,
            })
        }
    }

    fn resident_bytes(&self) -> usize {
        match self {
            Self::Iq4Xs { blocks, .. } => blocks.len() * IQ4_XS_BLOCK_BYTES,
            Self::Mixed { raw, .. } => raw.len(),
            Self::Cuda { byte_len, .. } => *byte_len,
        }
    }

    fn dequantize_row_into(&self, row: usize, out: &mut [f32]) -> Result<(), Qwen4RunnerError> {
        match self {
            Self::Mixed {
                qtype,
                raw,
                in_dim,
                out_dim,
                row_bytes,
            } => {
                if row >= *out_dim || out.len() != *in_dim {
                    return Err(Qwen4RunnerError::Backend(
                        "embedding row index or output length mismatch".to_owned(),
                    ));
                }
                let start = row * row_bytes;
                dequantize_row(*qtype, &raw[start..start + row_bytes], out)
                    .map_err(|err| Qwen4RunnerError::Backend(format!("dequantize_row: {err}")))
            }
            Self::Iq4Xs {
                blocks,
                in_dim,
                out_dim,
                sb_per_row,
            } => {
                if row >= *out_dim || out.len() != *in_dim {
                    return Err(Qwen4RunnerError::Backend(
                        "embedding row index or output length mismatch".to_owned(),
                    ));
                }
                let row_blocks = &blocks[row * sb_per_row..(row + 1) * sb_per_row];
                for (sb_idx, blk) in row_blocks.iter().enumerate() {
                    blk.dequantize_into(&mut out[sb_idx * QK_K..(sb_idx + 1) * QK_K])
                        .map_err(|err| {
                            Qwen4RunnerError::Backend(format!("iq4_xs dequantize: {err}"))
                        })?;
                }
                Ok(())
            }
            Self::Cuda { .. } => Err(Qwen4RunnerError::Backend(
                "token_embd.weight must remain host-resident for row gather".to_owned(),
            )),
        }
    }
}

/// Compact raw quantized 3D MoE expert tensor (`[in_dim, out_dim, num_experts]`) executed
/// directly per active expert without F32 expansion.
#[derive(Debug)]
enum Q4Experts3d {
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

impl Q4Experts3d {
    fn load_3d(
        gguf: &mut ShardedGgufFile,
        name: &str,
        expected_in: usize,
        expected_out: usize,
        expected_experts: usize,
    ) -> Result<Self, Qwen4GgufError> {
        let (qtype, dims) = {
            let info = gguf
                .tensor(name)
                .ok_or_else(|| Qwen4GgufError::MissingTensor(name.to_owned()))?;
            (
                info.ggml_type()
                    .to_core_quant_type()
                    .map_err(Qwen4GgufError::Gguf)?,
                info.dims().to_vec(),
            )
        };
        if dims.len() != 3
            || dims[0] != expected_in as u64
            || dims[1] != expected_out as u64
            || dims[2] != expected_experts as u64
        {
            return Err(Qwen4GgufError::ShapeMismatch {
                tensor: name.to_owned(),
                expected: vec![
                    expected_in as u64,
                    expected_out as u64,
                    expected_experts as u64,
                ],
                actual: dims,
            });
        }
        let row_bytes = qtype
            .row_bytes(expected_in)
            .map_err(|_| Qwen4GgufError::InvalidQuantLayout(name.to_owned()))?;
        let bytes_per_expert = row_bytes
            .checked_mul(expected_out)
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let expected_bytes = bytes_per_expert
            .checked_mul(expected_experts)
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let raw = gguf
            .read_tensor_bytes(name, MAX_SINGLE_TENSOR_BYTES)
            .map_err(Qwen4GgufError::Gguf)?;
        if raw.len() != expected_bytes {
            return Err(Qwen4GgufError::InvalidQuantLayout(name.to_owned()));
        }

        if qtype == QuantType::Iq4Xs {
            let sb_per_row = expected_in / QK_K;
            let blocks_per_expert = expected_out
                .checked_mul(sb_per_row)
                .ok_or(Qwen4GgufError::DimensionOverflow)?;
            let total_blocks = blocks_per_expert
                .checked_mul(expected_experts)
                .ok_or(Qwen4GgufError::DimensionOverflow)?;
            let mut blocks = Vec::with_capacity(total_blocks);
            for chunk in raw.as_chunks::<IQ4_XS_BLOCK_BYTES>().0 {
                blocks.push(
                    Iq4XsBlock::from_le_bytes(chunk)
                        .map_err(|_| Qwen4GgufError::InvalidQuantLayout(name.to_owned()))?,
                );
            }
            if blocks.len() != total_blocks {
                return Err(Qwen4GgufError::InvalidQuantLayout(name.to_owned()));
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

    fn resident_bytes(&self) -> usize {
        match self {
            Self::Iq4Xs { blocks, .. } => blocks.len() * IQ4_XS_BLOCK_BYTES,
            Self::Mixed { raw, .. } => raw.len(),
        }
    }
}

#[derive(Debug)]
enum HcDownInject {
    Merged(Q4Matrix),
    Separate { down: Q4Matrix, inject: Q4Matrix },
}

impl HcDownInject {
    fn resident_bytes(&self) -> usize {
        match self {
            Self::Merged(m) => m.resident_bytes(),
            Self::Separate { down, inject } => down.resident_bytes() + inject.resident_bytes(),
        }
    }
}

#[derive(Debug)]
struct HcLayerWeights {
    norm: Vec<f32>,
    down_inject: HcDownInject,
    up: Q4Matrix,
}

impl HcLayerWeights {
    fn resident_bytes(&self) -> usize {
        self.norm.len() * 4 + self.down_inject.resident_bytes() + self.up.resident_bytes()
    }
}

#[derive(Debug)]
enum QsaQkvWeights {
    Merged(Q4Matrix),
    Separate {
        q: Q4Matrix,
        k: Q4Matrix,
        v: Q4Matrix,
    },
}

impl QsaQkvWeights {
    fn resident_bytes(&self) -> usize {
        match self {
            Self::Merged(m) => m.resident_bytes(),
            Self::Separate { q, k, v } => {
                q.resident_bytes() + k.resident_bytes() + v.resident_bytes()
            }
        }
    }
}

#[derive(Debug)]
enum GdnQkvGateWeights {
    Merged(Q4Matrix),
    Separate { qkv: Q4Matrix, gate: Q4Matrix },
}

impl GdnQkvGateWeights {
    fn resident_bytes(&self) -> usize {
        match self {
            Self::Merged(m) => m.resident_bytes(),
            Self::Separate { qkv, gate } => qkv.resident_bytes() + gate.resident_bytes(),
        }
    }
}

#[derive(Debug)]
enum GdnBetaAlphaWeights {
    Merged(Q4Matrix),
    Separate { beta: Q4Matrix, alpha: Q4Matrix },
}

impl GdnBetaAlphaWeights {
    fn resident_bytes(&self) -> usize {
        match self {
            Self::Merged(m) => m.resident_bytes(),
            Self::Separate { beta, alpha } => beta.resident_bytes() + alpha.resident_bytes(),
        }
    }
}

#[derive(Debug)]
enum Qwen4MixerWeights {
    Linear {
        qkv_gate: GdnQkvGateWeights,
        conv1d: Vec<f32>,
        dt_bias: Vec<f32>,
        a_param: Vec<f32>,
        beta_alpha: GdnBetaAlphaWeights,
        norm: Vec<f32>,
        out: Q4Matrix,
    },
    Full {
        qkv: QsaQkvWeights,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        idx_q_proj: Q4Matrix,
        idx_k_proj: Q4Matrix,
        idx_q_norm: Vec<f32>,
        idx_k_norm: Vec<f32>,
        out: Q4Matrix,
    },
}

impl Qwen4MixerWeights {
    fn resident_bytes(&self) -> usize {
        match self {
            Self::Linear {
                qkv_gate,
                conv1d,
                dt_bias,
                a_param,
                beta_alpha,
                norm,
                out,
            } => {
                qkv_gate.resident_bytes()
                    + (conv1d.len() + dt_bias.len() + a_param.len() + norm.len()) * 4
                    + beta_alpha.resident_bytes()
                    + out.resident_bytes()
            }
            Self::Full {
                qkv,
                q_norm,
                k_norm,
                idx_q_proj,
                idx_k_proj,
                idx_q_norm,
                idx_k_norm,
                out,
            } => {
                qkv.resident_bytes()
                    + (q_norm.len() + k_norm.len() + idx_q_norm.len() + idx_k_norm.len()) * 4
                    + idx_q_proj.resident_bytes()
                    + idx_k_proj.resident_bytes()
                    + out.resident_bytes()
            }
        }
    }
}

#[derive(Debug)]
enum MoeGateUpExps {
    Merged(Q4Experts3d),
    Separate { gate: Q4Experts3d, up: Q4Experts3d },
}

impl MoeGateUpExps {
    fn resident_bytes(&self) -> usize {
        match self {
            Self::Merged(e) => e.resident_bytes(),
            Self::Separate { gate, up } => gate.resident_bytes() + up.resident_bytes(),
        }
    }
}

#[derive(Debug)]
struct SharedExpertWeights {
    gate_inp: Q4Matrix,
    gate: Q4Matrix,
    up: Q4Matrix,
    down: Q4Matrix,
}

impl SharedExpertWeights {
    fn resident_bytes(&self) -> usize {
        self.gate_inp.resident_bytes()
            + self.gate.resident_bytes()
            + self.up.resident_bytes()
            + self.down.resident_bytes()
    }
}

#[derive(Debug)]
struct MoeLayerWeights {
    router: Q4Matrix,
    gate_up_exps: MoeGateUpExps,
    down_exps: Q4Experts3d,
    shared: SharedExpertWeights,
}

impl MoeLayerWeights {
    fn resident_bytes(&self) -> usize {
        self.router.resident_bytes()
            + self.gate_up_exps.resident_bytes()
            + self.down_exps.resident_bytes()
            + self.shared.resident_bytes()
    }
}

#[derive(Debug)]
struct PleLayerWeights {
    key: Q4Matrix,
    value: Q4Matrix,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv1d: Vec<f32>,
}

impl PleLayerWeights {
    fn resident_bytes(&self) -> usize {
        self.key.resident_bytes()
            + self.value.resident_bytes()
            + (self.norm_key.len()
                + self.norm_query.len()
                + self.norm_conv.len()
                + self.conv1d.len())
                * 4
    }
}

#[derive(Debug)]
struct Qwen4BlockWeights {
    hc_attn: HcLayerWeights,
    mixer: Qwen4MixerWeights,
    hc_ffn: HcLayerWeights,
    moe: MoeLayerWeights,
    ple: Option<PleLayerWeights>,
}

impl Qwen4BlockWeights {
    fn resident_bytes(&self) -> usize {
        self.hc_attn.resident_bytes()
            + self.mixer.resident_bytes()
            + self.hc_ffn.resident_bytes()
            + self.moe.resident_bytes()
            + self.ple.as_ref().map_or(0, PleLayerWeights::resident_bytes)
    }
}

#[derive(Debug)]
struct Qwen4MtpWeights {
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: Q4Matrix,
    hc_head_norm: Vec<f32>,
    hc_head_down: Q4Matrix,
    hc_head_up: Q4Matrix,
    block: Qwen4BlockWeights,
}

impl Qwen4MtpWeights {
    fn resident_bytes(&self) -> usize {
        (self.enorm.len() + self.hnorm.len() + self.hc_head_norm.len()) * 4
            + self.eh_proj.resident_bytes()
            + self.hc_head_down.resident_bytes()
            + self.hc_head_up.resident_bytes()
            + self.block.resident_bytes()
    }
}

#[derive(Debug)]
struct LazyPleTable {
    qtype: QuantType,
    head_dim: usize,
    n_rows: u64,
    row_bytes: usize,
    scale: f32,
}

/// Complete multi-shard `qwen4exp` GGUF model with lazy NVMe Engram gather, compact quantized
/// 3D MoE experts on CPU AVX2+FMA, and RoleSplit CUDA VRAM offload for non-expert projections.
#[derive(Debug)]
pub struct Qwen4GgufModel {
    config: Qwen4Config,
    gguf: ShardedGgufFile,
    ple_table: Option<LazyPleTable>,
    cpu: CpuBackend,
    cuda: Option<CudaBackend>,
    token_embd: Q4Matrix,
    output_hc_norm: Vec<f32>,
    output_hc_down: Q4Matrix,
    output_hc_up: Q4Matrix,
    output_head: Option<Q4Matrix>,
    layers: Vec<Qwen4BlockWeights>,
    cuda_gdn_layers: Vec<Option<CudaGdnLayerHandle>>,
    cuda_gdn_handles: Vec<CudaGdnLayerHandle>,
    cuda_gdn_count: usize,
    cuda_qsa_kv_layers: Vec<Option<CudaKvLayerHandle>>,
    cuda_qsa_kv_count: usize,
    cuda_qsa_idx_layers: Vec<Option<CudaQsaIndexerHandle>>,
    cuda_qsa_idx_count: usize,
    cuda_mtp_kv: Option<CudaKvLayerHandle>,
    cuda_mtp_idx: Option<CudaQsaIndexerHandle>,
    mtp: Option<Qwen4MtpWeights>,
    resident_bytes: usize,
    lazy_engram_bytes: u64,
    // Pre-allocated zero-hot-path-allocation scratch buffers.
    q8k_scratch: Vec<Q8KBlock>,
    merged_scratch: Vec<f32>,
    moe_hidden_buf: Vec<f32>,
    moe_exp_map: Vec<usize>,
    moe_uniq_exps: Vec<usize>,
    moe_group_counts: Vec<usize>,
    moe_group_offsets: Vec<usize>,
    moe_group_cursors: Vec<usize>,
    moe_group_slots: Vec<usize>,
    /// CSR-aligned token column of each slot (`slot / top_k`), the activation-column map the
    /// grouped MoE gate/up kernels use to read scattered token activations.
    moe_slot_cols: Vec<u32>,
    /// CSR-aligned slot id of each slot, the activation-column map the grouped MoE down
    /// kernels use to read per-slot hidden activations.
    moe_slot_ids: Vec<u32>,
    shexp_gate_buf: Vec<f32>,
    shexp_up_buf: Vec<f32>,
    shexp_down_buf: Vec<f32>,
    shexp_gate_scores: [f32; MAX_BATCH_COLUMNS],
    ple_row_buf: Vec<u8>,
    /// FPGA share of the routed experts' gate/up rows (`--fpga-dev`).
    fpga: Option<MoeFpgaSplit>,
    moe_counters: MoeCallCounters,
}

/// Counts of routed-expert calls that went through the expert-grouped path.
#[derive(Debug, Clone, Copy, Default)]
pub struct MoeCallCounters {
    /// Grouped calls (one per layer per trunk pass).
    pub grouped_calls: u64,
    /// Unique experts summed over those calls (mean U = this / `grouped_calls`).
    pub unique_experts: u64,
}

fn read_f32_validated(
    gguf: &mut ShardedGgufFile,
    name: &str,
    dims: &[u64],
) -> Result<Vec<f32>, Qwen4GgufError> {
    let vals = gguf
        .read_tensor_f32(name, dims)
        .map_err(Qwen4GgufError::Gguf)?;
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(Qwen4GgufError::NonFiniteTensor(name.to_owned()));
    }
    Ok(vals)
}

fn read_f32_1d(
    gguf: &mut ShardedGgufFile,
    name: &str,
    n: usize,
) -> Result<Vec<f32>, Qwen4GgufError> {
    let dims = {
        let info = gguf
            .tensor(name)
            .ok_or_else(|| Qwen4GgufError::MissingTensor(name.to_owned()))?;
        info.dims().to_vec()
    };
    let n_u64 = n as u64;
    if dims != [n_u64] && dims != [n_u64, 1] {
        return Err(Qwen4GgufError::ShapeMismatch {
            tensor: name.to_owned(),
            expected: vec![n_u64],
            actual: dims,
        });
    }
    read_f32_validated(gguf, name, &dims)
}

fn read_f32_grouped_norm(
    gguf: &mut ShardedGgufFile,
    name: &str,
    h: usize,
    hc: usize,
) -> Result<Vec<f32>, Qwen4GgufError> {
    let hc_dim = h.checked_mul(hc).ok_or(Qwen4GgufError::DimensionOverflow)?;
    let dims = {
        let info = gguf
            .tensor(name)
            .ok_or_else(|| Qwen4GgufError::MissingTensor(name.to_owned()))?;
        info.dims().to_vec()
    };
    if dims != [h as u64, hc as u64] && dims != [hc_dim as u64] {
        return Err(Qwen4GgufError::ShapeMismatch {
            tensor: name.to_owned(),
            expected: vec![h as u64, hc as u64],
            actual: dims,
        });
    }
    read_f32_validated(gguf, name, &dims)
}

fn read_f32_conv1d(
    gguf: &mut ShardedGgufFile,
    name: &str,
    conv_k: usize,
    channels: usize,
) -> Result<Vec<f32>, Qwen4GgufError> {
    let dims = {
        let info = gguf
            .tensor(name)
            .ok_or_else(|| Qwen4GgufError::MissingTensor(name.to_owned()))?;
        info.dims().to_vec()
    };
    let k_u64 = conv_k as u64;
    let c_u64 = channels as u64;
    if dims != [k_u64, c_u64] && dims != [k_u64, 1, c_u64] {
        return Err(Qwen4GgufError::ShapeMismatch {
            tensor: name.to_owned(),
            expected: vec![k_u64, c_u64],
            actual: dims,
        });
    }
    read_f32_validated(gguf, name, &dims)
}

#[allow(clippy::too_many_arguments)]
fn load_hc_down_inject(
    gguf: &mut ShardedGgufFile,
    merged_name: &str,
    down_name: &str,
    inject_name: &str,
    hc_dim: usize,
    lr: usize,
    hc: usize,
    cuda: Option<&mut CudaBackend>,
) -> Result<HcDownInject, Qwen4GgufError> {
    let merged_out = lr
        .checked_add(hc)
        .ok_or(Qwen4GgufError::DimensionOverflow)?;
    if gguf.tensor(merged_name).is_some() {
        let m = Q4Matrix::load_2d(gguf, merged_name, hc_dim, merged_out, cuda)?;
        Ok(HcDownInject::Merged(m))
    } else {
        let mut cuda_opt = cuda;
        let down = Q4Matrix::load_2d(gguf, down_name, hc_dim, lr, cuda_opt.as_deref_mut())?;
        let inject = Q4Matrix::load_2d(gguf, inject_name, hc_dim, hc, cuda_opt)?;
        Ok(HcDownInject::Separate { down, inject })
    }
}

fn load_block_weights(
    gguf: &mut ShardedGgufFile,
    config: &Qwen4Config,
    il: usize,
    kind: LayerKind,
    has_ple: bool,
    mut cuda: Option<&mut CudaBackend>,
) -> Result<Qwen4BlockWeights, Qwen4GgufError> {
    let h = config.hidden_size();
    let hc = config.hyper_connection().count();
    let hc_dim = config.hc_dim();
    let lr = config.hyper_connection().low_rank();

    let hc_attn_norm =
        read_f32_grouped_norm(gguf, &format!("blk.{il}.hc_attn_norm.weight"), h, hc)?;
    let hc_attn_down_inject = load_hc_down_inject(
        gguf,
        &format!("blk.{il}.hc_attn_down_inject.weight"),
        &format!("blk.{il}.hc_attn_down.weight"),
        &format!("blk.{il}.hc_attn_inject.weight"),
        hc_dim,
        lr,
        hc,
        cuda.as_deref_mut(),
    )?;
    let hc_attn_up = Q4Matrix::load_2d(
        gguf,
        &format!("blk.{il}.hc_attn_up.weight"),
        lr,
        hc_dim,
        cuda.as_deref_mut(),
    )?;

    let mixer = match kind {
        LayerKind::LinearAttention => {
            let lin = config.linear_attention();
            let key_dim = lin
                .num_key_heads()
                .checked_mul(lin.key_head_dim())
                .ok_or(Qwen4GgufError::DimensionOverflow)?;
            let val_dim = lin
                .num_value_heads()
                .checked_mul(lin.value_head_dim())
                .ok_or(Qwen4GgufError::DimensionOverflow)?;
            let conv_dim = key_dim
                .checked_mul(2)
                .and_then(|v| v.checked_add(val_dim))
                .ok_or(Qwen4GgufError::DimensionOverflow)?;
            let nv = lin.num_value_heads();
            let conv_k = lin.conv_kernel_dim();

            let qkv_gate_name = format!("blk.{il}.attn_qkv_gate.weight");
            let qkv_gate = if gguf.tensor(&qkv_gate_name).is_some() {
                let merged_out = conv_dim
                    .checked_add(val_dim)
                    .ok_or(Qwen4GgufError::DimensionOverflow)?;
                GdnQkvGateWeights::Merged(Q4Matrix::load_2d(
                    gguf,
                    &qkv_gate_name,
                    h,
                    merged_out,
                    cuda.as_deref_mut(),
                )?)
            } else {
                let qkv = Q4Matrix::load_2d(
                    gguf,
                    &format!("blk.{il}.attn_qkv.weight"),
                    h,
                    conv_dim,
                    cuda.as_deref_mut(),
                )?;
                let gate = Q4Matrix::load_2d(
                    gguf,
                    &format!("blk.{il}.attn_gate.weight"),
                    h,
                    val_dim,
                    cuda.as_deref_mut(),
                )?;
                GdnQkvGateWeights::Separate { qkv, gate }
            };

            let conv1d = read_f32_conv1d(
                gguf,
                &format!("blk.{il}.ssm_conv1d.weight"),
                conv_k,
                conv_dim,
            )?;
            let dt_bias = read_f32_1d(gguf, &format!("blk.{il}.ssm_dt.bias"), nv)?;
            let a_param = read_f32_1d(gguf, &format!("blk.{il}.ssm_a"), nv)?;

            let ba_name = format!("blk.{il}.ssm_beta_alpha.weight");
            let beta_alpha = if gguf.tensor(&ba_name).is_some() {
                let merged_nv = nv.checked_mul(2).ok_or(Qwen4GgufError::DimensionOverflow)?;
                GdnBetaAlphaWeights::Merged(Q4Matrix::load_2d(
                    gguf,
                    &ba_name,
                    h,
                    merged_nv,
                    cuda.as_deref_mut(),
                )?)
            } else {
                let beta = Q4Matrix::load_2d(
                    gguf,
                    &format!("blk.{il}.ssm_beta.weight"),
                    h,
                    nv,
                    cuda.as_deref_mut(),
                )?;
                let alpha = Q4Matrix::load_2d(
                    gguf,
                    &format!("blk.{il}.ssm_alpha.weight"),
                    h,
                    nv,
                    cuda.as_deref_mut(),
                )?;
                GdnBetaAlphaWeights::Separate { beta, alpha }
            };
            let norm = read_f32_1d(
                gguf,
                &format!("blk.{il}.ssm_norm.weight"),
                lin.value_head_dim(),
            )?;
            let out = Q4Matrix::load_2d(
                gguf,
                &format!("blk.{il}.ssm_out.weight"),
                val_dim,
                h,
                cuda.as_deref_mut(),
            )?;
            Qwen4MixerWeights::Linear {
                qkv_gate,
                conv1d,
                dt_bias,
                a_param,
                beta_alpha,
                norm,
                out,
            }
        }
        LayerKind::FullAttention => {
            let attn = config.attention();
            let hd = attn.head_dim();
            let q_dim = attn
                .num_attention_heads()
                .checked_mul(hd)
                .ok_or(Qwen4GgufError::DimensionOverflow)?;
            let q_gate_dim = q_dim
                .checked_mul(2)
                .ok_or(Qwen4GgufError::DimensionOverflow)?;
            let kv_dim = attn
                .num_key_value_heads()
                .checked_mul(hd)
                .ok_or(Qwen4GgufError::DimensionOverflow)?;
            let idx = config.indexer();
            let idx_hd = idx.head_dim();
            let idx_q_dim = idx
                .num_heads()
                .checked_mul(idx_hd)
                .ok_or(Qwen4GgufError::DimensionOverflow)?;

            let qkv_merged_name = format!("blk.{il}.attn_qkv.weight");
            let qkv = if gguf.tensor(&qkv_merged_name).is_some() {
                let merged_out = q_gate_dim
                    .checked_add(kv_dim)
                    .and_then(|v| v.checked_add(kv_dim))
                    .ok_or(Qwen4GgufError::DimensionOverflow)?;
                QsaQkvWeights::Merged(Q4Matrix::load_2d(
                    gguf,
                    &qkv_merged_name,
                    h,
                    merged_out,
                    cuda.as_deref_mut(),
                )?)
            } else {
                let q = Q4Matrix::load_2d(
                    gguf,
                    &format!("blk.{il}.attn_q.weight"),
                    h,
                    q_gate_dim,
                    cuda.as_deref_mut(),
                )?;
                let k = Q4Matrix::load_2d(
                    gguf,
                    &format!("blk.{il}.attn_k.weight"),
                    h,
                    kv_dim,
                    cuda.as_deref_mut(),
                )?;
                let v = Q4Matrix::load_2d(
                    gguf,
                    &format!("blk.{il}.attn_v.weight"),
                    h,
                    kv_dim,
                    cuda.as_deref_mut(),
                )?;
                QsaQkvWeights::Separate { q, k, v }
            };
            let q_norm = read_f32_1d(gguf, &format!("blk.{il}.attn_q_norm.weight"), hd)?;
            let k_norm = read_f32_1d(gguf, &format!("blk.{il}.attn_k_norm.weight"), hd)?;
            let idx_q_proj = Q4Matrix::load_2d(
                gguf,
                &format!("blk.{il}.indexer.q_proj.weight"),
                h,
                idx_q_dim,
                cuda.as_deref_mut(),
            )?;
            let idx_k_proj = Q4Matrix::load_2d(
                gguf,
                &format!("blk.{il}.indexer.k_proj.weight"),
                h,
                idx_hd,
                cuda.as_deref_mut(),
            )?;
            let idx_q_norm = read_f32_1d(gguf, &format!("blk.{il}.indexer.q_norm.weight"), idx_hd)?;
            let idx_k_norm = read_f32_1d(gguf, &format!("blk.{il}.indexer.k_norm.weight"), idx_hd)?;
            let out = Q4Matrix::load_2d(
                gguf,
                &format!("blk.{il}.attn_output.weight"),
                q_dim,
                h,
                cuda.as_deref_mut(),
            )?;
            Qwen4MixerWeights::Full {
                qkv,
                q_norm,
                k_norm,
                idx_q_proj,
                idx_k_proj,
                idx_q_norm,
                idx_k_norm,
                out,
            }
        }
    };

    let hc_ffn_norm = read_f32_grouped_norm(gguf, &format!("blk.{il}.hc_ffn_norm.weight"), h, hc)?;
    let hc_ffn_down_inject = load_hc_down_inject(
        gguf,
        &format!("blk.{il}.hc_ffn_down_inject.weight"),
        &format!("blk.{il}.hc_ffn_down.weight"),
        &format!("blk.{il}.hc_ffn_inject.weight"),
        hc_dim,
        lr,
        hc,
        cuda.as_deref_mut(),
    )?;
    let hc_ffn_up = Q4Matrix::load_2d(
        gguf,
        &format!("blk.{il}.hc_ffn_up.weight"),
        lr,
        hc_dim,
        cuda.as_deref_mut(),
    )?;

    let ple = if has_ple {
        let ple_spec = config
            .ple()
            .ok_or_else(|| Qwen4GgufError::MissingTensor(format!("blk.{il}.ple_key.weight")))?;
        let key = Q4Matrix::load_2d(
            gguf,
            &format!("blk.{il}.ple_key.weight"),
            h,
            hc_dim,
            cuda.as_deref_mut(),
        )?;
        let value = Q4Matrix::load_2d(
            gguf,
            &format!("blk.{il}.ple_value.weight"),
            h,
            h,
            cuda.as_deref_mut(),
        )?;
        let norm_key =
            read_f32_grouped_norm(gguf, &format!("blk.{il}.ple_norm_key.weight"), h, hc)?;
        let norm_query =
            read_f32_grouped_norm(gguf, &format!("blk.{il}.ple_norm_query.weight"), h, hc)?;
        let norm_conv =
            read_f32_grouped_norm(gguf, &format!("blk.{il}.ple_norm_conv.weight"), h, hc)?;
        let conv1d = read_f32_conv1d(
            gguf,
            &format!("blk.{il}.ple_conv1d.weight"),
            ple_spec.conv_kernel(),
            hc_dim,
        )?;
        Some(PleLayerWeights {
            key,
            value,
            norm_key,
            norm_query,
            norm_conv,
            conv1d,
        })
    } else {
        None
    };

    let moe_spec = config.moe();
    let n_exp = moe_spec.num_experts();
    let exp_ff = moe_spec.expert_intermediate_size();
    let router = Q4Matrix::load_2d(
        gguf,
        &format!("blk.{il}.ffn_gate_inp.weight"),
        h,
        n_exp,
        cuda.as_deref_mut(),
    )?;
    let gate_up_name = format!("blk.{il}.ffn_gate_up_exps.weight");
    let gate_up_exps = if gguf.tensor(&gate_up_name).is_some() {
        let two_ff = exp_ff
            .checked_mul(2)
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        MoeGateUpExps::Merged(Q4Experts3d::load_3d(gguf, &gate_up_name, h, two_ff, n_exp)?)
    } else {
        let gate = Q4Experts3d::load_3d(
            gguf,
            &format!("blk.{il}.ffn_gate_exps.weight"),
            h,
            exp_ff,
            n_exp,
        )?;
        let up = Q4Experts3d::load_3d(
            gguf,
            &format!("blk.{il}.ffn_up_exps.weight"),
            h,
            exp_ff,
            n_exp,
        )?;
        MoeGateUpExps::Separate { gate, up }
    };
    let down_exps = Q4Experts3d::load_3d(
        gguf,
        &format!("blk.{il}.ffn_down_exps.weight"),
        exp_ff,
        h,
        n_exp,
    )?;

    let shexp_ff = moe_spec.shared_expert_intermediate_size();
    let shared = SharedExpertWeights {
        gate_inp: Q4Matrix::load_1d_or_row_2d(
            gguf,
            &format!("blk.{il}.ffn_gate_inp_shexp.weight"),
            h,
            cuda.as_deref_mut(),
        )?,
        gate: Q4Matrix::load_2d(
            gguf,
            &format!("blk.{il}.ffn_gate_shexp.weight"),
            h,
            shexp_ff,
            cuda.as_deref_mut(),
        )?,
        up: Q4Matrix::load_2d(
            gguf,
            &format!("blk.{il}.ffn_up_shexp.weight"),
            h,
            shexp_ff,
            cuda.as_deref_mut(),
        )?,
        down: Q4Matrix::load_2d(
            gguf,
            &format!("blk.{il}.ffn_down_shexp.weight"),
            shexp_ff,
            h,
            cuda,
        )?,
    };

    Ok(Qwen4BlockWeights {
        hc_attn: HcLayerWeights {
            norm: hc_attn_norm,
            down_inject: hc_attn_down_inject,
            up: hc_attn_up,
        },
        mixer,
        hc_ffn: HcLayerWeights {
            norm: hc_ffn_norm,
            down_inject: hc_ffn_down_inject,
            up: hc_ffn_up,
        },
        moe: MoeLayerWeights {
            router,
            gate_up_exps,
            down_exps,
            shared,
        },
        ple,
    })
}

/// Opens the FPGA in `cfg` and places the leading gate/up rows of every trunk layer whose
/// routed experts are IQ4_XS, layer by layer until card DDR4 runs out. `None` when the
/// bitstream has no descriptor queue: the model then loads CPU-only, with a warning.
fn place_experts_on_fpga(
    cfg: &FpgaSplitConfig,
    layers: &[Qwen4BlockWeights],
    config: &Qwen4Config,
) -> Result<Option<MoeFpgaSplit>, Qwen4GgufError> {
    let moe = config.moe();
    let ff = moe.expert_intermediate_size();
    let n_exp = moe.num_experts();
    let share = cfg.row_share_or(DEFAULT_MOE_FPGA_SHARE);
    let rows = moe_fpga_rows(ff, share);
    if rows == 0 || rows >= ff {
        return Err(Qwen4GgufError::Fpga(MoeFpgaError::ShareOutOfRange {
            share,
            ff,
        }));
    }
    let dev = cfg
        .open(2 * rows)
        .map_err(|e| Qwen4GgufError::Fpga(MoeFpgaError::Fpga(e)))?;
    let max_jobs = MAX_BATCH_COLUMNS
        .checked_mul(moe.experts_per_tok())
        .ok_or(Qwen4GgufError::DimensionOverflow)?
        .min(n_exp);
    let Some(mut split) = cpu_only_without_queue(MoeFpgaSplit::new(
        dev,
        share,
        ff,
        layers.len(),
        cfg.max_k(),
        max_jobs,
    ))?
    else {
        return Ok(None);
    };
    for (il, blk) in layers.iter().enumerate() {
        let (gate, up) = match &blk.moe.gate_up_exps {
            MoeGateUpExps::Merged(Q4Experts3d::Iq4Xs { blocks, sb_per_row }) => (
                ExpertRows {
                    blocks,
                    sb_per_row: *sb_per_row,
                    expert_rows: 2 * ff,
                    row_offset: 0,
                },
                ExpertRows {
                    blocks,
                    sb_per_row: *sb_per_row,
                    expert_rows: 2 * ff,
                    row_offset: ff,
                },
            ),
            MoeGateUpExps::Separate {
                gate:
                    Q4Experts3d::Iq4Xs {
                        blocks: g,
                        sb_per_row: gsb,
                    },
                up:
                    Q4Experts3d::Iq4Xs {
                        blocks: u,
                        sb_per_row: usb,
                    },
            } => (
                ExpertRows {
                    blocks: g,
                    sb_per_row: *gsb,
                    expert_rows: ff,
                    row_offset: 0,
                },
                ExpertRows {
                    blocks: u,
                    sb_per_row: *usb,
                    expert_rows: ff,
                    row_offset: 0,
                },
            ),
            _ => continue,
        };
        if split
            .place_layer(il, n_exp, gate, up)
            .map_err(Qwen4GgufError::Fpga)?
            == MoeFpgaPlacement::OutOfDdr4
        {
            break;
        }
    }
    Ok(Some(split))
}

/// Maps a bitstream without a descriptor queue to `None` (CPU-only, with a warning), so an
/// older engine image does not stop the model from loading; other errors stay errors.
fn cpu_only_without_queue(
    split: Result<MoeFpgaSplit, MoeFpgaError>,
) -> Result<Option<MoeFpgaSplit>, Qwen4GgufError> {
    match split {
        Ok(split) => Ok(Some(split)),
        Err(err @ MoeFpgaError::QueueUnsupported) => {
            eprintln!("warning: {err}; routed experts stay on the CPU");
            Ok(None)
        }
        Err(err) => Err(Qwen4GgufError::Fpga(err)),
    }
}

impl Qwen4GgufModel {
    /// Where this model's matrix-vector compute lives after load (`docs/spec/
    /// scheduler-signals.md`, arithmetic order). Every `qwen4exp` keeps its 3D routed
    /// experts on the host CPU (`MoeLayerWeights::down_exps` is unconditional), so CUDA
    /// VRAM offload for the non-expert projections always splits the compute, and so does
    /// an FPGA share of the expert rows; with neither, the whole model computes on the host
    /// CPU.
    pub(crate) fn compute_placement(&self) -> ComputePlacement {
        if self.cuda.is_some() || self.fpga.is_some() {
            ComputePlacement::Split
        } else {
            ComputePlacement::SingleCpu
        }
    }

    /// Loads a `qwen4exp` single- or multi-shard GGUF checkpoint.
    ///
    /// Keeps `per_layer_token_embd.weight` lazy on disk (`pread`) and places non-expert
    /// projections onto CUDA VRAM up to `gpu_vram_budget_bytes` (`0` = CPU-only).
    #[cfg(test)]
    pub fn from_sharded_gguf(
        gguf: ShardedGgufFile,
        num_threads: usize,
        gpu_vram_budget_bytes: u64,
    ) -> Result<Self, Qwen4GgufError> {
        Self::from_sharded_gguf_with_state(gguf, num_threads, gpu_vram_budget_bytes, None, None)
    }

    /// Loads a `qwen4exp` GGUF checkpoint with optional GPU-resident QSA KV + Indexer allocation
    /// and, with `fpga_cfg`, a share of every IQ4_XS trunk expert's gate/up rows on the FPGA.
    pub fn from_sharded_gguf_with_state(
        mut gguf: ShardedGgufFile,
        num_threads: usize,
        gpu_vram_budget_bytes: u64,
        cuda_state: Option<CudaStateConfig>,
        fpga_cfg: Option<&FpgaSplitConfig>,
    ) -> Result<Self, Qwen4GgufError> {
        if fpga_cfg.is_some_and(FpgaSplitConfig::sram_only) {
            return Err(Qwen4GgufError::UnsupportedFpgaSramOnly);
        }
        let config = gguf.extract_qwen4_config().map_err(Qwen4GgufError::Gguf)?;
        let h = config.hidden_size();
        let hc = config.hyper_connection().count();
        let hc_dim = config.hc_dim();
        let lr = config.hyper_connection().low_rank();
        let vocab = config.vocab_size();
        let attn = config.attention();
        let q_dim = attn
            .num_attention_heads()
            .checked_mul(attn.head_dim())
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let q_gate_dim = q_dim
            .checked_mul(2)
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let kv_dim = attn
            .num_key_value_heads()
            .checked_mul(attn.head_dim())
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let lin = config.linear_attention();
        let key_dim = lin
            .num_key_heads()
            .checked_mul(lin.key_head_dim())
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let val_dim = lin
            .num_value_heads()
            .checked_mul(lin.value_head_dim())
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let conv_dim = key_dim
            .checked_mul(2)
            .and_then(|v| v.checked_add(val_dim))
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let nv = lin.num_value_heads();
        let moe = config.moe();
        let exp_ff = moe.expert_intermediate_size();
        let shexp_ff = moe.shared_expert_intermediate_size();
        let idx_q_dim = config
            .indexer()
            .num_heads()
            .checked_mul(config.indexer().head_dim())
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let two_h = h.checked_mul(2).ok_or(Qwen4GgufError::DimensionOverflow)?;
        let two_exp_ff = exp_ff
            .checked_mul(2)
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let qsa_merged_out = q_gate_dim
            .checked_add(kv_dim)
            .and_then(|v| v.checked_add(kv_dim))
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let gdn_merged_out = conv_dim
            .checked_add(val_dim)
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let hc_di_out = lr
            .checked_add(hc)
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let two_nv = nv.checked_mul(2).ok_or(Qwen4GgufError::DimensionOverflow)?;

        let idx_qk_fused_out = idx_q_dim
            .checked_add(config.indexer().head_dim())
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let shexp_fused_out = h
            .checked_add(shexp_ff)
            .and_then(|v| v.checked_add(shexp_ff))
            .and_then(|v| v.checked_add(1))
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let (hc_fused_in, hc_fused_out) =
            CudaBackend::hc_mix_staging_dims(hc_dim, hc, lr, MAX_BATCH_COLUMNS)
                .ok_or(Qwen4GgufError::DimensionOverflow)?;

        let max_in_dim = h
            .max(hc_dim)
            .max(hc_fused_in)
            .max(lr)
            .max(q_dim)
            .max(val_dim)
            .max(exp_ff)
            .max(shexp_ff)
            .max(two_h);
        let max_out_dim = vocab
            .max(hc_dim)
            .max(qsa_merged_out)
            .max(gdn_merged_out)
            .max(hc_di_out)
            .max(hc_fused_out)
            .max(two_exp_ff)
            .max(shexp_ff)
            .max(shexp_fused_out)
            .max(idx_q_dim)
            .max(idx_qk_fused_out)
            .max(moe.num_experts());

        let mut cuda = if gpu_vram_budget_bytes > 0 {
            Some(
                CudaBackend::initialize_with_limits(
                    0,
                    gpu_vram_budget_bytes,
                    max_in_dim,
                    max_out_dim,
                )
                .map_err(Qwen4GgufError::Backend)?,
            )
        } else {
            None
        };

        // Validate lazy PLE table on disk without reading its 11.52 GiB payload into RAM.
        let (ple_table, lazy_engram_bytes, ple_row_bytes) = if let Some(ple_spec) = config.ple() {
            let name = PLE_TABLE_TENSOR;
            let info = gguf
                .tensor(name)
                .ok_or_else(|| Qwen4GgufError::MissingTensor(name.to_owned()))?;
            let dims = info.dims();
            let qtype = info
                .ggml_type()
                .to_core_quant_type()
                .map_err(Qwen4GgufError::Gguf)?;
            let hd = ple_spec.head_dim();
            if dims.len() != 2 || dims[0] != hd as u64 || dims[1] < ple_spec.min_table_rows() {
                return Err(Qwen4GgufError::ShapeMismatch {
                    tensor: name.to_owned(),
                    expected: vec![hd as u64, ple_spec.min_table_rows()],
                    actual: dims.to_vec(),
                });
            }
            let row_bytes = qtype
                .row_bytes(hd)
                .map_err(|_| Qwen4GgufError::InvalidQuantLayout(name.to_owned()))?;
            let n_rows = dims[1];
            let expected_bytes = (row_bytes as u64)
                .checked_mul(n_rows)
                .ok_or(Qwen4GgufError::DimensionOverflow)?;
            if info.byte_len() != expected_bytes {
                return Err(Qwen4GgufError::InvalidQuantLayout(name.to_owned()));
            }
            let scale = if gguf.tensor("per_layer_token_embd.scale").is_some() {
                let s = read_f32_1d(&mut gguf, "per_layer_token_embd.scale", 1)?;
                s[0]
            } else {
                1.0_f32
            };
            (
                Some(LazyPleTable {
                    qtype,
                    head_dim: hd,
                    n_rows,
                    row_bytes,
                    scale,
                }),
                expected_bytes,
                row_bytes,
            )
        } else {
            (None, 0, 0)
        };

        // Host-resident token embeddings (gathered row-by-row); output head + output_hc prioritized
        // onto CUDA VRAM first.
        let token_embd = Q4Matrix::load_2d(&mut gguf, "token_embd.weight", h, vocab, None)?;
        let output_hc_norm = read_f32_grouped_norm(&mut gguf, "output_hc_norm.weight", h, hc)?;
        let output_hc_down = Q4Matrix::load_2d(
            &mut gguf,
            "output_hc_down.weight",
            hc_dim,
            lr,
            cuda.as_mut(),
        )?;
        let output_hc_up =
            Q4Matrix::load_2d(&mut gguf, "output_hc_up.weight", lr, hc_dim, cuda.as_mut())?;
        let output_head = if !config.tie_word_embeddings() {
            Some(Q4Matrix::load_2d(
                &mut gguf,
                "output.weight",
                h,
                vocab,
                cuda.as_mut(),
            )?)
        } else {
            None
        };

        // Load trunk blocks 0..num_layers (prioritizing QSA attention layers onto CUDA first,
        // then GDN linear attention layers; all non-expert weights across 40 layers fit in <2.5 GB).
        let num_layers = config.num_layers();
        let ple_layer = config.ple().map(|p| p.layer_index());
        let mut layer_slots: Vec<Option<Qwen4BlockWeights>> =
            (0..num_layers).map(|_| None).collect();
        for want_full in [true, false] {
            for (il, &kind) in config.layer_kinds().iter().enumerate() {
                if (kind == LayerKind::FullAttention) != want_full {
                    continue;
                }
                let blk = load_block_weights(
                    &mut gguf,
                    &config,
                    il,
                    kind,
                    ple_layer == Some(il),
                    cuda.as_mut(),
                )?;
                layer_slots[il] = Some(blk);
            }
        }
        let mut layers = Vec::with_capacity(num_layers);
        for slot in layer_slots {
            layers
                .push(slot.ok_or_else(|| Qwen4GgufError::MissingTensor("trunk layer".to_owned()))?);
        }
        let fpga = fpga_cfg
            .map(|cfg| place_experts_on_fpga(cfg, &layers, &config))
            .transpose()?
            .flatten();

        // Allocate GPU-resident GDN states (65.9 MiB active + 65.9 MiB snapshot across 30 layers)
        // ahead of optional MTP weights so linear-attention recurrence never falls back to scalar CPU.
        let mut cuda_gdn_layers = vec![None; num_layers];
        let mut cuda_gdn_handles = Vec::new();
        let mut cuda_gdn_count = 0usize;
        if let Some(gpu) = cuda.as_mut() {
            for (il, blk) in layers.iter().enumerate() {
                if let Qwen4MixerWeights::Linear {
                    conv1d,
                    dt_bias,
                    a_param,
                    norm,
                    ..
                } = &blk.mixer
                    && let Ok(handle) =
                        gpu.alloc_gdn_layer(lin, conv1d, a_param, dt_bias, norm, true)
                {
                    cuda_gdn_layers[il] = Some(handle);
                    cuda_gdn_handles.push(handle);
                    cuda_gdn_count += 1;
                }
            }
        }

        // Load optional MTP block (`blk.{num_layers}`) if configured AND present in the GGUF.
        let mtp = if config.mtp().num_hidden_layers() > 0
            && gguf
                .tensor(&format!("blk.{num_layers}.nextn.enorm.weight"))
                .is_some()
        {
            let il = num_layers;
            let enorm = read_f32_1d(&mut gguf, &format!("blk.{il}.nextn.enorm.weight"), h)?;
            let hnorm = read_f32_1d(&mut gguf, &format!("blk.{il}.nextn.hnorm.weight"), hc_dim)?;
            let eh_proj = Q4Matrix::load_2d(
                &mut gguf,
                &format!("blk.{il}.nextn.eh_proj.weight"),
                two_h,
                h,
                cuda.as_mut(),
            )?;
            let hc_head_norm = read_f32_grouped_norm(
                &mut gguf,
                &format!("blk.{il}.nextn.hc_head_norm.weight"),
                h,
                hc,
            )?;
            let hc_head_down = Q4Matrix::load_2d(
                &mut gguf,
                &format!("blk.{il}.nextn.hc_head_down.weight"),
                hc_dim,
                lr,
                cuda.as_mut(),
            )?;
            let hc_head_up = Q4Matrix::load_2d(
                &mut gguf,
                &format!("blk.{il}.nextn.hc_head_up.weight"),
                lr,
                hc_dim,
                cuda.as_mut(),
            )?;
            let block = load_block_weights(
                &mut gguf,
                &config,
                il,
                LayerKind::FullAttention,
                false,
                cuda.as_mut(),
            )?;
            Some(Qwen4MtpWeights {
                enorm,
                hnorm,
                eh_proj,
                hc_head_norm,
                hc_head_down,
                hc_head_up,
                block,
            })
        } else {
            None
        };

        // Allocate GPU-resident QSA KV caches + QSA Indexer pooled-key caches (10 trunk + optional
        // MTP) within remaining VRAM budget so long-context sparse attention stays off the CPU.
        let mut cuda_qsa_kv_layers = vec![None; num_layers];
        let mut cuda_qsa_kv_count = 0usize;
        let mut cuda_qsa_idx_layers = vec![None; num_layers];
        let mut cuda_qsa_idx_count = 0usize;
        let mut cuda_mtp_kv = None;
        let mut cuda_mtp_idx = None;
        if let (Some(gpu), Some(st)) = (cuda.as_mut(), cuda_state)
            && st.accel_qsa
        {
            let idx_spec = config.indexer();
            let max_blocks = (st.max_seq_len / idx_spec.compress_ratio()).max(1);
            let max_sel = idx_spec.max_selected_positions().min(st.max_seq_len).max(1);
            for (il, &kind) in config.layer_kinds().iter().enumerate() {
                if kind == LayerKind::FullAttention
                    && let Ok(kv_h) =
                        gpu.alloc_kv_layer_sparse(attn, st.max_seq_len, st.kv_precision, max_sel)
                {
                    cuda_qsa_kv_layers[il] = Some(kv_h);
                    cuda_qsa_kv_count += 1;
                    if let Ok(idx_h) = gpu.alloc_qsa_indexer_layer(
                        max_blocks,
                        idx_spec.num_heads(),
                        idx_spec.head_dim(),
                    ) {
                        cuda_qsa_idx_layers[il] = Some(idx_h);
                        cuda_qsa_idx_count += 1;
                    }
                }
            }
            if mtp.is_some()
                && let Ok(kv_h) =
                    gpu.alloc_kv_layer_sparse(attn, st.max_seq_len, st.kv_precision, max_sel)
            {
                cuda_mtp_kv = Some(kv_h);
                if let Ok(idx_h) = gpu.alloc_qsa_indexer_layer(
                    max_blocks,
                    idx_spec.num_heads(),
                    idx_spec.head_dim(),
                ) {
                    cuda_mtp_idx = Some(idx_h);
                }
            }
        }

        let mut resident_bytes = token_embd.resident_bytes()
            + output_hc_norm.len() * 4
            + output_hc_down.resident_bytes()
            + output_hc_up.resident_bytes()
            + output_head.as_ref().map_or(0, Q4Matrix::resident_bytes);
        for blk in &layers {
            resident_bytes += blk.resident_bytes();
        }
        if let Some(ref m) = mtp {
            resident_bytes += m.resident_bytes();
        }

        let cpu = CpuBackend::host_ddr5_profile_with_threads(max_out_dim, num_threads)
            .map_err(Qwen4GgufError::Backend)?;
        let max_q8k_sb = max_in_dim.div_ceil(QK_K);
        let top_k = moe.experts_per_tok();
        let max_batch_slots = MAX_BATCH_COLUMNS
            .checked_mul(top_k)
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let moe_q8k_len = max_batch_slots
            .checked_mul(exp_ff.div_ceil(QK_K))
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let q8k_len = MAX_BATCH_COLUMNS
            .checked_mul(max_q8k_sb)
            .ok_or(Qwen4GgufError::DimensionOverflow)?
            .max(moe_q8k_len);
        let moe_hidden_len = max_batch_slots
            .checked_mul(exp_ff)
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let n_exp = moe.num_experts();
        let merged_max_cols = qsa_merged_out
            .max(gdn_merged_out)
            .max(hc_di_out)
            .max(two_nv);
        let merged_len = MAX_BATCH_COLUMNS
            .checked_mul(merged_max_cols)
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let shexp_buf_len = MAX_BATCH_COLUMNS
            .checked_mul(shexp_ff)
            .ok_or(Qwen4GgufError::DimensionOverflow)?;
        let shexp_down_len = MAX_BATCH_COLUMNS
            .checked_mul(h)
            .ok_or(Qwen4GgufError::DimensionOverflow)?;

        Ok(Self {
            config,
            gguf,
            ple_table,
            cpu,
            cuda,
            token_embd,
            output_hc_norm,
            output_hc_down,
            output_hc_up,
            output_head,
            layers,
            cuda_gdn_layers,
            cuda_gdn_handles,
            cuda_gdn_count,
            cuda_qsa_kv_layers,
            cuda_qsa_kv_count,
            cuda_qsa_idx_layers,
            cuda_qsa_idx_count,
            cuda_mtp_kv,
            cuda_mtp_idx,
            mtp,
            resident_bytes,
            lazy_engram_bytes,
            q8k_scratch: vec![Q8KBlock::zero(); q8k_len],
            merged_scratch: vec![0.0_f32; merged_len],
            moe_hidden_buf: vec![0.0_f32; moe_hidden_len],
            moe_exp_map: vec![usize::MAX; n_exp],
            moe_uniq_exps: vec![0usize; max_batch_slots],
            moe_group_counts: vec![0usize; max_batch_slots],
            moe_group_offsets: vec![0usize; max_batch_slots + 1],
            moe_group_cursors: vec![0usize; max_batch_slots],
            moe_group_slots: vec![0usize; max_batch_slots],
            moe_slot_cols: vec![0u32; max_batch_slots],
            moe_slot_ids: vec![0u32; max_batch_slots],
            shexp_gate_buf: vec![0.0_f32; shexp_buf_len],
            shexp_up_buf: vec![0.0_f32; shexp_buf_len],
            shexp_down_buf: vec![0.0_f32; shexp_down_len],
            shexp_gate_scores: [0.0_f32; MAX_BATCH_COLUMNS],
            ple_row_buf: vec![0u8; ple_row_bytes],
            fpga,
            moe_counters: MoeCallCounters::default(),
        })
    }

    #[must_use]
    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    #[must_use]
    pub const fn resident_weight_bytes(&self) -> usize {
        self.resident_bytes
    }

    #[must_use]
    pub const fn lazy_engram_bytes(&self) -> u64 {
        self.lazy_engram_bytes
    }

    #[must_use]
    pub const fn num_threads(&self) -> usize {
        self.cpu.num_threads()
    }

    #[must_use]
    pub const fn avx2_enabled(&self) -> bool {
        self.cpu.avx2_enabled()
    }

    /// The FPGA expert split, when `--fpga-dev` was given.
    #[must_use]
    pub const fn fpga_split(&self) -> Option<&MoeFpgaSplit> {
        self.fpga.as_ref()
    }

    /// FPGA counters since the last [`Self::reset_moe_stats`].
    #[must_use]
    pub fn fpga_moe_stats(&self) -> Option<MoeFpgaStats> {
        self.fpga.as_ref().map(MoeFpgaSplit::stats)
    }

    /// Grouped routed-expert call counters since the last [`Self::reset_moe_stats`].
    #[must_use]
    pub const fn moe_counters(&self) -> MoeCallCounters {
        self.moe_counters
    }

    pub fn reset_moe_stats(&mut self) {
        self.moe_counters = MoeCallCounters::default();
        if let Some(f) = self.fpga.as_mut() {
            f.reset_stats();
        }
    }

    #[must_use]
    pub fn cuda_target(&self) -> Option<&fwe_backend_cuda::nvrtc::CudaTarget> {
        self.cuda.as_ref().map(CudaBackend::target)
    }

    #[must_use]
    pub fn cuda_vram_allocated_bytes(&self) -> u64 {
        self.cuda
            .as_ref()
            .map_or(0, CudaBackend::vram_allocated_bytes)
    }

    #[must_use]
    pub const fn cuda_gdn_layers(&self) -> usize {
        self.cuda_gdn_count
    }

    #[must_use]
    pub const fn cuda_qsa_kv_layers(&self) -> usize {
        self.cuda_qsa_kv_count
    }

    #[must_use]
    pub const fn cuda_qsa_idx_layers(&self) -> usize {
        self.cuda_qsa_idx_count
    }

    #[must_use]
    pub const fn cuda_mtp_qsa_active(&self) -> bool {
        self.cuda_mtp_kv.is_some()
    }

    /// One column's routed experts on the CPU (gate+up+SwiGLU, then down and weighted sum).
    fn execute_moe_routed_experts_cpu(
        &mut self,
        layer: usize,
        x_col: &[f32],
        expert_indices: &[usize],
        expert_weights: &[f32],
        out_col: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let moe_spec = self.config.moe();
        let ff = moe_spec.expert_intermediate_size();
        let n_exp = moe_spec.num_experts();
        let max_top_k = moe_spec.experts_per_tok();
        let h = self.config.hidden_size();
        let active_k = expert_indices.len();
        if active_k != expert_weights.len() {
            return Err(Qwen4RunnerError::Backend(
                "MoE expert_indices and expert_weights length mismatch".to_owned(),
            ));
        }
        if active_k > max_top_k {
            return Err(Qwen4RunnerError::Backend(
                "MoE active expert count exceeds configured top_k".to_owned(),
            ));
        }
        if x_col.len() != h || out_col.len() != h {
            return Err(Qwen4RunnerError::Backend(
                "MoE routed expert input/output length mismatch".to_owned(),
            ));
        }
        let blk = if layer < self.layers.len() {
            &self.layers[layer]
        } else if layer == self.layers.len() {
            &self
                .mtp
                .as_ref()
                .ok_or(Qwen4RunnerError::MtpNotSupported)?
                .block
        } else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        if active_k == 0 {
            out_col.fill(0.0);
            return Ok(());
        }

        let (gate_mat, gate_rows, gate_off, up_mat, up_rows, up_off, needs_x_q8k) =
            match &blk.moe.gate_up_exps {
                MoeGateUpExps::Merged(exps) => {
                    let m = exps.as_moe_matrix();
                    (m, 2 * ff, 0, m, 2 * ff, ff, exps.is_iq4_xs())
                }
                MoeGateUpExps::Separate { gate, up } => (
                    gate.as_moe_matrix(),
                    ff,
                    0,
                    up.as_moe_matrix(),
                    ff,
                    0,
                    gate.is_iq4_xs() || up.is_iq4_xs(),
                ),
            };
        let x_q8k = if needs_x_q8k {
            if !h.is_multiple_of(QK_K) {
                return Err(Qwen4RunnerError::Backend(
                    "IQ4_XS MoE gate+up hidden_size is not a multiple of QK_K".to_owned(),
                ));
            }
            Some(quantize_q8k_into(
                &mut self.cpu,
                x_col,
                h,
                1,
                h / QK_K,
                &mut self.q8k_scratch,
            )?)
        } else {
            None
        };
        let hidden_len = active_k * ff;
        self.cpu
            .execute_moe_gate_up_swiglu(
                gate_mat,
                gate_rows,
                gate_off,
                up_mat,
                up_rows,
                up_off,
                h,
                ff,
                n_exp,
                expert_indices,
                x_col,
                x_q8k,
                &mut self.moe_hidden_buf[..hidden_len],
            )
            .map_err(|err| Qwen4RunnerError::Backend(format!("MoE gate+up SwiGLU: {err}")))?;

        let down_mat = blk.moe.down_exps.as_moe_matrix();
        let hidden_q8k = if blk.moe.down_exps.is_iq4_xs() {
            if !ff.is_multiple_of(QK_K) {
                return Err(Qwen4RunnerError::Backend(
                    "IQ4_XS MoE down expert_intermediate_size is not a multiple of QK_K".to_owned(),
                ));
            }
            Some(quantize_q8k_into(
                &mut self.cpu,
                &self.moe_hidden_buf[..hidden_len],
                ff,
                active_k,
                ff / QK_K,
                &mut self.q8k_scratch,
            )?)
        } else {
            None
        };
        self.cpu
            .execute_moe_down_weighted_sum(
                down_mat,
                ff,
                h,
                n_exp,
                expert_indices,
                expert_weights,
                &self.moe_hidden_buf[..hidden_len],
                hidden_q8k,
                out_col,
            )
            .map_err(|err| Qwen4RunnerError::Backend(format!("MoE down sum: {err}")))
    }

    fn block(&self, layer: usize) -> Result<&Qwen4BlockWeights, Qwen4RunnerError> {
        if layer < self.layers.len() {
            Ok(&self.layers[layer])
        } else if layer == self.layers.len() {
            self.mtp
                .as_ref()
                .map(|m| &m.block)
                .ok_or(Qwen4RunnerError::MtpNotSupported)
        } else {
            Err(Qwen4RunnerError::LayerKindMismatch { layer })
        }
    }
}

fn quantize_q8k_into<'a>(
    cpu: &mut CpuBackend,
    input: &[f32],
    in_dim: usize,
    k: usize,
    sb_per_row: usize,
    q8k_scratch: &'a mut [Q8KBlock],
) -> Result<&'a [Q8KBlock], Qwen4RunnerError> {
    cpu.quantize_q8k_columns(input, in_dim, k, sb_per_row, q8k_scratch)
        .map_err(|err| Qwen4RunnerError::Backend(format!("Q8_K quantize: {err}")))
}

/// GGUF name of the lazily read Engram table.
const PLE_TABLE_TENSOR: &str = "per_layer_token_embd.weight";

/// Byte offset of Engram row `row` inside the table, rejecting rows at or past `n_rows`.
fn ple_row_byte_offset(row: u64, n_rows: u64, row_bytes: usize) -> Result<u64, Qwen4RunnerError> {
    if row >= n_rows {
        return Err(Qwen4RunnerError::Backend(format!(
            "PLE row index {row} out of range ({n_rows})"
        )));
    }
    row.checked_mul(row_bytes as u64)
        .ok_or_else(|| Qwen4RunnerError::Backend("PLE byte offset overflow".to_owned()))
}

fn execute_q4_matrix(
    mat: &Q4Matrix,
    cpu: &mut CpuBackend,
    cuda: Option<&mut CudaBackend>,
    q8k_scratch: &mut [Q8KBlock],
    input: &[f32],
    k: usize,
    output: &mut [f32],
) -> Result<(), Qwen4RunnerError> {
    let cols = ColumnBatch::new(k).map_err(|_| Qwen4RunnerError::InvalidBatchColumns {
        actual: k,
        max: MAX_BATCH_COLUMNS,
    })?;
    match mat {
        Q4Matrix::Cuda {
            handle,
            in_dim,
            out_dim,
            ..
        } => {
            let expected_in = k
                .checked_mul(*in_dim)
                .ok_or_else(|| Qwen4RunnerError::Backend("CUDA input size overflow".to_owned()))?;
            let expected_out = k
                .checked_mul(*out_dim)
                .ok_or_else(|| Qwen4RunnerError::Backend("CUDA output size overflow".to_owned()))?;
            if input.len() != expected_in || output.len() != expected_out {
                return Err(Qwen4RunnerError::Backend(
                    "CUDA matrix input/output dimension mismatch".to_owned(),
                ));
            }
            let gpu =
                cuda.ok_or_else(|| Qwen4RunnerError::Backend("CUDA backend missing".to_owned()))?;
            gpu.execute_matrix_k_columns(*handle, cols, input, output)
                .map_err(|err| Qwen4RunnerError::Backend(format!("CUDA matmul: {err}")))
        }
        Q4Matrix::Iq4Xs {
            blocks,
            in_dim,
            out_dim,
            sb_per_row,
        } => {
            let expected_in = k.checked_mul(*in_dim).ok_or_else(|| {
                Qwen4RunnerError::Backend("IQ4_XS input size overflow".to_owned())
            })?;
            let expected_out = k.checked_mul(*out_dim).ok_or_else(|| {
                Qwen4RunnerError::Backend("IQ4_XS output size overflow".to_owned())
            })?;
            if input.len() != expected_in || output.len() != expected_out {
                return Err(Qwen4RunnerError::Backend(
                    "IQ4_XS matrix input/output dimension mismatch".to_owned(),
                ));
            }
            let act = quantize_q8k_into(cpu, input, *in_dim, k, *sb_per_row, q8k_scratch)?;
            cpu.execute_iq4_xs_direct(blocks, act, *sb_per_row, *out_dim, cols, output)
                .map_err(|err| Qwen4RunnerError::Backend(format!("CPU IQ4_XS matmul: {err}")))
        }
        Q4Matrix::Mixed {
            qtype,
            raw,
            in_dim,
            out_dim,
            ..
        } => {
            let expected_in = k
                .checked_mul(*in_dim)
                .ok_or_else(|| Qwen4RunnerError::Backend("mixed input size overflow".to_owned()))?;
            let expected_out = k.checked_mul(*out_dim).ok_or_else(|| {
                Qwen4RunnerError::Backend("mixed output size overflow".to_owned())
            })?;
            if input.len() != expected_in || output.len() != expected_out {
                return Err(Qwen4RunnerError::Backend(
                    "mixed matrix input/output dimension mismatch".to_owned(),
                ));
            }
            cpu.execute_mixed_quant_k_columns(*qtype, raw, *in_dim, *out_dim, cols, input, output)
                .map_err(|err| Qwen4RunnerError::Backend(format!("CPU mixed matmul: {err}")))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_merged_split_2(
    mat: &Q4Matrix,
    dim_a: usize,
    dim_b: usize,
    cpu: &mut CpuBackend,
    cuda: Option<&mut CudaBackend>,
    q8k_scratch: &mut [Q8KBlock],
    merged_scratch: &mut [f32],
    input: &[f32],
    k: usize,
    out_a: &mut [f32],
    out_b: &mut [f32],
) -> Result<(), Qwen4RunnerError> {
    let _ = ColumnBatch::new(k).map_err(|_| Qwen4RunnerError::InvalidBatchColumns {
        actual: k,
        max: MAX_BATCH_COLUMNS,
    })?;
    let total = dim_a
        .checked_add(dim_b)
        .ok_or_else(|| Qwen4RunnerError::Backend("merged split dimension overflow".to_owned()))?;
    let total_elems = k
        .checked_mul(total)
        .ok_or_else(|| Qwen4RunnerError::Backend("merged split size overflow".to_owned()))?;
    let expected_a = k
        .checked_mul(dim_a)
        .ok_or_else(|| Qwen4RunnerError::Backend("merged split output A overflow".to_owned()))?;
    let expected_b = k
        .checked_mul(dim_b)
        .ok_or_else(|| Qwen4RunnerError::Backend("merged split output B overflow".to_owned()))?;
    if out_a.len() != expected_a || out_b.len() != expected_b {
        return Err(Qwen4RunnerError::Backend(
            "merged split output slice length mismatch".to_owned(),
        ));
    }
    if merged_scratch.len() < total_elems {
        return Err(Qwen4RunnerError::Backend(
            "merged projection scratch under-allocated".to_owned(),
        ));
    }
    let buf = &mut merged_scratch[..total_elems];
    execute_q4_matrix(mat, cpu, cuda, q8k_scratch, input, k, buf)?;
    for col in 0..k {
        let src = &buf[col * total..(col + 1) * total];
        out_a[col * dim_a..(col + 1) * dim_a].copy_from_slice(&src[..dim_a]);
        out_b[col * dim_b..(col + 1) * dim_b].copy_from_slice(&src[dim_a..]);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn execute_merged_split_3(
    mat: &Q4Matrix,
    dim_a: usize,
    dim_b: usize,
    dim_c: usize,
    cpu: &mut CpuBackend,
    cuda: Option<&mut CudaBackend>,
    q8k_scratch: &mut [Q8KBlock],
    merged_scratch: &mut [f32],
    input: &[f32],
    k: usize,
    out_a: &mut [f32],
    out_b: &mut [f32],
    out_c: &mut [f32],
) -> Result<(), Qwen4RunnerError> {
    let _ = ColumnBatch::new(k).map_err(|_| Qwen4RunnerError::InvalidBatchColumns {
        actual: k,
        max: MAX_BATCH_COLUMNS,
    })?;
    let ab = dim_a
        .checked_add(dim_b)
        .ok_or_else(|| Qwen4RunnerError::Backend("merged split3 dimension overflow".to_owned()))?;
    let total = ab
        .checked_add(dim_c)
        .ok_or_else(|| Qwen4RunnerError::Backend("merged split3 dimension overflow".to_owned()))?;
    let total_elems = k
        .checked_mul(total)
        .ok_or_else(|| Qwen4RunnerError::Backend("merged split3 size overflow".to_owned()))?;
    let expected_a = k
        .checked_mul(dim_a)
        .ok_or_else(|| Qwen4RunnerError::Backend("merged split3 output A overflow".to_owned()))?;
    let expected_b = k
        .checked_mul(dim_b)
        .ok_or_else(|| Qwen4RunnerError::Backend("merged split3 output B overflow".to_owned()))?;
    let expected_c = k
        .checked_mul(dim_c)
        .ok_or_else(|| Qwen4RunnerError::Backend("merged split3 output C overflow".to_owned()))?;
    if out_a.len() != expected_a || out_b.len() != expected_b || out_c.len() != expected_c {
        return Err(Qwen4RunnerError::Backend(
            "merged split3 output slice length mismatch".to_owned(),
        ));
    }
    if merged_scratch.len() < total_elems {
        return Err(Qwen4RunnerError::Backend(
            "merged projection scratch under-allocated".to_owned(),
        ));
    }
    let buf = &mut merged_scratch[..total_elems];
    execute_q4_matrix(mat, cpu, cuda, q8k_scratch, input, k, buf)?;
    for col in 0..k {
        let src = &buf[col * total..(col + 1) * total];
        out_a[col * dim_a..(col + 1) * dim_a].copy_from_slice(&src[..dim_a]);
        out_b[col * dim_b..(col + 1) * dim_b].copy_from_slice(&src[dim_a..ab]);
        out_c[col * dim_c..(col + 1) * dim_c].copy_from_slice(&src[ab..]);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn project_hc_di_helper(
    hc_di: &HcDownInject,
    lr: usize,
    hc: usize,
    cpu: &mut CpuBackend,
    mut cuda: Option<&mut CudaBackend>,
    q8k_scratch: &mut [Q8KBlock],
    merged_scratch: &mut [f32],
    normed_streams: &[f32],
    k: usize,
    down_out: &mut [f32],
    inject_out: &mut [f32],
) -> Result<(), Qwen4RunnerError> {
    match hc_di {
        HcDownInject::Merged(m) => execute_merged_split_2(
            m,
            lr,
            hc,
            cpu,
            cuda,
            q8k_scratch,
            merged_scratch,
            normed_streams,
            k,
            down_out,
            inject_out,
        ),
        HcDownInject::Separate { down, inject } => {
            execute_q4_matrix(
                down,
                cpu,
                cuda.as_deref_mut(),
                q8k_scratch,
                normed_streams,
                k,
                down_out,
            )?;
            execute_q4_matrix(
                inject,
                cpu,
                cuda,
                q8k_scratch,
                normed_streams,
                k,
                inject_out,
            )
        }
    }
}

impl Qwen4WeightProvider for Qwen4GgufModel {
    fn rms_norm_convention(&self) -> RmsNormConvention {
        RmsNormConvention::Effective
    }

    fn hc_combine(
        &self,
        streams: &mut [f32],
        alpha: &[f32],
        sublayer_out: &[f32],
    ) -> Result<(), Qwen4RunnerError> {
        self.cpu.hc_combine_in_place(streams, alpha, sublayer_out)?;
        Ok(())
    }

    fn gdn_decay_convention(&self) -> GdnDecayConvention {
        GdnDecayConvention::NegExpA
    }

    fn gdn_head_mapping(&self) -> GdnHeadMapping {
        GdnHeadMapping::Cyclic
    }

    fn embed_tokens(&mut self, token_ids: &[u32], out: &mut [f32]) -> Result<(), Qwen4RunnerError> {
        let h = self.config.hidden_size();
        let expected_out = token_ids
            .len()
            .checked_mul(h)
            .ok_or_else(|| Qwen4RunnerError::Backend("embed_tokens size overflow".to_owned()))?;
        if out.len() != expected_out {
            return Err(Qwen4RunnerError::Backend(
                "embed_tokens output length mismatch".to_owned(),
            ));
        }
        for (col, &tid) in token_ids.iter().enumerate() {
            let dst = &mut out[col * h..(col + 1) * h];
            self.token_embd.dequantize_row_into(tid as usize, dst)?;
            if dst.iter().any(|v| !v.is_finite()) {
                return Err(Qwen4RunnerError::Backend(format!(
                    "non-finite token embedding for token_id {tid}"
                )));
            }
        }
        Ok(())
    }

    fn ple_lookup_concat(
        &mut self,
        row_indices: &[u64],
        out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let Some(ref tbl) = self.ple_table else {
            return Err(Qwen4RunnerError::MissingPleState);
        };
        let hd = tbl.head_dim;
        let expected_out = row_indices
            .len()
            .checked_mul(hd)
            .ok_or_else(|| Qwen4RunnerError::Backend("PLE gather size overflow".to_owned()))?;
        if out.len() != expected_out {
            return Err(Qwen4RunnerError::Backend(
                "PLE gather output length mismatch".to_owned(),
            ));
        }
        // Ask the kernel for every row of this gather first so the reads below overlap in the
        // NVMe queue instead of paying one full device round trip each.
        for &row in row_indices {
            let byte_off = ple_row_byte_offset(row, tbl.n_rows, tbl.row_bytes)?;
            self.gguf
                .advise_tensor_slice_willneed(
                    PLE_TABLE_TENSOR,
                    byte_off,
                    self.ple_row_buf.len() as u64,
                )
                .map_err(|err| Qwen4RunnerError::Backend(format!("PLE fadvise: {err}")))?;
        }
        for (idx, &row) in row_indices.iter().enumerate() {
            let byte_off = ple_row_byte_offset(row, tbl.n_rows, tbl.row_bytes)?;
            self.gguf
                .read_tensor_slice_at(PLE_TABLE_TENSOR, byte_off, &mut self.ple_row_buf)
                .map_err(|err| Qwen4RunnerError::Backend(format!("PLE pread: {err}")))?;
            let dst = &mut out[idx * hd..(idx + 1) * hd];
            dequantize_row(tbl.qtype, &self.ple_row_buf, dst)
                .map_err(|err| Qwen4RunnerError::Backend(format!("PLE dequant: {err}")))?;
            if tbl.scale != 1.0_f32 {
                for v in dst.iter_mut() {
                    *v *= tbl.scale;
                }
            }
            if dst.iter().any(|v| !v.is_finite()) {
                return Err(Qwen4RunnerError::Backend(format!(
                    "non-finite PLE embedding at row {row}"
                )));
            }
        }
        Ok(())
    }

    fn hc_attn_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
        Ok(&self.block(layer)?.hc_attn.norm)
    }

    fn project_hc_attn_down_inject(
        &mut self,
        layer: usize,
        normed_streams: &[f32],
        k: usize,
        down_out: &mut [f32],
        inject_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let lr = self.config.hyper_connection().low_rank();
        let hc = self.config.hyper_connection().count();
        let blk = if layer < self.layers.len() {
            &self.layers[layer]
        } else if layer == self.layers.len() {
            &self
                .mtp
                .as_ref()
                .ok_or(Qwen4RunnerError::MtpNotSupported)?
                .block
        } else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        project_hc_di_helper(
            &blk.hc_attn.down_inject,
            lr,
            hc,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            &mut self.merged_scratch,
            normed_streams,
            k,
            down_out,
            inject_out,
        )
    }

    fn project_hc_attn_up(
        &mut self,
        layer: usize,
        low_rank: &[f32],
        k: usize,
        up_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let blk = if layer < self.layers.len() {
            &self.layers[layer]
        } else if layer == self.layers.len() {
            &self
                .mtp
                .as_ref()
                .ok_or(Qwen4RunnerError::MtpNotSupported)?
                .block
        } else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        execute_q4_matrix(
            &blk.hc_attn.up,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            low_rank,
            k,
            up_out,
        )
    }

    fn hc_ffn_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
        Ok(&self.block(layer)?.hc_ffn.norm)
    }

    fn project_hc_ffn_down_inject(
        &mut self,
        layer: usize,
        normed_streams: &[f32],
        k: usize,
        down_out: &mut [f32],
        inject_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let lr = self.config.hyper_connection().low_rank();
        let hc = self.config.hyper_connection().count();
        let blk = if layer < self.layers.len() {
            &self.layers[layer]
        } else if layer == self.layers.len() {
            &self
                .mtp
                .as_ref()
                .ok_or(Qwen4RunnerError::MtpNotSupported)?
                .block
        } else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        project_hc_di_helper(
            &blk.hc_ffn.down_inject,
            lr,
            hc,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            &mut self.merged_scratch,
            normed_streams,
            k,
            down_out,
            inject_out,
        )
    }

    fn project_hc_ffn_up(
        &mut self,
        layer: usize,
        low_rank: &[f32],
        k: usize,
        up_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let blk = if layer < self.layers.len() {
            &self.layers[layer]
        } else if layer == self.layers.len() {
            &self
                .mtp
                .as_ref()
                .ok_or(Qwen4RunnerError::MtpNotSupported)?
                .block
        } else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        execute_q4_matrix(
            &blk.hc_ffn.up,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            low_rank,
            k,
            up_out,
        )
    }

    fn output_hc_norm_weight(&self) -> Result<&[f32], Qwen4RunnerError> {
        Ok(&self.output_hc_norm)
    }

    fn project_output_hc_down(
        &mut self,
        normed_streams: &[f32],
        k: usize,
        down_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        execute_q4_matrix(
            &self.output_hc_down,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            normed_streams,
            k,
            down_out,
        )
    }

    fn project_output_hc_up(
        &mut self,
        low_rank: &[f32],
        k: usize,
        up_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        execute_q4_matrix(
            &self.output_hc_up,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            low_rank,
            k,
            up_out,
        )
    }

    fn project_ple_kv(
        &mut self,
        layer: usize,
        ple_emb: &[f32],
        k: usize,
        key_out: &mut [f32],
        value_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let ple = self
            .layers
            .get(layer)
            .and_then(|b| b.ple.as_ref())
            .ok_or(Qwen4RunnerError::MissingPleState)?;
        execute_q4_matrix(
            &ple.key,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            ple_emb,
            k,
            key_out,
        )?;
        execute_q4_matrix(
            &ple.value,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            ple_emb,
            k,
            value_out,
        )
    }

    fn ple_norm_key_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
        self.layers
            .get(layer)
            .and_then(|b| b.ple.as_ref())
            .map(|p| p.norm_key.as_slice())
            .ok_or(Qwen4RunnerError::MissingPleState)
    }

    fn ple_norm_query_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
        self.layers
            .get(layer)
            .and_then(|b| b.ple.as_ref())
            .map(|p| p.norm_query.as_slice())
            .ok_or(Qwen4RunnerError::MissingPleState)
    }

    fn ple_norm_conv_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
        self.layers
            .get(layer)
            .and_then(|b| b.ple.as_ref())
            .map(|p| p.norm_conv.as_slice())
            .ok_or(Qwen4RunnerError::MissingPleState)
    }

    fn ple_conv1d_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
        self.layers
            .get(layer)
            .and_then(|b| b.ple.as_ref())
            .map(|p| p.conv1d.as_slice())
            .ok_or(Qwen4RunnerError::MissingPleState)
    }

    fn project_linear_qkv_gate(
        &mut self,
        layer: usize,
        x: &[f32],
        k: usize,
        qkv_out: &mut [f32],
        z_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let lin = self.config.linear_attention();
        let val_dim = lin.num_value_heads() * lin.value_head_dim();
        let conv_dim = 2 * lin.num_key_heads() * lin.key_head_dim() + val_dim;
        let blk = self
            .layers
            .get(layer)
            .ok_or(Qwen4RunnerError::LayerKindMismatch { layer })?;
        let Qwen4MixerWeights::Linear { qkv_gate, .. } = &blk.mixer else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        match qkv_gate {
            GdnQkvGateWeights::Merged(m) => execute_merged_split_2(
                m,
                conv_dim,
                val_dim,
                &mut self.cpu,
                self.cuda.as_mut(),
                &mut self.q8k_scratch,
                &mut self.merged_scratch,
                x,
                k,
                qkv_out,
                z_out,
            ),
            GdnQkvGateWeights::Separate { qkv, gate } => {
                execute_q4_matrix(
                    qkv,
                    &mut self.cpu,
                    self.cuda.as_mut(),
                    &mut self.q8k_scratch,
                    x,
                    k,
                    qkv_out,
                )?;
                execute_q4_matrix(
                    gate,
                    &mut self.cpu,
                    self.cuda.as_mut(),
                    &mut self.q8k_scratch,
                    x,
                    k,
                    z_out,
                )
            }
        }
    }

    fn project_linear_beta_alpha(
        &mut self,
        layer: usize,
        x: &[f32],
        k: usize,
        beta_out: &mut [f32],
        alpha_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let nv = self.config.linear_attention().num_value_heads();
        let blk = self
            .layers
            .get(layer)
            .ok_or(Qwen4RunnerError::LayerKindMismatch { layer })?;
        let Qwen4MixerWeights::Linear { beta_alpha, .. } = &blk.mixer else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        match beta_alpha {
            GdnBetaAlphaWeights::Merged(m) => execute_merged_split_2(
                m,
                nv,
                nv,
                &mut self.cpu,
                self.cuda.as_mut(),
                &mut self.q8k_scratch,
                &mut self.merged_scratch,
                x,
                k,
                beta_out,
                alpha_out,
            ),
            GdnBetaAlphaWeights::Separate { beta, alpha } => {
                execute_q4_matrix(
                    beta,
                    &mut self.cpu,
                    self.cuda.as_mut(),
                    &mut self.q8k_scratch,
                    x,
                    k,
                    beta_out,
                )?;
                execute_q4_matrix(
                    alpha,
                    &mut self.cpu,
                    self.cuda.as_mut(),
                    &mut self.q8k_scratch,
                    x,
                    k,
                    alpha_out,
                )
            }
        }
    }

    fn linear_conv1d_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
        match &self.block(layer)?.mixer {
            Qwen4MixerWeights::Linear { conv1d, .. } => Ok(conv1d),
            Qwen4MixerWeights::Full { .. } => Err(Qwen4RunnerError::LayerKindMismatch { layer }),
        }
    }

    fn linear_a_param(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
        match &self.block(layer)?.mixer {
            Qwen4MixerWeights::Linear { a_param, .. } => Ok(a_param),
            Qwen4MixerWeights::Full { .. } => Err(Qwen4RunnerError::LayerKindMismatch { layer }),
        }
    }

    fn linear_dt_bias(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
        match &self.block(layer)?.mixer {
            Qwen4MixerWeights::Linear { dt_bias, .. } => Ok(dt_bias),
            Qwen4MixerWeights::Full { .. } => Err(Qwen4RunnerError::LayerKindMismatch { layer }),
        }
    }

    fn linear_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
        match &self.block(layer)?.mixer {
            Qwen4MixerWeights::Linear { norm, .. } => Ok(norm),
            Qwen4MixerWeights::Full { .. } => Err(Qwen4RunnerError::LayerKindMismatch { layer }),
        }
    }

    fn project_linear_out(
        &mut self,
        layer: usize,
        y: &[f32],
        k: usize,
        out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let blk = self
            .layers
            .get(layer)
            .ok_or(Qwen4RunnerError::LayerKindMismatch { layer })?;
        let Qwen4MixerWeights::Linear { out: out_mat, .. } = &blk.mixer else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        execute_q4_matrix(
            out_mat,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            y,
            k,
            out,
        )
    }

    fn project_qsa_qkv(
        &mut self,
        layer: usize,
        x: &[f32],
        k: usize,
        q_gate_out: &mut [f32],
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let attn = self.config.attention();
        let q_gate_dim = 2 * attn.num_attention_heads() * attn.head_dim();
        let kv_dim = attn.num_key_value_heads() * attn.head_dim();
        let blk = if layer < self.layers.len() {
            &self.layers[layer]
        } else if layer == self.layers.len() {
            &self
                .mtp
                .as_ref()
                .ok_or(Qwen4RunnerError::MtpNotSupported)?
                .block
        } else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        let Qwen4MixerWeights::Full { qkv, .. } = &blk.mixer else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        match qkv {
            QsaQkvWeights::Merged(m) => execute_merged_split_3(
                m,
                q_gate_dim,
                kv_dim,
                kv_dim,
                &mut self.cpu,
                self.cuda.as_mut(),
                &mut self.q8k_scratch,
                &mut self.merged_scratch,
                x,
                k,
                q_gate_out,
                k_out,
                v_out,
            ),
            QsaQkvWeights::Separate { q, k: k_mat, v } => {
                if let (
                    Some(gpu),
                    Q4Matrix::Cuda { handle: hq, .. },
                    Q4Matrix::Cuda { handle: hk, .. },
                    Q4Matrix::Cuda { handle: hv, .. },
                ) = (self.cuda.as_mut(), q, k_mat, v)
                {
                    let cols =
                        ColumnBatch::new(k).map_err(|_| Qwen4RunnerError::InvalidBatchColumns {
                            actual: k,
                            max: MAX_BATCH_COLUMNS,
                        })?;
                    return gpu
                        .execute_full_attn_qkv_fused(
                            CudaFullAttnQkvHandles {
                                q: *hq,
                                k: *hk,
                                v: *hv,
                            },
                            cols,
                            x,
                            q_gate_out,
                            k_out,
                            v_out,
                        )
                        .map_err(|err| {
                            Qwen4RunnerError::Backend(format!("CUDA fused QSA QKV: {err}"))
                        });
                }
                execute_q4_matrix(
                    q,
                    &mut self.cpu,
                    self.cuda.as_mut(),
                    &mut self.q8k_scratch,
                    x,
                    k,
                    q_gate_out,
                )?;
                execute_q4_matrix(
                    k_mat,
                    &mut self.cpu,
                    self.cuda.as_mut(),
                    &mut self.q8k_scratch,
                    x,
                    k,
                    k_out,
                )?;
                execute_q4_matrix(
                    v,
                    &mut self.cpu,
                    self.cuda.as_mut(),
                    &mut self.q8k_scratch,
                    x,
                    k,
                    v_out,
                )
            }
        }
    }

    fn qsa_q_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
        match &self.block(layer)?.mixer {
            Qwen4MixerWeights::Full { q_norm, .. } => Ok(q_norm),
            Qwen4MixerWeights::Linear { .. } => Err(Qwen4RunnerError::LayerKindMismatch { layer }),
        }
    }

    fn qsa_k_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
        match &self.block(layer)?.mixer {
            Qwen4MixerWeights::Full { k_norm, .. } => Ok(k_norm),
            Qwen4MixerWeights::Linear { .. } => Err(Qwen4RunnerError::LayerKindMismatch { layer }),
        }
    }

    fn project_indexer_qk(
        &mut self,
        layer: usize,
        x: &[f32],
        k: usize,
        idx_q_out: &mut [f32],
        idx_k_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let blk = if layer < self.layers.len() {
            &self.layers[layer]
        } else if layer == self.layers.len() {
            &self
                .mtp
                .as_ref()
                .ok_or(Qwen4RunnerError::MtpNotSupported)?
                .block
        } else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        let Qwen4MixerWeights::Full {
            idx_q_proj,
            idx_k_proj,
            ..
        } = &blk.mixer
        else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        if let (Some(gpu), Q4Matrix::Cuda { handle: hq, .. }, Q4Matrix::Cuda { handle: hk, .. }) =
            (self.cuda.as_mut(), idx_q_proj, idx_k_proj)
        {
            let cols = ColumnBatch::new(k).map_err(|_| Qwen4RunnerError::InvalidBatchColumns {
                actual: k,
                max: MAX_BATCH_COLUMNS,
            })?;
            return gpu
                .execute_dual_matrix_fused(*hq, *hk, cols, x, idx_q_out, idx_k_out)
                .map_err(|err| {
                    Qwen4RunnerError::Backend(format!("CUDA fused QSA indexer QK: {err}"))
                });
        }
        execute_q4_matrix(
            idx_q_proj,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            x,
            k,
            idx_q_out,
        )?;
        execute_q4_matrix(
            idx_k_proj,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            x,
            k,
            idx_k_out,
        )
    }

    fn indexer_q_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
        match &self.block(layer)?.mixer {
            Qwen4MixerWeights::Full { idx_q_norm, .. } => Ok(idx_q_norm),
            Qwen4MixerWeights::Linear { .. } => Err(Qwen4RunnerError::LayerKindMismatch { layer }),
        }
    }

    fn indexer_k_norm_weight(&self, layer: usize) -> Result<&[f32], Qwen4RunnerError> {
        match &self.block(layer)?.mixer {
            Qwen4MixerWeights::Full { idx_k_norm, .. } => Ok(idx_k_norm),
            Qwen4MixerWeights::Linear { .. } => Err(Qwen4RunnerError::LayerKindMismatch { layer }),
        }
    }

    fn project_qsa_out(
        &mut self,
        layer: usize,
        attn_out: &[f32],
        k: usize,
        out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let blk = if layer < self.layers.len() {
            &self.layers[layer]
        } else if layer == self.layers.len() {
            &self
                .mtp
                .as_ref()
                .ok_or(Qwen4RunnerError::MtpNotSupported)?
                .block
        } else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        let Qwen4MixerWeights::Full { out: out_mat, .. } = &blk.mixer else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        execute_q4_matrix(
            out_mat,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            attn_out,
            k,
            out,
        )
    }

    fn project_moe_router(
        &mut self,
        layer: usize,
        x: &[f32],
        k: usize,
        router_logits_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let blk = if layer < self.layers.len() {
            &self.layers[layer]
        } else if layer == self.layers.len() {
            &self
                .mtp
                .as_ref()
                .ok_or(Qwen4RunnerError::MtpNotSupported)?
                .block
        } else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        if let (
            Some(gpu),
            Q4Matrix::Cuda {
                handle,
                in_dim,
                out_dim,
                ..
            },
        ) = (self.cuda.as_mut(), &blk.moe.router)
        {
            let cols = ColumnBatch::new(k).map_err(|_| Qwen4RunnerError::InvalidBatchColumns {
                actual: k,
                max: MAX_BATCH_COLUMNS,
            })?;
            let expected_in = k
                .checked_mul(*in_dim)
                .ok_or_else(|| Qwen4RunnerError::Backend("CUDA input size overflow".to_owned()))?;
            let expected_out = k
                .checked_mul(*out_dim)
                .ok_or_else(|| Qwen4RunnerError::Backend("CUDA output size overflow".to_owned()))?;
            if x.len() != expected_in || router_logits_out.len() != expected_out {
                return Err(Qwen4RunnerError::Backend(
                    "CUDA matrix input/output dimension mismatch".to_owned(),
                ));
            }
            let cpu = &mut self.cpu;
            return gpu
                .execute_matrix_k_columns_with_on_submit(
                    *handle,
                    cols,
                    x,
                    router_logits_out,
                    || cpu.prewake_all(),
                )
                .map_err(|err| Qwen4RunnerError::Backend(format!("CUDA matmul: {err}")));
        }
        execute_q4_matrix(
            &blk.moe.router,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            x,
            k,
            router_logits_out,
        )
    }

    fn execute_moe_routed_experts(
        &mut self,
        layer: usize,
        x_col: &[f32],
        expert_indices: &[usize],
        expert_weights: &[f32],
        out_col: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        if !expert_indices.is_empty() && self.fpga.as_ref().is_some_and(|f| f.handles(layer, 1)) {
            return self.execute_moe_routed_experts_batch(
                layer,
                x_col,
                1,
                expert_indices.len(),
                expert_indices,
                expert_weights,
                out_col,
            );
        }
        self.execute_moe_routed_experts_cpu(layer, x_col, expert_indices, expert_weights, out_col)
    }

    fn execute_moe_routed_experts_batch(
        &mut self,
        layer: usize,
        x: &[f32],
        k: usize,
        top_k: usize,
        expert_indices: &[usize],
        expert_weights: &[f32],
        out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let fpga_on = self.fpga.as_ref().is_some_and(|f| f.handles(layer, k));
        if k == 1 && !fpga_on {
            return self.execute_moe_routed_experts_cpu(
                layer,
                x,
                expert_indices,
                expert_weights,
                out,
            );
        }
        let moe_spec = self.config.moe();
        let ff = moe_spec.expert_intermediate_size();
        let n_exp = moe_spec.num_experts();
        let max_top_k = moe_spec.experts_per_tok();
        let h = self.config.hidden_size();
        let total_slots = k
            .checked_mul(top_k)
            .ok_or_else(|| Qwen4RunnerError::Backend("MoE batch slot count overflow".to_owned()))?;
        if k == 0 || k > MAX_BATCH_COLUMNS {
            return Err(Qwen4RunnerError::InvalidBatchColumns {
                actual: k,
                max: MAX_BATCH_COLUMNS,
            });
        }
        debug_assert!(total_slots <= self.moe_group_slots.len());
        if top_k == 0 || top_k > max_top_k {
            return Err(Qwen4RunnerError::Backend(
                "MoE batch top_k exceeds configured capacity".to_owned(),
            ));
        }
        if expert_indices.len() != total_slots
            || expert_weights.len() != total_slots
            || x.len() != k * h
            || out.len() != k * h
        {
            return Err(Qwen4RunnerError::Backend(
                "MoE batch slice length mismatch".to_owned(),
            ));
        }
        if total_slots > MAX_MOE_BATCH_SLOTS {
            for col in 0..k {
                self.execute_moe_routed_experts_cpu(
                    layer,
                    &x[col * h..(col + 1) * h],
                    &expert_indices[col * top_k..(col + 1) * top_k],
                    &expert_weights[col * top_k..(col + 1) * top_k],
                    &mut out[col * h..(col + 1) * h],
                )?;
            }
            return Ok(());
        }
        for &exp in expert_indices {
            if exp >= n_exp {
                return Err(Qwen4RunnerError::Backend(format!(
                    "MoE batch expert index {exp} out of bounds ({n_exp})"
                )));
            }
        }
        let blk = if layer < self.layers.len() {
            &self.layers[layer]
        } else if layer == self.layers.len() {
            &self
                .mtp
                .as_ref()
                .ok_or(Qwen4RunnerError::MtpNotSupported)?
                .block
        } else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };

        // Build zero-allocation CSR expert groups: `unique_experts[g] -> group_slots[off[g]..off[g+1]]`.
        let mut n_uniq = 0usize;
        for &exp in expert_indices {
            let mut g = self.moe_exp_map[exp];
            if g == usize::MAX {
                g = n_uniq;
                self.moe_exp_map[exp] = g;
                self.moe_uniq_exps[g] = exp;
                self.moe_group_counts[g] = 0;
                n_uniq += 1;
            }
            self.moe_group_counts[g] += 1;
        }
        self.moe_group_offsets[0] = 0;
        for g in 0..n_uniq {
            self.moe_group_offsets[g + 1] = self.moe_group_offsets[g] + self.moe_group_counts[g];
            self.moe_group_cursors[g] = self.moe_group_offsets[g];
        }
        for (slot, &exp) in expert_indices.iter().enumerate() {
            let g = self.moe_exp_map[exp];
            let dst = self.moe_group_cursors[g];
            self.moe_group_slots[dst] = slot;
            self.moe_slot_cols[dst] = (slot / top_k) as u32;
            self.moe_slot_ids[dst] = slot as u32;
            self.moe_group_cursors[g] = dst + 1;
        }
        for &exp in &self.moe_uniq_exps[..n_uniq] {
            self.moe_exp_map[exp] = usize::MAX;
        }

        let (gate_mat, gate_rows, gate_off, up_mat, up_rows, up_off, needs_x_q8k) =
            match &blk.moe.gate_up_exps {
                MoeGateUpExps::Merged(exps) => {
                    let m = exps.as_moe_matrix();
                    (m, 2 * ff, 0, m, 2 * ff, ff, exps.is_iq4_xs())
                }
                MoeGateUpExps::Separate { gate, up } => (
                    gate.as_moe_matrix(),
                    ff,
                    0,
                    up.as_moe_matrix(),
                    ff,
                    0,
                    gate.is_iq4_xs() || up.is_iq4_xs(),
                ),
            };
        let x_q8k = if needs_x_q8k {
            if !h.is_multiple_of(QK_K) {
                return Err(Qwen4RunnerError::Backend(
                    "IQ4_XS MoE gate+up hidden_size is not a multiple of QK_K".to_owned(),
                ));
            }
            Some(quantize_q8k_into(
                &mut self.cpu,
                x,
                h,
                k,
                h / QK_K,
                &mut self.q8k_scratch,
            )?)
        } else {
            None
        };
        let hidden_len = total_slots * ff;
        self.moe_counters.grouped_calls += 1;
        self.moe_counters.unique_experts += n_uniq as u64;

        // FPGA rows `[0..first_row)` of every unique expert run as one queue batch while the
        // CPU pool computes rows `[first_row..ff)`. A failed submit or finish turns the split
        // off for good (`MoeFpgaSplit::faulted`) and the CPU computes every row instead; it
        // holds every expert's full weights, so the output stays bit-identical.
        let fpga = if fpga_on { self.fpga.as_mut() } else { None };
        let (mut first_row, mut pending) = match (fpga, x_q8k) {
            (Some(f), Some(q)) if f.takes_experts(n_uniq) => {
                match f.submit(layer, q, k, &self.moe_uniq_exps[..n_uniq]) {
                    Ok(pending) => (f.rows(), Some(pending)),
                    Err(err) => {
                        eprintln!(
                            "warning: MoE FPGA submit failed, routed experts stay on the CPU from now on: {err}"
                        );
                        (0, None)
                    }
                }
            }
            _ => (0, None),
        };
        let cpu_res = loop {
            let res = self.cpu.execute_moe_batch_gate_up_swiglu(
                gate_mat,
                gate_rows,
                gate_off,
                up_mat,
                up_rows,
                up_off,
                h,
                ff,
                first_row,
                n_exp,
                k,
                top_k,
                &self.moe_uniq_exps[..n_uniq],
                &self.moe_group_offsets[..=n_uniq],
                &self.moe_group_slots[..total_slots],
                &self.moe_slot_cols[..total_slots],
                x,
                x_q8k,
                &mut self.moe_hidden_buf[..hidden_len],
            );
            let (Some(pending), Some(f)) = (pending.take(), self.fpga.as_mut()) else {
                break res;
            };
            match f.finish(
                pending,
                k,
                &self.moe_group_offsets[..=n_uniq],
                &self.moe_group_slots[..total_slots],
                top_k,
                ff,
                &mut self.moe_hidden_buf[..hidden_len],
            ) {
                Ok(()) => break res,
                Err(err) => {
                    eprintln!(
                        "warning: MoE FPGA batch failed, recomputing on the CPU; routed experts stay on the CPU from now on: {err}"
                    );
                    first_row = 0;
                }
            }
        };
        cpu_res
            .map_err(|err| Qwen4RunnerError::Backend(format!("MoE batch gate+up SwiGLU: {err}")))?;

        let down_mat = blk.moe.down_exps.as_moe_matrix();
        let hidden_q8k = if blk.moe.down_exps.is_iq4_xs() {
            if !ff.is_multiple_of(QK_K) {
                return Err(Qwen4RunnerError::Backend(
                    "IQ4_XS MoE down expert_intermediate_size is not a multiple of QK_K".to_owned(),
                ));
            }
            Some(quantize_q8k_into(
                &mut self.cpu,
                &self.moe_hidden_buf[..hidden_len],
                ff,
                total_slots,
                ff / QK_K,
                &mut self.q8k_scratch,
            )?)
        } else {
            None
        };
        self.cpu
            .execute_moe_batch_down_weighted_sum(
                down_mat,
                ff,
                h,
                n_exp,
                k,
                top_k,
                &self.moe_uniq_exps[..n_uniq],
                &self.moe_group_offsets[..=n_uniq],
                &self.moe_group_slots[..total_slots],
                &self.moe_slot_ids[..total_slots],
                expert_weights,
                &self.moe_hidden_buf[..hidden_len],
                hidden_q8k,
                out,
            )
            .map_err(|err| Qwen4RunnerError::Backend(format!("MoE batch down sum: {err}")))
    }

    fn add_moe_shared_expert(
        &mut self,
        layer: usize,
        x: &[f32],
        k: usize,
        in_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let _ = ColumnBatch::new(k).map_err(|_| Qwen4RunnerError::InvalidBatchColumns {
            actual: k,
            max: MAX_BATCH_COLUMNS,
        })?;
        let h = self.config.hidden_size();
        let ff = self.config.moe().shared_expert_intermediate_size();
        let kh = k
            .checked_mul(h)
            .ok_or_else(|| Qwen4RunnerError::Backend("shared expert k*h overflow".to_owned()))?;
        let kff = k
            .checked_mul(ff)
            .ok_or_else(|| Qwen4RunnerError::Backend("shared expert k*ff overflow".to_owned()))?;
        if x.len() != kh || in_out.len() != kh {
            return Err(Qwen4RunnerError::Backend(
                "shared expert input/output slice length mismatch".to_owned(),
            ));
        }
        let blk = if layer < self.layers.len() {
            &self.layers[layer]
        } else if layer == self.layers.len() {
            &self
                .mtp
                .as_ref()
                .ok_or(Qwen4RunnerError::MtpNotSupported)?
                .block
        } else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        let sh = &blk.moe.shared;
        if let (
            Some(gpu),
            Q4Matrix::Cuda { handle: h_gi, .. },
            Q4Matrix::Cuda { handle: h_g, .. },
            Q4Matrix::Cuda { handle: h_u, .. },
            Q4Matrix::Cuda { handle: h_d, .. },
        ) = (self.cuda.as_mut(), &sh.gate_inp, &sh.gate, &sh.up, &sh.down)
        {
            let cols = ColumnBatch::new(k).map_err(|_| Qwen4RunnerError::InvalidBatchColumns {
                actual: k,
                max: MAX_BATCH_COLUMNS,
            })?;
            return gpu
                .execute_qwen4_shared_expert_fused(
                    CudaSharedExpertHandles {
                        gate_inp: *h_gi,
                        gate: *h_g,
                        up: *h_u,
                        down: *h_d,
                    },
                    cols,
                    x,
                    in_out,
                )
                .map_err(|err| {
                    Qwen4RunnerError::Backend(format!("CUDA fused shared expert: {err}"))
                });
        }
        execute_q4_matrix(
            &sh.gate,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            x,
            k,
            &mut self.shexp_gate_buf[..kff],
        )?;
        execute_q4_matrix(
            &sh.up,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            x,
            k,
            &mut self.shexp_up_buf[..kff],
        )?;
        for i in 0..kff {
            let v = silu(self.shexp_gate_buf[i]) * self.shexp_up_buf[i];
            if !v.is_finite() {
                return Err(Qwen4RunnerError::Backend(
                    "non-finite shared expert SwiGLU activation".to_owned(),
                ));
            }
            self.shexp_gate_buf[i] = v;
        }
        execute_q4_matrix(
            &sh.down,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            &self.shexp_gate_buf[..kff],
            k,
            &mut self.shexp_down_buf[..kh],
        )?;
        execute_q4_matrix(
            &sh.gate_inp,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            x,
            k,
            &mut self.shexp_gate_scores[..k],
        )?;
        for col in 0..k {
            let score = self.shexp_gate_scores[col];
            if !score.is_finite() {
                return Err(Qwen4RunnerError::Backend(
                    "non-finite shared expert gate score".to_owned(),
                ));
            }
            let s = sigmoid(score);
            let dst = &mut in_out[col * h..(col + 1) * h];
            let src = &self.shexp_down_buf[col * h..(col + 1) * h];
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                let acc = *d + s * v;
                if !acc.is_finite() {
                    return Err(Qwen4RunnerError::Backend(
                        "non-finite shared expert output".to_owned(),
                    ));
                }
                *d = acc;
            }
        }
        Ok(())
    }

    fn project_lm_head(
        &mut self,
        hidden: &[f32],
        k: usize,
        logits_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let mat = self.output_head.as_ref().unwrap_or(&self.token_embd);
        execute_q4_matrix(
            mat,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            hidden,
            k,
            logits_out,
        )
    }

    fn mtp_enorm_weight(&self) -> Result<&[f32], Qwen4RunnerError> {
        self.mtp
            .as_ref()
            .map(|m| m.enorm.as_slice())
            .ok_or(Qwen4RunnerError::MtpNotSupported)
    }

    fn mtp_hnorm_weight(&self) -> Result<&[f32], Qwen4RunnerError> {
        self.mtp
            .as_ref()
            .map(|m| m.hnorm.as_slice())
            .ok_or(Qwen4RunnerError::MtpNotSupported)
    }

    fn project_mtp_eh_proj(
        &mut self,
        eh_concat_streams: &[f32],
        streams_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let hc = self.config.hyper_connection().count();
        let mtp = self.mtp.as_ref().ok_or(Qwen4RunnerError::MtpNotSupported)?;
        execute_q4_matrix(
            &mtp.eh_proj,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            eh_concat_streams,
            hc,
            streams_out,
        )
    }

    fn mtp_hc_head_norm_weight(&self) -> Result<&[f32], Qwen4RunnerError> {
        self.mtp
            .as_ref()
            .map(|m| m.hc_head_norm.as_slice())
            .ok_or(Qwen4RunnerError::MtpNotSupported)
    }

    fn project_mtp_hc_head_down(
        &mut self,
        normed_streams: &[f32],
        down_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let mtp = self.mtp.as_ref().ok_or(Qwen4RunnerError::MtpNotSupported)?;
        execute_q4_matrix(
            &mtp.hc_head_down,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            normed_streams,
            1,
            down_out,
        )
    }

    fn project_mtp_hc_head_up(
        &mut self,
        low_rank: &[f32],
        up_out: &mut [f32],
    ) -> Result<(), Qwen4RunnerError> {
        let mtp = self.mtp.as_ref().ok_or(Qwen4RunnerError::MtpNotSupported)?;
        execute_q4_matrix(
            &mtp.hc_head_up,
            &mut self.cpu,
            self.cuda.as_mut(),
            &mut self.q8k_scratch,
            low_rank,
            1,
            up_out,
        )
    }

    fn try_accel_gdn_mixer(
        &mut self,
        layer: usize,
        k: usize,
        x: &[f32],
        decay_conv: GdnDecayConvention,
        head_map: GdnHeadMapping,
        eps: f32,
        snap_col: Option<usize>,
        out: &mut [f32],
    ) -> Result<bool, Qwen4RunnerError> {
        let Some(gdn_handle) = self.cuda_gdn_layers.get(layer).copied().flatten() else {
            return Ok(false);
        };
        let Some(gpu) = self.cuda.as_mut() else {
            return Ok(false);
        };
        let Some(blk) = self.layers.get(layer) else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        let Qwen4MixerWeights::Linear {
            qkv_gate,
            beta_alpha,
            out: out_mat,
            ..
        } = &blk.mixer
        else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        let qkv_z_handles = match qkv_gate {
            GdnQkvGateWeights::Merged(Q4Matrix::Cuda { handle, .. }) => {
                CudaGdnQkvHandles::Merged(*handle)
            }
            GdnQkvGateWeights::Separate {
                qkv: Q4Matrix::Cuda { handle: qh, .. },
                gate: Q4Matrix::Cuda { handle: zh, .. },
            } => CudaGdnQkvHandles::Separate { qkv: *qh, z: *zh },
            _ => return Ok(false),
        };
        let ba_handles = match beta_alpha {
            GdnBetaAlphaWeights::Merged(Q4Matrix::Cuda { handle, .. }) => {
                CudaGdnBetaAlphaHandles::MergedBetaFirst(*handle)
            }
            GdnBetaAlphaWeights::Separate {
                beta: Q4Matrix::Cuda { handle: bh, .. },
                alpha: Q4Matrix::Cuda { handle: ah, .. },
            } => CudaGdnBetaAlphaHandles::Separate {
                alpha: *ah,
                beta: *bh,
            },
            _ => return Ok(false),
        };
        let Q4Matrix::Cuda {
            handle: out_handle, ..
        } = out_mat
        else {
            return Ok(false);
        };
        let cols = ColumnBatch::new(k).map_err(|_| Qwen4RunnerError::InvalidBatchColumns {
            actual: k,
            max: MAX_BATCH_COLUMNS,
        })?;
        gpu.execute_gdn_mixer_fused_with_gate(
            CudaGeneralLinearMixerHandles {
                qkv_z: qkv_z_handles,
                beta_alpha: ba_handles,
                out: *out_handle,
                gdn: gdn_handle,
            },
            cols,
            x,
            decay_conv,
            head_map,
            GdnOutputGateAct::Sigmoid,
            eps,
            snap_col,
            out,
        )
        .map_err(|err| Qwen4RunnerError::Backend(format!("CUDA fused Qwen4 GDN mixer: {err}")))?;
        Ok(true)
    }

    fn capture_accel_gdn_layer_snapshot(&mut self, layer: usize) -> Result<(), Qwen4RunnerError> {
        let Some(gdn_handle) = self.cuda_gdn_layers.get(layer).copied().flatten() else {
            return Ok(());
        };
        let Some(gpu) = self.cuda.as_mut() else {
            return Ok(());
        };
        gpu.gdn_layer_capture_snapshot(gdn_handle).map_err(|err| {
            Qwen4RunnerError::Backend(format!("CUDA Qwen4 GDN layer snapshot capture: {err}"))
        })
    }

    fn try_host_gdn_columns(
        &mut self,
        layer: usize,
        step: GdnHostStep<'_>,
    ) -> Result<bool, Qwen4RunnerError> {
        if self.cuda_gdn_layers.get(layer).copied().flatten().is_some() {
            return Ok(false);
        }
        let Some(blk) = self.layers.get(layer) else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        let Qwen4MixerWeights::Linear {
            conv1d,
            a_param,
            dt_bias,
            norm,
            ..
        } = &blk.mixer
        else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        let mut job = step.into_job(conv1d, a_param, dt_bias, norm);
        self.cpu.execute_gdn_columns(&mut job)?;
        Ok(true)
    }

    fn try_accel_gdn_step(
        &mut self,
        layer: usize,
        mixed_qkv_in: &[f32],
        z: &[f32],
        alpha: &[f32],
        beta: &[f32],
        decay_conv: GdnDecayConvention,
        head_map: GdnHeadMapping,
        eps: f32,
        out: &mut [f32],
    ) -> Result<bool, Qwen4RunnerError> {
        let Some(gdn_handle) = self.cuda_gdn_layers.get(layer).copied().flatten() else {
            return Ok(false);
        };
        let Some(gpu) = self.cuda.as_mut() else {
            return Ok(false);
        };
        gpu.gdn_conv_and_recurrent_step_with_gate(
            gdn_handle,
            mixed_qkv_in,
            z,
            alpha,
            beta,
            decay_conv,
            head_map,
            GdnOutputGateAct::Sigmoid,
            eps,
            out,
        )
        .map_err(|err| Qwen4RunnerError::Backend(format!("CUDA Qwen4 GDN step: {err}")))?;
        Ok(true)
    }

    fn capture_accel_gdn_snapshots(&mut self) -> Result<(), Qwen4RunnerError> {
        let Some(gpu) = self.cuda.as_mut() else {
            return Ok(());
        };
        if self.cuda_gdn_handles.is_empty() {
            return Ok(());
        }
        gpu.gdn_layers_capture_snapshots_batch(&self.cuda_gdn_handles)
            .map_err(|err| {
                Qwen4RunnerError::Backend(format!("CUDA Qwen4 GDN snapshot capture: {err}"))
            })
    }

    fn restore_accel_gdn_snapshots(&mut self) -> Result<(), Qwen4RunnerError> {
        let Some(gpu) = self.cuda.as_mut() else {
            return Ok(());
        };
        if self.cuda_gdn_handles.is_empty() {
            return Ok(());
        }
        gpu.gdn_layers_restore_snapshots_batch(&self.cuda_gdn_handles)
            .map_err(|err| {
                Qwen4RunnerError::Backend(format!("CUDA Qwen4 GDN snapshot restore: {err}"))
            })
    }

    fn reset_accel_gdn_layers(&mut self) -> Result<(), Qwen4RunnerError> {
        let Some(gpu) = self.cuda.as_mut() else {
            return Ok(());
        };
        if self.cuda_gdn_handles.is_empty() {
            return Ok(());
        }
        gpu.gdn_layers_reset_batch(&self.cuda_gdn_handles)
            .map_err(|err| Qwen4RunnerError::Backend(format!("CUDA Qwen4 GDN reset: {err}")))
    }

    fn try_accel_hc_mix(
        &mut self,
        layer: usize,
        is_ffn: bool,
        k: usize,
        streams: &[f32],
        eps: f32,
        convention: RmsNormConvention,
        mixed_out: &mut [f32],
        alpha_out: &mut [f32],
    ) -> Result<bool, Qwen4RunnerError> {
        let Some(gpu) = self.cuda.as_mut() else {
            return Ok(false);
        };
        let hc = self.config.hyper_connection().count();
        let blk = if layer < self.layers.len() {
            &self.layers[layer]
        } else if layer == self.layers.len() {
            &self
                .mtp
                .as_ref()
                .ok_or(Qwen4RunnerError::MtpNotSupported)?
                .block
        } else {
            return Err(Qwen4RunnerError::LayerKindMismatch { layer });
        };
        let hc_w = if is_ffn { &blk.hc_ffn } else { &blk.hc_attn };
        let di_handles = match &hc_w.down_inject {
            HcDownInject::Merged(Q4Matrix::Cuda { handle, .. }) => {
                CudaHcDownInjectHandles::Merged(*handle)
            }
            HcDownInject::Separate {
                down: Q4Matrix::Cuda { handle: hd, .. },
                inject: Q4Matrix::Cuda { handle: hi, .. },
            } => CudaHcDownInjectHandles::Separate {
                down: *hd,
                inject: *hi,
            },
            _ => return Ok(false),
        };
        let Q4Matrix::Cuda { handle: h_up, .. } = &hc_w.up else {
            return Ok(false);
        };
        let cols = ColumnBatch::new(k).map_err(|_| Qwen4RunnerError::InvalidBatchColumns {
            actual: k,
            max: MAX_BATCH_COLUMNS,
        })?;
        let res = if is_ffn && k <= MAX_DECODE_COLUMNS {
            let cpu = &mut self.cpu;
            gpu.execute_qwen4_hc_mix_fused_with_on_submit(
                di_handles,
                *h_up,
                hc,
                cols,
                streams,
                &hc_w.norm,
                eps,
                convention,
                mixed_out,
                alpha_out,
                || cpu.prewake_all(),
            )
        } else {
            gpu.execute_qwen4_hc_mix_fused(
                di_handles, *h_up, hc, cols, streams, &hc_w.norm, eps, convention, mixed_out,
                alpha_out,
            )
        };
        res.map_err(|err| Qwen4RunnerError::Backend(format!("CUDA fused Qwen4 HC mix: {err}")))?;
        Ok(true)
    }

    fn has_accel_state(&self) -> bool {
        self.cuda_gdn_count > 0
            || self.cuda_qsa_kv_count > 0
            || self.cuda_qsa_idx_count > 0
            || self.cuda_mtp_kv.is_some()
            || self.cuda_mtp_idx.is_some()
    }

    fn qsa_on_accel(&self, layer: usize, is_mtp: bool) -> bool {
        if self.cuda.is_none() {
            return false;
        }
        if is_mtp {
            self.cuda_mtp_kv.is_some() || self.cuda_mtp_idx.is_some()
        } else {
            self.cuda_qsa_kv_layers
                .get(layer)
                .copied()
                .flatten()
                .is_some()
                || self
                    .cuda_qsa_idx_layers
                    .get(layer)
                    .copied()
                    .flatten()
                    .is_some()
        }
    }

    fn try_host_qsa_indexer_scores(
        &mut self,
        spec: QsaIndexerSpec,
        pooled_k: &[f32],
        columns: &[QsaIndexerColumn<'_>],
        scores_stride: usize,
        scores_out: &mut [f32],
    ) -> Result<bool, Qwen4RunnerError> {
        self.cpu
            .execute_qsa_indexer_scores(spec, pooled_k, columns, scores_stride, scores_out)?;
        Ok(true)
    }

    fn try_host_sparse_gqa_columns(
        &mut self,
        spec: AttentionSpec,
        kv_cache: KvCacheView<'_>,
        columns: &[SparseGqaColumn<'_>],
        head_scores_stride: usize,
        scores_scratch: &mut [f32],
        output: &mut [f32],
    ) -> Result<bool, Qwen4RunnerError> {
        self.cpu.execute_sparse_gqa_columns(
            spec,
            kv_cache,
            columns,
            head_scores_stride,
            scores_scratch,
            output,
        )?;
        Ok(true)
    }

    fn try_accel_qsa_indexer_score(
        &mut self,
        layer: usize,
        is_mtp: bool,
        pooled_k_all: &[f32],
        g_vis: usize,
        n_cols: usize,
        q_idx: &[f32],
        scores_out: &mut [f32],
    ) -> Result<bool, Qwen4RunnerError> {
        let handle = if is_mtp {
            self.cuda_mtp_idx
        } else {
            self.cuda_qsa_idx_layers.get(layer).copied().flatten()
        };
        let Some(idx_h) = handle else {
            return Ok(false);
        };
        let Some(gpu) = self.cuda.as_mut() else {
            return Ok(false);
        };
        gpu.qsa_indexer_score_columns(idx_h, pooled_k_all, g_vis, n_cols, q_idx, scores_out)
            .map_err(|err| {
                Qwen4RunnerError::Backend(format!("CUDA Qwen4 QSA indexer score: {err}"))
            })?;
        Ok(true)
    }

    fn try_accel_qsa_kv_columns(
        &mut self,
        layer: usize,
        is_mtp: bool,
        columns: &[AttentionColumn<'_>],
        out: &mut [f32],
    ) -> Result<bool, Qwen4RunnerError> {
        let handle = if is_mtp {
            self.cuda_mtp_kv
        } else {
            self.cuda_qsa_kv_layers.get(layer).copied().flatten()
        };
        let Some(kv_h) = handle else {
            return Ok(false);
        };
        let Some(gpu) = self.cuda.as_mut() else {
            return Ok(false);
        };
        gpu.kv_append_and_gqa_columns(kv_h, columns, out)
            .map_err(|err| Qwen4RunnerError::Backend(format!("CUDA Qwen4 QSA KV step: {err}")))?;
        Ok(true)
    }

    fn try_accel_qsa_kv_append_mtp(
        &mut self,
        k_normed: &[f32],
        v: &[f32],
    ) -> Result<bool, Qwen4RunnerError> {
        let Some(kv_h) = self.cuda_mtp_kv else {
            return Ok(false);
        };
        let Some(gpu) = self.cuda.as_mut() else {
            return Ok(false);
        };
        gpu.kv_append_only(kv_h, k_normed, v)
            .map_err(|err| Qwen4RunnerError::Backend(format!("CUDA Qwen4 MTP KV append: {err}")))?;
        Ok(true)
    }

    fn truncate_accel_qsa_trunk(
        &mut self,
        new_seq_len: usize,
        new_pooled_blocks: usize,
    ) -> Result<(), Qwen4RunnerError> {
        let Some(gpu) = self.cuda.as_mut() else {
            return Ok(());
        };
        for kv_h in self.cuda_qsa_kv_layers.iter().copied().flatten() {
            gpu.kv_layer_rollback_to(kv_h, new_seq_len).map_err(|err| {
                Qwen4RunnerError::Backend(format!("CUDA Qwen4 QSA KV rollback: {err}"))
            })?;
        }
        for idx_h in self.cuda_qsa_idx_layers.iter().copied().flatten() {
            gpu.qsa_indexer_truncate(idx_h, new_pooled_blocks)
                .map_err(|err| {
                    Qwen4RunnerError::Backend(format!("CUDA Qwen4 QSA indexer truncate: {err}"))
                })?;
        }
        Ok(())
    }

    fn truncate_accel_qsa_mtp(
        &mut self,
        new_seq_len: usize,
        new_pooled_blocks: usize,
    ) -> Result<(), Qwen4RunnerError> {
        let Some(gpu) = self.cuda.as_mut() else {
            return Ok(());
        };
        if let Some(kv_h) = self.cuda_mtp_kv {
            gpu.kv_layer_rollback_to(kv_h, new_seq_len).map_err(|err| {
                Qwen4RunnerError::Backend(format!("CUDA Qwen4 MTP KV rollback: {err}"))
            })?;
        }
        if let Some(idx_h) = self.cuda_mtp_idx {
            gpu.qsa_indexer_truncate(idx_h, new_pooled_blocks)
                .map_err(|err| {
                    Qwen4RunnerError::Backend(format!("CUDA Qwen4 MTP indexer truncate: {err}"))
                })?;
        }
        Ok(())
    }

    fn reset_accel_qsa_layers(&mut self) -> Result<(), Qwen4RunnerError> {
        let Some(gpu) = self.cuda.as_mut() else {
            return Ok(());
        };
        for kv_h in self.cuda_qsa_kv_layers.iter().copied().flatten() {
            gpu.kv_layer_reset(kv_h).map_err(|err| {
                Qwen4RunnerError::Backend(format!("CUDA Qwen4 QSA KV reset: {err}"))
            })?;
        }
        for idx_h in self.cuda_qsa_idx_layers.iter().copied().flatten() {
            gpu.qsa_indexer_reset(idx_h).map_err(|err| {
                Qwen4RunnerError::Backend(format!("CUDA Qwen4 QSA indexer reset: {err}"))
            })?;
        }
        if let Some(kv_h) = self.cuda_mtp_kv {
            gpu.kv_layer_reset(kv_h).map_err(|err| {
                Qwen4RunnerError::Backend(format!("CUDA Qwen4 MTP KV reset: {err}"))
            })?;
        }
        if let Some(idx_h) = self.cuda_mtp_idx {
            gpu.qsa_indexer_reset(idx_h).map_err(|err| {
                Qwen4RunnerError::Backend(format!("CUDA Qwen4 MTP indexer reset: {err}"))
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn ple_row_byte_offset_scales_rows_and_rejects_out_of_range() {
        assert_eq!(ple_row_byte_offset(0, 40, 72).ok(), Some(0));
        assert_eq!(ple_row_byte_offset(17, 40, 72).ok(), Some(17 * 72));
        assert_eq!(ple_row_byte_offset(39, 40, 72).ok(), Some(39 * 72));
        assert!(ple_row_byte_offset(40, 40, 72).is_err());
        assert!(ple_row_byte_offset(u64::MAX - 1, u64::MAX, 72).is_err());
    }
    use crate::qwen4_fpga::InjectedFault;

    use std::path::{Path, PathBuf};

    use fwe_core::attention::KvPrecision;
    use fwe_formats::tokenizer::BpeTokenizer;
    use fwe_runtime::model::argmax_token;
    use fwe_runtime::qwen4_model::Qwen4Runner;
    use fwe_runtime::runner::{DraftHead, ModelRunner};

    use crate::engine::{EngineLoadOptions, load_engine};
    use crate::gguf_model::FpgaSplitConfig;

    enum KvVal {
        U16(u16),
        U32(u32),
        F32(f32),
        Str(String),
        U32Arr(Vec<u32>),
        U64Arr(Vec<u64>),
        I32Arr(Vec<i32>),
        StrArr(Vec<String>),
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_test_gguf(
        path: &Path,
        kvs: &[(&str, KvVal)],
        tensors: &[(String, Vec<u64>, u32, Vec<u8>)],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in kvs {
            push_str(&mut out, k);
            match v {
                KvVal::U16(x) => {
                    out.extend_from_slice(&2u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                KvVal::U32(x) => {
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                KvVal::F32(x) => {
                    out.extend_from_slice(&6u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                KvVal::Str(s) => {
                    out.extend_from_slice(&8u32.to_le_bytes());
                    push_str(&mut out, s);
                }
                KvVal::U32Arr(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for x in arr {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                KvVal::U64Arr(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&10u32.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for x in arr {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                KvVal::I32Arr(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&5u32.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for x in arr {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                KvVal::StrArr(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&8u32.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for s in arr {
                        push_str(&mut out, s);
                    }
                }
            }
        }
        let mut offset = 0u64;
        for (name, dims, ggml_type, bytes) in tensors {
            push_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ggml_type.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            offset = (offset + bytes.len() as u64 + 31) & !31;
        }
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        for (_, _, _, bytes) in tensors {
            out.extend_from_slice(bytes);
            while !out.len().is_multiple_of(32) {
                out.push(0);
            }
        }
        std::fs::write(path, out)?;
        Ok(())
    }

    fn det_f32_bytes(seed: usize, count: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 4);
        for i in 0..count {
            let v = (((seed * 31 + i * 17) % 23) as f32 - 11.0) * 0.025;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn ones_f32_bytes(count: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 4);
        for _ in 0..count {
            out.extend_from_slice(&1.0_f32.to_le_bytes());
        }
        out
    }

    pub(crate) fn gpt2_byte_vocab_plus_specials()
    -> Result<(Vec<String>, Vec<i32>), Box<dyn std::error::Error>> {
        let mut vocab = Vec::with_capacity(259);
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
                let c = char::from_u32(256 + extra).ok_or("invalid unicode scalar")?;
                extra += 1;
                c
            };
            vocab.push(ch.to_string());
        }
        let mut types = vec![1i32; 256];
        for sp in ["<|endoftext|>", "<|im_start|>", "<|im_end|>"] {
            vocab.push(sp.to_owned());
            types.push(3);
        }
        Ok((vocab, types))
    }

    /// Writes a tiny two-shard Qwen4 GGUF (byte-level vocabulary, MTP head) to a self-cleaning
    /// temp directory and returns the directory guard alongside the first shard's path.
    pub(crate) fn make_synthetic_two_shard_qwen4(
        merged_layout: bool,
    ) -> Result<(tempfile::TempDir, PathBuf), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let shard1 =
            make_synthetic_two_shard_qwen4_with_geometry(dir.path(), merged_layout, 16, 8, 16, 64)?;
        Ok((dir, shard1))
    }

    /// Writes a two-shard synthetic Qwen4 GGUF into `dir` with configurable projection widths
    /// (`h` must be divisible by `4` so 4 PLE heads match `h`) and `context_length`.
    pub(crate) fn make_synthetic_two_shard_qwen4_with_geometry(
        dir: &Path,
        merged_layout: bool,
        h: u64,
        lr: u64,
        exp_ff: u64,
        ctx_len: u32,
    ) -> Result<PathBuf, Box<dyn std::error::Error>> {
        std::fs::create_dir_all(dir)?;
        let s1 = dir.join("tiny-qwen4-00001-of-00002.gguf");
        let s2 = dir.join("tiny-qwen4-00002-of-00002.gguf");

        let (tokens, token_types) = gpt2_byte_vocab_plus_specials()?;
        let hc: u64 = 4;
        let hc_dim = h * hc;
        let vocab: u64 = tokens.len() as u64;
        let n_head: u64 = 4;
        let n_kv: u64 = 2;
        let hd: u64 = 16;
        let q_dim = n_head * hd;
        let q_gate_dim = q_dim * 2;
        let kv_dim = n_kv * hd;
        let idx_h: u64 = 2;
        let idx_hd: u64 = 16;
        let lin_k: u64 = 2;
        let lin_v: u64 = 4;
        let lin_hd: u64 = 8;
        let conv_k: u64 = 4;
        let val_dim = lin_v * lin_hd;
        let conv_dim = 2 * lin_k * lin_hd + val_dim;
        let n_exp: u64 = 4;
        let shexp_ff: u64 = exp_ff;
        let ple_hd: u64 = h / 4; // ple_heads(4) * ple_hd == h
        let ple_rows: u64 = 40;

        let mut t1: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let mut add = |name: String, dims: Vec<u64>, bytes: Vec<u8>| {
            t1.push((name, dims, 0, bytes));
        };
        add(
            "token_embd.weight".into(),
            vec![h, vocab],
            det_f32_bytes(1, (h * vocab) as usize),
        );
        add(
            "output_hc_norm.weight".into(),
            vec![h, hc],
            ones_f32_bytes(hc_dim as usize),
        );
        add(
            "output_hc_down.weight".into(),
            vec![hc_dim, lr],
            det_f32_bytes(2, (hc_dim * lr) as usize),
        );
        add(
            "output_hc_up.weight".into(),
            vec![lr, hc_dim],
            det_f32_bytes(3, (lr * hc_dim) as usize),
        );
        add(
            "output.weight".into(),
            vec![h, vocab],
            det_f32_bytes(4, (h * vocab) as usize),
        );
        add(
            "per_layer_token_embd.scale".into(),
            vec![1],
            1.25_f32.to_le_bytes().to_vec(),
        );

        // 4 trunk layers (0,1,2 linear GDN; 3 full QSA; PLE at layer 1) + 1 MTP layer (4 full QSA).
        for il in 0..5usize {
            let is_full = il == 3 || il == 4;
            add(
                format!("blk.{il}.hc_attn_norm.weight"),
                vec![h, hc],
                ones_f32_bytes(hc_dim as usize),
            );
            if merged_layout {
                add(
                    format!("blk.{il}.hc_attn_down_inject.weight"),
                    vec![hc_dim, lr + hc],
                    det_f32_bytes(10 + il, (hc_dim * (lr + hc)) as usize),
                );
            } else {
                add(
                    format!("blk.{il}.hc_attn_down.weight"),
                    vec![hc_dim, lr],
                    det_f32_bytes(10 + il, (hc_dim * lr) as usize),
                );
                add(
                    format!("blk.{il}.hc_attn_inject.weight"),
                    vec![hc_dim, hc],
                    det_f32_bytes(20 + il, (hc_dim * hc) as usize),
                );
            }
            add(
                format!("blk.{il}.hc_attn_up.weight"),
                vec![lr, hc_dim],
                det_f32_bytes(30 + il, (lr * hc_dim) as usize),
            );

            if is_full {
                if merged_layout {
                    add(
                        format!("blk.{il}.attn_qkv.weight"),
                        vec![h, q_gate_dim + 2 * kv_dim],
                        det_f32_bytes(40 + il, (h * (q_gate_dim + 2 * kv_dim)) as usize),
                    );
                } else {
                    add(
                        format!("blk.{il}.attn_q.weight"),
                        vec![h, q_gate_dim],
                        det_f32_bytes(40 + il, (h * q_gate_dim) as usize),
                    );
                    add(
                        format!("blk.{il}.attn_k.weight"),
                        vec![h, kv_dim],
                        det_f32_bytes(41 + il, (h * kv_dim) as usize),
                    );
                    add(
                        format!("blk.{il}.attn_v.weight"),
                        vec![h, kv_dim],
                        det_f32_bytes(42 + il, (h * kv_dim) as usize),
                    );
                }
                add(
                    format!("blk.{il}.attn_q_norm.weight"),
                    vec![hd],
                    ones_f32_bytes(hd as usize),
                );
                add(
                    format!("blk.{il}.attn_k_norm.weight"),
                    vec![hd],
                    ones_f32_bytes(hd as usize),
                );
                add(
                    format!("blk.{il}.indexer.q_proj.weight"),
                    vec![h, idx_h * idx_hd],
                    det_f32_bytes(50 + il, (h * idx_h * idx_hd) as usize),
                );
                add(
                    format!("blk.{il}.indexer.k_proj.weight"),
                    vec![h, idx_hd],
                    det_f32_bytes(55 + il, (h * idx_hd) as usize),
                );
                add(
                    format!("blk.{il}.indexer.q_norm.weight"),
                    vec![idx_hd],
                    ones_f32_bytes(idx_hd as usize),
                );
                add(
                    format!("blk.{il}.indexer.k_norm.weight"),
                    vec![idx_hd],
                    ones_f32_bytes(idx_hd as usize),
                );
                add(
                    format!("blk.{il}.attn_output.weight"),
                    vec![q_dim, h],
                    det_f32_bytes(60 + il, (q_dim * h) as usize),
                );
            } else {
                if merged_layout {
                    add(
                        format!("blk.{il}.attn_qkv_gate.weight"),
                        vec![h, conv_dim + val_dim],
                        det_f32_bytes(70 + il, (h * (conv_dim + val_dim)) as usize),
                    );
                    add(
                        format!("blk.{il}.ssm_beta_alpha.weight"),
                        vec![h, 2 * lin_v],
                        det_f32_bytes(75 + il, (h * 2 * lin_v) as usize),
                    );
                } else {
                    add(
                        format!("blk.{il}.attn_qkv.weight"),
                        vec![h, conv_dim],
                        det_f32_bytes(70 + il, (h * conv_dim) as usize),
                    );
                    add(
                        format!("blk.{il}.attn_gate.weight"),
                        vec![h, val_dim],
                        det_f32_bytes(72 + il, (h * val_dim) as usize),
                    );
                    add(
                        format!("blk.{il}.ssm_beta.weight"),
                        vec![h, lin_v],
                        det_f32_bytes(75 + il, (h * lin_v) as usize),
                    );
                    add(
                        format!("blk.{il}.ssm_alpha.weight"),
                        vec![h, lin_v],
                        det_f32_bytes(77 + il, (h * lin_v) as usize),
                    );
                }
                add(
                    format!("blk.{il}.ssm_conv1d.weight"),
                    vec![conv_k, conv_dim],
                    det_f32_bytes(80 + il, (conv_k * conv_dim) as usize),
                );
                add(
                    format!("blk.{il}.ssm_dt.bias"),
                    vec![lin_v],
                    det_f32_bytes(85 + il, lin_v as usize),
                );
                let mut neg_a = Vec::with_capacity((lin_v * 4) as usize);
                for _ in 0..lin_v {
                    neg_a.extend_from_slice(&(-0.4_f32).to_le_bytes());
                }
                add(format!("blk.{il}.ssm_a"), vec![lin_v], neg_a);
                add(
                    format!("blk.{il}.ssm_norm.weight"),
                    vec![lin_hd],
                    ones_f32_bytes(lin_hd as usize),
                );
                add(
                    format!("blk.{il}.ssm_out.weight"),
                    vec![val_dim, h],
                    det_f32_bytes(90 + il, (val_dim * h) as usize),
                );
            }

            add(
                format!("blk.{il}.hc_ffn_norm.weight"),
                vec![h, hc],
                ones_f32_bytes(hc_dim as usize),
            );
            if merged_layout {
                add(
                    format!("blk.{il}.hc_ffn_down_inject.weight"),
                    vec![hc_dim, lr + hc],
                    det_f32_bytes(100 + il, (hc_dim * (lr + hc)) as usize),
                );
            } else {
                add(
                    format!("blk.{il}.hc_ffn_down.weight"),
                    vec![hc_dim, lr],
                    det_f32_bytes(100 + il, (hc_dim * lr) as usize),
                );
                add(
                    format!("blk.{il}.hc_ffn_inject.weight"),
                    vec![hc_dim, hc],
                    det_f32_bytes(105 + il, (hc_dim * hc) as usize),
                );
            }
            add(
                format!("blk.{il}.hc_ffn_up.weight"),
                vec![lr, hc_dim],
                det_f32_bytes(110 + il, (lr * hc_dim) as usize),
            );

            if il == 1 {
                add(
                    format!("blk.{il}.ple_key.weight"),
                    vec![h, hc_dim],
                    det_f32_bytes(120, (h * hc_dim) as usize),
                );
                add(
                    format!("blk.{il}.ple_value.weight"),
                    vec![h, h],
                    det_f32_bytes(121, (h * h) as usize),
                );
                add(
                    format!("blk.{il}.ple_norm_key.weight"),
                    vec![h, hc],
                    ones_f32_bytes(hc_dim as usize),
                );
                add(
                    format!("blk.{il}.ple_norm_query.weight"),
                    vec![h, hc],
                    ones_f32_bytes(hc_dim as usize),
                );
                add(
                    format!("blk.{il}.ple_norm_conv.weight"),
                    vec![h, hc],
                    ones_f32_bytes(hc_dim as usize),
                );
                add(
                    format!("blk.{il}.ple_conv1d.weight"),
                    vec![conv_k, 1, hc_dim],
                    det_f32_bytes(122, (conv_k * hc_dim) as usize),
                );
            }

            add(
                format!("blk.{il}.ffn_gate_inp.weight"),
                vec![h, n_exp],
                det_f32_bytes(130 + il, (h * n_exp) as usize),
            );
            if merged_layout {
                add(
                    format!("blk.{il}.ffn_gate_up_exps.weight"),
                    vec![h, 2 * exp_ff, n_exp],
                    det_f32_bytes(140 + il, (h * 2 * exp_ff * n_exp) as usize),
                );
            } else {
                add(
                    format!("blk.{il}.ffn_gate_exps.weight"),
                    vec![h, exp_ff, n_exp],
                    det_f32_bytes(140 + il, (h * exp_ff * n_exp) as usize),
                );
                add(
                    format!("blk.{il}.ffn_up_exps.weight"),
                    vec![h, exp_ff, n_exp],
                    det_f32_bytes(145 + il, (h * exp_ff * n_exp) as usize),
                );
            }
            add(
                format!("blk.{il}.ffn_down_exps.weight"),
                vec![exp_ff, h, n_exp],
                det_f32_bytes(150 + il, (exp_ff * h * n_exp) as usize),
            );
            add(
                format!("blk.{il}.ffn_gate_inp_shexp.weight"),
                vec![h],
                det_f32_bytes(160 + il, h as usize),
            );
            add(
                format!("blk.{il}.ffn_gate_shexp.weight"),
                vec![h, shexp_ff],
                det_f32_bytes(161 + il, (h * shexp_ff) as usize),
            );
            add(
                format!("blk.{il}.ffn_up_shexp.weight"),
                vec![h, shexp_ff],
                det_f32_bytes(162 + il, (h * shexp_ff) as usize),
            );
            add(
                format!("blk.{il}.ffn_down_shexp.weight"),
                vec![shexp_ff, h],
                det_f32_bytes(163 + il, (shexp_ff * h) as usize),
            );

            if il == 4 {
                add(
                    "blk.4.nextn.enorm.weight".into(),
                    vec![h],
                    ones_f32_bytes(h as usize),
                );
                add(
                    "blk.4.nextn.hnorm.weight".into(),
                    vec![hc_dim],
                    ones_f32_bytes(hc_dim as usize),
                );
                add(
                    "blk.4.nextn.eh_proj.weight".into(),
                    vec![2 * h, h],
                    det_f32_bytes(200, (2 * h * h) as usize),
                );
                add(
                    "blk.4.nextn.hc_head_norm.weight".into(),
                    vec![h, hc],
                    ones_f32_bytes(hc_dim as usize),
                );
                add(
                    "blk.4.nextn.hc_head_down.weight".into(),
                    vec![hc_dim, lr],
                    det_f32_bytes(201, (hc_dim * lr) as usize),
                );
                add(
                    "blk.4.nextn.hc_head_up.weight".into(),
                    vec![lr, hc_dim],
                    det_f32_bytes(202, (lr * hc_dim) as usize),
                );
            }
        }

        let total_tensors = (t1.len() + 1) as u32;
        let kv1 = vec![
            ("general.architecture", KvVal::Str("qwen4exp".into())),
            ("general.name", KvVal::Str("Synthetic-Qwen4-Test".into())),
            ("split.no", KvVal::U16(0)),
            ("split.count", KvVal::U16(2)),
            ("split.tensors.count", KvVal::U32(total_tensors)),
            ("qwen4exp.block_count", KvVal::U32(5)),
            ("qwen4exp.embedding_length", KvVal::U32(h as u32)),
            ("qwen4exp.context_length", KvVal::U32(ctx_len)),
            ("qwen4exp.attention.head_count", KvVal::U32(n_head as u32)),
            ("qwen4exp.attention.head_count_kv", KvVal::U32(n_kv as u32)),
            ("qwen4exp.attention.key_length", KvVal::U32(hd as u32)),
            ("qwen4exp.attention.value_length", KvVal::U32(hd as u32)),
            (
                "qwen4exp.attention.layer_norm_rms_epsilon",
                KvVal::F32(1e-6),
            ),
            ("qwen4exp.full_attention_interval", KvVal::U32(4)),
            ("qwen4exp.rope.dimension_count", KvVal::U32(8)),
            ("qwen4exp.rope.freq_base", KvVal::F32(10_000_000.0)),
            (
                "qwen4exp.rope.dimension_sections",
                KvVal::U32Arr(vec![2, 1, 1, 0]),
            ),
            ("qwen4exp.ssm.conv_kernel", KvVal::U32(conv_k as u32)),
            ("qwen4exp.ssm.state_size", KvVal::U32(lin_hd as u32)),
            ("qwen4exp.ssm.group_count", KvVal::U32(lin_k as u32)),
            ("qwen4exp.ssm.time_step_rank", KvVal::U32(lin_v as u32)),
            ("qwen4exp.ssm.inner_size", KvVal::U32(val_dim as u32)),
            ("qwen4exp.hyper_connection.count", KvVal::U32(hc as u32)),
            ("qwen4exp.hyper_connection.low_rank", KvVal::U32(lr as u32)),
            (
                "qwen4exp.attention.indexer.head_count",
                KvVal::U32(idx_h as u32),
            ),
            (
                "qwen4exp.attention.indexer.key_length",
                KvVal::U32(idx_hd as u32),
            ),
            (
                "qwen4exp.attention.compress_ratios",
                KvVal::U32Arr(vec![0, 0, 0, 4, 4]),
            ),
            ("qwen4exp.attention.indexer.top_k", KvVal::U32(8)),
            ("qwen4exp.expert_count", KvVal::U32(n_exp as u32)),
            ("qwen4exp.expert_used_count", KvVal::U32(2)),
            (
                "qwen4exp.expert_feed_forward_length",
                KvVal::U32(exp_ff as u32),
            ),
            (
                "qwen4exp.expert_shared_feed_forward_length",
                KvVal::U32(shexp_ff as u32),
            ),
            ("qwen4exp.nextn_predict_layers", KvVal::U32(1)),
            ("qwen4exp.ple.layers", KvVal::U32Arr(vec![1])),
            ("qwen4exp.ple.ngram_size", KvVal::U32(3)),
            ("qwen4exp.ple.heads_per_ngram", KvVal::U32(2)),
            (
                "qwen4exp.embedding_length_per_layer_input",
                KvVal::U32(ple_hd as u32),
            ),
            ("qwen4exp.ple.conv_kernel", KvVal::U32(conv_k as u32)),
            ("qwen4exp.ple.eos_token_id", KvVal::U32(258)),
            (
                "qwen4exp.ple.layer_multipliers",
                KvVal::U64Arr(vec![3, 5, 7]),
            ),
            (
                "qwen4exp.ple.head_offsets",
                KvVal::U64Arr(vec![0, 7, 16, 27]),
            ),
            (
                "qwen4exp.ple.head_vocab_sizes",
                KvVal::U64Arr(vec![7, 9, 11, 13]),
            ),
            ("tokenizer.ggml.pre", KvVal::Str("qwen4".into())),
            ("tokenizer.ggml.tokens", KvVal::StrArr(tokens)),
            ("tokenizer.ggml.token_type", KvVal::I32Arr(token_types)),
            ("tokenizer.ggml.merges", KvVal::StrArr(Vec::new())),
            ("tokenizer.ggml.eos_token_id", KvVal::U32(258)),
        ];
        write_test_gguf(&s1, &kv1, &t1)?;

        let kv2 = vec![
            ("split.no", KvVal::U16(1)),
            ("split.count", KvVal::U16(2)),
            ("split.tensors.count", KvVal::U32(total_tensors)),
        ];
        let t2 = vec![(
            "per_layer_token_embd.weight".to_owned(),
            vec![ple_hd, ple_rows],
            0u32,
            det_f32_bytes(999, (ple_hd * ple_rows) as usize),
        )];
        write_test_gguf(&s2, &kv2, &t2)?;
        Ok(s1)
    }

    #[test]
    fn two_shard_qwen4_gguf_loads_lazy_engram_and_runs_bit_exact_across_k_and_layouts()
    -> Result<(), Box<dyn std::error::Error>> {
        for merged in [true, false] {
            let (_dir, shard1) = make_synthetic_two_shard_qwen4(merged)?;
            let mut sharded = ShardedGgufFile::open(&shard1)?;
            let tok = BpeTokenizer::from_sharded_gguf(&mut sharded)?;
            assert_eq!(tok.vocab_size(), 259);

            let mut model = Qwen4GgufModel::from_sharded_gguf(sharded, 2, 0)?;
            assert!(model.has_mtp());
            assert_eq!(model.lazy_engram_bytes(), 4 * 40 * 4);

            // Directly verify lazy shard-2 PLE row gather + non-unit scale (1.25) against raw fixture.
            let raw_ple = det_f32_bytes(999, 4 * 40);
            let gather_rows = [0u64, 5, 19, 39];
            let mut gathered = vec![0.0_f32; gather_rows.len() * 4];
            model.ple_lookup_concat(&gather_rows, &mut gathered)?;
            for (idx, &row) in gather_rows.iter().enumerate() {
                for d in 0..4usize {
                    let off = ((row as usize) * 4 + d) * 4;
                    let expected = f32::from_le_bytes([
                        raw_ple[off],
                        raw_ple[off + 1],
                        raw_ple[off + 2],
                        raw_ple[off + 3],
                    ]) * 1.25_f32;
                    assert_eq!(
                        gathered[idx * 4 + d].to_bits(),
                        expected.to_bits(),
                        "lazy shard-2 PLE gather mismatch at row={row}, d={d}"
                    );
                }
            }

            let cfg = model.config().clone();
            let mut r_seq = Qwen4Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
            let mut r_batch = Qwen4Runner::new_boxed(cfg, 32, KvPrecision::F32)?;

            let prompt = [3u32, 5, 7, 11, 13, 17, 19, 23, 29, 4, 6, 8];
            let mut seq_logits = Vec::new();
            for &t in &prompt {
                seq_logits = r_seq.forward_columns(&mut model, &[t])?.to_vec();
            }
            for (ci, chunk) in prompt.chunks(3).enumerate() {
                let is_last = (ci + 1) * 3 >= prompt.len();
                let opt = r_batch.forward_prefill_chunk(&mut model, chunk, is_last)?;
                if !is_last {
                    assert!(opt.is_none());
                }
                for col in 0..chunk.len() {
                    let abs_pos = ci * 3 + col;
                    if abs_pos + 1 < prompt.len() {
                        r_batch.sync_mtp_kv_from_trunk_col(
                            &mut model,
                            prompt[abs_pos + 1],
                            col,
                            abs_pos as u32,
                        )?;
                    }
                }
            }
            let batch_logits = r_batch.project_logits(&mut model, 2)?.to_vec();
            for (i, (&a, &b)) in seq_logits.iter().zip(batch_logits.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "Qwen4 GGUF (merged={merged}) K=3 vs K=1 mismatch at {i}: {a} vs {b}"
                );
            }

            let mtp_logits = r_batch.forward_mtp_draft_from_trunk_col(&mut model, 9, 2, 11)?;
            assert_eq!(mtp_logits.len(), 259);
            assert!(mtp_logits.iter().all(|v| v.is_finite()));

            // Verify EngineHandle auto-detection and speculative verify/commit exactness vs K=1!
            let mut plain_eng = load_engine(
                &shard1,
                EngineLoadOptions {
                    threads: 2,
                    max_seq_len: 48,
                    kv_precision: Some(KvPrecision::F32),
                    gpu_vram_bytes: 0,
                    gpu_backend: None,
                    glm_prefill_policy: fwe_runtime::glm5_ieee_ref::Glm5GpuPrefillPolicy::default(),
                    initial_slots: 1,
                    fpga_cfg: None,
                    use_speculative: false,
                    accel_qsa: true,
                    mmap_release_after_use: false,
                    expert_store: None,
                    allocator: None,
                },
            )?
            .engine;
            let mut spec_eng = load_engine(
                &shard1,
                EngineLoadOptions {
                    threads: 2,
                    max_seq_len: 48,
                    kv_precision: Some(KvPrecision::F32),
                    gpu_vram_bytes: 0,
                    gpu_backend: None,
                    glm_prefill_policy: fwe_runtime::glm5_ieee_ref::Glm5GpuPrefillPolicy::default(),
                    initial_slots: 1,
                    fpga_cfg: None,
                    use_speculative: true,
                    accel_qsa: true,
                    mmap_release_after_use: false,
                    expert_store: None,
                    allocator: None,
                },
            )?
            .engine;
            assert_eq!(plain_eng.arch_label(), "qwen4exp");

            let plain_first = argmax_token(
                plain_eng
                    .forward_prefill_chunk(&prompt, true)?
                    .ok_or("missing logits")?,
            )?;
            let mut plain_gen = vec![plain_first];
            let mut plain_step_logits = Vec::with_capacity(6);
            let mut cur = plain_first;
            for _ in 0..6 {
                let logits = plain_eng.forward_single_token(cur)?;
                plain_step_logits.push(logits.to_vec());
                cur = argmax_token(logits)?;
                plain_gen.push(cur);
            }

            // Speculative engine: prefill + sync MTP + run verify batches with forced accepted=0,
            // accepted=1 (partial), and accepted=2 (full) against plain_gen!
            let spec_first = argmax_token(
                spec_eng
                    .forward_prefill_chunk(&prompt, true)?
                    .ok_or("missing logits")?,
            )?;
            assert_eq!(spec_first, plain_gen[0]);
            for col in 0..prompt.len() - 1 {
                spec_eng.sync_mtp_kv(prompt[col + 1], col, col as u32)?;
            }
            // Step 1: force mismatch (accepted == 0)
            let _ = spec_eng.forward_mtp_from_trunk(
                plain_gen[0],
                prompt.len() - 1,
                (prompt.len() - 1) as u32,
            )?;
            let bad_draft = (plain_gen[1] + 1) % 256;
            let verify0 = [plain_gen[0], bad_draft, 0];
            let mut saved_logits = vec![0.0_f32; 259];
            let (acc0, tok0) = spec_eng.run_verify_batch(&verify0, Some(&mut saved_logits))?;
            assert_eq!(acc0, 0);
            assert_eq!(tok0, plain_gen[1]);
            for (i, (&got, &want)) in saved_logits
                .iter()
                .zip(plain_step_logits[0].iter())
                .enumerate()
            {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "accepted=0 verify logits mismatch at {i}"
                );
            }
            let (col0, pos0) =
                spec_eng.commit_verify_outcome(&verify0, 0, prompt.len() as u32, true, 48)?;
            assert_eq!((col0, pos0), (0, prompt.len() as u32));

            // Step 2: force partial acceptance (accepted == 1 out of 2), verifying that
            // run_verify_batch captures mismatch logits directly (no redundant lm_head on replay).
            let _ = spec_eng.forward_mtp_from_trunk(plain_gen[1], col0, pos0)?;
            let verify1 = [plain_gen[1], plain_gen[2], (plain_gen[3] + 1) % 256];
            let (acc1, tok1) = spec_eng.run_verify_batch(&verify1, Some(&mut saved_logits))?;
            assert_eq!(acc1, 1);
            assert_eq!(tok1, plain_gen[3]);
            assert_eq!(argmax_token(&saved_logits)?, plain_gen[3]);
            for (i, (&got, &want)) in saved_logits
                .iter()
                .zip(plain_step_logits[2].iter())
                .enumerate()
            {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "accepted=1 verify logits mismatch at {i}"
                );
            }
            let (col1, pos1) =
                spec_eng.commit_verify_outcome(&verify1, 1, (prompt.len() + 1) as u32, true, 48)?;
            assert_eq!(argmax_token(&saved_logits)?, plain_gen[3]);
            // Partial commit replays only the accepted drafts, so the last committed token
            // (`plain_gen[2]`) sits at replay column `accepted - 1` with position `pos_t0 + accepted`.
            assert_eq!(col1, 0);
            assert_eq!(pos1, (prompt.len() + 2) as u32);

            // Step 3: force full acceptance (accepted == 2 out of 2)
            let _ = spec_eng.forward_mtp_from_trunk(plain_gen[3], col1, pos1)?;
            let verify2 = [plain_gen[3], plain_gen[4], plain_gen[5]];
            let (acc2, tok2) = spec_eng.run_verify_batch(&verify2, Some(&mut saved_logits))?;
            assert_eq!(acc2, 2);
            assert_eq!(tok2, plain_gen[6]);
            assert_eq!(argmax_token(&saved_logits)?, plain_gen[6]);
            for (i, (&got, &want)) in saved_logits
                .iter()
                .zip(plain_step_logits[5].iter())
                .enumerate()
            {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "accepted=2 verify logits mismatch at {i}"
                );
            }
            let (col2, pos2) =
                spec_eng.commit_verify_outcome(&verify2, 2, (prompt.len() + 3) as u32, true, 48)?;
            assert_eq!(col2, 2);
            assert_eq!(pos2, (prompt.len() + 5) as u32);
            assert_eq!(spec_eng.mtp_position(), Some(spec_eng.trunk_position() - 1));
        }
        Ok(())
    }

    fn det_iq4_xs_bytes(seed: usize, in_dim: usize, out_rows: usize) -> Vec<u8> {
        let sb_per_row = in_dim / QK_K;
        let total = out_rows * sb_per_row;
        let mut out = Vec::with_capacity(total * IQ4_XS_BLOCK_BYTES);
        for b in 0..total {
            let mut blk = [0u8; IQ4_XS_BLOCK_BYTES];
            // f16 scale ~0.0625..0.125 (normal positive f16 bits: 0x2c00..0x3000)
            let d_bits: u16 = 0x2c00 + (((seed * 13 + b * 7) % 16) as u16) * 0x0040;
            blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
            // scales_h (2 bytes) + scales_l (4 bytes)
            blk[2] = ((seed + b * 3) & 0x55) as u8;
            blk[3] = ((seed * 5 + b) & 0x55) as u8;
            for j in 0..4 {
                blk[4 + j] = (((seed * 11 + b * 17 + j * 19) & 0x77) | 0x11) as u8;
            }
            for (j, byte) in blk[8..136].iter_mut().enumerate() {
                *byte = ((seed * 29 + b * 31 + j * 7) & 0xff) as u8;
            }
            out.extend_from_slice(&blk);
        }
        out
    }

    fn ref_iq4_xs_matvec(raw: &[u8], in_dim: usize, out_rows: usize, x: &[f32]) -> Vec<f32> {
        let sb_per_row = in_dim / QK_K;
        let act: Vec<Q8KBlock> = (0..sb_per_row)
            .map(|sb| {
                Q8KBlock::quantize(&x[sb * QK_K..(sb + 1) * QK_K])
                    .unwrap_or_else(|_| Q8KBlock::zero())
            })
            .collect();
        let blocks: Vec<Iq4XsBlock> = raw
            .as_chunks::<IQ4_XS_BLOCK_BYTES>()
            .0
            .iter()
            .map(|c| {
                Iq4XsBlock::from_le_bytes(c).unwrap_or_else(|_| {
                    Iq4XsBlock::from_le_bytes(&[0u8; IQ4_XS_BLOCK_BYTES])
                        .unwrap_or_else(|_| unreachable!())
                })
            })
            .collect();
        let mut out = vec![0.0_f32; out_rows];
        for (r, dst) in out.iter_mut().enumerate() {
            let row_blks = &blocks[r * sb_per_row..(r + 1) * sb_per_row];
            *dst = fwe_core::quant::vec_dot_iq4_xs_q8_k(row_blks, &act).unwrap_or(f32::NAN);
        }
        out
    }

    /// A two-layer `qwen4exp` GGUF with real IQ4_XS routed experts (h = expert ff = 256, four
    /// experts, top-2), plus layer 0's raw expert and shared-expert bytes.
    struct Iq4XsQwen4Fixture {
        _dir: tempfile::TempDir,
        gpath: PathBuf,
        l0_gate_exps: Vec<Vec<u8>>,
        l0_up_exps: Vec<Vec<u8>>,
        l0_down_exps: Vec<Vec<u8>>,
        l0_shexp_gate_inp: Vec<u8>,
        l0_shexp_gate: Vec<u8>,
        l0_shexp_up: Vec<u8>,
        l0_shexp_down: Vec<u8>,
    }

    const IQ4_FIXTURE_H: u64 = 256;
    const IQ4_FIXTURE_EXP_FF: u64 = 256;
    const IQ4_FIXTURE_SHEXP_FF: u64 = 256;

    fn write_iq4_xs_qwen4_fixture(
        merged_layout: bool,
    ) -> Result<Iq4XsQwen4Fixture, Box<dyn std::error::Error>> {
        // Block-aligned h=256, exp_ff=256, shexp_ff=256 exercising real IQ4_XS (GGML type 23)
        // for 3D MoE experts (merged and separate), shared gate `ffn_gate_inp_shexp`, and
        // shared expert projections, checking both direct Q8_K reference and K=3 vs K=1 logits.
        const GGML_IQ4_XS: u32 = 23;
        let h = IQ4_FIXTURE_H;
        let hc: u64 = 2;
        let hc_dim = h * hc;
        let lr: u64 = 16;
        let n_head: u64 = 4;
        let n_kv: u64 = 2;
        let hd: u64 = 32;
        let q_dim = n_head * hd;
        let q_gate_dim = q_dim * 2;
        let kv_dim = n_kv * hd;
        let idx_h: u64 = 2;
        let idx_hd: u64 = 32;
        let lin_k: u64 = 2;
        let lin_v: u64 = 4;
        let lin_hd: u64 = 16;
        let conv_k: u64 = 4;
        let val_dim = lin_v * lin_hd;
        let conv_dim = 2 * lin_k * lin_hd + val_dim;
        let n_exp: u64 = 4;
        let exp_ff = IQ4_FIXTURE_EXP_FF;
        let shexp_ff = IQ4_FIXTURE_SHEXP_FF;

        let (tokens, token_types) = gpt2_byte_vocab_plus_specials()?;
        let vocab = tokens.len() as u64;

        let dir = tempfile::tempdir()?;
        let gpath = dir.path().join("tiny-qwen4-iq4xs.gguf");

        let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = vec![
            (
                "token_embd.weight".into(),
                vec![h, vocab],
                0,
                det_f32_bytes(1, (h * vocab) as usize),
            ),
            (
                "output_hc_norm.weight".into(),
                vec![h, hc],
                0,
                ones_f32_bytes(hc_dim as usize),
            ),
            (
                "output_hc_down.weight".into(),
                vec![hc_dim, lr],
                0,
                det_f32_bytes(2, (hc_dim * lr) as usize),
            ),
            (
                "output_hc_up.weight".into(),
                vec![lr, hc_dim],
                0,
                det_f32_bytes(3, (lr * hc_dim) as usize),
            ),
            (
                "output.weight".into(),
                vec![h, vocab],
                GGML_IQ4_XS,
                det_iq4_xs_bytes(4, h as usize, vocab as usize),
            ),
        ];

        // Keep layer 0's raw IQ4_XS expert & shared-expert bytes for direct reference checks.
        let mut l0_gate_exps = Vec::new();
        let mut l0_up_exps = Vec::new();
        let mut l0_down_exps = Vec::new();
        let mut l0_shexp_gate_inp = Vec::new();
        let mut l0_shexp_gate = Vec::new();
        let mut l0_shexp_up = Vec::new();
        let mut l0_shexp_down = Vec::new();

        // 2 trunk layers: layer 0 Linear (GDN), layer 1 Full (QSA).
        for il in 0..2usize {
            tensors.push((
                format!("blk.{il}.hc_attn_norm.weight"),
                vec![h, hc],
                0,
                ones_f32_bytes(hc_dim as usize),
            ));
            tensors.push((
                format!("blk.{il}.hc_attn_down_inject.weight"),
                vec![hc_dim, lr + hc],
                0,
                det_f32_bytes(10 + il, (hc_dim * (lr + hc)) as usize),
            ));
            tensors.push((
                format!("blk.{il}.hc_attn_up.weight"),
                vec![lr, hc_dim],
                0,
                det_f32_bytes(20 + il, (lr * hc_dim) as usize),
            ));

            if il == 0 {
                tensors.push((
                    format!("blk.{il}.attn_qkv_gate.weight"),
                    vec![h, conv_dim + val_dim],
                    0,
                    det_f32_bytes(30, (h * (conv_dim + val_dim)) as usize),
                ));
                tensors.push((
                    format!("blk.{il}.ssm_beta_alpha.weight"),
                    vec![h, 2 * lin_v],
                    0,
                    det_f32_bytes(31, (h * 2 * lin_v) as usize),
                ));
                tensors.push((
                    format!("blk.{il}.ssm_conv1d.weight"),
                    vec![conv_k, conv_dim],
                    0,
                    det_f32_bytes(32, (conv_k * conv_dim) as usize),
                ));
                tensors.push((
                    format!("blk.{il}.ssm_dt.bias"),
                    vec![lin_v],
                    0,
                    det_f32_bytes(33, lin_v as usize),
                ));
                let mut neg_a = Vec::with_capacity((lin_v * 4) as usize);
                for _ in 0..lin_v {
                    neg_a.extend_from_slice(&(-0.3_f32).to_le_bytes());
                }
                tensors.push((format!("blk.{il}.ssm_a"), vec![lin_v], 0, neg_a));
                tensors.push((
                    format!("blk.{il}.ssm_norm.weight"),
                    vec![lin_hd],
                    0,
                    ones_f32_bytes(lin_hd as usize),
                ));
                tensors.push((
                    format!("blk.{il}.ssm_out.weight"),
                    vec![val_dim, h],
                    0,
                    det_f32_bytes(34, (val_dim * h) as usize),
                ));
            } else {
                tensors.push((
                    format!("blk.{il}.attn_qkv.weight"),
                    vec![h, q_gate_dim + 2 * kv_dim],
                    0,
                    det_f32_bytes(40, (h * (q_gate_dim + 2 * kv_dim)) as usize),
                ));
                tensors.push((
                    format!("blk.{il}.attn_q_norm.weight"),
                    vec![hd],
                    0,
                    ones_f32_bytes(hd as usize),
                ));
                tensors.push((
                    format!("blk.{il}.attn_k_norm.weight"),
                    vec![hd],
                    0,
                    ones_f32_bytes(hd as usize),
                ));
                tensors.push((
                    format!("blk.{il}.indexer.q_proj.weight"),
                    vec![h, idx_h * idx_hd],
                    0,
                    det_f32_bytes(41, (h * idx_h * idx_hd) as usize),
                ));
                tensors.push((
                    format!("blk.{il}.indexer.k_proj.weight"),
                    vec![h, idx_hd],
                    0,
                    det_f32_bytes(42, (h * idx_hd) as usize),
                ));
                tensors.push((
                    format!("blk.{il}.indexer.q_norm.weight"),
                    vec![idx_hd],
                    0,
                    ones_f32_bytes(idx_hd as usize),
                ));
                tensors.push((
                    format!("blk.{il}.indexer.k_norm.weight"),
                    vec![idx_hd],
                    0,
                    ones_f32_bytes(idx_hd as usize),
                ));
                tensors.push((
                    format!("blk.{il}.attn_output.weight"),
                    vec![q_dim, h],
                    0,
                    det_f32_bytes(43, (q_dim * h) as usize),
                ));
            }

            tensors.push((
                format!("blk.{il}.hc_ffn_norm.weight"),
                vec![h, hc],
                0,
                ones_f32_bytes(hc_dim as usize),
            ));
            tensors.push((
                format!("blk.{il}.hc_ffn_down_inject.weight"),
                vec![hc_dim, lr + hc],
                0,
                det_f32_bytes(50 + il, (hc_dim * (lr + hc)) as usize),
            ));
            tensors.push((
                format!("blk.{il}.hc_ffn_up.weight"),
                vec![lr, hc_dim],
                0,
                det_f32_bytes(60 + il, (lr * hc_dim) as usize),
            ));
            tensors.push((
                format!("blk.{il}.ffn_gate_inp.weight"),
                vec![h, n_exp],
                0,
                det_f32_bytes(70 + il, (h * n_exp) as usize),
            ));

            // Distinct IQ4_XS expert weights per expert index (0..4).
            let mut per_exp_gate = Vec::new();
            let mut per_exp_up = Vec::new();
            let mut per_exp_down = Vec::new();
            for e in 0..n_exp as usize {
                per_exp_gate.push(det_iq4_xs_bytes(
                    100 + il * 50 + e * 3,
                    h as usize,
                    exp_ff as usize,
                ));
                per_exp_up.push(det_iq4_xs_bytes(
                    101 + il * 50 + e * 3,
                    h as usize,
                    exp_ff as usize,
                ));
                per_exp_down.push(det_iq4_xs_bytes(
                    102 + il * 50 + e * 3,
                    exp_ff as usize,
                    h as usize,
                ));
            }
            if merged_layout {
                let mut merged_bytes = Vec::new();
                for e in 0..n_exp as usize {
                    merged_bytes.extend_from_slice(&per_exp_gate[e]);
                    merged_bytes.extend_from_slice(&per_exp_up[e]);
                }
                tensors.push((
                    format!("blk.{il}.ffn_gate_up_exps.weight"),
                    vec![h, 2 * exp_ff, n_exp],
                    GGML_IQ4_XS,
                    merged_bytes,
                ));
            } else {
                let flat_gate: Vec<u8> = per_exp_gate.iter().flatten().copied().collect();
                let flat_up: Vec<u8> = per_exp_up.iter().flatten().copied().collect();
                tensors.push((
                    format!("blk.{il}.ffn_gate_exps.weight"),
                    vec![h, exp_ff, n_exp],
                    GGML_IQ4_XS,
                    flat_gate,
                ));
                tensors.push((
                    format!("blk.{il}.ffn_up_exps.weight"),
                    vec![h, exp_ff, n_exp],
                    GGML_IQ4_XS,
                    flat_up,
                ));
            }
            let flat_down: Vec<u8> = per_exp_down.iter().flatten().copied().collect();
            tensors.push((
                format!("blk.{il}.ffn_down_exps.weight"),
                vec![exp_ff, h, n_exp],
                GGML_IQ4_XS,
                flat_down,
            ));

            // Shared expert with IQ4_XS gate_inp + IQ4_XS gate/up/down!
            let sh_gi = det_iq4_xs_bytes(200 + il * 10, h as usize, 1);
            let sh_g = det_iq4_xs_bytes(201 + il * 10, h as usize, shexp_ff as usize);
            let sh_u = det_iq4_xs_bytes(202 + il * 10, h as usize, shexp_ff as usize);
            let sh_d = det_iq4_xs_bytes(203 + il * 10, shexp_ff as usize, h as usize);
            if il == 0 {
                l0_gate_exps = per_exp_gate;
                l0_up_exps = per_exp_up;
                l0_down_exps = per_exp_down;
                l0_shexp_gate_inp = sh_gi.clone();
                l0_shexp_gate = sh_g.clone();
                l0_shexp_up = sh_u.clone();
                l0_shexp_down = sh_d.clone();
            }
            tensors.push((
                format!("blk.{il}.ffn_gate_inp_shexp.weight"),
                vec![h],
                GGML_IQ4_XS,
                sh_gi,
            ));
            tensors.push((
                format!("blk.{il}.ffn_gate_shexp.weight"),
                vec![h, shexp_ff],
                GGML_IQ4_XS,
                sh_g,
            ));
            tensors.push((
                format!("blk.{il}.ffn_up_shexp.weight"),
                vec![h, shexp_ff],
                GGML_IQ4_XS,
                sh_u,
            ));
            tensors.push((
                format!("blk.{il}.ffn_down_shexp.weight"),
                vec![shexp_ff, h],
                GGML_IQ4_XS,
                sh_d,
            ));
        }

        let kvs = vec![
            ("general.architecture", KvVal::Str("qwen4exp".into())),
            ("general.name", KvVal::Str("Synthetic-Qwen4-IQ4XS".into())),
            ("qwen4exp.block_count", KvVal::U32(2)),
            ("qwen4exp.embedding_length", KvVal::U32(h as u32)),
            ("qwen4exp.context_length", KvVal::U32(32)),
            ("qwen4exp.attention.head_count", KvVal::U32(n_head as u32)),
            ("qwen4exp.attention.head_count_kv", KvVal::U32(n_kv as u32)),
            ("qwen4exp.attention.key_length", KvVal::U32(hd as u32)),
            ("qwen4exp.attention.value_length", KvVal::U32(hd as u32)),
            (
                "qwen4exp.attention.layer_norm_rms_epsilon",
                KvVal::F32(1e-6),
            ),
            ("qwen4exp.full_attention_interval", KvVal::U32(2)),
            ("qwen4exp.rope.dimension_count", KvVal::U32(16)),
            ("qwen4exp.rope.freq_base", KvVal::F32(10_000_000.0)),
            (
                "qwen4exp.rope.dimension_sections",
                KvVal::U32Arr(vec![4, 2, 2, 0]),
            ),
            ("qwen4exp.ssm.conv_kernel", KvVal::U32(conv_k as u32)),
            ("qwen4exp.ssm.state_size", KvVal::U32(lin_hd as u32)),
            ("qwen4exp.ssm.group_count", KvVal::U32(lin_k as u32)),
            ("qwen4exp.ssm.time_step_rank", KvVal::U32(lin_v as u32)),
            ("qwen4exp.ssm.inner_size", KvVal::U32(val_dim as u32)),
            ("qwen4exp.hyper_connection.count", KvVal::U32(hc as u32)),
            ("qwen4exp.hyper_connection.low_rank", KvVal::U32(lr as u32)),
            (
                "qwen4exp.attention.indexer.head_count",
                KvVal::U32(idx_h as u32),
            ),
            (
                "qwen4exp.attention.indexer.key_length",
                KvVal::U32(idx_hd as u32),
            ),
            (
                "qwen4exp.attention.compress_ratios",
                KvVal::U32Arr(vec![0, 4]),
            ),
            ("qwen4exp.attention.indexer.top_k", KvVal::U32(8)),
            ("qwen4exp.expert_count", KvVal::U32(n_exp as u32)),
            ("qwen4exp.expert_used_count", KvVal::U32(2)),
            (
                "qwen4exp.expert_feed_forward_length",
                KvVal::U32(exp_ff as u32),
            ),
            (
                "qwen4exp.expert_shared_feed_forward_length",
                KvVal::U32(shexp_ff as u32),
            ),
            ("qwen4exp.nextn_predict_layers", KvVal::U32(0)),
            ("tokenizer.ggml.pre", KvVal::Str("qwen4".into())),
            ("tokenizer.ggml.tokens", KvVal::StrArr(tokens.clone())),
            (
                "tokenizer.ggml.token_type",
                KvVal::I32Arr(token_types.clone()),
            ),
            ("tokenizer.ggml.merges", KvVal::StrArr(Vec::new())),
            ("tokenizer.ggml.eos_token_id", KvVal::U32(258)),
        ];
        write_test_gguf(&gpath, &kvs, &tensors)?;
        Ok(Iq4XsQwen4Fixture {
            _dir: dir,
            gpath,
            l0_gate_exps,
            l0_up_exps,
            l0_down_exps,
            l0_shexp_gate_inp,
            l0_shexp_gate,
            l0_shexp_up,
            l0_shexp_down,
        })
    }

    #[test]
    fn iq4_xs_3d_experts_and_shared_gate_match_direct_q8k_reference_across_layouts()
    -> Result<(), Box<dyn std::error::Error>> {
        // Real IQ4_XS (GGML type 23) for 3D MoE experts (merged and separate), shared gate
        // `ffn_gate_inp_shexp`, and shared expert projections, checking both direct Q8_K
        // reference and K=3 vs K=1 logits.
        let h = IQ4_FIXTURE_H;
        let exp_ff = IQ4_FIXTURE_EXP_FF;
        let shexp_ff = IQ4_FIXTURE_SHEXP_FF;
        for merged_layout in [true, false] {
            let Iq4XsQwen4Fixture {
                _dir,
                gpath,
                l0_gate_exps,
                l0_up_exps,
                l0_down_exps,
                l0_shexp_gate_inp,
                l0_shexp_gate,
                l0_shexp_up,
                l0_shexp_down,
            } = write_iq4_xs_qwen4_fixture(merged_layout)?;

            let sharded = ShardedGgufFile::open(&gpath)?;
            let mut model = Qwen4GgufModel::from_sharded_gguf(sharded, 2, 0)?;

            // 1. Verify selected IQ4_XS routed experts match direct Q8_K reference bit-for-bit!
            let x: Vec<f32> = (0..h as usize)
                .map(|i| (((i * 13 + 5) % 19) as f32 - 9.0) * 0.05)
                .collect();
            let selected = [1usize, 3usize];
            let weights_sel = [0.65_f32, 0.35_f32];
            let mut actual_moe = vec![0.0_f32; h as usize];
            model.execute_moe_routed_experts(0, &x, &selected, &weights_sel, &mut actual_moe)?;
            let mut ref_moe = vec![0.0_f32; h as usize];
            for (&e, &w) in selected.iter().zip(weights_sel.iter()) {
                let g = ref_iq4_xs_matvec(&l0_gate_exps[e], h as usize, exp_ff as usize, &x);
                let u = ref_iq4_xs_matvec(&l0_up_exps[e], h as usize, exp_ff as usize, &x);
                let act: Vec<f32> = g
                    .iter()
                    .zip(u.iter())
                    .map(|(&gv, &uv)| silu(gv) * uv)
                    .collect();
                let d = ref_iq4_xs_matvec(&l0_down_exps[e], exp_ff as usize, h as usize, &act);
                for (dst, &dv) in ref_moe.iter_mut().zip(d.iter()) {
                    *dst += w * dv;
                }
            }
            for (i, (&a, &b)) in actual_moe.iter().zip(ref_moe.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "IQ4_XS routed expert mismatch (merged={merged_layout}) at {i}: {a} vs {b}"
                );
            }

            // 2. Verify IQ4_XS shared expert (including IQ4_XS gate_inp!) matches direct Q8_K bit-for-bit!
            let mut actual_sh = actual_moe.clone();
            model.add_moe_shared_expert(0, &x, 1, &mut actual_sh)?;
            let sh_score = ref_iq4_xs_matvec(&l0_shexp_gate_inp, h as usize, 1, &x)[0];
            let sh_g = ref_iq4_xs_matvec(&l0_shexp_gate, h as usize, shexp_ff as usize, &x);
            let sh_u = ref_iq4_xs_matvec(&l0_shexp_up, h as usize, shexp_ff as usize, &x);
            let sh_act: Vec<f32> = sh_g
                .iter()
                .zip(sh_u.iter())
                .map(|(&gv, &uv)| silu(gv) * uv)
                .collect();
            let sh_d = ref_iq4_xs_matvec(&l0_shexp_down, shexp_ff as usize, h as usize, &sh_act);
            let mut ref_sh = ref_moe;
            let sh_s = sigmoid(sh_score);
            for (dst, &dv) in ref_sh.iter_mut().zip(sh_d.iter()) {
                *dst += sh_s * dv;
            }
            for (i, (&a, &b)) in actual_sh.iter().zip(ref_sh.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "IQ4_XS shared expert mismatch (merged={merged_layout}) at {i}: {a} vs {b}"
                );
            }

            // 3. Verify full Qwen4Runner K=3 vs K=1 logits are bit-identical on IQ4_XS weights!
            let cfg = model.config().clone();
            let mut r_seq = Qwen4Runner::new_boxed(cfg.clone(), 16, KvPrecision::F32)?;
            let mut r_batch = Qwen4Runner::new_boxed(cfg, 16, KvPrecision::F32)?;
            let prompt = [3u32, 7, 11, 13, 17, 19];
            let mut seq_logits = Vec::new();
            for &t in &prompt {
                seq_logits = r_seq.forward_columns(&mut model, &[t])?.to_vec();
            }
            let mut batch_logits = Vec::new();
            for chunk in prompt.chunks(3) {
                batch_logits = r_batch.forward_columns(&mut model, chunk)?.to_vec();
            }
            for (i, (&a, &b)) in seq_logits.iter().zip(batch_logits.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "IQ4_XS Qwen4 K=3 vs K=1 logit mismatch (merged={merged_layout}) at {i}: {a} vs {b}"
                );
            }

            // 4. Verify active_k == 0 validates layer first and active_k > max_top_k is rejected.
            let mut zero_out = vec![1.0_f32; h as usize];
            model.execute_moe_routed_experts(0, &x, &[], &[], &mut zero_out)?;
            assert!(zero_out.iter().all(|&v| v == 0.0));
            assert!(
                model
                    .execute_moe_routed_experts(99, &x, &[], &[], &mut zero_out)
                    .is_err()
            );
            assert!(
                model
                    .execute_moe_routed_experts(0, &x, &[0, 1, 2], &[0.5, 0.3, 0.2], &mut zero_out)
                    .is_err()
            );
        }
        Ok(())
    }

    /// Logits of `prompt` fed in chunks of `chunk` columns.
    fn chunked_logits(
        model: &mut Qwen4GgufModel,
        prompt: &[u32],
        chunk: usize,
    ) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
        let mut runner = Qwen4Runner::new_boxed(model.config().clone(), 16, KvPrecision::F32)?;
        let mut out = Vec::new();
        for c in prompt.chunks(chunk) {
            out.push(runner.forward_columns(model, c)?.to_vec());
        }
        Ok(out)
    }

    #[test]
    fn fpga_expert_split_matches_cpu_only_bit_for_bit_across_k_and_layouts()
    -> Result<(), Box<dyn std::error::Error>> {
        let h = IQ4_FIXTURE_H as usize;
        for merged_layout in [true, false] {
            let fx = write_iq4_xs_qwen4_fixture(merged_layout)?;
            let mut cpu =
                Qwen4GgufModel::from_sharded_gguf(ShardedGgufFile::open(&fx.gpath)?, 2, 0)?;
            // 0.25 of 256 expert rows = 64 gate + 64 up rows per expert slice; K <= 2 on the FPGA.
            let cfg = FpgaSplitConfig::simulated(0.25)?.with_max_k(2)?;
            let mut split = Qwen4GgufModel::from_sharded_gguf_with_state(
                ShardedGgufFile::open(&fx.gpath)?,
                2,
                0,
                None,
                Some(&cfg),
            )?;
            assert_eq!(cpu.compute_placement(), ComputePlacement::SingleCpu);
            assert_eq!(
                split.compute_placement(),
                ComputePlacement::Split,
                "expert rows on the FPGA are a second arithmetic order"
            );
            let fpga = split.fpga_split().ok_or("FPGA split missing")?;
            assert_eq!(fpga.rows(), 64);
            assert_eq!(fpga.placed_layers(), 2);
            assert_eq!(fpga.max_k(), 2);
            // The MTP block (index `num_layers`) never takes the split path.
            assert!(!fpga.handles(2, 1));

            // Routed experts directly: all columns on the same experts, all on different ones,
            // and duplicates inside a column, for K = 1 and 2 (FPGA) and 3 (CPU only).
            let x: Vec<f32> = (0..3 * h)
                .map(|i| ((i as f32) * 0.021).sin() * 0.7)
                .collect();
            let routings: [&[usize]; 4] = [
                &[1, 3, 1, 3, 1, 3],
                &[0, 1, 2, 3, 0, 2],
                &[2, 2, 0, 1, 3, 3],
                &[3, 0, 3, 0, 1, 2],
            ];
            for idx in routings {
                for k in 1..=3usize {
                    let w: Vec<f32> = (0..2 * k).map(|s| 0.2 + 0.1 * s as f32).collect();
                    let mut want = vec![0.0_f32; k * h];
                    let mut got = vec![0.0_f32; k * h];
                    cpu.execute_moe_routed_experts_batch(
                        0,
                        &x[..k * h],
                        k,
                        2,
                        &idx[..2 * k],
                        &w,
                        &mut want,
                    )?;
                    split.reset_moe_stats();
                    split.execute_moe_routed_experts_batch(
                        0,
                        &x[..k * h],
                        k,
                        2,
                        &idx[..2 * k],
                        &w,
                        &mut got,
                    )?;
                    let batches = split.fpga_moe_stats().ok_or("stats missing")?.batches;
                    assert_eq!(batches, u64::from(k <= 2), "k={k} batches");
                    for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "merged={merged_layout} k={k} {idx:?} at {i}"
                        );
                    }
                }
            }

            // Whole runner: same logits CPU-only and split, chunked K = 1, 2 and 3.
            let prompt = [3u32, 7, 11, 13, 17, 19];
            for chunk in [1usize, 2, 3] {
                split.reset_moe_stats();
                let want = chunked_logits(&mut cpu, &prompt, chunk)?;
                let got = chunked_logits(&mut split, &prompt, chunk)?;
                assert_eq!(want.len(), got.len());
                for (a, b) in want.iter().flatten().zip(got.iter().flatten()) {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "merged={merged_layout} chunk={chunk}"
                    );
                }
                let st = split.fpga_moe_stats().ok_or("stats missing")?;
                if chunk <= 2 {
                    assert_eq!(st.batches, 2 * prompt.len().div_ceil(chunk) as u64);
                } else {
                    assert_eq!(st.batches, 0);
                }
            }

            // The engine loads a Qwen4 model with an FPGA config and reports the placement.
            let eng = load_engine(
                &fx.gpath,
                EngineLoadOptions {
                    threads: 2,
                    max_seq_len: 16,
                    kv_precision: Some(KvPrecision::F32),
                    gpu_vram_bytes: 0,
                    gpu_backend: None,
                    glm_prefill_policy: fwe_runtime::glm5_ieee_ref::Glm5GpuPrefillPolicy::default(),
                    initial_slots: 1,
                    fpga_cfg: Some(&cfg),
                    use_speculative: false,
                    accel_qsa: true,
                    mmap_release_after_use: false,
                    expert_store: None,
                    allocator: None,
                },
            )?
            .engine;
            assert!(
                eng.format_load_summary(0.0, KvPrecision::F32, "")
                    .contains("fpga_ddr4=")
            );
        }
        Ok(())
    }

    #[test]
    fn fpga_expert_split_falls_back_to_the_cpu_bit_for_bit()
    -> Result<(), Box<dyn std::error::Error>> {
        let h = IQ4_FIXTURE_H as usize;
        let fx = write_iq4_xs_qwen4_fixture(true)?;
        let cfg = FpgaSplitConfig::simulated(0.25)?.with_max_k(2)?;
        let load = |fpga: Option<&FpgaSplitConfig>| -> Result<_, Box<dyn std::error::Error>> {
            Ok(Qwen4GgufModel::from_sharded_gguf_with_state(
                ShardedGgufFile::open(&fx.gpath)?,
                2,
                0,
                None,
                fpga,
            )?)
        };
        let x: Vec<f32> = (0..2 * h)
            .map(|i| ((i as f32) * 0.017).cos() * 0.6)
            .collect();
        let w = [0.3_f32, 0.2, 0.4, 0.1];
        // K = 2 over four unique experts, and over two.
        let wide = [0usize, 1, 2, 3];
        let narrow = [1usize, 3, 3, 1];
        let run = |m: &mut Qwen4GgufModel,
                   idx: &[usize]|
         -> Result<(Vec<f32>, u64), Box<dyn std::error::Error>> {
            let mut out = vec![0.0_f32; 2 * h];
            m.reset_moe_stats();
            m.execute_moe_routed_experts_batch(0, &x, 2, 2, idx, &w, &mut out)?;
            let batches = m.fpga_moe_stats().map_or(0, |s| s.batches);
            Ok((out, batches))
        };
        let assert_bits = |want: &[f32], got: &[f32], what: &str| {
            for (i, (a, b)) in want.iter().zip(got).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{what} at {i}");
            }
        };
        let mut cpu = load(None)?;
        let (want_wide, _) = run(&mut cpu, &wide)?;
        let (want_narrow, _) = run(&mut cpu, &narrow)?;

        // More unique experts than one batch takes: that call runs on the CPU, the split stays on.
        let mut split = load(Some(&cfg))?;
        split.fpga.as_mut().ok_or("FPGA split missing")?.cap_jobs(3);
        let (got, batches) = run(&mut split, &wide)?;
        assert_bits(&want_wide, &got, "jobs over the cap");
        assert_eq!(batches, 0);
        let (got, batches) = run(&mut split, &narrow)?;
        assert_bits(&want_narrow, &got, "jobs under the cap");
        assert_eq!(batches, 1);
        assert!(!split.fpga_split().ok_or("FPGA split missing")?.faulted());

        // A failed submit or finish (after NaN reached the FPGA rows) recomputes on the CPU and
        // turns the split off for later calls.
        for fault in [InjectedFault::Submit, InjectedFault::Finish] {
            let mut split = load(Some(&cfg))?;
            split
                .fpga
                .as_mut()
                .ok_or("FPGA split missing")?
                .inject_fault(fault);
            let (got, batches) = run(&mut split, &wide)?;
            assert_bits(&want_wide, &got, &format!("{fault:?}"));
            assert_eq!(batches, 0, "{fault:?}");
            let fpga = split.fpga_split().ok_or("FPGA split missing")?;
            assert!(fpga.faulted(), "{fault:?}");
            assert!(!fpga.handles(0, 1));
            let (got, batches) = run(&mut split, &narrow)?;
            assert_bits(&want_narrow, &got, &format!("{fault:?} next call"));
            assert_eq!(batches, 0, "{fault:?} next call");
        }
        Ok(())
    }

    #[test]
    fn bitstream_without_a_queue_loads_cpu_only() {
        assert!(matches!(
            cpu_only_without_queue(Err(MoeFpgaError::QueueUnsupported)),
            Ok(None)
        ));
        assert!(matches!(
            cpu_only_without_queue(Err(MoeFpgaError::ShareOutOfRange {
                share: 0.001,
                ff: 512
            })),
            Err(Qwen4GgufError::Fpga(MoeFpgaError::ShareOutOfRange { .. }))
        ));
    }

    #[test]
    fn fpga_expert_split_leaves_non_iq4_xs_experts_on_the_cpu()
    -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, shard1) = make_synthetic_two_shard_qwen4(false)?;
        let cfg = FpgaSplitConfig::simulated(0.25)?;
        let model = Qwen4GgufModel::from_sharded_gguf_with_state(
            ShardedGgufFile::open(&shard1)?,
            2,
            0,
            None,
            Some(&cfg),
        )?;
        let fpga = model.fpga_split().ok_or("FPGA split missing")?;
        assert_eq!(fpga.placed_layers(), 0);
        assert_eq!(fpga.ddr4_used_bytes(), 0);
        Ok(())
    }
}
