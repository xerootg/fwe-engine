//! Multi-shard GLM-5.3-Flash (`glm5-next`) GGUF weight loader and row-parallel CPU
//! [`Glm5WeightProvider`].
//!
//! Key memory and numerical properties:
//! - Maps all GGUF shards read-only via `MAP_PRIVATE` ([`ShardedGgufMap`]) so 188+ GiB quantized
//!   checkpoints execute directly from the OS page cache without duplicating tensor payloads into
//!   anonymous heap allocations.
//! - Keeps every quantized matrix and 3D MoE expert stack in its exact GGUF storage type
//!   ([`DotWeight`]: `Q8_0`, `Q2_K`..`Q6_K`, `IQ2_XS`, `IQ3_XXS`, `IQ4_XS`) with zero conversion or
//!   re-quantization.
//! - Requires every precision-island tensor (layer norms, mHC base/scale, KDA `ssm_a`,
//!   `ssm_dt.bias`, `ssm_conv1d_*`, `ssm_norm`, MLA `q_a_norm`/`kv_a_norm`, indexer `k_norm`,
//!   `indexer.proj`, `indexer_compressor_ape`, and MoE router `ffn_gate_inp`/`exp_probs_b`) to be
//!   stored as `GgmlType::F32` with finite IEEE-754 values, materializing only those compact F32
//!   vectors (~225 MiB on the full 320B checkpoint) into aligned `Box<[f32]>` slices.
//! - Parallelizes quantized matrix-vector projections across disjoint output rows on the persistent
//!   zero-lock [`CpuBackend`] worker pool while evaluating each row in `fwe_core::ggml_dot::vec_dot`
//!   aarch64 NEON reduction order, preserving 1-thread == N-thread bit identity on `vec_dot`.

#![deny(unsafe_code)]

use std::fmt;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use fwe_backend_cpu::CpuBackend;
use fwe_core::backend::BackendError;
use fwe_core::ggml_dot::{DotMatrix, DotWeight, quantize_activation_row, vec_dot};
use fwe_core::ggml_quant::{QuantType, dequantize_row};
use fwe_core::glm5::{
    Glm5Config, Glm5Error, Glm5Ffn, Glm5Mixer, HC_MIX, HC_STREAMS, McHyperConnection,
};
use fwe_core::glm5_ffn::{ExpertStack, FfnError, Glm5Moe, Glm5Router, RoutedExperts, SwiGlu};
use fwe_core::glm5_indexer::IndexerWeights;
use fwe_core::glm5_mla::MlaWeights;
use fwe_core::kda::{KDA_CONV_KERNEL, KdaWeights};
use fwe_core::quant::QuantError;
use fwe_formats::gguf::{GgmlType, GgufError, MappedTensorSlice, ShardedGgufFile, ShardedGgufMap};
use fwe_runtime::glm5_model::{
    Glm5FfnWeights, Glm5MatrixOps, Glm5MixerWeights, Glm5NextnWeights, Glm5RunnerError,
    Glm5TrunkLayerWeights, Glm5WeightProvider,
};

/// Minimum output row count before fanning a quantized `dot_mat_vec` across background workers.
const MIN_PARALLEL_DOT_ROWS: usize = 16;

/// Classification of a tensor loaded from a `glm5-next` GGUF checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Glm5TensorRole {
    /// Precision-sensitive parameter required to remain `GgmlType::F32` without quantization.
    F32Island,
    /// Quantized 2D matrix or per-head 3D MLA projection (`attn_k_b`, `attn_v_b`) mapped zero-copy.
    QuantizedMatrix,
    /// Quantized 3D routed-expert stack (`[in_dim, out_dim, num_experts]`) mapped zero-copy.
    QuantizedExperts,
}

/// Validated metadata record for one tensor bound into [`Glm5GgufModel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedGlm5Tensor {
    name: String,
    ggml_type: GgmlType,
    role: Glm5TensorRole,
    byte_len: usize,
}

impl LoadedGlm5Tensor {
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn ggml_type(&self) -> GgmlType {
        self.ggml_type
    }

    #[must_use]
    pub const fn role(&self) -> Glm5TensorRole {
        self.role
    }

    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }
}

/// Errors raised while loading or validating a `glm5-next` GGUF checkpoint.
#[derive(Debug)]
pub enum Glm5GgufError {
    Gguf(GgufError),
    Backend(BackendError),
    Glm5(Glm5Error),
    Ffn(FfnError),
    Quant(QuantError),
    InvalidThreadCount(usize),
    MissingTensor(String),
    ShapeMismatch {
        tensor: String,
        expected: Vec<u64>,
        actual: Vec<u64>,
    },
    UnexpectedTensorType {
        tensor: String,
        expected: GgmlType,
        actual: GgmlType,
    },
    UnsupportedQuantizedMatrix {
        tensor: String,
        ggml_type: GgmlType,
    },
    InvalidByteLayout {
        tensor: String,
        expected: usize,
        actual: usize,
    },
    NonFiniteTensor(String),
    UnsupportedNextnLayers(usize),
    DimensionOverflow,
}

impl fmt::Display for Glm5GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(err) => write!(f, "GGUF error: {err}"),
            Self::Backend(err) => write!(f, "CPU backend error: {err}"),
            Self::Glm5(err) => write!(f, "GLM-5.3-Flash model error: {err}"),
            Self::Ffn(err) => write!(f, "GLM-5.3-Flash FFN error: {err}"),
            Self::Quant(err) => write!(f, "quantization layout error: {err}"),
            Self::InvalidThreadCount(n) => {
                write!(f, "GLM-5.3-Flash worker thread count must be >= 1, got {n}")
            }
            Self::MissingTensor(name) => {
                write!(f, "missing required GLM-5.3-Flash GGUF tensor `{name}`")
            }
            Self::ShapeMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "shape mismatch for GLM-5.3-Flash tensor `{tensor}`: expected {expected:?}, got {actual:?}"
            ),
            Self::UnexpectedTensorType {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "GLM-5.3-Flash F32 island tensor `{tensor}` must have storage type {expected:?}, got {actual:?}"
            ),
            Self::UnsupportedQuantizedMatrix { tensor, ggml_type } => write!(
                f,
                "GLM-5.3-Flash matrix tensor `{tensor}` has unsupported quantized dot type {ggml_type:?}"
            ),
            Self::InvalidByteLayout {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "invalid byte length for GLM-5.3-Flash tensor `{tensor}`: expected {expected}, got {actual}"
            ),
            Self::NonFiniteTensor(name) => {
                write!(f, "non-finite float in GLM-5.3-Flash F32 tensor `{name}`")
            }
            Self::UnsupportedNextnLayers(n) => write!(
                f,
                "GLM-5.3-Flash loader supports at most 1 NextN MTP block, got {n}"
            ),
            Self::DimensionOverflow => f.write_str("GLM-5.3-Flash tensor dimension overflow"),
        }
    }
}

impl std::error::Error for Glm5GgufError {}

impl From<GgufError> for Glm5GgufError {
    fn from(value: GgufError) -> Self {
        Self::Gguf(value)
    }
}

impl From<BackendError> for Glm5GgufError {
    fn from(value: BackendError) -> Self {
        Self::Backend(value)
    }
}

impl From<Glm5Error> for Glm5GgufError {
    fn from(value: Glm5Error) -> Self {
        Self::Glm5(value)
    }
}

impl From<FfnError> for Glm5GgufError {
    fn from(value: FfnError) -> Self {
        Self::Ffn(value)
    }
}

impl From<QuantError> for Glm5GgufError {
    fn from(value: QuantError) -> Self {
        Self::Quant(value)
    }
}

#[derive(Debug, Clone, Copy)]
struct MappedDot {
    weight: DotWeight,
    slice: MappedTensorSlice,
}

impl MappedDot {
    fn matrix<'a>(self, map: &'a ShardedGgufMap) -> Result<DotMatrix<'a>, Glm5RunnerError> {
        let bytes = map
            .bytes(self.slice)
            .map_err(|_| Glm5RunnerError::ConfigMismatch)?;
        Ok(DotMatrix::new(self.weight, bytes))
    }

    fn stack<'a>(
        self,
        map: &'a ShardedGgufMap,
        experts: usize,
    ) -> Result<ExpertStack<'a>, Glm5RunnerError> {
        let bytes = map
            .bytes(self.slice)
            .map_err(|_| Glm5RunnerError::ConfigMismatch)?;
        Ok(ExpertStack::new(self.weight, bytes, experts)?)
    }
}

#[derive(Debug)]
struct MappedDsa {
    q_a: MappedDot,
    q_b: MappedDot,
    kv_a: MappedDot,
    k_b: MappedDot,
    v_b: MappedDot,
    output: MappedDot,
    q_a_norm: Box<[f32]>,
    kv_a_norm: Box<[f32]>,
    idx_q_b: MappedDot,
    idx_k: MappedDot,
    idx_gate: MappedDot,
    idx_k_norm: Box<[f32]>,
    idx_k_norm_bias: Box<[f32]>,
    idx_proj: Box<[f32]>,
    idx_ape: Box<[f32]>,
}

impl MappedDsa {
    fn weights<'a>(
        &'a self,
        map: &'a ShardedGgufMap,
    ) -> Result<(MlaWeights<'a>, IndexerWeights<'a>), Glm5RunnerError> {
        Ok((
            MlaWeights {
                q_a: self.q_a.matrix(map)?,
                q_a_norm: &self.q_a_norm,
                q_b: self.q_b.matrix(map)?,
                kv_a: self.kv_a.matrix(map)?,
                kv_a_norm: &self.kv_a_norm,
                k_b: self.k_b.matrix(map)?,
                v_b: self.v_b.matrix(map)?,
                out: self.output.matrix(map)?,
            },
            IndexerWeights {
                q_b: self.idx_q_b.matrix(map)?,
                k: self.idx_k.matrix(map)?,
                k_norm: &self.idx_k_norm,
                k_norm_bias: &self.idx_k_norm_bias,
                proj: &self.idx_proj,
                gate: self.idx_gate.matrix(map)?,
                ape: &self.idx_ape,
            },
        ))
    }
}

#[derive(Debug)]
enum MappedMixer {
    Kda {
        q: MappedDot,
        k: MappedDot,
        v: MappedDot,
        f_a: MappedDot,
        f_b: MappedDot,
        beta: MappedDot,
        g_a: MappedDot,
        g_b: MappedDot,
        output: MappedDot,
        conv_q: Box<[f32]>,
        conv_k: Box<[f32]>,
        conv_v: Box<[f32]>,
        dt_bias: Box<[f32]>,
        ssm_a: Box<[f32]>,
        norm: Box<[f32]>,
    },
    Dsa(MappedDsa),
}

#[derive(Debug)]
struct MappedMoe {
    router_w: Box<[f32]>,
    router_b: Box<[f32]>,
    gate_exps: MappedDot,
    up_exps: MappedDot,
    down_exps: MappedDot,
    gate_shexp: MappedDot,
    up_shexp: MappedDot,
    down_shexp: MappedDot,
    clamp_exp: f32,
    clamp_shexp: f32,
}

impl MappedMoe {
    fn build<'a>(
        &'a self,
        config: &Glm5Config,
        map: &'a ShardedGgufMap,
    ) -> Result<Glm5Moe<'a>, Glm5RunnerError> {
        let hidden = config.hidden();
        let router = Glm5Router::new(
            &self.router_w,
            &self.router_b,
            hidden,
            config.experts_per_tok(),
            config.routed_scale(),
        )?;
        let exps = config.num_experts();
        let routed = RoutedExperts::new(
            self.gate_exps.stack(map, exps)?,
            self.up_exps.stack(map, exps)?,
            self.down_exps.stack(map, exps)?,
            hidden,
            config.expert_ffn(),
            self.clamp_exp,
        )?;
        let shared = SwiGlu::new(
            self.gate_shexp.matrix(map)?,
            self.up_shexp.matrix(map)?,
            self.down_shexp.matrix(map)?,
            hidden,
            config.shared_ffn(),
            self.clamp_shexp,
        )?;
        Ok(Glm5Moe::new(router, routed, shared)?)
    }
}

#[derive(Debug)]
enum MappedFfn {
    Dense {
        gate: MappedDot,
        up: MappedDot,
        down: MappedDot,
        limit: f32,
    },
    Moe(MappedMoe),
}

#[derive(Debug)]
struct MappedTrunkLayer {
    hc_attn_fn: MappedDot,
    hc_attn: McHyperConnection,
    attn_norm: Box<[f32]>,
    mixer: MappedMixer,
    hc_ffn_fn: MappedDot,
    hc_ffn: McHyperConnection,
    ffn_norm: Box<[f32]>,
    ffn: MappedFfn,
}

#[derive(Debug)]
struct MappedEmbed {
    qtype: QuantType,
    row_bytes: usize,
    slice: MappedTensorSlice,
}

#[derive(Debug)]
struct MappedNextnLayer {
    embed: Option<MappedEmbed>,
    enorm: Box<[f32]>,
    hnorm: Box<[f32]>,
    eh_proj: MappedDot,
    attn_norm: Box<[f32]>,
    dsa: MappedDsa,
    ffn_norm: Box<[f32]>,
    moe: MappedMoe,
    shared_head_norm: Option<Box<[f32]>>,
    shared_head_head: Option<MappedDot>,
}

#[derive(Debug)]
struct Glm5WeightStore {
    config: Glm5Config,
    map: ShardedGgufMap,
    embed: MappedEmbed,
    output_norm: Box<[f32]>,
    lm_head: MappedDot,
    layers: Vec<MappedTrunkLayer>,
    nextn: Option<MappedNextnLayer>,
    f32_island_bytes: usize,
    loaded_tensors: Vec<LoadedGlm5Tensor>,
}

impl Glm5WeightStore {
    fn trunk_layer(&self, layer: usize) -> Result<Glm5TrunkLayerWeights<'_>, Glm5RunnerError> {
        let num_layers = self.layers.len();
        let lw = self
            .layers
            .get(layer)
            .ok_or(Glm5RunnerError::LayerOutOfRange { layer, num_layers })?;

        let mixer = match &lw.mixer {
            MappedMixer::Kda {
                q,
                k,
                v,
                f_a,
                f_b,
                beta,
                g_a,
                g_b,
                output,
                conv_q,
                conv_k,
                conv_v,
                dt_bias,
                ssm_a,
                norm,
            } => Glm5MixerWeights::Kda(KdaWeights {
                q: q.matrix(&self.map)?,
                k: k.matrix(&self.map)?,
                v: v.matrix(&self.map)?,
                q_conv: conv_q,
                k_conv: conv_k,
                v_conv: conv_v,
                f_a: f_a.matrix(&self.map)?,
                f_b: f_b.matrix(&self.map)?,
                dt_bias,
                ssm_a,
                beta: beta.matrix(&self.map)?,
                g_a: g_a.matrix(&self.map)?,
                g_b: g_b.matrix(&self.map)?,
                norm,
                out: output.matrix(&self.map)?,
            }),
            MappedMixer::Dsa(dsa) => {
                let (mla, indexer) = dsa.weights(&self.map)?;
                Glm5MixerWeights::Dsa { mla, indexer }
            }
        };

        let hidden = self.config.hidden();
        let ffn = match &lw.ffn {
            MappedFfn::Dense {
                gate,
                up,
                down,
                limit,
            } => Glm5FfnWeights::Dense(SwiGlu::new(
                gate.matrix(&self.map)?,
                up.matrix(&self.map)?,
                down.matrix(&self.map)?,
                hidden,
                self.config.dense_ffn(),
                *limit,
            )?),
            MappedFfn::Moe(moe) => Glm5FfnWeights::Moe(moe.build(&self.config, &self.map)?),
        };

        Ok(Glm5TrunkLayerWeights {
            hc_attn_fn: lw.hc_attn_fn.matrix(&self.map)?,
            hc_attn: lw.hc_attn,
            attn_norm: &lw.attn_norm,
            mixer,
            hc_ffn_fn: lw.hc_ffn_fn.matrix(&self.map)?,
            hc_ffn: lw.hc_ffn,
            ffn_norm: &lw.ffn_norm,
            ffn,
        })
    }

    fn nextn_layer(&self) -> Result<Glm5NextnWeights<'_>, Glm5RunnerError> {
        let nw = self
            .nextn
            .as_ref()
            .ok_or(Glm5RunnerError::MtpNotConfigured)?;
        let (mla, indexer) = nw.dsa.weights(&self.map)?;
        let moe = nw.moe.build(&self.config, &self.map)?;
        let shared_head_norm = nw.shared_head_norm.as_deref().unwrap_or(&self.output_norm);
        Ok(Glm5NextnWeights {
            enorm: &nw.enorm,
            hnorm: &nw.hnorm,
            eh_proj: nw.eh_proj.matrix(&self.map)?,
            attn_norm: &nw.attn_norm,
            mla,
            indexer,
            ffn_norm: &nw.ffn_norm,
            moe,
            shared_head_norm,
        })
    }

    fn embed_from(
        &self,
        emb: &MappedEmbed,
        token_id: u32,
        dst: &mut [f32],
    ) -> Result<(), Glm5RunnerError> {
        let vocab_size = self.config.vocab_size();
        let row = token_id as usize;
        if row >= vocab_size {
            return Err(Glm5RunnerError::TokenOutOfVocabulary {
                token_id,
                vocab_size,
            });
        }
        let hidden = self.config.hidden();
        if dst.len() != hidden {
            return Err(Glm5Error::Length {
                what: "embedding destination",
                expected: hidden,
                actual: dst.len(),
            }
            .into());
        }
        let embed_bytes = self
            .map
            .bytes(emb.slice)
            .map_err(|_| Glm5RunnerError::ConfigMismatch)?;
        let start = row
            .checked_mul(emb.row_bytes)
            .ok_or(Glm5RunnerError::ConfigMismatch)?;
        let end = start
            .checked_add(emb.row_bytes)
            .ok_or(Glm5RunnerError::ConfigMismatch)?;
        let row_slice = embed_bytes
            .get(start..end)
            .ok_or(Glm5RunnerError::ConfigMismatch)?;
        dequantize_row(emb.qtype, row_slice, dst)?;
        Ok(())
    }
}

/// Telemetry counters recorded by [`Glm5GgufModel`] when `--profile` is enabled.
#[derive(Debug, Clone, Copy, Default)]
pub struct Glm5CpuProfile {
    pub dot_calls: u64,
    pub dot_ns: u64,
    pub lm_head_calls: u64,
    pub lm_head_ns: u64,
}

#[derive(Debug)]
struct Glm5CpuExec {
    cpu: CpuBackend,
    threads: NonZeroUsize,
    profile_enabled: bool,
    profile: Glm5CpuProfile,
}

impl Glm5CpuExec {
    fn execute_dot_mat_vec(
        &mut self,
        matrix: DotMatrix<'_>,
        x: &[f32],
        xq_scratch: &mut [u8],
        out: &mut [f32],
        is_lm_head: bool,
    ) -> Result<(), BackendError> {
        let t0 = self.profile_enabled.then(Instant::now);

        let weight = matrix.weight();
        let format = weight.activation_format();
        let raw = matrix.data();
        let cols = x.len();
        let rows = out.len();
        if cols == 0 || rows == 0 {
            return Ok(matrix.mat_vec_with_scratch(x, xq_scratch, out)?);
        }
        let row_bytes = weight.quant_type().row_bytes(cols)?;
        let Some(expected_raw) = rows.checked_mul(row_bytes) else {
            return Ok(matrix.mat_vec_with_scratch(x, xq_scratch, out)?);
        };
        if raw.len() != expected_raw {
            return Ok(matrix.mat_vec_with_scratch(x, xq_scratch, out)?);
        }
        let act_bytes = format.row_bytes(cols)?;
        let actual_scratch = xq_scratch.len();
        let xq = xq_scratch
            .get_mut(..act_bytes)
            .ok_or(QuantError::InvalidBlockLength {
                expected: act_bytes,
                actual: actual_scratch,
            })?;
        quantize_activation_row(format, x, xq)?;

        if self.threads.get() == 1 || rows < MIN_PARALLEL_DOT_ROWS {
            for (dst, row) in out.iter_mut().zip(raw.chunks_exact(row_bytes)) {
                *dst = vec_dot(weight, row, xq)?;
            }
        } else {
            let xq_ref: &[u8] = xq;
            let row_failed = AtomicBool::new(false);
            self.cpu.for_each_mut(out, &|row_idx, dst| {
                let start = row_idx * row_bytes;
                let row = &raw[start..start + row_bytes];
                match vec_dot(weight, row, xq_ref) {
                    Ok(v) => *dst = v,
                    Err(_) => row_failed.store(true, Ordering::Relaxed),
                }
            })?;
            if row_failed.load(Ordering::Relaxed) {
                for (dst, row) in out.iter_mut().zip(raw.chunks_exact(row_bytes)) {
                    *dst = vec_dot(weight, row, xq_ref)?;
                }
            }
        }

        if let Some(start) = t0 {
            let elapsed = start.elapsed().as_nanos() as u64;
            if is_lm_head {
                self.profile.lm_head_calls += 1;
                self.profile.lm_head_ns += elapsed;
            } else {
                self.profile.dot_calls += 1;
                self.profile.dot_ns += elapsed;
            }
        }
        Ok(())
    }
}

impl Glm5MatrixOps for Glm5CpuExec {
    fn dot_mat_vec(
        &mut self,
        matrix: DotMatrix<'_>,
        x: &[f32],
        xq_scratch: &mut [u8],
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        self.execute_dot_mat_vec(matrix, x, xq_scratch, out, false)
    }
}

/// Loaded GLM-5.3-Flash (`glm5-next`) checkpoint backed by zero-copy read-only shard `mmap`s and
/// a persistent row-parallel CPU worker pool.
#[derive(Debug)]
pub struct Glm5GgufModel {
    store: Glm5WeightStore,
    exec: Glm5CpuExec,
}

struct TensorLoader<'a> {
    map: &'a ShardedGgufMap,
    f32_island_bytes: usize,
    records: Vec<LoadedGlm5Tensor>,
}

impl<'a> TensorLoader<'a> {
    fn new(map: &'a ShardedGgufMap, capacity: usize) -> Self {
        Self {
            map,
            f32_island_bytes: 0,
            records: Vec::with_capacity(capacity),
        }
    }

    /// Loads a strict `GgmlType::F32` precision-island tensor without conversion or dequantization.
    fn load_f32_island(
        &mut self,
        name: &str,
        expected_dims: &[u64],
    ) -> Result<Box<[f32]>, Glm5GgufError> {
        self.load_f32_island_alt(name, &[expected_dims])
    }

    /// Loads a strict `GgmlType::F32` precision-island tensor matching any of `accepted_shapes`.
    fn load_f32_island_alt(
        &mut self,
        name: &str,
        accepted_shapes: &[&[u64]],
    ) -> Result<Box<[f32]>, Glm5GgufError> {
        let info = self
            .map
            .tensor(name)
            .ok_or_else(|| Glm5GgufError::MissingTensor(name.to_owned()))?;
        if info.ggml_type() != GgmlType::F32 {
            return Err(Glm5GgufError::UnexpectedTensorType {
                tensor: name.to_owned(),
                expected: GgmlType::F32,
                actual: info.ggml_type(),
            });
        }
        if !accepted_shapes.iter().any(|&s| info.dims() == s) {
            return Err(Glm5GgufError::ShapeMismatch {
                tensor: name.to_owned(),
                expected: accepted_shapes
                    .first()
                    .map(|s| s.to_vec())
                    .unwrap_or_default(),
                actual: info.dims().to_vec(),
            });
        }
        let mut elems: usize = 1;
        for &d in info.dims() {
            let du = usize::try_from(d).map_err(|_| Glm5GgufError::DimensionOverflow)?;
            elems = elems
                .checked_mul(du)
                .ok_or(Glm5GgufError::DimensionOverflow)?;
        }
        let expected_bytes = elems
            .checked_mul(core::mem::size_of::<f32>())
            .ok_or(Glm5GgufError::DimensionOverflow)?;
        let raw = self.map.tensor_bytes(name)?;
        if raw.len() != expected_bytes {
            return Err(Glm5GgufError::InvalidByteLayout {
                tensor: name.to_owned(),
                expected: expected_bytes,
                actual: raw.len(),
            });
        }
        let mut out = Vec::with_capacity(elems);
        for chunk in raw.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(*chunk);
            if !v.is_finite() {
                return Err(Glm5GgufError::NonFiniteTensor(name.to_owned()));
            }
            out.push(v);
        }
        self.f32_island_bytes = self
            .f32_island_bytes
            .checked_add(expected_bytes)
            .ok_or(Glm5GgufError::DimensionOverflow)?;
        self.records.push(LoadedGlm5Tensor {
            name: name.to_owned(),
            ggml_type: GgmlType::F32,
            role: Glm5TensorRole::F32Island,
            byte_len: expected_bytes,
        });
        Ok(out.into_boxed_slice())
    }

    fn load_dot_2d(
        &mut self,
        name: &str,
        expected_in: usize,
        expected_out: usize,
    ) -> Result<MappedDot, Glm5GgufError> {
        self.load_dot_with_dims(
            name,
            &[expected_in as u64, expected_out as u64],
            expected_out,
            expected_in,
        )
    }

    fn load_dot_3d(
        &mut self,
        name: &str,
        ne0: usize,
        ne1: usize,
        ne2: usize,
    ) -> Result<MappedDot, Glm5GgufError> {
        let rows = ne1
            .checked_mul(ne2)
            .ok_or(Glm5GgufError::DimensionOverflow)?;
        self.load_dot_with_dims(name, &[ne0 as u64, ne1 as u64, ne2 as u64], rows, ne0)
    }

    fn load_dot_with_dims(
        &mut self,
        name: &str,
        expected_dims: &[u64],
        rows: usize,
        cols: usize,
    ) -> Result<MappedDot, Glm5GgufError> {
        let info = self
            .map
            .tensor(name)
            .ok_or_else(|| Glm5GgufError::MissingTensor(name.to_owned()))?;
        if info.dims() != expected_dims {
            return Err(Glm5GgufError::ShapeMismatch {
                tensor: name.to_owned(),
                expected: expected_dims.to_vec(),
                actual: info.dims().to_vec(),
            });
        }
        let ggml_type = info.ggml_type();
        let qtype = ggml_type.to_core_quant_type().map_err(|_| {
            Glm5GgufError::UnsupportedQuantizedMatrix {
                tensor: name.to_owned(),
                ggml_type,
            }
        })?;
        let weight =
            DotWeight::try_from(qtype).map_err(|_| Glm5GgufError::UnsupportedQuantizedMatrix {
                tensor: name.to_owned(),
                ggml_type,
            })?;
        let slice = self.map.tensor_slice(name)?;
        let bytes = self.map.bytes(slice)?;
        DotMatrix::new(weight, bytes).check_shape(rows, cols)?;
        self.records.push(LoadedGlm5Tensor {
            name: name.to_owned(),
            ggml_type,
            role: Glm5TensorRole::QuantizedMatrix,
            byte_len: bytes.len(),
        });
        Ok(MappedDot { weight, slice })
    }

    fn load_experts_3d(
        &mut self,
        name: &str,
        expected_in: usize,
        expected_out: usize,
        num_experts: usize,
    ) -> Result<MappedDot, Glm5GgufError> {
        let expected_dims = [expected_in as u64, expected_out as u64, num_experts as u64];
        let info = self
            .map
            .tensor(name)
            .ok_or_else(|| Glm5GgufError::MissingTensor(name.to_owned()))?;
        if info.dims() != expected_dims {
            return Err(Glm5GgufError::ShapeMismatch {
                tensor: name.to_owned(),
                expected: expected_dims.to_vec(),
                actual: info.dims().to_vec(),
            });
        }
        let ggml_type = info.ggml_type();
        let qtype = ggml_type.to_core_quant_type().map_err(|_| {
            Glm5GgufError::UnsupportedQuantizedMatrix {
                tensor: name.to_owned(),
                ggml_type,
            }
        })?;
        let weight =
            DotWeight::try_from(qtype).map_err(|_| Glm5GgufError::UnsupportedQuantizedMatrix {
                tensor: name.to_owned(),
                ggml_type,
            })?;
        let slice = self.map.tensor_slice(name)?;
        let bytes = self.map.bytes(slice)?;
        let _ = ExpertStack::new(weight, bytes, num_experts)?;
        let row_bytes = weight.quant_type().row_bytes(expected_in)?;
        let expected_bytes = row_bytes
            .checked_mul(expected_out)
            .and_then(|per_exp| per_exp.checked_mul(num_experts))
            .ok_or(Glm5GgufError::DimensionOverflow)?;
        if bytes.len() != expected_bytes {
            return Err(Glm5GgufError::InvalidByteLayout {
                tensor: name.to_owned(),
                expected: expected_bytes,
                actual: bytes.len(),
            });
        }
        self.records.push(LoadedGlm5Tensor {
            name: name.to_owned(),
            ggml_type,
            role: Glm5TensorRole::QuantizedExperts,
            byte_len: bytes.len(),
        });
        Ok(MappedDot { weight, slice })
    }

    fn load_dsa(&mut self, il: usize, config: &Glm5Config) -> Result<MappedDsa, Glm5GgufError> {
        let p = |suffix: &str| format!("blk.{il}.{suffix}");
        let hidden = config.hidden();
        let mla = config.mla();
        let idx = config.indexer();

        let q_rank = mla.q_rank();
        let latent = mla.latent();
        let mla_heads = mla.heads();
        let k_dim = mla.key_dim();
        let v_dim = mla.value_dim();
        let q_total = mla_heads
            .checked_mul(k_dim)
            .ok_or(Glm5GgufError::DimensionOverflow)?;
        let v_total = mla_heads
            .checked_mul(v_dim)
            .ok_or(Glm5GgufError::DimensionOverflow)?;

        let q_a_norm = self.load_f32_island(&p("attn_q_a_norm.weight"), &[q_rank as u64])?;
        let kv_a_norm = self.load_f32_island(&p("attn_kv_a_norm.weight"), &[latent as u64])?;
        let q_a = self.load_dot_2d(&p("attn_q_a.weight"), hidden, q_rank)?;
        let q_b = self.load_dot_2d(&p("attn_q_b.weight"), q_rank, q_total)?;
        let kv_a = self.load_dot_2d(&p("attn_kv_a_mqa.weight"), hidden, latent)?;
        let k_b = self.load_dot_3d(&p("attn_k_b.weight"), k_dim, latent, mla_heads)?;
        let v_b = self.load_dot_3d(&p("attn_v_b.weight"), latent, v_dim, mla_heads)?;
        let output = self.load_dot_2d(&p("attn_output.weight"), v_total, hidden)?;

        let d_idx = idx.head_dim();
        let h_idx = idx.heads();
        let idx_q_total = h_idx
            .checked_mul(d_idx)
            .ok_or(Glm5GgufError::DimensionOverflow)?;
        let idx_k_norm = self.load_f32_island(&p("indexer.k_norm.weight"), &[d_idx as u64])?;
        let idx_k_norm_bias = self.load_f32_island(&p("indexer.k_norm.bias"), &[d_idx as u64])?;
        let idx_proj =
            self.load_f32_island(&p("indexer.proj.weight"), &[hidden as u64, h_idx as u64])?;
        let idx_k = self.load_dot_2d(&p("indexer.attn_k.weight"), hidden, d_idx)?;
        let idx_q_b = self.load_dot_2d(&p("indexer.attn_q_b.weight"), q_rank, idx_q_total)?;
        let idx_gate = self.load_dot_2d(&p("indexer_compressor_gate.weight"), hidden, d_idx)?;
        let idx_ape = self.load_f32_island(
            &p("indexer_compressor_ape.weight"),
            &[d_idx as u64, idx.pool() as u64],
        )?;

        Ok(MappedDsa {
            q_a,
            q_b,
            kv_a,
            k_b,
            v_b,
            output,
            q_a_norm,
            kv_a_norm,
            idx_q_b,
            idx_k,
            idx_gate,
            idx_k_norm,
            idx_k_norm_bias,
            idx_proj,
            idx_ape,
        })
    }

    fn load_moe(
        &mut self,
        il: usize,
        config: &Glm5Config,
        clamp_shexp: f32,
    ) -> Result<MappedMoe, Glm5GgufError> {
        let p = |suffix: &str| format!("blk.{il}.{suffix}");
        let hidden = config.hidden();
        let exps = config.num_experts();
        let e_inter = config.expert_ffn();
        let s_inter = config.shared_ffn();
        let clamp_exp = config
            .swiglu_clamp_exp(il)
            .ok_or(Glm5GgufError::DimensionOverflow)?;

        let router_w =
            self.load_f32_island(&p("ffn_gate_inp.weight"), &[hidden as u64, exps as u64])?;
        let router_b = self.load_f32_island(&p("exp_probs_b.bias"), &[exps as u64])?;
        let gate_exps = self.load_experts_3d(&p("ffn_gate_exps.weight"), hidden, e_inter, exps)?;
        let down_exps = self.load_experts_3d(&p("ffn_down_exps.weight"), e_inter, hidden, exps)?;
        let up_exps = self.load_experts_3d(&p("ffn_up_exps.weight"), hidden, e_inter, exps)?;

        let gate_shexp = self.load_dot_2d(&p("ffn_gate_shexp.weight"), hidden, s_inter)?;
        let down_shexp = self.load_dot_2d(&p("ffn_down_shexp.weight"), s_inter, hidden)?;
        let up_shexp = self.load_dot_2d(&p("ffn_up_shexp.weight"), hidden, s_inter)?;

        let mapped = MappedMoe {
            router_w,
            router_b,
            gate_exps,
            up_exps,
            down_exps,
            gate_shexp,
            up_shexp,
            down_shexp,
            clamp_exp,
            clamp_shexp,
        };
        let _ = mapped.build(config, self.map).map_err(|err| match err {
            Glm5RunnerError::Ffn(e) => Glm5GgufError::Ffn(e),
            Glm5RunnerError::Quant(e) => Glm5GgufError::Quant(e),
            Glm5RunnerError::Glm5(e) => Glm5GgufError::Glm5(e),
            _ => Glm5GgufError::DimensionOverflow,
        })?;
        Ok(mapped)
    }
}

impl Glm5GgufModel {
    /// Validates and maps a single-file or multi-shard `glm5-next` GGUF checkpoint.
    pub fn from_sharded_gguf(
        gguf: ShardedGgufFile,
        num_threads: usize,
    ) -> Result<Self, Glm5GgufError> {
        let threads =
            NonZeroUsize::new(num_threads).ok_or(Glm5GgufError::InvalidThreadCount(num_threads))?;
        let config = gguf.extract_glm5_config()?;
        #[allow(unsafe_code)]
        // SAFETY: Checkpoint GGUF shard files opened by the CLI are read-only model artifacts that
        // remain immutable and untruncated on disk for the lifetime of `Glm5GgufModel`.
        let map = unsafe { gguf.into_read_only_map() }?;

        let hidden = config.hidden();
        let vocab_size = config.vocab_size();
        let spec = config.spec();
        let kda = config.kda();
        let num_layers = spec.layers();
        let nextn_layers = spec.nextn_layers();
        if nextn_layers > 1 {
            return Err(Glm5GgufError::UnsupportedNextnLayers(nextn_layers));
        }

        let mut loader = TensorLoader::new(&map, (num_layers + nextn_layers) * 24 + 6);
        let embed_dot = loader.load_dot_2d("token_embd.weight", hidden, vocab_size)?;
        let embed_qtype = embed_dot.weight.quant_type();
        let embed = MappedEmbed {
            qtype: embed_qtype,
            row_bytes: embed_qtype.row_bytes(hidden)?,
            slice: embed_dot.slice,
        };

        let output_norm = loader.load_f32_island("output_norm.weight", &[hidden as u64])?;
        let lm_head = if config.tie_word_embeddings() {
            embed_dot
        } else {
            loader.load_dot_2d("output.weight", hidden, vocab_size)?
        };

        let hc_in = HC_STREAMS
            .checked_mul(hidden)
            .ok_or(Glm5GgufError::DimensionOverflow)?;
        let mut layers = Vec::with_capacity(num_layers);

        for il in 0..num_layers {
            let p = |suffix: &str| format!("blk.{il}.{suffix}");
            let attn_norm = loader.load_f32_island(&p("attn_norm.weight"), &[hidden as u64])?;
            let ffn_norm = loader.load_f32_island(&p("ffn_norm.weight"), &[hidden as u64])?;

            let hc_attn_fn = loader.load_dot_2d(&p("hc_attn_fn.weight"), hc_in, HC_MIX)?;
            let hc_attn_base =
                loader.load_f32_island(&p("hc_attn_base.weight"), &[HC_MIX as u64])?;
            let hc_attn_scale = loader.load_f32_island(&p("hc_attn_scale.weight"), &[3])?;
            let hc_attn = McHyperConnection::new(spec, &hc_attn_scale, &hc_attn_base)?;

            let hc_ffn_fn = loader.load_dot_2d(&p("hc_ffn_fn.weight"), hc_in, HC_MIX)?;
            let hc_ffn_base = loader.load_f32_island(&p("hc_ffn_base.weight"), &[HC_MIX as u64])?;
            let hc_ffn_scale = loader.load_f32_island(&p("hc_ffn_scale.weight"), &[3])?;
            let hc_ffn = McHyperConnection::new(spec, &hc_ffn_scale, &hc_ffn_base)?;

            let mixer = match spec.mixers()[il] {
                Glm5Mixer::Kda => {
                    let inner = kda.inner();
                    let kd = kda.head_dim();
                    let heads = kda.heads();
                    let conv_3d = [KDA_CONV_KERNEL as u64, 1, inner as u64];
                    let conv_4d = [KDA_CONV_KERNEL as u64, 1, inner as u64, 1];
                    let conv_shapes: [&[u64]; 2] = [&conv_3d, &conv_4d];

                    let conv_q =
                        loader.load_f32_island_alt(&p("ssm_conv1d_q.weight"), &conv_shapes)?;
                    let conv_k =
                        loader.load_f32_island_alt(&p("ssm_conv1d_k.weight"), &conv_shapes)?;
                    let conv_v =
                        loader.load_f32_island_alt(&p("ssm_conv1d_v.weight"), &conv_shapes)?;

                    let q = loader.load_dot_2d(&p("attn_q.weight"), hidden, inner)?;
                    let k = loader.load_dot_2d(&p("attn_k.weight"), hidden, inner)?;
                    let v = loader.load_dot_2d(&p("attn_v.weight"), hidden, inner)?;
                    let f_a = loader.load_dot_2d(&p("ssm_f_a.weight"), hidden, kd)?;
                    let f_b = loader.load_dot_2d(&p("ssm_f_b.weight"), kd, inner)?;
                    let beta = loader.load_dot_2d(&p("ssm_beta.weight"), hidden, heads)?;
                    let ssm_a = loader.load_f32_island(&p("ssm_a"), &[heads as u64])?;
                    let dt_bias = loader.load_f32_island(&p("ssm_dt.bias"), &[inner as u64])?;
                    let g_a = loader.load_dot_2d(&p("ssm_g_a.weight"), hidden, kd)?;
                    let g_b = loader.load_dot_2d(&p("ssm_g_b.weight"), kd, inner)?;
                    let norm = loader.load_f32_island(&p("ssm_norm.weight"), &[kd as u64])?;
                    let output = loader.load_dot_2d(&p("attn_output.weight"), inner, hidden)?;

                    MappedMixer::Kda {
                        q,
                        k,
                        v,
                        f_a,
                        f_b,
                        beta,
                        g_a,
                        g_b,
                        output,
                        conv_q,
                        conv_k,
                        conv_v,
                        dt_bias,
                        ssm_a,
                        norm,
                    }
                }
                Glm5Mixer::Dsa => MappedMixer::Dsa(loader.load_dsa(il, &config)?),
            };

            let clamp_shexp = config
                .swiglu_clamp_shexp(il)
                .ok_or(Glm5GgufError::DimensionOverflow)?;
            let ffn = match spec.ffn(il) {
                Some(Glm5Ffn::Dense) => {
                    let inter = config.dense_ffn();
                    let gate = loader.load_dot_2d(&p("ffn_gate.weight"), hidden, inter)?;
                    let down = loader.load_dot_2d(&p("ffn_down.weight"), inter, hidden)?;
                    let up = loader.load_dot_2d(&p("ffn_up.weight"), hidden, inter)?;
                    // Validate dense FFN invariants and clamp limit at load time.
                    let _ = SwiGlu::new(
                        DotMatrix::new(gate.weight, map.bytes(gate.slice)?),
                        DotMatrix::new(up.weight, map.bytes(up.slice)?),
                        DotMatrix::new(down.weight, map.bytes(down.slice)?),
                        hidden,
                        inter,
                        clamp_shexp,
                    )?;
                    MappedFfn::Dense {
                        gate,
                        up,
                        down,
                        limit: clamp_shexp,
                    }
                }
                Some(Glm5Ffn::Moe) => MappedFfn::Moe(loader.load_moe(il, &config, clamp_shexp)?),
                None => return Err(Glm5GgufError::DimensionOverflow),
            };

            layers.push(MappedTrunkLayer {
                hc_attn_fn,
                hc_attn,
                attn_norm,
                mixer,
                hc_ffn_fn,
                hc_ffn,
                ffn_norm,
                ffn,
            });
        }

        let nextn = if nextn_layers == 1 {
            let il = num_layers;
            let p = |suffix: &str| format!("blk.{il}.{suffix}");
            let two_hidden = hidden
                .checked_mul(2)
                .ok_or(Glm5GgufError::DimensionOverflow)?;

            let enorm = loader.load_f32_island(&p("nextn.enorm.weight"), &[hidden as u64])?;
            let hnorm = loader.load_f32_island(&p("nextn.hnorm.weight"), &[hidden as u64])?;
            let eh_proj = loader.load_dot_2d(&p("nextn.eh_proj.weight"), two_hidden, hidden)?;

            let opt_embed_name = p("nextn.embed_tokens.weight");
            let nextn_embed = if map.tensor(&opt_embed_name).is_some() {
                let d = loader.load_dot_2d(&opt_embed_name, hidden, vocab_size)?;
                let qt = d.weight.quant_type();
                Some(MappedEmbed {
                    qtype: qt,
                    row_bytes: qt.row_bytes(hidden)?,
                    slice: d.slice,
                })
            } else {
                None
            };

            let attn_norm = loader.load_f32_island(&p("attn_norm.weight"), &[hidden as u64])?;
            let dsa = loader.load_dsa(il, &config)?;
            let ffn_norm = loader.load_f32_island(&p("ffn_norm.weight"), &[hidden as u64])?;
            let clamp_shexp = config
                .swiglu_clamp_shexp(il)
                .ok_or(Glm5GgufError::DimensionOverflow)?;
            let moe = loader.load_moe(il, &config, clamp_shexp)?;

            let opt_norm_name = p("nextn.shared_head_norm.weight");
            let shared_head_norm = if map.tensor(&opt_norm_name).is_some() {
                Some(loader.load_f32_island(&opt_norm_name, &[hidden as u64])?)
            } else {
                None
            };

            let opt_head_name = p("nextn.shared_head_head.weight");
            let shared_head_head = if map.tensor(&opt_head_name).is_some() {
                Some(loader.load_dot_2d(&opt_head_name, hidden, vocab_size)?)
            } else {
                None
            };

            Some(MappedNextnLayer {
                embed: nextn_embed,
                enorm,
                hnorm,
                eh_proj,
                attn_norm,
                dsa,
                ffn_norm,
                moe,
                shared_head_norm,
                shared_head_head,
            })
        } else {
            None
        };

        let f32_island_bytes = loader.f32_island_bytes;
        let loaded_tensors = loader.records;
        // `CpuBackend` only sizes internal scratch for `max_rows`; `for_each_mut` operates directly
        // on caller-provided output slices, so a small scratch footprint (`hidden`) avoids wasting
        // host RAM while spawning the persistent `num_threads` worker pool.
        let cpu = CpuBackend::host_ddr5_profile_with_threads(hidden.max(1), threads.get())?;

        Ok(Self {
            store: Glm5WeightStore {
                config,
                map,
                embed,
                output_norm,
                lm_head,
                layers,
                nextn,
                f32_island_bytes,
                loaded_tensors,
            },
            exec: Glm5CpuExec {
                cpu,
                threads,
                profile_enabled: false,
                profile: Glm5CpuProfile::default(),
            },
        })
    }

    #[must_use]
    pub const fn config(&self) -> &Glm5Config {
        &self.store.config
    }

    #[must_use]
    pub const fn num_threads(&self) -> usize {
        self.exec.threads.get()
    }

    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.store.map.shard_count()
    }

    /// Total bytes mapped read-only across all GGUF shard files (`MAP_PRIVATE, PROT_READ`).
    #[must_use]
    pub const fn mapped_weight_bytes(&self) -> u64 {
        self.store.map.mapped_bytes()
    }

    /// Total bytes materialized in heap `Box<[f32]>` allocations for F32 precision islands.
    #[must_use]
    pub const fn f32_island_bytes(&self) -> usize {
        self.store.f32_island_bytes
    }

    /// Complete inventory of every tensor bound into this model with its exact GGUF storage type
    /// and role.
    #[must_use]
    pub fn loaded_tensors(&self) -> &[LoadedGlm5Tensor] {
        &self.store.loaded_tensors
    }

    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.store.nextn.is_some()
    }

    pub fn set_profile_enabled(&mut self, enabled: bool) {
        self.exec.profile_enabled = enabled;
    }

    pub fn reset_profile(&mut self) {
        self.exec.profile = Glm5CpuProfile::default();
    }

    #[must_use]
    pub const fn profile(&self) -> Glm5CpuProfile {
        self.exec.profile
    }
}

impl Glm5WeightProvider for Glm5GgufModel {
    fn config(&self) -> &Glm5Config {
        &self.store.config
    }

    fn threads(&self) -> NonZeroUsize {
        self.exec.threads
    }

    fn embed_token(&self, token_id: u32, dst: &mut [f32]) -> Result<(), Glm5RunnerError> {
        self.store.embed_from(&self.store.embed, token_id, dst)
    }

    fn embed_mtp_token(&self, token_id: u32, dst: &mut [f32]) -> Result<(), Glm5RunnerError> {
        let emb = self
            .store
            .nextn
            .as_ref()
            .and_then(|n| n.embed.as_ref())
            .unwrap_or(&self.store.embed);
        self.store.embed_from(emb, token_id, dst)
    }

    fn trunk_layer_and_ops(
        &mut self,
        layer: usize,
    ) -> Result<(Glm5TrunkLayerWeights<'_>, &mut dyn Glm5MatrixOps), Glm5RunnerError> {
        let lw = self.store.trunk_layer(layer)?;
        Ok((lw, &mut self.exec))
    }

    fn nextn_layer_and_ops(
        &mut self,
    ) -> Result<(Glm5NextnWeights<'_>, &mut dyn Glm5MatrixOps), Glm5RunnerError> {
        let nw = self.store.nextn_layer()?;
        Ok((nw, &mut self.exec))
    }

    fn output_norm(&self) -> &[f32] {
        &self.store.output_norm
    }

    fn project_lm_head(
        &mut self,
        hidden: &[f32],
        xq_scratch: &mut [u8],
        logits_out: &mut [f32],
    ) -> Result<(), Glm5RunnerError> {
        let mat = self.store.lm_head.matrix(&self.store.map)?;
        self.exec
            .execute_dot_mat_vec(mat, hidden, xq_scratch, logits_out, true)?;
        Ok(())
    }

    fn project_mtp_lm_head(
        &mut self,
        hidden: &[f32],
        xq_scratch: &mut [u8],
        logits_out: &mut [f32],
    ) -> Result<(), Glm5RunnerError> {
        let head = self
            .store
            .nextn
            .as_ref()
            .and_then(|n| n.shared_head_head)
            .unwrap_or(self.store.lm_head);
        let mat = head.matrix(&self.store.map)?;
        self.exec
            .execute_dot_mat_vec(mat, hidden, xq_scratch, logits_out, true)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use fwe_core::attention::KvPrecision;
    use fwe_formats::gguf_writer::{GgufKv, GgufTensorData, write_gguf_file};
    use fwe_glm5_fixture::{GOLDEN_JSON, TINY_GGUF_FORK_FNV, fnv1a64, tiny_glm5_gguf};

    use super::*;

    struct GoldenPrompt {
        prompt: Vec<u32>,
        generated: Vec<u32>,
        logits_fnv: Vec<String>,
        chain: String,
    }

    fn parse_golden_prompts() -> Result<Vec<GoldenPrompt>, Box<dyn std::error::Error>> {
        let root: serde_json::Value = serde_json::from_str(GOLDEN_JSON)?;
        let arr = root
            .get("prompts")
            .and_then(serde_json::Value::as_array)
            .ok_or("missing prompts array in golden.json")?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let read_ids = |key: &str| -> Result<Vec<u32>, Box<dyn std::error::Error>> {
                item.get(key)
                    .and_then(serde_json::Value::as_array)
                    .ok_or_else(|| format!("missing `{key}` in golden.json"))?
                    .iter()
                    .map(|v| {
                        let raw = v.as_u64().ok_or("expected integer token id")?;
                        Ok(u32::try_from(raw)?)
                    })
                    .collect()
            };
            let logits_fnv = item
                .get("logits_fnv")
                .and_then(serde_json::Value::as_array)
                .ok_or("missing `logits_fnv` in golden.json")?
                .iter()
                .map(|v| {
                    Ok(v.as_str()
                        .ok_or("expected hex string in logits_fnv")?
                        .to_owned())
                })
                .collect::<Result<Vec<String>, Box<dyn std::error::Error>>>()?;
            let chain = item
                .get("chain")
                .and_then(serde_json::Value::as_str)
                .ok_or("missing `chain` in golden.json")?
                .to_owned();
            out.push(GoldenPrompt {
                prompt: read_ids("prompt")?,
                generated: read_ids("generated")?,
                logits_fnv,
                chain,
            });
        }
        Ok(out)
    }

    fn is_f32_island_name(name: &str) -> bool {
        if name == "output_norm.weight" {
            return true;
        }
        let Some(rest) = name.strip_prefix("blk.") else {
            return false;
        };
        let Some((_, suffix)) = rest.split_once('.') else {
            return false;
        };
        matches!(
            suffix,
            "attn_norm.weight"
                | "ffn_norm.weight"
                | "hc_attn_base.weight"
                | "hc_attn_scale.weight"
                | "hc_ffn_base.weight"
                | "hc_ffn_scale.weight"
                | "ssm_a"
                | "ssm_dt.bias"
                | "ssm_conv1d_q.weight"
                | "ssm_conv1d_k.weight"
                | "ssm_conv1d_v.weight"
                | "ssm_norm.weight"
                | "attn_q_a_norm.weight"
                | "attn_kv_a_norm.weight"
                | "indexer.k_norm.weight"
                | "indexer.k_norm.bias"
                | "indexer.proj.weight"
                | "indexer_compressor_ape.weight"
                | "ffn_gate_inp.weight"
                | "exp_probs_b.bias"
                | "nextn.enorm.weight"
                | "nextn.hnorm.weight"
                | "nextn.shared_head_norm.weight"
        )
    }

    #[test]
    fn tiny_gguf_tensor_types_equal_header_and_f32_islands_stay_f32()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("tiny_glm5.gguf");
        let bytes = tiny_glm5_gguf()?;
        assert_eq!(fnv1a64(&bytes), TINY_GGUF_FORK_FNV);
        std::fs::write(&path, &bytes)?;

        let header = ShardedGgufFile::open(&path)?;
        let header_types: HashMap<String, (GgmlType, u64)> = header
            .tensors()
            .iter()
            .map(|t| (t.name().to_owned(), (t.ggml_type(), t.byte_len())))
            .collect();

        let sharded = ShardedGgufFile::open(&path)?;
        let model = Glm5GgufModel::from_sharded_gguf(sharded, 2)?;
        assert_eq!(model.shard_count(), 1);
        assert_eq!(model.mapped_weight_bytes(), bytes.len() as u64);
        assert!(model.f32_island_bytes() > 0);

        assert!(model.has_mtp());
        let loaded_by_name: HashMap<&str, &LoadedGlm5Tensor> = model
            .loaded_tensors()
            .iter()
            .map(|t| (t.name(), t))
            .collect();
        assert_eq!(
            loaded_by_name.len(),
            model.loaded_tensors().len(),
            "duplicate tensor recorded in loaded_tensors"
        );
        assert_eq!(
            loaded_by_name.len(),
            header_types.len(),
            "every trunk and NextN tensor in tiny_glm5.gguf must be bound in loaded_tensors"
        );

        let mut seen_quant_types = HashSet::new();
        let mut f32_island_count = 0usize;
        for (name, &(hdr_type, hdr_bytes)) in &header_types {
            let rec = loaded_by_name
                .get(name.as_str())
                .ok_or_else(|| format!("tensor `{name}` missing from loaded_tensors"))?;
            assert_eq!(
                rec.ggml_type(),
                hdr_type,
                "loaded tensor `{name}` type {:?} != GGUF header type {:?}",
                rec.ggml_type(),
                hdr_type
            );
            assert_eq!(
                rec.byte_len() as u64,
                hdr_bytes,
                "loaded tensor `{name}` byte_len != GGUF header byte_len"
            );
            if is_f32_island_name(name) {
                assert_eq!(
                    rec.role(),
                    Glm5TensorRole::F32Island,
                    "`{name}` must be classified as F32Island"
                );
                assert_eq!(
                    rec.ggml_type(),
                    GgmlType::F32,
                    "F32 island `{name}` must remain F32"
                );
                f32_island_count += 1;
            } else {
                assert!(
                    matches!(
                        rec.role(),
                        Glm5TensorRole::QuantizedMatrix | Glm5TensorRole::QuantizedExperts
                    ),
                    "`{name}` must be classified as a quantized tensor"
                );
                seen_quant_types.insert(rec.ggml_type());
            }
        }
        assert!(f32_island_count > 400);
        // All 9 production quantized types (`Q8_0`, `Q2_K`..`Q6_K`, `IQ2_XS`, `IQ3_XXS`, `IQ4_XS`)
        // must be preserved verbatim from the tiny GGUF.
        for expected_q in [
            GgmlType::Q8_0,
            GgmlType::Q2K,
            GgmlType::Q3K,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::Iq2Xs,
            GgmlType::Iq3Xxs,
            GgmlType::Iq4Xs,
        ] {
            assert!(
                seen_quant_types.contains(&expected_q),
                "missing expected quantized GGUF type {expected_q:?}"
            );
        }
        Ok(())
    }

    /// Builds a compact 2-layer (`blk.0` KDA+Dense, `blk.1` DSA+MoE) multi-shard or mutated GGUF
    /// checkpoint to test strict F32-island enforcement, 4D conv acceptance, tied embeddings, and
    /// multi-shard mapping.
    #[allow(clippy::type_complexity)]
    fn make_compact_glm5_parts(
        conv_4d: bool,
        tie_embeddings: bool,
    ) -> Result<
        (
            Vec<(&'static str, GgufKv<'static>)>,
            Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
        ),
        Box<dyn std::error::Error>,
    > {
        let f32_bytes = |n: usize, val: f32| -> Vec<u8> {
            let mut b = Vec::with_capacity(n * 4);
            for _ in 0..n {
                b.extend_from_slice(&val.to_le_bytes());
            }
            b
        };
        let q8_bytes = |elems: usize| -> Vec<u8> { vec![0u8; (elems / 32) * 34] };

        let h = 64u64;
        let vocab = 64u64;
        let heads = 2u64;
        let kd = 32u64;
        let inner = heads * kd; // 64
        let q_rank = 64u64;
        let latent = 64u64;
        let mla_d = 32u64;
        let idx_h = 4u64;
        let idx_d = 32u64;
        let pool = 4u64;
        let dense_ff = 128u64;
        let exp_ff = 64u64;
        let exps = 4u64;

        let mut tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();
        tensors.push((
            "token_embd.weight".to_owned(),
            vec![h, vocab],
            GgmlType::Q8_0,
            q8_bytes((h * vocab) as usize),
        ));
        tensors.push((
            "output_norm.weight".to_owned(),
            vec![h],
            GgmlType::F32,
            f32_bytes(h as usize, 1.0),
        ));
        if !tie_embeddings {
            tensors.push((
                "output.weight".to_owned(),
                vec![h, vocab],
                GgmlType::Q8_0,
                q8_bytes((h * vocab) as usize),
            ));
        }

        for il in 0..2usize {
            let p = |s: &str| format!("blk.{il}.{s}");
            tensors.push((
                p("attn_norm.weight"),
                vec![h],
                GgmlType::F32,
                f32_bytes(h as usize, 1.0),
            ));
            tensors.push((
                p("ffn_norm.weight"),
                vec![h],
                GgmlType::F32,
                f32_bytes(h as usize, 1.0),
            ));
            for hc in ["hc_attn", "hc_ffn"] {
                tensors.push((
                    p(&format!("{hc}_fn.weight")),
                    vec![4 * h, 24],
                    GgmlType::Q8_0,
                    q8_bytes((4 * h * 24) as usize),
                ));
                tensors.push((
                    p(&format!("{hc}_base.weight")),
                    vec![24],
                    GgmlType::F32,
                    f32_bytes(24, 0.0),
                ));
                tensors.push((
                    p(&format!("{hc}_scale.weight")),
                    vec![3],
                    GgmlType::F32,
                    f32_bytes(3, 1.0),
                ));
            }
            if il == 0 {
                let conv_dims = if conv_4d {
                    vec![4, 1, inner, 1]
                } else {
                    vec![4, 1, inner]
                };
                for c in ["q", "k", "v"] {
                    tensors.push((
                        p(&format!("attn_{c}.weight")),
                        vec![h, inner],
                        GgmlType::Q8_0,
                        q8_bytes((h * inner) as usize),
                    ));
                    tensors.push((
                        p(&format!("ssm_conv1d_{c}.weight")),
                        conv_dims.clone(),
                        GgmlType::F32,
                        f32_bytes((4 * inner) as usize, 0.1),
                    ));
                }
                tensors.push((
                    p("ssm_f_a.weight"),
                    vec![h, kd],
                    GgmlType::Q8_0,
                    q8_bytes((h * kd) as usize),
                ));
                tensors.push((
                    p("ssm_f_b.weight"),
                    vec![kd, inner],
                    GgmlType::Q8_0,
                    q8_bytes((kd * inner) as usize),
                ));
                tensors.push((
                    p("ssm_beta.weight"),
                    vec![h, heads],
                    GgmlType::Q8_0,
                    q8_bytes((h * heads) as usize),
                ));
                tensors.push((
                    p("ssm_a"),
                    vec![heads],
                    GgmlType::F32,
                    f32_bytes(heads as usize, -1.0),
                ));
                tensors.push((
                    p("ssm_dt.bias"),
                    vec![inner],
                    GgmlType::F32,
                    f32_bytes(inner as usize, 0.0),
                ));
                tensors.push((
                    p("ssm_g_a.weight"),
                    vec![h, kd],
                    GgmlType::Q8_0,
                    q8_bytes((h * kd) as usize),
                ));
                tensors.push((
                    p("ssm_g_b.weight"),
                    vec![kd, inner],
                    GgmlType::Q8_0,
                    q8_bytes((kd * inner) as usize),
                ));
                tensors.push((
                    p("ssm_norm.weight"),
                    vec![kd],
                    GgmlType::F32,
                    f32_bytes(kd as usize, 1.0),
                ));
                tensors.push((
                    p("attn_output.weight"),
                    vec![inner, h],
                    GgmlType::Q8_0,
                    q8_bytes((inner * h) as usize),
                ));

                tensors.push((
                    p("ffn_gate.weight"),
                    vec![h, dense_ff],
                    GgmlType::Q8_0,
                    q8_bytes((h * dense_ff) as usize),
                ));
                tensors.push((
                    p("ffn_up.weight"),
                    vec![h, dense_ff],
                    GgmlType::Q8_0,
                    q8_bytes((h * dense_ff) as usize),
                ));
                tensors.push((
                    p("ffn_down.weight"),
                    vec![dense_ff, h],
                    GgmlType::Q8_0,
                    q8_bytes((dense_ff * h) as usize),
                ));
            } else {
                tensors.push((
                    p("attn_q_a.weight"),
                    vec![h, q_rank],
                    GgmlType::Q8_0,
                    q8_bytes((h * q_rank) as usize),
                ));
                tensors.push((
                    p("attn_q_a_norm.weight"),
                    vec![q_rank],
                    GgmlType::F32,
                    f32_bytes(q_rank as usize, 1.0),
                ));
                tensors.push((
                    p("attn_q_b.weight"),
                    vec![q_rank, heads * mla_d],
                    GgmlType::Q8_0,
                    q8_bytes((q_rank * heads * mla_d) as usize),
                ));
                tensors.push((
                    p("attn_kv_a_mqa.weight"),
                    vec![h, latent],
                    GgmlType::Q8_0,
                    q8_bytes((h * latent) as usize),
                ));
                tensors.push((
                    p("attn_kv_a_norm.weight"),
                    vec![latent],
                    GgmlType::F32,
                    f32_bytes(latent as usize, 1.0),
                ));
                tensors.push((
                    p("attn_k_b.weight"),
                    vec![mla_d, latent, heads],
                    GgmlType::Q8_0,
                    q8_bytes((mla_d * latent * heads) as usize),
                ));
                tensors.push((
                    p("attn_v_b.weight"),
                    vec![latent, mla_d, heads],
                    GgmlType::Q8_0,
                    q8_bytes((latent * mla_d * heads) as usize),
                ));
                tensors.push((
                    p("attn_output.weight"),
                    vec![heads * mla_d, h],
                    GgmlType::Q8_0,
                    q8_bytes((heads * mla_d * h) as usize),
                ));
                tensors.push((
                    p("indexer.k_norm.weight"),
                    vec![idx_d],
                    GgmlType::F32,
                    f32_bytes(idx_d as usize, 1.0),
                ));
                tensors.push((
                    p("indexer.k_norm.bias"),
                    vec![idx_d],
                    GgmlType::F32,
                    f32_bytes(idx_d as usize, 0.0),
                ));
                tensors.push((
                    p("indexer.proj.weight"),
                    vec![h, idx_h],
                    GgmlType::F32,
                    f32_bytes((h * idx_h) as usize, 0.05),
                ));
                tensors.push((
                    p("indexer.attn_k.weight"),
                    vec![h, idx_d],
                    GgmlType::Q8_0,
                    q8_bytes((h * idx_d) as usize),
                ));
                tensors.push((
                    p("indexer.attn_q_b.weight"),
                    vec![q_rank, idx_h * idx_d],
                    GgmlType::Q8_0,
                    q8_bytes((q_rank * idx_h * idx_d) as usize),
                ));
                tensors.push((
                    p("indexer_compressor_gate.weight"),
                    vec![h, idx_d],
                    GgmlType::Q8_0,
                    q8_bytes((h * idx_d) as usize),
                ));
                tensors.push((
                    p("indexer_compressor_ape.weight"),
                    vec![idx_d, pool],
                    GgmlType::F32,
                    f32_bytes((idx_d * pool) as usize, 0.0),
                ));

                tensors.push((
                    p("ffn_gate_inp.weight"),
                    vec![h, exps],
                    GgmlType::F32,
                    f32_bytes((h * exps) as usize, 0.05),
                ));
                tensors.push((
                    p("exp_probs_b.bias"),
                    vec![exps],
                    GgmlType::F32,
                    f32_bytes(exps as usize, 0.0),
                ));
                for exp_t in ["ffn_gate_exps.weight", "ffn_up_exps.weight"] {
                    tensors.push((
                        p(exp_t),
                        vec![h, exp_ff, exps],
                        GgmlType::Q8_0,
                        q8_bytes((h * exp_ff * exps) as usize),
                    ));
                }
                tensors.push((
                    p("ffn_down_exps.weight"),
                    vec![exp_ff, h, exps],
                    GgmlType::Q8_0,
                    q8_bytes((exp_ff * h * exps) as usize),
                ));
                for sh_t in ["ffn_gate_shexp.weight", "ffn_up_shexp.weight"] {
                    tensors.push((
                        p(sh_t),
                        vec![h, exp_ff],
                        GgmlType::Q8_0,
                        q8_bytes((h * exp_ff) as usize),
                    ));
                }
                tensors.push((
                    p("ffn_down_shexp.weight"),
                    vec![exp_ff, h],
                    GgmlType::Q8_0,
                    q8_bytes((exp_ff * h) as usize),
                ));
            }
        }

        let kvs = vec![
            (
                "general.architecture",
                GgufKv::Str("general.architecture", "glm5-next"),
            ),
            (
                "glm5-next.block_count",
                GgufKv::U32("glm5-next.block_count", 2),
            ),
            (
                "glm5-next.context_length",
                GgufKv::U32("glm5-next.context_length", 1024),
            ),
            (
                "glm5-next.embedding_length",
                GgufKv::U32("glm5-next.embedding_length", h as u32),
            ),
            (
                "glm5-next.feed_forward_length",
                GgufKv::U32("glm5-next.feed_forward_length", dense_ff as u32),
            ),
            (
                "glm5-next.attention.head_count",
                GgufKv::U32("glm5-next.attention.head_count", heads as u32),
            ),
            (
                "glm5-next.attention.layer_norm_rms_epsilon",
                GgufKv::F32("glm5-next.attention.layer_norm_rms_epsilon", 1e-5),
            ),
            (
                "glm5-next.expert_count",
                GgufKv::U32("glm5-next.expert_count", exps as u32),
            ),
            (
                "glm5-next.expert_used_count",
                GgufKv::U32("glm5-next.expert_used_count", 2),
            ),
            (
                "glm5-next.expert_group_count",
                GgufKv::U32("glm5-next.expert_group_count", 1),
            ),
            (
                "glm5-next.expert_group_used_count",
                GgufKv::U32("glm5-next.expert_group_used_count", 1),
            ),
            (
                "glm5-next.expert_gating_func",
                GgufKv::U32("glm5-next.expert_gating_func", 2),
            ),
            (
                "glm5-next.vocab_size",
                GgufKv::U32("glm5-next.vocab_size", vocab as u32),
            ),
            (
                "glm5-next.attention.head_count_kv",
                GgufKv::U32Array("glm5-next.attention.head_count_kv", &[0, 1]),
            ),
            (
                "glm5-next.attention.q_lora_rank",
                GgufKv::U32("glm5-next.attention.q_lora_rank", q_rank as u32),
            ),
            (
                "glm5-next.attention.kv_lora_rank",
                GgufKv::U32("glm5-next.attention.kv_lora_rank", latent as u32),
            ),
            (
                "glm5-next.rope.dimension_count",
                GgufKv::U32("glm5-next.rope.dimension_count", 0),
            ),
            (
                "glm5-next.attention.key_length_mla",
                GgufKv::U32("glm5-next.attention.key_length_mla", mla_d as u32),
            ),
            (
                "glm5-next.attention.value_length_mla",
                GgufKv::U32("glm5-next.attention.value_length_mla", mla_d as u32),
            ),
            (
                "glm5-next.attention.layer_norm_epsilon",
                GgufKv::F32("glm5-next.attention.layer_norm_epsilon", 1e-6),
            ),
            (
                "glm5-next.ssm.conv_kernel",
                GgufKv::U32("glm5-next.ssm.conv_kernel", 4),
            ),
            (
                "glm5-next.kda.head_dim",
                GgufKv::U32("glm5-next.kda.head_dim", kd as u32),
            ),
            (
                "glm5-next.kda.gate_lower_bound",
                GgufKv::F32("glm5-next.kda.gate_lower_bound", -5.0),
            ),
            (
                "glm5-next.attention.indexer.head_count",
                GgufKv::U32("glm5-next.attention.indexer.head_count", idx_h as u32),
            ),
            (
                "glm5-next.attention.indexer.key_length",
                GgufKv::U32("glm5-next.attention.indexer.key_length", idx_d as u32),
            ),
            (
                "glm5-next.attention.indexer.top_k",
                GgufKv::U32("glm5-next.attention.indexer.top_k", 16),
            ),
            (
                "glm5-next.attention.indexer.kpool",
                GgufKv::U32("glm5-next.attention.indexer.kpool", pool as u32),
            ),
            (
                "glm5-next.hyper_connection.count",
                GgufKv::U32("glm5-next.hyper_connection.count", 4),
            ),
            (
                "glm5-next.hyper_connection.sinkhorn_iterations",
                GgufKv::U32("glm5-next.hyper_connection.sinkhorn_iterations", 20),
            ),
            (
                "glm5-next.hyper_connection.epsilon",
                GgufKv::F32("glm5-next.hyper_connection.epsilon", 1e-6),
            ),
            (
                "glm5-next.expert_feed_forward_length",
                GgufKv::U32("glm5-next.expert_feed_forward_length", exp_ff as u32),
            ),
            (
                "glm5-next.expert_shared_count",
                GgufKv::U32("glm5-next.expert_shared_count", 1),
            ),
            (
                "glm5-next.leading_dense_block_count",
                GgufKv::U32("glm5-next.leading_dense_block_count", 1),
            ),
            (
                "glm5-next.expert_weights_scale",
                GgufKv::F32("glm5-next.expert_weights_scale", 2.5),
            ),
            (
                "glm5-next.expert_weights_norm",
                GgufKv::Bool("glm5-next.expert_weights_norm", true),
            ),
            (
                "glm5-next.swiglu_clamp_exp",
                GgufKv::F32Array("glm5-next.swiglu_clamp_exp", &[10.0, 10.0]),
            ),
            (
                "glm5-next.swiglu_clamp_shexp",
                GgufKv::F32Array("glm5-next.swiglu_clamp_shexp", &[10.0, 10.0]),
            ),
            (
                "glm5-next.nextn_predict_layers",
                GgufKv::U32("glm5-next.nextn_predict_layers", 0),
            ),
            (
                "tokenizer.ggml.eos_token_id",
                GgufKv::U32("tokenizer.ggml.eos_token_id", 1),
            ),
        ];

        Ok((kvs, tensors))
    }

    #[test]
    fn loader_enforces_f32_islands_finite_values_and_supports_multishard_4d_conv()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;

        // 1. Two-shard GGUF with 4D KDA conv `[4, 1, inner, 1]` and tied embeddings loads and runs.
        let (base_kvs, tensors) = make_compact_glm5_parts(true, true)?;
        let mid = tensors.len() / 2;
        let s1 = dir.path().join("compact-00001-of-00002.gguf");
        let s2 = dir.path().join("compact-00002-of-00002.gguf");
        {
            let mut kvs1: Vec<GgufKv<'_>> = base_kvs.iter().map(|(_, kv)| *kv).collect();
            kvs1.push(GgufKv::U32("split.no", 0));
            kvs1.push(GgufKv::U32("split.count", 2));
            kvs1.push(GgufKv::U32("split.tensors.count", tensors.len() as u32));
            let td1: Vec<GgufTensorData<'_>> = tensors[..mid]
                .iter()
                .map(|(n, d, ty, p)| GgufTensorData {
                    name: n,
                    dims: d,
                    ggml_type: *ty,
                    payload: p,
                })
                .collect();
            write_gguf_file(&s1, &kvs1, &td1)?;

            let kvs2 = [
                GgufKv::Str("general.architecture", "glm5-next"),
                GgufKv::U32("split.no", 1),
                GgufKv::U32("split.count", 2),
                GgufKv::U32("split.tensors.count", tensors.len() as u32),
            ];
            let td2: Vec<GgufTensorData<'_>> = tensors[mid..]
                .iter()
                .map(|(n, d, ty, p)| GgufTensorData {
                    name: n,
                    dims: d,
                    ggml_type: *ty,
                    payload: p,
                })
                .collect();
            write_gguf_file(&s2, &kvs2, &td2)?;
        }
        let mut two_shard_model = Glm5GgufModel::from_sharded_gguf(ShardedGgufFile::open(&s1)?, 2)?;
        assert_eq!(two_shard_model.shard_count(), 2);
        assert!(two_shard_model.config().tie_word_embeddings());
        let mut runner = fwe_runtime::glm5_model::Glm5Runner::new_boxed(
            two_shard_model.config().clone(),
            32,
            KvPrecision::F16,
        )?;
        let logits = fwe_runtime::runner::ModelRunner::forward_columns(
            &mut *runner,
            &mut two_shard_model,
            &[2, 5, 9],
        )?;
        assert_eq!(logits.len(), 64);

        // 2. Quantizing an F32 island (`blk.1.ffn_gate_inp.weight`) to `Q8_0` must be rejected
        // rather than silently dequantized.
        let (kvs_q, mut bad_island_tensors) = make_compact_glm5_parts(false, false)?;
        for (name, _dims, ty, payload) in &mut bad_island_tensors {
            if name == "blk.1.ffn_gate_inp.weight" {
                *ty = GgmlType::Q8_0;
                *payload = vec![0u8; (64 * 4 / 32) * 34];
            }
        }
        let bad_island_path = dir.path().join("bad_f32_island.gguf");
        {
            let kv_slice: Vec<GgufKv<'_>> = kvs_q.iter().map(|(_, kv)| *kv).collect();
            let td: Vec<GgufTensorData<'_>> = bad_island_tensors
                .iter()
                .map(|(n, d, ty, p)| GgufTensorData {
                    name: n,
                    dims: d,
                    ggml_type: *ty,
                    payload: p,
                })
                .collect();
            write_gguf_file(&bad_island_path, &kv_slice, &td)?;
        }
        let err = Glm5GgufModel::from_sharded_gguf(ShardedGgufFile::open(&bad_island_path)?, 1);
        assert!(matches!(
            err,
            Err(Glm5GgufError::UnexpectedTensorType {
                ref tensor,
                expected: GgmlType::F32,
                actual: GgmlType::Q8_0,
            }) if tensor == "blk.1.ffn_gate_inp.weight"
        ));

        // 3. Non-finite F32 value inside an F32 island is rejected at load time.
        let (kvs_nan, mut nan_tensors) = make_compact_glm5_parts(false, false)?;
        for (name, _dims, _ty, payload) in &mut nan_tensors {
            if name == "output_norm.weight" {
                payload[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
            }
        }
        let nan_path = dir.path().join("nan_f32_island.gguf");
        {
            let kv_slice: Vec<GgufKv<'_>> = kvs_nan.iter().map(|(_, kv)| *kv).collect();
            let td: Vec<GgufTensorData<'_>> = nan_tensors
                .iter()
                .map(|(n, d, ty, p)| GgufTensorData {
                    name: n,
                    dims: d,
                    ggml_type: *ty,
                    payload: p,
                })
                .collect();
            write_gguf_file(&nan_path, &kv_slice, &td)?;
        }
        assert!(matches!(
            Glm5GgufModel::from_sharded_gguf(ShardedGgufFile::open(&nan_path)?, 1),
            Err(Glm5GgufError::NonFiniteTensor(ref t)) if t == "output_norm.weight"
        ));

        // 4. Storing a quantized matrix slot (`output.weight`) as `F32` is rejected.
        let (kvs_mat, mut bad_mat_tensors) = make_compact_glm5_parts(false, false)?;
        for (name, _dims, ty, payload) in &mut bad_mat_tensors {
            if name == "output.weight" {
                *ty = GgmlType::F32;
                *payload = vec![0u8; 64 * 64 * 4];
            }
        }
        let bad_mat_path = dir.path().join("bad_f32_matrix.gguf");
        {
            let kv_slice: Vec<GgufKv<'_>> = kvs_mat.iter().map(|(_, kv)| *kv).collect();
            let td: Vec<GgufTensorData<'_>> = bad_mat_tensors
                .iter()
                .map(|(n, d, ty, p)| GgufTensorData {
                    name: n,
                    dims: d,
                    ggml_type: *ty,
                    payload: p,
                })
                .collect();
            write_gguf_file(&bad_mat_path, &kv_slice, &td)?;
        }
        assert!(matches!(
            Glm5GgufModel::from_sharded_gguf(ShardedGgufFile::open(&bad_mat_path)?, 1),
            Err(Glm5GgufError::UnsupportedQuantizedMatrix {
                ref tensor,
                ggml_type: GgmlType::F32,
            }) if tensor == "output.weight"
        ));

        Ok(())
    }

    #[test]
    fn fwe_generate_tiny_gguf_matches_golden_json_at_1_and_16_threads_and_ngram_speculation()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let gguf_path = dir.path().join("tiny_glm5.gguf");
        let gguf_bytes = tiny_glm5_gguf()?;
        assert_eq!(fnv1a64(&gguf_bytes), TINY_GGUF_FORK_FNV);
        std::fs::write(&gguf_path, &gguf_bytes)?;

        let golden = parse_golden_prompts()?;
        assert_eq!(golden.len(), 3);

        let path_str = gguf_path.display().to_string();

        // Unsupported `--kv`, `--gpu-vram-mib`, and `--call-trace` fail loudly on `glm5-next`.
        for bad_extra in [
            &["--kv", "q8_0"][..],
            &["--kv", "f32"][..],
            &["--gpu-vram-mib", "64"][..],
            &["--call-trace", "unused.csv"][..],
        ] {
            let mut bad_args = vec![
                path_str.clone(),
                "--prompt-ids".to_owned(),
                "7 104 201 298 395".to_owned(),
                "--max-tokens".to_owned(),
                "2".to_owned(),
                "--threads".to_owned(),
                "1".to_owned(),
            ];
            bad_args.extend(bad_extra.iter().map(|s| (*s).to_owned()));
            assert!(
                crate::run_generate(&bad_args).is_err(),
                "expected failure for args {bad_extra:?}"
            );
        }

        // End-to-end gate: all 3 prompts, 64 greedy tokens, 65 per-step logit FNV digests, and
        // running digest chain equal `golden.json` at both 1 and 16 threads (with default `--kv`
        // resolving automatically to `F16`).
        for (p_idx, gp) in golden.iter().enumerate() {
            let prompt_ids_str = gp
                .prompt
                .iter()
                .map(u32::to_string)
                .collect::<Vec<String>>()
                .join(" ");

            let run_threads = |threads: &str| {
                crate::run_generate(&[
                    path_str.clone(),
                    "--prompt-ids".to_owned(),
                    prompt_ids_str.clone(),
                    "--max-tokens".to_owned(),
                    "64".to_owned(),
                    "--threads".to_owned(),
                    threads.to_owned(),
                    "--max-seq-len".to_owned(),
                    "256".to_owned(),
                    "--ignore-eos".to_owned(),
                    "--logits-fnv".to_owned(),
                    "--stage-digests".to_owned(),
                ])
            };

            let rep_1t = run_threads("1")?;
            let rep_16t = run_threads("16")?;

            assert_eq!(
                rep_1t.generated_ids, gp.generated,
                "prompt {p_idx}: 1-thread generated token IDs mismatch golden.json"
            );
            assert_eq!(
                rep_16t.generated_ids, gp.generated,
                "prompt {p_idx}: 16-thread generated token IDs mismatch golden.json"
            );
            assert_eq!(rep_1t.logits_fnv.len(), 65);
            let fnv_hex: Vec<String> = rep_1t
                .logits_fnv
                .iter()
                .map(|h| format!("{h:016x}"))
                .collect();
            assert_eq!(
                fnv_hex, gp.logits_fnv,
                "prompt {p_idx}: per-step logits_fnv mismatch golden.json"
            );
            let chain_hex = format!(
                "{:016x}",
                rep_1t.logits_fnv_chain.ok_or("missing logits_fnv_chain")?
            );
            assert_eq!(
                chain_hex, gp.chain,
                "prompt {p_idx}: logits_fnv chain mismatch golden.json"
            );
            assert_eq!(
                (
                    rep_1t.argmax_ties,
                    rep_1t.router_ties,
                    rep_1t.indexer_cut_ties
                ),
                (0, 0, 0),
                "prompt {p_idx}: unexpected ties on tiny GGUF"
            );
            assert_eq!(
                rep_1t, rep_16t,
                "prompt {p_idx}: 1-thread vs 16-thread report (including stage digests) mismatch"
            );
            assert!(
                rep_1t
                    .stage_digest_lines
                    .iter()
                    .any(|l| l.contains("arch=glm5-next pass=prefill.0 stage=embed"))
            );
            assert!(
                rep_1t
                    .stage_digest_lines
                    .last()
                    .is_some_and(|l| l.contains("arch=glm5-next pass=chain stage=logits"))
            );
        }

        // Lossless n-gram speculative verify + rollback on Prompt 2 (131 tokens) matches
        // `golden.json`'s 64 token IDs, 65 per-step logit digests, and chain `bdbee3156f2b893b`.
        let gp2 = &golden[2];
        let gp2_ids = gp2
            .prompt
            .iter()
            .map(u32::to_string)
            .collect::<Vec<String>>()
            .join(",");
        let rep_spec = crate::run_generate(&[
            path_str.clone(),
            "--prompt-ids".to_owned(),
            gp2_ids,
            "--max-tokens".to_owned(),
            "64".to_owned(),
            "--threads".to_owned(),
            "4".to_owned(),
            "--max-seq-len".to_owned(),
            "256".to_owned(),
            "--spec-ngram".to_owned(),
            "1".to_owned(),
            "--spec-draft-max".to_owned(),
            "3".to_owned(),
            "--ignore-eos".to_owned(),
            "--logits-fnv".to_owned(),
        ])?;
        assert_eq!(rep_spec.generated_ids, gp2.generated);
        let spec_fnv_hex: Vec<String> = rep_spec
            .logits_fnv
            .iter()
            .map(|h| format!("{h:016x}"))
            .collect();
        assert_eq!(spec_fnv_hex, gp2.logits_fnv);
        assert_eq!(
            format!(
                "{:016x}",
                rep_spec.logits_fnv_chain.ok_or("missing spec chain")?
            ),
            gp2.chain
        );

        // Lossless NextN `--use-mtp` speculation:
        // - Full 64-token `golden.json` chain match on Prompt 0 (`--use-mtp --spec-draft-max 1`,
        //   exercising `pos = 0` `(prompt[0], h = 0)` auto-seeding + 64 steps).
        // - 16-token prefix + per-step `logits_fnv` match across all 3 prompts (`5`, `37`, and
        //   `131` tokens) for both `--use-mtp --spec-draft-max 3` (chained `h_nextn` + pool-crossing
        //   `rollback_mtp_to`) and hybrid `--use-mtp --spec-ngram 1 --spec-draft-max 3`.
        for (p_idx, gp) in golden.iter().enumerate() {
            let prompt_csv = gp
                .prompt
                .iter()
                .map(u32::to_string)
                .collect::<Vec<String>>()
                .join(",");
            let cases: &[(&[&str], usize)] = if p_idx == 0 {
                &[
                    (&["--use-mtp", "--spec-draft-max", "1"], 64),
                    (&["--use-mtp", "--spec-draft-max", "3"], 16),
                    (
                        &["--use-mtp", "--spec-ngram", "1", "--spec-draft-max", "3"],
                        16,
                    ),
                ]
            } else {
                &[
                    (&["--use-mtp", "--spec-draft-max", "3"], 16),
                    (
                        &["--use-mtp", "--spec-ngram", "1", "--spec-draft-max", "3"],
                        16,
                    ),
                ]
            };
            for &(extra, n_toks) in cases {
                let mut args = vec![
                    path_str.clone(),
                    "--prompt-ids".to_owned(),
                    prompt_csv.clone(),
                    "--max-tokens".to_owned(),
                    n_toks.to_string(),
                    "--threads".to_owned(),
                    "4".to_owned(),
                    "--max-seq-len".to_owned(),
                    "256".to_owned(),
                    "--ignore-eos".to_owned(),
                    "--logits-fnv".to_owned(),
                ];
                args.extend(extra.iter().map(|s| (*s).to_owned()));
                let (rep_mtp, mtp_fnv_opt) = crate::run_generate_with_mtp_fnv(&args)?;
                assert_eq!(
                    rep_mtp.generated_ids,
                    &gp.generated[..n_toks],
                    "prompt {p_idx} ({extra:?}): generated IDs mismatch golden.json"
                );
                let mtp_fnv_hex: Vec<String> = rep_mtp
                    .logits_fnv
                    .iter()
                    .map(|h| format!("{h:016x}"))
                    .collect();
                assert_eq!(
                    mtp_fnv_hex,
                    &gp.logits_fnv[..=n_toks],
                    "prompt {p_idx} ({extra:?}): per-step logits_fnv mismatch golden.json"
                );
                if n_toks == 64 {
                    assert_eq!(
                        format!(
                            "{:016x}",
                            rep_mtp.logits_fnv_chain.ok_or("missing mtp chain")?
                        ),
                        gp.chain,
                        "prompt {p_idx} ({extra:?}): logits_fnv chain mismatch golden.json"
                    );
                }
                assert_eq!(
                    (
                        rep_mtp.argmax_ties,
                        rep_mtp.router_ties,
                        rep_mtp.indexer_cut_ties
                    ),
                    (0, 0, 0),
                    "prompt {p_idx} ({extra:?}): trunk tie counters polluted by NextN MTP"
                );
                let mtp_rep = mtp_fnv_opt.ok_or("missing MtpFnvReport under --use-mtp")?;
                assert_eq!(
                    (
                        mtp_rep.argmax_ties,
                        mtp_rep.router_ties,
                        mtp_rep.indexer_cut_ties
                    ),
                    (0, 0, 0),
                    "prompt {p_idx} ({extra:?}): unexpected NextN draft ties"
                );
                if extra == ["--use-mtp", "--spec-draft-max", "3"] {
                    match p_idx {
                        0 => {
                            assert_eq!(mtp_rep.first_cluster_drafted, [44, 149, 428]);
                            assert_eq!(
                                format!("{:016x}", mtp_rep.first_cluster_chain),
                                "9decf5f6353051cb"
                            );
                        }
                        1 => {
                            assert_eq!(mtp_rep.first_cluster_drafted, [161, 340, 157]);
                            assert_eq!(
                                format!("{:016x}", mtp_rep.first_cluster_chain),
                                "d4b8d5af26a06bd7"
                            );
                        }
                        _ => {}
                    }
                }
            }
        }

        // Early-EOS `--logits-fnv` without `--ignore-eos`: Prompt 2 hits `EOS_TOKEN = 480` at
        // `generated[15]`, so both plain and `--spec-ngram 1` decode stop at 16 emitted tokens
        // with 16 recorded logit digests (`steps 0..=15`) and identical tie counters.
        let gp2_ids_early = gp2
            .prompt
            .iter()
            .map(u32::to_string)
            .collect::<Vec<String>>()
            .join(",");
        let rep_early_plain = crate::run_generate(&[
            path_str.clone(),
            "--prompt-ids".to_owned(),
            gp2_ids_early.clone(),
            "--max-tokens".to_owned(),
            "64".to_owned(),
            "--threads".to_owned(),
            "2".to_owned(),
            "--max-seq-len".to_owned(),
            "256".to_owned(),
            "--logits-fnv".to_owned(),
        ])?;
        let rep_early_spec = crate::run_generate(&[
            path_str.clone(),
            "--prompt-ids".to_owned(),
            gp2_ids_early.clone(),
            "--max-tokens".to_owned(),
            "64".to_owned(),
            "--threads".to_owned(),
            "2".to_owned(),
            "--max-seq-len".to_owned(),
            "256".to_owned(),
            "--spec-ngram".to_owned(),
            "1".to_owned(),
            "--spec-draft-max".to_owned(),
            "3".to_owned(),
            "--logits-fnv".to_owned(),
        ])?;
        let rep_early_mtp = crate::run_generate(&[
            path_str.clone(),
            "--prompt-ids".to_owned(),
            gp2_ids_early,
            "--max-tokens".to_owned(),
            "64".to_owned(),
            "--threads".to_owned(),
            "2".to_owned(),
            "--max-seq-len".to_owned(),
            "256".to_owned(),
            "--use-mtp".to_owned(),
            "--spec-draft-max".to_owned(),
            "2".to_owned(),
            "--logits-fnv".to_owned(),
        ])?;
        assert_eq!(rep_early_plain.generated_ids.len(), 16);
        assert_eq!(rep_early_plain.generated_ids, &gp2.generated[..16]);
        assert_eq!(rep_early_plain.generated_ids[15], 480);
        assert_eq!(rep_early_plain.logits_fnv.len(), 16);
        let early_fnv_hex: Vec<String> = rep_early_plain
            .logits_fnv
            .iter()
            .map(|h| format!("{h:016x}"))
            .collect();
        assert_eq!(early_fnv_hex, &gp2.logits_fnv[..16]);
        assert_eq!(rep_early_spec, rep_early_plain);
        assert_eq!(rep_early_mtp, rep_early_plain);

        // `--prompt-ids` CLI validation rejects missing prompt flags, `--prompt` + `--prompt-ids`
        // together, empty ID lists, non-integers, out-of-vocabulary token IDs (`>= 512`), and
        // unsupported `--kv` precision before model tensor loading.
        for bad_args in [
            vec![path_str.clone()],
            vec![
                path_str.clone(),
                "--prompt".to_owned(),
                "hi".to_owned(),
                "--prompt-ids".to_owned(),
                "1,2".to_owned(),
            ],
            vec![
                path_str.clone(),
                "--prompt-ids".to_owned(),
                " , ".to_owned(),
            ],
            vec![
                path_str.clone(),
                "--prompt-ids".to_owned(),
                "1,abc".to_owned(),
            ],
            vec![
                path_str.clone(),
                "--prompt-ids".to_owned(),
                "1,512".to_owned(),
            ],
            vec![
                path_str.clone(),
                "--prompt-ids".to_owned(),
                "1,2".to_owned(),
                "--kv".to_owned(),
                "q8_0".to_owned(),
            ],
        ] {
            assert!(
                crate::run_generate(&bad_args).is_err(),
                "expected CLI rejection for {bad_args:?}"
            );
        }

        // Text `--prompt` + `--profile` + `inspect-gguf` also execute cleanly end to end.
        crate::cmd_inspect_gguf(std::slice::from_ref(&path_str))?;
        let text_rep = crate::run_generate(&[
            path_str,
            "--prompt".to_owned(),
            "Hello, GLM-5.3!".to_owned(),
            "--max-tokens".to_owned(),
            "4".to_owned(),
            "--threads".to_owned(),
            "2".to_owned(),
            "--max-seq-len".to_owned(),
            "64".to_owned(),
            "--ignore-eos".to_owned(),
            "--logits-fnv".to_owned(),
            "--profile".to_owned(),
        ])?;
        assert_eq!(text_rep.generated_ids.len(), 4);
        assert_eq!(text_rep.logits_fnv.len(), 5);
        Ok(())
    }

    #[test]
    fn run_generate_logits_fnv_tracks_nonzero_ties_and_mid_batch_eos_rollback()
    -> Result<(), Box<dyn std::error::Error>> {
        use fwe_core::quant::{Q8_0_BLOCK_BYTES, QK8_0, quantize_q8_0_block};

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("compact_ties.gguf");

        let (tok_strings, tok_types) = crate::qwen4_model::tests::gpt2_byte_vocab_plus_specials()?;
        let vocab = tok_strings.len(); // 259 (`256 == "<|endoftext|>" == EOS`)
        let eos_id = 256u32;

        // Start from the 2-layer compact GGUF (`blk.0` KDA+Dense, `blk.1` DSA+MoE with `top_k = 16`,
        // `pool = 4`, identical router rows, and zeroed indexer projections so every token ties the
        // MoE router and every step at `seq_len >= 20` ties the indexer pool cut).
        let (base_kvs, mut tensors) = make_compact_glm5_parts(false, false)?;
        let mut pos_block = [0u8; Q8_0_BLOCK_BYTES];
        quantize_q8_0_block(&[1.0_f32; QK8_0], &mut pos_block)?;
        let row_bytes = 2 * Q8_0_BLOCK_BYTES; // hidden = 64 = 2 Q8_0 blocks

        for (name, dims, _, payload) in &mut tensors {
            if name == "token_embd.weight" {
                *dims = vec![64, vocab as u64];
                *payload = vec![0u8; vocab * row_bytes];
                // Token 4 -> `+1` on dims `0..32`; tokens 2 and 256 (EOS) -> `+1` on dims `32..64`.
                payload[4 * row_bytes..4 * row_bytes + Q8_0_BLOCK_BYTES]
                    .copy_from_slice(&pos_block);
                for tok in [2usize, eos_id as usize] {
                    payload[tok * row_bytes + Q8_0_BLOCK_BYTES..(tok + 1) * row_bytes]
                        .copy_from_slice(&pos_block);
                }
            } else if name == "output.weight" {
                *dims = vec![64, vocab as u64];
                *payload = vec![0u8; vocab * row_bytes];
                // Input token 4 makes output rows 2 and 5 tie for max -> chooses `2` (`argmax_tie`).
                for row in [2usize, 5usize] {
                    payload[row * row_bytes..row * row_bytes + Q8_0_BLOCK_BYTES]
                        .copy_from_slice(&pos_block);
                }
                // Input tokens 2 or 256 make output rows 256 (EOS) and 257 tie for max -> chooses
                // `256` (`argmax_tie`).
                for row in [eos_id as usize, (eos_id as usize) + 1] {
                    payload[row * row_bytes + Q8_0_BLOCK_BYTES..(row + 1) * row_bytes]
                        .copy_from_slice(&pos_block);
                }
            }
        }

        let tok_refs: Vec<&str> = tok_strings.iter().map(String::as_str).collect();
        let empty_merges: [&str; 0] = [];

        let mut kvs: Vec<GgufKv<'_>> = base_kvs
            .iter()
            .map(|(k, kv)| match *k {
                "glm5-next.vocab_size" => GgufKv::U32("glm5-next.vocab_size", vocab as u32),
                "tokenizer.ggml.eos_token_id" => GgufKv::U32("tokenizer.ggml.eos_token_id", eos_id),
                _ => *kv,
            })
            .collect();
        kvs.extend_from_slice(&[
            GgufKv::Str("tokenizer.ggml.model", "gpt2"),
            GgufKv::Str("tokenizer.ggml.pre", "glm4"),
            GgufKv::StrArray("tokenizer.ggml.tokens", &tok_refs),
            GgufKv::I32Array("tokenizer.ggml.token_type", &tok_types),
            GgufKv::StrArray("tokenizer.ggml.merges", &empty_merges),
        ]);
        let td: Vec<GgufTensorData<'_>> = tensors
            .iter()
            .map(|(n, d, ty, p)| GgufTensorData {
                name: n,
                dims: d,
                ggml_type: *ty,
                payload: p,
            })
            .collect();
        write_gguf_file(&path, &kvs, &td)?;
        let path_str = path.to_str().ok_or("non-UTF-8 tempdir path")?.to_owned();

        // 1. Mid-batch speculative EOS stop (`stop_draft_idx = Some(0)`):
        //    20-token prompt ending in `[2, 256, 256, 4]` produces `next_token = 2` at prefill
        //    (`seq_len = 20`), then `--spec-ngram 1 --spec-draft-max 2` drafts `[256, 256]` (`m = 2`,
        //    `accepted = 2`). `drafts[0] == 256 == EOS` stops mid-batch, dropping `argmax_ties` from
        //    unemitted columns `1..=2` and rolling back `(router_ties, indexer_cut_ties)` from
        //    `(23, 4)` to `(21, 2)` to match plain non-speculative decode.
        let eos_prompt = "6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,2,256,256,4".to_owned();
        let rep_eos_plain = crate::run_generate(&[
            path_str.clone(),
            "--prompt-ids".to_owned(),
            eos_prompt.clone(),
            "--max-tokens".to_owned(),
            "16".to_owned(),
            "--threads".to_owned(),
            "2".to_owned(),
            "--max-seq-len".to_owned(),
            "64".to_owned(),
            "--logits-fnv".to_owned(),
        ])?;
        let rep_eos_spec = crate::run_generate(&[
            path_str.clone(),
            "--prompt-ids".to_owned(),
            eos_prompt.clone(),
            "--max-tokens".to_owned(),
            "16".to_owned(),
            "--threads".to_owned(),
            "2".to_owned(),
            "--max-seq-len".to_owned(),
            "64".to_owned(),
            "--spec-ngram".to_owned(),
            "1".to_owned(),
            "--spec-draft-max".to_owned(),
            "2".to_owned(),
            "--logits-fnv".to_owned(),
        ])?;
        assert_eq!(rep_eos_plain.generated_ids, vec![2, eos_id]);
        assert_eq!(rep_eos_plain.logits_fnv.len(), 2);
        assert_eq!(
            (
                rep_eos_plain.argmax_ties,
                rep_eos_plain.router_ties,
                rep_eos_plain.indexer_cut_ties,
            ),
            (2, 21, 2)
        );
        assert_eq!(rep_eos_spec, rep_eos_plain);

        // 2. Rejected-draft rollback + fixed `--max-tokens` (`--ignore-eos`):
        //    20-token prompt ending in `[2, 9, 8, 4]` causes n-gram speculation after `2` to draft
        //    `[9, 8]` (both rejected), then accept `[256]` on subsequent steps. Final `step == 4`
        //    (`logits_fnv.len() == 5`) suppresses `argmax_ties` (`check_tie = false` -> `4`, not `5`),
        //    and speculative report matches plain non-speculative decode identically.
        let max_prompt = "6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,2,9,8,4".to_owned();
        let rep_max_plain = crate::run_generate(&[
            path_str.clone(),
            "--prompt-ids".to_owned(),
            max_prompt.clone(),
            "--max-tokens".to_owned(),
            "4".to_owned(),
            "--threads".to_owned(),
            "2".to_owned(),
            "--max-seq-len".to_owned(),
            "64".to_owned(),
            "--ignore-eos".to_owned(),
            "--logits-fnv".to_owned(),
            "--profile".to_owned(),
        ])?;
        let rep_max_spec = crate::run_generate(&[
            path_str.clone(),
            "--prompt-ids".to_owned(),
            max_prompt,
            "--max-tokens".to_owned(),
            "4".to_owned(),
            "--threads".to_owned(),
            "2".to_owned(),
            "--max-seq-len".to_owned(),
            "64".to_owned(),
            "--spec-ngram".to_owned(),
            "1".to_owned(),
            "--spec-draft-max".to_owned(),
            "2".to_owned(),
            "--ignore-eos".to_owned(),
            "--logits-fnv".to_owned(),
            "--profile".to_owned(),
        ])?;
        assert_eq!(rep_max_plain.generated_ids, vec![2, eos_id, eos_id, eos_id]);
        assert_eq!(rep_max_plain.logits_fnv.len(), 5);
        assert_eq!(
            (
                rep_max_plain.argmax_ties,
                rep_max_plain.router_ties,
                rep_max_plain.indexer_cut_ties,
            ),
            (4, 24, 5)
        );
        assert_eq!(rep_max_spec, rep_max_plain);

        // 3. Without `--logits-fnv`, tie fields stay `(0, 0, 0)` across plain and speculative runs.
        let rep_no_fnv = crate::run_generate(&[
            path_str.clone(),
            "--prompt-ids".to_owned(),
            eos_prompt.clone(),
            "--max-tokens".to_owned(),
            "16".to_owned(),
            "--threads".to_owned(),
            "2".to_owned(),
            "--max-seq-len".to_owned(),
            "64".to_owned(),
            "--spec-ngram".to_owned(),
            "1".to_owned(),
            "--spec-draft-max".to_owned(),
            "2".to_owned(),
        ])?;
        assert_eq!(rep_no_fnv.generated_ids, vec![2, eos_id]);
        assert_eq!(
            (
                rep_no_fnv.argmax_ties,
                rep_no_fnv.router_ties,
                rep_no_fnv.indexer_cut_ties,
            ),
            (0, 0, 0)
        );

        // 4. Trunk-only checkpoint (`nextn_predict_layers == 0`) rejects `--use-mtp` cleanly.
        let err = crate::run_generate(&[
            path_str,
            "--prompt-ids".to_owned(),
            eos_prompt,
            "--max-tokens".to_owned(),
            "4".to_owned(),
            "--threads".to_owned(),
            "1".to_owned(),
            "--use-mtp".to_owned(),
        ]);
        assert!(
            err.is_err(),
            "expected `--use-mtp` rejection on nextn=0 GGUF"
        );
        Ok(())
    }

    #[test]
    fn glm5_nextn_optional_embed_and_head_tensors_override_defaults_and_fallback_when_omitted()
    -> Result<(), Box<dyn std::error::Error>> {
        use fwe_core::quant::{Q8_0_BLOCK_BYTES, QK8_0, quantize_q8_0_block};

        let dir = tempfile::tempdir()?;
        let (base_kvs, base_tensors) = make_compact_glm5_parts(false, false)?;
        let h = 64usize;
        let vocab = 64usize;
        let f32_bytes = |n: usize, val: f32| -> Vec<u8> {
            let mut b = Vec::with_capacity(n * 4);
            for _ in 0..n {
                b.extend_from_slice(&val.to_le_bytes());
            }
            b
        };
        let q8_uniform = |rows: usize, cols: usize, val: f32| -> Result<Vec<u8>, QuantError> {
            let mut blk = [0u8; Q8_0_BLOCK_BYTES];
            quantize_q8_0_block(&[val; QK8_0], &mut blk)?;
            let blocks = rows * (cols / QK8_0);
            let mut out = Vec::with_capacity(blocks * Q8_0_BLOCK_BYTES);
            for _ in 0..blocks {
                out.extend_from_slice(&blk);
            }
            Ok(out)
        };

        type RawTensorRecord = (String, Vec<u64>, GgmlType, Vec<u8>);
        let build_nextn_tensors = |with_optionals: bool,
                                   with_eh_proj: bool|
         -> Result<Vec<RawTensorRecord>, QuantError> {
            let mut tensors = base_tensors.clone();
            // Clone `blk.1.*` (DSA + MoE, minus mHC tensors) into `blk.2.*`.
            for (name, dims, ty, payload) in &base_tensors {
                if let Some(suffix) = name.strip_prefix("blk.1.")
                    && !suffix.starts_with("hc_")
                {
                    tensors.push((
                        format!("blk.2.{suffix}"),
                        dims.clone(),
                        *ty,
                        payload.clone(),
                    ));
                }
            }
            tensors.push((
                "blk.2.nextn.enorm.weight".to_owned(),
                vec![h as u64],
                GgmlType::F32,
                f32_bytes(h, 1.0),
            ));
            tensors.push((
                "blk.2.nextn.hnorm.weight".to_owned(),
                vec![h as u64],
                GgmlType::F32,
                f32_bytes(h, 1.0),
            ));
            if with_eh_proj {
                tensors.push((
                    "blk.2.nextn.eh_proj.weight".to_owned(),
                    vec![(2 * h) as u64, h as u64],
                    GgmlType::Q8_0,
                    q8_uniform(h, 2 * h, 0.0)?,
                ));
            }
            if with_optionals {
                tensors.push((
                    "blk.2.nextn.embed_tokens.weight".to_owned(),
                    vec![h as u64, vocab as u64],
                    GgmlType::Q8_0,
                    q8_uniform(vocab, h, 0.5)?,
                ));
                tensors.push((
                    "blk.2.nextn.shared_head_norm.weight".to_owned(),
                    vec![h as u64],
                    GgmlType::F32,
                    f32_bytes(h, 2.25),
                ));
                tensors.push((
                    "blk.2.nextn.shared_head_head.weight".to_owned(),
                    vec![h as u64, vocab as u64],
                    GgmlType::Q8_0,
                    q8_uniform(vocab, h, 0.25)?,
                ));
            }
            Ok(tensors)
        };

        let clamp3 = [10.0_f32, 10.0, 10.0];
        let kv_heads3 = [0_u32, 1, 1];
        let kvs: Vec<GgufKv<'_>> = base_kvs
            .iter()
            .map(|(k, kv)| match *k {
                "glm5-next.block_count" => GgufKv::U32("glm5-next.block_count", 3),
                "glm5-next.nextn_predict_layers" => {
                    GgufKv::U32("glm5-next.nextn_predict_layers", 1)
                }
                "glm5-next.attention.head_count_kv" => {
                    GgufKv::U32Array("glm5-next.attention.head_count_kv", &kv_heads3)
                }
                "glm5-next.swiglu_clamp_exp" => {
                    GgufKv::F32Array("glm5-next.swiglu_clamp_exp", &clamp3)
                }
                "glm5-next.swiglu_clamp_shexp" => {
                    GgufKv::F32Array("glm5-next.swiglu_clamp_shexp", &clamp3)
                }
                _ => *kv,
            })
            .collect();

        // 1. Missing required `blk.2.nextn.eh_proj.weight` fails at load time.
        let missing_path = dir.path().join("missing_eh.gguf");
        let missing_tensors = build_nextn_tensors(false, false)?;
        {
            let td: Vec<GgufTensorData<'_>> = missing_tensors
                .iter()
                .map(|(n, d, ty, p)| GgufTensorData {
                    name: n,
                    dims: d,
                    ggml_type: *ty,
                    payload: p,
                })
                .collect();
            write_gguf_file(&missing_path, &kvs, &td)?;
        }
        assert!(matches!(
            Glm5GgufModel::from_sharded_gguf(ShardedGgufFile::open(&missing_path)?, 1),
            Err(Glm5GgufError::MissingTensor(ref name)) if name == "blk.2.nextn.eh_proj.weight"
        ));

        // 2. Omitted optional tensors fall back cleanly to `token_embd`, `output_norm`, and `output`.
        let fallback_path = dir.path().join("nextn_fallback.gguf");
        let fallback_tensors = build_nextn_tensors(false, true)?;
        {
            let td: Vec<GgufTensorData<'_>> = fallback_tensors
                .iter()
                .map(|(n, d, ty, p)| GgufTensorData {
                    name: n,
                    dims: d,
                    ggml_type: *ty,
                    payload: p,
                })
                .collect();
            write_gguf_file(&fallback_path, &kvs, &td)?;
        }
        let mut fb_model =
            Glm5GgufModel::from_sharded_gguf(ShardedGgufFile::open(&fallback_path)?, 1)?;
        assert!(fb_model.has_mtp());
        let mut emb_trunk = vec![0.0_f32; h];
        let mut emb_mtp = vec![0.0_f32; h];
        fb_model.embed_token(3, &mut emb_trunk)?;
        fb_model.embed_mtp_token(3, &mut emb_mtp)?;
        assert_eq!(emb_mtp, emb_trunk);
        {
            let out_norm = fb_model.output_norm().to_vec();
            let (nw, _) = fb_model.nextn_layer_and_ops()?;
            assert_eq!(nw.shared_head_norm, out_norm.as_slice());
        }

        // 3. Present optional tensors override `token_embd`, `output_norm`, and `output`.
        let override_path = dir.path().join("nextn_override.gguf");
        let override_tensors = build_nextn_tensors(true, true)?;
        {
            let td: Vec<GgufTensorData<'_>> = override_tensors
                .iter()
                .map(|(n, d, ty, p)| GgufTensorData {
                    name: n,
                    dims: d,
                    ggml_type: *ty,
                    payload: p,
                })
                .collect();
            write_gguf_file(&override_path, &kvs, &td)?;
        }
        let mut ov_model =
            Glm5GgufModel::from_sharded_gguf(ShardedGgufFile::open(&override_path)?, 1)?;
        assert!(ov_model.has_mtp());
        ov_model.embed_token(3, &mut emb_trunk)?;
        ov_model.embed_mtp_token(3, &mut emb_mtp)?;
        assert_ne!(emb_mtp, emb_trunk);
        assert!(emb_mtp.iter().all(|&v| (v - 0.5).abs() < 0.01));
        {
            let (nw, _) = ov_model.nextn_layer_and_ops()?;
            assert_eq!(nw.shared_head_norm, vec![2.25_f32; h].as_slice());
        }
        let mut xq = vec![0_u8; 512];
        let probe_h = vec![1.0_f32; h];
        let mut logits_trunk = vec![0.0_f32; vocab];
        let mut logits_mtp = vec![0.0_f32; vocab];
        ov_model.project_lm_head(&probe_h, &mut xq, &mut logits_trunk)?;
        ov_model.project_mtp_lm_head(&probe_h, &mut xq, &mut logits_mtp)?;
        assert_ne!(logits_mtp, logits_trunk);
        assert!(logits_mtp.iter().all(|&v| v > 15.0));
        Ok(())
    }
}
