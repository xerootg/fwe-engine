#![forbid(unsafe_code)]
//! Vendor-neutral GPU model wrapper (`Glm5GpuModel<B>`) and end-to-end 0-differing-bit
//! verification (`fwe verify-glm-decode`) for GLM-5.3-Flash (`glm5-next`) across CUDA and HIP.

#[cfg(any(feature = "cuda", feature = "hip"))]
use std::fmt;
#[cfg(any(feature = "cuda", feature = "hip"))]
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(any(feature = "cuda", feature = "hip"))]
use fwe_backend_gpu_kernels::GLM_KERNEL_UNITS;
#[cfg(any(feature = "cuda", feature = "hip"))]
use fwe_core::attention::KvPrecision;
#[cfg(any(feature = "cuda", feature = "hip", test))]
use fwe_core::backend::{DeviceCapabilities, MemoryTopology};
#[cfg(any(feature = "cuda", feature = "hip"))]
use fwe_core::backend::{DevicePtr, GpuDeviceBackend};
#[cfg(any(feature = "cuda", feature = "hip"))]
use fwe_core::ggml_dot::DotMatrix;
#[cfg(any(feature = "cuda", feature = "hip", test))]
use fwe_core::glm5::Glm5Config;
#[cfg(any(feature = "cuda", feature = "hip"))]
use fwe_core::glm5::HC_STREAMS;
#[cfg(any(feature = "cuda", feature = "hip"))]
use fwe_core::ieee_lane32::IeeeDotWeight;
#[cfg(any(feature = "cuda", feature = "hip", test))]
use fwe_core::tensor::{DeviceKind, MAX_DECODE_COLUMNS};
#[cfg(any(feature = "cuda", feature = "hip"))]
use fwe_formats::gguf::RegisteredGgufShards;
use fwe_formats::gguf::ShardedGgufFile;
#[cfg(any(feature = "cuda", feature = "hip", test))]
use fwe_runtime::glm5_gpu::estimate_glm5_gpu_scratch_bytes;
#[cfg(any(feature = "cuda", feature = "hip"))]
use fwe_runtime::glm5_gpu::{
    Glm5GpuBankResolver, Glm5GpuDsaWeights, Glm5GpuExecutor, Glm5GpuFfnWeights, Glm5GpuKdaWeights,
    Glm5GpuKernels, Glm5GpuLayerWeights, Glm5GpuMixerWeights, Glm5GpuMoeWeights, Glm5GpuSwiGlu,
    Glm5GpuWeights, GpuF32Tensor, GpuQuantMatrix,
};
use fwe_runtime::glm5_ieee_ref::Glm5GpuPrefillPolicy;
#[cfg(any(feature = "cuda", feature = "hip", test))]
use fwe_runtime::glm5_ieee_ref::Glm5IeeeReferenceRunner;
#[cfg(any(feature = "cuda", feature = "hip"))]
use fwe_runtime::glm5_model::{
    Glm5GpuTrunk, Glm5MatrixOps, Glm5Runner, Glm5RunnerError, Glm5TrunkLayerWeights,
    Glm5WeightProvider,
};
#[cfg(any(feature = "cuda", feature = "hip", test))]
use fwe_runtime::model::argmax_token;
#[cfg(any(feature = "cuda", feature = "hip"))]
use fwe_runtime::runner::ModelRunner;
#[cfg(any(feature = "cuda", feature = "hip"))]
use fwe_runtime::stage_digest::StageDigest;
#[cfg(any(feature = "cuda", feature = "hip", test))]
use fwe_runtime::stage_digest::fork_fnv1a64_f32;

#[cfg(any(feature = "cuda", feature = "hip"))]
use crate::call_trace::CallTrace;
#[cfg(any(feature = "cuda", feature = "hip"))]
use crate::engine::{LoadedModel, RunnerTelemetry};
#[cfg(any(feature = "cuda", feature = "hip"))]
use crate::glm5_expert_store::{BankedLayer, ExpertStoreStats};
use crate::glm5_expert_store::{CheckedExpertStore, ExpertStoreOptions};
use crate::glm5_model::Glm5GgufModel;
#[cfg(any(feature = "cuda", feature = "hip"))]
use crate::glm5_model::{MappedDot, MappedFfn, MappedMixer, MoeExperts};

/// Operator-selected GPU execution backend for GLM-5.3-Flash (`--gpu-backend`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GpuBackendChoice {
    Cpu,
    Auto,
    Cuda,
    Hip,
}

impl GpuBackendChoice {
    pub(crate) fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "auto" => Ok(Self::Auto),
            "cuda" => Ok(Self::Cuda),
            "hip" => Ok(Self::Hip),
            other => Err(format!(
                "invalid --gpu-backend `{other}` (expected `cpu`, `auto`, `cuda`, or `hip`)"
            )),
        }
    }
}

/// Validates whether an active expert-bank [`fwe_expert_store::valve::MemoryValve`] is safe
/// to pair with GPU host-bank registration (`register_host`) on `caps`.
///
/// `MADV_DONTNEED` only releases physical pages and faults replacement pages coherently when
/// the GPU reads registered host memory through the host page tables (`DeviceKind::Cuda` on
/// [`MemoryTopology::UnifiedFlat`] or [`MemoryTopology::TwoTierNuma`]). On discrete PCIe GPUs
/// (`MemoryTopology::Discrete`) and HIP GTT-pinned mappings (`DeviceKind::Hip`, including
/// `MemoryTopology::UnifiedWithCarveOut`), `register_host` pins the original physical pages so
/// `MADV_DONTNEED` cannot free them and subsequent CPU fills fault distinct pages the GPU never
/// sees.
#[cfg(any(feature = "cuda", feature = "hip", test))]
pub(crate) fn validate_gpu_bank_memory_valve(
    has_valve: bool,
    caps: &DeviceCapabilities,
) -> Result<(), String> {
    if !has_valve {
        return Ok(());
    }
    if matches!(
        (caps.device(), caps.memory_topology()),
        (
            DeviceKind::Cuda,
            MemoryTopology::UnifiedFlat | MemoryTopology::TwoTierNuma
        )
    ) {
        return Ok(());
    }
    Err(format!(
        "`--expert-reserve-mib` is not supported when `--expert-store` is registered on {:?} device `{}` ({:?} memory topology): host-bank registration pins physical pages there, so `MADV_DONTNEED` cannot release them (pass `--expert-reserve-mib 0` or `FWE_EXPERT_STORE_VALVE=0`)",
        caps.device(),
        caps.name(),
        caps.memory_topology(),
    ))
}

/// Parses `--glm-prefill-order <int8-tile|lane32>`.
pub(crate) fn parse_glm_prefill_order(raw: &str) -> Result<Glm5GpuPrefillPolicy, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "int8-tile" | "int8_tile" => Ok(Glm5GpuPrefillPolicy::default()),
        "lane32" | "ieee-lane32" => Ok(Glm5GpuPrefillPolicy::IeeeLane32Only),
        other => Err(format!(
            "invalid --glm-prefill-order `{other}` (expected `int8-tile` or `lane32`)"
        )),
    }
}

/// Adapter implementing [`Glm5GpuBankResolver`] over [`BankedLayer`] handles.
#[cfg(any(feature = "cuda", feature = "hip"))]
#[derive(Debug)]
struct Glm5GpuBankAdapter {
    layers: Vec<Option<BankedLayer>>,
}

#[cfg(any(feature = "cuda", feature = "hip"))]
impl Glm5GpuBankResolver for Glm5GpuBankAdapter {
    fn retain_and_resolve_slots(
        &self,
        layer: usize,
        expert_ids: &[u32],
        top_k: usize,
        from_col: usize,
        out_slots: &mut [u32],
    ) -> Result<usize, Glm5RunnerError> {
        let banked = self.layers.get(layer).and_then(Option::as_ref).ok_or(
            Glm5RunnerError::LayerOutOfRange {
                layer,
                num_layers: self.layers.len(),
            },
        )?;
        Ok(banked.retain_and_resolve_slots(expert_ids, top_k, from_col, out_slots)?)
    }
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn upload_f32_tensor<B: GpuDeviceBackend>(
    dev: &mut B,
    values: &[f32],
    vram_bytes: &mut u64,
) -> Result<GpuF32Tensor, String> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let ptr = dev
        .upload_readonly_weight(&bytes)
        .map_err(|err| format!("GPU upload F32 tensor ({} bytes): {err}", bytes.len()))?;
    *vram_bytes = vram_bytes.saturating_add(bytes.len() as u64);
    Ok(GpuF32Tensor {
        ptr,
        elems: values.len(),
    })
}

/// Tracks VRAM budget vs lazy `ShardedGgufMap::register_shards` spill during model load.
#[cfg(any(feature = "cuda", feature = "hip"))]
struct WeightPlacer<'a, B: GpuDeviceBackend> {
    dev: &'a mut B,
    map: &'a fwe_formats::gguf::ShardedGgufMap,
    registered: Option<RegisteredGgufShards>,
    weight_budget_bytes: u64,
    vram_weight_bytes: u64,
    registered_weight_bytes: u64,
}

#[cfg(any(feature = "cuda", feature = "hip"))]
impl<'a, B: GpuDeviceBackend> WeightPlacer<'a, B> {
    fn place_dot(
        &mut self,
        dot: MappedDot,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<GpuQuantMatrix, String> {
        let weight = IeeeDotWeight::try_from(dot.weight.quant_type())
            .map_err(|err| format!("unsupported GLM GPU quant type: {err}"))?;
        let raw = self
            .map
            .bytes(dot.slice)
            .map_err(|err| format!("mapped tensor slice error: {err}"))?;
        let len_u64 = raw.len() as u64;

        let ptr = if self.vram_weight_bytes.saturating_add(len_u64) <= self.weight_budget_bytes {
            match self.dev.upload_readonly_weight(raw) {
                Ok(ptr) => {
                    self.vram_weight_bytes = self.vram_weight_bytes.saturating_add(len_u64);
                    ptr
                }
                Err(_) => self.place_registered_slice(dot.slice, len_u64)?,
            }
        } else {
            self.place_registered_slice(dot.slice, len_u64)?
        };
        Ok(GpuQuantMatrix {
            ptr,
            weight,
            in_dim,
            out_dim,
        })
    }

    fn place_registered_slice(
        &mut self,
        slice: fwe_formats::gguf::MappedTensorSlice,
        len_u64: u64,
    ) -> Result<DevicePtr, String> {
        if self.registered.is_none() {
            let reg = self
                .map
                .register_shards(self.dev)
                .map_err(|err| format!("failed to register GGUF shards on GPU: {err}"))?;
            self.registered = Some(reg);
        }
        let reg = self
            .registered
            .as_ref()
            .ok_or_else(|| "registered GGUF shards missing".to_owned())?;
        let ptr = self
            .map
            .registered_tensor_ptr(reg, slice)
            .map_err(|err| format!("failed to derive registered tensor DevicePtr: {err}"))?;
        self.registered_weight_bytes = self.registered_weight_bytes.saturating_add(len_u64);
        Ok(ptr)
    }
}

/// Pre-configured GPU weight placement prepared during backend initialization.
#[cfg(any(feature = "cuda", feature = "hip"))]
#[cfg_attr(not(feature = "hip"), allow(dead_code))]
pub(crate) enum PreconfiguredWeightPlacement {
    /// Quantized GGUF shards are already zero-copy pinned via `hipHostRegister`; `WeightPlacer`
    /// resolves read-only pointers directly into `registered` (`weight_budget_bytes = 0`), while
    /// materialized `F32` precision-island tensors upload into the compact coarse-grain arena.
    ZeroCopyRegisteredShards { registered: RegisteredGgufShards },
    /// All quantized and `F32` weights fit inside a pre-allocated coarse-grain weight arena of
    /// `arena_cap_bytes`.
    CoarseWeightArena { arena_cap_bytes: u64 },
}

/// GLM-5.3-Flash model executing on any [`GpuDeviceBackend`] (`CudaBackend` or `HipBackend`).
#[cfg(any(feature = "cuda", feature = "hip"))]
pub(crate) struct Glm5GpuModel<B: GpuDeviceBackend> {
    executor: Glm5GpuExecutor<B>,
    registered_shards: Option<RegisteredGgufShards>,
    registered_bank_ptr: Option<DevicePtr>,
    host: Glm5GgufModel,
    vram_weight_bytes: u64,
    registered_weight_bytes: u64,
    bank_mapped_layers: usize,
    backend_label: &'static str,
}

#[cfg(any(feature = "cuda", feature = "hip"))]
impl<B: GpuDeviceBackend> Drop for Glm5GpuModel<B> {
    fn drop(&mut self) {
        if let Some(ptr) = self.registered_bank_ptr.take() {
            let _ = self.executor.backend_mut().unregister_host(ptr);
        }
        if let Some(reg) = self.registered_shards.take() {
            let _ = reg.unregister(self.executor.backend_mut());
        }
    }
}

#[cfg(any(feature = "cuda", feature = "hip"))]
impl<B: GpuDeviceBackend> fmt::Debug for Glm5GpuModel<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Glm5GpuModel")
            .field("backend_label", &self.backend_label)
            .field("target", &self.executor.backend().target().id())
            .field("policy", &self.executor.policy())
            .field("vram_weight_bytes", &self.vram_weight_bytes)
            .field("registered_weight_bytes", &self.registered_weight_bytes)
            .field("bank_mapped_layers", &self.bank_mapped_layers)
            .finish()
    }
}

#[cfg(any(feature = "cuda", feature = "hip"))]
impl<B: GpuDeviceBackend> Glm5GpuModel<B> {
    /// Compiles GLM-5.3-Flash GPU kernels, uploads or registers all model weights onto `dev`, and
    /// initializes the multi-slot [`Glm5GpuExecutor`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_host_model(
        host: Glm5GgufModel,
        mut dev: B,
        backend_label: &'static str,
        max_seq_len: usize,
        initial_slots: usize,
        explicit_vram_budget: u64,
        weight_arena_bytes: Option<PreconfiguredWeightPlacement>,
        policy: Glm5GpuPrefillPolicy,
    ) -> Result<Self, String> {
        let device_cap = dev.capabilities().memory_bytes();
        let effective_budget = if explicit_vram_budget > 0 {
            explicit_vram_budget
        } else {
            (device_cap / 10).saturating_mul(8)
        };
        let (mut pre_registered, weight_budget_bytes) = match weight_arena_bytes {
            Some(PreconfiguredWeightPlacement::ZeroCopyRegisteredShards { registered }) => {
                (Some(registered), 0)
            }
            Some(PreconfiguredWeightPlacement::CoarseWeightArena { arena_cap_bytes }) => {
                (None, arena_cap_bytes)
            }
            None => {
                let reserve_cols = max_seq_len.clamp(
                    MAX_DECODE_COLUMNS,
                    if effective_budget >= 32 * 1024 * 1024 * 1024 {
                        2048
                    } else {
                        512
                    },
                );
                let state_and_scratch_reserve = estimate_arena_and_scratch_bytes(
                    host.config(),
                    max_seq_len,
                    initial_slots,
                    reserve_cols,
                );
                (
                    None,
                    effective_budget.saturating_sub(state_and_scratch_reserve),
                )
            }
        };

        let kernels = match Glm5GpuKernels::compile_and_load(&mut dev, &GLM_KERNEL_UNITS) {
            Ok(k) => k,
            Err(err) => {
                if let Some(reg) = pre_registered.take() {
                    let _ = reg.unregister(&mut dev);
                }
                return Err(format!(
                    "failed to compile/load GLM GPU kernels on {backend_label}: {err}"
                ));
            }
        };

        let store = host.weight_store();
        let config = store.config.clone();
        let hidden = config.hidden();
        let hc_dim = hidden * HC_STREAMS;
        let kda = config.kda();
        let mla = config.mla();
        let idx = config.indexer();

        // Register shared host `BankRegion` once if any MoE layer is backed by `--expert-store`.
        let first_bank_layer = store.layers.iter().find_map(|lw| match &lw.ffn {
            MappedFfn::Moe {
                experts: MoeExperts::FromStore(b),
                ..
            } => Some(b),
            _ => None,
        });
        let mut registered_bank_ptr: Option<DevicePtr> = None;
        if let Some(bank_layer) = first_bank_layer {
            if let Err(err) = validate_gpu_bank_memory_valve(
                bank_layer.memory_valve().is_some(),
                dev.capabilities(),
            ) {
                if let Some(reg) = pre_registered.take() {
                    let _ = reg.unregister(&mut dev);
                }
                return Err(err);
            }
            let pin = match bank_layer.shared_host_pin() {
                Ok(pin) => pin,
                Err(err) => {
                    if let Some(reg) = pre_registered.take() {
                        let _ = reg.unregister(&mut dev);
                    }
                    return Err(format!("failed to pin ExpertBank BankRegion: {err}"));
                }
            };
            let ptr = match dev.register_host(pin) {
                Ok(ptr) => ptr,
                Err(err) => {
                    if let Some(reg) = pre_registered.take() {
                        let _ = reg.unregister(&mut dev);
                    }
                    return Err(format!(
                        "failed to register ExpertBank BankRegion on GPU: {err}"
                    ));
                }
            };
            registered_bank_ptr = Some(ptr);
        }

        let mut placer = WeightPlacer {
            dev: &mut dev,
            map: &store.map,
            registered: pre_registered.take(),
            weight_budget_bytes,
            vram_weight_bytes: 0,
            registered_weight_bytes: 0,
        };

        let load_res = (|| -> Result<(Glm5GpuWeights, Vec<Option<BankedLayer>>, usize), String> {
            let mut gpu_layers = Vec::with_capacity(store.layers.len());
            let mut bank_layers: Vec<Option<BankedLayer>> = vec![None; store.layers.len()];
            let mut bank_mapped_layers = 0usize;

            for (il, lw) in store.layers.iter().enumerate() {
                let hc_attn_fn = placer.place_dot(lw.hc_attn_fn, hc_dim, 24)?;
                let hc_attn_scale = upload_f32_tensor(
                    placer.dev,
                    lw.hc_attn.scale(),
                    &mut placer.vram_weight_bytes,
                )?;
                let hc_attn_base = upload_f32_tensor(
                    placer.dev,
                    lw.hc_attn.base(),
                    &mut placer.vram_weight_bytes,
                )?;
                let attn_norm =
                    upload_f32_tensor(placer.dev, &lw.attn_norm, &mut placer.vram_weight_bytes)?;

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
                    } => {
                        let inner = kda.inner();
                        let kd = kda.head_dim();
                        let heads = kda.heads();
                        Glm5GpuMixerWeights::Kda(Glm5GpuKdaWeights {
                            q: placer.place_dot(*q, hidden, inner)?,
                            k: placer.place_dot(*k, hidden, inner)?,
                            v: placer.place_dot(*v, hidden, inner)?,
                            q_conv: upload_f32_tensor(
                                placer.dev,
                                conv_q,
                                &mut placer.vram_weight_bytes,
                            )?,
                            k_conv: upload_f32_tensor(
                                placer.dev,
                                conv_k,
                                &mut placer.vram_weight_bytes,
                            )?,
                            v_conv: upload_f32_tensor(
                                placer.dev,
                                conv_v,
                                &mut placer.vram_weight_bytes,
                            )?,
                            f_a: placer.place_dot(*f_a, hidden, kd)?,
                            f_b: placer.place_dot(*f_b, kd, inner)?,
                            dt_bias: upload_f32_tensor(
                                placer.dev,
                                dt_bias,
                                &mut placer.vram_weight_bytes,
                            )?,
                            ssm_a: upload_f32_tensor(
                                placer.dev,
                                ssm_a,
                                &mut placer.vram_weight_bytes,
                            )?,
                            beta: placer.place_dot(*beta, hidden, heads)?,
                            g_a: placer.place_dot(*g_a, hidden, kd)?,
                            g_b: placer.place_dot(*g_b, kd, inner)?,
                            norm: upload_f32_tensor(
                                placer.dev,
                                norm,
                                &mut placer.vram_weight_bytes,
                            )?,
                            out: placer.place_dot(*output, inner, hidden)?,
                        })
                    }
                    MappedMixer::Dsa {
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
                    } => {
                        let q_rank = mla.q_rank();
                        let latent = mla.latent();
                        let mla_heads = mla.heads();
                        let k_dim = mla.key_dim();
                        let v_dim = mla.value_dim();
                        let idx_d = idx.head_dim();
                        let idx_h = idx.heads();
                        let k_b_mat = placer.place_dot(*k_b, k_dim, mla_heads * latent)?;
                        let v_b_mat = placer.place_dot(*v_b, latent, mla_heads * v_dim)?;
                        let k_b_head_stride_bytes = u64::try_from(
                            latent
                                * k_b_mat
                                    .weight
                                    .quant_type()
                                    .row_bytes(k_dim)
                                    .map_err(|e| e.to_string())?,
                        )
                        .map_err(|_| "k_b head stride overflow".to_owned())?;
                        let v_b_head_stride_bytes = u64::try_from(
                            v_dim
                                * v_b_mat
                                    .weight
                                    .quant_type()
                                    .row_bytes(latent)
                                    .map_err(|e| e.to_string())?,
                        )
                        .map_err(|_| "v_b head stride overflow".to_owned())?;
                        Glm5GpuMixerWeights::Dsa(Glm5GpuDsaWeights {
                            q_a: placer.place_dot(*q_a, hidden, q_rank)?,
                            q_a_norm: upload_f32_tensor(
                                placer.dev,
                                q_a_norm,
                                &mut placer.vram_weight_bytes,
                            )?,
                            q_b: placer.place_dot(*q_b, q_rank, mla_heads * k_dim)?,
                            kv_a: placer.place_dot(*kv_a, hidden, latent)?,
                            kv_a_norm: upload_f32_tensor(
                                placer.dev,
                                kv_a_norm,
                                &mut placer.vram_weight_bytes,
                            )?,
                            k_b: k_b_mat,
                            k_b_head_stride_bytes,
                            v_b: v_b_mat,
                            v_b_head_stride_bytes,
                            out: placer.place_dot(*output, mla_heads * v_dim, hidden)?,
                            idx_q_b: placer.place_dot(*idx_q_b, q_rank, idx_h * idx_d)?,
                            idx_k: placer.place_dot(*idx_k, hidden, idx_d)?,
                            idx_k_norm: upload_f32_tensor(
                                placer.dev,
                                idx_k_norm,
                                &mut placer.vram_weight_bytes,
                            )?,
                            idx_k_norm_bias: upload_f32_tensor(
                                placer.dev,
                                idx_k_norm_bias,
                                &mut placer.vram_weight_bytes,
                            )?,
                            idx_gate: placer.place_dot(*idx_gate, hidden, idx_d)?,
                            idx_proj: upload_f32_tensor(
                                placer.dev,
                                idx_proj,
                                &mut placer.vram_weight_bytes,
                            )?,
                            idx_ape: upload_f32_tensor(
                                placer.dev,
                                idx_ape,
                                &mut placer.vram_weight_bytes,
                            )?,
                        })
                    }
                };

                let hc_ffn_fn = placer.place_dot(lw.hc_ffn_fn, hc_dim, 24)?;
                let hc_ffn_scale = upload_f32_tensor(
                    placer.dev,
                    lw.hc_ffn.scale(),
                    &mut placer.vram_weight_bytes,
                )?;
                let hc_ffn_base =
                    upload_f32_tensor(placer.dev, lw.hc_ffn.base(), &mut placer.vram_weight_bytes)?;
                let ffn_norm =
                    upload_f32_tensor(placer.dev, &lw.ffn_norm, &mut placer.vram_weight_bytes)?;

                let ffn = match &lw.ffn {
                    MappedFfn::Dense {
                        gate,
                        up,
                        down,
                        limit,
                    } => {
                        let inter = config.dense_ffn();
                        Glm5GpuFfnWeights::Dense(Glm5GpuSwiGlu {
                            gate: placer.place_dot(*gate, hidden, inter)?,
                            up: placer.place_dot(*up, hidden, inter)?,
                            down: placer.place_dot(*down, inter, hidden)?,
                            limit: *limit,
                        })
                    }
                    MappedFfn::Moe {
                        router_w,
                        router_b,
                        experts,
                        gate_shexp,
                        up_shexp,
                        down_shexp,
                        clamp_exp,
                        clamp_shexp,
                    } => {
                        let e_inter = config.expert_ffn();
                        let s_inter = config.shared_ffn();
                        let n_exp = config.num_experts();
                        let router_w_gpu =
                            upload_f32_tensor(placer.dev, router_w, &mut placer.vram_weight_bytes)?;
                        let router_bias_gpu =
                            upload_f32_tensor(placer.dev, router_b, &mut placer.vram_weight_bytes)?;
                        let shared = Glm5GpuSwiGlu {
                            gate: placer.place_dot(*gate_shexp, hidden, s_inter)?,
                            up: placer.place_dot(*up_shexp, hidden, s_inter)?,
                            down: placer.place_dot(*down_shexp, s_inter, hidden)?,
                            limit: *clamp_shexp,
                        };
                        let routed = match experts {
                            MoeExperts::Stacked { gate, up, down } => {
                                let g = placer.place_dot(*gate, hidden, n_exp * e_inter)?;
                                let u = placer.place_dot(*up, hidden, n_exp * e_inter)?;
                                let d = placer.place_dot(*down, e_inter, n_exp * hidden)?;
                                let g_stride = u64::try_from(
                                    e_inter
                                        * g.weight
                                            .quant_type()
                                            .row_bytes(hidden)
                                            .map_err(|e| e.to_string())?,
                                )
                                .map_err(|_| "gate expert stride overflow".to_owned())?;
                                let u_stride = u64::try_from(
                                    e_inter
                                        * u.weight
                                            .quant_type()
                                            .row_bytes(hidden)
                                            .map_err(|e| e.to_string())?,
                                )
                                .map_err(|_| "up expert stride overflow".to_owned())?;
                                let d_stride = u64::try_from(
                                    hidden
                                        * d.weight
                                            .quant_type()
                                            .row_bytes(e_inter)
                                            .map_err(|e| e.to_string())?,
                                )
                                .map_err(|_| "down expert stride overflow".to_owned())?;
                                Glm5GpuMoeWeights::Contiguous {
                                    gate: g,
                                    up: u,
                                    down: d,
                                    gate_stride_bytes: g_stride,
                                    up_stride_bytes: u_stride,
                                    down_stride_bytes: d_stride,
                                }
                            }
                            MoeExperts::FromStore(banked) => {
                                let bank_ptr = registered_bank_ptr.ok_or_else(|| {
                                    "registered ExpertBank DevicePtr missing".to_owned()
                                })?;
                                let gl = banked.gpu_layout()?;
                                let slice_bank_part =
                                    |part: &str, offset: usize| -> Result<DevicePtr, String> {
                                        let start = gl
                                            .group_offset
                                            .checked_add(offset)
                                            .ok_or_else(|| {
                                                format!("layer {il} bank {part} offset overflow")
                                            })?;
                                        let len =
                                        gl.group_region_bytes.checked_sub(offset).ok_or_else(
                                            || {
                                                format!(
                                                    "layer {il} bank {part} offset exceeds group region"
                                                )
                                            },
                                        )?;
                                        bank_ptr.slice(start, len).map_err(|err| {
                                            format!("layer {il} bank {part} slice: {err}")
                                        })
                                    };
                                let gate_base = slice_bank_part("gate", gl.gate_offset)?;
                                let up_base = slice_bank_part("up", gl.up_offset)?;
                                let down_base = slice_bank_part("down", gl.down_offset)?;
                                bank_layers[il] = Some(banked.clone());
                                bank_mapped_layers += 1;
                                Glm5GpuMoeWeights::BankMapped {
                                    layer: il,
                                    gate_base,
                                    up_base,
                                    down_base,
                                    gate_weight: gl.gate_weight,
                                    up_weight: gl.up_weight,
                                    down_weight: gl.down_weight,
                                    slot_stride_bytes: gl.slot_stride_bytes,
                                }
                            }
                        };
                        Glm5GpuFfnWeights::Moe {
                            router_w: router_w_gpu,
                            router_bias: router_bias_gpu,
                            routed_scale: config.routed_scale(),
                            exp_limit: *clamp_exp,
                            routed,
                            shared,
                        }
                    }
                };

                gpu_layers.push(Glm5GpuLayerWeights {
                    hc_attn_fn,
                    hc_attn_scale,
                    hc_attn_base,
                    attn_norm,
                    mixer,
                    hc_ffn_fn,
                    hc_ffn_scale,
                    hc_ffn_base,
                    ffn_norm,
                    ffn,
                });
            }

            let output_norm = upload_f32_tensor(
                placer.dev,
                &store.output_norm,
                &mut placer.vram_weight_bytes,
            )?;
            let lm_head = placer.place_dot(store.lm_head, hidden, config.vocab_size())?;
            Ok((
                Glm5GpuWeights {
                    layers: gpu_layers,
                    output_norm,
                    lm_head,
                },
                bank_layers,
                bank_mapped_layers,
            ))
        })();

        let vram_weight_bytes = placer.vram_weight_bytes;
        let registered_weight_bytes = placer.registered_weight_bytes;
        let registered_shards = placer.registered.take();

        let (weights, bank_layers, bank_mapped_layers) = match load_res {
            Ok(ok) => ok,
            Err(err) => {
                if let Some(ptr) = registered_bank_ptr.take() {
                    let _ = dev.unregister_host(ptr);
                }
                if let Some(reg) = registered_shards {
                    let _ = reg.unregister(&mut dev);
                }
                return Err(err);
            }
        };

        let bank_resolver: Option<Box<dyn fwe_runtime::glm5_gpu::Glm5GpuBankResolver>> =
            if bank_mapped_layers > 0 {
                Some(Box::new(Glm5GpuBankAdapter {
                    layers: bank_layers,
                }))
            } else {
                None
            };

        let registered_bank_bytes = registered_bank_ptr.map_or(0, |ptr| ptr.byte_len() as u64);
        let weights_in_pool_bytes = match dev.capabilities().memory_topology() {
            MemoryTopology::Discrete => vram_weight_bytes,
            MemoryTopology::UnifiedFlat
            | MemoryTopology::UnifiedWithCarveOut
            | MemoryTopology::TwoTierNuma => vram_weight_bytes
                .saturating_add(registered_weight_bytes)
                .saturating_add(registered_bank_bytes),
        };
        let free_pool_bytes = effective_budget.saturating_sub(weights_in_pool_bytes);
        let max_scratch_cols =
            choose_max_scratch_cols(&config, max_seq_len, initial_slots, free_pool_bytes);
        let executor = match Glm5GpuExecutor::new(
            dev,
            config,
            max_seq_len,
            initial_slots,
            max_scratch_cols,
            policy,
            kernels,
            weights,
            bank_resolver,
        ) {
            Ok(exec) => exec,
            Err(err) => {
                return Err(format!(
                    "failed to initialize Glm5GpuExecutor on {backend_label}: {err}"
                ));
            }
        };

        Ok(Self {
            executor,
            registered_shards,
            registered_bank_ptr,
            host,
            vram_weight_bytes,
            registered_weight_bytes,
            bank_mapped_layers,
            backend_label,
        })
    }

    #[must_use]
    pub(crate) fn config(&self) -> &Glm5Config {
        self.host.config()
    }

    #[must_use]
    pub(crate) const fn prefill_policy(&self) -> Glm5GpuPrefillPolicy {
        self.executor.policy()
    }
}

#[cfg(any(feature = "cuda", feature = "hip", test))]
fn estimate_state_arena_bytes(
    config: &Glm5Config,
    max_seq_len: usize,
    initial_slots: usize,
) -> u64 {
    let slots = initial_slots.max(1) as u64;
    let kda = config.kda();
    let kda_layers = config.kda_layer_count() as u64;
    let kda_slot = (3 * kda.inner() * 3 + kda.heads() * kda.head_dim() * kda.head_dim()) as u64 * 4;
    let dsa_layers = config.dsa_layer_count() as u64;
    let mla = config.mla();
    let idx = config.indexer();
    let dsa_slot = ((max_seq_len * mla.latent())
        + (4 * 2 * idx.head_dim())
        + ((max_seq_len / 4).max(1) * idx.head_dim())) as u64
        * 2;
    slots.saturating_mul(
        kda_layers
            .saturating_mul(kda_slot)
            .saturating_add(dsa_layers.saturating_mul(dsa_slot)),
    )
}

#[cfg(any(feature = "cuda", feature = "hip", test))]
fn estimate_arena_and_scratch_bytes(
    config: &Glm5Config,
    max_seq_len: usize,
    initial_slots: usize,
    max_cols: usize,
) -> u64 {
    let arena_bytes = estimate_state_arena_bytes(config, max_seq_len, initial_slots);
    let scratch_bytes =
        estimate_glm5_gpu_scratch_bytes(config, max_seq_len, max_cols).unwrap_or(u64::MAX);
    arena_bytes.saturating_add(scratch_bytes)
}

#[cfg(any(feature = "cuda", feature = "hip", test))]
const SCRATCH_COL_CANDIDATES: [usize; 5] = [2048, 1024, 512, 256, 64];

/// Picks the widest scratch batch size from `[2048, 1024, 512, 256, 64]` (clamped to
/// `max_seq_len.max(MAX_DECODE_COLUMNS)`) whose combined state arena + exact aliased scratch fits
/// within 50% of `free_pool_bytes`.
#[cfg(any(feature = "cuda", feature = "hip", test))]
fn choose_max_scratch_cols(
    config: &Glm5Config,
    max_seq_len: usize,
    initial_slots: usize,
    free_pool_bytes: u64,
) -> usize {
    let cap = max_seq_len.max(MAX_DECODE_COLUMNS);
    let headroom_limit = free_pool_bytes / 2;
    for &cand in &SCRATCH_COL_CANDIDATES {
        let cols = cand.min(cap).max(MAX_DECODE_COLUMNS);
        if estimate_arena_and_scratch_bytes(config, max_seq_len, initial_slots, cols)
            <= headroom_limit
        {
            return cols;
        }
    }
    SCRATCH_COL_CANDIDATES[SCRATCH_COL_CANDIDATES.len() - 1]
        .min(cap)
        .max(MAX_DECODE_COLUMNS)
}

#[cfg(any(feature = "cuda", feature = "hip"))]
impl<B: GpuDeviceBackend> Glm5WeightProvider for Glm5GpuModel<B> {
    fn config(&self) -> &Glm5Config {
        self.host.config()
    }

    fn embed_token(&self, token_id: u32, dst: &mut [f32]) -> Result<(), Glm5RunnerError> {
        self.host.embed_token(token_id, dst)
    }

    fn trunk_layer_and_ops(
        &mut self,
        layer: usize,
    ) -> Result<(Glm5TrunkLayerWeights<'_>, &mut dyn Glm5MatrixOps), Glm5RunnerError> {
        self.host.trunk_layer_and_ops(layer)
    }

    fn output_norm(&self) -> &[f32] {
        self.host.output_norm()
    }

    fn lm_head_matrix(&self) -> Option<DotMatrix<'_>> {
        self.host.lm_head_matrix()
    }

    fn gpu_trunk(&self) -> Option<&dyn Glm5GpuTrunk> {
        Some(&self.executor)
    }

    fn gpu_trunk_mut(&mut self) -> Option<&mut dyn Glm5GpuTrunk> {
        Some(&mut self.executor)
    }

    fn project_lm_head(
        &mut self,
        hidden: &[f32],
        _xq_scratch: &mut [u8],
        logits_out: &mut [f32],
    ) -> Result<(), Glm5RunnerError> {
        self.executor.project_lm_head_gpu(hidden, logits_out)
    }
}

#[cfg(any(feature = "cuda", feature = "hip"))]
impl<B: GpuDeviceBackend + 'static> LoadedModel<dyn Glm5WeightProvider> for Glm5GpuModel<B> {
    fn arch_label(&self) -> &'static str {
        "glm5-next"
    }

    fn vocab_size(&self) -> usize {
        self.host.config().vocab_size()
    }

    fn eos_token_id(&self) -> u32 {
        self.host.config().eos_token_id()
    }

    fn has_mtp(&self) -> bool {
        false
    }

    fn weights_mut(&mut self) -> &mut (dyn Glm5WeightProvider + 'static) {
        self
    }

    fn weights(&self) -> &(dyn Glm5WeightProvider + 'static) {
        self
    }

    fn enable_call_trace(&mut self, _capacity: usize) -> Result<(), String> {
        Err("`--call-trace` is not supported for `glm5-next` GPU models".to_owned())
    }

    fn call_trace(&self) -> Option<&CallTrace> {
        None
    }

    fn set_model_profile_enabled(&mut self, _enabled: bool) {}

    fn reset_model_profile(&mut self) {}

    fn realized_placement_fingerprint(&self) -> String {
        format!(
            "gpu_ieee:backend={}:target={}:order={}:vram_w={}:reg_w={}:bank_layers={}",
            self.backend_label,
            self.executor.backend().target().id(),
            self.executor.policy().reference_order().order_id(),
            self.vram_weight_bytes,
            self.registered_weight_bytes,
            self.bank_mapped_layers,
        )
    }

    fn format_load_summary(
        &self,
        load_secs: f64,
        kv_precision: KvPrecision,
        extra: &str,
    ) -> String {
        let bank = self
            .host
            .bank_summary()
            .map_or_else(String::new, |bank| format!(", {bank}"));
        format!(
            "Loaded GLM-5.3-Flash GPU ({} target={}, order={}, vram_weights={:.2} GiB, registered_weights={:.2} GiB, bank_layers={}) in {:.2}s (arch=glm5-next, kv={:?}, {extra}{bank})",
            self.backend_label,
            self.executor.backend().target().id(),
            self.executor.policy().reference_order().order_id(),
            self.vram_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            self.registered_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            self.bank_mapped_layers,
            load_secs,
            kv_precision,
        )
    }

    fn format_accel_summary(&self) -> Option<String> {
        Some(format!(
            "GPU {} {} (order={}, vram_weights={:.2} GiB, registered_weights={:.2} GiB)",
            self.backend_label,
            self.executor.backend().capabilities().name(),
            self.executor.policy().reference_order().order_id(),
            self.vram_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            self.registered_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        ))
    }

    fn expert_store_stats(&self) -> Option<ExpertStoreStats> {
        self.host.bank_stats()
    }

    fn expert_memory_valve(&self) -> Option<std::sync::Arc<dyn crate::engine::ElasticMemoryValve>> {
        let valve: std::sync::Arc<dyn crate::engine::ElasticMemoryValve> =
            self.host.bank_valve()?;
        Some(valve)
    }
}

#[cfg(any(feature = "cuda", feature = "hip"))]
impl<B: GpuDeviceBackend> RunnerTelemetry<Glm5GpuModel<B>> for Glm5Runner {
    fn set_runner_profile_enabled(&mut self, _enabled: bool) {}

    fn reset_runner_profile(&mut self) {}

    fn format_prefill_profile(
        &self,
        _model: &Glm5GpuModel<B>,
        prompt_tokens: usize,
        prefill_secs: f64,
    ) -> Option<String> {
        if prompt_tokens == 0 {
            return None;
        }
        let d = prompt_tokens as f64;
        Some(format!(
            "Prefill profile ({prompt_tokens} tokens, total {prefill_secs:.2} s = {:.2} ms/token, {:.1} tok/s)",
            prefill_secs * 1000.0 / d,
            d / prefill_secs.max(1e-9),
        ))
    }

    fn format_decode_profile(
        &self,
        _model: &Glm5GpuModel<B>,
        decode_steps: usize,
        decode_secs: f64,
    ) -> Option<String> {
        if decode_steps == 0 {
            return None;
        }
        let d = decode_steps as f64;
        Some(format!(
            "Decode profile ({decode_steps} steps, total {:.2} ms/step, {:.1} tok/s)",
            decode_secs * 1000.0 / d,
            d / decode_secs.max(1e-9),
        ))
    }
}

/// Helper to initialize a `HipBackend` and configure unified-APU weight placement when the
/// checkpoint weights fit inside the memory budget:
/// 1. Prefers zero-copy `ShardedGgufMap::register_shards` (`hipHostRegister` direct KFD GTT
///    pinning of the read-only GGUF `mmap`) paired with a compact coarse-grain arena for
///    materialized `F32` precision-island tensors.
/// 2. Falls back cleanly to a full coarse-grain weight arena when `register_shards` is
///    unavailable or fails.
#[cfg(feature = "hip")]
pub(crate) fn init_hip_for_glm5(
    host: &Glm5GgufModel,
    vram_budget_bytes: u64,
    max_seq_len: usize,
    initial_slots: usize,
) -> Result<
    (
        fwe_backend_hip::HipBackend,
        Option<PreconfiguredWeightPlacement>,
    ),
    String,
> {
    let mut hip = if vram_budget_bytes > 0 {
        fwe_backend_hip::HipBackend::initialize_with_budget(0, vram_budget_bytes)
            .map_err(|err| format!("HIP initialization failed: {err}"))?
    } else {
        fwe_backend_hip::HipBackend::initialize()
            .map_err(|err| format!("HIP initialization failed: {err}"))?
    };

    let mut placement = None;
    if hip.capabilities().memory_topology() == MemoryTopology::UnifiedWithCarveOut {
        let min_reserve_cols = max_seq_len.clamp(MAX_DECODE_COLUMNS, 64);
        let reserve = estimate_arena_and_scratch_bytes(
            host.config(),
            max_seq_len,
            initial_slots,
            min_reserve_cols,
        );
        let mapped_bytes = host.mapped_weight_bytes();
        let f32_bytes = host.f32_island_bytes() as u64;
        let avail = hip.memory_plan().budget_bytes().saturating_sub(reserve);

        let f32_arena_needed = f32_bytes.saturating_add(32 * 1024 * 1024);
        if mapped_bytes > 0
            && mapped_bytes.saturating_add(f32_arena_needed) <= avail
            && let Ok(reg) = host.weight_store().map.register_shards(&mut hip)
        {
            if let Ok(f32_cap_usize) = usize::try_from(f32_arena_needed) {
                let _ = hip.init_weight_arena(f32_cap_usize);
            }
            placement =
                Some(PreconfiguredWeightPlacement::ZeroCopyRegisteredShards { registered: reg });
        }

        if placement.is_none() {
            let needed = mapped_bytes
                .saturating_add(f32_bytes)
                .saturating_add(64 * 1024 * 1024);
            if needed <= avail
                && let Ok(cap_usize) = usize::try_from(needed)
                && hip.init_weight_arena(cap_usize).is_ok()
            {
                placement = Some(PreconfiguredWeightPlacement::CoarseWeightArena {
                    arena_cap_bytes: needed,
                });
            }
        }
    }
    Ok((hip, placement))
}

/// Helper to initialize a `CudaBackend` under strict `IeeeLane32` arithmetic probe verification.
#[cfg(feature = "cuda")]
pub(crate) fn init_cuda_for_glm5(
    vram_budget_bytes: u64,
) -> Result<fwe_backend_cuda::CudaBackend, String> {
    let explicit = (vram_budget_bytes > 0).then_some(vram_budget_bytes);
    fwe_backend_cuda::CudaBackend::initialize_ieee_lane32(0, explicit)
        .map_err(|err| format!("CUDA IeeeLane32 initialization failed: {err}"))
}

/// End-to-end 0-differing-bit verification suite comparing `Glm5GpuModel<B>` + `Glm5Runner`
/// against the pure-Rust `Glm5IeeeReferenceRunner` across:
/// 1. All stage digests (`Embed`, every layer's `LayerAttn` & `LayerFfn`, `FinalNorm`, `Logits`),
/// 2. `36`-token prefill + `decode_steps` (default `64`) greedy decode tokens & logit digests,
/// 3. `1`-stream solo vs `4`-stream `ColumnPlan` (`forward_decode_batch`) bit identity,
/// 4. `SeqCheckpoint` `N mod 4` (`32, 33, 34, 35`) restore + `FWES` `StateIo` round-trip,
/// 5. Optional `--expert-store` bounded-bank eviction/fill bit identity!
#[cfg(any(feature = "cuda", feature = "hip"))]
pub(crate) fn verify_glm_decode_on_model<B: GpuDeviceBackend + 'static>(
    gpu_model: &mut Glm5GpuModel<B>,
    ref_host: &mut Glm5GgufModel,
    decode_steps: usize,
) -> Result<String, Box<dyn std::error::Error>> {
    let config = gpu_model.config().clone();
    let policy = gpu_model.prefill_policy();
    let vocab = config.vocab_size();
    let max_seq_len = 160usize.min(config.context_length());
    let prompt_len = 36usize.min(max_seq_len.saturating_sub(decode_steps + 8).max(8));
    let prompt: Vec<u32> = (0..prompt_len)
        .map(|i| ((i * 17 + 3) % vocab) as u32)
        .collect();

    // 1 & 2. Stage digests + 36-token prefill + 64 greedy decode tokens vs pure-Rust oracle.
    let mut runner = Glm5Runner::new_gpu_boxed(config.clone(), max_seq_len, KvPrecision::F16)?;
    runner.set_stage_digests_enabled(true);

    let mut oracle = Glm5IeeeReferenceRunner::new_boxed(config.clone(), max_seq_len, 4, policy)?;

    let gpu_prefill_logits = runner
        .forward_prefill_chunk(gpu_model, &prompt, true)?
        .ok_or("missing prefill logits")?
        .to_vec();
    let gpu_stages = runner.stage_digests().to_vec();

    let ref_prefill_logits = oracle.forward_prefill_slot(ref_host, 0, &prompt, true)?;
    let ref_stages = oracle.stage_digests().to_vec();

    if gpu_stages.len() != ref_stages.len() {
        return Err(format!(
            "stage digest count mismatch: gpu={} vs oracle={}",
            gpu_stages.len(),
            ref_stages.len()
        )
        .into());
    }
    for ((g_id, g_h), (r_id, r_h)) in gpu_stages.iter().zip(ref_stages.iter()) {
        if g_id != r_id || g_h != r_h {
            return Err(format!(
                "stage digest mismatch at {g_id:?} (expected {r_id:?}): gpu={g_h:#018x} oracle={r_h:#018x}"
            )
            .into());
        }
    }
    let gpu_prefill_fnv = fork_fnv1a64_f32(&gpu_prefill_logits);
    let ref_prefill_fnv = fork_fnv1a64_f32(&ref_prefill_logits);
    if gpu_prefill_fnv != ref_prefill_fnv {
        return Err(format!(
            "prefill logits FNV mismatch: gpu={gpu_prefill_fnv:#018x} oracle={ref_prefill_fnv:#018x}"
        )
        .into());
    }

    runner.set_stage_digests_enabled(false);
    let mut next_tok = argmax_token(&gpu_prefill_logits)?;
    let mut greedy_tokens = Vec::with_capacity(decode_steps);
    let mut greedy_fnvs = Vec::with_capacity(decode_steps);
    for step in 0..decode_steps {
        let gpu_logits = runner.forward_columns(gpu_model, &[next_tok])?.to_vec();
        let ref_logits = oracle.forward_decode_batch(ref_host, &[0], &[next_tok], false)?;
        let g_fnv = fork_fnv1a64_f32(&gpu_logits);
        let r_fnv = fork_fnv1a64_f32(&ref_logits);
        if g_fnv != r_fnv {
            return Err(format!(
                "decode step {step} logits FNV mismatch: gpu={g_fnv:#018x} oracle={r_fnv:#018x}"
            )
            .into());
        }
        let g_tok = argmax_token(&gpu_logits)?;
        let r_tok = argmax_token(&ref_logits)?;
        if g_tok != r_tok {
            return Err(
                format!("decode step {step} token mismatch: gpu={g_tok} oracle={r_tok}").into(),
            );
        }
        greedy_tokens.push(g_tok);
        greedy_fnvs.push(g_fnv);
        next_tok = g_tok;
    }

    // 3. 1-stream solo vs 4-stream `ColumnPlan` (`forward_decode_batch`) bit identity.
    let batch_steps = decode_steps.min(16);
    let prompts4: Vec<Vec<u32>> = (0..4)
        .map(|s| {
            let len = 10 + s * 3;
            (0..len)
                .map(|i| ((i * 13 + s * 29 + 5) % vocab) as u32)
                .collect()
        })
        .collect();
    let mut solo_toks = vec![Vec::new(); 4];
    let mut solo_fnvs = vec![Vec::new(); 4];
    for s in 0..4 {
        runner.reset(gpu_model)?;
        let logits = runner.forward_columns(gpu_model, &prompts4[s])?.to_vec();
        let mut tok = argmax_token(&logits)?;
        for _ in 0..batch_steps {
            let l = runner.forward_columns(gpu_model, &[tok])?.to_vec();
            solo_fnvs[s].push(fork_fnv1a64_f32(&l));
            tok = argmax_token(&l)?;
            solo_toks[s].push(tok);
        }
    }

    runner.reset(gpu_model)?;
    let mut other_seqs = vec![
        runner.new_sequence()?,
        runner.new_sequence()?,
        runner.new_sequence()?,
    ];
    let mut batch_cur = [0_u32; 4];
    {
        let l0 = runner.forward_columns(gpu_model, &prompts4[0])?;
        batch_cur[0] = argmax_token(l0)?;
    }
    for s in 1..4 {
        runner.swap_sequence(&mut other_seqs[s - 1])?;
        runner.reset(gpu_model)?;
        let ls = runner.forward_columns(gpu_model, &prompts4[s])?;
        batch_cur[s] = argmax_token(ls)?;
        runner.swap_sequence(&mut other_seqs[s - 1])?;
    }
    for step in 0..batch_steps {
        let batched = runner
            .forward_decode_batch(gpu_model, &mut other_seqs, &batch_cur)?
            .to_vec();
        for s in 0..4 {
            let col_logits = &batched[s * vocab..(s + 1) * vocab];
            let fnv = fork_fnv1a64_f32(col_logits);
            let tok = argmax_token(col_logits)?;
            if fnv != solo_fnvs[s][step] || tok != solo_toks[s][step] {
                return Err(format!(
                    "4-stream ColumnPlan mismatch at stream {s} step {step}: batch=({tok}, {fnv:#018x}) solo=({}, {:#018x})",
                    solo_toks[s][step], solo_fnvs[s][step]
                )
                .into());
            }
            batch_cur[s] = tok;
        }
    }

    // 4. `SeqCheckpoint` across all four `N mod 4` phases (`32, 33, 34, 35`) + `FWES` `StateIo` round-trip.
    let ckpt_steps = decode_steps.min(12);
    for n in [32usize, 33, 34, 35] {
        if n + ckpt_steps + 4 > max_seq_len || n > prompt.len() {
            continue;
        }
        let prefix = &prompt[..n];
        runner.reset(gpu_model)?;
        let base_logits = runner.forward_columns(gpu_model, prefix)?.to_vec();
        let ckpt = runner.capture_checkpoint(gpu_model, Some(n - 1))?;

        let mut fwes_bytes = Vec::new();
        runner.write_state(gpu_model, Some(n - 1), &mut fwes_bytes)?;

        let mut baseline_fnvs = Vec::with_capacity(ckpt_steps);
        let mut tok = argmax_token(&base_logits)?;
        for _ in 0..ckpt_steps {
            let l = runner.forward_columns(gpu_model, &[tok])?.to_vec();
            baseline_fnvs.push(fork_fnv1a64_f32(&l));
            tok = argmax_token(&l)?;
        }

        // Restore in-slot checkpoint after advancing past `n` and verify 0-bit identity.
        runner.restore_checkpoint(gpu_model, &ckpt)?;
        let restored_logits = runner.project_logits(gpu_model, 0)?.to_vec();
        if fork_fnv1a64_f32(&restored_logits) != fork_fnv1a64_f32(&base_logits) {
            return Err(format!("SeqCheckpoint restored logits mismatch at N={n}").into());
        }
        let mut tok = argmax_token(&restored_logits)?;
        for (step, &expected_fnv) in baseline_fnvs.iter().enumerate() {
            let l = runner.forward_columns(gpu_model, &[tok])?.to_vec();
            let got = fork_fnv1a64_f32(&l);
            if got != expected_fnv {
                return Err(format!(
                    "SeqCheckpoint N={n} step {step} mismatch: got={got:#018x} expected={expected_fnv:#018x}"
                )
                .into());
            }
            tok = argmax_token(&l)?;
        }

        // Reset slot completely, restore from `FWES` `StateIo` stream, and verify 0-bit identity.
        runner.reset(gpu_model)?;
        let mut cursor = Cursor::new(&fwes_bytes);
        let restored_n = runner.read_state(gpu_model, &mut cursor)?;
        if restored_n != n {
            return Err(format!("FWES StateIo restored seq_len={restored_n}, expected {n}").into());
        }
        let state_logits = runner.project_logits(gpu_model, 0)?.to_vec();
        if fork_fnv1a64_f32(&state_logits) != fork_fnv1a64_f32(&base_logits) {
            return Err(format!("FWES StateIo restored logits mismatch at N={n}").into());
        }
        let mut tok = argmax_token(&state_logits)?;
        for (step, &expected_fnv) in baseline_fnvs.iter().enumerate() {
            let l = runner.forward_columns(gpu_model, &[tok])?.to_vec();
            let got = fork_fnv1a64_f32(&l);
            if got != expected_fnv {
                return Err(format!(
                    "FWES StateIo N={n} step {step} mismatch: got={got:#018x} expected={expected_fnv:#018x}"
                )
                .into());
            }
            tok = argmax_token(&l)?;
        }
    }

    Ok(format!(
        "PASS (target={}, order={}, stages={}, prefill={prompt_len}, decode={decode_steps}, column_plan=4x{batch_steps}, ckpt_phases=32..=35, fwes_roundtrip=ok, first_tok={}, last_fnv={:#018x})",
        gpu_model.executor.backend().target().id(),
        policy.reference_order().order_id(),
        gpu_stages.len(),
        greedy_tokens.first().copied().unwrap_or(0),
        greedy_fnvs.last().copied().unwrap_or(0),
    ))
}

/// CLI entrypoint for `fwe verify-glm-decode`.
pub(crate) fn cmd_verify_glm_decode(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!(
            "usage: fwe verify-glm-decode <path.gguf> [--gpu-backend auto|cuda|hip] [--glm-prefill-order int8-tile|lane32|both] [--expert-store] [--expert-bank-records N] [--decode-steps N]"
        );
        return Ok(());
    }
    let gguf_path = Path::new(&args[0]);
    let mut backend_choice = GpuBackendChoice::Auto;
    let mut prefill_mode = "both".to_owned();
    let mut test_expert_store = false;
    let mut bank_records: u32 = 12;
    let mut decode_steps: usize = 64;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--gpu-backend" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--gpu-backend requires a value (`auto`, `cuda`, or `hip`)")?;
                backend_choice = GpuBackendChoice::parse(v)?;
                if backend_choice == GpuBackendChoice::Cpu {
                    return Err(
                        "verify-glm-decode requires a GPU backend (`auto`, `cuda`, or `hip`)"
                            .into(),
                    );
                }
            }
            "--glm-prefill-order" => {
                i += 1;
                prefill_mode = args
                    .get(i)
                    .ok_or(
                        "--glm-prefill-order requires a value (`int8-tile`, `lane32`, or `both`)",
                    )?
                    .to_ascii_lowercase();
            }
            "--expert-store" => {
                test_expert_store = true;
            }
            "--expert-bank-records" => {
                i += 1;
                bank_records = args
                    .get(i)
                    .ok_or("--expert-bank-records requires a positive integer")?
                    .parse::<u32>()?;
                if bank_records == 0 {
                    return Err("--expert-bank-records must be >= 1".into());
                }
            }
            "--decode-steps" => {
                i += 1;
                decode_steps = args
                    .get(i)
                    .ok_or("--decode-steps requires a positive integer")?
                    .parse::<usize>()?;
                if decode_steps == 0 {
                    return Err("--decode-steps must be >= 1".into());
                }
            }
            other => {
                return Err(format!("unknown argument for verify-glm-decode: `{other}`").into());
            }
        }
        i += 1;
    }

    let policies: Vec<Glm5GpuPrefillPolicy> = match prefill_mode.as_str() {
        "both" => vec![
            Glm5GpuPrefillPolicy::default(),
            Glm5GpuPrefillPolicy::IeeeLane32Only,
        ],
        other => vec![parse_glm_prefill_order(other)?],
    };

    let temp_store_path: Option<PathBuf> = if test_expert_store {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let p = std::env::temp_dir().join(format!("fwe-verify-glm-{nanos}.k3xs"));
        let sharded = ShardedGgufFile::open(gguf_path)?;
        let layout = fwe_formats::expert_store::StoreLayout::plan(&sharded)?;
        fwe_formats::expert_store::write_store_file(&sharded, &layout, &p)?;
        Some(p)
    } else {
        None
    };

    let run_res = (|| -> Result<(), Box<dyn std::error::Error>> {
        let checked_store: Option<CheckedExpertStore> = if let Some(store_path) = &temp_store_path {
            let sharded = ShardedGgufFile::open(gguf_path)?;
            let opts = ExpertStoreOptions::new(
                store_path.clone(),
                None,
                std::num::NonZeroU32::new(bank_records),
                false,
            )?;
            Some(crate::glm5_expert_store::check(&opts, &sharded)?)
        } else {
            None
        };

        for &policy in &policies {
            let sharded_ref = ShardedGgufFile::open(gguf_path)?;
            let ref_host = Glm5GgufModel::from_sharded_gguf(sharded_ref, 1)?;
            let sharded_gpu = ShardedGgufFile::open(gguf_path)?;
            let gpu_host = match &checked_store {
                None => Glm5GgufModel::from_sharded_gguf(sharded_gpu, 1)?,
                Some(checked) => {
                    Glm5GgufModel::from_sharded_gguf_with_expert_store(sharded_gpu, 1, checked)?
                }
            };
            let max_seq_len = 160usize.min(gpu_host.config().context_length());
            let summary = run_verify_for_backend(
                backend_choice,
                gpu_host,
                ref_host,
                max_seq_len,
                policy,
                decode_steps,
            )?;
            println!("verify-glm-decode {summary}");
        }
        Ok(())
    })();

    if let Some(path) = temp_store_path {
        let _ = std::fs::remove_file(path);
    }
    run_res
}

fn run_verify_for_backend(
    backend_choice: GpuBackendChoice,
    gpu_host: Glm5GgufModel,
    mut ref_host: Glm5GgufModel,
    max_seq_len: usize,
    policy: Glm5GpuPrefillPolicy,
    decode_steps: usize,
) -> Result<String, Box<dyn std::error::Error>> {
    #[cfg(not(any(feature = "cuda", feature = "hip")))]
    let _ = (&mut ref_host, policy, decode_steps);
    let opened = open_glm5_gpu_backend(backend_choice, &gpu_host, 0, max_seq_len, 4)?;
    match opened {
        #[cfg(feature = "cuda")]
        OpenedGpuBackend::Cuda(dev) => {
            let mut model = Glm5GpuModel::from_host_model(
                gpu_host,
                *dev,
                "cuda",
                max_seq_len,
                4,
                0,
                None,
                policy,
            )?;
            verify_glm_decode_on_model(&mut model, &mut ref_host, decode_steps)
        }
        #[cfg(feature = "hip")]
        OpenedGpuBackend::Hip {
            dev,
            weight_arena_bytes,
        } => {
            let mut model = Glm5GpuModel::from_host_model(
                gpu_host,
                *dev,
                "hip",
                max_seq_len,
                4,
                0,
                weight_arena_bytes,
                policy,
            )?;
            verify_glm_decode_on_model(&mut model, &mut ref_host, decode_steps)
        }
    }
}

/// Live initialized GPU backend for GLM-5.3-Flash, with variants gated to compiled features.
pub(crate) enum OpenedGpuBackend {
    #[cfg(feature = "cuda")]
    Cuda(Box<fwe_backend_cuda::CudaBackend>),
    #[cfg(feature = "hip")]
    Hip {
        dev: Box<fwe_backend_hip::HipBackend>,
        weight_arena_bytes: Option<PreconfiguredWeightPlacement>,
    },
}

/// Opens the concrete GPU backend requested by `--gpu-backend <auto|cuda|hip>` without double
/// initialization and without silently falling back to CPU.
pub(crate) fn open_glm5_gpu_backend(
    choice: GpuBackendChoice,
    host: &Glm5GgufModel,
    vram_budget_bytes: u64,
    max_seq_len: usize,
    initial_slots: usize,
) -> Result<OpenedGpuBackend, String> {
    #[cfg(not(feature = "hip"))]
    let _ = (host, max_seq_len, initial_slots);
    #[cfg(not(any(feature = "cuda", feature = "hip")))]
    let _ = vram_budget_bytes;
    match choice {
        GpuBackendChoice::Cpu => Err("CPU backend selected".to_owned()),
        GpuBackendChoice::Cuda => {
            #[cfg(feature = "cuda")]
            {
                Ok(OpenedGpuBackend::Cuda(Box::new(init_cuda_for_glm5(
                    vram_budget_bytes,
                )?)))
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err("`--gpu-backend cuda` requested, but this binary was compiled without `--features cuda`".to_owned())
            }
        }
        GpuBackendChoice::Hip => {
            #[cfg(feature = "hip")]
            {
                let (dev, weight_arena_bytes) =
                    init_hip_for_glm5(host, vram_budget_bytes, max_seq_len, initial_slots)?;
                Ok(OpenedGpuBackend::Hip {
                    dev: Box::new(dev),
                    weight_arena_bytes,
                })
            }
            #[cfg(not(feature = "hip"))]
            {
                Err("`--gpu-backend hip` requested, but this binary was compiled without `--features hip`".to_owned())
            }
        }
        GpuBackendChoice::Auto => {
            #[cfg(all(feature = "hip", feature = "cuda"))]
            {
                if let Ok((dev, weight_arena_bytes)) =
                    init_hip_for_glm5(host, vram_budget_bytes, max_seq_len, initial_slots)
                {
                    return Ok(OpenedGpuBackend::Hip {
                        dev: Box::new(dev),
                        weight_arena_bytes,
                    });
                }
                Ok(OpenedGpuBackend::Cuda(Box::new(init_cuda_for_glm5(
                    vram_budget_bytes,
                )?)))
            }
            #[cfg(all(feature = "hip", not(feature = "cuda")))]
            {
                let (dev, weight_arena_bytes) =
                    init_hip_for_glm5(host, vram_budget_bytes, max_seq_len, initial_slots)?;
                Ok(OpenedGpuBackend::Hip {
                    dev: Box::new(dev),
                    weight_arena_bytes,
                })
            }
            #[cfg(all(feature = "cuda", not(feature = "hip")))]
            {
                Ok(OpenedGpuBackend::Cuda(Box::new(init_cuda_for_glm5(
                    vram_budget_bytes,
                )?)))
            }
            #[cfg(all(not(feature = "cuda"), not(feature = "hip")))]
            {
                Err("GPU backend requested (`--gpu-backend auto` or `--gpu-vram-mib > 0`), but this binary was compiled without `--features cuda` or `--features hip`".to_owned())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_glm5_fixture::tiny_glm5_gguf;

    #[test]
    fn ieee_reference_runner_executes_tiny_glm5_gguf_under_both_prefill_orders()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let gguf = dir.path().join("tiny_glm5.gguf");
        std::fs::write(&gguf, tiny_glm5_gguf()?)?;
        let sharded = ShardedGgufFile::open(&gguf)?;
        let mut host = Glm5GgufModel::from_sharded_gguf(sharded, 1)?;
        let cfg = host.config().clone();
        let prompt: Vec<u32> = (0..12)
            .map(|i| ((i * 7 + 1) % cfg.vocab_size()) as u32)
            .collect();

        for policy in [
            Glm5GpuPrefillPolicy::default(),
            Glm5GpuPrefillPolicy::IeeeLane32Only,
        ] {
            let mut oracle = Glm5IeeeReferenceRunner::new_boxed(cfg.clone(), 64, 2, policy)?;
            let l_prefill = oracle.forward_prefill_slot(&mut host, 0, &prompt, true)?;
            assert_eq!(l_prefill.len(), cfg.vocab_size());
            assert!(l_prefill.iter().all(|v| v.is_finite()));
            // Embed + 2 stages per layer + FinalNorm + Logits.
            assert_eq!(oracle.stage_digests().len(), cfg.spec().layers() * 2 + 3);
            let t0 = argmax_token(&l_prefill)?;
            let l_dec = oracle.forward_decode_batch(&mut host, &[0], &[t0], false)?;
            assert_eq!(l_dec.len(), cfg.vocab_size());
            assert!(l_dec.iter().all(|v| v.is_finite()));
        }

        // Verify IeeeLane32Only guarantees exact chunk-size invariance: prefill(12) == prefill(8)+4*decode(1).
        let mut r_full = Glm5IeeeReferenceRunner::new_boxed(
            cfg.clone(),
            64,
            1,
            Glm5GpuPrefillPolicy::IeeeLane32Only,
        )?;
        let l_full = r_full.forward_prefill_slot(&mut host, 0, &prompt, false)?;
        let mut r_split = Glm5IeeeReferenceRunner::new_boxed(
            cfg.clone(),
            64,
            1,
            Glm5GpuPrefillPolicy::IeeeLane32Only,
        )?;
        let _ = r_split.forward_prefill_slot(&mut host, 0, &prompt[..8], false)?;
        let mut l_split = Vec::new();
        for &tok in &prompt[8..] {
            l_split = r_split.forward_decode_batch(&mut host, &[0], &[tok], false)?;
        }
        assert_eq!(fork_fnv1a64_f32(&l_full), fork_fnv1a64_f32(&l_split));
        Ok(())
    }

    #[test]
    fn gpu_bank_memory_valve_allows_only_coherent_host_page_table_cuda_topologies()
    -> Result<(), Box<dyn std::error::Error>> {
        let caps = |device: DeviceKind, topology: MemoryTopology| {
            DeviceCapabilities::new(
                device,
                "synthetic accelerator",
                topology,
                8 << 30,
                256.0,
                65_536,
                Vec::new(),
                vec![fwe_core::ggml_quant::QuantType::Q8_0],
            )
        };

        // Without an active valve, every GPU backend and topology can register `--expert-store`.
        for (device, topology) in [
            (DeviceKind::Cuda, MemoryTopology::Discrete),
            (DeviceKind::Cuda, MemoryTopology::UnifiedFlat),
            (DeviceKind::Cuda, MemoryTopology::TwoTierNuma),
            (DeviceKind::Hip, MemoryTopology::Discrete),
            (DeviceKind::Hip, MemoryTopology::UnifiedWithCarveOut),
        ] {
            let c = caps(device, topology)?;
            assert_eq!(validate_gpu_bank_memory_valve(false, &c), Ok(()));
        }

        // With the valve active, CUDA topologies sharing host page tables are allowed.
        for topology in [MemoryTopology::UnifiedFlat, MemoryTopology::TwoTierNuma] {
            let c = caps(DeviceKind::Cuda, topology)?;
            assert_eq!(validate_gpu_bank_memory_valve(true, &c), Ok(()));
        }

        // Discrete PCIe GPUs and HIP GTT-pinned topologies refuse an active valve before
        // `register_host` pins the bank region.
        for (device, topology) in [
            (DeviceKind::Cuda, MemoryTopology::Discrete),
            (DeviceKind::Cuda, MemoryTopology::UnifiedWithCarveOut),
            (DeviceKind::Hip, MemoryTopology::Discrete),
            (DeviceKind::Hip, MemoryTopology::UnifiedWithCarveOut),
            (DeviceKind::Hip, MemoryTopology::UnifiedFlat),
        ] {
            let c = caps(device, topology)?;
            let err = validate_gpu_bank_memory_valve(true, &c)
                .err()
                .ok_or("non-coherent host-bank registration must refuse active memory valve")?;
            assert!(err.contains("--expert-reserve-mib"), "{err}");
        }
        Ok(())
    }

    #[test]
    fn choose_max_scratch_cols_scales_from_2048_down_to_64_by_headroom()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let gguf = dir.path().join("tiny_glm5_scratch.gguf");
        std::fs::write(&gguf, tiny_glm5_gguf()?)?;
        let host = Glm5GgufModel::from_sharded_gguf(ShardedGgufFile::open(&gguf)?, 1)?;
        let cfg = host.config();
        let max_seq_len = 4096;
        let slots = 4;

        let need_2048 = estimate_arena_and_scratch_bytes(cfg, max_seq_len, slots, 2048);
        let need_512 = estimate_arena_and_scratch_bytes(cfg, max_seq_len, slots, 512);
        let need_256 = estimate_arena_and_scratch_bytes(cfg, max_seq_len, slots, 256);
        assert!(need_2048 > need_512 && need_512 > need_256);

        // Ample headroom picks 2048.
        assert_eq!(
            choose_max_scratch_cols(cfg, max_seq_len, slots, need_2048 * 2),
            2048
        );
        // Clamped by `max_seq_len` when shorter than 2048.
        assert_eq!(choose_max_scratch_cols(cfg, 160, slots, need_2048 * 2), 160);
        // Headroom fitting 512 but not 1024 steps down cleanly to 512.
        assert_eq!(
            choose_max_scratch_cols(cfg, max_seq_len, slots, need_512 * 2),
            512
        );
        // Tight headroom falls back to 64.
        assert_eq!(choose_max_scratch_cols(cfg, max_seq_len, slots, 0), 64);
        Ok(())
    }

    #[cfg(feature = "cuda-device-tests")]
    #[test]
    fn cuda_glm5_tiny_gguf_matches_ieee_oracle_zero_bits_all_modes()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let gguf = dir.path().join("tiny_glm5.gguf");
        std::fs::write(&gguf, tiny_glm5_gguf()?)?;
        let store_path = dir.path().join("tiny_glm5.k3xs");
        let sharded_pack = ShardedGgufFile::open(&gguf)?;
        let layout = fwe_formats::expert_store::StoreLayout::plan(&sharded_pack)?;
        fwe_formats::expert_store::write_store_file(&sharded_pack, &layout, &store_path)?;
        let opts = ExpertStoreOptions::new(store_path, None, std::num::NonZeroU32::new(12), false)?;
        let checked = crate::glm5_expert_store::check(&opts, &sharded_pack)?;

        for (policy, use_store) in [
            (Glm5GpuPrefillPolicy::default(), false),
            (Glm5GpuPrefillPolicy::IeeeLane32Only, false),
            (Glm5GpuPrefillPolicy::default(), true),
        ] {
            let mut ref_host = Glm5GgufModel::from_sharded_gguf(ShardedGgufFile::open(&gguf)?, 1)?;
            let gpu_host = if use_store {
                Glm5GgufModel::from_sharded_gguf_with_expert_store(
                    ShardedGgufFile::open(&gguf)?,
                    1,
                    &checked,
                )?
            } else {
                Glm5GgufModel::from_sharded_gguf(ShardedGgufFile::open(&gguf)?, 1)?
            };
            let dev = init_cuda_for_glm5(0)?;
            let mut model =
                Glm5GpuModel::from_host_model(gpu_host, dev, "cuda", 160, 4, 0, None, policy)?;
            let summary = verify_glm_decode_on_model(&mut model, &mut ref_host, 64)?;
            assert!(summary.contains("PASS"), "{summary}");
        }
        Ok(())
    }

    #[cfg(feature = "hip-device-tests")]
    #[test]
    fn hip_glm5_tiny_gguf_matches_ieee_oracle_zero_bits_all_modes()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let gguf = dir.path().join("tiny_glm5.gguf");
        std::fs::write(&gguf, tiny_glm5_gguf()?)?;
        let store_path = dir.path().join("tiny_glm5.k3xs");
        let sharded_pack = ShardedGgufFile::open(&gguf)?;
        let layout = fwe_formats::expert_store::StoreLayout::plan(&sharded_pack)?;
        fwe_formats::expert_store::write_store_file(&sharded_pack, &layout, &store_path)?;
        let opts = ExpertStoreOptions::new(store_path, None, std::num::NonZeroU32::new(12), false)?;
        let checked = crate::glm5_expert_store::check(&opts, &sharded_pack)?;

        for (policy, use_store) in [
            (Glm5GpuPrefillPolicy::default(), false),
            (Glm5GpuPrefillPolicy::IeeeLane32Only, false),
            (Glm5GpuPrefillPolicy::default(), true),
        ] {
            let mut ref_host = Glm5GgufModel::from_sharded_gguf(ShardedGgufFile::open(&gguf)?, 1)?;
            let gpu_host = if use_store {
                Glm5GgufModel::from_sharded_gguf_with_expert_store(
                    ShardedGgufFile::open(&gguf)?,
                    1,
                    &checked,
                )?
            } else {
                Glm5GgufModel::from_sharded_gguf(ShardedGgufFile::open(&gguf)?, 1)?
            };
            let (dev, weight_arena_bytes) = init_hip_for_glm5(&gpu_host, 0, 160, 4)?;
            let mut model = Glm5GpuModel::from_host_model(
                gpu_host,
                dev,
                "hip",
                160,
                4,
                0,
                weight_arena_bytes,
                policy,
            )?;
            let summary = verify_glm_decode_on_model(&mut model, &mut ref_host, 64)?;
            assert!(summary.contains("PASS"), "{summary}");
        }
        Ok(())
    }
}
