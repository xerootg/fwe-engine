//! End-to-end `Glm5Runner` and `Glm5Cache` parity tests against the reference fork's CPU op dumps
//! (`data/mhc/`) and 64-token golden runs (`data/golden.json`), plus K-column prefill invariance
//! and `N mod 4 in {0, 1, 2, 3}` snapshot/restore and `N - 1` failure gates.

mod common;

use std::error::Error;

use common::{Dumps, bits};

use fwe_core::attention::KvPrecision;
use fwe_core::digest::{FORK_FNV_BASIS, fork_fnv1a64_f32, fork_fnv1a64_update_f32};
use fwe_core::ggml_dot::{DotMatrix, DotWeight};
use fwe_core::ggml_quant::{QuantType, dequantize_row};
use fwe_core::glm5::GLM5_IMAGE_TOKEN_ID;
use fwe_core::glm5::{Glm5Config, Glm5Ffn, Glm5Mixer, HC_MIX, McHyperConnection};
use fwe_core::glm5_ffn::{ExpertStack, Glm5Moe, Glm5Router, RoutedExperts, SwiGlu};
use fwe_core::glm5_indexer::IndexerWeights;
use fwe_core::glm5_mla::MlaWeights;
use fwe_core::glm5_vision::RgbImage;
use fwe_core::glm5_vision_tower::{
    Glm5VisionScratch, SequentialVisionOps, VisionAttnPrecision, encode_glm5_image,
};
use fwe_core::kda::{KDA_CONV_KERNEL, KdaWeights};
use fwe_formats::gguf::GgufFile;
use fwe_formats::mmproj::LoadedGlm5Mmproj;
use fwe_glm5_fixture::mmproj::{synthetic_rgb, tiny_glm5v_mmproj_gguf};
use fwe_glm5_fixture::{GOLDEN_JSON, tiny_glm5_gguf};
use fwe_runtime::cache::LayerCache;
use fwe_runtime::glm5_model::{
    Glm5FfnWeights, Glm5KdaPrefixState, Glm5MatrixOps, Glm5MixerWeights, Glm5PrefixSnapshot,
    Glm5Runner, Glm5RunnerError, Glm5TrunkLayerWeights, Glm5WeightProvider, ImageEmbeddingCursor,
    SequentialMatrixOps,
};
use fwe_runtime::runner::ModelRunner;
use fwe_runtime::stage_digest::{StageDigest, StageId};

type TestResult = Result<(), Box<dyn Error>>;

struct GoldenFile {
    prompts: Vec<GoldenPrompt>,
}

struct GoldenPrompt {
    prompt: Vec<u32>,
    generated: Vec<u32>,
    logits_fnv: Vec<String>,
    chain: String,
}

fn parse_golden() -> Result<GoldenFile, Box<dyn Error>> {
    let root: serde_json::Value = serde_json::from_str(GOLDEN_JSON)?;
    let arr = root
        .get("prompts")
        .and_then(serde_json::Value::as_array)
        .ok_or("missing prompts array")?;
    let mut prompts = Vec::with_capacity(arr.len());
    for entry in arr {
        let read_u32s = |key: &str| -> Result<Vec<u32>, Box<dyn Error>> {
            entry
                .get(key)
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| format!("missing {key}"))?
                .iter()
                .map(|v| {
                    let n = v.as_u64().ok_or("expected integer")?;
                    Ok(u32::try_from(n)?)
                })
                .collect()
        };
        let logits_fnv = entry
            .get("logits_fnv")
            .and_then(serde_json::Value::as_array)
            .ok_or("missing logits_fnv")?
            .iter()
            .map(|v| Ok(v.as_str().ok_or("expected string")?.to_owned()))
            .collect::<Result<Vec<String>, Box<dyn Error>>>()?;
        let chain = entry
            .get("chain")
            .and_then(serde_json::Value::as_str)
            .ok_or("missing chain")?
            .to_owned();
        prompts.push(GoldenPrompt {
            prompt: read_u32s("prompt")?,
            generated: read_u32s("generated")?,
            logits_fnv,
            chain,
        });
    }
    Ok(GoldenFile { prompts })
}

struct OwnedDot {
    weight: DotWeight,
    bytes: Vec<u8>,
}

impl OwnedDot {
    fn as_matrix(&self) -> DotMatrix<'_> {
        DotMatrix::new(self.weight, &self.bytes)
    }

    fn as_stack(&self, experts: usize) -> Result<ExpertStack<'_>, Glm5RunnerError> {
        Ok(ExpertStack::new(self.weight, &self.bytes, experts)?)
    }
}

enum OwnedMixer {
    Kda {
        q: OwnedDot,
        k: OwnedDot,
        v: OwnedDot,
        f_a: OwnedDot,
        f_b: OwnedDot,
        beta: OwnedDot,
        g_a: OwnedDot,
        g_b: OwnedDot,
        output: OwnedDot,
        conv_q: Vec<f32>,
        conv_k: Vec<f32>,
        conv_v: Vec<f32>,
        dt_bias: Vec<f32>,
        ssm_a: Vec<f32>,
        norm: Vec<f32>,
    },
    Dsa {
        q_a: OwnedDot,
        q_b: OwnedDot,
        kv_a: OwnedDot,
        k_b: OwnedDot,
        v_b: OwnedDot,
        output: OwnedDot,
        q_a_norm: Vec<f32>,
        kv_a_norm: Vec<f32>,
        idx_q_b: OwnedDot,
        idx_k: OwnedDot,
        idx_gate: OwnedDot,
        idx_k_norm: Vec<f32>,
        idx_k_norm_bias: Vec<f32>,
        idx_proj: Vec<f32>,
        idx_ape: Vec<f32>,
    },
}

enum OwnedFfn {
    Dense {
        gate: OwnedDot,
        up: OwnedDot,
        down: OwnedDot,
        limit: f32,
    },
    Moe {
        router_w: Vec<f32>,
        router_b: Vec<f32>,
        gate_exps: OwnedDot,
        up_exps: OwnedDot,
        down_exps: OwnedDot,
        gate_shexp: OwnedDot,
        up_shexp: OwnedDot,
        down_shexp: OwnedDot,
        clamp_exp: f32,
        clamp_shexp: f32,
    },
}

struct OwnedTrunkLayer {
    hc_attn_fn: OwnedDot,
    hc_attn: McHyperConnection,
    attn_norm: Vec<f32>,
    mixer: OwnedMixer,
    hc_ffn_fn: OwnedDot,
    hc_ffn: McHyperConnection,
    ffn_norm: Vec<f32>,
    ffn: OwnedFfn,
}

struct TinyGgufWeights {
    config: Glm5Config,
    embed_qtype: QuantType,
    embed_row_bytes: usize,
    embed_bytes: Vec<u8>,
    output_norm: Vec<f32>,
    lm_head: OwnedDot,
    layers: Vec<OwnedTrunkLayer>,
    ops: SequentialMatrixOps,
}

fn read_dot(gguf: &mut GgufFile, name: &str) -> Result<OwnedDot, Box<dyn Error>> {
    let qtype = gguf
        .tensor(name)
        .ok_or_else(|| format!("missing tensor {name}"))?
        .ggml_type()
        .to_core_quant_type()?;
    Ok(OwnedDot {
        weight: DotWeight::try_from(qtype)?,
        bytes: gguf.read_tensor_bytes(name, 1 << 26)?,
    })
}

impl TinyGgufWeights {
    fn load() -> Result<Self, Box<dyn Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("tiny.gguf");
        std::fs::write(&path, tiny_glm5_gguf()?)?;
        let mut gguf = GgufFile::open(&path)?;
        let config = gguf.extract_glm5_config()?;

        let hidden = config.hidden();
        let embed_qtype = gguf
            .tensor("token_embd.weight")
            .ok_or("missing token_embd.weight")?
            .ggml_type()
            .to_core_quant_type()?;
        let embed_row_bytes = embed_qtype.row_bytes(hidden)?;
        let embed_bytes = gguf.read_tensor_bytes("token_embd.weight", 1 << 26)?;
        let output_norm = gguf.read_tensor_f32("output_norm.weight", &[hidden as u64])?;
        let lm_head = read_dot(&mut gguf, "output.weight")?;

        let spec = config.spec();
        let kda = config.kda();
        let mla = config.mla();
        let idx = config.indexer();
        let num_layers = spec.layers();
        let mut layers = Vec::with_capacity(num_layers);

        for il in 0..num_layers {
            let p = |s: &str| format!("blk.{il}.{s}");
            let hc_attn_fn = read_dot(&mut gguf, &p("hc_attn_fn.weight"))?;
            let hc_attn_scale = gguf.read_tensor_f32(&p("hc_attn_scale.weight"), &[3])?;
            let hc_attn_base = gguf.read_tensor_f32(&p("hc_attn_base.weight"), &[HC_MIX as u64])?;
            let hc_attn = McHyperConnection::new(spec, &hc_attn_scale, &hc_attn_base)?;

            let hc_ffn_fn = read_dot(&mut gguf, &p("hc_ffn_fn.weight"))?;
            let hc_ffn_scale = gguf.read_tensor_f32(&p("hc_ffn_scale.weight"), &[3])?;
            let hc_ffn_base = gguf.read_tensor_f32(&p("hc_ffn_base.weight"), &[HC_MIX as u64])?;
            let hc_ffn = McHyperConnection::new(spec, &hc_ffn_scale, &hc_ffn_base)?;

            let attn_norm = gguf.read_tensor_f32(&p("attn_norm.weight"), &[hidden as u64])?;
            let ffn_norm = gguf.read_tensor_f32(&p("ffn_norm.weight"), &[hidden as u64])?;

            let mixer = match spec.mixers()[il] {
                Glm5Mixer::Kda => {
                    let inner = kda.inner() as u64;
                    let conv_dims = [KDA_CONV_KERNEL as u64, 1, inner];
                    OwnedMixer::Kda {
                        q: read_dot(&mut gguf, &p("attn_q.weight"))?,
                        k: read_dot(&mut gguf, &p("attn_k.weight"))?,
                        v: read_dot(&mut gguf, &p("attn_v.weight"))?,
                        f_a: read_dot(&mut gguf, &p("ssm_f_a.weight"))?,
                        f_b: read_dot(&mut gguf, &p("ssm_f_b.weight"))?,
                        beta: read_dot(&mut gguf, &p("ssm_beta.weight"))?,
                        g_a: read_dot(&mut gguf, &p("ssm_g_a.weight"))?,
                        g_b: read_dot(&mut gguf, &p("ssm_g_b.weight"))?,
                        output: read_dot(&mut gguf, &p("attn_output.weight"))?,
                        conv_q: gguf.read_tensor_f32(&p("ssm_conv1d_q.weight"), &conv_dims)?,
                        conv_k: gguf.read_tensor_f32(&p("ssm_conv1d_k.weight"), &conv_dims)?,
                        conv_v: gguf.read_tensor_f32(&p("ssm_conv1d_v.weight"), &conv_dims)?,
                        dt_bias: gguf.read_tensor_f32(&p("ssm_dt.bias"), &[inner])?,
                        ssm_a: gguf.read_tensor_f32(&p("ssm_a"), &[kda.heads() as u64])?,
                        norm: gguf
                            .read_tensor_f32(&p("ssm_norm.weight"), &[kda.head_dim() as u64])?,
                    }
                }
                Glm5Mixer::Dsa => {
                    let d = idx.head_dim() as u64;
                    OwnedMixer::Dsa {
                        q_a: read_dot(&mut gguf, &p("attn_q_a.weight"))?,
                        q_b: read_dot(&mut gguf, &p("attn_q_b.weight"))?,
                        kv_a: read_dot(&mut gguf, &p("attn_kv_a_mqa.weight"))?,
                        k_b: read_dot(&mut gguf, &p("attn_k_b.weight"))?,
                        v_b: read_dot(&mut gguf, &p("attn_v_b.weight"))?,
                        output: read_dot(&mut gguf, &p("attn_output.weight"))?,
                        q_a_norm: gguf
                            .read_tensor_f32(&p("attn_q_a_norm.weight"), &[mla.q_rank() as u64])?,
                        kv_a_norm: gguf
                            .read_tensor_f32(&p("attn_kv_a_norm.weight"), &[mla.latent() as u64])?,
                        idx_q_b: read_dot(&mut gguf, &p("indexer.attn_q_b.weight"))?,
                        idx_k: read_dot(&mut gguf, &p("indexer.attn_k.weight"))?,
                        idx_gate: read_dot(&mut gguf, &p("indexer_compressor_gate.weight"))?,
                        idx_k_norm: gguf.read_tensor_f32(&p("indexer.k_norm.weight"), &[d])?,
                        idx_k_norm_bias: gguf.read_tensor_f32(&p("indexer.k_norm.bias"), &[d])?,
                        idx_proj: gguf.read_tensor_f32(
                            &p("indexer.proj.weight"),
                            &[hidden as u64, idx.heads() as u64],
                        )?,
                        idx_ape: gguf.read_tensor_f32(
                            &p("indexer_compressor_ape.weight"),
                            &[d, idx.pool() as u64],
                        )?,
                    }
                }
            };

            let ffn = match spec.ffn(il).ok_or("missing FFN kind")? {
                Glm5Ffn::Dense => OwnedFfn::Dense {
                    gate: read_dot(&mut gguf, &p("ffn_gate.weight"))?,
                    up: read_dot(&mut gguf, &p("ffn_up.weight"))?,
                    down: read_dot(&mut gguf, &p("ffn_down.weight"))?,
                    limit: config.swiglu_clamp_shexp(il).ok_or("missing clamp_shexp")?,
                },
                Glm5Ffn::Moe => {
                    let exps = config.num_experts() as u64;
                    OwnedFfn::Moe {
                        router_w: gguf
                            .read_tensor_f32(&p("ffn_gate_inp.weight"), &[hidden as u64, exps])?,
                        router_b: gguf.read_tensor_f32(&p("exp_probs_b.bias"), &[exps])?,
                        gate_exps: read_dot(&mut gguf, &p("ffn_gate_exps.weight"))?,
                        up_exps: read_dot(&mut gguf, &p("ffn_up_exps.weight"))?,
                        down_exps: read_dot(&mut gguf, &p("ffn_down_exps.weight"))?,
                        gate_shexp: read_dot(&mut gguf, &p("ffn_gate_shexp.weight"))?,
                        up_shexp: read_dot(&mut gguf, &p("ffn_up_shexp.weight"))?,
                        down_shexp: read_dot(&mut gguf, &p("ffn_down_shexp.weight"))?,
                        clamp_exp: config.swiglu_clamp_exp(il).ok_or("missing clamp_exp")?,
                        clamp_shexp: config.swiglu_clamp_shexp(il).ok_or("missing clamp_shexp")?,
                    }
                }
            };

            layers.push(OwnedTrunkLayer {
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

        Ok(Self {
            config,
            embed_qtype,
            embed_row_bytes,
            embed_bytes,
            output_norm,
            lm_head,
            layers,
            ops: SequentialMatrixOps,
        })
    }
}

impl Glm5WeightProvider for TinyGgufWeights {
    fn config(&self) -> &Glm5Config {
        &self.config
    }

    fn embed_token(&self, token_id: u32, dst: &mut [f32]) -> Result<(), Glm5RunnerError> {
        let vocab = self.config.vocab_size();
        let row = token_id as usize;
        if row >= vocab {
            return Err(Glm5RunnerError::TokenOutOfVocabulary {
                token_id,
                vocab_size: vocab,
            });
        }
        let start = row * self.embed_row_bytes;
        dequantize_row(
            self.embed_qtype,
            &self.embed_bytes[start..start + self.embed_row_bytes],
            dst,
        )?;
        Ok(())
    }

    fn trunk_layer_and_ops(
        &mut self,
        layer: usize,
    ) -> Result<(Glm5TrunkLayerWeights<'_>, &mut dyn Glm5MatrixOps), Glm5RunnerError> {
        let num_layers = self.layers.len();
        let lw = self
            .layers
            .get(layer)
            .ok_or(Glm5RunnerError::LayerOutOfRange { layer, num_layers })?;
        let mixer = match &lw.mixer {
            OwnedMixer::Kda {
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
                q: q.as_matrix(),
                k: k.as_matrix(),
                v: v.as_matrix(),
                q_conv: conv_q,
                k_conv: conv_k,
                v_conv: conv_v,
                f_a: f_a.as_matrix(),
                f_b: f_b.as_matrix(),
                dt_bias,
                ssm_a,
                beta: beta.as_matrix(),
                g_a: g_a.as_matrix(),
                g_b: g_b.as_matrix(),
                norm,
                out: output.as_matrix(),
            }),
            OwnedMixer::Dsa {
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
            } => Glm5MixerWeights::Dsa {
                mla: MlaWeights {
                    q_a: q_a.as_matrix(),
                    q_a_norm,
                    q_b: q_b.as_matrix(),
                    kv_a: kv_a.as_matrix(),
                    kv_a_norm,
                    k_b: k_b.as_matrix(),
                    v_b: v_b.as_matrix(),
                    out: output.as_matrix(),
                },
                indexer: IndexerWeights {
                    q_b: idx_q_b.as_matrix(),
                    k: idx_k.as_matrix(),
                    k_norm: idx_k_norm,
                    k_norm_bias: idx_k_norm_bias,
                    proj: idx_proj,
                    gate: idx_gate.as_matrix(),
                    ape: idx_ape,
                },
            },
        };

        let hidden = self.config.hidden();
        let ffn = match &lw.ffn {
            OwnedFfn::Dense {
                gate,
                up,
                down,
                limit,
            } => Glm5FfnWeights::Dense(SwiGlu::new(
                gate.as_matrix(),
                up.as_matrix(),
                down.as_matrix(),
                hidden,
                self.config.dense_ffn(),
                *limit,
            )?),
            OwnedFfn::Moe {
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
            } => {
                let router = Glm5Router::new(
                    router_w,
                    router_b,
                    hidden,
                    self.config.experts_per_tok(),
                    self.config.routed_scale(),
                )?;
                let exps = self.config.num_experts();
                let routed = RoutedExperts::new(
                    gate_exps.as_stack(exps)?,
                    up_exps.as_stack(exps)?,
                    down_exps.as_stack(exps)?,
                    hidden,
                    self.config.expert_ffn(),
                    *clamp_exp,
                )?;
                let shared = SwiGlu::new(
                    gate_shexp.as_matrix(),
                    up_shexp.as_matrix(),
                    down_shexp.as_matrix(),
                    hidden,
                    self.config.shared_ffn(),
                    *clamp_shexp,
                )?;
                Glm5FfnWeights::Moe(Glm5Moe::new(router, routed, shared)?)
            }
        };

        Ok((
            Glm5TrunkLayerWeights {
                hc_attn_fn: lw.hc_attn_fn.as_matrix(),
                hc_attn: lw.hc_attn,
                attn_norm: &lw.attn_norm,
                mixer,
                hc_ffn_fn: lw.hc_ffn_fn.as_matrix(),
                hc_ffn: lw.hc_ffn,
                ffn_norm: &lw.ffn_norm,
                ffn,
            },
            &mut self.ops,
        ))
    }

    fn output_norm(&self) -> &[f32] {
        &self.output_norm
    }

    fn project_lm_head(
        &mut self,
        hidden: &[f32],
        xq_scratch: &mut [u8],
        logits_out: &mut [f32],
    ) -> Result<(), Glm5RunnerError> {
        self.lm_head
            .as_matrix()
            .mat_vec_with_scratch(hidden, xq_scratch, logits_out)?;
        Ok(())
    }
}

fn greedy_argmax(logits: &[f32]) -> Result<u32, Box<dyn Error>> {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            return Err(format!("NaN logit at index {i}").into());
        }
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    Ok(u32::try_from(best_idx)?)
}

fn find_stage(stages: &[(StageId, u64)], target: StageId) -> Result<u64, Box<dyn Error>> {
    stages
        .iter()
        .find_map(|&(id, h)| (id == target).then_some(h))
        .ok_or_else(|| format!("missing stage digest {target}").into())
}

fn assert_prefix_snapshots_bit_equal(a: &Glm5PrefixSnapshot, b: &Glm5PrefixSnapshot) {
    assert_eq!(a.seq_len(), b.seq_len());
    assert_eq!(a.kda_layers().len(), b.kda_layers().len());
    for (
        i,
        (
            Glm5KdaPrefixState {
                conv_windows: ca,
                recurrent_state: sa,
            },
            Glm5KdaPrefixState {
                conv_windows: cb,
                recurrent_state: sb,
            },
        ),
    ) in a.kda_layers().iter().zip(b.kda_layers()).enumerate()
    {
        assert_eq!(bits(ca), bits(cb), "KDA layer {i} conv_windows mismatch");
        assert_eq!(bits(sa), bits(sb), "KDA layer {i} recurrent_state mismatch");
    }
    assert_eq!(
        a.dsa_layers(),
        b.dsa_layers(),
        "DSA layer snapshot mismatch"
    );
}

#[test]
fn runner_matches_fork_mhc_dumps_and_all_three_golden_prompts_64_tokens() -> TestResult {
    let mut weights = TinyGgufWeights::load()?;
    let dumps = Dumps::open("mhc")?;
    let mut runner = Glm5Runner::new_boxed(weights.config().clone(), 512, KvPrecision::F16)?;
    runner.set_stage_digests_enabled(true);

    // 1. Verify full 45-layer trunk runner against `data/mhc`: 3-token prefill batch + 2 decode steps.
    for (step, step_tokens) in [(0usize, &[7_u32, 104, 201][..]), (1, &[45]), (2, &[169])] {
        let _ = runner.forward_columns(&mut weights, step_tokens)?;
        let stages = runner.stage_digests();

        assert_eq!(
            find_stage(stages, StageId::Embed)?,
            fork_fnv1a64_f32(&dumps.get::<f32>(step, "hc_init", 0)?.0),
            "step {step}: embed x4 (hc_init)"
        );
        for (layer, attn_name, ffn_name) in [
            (0_u16, Some("hc_attn_post-0"), "l_out-0"),
            (2_u16, None, "l_out-2"),
            (3_u16, Some("hc_attn_post-3"), "l_out-3"),
            (44_u16, None, "l_out-44"),
        ] {
            if let Some(aname) = attn_name {
                assert_eq!(
                    find_stage(stages, StageId::LayerAttn { layer })?,
                    fork_fnv1a64_f32(&dumps.get::<f32>(step, aname, 0)?.0),
                    "step {step}: {aname}"
                );
            }
            assert_eq!(
                find_stage(stages, StageId::LayerFfn { layer })?,
                fork_fnv1a64_f32(&dumps.get::<f32>(step, ffn_name, 0)?.0),
                "step {step}: {ffn_name}"
            );
        }

        let hc_mean = runner.last_hc_mean().ok_or("missing last_hc_mean")?;
        assert_eq!(
            bits(hc_mean),
            bits(&dumps.get::<f32>(step, "hc_head", 0)?.0),
            "step {step}: hc_mean (hc_head)"
        );

        let final_norm = runner
            .trunk_hidden_col(step_tokens.len() - 1)
            .ok_or("missing final norm trunk col")?;
        let want_norm = dumps.get::<f32>(step, "result_norm", 0)?.0;
        assert_eq!(
            bits(final_norm),
            bits(&want_norm),
            "step {step}: final norm (result_norm)"
        );
        assert_eq!(
            find_stage(stages, StageId::FinalNorm)?,
            fork_fnv1a64_f32(&want_norm),
            "step {step}: StageId::FinalNorm"
        );
    }

    // 2. Verify all 3 golden prompts x 64 greedy tokens, 65 per-step logit FNV-1a digests, and
    //    the running `chain` digest (`opdump.cpp` steps `0..=64`).
    let golden = parse_golden()?;
    assert_eq!(golden.prompts.len(), 3);

    for (p_idx, gp) in golden.prompts.iter().enumerate() {
        runner.reset(&mut weights)?;
        assert_eq!((runner.router_ties(), runner.indexer_cut_ties()), (0, 0));
        let mut logits = runner.forward_columns(&mut weights, &gp.prompt)?.to_vec();
        assert_eq!(gp.generated.len(), 64);
        assert_eq!(gp.logits_fnv.len(), 65);
        let mut chain = FORK_FNV_BASIS;

        for (step, want_fnv) in gp.logits_fnv.iter().enumerate() {
            let step_fnv = fork_fnv1a64_f32(&logits);
            chain = fork_fnv1a64_update_f32(chain, &logits);
            let fnv_hex = format!("{step_fnv:016x}");
            assert_eq!(
                &fnv_hex, want_fnv,
                "prompt {p_idx} step {step} logit FNV mismatch"
            );
            let stages = runner.stage_digests();
            assert_eq!(
                &format!("{:016x}", find_stage(stages, StageId::Logits)?),
                want_fnv,
                "prompt {p_idx} step {step} StageId::Logits mismatch"
            );
            if let Some(&want_tok) = gp.generated.get(step) {
                let tok = greedy_argmax(&logits)?;
                assert_eq!(
                    tok, want_tok,
                    "prompt {p_idx} step {step} greedy token mismatch"
                );
                logits = runner.forward_columns(&mut weights, &[tok])?.to_vec();
            }
        }
        assert_eq!(
            format!("{chain:016x}"),
            gp.chain,
            "prompt {p_idx} chain FNV mismatch"
        );
        assert_eq!(runner.router_ties(), 0, "prompt {p_idx} router ties");
        assert_eq!(
            runner.indexer_cut_ties(),
            0,
            "prompt {p_idx} indexer cut ties"
        );
    }
    Ok(())
}

#[test]
fn k_column_prefill_is_bit_identical_to_one_token_at_a_time() -> TestResult {
    let mut weights = TinyGgufWeights::load()?;
    let golden = parse_golden()?;
    // 37 tokens from Prompt 2 crosses multiple 4-token pool closures and exceeds the 32-token
    // tiny indexer budget so both dense and sparse selection run inside multi-column chunks, while
    // staying `< 64` columns so MLA uses the per-query NEON accumulator on both paths.
    let seq = &golden.prompts[2].prompt[..37];

    let mut single = Glm5Runner::new_boxed(weights.config().clone(), 128, KvPrecision::F16)?;
    let mut single_last_logits = Vec::new();
    for (i, &tok) in seq.iter().enumerate() {
        let out = single.forward_prefill_chunk(&mut weights, &[tok], i + 1 == seq.len())?;
        if let Some(l) = out {
            single_last_logits = l.to_vec();
        }
    }
    let single_snap = single.capture_prefix_snapshot()?;

    for chunk_k in [2usize, 3, 4, 5, 17, 32, 37] {
        let mut batched = Glm5Runner::new_boxed(weights.config().clone(), 128, KvPrecision::F16)?;
        let chunks: Vec<&[u32]> = seq.chunks(chunk_k).collect();
        let mut batched_last_logits = Vec::new();
        for (ci, chunk) in chunks.iter().enumerate() {
            let is_last = ci + 1 == chunks.len();
            let out = batched.forward_prefill_chunk(&mut weights, chunk, is_last)?;
            if let Some(l) = out {
                batched_last_logits = l.to_vec();
            }
        }
        assert_eq!(
            bits(&batched_last_logits),
            bits(&single_last_logits),
            "K={chunk_k} prefill logits differed from 1-token-at-a-time"
        );
        let batched_snap = batched.capture_prefix_snapshot()?;
        assert_prefix_snapshots_bit_equal(&batched_snap, &single_snap);
    }
    Ok(())
}

/// Prefills `tokens` in chunks of `chunk` with `images` in place of the placeholders and returns
/// the last chunk's logits.
fn prefill_multimodal(
    runner: &mut Glm5Runner,
    weights: &mut TinyGgufWeights,
    tokens: &[u32],
    images: &mut ImageEmbeddingCursor<'_>,
    chunk: usize,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let mut logits = Vec::new();
    let chunks: Vec<&[u32]> = tokens.chunks(chunk).collect();
    for (ci, part) in chunks.iter().enumerate() {
        let last = ci + 1 == chunks.len();
        if let Some(l) = runner.forward_prefill_chunk_with_images(weights, part, images, last)? {
            logits = l.to_vec();
        }
    }
    Ok(logits)
}

#[test]
fn multimodal_prefill_places_projector_rows_and_is_chunk_invariant() -> TestResult {
    let mut weights = TinyGgufWeights::load()?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("mmproj.gguf");
    std::fs::write(&path, tiny_glm5v_mmproj_gguf()?)?;
    let mmproj = LoadedGlm5Mmproj::open(&path)?;
    mmproj.require_text_compatibility(weights.config())?;
    let hidden = weights.config().hidden();

    // Two images (16 and 20 rows) encoded back to back into one row buffer.
    let mut rows = Vec::new();
    let mut counts = Vec::new();
    for (w, h) in [(28, 28), (60, 40)] {
        let img = RgbImage::new(w, h, synthetic_rgb(w, h))?;
        let emb = encode_glm5_image(
            &mmproj.tower_weights(),
            &img,
            VisionAttnPrecision::F16Kv,
            &mut SequentialVisionOps::new(),
            &mut Glm5VisionScratch::new(),
        )?;
        counts.push(emb.len() / hidden);
        rows.extend_from_slice(&emb);
    }
    let img = GLM5_IMAGE_TOKEN_ID;
    let mut tokens = vec![3, 17, 29];
    tokens.extend(std::iter::repeat_n(img, counts[0]));
    tokens.extend([41, 5]);
    tokens.extend(std::iter::repeat_n(img, counts[1]));
    tokens.extend([77, 8, 100]);
    assert!(tokens.len() < 64);

    let mut whole = Glm5Runner::new_boxed(weights.config().clone(), 128, KvPrecision::F16)?;
    let mut cursor = ImageEmbeddingCursor::for_glm5(&rows, hidden)?;
    let want = prefill_multimodal(&mut whole, &mut weights, &tokens, &mut cursor, tokens.len())?;
    cursor.require_exhausted()?;
    let want_snap = whole.capture_prefix_snapshot()?;

    let mut chunked = Glm5Runner::new_boxed(weights.config().clone(), 128, KvPrecision::F16)?;
    let mut cursor = ImageEmbeddingCursor::for_glm5(&rows, hidden)?;
    let got = prefill_multimodal(&mut chunked, &mut weights, &tokens, &mut cursor, 3)?;
    cursor.require_exhausted()?;
    assert_eq!(bits(&got), bits(&want), "chunk size 3 against one chunk");
    assert_prefix_snapshots_bit_equal(&chunked.capture_prefix_snapshot()?, &want_snap);

    // The rows drive the result: the same prompt with the images swapped in order differs.
    let (first, second) = rows.split_at(counts[0] * hidden);
    let swapped_rows = [
        &second[..counts[0] * hidden],
        first,
        &second[counts[0] * hidden..],
    ]
    .concat();
    let mut swapped = Glm5Runner::new_boxed(weights.config().clone(), 128, KvPrecision::F16)?;
    let mut cursor = ImageEmbeddingCursor::for_glm5(&swapped_rows, hidden)?;
    let other = prefill_multimodal(&mut swapped, &mut weights, &tokens, &mut cursor, 7)?;
    assert_ne!(bits(&other), bits(&want));

    // A chunk with more placeholders than rows remain is refused without touching the sequence
    // or the cursor, and the prompt then finishes with the same logits.
    let mut runner = Glm5Runner::new_boxed(weights.config().clone(), 128, KvPrecision::F16)?;
    let short = &rows[..(counts[0] + counts[1] - 1) * hidden];
    let mut cursor = ImageEmbeddingCursor::for_glm5(short, hidden)?;
    let split = 3 + counts[0] + 2;
    prefill_multimodal(&mut runner, &mut weights, &tokens[..split], &mut cursor, 5)?;
    let before = runner.capture_prefix_snapshot()?;
    let err =
        runner.forward_prefill_chunk_with_images(&mut weights, &tokens[split..], &mut cursor, true);
    assert!(matches!(
        err,
        Err(Glm5RunnerError::ImageTokenCountMismatch { expected_tokens, actual_tokens })
            if expected_tokens == counts[0] + counts[1] - 1
                && actual_tokens == counts[0] + counts[1]
    ));
    assert_eq!(cursor.consumed_tokens(), counts[0]);
    assert_prefix_snapshots_bit_equal(&runner.capture_prefix_snapshot()?, &before);
    let mut cursor = ImageEmbeddingCursor::for_glm5(&rows, hidden)?;
    let mut fresh = Glm5Runner::new_boxed(weights.config().clone(), 128, KvPrecision::F16)?;
    prefill_multimodal(
        &mut fresh,
        &mut weights,
        &tokens[..split],
        &mut cursor,
        split,
    )?;
    assert!(cursor.require_exhausted().is_err());
    let resumed = prefill_multimodal(&mut fresh, &mut weights, &tokens[split..], &mut cursor, 4)?;
    cursor.require_exhausted()?;
    assert_eq!(bits(&resumed), bits(&want));
    Ok(())
}

fn generate_greedy_n(
    runner: &mut Glm5Runner,
    weights: &mut TinyGgufWeights,
    first_input: &[u32],
    count: usize,
) -> Result<(Vec<u32>, Vec<u64>), Box<dyn Error>> {
    let mut ids = Vec::with_capacity(count);
    let mut digests = Vec::with_capacity(count);
    let mut logits = runner.forward_columns(weights, first_input)?.to_vec();
    for step in 0..count {
        digests.push(fork_fnv1a64_f32(&logits));
        let next_tok = greedy_argmax(&logits)?;
        ids.push(next_tok);
        if step + 1 < count {
            logits = runner.forward_columns(weights, &[next_tok])?.to_vec();
        }
    }
    Ok((ids, digests))
}

fn check_snapshot_phase(n: usize) -> TestResult {
    let mut weights = TinyGgufWeights::load()?;
    let golden = parse_golden()?;
    let full_prompt = &golden.prompts[2].prompt;
    let prefix = &full_prompt[..n];
    let next_tok = full_prompt[n];

    // 1. Uninterrupted baseline: prefill `prefix`, then feed `next_tok` and generate 64 tokens.
    let mut baseline = Glm5Runner::new_boxed(weights.config().clone(), 256, KvPrecision::F16)?;
    let _ = baseline.forward_prefill_chunk(&mut weights, prefix, false)?;
    let (want_ids, want_digests) = generate_greedy_n(&mut baseline, &mut weights, &[next_tok], 64)?;

    // 2. In-place `Glm5TrunkSnapshot` rollback (`LayerCache` / `ModelRunner`):
    //    advance past `N` with divergent tokens across pool boundaries, restore to `N`,
    //    then generate 64 tokens.
    let mut rollback_runner =
        Glm5Runner::new_boxed(weights.config().clone(), 256, KvPrecision::F16)?;
    let _ = rollback_runner.forward_prefill_chunk(&mut weights, prefix, false)?;
    let mut trunk_snap = rollback_runner.allocate_trunk_snapshot()?;
    rollback_runner
        .cache()
        .capture_trunk_snapshot(&mut trunk_snap)?;
    let prefix_snap = rollback_runner.capture_prefix_snapshot()?;
    for dsa in prefix_snap.dsa_layers() {
        assert_eq!(dsa.tail_count, n % 4);
    }

    // Pollute state with 5 divergent tokens (closes at least one pool and mutates all KDA states).
    let _ = rollback_runner.forward_columns(&mut weights, &[1, 2, 3, 4, 5])?;
    assert_eq!(rollback_runner.trunk_position(), n + 5);
    rollback_runner.restore_trunk(&mut weights, &trunk_snap)?;
    assert_eq!(rollback_runner.trunk_position(), n);

    let (rb_ids, rb_digests) =
        generate_greedy_n(&mut rollback_runner, &mut weights, &[next_tok], 64)?;
    assert_eq!(
        rb_ids,
        want_ids,
        "N={n} (phase {}) trunk rollback token IDs",
        n % 4
    );
    assert_eq!(
        rb_digests,
        want_digests,
        "N={n} (phase {}) trunk rollback logit digests",
        n % 4
    );

    // 3. Cold-cache `Glm5PrefixSnapshot` restore into a brand-new `Glm5Runner`.
    let mut cold_runner = Glm5Runner::new_boxed(weights.config().clone(), 256, KvPrecision::F16)?;
    cold_runner.restore_prefix_snapshot(&mut weights, &prefix_snap)?;
    assert_eq!(cold_runner.trunk_position(), n);
    let (cold_ids, cold_digests) =
        generate_greedy_n(&mut cold_runner, &mut weights, &[next_tok], 64)?;
    assert_eq!(
        cold_ids,
        want_ids,
        "N={n} (phase {}) cold prefix restore token IDs",
        n % 4
    );
    assert_eq!(
        cold_digests,
        want_digests,
        "N={n} (phase {}) cold prefix restore logit digests",
        n % 4
    );

    // 4a. Canonical `Glm5PrefixSnapshot::new` accepts exact `N` and rejects `N - 1` misaligned
    //     KDA/DSA/open-tail buffers atomically.
    let rebuilt = Glm5PrefixSnapshot::new(
        weights.config(),
        n,
        prefix_snap.kda_layers().to_vec(),
        prefix_snap.dsa_layers().to_vec(),
    )?;
    assert_eq!(rebuilt, prefix_snap);
    assert_eq!(
        Glm5PrefixSnapshot::new(
            weights.config(),
            n - 1,
            prefix_snap.kda_layers().to_vec(),
            prefix_snap.dsa_layers().to_vec(),
        ),
        Err(Glm5RunnerError::InvalidSnapshot),
        "N={n}: misaligned N-1 prefix snapshot must be rejected"
    );

    // 4b. Deliberate `N - 1` scheduler-credit mismatch (`2609.15030` off-by-one: restoring
    //     N tokens of state while re-feeding token N-1, or restoring N-1 tokens of state while
    //     feeding token N) must diverge from the uninterrupted digest chain.
    let mut credit_off_runner =
        Glm5Runner::new_boxed(weights.config().clone(), 256, KvPrecision::F16)?;
    credit_off_runner.restore_prefix_snapshot(&mut weights, &prefix_snap)?;
    let (_, refeed_digests) = generate_greedy_n(
        &mut credit_off_runner,
        &mut weights,
        &[full_prompt[n - 1], next_tok],
        4,
    )?;
    assert_ne!(
        refeed_digests.as_slice(),
        &want_digests[..4],
        "N={n}: re-feeding token N-1 onto N-token snapshot must diverge"
    );

    let mut short_snap_runner =
        Glm5Runner::new_boxed(weights.config().clone(), 256, KvPrecision::F16)?;
    let _ = short_snap_runner.forward_prefill_chunk(&mut weights, &full_prompt[..n - 1], false)?;
    let snap_n_minus_1 = short_snap_runner.capture_prefix_snapshot()?;
    let mut restore_short = Glm5Runner::new_boxed(weights.config().clone(), 256, KvPrecision::F16)?;
    restore_short.restore_prefix_snapshot(&mut weights, &snap_n_minus_1)?;
    let (_, short_digests) = generate_greedy_n(&mut restore_short, &mut weights, &[next_tok], 4)?;
    assert_ne!(
        short_digests.as_slice(),
        &want_digests[..4],
        "N={n}: restoring N-1 snapshot and continuing at token N must diverge"
    );
    Ok(())
}

#[test]
fn snapshot_and_restore_at_pool_phase_0_equals_uninterrupted_and_n_minus_1_fails() -> TestResult {
    check_snapshot_phase(32)
}

#[test]
fn snapshot_and_restore_at_pool_phase_1_equals_uninterrupted_and_n_minus_1_fails() -> TestResult {
    check_snapshot_phase(33)
}

#[test]
fn snapshot_and_restore_at_pool_phase_2_equals_uninterrupted_and_n_minus_1_fails() -> TestResult {
    check_snapshot_phase(34)
}

#[test]
fn snapshot_and_restore_at_pool_phase_3_equals_uninterrupted_and_n_minus_1_fails() -> TestResult {
    check_snapshot_phase(35)
}
