//! NextN (`graph_mtp`, layer 45) parity tests against the reference fork's CPU op dumps
//! (`data/mtp/`) across prompt lengths 1 (pos-0 zero-hidden seed), 4 (closed k-pool boundary),
//! 5 (open tail after pool close), and 37 (9 closed pools + 1 open tail), each chained for 3
//! draft steps (`s = 0` from trunk `result_norm`, `s = 1, 2` from chained post-`shared_head_norm`
//! `h_nextn`).

mod common;

use std::error::Error;

use common::{Dumps, bits};

use fwe_core::attention::KvPrecision;
use fwe_core::digest::{FORK_FNV_BASIS, fork_fnv1a64_f32, fork_fnv1a64_update_f32};
use fwe_core::ggml_dot::{DotMatrix, DotWeight};
use fwe_core::ggml_ops::rms_norm;
use fwe_core::ggml_quant::{QuantType, dequantize_row};
use fwe_core::glm5::{Glm5Config, Glm5Ffn, Glm5Mixer, HC_MIX, McHyperConnection};
use fwe_core::glm5_ffn::{ExpertStack, Glm5Moe, Glm5Router, RoutedExperts, SwiGlu};
use fwe_core::glm5_indexer::IndexerWeights;
use fwe_core::glm5_mla::MlaWeights;
use fwe_core::kda::{KDA_CONV_KERNEL, KdaWeights};
use fwe_formats::gguf::GgufFile;
use fwe_glm5_fixture::{TINY_GGUF_FORK_FNV, fnv1a64, tiny_glm5_gguf};
use fwe_runtime::glm5_model::{
    Glm5FfnWeights, Glm5MatrixOps, Glm5MixerWeights, Glm5NextnWeights, Glm5Runner, Glm5RunnerError,
    Glm5TrunkLayerWeights, Glm5WeightProvider, SequentialMatrixOps,
};
use fwe_runtime::runner::{DraftHead, ModelRunner};
use fwe_runtime::stage_digest::{StageDigest, StageId};

type TestResult = Result<(), Box<dyn Error>>;

struct MtpGoldenPrompt {
    prompt: Vec<u32>,
    trunk_next: u32,
    drafted: Vec<u32>,
    mtp_logits_fnv: Vec<String>,
    chain: String,
}

fn parse_mtp_golden(json_text: &str) -> Result<Vec<MtpGoldenPrompt>, Box<dyn Error>> {
    let root: serde_json::Value = serde_json::from_str(json_text)?;
    let gguf_fnv = root
        .get("gguf_fnv1a64")
        .and_then(serde_json::Value::as_str)
        .ok_or("missing gguf_fnv1a64")?;
    assert_eq!(gguf_fnv, format!("{TINY_GGUF_FORK_FNV:016x}"));

    let ties = root
        .get("ties")
        .and_then(|t| t.get("found"))
        .and_then(serde_json::Value::as_array)
        .ok_or("missing ties.found")?;
    assert!(
        ties.is_empty(),
        "fixture MTP dump has unexpected ties: {ties:?}"
    );

    let arr = root
        .get("prompts")
        .and_then(serde_json::Value::as_array)
        .ok_or("missing prompts array")?;
    let mut out = Vec::with_capacity(arr.len());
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
        let trunk_next = u32::try_from(
            entry
                .get("trunk_next")
                .and_then(serde_json::Value::as_u64)
                .ok_or("missing trunk_next")?,
        )?;
        let mtp_logits_fnv = entry
            .get("mtp_logits_fnv")
            .and_then(serde_json::Value::as_array)
            .ok_or("missing mtp_logits_fnv")?
            .iter()
            .map(|v| Ok(v.as_str().ok_or("expected string")?.to_owned()))
            .collect::<Result<Vec<String>, Box<dyn Error>>>()?;
        let chain = entry
            .get("chain")
            .and_then(serde_json::Value::as_str)
            .ok_or("missing chain")?
            .to_owned();
        out.push(MtpGoldenPrompt {
            prompt: read_u32s("prompt")?,
            trunk_next,
            drafted: read_u32s("drafted")?,
            mtp_logits_fnv,
            chain,
        });
    }
    Ok(out)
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

struct OwnedDsa {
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
}

impl OwnedDsa {
    fn borrow(&self) -> (MlaWeights<'_>, IndexerWeights<'_>) {
        (
            MlaWeights {
                q_a: self.q_a.as_matrix(),
                q_a_norm: &self.q_a_norm,
                q_b: self.q_b.as_matrix(),
                kv_a: self.kv_a.as_matrix(),
                kv_a_norm: &self.kv_a_norm,
                k_b: self.k_b.as_matrix(),
                v_b: self.v_b.as_matrix(),
                out: self.output.as_matrix(),
            },
            IndexerWeights {
                q_b: self.idx_q_b.as_matrix(),
                k: self.idx_k.as_matrix(),
                k_norm: &self.idx_k_norm,
                k_norm_bias: &self.idx_k_norm_bias,
                proj: &self.idx_proj,
                gate: self.idx_gate.as_matrix(),
                ape: &self.idx_ape,
            },
        )
    }
}

struct OwnedMoe {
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
}

impl OwnedMoe {
    fn borrow<'a>(&'a self, config: &Glm5Config) -> Result<Glm5Moe<'a>, Glm5RunnerError> {
        let hidden = config.hidden();
        let exps = config.num_experts();
        let router = Glm5Router::new(
            &self.router_w,
            &self.router_b,
            hidden,
            config.experts_per_tok(),
            config.routed_scale(),
        )?;
        let routed = RoutedExperts::new(
            self.gate_exps.as_stack(exps)?,
            self.up_exps.as_stack(exps)?,
            self.down_exps.as_stack(exps)?,
            hidden,
            config.expert_ffn(),
            self.clamp_exp,
        )?;
        let shared = SwiGlu::new(
            self.gate_shexp.as_matrix(),
            self.up_shexp.as_matrix(),
            self.down_shexp.as_matrix(),
            hidden,
            config.shared_ffn(),
            self.clamp_shexp,
        )?;
        Ok(Glm5Moe::new(router, routed, shared)?)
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
    Dsa(OwnedDsa),
}

enum OwnedFfn {
    Dense {
        gate: OwnedDot,
        up: OwnedDot,
        down: OwnedDot,
        limit: f32,
    },
    Moe(OwnedMoe),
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

struct OwnedNextnLayer {
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: OwnedDot,
    attn_norm: Vec<f32>,
    dsa: OwnedDsa,
    ffn_norm: Vec<f32>,
    moe: OwnedMoe,
    shared_head_norm: Vec<f32>,
}

struct TinyMtpWeights {
    config: Glm5Config,
    embed_qtype: QuantType,
    embed_row_bytes: usize,
    embed_bytes: Vec<u8>,
    output_norm: Vec<f32>,
    lm_head: OwnedDot,
    layers: Vec<OwnedTrunkLayer>,
    nextn: OwnedNextnLayer,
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

fn read_dsa(
    gguf: &mut GgufFile,
    il: usize,
    config: &Glm5Config,
) -> Result<OwnedDsa, Box<dyn Error>> {
    let p = |s: &str| format!("blk.{il}.{s}");
    let hidden = config.hidden() as u64;
    let mla = config.mla();
    let idx = config.indexer();
    let d = idx.head_dim() as u64;
    Ok(OwnedDsa {
        q_a: read_dot(gguf, &p("attn_q_a.weight"))?,
        q_b: read_dot(gguf, &p("attn_q_b.weight"))?,
        kv_a: read_dot(gguf, &p("attn_kv_a_mqa.weight"))?,
        k_b: read_dot(gguf, &p("attn_k_b.weight"))?,
        v_b: read_dot(gguf, &p("attn_v_b.weight"))?,
        output: read_dot(gguf, &p("attn_output.weight"))?,
        q_a_norm: gguf.read_tensor_f32(&p("attn_q_a_norm.weight"), &[mla.q_rank() as u64])?,
        kv_a_norm: gguf.read_tensor_f32(&p("attn_kv_a_norm.weight"), &[mla.latent() as u64])?,
        idx_q_b: read_dot(gguf, &p("indexer.attn_q_b.weight"))?,
        idx_k: read_dot(gguf, &p("indexer.attn_k.weight"))?,
        idx_gate: read_dot(gguf, &p("indexer_compressor_gate.weight"))?,
        idx_k_norm: gguf.read_tensor_f32(&p("indexer.k_norm.weight"), &[d])?,
        idx_k_norm_bias: gguf.read_tensor_f32(&p("indexer.k_norm.bias"), &[d])?,
        idx_proj: gguf.read_tensor_f32(&p("indexer.proj.weight"), &[hidden, idx.heads() as u64])?,
        idx_ape: gguf
            .read_tensor_f32(&p("indexer_compressor_ape.weight"), &[d, idx.pool() as u64])?,
    })
}

fn read_moe(
    gguf: &mut GgufFile,
    il: usize,
    config: &Glm5Config,
) -> Result<OwnedMoe, Box<dyn Error>> {
    let p = |s: &str| format!("blk.{il}.{s}");
    let hidden = config.hidden() as u64;
    let exps = config.num_experts() as u64;
    Ok(OwnedMoe {
        router_w: gguf.read_tensor_f32(&p("ffn_gate_inp.weight"), &[hidden, exps])?,
        router_b: gguf.read_tensor_f32(&p("exp_probs_b.bias"), &[exps])?,
        gate_exps: read_dot(gguf, &p("ffn_gate_exps.weight"))?,
        up_exps: read_dot(gguf, &p("ffn_up_exps.weight"))?,
        down_exps: read_dot(gguf, &p("ffn_down_exps.weight"))?,
        gate_shexp: read_dot(gguf, &p("ffn_gate_shexp.weight"))?,
        up_shexp: read_dot(gguf, &p("ffn_up_shexp.weight"))?,
        down_shexp: read_dot(gguf, &p("ffn_down_shexp.weight"))?,
        clamp_exp: config.swiglu_clamp_exp(il).ok_or("missing clamp_exp")?,
        clamp_shexp: config.swiglu_clamp_shexp(il).ok_or("missing clamp_shexp")?,
    })
}

impl TinyMtpWeights {
    fn load() -> Result<Self, Box<dyn Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("tiny.gguf");
        let bytes = tiny_glm5_gguf()?;
        assert_eq!(fnv1a64(&bytes), TINY_GGUF_FORK_FNV);
        std::fs::write(&path, bytes)?;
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
                Glm5Mixer::Dsa => OwnedMixer::Dsa(read_dsa(&mut gguf, il, &config)?),
            };

            let ffn = match spec.ffn(il).ok_or("missing FFN kind")? {
                Glm5Ffn::Dense => OwnedFfn::Dense {
                    gate: read_dot(&mut gguf, &p("ffn_gate.weight"))?,
                    up: read_dot(&mut gguf, &p("ffn_up.weight"))?,
                    down: read_dot(&mut gguf, &p("ffn_down.weight"))?,
                    limit: config.swiglu_clamp_shexp(il).ok_or("missing clamp_shexp")?,
                },
                Glm5Ffn::Moe => OwnedFfn::Moe(read_moe(&mut gguf, il, &config)?),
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

        let il = num_layers;
        let p = |s: &str| format!("blk.{il}.{s}");
        let nextn = OwnedNextnLayer {
            enorm: gguf.read_tensor_f32(&p("nextn.enorm.weight"), &[hidden as u64])?,
            hnorm: gguf.read_tensor_f32(&p("nextn.hnorm.weight"), &[hidden as u64])?,
            eh_proj: read_dot(&mut gguf, &p("nextn.eh_proj.weight"))?,
            attn_norm: gguf.read_tensor_f32(&p("attn_norm.weight"), &[hidden as u64])?,
            dsa: read_dsa(&mut gguf, il, &config)?,
            ffn_norm: gguf.read_tensor_f32(&p("ffn_norm.weight"), &[hidden as u64])?,
            moe: read_moe(&mut gguf, il, &config)?,
            shared_head_norm: gguf
                .read_tensor_f32(&p("nextn.shared_head_norm.weight"), &[hidden as u64])?,
        };

        Ok(Self {
            config,
            embed_qtype,
            embed_row_bytes,
            embed_bytes,
            output_norm,
            lm_head,
            layers,
            nextn,
            ops: SequentialMatrixOps,
        })
    }
}

impl Glm5WeightProvider for TinyMtpWeights {
    fn config(&self) -> &Glm5Config {
        &self.config
    }

    fn embed_token(&self, token_id: u32, dst: &mut [f32]) -> Result<(), Glm5RunnerError> {
        let row = token_id as usize;
        if row >= self.config.vocab_size() {
            return Err(Glm5RunnerError::TokenOutOfVocabulary {
                token_id,
                vocab_size: self.config.vocab_size(),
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
            OwnedMixer::Dsa(dsa) => {
                let (mla, indexer) = dsa.borrow();
                Glm5MixerWeights::Dsa { mla, indexer }
            }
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
            OwnedFfn::Moe(moe) => Glm5FfnWeights::Moe(moe.borrow(&self.config)?),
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

    fn nextn_layer_and_ops(
        &mut self,
    ) -> Result<(Glm5NextnWeights<'_>, &mut dyn Glm5MatrixOps), Glm5RunnerError> {
        let (mla, indexer) = self.nextn.dsa.borrow();
        let moe = self.nextn.moe.borrow(&self.config)?;
        Ok((
            Glm5NextnWeights {
                enorm: &self.nextn.enorm,
                hnorm: &self.nextn.hnorm,
                eh_proj: self.nextn.eh_proj.as_matrix(),
                attn_norm: &self.nextn.attn_norm,
                mla,
                indexer,
                ffn_norm: &self.nextn.ffn_norm,
                moe,
                shared_head_norm: &self.nextn.shared_head_norm,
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
        Ok(self
            .lm_head
            .as_matrix()
            .mat_vec_with_scratch(hidden, xq_scratch, logits_out)?)
    }
}

fn greedy_argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate().skip(1) {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}

#[test]
fn nextn_mtp_stages_and_chained_draft_logits_match_fork_dumps_and_reject_mutants() -> TestResult {
    let dumps = Dumps::open("mtp")?;
    let golden_text = std::fs::read_to_string(dumps.dir().join("mtp_golden.json"))?;
    let prompts = parse_mtp_golden(&golden_text)?;
    assert_eq!(prompts.len(), 4);

    let mut weights = TinyMtpWeights::load()?;
    let cfg = weights.config().clone();
    let hidden = cfg.hidden();
    let mut runner = Glm5Runner::new_boxed(cfg.clone(), 256, KvPrecision::F16)?;
    runner.set_stage_digests_enabled(true);

    for (pi, gp) in prompts.iter().enumerate() {
        runner.reset(&mut weights)?;
        let n = gp.prompt.len();
        let trunk_logits = runner
            .forward_prefill_chunk(&mut weights, &gp.prompt, true)?
            .ok_or("missing last trunk logits")?;
        let trunk_next = greedy_argmax(trunk_logits);
        assert_eq!(
            trunk_next, gp.trunk_next,
            "prompt {pi}: trunk_next mismatch"
        );

        // Mutant A check on prompt 0: pre-`output_norm` `hc_mean` must NOT equal `mtp_hnorm-45`.
        if pi == 0 {
            let hc_mean = runner.last_hc_mean().ok_or("missing last_hc_mean")?;
            let mut wrong_hnorm = vec![0.0_f32; hidden];
            rms_norm(hc_mean, cfg.spec().rms_eps(), &mut wrong_hnorm)?;
            for (v, &w) in wrong_hnorm.iter_mut().zip(&weights.nextn.hnorm) {
                *v *= w;
            }
            let (want_hnorm, _) = dumps.get_prompt::<f32>(0, 0, "mtp_hnorm-45", 0)?;
            assert_ne!(
                bits(&wrong_hnorm),
                bits(&want_hnorm),
                "mutant feeding pre-output_norm hc_mean into hnorm survived"
            );
        }

        // Mutant B check on prompt 1 (`len == 4`, closed k-pool): omitting prior MTP KV/indexer
        // catch-up cells `0..3` is rejected at `pos == 3` (`MtpPositionMismatch`), and evaluating
        // `(trunk_next, h_3)` without cells `1..3` in the NextN MLA/indexer cache produces a
        // different `mtp_attn_out-45`.
        if pi == 1 {
            let mut unsynced = Glm5Runner::new_boxed(cfg.clone(), 256, KvPrecision::F16)?;
            let _ = unsynced.forward_prefill_chunk(&mut weights, &gp.prompt, true)?;
            assert!(matches!(
                unsynced.forward_mtp_draft_from_trunk_col(&mut weights, trunk_next, n - 1, 3),
                Err(Glm5RunnerError::MtpPositionMismatch {
                    expected: 0,
                    actual: 3,
                })
            ));
            let mut single_col = Glm5Runner::new_boxed(cfg.clone(), 256, KvPrecision::F16)?;
            let h_last = runner
                .trunk_hidden_col(n - 1)
                .ok_or("missing trunk hidden col")?
                .to_vec();
            let _ = single_col.forward_prefill_chunk(&mut weights, &[gp.prompt[0]], true)?;
            // Feed `gp.prompt[0]` as cell 0 auto-seed, then `(trunk_next, h_0)` without cells 1..3.
            let _ = single_col.forward_mtp_draft_from_trunk_col(&mut weights, trunk_next, 0, 0)?;
            let wrong_stages = single_col
                .last_mtp_stages()
                .ok_or("missing single_col stages")?;
            let (want_attn_out, _) = dumps.get_prompt::<f32>(1, 0, "mtp_attn_out-45", 0)?;
            assert_ne!(
                bits(wrong_stages.attn_out),
                bits(&want_attn_out),
                "mutant omitting NextN KV/indexer catch-up cells survived (h_last len={})",
                h_last.len()
            );
        }

        for c in 0..n.saturating_sub(1) {
            runner.sync_mtp_kv_from_trunk_col(&mut weights, gp.prompt[c + 1], c, c as u32)?;
        }

        let mut chain = FORK_FNV_BASIS;
        let mut prev_tok = trunk_next;
        assert_eq!(gp.drafted.len(), 3);
        assert_eq!(gp.mtp_logits_fnv.len(), 3);

        for s in 0..3usize {
            let pos_u32 = u32::try_from((n - 1) + s)?;
            let d_logits: Vec<f32> = if s == 0 {
                runner
                    .forward_mtp_draft_from_trunk_col(&mut weights, prev_tok, n - 1, pos_u32)?
                    .to_vec()
            } else {
                runner
                    .forward_mtp_draft_from_mtp_hidden(&mut weights, prev_tok, pos_u32)?
                    .to_vec()
            };

            let stages = runner.last_mtp_stages().ok_or("missing last_mtp_stages")?;
            for (label, got) in [
                ("mtp_tok_embd-45", stages.tok_embd),
                ("mtp_enorm-45", stages.enorm),
                ("mtp_hnorm-45", stages.hnorm),
                ("mtp_eh_proj-45", stages.eh_proj),
                ("mtp_attn_norm-45", stages.attn_norm),
                ("mtp_attn_out-45", stages.attn_out),
                ("mtp_ffn_inp-45", stages.ffn_inp),
                ("mtp_ffn_norm-45", stages.ffn_norm),
                ("mtp_ffn_out-45", stages.ffn_out),
                ("mtp_post_ffn-45", stages.post_ffn),
                ("mtp_shared_head_norm", stages.h_nextn),
                ("result_output", stages.logits),
            ] {
                let (want, _) = dumps.get_prompt::<f32>(pi, s, label, 0)?;
                assert_eq!(
                    bits(got),
                    bits(&want),
                    "prompt {pi} (len={n}) step {s} stage `{label}` mismatch"
                );
            }

            // Mutant C check on step 0 -> step 1: pre-`shared_head_norm` `post_ffn` must NOT equal
            // step 1's `mtp_hnorm-45`.
            if pi == 0 && s == 0 {
                let mut wrong_chain_hnorm = vec![0.0_f32; hidden];
                rms_norm(
                    stages.post_ffn,
                    cfg.spec().rms_eps(),
                    &mut wrong_chain_hnorm,
                )?;
                for (v, &w) in wrong_chain_hnorm.iter_mut().zip(&weights.nextn.hnorm) {
                    *v *= w;
                }
                let (want_s1_hnorm, _) = dumps.get_prompt::<f32>(0, 1, "mtp_hnorm-45", 0)?;
                assert_ne!(
                    bits(&wrong_chain_hnorm),
                    bits(&want_s1_hnorm),
                    "mutant chaining pre-shared_head_norm post_ffn into step 1 hnorm survived"
                );
            }

            let step_fnv = fork_fnv1a64_f32(&d_logits);
            chain = fork_fnv1a64_update_f32(chain, &d_logits);
            assert_eq!(
                format!("{step_fnv:016x}"),
                gp.mtp_logits_fnv[s],
                "prompt {pi} step {s}: mtp_logits_fnv mismatch"
            );
            assert_eq!(
                runner.stage_digests(),
                &[(StageId::MtpLogits, step_fnv)],
                "prompt {pi} step {s}: StageId::MtpLogits mismatch"
            );

            let chosen = greedy_argmax(&d_logits);
            assert_eq!(
                chosen, gp.drafted[s],
                "prompt {pi} step {s}: drafted token mismatch"
            );
            prev_tok = chosen;
        }

        assert_eq!(
            format!("{chain:016x}"),
            gp.chain,
            "prompt {pi}: 3-step MTP chain digest mismatch"
        );
        assert_eq!(runner.selection_ties(), (0, 0));
        assert_eq!(runner.mtp_selection_ties(), (0, 0));
    }
    Ok(())
}
