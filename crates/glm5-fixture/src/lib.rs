//! A tiny GLM-5.3-Flash (`glm5-next`) GGUF, generated deterministically, and the llama.cpp
//! fork's reference golds for it.
//!
//! The model keeps every structural fact of the real checkpoint (`docs/spec/glm-5.3-flash/SPEC.md`
//! §2, §3): 45 trunk layers plus one NextN layer, KDA at every index with `i % 4 != 3`, nope-MLA
//! with a k-pool indexer at the others, three dense FFN layers, a sigmoid-routed MoE with one
//! shared expert, four mHC streams, the same tensor names and metadata keys as the production
//! `UD-Q4_K_XL` file, and the same storage type per tensor role (F32 islands, Q8_0 elsewhere).
//! Only the widths shrink. The routed experts cycle through every quantisation type that occurs in
//! the production GGUFs (Q4_K, Q5_K, Q6_K from the Q4 file; IQ2_XS, IQ3_XXS, IQ4_XS, Q2_K, Q3_K
//! from the Q2 file), so one fixture exercises every decoder on the parity path.
//!
//! Quantised tensors are random block bytes with their scale fields set so that each matrix has a
//! root-mean-square of about `1 / sqrt(fan_in)`; any bit pattern is a valid block for these types.
//! F32 tensors are uniform in role-specific ranges. Generation uses only a seeded SplitMix64, so the
//! bytes are identical on every machine; [`TINY_GGUF_FORK_FNV`] pins them.
//!
//! The indexer top-k is 32 tokens (8 pools of 4) instead of 2048, so sparse selection starts at
//! 33 tokens; every rule that depends on the top-k (dense below it, tail at `n % 4`, a token that
//! can miss its own pool) is exercised at `top_k - 1`, `top_k`, `top_k + 1` and `4 * top_k + {0..3}`
//! tokens instead of 2047, 2048, 2049 and 8192 + {0..3}.

use fwe_core::quant::f32_to_f16;
use fwe_formats::gguf::{GgmlType, GgufError};
use fwe_formats::gguf_writer::{GgufKv, GgufTensorData, write_gguf};

/// Shape of the tiny model. The real values are in the comments.
pub mod shape {
    /// Hidden size (4096).
    pub const N_EMBD: u64 = 256;
    /// Vocabulary rows (154880).
    pub const N_VOCAB: u64 = 512;
    /// Trunk layers (45, unchanged).
    pub const N_LAYER: u64 = 45;
    /// NextN layers (1, unchanged).
    pub const N_NEXTN: u64 = 1;
    /// Attention heads of both KDA and MLA (64).
    pub const N_HEAD: u64 = 2;
    /// KDA head dimension (128, unchanged).
    pub const KDA_HEAD_DIM: u64 = 128;
    /// KDA short-conv kernel (4, unchanged).
    pub const CONV_KERNEL: u64 = 4;
    /// MLA query low rank (1536).
    pub const Q_LORA_RANK: u64 = 64;
    /// MLA latent width cached per token (512).
    pub const KV_LORA_RANK: u64 = 64;
    /// MLA per-head key width, all nope (256).
    pub const KEY_LENGTH_MLA: u64 = 64;
    /// MLA per-head value width (256).
    pub const VALUE_LENGTH_MLA: u64 = 64;
    /// Indexer heads (32).
    pub const INDEXER_HEADS: u64 = 16;
    /// Indexer head dimension (128).
    pub const INDEXER_HEAD_DIM: u64 = 32;
    /// Indexer token budget (2048).
    pub const INDEXER_TOP_K: u64 = 32;
    /// Tokens per indexer pool (4, unchanged).
    pub const INDEXER_KPOOL: u64 = 4;
    /// mHC streams (4, unchanged).
    pub const HC_MULT: u64 = 4;
    /// Dense FFN width of layers 0 to 2 (12288).
    pub const N_FF: u64 = 512;
    /// Routed and shared expert width (2048).
    pub const N_FF_EXP: u64 = 256;
    /// Routed experts (288).
    pub const N_EXPERT: u64 = 16;
    /// Experts per token (8, unchanged).
    pub const N_EXPERT_USED: u64 = 8;
    /// Leading dense layers (3, unchanged).
    pub const N_DENSE_LEAD: u64 = 3;
}

/// [`fnv1a64`] (FNV-1a 64 with the fork's offset basis, so a standard FNV-1a tool gives another
/// value) of the bytes [`tiny_glm5_gguf`] returns. The fork's golds are only valid for these bytes.
pub const TINY_GGUF_FORK_FNV: u64 = 0x8841_dc22_4246_4e0b;

/// The fork commit the golds come from (`docs/spec/glm-5.3-flash/README.md`).
pub const FORK_COMMIT: &str = "028082ef8";

/// Seed of the generator.
pub const SEED: u64 = 0x676c_6d35_7469_6e79;

/// The fork's golds for the tiny GGUF (`tools/glm5-ref/README.md` says how they are made).
pub const GOLDEN_JSON: &str = include_str!("../data/golden.json");

/// Token id of `<|endoftext|>` in the tiny vocabulary (154820 in the real one).
pub const EOS_TOKEN: u32 = 480;

/// Offset basis of the fork's `LLAMA_LOGITS_FNV` digest (`src/llama-context.cpp`). It is
/// `1469598103934665603`, one decimal digit short of the standard FNV-1a 64 basis
/// `14695981039346656037`; the golds use the fork's value so they compare with its logs.
pub const FORK_FNV_BASIS: u64 = 1_469_598_103_934_665_603;

/// FNV-1a 64 with the fork's offset basis: the digest of every logits row and file in the golds.
#[must_use]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(FORK_FNV_BASIS, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// `true` for the layers whose token mixer is KDA; the others are nope-MLA with the indexer.
#[must_use]
pub const fn is_kda_layer(il: u64) -> bool {
    il < shape::N_LAYER && il % 4 != 3
}

/// The routed experts' (gate and up, down) storage types of MoE layer `il`.
#[must_use]
pub const fn expert_types(il: u64) -> (GgmlType, GgmlType) {
    const CYCLE: [(GgmlType, GgmlType); 5] = [
        (GgmlType::Q4K, GgmlType::Q5K),
        (GgmlType::Q5K, GgmlType::Q6K),
        (GgmlType::Iq2Xs, GgmlType::Iq3Xxs),
        (GgmlType::Iq3Xxs, GgmlType::Iq4Xs),
        (GgmlType::Q2K, GgmlType::Q3K),
    ];
    CYCLE[((il - shape::N_DENSE_LEAD) % 5) as usize]
}

/// Builds the tiny GGUF in memory.
pub fn tiny_glm5_gguf() -> Result<Vec<u8>, GgufError> {
    let vocab = Vocab::new();
    let mut rng = Generator::new(SEED);
    let tensors = build_tensors(&mut rng)?;
    let data: Vec<GgufTensorData<'_>> = tensors
        .iter()
        .map(|t| GgufTensorData {
            name: &t.name,
            dims: &t.dims,
            ggml_type: t.ggml_type,
            payload: &t.payload,
        })
        .collect();

    let n_all = (shape::N_LAYER + shape::N_NEXTN) as usize;
    let head_count_kv: Vec<u32> = (0..n_all as u64)
        .map(|il| u32::from(!is_kda_layer(il)))
        .collect();
    let clamp = vec![10.0f32; n_all];
    let token_refs: Vec<&str> = vocab.tokens.iter().map(String::as_str).collect();
    let merge_refs: Vec<&str> = vocab.merges.iter().map(String::as_str).collect();
    let a = "glm5-next";
    let k = |s: &str| format!("{a}.{s}");
    let keys: Vec<String> = [
        "block_count",
        "context_length",
        "embedding_length",
        "feed_forward_length",
        "attention.head_count",
        "attention.layer_norm_rms_epsilon",
        "expert_count",
        "expert_used_count",
        "expert_group_count",
        "expert_group_used_count",
        "expert_gating_func",
        "vocab_size",
        "attention.head_count_kv",
        "attention.q_lora_rank",
        "attention.kv_lora_rank",
        "rope.dimension_count",
        "attention.key_length",
        "attention.value_length",
        "attention.key_length_mla",
        "attention.value_length_mla",
        "attention.layer_norm_epsilon",
        "ssm.conv_kernel",
        "kda.head_dim",
        "kda.gate_lower_bound",
        "attention.indexer.head_count",
        "attention.indexer.key_length",
        "attention.indexer.top_k",
        "attention.indexer.kpool",
        "hyper_connection.count",
        "hyper_connection.sinkhorn_iterations",
        "hyper_connection.epsilon",
        "expert_feed_forward_length",
        "expert_shared_feed_forward_length",
        "expert_shared_count",
        "leading_dense_block_count",
        "expert_weights_scale",
        "expert_weights_norm",
        "swiglu_clamp_exp",
        "swiglu_clamp_shexp",
        "nextn_predict_layers",
        "attention.indexer.index_share_mtp",
    ]
    .iter()
    .map(|s| k(s))
    .collect();
    let u = |v: u64| u32::try_from(v).map_err(|_| GgufError::SizeOverflow);
    let kvs = [
        GgufKv::Str("general.architecture", a),
        GgufKv::Str("general.type", "model"),
        GgufKv::Str("general.name", "tiny glm5-next fixture"),
        GgufKv::U32("general.quantization_version", 2),
        GgufKv::U32("general.file_type", 15),
        GgufKv::U32(&keys[0], u(shape::N_LAYER + shape::N_NEXTN)?),
        GgufKv::U32(&keys[1], 1_048_576),
        GgufKv::U32(&keys[2], u(shape::N_EMBD)?),
        GgufKv::U32(&keys[3], u(shape::N_FF)?),
        GgufKv::U32(&keys[4], u(shape::N_HEAD)?),
        GgufKv::F32(&keys[5], 1e-5),
        GgufKv::U32(&keys[6], u(shape::N_EXPERT)?),
        GgufKv::U32(&keys[7], u(shape::N_EXPERT_USED)?),
        GgufKv::U32(&keys[8], 1),
        GgufKv::U32(&keys[9], 1),
        GgufKv::U32(&keys[10], 2),
        GgufKv::U32(&keys[11], u(shape::N_VOCAB)?),
        GgufKv::U32Array(&keys[12], &head_count_kv),
        GgufKv::U32(&keys[13], u(shape::Q_LORA_RANK)?),
        GgufKv::U32(&keys[14], u(shape::KV_LORA_RANK)?),
        GgufKv::U32(&keys[15], 0),
        GgufKv::U32(&keys[16], u(shape::KV_LORA_RANK)?),
        GgufKv::U32(&keys[17], u(shape::KV_LORA_RANK)?),
        GgufKv::U32(&keys[18], u(shape::KEY_LENGTH_MLA)?),
        GgufKv::U32(&keys[19], u(shape::VALUE_LENGTH_MLA)?),
        GgufKv::F32(&keys[20], 1e-6),
        GgufKv::U32(&keys[21], u(shape::CONV_KERNEL)?),
        GgufKv::U32(&keys[22], u(shape::KDA_HEAD_DIM)?),
        GgufKv::F32(&keys[23], -5.0),
        GgufKv::U32(&keys[24], u(shape::INDEXER_HEADS)?),
        GgufKv::U32(&keys[25], u(shape::INDEXER_HEAD_DIM)?),
        GgufKv::U32(&keys[26], u(shape::INDEXER_TOP_K)?),
        GgufKv::U32(&keys[27], u(shape::INDEXER_KPOOL)?),
        GgufKv::U32(&keys[28], u(shape::HC_MULT)?),
        GgufKv::U32(&keys[29], 20),
        GgufKv::F32(&keys[30], 1e-6),
        GgufKv::U32(&keys[31], u(shape::N_FF_EXP)?),
        GgufKv::U32(&keys[32], u(shape::N_FF_EXP)?),
        GgufKv::U32(&keys[33], 1),
        GgufKv::U32(&keys[34], u(shape::N_DENSE_LEAD)?),
        GgufKv::F32(&keys[35], 2.5),
        GgufKv::Bool(&keys[36], true),
        GgufKv::F32Array(&keys[37], &clamp),
        GgufKv::F32Array(&keys[38], &clamp),
        GgufKv::U32(&keys[39], u(shape::N_NEXTN)?),
        GgufKv::Bool(&keys[40], true),
        GgufKv::Str("tokenizer.ggml.model", "gpt2"),
        GgufKv::Str("tokenizer.ggml.pre", "glm4"),
        GgufKv::StrArray("tokenizer.ggml.tokens", &token_refs),
        GgufKv::I32Array("tokenizer.ggml.token_type", &vocab.types),
        GgufKv::StrArray("tokenizer.ggml.merges", &merge_refs),
        GgufKv::U32("tokenizer.ggml.eos_token_id", EOS_TOKEN),
        GgufKv::U32("tokenizer.ggml.padding_token_id", EOS_TOKEN),
        GgufKv::U32("tokenizer.ggml.bos_token_id", EOS_TOKEN + 2),
        GgufKv::U32("tokenizer.ggml.eot_token_id", EOS_TOKEN + 7),
        GgufKv::U32("tokenizer.ggml.unknown_token_id", EOS_TOKEN),
        GgufKv::U32("tokenizer.ggml.eom_token_id", EOS_TOKEN + 9),
    ];
    let mut out = Vec::new();
    write_gguf(&mut out, &kvs, &data)?;
    Ok(out)
}

struct OwnedTensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    payload: Vec<u8>,
}

/// How an F32 tensor's values are drawn.
#[derive(Clone, Copy)]
enum F32Fill {
    /// Uniform in `[lo, hi)`.
    Uniform(f32, f32),
    /// Uniform in `[-2.25, -0.25)`: the fork's `ssm_a = -exp(A_log)` is negative. Drawn without
    /// `exp` so the bytes do not depend on the platform's libm.
    NegativeDecayRate,
    /// Uniform with root-mean-square `1 / sqrt(dims[0])`.
    FanIn,
}

fn build_tensors(rng: &mut Generator) -> Result<Vec<OwnedTensor>, GgufError> {
    use shape::*;
    let mut t = Vec::new();
    let f32t = |t: &mut Vec<OwnedTensor>,
                rng: &mut Generator,
                name: String,
                dims: &[u64],
                fill: F32Fill| {
        t.push(rng.f32_tensor(name, dims, fill));
    };
    let q8 = GgmlType::Q8_0;
    t.push(rng.quant_tensor("token_embd.weight".into(), &[N_EMBD, N_VOCAB], q8, 1.0)?);
    f32t(
        &mut t,
        rng,
        "output_norm.weight".into(),
        &[N_EMBD],
        F32Fill::Uniform(0.75, 1.25),
    );
    t.push(rng.quant_tensor_fan_in("output.weight".into(), &[N_EMBD, N_VOCAB], q8)?);

    let hc_mix = (2 + HC_MULT) * HC_MULT;
    let d_inner = N_HEAD * KDA_HEAD_DIM;
    for il in 0..N_LAYER + N_NEXTN {
        let p = |s: &str| format!("blk.{il}.{s}");
        f32t(
            &mut t,
            rng,
            p("attn_norm.weight"),
            &[N_EMBD],
            F32Fill::Uniform(0.75, 1.25),
        );
        f32t(
            &mut t,
            rng,
            p("ffn_norm.weight"),
            &[N_EMBD],
            F32Fill::Uniform(0.75, 1.25),
        );
        if il < N_LAYER {
            for hc in ["hc_attn", "hc_ffn"] {
                t.push(rng.quant_tensor_fan_in(
                    p(&format!("{hc}_fn.weight")),
                    &[HC_MULT * N_EMBD, hc_mix],
                    q8,
                )?);
                f32t(
                    &mut t,
                    rng,
                    p(&format!("{hc}_base.weight")),
                    &[hc_mix],
                    F32Fill::Uniform(-1.0, 1.0),
                );
                f32t(
                    &mut t,
                    rng,
                    p(&format!("{hc}_scale.weight")),
                    &[3],
                    F32Fill::Uniform(0.5, 1.5),
                );
            }
        }
        if is_kda_layer(il) {
            for x in ["q", "k", "v"] {
                t.push(rng.quant_tensor_fan_in(
                    p(&format!("attn_{x}.weight")),
                    &[N_EMBD, d_inner],
                    q8,
                )?);
                f32t(
                    &mut t,
                    rng,
                    p(&format!("ssm_conv1d_{x}.weight")),
                    &[CONV_KERNEL, 1, d_inner],
                    F32Fill::Uniform(-0.5, 0.5),
                );
            }
            t.push(rng.quant_tensor_fan_in(p("ssm_f_a.weight"), &[N_EMBD, KDA_HEAD_DIM], q8)?);
            t.push(rng.quant_tensor_fan_in(p("ssm_f_b.weight"), &[KDA_HEAD_DIM, d_inner], q8)?);
            t.push(rng.quant_tensor_fan_in(p("ssm_beta.weight"), &[N_EMBD, N_HEAD], q8)?);
            f32t(
                &mut t,
                rng,
                p("ssm_a"),
                &[N_HEAD],
                F32Fill::NegativeDecayRate,
            );
            f32t(
                &mut t,
                rng,
                p("ssm_dt.bias"),
                &[d_inner],
                F32Fill::Uniform(-1.0, 1.0),
            );
            t.push(rng.quant_tensor_fan_in(p("ssm_g_a.weight"), &[N_EMBD, KDA_HEAD_DIM], q8)?);
            t.push(rng.quant_tensor_fan_in(p("ssm_g_b.weight"), &[KDA_HEAD_DIM, d_inner], q8)?);
            f32t(
                &mut t,
                rng,
                p("ssm_norm.weight"),
                &[KDA_HEAD_DIM],
                F32Fill::Uniform(0.75, 1.25),
            );
            t.push(rng.quant_tensor_fan_in(p("attn_output.weight"), &[d_inner, N_EMBD], q8)?);
        } else {
            t.push(rng.quant_tensor_fan_in(p("attn_q_a.weight"), &[N_EMBD, Q_LORA_RANK], q8)?);
            f32t(
                &mut t,
                rng,
                p("attn_q_a_norm.weight"),
                &[Q_LORA_RANK],
                F32Fill::Uniform(0.75, 1.25),
            );
            t.push(rng.quant_tensor_fan_in(
                p("attn_q_b.weight"),
                &[Q_LORA_RANK, N_HEAD * KEY_LENGTH_MLA],
                q8,
            )?);
            t.push(rng.quant_tensor_fan_in(
                p("attn_kv_a_mqa.weight"),
                &[N_EMBD, KV_LORA_RANK],
                q8,
            )?);
            f32t(
                &mut t,
                rng,
                p("attn_kv_a_norm.weight"),
                &[KV_LORA_RANK],
                F32Fill::Uniform(0.75, 1.25),
            );
            t.push(rng.quant_tensor_fan_in(
                p("attn_k_b.weight"),
                &[KEY_LENGTH_MLA, KV_LORA_RANK, N_HEAD],
                q8,
            )?);
            t.push(rng.quant_tensor_fan_in(
                p("attn_v_b.weight"),
                &[KV_LORA_RANK, VALUE_LENGTH_MLA, N_HEAD],
                q8,
            )?);
            t.push(rng.quant_tensor_fan_in(
                p("attn_output.weight"),
                &[N_HEAD * VALUE_LENGTH_MLA, N_EMBD],
                q8,
            )?);
            f32t(
                &mut t,
                rng,
                p("indexer.k_norm.weight"),
                &[INDEXER_HEAD_DIM],
                F32Fill::Uniform(0.75, 1.25),
            );
            f32t(
                &mut t,
                rng,
                p("indexer.k_norm.bias"),
                &[INDEXER_HEAD_DIM],
                F32Fill::Uniform(-0.1, 0.1),
            );
            f32t(
                &mut t,
                rng,
                p("indexer.proj.weight"),
                &[N_EMBD, INDEXER_HEADS],
                F32Fill::FanIn,
            );
            t.push(rng.quant_tensor_fan_in(
                p("indexer.attn_k.weight"),
                &[N_EMBD, INDEXER_HEAD_DIM],
                q8,
            )?);
            t.push(rng.quant_tensor_fan_in(
                p("indexer.attn_q_b.weight"),
                &[Q_LORA_RANK, INDEXER_HEADS * INDEXER_HEAD_DIM],
                q8,
            )?);
            t.push(rng.quant_tensor_fan_in(
                p("indexer_compressor_gate.weight"),
                &[N_EMBD, INDEXER_HEAD_DIM],
                q8,
            )?);
            f32t(
                &mut t,
                rng,
                p("indexer_compressor_ape.weight"),
                &[INDEXER_HEAD_DIM, INDEXER_KPOOL],
                F32Fill::Uniform(-1.0, 1.0),
            );
        }
        if il < N_DENSE_LEAD {
            t.push(rng.quant_tensor_fan_in(p("ffn_gate.weight"), &[N_EMBD, N_FF], q8)?);
            t.push(rng.quant_tensor_fan_in(p("ffn_up.weight"), &[N_EMBD, N_FF], q8)?);
            t.push(rng.quant_tensor_fan_in(p("ffn_down.weight"), &[N_FF, N_EMBD], q8)?);
        } else {
            f32t(
                &mut t,
                rng,
                p("ffn_gate_inp.weight"),
                &[N_EMBD, N_EXPERT],
                F32Fill::FanIn,
            );
            f32t(
                &mut t,
                rng,
                p("exp_probs_b.bias"),
                &[N_EXPERT],
                F32Fill::Uniform(-0.05, 0.05),
            );
            let (gate_up, down) = expert_types(il);
            t.push(rng.quant_tensor_fan_in(
                p("ffn_gate_exps.weight"),
                &[N_EMBD, N_FF_EXP, N_EXPERT],
                gate_up,
            )?);
            t.push(rng.quant_tensor_fan_in(
                p("ffn_up_exps.weight"),
                &[N_EMBD, N_FF_EXP, N_EXPERT],
                gate_up,
            )?);
            t.push(rng.quant_tensor_fan_in(
                p("ffn_down_exps.weight"),
                &[N_FF_EXP, N_EMBD, N_EXPERT],
                down,
            )?);
            t.push(rng.quant_tensor_fan_in(p("ffn_gate_shexp.weight"), &[N_EMBD, N_FF_EXP], q8)?);
            t.push(rng.quant_tensor_fan_in(p("ffn_up_shexp.weight"), &[N_EMBD, N_FF_EXP], q8)?);
            t.push(rng.quant_tensor_fan_in(p("ffn_down_shexp.weight"), &[N_FF_EXP, N_EMBD], q8)?);
        }
        if il >= N_LAYER {
            t.push(rng.quant_tensor_fan_in(
                p("nextn.eh_proj.weight"),
                &[2 * N_EMBD, N_EMBD],
                q8,
            )?);
            for n in ["enorm", "hnorm", "shared_head_norm"] {
                f32t(
                    &mut t,
                    rng,
                    p(&format!("nextn.{n}.weight")),
                    &[N_EMBD],
                    F32Fill::Uniform(0.75, 1.25),
                );
            }
        }
    }
    Ok(t)
}

/// Byte layout facts of one quantisation block, for writing random blocks with chosen scales.
struct BlockScale {
    /// Byte offset of the f16 super-block scale `d`.
    d_at: usize,
    /// Byte offset of the f16 `dmin`, for the types with a per-sub-block minimum.
    dmin_at: Option<usize>,
    /// `dmin / d` that makes the expected weight zero: the mean of the unsigned code.
    dmin_ratio: f32,
    /// Root-mean-square of the decoded weights of uniformly random blocks with `d = 1` and
    /// `dmin = dmin_ratio`, measured once with the fork's `gguf-py` dequantisers over 4096 blocks.
    code_rms: f32,
}

const fn block_scale(ty: GgmlType) -> Option<BlockScale> {
    let (d_at, dmin_at, dmin_ratio, code_rms) = match ty {
        GgmlType::Q8_0 => (0, None, 0.0, 73.87),
        GgmlType::Q2K => (80, Some(82), 1.5, 13.90),
        GgmlType::Q3K => (108, None, 0.0, 43.38),
        GgmlType::Q4K => (0, Some(2), 7.5, 258.4),
        GgmlType::Q5K => (0, Some(2), 15.5, 529.7),
        GgmlType::Q6K => (208, None, 0.0, 1364.9),
        GgmlType::Iq2Xs => (0, None, 0.0, 55.99),
        GgmlType::Iq3Xxs => (0, None, 0.0, 142.6),
        GgmlType::Iq4Xs => (0, None, 0.0, 1243.0),
        _ => return None,
    };
    Some(BlockScale {
        d_at,
        dmin_at,
        dmin_ratio,
        code_rms,
    })
}

/// SplitMix64: tiny, seedable and the same on every platform.
struct Generator {
    state: u64,
}

impl Generator {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)` with 24 random bits, exact in f32.
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / 16_777_216.0)
    }

    fn f32_tensor(&mut self, name: String, dims: &[u64], fill: F32Fill) -> OwnedTensor {
        let n: u64 = dims.iter().product();
        let half_width = (3.0 / dims[0] as f32).sqrt();
        let payload = (0..n)
            .flat_map(|_| {
                let u = self.unit();
                let v = match fill {
                    F32Fill::Uniform(lo, hi) => lo + (hi - lo) * u,
                    F32Fill::NegativeDecayRate => -0.25 - 2.0 * u,
                    F32Fill::FanIn => half_width * (2.0 * u - 1.0),
                };
                v.to_le_bytes()
            })
            .collect();
        OwnedTensor {
            name,
            dims: dims.to_vec(),
            ggml_type: GgmlType::F32,
            payload,
        }
    }

    fn quant_tensor_fan_in(
        &mut self,
        name: String,
        dims: &[u64],
        ty: GgmlType,
    ) -> Result<OwnedTensor, GgufError> {
        let rms = 1.0 / (dims[0] as f32).sqrt();
        self.quant_tensor(name, dims, ty, rms)
    }

    fn quant_tensor(
        &mut self,
        name: String,
        dims: &[u64],
        ty: GgmlType,
        rms: f32,
    ) -> Result<OwnedTensor, GgufError> {
        let scale = block_scale(ty).ok_or(GgufError::UnsupportedGgmlType(ty.raw()))?;
        let len =
            usize::try_from(ty.tensor_byte_len(dims)?).map_err(|_| GgufError::SizeOverflow)?;
        let (_, block_bytes) = ty.block_layout();
        let block_bytes = block_bytes as usize;
        let d = f32_to_f16(rms / scale.code_rms).to_le_bytes();
        let dmin = f32_to_f16(rms / scale.code_rms * scale.dmin_ratio).to_le_bytes();
        let mut payload = vec![0u8; len];
        for chunk in payload.chunks_mut(8) {
            let bits = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&bits[..chunk.len()]);
        }
        for block in payload.chunks_exact_mut(block_bytes) {
            block[scale.d_at..scale.d_at + 2].copy_from_slice(&d);
            if let Some(at) = scale.dmin_at {
                block[at..at + 2].copy_from_slice(&dmin);
            }
        }
        Ok(OwnedTensor {
            name,
            dims: dims.to_vec(),
            ggml_type: ty,
            payload,
        })
    }
}

/// The tiny vocabulary: the 256 GPT-2 byte symbols, 224 two-letter merges, then 32 special
/// tokens in the real vocabulary's order (`<|endoftext|>` first, as at 154820).
struct Vocab {
    tokens: Vec<String>,
    types: Vec<i32>,
    merges: Vec<String>,
}

impl Vocab {
    const SPECIAL: [&'static str; 32] = [
        "<|endoftext|>",
        "[MASK]",
        "[gMASK]",
        "[sMASK]",
        "<sop>",
        "<eop>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|observation|>",
        "<|begin_of_image|>",
        "<|end_of_image|>",
        "<|begin_of_video|>",
        "<|end_of_video|>",
        "<|begin_of_audio|>",
        "<|end_of_audio|>",
        "<|begin_of_transcription|>",
        "<|end_of_transcription|>",
        "<|code_prefix|>",
        "<|code_middle|>",
        "<|code_suffix|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<arg_key>",
        "</arg_key>",
        "<arg_value>",
        "</arg_value>",
        "/nothink",
    ];
    /// The first 18 specials are control tokens in the real vocabulary; the rest are user-defined.
    const N_CONTROL: usize = 18;

    fn new() -> Self {
        let mut tokens: Vec<String> = (0u8..=255).map(|b| byte_symbol(b).to_string()).collect();
        let mut types = vec![1i32; 256];
        let mut merges = Vec::new();
        const LETTERS: &[u8; 16] = b"etaoinshrdlucmfw";
        'outer: for &a in LETTERS {
            for &b in LETTERS {
                if merges.len() == 224 {
                    break 'outer;
                }
                merges.push(format!("{} {}", a as char, b as char));
                tokens.push(format!("{}{}", a as char, b as char));
                types.push(1);
            }
        }
        for (i, s) in Self::SPECIAL.iter().enumerate() {
            tokens.push((*s).to_owned());
            types.push(if i < Self::N_CONTROL { 3 } else { 4 });
        }
        Self {
            tokens,
            types,
            merges,
        }
    }
}

/// [`fnv1a64`] of the bytes [`glm4_tokenizer_gguf`] returns, pinning `data/tokenizer/fixture_ids.txt`.
pub const GLM4_TOKENIZER_GGUF_FORK_FNV: u64 = 0xbb30_f828_f696_767b;

/// First added token ID in the production `GLM-5.3-Flash` vocabulary (`<|endoftext|>`, `SPEC.md` §9).
pub const PRODUCTION_ADDED_TOKEN_BASE: u32 = 154_820;

/// Count of leading `ADDED_TOKENS` marked `special = true` in `tokenizer.json` (`154820..=154837`).
pub const N_CONTROL_ADDED_TOKENS: usize = 18;

/// Returns whether `ADDED_TOKENS[idx]` is emitted as `TOKEN_TYPE_CONTROL` (`3`) by the fork's
/// `convert_hf_to_gguf.py` (`special = true` or `does_token_look_special`, i.e., `<|...|>`).
/// The remaining 11 tokens (`<think>`..`/nothink`, indices `21..32`) are `TOKEN_TYPE_USER_DEFINED` (`4`).
#[must_use]
pub fn is_converted_control_added_token(idx: usize) -> bool {
    let Some(&tok) = ADDED_TOKENS.get(idx) else {
        return false;
    };
    idx < N_CONTROL_ADDED_TOKENS || (tok.starts_with("<|") && tok.ends_with("|>"))
}

/// All 36 added tokens of `GLM-5.3-Flash` in ID order (`154820..=154855`, `SPEC.md` §9).
pub const ADDED_TOKENS: [&str; 36] = [
    "<|endoftext|>",
    "[MASK]",
    "[gMASK]",
    "[sMASK]",
    "<sop>",
    "<eop>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|observation|>",
    "<|begin_of_image|>",
    "<|end_of_image|>",
    "<|begin_of_video|>",
    "<|end_of_video|>",
    "<|begin_of_audio|>",
    "<|end_of_audio|>",
    "<|begin_of_transcription|>",
    "<|end_of_transcription|>",
    "<|code_prefix|>",
    "<|code_middle|>",
    "<|code_suffix|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "/nothink",
    "<|begin_of_box|>",
    "<|end_of_box|>",
    "<|image|>",
    "<|video|>",
];

/// Builds a compact vocab-only `glm5-next` (`tokenizer.ggml.pre = "glm4"`) GGUF exercising:
/// - the `glm4` pre-tokenizer (`\p{N}{1,3}`, `\p{L}+` vs `\p{M}`, contractions, whitespace/CRLF),
/// - `ignore_merges` whole-piece direct lookup (`"Ġunmerged"` with no merge rule, and `"skipmerge"`
///   bypassing `"k i"` / `"e r"` merges that fire on `"skipmerges"`),
/// - all 36 `SPEC.md` §9 added tokens (25 control + 11 user-defined, matching `convert_hf_to_gguf.py`)
///   and trailing unused slots,
/// - `[eos_token_id, eot_token_id, eom_token_id]` and an ignored `bos_token_id` (`[gMASK]`).
pub fn glm4_tokenizer_gguf() -> Result<Vec<u8>, GgufError> {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| byte_symbol(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    let mut merges: Vec<String> = Vec::new();

    let mut add_merged = |left: &str, right: &str| {
        merges.push(format!("{left} {right}"));
        tokens.push(format!("{left}{right}"));
        types.push(1);
    };

    // Standard BPE merges covering words, whitespace runs, contractions, digits, UTF-8, and marks.
    add_merged("\u{0120}", "t");
    add_merged("h", "e");
    add_merged("\u{0120}t", "he");
    add_merged("i", "n");
    add_merged("in", "g");
    add_merged("1", "2");
    add_merged("12", "3");
    // Merge across 4 digits: `glm4` splits `"1234"` into `"123"` and `"4"`, so this never fires on `"1234"`.
    add_merged("123", "4");
    add_merged("4", "5");
    add_merged("45", "6");
    add_merged("c", "a");
    add_merged("f", "e");
    add_merged("ca", "fe");
    // Combining acute accent U+0301 is UTF-8 `0xCC 0x81` -> `'\u{00CC}'` + `'\u{0123}'`.
    let acute = format!("{}{}", byte_symbol(0xCC), byte_symbol(0x81));
    add_merged(
        &byte_symbol(0xCC).to_string(),
        &byte_symbol(0x81).to_string(),
    );
    // Cross-mark merge: `glm4` splits `"cafe"` and `"\u{0301}"` apart, so `"cafe"` + acute stays split.
    add_merged("cafe", &acute);

    add_merged("'", "s");
    add_merged("'", "S");
    add_merged("'", "l");
    add_merged("'l", "l");
    add_merged("'", "L");
    add_merged("'L", "L");
    add_merged("'", "r");
    add_merged("'r", "e");
    add_merged("\u{0120}", "\u{0120}");
    add_merged("\u{0120}\u{0120}", "\u{0120}\u{0120}");
    add_merged("\u{010A}", "\u{010A}");
    add_merged("k", "i");
    add_merged("e", "r");

    // `ignore_merges` cases:
    // 1. `"Ġunmerged"` has no merge chain at all; only direct pre-token lookup reaches it.
    tokens.push("\u{0120}unmerged".to_owned());
    types.push(1);
    // 2. `"skipmerge"` sits in the vocab while `"k i"` and `"e r"` have low-rank merges with no
    //    continuation to `"skipmerge"`: `"skipmerge"` emits one direct token, `"skipmerges"` runs BPE.
    tokens.push("skipmerge".to_owned());
    types.push(1);

    let added_base = u32::try_from(tokens.len()).map_err(|_| GgufError::SizeOverflow)?;
    for (i, &s) in ADDED_TOKENS.iter().enumerate() {
        tokens.push(s.to_owned());
        types.push(if is_converted_control_added_token(i) {
            3
        } else {
            4
        });
    }
    // Trailing unused padding slots (`[PAD...]`, `TOKEN_TYPE_UNUSED = 5`) as in the 154,880-row vocab.
    for pad in ["[PAD0]", "[PAD1]"] {
        tokens.push(pad.to_owned());
        types.push(5);
    }

    let token_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let merge_refs: Vec<&str> = merges.iter().map(String::as_str).collect();
    let kvs = [
        GgufKv::Str("general.architecture", "glm5-next"),
        GgufKv::Str("general.type", "model"),
        GgufKv::Str("general.name", "glm4 tokenizer fixture"),
        GgufKv::Str("tokenizer.ggml.model", "gpt2"),
        GgufKv::Str("tokenizer.ggml.pre", "glm4"),
        GgufKv::StrArray("tokenizer.ggml.tokens", &token_refs),
        GgufKv::I32Array("tokenizer.ggml.token_type", &types),
        GgufKv::StrArray("tokenizer.ggml.merges", &merge_refs),
        GgufKv::U32("tokenizer.ggml.eos_token_id", added_base),
        GgufKv::U32("tokenizer.ggml.padding_token_id", added_base),
        GgufKv::U32("tokenizer.ggml.bos_token_id", added_base + 2),
        GgufKv::U32("tokenizer.ggml.eot_token_id", added_base + 7),
        GgufKv::U32("tokenizer.ggml.unknown_token_id", added_base),
        GgufKv::U32("tokenizer.ggml.eom_token_id", added_base + 9),
    ];
    let mut out = Vec::new();
    write_gguf(&mut out, &kvs, &[])?;
    Ok(out)
}

/// GPT-2's byte-to-unicode map: printable Latin-1 bytes map to themselves, the rest to U+0100 on.
fn byte_symbol(b: u8) -> char {
    let printable = |c: u8| {
        (b'!'..=b'~').contains(&c) || (0xA1..=0xAC).contains(&c) || (0xAE..=0xFF).contains(&c)
    };
    if printable(b) {
        return char::from(b);
    }
    let rank = (0u8..b).filter(|&c| !printable(c)).count() as u32;
    char::from_u32(256 + rank).unwrap_or('\u{FFFD}')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generator_bytes_are_pinned() -> Result<(), GgufError> {
        let bytes = tiny_glm5_gguf()?;
        assert_eq!(fnv1a64(&bytes), TINY_GGUF_FORK_FNV, "len {}", bytes.len());
        Ok(())
    }

    #[test]
    fn golds_belong_to_these_bytes_and_saw_no_ties() -> Result<(), Box<dyn std::error::Error>> {
        let golden: serde_json::Value = serde_json::from_str(GOLDEN_JSON)?;
        assert_eq!(
            golden["gguf_fnv1a64"].as_str(),
            Some(format!("{TINY_GGUF_FORK_FNV:016x}").as_str())
        );
        assert_eq!(golden["fork"]["commit"].as_str(), Some(FORK_COMMIT));
        assert_eq!(golden["fork"]["arch"].as_str(), Some("aarch64"));
        assert_eq!(golden["ties"]["found"].as_array().map(Vec::len), Some(0));
        let prompts = golden["prompts"].as_array().ok_or("no prompts")?;
        assert_eq!(prompts.len(), 3);
        for p in prompts {
            assert_eq!(p["generated"].as_array().map(Vec::len), Some(64));
            assert_eq!(p["logits_fnv"].as_array().map(Vec::len), Some(65));
        }
        Ok(())
    }

    #[test]
    fn vocabulary_has_the_real_special_order() {
        let v = Vocab::new();
        assert_eq!(v.tokens.len() as u64, shape::N_VOCAB);
        assert_eq!(v.tokens[EOS_TOKEN as usize], "<|endoftext|>");
        assert_eq!(v.tokens[EOS_TOKEN as usize + 7], "<|user|>");
        assert_eq!(v.tokens[EOS_TOKEN as usize + 9], "<|observation|>");
        assert_eq!(byte_symbol(b'\n'), '\u{010A}');
        assert_eq!(byte_symbol(b' '), '\u{0120}');
    }
}
