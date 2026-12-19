//! GLM-5.3-Flash GGUF configuration extraction and `glm4` byte-level BPE tokenizer against the
//! llama.cpp fork's `llama-tokenize` reference dumps (`data/tokenizer/`).

use std::error::Error;
use std::sync::Arc;

use fwe_core::attention::KvPrecision;
use fwe_core::glm5::{Glm5Ffn, Glm5Mixer, HC_MIX, McHyperConnection};
use fwe_core::kda::GateForm;
use fwe_formats::gguf::{GgufFile, ShardedGgufFile};
use fwe_formats::tokenizer::{
    BpeTokenizer, Glm4Split, MAX_MERGES_BYTES, MAX_MERGES_COUNT, MAX_VOCAB_BYTES, MAX_VOCAB_SIZE,
    Qwen2Split,
};
use fwe_glm5_fixture::{
    ADDED_TOKENS, EOS_TOKEN, GLM4_TOKENIZER_GGUF_FORK_FNV, fnv1a64, glm4_tokenizer_gguf,
    is_converted_control_added_token, is_kda_layer, shape, tiny_glm5_gguf,
};

type TestResult = Result<(), Box<dyn Error>>;

const CORPUS: &str = include_str!("../data/tokenizer/corpus.txt");
const TINY_FORK_IDS_JSON: &str = include_str!("../data/tokenizer/tiny_ids.txt");
const TINY_NO_SPECIAL_FORK_IDS_JSON: &str =
    include_str!("../data/tokenizer/tiny_no_special_ids.txt");
const FIXTURE_FORK_IDS_JSON: &str = include_str!("../data/tokenizer/fixture_ids.txt");
const FIXTURE_NO_SPECIAL_FORK_IDS_JSON: &str =
    include_str!("../data/tokenizer/fixture_no_special_ids.txt");

fn parse_fork_ids(raw: &str) -> Result<Vec<u32>, Box<dyn Error>> {
    let ids: Vec<u32> = serde_json::from_str(raw.trim())?;
    Ok(ids)
}

#[test]
fn tiny_gguf_config_matches_fixture_shapes_and_builds_core_specs() -> TestResult {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("tiny.gguf");
    std::fs::write(&path, tiny_glm5_gguf()?)?;

    let gguf = GgufFile::open(&path)?;
    let cfg = gguf.extract_glm5_config()?;
    let sharded_cfg = ShardedGgufFile::open(&path)?.extract_glm5_config()?;
    assert_eq!(cfg, sharded_cfg);

    assert_eq!(cfg.hidden(), shape::N_EMBD as usize);
    assert_eq!(cfg.vocab_size(), shape::N_VOCAB as usize);
    assert_eq!(cfg.context_length(), 1_048_576);
    assert!(!cfg.tie_word_embeddings());
    assert_eq!(cfg.bos_token_id(), None);
    assert_eq!(cfg.eos_token_id(), EOS_TOKEN);
    assert_eq!(
        cfg.eos_token_ids(),
        &[EOS_TOKEN, EOS_TOKEN + 7, EOS_TOKEN + 9]
    );
    assert_eq!(cfg.cache_precision(), KvPrecision::F16);

    let spec = cfg.spec();
    assert_eq!(spec.layers(), shape::N_LAYER as usize);
    assert_eq!(spec.nextn_layers(), shape::N_NEXTN as usize);
    assert_eq!(
        cfg.total_blocks(),
        (shape::N_LAYER + shape::N_NEXTN) as usize
    );
    assert_eq!(spec.dense_lead(), shape::N_DENSE_LEAD as usize);
    assert_eq!(spec.rms_eps(), 1e-5);
    assert_eq!(spec.hc_eps(), 1e-6);
    assert_eq!(spec.sinkhorn_iterations(), 20);
    assert_eq!(cfg.kda_layer_count(), 34);
    assert_eq!(cfg.dsa_layer_count(), 11);

    for il in 0..shape::N_LAYER as usize {
        let expected_mixer = if is_kda_layer(il as u64) {
            Glm5Mixer::Kda
        } else {
            Glm5Mixer::Dsa
        };
        assert_eq!(spec.mixer(il), Some(expected_mixer));
        let expected_ffn = if il < shape::N_DENSE_LEAD as usize {
            Glm5Ffn::Dense
        } else {
            Glm5Ffn::Moe
        };
        assert_eq!(spec.ffn(il), Some(expected_ffn));
    }

    let kda = cfg.kda();
    assert_eq!(kda.heads(), shape::N_HEAD as usize);
    assert_eq!(kda.head_dim(), shape::KDA_HEAD_DIM as usize);
    assert_eq!(kda.gate_form(), GateForm::LowerBoundSigmoid { bound: -5.0 });
    assert_eq!(kda.rms_eps(), 1e-5);

    let mla = cfg.mla();
    assert_eq!(mla.heads(), shape::N_HEAD as usize);
    assert_eq!(mla.q_rank(), shape::Q_LORA_RANK as usize);
    assert_eq!(mla.latent(), shape::KV_LORA_RANK as usize);
    assert_eq!(mla.key_dim(), shape::KEY_LENGTH_MLA as usize);
    assert_eq!(mla.value_dim(), shape::VALUE_LENGTH_MLA as usize);
    assert_eq!(mla.rms_eps(), 1e-5);

    let idx = cfg.indexer();
    assert_eq!(idx.heads(), shape::INDEXER_HEADS as usize);
    assert_eq!(idx.head_dim(), shape::INDEXER_HEAD_DIM as usize);
    assert_eq!(idx.pool(), shape::INDEXER_KPOOL as usize);
    assert_eq!(idx.top_k(), shape::INDEXER_TOP_K as usize);
    assert_eq!(idx.norm_eps(), 1e-6);

    assert_eq!(cfg.dense_ffn(), shape::N_FF as usize);
    assert_eq!(cfg.num_experts(), shape::N_EXPERT as usize);
    assert_eq!(cfg.experts_per_tok(), shape::N_EXPERT_USED as usize);
    assert_eq!(cfg.expert_ffn(), shape::N_FF_EXP as usize);
    assert_eq!(cfg.shared_ffn(), shape::N_FF_EXP as usize);
    assert_eq!(cfg.routed_scale(), 2.5);
    for blk in 0..cfg.total_blocks() {
        assert_eq!(cfg.swiglu_clamp_exp(blk), Some(10.0));
        assert_eq!(cfg.swiglu_clamp_shexp(blk), Some(10.0));
    }

    // Verify `McHyperConnection` constructs cleanly from the extracted `Glm5Spec` and layer 0 weights.
    let mut gguf_mut = GgufFile::open(&path)?;
    let scale = gguf_mut.read_tensor_f32("blk.0.hc_attn_scale.weight", &[3])?;
    let base = gguf_mut.read_tensor_f32("blk.0.hc_attn_base.weight", &[HC_MIX as u64])?;
    let hc = McHyperConnection::new(cfg.spec(), &scale, &base)?;
    let coeffs = hc.coefficients(&[0.0; HC_MIX]);
    assert_eq!(coeffs.pre().len(), 4);
    Ok(())
}

#[test]
fn tiny_and_fixture_tokenizers_match_fork_llama_tokenize_and_kill_mutants() -> TestResult {
    let fixture_bytes = glm4_tokenizer_gguf()?;
    assert_eq!(fnv1a64(&fixture_bytes), GLM4_TOKENIZER_GGUF_FORK_FNV);

    let dir = tempfile::tempdir()?;
    let tiny_path = dir.path().join("tiny.gguf");
    let fix_path = dir.path().join("glm4_tok.gguf");
    std::fs::write(&tiny_path, tiny_glm5_gguf()?)?;
    std::fs::write(&fix_path, &fixture_bytes)?;

    // 1. Tiny GGUF parity against fork `llama-tokenize --no-escape --ids`.
    let mut tiny_gguf = GgufFile::open(&tiny_path)?;
    let tiny_tok = BpeTokenizer::from_gguf(&mut tiny_gguf)?;
    assert_eq!(tiny_tok.pre_tokenizer_id(), "glm4");
    assert!(tiny_tok.ignore_merges());
    assert_eq!(tiny_tok.bos_token_id(), None);
    assert_eq!(
        tiny_tok.eos_token_ids(),
        &[EOS_TOKEN, EOS_TOKEN + 7, EOS_TOKEN + 9]
    );

    let expected_tiny_ids = parse_fork_ids(TINY_FORK_IDS_JSON)?;
    let actual_tiny_ids = tiny_tok.encode(CORPUS, true);
    assert_eq!(actual_tiny_ids, expected_tiny_ids);
    assert_eq!(tiny_tok.decode(&actual_tiny_ids, false)?, CORPUS);

    let expected_tiny_no_special_ids = parse_fork_ids(TINY_NO_SPECIAL_FORK_IDS_JSON)?;
    let actual_tiny_no_special_ids = tiny_tok.encode(CORPUS, false);
    assert_eq!(actual_tiny_no_special_ids, expected_tiny_no_special_ids);
    assert_eq!(tiny_tok.decode(&actual_tiny_no_special_ids, false)?, CORPUS);

    // Every one of the 32 added tokens present in `tiny_glm5_gguf()` round-trips and honors
    // `llama-vocab.cpp`'s load-time control override on `<|code_prefix|>`..`<|code_suffix|>`.
    for (i, &tok_str) in ADDED_TOKENS[..32].iter().enumerate() {
        let id = EOS_TOKEN + i as u32;
        assert_eq!(tiny_tok.encode(tok_str, true), vec![id]);
        assert_eq!(tiny_tok.decode(&[id], false)?, tok_str);
        if is_converted_control_added_token(i) {
            assert!(tiny_tok.is_special_token(id));
            assert_eq!(tiny_tok.decode(&[id], true)?, "");
            assert_ne!(tiny_tok.encode(tok_str, false), vec![id]);
        } else {
            assert!(tiny_tok.is_user_defined_token(id));
            assert_eq!(tiny_tok.decode(&[id], true)?, tok_str);
            assert_eq!(tiny_tok.encode(tok_str, false), vec![id]);
        }
    }

    // 2. Full 36-special + `ignore_merges` fixture GGUF parity against fork `llama-tokenize`.
    let mut fix_gguf = GgufFile::open(&fix_path)?;
    let fix_tok = BpeTokenizer::from_gguf(&mut fix_gguf)?;
    assert_eq!(fix_tok.pre_tokenizer_id(), "glm4");
    assert!(fix_tok.ignore_merges());
    assert_eq!(fix_tok.bos_token_id(), None);

    let expected_fix_ids = parse_fork_ids(FIXTURE_FORK_IDS_JSON)?;
    let actual_fix_ids = fix_tok.encode(CORPUS, true);
    assert_eq!(actual_fix_ids, expected_fix_ids);
    assert_eq!(fix_tok.decode(&actual_fix_ids, false)?, CORPUS);

    let expected_fix_no_special_ids = parse_fork_ids(FIXTURE_NO_SPECIAL_FORK_IDS_JSON)?;
    let actual_fix_no_special_ids = fix_tok.encode(CORPUS, false);
    assert_eq!(actual_fix_no_special_ids, expected_fix_no_special_ids);
    assert_eq!(fix_tok.decode(&actual_fix_no_special_ids, false)?, CORPUS);

    // Every one of the 36 `SPEC.md` §9 added tokens round-trips and honors control vs user-defined rules.
    let added_base = fix_tok
        .token_id("<|endoftext|>")
        .ok_or("missing <|endoftext|>")?;
    assert_eq!(
        fix_tok.eos_token_ids(),
        &[added_base, added_base + 7, added_base + 9]
    );
    for (i, &tok_str) in ADDED_TOKENS.iter().enumerate() {
        let id = added_base + i as u32;
        assert_eq!(fix_tok.token_id(tok_str), Some(id));
        assert_eq!(fix_tok.encode(tok_str, true), vec![id]);
        assert_eq!(fix_tok.decode(&[id], false)?, tok_str);
        if is_converted_control_added_token(i) {
            assert!(fix_tok.is_special_token(id));
            assert!(!fix_tok.is_user_defined_token(id));
            assert_eq!(fix_tok.decode(&[id], true)?, "");
            assert_ne!(fix_tok.encode(tok_str, false), vec![id]);
        } else {
            assert!(!fix_tok.is_special_token(id));
            assert!(fix_tok.is_user_defined_token(id));
            assert_eq!(fix_tok.decode(&[id], true)?, tok_str);
            assert_eq!(fix_tok.encode(tok_str, false), vec![id]);
        }
    }
    // Trailing `TOKEN_TYPE_UNUSED` slots (`[PAD0]`, `[PAD1]`) suppress output for any `skip_special`.
    let pad0_id = added_base + ADDED_TOKENS.len() as u32;
    assert_eq!(fix_tok.decode(&[pad0_id], false)?, "");
    assert_eq!(fix_tok.decode(&[pad0_id], true)?, "");
    assert!(fix_tok.decode_token_bytes(pad0_id, false)?.is_empty());
    assert!(fix_tok.decode_token_bytes(pad0_id, true)?.is_empty());

    // Explicit `ignore_merges` checks on the fixture vocabulary:
    // - `" unmerged"` hits `"Ġunmerged"` as one direct token even though no merge rule produces it.
    let unmerged_id = fix_tok
        .token_id("\u{0120}unmerged")
        .ok_or("missing Ġunmerged")?;
    assert_eq!(fix_tok.encode(" unmerged", true), vec![unmerged_id]);
    // - `"skipmerge"` hits `"skipmerge"` as one direct token, bypassing the `"k i"` and `"e r"` merges.
    let skipmerge_id = fix_tok.token_id("skipmerge").ok_or("missing skipmerge")?;
    assert_eq!(fix_tok.encode("skipmerge", true), vec![skipmerge_id]);
    // - `"skipmerges"` is not in `vocab`, so it falls back to BPE merges and uses `"ki"` and `"er"`.
    let ki_id = fix_tok.token_id("ki").ok_or("missing ki")?;
    let er_id = fix_tok.token_id("er").ok_or("missing er")?;
    let fallback_ids = fix_tok.encode("skipmerges", true);
    assert!(fallback_ids.len() > 1);
    assert!(fallback_ids.contains(&ki_id));
    assert!(fallback_ids.contains(&er_id));

    // 3. Mutation checks: wrong `ignore_merges` or wrong `PreTokenizer` must fail the fork reference.
    let vocab =
        fix_gguf.read_string_array("tokenizer.ggml.tokens", MAX_VOCAB_SIZE, MAX_VOCAB_BYTES)?;
    let merges =
        fix_gguf.read_string_array("tokenizer.ggml.merges", MAX_MERGES_COUNT, MAX_MERGES_BYTES)?;
    let types = fix_gguf.read_i32_array("tokenizer.ggml.token_type", MAX_VOCAB_SIZE)?;

    // Mutant A: `ignore_merges = false` with `Glm4Split` fails on `" unmerged"` and `"skipmerge"`.
    let mutant_no_ignore = BpeTokenizer::from_parts_with_pre_tokenizer_and_eos_set(
        vocab.clone(),
        &merges,
        types.as_deref(),
        None,
        fix_tok.eos_token_ids().to_vec(),
        fix_tok.pad_token_id(),
        Arc::new(Glm4Split),
        false,
    )?;
    assert_ne!(mutant_no_ignore.encode(CORPUS, true), expected_fix_ids);

    // Mutant B: `Qwen2Split::with_marks()` (`\p{N}` single digit + `\p{M}` word body) fails on `"1234"` and `"cafe\u{0301}"`.
    let mutant_qwen4 = BpeTokenizer::from_parts_with_pre_tokenizer_and_eos_set(
        vocab.clone(),
        &merges,
        types.as_deref(),
        None,
        fix_tok.eos_token_ids().to_vec(),
        fix_tok.pad_token_id(),
        Arc::new(Qwen2Split::with_marks()),
        true,
    )?;
    assert_ne!(mutant_qwen4.encode(CORPUS, true), expected_fix_ids);

    // Mutant C: `Qwen2Split::new()` fails on `"123"` / `"456"` digit runs.
    let mutant_qwen2 = BpeTokenizer::from_parts_with_pre_tokenizer_and_eos_set(
        vocab.clone(),
        &merges,
        types.as_deref(),
        None,
        fix_tok.eos_token_ids().to_vec(),
        fix_tok.pad_token_id(),
        Arc::new(Qwen2Split::new()),
        true,
    )?;
    assert_ne!(mutant_qwen2.encode(CORPUS, true), expected_fix_ids);

    // Mutant D: Treating `USER_DEFINED` tokens (`<think>`..`/nothink`) as `CONTROL` fails
    // `parse_special = false` (`--no-parse-special`) against the fork.
    let mut all_control_types = types.ok_or("missing token_type array")?;
    for t in &mut all_control_types {
        if *t == 4 {
            *t = 3;
        }
    }
    let mutant_all_ctrl = BpeTokenizer::from_parts_with_pre_tokenizer_and_eos_set(
        vocab,
        &merges,
        Some(&all_control_types),
        None,
        fix_tok.eos_token_ids().to_vec(),
        fix_tok.pad_token_id(),
        Arc::new(Glm4Split),
        true,
    )?;
    assert_ne!(
        mutant_all_ctrl.encode(CORPUS, false),
        expected_fix_no_special_ids
    );
    Ok(())
}
