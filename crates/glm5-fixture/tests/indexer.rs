//! fwe-core's k-pool indexer against the fork CPU build's op dumps.
//!
//! `data/indexer/tokens-N/` holds the fork's indexer tensors of layer 3 (the first latent attention
//! layer) of the tiny GGUF (`tools/glm5-ref/dump_ops.sh`): the first N tokens of a gold prompt as
//! one batch (step 0), then two decode steps. The tiny indexer's budget is 32 tokens, eight pools
//! of four. N runs over 1, 3, 4 and 5 (every phase of the pools, and a pool that closes in the
//! middle of a batch), 31, 32, 33 and 34 (around the budget; the last decode step of 34 is the
//! first query with more visible pools than the budget), and 128 to 131 (four times the budget
//! plus every phase, so most queries pick eight of up to 33 pools). Starting from the dumped layer
//! input and `q_resid`, every token runs through the projections and joins the cache, then is
//! scored and selected; every stage is compared bit for bit: the query heads, key, gate and head
//! weights, every pooled key when its pool closes and every pooled key the step reads back from
//! the F16 cache, the pool visibility mask, the scores, the picked pools, the tail cells and the
//! selection mask the attention reads.

mod common;

use std::collections::BTreeSet;
use std::error::Error;

use common::{Dumps, bits};

use fwe_core::ggml_dot::{DotMatrix, DotWeight};
use fwe_core::glm5_indexer::{IndexerSpec, IndexerWeights, KpoolIndexerCache};
use fwe_core::quant::f16_to_f32;
use fwe_formats::gguf::GgufFile;
use fwe_glm5_fixture::{shape, tiny_glm5_gguf};

type TestResult = Result<(), Box<dyn Error>>;

const LAYER: usize = 3;

/// Order of [`Layer::matrices`].
const MATRICES: [&str; 3] = [
    "indexer.attn_q_b",
    "indexer.attn_k",
    "indexer_compressor_gate",
];

/// Layer 3's indexer tensors, read from the tiny GGUF.
struct Layer {
    spec: IndexerSpec,
    matrices: Vec<(DotWeight, Vec<u8>)>,
    k_norm: Vec<f32>,
    k_norm_bias: Vec<f32>,
    proj: Vec<f32>,
    ape: Vec<f32>,
}

impl Layer {
    fn load() -> Result<Self, Box<dyn Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("tiny.gguf");
        std::fs::write(&path, tiny_glm5_gguf()?)?;
        let mut gguf = GgufFile::open(&path)?;
        let eps = gguf
            .metadata()
            .get("glm5-next.attention.layer_norm_epsilon")
            .and_then(|v| v.as_f64())
            .ok_or("missing LayerNorm epsilon")? as f32;
        let spec = IndexerSpec::new(
            shape::INDEXER_HEADS as usize,
            shape::INDEXER_HEAD_DIM as usize,
            shape::INDEXER_KPOOL as usize,
            shape::INDEXER_TOP_K as usize,
            eps,
        )?;
        let name = |t: &str| format!("blk.{LAYER}.{t}");
        let mut matrices = Vec::new();
        for m in MATRICES {
            let n = name(&format!("{m}.weight"));
            let qtype = gguf
                .tensor(&n)
                .ok_or_else(|| format!("no {n}"))?
                .ggml_type()
                .to_core_quant_type()?;
            matrices.push((
                DotWeight::try_from(qtype)?,
                gguf.read_tensor_bytes(&n, 1 << 20)?,
            ));
        }
        let d = shape::INDEXER_HEAD_DIM;
        Ok(Self {
            spec,
            matrices,
            k_norm: gguf.read_tensor_f32(&name("indexer.k_norm.weight"), &[d])?,
            k_norm_bias: gguf.read_tensor_f32(&name("indexer.k_norm.bias"), &[d])?,
            proj: gguf.read_tensor_f32(
                &name("indexer.proj.weight"),
                &[shape::N_EMBD, shape::INDEXER_HEADS],
            )?,
            ape: gguf.read_tensor_f32(
                &name("indexer_compressor_ape.weight"),
                &[d, shape::INDEXER_KPOOL],
            )?,
        })
    }

    fn matrix(&self, name: &str) -> DotMatrix<'_> {
        let i = MATRICES
            .iter()
            .position(|&m| m == name)
            .unwrap_or(usize::MAX);
        let (w, data) = &self.matrices[i];
        DotMatrix::new(*w, data)
    }

    fn weights(&self) -> IndexerWeights<'_> {
        IndexerWeights {
            q_b: self.matrix("indexer.attn_q_b"),
            k: self.matrix("indexer.attn_k"),
            k_norm: &self.k_norm,
            k_norm_bias: &self.k_norm_bias,
            gate: self.matrix("indexer_compressor_gate"),
            proj: &self.proj,
            ape: &self.ape,
        }
    }
}

/// Runs the three dumped steps of `data/indexer/tokens-<prompt>` and checks every tensor.
/// Returns how many queries had more visible pools than the budget.
fn check(prompt: usize) -> Result<usize, Box<dyn Error>> {
    let layer = Layer::load()?;
    let w = layer.weights();
    let spec = layer.spec;
    let (heads, d, pool) = (spec.heads(), spec.head_dim(), spec.pool());
    let (hidden, q_rank) = (shape::N_EMBD as usize, shape::Q_LORA_RANK as usize);
    let component = format!("indexer/tokens-{prompt}");
    let dumps = Dumps::open(&component)?;
    let mut cache = KpoolIndexerCache::new(&spec);
    let mut sparse = 0;
    let mut pos = 0;
    for (step, tokens) in [(0, prompt), (1, 1), (2, 1)] {
        let get = |n: &str| -> Result<(Vec<f32>, [usize; 4]), Box<dyn Error>> {
            dumps.get(step, &format!("{n}-{LAYER}"), 0)
        };
        let geti = |n: &str| -> Result<(Vec<i32>, [usize; 4]), Box<dyn Error>> {
            dumps.get(step, &format!("{n}-{LAYER}"), 0)
        };
        let (input, _) = get("attn_norm")?;
        let (q_resid, _) = get("q_resid")?;
        let (q, q_dims) = get("indexer_q")?;
        let (key, _) = get("indexer_k")?;
        let (gate, _) = get("indexer_gate")?;
        let (weights, _) = get("indexer_weights")?;
        let (pooled_new, new_dims) = get("indexer_pool_k_new")?;
        let (pooled_all, all_dims) = get("indexer_pool_k")?;
        let (pool_mask, mask_dims) = get("kpool_pool_mask")?;
        let (score, score_dims) = get("indexer_score")?;
        let (top_k, top_dims) = geti("kpool_top_k")?;
        let (pool_idxs, _) = geti("kpool_pool_idxs")?;
        let (tail, tail_dims) = geti("kpool_tail")?;
        let (sel, sel_dims) = get("indexer_sel")?;
        assert_eq!(input.len(), tokens * hidden, "{component} step {step}");
        assert_eq!(q_dims, [d, heads, tokens, 1], "{component} step {step}");
        let n_pool = score_dims[0];
        let n_kv = sel_dims[0];
        assert_eq!(mask_dims, [n_pool, tokens, 1, 1]);
        assert_eq!(top_dims, [spec.pool_budget(), tokens, 1, 1]);
        assert_eq!(tail_dims, [pool - 1, tokens, 1, 1]);
        assert_eq!(sel_dims[1], tokens);

        let mut closed = Vec::new();
        let mut queries = Vec::new();
        for t in 0..tokens {
            let p = pos + t;
            let what = format!("{component} step {step} token {t} (position {p})");
            let x = &input[t * hidden..(t + 1) * hidden];
            let proj = spec.project(&w, x, &q_resid[t * q_rank..(t + 1) * q_rank])?;
            assert_eq!(
                bits(&proj.q),
                bits(&q[t * heads * d..(t + 1) * heads * d]),
                "indexer q, {what}"
            );
            assert_eq!(
                bits(&proj.key),
                bits(&key[t * d..(t + 1) * d]),
                "key, {what}"
            );
            assert_eq!(
                bits(&proj.gate),
                bits(&gate[t * d..(t + 1) * d]),
                "gate, {what}"
            );
            assert_eq!(
                bits(&proj.weights),
                bits(&weights[t * heads..(t + 1) * heads]),
                "head weights, {what}"
            );

            let mut pooled = vec![0.0; d];
            if cache.push(&spec, &w, &proj.key, &proj.gate, &mut pooled)? {
                closed.push(pooled);
            }
            assert_eq!(cache.tokens(), p + 1, "{what}");
            let visible = spec.visible_pools(p);
            assert_eq!(visible, cache.pools(), "{what}");

            // The fork's pool mask lets through exactly the closed pools.
            let mask_row = &pool_mask[t * n_pool..(t + 1) * n_pool];
            for (g, &m) in mask_row.iter().enumerate() {
                let want = if g < visible { 0.0 } else { f32::NEG_INFINITY };
                assert_eq!(m.to_bits(), want.to_bits(), "pool mask {g}, {what}");
            }

            let mut scores = vec![0.0; visible];
            spec.scores(&cache, p, &proj.q, &proj.weights, &mut scores)?;
            let score_row = &score[t * n_pool..(t + 1) * n_pool];
            assert_eq!(bits(&scores), bits(&score_row[..visible]), "scores, {what}");
            assert!(
                score_row[visible..].iter().all(|&s| s == f32::NEG_INFINITY),
                "scores past the visible pools, {what}"
            );

            let selection = spec.select(&cache, p, &scores)?;
            if visible > spec.pool_budget() {
                sparse += 1;
                // No tie at the cut: the picked set does not depend on the tie policy.
                let mut sorted = scores.clone();
                sorted.sort_by(|a, b| b.total_cmp(a));
                assert_ne!(
                    sorted[spec.pool_budget() - 1],
                    sorted[spec.pool_budget()],
                    "tie at the budget, {what}"
                );
                assert_eq!(selection.pools().len(), spec.pool_budget(), "{what}");
                assert!(!selection.cut_tied(), "{what}");
            } else {
                assert_eq!(selection.pools().len(), visible, "{what}");
            }

            // The fork's top-k pools (unordered) whose score is finite are the picked pools.
            let fork_pools: BTreeSet<usize> = top_k
                [t * spec.pool_budget()..(t + 1) * spec.pool_budget()]
                .iter()
                .map(|&g| usize::try_from(g))
                .collect::<Result<_, _>>()?;
            let fork_pools: BTreeSet<usize> = fork_pools
                .into_iter()
                .filter(|&g| score_row[g] > f32::NEG_INFINITY)
                .collect();
            let ours: BTreeSet<usize> = selection.pools().iter().copied().collect();
            assert_eq!(ours, fork_pools, "picked pools, {what}");

            // Tail cells: the token and the ones before it in its open pool, newest first, the
            // rest the n_kv sentinel.
            let tail_row = &tail[t * (pool - 1)..(t + 1) * (pool - 1)];
            let open = selection.tail();
            assert_eq!(open.len(), (p + 1) % pool, "{what}");
            for (k, &c) in tail_row.iter().enumerate() {
                let want = if k < open.len() { p - k } else { n_kv };
                assert_eq!(usize::try_from(c)?, want, "tail slot {k}, {what}");
            }

            let mut attends = vec![false; n_kv];
            selection.mark(&mut attends)?;
            let sel_row = &sel[t * n_kv..(t + 1) * n_kv];
            let fork: Vec<bool> = sel_row
                .iter()
                .map(|&m| {
                    assert!(m == 0.0 || m == f32::NEG_INFINITY, "selection value {m}");
                    m == 0.0
                })
                .collect();
            assert_eq!(attends, fork, "selection mask, {what}");
            queries.push((proj, scores, selection));
        }

        // As the fork does it: the whole batch in the cache first, then each query at its
        // position. Pools closed by later tokens of the batch stay out of an earlier query's view.
        for (t, (proj, scores, selection)) in queries.iter().enumerate() {
            let p = pos + t;
            let mut batch = vec![0.0; spec.visible_pools(p)];
            spec.scores(&cache, p, &proj.q, &proj.weights, &mut batch)?;
            assert_eq!(bits(&batch), bits(scores), "{component} batch scores {p}");
            assert_eq!(
                &spec.select(&cache, p, &batch)?,
                selection,
                "{component} batch selection {p}"
            );
        }
        pos += tokens;

        // The pools this step closed, in order; the fork pads the list with entries it never reads.
        assert_eq!(new_dims[0], d);
        assert!(
            new_dims[1] >= closed.len().max(1),
            "{component} step {step}"
        );
        for (i, c) in closed.iter().enumerate() {
            assert_eq!(
                bits(c),
                bits(&pooled_new[i * d..(i + 1) * d]),
                "pooled key {i} closed in {component} step {step}"
            );
        }

        // Every pool's key as the step reads it back from the F16 cache, and each pool's cells.
        assert_eq!(all_dims, [d, 1, n_pool, 1]);
        for g in 0..n_pool {
            let cells = &pool_idxs[g * pool..(g + 1) * pool];
            if g < cache.pools() {
                let want: Vec<i32> = (g * pool..(g + 1) * pool)
                    .map(i32::try_from)
                    .collect::<Result<_, _>>()?;
                assert_eq!(cells, want, "pool {g} cells, {component} step {step}");
                let ours: Vec<f32> = cache
                    .pooled_key(g)
                    .ok_or("pool missing")?
                    .iter()
                    .map(|&h| f16_to_f32(h))
                    .collect();
                assert_eq!(
                    bits(&ours),
                    bits(&pooled_all[g * d..(g + 1) * d]),
                    "cached pooled key {g}, {component} step {step}"
                );
            } else {
                assert!(
                    cells.iter().all(|&c| usize::try_from(c) == Ok(n_kv)),
                    "padded pool {g} cells, {component} step {step}"
                );
            }
        }
    }
    Ok(sparse)
}

#[test]
fn one_token_prompt_matches_the_fork() -> TestResult {
    assert_eq!(check(1)?, 0);
    Ok(())
}

#[test]
fn three_token_prompt_matches_the_fork() -> TestResult {
    assert_eq!(check(3)?, 0);
    Ok(())
}

#[test]
fn four_token_prompt_matches_the_fork() -> TestResult {
    assert_eq!(check(4)?, 0);
    Ok(())
}

#[test]
fn pool_closing_inside_a_batch_matches_the_fork() -> TestResult {
    assert_eq!(check(5)?, 0);
    Ok(())
}

#[test]
fn prompts_around_the_budget_match_the_fork() -> TestResult {
    for n in [31, 32, 33] {
        assert_eq!(check(n)?, 0, "{n} tokens");
    }
    // The last decode step after 34 tokens is the first query with nine visible pools.
    assert_eq!(check(34)?, 1);
    Ok(())
}

#[test]
fn prompts_past_four_budgets_match_the_fork() -> TestResult {
    for n in [128, 129, 130, 131] {
        // Positions 35 and on see more pools than the budget.
        assert_eq!(check(n)?, n + 2 - 35, "{n} tokens");
    }
    Ok(())
}
