//! fwe-core's latent attention against the fork CPU build's op dumps.
//!
//! `data/mla/tokens-N/` holds the fork's tensors of layer 3 (the first latent attention layer) of
//! the tiny GGUF (`tools/glm5-ref/dump_ops.sh`): the first N tokens of a gold prompt as one batch
//! (step 0), then two decode steps. N runs over 1, 3, 4 and 5 (every phase of the indexer's pools
//! of four), 37 (past the tiny indexer's budget of 32 tokens, so the selection is sparse) and 64
//! (sparse, and enough queries for the fork's tiled flash attention). Starting from the dumped
//! layer input, every token runs through the projections, its latent joins an F16 cache, every
//! query attends over that cache with the fork's dumped selection, and each head's result goes
//! through `v_b` and `o_proj`; every stage is compared bit for bit, and so is the fork's whole
//! cache after the last step. N = 131 (four times the budget plus three) makes the tiled path
//! walk three cache tiles.
//!
//! `data/mla/wide/` holds the fork's flash attention at the real latent width of 512 on built
//! inputs (`tools/glm5-ref/fattndump.cpp`): 64 heads and six queries one at a time, 64 queries
//! through the tiled path over three full cache tiles and a partial one, some queries seeing no
//! cell at all, and one query over 700 cells, which the fork splits over its threads, at 1, 4
//! and 16 threads (three different results), one query over exactly 512 cells (the first view
//! that splits) and four queries over 700 cells (not split).

mod built;
mod common;

use std::error::Error;
use std::num::NonZeroUsize;

use built::h;
use common::{Dumps, bits};

use fwe_core::ggml_dot::{DotMatrix, DotWeight};
use fwe_core::glm5_mla::{FA_TILE, MlaSpec, MlaWeights, latent_to_cache};
use fwe_core::quant::f32_to_f16;
use fwe_formats::gguf::GgufFile;
use fwe_glm5_fixture::{shape, tiny_glm5_gguf};

type TestResult = Result<(), Box<dyn Error>>;

const LAYER: usize = 3;

/// Order of [`Layer::matrices`].
const MATRICES: [&str; 6] = [
    "attn_q_a",
    "attn_q_b",
    "attn_kv_a_mqa",
    "attn_k_b",
    "attn_v_b",
    "attn_output",
];

/// Layer 3's latent attention tensors, read from the tiny GGUF.
struct Layer {
    spec: MlaSpec,
    matrices: Vec<(DotWeight, Vec<u8>)>,
    q_a_norm: Vec<f32>,
    kv_a_norm: Vec<f32>,
}

impl Layer {
    fn load() -> Result<Self, Box<dyn Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("tiny.gguf");
        std::fs::write(&path, tiny_glm5_gguf()?)?;
        let mut gguf = GgufFile::open(&path)?;
        let eps = gguf
            .metadata()
            .get("glm5-next.attention.layer_norm_rms_epsilon")
            .and_then(|v| v.as_f64())
            .ok_or("missing rms epsilon")? as f32;
        let spec = MlaSpec::new(
            shape::N_HEAD as usize,
            shape::Q_LORA_RANK as usize,
            shape::KV_LORA_RANK as usize,
            shape::KEY_LENGTH_MLA as usize,
            shape::VALUE_LENGTH_MLA as usize,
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
        Ok(Self {
            spec,
            matrices,
            q_a_norm: gguf.read_tensor_f32(&name("attn_q_a_norm.weight"), &[shape::Q_LORA_RANK])?,
            kv_a_norm: gguf
                .read_tensor_f32(&name("attn_kv_a_norm.weight"), &[shape::KV_LORA_RANK])?,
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

    fn weights(&self) -> MlaWeights<'_> {
        MlaWeights {
            q_a: self.matrix("attn_q_a"),
            q_a_norm: &self.q_a_norm,
            q_b: self.matrix("attn_q_b"),
            kv_a: self.matrix("attn_kv_a_mqa"),
            kv_a_norm: &self.kv_a_norm,
            k_b: self.matrix("attn_k_b"),
            v_b: self.matrix("attn_v_b"),
            out: self.matrix("attn_output"),
        }
    }
}

/// Runs the three dumped steps of `data/mla/tokens-<prompt>` and checks every tensor.
fn check(prompt: usize) -> TestResult {
    let layer = Layer::load()?;
    let w = layer.weights();
    let spec = layer.spec;
    let heads = spec.heads();
    let latent = spec.latent();
    let (key, value) = (
        shape::KEY_LENGTH_MLA as usize,
        shape::VALUE_LENGTH_MLA as usize,
    );
    let (hidden, q_rank) = (shape::N_EMBD as usize, shape::Q_LORA_RANK as usize);
    let component = format!("mla/tokens-{prompt}");
    let dumps = Dumps::open(&component)?;
    let mut cache: Vec<u16> = Vec::new();
    let mut cells = 0;
    let mut pos = 0;

    for (step, tokens) in [(0, prompt), (1, 1), (2, 1)] {
        let get = |n: &str| -> Result<(Vec<f32>, [usize; 4]), Box<dyn Error>> {
            dumps.get(step, &format!("{n}-{LAYER}"), 0)
        };
        let (input, _) = get("attn_norm")?;
        let (q_resid, _) = get("q_resid")?;
        let (q_heads, q_dims) = get("mla_q")?;
        let (q_absorbed, _) = get("q_absorbed")?;
        let (kv, _) = get("kv_cmpr")?;
        let (mask, mask_dims) = get("mla_mask")?;
        let (fattn, _) = get("mla_fattn")?;
        let (values, _) = get("fattn_mla")?;
        let (kqv_out, _) = get("kqv_out")?;
        let (attn_out, _) = get("attn_out")?;
        assert_eq!(input.len(), tokens * hidden, "{component} step {step}");
        assert_eq!(q_dims, [key, tokens, heads, 1], "{component} step {step}");
        assert_eq!(mask_dims[1], tokens, "{component} step {step}");

        // The cache view spans the fork's n_kv cells; the new tokens take the next cells.
        if cells == 0 {
            cells = mask_dims[0];
            cache = vec![0; cells * latent];
        }
        assert_eq!(
            mask_dims[0], cells,
            "{component} step {step}: cache view size"
        );

        let mut queries = vec![0.0; tokens * heads * latent];
        for t in 0..tokens {
            let what = format!("{component} step {step} token {t}");
            let p = spec.project(&w, &input[t * hidden..(t + 1) * hidden])?;
            assert_eq!(
                bits(&p.q_resid),
                bits(&q_resid[t * q_rank..(t + 1) * q_rank]),
                "q_resid, {what}"
            );
            for h in 0..heads {
                let want = &q_heads[(h * tokens + t) * key..][..key];
                assert_eq!(
                    bits(&p.q[h * key..(h + 1) * key]),
                    bits(want),
                    "q head {h}, {what}"
                );
            }
            let row = t * heads * latent..(t + 1) * heads * latent;
            assert_eq!(
                bits(&p.q_absorbed),
                bits(&q_absorbed[row.clone()]),
                "q_absorbed, {what}"
            );
            assert_eq!(
                bits(&p.latent),
                bits(&kv[t * latent..(t + 1) * latent]),
                "latent, {what}"
            );
            latent_to_cache(&p.latent, &mut cache[(pos + t) * latent..][..latent])?;
            queries[row].copy_from_slice(&p.q_absorbed);
        }
        pos += tokens;

        let attends: Vec<bool> = mask
            .iter()
            .map(|&m| {
                assert!(m == 0.0 || m == f32::NEG_INFINITY, "mask value {m}");
                m == 0.0
            })
            .collect();
        let mut attn = vec![0.0; queries.len()];
        spec.attend(&queries, &cache, &attends, NonZeroUsize::MIN, &mut attn)?;
        let path = if tokens >= FA_TILE { "tiled" } else { "rows" };
        assert_eq!(
            bits(&attn),
            bits(&fattn),
            "attention ({path}), {component} step {step}"
        );

        for t in 0..tokens {
            let what = format!("{component} step {step} token {t}");
            let mut v = vec![0.0; heads * value];
            let mut out = vec![0.0; hidden];
            spec.output(
                &w,
                &attn[t * heads * latent..(t + 1) * heads * latent],
                &mut v,
                &mut out,
            )?;
            for h in 0..heads {
                let want = &values[(h * tokens + t) * value..][..value];
                assert_eq!(
                    bits(&v[h * value..(h + 1) * value]),
                    bits(want),
                    "v_b head {h}, {what}"
                );
            }
            assert_eq!(
                bits(&v),
                bits(&kqv_out[t * heads * value..(t + 1) * heads * value]),
                "kqv_out, {what}"
            );
            assert_eq!(
                bits(&out),
                bits(&attn_out[t * hidden..(t + 1) * hidden]),
                "attn_out, {what}"
            );
        }
    }

    // The fork's cache after the last step, every cell of the view (unused cells are zero).
    let (want, dims) = dumps.get(2, &format!("mla_cache-{LAYER}"), 0)?;
    assert_eq!(dims, [latent, cells, 1, 1]);
    let want: Vec<u16> = want.iter().map(|&v| f32_to_f16(v)).collect();
    assert_eq!(cache, want, "{component}: latent cache");
    Ok(())
}

#[test]
fn one_token_prompt_matches_the_fork() -> TestResult {
    check(1)
}

#[test]
fn three_token_prompt_matches_the_fork() -> TestResult {
    check(3)
}

#[test]
fn four_token_prompt_matches_the_fork() -> TestResult {
    check(4)
}

#[test]
fn five_token_prompt_matches_the_fork() -> TestResult {
    check(5)
}

#[test]
fn prompt_past_the_indexer_budget_matches_the_fork() -> TestResult {
    check(37)
}

#[test]
fn tiled_prompt_matches_the_fork() -> TestResult {
    check(64)
}

#[test]
fn tiled_prompt_over_three_cache_tiles_matches_the_fork() -> TestResult {
    check(131)
}

/// One `fattndump` case: `n` queries of `heads` heads at the real latent width over `cells` cells,
/// the queries up to `last + i` seeing their cells; the inputs are rebuilt from `h` as
/// `fattndump.cpp` builds them, the output is the fork's.
fn check_wide(
    case: &str,
    n: usize,
    heads: usize,
    cells: usize,
    last: usize,
    threads: usize,
) -> TestResult {
    const LATENT: usize = 512;
    let spec = MlaSpec::new(heads, 1, LATENT, 256, 256, 1e-6)?;
    let dumps = Dumps::open("mla/wide")?;
    let (want, dims) = dumps.get::<f32>(0, &format!("{case}_out"), 0)?;
    assert_eq!(dims, [LATENT, heads, n, 1]);
    let hv = |c: usize| h(u32::try_from(c).unwrap_or(u32::MAX));
    // `attend` takes [query][head][latent] rows; fattndump's q is [latent, query, head].
    let mut queries = vec![0.0; n * heads * LATENT];
    for (r, row) in queries.as_chunks_mut::<LATENT>().0.iter_mut().enumerate() {
        let (i, hd) = (r / heads, r % heads);
        for (d, q) in row.iter_mut().enumerate() {
            *q = 2.0 * hv(d + LATENT * (i + n * hd));
        }
    }
    let cache: Vec<u16> = (0..cells * LATENT)
        .map(|j| f32_to_f16(2.0 * hv(j + (1 << 24))))
        .collect();
    let attends: Vec<bool> = (0..n * cells)
        .map(|j| {
            let (i, c) = (j / cells, j % cells);
            i % 7 != 5 && c <= last + i && hv(c + 4096 * i + (1 << 25)) > -0.4
        })
        .collect();
    let mut out = vec![0.0; queries.len()];
    let threads = NonZeroUsize::new(threads).ok_or("no threads")?;
    spec.attend(&queries, &cache, &attends, threads, &mut out)?;
    assert_eq!(bits(&out), bits(&want), "{case}");
    assert!(out.iter().any(|&v| v != 0.0), "{case}: all zero");
    Ok(())
}

#[test]
fn real_width_queries_one_at_a_time_match_the_fork() -> TestResult {
    check_wide("rows", 6, 64, 300, 150, 1)
}

#[test]
fn real_width_tiled_queries_match_the_fork() -> TestResult {
    check_wide("tiled", 64, 2, 200, 150, 1)
}

#[test]
fn real_width_split_kv_on_one_thread_matches_the_fork() -> TestResult {
    check_wide("split1", 1, 64, 700, 600, 1)
}

#[test]
fn real_width_split_kv_on_four_threads_matches_the_fork() -> TestResult {
    check_wide("split4", 1, 64, 700, 600, 4)
}

#[test]
fn real_width_split_kv_on_sixteen_threads_matches_the_fork() -> TestResult {
    check_wide("split16", 1, 64, 700, 600, 16)
}

#[test]
fn real_width_split_kv_from_exactly_512_cells_matches_the_fork() -> TestResult {
    check_wide("edge4", 1, 64, 512, 511, 4)
}

#[test]
fn real_width_queries_over_many_cells_do_not_split() -> TestResult {
    check_wide("few4", 4, 8, 700, 600, 4)
}
