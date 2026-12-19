//! fwe-core's hyper-connection residual stream against the fork CPU build's op dumps.
//!
//! `data/mhc/` holds the fork's tensors for the tiny GGUF (`tools/glm5-ref/dump_ops.sh`): three
//! prompt tokens as one batch (step 0), then two decode steps. For layers 0 (KDA, dense FFN) and 3
//! (DSA, MoE), before the mixer and before the FFN, the test rebuilds the projection input and
//! output, `pre`, `post`, `comb`, the collapse and the rebuilt streams from the dumped residual and
//! mixer or FFN output, and checks every value bit for bit; then the trunk exit (stream mean and
//! final norm) from the last layer's streams.

use std::collections::HashMap;
use std::error::Error;
use std::path::{Path, PathBuf};

use fwe_core::ggml_dot::{DotWeight, mat_vec};
use fwe_core::ggml_ops::rms_norm;
use fwe_core::glm5::{Glm5Mixer, Glm5Spec, HC_MIX, HC_STREAMS, McHyperConnection};
use fwe_formats::gguf::GgufFile;
use fwe_glm5_fixture::{is_kda_layer, shape, tiny_glm5_gguf};

type TestResult = Result<(), Box<dyn Error>>;

/// The fork's dumps: file name to (dims, values).
struct Dumps {
    dir: PathBuf,
    dims: HashMap<String, [usize; 4]>,
}

impl Dumps {
    fn open() -> Result<Self, Box<dyn Error>> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mhc");
        let manifest = std::fs::read_to_string(dir.join("manifest.tsv"))?;
        let mut dims = HashMap::new();
        for line in manifest.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            let [file, _, "f32", a, b, c, d] = f[..] else {
                return Err(format!("bad manifest line {line}").into());
            };
            dims.insert(
                file.to_owned(),
                [a.parse()?, b.parse()?, c.parse()?, d.parse()?],
            );
        }
        Ok(Self { dir, dims })
    }

    /// Tensor `name` (occurrence `k` within the evaluation) of decode step `step`.
    fn get(
        &self,
        step: usize,
        name: &str,
        k: usize,
    ) -> Result<(Vec<f32>, [usize; 4]), Box<dyn Error>> {
        let file = if k == 0 {
            format!("p0-s{step}-{name}.bin")
        } else {
            format!("p0-s{step}-{name}.{k}.bin")
        };
        let dims = *self
            .dims
            .get(&file)
            .ok_or_else(|| format!("no dump {file}"))?;
        let bytes = std::fs::read(self.dir.join(&file))?;
        let values: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(values.len(), dims.iter().product::<usize>(), "{file}");
        Ok((values, dims))
    }
}

struct Model {
    gguf: GgufFile,
    spec: Glm5Spec,
    _dir: tempfile::TempDir,
}

fn meta_f32(gguf: &GgufFile, key: &str) -> Result<f32, Box<dyn Error>> {
    let v = gguf
        .metadata()
        .get(&format!("glm5-next.{key}"))
        .and_then(|v| v.as_f64())
        .ok_or_else(|| format!("missing {key}"))?;
    Ok(v as f32)
}

fn model() -> Result<Model, Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("tiny.gguf");
    std::fs::write(&path, tiny_glm5_gguf()?)?;
    let gguf = GgufFile::open(&path)?;
    let mixers = (0..shape::N_LAYER)
        .map(|il| {
            if is_kda_layer(il) {
                Glm5Mixer::Kda
            } else {
                Glm5Mixer::Dsa
            }
        })
        .collect();
    let iterations = gguf
        .metadata()
        .get("glm5-next.hyper_connection.sinkhorn_iterations")
        .and_then(|v| v.as_u64())
        .ok_or("missing sinkhorn_iterations")?;
    let spec = Glm5Spec::new(
        shape::N_EMBD as usize,
        mixers,
        shape::N_DENSE_LEAD as usize,
        shape::N_NEXTN as usize,
        meta_f32(&gguf, "attention.layer_norm_rms_epsilon")?,
        meta_f32(&gguf, "hyper_connection.epsilon")?,
        u32::try_from(iterations)?,
    )?;
    Ok(Model {
        gguf,
        spec,
        _dir: dir,
    })
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The fork's tensors around one hyper-connection site for one token.
struct Site {
    residual: Vec<f32>,
    y: Vec<f32>,
    mixes: Vec<f32>,
    pre: Vec<f32>,
    post: Vec<f32>,
    comb: Vec<f32>,
    collapsed: Vec<f32>,
    normed: Vec<f32>,
    combined: Vec<f32>,
}

/// One hyper-connection site: `site` is `hc_attn` or `hc_ffn`.
fn check_site(m: &mut Model, layer: usize, site: &str, want: &Site, what: &str) -> TestResult {
    let (residual, y) = (&want.residual, &want.y);
    let hidden = m.spec.hidden();
    let scale = m
        .gguf
        .read_tensor_f32(&format!("blk.{layer}.{site}_scale.weight"), &[3])?;
    let base = m
        .gguf
        .read_tensor_f32(&format!("blk.{layer}.{site}_base.weight"), &[HC_MIX as u64])?;
    let fn_name = format!("blk.{layer}.{site}_fn.weight");
    let qtype = m
        .gguf
        .tensor(&fn_name)
        .ok_or("no hc_fn")?
        .ggml_type()
        .to_core_quant_type()?;
    let matrix = m.gguf.read_tensor_bytes(&fn_name, 1 << 20)?;
    let hc = McHyperConnection::new(&m.spec, &scale, &base)?;

    let mut normed = vec![0.0; HC_STREAMS * hidden];
    m.spec.hc_normalize(residual, &mut normed)?;
    let mut mixes = [0.0_f32; HC_MIX];
    mat_vec(DotWeight::try_from(qtype)?, &matrix, &normed, &mut mixes)?;
    assert_eq!(bits(&mixes), bits(&want.mixes), "{what}: projection");

    let c = hc.coefficients(&mixes);
    assert_eq!(bits(c.pre()), bits(&want.pre), "{what}: pre");
    assert_eq!(bits(c.post()), bits(&want.post), "{what}: post");
    // The dump is [dst, src]: dst varies fastest.
    let comb: Vec<f32> = (0..HC_STREAMS)
        .flat_map(|s| (0..HC_STREAMS).map(move |d| (s, d)))
        .map(|(s, d)| c.comb()[s][d])
        .collect();
    assert_eq!(bits(&comb), bits(&want.comb), "{what}: comb");

    let mut collapsed = vec![0.0; hidden];
    c.collapse(residual, &mut collapsed)?;
    assert_eq!(bits(&collapsed), bits(&want.collapsed), "{what}: collapse");
    // The mixer's or FFN's input norm, straight from the collapse: pins ggml's RMS sum.
    let norm_name = if site == "hc_attn" {
        "attn_norm"
    } else {
        "ffn_norm"
    };
    let weight = m
        .gguf
        .read_tensor_f32(&format!("blk.{layer}.{norm_name}.weight"), &[hidden as u64])?;
    let mut normed_in = vec![0.0; hidden];
    rms_norm(&collapsed, m.spec.rms_eps(), &mut normed_in)?;
    let normed_in: Vec<f32> = normed_in.iter().zip(&weight).map(|(x, w)| x * w).collect();
    assert_eq!(bits(&normed_in), bits(&want.normed), "{what}: input norm");
    let mut combined = vec![0.0; HC_STREAMS * hidden];
    c.combine(y, residual, &mut combined)?;
    assert_eq!(bits(&combined), bits(&want.combined), "{what}: combine");
    Ok(())
}

#[test]
fn hyper_connections_match_the_fork_cpu_build() -> TestResult {
    let dumps = Dumps::open()?;
    let mut m = model()?;
    let hidden = m.spec.hidden();
    let mut sites = 0;
    for step in 0..3 {
        for (layer, residual_in, mixer_out) in
            [(0, "hc_init", "kda_out-0"), (3, "l_out-2", "attn_out-3")]
        {
            let (residual, dims) = dumps.get(step, residual_in, 0)?;
            let tokens = dims[2];
            let get =
                |name: &str, k: usize| dumps.get(step, &format!("{name}-{layer}"), k).map(|d| d.0);
            let (mixes, pre, post, comb) = (
                get("hc_mixes", 0)?,
                get("hc_pre", 0)?,
                get("hc_post", 0)?,
                get("hc_comb", 0)?,
            );
            let (collapsed, y) = (get("hc_attn_pre", 0)?, dumps.get(step, mixer_out, 0)?.0);
            let mid = get("hc_attn_post", 0)?;
            let (attn_norm, ffn_norm) = (get("attn_norm", 0)?, get("ffn_norm", 0)?);
            let (mixes2, pre2, post2, comb2) = (
                get("hc_mixes", 1)?,
                get("hc_pre", 1)?,
                get("hc_post", 1)?,
                get("hc_comb", 1)?,
            );
            let (collapsed2, y2, out) =
                (get("hc_ffn_pre", 0)?, get("ffn_out", 0)?, get("l_out", 0)?);
            let w = HC_STREAMS * hidden;
            for t in 0..tokens {
                let tok = |v: &[f32], n: usize| v[t * n..(t + 1) * n].to_vec();
                let what = format!("step {step} layer {layer} token {t}");
                let before_mixer = Site {
                    residual: tok(&residual, w),
                    y: tok(&y, hidden),
                    mixes: tok(&mixes, HC_MIX),
                    pre: tok(&pre, HC_STREAMS),
                    post: tok(&post, HC_STREAMS),
                    comb: tok(&comb, HC_STREAMS * HC_STREAMS),
                    collapsed: tok(&collapsed, hidden),
                    normed: tok(&attn_norm, hidden),
                    combined: tok(&mid, w),
                };
                check_site(
                    &mut m,
                    layer,
                    "hc_attn",
                    &before_mixer,
                    &format!("{what} before the mixer"),
                )?;
                let before_ffn = Site {
                    residual: tok(&mid, w),
                    y: tok(&y2, hidden),
                    mixes: tok(&mixes2, HC_MIX),
                    pre: tok(&pre2, HC_STREAMS),
                    post: tok(&post2, HC_STREAMS),
                    comb: tok(&comb2, HC_STREAMS * HC_STREAMS),
                    collapsed: tok(&collapsed2, hidden),
                    normed: tok(&ffn_norm, hidden),
                    combined: tok(&out, w),
                };
                check_site(
                    &mut m,
                    layer,
                    "hc_ffn",
                    &before_ffn,
                    &format!("{what} before the FFN"),
                )?;
                sites += 2;
            }
        }
    }
    assert_eq!(sites, 2 * 2 * (3 + 1 + 1));
    Ok(())
}

#[test]
fn the_trunk_exit_matches_the_fork_cpu_build() -> TestResult {
    let dumps = Dumps::open()?;
    let mut m = model()?;
    let hidden = m.spec.hidden();
    let norm = m
        .gguf
        .read_tensor_f32("output_norm.weight", &[hidden as u64])?;
    for step in 0..3 {
        let (streams, dims) = dumps.get(step, "l_out-44", 0)?;
        // Only the last token reaches the head.
        let last = &streams[(dims[2] - 1) * HC_STREAMS * hidden..];
        let mut mean = vec![0.0; hidden];
        m.spec.hc_mean(last, &mut mean)?;
        assert_eq!(
            bits(&mean),
            bits(&dumps.get(step, "hc_head", 0)?.0),
            "step {step}: stream mean"
        );
        let mut normed = vec![0.0; hidden];
        rms_norm(&mean, m.spec.rms_eps(), &mut normed)?;
        let out: Vec<f32> = normed.iter().zip(&norm).map(|(x, w)| x * w).collect();
        assert_eq!(
            bits(&out),
            bits(&dumps.get(step, "result_norm", 0)?.0),
            "step {step}: final norm"
        );
    }
    Ok(())
}

#[test]
fn the_trunk_entry_matches_the_fork_cpu_build() -> TestResult {
    let dumps = Dumps::open()?;
    let mut m = model()?;
    let hidden = m.spec.hidden();
    let embd = m
        .gguf
        .read_tensor_f32("token_embd.weight", &[hidden as u64, shape::N_VOCAB])?;
    // The three prompt tokens, then the two greedy tokens the fork generated from them.
    for (step, tokens) in [(0, &[7_usize, 104, 201][..]), (1, &[45]), (2, &[169])] {
        let want = dumps.get(step, "hc_init", 0)?.0;
        let mut got = vec![0.0; tokens.len() * HC_STREAMS * hidden];
        for (&tok, out) in tokens.iter().zip(got.chunks_exact_mut(HC_STREAMS * hidden)) {
            m.spec
                .hc_embed(&embd[tok * hidden..(tok + 1) * hidden], out)?;
        }
        assert_eq!(bits(&got), bits(&want), "step {step}");
    }
    Ok(())
}
