//! fwe-core's KDA layer against the fork CPU build's op dumps.
//!
//! `data/kda/` holds the fork's tensors of layer 0 (a KDA layer) for the tiny GGUF
//! (`tools/glm5-ref/dump_ops.sh`): three prompt tokens as one batch (step 0), then two decode
//! steps, for one sequence (`one-sequence/`) and for four sequences sharing every batch
//! (`four-sequences/`, sequence 0 being the one-sequence prompt). Starting from the dumped layer
//! input, every token of every sequence runs through each step on its own (conv windows, SiLU
//! outputs, forget gate, beta, normalised q and k, attention output, output norm and gate, layer
//! output) and through [`KdaState::forward`]; each is compared bit for bit, and so is `S` after
//! every step.

mod common;

use std::error::Error;

use common::{Dumps, bits};

use fwe_core::ggml_dot::{DotMatrix, DotWeight};
use fwe_core::ggml_ops::sigmoid;
use fwe_core::kda::{GateForm, KDA_CONV_KERNEL, KdaProjection, KdaSpec, KdaState, KdaWeights};
use fwe_formats::gguf::GgufFile;
use fwe_glm5_fixture::{shape, tiny_glm5_gguf};

type TestResult = Result<(), Box<dyn Error>>;

const LAYER: usize = 0;

/// Layer 0's KDA tensors, read from the tiny GGUF.
struct Layer {
    spec: KdaSpec,
    matrices: Vec<(DotWeight, Vec<u8>)>,
    conv: [Vec<f32>; 3],
    dt_bias: Vec<f32>,
    ssm_a: Vec<f32>,
    norm: Vec<f32>,
}

/// Order of [`Layer::matrices`].
const MATRICES: [&str; 9] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "ssm_f_a",
    "ssm_f_b",
    "ssm_beta",
    "ssm_g_a",
    "ssm_g_b",
    "attn_output",
];

impl Layer {
    fn load() -> Result<Self, Box<dyn Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("tiny.gguf");
        std::fs::write(&path, tiny_glm5_gguf()?)?;
        let mut gguf = GgufFile::open(&path)?;
        let meta = |key: &str| -> Result<f32, Box<dyn Error>> {
            let v = gguf
                .metadata()
                .get(&format!("glm5-next.{key}"))
                .and_then(|v| v.as_f64())
                .ok_or_else(|| format!("missing {key}"))?;
            Ok(v as f32)
        };
        let spec = KdaSpec::new(
            shape::N_HEAD as usize,
            shape::KDA_HEAD_DIM as usize,
            GateForm::LowerBoundSigmoid {
                bound: meta("kda.gate_lower_bound")?,
            },
            meta("attention.layer_norm_rms_epsilon")?,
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
        let inner = spec.inner() as u64;
        let mut conv_of = |x: &str| {
            gguf.read_tensor_f32(
                &name(&format!("ssm_conv1d_{x}.weight")),
                &[KDA_CONV_KERNEL as u64, 1, inner],
            )
        };
        let conv = [conv_of("q")?, conv_of("k")?, conv_of("v")?];
        Ok(Self {
            conv,
            dt_bias: gguf.read_tensor_f32(&name("ssm_dt.bias"), &[inner])?,
            ssm_a: gguf.read_tensor_f32(&name("ssm_a"), &[shape::N_HEAD])?,
            norm: gguf.read_tensor_f32(&name("ssm_norm.weight"), &[shape::KDA_HEAD_DIM])?,
            spec,
            matrices,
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

    fn weights(&self) -> KdaWeights<'_> {
        KdaWeights {
            q: self.matrix("attn_q"),
            k: self.matrix("attn_k"),
            v: self.matrix("attn_v"),
            q_conv: &self.conv[0],
            k_conv: &self.conv[1],
            v_conv: &self.conv[2],
            f_a: self.matrix("ssm_f_a"),
            f_b: self.matrix("ssm_f_b"),
            dt_bias: &self.dt_bias,
            ssm_a: &self.ssm_a,
            beta: self.matrix("ssm_beta"),
            g_a: self.matrix("ssm_g_a"),
            g_b: self.matrix("ssm_g_b"),
            norm: &self.norm,
            out: self.matrix("attn_output"),
        }
    }
}

/// Values `[i * width, (i + 1) * width)` of `v`: token `i` of a dump whose rows are `width` wide.
/// The fork orders a step's tokens by sequence, then position.
fn row(v: &[f32], width: usize, i: usize) -> &[f32] {
    &v[i * width..(i + 1) * width]
}

/// Runs the dumped steps of `component` with `seqs` sequences and checks every tensor.
fn check(component: &str, seqs: usize) -> TestResult {
    let layer = Layer::load()?;
    let w = layer.weights();
    let spec = layer.spec;
    let (inner, hidden) = (spec.inner(), shape::N_EMBD as usize);
    let dumps = Dumps::open(component)?;
    let mut states: Vec<Box<KdaState>> = (0..seqs).map(|_| KdaState::new_boxed(spec)).collect();

    for (step, tokens) in [(0, 3), (1, 1), (2, 1)] {
        // Every dump holds exactly the rows the step ran: tokens of all sequences, the conv
        // input's channels of all sequences, or one state per sequence.
        let get = |n: &str| -> Result<Vec<f32>, Box<dyn Error>> {
            let (v, _) = dumps.get(step, &format!("{n}-{LAYER}"), 0)?;
            let d = spec.head_dim();
            let want = match n {
                "attn_norm" | "kda_out" => seqs * tokens * hidden,
                "kda_beta" => seqs * tokens * spec.heads(),
                "new_state" => seqs * spec.heads() * d * d,
                n if n.ends_with("_conv_x") => seqs * inner * (tokens + KDA_CONV_KERNEL - 1),
                _ => seqs * tokens * inner,
            };
            assert_eq!(v.len(), want, "{n} at step {step}");
            Ok(v)
        };
        let input = get("attn_norm")?;
        let conv_x: Vec<Vec<f32>> = ["q", "k", "v"]
            .iter()
            .map(|x| get(&format!("kda_{x}_conv_x")))
            .collect::<Result<_, _>>()?;
        let conv_out: Vec<Vec<f32>> = ["q", "k", "v"]
            .iter()
            .map(|x| get(&format!("kda_{x}_conv")))
            .collect::<Result<_, _>>()?;
        let (g_want, beta_want) = (get("kda_g1")?, get("kda_beta")?);
        let (q_want, k_want) = (get("kda_q_l2")?, get("kda_k_l2")?);
        let (o_want, normed_want) = (get("kda_scan_out")?, get("kda_normed")?);
        let (g2_want, out_want) = (get("kda_g2")?, get("kda_out")?);
        let gated_want = get("kda_gated")?;
        let state_want = get("new_state")?;
        let window = tokens + KDA_CONV_KERNEL - 1;

        for (seq, state) in states.iter_mut().enumerate() {
            for t in 0..tokens {
                let i = seq * tokens + t;
                let what = format!("{component} step {step} sequence {seq} token {t}");
                let x = row(&input, hidden, i);
                let mut parts = state.clone();
                let mut proj = vec![0.0; inner];
                let mut conv = [vec![0.0; inner], vec![0.0; inner], vec![0.0; inner]];
                for (pi, (p, m)) in [
                    (KdaProjection::Q, w.q),
                    (KdaProjection::K, w.k),
                    (KdaProjection::V, w.v),
                ]
                .into_iter()
                .enumerate()
                {
                    // The fork's conv input for this sequence: [channel][window], the conv
                    // state first, then the step's new columns.
                    let fork = row(&conv_x[pi], inner * window, seq);
                    let history: Vec<f32> = fork
                        .chunks_exact(window)
                        .flat_map(|c| c[t..t + KDA_CONV_KERNEL - 1].iter().copied())
                        .collect();
                    assert_eq!(
                        bits(parts.conv_window(p)),
                        bits(&history),
                        "{what}: {p:?} conv window"
                    );
                    m.mat_vec(x, &mut proj)?;
                    let new: Vec<f32> = fork
                        .chunks_exact(window)
                        .map(|c| c[t + KDA_CONV_KERNEL - 1])
                        .collect();
                    assert_eq!(bits(&proj), bits(&new), "{what}: {p:?} projection");
                    parts.conv_silu(p, &proj, w_conv(&w, p), &mut conv[pi])?;
                    assert_eq!(
                        bits(&conv[pi]),
                        bits(row(&conv_out[pi], inner, i)),
                        "{what}: {p:?} conv + silu"
                    );
                }

                let mut low = vec![0.0; spec.head_dim()];
                let mut f = vec![0.0; inner];
                w.f_a.mat_vec(x, &mut low)?;
                w.f_b.mat_vec(&low, &mut f)?;
                let mut g = vec![0.0; inner];
                spec.gate(&f, w.dt_bias, w.ssm_a, &mut g)?;
                assert_eq!(bits(&g), bits(row(&g_want, inner, i)), "{what}: gate");
                let mut beta = vec![0.0; spec.heads()];
                w.beta.mat_vec(x, &mut beta)?;
                let beta: Vec<f32> = beta.into_iter().map(sigmoid).collect();
                assert_eq!(
                    bits(&beta),
                    bits(row(&beta_want, spec.heads(), i)),
                    "{what}: beta"
                );

                let (mut q, mut k) = (vec![0.0; inner], vec![0.0; inner]);
                spec.l2_norm(&conv[0], &mut q)?;
                spec.l2_norm(&conv[1], &mut k)?;
                assert_eq!(bits(&q), bits(row(&q_want, inner, i)), "{what}: q l2");
                assert_eq!(bits(&k), bits(row(&k_want, inner, i)), "{what}: k l2");

                let mut o = vec![0.0; inner];
                parts.delta_rule(&q, &k, &conv[2], &g, &beta, &mut o)?;
                assert_eq!(
                    bits(&o),
                    bits(row(&o_want, inner, i)),
                    "{what}: scan output"
                );

                let mut gate2 = vec![0.0; inner];
                w.g_a.mat_vec(x, &mut low)?;
                w.g_b.mat_vec(&low, &mut gate2)?;
                assert_eq!(bits(&gate2), bits(row(&g2_want, inner, i)), "{what}: g2");
                let mut gated = vec![0.0; inner];
                spec.output_norm(&o, w.norm, &mut gated)?;
                assert_eq!(
                    bits(&gated),
                    bits(row(&normed_want, inner, i)),
                    "{what}: output norm"
                );
                spec.output_gate(&mut gated, &gate2)?;
                assert_eq!(
                    bits(&gated),
                    bits(row(&gated_want, inner, i)),
                    "{what}: output gate"
                );
                let mut out = vec![0.0; hidden];
                w.out.mat_vec(&gated, &mut out)?;
                assert_eq!(
                    bits(&out),
                    bits(row(&out_want, hidden, i)),
                    "{what}: output"
                );

                let mut whole = vec![0.0; hidden];
                state.forward(&w, x, &mut whole)?;
                assert_eq!(bits(&whole), bits(&out), "{what}: forward");
                assert_eq!(
                    bits(state.recurrent_state()),
                    bits(parts.recurrent_state()),
                    "{what}: forward state"
                );
                for p in [KdaProjection::Q, KdaProjection::K, KdaProjection::V] {
                    assert_eq!(
                        bits(state.conv_window(p)),
                        bits(parts.conv_window(p)),
                        "{what}: {p:?}"
                    );
                }
            }
            let d = spec.head_dim();
            assert_eq!(
                bits(state.recurrent_state()),
                bits(row(&state_want, spec.heads() * d * d, seq)),
                "{component} step {step} sequence {seq}: state"
            );
        }
    }
    Ok(())
}

fn w_conv<'a>(w: &KdaWeights<'a>, p: KdaProjection) -> &'a [f32] {
    match p {
        KdaProjection::Q => w.q_conv,
        KdaProjection::K => w.k_conv,
        KdaProjection::V => w.v_conv,
    }
}

#[test]
fn kda_layer_matches_the_fork_cpu_build_for_one_sequence() -> TestResult {
    check("kda/one-sequence", 1)
}

#[test]
fn kda_layer_matches_the_fork_cpu_build_for_four_sequences() -> TestResult {
    check("kda/four-sequences", 4)
}
