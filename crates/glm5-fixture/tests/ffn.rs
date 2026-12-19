//! fwe-core's GLM FFN blocks against the fork CPU build.
//!
//! `data/ffn/layers/` holds the fork's FFN tensors of the tiny GGUF (`tools/glm5-ref/dump_ops.sh`
//! with `TOKENS` 64): the first 64 tokens of the 131-token gold prompt as one batch (step 0), then
//! two decode steps, so 66 recorded tokens per layer. Layers 0 to 2 are dense; layers 3 to 7 are
//! MoE and cover every routed expert type pair of the fixture. Starting from each token's dumped
//! FFN input (`ffn_norm`), the router's logits, expert ids, divisor and weights, the routed sum,
//! the shared expert and the layer output are compared bit for bit.
//!
//! None of those values reaches the SwiGLU clamp, so `data/ffn/clamp/` holds
//! `tools/glm5-ref/clampdump.cpp`'s output: the fork's `ggml_swiglu_clamp` on a built row with
//! values on, inside and past both limits, and layer 0's dense FFN on built inputs scaled until
//! most gate and up values are clamped.

mod common;

use std::error::Error;

use common::{Dumps, bits};

use fwe_core::ggml_dot::{DotMatrix, DotWeight};
use fwe_core::ggml_ops::swiglu_clamp;
use fwe_core::glm5_ffn::{ExpertStack, Glm5Moe, Glm5Router, RoutedExperts, SwiGlu};
use fwe_formats::gguf::{GgufFile, GgufValue};
use fwe_glm5_fixture::{shape, tiny_glm5_gguf};

type TestResult = Result<(), Box<dyn Error>>;

const HIDDEN: usize = shape::N_EMBD as usize;
const EXPERTS: usize = shape::N_EXPERT as usize;
const DENSE_LAYERS: [usize; 3] = [0, 1, 2];
const MOE_LAYERS: [usize; 5] = [3, 4, 5, 6, 7];
/// Recorded tokens per layer: 64 in the prompt batch, then one per decode step.
const TOKENS: usize = 66;

/// The tiny GGUF's tensors and FFN metadata, read once per test.
struct Model {
    gguf: GgufFile,
    _dir: tempfile::TempDir,
}

/// One quantized matrix (or expert stack) as read from the GGUF.
struct Matrix {
    weight: DotWeight,
    data: Vec<u8>,
}

impl Matrix {
    fn dot(&self) -> DotMatrix<'_> {
        DotMatrix::new(self.weight, &self.data)
    }

    fn stack(&self) -> Result<ExpertStack<'_>, Box<dyn Error>> {
        Ok(ExpertStack::new(self.weight, &self.data, EXPERTS)?)
    }
}

impl Model {
    fn open() -> Result<Self, Box<dyn Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("tiny.gguf");
        std::fs::write(&path, tiny_glm5_gguf()?)?;
        Ok(Self {
            gguf: GgufFile::open(&path)?,
            _dir: dir,
        })
    }

    fn meta(&self, key: &str) -> Result<&GgufValue, Box<dyn Error>> {
        Ok(self
            .gguf
            .metadata()
            .get(&format!("glm5-next.{key}"))
            .ok_or_else(|| format!("missing {key}"))?)
    }

    fn count(&self, key: &str) -> Result<usize, Box<dyn Error>> {
        let v = self.meta(key)?.as_u64().ok_or("not an integer")?;
        Ok(usize::try_from(v)?)
    }

    /// Layer `layer`'s entry of the per-layer clamp array `key`.
    fn clamp(&self, key: &str, layer: usize) -> Result<f32, Box<dyn Error>> {
        let GgufValue::Array(values) = self.meta(key)? else {
            return Err(format!("{key} is not an array").into());
        };
        let v = values
            .get(layer)
            .and_then(GgufValue::as_f64)
            .ok_or_else(|| format!("{key}[{layer}]"))?;
        Ok(v as f32)
    }

    fn matrix(&mut self, layer: usize, name: &str) -> Result<Matrix, Box<dyn Error>> {
        let n = format!("blk.{layer}.{name}.weight");
        let qtype = self
            .gguf
            .tensor(&n)
            .ok_or_else(|| format!("no {n}"))?
            .ggml_type()
            .to_core_quant_type()?;
        Ok(Matrix {
            weight: DotWeight::try_from(qtype)?,
            data: self.gguf.read_tensor_bytes(&n, 1 << 24)?,
        })
    }
}

/// Values `[i * width, (i + 1) * width)` of `v`: token `i` of a dump whose rows are `width` wide.
fn row<T>(v: &[T], width: usize, i: usize) -> &[T] {
    &v[i * width..(i + 1) * width]
}

/// Runs `per_token(step, token, dumps)` over every recorded token of `layer`'s FFN input and
/// returns how many there were.
fn for_each_token(
    dumps: &Dumps,
    layer: usize,
    mut per_token: impl FnMut(usize, usize, &[f32]) -> TestResult,
) -> Result<usize, Box<dyn Error>> {
    let mut tokens = 0;
    for step in 0..3 {
        let (input, dims) = dumps.get(step, &format!("ffn_norm-{layer}"), 0)?;
        assert_eq!(dims[0], HIDDEN);
        for t in 0..dims[1] {
            per_token(step, t, row(&input, HIDDEN, t))?;
            tokens += 1;
        }
    }
    Ok(tokens)
}

#[test]
fn dense_ffn_matches_the_fork_cpu_build() -> TestResult {
    let mut model = Model::open()?;
    let dumps = Dumps::open("ffn/layers")?;
    let inter = model.count("feed_forward_length")?;
    for layer in DENSE_LAYERS {
        let [gate, up, down] = ["ffn_gate", "ffn_up", "ffn_down"].map(|m| model.matrix(layer, m));
        let (gate, up, down) = (gate?, up?, down?);
        let limit = model.clamp("swiglu_clamp_shexp", layer)?;
        let ffn = SwiGlu::new(gate.dot(), up.dot(), down.dot(), HIDDEN, inter, limit)?;
        let mut out = vec![0.0_f32; HIDDEN];
        let tokens = for_each_token(&dumps, layer, |step, t, x| {
            let (want, _) = dumps.get(step, &format!("ffn_out-{layer}"), 0)?;
            ffn.forward(x, &mut out)?;
            assert_eq!(
                bits(&out),
                bits(row(&want, HIDDEN, t)),
                "layer {layer} step {step} token {t}"
            );
            Ok(())
        })?;
        assert_eq!(tokens, TOKENS);
    }
    Ok(())
}

#[test]
fn moe_ffn_matches_the_fork_cpu_build() -> TestResult {
    let mut model = Model::open()?;
    let dumps = Dumps::open("ffn/layers")?;
    let top_k = model.count("expert_used_count")?;
    let inter = model.count("expert_feed_forward_length")?;
    let scale = model
        .meta("expert_weights_scale")?
        .as_f64()
        .ok_or("scale")? as f32;
    for layer in MOE_LAYERS {
        let p = |t: &str| format!("blk.{layer}.{t}");
        let router_w = model
            .gguf
            .read_tensor_f32(&p("ffn_gate_inp.weight"), &[HIDDEN as u64, EXPERTS as u64])?;
        let bias = model
            .gguf
            .read_tensor_f32(&p("exp_probs_b.bias"), &[EXPERTS as u64])?;
        let [g, u, d, sg, su, sd] = [
            "ffn_gate_exps",
            "ffn_up_exps",
            "ffn_down_exps",
            "ffn_gate_shexp",
            "ffn_up_shexp",
            "ffn_down_shexp",
        ]
        .map(|m| model.matrix(layer, m));
        let (g, u, d, sg, su, sd) = (g?, u?, d?, sg?, su?, sd?);
        let router = Glm5Router::new(&router_w, &bias, HIDDEN, top_k, scale)?;
        let experts = RoutedExperts::new(
            g.stack()?,
            u.stack()?,
            d.stack()?,
            HIDDEN,
            inter,
            model.clamp("swiglu_clamp_exp", layer)?,
        )?;
        let shared_inter = model.count("expert_shared_feed_forward_length")?;
        let shared = SwiGlu::new(
            sg.dot(),
            su.dot(),
            sd.dot(),
            HIDDEN,
            shared_inter,
            model.clamp("swiglu_clamp_shexp", layer)?,
        )?;
        let moe = Glm5Moe::new(router, experts, shared)?;

        let mut logits = vec![0.0_f32; EXPERTS];
        let mut routed = vec![0.0_f32; HIDDEN];
        let mut shexp = vec![0.0_f32; HIDDEN];
        let mut out = vec![0.0_f32; HIDDEN];
        let tokens = for_each_token(&dumps, layer, |step, t, x| {
            let get = |n: &str| dumps.get(step, &format!("{n}-{layer}"), 0);
            let at = format!("layer {layer} step {step} token {t}");

            moe.router().logits(x, &mut logits)?;
            let (want, _) = get("ffn_moe_logits")?;
            assert_eq!(bits(&logits), bits(row(&want, EXPERTS, t)), "logits, {at}");

            let routing = moe.router().select(&logits)?;
            let (ids, _) = dumps.get::<i32>(step, &format!("ffn_moe_topk-{layer}"), 0)?;
            let ids: Vec<usize> = row(&ids, top_k, t)
                .iter()
                .map(|&i| usize::try_from(i))
                .collect::<Result<_, _>>()?;
            assert_eq!(routing.experts(), ids, "expert ids, {at}");
            let (want, _) = get("ffn_moe_weights_sum_clamped")?;
            assert_eq!(
                routing.divisor().to_bits(),
                want[t].to_bits(),
                "divisor, {at}"
            );
            let (want, _) = get("ffn_moe_weights_scaled")?;
            assert_eq!(
                bits(routing.weights()),
                bits(row(&want, top_k, t)),
                "weights, {at}"
            );

            moe.routed(&routing, x, &mut routed)?;
            let (want, _) = get("ffn_moe_out")?;
            assert_eq!(bits(&routed), bits(row(&want, HIDDEN, t)), "routed, {at}");

            moe.shared().forward(x, &mut shexp)?;
            let (want, _) = get("ffn_shexp")?;
            assert_eq!(bits(&shexp), bits(row(&want, HIDDEN, t)), "shared, {at}");

            moe.forward(x, &mut out)?;
            let (want, _) = get("ffn_out")?;
            assert_eq!(bits(&out), bits(row(&want, HIDDEN, t)), "output, {at}");
            Ok(())
        })?;
        assert_eq!(tokens, TOKENS);
    }
    Ok(())
}

/// clampdump.cpp's built values: quantdump.cpp's libm-free activation `h(c)` in `[-1, 1)`.
fn h(c: u32) -> f32 {
    let mut x = c.wrapping_mul(0x9E37_79B1);
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 12;
    ((x >> 8) as i32 - 0x80_0000) as f32 / 8_388_608.0
}

/// clampdump.cpp's special gate values, on, inside and past both limits.
const SPECIAL: [f32; 14] = [
    -1e30, -100.0, -10.5, -10.0, -9.999, -1.0, -0.0, 0.0, 1.0, 9.999, 10.0, 10.5, 100.0, 1e30,
];

#[test]
fn clamped_swiglu_matches_the_fork_cpu_build_past_the_limit() -> TestResult {
    let mut model = Model::open()?;
    let dumps = Dumps::open("ffn/clamp")?;
    let limit = model.clamp("swiglu_clamp_shexp", 0)?;
    // SPECIAL (and clampdump.cpp) place values on, inside and past this limit.
    assert_eq!(limit, 10.0);

    // The op on its own: the built row is the one the fork computed.
    let gate: Vec<f32> = (0..HIDDEN as u32)
        .map(|c| SPECIAL.get(c as usize).copied().unwrap_or(24.0 * h(c)))
        .collect();
    let up: Vec<f32> = (0..HIDDEN as u32).map(|c| 24.0 * h(c + 4096)).collect();
    assert_eq!(bits(&gate), bits(&dumps.get(0, "swiglu_gate", 0)?.0));
    assert_eq!(bits(&up), bits(&dumps.get(0, "swiglu_up", 0)?.0));
    let mut out = vec![0.0_f32; HIDDEN];
    swiglu_clamp(&gate, &up, limit, &mut out)?;
    assert_eq!(bits(&out), bits(&dumps.get(0, "swiglu_out", 0)?.0));

    // Layer 0's dense FFN on inputs scaled by 4, 16 and 64.
    let inter = model.count("feed_forward_length")?;
    let [g, u, d] = ["ffn_gate", "ffn_up", "ffn_down"].map(|m| model.matrix(0, m));
    let (g, u, d) = (g?, u?, d?);
    let ffn = SwiGlu::new(g.dot(), u.dot(), d.dot(), HIDDEN, inter, limit)?;
    let (x_want, dims) = dumps.get(0, "ffn_x", 0)?;
    let [gate_want, up_want, act_want, out_want] =
        ["ffn_gate", "ffn_up", "ffn_swiglu", "ffn_out"].map(|n| dumps.get(0, n, 0));
    let (gate_want, up_want) = (gate_want?.0, up_want?.0);
    let (act_want, out_want) = (act_want?.0, out_want?.0);
    let (mut gate, mut up, mut act) = (vec![0.0; inter], vec![0.0; inter], vec![0.0; inter]);
    let mut clamped = 0;
    let mut scale = 1.0_f32;
    for j in 0..dims[1] {
        scale *= 4.0;
        let x: Vec<f32> = (0..HIDDEN)
            .map(|c| scale * h((c + HIDDEN * j) as u32))
            .collect();
        assert_eq!(bits(&x), bits(row(&x_want, HIDDEN, j)), "input {j}");
        ffn.activate(&x, &mut gate, &mut up, &mut act)?;
        assert_eq!(bits(&gate), bits(row(&gate_want, inter, j)), "gate {j}");
        assert_eq!(bits(&up), bits(row(&up_want, inter, j)), "up {j}");
        assert_eq!(bits(&act), bits(row(&act_want, inter, j)), "act {j}");
        ffn.forward(&x, &mut out)?;
        assert_eq!(bits(&out), bits(row(&out_want, HIDDEN, j)), "out {j}");
        clamped += gate.iter().filter(|&&v| v > limit).count();
        clamped += up.iter().filter(|&&v| v.abs() > limit).count();
    }
    // The fixture is only worth its name if the clamp really bites.
    assert!(clamped > inter, "only {clamped} values past the limit");
    Ok(())
}
