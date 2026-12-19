//! GLM-5.3-Flash FFN blocks in the llama.cpp fork's CPU rounding: the clamped SwiGLU of the dense
//! layers, the shared expert and every routed expert ([`SwiGlu`]), the sigmoid router with its
//! selection bias ([`Glm5Router`]), and the MoE block that sums the routed experts and adds the
//! shared one ([`Glm5Moe`]). `docs/spec/glm-5.3-flash/SPEC.md` §8 has the formulas and their
//! sources.
//!
//! This is the GLM reference contract (ggml's aarch64 NEON order, [`crate::ggml_dot`] and
//! [`crate::ggml_ops`]), not the Qwen one in `quant.rs` and `qwen4.rs`: the router is not
//! `qwen4::moe_route_top_k` (softmax first, a different floor), and nothing here is shared with it.
//!
//! Where the fork and the model code round differently, fwe follows the fork:
//! - the normalised weights divide by the plain sum of the selected probabilities, floored at
//!   2^-14 (`ggml_clamp`), with no epsilon added;
//! - the routed experts are summed in `f32` (the model code accumulates in bf16).

use core::cmp::Ordering;
use core::fmt;

use crate::ggml_dot::{DotMatrix, DotWeight};
use crate::ggml_ops::{F32_DOT_STEP, OpError, sigmoid, swiglu_clamp, vec_dot_f32};
use crate::quant::QuantError;

/// The floor of the selected probabilities' sum: 2^-14 (6.103515625e-5), the smallest normal
/// F16, as the fork clamps it (`llama-graph.cpp`, `build_moe_ffn`).
pub const ROUTER_SUM_FLOOR: f32 = 1.0 / 16_384.0;

/// Why an FFN block could not be built or run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FfnError {
    /// A size or count that must be positive is zero, `top_k` exceeds the expert count, a router
    /// width is not a multiple of the f32 dot step, or an expert stack does not split evenly.
    InvalidShape(&'static str),
    /// A clamp limit or scaling factor out of its range.
    BadParameter(&'static str),
    /// A slice has the wrong length.
    Length {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    /// A router input or parameter holds a NaN or an infinity.
    NonFinite(&'static str),
    /// An expert id past the bank.
    NoExpert { id: usize, experts: usize },
    /// A weight matrix's size does not fit its shape.
    Quant(QuantError),
    /// A ggml op refused its input.
    Op(OpError),
}

impl From<QuantError> for FfnError {
    fn from(e: QuantError) -> Self {
        Self::Quant(e)
    }
}

impl From<OpError> for FfnError {
    fn from(e: OpError) -> Self {
        Self::Op(e)
    }
}

impl fmt::Display for FfnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape(what) => write!(f, "invalid FFN shape: {what}"),
            Self::BadParameter(what) => write!(f, "bad FFN parameter: {what}"),
            Self::Length {
                name,
                expected,
                actual,
            } => write!(f, "{name}: expected {expected} values, got {actual}"),
            Self::NonFinite(what) => write!(f, "{what} holds a non-finite value"),
            Self::NoExpert { id, experts } => {
                write!(f, "expert {id} is past the bank of {experts}")
            }
            Self::Quant(e) => write!(f, "{e}"),
            Self::Op(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for FfnError {}

fn check_len(name: &'static str, expected: usize, actual: usize) -> Result<(), FfnError> {
    if expected == actual {
        Ok(())
    } else {
        Err(FfnError::Length {
            name,
            expected,
            actual,
        })
    }
}

fn check_positive(value: f32, what: &'static str) -> Result<f32, FfnError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(FfnError::BadParameter(what))
    }
}

/// The fork clamps only above this limit: at or below it, `build_ffn` and `build_moe_ffn` use the
/// unclamped SwiGLU instead, which no GLM-5.3-Flash layer does.
pub const SWIGLU_MIN_LIMIT: f32 = 1e-6;

fn check_limit(limit: f32) -> Result<f32, FfnError> {
    if limit.is_finite() && limit > SWIGLU_MIN_LIMIT {
        Ok(limit)
    } else {
        Err(FfnError::BadParameter(
            "SwiGLU clamp limit must be finite and above 1e-6",
        ))
    }
}

/// The fork's `build_ffn` with `LLM_FFN_SILU`, `LLM_FFN_PAR` and a clamp limit: `gate` and `up`
/// projections of the input, [`swiglu_clamp`], then the `down` projection. Each projection
/// quantizes its input to the weight's activation format and takes one `vec_dot` per row
/// ([`DotMatrix::mat_vec`]).
#[derive(Debug, Clone, Copy)]
pub struct SwiGlu<'a> {
    gate: DotMatrix<'a>,
    up: DotMatrix<'a>,
    down: DotMatrix<'a>,
    hidden: usize,
    inter: usize,
    limit: f32,
}

impl<'a> SwiGlu<'a> {
    /// `gate` and `up` are `inter` rows of `hidden`, `down` is `hidden` rows of `inter`; `limit` is
    /// the layer's `swiglu_clamp_shexp` (dense and shared) or `swiglu_clamp_exp` (routed) entry.
    pub fn new(
        gate: DotMatrix<'a>,
        up: DotMatrix<'a>,
        down: DotMatrix<'a>,
        hidden: usize,
        inter: usize,
        limit: f32,
    ) -> Result<Self, FfnError> {
        if hidden == 0 || inter == 0 {
            return Err(FfnError::InvalidShape("zero FFN width"));
        }
        gate.check_shape(inter, hidden)?;
        up.check_shape(inter, hidden)?;
        down.check_shape(hidden, inter)?;
        Ok(Self {
            gate,
            up,
            down,
            hidden,
            inter,
            limit: check_limit(limit)?,
        })
    }

    /// Input and output width.
    #[must_use]
    pub const fn hidden(&self) -> usize {
        self.hidden
    }

    /// Width of the gate, up and activation rows.
    #[must_use]
    pub const fn inter(&self) -> usize {
        self.inter
    }

    /// The gate and up projections of `x` and their clamped SwiGLU, each `inter` long.
    pub fn activate(
        &self,
        x: &[f32],
        gate: &mut [f32],
        up: &mut [f32],
        act: &mut [f32],
    ) -> Result<(), FfnError> {
        check_len("FFN input", self.hidden, x.len())?;
        check_len("gate row", self.inter, gate.len())?;
        check_len("up row", self.inter, up.len())?;
        check_len("activation row", self.inter, act.len())?;
        self.up.mat_vec(x, up)?;
        self.gate.mat_vec(x, gate)?;
        swiglu_clamp(gate, up, self.limit, act)?;
        Ok(())
    }

    /// The block's output for one token.
    pub fn forward(&self, x: &[f32], out: &mut [f32]) -> Result<(), FfnError> {
        check_len("FFN output", self.hidden, out.len())?;
        let mut gate = vec![0.0_f32; self.inter];
        let mut up = vec![0.0_f32; self.inter];
        let mut act = vec![0.0_f32; self.inter];
        self.activate(x, &mut gate, &mut up, &mut act)?;
        self.down.mat_vec(&act, out)?;
        Ok(())
    }
}

/// The experts chosen for one token and their weights, in the router's selection order (the
/// order the routed outputs are summed in). Only [`Glm5Router::select`] makes one, so it always
/// holds `top_k` ids of the router's bank, each with its weight.
#[derive(Debug, Clone, PartialEq)]
pub struct Routing {
    experts: Vec<usize>,
    weights: Vec<f32>,
    divisor: f32,
}

impl Routing {
    /// Expert ids, best selection score first.
    #[must_use]
    pub fn experts(&self) -> &[usize] {
        &self.experts
    }

    /// Each expert's sigmoid probability (the selection bias left out), normalised and scaled.
    #[must_use]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// The selected probabilities' sum after the floor: the normalisation divisor.
    #[must_use]
    pub const fn divisor(&self) -> f32 {
        self.divisor
    }
}

/// The sigmoid router (`noaux_tc` with one group): logits from an `f32` matrix, probabilities
/// `sigmoid(logit)`, selection of the `top_k` largest `probability + bias`, weights from the
/// unbiased probabilities divided by their sum and multiplied by `scale`.
///
/// Selection order is descending biased score, then ascending expert id between equal scores.
/// The fork's top-k (`ggml_argsort`, `std::sort`) leaves the order between equal scores
/// unspecified, and the selection order is the order the routed outputs are summed in, so a gold
/// is only valid where the `top_k + 1` largest scores are all different; the fork rig's tie
/// detector checks that for every router column.
#[derive(Debug, Clone, Copy)]
pub struct Glm5Router<'a> {
    weight: &'a [f32],
    bias: &'a [f32],
    hidden: usize,
    top_k: usize,
    scale: f32,
}

impl<'a> Glm5Router<'a> {
    /// `weight` is one row of `hidden` values per expert (`ffn_gate_inp`, kept in `f32`), `bias`
    /// one selection bias per expert (`exp_probs_b`); `scale` is `routed_scaling_factor`.
    pub fn new(
        weight: &'a [f32],
        bias: &'a [f32],
        hidden: usize,
        top_k: usize,
        scale: f32,
    ) -> Result<Self, FfnError> {
        let experts = bias.len();
        if hidden == 0 || experts == 0 {
            return Err(FfnError::InvalidShape("zero router size"));
        }
        if top_k == 0 || top_k > experts {
            return Err(FfnError::InvalidShape("top_k outside 1..=experts"));
        }
        if !hidden.is_multiple_of(F32_DOT_STEP) {
            return Err(FfnError::InvalidShape(
                "router width not a multiple of the f32 dot step",
            ));
        }
        let size = experts
            .checked_mul(hidden)
            .ok_or(FfnError::InvalidShape("router size overflows"))?;
        check_len("router weight", size, weight.len())?;
        if !bias.iter().all(|b| b.is_finite()) {
            return Err(FfnError::NonFinite("router selection bias"));
        }
        Ok(Self {
            weight,
            bias,
            hidden,
            top_k,
            scale: check_positive(scale, "routed scaling factor must be positive and finite")?,
        })
    }

    /// Routed experts in the bank.
    #[must_use]
    pub const fn experts(&self) -> usize {
        self.bias.len()
    }

    /// Experts chosen per token.
    #[must_use]
    pub const fn top_k(&self) -> usize {
        self.top_k
    }

    /// The router logits of `x` (`ggml_mul_mat` of `f32` rows: [`vec_dot_f32`] per expert).
    pub fn logits(&self, x: &[f32], out: &mut [f32]) -> Result<(), FfnError> {
        check_len("router input", self.hidden, x.len())?;
        check_len("router logits", self.experts(), out.len())?;
        for (o, row) in out.iter_mut().zip(self.weight.chunks_exact(self.hidden)) {
            *o = vec_dot_f32(row, x)?;
        }
        Ok(())
    }

    /// Chooses the experts for one token from its logits.
    pub fn select(&self, logits: &[f32]) -> Result<Routing, FfnError> {
        check_len("router logits", self.experts(), logits.len())?;
        if !logits.iter().all(|l| l.is_finite()) {
            return Err(FfnError::NonFinite("router logits"));
        }
        let probs: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
        let scores: Vec<f32> = probs.iter().zip(self.bias).map(|(&p, &b)| p + b).collect();
        let mut experts: Vec<usize> = (0..scores.len()).collect();
        // Every score is finite, so this is a total order: descending score, then ascending id.
        experts.sort_by(|&a, &b| {
            if scores[a] > scores[b] {
                Ordering::Less
            } else if scores[a] < scores[b] {
                Ordering::Greater
            } else {
                a.cmp(&b)
            }
        });
        experts.truncate(self.top_k);
        let mut weights: Vec<f32> = experts.iter().map(|&e| probs[e]).collect();
        // ggml_sum_rows (`ggml_vec_sum_f32`: an f64 sum in order), then
        // ggml_clamp(sum, 2^-14, inf) = MAX(MIN(sum, inf), 2^-14).
        let sum = weights.iter().map(|&w| f64::from(w)).sum::<f64>() as f32;
        let divisor = if sum > ROUTER_SUM_FLOOR {
            sum
        } else {
            ROUTER_SUM_FLOOR
        };
        for w in &mut weights {
            *w = *w / divisor * self.scale;
        }
        Ok(Routing {
            experts,
            weights,
            divisor,
        })
    }

    /// [`Self::logits`] then [`Self::select`].
    pub fn route(&self, x: &[f32]) -> Result<Routing, FfnError> {
        let mut logits = vec![0.0_f32; self.experts()];
        self.logits(x, &mut logits)?;
        self.select(&logits)
    }
}

/// One stacked expert tensor as the GGUF stores it (`ffn_{gate,up,down}_exps`): one matrix per
/// expert, one after another, all of one weight type and size.
#[derive(Debug, Clone, Copy)]
pub struct ExpertStack<'a> {
    weight: DotWeight,
    data: &'a [u8],
    experts: usize,
}

impl<'a> ExpertStack<'a> {
    /// `data` split into `experts` equal matrices of `weight` blocks.
    pub fn new(weight: DotWeight, data: &'a [u8], experts: usize) -> Result<Self, FfnError> {
        if experts == 0 || !data.len().is_multiple_of(experts) {
            return Err(FfnError::InvalidShape(
                "expert stack not a whole number of experts",
            ));
        }
        Ok(Self {
            weight,
            data,
            experts,
        })
    }

    /// Experts in the stack.
    #[must_use]
    pub const fn experts(&self) -> usize {
        self.experts
    }

    fn matrix(&self, id: usize) -> Option<DotMatrix<'a>> {
        if id >= self.experts {
            return None;
        }
        let size = self.data.len() / self.experts;
        let bytes = self.data.get(id * size..(id + 1) * size)?;
        Some(DotMatrix::new(self.weight, bytes))
    }
}

/// The routed experts of one MoE layer, all with the same widths and clamp limit.
#[derive(Debug, Clone, Copy)]
pub struct RoutedExperts<'a> {
    gate: ExpertStack<'a>,
    up: ExpertStack<'a>,
    down: ExpertStack<'a>,
    hidden: usize,
    inter: usize,
    limit: f32,
}

impl<'a> RoutedExperts<'a> {
    /// Checks every expert's shapes (see [`SwiGlu::new`]).
    pub fn new(
        gate: ExpertStack<'a>,
        up: ExpertStack<'a>,
        down: ExpertStack<'a>,
        hidden: usize,
        inter: usize,
        limit: f32,
    ) -> Result<Self, FfnError> {
        let experts = gate.experts();
        check_len("up experts", experts, up.experts())?;
        check_len("down experts", experts, down.experts())?;
        let this = Self {
            gate,
            up,
            down,
            hidden,
            inter,
            limit,
        };
        for e in 0..experts {
            this.expert(e)?;
        }
        Ok(this)
    }

    /// Experts in the bank.
    #[must_use]
    pub const fn experts(&self) -> usize {
        self.gate.experts()
    }

    /// Expert `id` as a clamped SwiGLU block.
    pub fn expert(&self, id: usize) -> Result<SwiGlu<'a>, FfnError> {
        let no_expert = FfnError::NoExpert {
            id,
            experts: self.experts(),
        };
        let pick = |s: &ExpertStack<'a>| s.matrix(id).ok_or(no_expert.clone());
        SwiGlu::new(
            pick(&self.gate)?,
            pick(&self.up)?,
            pick(&self.down)?,
            self.hidden,
            self.inter,
            self.limit,
        )
    }
}

/// A MoE FFN layer: the routed experts' weighted sum plus the shared expert.
#[derive(Debug, Clone, Copy)]
pub struct Glm5Moe<'a> {
    router: Glm5Router<'a>,
    experts: RoutedExperts<'a>,
    shared: SwiGlu<'a>,
}

impl<'a> Glm5Moe<'a> {
    /// Checks that the router, the routed experts and the shared expert agree on their widths.
    pub fn new(
        router: Glm5Router<'a>,
        experts: RoutedExperts<'a>,
        shared: SwiGlu<'a>,
    ) -> Result<Self, FfnError> {
        check_len("routed experts", router.experts(), experts.experts())?;
        check_len("routed expert width", router.hidden, experts.hidden)?;
        check_len("shared expert width", router.hidden, shared.hidden())?;
        Ok(Self {
            router,
            experts,
            shared,
        })
    }

    /// The router.
    #[must_use]
    pub const fn router(&self) -> &Glm5Router<'a> {
        &self.router
    }

    /// The shared expert.
    #[must_use]
    pub const fn shared(&self) -> &SwiGlu<'a> {
        &self.shared
    }

    /// The routed part (`ffn_moe_out`): each selected expert's output times its weight, rounded
    /// (`ggml_mul`), then added up in selection order (a chain of `ggml_add`).
    pub fn routed(&self, routing: &Routing, x: &[f32], out: &mut [f32]) -> Result<(), FfnError> {
        check_len("routed output", self.router.hidden, out.len())?;
        let mut y = vec![0.0_f32; self.router.hidden];
        for (i, (&id, &w)) in routing.experts().iter().zip(routing.weights()).enumerate() {
            self.experts.expert(id)?.forward(x, &mut y)?;
            for (o, &v) in out.iter_mut().zip(&y) {
                let weighted = v * w;
                *o = if i == 0 { weighted } else { *o + weighted };
            }
        }
        Ok(())
    }

    /// The layer's output for one token (`ffn_out`): routed part plus shared expert.
    pub fn forward(&self, x: &[f32], out: &mut [f32]) -> Result<(), FfnError> {
        let routing = self.router.route(x)?;
        self.routed(&routing, x, out)?;
        let mut shared = vec![0.0_f32; self.router.hidden];
        self.shared.forward(x, &mut shared)?;
        for (o, &s) in out.iter_mut().zip(&shared) {
            *o += s;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn router<'a>(weight: &'a [f32], bias: &'a [f32]) -> Result<Glm5Router<'a>, FfnError> {
        Glm5Router::new(weight, bias, 16, 2, 2.5)
    }

    #[test]
    fn equal_scores_select_the_lower_id_first() -> Result<(), FfnError> {
        let weight = [0.0_f32; 4 * 16];
        let bias = [0.0, 0.25, 0.0, 0.25];
        let r = router(&weight, &bias)?;
        let routing = r.select(&[0.0; 4])?;
        assert_eq!(routing.experts(), [1, 3]);
        Ok(())
    }

    #[test]
    fn selection_uses_the_bias_and_weights_leave_it_out() -> Result<(), FfnError> {
        let weight = [0.0_f32; 4 * 16];
        let bias = [0.0, 0.0, 0.0, 10.0];
        let r = router(&weight, &bias)?;
        let logits = [3.0, -1.0, 0.0, -3.0];
        let routing = r.select(&logits)?;
        assert_eq!(routing.experts(), [3, 0]);
        let (p3, p0) = (sigmoid(-3.0), sigmoid(3.0));
        let sum = (f64::from(p3) + f64::from(p0)) as f32;
        assert_eq!(routing.divisor(), sum);
        assert_eq!(routing.weights(), [p3 / sum * 2.5, p0 / sum * 2.5]);
        Ok(())
    }

    #[test]
    fn a_tiny_sum_divides_by_the_floor() -> Result<(), FfnError> {
        let weight = [0.0_f32; 2 * 16];
        let bias = [0.0, 0.0];
        let r = Glm5Router::new(&weight, &bias, 16, 1, 1.0)?;
        // sigmoid(-20) is about 2e-9: positive, far below the floor.
        let routing = r.select(&[-20.0, -21.0])?;
        assert!(sigmoid(-20.0) > 0.0);
        assert_eq!(routing.divisor(), ROUTER_SUM_FLOOR);
        assert_eq!(routing.weights(), [sigmoid(-20.0) / ROUTER_SUM_FLOOR]);
        Ok(())
    }

    #[test]
    fn router_rejects_bad_shapes() -> Result<(), FfnError> {
        let weight = [0.0_f32; 2 * 16];
        let bias = [0.0, 0.0];
        assert!(Glm5Router::new(&weight, &bias, 16, 3, 2.5).is_err());
        assert!(Glm5Router::new(&weight, &bias, 16, 0, 2.5).is_err());
        assert!(Glm5Router::new(&weight[1..], &bias, 16, 1, 2.5).is_err());
        assert!(Glm5Router::new(&weight[..16], &bias, 8, 1, 2.5).is_err());
        assert!(Glm5Router::new(&weight, &bias, 16, 1, f32::NAN).is_err());
        assert!(Glm5Router::new(&weight, &[0.0, f32::NAN], 16, 1, 2.5).is_err());
        let r = Glm5Router::new(&weight, &bias, 16, 1, 2.5)?;
        assert!(r.select(&[0.0, f32::INFINITY]).is_err());
        Ok(())
    }

    #[test]
    fn swiglu_refuses_limits_the_fork_would_not_clamp_at() -> Result<(), FfnError> {
        use crate::ggml_dot::DotWeight;
        // 32 Q8_0 rows of 32 zero values (2 scale bytes and 32 quants each): square, so it fits
        // gate, up and down of a 32-wide block.
        let data = [0_u8; 32 * 34];
        let m = DotMatrix::new(DotWeight::Q8_0, &data);
        assert!(SwiGlu::new(m, m, m, 32, 32, SWIGLU_MIN_LIMIT).is_err());
        assert!(SwiGlu::new(m, m, m, 32, 32, f32::INFINITY).is_err());
        assert!(SwiGlu::new(m, m, m, 32, 32, 2.0 * SWIGLU_MIN_LIMIT).is_ok());
        Ok(())
    }
}
