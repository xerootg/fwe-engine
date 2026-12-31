//! GLM-5.3-Flash FFN blocks in the llama.cpp fork's CPU rounding: the clamped SwiGLU of the dense
//! layers, the shared expert and every routed expert ([`SwiGlu`]), the sigmoid router with its
//! selection bias ([`Glm5Router`]), and the MoE block that sums the routed experts and adds the
//! shared one ([`Glm5Moe`]). A layer's routed experts are a GGUF's stacks or come from a
//! [`RoutedExpertSource`] that makes them resident first; the MoE block routes every column of
//! a pass before it applies the columns, in runs the source names. `docs/spec/glm-5.3-flash/SPEC.md` §8 has the formulas and their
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
    /// A source of routed experts could not make an expert resident or hand it out, or named
    /// a run of columns it cannot serve. The text says which, and why.
    Source(String),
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
            Self::Source(why) => write!(f, "routed experts not served: {why}"),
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

    #[must_use]
    pub const fn gate(&self) -> DotMatrix<'a> {
        self.gate
    }

    #[must_use]
    pub const fn up(&self) -> DotMatrix<'a> {
        self.up
    }

    #[must_use]
    pub const fn down(&self) -> DotMatrix<'a> {
        self.down
    }

    #[must_use]
    pub const fn limit(&self) -> f32 {
        self.limit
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

    /// Zero-allocation variant of [`Self::forward`] using caller-owned activation quantization
    /// scratch `xq_scratch`, intermediate slices `(gate, up, act)` (`[inter]` each), and custom
    /// `mat_vec_fn` dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_ops<M, E, F>(
        &self,
        x: &[f32],
        xq_scratch: &mut [u8],
        gate: &mut [f32],
        up: &mut [f32],
        act: &mut [f32],
        out: &mut [f32],
        mut mat_vec_fn: F,
    ) -> Result<(), E>
    where
        E: From<FfnError> + From<M>,
        F: FnMut(DotMatrix<'_>, &[f32], &mut [u8], &mut [f32]) -> Result<(), M>,
    {
        check_len("FFN input", self.hidden, x.len())?;
        check_len("FFN output", self.hidden, out.len())?;
        check_len("gate row", self.inter, gate.len())?;
        check_len("up row", self.inter, up.len())?;
        check_len("activation row", self.inter, act.len())?;
        mat_vec_fn(self.up, x, xq_scratch, up)?;
        mat_vec_fn(self.gate, x, xq_scratch, gate)?;
        swiglu_clamp(gate, up, self.limit, act).map_err(FfnError::from)?;
        mat_vec_fn(self.down, act, xq_scratch, out)?;
        Ok(())
    }

    /// Zero-allocation variant of [`Self::forward`] using a [`Glm5FfnScratch`] arena and custom
    /// `mat_vec_fn` dispatch, bounds-checking intermediate buffer capacity before executing.
    pub fn forward_with_scratch<M, E, F>(
        &self,
        x: &[f32],
        xq_scratch: &mut [u8],
        scratch: &mut Glm5FfnScratch,
        out: &mut [f32],
        mat_vec_fn: F,
    ) -> Result<(), E>
    where
        E: From<FfnError> + From<M>,
        F: FnMut(DotMatrix<'_>, &[f32], &mut [u8], &mut [f32]) -> Result<(), M>,
    {
        let inter = self.inter;
        let actual_gate = scratch.gate.len();
        let gate = scratch.gate.get_mut(..inter).ok_or(FfnError::Length {
            name: "FFN gate scratch",
            expected: inter,
            actual: actual_gate,
        })?;
        let actual_up = scratch.up.len();
        let up = scratch.up.get_mut(..inter).ok_or(FfnError::Length {
            name: "FFN up scratch",
            expected: inter,
            actual: actual_up,
        })?;
        let actual_act = scratch.act.len();
        let act = scratch.act.get_mut(..inter).ok_or(FfnError::Length {
            name: "FFN activation scratch",
            expected: inter,
            actual: actual_act,
        })?;
        self.forward_with_ops(x, xq_scratch, gate, up, act, out, mat_vec_fn)
    }

    /// The block's output for one token.
    pub fn forward(&self, x: &[f32], out: &mut [f32]) -> Result<(), FfnError> {
        let max_cols = self.hidden.max(self.inter);
        let xq_len = crate::ggml_dot::max_activation_scratch_bytes(max_cols).unwrap_or(0);
        let mut xq_scratch = vec![0_u8; xq_len];
        let mut gate = vec![0.0_f32; self.inter];
        let mut up = vec![0.0_f32; self.inter];
        let mut act = vec![0.0_f32; self.inter];
        self.forward_with_ops(
            x,
            &mut xq_scratch,
            &mut gate,
            &mut up,
            &mut act,
            out,
            |m, xin, xq, dst| m.mat_vec_with_scratch(xin, xq, dst),
        )
    }
}

/// Reusable intermediate buffers for [`SwiGlu::forward_with_scratch`] and
/// [`Glm5Moe::forward_with_ops`] so hot decode/prefill loops perform zero heap allocations.
#[derive(Debug, Clone)]
pub struct Glm5FfnScratch {
    gate: Vec<f32>,
    up: Vec<f32>,
    act: Vec<f32>,
    logits: Vec<f32>,
    probs: Vec<f32>,
    scores: Vec<f32>,
    order: Vec<usize>,
    picked_experts: Vec<usize>,
    picked_weights: Vec<f32>,
    expert_out: Vec<f32>,
}

impl Glm5FfnScratch {
    /// Pre-allocates scratch buffers covering dense FFN (`dense_inter`), routed/shared MoE FFN
    /// (`expert_inter`, `shared_inter`), `num_experts`, and `top_k` active experts, for one
    /// column at a time.
    #[must_use]
    pub fn new(hidden: usize, max_inter: usize, num_experts: usize, top_k: usize) -> Self {
        Self::with_columns(hidden, max_inter, num_experts, top_k, 1)
    }

    /// As [`Self::new`], with room for the routings of `columns` columns at once:
    /// [`Glm5Moe::forward_columns_with_ops`] routes every column of a pass before it applies
    /// the first.
    #[must_use]
    pub fn with_columns(
        hidden: usize,
        max_inter: usize,
        num_experts: usize,
        top_k: usize,
        columns: usize,
    ) -> Self {
        let routings = columns.saturating_mul(top_k);
        Self {
            gate: vec![0.0; max_inter],
            up: vec![0.0; max_inter],
            act: vec![0.0; max_inter],
            logits: vec![0.0; num_experts],
            probs: vec![0.0; num_experts],
            scores: vec![0.0; num_experts],
            order: vec![0; num_experts],
            picked_experts: vec![0; routings],
            picked_weights: vec![0.0; routings],
            expert_out: vec![0.0; hidden],
        }
    }

    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        let f32_elems = self.gate.len()
            + self.up.len()
            + self.act.len()
            + self.logits.len()
            + self.probs.len()
            + self.scores.len()
            + self.picked_weights.len()
            + self.expert_out.len();
        let usize_elems = self.order.len() + self.picked_experts.len();
        f32_elems
            .saturating_mul(core::mem::size_of::<f32>())
            .saturating_add(usize_elems.saturating_mul(core::mem::size_of::<usize>()))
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
    tied: bool,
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

    /// Whether any two of the `top_k` chosen experts shared an equal biased selection score, or
    /// the `top_k`-th chosen score tied a rejected expert at the selection cut.
    #[must_use]
    pub const fn tied(&self) -> bool {
        self.tied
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

    #[must_use]
    pub const fn weight(&self) -> &'a [f32] {
        self.weight
    }

    #[must_use]
    pub const fn bias(&self) -> &'a [f32] {
        self.bias
    }

    #[must_use]
    pub const fn scale(&self) -> f32 {
        self.scale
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

    /// Zero-allocation expert selection from `logits` (`[experts]`) writing chosen expert IDs into
    /// `picked_experts` (`[top_k]`) and normalized scaled weights into `picked_weights` (`[top_k]`),
    /// returning `(divisor, router_tied)`.
    pub fn select_into(
        &self,
        logits: &[f32],
        probs_scratch: &mut [f32],
        scores_scratch: &mut [f32],
        order_scratch: &mut [usize],
        picked_experts: &mut [usize],
        picked_weights: &mut [f32],
    ) -> Result<(f32, bool), FfnError> {
        let n = self.experts();
        check_len("router logits", n, logits.len())?;
        check_len("router probs scratch", n, probs_scratch.len())?;
        check_len("router scores scratch", n, scores_scratch.len())?;
        check_len("router order scratch", n, order_scratch.len())?;
        check_len("router picked_experts", self.top_k, picked_experts.len())?;
        check_len("router picked_weights", self.top_k, picked_weights.len())?;
        if !logits.iter().all(|l| l.is_finite()) {
            return Err(FfnError::NonFinite("router logits"));
        }
        for ((p, s), (&l, &b)) in probs_scratch
            .iter_mut()
            .zip(scores_scratch.iter_mut())
            .zip(logits.iter().zip(self.bias))
        {
            let prob = sigmoid(l);
            *p = prob;
            *s = prob + b;
        }
        for (i, slot) in order_scratch.iter_mut().enumerate() {
            *slot = i;
        }
        // Every score is finite, so this is a strict total order on distinct indices `0..n`:
        // descending score, then ascending id. Use `core::slice` unstable selection + sort so no
        // heap buffer is ever allocated even when `experts > 512`.
        let cmp = |&a: &usize, &b: &usize| {
            if scores_scratch[a] > scores_scratch[b] {
                Ordering::Less
            } else if scores_scratch[a] < scores_scratch[b] {
                Ordering::Greater
            } else {
                a.cmp(&b)
            }
        };
        if self.top_k < n {
            order_scratch.select_nth_unstable_by(self.top_k - 1, cmp);
            order_scratch[..self.top_k].sort_unstable_by(cmp);
        } else {
            order_scratch.sort_unstable_by(cmp);
        }
        picked_experts.copy_from_slice(&order_scratch[..self.top_k]);
        let inner_tie = picked_experts
            .windows(2)
            .any(|pair| scores_scratch[pair[0]] == scores_scratch[pair[1]]);
        let cut_score = scores_scratch[picked_experts[self.top_k - 1]];
        let cut_tie = self.top_k < n
            && order_scratch[self.top_k..]
                .iter()
                .any(|&e| scores_scratch[e] == cut_score);
        let router_tied = inner_tie || cut_tie;
        for (w, &e) in picked_weights.iter_mut().zip(picked_experts.iter()) {
            *w = probs_scratch[e];
        }
        // ggml_sum_rows (`ggml_vec_sum_f32`: an f64 sum in order), then
        // ggml_clamp(sum, 2^-14, inf) = MAX(MIN(sum, inf), 2^-14).
        let sum = picked_weights.iter().map(|&w| f64::from(w)).sum::<f64>() as f32;
        let divisor = if sum > ROUTER_SUM_FLOOR {
            sum
        } else {
            ROUTER_SUM_FLOOR
        };
        for w in picked_weights.iter_mut() {
            *w = *w / divisor * self.scale;
        }
        Ok((divisor, router_tied))
    }

    /// Chooses the experts for one token from its logits.
    pub fn select(&self, logits: &[f32]) -> Result<Routing, FfnError> {
        let n = self.experts();
        let mut probs = vec![0.0_f32; n];
        let mut scores = vec![0.0_f32; n];
        let mut order = vec![0_usize; n];
        let mut experts = vec![0_usize; self.top_k];
        let mut weights = vec![0.0_f32; self.top_k];
        let (divisor, tied) = self.select_into(
            logits,
            &mut probs,
            &mut scores,
            &mut order,
            &mut experts,
            &mut weights,
        )?;
        Ok(Routing {
            experts,
            weights,
            divisor,
            tied,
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

    #[must_use]
    pub const fn weight(&self) -> DotWeight {
        self.weight
    }

    #[must_use]
    pub const fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Raw byte length of one expert's matrix inside this stack.
    #[must_use]
    pub const fn expert_bytes(&self) -> usize {
        self.data.len() / self.experts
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

/// The routed experts of one MoE layer for a consumer that has to make an expert resident
/// before it uses it. [`RoutedExperts::Sourced`] holds one.
pub trait RoutedExpertSource: fmt::Debug {
    /// Experts in the layer.
    fn experts(&self) -> usize;

    /// Hidden width.
    fn hidden(&self) -> usize;

    /// Routed intermediate width.
    fn inter(&self) -> usize;

    /// Makes resident the experts of the longest run of columns from `from` whose union it can
    /// hold, and says how many columns that is: at least one. Column `c` selects
    /// `ids[c * top_k..(c + 1) * top_k]`. What it made resident can be read until its next
    /// `retain`.
    fn retain(&self, ids: &[usize], top_k: usize, from: usize) -> Result<usize, FfnError>;

    /// Hands expert `id`, resident since the last `retain`, to `apply` for as long as it can be
    /// read. `apply` says whether the expert went through; when it did not, the reason is
    /// `apply`'s to keep.
    ///
    /// `apply` must not ask a source that shares this one's bank for anything while it runs:
    /// every source over a bank holds it, and what lends the expert, until `apply` returns, hands
    /// out nothing meanwhile, and answers such a call with an error instead of waiting.
    fn expert(&self, id: usize, apply: &mut dyn FnMut(SwiGlu<'_>) -> bool) -> Result<(), FfnError>;
}

/// The routed experts of one MoE layer, all with the same widths and clamp limit: as a GGUF
/// stacks them, or through a source that makes them resident first.
#[derive(Debug, Clone, Copy)]
pub enum RoutedExperts<'a> {
    /// One matrix per expert in each of `gate`, `up` and `down`.
    Stacked {
        gate: ExpertStack<'a>,
        up: ExpertStack<'a>,
        down: ExpertStack<'a>,
        hidden: usize,
        inter: usize,
        limit: f32,
    },
    /// The experts of a [`RoutedExpertSource`].
    Sourced(&'a dyn RoutedExpertSource),
}

/// Expert `id` of three stacks, as a clamped SwiGLU block.
fn stacked_expert<'a>(
    gate: &ExpertStack<'a>,
    up: &ExpertStack<'a>,
    down: &ExpertStack<'a>,
    hidden: usize,
    inter: usize,
    limit: f32,
    id: usize,
) -> Result<SwiGlu<'a>, FfnError> {
    let no_expert = FfnError::NoExpert {
        id,
        experts: gate.experts(),
    };
    let pick = |s: &ExpertStack<'a>| s.matrix(id).ok_or(no_expert.clone());
    SwiGlu::new(pick(gate)?, pick(up)?, pick(down)?, hidden, inter, limit)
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
        for e in 0..experts {
            stacked_expert(&gate, &up, &down, hidden, inter, limit, e)?;
        }
        Ok(Self::Stacked {
            gate,
            up,
            down,
            hidden,
            inter,
            limit,
        })
    }

    /// The experts of `source`.
    #[must_use]
    pub const fn sourced(source: &'a dyn RoutedExpertSource) -> Self {
        Self::Sourced(source)
    }

    /// Experts in the layer.
    #[must_use]
    pub fn experts(&self) -> usize {
        match self {
            Self::Stacked { gate, .. } => gate.experts(),
            Self::Sourced(source) => source.experts(),
        }
    }

    /// Hidden width.
    #[must_use]
    pub fn hidden(&self) -> usize {
        match self {
            Self::Stacked { hidden, .. } => *hidden,
            Self::Sourced(source) => source.hidden(),
        }
    }

    /// Routed intermediate width (`inter`).
    #[must_use]
    pub fn inter(&self) -> usize {
        match self {
            Self::Stacked { inter, .. } => *inter,
            Self::Sourced(source) => source.inter(),
        }
    }

    /// Hands expert `id` to `apply`: from a stack for as long as the stack lives, from a source
    /// for as long as the source can read it.
    fn hand_out(
        &self,
        id: usize,
        apply: &mut dyn FnMut(SwiGlu<'_>) -> bool,
    ) -> Result<(), FfnError> {
        match self {
            Self::Stacked {
                gate,
                up,
                down,
                hidden,
                inter,
                limit,
            } => {
                apply(stacked_expert(gate, up, down, *hidden, *inter, *limit, id)?);
            }
            Self::Sourced(source) => source.expert(id, apply)?,
        }
        Ok(())
    }
}

/// One column's selected experts and their weights, in the router's order.
struct RoutingOf<'a> {
    ids: &'a [usize],
    weights: &'a [f32],
}

/// The intermediate buffers one column of a MoE layer is applied with.
struct ColumnWork<'a> {
    gate: &'a mut [f32],
    up: &'a mut [f32],
    act: &'a mut [f32],
    expert_out: &'a mut [f32],
}

/// The first `needed` values of `slice`, or why `slice` is too short.
fn room<'a, T>(
    name: &'static str,
    slice: &'a mut [T],
    needed: usize,
) -> Result<&'a mut [T], FfnError> {
    let actual = slice.len();
    slice.get_mut(..needed).ok_or(FfnError::Length {
        name,
        expected: needed,
        actual,
    })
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
        check_len("routed expert width", router.hidden, experts.hidden())?;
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

    /// The routed expert bank or source.
    #[must_use]
    pub const fn experts(&self) -> &RoutedExperts<'a> {
        &self.experts
    }

    /// Hidden width (`hidden`).
    #[must_use]
    pub const fn hidden(&self) -> usize {
        self.router.hidden
    }

    /// Total routed expert count (`num_experts`).
    #[must_use]
    pub fn num_experts(&self) -> usize {
        self.router.experts()
    }

    /// Active routed experts per token (`experts_per_tok`).
    #[must_use]
    pub const fn experts_per_tok(&self) -> usize {
        self.router.top_k()
    }

    /// Routed-expert intermediate width.
    #[must_use]
    pub fn expert_inter(&self) -> usize {
        self.experts.inter()
    }

    /// Shared-expert intermediate width.
    #[must_use]
    pub const fn shared_inter(&self) -> usize {
        self.shared.inter()
    }

    /// The routed part (`ffn_moe_out`): each selected expert's output times its weight, rounded
    /// (`ggml_mul`), then added up in selection order (a chain of `ggml_add`). The experts come
    /// from a stack, or from a source once it made them resident.
    pub fn routed(&self, routing: &Routing, x: &[f32], out: &mut [f32]) -> Result<(), FfnError> {
        check_len("routed output", self.router.hidden, out.len())?;
        let mut y = vec![0.0_f32; self.router.hidden];
        for (i, (&id, &w)) in routing.experts().iter().zip(routing.weights()).enumerate() {
            let mut failure = None;
            self.experts
                .hand_out(id, &mut |expert| match expert.forward(x, &mut y) {
                    Ok(()) => true,
                    Err(err) => {
                        failure = Some(err);
                        false
                    }
                })?;
            if let Some(err) = failure {
                return Err(err);
            }
            for (o, &v) in out.iter_mut().zip(&y) {
                let weighted = v * w;
                *o = if i == 0 { weighted } else { *o + weighted };
            }
        }
        Ok(())
    }

    /// Zero-allocation variant of [`Self::forward`] for one column, with [`Glm5FfnScratch`],
    /// `xq_scratch` and the `mat_vec_fn` dispatch: [`Self::forward_columns_with_ops`] with one
    /// column. Returns `router_tied`.
    pub fn forward_with_ops<M, E, F>(
        &self,
        x: &[f32],
        xq_scratch: &mut [u8],
        scratch: &mut Glm5FfnScratch,
        out: &mut [f32],
        mat_vec_fn: F,
    ) -> Result<bool, E>
    where
        E: From<FfnError> + From<M>,
        F: FnMut(DotMatrix<'_>, &[f32], &mut [u8], &mut [f32]) -> Result<(), M>,
    {
        self.forward_columns_with_ops(x, 1, xq_scratch, scratch, out, mat_vec_fn)
            .map(|tied| tied != 0)
    }

    /// Zero-allocation variant of [`Self::forward`] for the `columns` columns of one pass, whose
    /// inputs `inputs` and outputs `outs` hold `hidden` values each. Every column is routed
    /// first; then the columns are applied in runs whose length a source of experts names when
    /// it makes the run resident ([`RoutedExpertSource::retain`]), all at once from a stack. A
    /// column's experts are summed in selection order and the shared expert is added, exactly as
    /// [`Self::forward_with_ops`] does for one column. Returns how many columns tied in the
    /// router.
    pub fn forward_columns_with_ops<M, E, F>(
        &self,
        inputs: &[f32],
        columns: usize,
        xq_scratch: &mut [u8],
        scratch: &mut Glm5FfnScratch,
        outs: &mut [f32],
        mut mat_vec_fn: F,
    ) -> Result<usize, E>
    where
        E: From<FfnError> + From<M>,
        F: FnMut(DotMatrix<'_>, &[f32], &mut [u8], &mut [f32]) -> Result<(), M>,
    {
        let n_exp = self.router.experts();
        let top_k = self.router.top_k();
        let hidden = self.router.hidden;
        let e_inter = self.experts.inter();
        let s_inter = self.shared.inter();
        let need_inter = e_inter.max(s_inter);
        let row = columns
            .checked_mul(hidden)
            .ok_or(FfnError::InvalidShape("MoE column count overflows"))?;
        let routings = columns
            .checked_mul(top_k)
            .ok_or(FfnError::InvalidShape("MoE routing count overflows"))?;
        if columns == 0 {
            return Err(FfnError::InvalidShape("zero MoE columns").into());
        }
        check_len("MoE input columns", row, inputs.len())?;
        check_len("MoE output columns", row, outs.len())?;
        check_len("MoE expert_out scratch", hidden, scratch.expert_out.len())?;

        let Glm5FfnScratch {
            gate,
            up,
            act,
            logits,
            probs,
            scores,
            order,
            picked_experts,
            picked_weights,
            expert_out,
        } = scratch;
        let logits = room("MoE router logits scratch", logits, n_exp)?;
        let probs = room("MoE router probs scratch", probs, n_exp)?;
        let scores = room("MoE router scores scratch", scores, n_exp)?;
        let order = room("MoE router order scratch", order, n_exp)?;
        let picked_experts = room("MoE picked_experts scratch", picked_experts, routings)?;
        let picked_weights = room("MoE picked_weights scratch", picked_weights, routings)?;
        let gate = room("MoE gate scratch", gate, need_inter)?;
        let up = room("MoE up scratch", up, need_inter)?;
        let act = room("MoE act scratch", act, need_inter)?;

        let mut tied_columns = 0;
        for (c, x) in inputs.chunks_exact(hidden).enumerate() {
            self.router.logits(x, logits)?;
            let (_, tied) = self.router.select_into(
                logits,
                probs,
                scores,
                order,
                &mut picked_experts[c * top_k..(c + 1) * top_k],
                &mut picked_weights[c * top_k..(c + 1) * top_k],
            )?;
            tied_columns += usize::from(tied);
        }

        let ids: &[usize] = picked_experts;
        let weights: &[f32] = picked_weights;
        let mut work = ColumnWork {
            gate,
            up,
            act,
            expert_out,
        };
        let mut done = 0;
        while done < columns {
            let left = columns - done;
            let served = match self.experts {
                RoutedExperts::Sourced(source) => source.retain(ids, top_k, done)?,
                RoutedExperts::Stacked { .. } => left,
            };
            if served == 0 || served > left {
                return Err(FfnError::Source(format!(
                    "the source serves {served} of the {left} columns left"
                ))
                .into());
            }
            let until = done + served;
            let run_ids = &ids[done * top_k..until * top_k];
            let run_weights = &weights[done * top_k..until * top_k];
            let run_inputs = &inputs[done * hidden..until * hidden];
            let run_outs = &mut outs[done * hidden..until * hidden];
            let columns_of = run_inputs
                .chunks_exact(hidden)
                .zip(run_outs.chunks_exact_mut(hidden))
                .zip(
                    run_ids
                        .chunks_exact(top_k)
                        .zip(run_weights.chunks_exact(top_k)),
                );
            for ((x, out), (ids, weights)) in columns_of {
                let routing = RoutingOf { ids, weights };
                self.column_with_ops::<M, E, _>(
                    x,
                    routing,
                    xq_scratch,
                    &mut work,
                    out,
                    &mut mat_vec_fn,
                )?;
            }
            done = until;
        }
        Ok(tied_columns)
    }

    /// One column: its routed experts in selection order, then the shared expert added.
    fn column_with_ops<M, E, F>(
        &self,
        x: &[f32],
        routing: RoutingOf<'_>,
        xq_scratch: &mut [u8],
        work: &mut ColumnWork<'_>,
        out: &mut [f32],
        mat_vec_fn: &mut F,
    ) -> Result<(), E>
    where
        E: From<FfnError> + From<M>,
        F: FnMut(DotMatrix<'_>, &[f32], &mut [u8], &mut [f32]) -> Result<(), M>,
    {
        let e_inter = self.experts.inter();
        let s_inter = self.shared.inter();
        for (i, (&id, &w)) in routing.ids.iter().zip(routing.weights).enumerate() {
            // The expert's error is the caller's type `E`; the source only passes a yes or no.
            let mut failure: Option<E> = None;
            self.experts
                .hand_out(id, &mut |expert| match expert.forward_with_ops::<M, E, _>(
                    x,
                    xq_scratch,
                    &mut work.gate[..e_inter],
                    &mut work.up[..e_inter],
                    &mut work.act[..e_inter],
                    work.expert_out,
                    &mut *mat_vec_fn,
                ) {
                    Ok(()) => true,
                    Err(err) => {
                        failure = Some(err);
                        false
                    }
                })?;
            if let Some(err) = failure {
                return Err(err);
            }
            for (o, &v) in out.iter_mut().zip(work.expert_out.iter()) {
                let weighted = v * w;
                *o = if i == 0 { weighted } else { *o + weighted };
            }
        }
        self.shared.forward_with_ops::<M, E, _>(
            x,
            xq_scratch,
            &mut work.gate[..s_inter],
            &mut work.up[..s_inter],
            &mut work.act[..s_inter],
            work.expert_out,
            mat_vec_fn,
        )?;
        for (o, &s) in out.iter_mut().zip(work.expert_out.iter()) {
            *o += s;
        }
        Ok(())
    }

    /// The layer's output for one token (`ffn_out`): routed part plus shared expert.
    pub fn forward(&self, x: &[f32], out: &mut [f32]) -> Result<(), FfnError> {
        let max_inter = self.experts.inter().max(self.shared.inter());
        let max_cols = self.router.hidden.max(max_inter);
        let xq_len = crate::ggml_dot::max_activation_scratch_bytes(max_cols).unwrap_or(0);
        let mut xq_scratch = vec![0_u8; xq_len];
        let mut scratch = Glm5FfnScratch::new(
            self.router.hidden,
            max_inter,
            self.router.experts(),
            self.router.top_k(),
        );
        self.forward_with_ops(x, &mut xq_scratch, &mut scratch, out, |m, xin, xq, dst| {
            m.mat_vec_with_scratch(xin, xq, dst)
        })
        .map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::splitmix64::SplitMix64;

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
        assert!(routing.tied());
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
        assert!(!routing.tied());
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
        let blk = SwiGlu::new(m, m, m, 32, 32, 2.0 * SWIGLU_MIN_LIMIT)?;
        // Undersized `Glm5FfnScratch` returns `FfnError::Length` without panicking.
        let mut short_scratch = Glm5FfnScratch::new(32, 16, 2, 1);
        let mut xq = [0_u8; 68];
        let mut out = [0.0_f32; 32];
        assert!(matches!(
            blk.forward_with_scratch(
                &[0.0; 32],
                &mut xq,
                &mut short_scratch,
                &mut out,
                |mat, xin, xqs, dst| { mat.mat_vec_with_scratch(xin, xqs, dst) }
            ),
            Err(FfnError::Length { .. })
        ));

        let router = Glm5Router::new(&[0.0; 4 * 32], &[0.0; 4], 32, 2, 2.5)?;
        let stack_bytes = [0_u8; 4 * 32 * 34];
        let stack = ExpertStack::new(DotWeight::Q8_0, &stack_bytes, 4)?;
        let experts = RoutedExperts::new(stack, stack, stack, 32, 32, 7.0)?;
        let moe = Glm5Moe::new(router, experts, blk)?;
        assert!(matches!(
            moe.forward_with_ops(
                &[0.0; 32],
                &mut xq,
                &mut short_scratch,
                &mut out,
                |mat, xin, xqs, dst| { mat.mat_vec_with_scratch(xin, xqs, dst) }
            ),
            Err(FfnError::Length { .. })
        ));

        // Router selection over > 512 experts preserves exact tie-breaking without heap driftsort.
        let big_n = 600usize;
        let big_w = vec![0.0_f32; big_n * 16];
        let mut big_bias = vec![0.0_f32; big_n];
        big_bias[513] = 0.5;
        big_bias[599] = 0.5;
        big_bias[12] = 0.5;
        let big_router = Glm5Router::new(&big_w, &big_bias, 16, 3, 2.5)?;
        let big_routing = big_router.select(&vec![0.0; big_n])?;
        assert_eq!(big_routing.experts(), &[12, 513, 599]);
        Ok(())
    }

    // -- routed experts from a source, and the columns of a pass

    const H: usize = 32;
    const I: usize = 32;
    const EXPERTS: usize = 4;
    const TOP_K: usize = 2;

    /// `len` bytes of a deterministic generator, so no two rows are alike.
    fn stream(len: usize, seed: u64) -> Vec<u8> {
        let mut rng = SplitMix64::new(seed | 1);
        (0..len).map(|_| (rng.next_u64() >> 56) as u8).collect()
    }

    /// `rows` Q8_0 rows of 32 values (a scale in f16, then the quants), their scales between
    /// a quarter and four, so every dot is an ordinary number.
    fn q8_rows(rows: usize, seed: u64) -> Vec<u8> {
        let mut out = stream(rows * 34, seed);
        for block in out.as_chunks_mut::<34>().0 {
            block[1] = 0x38 | (block[1] & 0x07);
        }
        out
    }

    /// `len` values between -2 and 2.
    fn values(len: usize, seed: u64) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed | 1);
        (0..len)
            .map(|_| f32::from((rng.next_u64() >> 48) as u16 % 1001) / 250.0 - 2.0)
            .collect()
    }

    type TestResult = Result<(), FfnError>;

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    fn stacks<'a>(
        gate: &'a [u8],
        up: &'a [u8],
        down: &'a [u8],
    ) -> Result<RoutedExperts<'a>, FfnError> {
        RoutedExperts::new(
            ExpertStack::new(DotWeight::Q8_0, gate, EXPERTS)?,
            ExpertStack::new(DotWeight::Q8_0, up, EXPERTS)?,
            ExpertStack::new(DotWeight::Q8_0, down, EXPERTS)?,
            H,
            I,
            7.0,
        )
    }

    fn shared_expert<'a>(
        gate: &'a [u8],
        up: &'a [u8],
        down: &'a [u8],
    ) -> Result<SwiGlu<'a>, FfnError> {
        SwiGlu::new(
            DotMatrix::new(DotWeight::Q8_0, gate),
            DotMatrix::new(DotWeight::Q8_0, up),
            DotMatrix::new(DotWeight::Q8_0, down),
            H,
            I,
            7.0,
        )
    }

    fn scratch_bytes() -> usize {
        crate::ggml_dot::max_activation_scratch_bytes(H.max(I)).unwrap_or(0)
    }

    #[test]
    fn one_column_through_the_columns_of_a_pass_equals_the_single_column_forward() -> TestResult {
        let router_w = values(EXPERTS * H, 1);
        let router_b = values(EXPERTS, 2);
        let gate = q8_rows(EXPERTS * I, 3);
        let up = q8_rows(EXPERTS * I, 4);
        let down = q8_rows(EXPERTS * H, 5);
        let (sh1_gate, sh1_up, sh1_down) = (q8_rows(I, 6), q8_rows(I, 7), q8_rows(H, 8));
        let shared = shared_expert(&sh1_gate, &sh1_up, &sh1_down)?;
        let router = Glm5Router::new(&router_w, &router_b, H, TOP_K, 2.5)?;
        let moe = Glm5Moe::new(router, stacks(&gate, &up, &down)?, shared)?;
        let inputs = values(5 * H, 9);
        let mut xq = vec![0_u8; scratch_bytes()];

        // One column at a time, as the single-column forward does it.
        let mut one = Glm5FfnScratch::new(H, I, EXPERTS, TOP_K);
        let mut column = vec![0.0; H];
        let mut alone = Vec::new();
        let mut tied = 0;
        for x in inputs.as_chunks::<H>().0 {
            tied += usize::from(moe.forward_with_ops::<_, FfnError, _>(
                x,
                &mut xq,
                &mut one,
                &mut column,
                |m, xin, xq, dst| m.mat_vec_with_scratch(xin, xq, dst),
            )?);
            alone.extend(bits(&column));
        }
        // The same columns in one call: every one routed first, then applied.
        let mut batch = Glm5FfnScratch::with_columns(H, I, EXPERTS, TOP_K, 5);
        let mut outs = vec![0.0; 5 * H];
        let tied_columns = moe.forward_columns_with_ops::<_, FfnError, _>(
            &inputs,
            5,
            &mut xq,
            &mut batch,
            &mut outs,
            |m, xin, xq, dst| m.mat_vec_with_scratch(xin, xq, dst),
        )?;
        assert_eq!(tied_columns, tied);
        assert_eq!(bits(&outs), alone);
        // And the allocating reference agrees, column by column.
        assert!(outs.iter().any(|value| *value != 0.0));
        for (x, out) in inputs
            .as_chunks::<H>()
            .0
            .iter()
            .zip(outs.as_chunks::<H>().0)
        {
            let mut reference = vec![0.0; H];
            moe.forward(x, &mut reference)?;
            assert_eq!(bits(out), bits(&reference));
        }
        Ok(())
    }

    #[test]
    fn the_columns_that_tie_in_the_router_are_counted() -> TestResult {
        let zeros = vec![0.0; EXPERTS * H];
        let (gate, up, down) = (
            q8_rows(EXPERTS * I, 51),
            q8_rows(EXPERTS * I, 52),
            q8_rows(EXPERTS * H, 53),
        );
        let (shared_gate, shared_up, shared_down) =
            (q8_rows(I, 54), q8_rows(I, 55), q8_rows(H, 56));
        let shared = shared_expert(&shared_gate, &shared_up, &shared_down)?;
        let inputs = values(3 * H, 57);
        let run = |bias: &[f32]| -> Result<usize, FfnError> {
            let router = Glm5Router::new(&zeros, bias, H, TOP_K, 2.5)?;
            let moe = Glm5Moe::new(router, stacks(&gate, &up, &down)?, shared)?;
            let mut xq = vec![0_u8; scratch_bytes()];
            let mut scratch = Glm5FfnScratch::with_columns(H, I, EXPERTS, TOP_K, 3);
            let mut outs = vec![0.0; 3 * H];
            moe.forward_columns_with_ops::<_, FfnError, _>(
                &inputs,
                3,
                &mut xq,
                &mut scratch,
                &mut outs,
                |m, xin, xq, dst| m.mat_vec_with_scratch(xin, xq, dst),
            )
        };
        // With no logits, the bias alone scores: experts 0 and 1 tie at the cut of every column.
        assert_eq!(run(&[0.25, 0.25, 0.0, 0.0])?, 3);
        assert_eq!(run(&[0.4, 0.3, 0.2, 0.1])?, 0);
        Ok(())
    }

    /// A source over stacks that serves at most `run` columns at a time and writes down what
    /// it is asked, so a test reads the order the MoE block works in.
    #[derive(Debug)]
    struct Recording<'a> {
        gate: ExpertStack<'a>,
        up: ExpertStack<'a>,
        down: ExpertStack<'a>,
        run: usize,
        log: std::cell::RefCell<Vec<String>>,
    }

    impl<'a> Recording<'a> {
        fn new(gate: &'a [u8], up: &'a [u8], down: &'a [u8], run: usize) -> Result<Self, FfnError> {
            Ok(Self {
                gate: ExpertStack::new(DotWeight::Q8_0, gate, EXPERTS)?,
                up: ExpertStack::new(DotWeight::Q8_0, up, EXPERTS)?,
                down: ExpertStack::new(DotWeight::Q8_0, down, EXPERTS)?,
                run,
                log: std::cell::RefCell::new(Vec::new()),
            })
        }
    }

    impl RoutedExpertSource for Recording<'_> {
        fn experts(&self) -> usize {
            EXPERTS
        }

        fn hidden(&self) -> usize {
            H
        }

        fn inter(&self) -> usize {
            I
        }

        fn retain(&self, ids: &[usize], top_k: usize, from: usize) -> Result<usize, FfnError> {
            let columns = ids.len() / top_k;
            let served = self.run.min(columns - from);
            self.log
                .borrow_mut()
                .push(format!("retain {from}..{}", from + served));
            Ok(served)
        }

        fn expert(
            &self,
            id: usize,
            apply: &mut dyn FnMut(SwiGlu<'_>) -> bool,
        ) -> Result<(), FfnError> {
            self.log.borrow_mut().push(format!("expert {id}"));
            apply(stacked_expert(
                &self.gate, &self.up, &self.down, H, I, 7.0, id,
            )?);
            Ok(())
        }
    }

    #[test]
    fn a_source_names_the_runs_and_every_column_keeps_its_routers_order() -> TestResult {
        let router_w = values(EXPERTS * H, 11);
        let router_b = values(EXPERTS, 12);
        let router = Glm5Router::new(&router_w, &router_b, H, TOP_K, 2.5)?;
        let gate = q8_rows(EXPERTS * I, 13);
        let up = q8_rows(EXPERTS * I, 14);
        let down = q8_rows(EXPERTS * H, 15);
        let (sh2_gate, sh2_up, sh2_down) = (q8_rows(I, 16), q8_rows(I, 17), q8_rows(H, 18));
        let shared = shared_expert(&sh2_gate, &sh2_up, &sh2_down)?;
        let stacked = Glm5Moe::new(router, stacks(&gate, &up, &down)?, shared)?;
        let source = Recording::new(&gate, &up, &down, 2)?;
        let moe = Glm5Moe::new(router, RoutedExperts::sourced(&source), shared)?;
        let inputs = values(5 * H, 19);
        let mut xq = vec![0_u8; scratch_bytes()];

        // What the block must do: retain two columns, apply each in its router's order, and so
        // on until the five are applied.
        let mut expected = Vec::new();
        let mut routings = Vec::new();
        for x in inputs.as_chunks::<H>().0 {
            routings.push(moe.router().route(x)?);
        }
        for (r, run) in routings.chunks(2).enumerate() {
            let from = 2 * r;
            expected.push(format!("retain {from}..{}", from + run.len()));
            for routing in run {
                for &id in routing.experts() {
                    expected.push(format!("expert {id}"));
                }
            }
        }

        let mut batch = Glm5FfnScratch::with_columns(H, I, EXPERTS, TOP_K, 5);
        let mut outs = vec![0.0; 5 * H];
        moe.forward_columns_with_ops::<_, FfnError, _>(
            &inputs,
            5,
            &mut xq,
            &mut batch,
            &mut outs,
            |m, xin, xq, dst| m.mat_vec_with_scratch(xin, xq, dst),
        )?;
        assert_eq!(*source.log.borrow(), expected);

        // The same bytes through the source: the stacked block gives the same columns, in one
        // call and one column at a time.
        let mut from_stacks = vec![0.0; 5 * H];
        stacked.forward_columns_with_ops::<_, FfnError, _>(
            &inputs,
            5,
            &mut xq,
            &mut batch,
            &mut from_stacks,
            |m, xin, xq, dst| m.mat_vec_with_scratch(xin, xq, dst),
        )?;
        assert_eq!(bits(&outs), bits(&from_stacks));
        let mut one = Glm5FfnScratch::new(H, I, EXPERTS, TOP_K);
        for (x, out) in inputs
            .as_chunks::<H>()
            .0
            .iter()
            .zip(outs.as_chunks::<H>().0)
        {
            let mut column = vec![0.0; H];
            stacked.forward_with_ops::<_, FfnError, _>(
                x,
                &mut xq,
                &mut one,
                &mut column,
                |m, xin, xq, dst| m.mat_vec_with_scratch(xin, xq, dst),
            )?;
            assert_eq!(bits(out), bits(&column));
        }
        // The routed part alone comes through the source too.
        let mut routed = vec![0.0; H];
        let mut from_stacks_only = vec![0.0; H];
        moe.routed(&routings[3], &inputs[3 * H..4 * H], &mut routed)?;
        stacked.routed(&routings[3], &inputs[3 * H..4 * H], &mut from_stacks_only)?;
        assert_eq!(bits(&routed), bits(&from_stacks_only));
        Ok(())
    }

    /// A source that serves `served` columns at a time and has nothing resident.
    #[derive(Debug)]
    struct Serving(usize);

    impl RoutedExpertSource for Serving {
        fn experts(&self) -> usize {
            EXPERTS
        }

        fn hidden(&self) -> usize {
            H
        }

        fn inter(&self) -> usize {
            I
        }

        fn retain(&self, _ids: &[usize], _top_k: usize, _from: usize) -> Result<usize, FfnError> {
            Ok(self.0)
        }

        fn expert(
            &self,
            _id: usize,
            _apply: &mut dyn FnMut(SwiGlu<'_>) -> bool,
        ) -> Result<(), FfnError> {
            Err(FfnError::Source("nothing is resident".to_owned()))
        }
    }

    #[test]
    fn a_source_that_serves_no_column_or_more_than_are_left_is_an_error() -> TestResult {
        let router_w = values(EXPERTS * H, 21);
        let router_b = values(EXPERTS, 22);
        let router = Glm5Router::new(&router_w, &router_b, H, TOP_K, 2.5)?;
        let (sh3_gate, sh3_up, sh3_down) = (q8_rows(I, 23), q8_rows(I, 24), q8_rows(H, 25));
        let shared = shared_expert(&sh3_gate, &sh3_up, &sh3_down)?;
        let inputs = values(2 * H, 26);
        let mut xq = vec![0_u8; scratch_bytes()];
        for (served, why) in [(0, "serves 0 of the 2"), (3, "serves 3 of the 2")] {
            let source = Serving(served);
            let moe = Glm5Moe::new(router, RoutedExperts::sourced(&source), shared)?;
            let mut scratch = Glm5FfnScratch::with_columns(H, I, EXPERTS, TOP_K, 2);
            let mut outs = vec![0.0; 2 * H];
            let refused = moe.forward_columns_with_ops::<_, FfnError, _>(
                &inputs,
                2,
                &mut xq,
                &mut scratch,
                &mut outs,
                |m, xin, xq, dst| m.mat_vec_with_scratch(xin, xq, dst),
            );
            assert!(
                matches!(&refused, Err(FfnError::Source(text)) if text.contains(why)),
                "{refused:?}"
            );
        }
        // One column retained, none to hand out: the source's own reason comes back.
        let source = Serving(1);
        let moe = Glm5Moe::new(router, RoutedExperts::sourced(&source), shared)?;
        let mut scratch = Glm5FfnScratch::new(H, I, EXPERTS, TOP_K);
        let mut out = vec![0.0; H];
        let refused = moe.forward_with_ops::<_, FfnError, _>(
            &inputs[..H],
            &mut xq,
            &mut scratch,
            &mut out,
            |m, xin, xq, dst| m.mat_vec_with_scratch(xin, xq, dst),
        );
        assert_eq!(
            refused,
            Err(FfnError::Source("nothing is resident".to_owned()))
        );
        let mut outs = vec![0.0; 2 * H];
        // A layer's scratch sized for one column does not hold two columns' routings.
        let source = Serving(2);
        let moe = Glm5Moe::new(router, RoutedExperts::sourced(&source), shared)?;
        let refused = moe.forward_columns_with_ops::<_, FfnError, _>(
            &inputs,
            2,
            &mut xq,
            &mut scratch,
            &mut outs,
            |m, xin, xq, dst| m.mat_vec_with_scratch(xin, xq, dst),
        );
        assert_eq!(
            refused,
            Err(FfnError::Length {
                name: "MoE picked_experts scratch",
                expected: 2 * TOP_K,
                actual: TOP_K,
            })
        );
        Ok(())
    }

    /// A source with the widths it is given.
    #[derive(Debug)]
    struct Shaped(usize, usize);

    impl RoutedExpertSource for Shaped {
        fn experts(&self) -> usize {
            self.0
        }

        fn hidden(&self) -> usize {
            self.1
        }

        fn inter(&self) -> usize {
            I
        }

        fn retain(&self, _ids: &[usize], _top_k: usize, _from: usize) -> Result<usize, FfnError> {
            Ok(1)
        }

        fn expert(
            &self,
            _id: usize,
            _apply: &mut dyn FnMut(SwiGlu<'_>) -> bool,
        ) -> Result<(), FfnError> {
            Err(FfnError::Source("nothing is resident".to_owned()))
        }
    }

    #[test]
    fn a_source_has_to_agree_with_the_router_on_its_experts_and_width() -> TestResult {
        let router_w = values(EXPERTS * H, 31);
        let router_b = values(EXPERTS, 32);
        let router = Glm5Router::new(&router_w, &router_b, H, TOP_K, 2.5)?;
        let (sh4_gate, sh4_up, sh4_down) = (q8_rows(I, 33), q8_rows(I, 34), q8_rows(H, 35));
        let shared = shared_expert(&sh4_gate, &sh4_up, &sh4_down)?;
        let few = Glm5Moe::new(
            router,
            RoutedExperts::sourced(&Shaped(EXPERTS - 1, H)),
            shared,
        )
        .err();
        assert_eq!(
            few,
            Some(FfnError::Length {
                name: "routed experts",
                expected: EXPERTS,
                actual: EXPERTS - 1,
            })
        );
        let narrow = Glm5Moe::new(
            router,
            RoutedExperts::sourced(&Shaped(EXPERTS, H - 1)),
            shared,
        )
        .err();
        assert_eq!(
            narrow,
            Some(FfnError::Length {
                name: "routed expert width",
                expected: H,
                actual: H - 1,
            })
        );
        let moe = Glm5Moe::new(router, RoutedExperts::sourced(&Shaped(EXPERTS, H)), shared)?;
        assert_eq!(moe.num_experts(), EXPERTS);
        assert_eq!(moe.expert_inter(), I);
        Ok(())
    }
}
