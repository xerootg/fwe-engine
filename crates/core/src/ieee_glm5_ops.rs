//! `IeeeLane32` (`ieee-lane32@v1`) deterministic reference definitions for every `GLM-5.3-Flash`
//! non-GEMV small operation, 4-stream `McHyperConnection` (Sinkhorn), and `Glm5Router` / MoE
//! accumulation.
//!
//! Every floating-point operation in this module executes strictly through the `ieee-lane32@v1`
//! primitives in [`crate::ieee_lane32`] (`ieee_add`, `ieee_sub`, `ieee_mul`, `ieee_fma`,
//! `ieee_max`, `ieee_rcp_f32`, `ieee_exp_f32`, `ieee_rsqrt_f32`, `butterfly_reduce_add_32`, and
//! `butterfly_reduce_max_32`), with zero hardware `/`, `sqrt`, or `exp` calls. Each function
//! matches its companion CUDA/HIP kernel in `crates/backend-gpu-kernels/kernels/glm_small.cu`
//! bit-for-bit across all 32-lane wave/warp targets.

use core::fmt;

use crate::glm5::{HC_MIX, HC_STREAMS};
use crate::glm5_ffn::ROUTER_SUM_FLOOR;
use crate::ieee_lane32::{
    IEEE_LANE32_LANES, butterfly_reduce_add_32, butterfly_reduce_max_32, ieee_add, ieee_exp_f32,
    ieee_fma, ieee_max, ieee_mul, ieee_rcp_f32, ieee_rsqrt_f32, ieee_sub,
};

/// Maximum routed expert count supported by [`ieee_route_top_k`] and `fwe_glm_router_top_k_f32`
/// (16 register slots per lane across 32 lanes).
pub const IEEE_ROUTER_MAX_EXPERTS: usize = 512;

/// Maximum active routed experts per token supported by [`ieee_route_top_k`] and
/// `fwe_glm_router_top_k_f32`.
pub const IEEE_ROUTER_MAX_TOP_K: usize = 16;

/// Exact reciprocal of [`HC_STREAMS`] (`1 / 4 = 0.25`) in IEEE binary32.
const HC_MEAN_SCALE: f32 = 0.25_f32;

/// Why an `IeeeLane32` GLM-5.3-Flash small op could not run on its inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IeeeOpError {
    /// A required input or dimension is zero.
    Empty(&'static str),
    /// A slice length did not match the expected geometry.
    Length {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    /// A scalar parameter (epsilon, clamp limit, scaling factor, iteration count) is out of range.
    InvalidParameter(&'static str),
    /// A count exceeded the kernel's compile-time register bound.
    InvalidCount {
        name: &'static str,
        count: usize,
        max: usize,
    },
    /// A parameter or router input contained a NaN or infinity.
    NonFinite(&'static str),
}

impl fmt::Display for IeeeOpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty(what) => write!(f, "{what} must be non-empty"),
            Self::Length {
                name,
                expected,
                actual,
            } => write!(f, "{name}: expected {expected} values, got {actual}"),
            Self::InvalidParameter(why) => write!(f, "invalid parameter: {why}"),
            Self::InvalidCount { name, count, max } => {
                write!(f, "{name} count {count} outside supported range 1..={max}")
            }
            Self::NonFinite(what) => write!(f, "{what} holds a non-finite value"),
        }
    }
}

impl std::error::Error for IeeeOpError {}

fn check_len(name: &'static str, expected: usize, actual: usize) -> Result<(), IeeeOpError> {
    if expected == actual {
        Ok(())
    } else {
        Err(IeeeOpError::Length {
            name,
            expected,
            actual,
        })
    }
}

fn check_non_empty(name: &'static str, len: usize) -> Result<(), IeeeOpError> {
    if len == 0 {
        return Err(IeeeOpError::Empty(name));
    }
    if u32::try_from(len).is_err() {
        return Err(IeeeOpError::InvalidParameter("row length exceeds u32::MAX"));
    }
    Ok(())
}

fn check_non_negative_eps(eps: f32, why: &'static str) -> Result<(), IeeeOpError> {
    if eps.is_finite() && eps >= 0.0 {
        Ok(())
    } else {
        Err(IeeeOpError::InvalidParameter(why))
    }
}

/// 32-lane strided sum of squares reduced via [`butterfly_reduce_add_32`].
fn sum_squares_lane32(x: &[f32]) -> f32 {
    let n = x.len();
    let mut lane_sq = [0.0_f32; IEEE_LANE32_LANES];
    for (lane, slot) in lane_sq.iter_mut().enumerate() {
        let mut acc = 0.0_f32;
        let mut i = lane;
        while i < n {
            let v = x[i];
            acc = ieee_fma(v, v, acc);
            i += IEEE_LANE32_LANES;
        }
        *slot = acc;
    }
    butterfly_reduce_add_32(lane_sq)
}

/// Common RMSNorm reciprocal scale: `rsqrt(sum_sq * rcp(n) + eps)`.
fn rms_norm_scale(x: &[f32], eps: f32) -> Result<f32, IeeeOpError> {
    check_non_empty("rms_norm input", x.len())?;
    check_non_negative_eps(eps, "RMSNorm epsilon must be finite and non-negative")?;
    let sum_sq = sum_squares_lane32(x);
    let inv_n = ieee_rcp_f32(x.len() as f32);
    let mean = ieee_mul(sum_sq, inv_n);
    Ok(ieee_rsqrt_f32(ieee_add(mean, eps)))
}

/// `IeeeLane32` unweighted RMSNorm: `out[i] = x[i] * rsqrt(sum_sq * rcp(n) + eps)`.
///
/// Accumulates squares in 32-lane strided order (`i = lane + 32 * step`) via [`ieee_fma`] and
/// folds lanes with [`butterfly_reduce_add_32`], matching `fwe_glm_rms_norm_f32` bit-for-bit.
pub fn ieee_rms_norm_unweighted(x: &[f32], eps: f32, out: &mut [f32]) -> Result<(), IeeeOpError> {
    check_len("rms_norm output", x.len(), out.len())?;
    let scale = rms_norm_scale(x, eps)?;
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = ieee_mul(v, scale);
    }
    Ok(())
}

/// `IeeeLane32` weighted RMSNorm: `out[i] = (x[i] * scale) * weight[i]`.
///
/// Matches GLM-5.3-Flash's two-op convention (`rms_norm` followed by unfused multiply by `weight`)
/// used by trunk layer norms, MLA `q_a_norm`/`kv_a_norm`, and KDA `output_norm`, and matches
/// `fwe_glm_rms_norm_weighted_f32` bit-for-bit.
pub fn ieee_rms_norm_weighted(
    x: &[f32],
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
) -> Result<(), IeeeOpError> {
    check_len("rms_norm weight", x.len(), weight.len())?;
    check_len("rms_norm output", x.len(), out.len())?;
    let scale = rms_norm_scale(x, eps)?;
    for ((o, &v), &w) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
        *o = ieee_mul(ieee_mul(v, scale), w);
    }
    Ok(())
}

/// `IeeeLane32` L2 normalization matching KDA's per-head Q/K norm (`x / sqrt(sum(x^2) + eps)`).
///
/// Uses 32-lane strided sum-of-squares (`ieee_fma` + [`butterfly_reduce_add_32`]) and
/// `scale = ieee_rsqrt_f32(ieee_add(sum_sq, eps))`, matching `fwe_glm_l2_norm_f32` bit-for-bit.
pub fn ieee_l2_norm(x: &[f32], eps: f32, out: &mut [f32]) -> Result<(), IeeeOpError> {
    check_non_empty("l2_norm input", x.len())?;
    check_len("l2_norm output", x.len(), out.len())?;
    check_non_negative_eps(eps, "L2 norm epsilon must be finite and non-negative")?;
    let sum_sq = sum_squares_lane32(x);
    let scale = ieee_rsqrt_f32(ieee_add(sum_sq, eps));
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = ieee_mul(v, scale);
    }
    Ok(())
}

/// `IeeeLane32` LayerNorm with optional affine `weight` and `bias` (as used by `IndexerWeights`
/// `k_norm` / `k_norm_bias`), matching `fwe_glm_layer_norm_f32` and
/// `fwe_glm_layer_norm_affine_f32` bit-for-bit.
///
/// Computes mean and variance over 32-lane strided accumulators folded by
/// [`butterfly_reduce_add_32`], normalizes `(x[i] - mean) * rsqrt(var + eps)`, and applies
/// optional unfused `* weight[i]` and `+ bias[i]`.
pub fn ieee_layer_norm(
    x: &[f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) -> Result<(), IeeeOpError> {
    let n = x.len();
    check_non_empty("layer_norm input", n)?;
    check_len("layer_norm output", n, out.len())?;
    if let Some(w) = weight {
        check_len("layer_norm weight", n, w.len())?;
    }
    if let Some(b) = bias {
        check_len("layer_norm bias", n, b.len())?;
    }
    check_non_negative_eps(eps, "LayerNorm epsilon must be finite and non-negative")?;

    let mut lane_sum = [0.0_f32; IEEE_LANE32_LANES];
    for (lane, slot) in lane_sum.iter_mut().enumerate() {
        let mut acc = 0.0_f32;
        let mut i = lane;
        while i < n {
            acc = ieee_add(acc, x[i]);
            i += IEEE_LANE32_LANES;
        }
        *slot = acc;
    }
    let sum = butterfly_reduce_add_32(lane_sum);
    let inv_n = ieee_rcp_f32(n as f32);
    let mean = ieee_mul(sum, inv_n);

    let mut lane_var = [0.0_f32; IEEE_LANE32_LANES];
    for (lane, slot) in lane_var.iter_mut().enumerate() {
        let mut acc = 0.0_f32;
        let mut i = lane;
        while i < n {
            let d = ieee_sub(x[i], mean);
            acc = ieee_fma(d, d, acc);
            i += IEEE_LANE32_LANES;
        }
        *slot = acc;
    }
    let sum_var = butterfly_reduce_add_32(lane_var);
    let var = ieee_mul(sum_var, inv_n);
    let scale = ieee_rsqrt_f32(ieee_add(var, eps));

    for (i, (o, &xv)) in out.iter_mut().zip(x.iter()).enumerate() {
        let mut v = ieee_mul(ieee_sub(xv, mean), scale);
        if let Some(w) = weight {
            v = ieee_mul(v, w[i]);
        }
        if let Some(b) = bias {
            v = ieee_add(v, b[i]);
        }
        *o = v;
    }
    Ok(())
}

/// `IeeeLane32` logistic sigmoid: `ieee_rcp_f32(ieee_add(1.0, ieee_exp_f32(-x)))`.
#[inline]
#[must_use]
pub fn ieee_sigmoid(x: f32) -> f32 {
    ieee_rcp_f32(ieee_add(1.0_f32, ieee_exp_f32(-x)))
}

/// `IeeeLane32` SiLU activation: `ieee_mul(x, ieee_sigmoid(x))`.
#[inline]
#[must_use]
pub fn ieee_silu(x: f32) -> f32 {
    ieee_mul(x, ieee_sigmoid(x))
}

/// Applies [`ieee_sigmoid`] elementwise across `x` into `out`.
pub fn ieee_sigmoid_slice(x: &[f32], out: &mut [f32]) -> Result<(), IeeeOpError> {
    check_non_empty("sigmoid input", x.len())?;
    check_len("sigmoid output", x.len(), out.len())?;
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = ieee_sigmoid(v);
    }
    Ok(())
}

/// Applies [`ieee_silu`] elementwise across `x` into `out`.
pub fn ieee_silu_slice(x: &[f32], out: &mut [f32]) -> Result<(), IeeeOpError> {
    check_non_empty("silu input", x.len())?;
    check_len("silu output", x.len(), out.len())?;
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = ieee_silu(v);
    }
    Ok(())
}

/// `IeeeLane32` row-wise softmax: 32-lane strided max ([`butterfly_reduce_max_32`]), shifted
/// `ieee_exp_f32`, 32-lane strided sum ([`butterfly_reduce_add_32`]), and reciprocal scaling
/// (`ieee_rcp_f32`). Matches `fwe_glm_softmax_f32` bit-for-bit.
pub fn ieee_softmax(x: &[f32], out: &mut [f32]) -> Result<(), IeeeOpError> {
    let n = x.len();
    check_non_empty("softmax input", n)?;
    check_len("softmax output", n, out.len())?;

    let mut lane_max = [f32::NEG_INFINITY; IEEE_LANE32_LANES];
    for (lane, slot) in lane_max.iter_mut().enumerate() {
        let mut m = f32::NEG_INFINITY;
        let mut i = lane;
        while i < n {
            m = ieee_max(m, x[i]);
            i += IEEE_LANE32_LANES;
        }
        *slot = m;
    }
    let max_v = butterfly_reduce_max_32(lane_max);

    let mut lane_sum = [0.0_f32; IEEE_LANE32_LANES];
    for (lane, slot) in lane_sum.iter_mut().enumerate() {
        let mut s = 0.0_f32;
        let mut i = lane;
        while i < n {
            let e = ieee_exp_f32(ieee_sub(x[i], max_v));
            out[i] = e;
            s = ieee_add(s, e);
            i += IEEE_LANE32_LANES;
        }
        *slot = s;
    }
    let sum = butterfly_reduce_add_32(lane_sum);
    let inv_sum = ieee_rcp_f32(sum);
    for o in out.iter_mut() {
        *o = ieee_mul(*o, inv_sum);
    }
    Ok(())
}

/// `IeeeLane32` clamped SwiGLU matching GLM-5.3-Flash's `swiglu_clamp` bounds:
/// `g = if limit < gate { limit } else { gate }` (upper-clamped only, NaN preserved),
/// `u = clamp(up, -limit, limit)` (NaN preserved), `out = ieee_mul(ieee_silu(g), u)`.
/// Matches `fwe_glm_swiglu_clamp_f32` bit-for-bit.
pub fn ieee_swiglu_clamp(
    gate: &[f32],
    up: &[f32],
    limit: f32,
    out: &mut [f32],
) -> Result<(), IeeeOpError> {
    check_non_empty("swiglu gate", gate.len())?;
    check_len("swiglu up", gate.len(), up.len())?;
    check_len("swiglu output", gate.len(), out.len())?;
    if !(limit.is_finite() && limit >= 0.0) {
        return Err(IeeeOpError::InvalidParameter(
            "SwiGLU clamp limit must be finite and non-negative",
        ));
    }
    let neg_limit = -limit;
    for ((o, &g_in), &u_in) in out.iter_mut().zip(gate.iter()).zip(up.iter()) {
        let g = if limit < g_in { limit } else { g_in };
        let u = if u_in < neg_limit {
            neg_limit
        } else if limit < u_in {
            limit
        } else {
            u_in
        };
        *o = ieee_mul(ieee_silu(g), u);
    }
    Ok(())
}

/// One token's 4-stream `McHyperConnection` mixing coefficients under `IeeeLane32`, constructed
/// solely by [`ieee_hc_coefficients`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IeeeHcCoefficients {
    pre: [f32; HC_STREAMS],
    post: [f32; HC_STREAMS],
    comb: [[f32; HC_STREAMS]; HC_STREAMS],
}

impl IeeeHcCoefficients {
    /// Per-stream collapse weights (`[HC_STREAMS]`).
    #[must_use]
    pub const fn pre(&self) -> &[f32; HC_STREAMS] {
        &self.pre
    }

    /// Per-stream sublayer output weights (`[HC_STREAMS]`).
    #[must_use]
    pub const fn post(&self) -> &[f32; HC_STREAMS] {
        &self.post
    }

    /// Doubly-stochastic residual mixing matrix `comb[source][dest]` (`[HC_STREAMS][HC_STREAMS]`).
    #[must_use]
    pub const fn comb(&self) -> &[[f32; HC_STREAMS]; HC_STREAMS] {
        &self.comb
    }

    /// Collapses `HC_STREAMS` residual streams into one `hidden`-wide sublayer input via
    /// [`ieee_hc_collapse`].
    pub fn collapse(&self, streams: &[f32], out: &mut [f32]) -> Result<(), IeeeOpError> {
        ieee_hc_collapse(streams, &self.pre, out)
    }

    /// Rebuilds `HC_STREAMS` residual streams from sublayer output `y` and `residual` via
    /// [`ieee_hc_combine`].
    pub fn combine(&self, y: &[f32], residual: &[f32], out: &mut [f32]) -> Result<(), IeeeOpError> {
        ieee_hc_combine(y, residual, &self.post, &self.comb, out)
    }
}

/// Trunk entry: replicates `embedding` (`[hidden]`) into all four streams of `out`
/// (`[HC_STREAMS * hidden]`, stream-major), matching `fwe_glm_hc_embed_f32`.
pub fn ieee_hc_embed(embedding: &[f32], out: &mut [f32]) -> Result<(), IeeeOpError> {
    let hidden = embedding.len();
    check_non_empty("hc_embed embedding", hidden)?;
    let expected = hidden
        .checked_mul(HC_STREAMS)
        .ok_or(IeeeOpError::InvalidParameter("stream width overflows"))?;
    check_len("hc_embed streams", expected, out.len())?;
    for stream in out.chunks_exact_mut(hidden) {
        stream.copy_from_slice(embedding);
    }
    Ok(())
}

/// Hyper-connection input normalization: unweighted `IeeeLane32` RMSNorm over the flattened
/// `HC_STREAMS * hidden` stream vector, matching `fwe_glm_rms_norm_f32`.
pub fn ieee_hc_normalize(
    streams: &[f32],
    rms_eps: f32,
    out: &mut [f32],
) -> Result<(), IeeeOpError> {
    check_non_empty("hc_normalize streams", streams.len())?;
    if !streams.len().is_multiple_of(HC_STREAMS) {
        return Err(IeeeOpError::InvalidParameter(
            "hc_normalize stream length must be a multiple of HC_STREAMS",
        ));
    }
    ieee_rms_norm_unweighted(streams, rms_eps, out)
}

fn sinkhorn_normalize_columns(comb: &mut [[f32; HC_STREAMS]; HC_STREAMS], hc_eps: f32) {
    for d in 0..HC_STREAMS {
        let mut sum = hc_eps;
        for row in comb.iter() {
            sum = ieee_add(sum, row[d]);
        }
        let inv = ieee_rcp_f32(sum);
        for row in comb.iter_mut() {
            row[d] = ieee_mul(row[d], inv);
        }
    }
}

fn sinkhorn_normalize_rows(comb: &mut [[f32; HC_STREAMS]; HC_STREAMS], hc_eps: f32) {
    for row in comb.iter_mut() {
        let mut sum = hc_eps;
        for &v in row.iter() {
            sum = ieee_add(sum, v);
        }
        let inv = ieee_rcp_f32(sum);
        for v in row.iter_mut() {
            *v = ieee_mul(*v, inv);
        }
    }
}

/// Computes `McHyperConnection` `pre`, `post`, and Sinkhorn-normalized `comb` coefficients from
/// the 24-element projection `mixes`, `scale` (`[pre, post, comb]`), `base`, `hc_eps`, and
/// `sinkhorn_iterations` (1 column normalization followed by `sinkhorn_iterations - 1`
/// row-then-column passes), matching `fwe_glm_hc_coefficients_f32` bit-for-bit.
pub fn ieee_hc_coefficients(
    mixes: &[f32; HC_MIX],
    scale: &[f32; 3],
    base: &[f32; HC_MIX],
    hc_eps: f32,
    sinkhorn_iterations: u32,
) -> Result<IeeeHcCoefficients, IeeeOpError> {
    if !(hc_eps.is_finite() && hc_eps > 0.0) {
        return Err(IeeeOpError::InvalidParameter(
            "hc_eps must be finite and positive",
        ));
    }
    if sinkhorn_iterations == 0 {
        return Err(IeeeOpError::InvalidParameter(
            "sinkhorn_iterations must be at least 1",
        ));
    }
    if scale.iter().chain(base.iter()).any(|v| !v.is_finite()) {
        return Err(IeeeOpError::NonFinite("hyper-connection scale or base"));
    }

    let mut pre = [0.0_f32; HC_STREAMS];
    let mut post = [0.0_f32; HC_STREAMS];
    for i in 0..HC_STREAMS {
        let aff_pre = ieee_add(ieee_mul(mixes[i], scale[0]), base[i]);
        pre[i] = ieee_add(ieee_sigmoid(aff_pre), hc_eps);

        let j = HC_STREAMS + i;
        let aff_post = ieee_add(ieee_mul(mixes[j], scale[1]), base[j]);
        post[i] = ieee_mul(2.0_f32, ieee_sigmoid(aff_post));
    }

    let mut comb = [[0.0_f32; HC_STREAMS]; HC_STREAMS];
    for (s, row) in comb.iter_mut().enumerate() {
        for (d, v) in row.iter_mut().enumerate() {
            let idx = 2 * HC_STREAMS + HC_STREAMS * s + d;
            *v = ieee_fma(mixes[idx], scale[2], base[idx]);
        }
        let mut max_v = f32::NEG_INFINITY;
        for &v in row.iter() {
            max_v = ieee_max(max_v, v);
        }
        let mut sum = 0.0_f32;
        for v in row.iter_mut() {
            let e = ieee_exp_f32(ieee_sub(*v, max_v));
            *v = e;
            sum = ieee_add(sum, e);
        }
        let inv = ieee_rcp_f32(sum);
        for v in row.iter_mut() {
            *v = ieee_fma(*v, inv, hc_eps);
        }
    }

    sinkhorn_normalize_columns(&mut comb, hc_eps);
    for _ in 1..sinkhorn_iterations {
        sinkhorn_normalize_rows(&mut comb, hc_eps);
        sinkhorn_normalize_columns(&mut comb, hc_eps);
    }

    Ok(IeeeHcCoefficients { pre, post, comb })
}

/// 4-stream collapse before a mixer or FFN: `out[i] = Σ_s pre[s] * streams[s][i]` accumulated in
/// stream order `0..4` with [`ieee_fma`], matching `fwe_glm_hc_collapse_f32` bit-for-bit.
pub fn ieee_hc_collapse(
    streams: &[f32],
    pre: &[f32; HC_STREAMS],
    out: &mut [f32],
) -> Result<(), IeeeOpError> {
    let hidden = out.len();
    check_non_empty("hc_collapse output", hidden)?;
    let expected = hidden
        .checked_mul(HC_STREAMS)
        .ok_or(IeeeOpError::InvalidParameter("stream width overflows"))?;
    check_len("hc_collapse streams", expected, streams.len())?;

    for (i, o) in out.iter_mut().enumerate() {
        let mut sum = 0.0_f32;
        for (s, &w) in pre.iter().enumerate() {
            sum = ieee_fma(streams[s * hidden + i], w, sum);
        }
        *o = sum;
    }
    Ok(())
}

/// 4-stream rebuild after a mixer or FFN: `out[d][i] = y[i] * post[d] + Σ_s residual[s][i] *
/// comb[s][d]`, starting with unfused `ieee_mul(y[i], post[d])` followed by 4 fused
/// `ieee_fma` steps in source stream order `0..4`, matching `fwe_glm_hc_combine_f32` bit-for-bit.
pub fn ieee_hc_combine(
    y: &[f32],
    residual: &[f32],
    post: &[f32; HC_STREAMS],
    comb: &[[f32; HC_STREAMS]; HC_STREAMS],
    out: &mut [f32],
) -> Result<(), IeeeOpError> {
    let hidden = y.len();
    check_non_empty("hc_combine y", hidden)?;
    let expected = hidden
        .checked_mul(HC_STREAMS)
        .ok_or(IeeeOpError::InvalidParameter("stream width overflows"))?;
    check_len("hc_combine residual", expected, residual.len())?;
    check_len("hc_combine output", expected, out.len())?;

    for (d, (dst_stream, &post_d)) in out.chunks_exact_mut(hidden).zip(post.iter()).enumerate() {
        for (i, (o, &yi)) in dst_stream.iter_mut().zip(y.iter()).enumerate() {
            let mut sum = ieee_mul(yi, post_d);
            for (s, comb_row) in comb.iter().enumerate() {
                sum = ieee_fma(residual[s * hidden + i], comb_row[d], sum);
            }
            *o = sum;
        }
    }
    Ok(())
}

/// Trunk exit mean over 4 streams: `(((s0 + s1) + s2) + s3) * 0.25` via unfused [`ieee_add`] and
/// [`ieee_mul`], matching `fwe_glm_hc_mean_f32` bit-for-bit.
pub fn ieee_hc_mean(streams: &[f32], out: &mut [f32]) -> Result<(), IeeeOpError> {
    let hidden = out.len();
    check_non_empty("hc_mean output", hidden)?;
    let expected = hidden
        .checked_mul(HC_STREAMS)
        .ok_or(IeeeOpError::InvalidParameter("stream width overflows"))?;
    check_len("hc_mean streams", expected, streams.len())?;

    for (i, o) in out.iter_mut().enumerate() {
        let mut sum = streams[i];
        for s in 1..HC_STREAMS {
            sum = ieee_add(sum, streams[s * hidden + i]);
        }
        *o = ieee_mul(sum, HC_MEAN_SCALE);
    }
    Ok(())
}

/// Diagnostic metadata returned by [`ieee_route_top_k`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IeeeRouteMeta {
    divisor: f32,
    tied: bool,
}

impl IeeeRouteMeta {
    /// Normalization denominator (`ieee_max(sum, ROUTER_SUM_FLOOR)` when `norm_weights` is `true`,
    /// or `1.0` otherwise).
    #[must_use]
    pub const fn divisor(&self) -> f32 {
        self.divisor
    }

    /// `true` if any two selected experts shared an equal biased selection score, or if the
    /// `top_k`-th selected expert tied an unselected expert at the cut.
    #[must_use]
    pub const fn tied(&self) -> bool {
        self.tied
    }
}

/// `IeeeLane32` sigmoid + bias top-`k` router (`Glm5Router`) over up to
/// [`IEEE_ROUTER_MAX_EXPERTS`] experts and [`IEEE_ROUTER_MAX_TOP_K`] winners, matching
/// `fwe_glm_router_top_k_f32` bit-for-bit.
///
/// Selection computes `p_e = ieee_sigmoid(logits[e])`, `score_e = ieee_add(p_e, bias[e])`, and
/// picks the `top_k` largest scores under strict lower-expert-index-wins tie-breaking
/// (`a > b || (a == b && idx_a < idx_b)`). Unbiased probabilities `p_e` of the winners are
/// optionally normalized in slot order `0..top_k` via `denom = ieee_max(sum, ROUTER_SUM_FLOOR)`,
/// `inv = ieee_rcp_f32(denom)`, `w = ieee_mul(ieee_mul(p_e, inv), scaling_factor)`.
#[allow(clippy::too_many_arguments)]
pub fn ieee_route_top_k(
    logits: &[f32],
    bias: &[f32],
    top_k: usize,
    norm_weights: bool,
    scaling_factor: f32,
    out_experts: &mut [u32],
    out_weights: &mut [f32],
) -> Result<IeeeRouteMeta, IeeeOpError> {
    let n_experts = logits.len();
    if n_experts == 0 || n_experts > IEEE_ROUTER_MAX_EXPERTS {
        return Err(IeeeOpError::InvalidCount {
            name: "n_experts",
            count: n_experts,
            max: IEEE_ROUTER_MAX_EXPERTS,
        });
    }
    check_len("router bias", n_experts, bias.len())?;
    let max_k = n_experts.min(IEEE_ROUTER_MAX_TOP_K);
    if top_k == 0 || top_k > max_k {
        return Err(IeeeOpError::InvalidCount {
            name: "top_k",
            count: top_k,
            max: max_k,
        });
    }
    check_len("router out_experts", top_k, out_experts.len())?;
    check_len("router out_weights", top_k, out_weights.len())?;
    if !(scaling_factor.is_finite() && scaling_factor > 0.0) {
        return Err(IeeeOpError::InvalidParameter(
            "router scaling_factor must be finite and positive",
        ));
    }
    if logits.iter().any(|v| !v.is_finite()) {
        return Err(IeeeOpError::NonFinite("router logits"));
    }
    if bias.iter().any(|v| !v.is_finite()) {
        return Err(IeeeOpError::NonFinite("router bias"));
    }

    let mut probs = [0.0_f32; IEEE_ROUTER_MAX_EXPERTS];
    let mut scores = [0.0_f32; IEEE_ROUTER_MAX_EXPERTS];
    let mut taken = [false; IEEE_ROUTER_MAX_EXPERTS];
    for e in 0..n_experts {
        let p = ieee_sigmoid(logits[e]);
        probs[e] = p;
        scores[e] = ieee_add(p, bias[e]);
    }

    let mut picked_scores = [0.0_f32; IEEE_ROUTER_MAX_TOP_K];
    let mut picked_probs = [0.0_f32; IEEE_ROUTER_MAX_TOP_K];
    for slot in 0..top_k {
        let mut best_score = f32::NEG_INFINITY;
        let mut best_id = usize::MAX;
        for e in 0..n_experts {
            if taken[e] {
                continue;
            }
            let s = scores[e];
            if best_id == usize::MAX || s > best_score || (s == best_score && e < best_id) {
                best_score = s;
                best_id = e;
            }
        }
        taken[best_id] = true;
        out_experts[slot] = best_id as u32;
        picked_scores[slot] = best_score;
        picked_probs[slot] = probs[best_id];
    }

    let inner_tie = picked_scores[..top_k]
        .windows(2)
        .any(|pair| pair[0] == pair[1]);
    let cut_score = picked_scores[top_k - 1];
    let cut_tie = (0..n_experts).any(|e| !taken[e] && scores[e] == cut_score);
    let tied = inner_tie || cut_tie;

    let divisor = if norm_weights {
        let mut sum = 0.0_f32;
        for &p in &picked_probs[..top_k] {
            sum = ieee_add(sum, p);
        }
        let denom = ieee_max(sum, ROUTER_SUM_FLOOR);
        let inv = ieee_rcp_f32(denom);
        for (dst, &p) in out_weights.iter_mut().zip(&picked_probs[..top_k]) {
            *dst = ieee_mul(ieee_mul(p, inv), scaling_factor);
        }
        denom
    } else {
        for (dst, &p) in out_weights.iter_mut().zip(&picked_probs[..top_k]) {
            *dst = ieee_mul(p, scaling_factor);
        }
        1.0_f32
    };

    Ok(IeeeRouteMeta { divisor, tied })
}

/// `IeeeLane32` MoE output accumulation across `top_k` routed experts (`expert_outs` laid out as
/// `[top_k][hidden]`) with `weights` (`[top_k]`) and optional `shared_out` (`[hidden]`), matching
/// `fwe_glm_moe_accumulate_f32` and `fwe_glm_moe_accumulate_with_shared_f32` bit-for-bit.
///
/// Accumulates in slot order `0..top_k` starting from `ieee_mul(expert_outs[0][i], weights[0])`,
/// adding each subsequent `ieee_mul(expert_outs[slot][i], weights[slot])` via unfused [`ieee_add`],
/// and finally adding `shared_out[i]` when present.
pub fn ieee_moe_accumulate(
    expert_outs: &[f32],
    weights: &[f32],
    shared_out: Option<&[f32]>,
    hidden: usize,
    out: &mut [f32],
) -> Result<(), IeeeOpError> {
    check_non_empty("moe hidden", hidden)?;
    let top_k = weights.len();
    check_non_empty("moe weights", top_k)?;
    let expected_exps = top_k
        .checked_mul(hidden)
        .ok_or(IeeeOpError::InvalidParameter(
            "expert output size overflows",
        ))?;
    check_len("moe expert_outs", expected_exps, expert_outs.len())?;
    check_len("moe output", hidden, out.len())?;
    if let Some(shared) = shared_out {
        check_len("moe shared_out", hidden, shared.len())?;
    }

    for (i, o) in out.iter_mut().enumerate() {
        let mut acc = ieee_mul(expert_outs[i], weights[0]);
        for (slot, &w) in weights.iter().enumerate().skip(1) {
            let weighted = ieee_mul(expert_outs[slot * hidden + i], w);
            acc = ieee_add(acc, weighted);
        }
        if let Some(shared) = shared_out {
            acc = ieee_add(acc, shared[i]);
        }
        *o = acc;
    }
    Ok(())
}

/// `IeeeLane32` scaled dense `F32` matrix-vector projection (`F32Island` tensors such as
/// `blk.{il}.ffn_gate_inp.weight` router weights and `blk.{il}.indexer.proj.weight` head
/// projections), matching `fwe_glm_gemv_f32_scaled` bit-for-bit.
///
/// - `weights` is row-major `[out_dim][in_dim]`.
/// - `x` is column-major `[cols][in_dim]`.
/// - `out` is column-major `[cols][out_dim]`.
/// - Each output `(col, row)` accumulates 32 strided `ieee_fma` lanes (`lane = 0..32`,
///   `i = lane, lane + 32, ...`), reduces across lanes with [`butterfly_reduce_add_32`], and
///   scales the sum via unfused `ieee_mul(sum, scale)`.
pub fn ieee_gemv_f32_scaled(
    weights: &[f32],
    x: &[f32],
    in_dim: usize,
    out_dim: usize,
    cols: usize,
    scale: f32,
    out: &mut [f32],
) -> Result<(), IeeeOpError> {
    check_non_empty("gemv_f32_scaled in_dim", in_dim)?;
    check_non_empty("gemv_f32_scaled out_dim", out_dim)?;
    check_non_empty("gemv_f32_scaled cols", cols)?;
    if !scale.is_finite() {
        return Err(IeeeOpError::NonFinite("gemv_f32_scaled scale"));
    }
    let expected_w = out_dim
        .checked_mul(in_dim)
        .ok_or(IeeeOpError::InvalidParameter("weights length overflows"))?;
    let expected_x = cols
        .checked_mul(in_dim)
        .ok_or(IeeeOpError::InvalidParameter("input length overflows"))?;
    let expected_out = cols
        .checked_mul(out_dim)
        .ok_or(IeeeOpError::InvalidParameter("output length overflows"))?;
    check_len("gemv_f32_scaled weights", expected_w, weights.len())?;
    check_len("gemv_f32_scaled x", expected_x, x.len())?;
    check_len("gemv_f32_scaled out", expected_out, out.len())?;

    for col in 0..cols {
        let x_col = &x[col * in_dim..(col + 1) * in_dim];
        let out_col = &mut out[col * out_dim..(col + 1) * out_dim];
        for (row, dst) in out_col.iter_mut().enumerate() {
            let w_row = &weights[row * in_dim..(row + 1) * in_dim];
            let mut lane_acc = [0.0_f32; IEEE_LANE32_LANES];
            for (lane, slot) in lane_acc.iter_mut().enumerate() {
                let mut acc = 0.0_f32;
                let mut i = lane;
                while i < in_dim {
                    acc = ieee_fma(w_row[i], x_col[i], acc);
                    i += IEEE_LANE32_LANES;
                }
                *slot = acc;
            }
            let sum = butterfly_reduce_add_32(lane_acc);
            *dst = ieee_mul(sum, scale);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_ops::{norm as ggml_norm, rms_norm as ggml_rms_norm, swiglu_clamp};
    use crate::glm5::{Glm5Mixer, Glm5Spec, McHyperConnection};
    use crate::glm5_ffn::Glm5Router;
    use crate::kda::{GateForm, KDA_L2_EPS, KdaSpec};

    #[test]
    fn rms_norm_l2_norm_and_layer_norm_match_mathematical_definitions() -> Result<(), IeeeOpError> {
        let n = 128usize;
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) - 63.5) * 0.0625).collect();
        let w: Vec<f32> = (0..n).map(|i| 0.5 + ((i % 11) as f32) * 0.1).collect();
        let b: Vec<f32> = (0..n).map(|i| -0.25 + ((i % 7) as f32) * 0.08).collect();
        let eps = 1e-5_f32;

        // Unweighted & weighted RMSNorm close to ggml reference.
        let mut out_u = vec![0.0_f32; n];
        let mut out_w = vec![0.0_f32; n];
        let mut ref_u = vec![0.0_f32; n];
        ieee_rms_norm_unweighted(&x, eps, &mut out_u)?;
        ieee_rms_norm_weighted(&x, &w, eps, &mut out_w)?;
        assert!(ggml_rms_norm(&x, eps, &mut ref_u).is_ok());
        for i in 0..n {
            assert!((out_u[i] - ref_u[i]).abs() < 1e-6);
            assert!((out_w[i] - ref_u[i] * w[i]).abs() < 2e-6);
        }

        // L2 norm matches KDA's `x / sqrt(sum(x^2) + KDA_L2_EPS)`.
        let mut l2_out = vec![0.0_f32; n];
        ieee_l2_norm(&x, KDA_L2_EPS, &mut l2_out)?;
        let kda_spec = KdaSpec::new(1, n, GateForm::LowerBoundSigmoid { bound: -5.0 }, eps);
        assert!(kda_spec.is_ok());
        if let Ok(spec) = kda_spec {
            let mut kda_ref = vec![0.0_f32; n];
            assert!(spec.l2_norm(&x, &mut kda_ref).is_ok());
            for i in 0..n {
                assert!((l2_out[i] - kda_ref[i]).abs() < 1e-6);
            }
        }

        // LayerNorm with and without affine matches ggml `norm`.
        let mut ln_plain = vec![0.0_f32; n];
        let mut ln_aff = vec![0.0_f32; n];
        let mut ref_ln = vec![0.0_f32; n];
        ieee_layer_norm(&x, None, None, 1e-6, &mut ln_plain)?;
        ieee_layer_norm(&x, Some(&w), Some(&b), 1e-6, &mut ln_aff)?;
        assert!(ggml_norm(&x, 1e-6, &mut ref_ln).is_ok());
        for i in 0..n {
            assert!((ln_plain[i] - ref_ln[i]).abs() < 1e-6);
            assert!((ln_aff[i] - (ref_ln[i] * w[i] + b[i])).abs() < 2e-6);
        }

        // Non-multiple-of-32 lengths (e.g. 1, 5, 37) work cleanly.
        for short_n in [1usize, 5, 37] {
            let sx = &x[..short_n];
            let mut sy = vec![0.0_f32; short_n];
            ieee_rms_norm_unweighted(sx, eps, &mut sy)?;
            ieee_l2_norm(sx, eps, &mut sy)?;
            ieee_layer_norm(sx, None, None, eps, &mut sy)?;
            ieee_softmax(sx, &mut sy)?;
            let sum: f32 = sy.iter().sum();
            assert!((sum - 1.0_f32).abs() < 1e-5);
        }
        Ok(())
    }

    #[test]
    fn swiglu_clamp_preserves_asymmetric_bounds_and_nan() -> Result<(), IeeeOpError> {
        let gate = [-25.0_f32, -10.0, 0.0, 5.0, 10.0, 25.0, f32::NAN];
        let up = [-25.0_f32, -10.0, -0.0, 5.0, 10.0, 25.0, 1.0];
        let mut out = [0.0_f32; 7];
        ieee_swiglu_clamp(&gate, &up, 10.0, &mut out)?;

        // Gate is NOT lower-clamped: gate = -25 stays -25 (~0), while gate = +25 clamps to 10.
        assert!(out[0].abs() < 1e-6);
        assert_eq!(out[4].to_bits(), out[5].to_bits());
        assert!(out[6].is_nan());

        let mut ref_out = [0.0_f32; 6];
        assert!(swiglu_clamp(&gate[..6], &up[..6], 10.0, &mut ref_out).is_ok());
        for i in 0..6 {
            assert!((out[i] - ref_out[i]).abs() < 1e-4);
        }
        Ok(())
    }

    #[test]
    fn hc_sinkhorn_20_and_stream_ops_match_glm5_spec() -> Result<(), IeeeOpError> {
        let hidden = 64usize;
        let spec_res = Glm5Spec::new(hidden, vec![Glm5Mixer::Kda], 1, 0, 1e-5, 1e-6, 20);
        assert!(spec_res.is_ok());
        let Ok(spec) = spec_res else {
            return Err(IeeeOpError::InvalidParameter("spec failed"));
        };
        let scale = [0.15_f32, 0.25, 0.35];
        let mut base = [0.0_f32; HC_MIX];
        let mut mixes = [0.0_f32; HC_MIX];
        for i in 0..HC_MIX {
            base[i] = ((i as f32) - 11.5) * 0.05;
            mixes[i] = ((i as f32) * 1.37 - 14.0) * 0.12;
        }

        let hc_res = McHyperConnection::new(&spec, &scale, &base);
        assert!(hc_res.is_ok());
        let Ok(hc) = hc_res else {
            return Err(IeeeOpError::InvalidParameter("hc failed"));
        };
        let ref_c = hc.coefficients(&mixes);
        let ieee_c = ieee_hc_coefficients(&mixes, &scale, &base, spec.hc_eps(), 20)?;

        for i in 0..HC_STREAMS {
            assert!((ieee_c.pre()[i] - ref_c.pre()[i]).abs() < 1e-6);
            assert!((ieee_c.post()[i] - ref_c.post()[i]).abs() < 1e-6);
            let mut row_sum = 0.0_f32;
            let mut col_sum = 0.0_f32;
            for j in 0..HC_STREAMS {
                assert!((ieee_c.comb()[i][j] - ref_c.comb()[i][j]).abs() < 1e-5);
                row_sum += ieee_c.comb()[i][j];
                col_sum += ieee_c.comb()[j][i];
            }
            assert!((row_sum - 1.0_f32).abs() < 1e-4);
            assert!((col_sum - 1.0_f32).abs() < 1e-4);
        }

        let emb: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.03 - 1.0).collect();
        let mut streams = vec![0.0_f32; HC_STREAMS * hidden];
        ieee_hc_embed(&emb, &mut streams)?;
        let mut normed = vec![0.0_f32; HC_STREAMS * hidden];
        ieee_hc_normalize(&streams, spec.rms_eps(), &mut normed)?;
        let mut collapsed = vec![0.0_f32; hidden];
        ieee_c.collapse(&streams, &mut collapsed)?;
        let y: Vec<f32> = (0..hidden).map(|i| ((i as f32) - 31.0) * 0.05).collect();
        let mut rebuilt = vec![0.0_f32; HC_STREAMS * hidden];
        ieee_c.combine(&y, &streams, &mut rebuilt)?;
        let mut mean = vec![0.0_f32; hidden];
        ieee_hc_mean(&rebuilt, &mut mean)?;

        let mut ref_collapsed = vec![0.0_f32; hidden];
        let mut ref_rebuilt = vec![0.0_f32; HC_STREAMS * hidden];
        let mut ref_mean = vec![0.0_f32; hidden];
        assert!(ref_c.collapse(&streams, &mut ref_collapsed).is_ok());
        assert!(ref_c.combine(&y, &streams, &mut ref_rebuilt).is_ok());
        assert!(spec.hc_mean(&ref_rebuilt, &mut ref_mean).is_ok());
        for i in 0..hidden {
            assert!((collapsed[i] - ref_collapsed[i]).abs() < 1e-5);
            assert!((mean[i] - ref_mean[i]).abs() < 1e-5);
        }
        Ok(())
    }

    #[test]
    fn router_288_top_8_breaks_ties_by_lower_expert_index_and_applies_floor()
    -> Result<(), IeeeOpError> {
        let n_experts = 288usize;
        let top_k = 8usize;
        let mut logits = vec![-2.0_f32; n_experts];
        let mut bias = vec![0.0_f32; n_experts];
        for e in 0..n_experts {
            logits[e] = -3.0 + ((e * 37) % 100) as f32 * 0.02;
            bias[e] = ((e * 13) % 29) as f32 * 0.01 - 0.14;
        }
        // Force an exact tie at the top between experts 17, 145, and 251.
        for &e in &[17usize, 145, 251] {
            logits[e] = 4.0;
            bias[e] = 0.5;
        }

        let mut experts = [0u32; 8];
        let mut weights = [0.0_f32; 8];
        let meta = ieee_route_top_k(&logits, &bias, top_k, true, 2.5, &mut experts, &mut weights)?;
        assert!(meta.tied());
        assert_eq!(&experts[..3], &[17, 145, 251]);

        // Cross-check against `Glm5Router::select`.
        let dummy_w = vec![0.0_f32; n_experts * 16];
        let router_res = Glm5Router::new(&dummy_w, &bias, 16, top_k, 2.5);
        assert!(router_res.is_ok());
        if let Ok(router) = router_res {
            let ref_r = router.select(&logits);
            assert!(ref_r.is_ok());
            if let Ok(ref_r) = ref_r {
                let ref_ids: Vec<u32> = ref_r.experts().iter().map(|&e| e as u32).collect();
                assert_eq!(experts.as_slice(), ref_ids.as_slice());
                for (a, b) in weights.iter().zip(ref_r.weights()) {
                    assert!((*a - *b).abs() < 1e-5);
                }
            }
        }

        // Extreme negative logits hit `ROUTER_SUM_FLOOR`.
        let cold_logits = vec![-100.0_f32; n_experts];
        let zero_bias = vec![0.0_f32; n_experts];
        let cold_meta = ieee_route_top_k(
            &cold_logits,
            &zero_bias,
            top_k,
            true,
            2.5,
            &mut experts,
            &mut weights,
        )?;
        assert_eq!(cold_meta.divisor().to_bits(), ROUTER_SUM_FLOOR.to_bits());
        assert_eq!(experts, [0, 1, 2, 3, 4, 5, 6, 7]);
        Ok(())
    }

    #[test]
    fn moe_accumulate_handles_with_and_without_shared_expert() -> Result<(), IeeeOpError> {
        let hidden = 8usize;
        let top_k = 4usize;
        let expert_outs: Vec<f32> = (0..top_k * hidden)
            .map(|i| ((i as f32) - 15.5) * 0.25)
            .collect();
        let weights = [0.7_f32, 0.5, 0.3, 0.2];
        let shared: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.1 - 0.3).collect();

        let mut out_only = vec![0.0_f32; hidden];
        let mut out_shared = vec![0.0_f32; hidden];
        ieee_moe_accumulate(&expert_outs, &weights, None, hidden, &mut out_only)?;
        ieee_moe_accumulate(
            &expert_outs,
            &weights,
            Some(&shared),
            hidden,
            &mut out_shared,
        )?;
        for i in 0..hidden {
            assert_eq!(
                out_shared[i].to_bits(),
                ieee_add(out_only[i], shared[i]).to_bits()
            );
        }
        Ok(())
    }

    #[test]
    fn gemv_f32_scaled_matches_f64_reference_and_is_column_invariant() -> Result<(), IeeeOpError> {
        let in_dim = 73usize;
        let out_dim = 19usize;
        let cols = 4usize;
        let weights: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.025)
            .collect();
        let x: Vec<f32> = (0..cols * in_dim)
            .map(|i| (((i * 29 + 5) % 83) as f32 - 41.0) * 0.03)
            .collect();
        let scale = ieee_rsqrt_f32((128 * 32) as f32);

        let mut out_batched = vec![0.0_f32; cols * out_dim];
        ieee_gemv_f32_scaled(&weights, &x, in_dim, out_dim, cols, scale, &mut out_batched)?;

        for col in 0..cols {
            let mut out_solo = vec![0.0_f32; out_dim];
            ieee_gemv_f32_scaled(
                &weights,
                &x[col * in_dim..(col + 1) * in_dim],
                in_dim,
                out_dim,
                1,
                scale,
                &mut out_solo,
            )?;
            for row in 0..out_dim {
                assert_eq!(
                    out_batched[col * out_dim + row].to_bits(),
                    out_solo[row].to_bits()
                );
                let mut ref_sum = 0.0_f64;
                for i in 0..in_dim {
                    ref_sum +=
                        f64::from(weights[row * in_dim + i]) * f64::from(x[col * in_dim + i]);
                }
                let ref_val = (ref_sum * f64::from(scale)) as f32;
                assert!((out_solo[row] - ref_val).abs() < 1e-5);
            }
        }

        // Rejects zero dimensions and non-finite scale.
        let mut dummy = vec![0.0_f32; out_dim];
        assert!(
            ieee_gemv_f32_scaled(&weights, &x[..in_dim], 0, out_dim, 1, 1.0, &mut dummy).is_err()
        );
        assert!(
            ieee_gemv_f32_scaled(
                &weights,
                &x[..in_dim],
                in_dim,
                out_dim,
                1,
                f32::NAN,
                &mut dummy
            )
            .is_err()
        );
        Ok(())
    }
}
