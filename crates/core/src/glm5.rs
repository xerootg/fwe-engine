//! GLM-5.3-Flash domain model: the layer schedule (`Glm5Spec`) and the manifold-constrained
//! hyper-connection residual stream (`McHyperConnection`), in the llama.cpp fork's CPU rounding.
//!
//! The residual is four streams of `hidden` values. Before each mixer and each FFN the streams are
//! collapsed to one vector with per-stream weights `pre`; after it they are rebuilt as
//! `post[d] * y + Σ_s comb[s][d] * residual[s]`. The coefficients come from one projection of the
//! RMS-normalised, flattened streams (`docs/spec/glm-5.3-flash/SPEC.md` §5). The fork keeps all of
//! it in `f32` (the model code rounds `post`, `comb` and the collapse to bf16); fwe follows the fork.

use crate::attention::KvPrecision;
use crate::ggml_ops::{F32_DOT_STEP, OpError, rms_norm, sigmoid};
use crate::glm5_ffn::SWIGLU_MIN_LIMIT;
use crate::glm5_indexer::{IndexerError, IndexerSpec};
use crate::glm5_mla::{MlaError, MlaSpec};
use crate::kda::{GateForm, KdaError, KdaSpec};

/// Residual streams per token. The fork supports no other count.
pub const HC_STREAMS: usize = 4;

/// Projection rows per hyper-connection: 4 `pre`, 4 `post`, 16 `comb`.
pub const HC_MIX: usize = (2 + HC_STREAMS) * HC_STREAMS;

/// `<|begin_of_image|>`: opens an image span in the chat template (`SPEC.md` §9).
pub const GLM5_BEGIN_OF_IMAGE_TOKEN_ID: u32 = 154_830;

/// `<|end_of_image|>`: closes an image span in the chat template (`SPEC.md` §9).
pub const GLM5_END_OF_IMAGE_TOKEN_ID: u32 = 154_831;

/// `<|image|>` (`image_token_id`): one placeholder per projector output row; the text model sees
/// the projected image embedding in its place (`SPEC.md` §9, §11).
pub const GLM5_IMAGE_TOKEN_ID: u32 = 154_854;

/// The token mixer of one trunk layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Glm5Mixer {
    /// Kimi delta attention (recurrent).
    Kda,
    /// NoPE latent attention with the k-pool indexer.
    Dsa,
}

/// The FFN of one trunk layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Glm5Ffn {
    /// Dense SwiGLU (the leading layers).
    Dense,
    /// Routed experts plus a shared expert.
    Moe,
}

/// Shape and schedule of a GLM-5.3-Flash text model.
#[derive(Debug, Clone, PartialEq)]
pub struct Glm5Spec {
    hidden: usize,
    mixers: Vec<Glm5Mixer>,
    dense_lead: usize,
    nextn_layers: usize,
    rms_eps: f32,
    hc_eps: f32,
    sinkhorn_iterations: u32,
}

/// Why a `Glm5Spec`, `Glm5Config`, or hyper-connection could not be built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Glm5Error {
    /// A size that must be positive is zero.
    ZeroSize(&'static str),
    /// More dense FFN layers than trunk layers.
    DenseLeadTooLong { dense_lead: usize, layers: usize },
    /// An epsilon that must be positive and finite is not.
    BadEpsilon(&'static str),
    /// A parameter tensor holds a NaN or an infinity.
    NonFinite(&'static str),
    /// A configuration invariant was violated.
    InvalidConfig(&'static str),
    /// A special/EOS token ID exceeds `vocab_size`.
    InvalidTokenId { token_id: u32, vocab_size: usize },
    /// Invalid KDA mixer specification.
    Kda(KdaError),
    /// Invalid MLA latent attention specification.
    Mla(MlaError),
    /// Invalid k-pool indexer specification.
    Indexer(IndexerError),
    /// A reference op refused its slices.
    Op(OpError),
    /// A tensor or buffer has the wrong length.
    Length {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
}

impl core::fmt::Display for Glm5Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ZeroSize(what) => write!(f, "{what} must be positive"),
            Self::DenseLeadTooLong { dense_lead, layers } => {
                write!(f, "{dense_lead} dense FFN layers in a {layers}-layer trunk")
            }
            Self::BadEpsilon(what) => write!(f, "{what} must be positive and finite"),
            Self::NonFinite(what) => write!(f, "{what} holds a non-finite value"),
            Self::InvalidConfig(why) => write!(f, "invalid GLM-5.3-Flash config: {why}"),
            Self::InvalidTokenId {
                token_id,
                vocab_size,
            } => write!(
                f,
                "token ID {token_id} out of range for vocabulary size {vocab_size}"
            ),
            Self::Kda(e) => write!(f, "{e}"),
            Self::Mla(e) => write!(f, "{e}"),
            Self::Indexer(e) => write!(f, "{e}"),
            Self::Op(e) => write!(f, "{e}"),
            Self::Length {
                what,
                expected,
                actual,
            } => write!(f, "{what}: expected {expected} values, got {actual}"),
        }
    }
}

impl std::error::Error for Glm5Error {}

impl From<OpError> for Glm5Error {
    fn from(e: OpError) -> Self {
        Self::Op(e)
    }
}

impl From<KdaError> for Glm5Error {
    fn from(e: KdaError) -> Self {
        Self::Kda(e)
    }
}

impl From<MlaError> for Glm5Error {
    fn from(e: MlaError) -> Self {
        Self::Mla(e)
    }
}

impl From<IndexerError> for Glm5Error {
    fn from(e: IndexerError) -> Self {
        Self::Indexer(e)
    }
}

fn check_eps(eps: f32, what: &'static str) -> Result<f32, Glm5Error> {
    if eps.is_finite() && eps > 0.0 {
        Ok(eps)
    } else {
        Err(Glm5Error::BadEpsilon(what))
    }
}

fn check_len(what: &'static str, expected: usize, actual: usize) -> Result<(), Glm5Error> {
    if expected == actual {
        Ok(())
    } else {
        Err(Glm5Error::Length {
            what,
            expected,
            actual,
        })
    }
}

impl Glm5Spec {
    /// Validates a schedule: `mixers[i]` is trunk layer `i`'s mixer, the first `dense_lead` layers
    /// have a dense FFN and the rest MoE; `nextn_layers` draft blocks follow the trunk.
    pub fn new(
        hidden: usize,
        mixers: Vec<Glm5Mixer>,
        dense_lead: usize,
        nextn_layers: usize,
        rms_eps: f32,
        hc_eps: f32,
        sinkhorn_iterations: u32,
    ) -> Result<Self, Glm5Error> {
        if hidden == 0 {
            return Err(Glm5Error::ZeroSize("hidden size"));
        }
        if hidden
            .checked_mul(HC_STREAMS)
            .and_then(|n| n.checked_mul(core::mem::size_of::<f32>()))
            .is_none_or(|b| isize::try_from(b).is_err())
        {
            return Err(Glm5Error::InvalidConfig(
                "hidden size * HC_STREAMS overflows allocation limit",
            ));
        }
        if mixers.is_empty() {
            return Err(Glm5Error::ZeroSize("trunk layer count"));
        }
        if sinkhorn_iterations == 0 {
            return Err(Glm5Error::ZeroSize("Sinkhorn iterations"));
        }
        if dense_lead > mixers.len() {
            return Err(Glm5Error::DenseLeadTooLong {
                dense_lead,
                layers: mixers.len(),
            });
        }
        Ok(Self {
            hidden,
            mixers,
            dense_lead,
            nextn_layers,
            rms_eps: check_eps(rms_eps, "RMSNorm epsilon")?,
            hc_eps: check_eps(hc_eps, "hyper-connection epsilon")?,
            sinkhorn_iterations,
        })
    }

    /// Width of one residual stream and of every mixer and FFN input.
    #[must_use]
    pub const fn hidden(&self) -> usize {
        self.hidden
    }

    /// Trunk layers (the NextN block not included).
    #[must_use]
    pub fn layers(&self) -> usize {
        self.mixers.len()
    }

    /// Leading trunk layers that use a dense SwiGLU FFN instead of MoE.
    #[must_use]
    pub const fn dense_lead(&self) -> usize {
        self.dense_lead
    }

    /// The per-layer mixer schedule of the trunk.
    #[must_use]
    pub fn mixers(&self) -> &[Glm5Mixer] {
        &self.mixers
    }

    /// The mixer of trunk layer `layer`, or `None` past the trunk.
    #[must_use]
    pub fn mixer(&self, layer: usize) -> Option<Glm5Mixer> {
        self.mixers.get(layer).copied()
    }

    /// The FFN of trunk layer `layer`, or `None` past the trunk.
    #[must_use]
    pub fn ffn(&self, layer: usize) -> Option<Glm5Ffn> {
        match layer {
            l if l >= self.mixers.len() => None,
            l if l < self.dense_lead => Some(Glm5Ffn::Dense),
            _ => Some(Glm5Ffn::Moe),
        }
    }

    /// Draft (NextN) blocks after the trunk.
    #[must_use]
    pub const fn nextn_layers(&self) -> usize {
        self.nextn_layers
    }

    /// Epsilon of every text RMSNorm, the hyper-connection input norm included.
    #[must_use]
    pub const fn rms_eps(&self) -> f32 {
        self.rms_eps
    }

    /// The hyper-connection floor added to `pre`, the Sinkhorn start and every Sinkhorn sum.
    #[must_use]
    pub const fn hc_eps(&self) -> f32 {
        self.hc_eps
    }

    /// Sinkhorn iterations: one column normalisation, then `iterations - 1` row-then-column passes.
    #[must_use]
    pub const fn sinkhorn_iterations(&self) -> u32 {
        self.sinkhorn_iterations
    }

    /// The hyper-connection projection input: the token's `HC_STREAMS * hidden` stream values,
    /// stream-major, RMS normalised as one vector (`ggml_rms_norm`, no weight). Project it with the
    /// `hc_*_fn` matrix (`HC_MIX` rows) to get the `mixes` for [`McHyperConnection::coefficients`].
    pub fn hc_normalize(&self, streams: &[f32], out: &mut [f32]) -> Result<(), Glm5Error> {
        check_len("streams", HC_STREAMS * self.hidden, streams.len())?;
        check_len("normalised streams", HC_STREAMS * self.hidden, out.len())?;
        rms_norm(streams, self.rms_eps, out)?;
        Ok(())
    }

    /// The trunk entry: the token embedding copied into every stream.
    pub fn hc_embed(&self, embedding: &[f32], out: &mut [f32]) -> Result<(), Glm5Error> {
        check_len("embedding", self.hidden, embedding.len())?;
        check_len("streams", HC_STREAMS * self.hidden, out.len())?;
        for stream in out.chunks_exact_mut(self.hidden) {
            stream.copy_from_slice(embedding);
        }
        Ok(())
    }

    /// The trunk exit (`build_hc_mean`): `((s0 + s1) + s2) + s3`, then `* 0.25`.
    pub fn hc_mean(&self, streams: &[f32], out: &mut [f32]) -> Result<(), Glm5Error> {
        check_len("streams", HC_STREAMS * self.hidden, streams.len())?;
        check_len("stream mean", self.hidden, out.len())?;
        for (i, o) in out.iter_mut().enumerate() {
            let sum = (1..HC_STREAMS).fold(streams[i], |acc, s| acc + streams[s * self.hidden + i]);
            *o = sum * (1.0 / HC_STREAMS as f32);
        }
        Ok(())
    }
}

/// One token's mixing coefficients; only [`McHyperConnection::coefficients`] makes them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HcCoefficients {
    pre: [f32; HC_STREAMS],
    post: [f32; HC_STREAMS],
    comb: [[f32; HC_STREAMS]; HC_STREAMS],
    hidden: usize,
}

/// The per-layer, per-site (before the mixer, before the FFN) hyper-connection parameters other
/// than the projection matrix, which stays in its quantized form with the caller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McHyperConnection {
    scale: [f32; 3],
    base: [f32; HC_MIX],
    eps: f32,
    sinkhorn_iterations: u32,
    hidden: usize,
}

impl McHyperConnection {
    /// `scale` is `hc_*_scale` (pre, post, comb), `base` is `hc_*_base` (`HC_MIX` values).
    pub fn new(spec: &Glm5Spec, scale: &[f32], base: &[f32]) -> Result<Self, Glm5Error> {
        check_len("hyper-connection scale", 3, scale.len())?;
        check_len("hyper-connection base", HC_MIX, base.len())?;
        if scale.iter().chain(base).any(|v| !v.is_finite()) {
            return Err(Glm5Error::NonFinite("hyper-connection scale or base"));
        }
        let mut s = [0.0; 3];
        s.copy_from_slice(scale);
        let mut b = [0.0; HC_MIX];
        b.copy_from_slice(base);
        Ok(Self {
            scale: s,
            base: b,
            eps: spec.hc_eps,
            sinkhorn_iterations: spec.sinkhorn_iterations,
            hidden: spec.hidden,
        })
    }

    #[must_use]
    pub const fn scale(&self) -> &[f32; 3] {
        &self.scale
    }

    #[must_use]
    pub const fn base(&self) -> &[f32; HC_MIX] {
        &self.base
    }

    #[must_use]
    pub const fn eps(&self) -> f32 {
        self.eps
    }

    #[must_use]
    pub const fn sinkhorn_iterations(&self) -> u32 {
        self.sinkhorn_iterations
    }

    /// `pre`, `post` and `comb` from the projection output, as the fork computes them:
    /// `pre = sigmoid(m * s0 + b) + eps` and `post = 2 sigmoid(m * s1 + b)` with the multiply and
    /// the add rounded separately (two ggml ops); `comb` by the fused `dsv4_hc_comb`: per source
    /// stream a softmax over destinations of `m * s2 + b` (fused), each value `e / Σe + eps` as
    /// `e * (1 / Σe) + eps` (fused), then one column normalisation and `iterations - 1` row-then-
    /// column passes, every sum started at `eps` and applied as a multiply by its reciprocal.
    #[must_use]
    pub fn coefficients(&self, mixes: &[f32; HC_MIX]) -> HcCoefficients {
        let affine = |i: usize, s: f32| mixes[i] * s + self.base[i];
        let mut pre = [0.0; HC_STREAMS];
        let mut post = [0.0; HC_STREAMS];
        for i in 0..HC_STREAMS {
            pre[i] = sigmoid(affine(i, self.scale[0])) + self.eps;
            post[i] = 2.0 * sigmoid(affine(HC_STREAMS + i, self.scale[1]));
        }

        let mut comb = [[0.0_f32; HC_STREAMS]; HC_STREAMS];
        for (s, row) in comb.iter_mut().enumerate() {
            let at = |d: usize| 2 * HC_STREAMS + d + HC_STREAMS * s;
            for (d, v) in row.iter_mut().enumerate() {
                *v = mixes[at(d)].mul_add(self.scale[2], self.base[at(d)]);
            }
            let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
            let mut sum = 0.0_f32;
            for v in row.iter_mut() {
                *v = (*v - max).exp();
                sum += *v;
            }
            let inv = 1.0 / sum;
            for v in row.iter_mut() {
                *v = v.mul_add(inv, self.eps);
            }
        }
        self.normalize_columns(&mut comb);
        for _ in 1..self.sinkhorn_iterations {
            self.normalize_rows(&mut comb);
            self.normalize_columns(&mut comb);
        }
        HcCoefficients {
            pre,
            post,
            comb,
            hidden: self.hidden,
        }
    }

    /// Each destination's weights over the sources sum to one (up to the floor).
    fn normalize_columns(&self, comb: &mut [[f32; HC_STREAMS]; HC_STREAMS]) {
        for d in 0..HC_STREAMS {
            let inv = 1.0 / comb.iter().fold(self.eps, |sum, row| sum + row[d]);
            for row in comb.iter_mut() {
                row[d] *= inv;
            }
        }
    }

    /// Each source's weights over the destinations sum to one (up to the floor).
    fn normalize_rows(&self, comb: &mut [[f32; HC_STREAMS]; HC_STREAMS]) {
        for row in comb.iter_mut() {
            let inv = 1.0 / row.iter().fold(self.eps, |sum, &v| sum + v);
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    }
}

impl HcCoefficients {
    /// Weight of each stream in the collapse.
    #[must_use]
    pub const fn pre(&self) -> &[f32; HC_STREAMS] {
        &self.pre
    }

    /// Weight of the mixer or FFN output in each rebuilt stream.
    #[must_use]
    pub const fn post(&self) -> &[f32; HC_STREAMS] {
        &self.post
    }

    /// `comb()[s][d]`: weight of residual stream `s` in rebuilt stream `d` (doubly stochastic up
    /// to the floors).
    #[must_use]
    pub const fn comb(&self) -> &[[f32; HC_STREAMS]; HC_STREAMS] {
        &self.comb
    }

    /// The collapse before a mixer or FFN (`dsv4_hc_pre`): `out[i] = Σ_s pre[s] * streams[s][i]`,
    /// each term fused into the running sum, streams in order.
    pub fn collapse(&self, streams: &[f32], out: &mut [f32]) -> Result<(), Glm5Error> {
        let hidden = self.hidden;
        check_len("streams", HC_STREAMS * hidden, streams.len())?;
        check_len("collapsed stream", hidden, out.len())?;
        for (i, o) in out.iter_mut().enumerate() {
            *o = (0..HC_STREAMS).fold(0.0_f32, |sum, s| {
                streams[s * hidden + i].mul_add(self.pre[s], sum)
            });
        }
        Ok(())
    }

    /// The rebuild after a mixer or FFN (`dsv4_hc_post`): stream `d` element `i` is
    /// `y[i] * post[d]`, then `+ residual[s][i] * comb[s][d]` fused, sources in order.
    pub fn combine(&self, y: &[f32], residual: &[f32], out: &mut [f32]) -> Result<(), Glm5Error> {
        let hidden = self.hidden;
        check_len("mixer or FFN output", hidden, y.len())?;
        check_len("residual streams", HC_STREAMS * hidden, residual.len())?;
        check_len("rebuilt streams", HC_STREAMS * hidden, out.len())?;
        for (d, stream) in out.chunks_exact_mut(hidden).enumerate() {
            for (i, o) in stream.iter_mut().enumerate() {
                *o = (0..HC_STREAMS).fold(y[i] * self.post[d], |sum, s| {
                    residual[s * hidden + i].mul_add(self.comb[s][d], sum)
                });
            }
        }
        Ok(())
    }
}

/// Validated FFN and MoE geometry of a GLM-5.3-Flash checkpoint (`SPEC.md` §3.5, §3.6, §8).
#[derive(Debug, Clone, PartialEq)]
pub struct Glm5FfnSpec {
    dense_ffn: usize,
    num_experts: usize,
    experts_per_tok: usize,
    expert_ffn: usize,
    shared_ffn: usize,
    routed_scale: f32,
    swiglu_clamp_exp: Vec<f32>,
    swiglu_clamp_shexp: Vec<f32>,
}

impl Glm5FfnSpec {
    /// Validates dense and MoE widths, router top-k and scale, and per-block SwiGLU clamp limits
    /// across all `total_blocks` (`trunk_layers + nextn_layers`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dense_ffn: usize,
        num_experts: usize,
        experts_per_tok: usize,
        expert_ffn: usize,
        shared_ffn: usize,
        routed_scale: f32,
        swiglu_clamp_exp: Vec<f32>,
        swiglu_clamp_shexp: Vec<f32>,
    ) -> Result<Self, Glm5Error> {
        if dense_ffn == 0 {
            return Err(Glm5Error::ZeroSize("dense FFN intermediate size"));
        }
        if num_experts == 0 {
            return Err(Glm5Error::ZeroSize("routed expert count"));
        }
        if experts_per_tok == 0 || experts_per_tok > num_experts {
            return Err(Glm5Error::InvalidConfig(
                "experts_per_tok must lie in 1..=num_experts",
            ));
        }
        if expert_ffn == 0 {
            return Err(Glm5Error::ZeroSize("routed expert intermediate size"));
        }
        if shared_ffn == 0 {
            return Err(Glm5Error::ZeroSize("shared expert intermediate size"));
        }
        let f32_fits = [dense_ffn, expert_ffn, shared_ffn, num_experts]
            .iter()
            .all(|&n| {
                n.checked_mul(core::mem::size_of::<f32>())
                    .is_some_and(|b| isize::try_from(b).is_ok())
            });
        let idx_fits = num_experts
            .checked_mul(core::mem::size_of::<usize>())
            .is_some_and(|b| isize::try_from(b).is_ok());
        if !f32_fits || !idx_fits {
            return Err(Glm5Error::InvalidConfig(
                "FFN width or expert count overflows allocation limit",
            ));
        }
        if !(routed_scale.is_finite() && routed_scale > 0.0) {
            return Err(Glm5Error::InvalidConfig(
                "routed scaling factor must be finite and positive",
            ));
        }
        if swiglu_clamp_exp.is_empty() {
            return Err(Glm5Error::ZeroSize("SwiGLU clamp table"));
        }
        check_len(
            "swiglu_clamp_shexp",
            swiglu_clamp_exp.len(),
            swiglu_clamp_shexp.len(),
        )?;
        if swiglu_clamp_exp
            .iter()
            .chain(&swiglu_clamp_shexp)
            .any(|&v| !(v.is_finite() && v > SWIGLU_MIN_LIMIT))
        {
            return Err(Glm5Error::InvalidConfig(
                "SwiGLU clamp limits must be finite and above 1e-6",
            ));
        }
        Ok(Self {
            dense_ffn,
            num_experts,
            experts_per_tok,
            expert_ffn,
            shared_ffn,
            routed_scale,
            swiglu_clamp_exp,
            swiglu_clamp_shexp,
        })
    }

    #[must_use]
    pub const fn dense_ffn(&self) -> usize {
        self.dense_ffn
    }

    #[must_use]
    pub const fn num_experts(&self) -> usize {
        self.num_experts
    }

    #[must_use]
    pub const fn experts_per_tok(&self) -> usize {
        self.experts_per_tok
    }

    #[must_use]
    pub const fn expert_ffn(&self) -> usize {
        self.expert_ffn
    }

    #[must_use]
    pub const fn shared_ffn(&self) -> usize {
        self.shared_ffn
    }

    #[must_use]
    pub const fn routed_scale(&self) -> f32 {
        self.routed_scale
    }

    #[must_use]
    pub fn swiglu_clamp_exp(&self) -> &[f32] {
        &self.swiglu_clamp_exp
    }

    #[must_use]
    pub fn swiglu_clamp_shexp(&self) -> &[f32] {
        &self.swiglu_clamp_shexp
    }
}

/// Complete validated GLM-5.3-Flash (`glm5-next`) model configuration (`SPEC.md` §§1–10).
///
/// Owns every shape and schedule invariant shared by the loader, runtime runner, and reference
/// math specs (`Glm5Spec`, `KdaSpec`, `MlaSpec`, `IndexerSpec`, `Glm5FfnSpec`), pins latent and
/// indexer cache storage to `KvPrecision::F16`, carries no BOS token, and records the full set of
/// end-of-sequence stop token IDs (`[154820, 154827, 154829]` in the production checkpoint).
#[derive(Debug, Clone, PartialEq)]
pub struct Glm5Config {
    spec: Glm5Spec,
    vocab_size: usize,
    context_length: usize,
    tie_word_embeddings: bool,
    eos_token_ids: Vec<u32>,
    kda: KdaSpec,
    mla: MlaSpec,
    indexer: IndexerSpec,
    ffn: Glm5FfnSpec,
}

impl Glm5Config {
    /// Validates cross-component invariants and builds a `Glm5Config`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        spec: Glm5Spec,
        vocab_size: usize,
        context_length: usize,
        tie_word_embeddings: bool,
        eos_token_ids: Vec<u32>,
        kda: KdaSpec,
        mla: MlaSpec,
        indexer: IndexerSpec,
        ffn: Glm5FfnSpec,
    ) -> Result<Self, Glm5Error> {
        if vocab_size == 0 {
            return Err(Glm5Error::ZeroSize("vocabulary size"));
        }
        if context_length == 0 {
            return Err(Glm5Error::ZeroSize("context length"));
        }
        if !spec.hidden().is_multiple_of(F32_DOT_STEP) {
            return Err(Glm5Error::InvalidConfig(
                "hidden size must be a multiple of the f32 dot step",
            ));
        }
        if spec.nextn_layers() > 1 {
            return Err(Glm5Error::InvalidConfig(
                "at most one NextN draft block is supported",
            ));
        }
        if kda.heads() != mla.heads() {
            return Err(Glm5Error::InvalidConfig(
                "KDA and MLA head counts must match",
            ));
        }
        if spec.rms_eps().to_bits() != kda.rms_eps().to_bits()
            || spec.rms_eps().to_bits() != mla.rms_eps().to_bits()
        {
            return Err(Glm5Error::InvalidConfig(
                "trunk, KDA, and MLA RMSNorm epsilons must match",
            ));
        }
        if indexer.pool() < 2 {
            return Err(Glm5Error::InvalidConfig(
                "indexer k-pool size must be at least 2",
            ));
        }
        let total_blocks = spec
            .layers()
            .checked_add(spec.nextn_layers())
            .ok_or(Glm5Error::InvalidConfig("block count overflows"))?;
        check_len(
            "swiglu_clamp_exp",
            total_blocks,
            ffn.swiglu_clamp_exp().len(),
        )?;

        if eos_token_ids.is_empty() {
            return Err(Glm5Error::ZeroSize("EOS token ID list"));
        }
        let mut unique_eos = Vec::with_capacity(eos_token_ids.len());
        for id in eos_token_ids {
            if (id as usize) >= vocab_size {
                return Err(Glm5Error::InvalidTokenId {
                    token_id: id,
                    vocab_size,
                });
            }
            if !unique_eos.contains(&id) {
                unique_eos.push(id);
            }
        }

        Ok(Self {
            spec,
            vocab_size,
            context_length,
            tie_word_embeddings,
            eos_token_ids: unique_eos,
            kda,
            mla,
            indexer,
            ffn,
        })
    }

    /// Canonical production `GLM-5.3-Flash` (`glm5_next`, 320B-A18B) configuration (`SPEC.md` §§1–9).
    pub fn glm5_3_flash() -> Result<Self, Glm5Error> {
        let mixers = (0..45)
            .map(|i| {
                if i % 4 == 3 {
                    Glm5Mixer::Dsa
                } else {
                    Glm5Mixer::Kda
                }
            })
            .collect();
        let spec = Glm5Spec::new(4096, mixers, 3, 1, 1e-5, 1e-6, 20)?;
        let kda = KdaSpec::new(64, 128, GateForm::LowerBoundSigmoid { bound: -5.0 }, 1e-5)?;
        let mla = MlaSpec::new(64, 1536, 512, 256, 256, 1e-5)?;
        let indexer = IndexerSpec::new(32, 128, 4, 2048, 1e-6)?;
        let ffn = Glm5FfnSpec::new(
            12_288,
            288,
            8,
            2048,
            2048,
            2.5,
            vec![10.0; 46],
            vec![10.0; 46],
        )?;
        Self::new(
            spec,
            154_880,
            1_048_576,
            false,
            vec![154_820, 154_827, 154_829],
            kda,
            mla,
            indexer,
            ffn,
        )
    }

    #[must_use]
    pub const fn spec(&self) -> &Glm5Spec {
        &self.spec
    }

    #[must_use]
    pub const fn hidden(&self) -> usize {
        self.spec.hidden()
    }

    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[must_use]
    pub const fn context_length(&self) -> usize {
        self.context_length
    }

    #[must_use]
    pub const fn tie_word_embeddings(&self) -> bool {
        self.tie_word_embeddings
    }

    /// GLM-5.3-Flash has no BOS token (`SPEC.md` §9); prompts begin explicitly with `[gMASK]<sop>`.
    #[must_use]
    pub const fn bos_token_id(&self) -> Option<u32> {
        None
    }

    /// Primary EOS token ID (`<|endoftext|>`).
    #[must_use]
    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_ids[0]
    }

    /// All end-of-sequence stop token IDs (`<|endoftext|>`, `<|user|>`, `<|observation|>`).
    #[must_use]
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Returns whether `token_id` is one of the model's end-of-sequence stop tokens.
    #[must_use]
    pub fn is_eos_token(&self, token_id: u32) -> bool {
        self.eos_token_ids.contains(&token_id)
    }

    /// Both the MLA latent cache and the k-pool indexer cache store `F16` rows (`SPEC.md` §7.4).
    #[must_use]
    pub const fn cache_precision(&self) -> KvPrecision {
        KvPrecision::F16
    }

    /// Total GGUF blocks (`trunk_layers + nextn_layers`).
    #[must_use]
    pub fn total_blocks(&self) -> usize {
        self.spec.layers() + self.spec.nextn_layers()
    }

    /// Count of KDA linear-attention trunk layers.
    #[must_use]
    pub fn kda_layer_count(&self) -> usize {
        self.spec
            .mixers()
            .iter()
            .filter(|&&m| m == Glm5Mixer::Kda)
            .count()
    }

    /// Count of DSA latent-attention trunk layers (excluding any NextN draft block).
    #[must_use]
    pub fn dsa_layer_count(&self) -> usize {
        self.spec
            .mixers()
            .iter()
            .filter(|&&m| m == Glm5Mixer::Dsa)
            .count()
    }

    #[must_use]
    pub const fn kda(&self) -> KdaSpec {
        self.kda
    }

    #[must_use]
    pub const fn mla(&self) -> MlaSpec {
        self.mla
    }

    #[must_use]
    pub const fn indexer(&self) -> IndexerSpec {
        self.indexer
    }

    #[must_use]
    pub const fn ffn(&self) -> &Glm5FfnSpec {
        &self.ffn
    }

    #[must_use]
    pub const fn dense_ffn(&self) -> usize {
        self.ffn.dense_ffn()
    }

    #[must_use]
    pub const fn num_experts(&self) -> usize {
        self.ffn.num_experts()
    }

    #[must_use]
    pub const fn experts_per_tok(&self) -> usize {
        self.ffn.experts_per_tok()
    }

    #[must_use]
    pub const fn expert_ffn(&self) -> usize {
        self.ffn.expert_ffn()
    }

    #[must_use]
    pub const fn shared_ffn(&self) -> usize {
        self.ffn.shared_ffn()
    }

    #[must_use]
    pub const fn routed_scale(&self) -> f32 {
        self.ffn.routed_scale()
    }

    /// Routed-expert SwiGLU clamp limit for block `block` (`0..total_blocks()`).
    #[must_use]
    pub fn swiglu_clamp_exp(&self, block: usize) -> Option<f32> {
        self.ffn.swiglu_clamp_exp().get(block).copied()
    }

    /// Dense / shared-expert SwiGLU clamp limit for block `block` (`0..total_blocks()`).
    #[must_use]
    pub fn swiglu_clamp_shexp(&self, block: usize) -> Option<f32> {
        self.ffn.swiglu_clamp_shexp().get(block).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> Result<Glm5Spec, Glm5Error> {
        Glm5Spec::new(8, vec![Glm5Mixer::Kda; 4], 3, 1, 1e-5, 1e-6, 20)
    }

    #[test]
    fn spec_rejects_impossible_schedules() {
        let kda = || vec![Glm5Mixer::Kda; 4];
        assert_eq!(
            Glm5Spec::new(0, kda(), 0, 0, 1e-5, 1e-6, 20),
            Err(Glm5Error::ZeroSize("hidden size"))
        );
        assert!(Glm5Spec::new(8, vec![], 0, 0, 1e-5, 1e-6, 20).is_err());
        assert!(Glm5Spec::new(8, kda(), 5, 0, 1e-5, 1e-6, 20).is_err());
        assert!(Glm5Spec::new(8, kda(), 0, 0, f32::NAN, 1e-6, 20).is_err());
        assert!(Glm5Spec::new(8, kda(), 0, 0, 1e-5, 0.0, 20).is_err());
        assert!(Glm5Spec::new(8, kda(), 0, 0, 1e-5, 1e-6, 0).is_err());
        let s = Glm5Spec::new(8, kda(), 3, 0, 1e-5, 1e-6, 20);
        let ffns = s.map(|s| (0..5).map(|l| s.ffn(l)).collect::<Vec<_>>());
        let (d, m) = (Some(Glm5Ffn::Dense), Some(Glm5Ffn::Moe));
        assert_eq!(ffns, Ok(vec![d, d, d, m, None]));
    }

    #[test]
    fn sinkhorn_output_is_doubly_stochastic_up_to_the_floor() -> Result<(), Glm5Error> {
        let spec = spec()?;
        let base: Vec<f32> = (0..HC_MIX).map(|i| (i as f32 * 0.37).sin()).collect();
        let hc = McHyperConnection::new(&spec, &[0.5, 0.7, 1.3], &base)?;
        let mut mixes = [0.0_f32; HC_MIX];
        for (i, m) in mixes.iter_mut().enumerate() {
            *m = (i as f32 * 1.7).cos() * 3.0;
        }
        let c = hc.coefficients(&mixes);
        for d in 0..HC_STREAMS {
            let col: f32 = c.comb().iter().map(|row| row[d]).sum();
            assert!((col - 1.0).abs() < 1e-5, "column {d} sums to {col}");
        }
        for (s, row) in c.comb().iter().enumerate() {
            let sum: f32 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "row {s} sums to {sum}");
        }
        assert!(c.pre().iter().all(|&p| p > 0.0 && p <= 1.0 + 1e-6));
        assert!(c.post().iter().all(|&p| p > 0.0 && p < 2.0));
        Ok(())
    }

    #[test]
    fn stream_helpers_check_their_lengths() -> Result<(), Glm5Error> {
        let spec = spec()?;
        let hc = McHyperConnection::new(&spec, &[1.0; 3], &[0.0; HC_MIX])?;
        let c = hc.coefficients(&[0.0; HC_MIX]);
        let mut out = [0.0_f32; 3];
        let mut streams = [0.0_f32; 12];
        assert!(c.collapse(&[0.0; 32], &mut out).is_err());
        assert!(c.combine(&[0.0; 8], &[0.0; 32], &mut streams).is_err());
        assert!(spec.hc_mean(&[0.0; 32], &mut out).is_err());
        assert!(spec.hc_embed(&[0.0; 3], &mut streams).is_err());
        assert!(spec.hc_normalize(&[0.0; 31], &mut [0.0; 31]).is_err());
        assert_eq!(
            McHyperConnection::new(&spec, &[1.0, f32::NAN, 1.0], &[0.0; HC_MIX]),
            Err(Glm5Error::NonFinite("hyper-connection scale or base"))
        );
        Ok(())
    }

    #[test]
    fn canonical_glm5_3_flash_config_matches_spec() -> Result<(), Glm5Error> {
        let cfg = Glm5Config::glm5_3_flash()?;
        assert_eq!(cfg.hidden(), 4096);
        assert_eq!(cfg.vocab_size(), 154_880);
        assert_eq!(cfg.context_length(), 1_048_576);
        assert!(!cfg.tie_word_embeddings());
        assert_eq!(cfg.bos_token_id(), None);
        assert_eq!(cfg.eos_token_id(), 154_820);
        assert_eq!(cfg.eos_token_ids(), &[154_820, 154_827, 154_829]);
        assert!(cfg.is_eos_token(154_827));
        assert!(!cfg.is_eos_token(154_822));
        assert_eq!(cfg.cache_precision(), KvPrecision::F16);
        assert_eq!(cfg.spec().layers(), 45);
        assert_eq!(cfg.spec().nextn_layers(), 1);
        assert_eq!(cfg.total_blocks(), 46);
        assert_eq!(cfg.kda_layer_count(), 34);
        assert_eq!(cfg.dsa_layer_count(), 11);
        assert_eq!(cfg.spec().dense_lead(), 3);
        assert_eq!(cfg.dense_ffn(), 12_288);
        assert_eq!(cfg.num_experts(), 288);
        assert_eq!(cfg.experts_per_tok(), 8);
        assert_eq!(cfg.expert_ffn(), 2048);
        assert_eq!(cfg.shared_ffn(), 2048);
        assert_eq!(cfg.routed_scale(), 2.5);
        assert_eq!(cfg.swiglu_clamp_exp(45), Some(10.0));
        assert_eq!(cfg.swiglu_clamp_shexp(0), Some(10.0));
        assert_eq!(cfg.swiglu_clamp_exp(46), None);

        assert!(
            Glm5Spec::new(usize::MAX, vec![Glm5Mixer::Kda], 0, 0, 1e-5, 1e-6, 20).is_err(),
            "hidden * HC_STREAMS overflow must be rejected"
        );
        let mismatched_kda = KdaSpec::new(
            cfg.kda().heads(),
            cfg.kda().head_dim(),
            cfg.kda().gate_form(),
            1e-6,
        )?;
        assert!(
            Glm5Config::new(
                cfg.spec().clone(),
                cfg.vocab_size(),
                cfg.context_length(),
                cfg.tie_word_embeddings(),
                cfg.eos_token_ids().to_vec(),
                mismatched_kda,
                cfg.mla(),
                cfg.indexer(),
                cfg.ffn().clone(),
            )
            .is_err(),
            "mismatched KDA rms_eps must be rejected"
        );
        Ok(())
    }
}
