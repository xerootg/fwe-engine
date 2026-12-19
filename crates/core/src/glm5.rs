//! GLM-5.3-Flash domain model: the layer schedule (`Glm5Spec`) and the manifold-constrained
//! hyper-connection residual stream (`McHyperConnection`), in the llama.cpp fork's CPU rounding.
//!
//! The residual is four streams of `hidden` values. Before each mixer and each FFN the streams are
//! collapsed to one vector with per-stream weights `pre`; after it they are rebuilt as
//! `post[d] * y + Σ_s comb[s][d] * residual[s]`. The coefficients come from one projection of the
//! RMS-normalised, flattened streams (`docs/spec/glm-5.3-flash/SPEC.md` §5). The fork keeps all of
//! it in `f32` (the model code rounds `post`, `comb` and the collapse to bf16); fwe follows the fork.

use crate::ggml_ops::{OpError, rms_norm, sigmoid};

/// Residual streams per token. The fork supports no other count.
pub const HC_STREAMS: usize = 4;

/// Projection rows per hyper-connection: 4 `pre`, 4 `post`, 16 `comb`.
pub const HC_MIX: usize = (2 + HC_STREAMS) * HC_STREAMS;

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

/// Why a `Glm5Spec` or a hyper-connection could not be built.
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
}
