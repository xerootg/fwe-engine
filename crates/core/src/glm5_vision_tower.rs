//! GLM-5.3-Flash vision tower (`glm5v` multimodal projector) in the llama.cpp fork's CPU
//! rounding (`docs/spec/glm-5.3-flash/SPEC.md` §11).
//!
//! One preprocessed image ([`crate::glm5_vision::PreprocessedGlm5Image`]) becomes
//! `n_output_tokens` rows of `projection_dim` values, the embeddings that replace the image's
//! `<|image|>` placeholders in the text model:
//!
//! 1. Patch embedding: two `Conv2d` kernels (the two temporal halves of the checkpoint's
//!    `Conv3d`, both applied to the one still frame) summed, then the bias. Patches are laid out
//!    merge-block-major `(by, bx, dy, dx)` so the `merge * merge` patches of one output token are
//!    consecutive.
//! 2. `block_count` pre-norm ViT blocks: `rms_norm * ln1`, fused `qkv` with bias, per-head
//!    `rms_norm` of the queries and keys, the 2D vision RoPE ([`vision_rope_2d_in_place`]),
//!    non-causal attention over the whole image, `attn_out` with bias and the residual; then
//!    `rms_norm * ln2`, the clamped SwiGLU MLP with biases and the residual.
//! 3. The final `rms_norm * post_ln`.
//! 4. The spatial patch merger: each output token's `merge * merge` patches as one `Conv2d`
//!    input, channel-major `[channel][dy][dx]`, plus its bias.
//! 5. The projector: `fc` (no bias), a standard layer norm with weight and bias, `gelu_erf`, and
//!    a clamped SwiGLU MLP without biases.
//!
//! Every op follows what the fork's CPU build (aarch64 NEON) computes:
//!
//! * A `Bf16` matrix product quantizes the activation column to `Bf16` and takes the scalar
//!   `f64` dot ([`crate::ggml_ops::vec_dot_bf16`]); an `F32` one takes
//!   [`crate::ggml_ops::vec_dot_f32_any_len`].
//! * `ggml_conv_2d` with an `F32` kernel lowers to an `F16` `im2col` (the input rounded to `F16`)
//!   times the `F32` kernel ([`crate::ggml_ops::vec_dot_f16_f32_any_len`]); with a `Bf16` kernel
//!   the `im2col` stays `F32` and the kernel is widened ([`crate::ggml_ops::vec_dot_f32_any_len`]).
//! * Attention is `flash_attn_ext` with `F16` keys and values by default
//!   ([`VisionAttnPrecision::F16Kv`], what the fork's projector runs), one query at a time with an
//!   online softmax below [`crate::glm5_mla::FA_TILE`] patches and the tiled path from there on.
//!   Neither allocates anything quadratic in the patch count.
//! * Norm weights and biases are separate ops, each rounding on its own.
//! * `gelu_erf` takes a correctly rounded `erff` ([`crate::ggml_ops::erff_f32`], at most 0.5 ulp,
//!   the bits of CORE-MATH's `erff` as glibc 2.41 and later ship it). The fork calls the C
//!   library's `erff`, so bit parity holds against a reference build linked to such a libm; a
//!   build against an older `erff` (glibc 2.39, for one) differs by a few ulps on about 2 % of
//!   order-1 `gelu_erf` inputs, and those differences carry through the projector MLP.
//!
//! The matrix products and the attention go through [`VisionMatrixOps`], so a backend can spread
//! them over threads; every implementation must give the bits [`SequentialVisionOps`] gives.

use core::fmt;

use crate::backend::BackendError;
use crate::ggml_ops::{
    OpError, gelu_erf_in_place, norm, quantize_row_bf16, rms_norm, soft_max_f32, swiglu_clamp,
    vec_dot_bf16, vec_dot_f16_f32_any_len, vec_dot_f32_any_len,
};
use crate::glm5_mla::FA_TILE;
use crate::glm5_vision::{
    Glm5VisionConfig, Glm5VisionError, PreprocessedGlm5Image, RgbImage, preprocess_glm5_image,
};
use crate::quant::{bf16_to_f32, f16_to_f32, f32_to_f16};

/// Epsilon of the projector's layer norm: the fork hard-codes `1e-5` (`glm4v.cpp`), whatever the
/// tower's own epsilon.
pub const PROJECTOR_NORM_EPS: f32 = 1e-5;

/// Why the vision tower could not run.
#[derive(Debug, Clone, PartialEq)]
pub enum Glm5VisionTowerError {
    /// An element-wise or reduction op refused its inputs.
    Op(OpError),
    /// The configuration or the preprocessed image is invalid.
    Vision(Glm5VisionError),
    /// A weight does not have the shape the configuration requires.
    WeightShape {
        what: &'static str,
        expected: (usize, usize),
        actual: (usize, usize),
    },
    /// A slice does not hold the number of values its shape requires.
    Length {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
    /// A size that must be positive is zero.
    ZeroSize(&'static str),
    /// A size computation overflowed `usize`.
    Overflow(&'static str),
    /// The backend failed to run a parallel section.
    Backend(Box<BackendError>),
}

impl fmt::Display for Glm5VisionTowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Op(e) => write!(f, "{e}"),
            Self::Vision(e) => write!(f, "{e}"),
            Self::WeightShape {
                what,
                expected,
                actual,
            } => write!(
                f,
                "{what}: expected {} x {}, got {} x {}",
                expected.0, expected.1, actual.0, actual.1
            ),
            Self::Length {
                what,
                expected,
                actual,
            } => write!(f, "{what}: expected {expected} values, got {actual}"),
            Self::ZeroSize(what) => write!(f, "{what} must be positive"),
            Self::Overflow(what) => write!(f, "{what} overflows"),
            Self::Backend(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Glm5VisionTowerError {}

impl From<OpError> for Glm5VisionTowerError {
    fn from(value: OpError) -> Self {
        Self::Op(value)
    }
}

impl From<Glm5VisionError> for Glm5VisionTowerError {
    fn from(value: Glm5VisionError) -> Self {
        Self::Vision(value)
    }
}

impl From<BackendError> for Glm5VisionTowerError {
    fn from(value: BackendError) -> Self {
        Self::Backend(Box::new(value))
    }
}

fn check_len(
    what: &'static str,
    expected: usize,
    actual: usize,
) -> Result<(), Glm5VisionTowerError> {
    if expected == actual {
        Ok(())
    } else {
        Err(Glm5VisionTowerError::Length {
            what,
            expected,
            actual,
        })
    }
}

fn mul(what: &'static str, a: usize, b: usize) -> Result<usize, Glm5VisionTowerError> {
    a.checked_mul(b).ok_or(Glm5VisionTowerError::Overflow(what))
}

/// The storage of one projector tensor: `F32` values or `Bf16` bit patterns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VisionTensorSlice<'a> {
    F32(&'a [f32]),
    Bf16(&'a [u16]),
}

impl VisionTensorSlice<'_> {
    /// Number of stored values.
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::Bf16(s) => s.len(),
        }
    }

    /// `true` when no value is stored.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Value `i` widened to `f32`, or `None` past the end.
    #[must_use]
    pub fn get(&self, i: usize) -> Option<f32> {
        match self {
            Self::F32(s) => s.get(i).copied(),
            Self::Bf16(s) => s.get(i).map(|&b| bf16_to_f32(b)),
        }
    }
}

/// A validated row-major weight matrix: `rows` output features of `cols` input values each (the
/// GGML tensor `[cols, rows]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisionMatrix<'a> {
    rows: usize,
    cols: usize,
    slice: VisionTensorSlice<'a>,
}

impl<'a> VisionMatrix<'a> {
    /// Checks that both sizes are positive and `slice` holds exactly `rows * cols` values.
    pub fn new(
        rows: usize,
        cols: usize,
        slice: VisionTensorSlice<'a>,
    ) -> Result<Self, Glm5VisionTowerError> {
        if rows == 0 {
            return Err(Glm5VisionTowerError::ZeroSize("matrix rows"));
        }
        if cols == 0 {
            return Err(Glm5VisionTowerError::ZeroSize("matrix columns"));
        }
        check_len(
            "matrix values",
            mul("matrix size", rows, cols)?,
            slice.len(),
        )?;
        Ok(Self { rows, cols, slice })
    }

    /// Output features.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Input values per output feature.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// The stored values.
    #[must_use]
    pub const fn slice(&self) -> VisionTensorSlice<'a> {
        self.slice
    }

    fn require(
        self,
        what: &'static str,
        rows: usize,
        cols: usize,
    ) -> Result<Self, Glm5VisionTowerError> {
        if self.rows == rows && self.cols == cols {
            Ok(self)
        } else {
            Err(Glm5VisionTowerError::WeightShape {
                what,
                expected: (rows, cols),
                actual: (self.rows, self.cols),
            })
        }
    }
}

/// A validated weight or bias vector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisionVector<'a> {
    len: usize,
    slice: VisionTensorSlice<'a>,
}

impl<'a> VisionVector<'a> {
    /// Checks that `slice` is not empty.
    pub fn new(slice: VisionTensorSlice<'a>) -> Result<Self, Glm5VisionTowerError> {
        if slice.is_empty() {
            return Err(Glm5VisionTowerError::ZeroSize("vector length"));
        }
        Ok(Self {
            len: slice.len(),
            slice,
        })
    }

    /// Number of values.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Always `false`: construction refuses empty vectors.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The stored values.
    #[must_use]
    pub const fn slice(&self) -> VisionTensorSlice<'a> {
        self.slice
    }

    /// Value `i` widened to `f32`, or `None` past the end.
    #[must_use]
    pub fn get(&self, i: usize) -> Option<f32> {
        self.slice.get(i)
    }

    fn require(self, what: &'static str, len: usize) -> Result<Self, Glm5VisionTowerError> {
        check_len(what, len, self.len)?;
        Ok(self)
    }

    /// `x[i] *= self[i]` (`ggml_mul` by a norm weight), one rounding per element.
    fn scale(&self, x: &mut [f32]) {
        match self.slice {
            VisionTensorSlice::F32(w) => {
                for (v, &w) in x.iter_mut().zip(w) {
                    *v *= w;
                }
            }
            VisionTensorSlice::Bf16(w) => {
                for (v, &w) in x.iter_mut().zip(w) {
                    *v *= bf16_to_f32(w);
                }
            }
        }
    }

    /// `x[i] += self[i]` (`ggml_add` of a bias), one rounding per element.
    fn add_to(&self, x: &mut [f32]) {
        match self.slice {
            VisionTensorSlice::F32(b) => {
                for (v, &b) in x.iter_mut().zip(b) {
                    *v += b;
                }
            }
            VisionTensorSlice::Bf16(b) => {
                for (v, &b) in x.iter_mut().zip(b) {
                    *v += bf16_to_f32(b);
                }
            }
        }
    }
}

/// Key and value precision of the tower's attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VisionAttnPrecision {
    /// Keys and values rounded to `F16` (`ggml_cast`) and run through `flash_attn_ext` with an
    /// `F32` accumulator: what the fork's projector runs (its flash-attention setting resolves
    /// to enabled on the CPU backend).
    #[default]
    F16Kv,
    /// Keys and values kept `F32`, through the same online softmax.
    F32,
}

/// Matrix products, convolutions and attention of the vision tower. Implementations may spread
/// the work over threads but must return the bits [`SequentialVisionOps`] returns.
pub trait VisionMatrixOps {
    /// `out[c][r] = dot(weight[r], input[c]) (+ bias[r])` for `n_cols` input columns of
    /// `weight.cols()` values each (`input` is `[n_cols][weight.cols()]`, `out` is
    /// `[n_cols][weight.rows()]`). A `Bf16` weight quantizes `input` into `bf16_in_scratch`
    /// (at least `input.len()` long) once; an `F32` weight leaves the scratch untouched.
    fn project_columns(
        &mut self,
        weight: VisionMatrix<'_>,
        input: &[f32],
        n_cols: usize,
        bias: Option<VisionVector<'_>>,
        bf16_in_scratch: &mut [u16],
        out: &mut [f32],
    ) -> Result<(), Glm5VisionTowerError>;

    /// `ggml_conv_2d` lowered to its `im2col` (`[n_cols][kernel.cols()]`) times `kernel`: with an
    /// `F32` kernel the `im2col` is rounded to `F16` into `f16_scratch` (at least `im2col.len()`
    /// long) and each output is [`vec_dot_f16_f32_any_len`]; with a `Bf16` kernel the `im2col`
    /// stays `F32` and each output is [`vec_dot_f32_any_len`] against the widened kernel row.
    /// `out` is `[n_cols][kernel.rows()]`.
    fn convolve_columns(
        &mut self,
        kernel: VisionMatrix<'_>,
        im2col: &[f32],
        n_cols: usize,
        f16_scratch: &mut [u16],
        out: &mut [f32],
    ) -> Result<(), Glm5VisionTowerError>;

    /// Non-causal attention of every patch over every patch, head by head: `q`, `k`, `v` and
    /// `out` are `[n_patches][n_heads * d_head]`, scores are scaled by `scale`.
    #[allow(clippy::too_many_arguments)]
    fn attend_full(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n_patches: usize,
        n_heads: usize,
        d_head: usize,
        scale: f32,
        precision: VisionAttnPrecision,
        out: &mut [f32],
    ) -> Result<(), Glm5VisionTowerError>;
}

/// Checks the shapes of one [`VisionMatrixOps::project_columns`] call.
pub fn check_projection(
    weight: VisionMatrix<'_>,
    input: &[f32],
    n_cols: usize,
    bias: Option<VisionVector<'_>>,
    bf16_in_scratch: &[u16],
    out: &[f32],
) -> Result<(), Glm5VisionTowerError> {
    if n_cols == 0 {
        return Err(Glm5VisionTowerError::ZeroSize("projection columns"));
    }
    let in_len = mul("projection input", n_cols, weight.cols)?;
    check_len("projection input", in_len, input.len())?;
    check_len(
        "projection output",
        mul("projection output", n_cols, weight.rows)?,
        out.len(),
    )?;
    if let Some(b) = bias {
        check_len("projection bias", weight.rows, b.len)?;
    }
    if matches!(weight.slice, VisionTensorSlice::Bf16(_)) && bf16_in_scratch.len() < in_len {
        return Err(Glm5VisionTowerError::Length {
            what: "bf16 activation scratch",
            expected: in_len,
            actual: bf16_in_scratch.len(),
        });
    }
    Ok(())
}

/// Quantizes a projection's input into the `Bf16` scratch when the weight is `Bf16` (the
/// scratch is left alone for an `F32` weight). Call after [`check_projection`].
pub fn prepare_projection_input(
    weight: VisionMatrix<'_>,
    input: &[f32],
    bf16_in_scratch: &mut [u16],
) -> Result<(), Glm5VisionTowerError> {
    if matches!(weight.slice, VisionTensorSlice::Bf16(_)) {
        let scratch =
            bf16_in_scratch
                .get_mut(..input.len())
                .ok_or(Glm5VisionTowerError::Length {
                    what: "bf16 activation scratch",
                    expected: input.len(),
                    actual: 0,
                })?;
        quantize_row_bf16(input, scratch)?;
    }
    Ok(())
}

/// One output of a projection: weight row `row` against input column `col` (its `F32` values and,
/// for a `Bf16` weight, its quantized values from [`prepare_projection_input`]), plus the bias.
pub fn project_one(
    weight: VisionMatrix<'_>,
    row: usize,
    input_col: &[f32],
    input_col_bf16: &[u16],
    bias: Option<VisionVector<'_>>,
) -> Result<f32, Glm5VisionTowerError> {
    let cols = weight.cols;
    let start = mul("weight row", row, cols)?;
    let dot = match weight.slice {
        VisionTensorSlice::F32(w) => {
            let w = w
                .get(start..start + cols)
                .ok_or(Glm5VisionTowerError::Length {
                    what: "weight row",
                    expected: start + cols,
                    actual: w.len(),
                })?;
            vec_dot_f32_any_len(w, input_col)?
        }
        VisionTensorSlice::Bf16(w) => {
            let w = w
                .get(start..start + cols)
                .ok_or(Glm5VisionTowerError::Length {
                    what: "weight row",
                    expected: start + cols,
                    actual: w.len(),
                })?;
            vec_dot_bf16(w, input_col_bf16)?
        }
    };
    Ok(match bias.and_then(|b| b.get(row)) {
        Some(b) => dot + b,
        None => dot,
    })
}

/// Checks the shapes of one [`VisionMatrixOps::convolve_columns`] call.
pub fn check_convolution(
    kernel: VisionMatrix<'_>,
    im2col: &[f32],
    n_cols: usize,
    f16_scratch: &[u16],
    out: &[f32],
) -> Result<(), Glm5VisionTowerError> {
    if n_cols == 0 {
        return Err(Glm5VisionTowerError::ZeroSize("convolution columns"));
    }
    let in_len = mul("im2col", n_cols, kernel.cols)?;
    check_len("im2col", in_len, im2col.len())?;
    check_len(
        "convolution output",
        mul("convolution output", n_cols, kernel.rows)?,
        out.len(),
    )?;
    if matches!(kernel.slice, VisionTensorSlice::F32(_)) && f16_scratch.len() < in_len {
        return Err(Glm5VisionTowerError::Length {
            what: "f16 im2col scratch",
            expected: in_len,
            actual: f16_scratch.len(),
        });
    }
    Ok(())
}

/// Rounds the `im2col` to `F16` into the scratch when the kernel is `F32` (the fork's
/// `ggml_conv_2d` picks an `F16` `im2col` for every kernel that is not `Bf16`). Call after
/// [`check_convolution`].
pub fn prepare_convolution_input(
    kernel: VisionMatrix<'_>,
    im2col: &[f32],
    f16_scratch: &mut [u16],
) -> Result<(), Glm5VisionTowerError> {
    if matches!(kernel.slice, VisionTensorSlice::F32(_)) {
        let scratch = f16_scratch
            .get_mut(..im2col.len())
            .ok_or(Glm5VisionTowerError::Length {
                what: "f16 im2col scratch",
                expected: im2col.len(),
                actual: 0,
            })?;
        for (o, &v) in scratch.iter_mut().zip(im2col) {
            *o = f32_to_f16(v);
        }
    }
    Ok(())
}

/// Widens a `Bf16` convolution kernel to `F32` into `widened` (exactly, once per call) so every
/// output's dot reads its row from there ([`convolve_one`]); an `F32` kernel leaves `widened`
/// empty. The buffer keeps its capacity for the next call.
pub fn prepare_convolution_kernel(kernel: VisionMatrix<'_>, widened: &mut Vec<f32>) {
    widened.clear();
    if let VisionTensorSlice::Bf16(w) = kernel.slice {
        widened.extend(w.iter().map(|&b| bf16_to_f32(b)));
    }
}

/// One output of a convolution: kernel row `row` against `im2col` column `col` (its `F32`
/// values and, for an `F32` kernel, its `F16` values from [`prepare_convolution_input`]). A
/// `Bf16` kernel reads its row from `widened_kernel`, filled by [`prepare_convolution_kernel`].
pub fn convolve_one(
    kernel: VisionMatrix<'_>,
    row: usize,
    im2col_col: &[f32],
    im2col_col_f16: &[u16],
    widened_kernel: &[f32],
) -> Result<f32, Glm5VisionTowerError> {
    let cols = kernel.cols;
    let start = mul("kernel row", row, cols)?;
    match kernel.slice {
        VisionTensorSlice::F32(w) => {
            let w = w
                .get(start..start + cols)
                .ok_or(Glm5VisionTowerError::Length {
                    what: "kernel row",
                    expected: start + cols,
                    actual: w.len(),
                })?;
            Ok(vec_dot_f16_f32_any_len(im2col_col_f16, w)?)
        }
        VisionTensorSlice::Bf16(_) => {
            let w =
                widened_kernel
                    .get(start..start + cols)
                    .ok_or(Glm5VisionTowerError::Length {
                        what: "widened kernel row",
                        expected: start + cols,
                        actual: widened_kernel.len(),
                    })?;
            Ok(vec_dot_f32_any_len(im2col_col, w)?)
        }
    }
}

/// Checks the shapes of one [`VisionMatrixOps::attend_full`] call.
#[allow(clippy::too_many_arguments)]
pub fn check_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_patches: usize,
    n_heads: usize,
    d_head: usize,
    out: &[f32],
) -> Result<(), Glm5VisionTowerError> {
    if n_patches == 0 {
        return Err(Glm5VisionTowerError::ZeroSize("attention patches"));
    }
    if n_heads == 0 {
        return Err(Glm5VisionTowerError::ZeroSize("attention heads"));
    }
    if d_head == 0 {
        return Err(Glm5VisionTowerError::ZeroSize("attention head width"));
    }
    let len = mul(
        "attention rows",
        mul("attention width", n_heads, d_head)?,
        n_patches,
    )?;
    check_len("attention queries", len, q.len())?;
    check_len("attention keys", len, k.len())?;
    check_len("attention values", len, v.len())?;
    check_len("attention output", len, out.len())?;
    Ok(())
}

/// Gathers keys and values head-major (`[head][patch][d_head]`) into `k_out` and `v_out`, rounded
/// to `F16` (and widened back, exactly) for [`VisionAttnPrecision::F16Kv`]: the `ggml_cast` of
/// the fork's projector. `k` and `v` are `[n_patches][n_heads * d_head]`; zero heads, a zero head
/// width or a length mismatch is refused. The output buffers keep their capacity.
#[allow(clippy::too_many_arguments)]
pub fn gather_head_major_kv(
    k: &[f32],
    v: &[f32],
    n_patches: usize,
    n_heads: usize,
    d_head: usize,
    precision: VisionAttnPrecision,
    k_out: &mut Vec<f32>,
    v_out: &mut Vec<f32>,
) -> Result<(), Glm5VisionTowerError> {
    if n_heads == 0 {
        return Err(Glm5VisionTowerError::ZeroSize("attention heads"));
    }
    if d_head == 0 {
        return Err(Glm5VisionTowerError::ZeroSize("attention head width"));
    }
    let width = mul("attention width", n_heads, d_head)?;
    let len = mul("attention rows", width, n_patches)?;
    check_len("attention keys", len, k.len())?;
    check_len("attention values", len, v.len())?;
    let round = |x: f32| match precision {
        VisionAttnPrecision::F16Kv => f16_to_f32(f32_to_f16(x)),
        VisionAttnPrecision::F32 => x,
    };
    for (src, dst) in [(k, &mut *k_out), (v, &mut *v_out)] {
        dst.clear();
        dst.reserve(len);
        for h in 0..n_heads {
            for row in src.chunks_exact(width) {
                dst.extend(row[h * d_head..(h + 1) * d_head].iter().map(|&x| round(x)));
            }
        }
    }
    Ok(())
}

/// Per-query scratch of the tiled attention path: one tile's scores and its value rows.
#[derive(Debug, Clone)]
pub struct VisionAttnTile {
    kq: [f32; FA_TILE],
    rows: Vec<f32>,
}

impl VisionAttnTile {
    /// Scratch for heads of `d_head` values.
    #[must_use]
    pub fn new(d_head: usize) -> Self {
        Self {
            kq: [0.0; FA_TILE],
            rows: vec![0.0; FA_TILE.saturating_mul(d_head)],
        }
    }

    /// Values of buffer capacity held (the score row is inline).
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.rows.capacity()
    }

    /// The head width this tile serves.
    #[must_use]
    pub const fn head_width(&self) -> usize {
        self.rows.len() / FA_TILE
    }

    /// Resizes the tile for heads of `d_head` values, keeping its capacity (it only allocates
    /// when `d_head` grows past every earlier width).
    pub fn set_head_width(&mut self, d_head: usize) -> Result<(), Glm5VisionTowerError> {
        let len = mul("attention tile", FA_TILE, d_head)?;
        self.rows
            .try_reserve_exact(len.saturating_sub(self.rows.len()))
            .map_err(|_| Glm5VisionTowerError::Overflow("attention tile"))?;
        self.rows.resize(len, 0.0);
        Ok(())
    }
}

impl Default for VisionAttnTile {
    /// An empty tile; size it with [`Self::set_head_width`].
    fn default() -> Self {
        Self::new(0)
    }
}

/// One query head over all keys and values of its head (`k_head`, `v_head`:
/// `[n_patches][d_head]` from [`gather_head_major_kv`]), the way the fork's CPU `flash_attn_ext`
/// computes one query row (no mask, no ALiBi, no softcap, no sinks):
///
/// * Below [`FA_TILE`] patches, the one-query path in cell order: each score is the key's dot
///   with the `F32` query (`F16` keys: [`vec_dot_f16_f32_any_len`]; `F32` keys:
///   [`vec_dot_f32_any_len`]) times `scale`; a new maximum rescales the accumulator by
///   `expf(old - new)`, otherwise the weight is `expf(s - max)`; the value row is added with one
///   fused multiply-add per channel and the sum as `S = S * ms + vs` (fused).
/// * From [`FA_TILE`] patches on, the tiled path: per tile of [`FA_TILE`] cells, each score is a
///   chain of fused multiply-adds over the head channels from 0, scaled; a tile's new maximum
///   rescales the accumulator and the sum, [`soft_max_f32`] over the whole tile (padding cells
///   are `-inf`) adds its `f64` sum into the `f32` sum, and each channel takes a chain of fused
///   multiply-adds over the tile's weights. The padding cells of a last, partial tile carry the
///   previous tile's value rows with weight 0, as the fork's value tile does.
///
/// Either way the result is scaled by `1 / S`.
#[allow(clippy::too_many_arguments)]
pub fn attend_one_query(
    q: &[f32],
    k_head: &[f32],
    v_head: &[f32],
    n_patches: usize,
    scale: f32,
    precision: VisionAttnPrecision,
    tile: &mut VisionAttnTile,
    out: &mut [f32],
) -> Result<(), Glm5VisionTowerError> {
    let d = q.len();
    if d == 0 {
        return Err(Glm5VisionTowerError::ZeroSize("attention head width"));
    }
    check_len("attention output head", d, out.len())?;
    let head_len = mul("attention head", n_patches, d)?;
    check_len("attention key head", head_len, k_head.len())?;
    check_len("attention value head", head_len, v_head.len())?;
    check_len(
        "attention tile",
        mul("attention tile", FA_TILE, d)?,
        tile.rows.len(),
    )?;
    out.fill(0.0);
    let mut sum = 0.0_f32;
    let mut max = f32::NEG_INFINITY;
    if n_patches < FA_TILE {
        for (key, value) in k_head.chunks_exact(d).zip(v_head.chunks_exact(d)) {
            let dot = match precision {
                VisionAttnPrecision::F16Kv => dot_f16_keys(key, q)?,
                VisionAttnPrecision::F32 => vec_dot_f32_any_len(key, q)?,
            };
            let s = dot * scale + 0.0;
            let (ms, vs) = if s > max {
                let old = max;
                max = s;
                let ms = (old - max).exp();
                for o in out.iter_mut() {
                    *o *= ms;
                }
                (ms, 1.0)
            } else {
                (1.0, (s - max).exp())
            };
            for (o, &x) in out.iter_mut().zip(value) {
                *o = x.mul_add(vs, *o);
            }
            sum = sum.mul_add(ms, vs);
        }
    } else {
        let mut first = 0usize;
        while first < n_patches {
            let cells = (n_patches - first).min(FA_TILE);
            let keys = &k_head[first * d..(first + cells) * d];
            for (c, kq) in tile.kq.iter_mut().enumerate() {
                *kq = if c < cells {
                    let key = &keys[c * d..(c + 1) * d];
                    let dot = key
                        .iter()
                        .zip(q)
                        .fold(0.0_f32, |acc, (&kv, &qv)| kv.mul_add(qv, acc));
                    dot * scale
                } else {
                    f32::NEG_INFINITY
                };
            }
            let tile_max = tile
                .kq
                .iter()
                .fold(f32::NEG_INFINITY, |m, &x| if x < m { m } else { x });
            if tile_max == f32::NEG_INFINITY {
                tile.kq.fill(0.0);
            } else {
                let new = max.max(tile_max);
                if new > max {
                    let ms = (max - new).exp();
                    for o in out.iter_mut() {
                        *o *= ms;
                    }
                    sum *= ms;
                }
                max = new;
                let scores = tile.kq;
                let tile_sum = soft_max_f32(&scores, max, &mut tile.kq)?;
                sum = (f64::from(sum) + tile_sum) as f32;
            }
            tile.rows[..cells * d].copy_from_slice(&v_head[first * d..(first + cells) * d]);
            for (j, o) in out.iter_mut().enumerate() {
                let mut acc = *o;
                for (c, &p) in tile.kq.iter().enumerate() {
                    acc = tile.rows[c * d + j].mul_add(p, acc);
                }
                *o = acc;
            }
            first += cells;
        }
    }
    let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
    for o in out.iter_mut() {
        *o *= inv;
    }
    Ok(())
}

/// `ggml_vec_dot_f16_f32` of an `F16`-exact key (stored widened) with the `F32` query: the same
/// chunking as [`vec_dot_f16_f32_any_len`] without a round trip through the bit patterns.
fn dot_f16_keys(key: &[f32], q: &[f32]) -> Result<f32, OpError> {
    let mut sum = 0.0_f64;
    for (ks, qs) in key
        .chunks(crate::ggml_ops::F16_DOT_CHUNK)
        .zip(q.chunks(crate::ggml_ops::F16_DOT_CHUNK))
    {
        sum += f64::from(vec_dot_f32_any_len(ks, qs)?);
    }
    Ok(sum as f32)
}

/// The single-threaded reference implementation of [`VisionMatrixOps`], with its own reusable
/// key, value, attention-tile and widened-kernel buffers.
#[derive(Debug, Clone, Default)]
pub struct SequentialVisionOps {
    k_heads: Vec<f32>,
    v_heads: Vec<f32>,
    tile: VisionAttnTile,
    widened: Vec<f32>,
}

impl SequentialVisionOps {
    /// Empty buffers; they grow on first use and are reused afterwards.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl VisionMatrixOps for SequentialVisionOps {
    fn project_columns(
        &mut self,
        weight: VisionMatrix<'_>,
        input: &[f32],
        n_cols: usize,
        bias: Option<VisionVector<'_>>,
        bf16_in_scratch: &mut [u16],
        out: &mut [f32],
    ) -> Result<(), Glm5VisionTowerError> {
        check_projection(weight, input, n_cols, bias, bf16_in_scratch, out)?;
        prepare_projection_input(weight, input, bf16_in_scratch)?;
        let (cols, rows) = (weight.cols, weight.rows);
        for (c, out_col) in out.chunks_exact_mut(rows).enumerate() {
            let x = &input[c * cols..(c + 1) * cols];
            let xq = match weight.slice {
                VisionTensorSlice::Bf16(_) => &bf16_in_scratch[c * cols..(c + 1) * cols],
                VisionTensorSlice::F32(_) => &[][..],
            };
            for (r, o) in out_col.iter_mut().enumerate() {
                *o = project_one(weight, r, x, xq, bias)?;
            }
        }
        Ok(())
    }

    fn convolve_columns(
        &mut self,
        kernel: VisionMatrix<'_>,
        im2col: &[f32],
        n_cols: usize,
        f16_scratch: &mut [u16],
        out: &mut [f32],
    ) -> Result<(), Glm5VisionTowerError> {
        check_convolution(kernel, im2col, n_cols, f16_scratch, out)?;
        prepare_convolution_input(kernel, im2col, f16_scratch)?;
        prepare_convolution_kernel(kernel, &mut self.widened);
        let (cols, rows) = (kernel.cols, kernel.rows);
        for (c, out_col) in out.chunks_exact_mut(rows).enumerate() {
            let x = &im2col[c * cols..(c + 1) * cols];
            let xh = match kernel.slice {
                VisionTensorSlice::F32(_) => &f16_scratch[c * cols..(c + 1) * cols],
                VisionTensorSlice::Bf16(_) => &[][..],
            };
            for (r, o) in out_col.iter_mut().enumerate() {
                *o = convolve_one(kernel, r, x, xh, &self.widened)?;
            }
        }
        Ok(())
    }

    fn attend_full(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n_patches: usize,
        n_heads: usize,
        d_head: usize,
        scale: f32,
        precision: VisionAttnPrecision,
        out: &mut [f32],
    ) -> Result<(), Glm5VisionTowerError> {
        check_attention(q, k, v, n_patches, n_heads, d_head, out)?;
        gather_head_major_kv(
            k,
            v,
            n_patches,
            n_heads,
            d_head,
            precision,
            &mut self.k_heads,
            &mut self.v_heads,
        )?;
        self.tile.set_head_width(d_head)?;
        let head_len = n_patches * d_head;
        for (p, out_row) in out.chunks_exact_mut(n_heads * d_head).enumerate() {
            let q_row = &q[p * n_heads * d_head..(p + 1) * n_heads * d_head];
            for (h, out_head) in out_row.chunks_exact_mut(d_head).enumerate() {
                attend_one_query(
                    &q_row[h * d_head..(h + 1) * d_head],
                    &self.k_heads[h * head_len..(h + 1) * head_len],
                    &self.v_heads[h * head_len..(h + 1) * head_len],
                    n_patches,
                    scale,
                    precision,
                    &mut self.tile,
                    out_head,
                )?;
            }
        }
        Ok(())
    }
}

/// The 2D vision RoPE (`GGML_ROPE_TYPE_VISION` through `ggml_rope_multi` with four sections of
/// `d_head / 4`, as the fork's `glm4v` graph calls it) applied in place to `x`
/// (`[n_patches][n_heads * d_head]`).
///
/// Per patch, `y = positions[patch]` and `x = positions[n_patches + patch]` (the first two of the
/// four position sections). With `half = d_head / 2` and `quarter = d_head / 4`, channel pair
/// `(ic, ic + half)` for `ic` in `0..half` is rotated by `theta(ic)`, where `theta` starts at `y`
/// for `ic = 0`, restarts at `x` for `ic = quarter`, and is multiplied by
/// `theta_scale = rope_theta^(-2 / half)` (`powf`) after every pair, all in `f32`. The rotation is
/// `x0 * cos - x1 * sin` and `x0 * sin + x1 * cos` with `cosf` and `sinf` of the angle; the fork's
/// vectorized loop rounds `x0 * cos` and `x1 * cos` and fuses the other product into the
/// subtraction and the addition.
pub fn vision_rope_2d_in_place(
    x: &mut [f32],
    positions: &[i32],
    n_patches: usize,
    n_heads: usize,
    d_head: usize,
    rope_theta: f32,
) -> Result<(), Glm5VisionTowerError> {
    if d_head == 0 || !d_head.is_multiple_of(4) {
        return Err(Glm5VisionTowerError::Vision(
            Glm5VisionError::HeadDimNotQuad {
                head_dim: u32::try_from(d_head).unwrap_or(u32::MAX),
            },
        ));
    }
    if n_heads == 0 {
        return Err(Glm5VisionTowerError::ZeroSize("RoPE heads"));
    }
    let width = mul("RoPE row", n_heads, d_head)?;
    check_len("RoPE input", mul("RoPE input", n_patches, width)?, x.len())?;
    if positions.len() < mul("RoPE positions", n_patches, 2)? {
        return Err(Glm5VisionTowerError::Length {
            what: "RoPE positions",
            expected: n_patches * 2,
            actual: positions.len(),
        });
    }
    let half = d_head / 2;
    let quarter = d_head / 4;
    let theta_scale = rope_theta.powf(-2.0_f32 / half as f32);
    let mut cache = vec![(0.0_f32, 0.0_f32); half];
    for (patch, row) in x.chunks_exact_mut(width).enumerate() {
        let y = positions[patch] as f32;
        let xp = positions[n_patches + patch] as f32;
        let mut theta_t = y;
        let mut theta_h = xp;
        for (ic, slot) in cache.iter_mut().enumerate() {
            if ic == 0 {
                theta_t = y;
            } else if ic == quarter {
                theta_h = xp;
            }
            let theta = if ic < quarter { theta_t } else { theta_h };
            *slot = (theta.cos(), theta.sin());
            theta_t *= theta_scale;
            theta_h *= theta_scale;
        }
        for head in row.chunks_exact_mut(d_head) {
            let (lo, hi) = head.split_at_mut(half);
            for ((a, b), &(cos, sin)) in lo.iter_mut().zip(hi.iter_mut()).zip(&cache) {
                let x0 = *a;
                let x1 = *b;
                *a = (-x1).mul_add(sin, x0 * cos);
                *b = x0.mul_add(sin, x1 * cos);
            }
        }
    }
    Ok(())
}

/// The tensors of one vision transformer block, generic over the handle type: borrowed
/// ([`Glm5VisionBlockWeights`]) or owned ([`OwnedGlm5VisionTower`]).
#[derive(Debug, Clone)]
pub struct Glm5VisionBlock<M, V> {
    pub ln1: V,
    pub attn_qkv: M,
    pub attn_qkv_bias: V,
    pub attn_q_norm: V,
    pub attn_k_norm: V,
    pub attn_out: M,
    pub attn_out_bias: V,
    pub ln2: V,
    pub ffn_gate: M,
    pub ffn_gate_bias: V,
    pub ffn_up: M,
    pub ffn_up_bias: V,
    pub ffn_down: M,
    pub ffn_down_bias: V,
}

impl<M, V> Glm5VisionBlock<M, V> {
    /// Applies `fm` to every matrix and `fv` to every vector, in pipeline order.
    pub fn try_map<'s, M2, V2, E>(
        &'s self,
        fm: &mut impl FnMut(&'s M) -> Result<M2, E>,
        fv: &mut impl FnMut(&'s V) -> Result<V2, E>,
    ) -> Result<Glm5VisionBlock<M2, V2>, E> {
        Ok(Glm5VisionBlock {
            ln1: fv(&self.ln1)?,
            attn_qkv: fm(&self.attn_qkv)?,
            attn_qkv_bias: fv(&self.attn_qkv_bias)?,
            attn_q_norm: fv(&self.attn_q_norm)?,
            attn_k_norm: fv(&self.attn_k_norm)?,
            attn_out: fm(&self.attn_out)?,
            attn_out_bias: fv(&self.attn_out_bias)?,
            ln2: fv(&self.ln2)?,
            ffn_gate: fm(&self.ffn_gate)?,
            ffn_gate_bias: fv(&self.ffn_gate_bias)?,
            ffn_up: fm(&self.ffn_up)?,
            ffn_up_bias: fv(&self.ffn_up_bias)?,
            ffn_down: fm(&self.ffn_down)?,
            ffn_down_bias: fv(&self.ffn_down_bias)?,
        })
    }
}

/// The borrowed weights of one vision transformer block.
pub type Glm5VisionBlockWeights<'a> = Glm5VisionBlock<VisionMatrix<'a>, VisionVector<'a>>;

impl Glm5VisionBlockWeights<'_> {
    fn validate(&self, cfg: &Glm5VisionConfig) -> Result<(), Glm5VisionTowerError> {
        let n = cfg.embedding_length() as usize;
        let f = cfg.feed_forward_length() as usize;
        let hd = cfg.head_dim() as usize;
        self.ln1.require("ln1", n)?;
        self.attn_qkv.require("attn_qkv", 3 * n, n)?;
        self.attn_qkv_bias.require("attn_qkv bias", 3 * n)?;
        self.attn_q_norm.require("attn_q_norm", hd)?;
        self.attn_k_norm.require("attn_k_norm", hd)?;
        self.attn_out.require("attn_out", n, n)?;
        self.attn_out_bias.require("attn_out bias", n)?;
        self.ln2.require("ln2", n)?;
        self.ffn_gate.require("ffn_gate", f, n)?;
        self.ffn_gate_bias.require("ffn_gate bias", f)?;
        self.ffn_up.require("ffn_up", f, n)?;
        self.ffn_up_bias.require("ffn_up bias", f)?;
        self.ffn_down.require("ffn_down", n, f)?;
        self.ffn_down_bias.require("ffn_down bias", n)?;
        Ok(())
    }
}

/// Every projector tensor, generic over the handle type: borrowed ([`Glm5VisionTowerParts`]) or
/// owned ([`OwnedGlm5VisionTower`]).
#[derive(Debug, Clone)]
pub struct Glm5VisionTowerTensors<M, V> {
    /// First temporal half of the patch embedding, `[n_embd]` rows of `3 * patch * patch`
    /// values in `(channel, ky, kx)` order.
    pub patch_embd: M,
    /// Second temporal half of the patch embedding, same shape.
    pub patch_embd_alt: M,
    pub patch_embd_bias: V,
    pub blocks: Vec<Glm5VisionBlock<M, V>>,
    pub post_ln: V,
    /// Spatial merge kernel: `[proj_dim]` rows of `n_embd * merge * merge` values in
    /// `(channel, dy, dx)` order.
    pub patch_merger: M,
    pub patch_merger_bias: V,
    pub fc: M,
    pub post_norm: V,
    pub post_norm_bias: V,
    pub mm_gate: M,
    pub mm_up: M,
    pub mm_down: M,
}

impl<M, V> Glm5VisionTowerTensors<M, V> {
    /// Applies `fm` to every matrix and `fv` to every vector, in pipeline order.
    pub fn try_map<'s, M2, V2, E>(
        &'s self,
        mut fm: impl FnMut(&'s M) -> Result<M2, E>,
        mut fv: impl FnMut(&'s V) -> Result<V2, E>,
    ) -> Result<Glm5VisionTowerTensors<M2, V2>, E> {
        let patch_embd = fm(&self.patch_embd)?;
        let patch_embd_alt = fm(&self.patch_embd_alt)?;
        let patch_embd_bias = fv(&self.patch_embd_bias)?;
        let mut blocks = Vec::with_capacity(self.blocks.len());
        for b in &self.blocks {
            blocks.push(b.try_map(&mut fm, &mut fv)?);
        }
        Ok(Glm5VisionTowerTensors {
            patch_embd,
            patch_embd_alt,
            patch_embd_bias,
            blocks,
            post_ln: fv(&self.post_ln)?,
            patch_merger: fm(&self.patch_merger)?,
            patch_merger_bias: fv(&self.patch_merger_bias)?,
            fc: fm(&self.fc)?,
            post_norm: fv(&self.post_norm)?,
            post_norm_bias: fv(&self.post_norm_bias)?,
            mm_gate: fm(&self.mm_gate)?,
            mm_up: fm(&self.mm_up)?,
            mm_down: fm(&self.mm_down)?,
        })
    }
}

/// Borrowed projector tensors before validation (see [`Glm5VisionTowerWeights::new`]).
pub type Glm5VisionTowerParts<'a> = Glm5VisionTowerTensors<VisionMatrix<'a>, VisionVector<'a>>;

/// Projector weights validated against their [`Glm5VisionConfig`]: every shape the tower reads
/// is checked once here, so encoding never meets a mismatched tensor.
#[derive(Debug, Clone)]
pub struct Glm5VisionTowerWeights<'a> {
    config: Glm5VisionConfig,
    parts: Glm5VisionTowerParts<'a>,
}

impl<'a> Glm5VisionTowerWeights<'a> {
    /// Checks every tensor's shape against `config`.
    pub fn new(
        config: Glm5VisionConfig,
        parts: Glm5VisionTowerParts<'a>,
    ) -> Result<Self, Glm5VisionTowerError> {
        let n = config.embedding_length() as usize;
        let ps = config.patch_size() as usize;
        let m = config.spatial_merge_size() as usize;
        let p = config.projection_dim() as usize;
        let mf = config.merger_ffn_length() as usize;
        let patch_cols = mul("patch kernel", mul("patch kernel", ps, ps)?, 3)?;
        parts.patch_embd.require("patch_embd", n, patch_cols)?;
        parts
            .patch_embd_alt
            .require("patch_embd_alt", n, patch_cols)?;
        parts.patch_embd_bias.require("patch_embd bias", n)?;
        check_len(
            "vision blocks",
            config.block_count() as usize,
            parts.blocks.len(),
        )?;
        for block in &parts.blocks {
            block.validate(&config)?;
        }
        parts.post_ln.require("post_ln", n)?;
        parts
            .patch_merger
            .require("patch_merger", p, mul("merge kernel", n, m * m)?)?;
        parts.patch_merger_bias.require("patch_merger bias", p)?;
        parts.fc.require("mm fc", p, p)?;
        parts.post_norm.require("mm post_norm", p)?;
        parts.post_norm_bias.require("mm post_norm bias", p)?;
        parts.mm_gate.require("mm gate", mf, p)?;
        parts.mm_up.require("mm up", mf, p)?;
        parts.mm_down.require("mm down", p, mf)?;
        Ok(Self { config, parts })
    }

    /// The configuration the weights were validated against.
    #[must_use]
    pub const fn config(&self) -> &Glm5VisionConfig {
        &self.config
    }

    /// The validated tensors.
    #[must_use]
    pub const fn parts(&self) -> &Glm5VisionTowerParts<'a> {
        &self.parts
    }
}

/// Owned storage of one projector tensor.
#[derive(Debug, Clone, PartialEq)]
pub enum VisionTensorData {
    F32(Box<[f32]>),
    Bf16(Box<[u16]>),
}

impl VisionTensorData {
    /// Borrowed view.
    #[must_use]
    pub fn as_slice(&self) -> VisionTensorSlice<'_> {
        match self {
            Self::F32(v) => VisionTensorSlice::F32(v),
            Self::Bf16(v) => VisionTensorSlice::Bf16(v),
        }
    }
}

/// An owned matrix whose shape was checked at construction.
#[derive(Debug, Clone, PartialEq)]
pub struct OwnedVisionMatrix {
    rows: usize,
    cols: usize,
    data: VisionTensorData,
}

impl OwnedVisionMatrix {
    /// Checks the shape as [`VisionMatrix::new`] does.
    pub fn new(
        rows: usize,
        cols: usize,
        data: VisionTensorData,
    ) -> Result<Self, Glm5VisionTowerError> {
        VisionMatrix::new(rows, cols, data.as_slice())?;
        Ok(Self { rows, cols, data })
    }

    /// Borrowed view (infallible: the shape was checked at construction).
    #[must_use]
    pub fn as_matrix(&self) -> VisionMatrix<'_> {
        VisionMatrix {
            rows: self.rows,
            cols: self.cols,
            slice: self.data.as_slice(),
        }
    }
}

/// An owned, non-empty vector.
#[derive(Debug, Clone, PartialEq)]
pub struct OwnedVisionVector {
    data: VisionTensorData,
}

impl OwnedVisionVector {
    /// Checks the vector is not empty.
    pub fn new(data: VisionTensorData) -> Result<Self, Glm5VisionTowerError> {
        VisionVector::new(data.as_slice())?;
        Ok(Self { data })
    }

    /// Borrowed view (infallible: checked at construction).
    #[must_use]
    pub fn as_vector(&self) -> VisionVector<'_> {
        let slice = self.data.as_slice();
        VisionVector {
            len: slice.len(),
            slice,
        }
    }
}

/// Owned projector tensors validated once against their configuration, so
/// [`Self::weights`] cannot fail.
#[derive(Debug, Clone)]
pub struct OwnedGlm5VisionTower {
    config: Glm5VisionConfig,
    tensors: Glm5VisionTowerTensors<OwnedVisionMatrix, OwnedVisionVector>,
}

impl OwnedGlm5VisionTower {
    /// Validates every shape against `config` ([`Glm5VisionTowerWeights::new`]).
    pub fn new(
        config: Glm5VisionConfig,
        tensors: Glm5VisionTowerTensors<OwnedVisionMatrix, OwnedVisionVector>,
    ) -> Result<Self, Glm5VisionTowerError> {
        Glm5VisionTowerWeights::new(config.clone(), Self::borrow(&tensors))?;
        Ok(Self { config, tensors })
    }

    fn borrow(
        tensors: &Glm5VisionTowerTensors<OwnedVisionMatrix, OwnedVisionVector>,
    ) -> Glm5VisionTowerParts<'_> {
        let mapped: Result<Glm5VisionTowerParts<'_>, core::convert::Infallible> =
            tensors.try_map(|m| Ok(m.as_matrix()), |v| Ok(v.as_vector()));
        match mapped {
            Ok(parts) => parts,
            Err(never) => match never {},
        }
    }

    /// The configuration.
    #[must_use]
    pub const fn config(&self) -> &Glm5VisionConfig {
        &self.config
    }

    /// Borrowed, validated weights.
    #[must_use]
    pub fn weights(&self) -> Glm5VisionTowerWeights<'_> {
        Glm5VisionTowerWeights {
            config: self.config.clone(),
            parts: Self::borrow(&self.tensors),
        }
    }
}

/// Reusable activations of one encoding.
///
/// Each call resizes the buffers to the image at hand without releasing capacity: they grow to
/// the largest image seen and stay allocated for reuse (about 0.86 GiB at the default 2,116-token
/// budget, 3.23 GiB at the checkpoint's 8,000-token ceiling), and a call at the same or a smaller
/// size allocates nothing. Values are not re-zeroed between calls; every buffer is fully written
/// before it is read. Keep one per encoding thread and drop it to give the memory back.
#[derive(Debug, Clone, Default)]
pub struct Glm5VisionScratch {
    im2col: Vec<f32>,
    im2col_f16: Vec<u16>,
    bf16: Vec<u16>,
    x: Vec<f32>,
    normed: Vec<f32>,
    qkv: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    act: Vec<f32>,
    merged: Vec<f32>,
}

impl Glm5VisionScratch {
    /// Empty scratch.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Bytes currently held.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        let f32s = [
            &self.im2col,
            &self.x,
            &self.normed,
            &self.qkv,
            &self.q,
            &self.k,
            &self.v,
            &self.attn,
            &self.proj,
            &self.gate,
            &self.up,
            &self.act,
            &self.merged,
        ]
        .iter()
        .map(|b| b.capacity())
        .sum::<usize>();
        f32s * 4 + (self.im2col_f16.capacity() + self.bf16.capacity()) * 2
    }
}

/// Sets `buf` to `len` elements, keeping its capacity; only elements beyond the old length are
/// zeroed (every caller overwrites the whole buffer before reading it).
fn resize<T: Copy + Default>(buf: &mut Vec<T>, len: usize) {
    buf.resize(len, T::default());
}

/// Values the `Bf16` activation scratch must hold: the largest input of any projection, over the
/// patches (`n_embd` for `qkv` and `attn_out`, `ff` for `ffn_down`) and over the output tokens
/// (`proj_dim` for `fc` and the projector's `up`/`gate`, `merger_ffn` for its `down`).
fn bf16_scratch_len(
    n_patches: usize,
    n_tokens: usize,
    n_embd: usize,
    ff: usize,
    proj_dim: usize,
    merger_ffn: usize,
) -> Result<usize, Glm5VisionTowerError> {
    Ok(mul("bf16 scratch", n_patches, n_embd)?
        .max(mul("bf16 scratch", n_patches, ff)?)
        .max(mul("bf16 scratch", n_tokens, proj_dim)?)
        .max(mul("bf16 scratch", n_tokens, merger_ffn)?))
}

/// Preprocesses `img` with the weights' configuration ([`preprocess_glm5_image`]) and encodes it
/// ([`encode_glm5_preprocessed_image`]).
pub fn encode_glm5_image<O: VisionMatrixOps + ?Sized>(
    weights: &Glm5VisionTowerWeights<'_>,
    img: &RgbImage,
    precision: VisionAttnPrecision,
    ops: &mut O,
    scratch: &mut Glm5VisionScratch,
) -> Result<Vec<f32>, Glm5VisionTowerError> {
    let pre = preprocess_glm5_image(img, weights.config())?;
    encode_glm5_preprocessed_image(weights, &pre, precision, ops, scratch)
}

/// Runs the vision tower and the projector on one preprocessed image, returning
/// `[n_output_tokens * projection_dim]` embeddings in merge-block raster order (one row per
/// `<|image|>` placeholder).
pub fn encode_glm5_preprocessed_image<O: VisionMatrixOps + ?Sized>(
    weights: &Glm5VisionTowerWeights<'_>,
    image: &PreprocessedGlm5Image,
    precision: VisionAttnPrecision,
    ops: &mut O,
    scratch: &mut Glm5VisionScratch,
) -> Result<Vec<f32>, Glm5VisionTowerError> {
    let cfg = weights.config();
    let w = weights.parts();
    let ps = cfg.patch_size() as usize;
    let m = cfg.spatial_merge_size() as usize;
    let n = cfg.embedding_length() as usize;
    let heads = cfg.head_count() as usize;
    let hd = cfg.head_dim() as usize;
    let ff = cfg.feed_forward_length() as usize;
    let p = cfg.projection_dim() as usize;
    let mf = cfg.merger_ffn_length() as usize;
    let eps = cfg.layer_norm_eps();
    let limit = cfg.swiglu_clamp();

    let canvas_w = image.canvas_width() as usize;
    let canvas_h = image.canvas_height() as usize;
    let block = ps * m;
    if canvas_w == 0
        || canvas_h == 0
        || !canvas_w.is_multiple_of(block)
        || !canvas_h.is_multiple_of(block)
    {
        return Err(Glm5VisionTowerError::Vision(
            Glm5VisionError::GeometryOverflow("canvas is not a whole number of merge blocks"),
        ));
    }
    let npx = canvas_w / ps;
    let npy = canvas_h / ps;
    let n_patches = mul("patch count", npx, npy)?;
    let n_tokens = n_patches / (m * m);
    check_len("output tokens", n_tokens, image.n_output_tokens() as usize)?;
    let plane = mul("canvas plane", canvas_w, canvas_h)?;
    let planar = image.planar_rgb();
    check_len(
        "planar canvas",
        mul("planar canvas", plane, 3)?,
        planar.len(),
    )?;
    let positions = image.positions();
    check_len(
        "position ids",
        mul("position ids", n_patches, 4)?,
        positions.len(),
    )?;

    // 1. Patch embedding: im2col rows in merge-block-major patch order.
    let kdim = 3 * ps * ps;
    resize(&mut scratch.im2col, mul("im2col", n_patches, kdim)?);
    {
        let mut row_iter = scratch.im2col.chunks_exact_mut(kdim);
        for by in 0..npy / m {
            for bx in 0..npx / m {
                for dy in 0..m {
                    for dx in 0..m {
                        let Some(row) = row_iter.next() else {
                            return Err(Glm5VisionTowerError::Overflow("im2col rows"));
                        };
                        let py = by * m + dy;
                        let px = bx * m + dx;
                        for (c, chan) in row.chunks_exact_mut(ps * ps).enumerate() {
                            let base = c * plane;
                            for (ky, dst) in chan.chunks_exact_mut(ps).enumerate() {
                                let start = base + (py * ps + ky) * canvas_w + px * ps;
                                dst.copy_from_slice(&planar[start..start + ps]);
                            }
                        }
                    }
                }
            }
        }
    }
    let x_len = mul("hidden states", n_patches, n)?;
    resize(&mut scratch.im2col_f16, mul("im2col", n_patches, kdim)?);
    resize(&mut scratch.x, x_len);
    resize(&mut scratch.normed, x_len);
    ops.convolve_columns(
        w.patch_embd,
        &scratch.im2col,
        n_patches,
        &mut scratch.im2col_f16,
        &mut scratch.x,
    )?;
    ops.convolve_columns(
        w.patch_embd_alt,
        &scratch.im2col,
        n_patches,
        &mut scratch.im2col_f16,
        &mut scratch.normed,
    )?;
    for (a, &b) in scratch.x.iter_mut().zip(&scratch.normed) {
        *a += b;
    }
    for row in scratch.x.chunks_exact_mut(n) {
        w.patch_embd_bias.add_to(row);
    }

    // 2. Vision transformer blocks.
    resize(
        &mut scratch.bf16,
        bf16_scratch_len(n_patches, n_tokens, n, ff, p, mf)?,
    );
    resize(&mut scratch.qkv, mul("qkv", x_len, 3)?);
    resize(&mut scratch.q, x_len);
    resize(&mut scratch.k, x_len);
    resize(&mut scratch.v, x_len);
    resize(&mut scratch.attn, x_len);
    resize(&mut scratch.proj, x_len);
    resize(&mut scratch.gate, mul("ffn", n_patches, ff)?);
    resize(&mut scratch.up, mul("ffn", n_patches, ff)?);
    resize(&mut scratch.act, mul("ffn", n_patches, ff)?);
    let scale = (hd as f32).sqrt().recip();
    for blk in &w.blocks {
        // Attention.
        for (dst, src) in scratch
            .normed
            .chunks_exact_mut(n)
            .zip(scratch.x.chunks_exact(n))
        {
            rms_norm(src, eps, dst)?;
            blk.ln1.scale(dst);
        }
        ops.project_columns(
            blk.attn_qkv,
            &scratch.normed,
            n_patches,
            Some(blk.attn_qkv_bias),
            &mut scratch.bf16,
            &mut scratch.qkv,
        )?;
        for (((row, q), k), v) in scratch
            .qkv
            .chunks_exact(3 * n)
            .zip(scratch.q.chunks_exact_mut(n))
            .zip(scratch.k.chunks_exact_mut(n))
            .zip(scratch.v.chunks_exact_mut(n))
        {
            let (q_src, rest) = row.split_at(n);
            let (k_src, v_src) = rest.split_at(n);
            for ((qs, qd), (ks, kd)) in q_src
                .chunks_exact(hd)
                .zip(q.chunks_exact_mut(hd))
                .zip(k_src.chunks_exact(hd).zip(k.chunks_exact_mut(hd)))
            {
                rms_norm(qs, eps, qd)?;
                blk.attn_q_norm.scale(qd);
                rms_norm(ks, eps, kd)?;
                blk.attn_k_norm.scale(kd);
            }
            v.copy_from_slice(v_src);
        }
        vision_rope_2d_in_place(
            &mut scratch.q,
            positions,
            n_patches,
            heads,
            hd,
            cfg.rope_theta(),
        )?;
        vision_rope_2d_in_place(
            &mut scratch.k,
            positions,
            n_patches,
            heads,
            hd,
            cfg.rope_theta(),
        )?;
        ops.attend_full(
            &scratch.q,
            &scratch.k,
            &scratch.v,
            n_patches,
            heads,
            hd,
            scale,
            precision,
            &mut scratch.attn,
        )?;
        ops.project_columns(
            blk.attn_out,
            &scratch.attn,
            n_patches,
            Some(blk.attn_out_bias),
            &mut scratch.bf16,
            &mut scratch.proj,
        )?;
        for (xv, &a) in scratch.x.iter_mut().zip(&scratch.proj) {
            *xv += a;
        }

        // MLP.
        for (dst, src) in scratch
            .normed
            .chunks_exact_mut(n)
            .zip(scratch.x.chunks_exact(n))
        {
            rms_norm(src, eps, dst)?;
            blk.ln2.scale(dst);
        }
        ops.project_columns(
            blk.ffn_up,
            &scratch.normed,
            n_patches,
            Some(blk.ffn_up_bias),
            &mut scratch.bf16,
            &mut scratch.up,
        )?;
        ops.project_columns(
            blk.ffn_gate,
            &scratch.normed,
            n_patches,
            Some(blk.ffn_gate_bias),
            &mut scratch.bf16,
            &mut scratch.gate,
        )?;
        swiglu_clamp(&scratch.gate, &scratch.up, limit, &mut scratch.act)?;
        ops.project_columns(
            blk.ffn_down,
            &scratch.act,
            n_patches,
            Some(blk.ffn_down_bias),
            &mut scratch.bf16,
            &mut scratch.proj,
        )?;
        for (xv, &a) in scratch.x.iter_mut().zip(&scratch.proj) {
            *xv += a;
        }
    }

    // 3. Final vision norm.
    for (dst, src) in scratch
        .normed
        .chunks_exact_mut(n)
        .zip(scratch.x.chunks_exact(n))
    {
        rms_norm(src, eps, dst)?;
        w.post_ln.scale(dst);
    }

    // 4. Spatial patch merger: each token's merge block as one channel-major conv input.
    let mm = m * m;
    let merge_cols = n * mm;
    resize(
        &mut scratch.im2col,
        mul("merger im2col", n_tokens, merge_cols)?,
    );
    for (dst, src) in scratch
        .im2col
        .chunks_exact_mut(merge_cols)
        .zip(scratch.normed.chunks_exact(n * mm))
    {
        for (sub, patch) in src.chunks_exact(n).enumerate() {
            for (ic, &v) in patch.iter().enumerate() {
                dst[ic * mm + sub] = v;
            }
        }
    }
    resize(
        &mut scratch.im2col_f16,
        mul("merger im2col", n_tokens, merge_cols)?,
    );
    let out_len = mul("projector output", n_tokens, p)?;
    resize(&mut scratch.merged, out_len);
    ops.convolve_columns(
        w.patch_merger,
        &scratch.im2col,
        n_tokens,
        &mut scratch.im2col_f16,
        &mut scratch.merged,
    )?;
    for row in scratch.merged.chunks_exact_mut(p) {
        w.patch_merger_bias.add_to(row);
    }

    // 5. Projector: fc, layer norm, GELU (erf), clamped SwiGLU.
    let mut fc = vec![0.0_f32; out_len];
    ops.project_columns(
        w.fc,
        &scratch.merged,
        n_tokens,
        None,
        &mut scratch.bf16,
        &mut fc,
    )?;
    for (dst, src) in scratch.merged.chunks_exact_mut(p).zip(fc.chunks_exact(p)) {
        norm(src, PROJECTOR_NORM_EPS, dst)?;
        w.post_norm.scale(dst);
        w.post_norm_bias.add_to(dst);
        gelu_erf_in_place(dst);
    }
    let mlp_len = mul("projector MLP", n_tokens, mf)?;
    resize(&mut scratch.gate, mlp_len);
    resize(&mut scratch.up, mlp_len);
    resize(&mut scratch.act, mlp_len);
    ops.project_columns(
        w.mm_up,
        &scratch.merged,
        n_tokens,
        None,
        &mut scratch.bf16,
        &mut scratch.up,
    )?;
    ops.project_columns(
        w.mm_gate,
        &scratch.merged,
        n_tokens,
        None,
        &mut scratch.bf16,
        &mut scratch.gate,
    )?;
    swiglu_clamp(&scratch.gate, &scratch.up, limit, &mut scratch.act)?;
    let mut out = fc;
    ops.project_columns(
        w.mm_down,
        &scratch.act,
        n_tokens,
        None,
        &mut scratch.bf16,
        &mut out,
    )?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f32_to_bf16;
    use crate::splitmix64::SplitMix64;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// Patch 2, merge 2, width 8 in two heads of 4, one block, projection 8, projector MLP
    /// `merger_ffn` wide.
    fn tiny_config(merger_ffn: u32) -> Result<Glm5VisionConfig, Glm5VisionError> {
        Glm5VisionConfig::new(
            2, 2, 16, 8, 8, 1, 2, 8, merger_ffn, 16, 4096, 10.0, 1e-6, 10_000.0, [0.0; 3], [1.0; 3],
        )
    }

    fn draws(rng: &mut SplitMix64, len: usize, amplitude: f32) -> Vec<f32> {
        (0..len)
            .map(|_| {
                let unit = (rng.next_u64() >> 40) as f32 / (1_u32 << 24) as f32;
                amplitude * (2.0 * unit - 1.0)
            })
            .collect()
    }

    fn bf16_data(values: &[f32]) -> VisionTensorData {
        VisionTensorData::Bf16(values.iter().map(|&v| f32_to_bf16(v)).collect())
    }

    /// A random tiny tower; with `quiet_blocks` every block matrix and bias is zero, so the
    /// blocks leave the residual stream unchanged.
    fn tiny_tower(
        seed: u64,
        quiet_blocks: bool,
    ) -> Result<OwnedGlm5VisionTower, Box<dyn std::error::Error>> {
        tiny_tower_with_merger_ffn(seed, quiet_blocks, 8)
    }

    fn tiny_tower_with_merger_ffn(
        seed: u64,
        quiet_blocks: bool,
        mf: usize,
    ) -> Result<OwnedGlm5VisionTower, Box<dyn std::error::Error>> {
        let cfg = tiny_config(u32::try_from(mf)?)?;
        let mut rng = SplitMix64::new(seed);
        let (n, f, p, hd) = (8, 8, 8, 4);
        let mut mat = |rows: usize, cols: usize, bf16: bool, zero: bool| {
            let v = if zero {
                vec![0.0; rows * cols]
            } else {
                draws(&mut rng, rows * cols, 0.5)
            };
            let data = if bf16 {
                bf16_data(&v)
            } else {
                VisionTensorData::F32(v.into_boxed_slice())
            };
            OwnedVisionMatrix::new(rows, cols, data)
        };
        let patch_embd = mat(n, 12, false, false)?;
        let patch_embd_alt = mat(n, 12, true, false)?;
        let block_mats = [
            mat(3 * n, n, true, quiet_blocks)?,
            mat(n, n, true, quiet_blocks)?,
            mat(f, n, true, quiet_blocks)?,
            mat(f, n, true, quiet_blocks)?,
            mat(n, f, true, quiet_blocks)?,
        ];
        let patch_merger = mat(p, 4 * n, false, false)?;
        let fc = mat(p, p, true, false)?;
        let mm_gate = mat(mf, p, true, false)?;
        let mm_up = mat(mf, p, true, false)?;
        let mm_down = mat(p, mf, true, false)?;
        let mut vec_of = |len: usize, centre: f32, zero: bool| {
            let v: Vec<f32> = if zero {
                vec![0.0; len]
            } else {
                draws(&mut rng, len, 0.25)
                    .iter()
                    .map(|d| centre + d)
                    .collect()
            };
            OwnedVisionVector::new(VisionTensorData::F32(v.into_boxed_slice()))
        };
        let patch_embd_bias = vec_of(n, 0.0, false)?;
        let [attn_qkv, attn_out, ffn_gate, ffn_up, ffn_down] = block_mats;
        let block = Glm5VisionBlock {
            ln1: vec_of(n, 1.0, false)?,
            attn_qkv,
            attn_qkv_bias: vec_of(3 * n, 0.0, quiet_blocks)?,
            attn_q_norm: vec_of(hd, 1.0, false)?,
            attn_k_norm: vec_of(hd, 1.0, false)?,
            attn_out,
            attn_out_bias: vec_of(n, 0.0, quiet_blocks)?,
            ln2: vec_of(n, 1.0, false)?,
            ffn_gate,
            ffn_gate_bias: vec_of(f, 0.0, quiet_blocks)?,
            ffn_up,
            ffn_up_bias: vec_of(f, 0.0, quiet_blocks)?,
            ffn_down,
            ffn_down_bias: vec_of(n, 0.0, quiet_blocks)?,
        };
        let tensors = Glm5VisionTowerTensors {
            patch_embd,
            patch_embd_alt,
            patch_embd_bias,
            blocks: vec![block],
            post_ln: vec_of(n, 1.0, false)?,
            patch_merger,
            patch_merger_bias: vec_of(p, 0.0, false)?,
            fc,
            post_norm: vec_of(p, 1.0, false)?,
            post_norm_bias: vec_of(p, 0.0, false)?,
            mm_gate,
            mm_up,
            mm_down,
        };
        Ok(OwnedGlm5VisionTower::new(cfg, tensors)?)
    }

    fn test_image(w: u32, h: u32) -> Result<RgbImage, Glm5VisionError> {
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    rgb.push(((x * 37 + y * 101 + c * 67 + (x * y) % 251) & 255) as u8);
                }
            }
        }
        RgbImage::new(w, h, rgb)
    }

    /// [`SequentialVisionOps`] that keeps a copy of every convolution's `im2col` and output.
    #[derive(Default)]
    struct RecordingOps {
        inner: SequentialVisionOps,
        convolutions: Vec<(Vec<f32>, Vec<f32>)>,
    }

    impl VisionMatrixOps for RecordingOps {
        fn project_columns(
            &mut self,
            weight: VisionMatrix<'_>,
            input: &[f32],
            n_cols: usize,
            bias: Option<VisionVector<'_>>,
            bf16_in_scratch: &mut [u16],
            out: &mut [f32],
        ) -> Result<(), Glm5VisionTowerError> {
            self.inner
                .project_columns(weight, input, n_cols, bias, bf16_in_scratch, out)
        }

        fn convolve_columns(
            &mut self,
            kernel: VisionMatrix<'_>,
            im2col: &[f32],
            n_cols: usize,
            f16_scratch: &mut [u16],
            out: &mut [f32],
        ) -> Result<(), Glm5VisionTowerError> {
            self.inner
                .convolve_columns(kernel, im2col, n_cols, f16_scratch, out)?;
            self.convolutions.push((im2col.to_vec(), out.to_vec()));
            Ok(())
        }

        fn attend_full(
            &mut self,
            q: &[f32],
            k: &[f32],
            v: &[f32],
            n_patches: usize,
            n_heads: usize,
            d_head: usize,
            scale: f32,
            precision: VisionAttnPrecision,
            out: &mut [f32],
        ) -> Result<(), Glm5VisionTowerError> {
            self.inner
                .attend_full(q, k, v, n_patches, n_heads, d_head, scale, precision, out)
        }
    }

    #[test]
    fn rope_is_the_identity_at_the_origin() -> TestResult {
        let mut rng = SplitMix64::new(1);
        let x = draws(&mut rng, 3 * 2 * 8, 2.0);
        let mut y = x.clone();
        vision_rope_2d_in_place(&mut y, &[0; 12], 3, 2, 8, 10_000.0)?;
        assert_eq!(
            y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            x.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn rope_rotates_the_first_quarter_by_y_and_restarts_at_x() -> TestResult {
        // d_head 8: half 4, quarter 2. Pairs (0, 4) and (1, 5) follow y, pairs (2, 6) and (3, 7)
        // follow x, each chain starting at its own position.
        let theta = 10_000.0_f32;
        let scale = theta.powf(-2.0 / 4.0);
        let head: Vec<f32> = (1..=8).map(|i| i as f32 * 0.25).collect();
        let rotate = |x0: f32, x1: f32, angle: f32| {
            let (c, s) = (angle.cos(), angle.sin());
            ((-x1).mul_add(s, x0 * c), x0.mul_add(s, x1 * c))
        };
        // Patch 0 at (y, x) = (3, 0), patch 1 at (0, 5): positions are [y...][x...].
        let mut x = [head.clone(), head.clone()].concat();
        vision_rope_2d_in_place(&mut x, &[3, 0, 0, 5], 2, 1, 8, theta)?;
        let mut want = [head.clone(), head.clone()].concat();
        for (patch, (yp, xp)) in [(3.0_f32, 0.0_f32), (0.0, 5.0)].into_iter().enumerate() {
            let angles = [yp, yp * scale, xp, xp * scale];
            for (ic, &a) in angles.iter().enumerate() {
                let (x0, x1) = (head[ic], head[ic + 4]);
                (want[patch * 8 + ic], want[patch * 8 + ic + 4]) = rotate(x0, x1, a);
            }
        }
        assert_eq!(x, want);
        // The x pairs of patch 0 and the y pairs of patch 1 sit at angle 0.
        assert_eq!(x[2..4], head[2..4]);
        assert_eq!(x[8..10], head[..2]);
        assert_ne!(x[0], head[0]);
        assert_ne!(x[10], head[2]);
        Ok(())
    }

    #[test]
    fn rope_preserves_pair_norms_and_fuses_one_product() -> TestResult {
        let mut rng = SplitMix64::new(7);
        let n_patches = 5;
        let x = draws(&mut rng, n_patches * 2 * 16, 3.0);
        let positions: Vec<i32> = (0..2 * n_patches as i32).map(|i| i * 3 - 7).collect();
        let mut y = x.clone();
        vision_rope_2d_in_place(&mut y, &positions, n_patches, 2, 16, 10_000.0)?;
        for (a, b) in x.as_chunks::<16>().0.iter().zip(y.as_chunks::<16>().0) {
            for ic in 0..8 {
                let before = a[ic].hypot(a[ic + 8]);
                let after = b[ic].hypot(b[ic + 8]);
                assert!(
                    (before - after).abs() <= 1e-5 * before.max(1.0),
                    "{before} {after}"
                );
            }
        }
        // One pair where fusing the cross product changes the rounding.
        let (x0, x1) = (1.000_000_1_f32, 0.999_999_9_f32);
        let mut row = [x0, 0.0, 0.0, 0.0, x1, 0.0, 0.0, 0.0];
        vision_rope_2d_in_place(&mut row, &[1, 0], 1, 1, 8, 10_000.0)?;
        let (c, s) = (1.0_f32.cos(), 1.0_f32.sin());
        assert_eq!(row[0].to_bits(), (-x1).mul_add(s, x0 * c).to_bits());
        assert_eq!(row[4].to_bits(), x0.mul_add(s, x1 * c).to_bits());
        assert!(
            row[0].to_bits() != (x0 * c - x1 * s).to_bits()
                || row[4].to_bits() != (x0 * s + x1 * c).to_bits()
        );
        Ok(())
    }

    #[test]
    fn rope_refuses_bad_shapes() {
        let mut x = [0.0_f32; 12];
        assert!(matches!(
            vision_rope_2d_in_place(&mut x, &[0; 4], 2, 1, 6, 1.0),
            Err(Glm5VisionTowerError::Vision(
                Glm5VisionError::HeadDimNotQuad { head_dim: 6 }
            ))
        ));
        let mut x = [0.0_f32; 16];
        assert!(matches!(
            vision_rope_2d_in_place(&mut x, &[0; 3], 2, 1, 8, 1.0),
            Err(Glm5VisionTowerError::Length { .. })
        ));
        assert!(matches!(
            vision_rope_2d_in_place(&mut x, &[0; 4], 3, 1, 8, 1.0),
            Err(Glm5VisionTowerError::Length { .. })
        ));
    }

    #[test]
    fn patch_embedding_and_merger_read_channel_major_merge_blocks() -> TestResult {
        let tower = tiny_tower(11, true)?;
        let weights = tower.weights();
        let cfg = weights.config().clone();
        let pre = preprocess_glm5_image(&test_image(8, 12)?, &cfg)?;
        let (cw, ch) = (pre.canvas_width() as usize, pre.canvas_height() as usize);
        let (npx, npy) = (cw / 2, ch / 2);
        let n_patches = npx * npy;
        let mut ops = RecordingOps::default();
        let out = encode_glm5_preprocessed_image(
            &weights,
            &pre,
            VisionAttnPrecision::F16Kv,
            &mut ops,
            &mut Glm5VisionScratch::new(),
        )?;
        assert_eq!(out.len(), n_patches / 4 * 8);
        let [(embd_cols, embd), (alt_cols, alt), (merge_cols, _)] = &ops.convolutions[..] else {
            return Err("expected three convolutions".into());
        };
        assert_eq!(embd_cols, alt_cols);

        // Patch im2col: row (by, bx, dy, dx), values (channel, ky, kx) of the planar canvas.
        let planar = pre.planar_rgb();
        let mut row = 0;
        for by in 0..npy / 2 {
            for bx in 0..npx / 2 {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let (py, px) = (by * 2 + dy, bx * 2 + dx);
                        for c in 0..3 {
                            for ky in 0..2 {
                                for kx in 0..2 {
                                    let want =
                                        planar[c * cw * ch + (py * 2 + ky) * cw + px * 2 + kx];
                                    let got = embd_cols[row * 12 + c * 4 + ky * 2 + kx];
                                    assert_eq!(got.to_bits(), want.to_bits());
                                }
                            }
                        }
                        row += 1;
                    }
                }
            }
        }

        // The F32 kernel dots the F16-rounded im2col; the Bf16 kernel dots the F32 im2col.
        let parts = weights.parts();
        let VisionTensorSlice::F32(k0) = parts.patch_embd.slice() else {
            return Err("patch_embd is F32".into());
        };
        let VisionTensorSlice::Bf16(k1) = parts.patch_embd_alt.slice() else {
            return Err("patch_embd_alt is Bf16".into());
        };
        let k1: Vec<f32> = k1.iter().map(|&b| bf16_to_f32(b)).collect();
        for (p, col) in embd_cols.as_chunks::<12>().0.iter().enumerate() {
            let halves: Vec<u16> = col.iter().map(|&v| f32_to_f16(v)).collect();
            for r in 0..8 {
                let a = vec_dot_f16_f32_any_len(&halves, &k0[r * 12..(r + 1) * 12])?;
                let b = vec_dot_f32_any_len(col, &k1[r * 12..(r + 1) * 12])?;
                assert_eq!(embd[p * 8 + r].to_bits(), a.to_bits());
                assert_eq!(alt[p * 8 + r].to_bits(), b.to_bits());
            }
        }

        // Quiet blocks leave x = embd + alt + bias; the merger input of token t is its four
        // final-normed patches, channel-major: index ic * 4 + sub.
        let mut normed = vec![0.0_f32; n_patches * 8];
        for (p, dst) in normed.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let mut x = [0.0_f32; 8];
            for (i, xv) in x.iter_mut().enumerate() {
                *xv = embd[p * 8 + i] + alt[p * 8 + i];
            }
            parts.patch_embd_bias.add_to(&mut x);
            rms_norm(&x, cfg.layer_norm_eps(), dst)?;
            parts.post_ln.scale(dst);
        }
        for (t, col) in merge_cols.as_chunks::<32>().0.iter().enumerate() {
            for sub in 0..4 {
                for ic in 0..8 {
                    assert_eq!(
                        col[ic * 4 + sub].to_bits(),
                        normed[(t * 4 + sub) * 8 + ic].to_bits(),
                        "token {t} sub {sub} channel {ic}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn f16_kv_attention_rounds_keys_and_values_on_both_paths() -> TestResult {
        for n_patches in [5, FA_TILE + 9] {
            let (heads, d) = (2, 8);
            let mut rng = SplitMix64::new(n_patches as u64);
            let len = n_patches * heads * d;
            let q = draws(&mut rng, len, 1.5);
            let k = draws(&mut rng, len, 1.5);
            let v = draws(&mut rng, len, 1.5);
            let round =
                |x: &[f32]| -> Vec<f32> { x.iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect() };
            let mut ops = SequentialVisionOps::new();
            let mut half = vec![0.0_f32; len];
            let mut full = vec![0.0_f32; len];
            let mut pre_rounded = vec![0.0_f32; len];
            let scale = 0.125;
            ops.attend_full(
                &q,
                &k,
                &v,
                n_patches,
                heads,
                d,
                scale,
                VisionAttnPrecision::F16Kv,
                &mut half,
            )?;
            ops.attend_full(
                &q,
                &k,
                &v,
                n_patches,
                heads,
                d,
                scale,
                VisionAttnPrecision::F32,
                &mut full,
            )?;
            ops.attend_full(
                &q,
                &round(&k),
                &round(&v),
                n_patches,
                heads,
                d,
                scale,
                VisionAttnPrecision::F32,
                &mut pre_rounded,
            )?;
            assert!(
                half.iter()
                    .zip(&full)
                    .any(|(a, b)| a.to_bits() != b.to_bits())
            );
            assert!(half.iter().zip(&full).all(|(a, b)| (a - b).abs() < 2e-2));
            if n_patches >= FA_TILE {
                // The tiled path dots widened F16 keys the same way either precision.
                assert_eq!(half, pre_rounded);
            }
            // A zero query weighs every patch equally: the output is the mean value row.
            let zero = vec![0.0_f32; len];
            ops.attend_full(
                &zero,
                &k,
                &v,
                n_patches,
                heads,
                d,
                scale,
                VisionAttnPrecision::F32,
                &mut full,
            )?;
            for h in 0..heads {
                for j in 0..d {
                    let mean = (0..n_patches)
                        .map(|p| v[(p * heads + h) * d + j])
                        .sum::<f32>()
                        / n_patches as f32;
                    assert!((full[h * d + j] - mean).abs() < 1e-5);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn encoding_is_repeatable_and_reuses_its_scratch() -> TestResult {
        let tower = tiny_tower(5, false)?;
        let weights = tower.weights();
        let img = test_image(20, 12)?;
        let mut ops = SequentialVisionOps::new();
        let mut scratch = Glm5VisionScratch::new();
        let a = encode_glm5_image(
            &weights,
            &img,
            VisionAttnPrecision::F16Kv,
            &mut ops,
            &mut scratch,
        )?;
        let bytes = scratch.allocated_bytes();
        let b = encode_glm5_image(
            &weights,
            &img,
            VisionAttnPrecision::F16Kv,
            &mut ops,
            &mut scratch,
        )?;
        assert_eq!(scratch.allocated_bytes(), bytes);
        assert_eq!(
            a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let pre = preprocess_glm5_image(&img, weights.config())?;
        assert_eq!(a.len(), pre.n_output_tokens() as usize * 8);
        assert!(a.iter().all(|v| v.is_finite()));
        let f32_kv = encode_glm5_image(
            &weights,
            &img,
            VisionAttnPrecision::F32,
            &mut ops,
            &mut scratch,
        )?;
        assert_ne!(a, f32_kv);
        Ok(())
    }

    #[test]
    fn weights_are_checked_against_the_config() -> TestResult {
        let tower = tiny_tower(3, false)?;
        let weights = tower.weights();
        let cfg = weights.config().clone();
        let mut parts = weights.parts().clone();
        parts.patch_merger = parts.fc;
        assert!(matches!(
            Glm5VisionTowerWeights::new(cfg.clone(), parts),
            Err(Glm5VisionTowerError::WeightShape {
                what: "patch_merger",
                ..
            })
        ));
        let mut parts = weights.parts().clone();
        parts.blocks.clear();
        assert!(matches!(
            Glm5VisionTowerWeights::new(cfg.clone(), parts),
            Err(Glm5VisionTowerError::Length {
                what: "vision blocks",
                ..
            })
        ));
        let mut parts = weights.parts().clone();
        parts.blocks[0].attn_q_norm = parts.post_ln;
        assert!(matches!(
            Glm5VisionTowerWeights::new(cfg, parts),
            Err(Glm5VisionTowerError::Length {
                what: "attn_q_norm",
                ..
            })
        ));
        assert!(matches!(
            VisionMatrix::new(2, 3, VisionTensorSlice::F32(&[0.0; 5])),
            Err(Glm5VisionTowerError::Length { .. })
        ));
        assert!(matches!(
            VisionVector::new(VisionTensorSlice::Bf16(&[])),
            Err(Glm5VisionTowerError::ZeroSize(_))
        ));
        Ok(())
    }

    #[test]
    fn attention_helpers_refuse_zero_widths() -> TestResult {
        let mut tile = VisionAttnTile::new(0);
        let mut out = [0.0_f32; 0];
        assert_eq!(
            attend_one_query(
                &[],
                &[],
                &[],
                0,
                1.0,
                VisionAttnPrecision::F16Kv,
                &mut tile,
                &mut out
            ),
            Err(Glm5VisionTowerError::ZeroSize("attention head width"))
        );
        assert_eq!(
            attend_one_query(
                &[],
                &[],
                &[],
                3,
                1.0,
                VisionAttnPrecision::F32,
                &mut tile,
                &mut out
            ),
            Err(Glm5VisionTowerError::ZeroSize("attention head width"))
        );
        // A tile sized for another width is refused, not indexed out of bounds.
        let mut out = [0.0_f32; 4];
        assert!(matches!(
            attend_one_query(
                &[1.0; 4],
                &[1.0; 4],
                &[1.0; 4],
                1,
                1.0,
                VisionAttnPrecision::F32,
                &mut tile,
                &mut out
            ),
            Err(Glm5VisionTowerError::Length {
                what: "attention tile",
                ..
            })
        ));
        tile.set_head_width(4)?;
        assert_eq!(tile.head_width(), 4);
        attend_one_query(
            &[1.0; 4],
            &[1.0; 4],
            &[2.0; 4],
            1,
            1.0,
            VisionAttnPrecision::F32,
            &mut tile,
            &mut out,
        )?;
        assert_eq!(out, [2.0; 4]);

        let (mut k_out, mut v_out) = (Vec::new(), Vec::new());
        for (heads, d_head, what) in [
            (0, 4, "attention heads"),
            (2, 0, "attention head width"),
            (0, 0, "attention heads"),
        ] {
            assert_eq!(
                gather_head_major_kv(
                    &[],
                    &[],
                    0,
                    heads,
                    d_head,
                    VisionAttnPrecision::F16Kv,
                    &mut k_out,
                    &mut v_out
                ),
                Err(Glm5VisionTowerError::ZeroSize(what))
            );
        }
        assert!(matches!(
            gather_head_major_kv(
                &[0.0; 7],
                &[0.0; 8],
                1,
                2,
                4,
                VisionAttnPrecision::F32,
                &mut k_out,
                &mut v_out
            ),
            Err(Glm5VisionTowerError::Length {
                what: "attention keys",
                ..
            })
        ));
        assert!(matches!(
            attend_one_query(
                &[1.0; 4],
                &[1.0; 4],
                &[2.0; 4],
                usize::MAX,
                1.0,
                VisionAttnPrecision::F32,
                &mut tile,
                &mut out,
            ),
            Err(Glm5VisionTowerError::Overflow("attention head"))
        ));
        assert!(matches!(
            gather_head_major_kv(
                &[0.0; 8],
                &[0.0; 7],
                1,
                2,
                4,
                VisionAttnPrecision::F32,
                &mut k_out,
                &mut v_out
            ),
            Err(Glm5VisionTowerError::Length {
                what: "attention values",
                ..
            })
        ));
        assert!(matches!(
            gather_head_major_kv(
                &[0.0; 4],
                &[0.0; 4],
                usize::MAX,
                2,
                4,
                VisionAttnPrecision::F32,
                &mut k_out,
                &mut v_out
            ),
            Err(Glm5VisionTowerError::Overflow(_))
        ));
        assert!(matches!(
            bf16_scratch_len(usize::MAX, 1, 2, 1, 1, 1),
            Err(Glm5VisionTowerError::Overflow("bf16 scratch"))
        ));
        Ok(())
    }

    #[test]
    fn attend_one_query_matches_independent_softmax_and_exact_rounding_on_both_paths() -> TestResult
    {
        let mut rng = SplitMix64::new(42);
        let d = 8usize;
        let scale = (d as f32).sqrt().recip();
        let mut tile = VisionAttnTile::new(d);

        // Both the one-query path (`n_patches < FA_TILE`) and the tiled path (`>= FA_TILE`) with
        // rising and falling scores so both the rescaling (`s > max`) and non-rescaling
        // (`s <= max`, weight `exp(s - max)`) branches are exercised.
        for n_patches in [1, 2, 7, 19, 63, 64, 65, 130] {
            let q = draws(&mut rng, d, 1.5);
            let k = draws(&mut rng, n_patches * d, 1.5);
            let v = draws(&mut rng, n_patches * d, 1.5);

            // Independent naive f64 softmax reference.
            let scores: Vec<f64> = k
                .chunks_exact(d)
                .map(|key| {
                    key.iter()
                        .zip(&q)
                        .map(|(&kv, &qv)| f64::from(kv) * f64::from(qv))
                        .sum::<f64>()
                        * f64::from(scale)
                })
                .collect();
            let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let denom: f64 = weights.iter().sum();
            let mut ref_out = [0.0_f64; 8];
            for (w, val) in weights.iter().zip(v.chunks_exact(d)) {
                for (dst, &vv) in ref_out.iter_mut().zip(val) {
                    *dst += (*w / denom) * f64::from(vv);
                }
            }

            for (precision, tol) in [
                (VisionAttnPrecision::F32, 2e-6_f64),
                (VisionAttnPrecision::F16Kv, 2e-3_f64),
            ] {
                let mut k_use = k.clone();
                let mut v_use = v.clone();
                if precision == VisionAttnPrecision::F16Kv {
                    for x in &mut k_use {
                        *x = crate::quant::f16_to_f32(f32_to_f16(*x));
                    }
                    for x in &mut v_use {
                        *x = crate::quant::f16_to_f32(f32_to_f16(*x));
                    }
                }
                let mut got = vec![0.0_f32; d];
                attend_one_query(
                    &q, &k_use, &v_use, n_patches, scale, precision, &mut tile, &mut got,
                )?;
                for (&g, &r) in got.iter().zip(&ref_out) {
                    assert!(
                        (f64::from(g) - r).abs() <= tol,
                        "n_patches={n_patches} {precision:?}: got={g} ref={r}"
                    );
                }
            }
        }

        // Exact rounding checks:
        // 1) One-query value FMA (`n_patches = 2 < FA_TILE`).
        let q1 = [1.0_f32, 0.0, 0.0, 0.0];
        let k1 = [1.0_f32, 0.0, 0.0, 0.0, 0.333_333_34, 0.0, 0.0, 0.0];
        let v1 = [
            1.000_000_1_f32,
            -0.777_777_8,
            0.123_456_79,
            0.999_999_9,
            0.999_999_9,
            0.654_321,
            -0.876_543_2,
            1.000_000_1,
        ];
        let mut tile4 = VisionAttnTile::new(4);
        let mut got1 = [0.0_f32; 4];
        attend_one_query(
            &q1,
            &k1,
            &v1,
            2,
            0.875,
            VisionAttnPrecision::F32,
            &mut tile4,
            &mut got1,
        )?;
        let s0 = 0.875_f32;
        let s1 = 0.333_333_34_f32 * 0.875;
        let vs1 = (s1 - s0).exp();
        let sum1 = 1.0_f32.mul_add(1.0, vs1);
        let inv1 = 1.0_f32 / sum1;
        for ch in 0..4 {
            let acc = v1[4 + ch].mul_add(vs1, v1[ch]);
            assert_eq!(got1[ch].to_bits(), (acc * inv1).to_bits(), "ch={ch}");
        }

        // 2) One-query denominator FMA (`n_patches = 3 < FA_TILE`, third key sets a new maximum
        // so `ms = exp(s0 - s2)` lies strictly in `(0, 1)` and `sum.mul_add(ms, 1.0)` differs
        // from `sum * ms + 1.0`).
        let mut found_sum_fma = false;
        for step in 1..256_u32 {
            let k_mid = -0.01_f32 * (step as f32);
            let k_top = 0.03_f32 * (step as f32);
            let sum_pre = 1.0_f32 + k_mid.exp();
            let ms = (-k_top).exp();
            let fused = sum_pre.mul_add(ms, 1.0);
            let unfused = sum_pre * ms + 1.0;
            let inv_fused = 1.0_f32 / fused;
            let inv_unfused = 1.0_f32 / unfused;
            if inv_fused.to_bits() != inv_unfused.to_bits() {
                let k3 = [
                    0.0_f32, 0.0, 0.0, 0.0, k_mid, 0.0, 0.0, 0.0, k_top, 0.0, 0.0, 0.0,
                ];
                let v3 = [
                    0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                ];
                let mut got3 = [0.0_f32; 4];
                attend_one_query(
                    &q1,
                    &k3,
                    &v3,
                    3,
                    1.0,
                    VisionAttnPrecision::F32,
                    &mut tile4,
                    &mut got3,
                )?;
                assert_eq!(got3[0].to_bits(), inv_fused.to_bits());
                assert_ne!(got3[0].to_bits(), inv_unfused.to_bits());
                found_sum_fma = true;
                break;
            }
        }
        assert!(found_sum_fma);

        // 3) Tiled `f64` tile-sum accumulation (`n_patches = 128`, two full `FA_TILE` tiles
        // whose `f64` tile sum added to `f64::from(sum)` differs by 1 ULP from `f32` addition).
        let mut found_tiled_f64 = false;
        for step in 1..256_u32 {
            let s_hi = 0.0_f32;
            let s_lo = -0.007_812_5_f32 * (step as f32) - 0.13_f32;
            let mut k_tiled = vec![0.0_f32; 128 * 4];
            for r in 0..FA_TILE {
                k_tiled[r * 4] = s_hi - 0.001_f32 * (r as f32);
            }
            for r in FA_TILE..2 * FA_TILE {
                k_tiled[r * 4] = s_lo - 0.0015_f32 * ((r - FA_TILE) as f32);
            }
            let mut scores0 = [0.0_f32; FA_TILE];
            let mut scores1 = [0.0_f32; FA_TILE];
            for c in 0..FA_TILE {
                scores0[c] = k_tiled[c * 4];
                scores1[c] = k_tiled[(FA_TILE + c) * 4];
            }
            let mut probs = [0.0_f32; FA_TILE];
            let ts0 = soft_max_f32(&scores0, 0.0, &mut probs)?;
            let ts1 = soft_max_f32(&scores1, 0.0, &mut probs)?;
            let sum0 = ts0 as f32;
            let sum_f64_path = (f64::from(sum0) + ts1) as f32;
            let sum_f32_path = sum0 + (ts1 as f32);
            let inv_f64 = 1.0_f32 / sum_f64_path;
            let inv_f32 = 1.0_f32 / sum_f32_path;
            if inv_f64.to_bits() != inv_f32.to_bits() {
                let mut v_tiled = vec![0.0_f32; 128 * 4];
                v_tiled[0] = 1.0;
                let mut got_tiled = [0.0_f32; 4];
                attend_one_query(
                    &q1,
                    &k_tiled,
                    &v_tiled,
                    128,
                    1.0,
                    VisionAttnPrecision::F32,
                    &mut tile4,
                    &mut got_tiled,
                )?;
                assert_eq!(got_tiled[0].to_bits(), inv_f64.to_bits());
                assert_ne!(got_tiled[0].to_bits(), inv_f32.to_bits());
                found_tiled_f64 = true;
                break;
            }
        }
        assert!(found_tiled_f64);

        Ok(())
    }

    #[test]
    fn bf16_scratch_holds_exactly_the_largest_projection_input() -> TestResult {
        // merger_ffn 64 over 8 patch channels: the old per-patch sizing would ask for
        // n_patches * 64, the largest real input is n_tokens * 64 = n_patches * 16.
        let tower = tiny_tower_with_merger_ffn(9, false, 64)?;
        let weights = tower.weights();
        let (n, ff, p, mf) = (8, 8, 8, 64);
        let mut ops = SequentialVisionOps::new();
        let mut scratch = Glm5VisionScratch::new();
        let mut first_capacity = 0;
        for (w, h) in [(20, 12), (8, 8)] {
            let pre = preprocess_glm5_image(&test_image(w, h)?, weights.config())?;
            let n_tokens = pre.n_output_tokens() as usize;
            let n_patches = n_tokens * 4;
            encode_glm5_preprocessed_image(
                &weights,
                &pre,
                VisionAttnPrecision::F16Kv,
                &mut ops,
                &mut scratch,
            )?;
            let want = (n_patches * n)
                .max(n_patches * ff)
                .max(n_tokens * p)
                .max(n_tokens * mf);
            assert_eq!(scratch.bf16.len(), want, "{w}x{h}");
            assert!(want < n_patches * mf);
            if first_capacity == 0 {
                first_capacity = scratch.bf16.capacity();
            } else {
                // A smaller image shrinks the length and keeps the capacity.
                assert_eq!(scratch.bf16.capacity(), first_capacity);
            }
        }
        Ok(())
    }
}
