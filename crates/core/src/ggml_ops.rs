//! ggml CPU element-wise and reduction ops as the llama.cpp fork's CPU build computes them: the
//! reference for models checked against that build (GLM-5.3-Flash). Each function names the ggml
//! op it reproduces; where GCC fused a multiply into an add (ggml builds with contraction on) the
//! code uses `mul_add`, everywhere else each operation rounds on its own.
//!
//! `expf` is the C library's, as in ggml; Rust's `f32::exp` calls the same function on a
//! glibc target, so on the parity box the two are one function.

/// `ggml_rms_norm` (no weight): the squares are rounded to `f32` and summed in `f64` in order,
/// the mean is rounded to `f32`, and every element is multiplied by `1 / sqrtf(mean + eps)`.
///
/// # Panics
/// Never; `x` and `out` are zipped, so `out` should be as long as `x`.
pub fn rms_norm(x: &[f32], eps: f32, out: &mut [f32]) {
    let sum: f64 = x.iter().map(|&v| f64::from(v * v)).sum();
    let mean = (sum / x.len() as f64) as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    for (o, &v) in out.iter_mut().zip(x) {
        *o = v * scale;
    }
}

/// `ggml_sigmoid`: `1 / (1 + expf(-x))`.
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
