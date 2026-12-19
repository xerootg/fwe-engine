//! GLM-5.3-Flash's latent attention (nope MLA) in the llama.cpp fork's CPU rounding
//! (`docs/spec/glm-5.3-flash/SPEC.md` §7.2 and §7.4).
//!
//! One token through one layer, in three parts:
//!
//! 1. [`MlaSpec::project`]: `q_resid = rms_norm(q_a x) * q_a_norm` (the indexer reads it too),
//!    `q = q_b q_resid` split into heads, each head absorbed into the latent space through its
//!    `k_b` block, and the latent `rms_norm(kv_a x) * kv_a_norm` that the cache keeps (as F16,
//!    [`latent_to_cache`]). No position enters anywhere: the model has no rotary part.
//! 2. [`MlaSpec::attend`]: every head of every query attends over the cached latent rows that its
//!    selection lets through, with keys and values both the latent row, scaled by
//!    `1 / sqrt(key_dim)`. This is ggml's CPU `flash_attn_ext` with an F32 query and an F16 cache,
//!    on the path the fork takes for the call: one query at a time with an online softmax, the
//!    tiled path once a call holds [`FA_TILE`] queries or more, or, for a single query over
//!    [`FA_SPLIT_KV_CELLS`] cells or more (every decode step past that view size), the split-KV
//!    path whose result depends on the thread count.
//! 3. [`MlaSpec::output`]: each head's attention output through its `v_b` block, then `o_proj`.
//!
//! The fork absorbs `k_b` into the query and applies `v_b` after the attention, where the model
//! code expands `kv_b` per head first; the math is the same, the rounding is not, and fwe follows
//! the fork. The norms are two ggml ops each (`rms_norm`, then `mul` by the weight) and round
//! twice. Where GCC fused a multiply into an add in the fork's build, the code says so and uses
//! `mul_add`.

use core::fmt;
use core::num::NonZeroUsize;

use crate::ggml_dot::DotMatrix;
use crate::ggml_ops::{F16_DOT_CHUNK, OpError, rms_norm, soft_max_f32, vec_dot_f16_f32};
use crate::quant::{QuantError, f16_to_f32, f32_to_f16};

/// Queries and cache cells per tile of ggml's tiled CPU flash attention
/// (`GGML_FA_TILE_Q` = `GGML_FA_TILE_KV` = 64). A call with this many queries or more takes the
/// tiled path.
pub const FA_TILE: usize = 64;

/// From this many cache cells on, a call with a single query takes ggml's split-KV path: the cells
/// are cut into one chunk per thread, each chunk runs the row path without its final division,
/// and the chunks are merged. Its rounding depends on the thread count.
pub const FA_SPLIT_KV_CELLS: usize = 512;

/// Why a latent attention step could not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MlaError {
    /// The spec is not one the ops can run.
    InvalidSpec(&'static str),
    /// A slice has the wrong length.
    Length {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    /// A slice whose length must be a positive multiple of a row is not.
    NotRows {
        name: &'static str,
        row: usize,
        actual: usize,
    },
    /// A weight matrix's size does not fit its shape, or an activation could not be quantized.
    Quant(QuantError),
    /// A ggml op refused its input.
    Op(OpError),
}

impl From<QuantError> for MlaError {
    fn from(e: QuantError) -> Self {
        Self::Quant(e)
    }
}

impl From<OpError> for MlaError {
    fn from(e: OpError) -> Self {
        Self::Op(e)
    }
}

impl fmt::Display for MlaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpec(why) => write!(f, "invalid MLA spec: {why}"),
            Self::Length {
                name,
                expected,
                actual,
            } => write!(f, "{name}: expected {expected} values, got {actual}"),
            Self::NotRows { name, row, actual } => write!(
                f,
                "{name}: {actual} values are not a positive number of {row}-value rows"
            ),
            Self::Quant(e) => write!(f, "MLA weight: {e}"),
            Self::Op(e) => write!(f, "MLA op: {e}"),
        }
    }
}

impl std::error::Error for MlaError {}

fn check_len<T>(name: &'static str, slice: &[T], expected: usize) -> Result<(), MlaError> {
    if slice.len() == expected {
        Ok(())
    } else {
        Err(MlaError::Length {
            name,
            expected,
            actual: slice.len(),
        })
    }
}

/// Shape of a latent attention layer: `heads` query heads of `key_dim` (all nope) and
/// `value_dim` channels, the query low rank `q_rank`, the cached latent width `latent`, and the
/// epsilon of the two RMS norms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MlaSpec {
    heads: usize,
    q_rank: usize,
    latent: usize,
    key_dim: usize,
    value_dim: usize,
    rms_eps: f32,
}

/// The weights of one latent attention layer, as the fork's GGUF stores them.
#[derive(Debug, Clone, Copy)]
pub struct MlaWeights<'a> {
    /// `attn_q_a`: `q_rank` rows of `hidden`.
    pub q_a: DotMatrix<'a>,
    /// `attn_q_a_norm`: `[q_rank]`.
    pub q_a_norm: &'a [f32],
    /// `attn_q_b`: `heads * key_dim` rows of `q_rank`.
    pub q_b: DotMatrix<'a>,
    /// `attn_kv_a_mqa`: `latent` rows of `hidden`.
    pub kv_a: DotMatrix<'a>,
    /// `attn_kv_a_norm`: `[latent]`.
    pub kv_a_norm: &'a [f32],
    /// `attn_k_b`: per head, `latent` rows of `key_dim` (the key half of `kv_b_proj`, transposed
    /// per head at conversion).
    pub k_b: DotMatrix<'a>,
    /// `attn_v_b`: per head, `value_dim` rows of `latent`.
    pub v_b: DotMatrix<'a>,
    /// `attn_output`: `hidden` rows of `heads * value_dim`.
    pub out: DotMatrix<'a>,
}

/// One token's projections ([`MlaSpec::project`]).
#[derive(Debug, Clone, PartialEq)]
pub struct MlaProjection {
    /// `rms_norm(q_a x) * q_a_norm`: `[q_rank]`.
    pub q_resid: Vec<f32>,
    /// The query heads before absorption: `[heads][key_dim]`.
    pub q: Vec<f32>,
    /// The absorbed query heads: `[heads][latent]`.
    pub q_absorbed: Vec<f32>,
    /// `rms_norm(kv_a x) * kv_a_norm`: `[latent]`, the row the cache keeps as F16.
    pub latent: Vec<f32>,
}

/// Reusable intermediate buffers for [`MlaSpec::project_into_with_ops`] so hot decode/prefill loops
/// perform zero heap allocations.
#[derive(Debug, Clone)]
pub struct MlaProjectScratch {
    low: Vec<f32>,
    q: Vec<f32>,
    kv_raw: Vec<f32>,
}

impl MlaProjectScratch {
    #[must_use]
    pub fn new(spec: &MlaSpec) -> Self {
        Self {
            low: vec![0.0; spec.q_rank],
            q: vec![0.0; spec.heads * spec.key_dim],
            kv_raw: vec![0.0; spec.latent],
        }
    }

    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        (self.low.len() + self.q.len() + self.kv_raw.len()) * core::mem::size_of::<f32>()
    }
}

/// Reusable buffers for [`MlaSpec::attend_with_scratch`] (split-KV partial accumulator and
/// 64-wide tile buffer) so attention performs zero heap allocations.
#[derive(Debug, Clone)]
pub struct MlaAttendScratch {
    part: Vec<f32>,
    tile: Tile,
}

impl MlaAttendScratch {
    #[must_use]
    pub fn new(spec: &MlaSpec) -> Self {
        Self {
            part: vec![0.0; spec.latent],
            tile: Tile::new(spec.latent),
        }
    }

    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        (self.part.len() + self.tile.rows.len() + FA_TILE) * core::mem::size_of::<f32>()
    }
}

impl MlaSpec {
    /// Checks that the ops can run at this shape: every size positive, a latent width that is a
    /// whole number of [`F16_DOT_CHUNK`]s (the key dot of the attention), and a finite positive
    /// RMS epsilon.
    pub fn new(
        heads: usize,
        q_rank: usize,
        latent: usize,
        key_dim: usize,
        value_dim: usize,
        rms_eps: f32,
    ) -> Result<Self, MlaError> {
        if heads == 0 || q_rank == 0 || key_dim == 0 || value_dim == 0 {
            return Err(MlaError::InvalidSpec("a size is zero"));
        }
        if latent == 0 || !latent.is_multiple_of(F16_DOT_CHUNK) {
            return Err(MlaError::InvalidSpec(
                "latent width is not a positive multiple of the F16 dot chunk",
            ));
        }
        if !(rms_eps.is_finite() && rms_eps > 0.0) {
            return Err(MlaError::InvalidSpec(
                "RMS epsilon is not finite and positive",
            ));
        }
        let q_fits = q_rank
            .checked_mul(core::mem::size_of::<f32>())
            .is_some_and(|b| isize::try_from(b).is_ok());
        let fits = q_fits
            && [latent, key_dim, value_dim].iter().all(|&w| {
                heads
                    .checked_mul(w)
                    .and_then(|n| n.checked_mul(FA_TILE))
                    .and_then(|n| n.checked_mul(core::mem::size_of::<f32>()))
                    .is_some_and(|b| isize::try_from(b).is_ok())
            });
        if !fits {
            return Err(MlaError::InvalidSpec("head sizes overflow"));
        }
        Ok(Self {
            heads,
            q_rank,
            latent,
            key_dim,
            value_dim,
            rms_eps,
        })
    }

    #[must_use]
    pub const fn heads(&self) -> usize {
        self.heads
    }

    #[must_use]
    pub const fn latent(&self) -> usize {
        self.latent
    }

    #[must_use]
    pub const fn q_rank(&self) -> usize {
        self.q_rank
    }

    #[must_use]
    pub const fn key_dim(&self) -> usize {
        self.key_dim
    }

    #[must_use]
    pub const fn value_dim(&self) -> usize {
        self.value_dim
    }

    #[must_use]
    pub const fn rms_eps(&self) -> f32 {
        self.rms_eps
    }

    /// The attention's score scale, `1 / sqrtf(key_dim)` as the fork computes it.
    #[must_use]
    pub fn kq_scale(&self) -> f32 {
        1.0 / (self.key_dim as f32).sqrt()
    }

    /// Zero-allocation variant of [`Self::project`] writing into caller-owned slices with custom
    /// `mat_vec_fn` dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn project_into_with_ops<M, E, F>(
        &self,
        w: &MlaWeights<'_>,
        x: &[f32],
        xq_scratch: &mut [u8],
        scratch: &mut MlaProjectScratch,
        q_resid_out: &mut [f32],
        q_absorbed_out: &mut [f32],
        latent_out: &mut [f32],
        mut mat_vec_fn: F,
    ) -> Result<(), E>
    where
        E: From<MlaError> + From<M>,
        F: FnMut(DotMatrix<'_>, &[f32], &mut [u8], &mut [f32]) -> Result<(), M>,
    {
        check_len("q_a_norm", w.q_a_norm, self.q_rank)?;
        check_len("kv_a_norm", w.kv_a_norm, self.latent)?;
        check_len("mla low scratch", &scratch.low, self.q_rank)?;
        check_len("mla q scratch", &scratch.q, self.heads * self.key_dim)?;
        check_len("mla kv scratch", &scratch.kv_raw, self.latent)?;
        check_len("q_resid_out", q_resid_out, self.q_rank)?;
        check_len("q_absorbed_out", q_absorbed_out, self.heads * self.latent)?;
        check_len("latent_out", latent_out, self.latent)?;

        mat_vec_fn(w.q_a, x, xq_scratch, &mut scratch.low)?;
        norm(&scratch.low, w.q_a_norm, self.rms_eps, q_resid_out)?;

        mat_vec_fn(w.q_b, q_resid_out, xq_scratch, &mut scratch.q)?;
        w.k_b
            .check_shape(self.heads * self.latent, self.key_dim)
            .map_err(MlaError::from)?;
        for (h, (qh, ah)) in scratch
            .q
            .chunks_exact(self.key_dim)
            .zip(q_absorbed_out.chunks_exact_mut(self.latent))
            .enumerate()
        {
            let head_mat = w
                .k_b
                .rows(h * self.latent, self.latent, self.key_dim)
                .map_err(MlaError::from)?;
            mat_vec_fn(head_mat, qh, xq_scratch, ah)?;
        }

        mat_vec_fn(w.kv_a, x, xq_scratch, &mut scratch.kv_raw)?;
        norm(&scratch.kv_raw, w.kv_a_norm, self.rms_eps, latent_out)?;
        Ok(())
    }

    /// One token's projections from the layer's normed input `x` (`[hidden]`).
    pub fn project(&self, w: &MlaWeights<'_>, x: &[f32]) -> Result<MlaProjection, MlaError> {
        let max_cols = x.len().max(self.q_rank).max(self.key_dim);
        let xq_len = crate::ggml_dot::max_activation_scratch_bytes(max_cols).unwrap_or(0);
        let mut xq_scratch = vec![0_u8; xq_len];
        let mut scratch = MlaProjectScratch::new(self);
        let mut q_resid = vec![0.0; self.q_rank];
        let mut q_absorbed = vec![0.0; self.heads * self.latent];
        let mut latent = vec![0.0; self.latent];
        self.project_into_with_ops::<_, MlaError, _>(
            w,
            x,
            &mut xq_scratch,
            &mut scratch,
            &mut q_resid,
            &mut q_absorbed,
            &mut latent,
            |m, xin, xq, dst| m.mat_vec_with_scratch(xin, xq, dst),
        )?;
        Ok(MlaProjection {
            q_resid,
            q: scratch.q,
            q_absorbed,
            latent,
        })
    }

    /// Zero-allocation variant of [`Self::attend`] using pre-allocated [`MlaAttendScratch`].
    pub fn attend_with_scratch(
        &self,
        queries: &[f32],
        cache: &[u16],
        attends: &[bool],
        threads: NonZeroUsize,
        scratch: &mut MlaAttendScratch,
        out: &mut [f32],
    ) -> Result<(), MlaError> {
        let row = self.heads * self.latent;
        if queries.is_empty() || !queries.len().is_multiple_of(row) {
            return Err(MlaError::NotRows {
                name: "queries",
                row,
                actual: queries.len(),
            });
        }
        if cache.is_empty() || !cache.len().is_multiple_of(self.latent) {
            return Err(MlaError::NotRows {
                name: "cache",
                row: self.latent,
                actual: cache.len(),
            });
        }
        check_len("mla split part scratch", &scratch.part, self.latent)?;
        check_len(
            "mla tile rows scratch",
            &scratch.tile.rows,
            FA_TILE * self.latent,
        )?;
        let n = queries.len() / row;
        let cells = cache.len() / self.latent;
        check_len("attends", attends, n.saturating_mul(cells))?;
        check_len("attention out", out, queries.len())?;
        let scale = self.kq_scale();
        let rows = queries.chunks_exact(self.latent);
        let outs = out.chunks_exact_mut(self.latent);
        if n == 1 && cells >= FA_SPLIT_KV_CELLS {
            let chunk = cells.div_ceil(threads.get());
            for (q, o) in rows.zip(outs) {
                split_kv(q, cache, attends, scale, chunk, &mut scratch.part, o)?;
            }
            return Ok(());
        }
        if n < FA_TILE {
            for (i, (q, o)) in rows.zip(outs).enumerate() {
                let seen = &attends[i / self.heads * cells..][..cells];
                let (_, sum) = accumulate(q, cache, seen, scale, o)?;
                divide(o, sum);
            }
            return Ok(());
        }
        for (i, (q, o)) in rows.zip(outs).enumerate() {
            let seen = &attends[i / self.heads * cells..][..cells];
            scratch.tile.attend(q, cache, seen, scale, o)?;
        }
        Ok(())
    }

    /// Flash attention of one sequence's `queries` (`[n][heads][latent]`, absorbed) over the F16
    /// latent cache `cache` (`[cells][latent]`): the whole cache view the fork's attention gets
    /// for the call, its `n_kv` cells, unused ones included, a cell's index being its place in
    /// the view. `attends[i * cells + c]` says whether query `i` sees cell `c` (the selection
    /// mask: 0 where true, `-inf` where false). `threads` is the fork's thread count for the op.
    /// `out` is `[n][heads][latent]`.
    ///
    /// The path is the fork's for one stream: fewer than [`FA_TILE`] queries run one at a time in
    /// cell order with an online softmax, [`FA_TILE`] or more run tiled, and one query over
    /// [`FA_SPLIT_KV_CELLS`] cells or more runs split over `threads` chunks of cells. Only the
    /// split path depends on `threads`.
    pub fn attend(
        &self,
        queries: &[f32],
        cache: &[u16],
        attends: &[bool],
        threads: NonZeroUsize,
        out: &mut [f32],
    ) -> Result<(), MlaError> {
        let mut scratch = MlaAttendScratch::new(self);
        self.attend_with_scratch(queries, cache, attends, threads, &mut scratch, out)
    }

    /// Zero-allocation variant of [`Self::output`] using caller-supplied activation quantization
    /// scratch `xq_scratch` and customizable `mat_vec_fn` dispatch.
    pub fn output_with_ops<M, E, F>(
        &self,
        w: &MlaWeights<'_>,
        attn: &[f32],
        xq_scratch: &mut [u8],
        values: &mut [f32],
        out: &mut [f32],
        mut mat_vec_fn: F,
    ) -> Result<(), E>
    where
        E: From<MlaError> + From<M>,
        F: FnMut(DotMatrix<'_>, &[f32], &mut [u8], &mut [f32]) -> Result<(), M>,
    {
        check_len("attention rows", attn, self.heads * self.latent)?;
        check_len("values", values, self.heads * self.value_dim)?;
        w.v_b
            .check_shape(self.heads * self.value_dim, self.latent)
            .map_err(MlaError::from)?;
        for (h, (ah, vh)) in attn
            .chunks_exact(self.latent)
            .zip(values.chunks_exact_mut(self.value_dim))
            .enumerate()
        {
            let head_mat = w
                .v_b
                .rows(h * self.value_dim, self.value_dim, self.latent)
                .map_err(MlaError::from)?;
            mat_vec_fn(head_mat, ah, xq_scratch, vh)?;
        }
        mat_vec_fn(w.out, values, xq_scratch, out)?;
        Ok(())
    }

    /// One token's output from its attention rows `attn` (`[heads][latent]`): each head through
    /// its `v_b` block, then `o_proj` into `out` (`[hidden]`). `values` receives the heads'
    /// values (`[heads][value_dim]`), the input of `o_proj`.
    pub fn output(
        &self,
        w: &MlaWeights<'_>,
        attn: &[f32],
        values: &mut [f32],
        out: &mut [f32],
    ) -> Result<(), MlaError> {
        let max_cols = self.latent.max(self.heads * self.value_dim);
        let xq_len = crate::ggml_dot::max_activation_scratch_bytes(max_cols).unwrap_or(0);
        let mut xq_scratch = vec![0_u8; xq_len];
        self.output_with_ops(w, attn, &mut xq_scratch, values, out, |m, xin, xq, dst| {
            m.mat_vec_with_scratch(xin, xq, dst)
        })
    }
}

/// The cache row of a latent: each value rounded to F16 (nearest, ties to even), as the fork's
/// `set_rows` into its F16 cache does.
pub fn latent_to_cache(latent: &[f32], row: &mut [u16]) -> Result<(), MlaError> {
    check_len("cache row", row, latent.len())?;
    for (r, &v) in row.iter_mut().zip(latent) {
        *r = f32_to_f16(v);
    }
    Ok(())
}

/// `ggml_rms_norm` then `ggml_mul` by `weight`: two ops, two roundings.
fn norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<(), MlaError> {
    rms_norm(x, eps, out)?;
    for (o, &w) in out.iter_mut().zip(weight) {
        *o *= w;
    }
    Ok(())
}

/// One query head over the cache in cell order (`ggml_compute_forward_flash_attn_ext_f16_heads`;
/// the one-head path rounds the same), without the final division: `acc` receives the weighted
/// value sum, and the running maximum and weight sum are returned. For each seen cell: the score
/// `dot * scale + 0` (the mask value of a seen cell; fused or not, the same bits), then either a new
/// maximum (`ms = expf(old - new)` scales the accumulator, `vs = 1`) or `vs = expf(s - max)`; the
/// value row is added as `acc = v * vs + acc` (`fmla`) and the sum as `S = S * ms + vs` (GCC's
/// `fmadd`).
fn accumulate(
    q: &[f32],
    cache: &[u16],
    seen: &[bool],
    scale: f32,
    acc: &mut [f32],
) -> Result<(f32, f32), MlaError> {
    let d = q.len();
    acc.fill(0.0);
    let mut sum = 0.0_f32;
    let mut max = f32::NEG_INFINITY;
    for (k, _) in cache.chunks_exact(d).zip(seen).filter(|&(_, &s)| s) {
        let s = vec_dot_f16_f32(k, q)? * scale + 0.0;
        let (ms, vs) = if s > max {
            let old = max;
            max = s;
            let ms = (old - max).exp();
            for o in acc.iter_mut() {
                *o *= ms;
            }
            (ms, 1.0)
        } else {
            (1.0, (s - max).exp())
        };
        for (o, &v) in acc.iter_mut().zip(k) {
            *o = f16_to_f32(v).mul_add(vs, *o);
        }
        sum = sum.mul_add(ms, vs);
    }
    Ok((max, sum))
}

/// The end of every path: `out *= 1 / sum`, or by 0 when nothing was seen.
fn divide(out: &mut [f32], sum: f32) {
    let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
    for o in out.iter_mut() {
        *o *= inv;
    }
}

/// One query head through ggml's split-KV path (`ggml_flash_attn_ext_reduce_partials`): the
/// cells in chunks of `chunk` from cell 0, each [`accumulate`]d on its own, then merged in chunk
/// order, skipping chunks that saw nothing: `new = fmaxf(max, chunk max)`, `old = expf(max -
/// new)`, `fresh = expf(chunk max - new)`, `acc = acc * old + (part * fresh)` and the same for the
/// sum, the product with `old` fused (GCC's `fmadd` and `fmla`). Then [`divide`].
fn split_kv(
    q: &[f32],
    cache: &[u16],
    seen: &[bool],
    scale: f32,
    chunk: usize,
    part: &mut [f32],
    out: &mut [f32],
) -> Result<(), MlaError> {
    let d = q.len();
    out.fill(0.0);
    let mut sum = 0.0_f32;
    let mut max = f32::NEG_INFINITY;
    for (cells, seen) in cache.chunks(chunk * d).zip(seen.chunks(chunk)) {
        let (part_max, part_sum) = accumulate(q, cells, seen, scale, part)?;
        if part_sum == 0.0 {
            continue;
        }
        let new = max.max(part_max);
        let old = (max - new).exp();
        let fresh = (part_max - new).exp();
        for (o, &p) in out.iter_mut().zip(part.iter()) {
            *o = o.mul_add(old, p * fresh);
        }
        sum = sum.mul_add(old, part_sum * fresh);
        max = new;
    }
    divide(out, sum);
    Ok(())
}

/// Scratch rows of the tiled path for one query: the tile's scores and its latent rows widened
/// to `f32` (keys and values are the same rows).
#[derive(Debug, Clone)]
struct Tile {
    kq: [f32; FA_TILE],
    rows: Vec<f32>,
}

impl Tile {
    fn new(latent: usize) -> Self {
        Self {
            kq: [0.0; FA_TILE],
            rows: vec![0.0; FA_TILE * latent],
        }
    }

    /// One query head through ggml's tiled CPU flash attention
    /// (`ggml_compute_forward_flash_attn_ext_tiled`), cells in tiles of [`FA_TILE`] from cell 0.
    /// Per tile: each score is a chain of fused multiply-adds over the latent channels from 0
    /// (`simd_gemm`), scaled, padded with `-inf` past the last cell and added to the mask; a tile
    /// that this query does not see is skipped (ggml skips a tile no query of its query tile sees
    /// and otherwise adds the tile's rows with weight 0, which changes nothing unless the
    /// accumulator holds -0). Otherwise the new maximum `max(old, tile max)` rescales the
    /// accumulator and the sum by `expf(old - new)` when it grew, [`soft_max_f32`] over the whole
    /// tile adds its `f64` sum to the `f32` sum (rounded once), and each accumulator channel takes
    /// a chain of fused multiply-adds over the tile's 64 weights (`simd_gemm`; the weights of
    /// unseen and padding cells are 0). The end is the row path's: scale by `1 / S`.
    fn attend(
        &mut self,
        q: &[f32],
        cache: &[u16],
        seen: &[bool],
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), MlaError> {
        let d = q.len();
        out.fill(0.0);
        // ggml zeroes its value tile once per query tile; a partial cache tile leaves the rows past
        // its end as the previous tile left them, weighted by 0.
        self.rows.fill(0.0);
        let mut sum = 0.0_f32;
        let mut max = f32::NEG_INFINITY;
        for (cells, seen) in cache.chunks(FA_TILE * d).zip(seen.chunks(FA_TILE)) {
            if !seen.iter().any(|&s| s) {
                continue;
            }
            for (r, &v) in self.rows.iter_mut().zip(cells) {
                *r = f16_to_f32(v);
            }
            for (c, kq) in self.kq.iter_mut().enumerate() {
                *kq = match seen.get(c) {
                    Some(&s) => {
                        let key = &self.rows[c * d..(c + 1) * d];
                        let dot = key
                            .iter()
                            .zip(q)
                            .fold(0.0_f32, |acc, (&k, &x)| k.mul_add(x, acc));
                        dot * scale + if s { 0.0 } else { f32::NEG_INFINITY }
                    }
                    None => f32::NEG_INFINITY,
                };
            }
            let tile_max = self
                .kq
                .iter()
                .fold(f32::NEG_INFINITY, |m, &x| if x < m { m } else { x });
            if tile_max == f32::NEG_INFINITY {
                continue;
            }
            let new = max.max(tile_max);
            if new > max {
                let ms = (max - new).exp();
                for o in out.iter_mut() {
                    *o *= ms;
                }
                sum *= ms;
            }
            max = new;
            let scores = self.kq;
            let tile_sum = soft_max_f32(&scores, max, &mut self.kq)?;
            sum = (f64::from(sum) + tile_sum) as f32;
            for (j, o) in out.iter_mut().enumerate() {
                let mut acc = *o;
                for (c, &p) in self.kq.iter().enumerate() {
                    acc = self.rows[c * d + j].mul_add(p, acc);
                }
                *o = acc;
            }
        }
        divide(out, sum);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE: NonZeroUsize = NonZeroUsize::MIN;

    fn spec() -> Result<MlaSpec, MlaError> {
        MlaSpec::new(2, 4, 64, 16, 8, 1e-6)
    }

    /// A built latent row: deterministic values in [-2, 2).
    fn row(seed: usize, latent: usize) -> Vec<u16> {
        (0..latent)
            .map(|d| {
                let x = ((seed * 131 + d * 17) % 97) as f32 / 24.25 - 2.0;
                f32_to_f16(x)
            })
            .collect()
    }

    /// On the one-query-at-a-time path, the same latent rows at other cells give the same bits:
    /// `attend` has no position input. (The tiled and split paths round by tile and chunk, so
    /// moving rows across those boundaries changes the rounding, as in the fork. That the
    /// projections take no position is shown by the fixture test: the fork's queries and latents
    /// at every position match projections computed from the layer input alone.)
    #[test]
    fn moving_the_seen_rows_to_other_cells_keeps_every_bit() -> Result<(), MlaError> {
        let s = spec()?;
        let (latent, cells) = (s.latent(), 40);
        let queries: Vec<f32> = (0..s.heads() * latent)
            .map(|i| (i % 13) as f32 / 6.5 - 1.0)
            .collect();
        let run = |first: usize| {
            let mut cache = vec![0_u16; cells * latent];
            let mut attends = vec![false; cells];
            for (j, a) in attends.iter_mut().skip(first).take(5).enumerate() {
                cache[(first + j) * latent..][..latent].copy_from_slice(&row(j, latent));
                *a = true;
            }
            let mut out = vec![0.0; queries.len()];
            s.attend(&queries, &cache, &attends, ONE, &mut out)?;
            Ok::<_, MlaError>(out)
        };
        let at_start = run(0)?;
        assert!(at_start.iter().any(|&v| v != 0.0));
        for first in [1, 7, 30] {
            let moved = run(first)?;
            assert_eq!(
                at_start.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                moved.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "rows moved to cell {first}"
            );
        }
        Ok(())
    }

    #[test]
    fn a_query_that_sees_nothing_gives_zeros() -> Result<(), MlaError> {
        let s = spec()?;
        let latent = s.latent();
        let queries = vec![1.0; s.heads() * latent];
        let cache = row(3, latent).repeat(4);
        let mut out = vec![7.0; queries.len()];
        s.attend(&queries, &cache, &[false; 4], ONE, &mut out)?;
        assert!(out.iter().all(|&v| v.to_bits() == 0));
        Ok(())
    }

    /// A Q8_0 matrix of `rows` rows of `cols` built values.
    fn q8_matrix(seed: usize, rows: usize, cols: usize) -> Result<Vec<u8>, MlaError> {
        use crate::ggml_dot::{ActivationFormat, quantize_activation_row};
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| ((seed * 7919 + i * 31) % 211) as f32 / 105.5 - 1.0)
            .collect();
        let mut out = vec![0_u8; ActivationFormat::Q8_0.row_bytes(cols)? * rows];
        let row_bytes = out.len() / rows;
        for (xr, or) in x.chunks_exact(cols).zip(out.chunks_exact_mut(row_bytes)) {
            quantize_activation_row(ActivationFormat::Q8_0, xr, or)?;
        }
        Ok(out)
    }

    /// With every width distinct, `k_b` and `v_b` are cut per head as the GGUF stacks them: head
    /// `h` of `k_b` is its `latent` rows of `key_dim` from row `h * latent`, head `h` of `v_b` its
    /// `value_dim` rows of `latent` from row `h * value_dim`.
    #[test]
    fn per_head_blocks_follow_the_gguf_layout() -> Result<(), MlaError> {
        use crate::ggml_dot::DotWeight;
        let (heads, hidden, q_rank, latent, key, value) = (3, 96, 32, 64, 160, 128);
        let s = MlaSpec::new(heads, q_rank, latent, key, value, 1e-6)?;
        let q_a = q8_matrix(1, q_rank, hidden)?;
        let q_b = q8_matrix(2, heads * key, q_rank)?;
        let kv_a = q8_matrix(3, latent, hidden)?;
        let k_heads: Vec<Vec<u8>> = (0..heads)
            .map(|h| q8_matrix(10 + h, latent, key))
            .collect::<Result<_, _>>()?;
        let v_heads: Vec<Vec<u8>> = (0..heads)
            .map(|h| q8_matrix(20 + h, value, latent))
            .collect::<Result<_, _>>()?;
        let out_w = q8_matrix(4, hidden, heads * value)?;
        let (k_b, v_b) = (k_heads.concat(), v_heads.concat());
        let norm_q = vec![1.0; q_rank];
        let norm_kv = vec![1.0; latent];
        fn m(d: &[u8]) -> DotMatrix<'_> {
            DotMatrix::new(DotWeight::Q8_0, d)
        }
        let w = MlaWeights {
            q_a: m(&q_a),
            q_a_norm: &norm_q,
            q_b: m(&q_b),
            kv_a: m(&kv_a),
            kv_a_norm: &norm_kv,
            k_b: m(&k_b),
            v_b: m(&v_b),
            out: m(&out_w),
        };
        let x: Vec<f32> = (0..hidden).map(|i| (i % 17) as f32 / 8.5 - 1.0).collect();
        let p = s.project(&w, &x)?;
        for (h, kh) in k_heads.iter().enumerate() {
            let mut want = vec![0.0; latent];
            DotMatrix::new(DotWeight::Q8_0, kh).mat_vec(&p.q[h * key..(h + 1) * key], &mut want)?;
            assert_eq!(
                p.q_absorbed[h * latent..(h + 1) * latent],
                want[..],
                "k_b head {h}"
            );
        }
        let attn: Vec<f32> = (0..heads * latent)
            .map(|i| (i % 23) as f32 / 11.5 - 1.0)
            .collect();
        let mut values = vec![0.0; heads * value];
        let mut out = vec![0.0; hidden];
        s.output(&w, &attn, &mut values, &mut out)?;
        for (h, vh) in v_heads.iter().enumerate() {
            let mut want = vec![0.0; value];
            DotMatrix::new(DotWeight::Q8_0, vh)
                .mat_vec(&attn[h * latent..(h + 1) * latent], &mut want)?;
            assert_eq!(values[h * value..(h + 1) * value], want[..], "v_b head {h}");
        }
        Ok(())
    }

    #[test]
    fn spec_refuses_a_latent_that_is_not_whole_dot_chunks() {
        assert_eq!(
            MlaSpec::new(2, 4, 48, 16, 8, 1e-6),
            Err(MlaError::InvalidSpec(
                "latent width is not a positive multiple of the F16 dot chunk"
            ))
        );
        assert!(MlaSpec::new(2, 4, 64, 16, 8, 0.0).is_err());
        assert!(MlaSpec::new(0, 4, 64, 16, 8, 1e-6).is_err());
    }

    #[test]
    fn attend_checks_its_lengths() -> Result<(), MlaError> {
        let s = spec()?;
        let latent = s.latent();
        let queries = vec![0.5; s.heads() * latent];
        let cache = vec![0_u16; 3 * latent];
        let mut out = vec![0.0; queries.len()];
        assert!(matches!(
            s.attend(&queries, &cache, &[true; 2], ONE, &mut out),
            Err(MlaError::Length {
                name: "attends",
                ..
            })
        ));
        assert!(matches!(
            s.attend(&queries[1..], &cache, &[true; 3], ONE, &mut out),
            Err(MlaError::NotRows {
                name: "queries",
                ..
            })
        ));
        assert!(matches!(
            s.attend(&queries, &cache[1..], &[true; 3], ONE, &mut out),
            Err(MlaError::NotRows { name: "cache", .. })
        ));
        Ok(())
    }
}
