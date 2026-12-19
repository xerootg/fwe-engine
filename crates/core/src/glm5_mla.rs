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
//!    `1 / sqrt(key_dim)`. This is ggml's CPU `flash_attn_ext` with an F32 query and an F16 cache:
//!    one query at a time with an online softmax ([`attend`]'s row path), or, once a call holds
//!    [`FA_TILE`] queries or more, the tiled path that the fork's CPU build takes then.
//! 3. [`MlaSpec::output`]: each head's attention output through its `v_b` block, then `o_proj`.
//!
//! The fork absorbs `k_b` into the query and applies `v_b` after the attention, where the model
//! code expands `kv_b` per head first; the math is the same, the rounding is not, and fwe follows
//! the fork. The norms are two ggml ops each (`rms_norm`, then `mul` by the weight) and round
//! twice. Where GCC fused a multiply into an add in the fork's build, the code says so and uses
//! `mul_add`.

use core::fmt;

use crate::ggml_dot::DotMatrix;
use crate::ggml_ops::{F16_DOT_CHUNK, OpError, rms_norm, soft_max_f32, vec_dot_f16_f32};
use crate::quant::{QuantError, f16_to_f32, f32_to_f16};

/// Queries and cache cells per tile of ggml's tiled CPU flash attention
/// (`GGML_FA_TILE_Q` = `GGML_FA_TILE_KV` = 64). A call with this many queries or more takes the
/// tiled path.
pub const FA_TILE: usize = 64;

/// From this many cache cells on, a call with a single query takes ggml's split-KV path, whose
/// rounding depends on the thread count. [`MlaSpec::attend`] refuses that case.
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
    /// One query over [`FA_SPLIT_KV_CELLS`] or more cells: the fork splits the cells over its
    /// threads there, and that path is not reproduced.
    SplitKv { cells: usize },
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
            Self::SplitKv { cells } => write!(
                f,
                "one query over {cells} cache cells takes the fork's split-KV path, which is not \
                 reproduced"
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
        let fits = [latent, key_dim, value_dim].iter().all(|&w| {
            heads
                .checked_mul(w)
                .is_some_and(|n| n.checked_mul(FA_TILE).is_some())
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

    /// The attention's score scale, `1 / sqrtf(key_dim)` as the fork computes it.
    #[must_use]
    pub fn kq_scale(&self) -> f32 {
        1.0 / (self.key_dim as f32).sqrt()
    }

    /// One token's projections from the layer's normed input `x` (`[hidden]`).
    pub fn project(&self, w: &MlaWeights<'_>, x: &[f32]) -> Result<MlaProjection, MlaError> {
        check_len("q_a_norm", w.q_a_norm, self.q_rank)?;
        check_len("kv_a_norm", w.kv_a_norm, self.latent)?;
        let mut low = vec![0.0; self.q_rank];
        w.q_a.mat_vec(x, &mut low)?;
        let mut q_resid = vec![0.0; self.q_rank];
        norm(&low, w.q_a_norm, self.rms_eps, &mut q_resid)?;

        let mut q = vec![0.0; self.heads * self.key_dim];
        w.q_b.mat_vec(&q_resid, &mut q)?;
        w.k_b.check_shape(self.heads * self.latent, self.key_dim)?;
        let mut q_absorbed = vec![0.0; self.heads * self.latent];
        for (h, (qh, ah)) in q
            .chunks_exact(self.key_dim)
            .zip(q_absorbed.chunks_exact_mut(self.latent))
            .enumerate()
        {
            w.k_b
                .rows(h * self.latent, self.latent, self.key_dim)?
                .mat_vec(qh, ah)?;
        }

        let mut kv = vec![0.0; self.latent];
        w.kv_a.mat_vec(x, &mut kv)?;
        let mut latent = vec![0.0; self.latent];
        norm(&kv, w.kv_a_norm, self.rms_eps, &mut latent)?;
        Ok(MlaProjection {
            q_resid,
            q,
            q_absorbed,
            latent,
        })
    }

    /// Flash attention of `queries` (`[n][heads][latent]`, absorbed) over the F16 latent cache
    /// `cache` (`[cells][latent]`, a cell's index is its place in the fork's cache view).
    /// `attends[i * cells + c]` says whether query `i` sees cell `c` (the selection mask: 0 where
    /// true, `-inf` where false). `out` is `[n][heads][latent]`.
    ///
    /// The path is the fork's: fewer than [`FA_TILE`] queries run one at a time in cell order with
    /// an online softmax; [`FA_TILE`] or more run tiled, [`FA_TILE`] cells per tile. One query
    /// over [`FA_SPLIT_KV_CELLS`] cells or more fails with [`MlaError::SplitKv`].
    pub fn attend(
        &self,
        queries: &[f32],
        cache: &[u16],
        attends: &[bool],
        out: &mut [f32],
    ) -> Result<(), MlaError> {
        let row = self.heads * self.latent;
        if queries.is_empty() || !queries.len().is_multiple_of(row) {
            return Err(MlaError::Length {
                name: "queries",
                expected: row,
                actual: queries.len(),
            });
        }
        if cache.is_empty() || !cache.len().is_multiple_of(self.latent) {
            return Err(MlaError::Length {
                name: "cache",
                expected: self.latent,
                actual: cache.len(),
            });
        }
        let n = queries.len() / row;
        let cells = cache.len() / self.latent;
        check_len("attends", attends, n.saturating_mul(cells))?;
        check_len("attention out", out, queries.len())?;
        if n == 1 && cells >= FA_SPLIT_KV_CELLS {
            return Err(MlaError::SplitKv { cells });
        }
        let scale = self.kq_scale();
        let rows = queries.chunks_exact(self.latent);
        let outs = out.chunks_exact_mut(self.latent);
        if n < FA_TILE {
            for (i, (q, o)) in rows.zip(outs).enumerate() {
                let seen = &attends[i / self.heads * cells..][..cells];
                attend_row(q, cache, seen, scale, o)?;
            }
            return Ok(());
        }
        // The tiled path walks the queries of one head together; every query's arithmetic is
        // its own, so the tiles' grouping of queries does not change the result.
        let mut tile = Tile::new(self.latent);
        for (i, (q, o)) in rows.zip(outs).enumerate() {
            let seen = &attends[i / self.heads * cells..][..cells];
            tile.attend(q, cache, seen, scale, o)?;
        }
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
        check_len("attention rows", attn, self.heads * self.latent)?;
        check_len("values", values, self.heads * self.value_dim)?;
        w.v_b
            .check_shape(self.heads * self.value_dim, self.latent)?;
        for (h, (ah, vh)) in attn
            .chunks_exact(self.latent)
            .zip(values.chunks_exact_mut(self.value_dim))
            .enumerate()
        {
            w.v_b
                .rows(h * self.value_dim, self.value_dim, self.latent)?
                .mat_vec(ah, vh)?;
        }
        w.out.mat_vec(values, out)?;
        Ok(())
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
/// the one-head path rounds the same). For each seen cell: the score `dot * scale + 0` (the mask
/// value of a seen cell; three ops, no fusion), then either a new maximum (`ms = expf(old - new)`
/// scales the accumulator, `vs = 1`) or `vs = expf(s - max)`; the value row is added as
/// `acc = v * vs + acc` (`fmla`) and the sum as `S = S * ms + vs` (GCC's `fmadd`). At the end
/// the accumulator is scaled by `1 / S` (0 when nothing was seen).
fn attend_row(
    q: &[f32],
    cache: &[u16],
    seen: &[bool],
    scale: f32,
    out: &mut [f32],
) -> Result<(), MlaError> {
    let d = q.len();
    out.fill(0.0);
    let mut sum = 0.0_f32;
    let mut max = f32::NEG_INFINITY;
    for (k, _) in cache.chunks_exact(d).zip(seen).filter(|&(_, &s)| s) {
        let s = vec_dot_f16_f32(k, q)? * scale + 0.0;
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
        for (o, &v) in out.iter_mut().zip(k) {
            *o = f16_to_f32(v).mul_add(vs, *o);
        }
        sum = sum.mul_add(ms, vs);
    }
    let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
    for o in out.iter_mut() {
        *o *= inv;
    }
    Ok(())
}

/// Scratch rows of the tiled path for one query: the tile's scores and its latent rows widened
/// to `f32` (keys and values are the same rows).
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
    /// with no seen cell is skipped. Otherwise the new maximum `max(old, tile max)` rescales the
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
                for (c, &p) in self.kq.iter().enumerate().take(cells.len() / d) {
                    acc = self.rows[c * d + j].mul_add(p, acc);
                }
                *o = acc;
            }
        }
        let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
        for o in out.iter_mut() {
            *o *= inv;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// The same latent rows at other cells give the same bits: nothing in the attention depends
    /// on where a row sits, so no rotation or position enters.
    #[test]
    fn attention_does_not_depend_on_cell_positions() -> Result<(), MlaError> {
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
            s.attend(&queries, &cache, &attends, &mut out)?;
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
        s.attend(&queries, &cache, &[false; 4], &mut out)?;
        assert!(out.iter().all(|&v| v.to_bits() == 0));
        Ok(())
    }

    #[test]
    fn one_query_over_the_split_threshold_is_refused() -> Result<(), MlaError> {
        let s = spec()?;
        let latent = s.latent();
        let queries = vec![0.5; s.heads() * latent];
        let cache = vec![0_u16; FA_SPLIT_KV_CELLS * latent];
        let attends = vec![true; FA_SPLIT_KV_CELLS];
        let mut out = vec![0.0; queries.len()];
        assert_eq!(
            s.attend(&queries, &cache, &attends, &mut out),
            Err(MlaError::SplitKv {
                cells: FA_SPLIT_KV_CELLS
            })
        );
        let two = queries.repeat(2);
        let mut out = vec![0.0; two.len()];
        let attends = vec![true; 2 * FA_SPLIT_KV_CELLS];
        s.attend(&two, &cache, &attends, &mut out)?;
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
            s.attend(&queries, &cache, &[true; 2], &mut out),
            Err(MlaError::Length {
                name: "attends",
                ..
            })
        ));
        assert!(matches!(
            s.attend(&queries[1..], &cache, &[true; 3], &mut out),
            Err(MlaError::Length {
                name: "queries",
                ..
            })
        ));
        assert!(matches!(
            s.attend(&queries, &cache[1..], &[true; 3], &mut out),
            Err(MlaError::Length { name: "cache", .. })
        ));
        Ok(())
    }
}
