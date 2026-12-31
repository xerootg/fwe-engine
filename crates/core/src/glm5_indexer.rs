//! GLM-5.3-Flash's k-pool indexer in the llama.cpp fork's CPU rounding
//! (`docs/spec/glm-5.3-flash/SPEC.md` §7.3 and §7.4): which cached tokens each query of a latent
//! attention layer attends to.
//!
//! One token through one layer, in four parts:
//!
//! 1. [`IndexerSpec::project`]: the indexer query heads `q_b q_resid` (from the attention's
//!    `q_resid`), the key `LayerNorm(k x)` (ggml's `norm`, then `mul` by the weight and `add` of
//!    the bias, three roundings), the pool gate `gate x`, and the head weights `proj x` scaled by
//!    `1 / sqrtf(head_dim * heads)`.
//! 2. [`KpoolIndexerCache::push`]: the key and gate join the cache as F16 (the fork's indexer
//!    cache has the attention cache's type, F16 by default, and fwe follows that default). Every
//!    [`IndexerSpec::pool`] tokens close a pool: per channel, a softmax over the members of
//!    `gate + ape` weights the members' keys, and their sum is the pool's key, kept as F16 too.
//!    The members of the open pool are carried to the next step.
//! 3. [`IndexerSpec::scores`]: per pool visible to the query at position `p` (the first
//!    `(p + 1) / pool` pools: a pool is visible once its last member is at or before the query),
//!    `sum_h w_h * max(q_h . K, 0)` over the heads in order, each step a fused multiply-add (GCC
//!    contracts the fork's `score += MAX(qk, 0) * w` into `fmadd`).
//! 4. [`IndexerSpec::select`]: every visible pool scored above `-inf` while they fit the budget,
//!    else the budget's worth of highest scores, each pool expanded to its members, plus the
//!    tail: the query's own pool from its first member up to the query (none when the query
//!    closes its pool). The tail is always selected, as GLM-5.3-Flash's config says. A query
//!    that closes its pool sees itself only if that pool is picked.
//!
//! The fork pools and scores a whole batch at once, but a pool's key depends only on its members
//! and a score only on the query and the pool, so pushing a batch and then scoring each query at
//! its position gives the same bits as one token at a time. The order of the picked pools does
//! not matter: the selection is a mask over the cache.
//!
//! Ties: when the budget cuts between equal scores, fwe picks the earlier pool. The fork's CPU
//! top-k (`std::partial_sort` on `score[a] > score[b]`) and its CUDA top-k leave that choice to
//! their implementations, so a reference is only valid where no cut falls on a tie;
//! [`Selection::cut_tied`] and the rig's tie detector report one. The fork's pools hold four
//! tokens; other pool sizes run, but only four is checked against it.
//!
//! A position is the token's index in its sequence, counted from the sequence's first cached
//! token (the fork's `pos - pos_min`), so pools start at the sequence's start.

use core::fmt;

use crate::elastic::{ElasticAllocError, ElasticAllocator as _, ElasticSlice};
use crate::ggml_dot::DotMatrix;
use crate::ggml_ops::{F32_DOT_STEP, OpError, norm, soft_max_f32, vec_dot_f32};
use crate::quant::{QuantError, f16_to_f32, f32_to_f16};

/// Why an indexer step could not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndexerError {
    /// The spec is not one the ops can run.
    InvalidSpec(&'static str),
    /// A slice has the wrong length.
    Length {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    /// A visible pool's score is NaN, which no ordering can rank (the fork's top-k is undefined
    /// on it).
    NanScore { pool: usize },
    /// The query position is not in the cache.
    Position { position: usize, tokens: usize },
    /// A weight matrix's size does not fit its shape, or an activation could not be quantized.
    Quant(QuantError),
    /// A ggml op refused its input.
    Op(OpError),
    /// Elastic backing allocation, commit, or shrink failed.
    Elastic(ElasticAllocError),
}

impl From<QuantError> for IndexerError {
    fn from(e: QuantError) -> Self {
        Self::Quant(e)
    }
}

impl From<OpError> for IndexerError {
    fn from(e: OpError) -> Self {
        Self::Op(e)
    }
}

impl From<ElasticAllocError> for IndexerError {
    fn from(e: ElasticAllocError) -> Self {
        Self::Elastic(e)
    }
}

impl fmt::Display for IndexerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpec(why) => write!(f, "invalid indexer spec: {why}"),
            Self::Length {
                name,
                expected,
                actual,
            } => write!(f, "{name}: expected {expected} values, got {actual}"),
            Self::NanScore { pool } => write!(f, "indexer score of pool {pool} is NaN"),
            Self::Position { position, tokens } => write!(
                f,
                "query position {position} is not among the cache's {tokens} tokens"
            ),
            Self::Quant(e) => write!(f, "indexer weight: {e}"),
            Self::Op(e) => write!(f, "indexer op: {e}"),
            Self::Elastic(e) => write!(f, "indexer storage: {e}"),
        }
    }
}

impl std::error::Error for IndexerError {}

fn check_len<T>(name: &'static str, slice: &[T], expected: usize) -> Result<(), IndexerError> {
    if slice.len() == expected {
        Ok(())
    } else {
        Err(IndexerError::Length {
            name,
            expected,
            actual: slice.len(),
        })
    }
}

/// Shape of a k-pool indexer: `heads` query heads of `head_dim`, pools of `pool` tokens, a budget
/// of `top_k` tokens (`top_k / pool` pools), and the epsilon of the key's LayerNorm.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexerSpec {
    heads: usize,
    head_dim: usize,
    pool: usize,
    pool_budget: usize,
    norm_eps: f32,
}

/// The weights of one layer's indexer, as the fork's GGUF stores them.
#[derive(Debug, Clone, Copy)]
pub struct IndexerWeights<'a> {
    /// `indexer.attn_q_b`: `heads * head_dim` rows of the attention's `q_rank`.
    pub q_b: DotMatrix<'a>,
    /// `indexer.attn_k`: `head_dim` rows of `hidden`.
    pub k: DotMatrix<'a>,
    /// `indexer.k_norm.weight`: `[head_dim]`.
    pub k_norm: &'a [f32],
    /// `indexer.k_norm.bias`: `[head_dim]`.
    pub k_norm_bias: &'a [f32],
    /// `indexer_compressor_gate`: `head_dim` rows of `hidden`.
    pub gate: DotMatrix<'a>,
    /// `indexer.proj` (F32): `heads` rows of `hidden`.
    pub proj: &'a [f32],
    /// `indexer_compressor_ape` (F32): `[pool][head_dim]`, added to the gates of a pool's
    /// members by their place in the pool.
    pub ape: &'a [f32],
}

/// One token's indexer projections ([`IndexerSpec::project`]).
#[derive(Debug, Clone, PartialEq)]
pub struct IndexerProjection {
    /// The query heads: `[heads][head_dim]`.
    pub q: Vec<f32>,
    /// The normed key: `[head_dim]`.
    pub key: Vec<f32>,
    /// The pool gate: `[head_dim]`.
    pub gate: Vec<f32>,
    /// The scaled head weights: `[heads]`.
    pub weights: Vec<f32>,
}

/// The pools one query attends to ([`IndexerSpec::select`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selection {
    pool: usize,
    pools: Vec<usize>,
    tail: core::ops::Range<usize>,
    cut_tied: bool,
}

impl Selection {
    /// The picked pools, ascending.
    #[must_use]
    pub fn pools(&self) -> &[usize] {
        &self.pools
    }

    /// `true` when the budget cut fell between equal scores. fwe then took the earlier pool; the
    /// fork's top-k leaves the choice to its implementation, so such a query is not comparable
    /// with the fork.
    #[must_use]
    pub const fn cut_tied(&self) -> bool {
        self.cut_tied
    }

    /// The tail: the query's own pool from its first member up to the query, attended whether or
    /// not any pool is picked (empty when the query is its pool's last member).
    #[must_use]
    pub fn tail(&self) -> core::ops::Range<usize> {
        self.tail.clone()
    }

    /// Every selected token position, ascending: each picked pool's members, then the tail.
    pub fn positions(&self) -> impl Iterator<Item = usize> + '_ {
        self.pools
            .iter()
            .flat_map(|&g| g * self.pool..(g + 1) * self.pool)
            .chain(self.tail.clone())
    }

    /// Sets `attends[p]` for every selected position `p` and clears the rest; `attends` covers at
    /// least every position up to the query's.
    pub fn mark(&self, attends: &mut [bool]) -> Result<(), IndexerError> {
        if attends.len() < self.tail.end {
            return Err(IndexerError::Length {
                name: "attends",
                expected: self.tail.end,
                actual: attends.len(),
            });
        }
        attends.fill(false);
        for p in self.positions() {
            attends[p] = true;
        }
        Ok(())
    }
}

impl IndexerSpec {
    /// Checks that the ops can run at this shape: every size positive, a head width that is a
    /// whole number of [`F32_DOT_STEP`]s (the score dot), a token budget that is a positive
    /// multiple of the pool size, and a finite positive LayerNorm epsilon.
    pub fn new(
        heads: usize,
        head_dim: usize,
        pool: usize,
        top_k: usize,
        norm_eps: f32,
    ) -> Result<Self, IndexerError> {
        if heads == 0 || pool == 0 {
            return Err(IndexerError::InvalidSpec("a size is zero"));
        }
        if head_dim == 0 || !head_dim.is_multiple_of(F32_DOT_STEP) {
            return Err(IndexerError::InvalidSpec(
                "head width is not a positive multiple of the f32 dot step",
            ));
        }
        if top_k == 0 || !top_k.is_multiple_of(pool) {
            return Err(IndexerError::InvalidSpec(
                "token budget is not a positive multiple of the pool size",
            ));
        }
        if !(norm_eps.is_finite() && norm_eps > 0.0) {
            return Err(IndexerError::InvalidSpec(
                "LayerNorm epsilon is not finite and positive",
            ));
        }
        let fits = heads
            .checked_mul(head_dim)
            .and_then(|n| n.checked_mul(core::mem::size_of::<f32>()))
            .is_some_and(|b| isize::try_from(b).is_ok())
            && head_dim
                .checked_mul(2)
                .and_then(|row| row.checked_mul(pool))
                .and_then(|n| n.checked_mul(core::mem::size_of::<f32>()))
                .is_some_and(|b| isize::try_from(b).is_ok());
        if !fits {
            return Err(IndexerError::InvalidSpec("head sizes overflow"));
        }
        Ok(Self {
            heads,
            head_dim,
            pool,
            pool_budget: top_k / pool,
            norm_eps,
        })
    }

    #[must_use]
    pub const fn heads(&self) -> usize {
        self.heads
    }

    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Tokens per pool.
    #[must_use]
    pub const fn pool(&self) -> usize {
        self.pool
    }

    /// Pools a query picks at most, besides its tail.
    #[must_use]
    pub const fn pool_budget(&self) -> usize {
        self.pool_budget
    }

    /// Token budget before appending the open-pool tail (`pool_budget * pool`).
    #[must_use]
    pub const fn top_k(&self) -> usize {
        self.pool_budget * self.pool
    }

    /// LayerNorm epsilon of the indexer key norm (`indexer.k_norm`).
    #[must_use]
    pub const fn norm_eps(&self) -> f32 {
        self.norm_eps
    }

    /// The head weights' scale, `1 / sqrtf(head_dim * heads)` as the fork computes it.
    #[must_use]
    pub fn weight_scale(&self) -> f32 {
        1.0 / ((self.head_dim * self.heads) as f32).sqrt()
    }

    /// Zero-allocation variant of [`Self::project`] writing into caller-owned slices with custom
    /// `mat_vec_fn` dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn project_into_with_ops<M, E, F>(
        &self,
        w: &IndexerWeights<'_>,
        x: &[f32],
        q_resid: &[f32],
        xq_scratch: &mut [u8],
        raw_key_scratch: &mut [f32],
        q_out: &mut [f32],
        key_out: &mut [f32],
        gate_out: &mut [f32],
        weights_out: &mut [f32],
        mut mat_vec_fn: F,
    ) -> Result<(), E>
    where
        E: From<IndexerError> + From<M>,
        F: FnMut(DotMatrix<'_>, &[f32], &mut [u8], &mut [f32]) -> Result<(), M>,
    {
        let d = self.head_dim;
        if x.is_empty() {
            return Err(IndexerError::from(OpError::Empty).into());
        }
        check_len("k_norm", w.k_norm, d)?;
        check_len("k_norm_bias", w.k_norm_bias, d)?;
        check_len("raw_key_scratch", raw_key_scratch, d)?;
        check_len("indexer q_out", q_out, self.heads * d)?;
        check_len("indexer key_out", key_out, d)?;
        check_len("indexer gate_out", gate_out, d)?;
        check_len("indexer weights_out", weights_out, self.heads)?;
        let proj_len = self
            .heads
            .checked_mul(x.len())
            .ok_or(IndexerError::InvalidSpec(
                "indexer projection size overflows",
            ))?;
        check_len("indexer proj", w.proj, proj_len)?;

        mat_vec_fn(w.q_b, q_resid, xq_scratch, q_out)?;
        mat_vec_fn(w.k, x, xq_scratch, raw_key_scratch)?;
        norm(raw_key_scratch, self.norm_eps, key_out).map_err(IndexerError::from)?;
        for ((k, &nw), &nb) in key_out.iter_mut().zip(w.k_norm).zip(w.k_norm_bias) {
            *k = *k * nw + nb;
        }
        mat_vec_fn(w.gate, x, xq_scratch, gate_out)?;

        // ggml_mul_mat of f32 rows, then ggml_scale (a plain multiply).
        let scale = self.weight_scale();
        for (o, row) in weights_out.iter_mut().zip(w.proj.chunks_exact(x.len())) {
            *o = vec_dot_f32(row, x).map_err(IndexerError::from)? * scale;
        }
        Ok(())
    }

    /// One token's projections from the layer's normed input `x` (`[hidden]`) and the
    /// attention's `q_resid`.
    pub fn project(
        &self,
        w: &IndexerWeights<'_>,
        x: &[f32],
        q_resid: &[f32],
    ) -> Result<IndexerProjection, IndexerError> {
        let d = self.head_dim;
        let max_cols = x.len().max(q_resid.len());
        let xq_len = crate::ggml_dot::max_activation_scratch_bytes(max_cols).unwrap_or(0);
        let mut xq_scratch = vec![0_u8; xq_len];
        let mut raw = vec![0.0; d];
        let mut q = vec![0.0; self.heads * d];
        let mut key = vec![0.0; d];
        let mut gate = vec![0.0; d];
        let mut weights = vec![0.0; self.heads];
        self.project_into_with_ops::<_, IndexerError, _>(
            w,
            x,
            q_resid,
            &mut xq_scratch,
            &mut raw,
            &mut q,
            &mut key,
            &mut gate,
            &mut weights,
            |m, xin, xq, dst| m.mat_vec_with_scratch(xin, xq, dst),
        )?;
        Ok(IndexerProjection {
            q,
            key,
            gate,
            weights,
        })
    }

    /// Pools visible to a query at `position`: those whose last member is at or before it.
    #[must_use]
    pub const fn visible_pools(&self, position: usize) -> usize {
        // (position + 1) / pool, without overflow at usize::MAX.
        position / self.pool + (position % self.pool == self.pool - 1) as usize
    }

    /// Checks that `cache` has this shape and holds the query at `position`, and returns the
    /// query's visible pools.
    fn visible(&self, cache: &KpoolIndexerCache, position: usize) -> Result<usize, IndexerError> {
        cache.check(self)?;
        if position >= cache.tokens() {
            return Err(IndexerError::Position {
                position,
                tokens: cache.tokens(),
            });
        }
        Ok(self.visible_pools(position))
    }

    /// Zero-allocation variant of [`Self::scores`] using caller-owned `key_scratch` (`[head_dim]`).
    pub fn scores_with_scratch(
        &self,
        cache: &KpoolIndexerCache,
        position: usize,
        q: &[f32],
        weights: &[f32],
        key_scratch: &mut [f32],
        out: &mut [f32],
    ) -> Result<(), IndexerError> {
        let d = self.head_dim;
        check_len("indexer q", q, self.heads * d)?;
        check_len("indexer weights", weights, self.heads)?;
        check_len("indexer key_scratch", key_scratch, d)?;
        let visible = self.visible(cache, position)?;
        check_len("scores", out, visible)?;
        for (o, pooled) in out
            .iter_mut()
            .zip(cache.pooled.as_slice().chunks_exact(d).take(visible))
        {
            for (k, &h) in key_scratch.iter_mut().zip(pooled) {
                *k = f16_to_f32(h);
            }
            let mut score = 0.0_f32;
            for (qh, &wh) in q.chunks_exact(d).zip(weights) {
                let qk = vec_dot_f32(qh, key_scratch)?;
                // MAX(qk, 0.0f): `fcsel` on qk > 0, so -0 and NaN become +0.
                let relu = if qk > 0.0 { qk } else { 0.0 };
                score = relu.mul_add(wh, score);
            }
            *o = score + 0.0;
        }
        Ok(())
    }

    /// The scores of the pools visible to the query at `position` (already in `cache`; `q`:
    /// `[heads][head_dim]`, `weights`: `[heads]`), into `out` (`[visible_pools(position)]`):
    /// ggml's CPU `lightning_indexer`, per pool `score = max(q_h . K, 0) * w_h + score` fused,
    /// over the heads in order from 0, then the mask's `+ 0`.
    pub fn scores(
        &self,
        cache: &KpoolIndexerCache,
        position: usize,
        q: &[f32],
        weights: &[f32],
        out: &mut [f32],
    ) -> Result<(), IndexerError> {
        let mut key = vec![0.0; self.head_dim];
        self.scores_with_scratch(cache, position, q, weights, &mut key, out)
    }

    /// Zero-allocation selection + mask fill for the query at `position`: selects up to
    /// [`Self::pool_budget`] finite pools into `pool_scratch` (`len >= visible_pools(position)`),
    /// writes `attends` (`len >= position + 1`) with `true` at every selected pool cell and tail
    /// cell and `false` elsewhere, and returns `cut_tied`.
    pub fn select_and_mark(
        &self,
        cache: &KpoolIndexerCache,
        position: usize,
        scores: &[f32],
        pool_scratch: &mut [usize],
        attends: &mut [bool],
    ) -> Result<bool, IndexerError> {
        let visible = self.visible(cache, position)?;
        check_len("scores", scores, visible)?;
        if pool_scratch.len() < visible {
            return Err(IndexerError::Length {
                name: "pool_scratch",
                expected: visible,
                actual: pool_scratch.len(),
            });
        }
        let tail = visible * self.pool..position + 1;
        if attends.len() < tail.end {
            return Err(IndexerError::Length {
                name: "attends",
                expected: tail.end,
                actual: attends.len(),
            });
        }
        if let Some(pool) = scores.iter().position(|s| s.is_nan()) {
            return Err(IndexerError::NanScore { pool });
        }
        let mut count = 0usize;
        for (g, &s) in scores.iter().enumerate() {
            if s > f32::NEG_INFINITY {
                pool_scratch[count] = g;
                count += 1;
            }
        }
        let mut cut_tied = false;
        let active = &mut pool_scratch[..count];
        let picked = if active.len() > self.pool_budget {
            active.select_nth_unstable_by(self.pool_budget - 1, |&a, &b| {
                scores[b]
                    .partial_cmp(&scores[a])
                    .unwrap_or(core::cmp::Ordering::Equal)
                    .then_with(|| a.cmp(&b))
            });
            let last = scores[active[self.pool_budget - 1]];
            cut_tied = active[self.pool_budget..]
                .iter()
                .any(|&g| scores[g] == last);
            &active[..self.pool_budget]
        } else {
            &active[..]
        };

        attends.fill(false);
        for &g in picked {
            let start = g * self.pool;
            for cell in &mut attends[start..start + self.pool] {
                *cell = true;
            }
        }
        for cell in &mut attends[tail] {
            *cell = true;
        }
        Ok(cut_tied)
    }

    /// The selection of the query at `position` (already in `cache`) from its pool `scores`
    /// ([`Self::scores`]). A pool whose score is `-inf` is never picked (the fork's mask drops
    /// it); a NaN score is refused. Past the budget the highest scores win, the earlier pool on
    /// equal scores ([`Selection::cut_tied`] says when that rule decided the cut).
    pub fn select(
        &self,
        cache: &KpoolIndexerCache,
        position: usize,
        scores: &[f32],
    ) -> Result<Selection, IndexerError> {
        let visible = self.visible(cache, position)?;
        check_len("scores", scores, visible)?;
        if let Some(pool) = scores.iter().position(|s| s.is_nan()) {
            return Err(IndexerError::NanScore { pool });
        }
        let mut pools: Vec<usize> = (0..scores.len())
            .filter(|&g| scores[g] > f32::NEG_INFINITY)
            .collect();
        let mut cut_tied = false;
        if pools.len() > self.pool_budget {
            pools.select_nth_unstable_by(self.pool_budget - 1, |&a, &b| {
                // No NaN is left, so `partial_cmp` is total here; -0 and +0 are equal.
                scores[b]
                    .partial_cmp(&scores[a])
                    .unwrap_or(core::cmp::Ordering::Equal)
                    .then_with(|| a.cmp(&b))
            });
            // The lowest picked score against the highest left out.
            let last = scores[pools[self.pool_budget - 1]];
            cut_tied = pools[self.pool_budget..].iter().any(|&g| scores[g] == last);
            pools.truncate(self.pool_budget);
            pools.sort_unstable();
        }
        Ok(Selection {
            pool: self.pool,
            pools,
            tail: visible * self.pool..position + 1,
            cut_tied,
        })
    }
}

/// One sequence's indexer cache for one layer: the pooled key of every closed pool and the key
/// and gate rows of the open pool's members, all F16 as in the fork's indexer cache at its
/// default type.
///
/// The closed-pool keys live on elastic backing: an allocator decides whether the whole
/// reserved span is committed up front (the eager default) or committed per closed pool
/// through [`Self::reserve_tokens`]. The open pool is tiny (bounded by one pool's rows)
/// and stays a plain `Vec`.
#[derive(Debug)]
pub struct KpoolIndexerCache {
    head_dim: usize,
    pool: usize,
    /// `[members][key | gate]` of the open pool, fewer than `pool` rows.
    open: Vec<u16>,
    /// `[pools][head_dim]` committed closed-pool keys.
    pooled: Box<dyn ElasticSlice<u16>>,
    /// Closed pools whose keys are written in `pooled`.
    closed_pools: usize,
}

impl KpoolIndexerCache {
    /// An empty cache for `spec`'s shape whose closed-pool storage grows as pools close
    /// (the elastic heap commits only what is used). Pre-size with [`Self::with_capacity`]
    /// (or [`Self::with_allocator`]) on hot paths instead.
    pub fn new(spec: &IndexerSpec) -> Result<Self, IndexerError> {
        // An effectively unbounded closed-pool element ceiling: every commit is still
        // byte-overflow-checked, and nothing is allocated before the first pool closes.
        let pooled_cap = (isize::MAX as usize) / core::mem::size_of::<u16>();
        Ok(Self {
            head_dim: spec.head_dim,
            pool: spec.pool,
            open: Vec::new(),
            pooled: crate::elastic::ElasticHeapAllocator
                .alloc_u16(pooled_cap, 0)
                .map_err(|_| IndexerError::InvalidSpec("indexer pooled allocation failed"))?,
            closed_pools: 0,
        })
    }

    /// Pre-allocates `open` and `pooled` buffers for up to `max_tokens` tokens so [`Self::push_with_scratch`]
    /// and [`Self::restore_raw`] never reallocate on the hot path.
    pub fn with_capacity(spec: &IndexerSpec, max_tokens: usize) -> Result<Self, IndexerError> {
        Self::with_allocator(spec, max_tokens, &crate::elastic::EagerHeapAllocator)
    }

    /// Pre-allocates the indexer storage over `allocator`'s backing for up to `max_tokens`
    /// tokens: the whole closed-pool span is reserved, the allocator decides how much is
    /// committed now.
    pub fn with_allocator(
        spec: &IndexerSpec,
        max_tokens: usize,
        allocator: &dyn crate::elastic::ElasticAllocator,
    ) -> Result<Self, IndexerError> {
        let max_pools = max_tokens / spec.pool;
        let pooled_cap = max_pools
            .checked_mul(spec.head_dim)
            .filter(|&n| {
                n.checked_mul(core::mem::size_of::<u16>())
                    .is_some_and(|b| isize::try_from(b).is_ok())
            })
            .ok_or(IndexerError::InvalidSpec(
                "indexer pooled capacity overflows",
            ))?;
        Self::with_pooled_cap(spec, pooled_cap, allocator)
    }

    fn with_pooled_cap(
        spec: &IndexerSpec,
        pooled_cap: usize,
        allocator: &dyn crate::elastic::ElasticAllocator,
    ) -> Result<Self, IndexerError> {
        let open_cap = spec
            .pool
            .checked_mul(2)
            .and_then(|n| n.checked_mul(spec.head_dim))
            .filter(|&n| {
                n.checked_mul(core::mem::size_of::<u16>())
                    .is_some_and(|b| isize::try_from(b).is_ok())
            })
            .ok_or(IndexerError::InvalidSpec("indexer open capacity overflows"))?;
        Ok(Self {
            head_dim: spec.head_dim,
            pool: spec.pool,
            open: Vec::with_capacity(open_cap),
            pooled: allocator
                .alloc_u16(pooled_cap, 0)
                .map_err(IndexerError::Elastic)?,
            closed_pools: 0,
        })
    }

    /// Commits closed-pool storage for at least `target_tokens` tokens (one extra pool of
    /// headroom is never reserved; only closed pools consume pooled storage).
    pub fn reserve_tokens(&mut self, target_tokens: usize) -> Result<(), IndexerError> {
        let pools = target_tokens / self.pool;
        self.pooled
            .commit_to(pools.saturating_mul(self.head_dim))
            .map_err(IndexerError::Elastic)
    }

    /// Releases closed-pool storage past `keep_tokens`, never discarding the cache's
    /// active tokens.
    pub fn shrink_tokens(&mut self, keep_tokens: usize) -> Result<(), IndexerError> {
        let keep_pools = (keep_tokens.max(self.tokens()) / self.pool).max(self.closed_pools);
        self.pooled
            .shrink_to(keep_pools.saturating_mul(self.head_dim))
            .map_err(IndexerError::Elastic)
    }

    /// Bytes physically backing the closed-pool keys and the open pool right now.
    #[must_use]
    pub fn committed_bytes(&self) -> usize {
        self.pooled
            .committed_bytes()
            .saturating_add(self.open.len() * core::mem::size_of::<u16>())
    }

    /// Exact per-token byte cost of the closed-pool storage (`2 bytes * head_dim / pool`
    /// for the pooled keys; the open pool is bounded by one pool's rows and contributes a
    /// constant).
    #[must_use]
    pub const fn bytes_per_token(&self) -> usize {
        // `head_dim * 2 / pool` rounded up: the pooled keys are the only per-token storage.
        (self.head_dim * 2).div_ceil(self.pool)
    }

    /// Clears all open and pooled entries while preserving the reserved capacity (a
    /// zero-length shrink always succeeds).
    pub fn reset(&mut self) {
        self.open.clear();
        self.closed_pools = 0;
        let _ = self.pooled.shrink_to(0);
    }

    /// Total heap bytes reserved by `open` and `pooled`.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        self.pooled
            .reserved_bytes()
            .saturating_add(self.open.capacity() * core::mem::size_of::<u16>())
    }

    /// Raw F16 `[open_len][key | gate]` slice of the currently open pool (`< pool` rows).
    #[must_use]
    pub fn open_raw(&self) -> &[u16] {
        &self.open
    }

    /// Raw F16 `[pools][head_dim]` slice of closed pool keys.
    #[must_use]
    pub fn pooled_raw(&self) -> &[u16] {
        &self.pooled.as_slice()[..self.closed_pools * self.head_dim]
    }

    /// Restores `open` and `pooled` from snapshot slices, validating exact row geometry.
    pub fn restore_raw(
        &mut self,
        spec: &IndexerSpec,
        open: &[u16],
        pooled: &[u16],
    ) -> Result<(), IndexerError> {
        self.check(spec)?;
        let open_row = 2 * self.head_dim;
        if !open.len().is_multiple_of(open_row) || open.len() / open_row >= self.pool {
            return Err(IndexerError::InvalidSpec(
                "invalid open-pool row slice in indexer snapshot",
            ));
        }
        if !pooled.len().is_multiple_of(self.head_dim) {
            return Err(IndexerError::InvalidSpec(
                "invalid pooled-key slice in indexer snapshot",
            ));
        }
        let new_pools = pooled.len() / self.head_dim;
        let new_open = open.len() / open_row;
        let _ = new_pools
            .checked_mul(self.pool)
            .and_then(|n| n.checked_add(new_open))
            .ok_or(IndexerError::InvalidSpec(
                "indexer snapshot token count overflows",
            ))?;
        // Auto-commit: the restored closed-pool span's backing exists before the copy.
        self.pooled
            .commit_to(pooled.len())
            .map_err(IndexerError::Elastic)?;
        self.open.clear();
        self.open.extend_from_slice(open);
        self.pooled.as_mut_slice()[..pooled.len()].copy_from_slice(pooled);
        self.closed_pools = new_pools;
        Ok(())
    }

    /// Truncates closed pools to `keep_pools <= self.pools()` and replaces the open-pool rows
    /// with `open` (`< pool` rows of `[key | gate]`) in place without reallocating.
    pub fn rewind_to(
        &mut self,
        spec: &IndexerSpec,
        keep_pools: usize,
        open: &[u16],
    ) -> Result<(), IndexerError> {
        self.check(spec)?;
        if keep_pools > self.pools() {
            return Err(IndexerError::InvalidSpec(
                "cannot rewind indexer cache past current pool count",
            ));
        }
        let open_row = 2 * self.head_dim;
        if !open.len().is_multiple_of(open_row) || open.len() / open_row >= self.pool {
            return Err(IndexerError::InvalidSpec(
                "invalid open-pool row slice in indexer rewind",
            ));
        }
        self.pooled
            .shrink_to(keep_pools * self.head_dim)
            .map_err(IndexerError::Elastic)?;
        self.closed_pools = keep_pools;
        self.open.clear();
        self.open.extend_from_slice(open);
        Ok(())
    }

    fn check(&self, spec: &IndexerSpec) -> Result<(), IndexerError> {
        if self.head_dim == spec.head_dim && self.pool == spec.pool {
            Ok(())
        } else {
            Err(IndexerError::InvalidSpec(
                "the cache was made for another indexer shape",
            ))
        }
    }

    /// Closed pools.
    #[must_use]
    pub fn pools(&self) -> usize {
        self.closed_pools
    }

    /// Members of the open pool.
    #[must_use]
    pub fn open_len(&self) -> usize {
        self.open.len() / (2 * self.head_dim)
    }

    /// Tokens the cache has taken.
    #[must_use]
    pub fn tokens(&self) -> usize {
        self.pools()
            .saturating_mul(self.pool)
            .saturating_add(self.open_len())
    }

    /// Pool `g`'s key, F16, if pool `g` is closed.
    #[must_use]
    pub fn pooled_key(&self, g: usize) -> Option<&[u16]> {
        let pooled = self.pooled.as_slice();
        (g < self.pools()).then(|| &pooled[g * self.head_dim..(g + 1) * self.head_dim])
    }

    /// Zero-allocation variant of [`Self::push`] using caller-owned `logits_probs_scratch`
    /// (`[2 * pool]`).
    pub fn push_with_scratch(
        &mut self,
        spec: &IndexerSpec,
        w: &IndexerWeights<'_>,
        key: &[f32],
        gate: &[f32],
        logits_probs_scratch: &mut [f32],
        pooled: &mut [f32],
    ) -> Result<bool, IndexerError> {
        self.check(spec)?;
        let d = self.head_dim;
        check_len("key", key, d)?;
        check_len("gate", gate, d)?;
        let ape = w.ape;
        check_len("ape", ape, self.pool * d)?;
        check_len("logits_probs_scratch", logits_probs_scratch, 2 * self.pool)?;
        check_len("pooled", pooled, d)?;
        let _ = self
            .tokens()
            .checked_add(1)
            .ok_or(IndexerError::InvalidSpec("indexer token count overflows"))?;
        for &v in key {
            self.open.push(f32_to_f16(v));
        }
        for &v in gate {
            self.open.push(f32_to_f16(v));
        }
        if self.open_len() < self.pool {
            return Ok(false);
        }
        let (logits, probs) = logits_probs_scratch.split_at_mut(self.pool);
        for (c, out) in pooled.iter_mut().enumerate() {
            for (m, l) in logits.iter_mut().enumerate() {
                *l = f16_to_f32(self.open[m * 2 * d + d + c]) + ape[m * d + c];
            }
            let max = logits
                .iter()
                .fold(f32::NEG_INFINITY, |a, &b| if a > b { a } else { b });
            let sum = soft_max_f32(logits, max, probs)?;
            let inv = (1.0 / sum) as f32;
            let mut acc = 0.0_f64;
            for (m, &p) in probs.iter().enumerate() {
                acc += f64::from(p * inv * f16_to_f32(self.open[m * 2 * d + c]));
            }
            *out = acc as f32;
        }
        // Auto-commit: the closing pool's storage exists before its key is written.
        let base = self.closed_pools * self.head_dim;
        self.pooled
            .commit_to(base + self.head_dim)
            .map_err(IndexerError::Elastic)?;
        let pooled_store = self.pooled.as_mut_slice();
        for (dst, &v) in pooled_store[base..base + self.head_dim]
            .iter_mut()
            .zip(pooled.iter())
        {
            *dst = f32_to_f16(v);
        }
        self.closed_pools += 1;
        self.open.clear();
        Ok(true)
    }

    /// Appends one token's `key` and `gate` (each `[head_dim]`, rounded to F16 here). When the
    /// token closes a pool, its pooled key is written to `pooled` (`[head_dim]`, before the F16
    /// rounding the cache applies) and `true` is returned. `w` is the weights of the layer the
    /// cache belongs to; pooling reads its `ape` table.
    ///
    /// Per channel `c`: `l_m = gate_m[c] + ape[m][c]` over the members `m`, then ggml's
    /// `soft_max` of the `l` (maximum, [`soft_max_f32`], times `1 / sum` rounded to `f32`), each
    /// weight times the member's key, and the products summed in `f64` in member order
    /// (`sum_rows`).
    pub fn push(
        &mut self,
        spec: &IndexerSpec,
        w: &IndexerWeights<'_>,
        key: &[f32],
        gate: &[f32],
        pooled: &mut [f32],
    ) -> Result<bool, IndexerError> {
        let mut lp = vec![0.0; 2 * self.pool];
        self.push_with_scratch(spec, w, key, gate, &mut lp, pooled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elastic::ElasticHeapAllocator;

    type R = Result<(), IndexerError>;

    fn spec() -> Result<IndexerSpec, IndexerError> {
        // Two heads of 16, pools of 4, a budget of two pools.
        IndexerSpec::new(2, 16, 4, 8, 1e-6)
    }

    /// Pooling weights only: the given `ape` table; the matrices are never read.
    fn weights(ape: &[f32]) -> IndexerWeights<'_> {
        let none = DotMatrix::new(crate::ggml_dot::DotWeight::Q8_0, &[]);
        IndexerWeights {
            q_b: none,
            k: none,
            k_norm: &[],
            k_norm_bias: &[],
            gate: none,
            proj: &[],
            ape,
        }
    }

    /// A cache holding `tokens` tokens with zero keys and gates.
    fn cache(spec: &IndexerSpec, tokens: usize) -> Result<KpoolIndexerCache, IndexerError> {
        let mut c = KpoolIndexerCache::new(spec)?;
        let zero = vec![0.0; spec.head_dim()];
        let ape = vec![0.0; spec.pool() * spec.head_dim()];
        let w = weights(&ape);
        let mut pooled = vec![0.0; spec.head_dim()];
        for t in 0..tokens {
            let closed = c.push(spec, &w, &zero, &zero, &mut pooled)?;
            assert_eq!(closed, (t + 1) % spec.pool() == 0);
        }
        Ok(c)
    }

    #[test]
    fn elastic_pooled_backing_matches_eager_across_pool_boundaries() -> R {
        let s = spec()?;
        let ape = vec![0.0; s.pool() * s.head_dim()];
        let w = weights(&ape);
        let zero = vec![0.0; s.head_dim()];
        let mut pooled = vec![0.0; s.head_dim()];

        let mut eager = KpoolIndexerCache::with_capacity(&s, 24)?;
        let mut elastic = KpoolIndexerCache::with_allocator(&s, 24, &ElasticHeapAllocator)?;
        assert_eq!(elastic.committed_bytes(), 0);
        assert_eq!(elastic.allocated_bytes(), eager.allocated_bytes());

        // Every `N mod pool` boundary: pushes stay bit-identical as pools close.
        for t in 0..19 {
            for c in [&mut eager, &mut elastic] {
                let closed = c.push(&s, &w, &zero, &zero, &mut pooled)?;
                assert_eq!(closed, (t + 1) % s.pool() == 0);
            }
            assert_eq!(eager.pools(), elastic.pools());
            assert_eq!(eager.open_raw(), elastic.open_raw());
            assert_eq!(eager.pooled_raw(), elastic.pooled_raw());
            assert_eq!(eager.tokens(), elastic.tokens());
        }

        // Rewind to 8 tokens, shrink the released pools, and re-grow: the re-committed
        // pools observe clean zeroes and the cache stays identical to the eager one.
        elastic.rewind_to(&s, 2, &[])?;
        elastic.shrink_tokens(8)?;
        elastic.reserve_tokens(19)?;
        for t in 8..19 {
            let closed = elastic.push(&s, &w, &zero, &zero, &mut pooled)?;
            assert_eq!(closed, (t + 1) % s.pool() == 0);
        }
        assert_eq!(eager.pooled_raw(), elastic.pooled_raw());
        assert_eq!(eager.open_raw(), elastic.open_raw());
        Ok(())
    }

    #[test]
    fn spec_refuses_shapes_the_ops_cannot_run() -> R {
        assert!(IndexerSpec::new(0, 16, 4, 8, 1e-6).is_err());
        assert!(IndexerSpec::new(2, 24, 4, 8, 1e-6).is_err());
        assert!(IndexerSpec::new(2, 16, 4, 6, 1e-6).is_err());
        assert!(IndexerSpec::new(2, 16, 0, 8, 1e-6).is_err());
        assert!(IndexerSpec::new(2, 16, 4, 8, 0.0).is_err());
        assert!(IndexerSpec::new(2, 16, 4, 8, f32::NAN).is_err());
        assert_eq!(spec()?.pool_budget(), 2);
        Ok(())
    }

    #[test]
    fn every_visible_pool_is_picked_while_they_fit_the_budget() -> R {
        let s = spec()?;
        let c = cache(&s, 10)?;
        assert_eq!((c.pools(), c.open_len(), c.tokens()), (2, 2, 10));
        assert!(c.pooled_key(1).is_some() && c.pooled_key(2).is_none());
        assert!(c.pooled_key(usize::MAX / 2).is_none());
        assert_eq!(s.visible_pools(usize::MAX), usize::MAX / 4 + 1);
        assert_eq!(s.visible_pools(6), 1);
        assert_eq!(s.visible_pools(7), 2);
        let sel = s.select(&c, 9, &[-3.0, 5.0])?;
        assert_eq!(sel.pools(), &[0, 1]);
        assert_eq!(sel.tail(), 8..10);
        assert_eq!(
            sel.positions().collect::<Vec<_>>(),
            (0..10).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn past_the_budget_the_highest_scores_win_and_ties_go_to_the_earlier_pool() -> R {
        let s = spec()?;
        let c = cache(&s, 17)?;
        let sel = s.select(&c, 16, &[1.0, 3.0, 2.0, 3.0])?;
        assert_eq!(sel.pools(), &[1, 3]);
        assert!(!sel.cut_tied(), "the tie is inside the picked pools");
        let sel = s.select(&c, 16, &[2.0, 3.0, 2.0, 1.0])?;
        assert_eq!(sel.pools(), &[0, 1]);
        assert!(sel.cut_tied());
        assert_eq!(
            sel.positions().collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4, 5, 6, 7, 16]
        );
        Ok(())
    }

    #[test]
    fn a_query_that_closes_a_pool_sees_itself_only_through_that_pool() -> R {
        let s = spec()?;
        let c = cache(&s, 16)?;
        assert_eq!(c.open_len(), 0);
        let sel = s.select(&c, 15, &[4.0, 3.0, 2.0, 1.0])?;
        assert_eq!(sel.tail(), 16..16);
        let mut attends = [true; 20];
        sel.mark(&mut attends)?;
        assert!(!attends[15], "the query's own pool was not picked");
        assert_eq!(attends.iter().filter(|&&a| a).count(), 8);
        assert!(sel.mark(&mut [false; 15]).is_err());
        Ok(())
    }

    #[test]
    fn an_earlier_query_sees_only_the_pools_and_tail_up_to_its_position() -> R {
        let s = spec()?;
        let c = cache(&s, 17)?;
        let sel = s.select(&c, 9, &[1.0, 2.0])?;
        assert_eq!((sel.pools(), sel.tail()), (&[0, 1][..], 8..10));
        let sel = s.select(&c, 7, &[1.0, 2.0])?;
        assert_eq!((sel.pools(), sel.tail()), (&[0, 1][..], 8..8));
        let sel = s.select(&c, 2, &[])?;
        assert_eq!((sel.pools(), sel.tail()), (&[][..], 0..3));
        assert!(s.select(&c, 9, &[1.0, 2.0, 3.0]).is_err());
        assert_eq!(
            s.select(&c, 17, &[0.0; 4]),
            Err(IndexerError::Position {
                position: 17,
                tokens: 17
            })
        );
        Ok(())
    }

    #[test]
    fn equal_zeros_of_either_sign_go_to_the_earlier_pool() -> R {
        let s = spec()?;
        let c = cache(&s, 12)?;
        let sel = s.select(&c, 11, &[-0.0, 0.0, 1.0])?;
        assert_eq!(sel.pools(), &[0, 2]);
        assert!(sel.cut_tied());
        Ok(())
    }

    #[test]
    fn minus_infinity_is_never_picked_and_nan_is_refused() -> R {
        let s = spec()?;
        let c = cache(&s, 12)?;
        let sel = s.select(&c, 11, &[f32::NEG_INFINITY, f32::NEG_INFINITY, 1.0])?;
        assert_eq!(sel.pools(), &[2]);
        assert_eq!(
            s.select(&c, 11, &[0.0, f32::NAN, 1.0]),
            Err(IndexerError::NanScore { pool: 1 })
        );
        assert!(s.select(&c, 11, &[0.0, 1.0]).is_err());
        Ok(())
    }

    #[test]
    fn scores_sum_the_heads_rectified_dots_as_fused_multiply_adds() -> R {
        let s = spec()?;
        let mut c = KpoolIndexerCache::new(&s)?;
        let ape = vec![0.0; 4 * 16];
        let w = weights(&ape);
        let gate = vec![0.0; 16];
        let mut pooled = vec![0.0; 16];
        for _ in 0..4 {
            c.push(&s, &w, &[1.0; 16], &gate, &mut pooled)?;
        }
        // Equal gates weight the four equal keys by 1/4 each: the pooled key is 1 everywhere.
        assert_eq!(pooled, vec![1.0; 16]);
        // Head 0: dot 16 * 0.25 = 4; head 1: dot 16 * 0.1875 = 3. With these weights the second
        // head's product added to the first head's score rounds differently fused and unfused.
        let (w0, w1) = (f32::from_bits(0xbfbb_349c), f32::from_bits(0x3fb1_e2d6));
        let mut q = vec![0.25; 16];
        q.extend([0.1875; 16]);
        let mut out = [0.0];
        s.scores(&c, 3, &q, &[w0, w1], &mut out)?;
        let fused = 3.0_f32.mul_add(w1, 4.0 * w0);
        assert_ne!(fused, 3.0 * w1 + 4.0 * w0);
        assert_eq!(out[0], fused);
        // A negative dot is rectified to 0.
        q[16..].fill(-1.0);
        s.scores(&c, 3, &q, &[w0, w1], &mut out)?;
        assert_eq!(out[0], 4.0 * w0);
        assert!(s.scores(&c, 3, &q[..16], &[w0, w1], &mut out).is_err());
        Ok(())
    }

    #[test]
    fn a_cache_of_another_shape_is_refused() -> R {
        let s = spec()?;
        let other = IndexerSpec::new(2, 32, 4, 8, 1e-6)?;
        let c = KpoolIndexerCache::new(&other)?;
        assert!(s.select(&c, 0, &[]).is_err());
        Ok(())
    }

    #[test]
    fn rewind_to_and_restore_raw_preserve_capacity_and_pool_boundaries() -> R {
        let s = spec()?;
        let mut c = KpoolIndexerCache::with_capacity(&s, 16)?;
        let cap_bytes = c.allocated_bytes();
        let ape = vec![0.0; 4 * 16];
        let w = weights(&ape);
        let mut pooled = vec![0.0; 16];
        let mut history = Vec::new();
        for t in 0..7_u16 {
            let key = vec![f32::from(t + 1); 16];
            let gate = vec![0.1 * f32::from(t); 16];
            c.push(&s, &w, &key, &gate, &mut pooled)?;
            if c.open_len() > 0 {
                let raw = c.open_raw();
                history.push(raw[raw.len() - 32..].to_vec());
            } else {
                // Reconstruct 4th row via a 1-row scratch cache for history test.
                let mut one = KpoolIndexerCache::new(&s)?;
                one.push(&s, &w, &key, &gate, &mut pooled)?;
                history.push(one.open_raw().to_vec());
            }
        }
        assert_eq!(c.tokens(), 7);
        assert_eq!(c.pools(), 1);
        assert_eq!(c.open_len(), 3);

        // Rewind from 7 tokens (1 closed pool + 3 open) back to 5 tokens (1 closed pool + 1 open),
        // then to 2 tokens (0 closed pools + 2 open).
        c.rewind_to(&s, 1, &history[4])?;
        assert_eq!(c.tokens(), 5);
        assert_eq!(c.open_len(), 1);
        assert_eq!(c.allocated_bytes(), cap_bytes);

        let mut two_rows = history[0].clone();
        two_rows.extend_from_slice(&history[1]);
        c.rewind_to(&s, 0, &two_rows)?;
        assert_eq!(c.tokens(), 2);
        assert_eq!(c.pools(), 0);
        assert_eq!(c.open_len(), 2);
        assert_eq!(c.allocated_bytes(), cap_bytes);

        // Out-of-bounds pool count or >= pool open rows are rejected.
        assert!(c.rewind_to(&s, 1, &[]).is_err());
        let four_rows = vec![0_u16; 4 * 32];
        assert!(c.rewind_to(&s, 0, &four_rows).is_err());

        // `IndexerSpec::new`, `with_capacity`, and `restore_raw` reject `isize::MAX` byte /
        // `usize` token overflows instead of panicking.
        assert!(IndexerSpec::new(1usize << 58, 16, 4, 4, 1e-6).is_err());
        assert!(KpoolIndexerCache::with_capacity(&s, usize::MAX).is_err());
        let huge_pool_spec =
            IndexerSpec::new(1, 16, 100_000_000_000_000, 100_000_000_000_000, 1e-6)?;
        let mut huge_c = KpoolIndexerCache::new(&huge_pool_spec)?;
        let overflow_pooled = vec![0_u16; 200_000 * 16];
        assert!(
            huge_c
                .restore_raw(&huge_pool_spec, &[], &overflow_pooled)
                .is_err()
        );

        // Shrinking an elastic `KpoolIndexerCache` below `tokens()` clamps to the closed
        // pool count so `pooled_raw()` and subsequent scoring never index past committed
        // backing, and `ElasticAllocError::CommitFailed` preserves its OS error detail.
        let mut elastic_c =
            KpoolIndexerCache::with_allocator(&s, 24, &crate::elastic::ElasticHeapAllocator)?;
        let saved_open = vec![1_u16; 2 * 2 * s.head_dim()];
        let saved_pooled = vec![2_u16; 2 * s.head_dim()];
        elastic_c.restore_raw(&s, &saved_open, &saved_pooled)?;
        assert_eq!(elastic_c.tokens(), 10);
        assert_eq!(elastic_c.pools(), 2);
        let active_committed = elastic_c.committed_bytes();
        elastic_c.reserve_tokens(24)?;
        assert!(elastic_c.committed_bytes() > active_committed);
        elastic_c.shrink_tokens(0)?;
        assert_eq!(
            elastic_c.committed_bytes(),
            active_committed,
            "shrink_tokens(0) must clamp to closed_pools instead of truncating live pools"
        );
        assert_eq!(elastic_c.pooled_raw(), saved_pooled.as_slice());

        let err = elastic_c
            .reserve_tokens(28)
            .err()
            .ok_or(IndexerError::InvalidSpec("expected capacity refusal"))?;
        assert!(
            matches!(
                err,
                IndexerError::Elastic(ElasticAllocError::OutOfRange { .. })
            ),
            "elastic errors must surface as IndexerError::Elastic: {err}"
        );
        let commit_err = IndexerError::from(ElasticAllocError::CommitFailed(
            "os-enomem-detail".to_owned(),
        ));
        assert!(
            commit_err.to_string().contains("os-enomem-detail"),
            "OS commit error detail must be preserved: {commit_err}"
        );
        Ok(())
    }
}
