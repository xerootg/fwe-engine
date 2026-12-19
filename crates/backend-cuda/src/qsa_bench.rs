//! `fwe bench-qsa`: micro-bench of the QSA sparse-GQA decode attention kernel.
//!
//! Builds one Q8_0 KV layer at the Qwen4-35B-A3B attention geometry (16 query heads, 2 KV heads,
//! head_dim 256, gated), fills `n_pos` positions, and times per call:
//!
//! - the shipped serial kernel `fwe_gqa_decode_q8_0`;
//! - the same loop with the block barriers removed (`fwe_qsa_bench_stub`, wrong numbers, bounds
//!   the serial loop alone);
//! - the split design (`score`, `prep`, `recur` in `kernels/qsa_bench.cu`), and whether its
//!   output is bit-identical to the serial kernel.
//!
//! Two cases run: dense over all `n_pos` positions (what chat-length prompts do) and the sparse
//! selection the Indexer makes once the context exceeds its budget (512 pooled blocks of four
//! positions plus the raw tail).

/// Per-call times for one attention pattern (dense or sparse).
#[derive(Debug, Clone, PartialEq)]
pub struct QsaBenchCase {
    /// `"dense"` or `"sparse"`.
    pub label: &'static str,
    /// Positions attended per call.
    pub n_attend: usize,
    /// Shipped serial kernel, ms per call.
    pub serial_ms: f64,
    /// Serial loop without block barriers, ms per call.
    pub stub_ms: f64,
    /// Split design: scoring kernel, ms per call.
    pub score_ms: f64,
    /// Split design: running max / alpha / p kernel, ms per call.
    pub prep_ms: f64,
    /// Split design: recurrence kernel, ms per call.
    pub recur_ms: f64,
    /// Split design: recurrence kernel with tiled loads, ms per call.
    pub recur_tiled_ms: f64,
    /// Split design: recurrence kernel with loader warps and double buffering, ms per call.
    pub recur_pipe_ms: f64,
    /// Split design: score, prep and recurrence back to back, ms per call.
    pub split_ms: f64,
    /// Split design: score, prep and the tiled recurrence back to back, ms per call.
    pub split_tiled_ms: f64,
    /// Split design: score, prep and the pipelined recurrence back to back, ms per call.
    pub split_pipe_ms: f64,
    /// Whether the split design's output equals the serial kernel's bit for bit.
    pub bit_exact: bool,
    /// Whether the tiled variant's output equals the serial kernel's bit for bit.
    pub tiled_bit_exact: bool,
    /// Whether the pipelined variant's output equals the serial kernel's bit for bit.
    pub pipe_bit_exact: bool,
    /// Largest absolute difference between the serial and split outputs.
    pub max_abs_diff: f32,
    /// Number of output elements that differ between the serial and split outputs.
    pub mismatches: usize,
}

/// Result of one `bench-qsa` run.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaBenchReport {
    /// Device name.
    pub device: String,
    /// Positions written to the KV layer.
    pub n_pos: usize,
    /// Timed launches per measurement.
    pub iters: usize,
    /// Dense and sparse cases.
    pub cases: Vec<QsaBenchCase>,
}

/// Qwen4-35B-A3B QSA attention geometry.
pub const Q4_QSA_Q_HEADS: usize = 16;
pub const Q4_QSA_KV_HEADS: usize = 2;
pub const Q4_QSA_HEAD_DIM: usize = 256;
/// Indexer `budget / compress_ratio` and `compress_ratio` for the same model.
pub const Q4_QSA_GROUP_BUDGET: usize = 512;
pub const Q4_QSA_COMPRESS_RATIO: usize = 4;

/// The sparse selection the Indexer makes at `n_pos` positions: the raw tail (positions past the
/// last complete pooled block) plus `group_budget` pooled blocks, here chosen pseudo-randomly and
/// sorted. Returns `None` when the context fits the budget and attention is dense.
#[must_use]
pub fn sparse_selection(n_pos: usize, seed: u32) -> Option<Vec<u32>> {
    let r = Q4_QSA_COMPRESS_RATIO;
    let g_vis = n_pos / r;
    if g_vis <= Q4_QSA_GROUP_BUDGET {
        return None;
    }
    let mut x = seed | 1;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x
    };
    // Partial Fisher-Yates: the first `group_budget` entries after shuffling.
    let mut blocks: Vec<u32> = (0..g_vis as u32).collect();
    for i in 0..Q4_QSA_GROUP_BUDGET {
        let j = i + (next() as usize) % (g_vis - i);
        blocks.swap(i, j);
    }
    blocks.truncate(Q4_QSA_GROUP_BUDGET);
    blocks.sort_unstable();
    let mut sel = Vec::with_capacity(Q4_QSA_GROUP_BUDGET * r + r);
    for b in blocks {
        for k in 0..r as u32 {
            sel.push(b * r as u32 + k);
        }
    }
    for t in g_vis * r..n_pos {
        sel.push(t as u32);
    }
    Some(sel)
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
mod live {
    use core::ffi::c_void;
    use std::sync::Arc;
    use std::time::Instant;

    use fwe_core::backend::BackendError;
    use fwe_core::quant::{Q8_0_BLOCK_BYTES, QK8_0, quantize_q8_0_block};

    use super::{
        Q4_QSA_HEAD_DIM, Q4_QSA_KV_HEADS, Q4_QSA_Q_HEADS, QsaBenchCase, QsaBenchReport,
        sparse_selection,
    };
    use crate::CudaBackend;
    use crate::nvrtc::{QSA_BENCH_UNIT, STATE_UNIT};
    use crate::raii::{CudaBuffer, CudaContext, CudaModule, CudaStream};
    use crate::sys::{CuDevicePtr, CuFunction};

    const WARMUP: usize = 3;

    struct Params {
        q: CuDevicePtr,
        gate: CuDevicePtr,
        keys: CuDevicePtr,
        values: CuDevicePtr,
        out: CuDevicePtr,
        scores: CuDevicePtr,
        alpha: CuDevicePtr,
        p: CuDevicePtr,
        sel: CuDevicePtr,
        n_attend: u32,
        q_heads: u32,
        kv_heads: u32,
        head_dim: u32,
        has_gate: u32,
    }

    struct Kernels<'a> {
        state: &'a CudaModule,
        bench: &'a CudaModule,
        serial: CuFunction,
        stub: CuFunction,
        score: CuFunction,
        prep: CuFunction,
        recur: CuFunction,
        recur_tiled: CuFunction,
        recur_pipe: CuFunction,
    }

    macro_rules! param_ptrs {
        ($($v:ident),* $(,)?) => {
            [$(core::ptr::from_mut(&mut $v).cast::<c_void>(),)*]
        };
    }

    /// One serial-style launch (`fwe_gqa_decode_q8_0` or the stub): grid q_heads, block head_dim.
    fn launch_serial(
        module: &CudaModule,
        func: CuFunction,
        pr: &Params,
        stream: &CudaStream,
    ) -> Result<(), BackendError> {
        let (mut q, mut gate, mut keys, mut values, mut out, mut sel) =
            (pr.q, pr.gate, pr.keys, pr.values, pr.out, pr.sel);
        let (mut n, mut qh, mut kvh, mut hd, mut hg) = (
            pr.n_attend,
            pr.q_heads,
            pr.kv_heads,
            pr.head_dim,
            pr.has_gate,
        );
        let mut params = param_ptrs!(q, gate, keys, values, out, n, qh, kvh, hd, hg, sel);
        // SAFETY: `params` matches the `fwe_gqa_decode_q8_0` / `fwe_qsa_bench_stub` signature.
        unsafe { module.launch_2d(func, pr.q_heads, pr.head_dim, 1, stream, &mut params) }
    }

    fn launch_score(k: &Kernels<'_>, pr: &Params, stream: &CudaStream) -> Result<(), BackendError> {
        let (mut q, mut keys, mut scores, mut sel) = (pr.q, pr.keys, pr.scores, pr.sel);
        let (mut n, mut qh, mut kvh, mut hd) = (pr.n_attend, pr.q_heads, pr.kv_heads, pr.head_dim);
        let mut params = param_ptrs!(q, keys, scores, n, qh, kvh, hd, sel);
        let grid = (pr.q_heads * pr.n_attend).div_ceil(8);
        // SAFETY: `params` matches the `fwe_qsa_bench_score` signature (8 warps per block).
        unsafe {
            k.bench
                .launch_2d(k.score, grid, 256, 1, stream, &mut params)
        }
    }

    fn launch_prep(k: &Kernels<'_>, pr: &Params, stream: &CudaStream) -> Result<(), BackendError> {
        let (mut scores, mut alpha, mut p) = (pr.scores, pr.alpha, pr.p);
        let (mut n, mut qh) = (pr.n_attend, pr.q_heads);
        let mut params = param_ptrs!(scores, alpha, p, n, qh);
        // SAFETY: `params` matches the `fwe_qsa_bench_prep` signature (one 256-thread block per head).
        unsafe {
            k.bench
                .launch_2d(k.prep, pr.q_heads, 256, 1, stream, &mut params)
        }
    }

    fn launch_recur(
        k: &Kernels<'_>,
        func: CuFunction,
        block: u32,
        pr: &Params,
        stream: &CudaStream,
    ) -> Result<(), BackendError> {
        let (mut gate, mut values, mut alpha, mut p, mut out, mut sel) =
            (pr.gate, pr.values, pr.alpha, pr.p, pr.out, pr.sel);
        let (mut n, mut qh, mut kvh, mut hd, mut hg) = (
            pr.n_attend,
            pr.q_heads,
            pr.kv_heads,
            pr.head_dim,
            pr.has_gate,
        );
        let mut params = param_ptrs!(gate, values, alpha, p, out, n, qh, kvh, hd, hg, sel);
        let grid = pr.q_heads * (pr.head_dim / 32);
        // SAFETY: `params` matches the `fwe_qsa_bench_recur{,_tiled,_pipe}` signature; `block` is
        // 32 for the single-warp variants and 160 for the pipelined one.
        unsafe { k.bench.launch_2d(func, grid, block, 1, stream, &mut params) }
    }

    /// Runs `f` `WARMUP` times untimed, then `iters` times between two stream syncs; ms per call.
    fn time_ms(
        stream: &CudaStream,
        iters: usize,
        mut f: impl FnMut() -> Result<(), BackendError>,
    ) -> Result<f64, BackendError> {
        for _ in 0..WARMUP {
            f()?;
        }
        stream.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            f()?;
        }
        stream.synchronize()?;
        Ok(t0.elapsed().as_secs_f64() * 1e3 / iters as f64)
    }

    fn upload(
        ctx: &Arc<CudaContext>,
        stream: &CudaStream,
        bytes: &[u8],
    ) -> Result<CudaBuffer, BackendError> {
        let mut buf = CudaBuffer::alloc(Arc::clone(ctx), bytes.len().max(4))?;
        // SAFETY: `bytes` outlives the synchronize below.
        unsafe {
            buf.copy_from_host_async(bytes, stream)?;
        }
        stream.synchronize()?;
        Ok(buf)
    }

    fn download_f32(
        buf: &CudaBuffer,
        len: usize,
        stream: &CudaStream,
    ) -> Result<Vec<f32>, BackendError> {
        let mut bytes = vec![0u8; len * 4];
        // SAFETY: `bytes` outlives the synchronize below.
        unsafe {
            buf.copy_to_host_async(&mut bytes, stream)?;
        }
        stream.synchronize()?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    fn as_bytes_f32(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn as_bytes_u32(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// Deterministic pseudo-random floats in `[-amp, amp]`.
    fn fill_random(dst: &mut [f32], seed: u32, amp: f32) {
        let mut x = seed | 1;
        for v in dst {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *v = (((x >> 8) as f32) / 8_388_608.0 - 1.0) * amp;
        }
    }

    impl CudaBackend {
        /// Times the shipped QSA decode attention kernel against the barrier-free stub and the
        /// split design on one Q8_0 KV layer of `n_pos` positions.
        pub fn bench_qsa_decode(
            &mut self,
            n_pos: usize,
            iters: usize,
        ) -> Result<QsaBenchReport, BackendError> {
            if n_pos == 0 || iters == 0 {
                return Err(BackendError::InvalidCapability(
                    "bench-qsa needs n_pos > 0 and iters > 0",
                ));
            }
            let ctx = &self.live.ctx;
            let stream = &self.live.stream;
            let state = CudaModule::compile_and_load(Arc::clone(ctx), &STATE_UNIT)?;
            let bench = CudaModule::compile_and_load(Arc::clone(ctx), &QSA_BENCH_UNIT)?;
            let kernels = Kernels {
                state: &state,
                bench: &bench,
                serial: state.get_function(c"fwe_gqa_decode_q8_0")?,
                stub: bench.get_function(c"fwe_qsa_bench_stub")?,
                score: bench.get_function(c"fwe_qsa_bench_score")?,
                prep: bench.get_function(c"fwe_qsa_bench_prep")?,
                recur: bench.get_function(c"fwe_qsa_bench_recur")?,
                recur_tiled: bench.get_function(c"fwe_qsa_bench_recur_tiled")?,
                recur_pipe: bench.get_function(c"fwe_qsa_bench_recur_pipe")?,
            };

            let q_heads = Q4_QSA_Q_HEADS;
            let kv_heads = Q4_QSA_KV_HEADS;
            let head_dim = Q4_QSA_HEAD_DIM;
            let q_dim = q_heads * head_dim;
            let kv_dim = kv_heads * head_dim;
            let blocks_per_token = kv_dim / QK8_0;
            let token_bytes = blocks_per_token * Q8_0_BLOCK_BYTES;

            // Host-side Q8_0 KV fill with the engine's own quantizer.
            let mut kv_f32 = vec![0.0f32; kv_dim];
            let mut keys = vec![0u8; n_pos * token_bytes];
            let mut values = vec![0u8; n_pos * token_bytes];
            for t in 0..n_pos {
                for (dst, seed) in [(&mut keys, 0x1234_5678u32), (&mut values, 0x9abc_def1u32)] {
                    fill_random(
                        &mut kv_f32,
                        seed ^ (t as u32).wrapping_mul(0x9e37_79b9),
                        1.0,
                    );
                    let tok = &mut dst[t * token_bytes..(t + 1) * token_bytes];
                    for (b, blk) in tok
                        .as_chunks_mut::<Q8_0_BLOCK_BYTES>()
                        .0
                        .iter_mut()
                        .enumerate()
                    {
                        quantize_q8_0_block(&kv_f32[b * QK8_0..(b + 1) * QK8_0], blk)?;
                    }
                }
            }
            let mut q = vec![0.0f32; q_dim];
            fill_random(&mut q, 0x0bad_cafe, 0.5);
            let mut gate = vec![0.0f32; q_dim];
            fill_random(&mut gate, 0x5eed_1e55, 2.0);

            let d_keys = upload(ctx, stream, &keys)?;
            let d_values = upload(ctx, stream, &values)?;
            let d_q = upload(ctx, stream, &as_bytes_f32(&q))?;
            let d_gate = upload(ctx, stream, &as_bytes_f32(&gate))?;
            let d_out = CudaBuffer::alloc(Arc::clone(ctx), q_dim * 4)?;
            let d_scores = CudaBuffer::alloc(Arc::clone(ctx), q_heads * n_pos * 4)?;
            let d_alpha = CudaBuffer::alloc(Arc::clone(ctx), q_heads * n_pos * 4)?;
            let d_p = CudaBuffer::alloc(Arc::clone(ctx), q_heads * n_pos * 4)?;

            let sparse = sparse_selection(n_pos, 0x7357_5eed);
            let d_sel = match &sparse {
                Some(sel) => Some(upload(ctx, stream, &as_bytes_u32(sel))?),
                None => None,
            };

            let mut cases = Vec::new();
            let patterns: Vec<(&'static str, usize, CuDevicePtr)> = {
                let mut v = vec![("dense", n_pos, 0)];
                if let (Some(sel), Some(d)) = (&sparse, &d_sel) {
                    v.push(("sparse", sel.len(), d.device_ptr()));
                }
                v
            };
            for (label, n_attend, sel_ptr) in patterns {
                let pr = Params {
                    q: d_q.device_ptr(),
                    gate: d_gate.device_ptr(),
                    keys: d_keys.device_ptr(),
                    values: d_values.device_ptr(),
                    out: d_out.device_ptr(),
                    scores: d_scores.device_ptr(),
                    alpha: d_alpha.device_ptr(),
                    p: d_p.device_ptr(),
                    sel: sel_ptr,
                    n_attend: n_attend as u32,
                    q_heads: q_heads as u32,
                    kv_heads: kv_heads as u32,
                    head_dim: head_dim as u32,
                    has_gate: 1,
                };
                let k = &kernels;

                let serial_ms = time_ms(stream, iters, || {
                    launch_serial(k.state, k.serial, &pr, stream)
                })?;
                let serial_out = download_f32(&d_out, q_dim, stream)?;

                let stub_ms = time_ms(stream, iters, || {
                    launch_serial(k.bench, k.stub, &pr, stream)
                })?;

                let score_ms = time_ms(stream, iters, || launch_score(k, &pr, stream))?;
                let prep_ms = time_ms(stream, iters, || launch_prep(k, &pr, stream))?;
                let recur_ms =
                    time_ms(stream, iters, || launch_recur(k, k.recur, 32, &pr, stream))?;
                let split_ms = time_ms(stream, iters, || {
                    launch_score(k, &pr, stream)?;
                    launch_prep(k, &pr, stream)?;
                    launch_recur(k, k.recur, 32, &pr, stream)
                })?;
                let split_out = download_f32(&d_out, q_dim, stream)?;
                let recur_tiled_ms = time_ms(stream, iters, || {
                    launch_recur(k, k.recur_tiled, 32, &pr, stream)
                })?;
                let split_tiled_ms = time_ms(stream, iters, || {
                    launch_score(k, &pr, stream)?;
                    launch_prep(k, &pr, stream)?;
                    launch_recur(k, k.recur_tiled, 32, &pr, stream)
                })?;
                let tiled_out = download_f32(&d_out, q_dim, stream)?;
                let recur_pipe_ms = time_ms(stream, iters, || {
                    launch_recur(k, k.recur_pipe, 160, &pr, stream)
                })?;
                let split_pipe_ms = time_ms(stream, iters, || {
                    launch_score(k, &pr, stream)?;
                    launch_prep(k, &pr, stream)?;
                    launch_recur(k, k.recur_pipe, 160, &pr, stream)
                })?;
                let pipe_out = download_f32(&d_out, q_dim, stream)?;

                let mut mismatches = 0usize;
                let mut max_abs_diff = 0.0f32;
                for (a, b) in serial_out.iter().zip(split_out.iter()) {
                    if a.to_bits() != b.to_bits() {
                        mismatches += 1;
                        max_abs_diff = max_abs_diff.max((a - b).abs());
                    }
                }
                let same_bits = |other: &[f32]| {
                    serial_out
                        .iter()
                        .zip(other.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                };
                let tiled_bit_exact = same_bits(&tiled_out);
                let pipe_bit_exact = same_bits(&pipe_out);
                cases.push(QsaBenchCase {
                    label,
                    n_attend,
                    serial_ms,
                    stub_ms,
                    score_ms,
                    prep_ms,
                    recur_ms,
                    recur_tiled_ms,
                    recur_pipe_ms,
                    split_ms,
                    split_tiled_ms,
                    split_pipe_ms,
                    bit_exact: mismatches == 0,
                    tiled_bit_exact,
                    pipe_bit_exact,
                    max_abs_diff,
                    mismatches,
                });
            }

            Ok(QsaBenchReport {
                device: ctx.device_name().to_owned(),
                n_pos,
                iters,
                cases,
            })
        }
    }
}

#[cfg(not(all(feature = "cuda", target_os = "linux")))]
impl crate::CudaBackend {
    /// Times the QSA decode attention kernels; needs the `cuda` feature.
    pub fn bench_qsa_decode(
        &mut self,
        n_pos: usize,
        iters: usize,
    ) -> Result<QsaBenchReport, fwe_core::backend::BackendError> {
        let _ = (n_pos, iters);
        Err(fwe_core::backend::BackendError::HardwareUnavailable(
            "compiled without `cuda` feature",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_is_dense_within_budget() {
        assert!(sparse_selection(2048, 1).is_none());
        assert!(sparse_selection(293, 1).is_none());
    }

    #[test]
    fn selection_matches_indexer_shape_at_3424() {
        let sel = sparse_selection(3424, 1).unwrap_or_default();
        // 856 pooled blocks, 512 chosen, no raw tail.
        assert_eq!(sel.len(), 2048);
        assert!(sel.windows(2).all(|w| w[0] < w[1]));
        assert!(sel.iter().all(|&p| (p as usize) < 3424));
        let tail = sparse_selection(3427, 1).unwrap_or_default();
        assert_eq!(tail.len(), 2051);
        assert_eq!(&tail[2048..], &[3424, 3425, 3426]);
    }
}
