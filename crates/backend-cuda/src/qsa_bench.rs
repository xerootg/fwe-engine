//! `fwe bench-qsa`: exactness check and timing of the decode attention step against a serial
//! reference kernel.
//!
//! Builds one Q8_0 KV layer at the Qwen4-35B-A3B attention geometry (16 query heads, 2 KV heads,
//! head_dim 256, gated), fills `n_pos` positions through the engine's own append path, then for
//! each case runs the shipped step (`CudaBackend::kv_append_and_gqa_columns`: H2D, append, the
//! split score / prep / recurrence kernels, D2H, one sync) and the reference kernel
//! `fwe_qsa_reference_decode_q8_0` (`kernels/qsa_bench.cu`, one block per head walking the
//! positions serially) over the same cache, and compares the outputs bit for bit.
//!
//! Cases: dense over the whole prefix (what chat-length prompts do) and the sparse selection the
//! Indexer makes once the context exceeds its budget (512 pooled blocks of four positions plus
//! the raw tail), each as a single column and as a four-column step. A final case feeds a query
//! that overflows one head's scores to confirm the step rejects the non-finite result exactly
//! where the reference produces NaN.

/// Exactness and timing of one case.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaBenchCase {
    /// `"dense"` or `"sparse"`.
    pub label: &'static str,
    /// Columns per step.
    pub n_cols: usize,
    /// Positions the first column attends.
    pub n_attend: usize,
    /// Shipped step, ms per call (all columns, including transfers and the sync).
    pub step_ms: f64,
    /// Reference kernel, ms per call (one launch per column, kernel time only).
    pub reference_ms: f64,
    /// Whether every output element equals the reference bit for bit.
    pub bit_exact: bool,
    /// Elements that differ from the reference.
    pub mismatches: usize,
    /// Largest absolute difference from the reference.
    pub max_abs_diff: f32,
}

/// Result of one `bench-qsa` run.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaBenchReport {
    /// Device name.
    pub device: String,
    /// Positions written to the KV layer before the cases run.
    pub n_pos: usize,
    /// Timed calls per measurement.
    pub iters: usize,
    /// Dense and sparse cases, single and multi-column.
    pub cases: Vec<QsaBenchCase>,
    /// Whether the step rejected the overflowing query with a non-finite-output error.
    pub poison_rejected: bool,
    /// Output elements the reference kernel left NaN for the same query (one head's worth).
    pub poison_reference_nan: usize,
}

/// Qwen4-35B-A3B QSA attention geometry.
pub const Q4_QSA_Q_HEADS: usize = 16;
pub const Q4_QSA_KV_HEADS: usize = 2;
pub const Q4_QSA_HEAD_DIM: usize = 256;
/// Indexer `budget / compress_ratio` and `compress_ratio` for the same model.
pub const Q4_QSA_GROUP_BUDGET: usize = 512;
pub const Q4_QSA_COMPRESS_RATIO: usize = 4;
/// Columns in the multi-column cases.
pub const BENCH_COLUMNS: usize = 4;

/// The sparse selection the Indexer makes for a token at position `n_pos - 1`: the raw tail
/// (positions past the last complete pooled block) plus `group_budget` pooled blocks, here chosen
/// pseudo-randomly and sorted. Returns `None` when the context fits the budget and attention is
/// dense.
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
    use std::sync::Arc;
    use std::time::Instant;

    use fwe_core::attention::{AttentionColumn, KvPrecision};
    use fwe_core::backend::BackendError;
    use fwe_core::config::AttentionSpec;

    use super::{
        BENCH_COLUMNS, Q4_QSA_COMPRESS_RATIO, Q4_QSA_GROUP_BUDGET, Q4_QSA_HEAD_DIM,
        Q4_QSA_KV_HEADS, Q4_QSA_Q_HEADS, QsaBenchCase, QsaBenchReport, sparse_selection,
    };
    use crate::CudaBackend;
    use crate::nvrtc::QSA_BENCH_UNIT;
    use crate::raii::{CudaBuffer, CudaContext, CudaModule, CudaStream};
    use crate::sys::{CuDevicePtr, CuFunction};

    const WARMUP: usize = 3;
    /// Room past `n_pos` for the tokens the timed steps append.
    const APPEND_ROOM: usize = 1024;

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

    /// One reference launch: grid q_heads, block head_dim, over `n_attend` positions (dense when
    /// `sel == 0`).
    #[allow(clippy::too_many_arguments)]
    fn launch_reference(
        module: &CudaModule,
        func: CuFunction,
        stream: &CudaStream,
        q: CuDevicePtr,
        gate: CuDevicePtr,
        keys: CuDevicePtr,
        values: CuDevicePtr,
        out: CuDevicePtr,
        n_attend: u32,
        sel: CuDevicePtr,
    ) -> Result<(), BackendError> {
        let (mut q, mut gate, mut keys, mut values, mut out, mut sel) =
            (q, gate, keys, values, out, sel);
        let (mut n, mut qh, mut kvh, mut hd, mut hg) = (
            n_attend,
            Q4_QSA_Q_HEADS as u32,
            Q4_QSA_KV_HEADS as u32,
            Q4_QSA_HEAD_DIM as u32,
            1u32,
        );
        let mut params = param_ptrs!(q, gate, keys, values, out, n, qh, kvh, hd, hg, sel);
        // SAFETY: `params` matches the `fwe_qsa_reference_decode_q8_0` signature.
        unsafe {
            module.launch_2d(
                func,
                Q4_QSA_Q_HEADS as u32,
                Q4_QSA_HEAD_DIM as u32,
                1,
                stream,
                &mut params,
            )
        }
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

    /// Host-side inputs of one step: `n_cols` columns of query, gate, key and value, plus each
    /// column's selection (`None` = dense) for a step starting at `seq_len`.
    struct StepInputs {
        q: Vec<f32>,
        gate: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        sel: Vec<Option<Vec<u32>>>,
    }

    impl StepInputs {
        fn new(seq_len: usize, n_cols: usize, sparse: bool, seed: u32) -> Self {
            let q_dim = Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM;
            let kv_dim = Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM;
            let mut q = vec![0.0f32; n_cols * q_dim];
            let mut gate = vec![0.0f32; n_cols * q_dim];
            let mut k = vec![0.0f32; n_cols * kv_dim];
            let mut v = vec![0.0f32; n_cols * kv_dim];
            fill_random(&mut q, seed ^ 0x0bad_cafe, 0.5);
            fill_random(&mut gate, seed ^ 0x5eed_1e55, 2.0);
            fill_random(&mut k, seed ^ 0x1234_5678, 1.0);
            fill_random(&mut v, seed ^ 0x9abc_def1, 1.0);
            let sel = (0..n_cols)
                .map(|c| {
                    if sparse {
                        sparse_selection(seq_len + c + 1, seed.wrapping_add(c as u32))
                    } else {
                        None
                    }
                })
                .collect();
            Self { q, gate, k, v, sel }
        }

        fn columns(&self) -> Vec<AttentionColumn<'_>> {
            let q_dim = Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM;
            let kv_dim = Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM;
            self.sel
                .iter()
                .enumerate()
                .map(|(c, sel)| AttentionColumn {
                    q_normed: &self.q[c * q_dim..(c + 1) * q_dim],
                    gate: Some(&self.gate[c * q_dim..(c + 1) * q_dim]),
                    k_normed: &self.k[c * kv_dim..(c + 1) * kv_dim],
                    v: &self.v[c * kv_dim..(c + 1) * kv_dim],
                    selected_positions: sel.as_deref(),
                })
                .collect()
        }
    }

    impl CudaBackend {
        /// Checks the shipped decode attention step against the serial reference kernel bit for
        /// bit and times both on one Q8_0 KV layer of `n_pos` positions.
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
            let spec =
                AttentionSpec::new(Q4_QSA_Q_HEADS, Q4_QSA_KV_HEADS, Q4_QSA_HEAD_DIM, true)
                    .map_err(|_| BackendError::InvalidCapability("bench-qsa attention geometry"))?;
            let q_dim = Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM;
            let kv_dim = Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM;
            let max_sel = Q4_QSA_GROUP_BUDGET * Q4_QSA_COMPRESS_RATIO + Q4_QSA_COMPRESS_RATIO;
            let max_seq_len = (n_pos + APPEND_ROOM).max(max_sel);
            let layer =
                self.alloc_kv_layer_sparse(spec, max_seq_len, KvPrecision::Q8_0, max_sel)?;

            // Fill `n_pos` positions through the engine's own quantizing append.
            let mut kv_f32 = vec![0.0f32; 2 * kv_dim];
            for t in 0..n_pos {
                fill_random(&mut kv_f32, (t as u32).wrapping_mul(0x9e37_79b9), 1.0);
                let (k, v) = kv_f32.split_at(kv_dim);
                self.kv_append_only(layer, k, v)?;
            }

            let ctx = Arc::clone(&self.live.ctx);
            let reference_module = CudaModule::compile_and_load(Arc::clone(&ctx), &QSA_BENCH_UNIT)?;
            let reference = reference_module.get_function(c"fwe_qsa_reference_decode_q8_0")?;
            let d_out = CudaBuffer::alloc(Arc::clone(&ctx), q_dim * 4)?;

            let sparse_possible = sparse_selection(n_pos + 1, 1).is_some();
            let mut cases = Vec::new();
            for (label, sparse) in [("dense", false), ("sparse", true)] {
                if sparse && !sparse_possible {
                    continue;
                }
                for n_cols in [1usize, BENCH_COLUMNS] {
                    cases.push(self.run_case(
                        layer,
                        &reference_module,
                        reference,
                        &d_out,
                        label,
                        sparse,
                        n_cols,
                        iters,
                    )?);
                }
            }

            // Poison: a query that overflows head 3's scores. The step must reject the result;
            // the reference leaves exactly that head NaN.
            let (poison_rejected, poison_reference_nan) = {
                let seq_len = self.kv_layer_seq_len(layer)?;
                let mut inputs = StepInputs::new(seq_len, 1, false, 0x7001_5000);
                for x in &mut inputs.q[3 * Q4_QSA_HEAD_DIM..4 * Q4_QSA_HEAD_DIM] {
                    *x = 3.0e38;
                }
                let mut out = vec![0.0f32; q_dim];
                let rejected = matches!(
                    self.kv_append_and_gqa_columns(layer, &inputs.columns(), &mut out),
                    Err(BackendError::InvalidCapability(msg)) if msg.contains("non-finite")
                );
                // The append landed before the rejection, so the reference sees the same cache.
                let stream = &self.live.stream;
                let d_q = upload(&ctx, stream, &as_bytes_f32(&inputs.q))?;
                let d_gate = upload(&ctx, stream, &as_bytes_f32(&inputs.gate))?;
                let (keys, values) = self.live.state.kv_layer_buffers(layer.0)?;
                launch_reference(
                    &reference_module,
                    reference,
                    stream,
                    d_q.device_ptr(),
                    d_gate.device_ptr(),
                    keys.device_ptr(),
                    values.device_ptr(),
                    d_out.device_ptr(),
                    (seq_len + 1) as u32,
                    0,
                )?;
                let reference_out = download_f32(&d_out, q_dim, stream)?;
                (
                    rejected,
                    reference_out.iter().filter(|x| x.is_nan()).count(),
                )
            };

            Ok(QsaBenchReport {
                device: ctx.device_name().to_owned(),
                n_pos,
                iters,
                cases,
                poison_rejected,
                poison_reference_nan,
            })
        }

        #[allow(clippy::too_many_arguments)]
        fn run_case(
            &mut self,
            layer: crate::CudaKvLayerHandle,
            reference_module: &CudaModule,
            reference: CuFunction,
            d_out: &CudaBuffer,
            label: &'static str,
            sparse: bool,
            n_cols: usize,
            iters: usize,
        ) -> Result<QsaBenchCase, BackendError> {
            let q_dim = Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM;
            let ctx = Arc::clone(&self.live.ctx);

            // Exactness: one step, then the reference over the same cache, column by column.
            let seq_len = self.kv_layer_seq_len(layer)?;
            let inputs = StepInputs::new(seq_len, n_cols, sparse, 0x7357_5eed ^ n_cols as u32);
            let mut step_out = vec![0.0f32; n_cols * q_dim];
            self.kv_append_and_gqa_columns(layer, &inputs.columns(), &mut step_out)?;

            let stream = &self.live.stream;
            let d_q = upload(&ctx, stream, &as_bytes_f32(&inputs.q))?;
            let d_gate = upload(&ctx, stream, &as_bytes_f32(&inputs.gate))?;
            let d_sel: Vec<Option<CudaBuffer>> = inputs
                .sel
                .iter()
                .map(|sel| match sel {
                    Some(s) => upload(&ctx, stream, &as_bytes_u32(s)).map(Some),
                    None => Ok(None),
                })
                .collect::<Result<_, _>>()?;
            let (keys, values) = self.live.state.kv_layer_buffers(layer.0)?;
            let n_attend = |c: usize| -> u32 {
                inputs.sel[c]
                    .as_ref()
                    .map_or((seq_len + c + 1) as u32, |s| s.len() as u32)
            };
            let launch_all = || -> Result<(), BackendError> {
                for (c, sel) in d_sel.iter().enumerate() {
                    launch_reference(
                        reference_module,
                        reference,
                        stream,
                        d_q.device_ptr() + (c * q_dim * 4) as u64,
                        d_gate.device_ptr() + (c * q_dim * 4) as u64,
                        keys.device_ptr(),
                        values.device_ptr(),
                        d_out.device_ptr(),
                        n_attend(c),
                        sel.as_ref().map_or(0, CudaBuffer::device_ptr),
                    )?;
                }
                Ok(())
            };
            let mut mismatches = 0usize;
            let mut max_abs_diff = 0.0f32;
            for c in 0..n_cols {
                launch_reference(
                    reference_module,
                    reference,
                    stream,
                    d_q.device_ptr() + (c * q_dim * 4) as u64,
                    d_gate.device_ptr() + (c * q_dim * 4) as u64,
                    keys.device_ptr(),
                    values.device_ptr(),
                    d_out.device_ptr(),
                    n_attend(c),
                    d_sel[c].as_ref().map_or(0, CudaBuffer::device_ptr),
                )?;
                let reference_out = download_f32(d_out, q_dim, stream)?;
                for (a, b) in reference_out
                    .iter()
                    .zip(step_out[c * q_dim..(c + 1) * q_dim].iter())
                {
                    if a.to_bits() != b.to_bits() {
                        mismatches += 1;
                        max_abs_diff = max_abs_diff.max((a - b).abs());
                    }
                }
            }
            let reference_ms = time_ms(stream, iters, launch_all)?;
            let first_attend = n_attend(0) as usize;
            drop(d_sel);
            drop(d_q);
            drop(d_gate);

            // Timing of the shipped step: each call appends `n_cols` more tokens, so the attended
            // prefix grows by at most `(WARMUP + iters) * n_cols` over the measurement.
            let mut t_inputs = inputs;
            let mut calls = 0usize;
            let mut step = |this: &mut Self| -> Result<(), BackendError> {
                let seq_len = this.kv_layer_seq_len(layer)?;
                if sparse {
                    for (c, sel) in t_inputs.sel.iter_mut().enumerate() {
                        *sel = sparse_selection(seq_len + c + 1, 0x7357_5eed ^ calls as u32);
                    }
                }
                calls += 1;
                this.kv_append_and_gqa_columns(layer, &t_inputs.columns(), &mut step_out)
            };
            for _ in 0..WARMUP {
                step(self)?;
            }
            self.live.stream.synchronize()?;
            let t0 = Instant::now();
            for _ in 0..iters {
                step(self)?;
            }
            self.live.stream.synchronize()?;
            let step_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

            Ok(QsaBenchCase {
                label,
                n_cols,
                n_attend: first_attend,
                step_ms,
                reference_ms,
                bit_exact: mismatches == 0,
                mismatches,
                max_abs_diff,
            })
        }
    }
}

#[cfg(not(all(feature = "cuda", target_os = "linux")))]
impl crate::CudaBackend {
    /// Checks and times the decode attention kernels; needs the `cuda` feature.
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
