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
//!
//! `fwe bench-qsa --sweep` runs the equality check alone over many context lengths (crossing the
//! recurrence tile, the `prep` chunk and the Indexer budget boundaries), one to four columns per
//! step, and three selection shapes per column: dense, the Indexer's, and a random subset of
//! random size.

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

/// Which positions a column attends in a bench case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectionKind {
    /// The causal prefix.
    Dense,
    /// The Indexer's selection (dense while the context fits the budget).
    Indexer,
    /// A sorted random subset of random size, at most `MAX_SELECTED` positions.
    Random,
}

impl SelectionKind {
    /// Short label for reports.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Indexer => "indexer",
            Self::Random => "random",
        }
    }
}

/// Exactness of one sweep case.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaEqualityCase {
    /// Selection shape of every column.
    pub kind: SelectionKind,
    /// Columns per step.
    pub n_cols: usize,
    /// Cache length before the step.
    pub seq_len: usize,
    /// Positions each column attended.
    pub n_attend: Vec<usize>,
    /// Elements that differ from the reference.
    pub mismatches: usize,
    /// Largest absolute difference from the reference.
    pub max_abs_diff: f32,
}

impl QsaEqualityCase {
    /// Whether every output element equals the reference bit for bit.
    #[must_use]
    pub const fn bit_exact(&self) -> bool {
        self.mismatches == 0
    }
}

/// Cache lengths the sweep starts each group of cases at. The twelve steps of a group (three
/// selection kinds, one to four columns) append thirty tokens, so each start covers the thirty
/// lengths after it: the first single-token step (`n_pos = 1`), the recurrence tile (128), `prep`
/// chunk boundaries (multiples of 256: 256, 1024, 4096 and 8192, the last two also splitting a
/// multi-column step across column groups), the first sparse length (2052, where one two-column
/// Indexer step mixes a dense column and a sparse column, followed by a full `MAX_SELECTED` tail)
/// and the 3.4k profile point.
pub const SWEEP_START_LENGTHS: [usize; 8] = [0, 115, 244, 1018, 2039, 3424, 4090, 8186];

/// Qwen4-35B-A3B QSA attention geometry.
pub const Q4_QSA_Q_HEADS: usize = 16;
pub const Q4_QSA_KV_HEADS: usize = 2;
pub const Q4_QSA_HEAD_DIM: usize = 256;
/// Indexer `budget / compress_ratio` and `compress_ratio` for the same model.
pub const Q4_QSA_GROUP_BUDGET: usize = 512;
pub const Q4_QSA_COMPRESS_RATIO: usize = 4;
/// Columns in the multi-column cases.
pub const BENCH_COLUMNS: usize = 4;
/// Selection staging capacity of the bench layer: the Indexer's largest selection
/// (`budget + (compress_ratio - 1)`).
pub const MAX_SELECTED: usize =
    Q4_QSA_GROUP_BUDGET * Q4_QSA_COMPRESS_RATIO + (Q4_QSA_COMPRESS_RATIO - 1);

use fwe_core::splitmix64::SplitMix64;

/// The first `count` entries of `0..n` after a pseudo-random shuffle, sorted.
fn random_subset(n: usize, count: usize, rng: &mut SplitMix64) -> Vec<u32> {
    let mut items: Vec<u32> = (0..n as u32).collect();
    for i in 0..count {
        let j = i + (rng.next_u64() >> 32) as usize % (n - i);
        items.swap(i, j);
    }
    items.truncate(count);
    items.sort_unstable();
    items
}

/// A sorted random subset of `0..n_pos` with between one and `min(n_pos, MAX_SELECTED)` positions.
#[must_use]
pub fn random_selection(n_pos: usize, seed: u32) -> Vec<u32> {
    let mut rng = SplitMix64::new(u64::from(seed));
    let bound = n_pos.min(MAX_SELECTED);
    let count = 1 + ((rng.next_u64() >> 32) as usize) % bound;
    random_subset(n_pos, count, &mut rng)
}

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
    let mut rng = SplitMix64::new(u64::from(seed));
    let blocks = random_subset(g_vis, Q4_QSA_GROUP_BUDGET, &mut rng);
    let mut sel = Vec::with_capacity(MAX_SELECTED);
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
    use fwe_core::splitmix64::SplitMix64;

    use super::{
        BENCH_COLUMNS, MAX_SELECTED, Q4_QSA_HEAD_DIM, Q4_QSA_KV_HEADS, Q4_QSA_Q_HEADS,
        QsaBenchCase, QsaBenchReport, QsaEqualityCase, SWEEP_START_LENGTHS, SelectionKind,
        random_selection, sparse_selection,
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
        let mut rng = SplitMix64::new(u64::from(seed));
        for v in dst {
            *v = ((rng.next_u64() >> 40) as f32 / 8_388_608.0 - 1.0) * amp;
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
        fn new(seq_len: usize, n_cols: usize, kind: SelectionKind, seed: u32) -> Self {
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
                .map(|c| Self::select(kind, seq_len + c + 1, seed.wrapping_add(c as u32)))
                .collect();
            Self { q, gate, k, v, sel }
        }

        /// Column selection of `kind` over `n_pos` visible positions (`None` = dense).
        fn select(kind: SelectionKind, n_pos: usize, seed: u32) -> Option<Vec<u32>> {
            match kind {
                SelectionKind::Dense => None,
                SelectionKind::Indexer => sparse_selection(n_pos, seed),
                SelectionKind::Random => Some(random_selection(n_pos, seed)),
            }
        }

        /// Positions column `c` attends for a step starting at `seq_len`.
        fn n_attend(&self, seq_len: usize, c: usize) -> usize {
            self.sel[c].as_ref().map_or(seq_len + c + 1, Vec::len)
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

    /// The compiled reference kernel.
    struct ReferenceKernel {
        module: CudaModule,
        func: CuFunction,
    }

    impl ReferenceKernel {
        fn compile(ctx: &Arc<CudaContext>) -> Result<Self, BackendError> {
            let module = CudaModule::compile_and_load(Arc::clone(ctx), &QSA_BENCH_UNIT)?;
            let func = module.get_function(c"fwe_qsa_reference_decode_q8_0")?;
            Ok(Self { module, func })
        }
    }

    /// Device copies of a step's queries, gates and selections for the reference kernel.
    struct ReferenceInputs {
        d_q: CudaBuffer,
        d_gate: CudaBuffer,
        d_sel: Vec<Option<CudaBuffer>>,
        n_attend: Vec<u32>,
    }

    impl ReferenceInputs {
        fn upload(
            ctx: &Arc<CudaContext>,
            stream: &CudaStream,
            inputs: &StepInputs,
            seq_len: usize,
        ) -> Result<Self, BackendError> {
            let d_sel = inputs
                .sel
                .iter()
                .map(|sel| match sel {
                    Some(s) => upload(ctx, stream, &as_bytes_u32(s)).map(Some),
                    None => Ok(None),
                })
                .collect::<Result<_, _>>()?;
            let n_attend = (0..inputs.sel.len())
                .map(|c| inputs.n_attend(seq_len, c) as u32)
                .collect();
            Ok(Self {
                d_q: upload(ctx, stream, &as_bytes_f32(&inputs.q))?,
                d_gate: upload(ctx, stream, &as_bytes_f32(&inputs.gate))?,
                d_sel,
                n_attend,
            })
        }

        /// Reference launch for column `c` into `d_out`.
        fn launch(
            &self,
            kernel: &ReferenceKernel,
            stream: &CudaStream,
            keys: &CudaBuffer,
            values: &CudaBuffer,
            d_out: &CudaBuffer,
            c: usize,
        ) -> Result<(), BackendError> {
            let q_dim = Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM;
            launch_reference(
                &kernel.module,
                kernel.func,
                stream,
                self.d_q.device_ptr() + (c * q_dim * 4) as u64,
                self.d_gate.device_ptr() + (c * q_dim * 4) as u64,
                keys.device_ptr(),
                values.device_ptr(),
                d_out.device_ptr(),
                self.n_attend[c],
                self.d_sel[c].as_ref().map_or(0, CudaBuffer::device_ptr),
            )
        }
    }

    /// Elements of `step_out` that differ from the reference, and the largest difference.
    fn count_mismatches(reference_out: &[f32], step_out: &[f32]) -> (usize, f32) {
        reference_out
            .iter()
            .zip(step_out)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .fold((0usize, 0.0f32), |(n, m), (a, b)| {
                (n + 1, m.max((a - b).abs()))
            })
    }

    impl CudaBackend {
        /// Allocates the bench layer (Q8_0, Indexer-sized selection staging) and fills `n_pos`
        /// positions through the engine's own quantizing append.
        fn bench_layer(
            &mut self,
            max_seq_len: usize,
            n_pos: usize,
        ) -> Result<crate::CudaKvLayerHandle, BackendError> {
            let spec =
                AttentionSpec::new(Q4_QSA_Q_HEADS, Q4_QSA_KV_HEADS, Q4_QSA_HEAD_DIM, true)
                    .map_err(|_| BackendError::InvalidCapability("bench-qsa attention geometry"))?;
            let layer = self.alloc_kv_layer_sparse(
                spec,
                max_seq_len.max(MAX_SELECTED),
                KvPrecision::Q8_0,
                MAX_SELECTED,
            )?;
            self.fill_layer(layer, n_pos)?;
            Ok(layer)
        }

        /// Appends pseudo-random tokens until the layer holds `n_pos` positions.
        fn fill_layer(
            &mut self,
            layer: crate::CudaKvLayerHandle,
            n_pos: usize,
        ) -> Result<(), BackendError> {
            let kv_dim = Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM;
            let mut kv_f32 = vec![0.0f32; 2 * kv_dim];
            for t in self.kv_layer_seq_len(layer)?..n_pos {
                fill_random(&mut kv_f32, (t as u32).wrapping_mul(0x9e37_79b9), 1.0);
                let (k, v) = kv_f32.split_at(kv_dim);
                self.kv_append_only(layer, k, v)?;
            }
            Ok(())
        }

        /// Runs one step over `inputs`, then the reference column by column over the same cache,
        /// and compares bit for bit. Returns the mismatch count and largest difference.
        fn compare_step(
            &mut self,
            layer: crate::CudaKvLayerHandle,
            reference: &ReferenceKernel,
            d_out: &CudaBuffer,
            inputs: &StepInputs,
        ) -> Result<(usize, f32), BackendError> {
            let q_dim = Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM;
            let n_cols = inputs.sel.len();
            let seq_len = self.kv_layer_seq_len(layer)?;
            let mut step_out = vec![0.0f32; n_cols * q_dim];
            self.kv_append_and_gqa_columns(layer, &inputs.columns(), &mut step_out)?;

            let ctx = Arc::clone(&self.live.ctx);
            let stream = &self.live.stream;
            let device = ReferenceInputs::upload(&ctx, stream, inputs, seq_len)?;
            let (keys, values) = self.live.state.kv_layer_buffers(layer.0)?;
            let mut mismatches = 0usize;
            let mut max_abs_diff = 0.0f32;
            for c in 0..n_cols {
                device.launch(reference, stream, keys, values, d_out, c)?;
                let reference_out = download_f32(d_out, q_dim, stream)?;
                let (n, m) =
                    count_mismatches(&reference_out, &step_out[c * q_dim..(c + 1) * q_dim]);
                mismatches += n;
                max_abs_diff = max_abs_diff.max(m);
            }
            Ok((mismatches, max_abs_diff))
        }

        /// Equality sweep: the shipped step against the reference kernel at every length in
        /// `SWEEP_START_LENGTHS`, one to `BENCH_COLUMNS` columns per step, every selection kind.
        pub fn sweep_qsa_equality(&mut self) -> Result<Vec<QsaEqualityCase>, BackendError> {
            let q_dim = Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM;
            let last = SWEEP_START_LENGTHS[SWEEP_START_LENGTHS.len() - 1];
            let layer = self.bench_layer(last + APPEND_ROOM, 0)?;
            let ctx = Arc::clone(&self.live.ctx);
            let reference = ReferenceKernel::compile(&ctx)?;
            let d_out = CudaBuffer::alloc(Arc::clone(&ctx), q_dim * 4)?;

            let mut cases = Vec::new();
            for (group, &start) in SWEEP_START_LENGTHS.iter().enumerate() {
                self.fill_layer(layer, start)?;
                for kind in [
                    SelectionKind::Dense,
                    SelectionKind::Indexer,
                    SelectionKind::Random,
                ] {
                    for n_cols in 1..=BENCH_COLUMNS {
                        let seq_len = self.kv_layer_seq_len(layer)?;
                        let seed = 0x5a11_0000 ^ ((group as u32) << 8) ^ (n_cols as u32);
                        let inputs = StepInputs::new(seq_len, n_cols, kind, seed);
                        let n_attend = (0..n_cols).map(|c| inputs.n_attend(seq_len, c)).collect();
                        let (mismatches, max_abs_diff) =
                            self.compare_step(layer, &reference, &d_out, &inputs)?;
                        cases.push(QsaEqualityCase {
                            kind,
                            n_cols,
                            seq_len,
                            n_attend,
                            mismatches,
                            max_abs_diff,
                        });
                    }
                }
            }
            Ok(cases)
        }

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
            let q_dim = Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM;
            let layer = self.bench_layer(n_pos + APPEND_ROOM, n_pos)?;

            let ctx = Arc::clone(&self.live.ctx);
            let reference = ReferenceKernel::compile(&ctx)?;
            let d_out = CudaBuffer::alloc(Arc::clone(&ctx), q_dim * 4)?;

            let sparse_possible = sparse_selection(n_pos + 1, 1).is_some();
            let mut cases = Vec::new();
            for (label, kind) in [
                ("dense", SelectionKind::Dense),
                ("sparse", SelectionKind::Indexer),
            ] {
                if kind == SelectionKind::Indexer && !sparse_possible {
                    continue;
                }
                for n_cols in [1usize, BENCH_COLUMNS] {
                    cases.push(
                        self.run_case(layer, &reference, &d_out, label, kind, n_cols, iters)?,
                    );
                }
            }

            // Poison: a query that overflows head 3's scores. The step must reject the result;
            // the reference leaves exactly that head NaN.
            let (poison_rejected, poison_reference_nan) = {
                let seq_len = self.kv_layer_seq_len(layer)?;
                let mut inputs = StepInputs::new(seq_len, 1, SelectionKind::Dense, 0x7001_5000);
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
                let device = ReferenceInputs::upload(&ctx, stream, &inputs, seq_len)?;
                let (keys, values) = self.live.state.kv_layer_buffers(layer.0)?;
                device.launch(&reference, stream, keys, values, &d_out, 0)?;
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
            reference: &ReferenceKernel,
            d_out: &CudaBuffer,
            label: &'static str,
            kind: SelectionKind,
            n_cols: usize,
            iters: usize,
        ) -> Result<QsaBenchCase, BackendError> {
            let q_dim = Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM;
            let ctx = Arc::clone(&self.live.ctx);

            // Exactness: one step, then the reference over the same cache, column by column.
            let seq_len = self.kv_layer_seq_len(layer)?;
            let inputs = StepInputs::new(seq_len, n_cols, kind, 0x7357_5eed ^ n_cols as u32);
            let first_attend = inputs.n_attend(seq_len, 0);
            let (mismatches, max_abs_diff) = self.compare_step(layer, reference, d_out, &inputs)?;

            // Reference timing: one launch per column over the cache as it stands now.
            let stream = &self.live.stream;
            let device = ReferenceInputs::upload(&ctx, stream, &inputs, seq_len)?;
            let (keys, values) = self.live.state.kv_layer_buffers(layer.0)?;
            let reference_ms = time_ms(stream, iters, || {
                (0..n_cols)
                    .try_for_each(|c| device.launch(reference, stream, keys, values, d_out, c))
            })?;
            drop(device);

            // Timing of the shipped step: each call appends `n_cols` more tokens, so the attended
            // prefix grows by at most `(WARMUP + iters) * n_cols` over the measurement.
            let mut t_inputs = inputs;
            let mut step_out = vec![0.0f32; n_cols * q_dim];
            let mut calls = 0usize;
            let mut step = |this: &mut Self| -> Result<(), BackendError> {
                let seq_len = this.kv_layer_seq_len(layer)?;
                if kind != SelectionKind::Dense {
                    for (c, sel) in t_inputs.sel.iter_mut().enumerate() {
                        *sel =
                            StepInputs::select(kind, seq_len + c + 1, 0x7357_5eed ^ calls as u32);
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
    /// Equality sweep of the decode attention kernels; needs the `cuda` feature.
    pub fn sweep_qsa_equality(
        &mut self,
    ) -> Result<Vec<QsaEqualityCase>, fwe_core::backend::BackendError> {
        Err(fwe_core::backend::BackendError::HardwareUnavailable(
            "compiled without `cuda` feature",
        ))
    }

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
    fn random_selection_is_sorted_unique_and_bounded() {
        for (n_pos, seed) in [(1usize, 1u32), (2, 7), (129, 3), (3424, 9), (8200, 11)] {
            let sel = random_selection(n_pos, seed);
            assert!(!sel.is_empty() && sel.len() <= n_pos.min(MAX_SELECTED));
            assert!(sel.windows(2).all(|w| w[0] < w[1]));
            assert!(sel.iter().all(|&p| (p as usize) < n_pos));
        }
        assert_eq!(random_selection(1, 5), vec![0]);
    }

    #[test]
    fn geometry_matches_qwen4_35b_a3b_spec() {
        let Ok(cfg) = fwe_core::qwen4::Qwen4Config::qwen4_35b_a3b() else {
            unreachable!();
        };
        assert_eq!(Q4_QSA_Q_HEADS, cfg.attention().num_attention_heads());
        assert_eq!(Q4_QSA_KV_HEADS, cfg.attention().num_key_value_heads());
        assert_eq!(Q4_QSA_HEAD_DIM, cfg.attention().head_dim());
        assert_eq!(Q4_QSA_GROUP_BUDGET, cfg.indexer().group_budget());
        assert_eq!(Q4_QSA_COMPRESS_RATIO, cfg.indexer().compress_ratio());
        assert_eq!(MAX_SELECTED, cfg.indexer().max_selected_positions());
    }

    #[test]
    fn sweep_starts_are_at_least_a_group_apart_and_cover_claimed_boundaries() {
        // Each group appends 3 kinds x (1 + 2 + 3 + 4) = 30 tokens; starts must not overlap.
        assert!(SWEEP_START_LENGTHS.windows(2).all(|w| w[1] >= w[0] + 30));

        let mut attended = std::collections::BTreeSet::new();
        let mut saw_mixed_dense_and_sparse = false;
        let mut saw_max_selected_sparse = false;

        for (group, &start) in SWEEP_START_LENGTHS.iter().enumerate() {
            let mut seq_len = start;
            for kind in [
                SelectionKind::Dense,
                SelectionKind::Indexer,
                SelectionKind::Random,
            ] {
                for n_cols in 1..=BENCH_COLUMNS {
                    let seed = 0x5a11_0000 ^ ((group as u32) << 8) ^ (n_cols as u32);
                    let mut step_has_dense = false;
                    let mut step_has_sparse = false;
                    for c in 0..n_cols {
                        let n_pos = seq_len + c + 1;
                        let sel = match kind {
                            SelectionKind::Dense => None,
                            SelectionKind::Indexer => {
                                sparse_selection(n_pos, seed.wrapping_add(c as u32))
                            }
                            SelectionKind::Random => {
                                Some(random_selection(n_pos, seed.wrapping_add(c as u32)))
                            }
                        };
                        match sel {
                            None => {
                                step_has_dense = true;
                                attended.insert(n_pos);
                            }
                            Some(s) => {
                                step_has_sparse = true;
                                if s.len() == MAX_SELECTED {
                                    saw_max_selected_sparse = true;
                                }
                                attended.insert(s.len());
                            }
                        }
                    }
                    if step_has_dense && step_has_sparse {
                        saw_mixed_dense_and_sparse = true;
                    }
                    seq_len += n_cols;
                }
            }
        }

        for expected in [
            1usize, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 2048, 2051, 3425, 4095, 4096,
            4097, 8191, 8192, 8193,
        ] {
            assert!(
                attended.contains(&expected),
                "sweep missed attended length {expected}"
            );
        }
        assert!(saw_mixed_dense_and_sparse);
        assert!(saw_max_selected_sparse);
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
