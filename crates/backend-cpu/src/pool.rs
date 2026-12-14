//! Persistent zero-lock CPU worker thread pool for row-parallel K-column execution.
//!
//! Spawns `num_threads - 1` background threads once at backend initialization and dispatches
//! work via atomic epoch/done counters with brief spin-before-park (Dekker `SeqCst` fence)
//! so hot matmuls perform zero heap allocations and acquire zero locks.

use std::hint;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle, Thread};

use fwe_core::attention::{KvCacheView, KvPrecision, KvRawStorage};
use fwe_core::backend::BackendError;
use fwe_core::config::AttentionSpec;
use fwe_core::cptc::{cptc_row_bytes, dot_cptc_row_k_columns};
use fwe_core::ggml_quant::QuantType;
use fwe_core::quant::{Iq4XsBlock, Q8KBlock};
use fwe_core::tensor::MAX_BATCH_COLUMNS;

use crate::gqa_x86::eval_gqa_kv_chunk;
use crate::simd_mixed_x86::dot_mixed_row_k_columns;
use crate::simd_x86::eval_rows_k_col;

/// Iterations workers spin before parking to eliminate wake latency between adjacent matmuls.
const WORKER_SPIN_ITERS: u32 = 4096;

/// Minimum row count per thread before engaging background workers.
const MIN_ROWS_PER_WORKER: usize = 8;

/// Payload describing either AVX2 IQ4_XS x Q8_K or block-streaming mixed GGML quant dispatch.
enum TaskPayload {
    Iq4Xs {
        weights_ptr: *const Iq4XsBlock,
        weights_len: usize,
        activations_ptr: *const Q8KBlock,
        activations_len: usize,
        sb_per_row: usize,
        use_avx2: bool,
    },
    MixedQuant {
        qtype: QuantType,
        weights_ptr: *const u8,
        weights_len: usize,
        row_bytes: usize,
        in_dim: usize,
        use_avx2: bool,
        activations_ptr: *const f32,
        activations_len: usize,
    },
    CptcTrellis {
        weights_ptr: *const u8,
        weights_len: usize,
        row_bytes: usize,
        in_dim: usize,
        activations_ptr: *const f32,
        activations_len: usize,
    },
    GqaDecode {
        spec: AttentionSpec,
        precision: KvPrecision,
        seq_len: usize,
        q_ptr: *const f32,
        q_len: usize,
        keys_ptr: *const u8,
        keys_len: usize,
        values_ptr: *const u8,
        values_len: usize,
        splits: usize,
        task_stride: usize,
        use_avx2: bool,
    },
}

/// Immutable description of one active row-parallel dispatch.
///
/// Exclusive `&mut self` on `RowWorkerPool::execute_*` guarantees at most one active
/// `DispatchTask` at any instant; all input/output pointers remain valid until
/// `done_count == bg_total`, and each worker writes strictly disjoint row ranges.
struct DispatchTask {
    payload: TaskPayload,
    output_ptr: *mut f32,
    total_rows: usize,
    k: usize,
    active_threads: usize,
}

// SAFETY: `DispatchTask` is immutable during dispatch, points to shared immutable inputs,
// and partitions `output_ptr` into strictly disjoint row indices across worker slots.
unsafe impl Sync for DispatchTask {}
unsafe impl Send for DispatchTask {}

struct PoolShared {
    epoch: AtomicU64,
    done_count: AtomicUsize,
    shutdown: AtomicBool,
    worker_panicked: AtomicBool,
    worker_failed: AtomicBool,
    task_ptr: AtomicPtr<DispatchTask>,
    sleeping: Vec<AtomicBool>,
}

/// Persistent row-parallel worker pool with zero locks and zero hot-path allocations.
#[derive(Debug)]
pub(crate) struct RowWorkerPool {
    num_threads: usize,
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
    threads: Vec<Thread>,
}

impl std::fmt::Debug for PoolShared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolShared")
            .field("epoch", &self.epoch.load(Ordering::Relaxed))
            .field("workers", &self.sleeping.len())
            .finish()
    }
}

impl RowWorkerPool {
    /// Creates a persistent pool using `num_threads` total threads (caller + `num_threads - 1`
    /// background workers). `num_threads == 0` is clamped to `1`.
    pub fn new(num_threads: usize) -> Result<Self, std::io::Error> {
        let num_threads = num_threads.max(1);
        let bg_count = num_threads - 1;

        let mut sleeping = Vec::with_capacity(bg_count);
        for _ in 0..bg_count {
            sleeping.push(AtomicBool::new(false));
        }

        let shared = Arc::new(PoolShared {
            epoch: AtomicU64::new(0),
            done_count: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            worker_panicked: AtomicBool::new(false),
            worker_failed: AtomicBool::new(false),
            task_ptr: AtomicPtr::new(core::ptr::null_mut()),
            sleeping,
        });

        let mut handles: Vec<JoinHandle<()>> = Vec::with_capacity(bg_count);
        let mut threads: Vec<Thread> = Vec::with_capacity(bg_count);
        for worker_idx in 0..bg_count {
            let shared_clone = Arc::clone(&shared);
            let worker_slot = worker_idx + 1;
            match thread::Builder::new()
                .name(format!("fwe-cpu-{worker_slot}"))
                .spawn(move || worker_loop(worker_idx, worker_slot, shared_clone))
            {
                Ok(handle) => {
                    threads.push(handle.thread().clone());
                    handles.push(handle);
                }
                Err(err) => {
                    shared.shutdown.store(true, Ordering::SeqCst);
                    for t in &threads {
                        t.unpark();
                    }
                    for h in handles {
                        let _ = h.join();
                    }
                    return Err(err);
                }
            }
        }

        Ok(Self {
            num_threads,
            shared,
            handles,
            threads,
        })
    }

    #[must_use]
    pub const fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Executes `eval_rows_k_col` across `[0..total_rows)` in parallel using up to `num_threads`.
    ///
    /// Taking `&mut self` statically enforces single-caller exclusivity with zero runtime locks.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_rows(
        &mut self,
        weight_blocks: &[Iq4XsBlock],
        activation_blocks: &[Q8KBlock],
        sb_per_row: usize,
        total_rows: usize,
        k: usize,
        use_avx2: bool,
        output: &mut [f32],
    ) -> Result<(), BackendError> {
        if total_rows == 0 || sb_per_row == 0 || k == 0 || k > MAX_BATCH_COLUMNS {
            return Err(BackendError::InvalidCapability(
                "invalid row/column geometry for CPU dispatch",
            ));
        }
        let req_weights =
            total_rows
                .checked_mul(sb_per_row)
                .ok_or(BackendError::InvalidCapability(
                    "weight slice size overflow",
                ))?;
        if weight_blocks.len() < req_weights {
            return Err(BackendError::WeightSliceLengthMismatch {
                expected: req_weights,
                actual: weight_blocks.len(),
            });
        }
        let req_acts = k
            .checked_mul(sb_per_row)
            .ok_or(BackendError::InvalidCapability(
                "activation slice size overflow",
            ))?;
        if activation_blocks.len() < req_acts {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: req_acts,
                actual: activation_blocks.len(),
            });
        }
        let req_out = k
            .checked_mul(total_rows)
            .ok_or(BackendError::InvalidCapability(
                "output slice size overflow",
            ))?;
        if output.len() < req_out {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: req_out,
                actual: output.len(),
            });
        }

        let active_threads = self
            .num_threads
            .min(total_rows / MIN_ROWS_PER_WORKER)
            .max(1);

        if active_threads <= 1 || self.threads.is_empty() {
            eval_rows_k_col(
                weight_blocks,
                activation_blocks,
                sb_per_row,
                0,
                total_rows,
                total_rows,
                k,
                use_avx2,
                output,
            );
            return Ok(());
        }

        let task = DispatchTask {
            payload: TaskPayload::Iq4Xs {
                weights_ptr: weight_blocks.as_ptr(),
                weights_len: req_weights,
                activations_ptr: activation_blocks.as_ptr(),
                activations_len: req_acts,
                sb_per_row,
                use_avx2,
            },
            output_ptr: output.as_mut_ptr(),
            total_rows,
            k,
            active_threads,
        };
        self.dispatch_task(task)
    }

    /// Executes block-streaming mixed-quant GGML K-column matmul across `[0..total_rows)`
    /// on the persistent worker pool with zero heap allocation and zero locks.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_mixed_rows(
        &mut self,
        qtype: QuantType,
        raw_weights: &[u8],
        in_dim: usize,
        total_rows: usize,
        k: usize,
        use_avx2: bool,
        activations: &[f32],
        output: &mut [f32],
    ) -> Result<(), BackendError> {
        if total_rows == 0 || in_dim == 0 || k == 0 || k > MAX_BATCH_COLUMNS {
            return Err(BackendError::InvalidCapability(
                "invalid row/column geometry for mixed-quant CPU dispatch",
            ));
        }
        let row_bytes = qtype.row_bytes(in_dim).map_err(|_| {
            BackendError::InvalidCapability("input dim not aligned to GGML quant block size")
        })?;
        let req_weights =
            total_rows
                .checked_mul(row_bytes)
                .ok_or(BackendError::InvalidCapability(
                    "mixed-quant weight slice size overflow",
                ))?;
        if raw_weights.len() < req_weights {
            return Err(BackendError::WeightSliceLengthMismatch {
                expected: req_weights,
                actual: raw_weights.len(),
            });
        }
        let req_acts = k
            .checked_mul(in_dim)
            .ok_or(BackendError::InvalidCapability(
                "mixed-quant activation slice size overflow",
            ))?;
        if activations.len() < req_acts {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: req_acts,
                actual: activations.len(),
            });
        }
        let req_out = k
            .checked_mul(total_rows)
            .ok_or(BackendError::InvalidCapability(
                "mixed-quant output slice size overflow",
            ))?;
        if output.len() < req_out {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: req_out,
                actual: output.len(),
            });
        }

        let active_threads = self
            .num_threads
            .min(total_rows / MIN_ROWS_PER_WORKER)
            .max(1);

        if active_threads <= 1 || self.threads.is_empty() {
            let mut row_cols = [0.0_f32; MAX_BATCH_COLUMNS];
            for row in 0..total_rows {
                let row_slice = &raw_weights[row * row_bytes..(row + 1) * row_bytes];
                dot_mixed_row_k_columns(
                    qtype,
                    row_slice,
                    in_dim,
                    k,
                    use_avx2,
                    activations,
                    &mut row_cols,
                )
                .map_err(|_| {
                    BackendError::InvalidCapability("mixed-quant row dequantization failed")
                })?;
                for col in 0..k {
                    output[col * total_rows + row] = row_cols[col];
                }
            }
            return Ok(());
        }

        let task = DispatchTask {
            payload: TaskPayload::MixedQuant {
                qtype,
                weights_ptr: raw_weights.as_ptr(),
                weights_len: req_weights,
                row_bytes,
                in_dim,
                use_avx2,
                activations_ptr: activations.as_ptr(),
                activations_len: req_acts,
            },
            output_ptr: output.as_mut_ptr(),
            total_rows,
            k,
            active_threads,
        };
        self.dispatch_task(task)
    }

    /// Executes a 2-bit CPTC 8-state trellis matrix across `total_rows` and `k` columns
    /// (`1..=MAX_BATCH_COLUMNS`) in parallel across the worker pool with zero allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_cptc_rows(
        &mut self,
        encoded_weights: &[u8],
        in_dim: usize,
        total_rows: usize,
        k: usize,
        activations: &[f32],
        output: &mut [f32],
    ) -> Result<(), BackendError> {
        if total_rows == 0 || k == 0 || k > MAX_BATCH_COLUMNS {
            return Err(BackendError::InvalidCapability(
                "invalid CPTC row count or column batch width",
            ));
        }
        let row_bytes = cptc_row_bytes(in_dim)
            .map_err(|_| BackendError::InvalidCapability("invalid CPTC inner dimension"))?;
        let req_weights =
            total_rows
                .checked_mul(row_bytes)
                .ok_or(BackendError::InvalidCapability(
                    "CPTC weight byte count overflow",
                ))?;
        let req_acts = k
            .checked_mul(in_dim)
            .ok_or(BackendError::InvalidCapability(
                "CPTC activation count overflow",
            ))?;
        let req_out = k
            .checked_mul(total_rows)
            .ok_or(BackendError::InvalidCapability(
                "CPTC output count overflow",
            ))?;
        if encoded_weights.len() < req_weights {
            return Err(BackendError::WeightSliceLengthMismatch {
                expected: req_weights,
                actual: encoded_weights.len(),
            });
        }
        if activations.len() < req_acts {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: req_acts,
                actual: activations.len(),
            });
        }
        if output.len() < req_out {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: req_out,
                actual: output.len(),
            });
        }

        let active_threads = self
            .num_threads
            .min(total_rows / MIN_ROWS_PER_WORKER)
            .max(1);
        if active_threads <= 1 || self.threads.is_empty() {
            let mut row_cols = [0.0_f32; MAX_BATCH_COLUMNS];
            for row in 0..total_rows {
                let row_slice = &encoded_weights[row * row_bytes..(row + 1) * row_bytes];
                dot_cptc_row_k_columns(
                    row_slice,
                    in_dim,
                    k,
                    &activations[..req_acts],
                    &mut row_cols[..k],
                )
                .map_err(|_| BackendError::InvalidCapability("CPTC trellis row decode failed"))?;
                for col in 0..k {
                    output[col * total_rows + row] = row_cols[col];
                }
            }
            return Ok(());
        }

        let task = DispatchTask {
            payload: TaskPayload::CptcTrellis {
                weights_ptr: encoded_weights.as_ptr(),
                weights_len: req_weights,
                row_bytes,
                in_dim,
                activations_ptr: activations.as_ptr(),
                activations_len: req_acts,
            },
            output_ptr: output.as_mut_ptr(),
            total_rows,
            k,
            active_threads,
        };
        self.dispatch_task(task)
    }

    /// Executes `num_kv_heads * splits` online Flash-Decoding GQA chunks across the worker pool,
    /// writing disjoint `[max, sum, acc[0..head_dim]]` records into `partials`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_gqa_partials(
        &mut self,
        spec: AttentionSpec,
        q_normed: &[f32],
        kv_cache: KvCacheView<'_>,
        splits: usize,
        task_stride: usize,
        use_avx2: bool,
        partials: &mut [f32],
    ) -> Result<(), BackendError> {
        if kv_cache.spec() != spec {
            return Err(BackendError::InvalidCapability(
                "KV cache attention spec does not match requested spec",
            ));
        }
        let q_dim = spec
            .num_attention_heads()
            .checked_mul(spec.head_dim())
            .ok_or(BackendError::InvalidCapability("GQA q_dim overflow"))?;
        if q_normed.len() != q_dim {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: q_dim,
                actual: q_normed.len(),
            });
        }
        let min_task_stride = crate::gqa_x86::partial_head_stride(spec.head_dim())
            .and_then(|s| spec.query_heads_per_kv().checked_mul(s))
            .ok_or(BackendError::InvalidCapability("GQA task_stride overflow"))?;
        if splits == 0 || task_stride < min_task_stride {
            return Err(BackendError::InvalidCapability(
                "invalid GQA splits or partial stride",
            ));
        }
        let seq_len = kv_cache.seq_len();
        if splits.checked_mul(seq_len).is_none() {
            return Err(BackendError::InvalidCapability(
                "GQA split position arithmetic overflow",
            ));
        }
        let total_tasks = spec
            .num_key_value_heads()
            .checked_mul(splits)
            .ok_or(BackendError::InvalidCapability("GQA task count overflow"))?;
        let req_partials =
            total_tasks
                .checked_mul(task_stride)
                .ok_or(BackendError::InvalidCapability(
                    "GQA partials buffer overflow",
                ))?;
        if total_tasks == 0 || partials.len() < req_partials {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: req_partials,
                actual: partials.len(),
            });
        }
        let active_threads = self.num_threads.min(total_tasks).max(1);
        if active_threads <= 1 || self.threads.is_empty() {
            for task_idx in 0..total_tasks {
                let kv_h = task_idx / splits;
                let s = task_idx % splits;
                let pos_start = (s * seq_len) / splits;
                let pos_end = ((s + 1) * seq_len) / splits;
                let dst = &mut partials[task_idx * task_stride..(task_idx + 1) * task_stride];
                if !eval_gqa_kv_chunk(
                    spec, q_normed, kv_cache, kv_h, pos_start, pos_end, use_avx2, dst,
                ) {
                    return Err(BackendError::InvalidCapability("host GQA step failed"));
                }
            }
            return Ok(());
        }

        let (precision, keys_ptr, keys_len, values_ptr, values_len) = match kv_cache.raw_storage() {
            KvRawStorage::F32 { keys, values } => (
                KvPrecision::F32,
                keys.as_ptr().cast::<u8>(),
                keys.len(),
                values.as_ptr().cast::<u8>(),
                values.len(),
            ),
            KvRawStorage::F16 { keys, values } => (
                KvPrecision::F16,
                keys.as_ptr().cast::<u8>(),
                keys.len(),
                values.as_ptr().cast::<u8>(),
                values.len(),
            ),
            KvRawStorage::Q8_0 { keys, values } => (
                KvPrecision::Q8_0,
                keys.as_ptr(),
                keys.len(),
                values.as_ptr(),
                values.len(),
            ),
        };
        let task = DispatchTask {
            payload: TaskPayload::GqaDecode {
                spec,
                precision,
                seq_len,
                q_ptr: q_normed.as_ptr(),
                q_len: q_normed.len(),
                keys_ptr,
                keys_len,
                values_ptr,
                values_len,
                splits,
                task_stride,
                use_avx2,
            },
            output_ptr: partials.as_mut_ptr(),
            total_rows: total_tasks,
            k: 1,
            active_threads,
        };
        self.dispatch_task(task)
    }

    fn dispatch_task(&mut self, task: DispatchTask) -> Result<(), BackendError> {
        let bg_total = self.threads.len();
        let active_threads = task.active_threads;
        let total_rows = task.total_rows;

        // Guard guarantees we always wait for every background worker before returning
        // and clear `task_ptr` so borrowed slices cannot dangle even on unwind.
        struct JoinGuard<'a> {
            shared: &'a PoolShared,
            bg_total: usize,
        }
        impl Drop for JoinGuard<'_> {
            fn drop(&mut self) {
                while self.shared.done_count.load(Ordering::Acquire) < self.bg_total {
                    hint::spin_loop();
                }
                self.shared
                    .task_ptr
                    .store(core::ptr::null_mut(), Ordering::Release);
            }
        }

        // Derive pointer from shared `&task` so caller and workers share immutable borrows cleanly.
        let task_ref = &task;
        self.shared
            .task_ptr
            .store(core::ptr::from_ref(task_ref).cast_mut(), Ordering::Release);
        self.shared.done_count.store(0, Ordering::Release);
        self.shared.worker_panicked.store(false, Ordering::Release);
        self.shared.worker_failed.store(false, Ordering::Release);

        {
            let _guard = JoinGuard {
                shared: &self.shared,
                bg_total,
            };

            // Dekker SeqCst release of new epoch, then unpark any sleeping background workers.
            self.shared.epoch.fetch_add(1, Ordering::SeqCst);
            for (i, thread) in self.threads.iter().enumerate() {
                if self.shared.sleeping[i].load(Ordering::SeqCst) {
                    thread.unpark();
                }
            }

            // Caller thread executes slice 0 immediately.
            let (start, end) = row_partition(0, active_threads, total_rows);
            if start < end {
                // SAFETY: caller owns slice 0 (`[start..end)`), disjoint from workers `1..active_threads`.
                let ok = unsafe { run_worker_slice(task_ref, start, end) };
                if !ok {
                    self.shared.worker_failed.store(true, Ordering::Release);
                }
            }
            // `_guard` drops here, joining all `bg_total` workers and clearing `task_ptr`.
        }

        if self.shared.worker_panicked.load(Ordering::Acquire) {
            return Err(BackendError::HardwareUnavailable(
                "CPU worker thread panicked during execution",
            ));
        }
        if self.shared.worker_failed.load(Ordering::Acquire) {
            let msg = match task.payload {
                TaskPayload::Iq4Xs { .. } => "IQ4_XS worker execution failed",
                TaskPayload::MixedQuant { .. } => {
                    "mixed-quant row dequantization or finiteness check failed"
                }
                TaskPayload::CptcTrellis { .. } => {
                    "CPTC trellis row decode or finiteness check failed"
                }
                TaskPayload::GqaDecode { .. } => "host GQA step failed",
            };
            return Err(BackendError::InvalidCapability(msg));
        }
        Ok(())
    }
}

impl Drop for RowWorkerPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        for thread in &self.threads {
            thread.unpark();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

#[inline]
const fn row_partition(slot: usize, total_slots: usize, total_rows: usize) -> (usize, usize) {
    if slot >= total_slots {
        return (total_rows, total_rows);
    }
    let base = total_rows / total_slots;
    let rem = total_rows % total_slots;
    let start = slot * base + if slot < rem { slot } else { rem };
    let len = base + if slot < rem { 1 } else { 0 };
    (start, start + len)
}

fn worker_loop(worker_idx: usize, worker_slot: usize, shared: Arc<PoolShared>) {
    let mut seen_epoch: u64 = 0;

    loop {
        let mut spins = 0u32;
        let next_epoch = loop {
            let cur = shared.epoch.load(Ordering::Acquire);
            if cur != seen_epoch {
                break cur;
            }
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            if spins < WORKER_SPIN_ITERS {
                spins += 1;
                hint::spin_loop();
            } else {
                // Dekker fence: publish sleeping=true with SeqCst before rechecking epoch/shutdown.
                shared.sleeping[worker_idx].store(true, Ordering::SeqCst);
                let cur2 = shared.epoch.load(Ordering::SeqCst);
                if cur2 != seen_epoch {
                    shared.sleeping[worker_idx].store(false, Ordering::Release);
                    break cur2;
                }
                if shared.shutdown.load(Ordering::SeqCst) {
                    shared.sleeping[worker_idx].store(false, Ordering::Release);
                    return;
                }
                thread::park();
                shared.sleeping[worker_idx].store(false, Ordering::Release);
                spins = 0;
            }
        };

        seen_epoch = next_epoch;
        let ptr = shared.task_ptr.load(Ordering::Acquire);
        if !ptr.is_null() {
            let result = catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: caller holds `&mut self` and keeps `DispatchTask` and its backing
                // slices alive until `done_count == bg_total`; this worker only writes its
                // disjoint `[start..end)` row range.
                unsafe {
                    let task = &*ptr;
                    let (start, end) =
                        row_partition(worker_slot, task.active_threads, task.total_rows);
                    if start < end {
                        let ok = run_worker_slice(task, start, end);
                        if !ok {
                            shared.worker_failed.store(true, Ordering::Release);
                        }
                    }
                }
            }));
            if result.is_err() {
                shared.worker_panicked.store(true, Ordering::Release);
            }
        }
        // Always signal completion even on unwind so caller never deadlocks.
        shared.done_count.fetch_add(1, Ordering::Release);
    }
}

/// Executes `[row_start..row_end)` directly into the disjoint rows of `task.output_ptr`.
///
/// Returns `false` if any row fails dequantization or produces a non-finite accumulator.
///
/// # Safety
/// - Input pointers inside `task.payload` must remain valid for their validated lengths.
/// - No other thread may read or write `output_ptr[col * total_rows + r]` for `r in row_start..row_end`
///   and `col in 0..task.k` concurrently.
unsafe fn run_worker_slice(task: &DispatchTask, row_start: usize, row_end: usize) -> bool {
    let k = task.k;
    // Small stack tile avoids overlapping `&mut [f32]` aliasing across column-major strides.
    const STACK_TILE_ROWS: usize = 64;

    match task.payload {
        TaskPayload::Iq4Xs {
            weights_ptr,
            weights_len,
            activations_ptr,
            activations_len,
            sb_per_row,
            use_avx2,
        } => {
            let mut tile_buf = [0.0_f32; STACK_TILE_ROWS * MAX_BATCH_COLUMNS];
            // SAFETY: `RowWorkerPool::execute_rows` validated lengths with `checked_mul` before dispatch.
            let weights = unsafe { core::slice::from_raw_parts(weights_ptr, weights_len) };
            let activations =
                unsafe { core::slice::from_raw_parts(activations_ptr, activations_len) };

            let mut r = row_start;
            while r < row_end {
                let tile_rows = (row_end - r).min(STACK_TILE_ROWS);
                let tile_out = &mut tile_buf[..k * tile_rows];
                let tile_weights = &weights[r * sb_per_row..(r + tile_rows) * sb_per_row];

                eval_rows_k_col(
                    tile_weights,
                    activations,
                    sb_per_row,
                    0,
                    tile_rows,
                    tile_rows,
                    k,
                    use_avx2,
                    tile_out,
                );

                for col in 0..k {
                    let src = &tile_out[col * tile_rows..(col + 1) * tile_rows];
                    let dst_offset = col * task.total_rows + r;
                    // SAFETY: `[dst_offset .. dst_offset + tile_rows)` belongs exclusively to `[row_start..row_end)`.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            src.as_ptr(),
                            task.output_ptr.add(dst_offset),
                            tile_rows,
                        );
                    }
                }
                r += tile_rows;
            }
            true
        }
        TaskPayload::MixedQuant {
            qtype,
            weights_ptr,
            weights_len,
            row_bytes,
            in_dim,
            use_avx2,
            activations_ptr,
            activations_len,
        } => {
            let mut tile_buf = [0.0_f32; STACK_TILE_ROWS * MAX_BATCH_COLUMNS];
            // SAFETY: `RowWorkerPool::execute_mixed_rows` validated lengths with `checked_mul`.
            let weights = unsafe { core::slice::from_raw_parts(weights_ptr, weights_len) };
            let activations =
                unsafe { core::slice::from_raw_parts(activations_ptr, activations_len) };
            let mut row_cols = [0.0_f32; MAX_BATCH_COLUMNS];
            let mut all_ok = true;

            let mut r = row_start;
            while r < row_end {
                let tile_rows = (row_end - r).min(STACK_TILE_ROWS);
                for local_r in 0..tile_rows {
                    let row = r + local_r;
                    let row_slice = &weights[row * row_bytes..(row + 1) * row_bytes];
                    if dot_mixed_row_k_columns(
                        qtype,
                        row_slice,
                        in_dim,
                        k,
                        use_avx2,
                        activations,
                        &mut row_cols,
                    )
                    .is_err()
                    {
                        all_ok = false;
                        row_cols[..k].fill(f32::NAN);
                    }
                    for col in 0..k {
                        tile_buf[col * tile_rows + local_r] = row_cols[col];
                    }
                }
                for col in 0..k {
                    let src = &tile_buf[col * tile_rows..(col + 1) * tile_rows];
                    let dst_offset = col * task.total_rows + r;
                    // SAFETY: `[dst_offset .. dst_offset + tile_rows)` belongs exclusively to `[row_start..row_end)`.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            src.as_ptr(),
                            task.output_ptr.add(dst_offset),
                            tile_rows,
                        );
                    }
                }
                r += tile_rows;
            }
            all_ok
        }
        TaskPayload::CptcTrellis {
            weights_ptr,
            weights_len,
            row_bytes,
            in_dim,
            activations_ptr,
            activations_len,
        } => {
            // SAFETY: `execute_cptc_rows` validated all lengths and `JoinGuard` keeps slices alive
            // until all workers finish; `[row_start..row_end)` maps to strictly disjoint output rows.
            let weights = unsafe { core::slice::from_raw_parts(weights_ptr, weights_len) };
            let activations =
                unsafe { core::slice::from_raw_parts(activations_ptr, activations_len) };
            let mut row_cols = [0.0_f32; MAX_BATCH_COLUMNS];
            let mut all_ok = true;
            for row in row_start..row_end {
                let row_slice = &weights[row * row_bytes..(row + 1) * row_bytes];
                if dot_cptc_row_k_columns(row_slice, in_dim, k, activations, &mut row_cols[..k])
                    .is_err()
                {
                    all_ok = false;
                    continue;
                }
                for (col, &val) in row_cols.iter().enumerate().take(k) {
                    // SAFETY: `(col, row)` is unique to this worker because `row in row_start..row_end`.
                    unsafe {
                        *task.output_ptr.add(col * task.total_rows + row) = val;
                    }
                }
            }
            all_ok
        }
        TaskPayload::GqaDecode {
            spec,
            precision,
            seq_len,
            q_ptr,
            q_len,
            keys_ptr,
            keys_len,
            values_ptr,
            values_len,
            splits,
            task_stride,
            use_avx2,
        } => {
            // SAFETY: `execute_gqa_partials` validated all input/output slices and `JoinGuard`
            // keeps them alive until all workers complete; `[row_start..row_end)` maps to
            // strictly disjoint `[task_idx * task_stride..(task_idx + 1) * task_stride)` outputs.
            let q_normed = unsafe { core::slice::from_raw_parts(q_ptr, q_len) };
            let view_res = match precision {
                KvPrecision::F32 => {
                    let k =
                        unsafe { core::slice::from_raw_parts(keys_ptr.cast::<f32>(), keys_len) };
                    let v = unsafe {
                        core::slice::from_raw_parts(values_ptr.cast::<f32>(), values_len)
                    };
                    KvCacheView::new(spec, k, v, seq_len)
                }
                KvPrecision::F16 => {
                    let k =
                        unsafe { core::slice::from_raw_parts(keys_ptr.cast::<u16>(), keys_len) };
                    let v = unsafe {
                        core::slice::from_raw_parts(values_ptr.cast::<u16>(), values_len)
                    };
                    KvCacheView::new_f16(spec, k, v, seq_len)
                }
                KvPrecision::Q8_0 => {
                    let k = unsafe { core::slice::from_raw_parts(keys_ptr, keys_len) };
                    let v = unsafe { core::slice::from_raw_parts(values_ptr, values_len) };
                    KvCacheView::new_q8_0(spec, k, v, seq_len)
                }
            };
            let Ok(kv_view) = view_res else {
                return false;
            };
            let mut all_ok = true;
            for task_idx in row_start..row_end {
                let kv_h = task_idx / splits;
                let s = task_idx % splits;
                let pos_start = (s * seq_len) / splits;
                let pos_end = ((s + 1) * seq_len) / splits;
                // SAFETY: `task_idx` is unique to this worker in `[row_start..row_end)`.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        task.output_ptr.add(task_idx * task_stride),
                        task_stride,
                    )
                };
                if !eval_gqa_kv_chunk(
                    spec, q_normed, kv_view, kv_h, pos_start, pos_end, use_avx2, dst,
                ) {
                    all_ok = false;
                }
            }
            all_ok
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_core::quant::QK_K;

    #[test]
    fn row_partition_covers_all_rows_disjointly() {
        for total in [1usize, 7, 64, 127, 1024] {
            for threads in [1usize, 2, 4, 8] {
                let mut cursor = 0;
                for slot in 0..threads {
                    let (s, e) = row_partition(slot, threads, total);
                    assert_eq!(s, cursor);
                    assert!(e >= s);
                    cursor = e;
                }
                assert_eq!(cursor, total);
            }
        }
    }

    #[test]
    fn worker_pool_matches_single_thread_bit_for_bit() -> Result<(), Box<dyn std::error::Error>> {
        // 300 rows on 4 threads (> 64-row stack tile per worker) exercises multi-tile loops.
        let rows = 300usize;
        let sb_per_row = 4usize;
        let k = 3usize;

        let mut weights = Vec::with_capacity(rows * sb_per_row);
        for r in 0..rows {
            for b in 0..sb_per_row {
                let mut qs = [0u8; 128];
                for (i, byte) in qs.iter_mut().enumerate() {
                    *byte = (((r * 5 + b * 7 + i * 3) & 0x0f) as u8)
                        | ((((r * 11 + b + i * 5) & 0x0f) as u8) << 4);
                }
                weights.push(Iq4XsBlock::from_parts(
                    0x3800,
                    0x55aa,
                    [0x12, 0x34, 0x56, 0x78],
                    qs,
                ));
            }
        }
        let mut acts = Vec::with_capacity(k * sb_per_row);
        for c in 0..k {
            for b in 0..sb_per_row {
                let mut raw = [0.0_f32; QK_K];
                for (i, v) in raw.iter_mut().enumerate() {
                    *v = (((i + c * 19 + b * 11) as f32) - 100.0) * 0.01;
                }
                acts.push(Q8KBlock::quantize(&raw)?);
            }
        }

        let mut pool1 = RowWorkerPool::new(1)?;
        let mut pool4 = RowWorkerPool::new(4)?;
        let mut out1 = vec![0.0_f32; k * rows];
        let mut out4 = vec![0.0_f32; k * rows];

        pool1.execute_rows(&weights, &acts, sb_per_row, rows, k, true, &mut out1)?;
        for _ in 0..5 {
            pool4.execute_rows(&weights, &acts, sb_per_row, rows, k, true, &mut out4)?;
            for (i, (&a, &b)) in out1.iter().zip(out4.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "mismatch at idx {i}");
            }
        }
        Ok(())
    }

    #[test]
    fn mixed_quant_pool_matches_single_thread_and_propagates_non_finite()
    -> Result<(), Box<dyn std::error::Error>> {
        let rows = 300usize;
        let in_dim = 256usize;
        let k = 3usize;
        let row_bytes = QuantType::Q4K.row_bytes(in_dim)?;
        let mut raw = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            let blk = &mut raw[r * row_bytes..(r + 1) * row_bytes];
            blk[0..2].copy_from_slice(&0x3400u16.to_le_bytes());
            blk[2..4].copy_from_slice(&0x3000u16.to_le_bytes());
            for (i, b) in blk[4..].iter_mut().enumerate() {
                *b = ((r * 7 + i * 13) & 0xff) as u8;
            }
        }
        let mut acts = vec![0.0_f32; k * in_dim];
        for (i, v) in acts.iter_mut().enumerate() {
            *v = ((i as f32) * 0.03).sin();
        }

        let mut pool1 = RowWorkerPool::new(1)?;
        let mut pool4 = RowWorkerPool::new(4)?;
        let mut out1 = vec![0.0_f32; k * rows];
        let mut out4 = vec![0.0_f32; k * rows];

        pool1.execute_mixed_rows(
            QuantType::Q4K,
            &raw,
            in_dim,
            rows,
            k,
            true,
            &acts,
            &mut out1,
        )?;
        pool4.execute_mixed_rows(
            QuantType::Q4K,
            &raw,
            in_dim,
            rows,
            k,
            true,
            &acts,
            &mut out4,
        )?;
        for (i, (&a, &b)) in out1.iter().zip(out4.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "mixed mismatch at {i}");
        }

        // Inject NaN activation: both single-thread and multi-thread must reject symmetrically.
        acts[17] = f32::NAN;
        assert!(
            pool1
                .execute_mixed_rows(
                    QuantType::Q4K,
                    &raw,
                    in_dim,
                    rows,
                    k,
                    true,
                    &acts,
                    &mut out1
                )
                .is_err()
        );
        assert!(
            pool4
                .execute_mixed_rows(
                    QuantType::Q4K,
                    &raw,
                    in_dim,
                    rows,
                    k,
                    true,
                    &acts,
                    &mut out4
                )
                .is_err()
        );
        Ok(())
    }
}
