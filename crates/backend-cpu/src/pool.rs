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
use fwe_core::ops::silu;
use fwe_core::quant::{IQ4_XS_BLOCK_BYTES, Iq4XsBlock, Q8KBlock, QK_K};
use fwe_core::tensor::MAX_BATCH_COLUMNS;

use crate::MoeExpertMatrix;
use crate::gqa_x86::eval_gqa_kv_chunk;
use crate::scalar_fma_x86::{HalfType, dot_half_rows_k_columns};
use crate::simd_mixed_x86::{dot_mixed_row_k_columns, dot_mixed_row_k_columns_mapped};
use crate::simd_x86::{eval_rows_k_col, eval_rows_k_col_mapped};

/// Post-task spin iterations (~0.15 ms) bridging adjacent matmuls within one FFN/MoE block
/// before workers park so idle periods and non-CPU stages burn zero background CPU.
const WORKER_SPIN_ITERS: u32 = 4096;

/// Prewake spin iterations (~1.2 ms) keeping prewoken workers hot across the preceding GPU
/// stage (`hc_ffn` / `moe_router`) until the CPU dispatch arrives, while re-parking cleanly if
/// no dispatch claims them.
const PREWAKE_SPIN_ITERS: u32 = 32_768;

/// Bit 63 of `PoolShared::state`: signals all workers to exit.
const STATE_SHUTDOWN: u64 = 1u64 << 63;

/// Low 12 bits of `PoolShared::state` and `PoolShared::wake_state` hold the active/prewoken
/// background worker count (`0..=MAX_BG_WORKERS`), leaving 51 bits for the monotonic epoch.
const STATE_EPOCH_SHIFT: u32 = 12;
const STATE_ACTIVE_MASK: u64 = (1u64 << STATE_EPOCH_SHIFT) - 1;
const MAX_BG_WORKERS: usize = STATE_ACTIVE_MASK as usize;
const MAX_DISPATCH_EPOCH: u64 = (1u64 << (63 - STATE_EPOCH_SHIFT)) - 1;

/// Minimum row count per thread before engaging background workers.
const MIN_ROWS_PER_WORKER: usize = 8;

/// Type-erased read-only pointer view of a validated 3D MoE expert matrix for parallel dispatch.
#[derive(Clone, Copy)]
enum MoeMatrixPtr {
    Iq4Xs {
        ptr: *const Iq4XsBlock,
        len: usize,
        rows_per_expert: usize,
        sb_per_row: usize,
    },
    Iq4XsRecords {
        records_ptr: *const &'static [u8],
        num_experts: usize,
        byte_offset: usize,
        sb_per_row: usize,
    },
    Mixed {
        qtype: QuantType,
        ptr: *const u8,
        len: usize,
        rows_per_expert: usize,
        row_bytes: usize,
    },
    MixedRecords {
        qtype: QuantType,
        records_ptr: *const &'static [u8],
        num_experts: usize,
        byte_offset: usize,
        row_bytes: usize,
    },
}

impl MoeMatrixPtr {
    #[inline]
    const fn is_iq4_xs(&self) -> bool {
        matches!(self, Self::Iq4Xs { .. } | Self::Iq4XsRecords { .. })
    }

    #[inline]
    const fn iq4_xs_sb_per_row(&self) -> Option<usize> {
        match *self {
            Self::Iq4Xs { sb_per_row, .. } | Self::Iq4XsRecords { sb_per_row, .. } => {
                Some(sb_per_row)
            }
            Self::Mixed { .. } | Self::MixedRecords { .. } => None,
        }
    }
}

/// Payload describing either AVX2 IQ4_XS x Q8_K, mixed GGML quant, CPTC, GQA, fused MoE, or
/// caller-supplied per-index dispatch.
enum TaskPayload {
    /// Calls `call(i)` exactly once for every `i` in `0..total_rows`.
    Indexed { call: *const (dyn Fn(usize) + Sync) },
    /// Quantizes flat super-block `i` (column `i / sb_per_row`, block `i % sb_per_row`) of
    /// column-major f32 activations with column stride `in_dim` into `out_ptr[i]`.
    QuantizeQ8K {
        input_ptr: *const f32,
        input_len: usize,
        in_dim: usize,
        sb_per_row: usize,
        out_ptr: *mut Q8KBlock,
    },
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
    MoeGateUpSwiglu {
        gate: MoeMatrixPtr,
        gate_row_offset: usize,
        up: MoeMatrixPtr,
        up_row_offset: usize,
        in_dim: usize,
        ff: usize,
        expert_indices_ptr: *const usize,
        top_k: usize,
        x_f32_ptr: *const f32,
        x_q8k_ptr: *const Q8KBlock,
        x_q8k_len: usize,
        use_avx2: bool,
    },
    MoeDownWeightedSum {
        down: MoeMatrixPtr,
        ff: usize,
        expert_indices_ptr: *const usize,
        expert_weights_ptr: *const f32,
        top_k: usize,
        hidden_f32_ptr: *const f32,
        hidden_f32_len: usize,
        hidden_q8k_ptr: *const Q8KBlock,
        hidden_q8k_len: usize,
        sb_per_slot: usize,
        use_avx2: bool,
    },
    MoeBatchGateUpSwiglu {
        gate: MoeMatrixPtr,
        gate_row_offset: usize,
        up: MoeMatrixPtr,
        up_row_offset: usize,
        in_dim: usize,
        ff: usize,
        first_row: usize,
        unique_experts_ptr: *const usize,
        n_uniq: usize,
        group_offsets_ptr: *const usize,
        group_slots_ptr: *const usize,
        slot_cols_ptr: *const u32,
        total_slots: usize,
        x_f32_ptr: *const f32,
        x_f32_len: usize,
        x_q8k_ptr: *const Q8KBlock,
        x_q8k_len: usize,
        use_avx2: bool,
    },
    MoeBatchDownWeightedSum {
        down: MoeMatrixPtr,
        ff: usize,
        out_dim: usize,
        top_k: usize,
        k: usize,
        unique_experts_ptr: *const usize,
        n_uniq: usize,
        group_offsets_ptr: *const usize,
        group_slots_ptr: *const usize,
        slot_ids_ptr: *const u32,
        total_slots: usize,
        expert_weights_ptr: *const f32,
        hidden_f32_ptr: *const f32,
        hidden_f32_len: usize,
        hidden_q8k_ptr: *const Q8KBlock,
        hidden_q8k_len: usize,
        use_avx2: bool,
    },
    MoeBatchSubsetDownSlots {
        down: MoeMatrixPtr,
        ff: usize,
        out_dim: usize,
        unique_experts_ptr: *const usize,
        n_uniq: usize,
        group_offsets_ptr: *const usize,
        group_slots_ptr: *const usize,
        slot_ids_ptr: *const u32,
        active_slots: usize,
        hidden_f32_ptr: *const f32,
        hidden_f32_len: usize,
        hidden_q8k_ptr: *const Q8KBlock,
        hidden_q8k_len: usize,
        use_avx2: bool,
    },
}

/// Immutable description of one active row-parallel dispatch.
///
/// Exclusive `&mut self` on `RowWorkerPool::execute_*` guarantees at most one active
/// `DispatchTask` at any instant; all input/output pointers remain valid until
/// `done_count == active_threads - 1`, and each active worker writes strictly disjoint row ranges.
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
    /// Packed `STATE_SHUTDOWN | (epoch << STATE_EPOCH_SHIFT) | active_bg`.
    state: AtomicU64,
    /// Packed `(wake_epoch << STATE_EPOCH_SHIFT) | wake_bg`.
    wake_state: AtomicU64,
    done_count: AtomicUsize,
    worker_panicked: AtomicBool,
    worker_failed: AtomicBool,
    task_ptr: AtomicPtr<DispatchTask>,
    sleeping: Vec<AtomicBool>,
    #[cfg(test)]
    wake_events: Vec<AtomicU64>,
    #[cfg(test)]
    task_events: Vec<AtomicU64>,
}

/// Persistent row-parallel worker pool with zero locks and zero hot-path allocations.
#[derive(Debug)]
pub(crate) struct RowWorkerPool {
    num_threads: usize,
    epoch: u64,
    wake_epoch: u64,
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
    threads: Vec<Thread>,
}

impl std::fmt::Debug for PoolShared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = self.state.load(Ordering::Relaxed);
        f.debug_struct("PoolShared")
            .field("epoch", &((s & !STATE_SHUTDOWN) >> STATE_EPOCH_SHIFT))
            .field("active_bg", &(s & STATE_ACTIVE_MASK))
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
        if bg_count > MAX_BG_WORKERS {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "worker pool thread count exceeds maximum",
            ));
        }

        let mut sleeping = Vec::with_capacity(bg_count);
        for _ in 0..bg_count {
            sleeping.push(AtomicBool::new(false));
        }

        let shared = Arc::new(PoolShared {
            state: AtomicU64::new(0),
            wake_state: AtomicU64::new(0),
            done_count: AtomicUsize::new(0),
            worker_panicked: AtomicBool::new(false),
            worker_failed: AtomicBool::new(false),
            task_ptr: AtomicPtr::new(core::ptr::null_mut()),
            sleeping,
            #[cfg(test)]
            wake_events: (0..bg_count).map(|_| AtomicU64::new(0)).collect(),
            #[cfg(test)]
            task_events: (0..bg_count).map(|_| AtomicU64::new(0)).collect(),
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
                    shared.state.store(STATE_SHUTDOWN, Ordering::SeqCst);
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
            epoch: 0,
            wake_epoch: 0,
            shared,
            handles,
            threads,
        })
    }

    /// Wakes the leading `active_threads.saturating_sub(1)` background workers ahead of an
    /// upcoming CPU dispatch so kernel wake and core C-state exit overlap the preceding stage.
    ///
    /// Prewoken workers spin up to `PREWAKE_SPIN_ITERS` and park again if no task claims them.
    pub fn prewake(&mut self, active_threads: usize) {
        let wake_bg = active_threads.saturating_sub(1).min(self.threads.len());
        if wake_bg == 0 {
            return;
        }
        self.wake_epoch = if self.wake_epoch >= MAX_DISPATCH_EPOCH {
            1
        } else {
            self.wake_epoch + 1
        };
        let packed = (self.wake_epoch << STATE_EPOCH_SHIFT) | (wake_bg as u64);
        self.shared.wake_state.store(packed, Ordering::SeqCst);
        for (i, thread) in self.threads[..wake_bg].iter().enumerate() {
            if self.shared.sleeping[i].load(Ordering::SeqCst) {
                thread.unpark();
            }
        }
    }

    /// Wakes all background workers ahead of a full-width dispatch.
    pub fn prewake_all(&mut self) {
        self.prewake(self.num_threads);
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn sleeping_worker_count(&self) -> usize {
        self.shared
            .sleeping
            .iter()
            .filter(|s| s.load(Ordering::SeqCst))
            .count()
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
            if let Some(half) = HalfType::from_quant(qtype) {
                return dot_half_rows_k_columns(
                    half,
                    &raw_weights[..req_weights],
                    in_dim,
                    total_rows,
                    k,
                    use_avx2,
                    activations,
                    output,
                    total_rows,
                )
                .map_err(|_| {
                    BackendError::InvalidCapability("mixed-quant row dequantization failed")
                });
            }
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

    /// Calls `call(i)` exactly once for every `i in 0..n`, spreading contiguous index ranges over
    /// up to `num_threads` threads. Returns after every call has finished.
    pub fn execute_indexed(
        &mut self,
        n: usize,
        call: &(dyn Fn(usize) + Sync),
    ) -> Result<(), BackendError> {
        if n == 0 {
            return Ok(());
        }
        let active_threads = self.num_threads.min(n).max(1);
        if active_threads <= 1 || self.threads.is_empty() {
            for i in 0..n {
                call(i);
            }
            return Ok(());
        }
        // SAFETY: only the trait-object lifetime is erased; `dispatch_task` joins every worker
        // and clears `task_ptr` before returning, so no worker can call it after `call` expires.
        let call: *const (dyn Fn(usize) + Sync) = unsafe {
            core::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync)>(
                core::ptr::from_ref(call),
            )
        };
        let task = DispatchTask {
            payload: TaskPayload::Indexed { call },
            output_ptr: core::ptr::null_mut(),
            total_rows: n,
            k: 1,
            active_threads,
        };
        self.dispatch_task(task)
    }

    /// Quantizes `k` column-major activation columns (stride `in_dim`) into `sb_per_row` Q8_K
    /// super-blocks each, writing column `c` block `b` to `out[c * sb_per_row + b]`.
    ///
    /// Super-blocks are independent, so contiguous flat block ranges go to the worker slots and
    /// the result is bit-identical to quantizing them in order on one thread. Requires exact
    /// lengths: `input.len() == k * in_dim` and `out.len() == k * sb_per_row`.
    pub fn execute_quantize_q8k(
        &mut self,
        input: &[f32],
        in_dim: usize,
        k: usize,
        sb_per_row: usize,
        out: &mut [Q8KBlock],
    ) -> Result<(), BackendError> {
        if sb_per_row
            .checked_mul(QK_K)
            .is_none_or(|covered| covered > in_dim)
        {
            return Err(BackendError::InvalidCapability(
                "Q8_K super-blocks exceed the activation column width",
            ));
        }
        let req_in = k
            .checked_mul(in_dim)
            .ok_or(BackendError::InvalidCapability(
                "activation slice size overflow",
            ))?;
        if input.len() != req_in {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: req_in,
                actual: input.len(),
            });
        }
        let total_blocks = k
            .checked_mul(sb_per_row)
            .ok_or(BackendError::InvalidCapability("Q8_K block count overflow"))?;
        if out.len() != total_blocks {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: total_blocks,
                actual: out.len(),
            });
        }
        if total_blocks == 0 {
            return Ok(());
        }

        // One super-block per thread is already a win on a 16-thread pool: a 256-value block
        // costs ~0.8 us to quantize, a dispatch to spinning workers ~1 us, and handing out two
        // or more blocks beat keeping them on the caller at every width and column count
        // measured. Only a lone block stays on the calling thread.
        let active_threads = self.num_threads.min(total_blocks);

        if active_threads <= 1 || self.threads.is_empty() {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = quantize_q8k_flat_block(input, in_dim, sb_per_row, i)
                    .ok_or(BackendError::InvalidCapability(Q8K_QUANTIZE_FAILED))?;
            }
            return Ok(());
        }

        let task = DispatchTask {
            payload: TaskPayload::QuantizeQ8K {
                input_ptr: input.as_ptr(),
                input_len: input.len(),
                in_dim,
                sb_per_row,
                out_ptr: out.as_mut_ptr(),
            },
            output_ptr: core::ptr::null_mut(),
            total_rows: total_blocks,
            k: 1,
            active_threads,
        };
        self.dispatch_task(task)
    }

    /// Executes fused multi-expert MoE `gate + up + SwiGLU` across `expert_indices` in a single
    /// dispatch (`total_items = top_k * ff`).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_moe_gate_up_swiglu(
        &mut self,
        gate_mat: MoeExpertMatrix<'_>,
        gate_expert_rows: usize,
        gate_row_offset: usize,
        up_mat: MoeExpertMatrix<'_>,
        up_expert_rows: usize,
        up_row_offset: usize,
        in_dim: usize,
        ff: usize,
        num_experts: usize,
        expert_indices: &[usize],
        x_f32: &[f32],
        x_q8k: Option<&[Q8KBlock]>,
        use_avx2: bool,
        hidden_out: &mut [f32],
    ) -> Result<(), BackendError> {
        let top_k = expert_indices.len();
        if top_k == 0 || ff == 0 || in_dim == 0 || num_experts == 0 {
            return Err(BackendError::InvalidCapability(
                "invalid geometry for fused MoE gate+up dispatch",
            ));
        }
        if x_f32.len() != in_dim {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: in_dim,
                actual: x_f32.len(),
            });
        }
        let total_items = top_k
            .checked_mul(ff)
            .ok_or(BackendError::InvalidCapability(
                "fused MoE gate+up item count overflow",
            ))?;
        if hidden_out.len() != total_items {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: total_items,
                actual: hidden_out.len(),
            });
        }
        if gate_row_offset
            .checked_add(ff)
            .is_none_or(|e| e > gate_expert_rows)
            || up_row_offset
                .checked_add(ff)
                .is_none_or(|e| e > up_expert_rows)
        {
            return Err(BackendError::InvalidCapability(
                "fused MoE gate+up row offset exceeds expert height",
            ));
        }
        for &exp in expert_indices {
            if exp >= num_experts {
                return Err(BackendError::InvalidCapability(
                    "MoE expert index out of bounds",
                ));
            }
        }
        let gate = validate_moe_matrix(gate_mat, in_dim, gate_expert_rows, num_experts)?;
        let up = validate_moe_matrix(up_mat, in_dim, up_expert_rows, num_experts)?;
        let needs_q8k = gate.is_iq4_xs() || up.is_iq4_xs();
        let (x_q8k_ptr, x_q8k_len) = if needs_q8k {
            let req_sb = in_dim / QK_K;
            let q = x_q8k.ok_or(BackendError::InvalidCapability(
                "missing Q8_K activation buffer for IQ4_XS MoE gate+up",
            ))?;
            if q.len() < req_sb {
                return Err(BackendError::ActivationSliceLengthMismatch {
                    expected: req_sb,
                    actual: q.len(),
                });
            }
            (q.as_ptr(), req_sb)
        } else {
            (core::ptr::null(), 0)
        };

        let active_threads = self
            .num_threads
            .min(total_items / MIN_ROWS_PER_WORKER)
            .max(1);

        let task = DispatchTask {
            payload: TaskPayload::MoeGateUpSwiglu {
                gate,
                gate_row_offset,
                up,
                up_row_offset,
                in_dim,
                ff,
                expert_indices_ptr: expert_indices.as_ptr(),
                top_k,
                x_f32_ptr: x_f32.as_ptr(),
                x_q8k_ptr,
                x_q8k_len,
                use_avx2,
            },
            output_ptr: hidden_out.as_mut_ptr(),
            total_rows: total_items,
            k: 1,
            active_threads,
        };

        if active_threads <= 1 || self.threads.is_empty() {
            // SAFETY: all input/output pointers and lengths were validated above.
            let ok = unsafe { run_worker_slice(&task, 0, total_items) };
            return if ok {
                Ok(())
            } else {
                Err(BackendError::InvalidCapability(
                    "fused MoE gate+up SwiGLU execution or finiteness check failed",
                ))
            };
        }
        self.dispatch_task(task)
    }

    /// Executes fused multi-expert MoE `down` projection and weighted sum across `expert_indices`
    /// in a single dispatch (`total_rows = out_dim`), preserving exact slot summation order.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_moe_down_weighted_sum(
        &mut self,
        down_mat: MoeExpertMatrix<'_>,
        ff: usize,
        out_dim: usize,
        num_experts: usize,
        expert_indices: &[usize],
        expert_weights: &[f32],
        hidden_f32: &[f32],
        hidden_q8k: Option<&[Q8KBlock]>,
        use_avx2: bool,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        let top_k = expert_indices.len();
        if top_k == 0 || ff == 0 || out_dim == 0 || num_experts == 0 {
            return Err(BackendError::InvalidCapability(
                "invalid geometry for fused MoE down dispatch",
            ));
        }
        if expert_weights.len() != top_k {
            return Err(BackendError::InvalidCapability(
                "MoE expert_indices and expert_weights length mismatch",
            ));
        }
        for (&exp, &w) in expert_indices.iter().zip(expert_weights.iter()) {
            if exp >= num_experts {
                return Err(BackendError::InvalidCapability(
                    "MoE expert index out of bounds",
                ));
            }
            if !w.is_finite() {
                return Err(BackendError::InvalidCapability(
                    "non-finite MoE routing weight",
                ));
            }
        }
        let expected_hidden = top_k
            .checked_mul(ff)
            .ok_or(BackendError::InvalidCapability(
                "fused MoE hidden slice size overflow",
            ))?;
        if hidden_f32.len() != expected_hidden {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: expected_hidden,
                actual: hidden_f32.len(),
            });
        }
        if out.len() != out_dim {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: out_dim,
                actual: out.len(),
            });
        }
        let down = validate_moe_matrix(down_mat, ff, out_dim, num_experts)?;
        let (hidden_q8k_ptr, hidden_q8k_len, sb_per_slot) = match down.iq4_xs_sb_per_row() {
            Some(sb_per_row) => {
                let req_sb =
                    top_k
                        .checked_mul(sb_per_row)
                        .ok_or(BackendError::InvalidCapability(
                            "fused MoE down Q8_K length overflow",
                        ))?;
                let q = hidden_q8k.ok_or(BackendError::InvalidCapability(
                    "missing Q8_K hidden buffer for IQ4_XS MoE down",
                ))?;
                if q.len() < req_sb {
                    return Err(BackendError::ActivationSliceLengthMismatch {
                        expected: req_sb,
                        actual: q.len(),
                    });
                }
                (q.as_ptr(), req_sb, sb_per_row)
            }
            None => (core::ptr::null(), 0, 0),
        };

        let active_threads = self.num_threads.min(out_dim / MIN_ROWS_PER_WORKER).max(1);

        let task = DispatchTask {
            payload: TaskPayload::MoeDownWeightedSum {
                down,
                ff,
                expert_indices_ptr: expert_indices.as_ptr(),
                expert_weights_ptr: expert_weights.as_ptr(),
                top_k,
                hidden_f32_ptr: hidden_f32.as_ptr(),
                hidden_f32_len: expected_hidden,
                hidden_q8k_ptr,
                hidden_q8k_len,
                sb_per_slot,
                use_avx2,
            },
            output_ptr: out.as_mut_ptr(),
            total_rows: out_dim,
            k: 1,
            active_threads,
        };

        if active_threads <= 1 || self.threads.is_empty() {
            // SAFETY: all input/output pointers and lengths were validated above.
            let ok = unsafe { run_worker_slice(&task, 0, out_dim) };
            return if ok {
                Ok(())
            } else {
                Err(BackendError::InvalidCapability(
                    "fused MoE down execution or finiteness check failed",
                ))
            };
        }
        self.dispatch_task(task)
    }

    /// Executes K-column expert-grouped MoE `gate + up + SwiGLU` for intermediate rows
    /// `[first_row..ff)` in a single worker-pool dispatch
    /// (`total_items = unique_experts.len() * (ff - first_row)`), reading each shared expert
    /// weight row once into L1 cache across all columns that routed to it. Rows
    /// `[0..first_row)` of `hidden_out` are left untouched for another device to fill.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_moe_batch_gate_up_swiglu(
        &mut self,
        gate_mat: MoeExpertMatrix<'_>,
        gate_expert_rows: usize,
        gate_row_offset: usize,
        up_mat: MoeExpertMatrix<'_>,
        up_expert_rows: usize,
        up_row_offset: usize,
        in_dim: usize,
        ff: usize,
        first_row: usize,
        num_experts: usize,
        k: usize,
        top_k: usize,
        unique_experts: &[usize],
        group_offsets: &[usize],
        group_slots: &[usize],
        slot_cols: &[u32],
        x_f32: &[f32],
        x_q8k: Option<&[Q8KBlock]>,
        use_avx2: bool,
        hidden_out: &mut [f32],
    ) -> Result<(), BackendError> {
        if k == 0 || top_k == 0 || ff == 0 || in_dim == 0 || num_experts == 0 || first_row >= ff {
            return Err(BackendError::InvalidCapability(
                "invalid geometry for batched MoE gate+up dispatch",
            ));
        }
        let total_slots = k
            .checked_mul(top_k)
            .ok_or(BackendError::InvalidCapability("MoE batch slot overflow"))?;
        validate_moe_batch_groups(
            unique_experts,
            group_offsets,
            group_slots,
            total_slots,
            num_experts,
        )?;
        if slot_cols.len() < total_slots {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: total_slots,
                actual: slot_cols.len(),
            });
        }
        // The activation-column map must agree with the validated slot CSR entry for entry:
        // a stale or misbuilt map would otherwise read the wrong token column silently.
        if slot_cols[..total_slots]
            .iter()
            .zip(group_slots)
            .any(|(&c, &s)| c as usize != s / top_k)
        {
            return Err(BackendError::InvalidCapability(
                "MoE batch slot_cols map disagrees with the slot CSR",
            ));
        }
        let expected_x = k
            .checked_mul(in_dim)
            .ok_or(BackendError::InvalidCapability("MoE batch x overflow"))?;
        if x_f32.len() != expected_x {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: expected_x,
                actual: x_f32.len(),
            });
        }
        let expected_hidden = total_slots
            .checked_mul(ff)
            .ok_or(BackendError::InvalidCapability("MoE batch hidden overflow"))?;
        if hidden_out.len() != expected_hidden {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: expected_hidden,
                actual: hidden_out.len(),
            });
        }
        if gate_row_offset
            .checked_add(ff)
            .is_none_or(|e| e > gate_expert_rows)
            || up_row_offset
                .checked_add(ff)
                .is_none_or(|e| e > up_expert_rows)
        {
            return Err(BackendError::InvalidCapability(
                "batched MoE gate+up row offset exceeds expert height",
            ));
        }
        let gate = validate_moe_matrix(gate_mat, in_dim, gate_expert_rows, num_experts)?;
        let up = validate_moe_matrix(up_mat, in_dim, up_expert_rows, num_experts)?;
        let needs_q8k = gate.is_iq4_xs() || up.is_iq4_xs();
        let (x_q8k_ptr, x_q8k_len) = if needs_q8k {
            let sb = in_dim / QK_K;
            let req = k
                .checked_mul(sb)
                .ok_or(BackendError::InvalidCapability("MoE batch Q8_K overflow"))?;
            let q = x_q8k.ok_or(BackendError::InvalidCapability(
                "missing Q8_K activation buffer for IQ4_XS batched MoE gate+up",
            ))?;
            if q.len() < req {
                return Err(BackendError::ActivationSliceLengthMismatch {
                    expected: req,
                    actual: q.len(),
                });
            }
            (q.as_ptr(), req)
        } else {
            (core::ptr::null(), 0)
        };

        let n_uniq = unique_experts.len();
        let total_items = n_uniq
            .checked_mul(ff - first_row)
            .ok_or(BackendError::InvalidCapability("MoE batch item overflow"))?;
        let active_threads = self
            .num_threads
            .min(total_items / MIN_ROWS_PER_WORKER)
            .max(1);

        let task = DispatchTask {
            payload: TaskPayload::MoeBatchGateUpSwiglu {
                gate,
                gate_row_offset,
                up,
                up_row_offset,
                in_dim,
                ff,
                first_row,
                unique_experts_ptr: unique_experts.as_ptr(),
                n_uniq,
                group_offsets_ptr: group_offsets.as_ptr(),
                group_slots_ptr: group_slots.as_ptr(),
                slot_cols_ptr: slot_cols.as_ptr(),
                total_slots,
                x_f32_ptr: x_f32.as_ptr(),
                x_f32_len: expected_x,
                x_q8k_ptr,
                x_q8k_len,
                use_avx2,
            },
            output_ptr: hidden_out.as_mut_ptr(),
            total_rows: total_items,
            k,
            active_threads,
        };
        if active_threads <= 1 || self.threads.is_empty() {
            // SAFETY: all pointers, group partitions, and lengths were validated above.
            let ok = unsafe { run_worker_slice(&task, 0, total_items) };
            return if ok {
                Ok(())
            } else {
                Err(BackendError::InvalidCapability(
                    "batched MoE gate+up SwiGLU execution or finiteness check failed",
                ))
            };
        }
        self.dispatch_task(task)
    }

    /// Executes K-column expert-grouped MoE `down` projection and weighted sum in a single
    /// worker-pool dispatch (`total_rows = out_dim`), sharing each `down` weight row across
    /// overlapping experts while accumulating each column's output in exact `0..top_k` slot order
    /// (bit-identical to sequential `K=1` execution).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_moe_batch_down_weighted_sum(
        &mut self,
        down_mat: MoeExpertMatrix<'_>,
        ff: usize,
        out_dim: usize,
        num_experts: usize,
        k: usize,
        top_k: usize,
        unique_experts: &[usize],
        group_offsets: &[usize],
        group_slots: &[usize],
        slot_ids: &[u32],
        expert_weights: &[f32],
        hidden_f32: &[f32],
        hidden_q8k: Option<&[Q8KBlock]>,
        use_avx2: bool,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        if k == 0 || top_k == 0 || ff == 0 || out_dim == 0 || num_experts == 0 {
            return Err(BackendError::InvalidCapability(
                "invalid geometry for batched MoE down dispatch",
            ));
        }
        let total_slots = k
            .checked_mul(top_k)
            .ok_or(BackendError::InvalidCapability("MoE batch slot overflow"))?;
        validate_moe_batch_groups(
            unique_experts,
            group_offsets,
            group_slots,
            total_slots,
            num_experts,
        )?;
        if slot_ids.len() < total_slots {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: total_slots,
                actual: slot_ids.len(),
            });
        }
        // The activation-column map must agree with the validated slot CSR entry for entry:
        // a stale or misbuilt map would otherwise read the wrong slot's hidden state silently.
        if slot_ids[..total_slots]
            .iter()
            .zip(group_slots)
            .any(|(&c, &s)| c as usize != s)
        {
            return Err(BackendError::InvalidCapability(
                "MoE batch slot_ids map disagrees with the slot CSR",
            ));
        }
        if expert_weights.len() != total_slots {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: total_slots,
                actual: expert_weights.len(),
            });
        }
        if !expert_weights.iter().all(|w| w.is_finite()) {
            return Err(BackendError::InvalidCapability(
                "non-finite MoE expert weight in batched down dispatch",
            ));
        }
        let expected_hidden = total_slots
            .checked_mul(ff)
            .ok_or(BackendError::InvalidCapability("MoE batch hidden overflow"))?;
        if hidden_f32.len() != expected_hidden {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: expected_hidden,
                actual: hidden_f32.len(),
            });
        }
        let expected_out = k
            .checked_mul(out_dim)
            .ok_or(BackendError::InvalidCapability("MoE batch out overflow"))?;
        if out.len() != expected_out {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: expected_out,
                actual: out.len(),
            });
        }
        let down = validate_moe_matrix(down_mat, ff, out_dim, num_experts)?;
        let (hidden_q8k_ptr, hidden_q8k_len) =
            match down.iq4_xs_sb_per_row() {
                Some(sb_per_row) => {
                    let req = total_slots.checked_mul(sb_per_row).ok_or(
                        BackendError::InvalidCapability("MoE batch hidden Q8_K overflow"),
                    )?;
                    let q = hidden_q8k.ok_or(BackendError::InvalidCapability(
                        "missing Q8_K hidden buffer for IQ4_XS batched MoE down",
                    ))?;
                    if q.len() < req {
                        return Err(BackendError::ActivationSliceLengthMismatch {
                            expected: req,
                            actual: q.len(),
                        });
                    }
                    (q.as_ptr(), req)
                }
                None => (core::ptr::null(), 0),
            };

        let active_threads = self.num_threads.min(out_dim / MIN_ROWS_PER_WORKER).max(1);
        let task = DispatchTask {
            payload: TaskPayload::MoeBatchDownWeightedSum {
                down,
                ff,
                out_dim,
                top_k,
                k,
                unique_experts_ptr: unique_experts.as_ptr(),
                n_uniq: unique_experts.len(),
                group_offsets_ptr: group_offsets.as_ptr(),
                group_slots_ptr: group_slots.as_ptr(),
                slot_ids_ptr: slot_ids.as_ptr(),
                total_slots,
                expert_weights_ptr: expert_weights.as_ptr(),
                hidden_f32_ptr: hidden_f32.as_ptr(),
                hidden_f32_len: expected_hidden,
                hidden_q8k_ptr,
                hidden_q8k_len,
                use_avx2,
            },
            output_ptr: out.as_mut_ptr(),
            total_rows: out_dim,
            k,
            active_threads,
        };
        if active_threads <= 1 || self.threads.is_empty() {
            // SAFETY: all pointers, group partitions, and lengths were validated above.
            let ok = unsafe { run_worker_slice(&task, 0, out_dim) };
            return if ok {
                Ok(())
            } else {
                Err(BackendError::InvalidCapability(
                    "batched MoE down execution or finiteness check failed",
                ))
            };
        }
        self.dispatch_task(task)
    }

    /// Executes K-column expert-grouped MoE `gate + up + SwiGLU` over a subset of routed slots
    /// (`group_slots.len() <= k * top_k`), writing `hidden_out[slot * ff + r]` only for the slots
    /// in `group_slots`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_moe_subset_gate_up_swiglu(
        &mut self,
        gate_mat: MoeExpertMatrix<'_>,
        gate_expert_rows: usize,
        gate_row_offset: usize,
        up_mat: MoeExpertMatrix<'_>,
        up_expert_rows: usize,
        up_row_offset: usize,
        in_dim: usize,
        ff: usize,
        num_experts: usize,
        k: usize,
        top_k: usize,
        unique_experts: &[usize],
        group_offsets: &[usize],
        group_slots: &[usize],
        slot_cols: &[u32],
        x_f32: &[f32],
        x_q8k: Option<&[Q8KBlock]>,
        use_avx2: bool,
        hidden_out: &mut [f32],
    ) -> Result<(), BackendError> {
        if group_slots.is_empty() {
            return Ok(());
        }
        if k == 0 || top_k == 0 || ff == 0 || in_dim == 0 || num_experts == 0 {
            return Err(BackendError::InvalidCapability(
                "invalid geometry for subset MoE gate+up dispatch",
            ));
        }
        let total_slots = k
            .checked_mul(top_k)
            .ok_or(BackendError::InvalidCapability("MoE subset slot overflow"))?;
        validate_moe_subset_groups(
            unique_experts,
            group_offsets,
            group_slots,
            total_slots,
            num_experts,
        )?;
        let active_slots = group_slots.len();
        if slot_cols.len() < active_slots {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: active_slots,
                actual: slot_cols.len(),
            });
        }
        if slot_cols[..active_slots]
            .iter()
            .zip(group_slots)
            .any(|(&c, &s)| c as usize != s / top_k)
        {
            return Err(BackendError::InvalidCapability(
                "MoE subset slot_cols map disagrees with the slot CSR",
            ));
        }
        let expected_x = k
            .checked_mul(in_dim)
            .ok_or(BackendError::InvalidCapability("MoE subset x overflow"))?;
        if x_f32.len() != expected_x {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: expected_x,
                actual: x_f32.len(),
            });
        }
        let expected_hidden =
            total_slots
                .checked_mul(ff)
                .ok_or(BackendError::InvalidCapability(
                    "MoE subset hidden overflow",
                ))?;
        if hidden_out.len() != expected_hidden {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: expected_hidden,
                actual: hidden_out.len(),
            });
        }
        if gate_row_offset
            .checked_add(ff)
            .is_none_or(|e| e > gate_expert_rows)
            || up_row_offset
                .checked_add(ff)
                .is_none_or(|e| e > up_expert_rows)
        {
            return Err(BackendError::InvalidCapability(
                "subset MoE gate+up row offset exceeds expert height",
            ));
        }
        let gate = validate_moe_matrix(gate_mat, in_dim, gate_expert_rows, num_experts)?;
        let up = validate_moe_matrix(up_mat, in_dim, up_expert_rows, num_experts)?;
        let needs_q8k = gate.is_iq4_xs() || up.is_iq4_xs();
        let (x_q8k_ptr, x_q8k_len) = if needs_q8k {
            let sb = in_dim / QK_K;
            let req = k
                .checked_mul(sb)
                .ok_or(BackendError::InvalidCapability("MoE subset Q8_K overflow"))?;
            let q = x_q8k.ok_or(BackendError::InvalidCapability(
                "missing Q8_K activation buffer for IQ4_XS subset MoE gate+up",
            ))?;
            if q.len() < req {
                return Err(BackendError::ActivationSliceLengthMismatch {
                    expected: req,
                    actual: q.len(),
                });
            }
            (q.as_ptr(), req)
        } else {
            (core::ptr::null(), 0)
        };

        let n_uniq = unique_experts.len();
        let total_items = n_uniq
            .checked_mul(ff)
            .ok_or(BackendError::InvalidCapability("MoE subset item overflow"))?;
        let active_threads = self
            .num_threads
            .min(total_items / MIN_ROWS_PER_WORKER)
            .max(1);

        let task = DispatchTask {
            payload: TaskPayload::MoeBatchGateUpSwiglu {
                gate,
                gate_row_offset,
                up,
                up_row_offset,
                in_dim,
                ff,
                first_row: 0,
                unique_experts_ptr: unique_experts.as_ptr(),
                n_uniq,
                group_offsets_ptr: group_offsets.as_ptr(),
                group_slots_ptr: group_slots.as_ptr(),
                slot_cols_ptr: slot_cols.as_ptr(),
                total_slots: active_slots,
                x_f32_ptr: x_f32.as_ptr(),
                x_f32_len: expected_x,
                x_q8k_ptr,
                x_q8k_len,
                use_avx2,
            },
            output_ptr: hidden_out.as_mut_ptr(),
            total_rows: total_items,
            k,
            active_threads,
        };
        if active_threads <= 1 || self.threads.is_empty() {
            // SAFETY: all pointers, disjoint slot CSR partitions, and lengths were validated above.
            let ok = unsafe { run_worker_slice(&task, 0, total_items) };
            return if ok {
                Ok(())
            } else {
                Err(BackendError::InvalidCapability(
                    "subset MoE gate+up SwiGLU execution or finiteness check failed",
                ))
            };
        }
        self.dispatch_task(task)
    }

    /// Executes K-column expert-grouped MoE `down` projection over a subset of routed slots
    /// (`group_slots.len() <= k * top_k`), writing unweighted `slot_down_out[slot * out_dim + row]`
    /// for each slot in `group_slots`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_moe_subset_down_slots(
        &mut self,
        down_mat: MoeExpertMatrix<'_>,
        ff: usize,
        out_dim: usize,
        num_experts: usize,
        k: usize,
        top_k: usize,
        unique_experts: &[usize],
        group_offsets: &[usize],
        group_slots: &[usize],
        slot_ids: &[u32],
        hidden_f32: &[f32],
        hidden_q8k: Option<&[Q8KBlock]>,
        use_avx2: bool,
        slot_down_out: &mut [f32],
    ) -> Result<(), BackendError> {
        if group_slots.is_empty() {
            return Ok(());
        }
        if k == 0 || top_k == 0 || ff == 0 || out_dim == 0 || num_experts == 0 {
            return Err(BackendError::InvalidCapability(
                "invalid geometry for subset MoE down dispatch",
            ));
        }
        let total_slots = k
            .checked_mul(top_k)
            .ok_or(BackendError::InvalidCapability("MoE subset slot overflow"))?;
        validate_moe_subset_groups(
            unique_experts,
            group_offsets,
            group_slots,
            total_slots,
            num_experts,
        )?;
        let active_slots = group_slots.len();
        if slot_ids.len() < active_slots {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: active_slots,
                actual: slot_ids.len(),
            });
        }
        if slot_ids[..active_slots]
            .iter()
            .zip(group_slots)
            .any(|(&c, &s)| c as usize != s)
        {
            return Err(BackendError::InvalidCapability(
                "MoE subset slot_ids map disagrees with the slot CSR",
            ));
        }
        let expected_hidden =
            total_slots
                .checked_mul(ff)
                .ok_or(BackendError::InvalidCapability(
                    "MoE subset hidden overflow",
                ))?;
        if hidden_f32.len() != expected_hidden {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: expected_hidden,
                actual: hidden_f32.len(),
            });
        }
        let expected_slot_out =
            total_slots
                .checked_mul(out_dim)
                .ok_or(BackendError::InvalidCapability(
                    "MoE subset slot_down_out overflow",
                ))?;
        if slot_down_out.len() != expected_slot_out {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: expected_slot_out,
                actual: slot_down_out.len(),
            });
        }
        let down = validate_moe_matrix(down_mat, ff, out_dim, num_experts)?;
        let (hidden_q8k_ptr, hidden_q8k_len) =
            match down.iq4_xs_sb_per_row() {
                Some(sb_per_row) => {
                    let req = total_slots.checked_mul(sb_per_row).ok_or(
                        BackendError::InvalidCapability("MoE subset hidden Q8_K overflow"),
                    )?;
                    let q = hidden_q8k.ok_or(BackendError::InvalidCapability(
                        "missing Q8_K hidden buffer for IQ4_XS subset MoE down",
                    ))?;
                    if q.len() < req {
                        return Err(BackendError::ActivationSliceLengthMismatch {
                            expected: req,
                            actual: q.len(),
                        });
                    }
                    (q.as_ptr(), req)
                }
                None => (core::ptr::null(), 0),
            };

        let active_threads = self.num_threads.min(out_dim / MIN_ROWS_PER_WORKER).max(1);
        let task = DispatchTask {
            payload: TaskPayload::MoeBatchSubsetDownSlots {
                down,
                ff,
                out_dim,
                unique_experts_ptr: unique_experts.as_ptr(),
                n_uniq: unique_experts.len(),
                group_offsets_ptr: group_offsets.as_ptr(),
                group_slots_ptr: group_slots.as_ptr(),
                slot_ids_ptr: slot_ids.as_ptr(),
                active_slots,
                hidden_f32_ptr: hidden_f32.as_ptr(),
                hidden_f32_len: expected_hidden,
                hidden_q8k_ptr,
                hidden_q8k_len,
                use_avx2,
            },
            output_ptr: slot_down_out.as_mut_ptr(),
            total_rows: out_dim,
            k,
            active_threads,
        };
        if active_threads <= 1 || self.threads.is_empty() {
            // SAFETY: all pointers, disjoint slot CSR partitions, and lengths were validated above.
            let ok = unsafe { run_worker_slice(&task, 0, out_dim) };
            return if ok {
                Ok(())
            } else {
                Err(BackendError::InvalidCapability(
                    "subset MoE down execution or finiteness check failed",
                ))
            };
        }
        self.dispatch_task(task)
    }

    fn dispatch_task(&mut self, mut task: DispatchTask) -> Result<(), BackendError> {
        let total_rows = task.total_rows;
        let active_threads = task
            .active_threads
            .min(total_rows)
            .min(self.num_threads)
            .max(1);
        task.active_threads = active_threads;

        if active_threads <= 1 || self.threads.is_empty() {
            // SAFETY: caller validated all input/output slices across `[0..total_rows)`.
            let ok = unsafe { run_worker_slice(&task, 0, total_rows) };
            return if ok {
                Ok(())
            } else {
                Err(BackendError::InvalidCapability(task_failure_message(
                    &task.payload,
                )))
            };
        }
        if self.epoch >= MAX_DISPATCH_EPOCH {
            return Err(BackendError::InvalidCapability(
                "worker pool dispatch epoch exhausted",
            ));
        }
        let active_bg = active_threads - 1;

        // Guard guarantees we always wait for every active background worker (`0..active_bg`)
        // before returning and clear `task_ptr` so borrowed slices cannot dangle even on unwind.
        // Inactive workers (`active_bg..bg_total`) neither dereference `task_ptr` nor increment
        // `done_count`.
        struct JoinGuard<'a> {
            shared: &'a PoolShared,
            active_bg: usize,
        }
        impl Drop for JoinGuard<'_> {
            fn drop(&mut self) {
                while self.shared.done_count.load(Ordering::Acquire) < self.active_bg {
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
        self.epoch += 1;
        let packed_state = (self.epoch << STATE_EPOCH_SHIFT) | (active_bg as u64);

        {
            let _guard = JoinGuard {
                shared: &self.shared,
                active_bg,
            };

            // Dekker SeqCst release of `(epoch, active_bg)`, then unpark only sleeping active workers.
            self.shared.state.store(packed_state, Ordering::SeqCst);
            for (i, thread) in self.threads[..active_bg].iter().enumerate() {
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
            // `_guard` drops here, joining the `active_bg` active workers and clearing `task_ptr`.
        }

        if self.shared.worker_panicked.load(Ordering::Acquire) {
            return Err(BackendError::HardwareUnavailable(
                "CPU worker thread panicked during execution",
            ));
        }
        if self.shared.worker_failed.load(Ordering::Acquire) {
            return Err(BackendError::InvalidCapability(task_failure_message(
                &task.payload,
            )));
        }
        Ok(())
    }
}

const fn task_failure_message(payload: &TaskPayload) -> &'static str {
    match payload {
        TaskPayload::Indexed { .. } => "indexed worker execution failed",
        TaskPayload::QuantizeQ8K { .. } => Q8K_QUANTIZE_FAILED,
        TaskPayload::Iq4Xs { .. } => "IQ4_XS worker execution failed",
        TaskPayload::MixedQuant { .. } => {
            "mixed-quant row dequantization or finiteness check failed"
        }
        TaskPayload::CptcTrellis { .. } => "CPTC trellis row decode or finiteness check failed",
        TaskPayload::GqaDecode { .. } => "host GQA step failed",
        TaskPayload::MoeGateUpSwiglu { .. } => {
            "fused MoE gate+up SwiGLU execution or finiteness check failed"
        }
        TaskPayload::MoeDownWeightedSum { .. } => {
            "fused MoE down execution or finiteness check failed"
        }
        TaskPayload::MoeBatchGateUpSwiglu { .. } => {
            "batched MoE gate+up SwiGLU execution or finiteness check failed"
        }
        TaskPayload::MoeBatchDownWeightedSum { .. } => {
            "batched MoE down execution or finiteness check failed"
        }
        TaskPayload::MoeBatchSubsetDownSlots { .. } => {
            "subset MoE down execution or finiteness check failed"
        }
    }
}

impl Drop for RowWorkerPool {
    fn drop(&mut self) {
        self.shared.state.store(STATE_SHUTDOWN, Ordering::SeqCst);
        for thread in &self.threads {
            thread.unpark();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

const Q8K_QUANTIZE_FAILED: &str = "Q8_K activation quantization failed (non-finite input)";

/// Quantizes flat super-block `i` of column-major activations with column stride `in_dim`.
/// Returns `None` when the block holds a non-finite value. Callers validated that every
/// `i < k * sb_per_row` addresses `QK_K` in-bounds floats.
#[inline]
fn quantize_q8k_flat_block(
    input: &[f32],
    in_dim: usize,
    sb_per_row: usize,
    i: usize,
) -> Option<Q8KBlock> {
    let base = (i / sb_per_row) * in_dim + (i % sb_per_row) * QK_K;
    Q8KBlock::quantize(&input[base..base + QK_K]).ok()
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
    let mut seen_wake: u64 = 0;
    let mut spins: u32 = 0;
    let mut spin_limit: u32 = WORKER_SPIN_ITERS;

    loop {
        let (next_epoch, active_bg) = loop {
            let s = shared.state.load(Ordering::Acquire);
            if s & STATE_SHUTDOWN != 0 {
                return;
            }
            let cur_epoch = s >> STATE_EPOCH_SHIFT;
            if cur_epoch != seen_epoch {
                break (cur_epoch, (s & STATE_ACTIVE_MASK) as usize);
            }
            let ws = shared.wake_state.load(Ordering::Acquire);
            let w_epoch = ws >> STATE_EPOCH_SHIFT;
            if w_epoch != seen_wake {
                seen_wake = w_epoch;
                let wake_bg = (ws & STATE_ACTIVE_MASK) as usize;
                if worker_idx < wake_bg {
                    #[cfg(test)]
                    shared.wake_events[worker_idx].fetch_add(1, Ordering::Relaxed);
                    spins = 0;
                    spin_limit = PREWAKE_SPIN_ITERS;
                }
            }
            if spins < spin_limit {
                spins += 1;
                hint::spin_loop();
            } else {
                // Dekker fence: publish sleeping=true with SeqCst before rechecking state & wake_state.
                shared.sleeping[worker_idx].store(true, Ordering::SeqCst);
                let s2 = shared.state.load(Ordering::SeqCst);
                if s2 & STATE_SHUTDOWN != 0 {
                    shared.sleeping[worker_idx].store(false, Ordering::Release);
                    return;
                }
                let cur_epoch2 = s2 >> STATE_EPOCH_SHIFT;
                if cur_epoch2 != seen_epoch {
                    shared.sleeping[worker_idx].store(false, Ordering::Release);
                    break (cur_epoch2, (s2 & STATE_ACTIVE_MASK) as usize);
                }
                let ws2 = shared.wake_state.load(Ordering::SeqCst);
                let w_epoch2 = ws2 >> STATE_EPOCH_SHIFT;
                if w_epoch2 != seen_wake {
                    seen_wake = w_epoch2;
                    let wake_bg2 = (ws2 & STATE_ACTIVE_MASK) as usize;
                    if worker_idx < wake_bg2 {
                        shared.sleeping[worker_idx].store(false, Ordering::Release);
                        #[cfg(test)]
                        shared.wake_events[worker_idx].fetch_add(1, Ordering::Relaxed);
                        spins = 0;
                        spin_limit = PREWAKE_SPIN_ITERS;
                        continue;
                    }
                }
                thread::park();
                shared.sleeping[worker_idx].store(false, Ordering::Release);
            }
        };

        seen_epoch = next_epoch;
        if worker_idx < active_bg {
            #[cfg(test)]
            shared.task_events[worker_idx].fetch_add(1, Ordering::Relaxed);
            let ptr = shared.task_ptr.load(Ordering::Acquire);
            if !ptr.is_null() {
                let result = catch_unwind(AssertUnwindSafe(|| {
                    // SAFETY: caller holds `&mut self` and keeps `DispatchTask` and its backing
                    // slices alive until `done_count == active_bg`; this worker (`worker_idx < active_bg`)
                    // only writes its disjoint `[start..end)` row range.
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
            seen_wake = shared.wake_state.load(Ordering::Acquire) >> STATE_EPOCH_SHIFT;
            spins = 0;
            spin_limit = WORKER_SPIN_ITERS;
            // Always signal completion even on unwind so caller never deadlocks.
            shared.done_count.fetch_add(1, Ordering::Release);
        }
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
        TaskPayload::Indexed { call } => {
            // SAFETY: `RowWorkerPool::execute_indexed` keeps the closure alive until every worker
            // has finished, and `row_partition` hands each index in `0..total_rows` to one slot.
            let call = unsafe { &*call };
            for i in row_start..row_end {
                call(i);
            }
            true
        }
        TaskPayload::QuantizeQ8K {
            input_ptr,
            input_len,
            in_dim,
            sb_per_row,
            out_ptr,
        } => {
            // SAFETY: `execute_quantize_q8k` validated `input_len == k * in_dim` with
            // `sb_per_row * QK_K <= in_dim`, and `JoinGuard` keeps the slice alive until every
            // worker finishes.
            let input = unsafe { core::slice::from_raw_parts(input_ptr, input_len) };
            let mut all_ok = true;
            for i in row_start..row_end {
                let block =
                    quantize_q8k_flat_block(input, in_dim, sb_per_row, i).unwrap_or_else(|| {
                        all_ok = false;
                        Q8KBlock::zero()
                    });
                // SAFETY: `out_ptr` spans `total_rows` blocks and `row_partition` gives index
                // `i` to exactly one slot, so no other thread touches `out_ptr[i]`.
                unsafe { out_ptr.add(i).write(block) };
            }
            all_ok
        }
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

            let half = HalfType::from_quant(qtype);
            let mut r = row_start;
            while r < row_end {
                let tile_rows = (row_end - r).min(STACK_TILE_ROWS);
                if let Some(half) = half {
                    if dot_half_rows_k_columns(
                        half,
                        &weights[r * row_bytes..(r + tile_rows) * row_bytes],
                        in_dim,
                        tile_rows,
                        k,
                        use_avx2,
                        activations,
                        &mut tile_buf,
                        tile_rows,
                    )
                    .is_err()
                    {
                        all_ok = false;
                        tile_buf[..k * tile_rows].fill(f32::NAN);
                    }
                } else {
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
        TaskPayload::MoeGateUpSwiglu {
            gate,
            gate_row_offset,
            up,
            up_row_offset,
            in_dim,
            ff,
            expert_indices_ptr,
            top_k,
            x_f32_ptr,
            x_q8k_ptr,
            x_q8k_len,
            use_avx2,
        } => {
            // SAFETY: `execute_moe_gate_up_swiglu` validated all pointers, slice lengths, and
            // expert index bounds; `JoinGuard` keeps every slice alive until all workers finish,
            // and `item in row_start..row_end` maps to strictly disjoint `output_ptr[item]` slots.
            let expert_indices = unsafe { core::slice::from_raw_parts(expert_indices_ptr, top_k) };
            let x_f32 = unsafe { core::slice::from_raw_parts(x_f32_ptr, in_dim) };
            let x_q8k = if x_q8k_len > 0 {
                unsafe { core::slice::from_raw_parts(x_q8k_ptr, x_q8k_len) }
            } else {
                &[]
            };
            let mut all_ok = true;
            for item in row_start..row_end {
                let slot = item / ff;
                let r = item % ff;
                let exp = expert_indices[slot];
                let gate_local_row = gate_row_offset + r;
                let up_local_row = up_row_offset + r;
                let g = unsafe {
                    eval_moe_row(gate, exp, gate_local_row, in_dim, x_f32, x_q8k, use_avx2)
                };
                let u =
                    unsafe { eval_moe_row(up, exp, up_local_row, in_dim, x_f32, x_q8k, use_avx2) };
                match (g, u) {
                    (Some(gv), Some(uv)) => {
                        let v = silu(gv) * uv;
                        if v.is_finite() {
                            // SAFETY: `item` is unique to this worker in `[row_start..row_end)`.
                            unsafe {
                                *task.output_ptr.add(item) = v;
                            }
                        } else {
                            all_ok = false;
                        }
                    }
                    _ => {
                        all_ok = false;
                    }
                }
            }
            all_ok
        }
        TaskPayload::MoeDownWeightedSum {
            down,
            ff,
            expert_indices_ptr,
            expert_weights_ptr,
            top_k,
            hidden_f32_ptr,
            hidden_f32_len,
            hidden_q8k_ptr,
            hidden_q8k_len,
            sb_per_slot,
            use_avx2,
        } => {
            // SAFETY: `execute_moe_down_weighted_sum` validated all pointers, slice lengths, and
            // expert index bounds; `JoinGuard` keeps every slice alive until all workers finish,
            // and `row in row_start..row_end` maps to strictly disjoint `output_ptr[row]` outputs.
            let expert_indices = unsafe { core::slice::from_raw_parts(expert_indices_ptr, top_k) };
            let expert_weights = unsafe { core::slice::from_raw_parts(expert_weights_ptr, top_k) };
            let hidden_f32 = unsafe { core::slice::from_raw_parts(hidden_f32_ptr, hidden_f32_len) };
            let hidden_q8k = if hidden_q8k_len > 0 {
                unsafe { core::slice::from_raw_parts(hidden_q8k_ptr, hidden_q8k_len) }
            } else {
                &[]
            };
            let mut all_ok = true;
            for row in row_start..row_end {
                let mut acc = 0.0_f32;
                let mut row_ok = true;
                for slot in 0..top_k {
                    let exp = expert_indices[slot];
                    let w = expert_weights[slot];
                    let h_f32 = &hidden_f32[slot * ff..(slot + 1) * ff];
                    let h_q8k = if sb_per_slot > 0 {
                        &hidden_q8k[slot * sb_per_slot..(slot + 1) * sb_per_slot]
                    } else {
                        &[]
                    };
                    let Some(d) =
                        (unsafe { eval_moe_row(down, exp, row, ff, h_f32, h_q8k, use_avx2) })
                    else {
                        row_ok = false;
                        break;
                    };
                    acc += w * d;
                    if !acc.is_finite() {
                        row_ok = false;
                        break;
                    }
                }
                if row_ok {
                    // SAFETY: `row` is unique to this worker in `[row_start..row_end)`.
                    unsafe {
                        *task.output_ptr.add(row) = acc;
                    }
                } else {
                    all_ok = false;
                }
            }
            all_ok
        }
        TaskPayload::MoeBatchGateUpSwiglu {
            gate,
            gate_row_offset,
            up,
            up_row_offset,
            in_dim,
            ff,
            first_row,
            unique_experts_ptr,
            n_uniq,
            group_offsets_ptr,
            group_slots_ptr,
            slot_cols_ptr,
            total_slots,
            x_f32_ptr,
            x_f32_len,
            x_q8k_ptr,
            x_q8k_len,
            use_avx2,
        } => {
            // SAFETY: `validate_moe_batch_groups` verified that every `slot in 0..total_slots`
            // appears exactly once in `group_slots`, so `(slot, r)` writes into `output_ptr[slot * ff + r]`
            // are strictly disjoint across all items `g * rows + (r - first_row)` in
            // `[row_start..row_end)`.
            let unique_experts = unsafe { core::slice::from_raw_parts(unique_experts_ptr, n_uniq) };
            let group_offsets =
                unsafe { core::slice::from_raw_parts(group_offsets_ptr, n_uniq + 1) };
            let group_slots = unsafe { core::slice::from_raw_parts(group_slots_ptr, total_slots) };
            let slot_cols = unsafe { core::slice::from_raw_parts(slot_cols_ptr, total_slots) };
            let x_f32 = unsafe { core::slice::from_raw_parts(x_f32_ptr, x_f32_len) };
            let x_q8k = if x_q8k_len > 0 {
                unsafe { core::slice::from_raw_parts(x_q8k_ptr, x_q8k_len) }
            } else {
                &[]
            };
            let rows = ff - first_row;
            let mut all_ok = true;
            for item in row_start..row_end {
                let g = item / rows;
                let r = first_row + item % rows;
                let exp = unique_experts[g];
                let gate_local_row = gate_row_offset + r;
                let up_local_row = up_row_offset + r;
                let off = group_offsets[g];
                let slots = &group_slots[off..group_offsets[g + 1]];
                // The group's activation columns (token columns, one per slot), addressed
                // through the caller's CSR-aligned `slot_cols` map.
                let cols = &slot_cols[off..off + slots.len()];
                // Each expert row decodes once per column tile of the group and multiplies
                // across every routed token of that tile. Per-column outputs are bit-identical
                // to a `k = 1` evaluation of the slot.
                let mut gate_tile = [0.0_f32; MAX_BATCH_COLUMNS];
                let mut up_tile = [0.0_f32; MAX_BATCH_COLUMNS];
                let mut item_ok = true;
                for c0 in (0..slots.len()).step_by(MAX_BATCH_COLUMNS) {
                    let tile_k = (slots.len() - c0).min(MAX_BATCH_COLUMNS);
                    let map = &cols[c0..c0 + tile_k];
                    if unsafe {
                        !eval_moe_row_mapped(
                            gate,
                            exp,
                            gate_local_row,
                            in_dim,
                            map,
                            x_f32,
                            x_q8k,
                            use_avx2,
                            &mut gate_tile[..tile_k],
                        )
                    } {
                        item_ok = false;
                    }
                    if unsafe {
                        !eval_moe_row_mapped(
                            up,
                            exp,
                            up_local_row,
                            in_dim,
                            map,
                            x_f32,
                            x_q8k,
                            use_avx2,
                            &mut up_tile[..tile_k],
                        )
                    } {
                        item_ok = false;
                    }
                    for (cs, &slot) in slots[c0..c0 + tile_k].iter().enumerate() {
                        if !item_ok {
                            // A failed evaluation leaves its columns unwritten; the dispatch
                            // reports the failure to the caller.
                            all_ok = false;
                            break;
                        }
                        let v = silu(gate_tile[cs]) * up_tile[cs];
                        if v.is_finite() {
                            // SAFETY: `slot` is unique to group `g` and `r` is unique to `item`.
                            unsafe {
                                *task.output_ptr.add(slot * ff + r) = v;
                            }
                        } else {
                            all_ok = false;
                        }
                    }
                }
            }
            all_ok
        }
        TaskPayload::MoeBatchDownWeightedSum {
            down,
            ff,
            out_dim,
            top_k,
            k,
            unique_experts_ptr,
            n_uniq,
            group_offsets_ptr,
            group_slots_ptr,
            slot_ids_ptr,
            total_slots,
            expert_weights_ptr,
            hidden_f32_ptr,
            hidden_f32_len,
            hidden_q8k_ptr,
            hidden_q8k_len,
            use_avx2,
        } => {
            // SAFETY: `execute_moe_batch_down_weighted_sum` validated all pointers, group partitions
            // (`total_slots <= MAX_MOE_BATCH_SLOTS`), and lengths; workers own strictly disjoint
            // `row in row_start..row_end` across every column `col * out_dim + row`.
            let unique_experts = unsafe { core::slice::from_raw_parts(unique_experts_ptr, n_uniq) };
            let group_offsets =
                unsafe { core::slice::from_raw_parts(group_offsets_ptr, n_uniq + 1) };
            let group_slots = unsafe { core::slice::from_raw_parts(group_slots_ptr, total_slots) };
            let slot_ids = unsafe { core::slice::from_raw_parts(slot_ids_ptr, total_slots) };
            let expert_weights =
                unsafe { core::slice::from_raw_parts(expert_weights_ptr, total_slots) };
            let hidden_f32 = unsafe { core::slice::from_raw_parts(hidden_f32_ptr, hidden_f32_len) };
            let hidden_q8k = if hidden_q8k_len > 0 {
                unsafe { core::slice::from_raw_parts(hidden_q8k_ptr, hidden_q8k_len) }
            } else {
                &[]
            };
            let mut slot_dots = [0.0_f32; MAX_MOE_BATCH_SLOTS];
            let mut dot_tile = [0.0_f32; MAX_BATCH_COLUMNS];
            let mut all_ok = true;
            for row in row_start..row_end {
                let mut row_ok = true;
                for (g, &exp) in unique_experts.iter().enumerate() {
                    let off = group_offsets[g];
                    let slots = &group_slots[off..group_offsets[g + 1]];
                    let cols = &slot_ids[off..off + slots.len()];
                    for c0 in (0..slots.len()).step_by(MAX_BATCH_COLUMNS) {
                        let tile_k = (slots.len() - c0).min(MAX_BATCH_COLUMNS);
                        let map = &cols[c0..c0 + tile_k];
                        if unsafe {
                            !eval_moe_row_mapped(
                                down,
                                exp,
                                row,
                                ff,
                                map,
                                hidden_f32,
                                hidden_q8k,
                                use_avx2,
                                &mut dot_tile[..tile_k],
                            )
                        } {
                            row_ok = false;
                            break;
                        }
                        for (cs, &slot) in slots[c0..c0 + tile_k].iter().enumerate() {
                            if !dot_tile[cs].is_finite() {
                                row_ok = false;
                                break;
                            }
                            slot_dots[slot] = dot_tile[cs];
                        }
                        if !row_ok {
                            break;
                        }
                    }
                    if !row_ok {
                        break;
                    }
                }
                if !row_ok {
                    all_ok = false;
                    continue;
                }
                for col in 0..k {
                    let base = col * top_k;
                    let mut acc = 0.0_f32;
                    let mut col_ok = true;
                    for j in 0..top_k {
                        let slot = base + j;
                        acc += expert_weights[slot] * slot_dots[slot];
                        if !acc.is_finite() {
                            col_ok = false;
                            break;
                        }
                    }
                    if col_ok {
                        // SAFETY: `row` is unique to this worker across every column `col`.
                        unsafe {
                            *task.output_ptr.add(col * out_dim + row) = acc;
                        }
                    } else {
                        all_ok = false;
                    }
                }
            }
            all_ok
        }
        TaskPayload::MoeBatchSubsetDownSlots {
            down,
            ff,
            out_dim,
            unique_experts_ptr,
            n_uniq,
            group_offsets_ptr,
            group_slots_ptr,
            slot_ids_ptr,
            active_slots,
            hidden_f32_ptr,
            hidden_f32_len,
            hidden_q8k_ptr,
            hidden_q8k_len,
            use_avx2,
        } => {
            // SAFETY: `execute_moe_subset_down_slots` validated all pointers, disjoint slot CSR
            // partitions (`slot < total_slots`), and lengths; workers own strictly disjoint
            // `row in row_start..row_end` across every `slot * out_dim + row`.
            let unique_experts = unsafe { core::slice::from_raw_parts(unique_experts_ptr, n_uniq) };
            let group_offsets =
                unsafe { core::slice::from_raw_parts(group_offsets_ptr, n_uniq + 1) };
            let group_slots = unsafe { core::slice::from_raw_parts(group_slots_ptr, active_slots) };
            let slot_ids = unsafe { core::slice::from_raw_parts(slot_ids_ptr, active_slots) };
            let hidden_f32 = unsafe { core::slice::from_raw_parts(hidden_f32_ptr, hidden_f32_len) };
            let hidden_q8k = if hidden_q8k_len > 0 {
                unsafe { core::slice::from_raw_parts(hidden_q8k_ptr, hidden_q8k_len) }
            } else {
                &[]
            };
            let mut dot_tile = [0.0_f32; MAX_BATCH_COLUMNS];
            let mut all_ok = true;
            for row in row_start..row_end {
                let mut row_ok = true;
                for (g, &exp) in unique_experts.iter().enumerate() {
                    let off = group_offsets[g];
                    let slots = &group_slots[off..group_offsets[g + 1]];
                    let cols = &slot_ids[off..off + slots.len()];
                    for c0 in (0..slots.len()).step_by(MAX_BATCH_COLUMNS) {
                        let tile_k = (slots.len() - c0).min(MAX_BATCH_COLUMNS);
                        let map = &cols[c0..c0 + tile_k];
                        if unsafe {
                            !eval_moe_row_mapped(
                                down,
                                exp,
                                row,
                                ff,
                                map,
                                hidden_f32,
                                hidden_q8k,
                                use_avx2,
                                &mut dot_tile[..tile_k],
                            )
                        } {
                            row_ok = false;
                            break;
                        }
                        for (cs, &slot) in slots[c0..c0 + tile_k].iter().enumerate() {
                            if !dot_tile[cs].is_finite() {
                                row_ok = false;
                                break;
                            }
                            // SAFETY: `slot` is unique across `group_slots` and `row` is unique to this worker.
                            unsafe {
                                *task.output_ptr.add(slot * out_dim + row) = dot_tile[cs];
                            }
                        }
                        if !row_ok {
                            break;
                        }
                    }
                    if !row_ok {
                        break;
                    }
                }
                if !row_ok {
                    all_ok = false;
                }
            }
            all_ok
        }
    }
}

/// Hard cap on `k * top_k` slots in a single K-column expert-grouped MoE batch (covers up to
/// `K = 32, top_k = 16` with zero heap allocations).
pub const MAX_MOE_BATCH_SLOTS: usize = 512;

/// Fills intermediate rows `[0..rows)` of every slot in `slots` from gate and up rows computed
/// elsewhere (the counterpart of [`RowWorkerPool::execute_moe_batch_gate_up_swiglu`] with
/// `first_row = rows`), with the kernel's own SwiGLU expression and finiteness rule.
///
/// `gate_up` holds `columns` columns of `2 * rows` floats: gate rows `[0..rows)`, then up rows
/// `[0..rows)`. Slot `s` reads column `s / top_k` and writes `hidden_out[s * ff + r]`.
pub fn moe_swiglu_merge_rows(
    gate_up: &[f32],
    rows: usize,
    columns: usize,
    slots: &[usize],
    top_k: usize,
    ff: usize,
    hidden_out: &mut [f32],
) -> Result<(), BackendError> {
    let col_len = rows
        .checked_mul(2)
        .ok_or(BackendError::InvalidCapability("MoE merge row overflow"))?;
    if top_k == 0 || rows > ff || gate_up.len() != columns * col_len {
        return Err(BackendError::InvalidCapability(
            "invalid geometry for MoE SwiGLU row merge",
        ));
    }
    for &slot in slots {
        let col = slot / top_k;
        if col >= columns || (slot + 1) * ff > hidden_out.len() {
            return Err(BackendError::InvalidCapability(
                "MoE SwiGLU row merge slot out of range",
            ));
        }
        let src = &gate_up[col * col_len..(col + 1) * col_len];
        let (gate, up) = src.split_at(rows);
        let dst = &mut hidden_out[slot * ff..slot * ff + rows];
        for ((d, &g), &u) in dst.iter_mut().zip(gate).zip(up) {
            if !g.is_finite() || !u.is_finite() {
                return Err(BackendError::InvalidCapability(
                    "MoE SwiGLU row merge input is not finite",
                ));
            }
            let v = silu(g) * u;
            if !v.is_finite() {
                return Err(BackendError::InvalidCapability(
                    "MoE SwiGLU row merge output is not finite",
                ));
            }
            *d = v;
        }
    }
    Ok(())
}

fn validate_moe_batch_groups(
    unique_experts: &[usize],
    group_offsets: &[usize],
    group_slots: &[usize],
    total_slots: usize,
    num_experts: usize,
) -> Result<(), BackendError> {
    if total_slots == 0 || total_slots > MAX_MOE_BATCH_SLOTS {
        return Err(BackendError::InvalidCapability(
            "MoE batch slot count out of supported range",
        ));
    }
    let n_uniq = unique_experts.len();
    if n_uniq == 0 || n_uniq > total_slots {
        return Err(BackendError::InvalidCapability(
            "invalid MoE batch unique expert count",
        ));
    }
    if group_offsets.len() != n_uniq + 1 || group_slots.len() != total_slots {
        return Err(BackendError::InvalidCapability(
            "MoE batch CSR offset/slot slice length mismatch",
        ));
    }
    if group_offsets[0] != 0 || group_offsets[n_uniq] != total_slots {
        return Err(BackendError::InvalidCapability(
            "MoE batch CSR offsets do not span 0..total_slots",
        ));
    }
    for &exp in unique_experts {
        if exp >= num_experts {
            return Err(BackendError::InvalidCapability(
                "MoE batch expert index out of bounds",
            ));
        }
    }
    for w in group_offsets.windows(2) {
        if w[1] < w[0] {
            return Err(BackendError::InvalidCapability(
                "MoE batch CSR offsets must be non-decreasing",
            ));
        }
    }
    let mut seen = [0u64; MAX_MOE_BATCH_SLOTS / 64];
    for &slot in group_slots {
        if slot >= total_slots {
            return Err(BackendError::InvalidCapability(
                "MoE batch slot index out of bounds",
            ));
        }
        let word = slot / 64;
        let bit = 1u64 << (slot % 64);
        if (seen[word] & bit) != 0 {
            return Err(BackendError::InvalidCapability(
                "MoE batch group_slots contains duplicate slot",
            ));
        }
        seen[word] |= bit;
    }
    Ok(())
}

fn validate_moe_subset_groups(
    unique_experts: &[usize],
    group_offsets: &[usize],
    group_slots: &[usize],
    total_slots: usize,
    num_experts: usize,
) -> Result<(), BackendError> {
    let active_slots = group_slots.len();
    if total_slots == 0
        || total_slots > MAX_MOE_BATCH_SLOTS
        || active_slots == 0
        || active_slots > total_slots
    {
        return Err(BackendError::InvalidCapability(
            "MoE subset slot count out of supported range",
        ));
    }
    let n_uniq = unique_experts.len();
    if n_uniq == 0 || n_uniq > active_slots {
        return Err(BackendError::InvalidCapability(
            "invalid MoE subset unique expert count",
        ));
    }
    if group_offsets.len() != n_uniq + 1
        || group_offsets[0] != 0
        || group_offsets[n_uniq] != active_slots
    {
        return Err(BackendError::InvalidCapability(
            "MoE subset CSR offset/slot slice length mismatch",
        ));
    }
    for &exp in unique_experts {
        if exp >= num_experts {
            return Err(BackendError::InvalidCapability(
                "MoE subset expert index out of bounds",
            ));
        }
    }
    for w in group_offsets.windows(2) {
        if w[1] < w[0] {
            return Err(BackendError::InvalidCapability(
                "MoE subset CSR offsets must be non-decreasing",
            ));
        }
    }
    let mut seen = [0u64; MAX_MOE_BATCH_SLOTS / 64];
    for &slot in group_slots {
        if slot >= total_slots {
            return Err(BackendError::InvalidCapability(
                "MoE subset slot index out of bounds",
            ));
        }
        let word = slot / 64;
        let bit = 1u64 << (slot % 64);
        if (seen[word] & bit) != 0 {
            return Err(BackendError::InvalidCapability(
                "MoE subset group_slots contains duplicate slot",
            ));
        }
        seen[word] |= bit;
    }
    Ok(())
}

fn validate_moe_matrix(
    mat: MoeExpertMatrix<'_>,
    in_dim: usize,
    rows_per_expert: usize,
    num_experts: usize,
) -> Result<MoeMatrixPtr, BackendError> {
    let total_rows =
        rows_per_expert
            .checked_mul(num_experts)
            .ok_or(BackendError::InvalidCapability(
                "MoE expert matrix total row count overflow",
            ))?;
    match mat {
        MoeExpertMatrix::Iq4Xs { blocks, sb_per_row } => {
            if !in_dim.is_multiple_of(QK_K) || sb_per_row == 0 || sb_per_row != in_dim / QK_K {
                return Err(BackendError::InvalidCapability(
                    "IQ4_XS MoE expert super-block geometry mismatch",
                ));
            }
            let req = total_rows
                .checked_mul(sb_per_row)
                .ok_or(BackendError::InvalidCapability(
                    "IQ4_XS MoE expert block count overflow",
                ))?;
            if blocks.len() < req {
                return Err(BackendError::WeightSliceLengthMismatch {
                    expected: req,
                    actual: blocks.len(),
                });
            }
            Ok(MoeMatrixPtr::Iq4Xs {
                ptr: blocks.as_ptr(),
                len: req,
                rows_per_expert,
                sb_per_row,
            })
        }
        MoeExpertMatrix::Iq4XsRecords {
            records,
            byte_offset,
            sb_per_row,
        } => {
            if !cfg!(target_endian = "little") {
                return Err(BackendError::InvalidCapability(
                    "zero-copy IQ4_XS record views require a little-endian host",
                ));
            }
            if !in_dim.is_multiple_of(QK_K) || sb_per_row == 0 || sb_per_row != in_dim / QK_K {
                return Err(BackendError::InvalidCapability(
                    "IQ4_XS MoE record super-block geometry mismatch",
                ));
            }
            if records.len() < num_experts {
                return Err(BackendError::WeightSliceLengthMismatch {
                    expected: num_experts,
                    actual: records.len(),
                });
            }
            let expert_bytes = rows_per_expert
                .checked_mul(sb_per_row)
                .and_then(|b| b.checked_mul(IQ4_XS_BLOCK_BYTES))
                .ok_or(BackendError::InvalidCapability(
                    "IQ4_XS MoE record byte length overflow",
                ))?;
            let end_byte =
                byte_offset
                    .checked_add(expert_bytes)
                    .ok_or(BackendError::InvalidCapability(
                        "IQ4_XS MoE record byte_offset overflow",
                    ))?;
            let req_align = core::mem::align_of::<Iq4XsBlock>();
            for rec in &records[..num_experts] {
                if rec.len() < end_byte {
                    return Err(BackendError::WeightSliceLengthMismatch {
                        expected: end_byte,
                        actual: rec.len(),
                    });
                }
                if !(rec.as_ptr().addr().wrapping_add(byte_offset)).is_multiple_of(req_align) {
                    return Err(BackendError::InvalidCapability(
                        "IQ4_XS MoE record slice is not 2-byte aligned",
                    ));
                }
            }
            Ok(MoeMatrixPtr::Iq4XsRecords {
                records_ptr: records.as_ptr().cast::<&'static [u8]>(),
                num_experts,
                byte_offset,
                sb_per_row,
            })
        }
        MoeExpertMatrix::Mixed {
            qtype,
            raw,
            row_bytes,
        } => {
            let expected_rb = qtype.row_bytes(in_dim).map_err(|_| {
                BackendError::InvalidCapability("MoE expert input dim not aligned to quant block")
            })?;
            if row_bytes != expected_rb {
                return Err(BackendError::InvalidCapability(
                    "MoE expert row_bytes mismatch",
                ));
            }
            let req = total_rows
                .checked_mul(row_bytes)
                .ok_or(BackendError::InvalidCapability(
                    "MoE mixed expert byte length overflow",
                ))?;
            if raw.len() < req {
                return Err(BackendError::WeightSliceLengthMismatch {
                    expected: req,
                    actual: raw.len(),
                });
            }
            Ok(MoeMatrixPtr::Mixed {
                qtype,
                ptr: raw.as_ptr(),
                len: req,
                rows_per_expert,
                row_bytes,
            })
        }
        MoeExpertMatrix::MixedRecords {
            qtype,
            records,
            byte_offset,
            row_bytes,
        } => {
            let expected_rb = qtype.row_bytes(in_dim).map_err(|_| {
                BackendError::InvalidCapability("MoE expert input dim not aligned to quant block")
            })?;
            if row_bytes != expected_rb {
                return Err(BackendError::InvalidCapability(
                    "MoE mixed record row_bytes mismatch",
                ));
            }
            if records.len() < num_experts {
                return Err(BackendError::WeightSliceLengthMismatch {
                    expected: num_experts,
                    actual: records.len(),
                });
            }
            let expert_bytes =
                rows_per_expert
                    .checked_mul(row_bytes)
                    .ok_or(BackendError::InvalidCapability(
                        "MoE mixed record byte length overflow",
                    ))?;
            let end_byte =
                byte_offset
                    .checked_add(expert_bytes)
                    .ok_or(BackendError::InvalidCapability(
                        "MoE mixed record byte_offset overflow",
                    ))?;
            for rec in &records[..num_experts] {
                if rec.len() < end_byte {
                    return Err(BackendError::WeightSliceLengthMismatch {
                        expected: end_byte,
                        actual: rec.len(),
                    });
                }
            }
            Ok(MoeMatrixPtr::MixedRecords {
                qtype,
                records_ptr: records.as_ptr().cast::<&'static [u8]>(),
                num_experts,
                byte_offset,
                row_bytes,
            })
        }
    }
}

/// Evaluates one `(expert, local_row)` of a validated 3D MoE expert matrix against mapped columns.
///
/// # Safety
/// - `mat` must have been produced by `validate_moe_matrix` with `expert < num_experts` and
///   `local_row < rows_per_expert`, and its backing slices must remain alive.
/// - For IQ4_XS matrices, `x_q8k` must cover `(max(map) + 1) * sb_per_row`.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_moe_row_mapped(
    mat: MoeMatrixPtr,
    expert: usize,
    local_row: usize,
    in_dim: usize,
    map: &[u32],
    x_f32: &[f32],
    x_q8k: &[Q8KBlock],
    use_avx2: bool,
    out: &mut [f32],
) -> bool {
    let tile_k = map.len();
    match mat {
        MoeMatrixPtr::Iq4Xs {
            ptr,
            len,
            rows_per_expert,
            sb_per_row,
        } => {
            let blocks = unsafe { core::slice::from_raw_parts(ptr, len) };
            let global_row = expert * rows_per_expert + local_row;
            let row_blocks = &blocks[global_row * sb_per_row..(global_row + 1) * sb_per_row];
            eval_rows_k_col_mapped(
                row_blocks, x_q8k, map, sb_per_row, 0, 1, 1, tile_k, use_avx2, out,
            );
            true
        }
        MoeMatrixPtr::Iq4XsRecords {
            records_ptr,
            num_experts,
            byte_offset,
            sb_per_row,
        } => {
            let records = unsafe { core::slice::from_raw_parts(records_ptr, num_experts) };
            let rec = records[expert];
            let start_byte = byte_offset + local_row * sb_per_row * IQ4_XS_BLOCK_BYTES;
            let row_blocks = unsafe {
                core::slice::from_raw_parts(
                    rec.as_ptr().add(start_byte).cast::<Iq4XsBlock>(),
                    sb_per_row,
                )
            };
            eval_rows_k_col_mapped(
                row_blocks, x_q8k, map, sb_per_row, 0, 1, 1, tile_k, use_avx2, out,
            );
            true
        }
        MoeMatrixPtr::Mixed {
            qtype,
            ptr,
            len,
            rows_per_expert,
            row_bytes,
        } => {
            let raw = unsafe { core::slice::from_raw_parts(ptr, len) };
            let global_row = expert * rows_per_expert + local_row;
            let row_slice = &raw[global_row * row_bytes..(global_row + 1) * row_bytes];
            dot_mixed_row_k_columns_mapped(qtype, row_slice, in_dim, map, use_avx2, x_f32, out)
                .is_ok()
        }
        MoeMatrixPtr::MixedRecords {
            qtype,
            records_ptr,
            num_experts,
            byte_offset,
            row_bytes,
        } => {
            let records = unsafe { core::slice::from_raw_parts(records_ptr, num_experts) };
            let rec = records[expert];
            let start_byte = byte_offset + local_row * row_bytes;
            let row_slice = &rec[start_byte..start_byte + row_bytes];
            dot_mixed_row_k_columns_mapped(qtype, row_slice, in_dim, map, use_avx2, x_f32, out)
                .is_ok()
        }
    }
}

/// Evaluates one `(expert, local_row)` of a validated 3D MoE expert matrix against a single column.
///
/// # Safety
/// - `mat` must have been produced by `validate_moe_matrix` with `expert < num_experts` and
///   `local_row < rows_per_expert`, and its backing slices must remain alive.
/// - For IQ4_XS matrices, `x_q8k.len()` must be at least `sb_per_row`.
#[inline]
unsafe fn eval_moe_row(
    mat: MoeMatrixPtr,
    expert: usize,
    local_row: usize,
    in_dim: usize,
    x_f32: &[f32],
    x_q8k: &[Q8KBlock],
    use_avx2: bool,
) -> Option<f32> {
    match mat {
        MoeMatrixPtr::Iq4Xs {
            ptr,
            len,
            rows_per_expert,
            sb_per_row,
        } => {
            let blocks = unsafe { core::slice::from_raw_parts(ptr, len) };
            let global_row = expert * rows_per_expert + local_row;
            let start = global_row * sb_per_row;
            let row_blocks = &blocks[start..start + sb_per_row];
            let mut out = [0.0_f32; 1];
            eval_rows_k_col(
                row_blocks, x_q8k, sb_per_row, 0, 1, 1, 1, use_avx2, &mut out,
            );
            out[0].is_finite().then_some(out[0])
        }
        MoeMatrixPtr::Iq4XsRecords {
            records_ptr,
            num_experts,
            byte_offset,
            sb_per_row,
        } => {
            let records = unsafe { core::slice::from_raw_parts(records_ptr, num_experts) };
            let rec = records[expert];
            let start_byte = byte_offset + local_row * sb_per_row * IQ4_XS_BLOCK_BYTES;
            let row_blocks = unsafe {
                core::slice::from_raw_parts(
                    rec.as_ptr().add(start_byte).cast::<Iq4XsBlock>(),
                    sb_per_row,
                )
            };
            let mut out = [0.0_f32; 1];
            eval_rows_k_col(
                row_blocks, x_q8k, sb_per_row, 0, 1, 1, 1, use_avx2, &mut out,
            );
            out[0].is_finite().then_some(out[0])
        }
        MoeMatrixPtr::Mixed {
            qtype,
            ptr,
            len,
            rows_per_expert,
            row_bytes,
        } => {
            let raw = unsafe { core::slice::from_raw_parts(ptr, len) };
            let global_row = expert * rows_per_expert + local_row;
            let start = global_row * row_bytes;
            let row_slice = &raw[start..start + row_bytes];
            let mut out = [0.0_f32; 1];
            dot_mixed_row_k_columns(qtype, row_slice, in_dim, 1, use_avx2, x_f32, &mut out).ok()?;
            out[0].is_finite().then_some(out[0])
        }
        MoeMatrixPtr::MixedRecords {
            qtype,
            records_ptr,
            num_experts,
            byte_offset,
            row_bytes,
        } => {
            let records = unsafe { core::slice::from_raw_parts(records_ptr, num_experts) };
            let rec = records[expert];
            let start_byte = byte_offset + local_row * row_bytes;
            let row_slice = &rec[start_byte..start_byte + row_bytes];
            let mut out = [0.0_f32; 1];
            dot_mixed_row_k_columns(qtype, row_slice, in_dim, 1, use_avx2, x_f32, &mut out).ok()?;
            out[0].is_finite().then_some(out[0])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_core::quant::{QK_K, vec_dot_iq4_xs_q8_k};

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

    #[test]
    fn fused_moe_dispatch_matches_sequential_bit_for_bit_iq4_xs_and_mixed()
    -> Result<(), Box<dyn std::error::Error>> {
        let in_dim = 256usize;
        let ff = 256usize;
        let num_experts = 6usize;
        let sb_in = in_dim / QK_K;
        let sb_ff = ff / QK_K;
        let expert_indices = [4usize, 1, 5, 0];
        let expert_weights = [0.41_f32, 0.27, 0.19, 0.13];

        let mut x_f32 = vec![0.0_f32; in_dim];
        for (i, v) in x_f32.iter_mut().enumerate() {
            *v = ((i as f32) * 0.037 - 1.2).sin() * 0.5;
        }
        let x_q8k = vec![Q8KBlock::quantize(&x_f32)?];

        let make_iq4_blocks = |seed: usize, rows: usize, sb: usize| -> Vec<Iq4XsBlock> {
            let mut out = Vec::with_capacity(rows * sb);
            for r in 0..rows {
                for b in 0..sb {
                    let mut qs = [0u8; 128];
                    for (i, byte) in qs.iter_mut().enumerate() {
                        *byte = (((seed + r * 5 + b * 7 + i * 3) & 0x0f) as u8)
                            | ((((seed + r * 11 + b * 13 + i * 5) & 0x0f) as u8) << 4);
                    }
                    out.push(Iq4XsBlock::from_parts(
                        0x3400,
                        0x55aa,
                        [0x12, 0x34, 0x56, 0x78],
                        qs,
                    ));
                }
            }
            out
        };

        let gate_iq4 = make_iq4_blocks(1, num_experts * ff, sb_in);
        let up_iq4 = make_iq4_blocks(2, num_experts * ff, sb_in);
        let down_iq4 = make_iq4_blocks(3, num_experts * in_dim, sb_ff);

        // Merged gate_up tensor: for each expert, [gate(ff), up(ff)].
        let mut merged_iq4 = Vec::with_capacity(num_experts * 2 * ff * sb_in);
        for e in 0..num_experts {
            merged_iq4.extend_from_slice(&gate_iq4[e * ff * sb_in..(e + 1) * ff * sb_in]);
            merged_iq4.extend_from_slice(&up_iq4[e * ff * sb_in..(e + 1) * ff * sb_in]);
        }

        let mut pool1 = RowWorkerPool::new(1)?;
        let mut pool4 = RowWorkerPool::new(4)?;

        // Sequential single-expert reference for IQ4_XS.
        let mut ref_iq4 = vec![0.0_f32; in_dim];
        let mut g_buf = vec![0.0_f32; ff];
        let mut u_buf = vec![0.0_f32; ff];
        let mut d_buf = vec![0.0_f32; in_dim];
        for (&exp, &w) in expert_indices.iter().zip(expert_weights.iter()) {
            pool1.execute_rows(
                &gate_iq4[exp * ff * sb_in..(exp + 1) * ff * sb_in],
                &x_q8k,
                sb_in,
                ff,
                1,
                true,
                &mut g_buf,
            )?;
            pool1.execute_rows(
                &up_iq4[exp * ff * sb_in..(exp + 1) * ff * sb_in],
                &x_q8k,
                sb_in,
                ff,
                1,
                true,
                &mut u_buf,
            )?;
            for i in 0..ff {
                g_buf[i] = silu(g_buf[i]) * u_buf[i];
            }
            let h_q8k = vec![Q8KBlock::quantize(&g_buf)?];
            pool1.execute_rows(
                &down_iq4[exp * in_dim * sb_ff..(exp + 1) * in_dim * sb_ff],
                &h_q8k,
                sb_ff,
                in_dim,
                1,
                true,
                &mut d_buf,
            )?;
            for (dst, &v) in ref_iq4.iter_mut().zip(d_buf.iter()) {
                *dst += w * v;
            }
        }

        // Fused 4-thread IQ4_XS (separate AND merged layouts must both match bit-for-bit).
        for merged in [false, true] {
            let mut hidden = vec![0.0_f32; expert_indices.len() * ff];
            if merged {
                let mat = MoeExpertMatrix::Iq4Xs {
                    blocks: &merged_iq4,
                    sb_per_row: sb_in,
                };
                pool4.execute_moe_gate_up_swiglu(
                    mat,
                    2 * ff,
                    0,
                    mat,
                    2 * ff,
                    ff,
                    in_dim,
                    ff,
                    num_experts,
                    &expert_indices,
                    &x_f32,
                    Some(&x_q8k),
                    true,
                    &mut hidden,
                )?;
            } else {
                pool4.execute_moe_gate_up_swiglu(
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &gate_iq4,
                        sb_per_row: sb_in,
                    },
                    ff,
                    0,
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &up_iq4,
                        sb_per_row: sb_in,
                    },
                    ff,
                    0,
                    in_dim,
                    ff,
                    num_experts,
                    &expert_indices,
                    &x_f32,
                    Some(&x_q8k),
                    true,
                    &mut hidden,
                )?;
            }
            let mut h_q8k = Vec::with_capacity(expert_indices.len() * sb_ff);
            for slot in 0..expert_indices.len() {
                h_q8k.push(Q8KBlock::quantize(&hidden[slot * ff..(slot + 1) * ff])?);
            }
            let mut fused_out = vec![0.0_f32; in_dim];
            pool4.execute_moe_down_weighted_sum(
                MoeExpertMatrix::Iq4Xs {
                    blocks: &down_iq4,
                    sb_per_row: sb_ff,
                },
                ff,
                in_dim,
                num_experts,
                &expert_indices,
                &expert_weights,
                &hidden,
                Some(&h_q8k),
                true,
                &mut fused_out,
            )?;
            for (i, (&a, &b)) in ref_iq4.iter().zip(fused_out.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "IQ4_XS fused mismatch (merged={merged}) at row {i}"
                );
            }
        }

        // Mixed Q4_K (gate/up) + Q5_K (down) matching real UD-Q4_K_XL checkpoints.
        let q4k_rb = QuantType::Q4K.row_bytes(in_dim)?;
        let q5k_rb = QuantType::Q5K.row_bytes(ff)?;
        let make_raw = |seed: usize, rows: usize, rb: usize| -> Vec<u8> {
            let mut raw = vec![0u8; rows * rb];
            for r in 0..rows {
                let blk = &mut raw[r * rb..(r + 1) * rb];
                blk[0..2].copy_from_slice(&0x3400u16.to_le_bytes());
                blk[2..4].copy_from_slice(&0x3000u16.to_le_bytes());
                for (i, b) in blk[4..].iter_mut().enumerate() {
                    *b = ((seed + r * 7 + i * 13) & 0xff) as u8;
                }
            }
            raw
        };
        let gate_q4k = make_raw(10, num_experts * ff, q4k_rb);
        let up_q4k = make_raw(20, num_experts * ff, q4k_rb);
        let down_q5k = make_raw(30, num_experts * in_dim, q5k_rb);

        let mut ref_mixed = vec![0.0_f32; in_dim];
        for (&exp, &w) in expert_indices.iter().zip(expert_weights.iter()) {
            pool1.execute_mixed_rows(
                QuantType::Q4K,
                &gate_q4k[exp * ff * q4k_rb..(exp + 1) * ff * q4k_rb],
                in_dim,
                ff,
                1,
                true,
                &x_f32,
                &mut g_buf,
            )?;
            pool1.execute_mixed_rows(
                QuantType::Q4K,
                &up_q4k[exp * ff * q4k_rb..(exp + 1) * ff * q4k_rb],
                in_dim,
                ff,
                1,
                true,
                &x_f32,
                &mut u_buf,
            )?;
            for i in 0..ff {
                g_buf[i] = silu(g_buf[i]) * u_buf[i];
            }
            pool1.execute_mixed_rows(
                QuantType::Q5K,
                &down_q5k[exp * in_dim * q5k_rb..(exp + 1) * in_dim * q5k_rb],
                ff,
                in_dim,
                1,
                true,
                &g_buf,
                &mut d_buf,
            )?;
            for (dst, &v) in ref_mixed.iter_mut().zip(d_buf.iter()) {
                *dst += w * v;
            }
        }

        let mut hidden_mixed = vec![0.0_f32; expert_indices.len() * ff];
        let mut fused_mixed = vec![0.0_f32; in_dim];
        for pool in [&mut pool1, &mut pool4] {
            pool.execute_moe_gate_up_swiglu(
                MoeExpertMatrix::Mixed {
                    qtype: QuantType::Q4K,
                    raw: &gate_q4k,
                    row_bytes: q4k_rb,
                },
                ff,
                0,
                MoeExpertMatrix::Mixed {
                    qtype: QuantType::Q4K,
                    raw: &up_q4k,
                    row_bytes: q4k_rb,
                },
                ff,
                0,
                in_dim,
                ff,
                num_experts,
                &expert_indices,
                &x_f32,
                None,
                true,
                &mut hidden_mixed,
            )?;
            pool.execute_moe_down_weighted_sum(
                MoeExpertMatrix::Mixed {
                    qtype: QuantType::Q5K,
                    raw: &down_q5k,
                    row_bytes: q5k_rb,
                },
                ff,
                in_dim,
                num_experts,
                &expert_indices,
                &expert_weights,
                &hidden_mixed,
                None,
                true,
                &mut fused_mixed,
            )?;
            for (i, (&a, &b)) in ref_mixed.iter().zip(fused_mixed.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "mixed fused mismatch at row {i}");
            }
        }

        // Non-finite activations, hidden values, routing weights, and sum overflows must be
        // rejected symmetrically on both 1-thread and 4-thread pools.
        let mut nan_x = x_f32.clone();
        nan_x[11] = f32::NAN;
        let mut nan_hidden = hidden_mixed.clone();
        nan_hidden[7] = f32::NAN;
        let bad_weights = [0.5_f32, f32::INFINITY, 0.2, 0.1];
        let huge_weights = [f32::MAX, f32::MAX, f32::MAX, f32::MAX];
        for pool in [&mut pool1, &mut pool4] {
            assert!(
                pool.execute_moe_gate_up_swiglu(
                    MoeExpertMatrix::Mixed {
                        qtype: QuantType::Q4K,
                        raw: &gate_q4k,
                        row_bytes: q4k_rb,
                    },
                    ff,
                    0,
                    MoeExpertMatrix::Mixed {
                        qtype: QuantType::Q4K,
                        raw: &up_q4k,
                        row_bytes: q4k_rb,
                    },
                    ff,
                    0,
                    in_dim,
                    ff,
                    num_experts,
                    &expert_indices,
                    &nan_x,
                    None,
                    true,
                    &mut hidden_mixed,
                )
                .is_err()
            );
            assert!(
                pool.execute_moe_down_weighted_sum(
                    MoeExpertMatrix::Mixed {
                        qtype: QuantType::Q5K,
                        raw: &down_q5k,
                        row_bytes: q5k_rb,
                    },
                    ff,
                    in_dim,
                    num_experts,
                    &expert_indices,
                    &expert_weights,
                    &nan_hidden,
                    None,
                    true,
                    &mut fused_mixed,
                )
                .is_err()
            );
            assert!(
                pool.execute_moe_down_weighted_sum(
                    MoeExpertMatrix::Mixed {
                        qtype: QuantType::Q5K,
                        raw: &down_q5k,
                        row_bytes: q5k_rb,
                    },
                    ff,
                    in_dim,
                    num_experts,
                    &expert_indices,
                    &bad_weights,
                    &hidden_mixed,
                    None,
                    true,
                    &mut fused_mixed,
                )
                .is_err()
            );
            assert!(
                pool.execute_moe_down_weighted_sum(
                    MoeExpertMatrix::Mixed {
                        qtype: QuantType::Q5K,
                        raw: &down_q5k,
                        row_bytes: q5k_rb,
                    },
                    ff,
                    in_dim,
                    num_experts,
                    &expert_indices,
                    &huge_weights,
                    &hidden_mixed,
                    None,
                    true,
                    &mut fused_mixed,
                )
                .is_err()
            );
        }

        // Boundary and alignment validation: top_k==0, OOB expert, row_offset overflow, and
        // non-QK_K-aligned ff (rejected for IQ4_XS, accepted for F32 Mixed).
        assert!(
            pool4
                .execute_moe_gate_up_swiglu(
                    MoeExpertMatrix::Mixed {
                        qtype: QuantType::Q4K,
                        raw: &gate_q4k,
                        row_bytes: q4k_rb,
                    },
                    ff,
                    0,
                    MoeExpertMatrix::Mixed {
                        qtype: QuantType::Q4K,
                        raw: &up_q4k,
                        row_bytes: q4k_rb,
                    },
                    ff,
                    0,
                    in_dim,
                    ff,
                    num_experts,
                    &[],
                    &x_f32,
                    None,
                    true,
                    &mut [],
                )
                .is_err()
        );
        assert!(
            pool4
                .execute_moe_gate_up_swiglu(
                    MoeExpertMatrix::Mixed {
                        qtype: QuantType::Q4K,
                        raw: &gate_q4k,
                        row_bytes: q4k_rb,
                    },
                    ff,
                    0,
                    MoeExpertMatrix::Mixed {
                        qtype: QuantType::Q4K,
                        raw: &up_q4k,
                        row_bytes: q4k_rb,
                    },
                    ff,
                    0,
                    in_dim,
                    ff,
                    num_experts,
                    &[num_experts],
                    &x_f32,
                    None,
                    true,
                    &mut hidden_mixed[..ff],
                )
                .is_err()
        );
        assert!(
            pool4
                .execute_moe_gate_up_swiglu(
                    MoeExpertMatrix::Mixed {
                        qtype: QuantType::Q4K,
                        raw: &gate_q4k,
                        row_bytes: q4k_rb,
                    },
                    ff,
                    1,
                    MoeExpertMatrix::Mixed {
                        qtype: QuantType::Q4K,
                        raw: &up_q4k,
                        row_bytes: q4k_rb,
                    },
                    ff,
                    0,
                    in_dim,
                    ff,
                    num_experts,
                    &expert_indices,
                    &x_f32,
                    None,
                    true,
                    &mut hidden_mixed,
                )
                .is_err()
        );
        // Non-QK_K-aligned ff (16): IQ4_XS rejects, F32 Mixed succeeds.
        let small_ff = 16usize;
        let small_out = 8usize;
        let f32_rb = QuantType::F32.row_bytes(small_ff)?;
        let f32_down = vec![0u8; 2 * small_out * f32_rb];
        let small_h = vec![0.25_f32; small_ff];
        let mut small_y = vec![0.0_f32; small_out];
        assert!(
            pool4
                .execute_moe_down_weighted_sum(
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &down_iq4,
                        sb_per_row: 1,
                    },
                    small_ff,
                    small_out,
                    2,
                    &[0],
                    &[1.0],
                    &small_h,
                    Some(&x_q8k),
                    true,
                    &mut small_y,
                )
                .is_err()
        );
        pool4.execute_moe_down_weighted_sum(
            MoeExpertMatrix::Mixed {
                qtype: QuantType::F32,
                raw: &f32_down,
                row_bytes: f32_rb,
            },
            small_ff,
            small_out,
            2,
            &[0],
            &[1.0],
            &small_h,
            None,
            true,
            &mut small_y,
        )?;

        // Scalar (`use_avx2 = false`), duplicate expert indices `[2, 2, 4, 2]`, and cross-quant
        // (`gate: Iq4Xs` + `up: Q8_0` + `down: Q6_K`) must all match sequential bit-for-bit.
        let dup_indices = [2usize, 2, 4, 2];
        let dup_weights = [0.35_f32, 0.25, 0.25, 0.15];
        let q8_rb = QuantType::Q8_0.row_bytes(in_dim)?;
        let q6_rb = QuantType::Q6K.row_bytes(ff)?;
        let mut up_q8 = vec![0u8; num_experts * ff * q8_rb];
        for r in 0..(num_experts * ff) {
            let row = &mut up_q8[r * q8_rb..(r + 1) * q8_rb];
            for (b, blk) in row.as_chunks_mut::<34>().0.iter_mut().enumerate() {
                blk[0..2].copy_from_slice(&0x3000u16.to_le_bytes());
                for (i, byte) in blk[2..].iter_mut().enumerate() {
                    *byte = (((r * 7 + b * 5 + i * 3) & 0x3f) as i8 - 32) as u8;
                }
            }
        }
        let mut down_q6 = vec![0u8; num_experts * in_dim * q6_rb];
        for r in 0..(num_experts * in_dim) {
            let row = &mut down_q6[r * q6_rb..(r + 1) * q6_rb];
            for (b, blk) in row.as_chunks_mut::<210>().0.iter_mut().enumerate() {
                for (i, byte) in blk[..208].iter_mut().enumerate() {
                    *byte = ((r * 11 + b * 13 + i * 5) & 0xff) as u8;
                }
                blk[208..210].copy_from_slice(&0x3000u16.to_le_bytes());
            }
        }

        for use_avx2 in [true, false] {
            let mut ref_cross = vec![0.0_f32; in_dim];
            for (&exp, &w) in dup_indices.iter().zip(dup_weights.iter()) {
                pool1.execute_rows(
                    &gate_iq4[exp * ff * sb_in..(exp + 1) * ff * sb_in],
                    &x_q8k,
                    sb_in,
                    ff,
                    1,
                    use_avx2,
                    &mut g_buf,
                )?;
                pool1.execute_mixed_rows(
                    QuantType::Q8_0,
                    &up_q8[exp * ff * q8_rb..(exp + 1) * ff * q8_rb],
                    in_dim,
                    ff,
                    1,
                    use_avx2,
                    &x_f32,
                    &mut u_buf,
                )?;
                for i in 0..ff {
                    g_buf[i] = silu(g_buf[i]) * u_buf[i];
                }
                pool1.execute_mixed_rows(
                    QuantType::Q6K,
                    &down_q6[exp * in_dim * q6_rb..(exp + 1) * in_dim * q6_rb],
                    ff,
                    in_dim,
                    1,
                    use_avx2,
                    &g_buf,
                    &mut d_buf,
                )?;
                for (dst, &v) in ref_cross.iter_mut().zip(d_buf.iter()) {
                    *dst += w * v;
                }
            }
            for pool in [&mut pool1, &mut pool4] {
                pool.execute_moe_gate_up_swiglu(
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &gate_iq4,
                        sb_per_row: sb_in,
                    },
                    ff,
                    0,
                    MoeExpertMatrix::Mixed {
                        qtype: QuantType::Q8_0,
                        raw: &up_q8,
                        row_bytes: q8_rb,
                    },
                    ff,
                    0,
                    in_dim,
                    ff,
                    num_experts,
                    &dup_indices,
                    &x_f32,
                    Some(&x_q8k),
                    use_avx2,
                    &mut hidden_mixed,
                )?;
                pool.execute_moe_down_weighted_sum(
                    MoeExpertMatrix::Mixed {
                        qtype: QuantType::Q6K,
                        raw: &down_q6,
                        row_bytes: q6_rb,
                    },
                    ff,
                    in_dim,
                    num_experts,
                    &dup_indices,
                    &dup_weights,
                    &hidden_mixed,
                    None,
                    use_avx2,
                    &mut fused_mixed,
                )?;
                for (i, (&a, &b)) in ref_cross.iter().zip(fused_mixed.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "cross-quant/dup mismatch (use_avx2={use_avx2}) at row {i}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn moe_batch_grouped_matches_sequential_bit_for_bit() -> Result<(), Box<dyn std::error::Error>>
    {
        let in_dim = 256usize;
        let ff = 256usize;
        let sb_in = in_dim / 256;
        let sb_ff = ff / 256;
        let num_experts = 6usize;
        let top_k = 4usize;
        let k = 6usize;
        let total_slots = k * top_k;

        let make_block = |seed: usize| -> Iq4XsBlock {
            let mut qs = [0u8; 128];
            for (i, b) in qs.iter_mut().enumerate() {
                *b = ((seed * 31 + i * 17) & 0xff) as u8;
            }
            Iq4XsBlock::from_parts(
                0x2c00,
                ((seed * 13) & 0xffff) as u16,
                [0x21, 0x43, 0x65, 0x87],
                qs,
            )
        };

        let mut merged_gate_up = Vec::with_capacity(num_experts * 2 * ff * sb_in);
        let mut down_iq4 = Vec::with_capacity(num_experts * in_dim * sb_ff);
        for e in 0..num_experts {
            for r in 0..(2 * ff) {
                merged_gate_up.push(make_block(e * 4096 + r + 1));
            }
            for r in 0..in_dim {
                down_iq4.push(make_block(100_000 + e * 4096 + r + 1));
            }
        }
        let q8_rb = QuantType::Q8_0.row_bytes(in_dim)?;
        let q6_rb = QuantType::Q6K.row_bytes(ff)?;
        let mut up_q8 = vec![0u8; num_experts * ff * q8_rb];
        for r in 0..(num_experts * ff) {
            let row = &mut up_q8[r * q8_rb..(r + 1) * q8_rb];
            for (b, blk) in row.as_chunks_mut::<34>().0.iter_mut().enumerate() {
                blk[0..2].copy_from_slice(&0x3000u16.to_le_bytes());
                for (i, byte) in blk[2..].iter_mut().enumerate() {
                    *byte = (((r * 7 + b * 5 + i * 3) & 0x3f) as i8 - 32) as u8;
                }
            }
        }
        let mut down_q6 = vec![0u8; num_experts * in_dim * q6_rb];
        for r in 0..(num_experts * in_dim) {
            let row = &mut down_q6[r * q6_rb..(r + 1) * q6_rb];
            for (b, blk) in row.as_chunks_mut::<210>().0.iter_mut().enumerate() {
                for (i, byte) in blk[..208].iter_mut().enumerate() {
                    *byte = ((r * 11 + b * 13 + i * 5) & 0xff) as u8;
                }
                blk[208..210].copy_from_slice(&0x3000u16.to_le_bytes());
            }
        }

        // Overlapping + duplicate expert indices across K=6 columns.
        let flat_indices: [usize; 24] = [
            5, 2, 0, 2, // col 0 (duplicate expert 2)
            2, 5, 3, 1, // col 1 (overlaps 2, 5)
            0, 1, 2, 3, // col 2
            4, 4, 5, 0, // col 3 (duplicate expert 4)
            3, 2, 1, 0, // col 4
            5, 0, 4, 2, // col 5
        ];
        let flat_weights: Vec<f32> = (0..total_slots)
            .map(|s| 0.1 + 0.05 * ((s % 5) as f32))
            .collect();
        let x_f32: Vec<f32> = (0..k * in_dim)
            .map(|i| ((i as f32) * 0.017).sin() * 0.6)
            .collect();
        let mut x_q8k = Vec::with_capacity(k * sb_in);
        for chunk in x_f32.as_chunks::<{ QK_K }>().0 {
            x_q8k.push(Q8KBlock::quantize(chunk)?);
        }

        // Build CSR grouping (unique_experts, group_offsets, group_slots).
        let mut unique_experts = Vec::new();
        let mut group_offsets = vec![0usize];
        let mut group_slots = Vec::with_capacity(total_slots);
        for e in 0..num_experts {
            let start = group_slots.len();
            for (slot, &exp) in flat_indices.iter().enumerate() {
                if exp == e {
                    group_slots.push(slot);
                }
            }
            if group_slots.len() > start {
                unique_experts.push(e);
                group_offsets.push(group_slots.len());
            }
        }
        assert_eq!(group_slots.len(), total_slots);
        let slot_cols: Vec<u32> = group_slots.iter().map(|&s| (s / top_k) as u32).collect();
        let slot_ids: Vec<u32> = group_slots.iter().map(|&s| s as u32).collect();

        let mut pool1 = RowWorkerPool::new(1)?;
        let mut pool4 = RowWorkerPool::new(4)?;

        for use_avx2 in [true, false] {
            // 1. Merged IQ4_XS gate+up + IQ4_XS down: compare K-col batch vs K sequential calls.
            let mut ref_iq4 = vec![0.0_f32; k * in_dim];
            let mut seq_hidden = vec![0.0_f32; top_k * ff];
            for c in 0..k {
                let idx_c = &flat_indices[c * top_k..(c + 1) * top_k];
                let w_c = &flat_weights[c * top_k..(c + 1) * top_k];
                pool1.execute_moe_gate_up_swiglu(
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &merged_gate_up,
                        sb_per_row: sb_in,
                    },
                    2 * ff,
                    0,
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &merged_gate_up,
                        sb_per_row: sb_in,
                    },
                    2 * ff,
                    ff,
                    in_dim,
                    ff,
                    num_experts,
                    idx_c,
                    &x_f32[c * in_dim..(c + 1) * in_dim],
                    Some(&x_q8k[c * sb_in..(c + 1) * sb_in]),
                    use_avx2,
                    &mut seq_hidden,
                )?;
                let seq_hidden_q8k: Vec<Q8KBlock> = seq_hidden
                    .as_chunks::<{ QK_K }>()
                    .0
                    .iter()
                    .map(|blk| Q8KBlock::quantize(blk))
                    .collect::<Result<_, _>>()?;
                pool1.execute_moe_down_weighted_sum(
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &down_iq4,
                        sb_per_row: sb_ff,
                    },
                    ff,
                    in_dim,
                    num_experts,
                    idx_c,
                    w_c,
                    &seq_hidden,
                    Some(&seq_hidden_q8k),
                    use_avx2,
                    &mut ref_iq4[c * in_dim..(c + 1) * in_dim],
                )?;
            }

            let mut batch_hidden = vec![0.0_f32; total_slots * ff];
            let mut batch_iq4 = vec![0.0_f32; k * in_dim];
            for pool in [&mut pool1, &mut pool4] {
                pool.execute_moe_batch_gate_up_swiglu(
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &merged_gate_up,
                        sb_per_row: sb_in,
                    },
                    2 * ff,
                    0,
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &merged_gate_up,
                        sb_per_row: sb_in,
                    },
                    2 * ff,
                    ff,
                    in_dim,
                    ff,
                    0,
                    num_experts,
                    k,
                    top_k,
                    &unique_experts,
                    &group_offsets,
                    &group_slots,
                    &slot_cols,
                    &x_f32,
                    Some(&x_q8k),
                    use_avx2,
                    &mut batch_hidden,
                )?;
                let batch_hidden_q8k: Vec<Q8KBlock> = batch_hidden
                    .as_chunks::<{ QK_K }>()
                    .0
                    .iter()
                    .map(|blk| Q8KBlock::quantize(blk))
                    .collect::<Result<_, _>>()?;
                pool.execute_moe_batch_down_weighted_sum(
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &down_iq4,
                        sb_per_row: sb_ff,
                    },
                    ff,
                    in_dim,
                    num_experts,
                    k,
                    top_k,
                    &unique_experts,
                    &group_offsets,
                    &group_slots,
                    &slot_ids,
                    &flat_weights,
                    &batch_hidden,
                    Some(&batch_hidden_q8k),
                    use_avx2,
                    &mut batch_iq4,
                )?;
                for (i, (&a, &b)) in ref_iq4.iter().zip(batch_iq4.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "IQ4_XS batch MoE mismatch (use_avx2={use_avx2}) at {i}"
                    );
                }
            }

            // 2. Cross-quant (gate IQ4_XS + up Q8_0 + down Q6_K) K-col batch vs sequential.
            let mut ref_cross = vec![0.0_f32; k * in_dim];
            for c in 0..k {
                let idx_c = &flat_indices[c * top_k..(c + 1) * top_k];
                let w_c = &flat_weights[c * top_k..(c + 1) * top_k];
                pool1.execute_moe_gate_up_swiglu(
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &merged_gate_up,
                        sb_per_row: sb_in,
                    },
                    2 * ff,
                    0,
                    MoeExpertMatrix::Mixed {
                        qtype: QuantType::Q8_0,
                        raw: &up_q8,
                        row_bytes: q8_rb,
                    },
                    ff,
                    0,
                    in_dim,
                    ff,
                    num_experts,
                    idx_c,
                    &x_f32[c * in_dim..(c + 1) * in_dim],
                    Some(&x_q8k[c * sb_in..(c + 1) * sb_in]),
                    use_avx2,
                    &mut seq_hidden,
                )?;
                pool1.execute_moe_down_weighted_sum(
                    MoeExpertMatrix::Mixed {
                        qtype: QuantType::Q6K,
                        raw: &down_q6,
                        row_bytes: q6_rb,
                    },
                    ff,
                    in_dim,
                    num_experts,
                    idx_c,
                    w_c,
                    &seq_hidden,
                    None,
                    use_avx2,
                    &mut ref_cross[c * in_dim..(c + 1) * in_dim],
                )?;
            }
            let mut batch_cross = vec![0.0_f32; k * in_dim];
            pool4.execute_moe_batch_gate_up_swiglu(
                MoeExpertMatrix::Iq4Xs {
                    blocks: &merged_gate_up,
                    sb_per_row: sb_in,
                },
                2 * ff,
                0,
                MoeExpertMatrix::Mixed {
                    qtype: QuantType::Q8_0,
                    raw: &up_q8,
                    row_bytes: q8_rb,
                },
                ff,
                0,
                in_dim,
                ff,
                0,
                num_experts,
                k,
                top_k,
                &unique_experts,
                &group_offsets,
                &group_slots,
                &slot_cols,
                &x_f32,
                Some(&x_q8k),
                use_avx2,
                &mut batch_hidden,
            )?;
            pool4.execute_moe_batch_down_weighted_sum(
                MoeExpertMatrix::Mixed {
                    qtype: QuantType::Q6K,
                    raw: &down_q6,
                    row_bytes: q6_rb,
                },
                ff,
                in_dim,
                num_experts,
                k,
                top_k,
                &unique_experts,
                &group_offsets,
                &group_slots,
                &slot_ids,
                &flat_weights,
                &batch_hidden,
                None,
                use_avx2,
                &mut batch_cross,
            )?;
            for (i, (&a, &b)) in ref_cross.iter().zip(batch_cross.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "cross-quant batch MoE mismatch (use_avx2={use_avx2}) at {i}"
                );
            }
        }

        // 3. Invalid CSR (duplicate slot, out-of-range expert, non-monotonic offsets) must fail cleanly.
        let mut bad_slots = group_slots.clone();
        bad_slots[1] = bad_slots[0];
        let mut bad_out = vec![0.0_f32; total_slots * ff];
        assert!(
            pool1
                .execute_moe_batch_gate_up_swiglu(
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &merged_gate_up,
                        sb_per_row: sb_in,
                    },
                    2 * ff,
                    0,
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &merged_gate_up,
                        sb_per_row: sb_in,
                    },
                    2 * ff,
                    ff,
                    in_dim,
                    ff,
                    0,
                    num_experts,
                    k,
                    top_k,
                    &unique_experts,
                    &group_offsets,
                    &bad_slots,
                    &slot_cols,
                    &x_f32,
                    Some(&x_q8k),
                    true,
                    &mut bad_out,
                )
                .is_err()
        );
        let mut bad_experts = unique_experts.clone();
        bad_experts[0] = num_experts;
        assert!(
            pool1
                .execute_moe_batch_gate_up_swiglu(
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &merged_gate_up,
                        sb_per_row: sb_in,
                    },
                    2 * ff,
                    0,
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &merged_gate_up,
                        sb_per_row: sb_in,
                    },
                    2 * ff,
                    ff,
                    in_dim,
                    ff,
                    0,
                    num_experts,
                    k,
                    top_k,
                    &bad_experts,
                    &group_offsets,
                    &group_slots,
                    &slot_cols,
                    &x_f32,
                    Some(&x_q8k),
                    true,
                    &mut bad_out,
                )
                .is_err()
        );
        Ok(())
    }

    /// Gate/up rows `[0..rows)` computed by the reference IQ4_XS x Q8_K dot (what an offload
    /// device returns) and merged with [`moe_swiglu_merge_rows`], plus the kernel over
    /// `[rows..ff)`, equal the kernel over all rows bit for bit.
    #[test]
    fn moe_row_split_with_merge_matches_full_kernel_bit_for_bit()
    -> Result<(), Box<dyn std::error::Error>> {
        let in_dim = 512usize;
        let sb = in_dim / QK_K;
        let ff = 64usize;
        let num_experts = 7usize;
        let top_k = 3usize;
        let block = |seed: usize| {
            let mut qs = [0u8; 128];
            for (i, b) in qs.iter_mut().enumerate() {
                *b = ((seed * 29 + i * 13) & 0xff) as u8;
            }
            Iq4XsBlock::from_parts(
                0x2800 + (seed % 7) as u16,
                ((seed * 11) & 0xffff) as u16,
                [0x12, 0x34, 0x56, 0x78],
                qs,
            )
        };
        let gate: Vec<Iq4XsBlock> = (0..num_experts * ff * sb).map(|i| block(i + 1)).collect();
        let up: Vec<Iq4XsBlock> = (0..num_experts * ff * sb)
            .map(|i| block(50_000 + i))
            .collect();
        let gate_m = MoeExpertMatrix::Iq4Xs {
            blocks: &gate,
            sb_per_row: sb,
        };
        let up_m = MoeExpertMatrix::Iq4Xs {
            blocks: &up,
            sb_per_row: sb,
        };
        let mut pool = RowWorkerPool::new(4)?;
        for k in 1..=4usize {
            let total_slots = k * top_k;
            // Overlapping routing: column c picks experts (c, c + 1, 5).
            let indices: Vec<usize> = (0..k)
                .flat_map(|c| [c % num_experts, (c + 1) % num_experts, 5])
                .collect();
            let mut unique = Vec::new();
            let mut offsets = vec![0usize];
            let mut slots = Vec::new();
            for e in 0..num_experts {
                let start = slots.len();
                slots.extend(
                    indices
                        .iter()
                        .enumerate()
                        .filter(|&(_, &x)| x == e)
                        .map(|(s, _)| s),
                );
                if slots.len() > start {
                    unique.push(e);
                    offsets.push(slots.len());
                }
            }
            let slot_cols: Vec<u32> = slots.iter().map(|&s| (s / top_k) as u32).collect();
            let x: Vec<f32> = (0..k * in_dim)
                .map(|i| ((i as f32) * 0.031).sin() * 0.8)
                .collect();
            let x_q8k = x
                .as_chunks::<{ QK_K }>()
                .0
                .iter()
                .map(|c| Q8KBlock::quantize(c))
                .collect::<Result<Vec<_>, _>>()?;
            for use_avx2 in [true, false] {
                let mut full = vec![0.0_f32; total_slots * ff];
                pool.execute_moe_batch_gate_up_swiglu(
                    gate_m,
                    ff,
                    0,
                    up_m,
                    ff,
                    0,
                    in_dim,
                    ff,
                    0,
                    num_experts,
                    k,
                    top_k,
                    &unique,
                    &offsets,
                    &slots,
                    &slot_cols,
                    &x,
                    Some(&x_q8k),
                    use_avx2,
                    &mut full,
                )?;
                for rows in [0usize, 4, 28, 60] {
                    let mut split = vec![f32::NAN; total_slots * ff];
                    pool.execute_moe_batch_gate_up_swiglu(
                        gate_m,
                        ff,
                        0,
                        up_m,
                        ff,
                        0,
                        in_dim,
                        ff,
                        rows,
                        num_experts,
                        k,
                        top_k,
                        &unique,
                        &offsets,
                        &slots,
                        &slot_cols,
                        &x,
                        Some(&x_q8k),
                        use_avx2,
                        &mut split,
                    )?;
                    for (g, &exp) in unique.iter().enumerate() {
                        let mut gate_up = vec![0.0_f32; k * 2 * rows];
                        for c in 0..k {
                            let xc = &x_q8k[c * sb..(c + 1) * sb];
                            for r in 0..rows {
                                let row = (exp * ff + r) * sb;
                                gate_up[c * 2 * rows + r] =
                                    vec_dot_iq4_xs_q8_k(&gate[row..row + sb], xc)?;
                                gate_up[c * 2 * rows + rows + r] =
                                    vec_dot_iq4_xs_q8_k(&up[row..row + sb], xc)?;
                            }
                        }
                        moe_swiglu_merge_rows(
                            &gate_up,
                            rows,
                            k,
                            &slots[offsets[g]..offsets[g + 1]],
                            top_k,
                            ff,
                            &mut split,
                        )?;
                    }
                    for (i, (a, b)) in full.iter().zip(&split).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "k={k} rows={rows} avx2={use_avx2} at {i}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Expert-grouping edge cases against the sequential per-column path: every routed token
    /// on one expert (a group wider than one `MAX_BATCH_COLUMNS` tile, plus multi-tile
    /// remainder), a partial final chunk, and experts with zero routed tokens. All must match
    /// bit for bit.
    #[test]
    fn moe_grouped_edge_cases_match_sequential_bit_for_bit()
    -> Result<(), Box<dyn std::error::Error>> {
        let in_dim = 256usize;
        let ff = 256usize;
        let sb = in_dim / QK_K;
        let num_experts = 4usize;
        let top_k = 2usize;
        let block = |seed: usize| {
            let mut qs = [0u8; 128];
            for (i, b) in qs.iter_mut().enumerate() {
                *b = ((seed * 23 + i * 41) & 0xff) as u8;
            }
            Iq4XsBlock::from_parts(
                0x3000,
                ((seed * 17) & 0xffff) as u16,
                [0x0f, 0xf0, 0x33, 0xcc],
                qs,
            )
        };
        let merged: Vec<Iq4XsBlock> = (0..num_experts * 2 * ff * sb)
            .map(|i| block(i + 1))
            .collect();
        let down: Vec<Iq4XsBlock> = (0..num_experts * in_dim * sb)
            .map(|i| block(90_000 + i))
            .collect();
        let mut pool1 = RowWorkerPool::new(1)?;
        let mut pool4 = RowWorkerPool::new(4)?;

        // (k, flat expert indices): one expert takes every slot, a partial chunk leaves an
        // expert unrouted, and a single-column chunk degenerates to one slot per expert.
        let cases: [(usize, Vec<usize>); 3] = [
            (17usize, vec![1usize; 17 * top_k]),
            (5usize, (0..5).flat_map(|c| [c % 3, (c + 1) % 3]).collect()),
            (1usize, vec![2usize, 0usize]),
        ];
        for (k, flat_indices) in cases {
            let total_slots = k * top_k;
            let mut unique = Vec::new();
            let mut offsets = vec![0usize];
            let mut slots = Vec::with_capacity(total_slots);
            for e in 0..num_experts {
                let start = slots.len();
                slots.extend(
                    flat_indices
                        .iter()
                        .enumerate()
                        .filter(|&(_, &x)| x == e)
                        .map(|(s, _)| s),
                );
                if slots.len() > start {
                    unique.push(e);
                    offsets.push(slots.len());
                }
            }
            let slot_cols: Vec<u32> = slots.iter().map(|&s| (s / top_k) as u32).collect();
            let slot_ids: Vec<u32> = slots.iter().map(|&s| s as u32).collect();
            let flat_weights: Vec<f32> = (0..total_slots)
                .map(|s| 0.2 + 0.03 * ((s % 7) as f32))
                .collect();
            let x: Vec<f32> = (0..k * in_dim)
                .map(|i| ((i as f32) * 0.021 + (i / in_dim) as f32).cos() * 0.9)
                .collect();
            let x_q8k = x
                .as_chunks::<{ QK_K }>()
                .0
                .iter()
                .map(|c| Q8KBlock::quantize(c))
                .collect::<Result<Vec<_>, _>>()?;

            // Unrouted experts (zero tokens in this chunk) never enter `unique`, so their
            // weights are never read; the batch result must still equal the sequential path.
            assert!(
                unique.len() < num_experts,
                "case k={k} should leave at least one expert unrouted"
            );

            for use_avx2 in [true, false] {
                let mut seq_out = vec![0.0_f32; k * in_dim];
                let mut seq_hidden = vec![0.0_f32; top_k * ff];
                for c in 0..k {
                    let idx_c = &flat_indices[c * top_k..(c + 1) * top_k];
                    let w_c = &flat_weights[c * top_k..(c + 1) * top_k];
                    pool1.execute_moe_gate_up_swiglu(
                        MoeExpertMatrix::Iq4Xs {
                            blocks: &merged,
                            sb_per_row: sb,
                        },
                        2 * ff,
                        0,
                        MoeExpertMatrix::Iq4Xs {
                            blocks: &merged,
                            sb_per_row: sb,
                        },
                        2 * ff,
                        ff,
                        in_dim,
                        ff,
                        num_experts,
                        idx_c,
                        &x[c * in_dim..(c + 1) * in_dim],
                        Some(&x_q8k[c * sb..(c + 1) * sb]),
                        use_avx2,
                        &mut seq_hidden,
                    )?;
                    let seq_hidden_q8k: Vec<Q8KBlock> = seq_hidden
                        .as_chunks::<{ QK_K }>()
                        .0
                        .iter()
                        .map(|blk| Q8KBlock::quantize(blk))
                        .collect::<Result<_, _>>()?;
                    pool1.execute_moe_down_weighted_sum(
                        MoeExpertMatrix::Iq4Xs {
                            blocks: &down,
                            sb_per_row: sb,
                        },
                        ff,
                        in_dim,
                        num_experts,
                        idx_c,
                        w_c,
                        &seq_hidden,
                        Some(&seq_hidden_q8k),
                        use_avx2,
                        &mut seq_out[c * in_dim..(c + 1) * in_dim],
                    )?;
                }

                let mut batch_hidden = vec![0.0_f32; total_slots * ff];
                pool4.execute_moe_batch_gate_up_swiglu(
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &merged,
                        sb_per_row: sb,
                    },
                    2 * ff,
                    0,
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &merged,
                        sb_per_row: sb,
                    },
                    2 * ff,
                    ff,
                    in_dim,
                    ff,
                    0,
                    num_experts,
                    k,
                    top_k,
                    &unique,
                    &offsets,
                    &slots,
                    &slot_cols,
                    &x,
                    Some(&x_q8k),
                    use_avx2,
                    &mut batch_hidden,
                )?;
                let batch_hidden_q8k: Vec<Q8KBlock> = batch_hidden
                    .as_chunks::<{ QK_K }>()
                    .0
                    .iter()
                    .map(|blk| Q8KBlock::quantize(blk))
                    .collect::<Result<_, _>>()?;
                let mut batch_out = vec![0.0_f32; k * in_dim];
                pool4.execute_moe_batch_down_weighted_sum(
                    MoeExpertMatrix::Iq4Xs {
                        blocks: &down,
                        sb_per_row: sb,
                    },
                    ff,
                    in_dim,
                    num_experts,
                    k,
                    top_k,
                    &unique,
                    &offsets,
                    &slots,
                    &slot_ids,
                    &flat_weights,
                    &batch_hidden,
                    Some(&batch_hidden_q8k),
                    use_avx2,
                    &mut batch_out,
                )?;
                for (i, (&a, &b)) in seq_out.iter().zip(batch_out.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "edge case k={k} (avx2={use_avx2}) mismatch at {i}"
                    );
                }
            }
        }
        Ok(())
    }

    /// A slot map that disagrees with the validated slot CSR must error at the dispatch
    /// boundary instead of reading the wrong activation column silently.
    #[test]
    fn moe_batch_rejects_slot_maps_that_disagree_with_the_csr()
    -> Result<(), Box<dyn std::error::Error>> {
        let in_dim = 256usize;
        let ff = 256usize;
        let sb = in_dim / QK_K;
        let num_experts = 3usize;
        let top_k = 2usize;
        let k = 2usize;
        let total_slots = k * top_k;
        let block = |seed: usize| {
            let mut qs = [0u8; 128];
            for (i, b) in qs.iter_mut().enumerate() {
                *b = ((seed * 19 + i * 7) & 0xff) as u8;
            }
            Iq4XsBlock::from_parts(0x2c00, 0x3800, [0x55; 4], qs)
        };
        let merged: Vec<Iq4XsBlock> = (0..num_experts * 2 * ff * sb)
            .map(|i| block(i + 1))
            .collect();
        let down: Vec<Iq4XsBlock> = (0..num_experts * in_dim * sb)
            .map(|i| block(70_000 + i))
            .collect();
        let mut pool = RowWorkerPool::new(2)?;

        let flat_indices = [0usize, 1, 1, 2];
        let mut unique = Vec::new();
        let mut offsets = vec![0usize];
        let mut slots = Vec::with_capacity(total_slots);
        for e in 0..num_experts {
            let start = slots.len();
            slots.extend(
                flat_indices
                    .iter()
                    .enumerate()
                    .filter(|&(_, &x)| x == e)
                    .map(|(s, _)| s),
            );
            if slots.len() > start {
                unique.push(e);
                offsets.push(slots.len());
            }
        }
        let slot_cols: Vec<u32> = slots.iter().map(|&s| (s / top_k) as u32).collect();
        let mut slot_ids: Vec<u32> = slots.iter().map(|&s| s as u32).collect();
        let flat_weights: Vec<f32> = (0..total_slots).map(|s| 0.3 + 0.01 * s as f32).collect();
        let x: Vec<f32> = (0..k * in_dim)
            .map(|i| ((i as f32) * 0.013).sin())
            .collect();
        let x_q8k = x
            .as_chunks::<{ QK_K }>()
            .0
            .iter()
            .map(|c| Q8KBlock::quantize(c))
            .collect::<Result<Vec<_>, _>>()?;
        let mut hidden = vec![0.0_f32; total_slots * ff];
        let mut out = vec![0.0_f32; k * in_dim];

        // The honest maps run clean.
        pool.execute_moe_batch_gate_up_swiglu(
            MoeExpertMatrix::Iq4Xs {
                blocks: &merged,
                sb_per_row: sb,
            },
            2 * ff,
            0,
            MoeExpertMatrix::Iq4Xs {
                blocks: &merged,
                sb_per_row: sb,
            },
            2 * ff,
            ff,
            in_dim,
            ff,
            0,
            num_experts,
            k,
            top_k,
            &unique,
            &offsets,
            &slots,
            &slot_cols,
            &x,
            Some(&x_q8k),
            false,
            &mut hidden,
        )?;
        let hidden_q8k: Vec<Q8KBlock> = hidden
            .as_chunks::<{ QK_K }>()
            .0
            .iter()
            .map(|blk| Q8KBlock::quantize(blk))
            .collect::<Result<_, _>>()?;
        pool.execute_moe_batch_down_weighted_sum(
            MoeExpertMatrix::Iq4Xs {
                blocks: &down,
                sb_per_row: sb,
            },
            ff,
            in_dim,
            num_experts,
            k,
            top_k,
            &unique,
            &offsets,
            &slots,
            &slot_ids,
            &flat_weights,
            &hidden,
            Some(&hidden_q8k),
            false,
            &mut out,
        )?;

        // A token-column map built for a different top_k (or swapped with slot_ids) must be
        // rejected, as must a slot-id map that does not mirror the CSR.
        let stale_cols = [0u32; 4];
        assert!(
            pool.execute_moe_batch_gate_up_swiglu(
                MoeExpertMatrix::Iq4Xs {
                    blocks: &merged,
                    sb_per_row: sb,
                },
                2 * ff,
                0,
                MoeExpertMatrix::Iq4Xs {
                    blocks: &merged,
                    sb_per_row: sb,
                },
                2 * ff,
                ff,
                in_dim,
                ff,
                0,
                num_experts,
                k,
                top_k,
                &unique,
                &offsets,
                &slots,
                &stale_cols,
                &x,
                Some(&x_q8k),
                false,
                &mut hidden,
            )
            .is_err()
        );
        let last = slot_ids.len() - 1;
        slot_ids[last] += 1;
        assert!(
            pool.execute_moe_batch_down_weighted_sum(
                MoeExpertMatrix::Iq4Xs {
                    blocks: &down,
                    sb_per_row: sb,
                },
                ff,
                in_dim,
                num_experts,
                k,
                top_k,
                &unique,
                &offsets,
                &slots,
                &slot_ids,
                &flat_weights,
                &hidden,
                Some(&hidden_q8k),
                false,
                &mut out,
            )
            .is_err()
        );
        Ok(())
    }

    fn wait_until_all_workers_park(pool: &RowWorkerPool) -> Result<(), &'static str> {
        let want = pool.num_threads().saturating_sub(1);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while pool.sleeping_worker_count() != want {
            if std::time::Instant::now() >= deadline {
                return Err("timed out waiting for background workers to park");
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        Ok(())
    }

    fn wait_until_wake_events(
        pool: &RowWorkerPool,
        worker_range: core::ops::Range<usize>,
        want: u64,
    ) -> Result<(), &'static str> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        for slot in &pool.shared.wake_events[worker_range] {
            while slot.load(Ordering::Relaxed) < want {
                if std::time::Instant::now() >= deadline {
                    return Err("timed out waiting for prewoken worker to observe wake_state");
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        Ok(())
    }

    #[test]
    fn prewake_wakes_requested_workers_and_reparks_when_idle()
    -> Result<(), Box<dyn std::error::Error>> {
        assert!(RowWorkerPool::new(MAX_BG_WORKERS + 2).is_err());

        let mut pool = RowWorkerPool::new(8)?;
        wait_until_all_workers_park(&pool)?;

        // `prewake(0)` and `prewake(1)` request zero background workers.
        pool.prewake(0);
        pool.prewake(1);
        assert_eq!(pool.sleeping_worker_count(), 7);
        for c in &pool.shared.wake_events {
            assert_eq!(c.load(Ordering::Relaxed), 0);
        }

        // `prewake(4)` wakes only the leading 3 background workers; without a follow-up task,
        // those 3 finish their bounded spin window and re-park so idle CPU returns to zero.
        pool.prewake(4);
        wait_until_wake_events(&pool, 0..3, 1)?;
        wait_until_all_workers_park(&pool)?;
        for (idx, slot) in pool.shared.wake_events[..3].iter().enumerate() {
            assert_eq!(
                slot.load(Ordering::Relaxed),
                1,
                "worker {idx} should observe prewake(4)"
            );
        }
        for (off, slot) in pool.shared.wake_events[3..7].iter().enumerate() {
            let idx = 3 + off;
            assert_eq!(
                slot.load(Ordering::Relaxed),
                0,
                "worker {idx} must remain undisturbed by prewake(4)"
            );
        }

        // `prewake_all()` wakes all 7 background workers and all 7 re-park when idle.
        pool.prewake_all();
        wait_until_wake_events(&pool, 0..3, 2)?;
        wait_until_wake_events(&pool, 3..7, 1)?;
        wait_until_all_workers_park(&pool)?;
        for slot in &pool.shared.wake_events[..3] {
            assert_eq!(slot.load(Ordering::Relaxed), 2);
        }
        for slot in &pool.shared.wake_events[3..7] {
            assert_eq!(slot.load(Ordering::Relaxed), 1);
        }
        Ok(())
    }

    #[test]
    fn narrow_dispatch_wakes_and_joins_only_assigned_workers()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut pool = RowWorkerPool::new(8)?;
        wait_until_all_workers_park(&pool)?;

        // `n = 3` uses caller + 2 background workers (`0..2`); workers `2..7` stay parked.
        let seen = [
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
        ];
        pool.execute_indexed(3, &|i| {
            seen[i].fetch_add(1, Ordering::Relaxed);
        })?;
        for (i, slot) in seen.iter().enumerate() {
            assert_eq!(slot.load(Ordering::Relaxed), 1, "index {i}");
        }
        for slot in &pool.shared.task_events[..2] {
            assert_eq!(slot.load(Ordering::Relaxed), 1);
        }
        for (off, (task_slot, sleep_slot)) in pool.shared.task_events[2..7]
            .iter()
            .zip(&pool.shared.sleeping[2..7])
            .enumerate()
        {
            let idx = 2 + off;
            assert_eq!(task_slot.load(Ordering::Relaxed), 0);
            assert!(
                sleep_slot.load(Ordering::SeqCst),
                "inactive worker {idx} should stay parked across narrow dispatch"
            );
        }

        // Prewake all workers, run a narrow 3-item dispatch (leaving workers `2..7` prewoken),
        // then immediately run a wide 16-item dispatch and verify every worker participates cleanly.
        wait_until_all_workers_park(&pool)?;
        pool.prewake_all();
        let wide: Vec<AtomicUsize> = (0..16).map(|_| AtomicUsize::new(0)).collect();
        pool.execute_indexed(3, &|i| {
            wide[i].fetch_add(10, Ordering::Relaxed);
        })?;
        pool.execute_indexed(16, &|i| {
            wide[i].fetch_add(1, Ordering::Relaxed);
        })?;
        for (i, slot) in wide.iter().enumerate() {
            let want = if i < 3 { 11 } else { 1 };
            assert_eq!(slot.load(Ordering::Relaxed), want, "wide index {i}");
        }
        for slot in &pool.shared.task_events[..2] {
            assert_eq!(slot.load(Ordering::Relaxed), 3);
        }
        for slot in &pool.shared.task_events[2..7] {
            assert_eq!(slot.load(Ordering::Relaxed), 1);
        }
        wait_until_all_workers_park(&pool)?;
        Ok(())
    }

    #[test]
    fn zero_copy_record_views_and_subset_moe_match_contiguous_batch_bit_for_bit()
    -> Result<(), Box<dyn std::error::Error>> {
        let in_dim = 256usize;
        let ff = 256usize;
        let out_dim = 256usize;
        let num_experts = 6usize;
        let top_k = 3usize;
        let k = 4usize;
        let total_slots = k * top_k;
        let sb_in = in_dim / QK_K;
        let sb_ff = ff / QK_K;

        let encode_iq4_bytes = |blocks: &[Iq4XsBlock]| -> Vec<u8> {
            let mut out = Vec::with_capacity(blocks.len() * 136);
            for blk in blocks {
                out.extend_from_slice(&blk.to_le_bytes());
            }
            out
        };

        let make_iq4_blocks = |seed: usize, rows: usize, sb: usize| -> Vec<Iq4XsBlock> {
            let mut out = Vec::with_capacity(rows * sb);
            for r in 0..rows {
                for b in 0..sb {
                    let mut qs = [0u8; 128];
                    for (i, byte) in qs.iter_mut().enumerate() {
                        *byte = (((seed + r * 5 + b * 7 + i * 3) & 0x0f) as u8)
                            | ((((seed + r * 11 + b * 13 + i * 5) & 0x0f) as u8) << 4);
                    }
                    out.push(Iq4XsBlock::from_parts(
                        0x3400,
                        0x55aa,
                        [0x12, 0x34, 0x56, 0x78],
                        qs,
                    ));
                }
            }
            out
        };

        let gate_iq4 = make_iq4_blocks(7, num_experts * ff, sb_in);
        let up_iq4 = make_iq4_blocks(19, num_experts * ff, sb_in);
        let down_iq4 = make_iq4_blocks(31, num_experts * out_dim, sb_ff);

        // Build 2-byte-aligned K3XS-style `[gate | up | down]` per-expert records inside u16-backed
        // storage so pointer alignment is guaranteed on every platform.
        let g_bytes = ff * sb_in * 136;
        let u_bytes = ff * sb_in * 136;
        let d_bytes = out_dim * sb_ff * 136;
        let rec_bytes = g_bytes + u_bytes + d_bytes;
        let mut aligned_u16_records: Vec<Vec<u16>> = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let mut raw = Vec::with_capacity(rec_bytes);
            raw.extend_from_slice(&encode_iq4_bytes(
                &gate_iq4[e * ff * sb_in..(e + 1) * ff * sb_in],
            ));
            raw.extend_from_slice(&encode_iq4_bytes(
                &up_iq4[e * ff * sb_in..(e + 1) * ff * sb_in],
            ));
            raw.extend_from_slice(&encode_iq4_bytes(
                &down_iq4[e * out_dim * sb_ff..(e + 1) * out_dim * sb_ff],
            ));
            let words: Vec<u16> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| u16::from_le_bytes(*pair))
                .collect();
            aligned_u16_records.push(words);
        }
        let record_slices: Vec<&[u8]> = aligned_u16_records
            .iter()
            .map(|w| unsafe { core::slice::from_raw_parts(w.as_ptr().cast::<u8>(), rec_bytes) })
            .collect();

        let top_ids = [2usize, 0, 5, 4, 2, 1, 5, 3, 0, 2, 4, 1];
        let weights = [
            0.5_f32, 0.3, 0.2, 0.45, 0.35, 0.2, 0.6, 0.25, 0.15, 0.4, 0.35, 0.25,
        ];
        let mut x_f32 = vec![0.0_f32; k * in_dim];
        for (i, v) in x_f32.iter_mut().enumerate() {
            *v = ((i as f32) * 0.029 - 0.85).cos() * 0.45;
        }
        let mut x_q8k = Vec::with_capacity(k * sb_in);
        for c in 0..k {
            x_q8k.push(Q8KBlock::quantize(&x_f32[c * in_dim..(c + 1) * in_dim])?);
        }

        // Build full CSR groups across all `total_slots`.
        let mut unique_experts: Vec<usize> = Vec::new();
        for &e in &top_ids {
            if !unique_experts.contains(&e) {
                unique_experts.push(e);
            }
        }
        unique_experts.sort_unstable();
        let mut group_offsets = vec![0usize];
        let mut group_slots = Vec::new();
        let mut slot_cols = Vec::new();
        let mut slot_ids = Vec::new();
        for &u in &unique_experts {
            for (slot, &e) in top_ids.iter().enumerate() {
                if e == u {
                    group_slots.push(slot);
                    slot_cols.push((slot / top_k) as u32);
                    slot_ids.push(slot as u32);
                }
            }
            group_offsets.push(group_slots.len());
        }

        let mut pool1 = RowWorkerPool::new(1)?;
        let mut pool4 = RowWorkerPool::new(4)?;

        // Contiguous reference execution.
        let mut ref_hidden = vec![0.0_f32; total_slots * ff];
        pool1.execute_moe_batch_gate_up_swiglu(
            MoeExpertMatrix::Iq4Xs {
                blocks: &gate_iq4,
                sb_per_row: sb_in,
            },
            ff,
            0,
            MoeExpertMatrix::Iq4Xs {
                blocks: &up_iq4,
                sb_per_row: sb_in,
            },
            ff,
            0,
            in_dim,
            ff,
            0,
            num_experts,
            k,
            top_k,
            &unique_experts,
            &group_offsets,
            &group_slots,
            &slot_cols,
            &x_f32,
            Some(&x_q8k),
            true,
            &mut ref_hidden,
        )?;
        let mut ref_hid_q8k = Vec::with_capacity(total_slots * sb_ff);
        for s in 0..total_slots {
            ref_hid_q8k.push(Q8KBlock::quantize(&ref_hidden[s * ff..(s + 1) * ff])?);
        }
        let mut ref_out = vec![0.0_f32; k * out_dim];
        pool1.execute_moe_batch_down_weighted_sum(
            MoeExpertMatrix::Iq4Xs {
                blocks: &down_iq4,
                sb_per_row: sb_ff,
            },
            ff,
            out_dim,
            num_experts,
            k,
            top_k,
            &unique_experts,
            &group_offsets,
            &group_slots,
            &slot_ids,
            &weights,
            &ref_hidden,
            Some(&ref_hid_q8k),
            true,
            &mut ref_out,
        )?;

        // 1. Zero-copy `Iq4XsRecords` full batch on 1-thread and 4-thread pools.
        let gate_rec_mat = MoeExpertMatrix::Iq4XsRecords {
            records: &record_slices,
            byte_offset: 0,
            sb_per_row: sb_in,
        };
        let up_rec_mat = MoeExpertMatrix::Iq4XsRecords {
            records: &record_slices,
            byte_offset: g_bytes,
            sb_per_row: sb_in,
        };
        let down_rec_mat = MoeExpertMatrix::Iq4XsRecords {
            records: &record_slices,
            byte_offset: g_bytes + u_bytes,
            sb_per_row: sb_ff,
        };
        for pool in [&mut pool1, &mut pool4] {
            let mut got_hidden = vec![0.0_f32; total_slots * ff];
            pool.execute_moe_batch_gate_up_swiglu(
                gate_rec_mat,
                ff,
                0,
                up_rec_mat,
                ff,
                0,
                in_dim,
                ff,
                0,
                num_experts,
                k,
                top_k,
                &unique_experts,
                &group_offsets,
                &group_slots,
                &slot_cols,
                &x_f32,
                Some(&x_q8k),
                true,
                &mut got_hidden,
            )?;
            for (a, b) in ref_hidden.iter().zip(&got_hidden) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            let mut got_out = vec![0.0_f32; k * out_dim];
            pool.execute_moe_batch_down_weighted_sum(
                down_rec_mat,
                ff,
                out_dim,
                num_experts,
                k,
                top_k,
                &unique_experts,
                &group_offsets,
                &group_slots,
                &slot_ids,
                &weights,
                &got_hidden,
                Some(&ref_hid_q8k),
                true,
                &mut got_out,
            )?;
            for (a, b) in ref_out.iter().zip(&got_out) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }

        // 2. Partition `unique_experts` into two disjoint subsets (simulating 2 FPGA-claimed groups
        //    + remaining CPU groups) and verify `execute_moe_subset_gate_up_swiglu` +
        //    `execute_moe_subset_down_slots` + slot-order weighted sum matches `ref_out` bit-for-bit!
        let split_at = 2usize;
        let mut sub_hidden = vec![0.0_f32; total_slots * ff];
        let mut slot_down_out = vec![0.0_f32; total_slots * out_dim];
        for (u_sub, g_range) in [
            (&unique_experts[..split_at], 0..split_at),
            (&unique_experts[split_at..], split_at..unique_experts.len()),
        ] {
            let base_off = group_offsets[g_range.start];
            let end_off = group_offsets[g_range.end];
            let sub_offsets: Vec<usize> = group_offsets[g_range.start..=g_range.end]
                .iter()
                .map(|&o| o - base_off)
                .collect();
            let sub_slots = &group_slots[base_off..end_off];
            let sub_cols = &slot_cols[base_off..end_off];
            let sub_ids = &slot_ids[base_off..end_off];
            pool4.execute_moe_subset_gate_up_swiglu(
                gate_rec_mat,
                ff,
                0,
                up_rec_mat,
                ff,
                0,
                in_dim,
                ff,
                num_experts,
                k,
                top_k,
                u_sub,
                &sub_offsets,
                sub_slots,
                sub_cols,
                &x_f32,
                Some(&x_q8k),
                true,
                &mut sub_hidden,
            )?;
            pool4.execute_moe_subset_down_slots(
                down_rec_mat,
                ff,
                out_dim,
                num_experts,
                k,
                top_k,
                u_sub,
                &sub_offsets,
                sub_slots,
                sub_ids,
                &ref_hidden,
                Some(&ref_hid_q8k),
                true,
                &mut slot_down_out,
            )?;
        }
        for (a, b) in ref_hidden.iter().zip(&sub_hidden) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for col in 0..k {
            for r in 0..out_dim {
                let mut acc = 0.0_f32;
                for j in 0..top_k {
                    let slot = col * top_k + j;
                    acc += weights[slot] * slot_down_out[slot * out_dim + r];
                }
                assert_eq!(acc.to_bits(), ref_out[col * out_dim + r].to_bits());
            }
        }

        // 3. Odd byte offset (misaligned for 2-byte `Iq4XsBlock`) must be rejected by `Iq4XsRecords`
        //    and accepted by `MixedRecords`.
        let odd_iq4 = MoeExpertMatrix::Iq4XsRecords {
            records: &record_slices,
            byte_offset: 1,
            sb_per_row: sb_in,
        };
        assert!(
            pool4
                .execute_moe_subset_gate_up_swiglu(
                    odd_iq4,
                    ff,
                    0,
                    up_rec_mat,
                    ff,
                    0,
                    in_dim,
                    ff,
                    num_experts,
                    k,
                    top_k,
                    &unique_experts[..1],
                    &[0, group_offsets[1]],
                    &group_slots[..group_offsets[1]],
                    &slot_cols[..group_offsets[1]],
                    &x_f32,
                    Some(&x_q8k),
                    true,
                    &mut sub_hidden,
                )
                .is_err()
        );
        Ok(())
    }
}
