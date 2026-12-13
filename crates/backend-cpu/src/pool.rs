//! Persistent zero-lock CPU worker thread pool for row-parallel K-column execution.
//!
//! Spawns `num_threads - 1` background threads once at backend initialization and dispatches
//! work via atomic epoch/done counters with brief spin-before-park (Dekker `SeqCst` fence)
//! so hot matmuls perform zero heap allocations and acquire zero locks.

use std::hint;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle, Thread};

use fwe_core::quant::{Iq4XsBlock, Q8KBlock};

use crate::simd_x86::eval_rows_k_col;

/// Iterations workers spin before parking to eliminate wake latency between adjacent matmuls.
const WORKER_SPIN_ITERS: u32 = 4096;

/// Minimum row count per thread before engaging background workers.
const MIN_ROWS_PER_WORKER: usize = 8;

/// Immutable description of one active row-parallel dispatch.
///
/// The caller thread guarantees that `weights_ptr`, `activations_ptr`, and `output_ptr` remain
/// valid for the entire duration between epoch increment and `done_count == worker_count`, and
/// that each worker writes strictly disjoint row ranges `[row_start..row_end)` of `output_ptr`.
struct DispatchTask {
    weights_ptr: *const Iq4XsBlock,
    weights_len: usize,
    activations_ptr: *const Q8KBlock,
    activations_len: usize,
    output_ptr: *mut f32,
    sb_per_row: usize,
    total_rows: usize,
    k: usize,
    use_avx2: bool,
    active_threads: usize,
}

// SAFETY: `DispatchTask` points to shared immutable inputs and a column-major output buffer
// partitioned into strictly disjoint row indices across worker IDs `0..active_threads`.
unsafe impl Sync for DispatchTask {}
unsafe impl Send for DispatchTask {}

struct PoolShared {
    epoch: AtomicU64,
    done_count: AtomicUsize,
    shutdown: AtomicBool,
    task_ptr: AtomicPtr<DispatchTask>,
    sleeping: Vec<AtomicBool>,
}

/// Persistent row-parallel worker pool with zero locks and zero hot-path allocations.
#[derive(Debug)]
pub struct RowWorkerPool {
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
    #[allow(clippy::too_many_arguments)]
    pub fn execute_rows(
        &self,
        weight_blocks: &[Iq4XsBlock],
        activation_blocks: &[Q8KBlock],
        sb_per_row: usize,
        total_rows: usize,
        k: usize,
        use_avx2: bool,
        output: &mut [f32],
    ) {
        if total_rows == 0
            || sb_per_row == 0
            || k == 0
            || k > fwe_core::tensor::MAX_DECODE_COLUMNS
            || weight_blocks.len() < total_rows.saturating_mul(sb_per_row)
            || activation_blocks.len() < k.saturating_mul(sb_per_row)
            || output.len() < k.saturating_mul(total_rows)
        {
            return;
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
            return;
        }

        let bg_total = self.threads.len();
        let mut task = DispatchTask {
            weights_ptr: weight_blocks.as_ptr(),
            weights_len: weight_blocks.len(),
            activations_ptr: activation_blocks.as_ptr(),
            activations_len: activation_blocks.len(),
            output_ptr: output.as_mut_ptr(),
            sb_per_row,
            total_rows,
            k,
            use_avx2,
            active_threads,
        };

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

        self.shared
            .task_ptr
            .store(&mut task as *mut DispatchTask, Ordering::Release);
        self.shared.done_count.store(0, Ordering::Release);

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
            unsafe {
                run_worker_slice(&task, start, end);
            }
        }
        // `_guard` drops here, spinning until all `bg_total` workers finish and clearing `task_ptr`.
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
            // SAFETY: caller keeps `DispatchTask` and its backing slices alive until
            // `done_count == bg_total`; this worker only writes its disjoint `[start..end)` rows.
            unsafe {
                let task = &*ptr;
                let (start, end) = row_partition(worker_slot, task.active_threads, task.total_rows);
                if start < end {
                    run_worker_slice(task, start, end);
                }
            }
        }
        shared.done_count.fetch_add(1, Ordering::Release);
    }
}

/// Executes `[row_start..row_end)` directly into the disjoint rows of `task.output_ptr`.
///
/// # Safety
/// - `task.weights_ptr` and `task.activations_ptr` must be valid for their recorded lengths.
/// - No other thread may read or write `output_ptr[col * total_rows + r]` for `r in row_start..row_end`
///   and `col in 0..task.k` concurrently.
unsafe fn run_worker_slice(task: &DispatchTask, row_start: usize, row_end: usize) {
    let sb = task.sb_per_row;
    let k = task.k;

    // SAFETY: slice bounds validated by `RowSliceJob::validate` before dispatch.
    let weights = unsafe { core::slice::from_raw_parts(task.weights_ptr, task.weights_len) };
    let activations =
        unsafe { core::slice::from_raw_parts(task.activations_ptr, task.activations_len) };

    // Use a small stack buffer for small row slices or write per-row directly into disjoint
    // elements via raw pointer writes without creating overlapping `&mut [f32]` references.
    const STACK_TILE_ROWS: usize = 64;
    let mut tile_buf = [0.0_f32; STACK_TILE_ROWS * fwe_core::tensor::MAX_DECODE_COLUMNS];

    let mut r = row_start;
    while r < row_end {
        let tile_rows = (row_end - r).min(STACK_TILE_ROWS);
        let tile_out = &mut tile_buf[..k * tile_rows];
        let tile_weights = &weights[r * sb..(r + tile_rows) * sb];

        eval_rows_k_col(
            tile_weights,
            activations,
            sb,
            0,
            tile_rows,
            tile_rows,
            k,
            task.use_avx2,
            tile_out,
        );

        // Scatter-free contiguous row-tile copy per column into disjoint output slots.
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
        let rows = 131usize;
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

        let pool1 = RowWorkerPool::new(1)?;
        let pool4 = RowWorkerPool::new(4)?;
        let mut out1 = vec![0.0_f32; k * rows];
        let mut out4 = vec![0.0_f32; k * rows];

        pool1.execute_rows(&weights, &acts, sb_per_row, rows, k, true, &mut out1);
        for _ in 0..5 {
            pool4.execute_rows(&weights, &acts, sb_per_row, rows, k, true, &mut out4);
            for (i, (&a, &b)) in out1.iter().zip(out4.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "mismatch at idx {i}");
            }
        }
        Ok(())
    }
}
