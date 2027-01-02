//! Dedicated lock-free async FPGA worker thread driven over `HostRingPair`.
//!
//! Moves all XDMA H2C activation `pwrite`, BAR0 engine kicks, status polling, and C2H result
//! `pread` off the host P-core worker pool onto one dedicated background thread (optionally
//! pinned to an E-core via Linux `sched_setaffinity`). Hot-path submission and completion use
//! pre-allocated buffers and the lock-free SPSC rings in `crate::ring` with zero mutexes and
//! zero heap allocations.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, Ordering, fence};
use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle, Thread};
use std::time::Instant;

use fwe_core::backend::BackendError;
use fwe_core::quant::{Iq4XsBlock, Q8KBlock};
use fwe_core::tensor::{ColumnBatch, MAX_BATCH_COLUMNS};

use crate::format::{
    FPGA_MAX_SUPER_BLOCKS, FormatError, burst_weight_byte_len, repack_iq4_xs_burst_4row,
    unpack_iq4_xs_burst_4row,
};
use crate::job::{BatchLayout, ColumnMajorOut, run_column_chunks, scatter_batch, simulate_job};
use crate::probe::{FinishMarks, FpgaCallTiming, JobPhaseTimes, SubmitMarks, WorkerMarks};
use crate::queue::{
    BatchActivation, BatchJob, DDR4_QUEUE_RES_BYTES, DDR4_QUEUE_STAGE_BYTES, QueuePlan,
    simulate_queue,
};
use crate::ring::{CompletionSlot, DescriptorSlot, HostRingPair, RingConsumer, RingProducer};
use crate::xdma::{AlignedBuffer, XdmaDevice, XdmaError, XdmaJobStats};
use crate::{FpgaError, UploadedWeightSlice};

/// Ring depth for the worker SPSC submission and completion queues (power of two >= 2).
const WORKER_RING_CAPACITY: usize = 8;

/// Brief spin window (~20-50 us) before parking the worker thread between inference requests.
const WORKER_SPIN_ITERS: u32 = 4096;

/// `DescriptorSlot::flags` bit: compute a K-column IQ4_XS x Q8_K slice job.
const DESC_FLAG_COMPUTE: u32 = 0;

/// `DescriptorSlot::flags` bit: cold-path DDR4 upload of a repacked weight slice.
const DESC_FLAG_UPLOAD: u32 = 1;

/// `DescriptorSlot::flags` value: run the batch planned in `WorkerShared::queue_plan` through
/// the engine's descriptor queue.
const DESC_FLAG_QUEUE: u32 = 2;

/// `CompletionSlot::status` code for successful job completion.
const COMP_STATUS_OK: u32 = 0;

/// `CompletionSlot::status` code indicating an error stored in `WorkerShared::result_error`.
const COMP_STATUS_ERR: u32 = 1;

/// Execution target owned exclusively by the dedicated FPGA worker thread.
pub(crate) enum WorkerExecutor {
    Simulated {
        slices: Vec<(UploadedWeightSlice, Vec<Iq4XsBlock>)>,
        /// Columns per simulated engine job (the `K_MAX` a bitstream would report).
        job_columns: usize,
        /// Whether the simulated bitstream exposes a descriptor queue (`Q_PARAMS != 0`).
        has_queue: bool,
    },
    Xdma {
        device: Box<XdmaDevice>,
    },
}

struct WorkerShared {
    /// Pre-allocated activation staging buffer (`MAX_BATCH_COLUMNS * FPGA_MAX_SUPER_BLOCKS`).
    act_blocks: Box<[UnsafeCell<Q8KBlock>]>,
    /// Pre-allocated page-aligned C2H readback buffer: each engine job of the in-flight batch
    /// DMAs its row-major results into its `BatchLayout` region here, and the producer
    /// transposes them straight into the caller's output columns.
    result_raw: UnsafeCell<AlignedBuffer>,
    /// Telemetry counters written by the worker before publishing `CompletionSlot`.
    result_stats: UnsafeCell<XdmaJobStats>,
    /// Optional error written by the worker before publishing `CompletionSlot`.
    result_error: UnsafeCell<Option<FpgaError>>,
    /// Probe marks written by the worker before publishing `CompletionSlot` (probe on only).
    result_marks: UnsafeCell<WorkerMarks>,
    /// Call probe switch; the producer flips it only while idle, and the next descriptor push
    /// (`Release`) publishes it to the worker.
    probe: AtomicBool,
    /// Cold-path 4 KiB-aligned weight upload buffer for live XDMA DDR4 transfers.
    upload_ddr_staging: UnsafeCell<Option<AlignedBuffer>>,
    /// Byte length of the staged DDR4 upload in `upload_ddr_staging`.
    upload_ddr_len: UnsafeCell<usize>,
    /// Cold-path simulated slice payload transferred to the worker during upload.
    upload_sim_payload: UnsafeCell<Option<(UploadedWeightSlice, Vec<Iq4XsBlock>)>>,
    /// Descriptor-queue staging (descriptors and activation sets), allocated on first batch.
    queue_stage: UnsafeCell<Option<AlignedBuffer>>,
    /// Descriptor-queue result arena readback, allocated on first batch.
    queue_results: UnsafeCell<Option<AlignedBuffer>>,
    /// The batch in flight (written by the producer before the push).
    queue_plan: UnsafeCell<QueuePlan>,
    /// Dekker sleep flag: `true` only while the worker is about to park or parked.
    worker_sleeping: AtomicBool,
    /// Shutdown signal checked by the worker thread when the submission ring is empty.
    shutdown: AtomicBool,
}

// SAFETY: `AsyncFpgaWorker` enforces strict single-in-flight discipline via `in_flight_seq`.
// The producer thread accesses the `UnsafeCell` fields ONLY when `in_flight_seq.is_none()`.
// Between `submit_tx.try_push` (`Release`) and `complete_rx.try_pop` (`Acquire`), the worker
// thread has exclusive access to every `UnsafeCell` field.
unsafe impl Send for WorkerShared {}
// SAFETY: Same disjoint-phase SPSC handoff invariant as `Send` above.
unsafe impl Sync for WorkerShared {}

/// Dedicated background FPGA worker thread communicating over lock-free SPSC rings.
pub(crate) struct AsyncFpgaWorker {
    shared: Arc<WorkerShared>,
    submit_tx: RingProducer<DescriptorSlot>,
    complete_rx: RingConsumer<CompletionSlot>,
    thread: Thread,
    handle: Option<JoinHandle<()>>,
    next_seq: u64,
    /// Currently executing descriptor, if any.
    in_flight: Option<(u64, InFlight)>,
    /// Jobs per queue batch (`None`: the bitstream has no descriptor queue).
    queue_depth: Option<usize>,
    /// Sequence of the next queued job (16 bits, as the completion records carry it).
    queue_seq: u16,
    max_rows: usize,
    pin_cpu: Option<usize>,
    poll_mode: Option<bool>,
    is_hardware: bool,
    job_columns: usize,
    /// Producer copy of the call probe switch.
    probe: bool,
    /// Producer marks of the probed call in flight.
    submit_marks: Option<SubmitMarks>,
    /// Timeline of the last probed call that finished cleanly.
    last_timing: Option<FpgaCallTiming>,
}

/// What the descriptor in flight does, so `finish_*` can check it is finishing the right kind.
#[derive(Debug, Clone, Copy)]
enum InFlight {
    Upload,
    Compute(BatchLayout),
    Queue,
}

impl core::fmt::Debug for AsyncFpgaWorker {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AsyncFpgaWorker")
            .field("max_rows", &self.max_rows)
            .field("pin_cpu", &self.pin_cpu)
            .field("poll_mode", &self.poll_mode)
            .field("is_hardware", &self.is_hardware)
            .field("job_columns", &self.job_columns)
            .field("in_flight", &self.in_flight)
            .finish()
    }
}

impl AsyncFpgaWorker {
    /// Spawns a dedicated FPGA worker owning `executor` with pre-allocated staging for `max_rows`
    /// and optional Linux CPU affinity `pin_cpu` (e.g. an E-core outside the P-core worker pool).
    pub(crate) fn spawn(
        executor: WorkerExecutor,
        max_rows: usize,
        pin_cpu: Option<usize>,
    ) -> Result<Self, FpgaError> {
        let result_cap = BatchLayout::readback_capacity(max_rows, MAX_BATCH_COLUMNS)
            .ok_or(FpgaError::Format(FormatError::SizeOverflow))?;
        let act_cap = MAX_BATCH_COLUMNS
            .checked_mul(FPGA_MAX_SUPER_BLOCKS)
            .ok_or(FpgaError::Format(FormatError::SizeOverflow))?;

        let poll_mode = match &executor {
            WorkerExecutor::Simulated { .. } => None,
            WorkerExecutor::Xdma { device } => device.poll_mode(),
        };
        let is_hardware = matches!(executor, WorkerExecutor::Xdma { .. });
        let job_columns = match &executor {
            WorkerExecutor::Simulated { job_columns, .. } => *job_columns,
            WorkerExecutor::Xdma { device } => device.job_columns(),
        };
        let queue_depth = match &executor {
            WorkerExecutor::Simulated { has_queue, .. } => {
                has_queue.then_some(crate::queue::SIMULATED_QUEUE_DEPTH)
            }
            WorkerExecutor::Xdma { device } => device.queue_params().map(|q| q.depth()),
        };

        let rings = HostRingPair::new(WORKER_RING_CAPACITY).map_err(|_| {
            FpgaError::Backend(BackendError::InvalidCapability(
                "failed to allocate FPGA SPSC worker ring",
            ))
        })?;
        let HostRingPair {
            submit_tx,
            submit_rx,
            complete_tx,
            complete_rx,
        } = rings;

        let mut act_vec = Vec::with_capacity(act_cap);
        for _ in 0..act_cap {
            act_vec.push(UnsafeCell::new(Q8KBlock::zero()));
        }
        let result_raw = AlignedBuffer::new_zeroed(result_cap)?;

        let shared = Arc::new(WorkerShared {
            act_blocks: act_vec.into_boxed_slice(),
            result_raw: UnsafeCell::new(result_raw),
            result_stats: UnsafeCell::new(XdmaJobStats::default()),
            result_error: UnsafeCell::new(None),
            result_marks: UnsafeCell::new(WorkerMarks::default()),
            probe: AtomicBool::new(false),
            upload_ddr_staging: UnsafeCell::new(None),
            upload_ddr_len: UnsafeCell::new(0),
            upload_sim_payload: UnsafeCell::new(None),
            queue_stage: UnsafeCell::new(None),
            queue_results: UnsafeCell::new(None),
            queue_plan: UnsafeCell::new(QueuePlan::default()),
            worker_sleeping: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
        });

        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), FpgaError>>(1);
        let shared_worker = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("fwe-fpga-worker".to_owned())
            .spawn(move || {
                if let Some(cpu) = pin_cpu
                    && let Err(err) = pin_current_thread_to_cpu(cpu)
                {
                    let _ = ready_tx.send(Err(err));
                    return;
                }
                let _ = ready_tx.send(Ok(()));
                worker_loop(executor, shared_worker, submit_rx, complete_tx);
            })
            .map_err(|err| FpgaError::WorkerSpawnFailed { source: err })?;

        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                let _ = handle.join();
                return Err(err);
            }
            Err(_) => {
                let _ = handle.join();
                return Err(FpgaError::WorkerDisconnected);
            }
        }

        let thread = handle.thread().clone();
        Ok(Self {
            shared,
            submit_tx,
            complete_rx,
            thread,
            handle: Some(handle),
            next_seq: 1,
            in_flight: None,
            queue_depth,
            queue_seq: 1,
            max_rows,
            pin_cpu,
            poll_mode,
            is_hardware,
            job_columns,
            probe: false,
            submit_marks: None,
            last_timing: None,
        })
    }

    /// Turns the per-call latency probe on or off once any in-flight job has drained.
    pub(crate) fn set_probe(&mut self, on: bool) -> Result<(), FpgaError> {
        self.drain_in_flight()?;
        self.probe = on;
        self.submit_marks = None;
        self.last_timing = None;
        self.shared.probe.store(on, Ordering::Relaxed);
        Ok(())
    }

    /// Timeline of the last probed compute call that finished cleanly.
    #[must_use]
    pub(crate) const fn last_timing(&self) -> Option<FpgaCallTiming> {
        self.last_timing
    }

    #[must_use]
    pub(crate) const fn is_hardware(&self) -> bool {
        self.is_hardware
    }

    #[must_use]
    pub(crate) const fn job_columns(&self) -> usize {
        self.job_columns
    }

    #[must_use]
    pub(crate) const fn poll_mode(&self) -> Option<bool> {
        self.poll_mode
    }

    #[must_use]
    pub(crate) const fn pinned_cpu(&self) -> Option<usize> {
        self.pin_cpu
    }

    /// Blocks until any previously abandoned in-flight job completes so shared staging buffers
    /// are exclusively owned by the producer again.
    pub(crate) fn drain_in_flight(&mut self) -> Result<(), FpgaError> {
        let Some((expected_seq, _)) = self.in_flight else {
            return Ok(());
        };
        let comp = self.wait_completion(expected_seq)?;
        if comp.status != COMP_STATUS_OK {
            // SAFETY: `wait_completion` cleared `in_flight` after `complete_rx.try_pop()`
            // (`Acquire`), so producer has exclusive access to `result_error`.
            let _ = unsafe { (*self.shared.result_error.get()).take() };
        }
        Ok(())
    }

    /// Drains the job `seq` if it is the one in flight; any other sequence is stale and leaves
    /// live work alone.
    pub(crate) fn abandon(&mut self, seq: u64) {
        if matches!(self.in_flight, Some((active, _)) if active == seq) {
            let _ = self.drain_in_flight();
        }
    }

    /// Cold-path upload: repacks `weight_blocks` into 4-row burst order and transfers them into
    /// FPGA DDR4 (or simulated slice memory) via the worker thread.
    pub(crate) fn upload_iq4_xs_slice(
        &mut self,
        ddr_base: u64,
        weight_blocks: &[Iq4XsBlock],
        nb: usize,
        n_rows: usize,
    ) -> Result<UploadedWeightSlice, FpgaError> {
        self.drain_in_flight()?;
        let byte_len = burst_weight_byte_len(nb, n_rows)?;
        let byte_len_u64 = byte_len as u64;
        let handle = UploadedWeightSlice {
            ddr_base,
            byte_len: byte_len_u64,
            rows: n_rows,
            super_blocks_per_row: nb,
        };

        if self.is_hardware {
            // SAFETY: `in_flight_seq.is_none()` guarantees exclusive producer ownership.
            unsafe {
                let staging_slot = &mut *self.shared.upload_ddr_staging.get();
                let need_realloc = match staging_slot {
                    Some(buf) => buf.len() < byte_len,
                    None => true,
                };
                if need_realloc {
                    *staging_slot = Some(AlignedBuffer::new_zeroed(byte_len)?);
                }
                let staging = staging_slot
                    .as_mut()
                    .ok_or(XdmaError::AllocationFailed { bytes: byte_len })?;
                repack_iq4_xs_burst_4row(weight_blocks, nb, n_rows, staging.as_mut_slice())?;
                *self.shared.upload_ddr_len.get() = byte_len;
            }
        } else {
            let mut tmp = vec![0u8; byte_len];
            repack_iq4_xs_burst_4row(weight_blocks, nb, n_rows, &mut tmp)?;
            let roundtripped = unpack_iq4_xs_burst_4row(&tmp, nb, n_rows)?;
            // SAFETY: `in_flight_seq.is_none()` guarantees exclusive producer ownership.
            unsafe {
                *self.shared.upload_sim_payload.get() = Some((handle, roundtripped));
            }
        }

        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        let desc = DescriptorSlot {
            sequence: seq,
            weight_ddr_addr: ddr_base,
            activation_host_addr: 0,
            result_host_addr: 0,
            row_count: u32::try_from(n_rows).map_err(|_| FormatError::SizeOverflow)?,
            super_blocks_per_row: u32::try_from(nb).map_err(|_| FormatError::SizeOverflow)?,
            column_count: 0,
            format_code: 0,
            flags: DESC_FLAG_UPLOAD,
        };
        self.enqueue_and_wake(desc, InFlight::Upload)?;
        let comp = self.wait_completion(seq)?;
        if comp.status != COMP_STATUS_OK {
            // SAFETY: completion popped with `Acquire`; producer has exclusive access.
            let err = unsafe { (*self.shared.result_error.get()).take() };
            return Err(err.unwrap_or(FpgaError::WorkerDisconnected));
        }
        Ok(handle)
    }

    /// Hot-path non-blocking submit: copies `activation_blocks` into the pre-allocated staging
    /// buffer, enqueues one `DescriptorSlot` onto the SPSC ring, and returns immediately so the
    /// host P-core pool can compute complementary rows concurrently.
    pub(crate) fn submit_compute(
        &mut self,
        slice: UploadedWeightSlice,
        activation_blocks: &[Q8KBlock],
        columns: ColumnBatch,
    ) -> Result<u64, FpgaError> {
        let t_entry = self.probe.then(Instant::now);
        self.submit_marks = None;
        self.last_timing = None;
        self.drain_in_flight()?;
        let k = columns.get();
        let nb = slice.super_blocks_per_row;
        let expected_acts = k
            .checked_mul(nb)
            .ok_or(FpgaError::Format(FormatError::SizeOverflow))?;
        if activation_blocks.len() != expected_acts {
            return Err(FpgaError::ActivationLengthMismatch {
                expected: expected_acts,
                actual: activation_blocks.len(),
            });
        }
        if expected_acts > self.shared.act_blocks.len() {
            return Err(FpgaError::Format(FormatError::InvalidSuperBlockCount {
                nb,
            }));
        }
        if slice.rows > self.max_rows {
            return Err(FpgaError::SliceExceedsScratch {
                slice_rows: slice.rows,
                max_rows: self.max_rows,
            });
        }
        let layout = BatchLayout::new(self.job_columns, slice.rows, k)?;
        // SAFETY: the worker is idle (`drain_in_flight` above); the buffer length is immutable.
        let raw_cap = unsafe { (*self.shared.result_raw.get()).len() };
        if layout.readback_bytes() > raw_cap {
            return Err(FpgaError::SliceExceedsScratch {
                slice_rows: slice.rows,
                max_rows: self.max_rows,
            });
        }

        // SAFETY: `in_flight_seq.is_none()` (enforced by `drain_in_flight` above), so the worker
        // is idle and producer owns `act_blocks` exclusively.
        unsafe {
            let dst_ptr = self
                .shared
                .act_blocks
                .as_ptr()
                .cast::<Q8KBlock>()
                .cast_mut();
            core::ptr::copy_nonoverlapping(activation_blocks.as_ptr(), dst_ptr, expected_acts);
        }

        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        let desc = DescriptorSlot {
            sequence: seq,
            weight_ddr_addr: slice.ddr_base,
            activation_host_addr: 0,
            result_host_addr: 0,
            row_count: u32::try_from(slice.rows).map_err(|_| FormatError::SizeOverflow)?,
            super_blocks_per_row: u32::try_from(nb).map_err(|_| FormatError::SizeOverflow)?,
            column_count: u16::try_from(k).map_err(|_| FormatError::SizeOverflow)?,
            format_code: 0,
            flags: DESC_FLAG_COMPUTE,
        };
        // Stamped before the push: once the descriptor is in the ring (and the worker unparked)
        // the worker may pop it before this thread runs again, so a later stamp would move
        // wake time into `push_ns`.
        let t_staged = self.probe.then(Instant::now);
        let woke_parked = self.enqueue_and_wake(desc, InFlight::Compute(layout))?;
        if let (Some(entered), Some(staged)) = (t_entry, t_staged) {
            self.submit_marks = Some(SubmitMarks {
                entered,
                staged,
                returned: Instant::now(),
                woke_parked,
            });
        }
        Ok(seq)
    }

    /// Hot-path completion: verifies `expected_seq` matches the active job without disturbing
    /// unrelated live work, validates the output shape, waits on the SPSC completion ring, and
    /// transposes the row-major readback straight into the caller's columns.
    pub(crate) fn finish_compute(
        &mut self,
        expected_seq: u64,
        output: &mut ColumnMajorOut<'_>,
    ) -> Result<XdmaJobStats, FpgaError> {
        let t_entry = self.probe.then(Instant::now);
        let Some((active_seq, layout)) = self.in_flight else {
            return Err(FpgaError::WorkerSequenceMismatch {
                expected: expected_seq,
                actual: 0,
            });
        };
        if active_seq != expected_seq {
            return Err(FpgaError::WorkerSequenceMismatch {
                expected: expected_seq,
                actual: active_seq,
            });
        }
        let InFlight::Compute(layout) = layout else {
            let _ = self.drain_in_flight();
            return Err(FpgaError::WorkerSequenceMismatch {
                expected: expected_seq,
                actual: active_seq,
            });
        };
        if let Err(err) = output.check_shape(layout.n_rows(), layout.columns()) {
            let _ = self.drain_in_flight();
            return Err(err);
        }
        let comp = self.wait_completion(expected_seq)?;
        let t_popped = self.probe.then(Instant::now);
        if comp.status != COMP_STATUS_OK {
            // SAFETY: completion popped with `Acquire`; producer owns `result_error`.
            let err = unsafe { (*self.shared.result_error.get()).take() };
            return Err(err.unwrap_or(FpgaError::WorkerDisconnected));
        }
        // SAFETY: completion popped with `Acquire`; the worker finished writing `result_raw`,
        // `result_stats` and `result_marks` before pushing the `CompletionSlot` (`Release`),
        // and touches none of them again until the next descriptor is pushed.
        let (raw, stats, worker_marks) = unsafe {
            (
                (*self.shared.result_raw.get()).as_slice(),
                *self.shared.result_stats.get(),
                *self.shared.result_marks.get(),
            )
        };
        scatter_batch(&layout, raw, output)?;
        if let (Some(submit), Some(entered), Some(popped)) =
            (self.submit_marks.take(), t_entry, t_popped)
        {
            let finish = FinishMarks {
                entered,
                popped,
                scattered: Instant::now(),
            };
            self.last_timing = FpgaCallTiming::join(submit, worker_marks, finish);
        }
        Ok(stats)
    }

    /// Jobs one queue batch may hold (`None` when the bitstream has no descriptor queue).
    #[must_use]
    pub(crate) const fn queue_depth(&self) -> Option<usize> {
        self.queue_depth
    }

    /// Non-blocking batch submit: lays the batch out (`QueuePlan::build`) straight into the
    /// shared staging buffer and enqueues one queue descriptor for the worker.
    pub(crate) fn submit_batch(
        &mut self,
        acts: &[BatchActivation<'_>],
        jobs: &[BatchJob],
    ) -> Result<u64, FpgaError> {
        self.submit_marks = None;
        self.last_timing = None;
        self.drain_in_flight()?;
        let Some(depth) = self.queue_depth else {
            return Err(FpgaError::Xdma(XdmaError::QueueUnsupported { q_params: 0 }));
        };
        if let Some(job) = jobs.iter().find(|j| j.slice().rows() > self.max_rows) {
            return Err(FpgaError::SliceExceedsScratch {
                slice_rows: job.slice().rows(),
                max_rows: self.max_rows,
            });
        }
        // SAFETY: the worker is idle (`drain_in_flight` above), so the producer owns the queue
        // buffers and the plan until the push below.
        unsafe {
            let stage_slot = &mut *self.shared.queue_stage.get();
            if stage_slot.is_none() {
                *stage_slot = Some(AlignedBuffer::new_zeroed(DDR4_QUEUE_STAGE_BYTES)?);
                *self.shared.queue_results.get() =
                    Some(AlignedBuffer::new_zeroed(DDR4_QUEUE_RES_BYTES)?);
            }
            let stage = stage_slot
                .as_mut()
                .ok_or(XdmaError::AllocationFailed {
                    bytes: DDR4_QUEUE_STAGE_BYTES,
                })?
                .as_mut_slice();
            *self.shared.queue_plan.get() =
                QueuePlan::build(acts, jobs, self.job_columns, depth, self.queue_seq, stage)?;
        }
        self.queue_seq = self.queue_seq.wrapping_add(jobs.len() as u16);

        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        let desc = DescriptorSlot {
            sequence: seq,
            weight_ddr_addr: 0,
            activation_host_addr: 0,
            result_host_addr: 0,
            row_count: 0,
            super_blocks_per_row: 0,
            column_count: 0,
            format_code: 0,
            flags: DESC_FLAG_QUEUE,
        };
        self.enqueue_and_wake(desc, InFlight::Queue)?;
        Ok(seq)
    }

    /// Waits for the batch `expected_seq` and transposes every job's results into `outputs`
    /// (one view per job, in job order).
    pub(crate) fn finish_batch(
        &mut self,
        expected_seq: u64,
        outputs: &mut [ColumnMajorOut<'_>],
    ) -> Result<XdmaJobStats, FpgaError> {
        match self.in_flight {
            Some((active, InFlight::Queue)) if active == expected_seq => {}
            Some((active, _)) => {
                return Err(FpgaError::WorkerSequenceMismatch {
                    expected: expected_seq,
                    actual: active,
                });
            }
            None => {
                return Err(FpgaError::WorkerSequenceMismatch {
                    expected: expected_seq,
                    actual: 0,
                });
            }
        }
        let comp = self.wait_completion(expected_seq)?;
        if comp.status != COMP_STATUS_OK {
            // SAFETY: completion popped with `Acquire`; producer owns `result_error`.
            let err = unsafe { (*self.shared.result_error.get()).take() };
            return Err(err.unwrap_or(FpgaError::WorkerDisconnected));
        }
        // SAFETY: completion popped with `Acquire`; the worker finished the result arena and
        // stats before pushing the `CompletionSlot` (`Release`).
        let (plan, raw, stats) = unsafe {
            (
                &*self.shared.queue_plan.get(),
                (*self.shared.queue_results.get())
                    .as_ref()
                    .map(AlignedBuffer::as_slice)
                    .unwrap_or_default(),
                *self.shared.result_stats.get(),
            )
        };
        plan.scatter(raw, outputs)?;
        Ok(stats)
    }

    /// Pushes `desc` and unparks the worker if it sleeps; returns whether it had to be unparked.
    fn enqueue_and_wake(
        &mut self,
        desc: DescriptorSlot,
        kind: InFlight,
    ) -> Result<bool, FpgaError> {
        if self.submit_tx.try_push(desc).is_err() {
            return Err(FpgaError::WorkerRingFull);
        }
        self.in_flight = Some((desc.sequence, kind));
        fence(Ordering::SeqCst);
        let sleeping = self.shared.worker_sleeping.load(Ordering::SeqCst);
        if sleeping {
            self.thread.unpark();
        }
        Ok(sleeping)
    }

    fn wait_completion(&mut self, expected_seq: u64) -> Result<CompletionSlot, FpgaError> {
        let mut spins = 0u32;
        loop {
            if let Some(comp) = self.complete_rx.try_pop() {
                // Clear `in_flight` immediately once the single completion is popped so a
                // subsequent `drain_in_flight` or `Drop` can never spin forever on desync.
                self.in_flight = None;
                if comp.sequence != expected_seq {
                    return Err(FpgaError::WorkerSequenceMismatch {
                        expected: expected_seq,
                        actual: comp.sequence,
                    });
                }
                return Ok(comp);
            }
            spins = spins.saturating_add(1);
            if spins < WORKER_SPIN_ITERS {
                core::hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
    }
}

impl Drop for AsyncFpgaWorker {
    fn drop(&mut self) {
        let _ = self.drain_in_flight();
        self.shared.shutdown.store(true, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        self.thread.unpark();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn worker_loop(
    mut executor: WorkerExecutor,
    shared: Arc<WorkerShared>,
    mut submit_rx: RingConsumer<DescriptorSlot>,
    mut complete_tx: RingProducer<CompletionSlot>,
) {
    let mut spins = 0u32;
    loop {
        if let Some(desc) = submit_rx.try_pop() {
            spins = 0;
            let probe = shared.probe.load(Ordering::Relaxed);
            let popped = probe.then(Instant::now);
            let mut phases = JobPhaseTimes::default();
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                execute_descriptor(&mut executor, &shared, desc, probe, &mut phases)
            }));
            if probe {
                // SAFETY: worker exclusively owns `result_marks` until pushing completion.
                unsafe {
                    *shared.result_marks.get() = WorkerMarks {
                        popped,
                        done: Some(Instant::now()),
                        phases,
                    };
                }
            }
            let (status, cycles) = match outcome {
                Ok(Ok(stats)) => {
                    // SAFETY: worker exclusively owns `result_stats` until pushing completion.
                    unsafe {
                        *shared.result_stats.get() = stats;
                    }
                    (COMP_STATUS_OK, stats.cycles.min(u64::from(u32::MAX)) as u32)
                }
                Ok(Err(err)) => {
                    // SAFETY: worker exclusively owns `result_error` until pushing completion.
                    unsafe {
                        *shared.result_error.get() = Some(err);
                    }
                    (COMP_STATUS_ERR, 0)
                }
                Err(_) => {
                    // A panic inside the job skipped `take_probe_phases`; drop the partial phases
                    // and the in-flight START mark so they cannot leak into the next call.
                    if let WorkerExecutor::Xdma { device } = &mut executor {
                        device.reset_probe();
                    }
                    // SAFETY: worker exclusively owns `result_error` until pushing completion.
                    unsafe {
                        *shared.result_error.get() = Some(FpgaError::WorkerPanicked);
                    }
                    (COMP_STATUS_ERR, 0)
                }
            };
            let comp = CompletionSlot {
                sequence: desc.sequence,
                status,
                cycles,
            };
            while complete_tx.try_push(comp).is_err() {
                core::hint::spin_loop();
            }
            continue;
        }
        if shared.shutdown.load(Ordering::SeqCst) {
            break;
        }
        if spins < WORKER_SPIN_ITERS {
            spins += 1;
            core::hint::spin_loop();
            continue;
        }
        shared.worker_sleeping.store(true, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        if !submit_rx.is_empty() || shared.shutdown.load(Ordering::SeqCst) {
            shared.worker_sleeping.store(false, Ordering::SeqCst);
            spins = 0;
            continue;
        }
        thread::park();
        shared.worker_sleeping.store(false, Ordering::SeqCst);
        spins = 0;
    }
}

fn execute_descriptor(
    executor: &mut WorkerExecutor,
    shared: &WorkerShared,
    desc: DescriptorSlot,
    probe: bool,
    phases: &mut JobPhaseTimes,
) -> Result<XdmaJobStats, FpgaError> {
    match desc.flags {
        DESC_FLAG_UPLOAD => match executor {
            WorkerExecutor::Xdma { device } => {
                // SAFETY: worker exclusively owns `upload_ddr_staging` and `upload_ddr_len`
                // while processing `desc`.
                let (staging, byte_len) = unsafe {
                    let len = *shared.upload_ddr_len.get();
                    let buf = (*shared.upload_ddr_staging.get())
                        .as_ref()
                        .ok_or(XdmaError::AllocationFailed { bytes: len })?;
                    (buf, len)
                };
                if byte_len > staging.len() {
                    return Err(FpgaError::Format(FormatError::SizeOverflow));
                }
                device.drain_in_flight()?;
                device.write_ddr4(desc.weight_ddr_addr, &staging.as_slice()[..byte_len])?;
                Ok(XdmaJobStats::default())
            }
            WorkerExecutor::Simulated { slices, .. } => {
                // SAFETY: worker exclusively owns `upload_sim_payload` while processing `desc`.
                let payload = unsafe { (*shared.upload_sim_payload.get()).take() };
                let Some(entry) = payload else {
                    return Err(FpgaError::Backend(BackendError::HardwareUnavailable(
                        "missing simulated upload payload on FPGA worker",
                    )));
                };
                slices.push(entry);
                Ok(XdmaJobStats::default())
            }
        },
        DESC_FLAG_COMPUTE => {
            let rows = desc.row_count as usize;
            let nb = desc.super_blocks_per_row as usize;
            let k = desc.column_count as usize;
            let act_len = k
                .checked_mul(nb)
                .ok_or(FpgaError::Format(FormatError::SizeOverflow))?;
            if act_len > shared.act_blocks.len() {
                return Err(FpgaError::Format(FormatError::SizeOverflow));
            }
            let job_columns = match executor {
                WorkerExecutor::Xdma { device } => device.job_columns(),
                WorkerExecutor::Simulated { job_columns, .. } => *job_columns,
            };
            let layout = BatchLayout::new(job_columns, rows, k)?;
            // SAFETY: worker has exclusive access to `act_blocks` (read) and `result_raw` (write)
            // between popping `desc` (`Acquire`) and pushing `CompletionSlot` (`Release`).
            let act_slice = unsafe {
                core::slice::from_raw_parts(shared.act_blocks.as_ptr().cast::<Q8KBlock>(), act_len)
            };
            let raw = unsafe { (*shared.result_raw.get()).as_mut_slice() };

            let weight_byte_len = burst_weight_byte_len(nb, rows)? as u64;
            match executor {
                WorkerExecutor::Xdma { device } => {
                    device.set_probe(probe);
                    let stats = run_column_chunks(&layout, nb, act_slice, raw, |acts, job_raw| {
                        let inflight = device.start_job(
                            desc.weight_ddr_addr,
                            weight_byte_len,
                            nb,
                            rows,
                            acts,
                        )?;
                        Ok(device.finish_job(inflight, job_raw)?)
                    });
                    *phases = device.take_probe_phases();
                    stats
                }
                WorkerExecutor::Simulated {
                    slices,
                    job_columns,
                    ..
                } => {
                    let expected_handle = UploadedWeightSlice {
                        ddr_base: desc.weight_ddr_addr,
                        byte_len: weight_byte_len,
                        rows,
                        super_blocks_per_row: nb,
                    };
                    let (_, blocks) = slices.iter().find(|(h, _)| *h == expected_handle).ok_or(
                        BackendError::HardwareUnavailable(
                            "uploaded weight slice handle not found in async simulated FPGA",
                        ),
                    )?;
                    let job_columns = *job_columns;
                    run_column_chunks(&layout, nb, act_slice, raw, |acts, job_raw| {
                        simulate_job(blocks, nb, rows, acts, job_columns, job_raw)
                    })
                }
            }
        }
        DESC_FLAG_QUEUE => {
            // SAFETY: worker exclusively owns the queue buffers and plan while processing `desc`.
            let (plan, stage, results) = unsafe {
                (
                    &*shared.queue_plan.get(),
                    (*shared.queue_stage.get()).as_ref(),
                    (*shared.queue_results.get()).as_mut(),
                )
            };
            let (Some(stage), Some(results)) = (stage, results) else {
                return Err(FpgaError::Xdma(XdmaError::AllocationFailed {
                    bytes: DDR4_QUEUE_STAGE_BYTES,
                }));
            };
            match executor {
                WorkerExecutor::Xdma { device } => {
                    device.set_probe(probe);
                    let stats = device.run_queue(plan, stage.as_slice(), results.as_mut_slice());
                    *phases = device.take_probe_phases();
                    Ok(stats?)
                }
                WorkerExecutor::Simulated { slices, .. } => simulate_queue(
                    slices,
                    stage.as_slice(),
                    plan.jobs.len(),
                    results.as_mut_slice(),
                ),
            }
        }
        _ => Err(FpgaError::Backend(BackendError::InvalidCapability(
            "unknown FPGA worker descriptor flag",
        ))),
    }
}

#[cfg(target_os = "linux")]
pub fn pin_current_thread_to_cpu(cpu: usize) -> Result<(), FpgaError> {
    type CpuMaskWord = core::ffi::c_ulong;
    const WORD_BITS: usize = CpuMaskWord::BITS as usize;
    const CPU_SETSIZE: usize = 1024;
    const CPU_SETSIZE_WORDS: usize = CPU_SETSIZE / WORD_BITS;
    if cpu >= CPU_SETSIZE {
        return Err(FpgaError::InvalidCpuAffinity {
            cpu,
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "CPU index exceeds Linux cpu_set_t limit (1024)",
            ),
        });
    }
    unsafe extern "C" {
        fn sched_setaffinity(
            pid: core::ffi::c_int,
            cpusetsize: usize,
            mask: *const CpuMaskWord,
        ) -> core::ffi::c_int;
    }
    let mut mask = [0 as CpuMaskWord; CPU_SETSIZE_WORDS];
    mask[cpu / WORD_BITS] = (1 as CpuMaskWord) << (cpu % WORD_BITS);
    // SAFETY: `pid = 0` targets the calling thread; `mask` is 128 bytes (`size_of_val(&mask)`)
    // matching Linux `cpu_set_t` (`unsigned long` words on every Linux architecture).
    let rc = unsafe { sched_setaffinity(0, core::mem::size_of_val(&mask), mask.as_ptr()) };
    if rc != 0 {
        return Err(FpgaError::InvalidCpuAffinity {
            cpu,
            source: std::io::Error::last_os_error(),
        });
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
pub fn pin_current_thread_to_cpu(cpu: usize) -> Result<(), FpgaError> {
    Err(FpgaError::InvalidCpuAffinity {
        cpu,
        source: std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "FPGA worker CPU affinity pinning is only supported on Linux",
        ),
    })
}
