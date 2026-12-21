//! Read workers: a fixed pool of threads that perform the reads of a fill plan.
//!
//! [`ReadPool::run`] hands the jobs of one plan to the pool: the calling thread reads alongside
//! the workers, each job exactly once, and every outcome reaches the [`FillSink`] exactly once,
//! on the thread that read it, before `run` returns. A run allocates nothing and takes no lock
//! on its way. A worker spins before it parks, and a worker whose read or sink panics still
//! reports its job, so a run is never stranded.

use std::cell::UnsafeCell;
use std::fmt;
use std::hint;
use std::io;
use std::mem::{self, MaybeUninit};
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle, Thread};

use crate::error::Error;
use crate::file::RecordSource;

/// Spin iterations a worker makes before it parks between runs.
const WORKER_SPIN_ITERS: u32 = 8192;
/// Spin iterations the calling thread makes before it parks for the jobs it did not read
/// itself.
const CALLER_SPIN_ITERS: u32 = 1 << 15;

/// Bit 63 of `Shared::state`: set, every worker exits.
const STATE_SHUTDOWN: u64 = 1 << 63;
/// The low bits of `Shared::state` count the workers inside a run.
const STATE_ACTIVE_BITS: u32 = 12;
const STATE_ACTIVE_MASK: u64 = (1 << STATE_ACTIVE_BITS) - 1;
/// The rest of `Shared::state` is the run counter: it moves when a run starts.
const STATE_EPOCH_MASK: u64 = !(STATE_SHUTDOWN | STATE_ACTIVE_MASK);
const MAX_EPOCH: u64 = STATE_EPOCH_MASK >> STATE_ACTIVE_BITS;
/// Workers a pool can start: one fewer than the counter above holds.
const MAX_WORKERS: usize = (1 << STATE_ACTIVE_BITS) - 1;

/// One record read of a fill plan: [`RecordSource::read_record`] of `(layer, expert)` into
/// `len` bytes at `dst`.
#[derive(Debug, Clone, Copy)]
pub struct ReadJob {
    layer: u32,
    expert: u32,
    dst: NonNull<u8>,
    len: usize,
}

impl ReadJob {
    /// # Safety
    ///
    /// `len` bytes at `dst` must be writable, and nothing else may read or write them before
    /// every [`ReadPool::run`] that receives this job has returned. The destinations of the
    /// jobs of one run must not overlap.
    pub unsafe fn new(layer: u32, expert: u32, dst: NonNull<u8>, len: usize) -> Self {
        Self {
            layer,
            expert,
            dst,
            len,
        }
    }

    /// The expert whose record the job reads.
    #[must_use]
    pub const fn expert(self) -> u32 {
        self.expert
    }
}

/// What a [`ReadPool`] reports for the jobs of a run.
pub trait FillSink: Sync {
    /// The outcome of job `job`, by its index among the run's jobs: called exactly once for
    /// every job, on the thread that read it, before [`ReadPool::run`] returns.
    fn report(&self, job: usize, result: Result<(), Error>);
}

/// The jobs of the run in progress and where they read from and report to. It lives in the
/// pool; workers reach it through `Shared::run`, which points at it from the moment the run
/// counter moves until every worker has left the run.
struct Run<'a> {
    jobs: &'a [ReadJob],
    source: &'a dyn RecordSource,
    sink: &'a dyn FillSink,
    /// The thread calling `run`, for the worker that reads the last job to wake.
    caller: Thread,
}

// SAFETY: the references are only followed by the threads a run is handed to, between the
// run's publication and its withdrawal: the source and the sink are shared there, and the
// jobs' destinations are disjoint (`ReadJob::new`).
unsafe impl Send for Run<'_> {}

struct Shared {
    /// `STATE_SHUTDOWN | run counter << STATE_ACTIVE_BITS | workers inside the run`.
    state: AtomicU64,
    run: AtomicPtr<Run<'static>>,
    /// Index of the next job to be claimed.
    next_job: AtomicUsize,
    /// Jobs claimed and not yet reported.
    remaining: AtomicUsize,
    caller_sleeping: AtomicBool,
    sleeping: Box<[AtomicBool]>,
}

impl Shared {
    /// A worker joins the run in progress.
    fn enter(&self) {
        let mut state = self.state.load(Ordering::Relaxed);
        loop {
            match self.state.compare_exchange_weak(
                state,
                state + 1,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => state = actual,
            }
        }
    }

    /// A worker leaves the run and touches nothing of it any more.
    fn leave(&self) {
        let mut state = self.state.load(Ordering::Relaxed);
        loop {
            match self.state.compare_exchange_weak(
                state,
                state - 1,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => state = actual,
            }
        }
    }

    fn workers_inside(&self) -> u64 {
        self.state.load(Ordering::Acquire) & STATE_ACTIVE_MASK
    }

    fn run_counter(state: u64) -> u64 {
        (state & STATE_EPOCH_MASK) >> STATE_ACTIVE_BITS
    }

    /// Starts a run: moves the counter every worker waits for.
    fn start_run(&self) {
        let mut state = self.state.load(Ordering::SeqCst);
        loop {
            let counter = Self::run_counter(state);
            let next = if counter >= MAX_EPOCH { 1 } else { counter + 1 };
            let updated = (state & !STATE_EPOCH_MASK) | (next << STATE_ACTIVE_BITS);
            match self.state.compare_exchange_weak(
                state,
                updated,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return,
                Err(actual) => state = actual,
            }
        }
    }
}

/// A fixed pool of read workers.
pub struct ReadPool {
    n_threads: usize,
    shared: Arc<Shared>,
    run: Box<UnsafeCell<MaybeUninit<Run<'static>>>>,
    handles: Vec<JoinHandle<()>>,
    threads: Vec<Thread>,
}

impl fmt::Debug for ReadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReadPool")
            .field("threads", &self.n_threads)
            .field("workers_in_run", &self.shared.workers_inside())
            .field("jobs_left", &self.shared.remaining.load(Ordering::Relaxed))
            .finish()
    }
}

impl ReadPool {
    /// Starts `threads - 1` workers, for `threads` threads that read at once: the thread that
    /// calls [`ReadPool::run`] reads alongside them.
    pub fn new(threads: NonZeroUsize) -> io::Result<Self> {
        let n_threads = threads.get();
        let n_workers = n_threads - 1;
        if n_workers > MAX_WORKERS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "read pool thread count exceeds maximum",
            ));
        }
        let sleeping = (0..n_workers)
            .map(|_| AtomicBool::new(false))
            .collect::<Box<[_]>>();
        let shared = Arc::new(Shared {
            state: AtomicU64::new(0),
            run: AtomicPtr::new(ptr::null_mut()),
            next_job: AtomicUsize::new(0),
            remaining: AtomicUsize::new(0),
            caller_sleeping: AtomicBool::new(false),
            sleeping,
        });
        let mut handles = Vec::with_capacity(n_workers);
        let mut threads = Vec::with_capacity(n_workers);
        for worker in 0..n_workers {
            let for_worker = Arc::clone(&shared);
            let spawned = thread::Builder::new()
                .name(format!("fwe-store-read-{worker}"))
                .spawn(move || worker_loop(&for_worker, worker));
            match spawned {
                Ok(handle) => {
                    threads.push(handle.thread().clone());
                    handles.push(handle);
                }
                Err(err) => {
                    shared.state.fetch_or(STATE_SHUTDOWN, Ordering::SeqCst);
                    for thread in &threads {
                        thread.unpark();
                    }
                    for handle in handles {
                        let _ = handle.join();
                    }
                    return Err(err);
                }
            }
        }
        Ok(Self {
            n_threads,
            shared,
            run: Box::new(UnsafeCell::new(MaybeUninit::uninit())),
            handles,
            threads,
        })
    }

    /// Threads that read at once: the workers and the thread that calls `run`.
    #[must_use]
    pub const fn n_threads(&self) -> usize {
        self.n_threads
    }

    /// Performs every job of one fill plan from `source`, and nothing else until each one is
    /// reported to `sink`. Taking the pool by a mutable reference, a run is the only one at a
    /// time.
    ///
    /// When this returns no worker touches a job's destination any more.
    pub fn run(&mut self, source: &dyn RecordSource, jobs: &[ReadJob], sink: &dyn FillSink) {
        let shared = self.shared.as_ref();
        if jobs.is_empty() {
            return;
        }
        let this = Run {
            jobs,
            source,
            sink,
            caller: thread::current(),
        };
        let slot = self.run.get().cast::<Run<'static>>();
        // SAFETY: `Run<'a>` and `Run<'static>` have one layout. The `'static` is bounded by
        // this call: the references are followed only between the publication below and the
        // withdrawal at the end, and this call's arguments outlive it.
        let run = unsafe { mem::transmute::<Run<'_>, Run<'static>>(this) };
        // SAFETY: the slot is uninitialized between runs, and nothing reads it until the run
        // counter moves below.
        unsafe { slot.write(run) };
        shared.next_job.store(0, Ordering::Relaxed);
        shared.remaining.store(jobs.len(), Ordering::Relaxed);
        shared.caller_sleeping.store(false, Ordering::SeqCst);
        // SAFETY: the slot holds this call's run from here until it is dropped at the end.
        shared.run.store(slot, Ordering::Release);
        shared.start_run();
        // One job is the caller's own; only the others need a worker.
        let woken = (jobs.len() - 1).min(self.threads.len());
        for (sleeping, thread) in shared.sleeping.iter().zip(&self.threads).take(woken) {
            if sleeping.load(Ordering::SeqCst) {
                thread.unpark();
            }
        }
        // SAFETY: the run in the slot is this call's, whole and unchanged.
        work(shared, unsafe { &*slot });
        wait_for_jobs(shared);
        // Withdraw the run, then wait for every worker that saw it. A worker that notices
        // this run's counter only now finds no run, or the next one, and touches nothing of
        // this one; it may still be on its way out when the next run starts.
        shared.run.store(ptr::null_mut(), Ordering::SeqCst);
        while shared.workers_inside() != 0 {
            hint::spin_loop();
        }
        // SAFETY: the run is withdrawn and every worker that ever saw it has left.
        unsafe { ptr::drop_in_place(slot) };
    }
}

impl Drop for ReadPool {
    fn drop(&mut self) {
        self.shared.state.fetch_or(STATE_SHUTDOWN, Ordering::SeqCst);
        for thread in &self.threads {
            thread.unpark();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
        // SAFETY: no run is in progress through a mutable borrow of the pool; the slot drops
        // the run a panic could have left in it.
        unsafe { ptr::drop_in_place(self.run.get()) };
    }
}

/// Claims jobs until none are left and reads each one, reporting it.
fn work(shared: &Shared, run: &Run<'_>) {
    loop {
        let index = shared.next_job.fetch_add(1, Ordering::Relaxed);
        let Some(job) = run.jobs.get(index) else {
            return;
        };
        // SAFETY: the job's destination is writable for its whole length and touched by
        // nothing else until the run returns (the contract of `ReadJob::new`).
        let dst = unsafe { slice::from_raw_parts_mut(job.dst.as_ptr(), job.len) };
        let result = catch_unwind(AssertUnwindSafe(|| {
            run.source.read_record(job.layer, job.expert, dst)
        }))
        .unwrap_or(Err(Error::WorkerPanicked));
        // A sink that panics must not strand the run: the job counts as reported either way.
        let _ = catch_unwind(AssertUnwindSafe(|| run.sink.report(index, result)));
        let last = shared.remaining.fetch_sub(1, Ordering::AcqRel) == 1;
        if last && shared.caller_sleeping.load(Ordering::SeqCst) {
            run.caller.unpark();
        }
    }
}

/// Waits until every job of the run is reported.
fn wait_for_jobs(shared: &Shared) {
    let mut spins = 0u32;
    while shared.remaining.load(Ordering::Acquire) != 0 {
        spins += 1;
        if spins < CALLER_SPIN_ITERS {
            hint::spin_loop();
            continue;
        }
        shared.caller_sleeping.store(true, Ordering::SeqCst);
        // Published as asleep: look once more, so the last job cannot be missed.
        if shared.remaining.load(Ordering::SeqCst) != 0 {
            thread::park();
        }
        shared.caller_sleeping.store(false, Ordering::SeqCst);
        spins = 0;
    }
}

/// A worker's life: wait for a run to start, read its jobs, wait for the next.
fn worker_loop(shared: &Shared, worker: usize) {
    let mut seen = 0u64;
    let mut spins = 0u32;
    loop {
        let state = shared.state.load(Ordering::SeqCst);
        if state & STATE_SHUTDOWN != 0 {
            return;
        }
        let counter = Shared::run_counter(state);
        if counter != seen {
            seen = counter;
            spins = 0;
            shared.enter();
            let run = shared.run.load(Ordering::Acquire);
            // SAFETY: a published run stays whole until every worker that entered has left
            // it.
            if let Some(run) = unsafe { run.as_ref() } {
                work(shared, run);
            }
            shared.leave();
            continue;
        }
        spins += 1;
        if spins < WORKER_SPIN_ITERS {
            hint::spin_loop();
            continue;
        }
        shared.sleeping[worker].store(true, Ordering::SeqCst);
        // Published as asleep: look once more, so a run that just started is not slept through.
        let state = shared.state.load(Ordering::SeqCst);
        if Shared::run_counter(state) != seen || state & STATE_SHUTDOWN != 0 {
            shared.sleeping[worker].store(false, Ordering::SeqCst);
            spins = 0;
            continue;
        }
        thread::park();
        shared.sleeping[worker].store(false, Ordering::SeqCst);
        spins = 0;
    }
}

#[cfg(test)]
mod tests {
    use std::panic;

    use super::*;
    use crate::aligned::page_size;
    use crate::region::{BankRegion, MemoryLock, RegionLayout};
    use fwe_core::expert_bank::{BankGeometry, BankGroupLayout, Routing};

    type TestResult = Result<(), Error>;

    fn threads(n: usize) -> Result<NonZeroUsize, Error> {
        NonZeroUsize::new(n).ok_or(Error::SizeOverflow)
    }

    #[test]
    fn every_job_is_read_and_reported_exactly_once_with_failures_and_panics() -> TestResult {
        /// Fails the reads whose job is a multiple of five off the run, panics on those a
        /// multiple of eleven, and fills every other destination with its expert's number.
        struct Spotty {
            run: usize,
        }

        impl RecordSource for Spotty {
            fn read_record(&self, layer: u32, expert: u32, dst: &mut [u8]) -> Result<(), Error> {
                let job = usize::try_from(expert)?;
                if layer != 0 {
                    return Err(Error::WorkerPanicked);
                }
                if (self.run + job).is_multiple_of(5) {
                    dst[..4].fill(0xEE);
                    return Err(Error::Io(io::Error::other("an injected read failure")));
                }
                if (self.run + job).is_multiple_of(11) {
                    panic::resume_unwind(Box::new("an injected worker panic"));
                }
                dst.fill(u8::try_from(expert)?);
                Ok(())
            }
        }

        struct Counting {
            reports: Box<[AtomicUsize]>,
            failures: Box<[AtomicUsize]>,
        }

        impl FillSink for Counting {
            fn report(&self, job: usize, result: Result<(), Error>) {
                self.reports[job].fetch_add(1, Ordering::SeqCst);
                if result.is_err() {
                    self.failures[job].fetch_add(1, Ordering::SeqCst);
                }
            }
        }

        const RUNS: usize = 200;
        const MAX_JOBS: usize = 48;
        const BYTES: usize = 16;
        let mut pool = ReadPool::new(threads(4)?)?;
        let mut arena = vec![0xFFu8; MAX_JOBS * BYTES];
        let sink = Counting {
            reports: (0..MAX_JOBS).map(|_| AtomicUsize::new(0)).collect(),
            failures: (0..MAX_JOBS).map(|_| AtomicUsize::new(0)).collect(),
        };
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut failures = 0usize;
        let mut panics = 0usize;
        for run in 0..RUNS {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let n = 1 + usize::try_from((state >> 33) % MAX_JOBS as u64)?;
            arena.fill(0xFF);
            let jobs: Vec<ReadJob> = arena
                .as_chunks_mut::<BYTES>()
                .0
                .iter_mut()
                .take(n)
                .enumerate()
                .map(|(job, chunk)| {
                    // SAFETY: the chunks are disjoint parts of `arena`, which outlives the run.
                    unsafe { ReadJob::new(0, job as u32, NonNull::from(chunk).cast(), BYTES) }
                })
                .collect();
            for counter in &sink.reports {
                counter.store(0, Ordering::SeqCst);
            }
            for counter in &sink.failures {
                counter.store(0, Ordering::SeqCst);
            }
            pool.run(&Spotty { run }, &jobs, &sink);
            for job in 0..n {
                assert_eq!(
                    sink.reports[job].load(Ordering::SeqCst),
                    1,
                    "run {run}, job {job}"
                );
                let refused = (run + job).is_multiple_of(5);
                let panicked = !refused && (run + job).is_multiple_of(11);
                assert_eq!(
                    sink.failures[job].load(Ordering::SeqCst),
                    usize::from(refused || panicked),
                    "run {run}, job {job}"
                );
                let chunk = &arena[job * BYTES..(job + 1) * BYTES];
                if refused || panicked {
                    let untouched: Vec<u8> = chunk[usize::from(refused) * 4..].to_vec();
                    assert!(
                        untouched.iter().all(|&byte| byte == 0xFF),
                        "run {run}, job {job}"
                    );
                    failures += usize::from(refused);
                    panics += usize::from(panicked);
                } else {
                    assert!(chunk.iter().all(|&byte| usize::from(byte) == job));
                }
            }
            assert!(
                sink.reports[n..]
                    .iter()
                    .all(|counter| counter.load(Ordering::SeqCst) == 0)
            );
        }
        assert!(
            failures > 100 && panics > 100,
            "{failures} failures, {panics} panics"
        );
        Ok(())
    }

    #[test]
    fn a_slot_is_unfilled_while_its_read_is_in_flight() -> TestResult {
        /// Spin iterations a read waits for the other one before it gives up.
        const SPIN_LIMIT: u32 = 50_000_000;

        /// Two reads at once. Each waits until the other is in flight, looks at the other's
        /// slot, and only then lets the other finish: a read that is still on its way must
        /// not count as landed.
        struct InFlight<'a> {
            region: &'a BankRegion,
            entered: [AtomicBool; 2],
            checked: [AtomicBool; 2],
            overlapped: AtomicBool,
            filled_too_early: AtomicUsize,
        }

        impl InFlight<'_> {
            fn wait_for(&self, flag: &AtomicBool) {
                let mut spins = 0u32;
                while !flag.load(Ordering::SeqCst) && spins < SPIN_LIMIT {
                    spins += 1;
                    hint::spin_loop();
                }
                if spins == SPIN_LIMIT {
                    self.overlapped.store(false, Ordering::SeqCst);
                }
            }
        }

        impl RecordSource for InFlight<'_> {
            fn read_record(&self, _layer: u32, expert: u32, dst: &mut [u8]) -> Result<(), Error> {
                let me = usize::try_from(expert)?;
                let other = 1 - me;
                self.entered[me].store(true, Ordering::SeqCst);
                self.wait_for(&self.entered[other]);
                if self.region.is_filled(0, u32::try_from(other)?)? {
                    self.filled_too_early.fetch_add(1, Ordering::SeqCst);
                }
                self.checked[me].store(true, Ordering::SeqCst);
                self.wait_for(&self.checked[other]);
                dst.fill(u8::try_from(expert)? + 1);
                Ok(())
            }
        }

        struct Landings<'a> {
            region: &'a BankRegion,
            filled: [usize; 2],
            reports: [AtomicUsize; 2],
        }

        impl FillSink for Landings<'_> {
            fn report(&self, job: usize, result: Result<(), Error>) {
                self.reports[job].fetch_add(1, Ordering::SeqCst);
                if result.is_ok() {
                    self.region.land(self.filled[job]);
                }
            }
        }

        let page = page_size()?;
        let stride = u64::try_from(page.bytes())?.max(8192);
        let geometry = BankGeometry::plan(
            stride * 3,
            stride,
            Routing::new(1, 2, 2)?,
            vec![BankGroupLayout::new(vec![0], 8160, 8192)?],
        )?;
        let layout = RegionLayout::plan(&geometry, page)?;
        let region = BankRegion::allocate(&layout, MemoryLock::Unlocked)?;
        let first = region.write_target(0, 0)?;
        let second = region.write_target(0, 1)?;
        // SAFETY: the two targets are slots of `region`, held alone here, and the pool returns
        // only once both reads ended.
        let jobs = [
            unsafe { ReadJob::new(0, 0, first.ptr, first.len) },
            unsafe { ReadJob::new(0, 1, second.ptr, second.len) },
        ];
        let source = InFlight {
            region: &region,
            entered: [AtomicBool::new(false), AtomicBool::new(false)],
            checked: [AtomicBool::new(false), AtomicBool::new(false)],
            overlapped: AtomicBool::new(true),
            filled_too_early: AtomicUsize::new(0),
        };
        let sink = Landings {
            region: &region,
            filled: [first.filled, second.filled],
            reports: [AtomicUsize::new(0), AtomicUsize::new(0)],
        };
        let mut pool = ReadPool::new(threads(2)?)?;
        for _ in 0..20 {
            for flag in source.entered.iter().chain(&source.checked) {
                flag.store(false, Ordering::SeqCst);
            }
            region.unfill(0, 0)?;
            region.unfill(0, 1)?;
            // The worker has to be parked when the run starts, so that the run has to wake
            // it for the two reads to overlap.
            let mut spins = 0u32;
            while !pool.shared.sleeping[0].load(Ordering::SeqCst) && spins < SPIN_LIMIT {
                spins += 1;
                hint::spin_loop();
            }
            assert!(
                spins < SPIN_LIMIT,
                "the worker never parked between two runs"
            );
            pool.run(&source, &jobs, &sink);
        }
        assert!(
            source.overlapped.load(Ordering::SeqCst),
            "the two reads never overlapped"
        );
        assert_eq!(source.filled_too_early.load(Ordering::SeqCst), 0);
        assert_eq!(
            [
                sink.reports[0].load(Ordering::SeqCst),
                sink.reports[1].load(Ordering::SeqCst)
            ],
            [20, 20]
        );
        // Each job wrote its own slot.
        assert_eq!(region.record(0, 0)?, Some(&[1u8; 8192][..]));
        assert_eq!(region.record(0, 1)?, Some(&[2u8; 8192][..]));
        Ok(())
    }

    #[test]
    fn a_run_without_jobs_returns_at_once() -> TestResult {
        struct Nothing;
        impl RecordSource for Nothing {
            fn read_record(&self, _layer: u32, _expert: u32, _dst: &mut [u8]) -> Result<(), Error> {
                Err(Error::WorkerPanicked)
            }
        }
        impl FillSink for Nothing {
            fn report(&self, _job: usize, _result: Result<(), Error>) {}
        }
        let mut pool = ReadPool::new(threads(2)?)?;
        pool.run(&Nothing, &[], &Nothing);
        assert_eq!(pool.shared.remaining.load(Ordering::SeqCst), 0);
        Ok(())
    }
}
