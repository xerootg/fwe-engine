//! Read workers: a fixed pool of threads that perform the reads of a fill plan.
//!
//! `ReadPool::run` hands the jobs of one plan to the pool: the calling thread reads alongside
//! the workers, each job exactly once, and every outcome reaches the `FillSink` exactly once,
//! on the thread that read it, before `run` returns. A run allocates nothing and takes no lock
//! on its way. A worker spins before it parks, and a worker whose read or sink panics still
//! reports its job, so a run is never stranded.

use std::cell::UnsafeCell;
use std::fmt;
use std::hint;
use std::io;
use std::mem;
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
/// `len` bytes at `dst`. A job is shared read-only: a run's jobs are read by the caller and by
/// the workers at once.
#[derive(Debug, Clone, Copy)]
pub struct ReadJob {
    layer: u32,
    expert: u32,
    dst: NonNull<u8>,
    len: usize,
}

// SAFETY: a job is a description of where to write a record: a layer, an expert, a pointer and
// a length. Sharing or moving the description touches no memory. The only thing that could go
// wrong through it is a write to `dst`, and that carries `new`'s contract: one thread writes a
// job's destination, the one that claimed the job, and no two jobs of a run overlap. So the
// description may be read by any number of threads at once.
unsafe impl Sync for ReadJob {}

// SAFETY: as above. A job moved to another thread is a copy of the description; writing through
// it is governed by `new`'s contract, not by the thread the description sits on.
unsafe impl Send for ReadJob {}

impl ReadJob {
    /// # Safety
    ///
    /// The pool reads the job's record straight into `dst`, on one of its threads, during every
    /// `ReadPool::run` that receives the job. Until each such `run` has returned, the caller
    /// has to make all of this hold:
    ///
    /// - `len` bytes at `dst` are valid for writes (and so `dst` is not dangling for `len > 0`);
    /// - the memory stays where it is: it is not freed, moved or reallocated;
    /// - nothing else reads or writes those bytes, and no reference to them is live: the pool
    ///   writes through the pointer behind the borrow checker's back;
    /// - no other job of the same run names bytes that overlap these.
    ///
    /// `ReadPool::run` keeps its side: it returns only after every read it started has ended,
    /// so the caller may use the bytes freely afterwards.
    pub(crate) unsafe fn new(layer: u32, expert: u32, dst: NonNull<u8>, len: usize) -> Self {
        Self {
            layer,
            expert,
            dst,
            len,
        }
    }
}

/// What a [`ReadPool`] reports for the jobs of a run.
pub(crate) trait FillSink: Sync {
    /// The outcome of job `job`, by its index among the run's jobs: called exactly once for
    /// every job, on the thread that read it, before `ReadPool::run` returns.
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

// A run is shared read-only between the caller and its workers, and the compiler checks that:
// every field of `Run` is `Send` and `Sync` once `ReadJob` is (the references to the source
// and the sink are by their traits), so no impl here claims it.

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
    ///
    /// Sequentially consistent, like the worker's load of the run pointer and the caller's
    /// load of this count: the three together are what makes the caller's wait after it
    /// withdraws a run complete (see `ReadPool::run`).
    fn enter(&self) {
        let mut state = self.state.load(Ordering::Relaxed);
        loop {
            match self.state.compare_exchange_weak(
                state,
                state + 1,
                Ordering::SeqCst,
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
        self.state.load(Ordering::SeqCst) & STATE_ACTIVE_MASK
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
    /// The run in progress, while `run` is on the stack: `None` before it starts, after
    /// it ends, and between runs.
    run: Box<UnsafeCell<Option<Run<'static>>>>,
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
    /// calls `ReadPool::run` reads alongside them.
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
            run: Box::new(UnsafeCell::new(None)),
            handles,
            threads,
        })
    }

    /// Performs every job of one fill plan from `source`, and nothing else until each one is
    /// reported to `sink`. Taking the pool by a mutable reference, a run is the only one at a
    /// time.
    ///
    /// When this returns no worker touches a job's destination any more.
    pub(crate) fn run(&mut self, source: &dyn RecordSource, jobs: &[ReadJob], sink: &dyn FillSink) {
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
        // SAFETY: `Run<'a>` and `Run<'static>` have one layout. The `'static` is bounded by
        // this call: the references are followed only between the publication below and the
        // withdrawal at the end, and this call's arguments outlive it.
        let run = unsafe { mem::transmute::<Run<'_>, Run<'static>>(this) };
        // The slot holds the run from here until the `take` at the end of this call. The
        // pointer handed to the workers is taken from the run itself, so nothing is assumed
        // about how `Option` is laid out. The run stays in the slot, whole and unchanged, until
        // that `take`, which comes after every worker left it.
        let cell = self.run.get_mut();
        *cell = Some(run);
        let Some(slot) = cell.as_mut().map(NonNull::from) else {
            return;
        };
        shared.next_job.store(0, Ordering::Relaxed);
        shared.remaining.store(jobs.len(), Ordering::Relaxed);
        shared.caller_sleeping.store(false, Ordering::SeqCst);
        // Released here: a worker's load of this pointer is what makes the run and the two
        // counters above visible to it. It is the only synchronisation a worker that notices
        // the run's counter late ever gets.
        shared.run.store(slot.as_ptr(), Ordering::Release);
        shared.start_run();
        // One job is the caller's own; only the others need a worker. The run counter moved
        // above; a worker about to park published its `sleeping` flag before it read the
        // counter once more, and both sides of that are sequentially consistent, so a worker
        // that just parked is seen here and woken.
        let woken = (jobs.len() - 1).min(self.threads.len());
        for (sleeping, thread) in shared.sleeping.iter().zip(&self.threads).take(woken) {
            if sleeping.load(Ordering::SeqCst) {
                thread.unpark();
            }
        }
        // SAFETY: the run in the slot is this call's, whole and unchanged.
        work(shared, unsafe { slot.as_ref() });
        wait_for_jobs(shared);
        // Withdraw the run, then wait for every worker that saw it. Five operations are
        // sequentially consistent: this store, a worker's load of the run pointer, the count
        // a worker adds itself to, the count read here, and (with the run counter) the state
        // each worker starts from. That is what makes the wait complete. A worker that reads
        // the run pointer before this store may still follow it, to read a job or a field of
        // the run; it added itself to the count before that read, so the count read after
        // this store sees it, and the caller waits. A worker that reads the pointer after
        // this store finds no run and touches nothing of this one. No worker is inside the
        // run when the next one starts: this call returns only after the count read zero,
        // and the next run starts only after that. The count is read after the store and not
        // before because a worker can enter between an earlier read of the count and the
        // store, and read the pointer before the store: it follows this run, and that read
        // did not see it.
        shared.run.store(ptr::null_mut(), Ordering::SeqCst);
        while shared.workers_inside() != 0 {
            hint::spin_loop();
        }
        // Every worker that ever saw the run has left it: its last access is ordered before
        // its `leave`, which the count's load observes. So the run is nobody's now.
        drop(self.run.get_mut().take());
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
        // No run is in progress through a mutable borrow of the pool; a run a panic could
        // have left in the slot is dropped here.
        *self.run.get_mut() = None;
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
        // The handshake with a caller about to park, sequentially consistent on both sides:
        // this decrement of the count, the read of the caller's flag below, the caller's store
        // of that flag and its second read of the count (`wait_for_jobs`). So the worker that
        // reports the last job either sees the flag set and unparks the caller, or the
        // caller's second read sees the count at zero. One of the two always happens, and the
        // caller never parks with no run left to wake it.
        let last = shared.remaining.fetch_sub(1, Ordering::SeqCst) == 1;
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
        // Published as asleep, then the count read once more: both sequentially consistent
        // with the last job's decrement of the count and its read of this flag (the handshake
        // in `work`), so the last job cannot be missed.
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
            let run = shared.run.load(Ordering::SeqCst);
            // SAFETY: the pointer is the caller's, published with a release store and
            // withdrawn only after every worker that entered has left (the count read after
            // the withdrawal, `ReadPool::run`). This load acquires that store, and it is the
            // only synchronisation this worker has if it noticed the run's counter late: its
            // view of the slot, of `next_job` and of `remaining` comes through this load and
            // through nothing else. So the run it names and the counters of that run are whole
            // and current while this worker is inside. A pointer read after the withdrawal
            // names no run or the next one, and a load that sees the next run's publication
            // acquires that one.
            //
            // The two wake-up handshakes are sequentially consistent on both sides too, so no
            // wake-up is missed: the last decrement of the job count and the worker's read of
            // `caller_sleeping` against the caller's store of it and second read of the count;
            // and the run counter against each worker's `sleeping` flag.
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
        // Published as asleep, then the state read once more: both sequentially consistent with
        // the caller's move of the run counter and its read of this flag (the handshake in
        // `ReadPool::run`), so a run that just started is not slept through.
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
    use crate::bank::{Failure, ReadPlan, read_fills};
    use crate::region::{BankRegion, MemoryLock, RegionLayout};
    use fwe_core::expert_bank::{
        BankGeometry, BankGroupLayout, EvictionPolicy, ExpertBank, Routing, RoutingKind, Selection,
    };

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
    fn a_record_is_not_resident_while_its_read_is_in_flight() -> TestResult {
        /// Spin iterations a read waits for the other one before it gives up.
        const SPIN_LIMIT: u32 = 50_000_000;
        const ROUNDS: u32 = 20;

        /// Two reads at once, of the two experts a round selects. Each waits until the other
        /// is in flight, asks the bank whether the other's expert is resident, and only then
        /// lets the other finish: a record still on its way must not be resident.
        struct InFlight<'a> {
            bank: &'a ExpertBank,
            entered: [AtomicBool; 2],
            checked: [AtomicBool; 2],
            overlapped: AtomicBool,
            resident_too_early: AtomicUsize,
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
                // A round selects the pair (2 * round, 2 * round + 1): the other read is the
                // expert next to this one.
                let me = (expert % 2) as usize;
                let other = expert ^ 1;
                self.entered[me].store(true, Ordering::SeqCst);
                self.wait_for(&self.entered[1 - me]);
                if self.bank.resident_slot(0, other)?.is_some() {
                    self.resident_too_early.fetch_add(1, Ordering::SeqCst);
                }
                self.checked[me].store(true, Ordering::SeqCst);
                self.wait_for(&self.checked[1 - me]);
                dst.fill(u8::try_from(expert % 251)? + 1);
                Ok(())
            }
        }

        let page = page_size()?;
        let stride = u64::try_from(page.bytes())?.max(8192);
        // Six slots for the two experts a token selects: every round from the fourth evicts.
        let geometry = BankGeometry::plan(
            stride * 7,
            stride,
            Routing::new(1, 2 * ROUNDS, 2)?,
            vec![BankGroupLayout::new(vec![0], 8160, 8192)?],
        )?;
        let layout = RegionLayout::plan(&geometry, page)?;
        let mut region = BankRegion::allocate(&layout, MemoryLock::Unlocked)?;
        let mut bank = ExpertBank::new(&geometry, EvictionPolicy::Lru { second_chance: 0 });
        let mut pool = ReadPool::new(threads(2)?)?;
        let mut jobs = Vec::new();
        for round in 0..ROUNDS {
            let ids = [2 * round, 2 * round + 1];
            let planned = bank.select(0, RoutingKind::Decode, &ids)?;
            let fills = match &planned {
                Selection::Planned(plan) => plan.fills,
                _ => &[],
            };
            assert_eq!(fills.len(), 2, "round {round}");
            let fills = fills.to_vec();
            for fill in &fills {
                assert_eq!(bank.resident_slot(0, fill.expert)?, None);
            }
            // The worker has to be parked when the reads start, so that they can only overlap
            // if the run wakes it.
            let mut spins = 0u32;
            while !pool.shared.sleeping[0].load(Ordering::SeqCst) && spins < SPIN_LIMIT {
                spins += 1;
                hint::spin_loop();
            }
            assert!(
                spins < SPIN_LIMIT,
                "the worker never parked between two runs"
            );
            let source = InFlight {
                bank: &bank,
                entered: [AtomicBool::new(false), AtomicBool::new(false)],
                checked: [AtomicBool::new(false), AtomicBool::new(false)],
                overlapped: AtomicBool::new(true),
                resident_too_early: AtomicUsize::new(0),
            };
            let failure = Failure::default();
            read_fills(
                ReadPlan {
                    bank: &bank,
                    group: 0,
                    layer: 0,
                    fills: &fills,
                },
                &mut region,
                &mut pool,
                &source,
                &mut jobs,
                &failure,
            )?;
            assert!(failure.take().is_none(), "round {round}: a read failed");
            assert!(
                source.overlapped.load(Ordering::SeqCst),
                "round {round}: the two reads never overlapped"
            );
            assert_eq!(
                source.resident_too_early.load(Ordering::SeqCst),
                0,
                "round {round}: a record was resident before its read returned"
            );
            for &expert in &ids {
                assert!(
                    bank.resident_slot(0, expert)?.is_some(),
                    "round {round}: a landed record is resident"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn a_run_is_shared_and_the_pool_moved_between_threads_as_the_compiler_sees_it() {
        fn is_shared<T: Send + Sync>() {}
        is_shared::<ReadJob>();
        is_shared::<Run<'static>>();
        // The pool is driven by one thread at a time (`run` takes it by a mutable reference),
        // so it is movable and not shareable; the run it hands out is both.
        fn is_movable<T: Send>() {}
        is_movable::<ReadPool>();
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
