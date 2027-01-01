//! The memory valve: a sampler that keeps the host's `MemAvailable` above a reserve by
//! releasing the expert bank's least recently used resident slots, and re-arms them after
//! the host has been calm for a while.
//!
//! The valve decides nothing about which slots go: [`ValveTarget`] asks the store bank,
//! whose decisions are the core bank's. Under the reserve it releases the deficit plus a
//! hysteresis band in one batch ([`MemoryValve::make_room`] releases before a caller takes
//! new bytes); above the reserve plus two bands, released slots are re-armed a chunk at a
//! time once the host has stayed there for [`ValveConfig::regrow_calm`]. A release whose
//! pages did not go back to the kernel latches the valve broken: it stops releasing, and
//! nothing is counted as releasable any more. Lossless either way: a record is only ever
//! dropped whole, never changed.
//!
//! The sampler thread is optional ([`MemoryValve::spawn_sampler`]): it samples every
//! [`ValveConfig::interval`], wakes early on a PSI memory trigger
//! (`/proc/pressure/memory`, `"some 150000 2000000"`: tasks stalled on reclaim for 150 ms
//! within 2 s, the kernel's only warning before the OOM killer) when the file is writable,
//! and falls back to the timer when it is not. Dropping the valve wakes the sampler, so
//! shutdown does not wait out an interval.

use std::io::{self, Read as _, Write as _};
use std::os::fd::{AsRawFd as _, FromRawFd};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use crate::bank::{ValveRearmReport, ValveReleaseReport};
use crate::elastic_vm::host_mem_available_bytes;
use crate::error::Error;

/// The host's `MemAvailable` in bytes, straight from `/proc/meminfo`. `None` when it cannot
/// be read: the valve then does nothing, the way it does when it is broken.
#[must_use]
pub fn read_host_mem_available() -> Option<u64> {
    host_mem_available_bytes()
}

/// The valve's settings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValveConfig {
    /// Host `MemAvailable` to keep, in bytes.
    pub reserve_bytes: u64,
    /// Never release more than this share of a group's slots (`0..=100`).
    pub floor_pct: u8,
    /// How often the sampler samples.
    pub interval: Duration,
    /// How long the host has to stay above the reserve plus two bands before released
    /// slots are re-armed.
    pub regrow_calm: Duration,
    /// Slots re-armed per sample at most.
    pub regrow_chunk: usize,
}

impl Default for ValveConfig {
    fn default() -> Self {
        Self {
            reserve_bytes: 0,
            floor_pct: 50,
            interval: Duration::from_millis(500),
            regrow_calm: Duration::from_secs(10),
            regrow_chunk: 256,
        }
    }
}

/// What the valve did through its target since it was made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ValveCounters {
    /// Batches released.
    pub releases: u64,
    /// Batches re-armed.
    pub rearms: u64,
    /// Slots released in all.
    pub released_slots: u64,
    /// Slot bytes released in all.
    pub released_bytes: u64,
    /// Early sampler wake-ups delivered by the PSI memory trigger.
    pub psi_triggers: u64,
}

/// The bank side of the valve: the store bank answers these under its own lock, which the
/// valve takes only from outside a fill.
pub trait ValveTarget: Send + Sync {
    /// Host bytes the target could still free, down to `floor_pct` of every group's slots.
    fn releasable_bytes(&self, floor_pct: u8) -> u64;
    /// Slots the target has released and not re-armed yet.
    fn parked_slots(&self) -> u64;
    /// Releases until `want_bytes` are freed, one batch.
    fn release(&self, want_bytes: u64, floor_pct: u8) -> ValveReleaseReport;
    /// Re-arms at most `max_slots` slots and `budget_bytes` worth.
    fn rearm(&self, budget_bytes: u64, max_slots: usize) -> ValveRearmReport;
    /// Keeps every released slot behind the resident records in its recency list.
    fn pin_parked_to_tail(&self);
}

/// A weak handle on the bank the valve serves, so the bank can hold the valve without the
/// two holding each other forever.
pub type ValveTargetRef = Weak<dyn ValveTarget>;

/// The hysteresis state and counters of a valve: everything [`MemoryValve`] mutates, kept
/// separate so a caller can drive it deterministically through [`MemoryValve::sample_once`].
struct ValveState {
    probe: Arc<dyn Fn() -> Option<u64> + Send + Sync>,
    target: ValveTargetRef,
    last_host_bytes: Option<u64>,
    lowest_host_bytes: Option<u64>,
    /// When the host last entered the calm band above the reserve plus two bands, and has
    /// stayed there since.
    calm_since: Option<Instant>,
    broken: bool,
    counters: ValveCounters,
}

impl ValveState {
    /// The hysteresis band: a quarter of the reserve.
    fn band(config: &ValveConfig) -> u64 {
        config.reserve_bytes / 4
    }

    /// What [`ValveState::make_room`] keeps free besides the request it is called for.
    fn valve_reserve_bytes(config: &ValveConfig) -> u64 {
        config.reserve_bytes + Self::band(config)
    }

    /// Releases `bytes` worth of slots, unless the valve is broken or the target is gone.
    fn release(&mut self, config: &ValveConfig, want_bytes: u64) {
        if self.broken || want_bytes == 0 {
            return;
        }
        let Some(target) = self.target.upgrade() else {
            return;
        };
        let report = target.release(want_bytes, config.floor_pct);
        if report.slots_released > 0 {
            self.counters.releases += 1;
            self.counters.released_slots = self
                .counters
                .released_slots
                .saturating_add(u64::try_from(report.slots_released).unwrap_or(u64::MAX));
            self.counters.released_bytes = self
                .counters
                .released_bytes
                .saturating_add(report.freed_bytes);
            // The pages did not go back: releasing more would only empty the cache. Stop,
            // keep serving.
            if report.dropped_bytes < report.freed_bytes / 2 {
                self.broken = true;
            }
        }
    }

    /// Releases now so that `bytes` can be taken without going under the reserve.
    fn make_room(&mut self, config: &ValveConfig, bytes: u64) {
        if self.broken {
            return;
        }
        let Some(host) = (self.probe)() else {
            return;
        };
        let want = Self::valve_reserve_bytes(config).saturating_add(bytes);
        if host < want {
            self.release(config, want - host);
        }
    }

    /// One sampler step: the reserve hysteresis (releasing inside the first band as well when
    /// woken by a `psi` memory-stall trigger), then the re-arm of a calm host, then the
    /// pinning of every released slot behind the resident records.
    fn sample(&mut self, config: &ValveConfig, now: Instant, psi: bool) {
        if psi {
            self.counters.psi_triggers += 1;
        }
        let Some(host) = (self.probe)() else {
            return;
        };
        self.last_host_bytes = Some(host);
        self.lowest_host_bytes = Some(
            self.lowest_host_bytes
                .map_or(host, |lowest| lowest.min(host)),
        );
        let band = Self::band(config);
        let release_below = if psi {
            config.reserve_bytes.saturating_add(band)
        } else {
            config.reserve_bytes
        };
        let rearm_at = config.reserve_bytes.saturating_add(2 * band);
        let parked = self
            .target
            .upgrade()
            .map_or(0, |target| target.parked_slots());
        if host < release_below {
            self.calm_since = None;
            self.release(
                config,
                config
                    .reserve_bytes
                    .saturating_add(band)
                    .saturating_sub(host),
            );
        } else if host >= rearm_at {
            if parked > 0 {
                let calm = *self.calm_since.get_or_insert(now);
                if now.duration_since(calm) >= config.regrow_calm {
                    self.rearm(config, host - rearm_at);
                }
            } else {
                self.calm_since = None;
            }
        } else {
            self.calm_since = None;
        }
        if let Some(target) = self.target.upgrade() {
            target.pin_parked_to_tail();
        }
    }

    /// Re-arms released slots, at most a chunk and at most `room` bytes worth, so a regrowth
    /// never takes the host back under the reserve.
    fn rearm(&mut self, config: &ValveConfig, room: u64) {
        let Some(target) = self.target.upgrade() else {
            return;
        };
        let report = target.rearm(room, config.regrow_chunk);
        if report.slots_rearmed > 0 {
            self.counters.rearms += 1;
        }
    }
}

/// The sampler's wake-up pipe: one byte written and the write end closed when the valve is
/// dropped, so the sampler wakes at once instead of waiting out an interval. The read end is
/// handed to the sampler in [`MemoryValve::spawn_sampler`].
struct Wakeup {
    read: Mutex<Option<io::PipeReader>>,
    write: Mutex<Option<io::PipeWriter>>,
}

impl Wakeup {
    fn new() -> Result<Self, Error> {
        let (read, write) = io::pipe().map_err(Error::Io)?;
        Ok(Self {
            read: Mutex::new(Some(read)),
            write: Mutex::new(Some(write)),
        })
    }

    fn take_reader(&self) -> Option<io::PipeReader> {
        self.read
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }

    fn notify(&self) {
        if let Some(mut write) = self
            .write
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            let _ = write.write_all(&[0]);
        }
    }
}

/// The memory valve over an injectable host-memory probe and a [`ValveTarget`]: the shared
/// handle the serving layer asks before a growth, and the sampler thread's owner.
pub struct MemoryValve {
    config: ValveConfig,
    state: Mutex<ValveState>,
    wake: Wakeup,
    sampler: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Drop for MemoryValve {
    fn drop(&mut self) {
        self.wake.notify();
        if let Some(handle) = self
            .sampler
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            && handle.thread().id() != std::thread::current().id()
        {
            let _ = handle.join();
        }
    }
}

impl std::fmt::Debug for MemoryValve {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryValve")
            .field("config", &self.config)
            .field("counters", &self.counters())
            .field("broken", &self.is_broken())
            .finish_non_exhaustive()
    }
}

impl MemoryValve {
    /// A valve over `probe` and `target` with `config`. `floor_pct` has to be at most 100.
    pub fn new(
        config: ValveConfig,
        probe: Arc<dyn Fn() -> Option<u64> + Send + Sync>,
        target: ValveTargetRef,
    ) -> Result<Self, Error> {
        if config.floor_pct > 100 {
            return Err(Error::ValveFloorOutOfRange {
                floor_pct: config.floor_pct,
            });
        }
        Ok(Self {
            config,
            state: Mutex::new(ValveState {
                probe,
                target,
                last_host_bytes: None,
                lowest_host_bytes: None,
                calm_since: None,
                broken: false,
                counters: ValveCounters::default(),
            }),
            wake: Wakeup::new()?,
            sampler: Mutex::new(None),
        })
    }

    /// What [`MemoryValve::make_room`] keeps free besides the request it is called for: the
    /// reserve plus one band.
    #[must_use]
    pub fn valve_reserve_bytes(&self) -> u64 {
        ValveState::valve_reserve_bytes(&self.config)
    }

    /// Host bytes the bank could still free, down to the floor. Zero once the valve is
    /// broken or its bank is gone: releasing more would only empty the cache.
    #[must_use]
    pub fn releasable_bytes(&self) -> u64 {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.broken {
            return 0;
        }
        state
            .target
            .upgrade()
            .map_or(0, |target| target.releasable_bytes(self.config.floor_pct))
    }

    /// Slots the bank has released and not re-armed yet. Zero when its bank is gone.
    #[must_use]
    pub fn parked_slots(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .target
            .upgrade()
            .map_or(0, |target| target.parked_slots())
    }

    /// Releases now so that `bytes` can be taken without going under the reserve. A no-op
    /// when the valve is broken or the host's memory cannot be read.
    pub fn make_room(&self, bytes: u64) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.make_room(&self.config, bytes);
    }

    /// One timer sampler step at `now`: the reserve hysteresis, the re-arm of a calm host,
    /// and the pinning of the released slots. Public so a test drives the hysteresis without
    /// a thread and without a real clock.
    pub fn sample_once(&self, now: Instant) {
        self.sample_with_psi(now, false);
    }

    /// One sampler step at `now`, carrying whether a PSI memory-stall trigger woke the
    /// sampler (`psi == true` releases whenever `host < reserve + band`, matching the
    /// reference cache's early-warning release band).
    pub fn sample_with_psi(&self, now: Instant, psi: bool) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.sample(&self.config, now, psi);
    }

    /// Whether a release failed to give its pages back and the valve stopped releasing.
    #[must_use]
    pub fn is_broken(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .broken
    }

    /// What the valve did through its bank since it was made.
    #[must_use]
    pub fn counters(&self) -> ValveCounters {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .counters
    }

    /// The host-memory probe's last reading and the lowest one seen.
    #[must_use]
    pub fn host_samples(&self) -> (Option<u64>, Option<u64>) {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        (state.last_host_bytes, state.lowest_host_bytes)
    }

    /// Spawns the sampler thread: it samples every [`ValveConfig::interval`], wakes early on
    /// a PSI memory trigger when `/proc/pressure/memory` is writable, and exits when the
    /// valve is dropped or its bank is gone. Without the trigger it falls back to the timer,
    /// the way the sampler of the fork's cache does.
    pub fn spawn_sampler(self: &Arc<Self>) -> Result<(), Error> {
        let Some(wake) = self.wake.take_reader() else {
            return Ok(());
        };
        let mut sampler = Sampler {
            psi: PsiTrigger::open(),
            wake: Some(wake),
            interval_ms: self
                .config
                .interval
                .as_millis()
                .try_into()
                .unwrap_or(u64::MAX),
            valve: Arc::downgrade(self),
        };
        let handle = std::thread::Builder::new()
            .name("expert-memory-valve".to_owned())
            .spawn(move || sampler.run())
            .map_err(Error::Io)?;
        *self.sampler.lock().unwrap_or_else(PoisonError::into_inner) = Some(handle);
        Ok(())
    }
}

/// The PSI memory trigger of the sampler: a write of the fork's threshold into
/// `/proc/pressure/memory`, polled for the kernel's early warning. Dropping it removes the
/// trigger.
struct PsiTrigger {
    fd: std::os::fd::OwnedFd,
}

impl PsiTrigger {
    /// Opens and arms the trigger, or `None` when the file cannot be opened or written:
    /// the sampler then runs on its timer alone.
    fn open() -> Option<Self> {
        // SAFETY: the raw descriptor comes straight from `open` and is owned by the value
        // returned.
        let fd = unsafe {
            libc::open(
                c"/proc/pressure/memory".as_ptr(),
                libc::O_RDWR | libc::O_NONBLOCK | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return None;
        }
        // SAFETY: `fd >= 0` was just returned by `libc::open` and has no other owner.
        let fd = unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) };
        // A trigger needs a 2 s window: unprivileged triggers need a multiple of 2 s.
        let trigger = b"some 150000 2000000";
        // SAFETY: the descriptor is open and owned, and the buffer matches the length.
        let written =
            unsafe { libc::write(fd.as_raw_fd(), trigger.as_ptr().cast(), trigger.len()) };
        if written < 0 {
            return None;
        }
        Some(Self { fd })
    }
}

/// The sampler: it polls the PSI trigger and the valve's wake-up pipe for one interval,
/// then samples the valve.
struct Sampler {
    psi: Option<PsiTrigger>,
    wake: Option<io::PipeReader>,
    interval_ms: u64,
    valve: Weak<MemoryValve>,
}

impl Sampler {
    fn run(&mut self) {
        while let Some(psi) = self.poll() {
            let Some(valve) = self.valve.upgrade() else {
                return;
            };
            valve.sample_with_psi(Instant::now(), psi);
        }
    }

    /// Waits for the interval, the PSI trigger, or the valve's wake-up. Returns `None` when
    /// the valve was dropped or `poll` failed permanently, `Some(true)` on a PSI `POLLPRI`
    /// wake-up, and `Some(false)` on a timer tick (or after retiring a faulted PSI fd).
    fn poll(&mut self) -> Option<bool> {
        loop {
            let mut polls: [libc::pollfd; 2] = [
                libc::pollfd {
                    fd: self.psi.as_ref().map_or(-1, |psi| psi.fd.as_raw_fd()),
                    events: libc::POLLPRI,
                    revents: 0,
                },
                libc::pollfd {
                    fd: self.wake.as_ref().map_or(-1, |wake| wake.as_raw_fd()),
                    events: libc::POLLIN,
                    revents: 0,
                },
            ];
            // A descriptor of -1 is skipped by poll, so the set always has two entries.
            // SAFETY: `polls` holds two initialised descriptors owned by this value.
            let rc = unsafe { libc::poll(polls.as_mut_ptr(), 2, clamp_interval(self.interval_ms)) };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return None;
            }
            if polls[1].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)
                != 0
            {
                // The valve was dropped: drain the byte if present and exit.
                if polls[1].revents & libc::POLLIN != 0
                    && let Some(wake) = &mut self.wake
                {
                    let mut byte = [0_u8; 1];
                    let _ = wake.read(&mut byte);
                }
                return None;
            }
            if rc > 0 && polls[0].revents & (libc::POLLERR | libc::POLLNVAL | libc::POLLHUP) != 0 {
                // The PSI trigger went away (for example its cgroup/proc entry closed): close
                // it and fall back to the timer rather than busy-spinning on immediate POLLERR.
                self.psi = None;
                return Some(false);
            }
            return Some(rc > 0 && (polls[0].revents & libc::POLLPRI != 0));
        }
    }
}

/// Keeps the poll timeout inside what the kernel takes: `i32` milliseconds, at least one.
fn clamp_interval(interval_ms: u64) -> i32 {
    i32::try_from(interval_ms).unwrap_or(i32::MAX).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// What the mock target recorded, and what it answers.
    #[derive(Default)]
    struct MockTarget {
        inner: Mutex<MockInner>,
    }

    #[derive(Default)]
    struct MockInner {
        releasable: u64,
        parked: u64,
        calls: Vec<&'static str>,
        releases: Vec<(u64, u8)>,
        rearms: Vec<(u64, usize)>,
        /// Bytes the next release reports as given back to the kernel; `u64::MAX` reports
        /// everything back.
        dropped_share: u64,
    }

    impl ValveTarget for MockTarget {
        fn releasable_bytes(&self, _floor_pct: u8) -> u64 {
            self.inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .releasable
        }

        fn parked_slots(&self) -> u64 {
            self.inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .parked
        }

        fn release(&self, want_bytes: u64, floor_pct: u8) -> ValveReleaseReport {
            let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            inner.calls.push("release");
            inner.releases.push((want_bytes, floor_pct));
            let freed = want_bytes;
            let dropped = if inner.dropped_share == u64::MAX {
                freed
            } else {
                inner.dropped_share
            };
            ValveReleaseReport {
                slots_released: 1,
                freed_bytes: freed,
                dropped_bytes: dropped,
            }
        }

        fn rearm(&self, budget_bytes: u64, max_slots: usize) -> ValveRearmReport {
            let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            inner.calls.push("rearm");
            inner.rearms.push((budget_bytes, max_slots));
            let slots = usize::from(budget_bytes > 0 && max_slots > 0);
            ValveRearmReport {
                slots_rearmed: slots,
                rearmed_bytes: budget_bytes.min(1),
            }
        }

        fn pin_parked_to_tail(&self) {
            self.inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .calls
                .push("pin");
        }
    }

    fn mib(units: u64) -> u64 {
        units << 20
    }

    fn valve(
        reserve_mib: u64,
        probe: Arc<dyn Fn() -> Option<u64> + Send + Sync>,
        target: ValveTargetRef,
    ) -> Result<MemoryValve, Error> {
        MemoryValve::new(
            ValveConfig {
                reserve_bytes: mib(reserve_mib),
                ..ValveConfig::default()
            },
            probe,
            target,
        )
    }

    fn probe_of(avail: &Arc<Mutex<Option<u64>>>) -> Arc<dyn Fn() -> Option<u64> + Send + Sync> {
        let avail = Arc::clone(avail);
        Arc::new(move || *avail.lock().unwrap_or_else(PoisonError::into_inner))
    }

    fn weak(target: &Arc<MockTarget>) -> ValveTargetRef {
        Arc::downgrade(target) as ValveTargetRef
    }

    #[test]
    fn make_room_releases_the_deficit_plus_the_band() -> TestResult {
        let target = Arc::new(MockTarget::default());
        let avail = Arc::new(Mutex::new(Some(mib(100))));
        let valve = valve(64, probe_of(&avail), weak(&target))?;
        // Reserve 64 MiB, band 16 MiB. Host 100: want = 64 + 16 + 8 = 88, nothing to do.
        valve.make_room(mib(8));
        assert!(
            target
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .calls
                .is_empty()
        );
        // Host 40: want - host = 48 MiB released.
        *avail.lock().unwrap_or_else(PoisonError::into_inner) = Some(mib(40));
        valve.make_room(mib(8));
        let inner = target.inner.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(inner.releases, [(mib(48), 50)]);
        assert_eq!(valve.counters().releases, 1);
        Ok(())
    }

    #[test]
    fn a_probe_without_a_reading_is_a_no_op_and_the_broken_valve_stops() -> TestResult {
        let target = Arc::new(MockTarget::default());
        let avail = Arc::new(Mutex::new(None));
        let valve = valve(64, probe_of(&avail), weak(&target))?;
        // The bank holds nothing releasable, so every ask answers zero.
        assert_eq!(valve.releasable_bytes(), 0);
        // No reading: make_room and the sampler step are no-ops.
        valve.make_room(mib(8));
        assert_eq!(
            target
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .calls
                .iter()
                .filter(|call| **call == "release")
                .count(),
            0,
            "no reading, no release"
        );
        // A release that gives nothing back latches the valve broken.
        *avail.lock().unwrap_or_else(PoisonError::into_inner) = Some(mib(1));
        target
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .dropped_share = 0;
        valve.make_room(mib(64));
        assert!(valve.is_broken());
        assert_eq!(valve.counters().releases, 1, "the latch counts the release");
        // Broken: no more releases, and nothing is releasable.
        valve.make_room(mib(64));
        valve.sample_once(Instant::now());
        let inner = target.inner.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(inner.releases.len(), 1);
        assert_eq!(
            inner
                .calls
                .iter()
                .filter(|call| **call == "release")
                .count(),
            1
        );
        Ok(())
    }

    #[test]
    fn releasable_bytes_falls_to_zero_when_broken() -> TestResult {
        let target = Arc::new(MockTarget::default());
        target
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .releasable = mib(32);
        let avail = Arc::new(Mutex::new(Some(mib(1))));
        let valve = valve(64, probe_of(&avail), weak(&target))?;
        assert_eq!(valve.releasable_bytes(), mib(32));
        target
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .dropped_share = 0;
        valve.make_room(mib(64));
        assert_eq!(valve.releasable_bytes(), 0, "a broken valve frees nothing");
        Ok(())
    }

    #[test]
    fn the_sample_hysteresis_releases_under_the_reserve_and_rearms_above_two_bands() -> TestResult {
        let target = Arc::new(MockTarget::default());
        target
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .dropped_share = u64::MAX;
        let avail = Arc::new(Mutex::new(Some(mib(100))));
        let valve = valve(64, probe_of(&avail), weak(&target))?;
        let now = Instant::now();
        // Above the reserve plus two bands (96 MiB), nothing parked: no calm timer yet.
        valve.sample_once(now);
        {
            let inner = target.inner.lock().unwrap_or_else(PoisonError::into_inner);
            assert!(
                inner.releases.is_empty() && inner.rearms.is_empty(),
                "{:?}",
                inner.calls
            );
        }
        // Under the reserve: the deficit plus one band is released in the same step.
        *avail.lock().unwrap_or_else(PoisonError::into_inner) = Some(mib(20));
        valve.sample_once(now);
        {
            let inner = target.inner.lock().unwrap_or_else(PoisonError::into_inner);
            assert_eq!(inner.releases, [(mib(60), 50)], "64 + 16 - 20");
            assert_eq!(
                inner.calls.last(),
                Some(&"pin"),
                "every sample pins the parked slots"
            );
        }
        assert_eq!(valve.counters().released_slots, 1);
        // In the middle band the calm timer resets.
        *avail.lock().unwrap_or_else(PoisonError::into_inner) = Some(mib(70));
        valve.sample_once(now);
        *avail.lock().unwrap_or_else(PoisonError::into_inner) = Some(mib(100));
        valve.sample_once(now);
        let calm_start = now + Duration::from_secs(5);
        valve.sample_once(calm_start);
        {
            let inner = target.inner.lock().unwrap_or_else(PoisonError::into_inner);
            assert!(
                inner.rearms.is_empty(),
                "nothing re-arms before the calm is long enough"
            );
        }
        // Parked and calm for long enough: a chunk re-arms, budgeted by the room above the
        // reserve plus two bands.
        target
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .parked = 4;
        valve.sample_once(calm_start);
        let after_calm = calm_start + Duration::from_secs(11);
        valve.sample_once(after_calm);
        {
            let inner = target.inner.lock().unwrap_or_else(PoisonError::into_inner);
            assert_eq!(inner.rearms, [(mib(4), 256)], "100 - (64 + 32)");
        }
        assert_eq!(valve.counters().rearms, 1);
        // Nothing parked: the calm timer resets again.
        target
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .parked = 0;
        valve.sample_once(after_calm + Duration::from_secs(60));
        {
            let inner = target.inner.lock().unwrap_or_else(PoisonError::into_inner);
            assert_eq!(inner.rearms.len(), 1);
        }
        Ok(())
    }

    #[test]
    fn the_rearm_chunk_caps_one_sample_and_the_regrow_calm_gates_it() -> TestResult {
        let target = Arc::new(MockTarget::default());
        target
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .dropped_share = u64::MAX;
        let avail = Arc::new(Mutex::new(Some(mib(200))));
        let valve = MemoryValve::new(
            ValveConfig {
                reserve_bytes: mib(64),
                regrow_calm: Duration::from_secs(2),
                regrow_chunk: 8,
                ..ValveConfig::default()
            },
            probe_of(&avail),
            weak(&target),
        )?;
        target
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .parked = 64;
        let t0 = Instant::now();
        valve.sample_once(t0);
        valve.sample_once(t0 + Duration::from_secs(1));
        {
            let inner = target.inner.lock().unwrap_or_else(PoisonError::into_inner);
            assert!(
                inner.rearms.is_empty(),
                "one second of calm is not enough: {:?}",
                inner.rearms
            );
        }
        valve.sample_once(t0 + Duration::from_secs(2));
        {
            let inner = target.inner.lock().unwrap_or_else(PoisonError::into_inner);
            assert_eq!(inner.rearms, [(mib(104), 8)]);
        }
        Ok(())
    }

    #[test]
    fn a_floor_out_of_range_is_refused_and_the_reserve_bytes_are_the_band_math() -> TestResult {
        let target = Arc::new(MockTarget::default());
        let probe: Arc<dyn Fn() -> Option<u64> + Send + Sync> = Arc::new(|| Some(1 << 30));
        assert!(
            MemoryValve::new(
                ValveConfig {
                    floor_pct: 101,
                    ..ValveConfig::default()
                },
                Arc::clone(&probe),
                weak(&target),
            )
            .is_err(),
            "a floor above every slot is refused"
        );
        let valve = MemoryValve::new(
            ValveConfig {
                reserve_bytes: 100,
                ..ValveConfig::default()
            },
            probe,
            weak(&target),
        )?;
        assert_eq!(valve.valve_reserve_bytes(), 125, "reserve + reserve / 4");
        Ok(())
    }

    #[test]
    fn the_host_probe_reads_mem_available() {
        // Concurrent tests commit and drop pages between `/proc/meminfo` reads, so allow
        // modest host jitter while still pinning presence, positivity, and byte scale.
        let probe = read_host_mem_available();
        let direct = host_mem_available_bytes();
        assert_eq!(probe.is_some(), direct.is_some());
        if let (Some(p), Some(d)) = (probe, direct) {
            assert!(p > 0, "MemAvailable must be positive on a live host");
            assert!(
                p.abs_diff(d) <= mib(512),
                "probe {p} drifted more than 512 MiB from direct reading {d}"
            );
        }
    }

    #[test]
    fn psi_wakeup_releases_inside_first_band_and_faulted_psi_fd_falls_back_to_timer() -> TestResult
    {
        let target = Arc::new(MockTarget::default());
        target
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .dropped_share = u64::MAX;
        // Reserve 64 MiB, band 16 MiB. Host = 70 MiB lies inside `[reserve, reserve + band)`.
        let avail = Arc::new(Mutex::new(Some(mib(70))));
        let v = valve(64, probe_of(&avail), weak(&target))?;
        let now = Instant::now();
        // A regular timer sample inside the first band does not release.
        v.sample_once(now);
        assert!(
            target
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .releases
                .is_empty()
        );
        assert_eq!(v.counters().psi_triggers, 0);

        // A PSI wake-up inside `[reserve, reserve + band)` releases `(reserve + band) - host`.
        v.sample_with_psi(now, true);
        assert_eq!(
            target
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .releases,
            [(mib(10), 50)]
        );
        assert_eq!(v.counters().psi_triggers, 1);

        // At `reserve + band` (`80 MiB`) and above, even a PSI wake-up does not release.
        *avail.lock().unwrap_or_else(PoisonError::into_inner) = Some(mib(80));
        v.sample_with_psi(now, true);
        assert_eq!(
            target
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .releases
                .len(),
            1
        );
        assert_eq!(v.counters().psi_triggers, 2);

        // A faulted PSI fd (`POLLERR` on the write end of a pipe whose read end closed) is
        // retired on the first poll so subsequent polls wait out the timer instead of spinning.
        let (dead_read, dead_write) = io::pipe()?;
        drop(dead_read);
        let (wake_read, _wake_write) = io::pipe()?;
        let arc_v = Arc::new(v);
        let mut sampler = Sampler {
            psi: Some(PsiTrigger {
                fd: std::os::fd::OwnedFd::from(dead_write),
            }),
            wake: Some(wake_read),
            interval_ms: 30,
            valve: Arc::downgrade(&arc_v),
        };
        assert_eq!(sampler.poll(), Some(false));
        assert!(
            sampler.psi.is_none(),
            "faulted PSI trigger must be closed and cleared on POLLERR"
        );
        let t_timer = Instant::now();
        assert_eq!(sampler.poll(), Some(false));
        assert!(
            t_timer.elapsed() >= Duration::from_millis(15),
            "after retiring faulted PSI fd, poll must sleep for the timer interval"
        );

        // A `POLLPRI` wake-up (TCP out-of-band urgent byte on loopback) reports `Some(true)`.
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let sender = std::net::TcpStream::connect(addr)?;
        let (receiver, _) = listener.accept()?;
        // SAFETY: `sender` is a live connected TCP socket; sending 1 byte with `MSG_OOB` raises
        // `POLLPRI` on `receiver`.
        let sent =
            unsafe { libc::send(sender.as_raw_fd(), b"!".as_ptr().cast(), 1, libc::MSG_OOB) };
        assert_eq!(sent, 1);
        sampler.psi = Some(PsiTrigger {
            fd: std::os::fd::OwnedFd::from(receiver),
        });
        sampler.interval_ms = 5_000;
        let t_pri = Instant::now();
        assert_eq!(sampler.poll(), Some(true));
        assert!(t_pri.elapsed() < Duration::from_secs(1));
        Ok(())
    }

    #[test]
    fn rearm_two_band_boundary_midband_calm_reset_latch_half_boundary_and_zero_rearm_counter()
    -> TestResult {
        let target = Arc::new(MockTarget::default());
        target
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .dropped_share = u64::MAX;
        target
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .parked = 4;
        // Reserve 64 MiB, band 16 MiB -> `reserve + 2 * band` = 96 MiB.
        let two_bands = mib(96);
        let avail = Arc::new(Mutex::new(Some(two_bands - 1)));
        let v = MemoryValve::new(
            ValveConfig {
                reserve_bytes: mib(64),
                regrow_calm: Duration::from_secs(10),
                regrow_chunk: 16,
                ..ValveConfig::default()
            },
            probe_of(&avail),
            weak(&target),
        )?;
        let t0 = Instant::now();
        // 1 byte below `reserve + 2 * band`: never starts calm or re-arms.
        v.sample_once(t0);
        v.sample_once(t0 + Duration::from_secs(25));
        assert!(
            target
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .rearms
                .is_empty(),
            "one byte under reserve + 2*band must never re-arm"
        );

        // Mid-band dip resets an already-running calm timer.
        *avail.lock().unwrap_or_else(PoisonError::into_inner) = Some(mib(112));
        v.sample_once(t0 + Duration::from_secs(30));
        // Dip into `[reserve, reserve + 2*band)` at +36 s, then return above two bands at +37 s.
        *avail.lock().unwrap_or_else(PoisonError::into_inner) = Some(mib(80));
        v.sample_once(t0 + Duration::from_secs(36));
        *avail.lock().unwrap_or_else(PoisonError::into_inner) = Some(mib(112));
        v.sample_once(t0 + Duration::from_secs(37));
        // At +42 s (12 s after +30 s, only 5 s after +37 s): must NOT re-arm yet.
        v.sample_once(t0 + Duration::from_secs(42));
        assert!(
            target
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .rearms
                .is_empty(),
            "mid-band dip must reset calm_since"
        );

        // At exact `reserve + 2 * band` (`room == 0`) after the full 10 s calm (+47 s),
        // `target.rearm(0, 16)` runs and returns `slots_rearmed == 0`, which must NOT increment
        // `counters().rearms`.
        *avail.lock().unwrap_or_else(PoisonError::into_inner) = Some(two_bands);
        v.sample_once(t0 + Duration::from_secs(47));
        assert_eq!(
            target
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .rearms,
            [(0, 16)]
        );
        assert_eq!(
            v.counters().rearms,
            0,
            "a 0-slot re-arm must not increment rearms_total"
        );

        // With 1 MiB of room above `reserve + 2 * band`, 1 slot re-arms and increments the counter.
        *avail.lock().unwrap_or_else(PoisonError::into_inner) = Some(two_bands + mib(1));
        v.sample_once(t0 + Duration::from_secs(48));
        assert_eq!(v.counters().rearms, 1);

        // Exact half-dropped boundary (`dropped == freed / 2`) does NOT latch `broken`;
        // one byte less (`freed / 2 - 1`) DOES latch `broken`.
        *avail.lock().unwrap_or_else(PoisonError::into_inner) = Some(mib(40));
        // `want` = 64 + 16 + 8 = 88 -> `freed` = 48 MiB, `freed / 2` = 24 MiB.
        target
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .dropped_share = mib(24);
        v.make_room(mib(8));
        assert!(
            !v.is_broken(),
            "giving back exact half of freed bytes must not latch the valve broken"
        );
        target
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .dropped_share = mib(24) - 1;
        v.make_room(mib(8));
        assert!(
            v.is_broken(),
            "giving back less than half of freed bytes must latch the valve broken"
        );
        Ok(())
    }

    #[test]
    fn dropping_the_valve_wakes_and_joins_a_long_interval_sampler_immediately() -> TestResult {
        let target = Arc::new(MockTarget::default());
        let avail = Arc::new(Mutex::new(Some(mib(256))));
        let v = Arc::new(MemoryValve::new(
            ValveConfig {
                reserve_bytes: mib(64),
                interval: Duration::from_secs(30),
                ..ValveConfig::default()
            },
            probe_of(&avail),
            weak(&target),
        )?);
        v.spawn_sampler()?;
        let t0 = Instant::now();
        drop(v);
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "dropping MemoryValve must wake and join the 30 s sampler immediately"
        );
        Ok(())
    }
}
