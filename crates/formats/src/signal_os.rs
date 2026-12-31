//! Operating-system primitives for graceful-shutdown signals and non-blocking acceptor
//! polling: two-phase `SIGINT` / `SIGTERM` process-shutdown guards, per-watch trigger
//! checks, a checked signal sender, and a bounded TCP-listener readiness poll.
//!
//! Every raw system call of shutdown signaling and listener polling lives here so
//! `fwe-cli`'s serving layer stays in safe Rust. The signal handler is installed
//! explicitly via `sigaction` (rather than left to the platform's default disposition)
//! so the kernel delivers `SIGINT` and `SIGTERM` even when the process runs as PID 1 in
//! a container, where default dispositions are ignored:
//!
//! - During startup and model loading ([`arm_process_shutdown`]), the first `SIGINT` or
//!   `SIGTERM` terminates immediately via async-signal-safe `_exit(128 + sig)`, so
//!   `Ctrl-C` or a container stop never waits out a multi-minute checkpoint or
//!   expert-store load.
//! - Once serving begins ([`ProcessShutdownGuard::enter_graceful_drain`]), the first
//!   signal latches [`SignalWatch`] so active requests drain and the prompt cache
//!   flushes cleanly, while a second signal force-exits immediately via
//!   `_exit(128 + sig)` (staged `.tmp` prompt-cache files are cleaned up on the next
//!   startup, so an interrupted flush cannot corrupt the disk tier).

use std::io;
use std::net::TcpListener;
use std::time::Duration;

#[cfg(unix)]
use std::sync::Mutex;
#[cfg(unix)]
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};

/// Which shutdown signal arrived.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShutdownSignalKind {
    /// `SIGINT`.
    Interrupt,
    /// `SIGTERM`.
    Terminate,
}

/// A point-in-time view of the process's shutdown-signal counter: triggered once any
/// signal arrives after this watch was taken. Each watch carries its own baseline, so
/// sequential watches in one process (tests included) start untriggered.
#[derive(Debug, Clone, Copy)]
pub struct SignalWatch {
    baseline: usize,
}

/// RAII guard owning the process-level `_exit(128 + sig)` threshold across `fwe serve`
/// startup and serving.
///
/// Created by [`arm_process_shutdown`] (exit immediately on the first signal while the
/// model loads), transitioned by [`Self::enter_graceful_drain`] (latch the first signal
/// for graceful drain and cache flush; force-exit on a second signal), and disarmed on
/// `Drop` so early returns and in-process tests never leave process termination armed.
#[derive(Debug)]
pub struct ProcessShutdownGuard {
    _private: (),
}

#[cfg(unix)]
static SIGNAL_COUNT: AtomicUsize = AtomicUsize::new(0);
#[cfg(unix)]
static LAST_SIGNAL: AtomicI32 = AtomicI32::new(0);
/// Signal-count ceiling at or above which [`on_shutdown_signal`] calls `_exit(128 + sig)`.
/// `usize::MAX` keeps the handler purely latching (used by [`watch_shutdown_signals`] and
/// restored when [`ProcessShutdownGuard`] drops).
#[cfg(unix)]
static EXIT_THRESHOLD: AtomicUsize = AtomicUsize::new(usize::MAX);
#[cfg(unix)]
static INSTALL_LOCK: Mutex<bool> = Mutex::new(false);

/// The process-wide signal counter: `0` on platforms without Unix signals, so a watch
/// (which can only exist where signals work) reads as never triggered.
#[cfg(not(unix))]
fn signal_count() -> usize {
    0
}

#[cfg(unix)]
fn signal_count() -> usize {
    SIGNAL_COUNT.load(Ordering::Acquire)
}

impl SignalWatch {
    /// Whether a shutdown signal arrived after this watch was taken.
    pub fn is_triggered(&self) -> bool {
        self.baseline != signal_count()
    }
}

impl ProcessShutdownGuard {
    /// Switches from immediate startup exit to latched graceful drain: snapshots a fresh
    /// [`SignalWatch`] baseline so the first signal after this point starts a graceful
    /// drain, and sets the immediate-exit threshold to the second signal after this
    /// point.
    pub fn enter_graceful_drain(&mut self) -> SignalWatch {
        #[cfg(unix)]
        {
            let baseline = SIGNAL_COUNT.load(Ordering::Acquire);
            EXIT_THRESHOLD.store(baseline.saturating_add(2), Ordering::Release);
            SignalWatch { baseline }
        }
        #[cfg(not(unix))]
        {
            SignalWatch { baseline: 0 }
        }
    }
}

impl Drop for ProcessShutdownGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            EXIT_THRESHOLD.store(usize::MAX, Ordering::Release);
        }
    }
}

#[cfg(unix)]
fn ensure_handlers_installed() -> io::Result<()> {
    let mut installed = INSTALL_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if !*installed {
        install_handler(libc::SIGINT)?;
        install_handler(libc::SIGTERM)?;
        *installed = true;
    }
    Ok(())
}

/// Installs the `SIGINT` / `SIGTERM` handlers once per process and arms immediate
/// `_exit(128 + sig)` termination on the first signal while startup / model loading
/// runs. Sets [`EXIT_THRESHOLD`] before `sigaction` installs the handler so no signal
/// arriving during first-time installation can latch without exiting. Call
/// [`ProcessShutdownGuard::enter_graceful_drain`] once the server is ready to drain
/// active requests and flush its prompt cache.
pub fn arm_process_shutdown() -> io::Result<ProcessShutdownGuard> {
    #[cfg(unix)]
    {
        let mut installed = INSTALL_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let baseline = SIGNAL_COUNT.load(Ordering::Acquire);
        EXIT_THRESHOLD.store(baseline.saturating_add(1), Ordering::Release);
        if !*installed {
            if let Err(err) =
                install_handler(libc::SIGINT).and_then(|()| install_handler(libc::SIGTERM))
            {
                EXIT_THRESHOLD.store(usize::MAX, Ordering::Release);
                return Err(err);
            }
            *installed = true;
        }
        drop(installed);
        Ok(ProcessShutdownGuard { _private: () })
    }
    #[cfg(not(unix))]
    {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "shutdown signal handling requires Unix",
        ))
    }
}

/// Installs the `SIGINT` / `SIGTERM` handlers once per process and returns a watch
/// whose baseline is the current signal count without arming immediate `_exit`.
/// Idempotent: later calls install nothing and only snapshot a fresh baseline.
pub fn watch_shutdown_signals() -> io::Result<SignalWatch> {
    #[cfg(unix)]
    {
        ensure_handlers_installed()?;
        Ok(SignalWatch {
            baseline: SIGNAL_COUNT.load(Ordering::Acquire),
        })
    }
    #[cfg(not(unix))]
    {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "shutdown signal handling requires Unix",
        ))
    }
}

#[cfg(unix)]
fn install_handler(sig: libc::c_int) -> io::Result<()> {
    let handler: extern "C" fn(libc::c_int) = on_shutdown_signal;
    // SAFETY: an all-zero `sigaction` is a valid initial value (null handler, empty
    // mask, zero flags) whose fields are initialized below before `sigaction` reads it.
    let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
    action.sa_sigaction = handler as libc::sighandler_t;
    // SAFETY: `sigemptyset` only initializes the caller-provided signal set, which is a
    // valid stack destination for the duration of the call.
    unsafe { libc::sigemptyset(&mut action.sa_mask) };
    action.sa_flags = libc::SA_RESTART;
    // SAFETY: `sigaction` reads the stack-allocated handler description and writes only
    // its own output pointer, which is null here.
    if unsafe { libc::sigaction(sig, &action, std::ptr::null_mut()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// The signal handler: async-signal-safe by construction. It touches only lock-free
/// atomics — no locks, allocations, or `errno` mutations — and calls POSIX
/// async-signal-safe `_exit(128 + sig)` once the signal count reaches [`EXIT_THRESHOLD`]
/// (first signal during startup load; second signal once graceful drain is armed).
#[cfg(unix)]
extern "C" fn on_shutdown_signal(sig: libc::c_int) {
    LAST_SIGNAL.store(sig, Ordering::Relaxed);
    let new_count = SIGNAL_COUNT
        .fetch_add(1, Ordering::AcqRel)
        .saturating_add(1);
    if new_count >= EXIT_THRESHOLD.load(Ordering::Acquire) {
        // SAFETY: `libc::_exit` is POSIX async-signal-safe and terminates the process
        // immediately with the conventional `128 + sig` status without running
        // non-reentrant user-space destructors.
        unsafe { libc::_exit(128_i32.saturating_add(sig)) };
    }
}

/// The kind of the most recent shutdown signal this process received, `None` when none
/// arrived (or the last signal was some other signal number).
#[cfg(unix)]
pub fn last_signal_kind() -> Option<ShutdownSignalKind> {
    match LAST_SIGNAL.load(Ordering::Acquire) {
        libc::SIGINT => Some(ShutdownSignalKind::Interrupt),
        libc::SIGTERM => Some(ShutdownSignalKind::Terminate),
        _ => None,
    }
}

/// Non-Unix stub: always `None` where Unix shutdown signals do not exist.
#[cfg(not(unix))]
pub fn last_signal_kind() -> Option<ShutdownSignalKind> {
    None
}

/// Sends `kind` to the process `pid`. Refuses pid `0`, negative-after-conversion, and
/// out-of-range ids so `kill(0, …)` (the whole process group) and `kill(-1, …)` (every
/// process the caller may signal) are impossible.
pub fn send_shutdown_signal(pid: u32, kind: ShutdownSignalKind) -> io::Result<()> {
    #[cfg(unix)]
    {
        let sig = match kind {
            ShutdownSignalKind::Interrupt => libc::SIGINT,
            ShutdownSignalKind::Terminate => libc::SIGTERM,
        };
        let pid = libc::pid_t::try_from(pid).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "pid does not fit the pid_t range",
            )
        })?;
        if pid <= 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "pid must be a positive process id",
            ));
        }
        // SAFETY: `kill` only reads its scalar arguments.
        if unsafe { libc::kill(pid, sig) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = (pid, kind);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "signal delivery requires Unix",
        ))
    }
}

/// Waits up to `timeout` for `listener` to have a pending connection (or error) ready
/// for a non-blocking `accept`, returning `Ok(false)` on timeout or signal interruption
/// so an acceptor loop can re-check its stop flag with zero accept latency and without
/// needing a self-connect wake probe.
pub fn poll_listener_readable(listener: &TcpListener, timeout: Duration) -> io::Result<bool> {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let timeout_ms = i32::try_from(timeout.as_millis()).unwrap_or(i32::MAX);
        let mut pfd = libc::pollfd {
            fd: listener.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `pfd` points to one valid stack `pollfd` borrowing `listener`'s live
        // file descriptor for the duration of `poll` without taking ownership or closing
        // it.
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                return Ok(false);
            }
            return Err(err);
        }
        Ok(rc > 0)
    }
    #[cfg(not(unix))]
    {
        let _ = listener;
        std::thread::sleep(timeout);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpStream;
    use std::process::{Child, Command, Stdio};
    use std::sync::Mutex as TestMutex;
    use std::time::Instant;

    const HELPER_ENV: &str = "FWE_SIGNAL_OS_TEST_HELPER";

    /// Serializes the in-process signal-sending tests: they all signal this process,
    /// and shared counters / thresholds must not overlap across concurrent test threads.
    static SIGNAL_TESTS: TestMutex<()> = TestMutex::new(());

    /// Kills and reaps a helper subprocess on drop so a failing assertion never orphans
    /// a child process.
    struct ChildGuard(Child);

    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    /// Waits until the handler for a just-sent signal has run on some thread: `kill`
    /// returns as soon as the signal is sent, the handler latches the counter
    /// asynchronously.
    fn wait_triggered(watch: &SignalWatch) -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !watch.is_triggered() {
            if Instant::now() > deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }

    fn wait_child_code(
        child: &mut Child,
        limit: Duration,
    ) -> Result<Option<i32>, Box<dyn std::error::Error>> {
        let deadline = Instant::now() + limit;
        loop {
            if let Some(status) = child.try_wait()? {
                return Ok(status.code());
            }
            if Instant::now() > deadline {
                return Err("helper subprocess did not exit within deadline".into());
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn send_shutdown_signal_refuses_non_positive_and_oversized_pids()
    -> Result<(), Box<dyn std::error::Error>> {
        let _guard = SIGNAL_TESTS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for pid in [0u32, u32::MAX] {
            let err = match send_shutdown_signal(pid, ShutdownSignalKind::Terminate) {
                Ok(()) => {
                    return Err(
                        format!("pid {pid} must be refused before any signal is sent").into(),
                    );
                }
                Err(err) => err,
            };
            assert_eq!(
                err.kind(),
                io::ErrorKind::InvalidInput,
                "pid {pid} must be rejected before any signal is sent"
            );
        }
        Ok(())
    }

    #[test]
    #[cfg(unix)]
    fn a_fresh_watch_triggers_on_a_real_sigterm() -> Result<(), Box<dyn std::error::Error>> {
        let _guard = SIGNAL_TESTS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let watch = watch_shutdown_signals()?;
        assert!(!watch.is_triggered(), "a fresh watch starts untriggered");
        send_shutdown_signal(std::process::id(), ShutdownSignalKind::Terminate)?;
        assert!(wait_triggered(&watch), "the watch observed the signal");
        assert_eq!(last_signal_kind(), Some(ShutdownSignalKind::Terminate));
        Ok(())
    }

    #[test]
    #[cfg(unix)]
    fn a_second_watch_gets_a_fresh_baseline_and_catches_a_sigint()
    -> Result<(), Box<dyn std::error::Error>> {
        let _guard = SIGNAL_TESTS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // A watch taken after earlier tests' signals still starts untriggered: the
        // baseline is per-watch, never the process's absolute signal count.
        let watch = watch_shutdown_signals()?;
        assert!(
            !watch.is_triggered(),
            "a second watch must start untriggered even after earlier signals"
        );
        send_shutdown_signal(std::process::id(), ShutdownSignalKind::Interrupt)?;
        assert!(wait_triggered(&watch), "the watch observed the interrupt");
        assert_eq!(last_signal_kind(), Some(ShutdownSignalKind::Interrupt));
        Ok(())
    }

    #[test]
    #[cfg(unix)]
    fn poll_listener_readable_times_out_when_idle_and_wakes_on_connect()
    -> Result<(), Box<dyn std::error::Error>> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        listener.set_nonblocking(true)?;
        assert!(
            !poll_listener_readable(&listener, Duration::from_millis(15))?,
            "an idle listener must time out as not readable"
        );
        let addr = listener.local_addr()?;
        let _client = TcpStream::connect(addr)?;
        assert!(
            poll_listener_readable(&listener, Duration::from_secs(2))?,
            "a pending connection must wake poll immediately"
        );
        Ok(())
    }

    #[test]
    #[cfg(unix)]
    fn process_shutdown_guard_exits_on_first_startup_signal_and_second_drain_signal()
    -> Result<(), Box<dyn std::error::Error>> {
        if let Ok(mode) = std::env::var(HELPER_ENV) {
            let mut guard = arm_process_shutdown()?;
            if mode == "startup" {
                println!("READY");
                std::io::stdout().flush()?;
                std::thread::sleep(Duration::from_secs(30));
                return Ok(());
            }
            if mode == "drain" {
                let watch = guard.enter_graceful_drain();
                println!("READY");
                std::io::stdout().flush()?;
                while !watch.is_triggered() {
                    std::thread::sleep(Duration::from_millis(2));
                }
                println!("DRAINING");
                std::io::stdout().flush()?;
                std::thread::sleep(Duration::from_secs(30));
                return Ok(());
            }
            return Err(format!("unknown helper mode `{mode}`").into());
        }

        // Dropping `ProcessShutdownGuard` disarms `_exit` so in-process callers and
        // early returns never leave process termination armed.
        {
            let _serial = SIGNAL_TESTS
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            {
                let _armed = arm_process_shutdown()?;
            }
            let watch = watch_shutdown_signals()?;
            send_shutdown_signal(std::process::id(), ShutdownSignalKind::Terminate)?;
            assert!(
                wait_triggered(&watch),
                "disarmed guard latches without exiting"
            );
        }

        let exe = std::env::current_exe()?;
        let test_name = "signal_os::tests::process_shutdown_guard_exits_on_first_startup_signal_and_second_drain_signal";

        // 1. Startup mode: the very first SIGINT or SIGTERM exits at once (`128 + sig`).
        for (kind, expected_code) in [
            (ShutdownSignalKind::Interrupt, 130),
            (ShutdownSignalKind::Terminate, 143),
        ] {
            let mut child = ChildGuard(
                Command::new(&exe)
                    .args(["--exact", test_name, "--nocapture"])
                    .env(HELPER_ENV, "startup")
                    .stdout(Stdio::piped())
                    .stderr(Stdio::null())
                    .spawn()?,
            );
            let stdout = child.0.stdout.take().ok_or("missing helper stdout")?;
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            while reader.read_line(&mut line)? > 0 {
                if line.trim() == "READY" {
                    break;
                }
                line.clear();
            }
            assert_eq!(line.trim(), "READY", "startup helper reached READY");
            let started = Instant::now();
            send_shutdown_signal(child.0.id(), kind)?;
            assert_eq!(
                wait_child_code(&mut child.0, Duration::from_secs(3))?,
                Some(expected_code),
                "first {kind:?} during startup must exit immediately with {expected_code}"
            );
            assert!(started.elapsed() < Duration::from_secs(3));
        }

        // 2. Graceful-drain mode: the first signal latches `watch.is_triggered()` while
        //    leaving the process alive to drain and flush; the second signal force-exits
        //    immediately with `128 + sig`.
        for (first_kind, second_kind, expected_code) in [
            (
                ShutdownSignalKind::Interrupt,
                ShutdownSignalKind::Interrupt,
                130,
            ),
            (
                ShutdownSignalKind::Interrupt,
                ShutdownSignalKind::Terminate,
                143,
            ),
        ] {
            let mut child = ChildGuard(
                Command::new(&exe)
                    .args(["--exact", test_name, "--nocapture"])
                    .env(HELPER_ENV, "drain")
                    .stdout(Stdio::piped())
                    .stderr(Stdio::null())
                    .spawn()?,
            );
            let stdout = child.0.stdout.take().ok_or("missing helper stdout")?;
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            while reader.read_line(&mut line)? > 0 {
                if line.trim() == "READY" {
                    break;
                }
                line.clear();
            }
            assert_eq!(line.trim(), "READY", "drain helper reached READY");
            send_shutdown_signal(child.0.id(), first_kind)?;
            line.clear();
            while reader.read_line(&mut line)? > 0 {
                if line.trim() == "DRAINING" {
                    break;
                }
                line.clear();
            }
            assert_eq!(
                line.trim(),
                "DRAINING",
                "first {first_kind:?} must latch graceful drain without killing the process"
            );
            assert!(
                child.0.try_wait()?.is_none(),
                "process stays alive after the first signal during drain"
            );
            send_shutdown_signal(child.0.id(), second_kind)?;
            assert_eq!(
                wait_child_code(&mut child.0, Duration::from_secs(3))?,
                Some(expected_code),
                "second {second_kind:?} during drain must force-exit with {expected_code}"
            );
        }
        Ok(())
    }
}
