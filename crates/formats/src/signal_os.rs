//! Operating-system primitives for graceful-shutdown signals: latched `SIGINT` /
//! `SIGTERM` handlers, a per-watch trigger check, and a checked signal sender.
//!
//! Every raw system call of shutdown signaling lives here so callers stay entirely in
//! safe Rust. The handler is installed explicitly via `sigaction` (rather than left to
//! the platform's default disposition) so the kernel delivers `SIGINT` and `SIGTERM`
//! even when the process runs as PID 1 in a container, where the defaults are ignored,
//! and the handler only latches a counter, so a second signal never interrupts an
//! in-progress shutdown.

use std::io;
use std::sync::Mutex;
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

#[cfg(unix)]
static SIGNAL_COUNT: AtomicUsize = AtomicUsize::new(0);
#[cfg(unix)]
static LAST_SIGNAL: AtomicI32 = AtomicI32::new(0);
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

/// Installs the `SIGINT` / `SIGTERM` handlers once per process and returns a watch
/// whose baseline is the current signal count. Idempotent: later calls install nothing
/// and only snapshot a fresh baseline.
pub fn watch_shutdown_signals() -> io::Result<SignalWatch> {
    #[cfg(unix)]
    {
        let mut installed = INSTALL_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !*installed {
            install_handler(libc::SIGINT)?;
            install_handler(libc::SIGTERM)?;
            *installed = true;
        }
        drop(installed);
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

/// The signal handler: async-signal-safe by construction. It touches only the two
/// static atomics — no syscalls, locks, allocations, or `errno` mutations — so a signal
/// arriving mid-shutdown (or mid-flush) cannot corrupt anything and a second signal
/// never aborts work in progress.
#[cfg(unix)]
extern "C" fn on_shutdown_signal(sig: libc::c_int) {
    LAST_SIGNAL.store(sig, Ordering::Relaxed);
    SIGNAL_COUNT.fetch_add(1, Ordering::Release);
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex as TestMutex;

    /// Serializes the signal-sending tests: they all signal this process, and a shared
    /// watch baseline is only meaningful when the counters move between whole tests.
    static SIGNAL_TESTS: TestMutex<()> = TestMutex::new(());

    /// Waits until the handler for a just-sent signal has run on some thread: `kill`
    /// returns as soon as the signal is sent, the handler latches the counter
    /// asynchronously.
    fn wait_triggered(watch: &SignalWatch) -> bool {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !watch.is_triggered() {
            if std::time::Instant::now() > deadline {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        true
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
}
