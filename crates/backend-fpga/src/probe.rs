//! Opt-in per-call latency probe for the async FPGA worker path.
//!
//! Enabled with [`FpgaBackend::set_call_probe`](crate::FpgaBackend::set_call_probe). While it is
//! off, the worker, the XDMA device and the producer take no timestamps (one branch per call).
//! While it is on, each finished call leaves one [`FpgaCallTiming`] behind: where the time
//! between "the producer starts a submit" and "the producer has the results in its columns"
//! went, split into producer staging, ring hand-off and thread wake, per-job host phases on the
//! worker (activation packing, H2C, register programming, START to DONE seen, C2H), and the
//! producer's wait and transpose.

use std::time::Instant;

/// Nanoseconds from `from` to `to` (`0` if `to` is earlier), saturating at `u64::MAX`.
#[must_use]
pub(crate) fn span_ns(from: Instant, to: Instant) -> u64 {
    u64::try_from(to.saturating_duration_since(from).as_nanos()).unwrap_or(u64::MAX)
}

/// Host-side phases of the engine jobs behind one call, summed over the call's jobs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JobPhaseTimes {
    /// Engine jobs (one weight stream each).
    pub jobs: u64,
    /// Packing the Q8_K activation region and comparing it with the engine's resident copy.
    pub stage_ns: u64,
    /// Activation H2C transfer (`0` when the engine already holds the region).
    pub h2c_ns: u64,
    /// Activation bytes sent H2C.
    pub h2c_bytes: u64,
    /// BAR0 register programming up to and including the START write.
    pub program_ns: u64,
    /// START write to the BAR0 status read that saw DONE.
    pub done_seen_ns: u64,
    /// Engine busy time from `CYC_TOTAL` at the engine clock.
    pub engine_ns: u64,
    /// BAR0 status reads until DONE.
    pub polls: u64,
    /// Counter reads after DONE plus the result C2H transfer.
    pub c2h_ns: u64,
    /// Result bytes read C2H.
    pub c2h_bytes: u64,
}

impl JobPhaseTimes {
    /// Adds `other` into `self`, saturating.
    pub fn saturating_add_assign(&mut self, other: Self) {
        self.jobs = self.jobs.saturating_add(other.jobs);
        self.stage_ns = self.stage_ns.saturating_add(other.stage_ns);
        self.h2c_ns = self.h2c_ns.saturating_add(other.h2c_ns);
        self.h2c_bytes = self.h2c_bytes.saturating_add(other.h2c_bytes);
        self.program_ns = self.program_ns.saturating_add(other.program_ns);
        self.done_seen_ns = self.done_seen_ns.saturating_add(other.done_seen_ns);
        self.engine_ns = self.engine_ns.saturating_add(other.engine_ns);
        self.polls = self.polls.saturating_add(other.polls);
        self.c2h_ns = self.c2h_ns.saturating_add(other.c2h_ns);
        self.c2h_bytes = self.c2h_bytes.saturating_add(other.c2h_bytes);
    }

    /// START-to-DONE-seen time beyond the engine's own busy time: BAR0 poll latency plus
    /// any engine start delay.
    #[must_use]
    pub const fn poll_overshoot_ns(&self) -> u64 {
        self.done_seen_ns.saturating_sub(self.engine_ns)
    }
}

/// Timeline of one async-worker call, in nanoseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FpgaCallTiming {
    /// Producer: validation and the activation copy into the worker's staging buffer.
    pub stage_copy_ns: u64,
    /// Producer: descriptor push plus the unpark call when the worker was parked. Overlaps
    /// `wake_ns`: a spinning worker can pop the descriptor before the producer returns.
    pub push_ns: u64,
    /// The worker was parked and had to be unparked for this call.
    pub woke_parked: bool,
    /// Descriptor push (stamped just before it, so the worker cannot pop first) to descriptor
    /// popped by the worker; includes the unpark when the worker was parked.
    pub wake_ns: u64,
    /// Engine-job phases on the worker.
    pub phases: JobPhaseTimes,
    /// Worker: descriptor popped to completion ready (all jobs and readbacks).
    pub worker_ns: u64,
    /// Producer entered `finish` after the worker had already finished (results sat ready).
    pub ready_before_finish_ns: u64,
    /// Producer: `finish` entry to completion popped (the wait the caller sees).
    pub wait_ns: u64,
    /// Producer: transposing the row-major readback into the caller's columns.
    pub scatter_ns: u64,
    /// Producer submit entry to worker completion ready (the FPGA path's own latency).
    pub latency_ns: u64,
}

/// Producer-side marks of the call currently in flight.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SubmitMarks {
    pub(crate) entered: Instant,
    /// Staging done; taken immediately before the descriptor push.
    pub(crate) staged: Instant,
    /// The push (and unpark, if any) returned.
    pub(crate) returned: Instant,
    pub(crate) woke_parked: bool,
}

/// Worker-side marks of the last descriptor, published with its completion.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct WorkerMarks {
    pub(crate) popped: Option<Instant>,
    pub(crate) done: Option<Instant>,
    pub(crate) phases: JobPhaseTimes,
}

/// Producer-side marks taken inside `finish`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FinishMarks {
    pub(crate) entered: Instant,
    pub(crate) popped: Instant,
    pub(crate) scattered: Instant,
}

impl FpgaCallTiming {
    /// Joins the three sides' marks; `None` when the worker did not record its side.
    #[must_use]
    pub(crate) fn join(
        submit: SubmitMarks,
        worker: WorkerMarks,
        finish: FinishMarks,
    ) -> Option<Self> {
        let (popped, done) = (worker.popped?, worker.done?);
        Some(Self {
            stage_copy_ns: span_ns(submit.entered, submit.staged),
            push_ns: span_ns(submit.staged, submit.returned),
            woke_parked: submit.woke_parked,
            wake_ns: span_ns(submit.staged, popped),
            phases: worker.phases,
            worker_ns: span_ns(popped, done),
            ready_before_finish_ns: span_ns(done, finish.entered),
            wait_ns: span_ns(finish.entered, finish.popped),
            scatter_ns: span_ns(finish.popped, finish.scattered),
            latency_ns: span_ns(submit.entered, done),
        })
    }
}

/// Phase accumulator the XDMA device keeps while the probe is on.
#[derive(Debug, Default)]
pub(crate) struct DeviceProbe {
    /// When the START write of the job in flight completed.
    pub(crate) started: Option<Instant>,
    pub(crate) phases: JobPhaseTimes,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn join_orders_the_three_sides_into_spans() {
        let t0 = Instant::now();
        let at = |us: u64| t0 + Duration::from_micros(us);
        let submit = SubmitMarks {
            entered: at(0),
            staged: at(2),
            returned: at(3),
            woke_parked: true,
        };
        let worker = WorkerMarks {
            popped: Some(at(10)),
            done: Some(at(400)),
            phases: JobPhaseTimes {
                jobs: 1,
                done_seen_ns: 300_000,
                engine_ns: 250_000,
                ..JobPhaseTimes::default()
            },
        };
        let finish = FinishMarks {
            entered: at(500),
            popped: at(501),
            scattered: at(505),
        };
        let t = FpgaCallTiming::join(submit, worker, finish);
        assert_eq!(
            t,
            Some(FpgaCallTiming {
                stage_copy_ns: 2_000,
                push_ns: 1_000,
                woke_parked: true,
                wake_ns: 8_000,
                phases: worker.phases,
                worker_ns: 390_000,
                ready_before_finish_ns: 100_000,
                wait_ns: 1_000,
                scatter_ns: 4_000,
                latency_ns: 400_000,
            })
        );
        assert_eq!(worker.phases.poll_overshoot_ns(), 50_000);
    }

    #[test]
    fn join_needs_the_worker_side() {
        let now = Instant::now();
        let submit = SubmitMarks {
            entered: now,
            staged: now,
            returned: now,
            woke_parked: false,
        };
        let finish = FinishMarks {
            entered: now,
            popped: now,
            scattered: now,
        };
        assert_eq!(
            FpgaCallTiming::join(submit, WorkerMarks::default(), finish),
            None
        );
    }
}
