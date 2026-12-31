//! Elastic KV admission and growth policy, shared by the model-backed slot and the
//! script-driven fake engine so both schedule elastic commits through one set of rules.
//!
//! The policy reserves per-conversation KV cells on demand: a request's admission commits
//! the cells its prompt (and, in refuse mode, its declared generation reserve) needs, a
//! generating conversation commits headroom before outgrowing its committed span, and a
//! retired conversation's overcommit is shrunk back after a hysteresis margin. Growth
//! beyond a guaranteed floor is refused with an HTTP-`503`-grade message while the host's
//! `MemAvailable` cannot cover it and every other slot's floor deficit.

/// Cell-alignment pad: every reservation rounds the request's need up to this many cells
/// and adds one pad of headroom, so commits happen in coarse steps instead of per token.
pub(super) const ELASTIC_CELL_PAD: usize = 256;

/// Prefix every elastic refusal message carries. The worker classifies a failed step by
/// this prefix to stream an HTTP `503` refusal instead of a `500` engine error.
pub(super) const UNAVAILABLE_PREFIX: &str = "out of KV cache memory: ";

/// Whether `err` is an elastic KV refusal (`503`).
pub(super) fn is_unavailable(err: &str) -> bool {
    err.starts_with(UNAVAILABLE_PREFIX)
}

/// Strips [`UNAVAILABLE_PREFIX`] from a failed step's error, returning the refusal
/// detail when the failure was an elastic KV refusal.
#[cfg(test)]
pub(super) fn unavailable_message(err: &str) -> Option<&str> {
    err.strip_prefix(UNAVAILABLE_PREFIX)
}

/// Formats an elastic refusal message.
pub(super) fn refusal(message: impl std::fmt::Display) -> String {
    format!("{UNAVAILABLE_PREFIX}{message}")
}

/// The elastic KV configuration resolved from `--elastic-kv*` flags and environment
/// fallbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ElasticKvPolicy {
    /// Master switch (`--elastic-kv`): reserve conversation KV cells on demand instead
    /// of committing every slot's whole context at load.
    pub(super) enabled: bool,
    /// Refuse (`503`) growth the host cannot back (`--elastic-kv-refuse`).
    pub(super) refuse: bool,
    /// Absolute byte floor kept free for the rest of the host (`--elastic-kv-floor-mib`).
    pub(super) floor_bytes: u64,
    /// Per-slot cell cap for a single request's need (`--elastic-kv-stream-max`, `0` =
    /// uncapped).
    pub(super) stream_max: usize,
    /// Guaranteed per-slot cell floor (`--elastic-kv-floor-cells`, `0` = off): growth to
    /// or below it is never refused by `MemAvailable`, and an admission refusal past it
    /// leaves a resident conversation intact for a retry's prefix-cache hit.
    pub(super) floor_cells: usize,
    /// Generation cells reserved up front in refuse+floor mode when a request declares
    /// no `max_tokens` (`--elastic-kv-gen-reserve`).
    pub(super) gen_reserve: usize,
    /// Headroom cells added to every reservation target (`--elastic-kv-margin`).
    pub(super) margin: usize,
    /// Hysteresis cells a retired conversation's overcommit must exceed before it
    /// shrinks (`--elastic-kv-shrink`).
    pub(super) shrink: usize,
}

impl ElasticKvPolicy {
    /// Whether elastic KV scheduling is on (`--elastic-kv`).
    pub(super) fn is_enabled(&self) -> bool {
        self.enabled
    }
}

/// Per-slot elastic KV bookkeeping shared by the model-backed slot and the fake engine:
/// the resolved policy, the injectable host-memory probe, the exact per-cell byte cost,
/// and per-slot committed / active-reservation cell tracking.
pub(super) struct ElasticKvState {
    pub(super) policy: ElasticKvPolicy,
    pub(super) mem_probe: std::sync::Arc<dyn Fn() -> Option<u64> + Send + Sync>,
    pub(super) bytes_per_cell: usize,
    /// Cells committed on the engine per slot (`0..capacity`).
    pub(super) committed_cells: Vec<usize>,
    /// Cell need the active request on each slot reserved; a shrink while the request is
    /// active never goes below this.
    pub(super) active_reserved_cells: Vec<usize>,
}

impl ElasticKvState {
    pub(super) fn new(
        policy: ElasticKvPolicy,
        mem_probe: std::sync::Arc<dyn Fn() -> Option<u64> + Send + Sync>,
        bytes_per_cell: usize,
        capacity: usize,
    ) -> Self {
        Self {
            policy,
            mem_probe,
            bytes_per_cell,
            committed_cells: vec![0; capacity],
            active_reserved_cells: vec![0; capacity],
        }
    }

    /// Sum over the OTHER slots of `(floor_target - committed) * bytes_per_cell`: the
    /// physical bytes their guaranteed floors may still claim.
    pub(super) fn other_floor_deficit_bytes(&self, except: usize, n_ctxs: &[usize]) -> u64 {
        if !(self.policy.refuse && self.policy.floor_cells > 0) {
            return 0;
        }
        let mut deficit = 0_u64;
        for (t, &slot_n_ctx) in n_ctxs.iter().enumerate() {
            if t == except {
                continue;
            }
            let fl_t = target_cells(
                self.policy.floor_cells.min(slot_n_ctx),
                self.policy.margin,
                slot_n_ctx,
            );
            deficit = deficit.saturating_add(
                u64::try_from(fl_t.saturating_sub(self.committed_cells[t]))
                    .unwrap_or(u64::MAX)
                    .saturating_mul(self.bytes_per_cell as u64),
            );
        }
        deficit
    }

    /// Post-move floor deficit over every slot other than `dst` when the conversation in
    /// `src` moves into `dst` and `src` is vacated (`committed_cells[src]` becomes `0`).
    pub(super) fn other_floor_deficit_for_move(
        &self,
        src: usize,
        dst: usize,
        n_ctxs: &[usize],
    ) -> u64 {
        if !(self.policy.refuse && self.policy.floor_cells > 0) {
            return 0;
        }
        let mut deficit = 0_u64;
        for (t, &slot_n_ctx) in n_ctxs.iter().enumerate() {
            if t == dst {
                continue;
            }
            let fl_t = target_cells(
                self.policy.floor_cells.min(slot_n_ctx),
                self.policy.margin,
                slot_n_ctx,
            );
            let committed_after = if t == src { 0 } else { self.committed_cells[t] };
            deficit = deficit.saturating_add(
                u64::try_from(fl_t.saturating_sub(committed_after))
                    .unwrap_or(u64::MAX)
                    .saturating_mul(self.bytes_per_cell as u64),
            );
        }
        deficit
    }
}

/// The committed target for one conversation's next reservation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct GrowthPlan {
    /// Cells to have committed after this reservation (the caller commits
    /// `target_cells - committed_cells` when larger).
    pub(super) target_cells: usize,
    /// The request's cell need, for the conversation's active-reservation tracking.
    pub(super) need: usize,
}

/// The per-slot inputs of one growth decision, identical for the model-backed slot and
/// the fake engine.
pub(super) struct GrowthCheck<'a> {
    pub(super) policy: &'a ElasticKvPolicy,
    /// The host-memory probe (`MemAvailable` in bytes, `None` when unknown).
    pub(super) mem_probe: &'a (dyn Fn() -> Option<u64> + Send + Sync),
    /// The expert bank's memory valve, when the loaded model runs one: releases before the
    /// commit and counts releasable bytes into the burst admission.
    pub(super) valve: Option<&'a dyn crate::engine::ElasticMemoryValve>,
    /// Exact per-cell byte cost of one conversation's KV layers.
    pub(super) bytes_per_cell: usize,
    /// The slot's context ceiling.
    pub(super) slot_n_ctx: usize,
    /// Cells already committed for this slot.
    pub(super) cur_cells: usize,
    /// The cell need this reservation is for.
    pub(super) need: usize,
    /// Sum over the OTHER slots of `(floor_target - committed) * bytes_per_cell`: the
    /// physical bytes their guaranteed floors may still claim.
    pub(super) other_floor_deficit_bytes: u64,
}

/// Computes one reservation's committed target: the need padded to [`ELASTIC_CELL_PAD`]
/// plus one pad of headroom plus `margin`, capped at the slot's context.
pub(super) fn target_cells(n_need: usize, margin: usize, slot_n_ctx: usize) -> usize {
    if n_need == 0 {
        return 0;
    }
    n_need
        .next_multiple_of(ELASTIC_CELL_PAD)
        .saturating_add(ELASTIC_CELL_PAD)
        .saturating_add(margin)
        .min(slot_n_ctx)
}

/// The cell need one request's admission reserves for: the prompt plus one evaluated
/// token, and — in refuse mode with a floor — the declared generation reserve added up
/// front so a burst reserves its whole answer before the first token is emitted.
pub(super) fn admission_cells(
    prompt_len: usize,
    requested_max_tokens: Option<usize>,
    policy: &ElasticKvPolicy,
    slot_n_ctx: usize,
) -> usize {
    let base_need = prompt_len.saturating_add(1).min(slot_n_ctx);
    if policy.refuse && policy.floor_cells > 0 {
        let n_gen = requested_max_tokens
            .filter(|&n| n > 0)
            .unwrap_or(policy.gen_reserve);
        if base_need > policy.floor_cells {
            // A burst past the floor reserves the full answer up front.
            base_need.saturating_add(n_gen).min(slot_n_ctx)
        } else {
            // Within the floor, the reserve is capped at the guaranteed floor.
            base_need
                .saturating_add(n_gen)
                .min(policy.floor_cells)
                .min(slot_n_ctx)
        }
    } else {
        base_need
    }
}

/// Runs one growth decision through the shared policy: the per-slot stream cap, the
/// no-growth fast path, the `MemAvailable` refusal rules (floor-aware), and the commit
/// itself through `commit`, which receives the target cell count.
///
/// On success returns the [`GrowthPlan`] to record. On refusal returns the formatted
/// [`UNAVAILABLE_PREFIX`] message; the caller leaves the slot's state intact or yields it
/// according to its own floor mode.
pub(super) fn check_and_commit(
    check: GrowthCheck<'_>,
    commit: &mut dyn FnMut(usize) -> Result<(), String>,
) -> Result<GrowthPlan, String> {
    let GrowthCheck {
        policy,
        mem_probe,
        valve,
        bytes_per_cell,
        slot_n_ctx,
        cur_cells,
        need,
        other_floor_deficit_bytes,
    } = check;
    let need = need.min(slot_n_ctx);

    // 1. Per-slot cap on a single request's need.
    if policy.stream_max > 0 && need > policy.stream_max {
        return Err(refusal(format!(
            "request needs {need} cells, exceeding per-slot limit of {} cells",
            policy.stream_max
        )));
    }

    let tgt_cells = target_cells(need, policy.margin, slot_n_ctx);
    if tgt_cells <= cur_cells {
        // 2. No growth needed: the committed span already covers the reservation.
        return Ok(GrowthPlan {
            target_cells: cur_cells,
            need,
        });
    }

    let grow_bytes = u64::try_from(tgt_cells - cur_cells)
        .unwrap_or(u64::MAX)
        .saturating_mul(bytes_per_cell as u64);
    if policy.refuse {
        if policy.floor_cells > 0 {
            // 4a. Only a BURST past the slot's guaranteed floor consults MemAvailable,
            // and it must cover the other slots' floor deficits and the valve's reserve
            // too. What the bank could still release counts towards the requirement.
            let fl_s = target_cells(
                policy.floor_cells.min(slot_n_ctx),
                policy.margin,
                slot_n_ctx,
            );
            if tgt_cells > fl_s {
                let (releasable, valve_keep) = valve.map_or((0, 0), |valve| {
                    (valve.releasable_bytes(), valve.valve_reserve_bytes())
                });
                let required = grow_bytes
                    .saturating_add(other_floor_deficit_bytes)
                    .saturating_add(valve_keep)
                    .saturating_add(policy.floor_bytes);
                if let Some(avail) = mem_probe()
                    && avail.saturating_add(releasable) < required
                {
                    return Err(refusal(format!(
                        "burst to {need} cells refused (available {avail} bytes + releasable {releasable} bytes < required {required} bytes)"
                    )));
                }
            }
            // Admitted (within the slot's guaranteed floor or an admitted burst): the bank
            // releases down to its reserve before the commit takes the new bytes.
            if let Some(valve) = valve {
                valve.make_room(grow_bytes);
            }
        } else {
            // 4b. Without a floor, every growth consults MemAvailable — after the valve has
            // released, so a probe reading after the release sees the freed bank bytes.
            if let Some(valve) = valve {
                valve.make_room(grow_bytes);
            }
            let required = grow_bytes.saturating_add(policy.floor_bytes);
            if let Some(avail) = mem_probe()
                && avail < required
            {
                return Err(refusal(format!(
                    "growth to {need} cells refused (available {avail} bytes < required {required} bytes)"
                )));
            }
        }
    } else if let Some(valve) = valve {
        // Growing without admission control still gives the bank a say: the reserve is
        // released before the host takes the new bytes.
        valve.make_room(grow_bytes);
    }

    // 5. Commit the physical pages on the engine. A commit the engine refused gets up to
    // three more chances, each asking the valve for the whole delta again plus headroom,
    // the way the fork's cache retries its device mapping.
    let mut outcome = commit(tgt_cells);
    if outcome.is_err()
        && let Some(valve) = valve
    {
        for _ in 0..3 {
            valve.make_room(grow_bytes.saturating_mul(2).saturating_add(1 << 30));
            outcome = commit(tgt_cells);
            if outcome.is_ok() {
                break;
            }
        }
    }
    if let Err(err) = outcome {
        return Err(refusal(format!(
            "failed to commit {tgt_cells} cells: {err}"
        )));
    }
    Ok(GrowthPlan {
        target_cells: tgt_cells,
        need,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    const BYTES: usize = 8;

    fn policy(enabled: bool, refuse: bool) -> ElasticKvPolicy {
        ElasticKvPolicy {
            enabled,
            refuse,
            floor_bytes: 0,
            stream_max: 0,
            floor_cells: 0,
            gen_reserve: 0,
            margin: 0,
            shrink: 0,
        }
    }

    fn probe(avail: &Mutex<Option<u64>>) -> impl Fn() -> Option<u64> + Send + Sync + '_ {
        move || {
            *avail
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
        }
    }

    #[test]
    fn target_cells_pads_and_caps() {
        assert_eq!(target_cells(0, 0, 1000), 0);
        assert_eq!(target_cells(1, 0, 1000), 2 * ELASTIC_CELL_PAD);
        assert_eq!(target_cells(255, 0, 1000), 2 * ELASTIC_CELL_PAD);
        assert_eq!(target_cells(256, 0, 1000), 2 * ELASTIC_CELL_PAD);
        assert_eq!(target_cells(257, 0, 1000), 3 * ELASTIC_CELL_PAD);
        assert_eq!(target_cells(1, 40, 1000), 2 * ELASTIC_CELL_PAD + 40);
        assert_eq!(target_cells(1000, 40, 1000), 1000, "capped at slot n_ctx");
    }

    #[test]
    fn admission_cells_cover_prompt_and_generation_reserve() {
        let mut p = policy(true, true);
        p.floor_cells = 1024;
        p.gen_reserve = 256;
        assert_eq!(
            admission_cells(10, None, &p, 4096),
            11 + 256,
            "within the floor a modest generation reserve is added"
        );
        p.gen_reserve = 2048;
        assert_eq!(
            admission_cells(10, None, &p, 4096),
            1024,
            "within the floor a large generation reserve caps at floor_cells, not slot_n_ctx"
        );
        p.gen_reserve = 256;
        assert_eq!(
            admission_cells(2000, Some(500), &p, 4096),
            2001 + 500,
            "a burst with explicit max_tokens reserves that declared answer"
        );
        assert_eq!(
            admission_cells(2000, Some(0), &p, 4096),
            2001 + 256,
            "a burst with zero max_tokens falls back to gen_reserve"
        );
        assert_eq!(
            admission_cells(2000, None, &p, 4096),
            2001 + 256,
            "a burst without max_tokens uses the configured reserve"
        );
        let p = policy(true, false);
        assert_eq!(admission_cells(10, Some(500), &p, 4096), 11);
    }

    #[test]
    fn stream_max_caps_a_single_request() -> Result<(), Box<dyn std::error::Error>> {
        let mut p = policy(true, true);
        p.stream_max = 100;
        let avail = Mutex::new(Some(u64::MAX));
        let committed = Mutex::new(0_usize);
        let err = check_and_commit(
            GrowthCheck {
                policy: &p,
                mem_probe: &probe(&avail),
                bytes_per_cell: BYTES,
                slot_n_ctx: 1000,
                cur_cells: *committed
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()),
                need: 101,
                other_floor_deficit_bytes: 0,
                valve: None,
            },
            &mut |t| {
                *committed
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = t;
                Ok(())
            },
        )
        .err()
        .ok_or("stream cap refuses")?;
        assert!(unavailable_message(&err).is_some());
        assert_eq!(
            *committed
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
            0,
            "nothing was committed"
        );
        Ok(())
    }

    #[test]
    fn growth_below_the_committed_span_needs_no_commit() -> Result<(), Box<dyn std::error::Error>> {
        let p = policy(true, false);
        let avail = Mutex::new(None);
        let committed = Mutex::new(512_usize);
        let plan = check_and_commit(
            GrowthCheck {
                policy: &p,
                mem_probe: &probe(&avail),
                bytes_per_cell: BYTES,
                slot_n_ctx: 1000,
                cur_cells: *committed
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()),
                need: 255,
                other_floor_deficit_bytes: 0,
                valve: None,
            },
            &mut |_| Err("commit must not run".to_owned()),
        )
        .map_err(|err| format!("commit must not run: {err}"))?;
        assert_eq!(plan.target_cells, 512);
        assert_eq!(plan.need, 255);
        Ok(())
    }

    #[test]
    fn refuse_without_floor_refuses_when_mem_available_is_short()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut p = policy(true, true);
        p.floor_bytes = 1024;
        // target_cells(512, 0, 1000) = 768 cells -> grow = 768 * 8 = 6144 B;
        // required = 6144 + 1024 = 7168 B. Pick `avail = 6656` strictly between `grow`
        // and `grow + floor_bytes` so ignoring `floor_bytes` wrongly permits the growth.
        let avail = Mutex::new(Some(6656_u64));
        let _committed = Mutex::new(0_usize);
        let err = check_and_commit(
            GrowthCheck {
                policy: &p,
                mem_probe: &probe(&avail),
                bytes_per_cell: BYTES,
                slot_n_ctx: 1000,
                cur_cells: 0,
                need: 512,
                other_floor_deficit_bytes: 0,
                valve: None,
            },
            &mut |_| Ok(()),
        )
        .err()
        .ok_or("short MemAvailable refuses")?;
        assert!(
            err.contains("growth to 512 cells refused"),
            "unexpected message: {err}"
        );

        // Enough available memory grows.
        *avail
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(8192);
        let plan = check_and_commit(
            GrowthCheck {
                policy: &p,
                mem_probe: &probe(&avail),
                bytes_per_cell: BYTES,
                slot_n_ctx: 1000,
                cur_cells: 0,
                need: 512,
                other_floor_deficit_bytes: 0,
                valve: None,
            },
            &mut |_| Ok(()),
        )
        .map_err(|err| format!("fits: {err}"))?;
        assert_eq!(plan.target_cells, target_cells(512, 0, 1000));
        Ok(())
    }

    #[test]
    fn floor_mode_never_refuses_growth_within_the_floor() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut p = policy(true, true);
        p.floor_cells = 512;
        p.floor_bytes = 1 << 30;
        let avail = Mutex::new(Some(0_u64));
        let committed = Mutex::new(0_usize);
        let plan = check_and_commit(
            GrowthCheck {
                policy: &p,
                mem_probe: &probe(&avail),
                bytes_per_cell: BYTES,
                slot_n_ctx: 4096,
                cur_cells: 0,
                need: 512,
                other_floor_deficit_bytes: 0,
                valve: None,
            },
            &mut |t| {
                *committed
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = t;
                Ok(())
            },
        )
        .map_err(|err| format!("floor growth never consults MemAvailable: {err}"))?;
        assert_eq!(plan.target_cells, target_cells(512, 0, 4096));
        Ok(())
    }

    #[test]
    fn floor_mode_burst_accounts_for_other_slots_deficits() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut p = policy(true, true);
        p.floor_cells = 512;
        p.floor_bytes = 1024;
        p.margin = 0;
        // target_cells(1024, 0, 4096) = 1280 cells -> grow = 1280 * 8 = 10240 B.
        // Without `other_floor_deficit_bytes` (4096 B), `grow + floor_bytes = 11264 B`;
        // with it, `required = 15360 B`. Pick `avail = 13312` strictly in between so
        // zeroing `other_floor_deficit_bytes` wrongly permits the burst.
        let avail = Mutex::new(Some(13312_u64));
        let err = check_and_commit(
            GrowthCheck {
                policy: &p,
                mem_probe: &probe(&avail),
                bytes_per_cell: BYTES,
                slot_n_ctx: 4096,
                cur_cells: 0,
                need: 1024,
                other_floor_deficit_bytes: 4096,
                valve: None,
            },
            &mut |_| Ok(()),
        )
        .err()
        .ok_or("burst that cannot cover other floors refuses")?;
        assert!(err.contains("burst to 1024 cells refused"), "{err}");

        // With the other slot's floor already committed, only burst + floor must fit:
        // burst = 1280 cells * 8 B = 10240 B, floor 1024 B.
        *avail
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(10240 + 1024);
        let plan = check_and_commit(
            GrowthCheck {
                policy: &p,
                mem_probe: &probe(&avail),
                bytes_per_cell: BYTES,
                slot_n_ctx: 4096,
                cur_cells: 0,
                need: 1024,
                other_floor_deficit_bytes: 0,
                valve: None,
            },
            &mut |_| Ok(()),
        )
        .map_err(|err| format!("fits exactly: {err}"))?;
        assert_eq!(plan.target_cells, target_cells(1024, 0, 4096));
        Ok(())
    }

    #[test]
    fn commit_failure_refuses_and_reports_the_error() -> Result<(), Box<dyn std::error::Error>> {
        let p = policy(true, false);
        let avail = Mutex::new(None);
        let err = check_and_commit(
            GrowthCheck {
                policy: &p,
                mem_probe: &probe(&avail),
                bytes_per_cell: BYTES,
                slot_n_ctx: 1000,
                cur_cells: 0,
                need: 512,
                other_floor_deficit_bytes: 0,
                valve: None,
            },
            &mut |_| Err("kernel said no".to_owned()),
        )
        .err()
        .ok_or("commit failure refuses")?;
        assert!(err.contains("failed to commit"), "{err}");
        assert!(err.contains("kernel said no"), "{err}");
        Ok(())
    }

    #[test]
    fn refusals_carry_the_unavailable_prefix() {
        let err = refusal("boom");
        assert_eq!(unavailable_message(&err), Some("boom"));
        assert_eq!(unavailable_message("engine died"), None);
    }

    /// A scripted valve over the test's simulated `MemAvailable`: `make_room` releases down
    /// to the reserve, and the release raises the same reading the probe answers — the way
    /// the real valve's page drops raise the host's `MemAvailable`.
    struct FakeValve {
        inner: std::sync::Mutex<FakeValveInner>,
    }

    struct FakeValveInner {
        reserve: u64,
        releasable: u64,
        /// The shared simulated `MemAvailable`, updated in place so the probe sees the
        /// release.
        avail: std::sync::Arc<std::sync::Mutex<Option<u64>>>,
        make_rooms: Vec<u64>,
    }

    impl FakeValve {
        fn new(
            avail: &std::sync::Arc<std::sync::Mutex<Option<u64>>>,
            reserve: u64,
            releasable: u64,
        ) -> Self {
            Self {
                inner: std::sync::Mutex::new(FakeValveInner {
                    reserve,
                    releasable,
                    avail: std::sync::Arc::clone(avail),
                    make_rooms: Vec::new(),
                }),
            }
        }
    }

    impl crate::engine::ElasticMemoryValve for FakeValve {
        fn releasable_bytes(&self) -> u64 {
            self.inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .releasable
        }

        fn valve_reserve_bytes(&self) -> u64 {
            self.inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .reserve
        }

        fn make_room(&self, bytes: u64) {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            inner.make_rooms.push(bytes);
            let want = inner.reserve.saturating_add(bytes);
            let releasable = inner.releasable;
            let avail_slot = std::sync::Arc::clone(&inner.avail);
            let mut avail = avail_slot
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(avail) = avail.as_mut()
                && *avail < want
            {
                let freed = (want - *avail).min(releasable);
                inner.releasable -= freed;
                *avail += freed;
            }
        }
    }

    /// The shared simulated `MemAvailable` the probe and the valve both see.
    fn shared_avail(start: Option<u64>) -> std::sync::Arc<std::sync::Mutex<Option<u64>>> {
        std::sync::Arc::new(std::sync::Mutex::new(start))
    }

    fn shared_probe(
        avail: &std::sync::Arc<std::sync::Mutex<Option<u64>>>,
    ) -> impl Fn() -> Option<u64> + Send + Sync + '_ {
        move || {
            *avail
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
        }
    }

    #[test]
    fn a_burst_succeeds_when_mem_available_plus_the_releasable_covers_it()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut p = policy(true, true);
        p.floor_cells = 512;
        p.margin = 0;
        // Burst to 1280 cells: grow = 1280 * 8 = 10240 B. required = 10240 + valve's
        // reserve (1000) + floor (0) = 11240. The probe reads 8000 alone and would refuse;
        // with the bank's 4000 releasable bytes the burst fits.
        let avail = shared_avail(Some(8000));
        let valve = FakeValve::new(&avail, 1000, 4000);
        let committed = std::cell::Cell::new(0_usize);
        let plan = check_and_commit(
            GrowthCheck {
                policy: &p,
                mem_probe: &shared_probe(&avail),
                valve: Some(&valve),
                bytes_per_cell: BYTES,
                slot_n_ctx: 4096,
                cur_cells: 0,
                need: 1024,
                other_floor_deficit_bytes: 0,
            },
            &mut |t| {
                committed.set(t);
                Ok(())
            },
        )
        .map_err(|err| format!("the releasable covers the gap: {err}"))?;
        assert_eq!(plan.target_cells, target_cells(1024, 0, 4096));
        assert_eq!(committed.get(), target_cells(1024, 0, 4096));
        // The bank released down to its reserve before the commit, and the probe saw the
        // freed bytes.
        let inner = valve
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(inner.make_rooms, [10240]);
        assert_eq!(
            *avail
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
            Some(11_240)
        );
        Ok(())
    }

    #[test]
    fn a_burst_refuses_when_the_bank_cannot_cover_the_gap() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut p = policy(true, true);
        p.floor_cells = 512;
        p.margin = 0;
        // The same burst, but the bank holds 1000 releasable bytes: 8000 + 1000 < 11240.
        let avail = shared_avail(Some(8000));
        let valve = FakeValve::new(&avail, 1000, 1000);
        let committed = std::cell::Cell::new(0_usize);
        let err = check_and_commit(
            GrowthCheck {
                policy: &p,
                mem_probe: &shared_probe(&avail),
                valve: Some(&valve),
                bytes_per_cell: BYTES,
                slot_n_ctx: 4096,
                cur_cells: 0,
                need: 1024,
                other_floor_deficit_bytes: 0,
            },
            &mut |t| {
                committed.set(t);
                Ok(())
            },
        )
        .err()
        .ok_or("the burst refuses")?;
        assert!(
            unavailable_message(&err).is_some(),
            "a refusal streams as a 503: {err}"
        );
        assert_eq!(committed.get(), 0, "nothing was committed");
        let inner = valve
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert!(
            inner.make_rooms.is_empty(),
            "a refused burst releases nothing: {:?}",
            inner.make_rooms
        );
        Ok(())
    }

    #[test]
    fn without_a_floor_the_valve_releases_before_the_probe_is_read()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut p = policy(true, true);
        p.floor_cells = 0;
        p.floor_bytes = 0;
        // Grow 6144 B past a probe of 2000 B: the valve's 5000 releasable bytes raise the
        // reading to 7000, and the growth fits after the release.
        let avail = shared_avail(Some(2000));
        let valve = FakeValve::new(&avail, 1000, 5000);
        let plan = check_and_commit(
            GrowthCheck {
                policy: &p,
                mem_probe: &shared_probe(&avail),
                valve: Some(&valve),
                bytes_per_cell: BYTES,
                slot_n_ctx: 1000,
                cur_cells: 0,
                need: 512,
                other_floor_deficit_bytes: 0,
            },
            &mut |_| Ok(()),
        )
        .map_err(|err| format!("the release made it fit: {err}"))?;
        assert_eq!(plan.target_cells, target_cells(512, 0, 1000));
        // A valve with nothing left to release leaves the short reading, and the growth
        // refuses.
        let short = shared_avail(Some(2000));
        let empty = FakeValve::new(&short, 1000, 0);
        let err = check_and_commit(
            GrowthCheck {
                policy: &p,
                mem_probe: &shared_probe(&short),
                valve: Some(&empty),
                bytes_per_cell: BYTES,
                slot_n_ctx: 1000,
                cur_cells: 0,
                need: 512,
                other_floor_deficit_bytes: 0,
            },
            &mut |_| Ok(()),
        )
        .err()
        .ok_or("a short reading with nothing releasable refuses")?;
        assert!(unavailable_message(&err).is_some(), "{err}");
        Ok(())
    }

    #[test]
    fn a_failed_commit_retries_through_the_valve() -> Result<(), Box<dyn std::error::Error>> {
        let p = policy(true, false);
        let avail = shared_avail(Some(0));
        let valve = FakeValve::new(&avail, 0, 0);
        let attempts = std::cell::Cell::new(0_usize);
        let grow = u64::try_from(target_cells(512, 0, 1000))?.saturating_mul(BYTES as u64);
        let plan = check_and_commit(
            GrowthCheck {
                policy: &p,
                mem_probe: &shared_probe(&avail),
                valve: Some(&valve),
                bytes_per_cell: BYTES,
                slot_n_ctx: 1000,
                cur_cells: 0,
                need: 512,
                other_floor_deficit_bytes: 0,
            },
            &mut |_t| {
                let n = attempts.get();
                attempts.set(n + 1);
                if n < 2 {
                    Err("the device is out of memory".to_owned())
                } else {
                    Ok(())
                }
            },
        )
        .map_err(|err| format!("the third attempt commits: {err}"))?;
        assert_eq!(attempts.get(), 3);
        // Each retry asks the valve for the whole delta again plus a GiB of headroom.
        let inner = valve
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let retry_ask = grow.saturating_mul(2).saturating_add(1 << 30);
        assert_eq!(inner.make_rooms, [grow, retry_ask, retry_ask]);
        assert_eq!(plan.target_cells, target_cells(512, 0, 1000));
        Ok(())
    }

    #[test]
    fn growth_without_refuse_still_asks_the_valve() -> Result<(), Box<dyn std::error::Error>> {
        let p = policy(true, false);
        let avail = shared_avail(Some(0));
        let valve = FakeValve::new(&avail, 0, 0);
        let grow = u64::try_from(target_cells(512, 0, 1000))?.saturating_mul(BYTES as u64);
        check_and_commit(
            GrowthCheck {
                policy: &p,
                mem_probe: &shared_probe(&avail),
                valve: Some(&valve),
                bytes_per_cell: BYTES,
                slot_n_ctx: 1000,
                cur_cells: 0,
                need: 512,
                other_floor_deficit_bytes: 0,
            },
            &mut |_| Ok(()),
        )
        .map_err(|err| format!("no admission control, no refusal: {err}"))?;
        let inner = valve
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(inner.make_rooms, [grow]);
        Ok(())
    }

    #[test]
    fn growth_inside_the_guaranteed_floor_still_asks_the_valve()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut p = policy(true, true);
        p.floor_cells = 512;
        p.floor_bytes = 4096;
        // Available memory is zero (a burst past 512 cells would be refused), so growth to
        // 256 cells is admitted via the guaranteed floor branch — and must still ask the
        // valve to `make_room(grow_bytes)` before committing pages.
        let avail = shared_avail(Some(0));
        let valve = FakeValve::new(&avail, 1024, 0);
        let grow = u64::try_from(target_cells(256, 0, 1000))?.saturating_mul(BYTES as u64);
        let plan = check_and_commit(
            GrowthCheck {
                policy: &p,
                mem_probe: &shared_probe(&avail),
                valve: Some(&valve),
                bytes_per_cell: BYTES,
                slot_n_ctx: 1000,
                cur_cells: 0,
                need: 256,
                other_floor_deficit_bytes: 8192,
            },
            &mut |_| Ok(()),
        )
        .map_err(|err| format!("floor growth never refuses on low MemAvailable: {err}"))?;
        assert_eq!(plan.target_cells, target_cells(256, 0, 1000));
        let inner = valve
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(
            inner.make_rooms,
            [grow],
            "floor growth must ask the memory valve for room before committing"
        );
        Ok(())
    }
}
