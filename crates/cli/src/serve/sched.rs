//! Slot scheduling decisions for `fwe serve`, as pure functions over slot state.
//!
//! [`ClientClasses`] rank API keys into priority classes. [`reserve_defers`] keeps the last free
//! slots for the top class. [`select`] picks the slot a request runs in: the slot it asks for,
//! the one whose resident prompt is most similar to the request's, or the smallest free slot that
//! fits, with the prefix of a conversation that outgrew its slot copied to the destination. The
//! prompt-turn order and [`ShareAccounts`] decide when a prompt piece may run while another class
//! generates. The admission loop owns the wait list and applies these decisions; nothing here
//! blocks, queues or touches the engine.
//!
//! A slot is described by [`SlotInfo`], a snapshot the caller builds from its live state.
//!
//! Share accounting, field by field against the fork (`tools/server/server-context.cpp`): every
//! place the fork reads or writes each account, its condition, and the Rust counterpart. A row
//! without a counterpart is a bug or a declared delta; the one delta is marked.
//!
//! | Fork field | Fork site (condition) | Rust counterpart |
//! |---|---|---|
//! | `pp_hi_last` | `pp_regime` :4209: `hi != pp_hi_last` zeroes every account | `ShareAccounts::regime` |
//! | `pp_t_pp_us` | `pp_step` :4304: a piece ran and `pp_contends(prio, hi)` | `record_step` `Some(prio)` arm |
//! | | decode side :4463: the step's own prompt ubatch contends with `hi_gen` | same arm |
//! | | decode side :4474: a joint decode step, `others` | same arm, joint branch |
//! | | zeroed: `pp_regime` :4212; reset :4456: `hi_gen != INT_MIN && !pp_lower_prompt(hi_gen) && !pp_pended` | `regime`; `record_step` reset |
//! | | read: `pp_budget_ok` :4268, the share ratio | `under_share` |
//! | `pp_t_dec_us` | decode side :4475: joint step, `dt - others`; :4482: a decode step | `record_step` `None` arm |
//! | | zeroed/read: as `pp_t_pp_us` | same |
//! | `pp_lo_pp_us` | `pp_step` :4306: a piece with `prio < hi` | `record_step` `Some` arm, `prio < hi` |
//! | | decode side :4465: the step's own prompt with `prio < hi_gen` | same arm |
//! | | zeroed: `pp_regime`; `pp_lower_prompt_turn` :4248 (no lower class generating); decode side :4479 (joint step, no lower-class prompt) | `regime`; `lower_prompt_turn`; `record_step` joint else |
//! | | read: `pp_lower_prompt_turn` :4251, the ratio | `lower_prompt_turn` |
//! | `pp_lo_dec_us` | decode side :4477: a joint step when `pp_lower_class_prompt(hi_gen)` | `record_step` joint, `lower_class_prompt` branch |
//! | | zeroed/read: as `pp_lo_pp_us` | same |
//! | `pp_solo_us` | decode side :4484: a decode step of the top class alone (`!pp_step_lower`), moving average | `record_step` `None` solo branch |
//! | | zeroed: `pp_regime` :4214 | `regime` |
//! | | read: joint split :4473, joint pre-condition :4468, join gate :4836 | `record_step` joint; `lower_decode_may_join` |
//! | taskless piece | `pp_step` :4289-4290: a piece whose task is gone runs with priority `INT_MAX` and `must = true`; `pp_contends(INT_MAX, hi)` is false, so it is never accounted and never resets | `StepRecord::leftover`, `record_step` early return |
//!
//! Delta: the fork takes `hi` for a `pp_step` piece *after* the piece ran (:4300); here
//! `record_step` uses the snapshot the admission decision used (before the step). They differ
//! only when a cancellation during `yield_to_queue` changes the top class, by one piece.

#![expect(
    dead_code,
    reason = "no caller until the admission loop consumes the decisions"
)]

use std::collections::HashMap;

/// Priority of a client's class; higher preempts lower. Clients without a class have 0.
pub(super) type ClassPriority = i32;

/// One entry of the client class table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ClientClass {
    pub(super) priority: ClassPriority,
    pub(super) name: String,
}

/// Client classes: an API key ranks the requests sent with it. Without classes every client has
/// priority 0.
#[derive(Debug, Clone, Default)]
pub(super) struct ClientClasses {
    by_key: HashMap<String, ClientClass>,
    top: ClassPriority,
}

impl ClientClasses {
    /// Parses the class table: one entry per line, `key priority [name]`, `#` starts a comment.
    /// The top class is the highest priority read, or 0 for an empty table.
    pub(super) fn parse(text: &str) -> Result<Self, String> {
        let mut by_key: HashMap<String, ClientClass> = HashMap::new();
        let mut top: Option<ClassPriority> = None;
        for line in text.lines() {
            let line = match line.split_once('#') {
                Some((head, _)) => head,
                None => line,
            };
            let mut fields = line.split_whitespace();
            let Some(key) = fields.next() else {
                continue;
            };
            let Some(priority) = fields.next().and_then(|p| p.parse::<i32>().ok()) else {
                return Err("a class line has a key but no priority".to_owned());
            };
            let name = fields
                .next()
                .map_or_else(|| format!("class{priority}"), str::to_owned);
            top = Some(match top {
                Some(t) => t.max(priority),
                None => priority,
            });
            by_key.insert(key.to_owned(), ClientClass { priority, name });
        }
        Ok(Self {
            by_key,
            top: top.unwrap_or(0),
        })
    }

    pub(super) fn enabled(&self) -> bool {
        !self.by_key.is_empty()
    }

    /// The highest priority any class has.
    pub(super) fn top(&self) -> ClassPriority {
        self.top
    }

    /// The priority of the client authenticated by `api_key`, 0 for an unknown key.
    pub(super) fn priority(&self, api_key: Option<&str>) -> ClassPriority {
        api_key
            .and_then(|key| self.by_key.get(key))
            .map_or(0, |c| c.priority)
    }
}

/// The last `reserve` free slots stay for the top client class, so its request joins the running
/// batch at the next step instead of waiting for a slot. True when a task of `task_priority` must
/// not take a free slot. A task that asked for a slot by id is never held: it waits for that slot
/// either way.
pub(super) fn reserve_defers(
    id_slot: Option<usize>,
    n_free: usize,
    reserve: usize,
    task_priority: ClassPriority,
    classes: &ClientClasses,
) -> bool {
    id_slot.is_none()
        && reserve > 0
        && classes.enabled()
        && task_priority < classes.top()
        && n_free <= reserve
}

/// Whether a slot holding a conversation of a class at least `classes.top()` stays free for the
/// top class when a task of `task_priority` below it is being placed. The slot must hold tokens
/// of that conversation; an empty slot serves anyone.
fn keeps_for_top(
    classes: &ClientClasses,
    task_priority: ClassPriority,
    slot: &SlotInfo<'_>,
) -> bool {
    classes.enabled()
        && task_priority < classes.top()
        && slot.last_priority >= classes.top()
        && !slot.prompt_tokens.is_empty()
}

/// How a slot is occupied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum SlotRun {
    /// No request.
    #[default]
    Idle,
    /// A request is admitted; its prompt has not started.
    PromptQueued,
    /// The prompt is mid-prefill.
    PromptRunning,
    /// The answer is decoding.
    Generating,
}

/// What the scheduler knows about one slot at a decision point.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SlotInfo<'a> {
    pub(super) id: usize,
    pub(super) run: SlotRun,
    /// A prompt piece is queued to run next.
    pub(super) piece_pending: bool,
    /// Monotonic recency tick: larger is more recent.
    pub(super) t_last_used: u64,
    /// Tokens resident from the conversation this slot holds.
    pub(super) prompt_tokens: &'a [u32],
    /// Prompt tokens of the request in flight (0 when idle).
    pub(super) task_tokens: usize,
    /// Class of the request in flight. Meaningful only while the slot has a task: an idle
    /// slot's pending piece is a released request's leftover, and the fork gives a taskless
    /// piece priority `INT_MAX` (it runs at once and is never accounted).
    pub(super) task_priority: ClassPriority,
    /// Admission order of the request in flight (ties between prompt turns).
    pub(super) task_seq: u64,
    /// Prompt pieces this slot has waited for since its request was admitted.
    pub(super) prompt_turn: u64,
    /// Class of the conversation this slot last served.
    pub(super) last_priority: ClassPriority,
    /// The slot's own context size (`--ctx-per-slot`).
    pub(super) n_ctx: usize,
}

impl SlotInfo<'_> {
    /// Whether the slot is busy: a request occupies it, or a prompt piece is still pending in it.
    /// The fork marks a slot busy the same way (`get_slot_infos`): `release` sets an idle slot's
    /// state but leaves a pending piece in place, so a request cancelled mid-piece leaves the
    /// slot unavailable until its piece has run.
    pub(super) fn is_busy(&self) -> bool {
        self.run != SlotRun::Idle || self.piece_pending
    }

    /// Prompt tokens the request in flight still has to read. Before the prompt has started the
    /// part already resident is not known yet, so this is the whole prompt then.
    pub(super) fn prompt_left(&self) -> usize {
        if self.run == SlotRun::PromptQueued {
            self.task_tokens
        } else {
            self.task_tokens.saturating_sub(self.prompt_tokens.len())
        }
    }
}

/// Context a request needs: its prompt and what it generates (its token limit when positive, else
/// the headroom). Saturating: a token limit cannot make the need overflow past what any slot
/// holds.
pub(super) fn n_ctx_need(n_tokens: usize, n_predict: Option<usize>, headroom: usize) -> usize {
    n_tokens.saturating_add(n_predict.filter(|&n| n > 0).unwrap_or(headroom))
}

/// A slot fits a request that needs `n_need` tokens; the largest slots always do, so that a
/// request larger than every slot still gets one (and fails there as it would without
/// `--ctx-per-slot`), and so that equal slots never filter anything.
fn slot_fits(slots: &[SlotInfo<'_>], slot: &SlotInfo<'_>, n_need: usize) -> bool {
    let n_ctx_max = slots.iter().map(|s| s.n_ctx).max().unwrap_or(0);
    slot.n_ctx >= n_need || slot.n_ctx == n_ctx_max
}

/// Idle slots that lose the least by being reused: among the slots that fit `n_need` (the largest
/// ones when none does), the slots kept for the top client class last, then the smallest first,
/// then empty slots first, then the least recently used ones. At most `n_needed` ids, smallest
/// first.
pub(super) fn free_slots(
    slots: &[SlotInfo<'_>],
    n_needed: usize,
    exclude_id: Option<usize>,
    n_need: usize,
    classes: &ClientClasses,
    task_priority: ClassPriority,
) -> Vec<usize> {
    let mut free: Vec<&SlotInfo<'_>> = slots
        .iter()
        .filter(|s| !s.is_busy() && Some(s.id) != exclude_id && slot_fits(slots, s, n_need))
        .collect();
    free.sort_by(|a, b| {
        (
            keeps_for_top(classes, task_priority, a),
            a.n_ctx,
            !a.prompt_tokens.is_empty(),
            a.t_last_used,
        )
            .cmp(&(
                keeps_for_top(classes, task_priority, b),
                b.n_ctx,
                !b.prompt_tokens.is_empty(),
                b.t_last_used,
            ))
    });
    free.into_iter().take(n_needed).map(|s| s.id).collect()
}

/// Length of the longest common prefix of `a` and `b`.
fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// A request the scheduler places.
pub(super) struct TaskFit<'a> {
    /// Slot the client asked for, if any.
    pub(super) id_slot: Option<usize>,
    pub(super) prompt_tokens: &'a [u32],
    /// Token limit of the request. The caller resolves the server's default before calling (the
    /// fork's `params.n_predict` arrives resolved the same way); `None` means no limit was set
    /// anywhere, and [`n_ctx_need`] falls back to the headroom.
    pub(super) n_predict: Option<usize>,
}

/// Where a placed request runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SlotPlan {
    pub(super) id_slot: usize,
    /// A free slot too small for the request that holds its prefix: its state is copied to
    /// `id_slot` first.
    pub(super) id_slot_src: Option<usize>,
}

/// What [`select`] decided for one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SlotChoice {
    /// Run in the planned slot.
    Run(SlotPlan),
    /// The slot the client asked for is busy; wait for it.
    RequestedBusy(usize),
    /// No slot is available; wait.
    Wait,
}

/// Decides which slot runs `task`, without applying anything.
///
/// The slot the client asked for wins. Otherwise the slot whose resident prompt shares the most
/// with the request (at least `slot_prompt_similarity` of the request's length) keeps its state;
/// a slot too small for the request can still hand its prefix to the slot that is picked. Without
/// a similar slot, the smallest free slot that fits takes the request: empty slots first, then
/// the least recently used ones.
pub(super) fn select(
    slots: &[SlotInfo<'_>],
    task: &TaskFit<'_>,
    similarity: f32,
    headroom: usize,
    classes: &ClientClasses,
    task_priority: ClassPriority,
) -> SlotChoice {
    let n_need = n_ctx_need(task.prompt_tokens.len(), task.n_predict, headroom);

    if let Some(slot) = task
        .id_slot
        .and_then(|requested| slots.iter().find(|s| s.id == requested % slots.len()))
    {
        return if slot.is_busy() {
            SlotChoice::RequestedBusy(slot.id)
        } else {
            SlotChoice::Run(SlotPlan {
                id_slot: slot.id,
                id_slot_src: None,
            })
        };
    }

    // The slot that shares the most of its prompt with the request, and the free slot too small
    // for the request that holds the most of it.
    let mut best: Option<(usize, f32)> = None;
    let mut best_src: Option<(usize, f32)> = None;

    if similarity != 0.0 && !task.prompt_tokens.is_empty() {
        for (i, slot) in slots.iter().enumerate() {
            if task.id_slot.is_some_and(|requested| slot.id != requested) {
                continue;
            }
            if !slot.is_busy() && !slot.prompt_tokens.is_empty() {
                let lcp = common_prefix_len(slot.prompt_tokens, task.prompt_tokens);
                let sim = lcp as f32 / task.prompt_tokens.len() as f32;
                if task.id_slot.is_none() && !slot_fits(slots, slot, n_need) {
                    if sim > best_src.map_or(0.0, |(_, s)| s) && sim > similarity {
                        best_src = Some((i, sim));
                    }
                } else if sim > best.map_or(0.0, |(_, s)| s) && sim > similarity {
                    best = Some((i, sim));
                }
            }
        }
    }

    if let Some((i, _)) = best {
        // A slot that fits holds the prefix; nothing to move.
        return SlotChoice::Run(SlotPlan {
            id_slot: slots[i].id,
            id_slot_src: None,
        });
    }

    match free_slots(slots, 1, None, n_need, classes, task_priority).first() {
        Some(&id) => SlotChoice::Run(SlotPlan {
            id_slot: id,
            id_slot_src: best_src.map(|(i, _)| slots[i].id),
        }),
        None => SlotChoice::Wait,
    }
}

/// A generating conversation whose next token no longer fits its slot.
pub(super) fn outgrows_slot(slot: &SlotInfo<'_>) -> bool {
    slot.run == SlotRun::Generating && slot.prompt_tokens.len() + 1 >= slot.n_ctx
}

/// The smallest larger free slot a generating conversation can move to, or `None`.
///
/// The move takes a free slot as a new request would: not one of the slots
/// [`reserve_defers`] keeps for the top client class, and a slot holding a top-class
/// conversation only when no other larger slot is free.
pub(super) fn larger_free_slot(
    slots: &[SlotInfo<'_>],
    current_id: usize,
    reserve: usize,
    classes: &ClientClasses,
) -> Option<usize> {
    let slot = slots.iter().find(|s| s.id == current_id)?;
    if slot.run != SlotRun::Generating || slot.piece_pending {
        return None;
    }
    let n_free = slots.iter().filter(|s| s.run == SlotRun::Idle).count();
    if reserve_defers(None, n_free, reserve, slot.task_priority, classes) {
        return None;
    }
    let mut best: Option<&SlotInfo<'_>> = None;
    for other in slots {
        if other.is_busy() || other.n_ctx <= slot.n_ctx {
            continue;
        }
        let keep_other = keeps_for_top(classes, slot.task_priority, other);
        best = Some(match best {
            None => other,
            Some(res) => {
                let keep_res = keeps_for_top(classes, slot.task_priority, res);
                if keep_other != keep_res {
                    if keep_other { res } else { other }
                } else if other.n_ctx < res.n_ctx
                    || (other.n_ctx == res.n_ctx && other.t_last_used < res.t_last_used)
                {
                    other
                } else {
                    res
                }
            }
        });
    }
    best.map(|s| s.id)
}

/// How much of the engine's time prompt pieces may take while another class generates. Build with
/// [`ShareLimits::new`]; the fields are private so a limit outside the accepted range cannot be
/// constructed. Unlike the reference server, which clamps a share into 0.01..=0.9, `new` rejects
/// one: the caller sees the mistake instead of a silently different share.
#[derive(Debug, Clone, Copy)]
pub(super) struct ShareLimits {
    /// Share against a higher generating class.
    share: f64,
    /// Share against a generating class of the same class; 0.0 holds the prompt until that
    /// class's answers are done.
    share_same: f64,
    /// A prompt with at most this many tokens left is not held to `share_same`.
    same_free: usize,
    /// Lower classes' decode steps also stay within the share while a higher class generates.
    decode_share: bool,
}

impl ShareLimits {
    /// `share` and a non-zero `share_same` must be in 0.01..=0.9; `share_same` of 0.0 or less
    /// turns the same-class share off.
    pub(super) fn new(
        share: f64,
        share_same: f64,
        same_free: usize,
        decode_share: bool,
    ) -> Result<Self, String> {
        let bounded = |v: f64, what: &str| {
            if (0.01..=0.9).contains(&v) {
                Ok(v)
            } else {
                Err(format!("{what} must be in 0.01..=0.9, got {v}"))
            }
        };
        Ok(Self {
            share: bounded(share, "prefill share")?,
            share_same: if share_same <= 0.0 {
                0.0
            } else {
                bounded(share_same, "same-class prefill share")?
            },
            same_free,
            decode_share,
        })
    }
}

/// Time accounts of one contention regime: what prompt pieces and decode steps used while the
/// top class generates. The regime resets when the top generating class changes, so a share
/// never piles up across regimes. [`ShareAccounts::record_step`] is the one way time enters.
#[derive(Debug, Default)]
pub(super) struct ShareAccounts {
    hi_last: Option<ClassPriority>,
    /// Time prompt pieces spent while contending.
    prompt_us: u64,
    /// Time decode steps spent while contending.
    decode_us: u64,
    /// Moving average of a decode step of the top class alone; the yardstick for how much of a
    /// joint step is the other classes' time.
    solo_us: f64,
    /// The lower classes' part of the prompt time.
    lower_prompt_us: u64,
    /// The lower classes' part of the decode time.
    lower_decode_us: u64,
}

/// One engine step, as [`ShareAccounts::record_step`] accounts it.
pub(super) struct StepRecord {
    /// Wall time of the step.
    pub(super) dt_us: u64,
    /// The step ran a prompt piece of this class (`None`: it was a decode step).
    pub(super) piece: Option<ClassPriority>,
    /// The step split a prompt ubatch into pieces.
    pub(super) pended: bool,
    /// The step continued a prompt ubatch that was split earlier (a `pp_step` piece).
    pub(super) resumed: bool,
    /// The step ran a leftover piece: its request was released while its prompt ubatch was
    /// pending, so it has no task and no class (the caller records `piece: None`). The fork
    /// runs such a piece at once, never accounts it and never resets on it.
    pub(super) leftover: bool,
    /// The decode step carried lower-class sequences next to a higher class's.
    pub(super) joint_lower: bool,
    /// Lower-class sequences and all sequences of the decode step (for the joint-step split).
    pub(super) n_lower: u32,
    pub(super) n_all: u32,
}

impl ShareAccounts {
    /// Starts the accounts over when `hi` differs from the regime's class.
    fn regime(&mut self, hi: Option<ClassPriority>) {
        if self.hi_last != hi {
            *self = Self {
                hi_last: hi,
                ..Self::default()
            };
        }
    }

    /// Accounts one engine step against the classes it shared the engine with. The regime
    /// restarts when the top generating class changes; with nothing contending the accounts
    /// start from zero, so a class decoding alone never earns a debt for the prompts that
    /// follow it.
    ///
    /// `slots` is the state *before* the step — the same snapshot the admission decision used —
    /// not the state after it. The reset applies to any step that is not itself contention: a
    /// step that split a prompt ubatch (`pended`), a continuation piece of one (`resumed`), and
    /// a leftover piece (`leftover`) are accounted — or dropped, for a leftover — without a
    /// reset; a whole prompt ubatch that shares nothing with the generating class also resets.
    pub(super) fn record_step(
        &mut self,
        slots: &[SlotInfo<'_>],
        limits: &ShareLimits,
        step: StepRecord,
    ) {
        let hi = top_generating(slots);
        self.regime(hi);
        if step.leftover {
            return;
        }
        let Some(hi) = hi else {
            return;
        };
        let contends = |prio: ClassPriority| prio < hi || (prio == hi && limits.share_same > 0.0);
        if !step.pended && !step.resumed && !lower_prompt_waiting(slots, limits, hi) {
            self.prompt_us = 0;
            self.decode_us = 0;
            return;
        }
        match step.piece {
            Some(prio) if contends(prio) => {
                self.prompt_us += step.dt_us;
                if prio < hi {
                    self.lower_prompt_us += step.dt_us;
                }
            }
            None => {
                if step.joint_lower && self.solo_us > 0.0 {
                    // a joint step: what it took beyond the higher class's own step is the
                    // others' time (at least half their sequences' part of it, so an
                    // overestimated solo step cannot let them join for free)
                    let sequences = if step.n_all > 0 {
                        step.dt_us * u64::from(step.n_lower) / (2 * u64::from(step.n_all))
                    } else {
                        0
                    };
                    let beyond = step.dt_us as i64 - self.solo_us as i64;
                    let others = sequences.max(beyond.max(0) as u64).min(step.dt_us);
                    self.prompt_us += others;
                    self.decode_us += step.dt_us - others;
                    if lower_class_prompt(slots, hi) {
                        self.lower_decode_us += others;
                    } else {
                        self.lower_prompt_us = 0;
                        self.lower_decode_us = 0;
                    }
                } else {
                    self.decode_us += step.dt_us;
                    if !step.joint_lower {
                        self.solo_us = if self.solo_us > 0.0 {
                            0.9 * self.solo_us + 0.1 * step.dt_us as f64
                        } else {
                            step.dt_us as f64
                        };
                    }
                }
            }
            // a piece of a class that does not share the engine with `hi` is not contention
            Some(_) => {}
        }
    }

    fn under_share(&self, share: f64) -> bool {
        self.prompt_us as f64 <= share / (1.0 - share) * self.decode_us as f64
    }

    /// May the prompt piece pending in `slot` run now? Yes unless a higher class (or, with
    /// `share_same`, its own class) is generating and the pieces already had their share of the
    /// time. A prompt whose rest fits in `same_free` tokens is not held to its own class's share.
    pub(super) fn prompt_budget_ok(
        &mut self,
        slots: &[SlotInfo<'_>],
        limits: &ShareLimits,
        slot: &SlotInfo<'_>,
    ) -> bool {
        self.budget_ok(slots, limits, slot.task_priority, Some(slot))
    }

    /// The fork's `pp_budget_ok` (`server-context.cpp` :4258): the share check for a class
    /// `prio`, with `slot` only feeding the short-rest exemption. `None` (no slot) skips it.
    fn budget_ok(
        &mut self,
        slots: &[SlotInfo<'_>],
        limits: &ShareLimits,
        prio: ClassPriority,
        slot: Option<&SlotInfo<'_>>,
    ) -> bool {
        let hi = top_generating(slots);
        self.regime(hi);
        let Some(hi) = hi else {
            return true;
        };
        if prio > hi || (prio == hi && limits.share_same <= 0.0) {
            return true;
        }
        if let Some(slot) = slot
            && prio == hi
            && limits.same_free > 0
            && slot.prompt_left() <= limits.same_free
        {
            return true;
        }
        self.under_share(if prio < hi {
            limits.share
        } else {
            limits.share_same
        })
    }

    /// May the lower classes' decode steps join the higher class's next step? The fork's join
    /// gate (`server-context.cpp` :4836): the decode share on, the share not used up by a class
    /// lower than every class, and a solo step of the higher class timed — without a solo
    /// yardstick a joint step cannot be split.
    pub(super) fn lower_decode_may_join(
        &mut self,
        slots: &[SlotInfo<'_>],
        limits: &ShareLimits,
    ) -> bool {
        limits.decode_share
            && self.budget_ok(slots, limits, ClassPriority::MIN + 1, None)
            && self.solo_us > 0.0
    }

    /// While the top class generates with the decode share on, the lower classes' share of the
    /// time is split between their prompt pieces and their decode steps by `share_same`, as it
    /// is between them when the higher class is not there. True: the prompt goes next; false:
    /// the lower classes' decode steps do.
    pub(super) fn lower_prompt_turn(
        &mut self,
        slots: &[SlotInfo<'_>],
        limits: &ShareLimits,
        prio: ClassPriority,
    ) -> bool {
        let Some(hi) = top_generating(slots) else {
            return true;
        };
        if limits.share_same <= 0.0 || !limits.decode_share || prio >= hi {
            return true;
        }
        let lower_generating = slots
            .iter()
            .any(|s| s.run == SlotRun::Generating && s.task_priority < hi);
        if !lower_generating {
            self.lower_prompt_us = 0;
            self.lower_decode_us = 0;
            return true;
        }
        self.lower_prompt_us as f64
            <= limits.share_same / (1.0 - limits.share_same) * self.lower_decode_us as f64
    }

    /// May the pending prompt piece of `slot` run, or does a generating class keep the engine?
    /// A piece runs when nothing generates, when its slot is idle (a leftover piece of a
    /// released task — the fork gives a taskless piece `must`), or when a prompt of a higher
    /// class waits (it then gets the next prompt turn).
    pub(super) fn piece_may_run(
        &mut self,
        slots: &[SlotInfo<'_>],
        limits: &ShareLimits,
        slot: &SlotInfo<'_>,
    ) -> bool {
        let hi = top_generating(slots);
        let must = hi.is_none()
            || slot.run == SlotRun::Idle
            || higher_prompt_waiting(slots, slot.task_priority);
        must || (self.prompt_budget_ok(slots, limits, slot)
            && self.lower_prompt_turn(slots, limits, slot.task_priority))
    }
}

/// The highest class that is generating, if any.
pub(super) fn top_generating(slots: &[SlotInfo<'_>]) -> Option<ClassPriority> {
    slots
        .iter()
        .filter(|s| s.run == SlotRun::Generating)
        .map(|s| s.task_priority)
        .max()
}

/// Is a prompt of a class higher than `prio` waiting? It gets the next prompt turn. A slot with
/// a piece already pending is not waiting: its turn has come.
pub(super) fn higher_prompt_waiting(slots: &[SlotInfo<'_>], prio: ClassPriority) -> bool {
    slots.iter().any(|s| {
        !s.piece_pending
            && matches!(s.run, SlotRun::PromptQueued | SlotRun::PromptRunning)
            && s.task_priority > prio
    })
}

/// Is a prompt that shares the engine with `hi` waiting or pending (a lower class's; with
/// `share_same` also the same class's), or, with the decode share, a lower class generating? An
/// idle slot's pending piece is a released request's leftover, not a prompt: it holds nothing.
pub(super) fn lower_prompt_waiting(
    slots: &[SlotInfo<'_>],
    limits: &ShareLimits,
    hi: ClassPriority,
) -> bool {
    for slot in slots {
        if slot.run == SlotRun::Idle {
            continue;
        }
        let waiting = slot.piece_pending
            || matches!(slot.run, SlotRun::PromptQueued | SlotRun::PromptRunning);
        if waiting && slot.task_priority < hi {
            return true;
        }
        if limits.share_same > 0.0 && waiting && slot.task_priority == hi {
            return true;
        }
        if limits.decode_share && slot.run == SlotRun::Generating && slot.task_priority < hi {
            return true;
        }
    }
    false
}

/// Is a prompt of a class lower than `hi` waiting or pending? An idle slot's pending piece is
/// not (it has no task to have a class).
fn lower_class_prompt(slots: &[SlotInfo<'_>], hi: ClassPriority) -> bool {
    slots.iter().any(|s| {
        s.run != SlotRun::Idle
            && (s.piece_pending || matches!(s.run, SlotRun::PromptQueued | SlotRun::PromptRunning))
            && s.task_priority < hi
    })
}

/// Does slot `a`'s prompt go before slot `b`'s, of the same class? A prompt whose rest fits in
/// one piece goes first (fewest tokens left first), then a prompt that has not started, then the
/// one whose last piece is oldest; ties: the older request. `piece_cap` is the token capacity of
/// one piece.
pub(super) fn prompt_turn_before(
    short_first: bool,
    a: &SlotInfo<'_>,
    b: &SlotInfo<'_>,
    piece_cap: usize,
) -> bool {
    if short_first {
        let la = a.prompt_left();
        let lb = b.prompt_left();
        let sa = la <= piece_cap;
        let sb = lb <= piece_cap;
        if sa != sb {
            return sa;
        }
        if sa && la != lb {
            return la < lb;
        }
    }
    let ta = if a.run == SlotRun::PromptQueued {
        0
    } else {
        a.prompt_turn
    };
    let tb = if b.run == SlotRun::PromptQueued {
        0
    } else {
        b.prompt_turn
    };
    ta < tb || (ta == tb && a.task_seq < b.task_seq)
}

/// Picks the slot whose prompt piece runs next among the slots with a prompt in progress.
///
/// With client classes: the top class's prompt goes first, even between the pieces of another
/// prompt (each piece is computed the same way whenever it runs); ties between prompts of one
/// class go to turn order with `turns`, else to a prompt already being read, then the older
/// request. With `hold_prompts` a lower class's prompt also waits while a higher class generates,
/// so that class's decode is never paused by it.
///
/// Without classes: with `turns`, the turn order alone; without, the first prompt already being
/// read by slot index, else the first waiting one.
pub(super) fn pick_prompt_piece(
    slots: &[SlotInfo<'_>],
    classes: &ClientClasses,
    hold_prompts: bool,
    turns: bool,
    short_first: bool,
    piece_cap: usize,
) -> Option<usize> {
    let candidates = || {
        slots
            .iter()
            .enumerate()
            .filter(|(_, s)| matches!(s.run, SlotRun::PromptQueued | SlotRun::PromptRunning))
    };
    if classes.enabled() {
        let top_gen = if hold_prompts {
            top_generating(slots)
        } else {
            None
        };
        let mut best: Option<usize> = None;
        for (i, slot) in candidates() {
            if top_gen.is_some_and(|hi| slot.task_priority < hi) {
                continue;
            }
            let takes = best.is_none_or(|cur| {
                let c = &slots[cur];
                slot.task_priority > c.task_priority
                    || (slot.task_priority == c.task_priority
                        && if turns {
                            prompt_turn_before(short_first, slot, c, piece_cap)
                        } else {
                            (slot.run == SlotRun::PromptRunning && c.run != SlotRun::PromptRunning)
                                || (slot.run == c.run && slot.task_seq < c.task_seq)
                        })
            });
            if takes {
                best = Some(i);
            }
        }
        best
    } else if turns {
        candidates()
            .reduce(|best, cur| {
                if prompt_turn_before(short_first, cur.1, best.1, piece_cap) {
                    cur
                } else {
                    best
                }
            })
            .map(|(i, _)| i)
    } else {
        candidates()
            .find(|(_, s)| s.run == SlotRun::PromptRunning)
            .or_else(|| candidates().find(|(_, s)| s.run == SlotRun::PromptQueued))
            .map(|(i, _)| i)
    }
}

#[cfg(test)]
mod tests;
