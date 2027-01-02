//! Slot scheduling decisions for `fwe serve`, as pure functions over slot state.
//!
//! [`ClientClasses`] rank API keys into priority classes. [`reserve_defers`] keeps the last free
//! slots for the top class. [`select`] picks the slot a request runs in: a pinned request runs
//! in its slot when that slot is idle at the pinned epoch and is refused otherwise; it never
//! waits and an id is never wrapped. For an unpinned request, it picks the slot whose resident
//! prompt is most similar to the request's, or the smallest free slot that fits, with the
//! prefix of a conversation that outgrew its slot copied to the destination. The
//! prompt-turn order and [`ShareAccounts`] decide when a prompt piece may run while another class
//! generates. The admission loop owns the wait list and applies these decisions; nothing here
//! blocks, queues or touches the engine.
//!
//! A slot is described by [`SlotInfo`], a snapshot the caller builds from its live state.
//!
//! Share accounting, field by field against the fork (`tools/server/server-context.cpp`): every
//! place the fork reads or writes each account, its condition, and the Rust counterpart. A row
//! without a counterpart is a bug; there is no declared delta.
//!
//! | Fork field | Fork site (condition) | Rust counterpart |
//! |---|---|---|
//! | `pp_hi_last` | `pp_regime` :4209: `hi != pp_hi_last` zeroes every account; called by `pp_budget_ok` :4260, `pp_step` :4301 (after the piece) and the decode side :4453 (`hi_gen`, taken after the batch build) | `ShareAccounts::regime`, called by `budget_ok` and `record_step` |
//! | `pp_t_pp_us` | `pp_step` :4304: a piece ran and `pp_contends(prio, hi)` | `record_step`, `PromptChunk::NextPiece` |
//! | | decode side :4463: the step's own prompt ubatch contends with `hi_gen` | `record_step`, the other chunks |
//! | | decode side :4474: a joint decode step, `others` | `record_step`, `StepWork::Decode` joint branch |
//! | | zeroed: `pp_regime` :4212; reset :4456: `hi_gen != INT_MIN && !pp_lower_prompt(hi_gen) && !pp_pended`, evaluated after the decode, so a slot whose last prompt ubatch ran whole is `SLOT_STATE_DONE_PROMPT` and no longer contends | `regime`; `record_step` reset (`PromptChunk::Last` leaves its slot out; a split ubatch and a later piece skip it) |
//! | | read: `pp_budget_ok` :4268, the share ratio | `under_share` |
//! | `pp_t_dec_us` | decode side :4475: joint step, `dt - others`; :4482: a decode step | `record_step`, `StepWork::Decode` |
//! | | zeroed/read: as `pp_t_pp_us` | same |
//! | `pp_lo_pp_us` | `pp_step` :4306: a piece with `prio < hi` | `record_step`, `PromptChunk::NextPiece`, `prio < hi` |
//! | | decode side :4465: the step's own prompt with `prio < hi_gen` | `record_step`, the other chunks |
//! | | zeroed: `pp_regime`; `pp_lower_prompt_turn` :4248 (`share_same > 0`, decode share on, a class generates, `prio < hi`, and no class below `hi` generating); decode side :4479 (joint step, no lower-class prompt) | `regime`; `lower_prompt_turn`; `record_step` joint branch |
//! | | read: `pp_lower_prompt_turn` :4251, the ratio | `lower_prompt_turn` |
//! | `pp_lo_dec_us` | decode side :4477: a joint step when `pp_lower_class_prompt(hi_gen)` | `record_step` joint branch, `lower_class_prompt` |
//! | | zeroed/read: as `pp_lo_pp_us` | same |
//! | `pp_solo_us` | decode side :4484: past the reset, a decode step of the top class alone (`!pp_step_lower`), moving average | `record_step`, `StepWork::Decode` with no lower sequence |
//! | | zeroed: `pp_regime` :4214 | `regime` |
//! | | read: joint split :4473, joint pre-condition :4468, join gate :4836 | `record_step` joint branch; `lower_decode_may_join` |
//! | taskless piece | `pp_step` :4289-4290: a piece whose task is gone runs with priority `INT_MAX` and `must = true`; `pp_contends(INT_MAX, hi)` is false, so it is never accounted and never resets | `record_step`: a `NextPiece` in an idle slot |
//!
//! Every value `record_step` writes has a fork site above; it adds nothing of its own.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::fmt;

use fwe_core::tensor::MAX_DECODE_COLUMNS;

use super::slot::{SlotConflict, SlotPin};
use super::vision::{ImageSpan, max_compatible_prefix_len, prefix_matches_with_spans};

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
#[derive(Clone, Default)]
pub(super) struct ClientClasses {
    by_key: HashMap<String, ClientClass>,
    /// Distinct keys in first-seen table order so accepted API keys assemble deterministically.
    keys: Vec<String>,
    top: ClassPriority,
}

impl fmt::Debug for ClientClasses {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientClasses")
            .field("key_count", &self.by_key.len())
            .field("top", &self.top)
            .finish()
    }
}

impl ClientClasses {
    /// Parses the class table: one entry per line, `key priority [name]`, `#` starts a comment.
    /// Repeated keys take the last entry; the top class is the highest active priority in the
    /// resulting table, or 0 for an empty table.
    pub(super) fn parse(text: &str) -> Result<Self, String> {
        let mut by_key: HashMap<String, ClientClass> = HashMap::new();
        let mut keys: Vec<String> = Vec::new();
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
            if !by_key.contains_key(key) {
                keys.push(key.to_owned());
            }
            by_key.insert(key.to_owned(), ClientClass { priority, name });
        }
        let top = by_key.values().map(|c| c.priority).max().unwrap_or(0);
        Ok(Self { by_key, keys, top })
    }

    pub(super) fn enabled(&self) -> bool {
        !self.by_key.is_empty()
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.by_key.len()
    }

    /// Distinct API keys present in the class table, in first-seen file order.
    pub(super) fn keys(&self) -> &[String] {
        &self.keys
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
/// not take a free slot. A pinned task is never held: it is admitted to its slot or refused.
pub(super) fn reserve_defers(
    pinned: bool,
    n_free: usize,
    reserve: usize,
    task_priority: ClassPriority,
    classes: &ClientClasses,
) -> bool {
    !pinned
        && reserve > 0
        && classes.enabled()
        && task_priority < classes.top()
        && n_free <= reserve
}

/// Whether a slot holds cached sequence state: resident tokens or any sequence checkpoint.
fn holds_cached_tokens(slot: &SlotInfo<'_>) -> bool {
    !slot.prompt_tokens.is_empty() || !slot.checkpoint_lengths.is_empty()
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
        && holds_cached_tokens(slot)
}

/// How a slot is occupied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum SlotRun {
    /// No request.
    #[default]
    Idle,
    /// A request is admitted; its prompt has not started.
    PromptQueued,
    /// The prompt is mid-prefill. A prompt whose last ubatch is still pending in pieces is
    /// here too, with `piece_pending`: it does not generate before its last piece has run.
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
    /// Image spans resident in `prompt_tokens`.
    pub(super) image_spans: &'a [ImageSpan],
    /// Tokens of the slot's newest sequence checkpoint.
    pub(super) latest_checkpoint_tokens: &'a [u32],
    /// Image spans of the slot's newest sequence checkpoint.
    pub(super) latest_checkpoint_image_spans: &'a [ImageSpan],
    /// Strictly ascending token counts of the slot's sequence checkpoints.
    pub(super) checkpoint_lengths: &'a [usize],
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
    /// Monotonic decode-round stamp of this slot's most recent decode step (`0` before its first
    /// decode step), ordering round-robin batch truncation without starving older streams.
    pub(super) decode_turn: u64,
    /// Class of the conversation this slot last served.
    pub(super) last_priority: ClassPriority,
    /// The slot's admission epoch: the server-wide admission number of the request it last
    /// admitted, the value the signals body publishes (`slot::Admission::epoch`); 0 if it never
    /// admitted one.
    pub(super) epoch: u64,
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

    /// Idle view of a slot whose client channel is backpressured for this round, keeping its
    /// resident-cache metadata (`t_last_used`, `last_priority`, `epoch`, `n_ctx`) while clearing
    /// in-flight task state so round selection and share accounting agree on the active regime.
    const fn as_backpressured_idle(&self) -> SlotInfo<'static> {
        SlotInfo {
            id: self.id,
            run: SlotRun::Idle,
            piece_pending: false,
            t_last_used: self.t_last_used,
            prompt_tokens: &[],
            image_spans: &[],
            latest_checkpoint_tokens: &[],
            latest_checkpoint_image_spans: &[],
            checkpoint_lengths: &[],
            task_tokens: 0,
            task_priority: 0,
            task_seq: 0,
            prompt_turn: 0,
            decode_turn: 0,
            last_priority: self.last_priority,
            epoch: self.epoch,
            n_ctx: self.n_ctx,
        }
    }

    /// Pre-step scheduling snapshot with an empty `prompt_tokens` slice for
    /// [`ShareAccounts::record_step`], treating a backpressured slot (`!is_ready`) as idle for
    /// this round so a client that stopped reading its socket cannot stall other classes.
    pub(super) const fn effective_pre_step_snapshot(&self, is_ready: bool) -> SlotInfo<'static> {
        if is_ready {
            SlotInfo {
                id: self.id,
                run: self.run,
                piece_pending: self.piece_pending,
                t_last_used: self.t_last_used,
                prompt_tokens: &[],
                image_spans: &[],
                latest_checkpoint_tokens: &[],
                latest_checkpoint_image_spans: &[],
                checkpoint_lengths: &[],
                task_tokens: self.task_tokens,
                task_priority: self.task_priority,
                task_seq: self.task_seq,
                prompt_turn: self.prompt_turn,
                decode_turn: self.decode_turn,
                last_priority: self.last_priority,
                epoch: self.epoch,
                n_ctx: self.n_ctx,
            }
        } else {
            self.as_backpressured_idle()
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
            holds_cached_tokens(a),
            a.t_last_used,
        )
            .cmp(&(
                keeps_for_top(classes, task_priority, b),
                b.n_ctx,
                holds_cached_tokens(b),
                b.t_last_used,
            ))
    });
    free.into_iter().take(n_needed).map(|s| s.id).collect()
}

/// A request the scheduler places in `select` / `select_whole_prefix` unit tests.
#[cfg(test)]
pub(super) struct TaskFit<'a> {
    /// The slot and epoch the request is pinned to (`fwe_slot`), if any.
    pub(super) pin: Option<SlotPin>,
    pub(super) prompt_tokens: &'a [u32],
    pub(super) prompt_spans: &'a [ImageSpan],
    /// Explicit token limit sent by the client (`None` when omitted, so [`n_ctx_need`] falls
    /// back to `headroom`).
    pub(super) n_predict: Option<usize>,
}

/// Where a placed request runs in `select` / `select_whole_prefix` unit tests.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SlotPlan {
    pub(super) id_slot: usize,
    /// A free slot too small for the request that holds its prefix (`select` reference tests).
    pub(super) id_slot_src: Option<usize>,
}

/// What [`select`] or [`select_whole_prefix`] decided for one request.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SlotChoice {
    /// Run in the planned slot.
    Run(SlotPlan),
    /// A pinned request the slot it names cannot take: it is refused, never queued.
    Refused(PinRefusal),
    /// No slot is available; wait.
    Wait,
}

/// Outcome of evaluating a pinned request (`§Slot pinning`): either admitted to its named slot
/// or refused immediately, never queued.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PinChoice {
    Run(usize),
    Refused(PinRefusal),
}

/// Why a pinned request is refused (`docs/spec/scheduler-signals.md`, `§Slot pinning`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PinRefusal {
    /// No slot has this id; ids are never wrapped around the slot count.
    NoSuchSlot(usize),
    /// The slot was admitted since the pinned epoch, serves a request, or cannot hold the
    /// prompt inside its context window.
    Conflict(SlotConflict),
}

/// Evaluates a pinned request against `slots` (`docs/spec/scheduler-signals.md`, `§Slot pinning`).
pub(super) fn evaluate_pin(slots: &[SlotInfo<'_>], pin: SlotPin, prompt_len: usize) -> PinChoice {
    let Some(slot) = slots.iter().find(|s| s.id == pin.seq) else {
        return PinChoice::Refused(PinRefusal::NoSuchSlot(pin.seq));
    };
    if slot.epoch != pin.epoch {
        return PinChoice::Refused(PinRefusal::Conflict(SlotConflict {
            seq: pin.seq,
            sent_epoch: pin.epoch,
            epoch: slot.epoch,
            busy: slot.is_busy(),
            too_small: None,
        }));
    }
    if slot.is_busy() {
        return PinChoice::Refused(PinRefusal::Conflict(SlotConflict {
            seq: pin.seq,
            sent_epoch: pin.epoch,
            epoch: slot.epoch,
            busy: true,
            too_small: None,
        }));
    }
    if slot.n_ctx > 0 && prompt_len >= slot.n_ctx {
        return PinChoice::Refused(PinRefusal::Conflict(SlotConflict {
            seq: pin.seq,
            sent_epoch: pin.epoch,
            epoch: slot.epoch,
            busy: false,
            too_small: Some((prompt_len, slot.n_ctx)),
        }));
    }
    PinChoice::Run(slot.id)
}

#[cfg(test)]
fn check_pin(slots: &[SlotInfo<'_>], pin: SlotPin, prompt_len: usize) -> SlotChoice {
    match evaluate_pin(slots, pin, prompt_len) {
        PinChoice::Run(id_slot) => SlotChoice::Run(SlotPlan {
            id_slot,
            id_slot_src: None,
        }),
        PinChoice::Refused(refusal) => SlotChoice::Refused(refusal),
    }
}

/// Ordering tuple for [`select_unpinned_whole_prefix`]:
/// `(reusable_tokens, whole_resident, not_reserved_for_top, smaller_n_ctx, lower_slot_id)`.
type WholePrefixRank = (usize, bool, bool, Reverse<usize>, Reverse<usize>);

/// Selects which idle slot runs an unpinned request under `full_resident_prefix` reuse
/// (`docs/spec/scheduler-signals.md`), returning `None` when every fitting slot is busy.
///
/// A fitting idle slot matches when its entire resident sequence prefixes `prompt_tokens`
/// (whole-resident reuse, avoiding evictions of longer non-prefix caches that the engine
/// cannot roll back mid-sequence) or when one of its sequence checkpoints prefixes the prompt
/// (checkpoint reuse: the engine restores the checkpointed prefix and prefills only the rest,
/// so at least one prompt token must remain to evaluate). The longest reusable prefix wins,
/// breaking equal-token ties in favor of a whole-resident match (so a longer cache in another
/// slot is not rolled back unnecessarily), then non-reserved-class slots, smaller fitting
/// `n_ctx`, and lower slot id. An undersized idle slot's resident cache is left untouched so
/// its idle epoch invariant holds; [`free_slots`] picks the smallest fitting idle slot
/// instead. `n_predict` carries the client's explicit token limit (`None` when omitted,
/// falling back to `headroom`).
pub(super) fn select_unpinned_whole_prefix(
    slots: &[SlotInfo<'_>],
    prompt_tokens: &[u32],
    prompt_spans: &[ImageSpan],
    n_predict: Option<usize>,
    headroom: usize,
    classes: &ClientClasses,
    task_priority: ClassPriority,
) -> Option<usize> {
    let n_need = n_ctx_need(prompt_tokens.len(), n_predict, headroom)
        .max(prompt_tokens.len().saturating_add(1));

    let mut best: Option<(usize, WholePrefixRank)> = None;

    if !prompt_tokens.is_empty() {
        // A whole-resident match must leave at least one prompt token to evaluate.
        let max_reuse = prompt_tokens.len().saturating_sub(1);
        for (i, slot) in slots.iter().enumerate() {
            if slot.is_busy() || !slot_fits(slots, slot, n_need) {
                continue;
            }
            let whole_resident = !slot.prompt_tokens.is_empty()
                && slot.prompt_tokens.len() <= max_reuse
                && prefix_matches_with_spans(
                    slot.prompt_tokens,
                    slot.image_spans,
                    prompt_tokens,
                    prompt_spans,
                );
            let checkpoint_n = if whole_resident {
                0
            } else {
                let ckpt_lcp = max_compatible_prefix_len(
                    slot.latest_checkpoint_tokens,
                    slot.latest_checkpoint_image_spans,
                    prompt_tokens,
                    prompt_spans,
                )
                .min(max_reuse);
                slot.checkpoint_lengths
                    .iter()
                    .rev()
                    .find(|&&n| n > 0 && n <= ckpt_lcp)
                    .copied()
                    .unwrap_or(0)
            };
            let reusable_tokens = if whole_resident {
                slot.prompt_tokens.len()
            } else {
                checkpoint_n
            };
            if reusable_tokens == 0 {
                continue;
            }
            let rank = (
                reusable_tokens,
                whole_resident,
                !keeps_for_top(classes, task_priority, slot),
                Reverse(slot.n_ctx),
                Reverse(slot.id),
            );
            if best.is_none_or(|(_, cur)| rank > cur) {
                best = Some((i, rank));
            }
        }
    }

    if let Some((i, _)) = best {
        return Some(slots[i].id);
    }

    free_slots(slots, 1, None, n_need, classes, task_priority)
        .first()
        .copied()
}

/// Combined pinned + unpinned `full_resident_prefix` selector for [`TaskFit`] unit tests.
#[cfg(test)]
pub(super) fn select_whole_prefix(
    slots: &[SlotInfo<'_>],
    task: &TaskFit<'_>,
    headroom: usize,
    classes: &ClientClasses,
    task_priority: ClassPriority,
) -> SlotChoice {
    if let Some(p) = task.pin {
        return check_pin(slots, p, task.prompt_tokens.len());
    }
    match select_unpinned_whole_prefix(
        slots,
        task.prompt_tokens,
        task.prompt_spans,
        task.n_predict,
        headroom,
        classes,
        task_priority,
    ) {
        Some(id_slot) => SlotChoice::Run(SlotPlan {
            id_slot,
            id_slot_src: None,
        }),
        None => SlotChoice::Wait,
    }
}

/// Decides which slot runs `task` under partial-prefix longest-common-prefix similarity, without
/// applying anything.
///
/// A pinned request runs in its slot when that slot is idle at the pinned epoch and is refused
/// otherwise; it never waits and an id is never wrapped. Otherwise the slot whose resident prompt
/// shares the most with the request (at least `slot_prompt_similarity` of the request's length)
/// keeps its state; a slot too small for the request can still hand its prefix to the slot that
/// is picked. Without a similar slot, the smallest free slot that fits takes the request: empty
/// slots first, then the least recently used ones.
#[cfg(test)]
pub(super) fn select(
    slots: &[SlotInfo<'_>],
    task: &TaskFit<'_>,
    similarity: f32,
    headroom: usize,
    classes: &ClientClasses,
    task_priority: ClassPriority,
) -> SlotChoice {
    if let Some(p) = task.pin {
        return check_pin(slots, p, task.prompt_tokens.len());
    }

    let n_need = n_ctx_need(task.prompt_tokens.len(), task.n_predict, headroom)
        .max(task.prompt_tokens.len().saturating_add(1));

    // The slot that shares the most of its prompt with the request, and the free slot too small
    // for the request that holds the most of it.
    let mut best: Option<(usize, f32)> = None;
    let mut best_src: Option<(usize, f32)> = None;

    if similarity != 0.0 && !task.prompt_tokens.is_empty() {
        for (i, slot) in slots.iter().enumerate() {
            if !slot.is_busy() && !slot.prompt_tokens.is_empty() {
                let lcp = max_compatible_prefix_len(
                    slot.prompt_tokens,
                    slot.image_spans,
                    task.prompt_tokens,
                    task.prompt_spans,
                );
                let sim = lcp as f32 / task.prompt_tokens.len() as f32;
                if !slot_fits(slots, slot, n_need) {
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
    if reserve_defers(false, n_free, reserve, slot.task_priority, classes) {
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
#[derive(Debug, Clone, Copy, PartialEq)]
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

    pub(super) const fn decode_share(&self) -> bool {
        self.decode_share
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
#[derive(Debug, Clone, Copy)]
pub(super) struct StepRecord {
    /// Wall time of the step.
    pub(super) dt_us: u64,
    pub(super) work: StepWork,
}

/// What an engine step computed. A step is a decode step of the generating slots or a prompt
/// ubatch (or a piece of one) of a single slot, never both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StepWork {
    /// A decode step: `lower` sequences of classes below the top generating class joined
    /// `top` sequences of the top class. With the decode share off the fork never marks a
    /// sequence as lower, so `lower` is then ignored and the step counts as the top class's own.
    Decode { top: u32, lower: u32 },
    /// A prompt ubatch, or a piece of one, of the request in slot `slot` (a [`SlotInfo::id`]).
    /// Its class is that slot's `task_priority`; an idle slot, or an id that is not in the
    /// snapshot, has no task and its piece is never accounted.
    Prompt { slot: usize, chunk: PromptChunk },
}

/// Which part of a prompt a prompt step computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PromptChunk {
    /// A ubatch run whole; the prompt continues after it.
    Whole,
    /// A ubatch run whole that holds the rest of the prompt (the batch build set the slot to
    /// `SLOT_STATE_DONE_PROMPT`).
    Last,
    /// The first piece of a ubatch the engine split into pieces (the decode returned
    /// "pending"), the prompt's last ubatch or not.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "intra-ubatch layer-sliced prompt piece")
    )]
    FirstPiece,
    /// A later piece of a split ubatch (the fork's `pp_step`).
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "intra-ubatch layer-sliced prompt piece")
    )]
    NextPiece,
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
    /// `slots` is the snapshot the step's admission decisions read: for a decode step or a
    /// whole or first-piece prompt ubatch, the state after the caller's releases and before the
    /// batch build; for a later piece, the state before it ran. The caller's releases include
    /// every slot the fork's `pre_decode` releases before it picks the prompt: a generating
    /// slot whose context cannot shift, and a slot whose elastic KV growth is refused.
    /// `step.work` carries the two changes the fork sees by the time it accounts and the
    /// snapshot does not:
    ///
    /// - The batch build marks a slot whose whole rest of the prompt is in the batch as done,
    ///   so the fork's reset check (taken after the decode) no longer counts it as a waiting
    ///   prompt. [`PromptChunk::Last`] leaves that slot out of the check here.
    /// - A split ubatch skips the reset ([`PromptChunk::FirstPiece`]), and so does a later piece
    ///   ([`PromptChunk::NextPiece`]): the fork's `pp_step` never resets.
    ///
    /// Within one decode nothing else differs: the batch build changes no generating slot, and
    /// no task is admitted or cancelled while the engine runs a step (the fork turns every such
    /// task down while it yields to the queue). A batch the engine decodes in several parts (a
    /// smaller batch size after a failed decode) is recorded once per part, each with the
    /// batch's chunk; the fork runs `post_decode` for each part before decoding the next and
    /// takes the top class again, so the snapshot for a later part is the state after the
    /// earlier parts' sampling, not the snapshot the batch was built from.
    pub(super) fn record_step(
        &mut self,
        slots: &[SlotInfo<'_>],
        limits: &ShareLimits,
        step: StepRecord,
    ) {
        let hi = top_generating(slots);
        self.regime(hi);
        let Some(hi) = hi else {
            return;
        };
        match step.work {
            StepWork::Prompt { slot, chunk } => {
                let contention = match chunk {
                    PromptChunk::Whole => lower_prompt_waiting(slots, limits, hi),
                    PromptChunk::Last => slots
                        .iter()
                        .filter(|s| s.id != slot)
                        .any(|s| prompt_contends(s, limits, hi)),
                    PromptChunk::FirstPiece | PromptChunk::NextPiece => true,
                };
                if !contention {
                    self.reset_step_accounts();
                    return;
                }
                let class = slots
                    .iter()
                    .find(|s| s.id == slot && s.run != SlotRun::Idle)
                    .map(|s| s.task_priority);
                if let Some(prio) = class
                    && contends(limits, prio, hi)
                {
                    self.prompt_us += step.dt_us;
                    if prio < hi {
                        self.lower_prompt_us += step.dt_us;
                    }
                }
            }
            StepWork::Decode { top, lower } => {
                if !lower_prompt_waiting(slots, limits, hi) {
                    self.reset_step_accounts();
                    return;
                }
                let lower = if limits.decode_share { lower } else { 0 };
                if lower > 0 && self.solo_us > 0.0 {
                    // a joint step: what it took beyond the higher class's own step is the
                    // others' time (at least half their sequences' part of it, so an
                    // overestimated solo step cannot let them join for free). Both terms are
                    // at most `dt_us`: `lower <= lower + top`, and `solo_us > 0`.
                    let n_all = u64::from(lower) + u64::from(top);
                    let sequences = step.dt_us * u64::from(lower) / (2 * n_all);
                    let beyond = step.dt_us.saturating_sub(self.solo_us as u64);
                    let others = sequences.max(beyond);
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
                    if lower == 0 {
                        self.solo_us = if self.solo_us > 0.0 {
                            0.9 * self.solo_us + 0.1 * step.dt_us as f64
                        } else {
                            step.dt_us as f64
                        };
                    }
                }
            }
        }
    }

    /// The fork's reset when a step had no contention: the prompt and decode accounts start
    /// over; the lower classes' accounts and the solo yardstick stay.
    fn reset_step_accounts(&mut self) {
        self.prompt_us = 0;
        self.decode_us = 0;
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

/// Does a prompt of class `prio` share the engine with the generating class `hi` (and not simply
/// run first)? A lower class always does; the same class only with `share_same`.
fn contends(limits: &ShareLimits, prio: ClassPriority, hi: ClassPriority) -> bool {
    prio < hi || (prio == hi && limits.share_same > 0.0)
}

/// Is a prompt that shares the engine with `hi` waiting or pending (a lower class's; with
/// `share_same` also the same class's), or, with the decode share, a lower class generating? An
/// idle slot's pending piece is a released request's leftover, not a prompt: it holds nothing.
pub(super) fn lower_prompt_waiting(
    slots: &[SlotInfo<'_>],
    limits: &ShareLimits,
    hi: ClassPriority,
) -> bool {
    slots.iter().any(|s| prompt_contends(s, limits, hi))
}

/// Does `slot` make contention with `hi` (the fork's `pp_lower_prompt`, for one slot)?
fn prompt_contends(slot: &SlotInfo<'_>, limits: &ShareLimits, hi: ClassPriority) -> bool {
    if slot.run == SlotRun::Idle {
        return false;
    }
    let waiting =
        slot.piece_pending || matches!(slot.run, SlotRun::PromptQueued | SlotRun::PromptRunning);
    (waiting && contends(limits, slot.task_priority, hi))
        || (limits.decode_share && slot.run == SlotRun::Generating && slot.task_priority < hi)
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

/// Validated multi-conversation round-scheduling policy for `fwe serve`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct SchedPolicy {
    decode_batch_max: usize,
    hold_prompts: bool,
    prefill_turns: bool,
    prefill_short_first: bool,
    share_limits: Option<ShareLimits>,
}

impl Default for SchedPolicy {
    fn default() -> Self {
        Self {
            decode_batch_max: MAX_DECODE_COLUMNS,
            hold_prompts: false,
            prefill_turns: false,
            prefill_short_first: false,
            share_limits: None,
        }
    }
}

impl SchedPolicy {
    pub(super) fn new(
        decode_batch_max: usize,
        hold_prompts: bool,
        prefill_turns: bool,
        prefill_short_first: bool,
        share_limits: Option<ShareLimits>,
    ) -> Result<Self, String> {
        if !(1..=MAX_DECODE_COLUMNS).contains(&decode_batch_max) {
            return Err(format!(
                "--decode-batch-max must be in 1..={MAX_DECODE_COLUMNS}, got {decode_batch_max}"
            ));
        }
        if prefill_short_first && !prefill_turns {
            return Err("--prefill-short-first requires --prefill-turns".to_owned());
        }
        Ok(Self {
            decode_batch_max,
            hold_prompts,
            prefill_turns,
            prefill_short_first,
            share_limits,
        })
    }

    pub(super) const fn share_limits(&self) -> Option<ShareLimits> {
        self.share_limits
    }
}

/// Selected generating slots for one batched decode round (`server-context.cpp:4832-4880`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct DecodeBatchPlan {
    /// Slot ids (`SlotInfo::id`) to advance together in one decode batch.
    pub(super) slots: Vec<usize>,
    /// Sequences in `slots` at the highest generating priority.
    pub(super) top: u32,
    /// Sequences in `slots` strictly below the highest generating priority.
    pub(super) lower: u32,
}

/// Mutually exclusive work for one engine round: either one isolated prompt prefill chunk on a
/// single slot or one decode batch across up to `MAX_DECODE_COLUMNS` generating slots, never both.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum RoundPlan {
    Prefill { slot: usize },
    Decode(DecodeBatchPlan),
    Idle,
}

/// Plans one isolated engine round over `slots`, considering only slots whose client channels
/// flushed (`ready[slot.id] == true`). A slot whose client channel is backpressured cannot step
/// in this round and is treated as idle for round selection and contention accounting so a slow
/// or paused reader never freezes ready work in other slots.
pub(super) fn plan_round(
    slots: &[SlotInfo<'_>],
    ready: &[bool],
    policy: &SchedPolicy,
    classes: &ClientClasses,
    piece_cap: usize,
    accounts: &mut ShareAccounts,
) -> RoundPlan {
    let is_ready = |id: usize| ready.get(id).copied().unwrap_or(false);
    let filtered: Option<Vec<SlotInfo<'_>>> =
        (!slots.iter().all(|s| !s.is_busy() || is_ready(s.id))).then(|| {
            slots
                .iter()
                .map(|s| {
                    if is_ready(s.id) {
                        *s
                    } else {
                        s.as_backpressured_idle()
                    }
                })
                .collect()
        });
    let active_slots: &[SlotInfo<'_>] = filtered.as_deref().unwrap_or(slots);

    let picked_prompt = pick_prompt_piece(
        active_slots,
        classes,
        policy.hold_prompts,
        policy.prefill_turns,
        policy.prefill_short_first,
        piece_cap,
    );

    if let Some(idx) = picked_prompt {
        let cand = &active_slots[idx];
        let may_run = match &policy.share_limits {
            None => true,
            Some(limits) => accounts.piece_may_run(active_slots, limits, cand),
        };
        if may_run {
            return RoundPlan::Prefill { slot: cand.id };
        }
    }

    let hi_now = top_generating(active_slots);
    let lower_may_join = match &policy.share_limits {
        Some(limits) if limits.decode_share() => {
            accounts.lower_decode_may_join(active_slots, limits)
        }
        _ => true,
    };

    let mut eligible: Vec<&SlotInfo<'_>> = active_slots
        .iter()
        .filter(|s| {
            s.run == SlotRun::Generating
                && (lower_may_join || hi_now.is_none_or(|hi| s.task_priority >= hi))
        })
        .collect();
    if eligible.is_empty() {
        return RoundPlan::Idle;
    }
    if eligible.len() > policy.decode_batch_max {
        eligible.sort_by_key(|s| (Reverse(s.task_priority), s.decode_turn, s.task_seq));
        eligible.truncate(policy.decode_batch_max);
    }

    let mut top = 0u32;
    let mut lower = 0u32;
    for s in &eligible {
        if hi_now.is_some_and(|hi| s.task_priority < hi) {
            lower += 1;
        } else {
            top += 1;
        }
    }
    RoundPlan::Decode(DecodeBatchPlan {
        slots: eligible.into_iter().map(|s| s.id).collect(),
        top,
        lower,
    })
}

#[cfg(test)]
mod tests;
